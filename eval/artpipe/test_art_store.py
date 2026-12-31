"""Check the shared SQLite storage contract without external services."""
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import art_store


class ArtStoreTests(unittest.TestCase):
    def test_only_resolved_paths_under_project_root_are_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            root = base / "project"
            root.mkdir()
            local = root / "existing"
            local.mkdir()
            (root / "alias").symlink_to(local, target_is_directory=True)
            self.assertEqual(art_store.project_path(root, "existing/status"), local / "status")
            for name in ("alias/status", str(base / "outside.sqlite"), "existing/../other.sqlite"):
                with self.subTest(name=name), self.assertRaisesRegex(
                    ValueError, "^Expected a project path without symlinks:"
                ):
                    art_store.project_path(root, name)

    def test_catalog_initializes_wal_enables_constraints_and_closes(self):
        schema = """
            CREATE TABLE items (id INTEGER PRIMARY KEY);
            CREATE TABLE children (parent INTEGER REFERENCES items(id));
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            with patch.object(sqlite3, "connect", wraps=sqlite3.connect) as connect, \
                    art_store.database(root, schema) as db:
                self.assertEqual(db.execute("PRAGMA journal_mode").fetchone()[0], "wal")
                self.assertEqual(db.execute("PRAGMA foreign_keys").fetchone()[0], 1)
                db.execute("INSERT INTO items VALUES (5)")
                self.assertEqual(db.execute("SELECT id FROM items").fetchone()["id"], 5)
                with self.assertRaisesRegex(sqlite3.IntegrityError, "FOREIGN KEY"):
                    db.execute("INSERT INTO children VALUES (99)")
            connect.assert_called_once_with(root / "data/artpipe/catalog.sqlite3", timeout=30)
            with self.assertRaisesRegex(sqlite3.ProgrammingError, "closed"):
                db.execute("SELECT 1")

    def test_database_refuses_a_connection_without_wal(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = sqlite3.connect(":memory:")
            with patch.object(sqlite3, "connect", return_value=db):
                with self.assertRaisesRegex(RuntimeError, "^Artpipe requires a local database with WAL support$"):
                    with art_store.database(Path(tmp).resolve(), ""):
                        self.fail("unsupported journal mode was accepted")
            with self.assertRaisesRegex(sqlite3.ProgrammingError, "closed"):
                db.execute("SELECT 1")

    def test_limits_accept_both_endpoints(self):
        for value in (1, 25, 100):
            self.assertEqual(art_store.limit_rows(value), value)
        for value in (0, 101):
            with self.assertRaisesRegex(ValueError, r"^--limit must be in 1\.\.100$"):
                art_store.limit_rows(value)
