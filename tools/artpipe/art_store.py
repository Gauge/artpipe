"""Project-local SQLite storage shared by catalog and queue commands."""

import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path

from paths import root_alias


def project_path(root, name):
    root = Path(root).resolve()
    path = root / root_alias(root, name)
    if not path.is_relative_to(root) or path.resolve() != path:
        raise ValueError(f"Expected a project path without symlinks: {name}")
    return path


@contextmanager
def database(root, schema, *, folder="data/artpipe"):
    path = project_path(root, str(Path(folder) / "catalog.sqlite3"))
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=30)) as db:
        db.row_factory = sqlite3.Row
        if db.execute("PRAGMA journal_mode=WAL").fetchone()[0] != "wal":
            raise RuntimeError("Artpipe requires a local database with WAL support")
        db.execute("PRAGMA foreign_keys=ON")
        db.executescript(schema)
        yield db


def limit_rows(limit):
    if not 1 <= limit <= 100:
        raise ValueError("--limit must be in 1..100")
    return limit
