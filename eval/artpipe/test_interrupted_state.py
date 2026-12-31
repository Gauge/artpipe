"""A damaged checkpoint must not look like a fresh home."""
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import broker
import runs
import setup_settings


class BrokenState(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.home = Path(folder.name).resolve()

    def test_setup_does_not_treat_lost_download_permissions_as_first_run(self):
        path = setup_settings.path(self.home)
        path.parent.mkdir(parents=True)
        path.write_text('{"answers":')
        for check in (setup_settings.status, setup_settings.load,
                      lambda home: setup_settings.store([], home, unattended=True)):
            with self.assertRaisesRegex(ValueError, r"setup.json.*restore.*[.]/art setup"):
                check(self.home)
        self.assertEqual(path.read_text(), '{"answers":')
        path.rename(path.with_suffix(".bad"))
        self.assertTrue(setup_settings.store(["downloads=no", "model_storage_gb=1"], self.home)["complete"])

    def test_broken_manifest_names_run_and_recovery_source(self):
        path = self.home / "output/artpipe/example/manifest.json"
        path.parent.mkdir(parents=True)
        path.write_text('{"id":')
        with self.assertRaisesRegex(ValueError, "example/manifest.json.*restore.*original job"):
            runs.Run(self.home, "example", self.home)

    def test_broker_reports_corruption_without_resetting_the_queue(self):
        path = broker.Broker(self.home).path
        path.write_bytes(b"SQLite format 3")
        with self.assertRaisesRegex(sqlite3.DatabaseError, "broker.sqlite3.*idle.*restore"):
            broker.Broker(self.home)
        self.assertEqual(path.read_bytes(), b"SQLite format 3")
        path.rename(path.with_suffix(".bad"))
        self.assertTrue(broker.Broker(self.home).path.is_file())

    def test_no_space_at_last_checkpoint_names_the_existing_recovery_point(self):
        import errno
        from unittest.mock import patch
        import main

        path = self.home / "manifest.json"
        path.write_text("last good checkpoint")
        for code in (errno.ENOSPC, getattr(errno, "EDQUOT", errno.ENOSPC)):
            with patch.object(main, "write", side_effect=OSError(code, "out of space")):
                with self.assertRaisesRegex(OSError, "status.*manifest.json") as raised:
                    with main.run_signals({"manifest": "output/artpipe/run/manifest.json"}, self.home):
                        pass
            self.assertEqual(raised.exception.manifest, "output/artpipe/run/manifest.json")
            self.assertEqual(path.read_text(), "last good checkpoint")
