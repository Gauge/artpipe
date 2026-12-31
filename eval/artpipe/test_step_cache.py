"""Functional cache identity, directory isolation and publication checks."""

from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import step_cache


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.cache = step_cache.Cache(self.home)
        self.src = self.home / "source"
        self.dest = self.home / "restored"
        self.src.mkdir()
        self.dest.mkdir()
        (self.src / "main.txt").write_bytes(b"primary")
        (self.src / "parts").mkdir()
        (self.src / "parts/leaf.txt").write_bytes(b"part")
        self.key = step_cache.key({"z": 4, "a": 1}, ["mix"], ["model"], "code", {"group": "cpu"})

    def test_cache_key_uses_exact_canonical_format(self):
        self.assertEqual(step_cache.digest({"z": 2, "a": 1}), sha256(b'{"a":1,"z":2}').hexdigest())
        self.assertEqual(self.key, sha256(
            b'{"backend":{"group":"cpu"},"code":"code","inputs":["mix"],"models":["model"],"options":{"a":1,"z":4},"version":1}'
        ).hexdigest())
        self.assertEqual(step_cache.files(self.src), {
            "main.txt": sha256(b"primary").hexdigest(), "parts/leaf.txt": sha256(b"part").hexdigest(),
        })
        with self.assertRaises(ValueError):
            step_cache.digest({"reading": float("nan")})
        with self.assertRaisesRegex(ValueError, "^Invalid step cache key$"):
            self.cache.entry("not-a-key")

    def test_publish_and_restore_verify_copy_before_renaming(self):
        copytree = step_cache.shutil.copytree
        rename = Path.rename

        def publish_copy(source, dest, *args, **options):
            if source == self.src:
                self.assertTrue(dest.parent.parent.name.startswith(".publish-"))
                self.assertEqual(options["symlinks"], True)
            return copytree(source, dest, *args, **options)

        with patch.object(step_cache.shutil, "copytree", side_effect=publish_copy):
            self.cache.publish(self.key, self.src, "main.txt", "run/source")
        entry = self.cache.entry(self.key)
        index_text = (entry / "index.json").read_text(encoding="utf-8")
        index = json.loads(index_text)
        self.assertEqual(index, {"key": self.key, "primary": "main.txt", "source": "run/source",
                                 "files": step_cache.files(self.src)})
        self.assertEqual(index_text, json.dumps(index, sort_keys=True))

        def restore_copy(source, dest, *args, **options):
            if source == entry / "payload":
                self.assertTrue(dest.parent.name.startswith(".restore-"))
                self.assertEqual(options["symlinks"], True)
            return copytree(source, dest, *args, **options)

        def install(source, dest):
            if dest == self.dest:
                self.assertFalse(dest.exists())
            return rename(source, dest)

        with (patch.object(step_cache.shutil, "copytree", side_effect=restore_copy),
              patch.object(Path, "rename", autospec=True, side_effect=install)):
            self.assertEqual(self.cache.restore(self.key, self.dest, "main.txt"), "run/source")
        self.assertEqual(step_cache.files(self.dest), step_cache.files(self.src))
        (self.dest / "main.txt").write_bytes(b"different")
        self.assertEqual((entry / "payload/main.txt").read_bytes(), b"primary")

    def test_restore_rejects_each_invalid_inventory_field_without_copying(self):
        self.cache.publish(self.key, self.src, "main.txt", "run/source")
        entry = self.cache.entry(self.key)
        index_path = entry / "index.json"
        index = json.loads(index_path.read_text(encoding="utf-8"))
        for change in ({"key": "f" * 64}, {"primary": "other.txt"}, {"source": ""},
                       {"source": 1}, {"files": {**index["files"], "parts/leaf.txt": "0" * 64}}):
            with self.subTest(change=change):
                index_path.write_text(json.dumps({**index, **change}), encoding="utf-8")
                self.assertIsNone(self.cache.restore(self.key, self.dest, "main.txt"))
                self.assertEqual(list(self.dest.iterdir()), [])
        index_path.write_text(json.dumps(index), encoding="utf-8")
        unlisted = entry / "unlisted.txt"
        unlisted.touch()
        self.assertIsNone(self.cache.restore(self.key, self.dest, "main.txt"))
        unlisted.unlink()
        (entry / "payload/main.txt").unlink()
        del index["files"]["main.txt"]
        index_path.write_text(json.dumps(index), encoding="utf-8")
        self.assertIsNone(self.cache.restore(self.key, self.dest, "main.txt"))
        self.assertEqual(list(self.dest.iterdir()), [])

    def test_failed_publish_and_failed_install_leave_restorable_state(self):
        with self.assertRaisesRegex(ValueError, "^Expected a file as cache primary$"):
            self.cache.publish(self.key, self.src, "parts", "run/source")
        copytree = step_cache.shutil.copytree

        def changes(source, dest, *args, **options):
            result = copytree(source, dest, *args, **options)
            if source == self.src:
                (dest / "main.txt").write_bytes(b"changed")
            return result

        with (patch.object(step_cache.shutil, "copytree", side_effect=changes),
              self.assertRaisesRegex(ValueError, "^Step changed during cache publication$")):
            self.cache.publish(self.key, self.src, "main.txt", "run/source")
        self.assertFalse(self.cache.entry(self.key).exists())
        self.cache.publish(self.key, self.src, "main.txt", "run/source")
        with patch.object(Path, "rename", side_effect=OSError("fixture rename failure")):
            self.assertIsNone(self.cache.restore(self.key, self.dest, "main.txt"))
        self.assertTrue(self.dest.is_dir())
        self.assertEqual(list(self.dest.iterdir()), [])
        self.assertEqual(self.cache.restore(self.key, self.dest, "main.txt"), "run/source")

    def test_publish_handles_only_a_winning_directory(self):
        entry = self.cache.entry(self.key)

        def concurrent_publish(source, dest):
            dest.mkdir()
            raise FileExistsError("another writer committed")

        with patch.object(Path, "rename", autospec=True, side_effect=concurrent_publish):
            self.cache.publish(self.key, self.src, "main.txt", "run/source")
        self.assertTrue(entry.is_dir())
        entry.rmdir()
        with (patch.object(Path, "rename", side_effect=OSError("fixture rename failure")),
              self.assertRaisesRegex(OSError, "^fixture rename failure$")):
            self.cache.publish(self.key, self.src, "main.txt", "run/source")
        self.assertFalse(entry.exists())

    @unittest.skipUnless(os.name == "posix", "requires POSIX links and FIFO metadata")
    def test_inventory_rejects_links_and_special_files(self):
        link = self.src / "alias"
        link.symlink_to("main.txt")
        with self.assertRaisesRegex(ValueError, "Unexpected link: .*alias$"):
            step_cache.files(self.src)
        link.unlink()
        os.mkfifo(self.src / "stream")
        with self.assertRaisesRegex(ValueError, "Unexpected file type: .*stream$"):
            step_cache.files(self.src)
