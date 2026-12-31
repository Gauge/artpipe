from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

from step_cache import digest
import weight_pins


class WeightPinTests(unittest.TestCase):
    def setUp(self):
        scratch = ROOT / "data/artpipe/tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory(dir=scratch)))
        self.path = self.home / "model.safetensors"
        self.path.write_bytes(b"before")
        self.expected = hashlib.sha256(b"before").hexdigest()

    def read(self, *, force=False):
        return weight_pins.file_digest(self.home, self.path, expected=self.expected, force=force)

    def test_concurrent_reads_share_verification_and_force_refreshes(self):
        with patch.object(hashlib, "file_digest", wraps=hashlib.file_digest) as hash_stream:
            with ThreadPoolExecutor(4) as workers:
                results = list(workers.map(lambda _: self.read(), range(8)))
            self.assertEqual(results, [(self.expected, 6)] * 8)
            hash_stream.assert_called_once()
            self.assertEqual(self.read(force=True), (self.expected, 6))
            self.assertEqual(self.read(), (self.expected, 6))
            self.assertEqual(hash_stream.call_count, 2)

    def test_size_mtime_inode_and_path_changes_require_verification(self):
        with patch.object(hashlib, "file_digest", wraps=hashlib.file_digest) as hash_stream:
            self.read()
            times = self.path.stat()
            os.utime(self.path, ns=(times.st_atime_ns, times.st_mtime_ns - 2_000_000_000))
            self.assertEqual(self.read(), (self.expected, 6))
            replacement = self.path.with_suffix(".new")
            replacement.write_bytes(b"edited")
            times = self.path.stat()
            os.utime(replacement, ns=(times.st_atime_ns, times.st_mtime_ns))
            replacement.replace(self.path)
            edited = hashlib.sha256(b"edited").hexdigest()
            self.assertEqual(self.read(), (edited, 6))
            self.path.write_bytes(b"longer edit")
            longer = hashlib.sha256(b"longer edit").hexdigest()
            self.assertEqual(self.read(), (longer, 11))
            self.assertEqual(hash_stream.call_count, 4)
            alias = self.home / "another.safetensors"
            os.link(self.path, alias)
            self.assertEqual(self.read(), (longer, 11))
            before = hash_stream.call_count
            self.path = alias
            self.assertEqual(self.read(), (longer, 11))
            self.assertEqual(hash_stream.call_count, before + 1)

    def test_legacy_install_receipt_reused_with_the_matching_pin(self):
        stat = self.path.stat()
        name = digest([str(self.path.resolve()), self.expected, stat.st_dev, stat.st_ino,
                       stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns])
        receipt = self.home / "data/artpipe/cache/install-pins" / name
        receipt.parent.mkdir(parents=True)
        receipt.touch()
        if os.name == "nt":
            self.assertFalse(weight_pins.has_pin(self.home, self.path, self.expected))
            self.assertEqual(self.read(), (self.expected, 6))
        with patch.object(hashlib, "file_digest", side_effect=AssertionError("receipt should be reused")):
            self.assertEqual(self.read(), (self.expected, 6))
            self.assertTrue(weight_pins.has_pin(self.home, self.path, self.expected))
        self.assertFalse(weight_pins.has_pin(self.home, self.path, "0" * 64))

    def test_mutation_during_hash_does_not_publish_a_receipt(self):
        def edit(stream, algorithm):
            self.path.write_bytes(b"changed size")
            return hashlib.sha256(b"changed size")

        with patch.object(hashlib, "file_digest", side_effect=edit):
            with self.assertRaisesRegex(ValueError, "Model changed during verification"):
                self.read()
        self.assertFalse(weight_pins.has_pin(self.home, self.path, self.expected))
        self.assertEqual(self.read(), (hashlib.sha256(b"changed size").hexdigest(), 12))

    def test_windows_path_and_handle_can_report_different_ctimes(self):
        fstat = os.fstat
        change_time_offset = 1000

        def handle_info(fd):
            info = fstat(fd)
            if info.st_ino != original.st_ino:
                return info
            fields = {name: getattr(info, name) for name in
                      ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns", "st_mode")}
            fields["st_ctime_ns"] += change_time_offset
            return SimpleNamespace(**fields)

        original = self.path.stat()
        with (patch.object(weight_pins, "_WINDOWS", True),
              patch.object(weight_pins.os, "fstat", side_effect=handle_info),
              patch.object(hashlib, "file_digest", wraps=hashlib.file_digest) as hash_stream):
            self.assertEqual(self.read(), (self.expected, 6))
            self.assertEqual(self.read(), (self.expected, 6))
            self.assertTrue(weight_pins.has_pin(self.home, self.path, self.expected))
            hash_stream.assert_called_once()
            change_time_offset += 1000
            self.assertFalse(weight_pins.has_pin(self.home, self.path, self.expected))
            self.assertEqual(self.read(), (self.expected, 6))
            self.assertEqual(hash_stream.call_count, 2)

    def test_windows_refuses_a_handle_with_a_different_file_id(self):
        named = self.path.stat()
        other = SimpleNamespace(st_dev=named.st_dev, st_ino=named.st_ino + 1, st_size=named.st_size,
                                st_mtime_ns=named.st_mtime_ns, st_ctime_ns=named.st_ctime_ns)
        with patch.object(weight_pins, "_WINDOWS", True):
            with self.assertRaisesRegex(ValueError, "Model changed during verification"):
                weight_pins._open_identity(self.path, other)
