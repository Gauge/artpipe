"""Exercise locked asset installation using synthetic HTTP responses."""

import hashlib
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, call, patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import fetch


class FetchTests(unittest.TestCase):
    def setUp(self):
        scratch = ROOT / "data/artpipe/tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory(dir=scratch)))
        self.dest = self.home / "models/sample.safetensors"
        self.part = self.dest.with_suffix(".safetensors.partial")
        self.row = dict(path="models/sample.safetensors", url="https://huggingface.co/example/fixture",
                        bytes=6, sha256=hashlib.sha256(b"abcdef").hexdigest())
        self.enterContext(patch.multiple(fetch, ROOT=self.home, runtime_home=self.home,
                                        runtime_path=lambda name: self.home / name))
        self.http = self.enterContext(patch.object(fetch.requests, "get"))
        self.sleep = self.enterContext(patch.object(fetch.time, "sleep"))
        self.enterContext(patch.object(fetch, "print", create=True))

    def response(self, data, status, byte_range=None):
        response = Mock(status_code=status, headers={"Content-Range": byte_range} if byte_range else {})
        response.iter_content.return_value = (data[:2], data[2:])
        self.http.return_value.__enter__.return_value = response
        return response

    def test_resumes_partial_then_verifies_and_renames(self):
        self.part.parent.mkdir()
        self.part.write_bytes(b"abc")
        response = self.response(b"def", 206, "bytes 3-5/6")
        fetch.download(self.row)
        self.assertEqual(self.dest.read_bytes(), b"abcdef")
        self.assertFalse(self.part.exists())
        self.http.assert_called_once_with(self.row["url"] + "?download=true",
                                          stream=True, timeout=(20, 90), headers={"Range": "bytes=3-"})
        response.iter_content.assert_called_once_with(1024**2)

    def test_http_ok_restarts_instead_of_appending_to_old_partial(self):
        self.part.parent.mkdir()
        self.part.write_bytes(b"zzz")
        self.response(b"abcdef", 200)
        fetch.download(self.row)
        self.assertEqual(self.dest.read_bytes(), b"abcdef")
        self.assertFalse(self.part.exists())

    def test_existing_matching_file_is_reused_and_mismatch_is_preserved(self):
        self.dest.parent.mkdir()
        self.dest.write_bytes(b"abcdef")
        fetch.download(self.row)
        self.dest.write_bytes(b"123456")
        with self.assertRaisesRegex(ValueError, "Existing file differs"):
            fetch.download(self.row)
        self.assertEqual(self.dest.read_bytes(), b"123456")
        self.http.assert_not_called()

    def test_wrong_range_or_digest_never_promotes_a_partial(self):
        self.part.parent.mkdir()
        self.part.write_bytes(b"abc")
        self.response(b"def", 206, "bytes 2-4/6")
        with self.assertRaisesRegex(ValueError, "unexpected byte range"):
            fetch.download(self.row)
        self.assertEqual(self.part.read_bytes(), b"abc")
        self.response(b"123456", 200)
        with self.assertRaisesRegex(ValueError, "Digest mismatch"):
            fetch.download(self.row)
        self.assertFalse(self.dest.exists())

    def test_retries_transport_failures_and_rejects_other_install_roots(self):
        self.http.side_effect = fetch.requests.ConnectionError("offline")
        with self.assertRaisesRegex(OSError, "download failed: sample.safetensors"):
            fetch.download(self.row)
        self.assertEqual(self.http.call_count, 5)
        self.assertEqual(self.sleep.call_args_list, [call(1), call(2), call(4), call(8), call(16)])
        with patch.object(fetch, "runtime_home", self.home / "other"):
            with self.assertRaisesRegex(ValueError, "runtime checkout"):
                fetch.download(self.row)
        for row in (dict(self.row, url="https://example.invalid/asset"),
                    dict(self.row, path="../outside.safetensors")):
            with self.subTest(row=row), patch.object(fetch, "runtime_path", side_effect=lambda p: (self.home / p).resolve()):
                with self.assertRaisesRegex(ValueError, row["path"].replace(".", r"\.")):
                    fetch.download(row)
        self.assertEqual(self.http.call_count, 5)
