"""Verify pinned RIFE installation with in-memory responses."""

import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))

import install_rife
import model_records


def asset(path, data, **source):
    return {"path": path, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(), **source}


class InstallRifeTests(unittest.TestCase):
    def test_verifies_the_download_and_preserves_an_invalid_existing_file(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            row = asset("models/net.safetensors", b"numbers", url="https://example.invalid/net")
            with (patch.object(install_rife, "runtime_path", side_effect=lambda name: root / name),
                  patch.object(install_rife, "urlopen", side_effect=lambda *_, **__: io.BytesIO(b"another")) as fetch):
                with self.assertRaisesRegex(ValueError, "digest mismatch"):
                    install_rife.install(row)
                self.assertFalse((root / row["path"]).exists())
                fetch.side_effect = lambda *_, **__: io.BytesIO(b"numbers")
                installed = install_rife.install(row)
                self.assertEqual(installed.read_bytes(), b"numbers")
                fetch.reset_mock()
                self.assertEqual(install_rife.install(row), installed)
                installed.write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "digest mismatch"):
                    install_rife.install(row)
                self.assertEqual(installed.read_bytes(), b"changed")
                fetch.assert_not_called()

    def test_no_pickle_is_among_the_files(self):
        self.assertTrue(all(row["path"].endswith(".safetensors") for row in model_records.recipe("rife")["files"]))

    def test_install_checks_space_and_pins_local_python_environment(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            interpreter = root / "packages/rife/.venv/bin/python"
            data = b"numbers"
            lock = root / "rife.lock.json"
            url = "https://example.invalid/net"
            lock.write_text(json.dumps({"files": [asset("models/net.safetensors", data, url=url)]}))
            with (patch.object(install_rife, "LOCK", lock),
                  patch.object(model_records, "recipe", side_effect=lambda name: json.loads(lock.read_text())) as recipe,
                  patch.object(install_rife, "runtime_path", side_effect=lambda name: root / name),
                  patch.object(install_rife, "python_path", return_value=interpreter),
                  patch.object(install_rife, "urlopen", return_value=io.BytesIO(data)) as fetch,
                  patch.object(install_rife.subprocess, "run") as run,
                  patch.object(install_rife.shutil, "disk_usage") as storage,
                  patch.dict(install_rife.os.environ)):
                storage.return_value.free = 1024**3 - 1
                with self.assertRaisesRegex(OSError, "1 GiB"):
                    install_rife.main()
                run.assert_not_called()
                storage.return_value.free = 1024**3
                install_rife.main()
                fetch.assert_called_once_with(url, timeout=120)
                recipe.assert_called_with("rife")
                self.assertEqual((root / "models/net.safetensors").read_bytes(), data)
                expected_venv = ["uv", "venv", "--python", "3.12", interpreter.parents[1]]
                expected_install = ["uv", "pip", "install", "--python", interpreter, "--index",
                                    "https://download.pytorch.org/whl/cpu", "--index-strategy",
                                    "unsafe-best-match", "-r", root / "rife-requirements.txt"]
                self.assertEqual([c.args[0] for c in run.call_args_list], [expected_venv, expected_install])
                self.assertTrue(all(c.kwargs == {"check": True} for c in run.call_args_list))
                for key, value in (("TMPDIR", root / "data/artpipe/tmp"),
                                   ("UV_CACHE_DIR", root / "data/artpipe/cache/uv"),
                                   ("UV_LINK_MODE", "hardlink"), ("UV_PYTHON_DOWNLOADS", "never")):
                    self.assertEqual(install_rife.os.environ[key], str(value))
