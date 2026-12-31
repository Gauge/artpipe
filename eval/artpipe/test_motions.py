"""Offline checks for the reviewed motion catalog and its local cache."""
import hashlib
import io
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))

import motions


class MotionTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = self.home / "models/motions/kaykit-1.glb"
        self.payload = b"glTF"
        self.enterContext(patch.multiple(
            motions, SIZE=4, SHA256=hashlib.sha256(self.payload).hexdigest(),
        ))
        self.open_url = self.enterContext(patch(
            "urllib.request.urlopen", side_effect=AssertionError("unexpected network request"),
        ))

    def test_catalog_and_resolve(self):
        self.assertEqual(motions.command(self.home, "list", None), {
            "ok": True, "motions": {"idle": "Idle", "walk": "Walking_A",
                                    "run": "Running_A", "cheer": "Cheer"},
            "license": "CC0-1.0", "installed": False,
        })
        info = motions.command(self.home, "info", "walk")
        self.assertEqual(info, {
            "ok": True, "id": "walk", "clip": "Walking_A", "author": "Kay Lousberg",
            "license": "CC0-1.0", "source": motions.SOURCE,
            "terms": motions.RELEASE + "LICENSE.txt", "bytes": 4,
            "sha256": hashlib.sha256(self.payload).hexdigest(),
            "installed": False, "path": str(self.path),
        })
        with self.assertRaisesRegex(ValueError, "Unknown motion"):
            motions.resolve(self.home, "jump")
        with self.assertRaisesRegex(ValueError, "motions list"):
            motions.command(self.home, "list", "walk")
        with self.assertRaisesRegex(FileNotFoundError, "motions fetch walk"):
            motions.resolve(self.home, "walk")

        self.path.parent.mkdir(parents=True)
        self.path.write_bytes(self.payload)
        self.assertEqual(motions.resolve(self.home, "run"), self.path)
        self.assertTrue(motions.command(self.home, "list", None)["installed"])
        self.assertTrue(motions.command(self.home, "info", "walk")["installed"])
        for invalid in (b"glT", b"GLTF"):
            self.path.write_bytes(invalid)
            for action, name in (("list", None), ("info", "walk"), ("fetch", "walk")):
                with self.subTest(invalid=invalid, action=action):
                    with self.assertRaisesRegex(ValueError, "Unexpected motion size or SHA-256"):
                        motions.command(self.home, action, name)

    def test_fetch_checks_space_and_publishes_only_verified_bytes(self):
        with patch.object(motions.shutil, "disk_usage", return_value=SimpleNamespace(free=3)):
            with self.assertRaisesRegex(OSError, "Not enough free disk space"):
                motions.fetch(self.path)
        self.open_url.assert_not_called()
        with patch.object(motions.shutil, "disk_usage", return_value=SimpleNamespace(free=4)):
            self.open_url.side_effect = None
            self.open_url.return_value = io.BytesIO(b"glTFextra")
            with self.assertRaisesRegex(ValueError, "Unexpected motion size"):
                motions.fetch(self.path)
            self.assertEqual(list(self.path.parent.iterdir()), [])
            self.open_url.return_value = io.BytesIO(self.payload)
            self.assertTrue(motions.command(self.home, "fetch", "idle")["installed"])
            self.open_url.assert_called_with(motions.SOURCE, timeout=90)
        self.assertEqual(self.path.read_bytes(), self.payload)
        self.open_url.reset_mock(side_effect=True)
        self.open_url.side_effect = AssertionError("cached motion must not be downloaded again")
        motions.fetch(self.path)
        self.open_url.assert_not_called()

    def test_motion_path_cannot_escape_home(self):
        outside = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (self.home / "models").symlink_to(outside, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "under the runtime home"):
            motions.file(self.home)

    def test_bare_motions_cli_lists_its_actions(self):
        import json
        import main

        with patch.object(sys, "argv", ["art", "motions"]), patch("builtins.print") as output:
            self.assertEqual(main.cli(), 1)
        answer = json.loads(output.call_args.args[0])
        self.assertEqual(answer["code"], "invalid_request")
        self.assertEqual(answer["valid"], ["list", "show", "fetch"])
        self.assertEqual(answer["fix_cmd"], "./art motions list")
        for action in ("list", "show", "fetch"):
            self.assertIn(action, answer["error"])
