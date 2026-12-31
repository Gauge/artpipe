"""Verify review replay plans and path remapping without running Artpipe jobs."""

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]


class ShowcaseReplayTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        spec = importlib.util.spec_from_file_location("showcase_replay", ROOT / "tools/dev/showcase/replay.py")
        self.module = importlib.util.module_from_spec(spec)
        with patch.dict(os.environ, ARTPIPE_HOME=str(self.home), SHOWCASE_WORK="review", ARTPIPE_ART="art-stub"):
            spec.loader.exec_module(self.module)
        self.module.WT = self.home / "checkout"

    def write(self, path, contents):
        full = self.home / path
        full.parent.mkdir(parents=True, exist_ok=True)
        full.write_text(contents)
        return full

    def test_localize_mirrors_alias_and_existing_inputs_only(self):
        replay = self.module
        self.write("output/showcase/_envmeshes/kit/source.glb", "mesh")
        self.write("data/local.png", "original")
        self.write("checkout/data/local.png", "already in the checkout")
        copied = {}
        value = {"steps": ["output/envmeshes/kit/source.glb", "data/local.png", 3,
                           "output/artpipe/run/preview.png", "@source", "input/missing.png"]}
        updated = replay.localize(value, copied)
        mapped = updated["steps"][0]
        self.assertEqual(updated["steps"][1:], value["steps"][1:])
        self.assertEqual(mapped, "output/review/showfresh/mirror/output/envmeshes/kit/source.glb")
        self.assertEqual((self.home / mapped).read_text(), "mesh")
        self.assertEqual(copied, {"output/envmeshes/kit/source.glb": "output/showcase/_envmeshes/kit/source.glb"})

    def test_removed_plan_options_and_remapped_output_are_persisted(self):
        replay = self.module
        manifest = "output/artpipe/old-1234/manifest.json"
        job = {"steps": [{"id": "asset", "kind": "lathe", "old_knob": 2}]}
        self.write(manifest, json.dumps({"job": job}))
        path = "output/artpipe/new-4567/asset/prop.glb"
        self.write(path, "output")
        attempts = []

        def invoke(command, **kwargs):
            self.assertEqual(command[0], "art-stub")
            self.assertEqual(kwargs["cwd"], replay.WT)
            if command[1] == "plan":
                attempts.append(json.loads(command[2]))
                if len(attempts) == 1:
                    return subprocess.CompletedProcess(command, 1, "", "asset: unsupported keys ['old_knob']")
                self.assertEqual(command[3:], ["--save", "rp_old-1234_123456_1"])
                return subprocess.CompletedProcess(command, 0, "{}", "")
            self.assertEqual(command, ["art-stub", "run", "data/artpipe/jobs/rp_old-1234_123456_1.json"])
            kwargs["stdout"].write('{"manifest":"output/artpipe/new-4567/manifest.json"}\n')
            return subprocess.CompletedProcess(command, 0)

        with (patch.object(replay.subprocess, "run", side_effect=invoke) as call,
              patch.object(replay.time, "time", side_effect=[100., 101.5]),
              patch.object(replay.time, "strftime", return_value="123456")):
            record = replay.run(manifest)
            self.assertEqual(replay.run(manifest), record)
        self.assertEqual(attempts, [job, {"steps": [{"id": "asset", "kind": "lathe"}]}])
        self.assertEqual(call.call_count, 3)
        self.assertEqual(record, {"old": "old-1234", "mirrored": {}, "dropped": ["asset.old_knob"],
                                  "ok": True, "stage": "run", "new": "new-4567", "error": None, "seconds": 1.5})
        self.assertEqual(replay.state(), {"old-1234": record})
        self.assertEqual(replay.remap("output/artpipe/old-1234/asset/prop.glb", replay.state()), path)
        self.assertIsNone(replay.remap("output/artpipe/old-1234/absent", replay.state()))
        self.assertEqual(replay.remap("input/local.png", replay.state()), "input/local.png")
