"""Offline checks for the opt-in style sample."""
import argparse
import json
from pathlib import Path
import runpy
import unittest


class BatteryTest(unittest.TestCase):
    def test_recovered_cutout_uses_shared_run(self):
        from unittest.mock import patch
        runpy.run_path(str(Path(__file__).with_name("battery") / "run.py"))
        import comfy_graphs
        import video
        import visual

        saved = "output/artpipe/battery-test-run/cutout/pass-01.png"
        home = comfy_graphs.code_root / "data" / "test-shared-home"

        with patch.object(comfy_graphs, "runtime_home", home):
            with patch.object(video, "graph", side_effect=lambda j, resolve: resolve(j["input"])):
                self.assertEqual(comfy_graphs.build({"kind": "video", "input": saved}), home / saved)
                self.assertEqual(comfy_graphs.build({"kind": "video", "input": "@cutout"}), Path("@cutout"))
            with patch.object(visual, "visual", side_effect=lambda j, d, resolve, render: resolve(j["input"])):
                self.assertEqual(comfy_graphs.build({"kind": "upscale", "method": "esrgan", "input": saved}), home / saved)

    def test_catalog(self):
        runner = runpy.run_path(str(Path(__file__).with_name("battery") / "run.py"))
        import corpus
        import regress

        catalog = json.loads(runner["CATALOG"].read_text())
        cases = catalog["cases"]
        self.assertEqual(len({row["id"] for row in cases}), len(cases))
        parser = argparse.ArgumentParser()
        regress.add_parser(parser.add_subparsers())
        args = parser.parse_args(["regress", "--battery", "--list"])
        sample = regress.command(args, None, None, {})["cases"]
        self.assertEqual([r["id"] for r in sample], [r["id"] for r in cases if r["sample"]])
        import model_profiles as profiles
        stepped = {s["kind"] for r in cases for s in r["job"]["steps"]}
        self.assertEqual({k for r in sample for k in r["kinds"]},
                         stepped | {profiles.ALIAS_OF[k] for k in stepped if k in profiles.ALIAS_OF})
        for row in cases:
            job = row["job"]
            self.assertEqual(job["name"], "battery")
            self.assertIs(type(job["seed"]), int)
            self.assertGreater(row["seconds"], 0)
            self.assertTrue(row["backend"] and job["steps"])
            seen = set()
            for step in job["steps"]:
                self.assertNotIn(step["kind"], {"godotcheck", "enginepack", "writing", "assemble", "cutaway"})
                self.assertNotIn(step["id"], seen)
                inputs = step.get("input", [])
                for value in inputs if isinstance(inputs, list) else [inputs]:
                    if value not in catalog["fixtures"]:
                        self.assertIn(value.split("/")[0].removeprefix("@"), seen)
                seen.add(step["id"])
        prompts = list(runner["prompts"](cases))
        self.assertEqual(len({p["id"] for p in prompts}), len(prompts))
        for prompt in prompts:
            for name in [prompt["id"], *prompt["kinds"], *prompt["tags"]]:
                self.assertTrue(corpus.NAME.fullmatch(name), name)
        self.assertTrue({"music", "voice", "sfx", "character", "icon", "prop"}
                        <= {p["kinds"][0] for p in prompts})
