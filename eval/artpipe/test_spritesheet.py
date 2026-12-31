"""Exercise spritesheet planning, frame references, recovery and delivery."""
import contextlib
import io
import json
from pathlib import Path
import sys
import unittest
from unittest import mock

from video_fixtures import ClipFixture

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import main
import runs
import vid2sheet


class SpritesheetTests(ClipFixture, unittest.TestCase):
    def run_job(self, job):
        with (
            mock.patch.object(main, "ROOT", self.root),
            mock.patch.object(main, "OUT", self.root / "output/artpipe"),
            mock.patch("execution.fingerprint", return_value={}),
            mock.patch.object(main, "api", side_effect=AssertionError("unexpected server request")),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            return main.run(job)

    def test_spritesheet_goal_and_bundle(self):
        clip = self.clip("#00ff00").name
        single = self.run_job({"goal": "spritesheet", "input": clip, "fps": 8, "loop": True, "alpha": "key"})
        self.assertTrue(single["ok"])
        self.assertEqual(list(single["results"]), ["asset"])
        with self.assertRaisesRegex(ValueError, "stops after its vid2sheet step"):
            main.plan({"goal": "spritesheet", "input": clip, "atlas": {"columns": 4}})
        job = {"steps": [
            {"id": "asset", "kind": "vid2sheet", "input": clip, "fps": 8, "loop": True, "alpha": "key", "anchor": "bottom-center"},
            {"id": "asset_atlas", "kind": "atlas", "input": "@asset/frames.json", "columns": 4},
            {"id": "asset_flipbook", "kind": "flipbook", "input": "@asset_atlas/atlas.json", "name": "walk"},
        ]}
        result = self.run_job(job)
        self.assertTrue(result["ok"])
        paths = result["results"]
        info = self.check_frames(self.root / paths["asset"], 2)
        data = json.loads((self.root / paths["asset_flipbook"]).read_text())
        self.assertEqual(data["name"], "walk")
        self.assertEqual(data["timeline"]["count"], info["count"])
        self.assertEqual(data["timeline"]["fps"], info["fps"])
        self.assertEqual(data["blend"], "normal")
        self.assertTrue(data["loop"])
        self.assertEqual(data["pivot"], [0.5, 44 / 46])
        # Stage a legacy local manifest into a separate shared review store.
        home = self.root / "runtime"
        record = runs.Run(self.root, result["manifest"], home=home)
        self.assertTrue(record.verified("asset_atlas", "preview.webp").is_file())
        bundle = record.bundle(list(paths))
        review = home / bundle["review"]
        self.assertFalse((self.root / "output/review").exists())
        defaults, frames = vid2sheet.read_sequence(review.parent / "asset/frames.json")
        self.assertEqual(len(frames), 2)
        self.assertEqual(defaults["pivot"], data["pivot"])

    def test_frame_references_and_recovery(self):
        job = {"steps": [
            {"id": "clip", "kind": "vid2sheet", "input": self.clip(suffix=".webm").name,
             "fps": 8, "max_frames": 4},
            {"id": "cut", "kind": "vid2sheet", "input": "@clip/frames", "fps": 8,
             "start": 0.125, "end": 0.5, "max_frames": 2},
            {"id": "sheet", "kind": "atlas", "input": "@cut", "fps": 12, "preview": False},
        ]}
        result = self.run_job(job)
        record = runs.Run(self.root, result["manifest"], home=self.root)
        atlas = json.loads(record.verified("sheet", "atlas.json").read_text())
        self.assertEqual(len(atlas["frames"]), 2)
        self.assertEqual(atlas["meta"]["fps"], 12)  # Explicit overrides take priority.
        # Simulate recovery from the checkpoint immediately before packing.
        record.state["state"] = "failed"
        record.done.pop("sheet")
        pending = record.remaining()
        with mock.patch.object(main, "ROOT", self.root), mock.patch.dict(sys.modules, {"PIL": None}):
            self.assertTrue(main.plan(pending)["ok"])
        record.verified("cut", "frames/0000.png").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "changed output"):
            record.remaining()

    def test_chroma_key_scales_at_256_1024_and_4096(self):
        import numpy as np
        from PIL import Image
        import vid2sheet

        for side in (256, 1024, 4096):
            h = 32
            ramp_w = max(3, round(0.01 * side))
            mid = side // 2
            alpha = np.zeros((h, side), dtype=np.float32)
            alpha[:, :mid] = 1.0
            alpha[:, mid:mid + ramp_w] = np.linspace(0.9, 0.1, ramp_w, dtype=np.float32)[None, :]
            fg = np.array([200.0, 40.0, 40.0], dtype=np.float32)
            bg = np.array([0.0, 255.0, 0.0], dtype=np.float32)
            rgb = np.rint(alpha[..., None] * fg + (1.0 - alpha[..., None]) * bg).astype(np.uint8)
            rgba = np.dstack([rgb, np.full((h, side), 255, dtype=np.uint8)])
            out = np.asarray(vid2sheet._chroma_key(Image.fromarray(rgba, "RGBA"), (0, 255, 0), 0.12))
            green_fringe = (out[..., 3] == 255) & (out[..., 1] > 80)
            self.assertEqual(int(green_fringe.sum()), 0, f"side={side}")
