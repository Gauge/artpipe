"""The redrawn form of `relight`: the wording, the drift measure, and the block with a stand-in for the model."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "artpipe"))
import relight_redraw as rr  # noqa: E402

LEFT = [{"direction": [-1, 0.2, 0.4]}]


def picture(n=160):
    rng = np.random.default_rng(4)
    tiles = np.repeat(np.repeat(rng.integers(60, 200, (n // 8, n // 8, 3)), 8, 0), 8, 1)
    return np.uint8(tiles)


class Words(unittest.TestCase):
    def test_side_colour_and_shadow_are_named(self):
        text = rr.words([{"direction": [0.8, 0.25, 0.4], "colour": "#ffa050"}], [0.12, 0.13, 0.22], (100, 100))
        for part in ("soft orange light from the right side", "face left fall into soft pale blue shadow",
                     "shadows fall to the left", "outside the picture"):
            self.assertIn(part, text)
        self.assertNotIn("sun", text)       # the word makes the model draw one

    def test_position_and_lights_from_behind(self):
        near = rr.words([{"position": [5, 50, 20]}], 0, (100, 100))
        self.assertIn("from the left side", near)
        self.assertIn("bright rim", rr.words([{"direction": [0.3, 0.5, -1]}], 0.2, (100, 100)))
        self.assertNotIn("Add", rr.words([*LEFT, {"direction": [1, 0, 0], "intensity": 0}], 0, (100, 100)))


class Drift(unittest.TestCase):
    def test_new_light_is_no_drift_and_new_things_are(self):
        src = picture()
        lit = np.uint8(src * np.linspace(1.2, 0.35, src.shape[1])[None, :, None])
        same = rr.drift(src, lit)
        self.assertGreater(same["same_detail"], 0.95)
        self.assertEqual(rr.warnings({**same, "light_left_right": rr.sides(src, lit)}, LEFT, (160, 160)), [])
        other = rr.drift(src, np.uint8(src[::-1]))
        note = rr.warnings({**other, "light_left_right": [1.0, 1.0]}, LEFT, (160, 160))
        self.assertIn("changed more than the light", note[0])

    def test_light_on_the_wrong_side_is_said(self):
        src = picture()
        wrong = np.uint8(src * np.linspace(0.3, 1, src.shape[1])[None, :, None])
        facts = {"same_detail": 1.0, "lost": 0.0, "moved_px": 0.0, "light_left_right": rr.sides(src, wrong)}
        self.assertIn("from the right, not from where it was asked", rr.warnings(facts, LEFT, (160, 160))[0])

    def test_glare_that_wipes_things_out_is_said(self):
        src = np.random.default_rng(1).integers(40, 180, (160, 160, 3), np.uint8)
        glare = src.copy()
        glare[60:100, :50] = 255      # 2000 of 25600 pixels
        facts = {"same_detail": 1.0, "lost": 0.0, "moved_px": 0.0, "light_left_right": [2.0, 1.0]}
        self.assertEqual(rr.burnt(np.full_like(src, 250), np.full_like(src, 255)), 0.0)      # white before is no loss
        note, = rr.warnings({**facts, "burnt": rr.burnt(src, glare)}, LEFT, (160, 160))
        self.assertIn("Glare turned 8% of the picture white", note)

    def test_a_large_source_keeps_its_fine_detail(self):
        src = np.uint8(np.random.default_rng(1).integers(90, 160, (400, 400, 1)) * np.ones(3))
        small = np.asarray(Image.fromarray(src).resize((100, 100), Image.Resampling.BOX).resize((400, 400), Image.Resampling.BICUBIC))
        out = rr.finish(src, small, (100, 100))
        self.assertGreater(np.corrcoef(out.ravel(), src.ravel())[0, 1], 0.95)
        np.testing.assert_array_equal(rr.finish(src, small, (400, 400)), small)


class Block(unittest.TestCase):
    def test_the_drawing_replaces_relit_and_keeps_alpha_and_the_computed_picture(self):
        from capabilities.relight import plan, run

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            art = np.dstack([picture(), np.full((160, 160), 255, np.uint8)])
            art[:30, :, 3] = 0
            Image.fromarray(art).save(tmp / "in.png")
            seen = {}

            def model(step, folder, resolve, render):
                seen.update(step)
                with Image.open(step["input"]) as im:
                    Image.fromarray(np.uint8(np.asarray(im.convert("RGB")) * 0.6)).save(folder / "pass-01.png")
                return folder / "pass-01.png"
            step = {"kind": "relight", "input": str(tmp / "in.png"), "lights": LEFT, "ambient": [0.2] * 3, "engine": "redraw",
                    "seed": 5}
            dest = tmp / "out"
            dest.mkdir()
            with patch("visual.visual", model):
                out = run.run(step, dest, lambda p: Path(p), None)
            drawn = np.asarray(Image.open(out))
            np.testing.assert_array_equal(drawn[..., 3], art[..., 3])
            doc = json.loads((dest / "relight.json").read_text(encoding="utf-8"))
            self.assertEqual((seen["seed"], doc["redraw"]["seed"]), (5, 5))
            self.assertEqual(len(seen["references"]), 1)
            self.assertTrue((dest / "computed.png").is_file())
            self.assertIsInstance(run.warnings(step, dest), list)
        self.assertEqual(plan.needs(step)["group"], "comfy/klein")
        self.assertEqual(plan.outputs({}), {})
        self.assertEqual(plan.needs({}), {})


if __name__ == "__main__":
    unittest.main()
