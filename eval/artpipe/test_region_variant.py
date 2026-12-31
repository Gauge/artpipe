"""Region variants: registration, exact paste, part cutting and the boundary report. No model runs: the renderer
is replaced by one that shifts and tints the crop and paints a known object."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import region_variant as rv  # noqa: E402


class PlanWeights(unittest.TestCase):
    def test_selected_engine_weights_include_inpaint_and_edit_components(self):
        from main import locks
        from steer import dependencies

        step = {"kind": "region_variant", "input": "source.png", "prompt": "Blue glaze", "box": [0, 0, 32, 32]}
        cases = {
            "zimage": "Z-Image-Turbo-Fun-Controlnet-Union-2.1-2602-8steps.safetensors",
            "qwenedit": "qwen_image_edit_2511_int8_convrot.safetensors",
        }
        for engine, expected in cases.items():
            with self.subTest(engine=engine):
                files = dependencies([dict(step, engine=engine)], locks())["files"]
                self.assertIn(expected, {Path(row["path"]).name for row in files})


def scene(h=256, w=320, seed=1):
    rng = np.random.default_rng(seed)
    img = cv2.resize(rng.integers(40, 215, (h // 16, w // 16, 3), dtype=np.uint8), (w, h), interpolation=cv2.INTER_CUBIC)
    for _ in range(14):
        p = rng.integers(0, [w, h], (2, 2))
        cv2.line(img, tuple(int(v) for v in p[0]), tuple(int(v) for v in p[1]), (20, 20, 30), 2, cv2.LINE_AA)
    return img


def moved(img, dx, dy, tint=0):
    m = np.array([[1, 0, dx], [0, 1, dy]], np.float32)
    out = cv2.warpAffine(img, m, img.shape[1::-1], flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    return np.clip(out.astype(int) + tint, 0, 255).astype(np.uint8)


class Register(unittest.TestCase):
    def setUp(self):
        self.src = scene()
        self.region = np.zeros(self.src.shape[:2], bool)
        self.region[90:160, 120:200] = True

    def test_known_shift_and_tint_are_undone(self):
        for dx, dy in ((2.5, -1.5), (-4, 3), (0.4, 0.3)):
            raw = moved(self.src, dx, dy, tint=6)
            raw[self.region] = (200, 40, 40)
            out, facts = rv.register(raw, self.src, self.region)
            self.assertAlmostEqual(facts["shift_px"], float(np.hypot(dx, dy)), delta=0.25)
            self.assertLess(facts["residual_px"], 0.2)
            self.assertLess(facts["ring_after"], facts["ring_before"])

    def test_aligned_render_is_left_alone(self):
        out, facts = rv.register(self.src.copy(), self.src, self.region)
        self.assertLess(facts["residual_px"], 0.05)
        self.assertLessEqual(int(np.abs(out.astype(int) - self.src).max()), 1)

    def test_flat_surroundings_are_reported(self):
        flat = np.full_like(self.src, 128)
        _, facts = rv.register(flat, flat, self.region)
        self.assertIn("flat", facts["reason"])

    def test_measure_only_returns_the_input(self):
        raw = moved(self.src, 3, 0)
        out, facts = rv.register(raw, self.src, self.region, apply=False)
        self.assertIs(out, raw)
        self.assertAlmostEqual(facts["residual_px"], 3, delta=0.25)


class Boundary(unittest.TestCase):
    def test_contact_and_spill(self):
        src = np.full((100, 100, 3), 120, np.uint8)
        region = np.zeros((100, 100), bool)
        region[30:70, 30:70] = True
        inside, cut = src.copy(), src.copy()
        inside[40:60, 40:60] = (220, 30, 30)
        cut[20:60, 40:60] = (220, 30, 30)          # goes on above the region
        self.assertEqual(rv.boundary(src, inside, region), {"touch": 0.0, "spill": 0.0, "sides": []})
        got = rv.boundary(src, cut, region)
        self.assertEqual(got["sides"], ["top"])
        self.assertGreater(got["spill"], 0.1)
        flush = src.copy()
        flush[30:60, 40:60] = (220, 30, 30)        # stops exactly at the edge
        got = rv.boundary(src, flush, region)
        self.assertGreater(got["touch"], 0.1)
        self.assertEqual(got["spill"], 0.0)


class Run(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.src = scene()
        Image.fromarray(self.src).save(self.tmp / "in.png")
        self.mask = np.zeros(self.src.shape[:2], np.uint8)
        self.mask[90:160, 120:200] = 255
        Image.fromarray(self.mask).save(self.tmp / "mask.png")
        self.calls = 0

    def go(self, size=20, **step):
        dest = self.tmp / f"out{self.calls}"
        dest.mkdir()

        def render(graph):
            self.calls += 1
            crop = sorted(dest.glob("work/*/crop/input.png"))[-1]
            given = np.asarray(Image.open(crop).convert("RGB"))
            raw = moved(given, 2, -1, tint=5)
            cy, cx = given.shape[0] // 2, given.shape[1] // 2
            cv2.rectangle(raw, (cx - size, cy - size), (cx + size, cy + size), (230, 30, 30 + self.calls), -1)
            path = self.tmp / f"raw{self.calls}.png"
            if (crop.parent / "source.png").is_file():      # inpaint: the padded crop at the model's size
                size0 = Image.open(crop.parent / "source.png").size
                h, w = given.shape[:2]
                raw = np.pad(raw, ((0, -h % 16), (0, -w % 16), (0, 0)), mode="edge")
                Image.fromarray(raw).resize(size0, Image.Resampling.LANCZOS).save(path)
                return path
            Image.fromarray(raw).resize((given.shape[1] * 2, given.shape[0] * 2), Image.Resampling.LANCZOS).save(path)
            return path

        job = {"input": "in.png", "mask": "mask.png", "prompt": "a red box", "seed": 5, "id": "v", **step}
        path = rv.run_variants(job, dest, lambda p: self.tmp / p, render)
        return json.loads(path.read_text()), dest

    def test_variants_are_exact_outside_and_recompose(self):
        doc, dest = self.go(count=2)
        self.assertEqual([v["seed"] for v in doc["variants"]], [5, 6])
        self.assertEqual(rv.measure(dest / "variants.json"), {"outside_unchanged": True, "part_recomposes": True})
        for v in doc["variants"]:
            part = np.asarray(Image.open(dest / v["part"]))
            comp = np.asarray(Image.open(dest / v["composite"]).convert("RGB"))
            self.assertEqual(part.shape, (*self.src.shape[:2], 4))
            out = part[..., 3] == 0
            np.testing.assert_array_equal(comp[out], self.src[out])
            self.assertGreater(v["checks"]["changed_share"], 0.1)
            self.assertLess(v["checks"]["registration"]["residual_px"], 0.3)
            self.assertAlmostEqual(v["pivot"][0], 160, delta=0.5)

    def test_inpaint_engines_are_measured_and_not_moved(self):
        for engine in ("sdxl", "klein_inpaint"):
            doc, dest = self.go(engine=engine)
            checks = doc["variants"][0]["checks"]
            self.assertEqual(rv.measure(dest / "variants.json"), {"outside_unchanged": True, "part_recomposes": True})
            self.assertEqual(checks["registration"]["method"], "measured")
            self.assertAlmostEqual(checks["registration"]["shift_px"], 5 ** 0.5, delta=0.4)

    def test_grow_makes_room_and_the_edge_report_says_when_it_was_needed(self):
        tight, _ = self.go(size=60)
        roomy, _ = self.go(size=60, grow=50)
        self.assertGreater(tight["variants"][0]["checks"]["boundary"]["spill"], 0.5)
        self.assertEqual(roomy["variants"][0]["checks"]["boundary"]["spill"], 0.0)
        self.assertEqual(roomy["grow"], 50)

    def test_layer_with_plate_and_without(self):
        rgba = np.dstack([self.src, np.where(self.mask > 0, 255, 0).astype(np.uint8)])
        Image.fromarray(rgba).save(self.tmp / "layer.png")
        doc, dest = self.go(input="layer.png")
        part = np.asarray(Image.open(dest / doc["variants"][0]["part"]))
        self.assertTrue((part[..., 3][self.mask == 0] == 0).all())
        doc, dest = self.go(input="layer.png", plate="in.png", grow=10)
        self.assertEqual(doc["variants"][0]["checks"]["outside_changed"], 0)
        self.assertLessEqual(doc["variants"][0]["checks"]["recomposite_max"], 1)

    def test_bad_steps(self):
        for step, text in (({"box": [0, 0, 9, 9]}, "one region"), ({"cut": "object"}, "object"),
                           ({"engine": "nope"}, "engine"), ({"count": 0}, "count"), ({"recipe": {"x": 1}}, "unknown")):
            with self.assertRaisesRegex(ValueError, text):
                rv.check({"input": "a", "mask": "b", "prompt": "c", **step})
        for bad, text in (
            ({"box": []}, "box must be"),
            ({"part": ""}, "part must be"),
            ({"part": {"points": []}}, "part must be"),
            ({"mask": "   "}, "mask must be"),
            ({"part": "hat", "cut": "object", "object": "  "}, "object must be"),
        ):
            with self.assertRaisesRegex(ValueError, text):
                rv.check({"input": "a", "prompt": "c", **bad})

    def test_only_a_region_found_by_name_grows_on_its_own(self):
        self.assertEqual(rv.growth({"part": "toolbox"}, (832, 1216)), 8)
        self.assertEqual(rv.growth({"part": "toolbox", "grow": 0}, (832, 1216)), 0)
        self.assertEqual(rv.growth({"part": "toolbox"}, (300, 200)), 4)
        self.assertEqual([rv.growth({k: "x"}, (832, 1216)) for k in ("mask", "box")], [0, 0])
        import repaint
        core = Image.fromarray(self.mask)
        with mock.patch.object(repaint, "resolve_selection", return_value=core) as found:
            before, after = rv.region_masks({"input": "in.png", "part": "toolbox"}, None, core.size, self.tmp)
        self.assertEqual(found.call_args.args[0]["element"], "toolbox")
        self.assertEqual(np.argwhere(before).min(0)[0] - np.argwhere(after).min(0)[0], 4)

    def test_recipe_applies_only_to_its_own_engine(self):
        recipe = {"engine": "sdxl", "prompt": "oil painting", "cfg": 5, "steps": 30}
        sub, facts = rv.render_step({"input": "a", "prompt": "a hat", "engine": "sdxl", "recipe": recipe}, 3)
        self.assertEqual((sub["cfg"], sub["steps"], sub["prompt"]), (5, 30, "a hat, oil painting"))
        self.assertEqual(facts["ignored"], [])
        from capabilities.region_variant import plan
        step = {"input": "a", "prompt": "Open the door.", "engine": "klein"}
        self.assertEqual(rv.render_step(step, 3)[0]["prompt"], "Open the door. " + plan.added_words(step)["added"])
        alone = {**step, "keep_words": False, "recipe": recipe}
        self.assertEqual((rv.render_step(alone, 3)[0]["prompt"], plan.added_words(alone)), ("Open the door.", None))
        self.assertIsNone(plan.added_words({**step, "engine": "sdxl"}))
        self.assertEqual(plan.added_words({**step, "engine": "sdxl", "recipe": recipe})["added"], "oil painting")
        sub, facts = rv.render_step({"input": "a", "prompt": "a hat", "engine": "klein", "recipe": recipe}, 3)
        self.assertNotIn("cfg", sub)
        self.assertEqual(facts["ignored"], ["cfg", "prompt", "steps"])


if __name__ == "__main__":
    unittest.main()
