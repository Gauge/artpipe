import sys
from pathlib import Path
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from capabilities.maskparts import plan, run
from registry import PLUGINS


class MaskTests(unittest.TestCase):
    def test_fill_budget_covers_cold_sdxl_measurement(self):
        resources = PLUGINS["maskparts"]["resources"]
        self.assertEqual(resources["vram_mib"], 10196 + 1068)
        self.assertEqual(resources["ram_mib"], 7663 + 1553)

    def test_moving_joint_only(self):
        distance = np.tile([4, 3, 2, 1, 0, 0, 0, 0, 1], (8, 1))
        for radius, dy in ((1, -2), (2, 1), (3, 4)):
            ring = run.overlap(distance, [0, 2, 5, 4], radius, (1, dy))
            self.assertEqual(ring.getbbox(), (4-radius, 2+dy, 4, 4+dy))
            self.assertEqual(ring.histogram()[255], 2*radius)
        with self.assertRaises(ValueError):
            plan.validate({"parts": {"arm": {"box": [0, 0, 3, 4], "margin": 2}}})

    def test_a_dotted_mask_becomes_calm_and_keeps_real_holes(self):
        solid = np.zeros((80, 80), bool)
        solid[20:60, 20:60] = True
        solid[35:43, 35:43] = False                     # a real opening
        dotted = solid.copy()
        dotted[22:32:3, 22:58:3] = False                # doubt inside the part
        dotted[5, 5] = dotted[70, 12] = True            # dust outside it
        got = np.asarray(run.tidy(Image.fromarray(dotted.astype(np.uint8) * 255))) > 0
        self.assertFalse(got[:15].any() or got[65:].any() or got[37:41, 37:41].any())
        self.assertTrue(got[21:33, 22:58].all())
        self.assertLess((got != solid).sum(), 12)

    def test_a_box_that_does_not_surround_one_thing_is_named(self):
        parts = {"lamp": {"box": [10, 10, 50, 50]}, "half": {"box": [0, 0, 80, 40]}}
        masks = [Image.new("L", (80, 80)) for _ in parts]
        masks[0].paste(255, (12, 12, 48, 50))
        masks[1].paste(255, (30, 2, 45, 20))
        notes = run.poor_boxes(parts, masks)
        self.assertEqual(len(notes), 1)
        self.assertIn("half", notes[0])

    def test_a_mask_in_rags_is_named_although_it_fills_its_box(self):
        yy, xx = np.mgrid[:200, :200]
        whole = np.hypot(yy - 100, xx - 100) < 90
        ring = whole & (np.hypot(yy - 100, xx - 100) > 40)             # a wide opening is part of the shape
        rags = whole & ~((yy > 80) & (yy % 12 < 4) & (xx % 14 < 9))
        halves = whole & (np.abs(xx - 100) > 12)
        parts = {name: {"box": [10, 10, 190, 190]} for name in ("whole", "ring", "rags", "halves")}
        notes = run.poor_boxes(parts, [Image.fromarray(m.astype(np.uint8) * 255) for m in (whole, ring, rags, halves)])
        self.assertEqual([n.split(":")[0] for n in notes], ["rags", "halves"])
        self.assertIn("torn", notes[0])

    def test_segmenter_is_independent_of_paint(self):
        for segmenter in ("tiny", "small"):
            options = {"parts": {}, "segmenter": segmenter, "engine": "anime"}
            self.assertEqual(plan.needs(options)["group"], "cpu")
            rows = plan.weights(options, [])
            self.assertEqual({row["group"] for row in rows}, {"sam2.1-hiera-" + segmenter})
            self.assertEqual(sum(r["path"].endswith(".safetensors") for r in rows), 1)
