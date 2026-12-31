"""Turnaround view measures and mannequin control renders. Offline and model-free."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "quality2d"))
sys.path.insert(0, str(HERE.parents[1] / "tools/artpipe"))
import views  # noqa: E402
import mannequin  # noqa: E402

RED = (220, 30, 30)


def sheet(path, heights=(300, 300, 300), marks=(1, 0, -1), size=(900, 400)):
    """Three grey figures on white; a red patch on the side given by `marks` (+1 image right)."""
    a = np.full((size[1], size[0], 3), 255, np.uint8)
    for i, (h, m) in enumerate(zip(heights, marks)):
        cx = 150 + 300 * i
        a[360 - h:360, cx - 40:cx + 40] = (90, 90, 90)
        if m:
            x = cx + 25 * m
            a[200:230, x - 10:x + 10] = RED
    Image.fromarray(a).save(path)


class ViewMeasureTests(unittest.TestCase):
    def test_counts_heights_and_left_right(self):
        with tempfile.TemporaryDirectory() as tmp:
            good, flip, tall = (Path(tmp) / n for n in ("good.png", "flip.png", "tall.png"))
            sheet(good)
            sheet(flip, marks=(-1, 0, -1))
            sheet(tall, heights=(300, 300, 240))
            marker = {"rgb": list(RED), "side": "left"}
            ok = views.measure([good], marker=marker, dino=False)
            self.assertTrue(ok["count_ok"])
            self.assertEqual(ok["height_drift"], 0.0)
            self.assertEqual(ok["lr_checked"], 2)
            self.assertFalse(ok["lr_flip"])
            self.assertFalse(ok["marker"][1]["visible"])
            self.assertTrue(views.measure([flip], marker=marker, dino=False)["lr_flip"])
            short = views.measure([tall], dino=False)
            self.assertAlmostEqual(short["height_drift"], 0.2, places=3)
            self.assertAlmostEqual(short["top_drift"], 0.2, places=3)
            self.assertEqual(short["ground_drift"], 0.0)

    def test_detached_piece_joins_its_figure(self):
        mask = np.zeros((100, 300), bool)
        mask[10:90, 20:60] = True
        mask[10:90, 220:260] = True
        mask[40:45, 62:66] = True  # small piece beside the first figure
        found = views.split(mask, expected=2)
        self.assertEqual(len(found), 2)
        self.assertEqual(found[0][0][2], 66)

    def test_paired_sign_test(self):
        base = [{"brief": "b", "seed": s, "dino_mean": 0.5} for s in range(6)]
        new = [{"brief": "b", "seed": s, "dino_mean": 0.6} for s in range(6)]
        res = views.paired(new, base, "dino_mean")
        self.assertEqual((res["wins"], res["losses"]), (6, 0))
        self.assertAlmostEqual(res["p"], 0.0312, places=3)

    def test_supplementary_briefs(self):
        doc = json.loads((HERE / "quality2d/briefs_views.json").read_text())
        main = json.loads((HERE / "quality2d/briefs.json").read_text())
        self.assertEqual(doc["seeds"], main["seeds"])
        self.assertFalse({b["id"] for b in doc["briefs"]} & {b["id"] for b in main["briefs"]})
        for b in doc["briefs"]:
            self.assertIn(b["marker"]["side"], ("left", "right"))
            self.assertTrue(all(c["tag"] and c["q"] for c in b["checks"]))
            self.assertIn(b["style"], main["styles"])


class MannequinTests(unittest.TestCase):
    def test_rotation_convention(self):
        facing = mannequin._rotate(np.array([0.0, 0.0, 1.0]), 90)
        self.assertAlmostEqual(facing[0], -1.0)  # yaw 90 faces image left, as in pose_lib and multiview
        self.assertAlmostEqual(mannequin._rotate(np.array([1.0, 0.0, 0.0]), 90)[2], 1.0)  # body's left faces the camera
        left = mannequin._rotate(np.array([1.0, 0.0, 0.0]), 180)
        self.assertAlmostEqual(left[0], -1.0)  # body's left is on image left from behind

    def test_raster_depth_order(self):
        verts = np.array([[0, 0], [40, 0], [0, 40], [0, 0], [40, 0], [0, 40]], float)
        depth = np.array([0, 0, 0, 1, 1, 1], float)
        tris = np.array([[0, 1, 2], [3, 4, 5]])
        zbuf, tid = mannequin._raster(verts, depth, tris, 50, 50)
        self.assertEqual(tid[5, 5], 1)  # the nearer triangle wins
        self.assertEqual(tid[45, 45], -1)


if __name__ == "__main__":
    unittest.main()
