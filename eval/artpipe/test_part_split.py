"""Fine part split: crop mapping, instances, clipping and naming. A stand-in segmenter finds parts by colour."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import part_split  # noqa: E402

COLOURS = {"wheel": (200, 30, 30), "lamp": (240, 220, 40)}


def by_colour(pil, phrases):
    arr = np.asarray(pil.convert("RGB")).astype(int)
    out = []
    for ph in phrases:
        m = np.abs(arr - COLOURS[ph]).max(2) < 60 if ph in COLOURS else np.zeros(arr.shape[:2], bool)
        out.append(([0.9], [m], [m.astype(np.float32)]) if m.any() else ([], [], []))
    return out


class PartSplit(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        img = np.full((120, 200, 3), 235, np.uint8)
        img[40:80, 30:110] = (60, 90, 160)                   # the cart
        img[70:86, 40:56] = img[70:86, 84:100] = COLOURS["wheel"]
        img[70:86, 160:176] = COLOURS["wheel"]               # someone else's wheel
        img[44:48, 100:104] = COLOURS["lamp"]
        Image.fromarray(img).save(self.tmp / "p.png")
        mask = np.zeros((120, 200), np.float32)
        mask[40:86, 30:110] = 1
        self.cart = {"name": "cart", "role": "element", "mask": mask, "figure": None, "segment_layer": 2}

    def split(self, parts, elements=None, **kw):
        return part_split.split_parts(self.tmp / "p.png", elements or [self.cart], parts, out_dir=self.tmp / "o",
                                      predictor=by_colour, **kw)

    def test_instances_map_back_to_the_canvas(self):
        rows, report = self.split(["wheel", "lamp", "sail"])
        self.assertEqual([r["name"] for r in rows], ["cart_wheel_1", "cart_wheel_2", "cart_lamp"])
        self.assertEqual([r["instance"] for r in rows], [1, 2, None])
        self.assertEqual({r["parent"] for r in rows}, {"cart"})
        for row, truth in zip(rows, ([40, 70, 56, 86], [84, 70, 100, 86], [100, 44, 104, 48])):
            self.assertLessEqual(max(abs(a - b) for a, b in zip(row["box"], truth)), 1, row["name"])
            self.assertEqual(row["area"], int((row["mask"] > 0.5).sum()))
            self.assertEqual(row["source"], "part_split")
        self.assertEqual(report["missing"], [{"part": "sail", "parent": "cart"}])

    def test_tight_parent_reports_the_clip(self):
        tight = {**self.cart, "mask": self.cart["mask"].copy()}
        tight["mask"][80:] = 0                                # cuts the wheels' lower 6 of 16 rows
        rows, _ = self.split(["wheel"], [tight])
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertAlmostEqual(row["clipped"]["share"], 6 / 16, delta=0.05)
            self.assertLessEqual(row["box"][3], 80)
        loose, _ = self.split(["wheel"])
        self.assertLess(loose[0]["clipped"]["share"], 0.08)

    def test_mostly_outside_is_dropped_and_listed(self):
        tight = {**self.cart, "mask": self.cart["mask"].copy()}
        tight["mask"][74:] = 0
        rows, report = self.split(["wheel"], [tight])
        self.assertEqual(rows, [])
        self.assertEqual(len(report["outside"]), 2)       # not the wheel that belongs to someone else
        self.assertEqual(report["missing"], [{"part": "wheel", "parent": "cart"}])

    def test_touching_instances_are_split_by_the_segmenters_instances(self):
        def halves(pil, phrases):                            # two detections side by side, sharing an edge
            h, w = pil.height, pil.width
            left = np.zeros((h, w), bool)
            right = left.copy()
            left[h // 3:h // 2, w // 4:w // 2] = right[h // 3:h // 2, w // 2:3 * w // 4] = True
            return [([0.9, 0.8], [left, right], [left.astype(np.float32), right.astype(np.float32)]) for _ in phrases]

        rows, report = part_split.split_parts(self.tmp / "p.png", [self.cart], ["door"], out_dir=self.tmp / "o",
                                              margin=0.1, predictor=halves)
        self.assertEqual([r["name"] for r in rows], ["cart_door_1", "cart_door_2"])
        self.assertLessEqual(abs(rows[0]["box"][2] - rows[1]["box"][0]), 1)       # they share an edge, and do not overlap
        self.assertEqual(int(((rows[0]["mask"] > 0.5) & (rows[1]["mask"] > 0.5)).sum()), 0)
        self.assertEqual([r["instance_score"] for r in rows], [0.9, 0.8])
        self.assertEqual(report["joined"], [])
        self.assertEqual(self.split(["wheel"])[1]["joined"], [])

    def test_a_part_can_be_a_parent(self):
        rows, _ = self.split(["wheel"])
        again, _ = self.split({"red": ["wheel"]}, rows, element="cart_wheel_1")
        self.assertEqual([(r["name"], r["parent"]) for r in again], [("cart_wheel_1_red", "cart_wheel_1")])

    def test_bad_requests_name_the_problem(self):
        with self.assertRaisesRegex(ValueError, "cart"):
            self.split(["wheel"], element="boat")
        with self.assertRaisesRegex(ValueError, "nonempty"):
            self.split([])
        with self.assertRaisesRegex(ValueError, "nonempty"):
            part_split.part_specs({"wheel": []})
        with self.assertRaisesRegex(ValueError, "nonempty"):
            part_split.check_step({"mask": "m.png", "body": "person", "phrases": {"head": []}})
        with self.assertRaisesRegex(ValueError, "nonempty"):
            part_split.check_step({"mask": "m.png", "body": "person", "phrases": {}})

    def test_split_touching_changes_only_pieces_with_several_instances(self):
        m = np.zeros((20, 60), np.float32)
        m[5:15, 5:25] = m[5:15, 40:50] = 1
        one, two, far = np.zeros_like(m), np.zeros_like(m), np.zeros_like(m)
        one[5:15, 5:15] = two[5:15, 15:25] = far[5:15, 40:50] = 1
        pieces = part_split.instances(m)
        self.assertEqual([int(p.sum()) for p, _, _ in part_split.split_touching(m, pieces, [(one, .9), (two, .8), (far, .7)])], [100, 100, 100])
        self.assertEqual([int(p.sum()) for p, _, _ in part_split.split_touching(m, pieces, [(np.maximum(one, far), .9)])], [200, 100])

    def test_a_missed_neighbour_is_kept_when_a_piece_is_split(self):
        m, a, b = (np.zeros((20, 60), np.float32) for _ in range(3))
        m[5:15, 5:35] = a[5:15, 5:15] = b[5:15, 15:24] = 1            # the third of the row, and a 1 px seam, unowned
        out = part_split.split_touching(m, part_split.instances(m), [(a, .9), (b, .6)])
        got = [int(p.sum()) for p, _, _ in out]
        self.assertEqual([s for _, _, s in out], [.9, .6, None])       # nobody claimed the third
        self.assertEqual(len(got), 3)
        self.assertGreater(got[2], 90)

    def test_specks_and_close_pieces(self):
        m = np.zeros((40, 60), np.float32)
        m[5:25, 5:15] = m[5:25, 17:27] = m[5:25, 45:55] = 1
        m[35, 2] = 1
        self.assertEqual(len(part_split.instances(m)), 3)
        self.assertEqual(len(part_split.instances(m, join=1)), 2)


if __name__ == "__main__":
    unittest.main()
