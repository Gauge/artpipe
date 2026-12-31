"""Measurements from synthetic registered masks, independent of any card."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import layer_marks as marks  # noqa: E402


class LayerMarks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.folder = root / "input"
        self.labels = root / "labels"
        self.out = root / "output"
        self.blank = np.zeros((220, 160), np.uint8)
        self.colour = np.full((220, 160, 3), 80, np.uint8)
        sheet = self.folder / "1-sheet"
        for a in marks.ANGLES:
            self.write(sheet / f"view_{a}.png", self.colour)
        (sheet / "camera.json").write_text(
            json.dumps(dict(distance_m=1, views={"0": dict(focal_pixels=1000)}))
        )

    @staticmethod
    def write(path, image):
        path.parent.mkdir(exist_ok=True, parents=True)
        assert cv.imwrite(str(path), image)

    def run_rows(self, *forms):
        return marks.fill(
            self.folder, [dict(id=f, form=f) for f in forms], self.labels, self.out
        )

    def test_full_row(self):
        for a in marks.ANGLES:
            m = self.blank.copy()
            m[100:115, 22:138] = 255
            self.write(self.labels / a / "band.png", m)
            m = self.blank.copy()
            m[135:209, 40:57] = 255
            m[135:209, 101:118] = 255
            self.write(self.labels / a / "limb.png", m)
            m = self.blank.copy()
            cv.ellipse(m, (78, 38), (28, 23), 0, 0, 360, 255, -1)
            self.write(self.labels / a / "hair.png", m)
        original = self.folder / "2-layers/hair/line.json"
        original.parent.mkdir(parents=True)
        original.write_text("keep")
        self.assertEqual([], self.run_rows("hair", "limb", "band"))
        self.assertEqual("keep", original.read_text())
        line = json.loads((self.out / "band/line.json").read_text())
        self.assertAlmostEqual(15, line["strip_width_mm"], delta=2)
        self.assertLess(max(abs(y - 107) for x, y in line["views"]["000"]), 2)
        limb = json.loads((self.out / "limb/_straight/placement.json").read_text())
        self.assertEqual(
            [[101, 135, 17, 74], [40, 135, 17, 74]],
            limb["views"]["000"]["placed_rects_xywh"],
        )
        self.assertEqual(["top"], limb["openings"])
        self.assertEqual(
            {}, json.loads((self.out / "hair/line.json").read_text())["locks"]
        )
        np.testing.assert_array_equal(
            m > 0, marks._mask(self.out / "hair/outline_000.png")
        )

    def test_hidden_missing_and_black_do_not_gain_marks(self):
        m = self.blank.copy()
        m[80:92, 24:130] = 255
        self.write(self.labels / "000/band.png", m)
        self.write(self.labels / "180/band.png", self.blank)
        self.assertEqual([], self.run_rows("band"))
        line = json.loads((self.out / "band/line.json").read_text())
        for a in ("090", "180", "270"):
            self.assertEqual([], line["views"][a])
        self.assertEqual(2, len(self.run_rows("limb", "hair")))

    def test_validated_frames_and_isolation(self):
        self.write(self.labels / "000/band.png", self.blank[:140])
        self.assertIn("frame", self.run_rows("band")[0])
        with self.assertRaises(ValueError):
            marks.fill(self.folder, [], self.labels, self.folder)
        with self.assertRaises(ValueError):
            marks.fill(
                self.folder, [dict(id="../escape", form="hair")], self.labels, self.out
            )

    def test_crossed(self):
        m = self.blank.copy()
        cv.line(m, (20, 30), (138, 154), 255, 13)
        cv.line(m, (138, 30), (20, 154), 255, 13)
        paths, widths = marks._trace_band(m > 0, False, True)
        self.assertEqual(2, len(paths))
        self.assertLess(paths[0][0][0], paths[0][-1][0])
        self.assertGreater(paths[1][0][0], paths[1][-1][0])
        self.assertGreater(np.median(widths), 9)

    def test_hardware_from_visible_cloth_only(self):
        m = self.blank.copy()
        m[72:88, 20:140] = 255
        im = np.dstack([self.colour, m])
        im[:, :, :3][m == 0] = 255
        im[74:86, 71:89, :3] = 224
        self.write(self.labels / "band/seen_000.png", im)
        for a, w in [("000", 25), ("090", 6)]:
            self.write(
                self.folder / f"2-layers/band/fitting_{a}.png",
                np.full((20, w, 4), 255, np.uint8),
            )
        self.assertEqual([], self.run_rows("band"))
        hardware = json.loads((self.out / "band/line.json").read_text())["fitting"]
        self.assertLess(np.linalg.norm(np.array(hardware["at"][0]) - [80, 80]), 2)
        self.assertAlmostEqual(
            0.3, hardware["depth_mm"] / hardware["height_mm"], places=2
        )

    def test_ponytail_has_height_correspondence(self):
        for a in marks.ANGLES:
            m = self.blank.copy()
            cv.ellipse(m, (75, 35), (27, 22), 0, 0, 360, 255, -1)
            if a == "180":
                m[45:185, 64:86] = 255
            if a == "090":
                m[41:190, 105:130] = 255
            if a == "270":
                m[41:190, 20:45] = 255
            self.write(self.labels / a / "hair.png", m)
        self.assertEqual([], self.run_rows("hair"))
        lock = json.loads((self.out / "hair/line.json").read_text())["locks"]["tail"]
        self.assertEqual("180", lock["height_view"])
        self.assertEqual({7}, {len(p) for p in lock["views"].values()})
        for path in lock["views"].values():
            self.assertGreater(path[-1][1], path[0][1])
            self.assertGreater(path[3][2], 15)

    def test_unchanged_state_requests_local_review(self):
        m = self.blank.copy()
        m[100:115, 22:138] = 255
        for a in marks.ANGLES:
            self.write(self.labels / a / "band.png", m)
        self.write(self.labels / "band/without_090.png", self.colour)
        self.assertEqual([], self.run_rows("band"))
        report = json.loads((self.out / "_review.json").read_text())
        self.assertEqual(1, report["count"])
        item = next(t for t in report["checks"] if t["review"])
        self.assertEqual(("band", "090", 0), (item["id"], item["view"], item["score"]))

    def test_two_feet_at_different_depths(self):
        shoe = np.ones((20, 40), bool)
        m = self.blank.astype(bool)
        m[180:200, 70:110] = True
        m[152:170, 10:46] = True
        score, near = marks._shoe_box(m, shoe)
        self.assertGreater(score, 0.4)
        self.assertLess(abs(near[0] - 70), 3)
        _, far = marks._far_foot(m, shoe, near)
        self.assertLess(abs(far[0] - 10), 3)

    def test_profile_keeps_two_visible_strips(self):
        m = self.blank.copy()
        m[42:51, 20:100] = 255
        m[93:102, 18:90] = 255
        lines = marks._profile_straps(m > 0, 10)
        self.assertEqual(2, len(lines))
        self.assertEqual({46, 97}, {path[0][1] for path in lines})

    def test_persistent_valley_required_for_split(self):
        m = self.blank.copy()
        m[10:90, 50:90] = 255
        path = marks._stations(m > 0)
        self.assertIsNone(marks._split_strands(m > 0, self.colour, path))
        self.colour[:, 63] = 0
        wide, fine, score = marks._split_strands(m > 0, self.colour, path)
        self.assertGreater(wide[2][2], fine[2][2])
        self.assertLess(score, 0.65)

    def test_accessory_mask_does_not_extend_band(self):
        m = self.blank.copy()
        m[80:95, 25:130] = 255
        c = self.blank.copy()
        c[92:160, 117:126] = 255
        self.write(self.labels / "000/cord.png", c)
        self.write(self.labels / "000/band.png", m | c)
        self.assertEqual([], self.run_rows("cord", "band"))
        data = json.loads((self.out / "band/line.json").read_text())
        self.assertLess(max(p[1] for path in data["paths"]["000"] for p in path), 95)
