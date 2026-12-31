"""Width and visibility in the original sheet camera."""
from pathlib import Path
import sys
import tempfile
import unittest

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import item_profile as profile  # noqa: E402


class Profiles(unittest.TestCase):
    def test_shift_and_strict_thresholds(self):
        target = np.zeros((120, 200), bool)
        target[10:110, 30:130] = True
        drawn = np.roll(target, 44, axis=1)
        self.assertEqual(profile.measure(target, drawn)["shift"], -44)
        drawn[:, 74:82] = False
        drawn[10:20, 82] = False
        self.assertEqual(profile.measure(target, drawn)["status"], "pass")
        drawn[20, 82] = False
        score = profile.measure(target, drawn)
        self.assertEqual(score["status"], "fault")
        self.assertIn("11/100", score["reason"])
        self.assertIn("100 px vs drawing 91 px", score["reason"])
        self.assertEqual(profile.measure(target, drawn, np.arange(120) < 43)["status"], "not measured")

    def test_split_leg_follows_lower_foot(self):
        mask = np.zeros((100, 150), bool)
        mask[:55, 20:135] = True
        mask[55:95, 20:60] = True
        mask[55:, 85:135] = True
        for sheet in (mask, mask[:, ::-1]):
            near, valid = profile.near(sheet)
            self.assertFalse(valid[:55].any())
            self.assertEqual(near[75].sum(), 50)
            self.assertEqual(near[-1].sum(), 50)

    def test_rigid_depth_needs_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)/"2-layers"/"fastener"
            folder.mkdir(parents=True)
            row = dict(id=folder.name, kind="hard")
            image = np.zeros((600, 300, 4), np.uint8)
            image[15:65, 20:80] = 255
            cv.imwrite(str(folder/"object_000.png"), image)
            image[:, 20:40] = 0
            cv.imwrite(str(folder/"object_090.png"), image)
            result = profile.widths(folder, row)
            self.assertIn("depth 40 px", result["faults"][0])
            path = profile.labels(folder, "090")
            path.mkdir(parents=True)
            cv.imwrite(str(path/"fastener.png"), image[:, :, 3])
            self.assertFalse(profile.widths(folder, row)["faults"])

    def test_peel_cannot_replace_visible_sheet_detail(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)/"2-layers"/"shirt"
            path = profile.labels(folder, "090")
            path.mkdir(parents=True)
            sheet = np.full((120, 120, 3), 112, np.uint8)
            mask = np.zeros(sheet.shape[:2], bool)
            mask[20:70, 40:90] = True
            cv.imwrite(str(path/"shirt.png"), mask.astype("uint8")*255)
            cv.imwrite(str(path.parent.parent/"090.png"), sheet)
            source = np.zeros_like(sheet)
            visible = np.zeros_like(mask)
            profile.registered(folder, dict(id="shirt"), {"090": (source, visible, ~visible)})
            np.testing.assert_array_equal(mask, visible)
            np.testing.assert_array_equal(source[mask], sheet[mask])

    def test_trace_only_until_edge_is_occluded(self):
        mask = np.zeros((100, 150), bool)
        mask[:70, 20:135] = True
        mask[70:95, 20:60] = True
        mask[70:, 85:135] = True
        image = np.full((100, 150, 3), 20, np.uint8)
        image[40:, 85:] = 80
        part, clear = profile.near(mask, image)
        self.assertTrue(clear[40:].all())
        self.assertFalse(clear[:40].any())
        self.assertLessEqual(abs(part[60].sum()-50), 2)

    def test_contact_checks_even_later_layers_and_permitted_ends(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            own = np.zeros((6, 64), np.uint8)
            own[:, 10:30] = 255
            figure = own.copy()
            figure[1:4, 30:] = 255
            cv.imwrite(str(d/"figure.png"), figure)
            for index, name in enumerate(("hand", "plate", "neck"), start=1):
                other = np.zeros_like(own)
                other[index, 30:] = 255
                cv.imwrite(str(d/(name+".png")), other)
            np.testing.assert_array_equal(profile.exposed_rows(own > 0, d, "cloth"),
                                          [True, False, False, True, True, True])

    def test_short_rows_need_a_visible_matching_opposite(self):
        mask = np.zeros((4, 100), bool)
        mask[:, 5:65] = True
        drawn = np.ones_like(mask)
        mask[3, 65:75] = True
        other = mask.copy()
        other[1, 65:85] = True
        clear = np.ones(4, bool)
        support = (other, drawn, np.array([True, True, False, False]))
        np.testing.assert_array_equal(profile.corroborated(mask, drawn, clear, support),
                                      [True, False, False, True])

    def test_same_shaft_and_foot_when_width_order_changes(self):
        boots = np.zeros((100, 140), bool)
        boots[:, 5:45] = True
        boots[70:, 5:65] = True
        boots[:, 85:130] = True
        boots[70:, 85:110] = False
        selected = profile.member(boots, "000")
        self.assertFalse(selected[:, :65].any())
        self.assertEqual(selected[-1].sum(), 20)
