"""Material masks share the drawings' registration and coverage."""
from pathlib import Path
import sys
import tempfile
import unittest

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import item_materials as marks  # noqa: E402


class Materials(unittest.TestCase):
    def test_only_different_families_warn(self):
        for declared, observed in (("velvet", "cloth"), ("satin", "velvet"), ("canvas", "satin"),
                                   ("painted metal", "bare metal"), ("ceramic", "glass")):
            verdict = marks.assessment(dict(material=declared), dict(main=observed))
            self.assertFalse(verdict["disagreement"])
        self.assertTrue(marks.assessment(dict(material="hair"),dict(main="skin"))["disagreement"])

    def test_colour_word_and_model_do_not_override_inventory(self):
        row = dict(id="belt", material="dark leather", name="a silver-grey steel belt")
        self.assertEqual(marks.palette(row), ["leather"])
        check = marks.assessment(row, {"main":"bare metal", "parts":[]})
        self.assertEqual(check["declared"], "leather")
        self.assertTrue(check["disagreement"])
        self.assertIsNone(marks.assessment(row, {"main":"silver"}))
        self.assertEqual(marks.palette(dict(id="visor", material="violet glass", name="gold")), ["glass"])
        self.assertEqual(marks.palette(dict(material="silver-grey leather")), ["leather"])

    def test_colour_split_needs_a_visible_frame(self):
        belt = np.full((36, 191, 4), (49, 66, 105, 255), np.uint8)
        self.assertIsNone(marks.buckle(belt))
        cv.rectangle(belt, (78, 6), (112, 29), (48, 138, 165, 255), 4)
        mask = marks.buckle(belt)
        self.assertTrue(mask[16, 79])
        self.assertTrue(mask[15, 112])
        self.assertFalse(mask[16, 90])
        self.assertFalse(mask[5, 12])

    def setUp(self):
        self.im = np.zeros((160, 120, 4), np.uint8)
        self.im[10:150, 10:110] = (30, 52, 87, 255)

    def test_rivet_absorbed_cuff_kept(self):
        self.im[10:65, 10:110] = (175, 175, 180, 255)
        self.im[105:108, 45:48, :3] = 175
        masks = marks.split(self.im, ["metal", "leather"])
        self.assertTrue(masks["metal"][48, 90])
        self.assertTrue(masks["leather"][106, 46])
        np.testing.assert_array_equal(sum(m.astype(int) for m in masks.values()), self.im[:, :, 3]>127)

    def test_monochrome_insert_does_not_include_outline(self):
        self.im[10:150, 10:110, :3] = 205
        self.im[60:95, 10:110, :3] = 45
        self.im[10:150, 10, :3] = 0
        masks = marks.split(self.im, ["metal", "cloth"])
        self.assertTrue(masks["metal"][20, 10])
        self.assertTrue(masks["cloth"][80, 80])

    def test_single_material_and_missing_side(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            for k in ("000", "270"):
                cv.imwrite(str(d/f"object_{k}.png"), self.im)
            files = marks.write_marks(d, dict(id="boots", material="brown leather"))
            self.assertEqual(files, ["material_leather_000.png", "material_leather_270.png"])
            np.testing.assert_array_equal(cv.imread(str(d/files[0]), 0), self.im[:, :, 3])

    def test_enamel_and_silver(self):
        self.im[10:150, 10:110, :3] = 200
        self.im[65:75, 45:54, :3] = (28, 25, 167)
        masks = marks.split(self.im, marks.palette(dict(material="silver and red enamel")))
        self.assertTrue(masks["enamel"][70, 49])
        self.assertTrue(masks["metal"][120, 49])

    def test_mirrored_scratch_needs_an_independent_view(self):
        def view(scratch):
            metal = np.zeros((100, 100), bool)
            metal[:30] = True
            metal[50:60, 50:60] = scratch
            return dict(metal=metal, leather=~metal)
        for confirmed in (False, True):
            views = {"000": view(confirmed), "090": view(True), "270": view(True)}
            marks.confirm_islands(views)
            self.assertEqual(views["090"]["metal"][55, 55], confirmed)
            self.assertEqual(views["090"]["leather"][55, 55], not confirmed)

    def test_material_beats_an_accessory_or_a_colour_word(self):
        for desc, expected in [
            ("painted metal boots with rubber sole", ["metal","rubber"]),
            ("steel shoes", ["metal"]),
            ("dark leather belt with steel rivets", ["leather"]),
            ("woven wool with brass buckle", ["cloth"]),
            ("silver-grey satin", ["cloth"]),
            ("velvet with silver clasp", ["cloth"]),
            ("steel and dark cloth", ["metal","cloth"]),
        ]:
            self.assertEqual(marks.palette(dict(material=desc)), expected)

    def test_glass_highlight_and_brass_frame(self):
        self.im[10:150, 10:110] = (194, 198, 201, 255)
        self.im[25:110, 25:75] = (90, 45, 75, 255)
        self.im[40:50, 40:50] = (247, 247, 247, 255)
        parts = marks.split(self.im, ["glass", "ceramic"])
        self.assertTrue(parts["glass"][42, 42])
        self.assertTrue(parts["ceramic"][120, 60])
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            ring = np.zeros_like(self.im)
            cv.circle(ring, (60, 80), 40, (50, 140, 161, 255), 5)
            cv.imwrite(str(folder/"fitting_000.png"), ring)
            marks.write_marks(folder, dict(id="belt", material="brown leather"))
            output = cv.imread(str(folder/"fitting_material_metal_000.png"), 0)
            np.testing.assert_array_equal(output, ring[:, :, 3])

    def test_explicit_materials_and_binding_work_in_any_language(self):
        self.assertEqual(marks.palette({"id": "p01", "materials": ["metal", "wood"]}), ["metal", "wood"])
        self.assertEqual(marks.palette({"id": "p02", "material": "polierter Stahl", "binding": "stiff"}), ["metal"])
        self.assertEqual(marks.palette({"id": "p03", "material": "wood"}), ["wood"])
