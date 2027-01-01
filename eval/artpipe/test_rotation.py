"""Unit and known-bad tests for rotation agreement and 360-degree drift (eval/artpipe/refset/rotation.py)."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval/artpipe/refset"))
import rotation as ROT  # noqa: E402

BG = (200, 200, 200)
HAIR = (45, 175, 180)
SKIN = (238, 198, 178)
CLOTH = (230, 240, 252)
SHOE = (55, 115, 210)


def synthetic_figure(shift_x: int = 0, skirt_widen: int = 0, cloth_rgb=CLOTH, hair_rgb=HAIR) -> tuple[np.ndarray, dict]:
    """Synthetic matted figure on a flat grey canvas with per-element masks."""
    im = np.full((320, 240, 3), BG, dtype=np.uint8)
    cx = 120 + shift_x
    masks = {k: np.zeros((320, 240), dtype=bool) for k in ("hair", "skin", "cloth", "shoes")}
    # Head / skin
    im[45:85, cx - 18 : cx + 18] = SKIN
    masks["skin"][45:85, cx - 18 : cx + 18] = True
    # Hair strips
    im[35:190, cx - 42 : cx - 20] = hair_rgb
    im[35:190, cx + 20 : cx + 42] = hair_rgb
    masks["hair"][35:190, cx - 42 : cx - 20] = True
    masks["hair"][35:190, cx + 20 : cx + 42] = True
    # Torso + skirt
    w = 48 + skirt_widen
    im[85:270, max(4, cx - w) : min(236, cx + w)] = cloth_rgb
    masks["cloth"][85:270, max(4, cx - w) : min(236, cx + w)] = True
    # Shoes
    im[270:298, cx - 22 : cx - 4] = SHOE
    im[270:298, cx + 4 : cx + 22] = SHOE
    masks["shoes"][270:298, cx - 22 : cx - 4] = True
    masks["shoes"][270:298, cx + 4 : cx + 22] = True
    return im, masks


class RotationChecksTest(unittest.TestCase):
    def test_identical_views_agree_and_have_zero_drift(self):
        im, els = synthetic_figure()
        items = {"hair": True, "cloth": True, "shoes": True}
        dis = ROT.row_disagreement(im, im.copy(), elements_a=els, elements_b=els, items_a=items, items_b=items)
        self.assertTrue(dis["ok"], dis)
        self.assertEqual(dis["silhouette"]["xor"], 0.0)
        self.assertEqual(dis["elements"]["max_de"], 0.0)
        self.assertEqual(dis["items"]["count_disagree"], 0)

        dr = ROT.drift_360(im, im.copy(), front_elements=els, end_elements=els)
        self.assertTrue(dr["ok"], dr)
        self.assertEqual((dr["silhouette"]["xor"], dr["lab_de_mean"], dr["changed_share"]), (0.0, 0.0, 0.0))

    def test_known_bad_silhouette_mismatch_fails_row_agreement(self):
        a, ea = synthetic_figure()
        b, eb = synthetic_figure(skirt_widen=28)
        dis = ROT.row_disagreement(a, b, elements_a=ea, elements_b=eb)
        self.assertFalse(dis["ok"])
        self.assertGreater(dis["silhouette"]["xor"], ROT.LIMITS["row_silhouette_xor"])
        mask, stats = ROT.disagreement_mask(a, b)
        self.assertGreaterEqual(stats["regions"], 1)
        self.assertGreater(mask.sum(), 500)

    def test_known_bad_element_recolour_fails_element_agreement_and_drift(self):
        a, ea = synthetic_figure()
        b, eb = synthetic_figure(cloth_rgb=(150, 185, 245))
        dis = ROT.row_disagreement(a, b, elements_a=ea, elements_b=eb)
        self.assertFalse(dis["ok"])
        self.assertGreater(dis["elements"]["per_element_de"]["cloth"], ROT.LIMITS["row_element_de"])

        dr = ROT.drift_360(a, b, front_elements=ea, end_elements=eb)
        self.assertFalse(dr["ok"])
        self.assertGreater(dr["elements"]["max_de"], ROT.LIMITS["drift360_element_de"])
        self.assertGreater(dr["changed_share"], ROT.LIMITS["drift360_changed_share"])

    def test_known_bad_missing_item_fails_items_agreement(self):
        a, ea = synthetic_figure()
        dis = ROT.row_disagreement(
            a,
            a.copy(),
            elements_a=ea,
            elements_b=ea,
            items_a={"hair": True, "choker": True, "shoes": True},
            items_b={"hair": True, "choker": False, "shoes": True},
        )
        self.assertFalse(dis["ok"])
        self.assertEqual(dis["items"]["disagree"], ["choker"])

    def test_known_bad_element_lost_in_one_view_fails_both_checks(self):
        a, ea = synthetic_figure()
        eb = dict(ea, shoes=np.zeros_like(ea["shoes"]))      # the shoes mask is empty in view b
        dis = ROT.row_disagreement(a, a.copy(), elements_a=ea, elements_b=eb)
        self.assertFalse(dis["ok"])
        self.assertEqual(dis["elements"]["mask_presence_mismatch"], ["shoes"])
        self.assertFalse(ROT.drift_360(a, a.copy(), front_elements=ea, end_elements=eb)["ok"])

    def test_shape_mismatch_raises(self):
        a, _ = synthetic_figure()
        with self.assertRaises(ValueError):
            ROT.row_disagreement(a, a[:-4])
        with self.assertRaises(ValueError):
            ROT.drift_360(a, a[:, :-4])


class RotationBoundaryTests(unittest.TestCase):
    def test_exact_silhouette_overlap_and_empty_canvas(self):
        a = np.array([[0, 1, 1], [0, 0, 1]], dtype=bool)
        b = np.array([[1, 0, 1], [0, 1, 1]], dtype=bool)
        self.assertEqual(ROT.silhouette_agreement(a, b), dict(iou=.4, xor=.6, area_a=3, area_b=4))
        self.assertEqual(ROT.silhouette_agreement(a & False, b & False), dict(iou=1., xor=0., area_a=0, area_b=0))
        with self.assertRaisesRegex(ValueError, r"^foreground mask shape mismatch: \(2, 3\) vs \(1, 3\)$"):
            ROT.silhouette_agreement(a, b[:1])
        rgb = np.zeros((2, 3, 3), np.uint8)
        with self.assertRaisesRegex(ValueError, "^image shape mismatch"):
            ROT.row_disagreement(rgb, rgb[:1])

    def test_presence_and_color_checks_track_exact_sized_masks_and_a_neutral_color_delta(self):
        a = np.full((8, 8, 3), 100, np.uint8)
        b = np.full_like(a, 116)
        full = np.ones((8, 8), bool)
        exact = np.zeros_like(full)
        exact[:5, :5] = True
        absent = np.zeros_like(full)
        front = {"shared": exact, "left": exact, "zulu": exact, "both-small": absent}
        end = {"shared": exact, "right": exact, "both-small": absent}
        result = ROT.element_colour_disagreement(a, b, front, end)
        self.assertEqual(result, dict(per_element_de={"shared": 6.466}, mean_de=6.466, max_de=6.466,
                                      mask_presence_mismatch=["left", "right", "zulu"]))
        pixel = np.zeros_like(full)
        pixel[0, 1] = True
        self.assertEqual(ROT.element_colour_disagreement(a, b, {"pin": pixel}, {}, min_px=1)["mask_presence_mismatch"], ["pin"])
        self.assertEqual(ROT.element_colour_disagreement(a, b, {}, {}), dict(per_element_de={}, mean_de=0., max_de=0.,
                                                                            mask_presence_mismatch=[]))
        items = ROT.items_disagreement({"one": True, "both": True, "empty": False},
                                       {"two": True, "both": True, "empty": False})
        self.assertEqual(items, dict(present_a=["both", "one"], present_b=["both", "two"],
                                     disagree=["one", "two"], missing_both=["empty"], count_disagree=2))
        row = ROT.row_disagreement(a, b, fg_a=full, fg_b=full, elements_a=front, elements_b=end)
        self.assertEqual(row["reasons"], ["element in one view only (left, right, zulu)"])
        self.assertEqual(row["disagree_regions"], {"disagree_share": 0., "mask_px": 0, "regions": 0})
        self.assertEqual(row["items"]["count_disagree"], 0)
        drift = ROT.drift_360(a, b, front_fg=full, end_fg=full, front_elements={"same": exact}, end_elements={"same": exact})
        self.assertEqual(drift["reasons"], ["360 element dE 6.47 > 6.0"])

    def test_drift_checks_absolute_union_share_and_does_not_flag_equal_limits(self):
        a = np.full((8, 8, 3), 100, dtype=np.uint8)
        b = np.full_like(a, 121)
        full = np.ones((8, 8), bool)
        drift = ROT.drift_360(a, b, front_fg=full, end_fg=full)
        self.assertEqual(drift["lab_de_mean"], 8.453)
        self.assertEqual(drift["reasons"], ["360 Lab dE mean 8.45 > 8.0"])
        c = a.copy()
        c[:2, :4] = 131
        foreground = full.copy()
        foreground[:4, :] = False
        split = ROT.drift_360(a, c, front_fg=full, end_fg=foreground, limits={"drift360_silhouette_xor": .5})
        self.assertEqual(split["changed_share"], .125)
        self.assertEqual(split["silhouette"], dict(iou=.5, xor=.5, area_a=64, area_b=32))
        self.assertTrue(split["ok"])
        self.assertEqual(split["reasons"], [])
        bad = ROT.drift_360(a, a, front_fg=full, end_fg=foreground)
        self.assertEqual(bad["reasons"], ["360 silhouette xor 0.500 > 0.08"])
        c[2:4, :4] = 131
        exactly = ROT.drift_360(a, c, front_fg=full, end_fg=full,
                                limits={"drift360_silhouette_xor": 0, "drift360_changed_share": .25})
        self.assertEqual(exactly["changed_share"], .25)
        self.assertTrue(exactly["ok"])
        self.assertEqual(exactly["lab_de_p95"], 12.384)

    def test_mask_opening_discards_noise_and_zero_minimum_keeps_only_labelled_regions(self):
        a = np.zeros((12, 12, 3), dtype=np.uint8)
        b = a.copy()
        b[4:8, 4:8] = 255
        b[1, 10] = 255
        full = np.ones((12, 12), bool)
        good, raw = ROT.disagreement_mask(a, b, full, full, min_blob_px=0, dilate_px=0)
        self.assertEqual(raw, dict(disagree_share=.0833, mask_px=12, regions=1))
        self.assertTrue(good[5, 5])
        self.assertFalse(good[0, 0])
        self.assertFalse(good[1, 10])
        dilated, stats = ROT.disagreement_mask(a, b, full, full, min_blob_px=12, dilate_px=1)
        self.assertEqual(stats, dict(disagree_share=.0833, mask_px=24, regions=1))
        self.assertTrue(dilated[3, 5])
        self.assertFalse(dilated[3, 3])
        removed, empty = ROT.disagreement_mask(a, b, full, full, min_blob_px=13, dilate_px=2)
        self.assertFalse(removed.any())
        self.assertEqual(empty, dict(disagree_share=0., mask_px=0, regions=0))
        self.assertEqual(ROT.disagreement_mask(a, a, full, full)[1],
                         dict(disagree_share=0., mask_px=0, regions=0))

    def test_cli_requires_a_subcommand_and_describes_its_purpose(self):
        with redirect_stdout(StringIO()) as help_text, self.assertRaises(SystemExit):
            ROT.main(["--help"])
        self.assertIn("Row-to-row agreement and 360-degree endpoint drift measures", help_text.getvalue())
        with redirect_stderr(StringIO()) as errors, self.assertRaises(SystemExit):
            ROT.main([])
        self.assertIn("required: cmd", errors.getvalue())

    def test_cli_disagree_and_drift_emit_json_and_optional_mask_files(self):
        a, _ = synthetic_figure()
        b, _ = synthetic_figure(skirt_widen=28)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first, second, report, mask = [root / name for name in ("a.png", "b.png", "report.json", "mask.png")]
            Image.fromarray(a).save(first)
            Image.fromarray(b).save(second)
            stream = StringIO()
            with redirect_stdout(stream):
                code = ROT.main(["disagree", str(first), str(second), "--mask-out", str(mask), "--json", str(report)])
            self.assertEqual(code, 1)
            self.assertEqual(stream.getvalue(), report.read_text())
            self.assertFalse(json.loads(stream.getvalue())["ok"])
            with Image.open(mask) as image:
                self.assertEqual((image.mode, image.size), ("L", (240, 320)))
                self.assertEqual(image.getextrema(), (0, 255))
            first_report = report.read_bytes()
            with self.assertRaisesRegex(ValueError, "already exists"):
                ROT.main(["drift", str(first), str(first), "--json", str(report)])
            self.assertEqual(report.read_bytes(), first_report)
            drift_report = root / "drift.json"
            stream = StringIO()
            with redirect_stdout(stream):
                code = ROT.main(["drift", str(first), str(first), "--json", str(drift_report)])
            self.assertEqual(code, 0)
            self.assertEqual(stream.getvalue(), drift_report.read_text())
            self.assertTrue(json.loads(stream.getvalue())["ok"])
            gray = root / "grayscale.png"
            Image.new("L", (2, 3), 15).save(gray)
            rgb = ROT._load_rgb(gray)
            self.assertEqual((rgb.dtype, rgb.shape, rgb[0, 0].tolist()), (np.uint8, (3, 2, 3), [15]*3))


if __name__ == "__main__":
    unittest.main()
