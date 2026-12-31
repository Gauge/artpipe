"""Pixel-level pose agreement, including advisory and CLI report behavior."""
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))

import refset_poseagree as agreement

SHIFT_METRICS = {
    "outside_change": .0226, "behind_change": .029, "islands": 2, "island_px": 50,
    "island_boxes": [{"area": 25, "box": [134, 34, 138, 38]}, {"area": 25, "box": [134, 41, 138, 45]}],
    "zone_px": 1612, "old_px": 150, "new_px": 150,
}
SHIFT_OVERLAY = "3a03110a33bc76fa1911f981c7b47011feaa45fdae72b1c131365c46f2fbe4ff"
DEFAULT_SHIFT_METRICS = {
    **SHIFT_METRICS, "outside_change": .022, "behind_change": .0209, "islands": None,
    "island_px": 0, "island_boxes": [], "zone_px": 2652,
}

class PoseAgreementTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_threshold_defaults_and_skin_hue_masks(self):
        self.assertEqual(agreement.DEFAULTS, {"delta_e": 12., "zone_px": 12, "ring": 40, "min_island": 25,
                                              "max_island": 2500, "hair_hue": None, "hair_min_sat": .35})
        rgb = np.array([[[210, 170, 155], [60, 40, 30], [230, 160, 60], [128., 125., 140.],
                         [160, 170, 140], [220, 210, 205], [220, 160, 165]]])
        np.testing.assert_array_equal(agreement.skin(rgb), [[True, False, False, False, False, False, True]])
        boundaries = np.array([[[115., 0., 0.], [115., 101., 101.], [200., 184., 184.],
                                 [160., 88., 88.], [139.75, 109.64999999999999, 114.75]]])
        np.testing.assert_array_equal(agreement.skin(boundaries), [[False, False, False, False, True]])

    def test_hair_hue_matches_rgb_sectors_inclusive_bounds_and_wraparound(self):
        rgb = np.array([[[200, 100, 0], [200, 0, 30], [40, 200, 80], [50, 100, 230],
                         [70, 50, 50], [36, 12, 8], [200, 200, 200], [200, 130, 130]]], np.uint8)
        for hue, expected in (
            ((30, 30), [True, False, False, False, False, False, False, False]),
            ((340, 20), [False, True, False, False, False, False, False, True]),
            ((120, 160), [False, False, True, False, False, False, False, False]),
            ((220, 230), [False, False, False, True, False, False, False, False]),
            ((0, 360), [True, True, True, True, False, False, False, True]),
        ):
            with self.subTest(hue=hue):
                np.testing.assert_array_equal(agreement.hair(rgb, hue), [expected])
        np.testing.assert_array_equal(agreement.hair(np.array([[[52, 80, 80]]], np.uint8), (180, 180)), [[True]])

    def test_morphology_and_figure_fill_exact_neighborhood(self):
        center = np.zeros((7, 9), dtype=bool)
        center[3, 4] = True
        self.assertIs(agreement._grow(center, 0), center)
        expected = np.zeros_like(center)
        expected[2:5, 3:6] = True
        np.testing.assert_array_equal(agreement._grow(center, 1), expected)
        np.testing.assert_array_equal(agreement._shrink(expected, 1), center)
        rgb = np.full((32, 32, 3), 255, np.uint8)
        rgb[7:24, 6:25] = (25, 38, 90)
        rgb[11:20, 10:21] = 255
        expected = np.zeros((32, 32), bool)
        expected[7:24, 6:25] = True
        np.testing.assert_array_equal(agreement.figure(rgb), expected)

    @staticmethod
    def pair():
        source = np.full((120, 180, 3), 244, np.uint8)
        source[24:98, 17:153] = (30, 64, 130)
        target = source.copy()
        source[42:54, 40:57] = (210, 170, 155)
        target[44:56, 82:99] = (210, 170, 155)
        source[80:86, 52:58] = (210, 170, 155)
        target[80:86, 55:61] = (210, 170, 155)
        source[32:37, 109:114] = (200, 20, 50)
        target[32:37, 109:114] = (200, 20, 50)
        target[34:39, 134:139] = (200, 20, 50)
        target[41:46, 134:139] = (200, 20, 50)
        target[30:40, 89:96] = (35, 143, 144)
        target[88:95, 136:144] = (70, 110, 200)
        return source, target

    def test_moved_limb_zone_and_nearby_defects_are_measured_separately(self):
        source, target = self.pair()
        debug = self.root / "overlay.png"
        config = {"hair_hue": [340, 20], "zone_px": 8, "ring": 20, "max_island": 25}
        self.assertEqual(agreement.measure(source, target, config, debug), SHIFT_METRICS)
        with Image.open(debug) as image:
            self.assertEqual(image.size, (180, 120))
            self.assertEqual(image.getpixel((134, 34)), (255, 0, 0))
            self.assertEqual(hashlib.sha256(image.tobytes()).hexdigest(), SHIFT_OVERLAY)
        without_hue = agreement.measure(source, target, {"zone_px": 8, "ring": 20})
        self.assertEqual(without_hue, {**SHIFT_METRICS, "islands": None, "island_px": 0, "island_boxes": []})
        self.assertEqual(agreement.measure(source, target, None), DEFAULT_SHIFT_METRICS)
        with self.assertRaisesRegex(ValueError, "must share one canvas"):
            agreement.measure(source, target[:20], {})

    def test_island_boxes_return_first_twelve_in_scan_order(self):
        source = np.full((100, 140, 3), 245, np.uint8)
        target = source.copy()
        for i in range(15):
            y, x = 10 + 15 * (i // 5), 10 + 20 * (i % 5)
            target[y:y+5, x:x+5] = (208, 22, 58)
        report = agreement.measure(source, target, {"hair_hue": [340, 20]})
        self.assertEqual((report["islands"], report["island_px"]), (15, 375))
        self.assertEqual(report["island_boxes"], [
            {"area": 25, "box": [10 + 20 * (i % 5), 10 + 15 * (i // 5),
                                 14 + 20 * (i % 5), 14 + 15 * (i // 5)]} for i in range(12)])
        self.assertEqual(agreement.measure(source, source), {
            "outside_change": 0., "behind_change": 0., "islands": None, "island_px": 0, "island_boxes": [],
            "zone_px": 0, "old_px": 0, "new_px": 0,
        })

    def test_overlapping_limb_boundaries_and_small_skin_components(self):
        src = np.full((100, 130, 3), 245, np.uint8)
        src[10:90, 10:120] = (30, 64, 130)
        cand = src.copy()
        skin = (210, 170, 155)
        src[30:49, 30:54] = skin
        cand[30:49, 53:81] = skin
        src[62:72, 28:38] = skin
        cand[62:72, 98:108] = skin
        result = agreement.measure(src, cand, {"zone_px": 0})
        self.assertEqual((result["old_px"], result["new_px"], result["zone_px"]), (340, 408, 748))

    def test_hair_island_with_small_overlap_and_pixel_exact_overlay(self):
        source, target = self.pair()
        source[34:39, 131:136] = (200, 20, 50)
        target[39, 42] = (31, 61, 130)
        overlay = self.root / "shift.png"
        result = agreement.measure(source, target, {"hair_hue": [340, 20], "zone_px": 8}, overlay)
        self.assertEqual(result["island_boxes"], SHIFT_METRICS["island_boxes"])
        with Image.open(overlay) as img:
            self.assertEqual(img.getpixel((42, 39)), (18, 36, 180))

    def test_hand_outline_excludes_hair_and_uses_fallback_for_cool_skin(self):
        rgb = np.full((41, 47, 3), 225, np.uint8)
        region = np.zeros((41, 47), dtype=bool)
        region[4:37, 4:42] = True
        rgb[10:30, 10:30] = (44, 55, 70)
        rgb[12:28, 12:28] = (208, 168, 150)
        rgb[10:12, 10:30] = (140, 25, 70)
        self.assertEqual(agreement.hand_outline(rgb, region), .632)
        self.assertEqual(agreement.hand_outline(rgb, region, ignore_hue=(320, 350)), .553)
        rgb[12:28, 12:28] = (138, 154, 192)
        self.assertEqual(agreement.hand_outline(rgb, region), .632)
        tiny = np.zeros_like(region)
        tiny[20:24, 18:22] = True
        self.assertIsNone(agreement.hand_outline(rgb, tiny))

    def test_hand_outline_preserves_luminance_weights_and_region_inset(self):
        for color in ((40, 145, 40), (70, 60, 170)):
            with self.subTest(color=color):
                rgb = np.full((45, 45, 3), 230, np.uint8)
                rgb[10:32, 10:32] = color
                rgb[12:30, 12:30] = (215, 180, 140)
                region = np.zeros((45, 45), bool)
                region[6:36, 6:36] = True
                self.assertEqual(agreement.hand_outline(rgb, region), 1.)

    def test_hand_outline_exact_skin_count_and_fallback_core_thresholds(self):
        rgb = np.full((34, 34, 3), 240, np.uint8)
        rgb[12:22, 12:22] = (208, 168, 150)
        region = np.ones((34, 34), bool)
        with mock.patch.object(agreement, "figure") as figure:
            self.assertEqual(agreement.hand_outline(rgb, region), 0.)
        figure.assert_not_called()

        foreground = np.zeros((34, 34), bool)
        foreground[11:24, 11:24] = True
        rgb[foreground] = (100, 100, 100)
        rgb[15:20, 15:20] = (220, 230, 240)
        with mock.patch.object(agreement, "figure", return_value=foreground):
            self.assertIsNone(agreement.hand_outline(rgb, region))
        rgb[12:22, 12:22] = (220, 230, 240)
        with mock.patch.object(agreement, "figure", return_value=foreground):
            self.assertEqual(agreement.hand_outline(rgb, region), .442)

    def test_verdict_thresholds_and_advisory_opt_in(self):
        self.assertEqual(agreement.LIMITS, {"outside_change": .05, "behind_change": .1, "islands": 0, "hand_outline": .1})
        self.assertEqual(agreement.blocking_measures(), {"outside_change", "behind_change", "islands"})
        self.assertEqual(agreement.blocking_measures("hand_outline, all"), set(agreement.LIMITS))
        with self.assertRaisesRegex(ValueError, "Unknown advisory measure other, z; choose from hand_outline or all"):
            agreement.blocking_measures("other,z")
        equal = dict(outside_change=.05, behind_change=.1, islands=0, hand_outline=.25)
        self.assertEqual(agreement.verdict(equal), {"ok": True, "failed": {}, "advisory_fails": {"hand_outline": .25}})
        self.assertEqual(agreement.verdict(equal, blocking=["hand_outline"]),
                         {"ok": False, "failed": {"hand_outline": .25}, "advisory_fails": {}})
        failed = dict(outside_change=.06, behind_change=.11, islands=2, hand_outline=None)
        self.assertEqual(agreement.verdict(failed), {"ok": False, "failed": {k: failed[k] for k in list(failed)[:3]},
                                                     "advisory_fails": {}})
        self.assertEqual(agreement.verdict(failed, limits={"islands": 4}), {"ok": True, "failed": {}, "advisory_fails": {}})

    def test_rgb_reader_composites_rgba_and_gray_alpha_on_the_same_backdrop(self):
        for mode, pixel, expected in (
            ("RGBA", (10, 100, 0, 128), [105, 150, 100]), ("LA", (10, 128), [105] * 3),
            ("RGB", (4, 24, 90), [4, 24, 90]), ("RGBA", (4, 24, 90, 0), [200] * 3),
        ):
            with self.subTest(mode=mode):
                path = self.root / "image.png"
                Image.new(mode, (2, 1), pixel).save(path)
                np.testing.assert_array_equal(agreement._rgb(path), [[expected] * 2])
        indexed = Image.new("P", (1, 1), 1)
        indexed.putpalette([0, 0, 0, 200, 40, 80])
        indexed.save(path)
        np.testing.assert_array_equal(agreement._rgb(path), [[[200, 40, 80]]])
        Image.new("L", (1, 1), 83).save(path)
        np.testing.assert_array_equal(agreement._rgb(path), [[[83, 83, 83]]])

    def test_cli_parses_hue_and_uses_acceptance_limits_in_single_json_report(self):
        acceptance = self.root / "workflows/artpipe/refset/acceptance.json"
        acceptance.parent.mkdir(parents=True)
        acceptance.write_text(json.dumps({"pose_agreement": {"max": {"islands": 2, "hand_outline": .3}}}))
        image = self.root / "input.png"
        Image.new("RGB", (3, 3)).save(image)
        out = self.root / "report.json"
        debug = self.root / "debug.png"
        stdout = io.StringIO()
        with (
            mock.patch.object(agreement, "__file__", str(self.root / "tools/artpipe/refset_poseagree.py")),
            mock.patch.object(agreement, "measure", return_value={"islands": 1, "hand_outline": .4}) as measure,
            redirect_stdout(stdout),
        ):
            agreement.main([str(image), str(image), "--hair-hue", "340", "20", "--debug", str(debug),
                            "--out", str(out), "--blocking", "hand_outline"])
        self.assertEqual(measure.call_args.args[2], {"hair_hue": (340., 20.)})
        self.assertEqual(measure.call_args.kwargs, {"debug": debug})
        record = {"islands": 1, "hand_outline": .4, "ok": False, "failed": {"hand_outline": .4}, "advisory_fails": {}}
        self.assertEqual(json.loads(stdout.getvalue()), record)
        self.assertEqual(out.read_text(), stdout.getvalue())
        help_text = io.StringIO()
        with redirect_stdout(help_text), self.assertRaises(SystemExit) as exited:
            agreement.main(["--help"])
        self.assertEqual(exited.exception.code, 0)
        self.assertIn("--hair-hue LO HI", help_text.getvalue())
        self.assertIn("Pose agreement: a re-posed image against the image it was re-posed from.", help_text.getvalue())
        self.assertIn("islands are measured only with it", " ".join(help_text.getvalue().split()))
        self.assertIn("--blocking MEASURE,...|all", help_text.getvalue())
