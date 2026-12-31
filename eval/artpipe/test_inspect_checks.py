"""Focused inspection checks with synthetic pixels and offline model adapters."""
from contextlib import nullcontext
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image, ImageDraw

from test_inspect import _FakeDWPose, _hand_crop
import inspect_checks as ic


class CatalogTests(unittest.TestCase):
    def test_catalog_exposes_costs_dependencies_and_report_fields(self):
        catalog = ic.CATALOG
        expected_defaults = (
            "basics", "figures", "palette", "seams", "pose", "turnangle", "front_on_back",
            "proportions", "accents", "feet", "diff", "brief",
        )
        self.assertEqual(tuple(name for name, row in catalog.items() if row["default"]), expected_defaults)
        self.assertTrue(all(row["what"].strip() for row in catalog.values()))
        self.assertTrue(all(set(row["cost"]) == {"cpu_s", "gpu_s", "vlm_calls"} for row in catalog.values()))
        self.assertTrue(all(row["reliability"]["n"] > 0 and row["reliability"]["source"].strip()
                            for row in catalog.values()))
        self.assertEqual(catalog["basics"]["cost"]["gpu_s"], 0.0)
        self.assertEqual(catalog["seams"]["reliability"]["n"], 59)
        self.assertEqual(catalog["pose"]["reliability"]["n"], 59)
        self.assertEqual(catalog["hands"]["reliability"]["n"], 51)
        self.assertEqual(catalog["accents"]["reliability"]["recall_accessory"], 0.667)
        self.assertEqual(catalog["brief"]["cost"]["gpu_s"], 1.8)
        self.assertEqual((catalog["brief"]["reliability"]["agreement"], catalog["brief"]["reliability"]["n"]),
                         (0.94, 18))
        for check, fields, requires in (
            ("pose", ("yaw_est",), []),
            ("turnangle", ("face_conf",), ["yaw"]),
            ("front_on_back", ("box",), ["ref"]),
            ("palette", ("unmatched",), []),
            ("poseagree", ("outside_change",), ["ref"]),
            ("rotation", ("silhouette",), ["ref"]),
            ("lookreview", ("adherence",), ["ref"]),
        ):
            with self.subTest(check=check):
                self.assertEqual(catalog[check]["requires"], requires)
                self.assertTrue(set(fields) <= set(catalog[check]["fields"]))
        self.assertEqual(catalog["poseagree"]["cost"]["gpu_s"], 0.0)
        self.assertEqual(catalog["poseagree"]["cost"]["vlm_calls"], 0)

    def test_score_distinguishes_failures_from_diagnostics(self):
        rows = {
            "front_on_back": {"applicable": False, "grad_corr": 0},
            "proportions": {"bbox_width_ratio": 1.75},
            "pose": {"figure_score": 2},
            "bad": {"pass": False, "why": "broken edge"},
        }
        self.assertEqual(ic._score_checks(rows), (False, ["bad"], {"bad": "broken edge"}, 3.3))
        rows["front_on_back"] = {"applicable": True, "grad_corr": 20}
        self.assertEqual(ic._score_checks(rows), (False, ["bad"], {"bad": "broken edge"}, 1.8))


class PixelFixtures:
    @classmethod
    def setUpClass(cls):
        import cv2
        cls.addClassCleanup(cv2.setNumThreads, cv2.getNumThreads())
        cv2.setNumThreads(1)

    def setUp(self):
        scratch = Path(__file__).resolve().parents[2] / "data/artpipe/tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory(dir=scratch)))
        self.ctx = ic.Context()

    def image(self, name, size=(48, 48), *, bg=(0, 0, 0, 0), blocks=()):
        im = Image.new("RGBA", size, bg)
        draw = ImageDraw.Draw(im)
        for box, colour in blocks:
            draw.rectangle(box, fill=colour)
        path = self.folder / (name + ".png")
        im.save(path)
        return self.ctx.load_image(path)


class PixelChecks(PixelFixtures, unittest.TestCase):
    def test_normalization_background_and_cut_edges(self):
        body = self.image("body", (40, 32), bg=(230, 230, 230, 255),
                          blocks=[((0, 7, 15, 28), (80, 110, 140, 255))])
        basics = ic.check_basics(body)
        self.assertFalse(basics["pass"])
        self.assertIn("severely cut off at edge (left)", basics["why"])
        self.assertEqual(basics["background"],
                         {"kind": "flat", "rgb": [230, 230, 230], "flat_share": 1.0, "border_spread": 0.4022})
        self.assertEqual(basics["laplacian"], 0.0)
        self.assertEqual(ic._zone_of(None, body["box_norm"]), "frame")
        self.assertEqual(ic._zone_of([0.2, 0.4, 0.3, 0.55], [0, 0.1, 1, 0.9]), "torso")
        self.assertEqual(ic._zone_of([0.2, 0.60, 0.3, 0.70], [0, 0.1, 1, 0.9]), "lower")
        alpha = self.image("boundary", (8, 8), bg=(77, 77, 77, 250))
        self.assertFalse(alpha["has_alpha"])
        self.assertEqual(tuple(alpha["rgb"][0, 0]), (77, 77, 77))
        self.assertEqual(self.ctx.resolve_crop_px(body["path"], [0, 0, 1.5, 1.5]), (0, 0, 60, 48))

    def test_foreground_seam_scales_at_256_1024_and_4096(self):
        for side in (256, 1024, 4096):
            h = max(64, side // 16)
            rgba = np.full((h, side, 4), (100, 120, 140, 255), dtype=np.uint8)
            rgba[:, side // 2:, :3] = (180, 140, 90)
            fg = np.ones((h, side), dtype=bool)
            score, mask = ic._foreground_seam(rgba, fg)
            self.assertGreater(score, 0.5, f"side={side}: score={score}")
            self.assertIsNotNone(mask)
            self.assertEqual(np.count_nonzero(mask.any(axis=0)), {256: 6, 1024: 6, 4096: 18}[side])

    def test_figures_report_empty_callouts_and_colour_rows(self):
        # A truly empty alpha foreground gives a no-figure result.
        empty_img = self.image("transparent", (48, 48), blocks=[((0, 0, 0, 0), (0, 0, 0, 255))])
        none = ic.check_figures({**empty_img, "fg": np.zeros((48, 48), bool)})
        self.assertEqual(none["problems"], [{"check": "figures", "detail": "no figure found"}])
        body = self.image("callout", (96, 64), blocks=[
            ((25, 8, 55, 55), (30, 120, 180, 255)), ((75, 18, 81, 24), (40, 40, 40, 255)),
        ])
        result = ic.check_figures(body)
        self.assertEqual(result["figures"][0]["id"], 0)
        self.assertEqual(result["figures"][0]["colours"], [{"hex": "#1E78B4", "share": 1.0}])
        self.assertEqual(result["others"], [{"kind": "callout", "box": [0.7812, 0.2812, 0.8542, 0.3906],
                                              "area_share": 0.008, "glyphs": 1}])

    def test_palette_and_diff_measure_recoloured_torso(self):
        base = ((8, 4, 31, 35), (25, 60, 130, 255))
        a = self.image("a", (40, 40), blocks=[base, ((13, 14, 23, 21), (220, 40, 60, 255))])
        b = self.image("b", (40, 40), blocks=[base, ((13, 14, 23, 21), (40, 210, 90, 255))])
        pal = ic.check_palette(a, b)
        self.assertEqual(pal["swatches"][0]["hex"], "#193C82")
        self.assertFalse(pal["pass"])
        self.assertEqual(pal["unmatched"][0]["zone"], "torso")
        self.assertEqual(pal["unmatched"][0]["hex"], "#DC283C")
        self.assertEqual(pal["unmatched"][0]["box"], [0.325, 0.35, 0.6, 0.55])
        self.assertEqual(pal["ref_colour_drop"],
                         [{"hex": "#28D25A", "ref_share": 0.115, "cand_share": 0.0, "retention": 0.0}])
        self.assertEqual(ic.check_palette(a, a)["ref_retention_min"], 1.0)
        diff = ic.check_diff(self.ctx, a, b)
        self.assertEqual(diff["position_shift"], [0.0, 0.0])
        self.assertEqual(diff["scale_ratio"], 1.0)
        self.assertEqual(diff["width_ratio"], 1.0)
        self.assertEqual(diff["region_changes"][0]["kind"], "recoloured")
        self.assertEqual(diff["colour_changes"], pal["unmatched"])
        shifted = self.image("shift", (40, 40), blocks=[((8, 6, 29, 33), (25, 60, 130, 255))])
        diff = ic.check_diff(self.ctx, shifted, a)
        self.assertEqual(diff["position_shift"], [-0.025, 0.0])
        self.assertEqual(diff["scale_ratio"], 0.875)
        self.assertEqual(diff["width_ratio"], 1.0476)

    def test_seams_keep_geometry_and_ignore_background_line(self):
        rgba = np.full((40, 40, 4), 220, np.uint8)
        fg = np.zeros((40, 40), bool)
        fg[7:33, 11:25] = True
        rgba[:, :2, :3] = 10
        score, box = ic._foreground_seam(rgba, fg)
        self.assertEqual(score, 0)
        self.assertIsNone(box)
        rgba[:, :6, :3] = 10
        score, mask = ic._foreground_seam(rgba, fg)
        self.assertAlmostEqual(score, 0.725)
        yy, xx = np.where(mask)
        self.assertEqual((int(xx.min()), int(yy.min()), int(xx.max()), int(yy.max())), (3, 4, 8, 35))
        smooth = self.image("smooth", (24, 24), blocks=[((6, 5, 18, 19), (100, 120, 130, 255))])
        self.assertEqual(ic.check_seams(smooth)["background_p99"], 0.0)

    def test_measure_wrappers_and_downscale(self):
        a = self.image("a", (30, 30), blocks=[((7, 4, 22, 26), (70, 100, 150, 255))])
        b = self.image("b", (31, 31), blocks=[((7, 4, 22, 26), (70, 100, 150, 255))])
        mismatch = {"pass": False, "why": "canvas size mismatch [30, 30] vs [31, 31]"}
        self.assertEqual(ic.check_poseagree(a, b), mismatch)
        self.assertEqual(ic.check_rotation(a, b), mismatch)
        self.assertIsNone(ic.check_poseagree(a, a)["why"])
        self.assertEqual(ic.check_rotation(a, a)["mode"], "row_disagreement")
        self.assertEqual(ic.check_rotation(a, a, yaw=360)["mode"], "drift_360")
        feet = ic.check_feet(a, a, gating=True)
        self.assertFalse(feet["pass"])
        self.assertIn("no shoe pixels", feet["why"])
        self.assertTrue(ic.check_feet(a, a)["pass"])
        rgb, fg = ic._downscale_pair_if_huge(np.zeros((4, 1537, 3), np.uint8), np.ones((4, 1537), bool))
        self.assertEqual(rgb.shape, (4, 1536, 3))
        self.assertTrue(fg.all())


    def test_palette_gate_uses_rounded_inclusive_colour_distance(self):
        blocks = [((3, 4, 19, 30), (0, 0, 0, 255))]
        ref = self.image("black", (26, 36), blocks=blocks)
        close = self.image("close", (26, 36), blocks=[((3, 4, 19, 30), (35, 2, 0, 255))])
        edge = ic.check_palette(close, ref)
        self.assertTrue(edge["pass"])
        self.assertEqual(edge["unmatched_de"], 14.5)
        other = self.image("bright", (26, 36), blocks=[((3, 4, 19, 30), (170, 50, 90, 255))])
        unmatched = ic.check_palette(other, ref)
        self.assertEqual(unmatched["unmatched_de"], 37.8)
        self.assertEqual(unmatched["unmatched"][0]["de"], 37.8)
        self.assertFalse(unmatched["pass"])
        # A rectangle with clipped corners survives the diff's opening intact.
        figure = other["fg"].copy()
        for x, y in ((3, 4), (19, 4), (3, 30), (19, 30)):
            figure[y, x] = False
        diff = ic.check_diff(self.ctx, {**other, "fg": figure}, {**ref, "fg": figure})
        self.assertEqual(diff["region_changes"][0]["kind"], "recoloured")

    def test_tall_image_resamples_foreground_and_measures_luminance(self):
        height, width = 1040, 12
        fg = np.zeros((height, width), bool)
        fg[20:1000, 2:10] = True
        rgb = np.full((height, width, 3), 230, np.uint8)
        rgb[fg] = [112, 120, 209]
        rgb[24:996:5, 2:10] = [154, 88, 70]
        alpha = np.full((height, width, 1), 255, np.uint8)
        rgba = np.concatenate([rgb, alpha], axis=-1)
        result = ic.check_basics({
            "rgba": rgba, "rgb": rgb, "fg": fg, "size": [width, height], "pil": Image.fromarray(rgba),
            "crop_px": None, "has_alpha": False, "bg_kind": [230, 230, 230],
            "box_norm": [0.1667, 0.0192, 0.8333, 0.9615],
        })
        self.assertEqual(result["laplacian"], 433.2)
        self.assertEqual(result["size"], [width, height])

    def test_border_measures_four_rows_and_uses_a_strict_limit(self):
        ref = self.image("border", (16, 24), bg=(13, 13, 13, 255), blocks=[
            ((0, 0, 15, 0), (24, 24, 24, 255)), ((0, 4, 15, 4), (250, 250, 250, 255)),
        ])
        result = ic.check_basics({**ref, "bg_kind": None})
        self.assertEqual(result["background"]["border_spread"], 0.05)
        self.assertNotIn("non-flat background", result["why"] or "")

    def test_figure_callouts_are_capped_and_aspect_uses_width(self):
        blocks = [((37, 5, 65, 53), (17, 107, 201, 255))]
        blocks.extend(((3 + 6 * x, 60, 5 + 6 * x, 63), (90, 62, 65, 255)) for x in range(13))
        info = self.image("labels", (90, 72), blocks=blocks)
        result = ic.check_figures(info)
        self.assertEqual(result["figures"][0]["aspect"], 0.592)
        self.assertEqual(len(result["others"]), 12)
        empty = self.image("empty-alpha")
        self.assertEqual(empty["box"], [0, 0, 48, 48])

    def test_feet_gate_accepts_matching_shoes(self):
        body = self.image("shoes", (60, 100), blocks=[
            ((16, 5, 40, 78), (70, 120, 207, 255)), ((16, 79, 40, 92), (220, 87, 55, 255)),
        ])
        result = ic.check_feet(body, body, yaw=90, gating=True)
        self.assertTrue(result["pass"])
        self.assertEqual(result["shoe_dab"], 0.0)
        self.assertEqual(result["heel_gap"], 0.0)

    def test_diff_keeps_four_decimal_vertical_translation(self):
        shape = [((11, 5, 37, 87), (41, 80, 120, 255))]
        ref = self.image("ref96", (48, 96), blocks=shape)
        view = self.image("view96", (48, 96), blocks=[((11, 6, 37, 88), shape[0][1])])
        self.assertEqual(ic.check_diff(self.ctx, view, ref)["position_shift"], [0.0, 0.0104])

    def test_torso_comparison_handles_tiny_patches_and_horizontal_structure(self):
        tiny = self.image("tiny-torso", (16, 16), blocks=[((6, 6, 9, 9), (100, 110, 120, 255))])
        self.assertEqual(ic.check_front_on_back(self.ctx, tiny, tiny, 180), {"pass": True, "applicable": False})
        body = self.image("bands", (48, 60), blocks=[
            ((7, 4, 39, 54), (110, 70, 200, 255)), ((7, 20, 39, 24), (210, 62, 96, 255)),
        ])
        duplicated = ic.check_front_on_back(self.ctx, body, body, yaw=180)
        self.assertFalse(duplicated["pass"])
        self.assertEqual(duplicated["grad_corr"], 1.0)
        plain = self.image("plain", (48, 60), blocks=[((7, 4, 39, 54), (110, 70, 200, 255))])
        self.assertEqual(ic.check_front_on_back(self.ctx, body, plain, yaw=180)["grad_corr"], 0.0)

    def test_horizontal_outline_does_not_hide_a_shifted_band(self):
        for shift, expected in ((-4, (0.75, (1, 5, 30, 10))), (-2, (0.638889, (5, 0, 30, 4)))):
            with self.subTest(shift=shift):
                rgb = np.full((20, 36, 4), 220, np.uint8)
                fg = np.zeros((20, 36), bool)
                fg[2:8, 5:31] = True
                fg[8:18, 5 + shift:31 + shift] = True
                rgb[fg, :3] = 70
                rgb[8, 5:31 + shift, :3] = 5
                strength, mask = ic._foreground_seam(rgb, fg)
                yy, xx = np.where(mask)
                self.assertEqual((round(strength, 6), (xx.min(), yy.min(), xx.max(), yy.max())), expected)


    def test_reference_colour_retention_uses_the_fixed_sampling_budget(self):
        def sample(name, side, n_red):
            rgba = np.zeros((side + 2, side + 2, 4), np.uint8)
            pixels = np.tile(np.array([40, 90, 190, 255], np.uint8), (side * side, 1))
            pixels[:n_red] = [205, 37, 63, 255]
            rgba[1:-1, 1:-1] = pixels.reshape(side, side, 4)
            path = self.folder / (name + ".png")
            Image.fromarray(rgba).save(path)
            return self.ctx.load_image(path)

        ref = sample("dominant-ref", 80, 957)
        candidate = sample("dominant-candidate", 20, 20)
        self.assertEqual(ic.check_palette(candidate, ref)["ref_retention_min"], 0.332)

    def test_horizontal_ink_uses_lightness_and_the_nearest_contour_rows(self):
        palettes = (
            ([[164, 202, 6], [133, 127, 110], [38, 199, 136], [25, 168, 48],
              [66, 145, 135], [214, 234, 118], [132, 57, 246], [117, 249, 184]],
             [3, 7, 0, 1, 3, 6, 2, 4, 7, 1, 2, 4, 7, 3, 4, 3, 3, 4, 5, 6, 5, 5, 5, 1],
             0.336875, (16, 21)),
            ([[168, 119, 230], [69, 186, 235], [211, 95, 55], [13, 87, 174],
              [215, 166, 192], [176, 204, 22], [33, 237, 111], [82, 182, 138]],
             [7, 4, 0, 1, 4, 6, 0, 3, 0, 0, 5, 5, 6, 6, 7, 2, 0, 1, 7, 1, 0, 3, 7, 0],
             0.9625, (7, 12)),
        )
        for colours, rows, expected, bounds in palettes:
            with self.subTest(expected=expected):
                rgba = np.full((24, 80, 4), 255, np.uint8)
                rgba[..., :3] = np.asarray(colours, np.uint8)[rows][:, None]
                score, mask = ic._foreground_seam(rgba, np.ones((24, 80), bool))
                self.assertAlmostEqual(score, expected, places=6)
                yy = np.where(mask)[0]
                self.assertEqual((yy.min(), yy.max()), bounds)

    def test_background_halo_retains_report_precision(self):
        ref = self.image("halo", (28, 28), bg=(230, 230, 230, 255),
                         blocks=[((5, 5, 22, 22), (220, 190, 156, 255)),
                                 ((8, 8, 19, 19), (115, 70, 160, 255))])
        fg = np.zeros((28, 28), bool)
        fg[8:20, 8:20] = True
        self.assertEqual(ic.check_seams({**ref, "fg": fg})["halo"], 0.1206)


    def test_lower_body_sampling_excludes_the_wide_upper_body(self):
        ref = self.image("upper-band", (110, 120), blocks=[
            ((10, 10, 99, 59), (90, 65, 187, 255)), ((35, 58, 74, 109), (205, 80, 50, 255)),
        ])
        cand = self.image("lower-band", (110, 120), blocks=[
            ((10, 10, 99, 59), (90, 65, 187, 255)), ((38, 58, 69, 109), (205, 80, 50, 255)),
        ])
        out = ic.check_proportions(self.ctx, cand, ref, yaw=0, pose_text="arms shown")
        self.assertEqual(out["lower_width_ratio"], 0.8)
        short = self.image("single-row", (110, 120), blocks=[((30, 11, 53, 11), (205, 80, 50, 255))])
        self.assertEqual(ic.check_proportions(self.ctx, short, ref, pose_text="sprite")["lower_width_ratio"], 60.0)
        self.assertEqual(ic.check_proportions(self.ctx, ref, short, pose_text="sprite")["lower_width_ratio"], 0.017)

    def test_vertical_translation_rounds_the_center_after_normalizing(self):
        ref = self.image("short96", (48, 96), blocks=[((11, 5, 37, 86), (41, 80, 120, 255))])
        view = self.image("grown96", (48, 96), blocks=[((11, 5, 37, 87), (41, 80, 120, 255))])
        self.assertEqual(ic.check_diff(self.ctx, view, ref)["position_shift"], [0.0, 0.0052])


    def test_dense_staggered_texture_does_not_read_as_a_paste_seam(self):
        yy, xx = np.indices((40, 100))
        rgba = np.full((40, 100, 4), 255, np.uint8)
        rgba[..., :3] = np.where(((xx + yy) % 8 < 4)[..., None], 20, 230)
        self.assertEqual(ic._foreground_seam(rgba, np.ones((40, 100), bool)), (0.0, None))

    def test_hard_band_stays_visible_when_one_silhouette_edge_moves(self):
        for offset, bounds in ((-3, (28, 17, 68, 22)), (3, (28, 18, 68, 23))):
            with self.subTest(offset=offset):
                rgba = np.full((40, 100, 4), 255, np.uint8)
                rgba[..., :3] = 128
                rgba[20, 28:69, :3] = 0
                fg = np.zeros((40, 100), bool)
                fg[:20 + offset, 24:74] = True
                fg[20 + offset:, 24:81] = True
                strength, mask = ic._foreground_seam(rgba, fg)
                self.assertAlmostEqual(strength, 0.38)
                yy, xx = np.where(mask)
                self.assertEqual((xx.min(), yy.min(), xx.max(), yy.max()), bounds)

    def test_low_contrast_vertical_contours_exempt_a_local_highlight(self):
        rgba = np.full((40, 100, 4), 255, np.uint8)
        rgba[..., :3] = 128
        rgba[:, 11:14, :3] = 129
        rgba[:, 56:60, :3] = 127
        rgba[20, 20:38, :3] = 235
        score, mask = ic._foreground_seam(rgba, np.ones((40, 100), bool))
        self.assertAlmostEqual(score, 0.0525)
        yy, xx = np.where(mask)
        self.assertEqual((xx.min(), yy.min(), xx.max(), yy.max()), (20, 17, 37, 22))


class ModelChecks(PixelFixtures, unittest.TestCase):
    def use_pose(self, detector):
        self.ctx = ic.Context()
        self.ctx._dw = detector

    def test_pose_uses_largest_detection_and_caches_real_regions(self):
        class Pose(_FakeDWPose):
            def people(self, rgb):
                return [(np.array([0, 0, 5, 90], np.float32), 0.99),
                        (np.array([6, 7, 75, 85], np.float32), 0.91)]
        detector = Pose()
        detector.keypoints = Mock(wraps=detector.keypoints)
        self.use_pose(detector)
        info = self.image("pose", (88, 100), blocks=[
            ((32, 8, 58, 28), (205, 175, 155, 255)), ((21, 29, 66, 53), (200, 85, 55, 255)),
            ((29, 54, 59, 76), (90, 55, 170, 255)), ((33, 77, 53, 91), (20, 120, 140, 255)),
        ])
        p = self.ctx.pose_info(info)
        np.testing.assert_array_equal(detector.keypoints.call_args.args[1], [6, 7, 75, 85])
        self.assertEqual(p["people"], 2)
        self.assertIs(p, self.ctx.pose_info(info))
        self.assertEqual(detector.keypoints.call_count, 1)
        self.assertEqual(self.ctx.resolve_crop_px(info["path"], "head"), (15, 6, 73, 32))
        self.assertEqual(self.ctx.resolve_crop_px(info["path"], "lower"), (21, 52, 67, 84))
        # A weak model can omit hand regions entirely.
        class NoHands(Pose):
            def keypoints(self, rgb, box):
                pts, conf = super().keypoints(rgb, box)
                conf[91:] = 0
                return pts, conf
        self.use_pose(NoHands())
        with self.assertRaisesRegex(ValueError, "Region 'l_hand' not detected"):
            self.ctx.resolve_crop_px(info["path"], "l_hand")
        self.use_pose(Pose())
        pose = ic.check_pose(self.ctx, info)
        self.assertIs(pose["pass"], True)
        self.assertEqual(pose["widths"], {
            "shoulder": 0.5476, "chest": 0.5476, "waist": 0.5476, "hip": 0.5476,
            "thigh": 0.369, "knee": 0.369, "calf": 0.25, "ankle": 0.25,
        })

    def test_pose_retries_only_a_wide_weak_or_missing_detection(self):
        class WeakThenStrong(_FakeDWPose):
            def __init__(self, people):
                super().__init__()
                self.boxes = []
                self.detections = people

            def people(self, rgb):
                return self.detections

            def keypoints(self, rgb, box):
                self.boxes.append(list(box))
                pts, conf = super().keypoints(rgb, box)
                if len(self.boxes) == 1:
                    conf[:] = 0
                return pts, conf

        wide = self.image("wide", (90, 100), blocks=[((9, 10, 80, 90), (130, 110, 145, 255))])
        narrow = self.image("narrow", (90, 100), blocks=[((35, 10, 60, 90), (130, 110, 145, 255))])
        for info, boxes, attempts in (
            (wide, [(np.array([9, 10, 81, 91]), 0.9)], 2),
            (wide, [], 2),
            (narrow, [], 1),
        ):
            with self.subTest(info=info["path"], detected=len(boxes)):
                model = WeakThenStrong(boxes)
                self.use_pose(model)
                pose = self.ctx.pose_info(info)
                self.assertEqual(len(model.boxes), attempts)
                self.assertEqual(pose["summary"]["figure_score"] > 0.3, attempts == 2)
                if attempts == 2:
                    self.assertEqual(model.boxes[1][0], 0.0)

    def test_turnangle_reports_face_side_and_cropped_confidence(self):
        class Profile(_FakeDWPose):
            def __init__(self, face):
                super().__init__()
                self.face = face
                self.boxes = []

            def keypoints(self, rgb, box):
                self.boxes.append(box.copy())
                pts, conf = super().keypoints(rgb, box)
                pts[0, 0] -= 20
                if len(self.boxes) > 1:
                    conf[23:91] = self.face
                return pts, conf

        image = self.image("turn", (96, 112), blocks=[((16, 8, 75, 102), (45, 60, 150, 255))])
        ref = self.image("front", (96, 112), blocks=[((20, 12, 69, 97), (75, 88, 150, 255))])
        model = Profile(0.45)
        self.use_pose(model)
        result = ic.check_turnangle(self.ctx, image, 90, ref)
        self.assertEqual(result["face_conf"], 0.45)
        self.assertIs(result["face_ok"], True)
        self.assertEqual(result["facing"], {"expected": "left", "found": "left", "ok": True})
        np.testing.assert_allclose(model.boxes[1], [25.0, 2.95, 63.0, 40.95], atol=0.01)
        self.assertEqual(result["cross_view"]["height_diff"], 0.1047)
        self.assertEqual(set(result["cross_view"]["landmark_diffs"]), {"eye", "shoulder", "ankle"})
        self.assertEqual(result["occlusion"]["change"], 0.0)
        other = self.image("back", (96, 112), blocks=[((18, 10, 74, 101), (45, 60, 150, 255))])
        self.use_pose(Profile(0.92))
        back = ic.check_turnangle(self.ctx, other, 180)
        self.assertIs(back["pass"], False)
        self.assertIn("face landmarks found", back["why"])

    def test_proportions_report_correct_ratio_and_distinguish_pose_width(self):
        ref = self.image("ref", (96, 120), blocks=[((34, 10, 63, 109), (90, 75, 65, 255))])
        cand = self.image("wider", (96, 120), blocks=[((29, 10, 66, 109), (90, 75, 65, 255))])
        self.use_pose(_FakeDWPose())
        ordinary = ic.check_proportions(self.ctx, cand, ref, yaw=90)
        self.assertEqual((ordinary["bbox_width_ratio"], ordinary["lower_width_ratio"]), (1.267, 1.267))
        self.assertFalse(ordinary["pass"])
        posed = ic.check_proportions(self.ctx, cand, ref, yaw=0, pose_text="open arms")
        self.assertFalse(posed["pass"])
        self.assertIn("lower body wider", posed["why"])
        self.assertTrue(ic.check_proportions(self.ctx, cand, ref, yaw=90, pose_text="open arms")["pass"])
        limit = self.image("limit", (110, 120), blocks=[((10, 10, 97, 109), (90, 75, 65, 255))])
        ref80 = self.image("ref80", (110, 120), blocks=[((15, 10, 94, 109), (90, 75, 65, 255))])
        limit_ratio = ic.check_proportions(self.ctx, limit, ref80, yaw=0, pose_text="open arms")
        self.assertEqual(limit_ratio["lower_width_ratio"], 1.1)

    def test_hand_detector_selects_stronger_hand_and_unflips(self):
        class TwoHands:
            def keypoints(self, rgb, box):
                pts = np.array([(i, i + 1) for i in range(133)], np.float32)
                conf = np.zeros(133, np.float32)
                conf[91:112] = 0.4
                conf[112:133] = 0.75
                return pts, conf
        self.use_pose(TwoHands())
        rows = ic._dwpose_hand_detector(self.ctx)(np.zeros((50, 160, 3), np.uint8))
        self.assertEqual(rows["orig"], [{"keypoints": [[float(i), float(i + 1)] for i in range(112, 133)],
                                        "confidence": 0.75, "handedness": ""}])
        self.assertEqual(rows["flip"][0]["keypoints"][0], [48.0, 113.0])
        self.assertEqual(rows["flip"][0]["confidence"], 0.75)
        self.assertEqual(rows["hires"], [])

    def test_abstention_is_reported_for_crops_and_full_canvas(self):
        no_detection = lambda rgb: {"orig": [], "flip": [], "hires": []}
        info = self.image("hands", (64, 64), blocks=[((18, 15, 51, 49), (242, 197, 169, 255))])
        self.use_pose(_FakeDWPose())
        closeup = ic.check_hands(self.ctx, info, detector=no_detection)
        crop = ic.check_hands(self.ctx, {**info, "crop_px": [0, 0, 64, 64]}, detector=no_detection)
        for value, label in ((closeup, "closeup"), (crop, "crop")):
            with self.subTest(label=label):
                self.assertEqual((value["pass"], value["verdict"], value["evaluated"]), (None, "cannot_judge", 1))
                self.assertEqual(set(value["cannot_judge"]), {label})
                self.assertEqual(value["hands"][label]["cannot_judge_reason"], value["why"])
        with patch.dict(os.environ, {"TF_CPP_MIN_LOG_LEVEL": "0"}, clear=False):
            del os.environ["TF_CPP_MIN_LOG_LEVEL"]
            with ic._quiet_native_stderr():
                self.assertEqual(os.environ["TF_CPP_MIN_LOG_LEVEL"], "3")


    def test_view_rules_keep_upstream_reasons_and_front_face_gate(self):
        class Face(_FakeDWPose):
            def __init__(self, crop_face, *, ears=True):
                super().__init__()
                self.crop_face = crop_face
                self.ears = ears
                self.calls = 0

            def keypoints(self, rgb, box):
                self.calls += 1
                points, confidence = super().keypoints(rgb, box)
                if not self.ears:
                    confidence[3:5] = 0
                if self.calls > 1:
                    confidence[23:91] = self.crop_face
                return points, confidence

        skin = (235, 186, 156, 255)
        coloured = (45, 65, 155, 255)
        body = ((10, 5, 85, 100), coloured)
        regular = self.image("symmetric", (96, 112), blocks=[body, ((27, 25, 68, 38), skin)])
        self.use_pose(Face(0.45, ears=False))
        oblique = ic.check_turnangle(self.ctx, regular, 45)
        self.assertEqual(oblique["class"], "oblique")
        self.assertIn("mirror-symmetric", oblique["why"])
        self.assertIn("face not found", oblique["why"])
        right = self.image("profile-right", (96, 112), blocks=[body])
        self.use_pose(Face(0.45))
        self.assertTrue(ic.check_turnangle(self.ctx, right, 270)["face_ok"])
        asym = self.image("asymmetric", (96, 112), blocks=[body, ((17, 23, 35, 31), skin),
                                                           ((42, 27, 49, 41), skin), ((56, 33, 77, 37), skin)])
        self.use_pose(Face(0.92))
        self.assertEqual(self.ctx.pose_info(asym)["summary"]["label"], "front")
        frontal = ic.check_turnangle(self.ctx, asym, 0)
        self.assertTrue(frontal["pass"])
        self.assertLess(frontal["torso_sym"], 0.55)
        self.use_pose(Face(0.15))
        other = self.image("low-face", (96, 112), blocks=[body, ((17, 23, 35, 31), skin),
                                                          ((42, 27, 49, 41), skin), ((56, 33, 77, 37), skin)])
        self.assertFalse(ic.check_turnangle(self.ctx, other, 0)["pass"])

    def test_pose_adjustment_keeps_lower_body_width_and_handles_missing_wrists(self):
        class Pose(_FakeDWPose):
            def keypoints(self, rgb, box):
                pts, conf = super().keypoints(rgb, box)
                pts[9, 0], pts[10, 0] = 31.0, 59.0
                if rgb[10, 30, 0] > 100:
                    pts[9, 0], pts[10, 0] = 5.0, 85.0
                if rgb[10, 30, 0] == 55:
                    conf[10] = 0
                return pts, conf

        def body(name, colour, lower_width):
            return self.image(name, (90, 128), blocks=[
                ((24, 10, 65, 52), colour), ((20, 53, 69, 70), colour),
                ((20, 71, 20 + lower_width - 1, 109), colour),
            ])
        ref = body("ref-lower", (90, 80, 175, 255), 50)
        wide = body("wide-lower", (155, 80, 175, 255), 53)
        partial = body("partial-lower", (55, 80, 175, 255), 54)
        self.use_pose(Pose())
        result = ic.check_proportions(self.ctx, wide, ref, yaw=0)
        self.assertTrue(result["arms_wide"])
        self.assertEqual(result["lower_width_ratio"], 1.06)
        self.assertTrue(result["pass"])
        result = ic.check_proportions(self.ctx, partial, ref, yaw=0)
        self.assertFalse(result["arms_wide"])
        self.assertEqual(result["lower_width_ratio"], 1.08)

    def test_turnangle_uses_ordered_neighbour_embeddings(self):
        body = ((16, 9, 75, 101), (70, 90, 160, 255))
        self.use_pose(_FakeDWPose(back=True))
        cand = self.image("candidate", (96, 112), blocks=[body])
        back = self.image("back-anchor", (96, 112), blocks=[body])
        side = self.image("side-anchor", (96, 112), blocks=[body])
        model_rows = [[1, 0], [1, 0], [0, 1]] * 2
        with (patch("dircheck.find_dinov3_weights", return_value=self.folder / "model.safetensors"),
              patch("dircheck._compute_dinov3_embeddings", return_value=(model_rows, {}))):
            out = ic.check_turnangle(self.ctx, cand, 135, anchors={180: back["path"], 90: side["path"]})
        self.assertEqual(out["lean"]["neighbours"], [90, 180])
        self.assertEqual(out["lean"]["lean"], 1.0)
        self.assertFalse(out["pass"])
        self.assertIn("leans toward the straight back", out["why"])


    def test_figure_width_exception_requires_one_confident_body(self):
        info = self.image("wide-cape", (100, 100), blocks=[
            ((8, 10, 91, 35), (200, 70, 140, 255)), ((35, 33, 65, 65), (200, 70, 140, 255)),
        ])
        self.use_pose(_FakeDWPose())
        self.assertTrue(ic.check_figures(info, self.ctx)["pass"])

        class Crowd(_FakeDWPose):
            def people(self, rgb):
                people = super().people(rgb)
                return people * 2

        self.use_pose(Crowd())
        report = ic.check_figures(info, self.ctx)
        self.assertFalse(report["pass"])
        self.assertEqual([p["check"] for p in report["problems"]], ["aspect"])

    def test_side_accents_ignore_face_features_but_keep_adjacent_pins(self):
        class Face(_FakeDWPose):
            def keypoints(self, rgb, box):
                pts, conf = super().keypoints(rgb, box)
                pts[40:91, 0] = np.linspace(30, 45, 51)
                pts[40:91, 1] = np.linspace(12, 20, 51)
                return pts, conf

        self.use_pose(Face())
        body = ((10, 7, 69, 99), (100, 75, 151, 255))
        reference = self.image("pins", (80, 112), blocks=[
            body, ((20, 15, 22, 18), (250, 165, 10, 255)),
            ((55, 15, 57, 18), (46, 240, 70, 255)), ((34, 15, 36, 18), (35, 96, 208, 255)),
            ((28, 15, 28, 18), (236, 33, 156, 255)),
        ])
        candidate = self.image("no-pins", (80, 112), blocks=[body])
        candidate["crop_px"] = [0, 0, 80, 112]
        result = ic.check_accents(self.ctx, candidate, reference, yaw=90)
        self.assertEqual({row["hex"] for row in result["missing"]}, {"#FAA50A", "#2EF046"})

    def test_accents_keep_one_in_a_200_pixel_head_and_at_area_limit(self):
        for w, h in ((20, 36), (100, 100)):
            with self.subTest(w=w, h=h):
                body = ((1, 1, w, h), (100, 75, 151, 255))
                ref = self.image(f"pin-{w}", (w + 2, h + 2),
                                 blocks=[body, ((8, 5, 10, 5), (250, 165, 10, 255))])
                cand = self.image(f"no-pin-{w}", (w + 2, h + 2), blocks=[body])
                crop = [0, 0, w + 2, h + 2]
                preserved = ic.check_accents(self.ctx, {**ref, "crop_px": crop}, ref, yaw=0)
                self.assertTrue(preserved["pass"])
                self.assertEqual(preserved["retention_min"], 1.0)
                cand["crop_px"] = crop
                out = ic.check_accents(self.ctx, cand, ref, yaw=0)
                self.assertEqual(out["checked"], 1)
                self.assertEqual(out["missing"][0]["ref_box"],
                                 [round(8 / (w + 2), 4), round(5 / (h + 2), 4),
                                  round(11 / (w + 2), 4), round(6 / (h + 2), 4)])

    def test_accents_require_both_head_crops_at_least_32_pixels(self):
        tall = self.image("tall-head", (32, 126), blocks=[((5, 5, 26, 120), (100, 75, 151, 255))])
        short = self.image("short-head", (32, 100), blocks=[((5, 5, 26, 94), (100, 75, 151, 255))])
        self.use_pose(_FakeDWPose())
        self.assertEqual(ic.check_accents(self.ctx, tall, tall, yaw=0)["mode"], "head_crop_1x")
        self.assertNotIn("mode", ic.check_accents(self.ctx, tall, short, yaw=0))

    def test_multicolour_accents_cluster_repeatably(self):
        aubergine = (106, 55, 97, 255)
        base = ((1, 1, 58, 98), aubergine)
        colours = [(197, 206, 26), (66, 164, 148), (233, 155, 107), (100, 227, 117), (127, 33, 236),
                   (85, 122, 61), (146, 131, 34), (63, 28, 217), (58, 78, 147), (99, 94, 145)]
        positions = [(x, y) for y in (3, 10, 17) for x in (5, 15, 25, 35, 45, 53)]
        patches = [((x + 1, y + 1, x + 2, y + 2), (*colours[i % len(colours)], 255))
                   for i, (x, y) in enumerate(positions)]
        ref = self.image("clustered-pins", (60, 100), blocks=[base, *patches])
        candidate = self.image("plain-hair", (60, 100), blocks=[base])
        candidate["crop_px"] = [0, 0, 60, 100]
        result = ic.check_accents(self.ctx, candidate, ref, yaw=0)
        self.assertEqual(result["checked"], 5)
        self.assertEqual({row["hex"] for row in result["missing"]},
                         {"#C5CE1A", "#E99B6B", "#621EE2", "#678D4E", "#64E375"})

    def test_all_unreadable_body_hands_are_reported_as_abstentions(self):
        info = self.image("two-hands", (160, 112), blocks=[((15, 7, 140, 103), (124, 85, 150, 255))])
        self.use_pose(_FakeDWPose())
        empty_detector = lambda _rgb: {"orig": [], "flip": [], "hires": []}
        result = ic.check_hands(self.ctx, info, detector=empty_detector)
        self.assertIsNone(result["pass"])
        self.assertEqual(result["verdict"], "cannot_judge")
        self.assertEqual(result["evaluated"], 2)
        self.assertEqual(set(result["cannot_judge"]), {"l", "r"})

    def test_body_hand_report_uses_forearm_direction_and_abbreviates_reasons(self):
        class BodyPose(_FakeDWPose):
            def keypoints(self, rgb, box):
                pts, conf = super().keypoints(rgb, box)
                pts[5], pts[7], pts[9] = [180, 260], [250, 225], [195, 214]
                pts[91:112] = [192, 160]
                pts[91], pts[92] = [104, 72], [281.2, 248]
                conf[112:] = 0
                return pts, conf

        bad, unshifted = _hand_crop(drop=("index",))

        def detector(rgb):
            detections = unshifted(rgb)
            detections["flip"] = [
                {**row, "keypoints": [[x + 30, y + 18] for x, y in row["keypoints"]]}
                for row in detections["flip"]
            ]
            return detections

        photo = Image.new("RGB", (320, 320), (200, 200, 200))
        ImageDraw.Draw(photo).rectangle([6, 50, 46, 294], fill=(79, 115, 200))
        photo.paste(bad, (64, 32))
        path = self.folder / "body-hand.png"
        photo.save(path)
        self.use_pose(BodyPose())
        info = self.ctx.load_image(path)
        result = ic.check_hands(self.ctx, info, detector=detector)
        self.assertFalse(result["pass"])
        self.assertEqual(result["evaluated"], 1)
        self.assertGreaterEqual(len(result["failed"]["l"]), 3)
        self.assertEqual(result["why"], "l:kp_finger_count(4),detector_flip_disagree(0.55)")
        self.assertEqual(result["hands"]["l"]["second_finger_count"], 2)


class InspectionBoundaries(PixelFixtures, unittest.TestCase):
    def test_item_masks_report_share_colour_and_first_score(self):
        info = self.image("clothes", (12, 12), blocks=[((2, 2, 9, 9), (30, 110, 200, 255))])

        def predict(image, phrases):
            mask = np.zeros((image.height, image.width), bool)
            mask[3:7, 3:7] = True
            results = {"badge": ([0.87], [mask])}
            return [results.get(phrase, ([], [])) for phrase in phrases]

        result = ic.check_items_batch([info], ["badge", "ribbon"], predictor=predict)[0]
        self.assertFalse(result["pass"])
        self.assertEqual(result["present"], ["badge"])
        self.assertEqual(result["missing"], ["ribbon"])
        badge = result["items"]["badge"]
        self.assertEqual((badge["box"], badge["share"], badge["hex"], badge["score"]),
                         ([0.25, 0.25, 0.5833, 0.5833], 0.25, "#1E6EC8", 0.87))

    def test_similarity_uses_staged_models_and_the_right_reference_row(self):
        ref = self.image("ref", (12, 12), blocks=[((2, 2, 9, 9), (40, 60, 135, 255))])
        first = self.image("a", (12, 12), blocks=[((2, 2, 9, 9), (80, 110, 140, 255))])
        second = self.image("b", (12, 12), blocks=[((2, 2, 9, 9), (195, 80, 55, 255))])
        weights = self.folder / "extras/siglip-base-patch16-224/model.safetensors"
        weights.parent.mkdir(parents=True)
        weights.touch()

        class Features:
            def __init__(self, values):
                self.values = np.asarray(values, np.float32)

            def float(self):
                return self

            def numpy(self):
                return self.values

        def normalize(tensor, *, dim):
            self.assertEqual(dim, -1)
            norm = np.linalg.norm(tensor.values, axis=dim, keepdims=True)
            return Features(tensor.values / norm)

        def image_features(*, pixel_values):
            self.assertEqual(pixel_values.shape, (3, 3, 224, 224))
            self.assertTrue((-1 <= pixel_values).all())
            self.assertTrue((pixel_values <= 1).all())
            return Features([[0, 2], [3, 4], [4, 0]])

        model = SimpleNamespace(get_image_features=image_features,
                                get_text_features=lambda **kwargs: Features([[0, 3], [5, 0]]))
        model_factory = Mock()
        model_factory.from_pretrained.return_value.eval.return_value = model

        def tokenize(prompt, *, padding, max_length, truncation, return_tensors):
            self.assertEqual((prompt, padding, max_length, truncation, return_tensors),
                             (["blue cloth"], "max_length", 64, True, "pt"))
            return {"input_ids": [[1]]}

        tokenizer_factory = Mock()
        tokenizer_factory.from_pretrained.return_value = tokenize
        fake_torch = SimpleNamespace(from_numpy=lambda a: a, inference_mode=nullcontext,
                                     nn=SimpleNamespace(functional=SimpleNamespace(normalize=normalize)))
        fake_transformers = SimpleNamespace(SiglipModel=model_factory, SiglipTokenizer=tokenizer_factory)
        with (
            patch.dict(os.environ, {"ARTPIPE_EXTRA_MODELS": str(weights.parent.parent)}),
            patch("paths.runtime_home", self.folder),
            patch("paths.code_root", self.folder),
            patch("dircheck.find_dinov3_weights", return_value=self.folder / "dino.safetensors"),
            patch("dircheck._compute_dinov3_embeddings",
                  return_value=([[0.6, 0.8], [0.8, 0.6], [1, 0], [0, 1], [0.8, 0.6], [0, 1]], {})) as embed,
            patch.dict(sys.modules, {"torch": fake_torch, "transformers": fake_transformers}),
        ):
            result = ic.inspect_images([first["path"], second["path"]], ref=ref["path"], checks=["similarity"],
                                       prompt="blue cloth", yaw=0)
            rows = [record["checks"]["similarity"] for record in result["results"]]
        self.assertEqual([r["dino_figure"] for r in rows], [0.6, 0.8])
        self.assertEqual([r["dino_head"] for r in rows], [1.0, 0.6])
        self.assertEqual([r["siglip_ref"] for r in rows], [0.0, 0.6])
        self.assertEqual([r["siglip_prompt"] for r in rows], [1.0, 0.8])
        self.assertEqual([r["pass"] for r in rows], [False, True])
        self.assertEqual(embed.call_args.kwargs["device_pref"], "cpu")
        model_factory.from_pretrained.assert_called_once_with(weights.parent, local_files_only=True)

    def test_lookreview_batches_candidates_and_combines_both_thresholds(self):
        red = self.image("red", (8, 8), bg=(200, 30, 30, 255))
        blue = self.image("blue", (8, 8), bg=(0, 80, 200, 255))
        green = self.image("green", (8, 8), bg=(15, 180, 30, 255))

        def judge(step, resolve, brief):
            self.assertEqual(step["device"], "cpu")
            self.assertEqual(brief, {"brief": "Simple study"})
            self.assertEqual(len(step["_pairs"]), 2)
            for pair, pixel, drift, adherence in zip(step["_pairs"], [(200, 30, 30), (0, 80, 200)],
                                                      [0.45, 0.2], [0.55, 0.54], strict=True):
                with Image.open(resolve(pair[0])) as image:
                    self.assertEqual(image.convert("RGB").getpixel((0, 0)), pixel)
                with Image.open(resolve(pair[1])) as image:
                    self.assertEqual(image.convert("RGB").getpixel((0, 0)), (15, 180, 30))
                yield json.dumps(dict(drift=drift, adherence=adherence, confidence=0.9, uncertain=False, text=""))

        fake_torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
        with (
            patch.dict(sys.modules, {"torch": fake_torch}),
            patch.dict(os.environ, {"ARTPIPE_REVIEW_LOG": str(self.folder / "review.jsonl")}),
            patch("setup_settings.configured_gpu_device", return_value=None),
            patch("capabilities.lookreview.run.judge", side_effect=judge) as model,
            patch("capabilities.lookreview.run.gpu", return_value=nullcontext()) as gpu,
        ):
            results = ic.check_lookreview_batch([red, blue], green, "Simple study")
            inspected = ic.inspect_images([red["path"], blue["path"]], ref=green["path"],
                                          checks=["lookreview"], prompt="Simple study")
        self.assertEqual([row["pass"] for row in results], [True, False])
        self.assertEqual([row["adherence"] for row in results], [0.55, 0.54])
        self.assertIn("adherence=0.54", results[1]["why"])
        self.assertEqual([row["checks"]["lookreview"] for row in inspected["results"]], results)
        model.assert_called_once()
        gpu.assert_not_called()

    def test_batch_dispatch_keeps_vlm_failure_details_and_clock_precision(self):
        self.assertEqual(ic.inspect_batch([])["count"], 0)
        with patch.object(ic, "time", SimpleNamespace(monotonic=Mock(side_effect=[0, 0.12349]))):
            self.assertEqual(ic.inspect_batch([])["cost"]["seconds"], 0.123)
        image = self.image("sample", (16, 16), blocks=[((4, 4, 10, 10), (150, 130, 100, 255))])
        with patch("vlm_client.configured", return_value=False):
            answer = ic.ask_vlm_counted(image, "How many?")
        self.assertEqual(answer["cost"], {"vlm_calls": 0, "images": 0, "seconds": 0.0, "est_tokens": 0})
        with (patch("vlm_client.configured", return_value=True),
              patch("vlm_client.ask", return_value="One.") as ask):
            result = ic.inspect_batch({"items": [{"id": "case", "image": image["path"],
                                                 "checks": "basics", "ask": "How many?"}]}, short=True)
        self.assertEqual(result["cost"]["vlm_calls"], 1)
        row = result["results"][0]
        self.assertEqual(row["id"], "case")
        self.assertEqual(row["vlm"]["answer"], "One.")
        self.assertIn("How many?", ask.call_args.args[0])


    def test_brief_uses_requested_view_and_retries_bad_briefs_per_candidate(self):
        import refbrief

        brief = self.folder / "brief"
        refbrief.init(brief, name="study")
        image = self.image("study", (96, 112), blocks=[((15, 7, 79, 103), (124, 85, 150, 255))])
        for view, item in (("front", "badge"), ("back", "ribbon")):
            refbrief.add(brief, image["path"], ref_id=view, note=f"Inspect the {item}",
                         roles=[{"role": "outfit", "items": [item]}])
            doc = refbrief.load(brief)
            doc["references"][view]["views"] = {view: {"label": view, "box": [0, 0, 96, 112], "offset": [0, 0]}}
            refbrief.save(brief, doc)
        ctx = ic.Context()
        ctx._dw = _FakeDWPose()

        def no_segments(_image, phrases):
            return [([], []) for _ in phrases]

        with patch("dircheck.find_dinov3_weights", return_value=None):
            for yaw, want in ((0, "badge"), (180, "ribbon")):
                with self.subTest(yaw=yaw):
                    result = ic.inspect_images([image["path"]], brief=brief, yaw=yaw,
                                               ctx=ctx, predictor=no_segments)
                    self.assertIn("turnangle", result["checks"])
                    self.assertIn(want, result["checks"]["brief"]["roles"]["items"]["missing"])
            broken = ic.check_brief_batch(ctx, [image, image], self.folder / "missing")
        self.assertEqual([row["fails"] for row in broken], [["figure"], ["figure"]])
        self.assertEqual([row["why"] for row in broken], ["failed roles: figure", "failed roles: figure"])
        self.assertTrue(all("No brief" in row["roles"]["figure"]["note"] for row in broken))

    def test_ranked_candidates_keep_each_verdict_reason_and_rotation(self):
        clean = self.image("good", (32, 32), bg=(230, 230, 230, 255),
                           blocks=[((9, 7, 22, 26), (120, 100, 180, 255))])
        cropped = self.image("cut", (32, 32), bg=(230, 230, 230, 255),
                             blocks=[((0, 6, 16, 25), (120, 100, 180, 255))])
        result = ic.inspect_images([cropped["path"], clean["path"]], checks=["basics", "rotation"],
                                   ref=clean["path"], yaw=360, ctx=self.ctx)
        self.assertEqual(result["pick"], clean["path"])
        self.assertEqual([r["pass"] for r in result["ranking"]], [True, False])
        self.assertIn("severely cut off at edge", result["ranking"][1]["reasons"]["basics"])
        self.assertEqual(result["results"][1]["checks"]["rotation"]["mode"], "drift_360")

    def test_batch_hand_kind_dispatches_when_checks_are_omitted(self):
        image = self.image("crop", (32, 32), blocks=[((6, 6, 26, 26), (190, 140, 96, 255))])
        with (
            patch.object(ic, "_DWPOSE_SINGLETON", None),
            patch("refpose.DWPose", return_value=_FakeDWPose()),
        ):
            result = ic.inspect_batch([{"kind": "hand", "image": image["path"], "crop": "0 0 1 1"}],
                                      hand_detector=lambda _rgb: {"orig": [], "flip": [], "hires": []})
        self.assertEqual(set(result["results"][0]["checks"]), {"hands"})
        self.assertEqual(result["results"][0]["checks"]["hands"]["verdict"], "cannot_judge")

    def test_legacy_cuda_availability_does_not_imply_a_second_device(self):
        fake = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True))
        with (
            patch.dict(sys.modules, {"torch": fake}),
            patch("setup_settings.configured_gpu_device", return_value="cuda:1"),
            patch("capabilities.lookreview.run.gpu", side_effect=AssertionError("must not allocate a real GPU")),
            self.assertRaisesRegex(RuntimeError, "Configured gpu_device='cuda:1' was not found"),
        ):
            ic.check_lookreview_batch([], {})

    def test_item_dominant_colour_is_stable_when_clustering_texels(self):
        colours = np.array([[97, 129, 188], [209, 225, 23], [159, 40, 207], [209, 129, 237],
                            [183, 24, 73]], np.uint8)
        pixels = np.repeat(colours, [5, 4, 3, 2, 2], axis=0)
        blocks = [((1, 1, 8, 8), (15, 70, 195, 255))]
        for i, colour in enumerate(pixels):
            y, x = divmod(i, 4)
            blocks.append(((x + 3, y + 3, x + 3, y + 3), (*map(int, colour), 255)))
        info = self.image("badge", (10, 10), blocks=blocks)

        def predict(image, phrases):
            mask = np.zeros((image.height, image.width), bool)
            mask[3:7, 3:7] = True
            return [([0.9], [mask]) for _ in phrases]

        item = ic.check_items_batch([info], ["badge"], predictor=predict)[0]["items"]["badge"]
        self.assertEqual(item["hex"], "#A533AE")
