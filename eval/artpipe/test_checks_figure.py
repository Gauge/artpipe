"""Known-answer tests for foreground isolation and mask geometry."""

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

from checks import figure


class FigureMaskTests(unittest.TestCase):
    def test_border_ring_has_all_four_sides_and_caps_default_width(self):
        a = np.arange(160 * 160 * 3).reshape(160, 160, 3)
        for size, width, pad in ((160, None, 4), (35, None, 1), (3, 0, 1), (3, 10, 3), (30, 2, 2)):
            v = a[:size, :size]
            with self.subTest(size=size, width=width):
                np.testing.assert_array_equal(
                    figure._border_ring(v, width),
                    np.vstack([v[:pad].reshape(-1, 3), v[-pad:].reshape(-1, 3),
                               v[:, :pad].reshape(-1, 3), v[:, -pad:].reshape(-1, 3)]),
                )

    def test_alpha_requires_visible_and_transparent_pixels_in_rgba(self):
        for alphas, expected in (([0, 127], False), ([249, 128], True), ([250, 255], False), ([0, 128], True)):
            rgba = np.zeros((1, 2, 4), np.uint8)
            rgba[..., 3] = alphas
            with self.subTest(alphas=alphas):
                self.assertEqual(figure.has_transparency(Image.fromarray(rgba)), expected)
                self.assertFalse(figure.has_transparency(rgba[..., :3]))
                self.assertFalse(figure.has_transparency(rgba[..., 3]))

    def test_clean_mask_keeps_diagonal_links_and_inclusive_size_floor(self):
        mask = np.zeros((12, 16), bool)
        mask[1:3, 1:3] = True
        mask[3, 3] = True
        mask[5:7, 5:7] = True
        mask[9:11, 9] = True
        expected = mask.copy()
        expected[9:11, 9] = False
        np.testing.assert_array_equal(figure.clean_mask(mask), expected)
        np.testing.assert_array_equal(figure.clean_mask(mask, 0.36, relative_to="foreground"), expected)
        np.testing.assert_array_equal(figure.clean_mask(mask, 0.36), np.zeros_like(mask))
        expected[5:7, 5:7] = False
        np.testing.assert_array_equal(figure.clean_mask(mask, min_px=8, keep_largest=True), expected)
        np.testing.assert_array_equal(figure.clean_mask(np.zeros_like(mask)), np.zeros_like(mask))

    def test_envelope_fills_holes_and_closes_gaps(self):
        mask = np.zeros((18, 24), bool)
        mask[2:16, 2:10] = mask[2:16, 11:21] = True
        mask[6:10, 5:8] = False
        expected = mask.copy()
        expected[6:10, 5:8] = True
        np.testing.assert_array_equal(figure.envelope(mask, 0), expected)
        expected[3:15, 10] = True
        np.testing.assert_array_equal(figure.envelope(mask, 1), expected)
        np.testing.assert_array_equal(figure.envelope(np.zeros_like(mask)), np.zeros_like(mask))

    def test_trim_alpha_retains_one_pixel_cross(self):
        alpha = np.full((5, 7), 63, np.uint8)
        alpha[2, 3] = 128
        want = np.zeros_like(alpha)
        want[1:4, 3] = alpha[1:4, 3]
        want[2, 2:5] = alpha[2, 2:5]
        np.testing.assert_array_equal(figure.trim_alpha(alpha), want)

    def test_border_colour_distinguishes_mode_cluster_and_median(self):
        a = np.full((7, 7, 3), 120, np.uint8)
        a[0] = [70, 10, 20]
        a[-1] = [14, 94, 20]
        a[1:6, 0] = [124, 125, 122]
        a[1:6, -1] = [121, 123, 124]
        a[0, :2] = a[0, 2]
        self.assertEqual(figure.border_colour(Image.fromarray(a), method="dominant"), (14, 94, 20))
        self.assertEqual(figure.border_colour(a, method="median"), (70, 94, 20))
        clustered, spread = figure.border_colour(a, method="oklab_mode", return_spread=True)
        self.assertEqual(clustered, (122, 124, 123))
        self.assertAlmostEqual(spread, 152.22680447)

    def test_border_flood_respects_all_edges_and_four_connectivity(self):
        mask = np.zeros((9, 11), bool)
        mask[:2, 4] = mask[-2:, 5] = mask[2, :2] = mask[6, -2:] = True
        expected = mask.copy()
        mask[2, 5] = mask[5, 8] = mask[4:6, 4] = True
        np.testing.assert_array_equal(figure._border_flood(mask), expected)
        mask = mask & ~expected
        np.testing.assert_array_equal(figure._border_flood(mask), np.zeros_like(mask))

    def test_read_mask_coordinate_order_channels_and_threshold(self):
        luma = np.array([[127, 128, 255], [8, 220, 3]], np.uint8)
        alpha = np.array([[128, 127, 1], [220, 5, 0]], np.uint8)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "mask.png"
            Image.fromarray(np.dstack([luma, alpha])).save(path)
            np.testing.assert_array_equal(figure.read_mask_array(path, (3, 2)), luma >= 128)
            rgba = Image.fromarray(np.dstack([luma] * 3 + [alpha]))
            rgba.save(path)
            np.testing.assert_array_equal(figure.read_mask_array(path), alpha >= 128)
            np.testing.assert_array_equal(figure.read_mask_array(rgba), luma >= 128)
        rgb = np.dstack([luma, alpha, alpha])
        np.testing.assert_array_equal(figure.read_mask_array(rgb), luma >= 128)
        np.testing.assert_array_equal(figure.read_mask_array(rgb >= 128), luma >= 128)
        with self.assertRaisesRegex(ValueError, "mask is 3x2, expected 2x3"):
            figure.read_mask_array(luma, (2, 3))
        np.testing.assert_array_equal(figure.figure_mask(rgb, mask=luma), luma >= 128)
        self.assertEqual(figure.figure_box(luma >= 128), (1, 0, 3, 2))
        self.assertIsNone(figure.figure_box(luma > 255))

    def test_foreground_alpha_holes_and_figure_height(self):
        rgba = np.zeros((12, 13, 4), np.uint8)
        rgba[3:9, 4:10] = [20, 40, 200, 128]
        rgba[5:7, 6:8, 3] = 10
        rgba[2, 4:6, 3] = 255
        actual, backdrop = figure.foreground(rgba)
        self.assertEqual(backdrop, "transparent")
        np.testing.assert_array_equal(actual, rgba[..., 3] >= 128)
        filled = actual.copy()
        filled[5:7, 6:8] = True
        np.testing.assert_array_equal(figure.foreground(rgba, fill_holes=True)[0], filled)
        self.assertEqual(figure.figure_height(rgba), 6.)
        rgba[2, 6, 3] = 128
        self.assertEqual(figure.figure_height(rgba), 7.)
        rgba[:] = 0
        self.assertEqual(figure.figure_height(rgba), 12.)

    def test_flat_foreground_pockets_preserve_highlight_and_filled_variant(self):
        a = np.full((70, 90, 3), 245, np.uint8)
        a[14:56, 20:70] = [70, 120, 190]
        a[23:34, 27:38] = [245, 245, 245]
        a[40:49, 40:50] = [241, 242, 245]
        a[40:46, 55:61] = [245, 245, 245]
        expected = np.zeros(a.shape[:2], bool)
        expected[14:56, 20:70] = True
        whole = expected.copy()
        expected[23:34, 27:38] = False
        found, bg = figure.foreground(a, inner_sheet=False)
        self.assertEqual(bg, [245, 245, 245])
        np.testing.assert_array_equal(found, expected)
        np.testing.assert_array_equal(figure.foreground(a, inner_sheet=False, fill_holes=True)[0], whole)
        explicit, bg = figure.foreground(a, tolerance=0.)
        self.assertEqual(bg, [245, 245, 245])
        expected[40:49, 40:50] = False
        np.testing.assert_array_equal(explicit, expected)

    def test_rgb_mat_inner_sheet_and_nonflat_fallback(self):
        a = np.full((100, 120, 3), 20, np.uint8)
        a[17:79, 22:104] = [223, 224, 225]
        a[26:66, 42:76] = [170, 50, 38]
        expected = np.zeros(a.shape[:2], bool)
        expected[26:66, 42:76] = True
        actual, bg = figure.foreground(a)
        self.assertEqual(bg, [223, 224, 225])
        np.testing.assert_array_equal(actual, expected)
        full, bg = figure.foreground(a, inner_sheet=False)
        self.assertEqual(bg, [20, 20, 20])
        self.assertEqual(figure.figure_box(full), (22, 17, 104, 79))
        nonflat = np.tile(np.arange(0, 240, 8, dtype=np.uint8)[None, :, None], (30, 1, 3))
        self.assertEqual(figure.foreground(nonflat), (None, None))
        with self.assertRaisesRegex(ValueError, "No flat background or alpha"):
            figure.figure_mask(nonflat, require_flat=True)
        result, bg = figure.foreground(nonflat, fallback=True)
        self.assertEqual(bg, [116, 116, 116])
        self.assertEqual(int(result.sum()), 660)

    def test_inspect_alpha_reports_raw_components_and_keeps_largest_speck(self):
        rgba = np.zeros((52, 57, 4), np.uint8)
        rgba[10:13, 12:17, 3] = 128
        rgba[40, 40, 3] = 255
        data = figure.inspect_figure(rgba, speck_reach=0)
        self.assertEqual(set(data), {"fg", "raw", "bg", "envelope", "shade"})
        self.assertIsNone(data["bg"])
        self.assertEqual(figure.figure_box(data["fg"]), (12, 10, 17, 13))
        np.testing.assert_array_equal(data["raw"], rgba[..., 3] >= 128)
        np.testing.assert_array_equal(data["envelope"], data["fg"])
        self.assertFalse(data["shade"].any())

    def test_inspect_rgb_removes_low_neutral_connected_shadow(self):
        a = np.full((64, 64, 3), [225, 225, 225], np.uint8)
        a[12:47, 22:43] = [120, 30, 60]
        a[45:49, 15:22] = [187, 187, 187]
        a[20:22, 32:34] = [225, 225, 225]
        a[19:21, 45:47] = [5, 170, 70]
        want = np.zeros(a.shape[:2], bool)
        want[12:47, 22:43] = True
        facts = figure.inspect_figure(a, speck_reach=0)
        self.assertEqual(facts["bg"], (225, 225, 225))
        np.testing.assert_array_equal(facts["fg"], want)
        self.assertTrue(facts["raw"][47, 17])
        self.assertTrue(facts["shade"][47, 17])
        self.assertFalse(facts["envelope"][47, 17])
        self.assertTrue(facts["envelope"][20, 33])

    def test_pillow_palette_images_use_rgb_not_palette_indices(self):
        img = Image.fromarray(np.zeros((9, 11), np.uint8)).convert("P")
        img.putpalette([19, 49, 79, 253, 1, 60] + [0] * (256 * 3 - 6))
        img.paste(1, (3, 4, 8, 7))
        self.assertEqual(figure.border_colour(img), (19, 49, 79))
        self.assertEqual(figure.figure_box(figure.figure_mask(img)), (3, 4, 8, 7))

    def test_four_connected_flood_reaches_each_edge_even_for_single_row_or_column(self):
        for original in (np.array([[True, False, True]]), np.array([[True, False, True]]).T):
            np.testing.assert_array_equal(figure._border_flood(original), original)
        paths = (((0, 1), (1, 1)), ((-1, 2), (-2, 2)), ((1, 0), (1, 1)), ((2, -1), (2, -2)))
        for edge, inward in paths:
            with self.subTest(edge=edge):
                a = np.zeros((4, 4), bool)
                a[edge] = a[inward] = True
                np.testing.assert_array_equal(figure._border_flood(a), a)

    def test_backdrop_removal_skips_empty_and_paper_lineart(self):
        a = np.zeros((40, 40, 3), np.uint8)
        empty = np.zeros((40, 40), bool)
        ground = np.ones_like(empty)
        np.testing.assert_array_equal(figure._remove_enclosed_backdrop(a, empty, ground), empty)
        fg = empty.copy()
        fg[10:30, 10:30] = True
        np.testing.assert_array_equal(figure._remove_enclosed_backdrop(a, fg, empty), fg)
        a[fg] = 255
        a[11:29, 11:29] = 0
        np.testing.assert_array_equal(figure._remove_enclosed_backdrop(a, fg, ~fg), fg)

    def test_pocket_thresholds_use_distance_and_relative_area(self):
        rgb = np.zeros((400, 400, 3), float)
        fg = np.zeros(rgb.shape[:2], bool)
        fg[15:-15, 15:-15] = True
        rgb[fg, 0] = 10.
        rgb[100:114, 100:112, 0] = 1.15
        rgb[140:150, 140:150, 0] = 0.
        rgb[200:214, 200:212, 0] = 1.16
        with mock.patch.object(figure, "_srgb_to_lab", side_effect=lambda x: x):
            actual = figure._remove_enclosed_backdrop(rgb, fg, ~fg)
        expected = fg.copy()
        expected[100:114, 100:112] = False
        np.testing.assert_array_equal(actual, expected)

    def test_lab_flood_keeps_an_exact_tolerance_boundary(self):
        # An isolated perturbation in the border establishes 0 spread.
        lab = np.zeros((8, 10, 3), dtype=float)
        lab[4:6, 2:4, 0] = 4.
        lab[4:6, 6:8, 0] = 4.1
        expected = np.zeros(lab.shape[:2], bool)
        expected[4:6, 6:8] = True
        with mock.patch.object(figure, "_srgb_to_lab", side_effect=lambda x: x):
            fg, bg = figure._flood_lab(lab)
        np.testing.assert_array_equal(fg, expected)
        self.assertEqual(bg, [0, 0, 0])

    def test_inner_sheet_retains_required_minimum_inset_dimensions(self):
        rgb = np.zeros((64, 75, 3), np.uint8)
        rgb[12:48, 15:51] = 245
        rgb[20:36, 25:41] = [170, 40, 20]
        mask = np.zeros(rgb.shape[:2], bool)
        mask[12:48, 15:51] = True
        fg, bg = figure._inner_sheet(rgb, mask)
        expected = np.zeros_like(mask)
        expected[20:36, 25:41] = True
        np.testing.assert_array_equal(fg, expected)
        self.assertEqual(bg, [245, 245, 245])
        with mock.patch.object(figure, "_flood_lab", wraps=figure._flood_lab) as flood:
            figure._inner_sheet(rgb, mask)
        np.testing.assert_array_equal(flood.call_args.args[0], rgb[14:46, 17:49])
        self.assertTrue(flood.call_args.kwargs["remove_pockets"])

    def test_fallback_preserves_low_contrast_marks_when_flood_finds_no_shape(self):
        rgb = np.full((40, 40, 3), 255, np.uint8)
        rgb[18, 16:19] = 234
        result, bg = figure.foreground(rgb, fallback=True, tolerance=30)
        want = np.zeros(rgb.shape[:2], bool)
        want[18, 16:19] = True
        np.testing.assert_array_equal(result, want)
        self.assertEqual(bg, [255, 255, 255])
        self.assertEqual(figure.figure_height(rgb), 40.)

    def test_inspect_keeps_two_alpha_components_of_at_least_sixteen(self):
        rgba = np.zeros((40, 40, 4), np.uint8)
        rgba[2:6, 2:6, 3] = 128
        rgba[32:37, 31:36, 3] = 250
        want = rgba[..., 3] >= 128
        np.testing.assert_array_equal(figure.inspect_figure(rgba)["fg"], want)
        np.testing.assert_array_equal(figure.extract_foreground(rgba)[1], want)

    def test_inspect_exact_chroma_and_lightness_boundaries(self):
        rgb = np.full((64, 64, 3), [246, 200, 170], np.uint8)
        lab = np.zeros((64, 64, 3), float)
        lab[..., 0] = 1.0
        lab[13:50, 18:45] = [.4, .2, .1]
        lab[48:51, 11:18] = [.75, .02, 0]
        lab[48:51, 45:52] = [.75, .0201, 0]
        lab[52:55, 32:36] = [1., .0, .0]
        with mock.patch.object(figure, "_srgb_to_oklab", return_value=lab):
            d = figure.inspect_figure(rgb, speck_reach=1)
        want = np.zeros(rgb.shape[:2], bool)
        want[13:50, 18:45] = True
        want[48:51, 45:52] = True
        np.testing.assert_array_equal(d["fg"], want)
        shadow = np.zeros(rgb.shape[:2], bool)
        shadow[48:51, 11:18] = True
        np.testing.assert_array_equal(d["shade"], shadow)
        self.assertEqual(d["bg"], (246, 200, 170))

    def test_inspect_uses_foreground_area_and_edge_reach(self):
        a = np.full((400, 400, 3), 244, np.uint8)
        a[30:90, 40:80] = [170, 60, 90]
        a[93:97, 96:100] = [170, 60, 90]
        want = np.zeros(a.shape[:2], bool)
        want[30:90, 40:80] = want[93:97, 96:100] = True
        out = figure.inspect_figure(a, speck_reach=0)
        np.testing.assert_array_equal(out["fg"], want)
        np.testing.assert_array_equal(figure.extract_foreground(a)[1], want)

    def test_alpha_zero_radius_and_opaque_rgba_border_methods(self):
        a = np.full((8, 10, 4), [220, 213, 208, 250], np.uint8)
        a[3:6, 3:7, :3] = [130, 55, 200]
        for method in ("dominant", "median", "oklab_mode"):
            with self.subTest(method=method):
                self.assertEqual(figure.border_colour(a, method=method), (220, 213, 208))
        for fallback in (False, True):
            fg, bg = figure.foreground(a, fallback=fallback, tolerance=35)
            self.assertEqual(bg, [220, 213, 208])
            self.assertEqual(figure.figure_box(fg), (3, 3, 7, 6))
        a[3:7, 3:7, :3] = [130, 55, 200]
        fig = figure.inspect_figure(a)
        self.assertEqual(fig["bg"], (220, 213, 208))
        self.assertEqual(figure.figure_box(fig["fg"]), (3, 3, 7, 7))
        self.assertEqual(figure.extract_foreground(a)[2], (220, 213, 208))

    def test_lab_flood_acceptance_checks_exact_sixty_percent_and_six_lab_radius(self):
        a = np.zeros((8, 10, 3), float)
        a[3:5, 4:7, 0] = 20.
        expected = np.zeros(a.shape[:2], bool)
        expected[3:5, 4:7] = True
        for n, distance, success in ((6, 8., True), (11, 6.5, False), (11, 6., True)):
            border = np.zeros((10 if n == 6 else 20, 3), float)
            border[n:, 0] = distance
            with (
                self.subTest(n=n, distance=distance),
                mock.patch.object(figure, "_border_ring", return_value=border),
                mock.patch.object(figure, "_srgb_to_lab", side_effect=lambda x: x),
            ):
                mask, bg = figure._flood_lab(a)
                if success:
                    np.testing.assert_array_equal(mask, expected)
                    self.assertEqual(bg, [0, 0, 0])
                else:
                    self.assertIsNone(mask)
                    self.assertIsNone(bg)

    def test_lab_flood_scales_background_distance_with_ring_spread(self):
        a = np.zeros((8, 10, 3), float)
        a[2:4, 2:4, 0] = 4.2
        a[4:6, 5:7, 0] = 4.5
        ring = np.zeros((10, 3))
        ring[:5, 0] = -.9
        ring[5:, 0] = .9
        with (
            mock.patch.object(figure, "_border_ring", return_value=ring),
            mock.patch.object(figure, "_srgb_to_lab", side_effect=lambda x: x),
        ):
            mask, bg = figure._flood_lab(a)
        want = np.zeros(a.shape[:2], bool)
        want[4:6, 5:7] = True
        np.testing.assert_array_equal(mask, want)
        self.assertEqual(bg, [0, 0, 0])

    def test_default_lab_flood_removes_pockets_and_expands_inner_sheet_only_at_valid_width(self):
        a = np.full((70, 90, 3), 245, np.uint8)
        a[14:56, 20:70] = [70, 120, 190]
        a[23:34, 27:38] = [245, 245, 245]
        self.assertFalse(figure._flood_lab(a)[0][25, 30])
        self.assertTrue(figure._flood_lab(a, remove_pockets=False)[0][25, 30])
        mask = np.zeros(a.shape[:2], bool)
        mask[20:55, 22:62] = True
        self.assertIsNone(figure._inner_sheet(a, mask))
        mask[55, 22:62] = True
        mask[22, 26:46] = False
        self.assertIsNone(figure._inner_sheet(a, mask))

    def test_rgb_fallback_uses_ring_noise_percentile_and_rgb_distance(self):
        rgb = np.full((18, 22, 3), 100, np.uint8)
        rgb[4:8, 6:10] = 117
        rgb[10:14, 6:10] = 122
        rgb[3:7, 12:16] = 135
        border = np.full((100, 3), 100, np.uint8)
        border[:49] = 96
        border[-3:] = [[105] * 3, [112] * 3, [112] * 3]
        with (
            mock.patch.object(figure, "_flood_lab", return_value=(None, None)),
            mock.patch.object(figure, "_border_ring", return_value=border),
        ):
            mask, bg = figure.foreground(rgb, fallback=True)
        expected = np.zeros(rgb.shape[:2], bool)
        expected[10:14, 6:10] = expected[3:7, 12:16] = True
        self.assertEqual(bg, [100, 100, 100])
        np.testing.assert_array_equal(mask, expected)

    def test_inspection_caps_noisy_ground_and_uses_strict_raw_speck_threshold(self):
        rgb = np.full((30, 32, 3), 240, np.uint8)
        lab = np.zeros(rgb.shape, float)
        lab[0, 2:8, 1] = .072
        lab[2:7, 4:11, 1] = .08
        lab[22, 24, 1] = .06
        with (
            mock.patch.object(figure, "_srgb_to_oklab", return_value=lab),
            mock.patch.object(figure, "envelope", wraps=figure.envelope) as envelope,
        ):
            facts = figure.inspect_figure(rgb, speck_reach=1)
        ground = np.zeros(rgb.shape[:2], bool)
        ground[2:7, 4:11] = True
        ground[0, 2:8] = True
        np.testing.assert_array_equal(facts["fg"], ground)
        self.assertFalse(facts["raw"][22, 24])
        self.assertEqual([call.args[1] for call in envelope.call_args_list], [8, 1])

    def test_shadow_band_preserves_upstairs_shade_and_respects_colored_ground(self):
        rgb = np.full((40, 40, 3), 203, np.uint8)
        lab = np.full(rgb.shape, [.9, .125, .0], float)
        lab[8:32, 14:27] = [.65, .2, .1]
        lab[10:13, 10:14] = [.75, .125, .0]
        lab[29:32, 10:14] = [.75, .125, .0]
        with mock.patch.object(figure, "_srgb_to_oklab", return_value=lab):
            facts = figure.inspect_figure(rgb, shadow_band=1., speck_reach=0)
            narrow = figure.inspect_figure(rgb, shadow_band=.08, speck_reach=0)
        self.assertFalse(facts["fg"][10:13, 10:14].any())
        self.assertTrue(narrow["fg"][10:13, 10:14].all())
        self.assertFalse(narrow["fg"][29:32, 10:14].any())
        self.assertTrue(facts["shade"][29:32, 10:14].all())

    def test_extract_picks_largest_alpha_component_and_partial_opaque_edge(self):
        a = np.zeros((22, 22, 4), np.uint8)
        a[3:6, 3:8, 3] = 145
        a[10, 10, 3] = 255
        out, mask, bg = figure.extract_foreground(a)
        self.assertEqual(figure.figure_box(mask), (3, 3, 8, 6))
        self.assertEqual(out[5, 3, 3], 145)
        self.assertEqual(out[10, 10, 3], 0)
        self.assertIsNone(bg)

        lab = np.zeros((22, 22, 3), float)
        lab[3:8, 3:8, 1] = .2
        lab[4:6, 3, 1] = .0451
        b = np.full_like(a[..., :3], 200)
        fake_convert = lambda rgb: lab if rgb.shape == lab.shape else np.zeros_like(rgb, dtype=float)
        with mock.patch.object(figure, "_srgb_to_oklab", side_effect=fake_convert):
            out, mask, bg = figure.extract_foreground(b, cutout_opaque=True)
        self.assertEqual(figure.figure_box(mask), (3, 3, 8, 8))
        self.assertEqual(out[4:6, 3, 3].tolist(), [235, 235])
        self.assertEqual(out[5, 4, 3], 255)
        self.assertIsNone(bg)

    def test_lab_backdrop_stability_preserves_pockets_with_varying_lightness(self):
        shape = (90, 90)
        fg = np.zeros(shape, bool)
        fg[29:66, 29:66] = True
        noise = np.random.default_rng(0).uniform(-1, 1, shape)
        for spread, shading in ((.4, 1.16), (1.1, 2.005)):
            synthetic_lab = np.zeros(shape + (3,))
            synthetic_lab[..., 0] = 50 + spread * noise
            synthetic_lab[fg, 0] = 20
            synthetic_lab[37:42, 38:48, 0] = 50 + shading
            synthetic_lab[42:47, 38:48, 0] = 50 - shading
            with (
                self.subTest(spread=spread, shading=shading),
                mock.patch.object(figure, "_srgb_to_lab", side_effect=lambda x: x),
                mock.patch.object(cv2, "getStructuringElement", wraps=cv2.getStructuringElement) as kernel,
            ):
                actual = figure._remove_enclosed_backdrop(synthetic_lab, fg, ~fg)
            np.testing.assert_array_equal(actual, fg)
            self.assertEqual(kernel.call_args_list,
                             [mock.call(cv2.MORPH_ELLIPSE, (5, 5)), mock.call(cv2.MORPH_ELLIPSE, (55, 55))])

    def test_inner_sheet_rejects_incomplete_right_margin(self):
        rgb = np.full((60, 60, 3), 245, np.uint8)
        rgb[24:34, 24:36] = [150, 40, 50]
        ms = np.zeros(rgb.shape[:2], bool)
        ms[10:50, 10:50] = True
        ms[15:35, 47] = False
        self.assertIsNone(figure._inner_sheet(rgb, ms))

    def test_shadow_removal_preserves_top_boundary_and_small_or_separate_components(self):
        for second, height in ((False, 3), (True, 5)):
            rgb = np.full((70, 70, 3), 200, np.uint8)
            lab = np.full(rgb.shape, [.8, 0., 0.])
            lab[20:20 + height, 18:23] = [.4, .1, .1]
            lab[17:20, 10:30] = [.65, 0., 0.]
            want = np.zeros(rgb.shape[:2], bool)
            want[20:20 + height, 18:23] = True
            if second:
                lab[43:49, 48:53] = [.4, .1, .1]
                want[43:49, 48:53] = True
            with self.subTest(second=second), mock.patch.object(figure, "_srgb_to_oklab", return_value=lab):
                facts = figure.inspect_figure(rgb, shadow_band=1., speck_reach=0)
            np.testing.assert_array_equal(facts["fg"], want)
            np.testing.assert_array_equal(facts["shade"][17:20, 10:30], True)

    def test_extract_opaque_chooses_secondary_mode_at_minimum_support_and_size(self):
        rgb = np.full((32, 32, 3), [140, 148, 154], np.uint8)
        lab = np.full(rgb.shape, [.6, 0., 0.])
        lab[:, :7, 0] = .3
        lab[11:21, 12:23, 0] = .9
        ring = np.zeros((100, 3))
        ring[..., 0] = .6
        ring[:14, 0] = .3
        def oklab(x):
            return lab if x.shape == lab.shape else ring
        with (
            mock.patch.object(figure, "_srgb_to_oklab", side_effect=oklab),
            mock.patch.object(figure, "_border_ring", return_value=np.zeros((100, 3))) as border,
        ):
            _, fg, bg = figure.extract_foreground(rgb)
        self.assertEqual(border.call_args.kwargs["width"], 2)
        self.assertEqual(bg, (0, 0, 0))
        expected = np.zeros(rgb.shape[:2], bool)
        expected[11:21, 12:23] = True
        np.testing.assert_array_equal(fg, expected)

    def test_extract_opaque_skips_similar_secondary_mode(self):
        rgb = np.full((32, 32, 3), [180, 160, 145], np.uint8)
        lab = np.full(rgb.shape, [.6, 0., 0.])
        lab[:, :6, 0] = .526
        lab[11:21, 12:23, 0] = .8
        ring = np.full((100, 3), [.6, 0., 0.])
        ring[:20, 0] = .58
        def oklab(x):
            return lab if x.shape == lab.shape else ring
        with (
            mock.patch.object(figure, "_srgb_to_oklab", side_effect=oklab),
            mock.patch.object(figure, "_border_ring", return_value=np.zeros((100, 3))),
            mock.patch.object(np.linalg, "norm", wraps=np.linalg.norm) as norms,
        ):
            _, fg, _ = figure.extract_foreground(rgb)
        expected = np.zeros(rgb.shape[:2], bool)
        expected[11:21, 12:23] = True
        np.testing.assert_array_equal(fg, expected)
        self.assertEqual([call.args[0].shape for call in norms.call_args_list], [(100, 3), (32, 32, 3), (3,), (3,)])

    def test_extract_opaque_tolerance_reacts_to_border_noise_percentile(self):
        rgb = np.full((24, 27, 3), [180, 160, 145], np.uint8)
        lab = np.full(rgb.shape, [.6, 0., 0.])
        lab[4:8, 2:7, 0] = .655
        lab[9:13, 10:15, 0] = .700
        for variance_count, first_visible in ((10, True), (20, False)):
            ring = np.full((100, 3), [.6, 0., 0.])
            ring[:variance_count, 0] = .625
            def oklab(x):
                return lab if x.shape == lab.shape else ring
            with (
                self.subTest(count=variance_count),
                mock.patch.object(figure, "_srgb_to_oklab", side_effect=oklab),
                mock.patch.object(figure, "_border_ring", return_value=np.zeros((100, 3))),
            ):
                _, fg, _ = figure.extract_foreground(rgb)
            expected = np.zeros(rgb.shape[:2], bool)
            expected[4:8, 2:7] = first_visible
            expected[9:13, 10:15] = True
            np.testing.assert_array_equal(fg, expected)

    def test_extract_foreground_transparent_drops_specks_preserving_alpha(self):
        rgba = np.zeros((24, 28, 4), np.uint8)
        rgba[4:8, 5:9] = [30, 40, 50, 128]
        rgba[15, 15] = [8, 9, 10, 250]
        rgba[15, 17] = [22, 28, 11, 127]
        out, mask, bg = figure.extract_foreground(Image.fromarray(rgba), cutout_opaque=True)
        want = rgba.copy()
        want[15, 15, 3] = 0
        np.testing.assert_array_equal(out, want)
        np.testing.assert_array_equal(mask, want[..., 3] >= 128)
        self.assertIsNone(bg)

    def test_extract_opaque_background_modes_with_exact_soft_alpha(self):
        rgb = np.full((32, 32, 3), 220, np.uint8)
        rgb[-9:] = 244
        rgb[:7] = 196
        rgb[9:25, 10:21] = [180, 20, 40]
        rgb[12:16, 10] = [185, 195, 206]
        rgb[0, 15] = [195, 190, 200]
        out, mask, bg = figure.extract_foreground(rgb)
        self.assertEqual(bg, (220, 220, 220))
        self.assertEqual(figure.figure_box(mask), (10, 9, 21, 25))
        self.assertEqual(int(mask.sum()), 172)
        np.testing.assert_array_equal(out[..., 3], 255)
        cut, again, bg = figure.extract_foreground(rgb, cutout_opaque=True)
        np.testing.assert_array_equal(again, mask)
        np.testing.assert_array_equal(cut[..., :3], rgb)
        np.testing.assert_array_equal(cut[..., 3], mask.astype(np.uint8) * 255)
        self.assertIsNone(bg)
        full, empty, bg = figure.extract_foreground(np.full_like(rgb, 220), cutout_opaque=True)
        self.assertEqual(bg, (220, 220, 220))
        np.testing.assert_array_equal(full[..., 3], 255)
        self.assertFalse(empty.any())


if __name__ == "__main__":
    unittest.main()
