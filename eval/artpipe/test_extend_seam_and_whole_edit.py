"""Deterministic CPU tests for Task A (`extend_blend`) and Task B (`whole_edit`)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import contract  # noqa: E402
import edit_recipe  # noqa: E402
import extend_blend  # noqa: E402
import flat_pixel  # noqa: E402
import pattern_guide  # noqa: E402
import repaint  # noqa: E402
import steer  # noqa: E402
import visual  # noqa: E402
import whole_edit  # noqa: E402


def _scene_rgb(w: int, h: int) -> np.ndarray:
    """Smooth sky-over-planks scene with horizontal structure and a gentle horizontal gradient."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    sky = yy < h * 0.45
    r = np.where(sky, 110 + 25 * (xx / w) + 20 * (yy / (h * 0.45)), 125 + 18 * np.sin(yy / 4.5) + 8 * np.cos(xx / 30.0))
    g = np.where(sky, 155 + 18 * (xx / w) + 15 * (yy / (h * 0.45)), 105 + 14 * np.sin(yy / 4.5) + 6 * np.cos(xx / 30.0))
    b = np.where(sky, 215 - 15 * (yy / (h * 0.45)), 85 + 10 * np.sin(yy / 4.5))
    return np.clip(np.rint(np.stack([r, g, b], axis=-1)), 0, 255).astype(np.uint8)


class ReadRegressions(unittest.TestCase):
    def test_a_checker_pattern_continuing_verbatim_is_not_a_bad_join(self):
        y, x = np.ogrid[:129, :240]
        shade = (((x % 16 < 7) ^ (y % 16 < 7)) * 128 + 62).astype(np.uint8)
        full = np.stack([shade] * 3, axis=-1)
        source = full[:, 48:]
        facts = repaint.extend_check(full, source, (48, 0, 0, 0))
        self.assertTrue(facts["ok"], facts["reasons"])
        self.assertEqual(facts["exact_continuation_period"], 16)
        shifted = full.copy()
        shifted[:, :48] = np.roll(shifted[:, :48], 3, axis=1)
        self.assertNotIn("exact_continuation_period", repaint.extend_check(shifted, source, (48, 0, 0, 0)))

    def test_exact_core_check_counts_alpha_and_rejects_wrong_size(self):
        source = Image.new("RGBA", (81, 65), (98, 111, 130, 71))
        pad = (13, 0, 0, 0)
        canvas, _, _ = extend_blend.seam_cut_blend(source, Image.new("RGBA", (94, 65)), pad, 0)
        canvas.putpixel((52, 33), (98, 111, 130, 53))
        facts = repaint.extend_check(canvas, source, pad)
        self.assertEqual(facts["outside_changed"], 1)
        self.assertEqual(facts["alpha_max"], 18)
        self.assertFalse(facts["ok"])
        with self.assertRaisesRegex(ValueError, "expected.*94.*65"):
            repaint.extend_check(Image.new("RGBA", (95, 65)), source, pad)

    def test_target_with_no_connected_change_keeps_the_source(self):
        source = Image.new("RGBA", (301, 241), (140, 160, 180, 255))
        edit = source.copy()
        edit.paste((200, 20, 20, 255), (104, 115, 119, 135))
        target = np.zeros((241, 301), bool)
        target[100:151, 55:75] = True
        result, mask, facts = whole_edit.join_edit(source, edit, target_mask=target, op="remove")
        np.testing.assert_array_equal(result, source)
        self.assertFalse(facts["old_thing_check"]["gone"])

    def test_box_entirely_outside_the_image_refuses_to_guess(self):
        with self.assertRaisesRegex(ValueError, "box.*outside"):
            whole_edit.resolve_target_mask(None, (31, 33), "Remove the mark.", ".", box=[33, 0, 45, 9])

    def test_explicit_empty_element_does_not_enable_an_unscoped_edit(self):
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmp, patch.object(
            repaint, "resolve_element_mask", return_value=Image.new("L", (31, 33))
        ):
            with self.assertRaisesRegex(ValueError, "mark.*element.*box"):
                whole_edit.resolve_target_mask("source.png", (31, 33), "Replace the mark.", tmp,
                                               element="mark", predictor=object())

    def test_hidden_rgb_cannot_be_changed_or_counted_as_an_added_thing(self):
        source = Image.new("RGBA", (97, 81), (10, 20, 30, 0))
        edited = Image.new("RGBA", source.size, (220, 100, 150, 255))
        out, mask, _ = whole_edit.join_edit(source, edited, op="add")
        np.testing.assert_array_equal(out, source)
        self.assertIsNone(mask.getbbox())

    def test_an_unchanged_thin_target_cannot_be_reported_as_gone(self):
        source = np.zeros((71, 97, 3), np.uint8)
        target = np.zeros(source.shape[:2], bool)
        target[24, 10:80] = True
        source[target] = 230
        self.assertFalse(whole_edit.check_old_thing_gone(source, source.copy(), target, op="remove")["gone"])

    def test_protect_keeps_rgba_and_clears_reported_mask_inside_the_overlap(self):
        from unittest.mock import patch

        source = Image.fromarray(_scene_rgb(161, 129)).convert("RGBA")
        source.putpixel((155, 50), (17, 32, 67, 171))
        keep = Image.new("L", source.size)
        keep.paste(255, (154, 45, 161, 55))
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            source.save(dest / "source-input.png")
            keep.save(dest / "protect.png")
            raw = dest / "raw.png"
            Image.new("RGB", (192, 128), (173, 83, 110)).save(raw)
            for seam in (False, True):
                stage = dest / str(seam)
                stage.mkdir()
                step = {"kind": "repaint", "engine": "klein", "id": "extend", "prompt": "Continue the surface",
                        "seed": 9, "input": "source-input.png", "protect": "protect.png", "pad": [0, 0, 33, 0],
                        "overlap": 16, "seam_cut": seam}
                with patch.object(visual, "visual", return_value=raw):
                    result = repaint.run_repaint(step, stage, lambda p: dest / p, lambda _graph: raw)
                with Image.open(result) as im, Image.open(stage / "mask.png") as mask:
                    self.assertEqual(im.getpixel((155, 50)), source.getpixel((155, 50)))
                    self.assertEqual(mask.getpixel((155, 50)), 0)
                self.assertEqual(json.loads((stage / "paste.json").read_text())["outside_changed"], 0)

    def test_edit_warnings_are_in_the_delivered_reports(self):
        from unittest.mock import patch

        source = Image.new("RGBA", (129, 111), (35, 70, 100, 255))
        source.paste((205, 140, 87, 255), (0, 55, 129, 111))
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            source.save(dest / "source-input.png")
            raw = dest / "raw.png"
            Image.new("RGB", (160, 112), (55, 90, 120)).save(raw)
            step = {"kind": "repaint", "engine": "klein", "prompt": "Continue the flat background",
                    "seed": 9, "input": "source-input.png", "pad": [0, 0, 17, 0], "overlap": 0}
            with patch.object(visual, "visual", return_value=raw):
                repaint.run_repaint(step, dest, dest.joinpath, lambda _graph: raw)
            report = json.loads((dest / "paste.json").read_text())
            warning = "Extending flat or pixel art can soften colours or break the pixel grid."
            self.assertIn(warning, report["warnings"])
            self.assertIn(warning, repaint.warnings(dest))

        _, _, report = whole_edit.join_edit(source, source, op="remove")
        self.assertIn("A shadow or reflection can remain after removing the thing that cast it.", report["warnings"])


class JoinedExtendTests(unittest.TestCase):
    def test_a_named_prefill_is_kept_on_a_regular_edge(self):
        img = Image.new("RGB", (320, 256), (180, 210, 240))
        draw = ImageDraw.Draw(img)
        for x in range(0, 320, 32):
            draw.rectangle([x, 0, x + 10, 255], fill=(60, 60, 60))
        pad = [96, 0, 0, 0]
        self.assertTrue(pattern_guide.has_regular_edge_pattern(img, pad))
        for named, expected in ((None, True), ("reflect", False)):
            with self.subTest(prefill=named), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                img.save(root / "input.png")
                raw = root / "raw.png"
                Image.new("RGB", (416, 256), (120, 120, 120)).save(raw)
                step = {"id": "wide", "kind": "repaint", "engine": "sdxl", "input": "input.png", "prompt": "A fence",
                        "pad": pad, "seed": 17, **({"prefill": named} if named else {})}
                repaint.run_repaint(step, root, root.joinpath, lambda _graph: raw)
                self.assertEqual("pattern_prefill" in json.loads((root / "paste.json").read_text()), expected)

    def test_the_planned_words_of_an_extension_are_the_ones_it_sends(self):
        for step in ({"kind": "repaint", "pad": [8, 0, 0, 0]}, {"kind": "outpaint"}):
            step = {**step, "method": "fill", "prompt": "A quiet room"}
            self.assertEqual(repaint.worded(step), repaint.worded(step, "blur"))
            self.assertNotIn("magenta", repaint.worded(step))
            self.assertIn("magenta", repaint.worded(step, "magenta"))
            self.assertEqual(repaint.worded({**step, "added_words": False}, "blur"), "A quiet room")


class ExtendBlendTests(unittest.TestCase):
    def test_default_overlap_is_10_to_25_percent_and_keeps_core(self):
        ov1 = extend_blend.default_overlap((1024, 1024), (256, 0, 0, 0))
        self.assertGreaterEqual(ov1, 102)
        self.assertLessEqual(ov1, 256)
        ov2 = extend_blend.default_overlap((512, 512), (128, 0, 128, 0))
        self.assertLessEqual(2 * ov2, int(0.45 * 512))
        self.assertEqual(extend_blend.default_overlap((512, 512), (0, 0, 0, 0)), 0)

    def test_match_overlap_tone_undoes_denoiser_drift_and_ignores_outliers(self):
        full = _scene_rgb(384, 256)
        source = Image.fromarray(full[:, 128:], "RGB").convert("RGBA")
        # Shift fresh by (+12, -8, +6) and plant a localized bright outlier inside the overlap
        fresh_arr = np.clip(full.astype(np.int16) + np.array([12, -8, 6]), 0, 255).astype(np.uint8)
        fresh_arr[100:130, 140:170] = (250, 20, 20)
        fresh = Image.fromarray(fresh_arr, "RGB").convert("RGBA")

        fixed, info = extend_blend.match_overlap_tone(source, fresh, (128, 0, 0, 0), overlap=64)
        self.assertTrue(info["applied"])
        got = np.asarray(fixed.convert("RGB"), dtype=np.float32)
        # Just left of the old edge (pad side) the +12/-8/+6 drift should be largely undone
        err = np.abs(got[:, 100:126] - full[:, 100:126].astype(np.float32)).mean(axis=(0, 1))
        self.assertLess(err.max(), 3.0, msg=(err, info))

    def test_seam_cut_avoids_mismatch_and_preserves_protected_core_byte_exact(self):
        full = _scene_rgb(384, 256)
        src_rgba = np.dstack([full[:, 128:], np.full((256, 256, 1), 240, dtype=np.uint8)])
        source = Image.fromarray(src_rgba, "RGBA")
        # Fresh matches full except a big mismatch block in the left half of the overlap [128..164)
        fresh_arr = full.copy()
        fresh_arr[40:220, 128:160] = (240, 40, 40)
        fresh = Image.fromarray(fresh_arr, "RGB").convert("RGBA")

        out, mask, info = extend_blend.seam_cut_blend(source, fresh, (128, 0, 0, 0), overlap=64, high_feather=6)
        out_arr = np.asarray(out)
        # Protected core x >= 128 + 64 = 192 must be 100% byte-identical including alpha=240
        self.assertTrue((out_arr[:, 192:] == src_rgba[:, 64:]).all())
        self.assertTrue((np.asarray(mask)[:, 192:] == 0).all())
        # Seam cut should route through the matching right half of the overlap [160..192), keeping red block out of core
        self.assertEqual(info["mode"], "seam_cut")
        self.assertIn("left", info["sides"])

    def test_seam_cut_overlap_zero_keeps_every_source_pixel_exact(self):
        full = _scene_rgb(320, 200)
        src_rgba = np.dstack([full[:, 64:], np.full((200, 256, 1), 220, dtype=np.uint8)])
        source = Image.fromarray(src_rgba, "RGBA")
        fresh = Image.fromarray(np.full((200, 320, 3), 50, dtype=np.uint8), "RGB").convert("RGBA")
        out, mask, info = extend_blend.seam_cut_blend(source, fresh, (64, 0, 0, 0), overlap=0)
        out_arr = np.asarray(out)
        self.assertTrue((out_arr[:, 64:] == src_rgba).all())
        self.assertEqual(info["mode"], "exact_core")

    def test_measure_extend_seam_passes_clean_and_catches_tone_and_structure_seams(self):
        full = _scene_rgb(512, 384)
        src = Image.fromarray(full[:, 128:], "RGB")
        # 1. Clean ground-truth continuation
        clean = extend_blend.measure_extend_seam(Image.fromarray(full, "RGB"), src, (128, 0, 0, 0))
        self.assertIsNone(clean["warning"], msg=clean)
        self.assertLessEqual(clean["tone_seam_ratio"], extend_blend.LINE_TONE_LIMIT)
        self.assertLessEqual(clean["structure_seam_ratio"], extend_blend.LINE_STRUCT_LIMIT)

        # 2. Soft tone cliff across x=128 (like anime sky/water brightness jump spread over 6 px)
        bad_tone = full.astype(np.float32).copy()
        ramp = np.clip((131 - np.arange(512, dtype=np.float32)) / 6.0, 0.0, 1.0)[None, :, None]
        bad_tone = np.clip(np.rint(bad_tone + ramp * np.array([14.0, 12.0, -8.0])), 0, 255).astype(np.uint8)
        m_tone = extend_blend.measure_extend_seam(Image.fromarray(bad_tone, "RGB"), src, (128, 0, 0, 0))
        self.assertIsNotNone(m_tone["warning"], msg=m_tone)
        self.assertEqual(m_tone["worst_side"], "left")
        self.assertGreater(m_tone["tone_seam_ratio"], extend_blend.LINE_TONE_LIMIT)

        # 3. Sharp structural cut: planks shifted vertically by 6 px across x=128
        bad_struct = full.copy()
        bad_struct[:, :128] = np.roll(full[:, :128], 6, axis=0)
        m_struct = extend_blend.measure_extend_seam(Image.fromarray(bad_struct, "RGB"), src, (128, 0, 0, 0))
        self.assertIsNotNone(m_struct["warning"], msg=m_struct)
        self.assertGreater(m_struct["structure_seam_ratio"], extend_blend.LINE_STRUCT_LIMIT)


class WholeEditTests(unittest.TestCase):
    def test_extracts_object_with_shadow_and_reflection_and_keeps_rest_byte_exact(self):
        src_rgb = _scene_rgb(384, 384)
        src_rgba = np.dstack([src_rgb, np.full((384, 384, 1), 235, dtype=np.uint8)])
        # Whole-picture edit has global colour drift (+4, -3, +2), a bright brass object,
        # an attached cast shadow (-16 luminance), and a faint detached water reflection below.
        edt_rgb = np.clip(src_rgb.astype(np.int16) + np.array([4, -3, 2]), 0, 255).astype(np.uint8)
        # Main object: [150..210, 140..210]
        edt_rgb[140:210, 150:210] = (210, 170, 55)
        # Cast shadow attached to bottom-right of object: subtle darkening (-18 RGB)
        edt_rgb[195:225, 205:255] = np.clip(edt_rgb[195:225, 205:255].astype(np.int16) - 22, 0, 255).astype(np.uint8)
        # Detached faint reflection directly below object: [232..262, 156..204]
        edt_rgb[232:262, 156:204] = np.clip(edt_rgb[232:262, 156:204].astype(np.int16) + np.array([22, 16, -12]), 0, 255).astype(np.uint8)

        draft_m = np.zeros((384, 384), dtype=bool)
        draft_m[140:210, 150:210] = True
        refl_m = np.zeros((384, 384), dtype=bool)
        refl_m[232:262, 156:204] = True

        out, mask, rep = whole_edit.join_edit(
            Image.fromarray(src_rgba, "RGBA"),
            Image.fromarray(edt_rgb, "RGB").convert("RGBA"),
            draft_mask=draft_m,
            goes_too=refl_m,
            op="add",
        )
        out_arr = np.asarray(out)
        mask_arr = np.asarray(mask)

        # Outside cut pixels and alpha stay 100% byte-identical
        self.assertEqual(rep["outside_cut_changed"], 0)
        self.assertTrue((out_arr[..., 3] == 235).all())
        outside = mask_arr == 0
        self.assertGreater(outside.mean(), 0.70)
        self.assertTrue((out_arr[outside] == src_rgba[outside]).all())

        # Object center, attached cast shadow, AND detached reflection below must all come along!
        self.assertGreater(int(mask_arr[175, 180]), 240)
        self.assertGreater(int(mask_arr[210, 230]), 180)
        self.assertGreater(int(mask_arr[248, 180]), 180)

    def test_warns_where_model_changed_more_than_asked(self):
        src_rgb = _scene_rgb(384, 384)
        edt_rgb = src_rgb.copy()
        # Main object in center
        edt_rgb[160:220, 160:220] = (220, 60, 50)
        # Unwanted extra change in top-left corner -> shared join reverts distant unrelated change!
        edt_rgb[12:52, 12:52] = (30, 210, 80)

        out, _, rep = whole_edit.join_edit(
            Image.fromarray(src_rgb, "RGB").convert("RGBA"),
            Image.fromarray(edt_rgb, "RGB").convert("RGBA"),
            op="add",
        )
        out_arr = np.asarray(out)[..., :3]
        self.assertTrue((out_arr[12:52, 12:52] == src_rgb[12:52, 12:52]).all())
        self.assertEqual(rep["join"], "draft_join")

    def test_protect_mask_blocks_changes_in_protected_zone(self):
        src_rgb = _scene_rgb(256, 256)
        edt_rgb = src_rgb.copy()
        edt_rgb[80:160, 80:160] = (230, 50, 50)
        prot = Image.new("L", (256, 256), 0)
        prot.paste(255, (80, 80, 120, 160))

        draft_m = np.zeros((256, 256), dtype=bool)
        draft_m[80:160, 80:160] = True
        out, mask, rep = whole_edit.join_edit(
            Image.fromarray(src_rgb, "RGB").convert("RGBA"),
            Image.fromarray(edt_rgb, "RGB").convert("RGBA"),
            protect=prot,
            draft_mask=draft_m,
            op="add",
        )
        out_arr = np.asarray(out)
        self.assertTrue((out_arr[80:160, 80:120, :3] == src_rgb[80:160, 80:120]).all())
        self.assertGreater(int(np.asarray(mask)[120, 140]), 200)

    def test_contract_and_visual_keep_unchanged_wiring(self):
        step = {"id": "e1", "kind": "edit", "input": "in.png", "prompt": "A red mug belongs here",
                "keep_unchanged": True, "operation": "add", "batch_size": 3, "seed": 17}
        self.assertIsNone(edit_recipe.unmasked_warning(step))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "in.png"
            src_rgb = _scene_rgb(257, 255)
            src_rgba = np.dstack((src_rgb, np.full(src_rgb.shape[:2], 182, dtype=np.uint8)))
            Image.fromarray(src_rgba, "RGBA").save(src)
            contract.step(step, {}, root.joinpath, {})
            with self.assertRaises(ValueError):
                contract.step({**step, "keep_unchanged": "yes"}, {}, root.joinpath, {})
            # Run visual() with mocked render producing whole edit with drift + mug
            dest = root / "out"
            dest.mkdir()

            def fake_render(graph):
                for i, folder in enumerate(contract.batch_dirs(dest, 3)):
                    folder.mkdir(parents=True, exist_ok=True)
                    edt = np.clip(src_rgb.astype(np.int16) + 3, 0, 255).astype(np.uint8)
                    edt[100:150, 74 + i * 35:124 + i * 35] = (210, 40, 40)
                    Image.fromarray(edt, "RGB").save(folder / "pass-01.png")
                return dest / "pass-01.png"

            def fake_draft_outlines(draft_entries, source_size, **kw):
                out_list = []
                for i, _ in enumerate(draft_entries):
                    dm = np.zeros((source_size[1], source_size[0]), dtype=bool)
                    dm[100:150, 74 + i * 35:124 + i * 35] = True
                    out_list.append((dm, {"found": True, "source": "sam3_element", "label": "red mug"}, None))
                return out_list

            orig_resolve = whole_edit.resolve_draft_outlines
            whole_edit.resolve_draft_outlines = fake_draft_outlines
            try:
                out = visual.visual({**step, "engine": "klein", "new_element": "red mug"}, dest, root.joinpath, fake_render)
            finally:
                whole_edit.resolve_draft_outlines = orig_resolve
            self.assertTrue(out.is_file())
            masks = []
            published = contract.outputs(step, {})
            for folder in contract.batch_dirs(dest, 3):
                for name in ("raw_edit.png", "mask.png", "changes.json"):
                    path = folder / name
                    self.assertTrue(path.is_file())
                    self.assertIn(path.relative_to(dest).as_posix(), published)
                with Image.open(folder / "pass-01.png") as result, Image.open(folder / "mask.png") as mask:
                    got, area = np.array(result), np.array(mask)
                    np.testing.assert_array_equal(got[..., 3], src_rgba[..., 3])
                    np.testing.assert_array_equal(got[area == 0], src_rgba[area == 0])
                    masks.append(mask.getbbox())
                rep = json.loads((folder / "changes.json").read_text())
                self.assertEqual(rep["target"]["op"], "add")
                self.assertEqual(rep["outside_cut_changed"], 0)
                self.assertLess(rep["outside_effects_share"], 0.02)
                self.assertGreater(rep["changed_share"], 0.02)
                self.assertLess(rep["changed_share"], 0.25)
            self.assertEqual(len(set(masks)), 3)


class Round2StylePatternAndTargetTests(unittest.TestCase):
    def test_flat_pixel_detects_resamples_and_checks_without_palette_snapping(self):
        # Build crisp 4x4 pixel-art scene (256x256, 4 solid colours)
        small = np.zeros((64, 64, 3), dtype=np.uint8)
        small[:32, :] = (70, 180, 245)       # sky
        small[10:22, 12:36] = (250, 250, 250)  # cloud
        small[32:, :] = (20, 110, 200)       # sea
        small[40:, 21:43] = (205, 165, 100)  # pier (odd coords -> true 4x4 grid!)
        small[41::3, 21:43] = (120, 90, 50)  # 1-cell plank lines
        small[11:21:2, 13:35:2] = (230, 240, 250)  # 1-cell cloud dither
        src = np.repeat(np.repeat(small, 4, axis=0), 4, axis=1)

        st = flat_pixel.analyze_style(src)
        self.assertEqual(st["kind"], "pixel_art")
        self.assertEqual(st["grid_size"], 4)
        self.assertTrue(st["exact_grid"])

        # Simulate blurred, greenish-cast right extension -> check MUST flag it!
        import cv2
        ext = np.hstack([src, src[:, :128]])
        soft_right = cv2.GaussianBlur(ext[:, 256:], (9, 9), 2.5)
        soft_right = np.clip(soft_right.astype(np.int16) + np.array([-18, 12, -20]), 0, 255).astype(np.uint8)
        bad = np.hstack([src, soft_right])
        old_m = np.zeros((256, 384), dtype=bool); old_m[:, :256] = True
        chk_bad = flat_pixel.check_flat_pixel_match(src, bad, old_m, ~old_m, st, mode="extend")
        self.assertTrue(chk_bad["warnings"], msg=chk_bad)

        # Clean cell area-average resample preserves exact grid without destructive palette snapping
        gridded, ginfo = flat_pixel.downsample_pixel_grid(ext, ~old_m, st, origin_offset=(0, 0))
        self.assertTrue(ginfo["applied"])
        self.assertTrue((gridded[:, :256] == src).all())

        # Whole-region flat tone matching shifts a slightly drifted flat sky as ONE solid colour (zero blotches!)
        flat_src = np.zeros((256, 256, 3), dtype=np.uint8)
        flat_src[:128, :] = (65, 165, 155)
        flat_src[128:, :] = (120, 165, 85)
        st_f = flat_pixel.analyze_style(flat_src)
        self.assertEqual(st_f["kind"], "flat_art")
        drifted = np.hstack([flat_src, np.clip(flat_src[:, :128].astype(np.int16) + np.array([-6, 4, -5]), 0, 255).astype(np.uint8)])
        matched, minfo = flat_pixel.match_flat_region_tone(flat_src, drifted, (0, 0, 128, 0), 32, st_f)
        self.assertTrue(minfo["applied"], msg=minfo)
        # Entire right sky must be one exact uniform colour matching source sky (65, 165, 155)!
        self.assertTrue((matched[:120, 260:] == np.array([65, 165, 155], np.uint8)).all())

    def test_blur_prefill_crossing_lines_and_strict_add_reverts_bystander(self):
        # 1. Continued-blur prefill has zero magenta guide and keeps source byte-exact
        src_rgb = _scene_rgb(256, 256)
        bp = extend_blend.blur_prefill(Image.fromarray(src_rgb, "RGB").convert("RGBA"), (64, 0, 64, 0))
        bp_arr = np.asarray(bp)[..., :3]
        self.assertTrue((bp_arr[:, 64:320] == src_rgb).all())
        self.assertFalse(((bp_arr[..., 0] > 240) & (bp_arr[..., 1] < 20) & (bp_arr[..., 2] > 240)).any())

        # 2. Crossing lines check catches vertical step in horizontal railing/plank lines
        h, w = 256, 384
        good = np.full((h, w, 3), (180, 195, 210), dtype=np.uint8)
        for y in (60, 90, 120, 150, 180):
            good[y : y + 4, :] = (40, 45, 50)
        chk_ok = extend_blend.check_crossing_lines(good, good[:, 128:], (128, 0, 0, 0), overlap=0)
        self.assertEqual(chk_ok["warnings"], [], msg=chk_ok)
        stepped = good.copy()
        stepped[:, :128] = np.roll(good[:, :128], 10, axis=0)
        chk_bad = extend_blend.check_crossing_lines(stepped, good[:, 128:], (128, 0, 0, 0), overlap=0)
        self.assertTrue(chk_bad["warnings"], msg=chk_bad)

        # 3. Strict `add` scoping reverts an unrelated distant altered bystander byte-for-byte
        edt = src_rgb.copy()
        edt[150:220, 30:100] = (45, 65, 120)     # added navy suitcase on bottom-left
        edt[60:140, 210:248] = (230, 80, 190)    # unwanted redrawn bystander on far right
        out, _, rep = whole_edit.join_edit(
            Image.fromarray(src_rgb, "RGB").convert("RGBA"),
            Image.fromarray(edt, "RGB").convert("RGBA"),
            op="add",
            spatial_hints=["left", "bottom"],
        )
        out_arr = np.asarray(out)[..., :3]
        self.assertTrue((out_arr[60:140, 210:248] == src_rgb[60:140, 210:248]).all())
        self.assertEqual(rep["join"], "draft_join")

    def test_pattern_prefill_and_perspective_checkerboard_hole_continuation(self):
        # 1. Railing band with period 24 px
        w, h = 256, 256
        img = np.full((h, w, 3), (120, 170, 220), dtype=np.uint8)
        for x in range(0, w, 24):
            img[120:190, x : min(w, x + 8)] = (175, 145, 110)
            img[120:190, min(w, x + 8) : min(w, x + 24)] = (40, 90, 150)
        self.assertTrue(pattern_guide.has_regular_edge_pattern(img, (96, 0, 0, 0)))
        pref, pinfo = pattern_guide.build_pattern_prefill(img, (96, 0, 0, 0))
        self.assertEqual(pref.size, (352, 256))
        self.assertEqual(pinfo["mode"], "pattern")

        # 2. Perspective checkerboard with a removed object in center
        cw, ch = 384, 256
        yy, xx = np.mgrid[0:ch, 0:cw].astype(np.float32)
        # Vanishing point at (cw/2, 40)
        depth = np.maximum(16.0, yy - 40.0)
        u = np.floor((xx - cw / 2.0) / (depth * 0.25)).astype(np.int32)
        v = np.floor(1400.0 / depth).astype(np.int32)
        chk = ((u + v) & 1) == 0
        board = np.where(chk[..., None], np.array([235, 230, 200], np.uint8), np.array([150, 155, 160], np.uint8))
        board[:80, :] = (30, 120, 40)  # hedge above floor
        src = board.copy()
        # Plant a stone object in the center of the floor
        hole = np.zeros((ch, cw), dtype=bool)
        hole[120:200, 155:230] = True
        src[hole] = (90, 85, 80)

        filled, finfo = pattern_guide.continue_pattern_in_hole(src, hole)
        self.assertIsNotNone(filled, msg=finfo)
        self.assertTrue(finfo["applied"], msg=finfo)
        fmask = finfo["filled_mask"]
        # Synthesized pixels should match true checkerboard closely!
        err = np.abs(filled[fmask].astype(np.float32) - board[fmask].astype(np.float32)).mean()
        self.assertLess(err, 12.0, msg=(err, finfo))

    def test_target_marked_remove_reverts_unrelated_cliff_and_checks_leftovers(self):
        src_rgb = _scene_rgb(384, 384)
        # Foreground rock at bottom-right [240..330, 240..330]
        src_rgb[240:330, 240:330] = (145, 115, 90)
        # Far cliff at top-right [250..380, 40..130]
        src_rgb[40:130, 250:380] = (120, 95, 75)

        # Case 1: Model removes BOTH the foreground rock AND the far cliff!
        edt = src_rgb.copy()
        edt[240:330, 240:330] = (110, 145, 70)   # grass replacing rock
        edt[40:130, 250:380] = (100, 165, 220)   # sky/sea wrongly erasing far cliff
        tmask = np.zeros((384, 384), dtype=bool)
        tmask[240:330, 240:330] = True

        out, _, rep = whole_edit.join_edit(
            Image.fromarray(src_rgb, "RGB").convert("RGBA"),
            Image.fromarray(edt, "RGB").convert("RGBA"),
            target_mask=tmask,
            target_label="foreground rock",
            op="remove",
        )
        out_arr = np.asarray(out)[..., :3]
        # Far cliff MUST be reverted 100% byte-for-byte back to source!
        self.assertTrue((out_arr[40:130, 250:380] == src_rgb[40:130, 250:380]).all())
        self.assertTrue(rep["old_thing_check"]["gone"])

        # Case 2: Replacement leaves half the old object behind -> old_thing_check warns!
        edt_half = src_rgb.copy()
        edt_half[285:330, 240:330] = (200, 120, 45)  # only bottom half replaced; top half unchanged!
        _, _, rep2 = whole_edit.join_edit(
            Image.fromarray(src_rgb, "RGB").convert("RGBA"),
            Image.fromarray(edt_half, "RGB").convert("RGBA"),
            target_mask=tmask,
            target_label="potted plant",
            op="replace",
        )
        self.assertFalse(rep2["old_thing_check"]["gone"])
        self.assertTrue(any("left behind" in w for w in rep2["warnings"]), msg=rep2["warnings"])

    def test_explicit_operation_and_target_work_in_any_language_without_prompt_guessing(self):
        import choice

        for prompt in (
            "Remove the left stone from the foreground",
            "Entferne den linken Stein im Vordergrund",
            "手前の左の石を消して",
        ):
            # Missing operation stops plan with choose_operation regardless of language.
            doc = {"steps": [{"id": "e1", "kind": "edit", "engine": "klein", "input": "in.png",
                              "prompt": prompt, "keep_unchanged": True, "seed": 7}]}
            ans, _, _ = choice.settle(doc, lambda: None)
            self.assertEqual(ans["code"], "choose_operation")
            self.assertEqual(ans["field"], "operation")
            self.assertEqual(set(ans["choices"]), set(whole_edit.OPERATIONS))
            # operation="remove" without box or element asks for box/element.
            doc["steps"][0]["operation"] = "remove"
            ans2, _, _ = choice.settle(doc, lambda: None)
            self.assertEqual(ans2["code"], "choose_operation")
            self.assertEqual(ans2["field"], "element")
            # remove_target without element asks in one sentence to name the thing in element; with element it passes.
            marked = {**doc["steps"][0], "remove_target": "thing.png"}
            ask_marked = whole_edit.needs_operation(marked)
            self.assertEqual(ask_marked["field"], "element")
            self.assertEqual(ask_marked["set"], {"element": "?"})
            self.assertIsNone(whole_edit.needs_operation({**marked, "element": "left stone"}))
            self.assertEqual(whole_edit.needs_operation({**marked, "operation": "replace"})["field"], "element")
            # With explicit operation + box, target resolution is identical in every language.
            tmask, tmeta = whole_edit.resolve_target_mask(
                None, (128, 128), prompt, None, box=[10, 20, 60, 80], operation="remove", spatial_hints=["left", "bottom"]
            )
            self.assertEqual((tmeta["op"], tmeta["box"], int(tmask.sum())), ("remove", [10, 20, 60, 80], 3000))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            Image.fromarray(_scene_rgb(128, 128), "RGB").save(root / "in.png")
            removal = {"id": "e1", "kind": "edit", "input": "in.png", "prompt": "Remove the rock", "operation": "remove",
                       "keep_unchanged": True, "element": "rock", "seed": 7}
            with self.assertRaisesRegex(ValueError, "what should appear behind"):
                contract.step(removal, {}, root.joinpath, {})
            contract.step({**removal, "behind": "gravel path"}, {}, root.joinpath, {})
            with self.assertRaisesRegex(ValueError, "behind only for removing a thing"):
                contract.step({**removal, "operation": "add", "behind": "gravel path"}, {}, root.joinpath, {})
            # Taking a thing out keeps the rest by itself, in a brief as in a list of steps. Nothing else gets the field.
            bare = {"id": "e1", "kind": "edit", "input": "in.png", "operation": "remove", "behind": "gravel path", "element": "rock", "seed": 7}
            brief = {"goal": "edit", **{k: v for k, v in bare.items() if k not in ("id", "kind")}}
            for doc in ({"steps": [bare]}, brief):
                settled = steer.expand(doc)["steps"][-1]
                self.assertIs(settled["keep_unchanged"], True)
                contract.step(settled, {}, root.joinpath, {})
            self.assertNotIn("keep_unchanged", bare)
            for other in ({**bare, "operation": "add"}, {**bare, "mask": "in.png"}):
                self.assertNotIn("keep_unchanged", steer.expand({"steps": [other]})["steps"][0])
            with self.assertRaisesRegex(ValueError, "Leave keep_unchanged out"):
                contract.step(steer.expand({"steps": [{**bare, "keep_unchanged": False}]})["steps"][0], {}, root.joinpath, {})
            contract.step(
                {"id": "e1", "kind": "edit", "input": "in.png", "prompt": "Entferne den Stein",
                 "keep_unchanged": True, "operation": "remove", "behind": "Kiesweg", "element": "rock", "spatial_hints": ["left"], "seed": 7},
                {}, root.joinpath, {},
            )
            contract.step(
                {"id": "e2", "kind": "edit", "input": "in.png", "prompt": "石を消して",
                 "keep_unchanged": True, "operation": "remove", "behind": "砂利道", "box": [10, 10, 60, 60], "seed": 7},
                {}, root.joinpath, {},
            )
            with self.assertRaises(ValueError):
                contract.step(
                    {"id": "e3", "kind": "edit", "input": "in.png", "prompt": "Remove the rock", "element": "rock", "seed": 7},
                    {}, root.joinpath, {},
                )
            with self.assertRaises(ValueError):
                contract.step(
                    {"id": "e4", "kind": "edit", "input": "in.png", "prompt": "x",
                     "keep_unchanged": True, "operation": "edit", "spatial_hints": ["diagonal"], "seed": 7},
                    {}, root.joinpath, {},
                )
            contract.step(
                {"id": "o1", "kind": "outpaint", "input": "in.png", "prompt": "Continue", "pad": [64, 0, 0, 0], "prefill": "pattern", "seed": 7},
                {}, root.joinpath, {},
            )


if __name__ == "__main__":
    unittest.main()
