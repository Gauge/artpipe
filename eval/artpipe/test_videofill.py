import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from capabilities.videofill import fixed_background, match, run
from capabilities.videofill.plan import validate
from video_fixtures import ClipFixture


def scene(frames=9, size=(160, 96), pan=0, seed=3):
    """A soft landscape with texture. `pan` moves the camera to the right by that many pixels a frame."""
    import cv2

    w, h = size
    wide = w + abs(pan) * frames
    rng = np.random.default_rng(seed)
    coarse = cv2.resize(rng.uniform(60, 190, (6, 1 + wide // 24, 3)).astype(np.float32), (wide, h), interpolation=cv2.INTER_CUBIC)
    fine = cv2.GaussianBlur(rng.normal(0, 30, (h, wide, 3)).astype(np.float32), (0, 0), 1.5)
    whole = np.clip(coarse + fine, 0, 255).astype(np.uint8)
    return np.stack([whole[:, i * pan:i * pan + w] for i in range(frames)])


def strips(film, width=32):
    edit = np.zeros(film.shape[:3], np.uint8)
    edit[:, :, :width] = edit[:, :, -width:] = 255
    return edit


class Match(unittest.TestCase):
    def test_outline_is_rejected_if_it_drops_a_visible_strip_or_adds_a_flash(self):
        film = np.full((5, 80, 112, 3), 145, np.uint8)
        wide = np.zeros(film.shape[:3], np.uint8)
        wide[:, 20:60, 16:94] = 255
        narrow = wide.copy()
        narrow[:, :, 64:] = 0
        old_left = np.zeros_like(wide)
        old_left[:, 32:48, 24:44] = 255

        def recovery(guide, mask, left):
            return fixed_background.Recovery((guide, left, (mask > 0) & (left == 0)), mask, [0] * 5, 0)

        strips = {"dark": (115, 115, 115), "bright": (185, 185, 185), "equal_luma": (240, 110, 74)}
        self.assertEqual(fixed_background.cv2.cvtColor(np.array([[strips["equal_luma"]]], np.uint8),
                                                       fixed_background.cv2.COLOR_RGB2GRAY).item(), 145)
        for issue in (*strips, "flash"):
            with self.subTest(issue=issue):
                source, wide_fill, narrow_fill = film.copy(), film.copy(), film.copy()
                if issue in strips:
                    source[:, 36:39, 61:88] = strips[issue]
                    narrow_fill[:, 36:39, 64:88] = strips[issue]
                else:
                    narrow_fill[2, 31:49, 24:44] -= 65
                rectangle = recovery(wide_fill, wide, old_left)
                contour = recovery(narrow_fill, narrow, np.zeros_like(wide))
                with patch.object(fixed_background, "recover", return_value=(contour, None)):
                    self.assertIsNone(fixed_background.outline_recovery(source, narrow, rectangle, grow_shadow=False))

    def test_outline_keeps_the_smaller_edit_when_the_only_difference_is_grain(self):
        rng = np.random.default_rng(7)
        source = rng.integers(133, 158, (9, 80, 112, 3), dtype=np.uint8)
        wide = np.zeros(source.shape[:3], np.uint8)
        wide[:, 20:60, 16:94] = 255
        narrow = wide.copy()
        narrow[:, :, 64:] = 0
        left = np.zeros_like(wide)
        left[:, 32:48, 24:44] = 255
        wide_fill = np.where((wide > 0)[..., None], np.roll(source, 1, axis=0), source)
        rectangle = fixed_background.Recovery((wide_fill, left, (wide > 0) & (left == 0)), wide, [0] * 9, 0)
        contour = fixed_background.Recovery((source, np.zeros_like(wide), narrow > 0), narrow, [0] * 9, 0)
        with patch.object(fixed_background, "recover", return_value=(contour, None)):
            self.assertIs(fixed_background.outline_recovery(source, narrow, rectangle, grow_shadow=False), contour)

    def test_shadow_check_locates_a_persistent_dim_patch_in_the_tracked_shadow(self):
        clean = np.full((8, 96, 256, 3), 142, np.uint8)
        clean[:, :, 201:206] = 68  # a fixed floor joint
        source, joined = clean.copy(), clean.copy()
        shade = np.zeros(clean.shape[:3], bool)
        edit = np.zeros_like(shade, dtype=np.uint8)
        for i in range(len(clean)):
            x = 12 + 28 * i
            shade[i, 47:64, x + 12:x + 28] = True
            edit[i, 25:70, x - 4:x + 34] = 255
            source[i, 30:48, x:x + 16] = (230, 200, 40)
        source[shade] = 60
        joined[shade] = 104
        finding = match.retained_shadow(source, joined, edit, shade)
        self.assertIn(0, finding["visible_frames"])
        self.assertGreater(finding["frames"][0]["pixels"], 100)
        x, y, w, h = finding["frames"][0]["at"]
        self.assertTrue(24 <= x < x + w <= 40 and 47 <= y < y + h <= 64)
        self.assertFalse(match.retained_shadow(source, clean, edit, shade)["visible_frames"])
        self.assertFalse(match.retained_shadow(clean, joined, edit, shade)["visible_frames"])
        self.assertFalse(match.retained_shadow(source, joined, edit, np.zeros_like(shade))["visible_frames"])

    def test_shadow_check_allows_perfect_textured_removal_under_slow_light(self):
        import cv2

        height, width = 104, 420
        rng = np.random.default_rng(21)
        grain = cv2.GaussianBlur(rng.normal(0, 11, (height, width)).astype(np.float32), (0, 0), 1.2)
        y, x = np.indices((height, width), dtype=np.float32)
        floor = 92 + 12 * np.sin(y / 12) - 6 * np.cos(x / 56) + grain
        for dimming in (False, True):
            source, clean, edit, shadows = [], [], [], []
            for i in range(31):
                progress = i / 30
                cx = 48 + 10 * i
                lighting = floor * (1.12 - .50 * progress) + 9 * (1 - progress) if dimming else floor
                dark = np.exp(-.5 * (((x - cx - 12) / 19) ** 2 + ((y - 69) / 9) ** 2))
                body = (np.abs(x - cx) <= 8) & (np.abs(y - 55) <= 11)
                painted = (np.abs(x - cx - 7) <= 44) & (np.abs(y - 59) <= 32)
                truth = np.clip(np.round(lighting), 0, 255).astype(np.uint8)[..., None].repeat(3, axis=2)
                frame = np.where(painted[..., None], np.round(truth * (1 - .65 * dark[..., None])), truth).astype(np.uint8)
                frame[body] = (214, 170, 62)
                source.append(frame)
                clean.append(truth)
                edit.append(painted.astype(np.uint8) * 255)
                shadows.append((dark >= .28) & ~body & painted)
            with self.subTest(dimming=dimming):
                check = match.retained_shadow(source, clean, np.stack(edit), shadows)
                self.assertEqual(check["visible_frames"], [])
                recovered, reason = fixed_background.recover(np.stack(source), np.stack(edit))
                if dimming:
                    self.assertIsNone(recovered)
                    self.assertEqual(reason, "large changes in exposure")
                else:
                    plate, remaining, _ = recovered.donor
                    self.assertFalse(remaining.any())
                    np.testing.assert_array_equal(plate, clean)

    def test_fixed_background_refuses_a_pan_and_locally_moving_texture(self):
        camera = scene(frames=11, size=(384, 192), pan=3)
        fixed = scene(frames=11, size=(384, 192))
        masks = np.zeros(camera.shape[:3], np.uint8)
        masks[:, 60:110, 190:250] = 255
        rng = np.random.default_rng(27)
        pattern = rng.integers(45, 210, (47, 80, 3), dtype=np.uint8)
        for i, frame in enumerate(fixed):
            frame[19:66, 20:100] = np.roll(pattern, 4 * i, axis=1)
        for background in (camera, fixed):
            with self.subTest(background="pan" if background is camera else "moving patch"):
                source = np.where(masks[..., None] > 0, 235, background).astype(np.uint8)
                recovered, reason = fixed_background.recover(source, masks)
                self.assertIsNone(recovered, reason)

    def test_fixed_background_corrects_mild_exposure_and_keeps_hidden_pixels_open(self):
        fixed = scene(frames=12, size=(384, 192))
        gains = [1, 1.04, .98, 1.02] * 3
        clean = np.rint(fixed * np.asarray(gains)[:, None, None, None]).astype(np.uint8)
        masks = np.zeros(clean.shape[:3], np.uint8)
        masks[:, 51:71, 185:202] = 255
        for i, mask in enumerate(masks):
            start = 24 + (i % 4) * 86
            mask[86:132, start:start + 47] = 255
        source = np.where(masks[..., None] > 0, 230, clean).astype(np.uint8)
        recovered, reason = fixed_background.recover(source, masks)
        self.assertIsNone(reason)
        plate, remaining, borrowed = recovered.donor
        np.testing.assert_array_equal(remaining[:, 51:71, 185:202], masks[:, 51:71, 185:202])
        self.assertFalse(remaining[:, 86:132].any())
        self.assertLess(np.abs(plate.astype(int) - clean)[borrowed].mean(), 1.5)
        np.testing.assert_array_equal(plate[masks == 0], source[masks == 0])

    def test_only_a_moving_attached_shadow_extends_the_edit(self):
        clean = scene(frames=17, size=(480, 192))
        clean[:, 114:120, :] //= 2  # dark fixed grout
        y, x = np.indices(clean.shape[1:3])
        edit = np.zeros(clean.shape[:3], np.uint8)
        film = clean.copy()
        for i, mask in enumerate(edit):
            center = 39 + i * 24
            body = (np.abs(x - center) < 13) & (np.abs(y - 80) < 15)
            shade = np.exp(-.5 * (((x - center - 9) / 15) ** 2 + ((y - 92) / 7) ** 2))
            film[i] = np.rint(clean[i] * (1 - .57 * shade[..., None])).astype(np.uint8)
            film[i, body] = (212, 132, 72)
            mask[65:94, center - 14:center + 14] = 255
        # A stationary mark farther along the moving object's path stays as filmed.
        film[0:14, 74:79, 222:228] //= 2
        result, reason = fixed_background.recover(film, edit, grow_shadow=True)
        self.assertIsNone(reason)
        for i in (0, 7, 16):
            center = 39 + i * 24
            self.assertGreater(result.growth[i], 40)
            self.assertGreater(result.masks[i, 97, center + 8], 0)
        np.testing.assert_array_equal(result.masks[:, 114:120], edit[:, 114:120])
        self.assertEqual(result.masks[6, 76, 222], 0)
        self.assertFalse(result.donor[1].any())
        grown = result.masks > edit
        np.testing.assert_array_equal(fixed_background.recover(film, edit, grow_shadow=False)[0].masks, edit)
        self.assertTrue((result.masks[grown] < 255).any())

    def test_soft_shadow_rim_fades_past_the_dark_part_on_a_warm_floor(self):
        y, x = np.indices((192, 384), dtype=np.float32)
        clean = np.full((17, 192, 384, 3), (252, 213, 171), np.uint8)
        film = clean.copy()
        edit = np.zeros(clean.shape[:3], np.uint8)
        for i, mask in enumerate(edit):
            cx = 30 + 19 * i
            shade = np.exp(-.5 * (((x - cx) / 23) ** 2 + ((y - 92) / 11) ** 2))
            film[i] = np.rint(clean[i] - shade[..., None] * [16, 64, 64]).astype(np.uint8)
            film[i, 68:96, cx - 12:cx + 13] = (184, 50, 30)
            mask[62:108, cx - 22:cx + 23] = 255
        recovered, reason = fixed_background.recover(film, edit, grow_shadow=True)
        self.assertIsNone(reason)
        cx = 30 + 19 * 8
        feather = recovered.masks[8, 115:122, cx]
        self.assertGreater(int(feather[0]), 110)
        self.assertTrue((feather[:-1] >= feather[1:]).all())
        self.assertEqual(int(feather[-1]), 0)
        self.assertFalse(recovered.donor[1][8, 115, cx])

    def test_a_one_frame_tracking_hole_does_not_flash(self):
        height, width = 128, 368
        frames = 17
        y, x = np.indices((height, width))
        edit = np.zeros((frames, height, width), np.uint8)
        clean = scene(frames=frames, size=(width, height))
        film = clean.copy()
        for i, mask in enumerate(edit):
            cx = 72 + i * 13
            shadow = ((x - cx) / 19) ** 2 + ((y - 78) / 10) ** 2 < 1
            film[i, shadow] //= 3
            mask[51:102, cx - 30:cx + 30] = 255
        frame = 8
        cx = 72 + frame * 13
        hole = (frame, slice(73, 85), slice(cx - 6, cx + 6))
        edit[hole] = 0
        recovered, reason = fixed_background.recover(film, edit, grow_shadow=True)
        self.assertIsNone(reason)
        self.assertTrue((recovered.masks[hole] >= 245).all())
        plate, remaining, _ = recovered.donor
        self.assertFalse(remaining.any())
        np.testing.assert_array_equal(plate[hole], clean[hole])

    def test_local_flash_separates_a_single_dark_patch_from_scene_light(self):
        clean = scene(frames=7, size=(256, 128)).astype(np.int16)
        for i in range(len(clean)):
            clean[i] += [0, 4, -18, 12, 0, 4, 0][i]
        clean = clean.astype(np.uint8)
        edit = np.zeros(clean.shape[:3], np.uint8)
        edit[:, 29:96, 75:167] = 255
        joined = clean.copy()
        joined[3, 52:67, 112:127] -= 55
        finding = match.local_flashes(clean, joined, edit)
        self.assertEqual(finding["max_flash"]["frame"], 3)
        self.assertGreater(finding["max_flash"]["levels"], 50)
        x, y, w, h = finding["max_flash"]["box"]
        self.assertTrue(112 <= x < x + w <= 127 and 52 <= y < y + h <= 67)
        self.assertLess(match.local_flashes(clean, clean, edit)["max_jump"]["levels"], 1)

    def test_only_enclosed_pinholes_can_be_interpolated(self):
        plate = np.full((48, 64, 3), 105, np.float32)
        seen = np.ones((48, 64), bool)
        seen[16:18, 18:20] = False
        seen[20:29, 26:35] = False
        seen[0:2, 5:7] = False
        plate[~seen] = 0
        wanted = np.ones_like(seen)
        floor, holes = fixed_background._small_holes(plate, seen, wanted)
        self.assertEqual(int(holes.sum()), 4)
        np.testing.assert_array_equal(np.rint(floor[holes]), 105)
        np.testing.assert_array_equal(floor[~holes], plate[~holes])

    def test_the_border_of_a_short_moving_edit_is_measured_in_every_frame(self):
        film = np.full((5, 96, 160, 3), 140, np.uint8)
        edit = np.zeros(film.shape[:3], np.uint8)
        for i, mask in enumerate(edit):
            mask[24:72, 15 + i * 18:50 + i * 18] = 255
        film[edit > 0] = 160
        self.assertFalse(match.border_step(film, edit)["visible"])
        check = match.tracked_border(film, edit)
        self.assertEqual(check["visible_frames"], list(range(5)))

    def test_line_check_reports_a_gap_without_warning_about_the_clean_line(self):
        film = np.full((1, 96, 160, 3), 150, np.uint8)
        film[:, 45:47] = 85
        edit = np.zeros(film.shape[:3], np.uint8)
        edit[:, 24:72, 60:100] = 255
        source = np.where(edit[..., None] > 0, 200, film).astype(np.uint8)
        broken = film.copy()
        broken[:, 45:47, 73:89] = 150
        self.assertTrue(match.line_breaks(source, film, edit)["ok"])
        check = match.line_breaks(source, broken, edit)
        self.assertEqual(check["visible_frames"], [0])
        self.assertGreaterEqual(check["frames"][0]["pixels"], 10)
        self.assertFalse(check["persistent"])
        broken[:, 45:47, 65:95] = 150
        check = match.line_breaks(source, broken, edit)
        self.assertEqual(check["long_gap_frames"], [0])
        self.assertTrue(check["persistent"])

    def test_a_shifted_strip_loses_its_line_and_stays_steady(self):
        film = scene()
        edit = strips(film)
        n, h, w = edit.shape
        rows = np.linspace(-7, 6, h)[None, :, None, None]
        time = np.linspace(-1, 1, n)[:, None, None, None]
        drawn = np.clip(film + rows + time * [1, 0, -1], 0, 255).round().astype(np.uint8)
        before = np.where(edit[..., None] > 0, drawn, film)
        after = np.where(edit[..., None] > 0, np.stack(list(match.matched(film, drawn, edit))), film)
        self.assertTrue(match.border_step(before, edit)["visible"])
        self.assertFalse(match.border_step(after, edit)["visible"])
        self.assertFalse(match.border_step(film, edit)["visible"])
        off = np.abs(after.astype(float) - film)[edit > 0]
        self.assertLess(off.mean(), 1.2)
        change = np.abs(np.diff(after[:, :, :32].mean((1, 2)), axis=0)).max()      # nothing in this film moves
        self.assertLess(change, .6)

    def test_wood_grain_at_the_border_is_no_step(self):
        import cv2
        rng = np.random.default_rng(2)
        grain = cv2.GaussianBlur(rng.normal(0, 260, (240, 320)).astype(np.float32), (0, 0), sigmaX=14, sigmaY=1.6)
        film = np.repeat(np.clip(120 + grain, 0, 255).astype(np.uint8)[None, ..., None], 5, 0).repeat(3, -1)
        edit = np.zeros(film.shape[:3], np.uint8)
        edit[:, 60:180, 80:240] = 255
        self.assertGreater(match.border_step(film, edit)["share"], .1)
        self.assertFalse(match.border_step(film, edit)["visible"])
        self.assertTrue(match.border_step(np.where(edit[..., None] > 0, film + np.uint8(14), film), edit)["visible"])

    def test_a_drawing_unlike_the_film_is_not_recoloured(self):
        film = scene()
        edit = strips(film)
        drawn = np.full_like(film, 250)
        out = np.stack(list(match.matched(film, drawn, edit)))
        self.assertLess(np.abs(out.astype(int) - 250)[edit > 0].max(), 8)

    def test_a_thing_from_nowhere_is_found_and_a_pan_is_not(self):
        film = scene(pan=3)
        edit = strips(film)
        self.assertFalse(match.newcomers(film, edit)["found"])
        film[6:, 40:66, 4:28] = (245, 245, 250)
        found = match.newcomers(film, edit)
        self.assertTrue(found["found"])
        self.assertTrue(0 <= found["at"][0] <= 32 and 36 <= found["at"][1] <= 70, found)

    def test_short_clips_check_each_frame_for_a_flash(self):
        for count in (2, 3):
            film = np.zeros((count, 64, 64, 3), np.uint8)
            film[1] = 255
            with self.subTest(count=count):
                self.assertTrue(match.newcomers(film, strips(film))["found"])

    def test_flow_accepts_the_smallest_supported_frames(self):
        for size in ((8, 8), (8, 64), (64, 8)):
            film = np.zeros((4, *size, 3), np.uint8)
            self.assertFalse(match.newcomers(film, strips(film))["found"])

    def test_a_moving_camera_lends_what_it_saw(self):
        truth = scene(pan=4)
        edit = strips(truth)
        film = np.where(edit[..., None] > 0, 0, truth).astype(np.uint8)
        lent, left = match.lend(film, edit)
        got = (edit > 0) & (left == 0)
        self.assertGreater(got.sum() / (edit > 0).sum(), .3)
        self.assertLess(np.abs(lent.astype(int) - truth)[got].mean(), 3)
        np.testing.assert_array_equal(lent[edit == 0], truth[edit == 0])
        still = scene()
        self.assertTrue((match.lend(still, edit)[1] == edit).all())

    def test_tracked_removal_prepares_registered_pixels_for_the_paste(self):
        truth = scene(frames=9, size=(256, 160), pan=4)
        yellow = np.array([250, 213, 31], np.uint8)
        masks = np.zeros(truth.shape[:3], np.uint8)
        for i, mask in enumerate(masks):
            mask[52:85, 43 + i * 9:76 + i * 9] = 255
        source = np.where(masks[..., None] > 0, yellow, truth).astype(np.uint8)
        registered = run.camera_plate([
            (Image.fromarray(frame).convert("RGBA"), Image.fromarray(mask)) for frame, mask in zip(source, masks)
        ])
        self.assertIsNotNone(registered)
        hint, left, borrowed = registered
        self.assertGreater(float(borrowed.sum()) / int((masks > 0).sum()), .3)
        self.assertFalse((left[borrowed] > 0).any())
        self.assertLess(np.abs(hint.astype(int) - truth)[borrowed].mean(), 3)
        np.testing.assert_array_equal(hint[masks == 0], source[masks == 0])


class VideoFill(ClipFixture, unittest.TestCase):
    def test_fixed_reuse_preserves_transparent_and_translucent_donors(self):
        film = np.full((12, 192, 384, 4), 180, np.uint8)
        film[:, :80, :, 3] = 0
        film[:, 80:128, :, 3] = 127
        film[:, 128:, :, 3] = 255
        clean = film.copy()
        masks = np.zeros(film.shape[:3], np.uint8)
        for i, mask in enumerate(masks):
            x = 28 + i * 24
            mask[65:95, x:x + 30] = 255
        film[masks > 0] = (70, 120, 220, 255)
        frames, report = self.fixed_clip("alpha", film, masks)
        self.assertEqual(report["background"], "fixed_shot")
        np.testing.assert_array_equal(frames, clean)

    def test_strict_clear_views_can_fill_past_the_donor_margin(self):
        clean = np.full((12, 192, 384, 3), 180, np.uint8)
        masks = np.zeros(clean.shape[:3], np.uint8)
        for i, mask in enumerate(masks):
            x = 30 + (i % 2) * 32
            mask[65:95, x:x + 30] = 255
        film = np.where(masks[..., None] > 0, (70, 120, 220), clean).astype(np.uint8)
        frames, report = self.fixed_clip("strict", film, masks)
        self.assertEqual(report["remaining_pixels"], 0)
        self.assertEqual(report["interpolated_pixels"], 0)
        np.testing.assert_array_equal(frames[..., :3], clean)

    def test_shadow_does_not_cross_clear_rows_or_remove_a_coloured_badge(self):
        cleaned = np.full((12, 192, 384, 3), 180, np.uint8)
        masks = np.zeros(cleaned.shape[:3], np.uint8)
        for i, mask in enumerate(masks):
            x = 28 + i * 24
            mask[65:95, x:x + 30] = 255
            mask[155:165, x + 50:x + 60] = 255
        for label, start, color in (("badge", 98, (148, 15, 40)),
                                    ("attached-colour", 95, (148, 15, 40)),
                                    ("clear-gap", 98, (62, 62, 62))):
            with self.subTest(label=label):
                film = np.where(masks[..., None] > 0, (70, 120, 220), cleaned).astype(np.uint8)
                film[4:7, start:start + 12, 153:170] = color
                frames, _ = self.fixed_clip(label, film, masks, grow_shadow=True)
                np.testing.assert_array_equal(frames[5, start:start + 12, 153:170, :3],
                                              film[5, start:start + 12, 153:170])

    def test_shadow_reach_is_limited_per_edit_and_growth_is_opt_in(self):
        film = np.full((12, 192, 384, 3), 180, np.uint8)
        masks = np.zeros(film.shape[:3], np.uint8)
        for i, mask in enumerate(masks):
            x = 28 + i * 12
            mask[65:95, x:x + 30] = 255
            mask[155:165, x + 50:x + 60] = 255
            film[i, 95:131, x + 6:x + 24] = 75
        film[masks > 0] = (70, 120, 220)
        implicit, default = self.fixed_clip("no-extension", film, masks)
        expanded, explicit = self.fixed_clip("limited-extension", film, masks, grow_shadow=True)
        self.assertFalse(any(default["shadow_growth_pixels"]))
        np.testing.assert_array_equal(implicit[masks == 0, :3], film[masks == 0])
        self.assertGreater(explicit["shadow_growth_pixels"][5], 0)
        self.assertGreater(int(expanded[5, 104, 100, 0]), 120)
        self.assertEqual(expanded[5, 122, 100, 0], 75)

    def fixed_clip(self, label, film, masks, **options):
        from unittest.mock import patch

        inputs, tracks, out = (self.folder(f"{label}-{part}") for part in ("inputs", "tracks", "output"))
        for i, (frame, mask) in enumerate(zip(film, masks, strict=True)):
            Image.fromarray(frame).save(inputs / f"{i:04d}.png")
            Image.fromarray(mask).save(tracks / f"{i:04d}.png")
        step = dict(input="input", mask_input="mask", pad=[0] * 4, grow=0, engine="cpu",
                    reuse_background=True, follow_camera=False, **options)
        with patch.object(run.video_clip, "write"):
            run.run(step, out, {"input": inputs, "mask": tracks}.__getitem__,
                    lambda graph: self.fail("CPU reuse must not render"))
        return (np.stack([np.asarray(Image.open(path)) for path in sorted((out / "frames").glob("*.png"))]),
                json.loads((out / "fill.json").read_text()))

    def test_a_steady_redrawn_object_warns_and_an_empty_retry_wins(self):
        import registry

        inputs, masks = self.folder("inputs"), self.folder("masks")
        colour = (178, 175, 167)
        source = Image.new("RGB", (160, 96), colour)
        ImageDraw.Draw(source).ellipse((62, 30, 98, 66), fill=(25, 99, 193))
        mask = Image.new("L", source.size)
        ImageDraw.Draw(mask).ellipse((61, 29, 99, 67), fill=255)
        for i in range(5):
            source.save(inputs / f"{i:04d}.png")
            mask.save(masks / f"{i:04d}.png")
        calls = []

        def render(graph):
            shape = next(node["inputs"] for node in graph.values() if node["class_type"] == "WanVaceToVideo")
            proposal = self.root / f"take-{len(calls)}.png"
            sizes = (shape["width"], shape["height"])
            frame = source.resize(sizes) if not calls else Image.new("RGB", sizes, colour)
            frames = [frame.copy() for _ in range(5)]
            for i, image in enumerate(frames):
                image.putpixel((0, 0), (i, i, i))
            frames[0].save(proposal, save_all=True, append_images=frames[1:], duration=41, loop=0)
            calls.append(proposal)
            return proposal

        step = dict(registry.normalize({"kind": "videofill", "input": "clip", "mask_input": "masks", "grow": 8,
                                        "work_side": 256, "reuse_background": True, "retries": 0}), seed=17)
        resolve = {"clip": inputs, "masks": masks}.__getitem__
        doubtful = self.folder("doubtful")
        run.run(step, doubtful, resolve, render)
        report = json.loads((doubtful / "fill.json").read_text())
        self.assertTrue(report["newcomer"]["ok"])
        self.assertEqual(report["retained"]["visible_frames"], list(range(5)))
        self.assertIn("retained_foreground", report["model_limit"])
        self.assertTrue(any("tracked object may still be visible" in warning for warning in run.warnings(step, doubtful)))

        calls.clear()
        corrected = self.folder("corrected")
        run.run(dict(step, retries=1), corrected, resolve, render)
        report = json.loads((corrected / "fill.json").read_text())
        self.assertEqual(report["seed"], 18)
        self.assertTrue(report["retained"]["ok"])
        self.assertNotIn("retained_foreground", report["model_limit"])

    def test_the_object_and_its_attachment_share_an_edit_mask(self):
        inputs, tracks = self.folder("inputs"), self.folder("tracks")
        source = inputs / "0000.png"
        Image.new("RGB", (32, 24), (170, 160, 150)).save(source)
        a, b = tracks / "body.png", tracks / "attachment.png"
        for path, x in ((a, 9), (b, 17)):
            mask = Image.new("L", (32, 24))
            mask.putpixel((x, 12), 255)
            mask.save(path)
        meta = tracks / "tracks.json"
        meta.write_text(json.dumps({"frames": [{"body": {"mask": a.name}, "attachment": {"mask": b.name}}]}))
        paths = run.masks_for(meta, [source], None, ["body", "attachment"])
        _, mask = run.load_pair(source, paths[0], (32, 24), (32, 24), [0, 0, 0, 0], 2)
        self.assertEqual([mask.getpixel((x, 12)) for x in (7, 11, 12, 15, 19)], [255, 255, 0, 255, 255])

    def test_tracked_removal_boxes_follow_the_object_and_shadow(self):
        inputs, tracks = self.folder("inputs"), self.folder("tracks")
        size = (32, 24)
        source = inputs / "0000.png"
        Image.new("RGB", size, (170, 160, 150)).save(source)
        rows = []
        for shift in (0, 5):
            selected = {}
            for name, box in (("target", (4, 7, 9, 13)), ("shadow", (12, 13, 20, 16))):
                x0, y0, x1, y1 = box
                mask = Image.new("L", size)
                mask.paste(255, (x0 + shift, y0, x1 + shift, y1))
                path = tracks / f"{name}-{shift}.png"
                mask.save(path)
                selected[name] = {"mask": path.name}
            rows.append(selected)
        meta = tracks / "tracks.json"
        meta.write_text(json.dumps({"frames": rows}))
        paths = run.masks_for(meta, [source, source], None, ["target", "shadow"])
        cores = []
        masks = [run.load_pair(source, mask, size, size, [0, 0, 0, 0], 2, cores, rectangle=True)[1]
                 for mask in paths]
        self.assertEqual([mask.getbbox() for mask in masks], [(2, 5, 22, 18), (7, 5, 27, 18)])
        self.assertEqual(masks[0].getpixel((11, 8)), 255)
        self.assertEqual(cores[0].getpixel((11, 8)), 0)

    def test_missing_or_duplicated_shadow_track_uses_measured_support(self):
        from unittest.mock import patch

        inputs, tracks = self.folder("inputs"), self.folder("tracks")
        size = (48, 32)
        source = inputs / "0000.png"
        Image.new("RGB", size, (170, 160, 150)).save(source)
        body = Image.new("L", size)
        body.paste(255, (13, 7, 24, 18))
        body.save(tracks / "body.png")
        obj = {"mask": "body.png"}
        meta = tracks / "tracks.json"
        meta.write_text(json.dumps({"frames": [{"target": obj}, {"target": obj, "shadow": obj}]}))
        paths = run.masks_for(meta, [source, source], None, ["target", "shadow"], optional_shadow=True)
        shade = np.zeros(size[::-1], np.float32)
        shade[17:20, 22:39] = 1
        support = [{"name": "cast", "caster": "subject", "mask": shade}]
        checks, measured = [], []
        with patch("layer_shadow.detect", return_value=support), patch("layer_shadow.complete", return_value=(support, [], 0)):
            for row in paths:
                _, mask = run.load_pair(source, row, size, size, [0, 0, 0, 0], 2, rectangle=True,
                                        shadow_index=1, shadow_checks=checks, shadow_masks=measured)
                self.assertEqual(mask.getbbox(), (11, 5, 41, 22))
        self.assertEqual(checks, ["measured", "measured"])
        expected = (shade > 0) & (np.asarray(body) < 128)
        np.testing.assert_array_equal(measured, [expected, expected])

    def test_shadow_warning_names_the_first_frame_and_box(self):
        dest = self.folder("shadow-report")
        (dest / "fill.json").write_text(json.dumps({
            "retained_shadow": {"visible_frames": [1, 2, 3], "frames": [None, {"at": [24, 47, 16, 17]}]},
        }))
        warning, = run.warnings({}, dest)
        self.assertIn("cast shadow", warning)
        self.assertIn("frame 1", warning)
        self.assertIn("(24, 47, 16, 17)", warning)

    def test_removes_the_named_object_when_some_or_all_shadows_are_missing(self):
        import registry

        cases = (("missing", set()), ("partial", {3}))
        for label, found in cases:
            with self.subTest(label=label):
                inputs, track, out = (self.folder(f"{label}-{role}") for role in ("inputs", "track", "out"))
                clean = Image.new("RGBA", (228, 112), (166, 149, 133, 255))
                rows = []
                for i in range(9):
                    source = clean.copy()
                    x = 17 + 22 * i
                    body = (x, 42, x + 12, 58)
                    source.paste((25, 123, 214, 255), body)
                    body_mask = Image.new("L", source.size)
                    body_mask.paste(255, body)
                    name = f"body-{i}.png"
                    body_mask.save(track / name)
                    row = {"target": {"mask": name}}
                    if i in found or label == "partial" and i % 2 == 0:
                        shade = Image.new("L", source.size)
                        if i in found:
                            shadow = (x + 7, 58, x + 23, 67)
                            source.paste((85, 73, 61, 255), shadow)
                            shade.paste(255, shadow)
                        name = f"shade-{i}.png"
                        shade.save(track / name)
                        row["shadow"] = {"mask": name}
                    source.save(inputs / f"{i:04d}.png")
                    rows.append(row)
                tracks = track / "tracks.json"
                tracks.write_text(json.dumps({"frames": rows}))

                step = registry.normalize({"id": "fill", "kind": "videofill", "input": str(inputs),
                                           "mask_input": str(tracks), "parts": ["target", "shadow"],
                                           "prompt": "Continuous flat floor.", "engine": "cpu", "grow": 2,
                                           "reuse_background": True, "grow_shadow": True})
                with patch("layer_shadow.detect", return_value=[]), patch.object(run.video_clip, "write"):
                    run.run(step, out, Path, lambda graph: self.fail("Recorded frames cover the removal"))
                result = json.loads((out / "fill.json").read_text())
                self.assertEqual(result["shadow_coverage"],
                                 ["tracked" if i in found else "unresolved" for i in range(9)])
                self.assertIn(f"The cast shadow could not be located in {9 - len(found)} frames.",
                              run.warnings(step, out)[0])
                for path in (out / "frames").glob("*.png"):
                    with Image.open(path) as written:
                        np.testing.assert_array_equal(written, clean)

    def test_tracked_outline_warns_when_an_unseen_strip_leaves_the_edit(self):
        import registry

        inputs, track, out = (self.folder(f"strip-{role}") for role in ("inputs", "track", "out"))
        rows = []
        for i, x in enumerate((12, 47, 82, 117) * 3):
            source = Image.new("RGB", (384, 144), (145,) * 3)
            source.paste((185,) * 3, (147, 64, 160, 67))
            row = {}
            for name, xx in (("body", x), ("other_end", x + 150)):
                box = (xx, 50, xx + 22, 81)
                source.paste((240, 32, 20), box)
                mask = Image.new("L", source.size)
                mask.paste(255, box)
                path = track / f"{name}-{i}.png"
                mask.save(path)
                row[name] = {"mask": path.name}
            source.save(inputs / f"{i:04d}.png")
            rows.append(row)
        tracks = track / "tracks.json"
        tracks.write_text(json.dumps({"frames": rows}))
        step = registry.normalize({"id": "fill", "kind": "videofill", "input": str(inputs),
                                   "mask_input": str(tracks), "parts": ["body", "other_end"],
                                   "prompt": "Continuous flat floor.", "grow": 4, "reuse_background": True})
        with patch.object(run.video_clip, "write"):
            run.run(step, out, Path, lambda _: self.fail("The shortened edit reuses recorded pixels"))
        report = json.loads((out / "fill.json").read_text())
        self.assertEqual(report["mask_shape"], "tracked_contour")
        row = report["unverified_outline"][0]
        self.assertEqual(row["frame"], 0)
        x, y, w, h = row["box"]
        self.assertTrue(x <= 152 < x + w and y <= 65 < y + h)
        self.assertIn("without a clear floor view, first at frame 0", run.warnings(step, out)[0])

    def test_local_flash_warning_names_the_frame_and_box(self):
        dest = self.folder("flash-report")
        (dest / "fill.json").write_text(json.dumps({
            "local_flashes": {"alerts": [{"frame": 8, "box": [9, 12, 15, 15], "levels": 40.0}]},
        }))
        warning, = run.warnings({}, dest)
        self.assertIn("frame 8", warning)
        self.assertIn("(9, 12, 15, 15)", warning)

    def removed(self, name, first, later, kept):
        """Remove a body and its reflection, boxed in `first` and then `later`. The pixel `kept` must stay as filmed."""
        import registry

        inputs, tracks, out = (self.folder(f"{name}-{part}") for part in ("inputs", "tracks", "output"))
        size = (80, 64)
        clean = (170, 160, 150)
        positions = (first, *later, *later)
        rows = []
        for i, boxes in enumerate(positions):
            frame, row = Image.new("RGB", size, clean), {}
            for name, box in zip(("body", "reflection"), boxes, strict=True):
                frame.paste((200, 40, 20), box)
                mask = Image.new("L", size)
                mask.paste(255, box)
                path = tracks / f"{name}-{i}.png"
                mask.save(path)
                row[name] = {"mask": path.name}
            frame.putpixel(kept, (90 + i, 100, 110))
            frame.save(inputs / f"{i:04d}.png")
            rows.append(row)
        meta = tracks / "tracks.json"
        meta.write_text(json.dumps({"frames": rows}))
        step = registry.normalize({"kind": "videofill", "input": "clip", "mask_input": "tracks.json",
                                   "parts": ["body", "reflection"], "reuse_background": True,
                                   "grow": 1, "seed": 17})
        run.run(step, out, {"clip": inputs, "tracks.json": meta}.__getitem__,
                lambda graph: self.fail("Other frames expose the edit"))
        report = json.loads((out / "fill.json").read_text())
        for i, boxes in enumerate(positions):
            with Image.open(out / "frames" / f"{i:04d}.png") as frame:
                self.assertEqual(frame.getpixel(kept), (90 + i, 100, 110, 255))
                for x, y, _, _ in boxes:
                    self.assertEqual(frame.getpixel((x, y)), (*clean, 255))
        return report, run.warnings(step, out)

    def test_a_rectangle_over_nearly_the_whole_picture_keeps_the_tracked_outline_throughout(self):
        later = (((12, 14, 22, 26), (48, 36, 60, 44)), ((48, 10, 58, 18), (12, 37, 24, 44)),
                 ((25, 18, 33, 28), (64, 25, 72, 34)))
        for share, first in ((1, ((0, 0, 12, 10), (68, 54, 80, 64))), (.95, ((3, 2, 15, 12), (67, 53, 79, 63)))):
            with self.subTest(share=share):
                report, said = self.removed(f"wide-{share}", first, later, (34, 30))
                x0, y0, x1, y1 = first[0][0] - 1, first[0][1] - 1, first[1][2] + 1, first[1][3] + 1
                if share < 1:
                    self.assertAlmostEqual((x1 - x0) * (y1 - y0) / (80 * 64), share, delta=.02)
                self.assertEqual(report["mask_shape"], "tracked_contour")
                self.assertEqual((report["full_frame_rectangles"], report["full_frame_share"]), ([0], .75))
                self.assertIn("nearly the whole image in 1 of 7 frames", said[0])

    def test_only_the_share_of_the_source_picture_makes_a_rectangle_too_wide(self):
        native = (100, 100)
        for pad in ([0, 0, 0, 0], [60, 0, 60, 20]):
            canvas = (native[0] + pad[0] + pad[2], native[1] + pad[1] + pad[3])
            masks = []
            for width, height in ((100, 95), (70, 50), (34, 50), (75, 100), (76, 100)):
                inner = Image.new("L", native)
                inner.paste(255, (0, 0, width, height))
                masks.append(run.pad_mask(run.grow_mask(inner, 0, True), canvas, pad))
            with self.subTest(pad=pad):
                self.assertEqual(run.wide_frames(masks, native, pad), [0, 4])

    def test_smaller_rectangles_stay_rectangles(self):
        later = (((60, 50, 66, 56), (70, 54, 76, 60)), ((4, 50, 10, 56), (14, 54, 20, 60)),
                 ((62, 4, 68, 10), (72, 8, 78, 14)))
        for share, first in ((.35, ((4, 6, 14, 14), (44, 34, 54, 40))), (.17, ((4, 6, 12, 14), (22, 28, 32, 34)))):
            with self.subTest(share=share):
                x0, y0, x1, y1 = first[0][0] - 1, first[0][1] - 1, first[1][2] + 1, first[1][3] + 1
                self.assertAlmostEqual((x1 - x0) * (y1 - y0) / (80 * 64), share, delta=.02)
                report, said = self.removed(f"box-{share}", first, later, (79, 32))
                self.assertEqual(report["mask_shape"], "tracked_rectangle")
                self.assertNotIn("full_frame_rectangles", report)
                self.assertFalse(any("nearly the whole image" in line for line in said))

    def test_fixed_reuse_can_leave_the_gap_between_tracked_parts_as_filmed(self):
        import registry

        inputs, tracks, dest = (self.folder(name) for name in ("island-input", "island-tracks", "island-output"))
        width, height = 384, 144
        clean = Image.fromarray(scene(frames=1, size=(width, height))[0]).convert("RGBA")
        clean.paste((203, 32, 89, 140), (160, 57, 190, 80))
        rows = []
        for i, x in enumerate((12, 47, 82, 117) * 3):
            frame, row = clean.copy(), {}
            for name, left in (("body", x), ("attachment", x + 188)):
                box = (left, 52, left + 22, 83)
                frame.paste((240, 32, 20, 255), box)
                mask = Image.new("L", clean.size)
                mask.paste(255, box)
                path = tracks / f"{name}-{i}.png"
                mask.save(path)
                row[name] = {"mask": path.name}
            frame.save(inputs / f"{i:04d}.png")
            rows.append(row)
        meta = tracks / "tracks.json"
        meta.write_text(json.dumps({"frames": rows}))
        step = registry.normalize({"kind": "videofill", "input": "clip", "mask_input": "tracks.json",
                                   "parts": ["body", "attachment"], "grow": 4, "reuse_background": True,
                                   "engine": "cpu", "seed": 17})
        run.run(step, dest, {"clip": inputs, "tracks.json": meta}.__getitem__,
                lambda graph: self.fail("The outline exposes the whole clean plate"))
        report = json.loads((dest / "fill.json").read_text())
        self.assertEqual(report["mask_shape"], "tracked_contour")
        self.assertEqual(report["remaining_pixels"], 0)
        self.assertGreater(report["rectangle_remaining_pixels"], 0)
        for path in sorted((dest / "frames").glob("*.png")):
            with Image.open(path) as frame:
                np.testing.assert_array_equal(frame, clean)

    def test_a_persistent_black_model_hole_on_a_plain_surface_uses_the_reported_backup(self):
        import registry

        inputs, masks, out = self.folder("inputs"), self.folder("masks"), self.folder("output")
        clean = (180, 174, 163)
        for i in range(5):
            source = Image.new("RGB", (160, 96), clean)
            ImageDraw.Draw(source).rectangle((60, 30, 100, 65), fill=(180, 20, 24))
            source.save(inputs / f"{i:04}.png")
            mask = Image.new("L", source.size)
            ImageDraw.Draw(mask).rectangle((60, 30, 100, 65), fill=255)
            mask.save(masks / f"{i:04}.png")
        proposal = self.root / "dark.png"

        def render(graph):
            shape = next(node["inputs"] for node in graph.values() if node["class_type"] == "WanVaceToVideo")
            frames = [Image.new("RGB", (shape["width"], shape["height"]), (i, i, i)) for i in range(5)]
            frames[0].save(proposal, save_all=True, append_images=frames[1:], duration=41, loop=0)
            return proposal

        step = dict(registry.normalize({"kind": "videofill", "input": "clip", "mask_input": "masks",
                                        "work_side": 256, "reuse_background": True, "retries": 0}), seed=17)
        run.run(step, out, {"clip": inputs, "masks": masks}.__getitem__, render)
        report = json.loads((out / "fill.json").read_text())
        self.assertEqual(report["method"], "smooth_background_fallback")
        self.assertIn("unexpected_dark_patch", report["model_limit"])
        self.assertTrue(report["tracked_border"]["ok"])
        self.assertIn("VACE made a dark hole", run.warnings(step, out)[0])
        with Image.open(out / "frames/0002.png") as frame:
            self.assertTrue(all(abs(a - b) <= 1 for a, b in zip(frame.getpixel((80, 48)), clean)))

    def test_chain_video_fill_fails_on_unresolved_dark_plate_instead_of_continuing(self):
        import chain_recipes
        import registry

        fill_recipe = next(s for s in chain_recipes.read("chain_video")["steps"] if s["id"] == "fill")
        self.assertTrue(fill_recipe.get("fail_on_dark_patch"))
        inputs, masks, out = self.folder("inputs"), self.folder("masks"), self.folder("output")
        base = np.full((96, 160, 3), (185, 205, 220), np.uint8)
        base[::16, :] = (110, 125, 140)
        base[:, ::16] = (110, 125, 140)
        for i in range(5):
            source = Image.fromarray(base.copy())
            ImageDraw.Draw(source).rectangle((60, 30, 100, 65), fill=(230, 100, 20))
            source.save(inputs / f"{i:04}.png")
            mask = Image.new("L", source.size)
            ImageDraw.Draw(mask).rectangle((60, 30, 100, 65), fill=255)
            mask.save(masks / f"{i:04}.png")
        proposal = self.root / "dark_tiled.png"

        def render(graph):
            shape = next(node["inputs"] for node in graph.values() if node["class_type"] == "WanVaceToVideo")
            frames = [Image.new("RGB", (shape["width"], shape["height"]), (i, i, i)) for i in range(5)]
            frames[0].save(proposal, save_all=True, append_images=frames[1:], duration=41, loop=0)
            return proposal

        raw = {**fill_recipe, "input": "clip", "mask_input": "masks", "work_side": 256, "retries": 0, "grow": 0}
        raw.pop("parts", None)
        step = dict(registry.normalize(raw), seed=17)
        with self.assertRaisesRegex(ValueError, "dark patch"):
            run.run(step, out, {"clip": inputs, "masks": masks}.__getitem__, render)
        report = json.loads((out / "fill.json").read_text())
        self.assertIn("unexpected_dark_patch", report["model_limit"])
        self.assertFalse((out / "video.mp4").exists())
        # The same step goes through when the fill is as light as the tiles around it.
        clean = self.root / "clean_tiled.png"

        def light(graph):
            shape = next(node["inputs"] for node in graph.values() if node["class_type"] == "WanVaceToVideo")
            plate = Image.fromarray(base).resize((shape["width"], shape["height"]))
            plates = [plate.copy() for _ in range(5)]
            for i, frame in enumerate(plates):
                frame.putpixel((0, 0), (i, 0, 0))       # equal frames would be stored as one
            plates[0].save(clean, save_all=True, append_images=plates[1:], duration=41, loop=0)
            return clean

        kept = self.folder("kept")
        run.run(step, kept, {"clip": inputs, "masks": masks}.__getitem__, light)
        self.assertNotIn("unexpected_dark_patch", json.loads((kept / "fill.json").read_text())["model_limit"])

    def test_tracking_padding_and_composite_with_fake_vace(self):
        inputs = self.folder("inputs")
        tracks = self.folder("tracks")
        out = self.folder("output")
        rows = []
        for i in range(2):
            Image.new("RGBA", (64, 48), (60, 70, 85, 200)).save(inputs / f"{i:04d}.png")
            mask = Image.new("L", (64, 48))
            ImageDraw.Draw(mask).rectangle((i * 24, 0, i * 24 + 8, 8), fill=255)
            mask.save(tracks / f"{i}.png")
            rows.append({"object": {"mask": f"{i}.png"}})
        meta = tracks / "tracks.json"
        meta.write_text(json.dumps({"frames": rows}))
        proposal = self.root / "proposal.png"

        def render(graph):
            vace = next(n["inputs"] for n in graph.values() if n["class_type"] == "WanVaceToVideo")
            self.assertEqual(vace["length"], 5)
            self.assertIn("control_masks", vace)
            frames = [Image.new("RGB", (vace["width"], vace["height"]), (200 + i, 20, 40))
                      for i in range(5)]
            frames[0].save(proposal, save_all=True, append_images=frames[1:], duration=41, loop=0)
            return proposal

        step = dict(input="input", mask_input="mask", pad=[8, 0, 0, 0], grow=0,
                    work_side=256, prompt="A blue wall.", steps=1, seed=17)
        validate(step)
        self.assertEqual(run.run(step, out, {"input": inputs, "mask": meta}.__getitem__, render).name,
                         "video.mp4")
        for i in range(2):
            with Image.open(out / f"frames/{i:04d}.png") as frame:
                self.assertEqual(frame.size, (72, 48))
                self.assertEqual(frame.getpixel((0, 20)), (200 + i, 20, 40, 255))
                self.assertEqual(frame.getpixel((10 + 24 * i, 3)), (200 + i, 20, 40, 255))
                self.assertEqual(frame.getpixel((34 - 24 * i, 3)), (60, 70, 85, 200))

    def test_the_default_draws_at_the_size_vace_was_trained_at(self):
        import registry

        inputs, out = self.folder("inputs"), self.folder("output")
        for i in range(5):
            Image.new("RGBA", (320, 240), (60, 70, 85, 255)).save(inputs / f"{i:04d}.png")
        proposal, sizes = self.root / "proposal.png", []

        def render(graph):
            vace = next(n["inputs"] for n in graph.values() if n["class_type"] == "WanVaceToVideo")
            sizes.append((vace["width"], vace["height"]))
            frames = [Image.new("RGB", sizes[0], (200 + i, 20, 40)) for i in range(5)]
            frames[0].save(proposal, save_all=True, append_images=frames[1:], duration=41, loop=0)
            return proposal

        step = dict(registry.normalize({"kind": "videofill", "input": "clip", "pad": [48, 0, 48, 0]}), seed=17)
        run.run(step, out, lambda name: inputs, render)
        self.assertEqual(sizes, [(832, 480)])

    def test_another_seed_is_tried_when_something_comes_from_nowhere(self):
        import registry

        film = scene(frames=5, size=(256, 160), pan=1)
        inputs = self.folder("inputs")
        for i, frame in enumerate(film):
            Image.fromarray(frame).save(inputs / f"{i:04d}.png")
        proposal = self.root / "proposal.png"

        def render_for(bad):
            def render(graph):
                size = next((n["inputs"]["width"], n["inputs"]["height"]) for n in graph.values()
                            if n["class_type"] == "WanVaceToVideo")
                seeds.append(next(n["inputs"]["seed"] for n in graph.values() if n["class_type"] == "KSampler"))
                frames = []
                for i, frame in enumerate(film):
                    wide = np.pad(frame, ((0, 0), (32, 32), (0, 0)), "edge")
                    if seeds[-1] in bad and i == 4:
                        wide[60:100, :28] = 250
                    frames.append(Image.fromarray(wide).resize(size, Image.Resampling.LANCZOS))
                frames[0].save(proposal, save_all=True, append_images=frames[1:], duration=41, loop=0)
                return proposal
            return render

        step = dict(registry.normalize({"kind": "videofill", "input": "clip", "pad": [32, 0, 32, 0]}), seed=17)
        for bad, tried, kept, warned in (((), [17], 17, 0), ((17,), [17, 18], 18, 0), ((17, 18), [17, 18], None, 1)):
            with self.subTest(bad=bad):
                seeds, out = [], self.folder(f"output-{len(bad)}")
                run.run(step, out, lambda name: inputs, render_for(bad))
                report = json.loads((out / "fill.json").read_text())
                self.assertEqual(seeds, tried)
                self.assertEqual(len(run.warnings(step, out)), warned)
                self.assertEqual(report["newcomer"]["ok"], not warned)
                if kept:
                    self.assertEqual(report["seed"], kept)
                with Image.open(out / "frames/0002.png") as image:
                    np.testing.assert_array_equal(np.asarray(image.convert("RGB"))[:, 32:-32], film[2])

    def test_static_background_uses_vace_only_for_unseen_pixels(self):
        inputs = self.folder("inputs")
        masks = self.folder("masks")
        clean = (70, 90, 110, 255)
        for i in range(4):
            image = Image.new("RGBA", (64, 48), clean)
            mask = Image.new("L", image.size)
            if i == 0:
                image.putpixel((8, 8), (250, 100, 15, 255))
                mask.putpixel((8, 8), 255)
            image.save(inputs / f"{i:04d}.png")
            mask.save(masks / f"{i:04d}.png")
        resolve = {"input": inputs, "mask": masks}.__getitem__
        proposal = self.root / "fixed.png"
        calls = []

        def render(graph):
            calls.append(graph)
            inputs = next(node["inputs"] for node in graph.values() if node["class_type"] == "WanVaceToVideo")
            frames = [Image.new("RGB", (inputs["width"], inputs["height"]), (200 + i, 20, 40))
                      for i in range(inputs["length"])]
            frames[0].save(proposal, save_all=True, append_images=frames[1:], duration=41, loop=0)
            return proposal

        for pad in (0, 4):
            with self.subTest(pad=pad):
                out = self.folder(f"output-{pad}")
                step = dict(input="input", mask_input="mask", pad=[pad, 0, 0, 0],
                            grow=0, work_side=256, prompt="Wall", steps=1, seed=17, reuse_background=True)
                run.run(step, out, resolve, render)
                self.assertEqual(len(calls), int(bool(pad)))
                report = json.loads((out / "fill.json").read_text())
                self.assertGreater(report["from_other_frames"], 0)
                if not pad:
                    self.assertEqual(report["background"], "fixed_shot")
                    self.assertEqual(report["remaining_pixels"], 0)
                with Image.open(out / "frames/0000.png") as image:
                    self.assertEqual(image.getpixel((8 + pad, 8)), clean)
                    self.assertEqual(image.getpixel((0, 8)), (200, 20, 40, 255) if pad else clean)

    def test_legacy_reuse_remains_available_without_exposure_anchors(self):
        inputs, masks, out = (self.folder(part) for part in ("inputs", "masks", "output"))
        clean = (75, 95, 115)
        for i in range(7):
            fill = (205, 30, 40) if i == 0 else clean
            Image.new("RGB", (64, 48), fill).save(inputs / f"{i:04d}.png")
            Image.new("L", (64, 48), 255 if i == 0 else 0).save(masks / f"{i:04d}.png")
        step = dict(input="input", mask_input="mask", pad=[0] * 4, grow=0, work_side=256, engine="cpu",
                    prompt="Counter", steps=1, seed=17, reuse_background=True)
        run.run(step, out, {"input": inputs, "mask": masks}.__getitem__,
                lambda graph: self.fail("Every edited pixel was visible in the unchanged views"))
        report = json.loads((out / "fill.json").read_text())
        self.assertEqual(report["background"], "legacy_consensus")
        self.assertEqual(report["from_other_frames"], 1)
        with Image.open(out / "frames/0000.png") as output:
            self.assertEqual(output.getpixel((32, 24)), (*clean, 255))

    def test_cpu_engine_does_not_require_a_card_or_paint_an_unseen_region(self):
        import job_fit
        import registry
        from capabilities.videofill import plan

        inputs, masks, out = (self.folder(part) for part in ("inputs", "masks", "output"))
        for i in range(5):
            Image.new("RGB", (128, 64), (160, 145, 130)).save(inputs / f"{i:04d}.png")
            mask = Image.new("L", (128, 64))
            mask.paste(255, (20, 12, 48, 36))
            mask.save(masks / f"{i:04d}.png")
        step = registry.normalize(dict(kind="videofill", input="input", mask_input="mask", engine="cpu",
                                       reuse_background=True, seed=17))
        self.assertFalse(job_fit.needs_card(step))
        self.assertNotIn("VACE", " ".join(plan.plan_notes(step)))
        auto = dict(step, engine="auto")
        self.assertTrue(job_fit.needs_card(auto))
        self.assertIn("VACE", " ".join(plan.plan_notes(auto)))
        self.assertEqual(registry.needs(step)["nodes"], [])
        self.assertEqual(plan.weights(step, []), [])
        with self.assertRaisesRegex(ValueError, "engine=auto"):
            run.run(step, out, {"input": inputs, "mask": masks}.__getitem__,
                    lambda graph: self.fail("CPU mode must not render"))

    def test_a_reused_background_and_the_painted_part_join_without_an_edge(self):
        film = scene(frames=9, size=(256, 160))
        inputs, masks, out = self.folder("inputs"), self.folder("masks"), self.folder("output")
        for i, frame in enumerate(film):
            Image.fromarray(frame).save(inputs / f"{i:04d}.png")
            mask = np.zeros(film.shape[1:3], np.uint8)
            mask[50:110, 80:140] = 255                # hidden in every frame, so it is painted
            mask[20:140, 40:200] |= 255 * (i < 6)     # seen in the last three frames, so it is reused
            Image.fromarray(mask).save(masks / f"{i:04d}.png")
        proposal = self.root / "proposal.png"

        def render(graph):
            size = next((n["inputs"]["width"], n["inputs"]["height"]) for n in graph.values()
                        if n["class_type"] == "WanVaceToVideo")
            paler = film.astype(float)
            paler[:, 20:140, 40:200] += 12           # right around the mask, off inside it
            frames = [Image.fromarray(f).resize(size, Image.Resampling.LANCZOS) for f in paler.clip(0, 255).astype(np.uint8)]
            for i, frame in enumerate(frames):
                frame.putpixel((0, 0), (i, 0, 0))     # equal neighbours would be merged
            frames[0].save(proposal, save_all=True, append_images=frames[1:], duration=41, loop=0)
            return proposal

        step = dict(input="input", mask_input="mask", pad=[0, 0, 0, 0], grow=0, work_side=256, prompt="Wall", steps=1, seed=17,
                    reuse_background=True)
        run.run(step, out, {"input": inputs, "mask": masks}.__getitem__, render)
        with Image.open(out / "frames/0002.png") as image:
            off = np.asarray(image.convert("RGB")).astype(float) - film[2]
        for side in (off[60:100, 80:83], off[60:100, 137:140]):
            self.assertLess(abs(side.mean()), 3)
        self.assertLess(np.abs(off[20:140, 141:200]).max(), 2)
        report = json.loads((out / "fill.json").read_text())
        self.assertTrue(report["border"]["ok"])
        self.assertEqual(report["background"], "fixed_shot")
        self.assertGreater(report["from_other_frames"], .5)
        self.assertGreater(report["remaining_pixels"], 0)

    def test_mask_count_and_escape(self):
        folder = self.folder("masks")
        Image.new("L", (8, 8)).save(folder / "1.png")
        with self.assertRaisesRegex(ValueError, "one mask per frame"):
            run.masks_for(folder, [None, None], None)
        meta = folder / "tracks.json"
        meta.write_text('{"frames":[{"subject":{"mask":"../outside.png"}}]}')
        with self.assertRaisesRegex(ValueError, "inside the segment output"):
            run.masks_for(meta, [None], None)


class LoadAllTests(unittest.TestCase):
    def test_frames_travel_in_a_few_sheets_and_come_out_exact(self):
        import tempfile
        import visual

        rng = np.random.default_rng(5)
        for count, size, sheets in ((49, (96, 64), 1), (98, (1024, 1024), 2), (2, (64, 64), 2), (5, (12000, 40), 1), (3, (12000, 9000), 3)):
            with self.subTest(count=count, size=size), tempfile.TemporaryDirectory() as folder:
                if size[0] > 200:  # one flat colour a frame is enough to see the order
                    images = [Image.new("RGB", size, (i, 255 - i, 7)) for i in range(count)]
                else:
                    images = [Image.fromarray(rng.integers(0, 256, (size[1], size[0], 3), dtype=np.uint8)) for _ in range(count)]
                graph = visual.Graph()
                edges = graph.load_all(images, folder)
                loads = [n for n in graph.data.values() if n["class_type"] == "LoadImage"]
                self.assertEqual((len(edges), len(loads)), (count, sheets))
                if size == (12000, 9000):
                    continue
                opened = {}
                for edge, wanted in zip(edges, images):
                    node = graph.data[edge[0]]
                    if node["class_type"] == "ImageCrop":
                        cut, path = node["inputs"], graph.data[node["inputs"]["image"][0]]["inputs"]["image"]
                        self.assertLessEqual(max(cut["x"], cut["y"]), 16384)
                        box = (cut["x"], cut["y"], cut["x"] + cut["width"], cut["y"] + cut["height"])
                    else:
                        path, box = node["inputs"]["image"], (0, 0, *size)
                    if path not in opened:
                        opened[path] = Image.open(path).convert("RGB")
                    self.assertEqual(opened[path].crop(box).tobytes(), wanted.tobytes())


if __name__ == "__main__":
    unittest.main()
