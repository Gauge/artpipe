"""Unit tests for flat-art detection (`_is_flat_art`) and `flat_against` in `tools/artpipe/layer_matte.py`."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import layer_matte  # noqa: E402
import remove_shared  # noqa: E402


def _make_flat_scene(h: int = 240, w: int = 320) -> np.ndarray:
    """Multi-region flat vector canvas with >= 16 distinct flat colour bands so `_is_flat_art` triggers."""
    bg = np.zeros((h, w, 3), np.uint8)
    palette = [
        (235, 232, 220), (40, 62, 102), (185, 215, 235), (210, 175, 130),
        (95, 120, 85), (155, 85, 65), (225, 195, 90), (75, 80, 92),
        (135, 155, 175), (195, 145, 120), (60, 95, 115), (242, 215, 175),
        (115, 90, 125), (175, 200, 155), (85, 65, 55), (205, 225, 240),
    ]
    bh = h // 4
    bw = w // 4
    for r in range(4):
        for c in range(4):
            bg[r * bh:(r + 1) * bh, c * bw:(c + 1) * bw] = palette[r * 4 + c]
    return bg


def _aa_composite(bg: np.ndarray, fg_rgb: np.ndarray, fg_mask: np.ndarray) -> np.ndarray:
    """Composite a flat shape with a crisp 1-px anti-aliased edge."""
    soft = cv2.GaussianBlur(fg_mask.astype(np.float32), (3, 3), 0.45)
    soft = np.where(fg_mask & (soft > 0.8), 1.0, np.where(~fg_mask & (soft < 0.2), 0.0, soft))
    out = fg_rgb.astype(np.float32) * soft[..., None] + bg.astype(np.float32) * (1.0 - soft[..., None])
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


class FlatEdgesTest(unittest.TestCase):
    def test_flatness_needs_flat_paint_on_the_thing_and_near_its_outline(self):
        scene = _make_flat_scene(400, 560)
        mask = np.zeros(scene.shape[:2], bool)
        mask[140:260, 200:360] = True
        scene[160:240, 230:330] = (194, 42, 51)
        noise = np.random.default_rng(12).integers(0, 256, scene.shape, dtype=np.uint8)

        for rows in (slice(0, 80), slice(320, None)):
            scene[rows] = noise[rows]
        self.assertTrue(layer_matte._is_flat_art(scene, mask))

        shaded = scene.copy()
        shaded[mask] = noise[mask]
        self.assertFalse(layer_matte._is_flat_art(shaded, mask))

        border = np.zeros_like(mask)
        border[98:302, 158:402] = True
        border &= ~mask
        scene[border] = noise[border]
        self.assertFalse(layer_matte._is_flat_art(scene, mask))

    def test_trims_shifted_border_strip_while_keeping_same_colour_belt(self):
        # Striped flat background with pale and navy stripes (navy stripe matches belt colour!)
        bg = _make_flat_scene(240, 320)
        bg[60:110, 40:280] = (235, 232, 220)   # pale stripe above
        bg[110:134, 40:280] = (40, 62, 102)    # navy stripe behind lower half of belt (same colour as belt!)
        bg[134:200, 40:280] = (235, 232, 220)  # pale stripe below belt

        belt = np.zeros((240, 320), bool)
        belt[98:134, 60:260] = True
        fg = np.full_like(bg, (40, 62, 102))
        src = _aa_composite(bg, fg, belt)
        # Model-drawn `after` shifts the stripes vertically by 2 px (Klein flat-edge drift!)
        after = np.roll(bg, 2, axis=0)
        rough = np.zeros((240, 320), bool)
        rough[94:138, 56:264] = True

        self.assertTrue(layer_matte._is_flat_art(src, rough))
        rim = np.zeros_like(rough)
        gaps_out = np.zeros(rough.shape, np.uint8)
        alpha, _ = layer_matte.against(src, after, rough, band=2, closed=rough,
                                       gaps=np.zeros_like(rough), rim_out=rim, gaps_out=gaps_out)

        # Overshot pale strips above and below are trimmed cleanly despite 2-px plate shift
        self.assertLess(float(alpha[94:96, 80:240].max()), 0.05)
        self.assertLess(float(alpha[136:138, 80:240].max()), 0.05)
        # Navy belt over the navy stripe (same colour as neighbour!) stays 100% solid
        self.assertGreater(float(alpha[112:130, 80:240].min()), 0.99)
        self.assertTrue(rim[94:96, 80:240].all())
        self.assertFalse((gaps_out == 1).any())

    def test_trims_navy_wedge_between_red_scarf_tails(self):
        bg = _make_flat_scene(240, 320)
        bg[60:200, 40:280] = (40, 62, 102)  # dark navy sweater behind scarf tails
        yy, xx = np.indices((240, 320))
        scarf = (yy >= 80) & (yy < 170) & (xx >= 110) & (xx < 210)
        wedge = (yy >= 120) & (yy < 170) & (np.abs(xx - 160) < (yy - 120) // 2 + 2)
        scarf &= ~wedge
        fg = np.full_like(bg, (215, 55, 45))
        src = _aa_composite(bg, fg, scarf)
        after = np.roll(bg, 2, axis=1)
        # Rough mask bridges across the navy V-wedge between the tails
        rough = (yy >= 78) & (yy < 172) & (xx >= 108) & (xx < 212)

        alpha, _ = layer_matte.against(src, after, rough, band=2, closed=rough, gaps=np.zeros_like(rough))
        # Navy V-wedge between scarf tails is trimmed cleanly
        self.assertLess(float(alpha[140:168, 155:166].max()), 0.05)
        # Both red tails stay solid
        self.assertGreater(float(alpha[140:165, 118:135].min()), 0.99)
        self.assertGreater(float(alpha[140:165, 185:202].min()), 0.99)

    def test_preserves_buttons_thin_straps_border_highlights_and_dark_outlines(self):
        bg = _make_flat_scene(240, 320)
        bg[30:210, 40:280] = (230, 225, 210)  # pale wall behind
        after = bg.copy()
        # Put a dark drainpipe in `after` right behind part of the dark outline (like pa_o02!)
        after[80:160, 198:208] = (25, 25, 28)

        coat = np.zeros((240, 320), bool)
        coat[50:190, 90:200] = True
        # Thin 3-px vertical strap sticking out from coat
        strap = np.zeros((240, 320), bool)
        strap[100:165, 200:225] = False
        strap[100:103, 200:240] = True
        shape = coat | strap

        fg = np.full_like(bg, (235, 195, 55))  # yellow coat
        # Dark button inside coat
        yy, xx = np.indices((240, 320))
        button = (xx - 130) ** 2 + (yy - 120) ** 2 <= 9 ** 2
        fg[button] = (30, 40, 55)
        # Bright specular highlight along top border of coat
        fg[50:55, 100:180] = (252, 250, 244)
        # 3-px dark ink outline along right edge of coat (over pale wall in source, dark drainpipe in `after`)
        fg[50:190, 197:200] = (20, 20, 24)
        # Thin strap colour
        fg[strap] = (140, 70, 45)

        src = _aa_composite(bg, fg, shape)
        # Rough mask has a SAM 3 hole punched inside the button and slight overshoot
        rough = shape.copy()
        rough[(xx - 130) ** 2 + (yy - 120) ** 2 <= 6 ** 2] = False
        rough = cv2.dilate(rough.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        rough[(xx - 130) ** 2 + (yy - 120) ** 2 <= 5 ** 2] = False

        alpha, _ = layer_matte.against(src, after, rough, band=2, closed=rough, gaps=np.zeros_like(rough))
        # Button stays 100% solid despite SAM 3 punching a hole in `rough`
        self.assertGreater(float(alpha[(xx - 130) ** 2 + (yy - 120) ** 2 <= 7 ** 2].min()), 0.99)
        # Thin 3-px strap stays solid
        self.assertGreater(float(alpha[101, 205:236].min()), 0.95)
        # Border highlight stays solid
        self.assertGreater(float(alpha[52:54, 110:170].min()), 0.99)
        # Dark outline over dark drainpipe in `after` stays solid (source wall is pale!)
        self.assertGreater(float(alpha[90:150, 198].min()), 0.95)

    def test_enclosed_ground_pocket_stays_solid_and_gets_numbered_as_2_never_1(self):
        bg = _make_flat_scene(240, 320)
        bg[60:180, 80:240] = (165, 95, 65)  # uniform warm ground behind
        # Frame enclosing a 24x24 ground pocket completely inside the rough mask
        frame = np.zeros((240, 320), bool)
        frame[80:160, 110:210] = True
        pocket = np.zeros((240, 320), bool)
        pocket[108:132, 148:172] = True
        fg = np.full_like(bg, (235, 225, 195))
        src = _aa_composite(bg, fg, frame & ~pocket)
        after = bg.copy()

        # Rough mask covers the whole frame including the enclosed pocket
        rough = frame.copy()
        gaps_out = np.zeros(rough.shape, np.uint8)
        alpha, _ = layer_matte.against(src, after, rough, band=2, closed=rough,
                                       gaps=np.zeros_like(rough), gaps_out=gaps_out)
        # Pocket stays solid (alpha == 1) and is marked 2 (`may_open`), NEVER 1
        self.assertGreater(float(alpha[112:128, 152:168].min()), 0.99)
        self.assertFalse((gaps_out == 1).any())
        self.assertTrue((gaps_out[112:128, 152:168] == 2).all())
        places = layer_matte.gap_places(gaps_out == 2)
        self.assertEqual(len(places), 1)
        self.assertEqual(places[0]["id"], "P1")

        # When caller explicitly opens `pocket` via `gaps`, it opens cleanly
        alpha_open, _ = layer_matte.against(src, after, rough, band=2, closed=rough & ~pocket, gaps=pocket)
        self.assertEqual(float(alpha_open[112:128, 152:168].max()), 0.0)

    def test_blue_stripe_above_darker_navy_belt_never_chains_across_soft_edge(self):
        # Exact regression for neighbour-to-neighbour chaining across an anti-aliased edge:
        # cream jersey -> 4-px blue stripe (34, 70, 112) -> 1-px AA ramp -> darker navy belt (8, 31, 54).
        # The blue stripe stays in `after` (shifted 2 px down); it must go WHOLE while the belt stays WHOLE.
        bg = _make_flat_scene(240, 320)
        bg[50:96, 40:280] = (252, 248, 222)     # cream jersey above
        bg[96:132, 40:280] = (34, 70, 112)      # blue jersey stripe (43 levels lighter than navy belt)
        bg[132:200, 40:280] = (252, 248, 222)   # cream jersey below

        belt = np.zeros((240, 320), bool)
        belt[102:132, 60:260] = True            # navy belt starts 6 px below top of blue stripe
        fg = np.full_like(bg, (8, 31, 54))      # darker navy belt
        # Composite with a 2-px soft anti-aliased edge so old step-14 chaining merges stripe + belt
        src = _aa_composite(bg, fg, belt)
        after = np.roll(bg, 2, axis=0)          # Klein shifts blue stripe by 2 px in `after`

        rough = np.zeros((240, 320), bool)
        rough[92:136, 56:264] = True            # rough mask covers cream + full 6-px exposed blue stripe + belt

        alpha, _ = layer_matte.against(src, after, rough, band=2, closed=rough, gaps=np.zeros_like(rough))
        # Exposed blue stripe above belt (rows 96..100) goes WHOLE
        self.assertLess(float(alpha[96:101, 70:250].max()), 0.05)
        # Darker navy belt interior (rows 104..130) stays WHOLE
        self.assertGreater(float(alpha[104:130, 70:250].min()), 0.99)

    def test_drops_disconnected_crumbs_under_30_px(self):
        bg = _make_flat_scene(240, 320)
        bg[40:200, 40:280] = (235, 232, 220)
        main = np.zeros((240, 320), bool)
        main[80:160, 90:210] = True
        # A 4x4 (16 px < 30 px) disconnected crumb 15 px away from main body
        crumb = np.zeros((240, 320), bool)
        crumb[58:62, 140:144] = True
        fg = np.full_like(bg, (195, 65, 45))
        src = _aa_composite(bg, fg, main | crumb)
        after = bg.copy()
        rough = cv2.dilate((main | crumb).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0

        alpha, _ = layer_matte.against(src, after, rough, band=2, closed=rough, gaps=np.zeros_like(rough))
        self.assertEqual(float(alpha[56:64, 138:146].max()), 0.0)
        self.assertGreater(float(alpha[90:150, 100:200].min()), 0.99)

    def test_textured_photo_and_painted_crops_are_not_flat(self):
        rng = np.random.default_rng(11)
        # Noisy photographic texture with smooth-ish gradient background
        yy, xx = np.mgrid[:240, :320]
        base = np.dstack([120 + 0.15 * xx, 110 + 0.1 * yy, 100 + 0.05 * xx])
        photo = np.clip(base + rng.normal(0, 6.0, (240, 320, 3)), 0, 255).astype(np.uint8)
        mask = np.zeros((240, 320), bool)
        mask[60:180, 90:230] = True
        self.assertFalse(layer_matte._is_flat_art(photo, mask))
        self.assertFalse(layer_matte._hard_flat_or_pixel(photo, mask))

    def test_rejects_detached_and_ringing_border_strokes_while_keeping_thin_parts(self):
        bg = _make_flat_scene(240, 320)
        bg[50:190, 40:280] = (245, 240, 222)   # pale cream ground
        body = np.zeros((240, 320), bool)
        body[95:155, 70:250] = True
        # Touching 3-px thin spoke/twine projecting upward (must stay!)
        twine = np.zeros((240, 320), bool)
        twine[75:95, 158:161] = True
        fg = np.full_like(bg, (30, 50, 88))
        fg[twine] = (210, 175, 95)
        src = _aa_composite(bg, fg, body | twine)
        # Add 1-px bright ringing overshoot right under the bottom edge (lighter than both F and B!)
        src[157, 75:245] = (255, 255, 250)
        # Add a 1-px detached dark stroke 3 px above the top edge with a gap to the body
        src[91, 80:140] = (12, 24, 58)
        after = bg.copy()
        rough = np.zeros((240, 320), bool)
        rough[72:162, 65:255] = True

        alpha, _ = layer_matte.against(src, after, rough, band=2, closed=rough, gaps=np.zeros_like(rough))
        # Both the 1-px ringing line below and the 1-px detached dark dash above are dropped
        self.assertLess(float(alpha[157, 80:240].max()), 0.05)
        self.assertLess(float(alpha[91, 85:135].max()), 0.05)
        # Main body and touching 3-px twine stay solid
        self.assertGreater(float(alpha[105:145, 80:240].min()), 0.99)
        self.assertGreater(float(alpha[78:93, 159].min()), 0.95)

    def test_what_the_cutout_shows_solid_stays_where_the_ground_has_its_colour(self):
        y, x = np.mgrid[:160, :200]
        boot = (x >= 60) & (x < 140) & (y >= 40) & (y < 120)
        stroke = (y >= 74) & (y < 86)                                   # a dark stroke that a draft put behind the boot
        check = boot & (x >= 80) & (x < 100) & ~stroke                  # a dark check of a shirt that runs on into it
        src = np.full((160, 200, 3), (225, 232, 238), np.uint8)
        after = src.copy()
        after[stroke] = after[check] = (50, 45, 40)
        src[boot] = (120, 90, 60)
        src[boot & stroke] = src[check] = (50, 45, 40)
        dark = boot & (stroke | check)

        def solve(coverage, gaps=None):
            asked = np.zeros(boot.shape, np.uint8)
            with patch.object(layer_matte, "_is_flat_art", lambda *_: True):
                alpha, _ = layer_matte.against(src, after, boot, 2, coverage=coverage, pixel_art=False, gaps=gaps, gaps_out=asked)
            return alpha, asked == 2

        alpha, asked = solve(boot.astype(np.float32))
        self.assertGreater(float(alpha[dark].min()), .99)
        self.assertTrue(asked[dark].all())
        self.assertEqual(len(layer_matte.gap_places(asked)), 1)         # one number, and the answer `drop` opens it
        alpha, _ = solve(boot.astype(np.float32), dark)
        self.assertEqual(float(alpha[dark].max()), 0)
        for clear in (0, .55):                                          # at the outline half a coverage shows nothing solid
            alpha, _ = solve(np.where(dark, clear, boot).astype(np.float32))
            self.assertLess(float(alpha[ndimage.binary_erosion(dark, iterations=2)].max()), .01)

    def test_a_solid_island_in_an_unsure_area_stays_with_a_number(self):
        y, x = np.mgrid[:200, :300]
        box = lambda x0, y0, x1, y1: (x >= x0) & (x < x1) & (y >= y0) & (y < y1)  # noqa: E731
        boot, notch, isle = box(80, 60, 160, 140), box(139, 106, 160, 126), box(144, 111, 152, 119)
        paper = np.full((200, 300, 3), (225, 232, 238), np.uint8)
        src = paper.copy()
        src[boot & ~notch] = (120, 90, 60)

        def solve(coverage):
            asked = np.zeros(boot.shape, np.uint8)
            with patch.object(layer_matte, "_is_flat_art", lambda *_: True):
                alpha, _ = layer_matte.against(src, paper, boot, 2, coverage=coverage.astype(np.float32), pixel_art=False, gaps_out=asked)
            return alpha > .5, asked == 2

        full, asked = solve(np.where(isle, 1., np.where(notch, .55, boot)))
        self.assertTrue(full[isle].all() and asked[isle].all())
        self.assertFalse(full[notch & ~isle].any())
        for value, stays in ((.89, False), (.9, True)):                 # exactly at the limit it is solid
            full, asked = solve(np.where(notch, value, boot))
            self.assertEqual((stays, stays), (bool(full[notch].all()), bool(asked[notch].all())))
            self.assertEqual(stays, bool(full[notch].any()))

    def test_what_the_cutout_shows_for_certain_at_the_rim_stays_in_small_areas_too(self):
        y, x = np.mgrid[:160, :200]
        far, turn = np.hypot(y - 80, x - 100), np.arctan2(y - 80, x - 100)
        after = np.full((160, 200, 3), (240, 222, 190), np.uint8)
        src = after.copy()
        src[far < 50] = (205, 140, 80)
        src[(far >= 40) & (far < 50) & (np.sin(24 * turn) > .3)] = (252, 246, 206)      # lights, nearly as pale as the ground
        src[(far >= 47) & (far < 50)] = (120, 70, 40)                                   # its line, brown and thin
        with patch.object(layer_matte, "_is_flat_art", lambda *_: True):
            alpha, rgb = layer_matte.against(src, after, far < 42, 2, coverage=(far < 50).astype(np.float32), pixel_art=False)
        self.assertGreater(float((alpha > .9)[far < 49.5].mean()), .995)
        self.assertGreater(float((np.abs(rgb.astype(int) - (120, 70, 40)).max(axis=2) < 12)[(far >= 47) & (far < 49.5)].mean()), .97)
        self.assertLess(float(alpha[far >= 52].max()), .01)

    def test_a_dark_doorway_behind_a_block_is_no_drawn_line(self):
        after = np.full((160, 200, 3), (120, 120, 150), np.uint8)
        src = after.copy()
        src[20:90, 100:130] = (12, 8, 24)                                               # the drawing left the doorway out
        src[60:130, 50:115] = (150, 145, 165)
        mask = np.zeros((160, 200), bool)
        mask[60:130, 50:115] = True
        cover = np.zeros((160, 200), np.float32)
        cover[57:133, 47:118] = 1
        with patch.object(layer_matte, "_is_flat_art", lambda *_: True):
            alpha, _ = layer_matte.against(src, after, mask, 2, coverage=cover, pixel_art=False)
        self.assertGreater(float(alpha[62:128, 52:113].min()), .99)
        self.assertLess(float(alpha[40:56, 90:140].max()), .01)
        self.assertLess(float(alpha[62:88, 118:].max()), .01)

    def test_a_soft_passage_within_the_thing_leaves_no_slit(self):
        y, x = np.mgrid[:160, :200]
        face = (x >= 40) & (x < 160) & (y >= 20) & (y < 140)
        src = np.full((160, 200, 3), (225, 232, 238), np.uint8)
        after = src.copy()
        src[face] = (190, 130, 100)
        shade = face & (x >= 90) & (y >= 50) & (y < 110)                # light runs out over ten pixels, then it is dark
        src[shade] = np.clip(np.array((190, 130, 100)) - 14 * np.minimum(x - 89, 10)[..., None], 0, 255)[shade]
        with patch.object(layer_matte, "_is_flat_art", lambda *_: True):
            alpha, _ = layer_matte.against(src, after, face, 2, coverage=face.astype(np.float32), pixel_art=False)
        self.assertGreater(float(alpha[shade].min()), .99)

    def test_shaded_ground_continuing_outside_stays_solid_and_gets_numbered_as_2(self):
        bg = _make_flat_scene(240, 320)
        # Bright grass in `after` everywhere under the cart & wheel
        bg[60:200, 40:280] = (165, 195, 82)
        after = bg.copy()
        # In `source`, a cast shadow darkens the grass both outside and inside the wheel opening
        shaded_grass = (128, 152, 56)
        src = bg.copy()
        src[110:190, 50:270] = shaded_grass
        # Draw a solid cart body + dark wheel ring enclosing a shaded-grass sector (< 10% of body area)
        yy, xx = np.indices((240, 320))
        body = (yy >= 75) & (yy < 135) & (xx >= 70) & (xx < 250)
        dist = np.hypot(xx - 160, yy - 145)
        ring = (dist >= 14) & (dist <= 26)
        fg = np.full_like(bg, (145, 92, 42))
        fg[ring] = (25, 22, 20)
        src = _aa_composite(src, fg, body | ring)
        # Rough mask covers the cart body and whole wheel disc including the shaded-grass interior
        rough = body | (dist <= 28)

        gaps_out = np.zeros(rough.shape, np.uint8)
        alpha, _ = layer_matte.against(src, after, rough, band=2, closed=rough,
                                       gaps=np.zeros_like(rough), gaps_out=gaps_out)
        interior = dist <= 10
        # Shaded-ground opening stays solid and is numbered `2`, never `1`
        self.assertGreater(float(alpha[interior].min()), 0.99)
        self.assertFalse((gaps_out == 1).any())
        self.assertTrue((gaps_out[interior] == 2).all())
        places = layer_matte.gap_places(gaps_out == 2)
        self.assertEqual(len(places), 1)

    def test_border_band_uses_thick_area_colour_not_ringing_and_hard_flat_excludes_aa_flat(self):
        bg = _make_flat_scene(240, 320)
        bg[60:180, 60:260] = (235, 232, 220)
        shape = np.zeros((240, 320), bool)
        shape[90:150, 100:220] = True
        fg_col = np.array([45, 70, 115], dtype=np.uint8)
        fg = np.full_like(bg, fg_col)
        soft = cv2.GaussianBlur(shape.astype(np.float32), (5, 5), 1.1)
        src = np.clip(np.rint(fg * soft[..., None] + bg * (1.0 - soft[..., None])), 0, 255).astype(np.uint8)
        # Inject bright white ringing right on the outer edge and dark ringing on the inner edge
        src[151, 110:210] = (255, 255, 252)
        src[90, 110:210] = (10, 12, 18)
        rough = cv2.dilate(shape.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0

        self.assertTrue(layer_matte._is_flat_art(src, rough))
        self.assertFalse(layer_matte._hard_flat_or_pixel(src, rough))
        alpha, rgb = layer_matte.against(src, bg, rough, band=2, closed=rough, gaps=np.zeros_like(rough))
        # Every visible pixel (alpha > 0.1) in the 2-px border band takes the thick area's colour, never white/black ringing
        vis = alpha > 0.1
        err = np.abs(rgb[vis].astype(np.int16) - fg_col.astype(np.int16)).max(axis=1)
        self.assertLessEqual(int(err.max()), 24)
        # Bright overshoot outside stays transparent
        self.assertLess(float(alpha[151, 115:205].max()), 0.1)

    def test_flat_against_preserves_2px_and_running_1px_real_trim(self):
        # Exact 90-pixel 2-px contrasting trim example (2x45 green trim on red body over tiled ground)
        scene = np.zeros((160, 180, 3), np.uint8)
        for j in range(4):
            for i in range(4):
                scene[j * 40:(j + 1) * 40, i * 45:(i + 1) * 45] = (45 + j * 47, 35 + i * 53, 100 + (i + j) * 15)
        a = scene.copy()
        a[60:100, 65:110] = [180, 51, 77]
        a[58:60, 65:110] = [15, 220, 22]
        m = np.zeros(a.shape[:2], bool)
        m[58:100, 65:110] = True
        self.assertTrue(layer_matte._is_flat_art(a, m))
        soft, c = layer_matte.against(a, scene, m, band=2, pixel_art=False)
        self.assertEqual(int(np.count_nonzero(soft[58:60, 65:110] > 0.5)), 90)
        self.assertEqual(int(np.all(c[58:60, 65:110] == a[58:60, 65:110], axis=-1).sum()), 90)

        # Also a 1-px contrasting trim running along the outline (1x45 = 45 px) stays with its own colour
        a1 = scene.copy()
        a1[60:100, 65:110] = [180, 51, 77]
        a1[59, 65:110] = [15, 220, 22]
        m1 = np.zeros(a1.shape[:2], bool)
        m1[59:100, 65:110] = True
        soft1, c1 = layer_matte.against(a1, scene, m1, band=2, pixel_art=False)
        self.assertEqual(int(np.count_nonzero(soft1[59:60, 65:110] > 0.5)), 45)
        self.assertEqual(int(np.all(c1[59:60, 65:110] == a1[59:60, 65:110], axis=-1).sum()), 45)

    def test_no_inner_slit_between_kept_fringe_and_body_on_bench_edge_profile(self):
        # Reproduce the exact sc_o35_bench row 300 profile (x=831..836):
        # warm cream ground -> pale ringing -> 1-px real blue fringe (~118/255) ->
        # 1-px darker blue inner rim (255/255) -> solid blue bench body (255/255).
        # Edge peeling works strictly outside-inwards: nothing between a kept pixel and the body may go,
        # and no kept outer pixel may sit across a 0-alpha slit from the body.
        bg = _make_flat_scene(160, 180)
        bg[20:140, 30:155] = (236, 206, 156)  # cream ground in source
        aft = bg.copy()
        aft[20:140, 75:155] = (225, 168, 126)  # slightly warmer sand behind beam
        src = bg.copy()
        src[22:30, 40:145] = (35, 117, 195)
        src[30:130, 85:145] = (35, 117, 195)
        src[30:130, 84] = (39, 117, 188)       # x834
        src[30:130, 83] = (48, 105, 152)       # x833: darker blue inner rim — MUST stay solid (255), never 0!
        src[30:130, 82] = (143, 162, 169)      # x832: real blue fringe (~118/255)
        src[90:130, 81] = (230, 216, 187)      # x831: pale ringing outside — goes (0)
        rough = np.zeros((160, 180), bool)
        rough[20:132, 38:147] = True

        self.assertTrue(layer_matte._is_flat_art(src, rough))
        alpha, _ = layer_matte.against(src, aft, rough, band=2, pixel_art=False)
        a_u8 = np.rint(alpha * 255).astype(np.uint8)
        # At row 60 across x=81..85: ground=0, real fringe>80, inner rim=255 (no 0-slit!), body solid.
        row = [int(a_u8[60, x]) for x in range(81, 86)]
        self.assertEqual(row[0], 0, f"outside pixel must be 0, got {row}")
        self.assertGreater(row[1], 80, f"real blue fringe must stay visible (~118), got {row}")
        self.assertEqual(row[2], 255, f"inner rim col 83 must stay solid 255 (no slit), got {row}")
        self.assertGreaterEqual(row[3], 245, f"beam edge col 84 must stay near-solid, got {row}")
        self.assertEqual(row[4], 255, f"beam interior col 85 must be 255, got {row}")
        # Nowhere along rows 32..128 may a 0-alpha slit appear in column 83, and pale ringing at x=81 stays 0.
        self.assertEqual(int((a_u8[32:128, 83] < 250).sum()), 0)
        self.assertEqual(int((a_u8[92:128, 81] > 0).sum()), 0)

    def test_a_drawn_line_aslant_stays_one_line_though_the_mark_leaves_half_of_it_out(self):
        y, x = np.indices((160, 200)).astype(np.float32)
        far = 60 - np.abs(.55 * (x - 100) + (y - 80)) / np.hypot(.55, 1) * 1.6 - np.maximum(np.abs(x - 100) - 40, 0)      # a slanting red band
        far = far / 1.6
        thing, paint = np.clip(far + .5, 0, 1), np.clip(far - 2.4 + .5, 0, 1)
        after = np.full((160, 200, 3), (186, 224, 246), np.uint8)
        body = paint[..., None] * np.array((244, 72, 68)) + (1 - paint[..., None]) * np.array((3, 3, 3))
        picture = np.rint(thing[..., None] * body + (1 - thing[..., None]) * after).astype(np.uint8)
        for inset, cover in ((0, thing), (1.5, thing), (1.5, None)):
            with self.subTest(inset=inset, cutout=cover is not None):
                alpha, rgb = layer_matte.flat_against(picture, after, far > inset, 2, coverage=cover)
                line = (thing >= 1) & (paint <= 0)
                shown = rgb.astype(float) * alpha[..., None] + 255 * (1 - alpha[..., None])
                self.assertGreater((shown[line].max(axis=1) < 60).mean(), .97)      # black, neither red nor open
                self.assertLess(np.count_nonzero(np.abs(alpha - thing) > .35), 60)

    def test_a_soft_step_between_mark_and_line_leaves_no_slit(self):
        from photo_rim import drawn_line

        y, x = np.indices((120, 120))
        far = 40 - np.hypot(y - 60, x - 60)
        after = np.full((120, 120, 3), (172, 214, 233), np.uint8)
        thing, paint = np.clip(far + .5, 0, 1), np.clip(far - 3 + .5, 0, 1)
        body = paint[..., None] * np.array((195, 179, 159)) + (1 - paint[..., None]) * np.array((12, 12, 16))
        picture = np.rint(thing[..., None] * body + (1 - thing[..., None]) * after).astype(np.uint8)
        mark = far > 3.5
        inside, beside = drawn_line(picture, after, mark, 8)
        whole = mark | beside
        np.testing.assert_array_equal(ndimage.binary_fill_holes(whole), whole)
        self.assertGreater((whole & (thing >= 1)).sum() / (thing >= 1).sum(), .99)

    def test_write_removed_mask_subtracts_stays_mask(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td)
            target = np.zeros((32, 32), bool)
            target[4:28, 4:28] = True
            stays = np.zeros((32, 32), bool)
            stays[10:20, 10:20] = True
            remove_shared._write_removed_mask(dest, target_mask=target, stays_mask=stays)
            saved = np.asarray(Image.open(dest / "removed.png").convert("L")) > 128
            self.assertFalse(saved[10:20, 10:20].any())
            self.assertTrue(saved[5:9, 5:9].all())


if __name__ == "__main__":
    unittest.main()
