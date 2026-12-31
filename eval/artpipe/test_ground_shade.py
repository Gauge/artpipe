"""The shade and the reflection of a removed thing leave the ground with it, and nothing else does."""
import json
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "artpipe"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ground_shade  # noqa: E402

H, W = 300, 400


def floor():
    """Planks with a grain: a ground whose pattern the drafts keep."""
    rng = np.random.default_rng(3)
    ground = np.full((H, W, 3), (188, 150, 104), np.float32)
    ground[::40] *= .7
    ground[1::40] *= .7
    return np.clip(ground + rng.normal(0, 2, (H, W, 1)), 0, 255)


def box(x0, y0, x1, y1):
    m = np.zeros((H, W), bool)
    m[y0:y1, x0:x1] = True
    return m


def scene(*, shade=None, mirror=None, others=()):
    """(source, ground, thing): a red crate on the planks with what it throws, and other things that stay."""
    ground = floor()
    for m, colour in others:
        ground[m] = colour
    source, thing = ground.copy(), box(150, 90, 220, 170)
    if shade is not None:
        source[shade] *= .55
    if mirror is not None:
        source[mirror] = .5 * source[mirror] + .5 * np.array((190, 30, 30))
    source[thing] = (190, 30, 30)
    return source.astype(np.uint8), ground, thing


def drafts(ground, n=4, **changes):
    """`n` drafts without the thing, each with a grain of its own; `changes`: {index: function(picture)}."""
    out = []
    for k in range(n):
        p = ground + np.random.default_rng(20 + k).normal(0, 1.5, (H, W, 1))
        if f"d{k}" in changes:
            changes[f"d{k}"](p)
        out.append((np.clip(p, 0, 255).astype(np.uint8), np.ones((H, W), bool)))
    return out


def share(found, place):
    return np.count_nonzero(found & place) / np.count_nonzero(place)


class GoesWithTest(unittest.TestCase):
    def test_a_draft_that_differs_everywhere_gives_the_shade_and_nothing_of_the_wall(self):
        shade = box(216, 130, 300, 170)
        source, ground, thing = scene(shade=shade)
        wall = np.linspace(-9, 9, W)[None, :, None] * np.array((1, -.6, .4))
        gone, _ = ground_shade.goes_with(source, drafts(ground + wall, 1), thing)
        self.assertGreater(share(gone, shade & ~thing), .9)
        self.assertEqual(np.count_nonzero(gone & ~box(200, 115, 315, 185) & ~box(140, 80, 230, 180)), 0)

    def test_a_line_that_runs_on_from_the_shade_is_not_in_it(self):
        shade, line = box(216, 130, 300, 170), box(300, 164, W, 168)
        source, ground, thing = scene(shade=shade | line)
        gone, _ = ground_shade.goes_with(source, drafts(ground), thing)
        self.assertGreater(share(gone, shade & ~thing), .9)
        self.assertLess(share(gone, line & ~box(300, 0, 325, H)), .1)

    def test_a_band_from_edge_to_edge_is_the_tone_of_the_draft(self):
        shade, band = box(216, 130, 300, 240), box(0, 240, W, 290)
        source, ground, thing = scene(shade=shade | band)
        gone, _ = ground_shade.goes_with(source, drafts(ground), thing)
        self.assertGreater(share(gone, shade & ~thing), .85)
        self.assertLess(share(gone, band), .05)

    def test_a_hatched_shade_goes_whole_and_a_rope_beside_it_stays(self):
        shade, rope = box(216, 130, 300, 170), box(60, 120, 154, 132)
        source, ground, thing = scene()
        ground[:] = source[:] = (150, 150, 162)
        source[thing] = (190, 30, 30)
        source[shade] = (70, 70, 76)
        strokes = shade & ((np.arange(H)[:, None] + np.arange(W)[None] // 8) % 6 < 3)
        source[strokes] = (4, 4, 6)
        source[rope] = (196, 172, 112)
        source[rope & ((np.arange(H)[:, None] + np.arange(W)[None]) % 7 < 2)] = (30, 24, 12)
        source[thing] = (190, 30, 30)
        gone, _ = ground_shade.goes_with(source, drafts(ground.astype(np.float32), 2), thing)
        self.assertGreater(share(gone, shade & ~thing), .95)
        self.assertLess(share(gone, rope & ~thing & ~box(140, 0, 160, H)), .05)

    def test_shade_that_hangs_together_with_the_thing_goes(self):
        shade = box(220, 130, 300, 170)
        source, ground, thing = scene(shade=shade)
        gone, unsure = ground_shade.goes_with(source, drafts(ground), thing)
        self.assertGreater(share(gone, shade), .97)
        self.assertLess(np.count_nonzero(gone & ~shade), 650)
        self.assertFalse(unsure.any())
        self.assertFalse((gone & thing).any())

    def test_reflection_below_the_thing_goes(self):
        mirror = box(150, 170, 220, 230)
        source, ground, thing = scene(mirror=mirror)
        gone, _ = ground_shade.goes_with(source, drafts(ground), thing)
        self.assertGreater(share(gone, mirror), .95)
        self.assertLess(np.count_nonzero(gone & ~mirror), 600)

    def test_a_piece_that_half_of_the_drafts_kept_goes_with_the_rest(self):
        shade, end = box(220, 130, 300, 170), box(265, 130, 300, 170)
        source, ground, thing = scene(shade=shade)

        def keeps(p):
            p[end] *= .55
        gone, _ = ground_shade.goes_with(source, drafts(ground, d0=keeps, d1=keeps), thing)
        self.assertGreater(share(gone, shade), .95)

    def test_a_shade_in_solid_ink_with_a_brushed_end_goes_whole(self):
        shade, end = box(216, 130, 330, 170), box(290, 130, 330, 170)
        source, ground, thing = scene(shade=shade)
        source[shade & ~thing] = 1
        source[end & (np.arange(H)[:, None] % 14 == 0)] = ground[end & (np.arange(H)[:, None] % 14 == 0)].astype(np.uint8)

        def keeps(p):
            p[box(300, 130, 330, 170)] = 1
        gone, unsure = ground_shade.goes_with(source, drafts(ground, d0=keeps, d1=keeps), thing)
        self.assertGreater(share(gone & ~unsure, shade & ~thing), .95)

    def test_a_shade_does_not_end_where_a_tight_draft_ends(self):
        shade, end = box(220, 130, 300, 170), box(265, 130, 300, 170)
        source, ground, thing = scene(shade=shade)

        def keeps(p):
            p[end] *= .55
        rows = drafts(ground, 6, d0=keeps, d1=keeps)
        rows[4:] = [(p, box(0, 0, 265, H)) for p, _ in rows[4:]]
        gone, _ = ground_shade.goes_with(source, rows, thing)
        self.assertGreater(share(gone, shade), .95)

    def test_a_neighbour_that_the_drafts_lost_is_no_shade(self):
        other = box(222, 90, 290, 170)
        source, ground, thing = scene()
        source[other] = (40, 120, 60)
        source[100:160:12, 222:290] = (230, 230, 40)
        gone, _ = ground_shade.goes_with(source, drafts(ground), thing)
        self.assertLess(share(gone, other), .05)

    def test_a_wall_painted_a_little_lighter_stays(self):
        source, ground, thing = scene()

        def lighter(p):
            p[:140] += 9
        gone, _ = ground_shade.goes_with(source, drafts(ground, d0=lighter, d1=lighter, d2=lighter, d3=lighter), thing)
        self.assertLess(np.count_nonzero(gone), 800)

    def test_what_one_draft_invents_stays_out(self):
        shade = box(220, 130, 300, 170)
        source, ground, thing = scene(shade=shade)
        new = box(40, 200, 110, 260)

        def invents(p):
            p[new] = (240, 240, 250)
        gone, _ = ground_shade.goes_with(source, drafts(ground, d2=invents), thing)
        self.assertEqual(np.count_nonzero(gone & new), 0)

    def test_shade_that_runs_up_to_another_thing_is_unsure(self):
        shade, other = box(220, 130, 300, 170), box(300, 100, 350, 180)
        source, ground, thing = scene(shade=shade, others=[(other, (40, 120, 60))])
        gone, unsure = ground_shade.goes_with(source, drafts(ground), thing, other)
        self.assertGreater(share(unsure, shade), .9)
        self.assertFalse((gone & other).any())
        self.assertFalse((unsure & ~gone).any())

    def test_two_of_three_drafts_are_enough_and_two_of_four_are_not(self):
        shade = box(220, 130, 300, 170)
        source, ground, thing = scene(shade=shade)

        def keeps(p):
            p[shade] *= .55
        gone, unsure = ground_shade.goes_with(source, drafts(ground, 3, d1=keeps), thing)
        self.assertGreater(share(gone & ~unsure, shade), .95)
        gone, _ = ground_shade.goes_with(source, drafts(ground, 4, d1=keeps, d2=keeps), thing)
        self.assertLess(share(gone, shade), .05)

    def test_a_single_draft_takes_only_shade_that_the_source_shows(self):
        shade, mirror, new = box(220, 130, 300, 170), box(150, 170, 220, 230), box(90, 100, 150, 160)
        source, ground, thing = scene(shade=shade)
        gone, unsure = ground_shade.goes_with(source, drafts(ground, 1), thing)
        self.assertGreater(share(gone & ~unsure, shade), .95)

        def invents(p):
            p[new] = np.clip(p[new] * 1.4, 0, 255)
        source, ground, thing = scene(mirror=mirror)
        gone, unsure = ground_shade.goes_with(source, drafts(ground, 1, d0=invents), thing)
        self.assertLess(share(gone & ~unsure, new), .05)
        self.assertLess(share(gone & ~unsure, mirror), .05)
        self.assertGreater(share(unsure, mirror), .9)

    def test_a_dark_thing_with_an_outline_of_its_own_is_unsure(self):
        other = box(222, 100, 280, 160)
        source, ground, thing = scene()
        source[other] = ground[other] * .45
        inner = box(224, 102, 278, 158)
        source[other & ~inner] = 8
        gone, unsure = ground_shade.goes_with(source, drafts(ground), thing)
        self.assertLess(share(gone & ~unsure, other), .05)

    def test_the_mirror_image_goes_and_the_shade_of_a_neighbour_it_runs_into_is_unsure(self):
        mirror, fall, other = box(150, 170, 220, 230), box(215, 180, 330, 215), box(330, 120, 380, 215)
        source, ground, thing = scene(mirror=mirror, others=[(other, (40, 120, 60))])
        source[fall] = source[fall] * .5
        gone, unsure = ground_shade.goes_with(source, drafts(ground), thing, other)
        self.assertGreater(share(gone & ~unsure, mirror), .9)
        self.assertGreater(share(unsure, fall & ~box(140, 0, 226, H)), .9)

    def test_a_shade_longer_than_its_thing_is_plain_and_goes(self):
        shade = box(220, 100, 390, 168)
        source, ground, thing = scene(shade=shade)
        gone, unsure = ground_shade.goes_with(source, drafts(ground), thing)
        self.assertGreater(np.count_nonzero(shade), 1.5 * np.count_nonzero(thing))
        self.assertGreater(share(gone, shade), .95)
        self.assertFalse(unsure.any())

    def test_a_shade_that_only_ends_at_another_thing_goes(self):
        shade, other = box(219, 100, 300, 168), box(300, 150, 340, 250)
        source, ground, thing = scene(shade=shade, others=[(other, (40, 120, 60))])
        gone, unsure = ground_shade.goes_with(source, drafts(ground), thing, other)
        self.assertGreater(share(gone, shade & ~thing), .95)
        self.assertFalse(unsure.any())

    def test_on_a_standing_thing_and_beside_it_nothing_is_sure(self):
        shade, vase, table = box(216, 130, 300, 170), box(230, 60, 300, 130), box(100, 80, 360, 260)
        for standing in ((table,), (vase, table), (vase,)):
            source, ground, thing = scene(shade=shade, others=[(vase, (40, 120, 60))] if len(standing) > 1 else [])
            gone, unsure = ground_shade.goes_with(source, drafts(ground), thing, standing=standing)
            self.assertGreater(share(gone, shade & ~thing), .9)
            self.assertGreater(share(unsure, shade & ~thing), .9)
        # The drafts took a dark thing that stays, and the shade beside it goes on for itself.
        fall = box(220, 155, 340, 172)
        source, ground, thing = scene(shade=fall)
        source[box(220, 95, 262, 172)] = ground[box(220, 95, 262, 172)] * .4
        gone, unsure = ground_shade.goes_with(source, drafts(ground), thing, standing=[box(220, 95, 262, 172)])
        self.assertEqual(share(gone & ~unsure, box(220, 95, 262, 172)), 0)

    def test_a_dark_thing_with_an_outline_below_a_mirror_image_is_a_question(self):
        mirror, other = box(150, 170, 220, 260), box(165, 190, 205, 225)
        source, ground, thing = scene(mirror=mirror)
        source[other], source[box(167, 192, 203, 223)] = 0, (60, 60, 64)
        gone, unsure = ground_shade.goes_with(source, drafts(ground), thing)
        self.assertGreater(share(unsure, other), .9)
        self.assertGreater(share(gone & ~unsure, mirror & ~box(155, 180, 215, 235)), .9)

    def test_a_thing_inside_a_shade_or_across_a_mirror_image_is_a_question(self):
        for scene_, spot, colour in ((dict(shade=box(220, 155, 340, 172)), box(260, 157, 275, 170), (22, 25, 27)),
                                     (dict(mirror=box(150, 170, 220, 260)), box(153, 210, 187, 225), (156, 61, 59))):
            source, ground, thing = scene(**scene_)
            source[spot] = colour
            gone, unsure = ground_shade.goes_with(source, drafts(ground), thing)
            self.assertEqual(share(gone & ~unsure, spot), 0)
            around = next(iter(scene_.values())) & ~thing & ~ndimage.binary_dilation(spot, iterations=6)
            self.assertGreater(share(gone & ~unsure, around), .95)

    def test_a_foot_that_the_outline_missed_goes_with_its_thing(self):
        source, ground, thing = scene(shade=box(219, 150, 262, 170))
        foot = box(219, 145, 235, 170) & ~thing
        source[foot] = (30, 25, 20)
        gone, unsure = ground_shade.goes_with(source, drafts(ground), thing)
        self.assertGreater(share(gone & ~unsure, foot), .95)

    def test_a_large_picture_of_cells_gets_whole_cells(self):
        ny, nx, cell = 255, 273, 4                          # larger than the copy that is measured
        ground = np.full((ny, nx, 3), (150, 170, 120), np.uint8)
        thing, shade = np.zeros((2, ny, nx), bool)
        thing[65:110, 75:96] = shade[101:130, 96:156] = True
        source = ground.copy()
        source[thing], source[shade] = (200, 40, 40), ground[shade] * .55
        source, ground, thing, shade = (m.repeat(cell, 0).repeat(cell, 1) for m in (source, ground, thing, shade))
        for shift in ((0, 0), (1, 2)):
            source_, ground_, thing_ = (np.roll(m, shift, (0, 1)) for m in (source, ground, thing))
            gone, _ = ground_shade.goes_with(source_, [(ground_, np.ones_like(thing_))] * 3, thing_, pixel_art={"grid_size": cell, "grid_offset": shift[::-1]})
            pair, _ = ground_shade.goes_with(source_, [(ground_, np.ones_like(thing_))] * 3, thing_, pixel_art={"grid_size": cell, "cell": [4., 4.], "grid_offset": shift[::-1]})
            np.testing.assert_array_equal(gone, pair)
            cells = np.roll(gone, (-shift[0], -shift[1]), (0, 1)).reshape(ny, cell, nx, cell).sum(axis=(1, 3))
            self.assertTrue(np.isin(cells, (0, cell ** 2)).all())
            self.assertGreater(share(np.roll(gone, (-shift[0], -shift[1]), (0, 1)), shade), .99)

    def test_pixel_art_takes_whole_cells_or_none(self):
        thing, shade = np.zeros((128, 128), bool), np.zeros((128, 128), bool)
        thing[40:80, 40:64] = shade[64:80, 64:96] = True
        ground = np.full((128, 128, 3), (150, 170, 120), np.uint8)
        source = ground.copy()
        source[shade], source[80:84, 64:96], source[thing] = ground[shade] * .6, ground[0, 0] - 15, (200, 40, 40)
        gone, _ = ground_shade.goes_with(source, [(ground, np.ones((128, 128), bool))] * 3, thing, pixel_art={"cell": 4, "grid_size": 4})
        cells = gone.reshape(32, 4, 32, 4).sum(axis=(1, 3))
        self.assertTrue(np.isin(cells, (0, 16)).all())
        self.assertTrue(gone[shade].all())

    def test_a_cell_with_a_thin_line_of_another_thing_is_asked_whole(self):
        for size in (1, 8):                                 # as it is measured, and larger than that copy
            n = 160 * size
            ground = np.full((n, n, 3), (150, 170, 120), np.uint8)
            thing, shade = np.zeros((2, n, n), bool)
            thing[48 * size:120 * size, 40 * size:64 * size] = shade[60 * size:108 * size, 64 * size:96 * size] = True
            source = ground.copy()
            source[thing], source[shade] = (200, 40, 40), (89, 100, 72)
            cell = 4 * size
            lines = shade & np.isin(np.arange(n), [(17 + i) * cell + i % 2 for i in range(4)])[None, :]
            for how in ({"standing": [lines]}, {"stays": lines}):
                gone, unsure = ground_shade.goes_with(source, [(ground, np.ones_like(thing))] * 3, thing, pixel_art={"grid_size": cell}, **how)
                cells = lambda m: m.reshape(40, cell, 40, cell).any(axis=(1, 3)).repeat(cell, 0).repeat(cell, 1)  # noqa: E731
                asked = cells(lines)
                self.assertFalse((gone & ~unsure & asked).any())
                np.testing.assert_array_equal(unsure, gone & cells(unsure))      # no cell is half asked, half taken
                if "standing" in how:
                    self.assertTrue(unsure[asked].all())
                    self.assertTrue(gone[shade].all())
                    if size == 1:
                        self.assertTrue((gone & ~unsure)[shade & ~asked].all())

    def test_dark_sides_of_the_things_own_mirror_image_go_with_it(self):
        ground = np.full((256, 320, 3), (190, 170, 140), np.float32)
        thing, image, stripe = (np.zeros((256, 320), bool) for _ in range(3))
        thing[40:130, 130:180] = image[130:215, 130:180] = stripe[:, 146:180] = True
        source = ground.copy()
        source[thing] = (70, 5, 25)
        source[thing & stripe] = (170, 40, 60)
        source[image] = .3 * ground[image] + .7 * source[40:130, 130:180][::-1][:85].reshape(-1, 3)
        gone, unsure = ground_shade.goes_with(source.astype(np.uint8), [(ground.astype(np.uint8), np.ones((256, 320), bool))] * 3, thing)
        self.assertGreater((gone & ~unsure & image).sum(), .95 * image.sum())

    def test_a_shade_under_a_faint_mirror_image_is_never_cut(self):
        shade, mirror = box(130, 165, 330, 230), box(150, 170, 220, 230)
        source, ground, thing = scene(shade=shade)
        source[mirror & ~thing] = np.clip(source[mirror & ~thing] + np.array((8, 0, 0)), 0, 255)
        gone, unsure = ground_shade.goes_with(source, drafts(ground), thing, box(330, 150, 390, 240))
        whole = shade & ~thing
        self.assertGreater(share(gone, whole), .9)
        self.assertTrue(share(unsure, whole) < .05 or share(unsure, whole) > .85)

    def test_a_dark_thing_that_the_drafts_took_is_a_question(self):
        dog, belly = box(216, 110, 320, 172), box(240, 140, 300, 172)
        source, ground, thing = scene()
        source[dog] = (30, 45, 80)
        source[belly] = (236, 236, 230)
        source[box(216, 118, 320, 124)] = (200, 40, 40)
        gone, unsure = ground_shade.goes_with(source, drafts(ground), thing)
        self.assertLess(share(gone & ~unsure, dog & ~thing), .05)

    def test_a_shade_that_the_drafts_cut_out_of_a_larger_one_is_a_question(self):
        shade, theirs = box(100, 160, 390, 200), box(290, 160, 390, 200)
        source, ground, thing = scene(shade=shade)

        def keeps(p):
            p[theirs] *= .55
        gone, unsure = ground_shade.goes_with(source, drafts(ground, d0=keeps, d1=keeps, d2=keeps, d3=keeps), thing)
        mine = shade & ~theirs & ~thing
        self.assertGreater(share(unsure, mine), .9)
        self.assertLess(share(gone & ~unsure, shade), .05)

    def test_pieces_of_one_shade_have_one_number(self):
        rows = ground_shade.numbered(box(220, 130, 260, 170) | box(264, 130, 300, 170) | box(20, 20, 60, 60), box(0, 0, 0, 0))
        self.assertEqual([(row["id"], row["pixels"]) for row in rows], [("S1", 3040), ("S2", 1600)])

    def test_a_narrow_dark_pillar_with_lines_of_its_own_is_a_question(self):
        y, x = np.mgrid[:160, :224]
        ground = np.full((160, 224, 3), (150, 190, 215), np.uint8)
        pillar, crate = (abs(x - 100) < 14) & (y < 125), (abs(x - 132) < 17) & (abs(y - 108) < 17)
        source = ground.copy()
        source[pillar] = (84, 104, 108)
        source[pillar & ((y % 25 < 3) | (abs(x - 100) > 11))] = (24, 26, 34)
        source[crate] = (130, 90, 50)
        gone, unsure = ground_shade.goes_with(source, [(ground, np.ones((160, 224), bool))] * 2, crate)
        self.assertEqual(np.count_nonzero(gone & ~unsure & pillar), 0)

    def test_grey_pictures(self):
        shade = box(220, 130, 300, 170)
        source, ground, thing = scene(shade=shade)
        gone, _ = ground_shade.goes_with(source[..., 0], [(d[..., 0], seen) for d, seen in drafts(ground)], thing)
        self.assertGreater(share(gone, shade), .95)

    def test_nothing_thrown_nothing_goes(self):
        source, ground, thing = scene()
        gone, unsure = ground_shade.goes_with(source, drafts(ground), thing)
        self.assertLess(np.count_nonzero(gone), 1)
        self.assertFalse(unsure.any())

    def test_boxed_shadow_evidence_keeps_whole_picture_limits(self):
        import cv2

        for seed, expected_gone in ((107, 7853), (112, 7707)):
            rng = np.random.default_rng(seed)
            w, h = 960, 640
            base = np.array(rng.integers(150, 225, 3))
            bg = np.clip(base + rng.integers(-3, 4, (h, w, 1)), 0, 255)
            th = np.zeros((h, w), bool)
            th[250:400, 400:470] = True
            m = np.zeros((h, w), np.uint8)
            cv2.ellipse(m, (500, 400), (90, 28), 0, 0, 360, 1, -1)
            main = m > 0
            hh = int(rng.integers(9, 18))
            good = int(rng.integers(12, 30))
            far = int(good * rng.uniform(1.2, 2.2))
            end = np.zeros((h, w), bool)
            end[400 - hh:400 + hh, 591:590 + good + far] = True
            thing2 = end.copy()
            thing2[:, :590 + good] = False
            src = bg.astype(float).copy()
            src[main | end] *= rng.uniform(.6, .8)
            src[thing2] = (
                np.array([(120, 50, 60), (40, 90, 60), (60, 60, 130)][seed % 3])
                + rng.integers(-2, 3, (int(thing2.sum()), 1))
            )
            gap = np.zeros((h, w), bool)
            gap[:, 588:591] = True
            src[gap] = bg[gap]
            src[th] = (60, 70, 150)
            s8 = src.clip(0, 255).astype(np.uint8)
            pair = []
            for d in range(2):
                dr = np.clip(bg + rng.integers(-2, 3, (h, w, 1)), 0, 255).astype(float)
                if d:
                    dr[end & ~main] = src[end & ~main]
                pair.append((dr.astype(np.uint8), np.ones((h, w), bool)))
            with self.subTest(seed=seed):
                gone, _ = ground_shade.goes_with(s8, pair, th)
                self.assertEqual(int(gone.sum()), expected_gone)


class JoinTest(unittest.TestCase):
    """The join takes what is sure, names the rest, and one word of the caller changes either."""

    def joined(self, folder, stays=None, *, crop=None, shade=None, others=()):
        import layer_fill_shared as lfs
        from PIL import Image

        source, ground, thing = scene(shade=shade, others=others)
        folder = Path(folder)
        (folder / "candidates").mkdir(parents=True)
        for k, (d, _) in enumerate(drafts(ground, 2), 1):
            x0, y0, x1, y1 = crop or (0, 0, W, H)
            Image.fromarray(d[y0:y1, x0:x1]).save(folder / "candidates" / f"{'tight' if crop else 'whole'}_{k}-raw.png")
        Image.fromarray(source).save(folder / "source.png")
        Image.fromarray(thing).save(folder / "thing_mask.png")
        (folder / "removal.json").write_text(json.dumps({"crop_box": crop} if crop else {}))
        return source, ground, thing, lfs.rejoin_behind(folder, stays=stays, stage=folder / "one", unattended=True, confirmed_remove=True)

    def test_unsure_shade_stays_and_a_word_takes_it_or_keeps_the_rest(self):
        import tempfile

        import layer_fill_shared as lfs
        shade, other = box(220, 130, 300, 170), box(300, 100, 350, 180)
        inside = box(235, 135, 285, 165)

        def step(result):
            return np.abs(np.asarray(result["image"])[..., :3].astype(int) - source).max(axis=2)[inside].mean()
        with tempfile.TemporaryDirectory() as folder:
            source, _, _, first = self.joined(folder + "/a", [{"name": "can", "mask": other}], shade=shade, others=[(other, (40, 120, 60))])
            self.assertEqual([(p["mark"], p["goes"], p.get("answer")) for p in first["places"] if p["mark"][0] == "S"][:1], [("S1", False, None)])
            self.assertLess(step(first), 2)
            taken = lfs.rejoin_behind(first, stage=folder + "/two", unattended=True, confirmed_remove=True, answers={"S1": "goes"})
            self.assertGreater(step(taken), 40)
            self.assertEqual([(p["mark"], p["answer"]) for p in taken["places"] if p["mark"] == "S1"], [("S1", "goes")])
            again = lfs.rejoin_behind(taken, stage=folder + "/three", unattended=True, confirmed_remove=True)
            self.assertGreater(step(again), 40)        # the word holds
            with self.assertRaisesRegex(ValueError, "has no S9"):
                lfs.rejoin_behind(first, stage=folder + "/four", unattended=True, confirmed_remove=True, answers={"S9": "stays"})
            source, _, _, first = self.joined(folder + "/b", shade=shade)
            self.assertGreater(step(first), 40)
            kept = lfs.rejoin_behind(first, stage=folder + "/five", unattended=True, confirmed_remove=True, answers={"S1": "stays"})
            self.assertLess(step(kept), 2)
            turned = lfs.rejoin_behind(kept, stage=folder + "/six", unattended=True, confirmed_remove=True, answers={"S1": "goes"})
            np.testing.assert_array_equal(turned["image"], lfs.rejoin_behind(first, stage=folder + "/seven", unattended=True, confirmed_remove=True, answers={"S1": "goes"})["image"])

    def test_where_the_drafts_differ_the_place_comes_from_the_chosen_draft_and_never_from_the_source(self):
        import tempfile

        import layer_fill_shared as lfs
        from PIL import Image

        shade, foot = box(219, 150, 262, 170), box(219, 150, 235, 170)
        stone = np.broadcast_to(np.array((110, 155, 195), np.float32), (H, W, 3))
        with tempfile.TemporaryDirectory() as folder:
            source, ground, thing = scene(shade=shade)
            source[foot] = (30, 25, 20)                    # of the thing, and nobody outlined it
            place = Path(folder) / "a"
            (place / "candidates").mkdir(parents=True)
            for k, (d, _) in enumerate(drafts(ground, 4), 1):
                Image.fromarray(d if k < 4 else np.where(box(130, 60, 300, 200)[..., None], stone, d).astype(np.uint8)).save(place / "candidates" / f"whole_{k}-raw.png")
            Image.fromarray(source).save(place / "source.png")
            Image.fromarray(thing).save(place / "thing_mask.png")
            (place / "removal.json").write_text("{}")
            result = lfs.rejoin_behind(place, stage=place / "one", unattended=True, confirmed_remove=True)
            if asked := {row["mark"]: "goes" for row in result.get("places") or () if row["mark"][0] == "S"}:
                result = lfs.rejoin_behind(result, stage=place / "two", unattended=True, confirmed_remove=True, answers=asked)
            for c in result["candidates"]:
                seen = np.asarray(lfs.pick_candidate(result, c["id"], source=source)["image"])[..., :3].astype(int)
                self.assertGreater(np.abs(seen - source).max(axis=2)[foot].mean(), 60, c["id"])

    def test_shade_apart_from_its_thing_stays_until_goes_too_names_its_box(self):
        import tempfile

        import layer_fill_shared as lfs
        shade = box(160, 220, 240, 250)                # it hangs in the air, or jumps
        with tempfile.TemporaryDirectory() as folder:
            source, _, _, first = self.joined(folder + "/a", shade=shade)

            def step(result):
                return np.abs(np.asarray(result["image"])[..., :3].astype(int) - source).max(axis=2)[box(170, 226, 230, 244)].mean()
            self.assertLess(step(first), 2)
            taken = lfs.rejoin_behind(first, stage=folder + "/two", unattended=True, confirmed_remove=True,
                                      goes_too=[{"name": "its shade", "box": [152, 212, 248, 258], "box_mode": "box"}])
            self.assertGreater(step(taken), 40)

    def test_a_tight_draft_need_not_cover_a_long_shade_and_says_that_it_ends_there(self):
        import tempfile

        with tempfile.TemporaryDirectory() as folder:
            joints = np.zeros((H, W), bool)             # sideways hold for the alignment
            joints[:, 20::47] = True
            *_, result = self.joined(folder + "/a", crop=[90, 40, 280, 230], shade=box(216, 130, 330, 170), others=[(joints, (120, 90, 60))])
        self.assertTrue(result["candidates"])
        for c in result["candidates"]:
            self.assertTrue(c["composite"]["draft_covers_request"], c["notes"])
            self.assertIn("the shade of the thing runs on beyond this draft", c["notes"])

    def test_names_of_shade_are_no_words_for_a_finder(self):
        import remove_shared

        step = {"rejoin": "x", "stays": ["S1", "cup"], "goes_too": ["s2"]}
        self.assertEqual(remove_shared._place_answers(step), ({"rejoin": "x", "stays": ["cup"]}, {"S1": "stays", "S2": "goes"}, {}))
        with self.assertRaisesRegex(ValueError, "S1 is a number of a removal sheet"):
            remove_shared._place_answers({"stays": ["S1"]})


class RoundsTest(unittest.TestCase):
    """Layers made from drafts: what a thing threw is gone from the ground, and nothing of it flies along."""

    def moved(self, source, rows, order, drawn, shifts):
        """(largest difference at rest, picture with the things moved) as uint8."""
        import tempfile

        import layer_move
        import layer_rounds
        from test_layer_rounds import Model

        h, w = source.shape[:2]
        rows = [{"name": name, "word": name, "role": role, "mask": m} for name, role, m in rows]
        tree = {"size": [w, h], "orders": order,
                "parts": [{"name": r["name"], "parent": None, "role": r["role"], "say": r["word"], "on": None} for r in rows]}
        cut = lambda crops: [((c[..., 2] > c[..., 0] + 30) | (c[..., 0] > 1.9 * c[..., 1])).astype(np.float32) for c in crops]  # noqa: E731
        with tempfile.TemporaryDirectory() as folder:
            layers, _ = layer_rounds.run(source, rows, tree, runner=Model(folder, drawn), cut=cut)
            layers.save(Path(folder) / "set")
            stack = layer_move.read(Path(folder) / "set" / "layerset.json")
            seen = stack.stack({}, [0, 0, w, h], shift={stack.top(n): v for n, v in shifts.items()})
        rest = np.abs(np.asarray(layers.composite())[..., :3].astype(int) - source).max()
        return rest, np.rint(np.clip(seen[..., :3], 0, 1) * 255).astype(int)

    def test_a_long_reflection_is_one_piece_and_does_not_fly_along(self):
        from test_layer_rounds import H, W, thing

        y, x = np.mgrid[:H, :W]
        water = np.dstack([60 + 8 * np.sin(y / 5), 110 + 10 * np.sin(y / 5 + x / 40), 120 + 12 * np.sin(y / 5)])
        water = np.clip(water + np.random.default_rng(2).normal(0, 2, (H, W, 1)), 0, 255).astype(np.uint8)
        post, mirror = np.zeros((2, H, W), bool)
        post[40:130, 190:250] = mirror[130:215, 190:250] = True
        source = water.copy()
        source[mirror] = (.45 * source[mirror] + .55 * np.array((200, 60, 40))).astype(np.uint8)
        source = thing(source, post, (200, 60, 40))
        rest, seen = self.moved(source, [("water", "scene", ~post), ("post", "object", post)], [], [water], {"post": (-150, 0)})
        off = np.abs(seen - water).max(axis=2)
        self.assertEqual(rest, 0)
        self.assertLess(off[mirror].mean(), 4)
        self.assertLess(off[133:215, 30:110].mean(), 2)

    def test_the_draft_of_the_first_round_brings_no_shade_back_that_the_second_cleaned(self):
        from test_layer_rounds import H, W, thing, wall

        clean = wall("brick")
        a, b, fall_a, fall_b = np.zeros((4, H, W), bool)
        a[60:150, 120:170] = b[90:170, 150:210] = fall_a[150:185, 120:300] = fall_b[140:175, 180:330] = True
        fall_b &= ~b
        first = clean.astype(float)
        first[fall_b] *= .55
        source = first.copy()
        source[fall_a & ~fall_b] *= .55
        first = thing(first.astype(np.uint8), b, (70, 110, 190))
        source = thing(thing(source.astype(np.uint8), b, (70, 110, 190)), a, (200, 70, 60))
        rest, seen = self.moved(source, [("wall", "scene", ~(a | b)), ("post_b", "object", b & ~a), ("post_a", "object", a)],
                                [{"front": "post_a", "behind": "post_b", "by": "caller"}], [first, clean], {"post_a": (0, -40), "post_b": (0, -60)})
        self.assertEqual(rest, 0)
        self.assertLess(np.abs(seen - clean).max(axis=2)[(fall_a | fall_b) & ~a & ~b].mean(), 8)


    def test_a_ground_painted_again_and_again_keeps_one_correction_and_names_it(self):
        import tempfile

        import layer_rounds
        from test_layer_rounds import Model, coloured, scene

        first, second, ground, rows, tree, _, _ = scene()
        with tempfile.TemporaryDirectory() as folder:
            layers, tree = layer_rounds.run(first, rows, tree, runner=Model(folder, [second, ground]), cut=coloured)
            for k in range(3):
                drawn = np.clip(ground.astype(int) + 14 * (k + 1), 0, 255).astype(np.uint8)
                changed = set()
                layers, tree = layer_rounds.redo(layers, tree, [{"name": "wall"}], runner=Model(folder, [drawn]), changed=changed)
                rest = [n for n in layers.names() if "_draft_rest" in n]
                self.assertEqual(len(rest), len({n.split("_draft_rest")[0] for n in rest}), rest)
                self.assertLessEqual(set(rest), changed)        # an even tone needs none; test_a_second_redo has one that does
                self.assertEqual(np.abs(np.asarray(layers.composite())[..., :3].astype(int) - first).max(), 0)


class HiddenTest(unittest.TestCase):
    """`layer_paint.hidden`: a thing among others that stay."""

    def hidden(self, source, ground, thing, **given):
        import tempfile

        import layer_paint
        from test_layer_rounds import Model
        with tempfile.TemporaryDirectory() as folder:
            ask = [{"id": "chair", "name": "chair", "mask": thing, "belongs": (), "behind": "the floor", "take": None}]
            return layer_paint.hidden(source, ask, runner=Model(folder, [np.clip(ground, 0, 255).astype(np.uint8)]), **given)

    def test_a_wall_that_the_shadow_reaches_and_a_thing_at_its_end_leave_it_sure(self):
        shade, wall, crate = box(219, 130, 300, 168), box(0, 0, W, 134), box(300, 120, 350, 180)
        for given, others in (({"stay": [wall]}, []), ({"casters": [crate]}, [(crate, (40, 120, 60))])):
            source, ground, thing = scene(shade=shade, others=others)
            out, record = self.hidden(source, ground, thing, **given)
            fell = shade & ~wall & ~thing & ~box(296, 0, W, H)
            self.assertLess(np.abs(out[fell].astype(float) - ground[fell]).mean(), 12, given.keys())

    def test_a_dark_corner_of_a_thing_that_stays_is_left_and_asked(self):
        sofa, corner = box(200, 60, 380, 240), box(200, 60, 260, 200)
        source, ground, thing = scene(others=[(sofa, (150, 90, 80))])
        ground_ = ground.copy()
        source[corner & ~thing] = np.array((150, 90, 80)) * .5
        out, record = self.hidden(source, ground_, thing, stay=[sofa])
        well = corner & ~thing & ~box(140, 80, 232, 180)
        self.assertLess(np.abs(out[well].astype(int) - source[well]).max(), 3)
        self.assertTrue([o for t in [record] for o in t.get("open", ()) if o["check"] == "shade"], record.get("open"))


class PickTest(unittest.TestCase):
    def test_of_equal_drafts_the_one_that_shows_less_of_the_outline_is_taken(self):
        import layer_fill_shared as lfs

        def draft(name, mode, outline, notes=()):
            return {"id": name, "mode": mode, "notes": list(notes), "composite": {"fits": True}, "findings": {"leftover": {"outline": outline}}}

        seen, clean = draft("whole_1", "whole", .16), draft("tight_1", "tight", .09)
        self.assertIs(lfs.unattended_decision([seen, clean])["chosen"], clean)
        close = draft("whole_1", "whole", .12)
        self.assertIs(lfs.unattended_decision([close, clean])["chosen"], close)
        self.assertIs(lfs.unattended_decision([seen, draft("tight_1", "tight", .02, ["visible_band"])])["chosen"], seen)


if __name__ == "__main__":
    unittest.main()
