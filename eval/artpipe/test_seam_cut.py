"""Unit tests for the shared seam finder (`seam_cut.py`) wired into both `draft_join` and `whole_thing`."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import draft_join  # noqa: E402
import layer_cleanup  # noqa: E402
import layer_rounds  # noqa: E402
import layer_work  # noqa: E402
import layerset  # noqa: E402
import seam_cut  # noqa: E402


class TestSeamCut(unittest.TestCase):
    def test_a_draft_lies_on_the_source_only_when_edges_of_both_directions_do_and_an_even_tint_is_no_shift(self):
        source = np.full((80, 100, 3), (220, 215, 205), np.uint8)
        source[10:70, 10:90] = (90, 60, 40)
        stays = np.ones((80, 100), bool)
        tinted = (source.astype(np.int16) + [6, -5, -8]).astype(np.uint8)
        for name, draft, lies in (("same", source, True), ("tinted", tinted, True), ("2 px right", np.roll(source, 2, 1), False),
                                  ("2 px down", np.roll(source, 2, 0), False), ("tinted and 2 px right", np.roll(tinted, 2, 1), False)):
            with self.subTest(name):
                self.assertEqual(seam_cut._lies_on(source, draft, stays), lies)

    def test_a_draft_that_differs_everywhere_keeps_the_source_away_from_the_cover(self):
        y, x = np.mgrid[:240, :320]
        source = np.repeat((180 + 6 * np.sin(x / 9) + 5 * np.cos(y / 7))[..., None], 3, 2).astype(np.uint8)
        cover = np.zeros((240, 320), bool)
        cover[90:150, 130:190] = True
        draft = np.clip(source.astype(np.int16) + (3 * np.sin(x / 23) + 4)[..., None].astype(np.int16), 0, 255).astype(np.uint8)
        far = np.hypot(np.maximum(abs(x - 160) - 30, 0), np.maximum(abs(y - 120) - 30, 0)) > 60
        source[cover] = (40, 30, 160)
        fresh = seam_cut.find_seam(source, draft, cover, mode="under", joined=True)["take_draft"]
        self.assertFalse((fresh & far).any())

    def test_a_brought_picture_that_lies_on_the_source_is_not_bent_beside_what_it_draws_new(self):
        import unittest.mock

        y, x = np.mgrid[:120, :160]
        ground = np.dstack([90 + x // 2, 140 + y // 2, 120 + ((x // 9 + y // 7) % 2) * 40]).astype(np.uint8)
        thing = ground.copy()
        thing[30:90, 40:120] = (190, 120, 60)
        cover = np.zeros(ground.shape[:2], bool)
        cover[50:75, 95:135] = True
        source, draft = thing.copy(), thing.copy()
        source[cover] = (30, 30, 40)
        draft[55:70, 120:130] = (190, 120, 60)              # a new tip under the cover
        for name, brought, moved in (("as it lies", draft, 0), ("shifted", np.roll(draft, 2, 1), 1)):
            with self.subTest(name), unittest.mock.patch.object(draft_join, "_register_join", wraps=draft_join._register_join) as register:
                found = seam_cut.find_seam(source, brought, cover)
                self.assertEqual(register.call_count, moved)
                if not moved:
                    np.testing.assert_array_equal(found["out_rgb"][cover], draft[cover])

    def test_precise_seam_distance_uses_the_same_destination_alignment(self):
        from unittest.mock import patch

        mask = np.zeros((293, 512), bool)
        mask[30:42, 53:66] = True
        mask[170:260, 360:510] = True
        initial_ipp = cv2.ipp.useIPP()
        with patch.object(cv2, "distanceTransform", wraps=cv2.distanceTransform) as transform:
            first = seam_cut.precise_distance(mask)
            second = draft_join._distance_from(mask)
        for call in transform.call_args_list:
            dst = call.kwargs["dst"]
            self.assertTrue(dst.flags.c_contiguous)
            self.assertEqual(dst.ctypes.data % 64, 0)
        self.assertEqual(cv2.ipp.useIPP(), initial_ipp)
        np.testing.assert_array_equal(first, second)

    def test_shared_distance_handles_both_sides_of_a_mask(self):
        from mask_distance import near, precise_distance

        mask = np.zeros((12, 15), bool)
        mask[3:10, 1:7] = True
        outside, inside = precise_distance(mask), precise_distance(~mask)
        self.assertEqual(outside[5, 9], 3)
        self.assertEqual(inside[5, 9], 0)
        self.assertEqual(outside[5, 3], 0)
        self.assertEqual(inside[5, 3], 3)
        self.assertFalse(near(mask, 2.5)[5, 9])
        self.assertTrue(near(mask, 3)[5, 9])
        np.testing.assert_array_equal(near(mask, 0), mask)
        self.assertFalse(near(np.zeros_like(mask), 3).any())

    def test_islands_only_change_enclosed_quiet_unprotected_paint(self):
        take = np.zeros((48, 48), bool)
        take[5:32, 5:32] = True
        take[10:12, 10:12] = take[15:17, 15:17] = take[22:24, 22:24] = False
        take[37:39, 18:20] = take[42:44, 18:20] = True
        required = np.zeros_like(take)
        required[25:29, 25:29] = True
        active, quiet = np.ones_like(take), np.ones_like(take)
        active[10, 10] = False
        quiet[15, 15] = quiet[42, 18] = False

        result = seam_cut._settle_islands(take, required, active, quiet)

        self.assertTrue(result[22:24, 22:24].all())
        self.assertFalse(result[37:39, 18:20].any())
        self.assertFalse(result[10:12, 10:12].any())
        self.assertFalse(result[15:17, 15:17].any())
        self.assertTrue(result[42:44, 18:20].all())
        self.assertTrue(result[required].all())

    def test_tone_is_local_in_colour_and_accepts_a_coherent_large_shift(self):
        draft = np.zeros((96, 96, 3), np.uint8)
        draft[:, :32] = (90, 55, 76)
        draft[:, 32:64] = (232, 225, 229)
        draft[:, 64:] = (23, 140, 80)
        source = draft.copy()
        source[:, :32] = (150, 95, 112)
        eligible = np.ones(draft.shape[:2], bool)
        eligible[:, 64:] = False
        cover = np.zeros_like(eligible)

        matched, facts = seam_cut.match_tone(source, draft, cover, eligible)

        np.testing.assert_array_equal(matched, source)
        self.assertTrue(facts["applied"])
        self.assertEqual(facts["max_shift"], 60)

    def test_match_tone_normalizes_direct_grey_and_rgba_inputs(self):
        source = np.full((48, 64), 145, np.uint8)
        draft = source + 20
        cover = np.zeros(source.shape, bool)
        seen = ~cover
        rgb = np.repeat(source[..., None], 3, axis=2)

        for form in (
            np.asarray,
            lambda a: a[..., None],
            Image.fromarray,
            lambda a: np.dstack((a, a, a, np.zeros_like(a))),
            lambda a: Image.fromarray(a).convert("RGBA"),
        ):
            with self.subTest(form=form):
                result, facts = seam_cut.match_tone(form(source), form(draft), cover, seen)
                np.testing.assert_array_equal(result, rgb)
                self.assertTrue(facts["applied"])

    def test_tone_correction_fades_between_paired_and_unsupported_colours(self):
        colour = np.array([40, 128, 128], dtype=np.float32)
        shift = np.array([12, -6, 3], dtype=np.float32)
        field, step = seam_cut._colour_field([(colour, shift, 1.)])
        light, a, b = (colour / step).astype(int)
        near = light + 8 // step
        unsupported = light + 16 // step

        np.testing.assert_array_equal(field[light, a, b], shift)
        self.assertGreater(field[near, a, b, 0], 0)
        self.assertLess(field[near, a, b, 0], shift[0])
        np.testing.assert_array_equal(field[unsupported, a, b], np.zeros(3))

    def test_confirmed_removal_uses_the_layer_cut_for_a_connected_shadow(self):
        draft = np.full((100, 150, 3), 220, np.uint8)
        source = draft.copy()
        target = np.zeros(source.shape[:2], bool)
        target[36:62, 35:64] = True
        shadow = np.zeros_like(target)
        shadow[56:71, 53:111] = True
        stay = np.zeros_like(target)
        stay[48:65, 68:77] = True
        source[shadow] = (153, 148, 148)
        source[target] = (62, 19, 42)
        source[stay] = (38, 70, 28)
        source[5:16, 111:126] = (43, 39, 45)
        expected = seam_cut.find_seam(source, draft, target, protect=stay, mode="under")
        joined, _, weight, _ = draft_join.join(
            Image.fromarray(source), Image.fromarray(draft), exclude=target, old_target=target,
            neighbours=stay, follow_connected=True,
        )
        taken = np.asarray(weight) == 0
        self.assertTrue(taken[64, 105])
        np.testing.assert_array_equal(np.asarray(joined)[expected["take_draft"], :3],
                                      expected["out_rgb"][expected["take_draft"]])
        np.testing.assert_array_equal(np.asarray(joined)[stay, :3], source[stay])
        np.testing.assert_array_equal(np.asarray(joined)[5:16, 111:126, :3], source[5:16, 111:126])

    def test_exact_removed_paint_fits_at_the_canvas_border_and_at_different_sizes(self):
        y, x = np.indices((160, 200))
        draft = np.repeat(((x + y) // 3 + 80)[..., None], 3, axis=2).astype(np.uint8)
        for rects in (((0, 0, 60, 45),), ((29, 51, 31, 53),), ((5, 5, 195, 151),),
                      ((23, 33, 63, 73), (120, 101, 151, 135))):
            with self.subTest(rects=rects):
                cover = np.zeros(draft.shape[:2], bool)
                for x0, y0, x1, y1 in rects:
                    cover[y0:y1, x0:x1] = True
                source = draft.copy()
                source[cover] = (190, 35, 30)
                joined, _, _, facts = draft_join.join(
                    Image.fromarray(source), Image.fromarray(draft), exclude=cover,
                    old_target=cover, follow_connected=True, confirmed_remove=True,
                )
                np.testing.assert_array_equal(np.asarray(joined)[..., :3], draft)
                self.assertTrue(facts["fits"], facts)
                self.assertIsNone(facts["seam"]["shadow_note"])

    def test_a_staying_surface_that_goes_on_under_the_cover_gives_its_colour(self):
        h, w = 360, 480
        y, x = np.mgrid[:h, :w]
        clean = np.dstack([90 + x // 6, 120 + y // 6, np.full_like(x, 150)]).astype(np.uint8)
        panel = (y >= 90) & (y < 270) & (x >= 60) & (x < 300)
        clean[panel] = (200, 70, 60)
        disc = (x - 180) ** 2 + (y - 180) ** 2 <= 60 ** 2
        source = clean.copy()
        source[disc] = 40
        stays = panel & ~disc
        for tint in ((8, -9, -20), (6, -4, -8)):
            draft = np.clip(clean.astype(int) + tint, 0, 255).astype(np.uint8)
            for named in ({}, {"neighbours": stays}, {"protect": stays}):
                with self.subTest(tint=tint, named=list(named)):
                    joined, _, _, facts = draft_join.join(
                        Image.fromarray(source), Image.fromarray(draft), exclude=disc, old_target=disc, follow_connected=True, **named)
                    self.assertLessEqual(int(np.abs(np.asarray(joined.convert("RGB")).astype(int) - clean)[disc].max()), 1)
                    self.assertTrue(facts["fits"])

    def test_connected_cut_keeps_phase_shifted_dense_hatching(self):
        draft = np.full((110, 140, 3), 200, np.uint8)
        draft[35:80, 50:120:2] = 105
        source = draft.copy()
        source[35:80, 50:120:2] = 200
        source[35:80, 51:120:2] = 105
        target = np.zeros(source.shape[:2], bool)
        target[20:84, 25:51] = True
        source[target] = (46, 76, 105)
        result = seam_cut.find_seam(source, draft, target, mode="under")
        np.testing.assert_array_equal(result["out_rgb"][40:75, 60:120], source[40:75, 60:120])

    def test_whole_rim_unmixes_each_origin_without_changing_the_matte(self):
        import layerset

        ls = layerset.LayerSet(6, 4)
        ls.add("background", np.full((4, 6, 4), (150, 150, 150, 255), np.uint8), z=0)
        ls.add("cover", np.full((4, 6, 4), (200, 200, 200, 255), np.uint8), z=1)
        ls.add("part", np.zeros((4, 6, 4), np.uint8), z=2)
        take = np.zeros((4, 6), bool)
        take[:, 3:] = True
        rgb = np.repeat(np.where(take, 180, 200)[..., None], 3, axis=2).astype(np.uint8)
        alpha = np.zeros((4, 6), np.uint8)
        alpha[2, 1:5] = (128, 255, 255, 128)
        rgb[2, 1:5] = np.array([110, 20, 20, 100])[:, None]

        out = layer_rounds._whole_rim_colours(rgb, alpha, {"take_draft": take}, ls, "part", {"cover"})

        np.testing.assert_array_equal(out[..., 3], alpha)
        np.testing.assert_allclose(out[2, 1:5, :3], 20, atol=1)

    def test_connected_draft_keeps_a_staying_part_keeps_rest_and_hides_with_front(self):
        from layer_move import Stack

        h, w = 92, 120
        draft = np.full((h, w, 3), 182, np.uint8)
        source = draft.copy()
        source[33:67, 36:87] = (138, 125, 119)
        source[39:53, 45:68] = (45, 52, 65)
        ls = layerset.LayerSet(w, h)
        ls.add("cloth", np.dstack((source, np.full((h, w), 255, np.uint8))))
        front = np.zeros((h, w, 4), np.uint8)
        front[39:53, 45:68] = (45, 52, 65, 255)
        ls.add("front", front, z=2)
        clasp = np.zeros_like(front)
        clasp[51:59, 70:75] = (140, 43, 70, 255)
        ls.add("clasp", clasp, z=1)
        source = ls.composite()
        draft[51:59, 70:75] = (140, 43, 70)
        result = layer_rounds.lay_behind(ls, source, draft, ["front"], receiver="cloth")
        self.assertTrue(result["mask"][62, 82])
        self.assertFalse(result["mask"][53, 72])
        np.testing.assert_array_equal(ls.get("clasp").rgba, clasp)
        np.testing.assert_array_equal(ls.composite(), source)
        np.testing.assert_array_equal(ls.get("cloth").rgba[62, 82, :3], draft[62, 82])
        with tempfile.TemporaryDirectory() as path:
            ls.save(path, masks=False)
            loaded = layerset.load(Path(path) / "layerset.json")
            stack = Stack(loaded)
            np.testing.assert_array_equal(np.rint(stack.stack({}, (0, 0, w, h)) * 255).astype(np.uint8), source)
            loaded.get("front").visible = False
            np.testing.assert_array_equal(loaded.composite()[62, 82, :3], draft[62, 82])
            stack = Stack(loaded)
            gone = np.rint(stack.stack({}, (0, 0, w, h)) * 255).astype(np.uint8)
            np.testing.assert_array_equal(gone[62, 82, :3], draft[62, 82])

    def test_the_outline_of_the_front_thing_leaves_with_it_also_when_a_thing_further_back_was_lifted_first(self):
        h, w = 92, 120
        wall = np.full((h, w, 3), 182, np.uint8)
        with_table = wall.copy()
        with_table[60:92, 20:100] = (150, 95, 45)
        ls = layerset.LayerSet(w, h)
        source = with_table.copy()
        source[20:66, 45:68] = (230, 190, 30)
        source[20:60, 68] = (15, 15, 15)            # the drawn line beside the arm, outside its matte
        ls.add("wall", np.dstack((source, np.full((h, w), 255, np.uint8))), role="background")
        table = np.zeros((h, w, 4), np.uint8)
        table[60:92, 20:100] = (150, 95, 45, 255)
        ls.add("table", table, z=1)
        arm = np.zeros_like(table)
        arm[20:66, 45:68] = (230, 190, 30, 255)
        ls.add("arm", arm, z=2)
        full = ls.composite()
        layer_rounds.lay_behind(ls, full, wall, ["table"], receiver="wall")
        layer_rounds.lay_behind(ls, full, with_table, ["arm"])
        np.testing.assert_array_equal(ls.composite(), full)
        ls.get("arm").visible = False
        np.testing.assert_array_equal(ls.composite()[20:60, 68, :3], wall[20:60, 68])
        np.testing.assert_array_equal(ls.composite()[..., :3], with_table)

    def test_near_cut_keeps_the_subnoise_matte_but_stops_before_remote_texture(self):
        src = np.full((64, 64, 3), 180, np.uint8)
        draft = src.copy()
        cover = np.zeros(src.shape[:2], bool)
        cover[22:36, 22:36] = True
        soft = np.zeros_like(cover)
        soft[21:23, 22:36] = True
        src[20:22, 22:36] -= 2
        src[7:22, 27] -= 30
        src[3:10, 27:45] -= 30
        result = seam_cut.find_seam(src, draft, cover, soft_cover=soft, mode="under")
        self.assertTrue(result["take_draft"][20, 25])
        self.assertFalse(result["take_draft"][7, 29])

    def test_unrelated_draft_texture_stays_local_and_hole_only_takes_the_hole(self):
        src = np.full((96, 96, 3), 185, np.uint8)
        draft = np.full_like(src, 90)
        cover = np.zeros(src.shape[:2], bool)
        cover[40:52, 40:52] = True
        take = seam_cut.find_seam(src, draft, cover, mode="under")
        self.assertIsNotNone(take["shadow_note"])
        self.assertFalse(take["take_draft"][20, 20])
        only = seam_cut.find_seam(src, draft, cover, mode="under", seam="off")
        np.testing.assert_array_equal(only["take_draft"], cover)

    def test_removes_cover_fringe_and_keeps_agreeing_source_byte_exact(self):
        """Cover fringe / ink outline sticking onto seen thing moves to draft; agreeing source stays byte-for-byte."""
        h, w = 220, 260
        yy, xx = np.mgrid[:h, :w]
        # Clean brass surface with subtle texture so byte-for-byte checks are nontrivial
        clean = np.stack([
            np.clip(175 + ((xx * 3 + yy * 5) % 9) - 4, 0, 255),
            np.clip(148 + ((xx * 7 + yy * 2) % 9) - 4, 0, 255),
            np.clip(92 + ((xx * 2 + yy * 3) % 7) - 3, 0, 255),
        ], axis=-1).astype(np.uint8)
        cover = (yy >= 40) & (yy < 120) & (xx >= 60) & (xx < 200)
        seen = (yy >= 30) & (yy < 200) & (xx >= 40) & (xx < 220) & (~cover)

        # Source has red cloth inside cover + dark fringe teeth sticking 10 px down into seen
        src = clean.copy()
        src[cover] = (165, 32, 36)
        fringe = (yy >= 120) & (yy < 131) & (xx >= 70) & (xx < 190) & (((xx // 5) % 2) == 0)
        src[fringe] = (20, 15, 18)

        # Draft removed cloth & fringe cleanly, with minor 1-level noise far away
        dft = clean.copy()
        dft[175:195, 50:210, 0] = np.clip(dft[175:195, 50:210, 0].astype(int) + 2, 0, 255).astype(np.uint8)

        res = seam_cut.find_seam(src, dft, cover, seen, mode="whole", seam="auto")
        # Fringe is 100% gone
        out = res["out_rgb"]
        self.assertLess(float(np.abs(out[fringe].astype(float) - clean[fringe]).mean()), 1.5)
        self.assertGreater(int(res["rim"].sum()), int(fringe.sum()) // 2)
        self.assertGreater(res["band_width_px"], 8.0)
        # Distant agreeing source stays byte-for-byte identical to src (NOT dft's +2 noise)
        far_seen = seen & (yy >= 175) & (yy < 195)
        np.testing.assert_array_equal(out[far_seen], src[far_seen])

    def test_removes_thin_1px_whiskers_on_smooth_surface(self):
        """Thin 1-px white cover whiskers extending across a smooth cobalt surface are cleanly removed."""
        h, w = 200, 240
        clean = np.full((h, w, 3), (28, 64, 175), np.uint8)
        cover = np.zeros((h, w), dtype=bool)
        cover[40:160, 20:90] = True
        seen = np.zeros((h, w), dtype=bool)
        seen[30:170, 90:210] = True

        src = clean.copy()
        src[cover] = (245, 242, 238)
        whiskers = np.zeros((h, w), dtype=bool)
        for row_y in (75, 95, 115):
            whiskers[row_y, 90:145] = True
        src[whiskers] = (242, 240, 236)

        res = seam_cut.find_seam(src, clean, cover, seen, mode="whole", seam="auto")
        out = res["out_rgb"]
        self.assertLess(float(np.abs(out[whiskers].astype(float) - clean[whiskers]).mean()), 2.0)
        # Far right of teapot stays byte-exact
        far = seen & (np.arange(w)[None, :] > 175)
        np.testing.assert_array_equal(out[far], src[far])

    def test_tone_matched_before_cutting_and_detail_preserved(self):
        """Match the cloth while leaving the source letters intact."""
        h, w = 240, 280
        yy, xx = np.mgrid[:h, :w]
        clean = np.full((h, w, 3), (185, 65, 55), np.uint8)
        # Crisp white letter/button detail at x=160..210, y=100..150 (away from cover)
        detail = ((yy >= 110) & (yy < 140) & (xx >= 170) & (xx < 178)) | (
            (yy >= 110) & (yy < 118) & (xx >= 170) & (xx < 205)
        )
        clean[detail] = (245, 245, 245)

        cover = (yy >= 60) & (yy < 180) & (xx >= 30) & (xx < 110)
        seen = (yy >= 30) & (yy < 210) & (xx >= 30) & (xx < 250) & (~cover)

        src = clean.copy()
        src[cover] = (50, 140, 55)
        src[(yy >= 80) & (yy < 160) & (xx >= 110) & (xx < 115)] = (50, 140, 55)  # 5 px green cover trace

        dft = np.clip(clean.astype(np.int16) + np.array([18, 12, 8]), 0, 255).astype(np.uint8)
        dft[detail] = (246, 245, 243)
        dft_blur = cv2.GaussianBlur(dft, (5, 5), 1.5)
        dft[detail] = dft_blur[detail]

        res = seam_cut.find_seam(src, dft, cover, seen, mode="whole", seam="auto")
        self.assertTrue(res["facts"]["tone"]["applied"])
        self.assertGreater(res["facts"]["tone"]["max_shift"], 10.0)
        # Crisp letters stay 100% BYTE-FOR-BYTE untouched!
        np.testing.assert_array_equal(res["out_rgb"][detail], src[detail])
        # The 5-px green cover trace right next to cover IS removed!
        green_trace = (yy >= 85) & (yy < 155) & (xx >= 110) & (xx < 115)
        self.assertGreater(float(res["out_rgb"][green_trace, 0].mean()), 150.0)

    def test_cover_ink_crosses_a_drawer_line_at_its_measured_width(self):
        draft = np.full((104, 160, 3), (67, 115, 181), np.uint8)
        draft[56:59] = (20, 26, 34)
        draft[72:77, 105:111] = (234, 211, 121)  # a staying pull next to the edit
        cover = np.zeros(draft.shape[:2], bool)
        cover[30:88, 20:61] = True
        for width in (2, 7, 12):
            with self.subTest(width=width):
                src = draft.copy()
                src[cover] = (162, 125, 81)
                src[30:88, 60:61 + width] = (20, 26, 34)
                res = seam_cut.find_seam(src, draft, cover)
                np.testing.assert_array_equal(res["out_rgb"][30:88, 60:61 + width],
                                              draft[30:88, 60:61 + width])
                np.testing.assert_array_equal(res["out_rgb"][:, 100:], src[:, 100:])

    def test_drifted_line_not_doubled_or_moved(self):
        """Where draft shifted an existing strong line next to cover, source keeps the line intact."""
        h, w = 220, 260
        yy, xx = np.mgrid[:h, :w]
        src = np.full((h, w, 3), (200, 195, 185), np.uint8)
        cover = (yy >= 60) & (yy < 160) & (xx >= 20) & (xx < 90)
        seen = ~cover
        src[cover] = (60, 80, 140)
        # Strong crisp vertical line in source at x=106..109
        src_line = (yy >= 50) & (yy < 170) & (xx >= 106) & (xx < 109)
        src[src_line] = (25, 25, 25)
        # Draft shifted that vertical line 4 px to the right (x=110..113)
        dft = np.full((h, w, 3), (200, 195, 185), np.uint8)
        dft[(yy >= 50) & (yy < 170) & (xx >= 110) & (xx < 113)] = (25, 25, 25)

        res = seam_cut.find_seam(src, dft, cover, seen, mode="whole", seam="auto")
        # Source line stays exact and no doubled line appears at x=110..113!
        np.testing.assert_array_equal(res["out_rgb"][src_line], src[src_line])
        shifted_pos = (yy >= 70) & (yy < 150) & (xx >= 110) & (xx < 113)
        np.testing.assert_array_equal(res["out_rgb"][shifted_pos], src[shifted_pos])

    def test_postbox_broad_shadow_emits_note_naming_give_to(self):
        """In whole mode, a broad cast shadow extending far onto seen part emits a note with box and give_to."""
        h, w = 260, 260
        yy, xx = np.mgrid[:h, :w]
        clean = np.full((h, w, 3), (185, 38, 34), np.uint8)
        cover = (yy >= 40) & (yy < 220) & (xx >= 20) & (xx < 80)
        seen = (yy >= 40) & (yy < 220) & (xx >= 80) & (xx < 230)

        src = clean.copy()
        src[cover] = (48, 128, 42)
        # Broad dark red cast shadow (same red hue, darker luminance) extending 55 px into seen
        shadow = (yy >= 70) & (yy < 190) & (xx >= 80) & (xx < 135)
        src[shadow] = (102, 20, 18)

        res = seam_cut.find_seam(src, clean, cover, seen, mode="whole", seam="auto")
        note = res["shadow_note"]
        self.assertIsNotNone(note, "expected shadow_note for broad cast shadow on seen part")
        self.assertEqual(note["field"], "give_to")
        self.assertIn("give_to", note["say"])
        bx0, by0, bx1, by1 = note["box"]
        self.assertLessEqual(bx0, 95)
        self.assertGreaterEqual(bx1, 125)
        self.assertGreaterEqual(note["pixels"], 350)

    def test_caller_seam_off_and_explicit_band_controls(self):
        """Caller can switch seam off or pass explicit pixel width / box / {band}."""
        h, w = 160, 200
        yy, xx = np.mgrid[:h, :w]
        clean = np.full((h, w, 3), (160, 150, 130), np.uint8)
        cover = (yy >= 40) & (yy < 120) & (xx >= 30) & (xx < 90)
        seen = ~cover
        src = clean.copy()
        src[cover] = (200, 30, 30)
        trace = (yy >= 50) & (yy < 110) & (xx >= 90) & (xx < 98)
        src[trace] = (20, 20, 20)

        # seam="off": exact fixed border, rim is 0 px, trace stays on source
        r_off = seam_cut.find_seam(src, clean, cover, seen, seam="off")
        self.assertEqual(int(r_off["rim"].sum()), 0)
        self.assertEqual(r_off["band_width_px"], 0.0)
        np.testing.assert_array_equal(r_off["out_rgb"][trace], src[trace])

        # Explicit pixel width: seam={"band": 12}
        r_w = seam_cut.find_seam(src, clean, cover, seen, seam={"band": 12})
        self.assertEqual(r_w["facts"]["seam_mode"], "width")
        self.assertEqual(r_w["band_width_px"], 12.0)
        self.assertLess(float(np.abs(r_w["out_rgb"][trace].astype(float) - clean[trace]).mean()), 1.0)

        # Explicit box band: seam=[88, 45, 108, 115]
        r_b = seam_cut.find_seam(src, clean, cover, seen, seam=[88, 45, 108, 115])
        self.assertEqual(r_b["facts"]["seam_mode"], "mask")
        self.assertLess(float(np.abs(r_b["out_rgb"][trace].astype(float) - clean[trace]).mean()), 1.0)

    def test_removal_outline_never_gets_source_back_from_the_seam(self):
        import draft_join

        source = np.full((90, 120, 3), 180, np.uint8)
        target = np.zeros(source.shape[:2], bool)
        target[25:65, 35:75] = True
        shade = np.zeros_like(target)
        shade[60:75, 65:88] = True
        neighbour = np.zeros_like(target, dtype=np.uint8)
        neighbour[40:55, 68:95] = 200
        source[target | shade] = (95, 70, 20)
        draft = np.full_like(source, 180)
        joined, pure, weight, _ = draft_join.join(
            Image.fromarray(source), Image.fromarray(draft), exclude=target, old_target=target,
            goes_too=shade, neighbours=neighbour, allow_inventions=False, seam="auto",
        )
        np.testing.assert_array_equal(np.asarray(joined)[target | shade], np.asarray(pure)[target | shade])
        self.assertFalse(np.asarray(weight)[target | shade].any())

    def test_draft_join_and_whole_thing_share_one_seam_with_exact_rest_and_sheet(self):
        """Both draft_join.join and layer_work(do='whole') call the shared seam, preserve rest=0, and write 200% band sheet."""
        h, w = 220, 260
        yy, xx = np.mgrid[:h, :w]
        bg = np.full((h, w, 3), (225, 220, 210), np.uint8)
        thing_mask = (yy >= 40) & (yy < 190) & (xx >= 50) & (xx < 210)
        cover_mask = (yy >= 40) & (yy < 115) & (xx >= 80) & (xx < 180)
        fringe = (yy >= 115) & (yy < 123) & (xx >= 90) & (xx < 170)

        clean_pic = bg.copy()
        clean_pic[thing_mask] = (170, 140, 88)

        src = clean_pic.copy()
        src[cover_mask] = (165, 32, 36)
        src[fringe] = (18, 18, 20)  # black cover fringe spilled 8 px onto visible thing
        soft_mark = (yy >= 135) & (yy < 138) & (xx >= 143) & (xx < 146)
        src[soft_mark] = (218, 220, 224)

        # 1. Removal join via draft_join.join
        j_on, _, _, f_on = draft_join.join(Image.fromarray(src), Image.fromarray(clean_pic), exclude=cover_mask, seam="auto")
        j_off, _, _, f_off = draft_join.join(Image.fromarray(src), Image.fromarray(clean_pic), exclude=cover_mask, seam="off")
        self.assertIn("seam", f_on)
        self.assertEqual(f_off["seam"]["seam_mode"], "off")
        self.assertLess(float(np.abs(np.asarray(j_on)[..., :3][fringe].astype(float) - clean_pic[fringe]).mean()), 3.0)
        np.testing.assert_array_equal(np.asarray(j_off)[..., :3][fringe], src[fringe])

        # 2. Whole thing via layer_work.run(do='whole') using the SAME shared seam
        la_bg = layerset.Layer(name="rest", z=0, rgba=np.dstack([src, np.full((h, w), 255, np.uint8)]), role="background", id="L01")
        thing_rgba = np.zeros((h, w, 4), np.uint8)
        thing_seen = thing_mask & ~cover_mask
        thing_rgba[thing_seen, :3] = src[thing_seen]
        thing_rgba[thing_seen, 3] = 255
        la_thing = layerset.Layer(name="lantern", z=1, rgba=thing_rgba, role="element", id="L02")
        cov_rgba = np.zeros((h, w, 4), np.uint8)
        cov_rgba[cover_mask, :3] = src[cover_mask]
        cov_rgba[cover_mask, 3] = 255
        cov_rgba[soft_mark, :3] = src[soft_mark]
        cov_rgba[soft_mark, 3] = 148
        la_cov = layerset.Layer(name="scarf", z=2, rgba=cov_rgba, role="element", id="L03")
        lset = layerset.LayerSet(w, h)
        lset.layers = [la_bg, la_thing, la_cov]
        lset.tree = {
            "schema": "artpipe.layer_tree/1", "width": w, "height": h,
            "parts": [
                {"name": "rest", "id": "L01", "role": "scene"},
                {"name": "lantern", "id": "L02", "role": "object"},
                {"name": "scarf", "id": "L03", "role": "object", "over": ["lantern"]},
            ],
        }

        def fake_find(_rgb, specs, **_kw):
            return {k: [thing_mask.astype(np.float32)] if k == "target" else [] for k in specs}

        def fake_matte(jobs, **_kw):
            for rgb, rows in jobs:
                for row in rows:
                    row["alpha"] = (np.abs(rgb.astype(int) - np.array([170, 140, 88])).max(axis=2) < 30).astype(np.float32)
            return [{} for _ in jobs]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            orig_seg = layer_rounds._run_segment_specs
            import layer_matte
            orig_refine = layer_matte.refine
            try:
                layer_rounds._run_segment_specs = lambda rgb, specs, **kw: fake_find(rgb, specs, **kw)
                layer_matte.refine = fake_matte
                out_set, rep = layer_work.run(
                    lset, src, "whole", "lantern",
                    covers=["scarf"], behind_rgb=clean_pic, seam="auto", dest=tmp_p / "work",
                )
            finally:
                layer_rounds._run_segment_specs = orig_seg
                layer_matte.refine = orig_refine

            # Resting composite is 0 of 255 exact!
            rest = layer_cleanup.rest_error(out_set, src)
            self.assertTrue(rest["ok"])
            self.assertEqual(rest["max"], 0)
            # Fringe is GONE on the completed lantern layer!
            completed_rgb = out_set.get("lantern").rgba[..., :3]
            self.assertLess(float(np.abs(completed_rgb[fringe].astype(float) - clean_pic[fringe]).mean()), 3.0)
            self.assertLess(float(np.abs(completed_rgb[soft_mark].astype(float) - clean_pic[soft_mark]).mean()), 3.0)
            # Far seen pixels on lantern stay byte-for-byte source!
            far_thing = thing_seen & (yy >= 160) & (yy < 185)
            np.testing.assert_array_equal(completed_rgb[far_thing], src[far_thing])
            # Default 200% before/after band sheet was written AND embedded on look.png
            seam_p = Path(rep["whole"]["seam_sheet"])
            self.assertTrue(seam_p.is_file())
            look_p = layer_work.look(lset, out_set, rep, src, tmp_p)
            self.assertTrue(look_p.is_file())

    def test_seam_values_are_checked_before_anything_is_drawn(self):
        import contract
        import registry
        import seam_option

        work = {"kind": "layerwork", "do": "whole", "layer": "a", "input": "a.png", "layerset": "l.json"}
        for good in ("auto", "off", 12, "12", [1, 2, 30, 40], {"band": [1, 2, 30, 40]}, "masks/x.png", {"mask": "@one/mask.png"}):
            registry.validate({**work, "seam": good})
            seam_option.check(good)
        for bad in ("nonsense", -3, True, [1, 2, 3], [30, 2, 1, 40], {"band": {"mask": "x.png"}}, {}, float("nan")):
            with self.assertRaises(ValueError, msg=repr(bad)):
                registry.validate({**work, "seam": bad})
            with self.assertRaises(ValueError, msg=repr(bad)):
                seam_option.check(bad)
        with self.assertRaisesRegex(ValueError, "do=whole"):
            registry.validate({**work, "do": "gaps", "seam": "off"})
        step = {**work, "seam": {"band": "masks/x.png"}}
        self.assertEqual([(o[k], role) for o, k, role in registry.inputs(step)][-1], ("masks/x.png", "mask"))
        self.assertEqual(seam_option.resolved(step, lambda p: "/found/" + p), {"band": "/found/masks/x.png"})
        edit = {"kind": "edit", "keep_unchanged": True, "operation": "replace", "seam": "@one/mask.png"}
        self.assertIn((edit, "seam"), list(contract.paths(edit)))

    def test_mixed_half_grid_half_smooth_pixel_art_join_keeps_far_exact_and_tones_ground(self):
        import layer_fill_flat_pixel as lffp

        h, w = 160, 160
        y, x = np.mgrid[:h, :w]
        # Left half (x < 80): crisp 4x4 pixel-art blocks; right half (x >= 80): smooth painted gradient floor.
        clean = np.zeros((h, w, 3), dtype=np.uint8)
        palette = np.array([[220, 195, 130], [185, 150, 95], [140, 175, 210], [235, 220, 175]], dtype=np.uint8)
        block_id = ((y // 4) * 3 + (x // 4) * 5) % len(palette)
        clean[:, :80] = palette[block_id[:, :80]]
        clean[:, 80:, 0] = np.clip(175 + (x[:, 80:] - 80) * 0.7 + y[:, 80:] * 0.15, 0, 255).astype(np.uint8)
        clean[:, 80:, 1] = np.clip(145 + (x[:, 80:] - 80) * 0.4 + y[:, 80:] * 0.35, 0, 255).astype(np.uint8)
        clean[:, 80:, 2] = np.clip(105 + (x[:, 80:] - 80) * 0.3 + y[:, 80:] * 0.25, 0, 255).astype(np.uint8)

        thing = np.zeros((h, w), dtype=bool)
        thing[48:112, 56:104] = True
        src = clean.copy()
        src[thing] = (190, 35, 95)
        # Even tone shift across the whole draft (like Klein's floor drift on ga_c26)
        draft = np.clip(clean.astype(np.int16) + np.array([2, 6, 18], dtype=np.int16), 0, 255).astype(np.uint8)

        for grid_size in (4, 1):
            with self.subTest(grid_size=grid_size):
                st_info = {"style_mode": "pixel_art", "grid_size": grid_size, "grid_offset": [0, 0]}
                out, edit_mk, stats = lffp.pixel_art_join(
                    src, draft, thing, st_info, shared_cut="under", return_removed_mask=True,
                )
                far = ~thing
                # Nothing outside the removed thing changes, on either the gridded or smooth half
                np.testing.assert_array_equal(out[far], src[far])
                # Removed mask stays the removed seed, never bloated beyond thing
                rem = stats["_removed_mask"] >= 128
                self.assertEqual(int((rem & far).sum()), 0)
                # Both halves under the coat match the true ground tone closely (even shift corrected)
                grid_hole = thing & (x < 80)
                smooth_hole = thing & (x >= 80)
                self.assertLess(float(np.abs(out[grid_hole].astype(float) - clean[grid_hole]).mean()), 4.0)
                self.assertLess(float(np.abs(out[smooth_hole].astype(float) - clean[smooth_hole]).mean()), 4.0)
                if grid_size == 4:
                    # Gridded half stays crisp 4x4 cells (zero internal variance per 4x4 cell)
                    for gy in range(48, 112, 4):
                        for gx in range(56, 80, 4):
                            cell = out[gy:gy + 4, gx:gx + 4]
                            self.assertEqual(int((cell.max(axis=(0, 1)) - cell.min(axis=(0, 1))).max()), 0)
                    # Smooth half stays smooth (not quantized into constant 4x4 blocks)
                    smooth_patch = out[52:108, 84:100].astype(np.int16)
                    in_cell_steps = np.abs(smooth_patch[:, 1:] - smooth_patch[:, :-1]).max(axis=2)
                    self.assertGreater(float((in_cell_steps > 0).mean()), 0.5)

    def test_under_seam_takes_real_shadow_and_skips_shifted_redrawn_thing(self):
        h, w = 160, 200
        y, x = np.mgrid[:h, :w]
        ground = np.full((h, w, 3), (225, 220, 210), dtype=np.uint8)
        # Staying high-contrast pattern on the right (like a face/boxes drawn 2 px off)
        stay_zone = (y >= 36) & (y < 124) & (x >= 140) & (x < 188)
        stripe = (((x // 6) + (y // 6)) % 2 == 0) & stay_zone
        ground[stay_zone] = (175, 130, 105)
        ground[stripe] = (55, 45, 40)
        # Thin 2-px horizontal line connecting target to staying pattern
        ground[79:81, 120:142] = (40, 35, 30)

        target = np.zeros((h, w), dtype=bool)
        target[50:110, 76:124] = True
        shadow = (y >= 58) & (y < 104) & (x >= 22) & (x < 76)

        src = ground.copy()
        src[shadow] = (145, 140, 135)
        src[target] = (180, 35, 65)

        draft = ground.copy()
        # Shift the right staying pattern + connecting bridge by 2 px right in the draft
        draft[36:124, 142:190] = ground[36:124, 140:188]
        draft[79:81, 122:144] = (40, 35, 30)

        joined, _, _, facts = draft_join.join(
            Image.fromarray(src), Image.fromarray(draft),
            exclude=target, old_target=target,
            follow_connected=True, confirmed_remove=True, return_removed_mask=True,
        )
        out = np.asarray(joined)[..., :3]
        # Real cast shadow on the left was removed AND added to removed_mask AND named
        self.assertLess(float(np.abs(out[shadow].astype(float) - draft[shadow]).mean()), 6.0)
        rem = facts["_removed_mask"] >= 128
        self.assertGreater(float(rem[shadow].mean()), 0.85)
        self.assertIn("taken_shade_note", facts["seam"])
        # Shifted redrawn pattern on the right stayed byte-exact source
        np.testing.assert_array_equal(out[stay_zone], src[stay_zone])

    def test_outside_redrawn_check_flags_and_demotes_source_base_candidate(self):
        import layer_fill_shared

        h, w = 128, 128
        y, x = np.mgrid[:h, :w]
        src = np.full((h, w, 3), (210, 200, 185), dtype=np.uint8)
        # Textured pattern on the right side far from the target
        pat = (y >= 24) & (y < 96) & (x >= 80) & (x < 120)
        src[pat] = np.where((((x // 4) ^ (y // 4)) & 1)[..., None][pat], (60, 50, 45), (195, 165, 130)).astype(np.uint8)
        thing = np.zeros((h, w), dtype=bool)
        thing[40:88, 16:56] = True
        src[thing] = (180, 40, 60)

        clean_out = src.copy()
        clean_out[thing] = (210, 200, 185)
        bad_out = clean_out.copy()
        # Overwrite the far right staying pattern with a 2-px shifted redrawn copy (Type B)
        bad_out[24:96, 82:120] = src[24:96, 80:118]

        def make_cand(cid, img):
            return {
                "id": cid, "way": "words", "join_variant": "connected",
                "patch": img, "patch_box": [0, 0, w, h],
                "patch_mask": thing.astype(np.uint8) * 255,
                "patch_removed": thing.astype(np.uint8) * 255,
                "passed": True, "notes": [], "issues": [],
                "findings": {"leftover": {"ok": True, "outline": 0.0}},
                "composite": {"fits": True, "style_mode": "general"},
            }

        c_bad = make_cand("whole_1", bad_out)
        c_clean = make_cand("whole_2", clean_out)
        cands = [c_bad, c_clean]
        layer_fill_shared._weigh_places(src, cands, thing, "box")

        chk_bad = c_bad["findings"]["outside_redrawn"]
        chk_clean = c_clean["findings"]["outside_redrawn"]
        self.assertFalse(chk_bad["ok"], chk_bad)
        self.assertGreater(chk_bad["share"], 0.01)
        self.assertIn("changed_outside_removed", c_bad["issues"])
        self.assertFalse(c_bad["passed"])
        self.assertTrue(chk_clean["ok"], chk_clean)
        self.assertEqual(chk_clean["share"], 0.0)
        # Candidate with outside redrawn paint does NOT stand first and has its changed place numbered
        self.assertEqual(cands[0]["id"], "whole_2")
        self.assertTrue(c_bad["composite"].get("also_gone"))

    def test_under_seam_takes_thin_connected_bar_whole(self):
        h, w = 160, 200
        draft = np.full((h, w, 3), (215, 210, 200), dtype=np.uint8)
        src = draft.copy()
        cover = np.zeros((h, w), dtype=bool)
        cover[60:100, 40:90] = True
        src[cover] = (50, 70, 160)
        # Thin 3-px dark bar extending 50 px right from the cover (like a tool or bracket arm)
        bar = np.zeros((h, w), dtype=bool)
        bar[78:81, 90:140] = True
        src[bar] = (30, 30, 30)

        res = seam_cut.find_seam(src, draft, cover, mode="under")
        self.assertGreaterEqual(float(res["take_draft"][bar].mean()), 0.95)

    def test_passed_false_never_ranks_before_passed_true_and_erased_stay_numbered(self):
        import layer_fill_shared

        h, w = 128, 128
        src = np.full((h, w, 3), (210, 200, 185), dtype=np.uint8)
        thing = np.zeros((h, w), dtype=bool)
        thing[48:84, 16:48] = True
        src[thing] = (170, 40, 50)
        # Staying feature on the right (erased to white in bad draft, untouched in clean draft)
        stay_feat = np.zeros((h, w), dtype=bool)
        stay_feat[20:70, 82:118] = True
        src[stay_feat] = (150, 110, 90)

        clean_out = src.copy()
        clean_out[thing] = (210, 200, 185)
        erased_out = clean_out.copy()
        erased_out[stay_feat] = (255, 255, 255)

        c_failed = {
            "id": "tight_1", "way": "words", "join_variant": "tight",
            "patch": clean_out, "patch_box": [0, 0, w, h],
            "patch_mask": thing.astype(np.uint8) * 255,
            "patch_removed": thing.astype(np.uint8) * 255,
            "passed": False, "notes": ["visible_band"], "issues": ["visible_band"],
            "findings": {"leftover": {"ok": True, "outline": 0.0}},
            "composite": {"fits": True, "style_mode": "general"},
        }
        c_passed_moved = {
            "id": "whole_2", "way": "words", "join_variant": "connected",
            "patch": clean_out, "patch_box": [0, 0, w, h],
            "patch_mask": thing.astype(np.uint8) * 255,
            "patch_removed": thing.astype(np.uint8) * 255,
            "passed": True, "moved_stays": [{"name": "bench", "dx": 5.0, "dy": 0.0}],
            "notes": [], "issues": [],
            "findings": {"leftover": {"ok": True, "outline": 0.0}},
            "composite": {"fits": True, "style_mode": "general"},
        }
        c_erased = {
            "id": "whole_1", "way": "words", "join_variant": "connected",
            "patch": erased_out, "patch_box": [0, 0, w, h],
            "patch_mask": thing.astype(np.uint8) * 255,
            "patch_removed": thing.astype(np.uint8) * 255,
            "passed": True, "notes": [], "issues": [],
            "findings": {"leftover": {"ok": True, "outline": 0.0}},
            "composite": {"fits": True, "style_mode": "general"},
        }
        cands = [c_failed, c_erased, c_passed_moved]
        places = layer_fill_shared._weigh_places(src, cands, thing, "box")

        # passed=True always stands before passed=False (even with moved_stays)
        self.assertEqual(cands[0]["id"], "whole_2")
        self.assertTrue(cands[0]["passed"])
        # Erased staying feature is flagged, marked passed=False, and numbered as P# in places
        self.assertTrue(c_erased.get("far_outside_redrawn"))
        self.assertFalse(c_erased["passed"])
        out_places = [p for p in places if p.get("outside_changed")]
        self.assertTrue(out_places)
        self.assertTrue(out_places[0]["mark"].startswith("P"))
        self.assertIn("whole_1", out_places[0]["drafts"])

    def test_pixel_art_removed_mask_covers_changed_pixels_and_noisy_grid_stays_crisp(self):
        import layer_fill_flat_pixel as lffp

        rng = np.random.default_rng(11)
        h, w, s = 160, 160, 8
        gh, gw = h // s, w // s
        pal = np.array([[180, 150, 105], [145, 115, 78], [72, 90, 96], [210, 185, 135]], dtype=np.uint8)
        # Plank-like horizontal pixel-art blocks with mild VAE/JPEG noise inside cells (pal_exact=False)
        grid_idx = np.zeros((gh, gw), dtype=int)
        grid_idx[:8, :] = 2
        grid_idx[8:, :] = 0
        grid_idx[10, :] = 1
        grid_idx[14, :] = 1
        grid_idx[17, :] = 1
        grid_idx[8:, 14:] = 3
        clean_exact = np.repeat(np.repeat(pal[grid_idx], s, axis=0), s, axis=1)
        noise = rng.integers(-1, 2, size=clean_exact.shape, dtype=np.int16)
        clean_noisy = np.clip(clean_exact.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        thing = np.zeros((h, w), dtype=bool)
        thing[72:120, 40:96] = True
        shade = np.zeros((h, w), dtype=bool)
        shade[120:128, 48:88] = True
        src = clean_noisy.copy()
        src[thing] = (185, 45, 35)
        src[shade] = np.clip(src[shade].astype(np.int16) - 45, 0, 255).astype(np.uint8)

        st_info = {"style_mode": "pixel_art", "grid_size": s, "grid_offset": [0, 0], "palette_exact": False}
        out, em, stats = lffp.pixel_art_join(
            src, clean_exact, thing, st_info, shared_cut="under", return_removed_mask=True,
        )
        # removed_mask covers every pixel changed by pixel_art_join (including connected shade)
        rem = stats["_removed_mask"] >= 128
        changed = np.any(out != src, axis=-1)
        self.assertEqual(int((changed & ~rem).sum()), 0)
        # Noisy 8x8 pixel art stays gridded (no soft smears in the hole)
        self.assertGreater(float(stats["gridded_ground_share"]), 0.90)
        for gy in range(72, 120, s):
            for gx in range(40, 96, s):
                cell = out[gy:gy + s, gx:gx + s]
                self.assertEqual(int((cell.max(axis=(0, 1)) - cell.min(axis=(0, 1))).max()), 0)

    def test_thin_seam_rim_captures_thin_halo_and_protects_continuing_line(self):
        from scipy import ndimage

        h, w = 200, 240
        ground = np.full((h, w, 3), (198, 185, 169), np.uint8)
        cover = np.zeros((h, w), dtype=bool)
        cover[60:140, 80:160] = True
        src = ground.copy()
        src[cover] = (55, 42, 34)
        # 2-px opposite-sign bright/dark halo right outside `cover`
        halo_dark = np.zeros((h, w), dtype=bool)
        halo_bright = np.zeros((h, w), dtype=bool)
        halo_dark[65:135, 79] = True
        halo_bright[65:135, 78] = True
        src[halo_dark] = (176, 158, 140)
        src[halo_bright] = (216, 200, 182)
        # A thin dark crossing wire that runs straight through the seam out into kept ground
        wire = np.zeros((h, w), dtype=bool)
        wire[100:102, 20:80] = True
        src[wire] = (30, 30, 35)
        draft = ground.copy()
        draft[wire] = (30, 30, 35)
        # Simulate slight 2-px draft softening of the wire right beside the seam
        draft[100:102, 76:80] = (120, 115, 108)

        rim = seam_cut.thin_seam_rim(src, draft, cover, np.ones((h, w), bool))
        # Both bright and dark halo pixels outside `cover` (away from the crossing wire) are captured
        non_wire = ~ndimage.binary_dilation(wire, iterations=12)
        self.assertGreater(float((rim & halo_dark & non_wire).sum()) / float((halo_dark & non_wire).sum()), 0.95)
        self.assertGreater(float((rim & halo_bright & non_wire).sum()) / float((halo_bright & non_wire).sum()), 0.95)
        # The continuing crossing wire is untouched by `thin_seam_rim`
        self.assertEqual(int((rim & wire).sum()), 0)
        # Pixel art always skips `thin_seam_rim`
        self.assertFalse(seam_cut.thin_seam_rim(src, draft, cover, np.ones((h, w), bool), pixel_art=True).any())

    def test_under_seam_captures_thin_bright_stitch_and_keeps_nearby_headline(self):
        h, w = 220, 260
        ground = np.full((h, w, 3), (95, 95, 95), np.uint8)
        cover = np.zeros((h, w), dtype=bool)
        cover[90:150, 50:210] = True
        src = ground.copy()
        src[cover] = (230, 230, 230)
        # 2-px thin white subtitle strokes 1-3 px above `cover` (which 5x5 boxFilter > 0.5 previously dropped)
        strokes = np.zeros((h, w), dtype=bool)
        for x in range(70, 190, 8):
            strokes[87:90, x:x + 2] = True
        src[strokes] = (225, 225, 225)
        # Large headline separated by a 6-px grey gap above, continuing upward into kept ground
        headline = np.zeros((h, w), dtype=bool)
        headline[55:80, 60:200] = True
        src[headline] = (240, 240, 240)
        # Draft erased subtitle & strokes cleanly, leaving headline untouched
        draft = ground.copy()
        draft[headline] = (240, 240, 240)

        res = seam_cut.find_seam(src, draft, cover, mode="under")
        self.assertGreater(float((res["take_draft"] & strokes).sum()) / float(strokes.sum()), 0.85)
        np.testing.assert_array_equal(res["out_rgb"][headline], src[headline])

    def test_thin_seam_rim_preserves_colour_changing_crossing_wire(self):
        # A 3-px crossing wire whose colour shifts continuously across the rim band
        # must be followed step by step from kept outer ground inward and never shortened.
        h = w = 220
        src = np.full((h, w, 3), 160, np.uint8)
        draft = src.copy()
        mask = np.zeros((h, w), bool)
        mask[70:145, 40:100] = True
        src[mask] = (40, 80, 30)
        wire = np.zeros_like(mask)
        wire[106:109, 100:156] = True
        for x in range(100, 156):
            t = np.clip((x - 102) / 15.0, 0.0, 1.0)
            src[106:109, x] = np.rint((1.0 - t) * np.array((27, 74, 14)) + t * np.array((108, 55, 38)))
            if x >= 121:
                draft[106:109, x] = src[106:109, x]
        rim = seam_cut.thin_seam_rim(src, draft, mask, reach=18)
        self.assertEqual(int((rim & wire).sum()), 0)
        self.assertEqual(int(rim[:, 118:].sum()), 0)


if __name__ == "__main__":
    unittest.main()
