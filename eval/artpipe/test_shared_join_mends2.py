"""Regression tests for the five second-review shared-join findings plus two small ones (must fail before mends)."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "artpipe"))

import contract  # noqa: E402
import draft_join  # noqa: E402
import job_fit  # noqa: E402
import layer_fill_shared as lfs  # noqa: E402
import remove_shared  # noqa: E402
import segment  # noqa: E402
import steer  # noqa: E402
import whole_edit  # noqa: E402


class TestSharedJoinMendsRound2(unittest.TestCase):
    def test_p1_wide_change_is_note_only_both_choices_visible_and_wrapper_opts_in(self):
        """Point 1: >35% change is a note only; both connected & tight stay on sheet without include_unfit; composite_wide_soft defaults tight."""
        h, w = 236, 336
        y, x = np.ogrid[:h, :w]
        target = (y > 103) & (y < 136) & (x > 35) & (x < 80)
        src = np.full((h, w, 3), 170, np.uint8)
        src[target] = [70, 100, 145]
        draft = src.copy()
        footprint = (y > (70 + (x // 36 % 2) * 2)) & (y < 215) & (x > 17) & (x < 319)
        left_patch = footprint & ((x // 29 + y // 24) % 2 == 0)
        draft[footprint] = (80, 40, 110)
        draft[left_patch] = (38, 120, 100)
        draft[target] = (80, 40, 110)

        # composite_wide_soft defaults to follow_connected=False (tight)
        _, _, stats_def = lfs.composite_wide_soft(src, draft, target, style_info={"style_mode": "general"})
        self.assertFalse(stats_def["follow_connected"])
        self.assertLess(stats_def["outside_changed"], 5000)

        # With include_unfit=False, BOTH connected and tight_join stay in candidates, with wide_change_taken noted
        with tempfile.TemporaryDirectory() as tmp:
            rows, _, _ = lfs._join_and_collect_candidates(
                src, target, "test object",
                {"whole_1": (draft, None, "whole", 19)},
                {"whole_1": "raw.png"},
                style_info={"style_mode": "general"},
                include_unfit=False,
                work_dir=Path(tmp),
                engines={"whole_1": "klein-4b"},
                draft_boxes={"whole_1": None},
            )
            ids = [c["id"] for c in rows]
            self.assertIn("whole_1", ids)
            self.assertIn("whole_1_tight_join", ids)
            w1 = next(c for c in rows if c["id"] == "whole_1")
            self.assertTrue(w1["composite"]["fits"])
            self.assertTrue(w1["composite"].get("wide_change_taken"))
            self.assertIn("wide_change_taken", w1["notes"])

    def test_p2_box_true_outside_count_orange_preview_ambiguous_no_draft_and_tiny_outline(self):
        """Point 2: true outside-box count & distinct preview colour, ambiguous box pays for no draft, tiny detection keeps outline."""
        h, w = 236, 336
        y, x = np.ogrid[:h, :w]
        src = np.full((h, w, 3), 170, np.uint8)
        box = (40, 50, 140, 160)
        first = (y > 62) & (y < 94) & (x > 47) & (x < 73)
        second = (y > 100) & (y < 141) & (x > 122) & (x < 180)
        tiny = (y >= 74) & (y < 78) & (x >= 69) & (x < 74)  # 20 px valid detection

        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp)
            source = stage / "source.png"
            Image.fromarray(src).save(source)

            def fake_multi(image, dest, **kwargs):
                Image.fromarray((first | second).astype(np.uint8) * 255).save(dest / "mask.png")
                return {"parts": [{"found": True, "mask": "mask.png"}]}

            with patch.object(segment, "segment_image", side_effect=fake_multi):
                mark, details = whole_edit.resolve_target_mask(source, (w, h), dest=stage, box=box, predictor=object())
                mark2, details2 = whole_edit.resolve_target_mask(
                    source, (w, h), dest=stage, box=box, predictor=object(), box_choice=2
                )
                # True outside-box pixel count matches actual returned mask pixels outside box
                actual_outside = int((mark2 & (x >= 140)).sum())
                self.assertEqual(details2["outside_box_pixels"], actual_outside)
                # Preview draws outside-box portion in its own distinct colour (orange, not grey)
                prev_im = np.asarray(remove_shared._draw_outline_preview(Image.fromarray(src).convert("RGBA"), mark2, details2))
                out_pix = prev_im[mark2 & (x >= 140)][..., :3]
                self.assertGreater(float((out_pix[:, 0].astype(int) - out_pix[:, 2].astype(int)).mean()), 40.0)

                # Ambiguous multi-thing box without box_choice returns numbered preview and NEVER pays for a draft
                with patch.object(lfs, "fill_behind", side_effect=AssertionError("must not pay for draft on ambiguous box")), \
                     patch("source_recipe.from_image", return_value=None):
                    primary = remove_shared.run(
                        {"kind": "edit", "operation": "remove", "keep_unchanged": True, "behind": "wall"},
                        stage / "ambig", Image.fromarray(src).convert("RGBA"), source, mark, details, None,
                    )
                    self.assertTrue(primary.is_file())
                    self.assertTrue((stage / "ambig" / "outline-preview.png").is_file())

            # Tiny 20-px valid detection keeps its own outline instead of reverting to 11,000-px rectangle
            def fake_tiny(image, dest, **kwargs):
                Image.fromarray(tiny.astype(np.uint8) * 255).save(dest / "mask.png")
                return {"parts": [{"found": True, "mask": "mask.png"}]}

            with patch.object(segment, "segment_image", side_effect=fake_tiny):
                sel, meta = whole_edit.resolve_target_mask(source, (w, h), dest=stage / "t", box=box, predictor=object())
                self.assertEqual(meta["source"], "sam3_box")
                self.assertLess(int(sel.sum()), 400)

    def test_join_one_thing_cut_by_a_rope_is_no_question_but_two_things_are(self):
        """A bollard behind a rope came back as five things, three of them specks, and no answer could mean all of it."""
        h, w = 200, 240
        y, x = np.mgrid[:h, :w]
        post = (x > 60) & (x < 110) & (y > 40) & (y < 160) & ~((y > 95) & (y < 105))   # two pieces under a rope
        other = (x > 150) & (x < 180) & (y > 40) & (y < 160)
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "src.png"
            Image.new("RGB", (w, h), (160, 150, 140)).save(source)

            def run(tag, things, **more):
                def seg_stub(image, out, **kwargs):
                    self.assertTrue(kwargs["instances"])
                    names = []
                    for n, m in enumerate([np.logical_or.reduce(things), *things]):
                        Image.fromarray(m.astype(np.uint8) * 255).save(Path(out) / f"m{n}.png")
                        names.append(f"m{n}.png")
                    return {"parts": [{"found": True, "mask": names[0], "method": "fake", "instances": [{"mask": q} for q in names[1:]]}]}

                with patch.object(segment, "segment_image", side_effect=seg_stub):
                    return whole_edit.resolve_target_mask(source, (w, h), "Remove it", Path(tmp) / tag, element="post",
                                                          box=[40, 20, 200, 180], predictor=object(), **more)

            mask, facts = run("one", [post])
            self.assertFalse(facts.get("multiple_in_box"), facts)
            self.assertTrue(np.asarray(mask)[post].all())
            _, facts = run("two", [post, other])
            self.assertEqual([c["pixels"] for c in facts["box_candidates"]], [int(post.sum()), int(other.sum())])
            mask, _ = run("first", [post, other], box_choice=1)
            self.assertTrue(np.asarray(mask)[post].all() and not np.asarray(mask)[other].any())

    def test_p3_fractional_neighbour_counted_once_smooth_at_half_and_reports_weight(self):
        """Point 3: 0.30 is 30% once, 0.49 vs 0.50 is smooth with no jump, 1.0 is exact source, report gives weight used."""
        h, w = 236, 336
        y, x = np.ogrid[:h, :w]
        target = (y > 103) & (y < 136) & (x > 35) & (x < 80)
        src = np.full((h, w, 3), 170, np.uint8)
        src[target] = [70, 100, 145]
        flat = np.full_like(src, 170)

        obs = {}
        for op in (0.30, 0.49, 0.50, 0.75, 1.0):
            alpha = target.astype(np.float32) * op
            out, plate, wts, facts = draft_join.join(
                Image.fromarray(src), Image.fromarray(flat), exclude=target, neighbours=alpha
            )
            px = np.asarray(out)[120, 45, :3].astype(float)
            raw_s = src[120, 45].astype(float)
            raw_p = np.asarray(plate)[120, 45, :3].astype(float)
            exp = np.rint(op * raw_s + (1.0 - op) * raw_p)
            self.assertLessEqual(float(np.max(np.abs(px - exp))), 2.0, f"opacity={op}: got {px} expected {exp}")
            self.assertLessEqual(abs(int(np.asarray(wts)[120, 45]) - round(op * 255)), 1)
            self.assertIn("neighbour_weight_used", facts)
            obs[op] = px
        # Smooth across 0.49 -> 0.50 (no sudden jump to full source!)
        self.assertLessEqual(float(np.max(np.abs(obs[0.50] - obs[0.49]))), 3.0)
        # The last step below the whole is a share like any other: it was the bare plate once (over 100 off).
        alpha = np.where(target, 254, 0).astype(np.uint8)
        out, plate, _, _ = draft_join.join(Image.fromarray(src), Image.fromarray(flat), exclude=target, neighbours=Image.fromarray(alpha))
        px, raw_p = np.asarray(out)[120, 45, :3].astype(float), np.asarray(plate)[120, 45, :3].astype(float)
        self.assertLessEqual(float(np.abs(px - (254 * src[120, 45].astype(float) + raw_p) / 255).max()), 2.0)
        # 1.0 is byte-exact source
        np.testing.assert_array_equal(obs[1.0].astype(np.uint8), src[120, 45])

    def test_p4_4k_thin_line_opposing_drift_measured_and_aligned_and_unmeasured_says_not_measured(self):
        """Point 4: 4K 1-px line with opposing +-6 px drift aligns at full res; unmeasured offset reports 'not measured'."""
        h, w = 1360, 4000
        base = np.empty((h, w, 3), np.uint8)
        base[:] = np.round(np.linspace(182, 213, w)).astype(np.uint8)[None, :, None]
        target = np.zeros((h, w), bool)
        target[530:830, 1100:2900] = True
        base[650, :] = (62, 65, 69)
        src = base.copy()
        src[target] = (150, 100, 85)
        draft = base.copy()
        draft[650:657, :] = base[649]
        offsets = np.rint(np.interp(np.arange(w), [0, 1500, 2500, w - 1], [6, 6, -6, -6])).astype(int)
        draft[650 + offsets, np.arange(w)] = (62, 65, 69)

        joined, _, _, jfacts = draft_join.join(Image.fromarray(src), Image.fromarray(draft), exclude=target)
        res = np.asarray(joined)
        for col in (1090, 1120, 2880, 2910):
            prof = res[630:680, col, :3].mean(axis=1)
            valley_y = 630 + int(np.argmin(prof))
            self.assertLessEqual(abs(valley_y - 650), 2, f"line broke at col={col}: y={valley_y}, facts={jfacts}")
        self.assertIsInstance(jfacts["border_bend_edge_before_px"], float)
        self.assertGreaterEqual(jfacts["border_bend_edge_before_px"], 4.0)

        # Flat sky with no lines says "not measured", never 0.0
        sky = np.full((200, 320, 3), (145, 175, 227), np.uint8)
        sky_src = sky.copy()
        sky_t = np.zeros((200, 320), bool)
        sky_t[60:140, 80:160] = True
        sky_src[sky_t] = (70, 90, 140)
        _, sky_facts = draft_join.align_thing(sky_src, sky, exclude=sky_t, ring_width=40, ground=False)
        self.assertEqual(sky_facts["edge_offset_before_px"], "not measured")
        self.assertEqual(sky_facts["edge_offset_after_px"], "not measured")

    def test_join_a_wire_that_stays_apart_never_counts_as_fitting(self):
        """The bend measured 40 px left at the border and the join still said fits: true."""
        y = np.arange(1200)[:, None]
        base = np.full((1200, 1600, 3), 175, np.uint8)
        base[:, 800] = 45
        target = np.zeros((1200, 1600), bool)
        target[400:800, 500:1100] = True
        src = base.copy()
        src[target] = (150, 80, 60)
        for off in (40, 0):
            draft = np.full_like(base, 175)
            draft[y[:600, 0], 800 + off] = 45
            draft[y[600:, 0], 800 - off] = 45
            facts = draft_join.join(Image.fromarray(src), Image.fromarray(draft), exclude=target)[3]
            self.assertEqual((facts["fits"], facts["line_border_fits"]), (off == 0, off == 0), facts)

    def test_p5_pixel_art_uses_detect_fill_style_caller_override_and_nearest_from_first_resize(self):
        """Point 5: antialiased poster bends normally, caller field wins, and true pixel art keeps 0 off-palette from first resize."""
        # 5a. Antialiased poster bends normally (not misclassified as pixel art)
        h, w = 384, 720
        y, x = np.mgrid[:h, :w].astype(np.float32)
        base = np.full((h, w, 3), (212, 207, 200), np.uint8)
        for cx, cy, r in [(165, 122, 38), (251, 241, 53), (360, 100, 25), (394, 270, 39), (480, 320, 52)]:
            cv2.circle(base, (cx, cy), r, (46, 63, 101), -1, cv2.LINE_AA)
        cv2.line(base, (28, 312), (593, 98), (30, 50, 100), 3, cv2.LINE_AA)
        drift = 3.4 + 7.2 * np.sin(2 * np.pi * y / h)
        draft = cv2.remap(base, x + drift, y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT_101)
        target = (x > 245) & (x < 362) & (y > 68) & (y < 296)
        src = base.copy()
        src[target] = (135, 68, 47)
        _, facts_aa = draft_join.align_thing(src, draft, ground=False, exclude=target, ring_width=95)
        self.assertFalse(facts_aa["pixel_art_protected"])
        self.assertTrue(facts_aa["used_local"])
        # Caller override wins
        _, facts_ov = draft_join.align_thing(src, draft, ground=False, exclude=target, ring_width=95, pixel_art=True)
        self.assertTrue(facts_ov["pixel_art_protected"])

        # 5b. True pixel art 64x64 draft resized to 128x128 source introduces 0 off-palette pixels
        py, px = np.ogrid[:64, :64]
        bg = np.zeros((64, 64, 3), dtype=np.uint8)
        bg[((py // 2 + px // 2) % 2) == 0] = (110, 160, 200)
        src128 = np.repeat(np.repeat(bg, 2, axis=0), 2, axis=1)
        thing = np.zeros((128, 128), bool)
        thing[39:80, 42:83] = True
        src128[thing] = (218, 70, 38)
        for pixels in (
            np.asarray(draft_join.align_thing(Image.fromarray(src128), Image.fromarray(bg), exclude=thing, ring_width=30, ground=False)[0]),
            np.asarray(draft_join.join(Image.fromarray(src128), Image.fromarray(bg), exclude=thing)[0])[..., :3],
        ):
            novel = np.any(pixels, axis=2) & np.any(pixels != [110, 160, 200], axis=2) & np.any(pixels != [218, 70, 38], axis=2)
            self.assertEqual(int(novel.sum()), 0)

    def test_small1_disjoint_areas_same_label_allowed(self):
        """Small 1: overlap is decided by areas, not equal names."""
        src = np.full((128, 128, 3), 170, np.uint8)
        target = np.zeros((128, 128), bool)
        target[50:80, 50:80] = True
        src[target] = (80, 40, 40)
        stay = [13, 22, 26, 38]
        go = [41, 22, 56, 38]

        class ReachedDraft(Exception):
            pass

        with tempfile.TemporaryDirectory() as tmp:
            sp = Path(tmp) / "src.png"
            Image.fromarray(src).save(sp)
            # Contract accepts same label on disjoint boxes
            step = {
                "id": "rm", "kind": "edit", "operation": "remove", "keep_unchanged": True,
                "input": str(sp), "behind": "wall", "prompt": "Remove.", "seed": 17,
                "box": [50, 50, 80, 80],
                "neighbours": [{"name": "leg", "box": stay}],
                "goes_too": [{"name": "leg", "box": go}],
            }
            contract.step(step, {}, Path)
            # fill_behind accepts same label on disjoint boxes (reaches runner!)
            with self.assertRaises(ReachedDraft):
                lfs.fill_behind(
                    src, target, "target", stage=Path(tmp) / "s",
                    neighbours={"name": "leg", "box": stay},
                    goes_too={"name": "leg", "box": go},
                    runner=lambda *a: (_ for _ in ()).throw(ReachedDraft()),
                )

    def test_evened_changes_only_opaque_draft_paint_before_grain(self):
        rgb = np.full((112, 168, 3), (181, 177, 162), np.uint8)
        cover = np.zeros(rgb.shape[:2], bool)
        cover[33:80, 38:126] = True
        source = rgb.copy()
        source[cover] = (55, 68, 89)
        draft = rgb.copy()
        offset = cv2.dilate(cover.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
        draft[offset] -= 7
        alpha = np.full(cover.shape, 255, np.uint8)
        alpha[52:58, 70:80] = 128
        protect = np.zeros_like(cover)
        protect[61:65, 102:106] = True
        stays = np.zeros_like(alpha)
        stays[38:45, 46:55] = 96
        images = Image.fromarray(np.dstack((source, alpha))), Image.fromarray(draft)
        options = dict(exclude=cover, old_target=cover, protect=protect, neighbours=stays,
                       confirmed_remove=True, follow_connected=True)

        with patch.object(draft_join, "evened", side_effect=lambda image, *args, **kwargs: image):
            before, _, weights0, _ = draft_join.join(*images, pixel_art=False, **options)
        before_grain = []

        def capture_grain_input(source, matched, image, painted, staying):
            before_grain.append(image.copy())

        with patch.object(draft_join, "_restore_painted_grain", side_effect=capture_grain_input):
            after, _, weights1, _ = draft_join.join(*images, pixel_art=False, **options)

        changed = np.any(np.asarray(before) != np.asarray(after), axis=2)
        allowed = (np.asarray(weights0) < 255) & ~protect & (alpha == 255) & (stays == 0)
        self.assertTrue(changed.any())
        self.assertFalse(changed[~allowed].any())
        np.testing.assert_array_equal(np.asarray(weights0), np.asarray(weights1))
        np.testing.assert_array_equal(np.asarray(after)[..., 3], alpha)
        np.testing.assert_array_equal(before_grain[0], np.asarray(after))

    def test_evened_pixel_art_keeps_whole_cells_and_ground_colours(self):
        size = 4
        y, x = np.ogrid[:96, :128]
        palette = np.array([(181, 177, 162), (143, 128, 101)], dtype=np.uint8)
        ground = palette[(y // size + x // size) % len(palette)]
        cover = (32 <= y) & (y < 64) & (44 <= x) & (x < 84)
        source = ground.copy()
        source[cover] = (55, 68, 89)
        draft = ground.copy()
        # One off-colour pixel per painted cell should not survive the join.
        draft[cover & (y % size == 0) & (x % size == 0)] -= 7

        joined, _, _, _ = draft_join.join(Image.fromarray(source), Image.fromarray(draft),
                                           exclude=cover, old_target=cover, pixel_art=True,
                                           confirmed_remove=True, follow_connected=True)
        rgb = np.asarray(joined)[..., :3]
        cells = rgb[::size, ::size]
        whole = cells.repeat(size, axis=0).repeat(size, axis=1)
        np.testing.assert_array_equal(rgb, whole)
        np.testing.assert_array_equal(np.unique(rgb[cover], axis=0), np.unique(palette, axis=0))
        np.testing.assert_array_equal(rgb[~cover], source[~cover])

    def test_evened_draft_is_mixed_with_the_existing_source_share(self):
        draft = np.full((128, 192, 3), 170, np.uint8)
        cover = np.zeros(draft.shape[:2], bool)
        cover[46:90, 62:133] = True
        source = draft.copy()
        source[cover] = (44, 60, 72)
        options = dict(exclude=cover, old_target=cover, confirmed_remove=True,
                       follow_connected=True, pixel_art=False)
        blend = draft_join._blend
        seam_border = draft_join._seam_border
        measured = {}

        def with_feather(*args, **kwargs):
            result, outer, signed, feather, *facts = seam_border(*args, **kwargs)
            taken = result["take_draft"]
            rim = (cv2.dilate(taken.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ~taken
            outer[rim] = False
            signed[rim] = 1
            return result, outer, signed, feather, *facts

        def capture_blend(source, plate, weights, *args, **kwargs):
            measured.setdefault("plates", []).append(plate.copy())
            measured["weights"] = weights
            measured["blend"] = blend(source, plate, weights, *args, **kwargs)
            return measured["blend"].copy()

        def lift_draft_tone(image, own, matched, *, seen, findings):
            corrected = image.copy()
            corrected[own] += 8
            measured["corrected"] = corrected
            measured["paint"] = own
            return corrected

        images = Image.fromarray(source), Image.fromarray(draft)
        with (patch.object(draft_join, "_seam_border", side_effect=with_feather),
              patch.object(draft_join, "evened", side_effect=lambda image, *args, **kwargs: image)):
            _, _, base_weights, _ = draft_join.join(*images, **options)
        with (patch.object(draft_join, "_seam_border", side_effect=with_feather),
              patch.object(draft_join, "_blend", side_effect=capture_blend),
              patch.object(draft_join, "evened", side_effect=lift_draft_tone),
              patch.object(draft_join, "_restore_painted_grain")):
            result, _, weights, _ = draft_join.join(*images, **options)
        share = measured["weights"]
        mixed = measured["paint"] & (share > 0) & (share < .996)
        self.assertTrue(mixed.any())
        rgb = np.asarray(result)[..., :3]
        np.testing.assert_array_equal(weights, base_weights)
        np.testing.assert_array_equal(rgb[share == 1], source[share == 1])
        self.assertEqual(len(measured["plates"]), 1)
        np.testing.assert_array_equal(measured["plates"][0][mixed, :3], measured["corrected"][mixed])
        np.testing.assert_array_equal(rgb[mixed], measured["blend"][mixed, :3])

    def test_repaired_ink_uses_source_coverage_on_either_ground(self):
        source = np.full((32, 40, 3), 200, np.uint8)
        ink = np.zeros(source.shape[:2], bool)
        ink[:, 18:22] = True
        source[ink] = 20
        source[:, 17] = 110
        exposed = np.zeros_like(ink)
        exposed[:, 17] = True
        ground = np.ones_like(ink)
        ground[:, 16:24] = False
        draft = np.full_like(source, 200)
        draft[16:] = (100, 150, 200)
        y, x, front, share, same = draft_join._outline_fringe(source, draft, ink, ground, exposed)
        np.testing.assert_array_equal(x, 17)
        np.testing.assert_array_equal(front, 20)
        np.testing.assert_array_equal(share, .5)
        np.testing.assert_array_equal(same, y < 16)

    def test_outline_does_not_refill_hair_gaps_or_a_pillars_removed_shadow(self):
        shape = (512, 512)
        kept = np.zeros(shape, bool)
        kept[125:142, 120:312] = True
        for x in range(120, 312, 8):
            kept[142:320, x:x+3] = True
        source = np.full((*shape, 3), 175, np.uint8)
        source[142:320, 120:312] = (55, 48, 45)
        source[kept] = (40, 35, 32)
        named = np.zeros(shape, bool)
        named[320:365, 120:312] = True
        exposed = np.zeros(shape, bool)
        exposed[142:365, 120:312] = True
        draft = np.full_like(source, 175)
        restored, fringes = draft_join._staying_outline(source, draft, kept, named, exposed)
        self.assertFalse(restored.any())
        self.assertFalse(fringes)

        rng = np.random.default_rng(19)
        pillar = np.zeros(shape, bool)
        pillar[130:331, 120:200] = True
        shadow = np.zeros(shape, bool)
        shadow[170:301, 200:324] = True
        source.fill(175)
        source[pillar] = 35 + rng.integers(-8, 9, (pillar.sum(), 1))
        source[shadow] = 38 + rng.integers(-6, 7, (shadow.sum(), 1))
        draft = source.copy()
        draft[shadow] = 175
        for kept in (pillar, cv2.erode(pillar.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0):
            restored, fringes = draft_join._staying_outline(source, draft, kept, named, shadow | pillar)
            self.assertFalse((restored & shadow).any())
            self.assertFalse(any(shadow[y, x].any() for y, x, _, _ in fringes))

    def test_shadow_note_needs_original_darkness_attached_to_a_keeper(self):
        source = np.full((256, 256, 3), 170, np.uint8)
        keep = np.zeros(source.shape[:2], bool)
        take, named = keep.copy(), keep.copy()
        keep[70:190, 40:100] = True
        take[70:190, 95:230] = True
        named[125:192, 165:194] = True
        source[keep] = 100
        self.assertFalse(draft_join._touching_shade(source, source + 10, take, named, keep))
        draft = source.copy()
        draft[take & ~keep] += 10
        self.assertFalse(draft_join._touching_shade(source, draft, take, named, keep))
        draft = source.copy()
        source[146:174, 104:165] -= 25
        self.assertFalse(draft_join._touching_shade(source, draft, take, named, keep))
        source[146:174, 104:165] += 25
        source[141:174, 100:144] -= 25
        self.assertTrue(draft_join._touching_shade(source, draft, take, named, keep))

    def test_skipped_border_tone_is_a_finding_without_a_correction(self):
        painted = np.zeros((110, 110), bool)
        painted[30:80, 30:80] = True
        for level, sparse in ((10, True), (14, False), (80, False)):
            draft = np.full((*painted.shape, 3), 160, np.uint8)
            plate = draft.copy()
            plate[~painted] += level
            seen = ~painted
            if sparse:
                seen = np.zeros_like(painted)
                seen[29, 31:39] = True
                seen[80, 71:79] = True
            findings = []
            np.testing.assert_array_equal(draft_join.evened(plate, painted, draft, seen=seen, findings=findings), plate)
            expected = [] if level == 80 else [{"box": [30, 30, 80, 80], "step": level}]
            self.assertEqual(findings, expected)

    def test_legacy_evened_accepts_grey_without_a_matched_draft(self):
        grey = np.full((110, 110), 150, np.uint8)
        painted = np.zeros(grey.shape, bool)
        painted[30:80, 30:80] = True
        grey[painted] = 140
        rgb = np.repeat(grey[..., None], 3, axis=2)
        result = draft_join.evened(grey, painted)
        np.testing.assert_array_equal(result, draft_join.evened(rgb, painted)[..., 0])
        self.assertGreater(result[54, 54], grey[54, 54])

    def test_evened_samples_the_same_material_at_a_drawn_edge(self):
        draft = np.full((110, 160, 3), (178, 166, 145), np.uint8)
        draft[:, :55] = (194, 143, 124)
        cover = np.zeros(draft.shape[:2], bool)
        cover[25:85, 55:130] = True
        # Across this edge the box and wall have very different colours,
        # but the red in the source agrees with the red in the draft.
        self.assertFalse(np.array_equal(draft_join.evened(draft, cover), draft))
        source = draft.copy()
        source[cover] = (41, 62, 79)
        joined, _, _, _ = draft_join.join(
            Image.fromarray(source), Image.fromarray(draft), exclude=cover, old_target=cover,
            confirmed_remove=True, follow_connected=True, pixel_art=False,
        )
        np.testing.assert_array_equal(np.asarray(joined)[..., :3], draft)

    def test_wall_grain_restored_through_tight_and_connected_joins(self):
        rng = np.random.default_rng(101)
        paper = (171 + rng.integers(-2, 3, (160, 220, 1))).astype(np.uint8)
        source = np.repeat(paper, 3, axis=2)
        draft = np.full_like(source, 171)
        cover = np.zeros(source.shape[:2], bool)
        cover[48:115, 60:160] = True
        source[cover] = (185, 69, 32)
        alpha = np.full(cover.shape, 255, np.uint8)
        alpha[:, :48] = 0
        source = np.dstack((source, alpha))
        source[alpha == 0, :3] = 220
        for wider in (False, True):
            with self.subTest(follow_connected=wider):
                image, _, weights, _ = draft_join.join(
                    Image.fromarray(source), Image.fromarray(draft), exclude=cover,
                    old_target=cover, confirmed_remove=True, follow_connected=wider, pixel_art=False,
                )
                result = np.asarray(image)
                self.assertGreater(result[55:108, 68:152, 0].std(), .65)
                np.testing.assert_array_equal(result[..., 3], alpha)
                np.testing.assert_array_equal(result[np.asarray(weights) == 255], source[np.asarray(weights) == 255])

    def test_grain_preserves_paper_fibres_and_leaves_drafted_panel(self):
        rng = np.random.default_rng(101)
        tones = (177 + rng.integers(-2, 3, (160, 1, 1))).astype(np.uint8)
        source = np.broadcast_to(tones, (160, 220, 3)).copy()
        y, x = np.ogrid[:160, :220]
        cover = (y >= 48) & (y < 115) & (x >= 60) & (x < 160)
        source[cover] = (185, 69, 32)
        draft = np.full_like(source, 171)
        panel = (y >= 69) & (y < 96) & (x >= 97) & (x < 126)
        feather = cv2.GaussianBlur(panel.astype(np.float32), (9, 9), 1.6)
        draft = np.rint(draft + feather[..., None] * (21, 15, 8)).astype(np.uint8)
        images = Image.fromarray(source), Image.fromarray(draft)
        options = dict(exclude=cover, confirmed_remove=True, pixel_art=False)

        with patch.object(draft_join, "_restore_painted_grain", return_value=None):
            bare, _, bare_weight, _ = draft_join.join(*images, **options)
        joined, _, weight, _ = draft_join.join(*images, **options)
        delta = np.asarray(joined)[..., 0].astype(np.int16) - np.asarray(bare)[..., 0]
        patch_delta = delta[56:105, 67:89]
        correlation = np.corrcoef(patch_delta[:, :-1].ravel(), patch_delta[:, 1:].ravel())[0, 1]

        np.testing.assert_array_equal(np.asarray(weight), np.asarray(bare_weight))
        np.testing.assert_array_equal(np.asarray(joined)[panel], np.asarray(bare)[panel])
        self.assertGreater(patch_delta.std(), .55)
        self.assertGreater(correlation, .6)

    def test_flat_removal_preserves_pale_person_inside_arch(self):
        canvas = (160, 220)
        removed = np.zeros(canvas, bool)
        removed[22:135, 43:181] = True
        removed[35:121, 52:172] = False
        shirt = np.zeros(canvas, bool)
        shirt[67:113, 91:123] = True
        source = np.full((*canvas, 3), 178, np.uint8)
        source[removed] = (51, 57, 68)
        source[49:67, 98:114] = (110, 85, 70)
        source[shirt] = (186, 183, 176)
        draft = np.full_like(source, 178)

        joined, _, weights, _ = draft_join.join(
            Image.fromarray(source), Image.fromarray(draft), exclude=removed,
            old_target=removed, confirmed_remove=True, follow_connected=True, pixel_art=False,
        )

        self.assertTrue((np.asarray(weights)[shirt] == 255).all())
        np.testing.assert_array_equal(np.asarray(joined)[shirt, :3], source[shirt])

    def test_p4b_4k_upright_and_slanted_wires_fullres_verify_and_broken_line_note(self):
        """Point 4b: 4000x3000 upright + slanted wires align <=1 px at all borders; broken border lines note it on sheet."""
        h, w = 3000, 4000
        y, x = np.mgrid[:h, :w].astype(np.float32)
        base = np.repeat((170 + 40 * y / h + 20 * x / w)[..., None], 3, -1).round().astype(np.uint8)
        base[:, 1900] = 50
        cv2.line(base, (0, 900), (3999, 1900), (45, 45, 45), 1)
        target = np.zeros((h, w), bool)
        target[1000:2000, 1400:2600] = True
        src = base.copy()
        src[target] = (160, 90, 70)
        dx = np.interp(y[:, 0], [0, 900, 2100, h - 1], [5, 5, -5, -5])[:, None]
        dy = -np.interp(x[0], [0, 1300, 2700, w - 1], [-4, -4, 4, 4])[None]
        draft = cv2.remap(base, (x - dx).astype(np.float32), (y - dy).astype(np.float32), cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)

        joined, _, _, facts = draft_join.join(Image.fromarray(src), Image.fromarray(draft), exclude=target)
        j0 = np.asarray(joined)[..., 0].astype(int)
        for row in (960, 985, 1003, 1015, 1985, 2003, 2015):
            off = int(j0[row, 1860:1940].argmin()) - 40
            self.assertLessEqual(abs(off), 1, f"vertical wire broken at row {row}: off={off}")
        for col in (1360, 1385, 1405, 2580, 2604, 2620):
            v = int(round(900 + col * 1000 / 3999))
            off = int(j0[v - 30:v + 30, col].argmin()) - 30
            self.assertLessEqual(abs(off), 1, f"slanted wire broken at col {col}: off={off}")
        self.assertTrue(facts["border_bend_used"])
        self.assertLessEqual(facts["border_bend_edge_after_px"], 1.0)

        # When a crossing line at a border still does not meet (opposing drift unbent), sheet candidate carries "line_border_broken"
        sh, sw = 320, 480
        b2 = np.full((sh, sw, 3), 210, np.uint8)
        b2[160:162, :] = 40
        s2 = b2.copy()
        t2 = np.zeros((sh, sw), bool)
        t2[110:210, 180:300] = True
        s2[t2] = (160, 90, 70)
        d2 = np.full((sh, sw, 3), 210, np.uint8)
        d2[152:154, :240] = 40   # -8 px on left
        d2[168:170, 240:] = 40   # +8 px on right (opposing: global registration cannot fix it)
        with tempfile.TemporaryDirectory() as tmp:
            p_raw = Path(tmp) / "raw.png"
            Image.fromarray(d2).save(p_raw)
            alignment_facts = {
                "used_global": False, "used_local": False, "ring_nothing_in_common": False,
                "local_warp_p90_px": 0.0, "local_warp_max_px": 0.0,
                "edge_offset_before_px": "not measured", "edge_offset_after_px": "not measured",
                "line_corr_before": 0.0, "line_corr_after": 0.0, "jacobian_min": 1.0,
            }
            def no_alignment(_, draft, **options):
                result = (draft, alignment_facts)
                return (*result, None) if options.get("return_map") else result

            with patch.object(draft_join, "align_thing", side_effect=no_alignment):
                cands, failed, _ = lfs._join_and_collect_candidates(
                    s2, t2, "box", {"whole_1": (d2, None, "whole", 1)}, {"whole_1": str(p_raw)},
                    style_info={"style_mode": "general"}, include_unfit=True,
                    work_dir=Path(tmp), engines={"whole_1": "klein"}, draft_boxes={"whole_1": None},
                )
            self.assertTrue(cands)
            tight_c = next((c for c in cands if c["id"] == "whole_1_tight_join"), cands[0])
            self.assertFalse(tight_c["composite"]["line_border_fits"])
            self.assertIn("line_border_broken", tight_c["notes"])

    def test_a_buoy_lost_with_the_rope_is_said_and_stays_when_named(self):
        """goes_too names the rope; the draft lost the buoy at its end as well. The close cut must say so."""
        yy, xx = np.mgrid[:600, :800]
        ground = np.full((600, 800, 3), 205, np.uint8)
        thing, rope = np.zeros((600, 800), bool), np.zeros((600, 800), bool)
        thing[150:550, 60:360] = True
        rope[340:352, 360:640] = True
        buoy = (xx - 670) ** 2 + (yy - 346) ** 2 < 36 ** 2
        before = ground.copy()
        before[thing], before[rope], before[buoy] = (40, 40, 45), (150, 120, 60), (220, 40, 30)
        ask = dict(exclude=thing, goes_too=rope, follow_connected=False, pixel_art=False)
        images = Image.fromarray(before), Image.fromarray(ground)
        _, _, _, facts = draft_join.join(*images, **ask)
        self.assertTrue(facts["far_change_taken"], facts["far_change_pixels"])
        self.assertTrue(any(b["box"][0] <= 690 <= b["box"][2] for b in facts["far_change_boxes"]))
        joined, _, _, _ = draft_join.join(*images, neighbours=buoy, **ask)
        self.assertLessEqual(int(np.abs(np.asarray(joined)[buoy][:, :3].astype(int) - before[buoy]).max()), 1)

    def test_no_fitting_answer_and_a_neighbour_gone_gives_the_close_cut(self):
        """The model wiped out the thing beside the cart too: when nothing fits, that answer is not the one given."""
        def row(name, tight, wide, ring):
            return {"id": name, "mode": "whole", "join_variant": "tight" if tight else "connected",
                    "composite": {"fits": False, "wide_change_taken": wide, "ring_mad": ring}}
        wide = [row("whole_1", False, True, 5), row("whole_1_tight_join", True, False, 30), row("whole_2", False, True, 4),
                row("whole_2_tight_join", True, False, 20)]
        self.assertEqual(min(wide, key=lfs._candidate_sort_key)["id"], "whole_2_tight_join")
        near = [row("whole_1", False, False, 5), *wide[1:]]
        self.assertEqual(min(near, key=lfs._candidate_sort_key)["id"], "whole_1")

    def test_small2_rectangle_outline_only_with_element_label_needs_no_card(self):
        """Small 2: explicit rectangle + outline_only with an element label runs on CPU with 0 VRAM."""
        outline = {
            "kind": "edit", "keep_unchanged": True, "outline_only": True,
            "box": [40, 50, 140, 160], "box_mode": "rectangle", "element": "label only",
        }
        backend = steer.backend(outline)
        self.assertEqual(backend, "cpu")
        self.assertFalse(job_fit.needs_card(outline))
        _, vram, _ = job_fit.declarations(outline, backend)
        self.assertFalse(vram)


if __name__ == "__main__":
    unittest.main()
