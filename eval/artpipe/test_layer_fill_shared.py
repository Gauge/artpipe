"""Unit tests for `layer_fill_shared` & `layer_fill_flat_pixel`: choice flow, unattended mode, pixel/flat routing, 4K memory."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tools/artpipe"))

import layer_fill
import layer_fill_flat_pixel as lffp
import layer_fill_model
import layer_fill_shared as lfs


def _make_striped_scene(h=256, w=256):
    """Continuous textured scene (rich continuous-tone variation + smooth sky band at top)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rng = np.random.default_rng(42)
    bg = np.zeros((h, w, 3), dtype=np.float32)
    sky = yy < h // 3
    bg[..., 0] = 140 + 48 * np.sin(xx * 0.21 + yy * 0.19) + 34 * np.cos(xx * 0.09 - yy * 0.13) + rng.normal(0, 6, (h, w))
    bg[..., 1] = 135 + 44 * np.sin(xx * 0.17 - yy * 0.23) + 30 * np.sin(xx * 0.11 + yy * 0.07) + rng.normal(0, 6, (h, w))
    bg[..., 2] = 120 + 42 * np.cos(xx * 0.25 - yy * 0.15) + 28 * np.cos(xx * 0.06 + yy * 0.17) + rng.normal(0, 6, (h, w))
    bg[sky, 0] = 130 + (yy[sky] / (h // 3)) * 35
    bg[sky, 1] = 175 + (yy[sky] / (h // 3)) * 20
    bg[sky, 2] = 225 - (xx[sky] / w) * 20
    return np.clip(np.rint(bg), 0, 255).astype(np.uint8)


def _add_box_object(bg, y0, y1, x0, x1, colour=(210, 45, 35)):
    src = bg.copy()
    src[y0:y1, x0:x1] = colour
    for dy in range(4, y1 - y0 - 4, 8):
        src[y0 + dy:y0 + dy + 2, x0 + 4:x1 - 4] = (60, 20, 20)
    mask = np.zeros(bg.shape[:2], dtype=bool)
    mask[y0:y1, x0:x1] = True
    return src, mask


def _make_pixel_art_scene(grid_w=48, grid_h=48, cell=4):
    """Exact cell-aligned pixel art checkerboard with 6-colour palette + foreground red chest."""
    pal = np.array([
        [45, 52, 68],
        [72, 82, 102],
        [118, 128, 148],
        [168, 152, 118],
        [204, 186, 142],
        [195, 42, 38],
    ], dtype=np.uint8)
    grid = np.zeros((grid_h, grid_w, 3), dtype=np.uint8)
    for y in range(grid_h):
        for x in range(grid_w):
            if y < grid_h // 2:
                grid[y, x] = pal[0] if ((x // 2 + y // 2) % 2 == 0) else pal[1]
                if y % 3 == 0:
                    grid[y, x] = pal[2]
            else:
                grid[y, x] = pal[3] if ((x + y) % 2 == 0) else pal[4]
    bg = np.repeat(np.repeat(grid, cell, axis=0), cell, axis=1)
    src_grid = grid.copy()
    src_grid[26:38, 18:30] = pal[5]
    src = np.repeat(np.repeat(src_grid, cell, axis=0), cell, axis=1)
    mask = np.zeros(bg.shape[:2], dtype=bool)
    mask[26 * cell:38 * cell, 18 * cell:30 * cell] = True
    return bg, src, mask, pal


def _make_flat_vector_scene(h=256, w=256):
    """Crisp flat vector striped wall + floor with strictly solid colours and orange box in front."""
    bg = np.zeros((h, w, 3), dtype=np.uint8)
    # Horizontal solid teal/cream tiles separated by 2px dark grout
    for row in range(0, h, 32):
        col = (40, 140, 138) if ((row // 32) % 2 == 0) else (244, 238, 214)
        bg[row:min(h, row + 30), :] = col
        bg[min(h, row + 30):min(h, row + 32), :] = (24, 52, 56)
    for x in range(0, w, 48):
        bg[:, x:min(w, x + 2)] = (24, 52, 56)
    src = bg.copy()
    src[96:192, 88:172] = (232, 108, 28)
    mask = np.zeros((h, w), dtype=bool)
    mask[96:192, 88:172] = True
    return bg, src, mask


class SharedFillTests(unittest.TestCase):
    def test_numbered_loss_excludes_shadow_and_answered_masks(self):
        source = np.full((160, 180, 3), (135, 120, 100), np.uint8)
        target, paper, shade = (np.zeros(source.shape[:2], bool) for _ in range(3))
        target[47:101, 68:113] = True
        paper[91:121, 98:153] = True
        paper &= ~target
        shade[50:77, 108:156] = True
        shade &= ~target
        source[target] = (40, 100, 150)
        source[paper] = (245, 238, 226)
        source[shade] = (95, 84, 70)
        draft = np.full_like(source, (135, 120, 100))
        findings = lfs.also_gone(source, draft, target, origin=(100, 200))
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0]["number"], 1)
        box = findings[0]["box"]
        self.assertTrue(195 <= box[0] < 220 and 289 <= box[1] < 304)
        self.assertIn("also gone in this draft: P1", findings[0]["say"])
        self.assertEqual(lfs.also_gone(source, draft, target, excluded=paper), [])
        self.assertEqual(lfs.also_gone(source, draft, target, taken=target | shade), [])
        self.assertEqual(lfs.also_gone(source, source - 12, target), [])

    def test_also_gone_does_not_choose_even_over_hole_or_fallback(self):
        note = "also gone in this draft: P1 [1, 2, 3, 4]"
        clean = {"id": "clean-hole", "way": "hole", "notes": ["visible_band"], "composite": {"fits": True}}
        loss = {"id": "words-loss", "way": "words", "notes": [note],
                "composite": {"fits": True, "also_gone": [{"number": 1}]}}
        left = {"id": "words-stayed", "way": "words", "notes": ["thing_stayed"], "composite": {"fits": True}}
        self.assertEqual(lfs.unattended_decision([left, loss, clean], show_target="both")["proposal"], "words-loss")
        self.assertIs(min([clean, loss], key=lfs._candidate_sort_key), loss)
        self.assertEqual(lfs.unattended_decision([loss])["proposal"], "words-loss")

    def test_also_gone_compensates_gain_and_respects_source_alpha(self):
        source = np.full((160, 180, 3), (135, 120, 100), np.uint8)
        source[91:126, 98:155] = (235, 140, 35)
        source[47:101, 68:93] = (40, 100, 150)
        target = np.zeros(source.shape[:2], bool)
        target[47:101, 68:93] = True
        draft = np.rint(source * (0.55, 0.70, 0.60) + (18, 4, 2)).astype(np.uint8)
        draft[target] = draft[0, 0]
        self.assertEqual(lfs.also_gone(source, draft, target), [])
        missing = draft.copy()
        missing[91:126, 98:155] = missing[0, 0]
        self.assertEqual(len(lfs.also_gone(source, missing, target)), 1)
        for opacity in (0, 100):
            alpha = np.full(target.shape, 255, np.uint8)
            alpha[91:126, 98:155] = opacity
            rgba = np.dstack((source, alpha))
            self.assertEqual(lfs.also_gone(rgba, missing, target), [])
            _, _, stats = lfs.composite_wide_soft(rgba, missing, target,
                                                   follow_connected=True, confirmed_remove=True)
            self.assertFalse(stats.get("also_gone"))

    def test_saved_rejoin_carries_translucent_source_for_notes(self):
        draft = np.full((140, 160, 3), (128, 110, 94), np.uint8)
        source = draft.copy()
        target = np.zeros(source.shape[:2], bool)
        target[45:108, 45:95] = True
        source[target] = (36, 50, 180)
        source[91:120, 95:139] = (248, 236, 225)
        alpha = np.full(target.shape, 255, np.uint8)
        alpha[91:120, 95:139] = 90
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "candidates").mkdir()
            Image.fromarray(source).save(folder / "source.png")
            Image.fromarray(target.astype(np.uint8) * 255).save(folder / "target.png")
            Image.fromarray(draft).save(folder / "candidates/whole_1-raw.png")
            (folder / "removal.json").write_text(json.dumps({
                "label": "target", "target_mask": "target.png",
                "candidates": [{"id": "whole_1", "mode": "whole", "seed": 17}],
            }))
            first = lfs.rejoin_behind(folder, source=np.dstack((source, alpha)), stage=folder / "first",
                                      confirmed_remove=True, pixel_art=False)
            second = lfs.rejoin_behind(first, stage=folder / "second", confirmed_remove=True, pixel_art=False)
            self.assertTrue(first["candidates"] and second["candidates"])
            for result in (first, second):
                self.assertTrue(all(not c["composite"].get("also_gone") for c in result["candidates"]))
            np.testing.assert_array_equal(np.asarray(Image.open(folder / "second/source-alpha.png")), alpha)

    def test_solid_colour_left_in_raw_draft_is_not_proposed(self):
        h, w = 64, 64
        source = np.full((h, w, 3), 180, dtype=np.uint8)
        target = np.zeros((h, w), bool)
        target[26:42, 22:40] = True
        source[target] = (155, 90, 60)
        _, hole = lfs.paint_removal_hole(source, target)
        marked, _ = lfs._colour_removal_hole(source, hole)
        clean = np.full_like(source, 180)
        with tempfile.TemporaryDirectory() as tmp:
            kinds = {"hole_colour_whole_2": (marked, None, "whole", 2),
                     "hole_whole_1": (clean, None, "whole", 1)}
            paths = {key: key + ".png" for key in kinds}
            candidates, _, _ = lfs._join_and_collect_candidates(
                source, target, "tile", kinds, paths, style_info={"style_mode": "general"},
                confirmed_remove=True, engines=dict.fromkeys(kinds, "klein"),
                draft_boxes=dict.fromkeys(kinds), work_dir=Path(tmp), hole_marker=marked,
            )
        self.assertEqual(candidates[0]["id"], "hole_whole_1")
        self.assertTrue(any("hole_colour_remains" in c["notes"] and not c["passed"] for c in candidates))
        self.assertEqual(lfs.unattended_decision(candidates, show_target="hole")["proposal"], "hole_whole_1")
        flagged = [c for c in candidates if c["id"].startswith("hole_colour_")]
        self.assertIsNone(lfs.unattended_decision(flagged, show_target="hole")["proposal"])

    def test_softened_or_scene_coloured_marker_is_advisory(self):
        source = np.full((80, 80, 3), 180, dtype=np.uint8)
        hole = np.zeros(source.shape[:2], bool)
        hole[10:70, 10:70] = True
        for shade in ((240, 120, 240), (230, 110, 220), (120, 10, 120)):
            draft = source.copy()
            draft[hole] = shade
            with self.subTest(shade=shade):
                self.assertEqual(lfs._remaining_hole_colour(source, draft, hole, (255, 0, 255)),
                                 ("possible_hole_colour_remains", 3600))
        draft[hole] = (255, 0, 255)
        self.assertEqual(lfs._remaining_hole_colour(source, draft, hole, (255, 0, 255)), ("hole_colour_remains", 3600))
        source[hole] = (250, 5, 250)                # the thing itself had that colour
        self.assertEqual(lfs._remaining_hole_colour(source, draft, hole, (255, 0, 255)), ("possible_hole_colour_remains", 3600))

    def test_a_marker_that_the_model_repainted_is_found_and_real_magenta_is_not(self):
        source = np.full((80, 80, 3), 180, dtype=np.uint8)
        hole = np.zeros(source.shape[:2], bool)
        hole[10:70, 10:70] = True
        flowers = source.copy()
        flowers[2:8, 2:40] = (225, 40, 200)
        for shade in ((244, 17, 233), (236, 78, 226), (165, 20, 132)):
            draft = source.copy()
            draft[12:40, 12:40] = shade
            with self.subTest(shade=shade):
                self.assertEqual(lfs._remaining_hole_colour(source, draft, hole, (255, 0, 255)), ("hole_colour_remains", 784))
                # The scene has such a colour beside the crop too: the model may have gone on with it.
                self.assertEqual(lfs._remaining_hole_colour(flowers, draft, hole, (255, 0, 255))[0], "possible_hole_colour_remains")
                self.assertEqual(lfs._remaining_hole_colour(source, draft, hole, (255, 0, 255), flowers)[0], "possible_hole_colour_remains")
        draft = source.copy()
        draft[12:16, 12:16] = (244, 17, 233)        # too small to be seen at once
        self.assertEqual(lfs._remaining_hole_colour(source, draft, hole, (255, 0, 255)), (None, 0))

    def test_paint_like_the_marker_is_only_a_hint_where_the_scene_holds_its_hue(self):
        def note(side, spot, scene, hole_box, painted, paint):
            source = np.full((side, side, 3), 180, dtype=np.uint8)
            source[spot] = scene
            hole = np.zeros((side, side), bool)
            hole[hole_box] = True
            draft = source.copy()
            draft[painted] = paint
            return lfs._remaining_hole_colour(source, draft, hole, (255, 0, 255))[0]
        place = np.s_[60:140, 60:140]
        for name, case in (
                ("soft pink flower", (200, np.s_[5:45, 5:45], (255, 160, 240), place, np.s_[80:120, 80:120], (245, 70, 225))),
                ("dark magenta cloth", (200, np.s_[5:45, 5:45], (95, 20, 88), place, np.s_[80:120, 80:120], (210, 45, 195))),
                ("hot pink", (200, np.s_[5:45, 5:45], (255, 20, 130), place, np.s_[80:120, 80:120], (255, 20, 165))),
                ("neon sign, large hole", (600, np.s_[20:50, 20:70], (245, 20, 235), np.s_[80:480, 60:560], np.s_[100:144, 100:150], (245, 20, 235))),
                ("neon sign, small hole", (200, np.s_[5:25, 5:45], (245, 20, 235), place, np.s_[80:100, 80:120], (245, 20, 235)))):
            with self.subTest(name):
                self.assertEqual(note(*case), "possible_hole_colour_remains")
        # A dim warm shadow has the hue in numbers only.
        self.assertEqual(note(200, np.s_[5:45, 5:45], (67, 47, 59), place, np.s_[80:120, 80:120], (244, 17, 233)), "hole_colour_remains")

    def test_a_patch_of_the_marker_that_the_eye_sees_is_found_in_holes_of_any_size(self):
        for side, edge in ((600, 59), (1000, 99), (2000, 199), (1000, 20)):
            with self.subTest(side=side, edge=edge):
                source = np.full((side, side, 3), 180, dtype=np.uint8)
                draft = source.copy()
                draft[30:30 + edge, 30:30 + edge] = (248, 12, 242)
                self.assertEqual(lfs._remaining_hole_colour(source, draft, np.ones((side, side), bool), (255, 0, 255)),
                                 ("hole_colour_remains", edge * edge))
        source = np.full((200, 200, 3), 180, dtype=np.uint8)
        for edge in (3, 5):
            hole = np.zeros((200, 200), bool)
            hole[90:90 + edge, 90:90 + edge] = True
            for count in (1, 2, 3):
                with self.subTest(hole=edge, pixels=count):
                    draft = source.copy()
                    draft[91, 90:90 + count] = (248, 12, 242)
                    self.assertEqual(lfs._remaining_hole_colour(source, draft, hole, (255, 0, 255)), ("hole_colour_remains", count))

    def test_a_white_thing_gone_from_white_paper_leaves_nothing_behind(self):
        rng = np.random.default_rng(4)
        paper = lambda: (np.array([250, 247, 240]) + rng.normal(0, 1.2, (200, 200, 1))).clip(0, 255).astype(np.uint8)  # noqa: E731
        y, x = np.mgrid[:200, :200] - 100
        cup, inside = np.hypot(x, y) < 50, np.hypot(x, y) < 46
        source = paper()
        source[cup] = (110, 80, 60)
        source[inside] = paper()[inside]
        source[80:120, 90:110] = np.where((x[80:120, 90:110] // 3 % 2)[..., None], 60, 200)
        gone = lfs.check_candidate(source, paper(), cup, cup.astype(np.uint8) * 255)
        self.assertNotIn("leftover_piece", gone["issues"])
        half = paper()
        half[80:120, 90:110] = source[80:120, 90:110]
        half[:, :100] = source[:, :100]
        self.assertIn("leftover_piece", lfs.check_candidate(source, half, cup, cup.astype(np.uint8) * 255)["issues"])
        # In a scene of other colours a flat thing that stays is still found.
        green = np.full((200, 200, 3), (90, 150, 80), np.uint8)
        green[cup] = (246, 244, 240)
        left = np.full_like(green, (90, 150, 80))
        left[60:140, 60:140] = (245, 244, 240)
        self.assertIn("leftover_piece", lfs.check_candidate(green, left, cup, cup.astype(np.uint8) * 255)["issues"])

    def test_large_colour_draft_is_checked_in_source_coordinates(self):
        source = np.full((1600, 1600, 3), 180, dtype=np.uint8)
        hole = np.zeros(source.shape[:2], bool)
        hole[1200:1300, 1200:1300] = True
        source[hole] = (100, 70, 50)
        clean = source.copy()
        source[950:1150, 950:1150] = (255, 0, 255)
        clean[950:1150, 950:1150] = (255, 0, 255)
        clean[hole] = (180, 180, 180)
        marker = source.copy()
        marker[hole] = (255, 0, 255)
        with tempfile.TemporaryDirectory() as tmp:
            cid = "hole_colour_whole_1"
            for draft, expected in ((marker, True), (clean, False)):
                with self.subTest(marked=expected):
                    candidates, _, _ = lfs._join_and_collect_candidates(
                        source, hole, "bag", {cid: (draft, None, "whole", 1)}, {cid: "draft.png"},
                        style_info={"style_mode": "general"}, confirmed_remove=True,
                        engines={cid: "klein"}, draft_boxes={cid: None},
                        work_dir=Path(tmp), hole_marker=marker,
                    )
                    candidate = next(c for c in candidates if c["id"] == cid)
                    # The scene holds the marker's colour elsewhere, so what is left is a hint and no verdict.
                    self.assertEqual("possible_hole_colour_remains" in candidate["notes"], expected)
                    self.assertNotIn("hole_colour_remains", candidate["notes"])
                    self.assertNotEqual(candidate["patch_box"], [0, 0, 1600, 1600])

    def test_cropped_join_moves_tone_and_shadow_notes_to_canvas(self):
        import draft_join

        draft = _make_striped_scene(96, 128)
        source, target = _add_box_object(draft, 30, 52, 42, 70)
        join = draft_join.join
        tone = {"box": [22, 12, 50, 34], "step": 10, "say": "Check the tone at [22, 12, 50, 34]."}
        shadow = {"boxes": [[34, 22, 52, 45], [57, 32, 65, 48]],
                  "say": "Check the shadows at [[34, 22, 52, 45], [57, 32, 65, 48]]."}

        def with_notes(*args, **kwargs):
            result = join(*args, **kwargs)
            result[3]["seam"].update(tone_step_note=tone, shadow_note=shadow)
            return result

        with patch.object(draft_join, "join", side_effect=with_notes):
            _, _, stats = lfs.composite_wide_soft(
                source, draft, target, crop_box=(20, 18, 110, 78),
                style_info={"style_mode": "general"}, confirmed_remove=True,
            )

        self.assertEqual(stats["seam"]["tone_step_note"], {
            "box": [42, 30, 70, 52], "step": 10, "say": "Check the tone at [42, 30, 70, 52].",
        })
        self.assertEqual(stats["seam"]["shadow_note"], {
            "boxes": [[54, 40, 72, 63], [77, 50, 85, 66]],
            "say": "Check the shadows at [[54, 40, 72, 63], [77, 50, 85, 66]].",
        })

    def test_confirmed_words_and_hole_keep_the_same_soft_staying_edge(self):
        source = np.full((80, 100, 3), 180, dtype=np.uint8)
        draft = source.copy()
        target = np.zeros_like(source[..., 0], dtype=bool)
        target[18:61, 18:61] = True
        source[target] = (90, 60, 40)
        staying = np.zeros(source.shape[:2], np.float32)
        staying[35:50, 54:65] = .5
        args = dict(neighbours=staying, style_info={"style_mode": "general"},
                    confirmed_remove=True, follow_connected=True)
        words, mask, _ = lfs.composite_wide_soft(source, draft, target, **args)
        hole, hole_mask, _ = lfs.composite_wide_soft(source, draft, target, painted_hole=True, **args)
        np.testing.assert_array_equal(words, hole)
        np.testing.assert_array_equal(mask, hole_mask)
        np.testing.assert_array_equal(words[40, 57], (135, 120, 110))

    def test_pixel_stays_is_decided_by_whole_cells(self):
        for cell in (3, 5):
            with self.subTest(cell=cell):
                bg, source, thing, palette = _make_pixel_art_scene(cell=cell)
                stay = np.zeros(bg.shape[:2], np.float32)
                stay[26*cell:38*cell, 30*cell-1:31*cell] = 1
                result, mask, _ = lfs.composite_wide_soft(
                    source, bg, thing, neighbours=stay, confirmed_remove=True, follow_connected=True,
                    style_info={"style_mode":"pixel_art","grid_size":cell,"grid_offset":[0,0]},
                )
                self.assertFalse(np.any(np.all(result[thing] == palette[-1], axis=1)))
                self.assertTrue(np.all(mask[thing] == 255))
                np.testing.assert_array_equal(result[26*cell:38*cell,30*cell:31*cell], source[26*cell:38*cell,30*cell:31*cell])

    def test_numbered_remove_target_uses_the_saved_mask_without_a_finder(self):
        import contract
        import remove_shared

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source.png"
            Image.new("RGB", (60, 40), "white").save(source)
            mask = np.zeros((40, 60), dtype=np.uint8)
            mask[4:13, 7:23] = 255
            Image.fromarray(mask).save(root / "pot.png")
            saved = root / "outlines.json"
            saved.write_text(json.dumps({"outlines": [{"number": 2, "name": "pot", "mask": "pot.png"}]}))
            step = {"kind": "edit", "id": "remove", "seed": 17, "operation": "remove",
                    "keep_unchanged": True, "input": str(source), "remove_target": "#2",
                    "outlines_from": str(saved), "behind": "The table is empty."}
            contract.step(step, set(), lambda ref: Path(ref))
            self.assertFalse(remove_shared.needs_finder(step))
            picked, info, *_ = remove_shared.resolve_outlines(step, source, (60, 40), root / "resolved")
            np.testing.assert_array_equal(picked, mask > 0)
            self.assertEqual(info["outline_number"], 2)

    def test_old_rejoin_checks_its_original_marker_with_replaced_stays(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            old = folder / "old"
            old.mkdir()
            source = np.full((72, 72, 3), 160, dtype=np.uint8)
            thing = np.zeros(source.shape[:2], bool)
            thing[24:48, 24:48] = True
            source[thing] = (65, 42, 27)
            source[19, 19:53] = (255, 0, 255)
            _, hole = lfs.paint_removal_hole(source, thing)
            marker, name = lfs._colour_removal_hole(source, hole)
            self.assertEqual(name, "bright cyan")
            Image.fromarray(source).save(old / "source.png")
            Image.fromarray(thing.astype(np.uint8)*255).save(old / "target.png")
            (old / "candidates").mkdir()
            Image.fromarray(marker).save(old / "candidates/hole_colour_whole_1-raw.png")
            (old / "removal.json").write_text(json.dumps({"target_mask": "target.png", "showing_mode": "hole"}))
            stays = np.zeros_like(thing)
            stays[19:24, 19:53] = True
            result = lfs.rejoin_behind(old / "removal.json", stays=stays, stage=folder / "redone",
                                      confirmed_remove=True, pixel_art=False)
            self.assertIn("hole_colour_remains", result["candidates"][0]["notes"])
            self.assertEqual(result["join_revision"], lfs.REMOVAL_JOIN_REVISION)
            self.assertIn("saved draft may look different", result["warnings"][0])

    def test_remove_delivers_all_candidates_and_marks_the_first_unreviewed(self):
        from visual import visual

        source, mask = _add_box_object(_make_striped_scene(160, 184), 81, 126, 72, 114)
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            original = Image.fromarray(source).convert("RGBA")
            original.putalpha(170)
            original.save(dest / "source.png")
            Image.fromarray(mask).save(dest / "mark.png")
            fern_m = np.zeros(source.shape[:2], dtype=np.uint8)
            fern_m[10:50, 10:50] = 255
            Image.fromarray(fern_m).save(dest / "fern.png")
            steam_m = np.zeros(source.shape[:2], dtype=np.uint8)
            steam_m[10:81, 72:114] = 255
            Image.fromarray(steam_m).save(dest / "steam.png")
            candidate = {"id": "whole_1", "seed": 17, "mode": "whole", "engine": "klein",
                         "image": source, "matched_draft": source, "mask": mask.astype("uint8") * 255,
                         "passed": False, "issues": ["thing_stayed"], "findings": {"fit": np.bool_(False)}}
            other = {**candidate, "id": "tight_1", "seed": 18}
            result = {"candidates": [candidate, other], "prompt_used": "tile", "belongs_used": []}
            step = {"id": "removal", "kind": "edit", "operation": "remove", "keep_unchanged": True,
                    "input": "source.png", "remove_target": "mark.png", "element": "red box", "behind": "blue tiles",
                    "stays": [{"name": "left fern", "mask": "fern.png"}],
                    "goes_too": [{"name": "steam", "mask": "steam.png"}],
                    "prompt": "Remove the red box."}
            with patch.object(lfs, "fill_behind", return_value=result) as fill:
                primary = visual(step, dest, dest.joinpath, None)
            self.assertEqual(primary, dest / "pass-01.png")
            self.assertTrue((dest / "removal-sheet.png").is_file())
            self.assertTrue((dest / "outline-preview.png").is_file())
            self.assertTrue((dest / "candidates" / "tight_1.png").is_file())
            self.assertTrue((dest / "target.png").is_file())
            self.assertEqual(fill.call_args.kwargs["behind"], "blue tiles")
            self.assertEqual(fill.call_args.kwargs["neighbours"], [{"name": "left fern", "mask": str(dest / "fern.png"), "number": 3}])
            self.assertEqual(fill.call_args.kwargs["goes_too"], [{"name": "steam", "mask": str(dest / "steam.png"), "number": 2}])
            self.assertNotIn("similar_things", fill.call_args.kwargs)
            facts = json.loads((dest / "removal.json").read_text())
            self.assertEqual((facts["status"], facts["proposal"]), ("not looked at", "whole_1"))
            with Image.open(primary) as saved:
                self.assertEqual(saved.getchannel("A").getextrema(), (170, 170))
            candidate["composite"] = {"fits": False, "wide_change_taken": False, "far_change_taken": True,
                                      "far_change_boxes": [{"box": [3, 4, 50, 60], "pixels": 900}]}
            other.update(id="whole_1_tight_join", join_variant="tight", composite={"fits": False})
            with patch.object(lfs, "fill_behind", return_value=result):
                ret_unfit = visual(step, dest, dest.joinpath, None)
            self.assertEqual(ret_unfit, dest / "pass-01.png")
            self.assertTrue((dest / "pass-01.png").is_file())
            facts = json.loads((dest / "removal.json").read_text())
            self.assertEqual((facts["status"], facts["proposal"]), ("not looked at", "whole_1"))
            self.assertIn("joined cleanly", facts.get("reason", ""))
            self.assertTrue(any("[3, 4, 50, 60]" in w for w in facts["warnings"]))
            # When the first unfit draft also took a wide change, the non-wide tight join is proposed instead.
            candidate["composite"]["wide_change_taken"] = True
            with patch.object(lfs, "fill_behind", return_value=result):
                ret_wide = visual(step, dest, dest.joinpath, None)
            self.assertEqual(ret_wide, dest / "pass-01.png")
            facts_wide = json.loads((dest / "removal.json").read_text())
            self.assertEqual((facts_wide["status"], facts_wide["proposal"]), ("not looked at", "whole_1_tight_join"))

    def test_remove_rejects_wrong_sized_staying_mask(self):
        from visual import visual

        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            Image.new("RGB", (96, 64)).save(dest / "source.png")
            Image.new("L", (24, 16), 255).save(dest / "stay.png")
            step = {"id": "rm", "kind": "edit", "operation": "remove", "keep_unchanged": True,
                    "input": "source.png", "box": [10, 10, 25, 25], "box_mode": "rectangle",
                    "outline_only": True, "stays": [{"name": "beam", "mask": "stay.png"}]}
            with self.assertRaisesRegex(ValueError, "Mask for 'beam' must match"):
                visual(step, dest, dest.joinpath, None)

    def test_painted_option_removed_from_code_and_contract(self):
        import contract
        import steer

        self.assertFalse(hasattr(lfs, "_painted_guide"))
        self.assertNotIn("similar_things", contract.FIELDS["edit"].split())
        self.assertIn("neighbours", contract.FIELDS["edit"].split())
        self.assertIn("goes_too", contract.FIELDS["edit"].split())
        self.assertIn("rejoin", contract.FIELDS["edit"].split())
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            Image.new("RGB", (64, 64), (100, 120, 140)).save(tp / "src.png")
            (tp / "removal.json").write_text("{}", encoding="utf-8")
            bad = {"id": "rm", "kind": "edit", "operation": "remove", "keep_unchanged": True,
                   "input": "src.png", "behind": "wall", "prompt": "Remove box.", "similar_things": True, "seed": 17}
            with self.assertRaises(ValueError):
                contract.step(bad, {}, lambda p: tp / p)
            rejoin_step = {"id": "rj", "kind": "edit", "keep_unchanged": True,
                           "input": "src.png", "rejoin": "removal.json",
                           "stays": [{"name": "left box", "mask": "src.png"}],
                           "goes_too": [{"name": "steam", "mask": "src.png"}], "seed": 17}
            # Different mask paths keep stay/go disjoint on CPU
            Image.new("L", (64, 64), 0).save(tp / "stay.png")
            Image.new("L", (64, 64), 0).save(tp / "go.png")
            rejoin_step["stays"] = [{"name": "left box", "mask": "stay.png"}]
            rejoin_step["goes_too"] = [{"name": "steam", "mask": "go.png"}]
            contract.step(rejoin_step, {}, lambda p: tp / p)
            self.assertEqual(steer.backend(rejoin_step), "cpu")

    def test_neighbours_and_goes_too_join_prompt_and_rejoin_without_card(self):
        bg = _make_striped_scene(256, 256)
        # Left neighbour (green) touching right target (red) + distant tall plume (white) above target
        src = bg.copy()
        nb_mask = np.zeros((256, 256), dtype=bool)
        nb_mask[150:220, 50:112] = True
        src[nb_mask] = (35, 175, 55)
        tgt_mask = np.zeros((256, 256), dtype=bool)
        tgt_mask[155:225, 112:175] = True
        src[tgt_mask] = (210, 45, 35)
        plume_mask = np.zeros((256, 256), dtype=bool)
        plume_mask[12:155, 125:165] = True
        src[plume_mask] = (242, 244, 248)

        # Draft removed BOTH the target, the touching green neighbour, AND the entire tall white plume
        draft = bg.copy()
        elements = [
            {"name": "left_fern", "mask": nb_mask},
            {"name": "tall_steam", "mask": plume_mask},
        ]

        # 1. First call wording names both neighbours and goes_too
        prompt = lfs.build_fill_prompt(
            "cargo bike", behind="cobblestones",
            neighbours=["left fern"], goes_too=["its load"],
        )
        self.assertIn("Remove the cargo bike and its shadow, revealing and continuing cobblestones", prompt)
        self.assertIn("Also remove its load.", prompt)
        self.assertIn("Keep the left fern exactly as it is", prompt)
        self.assertIn("complete any part of it that was covered", prompt)

        # 2. First join without neighbours/goes_too loses the neighbour & cuts off the far plume;
        #    rejoin_behind fixes BOTH on CPU without invoking runner again!
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            calls = {"n": 0}

            def one_round_runner(steps, seed):
                calls["n"] += 1
                box, _ = lfs.tight_crop_box(tgt_mask, src.shape[:2])
                x0, y0, x1, y1 = box
                reports, dirs = {}, {}
                for st in steps:
                    d = tp / "drafts" / st["id"]
                    d.mkdir(parents=True, exist_ok=True)
                    arr = draft if st["id"].startswith("whole_") else draft[y0:y1, x0:x1]
                    Image.fromarray(arr).save(d / "pass-01.png")
                    reports[st["id"]] = {"state": "ok"}
                    dirs[st["id"]] = d
                return reports, dirs

            first = lfs.fill_behind(
                src, tgt_mask, "red pot", behind="striped wall",
                elements=elements, runner=one_round_runner, stage=tp / "s1",
                include_unfit=True,
            )
            self.assertEqual(calls["n"], 1)

            # Rejoin by named rows of elements (zero GPU calls!)
            rejoined = lfs.rejoin_behind(
                first, neighbours="left_fern", goes_too="tall_steam",
                elements=elements, stage=tp / "s2", choose="whole_1",
            )
            self.assertEqual(calls["n"], 1)
            self.assertEqual(rejoined["status"], "ok")
            self.assertTrue(rejoined["rejoined"])
            self.assertEqual(rejoined["neighbours_used"], ["left fern"])
            self.assertEqual(rejoined["goes_too_used"], ["tall steam"])
            out_im = rejoined["image"]
            # Inside neighbours, source ALWAYS wins byte-exact
            self.assertTrue(np.array_equal(out_im[nb_mask], src[nb_mask]))
            # Inside goes_too, draft ALWAYS wins all the way to y=12 (far beyond reach)
            mad_plume = float(np.mean(np.abs(out_im[plume_mask].astype(np.float32) - bg[plume_mask].astype(np.float32))))
            self.assertLess(mad_plume, 5.0)
            # Clean edge in target right next to green neighbour (no green bleed halo onto background!)
            edge_strip = tgt_mask & (np.arange(256)[None, :] < 120)
            mad_edge = float(np.mean(np.abs(out_im[edge_strip].astype(np.float32) - bg[edge_strip].astype(np.float32))))
            self.assertLess(mad_edge, 6.0)

            # First call with explicit outline masks works directly too
            first_with = lfs.fill_behind(
                src, tgt_mask, "red pot", behind="striped wall",
                stays={"name": "left fern", "mask": nb_mask},
                goes_too={"name": "its steam", "mask": plume_mask},
                runner=one_round_runner, stage=tp / "s3", choose="whole_1",
            )
            self.assertIn("Also remove its steam.", first_with["prompt_used"])
            self.assertIn("Keep the left fern exactly as it is", first_with["prompt_used"])
            self.assertTrue(np.array_equal(first_with["image"][nb_mask], src[nb_mask]))
            mad_plume2 = float(np.mean(np.abs(first_with["image"][plume_mask].astype(np.float32) - bg[plume_mask].astype(np.float32))))
            self.assertLess(mad_plume2, 5.0)

    def test_removal_prompt_names_the_whole_thing_without_enumerating_parts(self):
        parts = ["carved bird", "open shutters", "brass pendulum"]
        prompt = lfs.build_fill_prompt(
            "cuckoo clock", parts, stands_on="wall",
        )
        self.assertEqual(prompt, "Remove the cuckoo clock and its shadow from the wall.")
        prompt = lfs.build_fill_prompt(
            "cuckoo clock", parts, stands_on="wall", behind="cream paint and the continuous walnut trim",
        )
        self.assertEqual(
            prompt,
            "Remove the cuckoo clock and its shadow from the wall, revealing and continuing cream paint and the "
            "continuous walnut trim seamlessly with matching lighting, perspective, and surface texture. "
            "Keep the rest of the picture identical.",
        )

    def test_first_answer_follows_connected_and_shows_tight_join_alongside(self):
        bg = _make_striped_scene(256, 256)
        src = bg.copy()
        # Touching green neighbour + red target + long connected shadow/plume reaching y=10
        nb_mask = np.zeros((256, 256), dtype=bool)
        nb_mask[150:220, 48:112] = True
        src[nb_mask] = (35, 175, 55)
        tgt_mask = np.zeros((256, 256), dtype=bool)
        tgt_mask[155:225, 112:175] = True
        src[tgt_mask] = (210, 45, 35)
        plume_mask = np.zeros((256, 256), dtype=bool)
        plume_mask[10:155, 128:162] = True
        src[plume_mask] = (242, 244, 248)
        draft = bg.copy()

        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)

            def runner(steps, seed):
                box, _ = lfs.tight_crop_box(tgt_mask, src.shape[:2])
                x0, y0, x1, y1 = box
                reports, dirs = {}, {}
                for st in steps:
                    d = tp / "r" / st["id"]
                    d.mkdir(parents=True, exist_ok=True)
                    arr = draft if st["id"].startswith("whole_") else draft[y0:y1, x0:x1]
                    Image.fromarray(arr).save(d / "pass-01.png")
                    reports[st["id"]] = {"state": "ok"}
                    dirs[st["id"]] = d
                return reports, dirs

            # Without any goes_too or neighbours: first answer removes entire connected plume all the way to y=10,
            # flags far_change_taken, AND emits whole_1_tight_join beside it keeping the green neighbour!
            res = lfs.fill_behind(src, tgt_mask, "red pot", behind="striped wall", runner=runner, stage=tp / "s1")
            c_by_id = {c["id"]: c for c in res["candidates"]}
            self.assertIn("whole_1", c_by_id)
            self.assertIn("whole_1_tight_join", c_by_id)
            self.assertIn("far_change_taken", c_by_id["whole_1"]["notes"])

            conn_im = lfs.pick_candidate(res, "whole_1")["image"]
            mad_plume = float(np.mean(np.abs(conn_im[plume_mask].astype(np.float32) - bg[plume_mask].astype(np.float32))))
            self.assertLess(mad_plume, 5.0)

            tight_im = lfs.pick_candidate(res, "whole_1_tight_join")["image"]
            # Tight join keeps the green neighbour that the draft erased!
            nb_inner = nb_mask & (np.arange(256)[None, :] < 100)
            self.assertTrue(np.array_equal(tight_im[nb_inner], src[nb_inner]))

            # With neighbours explicitly passed, connected join STILL removes plume AND keeps neighbour exact
            res_nb = lfs.fill_behind(
                src, tgt_mask, "red pot", behind="striped wall",
                neighbours=nb_mask, runner=runner, stage=tp / "s2", choose="whole_1",
            )
            self.assertTrue(np.array_equal(res_nb["image"][nb_mask], src[nb_mask]))
            mad_plume_nb = float(np.mean(np.abs(res_nb["image"][plume_mask].astype(np.float32) - bg[plume_mask].astype(np.float32))))
            self.assertLess(mad_plume_nb, 5.0)

    def test_unattended_takes_the_note_free_tight_join_that_keeps_the_neighbour(self):
        # A neighbour a little apart and a narrow plume: the tight join cuts neither visibly.
        bg = _make_striped_scene(256, 256)
        src = bg.copy()
        nb_mask, tgt_mask = np.zeros((2, 256, 256), dtype=bool)
        nb_mask[150:220, 48:102] = True
        src[nb_mask] = (35, 175, 55)
        tgt_mask[155:225, 112:175] = True
        src[tgt_mask] = (210, 45, 35)
        src[10:155, 138:154] = (242, 244, 248)
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)

            def runner(steps, seed):
                x0, y0, x1, y1 = lfs.tight_crop_box(tgt_mask, src.shape[:2])[0]
                reports, dirs = {}, {}
                for st in steps:
                    d = tp / "r" / st["id"]
                    d.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(bg if st["id"].startswith("whole_") else bg[y0:y1, x0:x1]).save(d / "pass-01.png")
                    reports[st["id"]], dirs[st["id"]] = {"state": "ok"}, d
                return reports, dirs

            res = lfs.fill_behind(src, tgt_mask, "red pot", behind="striped wall", runner=runner, stage=tp / "s")
            by_id = {c["id"]: c for c in res["candidates"]}
            self.assertIn("changed_outside", by_id["whole_1"]["notes"])
            self.assertTrue(res["unattended_pick"].endswith("_tight_join"), res["unattended_pick"])
            self.assertEqual(by_id[res["unattended_pick"]]["notes"], [])
            image = lfs.pick_candidate(res, res["unattended_pick"])["image"]
            self.assertTrue(np.array_equal(image[nb_mask], src[nb_mask]))

    def test_removal_draws_with_the_named_model_and_says_when_nothing_fits(self):
        import removal_drafts
        import remove_shared

        source, mask = _add_box_object(_make_striped_scene(160, 184), 81, 126, 72, 114)
        candidate = {"id": "whole_1", "seed": 17, "mode": "whole", "engine": "qwenedit", "image": source, "issues": [],
                     "mask": mask.astype("uint8") * 255, "composite": {"fits": False}}
        result = {"candidates": [candidate], "prompt_used": "wall", "belongs_used": []}
        step = {"kind": "edit", "operation": "remove", "keep_unchanged": True, "engine": "qwenedit", "steps": 30,
                "behind": "a wall", "prompt": "Remove the box."}
        with tempfile.TemporaryDirectory() as tmp, patch.object(lfs, "fill_behind", return_value=result) as fill:
            dest = Path(tmp)
            picture = Image.fromarray(source).convert("RGBA")
            picture.save(dest / "source.png")
            ret = remove_shared.run(step, dest, picture, dest / "source.png", mask, {}, None)
            facts = json.loads((dest / "changes.json").read_text())
            said = " ".join(facts["warnings"])
            self.assertEqual(ret, dest / "pass-01.png")
            self.assertTrue((dest / "pass-01.png").is_file())
        self.assertEqual(fill.call_args.kwargs["edit_model"], "qwenedit")
        self.assertEqual(fill.call_args.kwargs["show_target"], "both")
        self.assertNotIn("recipe", fill.call_args.kwargs)
        self.assertEqual((facts["status"], facts["proposal"]), ("not looked at", "whole_1"))
        self.assertIn("joined cleanly", said)
        self.assertNotIn("steps", said)                 # the plan names what is not used, before anything runs
        self.assertEqual(remove_shared.edit_model({"engine": "klein", "model": "klein-9b"}), "klein-9b")
        self.assertEqual(remove_shared.edit_model({"engine": "klein", "model": "klein-base-4b"}), "klein-base-4b")
        with self.assertRaisesRegex(ValueError, "not with klein-unknown-model"):
            remove_shared.edit_model({"engine": "klein", "model": "klein-unknown-model"})
        self.assertIn("Not used by qwenedit: steps.", " ".join(removal_drafts.notes(step, step["engine"])))
        self.assertEqual(removal_drafts.unused({"steps": 4, "sampler": "euler"}, "klein"), [])

    def test_removal_contract_describe_plan_and_bundle_agree(self):
        import choice
        import contract
        import main
        import remove_shared
        import runs
        import steer

        # 1. describe edit reports exact types and optional prompt for removal.
        desc = steer.describe("edit", contract.describe()["edit"])
        self.assertEqual(desc["types"]["remove_belongs"], "str[]")
        self.assertNotIn("similar_things", desc["types"])
        self.assertEqual(desc["types"]["neighbours"], "int|str|int[4]|object|list")
        self.assertEqual(desc["types"]["remove_target"], "path")
        self.assertEqual(desc["types"]["box"], "int[4]")
        self.assertIn("behind", " ".join(desc["required"]))

        # 2. plan accepts removal with engine=klein without prompt or steps/sampler/scheduler,
        #    and bundle with protect contains only written files (no phantom changes.png/outside-diff.png).
        step = {"id": "rem", "kind": "edit", "input": "src.png", "keep_unchanged": True,
                "operation": "remove", "element": "box", "behind": "a brick wall",
                "protect": "prot.png", "remove_belongs": ["shadow"],
                "engine": "klein", "seed": 17}
        self.assertEqual(choice.takes(step), [])
        self.assertEqual(runs.bundle_files([step])["rem"], ["pass-01.png"])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            Image.new("RGBA", (64, 64), (100, 120, 140, 255)).save(root / "src.png")
            Image.new("L", (64, 64), 0).save(root / "prot.png")
            with patch.object(main, "ROOT", root):
                planned = main.plan({"steps": [step]})
            self.assertTrue(planned["ok"])
            self.assertEqual(planned["bundle"]["rem"], ["pass-01.png"])

        # 3. Without an engine/model, candidate choices include klein and klein-base-4b (allowed for pixel art removal).
        unpicked = {k: v for k, v in step.items() if k != "engine"}
        names = [name for name, _ in choice.candidates(unpicked, "edit")]
        self.assertIn("klein", names)
        self.assertIn("klein-base-4b", names)
        # Planning a brief with engine=klein and no prompt/steps/sampler/scheduler succeeds without choose_settings.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            Image.new("RGBA", (64, 64), (100, 120, 140, 255)).save(root / "src.png")
            Image.new("L", (64, 64), 0).save(root / "prot.png")
            with patch.object(main, "ROOT", root):
                brief_plan = main.plan({"goal": "edit", **{k: v for k, v in step.items() if k not in ("id", "kind")}},
                                       brief=True)
            self.assertTrue(brief_plan["ok"])
            self.assertEqual(brief_plan["bundle"]["asset"], ["pass-01.png"])

        # 4. remove_shared.run works cleanly when prompt is omitted.
        source, mask = _add_box_object(_make_striped_scene(160, 184), 81, 126, 72, 114)
        candidate = {"id": "whole_1", "seed": 17, "mode": "whole", "engine": "klein", "image": source, "issues": [],
                     "mask": mask.astype("uint8") * 255, "composite": {"fits": True}}
        result = {"candidates": [candidate], "prompt_used": "wall", "belongs_used": []}
        with tempfile.TemporaryDirectory() as tmp, patch.object(lfs, "fill_behind", return_value=result) as fill:
            dest = Path(tmp)
            picture = Image.fromarray(source).convert("RGBA")
            picture.save(dest / "source.png")
            remove_shared.run({k: v for k, v in step.items() if k != "protect"}, dest, picture,
                              dest / "source.png", mask, {}, None)
        self.assertIsNone(fill.call_args.kwargs["extra_words"])

    def test_doctor_counts_all_removal_drafts_not_one(self):
        import broker
        import job_timing
        import steer
        import step_measure

        one_edit = {"id": "e", "kind": "edit", "input": "src.png", "prompt": "change", "engine": "klein"}
        rem4 = {"id": "r4", "kind": "edit", "input": "src.png", "keep_unchanged": True,
                "operation": "remove", "remove_target": "mask.png", "behind": "wall", "engine": "klein"}
        again = {"id": "again", "kind": "edit", "input": "src.png", "keep_unchanged": True, "rejoin": "old/removal.json",
                 "engine": "klein"}
        outline = {**rem4, "id": "outline", "outline_only": True}
        rem_seg = {**rem4, "id": "rs", "element": "box"}
        del rem_seg["remove_target"]

        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            # Record fast 1-pass edit runs; removal must keep its own identity and not copy 1-pass timing.
            q = broker.Broker(home)
            self.addCleanup(q.close)
            one_id, rem4_id, outline_id = list(step_measure.identities([one_edit, rem4, outline], steer.backend, home))
            self.assertNotEqual(one_id, rem4_id)
            self.assertNotEqual(rem4_id, outline_id)
            for idx in range(3):
                q.record_step(f"e/{idx}", one_id, False, 10.0, None, None)

            est_one = job_timing.estimate([one_edit], steer.backend, home=home)["steps"][0]
            est_r4 = job_timing.estimate([rem4], steer.backend, home=home)["steps"][0]
            est_rs = job_timing.estimate([rem_seg], steer.backend, home=home)["steps"][0]
            self.assertEqual(est_one["seconds"], [10.0, 10.0])
            self.assertEqual(est_r4["drafts"], 4)
            for step in (again, outline):       # nothing is drawn: saved drafts are joined, or the outline is shown
                self.assertNotIn("drafts", job_timing.estimate([step], steer.backend, home=home)["steps"][0])
            self.assertGreater(est_r4["seconds"][0], 15.0)
            self.assertTrue(est_rs.get("includes_target_segment"))
            self.assertGreater(est_rs["seconds"][1], est_r4["seconds"][1])

    def test_removal_budgets_the_drafts_without_a_source_refinement(self):
        import job_timing

        _, _, meta = job_timing.removal_range(
            {"remove_target": "mask.png"}, None, None,
            speed={"gpu": 1}, single_low=1, single_high=2, load=(0, 0), warm=False,
        )
        self.assertEqual(meta, {"drafts": 4})


    def test_stdlib_only_import(self):
        code = (
            "import sys; sys.path.insert(0, 'tools/artpipe'); "
            "import layer_fill_shared, layer_fill_flat_pixel; "
            "bad = [m for m in ('numpy','cv2','scipy','PIL','torch') if m in sys.modules]; "
            "assert not bad, bad"
        )
        res = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr)

    def test_align_match_and_byte_exact_outside(self):
        bg = _make_striped_scene(256, 256)
        src, mask = _add_box_object(bg, 110, 175, 95, 165)
        import cv2
        mat = np.array([[1.0, 0.0, -3.0], [0.0, 1.0, 2.0]], dtype=np.float32)
        shifted = cv2.warpAffine(bg, mat, (256, 256), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        shifted = np.clip(shifted.astype(np.int16) + 15, 0, 255).astype(np.uint8)

        out, edit_u8, stats = lfs.composite_wide_soft(src, shifted, mask)
        self.assertEqual(stats["join"], "draft_join")
        self.assertEqual(stats["outside_cut_changed"], 0)
        self.assertEqual(stats["outside_changed"], int(np.count_nonzero(~mask & np.any(out != src, axis=-1))))
        self.assertTrue(np.array_equal(out[edit_u8 == 0], src[edit_u8 == 0]))
        self.assertTrue(stats["registration_used"])
        mad_in = float(np.mean(np.abs(out[mask].astype(np.float32) - bg[mask].astype(np.float32))))
        self.assertLess(mad_in, 8.0)

    def test_recolour_preserves_the_contour_and_is_reported(self):
        bg = _make_striped_scene()
        original, mask = _add_box_object(bg, 108, 183, 94, 173)
        recoloured, _ = _add_box_object(bg, 108, 183, 94, 173, colour=(25, 230, 195))
        checks = lfs.check_candidate(original, recoloured, mask, mask.astype("uint8") * 255)
        self.assertIn("leftover_outline", checks["issues"])

    def test_draft_join_protect_conflicts_reported(self):
        bg = _make_striped_scene(256, 256)
        src, mask = _add_box_object(bg, 110, 175, 95, 165)
        draft = bg.copy()
        sep_prot = np.zeros((256, 256), dtype=bool)
        sep_prot[15:55, 15:55] = True
        draft[sep_prot] = (230, 30, 180)
        out_sep, _, stats_sep = lfs.composite_wide_soft(src, draft, mask, protect=sep_prot)
        self.assertTrue(np.array_equal(out_sep[sep_prot], src[sep_prot]))
        self.assertEqual(len(stats_sep["protected_conflicts"]), 0)

        touch_prot = np.zeros((256, 256), dtype=bool)
        touch_prot[110:175, 165:195] = True
        draft2 = bg.copy()
        draft2[touch_prot] = (230, 30, 180)
        _, _, stats_touch = lfs.composite_wide_soft(src, draft2, mask, protect=touch_prot)
        self.assertTrue(len(stats_touch["protected_conflicts"]) >= 1)

    def test_achromatic_brightening_and_joined_only_outside_check(self):
        bg = _make_striped_scene(256, 256)
        # Source has an achromatic cast shadow extending far left of the box
        src_shadowed = bg.copy()
        shadow_zone = np.zeros((256, 256), dtype=bool)
        shadow_zone[120:185, 20:105] = True
        src_shadowed[shadow_zone] = np.clip(np.rint(bg[shadow_zone].astype(np.float32) * 0.55), 0, 255).astype(np.uint8)
        src, mask = _add_box_object(src_shadowed, 115, 180, 105, 175)
        soft_u8 = np.zeros((256, 256), dtype=np.uint8)
        soft_u8[110:190, 15:180] = 255

        # Joined result removes box + brightens shadow back to bg; raw draft mutates top-right purple (ignored!)
        raw_mutated = bg.copy()
        raw_mutated[10:80, 170:245] = (210, 20, 220)
        chk = lfs.check_candidate(src, bg, mask, soft_u8, label="box", raw_aligned_rgb=raw_mutated)
        self.assertTrue(chk["findings"]["outside_unchanged"]["ok"], chk["findings"]["outside_unchanged"])
        self.assertNotIn("changed_outside", chk["issues"])

    def test_choice_sheet_pick_and_unattended_mode(self):
        bg = _make_striped_scene(256, 256)
        src, mask = _add_box_object(bg, 110, 180, 95, 170)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)

            def good_runner(steps, seed):
                reports, dirs = {}, {}
                box, _ = lfs.tight_crop_box(mask, src.shape[:2])
                x0, y0, x1, y1 = box
                for st in steps:
                    d = tmp_p / "out" / st["id"]
                    d.mkdir(parents=True, exist_ok=True)
                    with Image.open(st["input"]) as im:
                        sz = im.size
                    if st["id"] == "whole_1":
                        # Advisory note only — never refused!
                        Image.fromarray(src).save(d / "pass-01.png")
                    elif st["id"].startswith("whole_"):
                        Image.fromarray(bg).save(d / "pass-01.png")
                    else:
                        Image.fromarray(bg[y0:y1, x0:x1]).resize(sz, Image.Resampling.LANCZOS).save(d / "pass-01.png")
                    reports[st["id"]] = {"state": "ok"}
                    dirs[st["id"]] = d
                return reports, dirs

            # 1. Default interactive call returns status="choose", 1:1 sheet, and ALL fitted candidates with notes
            res = lfs.fill_behind(
                src, mask, "red box", behind="striped wall",
                runner=good_runner, stage=tmp_p / "stage",
            )
            self.assertEqual(res["status"], "choose")
            self.assertEqual(res["style_mode"], "general")
            self.assertIsNone(res["image"])
            self.assertTrue(Path(res["sheet"]).is_file())
            self.assertEqual(len(res["candidates"]), 4)
            c_w1 = next(c for c in res["candidates"] if c["id"] == "whole_1")
            self.assertIn("leftover_piece", c_w1["notes"])
            # Unchosen candidates store compact patch instead of full image
            self.assertNotIn("image", c_w1)
            self.assertIn("patch", c_w1)

            # 2. Second call pick_candidate materializes full-size image & marks looked_at=True
            picked = lfs.pick_candidate(res, "whole_2")
            self.assertEqual(picked["status"], "ok")
            self.assertEqual(picked["proposal"], "whole_2")
            self.assertTrue(picked["looked_at"])
            self.assertEqual(picked["review_state"], "looked at")
            self.assertEqual(picked["image"].shape, src.shape)

            # 3. Unattended mode prefers a note-free candidate over whole_1 (leftover_piece) and marks "not looked at"
            unatt = lfs.fill_behind(
                src, mask, "red box", behind="striped wall",
                runner=good_runner, stage=tmp_p / "stage_u", unattended=True,
            )
            self.assertEqual(unatt["status"], "not looked at")
            self.assertNotEqual(unatt["proposal"], "whole_1")
            self.assertIn(unatt["proposal"], {"whole_2", "tight_1", "tight_2"})
            self.assertFalse(unatt["looked_at"])
            self.assertEqual(unatt["review_state"], "not looked at")
            self.assertEqual(unatt["image"].shape, src.shape)

            # 4. Direct own-model-alone way is rejected
            with self.assertRaises(ValueError):
                lfs.fill_behind(src, mask, "red box", recipe_mode="direct_masked", runner=good_runner)

    def test_pixel_art_measured_routing_and_exact_join(self):
        # Test both grid=4 and native grid=1
        bg4, src4, mask4, pal4 = _make_pixel_art_scene(48, 48, cell=4)
        st4 = lffp.detect_fill_style(src4)
        self.assertEqual(st4["style_mode"], "pixel_art", st4)
        self.assertEqual(st4["grid_size"], 4)
        self.assertGreaterEqual(st4["upscale_factor"], 4)

        # Simulate upscaled noisy/slightly drifted model edit of bg4
        up_bg4, k = lffp.pixel_art_upscale(bg4, st4)
        noisy_up = np.clip(up_bg4.astype(np.int16) + 5, 0, 255).astype(np.uint8)
        out4, mask4_u8, jst4 = lffp.pixel_art_join(src4, noisy_up, mask4, st4)
        self.assertEqual(jst4["join"], "pixel_art_exact")
        self.assertFalse(jst4["soft_border"])
        self.assertEqual(jst4["outside_changed"], 0)
        # Strictly binary mask (0 or 255 only — ZERO soft border!)
        self.assertTrue(set(np.unique(mask4_u8).tolist()).issubset({0, 255}))
        # Exact byte identity outside
        self.assertTrue(np.array_equal(out4[mask4_u8 == 0], src4[mask4_u8 == 0]))
        # Every filled pixel belongs strictly to the source picture's own palette and matches bg4
        self.assertTrue(np.array_equal(out4[mask4], bg4[mask4]))

        # Native 1x pixel art (128x128)
        bg1, src1, _, _ = _make_pixel_art_scene(128, 128, cell=1)
        st1 = lffp.detect_fill_style(src1)
        self.assertEqual(st1["style_mode"], "pixel_art", st1)
        self.assertEqual(st1["grid_size"], 1)
        self.assertEqual(st1["upscale_factor"], 8)

    def test_flat_vector_routes_to_general_draft_join(self):
        bg, src, mask = _make_flat_vector_scene(256, 256)
        st = lffp.detect_fill_style(src)
        self.assertEqual(st["style_mode"], "general", st)
        self.assertFalse(hasattr(lffp, "flat_vector_join"))
        drifted = np.clip(bg.astype(np.int16) + np.array([8, 5, -6], dtype=np.int16), 0, 255).astype(np.uint8)
        out, mk_u8, jst = lfs.composite_wide_soft(src, drifted, mask, style_info=st)
        self.assertEqual(jst["join"], "draft_join")
        self.assertTrue(np.array_equal(out[mk_u8 == 0], src[mk_u8 == 0]))
        mad = float(np.mean(np.abs(out[mask].astype(np.float32) - bg[mask].astype(np.float32))))
        self.assertLess(mad, 5.0)

    def test_unfit_drafts_kept_at_end_of_sheet_and_skipped_unattended(self):
        bg = _make_striped_scene(256, 256).astype(np.int16)
        yy, xx = np.mgrid[0:256, 0:256]
        tex = (((xx * 7 + yy * 13) % 29) - 14)
        bg = np.clip(bg + tex[..., None], 0, 255).astype(np.uint8)
        src, mask = _add_box_object(bg, 110, 175, 95, 165)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)

            def mixed_runner(steps, seed):
                reports, dirs = {}, {}
                for st in steps:
                    d = tmp_p / "out" / st["id"]
                    d.mkdir(parents=True, exist_ok=True)
                    if st["id"].startswith("whole_1"):
                        # Badly shifted & invented structure so draft_join reports lines_meet=False
                        bad = np.roll(bg, 22, axis=1)
                        bad[60:200, 60:200] = (20, 220, 20)
                        Image.fromarray(bad).save(d / "pass-01.png")
                    elif st["id"].startswith("whole_"):
                        Image.fromarray(bg).save(d / "pass-01.png")
                    else:
                        with Image.open(st["input"]) as im:
                            tw, th = im.size
                        box, _ = lfs.tight_crop_box(mask, src.shape[:2])
                        x0, y0, x1, y1 = box
                        Image.fromarray(bg[y0:y1, x0:x1]).resize((tw, th), Image.Resampling.LANCZOS).save(d / "pass-01.png")
                    reports[st["id"]] = {"state": "ok"}
                    dirs[st["id"]] = d
                return reports, dirs

            res = lfs.fill_behind(
                src, mask, "red box", behind="striped wall",
                runner=mixed_runner, stage=tmp_p / "st_keep",
            )
            self.assertEqual(res["status"], "choose")
            ids = [c["id"] for c in res["candidates"]]
            self.assertIn("whole_1", ids)  # unfit draft NOT dropped
            fits_seq = [bool(c["composite"]["fits"]) for c in res["candidates"]]
            # All fitted candidates come before any unfit candidate at the end
            self.assertEqual(fits_seq, sorted(fits_seq, reverse=True))
            unfit_c = next(c for c in res["candidates"] if c["id"] == "whole_1")
            self.assertFalse(unfit_c["composite"]["fits"])
            self.assertIn("join_not_fit", unfit_c["notes"])
            self.assertNotEqual(res["unattended_pick"], "whole_1")

            unatt = lfs.fill_behind(
                src, mask, "red box", behind="striped wall",
                runner=mixed_runner, stage=tmp_p / "st_unatt", unattended=True,
            )
            self.assertEqual(unatt["status"], "not looked at")
            self.assertEqual(unatt["review_state"], "not looked at")
            self.assertNotEqual(unatt["proposal"], "whole_1")

    def test_open_edit_model_step_builders(self):
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            inp = tp / "in.png"
            Image.new("RGB", (512, 512), (120, 120, 120)).save(inp)
            s4 = lfs._build_edit_step("a", inp, "Remove box.", 17, "klein-4b", tp, width=512, height=512)
            self.assertEqual(s4["engine"], "klein")
            s9 = lfs._build_edit_step("b", inp, "Remove box.", 17, "klein-9b-fp8-denoiser", tp, width=512, height=512)
            self.assertEqual(s9["model"], "klein-9b-fp8-denoiser")
            sq = lfs._build_edit_step("c", inp, "Remove box.", 17, "qwenedit", tp, width=512, height=512)
            self.assertEqual(sq["engine"], "qwenedit")
            sf3 = lfs._build_edit_step("d", inp, "Remove box.", 17, "flux3-klein", tp, width=512, height=512)
            self.assertEqual(sf3["kind"], "comfygraph")
            g = json.loads(Path(sf3["graph"]).read_text())
            self.assertEqual(g["1"]["inputs"]["unet_name"], "flux3-image-klein-bf16.safetensors")
            self.assertEqual(g["2"]["inputs"]["type"], "flux3")
            for size, result in (((512, 512), (512, 512)), ((700, 500), (704, 496))):
                g = lfs._build_flux3_edit_graph("in.png", "Remove box.", 17, *size)
                scale = g[g[g["9"]["inputs"]["latent"][0]]["inputs"]["pixels"][0]]["inputs"]
                self.assertEqual((scale["width"], scale["height"]), result)
                self.assertEqual((g["6"]["inputs"]["width"], g["6"]["inputs"]["height"]), result)
            self.assertEqual(g["9"]["class_type"], "ReferenceLatent")

    def test_shared_fill_does_not_submit_source_model_pass(self):
        bg = _make_striped_scene(256, 256)
        src, mask = _add_box_object(bg, 110, 180, 95, 170)
        recipe = {
            "schema": "artpipe.source_recipe/1",
            "engine": "source",
            "family": "sdxl",
            "kin": "sdxl",
            "checkpoint": "sd_xl_base_1.0.safetensors",
            "folder": "checkpoints",
            "loras": [{"file": "pixel-art-xl-120096/pixel-art-xl-v1.1.safetensors", "weight": 1.0}],
            "steps": 28,
            "cfg": 6.0,
            "sampler": "dpmpp_2m",
            "scheduler": "karras",
            "prompt": "striped wall, red box",
            "negative": "blurry",
            "parts": {"style": ["crisp photograph"], "scene": ["striped wall"], "subject": ["red box"], "framing": [], "genre": []},
        }
        seen_own_steps = []

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)

            def rec_runner(steps, seed):
                reports, dirs = {}, {}
                box, _ = lfs.tight_crop_box(mask, src.shape[:2])
                x0, y0, x1, y1 = box
                for st in steps:
                    d = tmp_p / "rec" / st["id"]
                    d.mkdir(parents=True, exist_ok=True)
                    if st["kind"] == "repaint":
                        seen_own_steps.append(st)
                        Image.fromarray(bg).save(d / "retouched.png")
                    else:
                        arr = bg[y0:y1, x0:x1] if "tight_" in st["id"] else bg
                        Image.fromarray(arr).save(d / "pass-01.png")
                    reports[st["id"]] = {"state": "ok"}
                    dirs[st["id"]] = d
                return reports, dirs

            res = lfs.fill_behind(
                src, mask, "red box", behind="striped wall", recipe=recipe,
                runner=rec_runner, stage=tmp_p / "s1", unattended=True,
            )
            self.assertEqual(res["status"], "not looked at", res)
            self.assertEqual(seen_own_steps, [])

    def test_fill_sequence_stop_after_each_and_unattended(self):
        bg = _make_striped_scene(256, 256)
        with_coat, m_coat = _add_box_object(bg, 70, 175, 175, 225, colour=(55, 50, 40))
        src, m_door = _add_box_object(with_coat, 40, 220, 40, 150, colour=(160, 95, 45))

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            call_idx = {"n": 0}

            def seq_runner(steps, seed):
                call_idx["n"] += 1
                target = with_coat if call_idx["n"] == 1 else bg
                m = m_door if call_idx["n"] == 1 else m_coat
                box, _ = lfs.tight_crop_box(m, src.shape[:2])
                x0, y0, x1, y1 = box
                reports, dirs = {}, {}
                for st in steps:
                    d = tmp_p / f"c{call_idx['n']}" / st["id"]
                    d.mkdir(parents=True, exist_ok=True)
                    with Image.open(st["input"]) as im:
                        sz = im.size
                    arr = target if st["id"].startswith("whole_") else target[y0:y1, x0:x1]
                    Image.fromarray(arr).resize(sz, Image.Resampling.LANCZOS).save(d / "pass-01.png")
                    reports[st["id"]] = {"state": "ok"}
                    dirs[st["id"]] = d
                return reports, dirs

            # Interactive stop_after_each pauses on step 1 with status="choose"
            paused = lfs.fill_sequence(
                src,
                [
                    {"mask": m_door, "name": "wooden door", "behind": "striped wall"},
                    {"mask": m_coat, "name": "wool coat", "behind": "striped wall"},
                ],
                runner=seq_runner, stage=tmp_p / "seq_p", stop_after_each=True,
            )
            self.assertEqual(paused["status"], "choose")
            self.assertEqual(paused["current_step"], 1)
            self.assertEqual(len(paused["remaining"]), 1)

            # Unattended mode chains all peels and marks "not looked at"
            call_idx["n"] = 0
            out = lfs.fill_sequence(
                src,
                [
                    {"mask": m_door, "name": "wooden door", "behind": "striped wall"},
                    {"mask": m_coat, "name": "wool coat", "behind": "striped wall"},
                ],
                runner=seq_runner, stage=tmp_p / "seq_u", unattended=True,
            )
            self.assertEqual(out["status"], "ok")
            self.assertEqual(out["review_state"], "not looked at")
            self.assertEqual(len(out["steps"]), 2)
            mad = float(np.mean(np.abs(out["image"][m_door | m_coat].astype(np.float32) - bg[m_door | m_coat].astype(np.float32))))
            self.assertLess(mad, 5.0)

    def test_4000x4000_local_crop_fits_under_8gb(self):
        # High-resolution 4000x4000 picture joins & checks on local crop and materializes only chosen candidate
        bg_small = _make_striped_scene(500, 500)
        bg = np.asarray(Image.fromarray(bg_small).resize((4000, 4000), Image.Resampling.BILINEAR), dtype=np.uint8)
        src = bg.copy()
        src[1800:2200, 1800:2200] = (210, 45, 35)
        mask = np.zeros((4000, 4000), dtype=bool)
        mask[1800:2200, 1800:2200] = True

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            # Save bg once to avoid copying huge arrays inside runner
            bg_p = tmp_p / "bg4k.png"
            Image.fromarray(bg).resize((1024, 1024), Image.Resampling.BILINEAR).save(bg_p)

            def fast_runner(steps, seed):
                reports, dirs = {}, {}
                box, _ = lfs.tight_crop_box(mask, (4000, 4000))
                x0, y0, x1, y1 = box
                for st in steps:
                    d = tmp_p / "r4k" / st["id"]
                    d.mkdir(parents=True, exist_ok=True)
                    if st["id"].startswith("whole_"):
                        Image.open(bg_p).save(d / "pass-01.png")
                    else:
                        Image.fromarray(bg[y0:y1, x0:x1]).resize((512, 512), Image.Resampling.BILINEAR).save(d / "pass-01.png")
                    reports[st["id"]] = {"state": "ok"}
                    dirs[st["id"]] = d
                return reports, dirs

            res = lfs.fill_behind(src, mask, "red box", runner=fast_runner, stage=tmp_p / "s4k", unattended=True)
            self.assertEqual(res["status"], "not looked at")
            self.assertEqual(res["image"].shape, (4000, 4000, 3))
            # Unchosen candidates stay compact local patches (not 4000x4000!)
            for c in res["candidates"]:
                self.assertNotIn("image", c)
                self.assertLessEqual(max(c["patch"].shape[:2]), lfs.LOCAL_WORK_MAX_DIM)

    def test_box_finds_outline_shows_on_sheet_and_falls_back_to_rectangle(self):
        from unittest import mock
        import segment
        import whole_edit

        bg = _make_striped_scene(256, 256)
        src = bg.copy()
        yy, xx = np.mgrid[0:256, 0:256]
        circle = ((xx - 128) ** 2 + (yy - 128) ** 2) <= 36 ** 2
        twin = ((xx - 40) ** 2 + (yy - 40) ** 2) <= 22 ** 2
        src[circle] = (195, 50, 45)
        src[twin] = (195, 50, 45)

        seen_calls = []

        def fake_seg_found(image, out_dir, *, parts=None, **kwargs):
            seen_calls.append(parts)
            out_p = Path(out_dir)
            out_p.mkdir(parents=True, exist_ok=True)
            # Return both the circle in box AND a twin outside box to confirm outside twin is filtered out
            Image.fromarray((circle | twin).astype(np.uint8) * 255, "L").save(out_p / "target.png")
            return {"parts": [{"id": "target", "found": True, "mask": "target.png", "method": "sam3_box"}]}

        def fake_seg_empty(image, out_dir, *, parts=None, **kwargs):
            return {"parts": [{"id": "target", "found": False, "mask": None, "method": "sam3_box"}]}

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            src_p = tmp_p / "src.png"
            Image.fromarray(src).save(src_p)
            box = [80, 80, 176, 176]

            # 1. Default box mode finds the circle outline (with small margin) and filters out the outside twin
            with mock.patch.object(segment, "find_sam3_weights", return_value=Path("/fake/sam3.safetensors")), \
                 mock.patch.object(segment, "segment_image", side_effect=fake_seg_found):
                m_out, info = whole_edit.resolve_target_mask(
                    src_p, (256, 256), "Remove the red circle", tmp_p / "d1",
                    box=box, element="red circle", points=[128, 128], operation="remove",
                )
            self.assertEqual(info["source"], "sam3_box")
            self.assertTrue(info["box_outline_found"])
            self.assertGreaterEqual(info["margin_px"], 3)
            self.assertTrue(m_out[128, 128])
            self.assertFalse(m_out[82, 82])   # corner of rectangle is NOT filled
            self.assertFalse(m_out[40, 40])   # twin outside box is filtered out
            self.assertEqual(seen_calls[0]["target"]["box"], box)
            self.assertEqual(seen_calls[0]["target"]["points"], [[128.0, 128.0]])

            # 2. Explicit box_mode='rectangle' takes exact rectangle without calling SAM 3
            seen_calls.clear()
            with mock.patch.object(segment, "segment_image", side_effect=fake_seg_found):
                m_rect, info_r = whole_edit.resolve_target_mask(
                    src_p, (256, 256), "Remove the red circle", tmp_p / "d2",
                    box=box, box_mode="rectangle", operation="remove",
                )
            self.assertEqual(info_r["source"], "box_rectangle")
            self.assertEqual(len(seen_calls), 0)
            self.assertTrue(m_rect[82, 82])

            # 3. Nothing found falls back to rectangle with explicit note
            with mock.patch.object(segment, "find_sam3_weights", return_value=Path("/fake/sam3.safetensors")), \
                 mock.patch.object(segment, "segment_image", side_effect=fake_seg_empty):
                m_fb, info_fb = whole_edit.resolve_target_mask(
                    src_p, (256, 256), "Remove the red circle", tmp_p / "d3",
                    box=box, operation="remove",
                )
            self.assertEqual(info_fb["source"], "box_rectangle_fallback")
            self.assertFalse(info_fb["box_outline_found"])
            self.assertEqual(info_fb["note"], "box_outline_not_found")
            self.assertTrue(m_fb[82, 82])

    def test_inherited_picture_model_never_refuses_removal_and_remove_target_asks_element(self):
        import choice
        import own_model
        import remove_shared

        # 1. Picture made with klein-base-4b: edit(operation=remove, engine=klein) inherits klein-base-4b cleanly.
        class _FakeFind:
            def __init__(self, recipe):
                self._recipe = recipe
            def resolve(self, name):
                return Path(name)
            def __call__(self, source):
                return dict(self._recipe), None

        base_step = {
            "id": "rm", "kind": "edit", "input": "pic.png", "engine": "klein",
            "keep_unchanged": True, "operation": "remove", "element": "crate",
            "behind": "brick wall", "prompt": "Remove the crate", "seed": 17,
        }
        ans_kb, doc_kb, lines_kb = choice.settle(
            {"steps": [dict(base_step)]}, lambda: None,
            find=_FakeFind({"engine": "klein", "model": "klein-base-4b", "steps": 20, "sampler": "euler", "scheduler": "simple"}),
        )
        self.assertIsNone(ans_kb)
        self.assertEqual(doc_kb["steps"][0].get("model"), "klein-base-4b")
        self.assertEqual(remove_shared.edit_model(doc_kb["steps"][0]), "klein-base-4b")
        self.assertIn("klein-base-4b", lines_kb["rm"])

        # 2. Picture made with an unsupported variant (only from picture's own data): never refused; falls back with note.
        ans_fb, doc_fb, lines_fb = choice.settle(
            {"steps": [dict(base_step)]}, lambda: None,
            find=_FakeFind({"engine": "klein", "model": "klein-unsupported-variant", "steps": 20}),
        )
        self.assertIsNone(ans_fb)
        self.assertNotIn("model", doc_fb["steps"][0])
        self.assertEqual(remove_shared.edit_model(doc_fb["steps"][0]), "klein")
        self.assertIn("Runs on klein", lines_fb["rm"])
        self.assertIn("klein-unsupported-variant", lines_fb["rm"])

        # The same rule holds for a thing that is added or replaced.
        for op, words in (("add", {"new_element": "crate"}), ("replace", {"box": [8, 8, 24, 24], "new_element": "barrel"})):
            other = {k: v for k, v in base_step.items() if k not in ("element", "behind")}
            with self.subTest(operation=op):
                _, doc_op, lines_op = choice.settle(
                    {"steps": [{**other, **words, "operation": op, "prompt": "One wooden crate by the wall"}]}, lambda: None,
                    find=_FakeFind({"engine": "klein", "model": "klein-unsupported-variant", "steps": 20}),
                )
                self.assertNotIn("model", doc_op["steps"][0])
                self.assertIn("Runs on klein", lines_op["rm"])
                self.assertIn("klein-unsupported-variant", lines_op["rm"])

        # 3. Picture made with a non-edit family (sdxl) and caller omits engine: the drafts fall back to klein-4b with note, no refusal.
        no_eng = {k: v for k, v in base_step.items() if k != "engine"}
        ans_sd, doc_sd, lines_sd = choice.settle(
            {"steps": [no_eng]}, lambda: None,
            find=_FakeFind({"engine": "sdxl", "model": "animagine", "steps": 28}),
        )
        self.assertIsNone(ans_sd)
        self.assertNotIn("model", doc_sd["steps"][0])
        self.assertEqual(remove_shared.edit_model(doc_sd["steps"][0]), "klein-4b")
        self.assertIn("Runs on klein", lines_sd["rm"])

        # 4. Explicit caller-named unsupported model is still refused by edit_model.
        with self.assertRaises(ValueError):
            remove_shared.edit_model({**base_step, "model": "klein-unsupported-variant"})

        # 5. remove_target without element asks for element in one sentence; with element passes & skips SAM 3 finder.
        rt_step = {
            "id": "rm", "kind": "edit", "input": "pic.png", "engine": "klein",
            "steps": 4, "sampler": "euler", "scheduler": "simple",
            "keep_unchanged": True, "operation": "remove", "remove_target": "mask.png",
            "behind": "railing", "prompt": "Remove the bird", "seed": 17,
        }
        ans_rt, _, _ = choice.settle({"steps": [dict(rt_step)]}, lambda: None)
        self.assertEqual(ans_rt["code"], "choose_operation")
        self.assertEqual(ans_rt["field"], "element")
        self.assertEqual(ans_rt["set"], {"element": "?"})
        self.assertIn("remove_target", ans_rt["error"])
        rt_named = {**rt_step, "element": "crow"}
        ans_ok, _, _ = choice.settle({"steps": [rt_named]}, lambda: None)
        self.assertIsNone(ans_ok)
        self.assertFalse(remove_shared.needs_finder(rt_named))

    def test_group_stays_loss_retry_tight_guard_note_free_pick_and_predraft_sheet(self):
        """Unified mend: stays prompt + neighbour-loss detection & retry (max 2) + tight crop guard + note-free pick + box-as-hint + pre-draft sheet."""
        import remove_shared
        import segment
        from unittest import mock

        # 1. Prompt says stays stay exact AND covered parts of them are completed
        p2 = lfs.build_fill_prompt(
            "woman in white suit", behind="wooden street",
            neighbours=["the man in the black coat on the left", "the woman with the hat on the right"],
        )
        self.assertIn("the man in the black coat on the left and the woman with the hat on the right", p2)
        self.assertIn("exactly as they are", p2)
        self.assertIn("complete any parts of them that were covered", p2)

        # 2. The one order takes note-free candidate before noted candidate and skips neighbour_lost
        cands = [
            {"id": "whole_1", "mode": "whole", "join_variant": "connected", "neighbour_lost": False,
             "notes": ["visible_band"], "composite": {"lines_meet": True, "seam_tone_p90": 1.0, "ring_mad": 1.0}},
            {"id": "whole_2", "mode": "whole", "join_variant": "connected", "neighbour_lost": True,
             "notes": [], "composite": {"lines_meet": True, "seam_tone_p90": 0.1, "ring_mad": 0.1}},
            {"id": "tight_2_own", "mode": "tight", "join_variant": "connected", "neighbour_lost": False,
             "notes": [], "composite": {"lines_meet": True, "seam_tone_p90": 2.0, "ring_mad": 2.0}},
        ]
        picked = min(cands, key=lfs._candidate_sort_key)
        self.assertEqual(picked["id"], "tight_2_own")

        # 3. Tight crop expands outside bisected neighbours, or returns (None, None) when neighbours fill frame
        h, w = 256, 320
        tgt = np.zeros((h, w), dtype=bool)
        tgt[40:230, 120:200] = True
        nb_left = np.zeros((h, w), dtype=bool)
        nb_left[30:240, 10:120] = True
        nb_right = np.zeros((h, w), dtype=bool)
        nb_right[30:240, 200:310] = True
        full_crop, full_sz = lfs.tight_crop_box(tgt, (h, w), neighbour_masks=[nb_left, nb_right])
        self.assertIsNone(full_crop)
        self.assertIsNone(full_sz)
        # Small neighbour on left only (wide 1024x768 scene) -> expands outside left neighbour without slicing it
        tgt_s = np.zeros((768, 1024), dtype=bool)
        tgt_s[250:480, 260:380] = True
        nb_small = np.zeros((768, 1024), dtype=bool)
        nb_small[240:490, 110:260] = True
        exp_crop, _ = lfs.tight_crop_box(tgt_s, (768, 1024), neighbour_masks=[nb_small])
        self.assertIsNotNone(exp_crop)
        self.assertLessEqual(exp_crop[0], 110)  # border runs outside left neighbour

        # 4. Neighbour-loss detection + retry up to 2 extra seeds (stops on 1st retry when neighbour stays)
        bg = _make_striped_scene(256, 320).astype(np.int16)
        yy, xx = np.mgrid[0:256, 0:320]
        bg = np.clip(bg + (((xx * 7 + yy * 13) % 29) - 14)[..., None], 0, 255).astype(np.uint8)
        src = bg.copy()
        src[nb_left] = (40, 55, 130)
        src[tgt] = (210, 50, 45)
        src[nb_right] = (175, 45, 70)
        draft_lost_right = bg.copy()
        draft_lost_right[nb_left] = (40, 55, 130)  # right neighbour erased!
        draft_kept_both = bg.copy()
        draft_kept_both[nb_left] = (40, 55, 130)
        draft_kept_both[nb_right] = (175, 45, 70)

        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            seen_seeds = []

            def retry_runner(steps, seed):
                reports, dirs = {}, {}
                for st in steps:
                    sd = int(st["seed"])
                    seen_seeds.append(sd)
                    d = tp / "r" / st["id"]
                    d.mkdir(parents=True, exist_ok=True)
                    # First 2 seeds lose right woman; 3rd seed (1st retry) keeps both!
                    arr = draft_lost_right if sd in (17, 18) else draft_kept_both
                    Image.fromarray(arr).save(d / "pass-01.png")
                    reports[st["id"]] = {"state": "ok"}
                    dirs[st["id"]] = d
                return reports, dirs

            res = lfs.fill_behind(
                src, tgt, "woman in white suit", behind="striped street",
                stays=[
                    {"name": "the man on the left", "mask": nb_left},
                    {"name": "the woman on the right", "mask": nb_right},
                ],
                seeds=(17, 18), runner=retry_runner, stage=tp / "st_retry",
            )
            self.assertEqual(res.get("tight_skipped"), "neighbours_fill_frame")
            self.assertEqual(seen_seeds, [17, 18, 19])  # stopped after 1 retry seed
            self.assertEqual(res.get("neighbour_retry_seeds"), [19])
            w1 = next(c for c in res["candidates"] if c["id"] == "whole_1")
            w3 = next(c for c in res["candidates"] if c["id"] == "whole_3")
            self.assertTrue(w1["neighbour_lost"])
            self.assertIn("the woman on the right was gone in the raw draft (kept from source)", w1["notes"])
            self.assertNotIn("the woman on the right is gone as well", w1["notes"])
            self.assertFalse(w3["neighbour_lost"])
            self.assertEqual(res["unattended_pick"], "whole_3")

            # 5. Unnamed touching element in layer set (`elements`) is noted and auto-stays in unattended mode
            elems = [{"name": "rolled leather", "mask": nb_left}]
            res_un = lfs.fill_behind(
                src, tgt, "blocks", behind="striped street", elements=elems,
                seeds=(17, 18), runner=retry_runner, stage=tp / "st_un",
                unattended=True,
            )
            self.assertIn("rolled leather", res_un.get("touching_unnamed") or [])
            self.assertTrue(any("touches the thing, not named" in n for n in (res_un.get("region_notes") or [])))
            self.assertIn("rolled leather", res_un["stays_used"])
            self.assertEqual(res_un["review_state"], "not looked at")

            # 6. Box in stays NEVER locks raw rectangle; one SAM 3 batch search builds numbered outline-preview.png
            src_p = tp / "src.png"
            Image.fromarray(src).save(src_p)
            sam_calls = []

            def fake_sam(image, out_dir, *, parts=None, **kwargs):
                sam_calls.append(dict(parts or {}))
                od = Path(out_dir)
                od.mkdir(parents=True, exist_ok=True)
                out_parts = []
                for pid, spec in (parts or {}).items():
                    if pid == "__target__":
                        Image.fromarray(tgt.astype(np.uint8) * 255).save(od / "t.png")
                        out_parts.append({"id": pid, "found": True, "mask": "t.png"})
                    elif pid == "__stay_1__":
                        # Outline found inside stay_1 box
                        Image.fromarray(nb_left.astype(np.uint8) * 255).save(od / "s1.png")
                        out_parts.append({"id": pid, "found": True, "mask": "s1.png"})
                    elif pid == "__stay_2__":
                        # Nothing found in stay_2 box -> must lock ZERO pixels with note!
                        out_parts.append({"id": pid, "found": False, "mask": None})
                return {"parts": out_parts}

            step_pre = {
                "id": "pre", "kind": "edit", "keep_unchanged": True, "operation": "remove",
                "outline_only": True, "input": str(src_p), "element": "woman in white suit",
                "stays": [
                    {"name": "man on left", "box": [0, 20, 125, 245]},
                    {"name": "empty box", "box": [220, 20, 300, 100]},
                ],
                "seed": 17,
            }
            with mock.patch.object(segment, "find_sam3_weights", return_value=Path("/fake/sam3.safetensors")), \
                 mock.patch.object(segment, "segment_image", side_effect=fake_sam):
                remove_shared.run(step_pre, tp / "pre_out", Image.fromarray(src), src_p, None, None, None)
            self.assertEqual(len(sam_calls), 1)  # ONE single SAM 3 call for target + both stays!
            facts_pre = json.loads((tp / "pre_out" / "removal.json").read_text())
            self.assertEqual(facts_pre["status"], "outline only")
            self.assertTrue((tp / "pre_out" / "outline-preview.png").is_file())
            self.assertEqual(len(facts_pre["touching_parts"]), 2)
            self.assertTrue(facts_pre["touching_parts"][0]["found"])
            self.assertFalse(facts_pre["touching_parts"][1]["found"])
            self.assertTrue(any("box locks nothing" in w.lower() for w in facts_pre["warnings"]))

    def test_explicit_pixel_art_choice_is_reused_on_cpu_rejoin(self):
        src = _make_striped_scene(64, 64)
        thing = np.zeros(src.shape[:2], dtype=bool)
        thing[24:38, 24:38] = True
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp)

            def runner(steps, seed):
                draft = stage / "draft"
                draft.mkdir(exist_ok=True)
                Image.fromarray(src).save(draft / "pass-01.png")
                return {"whole_1": {"state": "ok"}}, {"whole_1": draft}

            initial = lfs.fill_behind(
                src, thing, "mug", pixel_art=True, runner=runner, stage=stage / "fill",
            )
            self.assertEqual(initial["style_mode"], "pixel_art")
            self.assertIs(initial["pixel_art"], True)
            rejoined = lfs.rejoin_behind(initial, stage=stage / "rejoin")
            self.assertEqual(rejoined["style_mode"], "pixel_art")
            forced_off = lfs.rejoin_behind(initial, pixel_art=False, stage=stage / "off")
            self.assertNotEqual(forced_off["style_mode"], "pixel_art")
            self.assertIs(forced_off["pixel_art"], False)

    def test_outline_only_reports_missing_sam_when_target_is_already_marked(self):
        from unittest import mock
        import remove_shared
        import segment

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = Image.new("RGB", (64, 64))
            src_path = root / "src.png"
            src.save(src_path)
            with mock.patch.object(segment, "find_sam3_weights", side_effect=FileNotFoundError), \
                 mock.patch.object(segment, "segment_image") as finder, \
                 mock.patch.object(lfs, "fill_behind") as draw:
                remove_shared.run(
                    {"outline_only": True, "box": [20, 20, 40, 40], "box_mode": "rectangle",
                     "stays": {"name": "cup", "box": [12, 12, 20, 20]}},
                    root / "preview", src, src_path, None, None, None,
                )
                finder.assert_not_called()
                draw.assert_not_called()
            facts = json.loads((root / "preview" / "removal.json").read_text())
            self.assertEqual(facts["status"], "outline only")
            self.assertFalse(facts["touching_parts"][0]["found"])
            self.assertTrue(any("SAM 3 is not installed" in note for note in facts["warnings"]))

    def test_removal_search_boxes_may_overlap(self):
        import contract

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src.png"
            Image.new("RGB", (64, 64)).save(src)
            step = {
                "id": "remove_mug",
                "kind": "edit",
                "engine": "klein",
                "keep_unchanged": True,
                "operation": "remove",
                "input": str(src),
                "element": "red mug",
                "behind": "wooden table",
                "stays": {"name": "blue cup", "box": [10, 10, 38, 38]},
                "goes_too": {"name": "shadow", "box": [22, 14, 48, 40]},
            }
            contract.step(step, {}, Path)
            step["stays"] = step["goes_too"] = {"element": "shadow"}
            with self.assertRaisesRegex(ValueError, "cannot reference the same mask or element"):
                contract.step(step, {}, Path)

    def test_same_search_word_can_mark_distinct_instances(self):
        import contract

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src.png"
            Image.new("RGB", (64, 64)).save(src)
            step = {
                "id": "remove_one_cup",
                "kind": "edit",
                "engine": "klein",
                "keep_unchanged": True,
                "operation": "remove",
                "input": str(src),
                "behind": "wooden table",
                "box": [12, 16, 28, 52],
                "stays": {"element": "cup", "box": [25, 14, 42, 48]},
                "goes_too": {"element": "cup", "box": [18, 17, 32, 48]},
            }
            contract.step(step, {}, Path)

    def test_remove_and_outline_only_plan_without_prompt(self):
        import contract
        import visual

        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            src_p = tp / "src.png"
            Image.fromarray(np.full((64, 64, 3), 128, dtype=np.uint8)).save(src_p)
            base = {
                "kind": "edit",
                "engine": "klein",
                "keep_unchanged": True,
                "operation": "remove",
                "input": str(src_p),
                "element": "red mug",
                "behind": "wooden table",
                "stays": ["blue cup"],
                "seed": 17,
            }
            for tag, extra in (
                ("remove", {}),
                ("outline_only", {"outline_only": True}),
                ("rejoin", {"rejoin": str(tp)}),
            ):
                step = {"id": f"s_{tag}", **base, **extra}
                contract.step(step, {}, lambda p: Path(p))
                built = []
                visual.visual(step, None, lambda p: Path(p), lambda g: built.append(g) or g)
                self.assertEqual(len(built), 1, msg=f"{tag} did not build planning graph without prompt")


if __name__ == "__main__":
    unittest.main()
