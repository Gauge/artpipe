"""Unit tests for group removal mends (overlap resolution, stays replacement, shadow traces,
stay interior holes & prompt completion, silhouette plan warning, and localized fault repair)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from scipy import ndimage as ndi
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "artpipe"))

import contract  # noqa: E402
import draft_join  # noqa: E402
import layer_fill_shared as lfs  # noqa: E402
import repaint  # noqa: E402


def _bg(h: int = 240, w: int = 320) -> np.ndarray:
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    r = np.clip(170 + 18 * np.sin(xx / 17.0) + 12 * np.cos(yy / 19.0), 0, 255)
    g = np.clip(162 + 14 * np.cos(xx / 23.0) + 14 * np.sin(yy / 13.0), 0, 255)
    b = np.clip(148 + 16 * np.sin((xx + yy) / 29.0), 0, 255)
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


class TestGroupMends(unittest.TestCase):
    def test_the_light_pass_weighs_a_checkpoint_and_a_lora_of_its_own(self):
        """A picture made with other weights than the stock ones still gets its light pass."""
        with tempfile.TemporaryDirectory() as td:
            for name in ("checkpoints/own_hand.safetensors", "loras/own_line.safetensors"):
                file = Path(td) / "comfyui/models" / name
                file.parent.mkdir(parents=True)
                file.write_bytes(bytes(2 * 2**20))
            info = lfs.own_followup_info(
                {"family": "sdxl", "checkpoint": "own_hand.safetensors",
                 "loras": [{"file": "own_line.safetensors", "weight": 0.7}]}, home=Path(td))
        self.assertEqual(sorted(Path(k).name for k in info["weights"] if "own_" in k),
                         ["own_hand.safetensors", "own_line.safetensors"])

    def test_unrelated_masks_do_not_hide_a_contradictory_pair(self):
        src = _bg(60, 60)
        overlap, another_stay, another_go = np.zeros((3, 60, 60), dtype=bool)
        overlap[12:18, 12:18] = True
        another_stay[25:55, :30] = True
        another_go[25:55, 30:] = True
        with self.assertRaisesRegex(ValueError, "Contradictory"):
            lfs.resolve_stay_go_overlap(
                overlap | another_go, (overlap | another_stay).astype(np.float32),
                nb_items=[("bow", overlap), ("musician", another_stay)],
                go_items=[("rod", overlap), ("chair", another_go)],
            )

    def test_hole_at_border_leaves_fractional_stays_and_protect_unpainted(self):
        src = _bg(70, 90)
        target = np.zeros(src.shape[:2], bool)
        target[:12, :8] = True
        stays = np.zeros(src.shape[:2], np.float32)
        stays[3:5, :5] = 0.25
        protect = np.zeros_like(target)
        protect[:4, 8:11] = True
        marked, hole = lfs.paint_removal_hole(src, target, stays_mask=stays, protect=protect)
        fixed = (stays > 0) | protect
        self.assertFalse(hole[fixed].any())
        np.testing.assert_array_equal(marked[fixed], src[fixed])
        self.assertTrue(hole[0, 0])
        self.assertFalse(hole[-1, -1])

    def test_confirmed_removal_does_not_override_stay_or_protect(self):
        src = _bg(120, 128)
        draft = src.copy()
        target = np.zeros(src.shape[:2], bool)
        target[35:75, 35:85] = True
        draft[target] = [55, 52, 44]
        protect = np.zeros_like(target)
        protect[47:53, 48:56] = True
        stays = np.zeros(src.shape[:2], np.float32)
        stays[60:64, 55:59] = 0.5
        result, mask, _ = lfs.composite_wide_soft(
            src, draft, target, protect=protect, neighbours=stays, confirmed_remove=True, painted_hole=True,
            style_info={"style_mode": "general"},
        )
        np.testing.assert_array_equal(result[protect], src[protect])
        self.assertTrue((mask[stays > 0] <= 128).all())

    def test_a_piece_in_both_outlines_goes_to_one_side_as_a_whole(self):
        """The staying one keeps it, whatever its colours. What goes keeps it where it lies whole on the staying one."""
        go, stay, cup = np.zeros((3, 200, 240), bool)
        go[60:140, 50:115] = True
        stay[60:140, 105:185] = True
        cup[80:100, 140:160] = True
        new_go, new_nb, _, _, note = lfs.resolve_stay_go_overlap(go, stay.astype(np.float32))
        np.testing.assert_array_equal(new_go, go & ~stay)
        np.testing.assert_array_equal(new_nb > 0, stay)
        self.assertIsNone(note)
        new_go, new_nb, items, _, note = lfs.resolve_stay_go_overlap(
            go | cup, stay.astype(np.float32), nb_items=[("table #3", stay)], go_items=[("bag #4", go), ("cup #5", cup)])
        np.testing.assert_array_equal(new_go, go & ~stay | cup)
        np.testing.assert_array_equal(new_nb > 0, stay & ~cup)
        np.testing.assert_array_equal(items[0][1] > 0, stay & ~cup)
        self.assertIn("cup #5 lies on table #3", note)

    def test_a_staying_outline_ends_at_its_own_edge(self):
        """A bite in it, a hole, a scrap of the ground and a small closed part between it and what goes."""
        src = np.full((400, 400, 3), 225, np.uint8)
        dog, person = np.zeros((2, 400, 400), bool)
        dog[150:260, 60:200] = True
        person[60:340, 200:300] = True
        src[dog], src[person] = (150, 95, 50), (30, 35, 60)
        nose = np.zeros_like(dog)
        nose[195:207, 200:212] = True
        src[nose] = (12, 12, 12)
        found = dog.copy()
        found[256:, 100:130] = False            # a bite
        found[200:206, 100:106] = False         # a hole
        found[146:150, 70:90] = True            # a scrap of the ground
        wide = ndi.binary_dilation(person & ~nose, np.ones((3, 3)), iterations=lfs.MARGIN)
        out = lfs.stay_outline(src, found, wide)
        self.assertLess(int((out ^ (dog | nose)).sum()), 90)
        self.assertTrue(out[nose].all())
        self.assertTrue(out[200:206, 100:106].all())
        self.assertLess(int((out & person & ~nose).sum()), 30)

    def test_item4_rejoin_new_stays_replaces_old_stays(self):
        """Item 4: passing new stays on rejoin replaces old stays rather than merging them."""
        h, w = 192, 256
        src = _bg(h, w)
        tgt = np.zeros((h, w), bool)
        tgt[60:130, 95:160] = True
        s1 = np.zeros((h, w), bool)
        s1[60:130, 20:70] = True
        s2 = np.zeros((h, w), bool)
        s2[60:130, 185:235] = True
        src[tgt] = (195, 55, 45)
        src[s1] = (40, 150, 75)
        src[s2] = (45, 95, 200)
        # Draft removes tgt cleanly AND alters s1 (left) while keeping s2 (right)
        raw = _bg(h, w)
        raw[s2] = src[s2]
        raw[s1] = (230, 210, 60)

        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            sp, tp_m, rp = tp / "src.png", tp / "target.png", tp / "whole_1-raw.png"
            Image.fromarray(src).save(sp)
            Image.fromarray(tgt.astype(np.uint8) * 255).save(tp_m)
            Image.fromarray(raw).save(rp)
            prior = {
                "_source_path": str(sp),
                "_thing_mask_path": str(tp_m),
                "candidates": [{"id": "whole_1", "mode": "whole", "raw_path": str(rp)}],
            }
            # First rejoin locks s1 + s2
            rj1 = lfs.rejoin_behind(
                prior, stays=[{"name": "left", "mask": s1}, {"name": "right", "mask": s2}],
                stage=tp / "rj1", include_unfit=True,
            )
            self.assertEqual(set(rj1["stays_used"]), {"left", "right"})
            # Second rejoin supplies ONLY s2 -> must REPLACE s1 (s1 no longer in stays_used or neighbours_mask!)
            rj2 = lfs.rejoin_behind(
                rj1, stays=[{"name": "right", "mask": s2}],
                stage=tp / "rj2", include_unfit=True,
            )
            self.assertEqual(rj2["stays_used"], ["right"])
            nb2 = np.asarray(Image.open(rj2["_neighbours_mask_path"]).convert("L")) >= 128
            self.assertEqual(int((nb2 & s1).sum()), 0)
            self.assertGreater(int((nb2 & s2).sum()), 1000)

    def test_item6_removed_shadow_beside_intact_neighbour_is_taken(self):
        """Item 6: subtle relighting on an intact staying neighbour must not expand kept_domain onto
        a dark cast shadow that the draft already removed cleanly."""
        h, w = 240, 320
        bg = _bg(h, w)
        src = bg.copy()
        tgt = np.zeros((h, w), bool)
        tgt[70:150, 150:220] = True
        src[tgt] = (180, 70, 50)
        # Staying neighbour (bookshelf/person) on left
        nb = np.zeros((h, w), bool)
        nb[40:220, 20:105] = True
        src[nb] = (75, 65, 58)
        # Cast shadow of removed thing lying on floor right beside the staying neighbour (x=108..150, y=130..200)
        shadow = np.zeros((h, w), bool)
        shadow[130:200, 108:155] = True
        src[shadow] = np.clip(bg[shadow].astype(np.int16) - 65, 0, 255).astype(np.uint8)

        # Draft removes target AND shadow cleanly, and has a mild 10-level Klein tone shift inside intact nb
        draft = bg.copy()
        draft[nb] = np.clip(src[nb].astype(np.int16) + 10, 0, 255).astype(np.uint8)

        joined, _, wt, _ = draft_join.join(
            Image.fromarray(src), Image.fromarray(draft),
            exclude=tgt, neighbours=nb, follow_connected=True, painted_hole=True,
        )
        j_rgb = np.asarray(joined)[..., :3]
        # Shadow beside staying neighbour MUST be taken from the draft (source weight ~ 0, not blocked by kept_domain!)
        self.assertLess(float(np.asarray(wt)[145:185, 114:146].mean()), 5.0)
        # Staying neighbour stays byte-exact source
        np.testing.assert_array_equal(j_rgb[50:210, 30:95], src[50:210, 30:95])

    def test_item2_stay_interior_hole_filled_and_prompt_completes_held_parts(self):
        """Item 2: enclosed interior hole inside a staying outline (e.g. sheet music inside a music stand)
        is filled without intruding on target, and prompt asks to complete held/crossing parts."""
        stand = np.zeros((160, 160), bool)
        stand[30:130, 30:130] = True
        stand[55:95, 55:95] = False  # enclosed sheet-music hole (< 35% of stand area)
        filled = lfs._fill_stay_interior_holes(stand)
        self.assertTrue(filled[65:85, 65:85].all())

        # Hole containing target must NOT be filled
        tgt = np.zeros((160, 160), bool)
        tgt[65:85, 65:85] = True
        filled_excl = lfs._fill_stay_interior_holes(stand, exclude_mask=tgt)
        self.assertFalse(filled_excl[70, 70])

        prompt = lfs.build_fill_prompt(
            "dark-haired violinist", behind="wood panelled wall",
            neighbours=["bearded musician", "music stand"],
        )
        self.assertIn("hold", prompt.lower())
        self.assertIn("complete", prompt.lower())

    def test_item3_silhouette_fill_note_warns_on_tight_silhouette_and_skips_box(self):
        """Item 3: plan warns when a caller gives a tight silhouette mask for repaint method=fill."""
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            # Tight silhouette (L-shape / human-like fill ratio ~0.40)
            sil = np.zeros((200, 200), dtype=np.uint8)
            sil[30:170, 85:115] = 255
            sil[70:95, 50:150] = 255
            sil_p = tp / "target.png"
            Image.fromarray(sil).save(sil_p)
            note = repaint.silhouette_fill_note({"kind": "repaint", "method": "fill", "mask": str(sil_p)})
            self.assertIsNotNone(note)
            self.assertIn("box", note.lower())
            self.assertIn("protect", note.lower())

            # Plain solid rectangle mask -> no silhouette warning
            rect = np.zeros((200, 200), dtype=np.uint8)
            rect[40:160, 40:160] = 255
            rect_p = tp / "rect.png"
            Image.fromarray(rect).save(rect_p)
            self.assertIsNone(repaint.silhouette_fill_note({"kind": "repaint", "method": "fill", "mask": str(rect_p)}))

    def test_item5_fault_box_keeps_rest_of_box_byte_exact_and_emits_before_and_compare_200(self):
        """Item 5: fault_box pastes only fault + small rim while leaving rest of box byte-exact,
        saves before.png as an equal candidate, and builds compare-200.png at 200%."""
        h, w = 192, 256
        src = _bg(h, w)
        # Visible hand inside wider box [40, 40, 180, 160] and tiny 8-px pink speck at [96, 92, 104, 100]
        src[60:145, 55:90] = (210, 165, 138)
        src[92:100, 96:104] = (245, 70, 175)
        hard = repaint.box_to_mask([40, 40, 180, 160], (w, h))
        fault_hard = repaint._resolve_fault_paste_mask(
            {"fault_box": [96, 92, 104, 100]}, Path, (w, h), hard, feather_px=2,
        )
        self.assertIsNotNone(fault_hard)
        fm = np.asarray(fault_hard) > 0
        # Fault itself is inside paste mask, while the visible hand inside the wider box stays 0!
        self.assertTrue(fm[92:100, 96:104].all())
        self.assertFalse(fm[65:140, 58:85].any())
        with self.assertRaisesRegex(ValueError, "must intersect"):
            repaint._resolve_fault_paste_mask(
                {"fault_box": [4, 4, 9, 9]}, Path, (w, h), hard, feather_px=2,
            )

        # Compare-200 sheet has 2x zoomed before & after side-by-side
        after = src.copy()
        after[92:100, 96:104] = (120, 115, 108)
        sheet = repaint._build_compare_200(Image.fromarray(src), Image.fromarray(after), fault_hard)
        self.assertGreaterEqual(sheet.width, 200)
        self.assertGreaterEqual(sheet.height, 200)

    def test_fault_repaint_restores_all_channels_outside_the_paste(self):
        from test_repaint_block import _fake_render_factory

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rgba = np.dstack([_bg(129, 161), np.full((129, 161), 255, np.uint8)])
            rgba[20:100, 20:135, 3] = 110
            rgba[10:15, 10:18, 3] = 0
            Image.fromarray(rgba).save(root / "source.png")
            render, _ = _fake_render_factory(root)
            step = {"kind": "repaint", "id": "fault", "method": "fill", "engine": "sdxl",
                    "input": "source.png", "seed": 17, "box": [30, 30, 120, 100],
                    "fault_box": [60, 55, 72, 69], "prompt": "plain cloth", "work_pixels": 128 * 128}
            repaint.set_method(step)
            result = repaint.run_repaint(step, root, root.joinpath, render)
            outside = np.asarray(Image.open(root / "mask.png")) == 0
            np.testing.assert_array_equal(np.asarray(Image.open(result))[outside], rgba[outside])

    def test_hole_prompt_completes_touching_stays(self):
        prompt = lfs.build_hole_fill_prompt(
            "warm wood wall", neighbours=["left musician", "right musician"], touching_stays=["left musician"],
        )
        self.assertIn("Fill that whole flat blank hole with warm wood wall", prompt)
        self.assertIn("Complete the covered edge and hidden part of the left musician", prompt)

    def test_review_point1_opaque_stays_byte_exact_outside_approved_edge_band(self):
        """Review point 1: binary stays beyond the narrow approved 3-px edge band stay byte-for-byte identical."""
        h, w = 180, 240
        src = _bg(h, w)
        stays = np.zeros((h, w), dtype=bool)
        stays[30:150, 20:100] = True
        src[stays] = (65, 92, 138)
        # Add realistic interior texture inside the staying region that a broad matte trimap could disturb
        src[45:135, 35:85:4] = (88, 114, 158)
        thing = np.zeros((h, w), dtype=bool)
        thing[40:140, 100:180] = True
        src[thing] = (195, 85, 65)

        draft = _bg(h, w)
        # Draft slightly alters the staying person's tone (simulating Klein relighting)
        draft[stays] = (75, 102, 148)

        joined_im, _, _, facts = draft_join.join(
            Image.fromarray(src), Image.fromarray(draft),
            exclude=Image.fromarray(thing.astype(np.uint8) * 255),
            neighbours=Image.fromarray(stays.astype(np.uint8) * 255),
            follow_connected=True, painted_hole=True,
        )
        j_rgb = np.asarray(joined_im)[..., :3]
        self.assertEqual(facts["stays_changed_outside_edge_band"], 0)
        # Interior stays >= 4 px away from the hole are strictly byte-for-byte identical to source
        interior_stays = stays & (np.arange(w)[None, :] < 96)
        np.testing.assert_array_equal(j_rgb[interior_stays], src[interior_stays])

    def test_review_point3_distant_targets_get_separate_windows(self):
        """Review point 3: two distant 8x8 targets on a 200x100 canvas get their own windows, not the whole canvas."""
        src = _bg(100, 200)
        tgt = np.zeros((100, 200), dtype=bool)
        tgt[4:12, 4:12] = True
        tgt[88:96, 188:196] = True
        _, hole = lfs.paint_removal_hole(src, tgt)
        self.assertTrue(hole[tgt].all())
        # Two small local windows (~16x16 each = ~512 px), nowhere near the full 20,000-px canvas!
        self.assertLess(int(hole.sum()), 1000)
        self.assertFalse(hole[50, 100])

    def test_shared_fill_schedules_both_ways_or_only_the_requested_way(self):
        src = np.full((160, 180, 3), 220, dtype=np.uint8)
        target = np.zeros(src.shape[:2], dtype=bool)
        target[65:110, 70:110] = True
        src[target] = (90, 40, 30)
        with tempfile.TemporaryDirectory() as tmp:
            for way in ("both", "words", "hole"):
                calls = []

                def collect(steps, _seed):
                    calls.extend(steps)
                    return {}, {}

                lfs.fill_behind(src, target, "box", behind="wall", seeds=(17, 18),
                                runner=collect, stage=Path(tmp) / way, show_target=way)
                by_way = {"hole": [], "words": []}
                for st in calls:
                    if way == "both" or "tight_" not in st["id"]:
                        by_way["hole" if st["id"].startswith("hole_") else "words"].append(st["seed"])
                self.assertEqual(by_way["words"], [17, 18] if way != "hole" else [])
                self.assertEqual(by_way["hole"], [17, 18] if way != "words" else [])
                if way == "both":
                    self.assertEqual(len(calls), 4)
                    soft, coloured = [st for st in calls if st["id"].startswith("hole_")]
                    self.assertEqual((soft["seed"], coloured["seed"]), (17, 18))
                    self.assertIn("flat blank hole", soft["prompt"])
                    self.assertIn("bright magenta hole", coloured["prompt"])
                    with Image.open(Path(tmp) / way / "source_hole_colour.png") as image:
                        self.assertEqual(image.getpixel((80, 80)), (255, 0, 255))

    def test_rank_words_until_all_of_them_leave_the_thing(self):
        words = {"id": "whole_1", "way": "words", "mode": "whole"}
        other = {**words, "id": "whole_2", "notes": ["leftover_piece"]}
        hole = {"id": "hole_whole_1", "way": "hole", "mode": "whole"}
        self.assertEqual(lfs.unattended_decision([hole, words, other])["proposal"], "whole_1")
        words["notes"] = ["leftover_piece", "far_change_taken"]
        self.assertEqual(lfs.unattended_decision([words, other, hole])["proposal"], "hole_whole_1")
        self.assertEqual(lfs.unattended_decision([hole], show_target="hole")["proposal"], "hole_whole_1")
        self.assertIsNone(lfs.unattended_decision([hole], show_target="both")["proposal"])

    def test_a_draft_in_which_the_thing_still_stands_comes_last(self):
        for note in ("thing_stayed", "leftover_piece", "leftover_outline", "blue sleeve stayed", "No clear change in the box for the strap"):
            stands = {"id": "whole_1", "mode": "whole", "notes": [note], "composite": {"fits": True}}
            rough = {"id": "whole_2_tight_join", "mode": "tight", "notes": ["visible_band", "changed_outside", "new_colours"], "composite": {"fits": True}}
            unfit = {**rough, "id": "tight_3", "notes": ["join_not_fit"], "composite": {"fits": False}}
            hole = {**rough, "id": "hole_whole_1", "way": "hole"}
            for other in (rough, unfit, hole):
                with self.subTest(note=note, other=other["id"]):
                    self.assertEqual(lfs.unattended_decision([stands, other])["proposal"], other["id"])
            self.assertEqual(lfs.unattended_decision([stands])["proposal"], "whole_1")
            self.assertEqual(lfs.still_there(stands), [note])
        clear = {"id": "whole_4", "mode": "whole", "notes": ["stacked cases is gone as well"], "composite": {"fits": True}}
        self.assertEqual(lfs.still_there(clear), [])

    def test_words_keep_layer_line_ranking_for_connected_candidates(self):
        connected = {"id": "whole_1", "mode": "whole", "notes": ["changed_outside"], "composite": {"fits": True}}
        tight = {"id": "whole_1_tight_join", "mode": "whole", "notes": ["visible_band"], "composite": {"fits": True}}
        self.assertEqual(lfs.unattended_decision([tight, connected])["proposal"], "whole_1")

    def test_point1_unnamed_goes_box_never_enters_prompt_while_say_and_remove_belongs_do(self):
        """Point 1: unnamed goes_too/stays boxes and placeholders never enter any built prompt;
        caller `say` on a box and `remove_belongs` words do."""
        import contract
        import remove_shared

        # Names the tool made itself, and numbers, are no words for a model
        with tempfile.TemporaryDirectory() as tmp:
            boxes = [[8 * k, 8, 8 * k + 6, 40] for k in range(9)]
            made = [{"name": name, "box": box, "box_mode": "box", "auto": True}
                    for name, box in zip(("go 1", "go_2", "goes_too_box_1", "#3", "P1", "stay 1", "stay_2", "staying neighbour 1", "outline 4"), boxes)]
            asked = []

            def runner(steps, _):
                asked.extend(json.dumps(step) for step in steps)
                return {}, {}

            thing = np.zeros((128, 128), bool)
            thing[60:120, 20:90] = True
            try:
                lfs.fill_behind(_bg(128, 128), thing, "woman", behind="wood floor", goes_too=made[:5], stays=made[5:], runner=runner,
                                stage=Path(tmp) / "fill", show_target="both", confirmed_remove=True)
            except (RuntimeError, ValueError):
                pass                                            # the runner draws nothing
            words = " ".join(str(json.loads(step).get("prompt")) for step in asked).casefold()
            self.assertIn("woman", words)
            for name in (row["name"] for row in made):
                self.assertNotIn(name.replace("_", " "), words.replace("_", " "))

        # 1. `remove_belongs` and named `goes_too` enter the prompt once each
        p_named = lfs.build_fill_prompt(
            "woman in yellow", behind="rippling water",
            remove_belongs=["the wooden pole", "her water reflection"],
            goes_too=["the brass bucket", "the wooden pole"], neighbours=["left man"],
        )
        self.assertIn("Also remove the wooden pole, her water reflection, and the brass bucket.", p_named)
        self.assertIn("Keep the left man exactly as it is", p_named)

        # 3. Contract accepts `say` on goes_too box dict and `_resolve_region_specs` preserves `say` while
        #    leaving unnamed boxes out of spoken `names`
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            src_p = tp / "src.png"
            Image.fromarray(_bg(128, 128)).save(src_p)
            step = {
                "id": "rm", "kind": "edit", "keep_unchanged": True, "operation": "remove",
                "input": str(src_p), "element": "woman", "behind": "rippling water", "seed": 17,
                "remove_belongs": ["the wooden pole"],
                "goes_too": [
                    {"say": "the brass bucket", "box": [10, 10, 40, 40], "box_mode": "box"},
                    {"box": [50, 50, 80, 80], "box_mode": "box"},
                ],
            }
            contract.step(step, {}, Path)
            _, _, go_names, _, go_boxes, _ = lfs._resolve_region_specs(
                step["goes_too"], (128, 128), role="goes_too", return_items=True, return_boxes=True,
            )
            self.assertEqual(go_names, ["the brass bucket"])
            self.assertEqual(len(go_boxes), 2)
            self.assertEqual(go_boxes[0]["box"], [10, 10, 40, 40])
            self.assertEqual(go_boxes[1]["box"], [50, 50, 80, 80])

            # 4. End-to-end fill_behind prompt check with unnamed box + named box + remove_belongs
            tgt = np.zeros((128, 128), dtype=bool)
            tgt[20:60, 20:60] = True
            seen_prompts = []

            def fake_run(steps, _sd):
                for st in steps:
                    seen_prompts.append(st["prompt"])
                return {}, {}

            lfs.fill_behind(
                _bg(128, 128), tgt, "woman", behind="rippling water",
                remove_belongs=["the wooden pole"],
                goes_too=[
                    {"say": "the brass bucket", "box": [10, 10, 40, 40], "box_mode": "box"},
                    {"name": "go_2", "auto": True, "box": [60, 60, 90, 90], "box_mode": "box"},
                ],
                runner=fake_run, stage=tp / "fb", show_target="words",
            )
            self.assertTrue(seen_prompts)
            for pr in seen_prompts:
                self.assertIn("the wooden pole", pr)
                self.assertIn("the brass bucket", pr)
                self.assertNotIn("go 2", pr.lower())
                self.assertNotIn("go_2", pr.lower())

    def test_point2_remove_belongs_searched_numbered_on_preview_and_reports_not_found(self):
        """Point 2: remove_belongs is searched in the same SAM 3 batch, numbered on outline-preview.png,
        and unfound items (such as shadows) are named as not found without triggering a second search on outlines_from."""
        import remove_shared
        import segment

        h, w = 128, 160
        src = _bg(h, w)
        tgt = np.zeros((h, w), dtype=bool)
        tgt[25:95, 55:105] = True
        bucket = np.zeros((h, w), dtype=bool)
        bucket[55:85, 105:130] = True

        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            src_p = tp / "src.png"
            Image.fromarray(src).save(src_p)
            sam_calls = []

            def fake_sam(image, out_dir, *, parts=None, **kw):
                sam_calls.append(dict(parts or {}))
                od = Path(out_dir)
                od.mkdir(parents=True, exist_ok=True)
                out_parts = []
                for pid, spec in (parts or {}).items():
                    if pid == "__target__":
                        Image.fromarray(tgt.astype(np.uint8) * 255).save(od / "t.png")
                        out_parts.append({"id": pid, "found": True, "mask": "t.png"})
                    elif isinstance(spec, dict) and spec.get("prompt") == "brass bucket":
                        Image.fromarray(bucket.astype(np.uint8) * 255).save(od / "b.png")
                        out_parts.append({"id": pid, "found": True, "mask": "b.png"})
                    else:
                        out_parts.append({"id": pid, "found": False, "mask": None})
                return {"parts": out_parts}

            step1 = {
                "id": "s1", "kind": "edit", "keep_unchanged": True, "operation": "remove",
                "outline_only": True, "input": str(src_p), "element": "woman",
                "remove_belongs": ["brass bucket", "her shadow on the water"],
                "seed": 17,
            }
            self.assertTrue(remove_shared.needs_finder(step1))
            out_dir = tp / "s1"
            with mock.patch.object(segment, "find_sam3_weights", return_value=Path("/fake/sam3")), \
                 mock.patch.object(segment, "segment_image", side_effect=fake_sam):
                ret = remove_shared.run(step1, out_dir, Image.fromarray(src).convert("RGBA"), src_p, None, None, None)

            self.assertEqual(len(sam_calls), 1)
            self.assertIn("__belongs_1__", sam_calls[0])
            self.assertIn("__belongs_2__", sam_calls[0])
            self.assertEqual(ret, out_dir / "outline-preview.png")
            facts = json.loads((out_dir / "removal.json").read_text())
            outlines = facts["outlines"]
            by_name = {row["name"]: row for row in outlines}
            self.assertTrue(by_name["brass bucket"]["found"])
            self.assertIsInstance(by_name["brass bucket"]["number"], int)
            self.assertFalse(by_name["her shadow on the water"]["found"])
            self.assertIn("not found", (by_name["her shadow on the water"].get("note") or "").lower())
            self.assertTrue(any("her shadow on the water" in w and "not found" in w.lower() for w in facts["warnings"]))

            # Follow-up step with outlines_from + #N for found item + box for unfound shadow needs ZERO SAM 3 search!
            bucket_num = by_name["brass bucket"]["number"]
            target_num = by_name["woman"]["number"]
            step2 = {
                "id": "d1", "kind": "edit", "keep_unchanged": True, "operation": "remove",
                "input": str(src_p), "outlines_from": str(out_dir / "removal.json"),
                "remove_target": f"#{target_num}", "behind": "rippling water",
                "remove_belongs": ["brass bucket", "her shadow on the water"],
                "goes_too": [bucket_num, {"box": [50, 95, 110, 120], "box_mode": "box"}],
                "seed": 17,
            }
            self.assertFalse(remove_shared.needs_finder(step2))
            with mock.patch.object(segment, "segment_image", side_effect=AssertionError("second SAM 3 call forbidden")):
                t2, _, _, goes2, _, _, _, _ = remove_shared.resolve_outlines(
                    step2, src_p, (w, h), tp / "s2",
                )
            self.assertTrue(np.any(t2))
            self.assertEqual(len(goes2), 2)

    def test_point3_pasted_back_arm_marked_and_rejoin_answer_takes_draft_there(self):
        """Point 3: where stays pasted a touching arm back over a draft that lowered it,
        pasted_back marks the place with a number, and answering that box in goes_too takes the draft there."""
        h, w = 220, 260
        bg = _bg(h, w)
        src = bg.copy()
        # Staying person on right (blue jacket) with a horizontal raised arm reaching into the target on the left
        stay_body = np.zeros((h, w), dtype=bool)
        stay_body[40:190, 155:230] = True
        stay_arm = np.zeros((h, w), dtype=bool)
        stay_arm[75:110, 110:155] = True  # touching arm (35x45 = 1575 px)
        stay_mask = stay_body | stay_arm
        src[stay_mask] = (45, 70, 155)
        tgt = np.zeros((h, w), dtype=bool)
        tgt[45:185, 45:112] = True
        src[tgt] = (205, 65, 55)

        # Draft removes target AND cleanly removes the raised arm (painting bg where the arm was), keeping the body!
        draft = bg.copy()
        draft[stay_body] = (45, 70, 155)

        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)

            def one_runner(steps, _sd):
                reps, dirs = {}, {}
                for st in steps:
                    if st["id"] != "whole_1":
                        continue
                    d = tp / "raw" / st["id"]
                    d.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(draft).save(d / "pass-01.png")
                    reps[st["id"]] = {"state": "ok"}
                    dirs[st["id"]] = d
                return reps, dirs

            r1 = lfs.fill_behind(
                src, tgt, "red figure", behind="grey backdrop",
                stays=[{"name": "blue person on the right", "mask": stay_mask}],
                runner=one_runner, stage=tp / "r1", show_target="words", max_neighbour_retries=0,
            )
            w1 = next(c for c in r1["candidates"] if c["id"] == "whole_1")
            pasted = w1["composite"].get("pasted_back") or []
            self.assertEqual(len(pasted), 1)
            self.assertEqual(pasted[0]["number"], 1)
            self.assertIn("B1", pasted[0]["say"])
            self.assertEqual(pasted[0].get("stay"), "blue person on the right")

            # Answering that B1 box on CPU rejoin takes the draft in the arm while keeping the staying body intact!
            r2 = lfs.rejoin_behind(
                r1,
                goes_too=[{"box": pasted[0]["box"], "box_mode": "box"}],
                stage=tp / "r2", choose="whole_1",
            )
            out_im = r2["image"]
            self.assertLess(float(np.mean(np.abs(out_im[stay_arm].astype(float) - bg[stay_arm]))), 8.0)
            np.testing.assert_array_equal(out_im[50:180, 170:220], src[50:180, 170:220])
            w1_after = next(c for c in r2["candidates"] if c["id"] == "whole_1")
            self.assertFalse(w1_after["composite"].get("pasted_back"))

    def test_point5_kept_from_source_neighbour_never_claims_is_gone_as_well(self):
        """Point 5: when a raw draft erases a staying neighbour that stays keeps intact in the joined output,
        never claim '<name> is gone as well'; only use 'is gone as well' when missing in the output."""
        h, w = 180, 220
        bg = _bg(h, w)
        src = bg.copy()
        nb = np.zeros((h, w), dtype=bool)
        nb[30:150, 20:80] = True
        src[nb] = (35, 90, 170)
        tgt = np.zeros((h, w), dtype=bool)
        tgt[35:155, 110:175] = True
        src[tgt] = (200, 60, 50)
        raw_erased_both = bg.copy()
        out_kept_nb = bg.copy()
        out_kept_nb[nb] = src[nb]

        lost_kept, rows_kept = lfs._check_neighbours_lost(
            src, raw_erased_both, tgt, [("left worker", nb)], output_rgb=out_kept_nb,
        )
        self.assertEqual(lost_kept, ["left worker"])
        self.assertTrue(rows_kept[0]["gone_in_draft"])
        self.assertFalse(rows_kept[0]["gone_in_output"])
        self.assertTrue(rows_kept[0]["kept_from_source"])

        lost_gone, rows_gone = lfs._check_neighbours_lost(
            src, raw_erased_both, tgt, [("left worker", nb)], output_rgb=raw_erased_both,
        )
        self.assertEqual(lost_gone, ["left worker"])
        self.assertTrue(rows_gone[0]["gone_in_output"])
        self.assertFalse(rows_gone[0]["kept_from_source"])

    def test_point6_also_gone_names_the_rest_beside_an_answer(self):
        """A rest that touches an answered place may be the same thing or a neighbour: it gets a number."""
        h, w = 220, 260
        bg = _bg(h, w)
        src = bg.copy()
        tgt = np.zeros((h, w), dtype=bool)
        tgt[40:140, 20:70] = True
        src[tgt] = (210, 55, 45)
        # Tall two-tone lantern (upper bright yellow y=50..85, mid neutral band y=85..92, lower bright orange y=92..125)
        src[50:85, 110:145] = (245, 225, 65)
        src[85:92, 110:145] = (145, 140, 130)  # changed vs bg, connects upper & lower halves
        src[92:125, 110:145] = (235, 120, 40)
        # Unrelated distant bright green bottle at x=195..235, y=60..115
        src[60:115, 195:235] = (45, 215, 75)

        draft = bg.copy()  # erased target, whole lantern, AND distant bottle
        ans = np.zeros((h, w), dtype=bool)
        ans[50:115, 110:145] = True
        findings = lfs.also_gone(src, draft, tgt, answered=ans)
        self.assertEqual(len(findings), 2)                      # the bottle, and the foot of the lantern
        self.assertTrue(any(f["box"][0] >= 185 for f in findings))
        self.assertTrue(any(f["box"][0] < 150 and f["box"][1] >= 110 for f in findings))
        ans[85:] = False                                        # the upper half alone was answered
        findings = lfs.also_gone(src, draft, tgt, answered=ans)
        self.assertEqual(len(findings), 2)
        self.assertTrue(any(f["box"][0] < 150 and f["box"][1] >= 85 for f in findings))

    # -- what goes along, what stays, and who says so ----------------------------------------------------

    def _hits(self, *places, shape=(120, 200)):
        out = []
        for x0, y0, x1, y1 in places:
            mask = np.zeros(shape, bool)
            mask[y0:y1, x0:x1] = True
            out.append({"mask": mask})
        return out

    def test_of_several_outlines_the_one_in_her_hands_goes(self):
        import remove_shared

        near = self._hits([30, 10, 84, 110])[0]["mask"]
        hers, his, both = self._hits([80, 30, 110, 60], [150, 50, 190, 80], [83, 70, 120, 100])
        none = np.zeros_like(near)
        pick = lambda hits, stays=none: remove_shared._that_goes(hits, near, stays)  # noqa: E731
        self.assertIs(pick([his]), his)                                         # one hit goes
        self.assertIs(pick([his, hers]), hers)
        self.assertIs(pick([hers, both]), hers)                                 # it touches much more
        self.assertIsNone(pick([his, his]))                                     # none touches
        self.assertIsNone(pick(self._hits([80, 30, 110, 60], [80, 70, 110, 100])))      # both do
        inside = self._hits([140, 20, 200, 115])[0]["mask"]
        self.assertIsNone(pick([his], inside))                                  # it is held by one who stays
        self.assertIs(pick([his, hers], inside), hers)

    def test_a_word_leaves_what_lies_in_on_or_across_what_stays(self):
        """A cup in his hands beside her, one across two who stay, a pole between her and him: named, and left until its number is said."""
        cases = ({"word": [78, 40, 108, 70], "man": [[75, 10, 155, 110]]}, {"word": [135, 10, 175, 110], "man": [[120, 20, 155, 100], [155, 20, 190, 100]]},
                 {"word": [68, 50, 132, 65], "man": [[130, 10, 180, 110]]})
        for case in cases:
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp:
                found = {"woman": [[20, 10, 70, 110]], "cup": [case["word"]], **{f"man {n}": [box] for n, box in enumerate(case["man"])}}
                stays = [word for word in found if word.startswith("man")]
                kept, goes, notes, _ = self._belongs(Path(tmp), {"element": "woman", "remove_belongs": ["cup"], "stays": stays}, found)
                self.assertEqual(goes, [])
                self.assertEqual([row["name"] for row in kept], [*stays, "cup"])
                self.assertIn(f'"goes_too": ["#{kept[-1]["number"]}"]', notes[0])

    def test_a_stay_word_for_everybody_does_not_keep_the_one_who_goes(self):
        found = {"middle person": [[70, 10, 120, 110]], "person": [[20, 10, 68, 110], [70, 10, 120, 110], [122, 10, 170, 110]]}
        with tempfile.TemporaryDirectory() as tmp:
            stays, _, _, _ = self._belongs(Path(tmp), {"element": "middle person", "stays": ["person"]}, found)
            mask = np.asarray(Image.open(stays[0]["mask"])) > 0
            self.assertFalse(mask[20:100, 80:110].any())
            self.assertTrue(mask[20:100, 30:60].all() and mask[20:100, 130:160].all())

    def test_a_word_on_a_rejoin_still_sees_the_older_stays(self):
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            _, saved = self._belongs(tp, {"element": "woman", "outline_only": True, "stays": ["seated man"]}, self.FOUND)
            stays, goes, _, _ = self._belongs(tp, {"rejoin": str(saved), "remove_belongs": ["horn"]}, self.FOUND)
            self.assertEqual(([row["name"] for row in goes], [row["name"] for row in stays]), (["horn"], ["horn"]))
            far = {"horn": [[150, 50, 190, 80]]}
            stays, goes, _, _ = self._belongs(tp, {"rejoin": str(saved), "remove_belongs": ["horn"]}, far)
            self.assertEqual((goes, len(stays)), ([], 1))

    def _belongs(self, tp, more, found):
        """`resolve_outlines` of a removal, with a finder that knows `found`: {word: [box, ...]}."""
        import remove_shared
        import segment

        h, w = 120, 200
        src_p = tp / "src.png"
        Image.fromarray(_bg(h, w)).save(src_p)

        def finder(image, out_dir, *, parts=None, **_):
            out_dir = Path(out_dir)
            rows = []
            for pid, spec in parts.items():
                hits = self._hits(*found.get(spec.get("prompt"), ()))
                names = [f"{pid}{i}.png" for i in range(len(hits))]
                for name, hit in zip(names, hits):
                    Image.fromarray(hit["mask"].astype(np.uint8) * 255).save(out_dir / name)
                rows.append({"id": pid, "found": bool(hits), "mask": names[0] if names else None,
                             "instances": [{"mask": name} for name in names]})
            return {"parts": rows}

        step = {"id": "s", "kind": "edit", "keep_unchanged": True, "operation": "remove", "input": str(src_p), "seed": 17,
                "behind": "wall", **more}
        dest = tp / f"d{len(list(tp.iterdir()))}"
        with mock.patch.object(segment, "find_sam3_weights", return_value=Path("/x")), \
             mock.patch.object(segment, "segment_image", side_effect=finder):
            if step.get("outline_only"):
                remove_shared.run(step, dest, Image.open(src_p).convert("RGBA"), src_p, None, None, None)
                return json.loads((dest / "removal.json").read_text()), dest / "removal.json"
            _, info, stays, goes, _, _, _, notes = remove_shared.resolve_outlines(step, src_p, (w, h), dest)
        return stays or [], goes or [], notes, info["_used_outlines"]

    FOUND = {"woman": [[30, 10, 80, 110]], "horn": [[80, 30, 110, 60], [150, 50, 190, 80]], "bag": [[60, 80, 95, 110]],
             "seated man": [[140, 20, 200, 115]]}

    def test_a_shared_piece_has_a_number_and_is_turned_round_by_it(self):
        found = {"woman": [[30, 10, 90, 110]], "pole": [[70, 5, 150, 115]]}
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            seen, saved = self._belongs(tp, {"element": "woman", "outline_only": True, "stays": [{"element": "pole"}]}, found)
            row = next(row for row in seen["outlines"] if row["role"] == "overlap")
            self.assertEqual(row["box"][0], 70)
            self.assertIn(f'pole #2 keeps it. If woman is in front there: "goes_too": ["#{row["number"]}"].', " ".join(seen["warnings"]))
            import remove_shared
            step, said, outlines = remove_shared._place_answers(
                {"operation": "remove", "outlines_from": str(saved), "remove_target": "#1", "stays": ["#2"], "goes_too": [f"#{row['number']}"]}, seen, saved.parent)
            self.assertEqual((step["stays"], "goes_too" in step, said), (["#2"], False, {f"#{row['number']}": "goes"}))
            read = lambda path: np.asarray(Image.open(path)) > 0  # noqa: E731
            piece, pole = read(outlines[f"#{row['number']}"]), read(saved.parent / seen["outlines"][1]["mask"])
            _, left, *_ = lfs._settle(np.zeros(pole.shape, bool), "woman", (None, [("pole #2", pole)], []), (None, [], []), boxes=(), protect=None,
                                      places=lfs._with_answers([], said, outlines, pole.shape))
            np.testing.assert_array_equal(left > 0, pole & ~piece)

    def test_what_belongs_goes_in_a_direct_run_after_a_preview_and_on_a_rejoin(self):
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            belongs = {"remove_belongs": ["bag"]}
            _, goes, notes, used = self._belongs(tp, {"element": "woman", **belongs}, self.FOUND)
            self.assertEqual([row["name"] for row in goes], ["bag"])
            self.assertEqual([row["name"] for row in used["goes_too"]], ["bag"])
            self.assertEqual(notes, [])
            seen, saved = self._belongs(tp, {"element": "woman", "outline_only": True, **belongs}, self.FOUND)
            for more in ({"outlines_from": str(saved), "remove_target": "#1"}, {"rejoin": str(saved)}):
                _, again, _, _ = self._belongs(tp, {**more, **belongs}, {})             # nothing is searched twice
                self.assertEqual([(row["name"], row["number"]) for row in again], [("bag", 2)], more)
                _, fresh, _, _ = self._belongs(tp, {**more, "remove_belongs": ["horn"]}, self.FOUND)
                self.assertEqual([row["name"] for row in fresh], ["horn"], more)

    def test_a_word_never_takes_what_stays_and_asks_when_it_cannot_tell(self):
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            stays, goes, notes, used = self._belongs(
                tp, {"element": "woman", "remove_belongs": ["horn"], "stays": ["seated man"]}, self.FOUND)
            with Image.open(goes[0]["mask"]) as mask:
                self.assertFalse(np.asarray(mask)[:, 140:].any())
            self.assertEqual(len(goes), 1)
            self.assertEqual([row["name"] for row in stays], ["seated man", "horn"])    # his horn is kept, without a word in the prompt
            self.assertTrue(stays[1]["auto"])
            self.assertIn(f"#{goes[0]['number']} goes", notes[0])
            self.assertIn(f"left: #{stays[1]['number']}", notes[0])
            two = {**self.FOUND, "horn": [[80, 20, 110, 50], [80, 70, 110, 100]]}
            _, goes, notes, used = self._belongs(tp, {"element": "woman", "remove_belongs": ["horn"]}, two)
            self.assertEqual((goes, used["goes_too"]), ([], []))
            self.assertIn("Which one", notes[0])
            _, goes, notes, _ = self._belongs(
                tp, {"element": "woman", "goes_too": ["seated man"], "stays": ["seated man"]}, self.FOUND)
            self.assertEqual(goes, [])
            self.assertIn("touches what stays", notes[0])

    def test_numbers_of_a_removal_sheet_are_answers(self):
        """P and B in `goes_too` take the draft at the pieces without a finder; P in `stays` is searched and comes to the older stays."""
        import remove_shared

        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            _, saved = self._belongs(tp, {"element": "woman", "outline_only": True, "stays": ["seated man"]}, self.FOUND)
            doc = json.loads(saved.read_text())
            pieces = [[80, 30, 110, 60], [84, 60, 100, 70]]
            doc["places"] = [{"mark": "P1", "box": [80, 30, 110, 70], "boxes": pieces}, {"mark": "B1", "box": [140, 40, 150, 60], "boxes": [[140, 40, 150, 60]]}]
            saved.write_text(json.dumps(doc))
            step = {"operation": "remove", "rejoin": str(saved)}
            read = lambda more: remove_shared._place_answers({**step, **more}, doc, saved.parent)  # noqa: E731
            look = [{"box": [80, 30, 110, 70], "place": "P1"}]
            self.assertEqual(read({"goes_too": ["p1", "B1"]}), (step, {"P1": "goes", "B1": "goes"}, {}))
            self.assertEqual(read({"goes_too": "P1"}), (step, {"P1": "goes"}, {}))
            self.assertEqual(read({"stays": ["B1"]}), (step, {"B1": "stays"}, {}))
            self.assertEqual(read({"stays": ["horn", "P1"]}), ({**step, "stays": ["horn"], "also_stays": look}, {"P1": "stays"}, {}))
            self.assertEqual(read({"stays": ["P1 van", 2]}), ({**step, "stays": ["P1 van", 2]}, {}, {}))
            for more in ({"goes_too": ["P7"]}, {"stays": ["B2"]}):
                with self.assertRaisesRegex(ValueError, r"has no (P7|B2); it has P1, B1\."):
                    read(more)
                with self.assertRaisesRegex(ValueError, "has no"):
                    remove_shared.needs_finder({**step, **more})
            self.assertFalse(remove_shared.needs_finder({**step, "goes_too": ["P1", "B1"]}))
            self.assertTrue(remove_shared.needs_finder({**step, "stays": ["P1"]}))
            self.assertFalse(remove_shared.needs_finder({"operation": "remove", "rejoin": "@later", "goes_too": ["P1"]}))
            stays, _, _, used = self._belongs(tp, read({"stays": ["P1"]})[0], {None: [[80, 30, 110, 60]]})
            self.assertEqual([row["name"] for row in used["stays"]], ["seated man"])         # an answer is no outline that the caller gave
            self.assertEqual(stays[0]["place"], "P1")
            for more in ({"stays": ["P1"], "goes_too": ["p1"]}, {"stays": ["B1"], "goes_too": ["horn", "B1"]}, {"stays": [2], "goes_too": ["#2"]},
                         {"stays": [[1, 2, 30, 40]], "goes_too": [{"box": [1, 2, 30, 40], "box_mode": "box"}]}):
                with self.assertRaisesRegex(ValueError, "in `stays` and in `goes_too`; write each in one of them"):
                    read(more)
            gone = {**step, "rejoin": str(tp / "gone"), "goes_too": ["P1"]}
            with self.assertRaisesRegex(ValueError, "is no longer there, so P1 name nothing"):
                remove_shared.run(gone, tp / "out", Image.new("RGBA", (200, 120)), tp / "a.png", None, None, None)

    def test_real_names_reach_the_prompt_and_made_up_ones_do_not(self):
        for name in ("box", "region", "P51", "S500", "box 3", "layer 2", "mask", "layer cake"):
            prompt = lfs.build_fill_prompt(name, neighbours=[name], goes_too=[name])
            for part in (f"Remove the {name} and", f"Also remove the {name}.", f"Keep the {name} exactly"):
                self.assertIn(part, prompt)
        for name in ("Éléphant", "garçon", "horn"):
            self.assertIn(f"Keep the {name} exactly", lfs.build_fill_prompt("man", neighbours=[name]))
        for name in ("der Eimer", "la boîte", "l'arbre", "箱", "собака", "l’arbre", "d'eau", "un'auto", "i cani", "unos perros", "einer Frau"):
            self.assertIn(f"Keep {name} exactly", lfs.build_fill_prompt("man", neighbours=[name]))
        prompt = lfs.build_fill_prompt("man", goes_too=['sign that says "BOX".', "her shadow on the ground"])
        self.assertTrue(prompt.endswith('Also remove the sign that says "BOX".'), prompt)
        mask = np.ones((20, 20), bool)
        specs = [{"name": "stays_1", "auto": True, "mask": mask}, {"name": "box", "mask": mask, "number": 4}]
        _, _, names, items, _ = lfs._resolve_region_specs(specs, (20, 20), role="stays", return_items=True)
        self.assertEqual(names, ["box"])
        self.assertEqual([label for label, _ in items], ["stays_1", "box #4"])

    def test_say_counts_with_a_number(self):
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            _, saved = self._belongs(tp, {"element": "woman", "outline_only": True, "remove_belongs": ["bag"]}, self.FOUND)
            _, goes, _, _ = self._belongs(
                tp, {"outlines_from": str(saved), "remove_target": "#1", "goes_too": [{"number": 2, "say": "red bag"}]}, {})
            self.assertEqual([row["name"] for row in goes], ["red bag"])

    def test_an_answered_box_is_cut_out_of_stays_with_a_note_but_not_out_of_protect(self):
        dog = np.zeros((100, 100), bool)
        dog[20:80, 40:70] = True
        guard = np.zeros((100, 100), bool)
        guard[20:30, 40:70] = True
        box = {"name": "", "box": [30, 10, 80, 50]}
        _, alpha, items, _, note = lfs.resolve_stay_go_overlap(
            None, dog.astype(np.float32), nb_items=[("dog #4", dog)], boxes=[box], protect=guard)
        self.assertFalse(alpha[30:50].any())
        self.assertTrue(alpha[20:30, 40:70].all())
        self.assertTrue(alpha[50:80, 40:70].all())
        self.assertEqual(int(items[0][1].sum()), int((alpha > 0).sum()))
        self.assertIn("600 px of dog #4", note)

    def _drafts(self, tp, pictures):
        """A runner that draws these pictures as whole_1, whole_2 ..., and nothing else."""
        def run(steps, _seed):
            reports, dirs = {}, {}
            for step in steps:
                if step["id"] in pictures:
                    folder = tp / "raw" / step["id"]
                    folder.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(pictures[step["id"]]).save(folder / "pass-01.png")
                    reports[step["id"]], dirs[step["id"]] = {"state": "ok"}, folder
            return reports, dirs
        return run

    def _held(self):
        """A figure with a horn beside it, and the drafts with and without the horn."""
        h, w = 480, 640
        rows, columns = np.mgrid[:h, :w]
        shade = 6 * np.sin(rows / 23) + 6 * np.sin(columns / 31) + np.random.default_rng(1).integers(-4, 5, (h, w))
        bg = np.clip(np.array([150, 170, 150]) + shade[..., None], 0, 255).astype(np.uint8)
        man, horn = np.zeros((h, w), bool), np.zeros((h, w), bool)
        man[100:420, 200:280] = True
        horn[180:260, 280:360] = True
        src = bg.copy()
        src[man], src[horn] = (60, 60, 130), (220, 170, 40)
        left = bg.copy()
        left[horn] = src[horn]
        return src, man, horn, bg, left

    def _fill(self, tp, drafts, **more):
        src, man, *_ = self._held()
        seeds = dict(zip(("whole_1", "whole_2", "whole_1_d2", "whole_2_d2"), drafts))
        count = {"drafts": [{"edit_model": "klein-4b"}, {"edit_model": "klein-9b"}]} if len(drafts) > 2 else {}
        return lfs.fill_behind(src, man, "man", behind="wall", runner=self._drafts(tp, seeds), stage=tp / "fill", show_target="words",
                               confirmed_remove=True, max_neighbour_retries=0, **count, **more)

    def test_what_most_drafts_lose_beside_the_thing_is_said_and_the_one_that_kept_it_comes_last(self):
        _, _, _, clean, left = self._held()
        with tempfile.TemporaryDirectory() as tmp:
            res = self._fill(Path(tmp), [left, clean, clean])
            place = next(p for p in res["places"] if p.get("goes_along"))
            self.assertEqual((place["mark"], place["taken_by"], place["of"]), ("P1", 2, 3))
            self.assertIn("2 of 3 drafts took away what lies at P1", place["say"])
            self.assertIn('"goes_too": ["P1"]', place["say"])
            self.assertIn("what lies at P1 stayed", next(c for c in res["candidates"] if c["id"] == "whole_1")["notes"])
            self.assertNotEqual(res["candidates"][0]["id"], "whole_1")
            self.assertNotIn(res["unattended_pick"], ("whole_1", "whole_1_tight_join"))
        with tempfile.TemporaryDirectory() as tmp:              # one against one: the marks as before
            res = self._fill(Path(tmp), [left, clean])
            self.assertEqual([p.get("goes_along") for p in res["places"]], [None])
            self.assertFalse(any("stayed" in note for c in res["candidates"] for note in c["notes"]))

    def test_a_dark_place_is_named_and_not_told_apart(self):
        """A black dog and a cast shadow at midday, in ink and at night: no measure tells them, so the caller is asked."""
        man = np.zeros((480, 640), bool)
        man[100:420, 200:280] = True
        for ground, value in ((235, 25), (240, 65), (240, 80), (235, 150), (42, 16), (45, 12)):
            src = np.full((480, 640, 3), ground, np.uint8)
            clean = src.copy()
            src[man], src[250:350, 330:480] = (60, 60, 130), value
            found = lfs.also_gone(src, clean, man)
            self.assertEqual([f.get("dark") for f in found], [True], (ground, value))
            cands = [{"id": f"whole_{k}", "notes": [], "patch": clean, "patch_box": [0, 0, 640, 480], "composite": {"also_gone": lfs.also_gone(src, clean, man, masks=True)}} for k in (1, 2, 3)]
            place, = lfs._weigh_places(src, cands, man, "man", vote=True)
            self.assertIn("something dark is gone here, a thing or a shadow", place["say"])
            self.assertIsNone(place.get("goes_along"))
            json.dumps([place, [c["composite"] for c in cands]])

    def test_pieces_of_one_thing_are_one_place_and_a_large_neighbour_is_none(self):
        h, w = 480, 640
        src = np.full((h, w, 3), 150, np.uint8)
        man = np.zeros((h, w), bool)
        man[100:420, 200:280] = True
        body, bell, other = [276, 180, 360, 260], [300, 80, 400, 184], [360, 260, 620, 460]
        for box, colour in ((other, (40, 90, 60)), (bell, (230, 180, 60)), (body, (200, 140, 20))):
            src[box[1]:box[3], box[0]:box[2]] = colour

        def draft(name, *gone):
            patch = src.copy()
            patch[man] = 150
            for box in gone:
                patch[box[1]:box[3], box[0]:box[2]] = 150
            return {"id": name, "notes": [], "passed": True, "patch": patch, "patch_box": [0, 0, w, h], "composite": {"also_gone": [{"box": box} for box in gone]}}

        cands = [draft("whole_1", body), draft("whole_2", body, bell, other), draft("tight_1", body, bell, other), draft("whole_3", bell, body), draft("tight_2")]
        places = lfs._weigh_places(src, cands, man, "man", vote=True)
        whole = [276, 80, 400, 260]
        self.assertEqual([(p["mark"], p["box"], p.get("goes_along")) for p in places], [("P1", whole, True), ("P2", other, None)])
        self.assertEqual(places[0]["boxes"], [bell, body])
        self.assertIn(f"3 of 5 drafts took away what lies at P1 {whole} as well", places[0]["say"])     # not the one that lost a piece of it
        self.assertIn('"goes_too": ["P1"]', places[0]["say"])
        self.assertIn('"stays": ["P1"]', places[0]["say"])
        notes = {c["id"]: c["notes"] for c in cands}
        self.assertIn("part of what lies at P1 stayed", notes["whole_1"])
        self.assertIn("what lies at P1 stayed", notes["tight_2"])
        self.assertFalse(any("stayed" in note for name in ("whole_2", "tight_1", "whole_3") for note in notes[name]))
        self.assertEqual({c["id"] for c in cands[-2:]}, {"whole_1", "tight_2"})

    def test_a_draft_that_tore_a_thing_apart_comes_after_one_that_took_it_whole(self):
        src, man, horn, clean, left = self._held()
        torn = left.copy()
        torn[180:200, 280:360] = clean[180:200, 280:360]
        rows = lambda *box: {"also_gone": [{"box": list(box)}]}  # noqa: E731
        cands = [{"id": name, "notes": [], "patch": patch, "patch_box": [0, 0, 640, 480], "composite": lost}
                 for name, patch, lost in (("whole_1", torn, rows(280, 180, 360, 200)), ("whole_2", clean, rows(280, 180, 360, 260)),
                                           ("tight_1", clean, rows(280, 180, 360, 260)), ("tight_2", left, {}))]
        place, = lfs._weigh_places(src, cands, man, "man", vote=True)
        self.assertIsNone(place.get("goes_along"))               # two against two
        self.assertEqual({c["id"]: [n for n in c["notes"] if "stayed" in n] for c in cands},
                         {"whole_1": ["part of what lies at P1 stayed"], "whole_2": [], "tight_1": [], "tight_2": []})
        self.assertEqual(cands[-1]["id"], "whole_1")

    def test_places_touch_along_a_side_and_the_largest_leads(self):
        def places(**lost):
            cands = [{"id": name, "notes": [], "composite": {"also_gone": [{"box": box, **more} for box, more in rows]}} for name, rows in lost.items()]
            return [(p["box"], p["drafts"]) for p in lfs._number_places(cands, "also_gone", "gone: P")]

        a, b, c = [100, 100, 150, 150], [150, 150, 220, 220], [220, 220, 290, 290]
        self.assertEqual(len(places(one=[(a, {}), (b, {}), (c, {})], two=[(a, {}), (b, {}), (c, {})])), 3)      # corners do not chain
        small, large = [200, 100, 240, 140], [235, 100, 315, 180]
        self.assertEqual(places(one=[(small, {})], two=[(small, {}), (large, {})], three=[(small, {}), (large, {})]),
                         [([200, 100, 315, 180], ["one", "two", "three"])])
        ring = np.ones((120, 120), bool)                        # around a thing it does not touch
        ring[10:110, 10:110] = False
        self.assertEqual(len(places(one=[([100, 100, 220, 220], {"mask": ring}), ([140, 140, 180, 180], {})])), 2)
        self.assertEqual(len(places(one=[(small, {"stay": "left"}), (large, {"stay": "right"})])), 2)

    def test_an_answered_box_that_is_still_full_is_noticed_and_comes_last(self):
        _, _, _, clean, left = self._held()
        with tempfile.TemporaryDirectory() as tmp:
            res = self._fill(Path(tmp), [left, clean], goes_too=[{"box": [276, 174, 366, 266], "box_mode": "box", "auto": True}])
            notes = {c["id"]: c["notes"] for c in res["candidates"]}
            self.assertIn("what lies in the box [276, 174, 366, 266] stayed", notes["whole_1"])
            self.assertFalse(any("stayed" in note for note in notes["whole_2"]))
            self.assertEqual(res["candidates"][-1]["id"].removesuffix("_tight_join"), "whole_1")
            self.assertEqual(res["unattended_pick"].removesuffix("_tight_join"), "whole_2")

    def test_later_stays_win_over_an_older_answer(self):
        src, _, horn, clean, left = self._held()
        box = {"box": [276, 174, 366, 266], "box_mode": "box", "auto": True}
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            for number, answer in enumerate((box, {"name": "horn", "mask": horn, "number": 2})):
                (tp / str(number)).mkdir()
                first = self._fill(tp / str(number), [clean, clean], goes_too=[answer])
                self.assertLess(np.abs(lfs.pick_candidate(first, "whole_1")["image"][horn].astype(int) - clean[horn]).max(), 12)
                back = lfs.rejoin_behind(first, stays=[{"name": "horn", "mask": horn, "number": 2}], stage=tp / f"back{number}",
                                         confirmed_remove=True, choose="whole_1")
                inner = np.s_[186:254, 288:352]
                np.testing.assert_array_equal(back["image"][inner], src[inner])
                self.assertTrue(any("older `goes_too` box" in n or "went before and now stays" in n for n in back["region_notes"]))

    def test_later_answers_give_the_picture_of_all_answers_at_once(self):
        h, w = 480, 640
        src, _, horn, clean, _ = self._held()
        lamp, ring = np.zeros((h, w), bool), np.zeros((h, w), bool)
        lamp[300:360, 290:340] = True
        ring[120:240, 80:196] = True
        ring[150:200, 110:160] = False                          # a stay with a hole, which the finder left open
        src = src.copy()
        src[lamp], src[ring] = (190, 60, 60), (70, 130, 60)
        bags = [{"name": "bag", "mask": horn}, {"name": "bag", "mask": lamp}]
        box = {"box": [400, 300, 470, 380], "box_mode": "box", "auto": True}
        stays = [{"name": "hoop", "mask": ring}]
        other = np.clip(clean.astype(int) + 9, 0, 255).astype(np.uint8)
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(self, "_held", lambda: (src, self.man, horn, clean, clean)):
            tp = Path(tmp)
            self.man = np.zeros((h, w), bool)
            self.man[100:420, 200:280] = True
            for name in ("once", "bare", "part"):
                (tp / name).mkdir()
            once = self._fill(tp / "once", [clean, other], goes_too=[*bags, box], stays=stays)
            again = lfs.rejoin_behind(once, stage=tp / "again", confirmed_remove=True, unattended=True)
            bare = self._fill(tp / "bare", [clean, other])
            later = lfs.rejoin_behind(bare, goes_too=[*bags, box], stays=stays, stage=tp / "later", confirmed_remove=True, unattended=True)
            part = self._fill(tp / "part", [clean, other], goes_too=bags[:1])
            two = lfs.rejoin_behind(part, goes_too=bags[1:], stays=stays, stage=tp / "two", confirmed_remove=True, unattended=True)
            three = lfs.rejoin_behind(two, goes_too=[box], stage=tp / "three", confirmed_remove=True, unattended=True)
            for name, res in (("again", again), ("later", later), ("three", three)):
                self.assertEqual([c["id"] for c in res["candidates"]], [c["id"] for c in once["candidates"]], name)
                self.assertEqual(res["goes_too_used"], once["goes_too_used"], name)
                for c in once["candidates"]:
                    np.testing.assert_array_equal(lfs.pick_candidate(res, c["id"])["image"], lfs.pick_candidate(once, c["id"])["image"], name)
            saved_tight = "whole_1_tight_join"
            self.assertIn(saved_tight, [c["id"] for c in bare["candidates"]])
            self.assertNotIn(saved_tight, [c["id"] for c in once["candidates"]])
            picked = lfs.rejoin_behind(
                bare, goes_too=[*bags, box], stays=stays, stage=tp / "picked",
                confirmed_remove=True, choose=saved_tight,
            )
            self.assertEqual(picked["proposal"], saved_tight)

    def test_a_thing_that_touches_the_answered_one_is_still_reported(self):
        h, w = 480, 640
        rng = np.random.default_rng(1)
        clean = np.clip(np.full((h, w, 3), (150, 170, 150)) + rng.integers(-4, 5, (h, w, 1)), 0, 255).astype(np.uint8)
        src = clean.copy()
        man, horn = np.zeros((h, w), bool), np.zeros((h, w), bool)
        man[100:420, 200:280], horn[180:260, 281:340] = True, True
        src[man], src[horn], src[200:300, 341:420] = (60, 60, 120), (200, 150, 40), (120, 60, 30)
        found = lfs.also_gone(src, clean, man, answered=horn)
        self.assertEqual(len(found), 1)
        self.assertLess(abs(found[0]["box"][0] - 341), 12)

    def test_every_place_of_about_100_px_has_a_number(self):
        """A dark thing on light ground, a cup close beside an answer, and what `stays` put back far from the one who goes."""
        rng = np.random.default_rng(1)
        clean = np.clip(np.full((480, 640, 3), 200) + rng.integers(-9, 10, (480, 640, 1)), 0, 255).astype(np.uint8)
        man = np.zeros((480, 640), bool)
        man[100:420, 200:280] = True
        post, sign, cup = np.s_[150:300, 400:430], np.s_[180:230, 400:490], np.s_[200:228, 344:369]
        for name, at, colour in (("post", post, (60, 60, 62)), ("sign", sign, (48, 50, 50)), ("cup", cup, (190, 70, 40))):
            src = clean.copy()
            src[man], src[at] = (60, 60, 120), colour
            horn = np.zeros(man.shape, bool)
            horn[180:260, 281:340] = True
            src[horn] = (200, 150, 40)
            found = lfs.also_gone(src, clean, man, answered=horn)
            self.assertEqual(len(found), 1, name)
            self.assertLess(abs(found[0]["pixels"] - src[at][..., 0].size), .2 * src[at][..., 0].size, name)
        body = np.zeros(man.shape, bool)
        body[100:420, 281:420] = True
        for at in (np.s_[200:225, 281:306], np.s_[200:240, 310:350], np.s_[200:212, 390:402]):
            src = clean.copy()
            src[man], src[body], src[at] = (60, 60, 120), (120, 60, 30), (230, 170, 130)
            draft, out = src.copy(), src.copy()
            draft[man] = out[man] = clean[man]
            draft[at] = (120, 60, 30)
            self.assertEqual(len(lfs.pasted_back_stays(src, draft, out, body.astype(np.float32), man, neighbour_items=[("woman", body)])), 1, at)

    def test_the_picture_does_not_depend_on_the_order_of_the_answers(self):
        """Numbers stay with their places, an answer holds until another one for the same number, and what stays is above what goes."""
        src, man, horn, clean, _ = self._held()
        src, spots = src.copy(), {"cup": np.s_[320:360, 280:330], "bird": np.s_[66:100, 215:262], "tile": np.s_[330:390, 140:200]}
        for at, colour in zip(spots.values(), ((190, 60, 60), (40, 90, 170), (70, 130, 60))):
            src[at] = colour
        src, man, horn, clean = (picture[::2, ::2].copy() for picture in (src, man, horn, clean))
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(self, "_held", lambda: (src, man, horn, clean, clean)):
            tp, count = Path(tmp), iter(range(99))
            first = self._fill(tp, [clean, np.clip(clean.astype(int) + 7, 0, 255).astype(np.uint8)])
            marks = {row["mark"]: row["box"] for row in first["places"] if row["mark"][0] == "P"}
            self.assertEqual(list(marks), ["P1", "P2", "P3", "P4"])

            def after(*steps, start=first):
                for more in steps:
                    start = lfs.rejoin_behind(start, stage=tp / f"r{next(count)}", confirmed_remove=True, **more)
                    self.assertLessEqual(marks.items(), {row["mark"]: row["box"] for row in start["places"]}.items())
                return start
            say = lambda **answers: {"answers": answers}  # noqa: E731
            box = {"goes_too": [{"box": [138, 87, 183, 133], "box_mode": "box", "auto": True}]}         # the horn, which is P1
            groups = (
                [(say(P1="goes", P2="stays", P3="goes"),), (say(P1="goes"), say(P2="stays"), say(P3="goes")), (say(P3="goes"), say(P2="stays"), say(P1="goes")),
                 (say(P1="stays"), say(P2="goes"), say(P3="goes", P2="stays"), say(P1="goes"))],
                [(say(P1="goes"),), (say(P1="goes"), say(P1="goes"))],
                [({**box, **say(P1="stays")},), (box, say(P1="stays")), (say(P1="stays"), box)],
            )
            for group in groups:
                results = [after(*steps) for steps in group]
                for res in results[1:]:
                    self.assertEqual([c["id"] for c in res["candidates"]], [c["id"] for c in results[0]["candidates"]])
                    for c in res["candidates"]:
                        np.testing.assert_array_equal(lfs.pick_candidate(res, c["id"])["image"], lfs.pick_candidate(results[0], c["id"])["image"])
                    said = [{row["mark"]: row.get("answer") for row in r["places"] if row["mark"] in marks} for r in (res, results[0])]
                    self.assertEqual(*said)
            inner = ndi.binary_erosion(horn, iterations=4)
            np.testing.assert_array_equal(lfs.pick_candidate(results[0], "whole_1")["image"][inner], src[inner])
            with self.assertRaisesRegex(ValueError, "has no P9; it has P1, P2, P3, P4"):
                after(say(P9="goes"))
            wider = ndi.binary_dilation(man, iterations=3)
            other = lfs.rejoin_behind(after(say(P2="stays")), thing_mask=wider, stage=tp / "wider", confirmed_remove=True)
            numbers = [row["number"] for row in other["places"] if row["mark"][0] == "P"]
            self.assertEqual(numbers[0], 2)                     # the answered one; the open ones have new numbers, never an old one
            self.assertTrue(all(number > 4 for number in numbers[1:]), numbers)
            top = max(numbers)
            for k, by in enumerate((5, 2)):                     # a number that names nothing any more stays used up on every later sheet
                other = lfs.rejoin_behind(other, thing_mask=ndi.binary_dilation(man, iterations=by), stage=tp / f"void{k}", confirmed_remove=True)
                other = lfs.rejoin_behind(other, stage=tp / f"after{k}", confirmed_remove=True)
                numbers = [row["number"] for row in other["places"] if row["mark"][0] == "P"]
                self.assertTrue(len(numbers) > 1 and all(number > top for number in numbers[1:]), (top, numbers))
                self.assertEqual(other["numbers_given"]["P"], max(numbers))
                top = max(numbers)
            with self.assertRaisesRegex(ValueError, "has no P1; it has P2"):
                after(say(P1="goes"), start=other)

    def test_what_was_put_back_and_stays_never_cuts_the_thing(self):
        thing, stay = np.zeros((2, 120, 160), bool)
        thing[20:100, 40:80], stay[40:60, 70:120] = True, True
        for given in (None, stay.astype(np.float32)):
            row = {"mark": "B1", "number": 1, "answer": "stays", "mask": stay, "name": "arm"}
            out, alpha, *_ = lfs._settle(thing, "man", (given, [("arm", stay)] if given is not None else [], ["arm"]), (None, [], []), boxes=(), protect=None, places=[row])
            bare, *_ = lfs._settle(thing, "man", (given, [("arm", stay)] if given is not None else [], ["arm"]), (None, [], []), boxes=(), protect=None)
            np.testing.assert_array_equal(out, bare)
            self.assertTrue((alpha > 0)[stay & ~thing].all())
            self.assertFalse(((alpha > 0) & out).any())

    def test_a_number_without_its_sheet_ends_with_one_sentence(self):
        import remove_shared

        step = {"operation": "remove", "element": "man"}
        for more in ({"goes_too": ["P1"]}, {"stays": "b2"}, {"neighbours": ["horn", " S3 "]}, {"goes_too": ["#4"]}, {"outlines_from": "@old", "stays": ["P1"]}):
            for read in (remove_shared._place_answers, remove_shared.needs_finder):
                with self.assertRaisesRegex(ValueError, r"is a number of a removal sheet; write the run of that sheet in `rejoin`, or name the thing in words\.$"):
                    read({**step, **more})
        for more in ({"goes_too": ["P1 van"]}, {"stays": ["S"]}, {"outlines_from": "@old", "stays": ["#4"]}):
            self.assertEqual(remove_shared._place_answers({**step, **more})[0], {**step, **more})
        with self.assertRaisesRegex(ValueError, "in `stays` and in `goes_too`; write each in one of them"):
            remove_shared._place_answers({**step, "stays": ["horn"], "goes_too": ["Horn"]})

    def test_what_reaches_out_of_the_fringe_counts_whole(self):
        """The corner of a suitcase behind the one who goes: a part of it lies in the pixels beside the outline that nobody reads."""
        rng = np.random.default_rng(1)
        clean = np.clip(np.full((480, 640, 3), 200) + rng.integers(-4, 5, (480, 640, 1)), 0, 255).astype(np.uint8)
        man = np.zeros((480, 640), bool)
        man[100:420, 200:280] = True
        corner, fringe = np.s_[200:214, 280:290], np.s_[200:260, 280:283]
        for at, count in ((corner, 1), (fringe, 0)):
            src = clean.copy()
            src[man], src[at] = (60, 60, 120), (190, 70, 40)
            found = lfs.also_gone(src, clean, man, masks=True)
            self.assertEqual(len(found), count, at)
        src[fringe] = clean[fringe]
        src[corner] = (190, 70, 40)
        src[250:400, 280:283] = (190, 70, 40)                   # a rim that does not touch it is not drawn in
        found = lfs.also_gone(src, clean, man, masks=True)
        self.assertEqual(len(found), 1)
        self.assertLess(abs(found[0]["pixels"] - 140), 45)
        self.assertLess(found[0]["box"][3], 220)
        self.assertEqual(found[0]["mask"].shape, (found[0]["box"][3] - found[0]["box"][1], found[0]["box"][2] - found[0]["box"][0]))

    def test_a_shared_piece_is_a_question_whoever_gets_it(self):
        """A strap over a body, a thing cut in two by the one that stays, and exactly half."""
        def mask(*box):
            return self._hits(box, shape=(200, 240))[0]["mask"]

        strap, body = mask(20, 90, 180, 96), mask(110, 20, 230, 190)
        row, = lfs.overlaps([("bag", strap)], [("woman", body)])
        self.assertEqual((row["goes"], row["asks"], int(row["piece"].sum())), (False, True, 420))
        go, two = mask(20, 80, 180, 120), mask(20, 20, 71, 190) | mask(129, 20, 180, 190)           # 63.8 % of it, in two pieces
        self.assertEqual([(r["goes"], r["asks"]) for r in lfs.overlaps([("bag", go)], [("woman", two)])], [(True, True)] * 2)
        half = mask(100, 20, 230, 190)
        self.assertEqual([(r["goes"], r["asks"]) for r in lfs.overlaps([("bag", go)], [("woman", half)])], [(True, True)])
        beside = mask(176, 20, 230, 190)                        # only the margin of the one that goes
        self.assertEqual([(r["goes"], r["asks"]) for r in lfs.overlaps([("bag", go)], [("woman", beside)])], [(False, False)])
        with tempfile.TemporaryDirectory() as tmp:              # both ways are said with a number, and the number turns it round
            tp = Path(tmp)
            seen, saved = self._belongs(tp, {"element": "hat", "outline_only": True, "stays": [{"element": "woman"}]}, {"hat": [[60, 20, 90, 50]], "woman": [[40, 10, 120, 110]]})
            row = next(row for row in seen["outlines"] if row["role"] == "overlap")
            self.assertIn(f'hat takes it. If woman #2 is in front there: "stays": ["#{row["number"]}"].', " ".join(seen["warnings"]))
            import remove_shared
            step = {"operation": "remove", "outlines_from": str(saved), "remove_target": "#1", "stays": ["#2", f"#{row['number']}"]}
            rest, said, outlines = remove_shared._place_answers(step, seen, saved.parent)
            self.assertEqual((rest["stays"], said), (["#2"], {f"#{row['number']}": "stays"}))
            hat, woman = np.zeros((2, 120, 200), bool)
            hat[16:54, 56:94], woman[10:110, 40:120] = True, True
            places = lfs._with_answers([], said, outlines, hat.shape)
            thing, alpha, *_ = lfs._settle(hat, "hat", (None, [("woman #2", woman)], []), (None, [], []), boxes=(), protect=None, places=places)
            self.assertFalse((thing & woman).any())
            self.assertTrue((alpha[woman] > 0).all())

    def test_a_clean_draft_comes_before_every_faulty_one(self):
        def draft(name, way="words", engine="klein-4b", notes=(), fits=True, **more):
            return {"id": name, "mode": "whole", "way": way, "engine": engine, "notes": list(notes), "composite": {"fits": fits}, **more}

        hole = draft("hole_whole_1", "hole")
        for bad in (draft("whole_1", fits=False), draft("whole_1", moved_stays=[{"name": "cup"}]), draft("whole_1", notes=["new_thing_appeared"]),
                    draft("whole_1", notes=["thing_stayed"]), draft("whole_1", notes=["raw_hole_colour_remains"])):
            for clean in (hole, draft("whole_2", engine="flux3-klein")):
                self.assertEqual(lfs.unattended_decision([bad, clean])["proposal"], clean["id"], bad)
                self.assertEqual(min([bad, clean], key=lfs._candidate_sort_key)["id"], clean["id"], bad)
        self.assertEqual(lfs.unattended_decision([hole, draft("whole_1"), draft("whole_2", engine="flux3-klein")])["proposal"], "whole_1")
        self.assertIsNone(lfs.unattended_decision([draft("whole_1", notes=["raw_hole_colour_remains"])])["proposal"])
        self.assertEqual(lfs.unattended_decision([draft("whole_1", notes=["possible_hole_colour_remains"])])["proposal"], "whole_1")

    def test_a_draft_that_lost_something_else_comes_after_all_that_kept_it(self):
        """A can beside the one who goes: gone in one draft, bitten by its tight join, whole in a draft that kept a rest of shade."""
        src, _, horn, clean, _ = self._held()
        with tempfile.TemporaryDirectory() as tmp:
            res = self._fill(Path(tmp), [clean, np.where(horn[..., None], src, clean).astype(np.uint8)])
            lost = [c["id"] for c in res["candidates"] if c.get("lost_beside")]
            self.assertIn("whole_1", lost)
            self.assertEqual([c["id"] for c in res["candidates"]][-len(lost):], lost)
            self.assertIn("whole_2", [c["id"] for c in res["candidates"]][:-len(lost)])
        keyed = lambda **more: lfs._candidate_sort_key({"id": "whole_1", "notes": [], **more})  # noqa: E731
        unfit = {"composite": {"fits": False}}
        order = [keyed(), keyed(**unfit), keyed(notes=[lfs._SHADE_STAYED]), keyed(notes=[lfs._SHADE_STAYED], **unfit), keyed(lost_beside=True),
                 keyed(lost_beside=True, **unfit), keyed(notes=["leftover_outline"]), keyed(notes=["thing_stayed"])]
        self.assertEqual(order, sorted(order))

    def test_the_order_of_four_real_removals(self):
        """The notes of saved drafts: pots before a can, a hydrant before a lamp, an arm and a tree. The best one looks right at full size."""
        shade, band, unfit = lfs._SHADE_STAYED, "visible_band", "join_not_fit"
        pictures = {                                            # name: notes, whether something else is lost; the best one last
            "can": {"whole_1_tight_join": ([], True), "whole_1": ([band, "far_change_taken"], True), "tight_2_tight_join": (["line_border_broken", unfit], True),
                    "hole_colour_tight_2_tight_join": ([band, shade], False), "hole_colour_tight_2": ([shade, "far_change_taken"], False)},
            "lamp": {"whole_1_tight_join": ([], True), "hole_colour_whole_2_tight_join": ([band, shade], False), "hole_whole_1_tight_join": ([band, shade], False),
                     "whole_1": ([band, "far_change_taken", unfit], True), "whole_2": ([unfit], False)},
            "arm": {"seed41": ([band, "far_change_taken", unfit], False), "seed53": ([band, "far_change_taken", unfit], False), "seed53_tight_join": ([band], False)},
            "tree": {"tight_2_tight_join": ([band], False), "tight_2": ([band, "changed_outside", "far_change_taken", unfit], False),
                     "whole_1_tight_join": ([], False), "whole_1": (["far_change_taken"], False)},
        }
        for name, drafts in pictures.items():
            cands = [{"id": key, "way": "hole" if key.startswith("hole_") else "words", "notes": notes, "lost_beside": lost, "composite": {"fits": unfit not in notes}}
                     for key, (notes, lost) in drafts.items()]
            self.assertEqual(min(cands, key=lfs._candidate_sort_key)["id"], list(drafts)[-1], name)

    def test_a_scrap_of_the_ground_is_no_lost_thing(self):
        """A lamp on a wall counts in the order of the drafts, a scrap of the painted wall does not."""
        rng = np.random.default_rng(3)
        wall = np.repeat(np.repeat(rng.integers(-22, 23, (60, 80, 1)), 8, axis=0), 8, axis=1)
        src = np.clip(np.array([170, 120, 70]) + wall, 0, 255).astype(np.uint8)
        man = np.zeros((480, 640), bool)
        man[100:420, 200:280] = True
        src[man], src[60:84, 400:420] = (60, 60, 130), (200, 40, 50)
        for box, first in (([400, 60, 420, 84], "whole"), ([400, 200, 412, 224], "lost")):
            cands = [{"id": name, "notes": notes, "patch": src, "patch_box": [0, 0, 640, 480], "composite": {"also_gone": lost}}
                     for name, notes, lost in (("lost", [], [{"box": box}]), ("whole", ["visible_band"], []))]
            lfs._weigh_places(src, cands, man, "man", vote=True)
            self.assertEqual(cands[0]["id"], first, box)

    def test_light_on_the_ground_is_no_lost_thing(self):
        """The draft puts a lit patch of the floor into shade; a tile of another colour that it takes is a thing."""
        rng = np.random.default_rng(1)
        shaded = np.clip(np.array([120, 110, 90]) + rng.integers(-4, 5, (480, 640, 1)), 0, 255).astype(np.uint8)
        man = np.zeros((480, 640), bool)
        man[100:420, 200:280] = True
        for colour, lit in ((None, True), ((150, 60, 60), None)):
            src = shaded.copy()
            src[300:340, 340:420] = np.clip(shaded[300:340, 340:420] * 1.4, 0, 255) if colour is None else colour
            src[man] = (60, 60, 130)
            found = lfs.also_gone(src, shaded, man, masks=True)
            self.assertEqual([f.get("lit") for f in found], [lit])
            cands = [{"id": "whole_1", "notes": [], "patch": shaded, "patch_box": [0, 0, 640, 480], "composite": {"also_gone": found}}]
            lfs._weigh_places(src, cands, man, "man", vote=True)
            self.assertEqual(cands[0]["lost_beside"], not lit)

    def test_a_join_that_bites_into_a_thing_says_so(self):
        rng = np.random.default_rng(1)
        clean = np.clip(np.full((480, 640, 3), 200) + rng.integers(-4, 5, (480, 640, 1)), 0, 255).astype(np.uint8)
        man, taken = np.zeros((2, 480, 640), bool)
        man[100:420, 200:280], taken[100:420, 190:310] = True, True
        src = clean.copy()
        src[man], src[200:300, 280:400] = (60, 60, 120), (190, 70, 40)
        found = lfs.also_gone(src, clean, man, taken=taken, masks=True)
        self.assertEqual(len(found), 1)
        self.assertTrue(found[0]["partly"])
        self.assertLess(abs(found[0]["pixels"] - 3000), 300)
        taken[:, 284:] = False                                  # only the pixels that nobody reads
        self.assertEqual(lfs.also_gone(src, clean, man, taken=taken), [])

    def test_a_large_outline_is_found_small_and_ends_at_full_size(self):
        h, w = 2600, 2400
        rows, columns = np.mgrid[:h, :w]
        body = (columns - 1200) ** 2 / 900 ** 2 + (rows - 1300) ** 2 / 1150 ** 2 < 1
        body[1000:1007, 2050:2350] = True                       # a thin part
        picture = np.where(body[..., None], np.uint8([120, 60, 40]), np.uint8([190, 200, 190])).astype(np.uint8)
        found = ndi.binary_dilation(body, iterations=5)
        with mock.patch.object(lfs, "_edge_of_stay", wraps=lfs._edge_of_stay) as search:
            out = lfs.stay_outline(picture, found, np.zeros((h, w), bool))
        self.assertLessEqual(max(search.call_args[0][0].shape), lfs.OUTLINE_SIDE)
        wrong = out != body
        self.assertLess(wrong.sum(), .002 * body.sum())
        self.assertTrue(out[1003, 2060:2330].all())
        many = np.zeros((h, w), bool)                           # many holes cost no more than one
        many[::1, ::1] = True
        many[10:-10:12, 10:-10:12] = False
        self.assertTrue(lfs._fill_stay_interior_holes(many).all())

    def test_what_is_thin_keeps_its_outline_on_a_large_picture(self):
        """A rod beside what goes, a rope and a lattice, 3 px wide each; the search sees a third of the pixels."""
        import cv2

        h, w = 900, 1500
        rod, rope, lattice, goes = np.zeros((4, h, w), np.uint8)
        rod[60:500, 100:103], goes[60:500, 103:300] = 1, 1
        cv2.line(rope, (400, 60), (900, 520), 1, 3)
        lattice[560:861, 700:1301] = 1
        for y in range(563, 850, 20):
            for x in range(703, 1290, 20):
                lattice[y:y + 17, x:x + 17] = 0
        body = np.zeros((h, w), np.uint8)
        body[600:860, 60:500] = 1
        wide = cv2.dilate(goes, np.ones((2 * lfs.MARGIN + 1,) * 2, np.uint8)) > 0
        for name, thin in (("rod", rod), ("rope", rope), ("lattice", lattice)):
            stay = (thin | body) > 0
            picture = np.full((h, w, 3), (190, 200, 190), np.uint8)
            picture[goes > 0], picture[stay] = (60, 70, 150), (120, 60, 40)
            holes = ndi.binary_fill_holes(stay)                 # small closed gaps are filled, whatever the size
            with mock.patch.object(lfs, "OUTLINE_SIDE", 500):
                out = lfs.stay_outline(picture, stay, wide)
            self.assertLessEqual(np.count_nonzero(stay & ~out), 4, name)
            self.assertLessEqual(np.count_nonzero(out & ~holes), 60, name)
            self.assertFalse((out & (goes > 0)).any(), name)

    def test_a_search_of_the_whole_picture_says_so(self):
        import contextlib
        import io

        mesh, body = np.zeros((2, 700, 700), bool)
        mesh[20:680, 20:680] = True
        for y in range(24, 676, 12):
            mesh[y:y + 8, 24:676] = False
        body[100:600, 100:600] = True
        for stay, told in ((mesh, "all "), (body, "")):
            picture = np.where(stay[..., None], np.uint8([120, 60, 40]), np.uint8([190, 200, 190])).astype(np.uint8)
            with mock.patch.object(lfs, "OUTLINE_SIDE", 500), contextlib.redirect_stderr(io.StringIO()) as log:
                lfs.stay_outline(picture, stay, np.zeros_like(stay))
            self.assertEqual("px are searched" in log.getvalue(), bool(told))

    def test_two_of_one_name_are_two(self):
        h, w = 180, 260
        bg = _bg(h, w)
        man, near, far = (np.zeros((h, w), bool) for _ in range(3))
        man[30:150, 20:70], near[30:150, 100:150], far[30:150, 190:240] = True, True, True
        src = bg.copy()
        src[man], src[near], src[far] = (200, 60, 50), (35, 90, 170), (35, 90, 170)
        draft = src.copy()
        draft[man], draft[far] = bg[man], bg[far]
        specs = [{"name": "woman", "mask": near, "number": 4}, {"name": "woman", "mask": far, "number": 5}]
        for order in (specs, specs[::-1]):
            with tempfile.TemporaryDirectory() as tmp:
                res = lfs.fill_behind(src, man, "man", behind="wall", stays=order, runner=self._drafts(Path(tmp), {"whole_1": draft}),
                                      stage=Path(tmp) / "f", show_target="words", max_neighbour_retries=0)
                notes = res["candidates"][0]["notes"]
                self.assertIn("woman #5 was gone in the raw draft (kept from source)", notes)
                self.assertFalse(any("woman #4" in note or "gone as well" in note for note in notes))

    def test_an_arm_of_its_own_is_marked_and_a_whole_neighbour_is_not(self):
        h, w = 480, 640
        bg = _bg(h, w)
        man, body, arm = (np.zeros((h, w), bool) for _ in range(3))
        man[100:420, 200:280], body[100:420, 340:440], arm[230:256, 281:340] = True, True, True
        src = bg.copy()
        src[man], src[body], src[arm] = (60, 60, 120), (120, 60, 30), (230, 170, 130)
        draft = src.copy()
        draft[man], draft[arm] = bg[man], bg[arm]
        out = src.copy()
        out[man] = bg[man]
        items, stays = [("woman #2", body), ("raised arm #3", arm)], (body | arm).astype(np.float32)
        found = lfs.pasted_back_stays(src, draft, out, stays, man, neighbour_items=items, lost_items={1})
        self.assertEqual([row["stay"] for row in found], ["raised arm #3"])
        draft[body] = bg[body]
        self.assertEqual(lfs.pasted_back_stays(src, draft, out, stays, man, neighbour_items=items, lost_items={0, 1}), [])

    def test_a_neighbour_that_is_missing_in_the_result_is_gone_as_well(self):
        h, w = 180, 260
        bg = _bg(h, w)
        man, dog = np.zeros((h, w), bool), np.zeros((h, w), bool)
        man[30:150, 20:70], dog[60:150, 110:190] = True, True
        src = bg.copy()
        src[man], src[dog] = (200, 60, 50), (120, 60, 30)
        with tempfile.TemporaryDirectory() as tmp:
            found, *_ = lfs._join_and_collect_candidates(
                src, man, "man", {"whole_1": (bg, None, "whole", 17)}, {"whole_1": "raw"}, style_info={"style_mode": "general"},
                neighbour_items=[("dog #3", dog)], goes_too_boxes=[{"name": "", "box": [100, 50, 200, 160]}],
                work_dir=Path(tmp), engines={"whole_1": "klein"}, draft_boxes={"whole_1": None})
        notes = found[0]["notes"]
        self.assertTrue(found[0]["neighbour_lost"])
        self.assertIn("dog #3 is gone as well", notes)
        self.assertFalse(any("kept from source" in note for note in notes))
