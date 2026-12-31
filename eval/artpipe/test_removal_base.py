"""Draft-base removal keeps the cleaned place and offers a source-base alternative."""
import json
from pathlib import Path
import sys
import tempfile
from unittest import TestCase, mock

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import layer_fill_shared as fill
import removal_base
import remove_shared


class TestRemovalBase(TestCase):
    def setUp(self):
        y, x = np.indices((240, 360))
        self.ground = np.stack((90 + x / 4, 75 + y / 3, 78 + (x + y) / 8), axis=2).astype(np.uint8)
        self.target = (x > 145) & (x < 215) & (y > 75) & (y < 170)
        self.source = self.ground.copy()
        self.source[self.target] = (180, 38, 80)
        self.neighbour = (x >= 215) & (x < 247) & (y > 100) & (y < 150)

    def test_order_measures_outline_or_shade(self):
        self.assertEqual(removal_base.contact(self.target, [("side", self.neighbour)]), [{"name": "side", "by": "outline"}])
        detached = np.roll(self.neighbour, 50, axis=1)
        self.assertEqual(removal_base.contact(self.target, [("far", detached)]), [])
        self.assertEqual(removal_base.contact(self.target, [("far", detached)], detached), [{"name": "far", "by": "shade"}])
        self.assertEqual(removal_base.contact(self.target, [("same", self.target.copy())]), [])

    def test_compose_keeps_the_empty_place_and_far_source(self):
        with tempfile.TemporaryDirectory() as temp:
            raw = Path(temp) / "draft.png"
            Image.fromarray(self.ground).save(raw)
            result, mask, _ = removal_base.compose(self.source, {"raw_path": raw}, self.target, self.target, [], [])
        np.testing.assert_array_equal(result[:, :24], self.source[:, :24])
        self.assertLess(np.abs(result[self.target].astype(float) - self.ground[self.target]).mean(), 2)
        self.assertEqual(int(mask[120, 180]), 255)
        self.assertEqual(int(mask[120, 0]), 0)

    def test_connected_plate_keeps_only_the_local_change(self):
        distant = np.roll(self.neighbour, 80, axis=1)
        cast = np.roll(self.target, 50, axis=0)
        source = self.source.copy()
        source[distant] = (44, 192, 59)
        source[cast & ~self.target] = (56, 48, 42)
        with tempfile.TemporaryDirectory() as temp, mock.patch.object(removal_base, "_body_boxes", return_value=[]):
            raw = Path(temp) / "draft.png"
            Image.fromarray(self.ground).save(raw)
            result, mask, _ = removal_base.compose(source, {"raw_path": raw}, self.target, self.target, [], [], connected=True)
        np.testing.assert_array_equal(result[distant], source[distant])
        self.assertLess(np.abs(result[cast].astype(float) - self.ground[cast]).mean(), 2)
        self.assertFalse(mask[distant].any())

    def test_named_partial_loss_stays_whole_even_at_contact(self):
        source = self.source.copy()
        source[self.neighbour] = (55, 91, 160)
        drawn = self.ground.copy()
        drawn[self.neighbour] = source[self.neighbour]
        drawn[100:150, 215:231] = self.ground[100:150, 215:231]
        neighbours = [("touching", self.neighbour)]
        kept, places, _ = removal_base._connected_losses(
            source, drawn, self.target, np.ones_like(self.target), neighbours, None, False)
        approved, _, _ = removal_base._connected_losses(
            source, drawn, self.target, np.ones_like(self.target), neighbours, None, False, goes=self.neighbour)
        np.testing.assert_array_equal(kept, self.neighbour)
        self.assertEqual([(p["number"], p["kept"]) for p in places], [(1, True)])
        self.assertFalse(approved.any())

    def test_a_new_light_does_not_count_as_a_lost_named_thing(self):
        source = self.source.copy()
        source[self.neighbour] = (55, 91, 160)
        drafted = self.ground.copy()
        drafted[self.neighbour] = (75, 111, 180)
        kept, places, _ = removal_base._connected_losses(
            source, drafted, self.target, np.ones_like(self.target),
            [("touching", self.neighbour)], None, False)
        self.assertFalse(kept.any())
        self.assertFalse(places)

    def test_a_named_gap_has_no_outline_against_the_dark_opening(self):
        source = self.source.copy()
        target = self.target.copy()
        target[170:220, 146:158] = True
        target[170:220, 204:215] = True
        gap = np.zeros_like(target)
        gap[180:210, 158:204] = True
        source[gap] = (8, 7, 6)
        self.assertFalse(removal_base._unoutlined_gap(source, gap, target))
        source[173:216, 156:205] = (8, 7, 6)
        self.assertTrue(removal_base._unoutlined_gap(source, gap, target))

    def test_a_rim_keeps_the_soft_edge_and_leaves_the_old_background_grit(self):
        import layer_paint

        mark = np.zeros_like(self.target)
        mark[100:112, 60:301] = True
        ground = np.full_like(self.ground, (65, 83, 96))
        source = ground.copy()
        source[mark] = (232, 228, 216)
        source[99, 70:200] = (162, 166, 166)
        source[99, 220:248] = (151, 157, 27)
        with tempfile.TemporaryDirectory() as temp:
            raw = Path(temp) / "raw.png"
            Image.fromarray(ground).save(raw)
            rim, _, _ = layer_paint._draft_rim(source, {"raw_path": raw}, mark, None, None)
        self.assertTrue(rim[99, 74:195].all())
        self.assertFalse(rim[99, 220:248].any())

    def test_a_receiver_is_cut_again_in_the_reveal_without_taking_a_neighbour(self):
        from layer_receiver import reoutline

        y, x = np.indices((64, 76))
        hole = (x >= 35) & (x < 64)
        receiver = (x >= 5) & (x < 49) & (y >= 14) & (y < 41)
        seen = receiver & ~hole
        neighbour = (x >= 44) & (x < 54) & (y >= 31) & (y < 36)
        guess = seen | ((x >= 35) & (x < 55) & (y >= 36) & (y < 42))
        picture = np.full((*hole.shape, 3), 12, np.uint8)
        picture[receiver] = (220, 80, 60)
        picture[neighbour] = (60, 180, 220)
        before = [{"name": "housing", "mask": seen}]
        row = {"name": "housing", "role": "object", "mask": guess, "made": guess & hole}
        wall = {"name": "wall", "role": "scene", "mask": ~(guess | neighbour)}
        other = {"name": "other", "role": "object", "mask": neighbour.copy()}
        cut = lambda crops: [np.float32(crop[..., 0] == 220) for crop in crops]

        reoutline(picture, before, [row, other, wall], {0: receiver}, hole, cut)

        np.testing.assert_array_equal(row["mask"], receiver & ~neighbour)
        np.testing.assert_array_equal(row["made"], receiver & ~neighbour & hole)
        np.testing.assert_array_equal(other["mask"], neighbour)
        np.testing.assert_array_equal(wall["mask"], ~receiver & ~neighbour)

    def test_receiver_does_not_take_ground_outside_the_fresh_outline(self):
        from layer_receiver import reoutline

        y, x = np.indices((52, 68))
        receiver = (x >= 6) & (x < 41) & (y >= 11) & (y < 36)
        hole = (x >= 29) & (x < 57) & (y >= 13) & (y < 34)
        old_tip = (x == 5) & (y >= 20) & (y < 23)
        track = (x >= 41) & (x < 48) & (y >= 15) & (y < 25)
        stones = (x >= 34) & (x < 42) & (y >= 36) & (y < 40)
        seen = (receiver & ~hole) | old_tip
        guess = seen | (receiver & hole) | track | stones
        picture = np.zeros((*hole.shape, 3), np.uint8)
        picture[receiver | track | stones] = (220, 80, 60)
        previous = [{"name": "housing", "mask": seen}]
        housing = {"name": "housing", "role": "object", "mask": guess, "made": guess & hole}
        ground = {"name": "ground", "role": "scene", "mask": ~guess}

        def cut(crops):
            return [np.float32(crop[..., 0] == 220) for crop in crops]

        reoutline(picture, previous, [housing, ground], {0: receiver}, hole, cut)

        np.testing.assert_array_equal(housing["mask"], receiver | old_tip)
        np.testing.assert_array_equal(housing["made"], receiver & hole)
        np.testing.assert_array_equal(ground["mask"], ~(receiver | old_tip))

    def test_a_caller_named_black_cat_stays_and_the_opening_is_numbered(self):
        source = self.source.copy()
        target = self.target.copy()
        target[170:220, 146:158] = True
        target[170:220, 204:215] = True
        source[173:216, 156:205] = (8, 7, 6)
        cat = np.zeros_like(target)
        cat[180:210, 158:204] = True
        revealed = np.zeros_like(target)
        with mock.patch.object(removal_base, "_lost_outline", return_value=True):
            kept, questions, _ = removal_base._connected_losses(
                source, self.ground, target, np.ones_like(target), [("cat", cat)], None, False,
                revealed=revealed, keep_names={"cat"})
            _, finder_questions, _ = removal_base._connected_losses(
                source, self.ground, target, np.ones_like(target), [("dark opening", cat)], None, False,
                revealed=revealed)
        np.testing.assert_array_equal(kept, cat)
        np.testing.assert_array_equal(revealed, cat)
        self.assertEqual([(q["number"], q["kept"]) for q in questions], [(1, True)])
        self.assertEqual([(q["number"], q["kept"]) for q in finder_questions], [(1, False)])
        self.assertIn("only dark paint", questions[0]["reason"])

    def test_a_lost_stand_without_its_support_is_offered_with_its_source_outline(self):
        target = self.target
        stand = np.zeros_like(target)
        stand[40:76, 172:188] = True
        source = self.source.copy()
        source[stand] = (218, 179, 36)
        revealed = np.zeros_like(target)
        kept, places, outlines = removal_base._connected_losses(
            source, self.ground, target, np.ones_like(target), [("stand", stand)], None, False, revealed=revealed)
        self.assertFalse(kept.any())
        np.testing.assert_array_equal(revealed, stand)
        np.testing.assert_array_equal(outlines[0][1], stand)
        self.assertEqual(places[0]["number"], 1)
        self.assertIn("support", places[0]["reason"])

    def test_partly_lost_accessory_keeps_entire_outline(self):
        from unittest.mock import patch

        accessory = np.roll(self.neighbour, -48, axis=1)
        source = self.source.copy()
        source[accessory] = (55, 91, 160)
        drawn = self.ground.copy()
        half = accessory & (np.indices(accessory.shape)[0] < 125)
        drawn[half] = source[half]
        removed = accessory & ~half
        ys, xs = np.nonzero(removed)
        x, y, u, v = xs.min(), ys.min(), xs.max()+1, ys.max()+1
        with (patch.object(fill, "also_gone", return_value=[{"box": [x, y, u, v], "mask": removed[y:v, x:u]}]),
              patch("layer_leftovers.cut_losses", return_value=[accessory])):
            kept, places, _ = removal_base._connected_losses(
                source, drawn, self.target, np.ones_like(self.target), (), lambda crops: crops, False)
        np.testing.assert_array_equal(kept, accessory)
        self.assertTrue(places[0]["kept"])

    def test_a_later_drawing_cannot_repaint_a_neighbour_kept_in_the_same_round(self):
        import layer_paint
        import layer_rounds
        from layer_saves import Saves
        from test_layer_rounds import Model, coloured, scene

        source, draft, empty, rows, tree, ball, box = scene(.7)
        draft[box] = empty[box]
        visible = box & ~ball
        hidden = layer_paint.hidden

        def another_drawing(*args, **kwargs):
            joined, record = hidden(*args, **kwargs)
            if [t["id"] for t in args[1]] != ["ball"]:  # the drawings of the next round, which wait for a choice
                return joined, record
            self.assertTrue(any(name == "box" and not leaves for name, _, leaves in record["whole_losses"]))
            joined[visible] = empty[visible]
            return joined, record

        with tempfile.TemporaryDirectory() as folder, mock.patch.object(layer_paint, "hidden", side_effect=another_drawing):
            path = Path(folder)
            cache = path / "rounds"
            layer_rounds.run(source, rows, tree, runner=Model(path, [draft]), cut=coloured,
                             saves=Saves(cache), review_rounds=True, picks={1: {"ball": "whole_1_draft_base"}})
            round_end = Saves(cache, cache / "01.json").state()["now"]
        np.testing.assert_array_equal(round_end[visible], source[visible])
        self.assertTrue(np.any(round_end[ball] != source[ball]))

    def test_tiny_showing_area_can_keep_unfitted_draft(self):
        source = self.source[:18, :20].copy()
        raw = self.ground[:18, :20].copy()
        marked = np.ones(source.shape[:2], bool)
        with tempfile.TemporaryDirectory() as temp, mock.patch.object(removal_base, "_body_boxes", return_value=[]):
            path = Path(temp) / "raw.png"
            Image.fromarray(raw).save(path)
            output, _, details = removal_base.compose(source, {"raw_path": path}, marked, marked, [], [])
        np.testing.assert_array_equal(output, raw)
        self.assertEqual(details["tone"]["anchors"], 0)

    def test_moved_face_stays_draft_and_is_numbered(self):
        part = ("face", (246, 70, 298, 129))
        shifted = ("face", (256, 70, 308, 129))
        keep = np.ones(self.target.shape, bool)
        with mock.patch.object(removal_base, "_body_boxes", return_value=[shifted]):
            result, places, restored = removal_base._keep_parts(
                self.source, self.ground, self.target, self.target, keep, [part],
            )
        np.testing.assert_array_equal(result, self.ground)
        self.assertEqual([(p["kind"], p["reason"]) for p in places], [("face", "moved or could not be matched")])
        self.assertEqual(restored, [])

    def test_no_wide_stretch_uses_the_local_draft_base(self):
        seen = np.ones(self.target.shape, bool)
        zone = np.ones(self.target.shape, bool)
        zone[:, :3] = False
        blended, fade = removal_base._far_fade(
            self.source, self.ground, zone, self.target, seen, np.zeros_like(zone),
        )
        np.testing.assert_array_equal(blended, self.ground)
        self.assertFalse(fade.any())

    def test_wrong_subject_retry_changes_the_failed_words_call(self):
        def row(engine):
            return {
                "engine": engine, "way": "words", "notes": ["leftover_piece"],
                "findings": {"thing_gone": {"remaining_share": .92, "largest_blob_share": .83, "draft_changed_share": .10}},
                "composite": {"neighbour_checks": [{"name": "the visitor #2", "changed_share": .89,
                                                     "median_diff": 65, "kept": .02}]}}
        flux = row("flux3-klein")
        klein = row("klein")
        retry = remove_shared._retry_removal([flux])
        self.assertIn("wrong one (the visitor)", retry["message"])
        self.assertEqual(retry["fields"]["edit_model"], "klein-4b")
        self.assertEqual(retry["licence"], "Apache-2.0")
        retry = remove_shared._retry_removal([flux, klein])
        self.assertTrue(retry["different_words"])
        self.assertEqual(retry["fields"]["edit_model"], "flux3-klein")
        self.assertIn("conditional", retry["licence"])

    def test_draft_base_honours_numbered_source_and_draft_answers(self):
        source = Image.fromarray(self.source).convert("RGBA")
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            raw_path = folder / "raw.png"
            raw = self.ground.copy()
            raw[130:153, 295:324] = (23, 32, 39)
            Image.fromarray(raw).save(raw_path)
            boxes = {"P1": [165, 90, 185, 108], "S4": [170, 135, 190, 153], "S5": [301, 135, 319, 146]}
            places = []
            masks = {}
            for mark, box in boxes.items():
                x0, y0, x1, y1 = box
                mask = np.zeros(self.target.shape, bool)
                mask[y0:y1, x0:x1] = True
                masks[mark] = mask
                Image.fromarray(mask.astype(np.uint8)*255).save(folder / f"place_{mark}.png")
                places.append({"mark": mark, "number": int(mark[1:]), "box": box,
                               "answer": "goes" if mark == "S5" else "stays"})
            result = {"_stage_dir": str(folder),
                      "candidates": [{"id": "whole_1", "raw_path": str(raw_path)}]}
            with mock.patch.object(removal_base, "_body_boxes", return_value=[]):
                first, *_ = remove_shared._draft_base_answers(
                    source, self.target, result, [], folder, pixel_art=False,
                )
                answered, *_ = remove_shared._draft_base_answers(
                    source, self.target, {**result, "places": places}, [], folder, pixel_art=False,
                )
            before, after = first[1]["image"], answered[1]["image"]
            for mark in ("P1", "S4"):
                self.assertFalse(np.array_equal(before[masks[mark]], self.source[masks[mark]]))
                np.testing.assert_array_equal(after[masks[mark]], self.source[masks[mark]])
            self.assertTrue((answered[1]["mask"][masks["S5"]] == 255).all())

    def test_one_raw_drawing_pairs_and_picks_without_a_model(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            src = Image.fromarray(self.source).convert("RGBA")
            raw = folder / "raw.png"
            Image.fromarray(self.ground).save(raw)
            result = {"candidates": [
                {"id": "whole_1_tight_join", "raw_path": str(raw), "join_variant": "tight"},
                {"id": "whole_1", "raw_path": str(raw), "image": self.source, "mask": self.target.astype(np.uint8)*255}]}
            with mock.patch.object(removal_base, "_body_boxes", return_value=[]):
                paired, order, _, _ = remove_shared._draft_base_answers(src, self.target, result, [self.neighbour], folder, pixel_art=False)
            self.assertEqual([r["id"] for r in paired], ["whole_1_draft_base", "whole_1", "whole_1_tight_join"])
            self.assertEqual(order, {"whole_1": "whole_1_draft_base"})
            self.assertEqual(paired[0]["raw_path"], paired[1]["raw_path"])
            candidate = fill.pick_candidate({"candidates": paired}, "whole_1_draft_base")
            np.testing.assert_array_equal(candidate["image"], paired[0]["image"])
            (folder / "candidates").mkdir()
            for row in paired[:2]:
                Image.fromarray(row["image"]).save(folder / "candidates" / f'{row["id"]}.png')
            (folder / "removal.json").write_text(json.dumps({"candidates": [{"id": row["id"]} for row in paired]}))
            remove_shared.pick_removal_candidate(folder, "whole_1_draft_base")
            self.assertEqual((folder / "pass-01.png").read_bytes(),
                             (folder / "candidates/whole_1_draft_base.png").read_bytes())

    def test_draft_base_cleans_all_four_picture_borders(self):
        h, w = 140, 160
        ground = np.full((h, w, 3), (225, 220, 210), np.uint8)
        for side, box_t, box_sh, edge_slice in (
            ("top",    (slice(0, 40), slice(50, 110)),   (slice(0, 44), slice(42, 118)),   (slice(0, 2), slice(42, 118))),
            ("bottom", (slice(100, h), slice(50, 110)),  (slice(96, h), slice(42, 118)),   (slice(h - 2, h), slice(42, 118))),
            ("left",   (slice(40, 100), slice(0, 40)),   (slice(32, 108), slice(0, 44)),   (slice(32, 108), slice(0, 2))),
            ("right",  (slice(40, 100), slice(120, w)),  (slice(32, 108), slice(116, w)),  (slice(32, 108), slice(w - 2, w))),
        ):
            source = ground.copy()
            target = np.zeros((h, w), bool)
            target[box_t] = True
            shadow = np.zeros((h, w), bool)
            shadow[box_sh] = True
            source[shadow] = (120, 116, 110)
            source[target] = (195, 55, 50)
            linked, changes = removal_base._envelope(source, ground, target, np.ones((h, w), bool))
            self.assertTrue((linked[edge_slice] | ~changes[edge_slice]).all(), f"{side} border eroded in _envelope")
            with tempfile.TemporaryDirectory() as temp:
                raw = Path(temp) / f"{side}.png"
                Image.fromarray(ground).save(raw)
                with mock.patch.object(removal_base, "_body_boxes", return_value=[]):
                    out, alpha, _ = removal_base.compose(
                        source, {"raw_path": str(raw)}, target, target, [], [], pixel_art=False, connected=True,
                    )
                err = np.abs(out[edge_slice].astype(np.int16) - ground[edge_slice]).max()
                self.assertLessEqual(int(err), 2, f"{side} border kept lifted paint (max err={err})")

    def test_seam_tone_removes_lattice_ghost_on_even_ground(self):
        # Softly graded sky in the upper two-thirds + dark warm lower region so a global
        # Lab tone fit leaves a ~8-level residual on the sky behind thin lattice bars.
        h, w = 240, 280
        yy, xx = np.mgrid[:h, :w].astype(np.float32)
        sky = np.stack([
            232 + 8 * (yy / h),
            245 + 5 * (yy / h),
            249 + 2 * (xx / w),
        ], axis=2)
        ground = np.clip(np.rint(sky), 0, 255).astype(np.uint8)
        ground[175:, :] = (70, 58, 48)

        # Lattice of thin bars enclosing small sky islands (like windmill sails / railings)
        lattice = np.zeros((h, w), bool)
        for y0 in (40, 72, 104, 136):
            lattice[y0:y0 + 7, 50:220] = True
        for x0 in (50, 92, 134, 176, 213):
            lattice[40:143, x0:x0 + 7] = True

        source = ground.copy()
        source[lattice] = (214, 168, 94)

        # Draft removes the lattice cleanly, with a subtle sky tone shift (-9, -5, -3)
        # while the lower dark region shifts slightly the opposite way so _tone leaves a sky residual.
        draft = ground.copy().astype(np.int16)
        draft[:175, :, 0] -= 9
        draft[:175, :, 1] -= 5
        draft[:175, :, 2] -= 3
        draft[175:, :, 0] += 8
        draft = np.clip(draft, 0, 255).astype(np.uint8)

        with tempfile.TemporaryDirectory() as temp:
            raw = Path(temp) / "raw.png"
            Image.fromarray(draft).save(raw)
            with mock.patch.object(removal_base, "_body_boxes", return_value=[]):
                out, mask, _ = removal_base.compose(
                    source, {"raw_path": str(raw)}, lattice, lattice, [], [], pixel_art=False, connected=True,
                )
        # Verify the old lattice is completely invisible against the kept sky islands and outer sky
        sky_box = np.s_[30:155, 40:230]
        err = np.abs(out[sky_box].astype(np.int16) - ground[sky_box]).max(axis=2)
        self.assertLessEqual(float(np.median(err[lattice[sky_box]])), 1.0)
        self.assertLessEqual(int(np.quantile(err[lattice[sky_box]], 0.98)), 2,
                             f"lattice ghost still visible (p98={np.quantile(err[lattice[sky_box]], 0.98)})")
        # Direct seam step across the boundary of the joined bars must stay <= 2 levels
        from scipy import ndimage as ndi
        z = mask[sky_box] >= 128
        s_out = (~z) & ndi.binary_dilation(z)
        s_in = z & ndi.binary_dilation(s_out)
        near = ndi.distance_transform_edt(~s_out, return_distances=False, return_indices=True)
        step = np.abs(out[sky_box][s_in].astype(np.int16) - out[sky_box][tuple(near[:, s_in])]).max(axis=1)
        self.assertLessEqual(int(np.quantile(step, 0.95)), 2)

    def test_seam_tone_preserves_shadow_edge_texture_unchanged_and_pixel_art(self):
        h, w = 180, 220
        rng = np.random.default_rng(7)
        grain = rng.integers(-6, 7, size=(h, w, 3), dtype=np.int16)
        # Left half sunlit wall, right half shaded wall with a sharp vertical shadow edge at x=110
        base = np.empty((h, w, 3), np.int16)
        base[:, :110] = (210, 200, 188)
        base[:, 110:] = (115, 108, 102)
        base = np.clip(base + grain, 0, 255).astype(np.uint8)

        target = np.zeros((h, w), bool)
        target[50:130, 80:140] = True
        source = base.copy()
        source[target] = (195, 52, 48)

        # 1. Shadow edge + grain preservation under a smooth 8-level draft tone drift
        draft = np.clip(base.astype(np.int16) - np.array([8, 6, 4]), 0, 255).astype(np.uint8)
        with tempfile.TemporaryDirectory() as temp:
            raw = Path(temp) / "raw.png"
            Image.fromarray(draft).save(raw)
            with mock.patch.object(removal_base, "_body_boxes", return_value=[]):
                out, _, _ = removal_base.compose(
                    source, {"raw_path": str(raw)}, target, target, [], [], pixel_art=False, connected=True,
                )
        # Sharp shadow edge across x=110 inside the removed region stays crisp (~90+ levels)
        lit_side = out[60:120, 95:107].astype(np.float32).mean(axis=(0, 1))
        shd_side = out[60:120, 113:125].astype(np.float32).mean(axis=(0, 1))
        self.assertGreater(float((lit_side - shd_side).min()), 80.0, "shadow edge lost or smeared")
        # Both sides agree closely with the kept wall on their own side
        self.assertLessEqual(float(np.abs(lit_side - base[60:120, 50:70].mean(axis=(0, 1))).max()), 2.5)
        self.assertLessEqual(float(np.abs(shd_side - base[60:120, 150:170].mean(axis=(0, 1))).max()), 2.5)
        # High-frequency grain inside the removed region is preserved
        in_std = float(out[60:120, 85:105, 0].astype(np.float32).std())
        ref_std = float(base[60:120, 85:105, 0].astype(np.float32).std())
        self.assertGreater(in_std, 0.85 * ref_std, "texture/grain flattened by seam tone")

        # 2. Unchanged draft stays exact to the pixel
        with tempfile.TemporaryDirectory() as temp:
            raw_same = Path(temp) / "same.png"
            Image.fromarray(source).save(raw_same)
            with mock.patch.object(removal_base, "_body_boxes", return_value=[]):
                out_same, _, _ = removal_base.compose(
                    source, {"raw_path": str(raw_same)}, target, target, [], [], pixel_art=False, connected=True,
                )
        np.testing.assert_array_equal(out_same, source)

        # 3. Pixel art never calls _seam_tone
        with tempfile.TemporaryDirectory() as temp:
            raw_px = Path(temp) / "px.png"
            Image.fromarray(draft).save(raw_px)
            with mock.patch.object(removal_base, "_body_boxes", return_value=[]), \
                    mock.patch.object(removal_base, "_seam_tone", side_effect=AssertionError("pixel art must skip _seam_tone")):
                removal_base.compose(
                    source, {"raw_path": str(raw_px)}, target, target, [], [], pixel_art=True, connected=True,
                )

        # 4. feather=0 hard-paste mode (used for layer_paint exact backing) agrees at the boundary
        patched = removal_base._seam_tone(base, draft, target, np.ones((h, w), bool), target, feather=0)
        self.assertLessEqual(float(np.abs(patched[60:120, 85:105].astype(np.float32) - base[60:120, 85:105]).mean()), 2.0)

    def test_seam_tone_keeps_exact_source_pixels_outside_target_unchanged(self):
        # Black ink lines inside the dilated zone and light edge pixels in the feather that
        # already matched source byte-for-byte before _seam_tone must stay byte-for-byte exact.
        h, w = 220, 260
        ground = np.full((h, w, 3), (234, 228, 212), np.uint8)
        ground[160:, :] = (40, 35, 32)
        target = np.zeros((h, w), bool)
        target[50:120, 90:160] = True
        ink = np.zeros((h, w), bool)
        ink[60:110, 161:163] = True
        source = ground.copy()
        source[target] = (180, 70, 60)
        source[ink] = (0, 0, 0)

        draft = ground.copy().astype(np.int16)
        draft[:160, :] -= 8
        draft[160:, :] += 8
        draft = np.clip(draft, 0, 255).astype(np.uint8)
        draft[ink] = (0, 0, 0)
        feather_edge = np.zeros((h, w), bool)
        feather_edge[50:120, 88:90] = True
        draft[feather_edge] = source[feather_edge]

        with tempfile.TemporaryDirectory() as temp:
            raw = Path(temp) / "raw.png"
            Image.fromarray(draft).save(raw)
            with mock.patch.object(removal_base, "_body_boxes", return_value=[]):
                with mock.patch.object(removal_base, "_seam_tone", side_effect=lambda s, p, *a, **k: p):
                    untoned, _, _ = removal_base.compose(
                        source, {"raw_path": str(raw)}, target, target, [], [], pixel_art=False, connected=True,
                    )
                toned, mask, _ = removal_base.compose(
                    source, {"raw_path": str(raw)}, target, target, [], [], pixel_art=False, connected=True,
                )
        exact_before = ~target & (untoned == source).all(axis=2)
        self.assertTrue((exact_before & ink).any())
        np.testing.assert_array_equal(toned[exact_before], source[exact_before])
        self.assertTrue((mask[exact_before] == 0).all())
        self.assertLessEqual(float(np.median(np.abs(toned[target].astype(np.int16) - ground[target]).max(axis=1))), 2.0)

    def test_connected_compose_removes_thin_opposite_sign_rim_halo(self):
        h, w = 220, 260
        ground = np.full((h, w, 3), (200, 186, 170), np.uint8)
        target = np.zeros((h, w), bool)
        target[60:150, 90:170] = True
        source = ground.copy()
        source[target] = (58, 44, 34)
        # Opposite-sign 2-px bright/dark halo right outside `target` that cancels Gaussian blur
        halo_dark = np.zeros((h, w), bool)
        halo_bright = np.zeros((h, w), bool)
        halo_dark[66:144, 89] = True
        halo_bright[66:144, 88] = True
        source[halo_dark] = (182, 162, 144)
        source[halo_bright] = (214, 195, 176)

        with tempfile.TemporaryDirectory() as temp:
            raw = Path(temp) / "raw.png"
            Image.fromarray(ground).save(raw)
            with mock.patch.object(removal_base, "_body_boxes", return_value=[]):
                out, _, _ = removal_base.compose(
                    source, {"raw_path": str(raw)}, target, target, [], [], pixel_art=False, connected=True,
                )
        self.assertLessEqual(float(np.abs(out[halo_dark].astype(np.float32) - ground[halo_dark]).max()), 2.0)
        self.assertLessEqual(float(np.abs(out[halo_bright].astype(np.float32) - ground[halo_bright]).max()), 2.0)

