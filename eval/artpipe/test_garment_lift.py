"""Tests for lifting removed garments via layerise(input, behind, mask), removed.png, and honest layeredge auto."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "artpipe"))


class TestRemovedMaskAndContract(unittest.TestCase):
    def test_write_removed_mask_unions_target_and_goes_too(self):
        import remove_shared

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            t = np.zeros((32, 32), dtype=np.uint8)
            g = np.zeros((32, 32), dtype=np.uint8)
            t[4:12, 4:12] = 255
            g[16:24, 16:24] = 255
            Image.fromarray(t, "L").save(d / "target.png")
            Image.fromarray(g, "L").save(d / "goes_too_mask.png")
            out_name = remove_shared._write_removed_mask(d)
            self.assertEqual(out_name, "removed.png")
            arr = np.asarray(Image.open(d / "removed.png").convert("L")) >= 128
            expected = (t >= 128) | (g >= 128)
            np.testing.assert_array_equal(arr, expected)

    def test_write_removed_mask_without_goes_too_matches_target(self):
        import remove_shared

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            t = np.zeros((24, 24), dtype=np.uint8)
            t[6:18, 6:18] = 255
            Image.fromarray(t, "L").save(d / "target.png")
            out_name = remove_shared._write_removed_mask(d)
            self.assertEqual(out_name, "removed.png")
            arr = np.asarray(Image.open(d / "removed.png").convert("L")) >= 128
            np.testing.assert_array_equal(arr, t >= 128)

    def test_write_removed_mask_includes_goes_too_box_items(self):
        import remove_shared

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            t = np.zeros((32, 32), dtype=np.uint8)
            t[2:10, 2:10] = 255
            Image.fromarray(t, "L").save(d / "target.png")
            (d / "goes_too_items.json").write_text(json.dumps([{"name": "go 1", "kind": "box", "box": [16, 18, 26, 28]}]))
            out_name = remove_shared._write_removed_mask(d)
            self.assertEqual(out_name, "removed.png")
            arr = np.asarray(Image.open(d / "removed.png").convert("L")) >= 128
            expected = (t >= 128)
            expected[18:28, 16:26] = True
            np.testing.assert_array_equal(arr, expected)

    def test_contract_declares_removed_png_on_edit_remove(self):
        import contract

        step = {
            "id": "rem",
            "kind": "edit",
            "engine": "klein",
            "input": "a.png",
            "keep_unchanged": True,
            "operation": "remove",
            "element": "scarf",
            "behind": "plain sweater",
        }
        files = contract.outputs(step, {"edit"})
        self.assertEqual(files.get("removed.png"), "image")
        self.assertEqual(files.get("target.png"), "image")
        self.assertEqual(files.get("candidates/whole_1-removed.png"), "image")
        self.assertEqual(files.get("candidates/whole_1_tight_join-removed.png"), "image")
        for cid in ("hole_whole_1", "hole_tight_2", "hole_colour_tight_2", "hole_colour_tight_2_tight_join"):
            self.assertEqual(files.get(f"candidates/{cid}.png"), "image")
            self.assertEqual(files.get(f"candidates/{cid}-removed.png"), "image")
        # Same-job reference resolution accepts hole_colour_tight_2 and its -removed.png mask cleanly
        used = {"rem": {"kind": "edit", "outputs": files, "count": 1}}
        self.assertEqual(contract.reference("@rem/candidates/hole_colour_tight_2.png", used)[1], "image")
        self.assertEqual(contract.reference("@rem/candidates/hole_colour_tight_2-removed.png", used)[1], "image")

    def test_join_removed_mask_written_per_candidate_and_tracks_pick(self):
        import draft_join
        import remove_shared

        # Build a clean synthetic removal pair where draft_join.join returns _removed_mask (core without seam paint).
        h, w = 80, 80
        src = np.full((h, w, 3), (200, 200, 200), dtype=np.uint8)
        src[20:40, 20:40] = (180, 30, 30)  # target thing
        src[44:56, 44:56] = (40, 40, 170)  # extra thing in goes_too box
        draft = np.full((h, w, 3), (200, 200, 200), dtype=np.uint8)
        # Seam paint region slightly altered outside the core, should NOT bleed into _removed_mask.
        draft[10:14, 10:14] = (202, 200, 200)

        target = np.zeros((h, w), dtype=bool)
        target[20:40, 20:40] = True
        goes_box = np.zeros((h, w), dtype=bool)
        goes_box[44:56, 44:56] = True

        _, _, _, facts_plain = draft_join.join(Image.fromarray(src), Image.fromarray(draft), exclude=target, seam="off")
        self.assertNotIn("_removed_mask", facts_plain)
        json.dumps(facts_plain)

        _, _, _, facts1 = draft_join.join(
            Image.fromarray(src), Image.fromarray(draft), exclude=target, seam="off", return_removed_mask=True,
        )
        rm1 = facts1.get("_removed_mask")
        self.assertIsNotNone(rm1)
        self.assertEqual(rm1.shape, (h, w))
        self.assertTrue((rm1[22:38, 22:38] >= 128).all())
        self.assertFalse((rm1[46:54, 46:54] >= 128).any())

        _, _, _, facts2 = draft_join.join(
            Image.fromarray(src), Image.fromarray(draft), exclude=target, goes_too_boxes=[[44, 44, 56, 56]],
            seam="off", return_removed_mask=True,
        )
        rm2 = facts2.get("_removed_mask")
        self.assertIsNotNone(rm2)
        self.assertTrue((rm2[46:54, 46:54] >= 128).all())

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            cdir = d / "candidates"
            cdir.mkdir()
            Image.fromarray(draft).save(cdir / "whole_1.png")
            Image.fromarray(draft).save(cdir / "whole_2.png")
            Image.fromarray(rm1, "L").save(cdir / "whole_1-removed.png")
            Image.fromarray(rm2, "L").save(cdir / "whole_2-removed.png")
            Image.fromarray(draft).save(d / "image.png")
            Image.fromarray(rm1, "L").save(d / "removed.png")
            (d / "removal.json").write_text(json.dumps({
                "status": "ok",
                "output": "pass-01.png",
                "removed_mask": "removed.png",
                "candidates": [
                    {"id": "whole_1", "image": "candidates/whole_1.png", "removed_mask": "candidates/whole_1-removed.png"},
                    {"id": "whole_2", "image": "candidates/whole_2.png", "removed_mask": "candidates/whole_2-removed.png"},
                ],
                "proposal": "whole_1",
            }))

            # Picking whole_2 updates removed.png to match candidates/whole_2-removed.png.
            picked_rec = remove_shared.pick_removal_candidate(d, "whole_2")
            self.assertEqual(picked_rec["proposal"], "whole_2")
            cur_rm = np.asarray(Image.open(d / "removed.png").convert("L"))
            np.testing.assert_array_equal(cur_rm, rm2)

            # Switching back to whole_1 restores whole_1-removed.png.
            picked_rec2 = remove_shared.pick_removal_candidate(d, "whole_1")
            self.assertEqual(picked_rec2["proposal"], "whole_1")
            cur_rm2 = np.asarray(Image.open(d / "removed.png").convert("L"))
            np.testing.assert_array_equal(cur_rm2, rm1)

    def test_joined_shadow_and_gaps_join_serialize_facts_without_ndarray(self):
        import layer_gaps
        from capabilities.layershadow.run import run as run_shadow
        from layer_discover import save_elements

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            y, x = np.indices((128, 160))
            base = np.full((128, 160, 4), 255, np.uint8)
            base[..., :3] = [190, 172, 154]
            base[93:, :, :3] = [225, 215, 205]
            base[92:94, :, :3] = [90, 85, 80]
            actor = (x >= 30) & (x < 57) & (y >= 27) & (y < 70)
            shadow = (x >= 48) & (x < 131) & (y >= 58) & (y < 90)
            source = base.copy()
            source[shadow, :3] = np.rint(base[shadow, :3] * [0.48, 0.54, 0.62])
            source[actor, :3] = [80, 120, 60]
            plain = np.full_like(base, 255)
            plain[shadow, :3] = [120, 122, 126]
            plain[actor, :3] = source[actor, :3]
            for k, arr in [("source", source), ("empty", base), ("plain", plain), ("matte", actor.astype("u1") * 255)]:
                Image.fromarray(arr).save(d / f"{k}.png")
            els = save_elements([{"name": "pot", "role": "object", "mask": actor}], d, size=source.shape[1::-1])
            step = {
                "engine": "joined_edit",
                "input": str(d / "source.png"),
                "clean_plate": str(d / "empty.png"),
                "plain_plate": str(d / "plain.png"),
                "plain_matte": str(d / "matte.png"),
                "caster_matte": str(d / "matte.png"),
                "elements": str(els),
                "removed_caster": "pot",
            }
            out_dir = d / "out"
            out_dir.mkdir()
            out_ls = run_shadow(step, out_dir, Path, None)
            self.assertTrue(Path(out_ls).is_file())
            self.assertTrue((d / "out" / "shadows.json").is_file())
            # Also verify layer_gaps.join_behind_picture returns JSON-serializable facts
            ans = layer_gaps.join_behind_picture(source[..., :3], base[..., :3], actor, np.roll(actor, 25, axis=1))
            self.assertIsInstance(json.dumps(ans[-1]), str)


class TestPairChecksAndChainedSet(unittest.TestCase):
    def _make_pair(self, d: Path, w: int = 96, h: int = 96):
        bg = np.full((h, w, 3), (170, 175, 180), dtype=np.uint8)
        src = bg.copy()
        src[20:50, 20:50] = (190, 45, 45)
        mask = np.zeros((h, w), dtype=np.uint8)
        mask[20:50, 20:50] = 255
        Image.fromarray(src).save(d / "src.png")
        Image.fromarray(bg).save(d / "behind.png")
        Image.fromarray(mask, "L").save(d / "mask.png")
        return src, bg, mask

    def test_prequeue_refusals_and_nonfatal_notes(self):
        import layer_steps
        from capabilities.layerise import plan as lp

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            src, bg, mask = self._make_pair(d)
            resolve = lambda p: d / p

            # 1. Wrong size (behind)
            Image.fromarray(bg[:64, :64]).save(d / "small_behind.png")
            with self.assertRaisesRegex(ValueError, "must match input size"):
                lp.validate_tree_changes({"kind": "layerise", "input": "src.png", "behind": "small_behind.png", "mask": "mask.png", "layer": "a"}, resolve)

            # 2. Wrong size (mask)
            Image.fromarray(mask[:64, :64], "L").save(d / "small_mask.png")
            with self.assertRaisesRegex(ValueError, "must match input size"):
                lp.validate_tree_changes({"kind": "layerise", "input": "src.png", "behind": "behind.png", "mask": "small_mask.png", "layer": "a"}, resolve)

            # 3. Empty mask
            Image.fromarray(np.zeros_like(mask), "L").save(d / "empty_mask.png")
            with self.assertRaisesRegex(ValueError, "empty"):
                lp.validate_tree_changes({"kind": "layerise", "input": "src.png", "behind": "behind.png", "mask": "empty_mask.png", "layer": "a"}, resolve)

            # 4. Mask over whole picture
            Image.fromarray(np.full_like(mask, 255), "L").save(d / "full_mask.png")
            with self.assertRaisesRegex(ValueError, "whole picture"):
                lp.validate_tree_changes({"kind": "layerise", "input": "src.png", "behind": "behind.png", "mask": "full_mask.png", "layer": "a"}, resolve)

            # 5. Behind equal to input inside mask
            with self.assertRaisesRegex(ValueError, "equals input"):
                lp.validate_tree_changes({"kind": "layerise", "input": "src.png", "behind": "src.png", "mask": "mask.png", "layer": "a"}, resolve)

            # 6. Non-fatal notes: large change far from mask + mask covers little + transparent behind inside mask
            far_bg = np.dstack([bg.copy(), np.full(bg.shape[:2], 255, dtype=np.uint8)])
            far_bg[60:92, 60:92, :3] = (30, 140, 220)  # big far change outside mask
            far_bg[25:35, 25:35, 3] = 0                # transparent inside mask
            Image.fromarray(far_bg, "RGBA").save(d / "far_trans_behind.png")
            small_mask = np.zeros_like(mask)
            small_mask[24:36, 24:36] = 255
            Image.fromarray(small_mask, "L").save(d / "tiny_mask.png")
            step_notes = {"kind": "layerise", "input": "src.png", "behind": "far_trans_behind.png", "mask": "tiny_mask.png", "layer": "a"}
            # Must NOT refuse!
            lp.validate_tree_changes(step_notes, resolve)
            notes = lp.plan_notes(step_notes, resolve=resolve)
            joined = " ".join(notes)
            self.assertIn("far from the mask", joined)
            self.assertIn("covers only", joined)
            self.assertIn("see-through", joined)

            # 7. Step-start check fails before any model/cutter runs when deferred @ ref fails
            with patch("layer_steps.cutter", side_effect=AssertionError("model must not load on bad pair")):
                with self.assertRaisesRegex(ValueError, "equals input"):
                    layer_steps.run_layerise(
                        {"kind": "layerise", "input": "src.png", "behind": "src.png", "mask": "mask.png", "layer": "a", "formats": []},
                        d / "out_bad",
                        resolve,
                        render=object(),
                    )

    def test_chained_layerset_keeps_earlier_layers_byte_exact_and_rest_exact(self):
        import layer_steps
        import layerset
        from capabilities.layerise import plan as lp

        h, w = 128, 128
        bg = np.full((h, w, 3), (210, 215, 220), dtype=np.uint8)
        # Garment 2 (inner coat) at [24:104, 30:98]
        after_1 = bg.copy()
        after_1[24:104, 30:98] = (60, 110, 170)
        # Garment 1 (outer scarf) on top at [32:64, 24:104]
        orig = after_1.copy()
        orig[32:64, 24:104] = (185, 50, 50)

        m1 = np.zeros((h, w), dtype=np.uint8)
        m1[30:66, 22:106] = 255
        m2 = np.zeros((h, w), dtype=np.uint8)
        m2[22:106, 28:100] = 255

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            Image.fromarray(orig).save(d / "orig.png")
            Image.fromarray(after_1).save(d / "after1.png")
            Image.fromarray(bg).save(d / "after2.png")
            Image.fromarray(m1, "L").save(d / "m1.png")
            Image.fromarray(m2, "L").save(d / "m2.png")
            resolve = lambda p: d / p

            # Lift 1: scarf
            s1_path = layer_steps.run_layerise(
                {"kind": "layerise", "input": "orig.png", "behind": "after1.png", "mask": "m1.png", "layer": "scarf", "formats": [], "pixel_art": False},
                d / "s1",
                resolve,
                render=None,
            )
            ls1 = layerset.load(s1_path)
            s1_non_bg = {la.name: la.rgba.copy() for la in ls1.ordered() if la.role != "background"}
            self.assertIn("scarf", s1_non_bg)

            # Duplicate layer name is refused pre-queue and at step start.
            with self.assertRaisesRegex(ValueError, "already taken"):
                lp.validate_tree_changes(
                    {"kind": "layerise", "input": "s1/layers/000_background.png", "behind": "after2.png", "mask": "m2.png", "layer": "scarf", "layerset": "s1"},
                    resolve,
                )

            # Mismatched layerset background vs input is refused pre-queue.
            with self.assertRaisesRegex(ValueError, "background must equal input"):
                lp.validate_tree_changes(
                    {"kind": "layerise", "input": "orig.png", "behind": "after2.png", "mask": "m2.png", "layer": "coat", "layerset": "s1"},
                    resolve,
                )

            # Lift 2 chained onto s1: input is s1's background, layerset is s1.
            s2_step = {
                "kind": "layerise",
                "input": "s1/layers/000_background.png",
                "behind": "after2.png",
                "mask": "m2.png",
                "layer": "coat",
                "layerset": "s1",
                "formats": ["psd", "ora"],
                "pixel_art": False,
            }
            lp.validate(s2_step)
            lp.validate_tree_changes(s2_step, resolve)
            s2_path = layer_steps.run_layerise(s2_step, d / "s2", resolve, render=None)
            ls2 = layerset.load(s2_path)

            names_order = [la.name for la in ls2.ordered()]
            self.assertEqual(names_order[0], "background")
            self.assertLess(names_order.index("coat"), names_order.index("scarf"))
            # Every earlier layer from s1 is byte-for-byte identical in s2!
            for lname, orig_rgba in s1_non_bg.items():
                np.testing.assert_array_equal(ls2.get(lname).rgba, orig_rgba)
            # Whole chained set at rest equals original image within <= 1/255!
            rep2 = json.loads((d / "s2" / "report.json").read_text())
            self.assertLessEqual(rep2["recomposite_max"], 1)
            self.assertTrue((d / "s2" / "layers.psd").is_file())
            self.assertTrue((d / "s2" / "layers.ora").is_file())

            # Background paint provenance (`made`, `completed`, `ways`) keeps s1's painted pixels AND adds s2's!
            bg1 = ls1.get("background")
            bg2 = ls2.get("background")
            self.assertIsNotNone(bg1.made)
            self.assertIsNotNone(bg2.made)
            self.assertTrue((bg2.made[bg1.made > 0] > 0).all())
            self.assertEqual([w["for"] for w in bg2.ways], ["scarf", "coat"])

    def test_chain_preserves_linear_canvas_space_and_raises_on_rest_error(self):
        import layer_steps
        import layerset

        w, h = 100, 80
        src = np.full((h, w, 4), 255, np.uint8)
        src[..., :3] = [82, 99, 133]
        ms = np.zeros((h, w), bool)
        ms[20:51, 22:60] = True
        behind = src.copy()
        behind[ms, :3] = [151, 181, 19]

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            ls0 = layerset.LayerSet(w, h, space="linear", background="#ffffff", source={"original_input": str(d / "before.png")})
            ls0.add("background", src.copy(), role="background")
            veil = np.zeros((h, w, 4), np.uint8)
            veil[14:65, 15:71, :3] = [202, 167, 160]
            veil[14:65, 15:71, 3] = 120
            ls0.add("veil", veil, role="element")
            ls0.tree = {"schema": "artpipe.parttree/1", "width": w, "height": h, "parts": [
                {"name": "background", "role": "scene"},
                {"name": "veil", "role": "object"},
            ], "orders": []}
            Image.fromarray(src).save(d / "src.png")
            Image.fromarray(behind).save(d / "after.png")
            Image.fromarray(ms.astype(np.uint8) * 255, "L").save(d / "mark.png")
            Image.fromarray(ls0.composite()).save(d / "before.png")
            prior = ls0.save(d / "prior")

            step = {
                "kind": "layerise",
                "layer": "patch",
                "input": str(d / "src.png"),
                "behind": str(d / "after.png"),
                "mask": str(d / "mark.png"),
                "layerset": str(prior),
                "pixel_art": True,
                "formats": ["png"],
            }
            out_path = layer_steps.run_lift_pair(step, d / "out", lambda p: Path(p))
            got = layerset.load(out_path)
            self.assertEqual(got.space, "linear")
            self.assertEqual(got.background, "#ffffff")
            rep = json.loads((out_path.parent / "report.json").read_text())
            self.assertLessEqual(rep["rest"]["max"], 1)
            self.assertTrue(rep["rest"]["ok"])

            # Corrupt original_input so rest differs by > 1 -> must fail the step, not warn and save!
            bad_before = np.zeros_like(src)
            bad_before[..., 3] = 255
            Image.fromarray(bad_before).save(d / "before.png")
            with self.assertRaisesRegex(ValueError, "picture at rest differs"):
                layer_steps.run_lift_pair(step, d / "out_bad", lambda p: Path(p))
            self.assertFalse((d / "out_bad" / "layerset.json").exists())

    def test_chain_enforces_worn_guard_in_finish_stack_and_run_measures_rest_once(self):
        import layer_cleanup
        import layer_rounds
        import layer_steps
        import layerset

        w, h = 100, 80
        src = np.full((h, w, 4), 255, np.uint8)
        src[..., :3] = [82, 99, 133]
        ms = np.zeros((h, w), bool)
        ms[20:51, 22:60] = True
        behind = src.copy()
        behind[ms, :3] = [151, 181, 19]

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            # Case A: prior set has a worn staying shirt on an opaque person -> guard().ask refuses lifting it!
            ls0 = layerset.LayerSet(w, h, space="linear", source={"original_input": str(d / "before.png")})
            ls0.add("background", src.copy(), role="background")
            person = np.zeros((h, w, 4), np.uint8)
            person[14:65, 15:71, :3] = [202, 167, 160]
            person[14:65, 15:71, 3] = 255
            shirt = np.zeros((h, w, 4), np.uint8)
            shirt[ms, :3] = [53, 18, 181]
            shirt[ms, 3] = 255
            ls0.add("person", person, role="character")
            ls0.add("shirt", shirt, role="clothing", z=2)
            ls0.tree = {
                "schema": "artpipe.parttree/1",
                "width": w,
                "height": h,
                "parts": [
                    {"name": "background", "role": "scene"},
                    {"name": "person", "role": "character"},
                    {"name": "shirt", "role": "clothing", "worn": "open", "parent": "person"},
                ],
                "orders": [{"front": "shirt", "behind": "person", "by": "caller"}],
            }
            for key, px in [("src", src), ("after", behind), ("mark", ms.astype("u1") * 255), ("before", ls0.composite())]:
                Image.fromarray(px).save(d / f"{key}.png")
            prior = ls0.save(d / "prior")
            step = {
                "kind": "layerise",
                "layer": "new_cloth",
                "input": str(d / "src.png"),
                "behind": str(d / "after.png"),
                "mask": str(d / "mark.png"),
                "layerset": str(prior),
                "pixel_art": True,
                "formats": ["png"],
            }
            with self.assertRaisesRegex(ValueError, "shirt"):
                layer_steps.run_lift_pair(step, d / "out_worn", lambda p: Path(p))
            self.assertFalse((d / "out_worn" / "layerset.json").exists())

            # Case B: worn shirt without a separate person row, mask covers < 50% of shirt (passes ask)
            # -> finish_stack's layer_signs.guard().compare(layers) refuses new background paint beneath shirt!
            ls1 = layerset.LayerSet(w, h, source={"original_input": str(d / "before1.png")})
            ls1.add("background", src.copy(), role="background")
            ls1.add("shirt", shirt.copy(), role="clothing", z=1)
            ls1.tree = {
                "schema": "artpipe.parttree/1",
                "width": w,
                "height": h,
                "parts": [
                    {"name": "background", "role": "scene"},
                    {"name": "shirt", "role": "clothing", "worn": "open"},
                ],
                "orders": [],
            }
            Image.fromarray(ls1.composite()).save(d / "before1.png")
            prior1 = ls1.save(d / "prior1")
            part_m = np.zeros((h, w), bool)
            part_m[20:51, 22:36] = True  # ~37% of shirt (strictly < 0.5, yet deep inside shirt)
            behind1 = src.copy()
            behind1[part_m, :3] = [151, 181, 19]
            Image.fromarray(behind1).save(d / "after1.png")
            Image.fromarray(part_m.astype("u1") * 255, "L").save(d / "mark1.png")
            step1 = {
                "kind": "layerise",
                "layer": "under_cloth",
                "input": str(d / "src.png"),
                "behind": str(d / "after1.png"),
                "mask": str(d / "mark1.png"),
                "layerset": str(prior1),
                "pixel_art": True,
                "formats": ["png"],
            }
            with self.assertRaisesRegex(ValueError, "on background beneath shirt"):
                layer_steps.run_lift_pair(step1, d / "out_worn1", lambda p: Path(p))

        # Case C: layer_rounds.run does NOT call rest_error (run_rounds measures rest once, not twice).
        sp = np.zeros((64, 64), bool)
        sp[16:48, 16:48] = True
        pic = np.full((64, 64, 3), (180, 180, 180), np.uint8)
        pic[sp] = (200, 40, 40)
        rows = [
            {"name": "ground", "word": "ground", "role": "scene", "mask": ~sp, "parent": None, "depth": [0.1, 0.2], "score": 1.0},
            {"name": "obj", "word": "box", "role": "object", "mask": sp, "parent": None, "depth": [0.8, 0.9], "score": 1.0},
        ]
        tree = {"schema": "artpipe.parttree/1", "width": 64, "height": 64, "questions": [], "orders": [],
                "parts": [{"name": r["name"], "word": r["word"], "role": r["role"], "parent": None, "over": [], "say": r["word"]} for r in rows]}
        with patch.object(layer_cleanup, "rest_error", wraps=layer_cleanup.rest_error) as spy_rest:
            layer_rounds.run(pic, rows, tree, runner=None, pixel_art=True)
            self.assertEqual(spy_rest.call_count, 0)


class TestLayeredgeAutoPlate(unittest.TestCase):
    def test_auto_with_plate_never_chooses_plate_cpu(self):
        import block_needs
        import layer_matte
        from capabilities.layeredge.plan import _resolved_engine
        from capabilities.layeredge.run import run as run_layeredge

        self.assertEqual(layer_matte.select_engine("auto", has_plate=True), "vitmatte_base")
        step = {"kind": "layeredge", "input": "src.png", "mask": "m.png", "plate": "p.png"}
        self.assertEqual(_resolved_engine(step), "vitmatte_base")
        self.assertIn("vitmatte_base", block_needs.groups(step))

        # Crisp flat shape over a slightly shifted plate: auto picks outline_cpu (not plate_cpu).
        h, w = 64, 64
        bg = np.full((h, w, 3), (220, 225, 230), dtype=np.uint8)
        src = bg.copy()
        src[16:48, 16:48] = (200, 40, 40)
        plate = np.clip(bg.astype(np.int16) + 4, 0, 255).astype(np.uint8)
        mask = np.zeros((h, w), dtype=np.uint8)
        mask[14:50, 14:50] = 255
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            Image.fromarray(src).save(d / "src.png")
            Image.fromarray(plate).save(d / "plate.png")
            Image.fromarray(mask, "L").save(d / "mask.png")
            run_layeredge(
                {"input": "src.png", "mask": "mask.png", "plate": "plate.png", "engine": "auto", "pixel_art": False},
                d / "out",
                lambda p: d / p,
                None,
            )
            edges = json.loads((d / "out" / "edges.json").read_text())
            used = edges["report"]["refined"][0]["alpha_source"]
            self.assertNotEqual(used, "plate_cpu")
            self.assertEqual(used, "outline_cpu")


class TestLayeriseLiftPair(unittest.TestCase):
    def test_plan_validation_and_needs(self):
        import block_needs
        from capabilities.layerise import plan as lp

        step = {
            "kind": "layerise",
            "input": "before.png",
            "behind": "after.png",
            "mask": "removed.png",
            "layer": "shawl",
        }
        lp.validate(step)
        self.assertEqual(lp.needs(step), {"group": "cuda"})
        self.assertEqual(lp.vram_mib(step), 2500)
        self.assertEqual(lp.missing_model_groups(step), [])
        groups = block_needs.groups(step)
        self.assertNotIn("sam3", groups)
        self.assertNotIn("depth-v2-small", groups)
        self.assertIn("FeyNobg", groups)

        with self.assertRaisesRegex(ValueError, "input.*behind.*mask"):
            lp.validate({"kind": "layerise", "input": "before.png", "behind": "after.png"})
        with self.assertRaisesRegex(ValueError, "background"):
            lp.validate({**step, "layer": "background"})
        with self.assertRaisesRegex(ValueError, "cannot be combined"):
            lp.validate({**step, "rounds": 2})

    def test_plan_and_doctor_match_execution_for_grid_art_and_hidden_cuda(self):
        import os
        import block_needs
        import job_fit
        from capabilities.layerise import plan as lp

        # 1. Measured grid art with pixel_art omitted -> CPU, 0 MiB VRAM, no FeyNobg lock group!
        palette = np.array([[45, 35, 100], [92, 88, 130], [139, 141, 160], [186, 194, 190], [210, 130, 40]], np.uint8)
        gy, gx = np.indices((40, 45))
        small = palette[(gx * 3 + gy * 5 + (gx // 2) * (gy // 2)) % 4]
        small[16:24, 16:28] = palette[4]
        grid = np.repeat(np.repeat(small, 4, axis=0), 4, axis=1)

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            p_grid = d / "grid.png"
            Image.fromarray(grid).save(p_grid)
            grid_step = {"kind": "layerise", "input": str(p_grid), "behind": "after.png", "mask": "m.png", "layer": "badge"}
            self.assertEqual(lp.needs(grid_step), {"group": "cpu"})
            self.assertEqual(lp.vram_mib(grid_step), 0)
            self.assertEqual(lp.licence(grid_step), {})
            self.assertEqual(block_needs.groups(grid_step), [])
            _, decl_vram, _ = job_fit.declarations(grid_step, "cpu")
            self.assertEqual(decl_vram, 0)

            # 2. Non-pixel-art pair lift with CUDA hidden (CUDA_VISIBLE_DEVICES="") still needs CUDA & non-zero VRAM!
            rng = np.random.default_rng(11)
            photo = rng.integers(30, 220, (128, 128, 3), dtype=np.uint8)
            p_photo = d / "photo.png"
            Image.fromarray(photo).save(p_photo)
            photo_step = {"id": "l1", "kind": "layerise", "input": str(p_photo), "behind": "after.png", "mask": "m.png", "layer": "shawl"}
            self.assertEqual(lp.needs(photo_step), {"group": "cuda"})
            self.assertEqual(lp.vram_mib(photo_step), 2500)
            host = {"device_resolution": {"device": {"vram_mib": 16303, "free_mib": 12000, "type": "cuda"}}, "ram_mib": 65536, "ram_available_mib": 32768}
            with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}):
                self.assertFalse(job_fit.worker_on_cpu(photo_step, "cuda", host))
                self.assertTrue(job_fit.needs_card(photo_step, host))
                rows = job_fit.rows([photo_step], host, {}, lambda _s: "cuda")
                self.assertGreaterEqual(rows[0]["vram_mib"], 2500)

    def test_run_lift_pair_and_numbered_gaps_into_layerwork(self):
        import layer_steps
        import layer_work
        import layerset

        h, w = 128, 128
        rng = np.random.default_rng(7)
        # Textured photographic-like background so it is not classified as hard flat/pixel art.
        yy, xx = np.mgrid[:h, :w]
        bg = np.stack([
            150 + 25 * np.sin(xx / 6.0) + rng.integers(-6, 7, (h, w)),
            145 + 20 * np.cos(yy / 7.0) + rng.integers(-6, 7, (h, w)),
            135 + 15 * np.sin((xx + yy) / 8.0) + rng.integers(-6, 7, (h, w)),
        ], axis=-1).clip(0, 255).astype(np.uint8)

        # Ring-shaped garment with a closed background hole in the center [54:74, 54:74].
        outer = np.zeros((h, w), dtype=bool)
        outer[24:104, 24:104] = True
        hole = np.zeros((h, w), dtype=bool)
        hole[54:74, 54:74] = True
        garment_true = outer & ~hole

        fg_tex = np.stack([
            55 + 18 * np.sin(yy / 3.0) + rng.integers(-5, 6, (h, w)),
            30 + 12 * np.cos(xx / 4.0) + rng.integers(-5, 6, (h, w)),
            75 + 20 * np.sin((xx - yy) / 5.0) + rng.integers(-5, 6, (h, w)),
        ], axis=-1).clip(0, 255).astype(np.uint8)
        import cv2
        soft_a = cv2.GaussianBlur(garment_true.astype(np.float32), (0, 0), 1.2)[..., None]
        before = np.rint(fg_tex * soft_a + bg * (1.0 - soft_a)).clip(0, 255).astype(np.uint8)
        # Simulate a model removal plate where the enclosed hole background shifted slightly (~14 levels)
        # so exact pixel see_through does not auto-open it, while the cutout model sees it as background.
        after = bg.copy()
        after[hole] = np.clip(bg[hole].astype(np.int16) + 14, 0, 255).astype(np.uint8)

        # Rough outline mask covers the whole square including the closed center hole.
        rough_mask = (outer.astype(np.uint8)) * 255

        def fake_salient(files, out_dir):
            # Cutout model sees the true ring (hole = 0.0, garment = 1.0) on the crop.
            out_dir.mkdir(parents=True, exist_ok=True)
            results = []
            for p in files:
                im = np.asarray(Image.open(p).convert("RGB"))
                # Distinguish dark purple garment (R < 100) from bright background (R > 100)
                cov = (im[..., 0] < 100).astype(np.float32)
                results.append(cov)
            return results

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            Image.fromarray(before).save(d / "before.png")
            Image.fromarray(after).save(d / "after.png")
            Image.fromarray(rough_mask, "L").save(d / "removed.png")

            step = {
                "kind": "layerise",
                "input": "before.png",
                "behind": "after.png",
                "mask": "removed.png",
                "layer": "shawl",
                "formats": [],
                "pixel_art": False,
            }
            with patch("layer_discover._salient", side_effect=fake_salient):
                ls_path = layer_steps.run_layerise(step, d / "lift", lambda p: d / p, render=object())

            self.assertTrue(ls_path.is_file())
            self.assertTrue((d / "lift" / "behind_plates" / "shawl.png").is_file())
            ls = layerset.load(ls_path)
            self.assertIn("shawl", ls.names())
            self.assertIn("background", ls.names())
            report = json.loads((d / "lift" / "report.json").read_text())
            self.assertLessEqual(report["recomposite_max"], 1)

            # Verify closed gap was detected as may_open and numbered sheet written.
            shawl_part = next(p for p in ls.tree["parts"] if p["name"] == "shawl")
            may_open_entries = [o for o in shawl_part.get("open") or () if o.get("check") == "may_open"]
            self.assertTrue(may_open_entries, f"Expected may_open places, got open={shawl_part.get('open')}")
            self.assertTrue((d / "lift" / "openings" / "shawl.png").is_file())

            # Now open the numbered place via layerwork do=gaps with places={"ALL": "drop"} on CPU.
            src_rgba = layer_steps.load_source(d / "before.png")
            opened_ls, gaps_rep = layer_work.run(
                ls, src_rgba, "gaps", "shawl",
                places={"ALL": "drop"},
                dest=d / "gaps_work",
            )
            self.assertEqual(gaps_rep["answered"]["opened"], ["P1"])
            # Center of the closed hole is now transparent in the shawl layer!
            self.assertEqual(int(opened_ls.get("shawl").alpha[64, 64]), 0)
            # Rest recomposite remains exact.
            layer_steps.assert_rest_exact(opened_ls, src_rgba, step_name="test_gaps")

    def test_lift_from_rounds_rest_keeps_whole_stack_exact_and_in_order(self):
        import layer_steps
        import layerset

        h, w = 96, 96
        # Three distinct painted objects on a flat ground: front_box (already lifted in rounds),
        # brass_riser (lifted first from 000_rest.png), and lamp (chained second lift from rest).
        ground = np.full((h, w, 3), (200, 195, 185), dtype=np.uint8)
        rest_rgb = ground.copy()
        rest_rgb[12:40, 12:36] = (180, 130, 40)      # brass_riser
        rest_rgb[12:36, 56:82] = (50, 140, 160)      # lamp

        # Rounds set has source without original_input/input, background named "rest" (L1),
        # plus an earlier shadow and front object covering part of the canvas.
        prior = layerset.LayerSet(
            w, h, profile="scene", space="srgb", background="transparent",
            source={"kind": "layerise", "step": "rounds", "source_sha256": "abc"},
        )
        rest_rgba = np.dstack([rest_rgb, np.full((h, w), 255, dtype=np.uint8)])
        sh_rgba = np.zeros((h, w, 4), dtype=np.uint8)
        sh_rgba[56:86, 48:84] = (140, 140, 140, 180)
        fg_rgba = np.zeros((h, w, 4), dtype=np.uint8)
        fg_rgba[48:84, 30:70] = (190, 40, 50, 255)
        prior.add("rest", rest_rgba, id="L1", z=0.0, role="background", blend="normal")
        prior.add("front_shadow", sh_rgba, id="L3", z=1.0, role="shadow", blend="multiply", extra={"rest_only": True})
        prior.add("front_box", fg_rgba, id="L2", z=2.0, role="element", blend="normal")
        prior.tree = {
            "schema": "artpipe.parttree/1", "width": w, "height": h,
            "parts": [
                {"name": "rest", "id": "L1", "role": "scene", "parent": None, "box": [0, 0, w, h]},
                {"name": "front_shadow", "id": "L3", "role": "shadow", "of": "front_box", "rest_only": True, "parent": None, "box": [48, 56, 84, 86]},
                {"name": "front_box", "id": "L2", "role": "object", "parent": None, "over": ["rest"], "box": [30, 48, 70, 84]},
            ],
            "orders": [],
        }
        orig_whole = prior.composite()

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            prior_path = prior.save(d / "rounds")
            rest_path = d / "rounds" / "layers" / "000_rest.png"

            # Lift 1: remove brass_riser from 000_rest.png while chaining onto the rounds layerset.
            after_riser = rest_rgb.copy()
            after_riser[12:40, 12:36] = ground[12:40, 12:36]
            riser_mask = np.zeros((h, w), dtype=np.uint8)
            riser_mask[12:40, 12:36] = 255
            Image.fromarray(after_riser).save(d / "after_riser.png")
            Image.fromarray(riser_mask, "L").save(d / "riser_mask.png")

            step1 = {
                "kind": "layerise",
                "input": str(rest_path),
                "behind": str(d / "after_riser.png"),
                "mask": str(d / "riser_mask.png"),
                "layerset": str(prior_path),
                "layer": "brass_riser",
                "formats": [],
                "pixel_art": True,
            }
            ls1_path = layer_steps.run_lift_pair(step1, d / "lift1", lambda p: Path(p))
            ls1 = layerset.load(ls1_path)
            self.assertEqual([la.name for la in ls1.ordered()], ["rest", "brass_riser", "front_shadow", "front_box"])
            self.assertEqual(ls1.get("rest").id, "L1")
            self.assertTrue(np.array_equal(ls1.get("front_box").rgba, fg_rgba))
            self.assertTrue(np.array_equal(ls1.get("front_shadow").rgba, sh_rgba))
            layer_steps.assert_rest_exact(ls1, orig_whole, step_name="check_lift1")
            self.assertIn("rest", [p["name"] for p in ls1.tree["parts"]])

            # Lift 2: chain a second lift (lamp) on top of Lift 1's rest layer.
            rest1_path = d / "lift1" / "layers" / "000_rest.png"
            lamp_mask = np.zeros((h, w), dtype=np.uint8)
            lamp_mask[12:36, 56:82] = 255
            Image.fromarray(ground).save(d / "after_lamp.png")
            Image.fromarray(lamp_mask, "L").save(d / "lamp_mask.png")

            step2 = {
                "kind": "layerise",
                "input": str(rest1_path),
                "behind": str(d / "after_lamp.png"),
                "mask": str(d / "lamp_mask.png"),
                "layerset": str(ls1_path),
                "layer": "lamp",
                "formats": [],
                "pixel_art": True,
            }
            ls2_path = layer_steps.run_lift_pair(step2, d / "lift2", lambda p: Path(p))
            ls2 = layerset.load(ls2_path)
            self.assertEqual([la.name for la in ls2.ordered()], ["rest", "lamp", "brass_riser", "front_shadow", "front_box"])
            self.assertEqual(ls2.get("rest").id, "L1")
            self.assertTrue(np.array_equal(ls2.get("front_box").rgba, fg_rgba))
            layer_steps.assert_rest_exact(ls2, orig_whole, step_name="check_lift2")

            # Exactness refusal itself remains strict when the stack actually differs.
            bad = ls2.copy()
            bad.get("front_box").rgba[55:65, 40:50, 0] ^= 128
            with self.assertRaisesRegex(ValueError, "picture at rest differs"):
                layer_steps.assert_rest_exact(bad, orig_whole, step_name="check_strict")

    def test_chained_lift_blocks_alpha_and_multi_step_drift_and_survives_move(self):
        import shutil
        import layer_steps
        import layerset

        h, w = 96, 96
        raw = np.zeros((h, w, 4), np.uint8)
        raw[..., 3] = 255
        raw[12:30, 10:30, :3] = (180, 130, 40)
        raw[14:32, 56:78, :3] = (70, 130, 160)
        front = np.zeros((h, w, 4), np.uint8)
        front[56:76, 48:78] = (180, 30, 60, 255)
        m1 = np.zeros((h, w), np.uint8)
        m1[12:30, 10:30] = 255
        m2 = np.zeros((h, w), np.uint8)
        m2[14:32, 56:78] = 255

        prior = layerset.LayerSet(w, h, profile="scene", space="srgb", background="transparent",
                                  source={"kind": "layerise", "step": "rounds"})
        prior.add("rest", raw, id="L1", z=0.0, role="background")
        prior.add("front", front, id="L2", z=1.0, role="element")
        orig_rgba = prior.composite()

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            src_rel, src_sha = layer_steps._save_exact_source(d / "rounds", orig_rgba)
            prior.source["source_image"] = src_rel
            prior.source["source_image_sha256"] = src_sha
            prior.save(d / "rounds")

            # Moving the rounds folder preserves verified source_image resolution.
            moved = d / "moved_rounds"
            shutil.move(str(d / "rounds"), str(moved))
            rest_path = moved / "layers" / "000_rest.png"

            # 1) Alpha-only mismatch on input (254 vs 255) is refused immediately by check_lift_pair.
            drifted_inp = raw.copy()
            drifted_inp[4:8, 4:8, 3] = 254
            behind1 = drifted_inp.copy()
            behind1[m1 > 0, :3] = 0
            Image.fromarray(drifted_inp).save(d / "drifted_in.png")
            Image.fromarray(behind1).save(d / "drifted_behind.png")
            Image.fromarray(m1, "L").save(d / "m1.png")
            with self.assertRaisesRegex(ValueError, "background must equal input"):
                layer_steps.run_lift_pair({
                    "kind": "layerise", "input": str(d / "drifted_in.png"), "behind": str(d / "drifted_behind.png"),
                    "mask": str(d / "m1.png"), "layerset": str(moved / "layerset.json"),
                    "layer": "object1", "formats": [], "pixel_art": True,
                }, d / "out_alpha", lambda p: Path(p))

            # 2) Valid lift from the moved folder succeeds and writes verified source.png for later lifts.
            behind_ok = raw.copy()
            behind_ok[m1 > 0, :3] = 0
            Image.fromarray(behind_ok).save(d / "behind1.png")
            ls1_path = layer_steps.run_lift_pair({
                "kind": "layerise", "input": str(rest_path), "behind": str(d / "behind1.png"),
                "mask": str(d / "m1.png"), "layerset": str(moved / "layerset.json"),
                "layer": "object1", "formats": [], "pixel_art": True,
            }, d / "lift1", lambda p: Path(p))
            ls1 = layerset.load(ls1_path)
            self.assertEqual(ls1.source["source_image"], "source.png")
            self.assertEqual(ls1.source["source_image_sha256"], src_sha)

            # 3) Tampering with source.png is caught on read before any work.
            tampered_dir = d / "tampered"
            shutil.copytree(d / "lift1", tampered_dir)
            bad_src = orig_rgba.copy()
            bad_src[0, 0, 0] ^= 1
            Image.fromarray(bad_src).save(tampered_dir / "source.png")
            behind2 = ls1.get("rest").rgba.copy()
            behind2[m2 > 0, :3] = 0
            Image.fromarray(behind2).save(d / "behind2.png")
            Image.fromarray(m2, "L").save(d / "m2.png")
            with self.assertRaisesRegex(ValueError, "digest verification"):
                layer_steps.run_lift_pair({
                    "kind": "layerise", "input": str(tampered_dir / "layers" / "000_rest.png"),
                    "behind": str(d / "behind2.png"), "mask": str(d / "m2.png"),
                    "layerset": str(tampered_dir / "layerset.json"),
                    "layer": "object2", "formats": [], "pixel_art": True,
                }, d / "out_tampered", lambda p: Path(p))

            # 4) Cumulative multi-step drift: if lift1 was 1 level off from source.png and lift2 shifts 1 more
            #    level in the same direction (2 levels off from source.png), lift2 is refused by assert_rest_exact.
            drift_dir = d / "lift1_drift"
            ls1_d = ls1.copy()
            ls1_d.get("rest").rgba[4:8, 4:8, 0] = 2  # 2 levels off from orig_rgba (0)
            ls1_d.save(drift_dir)
            shutil.copyfile(d / "lift1" / "source.png", drift_dir / "source.png")
            in_d = ls1_d.get("rest").rgba
            beh_d = in_d.copy()
            beh_d[m2 > 0, :3] = 0
            Image.fromarray(beh_d).save(d / "beh_d.png")
            with self.assertRaisesRegex(ValueError, "picture at rest differs by 2"):
                layer_steps.run_lift_pair({
                    "kind": "layerise", "input": str(drift_dir / "layers" / "000_rest.png"),
                    "behind": str(d / "beh_d.png"), "mask": str(d / "m2.png"),
                    "layerset": str(drift_dir / "layerset.json"),
                    "layer": "object2", "formats": [], "pixel_art": True,
                }, d / "out_drift2", lambda p: Path(p))

    def test_finish_stack_preserves_background_named_element_tree_rows_ids_and_notes(self):
        import layer_steps
        import layerset

        h, w = 96, 96
        raw = np.zeros((h, w, 4), np.uint8)
        raw[..., 3] = 255
        raw[12:30, 10:30, :3] = (180, 130, 40)
        front = np.zeros((h, w, 4), np.uint8)
        front[56:76, 48:78] = (180, 30, 60, 255)
        m1 = np.zeros((h, w), np.uint8)
        m1[12:30, 10:30] = 255
        behind = raw.copy()
        behind[m1 > 0, :3] = 0

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            Image.fromarray(behind).save(d / "behind.png")
            Image.fromarray(m1, "L").save(d / "mask.png")

            # Case A: earlier element really called "background" (L2) above background "rest" (L1) with metadata.
            prior_a = layerset.LayerSet(w, h, profile="scene", space="srgb", background="transparent",
                                        source={"kind": "layerise", "step": "rounds"})
            prior_a.add("rest", raw, id="L1", z=0.0, role="background")
            prior_a.add("background", front, id="L2", z=1.0, role="element")
            prior_a.tree = {
                "schema": "artpipe.parttree/1", "width": w, "height": h, "orders": [],
                "parts": [
                    {"name": "rest", "id": "L1", "role": "scene", "parent": None, "box": [0, 0, w, h], "original_metadata": "rest"},
                    {"name": "background", "id": "L2", "role": "object", "parent": None, "box": [48, 56, 78, 76], "original_metadata": "background"},
                ],
            }
            pa = prior_a.save(d / "prior_a")
            ls_a = layerset.load(layer_steps.run_lift_pair({
                "kind": "layerise", "input": str(d / "prior_a/layers/000_rest.png"),
                "behind": str(d / "behind.png"), "mask": str(d / "mask.png"),
                "layerset": str(pa), "layer": "object1", "formats": [], "pixel_art": True,
            }, d / "out_a", lambda p: Path(p)))
            self.assertEqual([(la.name, la.id, la.role) for la in ls_a.ordered()],
                             [("rest", "L1", "background"), ("object1", "L3", "element"), ("background", "L2", "element")])
            self.assertEqual([(p["name"], p.get("id"), p.get("original_metadata")) for p in ls_a.tree["parts"]],
                             [("rest", "L1", "rest"), ("object1", "L3", None), ("background", "L2", "background")])

            # Case B: prior set without a tree keeps front row in tree and preserves its original ID (L2).
            prior_b = layerset.LayerSet(w, h, profile="scene", space="srgb", background="transparent",
                                        source={"kind": "import"})
            prior_b.add("rest", raw, id="L1", z=0.0, role="element")
            prior_b.add("front", front, id="L2", z=1.0, role="element")
            prior_b.tree = None
            pb = prior_b.save(d / "prior_b")
            ls_b = layerset.load(layer_steps.run_lift_pair({
                "kind": "layerise", "input": str(d / "prior_b/layers/000_rest.png"),
                "behind": str(d / "behind.png"), "mask": str(d / "mask.png"),
                "layerset": str(pb), "layer": "object1", "formats": [], "pixel_art": True,
            }, d / "out_b", lambda p: Path(p)))
            self.assertEqual([(la.name, la.id, la.role) for la in ls_b.ordered()],
                             [("rest", "L1", "background"), ("object1", "L3", "element"), ("front", "L2", "element")])
            self.assertEqual([(p["name"], p.get("id")) for p in ls_b.tree["parts"]],
                             [("rest", "L1"), ("object1", "L3"), ("front", "L2")])

    def test_layer_below_background_refused_before_any_work_and_stale_single_input_ignored(self):
        import layer_rounds
        import layer_steps
        import layerset

        h, w = 96, 96
        raw = np.zeros((h, w, 4), np.uint8)
        raw[..., 3] = 255
        raw[12:30, 10:30, :3] = (180, 130, 40)
        front = np.zeros((h, w, 4), np.uint8)
        front[56:76, 48:78] = (180, 30, 60, 255)
        m1 = np.zeros((h, w), np.uint8)
        m1[12:30, 10:30] = 255
        behind = raw.copy()
        behind[m1 > 0, :3] = 0

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            Image.fromarray(behind).save(d / "behind.png")
            Image.fromarray(m1, "L").save(d / "mask.png")

            # Fault 3: layer below background is refused plainly in check_lift_pair before layer_rounds.lift runs.
            bad_order = layerset.LayerSet(w, h, profile="scene", space="srgb", background="transparent",
                                          source={"kind": "layerise", "step": "rounds"})
            bad_order.add("front", front, id="L1", z=0.0, role="element")
            bad_order.add("rest", raw, id="L2", z=1.0, role="background")
            p_bad = bad_order.save(d / "bad_order")
            with (patch.object(layer_rounds, "lift", side_effect=AssertionError("must refuse before lift")),
                  self.assertRaisesRegex(ValueError, "lie below background 'rest'")):
                layer_steps.run_lift_pair({
                    "kind": "layerise", "input": str(d / "bad_order/layers/001_rest.png"),
                    "behind": str(d / "behind.png"), "mask": str(d / "mask.png"),
                    "layerset": str(p_bad), "layer": "object1", "formats": [], "pixel_art": True,
                }, d / "out_bad_order", lambda p: Path(p))

            # Fault 4: single-layer set with an unrelated stale source.input ignores source.input and succeeds.
            stale = raw.copy()
            stale[10:20, 10:20, :3] = 255
            stale_path = d / "unrelated_first.png"
            Image.fromarray(stale).save(stale_path)
            one = layerset.LayerSet(w, h, profile="scene", space="srgb", background="transparent",
                                    source={"kind": "import", "input": str(stale_path)})
            one.add("rest", raw, id="L1", z=0.0, role="element")
            p_one = one.save(d / "one_stale")
            ls_one = layerset.load(layer_steps.run_lift_pair({
                "kind": "layerise", "input": str(d / "one_stale/layers/000_rest.png"),
                "behind": str(d / "behind.png"), "mask": str(d / "mask.png"),
                "layerset": str(p_one), "layer": "object1", "formats": [], "pixel_art": True,
            }, d / "out_one", lambda p: Path(p)))
            self.assertEqual([(la.name, la.id) for la in ls_one.ordered()], [("rest", "L1"), ("object1", "L2")])
            layer_steps.assert_rest_exact(ls_one, raw, step_name="check_one_stale")
            # Old set without source_image does not fabricate a synthetic source.png on chained lifts.
            self.assertNotIn("source_image", ls_one.source)
            self.assertFalse((d / "out_one" / "source.png").exists())

    def test_shadow_only_and_redo_keep_verified_source_and_measure_rest_against_it(self):
        import layer_rounds
        import layer_steps
        import layerset

        h, w = 96, 96
        raw = np.zeros((h, w, 4), np.uint8)
        raw[..., 3] = 255
        raw[12:30, 10:30, :3] = (180, 130, 40)
        raw[14:32, 56:78, :3] = (70, 130, 160)
        m1 = np.zeros((h, w), np.uint8)
        m1[12:30, 10:30] = 255
        beh = raw.copy()
        beh[m1 > 0, :3] = 0

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            Image.fromarray(raw).save(d / "orig.png")
            Image.fromarray(beh).save(d / "beh.png")
            Image.fromarray(m1, "L").save(d / "m1.png")

            # First lift from a picture writes source.png and its SHA-256 digest.
            lift1_path = layer_steps.run_lift_pair({
                "kind": "layerise", "input": str(d / "orig.png"), "behind": str(d / "beh.png"),
                "mask": str(d / "m1.png"), "layer": "new1", "pixel_art": True, "formats": ["png"],
            }, d / "lift1", lambda p: Path(p))
            prior = layerset.load(lift1_path)
            orig_sha = prior.source["source_image_sha256"]
            self.assertEqual(prior.source["source_image"], "source.png")

            # Tamper background layer alpha (255 -> 188) while keeping the true original source.png.
            prior.get("background").rgba = prior.get("background").rgba.copy()
            prior.get("background").rgba[4:8, 4:8, 3] = 188
            prior.save(d / "lift1")

            # Attach a movable shadow via shadow-only run_rounds: source.png stays untouched (alpha 255, same SHA)
            # and reported rest measures the true 67-level diff against original source.png.
            shade = layerset.LayerSet(w, h)
            sh_rgba = np.zeros((h, w, 4), np.uint8)
            sh_rgba[63:70, 33:58] = (10, 10, 10, 90)
            shade.add("shade", sh_rgba, role="shadow")
            sh_path = shade.save(d / "a_shadow")

            att_path = layer_steps.run_rounds({
                "kind": "layerise", "layerset": str(lift1_path),
                "shadow_layers": {"new1": str(sh_path)}, "formats": ["png"],
            }, d / "attached", lambda p: Path(p))
            att = layerset.load(att_path)
            self.assertEqual(att.source["source_image_sha256"], orig_sha)
            saved_src = np.asarray(Image.open(d / "attached" / att.source["source_image"]))
            self.assertEqual(int(saved_src[5, 5, 3]), 255)
            att_rep = json.loads((d / "attached" / "report.json").read_text())
            self.assertEqual(att_rep["rest"]["max"], 67)
            self.assertFalse(att_rep["rest"]["ok"])

            # A subsequent chained lift on the altered stack is refused against the preserved source.png.
            att.get("background").rgba = att.get("background").rgba.copy()
            att.get("background").rgba[4:8, 4:8, 3] = 189
            att.save(d / "attached")
            inp2 = att.get("background").rgba.copy()
            beh2 = inp2.copy()
            beh2[14:32, 56:78, :3] = 0
            m2 = np.zeros((h, w), np.uint8)
            m2[14:32, 56:78] = 255
            Image.fromarray(inp2).save(d / "inp2.png")
            Image.fromarray(beh2).save(d / "beh2.png")
            Image.fromarray(m2, "L").save(d / "m2.png")
            with self.assertRaisesRegex(ValueError, "picture at rest differs by 66"):
                layer_steps.run_lift_pair({
                    "kind": "layerise", "layerset": str(att_path), "input": str(d / "inp2.png"),
                    "behind": str(d / "beh2.png"), "mask": str(d / "m2.png"),
                    "layer": "lifted", "pixel_art": True, "formats": ["png"],
                }, d / "after_shadow", lambda p: Path(p))

            # Redo on an existing set also preserves source.png and reports rest against the verified source.
            with (patch.object(layer_steps, "own_model", return_value=(None, {})),
                  patch.object(layer_rounds, "redo", side_effect=lambda ls, tr, *a, **kw: (ls, tr))):
                redo_path = layer_steps.run_rounds({
                    "kind": "layerise", "layerset": str(lift1_path),
                    "redo": [{"name": "new1", "say": "wall"}], "look": False, "formats": ["png"],
                }, d / "redone", lambda p: Path(p))
            redone = layerset.load(redo_path)
            self.assertEqual(redone.source["source_image_sha256"], orig_sha)
            redo_rep = json.loads((d / "redone" / "report.json").read_text())
            self.assertEqual(redo_rep["rest"]["max"], 67)
            self.assertFalse(redo_rep["rest"]["ok"])

            # Shadow-only on an older set without source_image does not invent source.png.
            old = layerset.LayerSet(w, h, source={"kind": "layerise", "step": "rounds"})
            old.add("rest", raw, id="L1", z=0.0, role="background")
            old.add("new1", np.zeros((h, w, 4), np.uint8), id="L2", z=1.0, role="element")
            old.tree = {"schema": "artpipe.parttree/1", "width": w, "height": h, "orders": [],
                        "parts": [{"name": "rest", "id": "L1", "role": "scene", "parent": None, "box": [0, 0, w, h]},
                                  {"name": "new1", "id": "L2", "role": "object", "parent": None, "box": [0, 0, w, h]}]}
            old_path = old.save(d / "old_set")
            old_att_path = layer_steps.run_rounds({
                "kind": "layerise", "layerset": str(old_path),
                "shadow_layers": {"new1": str(sh_path)}, "formats": ["png"],
            }, d / "old_attached", lambda p: Path(p))
            old_att = layerset.load(old_att_path)
            self.assertNotIn("source_image", old_att.source)
            self.assertFalse((d / "old_attached" / "source.png").exists())


if __name__ == "__main__":
    unittest.main()
