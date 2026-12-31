"""TDD tests for the 8 Part A review mends."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tools/artpipe"))

import layer_build
import layer_cleanup
import layer_discover
import layer_move
import layer_steps
import layer_tree
import layer_work
import layerset
from capabilities.layerexport.run import export as export_layerset
from capabilities.layerfind.run import _assign_stable_ids, _load_saved_depth


def _plate(mask, color=(115, 120, 130)):
    rgba = np.zeros((*mask.shape, 4), np.uint8)
    rgba[mask] = (*color, 255)
    return rgba


def _row(name, mask, **more):
    return {"name": name, "role": "object", "mask": mask.astype(np.float32), "score": 1.0, **more}


def _meta(parts, w=24, h=16, **more):
    return {"schema": layer_tree.SCHEMA, "width": w, "height": h, "parts": parts, **more}


class TestPartAEightMends(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.tmp = Path(self._td.name)

    def tearDown(self):
        self._td.cleanup()

    def test_m1_half_covered_explicit_alpha_keeps_backing_and_rest_zero(self):
        m = np.ones((32, 40), bool)
        rgba = _plate(m)
        a = np.full(m.shape, 128, np.uint8)
        result, report = layer_build.assemble(rgba, [_row("fog", m, alpha=a)])
        rest = layer_cleanup.rest_error(result, rgba)
        self.assertEqual(rest["max"], 0, f"fractional explicit alpha must keep backing layer; got rest={rest}")
        self.assertIn("background", result.names())
        self.assertIn("rest", report)
        self.assertEqual(report["rest"]["max"], 0)

    def test_m2_ids_reserved_unique_and_validated_against_tree_and_layerwork(self):
        m = np.ones((16, 24), bool)
        left = m.copy()
        left[:, 12:] = False

        # 2a. Duplicate finder names must get DISTINCT IDs
        dups = [_row("pin", left), _row("pin", ~left)]
        _assign_stable_ids(dups, {"parts": []})
        named, _ = layer_build.assemble(_plate(m), dups)
        ids_named = [la.id for la in named.layers]
        self.assertEqual(len(set(ids_named)), len(ids_named), f"duplicate finder names collided on ID: {ids_named}")

        # 2b. Incoming replacement with taken ID must be reassigned
        old = layerset.LayerSet(24, 16, profile="coarse")
        old.add("card", _plate(m))
        old.add("spare", _plate(left), id="L1")
        legacy = layerset.LayerSet(24, 16, profile="coarse")
        legacy.add("one", _plate(left), id="L1")
        legacy.add("two", _plate(~left))
        swapped, _, _ = layer_work.swap(old, "card", legacy)
        ids_sw = [la.id for la in swapped.layers]
        self.assertEqual(len(set(ids_sw)), len(ids_sw), f"incoming colliding ID was not reconciled: {ids_sw}")
        self.assertEqual(swapped.get("spare").id, "L1")

        # 2c. Rediscovery with a pixel-less group L2 must keep group's L2 and NOT give L2 to new raster
        first = [{"name": "one"}]
        t1 = {"parts": [{"name": "group"}]}
        _assign_stable_ids(first, t1)
        prior_all = {r["name"]: r["id"] for r in first}
        prior_all.update({p["name"]: p["id"] for p in t1["parts"] if p.get("id")})
        second = [{"name": "one"}, {"name": "new"}]
        t2 = {"parts": [{"name": "group"}]}
        _assign_stable_ids(second, t2, prior_all)
        self.assertEqual(t2["parts"][0]["id"], t1["parts"][0]["id"])
        self.assertNotEqual(second[1]["id"], t2["parts"][0]["id"])

        # 2d. Raster ID drift / duplicate ID caught by BOTH validate() and layer_work.check()
        s = layerset.LayerSet(24, 16, profile="coarse", tree=_meta([
            {"name": "one", "role": "object", "id": "L1"},
            {"name": "two", "role": "object", "id": "L2"},
        ]))
        s.add("one", _plate(left), id="L1")
        s.add("two", _plate(~left), id="L2")
        altered = s.copy()
        altered.get("two").id = "L1"
        self.assertTrue(altered.validate(), "validate() must flag duplicate/mismatched raster IDs")
        with self.assertRaises(layer_work.Refused):
            layer_work.check(s, altered, ["one"], [], s.composite())

    def test_m3_join_keeps_carrier_ancestry_reports_lost_motion_and_keeps_groups(self):
        mask = np.ones((16, 24), bool)
        left = mask.copy()
        left[:, 12:] = False
        motion = {"kind": "slide", "range": [0, 3], "seconds": 2, "to": [8, 0]}
        parts = [
            {"name": "outer", "role": "object", "id": "G1", "motion": motion},
            {"name": "inner", "role": "object", "id": "G2", "parent": "outer"},
            {"name": "parent", "role": "object", "id": "L4", "parent": "inner"},
            {"name": "child", "role": "object", "id": "L5", "parent": "parent"},
        ]
        s = layerset.LayerSet(24, 16, profile="coarse", tree=_meta(parts))
        s.add("parent", _plate(left), id="L4")
        s.add("child", _plate(~left), id="L5")

        # 3a. Child joined with its carrier takes carrier's place under inner -> outer (NEVER root!)
        joined = layer_work.join(s, "child", ["parent"])
        self.assertEqual(layer_work.row(joined.tree, "child").get("parent"), "inner")
        st_j = layer_move.Stack(joined)
        self.assertEqual(st_j.chain("child"), ["outer", "inner", "child"])
        self.assertEqual(st_j.reached("child"), {"outer": "slide"})
        self.assertIsNotNone(layer_work.row(joined.tree, "outer"))
        self.assertIsNotNone(layer_work.row(joined.tree, "inner"))

        # 3b. Carrier joined into unrelated target moves child along and notes lost outer motion
        another = s.copy()
        another.add("other", _plate(np.zeros_like(mask)), id="L6")
        another.tree["parts"].append({"name": "other", "role": "object", "id": "L6"})
        apart = layer_work.join(another, "other", ["parent"])
        self.assertEqual(layer_work.row(apart.tree, "child").get("parent"), "other")
        self.assertIsNotNone(layer_work.row(apart.tree, "outer"), "pixel-less group must not vanish through join")
        self.assertIsNotNone(layer_work.row(apart.tree, "inner"), "pixel-less group must not vanish through join")
        notes = apart.source.get("lost_motion") or []
        self.assertTrue(any(n["part"] == "child" and "outer" in n["lost"] for n in notes),
                        f"expected lost outer slide note, got {apart.source}")

    def test_m4_contrasting_marks_survive_in_unassigned_while_rims_go_to_neighbour(self):
        # 4a. Yellow 1-px pixel, 5-px star, 3x50 wire, 8x8 body on dark wall MUST all survive in "unassigned" at 128 & 1024
        for w in (128, 1024):
            h = 128
            x = w // 2
            for kind in ("pixel", "star", "wire", "body"):
                hole = np.zeros((h, w), bool)
                if kind == "pixel":
                    hole[62, x] = True
                elif kind == "star":
                    hole[62:65, x] = True
                    hole[63, x - 1:x + 2] = True
                elif kind == "wire":
                    hole[35:85, x - 1:x + 2] = True
                elif kind == "body":
                    hole[55:63, x - 3:x + 5] = True
                src = _plate(~hole, (42, 63, 82))
                src[hole] = (252, 196, 21, 255)
                result, report = layer_build.assemble(src, [dict(_row("wall", ~hole), role="scene", carried_mask=True)])
                self.assertIn("unassigned", result.names(), f"{kind} at w={w} must survive in unassigned layer")
                self.assertEqual(int((result.get("wall").alpha[hole] > 0).sum()), 0, f"{kind} at w={w} was eaten by wall")
                self.assertEqual(layer_cleanup.rest_error(result, src)["max"], 0)
                self.assertTrue(report.get("unassigned"), f"{kind} at w={w} must list pieces in report['unassigned']")
                self.assertEqual(report["unassigned"][0]["pixels"], int(hole.sum()))

        # 4b. A true rim pixel whose colour lies between two touching layers goes to a neighbour (no unassigned!)
        h, w = 40, 60
        src = np.zeros((h, w, 4), np.uint8)
        src[:, :29] = (40, 80, 180, 255)
        src[:, 29:31] = (110, 110, 110, 255)  # exact midpoint colour between left and right!
        src[:, 31:] = (180, 140, 40, 255)
        m_left = np.zeros((h, w), bool); m_left[:, :29] = True
        m_right = np.zeros((h, w), bool); m_right[:, 31:] = True
        res_rim, rep_rim = layer_build.assemble(
            src,
            [dict(_row("left_wall", m_left, order=0), role="scene"),
             dict(_row("right_wall", m_right, order=1), role="scene")],
        )
        self.assertNotIn("unassigned", res_rim.names(), "true between-colour rim must go to neighbour")
        self.assertNotIn("background", res_rim.names())
        self.assertEqual(layer_cleanup.rest_error(res_rim, src)["max"], 0)

    def test_m5_faint_unmeasured_shadow_stays_in_ground_with_note(self):
        m = np.ones((32, 40), bool)
        shade = np.zeros_like(m)
        shade[12:28, 16:32] = True
        src = _plate(m, (149, 150, 151))
        rows = [dict(_row("wall", m), role="scene"), dict(_row("faint", shade, id="L8"), role="shadow", of="wall", on="wall")]
        result, report = layer_build.assemble(src, rows, tree=_meta([], 40, 32))
        self.assertNotIn("faint", result.names(), "unmeasured shadow must not emit a blank white layer")
        self.assertEqual(layer_cleanup.rest_error(result, src)["max"], 0)
        self.assertTrue(report.get("unseparated_shadows"))
        self.assertTrue(any("faint" in n for n in result.source.get("notes", ())))

    def test_m6_caller_order_wins_and_finder_depth_contradiction_is_noted(self):
        m = np.ones((24, 36), bool)
        a = m.copy(); a[:, 24:] = False
        b = m.copy(); b[:, :12] = False
        dep = np.zeros(m.shape, np.float32)
        dep[:, :12] = 0.9
        dep[:, 24:] = 0.1
        src = _plate(m)

        # 6a. Explicit caller pair near-in-front-of-far in tree["orders"] ALWAYS wins over numeric row order
        rows = [_row("near", a, order=0), _row("far", b, order=1)]
        t = _meta([], 36, 24, orders=[{"front": "near", "behind": "far"}])
        got, rep = layer_build.assemble(src, rows, depth=dep, tree=t)
        self.assertEqual(rep["order"], ["far", "near"], f"caller order must put near in front of far, got {rep['order']}")

        # 6b. Finder order contradicting depth keeps finder order AND notes contradiction with both names
        rows_rev = [_row("near", a, order=1), _row("far", b, order=0)]  # near in front of far, contradicting depth_pairs (far in front of near)
        got2, rep2 = layer_build.assemble(src, rows_rev, depth=dep)
        self.assertEqual(rep2["order"], ["far", "near"])
        self.assertTrue(rep2.get("depth_contradictions"), f"depth contradiction must be recorded: {rep2}")
        notes2 = got2.source.get("notes", [])
        self.assertTrue(any("near" in n and "far" in n for n in notes2), f"notes must name both layers: {notes2}")

    def test_m7_depth_and_recipe_bound_to_source_content_and_bit_depth_from_format(self):
        src = _plate(np.ones((16, 24), bool))
        Image.fromarray(src).save(self.tmp / "source.png")
        Image.fromarray(_plate(np.ones((16, 24), bool), (239, 50, 30))).save(self.tmp / "replacement.png")
        recipe = {"engine": "source", "family": "sdxl", "facts": {}, "checkpoint": "source-model.safetensors"}
        Image.fromarray(np.ones((16, 24), np.uint16)).save(self.tmp / "depth.png")
        elems = layer_discover.save_elements(
            [_row("panel", np.ones((16, 24), bool), order=0)],
            self.tmp, size=(24, 16), source="source.png",
            extra={"depth": "depth.png", "recipe": recipe},
        )
        # 7a. 16-bit depth value 1 MUST decode as 1/65535 (not 1.0!) from file format
        reloaded_d = _load_saved_depth(elems)
        self.assertAlmostEqual(float(reloaded_d[0, 0]), 1.0 / 65535.0, places=6)

        # 7b. Same source keeps depth (value 1) and recipe
        res_src = layer_steps.run_order({"input": "source.png", "elements": "elements.json"}, self.tmp / "out_src", self.tmp.joinpath)
        s_src = layerset.load(res_src)
        self.assertEqual(int(s_src.depth[0, 0]), 1)
        self.assertEqual(s_src.source.get("recipe"), recipe)

        # 7c. Different same-size picture MUST NOT carry stale depth or stale recipe, and MUST say so!
        res_rep = layer_steps.run_order({"input": "replacement.png", "elements": "elements.json"}, self.tmp / "out_rep", self.tmp.joinpath)
        s_rep = layerset.load(res_rep)
        self.assertIsNone(s_rep.depth, "stale depth must not be carried onto a different replacement picture")
        self.assertNotEqual(s_rep.source.get("recipe"), recipe, "stale recipe must not be carried onto a different picture")
        ord_rep = json.loads((self.tmp / "out_rep/order.json").read_text(encoding="utf-8"))
        self.assertTrue(any("source" in n.lower() or "differ" in n.lower() for n in (s_rep.source.get("notes") or ord_rep.get("notes") or [])),
                        f"must note replacement picture mismatch: {s_rep.source} {ord_rep}")

    def test_m8_parts_only_export_delivers_tree_words_ids_recipe_and_depth(self):
        m = np.ones((16, 24), bool)
        l = m.copy(); l[:, 12:] = False
        recipe = {"engine": "source", "family": "sdxl", "facts": {}}
        s = layerset.LayerSet(
            24, 16, profile="coarse",
            depth=np.full(m.shape, 0.25, np.float32),
            source={"recipe": recipe},
            tree=_meta([
                {"name": "group", "role": "object", "id": "G7"},
                {"name": "one", "role": "object", "parent": "group", "id": "L1", "say": "a brass pin", "word": "pin"},
                {"name": "two", "role": "object", "id": "L2"},
            ], recipe=recipe),
        )
        s.add("one", _plate(l), id="L1")
        s.add("two", _plate(~l), id="L2")

        out = self.tmp / "onlyparts"
        export_layerset(s, out, formats=["parts"])
        doc = json.loads((out / "parts_export/parts.json").read_text(encoding="utf-8"))
        self.assertIn("tree", doc, "parts-only export must deliver tree (including pixel-less groups)")
        self.assertIn("recipe", doc, "parts-only export must deliver recipe")
        self.assertTrue((out / "parts_export/depth.png").is_file(), "parts-only export must deliver canvas depth.png")
        row0 = doc["parts"][0]
        self.assertEqual(row0.get("id"), "L1")
        self.assertEqual(row0.get("say"), "a brass pin")
        self.assertEqual(row0.get("word"), "pin")

    def test_r2_1_ids_reserved_groups_swap_preemption_and_save_refusal(self):
        m = np.ones((16, 24), bool)
        left = m.copy(); left[:, 12:] = False

        # 1a. Unassigned layer respects tree group IDs + reserved_ids
        gap = m.copy(); gap[:, 2:4] = False
        src = _plate(gap, (22, 33, 44))
        src[~gap] = (240, 8, 9, 255)
        t = _meta([{"name": "standing_group", "role": "object", "id": "L1"}], reserved_ids=["L1", "L2", "L3", "L9"])
        gen, _ = layer_build.assemble(src, [dict(_row("stone", gap, id="L8"), role="scene", carried_mask=True)], tree=t)
        self.assertEqual(gen.validate(), [], f"unassigned ID collided with tree/reserved IDs: {gen.validate()}")
        self.assertNotIn(gen.get("unassigned").id, {"L1", "L2", "L3", "L8", "L9"})
        self.assertIn("L9", gen.tree.get("reserved_ids") or [])

        # 1b. Incoming pixel-less group with colliding ID in swap is remapped; old group keeps its ID
        base = layerset.LayerSet(24, 16, profile="coarse", tree=_meta([
            {"name": "rig", "role": "object", "id": "L1"},
            {"name": "seal", "role": "object", "id": "L4", "parent": "rig"},
        ]))
        base.add("seal", _plate(m), id="L4")
        sub = layerset.LayerSet(24, 16, profile="coarse", tree=_meta([
            {"name": "fixture", "role": "object", "id": "L1"},
            {"name": "stamp", "role": "object", "parent": "fixture", "id": "X1"},
            {"name": "wax", "role": "object", "parent": "fixture", "id": "X2"},
        ]))
        sub.add("stamp", _plate(left), id="X1")
        sub.add("wax", _plate(~left), id="X2")
        swapped, _, _ = layer_work.swap(base, "seal", sub)
        rm = layer_tree.row_map(swapped.tree)
        self.assertEqual(rm["rig"]["id"], "L1")
        self.assertNotEqual(rm["fixture"]["id"], "L1", "incoming pixel-less group must not collide with existing rig ID")
        self.assertEqual(swapped.validate(), [], f"swap left invalid IDs: {swapped.validate()}")
        self.assertEqual(base.source.get("reserved_ids"), ["L4"], "swap must not mutate input LayerSet.source")

        # 1c. Rediscovery: fresh row carrying L1 must NOT preempt prior group rig's L1
        rows = [{"name": "fresh", "id": "L1"}, {"name": "rim"}]
        groups = {"parts": [{"name": "rig", "id": "L1"}]}
        _assign_stable_ids(rows, groups, {"rig": "L1", "rim": "L4"})
        self.assertEqual(groups["parts"][0]["id"], "L1")
        self.assertEqual(rows[1]["id"], "L4")
        self.assertNotEqual(rows[0]["id"], "L1")
        self.assertNotEqual(rows[0]["id"], "L4")

        # 1d. Saving a LayerSet with a duplicate ID MUST fail before writing anything
        dup = layerset.LayerSet(24, 16, profile="coarse")
        dup.add("a", _plate(left), id="L1")
        dup.add("b", _plate(~left), id="L1")
        dup_dir = self.tmp / "dup_save"
        with self.assertRaises(ValueError):
            dup.save(dup_dir)
        self.assertFalse((dup_dir / "layerset.json").exists(), "duplicate ID set must not be saved")

    def test_r2_2_unassigned_pieces_exported_updated_on_join_and_rim_note(self):
        h, w = 32, 80
        m = np.ones((h, w), bool)
        left = m.copy(); left[:, 39:] = False
        right = m.copy(); right[:, :42] = False

        # 2a. Ambiguous grey line between dark and light walls gets "rim or thin line" note with its box
        src_grey = _plate(left, (20, 20, 20))
        src_grey[right] = (236, 236, 236, 255)
        src_grey[:, 39:42, :] = (74, 74, 74, 255), (128, 128, 128, 255), (182, 182, 182, 255)
        rows_g = [dict(_row("dark_wall", left, id="L1", order=0), role="scene", carried_mask=True),
                  dict(_row("white_wall", right, id="L2", order=1), role="scene", carried_mask=True)]
        pg, repg = layer_build.assemble(src_grey, rows_g, tree=_meta([], w, h))
        self.assertTrue(repg.get("absorbed_seams"))
        self.assertTrue(
            any("rim or thin line" in (n.lower()) for n in (pg.source.get("notes") or ())),
            f"ambiguous between-wall seam must note 'rim or thin line' with place: {pg.source.get('notes')}",
        )

        # 2b. Unassigned pieces list goes into parts-only export AND updates when joined into dark_wall
        src_turq = src_grey.copy()
        src_turq[:, 39:42, :] = (40, 180, 190, 255)
        src_turq[14:18, 39:42, :] = (20, 20, 20, 255)
        rows_t = [dict(_row("dark_wall", left.copy(), id="L1", order=0), role="scene", carried_mask=True),
                  dict(_row("white_wall", right.copy(), id="L2", order=1), role="scene", carried_mask=True)]
        rows_t[0]["mask"][14:18, 39:42] = 1.0
        pt, _ = layer_build.assemble(src_turq, rows_t, tree=_meta([], w, h))
        export_layerset(pt, self.tmp / "exp_before", formats=["parts"])
        doc_before = json.loads((self.tmp / "exp_before/parts_export/parts.json").read_text(encoding="utf-8"))
        self.assertIn("unassigned_pieces", json.dumps(doc_before), "parts-only export must carry unassigned pieces list")

        merged = layer_work.join(pt, "dark_wall", ["unassigned"])
        self.assertTrue(
            all(p.get("assigned_to") == "dark_wall" for p in (merged.source.get("unassigned") or ())),
            f"join must update unassigned pieces list with new owner: {merged.source.get('unassigned')}",
        )
        export_layerset(merged, self.tmp / "exp_after", formats=["parts"])
        doc_after = json.loads((self.tmp / "exp_after/parts_export/parts.json").read_text(encoding="utf-8"))
        self.assertIn("unassigned_pieces", json.dumps(doc_after), "export after join must keep updated piece history")

    def test_r2_3_caller_order_applied_last_for_reflections_unassigned_and_unhonored(self):
        # 3a. Reflection explicit order: glint in front of bridge MUST win over default reflection-on-water placement
        m = np.ones((28, 58), bool)
        band = m.copy(); band[:, :8] = False; band[:, 50:] = False
        only = band.copy(); only[:5] = False; only[12:] = False
        src = _plate(m, (20, 50, 90))
        src[band] = (160, 160, 80, 255)
        src[only] = (220, 135, 30, 255)
        rows = [
            dict(_row("water", m, order=0), role="scene"),
            _row("bridge", band, order=1),
            dict(_row("glint", only, order=2), role="reflection", on="water"),
        ]
        s, r = layer_build.assemble(src, rows, tree=_meta([], 58, 28, orders=[{"front": "glint", "behind": "bridge"}]))
        self.assertGreater(r["order"].index("glint"), r["order"].index("bridge"), f"caller order glint>bridge failed: {r['order']}")
        self.assertEqual(r["rest"]["max"], 0)

        # 3b. Caller order dark_wall in front of unassigned MUST win on the finished stack
        h, w = 32, 80
        m2 = np.ones((h, w), bool)
        left = m2.copy(); left[:, 39:] = False
        right = m2.copy(); right[:, :42] = False
        src2 = _plate(left, (20, 20, 20)); src2[right] = (236, 236, 236, 255)
        src2[:, 39:42, :] = (40, 180, 190, 255)
        rows2 = [dict(_row("dark_wall", left, id="L1", order=0), role="scene", carried_mask=True),
                 dict(_row("white_wall", right, id="L2", order=1), role="scene", carried_mask=True)]
        q, rq = layer_build.assemble(src2, rows2, tree=_meta([], w, h, orders=[{"front": "dark_wall", "behind": "unassigned"}]))
        self.assertGreater(rq["order"].index("dark_wall"), rq["order"].index("unassigned"),
                           f"caller order dark_wall>unassigned ignored: {rq['order']}")
        self.assertEqual(rq["rest"]["max"], 0)

        # 3c. Unhonorable caller order (unknown layer or cycle) MUST be named with reason, never silently dropped
        q_bad, rq_bad = layer_build.assemble(
            src2, rows2, tree=_meta([], w, h, orders=[{"front": "ghost_layer", "behind": "dark_wall"}]),
        )
        self.assertTrue(rq_bad.get("unhonored_orders"), f"unhonored caller pair must be reported: {rq_bad}")
        self.assertTrue(any("ghost_layer" in n for n in (q_bad.source.get("notes") or ())))

    def test_r2_4_unverified_origin_sidecars_refused_with_note(self):
        m = np.ones((12, 33), bool)
        src = _plate(m, (129, 198, 14))
        Image.fromarray(src).save(self.tmp / "exact.png")
        src2 = src.copy(); src2[3, 15, 1] = 31
        Image.fromarray(src2).save(self.tmp / "changed.png")
        Image.fromarray(np.full(m.shape, 1, np.uint8)).save(self.tmp / "depth8.png")
        recipe = {"engine": "source", "family": "flux2", "facts": {}}
        # Source file "external-missing.png" does not exist -> NO verifiable source_sha256!
        elem = layer_discover.save_elements(
            [_row("tapestry", m, order=0)], self.tmp, size=(33, 12),
            source="external-missing.png", extra={"depth": "depth8.png", "recipe": recipe},
        )
        for key in ("exact", "changed"):
            out = layer_steps.run_order({"input": f"{key}.png", "elements": elem.name}, self.tmp / key, self.tmp.joinpath)
            s = layerset.load(out)
            self.assertIsNone(s.depth, f"unverified depth must not attach on {key}")
            self.assertIsNone(s.source.get("recipe"), f"unverified recipe must not attach on {key}")
            self.assertTrue(any("origin" in n.lower() or "hash" in n.lower() or "unverif" in n.lower()
                                for n in (s.source.get("notes") or ())),
                            f"must note why unverified sidecars were not used on {key}: {s.source}")
        # And _load_saved_depth with an explicit source_sha256 refuses when origin hash is unknown; without hash still decodes 8-bit!
        from capabilities.layerfind.run import _file_sha256
        self.assertIsNone(_load_saved_depth(elem, source_sha256=_file_sha256(self.tmp / "changed.png")))
        self.assertAlmostEqual(float(_load_saved_depth(elem)[0, 0]), 1.0 / 255.0, places=6)

    def test_join_two_things_given_with_one_id_get_two(self):
        """The first keeps it, the group keeps its own, and the tree says the same as the layers."""
        x = np.mgrid[:16, :24][1]
        rows = [_row(name, (x // 6) == n, order=n, **({"id": lid} if lid else {}))
                for n, (name, lid) in enumerate((("cart", "L2"), ("horse", "L2"), ("whip", "L5"), ("load", None)))]
        tree = _meta([dict(name="team", role="object", id="L5"), dict(name="cart", role="object", id="L2", parent="team"),
                      dict(name="horse", role="object", parent="team")], reserved_ids=["L1"])
        layers, _ = layer_build.assemble(_plate(np.ones((16, 24), bool)), rows, tree=tree)
        self.assertEqual(layers.id_problems(), [])
        ids = {la.name: la.id for la in layers.layers}
        self.assertEqual(ids["cart"], "L2")
        self.assertEqual(len({*ids.values(), "L1", "L5"}), len(ids) + 2)
        layerset.load(layers.save(self.tmp / "set"))

    def test_join_every_export_carries_the_unassigned_pieces(self):
        wall = np.ones((40, 60), bool); wall[10:16, 20:30] = False
        src = _plate(np.ones_like(wall)); src[~wall] = (240, 60, 200, 255)
        layers, report = layer_build.assemble(src, [dict(_row("wall", wall), role="scene", carried_mask=True)])
        for kind in ("png", "psd", "ora", "parts"):
            with self.subTest(kind=kind):
                export_layerset(layers, self.tmp / kind, formats=[kind])
                self.assertEqual(json.loads((self.tmp / kind / "export.json").read_text())["unassigned_pieces"], report["unassigned"])

    def test_join_recipe_of_a_tree_from_another_picture_is_not_used(self):
        mask = np.ones((12, 33), bool)
        Image.fromarray(_plate(mask)).save(self.tmp / "a.png")
        layer_tree.save(_meta([dict(name="cloth", role="object")], 33, 12, recipe={"engine": "other"}, source_sha256="0" * 64), self.tmp)
        found = layer_discover.save_elements([_row("cloth", mask, order=0)], self.tmp, size=(33, 12), source="a.png", extra={"tree": "tree.json"})
        layers = layerset.load(layer_steps.run_order({"input": "a.png", "elements": found.name}, self.tmp / "out", self.tmp.joinpath))
        self.assertIsNone(layers.source.get("recipe"))
        self.assertNotIn("recipe", layers.tree)
        self.assertTrue(any("another picture" in note for note in layers.source["notes"]))


if __name__ == "__main__":
    unittest.main()
