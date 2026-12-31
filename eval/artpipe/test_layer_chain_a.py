"""Part A tests for the layer chain."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest
from unittest import mock

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tools/artpipe"))

import layer_cleanup
import layer_discover
import layer_move
import layer_steps
import layer_work
import layerset
from capabilities.layerexport import run as layerexport_run
from capabilities.layerfind import run as layerfind_run
from capabilities.layerorder import run as layerorder_run


def _make_scene_picture(w=120, h=90):
    """Simple synthetic scene: sky top half, ground bottom half, crate & person in front."""
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    rgb[:45, :] = (130, 185, 235)   # sky
    rgb[45:, :] = (95, 130, 75)     # ground
    rgb[30:75, 20:55] = (45, 70, 130)    # person_coat
    rgb[75:84, 24:50] = (55, 40, 30)     # person_shoes
    rgb[50:82, 70:105] = (180, 125, 65)  # crate
    return rgb


def _fake_propose_output(w=120, h=90, *, include_shadow_reflection=False):
    sky = np.zeros((h, w), bool)
    sky[:45, :] = True
    ground = np.zeros((h, w), bool)
    ground[45:, :] = True
    coat = np.zeros((h, w), bool)
    coat[30:75, 20:55] = True
    shoes = np.zeros((h, w), bool)
    shoes[75:84, 24:50] = True
    crate = np.zeros((h, w), bool)
    crate[50:82, 70:105] = True

    # Disjoint ownership partition (100% of canvas covered, just like layer_discover.propose)
    sky = sky & ~coat
    ground = ground & ~coat & ~shoes & ~crate

    def _row(name, role, mask, say, word, *, parent=None, of=None, on=None, depth_rng=(0.2, 0.3), soft_val=0.6):
        ys, xs = np.nonzero(mask)
        box = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
        # Note soft_val=0.6 inside mask triggers sharp(0.6)=0.75 < 1.0 in layer_build, exposing rim bugs!
        soft = np.where(mask, soft_val, 0.0).astype(np.float32)
        r = {
            "name": name, "role": role, "mask": mask, "soft": soft, "whole": mask,
            "box": box, "area": int(mask.sum()), "score": 0.9, "source": "caller",
            "say": say, "word": word, "depth": list(depth_rng), "stratum": "none",
        }
        if parent:
            r["parent"] = parent
        if of:
            r["of"] = of
        if on:
            r["on"] = on
        return r

    rows = [
        _row("sky", "scene", sky, "clear blue sky at the top", "sky", depth_rng=(0.05, 0.1)),
        _row("ground", "scene", ground, "green grass ground at the bottom", "ground", depth_rng=(0.15, 0.25)),
        _row("person_shoes", "object", shoes, "brown leather shoes on the ground", "shoes", parent="person_group", depth_rng=(0.55, 0.6)),
        _row("person_coat", "object", coat, "navy winter coat worn by adult", "coat", parent="person_group", depth_rng=(0.6, 0.7)),
        _row("crate", "object", crate, "wooden fruit crate on the right", "crate", depth_rng=(0.7, 0.8)),
    ]
    parts = [
        {"name": "person_group", "role": "character", "parent": None, "depth": [0.55, 0.7], "over": ["ground", "sky"]},
    ]
    for r in rows:
        parts.append({
            "name": r["name"], "role": r["role"], "parent": r.get("parent"),
            "say": r["say"], "word": r["word"], "box": r["box"], "area": r["area"],
            "depth": r["depth"], "over": ["ground", "sky"] if r["role"] != "scene" else [],
        })

    if include_shadow_reflection:
        sh_mask = np.zeros((h, w), bool)
        sh_mask[78:86, 62:96] = True
        rf_mask = np.zeros((h, w), bool)
        rf_mask[60:72, 10:35] = True
        sh_row = _row("shadow_of_crate", "shadow", sh_mask, "cast shadow of crate on ground", "shadow",
                      of="crate", on="ground", depth_rng=(0.16, 0.2), soft_val=0.85)
        rf_row = _row("reflection_of_crate", "reflection", rf_mask, "reflection of crate on ground puddle", "reflection",
                      of="crate", on="ground", depth_rng=(0.16, 0.2), soft_val=0.85)
        rows.extend([sh_row, rf_row])
        parts.append({
            "name": "shadow_of_crate", "role": "shadow", "parent": None, "of": "crate", "on": "ground",
            "say": sh_row["say"], "word": "shadow", "box": sh_row["box"], "area": sh_row["area"], "depth": sh_row["depth"], "over": [],
        })
        parts.append({
            "name": "reflection_of_crate", "role": "reflection", "parent": None, "of": "crate", "on": "ground",
            "say": rf_row["say"], "word": "reflection", "box": rf_row["box"], "area": rf_row["area"], "depth": rf_row["depth"], "over": [],
        })

    tree = {
        "schema": "artpipe.parttree/1",
        "width": w, "height": h,
        "parts": parts,
        "orders": [
            {"front": "person_coat", "behind": "sky", "at": [20, 30, 55, 45], "by": "depth", "sure": 0.99},
            {"front": "person_coat", "behind": "ground", "at": [20, 45, 55, 75], "by": "depth", "sure": 0.99},
            {"front": "crate", "behind": "ground", "at": [70, 50, 105, 82], "by": "depth", "sure": 0.99},
        ],
        "questions": [],
        "words": [],
        "round": ["crate", "person_coat"],
    }
    return rows, tree


class TestLayerChainPartA(unittest.TestCase):
    def setUp(self):
        import tempfile
        self._td = tempfile.TemporaryDirectory()
        self.tmp = Path(self._td.name)

    def tearDown(self):
        self._td.cleanup()

    def _run_find_and_order(self, *, include_shadow_reflection=False, fake_recipe=None, fake_depth=None):
        rgb = _make_scene_picture()
        if include_shadow_reflection:
            # Make shadow area visibly darker on ground so layer_shadow sees a real cast shadow
            rgb[78:86, 62:96] = (45, 65, 35)
        pic = self.tmp / "pic.png"
        Image.fromarray(rgb).save(pic)
        rows, tree = _fake_propose_output(include_shadow_reflection=include_shadow_reflection)
        depth_arr = np.linspace(0.05, 0.95, 90, dtype=np.float32)[:, None].repeat(120, axis=1) if fake_depth is None else fake_depth
        depth_calls = []

        def fake_depth_est(paths, **kw):
            depth_calls.append(list(paths))
            return [depth_arr.copy() for _ in paths]

        propose_kw = {}
        def fake_propose(picture, **kw):
            propose_kw.update(kw)
            return rows, tree

        find_dir = self.tmp / "01_find"
        find_dir.mkdir()
        order_dir = self.tmp / "02_order"
        order_dir.mkdir()
        with mock.patch("layer_discover.propose", side_effect=fake_propose), \
             mock.patch("layer_depth.estimate", side_effect=fake_depth_est), \
             mock.patch("source_recipe.from_image", return_value=fake_recipe):
            elem_path = layerfind_run.run({"kind": "layerfind", "input": str(pic)}, find_dir, lambda p: Path(p), None)
            ls_path = layerorder_run.run(
                {"kind": "layerorder", "input": str(pic), "elements": str(elem_path)},
                order_dir, lambda p: Path(p), None,
            )
        return rgb, pic, elem_path, ls_path, depth_calls, propose_kw

    def test_a1_scene_role_tree_order_and_raw_export_move(self):
        rgb, pic, elem_path, ls_path, _, _ = self._run_find_and_order()
        el_doc = json.loads(elem_path.read_text(encoding="utf-8"))
        from capabilities.layerfind import plan as lf_plan
        self.assertTrue(lf_plan.outputs({})["questions"].get("optional"), "questions dir must be optional when questions == []")
        roles_by_name = {e["name"]: e["role"] for e in el_doc["elements"]}
        self.assertEqual(roles_by_name["sky"], "scene")
        self.assertEqual(roles_by_name["ground"], "scene")

        ls = layerset.load(ls_path)
        self.assertIsNotNone(ls.tree)
        part_by = {p["name"]: p for p in ls.tree["parts"]}
        # Group parent preserved, no dangling parent refs
        self.assertIn("person_group", part_by)
        self.assertEqual(part_by["person_coat"]["parent"], "person_group")
        self.assertEqual(part_by["sky"]["role"], "scene")
        self.assertEqual(part_by["person_coat"]["say"], "navy winter coat worn by adult")
        self.assertTrue(ls.tree.get("orders"), "finder orders must survive layerorder")

        # Finder back-to-front order preserved: scenes behind foreground objects
        names = [la.name for la in ls.ordered()]
        self.assertLess(names.index("sky"), names.index("person_coat"))
        self.assertLess(names.index("ground"), names.index("crate"))

        # Raw layerexport works with zero validation errors
        exp_dir = self.tmp / "03_export"
        layerexport_run.run(
            {"kind": "layerexport", "layerset": str(ls_path), "formats": ["png", "psd", "ora", "parts"], "verify": False},
            exp_dir, lambda p: Path(p), None,
        )
        exp_doc = json.loads((exp_dir / "export.json").read_text(encoding="utf-8"))
        self.assertEqual(exp_doc.get("validate"), [])

        # Raw layer_move.Stack works without KeyError and keeps exact rest
        rgba = np.dstack([rgb, np.full(rgb.shape[:2], 255, np.uint8)])
        st = layer_move.Stack(ls, tree=ls.tree, source=rgba)
        moved = st.stack({}, (0, 0, ls.width, ls.height), shift={st.top("crate"): (8, -4)})
        self.assertEqual(moved.shape, (90, 120, 4))
        rest = layer_cleanup.rest_error(ls, rgb)
        self.assertLessEqual(rest["max"], 1)

    def test_a2_shadows_and_reflections_stay_as_layers(self):
        rgb, pic, elem_path, ls_path, _, _ = self._run_find_and_order(include_shadow_reflection=True)
        ls = layerset.load(ls_path)
        names = ls.names()
        self.assertIn("shadow_of_crate", names, "cast shadow must stay as a layer")
        self.assertIn("reflection_of_crate", names, "reflection must stay as a layer")
        self.assertEqual(ls.get("shadow_of_crate").role, "shadow")
        part_by = {p["name"]: p for p in ls.tree["parts"]}
        self.assertEqual(part_by["shadow_of_crate"]["role"], "shadow")
        self.assertEqual(part_by["shadow_of_crate"]["of"], "crate")
        self.assertEqual(part_by["reflection_of_crate"]["role"], "reflection")
        self.assertEqual(part_by["reflection_of_crate"]["of"], "crate")
        rest = layer_cleanup.rest_error(ls, rgb)
        self.assertLessEqual(rest["max"], 1, f"shadow/reflection assembly broke rest composite: {rest}")

        # An unmeasurable shadow (identical colour to ground) must NOT produce a blank white layer;
        # it stays in its ground and is noted with its place.
        rows_flat, tree_flat = _fake_propose_output(include_shadow_reflection=True)
        rows_flat = [{k: v for k, v in r.items() if k not in ("soft", "whole")} for r in rows_flat]
        rgb_flat = _make_scene_picture()  # no darkening in shadow region
        ls_flat, rep_flat = layer_steps.order(rgb_flat, rows_flat, depth=False, name="flat_sh", tree=tree_flat)
        self.assertNotIn("shadow_of_crate", ls_flat.names(), "unmeasurable shadow must not create a blank white layer")
        self.assertTrue(any("shadow_of_crate" in n and "ground" in n for n in ls_flat.source.get("notes", ())),
                        f"unseparated shadow note missing: {ls_flat.source}")
        self.assertTrue(rep_flat.get("unseparated_shadows"))

    def test_a3_no_rim_background_but_whole_unnamed_background_kept(self):
        # Full-canvas finder partition: NO synthetic rim "background" layer!
        rgb, pic, elem_path, ls_path, _, _ = self._run_find_and_order()
        ls = layerset.load(ls_path)
        self.assertNotIn("background", ls.names(), "must not create a synthetic rim background layer when named surfaces cover the canvas")
        rest = layer_cleanup.rest_error(ls, rgb)
        self.assertLessEqual(rest["max"], 1)

        # True horizon rim (colour between sky and ground across rows 44..45) gets absorbed into neighbour AND noted with its place!
        h, w = rgb.shape[:2]
        horizon_rgb = np.zeros((h, w, 3), dtype=np.uint8)
        horizon_rgb[:44, :] = (130, 185, 235)
        horizon_rgb[44:46, :] = (112, 157, 155)  # exact midpoint colour between sky and ground
        horizon_rgb[46:, :] = (95, 130, 75)
        top = np.zeros((h, w), np.float32); top[:44, :] = 1.0
        bot = np.zeros((h, w), np.float32); bot[46:, :] = 1.0  # leaves a 2px rim across rows 44..45
        ls_crack, rep_crack = layer_steps.order(
            horizon_rgb,
            [{"name": "sky", "role": "scene", "mask": top, "order": 0},
             {"name": "ground", "role": "scene", "mask": bot, "order": 1}],
            depth=False, name="crack",
        )
        self.assertNotIn("background", ls_crack.names(), "between-colour rim must be absorbed into touching surface")
        self.assertNotIn("unassigned", ls_crack.names(), "between-colour rim must go to neighbour, not unassigned")
        self.assertTrue(ls_crack.source.get("absorbed_seams"), "absorbed rim must be recorded with place")
        self.assertEqual(ls_crack.source["absorbed_seams"][0]["at"][1], 44)
        self.assertEqual(ls_crack.source["absorbed_seams"][0]["at"][3], 46)
        self.assertLessEqual(layer_cleanup.rest_error(ls_crack, horizon_rgb)["max"], 1)

        # Partial foreground-only input: a real unnamed surface exists -> whole "background" IS created
        h, w = rgb.shape[:2]
        crate_m = np.zeros((h, w), np.float32)
        crate_m[50:82, 70:105] = 1.0
        rows_partial = [{"name": "crate", "role": "element", "mask": crate_m, "score": 0.9, "box": [70, 50, 105, 82]}]
        ls_partial, _ = layer_steps.order(rgb, rows_partial, depth=False, name="partial")
        self.assertIn("background", ls_partial.names(), "whole unnamed surface must produce a background layer")
        self.assertGreater(int((ls_partial.get("background").alpha > 127).sum()), 5000)
        self.assertLessEqual(layer_cleanup.rest_error(ls_partial, rgb)["max"], 1)

    def test_a4_stable_ids_through_find_order_split_group_export(self):
        rgb, pic, elem_path, ls_path, _, _ = self._run_find_and_order()
        find_doc = json.loads((elem_path.parent / "find.json").read_text(encoding="utf-8"))
        el_doc = json.loads(elem_path.read_text(encoding="utf-8"))
        ls_doc = json.loads(ls_path.read_text(encoding="utf-8"))

        # Every element has a stable id matching find.json, elements.json, tree.json, layerset.json
        el_ids = {e["name"]: e.get("id") for e in el_doc["elements"]}
        self.assertTrue(all(el_ids.values()), f"missing ids in elements.json: {el_ids}")
        self.assertEqual(len(set(el_ids.values())), len(el_ids), "ids must be unique")
        ls = layerset.load(ls_path)
        ls_ids = {la.name: la.id for la in ls.ordered()}
        for name, lid in el_ids.items():
            self.assertEqual(ls_ids[name], lid, f"id changed after layerorder for {name}")
        self.assertEqual({row["name"]: row.get("id") for row in ls_doc["layers"]}, ls_ids)
        self.assertIn("ids", find_doc)
        for name, lid in el_ids.items():
            self.assertEqual(find_doc["ids"][lid], name)

        # Split crate into two pieces via layer_work.swap: untouched layers keep exact IDs, children get derived unique IDs
        crate_la = ls.get("crate")
        sub = layerset.LayerSet(ls.width, ls.height)
        top_rgba = crate_la.rgba.copy()
        top_rgba[66:, :, 3] = 0
        bot_rgba = crate_la.rgba.copy()
        bot_rgba[:66, :, 3] = 0
        sub.add("crate_top", top_rgba, role="part")
        sub.add("crate_bot", bot_rgba, role="part")
        swapped, new_names, _ = layer_work.swap(ls, "crate", sub)
        self.assertEqual(swapped.get("sky").id, el_ids["sky"])
        self.assertEqual(swapped.get("person_coat").id, el_ids["person_coat"])
        child_ids = [swapped.get(n).id for n in new_names]
        self.assertTrue(all(cid and cid.startswith(el_ids["crate"] + ".") for cid in child_ids),
                        f"split children must carry derived stable ids from {el_ids['crate']}, got {child_ids}")
        self.assertEqual(len(set(child_ids)), 2)

        # Group/join person_coat + person_shoes -> surviving layer keeps its original id
        joined = layer_work.join(swapped, "person_coat", ["person_shoes"])
        self.assertEqual(joined.get("person_coat").id, el_ids["person_coat"])

        # Export carries the exact same stable ids into parts.json
        exp_in = self.tmp / "exp_in"
        joined.save(exp_in)
        exp_out = self.tmp / "exp_out"
        layerexport_run.run(
            {"kind": "layerexport", "layerset": str(exp_in / "layerset.json"), "formats": ["parts"], "verify": False},
            exp_out, lambda p: Path(p), None,
        )
        parts_doc = json.loads((exp_out / "parts_export/parts.json").read_text(encoding="utf-8"))
        parts_ids = {p["name"]: p.get("id") for p in parts_doc["parts"]}
        self.assertEqual(parts_ids["sky"], el_ids["sky"])
        self.assertEqual(parts_ids["person_coat"], el_ids["person_coat"])
        for n in new_names:
            self.assertEqual(parts_ids[n], swapped.get(n).id)

    def test_a5_words_recipe_and_depth_kept_once_and_reused(self):
        fake_recipe = {"family": "sdxl", "engine": "sdxl", "checkpoint": "juggernaut.safetensors", "facts": {"source": "png"}}
        rgb, pic, elem_path, ls_path, depth_calls, propose_kw = self._run_find_and_order(fake_recipe=fake_recipe)
        # Depth computed ONCE in layerfind and passed into propose
        self.assertIsNotNone(propose_kw.get("depth"), "layerfind must pass precomputed depth into propose")
        self.assertEqual(len(depth_calls), 1, f"depth should be computed once, got {len(depth_calls)}")

        ls = layerset.load(ls_path)
        # Depth map carried on LayerSet through save/load
        self.assertIsNotNone(ls.depth, "LayerSet must carry the saved depth map")
        self.assertEqual(ls.depth.shape, (90, 120))
        # Recipe carried on LayerSet.source
        self.assertEqual(ls.source.get("recipe"), fake_recipe)

        # Calling layer_work with say=None and depth=None reuses tree say and ls.depth without calling layer_depth.estimate again!
        captured = {}
        def fake_gaps_exact(rgb_in, rows_in, owner_in, deep_in, **kw):
            captured["depth_shape"] = deep_in.shape
            return owner_in, None, [{} for _ in rows_in]

        with mock.patch("layer_depth.estimate", side_effect=AssertionError("depth must NOT be recomputed in layerwork!")), \
             mock.patch("layer_gaps.exact", side_effect=fake_gaps_exact):
            try:
                layer_work.run(ls, rgb, "gaps", "crate", dest=self.tmp / "w_gaps")
            except layer_work.Refused:
                pass
        self.assertEqual(captured.get("depth_shape"), (90, 120))

        # layer_work defaults say from tree.json when caller omits say
        captured_say = {}
        def fake_whole(among, seen, thing, tree_in, **kw):
            captured_say["say"] = thing.get("say")
            return {"accepted": False, "reason": "stop"}
        with mock.patch("layer_rounds.whole_thing", side_effect=fake_whole):
            try:
                layer_work.run(ls, rgb, "whole", "crate", dest=self.tmp / "w_whole")
            except layer_work.Refused:
                pass
        self.assertEqual(captured_say.get("say"), "wooden fruit crate on the right")

        # layer_steps.own_recipe reuses saved recipe without re-parsing source_recipe.from_image
        with mock.patch("source_recipe.from_image", side_effect=AssertionError("recipe must NOT be re-parsed when carried on layerset!")):
            got_recipe, _ = layer_steps.own_recipe({"engine": "source"}, "engine", pic, lambda p: Path(p), layers=ls)
        self.assertEqual(got_recipe, fake_recipe)


if __name__ == "__main__":
    unittest.main()
