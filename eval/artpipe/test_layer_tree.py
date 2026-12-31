"""Tests for `layer_tree`: load, save, problems (including reviewer broken cases) and apply."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import layer_tree  # noqa: E402
import layerset  # noqa: E402


def _rect_mask(h, w, box):
    m = np.zeros((h, w), dtype=np.float32)
    x0, y0, x1, y1 = box
    m[y0:y1, x0:x1] = 1.0
    return m


def _simple_tree():
    return {
        "schema": layer_tree.SCHEMA,
        "width": 100,
        "height": 80,
        "camera": {"focal_px": 120.0, "by": "caller"},
        "picture": [0, 0, 100, 80],
        "parts": [
            {"name": "bg", "role": "scene", "parent": None, "depth": [0.1, 0.2], "box": [0, 0, 100, 80]},
            {"name": "rock_1", "role": "object", "parent": None, "depth": [0.4, 0.5], "box": [10, 20, 30, 40]},
            {"name": "rock_2", "role": "object", "parent": None, "depth": [0.45, 0.55], "box": [32, 20, 50, 40]},
            {"name": "moss", "role": "object", "parent": "rock_2", "depth": [0.56, 0.6], "box": [34, 22, 42, 30]},
            {"name": "trees", "role": "object", "parent": None, "depth": [0.6, 0.7], "box": [55, 10, 95, 70]},
            {"name": "house", "role": "object", "parent": None, "depth": [0.3, 0.4], "box": [5, 10, 45, 70]},
        ],
        "orders": [{"front": "trees", "behind": "house", "at": [55, 10, 95, 70], "by": "depth", "sure": 0.9}],
        "questions": [],
    }


def _simple_rows():
    m_trees = _rect_mask(80, 100, (55, 10, 70, 60)) + _rect_mask(80, 100, (78, 10, 95, 65))
    return [
        {"name": "bg", "role": "background", "mask": _rect_mask(80, 100, (0, 0, 100, 80))},
        {"name": "rock_1", "role": "element", "mask": _rect_mask(80, 100, (10, 20, 30, 40))},
        {"name": "rock_2", "role": "element", "mask": _rect_mask(80, 100, (32, 20, 50, 40))},
        {"name": "moss", "role": "part", "parent": "rock_2", "mask": _rect_mask(80, 100, (34, 22, 42, 30))},
        {"name": "trees", "role": "element", "mask": m_trees},
        {"name": "house", "role": "element", "mask": _rect_mask(80, 100, (5, 10, 45, 70))},
    ]


class TreeFileTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_save_and_load_round_trip(self):
        tree = _simple_tree()
        p = layer_tree.save(tree, self.tmp / "out")
        self.assertEqual(p.name, "tree.json")
        self.assertEqual(layer_tree.load(p), tree)
        self.assertEqual(layer_tree.load(self.tmp / "out"), tree)
        p2 = layer_tree.save(tree, self.tmp / "custom.json")
        self.assertEqual(layer_tree.load(p2), tree)

    def test_old_partsplit_tree_validates(self):
        old = {
            "schema": "artpipe.parttree/1", "width": 64, "height": 64, "figure": "hero",
            "parts": [
                {"name": "hero", "parent": None, "joint": None, "stratum": None, "stratum_of": None,
                 "moves": ["hero", "hero_hair_back", "hero_hair_front"], "box": [10, 5, 50, 60], "area": 1200},
                {"name": "hero_hair_back", "parent": "hero", "joint": {"x": 30, "y": 15}, "stratum": "back",
                 "stratum_of": "hero_hair", "moves": ["hero_hair_back"], "box": [12, 5, 48, 30], "area": 300},
                {"name": "hero_hair_front", "parent": "hero", "joint": {"x": 30, "y": 15}, "stratum": "front",
                 "stratum_of": "hero_hair", "moves": ["hero_hair_front"], "box": [15, 5, 45, 22], "area": 200},
            ],
            "pivots": {"hero_hair_front": {"x": 30, "y": 15, "source": "part_own", "parent": "hero"}},
            "points": {}, "report": {},
        }
        self.assertEqual(layer_tree.problems(old), [])


class TreeProblemsTests(unittest.TestCase):
    def test_tree_with_circle_is_refused(self):
        # 3-node cycle
        t = _simple_tree()
        t["parts"] = [
            {"name": "a", "parent": "c"},
            {"name": "b", "parent": "a"},
            {"name": "c", "parent": "b"},
        ]
        t["orders"] = []
        probs = layer_tree.problems(t)
        self.assertTrue(any("cycle" in p for p in probs), probs)

        # Self-parent
        t2 = {"schema": layer_tree.SCHEMA, "parts": [{"name": "a", "parent": "a"}]}
        probs2 = layer_tree.problems(t2)
        self.assertTrue(any("own parent" in p for p in probs2), probs2)

    def test_duplicate_name_is_refused(self):
        t = _simple_tree()
        t["parts"].append({"name": "rock_1", "role": "object", "parent": None})
        probs = layer_tree.problems(t)
        self.assertTrue(any("rock_1" in p and "more than once" in p for p in probs), probs)

    def test_hinge_seen_from_behind_without_back_face_is_refused(self):
        # Door flat at z=4, range [-20, 120] turns past edge-on (~90 deg) without faces.back.
        t = {
            "schema": layer_tree.SCHEMA, "width": 200, "height": 200,
            "camera": {"focal_px": 200.0, "by": "caller"},
            "parts": [{
                "name": "door", "role": "object", "parent": None,
                "motion": {"kind": "hinge", "range": [-20, 120],
                           "plane": [[80, 50], [80, 150], [130, 150], [130, 50]], "size": [1.0, 0.5]},
            }],
        }
        probs = layer_tree.problems(t, ["door"])
        self.assertTrue(any("seen from behind" in p and "back face" in p for p in probs), probs)

        # Adding faces.back clears the problem, and so does asking before there are layers.
        t["parts"][0]["faces"] = {"back": "door_back", "thick": 3}
        self.assertEqual(layer_tree.problems(t, ["door", "door_back"]), [])
        t["parts"][0].pop("faces")
        self.assertEqual(layer_tree.problems(t), [])

    def test_bad_fields_and_rectangles_are_refused(self):
        t = _simple_tree()
        t["picture"] = [10, 10, 5, 20]  # x0 >= x1
        t["parts"][1]["role"] = "wizard"
        t["parts"][1]["side"] = "left"  # must be 'l' or 'r'
        t["parts"][1]["depth"] = [0.8, 0.2]  # far > near
        t["parts"][1]["box"] = [30, 20, 10, 40]  # x0 >= x1
        t["parts"][1]["motion"] = {"kind": "turn", "range": [10, 30]}  # missing 0 and missing joint
        t["orders"][0]["at"] = [50, 50, 50, 60]  # degenerate rect
        probs = " | ".join(layer_tree.problems(t))
        for expected in ("picture", "role 'wizard'", "side 'left'", "0 <= far <= near <= 1",
                         "box must be", "must include 0", "needs a valid joint", "orders[0].at"):
            self.assertIn(expected, probs)

    def test_cross_layer_checks(self):
        t = {
            "schema": layer_tree.SCHEMA, "width": 16, "height": 16,
            "parts": [
                {"name": "bg", "role": "scene", "parent": None},
                {"name": "door", "role": "object", "parent": None, "faces": {"back": "door_back"}},
            ],
        }
        ls = layerset.LayerSet(16, 16)
        px = np.full((16, 16, 4), 200, dtype=np.uint8)
        ls.add("bg", px, role="background")
        ls.add("door", px)
        ls.add("door_back", px, visible=True)   # wrong: face must be visible=False
        ls.add("stray", px)                     # wrong: no row in tree
        ls.add("ghost", px, visible=False)      # wrong: hidden layer not in any faces
        probs = " | ".join(layer_tree.problems(t, ls))
        self.assertIn("face layer 'door_back' of part 'door' must have visible=False", probs)
        self.assertIn("layer 'stray' has no row in the tree", probs)
        self.assertIn("hidden layer 'ghost' does not belong to any part's faces", probs)


class TreeApplyTests(unittest.TestCase):
    def test_plan_rejects_each_malformed_verb(self):
        from capabilities.layerise import plan

        changes = [
            {"add": "lamp", "box": [10, 10, 1, 1]},
            {"join": ["rock"]},
            {"split": "trees", "into": ["oak", "oak"]},
            {"drop": []},
            {"set": "door"},
            {"front": ["oak", "oak"]},
        ]
        for change in changes:
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, next(iter(change))):
                plan.validate({"kind": "layerise", "input": "picture.png", "fill": "cpu", "changes": [change]})

    def test_round_changes_rejects_single_component_split_without_masks(self):
        import layer_steps

        tree = _simple_tree()
        rows = _simple_rows()
        # house is a single connected rectangle, so splitting without masks cannot auto-split
        with self.assertRaisesRegex(ValueError, "has no mask"):
            layer_steps.apply_round_changes(tree, rows, [{"split": "house", "into": ["h1", "h2"]}], lambda p: None)

    def test_all_six_verbs_in_design_format(self):
        tree = _simple_tree()
        rows = _simple_rows()
        tree_orig = copy.deepcopy(tree)
        lamp_mask = _rect_mask(80, 100, (2, 10, 8, 60))
        changes = [
            {"add": "lamp", "say": "street lamp", "box": [2, 10, 8, 60], "mask": lamp_mask},
            {"join": ["rock_1", "rock_2"], "name": "rock"},
            {"split": "trees", "into": ["oak", "birch"], "points": [[62, 35], [86, 35]]},
            {"set": "rock", "parent": "house"},
            {"drop": "rock"},
            {"front": ["oak", "house"], "at": [55, 10, 70, 60]},
        ]
        t2, r2, told = layer_tree.apply(tree, rows, changes)
        # Inputs were not mutated.
        self.assertEqual(tree, tree_orig)
        self.assertEqual(layer_tree.problems(t2), [])
        by_name = layer_tree.row_map(t2)
        self.assertIn("lamp", by_name)
        self.assertIn("oak", by_name)
        self.assertIn("birch", by_name)
        self.assertNotIn("rock_1", by_name)
        self.assertNotIn("rock_2", by_name)
        self.assertNotIn("rock", by_name)
        # moss was on rock_2 -> passed to rock on join -> passed to house (rock's carrier) on drop!
        self.assertEqual(by_name["moss"]["parent"], "house")
        self.assertTrue(any("carrier of 'moss' passed from 'rock_2' to 'rock'" in s for s in told), told)
        self.assertTrue(any("carrier of 'moss' passed from 'rock' to 'house'" in s for s in told), told)
        # Split separated the two connected components of trees into oak and birch!
        r_map = {r["name"]: r for r in r2}
        self.assertIn("oak", r_map)
        self.assertIn("birch", r_map)
        self.assertIn("lamp", r_map)
        self.assertTrue(any(o["front"] == "oak" and o["behind"] == "house" for o in t2["orders"]))

    def test_bad_entry_refuses_whole_list_without_mutation(self):
        tree = _simple_tree()
        rows = _simple_rows()
        snap = copy.deepcopy(tree)
        # First change valid, second invalid (two verbs in one entry).
        with self.assertRaises(ValueError):
            layer_tree.apply(tree, rows, [
                {"add": "lamp", "say": "street lamp", "box": [2, 10, 8, 60]},
                {"add": "x", "drop": "rock_1"},
            ])
        self.assertEqual(tree, snap)

        # Duplicate add refused.
        with self.assertRaises(ValueError):
            layer_tree.apply(tree, rows, [{"add": "rock_1"}])
        self.assertEqual(tree, snap)

        # Invalid rectangle in front refused.
        with self.assertRaises(ValueError):
            layer_tree.apply(tree, rows, [{"front": ["rock_1", "house"], "at": [20, 20, 10, 30]}])
        self.assertEqual(tree, snap)

        # Changes that create a parent cycle or invalid role refuse the whole list.
        with self.assertRaisesRegex(ValueError, "cycle"):
            layer_tree.apply(tree, rows, [
                {"set": "rock_1", "parent": "rock_2"},
                {"set": "rock_2", "parent": "rock_1"},
            ])
        self.assertEqual(tree, snap)
        with self.assertRaisesRegex(ValueError, "role"):
            layer_tree.apply(tree, rows, [{"set": "rock_1", "role": "dragon"}])
        self.assertEqual(tree, snap)

    def test_the_callers_words_reach_the_painter(self):
        import layer_paint
        tree = {"schema": layer_tree.SCHEMA, "width": 40, "height": 40, "parts": [
            {"name": n, "word": w, "role": "object", "parent": None} for n, w in (("strip_1", "strip"), ("strip_2", None), ("wood", "wood"), ("door", None))]}
        out, _, _ = layer_tree.apply(tree, [], [
            {"join": ["strip_1", "strip_2"], "name": "hanging", "say": "The cream cloth wall hanging."},
            {"split": "wood", "into": [{"name": "oak", "say": "an old oak"}, {"name": "birch"}]},
            {"set": "door", "say": " ".join(["a very long description"] * 5)}])
        words = {p["name"]: p for p in out["parts"]}
        self.assertEqual([layer_paint.word_of(n, words) for n in ("hanging", "oak", "birch", "door")], ["cream cloth wall hanging", "old oak", "birch", "door"])
        out, _, _ = layer_tree.apply(tree, [], [{"join": ["strip_1", "strip_2"], "name": "net"}])
        self.assertEqual(layer_paint.word_of("net", {p["name"]: p for p in out["parts"]}), "net")


class TestReviewed(unittest.TestCase):
    """What the review of part A mended."""

    def test_unknown_fields_and_contradicting_orders_are_refused(self):
        tree = _simple_tree()
        for change in ({"set": "rock_1", "colour": "red"}, {"drop": "rock_1", "why": "x"}, {"set": None, "parts": []}):
            with self.assertRaisesRegex(ValueError, "unknown field"):
                layer_tree.apply(tree, [], [change])
        front, back = {"front": ["rock_1", "trees"]}, {"front": ["trees", "rock_1"], "at": [1, 1, 9, 9]}
        with self.assertRaisesRegex(ValueError, "contradicts"):
            layer_tree.apply(tree, [], [front, back])
        apart = [{**front, "at": [20, 1, 30, 9]}, back]
        self.assertEqual(len(layer_tree.apply(tree, [], apart)[0]["orders"]), len(tree.get("orders") or ()) + 2)

    def test_a_part_that_moves_with_another_keeps_that_carrier_in_a_cut_tree_and_a_rig(self):
        import layer_motion
        import registry

        layers = layerset.LayerSet(40, 30)
        for name, x0, x1 in (("ground", 0, 40), ("body", 4, 14), ("arm", 14, 30), ("cuff", 28, 32)):
            rgba = np.zeros((30, 40, 4), np.uint8)
            rgba[10:16, x0:x1] = 255
            layers.add(name, rgba, role="background" if name == "ground" else "element")
        layers.tree = {"schema": layer_tree.SCHEMA, "width": 40, "height": 30, "parts": [
            {"name": "ground", "role": "scene", "parent": None},
            {"name": "body", "role": "object", "parent": None},
            {"name": "arm", "role": "object", "parent": "body", "joint": {"x": 15, "y": 13}, "motion": {"kind": "turn", "range": [-20, 20]}},
            {"name": "cuff", "role": "object", "parent": "body", "moves_with": {"to": "arm", "why": "caller placement"}}]}
        lone = layer_motion.alone(layers.tree, ["cuff"])
        np.testing.assert_allclose(layer_motion.matrix(lone, "cuff", {}), np.eye(3))
        both = layer_motion.alone(layers.tree, ["arm", "cuff"])
        self.assertEqual(both["parts"][1]["moves_with"]["to"], "arm")
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder)
            path = layers.save(dest / "set")
            registry.run_module("cutoutrig").run({"kind": "cutoutrig", "id": "rig", "layerset": "set", "count": 2, "fps": 8,
                                                  "formats": ["png"], "play": {"arm": True}}, dest, lambda _: path, None)
            bones = json.loads((dest / "rig.json").read_text())["bones"]
        self.assertEqual(bones["cuff"]["parent"], "arm")
        self.assertEqual(bones["arm"]["parent"], "body")

    def test_moves_with_stays_in_sync_in_tree_and_raster_rows(self):
        link = {"to": "wrist", "why": "caller placement"}
        tree = {"schema": "artpipe.parttree/1", "parts": [
            {"name": "jacket", "role": "clothing"},
            {"name": "wrist", "role": "object", "parent": "jacket"},
            {"name": "seam", "role": "object", "moves_with": link},
        ]}
        self.assertEqual(layer_tree.problems(tree), [])
        bad_tree = copy.deepcopy(tree)
        bad_tree["parts"][2]["moves_with"] = {"to": "wrist", "why": "guess", "sure": 0.7}
        self.assertTrue(any("unknown keys" in p for p in layer_tree.problems(bad_tree)))
        rows = [{"name": "seam", "moves_with": link}]
        tree, rows, _ = layer_tree.apply(tree, rows, [{"set": "wrist", "name": "cuff"}])
        self.assertEqual(rows[0]["moves_with"]["to"], "cuff")
        self.assertEqual(rows[0]["moves_with"], layer_tree.row_map(tree)["seam"]["moves_with"])
        tree, rows, _ = layer_tree.apply(tree, rows, [{"drop": "cuff"}])
        self.assertEqual(rows[0]["moves_with"]["to"], "jacket")
        tree, rows, _ = layer_tree.apply(tree, rows, [{"drop": "jacket"}])
        self.assertNotIn("moves_with", rows[0])
        self.assertIsNone(layer_tree.row_map(tree)["seam"]["moves_with"])

    def test_a_dropped_or_renamed_part_leaves_no_name_behind(self):
        tree = _simple_tree()
        tree["parts"][2]["moves"] = ["moss"]
        tree["parts"][3]["of"] = "rock_2"
        tree["questions"] = [{"about": ["moss"], "ask": "one?"}, {"about": ["rock_2", "trees"], "ask": "front?"}]
        tree["pivots"] = {"moss": {"x": 1, "y": 1, "parent": "rock_2"}}
        dropped = layer_tree.apply(tree, [], [{"drop": "moss"}])[0]
        self.assertNotIn("moss", str(dropped))
        self.assertEqual(len(dropped["questions"]), 1)
        renamed = layer_tree.apply(tree, [], [{"set": "rock_2", "name": "boulder"}])[0]
        self.assertNotIn("rock_2", str(renamed))
        self.assertEqual(renamed["pivots"]["moss"]["parent"], "boulder")
        joined = layer_tree.apply(tree, [], [{"join": ["rock_2", "trees"], "name": "bank"}])[0]
        self.assertEqual([q["ask"] for q in joined["questions"]], ["one?"])      # the two are one now, so which is in front is no question
        tree["questions"] = [{"about": ["rock_2", "trees"], "why": why, "ask": why or "is the rock whole?"} for why in ("order", "one or two", "worn", None)]
        dropped = layer_tree.apply(tree, [], [{"drop": "trees"}])[0]
        self.assertEqual([(q["about"], q["ask"]) for q in dropped["questions"]], [(["rock_2"], "worn"), (["rock_2"], "is the rock whole?")])

    def test_names_that_cannot_lie_side_by_side(self):
        def told(*rows):
            return " ".join(layer_tree.problems({"schema": layer_tree.SCHEMA, "parts": list(rows)}))
        self.assertIn("legal file name", told({"name": "con"}))
        self.assertIn("only in case", told({"name": "Rock"}, {"name": "rock"}))
        self.assertIn("does not exist", told({"name": "arm", "of": "mill"}))
        self.assertIn("another part", told({"name": "cape_front"}, {"name": "x", "stratum": "front", "stratum_of": "cape"}))
        self.assertEqual("", told({"name": "hair_front", "stratum": "front", "stratum_of": "hair"}))

    def test_the_pace_of_a_motion_is_a_number_other_than_0(self):
        tree = _simple_tree()
        for seconds, bad in ((12, False), (-12, False), (0, True), ("fast", True)):
            tree["parts"][1]["joint"] = {"x": 20, "y": 30}
            tree["parts"][1]["motion"] = {"kind": "turn", "range": [-180, 180], "seconds": seconds}
            self.assertEqual(bad, any("seconds" in p for p in layer_tree.problems(tree)))

    def test_a_range_past_edge_on_comes_before_its_back(self):
        tree = _simple_tree()
        motion = {"kind": "hinge", "plane": [[20, 10], [20, 60], [40, 64], [40, 6]], "size": [50, 30], "range": [-10, 130]}
        tree = layer_tree.apply(tree, [], [{"set": "trees", "motion": motion}])[0]
        self.assertEqual([], layer_tree.problems(tree))
        self.assertIn("back face", " ".join(layer_tree.problems(tree, [p["name"] for p in tree["parts"]])))

    def test_light_and_shadow_plane_fields_validate(self):
        tree = _simple_tree()
        tree["light"] = {"dir": [-0.3, -1.0, -0.2], "by": "caller"}
        tree["parts"][0]["plane"] = [[0, 100], [200, 100], [200, 200], [0, 200]]
        tree["parts"][0]["size"] = [2.0, 2.0]
        base_name = tree["parts"][0]["name"]
        tree["parts"].append({"name": "tree_shadow", "role": "shadow", "of": "trees", "on": base_name, "parent": None})
        self.assertEqual([], layer_tree.problems(tree))
        # Zero-length light vector refused.
        bad = dict(tree, light={"dir": [0, 0, 0]})
        self.assertTrue(any("light.dir" in p for p in layer_tree.problems(bad)))
        # Unknown `on` target refused.
        bad2 = {**tree, "parts": [*tree["parts"][:-1], {"name": "tree_shadow", "role": "shadow", "of": "trees", "on": "nope"}]}
        self.assertTrue(any("'on'" in p for p in layer_tree.problems(bad2)))

    def test_bend_groups_check_binding_not_english_names(self):
        def mk(parent_name, **extra):
            return {
                "schema": layer_tree.SCHEMA, "width": 100, "height": 100,
                "parts": [
                    {"name": parent_name, "parent": None, **extra},
                    {"name": "p02", "parent": parent_name, "joint": {"x": 50, "y": 50},
                     "motion": {"kind": "turn", "range": [-30, 30]}},
                ],
                "bend_groups": [{"driver": "p02", "members": ["p02", parent_name],
                                 "pivot": [50, 50], "zone": [[50, 40], [50, 60]]}],
            }
        for nm in ("cuff", "stulpe", "p07"):
            self.assertEqual(layer_tree.problems(mk(nm)), [])
            probs = layer_tree.problems(mk(nm, binding="stiff"))
            self.assertTrue(any("rigid cover" in p for p in probs), (nm, probs))


if __name__ == "__main__":
    unittest.main()
