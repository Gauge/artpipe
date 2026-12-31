"""Parts of things that move as the caller says: a leaf in its frame, a boom that goes in beneath a cab, a hook on the boom."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "artpipe"))
import layer_move  # noqa: E402
import layer_things  # noqa: E402
import layerset  # noqa: E402

H, W = 240, 320
SKY, CAB, BOOM, INK, HOOK = (170, 210, 240), (220, 180, 30), (240, 200, 60), (10, 10, 10), (200, 60, 40)
yy, xx = np.mgrid[:H, :W]
BOOM_JOINT = {"name": "boom", "part_of": "cab", "joint": {"kind": "turn", "at": [100, 150], "range": [-15, 15], "front": "rest"}}
HOOK_JOINT = {"name": "hook", "part_of": "boom", "joint": {"kind": "swing", "at": [280, 145], "range": [-15, 15], "tied": {"to": "boom", "values": [[-15, 15], [0, 0], [15, -15]]}}}


def layer(mask, colour):
    out = np.zeros((H, W, 4), np.uint8)
    out[mask] = (*colour, 255)
    return out


def crane():
    """A boom of two bars that ends at the edge of the cab, as the picture shows it, and a hook on its tip."""
    layers = layerset.LayerSet(W, H)
    layers.add("sky", layer(np.ones((H, W), bool), SKY), id="L1", role="background")
    cab = (xx >= 60) & (xx < 120) & (yy >= 110) & (yy < 190)
    boom = np.zeros((H, W, 4), np.uint8)
    for y in (130, 160):
        bar = (xx >= 120) & (xx < 290) & (np.abs(yy - y) <= 5)
        boom[bar] = (*BOOM, 255)
        boom[bar & (np.abs(yy - y) >= 4)] = (*INK, 255)
    layers.add("cab", layer(cab, CAB), id="L2")
    layers.add("boom", boom, id="L3")
    layers.add("hook", layer((np.abs(xx - 280) < 4) & (yy >= 166) & (yy < 210), HOOK), id="L4")
    rows = [{"name": n, "role": "scene" if n == "sky" else "object", "parent": None, "over": [], "id": f"L{k}"} for k, n in enumerate(("sky", "cab", "boom", "hook"), 1)]
    tree = {"schema": "artpipe.parttree/1", "width": W, "height": H, "parts": rows, "orders": [{"front": "cab", "behind": "boom", "by": "outline"}]}
    layers.tree = tree
    return layers, tree, [{"name": r["name"], "mask": layers.get(r["name"]).rgba[..., 3] > 0} for r in rows]


class Said(unittest.TestCase):
    def test_material_is_carried_only_from_a_named_element(self):
        _, tree, rows = crane()
        material = "worn white painted metal shells with dark joints"
        layer_things.hang([{"name": "cab", "made_of": material}], rows, tree)
        self.assertEqual(tree["parts"][1]["made_of"], material)
        self.assertNotIn("made_of", tree["parts"][2])
        for invalid in (None, 7, " "):
            with self.assertRaisesRegex(ValueError, "made_of"):
                layer_things.check([{"name": "cab", "made_of": invalid}])

    def test_what_cannot_be_meant_is_refused(self):
        for joint, why in (({"kind": "axle", "range": [0, 1]}, "kind of turn"), ({"kind": "hinge", "range": [0, 40]}, "plane"),
                           ({"kind": "turn", "range": [0, 40]}, "joint"), ({"kind": "turn", "at": [3, 4], "range": [5, 40]}, "include 0")):
            with self.assertRaisesRegex(ValueError, why):
                layer_things.check([{"name": "leaf", "part_of": "frame", "joint": joint}])
        self.assertEqual(layer_things.check([{"name": "cloth", "carried_by": "man"}, "tree"]), {})

    def test_a_hinge_lies_on_the_first_side_and_a_wheel_turns_about_the_middle(self):
        plane = [[10, 0], [10, 100], [60, 90], [60, 10]]
        got = layer_things.check([{"name": n, "joint": {"kind": k, "plane": plane, "range": [-10, 10]}} for n, k in (("leaf", "hinge"), ("wheel", "turn"))])
        self.assertEqual((got["leaf"]["at"], got["wheel"]["at"]), ([10, 50], [35, 50]))

    def test_a_tied_joint_cannot_set_a_separate_pace_in_the_plan(self):
        hook = {**HOOK_JOINT, "joint": {**HOOK_JOINT["joint"], "seconds": 4}}
        with self.assertRaisesRegex(ValueError, "follows its driver's pace"):
            layer_things.check([hook])

    def test_a_part_leaves_before_its_carrier(self):
        _, tree, rows = crane()
        rows[2]["parent"] = "cab"
        self.assertEqual(layer_things.hang([BOOM_JOINT, HOOK_JOINT], rows, tree), [])
        self.assertIsNone(rows[2]["parent"])
        self.assertEqual({(o["front"], o["behind"]) for o in tree["orders"]}, {("boom", "cab"), ("hook", "boom")})
        self.assertIn("not found", layer_things.hang([{**BOOM_JOINT, "name": "jib"}], rows, tree)[0])

    def test_a_strand_hangs_where_its_line_begins(self):
        got = layer_things.check([{"name": "strand", "part_of": "head", "joint": {"kind": "bend", "line": [[5, 6], [5, 60]], "range": [-3, 3], "seconds": 6, "start": .3}}])["strand"]
        self.assertEqual((got["at"], got["motion"]["start"]), ([5, 6], .3))
        with self.assertRaisesRegex(ValueError, "start must be"):
            layer_things.check([{"name": "strand", "joint": {"kind": "bend", "line": [[5, 6], [5, 60]], "range": [-3, 3], "start": 2}}])

    def test_a_part_leaves_though_its_carrier_looks_like_a_person(self):
        import layer_rounds
        _, tree, rows = crane()
        cab, boom = tree["parts"][1], tree["parts"][2]
        cab.update(person=True, worn="open", parent="boom")     # a robot with its jaw, and the cloak that the finder hung on the head it carries
        boom.update(worn="open", parent="cab")
        rows[1]["parent"], rows[2]["parent"], rows[2]["worn"] = "boom", "cab", "open"
        self.assertEqual(layer_things.hang([BOOM_JOINT], rows, tree), [])
        self.assertIsNone(rows[1]["parent"])
        rounds = layer_rounds.plan(rows, tree)["rounds"]
        self.assertEqual([sum("boom" in r for r in rounds), sum("cab" in r for r in rounds)], [1, 1])
        self.assertLess(*(next(i for i, r in enumerate(rounds) if n in r) for n in ("boom", "cab")))

    def test_the_drawing_hears_what_lies_behind_a_part_and_not_what_lies_before_it(self):
        import layer_rounds
        for say, want in ((None, "the sky"), ("the bare quay, quite empty", "the bare quay, quite empty")):
            _, tree, rows = crane()
            layer_things.hang([{**BOOM_JOINT, **({"behind": say} if say else {})}], rows, tree)
            boom = rows[2]["mask"]
            got = layer_rounds._told(["boom"], [boom], rows[:2], tree, [0, 0, W, H])[0]
            self.assertEqual(got["behind"], want)
        with self.assertRaisesRegex(ValueError, "behind says in words"):
            layer_things.check([{"name": "boom", "behind": 3}])


    def test_a_joint_is_mended_after_the_look(self):
        _, tree, rows = crane()
        layer_things.hang([BOOM_JOINT], rows, tree)
        better = {"name": "boom", "joint": {**BOOM_JOINT["joint"], "at": [90, 145]}}
        self.assertTrue(layer_things.mended([better]))
        self.assertFalse(layer_things.mended([{**better, "say": "the boom"}]) or layer_things.mended([{"name": "boom"}]) or layer_things.mended(["boom"]))
        layer_things.hang_anew([better], tree)
        self.assertEqual([tree["parts"][2]["hangs"][k] for k in ("at", "on")], [[90, 145], "cab"])
        with self.assertRaisesRegex(ValueError, "no joint yet"):
            layer_things.hang_anew([HOOK_JOINT], tree)


class Between(unittest.TestCase):
    def test_a_strip_that_neither_leaf_nor_frame_has_goes_with_the_leaf(self):
        leaf, frame = layer((xx >= 60) & (xx < 180) & (yy >= 40), BOOM), layer((xx >= 183) & (xx < 220), CAB)
        picture = np.zeros((H, W, 3), np.uint8)
        picture[:] = HOOK
        got, gap = layer_things.between(leaf, frame, picture, yy > 150)
        self.assertTrue(gap[41:, 180:183].all())
        self.assertFalse(gap[:, 183:].any() or gap[:, :178].any() or gap[:36].any())
        self.assertEqual((tuple(got[100, 181, :3]), tuple(got[180, 181, :3])), (HOOK, BOOM))       # before it stands something: the leaf's own paint
        self.assertFalse(layer_things.between(leaf, layer(xx >= 230, CAB), picture, yy < 0)[1].any())


class Alone(unittest.TestCase):
    def test_nothing_of_a_part_stays_in_the_air_when_it_moves(self):
        import layer_cleanup
        import layer_move
        layers, tree, rows = crane()
        boom = layers.get("boom").rgba[..., 3] > 0
        urn = (xx >= 200) & (xx < 220) & (yy >= 120) & (yy < 190)
        layers.add("urn", layer(urn, INK), id="L5")
        tree["parts"].append({"name": "urn", "role": "object", "parent": None, "over": [], "id": "L5"})
        halo = (xx >= 196) & (xx < 224) & ~urn & boom
        layer_cleanup.rest_patch(layers, layers.get("urn"), halo, np.tile(np.uint8([[90, 0, 90]]), (int(halo.sum()), 1)))
        shade = layers.add("shade", layer((xx >= 150) & (xx < 180) & (yy >= 100) & (yy < 190), INK), z=9, id="L9", role="shadow")
        shade.rgba[..., 3] //= 2
        tree["parts"].append({"name": "shade", "role": "shadow", "of": "urn", "on": "sky", "parent": None, "over": [], "id": "L9"})
        before = np.asarray(layers.composite())
        layer_things.hang([BOOM_JOINT], rows, tree)
        with tempfile.TemporaryDirectory() as folder:
            layer_things.move(layers, tree, folder)
        np.testing.assert_array_equal(layers.composite(), before)
        self.assertLess(layers.get("shade").z, layers.get("boom").z)
        moved = layer_move.Stack(layers, tree=tree).stack({"boom": 15}, [0, 0, W, H])
        self.assertFalse((np.abs(moved[..., :3] * 255 - (90, 0, 90)).max(axis=2) < 9).any())

    def test_a_part_swings_over_a_correction_of_the_bare_ground(self):
        import layer_cleanup
        import layer_move
        layers, tree, rows = crane()
        spot = (xx >= 230) & (xx < 250) & (yy >= 60) & (yy < 120)
        layer_cleanup.rest_patch(layers, layers.get("cab"), spot, np.tile(np.uint8([[90, 0, 90]]), (int(spot.sum()), 1)), top=True)
        before = np.asarray(layers.composite())
        layer_things.hang([BOOM_JOINT], rows, tree)
        with tempfile.TemporaryDirectory() as folder:
            layer_things.move(layers, tree, folder)
        np.testing.assert_array_equal(layers.composite(), before)
        self.assertEqual(layers.validate(), [])
        shown = layer_move.Stack(layers, tree=tree).stack({"boom": -15}, [0, 0, W, H])[..., :3] * 255
        self.assertTrue((np.abs(shown[spot] - BOOM).max(axis=1) < 9).any())

    def test_a_leaf_is_not_made_past_its_free_edge(self):
        past = layer_things._past_free_edge((H, W), [[60, 40], [60, 200], [180, 200], [180, 40]])
        self.assertTrue(past[:, 182:].all() and not past[:, :180].any())


class Moved(unittest.TestCase):
    def moved(self, *elements):
        layers, tree, rows = crane()
        before = layers.composite()
        layer_things.hang(elements, rows, tree)
        with tempfile.TemporaryDirectory() as folder:
            got = layer_things.move(layers, tree, folder)
            self.assertTrue(all(of["turned"].is_file() for of in got.values() if of.get("turned")))
        np.testing.assert_array_equal(layers.composite(), before)       # at rest the picture is the picture
        self.assertEqual(layers.validate(), [])
        return layers, tree, got

    def test_the_boom_goes_on_beneath_the_cab(self):
        layers, tree, got = self.moved(BOOM_JOINT, HOOK_JOINT)
        self.assertLess(layers.get("boom").z, layers.get("cab").z)
        boom = layers.get("boom").rgba
        self.assertGreater(got["boom"]["made"], 100)
        self.assertEqual(tuple(boom[130, 114]), (*BOOM, 255))           # each bar runs on by itself, with its line at its edge
        self.assertLess(int(boom[125, 114, :3].max()), 60)
        self.assertEqual(boom[145, 114, 3], 0)                          # and nothing fills the gap between them
        stack = layer_move.Stack(layers, tree=tree)
        for turn in (-15, 15):
            shown = stack.stack({"boom": turn}, [0, 0, W, H])[..., :3] * 255
            # no sky between the bars and the cab
            angle = np.radians(turn)
            for y in (130, 160):
                x = 122 - 100
                at = 100 + x * np.cos(angle) - (y - 150) * np.sin(angle), 150 + x * np.sin(angle) + (y - 150) * np.cos(angle)
                if at[0] > 121:
                    self.assertLess(np.abs(shown[round(at[1]), 121] - SKY).max(), 256)
                    self.assertGreater(np.abs(shown[round(at[1]), round(at[0])] - SKY).max(), 60)

    def test_a_slanting_bar_runs_on_along_itself(self):
        slope = np.tan(np.radians(-35))
        off = np.abs(yy - (150 + (xx - 120) * slope)) * np.cos(np.radians(35))
        bar, wall = layer((xx >= 120) & (off <= 6), BOOM), layer((xx >= 40) & (xx < 120), CAB)
        out, made = layer_things.run_beneath(bar, wall, lambda points: np.full(len(points), 20.))
        ys, xs = np.nonzero(made & (xx < 116))
        self.assertGreater(len(ys), 100)
        self.assertLess(float(off[ys, xs].max()), 8)
        self.assertLess(120 - xs.min(), 30)

    def test_the_hook_hangs_on_the_boom_and_stays_upright(self):
        layers, tree, got = self.moved(HOOK_JOINT, BOOM_JOINT)
        row = next(p for p in tree["parts"] if p["name"] == "hook")
        self.assertEqual((row["parent"], got["hook"]["on"]), ("boom", "boom"))
        shown = layer_move.Stack(layers, tree=tree).stack({"boom": -15}, [0, 0, W, H])[..., :3] * 255
        red = np.argwhere(np.abs(shown - HOOK).max(axis=2) < 30)
        self.assertLess(np.ptp(red[:, 1]), 12)
        self.assertLess(red[:, 0].min(), 130)

    def test_a_saved_tie_can_repeat_its_drivers_pace(self):
        layers, tree, rows = crane()
        boom = {**BOOM_JOINT, "joint": {**BOOM_JOINT["joint"], "seconds": 4}}
        layer_things.hang([boom, HOOK_JOINT], rows, tree)
        hook = next(part for part in tree["parts"] if part["name"] == "hook")
        hook["hangs"]["motion"]["seconds"] = 4

        with tempfile.TemporaryDirectory() as folder:
            got = layer_things.move(layers, tree, folder)

        self.assertEqual(got["hook"]["on"], "boom")
        self.assertEqual(hook["motion"]["tied"], HOOK_JOINT["joint"]["tied"])
        self.assertNotIn("seconds", hook["motion"])

    def test_a_rope_keeps_both_its_ends(self):
        layers, tree, rows = crane()
        rope = np.zeros((H, W), bool)
        for t in np.linspace(0, 1, 800):                                # from a mast to the tip of the boom
            x, y = np.rint(np.array([90, 40]) + t * np.array([190, 90])).astype(int)
            rope[y:y + 3, x:x + 2] = True
        layers.add("stay", layer(rope, INK), id="L5")
        tree["parts"].append({"name": "stay", "role": "object", "parent": None, "over": [], "id": "L5"})
        rows.append({"name": "stay", "mask": rope})
        layer_things.hang([BOOM_JOINT, {"name": "stay", "joint": {"kind": "rope", "at": [90, 40], "to": [280, 130], "tied": {"to": "boom"}}}], rows, tree)
        with tempfile.TemporaryDirectory() as folder:
            got = layer_things.move(layers, tree, folder)
        self.assertNotIn("why", got["stay"])
        self.assertEqual(layers.validate(), [])
        import layer_motion
        for turn in (-15, -7, 0, 11, 15):
            stay, boom = (np.asarray(layer_motion.matrix(tree, n, layer_motion.tied_values(tree, {"boom": turn}))).reshape(3, 3) for n in ("stay", "boom"))
            np.testing.assert_allclose((stay @ [280, 130, 1])[:2], (boom @ [280, 130, 1])[:2], atol=.7)
            np.testing.assert_allclose((stay @ [90, 40, 1])[:2], [90, 40], atol=.1)

    def test_a_part_whose_carrier_stands_still_waits_for_it(self):
        layers, tree, rows = crane()
        layer_things.hang([BOOM_JOINT], rows, tree)
        layers.layers = [la for la in layers.layers if la.name != "cab"]
        tree["parts"] = [p for p in tree["parts"] if p["name"] != "cab"]
        with tempfile.TemporaryDirectory() as folder:
            got = layer_things.move(layers, tree, folder)
        self.assertIn("has not left", got["boom"]["why"])
        self.assertNotIn("made", got["boom"])

    def test_a_leaf_turns_on_its_hinge(self):
        leaf = {"name": "boom", "part_of": "cab", "joint": {"kind": "hinge", "plane": [[120, 125], [120, 165], [290, 165], [290, 125]], "range": [-40, 40], "front": "rest"}}
        layers, tree, got = self.moved(leaf)
        reach = np.flatnonzero(layers.get("boom").rgba[130, :, 3]).min()
        self.assertTrue(120 - layer_things.REBATE - 1 <= reach <= 120 - layer_things.REBATE + 1)       # its edge is its own: no more than the rebate
        self.assertNotIn("why", got["boom"])
        self.assertEqual(next(p for p in tree["parts"] if p["name"] == "boom")["motion"]["kind"], "hinge")

    def test_joint_mend_and_part_of_unification(self):
        from capabilities.layerise import plan
        import layer_added
        import layer_people
        import layer_saves

        self.assertFalse(layer_things.mended([]))
        # A row with hangs is skipped by person auto-split, and parts accepts part_of + joint too.
        layers, tree, rows = crane()
        tree["rounds"] = [{"round": 1, "lifted": ["boom", "cab"]}]
        tree["parts"][2]["role"] = "character"
        layer_things.hang([BOOM_JOINT], rows, tree)
        self.assertEqual(layer_people.people(layers, tree), [])
        with tempfile.TemporaryDirectory() as folder:
            res = layer_people.take_apart(
                layers, tree, lambda _: ([], {}), Path(folder),
                answers={"boom": {"part_of": "cab", "joint": {"kind": "turn", "at": [100, 150], "range": [-20, 20]}}},
            )
            self.assertTrue(res["boom"]["turned"].is_file())
            self.assertEqual(next(p for p in tree["parts"] if p["name"] == "boom")["motion"]["range"], [-20, 20])

        # Resume with joint-only elements validates via hang_anew (no finder, no layer_added refusal).
        with tempfile.TemporaryDirectory() as folder:
            saves = layer_saves.Saves(Path(folder))
            state = {"left": [], "rows": rows, "stack": [{"name": "boom"}, {"name": "cab"}], "facts": [{"round": 1, "lifted": ["boom", "cab"]}],
                     "root": {}, "tree": tree, "todo": {"rounds": [["boom"], ["cab"]]}, "budget": 2}
            saves.save(1, state, {"rounds": 2})
            step = {"kind": "layerise", "input": "p.png", "resume": str(Path(folder) / "01.json"),
                    "elements": [{"name": "boom", "joint": {**BOOM_JOINT["joint"], "at": [95, 148]}}]}
            self.assertFalse(plan._adds(step))
            self.assertTrue(plan._mends_joints(step))
            self.assertFalse(plan._needs_finder({**step, "look": False}))
            plan.validate_tree_changes(step, Path)

            # Adding a new element with part_of pointing to an already-lifted carrier is refused.
            with self.assertRaisesRegex(ValueError, "was lifted in round 1"):
                layer_added.refuse(state, Path(folder) / "01.json", [{"name": "new_part", "say": "arm", "part_of": "cab"}])

            # Resuming with a single tied mend checks its driver against the checkpoint (allowing valid drivers and refusing typos).
            layer_things.hang([BOOM_JOINT, HOOK_JOINT], rows, tree)
            saves.save(1, {**state, "tree": tree}, {"rounds": 2})
            mend_hook = {"kind": "layerise", "input": "p.png", "resume": str(Path(folder) / "01.json"),
                         "elements": [{"name": "hook", "joint": {**HOOK_JOINT["joint"], "at": [278, 145]}}]}
            plan.validate(mend_hook)
            plan.validate_tree_changes(mend_hook, Path)
            bad_hook = {**mend_hook, "elements": [{"name": "hook", "joint": {**HOOK_JOINT["joint"], "tied": {"to": "typo", "values": [[-15, 15], [0, 0], [15, -15]]}}}]}
            plan.validate(bad_hook)
            with self.assertRaisesRegex(ValueError, r"typo.*no joint"):
                plan.validate_tree_changes(bad_hook, Path)

    def test_leaf_never_copies_separately_named_neighbour_paint(self):
        # Red leaf ends at x=38, brass frame starts at x=39, separately named green key sits at x=38 behind both.
        red, green, blue, brass = (214, 17, 34), (24, 196, 60), (25, 35, 193), (207, 145, 34)
        ls = layerset.LayerSet(96, 96)
        tree = {"schema": "artpipe.parttree/1", "width": 96, "height": 96, "orders": [], "parts": []}
        rows = []
        for name, (x0, y0, x1, y1), col in (
            ("wall", (0, 0, 96, 96), blue), ("key", (38, 30, 39, 62), green),
            ("frame", (39, 20, 54, 76), brass), ("leaf", (18, 20, 38, 76), red),
        ):
            m = np.zeros((96, 96), bool)
            m[y0:y1, x0:x1] = True
            rgba = np.where(m[..., None], [*col, 255], [0, 0, 0, 0]).astype(np.uint8)
            la = ls.add(name, rgba, role="background" if name == "wall" else "element")
            role = "scene" if name == "wall" else "object"
            tree["parts"].append({"name": name, "role": role, "parent": None, "over": [], "id": la.id})
            rows.append({"name": name, "role": role, "mask": m})
        ls.tree = tree
        prior = np.asarray(ls.composite())
        join = {"name": "leaf", "part_of": "frame", "joint": {"kind": "slide", "at": [28, 48], "to": [28, 75], "range": [0, 24], "front": "rest"}}
        layer_things.hang([join], rows, tree)
        with tempfile.TemporaryDirectory() as folder:
            layer_things.move(ls, tree, folder)
        g = ls.get("leaf").rgba
        self.assertEqual(int(((g[..., :3] == green).all(2) & (g[..., 3] > 0)).sum()), 0)
        got = layer_move.Stack(ls, tree=tree).stack({"leaf": 24}, [0, 0, 96, 96])
        self.assertEqual(int(((np.rint(got[54:86, 38:39, :3] * 255) == green).all(2)).sum()), 0)
        np.testing.assert_array_equal(prior, np.asarray(ls.composite()))

    def test_carrier_only_resume_keeps_joint_and_bad_joints_stop_at_plan(self):
        from capabilities.layerise import plan

        layers, tree, rows = crane()
        layer_things.hang([BOOM_JOINT], rows, tree)
        layer_things.hang_anew([{"name": "boom", "part_of": "hook"}], tree)
        hangs = next(p for p in tree["parts"] if p["name"] == "boom")["hangs"]
        self.assertEqual(hangs["on"], "hook")
        self.assertEqual(hangs["motion"], {"kind": "turn", "range": [-15, 15]})
        self.assertEqual(hangs["at"], [100, 150])
        self.assertEqual(hangs["front"], "rest")

        for bad, pattern in (
            ([{"name": "leaf", "part_of": "frame", "joint": {"kind": "swing", "at": [30, 30], "range": [-10, 10],
                                                             "tied": {"to": "typo", "values": [[-10, 10], [0, 0], [10, -10]]}}}], r"typo.*no joint"),
            ([{"name": "frame", "joint": {"kind": "turn", "at": [40, 40], "range": [-15, 15]}},
              {"name": "leaf", "part_of": "frame", "joint": {"kind": "rope", "at": [40, 40], "to": [40, 40], "tied": {"to": "frame"}}}], r"distinct points"),
            ([{"name": "leaf", "part_of": "frame"}, {"name": "frame", "part_of": "leaf"}], r"circle.*frame.*leaf"),
            ([{"name": "leaf", "joint": {"kind": "turn", "at": [30, 30], "range": [-10, 10],
                                         "tied": {"to": [], "values": [[-10, 10], [0, 0], [10, -10]]}}}], r"tied.*to"),
        ):
            with self.subTest(pattern=pattern), self.assertRaisesRegex(ValueError, pattern):
                plan.validate({"kind": "layerise", "input": "p.png", "elements": bad})

    def test_tied_rope_writes_turned_sheet_and_exports_pivot_bone(self):
        import json
        from capabilities.cutoutrig import run as cutoutrig_run

        layers, tree, rows = crane()
        rope = np.zeros((H, W), bool)
        for t in np.linspace(0, 1, 400):
            x, y = np.rint(np.array([90, 40]) + t * np.array([190, 90])).astype(int)
            rope[y:y + 3, x:x + 2] = True
        layers.add("stay", layer(rope, INK), id="L5")
        tree["parts"].append({"name": "stay", "role": "object", "parent": None, "over": [], "id": "L5"})
        rows.append({"name": "stay", "mask": rope})
        layer_things.hang([
            {**BOOM_JOINT, "joint": {**BOOM_JOINT["joint"], "seconds": 4}},
            {"name": "stay", "part_of": "cab", "joint": {"kind": "rope", "at": [90, 40], "to": [280, 130], "tied": {"to": "boom"}}},
        ], rows, tree)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            got = layer_things.move(layers, tree, root / "moving")
            self.assertIn("turned", got["stay"])
            self.assertTrue(got["stay"]["turned"].is_file())
            layers.save(root / "set")
            cutoutrig_run.layerset_rig({"layerset": "saved", "count": 4, "fps": 4, "motion": "idle"}, root / "rig", lambda _: root / "set" / "layerset.json")
            rig = json.loads((root / "rig" / "rig.json").read_text())
            self.assertIn("stay_turn", rig["bones"])
            self.assertEqual(rig["bones"]["stay"]["parent"], "stay_turn")
            missing = [(n, b.get("parent")) for n, b in rig["bones"].items() if b.get("parent") and b["parent"] not in rig["bones"]]
            self.assertEqual(missing, [])


if __name__ == "__main__":
    unittest.main()
