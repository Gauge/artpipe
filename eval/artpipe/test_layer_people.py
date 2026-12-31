"""A person in parts: what comes apart, who owns which pixel, and that the picture at rest stays as it was."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "artpipe"))
import layer_people  # noqa: E402
import layerset  # noqa: E402

H, W = 400, 300
SKIN, SHIRT, TROUSERS, WALL = (210, 160, 130), (60, 90, 170), (70, 60, 50), (200, 205, 190)
yy, xx = np.mgrid[:H, :W]
box = lambda x0, y0, x1, y1: (xx >= x0) & (xx < x1) & (yy >= y0) & (yy < y1)  # noqa: E731
# One arm stands out free to the left, one lies over the trunk, and a leg comes out from under the shirt.
PLACES = {"trunk": box(120, 100, 200, 240), "head": (xx - 160) ** 2 + (yy - 70) ** 2 < 32 ** 2, "arm_left": box(70, 110, 120, 135), "lower_arm_left": box(20, 110, 70, 135),
          "arm_right": box(150, 130, 175, 220), "leg_left": box(125, 240, 155, 360)}
JOINTS = {"head": ("trunk", 160, 101), "arm_left": ("trunk", 120, 122), "lower_arm_left": ("arm_left", 70, 122), "arm_right": ("trunk", 162, 135), "leg_left": ("trunk", 140, 200)}
COLOURS = {"trunk": SHIRT, "head": SKIN, "arm_left": SHIRT, "lower_arm_left": SHIRT, "arm_right": SHIRT, "leg_left": TROUSERS}


def owners():
    out = np.full((H, W), "", object)
    for n in ("trunk", "leg_left", "arm_left", "lower_arm_left", "arm_right", "head"):
        out[PLACES[n]] = n
    return out


def person():
    own, rgba = owners(), np.zeros((H, W, 4), np.uint8)
    grain = np.random.default_rng(1).integers(-6, 7, (H, W, 1))
    for n, c in COLOURS.items():
        rgba[own == n] = np.dstack([np.clip(np.int16(c) + grain, 0, 255).astype(np.uint8), np.full((H, W), 255, np.uint8)])[own == n]
    return rgba


def seen_by(figure):
    """A finder that knows where everything is, on the large canvas of the figure."""
    import cv2

    own, rows, parts = owners(), [], []
    x0, y0, x1, y1 = figure.box
    big = lambda m: cv2.resize(m[y0:y1, x0:x1].astype(np.float32), figure.size, interpolation=cv2.INTER_LINEAR)  # noqa: E731
    for n in ("trunk", *JOINTS):
        name = "figure_body" if n == "trunk" else f"figure_{n}"
        rows.append({"name": name, "mask": big(own == n)})
        up, x, y = JOINTS.get(n, (None, 0, 0))
        parts.append({"name": name, "parent": None if n == "trunk" else "figure_body" if up == "trunk" else f"figure_{up}",
                      "joint": None if n == "trunk" else {"x": (x - x0) * figure.scale, "y": (y - y0) * figure.scale}})
    return rows, {"figure": "figure", "parts": parts, "report": {}}


def scene():
    layers = layerset.LayerSet(W, H)
    layers.add("wall", np.dstack([np.full((H, W, 3), WALL, np.uint8), np.full((H, W), 255, np.uint8)]), id="L1", role="background")
    layers.add("woman", person(), id="L2")
    hat = np.zeros((H, W, 4), np.uint8)
    hat[box(130, 34, 190, 55)] = (150, 30, 30, 255)
    layers.add("hat", hat, id="L3")
    rim = np.zeros((H, W, 4), np.uint8)
    rim[box(20, 108, 200, 110)] = (*WALL, 255)
    layers.add("woman_rim_rest", rim, id="L4", extra={"rest_only": True, "seen_of": "woman"})
    row = lambda n, role, **more: {"name": n, "role": role, "parent": None, "over": [], **more}  # noqa: E731
    tree = {"schema": "artpipe.parttree/1", "width": W, "height": H, "rounds": [{"round": 1, "lifted": ["woman"]}],
            "parts": [row("wall", "scene", id="L1"), row("woman", "character", id="L2", say="woman"), row("hat", "clothing", id="L3") | {"parent": "woman"},
                      row("woman_rim_rest", "character", id="L4") | {"parent": "woman"}]}
    layers.tree = tree
    return layers, tree


def layer_people_plan():
    import importlib.util

    path = Path(layer_people.__file__).parent / "capabilities" / "layerise" / "plan.py"
    spec = importlib.util.spec_from_file_location("layerise_plan", path)
    plan = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plan)
    return plan


class PeopleTest(unittest.TestCase):
    def settled(self, answer=None):
        figure = layer_people.Figure(person())
        return figure, layer_people.settle(layer_people.propose(figure, seen_by), answer)

    def made(self, answer=None):
        return {p["name"] for p in self.settled(answer)[1]["parts"] if p["made"]}

    def test_what_is_free_needs_no_drawing_and_what_lies_on_the_body_does(self):
        figure, plan = self.settled()
        ways = {p["name"]: p["way"] for p in plan["parts"]}
        self.assertEqual({n for n, w in ways.items() if w == layer_people.OVER}, {"arm_right"})
        self.assertEqual({n for n, w in ways.items() if w == layer_people.FREE}, {"head", "arm_left", "lower_arm_left", "leg_left"})
        self.assertGreaterEqual(max(figure.size), layer_people.LONG - 1)

    def test_the_caller_says_what_comes_apart(self):
        self.assertEqual(self.made("whole"), set())
        self.assertNotIn("arm_left", self.made({"arm_left": "stay"}))
        self.assertIn("lower_arm_left", self.made({"arm_left": "stay"}))
        _, plan = self.settled({"lower_arm_left": {"with": "arm_left"}, "leg_left": {"joint": [140, 210]}})
        by = {p["name"]: p for p in plan["parts"]}
        self.assertEqual((by["lower_arm_left"]["made"], by["leg_left"]["joint"]), (False, [140, 210]))
        self.assertEqual(set(np.unique(plan["owner"][PLACES["lower_arm_left"]])), {by["arm_left"]["n"]})
        for answer, word in (({"tail": "stay"}, "tail"), ({"arm_left": {"with": "lower_arm_left"}}, "hangs on"), ({"arm_left": {"with": "wing"}}, "wing"),
                             ({"arm_left": "cut"}, "stay"), ({"arm_left": {"front": "hand"}}, "front"), ({"arm_right": {"take": 2}}, "sign printed")):
            with self.assertRaisesRegex(ValueError, word):
                self.settled(answer)

    def test_the_set_in_parts_is_the_same_picture_and_closes_at_the_joints(self):
        import layer_move

        layers, tree = scene()
        before = layers.composite()
        with tempfile.TemporaryDirectory() as folder:
            got = layer_people.take_apart(layers, tree, seen_by, Path(folder), {"nobody": "whole"})
            self.assertTrue(got["woman"]["sheet"].is_file() and got["woman"]["turned"].is_file())
        self.assertIn("waits", got["nobody"]["why"])
        self.assertEqual(set(got["woman"]["made"]), {"woman_head", "woman_arm_left", "woman_lower_arm_left", "woman_leg_left"})
        np.testing.assert_array_equal(layers.composite(), before)
        self.assertEqual(layers.validate(), [])
        rows = {p["name"]: p for p in tree["parts"]}
        self.assertEqual((rows["hat"]["parent"], rows["woman_lower_arm_left"]["parent"], rows["woman_leg_left"]["parent"]), ("woman_head", "woman_arm_left", "woman"))
        order = [la.name for la in layers.ordered()]
        self.assertLess(order.index("woman_leg_left"), order.index("woman"))               # it comes out from under the shirt
        self.assertGreater(order.index("woman_lower_arm_left"), order.index("woman_arm_left"))
        self.assertIn("woman_arm_left_rim_rest", order)                                    # the edge that belongs to the arm goes when the arm goes
        self.assertEqual(int(layers.get("woman_rim_rest").rgba[:, :118, 3].max()), 0)
        stack = layer_move.Stack(layers, tree=tree)
        wall = np.array(WALL) / 255
        for name, spot in (("woman_lower_arm_left", (66, 118, 75, 127)), ("woman_leg_left", (138, 236, 142, 246)), ("woman_arm_left", (117, 116, 126, 128))):
            for v in (-15, 15):
                x0, y0, x1, y1 = spot
                seen = stack.stack({name: v}, [0, 0, W, H])[y0:y1, x0:x1, :3]
                self.assertFalse((np.abs(seen - wall).max(axis=2) < .03).any(), (name, v))         # no ground shows at the joint

    def drawn(self, sign="1f3a90c2"):
        """What a model drew: the first drawing is a plain shirt where the arm was, the second a red one."""
        rows = []
        for take, colour in ((1, SHIRT), (2, (200, 30, 30))):
            picture = np.where((person()[..., 3] > 0)[..., None], person()[..., :3], 128).astype(np.uint8)
            picture[box(148, 128, 177, 222)] = colour
            rows.append({"take": take, "edge_step": take, "notes": [], "picture": picture, "rest": person()[..., 3] > 0})
        return lambda p, *_: {"sign": sign, "drafts": rows}

    def test_an_arm_over_the_trunk_comes_off_with_a_drawing_beneath(self):
        import layer_move

        for answer, colour in ((None, SHIRT), ({"arm_right": {"take": 2, "sheet": "1f3a90c2"}}, (200, 30, 30))):
            layers, tree = scene()
            before = layers.composite()
            with tempfile.TemporaryDirectory() as folder:
                got = layer_people.take_apart(layers, tree, seen_by, Path(folder), {"woman": answer} if answer else None, self.drawn())
                self.assertTrue(got["woman"]["drawings"].is_file())
            self.assertIn("woman_arm_right", got["woman"]["made"])
            np.testing.assert_array_equal(layers.composite(), before)
            self.assertEqual(layers.validate(), [])
            order = [la.name for la in layers.ordered()]            # what rests on the trunk lies beneath the arm that moves over it
            self.assertLess(order.index("woman_rim_rest"), order.index("woman_arm_right"))
            np.testing.assert_allclose(layers.get("woman").rgba[200:210, 158:166, :3].mean(axis=(0, 1)), colour, atol=2)
            # When the arm turns no resting patch stays behind it: the place shows the drawing.
            seen = layer_move.Stack(layers, tree=tree).stack({"woman_arm_right": 15}, [0, 0, W, H])[212:217, 170:174, :3] * 255
            np.testing.assert_allclose(seen.mean(axis=(0, 1)), colour, atol=8)
        # A choice that does not fit takes no other drawing in its place, and is named.
        for answer, draw, word in (({"take": 2, "sheet": "00000000"}, self.drawn(), "choose again"), ({"take": 7, "sheet": "1f3a90c2"}, self.drawn(), "no drawing 7"),
                                   ({"take": 2, "sheet": "deadbeef"}, None, "drawing 2 of sheet deadbeef")):
            layers, tree = scene()
            with tempfile.TemporaryDirectory() as folder:
                got = layer_people.take_apart(layers, tree, seen_by, Path(folder), {"woman": {"arm_right": answer}}, draw)["woman"]
            self.assertNotIn("woman_arm_right", got["made"])
            self.assertIn(word, next(q["way"] for q in got["parts"] if q["part"] == "arm_right"))
        layers, tree = scene()
        with tempfile.TemporaryDirectory() as folder:
            got = layer_people.take_apart(layers, tree, seen_by, Path(folder), {"woman": {"arm_left": {"take": 1, "sheet": "deadbeef"}, "tail": "stay"}})["woman"]
        self.assertIn("woman_arm_left", got["made"])
        self.assertTrue(any("deadbeef" in n and "not used" in n for n in got["notes"]))
        self.assertTrue(any(n.startswith("tail is not on the sheet") for n in got["notes"]))

    def test_ground_in_the_edge_of_the_person_lies_beneath_every_part_and_in_no_patch(self):
        layers, tree = scene()
        rim, band = layers.get("woman_rim_rest"), box(175, 242, 200, 262)
        rim.rgba[band], rim.z = (255, 255, 255, 255), layers.get("woman").z + .01
        before = layers.composite()
        for la in layers.layers:                                # as in a set that was loaded
            la.rgba.setflags(write=False)
        with tempfile.TemporaryDirectory() as folder:
            layer_people.take_apart(layers, tree, seen_by, Path(folder))
        np.testing.assert_array_equal(layers.composite(), before)
        order, ground = [la.name for la in layers.ordered()], [la.name for la in layers.layers if la.rgba[band][:, 3].any() and la.name != "wall"]
        self.assertTrue(ground)
        for n in ground:
            self.assertLess(order.index(n), order.index("woman_leg_left"))

    def test_without_a_drawing_the_arm_stays_on_the_body(self):
        layers, tree = scene()
        with tempfile.TemporaryDirectory() as folder:
            got = layer_people.take_apart(layers, tree, seen_by, Path(folder))
        self.assertNotIn("woman_arm_right", got["woman"]["made"])
        self.assertIn("nothing was drawn", next(r["way"] for r in got["woman"]["parts"] if r["part"] == "arm_right"))

    def test_a_limb_said_to_come_from_beneath_needs_no_drawing_and_turns_where_told(self):
        layers, tree = scene()
        with tempfile.TemporaryDirectory() as folder:
            got = layer_people.take_apart(layers, tree, seen_by, Path(folder), {"woman": {"arm_right": {"front": "rest", "joint": [161, 140]}}})
        self.assertIn("woman_arm_right", got["woman"]["made"])
        order = [la.name for la in layers.ordered()]
        self.assertLess(order.index("woman_arm_right"), order.index("woman"))
        joint = next(p["joint"] for p in tree["parts"] if p["name"] == "woman_arm_right")
        self.assertEqual((joint["x"], joint["y"]), (161, 140))

    def test_a_picture_with_soft_or_half_clear_paint_is_the_same_at_rest(self):
        from scipy import ndimage

        for soft, ground in ((True, 0), (False, 0), (False, 128), (True, 255)):
            layers, tree = scene()
            for n in ("hat", "woman_rim_rest"):
                layers.layers.remove(layers.get(n))
                tree["parts"] = [p for p in tree["parts"] if p["name"] != n]
            layers.get("wall").rgba[..., 3] = ground
            body = layers.get("woman").rgba
            body[..., 3] = np.minimum(255, ndimage.distance_transform_edt(body[..., 3] > 0) * 70) if soft else body[..., 3] // 255 * 128
            before = layers.composite()
            with tempfile.TemporaryDirectory() as folder:
                got = layer_people.take_apart(layers, tree, seen_by, Path(folder), None, self.drawn())
            self.assertIn("woman_arm_right", got["woman"]["made"])
            np.testing.assert_array_equal(layers.composite(), before)
            self.assertEqual([w for w in layers.validate() if not w.startswith("layer wall: empty")], [])

    def test_answers_about_a_person_hold_on_the_next_resume_and_wrong_ones_stop_the_plan(self):
        import json
        from PIL import Image
        import layer_rounds
        import layer_saves
        import layer_steps
        from capabilities.layerise import plan
        from test_layer_added import pictures, proposal

        def halves(figure):
            m = figure.mask > .5
            y, x = np.nonzero(m)
            mid = int((x.min() + x.max()) // 2)
            return ([{"name": "figure_body", "mask": m}, {"name": "figure_arm_left", "mask": m & (np.indices(m.shape)[1] < mid)}],
                    {"figure": "figure", "parts": [{"name": "figure_body", "parent": None}, {"name": "figure_arm_left", "parent": "figure_body", "joint": {"x": mid, "y": int(np.median(y))}}]})
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source, _, _, _, box_, ball = pictures()
            rows, tree = proposal(box_, ball)
            for row in [*rows, *tree["parts"]]:
                if row["name"] == "ball":
                    row.update(name="person", word="person", role="character")
            for row in tree["orders"]:
                row.update({k: "person" for k in ("front", "behind") if row[k] == "ball"})
            Image.fromarray(source).save(root / "src.png")
            saves = layer_saves.Saves(root / "first" / "steps" / "rounds")
            layer_rounds.run(layer_steps.load_source(root / "src.png"), rows, tree, saves=saves, budget=4)

            def step(resume, **more):
                return {"kind": "layerise", "id": "s", "input": str(root / "src.png"), "resume": str(resume), "fill": "cpu", "depth": False, "formats": [], **more}

            def run(name, resume, **more):
                asked = step(resume, **more)
                plan.validate(asked)
                plan.validate_tree_changes(asked, Path)
                with mock.patch.object(layer_people, "finder", return_value=halves), mock.patch.object(layer_steps._Eyes, "observations", side_effect=lambda a: [[] for _ in a]):
                    layer_steps.run_rounds(asked, root / name, Path)
                return max((root / name / "steps" / "rounds").glob("[0-9]*.json")), json.loads((root / name / "report.json").read_text())
            last = max(saves.folder.glob("[0-9]*.json"))
            was = last.read_bytes()
            whole, report = run("whole", last, parts={"person": "whole"})
            self.assertEqual(report["people"]["person"]["made"], [])
            self.assertEqual(last.read_bytes(), was)                                        # the run resumed from stays as it is
            again, report = run("again", whole)
            self.assertEqual(report["people"]["person"]["made"], [])
            other, report = run("other", again, parts={"person": {"arm_left": {"joint": [71, 89]}}})
            self.assertEqual(report["people"]["person"]["made"], ["person_arm_left"])
            self.assertEqual(run("kept", other)[1]["people"]["person"]["made"], ["person_arm_left"])
            _, report = run("blind", other, look=False)
            self.assertTrue(any("look is off" in n and "person" in n for n in report["warnings"]))
            for parts, more, word in (({"person": {"arm_rigth": "stay"}}, {}, "arm_left"), ({"persn": "whole"}, {}, "persons there are person"), ({"person": "whole"}, {"look": False}, "needs look"),
                                      ({"person": {"arm_left": {"with": "leg"}}}, {}, "cannot go with"), ({"person": {"arm_left": {"take": 2, "sheet": "deadbeef"}}}, {}, "no sheet deadbeef")):
                with self.assertRaisesRegex(ValueError, word):
                    plan.validate_tree_changes(step(other, parts=parts, **more), Path)
            drawn = other.parents[1] / "people" / "behind_deadbeef"
            drawn.mkdir(parents=True)
            (drawn / "drafts.json").write_text('[{"take": 1}]')
            plan.validate_tree_changes(step(other, parts={"person": {"arm_left": {"take": 1, "sheet": "deadbeef"}}}), Path)
            with self.assertRaisesRegex(ValueError, "no drawing 2, only 1"):
                plan.validate_tree_changes(step(other, parts={"person": {"arm_left": {"take": 2, "sheet": "deadbeef"}}}), Path)

    def test_a_place_is_drawn_once(self):
        import part_make

        thing, mask = person(), PLACES["arm_right"]
        flat, asked = np.full((H, W, 3), 128, np.uint8), []
        ways = []

        def fake(*_, draw, **__):
            asked.append(draw["seed"])
            ways.append((draw["way"], "prompt" in draw))
            return {"drafts": [{"picture": flat, "rest": mask, "edge_step": 1.}]}
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(part_make, "make_part", fake):
            one, two = Path(folder) / "one", Path(folder) / "two"
            first = layer_people.drafter(one, runner=print)({"name": "arm_right"}, thing, mask, {}, flat)
            again = layer_people.drafter(two, older=one)({"name": "arm_right"}, thing, mask, {}, flat)
            self.assertEqual((first["sign"], asked), (again["sign"], [17]))
            np.testing.assert_array_equal(again["drafts"][0]["rest"], mask)
            self.assertIsNone(layer_people.drafter(two)({"name": "arm_right", "seed": 18}, thing, mask, {}, flat))
            self.assertNotEqual(layer_people.drafter(two, runner=print)({"name": "arm_right", "seed": 18}, thing, mask, {}, flat)["sign"], first["sign"])
            layer_people.drafter(two, runner=print)({"name": "hat"}, thing, mask, {}, flat)
            self.assertEqual((ways[0], ways[-1]), (("hole", False), ("words", True)))      # a limb is painted out first, a hat asked off in words

    def test_a_draft_in_which_the_part_still_stands_is_not_the_first(self):
        import part_make

        thing, mask, flat = person(), PLACES["arm_right"], np.full((H, W, 3), 128, np.uint8)
        same = part_make.over(flat, thing)
        gone = np.where(mask[..., None], np.uint8((90, 90, 90)), same)
        made = {"drafts": [{"picture": same, "rest": mask, "edge_step": 3.}, {"picture": gone, "rest": mask, "edge_step": 20.}]}
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(part_make, "make_part", lambda *_, **__: made):
            got = layer_people.drafter(Path(folder), runner=print)({"name": "arm_right"}, thing, mask, {}, flat)["drafts"]
        self.assertEqual([(d["take"], d["changed"] > 0) for d in got], [(2, True), (1, False)])

    def test_a_limb_that_folds_over_itself_is_cut_at_its_joint_without_a_drawing(self):
        rgba = np.zeros((H, W, 4), np.uint8)
        owner = np.full((H, W), -1)
        for n, place in ((0, box(100, 40, 200, 100)), (1, box(120, 100, 150, 220)), (2, box(150, 105, 175, 220))):      # the forearm lies along the upper arm
            owner[place], rgba[place] = n, (*((60, 90, 170), SKIN, SKIN)[n], 255)
        parts = [{"n": 1, "name": "upper_arm_l", "parent": 0, "joint": [135, 100], "made": True}, {"n": 2, "name": "forearm_l", "parent": 1, "joint": [150, 210], "made": True}]
        self.assertEqual(layer_people.measure(owner, parts, 2)["way"], layer_people.OVER)
        figure, asked = layer_people.Figure(rgba), []
        got = layer_people._parted(figure, {"owner": owner, "parts": parts}, lambda p, *_: asked.append(p["name"]))
        self.assertEqual((asked, sorted(got["things"]), got["joints"][2]["at"]), ([], [0, 1, 2], [150, 210]))

    def test_a_person_that_stays_whole_leaves_the_set_alone(self):
        layers, tree = scene()
        names = layers.names()
        with tempfile.TemporaryDirectory() as folder:
            got = layer_people.take_apart(layers, tree, seen_by, Path(folder), {"woman": "whole"})
        self.assertEqual((got["woman"]["made"], layers.names()), ([], names))

    def test_joints_from_the_caller_go_the_same_way(self):
        import layer_move

        cart = np.zeros((H, W, 4), np.uint8)
        cart[box(40, 150, 260, 300)] = (150, 60, 40, 255)
        wheel = (xx - 200) ** 2 + (yy - 260) ** 2 < 30 ** 2
        plain, cart[wheel] = cart.copy(), (20, 20, 20, 255)
        layers = layerset.LayerSet(W, H)
        layers.add("wall", np.dstack([np.full((H, W, 3), WALL, np.uint8), np.full((H, W), 255, np.uint8)]), id="L1", role="background")
        layers.add("cart", cart, id="L2")
        tree = {"schema": "artpipe.parttree/1", "width": W, "height": H, "parts": [{"name": "wall", "role": "scene", "parent": None, "over": [], "id": "L1"},
                                                                                {"name": "cart", "role": "object", "parent": None, "over": [], "id": "L2"}]}
        layers.tree, before = tree, layers.composite()
        motion = {"kind": "turn", "range": [-180, 180]}
        figure = layer_people.Figure(cart)
        said = {"wheel": {"mask": wheel, "joint": {"at": [200, 260], "kind": "axle", "front": "part", "range": [-180, 180]}, "motion": motion}}
        behind = lambda *_: {"sign": "1f3a90c2", "drafts": [{"take": 1, "edge_step": 0, "notes": [], "picture": plain[..., :3], "rest": plain[..., 3] > 0}]}  # noqa: E731
        with tempfile.TemporaryDirectory() as folder:
            got = layer_people.parted(layers, tree, "cart", figure, layer_people.given(figure, said), folder, None, behind)
            self.assertTrue(got["sheet"].is_file() and got["turned"].is_file())
        self.assertEqual(got["made"], ["cart_wheel"])
        row = next(p for p in tree["parts"] if p["name"] == "cart_wheel")
        self.assertEqual((row["motion"], row["parent"], row["joint"]["x"]), (motion, "cart", 200.))
        np.testing.assert_array_equal(layers.composite(), before)
        np.testing.assert_allclose(layers.get("cart").rgba[260, 200], plain[260, 200], atol=2)
        # What slides has no joint: it moves along its way, and the drawing shows where it was.
        slide = {"kind": "slide", "to": [260, 260], "range": [0, 40]}
        with tempfile.TemporaryDirectory() as folder:
            layers.layers = [la for la in layers.layers if la.name in ("wall", "cart")]
            layers.get("cart").rgba, layers.get("cart").made, layers.get("cart").completed = cart, None, None
            tree["parts"] = tree["parts"][:2]
            got = layer_people.parted(layers, tree, "cart", figure, layer_people.given(figure, {"drawer": {"mask": wheel, "motion": slide}}), folder, None, behind)
        row = next(p for p in tree["parts"] if p["name"] == "cart_drawer")
        self.assertEqual((row["motion"], "joint" in row, layers.validate()), (slide, False, []))
        moved = layer_move.Stack(layers, tree=tree).stack({"cart_drawer": 40}, [0, 0, W, H]) * 255
        np.testing.assert_allclose(moved[260, 175, :3], plain[260, 175, :3], atol=3)
        np.testing.assert_allclose(moved[260, 262, :3], (20, 20, 20), atol=3)
        with self.assertRaisesRegex(ValueError, "axle_2"):
            layer_people.given(figure, {"wheel": {**said["wheel"], "on": "axle_2"}})

    def test_what_a_person_holds_turns_with_the_part_its_pivot_lies_in_and_the_rest_stays(self):
        """An upright staff in the hand of an arm held out: most of it lies over the trunk, and its edge crosses that of the person."""

        import cv2
        import layer_cleanup
        import layer_move
        import layer_rounds
        import layer_saves
        import layer_steps
        import layer_things
        from PIL import Image

        high, wide = 170, 200
        y, x = np.mgrid[:high, :wide]
        rect = lambda a, b, c, d: (x >= a) & (x < c) & (y >= b) & (y < d)  # noqa: E731
        body, arm = rect(62, 39, 117, 144) | rect(70, 20, 102, 39), rect(117, 66, 141, 94)
        staff = rect(136, 76, 141, 139) | rect(118, 109, 152, 145)
        shown = (body | arm) & ~staff
        source, rows, parts = np.zeros((high, wide, 4), np.uint8), [], []
        source[..., 3] = 255
        for n, mask, rgb, role in (("ground", ~shown & ~staff, (206, 194, 170), "scene"), ("person", shown, (54, 91, 178), "character"), ("staff", staff, (177, 44, 31), "object")):
            source[mask, :3] = rgb
            at = [int(x[mask].min()), int(y[mask].min()), int(x[mask].max()) + 1, int(y[mask].max()) + 1]
            row = {"name": n, "role": role, "word": n, "parent": None, "box": at, "score": 1, "depth": [.1, .2]}
            rows.append({**row, "mask": mask, "source": "caller"})
            parts.append({**row, "over": [], "say": n})
        tree = {"schema": "artpipe.parttree/1", "width": wide, "height": high, "parts": parts, "questions": [], "signs": True,
                "orders": [{"front": a, "behind": "ground", "sure": 1, "by": "caller"} for a in ("staff", "person")]}
        layer_things.hang([{"name": "staff", "part_of": "person", "joint": {"kind": "turn", "at": [137, 81], "range": [-12, 12], "front": "part"}}], rows, tree)

        def find(figure):
            back = np.float32([[figure.scale, 0, -figure.box[0] * figure.scale], [0, figure.scale, -figure.box[1] * figure.scale]])
            large = lambda m: cv2.warpAffine(m.astype(np.uint8), back, figure.size, flags=cv2.INTER_NEAREST).astype(bool)  # noqa: E731
            px, py = (np.array([117, 80]) - figure.box[:2]) * figure.scale
            return ([{"name": "figure_body", "mask": large(body)}, {"name": "figure_arm_left", "mask": large(arm)}],
                    {"figure": "figure", "parts": [{"name": "figure_body", "parent": None}, {"name": "figure_arm_left", "parent": "figure_body", "joint": {"x": px, "y": py}}]})
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            Image.fromarray(source).save(folder / "source.png")
            saves = layer_saves.Saves(folder / "checkpoint" / "steps" / "rounds")
            layer_rounds.run(source, rows, tree, saves=saves, budget=4)
            step = {"kind": "layerise", "id": "staff", "input": str(folder / "source.png"), "resume": str(sorted(saves.folder.glob("0?.json"))[-1]), "fill": "cpu", "depth": False,
                    "look": True, "formats": ["png"]}
            with mock.patch.object(layer_people, "finder", return_value=find), mock.patch.object(layer_steps._Eyes, "observations", side_effect=lambda a: [[] for _ in a]):
                layer_steps.run_layerise(step, folder / "out", Path)
            layers = layerset.load(folder / "out" / "layerset.json")
        self.assertIn("person_arm_left", layers.names())
        self.assertEqual(layer_cleanup.rest_error(layers, source)["max"], 0)
        self.assertEqual(next(p for p in layers.tree["parts"] if p["name"] == "staff")["parent"], "person_arm_left")
        stack = layer_move.Stack(layers, tree=layers.tree)
        red = [np.argwhere((np.rint(stack.stack(turn, [0, 0, wide, high])[..., :3] * 255) == [177, 44, 31]).all(axis=2)).mean(axis=0) for turn in ({}, {"person_arm_left": 15})]
        self.assertGreater(np.linalg.norm(red[1] - red[0]), 5)

    def test_a_held_thing_without_a_pivot_goes_with_the_hand_that_touches_it(self):
        front = np.full((60, 100), -1)
        front[10:50, 10:50], front[20:30, 50:80] = 0, 1             # a trunk, and an arm held out
        near = np.where(front < 0, 0, front)
        bag, hand = np.zeros(front.shape, bool), np.zeros(front.shape, bool)
        bag[25:55, 20:72], hand[20:30, 70:80] = True, True
        carrier = lambda hands=(hand,), **row: layer_people._carrier(row, bag, front, near, hands)  # noqa: E731
        self.assertEqual(carrier(gripped=True), 1)
        self.assertEqual(carrier(), 0)                              # it only lies there: the trunk, which it covers most
        self.assertEqual(carrier(gripped=True, role="clothing"), 0)
        self.assertEqual(carrier(hands=(), gripped=True), 0)
        self.assertEqual(carrier(joint={"x": 75, "y": 25}), 1)
        self.assertEqual(carrier(joint={"x": 90, "y": 5}), 0)       # its pivot lies in no part

    def test_people_keep_the_common_line_sentences_for_every_part(self):
        import hashlib
        import json

        names = ("head", "hair", "hat", "crown", "glasses", "earring", "arm_left", "upper_arm_l", "forearm_r", "hand_r",
                 "leg_1", "lower_leg_l", "foot_r", "held", "held_tool_whole")
        inputs = [{"name": n} for n in names] + [{"name": "arm_left", "behind": "A caller sentence."}]
        prompts = [layer_people.beneath(p) for p in inputs]
        expected = "45e17f1e240f86792dd45ece2dfbd876697704c7a3b8a3a863cbf3b55a4162d0"
        self.assertEqual(hashlib.sha256(json.dumps(prompts).encode()).hexdigest(), expected)  # 71d4c830e plus the head in 92af0140e
        self.assertIn("only the neck goes on", prompts[0][0])
        self.assertIn("adult", prompts[1][0])
        self.assertIn("clothes", prompts[6][0])

    def test_a_material_joint_uses_the_declared_material_and_callers_whole_sentence(self):
        part = {"name": "upper_arm_l", "made_of": "worn white painted metal shells with dark joints"}
        words, _ = layer_people.beneath(part)
        self.assertIn(part["made_of"], words)
        self.assertEqual(words, layer_people.beneath({**part, "name": "head"})[0])          # one sentence for every body
        self.assertNotIn("cloth", words)
        own = "Fill the painted joint with a polished black socket. Keep the ivory shell intact."
        self.assertEqual(layer_people.beneath({**part, "behind": own}), (own, own))

    def test_the_callers_joint_words_go_to_the_painted_hole_in_a_wider_frame(self):
        from unittest import mock
        import part_make

        thing, mask = person(), PLACES["arm_right"]
        own = "Continue the painted housing and its round bearing."
        flat = np.full((H, W, 3), 128, np.uint8)
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(part_make, "make_part", return_value={"drafts": []}) as make:
            draw = layer_people.drafter(Path(folder), runner=print)
            old = draw({"name": "arm_right"}, thing, mask, {}, flat)
            new = draw({"name": "arm_right", "behind": own, "made_of": "painted metal"}, thing, mask, {}, flat)
        self.assertNotEqual(old["sign"], new["sign"])
        request = make.call_args.kwargs["draw"]
        self.assertEqual((request["way"], request["hole_prompt"], request["wide"]), ("hole", own, True))
        self.assertNotIn("prompt", request)

    CAT = {"body": box(100, 180, 230, 290) | (box(100, 285, 120, 370)), "head": (xx - 100) ** 2 + (yy - 160) ** 2 < 38 ** 2, "tail": box(225, 190, 290, 206), "leg": box(170, 270, 192, 370)}
    SAID = {"made_of": "short grey fur", "head": {"say": "cat head", "joint": {"at": [118, 196], "kind": "turn", "range": [-15, 15]}},
            "tail": {"say": "tail", "joint": {"at": [228, 198], "kind": "swing", "range": [-20, 20]}}, "leg": {"box": [165, 262, 200, 380], "joint": [181, 275]}}

    def cat(self):
        """A cat before a wall, lifted whole, and what the finder says of the words."""
        import cv2

        fur, whole = (120, 125, 140), np.any(list(self.CAT.values()), axis=0)
        layers = layerset.LayerSet(W, H)
        layers.add("wall", np.dstack([np.full((H, W, 3), WALL, np.uint8), np.full((H, W), 255, np.uint8)]), id="L1", role="background")
        layers.add("cat", np.where(whole[..., None], (*fur, 255), 0).astype(np.uint8), id="L2")
        layers.tree = tree = {"schema": "artpipe.parttree/1", "width": W, "height": H, "rounds": [{"round": 1, "lifted": ["cat"]}],
                              "parts": [{"name": n, "role": r, "parent": None, "over": [], "id": i} for n, r, i in (("wall", "scene", "L1"), ("cat", "object", "L2"))]}

        def find(figure):
            raise AssertionError("no person's finder on a cat")

        def named(figure, said):
            back = np.float32([[figure.scale, 0, -figure.box[0] * figure.scale], [0, figure.scale, -figure.box[1] * figure.scale]])
            return {n: cv2.warpAffine(self.CAT[n].astype(np.float32), back, figure.size) for n, p in said.items() if p.get("say")}
        find.named = named
        return layers, tree, find

    def cat_drawn(self, asked):
        def draw(p, thing, mask, joint, flat):
            asked.append(layer_people.beneath(p)[0])
            rest = self.CAT["body"] if p["name"] != "tail" else self.CAT["body"] | self.CAT["leg"]
            return {"sign": "1f3a90c2", "drafts": [{"take": 1, "picture": np.where(rest[..., None], (120, 125, 140), flat).astype(np.uint8), "rest": rest}]}
        return draw

    def test_a_cat_comes_apart_where_the_caller_says(self):
        import layer_move

        layers, tree, find = self.cat()
        before, asked = layers.composite(), []
        with tempfile.TemporaryDirectory() as folder:
            got = layer_people.take_apart(layers, tree, find, Path(folder), {"cat": self.SAID}, self.cat_drawn(asked))["cat"]
            self.assertTrue(got["sheet"].is_file() and got["turned"].is_file())
        rows = {p["name"]: p for p in tree["parts"]}
        self.assertLessEqual({"cat_head", "cat_tail", "cat_leg"}, set(got["made"]))
        self.assertEqual([rows[n]["parent"] for n in ("cat_head", "cat_tail", "cat_leg")], ["cat"] * 3)
        self.assertEqual((rows["cat_head"]["joint"]["x"], rows["cat_tail"]["motion"]), (118, {"kind": "swing", "range": [-20, 20]}))
        self.assertEqual(layers.validate(), [])
        np.testing.assert_array_equal(layers.composite(), before)
        self.assertTrue(any("leg was not found by its words" in n for n in got["notes"]))      # its box was taken
        for words in asked:
            self.assertIn("short grey fur", words)
            for wrong in ("cloth", "sleeve", "seam", "neck"):
                self.assertNotIn(wrong, words)
        stack = layer_move.Stack(layers, tree=tree)
        for v in (-15, 15):
            seen = stack.stack({"cat_head": v}, [0, 0, W, H])[..., :3]
            self.assertLess(np.abs(seen[185:200, 110:125] - np.array((120, 125, 140)) / 255).max(), .05)           # closed at the neck

    def test_answers_join_the_description_of_a_body(self):
        saved = self.SAID
        new = layer_people.held_on(saved, {"head": {"take": 2, "sheet": "1f3a90c2"}, "tail": "stay", "leg": {"joint": [180, 280]}})
        self.assertEqual(new["head"], {**saved["head"], "take": 2, "sheet": "1f3a90c2"})
        self.assertEqual((new["tail"]["with"], new["leg"]["joint"], new["made_of"]), ("trunk", [180, 280], "short grey fur"))
        moved = layer_people.held_on(new, {"head": {"joint": [120, 200]}, "tail": {"seed": 18}})
        self.assertEqual(moved["head"]["joint"], {"at": [120, 200], "kind": "turn", "range": [-15, 15]})
        self.assertNotIn("with", moved["tail"])
        self.assertNotIn("take", layer_people.held_on(new, {"head": {"seed": 18}})["head"])
        self.assertEqual(layer_people.held_on(saved, "whole"), "whole")
        self.assertEqual(layer_people.held_on(new, {"head": "ask", "tail": "ask"}), {**new, "head": saved["head"], "tail": saved["tail"]})
        import layer_answers
        for _ in range(2):                                                                               # the plan and the run both come there
            new = layer_answers.merged({"parts": {"cat": {"head": {"take": 2, "sheet": "1f3a90c2"}}}}, {"parts": {"cat": new}})["parts"]["cat"]
        self.assertEqual((new["head"]["say"], new["head"]["take"], new["tail"]["with"]), ("cat head", 2, "trunk"))
        self.assertEqual(layer_people.held_on({"head": "stay"}, {"arm": "stay"}), {"arm": "stay"})        # a person's answers go as before
        layers, tree, find = self.cat()
        with tempfile.TemporaryDirectory() as folder:
            got = layer_people.take_apart(layers, tree, find, Path(folder), {"cat": new}, self.cat_drawn([]))["cat"]
        self.assertNotIn("cat_tail", got["made"])

    def test_a_body_without_parts_is_told_that_it_can_come_apart_and_a_person_needs_none(self):
        layers, tree, find = self.cat()
        self.assertEqual(layer_people.may_part(layers, tree), [])                    # a thing like any other
        tree["parts"][1]["person"] = False                                           # an animal the finder is sure of
        self.assertIn('"cat": {"made_of"', layer_people.may_part(layers, tree)[0])
        self.assertEqual(layer_people.may_part(layers, tree, {"cat": {}}), [])
        tree["parts"][1]["person"] = True
        bare = {n: p for n, p in self.SAID.items() if n != "made_of"}
        with tempfile.TemporaryDirectory() as folder:
            why = layer_people.take_apart(layers, tree, find, Path(folder), {"cat": bare})["cat"]["why"]
        self.assertIn("counts as a person", why)

    def test_a_plan_names_what_cannot_be_meant_of_a_body(self):
        from capabilities.layerise import plan

        step = lambda said: {"kind": "layerise", "id": "s", "input": "a.png", "parts": {"cat": said}}  # noqa: E731
        plan.validate(step(self.SAID))
        for wrong, text in (({"head": {"say": "head", "part_of": "neck"}}, "cannot hang on"), ({"head": {"say": "head", "joint": {"kind": "bend"}}}, "kind of turn"),
                            ({"head": {"box": [5, 5, 2, 9]}}, "left, top"), ({"head": {"say": "head", "colour": "red"}}, "takes joint"),
                            ({"a": {"say": "a", "part_of": "b"}, "b": {"say": "b", "part_of": "a"}}, "hangs on itself")):
            with self.assertRaisesRegex(ValueError, text):
                plan.validate(step(wrong))

    def test_a_figure_without_a_body_is_told_in_plain_words(self):
        def find(figure):
            raise ValueError("no parts of figure: name some in parts, or give part rows with the elements")
        layers, tree = scene()
        with tempfile.TemporaryDirectory() as folder:
            why = layer_people.take_apart(layers, tree, find, Path(folder))["woman"]["why"]
        self.assertTrue(why.startswith("the finder sees no head and no limb on it, so woman stays whole. If it is no person"))

    def test_a_held_thing_goes_on_behind_the_hand(self):
        rod, hand = box(60, 90, 80, 160), box(55, 112, 95, 132)
        rgba = np.zeros((H, W, 4), np.uint8)
        rgba[box(95, 105, 200, 140)] = (*SHIRT, 255)
        rgba[rod], rgba[hand] = (90, 30, 90, 255), (*SKIN, 255)
        owner = np.where(rgba[..., 3] > 0, 0, -1)
        owner[rod], owner[hand] = 2, 1
        seen = {"owner": owner, "parts": [{"n": 1, "name": "hand_left", "parent": 0, "joint": [95, 122]}, {"n": 2, "name": "held", "parent": 1, "joint": None}], "findings": []}
        asked = []

        def draw(p, thing, mask, joint, flat):
            asked.append(p["name"])
            picture = np.where(thing[..., 3:] > 0, thing[..., :3], flat).astype(np.uint8)
            if p["name"] == "held_whole":
                picture = np.where(rod[..., None], (90, 30, 90), flat).astype(np.uint8)
                return {"sign": "2f3a90c2", "drafts": [{"take": 1, "picture": picture, "rest": rod}]}
            picture[rod & ~hand] = flat[0, 0]
            return {"sign": "1f3a90c2", "drafts": [{"take": 1, "picture": picture, "rest": (thing[..., 3] > 0) & ~(rod & ~hand)}]}
        got = layer_people._parted(layer_people.Figure(rgba), layer_people.settle(seen), draw)
        self.assertEqual(asked, ["held", "held_whole"])
        self.assertEqual(got["things"][2][122, 70].tolist(), [90, 30, 90, 255])
        self.assertTrue(got["made"][2][122, 70])
        self.assertEqual(got["things"][1][122, 70].tolist(), [*SKIN, 255])
        self.assertEqual(set(got["drawn"]), {"held", "held_whole"})
        seen_now = np.zeros((H, W, 4), np.uint8)
        for n in got["stack"]:
            seen_now = np.where(got["things"][n][..., 3:] > 0, got["things"][n], seen_now)
        np.testing.assert_array_equal(seen_now, rgba)               # palm, thing, fingers: right without any resting patch

    def test_what_is_asked_of_the_finder_exists_and_its_fault_costs_no_round(self):
        import part_trees

        rows = part_trees.tree("person", "fine", list(layer_people.FIND))
        self.assertLessEqual(set(layer_people.FIND), {r["name"] for r in rows})
        layers, tree = scene()
        names = layers.names()

        def broken(_):
            raise ValueError("no such part")
        with tempfile.TemporaryDirectory() as folder:
            got = layer_people.take_apart(layers, tree, broken, Path(folder))
        self.assertIn("no such part", got["woman"]["why"])
        self.assertEqual(layers.names(), names)

    def test_the_sheet_shows_the_true_ends_of_a_range(self):
        import layer_move

        for reach, ends in (([-20, 60], {-20, 60}), ([-180, 180], {-45, 45})):
            layers, tree = scene()
            next(p for p in tree["parts"] if p["name"] == "hat").update(joint={"x": 130, "y": 50}, motion={"kind": "turn", "range": reach})
            shown, stack = set(), layer_move.Stack.stack
            with tempfile.TemporaryDirectory() as folder, mock.patch.object(layer_move.Stack, "stack", lambda s, v, *a, **k: shown.update(v.values()) or stack(s, v, *a, **k)):
                layer_people.turned(layers, tree, "hat", ["hat"], Path(folder) / "t.png")
            self.assertEqual(shown - {0}, ends)

    def test_a_wheel_turns_as_the_caller_says(self):
        layers, tree = scene()
        disc = np.zeros((H, W, 4), np.uint8)
        disc[(xx - 250) ** 2 + (yy - 330) ** 2 < 25 ** 2] = (20, 20, 20, 255)
        layers.add("wheel", disc, id="L5")
        tree["parts"].append({"name": "wheel", "role": "object", "parent": None, "over": [], "id": "L5"})
        tree["rounds"].append({"round": 2, "lifted": ["wheel"]})
        with tempfile.TemporaryDirectory() as folder:
            said = {"motion": {"kind": "turn", "range": [-180, 180]}, "joint": [250, 330], "on": "wall"}
            got = layer_people.take_apart(layers, tree, seen_by, Path(folder), {"wheel": said, "woman": "whole"})
            self.assertTrue(got["wheel"]["turned"].is_file())
            self.assertEqual(layers.validate(), [])
            for wrong, word in (({"motion": {"kind": "spin"}}, "spin"), ({**said, "on": "cart"}, "cart"), ("whole", "no person")):
                with self.assertRaisesRegex(ValueError, word):
                    layer_people.take_apart(layers, tree, seen_by, Path(folder), {"wheel": wrong, "woman": "whole"})

    def test_a_thin_shoe_is_cut_from_its_leg_and_an_arm_on_the_trunk_is_not(self):
        parts = [{"n": 1, "parent": 0}, {"n": 2, "parent": 1}, {"n": 3, "parent": 0}]
        owner = np.full((H, W), -1)
        for n, place in ((0, box(100, 40, 200, 200)), (1, box(100, 200, 150, 320)), (2, box(80, 320, 160, 338)), (3, box(120, 60, 140, 160))):
            owner[place] = n
        self.assertEqual([layer_people.measure(owner, parts, n)["way"] for n in (1, 2, 3)], [layer_people.FREE, layer_people.FREE, layer_people.OVER])

    def test_legs_side_by_side_hide_nothing_and_a_crossing_one_does(self):
        owner = np.full((H, W), -1)
        for n, place in ((0, box(100, 40, 160, 200)), (1, box(100, 200, 130, 380)), (2, box(130, 200, 160, 380))):
            owner[place] = n
        legs = lambda x: [{"n": 1, "name": "leg_r", "parent": 0, "bone": [[115, 180], [115, 290], [115, 370]]},  # noqa: E731
                          {"n": 2, "name": "leg_l", "parent": 0, "bone": [[145, 180], [x, 290], [145, 370]]}]
        self.assertEqual([layer_people.measure(owner, legs(145), n)["way"] for n in (1, 2)], [layer_people.FREE] * 2)
        self.assertEqual([layer_people.measure(owner, legs(120), n)["way"] for n in (1, 2)], [layer_people.OVER, layer_people.FREE])

    def test_a_hanging_arm_turns_at_the_shoulder_and_one_in_a_short_sleeve_at_its_hem(self):
        points = {"l_shoulder": [215, 60], "l_elbow": [215, 130], "l_wrist": [215, 200]}
        for top, joint in ((50, [215, 60]), (120, [215, 190])):
            owner = np.full((H, W), -1)
            owner[box(100, 40, 200, 240)], owner[box(200, top, 230, 210)] = 0, 1
            parts = [{"n": 1, "name": "arm_l", "parent": 0, "joint": [215, 190]}]
            layer_people._hung(owner, parts, points, points)
            self.assertEqual(parts[0]["joint"], joint)
        parts[0]["joint"] = [215, 190]
        layer_people._hung(owner, parts, {}, points)                # an unsure shoulder decides nothing
        self.assertEqual(parts[0]["joint"], [215, 190])

    def test_a_leg_that_begins_below_the_hip_turns_in_the_hip_beneath_the_cloth(self):
        import layer_move

        points = {"l_hip": [160, 150], "l_knee": [160, 300], "l_ankle": [160, 390]}
        parts = [{"n": 1, "name": "upper_leg_l", "parent": 0, "joint": [160, 200]}]
        rgba = np.zeros((H, W, 4), np.uint8)
        body, leg = box(100, 60, 220, 220), box(130, 220, 190, 380)         # the hip lies 70 above where the finder lets the leg begin
        rgba[body | leg] = (*TROUSERS, 255)
        owner = np.where(leg, 1, np.where(body, 0, -1))
        layer_people._hung(owner, parts, points, points)
        self.assertEqual(parts[0]["joint"], [160, 150])
        got = layer_people._to_hip(rgba, owner, leg, parts[0])
        self.assertTrue(got["run"][155:225, 150:170].all())                 # it goes on up to the pivot
        self.assertFalse((got["run"] & ~(body | leg)).any())
        self.assertEqual(int(got["flap"][221:, :, 3].max()), 0)
        self.assertIsNone(layer_people._to_hip(rgba, owner, leg, {**parts[0], "joint": [160, 215]}))      # the pivot lies at the seam
        layers = layerset.LayerSet(W, H)
        layers.add("wall", np.dstack([np.full((H, W, 3), WALL, np.uint8), np.full((H, W), 255, np.uint8)]), id="L1", role="background")
        layers.add("man", rgba, id="L2")
        before = layers.composite()
        layers.tree = tree = {"schema": "artpipe.parttree/1", "width": W, "height": H, "parts": [{"name": n, "role": r, "parent": None, "over": [], "id": i} for n, r, i in (("wall", "scene", "L1"), ("man", "character", "L2"))]}
        plan = layer_people.settle({"owner": owner, "parts": parts, "findings": []})
        plan["parts"][0]["way"] = layer_people.OVER
        rest = body.copy()
        with mock.patch.object(layer_people, "_way", return_value=layer_people.OVER):
            made, _ = layer_people.apart(layers, tree, "man", layer_people.Figure(rgba), plan, lambda *_: {"sign": "1f3a90c2", "drafts": [
                {"take": 1, "picture": np.where(body[..., None], TROUSERS, 128).astype(np.uint8), "rest": rest}]})
        self.assertEqual(made, ["man_upper_leg_l", "man_over_upper_leg_l"])
        np.testing.assert_array_equal(layers.composite(), before)
        row = next(p for p in tree["parts"] if p["name"] == "man_upper_leg_l")
        self.assertEqual((row["joint"]["x"], row["joint"]["y"]), (160, 150))
        stack = layer_move.Stack(layers, tree=tree)
        for v in (-15, 15):
            seen = stack.stack({"man_upper_leg_l": v}, [0, 0, W, H])[..., :3]
            self.assertLess(np.abs(seen[150:240, 155:165] - np.array(TROUSERS) / 255).max(), .05)       # no ground and no line at the seam
            self.assertLess(np.abs(seen[60:215, 40:95] - np.array(WALL) / 255).max(), .03)              # and nothing beside the hip

    def test_a_seen_elbow_is_cut_and_a_limb_that_begins_at_it_is_not(self):
        owner = np.zeros((H, W), int)
        owner[box(60, 50, 200, 80)] = 1
        owner[box(200, 50, 230, 80)] = 2
        parts = [{"n": 1, "name": "arm_l", "parent": 0, "joint": [60, 65]}, {"n": 2, "name": "hand_l", "parent": 1, "joint": [200, 65]}]
        points = {"l_shoulder": [60, 65], "l_elbow": [130, 65], "l_wrist": [200, 65]}
        cut, rows = layer_people._bent(owner, parts, points)
        self.assertEqual([(p["name"], p["parent"]) for p in rows], [("upper_arm_l", 0), ("forearm_l", 1), ("hand_l", 3)])
        self.assertEqual((cut[65, 128], cut[65, 132], rows[1]["joint"]), (1, 3, [130, 65]))
        for other in ({**points, "l_elbow": [68, 65]}, {k: v for k, v in points.items() if k != "l_elbow"}):
            self.assertEqual([p["name"] for p in layer_people._bent(owner, parts, other)[1]], ["arm_l", "hand_l"])

    def test_hair_leaves_before_the_head_and_turns_with_it(self):
        def find(figure):
            rows, tree = seen_by(figure)
            import cv2
            x0, y0, x1, y1 = figure.box
            hair = PLACES["head"] & (yy < 60)
            rows.append({"name": "figure_hair", "mask": 2 * cv2.resize(np.float32(hair)[y0:y1, x0:x1], figure.size)})
            tree["parts"].append({"name": "figure_hair", "parent": "figure_head", "joint": {"x": (160 - x0) * figure.scale, "y": (60 - y0) * figure.scale}})
            return rows, tree

        for draw, parent in ((self.drawn(), "woman_head"), (None, None)):
            layers, tree = scene()
            before = layers.composite()
            with tempfile.TemporaryDirectory() as folder:
                got = layer_people.take_apart(layers, tree, find, Path(folder), None, draw)
            np.testing.assert_array_equal(layers.composite(), before)
            rows = {p["name"]: p for p in tree["parts"]}
            self.assertEqual(rows.get("woman_hair", {}).get("parent"), parent)
            self.assertIn("woman_head", got["woman"]["made"])
            if draw:
                self.assertNotIn("motion", rows["woman_hair"])
            else:                                                   # without a drawing it stays on the head, never on the trunk
                self.assertEqual(int(layers.get("woman_head").rgba[45, 160, 3]), 255)
                self.assertEqual(int(layers.get("woman").rgba[45, 160, 3]), 0)

    def test_a_person_the_finder_split_is_one_thing_again(self):
        """The finder's own words made clothes and shoes of someone nobody asked to split. A garment the caller named, one the caller changed and
        one that comes off over cloth stay layers; a cupboard in pieces is no person."""
        def found():
            rows, parts = [], [{"name": n, "role": r, "parent": None, "depth": [0, 1], "over": []} for n, r in (("woman", "character"), ("cupboard", "object"))]
            for i, (name, whole, role, more) in enumerate((("woman_rest", "woman", "character", {"rest_of": "woman"}), ("woman_cloth", "woman", "object", {"of": "woman"}),
                                                           ("woman_shoes", "woman", "object", {"of": "woman"}), ("coat", "woman", "clothing", {"of": "woman"}),
                                                           ("woman_belt", "woman", "object", {"of": "woman", "worn": "over"}),
                                                           ("cupboard_rest", "cupboard", "object", {"rest_of": "cupboard"}), ("door", "cupboard", "object", {"of": "cupboard"}))):
                source = "caller" if name == "coat" else "vocabulary"
                mask = np.float32(box(20 * i, 10, 20 * i + 20, 90))
                rows.append({"name": name, "role": role, "parent": whole, "source": source, "mask": mask, "whole": mask > .5, "depth": [0, 1], **more})
                parts.append({"name": name, "role": role, "parent": whole, "found": source, "depth": [0, 1], "over": [], **more})
            parts[3]["over"] = ["woman_rest", "cupboard_rest"]
            return {"schema": 1, "width": W, "height": H, "parts": parts, "orders": [], "questions": []}, rows

        tree, rows, notes = layer_people.kept_whole(*found())
        self.assertEqual({r["name"] for r in rows}, {"woman", "coat", "woman_belt", "cupboard_rest", "door"})
        woman, part = next(r for r in rows if r["name"] == "woman"), next(p for p in tree["parts"] if p["name"] == "woman")
        for whole in (woman["mask"] > .5, woman["whole"]):
            np.testing.assert_array_equal(whole, box(0, 10, 60, 90))
        self.assertEqual((woman["role"], part["role"], part["parent"], part["over"]), ("character", "character", None, ["cupboard_rest"]))
        self.assertEqual(next(p for p in tree["parts"] if p["name"] == "coat")["parent"], "woman")
        self.assertEqual(len(notes), 1)
        self.assertIn("woman_shoes", {r["name"] for r in layer_people.kept_whole(*found(), [{"set": "woman_shoes", "say": "boots"}])[1]})
        again = layer_people.kept_whole(tree, rows)
        self.assertEqual((again[1], again[2]), (rows, []))

    def test_a_plan_takes_answers_and_names_a_wrong_one(self):
        said = lambda parts: {"id": "a", "kind": "layerise", "input": "x.png", "resume": "steps/rounds/03.json", "parts": parts}  # noqa: E731
        plan = layer_people_plan()
        good = {"woman": {"arm": "stay", "hand": {"with": "arm"}, "leg": {"joint": [4, 6.5], "front": "rest"}, "head": {"take": 2, "sheet": "1f3a90c2"}, "foot": {"seed": 18, "behind": "the floor"}},
                "man": "whole", "lid": {"motion": {"kind": "hinge"}, "on": "box"}}
        plan.validate(said(good))
        for wrong in ({"woman": "half"}, {"woman": {"arm": "cut"}}, {"woman": {"arm": {"take": 2}}}, {"woman": {"arm": {"front": "left"}}}, {"woman": {"arm": {"joint": [4]}}}):
            with self.assertRaisesRegex(ValueError, "parts says how"):
                plan.validate(said(wrong))

    def test_an_answer_for_a_person_holds_until_another_is_given(self):
        import layer_steps

        out = layer_steps.inherit_round_settings({"parts": {"woman": "whole"}}, {"parts": {"man": {"head": "stay"}, "woman": {"head": "stay"}}})
        self.assertEqual(out["parts"], {"man": {"head": "stay"}, "woman": "whole"})


if __name__ == "__main__":
    unittest.main()
