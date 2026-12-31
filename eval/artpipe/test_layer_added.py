"""Things added or corrected in the middle of the rounds. Small drawn pictures; stored drawings and finds stand for the models."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from test_layer_rounds import Model, disc, thing, wall

import layer_added
import layer_rounds
import layer_steps
from layer_saves import Saves, names_only

H, W = 160, 224


def pictures():
    """A ball before a post and a box, the post seen above and below the ball. (source, without the ball, bare wall, masks)."""
    y, x = np.mgrid[:H, :W]
    ground = wall("brick", H, W)
    post = (np.abs(x - 80) < 9) & (y > 30) & (y < 150)
    box = (np.abs(x - 175) < 28) & (np.abs(y - 70) < 34)
    ball = disc(84, 92, 34, H, W)
    second = thing(thing(ground, box, (70, 110, 190)), post, (40, 150, 70))
    return thing(second, ball, (200, 70, 60)), second, ground, post, box, ball


def proposal(box, ball):
    """Rows and tree of a proposal that nobody told of the post."""
    rows = [{"name": "wall", "word": "wall", "role": "scene", "source": "vocabulary", "mask": ~box & ~ball},
            {"name": "box", "word": "box", "role": "object", "source": "caller", "mask": box},
            {"name": "ball", "word": "ball", "role": "object", "source": "caller", "mask": ball}]
    for r in rows:
        ys, xs = np.nonzero(r["mask"])
        r.update(parent=None, depth=[.1, .2], score=1.0, area=int(r["mask"].sum()), box=[int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1])
    order = lambda a, b, at: {"front": a, "behind": b, "at": at, "by": "caller", "sure": 1.0}  # noqa: E731
    return rows, {"schema": "artpipe.parttree/1", "width": W, "height": H, "questions": [], "signs": True,
                  "parts": [{"name": r["name"], "word": r["word"], "role": r["role"], "parent": None, "over": [], "say": r["word"]} for r in rows],
                  "orders": [order("ball", "box", [50, 58, 118, 126]), order("ball", "wall", [50, 58, 118, 126]), order("box", "wall", [147, 36, 203, 104])]}


def finder(**masks):
    """Finds each word of `masks` (spaces as _) wherever it is asked for."""
    def look(picture, words):
        return [{**w, "score": .8, "mask": masks[w["word"].replace(" ", "_")].astype(np.float32)} for w in words if w["word"].replace(" ", "_") in masks]
    return look


def applied(tree, rows, changes):
    return layer_steps.apply_round_changes(tree, rows, changes, lambda p: p, find=True)


class AddedTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.first = Path(tmp.name)
        cls.source, cls.second, cls.ground, cls.post, cls.box, cls.ball = pictures()
        rows, tree = proposal(cls.box, cls.ball)
        saves = Saves(cls.first / "a")
        # Round 1 takes the ball off, and the post shows whole for the first time. Round 2 waits.
        layer_rounds.run(cls.source, rows, tree, runner=saves.runner(Model(cls.first, [cls.second, cls.ground])), saves=saves, budget=4)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "a").symlink_to(self.first / "a")
        self.before = self.state("a/01.json")

    def state(self, name):
        path = self.root / name
        return Saves(self.root / f"read_{path.parent.name}_{path.stem}", path).state()

    def go(self, name, state, drawings=(), **more):
        """Go on from round 1 of the first run with `state`."""
        saves, model = Saves(self.root / name, self.root / "a/01.json"), Model(self.root, list(drawings))
        saves.hold(state)
        layers, tree = layer_rounds.run(self.source, [], {}, runner=saves.runner(model), saves=saves, **more)
        return layers, tree, model

    def add(self, **more):
        return layer_added.into(self.before, 1, [{"name": "post", "say": "green post", "at": [70, 30, 90, 150]}], look=finder(green_post=self.post), **more)

    def test_a_new_thing_knows_what_the_source_shows_of_it_and_what_is_paint(self):
        state, report = self.add()
        row = next(r for r in state["left"] if r["name"] == "post")
        paint = state["made"]["post"] > 0
        self.assertGreater(np.count_nonzero(row["mask"] & self.post), .97 * self.post.sum())
        same = (self.before["now"] == self.source).all(axis=2)
        self.assertTrue(same[row["mask"] & ~paint].all())
        self.assertGreater(np.count_nonzero(paint & self.ball), .9 * np.count_nonzero(self.post & self.ball))
        told, = report["things"]
        self.assertEqual((told["seen"], told["painted"], told["covers"]), (np.count_nonzero(row["mask"] & ~paint), np.count_nonzero(paint), ["wall"]))
        self.assertEqual(np.sum([r["mask"] for r in state["left"]], axis=0).max(), 1)               # one owner for each pixel
        self.assertTrue(np.any([r["mask"] for r in state["left"]], axis=0).all())
        self.assertIn("post", state["todo"]["rounds"][told["round"] - 1])
        self.assertNotIn("post", {r["name"] for r in self.before["left"]})                          # the saved round is as it was

    def test_the_sheet_comes_before_any_drawing_and_the_thing_leaves_in_a_later_round(self):
        state, report = self.add()
        seen = []
        waits, tree, model = self.go("b", state, review_rounds=True, added=["post"], review=lambda *a: seen.append(a[3]))
        self.assertEqual((model.asked, seen, tree["next_round"]), ([], [1], 2))
        kept = self.state("b/01.json")
        self.assertIn("post", {r["name"] for r in kept["left"]})
        saves, model = Saves(self.root / "c", self.root / "b/01.json"), Model(self.root, [self.ground, self.ground])
        layers, tree = layer_rounds.run(self.source, [], {}, runner=saves.runner(model), saves=saves)
        self.assertIn("post", layers.names())
        self.assertIn("post", [n for r in tree["rounds"][1:] for n in r["lifted"]])
        post = layers.get("post")
        self.assertGreater(np.count_nonzero(post.rgba[..., 3] > 127), .9 * self.post.sum())
        self.assertGreater(np.count_nonzero(post.made), .8 * np.count_nonzero(self.post & self.ball))
        self.assertLessEqual(int(np.abs(layers.composite()[..., :3].astype(int) - self.source).max()), 1)

    def test_what_was_lifted_stays_to_the_byte(self):
        state, _ = self.add()
        for old, new in zip(self.before["stack"], state["stack"], strict=True):
            np.testing.assert_array_equal(old["rgba"], new["rgba"])
        self.go("b", state, review_rounds=True, added=["post"])
        doc, was = (json.loads((self.root / n).read_text()) for n in ("b/01.json", "a/01.json"))
        doc, was = dict(doc["state"]["$dict"]), dict(was["state"]["$dict"])
        for key in ("stack", "ways", "facts", "now", "source", "bounds", "said", "apart"):
            self.assertEqual(doc[key], was[key], key)                                              # arrays are named by their content

    def test_changes_hold_for_what_stands_and_name_the_checkpoint_for_what_left(self):
        with self.assertRaisesRegex(ValueError, r"ball was lifted in round 1.*resume /runs/00\.json, the checkpoint before that round"):
            layer_added.refuse(self.before, "/runs/01.json", changes=[{"set": "ball", "say": "a red ball"}])
        with self.assertRaisesRegex(ValueError, r"ball was lifted in round 1"):
            layer_added.refuse(self.before, "/runs/01.json", [{"name": "ball", "say": "red ball"}])
        with self.assertRaisesRegex(ValueError, r'box still stands.*"set": "box"'):
            layer_added.refuse(self.before, "/runs/01.json", [{"name": "box", "say": "blue box"}])
        better = self.box.copy()
        better[:50] = False
        state, _ = layer_added.into(self.before, 1, changes=[{"set": "box", "say": "blue crate", "mask": better}], apply=applied)
        row = next(r for r in state["left"] if r["name"] == "box")
        np.testing.assert_array_equal(row["mask"], better)
        self.assertEqual(row["word"], "blue crate")
        state, report = layer_added.into(self.before, 1, changes=[{"set": "box", "find": {"words": "blue lid", "box": [147, 36, 203, 60]}}],
                                         look=finder(blue_lid=better), apply=applied)
        self.assertGreater(np.count_nonzero(next(r for r in state["left"] if r["name"] == "box")["mask"] & better), .97 * better.sum())

    def test_split_join_and_order_come_into_the_rounds_that_follow(self):
        low = self.box & (np.mgrid[:H, :W][0] > 70)
        split = {"split": "box", "into": ["lid", "chest"], "masks": [self.box & ~low, low]}
        state, _ = layer_added.into(self.before, 1, changes=[split, {"front": ["lid", "chest"]}], apply=applied)
        rounds = state["todo"]["rounds"]
        where = {n: k for k, names in enumerate(rounds) for n in names}
        self.assertEqual(rounds[0], ["ball"])
        self.assertLess(where["lid"], where["chest"])
        with self.assertRaisesRegex(ValueError, "nothing was found for lid, chest|nothing was found for chest, lid"):
            layer_added.into(self.before, 1, changes=[{"split": "box", "into": ["lid", "chest"]}], look=finder(), apply=applied)
        state, _ = self.add()
        joined, _ = layer_added.into(state, 1, changes=[{"join": ["post", "box"], "name": "gate"}], apply=applied)
        self.assertEqual({r["name"] for r in joined["left"]} & {"post", "box", "gate"}, {"gate"})
        np.testing.assert_array_equal(joined["made"]["gate"] > 0, state["made"]["post"] > 0)       # paint stays paint

    def test_drawings_that_wait_keep_their_turn_when_a_thing_is_added(self):
        """A cover of a new named thing is drawn first by rule. In a round that is drawn already it keeps its place, as the seed hangs on that."""
        import layer_paint

        big, small = disc(60, 80, 40, H, W), disc(170, 80, 34, H, W)
        ids = lambda **more: [t["id"] for t in layer_paint.large([{"id": "big", "mask": big, **more.get("big", {})}, {"id": "small", "mask": small, "alone": True, **more.get("small", {})}])]  # noqa: E731
        self.assertEqual(ids(), ["small", "big"])
        self.assertEqual(ids(big={"drafted": False}, small={"drafted": False}), ["big", "small"])
        self.assertEqual(ids(big={"drafted": None}, small={"drafted": False}), ["small", "big"])
        tree = {**self.before["tree"], "waiting": {"round": 2, "things": [], "later": []}}
        state, _ = layer_added.into({**self.before, "tree": tree}, 1, [{"name": "post", "say": "green post", "at": [70, 30, 90, 150]}], look=finder(green_post=self.post))
        self.assertEqual(state["todo"]["drafts"], {2: {"box": False}})
        again, _ = layer_added.into(state, 1, changes=[{"set": "post", "say": "tall green post"}], apply=applied)
        self.assertEqual(again["todo"]["drafts"], {2: {"box": False}})
        self.assertNotIn("drafts", self.add()[0]["todo"])

    def test_what_came_into_view_without_a_name_is_asked_about(self):
        hole = self.ball
        finds = [{"word": "post", "role": None, "score": .7, "mask": self.post}, {"word": "pole", "role": None, "score": .6, "mask": self.post},
                 {"word": "crate", "role": None, "score": .9, "mask": self.box}, {"word": "house", "role": None, "score": .9, "mask": np.ones((H, W), bool)}]
        new = layer_added.came_up(finds, hole, self.before["left"], self.before["tree"], hole)
        self.assertEqual([(n["number"], n["word"], n["add"]["name"], n["add"]["at"]) for n in new], [(1, "post", "post", [72, 31, 89, 150])])
        self.assertEqual(new[0]["seen"] + new[0]["painted"], self.post.sum())
        self.assertEqual(layer_added.came_up(finds, np.zeros((H, W), bool), self.before["left"], self.before["tree"], hole), [])
        asked = []

        def came(picture, bare, rows, tree, paint, number):
            asked.append((number, bool(bare[self.post & self.ball].all())))
            return {"things": [], "sheet": "x.png"} if number == 2 else None

        _, tree, _ = self.go("b", self.before, [self.ground], came=came)
        self.assertEqual(asked[0][0], 2)
        self.assertEqual([r.get("new") for r in tree["rounds"]], [None, {"things": [], "sheet": "x.png"}])

    def test_a_named_thing_is_no_open_question_any_more(self):
        there, other = {"number": 1, "word": "pole", "at": [70, 30, 90, 152]}, {"number": 2, "word": "rope", "at": [10, 10, 30, 90]}
        facts = [*self.before["facts"][:-1], {**self.before["facts"][-1], "new": {"things": [there, other], "sheet": "x.png"}}]
        state, _ = layer_added.into({**self.before, "facts": facts}, 1, [{"name": "post", "say": "green post", "at": [70, 30, 90, 150]}], look=finder(green_post=self.post))
        self.assertEqual([t.get("named") for t in state["facts"][-1]["new"]["things"]], ["post", None])
        self.assertNotIn("named", there)

    def test_same_box_findings_close_only_the_matching_one(self):
        y, x = np.mgrid[:H, :W]
        inset = (x >= 68) & (x < 99) & (y >= 76) & (y < 107)
        cable = inset & (np.abs((x - 68) - (y - 76)) <= 2)
        strap = inset & (np.abs((x - 68) + (y - 76) - 30) <= 2)
        available = layer_added.came_up(
            [{"word": "cable", "score": .95, "mask": cable}, {"word": "strap", "score": .9, "mask": strap}],
            self.ball, self.before["left"], self.before["tree"], self.ball,
        )
        self.assertEqual([t["at"] for t in available], [[68, 76, 99, 107], [68, 76, 99, 107]])
        self.assertEqual([t["add"]["number"] for t in available], [1, 2])
        facts = [*self.before["facts"][:-1], {**self.before["facts"][-1], "new": {"things": available, "sheet": "x.png"}}]
        base = {**self.before, "facts": facts}

        # Naming cable by mask closes only cable (mask overlap distinguishes it from strap).
        st_mask, _ = layer_added.into(base, 1, changes=[{"add": "known_cable", "say": "cable", "mask": cable}], apply=applied)
        self.assertEqual([(t["word"], t.get("named")) for t in st_mask["facts"][-1]["new"]["things"]],
                         [("cable", "known_cable"), ("strap", None)])

        # Giving the finding's own number in elements closes only that numbered finding.
        st_el, _ = layer_added.into(base, 1, [{"name": "known_strap", "say": "strap", "at": [68, 76, 99, 107], "number": 2}],
                                    look=finder(strap=strap))
        self.assertEqual([(t["word"], t.get("named")) for t in st_el["facts"][-1]["new"]["things"]],
                         [("cable", None), ("strap", "known_strap")])

        # Giving the finding's own number in changes closes only that numbered finding (even without mask matching).
        st_num, _ = layer_added.into(base, 1, changes=[{"add": "second_one", "say": "strap", "mask": cable, "number": 2}], apply=applied)
        self.assertEqual([(t["word"], t.get("named")) for t in st_num["facts"][-1]["new"]["things"]],
                         [("cable", None), ("strap", "second_one")])

        # Legacy findings without stored masks sharing identical boxes still never close two at once.
        legacy = [{"number": 1, "word": "cable", "at": [68, 76, 99, 107]}, {"number": 2, "word": "strap", "at": [68, 76, 99, 107]}]
        legacy_facts = [*self.before["facts"][:-1], {**self.before["facts"][-1], "new": {"things": legacy, "sheet": "x.png"}}]
        st_legacy, _ = layer_added.into({**self.before, "facts": legacy_facts}, 1,
                                        changes=[{"add": "known_cable", "say": "cable", "mask": cable}], apply=applied)
        self.assertEqual(sum(bool(t.get("named")) for t in st_legacy["facts"][-1]["new"]["things"]), 1)

    def test_rounds_after_an_added_thing_are_taken_over_only_from_the_checkpoint_that_has_it(self):
        state, _ = self.add()
        saves = Saves(self.root / "b", self.root / "a/01.json")
        saves.reuse_rounds, saves.findings = True, "same"
        saves.hold(state)
        layer_rounds.run(self.source, [], {}, runner=saves.runner(Model(self.root, [self.ground, self.ground])), saves=saves, added=["post"], settings={"rounds": 4})
        last = max(int(p.stem) for p in (self.root / "b").glob("*.json"))
        for start, taken in (("b/01.json", list(range(2, last + 1))), ("b/00.json", []), ("a/01.json", [])):
            with self.subTest(start=start):
                again = Saves(self.root / f"c{start[0]}{start[3]}", self.root / start)
                again.reuse_rounds, again.findings = True, "same"
                again.start["settings"]["rounds"] = 4
                self.assertEqual(again.advance({}), taken)

    def test_sheets_drawn_again_leave_the_earlier_run_as_it_was(self):
        import layer_saves

        old = Saves(self.root / "old")
        old.save(1, {})
        sheet = old.folder / "looks" / "01_lifted.png"
        layer_saves.save_image(np.full((8, 8, 3), 20, np.uint8), sheet)
        first_bytes, first_mtime = sheet.read_bytes(), sheet.stat().st_mtime_ns
        new = Saves(self.root / "new", old.folder / "01.json")
        self.assertEqual((new.folder / "looks/01_lifted.png").read_bytes(), first_bytes)
        layer_saves.save_image(np.full((8, 8, 3), 200, np.uint8), new.folder / "looks/01_lifted.png")
        self.assertEqual(sheet.read_bytes(), first_bytes)
        self.assertEqual(sheet.stat().st_mtime_ns, first_mtime)

    def test_the_plan_tries_the_changes_on_the_names(self):
        from capabilities.layerise import plan
        from PIL import Image

        files = {n: self.root / f"{n}.png" for n in ("small", "blank", "post")}
        for name, mask in (("small", np.ones((32, 31), bool)), ("blank", self.post & False), ("post", self.post)):
            Image.fromarray(mask.astype(np.uint8) * 255).save(files[name])
        step = {"kind": "layerise", "input": "p.png", "resume": str(self.root / "a/01.json")}
        add = {"add": "post", "mask": str(files["post"])}
        front = lambda *names, **at: {"front": list(names), **at}  # noqa: E731
        for wrong, more in (("given twice", {"elements": [{"name": "post", "say": "green post"}, {"name": "post", "say": "red bar"}]}),
                            ("given twice", {"elements": [{"name": "post", "say": "green post"}], "changes": [add]}),
                            ("does not match", {"changes": [{"set": "box", "mask": str(files["small"])}]}),
                            ("no white", {"changes": [{"set": "box", "mask": str(files["blank"])}]}),
                            ("no white", {"changes": [{"set": "box", "mask": np.zeros((H, W), int).tolist()}]}),
                            ("unknown part", {"changes": [{"drop": "no_such_thing"}]}),
                            ("in a circle", {"changes": [add, front("post", "box"), front("box", "wall"), front("wall", "post")]})):
            with self.subTest(wrong=wrong), self.assertRaisesRegex(ValueError, wrong):
                plan.validate_tree_changes({**step, **more}, Path)
        plan.validate_tree_changes({**step, "changes": [add, front("post", "box"), front("box", "wall"), front("wall", "post", at=[70, 30, 90, 60])]}, Path)
        plan.validate_tree_changes({**step, "changes": [{"split": "box", "into": ["lid", "chest"]}]}, Path)

        # Four-thing order circle carrying the same `at` place stops at the plan, naming all four edges.
        same = [25, 25, 100, 100]
        add_pin = {"add": "pin", "mask": str(files["post"])}
        with self.assertRaisesRegex(ValueError, "in a circle at the same place") as cm:
            plan.validate_tree_changes({**step, "changes": [
                add, add_pin,
                front("post", "pin", at=same), front("pin", "box", at=same),
                front("box", "wall", at=same), front("wall", "post", at=same),
            ]}, Path)
        msg = str(cm.exception)
        for edge in ("post before pin", "pin before box", "box before wall", "wall before post"):
            self.assertIn(edge, msg)

        # Disjoint `at` places remain allowed.
        plan.validate_tree_changes({**step, "changes": [
            add, front("post", "box", at=[10, 10, 40, 40]), front("box", "post", at=[60, 60, 90, 90]),
        ]}, Path)

        # A correction with `words` and `points` in `find` stops at the plan naming the missing fields.
        with self.assertRaisesRegex(ValueError, r"box.*mask"):
            plan.validate_tree_changes({**step, "changes": [{"set": "box", "find": {"words": "blue box", "points": [[150, 50]]}}]}, Path)

    def test_another_picture_stops_before_the_finder_looks(self):
        from PIL import Image
        from unittest import mock

        other = self.source.copy()
        other[0, 0, 0] ^= 1
        Image.fromarray(other).save(self.root / "other.png")
        step = {"id": "s", "kind": "layerise", "input": str(self.root / "other.png"), "resume": str(self.root / "a/01.json"), "fill": "cpu", "look": False, "depth": False,
                "elements": [{"name": "post", "say": "green post"}]}
        with mock.patch.object(layer_steps._Eyes, "observations") as looked, self.assertRaisesRegex(ValueError, "saved from another picture"):
            layer_steps.run_rounds(step, self.root / "out", Path)
        looked.assert_not_called()

    def test_the_plan_tells_before_the_run_what_cannot_be_changed(self):
        from capabilities.layerise import plan

        doc = json.loads((self.root / "a/01.json").read_text())
        self.assertEqual({r["name"] for r in names_only(doc)["left"]}, {r["name"] for r in self.before["left"]})
        step = {"kind": "layerise", "input": "p.png", "resume": str(self.root / "a/01.json"), "elements": [{"name": "post", "say": "green post"}]}
        plan.validate(step)
        plan.validate_tree_changes(step, Path)
        with self.assertRaisesRegex(ValueError, "ball was lifted in round 1"):
            plan.validate_tree_changes({**step, "changes": [{"front": ["ball", "box"]}]}, Path)
        with self.assertRaisesRegex(ValueError, "Give it first"):
            plan.validate({**step, "give_to": [{"piece": 1, "to": "box"}]})
        self.assertTrue(plan._needs_finder({**step, "look": False}))


if __name__ == "__main__":
    unittest.main()
