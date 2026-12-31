"""What a caller reads where the rounds of a split stop: how far it is, one sheet, a few questions with the answer to copy."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image

from test_layer_answers import Eraser, H, W, Walk
from test_layer_rounds import disc, thing, wall

import layer_paint
import layer_rounds
import layer_stops
import test_layer_rounds

TODO = {"rounds": [["pipe", "cup"], ["hut"]]}


class StateTest(unittest.TestCase):
    def test_the_first_sentence_says_how_far_it_is(self):
        thing = lambda n, drawn=True, **more: {"id": n, "things": [n], "drawings": [{"drawing": "whole_1"}] if drawn else [], **more}  # noqa: E731
        waits = lambda *things: {"next_round": 1, "waiting": {"round": 1, "things": list(things)}}  # noqa: E731
        self.assertEqual(layer_stops.state(waits(thing("pipe"), thing("cup")), TODO), "round 1 of 2 waits for your picks: pipe, cup. Nothing is painted yet behind pipe, cup, hut.")
        self.assertIn("No drawing came about for cup.", layer_stops.state(waits(thing("pipe"), thing("cup", False)), TODO))
        none = waits(thing("pipe", False, why="card lost", stopped=True), thing("cup", False, why="card lost"))
        self.assertTrue(layer_stops.state(none, TODO).startswith("not drawn: round 1 of 2 has no drawing (card lost). These are outlines only."))
        self.assertTrue(layer_stops.was_cancelled(none))
        later = {"rounds": [{"round": 1, "lifted": ["pipe", "cup"]}], "next_round": 2, "waiting": {"round": 2, "things": [thing("hut", False, why="refused")]}}
        self.assertIn("pipe, cup came off in the rounds before, the rest are outlines only. Nothing is painted yet behind hut.", layer_stops.state(later, TODO))
        done = {"rounds": [{"round": 1, "lifted": ["pipe", "cup"]}, {"round": 2, "lifted": ["hut"]}]}
        self.assertEqual(layer_stops.state(done, TODO), "finished: 2 rounds, 3 things lifted.")
        self.assertTrue(layer_stops.state(done, TODO, drew=False).startswith("outlines only: no edit model ran, so nothing is painted behind pipe, cup, hut."))
        done["rounds"][1]["open"] = [{"check": "smear"}]
        self.assertTrue(layer_stops.state(done, TODO).startswith("finished with gaps: behind hut "))
        self.assertTrue(layer_stops.state({}, {"rounds": []}).startswith("nothing to lift"))

    def test_status_reads_it_from_the_report_or_from_the_round_at_work(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = SimpleNamespace(folder=tmp, steps=[{"id": "cut", "kind": "layerise"}, {"id": "x", "kind": "gif"}])
            self.assertIsNone(layer_stops.of_run(run))
            (Path(tmp) / "cut/steps").mkdir(parents=True)
            (Path(tmp) / "cut/steps/rounds.txt").write_text("round 1 of 2: pipe\nround 2 of 2: hut\n")
            self.assertEqual(layer_stops.of_run(run), "at work: round 2 of 2: hut")
            (Path(tmp) / "cut/report.json").write_text(json.dumps({"state": 'finished: "all"', "schema": "x"}, indent=1))
            self.assertEqual(layer_stops.of_run(run), 'finished: "all"')

    def test_a_word_answered_later_is_missing_no_more(self):
        tree = {"parts": [{"name": "sign"}], "words": [{"word": "red lantern", "name": "lantern", "rows": []}, {"word": "sign", "name": "sign", "rows": []},
                                                      {"word": "old rope", "rows": [], "why": "it is cable, which stands already"}, {"word": "lamp", "name": "lantern", "rows": ["lantern"]}]}
        self.assertEqual([w["name"] for w in layer_stops.unfound(tree)], ["old_rope"])
        (q,) = layer_stops.missing_questions(layer_stops.unfound(tree), "in.png", "questions/missing.png")
        self.assertIn("it is cable", q["ask"])
        self.assertEqual(set(q["ways"]), {"another word", "a box", "lettering"})


class QuestionTest(unittest.TestCase):
    def test_few_first_and_none_twice(self):
        ask = lambda n, weight, key: {"mark": str(n), "ask": f"q{n}", "sheet": "s.png", "without": "it stays", "field": "whose", "weight": weight, "key": key}  # noqa: E731
        some = [ask(n, n, None if n == 1 else f"k{n}") for n in range(1, 7)]
        few, rest, asked = layer_stops.ranked(some)
        self.assertEqual(([q["mark"] for q in few], [q["mark"] for q in rest], asked), (["6", "5", "4", "3"], ["2", "1"], ["k6", "k5", "k4", "k3"]))
        few, rest, asked = layer_stops.ranked(some, asked)
        self.assertEqual(([q["mark"] for q in few], len(rest)), (["2", "1"], 4))
        self.assertNotIn(None, asked)
        self.assertEqual([len(part) for part in layer_stops.ranked(some, (), 3500)[:2]], [3, 3])          # less than a thousandth of the picture is no question
        self.assertIn("4 smaller questions stand", layer_stops.in_words(few, rest)[-1])

    def test_a_place_of_shade_has_a_number_and_comes_back_as_it_was(self):
        rows = [{"name": "wall", "role": "scene", "mask": np.ones((H, W), bool)}, {"name": "man", "role": "object", "mask": disc(60, 60, 20, H, W)}]
        far, near = disc(200, 100, 14, H, W), disc(88, 70, 9, H, W)
        marks = layer_stops.shade_marks([{"id": "man", "things": ["man"]}], {"man": far | near}, [], rows, {})
        self.assertEqual([m["thing"] for m in marks.values()], ["man", "man"])
        np.testing.assert_array_equal(layer_stops.whole_mask(marks["S1"], (H, W)), far)
        self.assertEqual(marks["S2"]["near"][0], "man")
        self.assertEqual(layer_stops.surface(far, rows), "wall")
        shade, moves = layer_stops.owners({"S2": "man", "4": "wall"}, marks, {"man": {}}, 1)
        self.assertEqual((shade, moves), ({"man": [{"mark": marks["S2"]["id"], "of": "man"}]}, [{"piece": 4, "to": "wall"}]))
        with self.assertRaisesRegex(ValueError, "There are S1, S2"):
            layer_stops.owners({"S7": "man"}, marks, {"man": {}}, 1)
        with self.assertRaisesRegex(ValueError, "give a pick for man in round 1"):
            layer_stops.owners({"S1": "man"}, marks, {}, 1)


class StopTest(Walk):
    def test_what_waits_for_nobody_is_on_the_first_sheet_and_the_plan_says_how_many_come(self):
        self.tree["words"] = [{"word": "red lantern", "name": "lantern", "rows": []}]
        plan = layer_rounds.plan(self.rows, self.tree)
        told = layer_rounds.stops(plan, self.rows, self.tree)
        self.assertEqual([(s["round"], sorted(s["shows"])) for s in told], [(1, ["a", "d"]), (1, ["b", "c"]), (2, ["bench"])])
        first, _ = self.go("a")
        self.assertEqual(list(first)[0], "state")
        self.assertEqual(first["stops"], told)
        self.assertEqual(sorted(self.waits(first)), ["a", "d"])
        stop = first["review_round"]
        self.assertEqual([s["shows"] for s in stop["to_come"]], [s["shows"] for s in told[1:]])
        self.assertTrue((self.root / "a" / stop["sheet"]).is_file())
        self.assertEqual([q["mark"] for q in first["questions"]], ["M1"])
        with Image.open(self.root / "a/questions/missing.png") as im:
            self.assertGreater(im.width, W)
        report, seen = first, [self.waits(first)]
        while report["review_round"].get("things"):
            report, _ = self.go(f"n{len(seen)}", report["review_round"]["answer"]["take"])
            seen.append(self.waits(report))
        self.assertEqual([sorted(s) for s in seen], [*(sorted(s["shows"]) for s in told), []])
        self.assertTrue(report["state"].startswith("finished: 2 rounds, 5 things lifted."))
        self.assertEqual((report["questions"], len(report["more_questions"])), ([], 1))      # it was asked before

    def test_a_run_that_drew_nothing_is_no_finished_one(self):
        from unittest import mock
        import broker_runner

        stopped = lambda steps, seed: ({s["id"]: {"id": s["id"], "state": "error", "stopped": True, "error": "Queue job 7 cancelled"} for s in steps}, {})  # noqa: E731
        with mock.patch("test_layer_answers.Eraser", return_value=mock.Mock(side_effect=stopped, asked=[])), self.assertRaisesRegex(broker_runner.Cancelled, r"rounds/00\.json"):
            self.go("a")
        self.assertTrue(json.loads((self.root / "a/report.json").read_text())["state"].startswith("not drawn: round 1 of 2"))
        again, _ = self.go("b", {"resume": str(self.root / "a/steps/rounds/00.json")})
        self.assertEqual(sorted(self.waits(again)), ["a", "d"])


class ShadeTest(Walk):
    def setUp(self):
        """A crate and a man on a lawn, with a dark place between them that goes with the crate in every drawing."""
        super().setUp()
        h, w = test_layer_rounds.H, test_layer_rounds.W
        y, x = np.mgrid[:h, :w]
        ground = wall("lines")
        ground[lawn := y > 170] = (155, 180, 90)
        crate, man = (abs(x - 150) < 40) & (abs(y - 190) < 40), (abs(x - 260) < 30) & (abs(y - 200) < 30)
        self.shade = (x >= 190) & (x < 228) & (y > 205) & (y < 228)
        dark = ground.copy()
        dark[self.shade] = (74, 122, 44)
        self.bare, self.ground = ground, thing(ground, man, (110, 70, 45))
        self.picture = thing(thing(dark, crate, (120, 80, 50)), man, (110, 70, 45))
        Image.fromarray(self.picture).save(self.root / "in.png")
        self.rows = [dict(name=n, word=n, role=role, mask=m, parent=None, depth=[.1, .2], score=1.0, source="caller") for n, role, m in
                     (("table", "object", lawn & ~crate & ~man), ("wall", "scene", ~lawn & ~crate & ~man), ("man", "object", man), ("crate", "object", crate))]
        self.tree = {"schema": "artpipe.parttree/1", "width": w, "height": h, "questions": [], "signs": True,
                     "parts": [{"name": r["name"], "word": r["word"], "role": r["role"], "parent": None, "over": [], "say": r["word"]} for r in self.rows],
                     "orders": [{"front": a, "behind": b, "at": [180, 200, 240, 230], "by": "caller", "sure": 1.0} for a, b in
                                (("crate", "man"), ("man", "table"), ("crate", "table"), ("table", "wall"))]}

    def test_a_shade_is_answered_by_its_number(self):
        from unittest import mock

        wide = lambda folder, ground: Eraser(folder, ground, 1.)  # noqa: E731
        with mock.patch("test_layer_answers.Eraser", side_effect=wide):
            first, _ = self.go("a")
        (q,) = [q for q in first["questions"] if q["field"] == "whose"]
        self.assertEqual((q["mark"], q["sheet"]), ("S1", first["review_round"]["sheet"]))
        take, self.ground = first["review_round"]["answer"]["take"], self.bare            # the next to be drawn is what lies behind the man
        for name, there in (("man", True), ("ground", False)):
            with mock.patch("test_layer_answers.Eraser", side_effect=wide):
                on, drawn = self.go(name, take, whose={"S1": name})
            self.assertEqual([q for q in on["questions"] if q["field"] == "whose"], [])
            tree = (self.root / name / "tree.json").read_text()
            self.assertEqual("man_shade" in tree, there)                            # it waits for him, or is the ground's
            kept, = [p for p in on["review_round"]["answer"]["take"]["picks"] if p["thing"] == "crate"]
            self.assertEqual([s["of"] for s in kept["shade"]], [name])


class WavesTest(unittest.TestCase):
    def test_all_that_stands_on_nothing_open_is_drawn_at_once(self):
        thing = lambda n, x, over=(): {"id": n, "name": n, "mask": disc(x, 60, 24, H, W), "alone": True, "over": list(over)}  # noqa: E731
        got = layer_paint.in_turns([thing("a", 40), thing("b", 92), thing("c", 200), thing("d", 252)])
        waves = {t["id"]: w for _, t, w in got}
        self.assertEqual(len(set(waves.values())), 2)
        self.assertNotEqual(waves["a"], waves["b"])
        self.assertNotEqual(waves["c"], waves["d"])
        self.assertEqual(sorted(n for n, _, _ in got), [0, 1, 2, 3])


if __name__ == "__main__":
    unittest.main()
