"""What the caller says in the rounds holds until the caller changes it. Small drawn pictures; an eraser stands for the edit model."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

from test_layer_rounds import disc, thing, wall

import layer_answers
import layer_fill_shared
import layer_paint
import layer_steps

H, W = 160, 320


class Eraser:
    """Draws the ground where the thing it is asked about stood, on the picture it is given."""

    def __init__(self, folder, ground, reach=.012):
        self.folder, self.ground, self.asked, self.reach = Path(tempfile.mkdtemp(dir=folder)), ground, [], reach

    def __call__(self, steps, seed):
        reports, dirs = {}, {}
        for s in steps:
            with Image.open(s["input"]) as im:
                size, given = im.size, np.asarray(im.convert("RGB"))
            with Image.open(Path(s["input"]).parent / "thing_mask.png") as im:
                mask = np.asarray(im) > 0
            ground, gone = self.ground, layer_paint.grown(mask, self.reach)
            if "tight" in s["id"]:
                (x0, y0, x1, y1), _ = layer_fill_shared.tight_crop_box(mask, mask.shape)
                ground, gone = ground[y0:y1, x0:x1], gone[y0:y1, x0:x1]
            small = np.asarray(Image.fromarray(given).resize(gone.shape[::-1], Image.Resampling.LANCZOS))
            out = self.folder / str(len(self.asked))
            out.mkdir()
            Image.fromarray(np.where(gone[..., None], ground, small)).resize(size, Image.Resampling.LANCZOS).save(out / "pass-01.png")
            self.asked.append((s["id"], seed))
            reports[s["id"]], dirs[s["id"]] = {"state": "ok"}, out
        return reports, dirs


def scene():
    """Four discs: `a` and `b` nearly touch, so do `c` and `d`; nothing covers anything. Behind `d` lies a bench that leaves last."""
    ground = wall("brick", H, W)
    masks = {"a": disc(40, 60, 24, H, W), "b": disc(92, 60, 24, H, W), "c": disc(200, 60, 24, H, W), "d": disc(252, 60, 24, H, W)}
    y, x = np.mgrid[:H, :W]
    masks["bench"] = (np.abs(x - 270) < 40) & (np.abs(y - 88) < 14) & ~masks["d"]
    bench = np.abs(x - 270) < 40
    picture = thing(ground, bench & (np.abs(y - 88) < 14), (90, 60, 30))
    for name, colour in (("a", (200, 70, 60)), ("b", (60, 90, 190)), ("c", (40, 150, 70)), ("d", (190, 150, 40))):
        picture = thing(picture, masks[name], colour)
    rows = [{"name": "wall", "word": "wall", "role": "scene", "mask": ~np.any(list(masks.values()), axis=0)},
            *({"name": n, "word": n, "role": "object", "mask": m} for n, m in masks.items())]
    for r in rows:
        r.update(parent=None, depth=[.1, .2], score=1.0, source="caller")
    over = [("d", "bench"), *((n, "wall") for n in masks)]
    tree = {"schema": "artpipe.parttree/1", "width": W, "height": H, "questions": [], "signs": True,
            "parts": [{"name": r["name"], "word": r["word"], "role": r["role"], "parent": None, "over": [], "say": r["word"]} for r in rows],
            "orders": [{"front": a, "behind": b, "at": [228, 40, 276, 84], "by": "caller", "sure": 1.0} for a, b in over]}
    return picture, ground, rows, tree


class Walk(unittest.TestCase):
    """A caller who goes from stop to stop with `layerise`."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.picture, self.ground, self.rows, self.tree = scene()
        Image.fromarray(self.picture).save(self.root / "in.png")

    def go(self, name, take=None, **more):
        """(report, names of the drawings asked of the model)."""
        import copy

        model = Eraser(self.root, self.ground)
        step = {"id": "s", "kind": "layerise", "input": str(self.root / "in.png"), "look": False, "depth": False, "formats": [], "review_rounds": True, **(take or {}), **more}
        with mock.patch("layer_discover.propose", side_effect=lambda *_, **__: (copy.deepcopy(self.rows), copy.deepcopy(self.tree))), \
                mock.patch("layer_fill_model.render_runner", return_value=model), mock.patch("layer_steps.cutter", return_value=None):
            layer_steps.run_rounds(step, self.root / name, lambda p: Path(p), render=True)
        return json.loads((self.root / name / "report.json").read_text()), [s for s, _ in model.asked]

    def waits(self, report):
        return [t["id"] for t in report["review_round"].get("things") or ()]


class KeptTest(Walk):
    def test_every_answer_goes_from_stop_to_stop_and_a_changed_pick_leaves_the_others(self):
        first, _ = self.go("a")
        at_first = self.waits(first)
        self.assertGreater(len(at_first), 1)
        answer = first["review_round"]["answer"]["take"]
        self.assertEqual({p["thing"] for p in answer["picks"]}, set(at_first))
        second, drawn = self.go("b", answer)
        self.assertFalse(set(at_first) & set(self.waits(second)))
        third, _ = self.go("c", second["review_round"]["answer"]["take"])
        held = third["review_round"]["answer"]["take"]["picks"]
        self.assertLessEqual({p["thing"] for p in answer["picks"]}, {p["thing"] for p in held})
        # Only the changed pick is sent, as the first-time user did. What does not stand on it is not asked again.
        one = next(p for p in second["review_round"]["answer"]["take"]["picks"] if p["thing"] == at_first[0])
        other = {**one, "take": "tight_1"}
        self.assertNotEqual(one["take"], other["take"])
        more, _ = self.go("d", {"resume": second["review_round"]["answer"]["take"]["resume"], "picks": [other]})
        now = {p["thing"]: p for p in more["review_round"]["answer"]["take"]["picks"]}
        self.assertEqual(now[at_first[0]]["take"], "tight_1")
        for name in at_first[1:]:
            self.assertNotIn(name, self.waits(more))
            self.assertEqual(now[name], next(p for p in answer["picks"] if p["thing"] == name))
        self.assertTrue(any("drawn anew" in w for w in more["warnings"]))

    def test_the_answer_file_can_be_planned_as_it_is(self):
        first, _ = self.go("a")
        doc = json.loads(Path(first["review_round"]["send"].split()[2]).read_text())
        step, = doc["steps"]
        self.assertEqual({k: step[k] for k in ("id", "kind", "review_rounds")}, {"id": "s", "kind": "layerise", "review_rounds": True})
        from capabilities.layerise import plan
        plan.validate({**step, "input": "in.png"})
        self.assertEqual(step["picks"], first["review_round"]["answer"]["take"]["picks"])

    def test_going_back_keeps_what_was_said_of_later_rounds(self):
        first, _ = self.go("a")
        report, run = first, 0
        while report["review_round"].get("things"):
            run += 1
            report, _ = self.go(f"n{run}", report["review_round"]["answer"]["take"])
        ledger = json.loads((self.root / f"n{run}" / "steps/rounds/answers.json").read_text())
        said = {p["thing"] for p in ledger["picks"]}
        self.assertEqual(said, {"a", "b", "c", "d", "bench"})
        self.assertEqual([la["round"] for la in report["rounds"]], [1, 2])
        # Back to the start, with one word less: the thing is asked again, all else is as before and nothing is drawn.
        back = str(self.root / f"n{run}" / "steps/rounds/00.json")
        again, drawn = self.go("back", {"resume": back, "picks": [{"round": 2, "thing": "bench", "take": "ask"}]})
        self.assertEqual((self.waits(again), drawn), (["bench"], []))
        self.assertEqual({p["thing"] for p in again["review_round"]["answer"]["take"]["picks"]}, said)
        whole, drawn = self.go("same", {"resume": back})
        self.assertEqual((self.waits(whole), [r["round"] for r in whole["rounds"]], drawn), ([], [1, 2], []))

    def test_what_changed_a_saved_round_is_asked_again_when_that_round_is_done_anew(self):
        report, run = self.go("a")[0], 0
        while report["review_round"]["round"] == 1:
            run += 1
            report, _ = self.go(f"n{run}", report["review_round"]["answer"]["take"])
        at = report["review_round"]["answer"]["take"]["resume"]
        changed, _ = self.go("changed", {"resume": at, "changes": [{"set": "bench", "say": "a low wooden bench"}]})
        ledger = json.loads((self.root / "changed/steps/rounds/answers.json").read_text())
        self.assertEqual([(s["round"], list(s)) for s in ledger["said"]], [(1, ["round", "changes"])])
        less, _ = self.go("less", {"resume": at, "picks": [{"round": 2, "thing": "bench", "take": "whole_1", "sheet": "0" * 8}], "changes": [{"drop": "bench"}]})
        self.assertTrue(less["state"].startswith("finished: 1 round, 4 things lifted"))
        self.assertNotIn("bench", [p["thing"] for p in json.loads((self.root / "less/steps/rounds/answers.json").read_text())["picks"]])     # what was dropped has no answers any more
        back, _ = self.go("back", {"resume": str(self.root / "changed/steps/rounds/00.json")})
        take = back["review_round"]["answer"]["take"]
        self.assertEqual((back["review_round"]["checkpoint"], take["changes"]), ("steps/rounds/01.json", [{"set": "bench", "say": "a low wooden bench"}]))
        self.assertTrue(any("asked again" in w for w in back["warnings"]))
        on, _ = self.go("on", take)
        self.assertEqual(len(json.loads((self.root / "on/steps/rounds/answers.json").read_text())["said"]), 1)


class MergedTest(unittest.TestCase):
    pick = staticmethod(lambda r, n, t="whole_1", **more: {"round": r, "thing": n, "take": t, "sheet": "1f3a90c2", **more})

    def test_an_answer_changes_only_itself(self):
        saved = {"picks": [self.pick(1, "pipe", shade="wall"), self.pick(2, "hut", shade=[{"at": [1, 2, 3, 4], "of": "wall"}]), self.pick(2, "door"), self.pick(3, "tank")],
                 "again": [{"round": 2, "thing": "door", "say": "a dark doorway"}]}
        got = layer_answers.merged({"resume": "x", "picks": [self.pick(2, "hut", "tight_1", shade=[{"at": [5, 6, 7, 8], "of": "woman"}])]}, saved)
        self.assertEqual([p["thing"] for p in got["picks"]], ["pipe", "hut", "door", "tank"])
        self.assertEqual(got["picks"][1]["shade"], [{"at": [1, 2, 3, 4], "of": "wall"}, {"at": [5, 6, 7, 8], "of": "woman"}])
        self.assertEqual(layer_answers.merged({"picks": [self.pick(1, "pipe", "tight_1")]}, saved)["picks"][0]["shade"], "wall")
        got = layer_answers.merged({"again": [{"round": 2, "thing": "door", "seed": 9}]}, saved)
        self.assertEqual(got["again"], [{"round": 2, "thing": "door", "say": "a dark doorway", "seed": 9}])
        self.assertEqual([p["thing"] for p in got["picks"]], ["pipe", "hut", "tank"])        # new drawings of the door were asked for

    def test_plan_and_run_come_to_the_same(self):
        """The plan merges once and the run once more, from the same saved round."""
        saved = {"picks": [self.pick(1, "pipe"), self.pick(2, "hut")], "again": [{"round": 2, "thing": "door", "say": "a dark doorway"}], "parts": {"woman": {"head": "stay", "foot": "stay"}}}
        for step in ({"picks": [{"round": 1, "thing": "pipe", "take": "ask"}]}, {"again": [{"round": 2, "thing": "door"}]}, {"again": [{"round": 2, "thing": "hut", "seed": 4}]},
                     {"parts": {"woman": {"head": "ask", "hand": {"seed": 3}}}}, {}):
            once = {**step, **layer_answers.merged(step, saved)}
            twice = {**once, **layer_answers.merged(once, saved)}
            self.assertEqual(layer_answers.spoken(once), layer_answers.spoken(twice), step)
        self.assertEqual(layer_answers.spoken({**step, **layer_answers.merged({"parts": {"woman": {"head": "ask"}}}, saved)})["parts"], {"woman": {"foot": "stay"}})
        self.assertNotIn("again", layer_answers.spoken(layer_answers.merged({"again": [{"round": 2, "thing": "door"}]}, saved)))

    def test_what_stands_on_a_changed_pick_is_told_before(self):
        drawn = {"1": {"pipe": {"on": [], "edits": 4}, "cup": {"on": [], "edits": 4}},
                 "2": {"tank": {"on": [], "edits": 4}, "door": {"on": ["tank"], "edits": 4}, "hut": {"on": ["door"], "edits": 4}, "man": {"on": [], "edits": 4}}, "3": {"shed": {"on": [], "edits": 2}}}
        self.assertEqual(layer_answers.stands_on(drawn, {(2, "tank")}, 1), {2: ["door", "hut"], 3: ["shed"]})
        self.assertEqual(layer_answers.stands_on(drawn, {(2, "man")}, 1), {3: ["shed"]})
        self.assertIn("round 2: door, hut; round 3: shed (up to 10 drawings, about 2 min", layer_answers.told_anew(drawn, {(2, "tank")}, 1))
        saved = {"picks": [self.pick(1, "pipe")]}
        same = {"resume": "x", "picks": [self.pick(1, "pipe")]}
        layer_answers.refuse_late(same, saved, 1, "/r/01.json", drawn)
        with self.assertRaisesRegex(ValueError, r"Round 1 was finished.*resume /r/00\.json.*round 2: tank, door, hut, man; round 3: shed"):
            layer_answers.refuse_late({**same, "picks": [self.pick(1, "pipe", "tight_1")]}, saved, 1, "/r/01.json", drawn)

    def test_a_piece_is_found_by_its_place_when_its_number_is_another(self):
        pieces = [{"piece": 4, "box": [10, 10, 30, 30]}, {"piece": 5, "box": [100, 10, 130, 30]}]
        self.assertEqual(layer_answers.renumbered([{"piece": 1, "to": "hut", "at": [101, 10, 130, 31]}, {"piece": 2, "to": "hut", "at": [60, 60, 70, 70]}], pieces), [{"piece": 5, "to": "hut"}])
        self.assertEqual(layer_answers.renumbered([{"piece": 1, "to": "hut", "at": [101, 10, 130, 31]}], pieces, standing={"wall"}), [])

    def test_give_to_and_changes_are_not_combined_and_empty_back_omits_picks(self):
        from capabilities.layerise import plan

        said = [{"round": 1, "give_to": [{"piece": 1, "to": "hut", "at": [10, 10, 30, 30]}]}, {"round": 1, "changes": [{"set": "hut", "say": "a small hut"}]}]
        pieces = [{"piece": 4, "box": [10, 10, 30, 30]}]
        ans = layer_answers.answer({"picks": []}, "/tmp/01.json", None, (), said, pieces, standing={"hut", "wall"})
        self.assertIn("give_to", ans["take"])
        self.assertNotIn("changes", ans["take"])
        plan.validate(layer_answers.whole_step({"id": "s", "kind": "layerise", "input": "in.png", "review_rounds": True}, ans["take"])["steps"][0])
        self.assertNotIn("picks", ans["back"])
        plan.validate(layer_answers.whole_step({"id": "s", "kind": "layerise", "input": "in.png", "review_rounds": True}, ans["back"])["steps"][0])

    def test_reseeded_and_corrupt_answers_are_handled_safely(self):
        saved = {"seed": 17, "fill": "auto", "picks": [self.pick(1, "pipe"), {"round": 1, "thing": "cup", "take": "alone_2"}, {"round": 1, "thing": "mug", "take": "seen"}]}
        self.assertEqual(layer_answers.reseeded({"seed": 99}, saved), ["seed"])
        self.assertEqual(layer_answers.reseeded({"edit_model": "flux2-klein-4b"}, saved), ["edit_model"])
        got = layer_answers.merged({"resume": "x", "seed": 99}, saved)
        self.assertEqual([(p["thing"], p["take"]) for p in got["picks"]], [("pipe", "whole_1"), ("mug", "seen")])
        self.assertIn("seed changed", layer_answers.told_reseeded({"1": {"pipe": {"on": [], "edits": 4}}}, ["seed"], 0))
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "00.json"
            ckpt.write_text("{}", encoding="utf-8")
            ans_path = Path(td) / layer_answers.FILE
            for payload in ("{broken", "", "[]", '{"picks": "bad", "said": [123], "drawn": {"notint": "bad"}, "parts": "bad"}'):
                ans_path.write_text(payload, encoding="utf-8")
                notes = []
                got = layer_answers.beside(ckpt, notes=notes)
                self.assertIsInstance(got, dict)
                self.assertTrue(notes, payload)
                self.assertEqual(layer_answers.waits_for(got.get("said"), 0), [])
                self.assertEqual(layer_answers.stands_on(got.get("drawn"), {(1, "a")}, 0), {})


class AuditRegressionsTest(Walk):
    def test_changing_one_thing_does_not_redraw_disjoint_pair_and_no_bogus_future_warning(self):
        r, step_i = self.go("r0")[0], 0
        while r["review_round"].get("things"):
            step_i += 1
            r, _ = self.go(f"r{step_i}", r["review_round"]["answer"]["take"])
        ledger = json.loads((self.root / f"r{step_i}/steps/rounds/answers.json").read_text())
        pick_a = next(p for p in ledger["picks"] if p["thing"] == "a")
        other_a = {**pick_a, "take": "tight_1" if pick_a["take"] != "tight_1" else "whole_1"}
        r_back, drawn = self.go("back_a", {"resume": str(self.root / f"r{step_i}/steps/rounds/00.json"), "picks": [other_a]})
        self.assertEqual(self.waits(r_back), ["b"])
        self.assertEqual(len(drawn), 4)
        self.assertFalse(any("No round 2 lifted 'bench'" in w for w in r_back["warnings"]))

    def test_declined_reoffered_changes_and_hardlinked_shared_folder(self):
        import layer_saves

        rep, run = self.go("a")[0], 0
        while rep["review_round"]["round"] == 1:
            run += 1
            rep, _ = self.go(f"n{run}", rep["review_round"]["answer"]["take"])
        at = rep["review_round"]["answer"]["take"]["resume"]
        self.go("changed", {"resume": at, "changes": [{"set": "bench", "say": "a low wooden bench"}]})
        back, _ = self.go("back", {"resume": str(self.root / "changed/steps/rounds/00.json")})
        declined = {k: v for k, v in back["review_round"]["answer"]["take"].items() if k != "changes"}
        self.go("declined", declined)
        self.assertEqual(json.loads((self.root / "declined/steps/rounds/answers.json").read_text())["said"], [])

        orig = self.root / "a"
        orig_ans = orig / "steps/rounds/answers.json"
        before_bytes, before_ino = orig_ans.read_bytes(), orig_ans.stat().st_ino
        layer_saves._link_tree(orig, self.root / "shared")
        self.go("shared", rep["review_round"]["answer"]["take"])
        self.assertEqual((orig_ans.read_bytes(), orig_ans.stat().st_ino), (before_bytes, before_ino))

    def test_dropped_shade_owner_and_backtracked_parts_sheet_do_not_crash_plan(self):
        from capabilities.layerise import plan

        r, step_i = self.go("r0")[0], 0
        while r["review_round"].get("things"):
            step_i += 1
            r, _ = self.go(f"r{step_i}", r["review_round"]["answer"]["take"])
        ckpt0 = self.root / f"r{step_i}/steps/rounds/00.json"
        ans_path = self.root / f"r{step_i}/steps/rounds/answers.json"
        ans = json.loads(ans_path.read_text())
        for p in ans["picks"]:
            if p["thing"] == "a":
                p["shade"] = "bench"
        ans["parts"] = {"ghost_person": "whole", "d": {"arm_right": {"take": 1, "sheet": "deadbeef"}}}
        ans_path.write_text(json.dumps(ans))
        doc0 = json.loads(ckpt0.read_text())
        for k, v in doc0["state"]["$dict"]:
            if k == "tree":
                for tk, tv in v["$dict"]:
                    if tk == "parts":
                        for p in tv:
                            if dict(p["$dict"]).get("name") == "d":
                                p["$dict"].append(["role", "character"])
        ckpt0.write_text(json.dumps(doc0))

        # Resuming with drop bench and inherited ghost_person + backtracked parts sheet validates cleanly.
        step = {"id": "s", "kind": "layerise", "input": str(self.root / "in.png"), "resume": str(ckpt0), "changes": [{"drop": "bench"}], "look": True}
        resumed = plan.resumed_settings(step, ckpt0)
        self.assertNotIn("ghost_person", resumed.get("parts") or {})
        self.assertNotIn("shade", next(p for p in resumed["picks"] if p["thing"] == "a"))
        plan.validate(resumed)
        plan.validate_tree_changes(resumed, lambda p: Path(p))
        # Seed change is plainly named in plan estimate.
        reseeded = plan.resumed_settings({"id": "s", "kind": "layerise", "input": str(self.root / "in.png"), "resume": str(ckpt0), "seed": 99}, ckpt0)
        self.assertIn("seed changed", plan._estimate(reseeded, resolve=lambda p: Path(p)))
        # Explicitly caller-typed dead shade owner is still rejected at plan time.
        bad_shade = plan.resumed_settings({"id": "s", "kind": "layerise", "input": str(self.root / "in.png"), "resume": str(ckpt0), "look": True,
                                           "picks": [{"round": 1, "thing": "a", "take": "whole_1", "sheet": "1f3a90c2", "shade": "no_such_thing"}]}, ckpt0)
        with self.assertRaisesRegex(ValueError, r"no_such_thing"):
            plan.validate_tree_changes(bad_shade, lambda p: Path(p))


if __name__ == "__main__":
    unittest.main()
