"""What must be known before anything is painted: cloth beneath a worn thing, and covers nobody named. Masks only."""
from __future__ import annotations

import itertools
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import layer_paint  # noqa: E402
import layer_rounds  # noqa: E402
import layer_signs as signs_  # noqa: E402

H, W = 400, 300


def box(x0, y0, x1, y1):
    m = np.zeros((H, W), bool)
    m[y0:y1, x0:x1] = True
    return m


HEAD, FEET = box(120, 20, 180, 80), box(100, 350, 200, 380)
ARMS = box(55, 90, 82, 230) | box(218, 90, 245, 230) | box(55, 90, 245, 115)
LEGS = box(100, 220, 145, 355) | box(155, 220, 200, 355)
TRUNK = box(90, 80, 210, 230)
PERSON = HEAD | FEET | ARMS | LEGS | TRUNK


def find(word, mask, score=.9):
    return {"word": word, "score": score, "mask": mask, "source": "watch"}


def outcome(thing, person, finds, *, name="thing", role="object", front=True, told=None):
    """What `note` and `_roots` make of `thing` on a person, both named only in words: (worn, leaves alone, plan)."""
    rgb = np.full((H, W, 3), 128, np.uint8)
    rows = [dict(name="wall", word="wall", role="scene", source="caller", mask=~person & ~thing),
            dict(name="somebody", word="somebody", role="object", source="caller", mask=person & ~thing),
            dict(name=name, word=name, role=role, source="caller", mask=thing, parent="somebody")]
    order = (name, "somebody") if front else ("somebody", name)
    tree = {"width": W, "height": H, "questions": [], "orders": [dict(front=order[0], behind=order[1], by="outline", sure=.97)],
            "parts": [dict(name=r["name"], role=r["role"], parent=r.get("parent"), found="caller") for r in rows]}
    signs_.note(rgb, rows, tree, [find("person", person | thing), *finds])
    if told is not None:
        told.update(rows=rows, tree=tree)
    return rows[2].get("worn"), layer_rounds._roots(rows, tree)[name] == name, layer_rounds.plan(rows, tree)


class OverCloth(unittest.TestCase):
    APRON = box(95, 100, 205, 320)
    SHIRT = TRUNK | ARMS
    TROUSERS = LEGS | box(100, 215, 200, 240)

    def finds(self, *more):
        return [find("shirt", self.SHIRT & ~self.APRON), find("garment", self.TROUSERS & ~self.APRON), *more]

    def test_a_strap_on_an_apron_gets_a_round_of_its_own_before_the_person(self):
        strap = box(95, 200, 205, 212) | box(130, 212, 136, 260)
        told = {}
        worn, alone, plan = outcome(strap, PERSON | self.APRON, self.finds(find("garment", self.APRON), find("apron", self.APRON, .7)), told=told)
        self.assertEqual(("over", True, "apron"), (worn, alone, told["rows"][2]["beneath"]))
        self.assertEqual([["thing"], ["somebody"]], plan["rounds"])
        self.assertEqual({"thing"}, layer_rounds._on_carrier(told["rows"], told["tree"]))
        self.assertEqual(4 + 4, plan["edits"])                # both leave with four drawings, the thin strap too
        self.assertGreater(plan["edits"], outcome(strap, PERSON | self.APRON, [])[2]["edits"])
        for more, alone in ((self.finds(find("garment", self.APRON)), True), ([], False)):       # `item` alone does not take it off
            self.assertEqual(alone, outcome(strap, PERSON | self.APRON, more, role="item")[1])

    def test_innermost_clothes_named_only_in_words_stay_on(self):
        coat = box(70, 85, 125, 330) | box(175, 85, 230, 330)
        between = box(125, 215, 175, 345)                    # trousers seen between the two halves of an open coat
        outfit = PERSON & ~HEAD | coat | between
        for name, thing, person, finds in (
                ("trousers", LEGS | box(100, 215, 200, 240), PERSON, [find("shirt", self.SHIRT), find("trousers", self.TROUSERS), find("shoes", FEET)]),
                ("trousers no finder knows", LEGS | box(100, 215, 200, 240), PERSON, [find("shirt", self.SHIRT), find("clothing", self.SHIRT | self.TROUSERS)]),
                ("shirt", self.SHIRT, PERSON, [find("shirt", self.SHIRT), find("trousers", self.TROUSERS)]),
                ("dress", box(90, 80, 210, 300), PERSON | box(90, 80, 210, 300), [find("dress", box(90, 80, 210, 300))]),
                ("swimsuit", box(95, 100, 205, 240), PERSON, [find("swimsuit", box(95, 100, 205, 240), .5)]),
                ("shorts", box(98, 215, 202, 280), PERSON, [find("shorts", box(98, 215, 202, 280)), find("shirt", TRUNK)]),
                ("trousers in a coat", between, PERSON | coat, [find("coat", coat), find("trousers", between)]),
                ("trousers in a coat, coat found alone", between, PERSON | coat, [find("coat", coat)]),
                ("trousers in a coat, found as one outfit", between, PERSON | coat, [find("clothing", outfit)]),
                ("a shirt in a jacket, found as one", box(128, 85, 172, 215), PERSON, [find("clothing", TRUNK | ARMS)])):
            for front in (True, False):
                with self.subTest(name, front=front):
                    told = {}
                    worn, alone, plan = outcome(thing, person, finds, front=front, told=told)
                    self.assertNotEqual("over", worn)
                    self.assertFalse(alone)
                    self.assertEqual([["somebody"]], plan["rounds"])
                    if front:
                        self.assertEqual(["worn"], [q["why"] for q in signs_.questions(told["rows"], told["tree"])])
                        self.assertIn(layer_rounds.WORN, signs_.words(told["rows"], told["tree"])[0])

    def test_two_garments_skin_or_an_unsure_find_do_not_settle_it(self):
        belt = box(100, 218, 200, 230)
        two = [find("shirt", TRUNK & ~belt & box(0, 0, W, 224)), find("trousers", self.TROUSERS & box(0, 224, W, H))]
        self.assertEqual("open", outcome(belt, PERSON, two)[0])
        strap = box(95, 200, 205, 212)
        self.assertEqual("open", outcome(strap, PERSON | self.APRON, self.finds(find("garment", self.APRON, .5)))[0])
        self.assertEqual("open", outcome(strap, PERSON | self.APRON, self.finds(find("garment", self.APRON & ~strap)))[0])     # a gap where it lies: nothing says it runs on beneath
        watch = box(55, 200, 82, 212)
        self.assertEqual("open", outcome(watch, PERSON, [find("shirt", TRUNK)])[0])

    def test_what_the_finder_leaves_out_of_the_person_is_carried_all_the_same(self):
        belt = box(100, 218, 200, 230)
        two = [find("shirt", TRUNK & ~belt & box(0, 0, W, 224)), find("trousers", self.TROUSERS & box(0, 224, W, H))]
        crate = box(100, 130, 200, 200)
        for thing, finds, parent, alone in ((belt, two, "somebody", False), (crate, [*two, find("object in the hands", crate)], None, True),
                                            (crate, [find("swimsuit", crate, .4), find("object in the hands", crate)], "somebody", False)):
            rows = [dict(name="wall", role="scene", source="caller", mask=~PERSON), dict(name="somebody", role="object", source="caller", mask=PERSON & ~thing),
                    dict(name="thing", role="object", source="caller", mask=thing)]
            tree = {"questions": [], "orders": [dict(front="thing", behind="somebody", by="outline", sure=.97)], "parts": [{"name": r["name"], "role": r["role"]} for r in rows]}
            signs_.note(np.full((H, W, 3), 128, np.uint8), rows, tree, [find("person", PERSON), *finds])
            self.assertEqual((parent, alone), (tree["parts"][2].get("parent"), layer_rounds._roots(rows, tree)["thing"] == "thing"))
            self.assertEqual(not alone, bool(signs_.questions(rows, tree)))
            self.assertEqual({"thing"} if alone else set(), layer_rounds._on_carrier(rows, tree))     # held before a named person: four drawings too

    def test_what_hangs_on_a_belt_lies_on_the_person_all_the_same(self):
        belt = box(90, 200, 210, 215) | box(45, 200, 90, 260) | box(210, 200, 255, 260)       # its bags hang beside the person
        shirt, strap = box(90, 80, 210, 200), box(120, 90, 135, 190)
        cloth = [find("clothing", shirt), find("trousers", LEGS | box(90, 215, 210, 230))]
        for name, mask, over, stays in (("shirt", shirt, None, True), ("strap", strap, "clothing", False)):
            for first, worn in ((0, False), (1, False), (0, True)):
                with self.subTest(name, first=first, worn=worn):
                    rows = [dict(name="wall", word="wall", role="scene", source="caller", mask=~PERSON & ~belt),
                            dict(name="somebody", word="somebody", role="object", source="caller", mask=PERSON & ~belt & ~mask),
                            dict(name="belt", word="belt", role="item", source="caller", mask=belt, **({"beneath_say": "trousers"} if worn else {})),
                            dict(name=name, word=name, role="item", source="caller", mask=mask, parent="belt", **({"beneath_say": over} if over else {}))]
                    tree = {"width": W, "height": H, "questions": [], "orders": [dict(front=a, behind="somebody", by="outline", sure=.97) for a in ("belt", name)],
                            "parts": [dict(name=r["name"], role=r["role"], parent=r.get("parent"), found="caller") for r in rows]}
                    rows = [*rows[:2], *rows[2:][::-1]] if first else rows
                    signs_.note(np.full((H, W, 3), 128, np.uint8), rows, tree, [find("person", PERSON), *cloth])
                    row = next(r for r in rows if r["name"] == name)
                    self.assertEqual("open" if stays else "over", row.get("worn"))
                    self.assertEqual(stays, name in signs_.staying(rows, tree))
                    of, says = (next(r for r in rows if r["name"] == "belt").get(k) for k in ("parent", "worn"))
                    self.assertEqual(("somebody", True) if worn else (None, False), (of, says == "over"))        # once the caller says it is worn
                    if stays:
                        self.assertNotEqual("belt", layer_rounds._roots(rows, tree)[name])
                        self.assertNotIn(name, sum(layer_rounds.plan(rows, tree)["rounds"], []))

    def test_what_is_no_person_gives_every_named_cover_its_own_round_but_no_real_part(self):
        rgb, crate, rope = np.full((H, W, 3), 128, np.uint8), box(60, 100, 240, 300), box(60, 180, 240, 196)
        for more, rounds in (({}, [["rope"], ["crate"]]), ({"part": "lid"}, [["crate"]]), ({"source": "vocabulary"}, [["crate"]])):
            rows = [dict(name="wall", role="scene", source="caller", mask=~crate), dict(name="crate", role="object", source="caller", mask=crate & ~rope),
                    {**dict(name="rope", role="object", source="caller", mask=rope, parent="crate"), **more}]
            tree = {"questions": [], "orders": [dict(front="rope", behind="crate", by="outline", sure=.97)],
                    "parts": [{k: r[k] for k in ("name", "role", "parent", "part") if k in r} for r in rows]}
            signs_.note(rgb, rows, tree, [find("object", crate)])
            self.assertEqual(rounds, layer_rounds.plan(rows, tree)["rounds"])
            self.assertEqual([], signs_.words(rows, tree))


class Gate(unittest.TestCase):
    """No way round the question what lies beneath a worn thing."""
    SHIRT, TROUSERS = OverCloth.SHIRT, OverCloth.TROUSERS
    BELT = box(100, 218, 200, 230)

    def two(self):
        return [find("shirt", self.SHIRT & ~self.BELT & box(0, 0, W, 224)), find("trousers", self.TROUSERS & ~self.BELT & box(0, 224, W, H))]

    def told(self, thing, finds, *, role="object", over=None, by="outline", person=PERSON, more=()):
        """(rows, tree) after `note`: the thing on a named person."""
        rows = [dict(name="wall", role="scene", source="caller", mask=~person & ~thing), *more,
                dict(name="somebody", role="object", source="caller", mask=person & ~thing & ~np.any([m["mask"] for m in more] or [person & False], axis=0)),
                dict(name="thing", role=role, source="caller", mask=thing, parent="somebody", **({"beneath_say": over} if over else {}))]
        tree = {"questions": [], "orders": [dict(front="thing", behind=r["name"], by=by, sure=.97) for r in rows[1:-1]],
                "parts": [{k: r[k] for k in ("name", "role", "parent") if k in r} for r in rows]}
        signs_.note(np.full((H, W, 3), 128, np.uint8), rows, tree, [find("person", person), *finds])
        return rows, tree

    def alone(self, rows, tree, name="thing"):
        return any(name in names for names in layer_rounds.plan(rows, tree)["rounds"])

    def test_neither_role_nor_order_takes_off_what_lies_on_no_garment(self):
        for role in ("object", "item", "clothing"):
            for by in ("outline", "caller"):
                rows, tree = self.told(self.SHIRT, [find("shirt", self.SHIRT), find("trousers", self.TROUSERS)], role=role, by=by)
                with self.subTest(role, by=by):
                    self.assertFalse(self.alone(rows, tree))
                    asked = signs_.questions(rows, tree)
                    self.assertEqual(role != "clothing" or by == "caller", bool(asked))      # clothes nobody asked to take off are no news
                    for q in asked:
                        self.assertIn("docs/artpipe/SIX-STEPS.md", q["ask"])

    def test_two_ordered_garments_need_the_finder_too(self):
        coat = box(70, 85, 125, 330) | box(175, 85, 230, 330)
        shirt = box(125, 85, 175, 230)
        under = dict(name="under", role="clothing", source="caller", mask=shirt, parent="somebody")
        for finds, leaves in (([], False), ([find("shirt", shirt), find("coat", coat), find("trousers", box(125, 230, 175, 345))], True),
                              ([find("shirt", shirt, .2), find("coat", coat)], False)):
            rows, tree = self.told(coat, finds, role="clothing", person=PERSON | coat, more=[dict(under)])
            self.assertEqual(leaves, self.alone(rows, tree))

    def test_a_garment_named_beneath_has_to_be_seen_there(self):
        for over, finds, leaves in (("shirt", self.two(), True), ("blouse", [*self.two(), find("blouse", self.two()[0]["mask"])], True), ("blouse", self.two(), False),
                                    ("skin", [*self.two(), find("skin", HEAD)], False), ("shirt", [], False), (None, self.two(), False)):
            with self.subTest(over, finds=len(finds)):
                rows, tree = self.told(self.BELT, finds, over=over)
                self.assertEqual(leaves, self.alone(rows, tree))
        for role, thing, over in (("item", self.SHIRT, "trousers"), ("object", LEGS | box(100, 215, 200, 240), "shirt"), ("item", box(98, 215, 202, 280), "shirt")):
            rows, tree = self.told(thing, [find("shirt", self.SHIRT & ~thing), find("trousers", self.TROUSERS & ~thing), find("garment", thing)], role=role, over=over)
            self.assertFalse(self.alone(rows, tree))        # what hangs below or above it is not beneath it

    def test_a_belt_with_bags_is_judged_by_its_strip_and_a_coat_is_none(self):
        belt = box(90, 200, 210, 215) | box(45, 200, 90, 260) | box(210, 200, 255, 260)
        coat, trousers = TRUNK | box(80, 200, 220, 300) | ARMS, LEGS | box(90, 215, 210, 230)
        rgb = np.full((H, W, 3), 128, np.uint8)
        look = lambda thing, garment, *more: signs_.named_beneath(rgb, thing, PERSON & ~thing, [find("trousers", garment), *more], garment)  # noqa: E731
        self.assertTrue(look(belt, trousers, find("clothing", TRUNK & ~box(0, 200, W, H))))
        self.assertFalse(look(belt, trousers))                                         # nothing but skin above it
        self.assertFalse(look(coat, LEGS & ~coat))
        self.assertIsNone(signs_._strip(coat, 30))

    def test_what_is_no_clothing_leaves_when_asked(self):
        glasses = box(125, 40, 175, 52)
        for finds, role, leaves in (([find("glasses", glasses)], "item", True), ([find("glasses", glasses)], "object", False), ([], "item", False),
                                    ([find("glasses", glasses), find("clothing", glasses, .3)], "item", False)):
            rows, tree = self.told(glasses, finds, role=role)
            self.assertEqual(leaves, self.alone(rows, tree))
            asked = [q["ask"] for q in signs_.questions(rows, tree)]
            self.assertEqual([] if leaves else ["role `item`" if role == "object" else "SIX-STEPS"], [next(w for w in ("role `item`", "SIX-STEPS") if w in q) for q in asked])

    def test_what_an_animal_wears_comes_off_when_named(self):
        collar = box(120, 82, 180, 92)
        for finds, leaves in (([find("animal", PERSON)], True), ([], False), ([find("animal", PERSON), find("person", PERSON, .2)], False)):
            rows = [dict(name="wall", role="scene", source="caller", mask=~PERSON), dict(name="dog", role="character", source="caller", mask=PERSON & ~collar),
                    dict(name="collar", role="object", source="caller", mask=collar, parent="dog")]
            tree = {"questions": [], "orders": [dict(front="collar", behind="dog", by="outline", sure=.97)], "parts": [{k: r[k] for k in ("name", "role")} for r in rows]}
            signs_.note(np.full((H, W, 3), 128, np.uint8), rows, tree, finds)
            self.assertEqual(leaves, self.alone(rows, tree, "collar"))

    def test_a_person_only_the_watch_words_show_keeps_its_clothes(self):
        strap = box(95, 200, 205, 212)
        for role in ("object", "item", "clothing"):
            for finds, leaves in (([], False), ([find("apron", OverCloth.APRON), find("shirt", self.SHIRT & ~OverCloth.APRON)], True)):
                rows = [dict(name="rest", role="scene", source="vocabulary", mask=~strap), dict(name="strap", role=role, source="caller", mask=strap)]
                tree = {"questions": [], "orders": [dict(front="strap", behind="rest", by="outline", sure=.97)], "parts": [{k: r[k] for k in ("name", "role")} for r in rows]}
                signs_.note(np.full((H, W, 3), 128, np.uint8), rows, tree, [find("person", PERSON | OverCloth.APRON), *finds])
                self.assertEqual(([["strap"]] if leaves else [], ["strap"][:not leaves and role != "clothing"]),
                                 (layer_rounds.plan(rows, tree)["rounds"], [q["about"][0] for q in signs_.questions(rows, tree)]))
        self.assertEqual([], layer_rounds.plan([{**rows[1], "worn": "open"}], {"parts": [], "orders": []})["rounds"])      # nor without a ground

    def test_the_order_of_the_rows_says_nothing(self):
        belt, got = box(98, 196, 198, 212), []
        for names in (("P1", "P2"), ("P2", "P1")):
            rows = [*(dict(name=n, role="character", source="caller", mask=PERSON & ~belt) for n in names), dict(name="belt", role="object", source="caller", mask=belt)]
            tree = {"questions": [], "orders": [], "parts": [{k: r[k] for k in ("name", "role")} for r in rows]}
            signs_.note(np.full((H, W, 3), 128, np.uint8), rows, tree, [find("person", PERSON)])
            got.append((rows[-1]["parent"], layer_rounds.plan(rows, tree)["rounds"]))
        self.assertEqual(got[0], got[1])

    def finished(self, **facts):
        import layerset
        out = layerset.LayerSet(W, H, profile="scene", source={"kind": "layerise", "step": "rounds"})
        made = np.where(PERSON, 1, 0).astype(np.uint8)
        for z, (n, mask) in enumerate((("wall", np.ones((H, W), bool)), ("somebody", PERSON), ("coat", self.SHIRT))):
            rgba = np.dstack([np.full((H, W, 3), 60 * z + 40, np.uint8), np.where(mask, 255, 0).astype(np.uint8)])
            out.add(n, rgba, z=float(z), role="element", made=made if n != "coat" else None, ways=[{"how": "edit", "seed": 1}] if n != "coat" else None)
        out.tree = {"signs": True, "orders": [], "parts": [{"name": "wall", "role": "scene"}, {"name": "somebody", "role": "character"},
                                                           {"name": "coat", "role": "clothing", "parent": "somebody", "found": "caller", **facts}]}
        return out

    def test_redo_asks_the_same(self):
        sent = []

        def paint(picture, things, **_):
            sent.append({t["id"]: int(t["mask"].sum()) for t in things})
            raise InterruptedError
        with mock.patch.object(layer_paint, "hidden", side_effect=paint):
            for facts, target in (({"worn": "open"}, "somebody"), ({}, "somebody")):
                layers = self.finished(**facts)
                with self.assertRaisesRegex(ValueError, "not painted again beneath coat.*SIX-STEPS"):
                    layer_rounds.redo(layers, layers.tree, [{"name": target}], runner=lambda *a: None)
            self.assertEqual([], sent)
            layers = self.finished(worn="over")
            self.assertRaises(InterruptedError, layer_rounds.redo, layers, layers.tree, [{"name": "somebody"}], runner=lambda *a: None)
            self.assertEqual({"coat": int(self.SHIRT.sum())}, sent.pop())
            layers = self.finished(worn="open")             # behind the whole person all that it wears leaves with it, as one
            self.assertRaises(InterruptedError, layer_rounds.redo, layers, layers.tree, [{"name": "wall"}], runner=lambda *a: None)
            self.assertEqual({"somebody": int(PERSON.sum())}, sent.pop())

    def test_other_ways_to_paint_ask_the_same(self):
        import layer_work
        layers = self.finished(worn="open")
        for do in ("whole", "hidden"):
            with tempfile.TemporaryDirectory() as tmp, self.assertRaisesRegex(layer_work.Refused, "SIX-STEPS"):
                layer_work.run(layers, layers.composite(), do, "somebody", runner=lambda *a: self.fail("drawn"), dest=tmp, **({"covers": ["coat"]} if do == "whole" else {}))
        self.assertEqual((["coat"], {}, []), layer_rounds.leaving(self.finished(worn="over"), "somebody", ["coat"]))
        layers = self.finished(worn="open")
        layers.source = {"kind": "figure"}                  # a set of the character way has its own checks
        self.assertEqual((["coat"], {}, []), layer_rounds.leaving(layers, "somebody", ["coat"]))

    def fill(self, given, tmp, draw=None, **step):
        """What `layerfill` does with the saved set. `draw` stands for the model."""
        import layer_fill_shared
        import layer_steps
        draw = draw or mock.Mock(side_effect=AssertionError("drawn"))
        path = given.save(Path(tmp) / "in")
        with mock.patch.object(layer_fill_shared, "fill_behind", draw), mock.patch.object(layer_fill_shared, "rejoin_behind", draw):
            return layer_steps.run_fill({"id": "f", "kind": "layerfill", "layerset": str(path), "look": False, **step}, Path(tmp) / "out", Path)

    def test_no_way_of_a_fill_draws_beneath_what_stays(self):
        from PIL import Image
        for facts, source in (({"worn": "open"}, "rounds"), ({}, None)):            # a set that does not say how it was made is asked too
            layers = self.finished(**facts)
            layers.source = {"step": source} if source else {}
            layers.tree["signs"] = True
            picture = layers.composite()
            with tempfile.TemporaryDirectory() as tmp:
                saved = Path(tmp) / "saved"
                saved.mkdir()
                Image.fromarray(picture[..., :3]).save(saved / "draft.png")
                failed = [{"id": "whole_1", "edit_model": "klein-4b", "stage": "stage", "prompt": "Remove the coat.", "seed": 17}]
                ways = {"one": ({"layer": "coat"}, None), "several": ({"layers": ["coat", "somebody"]}, None),
                        "chosen": ({"choose": "whole_1"}, {"layer": "coat", "candidate_files": {"coat": {"whole_1": "draft.png"}}}),
                        "chosen by name": ({"choose": {"coat": "whole_1"}}, {"layer": "wall", "candidate_files": {"coat": {"whole_1": "draft.png"}}}),
                        "gone on": ({"choose": "whole_1"}, {"sequence": {"current": "somebody", "remaining": ["coat"]}, "candidate_files": {"somebody": {"whole_1": "draft.png"}}}),
                        "drawn again": ({"redraw": "failed"}, {"layer": "coat", "failed_drafts": {"coat": failed}})}
                for name, (step, doc) in ways.items():
                    if doc:
                        (saved / "fill.json").write_text(json.dumps(doc))
                        step = {**step, "proposals": str(saved)}
                    with self.subTest(name, source=source), self.assertRaisesRegex(ValueError, "beneath coat.*SIX-STEPS"):
                        self.fill(layers, tmp, **step)
                    self.assertFalse((Path(tmp) / "out/layerset.json").exists())
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(InterruptedError):     # over a garment it draws as before
            self.fill(self.finished(worn="over"), tmp, mock.Mock(side_effect=InterruptedError), layer="coat")

    def test_a_draft_is_asked_where_it_is_made(self):
        import layer_fill_shared
        layers, coat = self.finished(worn="open"), self.SHIRT
        picture = layers.composite()[..., :3]

        @signs_.entry
        def work(thing):
            signs_.hold(layers)
            layer_fill_shared.fill_behind(picture, thing, "thing", runner=mock.Mock(side_effect=InterruptedError))
        self.assertRaisesRegex(ValueError, "beneath coat.*SIX-STEPS", work, coat)
        self.assertEqual({}, signs_.guard().stay)           # it ends with the work
        for thing in (PERSON, box(120, 40, 170, 60)):       # the whole person with what it wears, or something else
            try:
                work(thing)
            except Exception as exc:
                self.assertNotIn("SIX-STEPS", str(exc))

    def test_the_end_compares_only_new_paint_of_a_model_beneath_what_stays(self):
        coat, edge = self.SHIRT, self.SHIRT & ~ndimage.binary_erosion(self.SHIRT, iterations=2)

        @signs_.entry
        def work(layers, change):
            signs_.hold(layers)
            out = layers.copy()
            change(out)
            signs_.guard().compare(out)

        def paint(name, where, **way):
            def change(out):
                la = out.get(name)
                la.rgba, la.made = la.rgba.copy(), la.made.copy()
                la.rgba[where, :3], la.made[where] = 200, len(la.ways) + 1
                la.ways = [*la.ways, way]
            return change
        spot, model = box(115, 135, 135, 155), {"way": "redraw", "engine": "klein-4b"}
        for facts, change, refused in (({"worn": "open"}, paint("somebody", spot, **model), True), ({"worn": "over"}, paint("somebody", spot, **model), False),
                                       ({"worn": "open"}, paint("somebody", spot, way="continue", engine="cpu"), False),
                                       ({"worn": "open"}, paint("somebody", edge, **model), False), ({"worn": "open"}, paint("somebody", ~coat, **model), False),
                                       ({"worn": "open"}, paint("wall", spot, **model), False), ({"worn": "open"}, lambda out: None, False)):
            with self.subTest(str(facts), refused=refused):
                if refused:
                    self.assertRaisesRegex(ValueError, "on somebody beneath coat.*SIX-STEPS", work, self.finished(**facts), change)
                else:
                    work(self.finished(**facts), change)

    def test_a_numbered_place_shows_the_picture_and_never_the_saved_ground(self):
        import layer_matte
        import layer_work
        gap = box(115, 135, 135, 155)
        for soft in (0, 1, 3):
            layers = self.finished(worn="open")
            share = ndimage.gaussian_filter(gap.astype(float), soft)[..., None] if soft else gap[..., None]
            layers.get("coat").rgba[..., :3] = np.rint(160 * (1 - share) + np.array([90, 130, 90]) * share)
            layers.tree["parts"][-1]["open"] = [dict(check="may_open", places=layer_matte.gap_places(gap))]
            picture, before = layers.composite(), layers.copy()
            plate = picture[..., :3].copy()
            plate[box(105, 125, 145, 165)] = (120, 95, 70)
            with tempfile.TemporaryDirectory() as tmp:
                out, _ = layer_work.run(layers, picture, "gaps", "coat", places={"P1": "drop"}, behind=plate, dest=tmp)
            open_ = out.get("coat").alpha == 0
            self.assertEqual(400, int((open_ & gap).sum()))
            np.testing.assert_array_equal(out.get("somebody").rgba[open_ & gap][:, :3], picture[open_ & gap][:, :3])
            self.assertFalse(out.get("somebody").made[open_ & gap].any())
            self.assertFalse(((out.get("somebody").rgba[..., :3] == (120, 95, 70)).all(axis=2)).any())
            self.assertLessEqual(int(np.abs(out.composite().astype(int) - picture).max()), 1)
            np.testing.assert_array_equal(before.get("somebody").rgba, layers.get("somebody").rgba)
            with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(layer_work.CALLS, gaps=lambda w: ("set", self.painted(w.layers, gap), ["somebody"])), \
                    self.assertRaisesRegex(layer_work.Refused, "on somebody beneath coat.*SIX-STEPS"):
                layer_work.run(layers, picture, "gaps", "coat", places={"P1": "drop"}, behind=plate, dest=tmp)

    def painted(self, layers, where):
        out = layers.copy()
        la = out.get("somebody")
        la.rgba = la.rgba.copy()
        la.rgba[where, :3] = (120, 95, 70)
        return out

    def test_a_garment_of_another_person_lies_beneath_nothing(self):
        other, coat = box(240, 65, 299, 370), self.two()[0]["mask"]
        second = dict(name="other", role="character", source="caller", mask=other)
        for theirs, leaves in ((True, False), (False, True)):
            for seen in (True, False):                      # also where so little of the first one shows that the finder does not know the row
                more = [second, *([dict(name="other_coat", word="coat", role="clothing", parent="other", source="caller", mask=coat)] if theirs else [])]
                rows, tree = self.told(self.BELT, [find("person", other), find("coat", coat), self.two()[1]], over="coat", more=more)
                if seen:
                    next(r for r in rows if r["name"] == "somebody")["person"] = True
                    signs_.note(np.full((H, W, 3), 128, np.uint8), rows, tree, [find("person", other), find("person", PERSON), find("coat", coat), self.two()[1]])
                with self.subTest(theirs=theirs, seen=seen):
                    self.assertEqual((leaves, "over" if leaves else "open"), (self.alone(rows, tree), rows[-1]["worn"]))


class Rings(unittest.TestCase):
    def test_the_plan_and_the_painting_settle_a_ring_alike_whatever_was_named_first(self):
        sizes = {"A": box(40, 40, 140, 170), "B": box(40, 40, 150, 180), "C": box(40, 40, 130, 160)}
        for ring in ([("A", "B"), ("B", "A")], [("A", "B"), ("B", "C"), ("C", "A")]):
            for masks in (sizes, dict.fromkeys(sizes, sizes["A"])):
                got = set()
                for names in itertools.permutations(sorted({n for e in ring for n in e})):
                    rows = [dict(name=n, role="object", source="caller", mask=masks[n]) for n in names]
                    tree = {"parts": [dict(name=n, role="object") for n in names], "orders": [dict(front=a, behind=b, by="caller") for a, b in ring]}
                    things = [dict(id=n, of=[k], mask=masks[n], over=[b for a, b in ring if a == n]) for k, n in enumerate(names)]
                    plan, painted = layer_rounds.plan(rows, tree)["rounds"], [t["id"] for t in layer_paint._front_first(things, things)]
                    self.assertEqual([n for r in plan for n in r], painted)
                    got.add((str(plan), str(painted), str(layer_rounds.plan(rows, {**tree, "orders": []})["rounds"])))
                self.assertEqual(1, len(got))
                self.assertEqual("B" if masks is sizes else "A", painted[0])        # the larger in front, then the place, then the name

    def test_what_a_ring_covers_waits_for_it_and_what_covers_a_ring_comes_first(self):
        import layer_order
        above = {"lid": set(), "A": {"B", "lid"}, "B": {"A"}, "under": {"A"}}
        got, left = [], list(above)
        while left:
            got.append(sorted(layer_order.free(left, above, {n: k for k, n in enumerate(above)})))
            left = [n for n in left if n not in got[-1]]
        self.assertEqual([["lid"], ["A"], ["B", "under"]], got)

    def test_all_that_needs_drawings_of_its_own_gets_them(self):
        small = [dict(id=f"t{k}", alone=True, mask=box(10 * k, 10, 10 * k + 5, 20)) for k in range(5)]
        big = [dict(id=f"b{k}", mask=box(0, 100 + 50 * k, 200, 140 + 50 * k)) for k in range(4)]
        self.assertEqual((5, 3, 3), tuple(len(layer_paint.large(t)) for t in (small + big, big, small[:1] + big)))


class Depth(unittest.TestCase):
    """Depth only helps. Nothing about it stops a run."""
    def lay(self, estimate, **step):
        import layer_depth
        import layer_discover
        import layer_steps
        from PIL import Image

        seen = {}

        def propose(path, *, depth, **_):
            seen.update(depth=depth)
            return [], {"width": W, "height": H, "signs": True, "parts": [], "orders": [], "questions": [], "words": []}
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(layer_depth, "estimate", side_effect=estimate) as est, \
                mock.patch.object(layer_discover, "propose", side_effect=propose):
            rgb = np.random.default_rng(1).normal(128, 12, (H, W, 3)).clip(0, 255).astype(np.uint8)
            Image.fromarray(rgb).save(Path(tmp) / "in.png")
            layer_steps.run_rounds(dict(id="t", kind="layerise", input=str(Path(tmp) / "in.png"), fill="cpu", look=False, elements=["strap"], **step), Path(tmp) / "out", Path)
            return seen["depth"], est.call_count, json.loads((Path(tmp) / "out/report.json").read_text())

    def test_missing_weights_are_told_once_with_the_command(self):
        depth, asked, report = self.lay(FileNotFoundError("models/depth/model.safetensors not found"))
        self.assertEqual((1, .5, .5), (asked, depth.min(), depth.max()))
        told = [w for w in report["warnings"] if "depth map" in w]
        self.assertEqual(1, len(told))
        self.assertIn("model.safetensors not found", told[0])
        self.assertIn("./art install --component depth-v2-small", told[0])

    def test_a_model_that_breaks_off_is_told_once_and_the_work_goes_on(self):
        for error in (RuntimeError("out of memory"), ValueError("bad shape")):
            depth, asked, report = self.lay(error)
            self.assertEqual((1, .5, .5), (asked, depth.min(), depth.max()))
            told = [w for w in report["warnings"] if "depth map" in w]
            self.assertEqual(1, len(told))
            self.assertIn(f"was not made ({type(error).__name__}: {error})", told[0])
            self.assertNotIn("install", told[0])

    def test_a_map_with_steps_counts_and_one_without_does_not(self):
        steps, slope = np.where(TRUNK, .8, .2).astype(np.float32), np.linspace(0, 1, H, dtype=np.float32)[:, None].repeat(W, 1)
        for made, kept in ((steps, True), (slope, False), (steps * 0, False)):
            depth, asked, report = self.lay(lambda *_, **__: [made.copy()])
            self.assertEqual(kept, np.array_equal(depth, made))
            self.assertGreaterEqual(asked, 1)
            self.assertEqual(asked, report["spent"]["depth"])
            self.assertGreaterEqual(report["spent"]["depth_seconds"], 0)
        self.assertEqual(0, self.lay(AssertionError("asked"), pixel_art=True)[1])
        self.assertEqual(0, self.lay(AssertionError("asked"), depth=False)[1])


class Covered(unittest.TestCase):
    def look(self, cover, finds, more=()):
        rgb = np.full((H, W, 3), (90, 120, 90), np.uint8)
        rgb[PERSON], rgb[cover] = (200, 160, 140), (240, 220, 170)
        rows = [dict(name="rest", role="scene", source="vocabulary", mask=~PERSON | cover), dict(name="somebody", role="object", source="caller", mask=PERSON & ~cover),
                *more]
        tree = {"questions": [], "orders": [], "parts": [{k: r[k] for k in ("name", "role") if k in r} for r in rows]}
        signs_.note(rgb, rows, tree, [find("person", PERSON), *finds])
        return [o for p in tree["parts"] for o in p.get("open") or ()], signs_.words(rows, tree)

    def test_something_unnamed_that_runs_across_is_told_with_the_finders_word_or_the_place(self):
        board = box(40, 180, 110, 200)                       # it cuts a hand from its arm
        points, told = self.look(board, [find("held object", board, .4)])
        self.assertEqual(["covered"], [p["check"] for p in points])
        np.testing.assert_allclose(points[0]["at"], [40, 180, 110, 200], atol=2)
        self.assertIn("the finder sees: held object", told[0])
        self.assertIn(json.dumps({"say": "held object", "at": points[0]["at"]}), told[0])
        points, told = self.look(board, [])
        self.assertEqual(["covered"], [p["check"] for p in points])
        self.assertTrue(175 <= points[0]["at"][1] < points[0]["at"][3] <= 205)
        self.assertNotIn("the finder sees", told[0])

    def test_what_hangs_on_a_worn_thing_is_better_named_with_it(self):
        belt, bag = box(90, 200, 210, 215), box(150, 195, 180, 250)
        for worn in (True, False):
            with self.subTest(worn=worn):
                row = dict(name="belt", word="belt", role="item", source="caller", mask=belt & ~bag, **({"parent": "somebody", "worn": "over", "beneath_say": "trousers"} if worn else {}))
                with mock.patch.object(signs_, "settle", side_effect=lambda view, rows, tree, signs: signs_._groups(rows, view.shape[:2])):
                    points, _ = self.look(bag, [find("bag", bag, .8)], [row])
                said = [p["say"] for p in points if "before it here (the finder sees: bag)" in p["say"] and "part of belt" in p["say"]]
                self.assertEqual(1, len(said), points)
                self.assertEqual(worn, '"part": "bag", "parent": "belt"' in said[0], said[0])

    def test_a_named_cover_and_a_thing_behind_are_no_news(self):
        board = box(40, 180, 110, 200)
        self.assertEqual(([], []), self.look(board, [find("held object", board)], [dict(name="board", role="object", source="caller", mask=board)]))
        behind = box(240, 60, 290, 200) & ~PERSON
        self.assertEqual(([], []), self.look(np.zeros((H, W), bool), [find("object", behind)]))


    def test_fingers_of_a_named_person_across_a_held_thing_are_told(self):
        crate, hand = box(80, 130, 220, 200), box(70, 150, 110, 180)
        for thing, finds, word in ((crate & ~hand, [find("hand", hand)], "hand"), (crate & ~box(120, 130, 130, 200), [], None), (crate, [], "")):
            rows = [dict(name="rest", role="scene", source="vocabulary", mask=~PERSON & ~thing), dict(name="somebody", role="object", source="caller", mask=PERSON & ~thing | hand & ~thing),
                    dict(name="crate", role="object", source="caller", mask=thing)]
            tree = {"questions": [], "orders": [dict(front="crate", behind="somebody", by="outline", sure=.97)], "parts": [{"name": r["name"], "role": r["role"]} for r in rows]}
            signs_.note(np.full((H, W, 3), 128, np.uint8), rows, tree, [find("person", PERSON), find("object in the hands", thing), *finds])
            points = [o for o in tree["parts"][2].get("open") or () if o["check"] == "covered"]
            self.assertEqual(0 if word == "" else 1, len(points))
            if points:
                self.assertIn("a hand of somebody lies on it here" if word else "a part of somebody runs across it", points[0]["say"])
                self.assertIn(json.dumps({**({"say": word} if word else {}), "at": points[0]["at"], "role": "item"}), points[0]["say"])


class Search(unittest.TestCase):
    def test_the_signs_never_become_layers_and_lie_right_in_a_cut_out_view(self):
        ask = signs_.asked([{"word": "coat", "source": "caller", "role": None}])
        self.assertEqual(1, sum(w["word"] == "coat" for w in ask))
        self.assertEqual(set(signs_.WATCH), {w["word"] for w in ask})
        mask = np.zeros((100, 200), np.float32)
        mask[20:40, 50:90] = 1
        finds, signs = signs_.split([{"word": "coat", "source": "caller", "mask": mask}, {"word": "garment", "source": "watch", "mask": mask[::2, ::2]}])
        self.assertEqual((["coat"], ["coat", "garment"]), ([f["word"] for f in finds], [f["word"] for f in signs]))
        for f in signs_.laid(signs, (100, 300, 300, 400), (4096, 2048)):
            self.assertEqual((1024, 512), f["mask"].shape)
            y, x = np.nonzero(f["mask"])
            np.testing.assert_allclose([x.min(), y.min(), x.max(), y.max()], [37.5, 80, 47, 84.5], atol=1)


if __name__ == "__main__":
    unittest.main()
