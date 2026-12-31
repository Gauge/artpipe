"""Several asks for one removal: the model, the caller's own sentence, and how both stay with a draft (`removal_drafts`)."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tools/artpipe"))

import broker_runner
import contract
import joint_under
import layer_fill_model
import layer_fill_shared as lfs
import layer_rounds
import layer_steps
import layer_work
import model_profiles
import own_model
import removal_drafts as rd
import remove_shared
import stay_shift
import steer
from capabilities.layerfill import plan as fill_plan
from capabilities.layerwork import plan as work_plan

POSE = "The figure stands with both hands behind the back; the whole front of the vest is visible."
LONG = "Remove both sleeves and both hands of the figure. The vest now shows its whole front."
THREE = [{}, {"prompt": POSE}, {"edit_model": "flux3-klein", "prompt": LONG}, {"edit_model": "klein-4b"}]


def picture():
    """A red box before a striped wall, its mask and the wall alone."""
    y, x = np.mgrid[:160, :200]
    wall = np.stack([120 + 40 * np.sin(x / 5), 130 + 30 * np.cos(y / 6), 110 + 20 * np.sin((x + y) / 9)], axis=2).astype(np.uint8)
    mask = np.zeros((160, 200), bool)
    mask[60:110, 80:130] = True
    seen = wall.copy()
    seen[mask] = (210, 40, 35)
    return seen, mask, wall


def wall_and_box(seen, mask, wall):
    import layerset

    layers = layerset.LayerSet(200, 160, profile="scene")
    full = np.full(mask.shape, 255, np.uint8)
    layers.add("wall", np.dstack([np.where(mask[..., None], 90, wall).astype(np.uint8), full]), z=0.0, role="background",
               made=mask.astype(np.uint8), ways=[{"way": "continue", "engine": "cpu", "seed": 1}])
    layers.add("box", np.dstack([seen, mask.astype(np.uint8) * 255]), z=1.0)
    layers.tree = {"parts": [{"name": "wall", "word": "wall", "role": "scene", "parent": None}, {"name": "box", "word": "box", "role": "object", "parent": None}],
                   "orders": []}
    return layers, np.dstack([seen, full])


class Card:
    """Brings `drawn` for every step and notes the steps of each load."""

    def __init__(self, folder, drawn):
        self.folder, self.drawn, self.calls = Path(folder), drawn, []

    def __call__(self, steps, seed):
        self.calls.append(steps)
        dirs = {}
        for s in steps:
            dirs[s["id"]] = self.folder / f"{len(self.calls)}_{s['id']}"
            dirs[s["id"]].mkdir(parents=True)
            path = s["files"][0] if s["kind"] == "comfygraph" else s["input"]
            with Image.open(path) as im:
                size = im.size
            drawn = Image.fromarray(self.drawn)
            if Path(path).name.startswith("tight"):
                with Image.open(Path(path).parent / "thing_mask.png") as im:
                    drawn = drawn.crop(lfs.tight_crop_box(np.asarray(im) > 0, self.drawn.shape[:2])[0])
            drawn.resize(size).save(dirs[s["id"]] / "pass-01.png")
        return {s["id"]: {"state": "ok"} for s in steps}, dirs


def words(step):
    if step["kind"] != "comfygraph":
        return step["prompt"]
    return json.loads(Path(step["graph"]).read_text())["7"]["inputs"]["text"]


class Asks(unittest.TestCase):
    def test_what_is_left_out_is_klein_with_the_built_sentence(self):
        self.assertEqual(rd.asks({}), [{"edit_model": "klein-4b"}])
        self.assertEqual(rd.asks({"edit_model": "klein", "prompt": f" {POSE} "}), [{"edit_model": "klein-4b", "prompt": f" {POSE} "}])   # to the letter
        self.assertEqual(rd.asks({"drafts": THREE}), [{"edit_model": "klein-4b"}, {"edit_model": "klein-4b", "prompt": POSE},
                                                      {"edit_model": "flux3-klein", "prompt": LONG}])
        self.assertEqual(rd.models({"edit_model": "klein-9b", "drafts": [{}, {"edit_model": "qwenedit"}]}), ["klein-9b", "qwenedit"])

    def test_wrong_asks_are_named(self):
        for step, says in (({"edit_model": "sdxl"}, "cannot draw a removal"), ({"drafts": []}, "must be a list"),
                           ({"drafts": [{"model": "klein"}]}, "not model"), ({"drafts": [{"prompt": " "}]}, "not empty"),
                           ({"drafts": [{}], "prompt": POSE}, "belongs to one draft"), ({"prompt": POSE, "show_target": "hole"}, "unmarked picture")):
            with self.subTest(step=step), self.assertRaisesRegex(ValueError, says):
                rd.check(step)

    def test_a_sentence_says_which_of_several_removals_it_is_about(self):
        rows = rd.asks({"drafts": [{}, {"prompt": POSE, "for": "arm"}]})
        self.assertEqual(rd.of(rows, "arm", ["arm", "hat"]), [{"edit_model": "klein-4b"}, {"edit_model": "klein-4b", "prompt": POSE}])
        self.assertEqual(rd.of(rows, "hat", ["arm", "hat"]), [{"edit_model": "klein-4b"}])
        self.assertEqual(rd.of(rows[1:], "hat", ["arm", "hat"]), [{"edit_model": "klein-4b"}])
        with self.assertRaisesRegex(ValueError, "Say in `for`"):
            rd.of(rd.asks({"prompt": POSE}), "arm", ["arm", "hat"])
        with self.assertRaisesRegex(ValueError, "removes hat"):
            rd.of(rows, "hat", ["hat"])

    def test_only_a_short_ask_to_the_long_model_is_told_of_the_long_form(self):
        self.assertIn(rd.LONG_EXAMPLE, " ".join(rd.notes({"edit_model": "flux3-klein"})))
        self.assertNotIn(rd.LONG_EXAMPLE, " ".join(rd.notes({"edit_model": "flux3-klein", "prompt": LONG})))
        self.assertEqual(rd.notes({}), [])

    def test_a_large_picture_is_drawn_smaller_and_keeps_its_shape(self):
        for size, content, canvas in (((2048, 1152), (1536, 864), (1536, 864)), ((1536, 1024), (1344, 896), (1344, 896)),
                                      ((1536, 864), (1536, 864), (1536, 864)), ((1000, 750), (1000, 750), (1008, 752)),
                                      ((1701, 1103), (1276, 827), (1280, 832)), ((128, 200), (256, 400), (256, 400))):
            with self.subTest(size=size):
                how = rd.frame("flux3-klein", *size)
                self.assertEqual((how["content"], how["canvas"]), (content, canvas))
        self.assertIsNone(rd.frame("klein-4b", 2048, 1152))
        self.assertEqual(rd.drawn_at("flux3-klein", 1536, 864), {})
        self.assertEqual(rd.drawn_at("flux3-klein", 2048, 1152), {"drawn_at": [1536, 864]})
        big = rd.frame("flux3-klein", 9000, 14000)["content"]
        self.assertLess(big[0] * big[1], 1_400_000)

    def test_a_picture_comes_back_where_it_was(self):
        y, x = np.mgrid[:310, :430]
        seen = np.stack([(x * 255 // 429), (y * 255 // 309), 128 + 60 * np.sin(x / 17) * np.cos(y / 13)], axis=2).astype(np.uint8)
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(rd.NATIVE_PIXELS, {"flux3-klein": 100_000}), \
                mock.patch.object(rd, "SMALLER_PIXELS", 110_000):
            path = Path(folder) / "in.png"
            Image.fromarray(seen).save(path)
            sent, *canvas = rd.framed(path, "flux3-klein", 430, 310)
            self.assertNotEqual(sent, path)
            with Image.open(sent) as im:
                self.assertEqual(im.size, tuple(canvas))
            self.assertTrue(all(side % 16 == 0 for side in canvas))
            with Image.open(rd.unframed(sent, "flux3-klein", 430, 310)) as im:
                back = np.asarray(im).astype(int)
        self.assertEqual(back.shape, seen.shape)
        self.assertLess(np.abs(back - seen).mean(), 1.0)
        self.assertLess(np.abs(back[-8:, -8:] - seen[-8:, -8:]).max(), 8)         # the added border has not moved the far corner


class Drawn(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tmp = Path(folder.name)
        self.seen, self.mask, self.wall = picture()

    def fill(self, **more):
        self.card = Card(self.tmp / "card", self.wall)
        return lfs.fill_behind(self.seen, self.mask, "crate", behind="the wall", runner=self.card, stage=self.tmp / "stage", **more)


class SharedFill(Drawn):
    def test_every_ask_is_on_one_sheet_with_its_model_and_its_sentence(self):
        res = self.fill(drafts=[{"edit_model": "flux3-klein", "prompt": LONG}, {}, {"prompt": POSE}, {"edit_model": "flux3-klein"}], show_target="words")
        self.assertEqual(len(self.card.calls), 1)
        models = ["flux3-klein" if s["kind"] == "comfygraph" else "klein-4b" for s in self.card.calls[0]]
        self.assertEqual(sum(a != b for a, b in zip(models, models[1:])), 1)          # one load for each model
        said = {s["id"]: words(s) for s in self.card.calls[0]}
        self.assertEqual((said["whole_1"], said["whole_2"], said["whole_1_d3"], said["whole_2_d3"]), (LONG, LONG, POSE, POSE))
        self.assertTrue(said["whole_1_d2"].startswith("Remove the crate and its shadow"))
        by_id = {c["id"]: c for c in res["candidates"]}
        self.assertEqual((by_id["whole_1"]["engine"], by_id["whole_1"]["prompt"], by_id["whole_1"]["own_words"]), ("flux3-klein", LONG, True))
        self.assertEqual((by_id["whole_1_d3"]["engine"], by_id["whole_1_d3"]["prompt"]), ("klein-4b", POSE))
        self.assertNotIn("own_words", by_id["whole_1_d2"])
        self.assertNotIn("tight_1_d3", by_id)                                         # an own sentence draws the whole picture
        self.assertNotIn(by_id[res["unattended_pick"]]["engine"], rd.ONLY_NAMED)
        with Image.open(res["sheet"]) as sheet, Image.open(lfs.rejoin_behind(res, stage=self.tmp / "again")["sheet"]) as again:
            self.assertEqual(sheet.size, again.size)
        self.assertEqual([(m, s) for m, s, _ in rd.groups(res["candidates"]) if s == POSE], [("klein-4b", POSE)])

    def test_a_joined_again_draft_keeps_model_and_sentence(self):
        res = self.fill(prompt=POSE, edit_model="flux3-klein")
        self.assertEqual((res["prompt_used"], res["prompts_used"]), (POSE, {"words": POSE}))
        again = lfs.rejoin_behind(res, stage=self.tmp / "again")
        self.assertEqual({(c["engine"], c["prompt"]) for c in again["candidates"]}, {("flux3-klein", POSE)})
        self.assertEqual(again["unattended_pick"].split("_")[0], "whole")             # nothing else was drawn, so it may be taken

    def test_painted_holes_stay_with_the_built_sentence(self):
        self.fill(drafts=[{}, {"prompt": POSE}], show_target="both")
        steps = self.card.calls[0]
        self.assertTrue(any(s["id"].startswith("hole") for s in steps))
        self.assertEqual([s["id"] for s in steps if words(s) == POSE], ["whole_1_d2", "whole_2_d2"])
        self.assertTrue(all(Path(s["input"]).name == "source_words.png" for s in steps if words(s) == POSE))

    def test_a_smaller_drawing_is_brought_back_and_says_so(self):
        with mock.patch.dict(rd.NATIVE_PIXELS, {"flux3-klein": 20_000}), mock.patch.object(rd, "SMALLER_PIXELS", 25_000):
            res = self.fill(drafts=[{}, {"edit_model": "flux3-klein", "prompt": LONG}], show_target="words")
            again = lfs.rejoin_behind(res, stage=self.tmp / "again")
        for one in (res, again):
            small = [c for c in one["candidates"] if c.get("drawn_at")]
            self.assertEqual({c["engine"] for c in small}, {"flux3-klein"})
            for c in small:
                with Image.open(c["raw_path"]) as im:
                    self.assertEqual(im.size, (200, 160))
            self.assertEqual(len([n for n in one["region_notes"] if "a little softer" in n]), 1)

    def test_a_usual_call_draws_and_shows_what_it_did(self):
        res = self.fill()
        self.assertEqual([s["id"] for s in self.card.calls[0]][:1], ["whole_1"])
        self.assertFalse(rd.told(res["candidates"]))


class Shifts(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        ground = cv2.GaussianBlur(rng.integers(60, 200, (300, 400, 3)).astype(np.uint8), (0, 0), 3)
        self.crate = cv2.GaussianBlur(rng.integers(0, 255, (60, 70, 3)).astype(np.uint8), (0, 0), 2)
        self.ground, self.thing = ground, np.zeros((300, 400), bool)
        self.thing[40:120, 30:100] = True
        self.stays = np.zeros((300, 400), bool)
        self.stays[180:240, 200:270] = True
        self.seen = self.with_crate(200, 180)
        self.seen[self.thing] = (200, 30, 30)

    def with_crate(self, x, y, size=1.0):
        out = self.ground.copy()
        crate = cv2.resize(self.crate, None, fx=size, fy=size, interpolation=cv2.INTER_AREA)
        out[y:y + crate.shape[0], x:x + crate.shape[1]] = crate
        return out

    def moved(self, draft):
        return stay_shift.moved(stay_shift.measure(self.seen, draft, self.thing, [("crate", self.stays)]), 400)

    def test_one_moved_thing_is_named_with_its_way(self):
        for x, y, says in ((245, 180, "crate moved 45 px right"), (194, 180, "crate moved 6 px left"), (200, 210, "crate moved 30 px down")):
            with self.subTest(says=says):
                (row,) = self.moved(self.with_crate(x, y))
                self.assertLess(abs(row["dx"] - (x - 200)) + abs(row["dy"] - (y - 180)), 1.0)
                self.assertEqual(stay_shift.say({**row, "dx": round(row["dx"]), "dy": round(row["dy"])}), says)
        (row,) = self.moved(self.with_crate(250, 184, .85))
        self.assertIn("is drawn smaller", stay_shift.say(row))

    def test_what_stands_still_or_goes_with_everything_has_no_note(self):
        still = self.with_crate(200, 180)
        self.assertEqual(self.moved(still), [])
        self.assertEqual(self.moved(np.roll(still, (4, 5), axis=(0, 1))), [])      # the join takes back an even shift
        self.assertEqual(self.moved(np.clip(still * .8 + 20, 0, 255).astype(np.uint8)), [])
        self.assertEqual(self.moved(self.ground), [])                               # gone is another note

    def test_such_a_draft_is_kept_and_comes_last(self):
        def draft(name, **more):
            return {"id": name, "mode": "whole", "way": "words", "engine": "klein-4b", "notes": [], "composite": {"fits": True}, **more}
        moved = draft("whole_1", moved_stays=[{"name": "crate"}], notes=["crate moved 45 px right"])
        faulty = draft("whole_2", notes=["blurred", "busy"])
        self.assertEqual(lfs.unattended_decision([moved, faulty])["proposal"], "whole_2")
        self.assertEqual(lfs.unattended_decision([moved])["proposal"], "whole_1")
        self.assertEqual(lfs.unattended_decision([moved, draft("whole_2", notes=["thing_stayed"])])["proposal"], "whole_1")
        self.assertEqual(min([moved, faulty], key=lfs._candidate_sort_key)["id"], "whole_2")

    def test_the_shared_fill_writes_the_note_and_refuses_nothing(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            res = lfs.fill_behind(self.seen, self.thing, "box", behind="the ground", runner=Card(folder / "card", self.with_crate(245, 180)),
                                  stage=folder / "stage", stays=[{"name": "crate", "mask": self.stays}], show_target="words")
        noted = [c for c in res["candidates"] if any(n.startswith("crate moved 45") for n in c["notes"])]
        self.assertEqual(len(noted), len(res["candidates"]))
        self.assertTrue(noted)


class WholeAndHidden(Drawn):
    def test_whole_keeps_both_models_in_one_state_and_takes_another_without_a_card(self):
        self.card = Card(self.tmp / "card", self.wall)
        common = dict(outline=np.where(np.ones(self.mask.shape, bool), 255, 0).astype(np.uint8), dest=self.tmp / "whole")
        target = {"name": "wall", "cover_mask": self.mask}
        first = layer_rounds.whole_thing(self.seen, ~self.mask, target, runner=self.card, unattended=True, show_target="words", behind="the wall",
                                         drafts=rd.asks({"drafts": THREE}), **common)
        self.assertTrue(first["accepted"], first.get("reason"))
        saved = json.loads(Path(first["peel_state"]).read_text())["candidates"]
        self.assertEqual({c["engine"] for c in saved}, {"klein-4b", "flux3-klein"})
        self.assertEqual({c["prompt"] for c in saved if c.get("own_words")}, {POSE, LONG})
        self.assertNotEqual(first["facts"]["candidate_engine"], "flux3-klein")

        def no_card(*_):
            raise AssertionError("a saved draft was drawn again")
        again = layer_rounds.whole_thing(self.seen, ~self.mask, target, runner=no_card, emptied=first["peel_state"], pick="whole_2_d3", **common)
        self.assertEqual((again["candidate_id"], again["facts"]["candidate_engine"], again["facts"]["candidate_prompt"]), ("whole_2_d3", "flux3-klein", LONG))

    def test_two_covers_want_to_know_whose_sentence_it_is(self):
        other = np.zeros_like(self.mask)
        other[10:30, 10:30] = True
        covers = [{"name": "box", "mask": self.mask}, {"name": "lamp", "mask": other}]
        with self.assertRaisesRegex(ValueError, "box, lamp"):
            layer_rounds.whole_thing(self.seen, ~self.mask, "wall", covers=covers, runner=Card(self.tmp / "none", self.wall),
                                     drafts=rd.asks({"prompt": POSE}))
        self.assertFalse((self.tmp / "none").exists())

    def test_hidden_paint_is_kept_and_another_draft_is_taken_without_a_card(self):
        layers, source = wall_and_box(self.seen, self.mask, self.wall)
        card = Card(self.tmp / "card", self.wall)
        out, report = layer_work.run(layers, source, "hidden", "wall", runner=card, dest=self.tmp / "one", drafts=rd.asks({"drafts": THREE}))
        told = report["hidden"]
        self.assertEqual({c["engine"] for c in told["candidates"]}, {"klein-4b", "flux3-klein"})
        self.assertNotEqual(next(c for c in told["candidates"] if c["taken"])["engine"], "flux3-klein")
        self.assertTrue(Path(told["candidates_sheet"]).is_file())
        _, again = layer_work.run(layers, source, "hidden", "wall", emptied=told["peel_state"], pick="whole_1_d3", dest=self.tmp / "two")
        self.assertEqual([c["drawing"] for c in again["hidden"]["candidates"] if c["taken"]], ["whole_1_d3"])
        self.assertEqual(again["hidden"]["drawn_by"][0]["engine"], "flux3-klein")
        self.assertEqual(again["hidden"]["drawn_by"][0]["license"], "FLUX Kommunity License v1.0")
        third = layer_work.run(layers, source, "hidden", "wall", emptied=again["hidden"]["peel_state"], pick="whole_1", dest=self.tmp / "three")[1]
        self.assertEqual([c["drawing"] for c in third["hidden"]["candidates"] if c["taken"]], ["whole_1"])      # the copy stands on its own
        with self.assertRaisesRegex(layer_work.Refused, "There is no draft whole_9"):
            layer_work.run(layers, source, "hidden", "wall", emptied=told["peel_state"], pick="whole_9", dest=self.tmp / "four")
        other = out.copy()
        other.get("wall").rgba[0, 0, :3] = 1
        layer_work.run(other, source, "hidden", "wall", emptied=told["peel_state"], pick="whole_1", dest=self.tmp / "five")     # far from the draft
        with self.assertRaisesRegex(layer_work.Refused, "another source picture"):
            layer_work.run(layers, source[:, ::-1].copy(), "hidden", "wall", emptied=told["peel_state"], pick="whole_1", dest=self.tmp / "six")


class Joint(Drawn):
    def test_the_joint_hands_each_removal_its_own_ask(self):
        self.assertEqual(joint_under.removal_names("coat", None, {"apron": "bowl"}, "mouth"), ["cover", "opening", "apron"])
        card = Card(self.tmp / "card", self.wall)
        res = joint_under._drafts(self.seen, self.mask, {"thing": "box", "behind": "the wall"}, target_label="box", runner=card,
                                  stage=self.tmp / "stage", drafts=rd.of(rd.asks({"drafts": THREE}), "cover", ["cover"]))
        rows = joint_under._save_fill_candidates(res["candidates"], self.tmp / "sheets", "cover", self.seen)
        self.assertEqual({(r["engine"], r["prompt"]) for r in rows if r.get("own_words")}, {("klein-4b", POSE), ("flux3-klein", LONG)})
        self.assertTrue((self.tmp / "sheets/cover_sheet.png").is_file())
        self.assertNotEqual(joint_under._pick_fill_candidate(res)[0]["engine"], "flux3-klein")
        self.assertEqual(joint_under._pick_fill_candidate(res, "whole_1_d3")[0]["engine"], "flux3-klein")

    def test_a_moved_thing_comes_behind_and_may_be_picked(self):
        def draft(name, **more):
            return {"id": name, "engine": "klein-4b", "notes": [], "removal_gone": True, "passed": True, "composite": {"fits": True}, **more}
        moved = draft("whole_1", moved_stays=[{"name": "crate"}])
        faulty = draft("whole_2", passed=False, notes=["blurred", "busy"])
        stands = draft("whole_3", removal_gone=False, passed=False)
        for rows, want in (([moved, faulty], "whole_2"), ([moved, stands], "whole_1"), ([moved], "whole_1")):
            with self.subTest(want=want, of=len(rows)):
                self.assertEqual(joint_under._pick_fill_candidate({"candidates": rows})[0]["id"], want)
        self.assertEqual(joint_under._pick_fill_candidate({"candidates": [moved, faulty]}, "whole_1")[0]["id"], "whole_1")
        bare = [{"id": "a", "moved_stays": [1], "passed": True}, {"id": "b", "passed": False}]          # no removal checks
        self.assertEqual(joint_under._pick_fill_candidate({"candidates": bare})[0]["id"], "b")


class Failing(Card):
    """A card on which the steps in `broken` (by model) fail."""

    def __init__(self, folder, drawn, broken=("flux3-klein",)):
        super().__init__(folder, drawn)
        self.broken = broken

    def __call__(self, steps, seed):
        reports, dirs = super().__call__(steps, seed)
        for s in steps:
            if ("flux3-klein" if s["kind"] == "comfygraph" else "klein-4b") in self.broken:
                reports[s["id"]] = {"state": "error", "error": "out of memory"}
                (dirs[s["id"]] / "pass-01.png").unlink()
        return reports, dirs


def no_card(*_):
    raise AssertionError("a saved draft was drawn again")


class JoinedAgain(Drawn):
    """The saved mask of the drafts, and when it is worked out anew."""

    def setUp(self):
        super().setUp()
        self.stays = np.zeros_like(self.mask)
        self.stays[50:120, 120:170] = True              # it stands before the box and hides 10 columns of it
        for picture_ in (self.seen, self.wall):
            picture_[self.stays] = (40, 90, 200)
        self.res = self.fill(stays=[{"name": "post", "mask": self.stays}], show_target="words")
        self.effective = self.used(self.res)
        self.assertLess(self.effective.sum(), self.mask.sum())

    def used(self, res):
        with Image.open(res["_thing_mask_path"]) as im:
            return np.asarray(im.convert("L")) > 0

    def test_unchanged_it_uses_the_mask_of_the_drafts(self):
        for given in (None, self.mask, self.effective):
            with self.subTest(given=None if given is None else int(given.sum())), tempfile.TemporaryDirectory() as folder:
                again = lfs.rejoin_behind(self.res, thing_mask=given, stage=folder)
                self.assertTrue(np.array_equal(self.used(again), self.effective))
                twice = lfs.rejoin_behind(again, thing_mask=given, stage=Path(folder) / "twice")
                self.assertTrue(np.array_equal(self.used(twice), self.effective))
                first, second = ({c["id"]: c["notes"] for c in res["candidates"]} for res in (self.res, again))
                self.assertEqual(first, second)

    def test_other_stays_start_from_the_outline(self):
        less = np.zeros_like(self.mask)
        less[50:120, 125:170] = True
        with tempfile.TemporaryDirectory() as folder:
            again = lfs.rejoin_behind(self.res, stage=folder, stays=[])
            self.assertTrue(np.array_equal(self.used(again), self.mask))
        between = self.used(lfs.rejoin_behind(self.res, stage=self.tmp / "less", stays=[{"name": "post", "mask": less}]))
        self.assertTrue(self.effective.sum() < between.sum() < self.mask.sum())
        grown = lfs.rejoin_behind(self.res, goes_too=[{"box": [70, 60, 80, 110], "box_mode": "box"}], stage=self.tmp / "grown")
        self.assertTrue((self.used(grown) & self.effective).any())

    def test_what_lies_on_a_staying_thing_goes(self):
        table = np.zeros_like(self.mask)
        table[50:150, 60:114] = True                    # most of the box is inside its outline
        again = lfs.rejoin_behind(self.res, stays=[{"name": "table", "mask": table}], stage=self.tmp / "on")
        self.assertIn("crate lies on table, so it goes at [80, 60, 114, 110]", " ".join(again["region_notes"]))
        np.testing.assert_array_equal(np.asarray(Image.open(self.tmp / "on" / "thing_mask.png")) > 0, self.mask)


class FailedAsks(Drawn):
    ASKS = [{"prompt": POSE}, {"edit_model": "flux3-klein", "prompt": LONG}]

    def broken(self, **more):
        card = Failing(self.tmp / "broken", self.wall)
        return card, lfs.fill_behind(self.seen, self.mask, "crate", behind="the wall", runner=card, stage=self.tmp / "stage",
                                     drafts=self.ASKS, **more)

    def test_they_stay_and_are_drawn_alone(self):
        card, res = self.broken()
        rows = res["failed_drafts"]
        self.assertTrue(rows)
        asked = {s["id"]: s for s in card.calls[0]}
        for row in rows:
            self.assertEqual((row["edit_model"], row["prompt"], row["error"]), ("flux3-klein", LONG, "out of memory"))
            self.assertEqual(json.loads(Path(asked[row["id"]]["graph"]).read_text())["11"]["inputs"]["seed"], row["seed"])
        self.assertIn("Not drawn: whole_1_d2 with flux3-klein", " ".join(res["region_notes"]))
        with self.assertRaisesRegex(ValueError, "whole_1_d2 was asked of flux3-klein with seed .* and failed: out of memory"):
            lfs.pick_candidate(res, "whole_1_d2")
        with self.assertRaises(ValueError) as unknown:
            lfs.pick_candidate(res, "whole_9")
        self.assertNotIn("failed", str(unknown.exception))

        again = lfs.rejoin_behind(res, stage=self.tmp / "again", runner=no_card)
        self.assertEqual([(r["id"], r["seed"], r["prompt"]) for r in again["failed_drafts"]], [(r["id"], r["seed"], r["prompt"]) for r in rows])
        twice = Failing(self.tmp / "twice", self.wall)
        still = lfs.rejoin_behind(again, stage=self.tmp / "still", runner=twice, redraw="failed")
        self.assertEqual({r["id"] for r in still["failed_drafts"]}, {r["id"] for r in rows})
        good = Card(self.tmp / "good", self.wall)
        done = lfs.rejoin_behind(still, stage=self.tmp / "done", runner=good, redraw="failed")
        self.assertEqual([s["id"] for s in good.calls[0]], [r["id"] for r in rows])
        self.assertEqual({words(s) for s in good.calls[0]}, {LONG})
        self.assertNotIn("failed_drafts", done)
        found = {c["id"]: c for c in done["candidates"]}
        self.assertEqual((found["whole_1_d2"]["engine"], found["whole_1_d2"]["prompt"]), ("flux3-klein", LONG))
        self.assertEqual({c["id"] for c in res["candidates"]} - found.keys(), set())
        with self.assertRaisesRegex(ValueError, "nothing to draw again"):
            lfs.rejoin_behind(done, stage=self.tmp / "none", runner=no_card, redraw="failed")

    def test_whole_keeps_them_in_its_state(self):
        common = dict(outline=np.full(self.mask.shape, 255, np.uint8), unattended=True)
        target = {"name": "wall", "cover_mask": self.mask}
        first = layer_rounds.whole_thing(self.seen, ~self.mask, target, runner=Failing(self.tmp / "c1", self.wall), show_target="words",
                                         behind="the wall", drafts=rd.asks({"drafts": self.ASKS}), dest=self.tmp / "one", **common)
        self.assertIn("Not drawn:", json.dumps(first["facts"]))
        step = {"kind": "layerwork", "emptied": first["peel_state"], "redraw": "failed"}
        self.assertEqual(rd.models(step), ["flux3-klein"])
        rows = rd.failed(step)
        with self.assertRaisesRegex(ValueError, "was asked of flux3-klein"):
            layer_rounds.whole_thing(self.seen, ~self.mask, target, runner=no_card, emptied=first["peel_state"], pick=rows[0]["id"],
                                     dest=self.tmp / "two", **common)
        card = Card(self.tmp / "c2", self.wall)
        done = layer_rounds.whole_thing(self.seen, ~self.mask, target, runner=card, emptied=first["peel_state"], redraw="failed",
                                        pick=rows[0]["id"], dest=self.tmp / "three", **common)
        self.assertEqual([s["id"] for s in card.calls[0]], [r["id"] for r in rows])
        self.assertEqual((done["candidate_id"], done["facts"]["candidate_engine"]), (rows[0]["id"], "flux3-klein"))
        with self.assertRaisesRegex(ValueError, "no draft failed"):
            rd.failed({**step, "emptied": done["peel_state"]})
        before, after = (json.loads(Path(p["peel_state"]).read_text())["candidates"] for p in (first, done))
        self.assertLess({c["id"] for c in before}, {c["id"] for c in after})

    def test_hidden_keeps_them_too(self):
        layers, source = wall_and_box(self.seen, self.mask, self.wall)
        first = layer_work.run(layers, source, "hidden", "wall", runner=Failing(self.tmp / "c1", self.wall), dest=self.tmp / "one",
                               drafts=rd.asks({"drafts": self.ASKS}))[1]["hidden"]
        self.assertEqual({r["edit_model"] for r in first["failed_drafts"]}, {"flux3-klein"})
        lost = first["failed_drafts"][0]["id"]
        with self.assertRaisesRegex(layer_work.Refused, f"{lost} was asked of flux3-klein"):
            layer_work.run(layers, source, "hidden", "wall", emptied=first["peel_state"], pick=lost, dest=self.tmp / "two")
        card = Card(self.tmp / "c2", self.wall)
        done = layer_work.run(layers, source, "hidden", "wall", runner=card, emptied=first["peel_state"], redraw="failed", pick=lost,
                              dest=self.tmp / "three")[1]["hidden"]
        self.assertEqual([s["id"].removeprefix("thing_17_") for s in card.calls[0]], [r["id"] for r in first["failed_drafts"]])
        self.assertEqual([c["drawing"] for c in done["candidates"] if c["taken"]], [lost])
        self.assertNotIn("failed_drafts", done)

    def test_layerfill_draws_them_beside_the_others(self):
        layers, source = wall_and_box(self.seen, self.mask, self.wall)
        path = layers.save(self.tmp / "set")
        Image.fromarray(source).save(self.tmp / "p.png")
        step = {"id": "f", "layerset": str(path), "input": str(self.tmp / "p.png"), "layer": "box", "look": False}
        with mock.patch.object(lfs, "_default_runner", side_effect=lambda st, sd, **_: Failing(self.tmp / "c1", self.wall)(st, sd)):
            layer_steps.run_fill({**step, "drafts": self.ASKS}, self.tmp / "one", Path)
        first = json.loads((self.tmp / "one/fill.json").read_text())
        lost = [r["id"] for r in first["failed_drafts"]["box"]]
        self.assertTrue(lost)
        again = {**step, "kind": "layerfill", "proposals": str(self.tmp / "one")}
        with self.assertRaisesRegex(ValueError, "was asked of flux3-klein"):
            layer_steps.run_fill({**again, "choose": {"box": lost[0]}}, self.tmp / "two", Path)
        fill_plan.validate({**again, "redraw": "failed"})
        self.assertEqual([row["edit_model"] for row in fill_plan.licence({**again, "redraw": "failed"}).values()], ["flux3-klein"])
        card = Card(self.tmp / "c2", self.wall)
        with mock.patch.object(lfs, "_default_runner", side_effect=lambda st, sd, **_: card(st, sd)):
            layer_steps.run_fill({**again, "redraw": "failed"}, self.tmp / "three", Path)
        done = json.loads((self.tmp / "three/fill.json").read_text())
        self.assertEqual([s["id"] for s in card.calls[0]], lost)
        self.assertNotIn("failed_drafts", done)
        self.assertLessEqual({c["id"] for c in first["candidates"]} | set(lost), {c["id"] for c in done["candidates"]})
        layer_steps.run_fill({**step, "proposals": str(self.tmp / "three"), "choose": {"box": lost[0]}}, self.tmp / "four", Path)
        self.assertEqual(json.loads((self.tmp / "four/fill.json").read_text())["status"], "ok")

    def test_the_joint_report_names_them(self):
        card = Failing(self.tmp / "card", self.wall)
        res = joint_under._drafts(self.seen, self.mask, {"thing": "box", "behind": "the wall"}, target_label="box", runner=card,
                                  stage=self.tmp / "stage", drafts=self.ASKS)
        with self.assertRaisesRegex(ValueError, "was asked of flux3-klein"):
            joint_under._pick_fill_candidate(res, res["failed_drafts"][0]["id"])

    def test_the_plan_of_a_redraw(self):
        _, res = self.broken()
        (self.tmp / "removal.json").write_text(json.dumps({"failed_drafts": res["failed_drafts"]}))
        step = {"kind": "edit", "id": "r", "operation": "remove", "keep_unchanged": True, "rejoin": str(self.tmp), "redraw": "failed"}
        rd.check(step)
        self.assertEqual((rd.models(step), steer.backend(step), remove_shared.models(step)), (["flux3-klein"], "comfy/klein", ["flux3-klein"]))
        self.assertIn(f"Draws again whole_1_d2 with flux3-klein, seed {res['failed_drafts'][0]['seed']}: \"{LONG}\".", rd.notes(step))
        with Image.new("RGB", (64, 64)) as im:
            im.save(self.tmp / "a.png")
        contract.step({**step, "input": "a.png"}, {}, lambda path: self.tmp / path, {})
        saved = {"RUN:r": {"kind": "edit", "outputs": {"": "image", "candidates": "directory"}, "step": step}}
        with mock.patch.object(rd, "_report", return_value={"failed_drafts": res["failed_drafts"]}):
            with self.assertRaisesRegex(ValueError, "whole_1_d2 was asked of flux3-klein"):
                contract.reference("@RUN:r/candidates/whole_1_d2", saved)
        with self.assertRaisesRegex(ValueError, "only for removing"):
            contract.step({"kind": "edit", "id": "r", "input": "a.png", "prompt": "a hat", "redraw": "failed"}, {}, lambda path: self.tmp / path, {})
        for more, says in (({"redraw": "all"}, 'takes "failed"'), ({"prompt": POSE}, "Leave out prompt"), ({"rejoin": None}, "goes with `rejoin`"),
                           ({"rejoin": str(self.tmp / "nothing")}, "saved already")):
            with self.subTest(more=more), self.assertRaisesRegex(ValueError, says):
                rd.check({**step, **more})
        (self.tmp / "removal.json").write_text(json.dumps({"errors": {"whole_1": "x"}}))
        with self.assertRaisesRegex(ValueError, "older version"):
            rd.check(step)


class SharedQueue(unittest.TestCase):
    """The runner of the shared queue: a run ends at its first failed step."""

    STEPS = [{"id": "k1", "kind": "edit", "engine": "klein"}, {"id": "k2", "kind": "edit", "engine": "klein"},
             {"id": "f1", "kind": "comfygraph"}, {"id": "f2", "kind": "comfygraph"}]

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tmp, self.runs = Path(folder.name), []

    def drawn(self, how, steps=None):
        """`how(step)`: None, or why it fails. A key "raises" or "refuses" says in which of the three ways the run tells it."""
        def run(_, doc, priority):
            self.runs.append([s["id"] for s in doc["steps"]])
            rows, bad = [], None
            for s in doc["steps"]:
                bad = how(s)
                rows.append({"id": s["id"], "state": "failed" if bad else "ok"})
                if bad:
                    break
            if bad and bad[0] == "refuses":
                return {"ok": False, "error": "ComfyUI preflight failed", "errors": [{"step": rows[-1]["id"], "message": bad[1]}]}
            path = self.tmp / f"{len(self.runs)}.json"
            path.write_text(json.dumps({"steps": rows, **({"error": bad[1]} if bad else {})}))
            if bad and bad[0] == "raises":
                exc = (broker_runner.Cancelled if "cancelled" in bad[1] else RuntimeError)(bad[1])
                exc.manifest = str(path)
                raise exc
            return {"ok": not bad, "manifest": str(path), **({"error": bad[1], "cancelled": "cancelled" in bad[1]} if bad else {})}
        with mock.patch("leased_run.run", side_effect=run):
            return lfs._default_runner(steps or self.STEPS, 17)[0]

    def test_a_broken_model_costs_only_its_own_drafts(self):
        for way in ("returns", "raises", "refuses"):
            for kind, others in (("edit", ["f1", "f2"]), ("comfygraph", ["k1", "k2"])):
                with self.subTest(way=way, broken=kind):
                    self.runs = []
                    rows = self.drawn(lambda s: (way, "out of memory") if s["kind"] == kind else None)
                    self.assertEqual([name for name in rows if rows[name]["state"] == "ok"], others)
                    self.assertEqual({rows[name].get("error") for name in rows if name not in others}, {"out of memory"})
                    self.assertLessEqual(len(self.runs), 2)

    def test_what_is_drawn_stays_and_a_single_model_says_its_error(self):
        rows = self.drawn(lambda s: ("raises", "lost") if s["id"] == "k2" else None, self.STEPS[:2])
        self.assertEqual([rows[n]["state"] for n in ("k1", "k2")], ["ok", "failed"])
        for way in ("raises", "refuses"):
            with self.subTest(way=way), self.assertRaisesRegex(RuntimeError, "lost"):
                self.drawn(lambda s: (way, "lost"), self.STEPS[:2])

    def test_a_cancelled_run_is_not_carried_on(self):
        with self.assertRaisesRegex(RuntimeError, "cancelled"):
            self.drawn(lambda s: ("raises", "Queue job 5 cancelled") if s["kind"] == "edit" else None)
        self.assertEqual(len(self.runs), 1)


    def test_a_cancel_keeps_what_is_drawn_and_sends_nothing_more(self):
        said = "GPU job cancelled"
        for way in ("returns", "raises"):
            with self.subTest(way=way):
                self.runs = []
                rows = self.drawn(lambda s: (way, said) if s["id"] == "k2" else None)
                self.assertEqual((rows["k1"]["state"], len(self.runs)), ("ok", 1))
                self.assertEqual({n for n in rows if rows[n].get("stopped")}, {"k2", "f1", "f2"})
                self.runs = []
                rows = self.drawn(lambda s: ("returns", "out of memory") if s["id"] == "k2" else (way, said) if s["id"] == "f1" else None)
                self.assertEqual((rows["k1"]["state"], len(self.runs)), ("ok", 2))
                self.assertNotIn("stopped", rows["k2"])
                self.assertTrue(rows["f1"]["stopped"] and rows["f2"]["stopped"])

    def test_only_a_cancel_is_a_cancel(self):
        self.assertTrue(broker_runner.cancelled(broker_runner.Cancelled("GPU job cancelled")))
        try:
            try:
                raise broker_runner.Cancelled("Prompt 1 cancelled")
            except RuntimeError as exc:
                raise ValueError("no picture came") from exc
        except ValueError as exc:
            self.assertTrue(broker_runner.cancelled(exc))
        self.assertFalse(broker_runner.cancelled(RuntimeError("Wait timed out for 12-ab. Shared queue not cancelled.")))
        self.assertFalse(broker_runner.cancelled(None))


class Cancelled(Drawn):
    """A cancel while drafts are drawn: a staying thing is lost in all of them, which otherwise asks for two more seeds."""

    def filled(self, runner):
        stay = np.zeros_like(self.mask)
        stay[65:100, 131:160] = True
        real = lfs._join_and_collect_candidates

        def lost(*args, **kw):
            out = real(*args, **kw)
            for c in out[0]:
                c["neighbour_lost"] = True
            return out
        with mock.patch.object(lfs, "_join_and_collect_candidates", side_effect=lost):
            return lfs.fill_behind(self.seen, self.mask, "box", behind="the wall", stage=self.tmp / "stage", runner=runner, show_target="words",
                                   stays=[{"name": "post", "mask": stay}], drafts=[{}, {"edit_model": "flux3-klein", "prompt": LONG}])

    def test_no_further_seed_after_a_cancel(self):
        card = Card(self.tmp / "card", self.wall)

        def cancelled(steps, seed):
            reports, dirs = card(steps, seed)
            for s in steps[1:]:
                reports[s["id"]] = {"state": "failed", "error": "GPU job cancelled", "stopped": True}
                (dirs[s["id"]] / "pass-01.png").unlink()
            return reports, dirs
        res = self.filled(cancelled)
        self.assertEqual(len(card.calls), 1)
        self.assertEqual({c["id"].removesuffix("_tight_join") for c in res["candidates"]}, {"whole_1"})
        self.assertEqual({row["error"] for row in res["failed_drafts"]}, {"GPU job cancelled"})

    def test_a_cancelled_further_seed_keeps_the_drafts_before_it(self):
        card = Card(self.tmp / "card", self.wall)

        def second(steps, seed):
            if card.calls:
                card.calls.append(steps)
                raise broker_runner.Cancelled("GPU job cancelled")
            return card(steps, seed)
        res = self.filled(second)
        self.assertEqual(len(card.calls), 2)
        self.assertLessEqual({"whole_1", "whole_2", "whole_1_d2", "whole_2_d2"}, {c["id"] for c in res["candidates"]})
        self.assertEqual({row["error"] for row in res["failed_drafts"]}, {"GPU job cancelled"})

    def test_a_layer_step_sends_nothing_more(self):
        sent = []

        def render(graph):
            sent.append(graph)
            raise broker_runner.Cancelled("Prompt 1 cancelled")
        Image.fromarray(self.seen).save(self.tmp / "in.png")
        steps = [lfs._build_edit_step(f"whole_{n}", self.tmp / "in.png", LONG, n, "flux3-klein", self.tmp, width=200, height=160) for n in (1, 2)]
        run = layer_fill_model.render_runner(self.tmp / "work", render)
        with mock.patch("supplied_graph.pinned", return_value=([], [])):
            first, again = run(steps, 1)[0], run(steps[:1], 1)[0]
        self.assertEqual(len(sent), 1)
        self.assertTrue(all(row["stopped"] and row["error"] == "Prompt 1 cancelled" for row in (*first.values(), *again.values())))


class Unused(unittest.TestCase):
    def test_each_ask_names_what_its_model_does_not_take(self):
        step = {"steps": 30, "cfg": 4, "negative": "hands", "drafts": [{}, {"edit_model": "flux3-klein", "prompt": LONG}]}
        lines = [n for n in rd.notes(step) if n.startswith("Not used")]
        self.assertEqual(len(lines), 2)
        flux = next(n for n in lines if "flux3-klein" in n)
        self.assertTrue(flux.startswith("Not used by flux3-klein (draft 2): steps, cfg, negative. "), flux)
        self.assertIn("steps 15", flux)
        rd.check(step)                                                  # a note, no refusal
        self.assertEqual([n for n in rd.notes({"drafts": step["drafts"]}) if n.startswith("Not used")], [])
        self.assertEqual(rd.unused({"steps": 15, "cfg": 1, "sampler": "er_sde", "scheduler": "simple"}, "flux3-klein"), [])


class Plans(unittest.TestCase):
    WORK = {"kind": "layerwork", "id": "w", "layerset": "a.json", "input": "a.png", "do": "whole", "layer": "vest", "covers": ["arm"]}
    EDIT = {"kind": "edit", "id": "r", "input": "a.png", "operation": "remove", "keep_unchanged": True, "element": "arms", "behind": "the vest", "seed": 17}
    BOTH = [{}, {"edit_model": "flux3-klein", "prompt": LONG}]

    def test_layerwork_knows_the_model_as_soon_as_it_is_named(self):
        from model_registry import load_locks

        locks, step = load_locks(), {**self.WORK, "drafts": self.BOTH}
        work_plan.validate(step)
        self.assertEqual({row["license"] for name, row in work_plan.licence(step).items() if name.startswith("paint")}, {"apache-2.0", "FLUX Kommunity License v1.0"})
        paths = {row["path"].rsplit("/", 1)[-1] for row in work_plan.weights(step, locks)}
        self.assertLessEqual({"flux3-image-klein-bf16.safetensors", "qwen3vl_4b_bf16.safetensors", "flux2-vae.safetensors"}, paths)
        self.assertEqual(work_plan.vram_mib(step), 19668)
        usual = {row["path"].rsplit("/", 1)[-1] for row in work_plan.weights(self.WORK, locks)}
        self.assertNotIn("flux3-image-klein-bf16.safetensors", usual)
        self.assertIsNone(work_plan.vram_mib(self.WORK))
        only = {row["path"].rsplit("/", 1)[-1] for row in work_plan.weights({**self.WORK, "edit_model": "flux3-klein"}, locks)}
        self.assertFalse(only & {"flux-2-klein-4b-fp8.safetensors"})
        self.assertEqual(rd.vram_mib(["flux3-klein"], 16303), 12800)
        self.assertEqual(rd.vram_mib(["flux3-klein"], 24467), 19668)
        self.assertEqual(rd.vram_floor(["flux3-klein"]), 12288)
        self.assertEqual(work_plan.vram_mib({**step, "emptied": "peel_state.json"}), work_plan.vram_mib({**self.WORK, "emptied": "peel_state.json"}))

    def test_layerwork_refuses_asks_where_nothing_is_taken_away(self):
        for more, says in (({"do": "gaps", "prompt": POSE, "covers": None}, "goes with do=whole, under or hidden"),
                           ({"do": "under", "edit_model": "klein-9b", "covers": None}, "needs a draft to draw"),
                           ({"covers": ["arm", "hat"], "prompt": POSE}, "Say in `for`")):
            with self.subTest(more=more), self.assertRaisesRegex(ValueError, says):
                work_plan.validate({**self.WORK, **more})
        work_plan.validate({**self.WORK, "covers": ["arm", "hat"], "drafts": [{"prompt": POSE, "for": "arm"}]})
        work_plan.validate({**self.WORK, "do": "under", "covers": None, "behind_say": "the vest", "prompt": POSE})

    def test_layerfill_takes_the_same_fields(self):
        step = {"kind": "layerfill", "id": "f", "layerset": "a.json", "layer": "arm", "drafts": self.BOTH}
        fill_plan.validate(step)
        self.assertEqual([row["edit_model"] for row in fill_plan.licence(step).values()], ["klein-4b", "flux3-klein"])
        self.assertEqual(fill_plan.vram_mib(step), 19668)
        self.assertIsNone(fill_plan.vram_mib({**step, "drafts": None}))
        self.assertIn(LONG, " ".join(fill_plan.plan_notes(step)))
        with self.assertRaisesRegex(ValueError, "engine is 'auto'"):
            fill_plan.validate({**step, "engine": "cpu"})
        with self.assertRaisesRegex(ValueError, "Say in `for`"):
            fill_plan.validate({**step, "layer": None, "layers": ["arm", "hat"], "drafts": [{"prompt": POSE}]})

    def test_the_removal_edit_takes_the_same_fields(self):
        named = {**self.EDIT, "drafts": self.BOTH}
        self.assertEqual(remove_shared.models(named), ["klein-4b", "flux3-klein"])
        self.assertIsNone(model_profiles.model_id(named))
        self.assertEqual(steer.backend(named), "comfy/klein")
        self.assertEqual(remove_shared.models(self.EDIT), [])
        self.assertEqual(steer.backend(self.EDIT), "comfy/klein")
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        for file in ("a.png", "m.png"):
            Image.new("RGB", (64, 64)).save(Path(folder.name) / file)

        def local(path):
            return Path(folder.name) / path
        contract.step(dict(named), {}, local, {})
        without = {k: v for k, v in self.EDIT.items() if k != "behind"}
        for more, says in (({**without, "drafts": [{}, {"prompt": POSE}]}, "Set behind"),
                           ({**without, "prompt": POSE}, "Set behind"),
                           ({**self.EDIT, "edit_model": "klein-9b", "model": "klein-base-4b"}, "Name the model of the drafts once"),
                           ({**self.EDIT, "operation": "replace", "prompt": "a hat", "edit_model": "klein-9b"}, "only for removing")):
            with self.subTest(more=more), self.assertRaisesRegex(ValueError, says):
                contract.step(dict(more), {}, local, {})

    def test_a_numbered_outline_brings_its_own_name(self):
        import whole_edit

        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "removal.json").write_text(json.dumps({"outlines": [{"number": 1, "name": "red pot"}, {"number": 2, "name": "outline 2", "auto": True}]}))
            step = {**{k: v for k, v in self.EDIT.items() if k != "element"}, "outlines_from": folder}
            self.assertIsNone(whole_edit.needs_operation({**step, "remove_target": "#1"}))
            for target, more in (("#2", "The outline #2 has no name of its own"), ("mask.png", "in `element`")):
                asked = whole_edit.needs_operation({**step, "remove_target": target})
                self.assertEqual(asked["field"], "element")
                self.assertIn(more, asked["error"])

    def test_a_removal_says_which_field_is_missing(self):
        step = {k: v for k, v in self.EDIT.items() if k != "keep_unchanged"}
        with self.assertRaisesRegex(ValueError, "keep_unchanged: true"):
            contract.step(step, {}, Path, {})
        told = contract.describe()["fields"]["edit"] if "fields" in contract.describe() else contract.describe()["edit"]
        self.assertIn("to the letter", told["prompt"])
        self.assertIn("also beside a prompt", told["behind"])

    def test_a_draft_of_a_removal_is_not_advised_to_use_a_mask(self):
        import edit_recipe
        import leased_run

        step = {"kind": "edit", "id": "whole_1", "input": "a.png", "prompt": "Remove the box."}
        self.assertTrue(edit_recipe.unmasked_warning(step))
        art = mock.Mock(run=lambda doc, priority: edit_recipe.unmasked_warning(step))
        self.assertIsNone(leased_run.run(art, {}))
        self.assertTrue(edit_recipe.unmasked_warning(step))

    def test_nothing_takes_the_named_only_model_by_itself(self):
        self.assertNotIn(rd.DEFAULT, rd.ONLY_NAMED)
        step = dict(self.EDIT)
        own_model.apply([step], mock.Mock(return_value=({"engine": "klein", "model": "flux3-klein"}, None)))
        self.assertNotEqual(step.get("model"), "flux3-klein")
        asked = {**self.EDIT, "drafts": self.BOTH}
        own_model.apply([asked], mock.Mock(return_value=({"engine": "klein", "model": "klein-base-4b"}, None)))
        self.assertEqual(asked, {**self.EDIT, "drafts": self.BOTH})

    def test_every_offered_model_has_its_terms_and_its_files(self):
        import model_records
        from model_registry import load_locks

        locks = load_locks()
        for name in lfs.SUPPORTED_EDIT_MODELS:
            if name.endswith("-denoiser") and not model_records.has_profile(name):
                continue        # derived on a machine with `./art derive`, unknown elsewhere
            with self.subTest(name=name):
                self.assertTrue(rd.licences([name])[name]["license"])
                self.assertTrue(rd.weights([rd.canonical(name)], locks))
                self.assertEqual(layer_steps.shared_fill_spec(name)["edit_model"], rd.canonical(name))


class Runner(unittest.TestCase):
    def test_a_graph_step_gets_its_picture_and_its_file_name(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            Image.new("RGB", (256, 256)).save(folder / "in.png")
            step = lfs._build_edit_step("whole_1", folder / "in.png", LONG, 3, "flux3-klein", folder, width=256, height=256)
            graphs = []

            def render(graph):
                graphs.append(graph)
                return folder / "in.png"
            with mock.patch("supplied_graph.pinned", return_value=([], [])):
                reports, dirs = layer_fill_model.render_runner(folder / "work", render)([step], 3)
            self.assertEqual(reports["whole_1"]["state"], "ok", reports)
            self.assertTrue((dirs["whole_1"] / "pass-01.png").is_file())
            self.assertEqual(graphs[0]["4"]["inputs"]["image"], str(folder / "in.png"))
            self.assertEqual(graphs[0]["11"]["inputs"]["seed"], 3)


if __name__ == "__main__":
    unittest.main()
