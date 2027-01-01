"""undress: the character's words reach peel.py, its files come back under the names of the six steps, and its reasons stay readable."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from capabilities.undress import plan, run as undress  # noqa: E402

COAT = {"id": "coat", "name": "green coat", "kind": "cloth", "colour": "#305030", "form": "object",
        "take_off": {"say": "the green coat", "parts": {"coat": "green coat"}, "under": "A plain grey dummy.", "bare": True}}
PERSON = {"id": "guide 1", "words": "A grown man, a guide.", "style": "painted picture", "age": 40, "trunk": "own", "seed": 7,
          "layers": [{"id": "badge", "with": "coat"}, COAT]}


class Accepts(unittest.TestCase):
    def test_the_body_may_be_one_file(self):
        self.assertTrue(plan.accept_file("body", Path("a/body.npz")))
        self.assertFalse(plan.accept_file("body", Path("a/body.zip")) or plan.accept_file("sheet", Path("a/body.npz")))


class Undress(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(__import__("shutil").rmtree, self.root)
        for folder in ("sheet", "body", "out"):
            (self.root / folder).mkdir()
        for a in plan.ANGLES:
            Image.new("RGB", (40, 60), "white").save(self.root / f"sheet/view_{a}.png")
            Image.new("RGBA", (40, 60)).save(self.root / f"body/body_{a}.png")
        (self.root / "sheet/camera.json").write_text("{}")
        (self.root / "character.json").write_text(json.dumps(PERSON))
        self.answer = SimpleNamespace(returncode=0, stdout='{"ok": true}', stderr="")
        self.drawn = []
        self.alone = SimpleNamespace(returncode=0, stdout='{"ok": true, "files": ["object_000.png", "_straight/000.png"], "open": ["View 180 is thin."]}', stderr="")

    def peel(self, command, **_):
        if command[2].endswith("peel_body.py"):
            self.assertEqual([Path(p).name for p in command[3:]], ["body.npz", "camera.json", "_body"])
            Path(command[5]).mkdir(parents=True, exist_ok=True)
            for a in plan.ANGLES:
                Image.new("RGBA", (40, 60)).save(Path(command[5]) / f"body_{a}.png")
            return self.answer
        if command[2].endswith("item_draw.py"):
            self.drawn.append(command[4])
            own = Path(command[3]) / "2-layers" / command[4]
            (own / "_straight").mkdir(parents=True, exist_ok=True)
            for name in ("object_000.png", "_straight/000.png"):
                Image.new("RGBA", (40, 60)).save(own / name)
            return self.alone
        self.told = json.loads(Path(command[3]).read_text())
        work = Path(self.told["work"])
        if not self.answer.returncode:
            coat = work / "2-layers/coat"
            for d in (coat, work / "3-base", work / "2-layers/_work"):
                d.mkdir(parents=True, exist_ok=True)
            for a in plan.ANGLES:
                Image.new("RGB", (40, 60)).save(coat / f"without_{a}.png")
                Image.new("RGB", (40, 60)).save(work / f"3-base/base_{a}.png")
            Image.new("L", (40, 60), 255).save(coat / "removed_000.png")
            Image.new("RGB", (40, 60)).save(work / "2-layers/sheet.png")
            (work / "2-layers/_work/peel.json").write_text(json.dumps({"layers": {}, "base_against_start": {"000": 1}}))
            (work / "2-layers/_work/layers.json").write_text(json.dumps([{"id": "coat", "under": ["base"], "seed": 8, "open": {"000": ["a rest"]}}]))
        return self.answer

    def go(self, **more):
        out = self.root / "out"
        with mock.patch.object(undress.subprocess, "run", self.peel), mock.patch.object(undress, "code_root", self.root):
            undress.run({"character": "character.json", "sheet": "sheet", "body": "body", "work": "output/w", "objects": False, **more}, out, lambda p: self.root / p, None)
        return out

    def test_files_come_back_under_the_names_of_the_steps(self):
        out = self.go()
        self.assertEqual((self.told["who"], self.told["seed"], self.told["layers"][0]["under"]), ("A grown man, a guide", 7, "A plain grey dummy."))
        self.assertTrue((out / "layers/coat/without_270.png").is_file())
        self.assertTrue((out / "base/base_000.png").is_file() and (out / "base/camera.json").is_file())
        seen = [Image.open(out / f"masks/{a}/coat.png").getextrema()[1] for a in plan.ANGLES]
        self.assertEqual(seen, [255, 0, 0, 0])      # not visible: an empty mask
        said = json.loads((out / "undress.json").read_text())
        self.assertEqual((said["layers"][1]["under"], said["layers"][1]["seed"], said["open"]), (["base"], 8, {"coat": {"000": ["a rest"]}}))
        self.assertNotIn("take_off", said["layers"][1])
        self.assertEqual(said["layers"][0], {"id": "badge", "with": "coat", "under": ["base"], "seed": 8})

    def test_resume_only_reuses_the_identical_character_and_camera(self):
        self.go()
        first = self.told["work"]
        self.go()
        self.assertEqual(first, self.told["work"])
        (self.root / "character.json").write_text(json.dumps({**PERSON, "seed": PERSON["seed"] + 1}))
        self.go()
        second = self.told["work"]
        self.assertNotEqual(first, second)
        (self.root / "sheet/camera.json").write_text('{"focal_px": 600}')
        self.go()
        self.assertNotEqual(second, self.told["work"])

    def test_the_mask_of_hair_leaves_out_ears_and_nape(self):
        made, out = self.root / "w/2-layers", self.root / "out"
        for d in (made / "_work", self.root / "w/3-base", self.root / "w/1-sheet"):
            d.mkdir(parents=True)
        (self.root / "w/1-sheet/camera.json").write_text("{}")
        Image.new("RGB", (40, 60)).save(made / "sheet.png")
        (made / "_work/peel.json").write_text("{}")
        (made / "_work/layers.json").write_text(json.dumps([{"id": n, "under": ["base"], "seed": 1} for n in ("coat", "hair")]))
        for n in ("coat", "hair"):
            (made / n).mkdir()
            for a in plan.ANGLES:
                Image.new("RGB", (40, 60)).save(made / n / f"without_{a}.png")
                Image.new("L", (40, 60), 255).save(made / n / f"removed_{a}.png")
                seen = Image.new("RGBA", (40, 60))
                seen.paste((90, 90, 90, 255), (0, 0, 40, 20))
                seen.save(made / n / f"seen_{a}.png")
        views = {a: str(self.root / f"sheet/view_{a}.png") for a in plan.ANGLES}
        undress.hand_over({"layers": [{"id": "coat", "kind": "cloth"}, {"id": "hair", "kind": "hair"}]}, {"layers": [{"id": "coat"}, {"id": "hair"}], "views": views}, self.root / "w", out)
        self.assertEqual([Image.open(out / f"masks/090/{n}.png").getbbox() for n in ("coat", "hair")], [(0, 0, 40, 60), (0, 0, 40, 20)])

    def test_the_clean_cut_of_hair_is_measured_and_stays(self):
        out, work = self.root / "out", self.root / "w"
        (out / "masks/000").mkdir(parents=True)
        work.mkdir()
        Image.new("L", (40, 60), 255).save(out / "masks/000/hair.png")
        (out / "undress.json").write_text(json.dumps({"layers": [{"id": "hair", "kind": "hair"}], "open": {}}))
        (work / "character.json").write_text("{}")

        def draw(name, folder, key):
            cut = Image.new("RGBA", (40, 60))
            cut.paste((90, 90, 90, 255), (0, 0, 40, 20))
            (folder / "2-layers" / key).mkdir(parents=True)
            cut.save(folder / "2-layers" / key / "object_000.png")
            return SimpleNamespace(returncode=0, stderr="", stdout=json.dumps({"ok": True, "files": ["object_000.png"], "placed": "outline only", "material_check": {"disagreement": True}}))

        def fill(folder, layers, masks, marks):
            self.assertEqual(Image.open(masks / "000/hair.png").getbbox(), (0, 0, 40, 20))
            (marks / "hair").mkdir(parents=True)
            for n in ("object_000.png", "cap.png"):
                Image.new("RGBA", (40, 60), (255, 0, 0, 255)).save(marks / "hair" / n)
            (marks / "_review.json").write_text('{"requests": []}')
            return []

        with mock.patch.object(undress, "tool", draw), mock.patch.dict(sys.modules, layer_marks=SimpleNamespace(fill=fill)):
            undress.whole(work, out)
        self.assertEqual(Image.open(out / "layers/hair/object_000.png").getbbox(), (0, 0, 40, 20))
        self.assertTrue((out / "layers/hair/cap.png").is_file())
        row = json.loads((out / "layers/step.json").read_text())["layers"][0]
        self.assertEqual((row["placed"], row["material_check"]), ("outline only", {"disagreement": True}))

    def measure(self, folder, layers, masks, out):
        self.assertTrue((folder / "1-sheet/view_000.png").is_file() and (masks / "000/coat.png").is_file())
        (out / "coat/_straight").mkdir(parents=True)
        (out / "coat/_straight/placement.json").write_text("{}")
        (out / "_review.json").write_text(json.dumps({"requests": [{"id": "coat", "view": "090", "features": ["turn"]}]}))
        return self.faults

    def test_every_thing_is_drawn_whole_and_measured(self):
        self.faults = []
        with mock.patch.dict(sys.modules, layer_marks=SimpleNamespace(fill=self.measure)):
            out = self.go(objects=True)
            self.assertEqual(self.drawn, ["badge", "coat"])
            for name in ("coat/without_000.png", "coat/object_000.png", "coat/_straight/000.png", "coat/_straight/placement.json", "badge/object_000.png"):
                self.assertTrue((out / "layers" / name).is_file(), name)
            said = json.loads((out / "layers/step.json").read_text())
            self.assertEqual(said["open"]["coat"], {"000": ["a rest"], "drawn": ["View 180 is thin."], "measured": ["look at turn in view 090"]})
            __import__("shutil").rmtree(out / "marks")
            self.faults = ["coat could not be measured because it is empty."]
            said = json.loads((self.go(objects=True) / "layers/step.json").read_text())
            self.assertEqual([r.get("undrawn") for r in said["layers"]], [None, "it could not be measured because it is empty"])
            self.assertEqual(said["open"]["coat"]["undrawn"], ["it could not be measured because it is empty"])

    def test_one_thing_that_cannot_be_drawn_holds_nobody_up(self):
        self.faults, good = [], self.alone
        bad = SimpleNamespace(returncode=1, stdout='{"ok": false, "why": "badge: 000 is empty"}', stderr="")
        with mock.patch.dict(sys.modules, layer_marks=SimpleNamespace(fill=self.measure)):
            whole = self.peel

            def one_bad(command, **more):
                self.alone = bad if command[-1] == "badge" else good
                if command[-1] == "badge" and (candidate := json.loads(bad.stdout).get("candidate")):
                    # The drawing process creates this preview during the run.
                    kept = Path(command[3]) / "2-layers/badge" / candidate
                    kept.mkdir(parents=True)
                    Image.new("RGBA", (40, 60)).save(kept / "object_000.png")
                return whole(command, **more)
            self.peel = one_bad
            out = self.go(objects=True)
            said = json.loads((out / "layers/step.json").read_text())
            self.assertEqual(said["layers"][0]["undrawn"], "it could not be drawn alone: badge: 000 is empty")
            self.assertNotIn("undrawn", said["layers"][1])
            self.assertTrue((out / "layers/coat/object_000.png").is_file())
            self.assertFalse((out / "layers/badge/_rejected").exists())
            __import__("shutil").rmtree(out / "marks")
            bad.stdout = '{"ok": false, "why": "badge: 000 is wide", "candidate": "_work/rejected"}'
            self.assertTrue((self.go(objects=True) / "layers/badge/_rejected/object_000.png").is_file())
            __import__("shutil").rmtree(out / "marks", ignore_errors=True)
            self.peel, self.alone = whole, bad
            with self.assertRaisesRegex(RuntimeError, "Not one thing could be drawn alone. badge: it could not"):
                self.go(objects=True)

    def test_a_stopped_run_goes_on_and_a_new_sheet_starts_afresh(self):
        self.go(work="output/six/a/_undress")
        first = self.told["work"]
        self.go(work="output/six/a/_undress")
        self.assertEqual(self.told["work"], first)
        Image.new("RGB", (40, 60), "red").save(self.root / "sheet/view_090.png")
        self.go(work="output/six/a/_undress")
        self.assertNotEqual(self.told["work"], first)

    def test_the_pictures_of_the_body_come_from_the_body(self):
        for a in plan.ANGLES:
            (self.root / f"body/body_{a}.png").unlink()
        (self.root / "body/body.npz").write_bytes(b"")
        self.go()
        self.assertTrue(self.told["body"]["090"].endswith("output/w/_body/body_090.png"))

    def test_a_glove_over_the_grey_dummy_is_told_to_the_drawing(self):
        glove = {**COAT, "id": "gloves", "role": "gloves"}
        there = [{**glove, "take_off": {**COAT["take_off"], **more}} for more in ({}, {"shows": ["hand"]})] + [COAT]
        layers = [plan.figure({**PERSON, "layers": [row]}, Path("s"), Path("b"), Path("w"))["layers"][0] for row in there]
        self.assertEqual([bool(x.get("glove")) for x in layers], [True, False, False])
        told = [{**COAT, "role": role, "take_off": {**COAT["take_off"], "hand": hand}} for role, hand in (("wrap", True), ("gloves", False))]
        layers = [plan.figure({**PERSON, "layers": [row]}, Path("s"), Path("b"), Path("w"))["layers"][0] for row in told]
        self.assertEqual([(x.get("glove"), "hand" in x) for x in layers], [(True, False), (None, False)])      # the row says it, not its name

    def test_the_drawing_jobs_may_use_another_card(self):
        with mock.patch.dict(undress.os.environ, {"ARTPIPE_CARD_UUID": "GPU-a", "CUDA_VISIBLE_DEVICES": "GPU-a", "PEEL_CARDS": "cuda:1"}):
            env = undress.unpinned()
        self.assertEqual((env.get("CUDA_VISIBLE_DEVICES"), env.get("ARTPIPE_CARD_UUID"), env["PEEL_CARDS"]), (None, None, "cuda:1"))
        with mock.patch.dict(undress.os.environ, {"CUDA_VISIBLE_DEVICES": "-1"}):      # hidden on purpose stays hidden
            undress.os.environ.pop("ARTPIPE_CARD_UUID", None)
            self.assertEqual(undress.unpinned()["CUDA_VISIBLE_DEVICES"], "-1")

    def test_reasons_are_plain(self):
        for code, out, err, text in ((1, "", "layer 1 needs 'under'", "needs 'under'"), (1, "", "", "ended with 1")):
            self.answer = SimpleNamespace(returncode=code, stdout=out, stderr=err)
            with self.assertRaisesRegex(RuntimeError, text):
                self.go()

    def test_what_stays_on_the_figure_is_named_and_stops_nobody(self):
        self.answer = SimpleNamespace(returncode=0, stdout='{"ok": false, "open": ["coat was found in no view"]}', stderr="")
        said = json.loads((self.go() / "undress.json").read_text())
        self.assertEqual(said["open"]["list"], ["coat was found in no view"])

    def test_a_draft_nobody_looked_at_is_said(self):
        self.answer = SimpleNamespace(returncode=0, stdout='{"ok": true, "not_looked_at": ["coat/drafts_180.png"]}', stderr="")
        said = json.loads((self.go() / "undress.json").read_text())
        self.assertIn("not looked at", said["open"]["list"][0])

    def test_what_comes_to_light_under_a_layer_becomes_a_layer(self):
        """a coat comes off; a dark collar under it is in no row. The same list written by hand stays as it is."""
        thing = lambda id, type, covers, **more: {"id": id, "type": type, "name": f"dark {id}", "find": id, "looks": "Plain.", "covers": covers, **more}
        raw = [thing("coat", "garment", ["chest", "belly", "arms"]), thing("trousers", "legwear", ["legs"]), thing("hair", "hair", [])]
        rows = undress.wardrobe.layers(raw)
        work, whole = self.root / "work", np.full((60, 40), True)
        rest = whole.copy()
        rest[12:18, 10:30] = False
        for a in plan.ANGLES:
            for folder, marks in (("_work/00-dressed", {"figure": whole, "coat": whole}), ("coat", {"figure": whole, "trousers": rest})):
                d = work / "2-layers" / folder / "labels" / a
                d.mkdir(parents=True)
                for n, m in marks.items():
                    Image.fromarray(m.astype("uint8") * 255).save(d / f"{n}.png")
            Image.new("RGB", (40, 60), "red").save(work / f"2-layers/coat/without_{a}.png")
        told = plan.figure({**PERSON, "layers": rows}, self.root / "sheet", self.root / "body", work)
        collar = thing("collar", "collar", ["neck"], over="trousers")
        found = lambda views, w, asked: {a: {n: ~rest if words == "collar" else whole for n, words in asked.items()} for a in views}
        with mock.patch.object(undress.listing, "more", return_value={"places": [{"n": n, "is": "new"} for n in "ABCD"], "layers": [collar]}) as asked, mock.patch.object(undress.listing, "search", found):
            answer, got, said = undress.grow(rows, raw, {"coat"}, "coat", told, work)
        self.assertEqual(("4 places" in asked.call_args[0][1], said), (True, ["collar came to light under coat: write openings, binding, lies and over into its row"]))
        self.assertEqual([x["id"] for x in got], ["coat", "collar", "trousers", "hair"])
        self.assertEqual(got[0], rows[0])
        self.assertEqual([x["id"] for x in answer], ["coat", "collar", "trousers", "hair"])
        self.assertEqual(int((np.asarray(Image.open(work / "2-layers/coat/labels/000/collar.png")) > 0).sum()), 120)
        for p in work.glob("2-layers/coat/labels/*/collar.png"):
            p.unlink()
        with mock.patch.object(undress.listing, "more", return_value=None):
            _, got, said = undress.grow(rows, raw, {"coat"}, "coat", told, work)
        self.assertEqual((got, len(said)), (rows, 4))
        with mock.patch.object(undress, "grow") as grow:
            (self.root / "wardrobe.json").write_text(json.dumps({"by": "character.json", "open": []}))
            self.go()
            grow.assert_not_called()

    def test_the_faults_of_the_grey_body_reach_the_page(self):
        (self.root / "body/greybody.json").write_text(json.dumps({"open": ["090 counted only for the depth"]}))
        self.assertEqual(json.loads((self.go() / "undress.json").read_text())["open"]["body"], ["090 counted only for the depth"])

    def test_what_stayed_open_outlives_a_stop(self):
        thing = lambda id, type, covers: {"id": id, "type": type, "name": f"dark {id}", "find": id, "looks": "Plain.", "covers": covers}
        raw = [thing("coat", "garment", ["chest", "belly", "arms"]), thing("vest", "garment", ["chest"]), thing("trousers", "legwear", ["hips", "legs"])]
        character, stops = {**PERSON, "layers": undress.wardrobe.layers(raw)}, iter([None, "stopped"])
        listed, body = {"by": "vision model", "answer": raw}, self.root / "body"

        def tool(name, *words):
            fault = next(stops, None)
            return SimpleNamespace(returncode=int(bool(fault)), stdout='{"ok": true}', stderr=fault or "")
        grow = lambda rows, raw, gone, last, told, work: (raw, rows, [f"under {last} something is open"])
        (self.root / "w").mkdir()
        with mock.patch.object(undress, "tool", tool), mock.patch.object(undress, "grow", grow):
            with self.assertRaisesRegex(RuntimeError, "stopped"):
                undress.take_off(character, listed, self.root / "sheet", body, self.root / "w", 1)
            _, _, left = undress.take_off(character, listed, self.root / "sheet", body, self.root / "w", 1)
        self.assertIn("under coat something is open", left)

    def test_white_and_dark_cloth_is_not_the_dummy(self):
        was, body = np.full((80, 60, 3), (150, 60, 40), "uint8"), np.zeros((80, 60, 4), "uint8")
        body[10:70, 10:50] = 165, 165, 165, 255
        Image.fromarray(was).save(self.root / "was.png")
        Image.fromarray(body).save(self.root / "b.png")
        for shade, dummy in ((238, False), (50, False), (100, False), (138, True), (180, False)):
            now = was.copy()
            now[10:70, 10:50] = shade
            Image.fromarray(now).save(self.root / "now.png")
            self.assertEqual(bool(undress.grey(self.root / "now.png", self.root / "was.png", self.root / "b.png")[20:60, 20:40].mean() > .5), dummy, shade)

    def test_cloth_in_the_grey_of_the_dummy_gives_the_dummy_another_grey(self):
        row = lambda id, colour, **more: {"id": id, "colour": colour, **more}
        self.assertEqual(plan.shade([row("coat", "#305030"), row("shirt", "#e8e8e8")]), (138, []))
        self.assertEqual(plan.shade([row("coat", "#8c8c90"), row("hair", "#505050", kind="hair")]), (78, []))
        self.assertEqual(plan.shade([row("coat", "#808080")]), (138, []))      # an unknown colour
        self.assertEqual(plan.shade([row("coat", "#8c8c90"), row("boots", "#505054")])[1], ["coat"])
        coat = {**COAT, "name": "grey coat", "colour": "#8c8c90"}
        told = plan.figure({**PERSON, "layers": [coat]}, self.root / "sheet", self.root / "body", self.root / "w")
        self.assertEqual(told["dummy"], 78)
        with mock.patch.object(undress, "tool", return_value=SimpleNamespace(returncode=0, stdout='{"ok": true}', stderr="")):
            (self.root / "w").mkdir()
            both = {**PERSON, "layers": [coat, {**COAT, "id": "boots", "name": "dark boots", "colour": "#505054"}]}
            _, _, left = undress.take_off(both, {}, self.root / "sheet", self.root / "body", self.root / "w", 1)
        self.assertEqual(left, ["grey coat cannot be told from the dummy, look at it"])

    def test_grey_cloth_is_found_where_no_dummy_can_come_out(self):
        """a coat comes off and a grey shirt nobody listed is under it"""
        body = np.zeros((60, 40, 4), "uint8")
        body[5:55, 5:35] = 165, 165, 165, 255
        for a in plan.ANGLES:
            Image.fromarray(body).save(self.root / f"body/body_{a}.png")
        thing = lambda id, type, covers: {"id": id, "type": type, "name": f"dark {id}", "find": id, "looks": "Plain.", "covers": covers}
        raw = [thing("coat", "garment", ["chest", "belly", "arms"]), thing("trousers", "legwear", ["legs"])]
        whole = np.full((60, 40), True)
        rest = whole.copy()
        rest[12:30, 10:30] = False
        for bare in (False, True):
            work, rows = self.root / f"work{bare}", undress.wardrobe.layers(raw)
            for a in plan.ANGLES:
                for folder, marks in (("_work/00-dressed", {"figure": whole, "coat": whole}), ("coat", {"figure": whole, "trousers": rest})):
                    (work / "2-layers" / folder / "labels" / a).mkdir(parents=True)
                    for n, m in marks.items():
                        Image.fromarray(m.astype("uint8") * 255).save(work / "2-layers" / folder / "labels" / a / f"{n}.png")
                now = np.full((60, 40, 3), 255, "uint8")
                now[12:30, 10:30] = 138
                Image.fromarray(now).save(work / f"2-layers/coat/without_{a}.png")
            told = plan.figure({**PERSON, "layers": rows}, self.root / "sheet", self.root / "body", work)
            told["layers"][0]["bare"] = bare
            with mock.patch.object(undress.listing, "more", return_value=None) as asked:
                *_, said = undress.grow(rows, raw, {"coat"}, "coat", told, work)
            self.assertEqual(asked.called, not bare)
            self.assertEqual("under coat the plain grey in view 000, 090, 180, 270 was taken for the dummy" in " ".join(undress.plain_grey(told, work)), bare)

    def test_the_grey_that_was_drawn_with_stays(self):
        coat, work = {**COAT, "colour": "#8c8c90"}, self.root / "w"
        listed, answer = {**PERSON, "layers": [coat]}, SimpleNamespace(returncode=0, stdout='{"ok": true}', stderr="")
        body = np.zeros((60, 40, 4), "uint8")
        body[5:55, 5:35] = 165, 165, 165, 255
        for a in plan.ANGLES:
            Image.fromarray(body).save(self.root / f"body/body_{a}.png")
        go = lambda c: undress.take_off(c, {}, self.root / "sheet", self.root / "body", work, 1)
        work.mkdir()
        with mock.patch.object(undress, "tool", return_value=answer):
            self.assertEqual(go(listed)[1]["dummy"], 78)
            other = {**PERSON, "layers": [COAT]}
            self.assertEqual(go(other)[1]["dummy"], 138)             # nothing is drawn yet
            (work / "2-layers/coat").mkdir(parents=True)
            now = np.full((60, 40, 3), 255, "uint8")
            now[12:30, 10:30] = 138
            Image.fromarray(now).save(work / "2-layers/coat/without_000.png")
            _, told, left = go(listed)
            self.assertEqual(told["dummy"], 138)
            self.assertIn("cannot be told from the dummy", " ".join(left))
            self.assertIn("under coat the plain grey in view 000 was taken", " ".join(left))      # the last layer, of a list written by hand
            told.pop("dummy")
            (work / "figure.json").write_text(json.dumps(told))      # work from before the second grey
            self.assertEqual(go(listed)[1]["dummy"], 138)

    def test_another_list_of_the_model_is_another_work(self):
        def go(answer, by="vision model"):
            (self.root / "wardrobe.json").write_text(json.dumps({"by": by, "answer": answer, "open": []}))
            with mock.patch.object(undress, "take_off", side_effect=lambda c, l, s, b, work, t: (_ for _ in ()).throw(KeyError(str(work)))), self.assertRaises(KeyError) as e:
                self.go()
            return e.exception.args[0]
        self.assertEqual(go([{"id": "coat"}]), go([{"id": "coat"}]))
        self.assertNotEqual(go([{"id": "coat"}]), go([{"id": "cape"}]))

    def test_more_of_a_listed_thing_is_marked_and_said(self):
        thing = lambda id, type, covers: {"id": id, "type": type, "name": f"dark {id}", "find": id, "looks": "Plain.", "covers": covers}
        raw = [thing("coat", "garment", ["chest", "belly", "arms"]), thing("trousers", "legwear", ["legs"])]
        rows, work, whole = undress.wardrobe.layers(raw), self.root / "work", np.full((60, 40), True)
        rest = whole.copy()
        rest[12:18, 10:30] = False
        for a in plan.ANGLES:
            for folder, marks in (("_work/00-dressed", {"figure": whole, "coat": whole}), ("coat", {"figure": whole, "trousers": rest})):
                (work / "2-layers" / folder / "labels" / a).mkdir(parents=True)
                for n, m in marks.items():
                    Image.fromarray(m.astype("uint8") * 255).save(work / "2-layers" / folder / "labels" / a / f"{n}.png")
            Image.new("RGB", (40, 60), "red").save(work / f"2-layers/coat/without_{a}.png")
        told = plan.figure({**PERSON, "layers": rows}, self.root / "sheet", self.root / "body", work)
        with mock.patch.object(undress.listing, "more", return_value={"places": [{"n": n, "is": "trousers"} for n in "ABCD"]}):
            _, got, said = undress.grow(rows, raw, {"coat"}, "coat", told, work)
        self.assertEqual((got, len(said)), (rows, 4))
        self.assertIn("more of trousers came to light", said[0])
        self.assertTrue((np.asarray(Image.open(work / "2-layers/coat/labels/000/trousers.png")) > 0)[13:17, 11:29].all())

    def test_what_is_missing_is_named_before_any_drawing(self):
        for change, text in (({"age": 17}, "from 18 up"), ({"layers": []}, "layers is empty"),
                             ({"layers": [{**COAT, "take_off": {"say": "x", "colour": 1}}]}, "coat lacks take_off parts; .*unknown take_off colour")):
            (self.root / "character.json").write_text(json.dumps({**PERSON, **change}))
            with self.assertRaisesRegex(ValueError, text):
                self.go()
        (self.root / "body/body_180.png").unlink()
        with self.assertRaisesRegex(ValueError, "Missing pictures: body_180.png"):
            self.go()
        with self.assertRaisesRegex(ValueError, "under output/"):
            plan.validate({"work": "output/../x"})


if __name__ == "__main__":
    unittest.main()
