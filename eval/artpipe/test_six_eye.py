"""The vision model's look at step 6: regions from the rig, one line per fault, layers named, and never a verdict."""
import contextlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import six_eye
import six_page
import six_run
import six_steps as six
import vlm_client
from capabilities.dresslook import run as dresslook
import test_six_steps as steps

JOINTS = {k: np.array(v, float) for k, v in {"hips": (0, 1, 0), "neck": (0, 1.5, 0), "leftUpperLeg": (.1, .9, 0), "rightUpperLeg": (-.1, .9, 0),
                                             "leftLowerLeg": (.1, .5, 0), "rightLowerLeg": (-.1, .5, 0)}.items()}
NAMED = {"coat": "long coat", "boots": "boots", "belt": "second belt with a tail", "hair": "ponytail and hair"}


class SixEye(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        six.write(self.root / "character.json", dict(schema="artpipe.character/1", id="T", words="A grown baker.", style="flat", age=40, trunk="own", seed=7))
        steps.SixSteps.make(self, "6-objects")
        for a in six.TURN:
            self.draw(self.root / f"1-sheet/view_{a}.png")
            steps.picture(self.root / f"1-sheet/cut_{a}.png", alpha=True)
        for step in six.STEPS:      # the diagonals came later than the steps
            six.stamp(self.root, step, **{k: v for k, v in six.read(self.root / step / "step.json").items() if k in ("layers", "trunk", "layout")})
            six.review(self.root, step, "pass", "test", "looks right")
        for patch in (mock.patch.object(six_eye, "joints", lambda path: JOINTS), mock.patch.object(vlm_client, "configured", lambda role: True),
                      mock.patch.object(vlm_client, "ask_result", self.answer), mock.patch.object(vlm_client, "slot", lambda **k: contextlib.nullcontext())):
            patch.start()
            self.addCleanup(patch.stop)
        self.asked, self.say = [], {"faults": [{"part": "coat, left hip", "kind": "unpainted", "bad": 4, "model": "a white patch", "drawing": "brown wool"}]}

    def draw(self, path):
        im = Image.new("RGB", six.SIZE, "grey")
        ImageDraw.Draw(im).rectangle((300, 100, 500, 1100), fill="white")
        im.save(path)

    def answer(self, prompt, pictures, **options):
        self.asked.append((prompt, pictures))
        if isinstance(self.say, Exception):
            raise self.say
        return {"ok": True, "parsed": self.say}

    def test_regions_follow_the_joints_and_a_long_coat_gets_its_own(self):
        at = six_eye.rows(self.root, six_eye.masks(self.root))
        self.assertEqual(sorted(at), ["hanging cloth", "head", "legs", "torso"])      # the coat closes the gap between the knees
        knee = six.project(steps.CAMERA, "000", np.array([[0, .5, 0]]))[1][0]
        self.assertGreater(at["hanging cloth"]["000"][1], knee)
        self.assertLess(at["head"]["090"][1], at["torso"]["090"][1])
        two = np.zeros(six.SIZE[::-1], bool)
        two[100:1100, 300:390] = two[100:1100, 440:530] = True
        self.assertNotIn("hanging cloth", six_eye.rows(self.root, {"trousers": {a: two for a in six.ANGLES}}))

    def test_each_question_shows_the_same_place_twice(self):
        jobs = six_eye.questions(self.root, self.root / "6-objects", poses=False)
        self.assertEqual(len(jobs), 4 * 8)
        for region, angle, text, (drawn, made) in jobs:
            self.assertEqual(drawn.size, made.size)
            self.assertIn(f"{region} only", text)
        jobs = six_eye.questions(self.root, self.root / "6-objects")
        poses = [j for j in jobs if j[0].startswith("pose ")]
        self.assertEqual((len(poses), {len(j[3]) for j in poses}), (2 * len(six.POSES), {1}))
        self.assertIn("arms up", next(j[2] for j in poses if "arms" in j[0]))
        self.assertEqual([j[:2] for j in jobs[:4]], [("legs", "000"), ("legs", "090"), ("hanging cloth", "000"), ("hanging cloth", "090")])
        self.assertEqual({j[1] for j in jobs[:8]}, {"000", "090"})
        self.assertEqual({j[1] for j in jobs[8:16]}, {"180", "270"})
        self.assertEqual({j[0] for j in jobs[16:18]}, {"pose rest"})
        self.assertEqual([j[0] for j in jobs[18:34:4]], ["legs", "hanging cloth", "torso", "head"])      # the diagonals
        self.assertTrue(all(j[0].startswith("pose ") for j in jobs[34:]))

    def test_it_stops_when_the_time_is_over_and_says_so(self):
        now = [0.]

        def slow(prompt, pictures, **options):
            now[0] += 200
            return self.answer(prompt, pictures)
        with mock.patch.object(vlm_client, "ask_result", slow), mock.patch.object(six_eye.time, "monotonic", lambda: now[0]):
            found = six_eye.look(self.root, minutes=10)
        self.assertEqual((found["asked"], found["of"], found["answered"], found["why"]), (3, 46, 3, "stopped after 10 minutes"))
        self.assertEqual(found["rows"][0]["seen"], ["hanging cloth 000", "legs 000", "legs 090"])
        self.assertEqual(found["looked"], ["legs 000", "legs 090", "hanging cloth 000"])
        six.write(self.root / "6-objects/step.json", {**six.read(self.root / "6-objects/step.json"), "look_here": found})
        self.assertIn("answered 3 of 46 questions. Stopped after 10 minutes.", six_page.look_here(self.root, {"look_here": found}))

    def test_the_time_starts_with_the_first_free_place(self):
        now = [0.]

        @contextlib.contextmanager
        def busy(**options):
            now[0] += 3000                                           # others hold every place for fifty minutes
            yield 0, None

        def slow(prompt, pictures, **options):
            now[0] += 200
            return self.answer(prompt, pictures)
        with mock.patch.object(vlm_client, "slot", busy), mock.patch.object(vlm_client, "ask_result", slow), mock.patch.object(six_eye.time, "monotonic", lambda: now[0]):
            self.assertEqual(six_eye.look(self.root, minutes=10)["asked"], 3)

        def full(**options):
            raise TimeoutError("no place")
        with mock.patch.object(vlm_client, "slot", full):
            found = six_eye.look(self.root)
        self.assertEqual((found["asked"], found["rows"], found["why"]), (0, [], "the model had no free place for 60 minutes"))

    def test_what_the_model_often_invents_is_marked_unless_it_is_measured(self):
        f = lambda part, kind, model: {"part": part, "kind": kind, "bad": 3, "model": model}
        named = {"trousers": "trousers", "gloves": "gloves"}
        answers = [("legs", "000", [f("trousers", "width", "baggy and wide"), f("trousers", "torn", "ragged hem"), f("trousers", "colour", "near black")]), ("torso", "000", [f("gloves on the hand", "shape", "open hand with spread fingers")])]
        marks = lambda facts: {(r["piece"], x["kind"]): "often_a_mistake" in x for r in six_eye.joined(answers, named, {n: n for n in named}, facts) for x in r["faults"]}
        self.assertEqual(marks({}), {("trousers", "torn"): False, ("trousers", "width"): True, ("trousers", "colour"): True, ("gloves", "shape"): True})
        self.assertFalse(marks({"trousers": {"wider": True, "darker": False}})["trousers", "width"])
        self.assertIn("near black, often a mistake", " ".join(six_eye.lines({"rows": six_eye.joined(answers, named, {n: n for n in named})})))
        self.assertTrue(six_eye.doubtful("shape", "left hand", "open hand with spread fingers", "gloves", {}))
        facts = six_eye.measured(self.root, self.root / "6-objects")
        self.assertEqual(facts["coat"], {"wider": False, "darker": False})
        for a in six.TURN:
            im = Image.new("RGB", six.SIZE, "grey")
            ImageDraw.Draw(im).rectangle((260, 100, 540, 1100), fill="#a0a0a0")
            im.save(self.root / f"6-objects/turn_{a}.png")
        self.assertEqual(six_eye.measured(self.root, self.root / "6-objects")["coat"], {"wider": True, "darker": True})

    def test_one_line_per_piece_with_what_was_seen_once_last(self):
        f = lambda part, kind, bad: {"part": part, "kind": kind, "bad": bad, "model": f"{part} {kind}"}
        answers = [("head", "000", [f("scar", "missing", 5), f("coat hem", "torn", 3)]), ("torso", "090", [f("long coat", "unpainted", 4), "nonsense", {"kind": "shape"}]),
                   ("legs", "180", [f("boot laces", "missing", 2), f("trim", "colour", "much")]), ("pose walk", "000", [{"part": "coat", "what": "a leg comes through", "bad": 4}]),
                   ("legs", "000", [f("right boot (viewer's right)", "width", 2)])]
        self.say = {"places": [{"n": 1, "is": "body"}, {"n": 2, "is": "coat"}, {"n": 9, "is": "coat"}, {"n": 1, "is": "crown"}, 7]}
        rows = six_eye.gathered(answers, NAMED)
        self.assertIn("1. scar; 2. trim", self.asked[0][0])      # only what no name settles is asked, in one question
        self.assertEqual(len(self.asked), 1)
        self.assertEqual([(r["piece"], r["layer"], r["bad"], r["times"]) for r in rows], [("coat", True, 4, 4), ("boots", True, 2, 2), ("body", False, 5, 1)])
        self.assertEqual([x["kind"] for x in rows[0]["faults"]], ["moved", "unpainted", "torn", "colour"])
        said = six_eye.lines({"rows": rows})
        self.assertIn("Seen in 4 pictures: head 000, legs 180, pose walk 000, torso 090", said[0])
        self.assertIn("Seen once, in head 000", said[2])

    def test_a_place_finds_its_layer_by_name_only_when_that_is_plain(self):
        for word, layer in (("Coat", "coat"), ("boot cuffs", "boots"), ("ponytail over the belt", "hair"), ("belt tail (left)", "belt"), ("eyes", None), ("boots and belt", None)):
            self.assertEqual(six_eye.by_name(six_eye.plain(word), NAMED), layer)
        self.assertEqual(six_eye.plain("lower back"), "lower back")

    def test_it_reaches_the_record_the_page_and_the_command_but_decides_nothing(self):
        out = self.root / "_out"
        out.mkdir()
        dresslook.run({"character": "character.json", "objects": "6-objects"}, out, lambda p: self.root / p, None)
        found = json.loads((out / "step.json").read_text())["look_here"]
        self.assertEqual((found["asked"], found["answered"]), (46, 46))
        self.assertIn("coat, left hip, unpainted: a white patch (drawn: brown wool)", (out / "look.txt").read_text())
        before = six.gather(self.root)
        own = self.root / "6-objects/step.json"
        six.write(own, {**six.read(own), "look_here": found})
        self.assertEqual(six.gather(self.root), before)
        page = six_page.write(self.root, before, "").read_text()
        self.assertIn("Look here, worst first", page)
        (self.root / "6-objects/review.json").unlink()
        with mock.patch.object(six_run, "code_root", self.root):     # its lock lies under the output of this folder
            said = six_run.go(self.root)
        self.assertIn("coat: coat, left hip", said.get("look_here", [said["say"]])[0])
        self.draw(self.root / "6-objects/turn_000.png")      # other pictures: the old words no longer hold
        self.assertIn("belongs to older pictures", six_page.look_here(self.root, six.read(own)))

    def test_without_a_model_it_says_so_and_stops_asking(self):
        self.say = OSError("no route")
        found = six_eye.look(self.root)
        self.assertEqual((found["rows"], found["answered"], len(self.asked)), ([], 0, 1))
        self.assertIn("no route", found["why"])
        with mock.patch.object(vlm_client, "configured", lambda role: False):
            self.assertEqual(six_eye.look(self.root)["why"], "no vision model is set up")


if __name__ == "__main__":
    unittest.main()
