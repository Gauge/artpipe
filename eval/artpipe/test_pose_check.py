"""The pose check: joints of the drawn figure against the skeleton, and the redraw loop."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import pose_check
import pose_lib
import visual


def pixels(name, w=832, h=1216):
    return visual.skeleton_points({"pose": name}, w, h)


def found(points, confidence=.9):
    return {joint: (*points[i], confidence) for i, joint in pose_check.JOINTS.items()}


class CompareTests(unittest.TestCase):
    def test_a_figure_in_the_pose_passes_also_shifted_and_larger(self):
        for name in pose_lib.POSES:
            asked = pixels(name)
            near = [(x * 1.08 - 30, y * 1.08 - 40) for x, y in asked]
            with self.subTest(pose=name):
                self.assertEqual(pose_check.compare(asked, found(asked))["off"], 0)
                self.assertTrue(pose_check.compare(asked, found(near))["ok"])

    def test_a_standing_figure_does_not_pass_for_another_pose(self):
        standing = found(pixels("stand_apy"))
        for name in ("sit", "crouch", "kneel", "wave", "victory", "point"):
            with self.subTest(pose=name):
                row = pose_check.compare(pixels(name), standing)
                self.assertFalse(row["ok"])
                self.assertIn("reason", row)
        both_up = pose_check.compare(pixels("wave"), found(pixels("victory")))
        self.assertFalse(both_up["ok"])
        self.assertIn("l_wrist", both_up["reason"])

    def test_a_figure_seen_from_behind_and_lost_joints_are_named(self):
        asked = pixels("wave")
        turned = {("r" if n[0] == "l" else "l") + n[1:]: p for n, p in found(asked).items()}
        self.assertIn("other side", pose_check.compare(asked, turned)["reason"])
        some = {n: p for n, p in found(asked).items() if "wrist" not in n and "ankle" not in n}
        self.assertFalse(pose_check.compare(asked, some)["ok"])
        self.assertFalse(pose_check.compare(asked, found(asked, .1))["ok"])


class DrawTests(unittest.TestCase):
    def run_draw(self, verdicts, get=lambda: (object(), None), hint=(None, None)):
        self.asked = []

        def get_hint(step, path):
            self.asked.append(path.read_text())
            return hint

        graph = {"1": {"class_type": "KSampler", "inputs": {"seed": 7}}}
        seeds = []
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)

            def render(g):
                seeds.append(g["1"]["inputs"]["seed"])
                path = dest / f"pass-{len(seeds):02d}.png"
                path.write_text(str(seeds[-1]))
                return path

            rows = iter(verdicts)
            with patch.object(pose_check, "look", side_effect=lambda *a: next(rows)):
                first = pose_check.draw({"seed": 7}, [], dest, render, graph, get=get, get_hint=get_hint)
            return seeds, first.read_text(), json.loads((dest / "pose.json").read_text()), pose_check.warnings(dest)

    @staticmethod
    def row(ok, off):
        return {"ok": ok, "off": off, "joints": {"l_wrist": off}, "missing": [], **({} if ok else {"reason": "out of place: l_wrist"})}

    def test_it_draws_again_until_the_pose_is_taken(self):
        seeds, kept, doc, notes = self.run_draw([self.row(False, .4), self.row(True, .03)])
        self.assertEqual((seeds, kept, doc["ok"], doc["seed"], notes), ([7, 8], "8", True, 8, [doc["note"]]))
        self.assertIn("may lose the style", notes[0])
        self.assertNotIn("vision", notes[0])      # nobody named a model
        self.assertEqual(self.asked, ["8"])
        self.assertEqual(doc["tries"][0]["file"], "try-01.png")

    @staticmethod
    def seen(style=True, missing=()):
        return {"style_matches": style, "style_asked": "clay figure", "style_seen": "clay figure" if style else "photograph", "missing": list(missing)}

    def test_what_the_vision_model_misses_is_a_remark_and_changes_nothing(self):
        seeds, kept, doc, notes = self.run_draw([self.row(False, .4), self.row(True, .01)], hint=(self.seen(False, ["rolled map"]), None))
        self.assertEqual((seeds, kept, doc["ok"], doc["chosen"]), ([7, 8], "8", True, 2))
        self.assertIn("the style is photograph, asked was clay figure; not seen: rolled map", notes[0])
        self.assertIn("31 of 57", notes[0])
        self.assertIn("unproven", doc["tries"][1]["look"]["hint"])

    def test_a_hint_that_fails_keeps_the_picture_and_the_measure(self):
        seeds, kept, doc, notes = self.run_draw([self.row(False, .4), self.row(True, .01)], hint=(None, "out of memory"))
        self.assertEqual((seeds, kept, doc["ok"]), ([7, 8], "8", True))
        self.assertIn("was not given: out of memory", notes[0])
        import picture_gate
        step = {"prompt": "a clay man"}
        with patch.object(picture_gate, "asked", return_value=False), patch.object(picture_gate, "ready", side_effect=AssertionError):
            self.assertEqual(pose_check.hint(step, "a.png"), (None, None))
        for error in (RuntimeError("down"), KeyError("choices"), OSError("refused")):
            with patch.object(picture_gate, "asked", return_value=True), patch.object(picture_gate, "ready", side_effect=error):
                self.assertEqual(pose_check.hint(step, "a.png"), (None, str(error)))
        with patch.object(picture_gate, "asked", return_value=True), patch.object(picture_gate, "ready"), patch.object(picture_gate, "look", return_value=None):
            self.assertIn("no readable answer", pose_check.hint(step, "a.png")[1])

    def test_a_first_picture_in_the_pose_is_taken_without_the_vision_model(self):
        seeds, _, doc, notes = self.run_draw([self.row(True, .01)], hint=(self.seen(False), None))
        self.assertEqual((seeds, doc["ok"], notes, self.asked), ([7], True, [], []))
        self.assertNotIn("look", doc["tries"][0])

    def test_the_closest_try_is_kept_and_the_failure_is_said(self):
        seeds, kept, doc, notes = self.run_draw([self.row(False, v) for v in (.4, .2, .5, .3)])
        self.assertEqual((len(seeds), kept, doc["ok"]), (4, "8", False))
        self.assertIn("4 tries", notes[0])
        self.assertIn("l_wrist", notes[0])

    def test_without_the_finder_one_picture_is_drawn_and_the_step_says_so(self):
        seeds, _, doc, notes = self.run_draw([], get=lambda: (None, "models/detail/yolox_l.onnx not found"))
        self.assertEqual((seeds, doc["checked"], doc["ok"]), ([7], False, None))
        self.assertIn("not checked", notes[0])


class LookTests(unittest.TestCase):
    def test_the_answer_is_read_or_refused(self):
        import picture_gate
        row = picture_gate.parse_look('{"style_asked":"clay","style_seen":"photograph","style_matches":false,"missing":["rolled map"]}')
        self.assertEqual((row["style_matches"], row["missing"]), (False, ["rolled map"]))
        for bad in ("yes", "[]", '{"style_matches":"no","missing":[]}', '{"style_matches":true}'):
            self.assertIsNone(picture_gate.parse_look(bad))
        self.assertIn("'a clay man'", picture_gate.look_question("a clay man"))

    def test_the_local_answer_is_stored_and_read_again(self):
        import numpy as np
        from PIL import Image
        import picture_gate
        import reviewlog
        base = ROOT / "data/artpipe/tmp"  # a review log lies under the project
        base.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=base) as tmp:
            path = Path(tmp) / "a.png"
            Image.fromarray(np.full((32, 32, 3), 90, np.uint8)).save(path)
            log = reviewlog.ReviewLog(Path(tmp) / "log.jsonl")
            answer = '{"style_asked":"clay","style_seen":"clay","style_matches":true,"missing":[]}'
            with patch.object(picture_gate, "_local", return_value=[answer]) as asked, patch.object(reviewlog, "ReviewLog", return_value=log):
                rows = [picture_gate.look(path, "a clay man", {"type": "local"}) for _ in range(2)]
            self.assertEqual((rows[0], asked.call_count), (rows[1], 1))
            self.assertTrue(rows[0]["style_matches"])


class GraphTests(unittest.TestCase):
    def graph(self, **step):
        got = {}
        visual.visual({"kind": "pose", "prompt": "an adult baker", "seed": 1, **step}, None, str, got.update)
        return got

    def test_small_pictures_are_drawn_at_the_training_area_and_shrunk(self):
        nodes = self.graph(pose="wave", width=448, height=640).values()
        latent = next(n["inputs"] for n in nodes if n["class_type"] == "EmptyLatentImage")
        self.assertGreater(latent["width"] * latent["height"], 900_000)
        scale = next(n["inputs"] for n in nodes if n["class_type"] == "ImageScale")
        self.assertEqual((scale["width"], scale["height"]), (448, 640))
        self.assertNotIn("ImageScale", {n["class_type"] for n in self.graph(pose="wave").values()})

    def test_the_named_pose_is_put_in_words_once(self):
        def text(**step):
            return next(n["inputs"]["text"] for n in self.graph(**step).values() if n["class_type"] == "CLIPTextEncode")
        self.assertIn("sitting on a stool", text(pose="sit"))
        self.assertIn("sitting on a stool", text(pose="sit", prompt="an adult baker visiting a shop"))
        self.assertEqual(text(pose="sit", prompt="an adult baker sitting on a crate", added_words=False),
                         "an adult baker sitting on a crate")
        self.assertEqual(text(), "an adult baker")


if __name__ == "__main__":
    unittest.main()
