"""Second opinions on body parts: agreement, sides, additions, and what happens without the extra models. No model runs."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import part_find  # noqa: E402
import part_split  # noqa: E402

SKIN, SHIRT, SHOE = (220, 170, 140), (60, 90, 160), (90, 50, 30)
# A figure facing the viewer: its left arm is at image right.
ARM_R, ARM_L = (slice(60, 140), slice(40, 60)), (slice(60, 140), slice(140, 160))
POINTS = {"r_shoulder": (62, 62, .9), "r_elbow": (50, 100, .9), "r_wrist": (50, 135, .9),
          "l_shoulder": (138, 62, .9), "l_elbow": (150, 100, .9), "l_wrist": (150, 135, .9)}


def box_mask(*areas):
    m = np.zeros((240, 200), bool)
    for a in areas:
        m[a] = True
    return m


class PartFind(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        img = np.full((240, 200, 3), 235, np.uint8)
        img[60:160, 60:140] = SHIRT
        img[ARM_R] = img[ARM_L] = SKIN
        Image.fromarray(img).save(self.tmp / "p.png")
        body = box_mask((slice(60, 160), slice(60, 140)), ARM_R, ARM_L)
        self.fig = {"name": "fig", "role": "figure", "mask": body.astype(np.float32), "figure": None}

    def run_split(self, sam, classes, *, body="person", points=POINTS, parts=("arm",), **kw):
        """sam: masks the text finder returns for "arm"; classes: {engine: {class: mask}} of the people models."""
        def predictor(pil, phrases):
            # The crop is scaled; rebuild each mask at the crop's size.
            box = part_find.__dict__["_crop"]
            return [([.8] * len(sam), [self.scaled(m, box, pil.size) for m in sam], [self.scaled(m, box, pil.size).astype(np.float32) for m in sam])
                    if ph == "arm" and sam else ([], [], []) for ph in phrases]

        import part_split
        part_find.__dict__["_crop"] = part_split.crop_box(self.fig["mask"])
        self.addCleanup(part_find.__dict__.pop, "_crop", None)

        def worker(engine, crops, weights, priority):
            x0, y0, x1, y1 = part_find._figure_box(self.fig["mask"])
            return [{n: m[y0:y1, x0:x1] for n, m in classes.get(engine, {}).items()}]
        kw.setdefault("worker", worker)
        kw.setdefault("pose", lambda rgba, mask: points)
        rows, report = part_find.split_many([{"image": self.tmp / "p.png", "elements": [self.fig], "parts": list(parts), "body": body}],
                                            out_root=self.tmp / "o", predictor=predictor, **kw)[0]
        return rows, report

    @staticmethod
    def scaled(mask, box, size):
        x0, y0, x1, y1 = box
        return np.asarray(Image.fromarray(mask[y0:y1, x0:x1]).resize(size, Image.NEAREST))

    def test_agreement_is_a_sign_and_gives_the_side(self):
        rows, report = self.run_split([box_mask(ARM_R), box_mask(ARM_L)], {"body_parser": {"handwear": box_mask(ARM_R, ARM_L)}})
        self.assertEqual([(r["name"], r["side"], r["signs"]) for r in rows],
                         [("fig_arm_1", "r", ["sam3", "body_parser"]), ("fig_arm_2", "l", ["sam3", "body_parser"])])
        self.assertEqual(report["finders"]["added"], [])

    def test_a_part_only_the_parser_saw_needs_the_pose(self):
        sees = {"body_parser": {"handwear": box_mask(ARM_R, ARM_L)}}
        rows, report = self.run_split([box_mask(ARM_R)], sees)
        added = [r for r in rows if r["source"] == "body_parser"]
        self.assertEqual([(r["name"], r["side"], r["signs"]) for r in added], [("fig_arm_l", "l", ["body_parser", "pose"])])
        self.assertEqual(added[0]["area"], 80 * 20)
        self.assertEqual(report["finders"]["added"], ["fig_arm_l"])
        rows, _ = self.run_split([box_mask(ARM_R)], sees, points={})
        self.assertEqual([r["source"] for r in rows], ["part_split"])

    def test_no_third_arm(self):
        thirds = [box_mask((slice(60, 80), slice(40, 60))), box_mask((slice(120, 140), slice(40, 60)))]
        rows, _ = self.run_split(thirds, {"body_parser": {"handwear": box_mask(ARM_R, ARM_L)}})
        self.assertEqual([r["source"] for r in rows], ["part_split"] * 2)

    def test_a_find_nothing_confirms_keeps_one_sign(self):
        chest = box_mask((slice(70, 110), slice(70, 130)))
        rows, _ = self.run_split([chest], {"body_parser": {"handwear": box_mask(ARM_R, ARM_L)}})
        self.assertEqual(rows[0]["signs"], ["sam3"])

    def test_a_missing_part_that_was_added_is_no_longer_missing(self):
        _, report = self.run_split([], {"body_parser": {"handwear": box_mask(ARM_R)}})
        self.assertEqual(report["finders"]["added"], ["fig_arm_r"])
        self.assertEqual(report["missing"], [])

    def test_without_the_models_sam3_answers_and_the_report_says_so(self):
        with mock.patch.object(part_find, "find_weights", side_effect=FileNotFoundError("models/x not found")):
            rows, report = self.run_split([box_mask(ARM_R)], {}, worker=None)
        self.assertEqual(rows[0]["signs"], ["sam3"])
        self.assertEqual(report["finders"]["used"], ["sam3"])
        self.assertEqual(set(report["finders"]["missing"]), set(part_find.ENGINES))

    def test_plan_and_result_name_the_missing_helpers(self):
        from capabilities.partsplit import plan

        step = {"input": "p.png", "mask": "m.png", "body": "person"}
        with mock.patch.object(part_find, "find_weights", side_effect=FileNotFoundError("models/x not found")):
            said, = plan.plan_notes(step)
            self.assertEqual(plan.plan_notes({**step, "body": "quadruped"}), [])
            _, report = self.run_split([box_mask(ARM_R)], {}, worker=None)
        told = part_find.note(report["finders"]["missing"])
        for text in ("body parser", "Sapiens2", "stays in the body", "LICENSES.md"):
            self.assertIn(text, said)
            self.assertIn(text, told)
        self.assertIn("models/x not found", told)
        (self.tmp / "tree.json").write_text(json.dumps({"figure": "fig", "report": report}))
        self.assertEqual(part_split.warnings(self.tmp), ["fig: " + told])
        with mock.patch.object(part_find, "available", return_value=({}, {})):
            self.assertEqual(plan.plan_notes(step), [])

    def test_a_people_model_that_fails_does_not_stop_the_split(self):
        def broken(*_):
            raise RuntimeError("out of memory")
        rows, report = self.run_split([box_mask(ARM_R)], {}, worker=broken)
        self.assertEqual(len(rows), 1)
        self.assertIn("out of memory", report["finders"]["missing"]["sapiens"])

    def test_without_the_pose_model_nothing_is_added_and_the_rest_stands(self):
        def gone(*_):
            raise FileNotFoundError("models/detail/pose.onnx not found")
        rows, report = self.run_split([box_mask(ARM_R)], {"body_parser": {"handwear": box_mask(ARM_R)}, "sapiens": {}}, pose=gone)
        self.assertEqual([(r["source"], r["signs"]) for r in rows], [("part_split", ["sam3", "body_parser"])])
        self.assertIn("not found", report["finders"]["missing"]["pose"])
        self.assertEqual(report["finders"]["added"], [])

    def test_people_models_stay_off_other_bodies(self):
        rows, report = self.run_split([box_mask(ARM_R)], {}, body="quadruped", worker=lambda *_: self.fail("ran"))
        self.assertEqual(report["finders"]["used"], ["sam3"])
        self.assertEqual(rows[0]["signs"], ["sam3"])

    def test_touching_arms_are_shared_by_the_nearer_limb(self):
        both = box_mask((slice(60, 140), slice(40, 160)))
        got = part_find.by_side(both, "arm", POINTS)
        self.assertGreater(got["r"][:, :101].sum(), 0.99 * got["r"].sum())
        self.assertFalse((got["r"] & got["l"]).any())
        self.assertTrue(((got["r"] | got["l"]) == both).all())


class Lease(unittest.TestCase):
    def test_the_model_leaves_the_card_before_the_lease_ends(self):
        import contextlib
        import json
        import weakref
        import segment

        order, models = [], []

        class Model:
            def __call__(self, crop):
                return {"skin": np.ones(crop.shape[:2], bool)}

        def load(*_):
            models.append(weakref.ref(model := Model()))
            return model

        @contextlib.contextmanager
        def lease(*_, **__):
            order.append("lease")
            yield
            order.append("lease ends")

        torch = mock.MagicMock()
        torch.cuda.is_available.return_value = True
        torch.cuda.max_memory_allocated.return_value = 0
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "job.json").write_text(json.dumps({"engine": "body_parser", "priority": 1, "weights": "w"}))
            np.savez(tmp / "in.npz", **{"0": np.zeros((4, 4, 3), np.uint8)})
            with (mock.patch.dict(sys.modules, {"torch": torch, "broker_runner": mock.Mock(gpu=lease)}),
                  mock.patch.object(part_find, "_load_parser", load), mock.patch("step_measure.peak"),
                  mock.patch("host_info.worker_card", return_value="cuda"),      # the suite hides the real card
                  mock.patch.object(segment, "make_gpu_room", lambda _: order.append("room")),
                  mock.patch.object(segment, "close_card",
                                    lambda: order.append(("closed", "model gone" if models[0]() is None else "model held")))):
                part_find._work(tmp)
            with np.load(tmp / "out.npz") as z:
                self.assertEqual(z.files, ["0:skin"])
        self.assertEqual(order, ["lease", "room", ("closed", "model gone"), "lease ends"])


class HandPoints(unittest.TestCase):
    """A stand-in hand model that always puts its joints on the same places of its input."""

    class Session:
        def __init__(self, score):
            self.score = score

        def get_inputs(self):
            return [type("I", (), {"name": "input"})]

        def run(self, _, feed):
            x, y = np.zeros((1, 21, 512), np.float32), np.zeros((1, 21, 512), np.float32)
            x[0, :, 256] = self.score                       # on the mirror axis, so both passes agree
            y[0, np.arange(21), 100 + 15 * np.arange(21)] = self.score
            return x, y

    def ask(self, score, points=None):
        return part_find.hand_points(np.zeros((200, 200, 3), np.uint8), [50, 50, 110, 110], "l", points, session=self.Session(score))

    def test_two_models_in_one_place_are_sure(self):
        points, facts = self.ask(0.2)
        self.assertFalse(facts["sure"])
        self.assertIn("l_index_4", points)
        self.assertTrue(self.ask(0.2, points)[1]["sure"])
        moved = {n: (x + 30, y, c) for n, (x, y, c) in points.items()}
        facts = self.ask(0.2, moved)[1]
        self.assertFalse(facts["sure"])
        self.assertIn("disagree", facts["why"])

    def test_a_certain_second_model_is_enough(self):
        self.assertTrue(self.ask(0.6)[1]["sure"])

    def test_without_the_model_nothing_is_sure(self):
        with mock.patch.object(part_find, "hand_model", side_effect=FileNotFoundError("gone")):
            points, facts = part_find.hand_points(np.zeros((9, 9, 3), np.uint8), [0, 0, 9, 9], "l")
        self.assertEqual(points, {})
        self.assertFalse(facts["sure"])


if __name__ == "__main__":
    unittest.main()
