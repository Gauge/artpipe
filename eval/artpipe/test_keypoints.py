"""Unit tests for the keypoints block (no weights: a scripted estimator stands in for the models)."""

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1] / "tools/artpipe"), str(HERE / "blocks/keypoints")]

import keypoints  # noqa: E402
import layerset  # noqa: E402
import pose_scenes  # noqa: E402


def _bench(block, name="scoring"):
    """A bench module by path: several blocks have a `scoring.py`."""
    spec = importlib.util.spec_from_file_location(f"{block}_{name}", HERE / "blocks" / block / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


scoring = _bench("keypoints")


class Scripted:
    """Gives the same body wherever it is asked, seen correctly in the mirrored picture too."""

    animals = True

    def __init__(self, points, width, *, guess=(), found="person", kind="person", score=0.9):
        self.points, self.width, self.guess, self.kind, self.score = points, width, guess, kind, score
        self.rows = [(found, np.array([20.0, 20.0, 180.0, 280.0]), 0.8)] if found else []
        self.calls = 0

    def found(self, rgb):
        return self.rows

    def pose(self, kind, rgb, box):
        names = keypoints._names() if kind == "person" else list(keypoints.ANIMAL_POINTS)
        at = np.array([self.points.get(n, (100.0, 150.0)) for n in names], float)
        mirrored = self.calls % 2 == 1
        self.calls += 1
        if mirrored:
            at = at[keypoints._mirror_order(names)]
            at[:, 0] = self.width - at[:, 0]
        for name in self.guess:       # a guess lands on the same side of the picture in both passes
            i = names.index(name)
            at[keypoints._mirror_order(names)[i] if mirrored else i] = (40, 260)
        return names, at, np.full(len(names), self.score if kind == self.kind else 0.2)


POINTS = {"l_shoulder": (130.0, 80.0), "r_shoulder": (70.0, 80.0), "l_hip": (120.0, 160.0), "r_hip": (80.0, 160.0),
          "l_elbow": (150.0, 120.0), "r_elbow": (50.0, 120.0)}


def picture():
    rgba = np.zeros((300, 200, 4), np.uint8)
    rgba[20:280, 60:140] = (200, 90, 60, 255)
    return rgba


class Poses(unittest.TestCase):
    def test_names_mirror_onto_each_other(self):
        for names in (keypoints._names(), list(keypoints.ANIMAL_POINTS)):
            order = keypoints._mirror_order(names)
            self.assertEqual(len(set(names)), len(names))
            self.assertEqual([order[i] for i in order], list(range(len(names))))
            self.assertEqual(names[order[names.index("l_shoulder")]], "r_shoulder")

    def test_agreeing_passes_keep_position_and_side(self):
        doc = keypoints.detect(picture(), estimator=Scripted(POINTS, 200))
        subject = doc["subjects"][0]
        self.assertEqual(subject["points"]["l_shoulder"], {"x": 130.0, "y": 80.0, "confidence": 0.9, "source": "pose"})
        self.assertEqual(subject["points"]["neck"]["x"], 100.0)
        self.assertEqual(subject["side_agreement"], 1.0)

    def test_a_guess_loses_confidence(self):
        doc = keypoints.detect(picture(), estimator=Scripted(POINTS, 200, guess=("l_elbow",)), min_confidence=0)
        points = doc["subjects"][0]["points"]
        self.assertLess(points["l_elbow"]["confidence"], 0.2)
        self.assertGreater(points["r_shoulder"]["confidence"], 0.8)

    def test_a_person_the_detector_calls_an_animal(self):
        doc = keypoints.detect(picture(), estimator=Scripted(POINTS, 200, found="animal"))
        self.assertEqual([s["kind"] for s in doc["subjects"]], ["person"])

    def test_silhouette_stands_in_for_the_detector_or_nothing_is_claimed(self):
        doc = keypoints.detect(picture(), estimator=Scripted(POINTS, 200, found=None))
        self.assertEqual(doc["subjects"][0]["found_by"], "silhouette")
        doc = keypoints.detect(picture(), estimator=Scripted(POINTS, 200, found=None, score=0.3))
        self.assertEqual(doc["subjects"], [])
        self.assertIsNotNone(doc["geometry"])

    def test_a_softened_copy_is_tried_where_pixel_blocks_hide_the_pose(self):
        class Blocky(Scripted):
            def pose(self, kind, rgb, box):
                self.score = 0.8 if len(np.unique(rgb)) > 8 else 0.2        # reads only the softened picture
                return super().pose(kind, rgb, box)
        picture = np.full((300, 200, 4), 255, np.uint8)
        picture[40:260, 60:140, :3] = 0
        doc = keypoints.detect(picture, estimator=Blocky(POINTS, 200, found=None))
        self.assertEqual((doc["subjects"][0]["found_by"], doc["subjects"][0]["body_confidence"] > 0.5), ("silhouette", True))

    def test_parts_and_missing_animal_model(self):
        fake = Scripted(POINTS, 200)
        fake.animals = False
        doc = keypoints.detect(picture(), estimator=fake, parts=("hands",))
        self.assertTrue(all("hand" in n or n[2:].startswith(keypoints.FINGERS) for n in doc["subjects"][0]["points"]))
        self.assertIn("--component rtmpose-ap10k", doc["animals"])


class Geometry(unittest.TestCase):
    def test_shapes_match_their_answers(self):
        for i, kind in enumerate(pose_scenes.SHAPES):
            for angle in (0, 25):
                rgba, answer = pose_scenes.shape(kind, angle, "flat_vector", seed=i)
                values = scoring.shape(keypoints.detect(rgba, subject="object"), answer)
                for name, value in values.items():
                    self.assertLessEqual(value, scoring.LIMITS[name][1], (kind, angle, name))

    def test_no_silhouette_on_a_busy_picture(self):
        rgb = np.random.default_rng(1).integers(0, 255, (120, 160, 3), np.uint8)
        doc = keypoints.detect(np.dstack([rgb, np.full((120, 160), 255, np.uint8)]), subject="object")
        self.assertEqual((doc["mask"], doc["geometry"]), ("none", None))

    def test_a_small_figure_in_a_drawn_scene_gets_no_shape_points_of_the_scene(self):
        rgba = np.full((300, 200, 4), 255, np.uint8)
        rgba[10:200, 8:192, :3] = 150                    # a pencil sky with a paper margin
        rgba[205:290, 80:115, :3] = (60, 50, 40)
        fake = Scripted({}, 200)
        fake.rows = [("person", np.array([78.0, 204.0, 117.0, 291.0]), 0.9)]
        doc = keypoints.detect(rgba, estimator=fake)
        self.assertEqual((len(doc["subjects"]), doc["mask"], doc["geometry"]), (1, "none", None))
        rgba[10:200, 8:192, :3] = 255                    # the same figure alone keeps them
        doc = keypoints.detect(rgba, estimator=fake)
        self.assertEqual((doc["mask"], doc["geometry"]["box"]), ("backdrop", [80, 205, 115, 290]))

    def test_a_tall_figure_does_not_take_the_edges_of_a_painted_page(self):
        rgba = np.full((300, 300, 4), 255, np.uint8)
        rgba[10:290, 10:290, :3] = 160
        rgba[30:270, 90:210, :3] = 50
        fake = Scripted({}, 300)
        fake.rows = [("person", np.array([90., 30., 210., 270.]), 0.9)]
        doc = keypoints.detect(rgba, estimator=fake)
        self.assertEqual((len(doc["subjects"]), doc["mask"], doc["geometry"]), (1, "none", None))
        rgba[rgba[..., 0] == 160] = 255
        self.assertEqual(keypoints.detect(rgba, estimator=fake)["geometry"]["box"], [90, 30, 210, 270])

    def test_extremes_cut_by_the_canvas_are_unsure(self):
        rgba = np.zeros((100, 100, 4), np.uint8)
        rgba[40:, 30:60] = 255
        points = keypoints.detect(rgba, subject="object")["geometry"]["points"]
        self.assertLess(points["bottom"]["confidence"], 0.5)
        self.assertEqual(points["top"]["confidence"], 1.0)


class Pivots(unittest.TestCase):
    def layers(self):
        layers = layerset.LayerSet(200, 300)
        for name, (x0, y0, x1, y1), side in (("torso", (70, 70, 130, 170), None), ("upper_arm_l", (125, 75, 155, 125), "l"),
                                             ("upper_arm_r", (45, 75, 75, 125), "r")):
            rgba = np.zeros((300, 200, 4), np.uint8)
            rgba[y0:y1, x0:x1] = 255
            layers.add(name, rgba, role="part", side=side)
        return layers

    def test_trusted_joints_replace_overlap_guesses(self):
        layers = self.layers()
        doc = keypoints.detect(picture(), estimator=Scripted(POINTS, 200, guess=("r_shoulder",)))
        got, before = keypoints.layer_pivots(layers, doc), layers.pivots()
        self.assertEqual((got["upper_arm_l"]["x"], got["upper_arm_l"]["y"], got["upper_arm_l"]["source"]), (130.0, 80.0, "keypoint"))
        self.assertEqual(got["upper_arm_l"]["parent"], before["upper_arm_l"]["parent"])
        self.assertEqual({k: got["upper_arm_r"][k] for k in before["upper_arm_r"]}, before["upper_arm_r"])
        self.assertIsNone(got["upper_arm_r"]["confidence"])


class Files(unittest.TestCase):
    def test_step_writes_json_and_preview(self):
        with tempfile.TemporaryDirectory() as tmp:
            Image.fromarray(picture()).save(Path(tmp) / "in.png")
            out = keypoints.run_step({"input": "in.png"}, tmp, lambda p: Path(tmp) / p, estimator=Scripted(POINTS, 200))
            self.assertEqual(json.loads(out.read_text())["schema"], keypoints.SCHEMA)
            with Image.open(Path(tmp) / "preview.png") as im:
                self.assertEqual(im.size, (200, 300))


class Bench(unittest.TestCase):
    def test_every_plant_fails_its_target_and_the_key_passes(self):
        _, answer = pose_scenes.shape("stool", 0, "flat_vector")
        person = {n: [*p, 1] for n, p in POINTS.items()}
        person.update({"l_knee": [125, 210, 1], "r_knee": [75, 210, 1], "l_hand_wrist": [150, 150, 1]})
        person.update({f"l_{f}_{k + 1}": [150 + 3 * i, 154 + 5 * k, 1] for i, f in enumerate(keypoints.FINGERS) for k in range(4)})
        ok = lambda c: harness_op(c)  # noqa: E731
        for kind, key, size, score in (("object", answer, 340.0, scoring.shape),
                                       ("person", person, 260.0, lambda d, a: scoring.person(d, a, "person", 260.0))):
            clean = scoring.checks(score(scoring.perfect(key, kind, size), key))
            self.assertTrue(all(map(ok, clean)), clean)
            for plant, target in scoring.PLANTS.items():
                if target in {c["name"] for c in clean}:
                    bad = scoring.checks(score(scoring.plant(plant, scoring.perfect(key, kind, size), size), key))
                    self.assertFalse(ok(next(c for c in bad if c["name"] == target)), plant)


def harness_op(check):
    return {"<=": check["value"] <= check["limit"], ">=": check["value"] >= check["limit"],
            "==": check["value"] == check["limit"]}[check["op"]]


if __name__ == "__main__":
    unittest.main()
