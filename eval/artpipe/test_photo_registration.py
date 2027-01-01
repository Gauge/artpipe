"""Regression checks for subject selection and camera evidence."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from workbench import photo_features, photo_register, photo_subject, photostart
from workbench.sight import Sight


class Registration(unittest.TestCase):
    def test_serialized_camera_preserves_axes_and_projection(self):
        cam = Sight(-49, 33, 17, 2.7, [14, 25, -17], [155, 241], 250., (390, 520))
        r = photo_register.rotation(cam)
        eye = (cam.at + cam.back * cam.distance) / 1000.
        k = photo_features.intrinsics(cam.size, cam.scale * cam.distance / max(cam.size))
        k[:2, 2] = cam.pixel
        row = photo_register.to_view("example.png", cam.size, (r, -r @ eye), k)
        again = Sight.read(row, cam.size)
        points = np.array([[0., 0., 0.], [4., 17., -12.], [-24., 5., 0.]])
        np.testing.assert_allclose(cam.project(points)[0], again.project(points)[0], atol=1e-7)

    def test_independence_and_reversed_baseline(self):
        second = Rotation.from_euler("y", 45., degrees=True).as_matrix()
        poses = {0: (np.eye(3), np.zeros(3)), 1: (second, np.array([1., 0., 0.]))}
        flipped = {0: poses[0], 1: (second, -poses[1][1])}
        pack = (poses, {}, {0, 1})
        _, sure, _ = photo_register.agreement({"features-auto": pack, "features-whole": pack}, 2)
        self.assertFalse(sure)
        _, sure, pairs = photo_register.agreement({"features-auto": pack, "model": (flipped, {}, {0, 1})}, 2)
        self.assertFalse(sure)
        self.assertTrue(pairs["0:1"]["disagreement_or_weak"][0]["half_turn_or_reversed"])
        _, sure, _ = photo_register.agreement({"features-auto": pack, "model": pack}, 2)
        self.assertEqual(sure, {0, 1})

    def test_command_registers_two_generated_fits_as_one_source(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            photos = [folder / f"photo-{i}.png" for i in (1, 2)]
            masks = [folder / f"mask-{i}.png" for i in (1, 2)]
            for path in photos:
                Image.new("RGB", (96, 96)).save(path)
            for path in masks:
                Image.new("RGBA", (96, 96), (40, 40, 40, 255)).save(path)
            cams = [Sight(yaw, 20., 0., .9, [0, 0, 0], [48, 48], 100., (96, 96)) for yaw in (0, 65)]
            rows = [{"name": photo.stem, **cam.told(), "provisional": True, "seed_fit_supported": True}
                    for photo, cam in zip(photos, cams)]
            indexed = dict(enumerate(rows))
            self.assertEqual(photo_register.from_views(indexed)[2], set())
            self.assertEqual(photo_register.from_views(indexed, seed=True)[2], {0, 1})
            seeds = [folder / f"idea-{i}.json" for i in (1, 2)]
            for path in seeds:
                path.write_text(json.dumps({"views": rows}))
            args = [*photos, "--cutouts", *masks, "--out", folder / "out",
                    "--seed-views", seeds[0], "--seed-views", seeds[1]]
            with redirect_stdout(io.StringIO()):
                self.assertEqual(photo_register.main([str(arg) for arg in args]), 0)
            result = json.loads((folder / "out/views.json").read_text())["views"]
            self.assertEqual(len(result), 2)
            self.assertTrue(all(view["provisional"] for view in result))

    def test_scene_agreement_alone_cannot_certify_a_moving_subject(self):
        poses = {0: (np.eye(3), np.zeros(3)), 1: (np.eye(3), np.array([1., 0., 0.]))}
        pack = (poses, {}, {0, 1})
        methods = {"a-scene": pack, "b-scene": pack}
        _, sure, _ = photo_register.agreement(methods, 2)
        self.assertFalse(sure)
        _, sure, _ = photo_register.agreement(methods, 2, {"0:1": {"a-scene": True}})
        self.assertEqual(sure, {0, 1})

    def test_baseline_disagreement_disqualifies_a_close_rotation(self):
        first = (np.eye(3), np.zeros(3))
        def pose_degrees(degrees):
            rad = np.radians(degrees)
            return {0: first, 1: (np.eye(3), np.array([np.cos(rad), np.sin(rad), 0.]))}, {}, {0, 1}
        solutions = {"baseline": pose_degrees(0), "a-model": pose_degrees(2), "z-model": pose_degrees(-6)}
        method, trusted, facts = photo_register.agreement(solutions, 2)
        self.assertEqual(trusted, {0, 1})
        self.assertNotEqual(method, "z-model")
        self.assertEqual(len(facts["0:1"]["agreement"]), 1)

    def test_mirrored_matrix_is_discarded(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "result.npz"
            r = np.diag([1., -1., 1.])
            np.savez(p, names=np.array(["view"]), w2c=np.column_stack([r, np.zeros(3)])[None], K=np.eye(3)[None])
            poses, _, _, report = photo_register.external(p, ["view"])
            self.assertFalse(poses)
            self.assertEqual(report["rejected_mirrored_or_invalid"], ["view"])

    def test_static_background_is_checked_against_object_matches(self):
        rng = np.random.default_rng(72)
        xyz = rng.uniform((-1.2, -.9, 2.0), (1.2, .9, 4.5), (150, 3))
        turn = Rotation.from_euler("y", 20., degrees=True).as_matrix()

        def pixel(p):
            return (p[:, :2] / p[:, 2:] * 430. + [240., 160.]).astype("f4")

        a = pixel(xyz)
        b = pixel(xyz @ turn.T + [1.1, .07, .25])
        subject = np.arange(len(a)) < 60
        self.assertEqual(photo_features.coherent(a, b, subject, ~subject), "static")
        other = Rotation.from_euler("z", 24., degrees=True).as_matrix()
        b[subject] = pixel((xyz[subject] @ other.T + [.1, .55, .37]) @ turn.T + [1.1, .07, .25])
        self.assertEqual(photo_features.coherent(a, b, subject, ~subject), "moved")
        self.assertEqual(photo_features.coherent(a, b, subject & False, ~subject), "motion-unknown")


class Selection(unittest.TestCase):
    def test_similar_named_objects_require_a_choice_or_point(self):
        a = np.zeros((80, 100), bool)
        a[20:60, 12:38] = True
        b = np.roll(a, 49, axis=1)
        picture = Image.new("RGB", (100, 80))
        self.assertEqual(photo_subject.identify(picture, None, [a, b], [], None)[1], "choice needed")
        selected, _ = photo_subject.identify(picture, [75., 40.], [a, b], [], None)
        np.testing.assert_array_equal(selected, b)
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "choose.jpg"
            photo_subject.numbered(picture, [a, b], file)
            self.assertTrue(file.exists())

    def test_occlusion_is_excluded_from_the_cutout_edge(self):
        object_mask = np.zeros((80, 100), bool)
        object_mask[20:60, 24:76] = True
        blocker = np.zeros_like(object_mask)
        blocker[17:73, 54:86] = True
        visible, hidden = photo_subject.evidence(object_mask, [blocker])
        cut = photostart.Cut("subject", Image.new("RGB", (100, 80)),
                             Image.fromarray(visible.astype("u1") * 255), 100,
                             hidden=Image.fromarray(hidden.astype("u1") * 255))
        self.assertLess(cut.ring[:, 0].max(), 54)
        self.assertFalse((visible & blocker).any())


if __name__ == "__main__":
    unittest.main()
