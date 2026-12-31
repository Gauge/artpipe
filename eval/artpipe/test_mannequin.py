"""Synthetic body mesh fixtures for projection, occlusion and pose control maps."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))

import mannequin


def helpers():
    out = {"head": [0, 1.4, 0]}
    for side, sign in (("l", 1), ("r", -1)):
        for name, xyz in {
            "eye": (.12, 1.6, .36), "shoulder": (.45, 1.05, .04), "elbow": (.72, .78, .11),
            "hand": (.95, .58, .18), "upper-leg": (.27, .57, -.02), "knee": (.26, .25, .08),
            "ankle": (.23, -.05, .1), "toe-1-3": (.18, -.29, .52), "toe-5-4": (.38, -.30, .35),
        }.items():
            out[f"{side}-{name}"] = [sign * xyz[0], *xyz[1:]]
        for finger in range(1, 6):
            for segment in range(1, 5):
                out[f"{side}-finger-{finger}-{segment}"] = [
                    sign * (.95 + segment * .09), .53 + .04 * finger, .18 + .02 * (finger - segment)]
    return out


BODY_VERTICES = [
    [-.65, -.45, -.22], [.65, -.45, -.22], [.68, 1.78, -.22], [-.61, 1.79, -.22],
    [-.58, -.45, .38], [.58, -.45, .42], [.60, 1.71, .44], [-.58, 1.73, .38],
    [0, 1.63, .67], [-.74, 1.48, .03], [.79, 1.47, .01], [0, 2.15, -.12],
]
FACES = [[1, 4, 3, 2], [1, 5, 8, 4], [2, 3, 7, 6], [1, 2, 6, 5], [4, 8, 12, 7, 3],
         [5, 6, 7, 9], [7, 8, 9], [8, 5, 9], [4, 10, 8], [3, 7, 11]]
RASTER_IDS = [
    [1, 1, -1, -1, -1, -1], [1, 1, 1, 0, -1, -1], [1, 1, 1, -1, -1, -1],
    [-1, 1, -1, -1, -1, -1], [-1, -1, -1, -1, -1, -1],
]
MISS = -np.inf
RASTER_DEPTH = [
    [1.613636364, 1.204545455, MISS, MISS, MISS, MISS],
    [2.068181818, 1.659090909, 1.25, 1.352272727, MISS, MISS],
    [2.522727273, 2.113636364, 1.704545455, MISS, MISS, MISS],
    [MISS, 2.568181818, MISS, MISS, MISS, MISS],
    [MISS, MISS, MISS, MISS, MISS, MISS],
]
SCALE_VALUE = 29.76923076923077
FACE_VALUES = [[24., 21.78, 1., .67], [52.05, 21.78, 1., 0.],
               [120., 21.78, 0., -.67], [156.56, 21.78, 1., .5488]]
HAND_CONFIDENCE = [[1., 1.], [1., .4], [1., 1.], [1., 1.]]
PROJECTIONS = "01b75e84a2a22d86a2a982826c419914a1c992c127b75985adbc606c94cb2324"
PASS_BYTES = {
    "depth": "439abde2bec1811a7a826c7bbc56d2f2d8b761e8e3e236b97bf2668c3eea3950",
    "normal": "e5d900b1bdf9a4c5332fe11e657291e3fdaaef18f47b06d3722aa1692b5318fd",
    "clay": "9a2060b1dd11b9dcc98d30831ae8f1d7925429d69c4ffd63c35eb91b29bfab5b",
    "pose": "1c2db494a95e338535dc28c062a2d55f4d368c20f4dc4a54da1e26eb14e27f03",
    "mask": "9e54b255300e10020744a752ba106ca06629710bbb2976981b84e6db45a9e4ce",
}


class MannequinTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def obj(self):
        points = list(BODY_VERTICES)
        skeleton = helpers()
        rows = ["g body"] + ["f " + " ".join(f"{vertex}/1/1" for vertex in face) for face in FACES]
        for name, point in skeleton.items():
            rows.append(f"g joint-{name}")
            first = len(points) + 1
            points.extend([[point[0] + dx, *point[1:]] for dx in (-.01, 0, .01)])
            rows.append(f"f {first} {first + 1} {first + 2}")
        path = self.root / "body.obj"
        path.write_text("\n".join(["# fixture", *("v " + " ".join(map(str, pt)) for pt in points), *rows]))
        return path

    def test_load_triangulates_body_and_averages_only_named_joint_helpers(self):
        data = mannequin.load(str(self.obj()))
        np.testing.assert_array_equal(data["verts"][:12], BODY_VERTICES)
        np.testing.assert_array_equal(data["tris"][:4], [[0, 3, 2], [0, 2, 1], [0, 4, 7], [0, 7, 3]])
        self.assertEqual(len(data["tris"]), 17)
        self.assertEqual(int(data["tris"].max()), 11)
        joints = data["joints"]
        np.testing.assert_allclose(joints["neck"], [0, 1.05, .04])
        np.testing.assert_allclose(joints["nose"], [0, 1.63, .67])
        for side, ear, heel in (("l", [.79, 1.47, .01], [.65, -.45, -.22]),
                                ("r", [-.74, 1.48, .03], [-.65, -.45, -.22])):
            np.testing.assert_allclose(joints[f"{side}_ear"], ear)
            np.testing.assert_allclose(joints[f"{side}_heel"], heel)
            np.testing.assert_allclose(joints[f"{side}_hand"][0], helpers()[f"{side}-hand"])
            np.testing.assert_allclose(joints[f"{side}_hand"][-1], helpers()[f"{side}-finger-5-4"])
            self.assertEqual(len(joints[f"{side}_hand"]), 21)
        path = self.root / "missing.obj"
        path.write_text("v 0 0 0\ng unrelated\nf 1 1 1\n")
        with self.assertRaisesRegex(ValueError, "no 'body' group"):
            mannequin.load(path)

    def test_keypoint_bands_exclude_more_extreme_points_outside_anatomical_ranges(self):
        j = helpers()
        j["l-eye"] = [.12, .1, .3]
        j["head"] = [0., .15, 0.]
        j["l-ankle"] = [0, 0, .1]
        j["r-ankle"] = [-.8, 0, .1]
        body = np.array([
            [0, 0, .45], [0, -.3, .9], [0, .43, 1.0],
            [.4, 0, 0], [-.8, 0, 0], [-1.1, .35, -.01],
            [.6, -.4, -3.], [.34, -.2, -2.], [.2, -.32, -.4], [-.75, -.33, -.5],
            [1.2, .1, 0.],
        ])
        pts = mannequin._keypoints(body, {key: np.asarray(value) for key, value in j.items()})
        np.testing.assert_array_equal(pts["nose"], [0, 0, .45])
        np.testing.assert_array_equal(pts["l_ear"], [.4, 0, 0])
        np.testing.assert_array_equal(pts["r_ear"], [-.8, 0, 0])
        np.testing.assert_array_equal(pts["l_heel"], [.2, -.32, -.4])
        np.testing.assert_array_equal(pts["r_heel"], [-.75, -.33, -.5])
        left_missing = body[(body[:, 0] <= 0) | (body[:, 1] < -.35) | (body[:, 0] >= 1.2)]
        with self.assertRaisesRegex(ValueError, "argmax"):
            mannequin._keypoints(left_missing, {key: np.asarray(value) for key, value in j.items()})

    def test_rotation_and_raster_interpolate_nearer_surface_at_pixel_centres(self):
        point = np.array([2., 3., 4.])
        np.testing.assert_allclose(mannequin._rotate(point, 90), [-4, 3, 2])
        np.testing.assert_allclose(mannequin._rotate(point, 180), [-2, 3, -4])
        shape = np.array([[-1., 0.], [5., 1.], [1., 4.], [1., 1.]])
        x = np.concatenate([shape, shape])
        verts = np.array([[0, 1, 2], [4, 5, 6], [3, 3, 3]])
        z = np.array([-1., 2., .5, 1., 2., 0., 3., 1.])
        zbuf, ids = mannequin._raster(x, z, verts, 6, 5)
        np.testing.assert_array_equal(ids, RASTER_IDS)
        np.testing.assert_allclose(zbuf, RASTER_DEPTH, atol=1e-9)

    def test_raster_clips_a_large_triangle_and_keeps_exact_tolerance_boundary(self):
        outside = np.array([[-5, -5], [20, -5], [-5, 20]])
        shape = (2, 3)
        zbuf, ids = mannequin._raster(outside, np.ones(3), np.array([[0, 1, 2]]), 3, 2)
        np.testing.assert_array_equal(zbuf, np.ones(shape))
        np.testing.assert_array_equal(ids, np.zeros(shape, np.int64))
        skinny = np.array([[.5, .5], [0., 2e-12], [0., 0.]])
        zbuf, ids = mannequin._raster(skinny, np.array([.75, 0., 0.]), np.array([[0, 1, 2]]), 1, 1)
        np.testing.assert_array_equal(zbuf, [[.75]])
        np.testing.assert_array_equal(ids, [[0]])

    def test_render_saves_exact_panel_geometry_control_maps_and_visibility(self):
        mesh = mannequin.load(self.obj())
        result = mannequin.render(mesh, (192, 90), ("front", "side", "back", 35))
        self.assertEqual(result["panels"], [
            {"view": "front", "yaw": 0., "box": [0, 0, 48, 90]},
            {"view": "side", "yaw": 90., "box": [48, 0, 96, 90]},
            {"view": "back", "yaw": 180., "box": [96, 0, 144, 90]},
            {"view": "yaw35", "yaw": 35., "box": [144, 0, 192, 90]},
        ])
        np.testing.assert_allclose([result["scale"], result["ground"]], [SCALE_VALUE, 83.7], atol=1e-8)
        for record, face, hands in zip(result["keypoints"], FACE_VALUES, HAND_CONFIDENCE):
            self.assertEqual([len(record[name]) for name in ("body", "feet", "l_hand", "r_hand")], [18, 6, 21, 21])
            self.assertEqual(record["body"][0], face)
            self.assertEqual([record["l_hand"][0][2], record["r_hand"][0][2]], hands)
        projections = json.dumps(result["keypoints"], sort_keys=True, separators=(",", ":")).encode()
        self.assertEqual(hashlib.sha256(projections).hexdigest(), PROJECTIONS)
        dest = self.root / "control" / "render"
        meta = mannequin.save(result, dest, prefix="fixture-")
        self.assertEqual(meta, {
            "schema": "artpipe.mannequin.v1",
            "files": {key: f"fixture-{key}.png" for key in ("depth", "normal", "clay", "pose", "mask")},
            "panels": result["panels"], "keypoints": result["keypoints"],
            "scale_px_per_unit": round(SCALE_VALUE, 4), "ground_y": 83.7,
            "conventions": "yaw 0 front, 90 left side facing image left (CCW camera orbit), 180 back; OpenPose COCO-18 body",
        })
        self.assertEqual((dest / "fixture-keypoints.json").read_text(), json.dumps(meta, indent=1) + "\n")
        for key, filename in meta["files"].items():
            with Image.open(dest / filename) as image:
                self.assertEqual((image.size, image.mode), ((192, 90), "RGB"))
                self.assertEqual(hashlib.sha256(image.tobytes()).hexdigest(), PASS_BYTES[key])

    def test_render_uses_full_height_when_horizontal_room_is_available(self):
        mesh = mannequin.load(self.obj())
        result = mannequin.render(mesh, size=(160, 64), views=("front",), figure_scale=.5)
        self.assertAlmostEqual(result["scale"], 32 / 2.6)
        self.assertEqual(result["ground"], 48.)
        self.assertEqual(result["mask"].shape, (64, 160, 3))
        self.assertEqual(result["mask"][0, 0].tolist(), [0, 0, 0])
        self.assertEqual(result["mask"][42, 80].tolist(), [255, 255, 255])

    def test_render_limits_scale_to_panel_width_and_save_reuses_folder(self):
        result = mannequin.render(mannequin.load(self.obj()), size=(26, 64), views=("front",))
        self.assertAlmostEqual(result["scale"], 26 * .98 / (2 * .79))
        dest = self.root / "existing"
        dest.mkdir()
        self.assertEqual(mannequin.save(result, dest)["files"]["pose"], "pose.png")

    def test_pose_outline_connects_only_visible_hand_endpoints(self):
        face = [[0, 0, 0, 0]] * 18
        hand = [[i, i * 2, 1. if i in (0, 5) else .4] for i in range(21)]
        hidden = [[0, 0, .4]] * 21
        record = {"body": face, "l_hand": hand, "r_hand": hidden, "feet": []}
        img = np.zeros((50, 50, 3), np.uint8)
        with mock.patch.object(mannequin, "_line") as line:
            mannequin._draw_pose(img, [record], 50)
        args = line.call_args.args
        self.assertEqual(line.call_count, 1)
        self.assertIs(args[0], img)
        self.assertEqual(args[1:], ([0, 0], [5, 10], (203, 255, 0), 1))
