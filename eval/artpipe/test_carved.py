"""Regression tests for geometric witnesses, open cuts and quad topology."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from workbench import carved_evidence as evidence, carved_mesh, carved_relief_match
from workbench.sight import Sight


def view(name, yaw, pitch):
    return evidence.View(name, Sight(yaw, pitch, 0, 4, [0, 0, 0], [96, 96], size=(192, 192)),
                         Path("example.png"), "views")


class CarvedTests(unittest.TestCase):
    def test_stereo_keeps_16_bit_grayscale_variation(self):
        with tempfile.TemporaryDirectory() as directory:
            v = view("plan", 0, 90)
            v.path = Path(directory) / "gray.png"
            Image.fromarray(np.array([[4096, 32768]], np.uint16)).save(v.path)
            rgba = carved_relief_match.photograph(v)
            np.testing.assert_array_equal(rgba[0], [[16, 16, 16, 255], [128, 128, 128, 255]])

    def test_16_bit_part_mask_preserves_unknown_grey(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            Image.new("RGB", (3, 2)).save(folder / "part picture.png")
            sheets = [{"name": "plan", "image": "part picture.png",
                       **view("plan", 0, 90).camera.told(), "crop": [95, 95, 98, 97]}]
            sheet = folder / "sheet.json"
            sheet.write_text(json.dumps({"views": sheets}))
            input_mask = np.tile(np.array([0, 127, 255], np.uint8), (2, 1))
            for pixels in (input_mask, input_mask.astype(np.uint16) * 257):
                with self.subTest(dtype=pixels.dtype):
                    Image.fromarray(pixels).save(folder / "part mask.png")
                    _, views = evidence.read_sheet(sheet, {"masks": {"plan": "part mask.png"}},
                                                   folder, minimum_masks=1)
                    np.testing.assert_array_equal(views["plan"].mask, input_mask)

    def test_registered_marks_and_cast_shadow(self):
        cams = {v.name: v for v in (view("plan", 0, 90), view("raised", 30, 45))}
        cam = cams["plan"].camera
        caster = np.array([4., -1., 10.])
        sun = [.6, 0., .8]
        receiver = caster - 7 * (np.array(sun) @ np.stack((cam.right, cam.up, cam.back)))
        pixels = {name: v.camera.project(caster)[0].tolist() for name, v in cams.items()}
        light = {"sun": {"direction_camera": sun}, "image_mapping": {"views": "standard"}}
        rows = [{"name": "rim", "pixels": pixels},
                {"name": "shadow tip", "shadow": {"view": "plan", "caster": "rim",
                                                   "pixel": cam.project(receiver)[0].tolist()}}]
        marks = evidence.marks({"marks": rows}, cams, light)
        np.testing.assert_allclose(marks["rim"].xyz, caster, atol=1e-10)
        np.testing.assert_allclose(marks["shadow tip"].xyz, receiver, atol=1e-10)
        self.assertEqual(marks["shadow tip"].views, ("plan", "raised"))
        rows[1]["shadow"]["pixel"] = cam.project(caster + (caster - receiver))[0].tolist()
        with self.assertRaisesRegex(ValueError, "cast-shadow"):
            evidence.marks({"marks": rows}, cams, light)

    def test_two_lights_at_one_camera_cannot_triangulate(self):
        cams = {v.name: v for v in (view("standard", 0, 90), view("raking", 0, 90))}
        with self.assertRaisesRegex(ValueError, "useful angle"):
            evidence.marks({"marks": [{"name": "same camera", "pixels": {"standard": [96, 96],
                                                                          "raking": [96, 96]}}]}, cams, None)

    def test_closed_quads_around_a_through_cut(self):
        camera = view("top", 0, 90)
        corners = np.array(list(np.ndindex(2, 2, 2))) * 24. - 12.
        pixels = camera.camera.project([[-3, -3, 0], [3, -3, 0], [3, 3, 0], [-3, 3, 0]])[0]
        cut = evidence.chart({"name": "bore", "outward": [0, 0, 1], "through": True, "sharp": True,
                              "round_mm": 0, "opening": {"view": "top", "level_mm": 10., "pixels": pixels}},
                             {}, {"top": camera}, corners, .7)
        field = np.indices((35, 35, 35)).reshape(3, -1).T * .7 - 12.
        border = np.linalg.norm(field, axis=1) - 10.
        field = np.maximum(border, cut.measure(field)).astype(np.float32).reshape(35, 35, 35)
        points, quads, triangles, edges, neighbours, stats = carved_mesh.extract(field, np.full(3, -12.), .7)
        self.assertEqual(stats["components"], 1)
        self.assertEqual(len(points) - len(edges) + len(quads), 0)
        self.assertTrue(stats["watertight_oriented"])
        tagged = points[quads].mean(1)[:, 2] > 8.5
        normal, indices, creases = carved_mesh.corner_normals(points, quads, triangles, edges, neighbours, tagged)
        self.assertGreater(len(creases), 0)
        self.assertTrue((points[creases].mean(1)[:, 2] > 8.).all())
        self.assertEqual(indices.shape, triangles.shape)
        self.assertTrue(np.isfinite(normal).all())

    def test_unknown_mask_does_not_carve(self):
        v = view("top", 0, 90)
        v.distance = np.full((192, 192), -8., np.float32)
        v.distance[:, :80] = 3.
        signed = v.measure([[-10, 0, 0], [0, 0, 0], [45, 0, 0]])
        self.assertGreater(signed[0], 0.)
        self.assertLess(signed[1], 0.)
        self.assertLess(signed[2], 0.)


if __name__ == "__main__":
    unittest.main()
