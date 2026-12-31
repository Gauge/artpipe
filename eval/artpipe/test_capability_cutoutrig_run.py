"""CPU rig geometry and playback checks with tiny sprite fixtures."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from capabilities.cutoutrig import run


class CutoutRigRunTests(unittest.TestCase):
    def test_pose_interpolates_and_composes_rotation_about_the_joint(self):
        root = {"pivot": [1, 2], "keys": [{"frame": 0, "x": 0, "y": 0, "angle": 0},
                                        {"frame": 2, "x": 4, "y": 6, "angle": 180}]}
        step = {"bones": {"root": root, "tip": {"pivot": [3, 4], "parent": "root"}}, "loop": False, "count": 3}
        pose = run.pose(step, 1)
        np.testing.assert_allclose(pose["root"], [[0, -1, 5], [1, 0, 4], [0, 0, 1]], atol=1e-12)
        np.testing.assert_allclose(pose["tip"] @ [3, 4, 1], [1, 7, 1], atol=1e-12)

    def test_bind_includes_canvas_bounds_and_exact_triangle_winding(self):
        bones = {"left": {"pivot": [1, 1]}, "right": {"pivot": [4, 1]}}
        result = run.bind({"bone": "left", "blend": "right"}, bones, (5, 4), 3)
        self.assertEqual(result["vertices"], [[x, y] for y in (0, 3, 4) for x in (0, 3, 5)])
        self.assertEqual(result["triangles"], [
            [0, 1, 4], [1, 2, 5], [3, 4, 7], [4, 5, 8], [0, 4, 3], [1, 5, 4], [3, 7, 6], [4, 8, 7],
        ])
        np.testing.assert_allclose(result["weights"], [[1, 0], [1 / 3, 2 / 3], [0, 1]] * 3)

    def test_deform_maps_pixel_centers_and_rejects_degenerate_triangles(self):
        image = Image.new("RGBA", (5, 4))
        image.putdata([(255 if x % 2 else 0, 255 if y % 2 else 0, 0, 128)
                       for y in range(4) for x in range(5)])
        part = {"bone": "a", "blend": "b"}
        bones = {"a": {"pivot": [0, 0]}, "b": {"pivot": [5, 0]}}
        world = dict.fromkeys(bones, np.eye(3))
        part["mesh"] = run.bind(part, bones, image.size, 2)
        self.assertEqual(run.deform(image, part, world).tobytes(), image.tobytes())
        world = dict.fromkeys(bones, np.array([[1, 0, 1], [0, 1, 0], [0, 0, 1]]))
        moved = run.deform(image, part, world)
        self.assertEqual(moved.getbbox(), (1, 0, 5, 4))
        self.assertEqual(moved.getpixel((3, 3)), image.getpixel((2, 3)))
        world = dict.fromkeys(bones, np.array([[1, 0, 0], [0, 0, 0], [0, 0, 1]]))
        self.assertIsNone(run.deform(image, part, world).getbbox())
        world = dict.fromkeys(bones, np.array([[1, 0, 10], [0, 1, 0], [0, 0, 1]]))
        self.assertIsNone(run.deform(image, part, world).getbbox())

    def test_deform_handles_subpixel_triangles_and_fractional_samples(self):
        image = Image.new("RGBA", (4, 4), "black")
        image.paste("white", (2, 0, 3, 4))
        bones = {"a": {"pivot": [0, 0]}, "b": {"pivot": [4, 0]}}
        part = {"bone": "a", "blend": "b"}
        part["mesh"] = run.bind(part, bones, image.size, 2)
        world = dict.fromkeys(bones, np.array([[1, 0, .25], [0, 1, 0], [0, 0, 1]]))
        self.assertEqual(run.deform(image, part, world).getpixel((2, 2)), (191, 191, 191, 255))

        def triangle(points, matrix):
            mesh = {"vertices": points, "triangles": [[0, 1, 2]], "weights": [[1, 0]] * 3}
            return run.deform(image, {**part, "mesh": mesh}, dict.fromkeys(bones, np.asarray(matrix)))

        small = triangle([[0, 0], [1, 0], [0, 1]], [[.8, 0, .1], [0, .8, .1], [0, 0, 1]])
        self.assertEqual(small.getbbox(), (0, 0, 1, 1))
        outside = triangle([[2, 0], [2, 2], [0, 2]], np.eye(3))
        self.assertEqual(outside.getpixel((0, 0)), (0, 0, 0, 0))
        edge = triangle([[0, 0], [2, 0], [0, 2]], [[1, 0, -2e-8], [0, 1, 0], [0, 0, 1]])
        self.assertEqual(edge.getpixel((0, 1))[3], 255)

    def test_run_publishes_masked_layers_and_stable_facing_playback(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dest = root / "rig"
            dest.mkdir()
            red = Image.new("RGBA", (8, 8))
            red.paste("red", (2, 1, 6, 5))
            red.save(root / "red.png")
            blue = Image.new("RGBA", (8, 8))
            blue.paste("blue", (2, 1, 6, 5))
            blue.save(root / "blue.png")
            alpha = Image.new("L", (8, 8), 128)
            alpha.save(root / "mask.png")
            step = {"images": ["red.png", "blue.png"], "masks": ["mask.png"],
                    "layers": {"body": {"image": 0, "mask": 0}, "coat": {"image": 1}},
                    "bones": {"a": {"pivot": [0, 0]}, "b": {"pivot": [8, 0]}},
                    "parts": {"body": {"bone": "a", "blend": "b", "layer": "body"}},
                    "facings": {"front": {"order": ["body"]}, "back": {"order": ["body"], "swaps": {"body": "coat"}}},
                    "count": 3, "fps": 2, "loop": True, "spacing": 4}
            with patch.object(run.sprites, "sprites") as layered:
                path = run.run(step, dest, root.joinpath, None)
                layered.assert_called_once_with({"kind": "layers", "layers": [
                    {"name": "coat", "input": dest / "layers/coat.png"},
                    {"name": "body", "input": dest / "layers/body.png", "visible": False},
                ]}, dest, Path, None)
            rig = json.loads(path.read_text())
            self.assertEqual(rig["parts"]["body"]["mesh"]["vertices"],
                             [[x, y] for y in (0, 4, 8) for x in (0, 4, 8)])
            self.assertEqual((rig["pivot"], rig["pixels_per_unit"]), ([.5, .625], 4))
            self.assertEqual(rig["clips"], [
                {"name": "back", "frames": [f"frames/{i:04}.png" for i in range(3)]},
                {"name": "front", "frames": [f"frames/{i:04}.png" for i in range(3, 6)]},
            ])
            with Image.open(dest / "frames/0003.png") as front, Image.open(dest / "frames/0000.png") as back:
                self.assertEqual(front.getpixel((3, 3)), (255, 0, 0, 128))
                self.assertEqual(back.getpixel((3, 3)), (0, 0, 255, 255))
            asset = run.asset(step, path, {"kind": "cutoutrig"})
            self.assertEqual(asset["attachments"], {"rig": "rig.json", "layer_body": "layers/body.png",
                                                   "layer_coat": "layers/coat.png"})
            self.assertEqual(asset["clips"][1]["keys"], [{"frame": i, "duration_ms": 500} for i in (3, 4, 5)])
            self.assertEqual(asset["frames"][5], {"page": 5, "rect": [0, 0, 8, 8]})

            Image.new("L", (1, 1)).save(root / "mask.png")
            with self.assertRaisesRegex(ValueError, "^Register images and masks on one canvas$"):
                run.run(step, dest, root.joinpath, None)

            Image.new("L", (8, 8)).save(root / "mask.png")
            blank = root / "blank"
            blank.mkdir()
            only_front = {**step, "facings": {"front": {"order": ["body"]}}}
            with patch.object(run.sprites, "sprites"):
                path = run.run(only_front, blank, root.joinpath, None)
            rig = json.loads(path.read_text())
            self.assertEqual((rig["pivot"], rig["pixels_per_unit"]), ([.5, 1.0], 8))
