"""Small numeric witnesses for surface fields, capture, packing and shot controls."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import contract
import dirsprite
import surface_camera
import surface_capture
import surface_fields


class SurfaceTests(unittest.TestCase):
    def test_calibrated_camera_requires_perspective_and_positive_dimensions(self):
        fields = {"lens_mm": 35, "sensor_width_mm": 24, "eye_separation": .06, "radial": 0}
        self.assertTrue(set(fields) | {"hdri", "hdri_strength", "lights", "anchors", "silhouette"}
                        <= set(dirsprite.FIELDS.split()))
        surface_camera.validate({"camera": "perspective", **fields})
        for field, value in fields.items():
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "require perspective"):
                surface_camera.validate({field: value, "camera": "orthographic"})
        for field in ("lens_mm", "sensor_width_mm", "eye_separation"):
            with self.subTest(field=field):
                with self.assertRaisesRegex(ValueError, "Use positive lens"):
                    surface_camera.validate({"camera": "perspective", field: 0})
                with self.assertRaises(ValueError):
                    surface_camera.validate({"camera": "perspective", field: "wrong"})
        for field, value in {"eye_separation": .06, "lights": [], "hdri": "sky.hdr",
                             "anchors": [[0, 0, 0, 0, 0]], "silhouette": "mask.png"}.items():
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "without mirroring"):
                surface_camera.validate({"mirror": True, "camera": "perspective", field: value})

    def test_light_and_panorama_validation(self):
        surface_camera.validate({"hdri": "sky.hdr", "hdri_strength": 0})
        for job in ({"hdri_strength": .5}, {"hdri": "sky.hdr", "hdri_strength": -.1}):
            with self.subTest(job=job), self.assertRaisesRegex(ValueError, "needs hdri and must be nonnegative"):
                surface_camera.validate(job)
        with self.assertRaises(ValueError):
            surface_camera.validate({"hdri": "sky.hdr", "hdri_strength": "wrong"})
        lamp = {"position": [1, 0, 0], "color": [0, 1, .5], "power": 0, "size": .2}
        surface_camera.validate({"lights": [lamp]})
        for field, invalid in (("size", 0), ("power", -1), ("color", [-.1, .5, .5]),
                               ("color", [1.1, 0, 0]), ("position", [0, 0, 0])):
            with self.subTest(field=field, invalid=invalid):
                with self.assertRaisesRegex(ValueError, "Specify a nonzero light offset"):
                    surface_camera.validate({"lights": [{**lamp, field: invalid}]})
        with self.assertRaises(ValueError):
            surface_camera.validate({"lights": [{"position": [1, 2]}]})

    def test_illumination_connects_panorama_and_places_area_light(self):
        image_loader = Mock(return_value=SimpleNamespace(size=(1024, 512)))
        area_factory = Mock(return_value=object())
        bpy = SimpleNamespace(data=SimpleNamespace(
            images=SimpleNamespace(load=image_loader), lights=SimpleNamespace(new=area_factory),
        ))
        environment = SimpleNamespace(outputs={"Color": object()})
        strength = SimpleNamespace(default_value=None)
        background = SimpleNamespace(inputs={"Strength": strength, "Color": object()}, outputs=[object()])
        output = SimpleNamespace(inputs=[object()])
        nodes = Mock()
        nodes.new.side_effect = {
            "ShaderNodeTexEnvironment": environment,
            "ShaderNodeBackground": background,
            "ShaderNodeOutputWorld": output,
        }.__getitem__
        links = Mock()
        world = SimpleNamespace(node_tree=SimpleNamespace(nodes=nodes, links=links), use_nodes=False)
        lamp = SimpleNamespace(data=SimpleNamespace())
        linked = Mock(return_value=lamp)
        arm, center = MagicMock(), MagicMock()
        vector = Mock(return_value=arm)
        spec = {"position": [2, 3, 4], "color": [.4, .5, 1], "power": 40, "size": .5}
        with patch.dict(sys.modules, {"bpy": bpy, "mathutils": SimpleNamespace(Vector=vector)}):
            surface_camera.illuminate({}, center, linked, world)
            self.assertFalse(world.use_nodes)
            nodes.clear.assert_not_called()
            surface_camera.illuminate({"hdri": "sky.hdr", "hdri_strength": .4, "lights": [spec]}, center, linked, world)
            self.assertEqual(world.color, (0, 0, 0))
            self.assertTrue(world.use_nodes)
            nodes.clear.assert_called_once_with()
            image_loader.assert_called_once_with("sky.hdr")
            self.assertIs(environment.image, image_loader.return_value)
            self.assertEqual(strength.default_value, .4)
            self.assertEqual([c.args for c in links.new.call_args_list], [
                (environment.outputs["Color"], background.inputs["Color"]), (background.outputs[0], output.inputs[0]),
            ])
            area_factory.assert_called_once_with("0", "AREA")
            linked.assert_called_once_with("0", area_factory.return_value)
            vector.assert_called_once_with([2, 3, 4])
            self.assertIs(lamp.location, center.__add__.return_value)
            arm.__neg__.return_value.to_track_quat.assert_called_once_with("-Z", "Y")
            self.assertIs(lamp.rotation_euler, arm.__neg__.return_value.to_track_quat.return_value.to_euler.return_value)
            self.assertEqual(vars(lamp.data), {"shape": "DISK", "size": .5, "energy": 40, "color": [.4, .5, 1]})
            image_loader.return_value = SimpleNamespace(size=(512, 512))
            with self.assertRaisesRegex(ValueError, "2:1 equirectangular"):
                surface_camera.illuminate({"hdri": "square.hdr"}, center, linked, world)

    def test_projection_uses_signed_offset_from_optical_center(self):
        self.assertEqual(surface_camera.project(5, 3, {}), [5, 3])
        camera = {"principal_px": [3, 4], "focal_px": 2, "radial": .4}
        self.assertEqual(surface_camera.project(5, 3, camera), [6, 2.5])
        self.assertEqual(surface_camera.project(1, 5, camera), [0, 5.5])
        self.assertEqual(surface_camera.project(5, 3, {**camera, "radial": -.4}), [4, 3.5])

    def test_distortion_moves_ids_and_preserves_straight_alpha(self):
        color = np.zeros((5, 6, 4), np.uint8)
        color[2, 2] = (250, 65, 20, 200)
        color[2, 3] = (5, 150, 250, 0)
        ids = np.arange(30, dtype=np.uint8).reshape(5, 6)
        passes = {"color": color.copy(), "id": ids.copy()}
        # At pixel (3, 2) the inverse lands at x=2.75 and y=2.
        # r'=2, r=1.75, and r'=r(1+k*r²/4).
        camera = {"principal_px": [1.5, 2.5], "focal_px": 2, "radial": 64 / 343}
        surface_camera.distort(passes, camera)
        self.assertEqual(tuple(passes["color"][2, 3]), (250, 65, 20, 50))
        self.assertEqual(passes["id"][2, 3], 15)
        self.assertEqual(passes["id"][0, 5], 10)
        self.assertEqual(passes["id"][4, 5], 22)
        self.assertEqual(tuple(passes["color"][0, 0]), (0, 0, 0, 0))
        with self.assertRaisesRegex(ValueError, "folds inside the frame"):
            surface_camera.distort({"color": color}, {**camera, "radial": -.2})

    def test_barrel_distortion_samples_beyond_destination_and_skips_zero_alpha_colour(self):
        color = np.zeros((1, 4, 4), np.uint8)
        color[0, 1] = (1, 170, 20, 0)
        color[0, 2] = (250, 65, 20, 2)
        passes = {"color": color}
        # At destination x=3, r'=2 and r=2.75, giving the last pixel 1/4 coverage.
        camera = {"principal_px": [1.5, .5], "focal_px": 1, "radial": -48 / 1331}
        color[0, 3] = (40, 100, 10, 3)
        surface_camera.distort(passes, camera)
        self.assertEqual(tuple(passes["color"][0, 3]), (40, 100, 10, 1))
        self.assertEqual(tuple(passes["color"][0, 1]), (0, 0, 0, 0))

    def test_radial_fold_rejects_zero_derivative(self):
        rgba = np.zeros((1, 2, 4), np.uint8)
        with self.assertRaisesRegex(ValueError, "folds inside the frame"):
            surface_camera.distort({"color": rgba}, {"principal_px": [.5, .5], "focal_px": 1, "radial": -1/3})

    def test_distortion_nearest_sampling_at_half_pixel_boundaries(self):
        ids = np.arange(20, dtype=np.uint8)[None, :]
        color = np.zeros((1, 20, 4), np.uint8)
        # The inverse of r'=1 and r'=15 under k=4 is r=.5 and r=1.5.
        # Nearest sampling at these ties selects the even pixel index.
        for radial, positions, expected in (
            (4., [1, 15], [0, 2]),
            ((4 / 2.5 - 1) / 2.5**2, [4], [2]),
        ):
            with self.subTest(radial=radial):
                passes = {"color": color.copy(), "id": ids.copy()}
                surface_camera.distort(passes, {"principal_px": [.5, .5], "focal_px": 1, "radial": radial})
                self.assertEqual(passes["id"][0, positions].tolist(), expected)

    def test_compare_silhouette_uses_thresholded_alpha_or_luminance(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "source.png"
            target = Path(folder) / "target.png"
            alpha = Image.new("L", (4, 1))
            alpha.putdata([127, 128, 255, 0])
            rgba = Image.new("RGBA", alpha.size, (255, 255, 255))
            rgba.putalpha(alpha)
            rgba.save(source)
            mask = Image.new("L", (4, 1))
            mask.putdata([0, 128, 0, 255])
            mask.save(target)
            info = {}
            surface_camera.compare(info, source, target)
            self.assertEqual(info, {"first_silhouette_iou": 1/3})
            rgba.putalpha(mask)
            rgba.save(target)
            surface_camera.compare(info, source, target)
            self.assertEqual(info, {"first_silhouette_iou": 1/3})
            alpha.putdata([128, 0, 0, 0])
            rgba.putalpha(alpha)
            rgba.save(source)
            rgba.save(target)
            surface_camera.compare(info, source, target)
            self.assertEqual(info, {"first_silhouette_iou": 1.0})
            Image.new("L", (3, 1)).save(target)
            with self.assertRaisesRegex(ValueError, "match output rectangle"):
                surface_camera.compare(info, source, target)

    def test_exact_period_and_alpha(self):
        spec = {"layers": [{"shape": "disc", "repeat": [4, 2]},
                           {"shape": "wave", "repeat": [4, 1], "offset": [.3, 0]}],
                "stops": [[0, "#000000"], [1, "#ffcc44"]]}
        surface_fields.validate_field(spec, False)
        a, pixels = surface_fields.generate(spec, (64, 32), 3)
        np.testing.assert_array_equal(pixels, np.roll(pixels, 16, 1))
        np.testing.assert_array_equal(a, np.roll(a, 16, 0))
        with self.assertRaises(ValueError):
            surface_fields.validate_field({"layers": [{"shape": "distance"}]}, False)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "alpha.png"
            im = Image.new("RGBA", (16, 16))
            im.putpixel((0, 4), (0, 0, 0, 255))
            im.save(p)
            field, _ = surface_fields.generate({"layers": [{"shape": "distance"}]}, im.size, 1, p)
            self.assertEqual(field[4, -1], .75)
            self.assertEqual(field[4, 4], 0)

    def test_pack(self):
        maps = {"normal": Image.new("RGB", (2, 3), (22, 128, 201))}
        spec = ["!normal.g", 0, "normal.r", .5]
        surface_fields.check_pack({"pack": spec}, maps)
        self.assertEqual(surface_fields.packed(spec, maps).getpixel((0, 1)), (127, 0, 22, 128))
        with self.assertRaises(ValueError):
            surface_fields.check_pack({"pack": ["missing.a", 0, 0]}, maps)

    def test_holdout_does_not_enter_solution(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            paths = [folder / f"{i}.png" for i in range(5)]
            for i, path in enumerate(paths):
                image = Image.new("RGB", (8, 8), (255 if i == 4 else 128,)*3)
                image.putpixel((0, 0), (0, 0, 0))
                image.save(path)
            job = dict(input=paths[0], views=paths[1:], holdout=4,
                       lights=[[1, 0, 1], [-1, 0, 1], [0, 1, 1], [0, -1, 1], [0, 0, 1]])
            surface_capture.validate(job)
            diffuse, normal, _, report = surface_capture.solve(job, folder, lambda p: p, lambda a: a)
            self.assertEqual(report["known_fraction"], 63/64)
            self.assertGreater(report["linear_mae"], .6)
            self.assertTrue(148 <= diffuse[1, 1, 0] <= 152)
            self.assertEqual(normal[1, 1, 2], 255)

    def test_camera_and_bake_contract(self):
        shot = dict(camera="perspective", directions=2, eye_separation=.05, radial=.08,
                    lights=[dict(position=[1, -1, 2], color=[1, .5, 0], power=60, size=1)])
        dirsprite.validate(shot)
        self.assertEqual(dirsprite.views(shot), 4)
        with self.assertRaises(ValueError):
            dirsprite.validate(dict(shot, mirror=True))
        camera = dict(principal_px=[8, 8], radial=.1, focal_px=8)
        a = np.zeros((16, 16, 4), np.uint8)
        a[5:11, 5:11] = 255
        passes = {"color": a, "id": a[..., :3]}
        surface_camera.distort(passes, camera)
        self.assertEqual(passes["color"][8, 8, 3], 255)
        self.assertEqual(set(np.unique(passes["id"])), {0, 255})
        with self.assertRaises(ValueError):
            contract.settings(dict(kind="meshprep", uv_set=0))
        step = dict(kind="meshprep", low="a.glb", cage="b.glb", pivot=[0, .1, 0], bake_maps=["ids"])
        contract.settings(step)
        self.assertEqual(contract.outputs(step, {})["ids.png"], "image")


class SurfaceCaptureContractTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.step = {"kind": "phototile", "input": "sample.png", "views": ["other.png", "third.png"],
                     "lights": [[1, 0, 1], [-1, 0, 1], [0, 1, 1]]}

    def test_capture_validation_rejects_incomplete_or_incompatible_sets(self):
        self.assertIsNone(surface_capture.validate({}))
        self.assertIsNone(surface_capture.validate(self.step))
        end = dict(self.step, views=[*self.step["views"], "comparison.png"],
                   lights=[*self.step["lights"], [0, -1, 1]])
        for index in (0, 3):
            self.assertIsNone(surface_capture.validate(dict(end, holdout=index)))
        for overrides, message in (
            ({"input": None}, "one light per exposure"),
            ({"views": []}, "one light per exposure"),
            ({"lights": [[1, 0, 1], [0, 0, 0], [0, 1, 1]]}, "Expected nonzero lights"),
            ({"lights": [[1, 0, 1], (0, 1, 1), [0, 1, 1]]}, "Expected nonzero lights"),
            ({"lights": [[1, 0, 1], [0, 1], [0, 1, 1]]}, "Expected nonzero lights"),
            ({"lights": [[1, 0, 1], [0, float("inf"), 1], [0, 1, 1]]}, "Expected nonzero lights"),
            ({"parallel": []}, "one parallel exposure"),
            ({"holdout": 0}, "four or more views"),
            ({"mode": "invalid"}, "without glare replacement"),
            ({"crossed": True}, "without glare replacement"),
        ):
            with self.subTest(overrides=overrides), self.assertRaisesRegex(ValueError, message):
                surface_capture.validate(dict(self.step, **overrides))
        self.assertIsNone(surface_capture.validate(dict(self.step, parallel=["p", "q", "r"])))
        for index in (-1, 4):
            with self.subTest(index=index), self.assertRaisesRegex(ValueError, "zero-based index"):
                surface_capture.validate(dict(end, holdout=index))
        for key in ("views", "parallel", "lights"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "one light per exposure"):
                surface_capture.validate({key: []})

    def test_capture_outputs_advertise_only_enabled_passes(self):
        self.assertEqual(surface_capture.outputs({"kind": "phototile"}), {})
        for kind, extras, names in (
            ("phototile", {}, ["confidence", "known", "normal"]),
            ("surface", {}, ["confidence", "known"]),
            ("phototile", {"parallel": ["first"], "holdout": 0},
             ["confidence", "known", "normal", "specular", "relit", "residual"]),
        ):
            with self.subTest(kind=kind, extras=extras):
                outputs = surface_capture.outputs(dict(self.step, kind=kind, **extras))
                self.assertEqual(list(outputs.items()),
                                 [(f"{name}.png", {"type": "image", "deliver": True}) for name in names])

    def test_capture_outputs_exact_calibrated_parallel_and_holdout_pixels(self):
        rows = [
            [[128, 145, 90], [255, 55, 62], [12, 30, 60], [130, 159, 200]],
            [[96, 112, 98], [88, 90, 70], [0, 0, 0], [135, 155, 205]],
            [[64, 80, 55], [91, 80, 70], [80, 70, 90], [132, 151, 201]],
            [[115, 132, 61], [81, 90, 112], [32, 43, 72], [131, 130, 120]],
        ]
        for i, row in enumerate(rows):
            Image.fromarray(np.array([row], dtype=np.uint8)).save(self.folder / f"{i}.png")
            parallel = np.clip(np.array([row]) + [11, 20, 8], 0, 255).astype(np.uint8)
            Image.fromarray(parallel).save(self.folder / f"{i}-parallel.png")
        step = dict(self.step, input="0.png", views=["1.png", "2.png", "3.png"], holdout=3,
                    lights=[*self.step["lights"], [0, -1, 1]], normal_convention="directx",
                    parallel=[f"{i}-parallel.png" for i in range(4)])
        diffuse, normals, height, report = surface_capture.solve(step, self.folder, self.folder.joinpath, lambda a: a)
        np.testing.assert_array_equal(diffuse, [[[148, 166, 118], [0, 0, 0], [0, 0, 0], [155, 184, 236]]])
        np.testing.assert_array_equal(normals, [[[155, 195, 232], [128, 128, 255], [128, 128, 255], [129, 136, 255]]])
        np.testing.assert_array_equal(height, [[0., 0., 0., 0.]])
        self.assertEqual(report["training"], [0, 1, 2])
        self.assertEqual((report["known_fraction"], report["normal_y"], report["holdout"]), (.5, "down", 3))
        self.assertAlmostEqual(report["linear_mae"], .16164650317634, places=9)
        self.assertEqual(report["unknown"], "Black diffuse, flat normal and zero confidence. Consult known.png.")
        self.assertEqual(report["specular"], "Peak linear parallel minus crossed response per channel over training lights")
        files = {
            "known": [[255, 0, 0, 255]], "confidence": [[239, 0, 0, 247]],
            "specular": [[[11, 24, 6], [0, 0, 0], [0, 0, 0], [12, 27, 14]]],
            "relit": [[[145, 163, 116], [0, 0, 0], [0, 0, 0], [136, 162, 208]]],
            "residual": [[[93, 103, 100], [0, 0, 0], [0, 0, 0], [38, 103, 177]]],
        }
        for filename, values in files.items():
            with self.subTest(filename=filename), Image.open(self.folder / (filename + ".png")) as im:
                np.testing.assert_array_equal(np.asarray(im), values)
        for i in range(4):
            Image.new("RGB", (4, 1)).save(self.folder / f"{i}.png")
        _, flat, _, report = surface_capture.solve(dict(step, normal_convention="opengl", holdout=0),
                                                  self.folder, self.folder.joinpath, lambda a: a)
        np.testing.assert_array_equal(flat, np.tile([128, 128, 255], (1, 4, 1)))
        self.assertEqual((report["training"], report["known_fraction"], report["linear_mae"], report["normal_y"]),
                         ([1, 2, 3], 0., None, "up"))

    def test_capture_requires_registered_opaque_images_and_keeps_low_values(self):
        for leaf in (self.step["input"], *self.step["views"]):
            Image.new("RGBA", (4, 4), (2, 3, 4, 255)).save(self.folder / leaf)
        diffuse, _, _, report = surface_capture.solve(self.step, self.folder, self.folder.joinpath, lambda a: a)
        self.assertEqual(report["known_fraction"], 1.)
        np.testing.assert_array_equal(diffuse[0, 0], [3, 4, 6])
        other = self.folder / self.step["views"][0]
        Image.new("RGB", (2, 2)).save(other)
        with self.assertRaisesRegex(ValueError, "registered at one size"):
            surface_capture.solve(self.step, self.folder, self.folder.joinpath, lambda a: a)
        Image.new("RGBA", (4, 4), (2, 3, 4, 250)).save(other)
        with self.assertRaisesRegex(ValueError, "opaque exposures"):
            surface_capture.solve(self.step, self.folder, self.folder.joinpath, lambda a: a)
        indexed = Image.new("P", (4, 4), 0)
        indexed.putpalette([140, 145, 150, 100, 120, 140])
        indexed.save(other, transparency=0)
        with self.assertRaisesRegex(ValueError, "opaque exposures"):
            surface_capture.solve(self.step, self.folder, self.folder.joinpath, lambda a: a)

    def test_capture_rejects_clipping_in_either_registered_exposure(self):
        paths = [self.step["input"], *self.step["views"]]
        for i, leaf in enumerate(paths):
            image = Image.new("RGB", (4, 3), (97, 110, 125))
            if i == 0:
                image.putpixel((1, 0), (255, 110, 125))
            image.save(self.folder / leaf)
            parallel = Image.new("RGB", (4, 3), (108, 121, 135))
            if i == 1:
                parallel.putpixel((2, 0), (108, 255, 135))
            parallel.save(self.folder / ("p-" + leaf))
        for options, expected in (({}, [255, 0, 255, 255]),
                                  ({"parallel": ["p-" + leaf for leaf in paths]}, [255, 0, 0, 255])):
            with self.subTest(options=options):
                surface_capture.solve(dict(self.step, **options), self.folder, self.folder.joinpath, lambda a: a)
                with Image.open(self.folder / "known.png") as known:
                    np.testing.assert_array_equal(np.asarray(known)[0], expected)
        other = self.folder / self.step["input"]
        rgba = Image.new("RGBA", (4, 3), (23, 28, 34, 255))
        rgba.putpixel((0, 1), (23, 28, 34, 150))
        rgba.save(other)
        with self.assertRaisesRegex(ValueError, "opaque exposures"):
            surface_capture.solve(self.step, self.folder, self.folder.joinpath, lambda a: a)
        gray = Image.new("L", (4, 3), 128)
        gray.putpixel((0, 1), 21)
        gray.save(other, transparency=21)
        with self.assertRaisesRegex(ValueError, "opaque exposures"):
            surface_capture.solve(self.step, self.folder, self.folder.joinpath, lambda a: a)
