"""What sight.py and photograph.py answer for small made-up pictures and models."""
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

for limit in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(limit, "1")        # before numpy loads: other work runs on the same machine

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools/artpipe"), str(ROOT / "tools/artpipe/workbench/inside")]
import quads as q
from workbench import agree, photograph, sheet_render, sight
from workbench.posed import Model


class Temp(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)

    def said(self, tool, *args):
        with mock.patch("sys.stdout", io.StringIO()) as out:
            code = tool.main([str(a) for a in args])
        return code, json.loads(out.getvalue())


class Lift(Temp):
    def test_the_middle_of_a_centred_camera_lifts_to_the_middle(self):
        """A camera with `centre` counts from the middle of its picture, with or without a written size."""
        Image.new("RGB", (128, 96)).save(self.dir / "p.png")
        view = {"name": "front", "image": "p.png", "yaw": 0, "pitch": 0, "centre": [0, 0], "scale": 4000}
        for more in ({"size": [128, 96]}, {}):
            (self.dir / "v.json").write_text(json.dumps({"views": [{**view, **more}]}))
            code, got = self.said(sight, "lift", self.dir / "v.json", "--plane", "0,0,0", "0,-1,0", "64,48", "68,48")
            self.assertEqual(code, 0, got)
            points = np.array(next(v for v in got.values() if isinstance(v, list)), float)
            self.assertLess(np.abs(points - [[0, 0, 0], [1, 0, 0]]).max(), .02, more)


    def test_two_centred_cameras_meet_at_their_middle(self):
        Image.new("RGB", (128, 96)).save(self.dir / "p.png")
        views = [{"name": n, "image": "p.png", "yaw": yaw, "pitch": 0, "centre": [0, 0], "scale": 4000} for n, yaw in (("front", 0), ("left", 90))]
        (self.dir / "v.json").write_text(json.dumps({"views": views}))
        code, got = self.said(sight, "meet", self.dir / "v.json", "64,48", "64,48")
        self.assertEqual(code, 0, got)
        self.assertLess(np.abs(got["mm"]).max(), .02)

    def test_lift_ignores_geometry_behind_a_perspective_eye(self):
        cam = sight.Sight(0, 0, 0, 1, (0, 0, 0), (8, 8), 100)
        points = np.array([[-5, depth, -5] for depth in (-120, 0)] +
                          [[5, depth, -5] for depth in (-120, 0)] +
                          [[0, depth, 5] for depth in (-120, 0)])
        faces = np.array([[0, 2, 4], [1, 3, 5]])
        np.testing.assert_allclose(cam.on_faces([[8, 8]], points, faces), [[0, 0, 0]])
        self.assertTrue(np.isnan(cam.on_faces([[8, 8]], points, faces[:1])).all())

    def test_camera_canvas_changes_have_to_be_declared(self):
        entry = {"name": "front", "yaw": 0, "pitch": 0, "centre": [0, 0], "scale": 2000, "size": [200, 100]}
        with self.assertRaisesRegex(ValueError, r'front.*200 x 100.*100 x 50.*"resize": \[100, 50\].*"crop"'):
            sight.Sight.read(entry, (100, 50))
        for change, size, pixel, scale in (
            ({"resize": [100, 50]}, (100, 50), [50, 25], 1),
            ({"crop": [20, 10, 180, 90]}, (160, 80), [80, 40], 2),
            ({"crop": [20, 10, 180, 90], "resize": [80, 40]}, (80, 40), [40, 20], 1),
        ):
            with self.subTest(change=change):
                cam = sight.Sight.read({**entry, **change}, size)
                np.testing.assert_allclose(cam.project([[0, 0, 0]])[0], [pixel])
                self.assertEqual(cam.scale, scale)
                self.assertEqual(cam.told()["size"], list(size))

    def test_legacy_camera_takes_and_reports_the_picture_size_once(self):
        entry = {"name": "front", "yaw": 0, "pitch": 0, "centre": [0, 0], "scale": 2000}
        with mock.patch("sys.stderr", io.StringIO()) as stderr:
            for _ in range(2):
                cam = sight.Sight.read(entry, (100, 50))
        self.assertEqual(stderr.getvalue().count('"size": [100, 50]'), 1)
        self.assertEqual(cam.told()["size"], [100, 50])
        self.assertEqual(entry["size"], [100, 50])

    def test_agreement_uses_the_transformed_rectangular_photo_coordinates(self):
        path = self.dir / "part.png"
        image = Image.new("RGBA", (80, 40))
        image.paste((90, 90, 90, 255), (45, 12, 65, 28))
        image.save(path)
        entry = {"name": "front", "image": path.name, "yaw": 0, "pitch": 0, "centre": [0, 0],
                 "scale": 2000, "size": [200, 100], "crop": [0, 10, 160, 90], "resize": [80, 40]}
        picture = agree.Picture(entry, self.dir, .02)
        x, y, _ = picture.pixels(np.array([[0., 0., 0.]]))
        np.testing.assert_allclose([x[0], y[0]], [50, 20])
        np.testing.assert_allclose(picture.metres(np.array([[50, 20]])), [[0, 0]], atol=1e-15)


class Profile(unittest.TestCase):
    def test_places_past_the_end_of_a_bar_do_not_spoil_those_on_it(self):
        cam = sight.Sight(0, 0, 0, 5, (0, 0, 20), (200, 600), None, (400, 1200))
        image = np.full((1200, 400, 3), 230, "u1")
        image[500:700, 176:224] = (90, 60, 40)          # 9.6 mm wide, from z 0 to 40
        short = sight.profile(cam, image, (0, 0, 10), (0, 0, 35), 4)
        long = sight.profile(cam, image, (0, 0, 10), (0, 0, 125), 4)
        self.assertEqual([r["edges"] for r in short], [2] * len(short))
        self.assertEqual(long[:len(short)], short)
        self.assertTrue(all(r["edges"] == 0 and r["half"] is None for r in long if r["along"] > 31))


class Photograph(Temp):
    def setUp(self):
        super().setUp()
        self.model = self.dir / "source.glb"
        q.write(self.model, {"box": q.block((20, 20, 20))})
        self.camera = {"name": "front", "size": 16, "yaw": 0, "pitch": 0, "scale": 400, "centre": [0, 0]}
        self.render = self.enterContext(mock.patch.object(sheet_render, "shoot", side_effect=self.draw))

    @staticmethod
    def draw(model, light, jobs, work, **options):
        for job in jobs:
            Image.new("RGBA", (16, 16), "blue").save(work / (job["name"] + ".png"))
        return {"ok": True, "seconds": 0, "peak_mib": 0}

    def test_render_never_claims_a_previous_scratch_folder(self):
        out = self.dir / "existing"
        old = out / "_render"
        old.mkdir(parents=True)
        marker = old / "keep.txt"
        marker.write_text("other job")
        code, result = self.said(photograph, self.model, out, "--size", 16)
        self.assertTrue(marker.is_file(), "lost another job's file")
        self.assertEqual(marker.read_text(), "other job")
        self.assertEqual(code, 1)
        self.assertIn("already exists", result["error"])
        self.render.assert_not_called()

    def test_render_preserves_all_inputs_inside_output(self):
        out = self.dir / "inputs"
        (out / "_render").mkdir(parents=True)
        model = self.model.rename(out / "_render/model.glb")
        manifest, photo = out / "views.json", out / "front_model.png"
        Image.new("RGBA", (16, 16), "red").save(photo)
        manifest.write_text(json.dumps({"views": [{**self.camera, "image": photo.name}]}))
        before = {p: p.read_bytes() for p in (model, manifest, photo)}
        code, _ = self.said(photograph, model, out, "--views", manifest)
        for path, data in before.items():
            with self.subTest(path=path):
                self.assertTrue(path.exists())
                self.assertEqual(path.read_bytes(), data)
        self.assertEqual(code, 1)

    def test_render_rejects_linked_destinations_and_relative_aliases(self):
        light = self.dir / "light.json"
        original = json.dumps({"lighting": photograph.LIGHT})
        for kind in ("hard", "relative", "link", "folder"):
            with self.subTest(kind=kind):
                out = self.dir / kind
                out.mkdir()
                light.write_text(original)
                if kind == "relative":
                    (out / "views.json").hardlink_to(light)
                    out = out / ".." / out.name
                elif kind == "hard":
                    (out / "views.json").hardlink_to(light)
                else:
                    try:
                        (out / "views.json").symlink_to(light)
                        if kind == "folder":
                            alias = self.dir / "alias"
                            alias.symlink_to(out, target_is_directory=True)
                            out = alias
                    except OSError:
                        continue
                code, _ = self.said(photograph, self.model, out, "--light", light, "--size", 16)
                self.assertEqual(light.read_text(), original)
                self.assertEqual(code, 1)

    def test_camera_image_cannot_replace_an_external_file(self):
        target = self.dir / "original.png"
        target.write_bytes(b"original")
        for index, image in enumerate(("../original.png", str(target), r"..\original.png")):
            with self.subTest(image=image):
                with self.assertRaises(ValueError):
                    photograph.take(self.model, self.dir / str(index), cameras={"views": [{**self.camera, "image": image}]})
                self.assertEqual(target.read_bytes(), b"original")

    def test_render_does_not_replace_a_folder_created_while_rendering(self):
        out = self.dir / "late"

        def race(*args, **kwargs):
            out.mkdir(exist_ok=True)
            (out / "views.json").write_text("other run")
            return self.draw(*args, **kwargs)

        self.render.side_effect = race
        code, _ = self.said(photograph, self.model, out, "--size", 16)
        self.assertEqual(code, 1)
        self.assertEqual((out / "views.json").read_text(), "other run")
        self.assertEqual(list(out.iterdir()), [out / "views.json"])

    def test_workbench_render_uses_a_new_data_folder(self):
        from workbench_run import argv_for
        photo = self.dir / "given.png"
        Image.new("RGBA", (16, 16), "red").save(photo)
        manifest = self.dir / "cameras.json"
        manifest.write_text(json.dumps({"views": [{**self.camera, "image": photo.name}]}))
        command = argv_for(self.dir, {"kind": "finish3d", "mode": "render", "model": str(self.model), "views": str(manifest)})
        code, result = self.said(photograph, *command)
        self.assertEqual(code, 0, result)
        self.assertEqual(set(p.name for p in (self.dir / "data").iterdir()), {"views.json", "front_model.png", "compare.png"})
        with Image.open(photo) as original:
            self.assertEqual(original.getpixel((0, 0)), (255, 0, 0, 255))

    def test_a_model_far_from_the_zero_point_lies_between_the_clipping_planes_of_every_view(self):
        """From 1 m aside to a thing of 4 mm, nothing in front or behind is cut off."""
        for size, at in (((40, 30, 20), (0, -1000, 0)), ((40, 30, 20), (700, 300, 900)), ((4, 3, 2), (0, 0, 0)), ((900, 20, 90), (0, 50, 0))):
            points = Model(q.write(self.dir / "m.glb", {"box": q.block(size, at)})["file"]).parts["box"][0]
            for v in photograph.plan(points, photograph.ROUND + photograph.RAISED, 128)["views"]:
                cam, mm = sight.Sight.read(v), sight.from_glb(points)
                got = sheet_render.camera_for(cam, mm, v["name"], [0, 0, 1])
                deep = (np.array(got["eye"]) - mm / 1000) @ np.array(got["basis"][2])
                self.assertLess(got["clip_start"], deep.min(), (at, v["name"]))
                self.assertGreater(got["clip_end"], deep.max(), (at, v["name"]))
                pixel, _ = cam.project(mm)
                self.assertTrue(((pixel > 0) & (pixel < 128)).all(), (at, v["name"]))

    def test_an_empty_picture_is_told_as_a_failure(self):
        q.write(self.dir / "m.glb", {"box": q.block((40, 30, 20), (0, 0, 0))})

        def shoot(path, recipe, jobs, work, **_):
            for k, job in enumerate(jobs):
                page = Image.new("RGBA", (64, 64))
                if k:
                    page.paste((90, 60, 40, 255), (20, 20, 40, 40))
                page.save(Path(work) / f"{job['name']}.png")
            return {"ok": True, "seconds": 0, "peak_mib": 0}
        with mock.patch.object(sheet_render, "shoot", shoot):
            code, got = self.said(photograph, self.dir / "m.glb", self.dir / "out", "--size", "64")
        self.assertEqual(code, 1)
        self.assertIn("000", got["error"])

    def test_a_view_to_the_right_may_be_asked_for(self):
        with mock.patch.object(photograph, "take", side_effect=ValueError("asked")) as take:
            self.said(photograph, self.dir / "m.glb", self.dir / "out", "--extra", "-45,40")
        self.assertEqual(take.call_args[0][2][-1][1:], (-45, 40))

    def test_renders_matching_cameras_without_reference_photos(self):
        path = self.dir / "cameras.json"
        path.write_text(json.dumps({"views": [{"name": "back", "size": 640, "yaw": 180,
                                               "pitch": 15, "centre": [0, .1], "scale": 1200}]}))
        out = self.dir / "out"
        with mock.patch.object(photograph, "take", return_value={}) as take, \
             mock.patch.object(photograph, "contact") as contact:
            code, record = self.said(photograph, self.dir / "m.glb", out, "--views", path)
        self.assertEqual(code, 0, record)
        self.assertEqual(take.call_args.kwargs["cameras"]["views"][0]["yaw"], 180)
        self.assertEqual(contact.call_args.args[0], out)
        self.assertEqual(record["look_at"], str(out / "contact.png"))

    def test_a_retry_preserves_the_previous_photographs(self):
        model = self.dir / "m.glb"
        q.write(model, {"box": q.block((20, 20, 20))})
        out = self.dir / "out"
        out.mkdir()
        previous = {"000.png": b"accepted front", "090.png": b"accepted side", "views.json": b"accepted cameras"}
        for name, data in previous.items():
            (out / name).write_bytes(data)

        with self.assertRaisesRegex(ValueError, "already exists"):
            photograph.take(model, out, [("000", 0, 0), ("090", 90, 0)], size=16, threads=1)
        self.render.assert_not_called()
        self.assertEqual({name: (out / name).read_bytes() for name in previous}, previous)


if __name__ == "__main__":
    unittest.main()
