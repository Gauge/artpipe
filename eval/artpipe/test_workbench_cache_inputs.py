"""Check Workbench cache invalidation and reused output folders."""

from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools/artpipe"), str(ROOT / "tools/artpipe/workbench/inside")]

import quads  # noqa: E402
from workbench import finish, sheet_render  # noqa: E402
from workbench.check_surface import Surface  # noqa: E402
from workbench.sight import Sight  # noqa: E402


LIGHT = {
    "camera_axes": ["right", "up", "toward_camera"],
    "sun": {"direction_camera": [.5, .5, .70710678], "strength_watts_per_square_metre": 2.2, "angular_diameter_radians": .2},
    "environment": {"type": "constant", "linear_rgb": [.8, .85, .9], "strength": .75},
    "exposure_stops": 0, "tone_curve": "Blender Standard", "look": "None", "gamma": 1, "display": "sRGB",
    "transparent_background": True, "low_side_override": {"sun_direction_camera": [.96, 0, .28]},
    "image_mapping": {"views": "standard", "details.standard": "standard", "details.low_side": "low_side_override"},
    "render": {"integrator": "Blender Cycles", "samples": 6, "seed": 17, "denoise": True, "max_bounces": 2,
               "diffuse_bounces": 1, "glossy_bounces": 1, "transmission_bounces": 2}}


class Invalidation(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.model = self.root / "model.glb"
        self.changed = self.root / "changed.glb"
        quads.write(self.model, {"body": quads.block((20, 22, 24))})
        quads.write(self.changed, {"body": quads.block((22, 22, 24))})
        self.binary = self.root / "blender"
        self.binary.write_bytes(b"fixture")
        self.enterContext(patch.dict(os.environ, {"ARTPIPE_WORKBENCH_CACHE": str(self.root / "cache")}))
        self.enterContext(patch("workbench.closed.blender", return_value=self.binary))
        self.calls = []
        self.light = deepcopy(LIGHT)
        cam = Sight(25, 20, 0, 5, (0, 0, 0), (64, 48), size=(128, 96))
        points = np.array([[-11, -11, -12], [11, 11, 12]])
        self.camera = sheet_render.camera_for(cam, points, "front", self.light["sun"]["direction_camera"])

    def folder(self, label):
        path = self.root / label
        path.mkdir()
        return path

    def draw(self, job, views, work, seconds, threads):
        self.calls.append((deepcopy(job), deepcopy(views)))
        for view in views:
            Image.new("RGBA", (8, 8), (len(self.calls), 1, 2, 255)).save(work / (view["name"] + ".png"))
        return {"ok": True, "seconds": 1., "peak_mib": 1}

    def render(self, label, model=None, camera=None, light=None, **settings):
        folder = self.folder(label)
        result = sheet_render.shoot(model or self.model, light or self.light, [camera or self.camera], folder,
                                    threads=1, **settings)
        self.assertTrue(result["ok"])
        return (folder / ((camera or self.camera)["name"] + ".png")).read_bytes()

    def check_render_invalidation(self, **changed):
        with patch.object(sheet_render, "draw", side_effect=self.draw):
            first = self.render("cold")
            self.assertEqual(self.render("warm"), first)
            self.assertEqual(len(self.calls), 1)
            fresh = self.render("new", **changed)
            self.assertEqual(len(self.calls), 2)
            self.assertNotEqual(fresh, first)
            self.assertEqual(self.render("new-warm", **changed), fresh)
            self.assertEqual(len(self.calls), 2)

    def test_render_model_change(self):
        self.check_render_invalidation(model=self.changed)

    def test_render_cache_works_without_posix_uname(self):
        with patch.object(sheet_render, "draw", side_effect=self.draw), patch.object(os, "uname", None, create=True):
            first = self.render("cold")
            self.assertEqual(self.render("warm"), first)
        self.assertEqual(len(self.calls), 1)

    def test_render_camera_change(self):
        eye = np.array(self.camera["eye"]) + [.01, 0, 0]
        self.check_render_invalidation(camera={**self.camera, "eye": eye.tolist()})

    def test_render_light_energy_change(self):
        light = deepcopy(self.light)
        light["sun"]["strength_watts_per_square_metre"] *= 2
        self.check_render_invalidation(light=light)

    def test_render_light_direction_change(self):
        self.check_render_invalidation(camera={**self.camera, "sun_direction_camera": [0, 0, 1]})

    def test_render_settings_change(self):
        self.check_render_invalidation(samples=12)

    def test_matched_renders_use_the_cache_after_a_partial_run(self):
        Image.new("RGBA", (128, 96)).save(self.root / "reference.png")
        view = {"yaw": 0, "pitch": 0, "scale": 4000, "centre": [0, 0], "image": "reference.png"}
        entries = [view, {**view, "yaw": 90}, view]

        def partial(job, views, work, seconds, threads):
            self.assertGreater(views[0]["clip_start"], 0)
            self.draw(job, views[:1], work, seconds, threads)
            if len(views) > 1:
                return {"ok": False, "stopped": "time: over 300 s", "error": {"what": "stopped"}}
            return {"ok": True}

        with patch.object(sheet_render, "draw", side_effect=partial):
            args = self.model, Surface(self.model), {"lighting": self.light}, self.root, entries, None, 1
            first, missing = sheet_render.matched_renders(*args)
            self.assertEqual(missing, {})
            repeat, missing = sheet_render.matched_renders(*args)
        self.assertEqual(missing, {})
        self.assertEqual(len(self.calls), 2)
        self.assertEqual([[view["name"] for view in views] for _, views in self.calls], [["view_0"], ["view_1"]])
        for key in range(len(entries)):
            np.testing.assert_array_equal(first[key], repeat[key])
        np.testing.assert_array_equal(first[0], first[2])

    def bake(self, engine, script, work, **options):
        settings = json.loads((work / "finish.json").read_text())
        self.calls.append(settings)
        shutil.copyfile(work / "low.glb", work / "model.glb")
        (work / "mesh.json").write_text("{}")
        (work / "log.txt").write_text('[1 s] result {"parts":1,"triangles":12}\n')
        if settings.get("bake", True):
            for name in ("color", "normal", "orm"):
                Image.new("RGB", (4, 4), (len(self.calls), 1, 2)).save(work / (name + ".png"))
        return {"ok": True, "seconds": 1., "peak_mib": 1}

    def check_bake_invalidation(self, **changed):
        base = {"settings": {"parts": {"body": {"kind": "paint"}}}, "low": self.model, "high": self.model}

        def run(label, options):
            folder = self.folder(label)
            result = finish.finish(out=folder, threads=1, **options)
            return result["seconds"], (folder / "color.png").read_bytes()

        with patch("workbench.closed.run", side_effect=self.bake):
            elapsed, first = run("cold", base)
            self.assertEqual(elapsed, 1.)
            self.assertEqual(run("warm", base), (0., first))
            fresh = base | changed
            elapsed, image = run("new", fresh)
            self.assertEqual(elapsed, 1.)
            self.assertNotEqual(image, first)
            self.assertEqual(run("new-warm", fresh), (0., image))
            self.assertEqual(len(self.calls), 2)

    def test_bake_low_model_change(self):
        self.check_bake_invalidation(low=self.changed)

    def test_bake_high_model_change(self):
        self.check_bake_invalidation(high=self.changed)

    def test_bake_settings_change(self):
        self.check_bake_invalidation(settings={"parts": {"body": {"kind": "paint"}}, "samples": 12})

    def test_bake_refuses_to_overwrite_sources_in_the_output_folder(self):
        folder = self.folder("existing finish")
        high = folder / "low.glb"
        output = folder / "model.glb"
        shutil.copyfile(self.changed, high)
        shutil.copyfile(self.changed, output)
        settings = {"parts": {"body": {"kind": "paint"}}}
        with patch("workbench.closed.run", side_effect=self.bake) as bake:
            for low, high_source in ((self.model, high), (output, self.model)):
                with self.subTest(low=low.name, high=high_source.name):
                    with self.assertRaisesRegex(ValueError, "choose another output folder"):
                        finish.finish(settings, low, high_source, folder, threads=1)
        bake.assert_not_called()
        self.assertEqual(high.read_bytes(), self.changed.read_bytes())
        self.assertEqual(output.read_bytes(), self.changed.read_bytes())

    def test_failed_render_does_not_leave_old_alias_after_model_change(self):
        folder = self.folder("repeat")
        jobs = [self.camera, {**self.camera, "name": "also-front"}]
        with patch.object(sheet_render, "draw", side_effect=self.draw):
            sheet_render.shoot(self.model, self.light, jobs, folder, threads=1)
        with patch.object(sheet_render, "draw", return_value={"ok": False, "error": {"what": "failed"}}):
            result = sheet_render.shoot(self.changed, self.light, jobs, folder, threads=1)
        self.assertFalse(result["ok"])
        self.assertFalse((folder / "front.png").exists())
        self.assertFalse((folder / "also-front.png").exists())

    def test_mesh_only_does_not_keep_old_bake_after_settings_change(self):
        folder = self.folder("repeat")
        settings = {"parts": {"body": {"kind": "paint"}}}
        with patch("workbench.closed.run", side_effect=self.bake):
            finish.finish(settings, self.model, self.model, folder, threads=1)
            with self.assertRaisesRegex(ValueError, "output folder"):
                finish.finish({**settings, "bake": False}, self.model, self.model, folder, threads=1)
            self.assertTrue((folder / "color.png").exists())
            folder = self.folder("mesh")
            finish.finish({**settings, "bake": False}, self.model, self.model, folder, threads=1)
            for name in ("color.png", "normal.png", "orm.png"):
                self.assertFalse((folder / name).exists())
            finish.finish(settings, self.model, self.model, self.folder("warm"), threads=1)
            folder = self.folder("warm-mesh")
            cached = finish.finish({**settings, "bake": False}, self.model, self.model, folder, threads=1)
        self.assertEqual(cached["seconds"], 0.)
        self.assertEqual(len(self.calls), 2)
        for name in ("color.png", "normal.png", "orm.png"):
            self.assertFalse((folder / name).exists())


if __name__ == "__main__":
    unittest.main()
