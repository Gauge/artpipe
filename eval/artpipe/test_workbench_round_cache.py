"""Warm Workbench rounds reuse only matching and complete outputs."""
from pathlib import Path
import runpy
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools/artpipe"), str(ROOT / "tools/artpipe/workbench/inside")]

import quads  # noqa: E402
from workbench import finish, sheet_render  # noqa: E402


class RoundCache(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.model = self.folder / "source.glb"
        quads.write(self.model, {"case": quads.block((12, 13, 14))})
        self.cache = self.folder / "cache"
        self.enterContext(patch.dict("os.environ", {"ARTPIPE_WORKBENCH_CACHE": str(self.cache)}))
        binary = self.folder / "blender"
        binary.write_bytes(b"test renderer")
        self.enterContext(patch("workbench.closed.blender", return_value=binary))

    def work(self, name):
        out = self.folder / name
        out.mkdir()
        return out

    def test_signature_uses_blenders_stored_camera_precision(self):
        one = {"name": "first", "eye": [1, 0, 0], "clip_end": 3}
        same = {"name": "second", "eye": [1.000000001, 0, 0], "clip_end": 3.000000002}
        moved = same | {"eye": [1.0000002, 0, 0]}
        self.assertEqual(sheet_render.view_signature(one), sheet_render.view_signature(same))
        self.assertNotEqual(sheet_render.view_signature(one), sheet_render.view_signature(moved))

    def test_orthographic_view_clears_shift_left_by_perspective_view(self):
        camera = SimpleNamespace(data=SimpleNamespace(clip_start=.1, sensor_width=36, shift_x=0., shift_y=0.))
        shifts = []
        renderer = lambda **kw: shifts.append((camera.data.shift_x, camera.data.shift_y))
        bpy = SimpleNamespace(ops=SimpleNamespace(render=SimpleNamespace(render=renderer)))
        mathutils = SimpleNamespace(Matrix=MagicMock(), Vector=MagicMock())
        with patch.dict(sys.modules, {"bpy": bpy, "mathutils": mathutils}):
            pictures = runpy.run_path(str(ROOT / "tools/artpipe/workbench/inside/render.py"))["pictures"]
        view = {"basis": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "eye": [0, 0, 2], "clip_end": 4,
                "size": [16, 16], "sun_direction_camera": [0, 0, 1]}
        job = {"lighting": {"render": {"samples": 1}}, "views": [
            {**view, "name": "offset", "camera_type": "PERSP", "focal_px": 10, "shift": [.25, -.125]},
            {**view, "name": "centred", "camera_type": "ORTHO", "ortho_scale": 3},
        ]}
        pictures(job, SimpleNamespace(cycles=SimpleNamespace(), render=SimpleNamespace()), camera,
                 SimpleNamespace(), self.folder)
        self.assertEqual(shifts, [(.25, -.125), (0., 0.)])

    def test_pose_reuse_checks_probe_and_snapshot_integrity(self):
        calls = []

        def draw(job, views, work, seconds, threads):
            calls.append(views)
            for row in views:
                pixel = (row["pixel"], 50, 60, 255)
                Image.new("RGBA", (8, 8), pixel).save(work / (row["name"] + ".png"))
            return {"ok": True, "seconds": 1., "peak_mib": 1}

        def shot(name, pixel=100, camera_type="ORTHO"):
            return {"name": name, "pixel": pixel, "camera_type": camera_type}

        with patch.object(sheet_render, "draw", side_effect=draw):
            a = self.work("first")
            sheet_render.shoot(self.model, {}, [shot("front"), shot("same")], a, threads=1)
            self.assertEqual(len(calls[0]), 1)
            self.assertEqual((a / "front.png").read_bytes(), (a / "same.png").read_bytes())
            b = self.work("second")
            sheet_render.shoot(self.model, {}, [shot("renamed"), shot("other", 101)], b, threads=1)
            self.assertEqual([row["name"] for row in calls[1]], ["other"])
            self.assertEqual((a / "front.png").read_bytes(), (b / "renamed.png").read_bytes())
            sheet_render.shoot(self.model, {}, [shot("probe")], self.work("probe"), threads=1, diffuse_probe=.5)
            self.assertEqual(len(calls), 3)
            mixed = [shot("ortho"), shot("persp", camera_type="PERSP")]
            sheet_render.shoot(self.model, {}, mixed, self.work("mixed"), threads=1)
            self.assertEqual([row["name"] for row in calls[-1]], ["persp"])
            for p in self.cache.glob("data/artpipe/cache/steps/*/payload/view.png"):
                p.write_bytes(b"partial")
            e = self.work("invalid")
            sheet_render.shoot(self.model, {}, [shot("back")], e, threads=1)
            self.assertEqual(len(calls), 5)
            self.assertEqual((a / "front.png").read_bytes(), (e / "back.png").read_bytes())

    def test_bake_cache_keeps_material_pattern_order(self):
        calls = []

        def bake(engine, script, work, **options):
            calls.append(options)
            shutil.copyfile(self.model, work / "model.glb")
            for name in ("mesh.json", "color.png", "normal.png", "orm.png"):
                (work / name).write_text(name)
            (work / "log.txt").write_text('[1 s] result {"parts":1,"triangles":12}\n')
            return {"ok": True, "seconds": 1., "peak_mib": 2}

        rows = {"case": {"kind": "metal"}, "*": {"kind": "paint"}}
        ordered = {"parts": rows}
        reordered = {"parts": dict(reversed(list(rows.items())))}
        with patch("workbench.closed.run", side_effect=bake):
            first = self.work("baked")
            a = finish.finish(ordered, self.model, self.model, first, threads=1)
            second = self.work("warm")
            b = finish.finish(ordered, self.model, self.model, second, threads=1)
            self.assertEqual((a["seconds"], b["seconds"]), (1., 0.))
            self.assertEqual((first / "model.glb").read_bytes(), (second / "model.glb").read_bytes())
            finish.finish(reordered, self.model, self.model, self.work("reordered"), threads=1)
            self.assertEqual(len(calls), 2)
