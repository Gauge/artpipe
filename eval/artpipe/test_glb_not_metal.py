"""A GLB that never says how metallic it is counts as bare metal: viewers draw it nearly black. Every block that writes
its own model must therefore say so, and give parts without a material a plain one."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image
import trimesh

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import glbcheck
import spatial
from capabilities.collision import run as collision
from capabilities.fracture import run as fracture
from capabilities.meshfix import run as meshfix
from capabilities.meshimport import run as meshimport
from capabilities.retexture import mesh as retexture
from capabilities.splat import run as splat
from capabilities.stereorelief import run as stereorelief
from capabilities.vat import run as vat
from test_capability_retexture import box


class NotMetalTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)

    def check(self, path):
        doc = spatial.glb_info(path)
        for part in (p for m in doc["meshes"] for p in m["primitives"]):
            self.assertIn("material", part)
            pbr = doc["materials"][part["material"]]["pbrMetallicRoughness"]
            self.assertEqual(pbr.get("metallicFactor", 1), 0)
            self.assertEqual(pbr.get("baseColorFactor", [1] * 4), [1] * 4, "the colours must stay as they are")
        return doc

    def test_stereorelief(self):
        depth = np.ones((3, 3), "float32")
        texture = Image.new("RGB", (3, 3), "red")
        stereorelief.surface(depth, dict(focal_px=2, baseline_m=.1, cx=1, cy=1), texture, None).export(self.dir / "m.glb")
        self.check(self.dir / "m.glb")

    def test_vat(self):
        flat = np.array([[0, 0, 0], [2, 0, 0], [0, 1, 0]])
        vat.lookup(self.dir / "m.glb", flat, np.tile([[0, 0, 1]], (3, 1)), np.array([[0, 1, 2]]), flat[:, :2])
        self.check(self.dir / "m.glb")

    def test_splat_collision(self):
        splat.collider(np.array([[0, 0, 0], [2, 0, 0], [0, 3, 0], [0, 0, 4]]), "box", self.dir / "m.glb")
        self.check(self.dir / "m.glb")

    def test_collision(self):
        trimesh.creation.box().export(self.dir / "in.glb")
        step = dict(input="in.glb", mode="box", seed=1, samples=64)
        self.check(collision.run(step, self.dir, self.dir.joinpath, None))

    def test_fracture_keeps_the_face_colours(self):
        solid = trimesh.creation.box()
        cell = [(0, solid.vertices, solid.faces, np.arange(12) < 2)]
        trimesh.creation.box().export(self.dir / "in.glb")
        step = dict(input="in.glb", cells=1, seed=1, speed=1., gravity=9.8, spin=1., frames=2, fps=8)
        with mock.patch.object(fracture, "sites"), mock.patch.object(fracture, "fracture", return_value=cell):
            doc = self.check(fracture.run(step, self.dir, self.dir.joinpath, None))
        self.assertIn("COLOR_0", doc["meshes"][0]["primitives"][0]["attributes"])

    def test_blender_blocks_whose_result_has_no_material(self):
        """An STL has none, and meshfix `solid` drops them."""
        box(self.dir / "in.stl")
        for block, extra in ((meshimport, {}), (meshfix, {"solid": True})):
            def blender(dest, script):
                box(dest / "model.glb")
                (dest / "done.json").write_text("{}")
                (dest / "gone.json").write_text("[]")

            with self.subTest(block.__name__), mock.patch.object(spatial, "run_blender", blender):
                source = self.dir / ("in.stl" if block is meshimport else "in.glb")
                box(self.dir / "in.glb")
                out = block.run(dict(input=source, **extra), self.dir, Path, None)
                self.check(out)
                self.assertEqual(glbcheck._inspect(out, allow_open=True, check_quality=False)[1], [])

    def test_retexture_repair_of_a_part_without_a_material(self):
        model = retexture.load(box(self.dir / "in.glb"))
        model.parts[0].atlas = 0
        retexture.save(model, self.dir / "m.glb", [{"picture": np.zeros((4, 4, 3), np.uint8), "finish": None}])
        self.check(self.dir / "m.glb")

    def test_materials_that_are_there_stay(self):
        path = box(self.dir / "m.glb", picture=np.zeros((4, 4, 3), np.uint8))
        before = path.read_bytes()
        spatial.plain_surface_file(path)
        self.assertEqual(path.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
