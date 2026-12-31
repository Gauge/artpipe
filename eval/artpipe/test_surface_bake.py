"""Validate supplied target UVs and the projection report in Blender."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blender_scene_checks import check_in_blender, run_checks


class SurfaceBakeTests(unittest.TestCase):
    def test_blender_target_and_maps(self):
        run_checks(__file__)


if __name__ == "__main__":
    import bpy
    import numpy as np

    from meshprep_scene import select
    import surface_bake

    class TargetChecks(unittest.TestCase):
        def test_supplied_uv_tile_drives_part_coverage_and_material_ids(self):
            bpy.ops.wm.read_factory_settings(use_empty=True)
            path = Path(sys.argv[-1])
            source = path / "target.glb"
            mesh = bpy.data.meshes.new("Panel")
            mesh.from_pydata([(0, 0, 0), (2, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])
            first = mesh.uv_layers.new(name="Original")
            first.data[0].uv = (.25, .25)
            chosen = mesh.uv_layers.new(name="Baking")
            for loop, uv in zip(chosen.data, [(1, 2), (2, 2), (1, 3)]):
                loop.uv = uv
            obj = bpy.data.objects.new("Panel", mesh)
            bpy.context.collection.objects.link(obj)
            bpy.ops.export_scene.gltf(filepath=str(source), export_format="GLB")
            bpy.data.objects.remove(obj, do_unlink=True)
            job = {"low": str(source), "uv_set": 1, "uv_tile": [1, 2]}
            target, parts = surface_bake.target(job, "low", select)
            self.assertEqual(parts, ["Panel"])
            self.assertEqual([layer.name for layer in target.data.uv_layers], ["UVMap"])
            uvs = np.array([tuple(row.uv) for row in target.data.uv_layers.active.data]).reshape(-1, 3, 2)
            np.testing.assert_allclose(uvs, [[(0, 0), (1, 0), (0, 1)]])
            triangles = np.array([[tuple(target.data.vertices[i].co) for i in
                                   target.data.polygons[0].vertices]])
            missed = np.zeros((4, 4), dtype=bool)
            missed[0, 0] = True
            report = surface_bake.analyse(target, parts, [17], uvs, triangles, missed, ["ids", "curvature"], path)
            self.assertEqual(report, {"parts": [{
                "part": "Panel", "triangles": 1, "covered_pixels": 10, "overlap_pixels": 0,
                "miss_pixels": 1, "max_stretch": 2., "texels_per_unit": 4 * np.sqrt(.5),
            }], "thickness_scale": 2., "overlap_pixels": 0})
            self.assertEqual(bpy.data.images["ids"].size[:], (4, 4))
            self.assertAlmostEqual(bpy.data.images["ids"].pixels[0], 17 / 255)
            self.assertAlmostEqual(bpy.data.images["curvature"].pixels[0], .5, delta=1/255)
            self.assertTrue((path / "ids.png").is_file())
            with self.assertRaisesRegex(ValueError, "Degenerate target UVs"):
                surface_bake.analyse(target, parts, [17], np.zeros_like(uvs), triangles, missed, [], path)
            with self.assertRaisesRegex(ValueError, "at most 255"):
                surface_bake.analyse(target, parts, [256], uvs, triangles, missed, ["ids"], path)

    check_in_blender(TargetChecks)
