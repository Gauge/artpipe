"""Check voxel fitting, alpha, and colour on a synthetic closed cube."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blender_scene_checks import check_in_blender, run_checks


class VoxstackSceneTests(unittest.TestCase):
    def test_scene(self):
        run_checks(__file__)


if __name__ == "__main__":
    import json
    import runpy

    import bpy
    from mathutils import Vector
    import numpy as np

    class VoxelsChecks(unittest.TestCase):
        def test_cubic_grid_fills_inside_and_keeps_padding_clear(self):
            root = Path(sys.argv[-1])
            source = root / "cube.glb"
            bpy.ops.wm.read_factory_settings(use_empty=True)
            bpy.ops.mesh.primitive_cube_add(size=2, location=(2, 3, 4))
            mat = bpy.data.materials.new("Copper")
            mat.use_nodes = True
            mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (.25, .125, 0, 1)
            bpy.context.object.data.materials.append(mat)
            bpy.ops.export_scene.gltf(filepath=str(source), export_format="GLB")
            job = {"input": str(source), "slice_w": 8, "slice_h": 6, "slices": 4,
                   "margin": 1, "fit": "cubic", "shading": "albedo", "fill_interior": True}
            (root / "voxstack_job.json").write_text(json.dumps(job))
            script = Path(__file__).resolve().parents[2] / "tools/artpipe/voxstack_scene.py"
            worker = runpy.run_path(str(script))
            geo = json.loads((root / "geometry.json").read_text())
            self.assertEqual(geo, {
                "bounds_min": [1, 2, 3], "bounds_max": [3, 4, 5], "bounds_size": [2, 2, 2],
                "voxel_size": [.5, .5, .5], "triangles": 12, "parts": 1,
                "components": 1, "occupied_voxels": 144,
            })
            voxels = np.load(root / "voxels.npy")
            self.assertEqual((voxels.dtype.name, voxels.shape), ("uint8", (4, 6, 8, 4)))
            np.testing.assert_array_equal(voxels[1, 2, 3], [137, 99, 0, 255])
            self.assertTrue((voxels[:, :, (0, 7), :] == 0).all())
            self.assertTrue((voxels[:, :, 1:7, 3] == 255).all())
            weights = worker["_barycentric"](Vector((.5, .25, 0)), Vector((0, 0, 0)),
                                               Vector((2, 0, 0)), Vector((0, 1, 0)))
            self.assertEqual(weights, (.5, .25, .25))

        def test_a_pattern_finer_than_a_voxel_becomes_its_mean(self):
            root = Path(sys.argv[-1])
            source = root / "weave.glb"
            bpy.ops.wm.read_factory_settings(use_empty=True)
            bpy.ops.mesh.primitive_plane_add(size=2)
            image = bpy.data.images.new("Weave", 256, 256)
            pixels = np.ones((256, 256, 4), np.float32)
            pixels[:, ::2, :3] = 0
            image.pixels.foreach_set(pixels.ravel())
            image.pack()
            mat = bpy.data.materials.new("Weave")
            mat.use_nodes = True
            node = mat.node_tree.nodes.new("ShaderNodeTexImage")
            node.image = image
            mat.node_tree.links.new(node.outputs[0], mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"])
            bpy.context.object.data.materials.append(mat)
            bpy.ops.export_scene.gltf(filepath=str(source), export_format="GLB")
            (root / "voxstack_job.json").write_text(json.dumps({
                "input": str(source), "slice_w": 8, "slice_h": 8, "slices": 1, "margin": 0,
                "fit": "cubic", "shading": "unlit", "fill_interior": False}))
            runpy.run_path(str(Path(__file__).resolve().parents[2] / "tools/artpipe/voxstack_scene.py"))
            voxels = np.load(root / "voxels.npy")
            self.assertLess(int(np.ptp(voxels[..., 0])), 12)
            self.assertAlmostEqual(int(voxels[0, 4, 4, 0]), 188, delta=6)   # half the light

    check_in_blender(VoxelsChecks)
