"""Exercise offline mesh conditioning on a small synthetic decoded GLB."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blender_scene_checks import check_in_blender, run_checks


class MeshSceneTests(unittest.TestCase):
    def test_scene(self):
        run_checks(__file__)


if __name__ == "__main__":
    import json
    import runpy

    import bpy

    class SurfaceChecks(unittest.TestCase):
        def test_weld_orientation_preserves_closed_cube_and_geometric_scale(self):
            bpy.ops.wm.read_factory_settings(use_empty=True)
            bpy.ops.mesh.primitive_cube_add(size=2)
            root = Path(sys.argv[-1])
            bpy.ops.export_scene.gltf(filepath=str(root / "decoded.glb"), export_format="GLB")
            (root / "surface.json").write_text(json.dumps({"faces": 12, "allow_open": True}))
            script = Path(__file__).resolve().parents[2] / "tools/artpipe/mesh_scene.py"
            worker = runpy.run_path(str(script))
            reports = json.loads((root / "stages.json").read_text())
            self.assertEqual([r["stage"] for r in reports], ["decoded", "weld_orient"])
            welded = reports[1]
            self.assertEqual((welded["ok"], welded["codes"], welded["triangles"], welded["vertices"]),
                             (True, [], 12, 8))
            self.assertEqual(welded["bbox_size"], [2., 2., 2.])
            self.assertEqual(welded["topology"]["intersection_pairs"], 0)
            self.assertGreater((root / "surface.glb").stat().st_size, 20)
            mesh = bpy.context.view_layer.objects.active.data
            self.assertEqual(worker["audit"](mesh, "post_export", False)["topology"]["open_edges"], 0)
            self.assertEqual(worker["remove_collapsed_islands"](mesh), 0)

    check_in_blender(SurfaceChecks)
