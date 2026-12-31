"""Check that meshsplit names, orders and closes the parts it cuts."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from blender_scene_checks import check_in_blender, run_checks


class MeshsplitSceneTests(unittest.TestCase):
    def test_scene(self):
        run_checks(__file__)


    def test_plan_lists_both_halves_and_checks_the_cut(self):
        from capabilities.meshsplit import plan
        self.assertEqual(plan.outputs({"by": "loose"}), {})
        self.assertEqual(list(plan.outputs({"by": "plane"})), ["pieces/00.glb", "pieces/01.glb"])
        plan.validate({"by": "loose", "at": 0})
        with self.assertRaisesRegex(ValueError, "between 0 and 1"):
            plan.validate({"by": "plane", "at": 1})


if __name__ == "__main__":
    import bmesh
    import bpy
    from capabilities.meshsplit import scene

    class SceneChecks(unittest.TestCase):
        def setUp(self):
            folder = tempfile.TemporaryDirectory()
            self.addCleanup(folder.cleanup)
            self.dest = Path(folder.name)
            bpy.ops.wm.read_factory_settings(use_empty=True)

        def split(self, sizes=(2,), **options):
            """Split cubes of these sizes that stand in a row, each with its own material."""
            for i, size in enumerate(sizes):
                bpy.ops.mesh.primitive_cube_add(size=size, location=(4*i, 0, 0))
                bpy.context.object.data.materials.append(bpy.data.materials.new(f"Paint{i}"))
            scene.join([o for o in bpy.context.scene.objects])
            source = self.dest / "in.glb"
            bpy.ops.export_scene.gltf(filepath=str(source))
            (self.dest / "pieces").mkdir(exist_ok=True)
            job = dict(input=str(source), by="loose", max_parts=16, axis="y", at=.5, cap=True)
            (self.dest / "request.json").write_text(json.dumps({**job, **options}))
            scene.main(self.dest)
            rows = json.loads((self.dest / "parts.json").read_text())["parts"]
            self.assertTrue(all((self.dest / r["file"]).is_file() for r in rows))
            bpy.ops.wm.read_factory_settings(use_empty=True)
            bpy.ops.import_scene.gltf(filepath=str(self.dest / "parts.glb"), merge_vertices=True)
            return [r["name"] for r in rows], {o.name: o for o in bpy.context.scene.objects if o.type == "MESH"}

        def test_loose_parts_come_largest_first_and_stay_in_place(self):
            names, found = self.split((1, 3, 2))
            self.assertEqual(names, ["Part_00", "Part_01", "Part_02"])
            self.assertEqual([round(max(found[n].dimensions)) for n in names], [3, 2, 1])
            points = [found["Part_01"].matrix_world @ v.co for v in found["Part_01"].data.vertices]
            self.assertAlmostEqual(sum(p.x for p in points) / len(points), 8, places=4)

        def test_small_loose_parts_join_the_last(self):
            names, found = self.split((1, 3, 2), max_parts=2)
            self.assertEqual(sorted(found), names)
            self.assertEqual(len(names), 2)

        def test_material_names_the_parts(self):
            names, _ = self.split((1, 3), by="material")
            self.assertEqual(names, ["Paint1", "Paint0"])

        def test_plane_cuts_across_the_gltf_axis_and_caps(self):
            names, found = self.split(by="plane", at=.25)
            self.assertEqual(names, ["Low", "High"])
            volumes = []
            for name in names:
                bm = bmesh.new()
                bm.from_mesh(found[name].data)
                bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=1e-5)
                self.assertFalse([e for e in bm.edges if e.is_boundary])
                volumes.append(round(bm.calc_volume(), 3))
                bm.free()
            self.assertEqual(volumes, [2, 6])


if __name__ == "__main__":
    check_in_blender(SceneChecks)
