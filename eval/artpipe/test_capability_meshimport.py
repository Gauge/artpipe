"""Check meshimport options and the size, place and parts of what it writes."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from blender_scene_checks import check_in_blender, run_checks


class MeshimportSceneTests(unittest.TestCase):
    def test_tab_separated_obj_keeps_material_and_face_diagnostics(self):
        from capabilities.meshimport import run
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "façade.obj"
            path.write_text("mtllib\tgris pâle.mtl\nv\t0 0 0\nv\t1 0 0\nv\t0 1 0\nf 1 2 3\nf\t1 2 4\n")
            notes = run.obj_faults(path)
            self.assertIn("gris pâle.mtl", notes[0])
            self.assertTrue(notes[1].startswith("1 faces"))

    def test_scene(self):
        run_checks(__file__)


    def test_plan_checks_format_and_size(self):
        from capabilities.meshimport import plan
        self.assertTrue(plan.accept_file("input", Path("a/PART.OBJ")))
        with self.assertRaisesRegex(ValueError, "meshimport reads .obj"):
            plan.accept_file("input", Path("a.blend"))
        plan.validate({"scale": .001})
        plan.validate({"scale": 1, "height": 2})
        for step, message in (({"scale": 0}, "above zero"), ({"scale": 1, "height": 0}, "above zero"),
                              ({"scale": 2, "height": 1}, "not both")):
            with self.assertRaisesRegex(ValueError, message):
                plan.validate(step)

    def test_what_an_obj_file_lacks_is_named(self):
        from capabilities.meshimport import run
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "a b.obj"
            (path.parent / "my paint.mtl").write_text("newmtl Paint\n")
            good = "mtllib my paint.mtl\nv 0 0 0\nv 1 0 0\nv 0 3 0 1 1 1\nf 1/1/1 2//1 3\nf -3 -2 -1\n"
            path.write_text(good)
            self.assertEqual(run.obj_faults(path), [])
            path.write_text(good.replace("my paint", "gone") + "v nan 0 0\nf 1 2 9\nf 0 1 2\nf -8 1 2\n")
            self.assertEqual([note[:22] for note in run.obj_faults(path)],
                             ["The material file gone", "1 points of the file a", "3 faces name points th"])

    def test_the_reason_of_blender_reaches_the_caller(self):
        import spatial
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "blender.log"
            for text, reason in (("Traceback\nRuntimeError: Error: Missing resource, 'gone.bin'.\nError: script failed\n", "Missing resource, 'gone.bin'"),
                                 ("ValueError: first\nValueError: No surface\n", "No surface"), ("Killed\n", "Blender process failed")):
                log.write_text(text)
                self.assertEqual(spatial.blender_reason(log), reason)


if __name__ == "__main__":
    import bpy
    from capabilities.meshimport import scene

    class SceneChecks(unittest.TestCase):
        def setUp(self):
            folder = tempfile.TemporaryDirectory()
            self.addCleanup(folder.cleanup)
            self.dest = Path(folder.name)
            bpy.ops.wm.read_factory_settings(use_empty=True)

        def bounds(self, **options):
            job = dict(input=str(self.source), scale=1, ground=True)
            (self.dest / "request.json").write_text(json.dumps({**job, **options}))
            scene.main(self.dest)
            bpy.ops.wm.read_factory_settings(use_empty=True)
            bpy.ops.import_scene.gltf(filepath=str(self.dest / "model.glb"))
            meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
            return [[round(v, 4) for v in p] for p in scene.bounds(meshes)]

        def test_stl_stands_on_the_origin_at_the_asked_size(self):
            bpy.ops.mesh.primitive_cube_add(size=20, location=(50, 60, 70))
            self.source = self.dest / "part.stl"
            bpy.ops.wm.stl_export(filepath=str(self.source))
            self.assertEqual(self.bounds(), [[-10, -10, 0], [10, 10, 20]])
            self.assertEqual(self.bounds(scale=.001), [[-.01, -.01, 0], [.01, .01, .02]])
            self.assertEqual(self.bounds(height=2), [[-1, -1, 0], [1, 1, 2]])
            self.assertEqual(self.bounds(ground=False), [[40, 50, 60], [60, 70, 80]])
            bpy.ops.wm.read_factory_settings(use_empty=True)
            bpy.ops.mesh.primitive_cube_add(scale=(1, 2, 3))
            for kind, write in (("stl", bpy.ops.wm.stl_export), ("ply", bpy.ops.wm.ply_export)):
                self.source = self.dest / f"tall.{kind}"
                write(filepath=str(self.source))
            for name in ("tall.stl", "tall.ply"):
                self.source = self.dest / name
                self.assertEqual(self.bounds(up="z")[1], [1, 2, 6])
                self.assertEqual(self.bounds(up="y")[1], [1, 3, 4], "its second axis points up")

        def test_obj_keeps_its_material(self):
            (self.dest / "m.mtl").write_text("newmtl Paint\nKd 1 0 0\n")
            self.source = self.dest / "part.obj"
            self.source.write_text("mtllib m.mtl\nv 0 0 0\nv 1 0 0\nv 0 3 0\nusemtl Paint\nf 1 2 3\n")
            low, high = self.bounds()
            self.assertEqual(high[2], 3)  # OBJ is Y up
            self.assertIn("Paint", bpy.data.materials)

        def test_a_file_without_faces_is_refused(self):
            self.source = self.dest / "points.ply"
            self.source.write_text("ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nproperty float y\n"
                                   "property float z\nend_header\n0 0 0\n")
            with self.assertRaisesRegex(ValueError, "No surface with faces"):
                self.bounds()


if __name__ == "__main__":
    check_in_blender(SceneChecks)
