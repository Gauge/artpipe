"""Check that meshfix closes holes, drops loose bits and keeps corner data."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from blender_scene_checks import check_in_blender, run_checks


class MeshfixSceneTests(unittest.TestCase):
    def test_scene(self):
        run_checks(__file__)


class RecolourTests(unittest.TestCase):
    def test_a_rebuilt_surface_gets_the_colours_of_the_old_one(self):
        import numpy as np
        import trimesh
        from PIL import Image
        from trimesh.visual import TextureVisuals
        from trimesh.visual.material import PBRMaterial
        from capabilities.meshfix import run
        from capabilities.retexture import mesh, run as retexture

        half = Image.new("RGB", (64, 64), (200, 30, 30))
        half.paste((30, 30, 200), (32, 0, 64, 64))
        old = trimesh.creation.box([2, 2, 2]).subdivide().subdivide()
        old.visual = TextureVisuals(uv=np.column_stack([old.vertices[:, 0] / 2 * .9 + .5, old.vertices[:, 1] * 0 + .5]),
                                    material=PBRMaterial(baseColorTexture=half))
        new = trimesh.creation.icosphere(3, 1.2)
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            old.export(folder / "closed.glb")
            new.export(folder / "model.glb")
            flat = (np.stack(np.divmod(np.arange(len(new.faces)), 36), -1)[:, None] + np.array([[.1, .1], [.9, .1], [.1, .9]])) / 36
            with mock.patch.object(retexture, "unwrap", return_value=flat):
                self.assertTrue(run.recolour(folder / "closed.glb", folder / "model.glb", 512))
            made = mesh.load(folder / "model.glb")
            picture, _ = mesh.picture(made, made.parts[0].material)
            centre = made.parts[0].uv[made.parts[0].tris].mean(1)
            seen = picture[(centre[:, 1] * 512).astype(int), (centre[:, 0] * 512).astype(int), :3].astype(int)
            side = made.parts[0].pos[made.parts[0].tris].mean(1)[:, 0]
            self.assertGreater((seen[side < -.3, 0] > seen[side < -.3, 2]).mean(), .9)
            self.assertGreater((seen[side > .3, 2] > seen[side > .3, 0]).mean(), .9)
            trimesh.creation.box().export(folder / "closed.glb")
            self.assertFalse(run.recolour(folder / "closed.glb", folder / "model.glb", 512))


if __name__ == "__main__":
    import bmesh
    import bpy
    from capabilities.meshfix import scene

    class SceneChecks(unittest.TestCase):
        def setUp(self):
            folder = tempfile.TemporaryDirectory()
            self.addCleanup(folder.cleanup)
            self.dest = Path(folder.name)
            bpy.ops.wm.read_factory_settings(use_empty=True)

        def fix(self, *holes, bit=False, **options):
            """Fix a gridded cube that lacks the faces around the given points."""
            bpy.ops.mesh.primitive_cube_add(size=2)
            cube = bpy.context.object
            bm = bmesh.new()
            bm.from_mesh(cube.data)
            bmesh.ops.subdivide_edges(bm, edges=list(bm.edges), cuts=3, use_grid_fill=True)
            gone = [f for f in bm.faces for p in holes if all(abs(a-b) < .1 for a, b in zip(f.calc_center_median(), p))]
            bmesh.ops.delete(bm, geom=gone, context="FACES")
            bm.to_mesh(cube.data)
            bm.free()
            cube.data.materials.append(bpy.data.materials.new("Paint"))
            if bit:
                bpy.ops.mesh.primitive_cube_add(size=.01, location=(3, 0, 0))
            source = self.dest / "in.glb"
            bpy.ops.export_scene.gltf(filepath=str(source))
            job = dict(input=str(source), fill_holes=True, max_hole=1, min_part=.01, solid=False, resolution=32,
                       smooth=0, max_triangles=None)
            (self.dest / "request.json").write_text(json.dumps({**job, **options}))
            scene.main(self.dest)
            bpy.ops.wm.read_factory_settings(use_empty=True)
            bpy.ops.import_scene.gltf(filepath=str(self.dest / "model.glb"), merge_vertices=True)
            meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
            bm = bmesh.new()
            for obj in meshes:
                bm.from_mesh(obj.data)
            bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=1e-5)
            self.addCleanup(bm.free)
            return bm, json.loads((self.dest / "done.json").read_text())

        def test_holes_close_and_material_and_uv_stay(self):
            bm, done = self.fix((1, .25, .25), (1, -.75, -.75), (-.25, -.25, 1))
            self.assertEqual(done["filled_holes"], 3)
            self.assertFalse([e for e in bm.edges if not e.is_manifold])
            self.assertAlmostEqual(bm.calc_volume(signed=True), 8, places=3)
            self.assertIn("Paint", bpy.data.materials)
            self.assertTrue(bm.loops.layers.uv.active)

        def test_a_patch_takes_a_whole_piece_of_fitting_texture(self):
            import numpy as np
            bm = bmesh.new()
            bmesh.ops.create_grid(bm, x_segments=16, y_segments=16, size=1)
            layer = bm.loops.layers.uv.new()
            for face in bm.faces:
                for corner in face.loops:  # the left half of the texture, red below and blue above
                    corner[layer].uv = (.25 + corner.vert.co.x * .2, .5 + corner.vert.co.y * .45)
            image = np.zeros((64, 64, 3), np.float32)
            image[:32, :, 0] = image[32:, :, 2] = 1
            image[:, 32:] = 1
            gone = [f for f in bm.faces if abs(f.calc_center_median().x) < .2 and abs(f.calc_center_median().y + .5) < .2]
            bmesh.ops.delete(bm, geom=gone, context="FACES")
            bmesh.ops.triangulate(bm, faces=list(bm.faces))
            old = set(bm.faces)
            self.assertEqual(scene.close(bm, 1, {0: image}), 1)
            uv = np.array([c[layer].uv[:] for f in bm.faces if f not in old for c in f.loops])
            self.assertGreater(np.ptp(uv, axis=0).min(), .04)  # a piece of the picture, not one texel
            self.assertTrue((uv[:, 1] < .5).all() and (uv[:, 0] < .46).all() and (uv > .03).all())  # the red part only
            bm.free()

        def test_a_flat_sheet_gets_no_back_and_its_hole_is_closed(self):
            bm = bmesh.new()
            bmesh.ops.create_grid(bm, x_segments=6, y_segments=6, size=1)
            middle = [f for f in bm.faces if f.calc_center_median().length < .3]
            bmesh.ops.delete(bm, geom=middle, context="FACES")
            self.assertEqual(scene.close(bm, 9, {}), 1)
            self.assertFalse([e for e in bm.edges if len(e.link_faces) > 2])
            self.assertEqual(sum(e.is_boundary for e in bm.edges), 24)
            bm.normal_update()
            self.assertEqual(scene.clashes(list(bm.faces)), 0)
            bm.free()

        def test_hard_edges_stay_hard(self):
            self.fix((1, .25, .25))
            mesh = next(o for o in bpy.context.scene.objects if o.type == "MESH").data
            self.assertLess(max(1 - max(abs(x) for x in n.vector) for n in mesh.corner_normals), 1e-3)

        def test_holes_that_touch_at_a_corner_close(self):
            bm, _ = self.fix((1, .25, .25), (1, -.25, -.25))
            self.assertFalse([e for e in bm.edges if not e.is_manifold])

        def test_wanted_openings_stay_open(self):
            bm, done = self.fix((1, .25, .25), max_hole=.1)
            self.assertEqual(done["filled_holes"], 0)
            self.assertEqual(sum(e.is_boundary for e in bm.edges), 4)

        def test_loose_bits_go_unless_kept(self):
            bm, done = self.fix(bit=True)
            self.assertEqual((done["dropped_parts"], len(scene.islands(bm))), (1, 1))
            bpy.ops.wm.read_factory_settings(use_empty=True)
            bm, done = self.fix(bit=True, min_part=0)
            self.assertEqual((done["dropped_parts"], len(scene.islands(bm))), (0, 2))

        def test_solid_drops_floating_scraps_unless_kept(self):
            for keep, parts in ((None, 1), (0, 2)):
                bpy.ops.wm.read_factory_settings(use_empty=True)
                bpy.ops.mesh.primitive_cube_add(size=.18, location=(3, 0, 0))
                bpy.ops.object.select_all(action="DESELECT")
                bm, _ = self.fix(solid=True, min_part=keep, resolution=64)
                self.assertEqual(len(scene.islands(bm)), parts)

        def test_solid_is_closed_and_meets_the_budget(self):
            bm, _ = self.fix((1, .25, .25), solid=True, max_triangles=500)
            self.assertTrue((self.dest / "closed.glb").is_file())  # its colours are read back from here
            self.assertFalse([e for e in bm.edges if not e.is_manifold])
            self.assertLessEqual(len(bm.faces), 500)
            self.assertAlmostEqual(bm.calc_volume(signed=True), 8, delta=.6)


if __name__ == "__main__":
    check_in_blender(SceneChecks)
