"""Check the reduced meshes that the lod scene script makes."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blender_scene_checks import check_in_blender, run_checks


class LodSceneTests(unittest.TestCase):
    def test_scene(self):
        run_checks(__file__)


if __name__ == "__main__":
    import bpy

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
    from capabilities.lod import scene

    class LodChecks(unittest.TestCase):
        def setUp(self):
            bpy.ops.wm.read_factory_settings(use_empty=True)

        def test_a_folded_shell_has_no_triangle_twice(self):
            mesh = bpy.data.meshes.new("Folded")
            mesh.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)], [], [(0, 1, 2), (0, 2, 3)])
            mesh.polygons.add(1)
            mesh.loops.add(3)
            mesh.polygons[2].loop_start = 6
            for loop, vertex in zip(range(6, 9), (0, 2, 1)):
                mesh.loops[loop].vertex_index = vertex
            mesh.update(calc_edges=True)
            faces = [frozenset(p.vertices) for p in scene.collapsed(mesh, 1).polygons]
            self.assertEqual(len(faces), len(set(faces)))
            self.assertEqual(len(faces), 2)

        def test_reduction_keeps_the_source_and_uvs(self):
            bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16)
            ball = bpy.context.object
            count = len(ball.data.polygons)
            mesh = scene.collapsed(ball.data, .25)
            self.assertLess(len(mesh.polygons), count)
            self.assertTrue(mesh.uv_layers)
            self.assertEqual(len(ball.data.polygons), count)

        def shells(self, *boxes):
            for at, size in boxes:
                bpy.ops.mesh.primitive_cube_add(size=1, location=at, scale=size)
                bpy.ops.object.transform_apply(location=True, scale=True)
                bpy.ops.object.mode_set(mode="EDIT")
                bpy.ops.mesh.subdivide(number_cuts=2)
                bpy.ops.object.mode_set(mode="OBJECT")
            for obj in bpy.context.scene.objects:
                obj.select_set(True)
            bpy.ops.object.join()
            rows = [(m, scene.spots(m), scene.tree(m), max(max(v.co[i] for v in m.vertices) - min(v.co[i] for v in m.vertices) for i in range(3)),
                     sum(p.area for p in m.polygons)) for m in scene.pieces(bpy.context.object.data)]
            return sorted(rows, key=lambda row: row[3])

        def test_boards_of_a_chest_stay_closed_with_far_fewer_triangles(self):
            boards = [((0, 0, z), (1, .6, .02)) for z in (0, 1)] + [((x, 0, .5), (.02, .6, 1)) for x in (-.5, .5)]
            shells = self.shells(*boards, ((0, .4, .5), (.02, .02, .02)))
            self.assertEqual(len(shells), 5)
            mesh, moved = scene.reduced(shells, .02, 1)
            self.assertLess(len(mesh.polygons), 5 * 108 * .3)
            self.assertGreaterEqual(len(scene.pieces(mesh)), 4)
            self.assertLess(moved, .021)
            whole = scene.tree(mesh)
            for _, points, *_ in shells[1:]:
                self.assertLess(scene.stray(points, whole, 1), .021)

        def test_flat_fronts_stay_flat_and_round_forms_round(self):
            bpy.ops.mesh.primitive_cube_add()
            bpy.ops.object.mode_set(mode="EDIT")
            bpy.ops.mesh.subdivide(number_cuts=3)
            bpy.ops.object.mode_set(mode="OBJECT")
            box = bpy.context.object
            source = scene.shading(box.data)
            mesh = scene.collapsed(box.data, .15)
            for face in mesh.polygons:
                face.use_smooth = True
            scene.shaded(mesh, source)
            for face in mesh.polygons:
                for i in face.loop_indices:
                    self.assertGreater(mesh.corner_normals[i].vector.dot(face.normal), .999)
            bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16)
            bpy.ops.object.shade_smooth()
            ball = bpy.context.object
            source = scene.shading(ball.data)
            mesh = scene.collapsed(ball.data, .2)
            scene.shaded(mesh, source)
            for loop, normal in zip(mesh.loops, mesh.corner_normals):
                self.assertGreater(normal.vector.dot(mesh.vertices[loop.vertex_index].co.normalized()), .95)

        def test_a_front_beside_a_moulding_has_no_gradient(self):
            rows = [(-1, 0), (-.7, 0), (-.6, .06), (-.5, .08), (.5, .08), (.6, .06), (.7, 0), (1, 0)]
            mesh = bpy.data.meshes.new("Front")
            mesh.from_pydata([(x, y, z) for x in (-2, 2) for y, z in rows], [], [(i, i + 8, i + 9, i + 1) for i in range(7)])
            for face in mesh.polygons:
                face.use_smooth = face.index != 3  # the front itself is level, the moulding round
            source = scene.shading(mesh)
            # A level without the moulding: its front begins where the slope began.
            level = bpy.data.meshes.new("Level")
            level.from_pydata([(x, y, .08) for x in (-2, 2) for y in (-.7, .7)], [], [(0, 2, 3), (0, 3, 1)])
            scene.shaded(level, source)
            for normal in level.corner_normals:
                self.assertGreater(normal.vector.z, .999)

        def test_many_small_pieces_do_not_all_vanish(self):
            tiles = [((x / 30, y / 30, 0), (.03, .03, .01)) for x in range(8) for y in range(8)]
            shells = self.shells(*tiles)
            mesh, _ = scene.reduced(shells, .02, 1)
            self.assertGreater(len(scene.pieces(mesh)), 58)

    check_in_blender(LodChecks)
