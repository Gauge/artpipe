"""Check geometry and material data produced by Blender mesh preparation."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blender_scene_checks import check_in_blender, run_checks


class MeshprepSceneTests(unittest.TestCase):
    def test_scene(self):
        run_checks(__file__)


if __name__ == "__main__":
    import bpy
    import numpy as np

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
    import meshprep_scene as scene

    class MeshChecks(unittest.TestCase):
        def test_normalize_centers_xy_and_anchors_z(self):
            mesh = bpy.data.meshes.new("Offset")
            mesh.from_pydata([(2, -5, 10), (6, 1, 10), (4, 1, 12)], [], [(0, 1, 2)])
            scene.normalize(mesh, 4)
            np.testing.assert_allclose([tuple(v.co) for v in mesh.vertices],
                                       [(-4, -6, 0), (4, 6, 0), (0, 6, 4)])
            flat = bpy.data.meshes.new("Flat")
            flat.from_pydata([(0, 0, 3), (0, 1, 3), (1, 1, 3)], [], [(0, 1, 2)])
            with self.assertRaisesRegex(ValueError, "nonzero height"):
                scene.normalize(flat, 4)

        def test_repair_closes_open_cube_and_keeps_layers(self):
            bpy.ops.wm.read_factory_settings(use_empty=True)
            bpy.ops.mesh.primitive_cube_add(size=2)
            high = bpy.context.object
            limits = scene.projection_limits(high)
            self.assertAlmostEqual(limits.pop("wall_p10"), 2.)
            self.assertEqual(limits, {
                "wall_samples": 6, "cage_extrusion": .05, "max_ray_distance": .1,
            })
            # A target that cuts corners gets a longer reach, still under half a wall both ways.
            bpy.ops.mesh.primitive_cube_add(size=1.7)
            self.assertAlmostEqual(scene.projection_limits(high, bpy.context.object)["cage_extrusion"],
                                   min(scene.surface_gap(high, bpy.context.object) * 1.25, .48), places=5)
            bpy.ops.mesh.primitive_cube_add(size=1)
            self.assertAlmostEqual(scene.projection_limits(high, bpy.context.object)["cage_extrusion"], .48, places=5)
            mesh = scene.clean_copy(high)
            self.assertEqual(len(mesh.vertices), 8)
            self.assertEqual(len(mesh.polygons), 6)
            import bmesh
            bm = bmesh.new()
            bm.from_mesh(high.data)
            bmesh.ops.delete(bm, geom=[next(iter(bm.faces))], context="FACES_ONLY")
            bm.to_mesh(high.data)
            bm.free()
            high.data.color_attributes.new(name="Pigment", type="FLOAT_COLOR", domain="POINT")
            self.assertFalse(scene.closed(high.data))
            solid, repaired = scene.closed_copy(high, 2)
            self.assertTrue(repaired)
            self.assertTrue(scene.closed(solid.data))
            self.assertEqual(len(solid.data.polygons), 6)
            self.assertFalse(scene.closed_copy(solid, 2)[1])
            # The source stays the one that gives the colours, with its own layers.
            self.assertIn("UVMap", high.data.uv_layers)
            self.assertEqual(high.data.color_attributes["Pigment"].domain, "POINT")

            low = bpy.data.objects.new("Low", scene.clean_copy(solid))
            bpy.context.collection.objects.link(low)
            scene.select(low)
            self.assertLess(scene.reduce_mesh(low, {"max_triangles": 12, "seed": 27}, solid, True)["shape_error"], 1e-6)
            self.assertTrue(scene.closed(low.data))
            self.assertEqual(len(low.data.loop_triangles), 12)
            self.assertTrue(all(len(p.vertices) == 3 for p in low.data.polygons))
            scene.unwrap(low, .03)
            self.assertEqual(low.data.uv_layers.active.name, "UVMap")

        def test_source_faces_turn_outward_and_open_sheets_get_a_back(self):
            bpy.ops.wm.read_factory_settings(use_empty=True)
            bpy.ops.mesh.primitive_cube_add(size=2)
            cube = bpy.context.object
            cube.data.flip_normals()
            cube.data.normals_split_custom_set(np.repeat([p.normal[:] for p in cube.data.polygons], 4, axis=0))
            uv = [tuple(l.uv) for l in cube.data.uv_layers.active.data]
            scene.face_outward(cube, 2)
            self.assertEqual(len(cube.data.polygons), 6)
            self.assertTrue(all(p.normal.dot(p.center) > .9 for p in cube.data.polygons))
            corner = np.empty((24, 3), np.float32)
            cube.data.corner_normals.foreach_get("vector", corner.ravel())
            faces = np.repeat([p.normal[:] for p in cube.data.polygons], 4, axis=0)
            self.assertGreater((corner * faces).sum(1).min(), .5)
            self.assertEqual(sorted(uv), sorted(tuple(l.uv) for l in cube.data.uv_layers.active.data))
            bpy.ops.mesh.primitive_plane_add(size=2)
            sheet = bpy.context.object
            scene.face_outward(sheet, 2)
            self.assertEqual(sorted(round(p.normal.z) for p in sheet.data.polygons), [-1, 1])

        def test_open_sheet_with_a_wall_reduces_without_holes(self):
            bpy.ops.wm.read_factory_settings(use_empty=True)
            bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=32, radius=1)
            bowl = bpy.context.object
            import bmesh
            bm = bmesh.new()
            bm.from_mesh(bowl.data)
            bmesh.ops.delete(bm, geom=[v for v in bm.verts if v.co.z > .2], context="VERTS")
            bm.to_mesh(bowl.data)
            bm.free()
            solid, _ = scene.closed_copy(bowl, 1, .03)
            low = bpy.data.objects.new("Low", solid.data.copy())
            bpy.context.collection.objects.link(low)
            scene.select(low)
            shape = scene.reduce_mesh(low, {"max_triangles": 600, "seed": 1}, solid, True, fallback=False)
            self.assertLess(shape["shape_error"], .01)
            self.assertLessEqual(len(low.data.polygons), 600)
            self.assertEqual(scene.flaws(low.data), 0)

        def test_wall_thinner_than_a_voxel_closes_without_holes(self):
            n, points, faces = 41, [], []
            for lift in (0, .002):   # a lens of two skins, .1 % of its size apart
                points += [(x, y, .15 * (x*x + y*y) + lift) for x in np.linspace(-1, 1, n) for y in np.linspace(-1, 1, n)]
            for i in range(n - 1):
                for j in range(n - 1):
                    a, b, c, d = i*n + j, (i+1)*n + j, (i+1)*n + j+1, i*n + j+1
                    faces += [(d, c, b, a), tuple(k + n*n for k in (a, b, c, d))]
                rims = ((i, i+1), (i*n + n-1, (i+1)*n + n-1), (i*n, (i+1)*n))   # the fourth side stays open
                faces += [(a, b, b + n*n, a + n*n) for a, b in rims]
            mesh = bpy.data.meshes.new("Lens")
            mesh.from_pydata(points, [], faces)
            lens = bpy.data.objects.new("Lens", mesh)
            bpy.context.scene.collection.objects.link(lens)
            solid, repaired = scene.closed_copy(lens, 1)
            self.assertTrue(repaired)
            mesh = solid.data
            self.assertEqual(len(mesh.vertices) - len(mesh.edges) + len(mesh.polygons), 2)   # one body, no hole

        def test_a_large_open_surface_gets_no_grid_it_cannot_afford(self):
            def crown(leaves):
                points, faces = [], [(4*i, 4*i + 1, 4*i + 2, 4*i + 3) for i in range(leaves)]
                for x, y, z in np.random.default_rng(3).uniform(-.5, .5, (leaves, 3)):
                    points += [(x, y, z), (x + .05, y, z), (x + .05, y + .05, z), (x, y + .05, z)]
                mesh = bpy.data.meshes.new("Crown")
                mesh.from_pydata(points, [], faces)
                return mesh
            self.assertEqual(scene.grids(crown(100), 1, 0), [384, 768, 1152])
            self.assertEqual(scene.grids(crown(2500), 1, 0), [384])
            self.assertEqual(scene.grids(crown(30000), 1, 0), [192])

        def test_glow_is_found_and_baked_as_colour(self):
            mat = scene.material("Lamp")
            shader = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
            shader.inputs["Emission Strength"].default_value = 0
            self.assertFalse(scene.glows(mat))
            shader.inputs["Emission Color"].default_value = (.2, .4, 1, 1)
            shader.inputs["Emission Strength"].default_value = 2
            self.assertTrue(scene.glows(mat))
            scene.emission_pass(mat, packing=False, glow=True)
            emit = mat.node_tree.get_output_node("ALL").inputs["Surface"].links[0].from_node
            np.testing.assert_allclose(emit.inputs["Color"].default_value, (.2, .4, 1, 1))
            self.assertEqual(emit.inputs["Strength"].default_value, 2)

        def test_emission_bakes_linked_color_and_packs_roughness_metallic(self):
            for packing in (False, True):
                with self.subTest(packing=packing):
                    mat = scene.material("Clay")
                    tree = mat.node_tree
                    shader = next(n for n in tree.nodes if n.type == "BSDF_PRINCIPLED")
                    pigment = tree.nodes.new("ShaderNodeRGB")
                    tree.links.new(pigment.outputs[0], shader.inputs["Base Color"])
                    shader.inputs["Roughness"].default_value = .25
                    shader.inputs["Metallic"].default_value = .75
                    scene.emission_pass(mat, packing)
                    surface = tree.get_output_node("ALL").inputs["Surface"]
                    emission = surface.links[0].from_node
                    self.assertEqual(emission.type, "EMISSION")
                    color = emission.inputs["Color"].links[0].from_node
                    if packing:
                        self.assertEqual(color.type, "COMBINE_COLOR")
                        self.assertEqual([s.default_value for s in color.inputs[:3]], [1., .25, .75])
                    else:
                        self.assertEqual(color, pigment)

        def test_bake_projects_channels_and_replaces_reversed_hits(self):
            from types import SimpleNamespace
            from unittest.mock import patch

            bpy.ops.wm.read_factory_settings(use_empty=True)
            bpy.ops.mesh.primitive_cube_add(size=2)
            high = bpy.context.object
            high.data.materials.append(scene.material("Source"))
            bpy.ops.mesh.primitive_cube_add(size=2)
            low = bpy.context.object
            low.data.uv_layers.remove(low.data.uv_layers.active)
            scene.select(low)
            tri = low.modifiers.new("Triangulate", "TRIANGULATE")
            bpy.ops.object.modifier_apply(modifier=tri.name)
            dest = Path(sys.argv[-1])
            fills = {"Normal": (.5, .5, .75, 1), "Occlusion": (.25, .125, .5, 1),
                     "BaseColor": (.25, .5, .75, 1), "ORM": (1, .125, .875, 1)}
            calls = []
            size = 16

            def bake(**options):
                tree = low.data.materials[-1].node_tree
                image = tree.nodes.active.image
                name = image.name
                selected = name != "Occlusion"
                self.assertEqual(options["type"], "NORMAL" if name == "Normal" else "EMIT")
                self.assertEqual(options["use_selected_to_active"], selected)
                self.assertEqual(high.hide_render, not selected)
                self.assertEqual(options["margin"], 2)
                self.assertEqual(options["normal_space"], "TANGENT")
                self.assertFalse(options["use_cage"])
                self.assertAlmostEqual(options["max_ray_distance"], .1)
                self.assertEqual(image.alpha_mode, "STRAIGHT")
                array = np.tile(np.array(fills[name], dtype=np.float32), (size * size, 1))
                if name == "Normal":
                    array[0, 2] = .25
                image.pixels.foreach_set(array.ravel())
                calls.append(name)
                return {"FINISHED"}

            def audit(triangles, uv, normal, ao, missed, coverage, **options):
                self.assertEqual(triangles.shape, (12, 3, 3))
                self.assertEqual(uv.shape, (12, 3, 2))
                self.assertEqual(normal[0, :2].tolist(), [64, 191])
                self.assertEqual(ao[0, :2].tolist(), [64, 64])
                self.assertFalse(missed.any())
                coverage[0, 0] = coverage[8, 8] = True
                return {"checked": 1}

            def fallback(audit, triangles, uv, unfilled, **options):
                self.assertEqual(audit, {"checked": 1})
                self.assertTrue(unfilled[0, 0])

            class ObjectOps:
                def __getattr__(self, key):
                    return getattr(bpy.ops.object, key)

            object_ops = ObjectOps()
            object_ops.bake = bake
            seam = SimpleNamespace(context=bpy.context, data=bpy.data,
                                   ops=SimpleNamespace(object=object_ops, mesh=bpy.ops.mesh, uv=bpy.ops.uv))
            with (patch.object(scene, "bpy", seam),
                  patch.object(scene, "projection_audit", side_effect=audit),
                  patch.object(scene, "audit_fallback", side_effect=fallback)):
                report = scene.bake(high, low, {"samples": 2, "seed": 17, "threads": 1,
                                                "texture_size": size}, dest)
            self.assertEqual(report["raw"], {"checked": 1})
            self.assertAlmostEqual(report["ao_distance"], .4)
            self.assertEqual(calls, ["Normal", "Occlusion", "BaseColor", "ORM"])
            self.assertEqual(low.data.uv_layers.active.name, "UVMap")
            self.assertEqual(low.data.materials[-1].name, "Baked PBR")
            self.assertEqual(bpy.context.scene.cycles.device, "CPU")
            tree = low.data.materials[-1].node_tree
            self.assertFalse(any(n.type in ("AMBIENT_OCCLUSION", "EMISSION") for n in tree.nodes))
            self.assertFalse(any(getattr(n, "image", None) == bpy.data.images["Occlusion"] for n in tree.nodes))
            bsdf = tree.nodes["Principled BSDF"]
            self.assertEqual(bsdf.inputs["Normal"].links[0].from_node.type, "NORMAL_MAP")
            self.assertEqual(bsdf.inputs["Metallic"].links[0].from_socket.name, "Blue")
            self.assertEqual(bsdf.inputs["Roughness"].links[0].from_socket.name, "Green")
            group = next(n for n in tree.nodes if n.type == "GROUP")
            self.assertEqual(group.node_tree.name, "glTF Material Output")
            self.assertEqual(group.inputs["Occlusion"].links[0].from_socket.name, "Red")
            np.testing.assert_allclose(bpy.data.images["BaseColor"].pixels[:8],
                                       [.25, .5, .75, 1, .25, .5, .75, 1], atol=1/255)
            np.testing.assert_allclose(bpy.data.images["Normal"].pixels[:8],
                                       [.5, .5, 1, 1, .5, .5, .75, 1], atol=1/255)
            np.testing.assert_allclose(bpy.data.images["ORM"].pixels[:8],
                                       [.25, 1, 0, 1, .25, .125, .875, 1], atol=1/255)

        def test_main_exports_normalized_mesh_and_frames_rear_review(self):
            import json
            import math
            from types import SimpleNamespace
            from unittest.mock import patch

            bpy.ops.wm.read_factory_settings(use_empty=True)
            bpy.context.scene.world = bpy.data.worlds.new("World")
            bpy.ops.mesh.primitive_cube_add(size=2, location=(3, 4, 5))
            dest = Path(sys.argv[-1])
            source = dest / "source.glb"
            bpy.ops.export_scene.gltf(filepath=str(source), export_format="GLB")
            (dest / "meshprep.json").write_text(json.dumps({
                "input": str(source), "height": 4, "max_triangles": 12,
            }))
            rendered = []

            def render(*, write_still):
                current = bpy.context.scene
                self.assertTrue(write_still)
                self.assertTrue(current.render.film_transparent)
                self.assertEqual((current.render.resolution_x, current.render.resolution_y), (256, 256))
                radius = math.sqrt(48)
                self.assertEqual(current.camera.data.type, "ORTHO")
                self.assertAlmostEqual(current.camera.data.ortho_scale, 1.05 * radius, places=5)
                self.assertAlmostEqual(current.camera.data.clip_end, radius * 10, places=4)
                np.testing.assert_allclose(
                    tuple(current.camera.location), [0, 2 * radius / math.sqrt(1.04), 2 + .4 * radius / math.sqrt(1.04)],
                    atol=1e-5,
                )
                rendered.append(current.render.filepath)

            seam = SimpleNamespace(context=bpy.context, data=bpy.data, ops=SimpleNamespace(
                object=bpy.ops.object, mesh=bpy.ops.mesh, import_scene=bpy.ops.import_scene, export_scene=bpy.ops.export_scene,
                render=SimpleNamespace(render=render),
            ))
            with patch.object(scene, "bpy", seam), patch.object(scene, "bake", return_value={"wall_p10": 4}) as bake:
                scene.main(dest)
            self.assertEqual(rendered, [str(dest / "rear.png")])
            facts = json.loads((dest / "projection.json").read_text())
            self.assertLess(facts.pop("shape_error"), 1e-5)
            self.assertEqual(facts, {"wall_p10": 4, "repaired": False, "reduced_by": "keep", "wall_added": 0})
            high, low = bake.call_args.args[:2]
            self.assertEqual(high.data.materials[0].name, "Clay")
            self.assertEqual(low.name, "Prop")
            self.assertTrue(high.hide_render)
            bpy.ops.wm.read_factory_settings(use_empty=True)
            bpy.ops.import_scene.gltf(filepath=str(dest / "prop.glb"))
            meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
            self.assertEqual(len(meshes), 1)
            points = np.array([tuple(meshes[0].matrix_world @ v.co) for v in meshes[0].data.vertices])
            np.testing.assert_allclose(points.min(axis=0), [-2, -2, 0], atol=1e-5)
            np.testing.assert_allclose(points.max(axis=0), [2, 2, 4], atol=1e-5)

        def test_target_cage_checks_topology_and_exports_at_requested_pivot(self):
            import json
            from unittest.mock import patch
            import surface_bake

            bpy.ops.wm.read_factory_settings(use_empty=True)
            dest = Path(sys.argv[-1])
            source = dest / "target.glb"
            bpy.ops.mesh.primitive_cube_add(size=2)
            bpy.ops.export_scene.gltf(filepath=str(source), export_format="GLB")
            options = {"input": str(source), "low": str(source), "cage": str(source), "pivot": [1, 2, 3]}
            (dest / "meshprep.json").write_text(json.dumps(options))
            parts = [{"name": "Panel"}]

            def target(_job, role, _select):
                mesh = bpy.data.meshes.new(role)
                face = (0, 1, 2) if role == "low" or matches else (0, 2, 1)
                mesh.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [face])
                obj = bpy.data.objects.new(role, mesh)
                bpy.context.collection.objects.link(obj)
                return obj, parts

            with (patch.object(surface_bake, "target", side_effect=target),
                  patch.object(scene, "bake", return_value={"supplied_cage": True}) as bake,
                  patch.object(scene, "rear_view")):
                matches = False
                with self.assertRaisesRegex(ValueError, "Cage must match target vertex order"):
                    scene.main(dest)
                bake.assert_not_called()
                matches = True
                scene.main(dest)
                _, low, _, _, used_parts, cage = bake.call_args.args
                self.assertIs(used_parts, parts)
                self.assertTrue(cage.hide_render)
                np.testing.assert_allclose(tuple(low.data.vertices[0].co), [-1, 3, -2])
                self.assertEqual(json.loads((dest / "projection.json").read_text()),
                                 {"supplied_cage": True, "repaired": False})

    check_in_blender(MeshChecks)
