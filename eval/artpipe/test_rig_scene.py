"""Check Blender skeleton geometry and the actual bound vertex groups."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from blender_scene_checks import check_in_blender, run_checks


class RigSceneTests(unittest.TestCase):
    def test_scene(self):
        run_checks(__file__)


if __name__ == "__main__":
    import math

    from unittest import mock

    import bpy
    from mathutils import Vector
    import numpy as np

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
    import rig_scene as scene

    class RigChecks(unittest.TestCase):
        def test_humanoid_joint_coordinates_and_parents(self):
            bones = scene.humanoid(Vector((2, -3, 4)), Vector((10, 1, 14)))
            self.assertEqual([b["name"] for b in bones], [
                "hips", "spine", "chest", "head", "upperarm.l", "lowerarm.l", "hand.l",
                "upperleg.l", "lowerleg.l", "foot.l", "upperarm.r", "lowerarm.r", "hand.r",
                "upperleg.r", "lowerleg.r", "foot.r",
            ])
            self.assertEqual([b["parent"] for b in bones],
                             [None, 0, 1, 2, 2, 4, 5, 0, 7, 8, 2, 10, 11, 0, 13, 14])
            np.testing.assert_allclose([b["head"] for b in bones], [
                (6, -1, 8.9), (6, -1, 9.6), (6, -1, 10.8), (6, -1, 12.3),
                (6.8, -1, 11.8), (8.16, -1, 11.8), (9.36, -1, 11.8),
                (6.44, -1, 8.9), (6.44, -1.1, 6.7), (6.44, -1, 4.55),
                (5.2, -1, 11.8), (3.84, -1, 11.8), (2.64, -1, 11.8),
                (5.56, -1, 8.9), (5.56, -1.1, 6.7), (5.56, -1, 4.55),
            ])
            for bone, tail in [(3, (6, -1, 13.8)), (6, (9.92, -1, 11.8)),
                               (9, (6.44, -1.8, 4.3)), (12, (2.08, -1, 11.8)),
                               (15, (5.56, -1.8, 4.3))]:
                np.testing.assert_allclose(bones[bone]["tail"], tail)
            short = scene.humanoid(Vector((0, 0, 0)), Vector((.5, .5, .5)))
            np.testing.assert_allclose(short[0]["head"], [.25, .25, .245])
            with self.assertRaisesRegex(ValueError, "nonzero height and width"):
                scene.humanoid(Vector((2, 0, 0)), Vector((2, 1, 1)))

        def test_the_template_names_the_bones_that_miss_the_figure(self):
            def figure(turn):
                bpy.ops.wm.read_factory_settings(use_empty=True)
                boxes = [((0, 0, 1), (.2, .1, 1))]
                for x in (1, -1):
                    way = Vector((x * math.cos(turn), 0, -math.sin(turn)))
                    boxes.append((Vector((.15 * x, 0, 1.56)) + way * .4, (.4, .06, .06), turn * x))
                for at, size, *angle in boxes:
                    bpy.ops.mesh.primitive_cube_add(size=2, location=at, rotation=(0, *(angle or [0]), 0), scale=size)
                bpy.context.view_layer.update()
                meshes = list(bpy.context.scene.objects)
                points = np.array([obj.matrix_world @ v.co for obj in meshes for v in obj.data.vertices])
                return scene.off_body(scene.humanoid(Vector(points.min(0)), Vector(points.max(0))), meshes)
            self.assertEqual([n for n in figure(0) if "arm" in n], [])
            self.assertEqual([n for n in figure(math.radians(50)) if "arm" in n or "hand" in n],
                             ["lowerarm.l", "hand.l", "lowerarm.r", "hand.r"])

        def test_segment_weights_and_batch_boundary(self):
            from types import SimpleNamespace
            bones = [SimpleNamespace(head_local=(x, 0, 0), tail_local=(x, 0, 2))
                     for x in (0, 3, 8)]
            points = np.tile([1., 0., 1.], (513, 1))
            points[-2:] = [[3, 0, 2], [2, 0, 3]]
            rows = [list(row) for row in scene.distance_weights(points, bones, 2)]
            self.assertEqual(len(rows), 513)
            self.assertEqual([i for i, _ in rows[0]], [0, 1])
            self.assertEqual([i for i, _ in rows[-1]], [1, 0])
            np.testing.assert_allclose([w for _, w in rows[0]], [.8, .2])
            np.testing.assert_allclose([w for _, w in rows[-2]], [1, 1e-16 / 9])
            np.testing.assert_allclose([w for _, w in rows[-1]], [5 / 7, 2 / 7])

        def test_distance_ignores_a_bone_across_a_gap(self):
            # Two boxes with air between them. The lower side of the upper box is nearest to the lower bone.
            bones = [dict(name="low", head=(-1, 0, .9), tail=(1, 0, .9), parent=None),
                     dict(name="high", head=(0, 0, 3), tail=(0, 0, 3.5), parent=0)]
            rig = scene.armature(bones, 4)
            bpy.ops.mesh.primitive_cube_add(size=2, location=(0, 0, 0))
            low = bpy.context.object
            bpy.ops.mesh.primitive_cube_add(size=2, location=(0, 0, 2.5))
            high = bpy.context.object
            for obj in (low, high):
                obj.data.transform(obj.matrix_world)
                obj.matrix_world.identity()
            scene.select(low, high)
            bpy.ops.object.join()
            bpy.context.view_layer.update()
            self.assertLess((Vector((1, 1, 1.5)) - Vector((1, 0, .9))).length,
                            (Vector((1, 1, 1.5)) - Vector((0, 0, 3))).length)
            scene.bind([low], rig, {"skinning": "distance", "max_influences": 2, "max_fallback_fraction": None})
            for vertex, row in zip(low.data.vertices, scene.read_weights(low, 2)):
                self.assertEqual(row[0][1], "high" if vertex.co.z > 1.2 else "low")
                self.assertGreater(row[0][0], .99)

        def test_partial_heat_stays_only_where_no_proxy_can_be_made(self):
            bones = [dict(name="low", head=(0, 0, -1), tail=(0, 0, 0), parent=None),
                     dict(name="high", head=(0, 0, 0), tail=(0, 0, 1), parent=0)]
            job = {"skinning": "heat", "max_influences": 2, "max_fallback_fraction": None, "proxy_resolution": 32}
            direct = scene.heat

            def partial(obj, rig):
                if obj.name == "Binding proxy":
                    return direct(obj, rig)
                obj.vertex_groups.new(name="high").add([0], 1., "REPLACE")      # a corner at the bottom
            for proxy, expected in ((scene.voxel_proxy, dict(heat=0, proxy=8, distance=0, rigid=0)),
                                    (mock.Mock(side_effect=RuntimeError("no proxy")), dict(heat=1, proxy=0, distance=7, rigid=0))):
                with self.subTest(expected=expected):
                    bpy.ops.wm.read_factory_settings(use_empty=True)
                    rig = scene.armature(bones, 2)
                    bpy.ops.mesh.primitive_cube_add(size=2)
                    box = bpy.context.object
                    self.assertLess(box.data.vertices[0].co.z, 0)
                    with mock.patch.object(scene, "heat", partial), mock.patch.object(scene, "voxel_proxy", proxy):
                        report = scene.bind([box], rig, job)
                    self.assertEqual(report["binding"]["counts"], expected)
                    self.assertEqual(scene.read_weights(box, 1)[0][0][1], "high" if expected["heat"] else "low")

        def test_the_bend_check_reads_the_groups_of_every_mesh(self):
            bpy.ops.wm.read_factory_settings(use_empty=True)
            bones = [dict(name="low", head=(0, 0, -1), tail=(0, 0, 0), parent=None),
                     dict(name="high", head=(0, 0, 0), tail=(0, 0, 1), parent=0)]
            boxes = []
            for x in (0, 5):
                bpy.ops.mesh.primitive_cube_add(size=2, location=(x, 0, 0))
                box = bpy.context.object
                box.data.transform(box.matrix_world)
                box.matrix_world.identity()
                box.vertex_groups.new(name="high").add(range(8), 1, "REPLACE")
                boxes.append(box)
            self.assertEqual(scene.bend_check(boxes, bones)["share"], 0)
            one = boxes[1]
            one.vertex_groups["high"].remove([0])
            one.vertex_groups.new(name="low").add([0], 1, "REPLACE")
            self.assertGreater(scene.bend_check(boxes, bones)["share"], 0)

        def test_bind_distance_and_fixed_part_with_normalized_weights(self):
            bones = [dict(name="left", head=(0, 0, 0), tail=(0, 0, 2), parent=None),
                     dict(name="right", head=(3, 0, 0), tail=(3, 0, 2), parent=0)]
            rig = scene.armature(bones, 3)
            self.assertEqual(rig.data.bones["right"].parent.name, "left")

            def part(name, points):
                mesh = bpy.data.meshes.new(name)
                mesh.from_pydata(points, [], [])
                obj = bpy.data.objects.new(name, mesh)
                bpy.context.collection.objects.link(obj)
                return obj

            body = part("Body", [(1, 0, 1), (2, 0, 1)])
            badge = part("Badge", [(0, 0, 0)])
            report = scene.bind([body, badge], rig, {
                "skinning": "distance", "max_influences": 2,
                "rigid_parts": {"Badge": "right"}, "max_fallback_fraction": 0,
            })
            self.assertEqual(report["binding"], {
                "ok": True, "counts": dict(heat=0, proxy=0, distance=2, rigid=1),
                "fractions": dict(heat=0, proxy=0, distance=2/3, rigid=1/3),
                "fallback_fraction": 0, "max_fallback_fraction": 0,
                "rigid_parts": {"Badge": "right"},
            })
            self.assertEqual(report["vertices"], 3)
            self.assertEqual(report["distance_vertices"], 2)
            self.assertEqual(report["heat_fallback"], 0)
            self.assertEqual(body.parent, rig)
            self.assertEqual(body.modifiers[0].object, rig)
            self.assertAlmostEqual(body.vertex_groups["left"].weight(0), .8)
            self.assertAlmostEqual(body.vertex_groups["left"].weight(1), .2)
            self.assertEqual(scene.read_weights(badge, 1), [[(1., "right")]])

        def test_rig_cli_flattens_nodes_and_exports_fixed_vertex_groups(self):
            import json

            bpy.ops.wm.read_factory_settings(use_empty=True)
            bpy.ops.mesh.primitive_cube_add(size=2, location=(2, 0, 4))
            body = bpy.context.object
            body.name = "Body"
            dest = Path(sys.argv[-1])
            source = dest / "body.glb"
            bpy.ops.export_scene.gltf(filepath=str(source), export_format="GLB")
            bones = [dict(name="root", head=[2, 0, 3], tail=[2, 0, 5], parent=None),
                     dict(name="tip", head=[2, 0, 5], tail=[2, 0, 5.5], parent=0)]
            config = {"input": str(source), "template": bones, "skinning": "rigid",
                      "max_influences": 1, "max_fallback_fraction": 0,
                      "rigid_parts": {"Body": "tip"}}
            (dest / "rig.json").write_text(json.dumps(config))
            scene.main(dest)
            report = json.loads((dest / "skeleton.json").read_text())
            self.assertEqual(report["bones"], bones)
            self.assertEqual(report["binding"]["counts"],
                             {"heat": 0, "proxy": 0, "distance": 0, "rigid": report["vertices"]})
            self.assertEqual(report["binding"]["fractions"], {"heat": 0, "proxy": 0, "distance": 0, "rigid": 1})
            body = bpy.data.objects["Body"]
            self.assertEqual(tuple(body.location), (0., 0., 0.))
            points = np.array([tuple(v.co) for v in body.data.vertices])
            np.testing.assert_allclose(points.min(axis=0), [1, -1, 3], atol=1e-5)
            np.testing.assert_allclose(points.max(axis=0), [3, 1, 5], atol=1e-5)
            self.assertEqual(scene.read_weights(body, 1), [[(1., "tip")]] * len(points))
            self.assertGreater((dest / "rigged.glb").stat().st_size, 20)

            config["rigid_parts"] = {"Missing": "unknown"}
            (dest / "rig.json").write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, "Unknown rigid_parts.*Missing.*unknown"):
                scene.main(dest)

        def test_loose_pieces_on_the_head_follow_no_arm(self):
            def shell(name, points, faces):
                mesh = bpy.data.meshes.new(name)
                mesh.from_pydata(points, [], faces)
                obj = bpy.data.objects.new(name, mesh)
                bpy.context.collection.objects.link(obj)
                return obj

            def box(name, lo, hi):
                x, y, z = zip(lo, hi)
                return shell(name, [(a, b, c) for a in x for b in y for c in z],
                             [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)])

            def ring(name, radius, low, high):
                turns = [i * math.tau / 16 for i in range(16)]
                points = [(radius * math.cos(a), radius * math.sin(a), z) for z in (low, high) for a in turns]
                return shell(name, points, [(i, (i + 1) % 16, 16 + (i + 1) % 16, 16 + i) for i in range(16)])

            def bound(rule):
                bpy.ops.wm.read_factory_settings(use_empty=True)
                # Two metres high: shoulders at 1.56 and x 0.2, skull joint at 1.66.
                bones = scene.humanoid(Vector((-1, -.1, 0)), Vector((1, .1, 2)))
                parts = [box("Lock", (.09, .05, 1.58), (.12, .07, 1.8)), box("Hat", (-.15, -.15, 1.85), (.15, .15, 2)),
                         box("Long hair", (-.1, .08, 1.2), (.1, .1, 1.9)), ring("Collar", .09, 1.58, 1.7),
                         ring("Hood", .16, 1.5, 1.95), box("Shoulder plate", (.18, -.08, 1.58), (.4, .08, 1.7)),
                         box("Body", (-1, -.1, 0), (1, .1, 1.6))]
                rig = scene.armature(bones, 2)
                job = dict(skinning="distance", max_influences=4, proxy_resolution=32, max_fallback_fraction=None)
                with mock.patch.object(scene, "free_of_arms", scene.free_of_arms if rule else lambda *_: None):
                    report = scene.bind(parts, rig, job)["binding"]
                rows = {o.name: [{o.vertex_groups[g.group].name: round(g.weight, 5) for g in v.groups if g.weight > 0}
                                 for v in o.data.vertices] for o in parts}
                return report, rows

            before, old = bound(False)
            after, new = bound(True)
            self.assertNotIn("free_of_arms", before)
            self.assertEqual(after["free_of_arms"]["pieces"], 2)
            for name in ("Lock", "Hat"):
                self.assertTrue(any("arm" in bone or "hand" in bone for row in old[name] for bone in row), name)
                for row in new[name]:
                    self.assertFalse([bone for bone in row if "arm" in bone or "hand" in bone], name)
                    self.assertAlmostEqual(sum(row.values()), 1, 4)
            for name in ("Long hair", "Collar", "Hood", "Shoulder plate", "Body"):
                self.assertEqual(new[name], old[name], name)

        def test_figures_without_two_arms_keep_their_weights(self):
            bpy.ops.wm.read_factory_settings(use_empty=True)
            rig = scene.armature([dict(name="root", head=(0, 0, 0), tail=(0, 0, 1), parent=None),
                                  dict(name="head", head=(0, 0, 1), tail=(0, 0, 2), parent=0)], 2)
            self.assertIsNone(scene.free_of_arms([], list(rig.data.bones)))

        def test_quantized_leaf_gets_a_nonzero_length(self):
            bones = [dict(name="root", head=(0, 0, 0), tail=(0, 0, 1), parent=None),
                     dict(name="tip", head=(0, 0, 1), tail=(0, 0, 1), parent=0)]
            rig = scene.armature(bones, 5)
            self.assertAlmostEqual(rig.data.bones["tip"].length, .05, places=6)

        def test_island_skinning_weights_every_vertex_of_each_component(self):
            bpy.ops.wm.read_factory_settings(use_empty=True)
            mesh = bpy.data.meshes.new("Two islands")
            mesh.from_pydata([(1, 0, 0), (1, 1, 0), (1, 0, 1), (7, 0, 0), (7, 1, 0), (7, 0, 1)],
                             [], [(0, 1, 2), (3, 4, 5)])
            body = bpy.data.objects.new("Panel", mesh)
            bpy.context.collection.objects.link(body)
            islands = list(scene.islands(mesh))
            self.assertEqual([ids for ids, _ in islands], [[0, 1, 2], [3, 4, 5]])
            np.testing.assert_allclose([center for _, center in islands], [(1, .5, .5), (7, .5, .5)])
            bones = [dict(name="left", head=(0, 0, 0), tail=(0, 0, 2), parent=None),
                     dict(name="right", head=(8, 0, 0), tail=(8, 0, 2), parent=0)]
            rig = scene.armature(bones, 8)
            report = scene.bind([body], rig, {"skinning": "island", "max_influences": 4,
                                             "max_fallback_fraction": None})
            self.assertEqual(report["binding"]["counts"], dict(heat=0, proxy=0, distance=0, rigid=6))
            self.assertEqual(scene.read_weights(body, 4), [[(1., "left")]] * 3 + [[(1., "right")]] * 3)

        def test_voxel_proxy_is_closed_and_transfer_fills_only_missing_rows(self):
            import bmesh

            bpy.ops.wm.read_factory_settings(use_empty=True)
            bpy.ops.mesh.primitive_cube_add(size=2, location=(1, 2, 3))
            source = bpy.context.object
            bpy.ops.object.transform_apply(location=True, rotation=False, scale=False)
            surface = bpy.data.meshes.new("Remeshed")
            proxy = bpy.data.objects.new("Remeshed", surface)
            bpy.context.collection.objects.link(proxy)
            scene.voxel_proxy(proxy, [source], 20)
            self.assertAlmostEqual(surface.remesh_voxel_size, .1)
            self.assertGreater(len(surface.polygons), 6)
            np.testing.assert_allclose(np.array([tuple(v.co) for v in surface.vertices]).mean(axis=0),
                                       [1, 2, 3], atol=.04)
            bm = bmesh.new()
            try:
                bm.from_mesh(surface)
                self.assertTrue(all(e.is_manifold and e.is_contiguous for e in bm.edges))
            finally:
                bm.free()

            group = proxy.vertex_groups.new(name="proxy")
            group.add(list(range(len(surface.vertices))), .625, "REPLACE")
            source.vertex_groups.new(name="discard").add([0], .8, "REPLACE")
            weights = [[(.25, "preserve")]] + [[] for _ in source.data.vertices[1:]]
            scene.transfer(proxy, source, weights, 1)
            self.assertEqual(weights[0], [(.25, "preserve")])
            self.assertNotIn("discard", source.vertex_groups)
            for row in weights[1:]:
                self.assertEqual(len(row), 1)
                weight, name = row[0]
                self.assertEqual(name, "proxy")
                self.assertAlmostEqual(weight, .625)

        def test_heat_and_proxy_failure_fall_back_with_a_rejected_report(self):
            from unittest.mock import patch

            for mode in ("heat", "proxy"):
                with self.subTest(mode=mode):
                    bpy.ops.wm.read_factory_settings(use_empty=True)
                    bpy.ops.mesh.primitive_cube_add(size=2)
                    body = bpy.context.object
                    rig = scene.armature([dict(name="root", head=(0, 0, -1),
                                               tail=(0, 0, 1), parent=None)], 2)
                    config = {"skinning": mode, "proxy_resolution": 23, "max_influences": 2,
                              "max_fallback_fraction": .5}

                    def voxel(proxy, meshes, resolution):
                        self.assertEqual(proxy.name, "Binding proxy")
                        self.assertEqual(proxy.data.name, "Binding proxy")
                        self.assertEqual(list(meshes), [body])
                        self.assertEqual(resolution, 23)
                        raise RuntimeError("Proxy remesh failed")

                    with (patch.object(scene, "heat", side_effect=RuntimeError("Heat binding failed")),
                          patch.object(scene, "voxel_proxy", side_effect=voxel)):
                        result = scene.bind([body], rig, config)
                    self.assertEqual(result, {
                        "binding": {"ok": False, "counts": dict(heat=0, proxy=0, distance=8, rigid=0),
                                    "fractions": dict(heat=0, proxy=0, distance=1., rigid=0),
                                    "fallback_fraction": 1., "max_fallback_fraction": .5},
                        "vertices": 8, "distance_vertices": 8, "heat_fallback": 8,
                        "proxy": {"resolution": 23, "watertight": False},
                        "issues": (["Heat binding failed"] if mode == "heat" else []) + ["Proxy remesh failed"],
                    })
                    self.assertEqual(scene.read_weights(body, 2), [[(1., "root")]] * 8)
                    self.assertNotIn("Binding proxy", bpy.data.objects)
                    self.assertNotIn("Binding proxy", bpy.data.meshes)

    check_in_blender(RigChecks)
