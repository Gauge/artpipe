"""Check bone mapping and resampling on two small Blender armatures."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blender_scene_checks import check_in_blender, run_checks


class RetargetSceneTests(unittest.TestCase):
    def test_scene(self):
        run_checks(__file__)


if __name__ == "__main__":
    import math

    import bpy
    from mathutils import Quaternion, Vector
    import numpy as np

    import retarget_scene as scene
    from rig_scene import armature

    def skeleton(*names):
        return armature([
            dict(name=name, head=(0, i, 0), tail=(0, i + 1, 0), parent=i - 1 if i else None)
            for i, name in enumerate(names)
        ], 6)

    class MotionChecks(unittest.TestCase):
        def test_manual_arm_map_uses_target_roles_for_unknown_source_names(self):
            source = self.figure(90)
            target = self.figure(35, reset=False)
            pairs = {}
            for alias, role in zip("abc", ("upperarm.R", "lowerarm.R", "hand.R")):
                source.data.bones[role].name = alias
                pairs[alias] = role
            for frame in (1, 2):
                source.pose.bones["b"].keyframe_insert("rotation_quaternion", frame=frame)
            job = dict(reference_pose="rest", arms="clip", scale=1, root_motion=False, loop=False, fps=24)
            observed = []
            root, back, poses = scene.samples(source, target, pairs, job, observed)
            scene.bake(target, root, back, poses, 24)
            bones = target.pose.bones
            direction = bones["hand.R"].head - bones["lowerarm.R"].head
            self.assertGreater(direction.normalized().dot(Vector((-1, 0, 0))), .999)
            self.assertIn("lowerarmr", observed[0])

        def test_name_normalisation_and_manual_mapping_priority(self):
            self.assertEqual([scene.canonical(name) for name in
                              ("src:mixamorigLeftForeArm", "DEF-thigh.R", "spine02", "ToeBase_left", "pelvis")],
                             ["lowerarml", "upperlegr", "chest", "toesl", "hips"])
            source = skeleton("pelvis", "upperarm.L")
            target = skeleton("hips", "upperarm.L", "manual")
            self.assertEqual(scene.mapping(source, target, {"auto_map": True, "bone_map": {"upperarm.L": "manual"}}),
                             {"pelvis": "hips", "upperarm.L": "manual"})
            with self.assertRaisesRegex(ValueError, "Unknown source or target"):
                scene.mapping(source, target, {"auto_map": False, "bone_map": {"missing": "hips"}})

        def test_unnamed_biped_inference_finds_limb_sides_and_skips_clavicle(self):
            joints = [
                ((0, 0, 2), None), ((0, 0, 3), 0), ((0, 0, 4), 1), ((0, 0, 6), 2),
                ((.5, 0, 4), 2), ((1, 0, 4), 4), ((2, 0, 4), 5), ((3, 0, 4), 6),
                ((-1, 0, 4), 2), ((-2, 0, 4), 8), ((-3, 0, 4), 9),
                ((.5, 0, 1.9), 0), ((.5, 0, 1), 11), ((.5, 0, .2), 12),
                ((-.5, 0, 1.9), 0), ((-.5, 0, 1), 14), ((-.5, 0, .2), 15),
            ]
            rig = armature([{"name": f"bone_{i}", "head": (x, y, z), "tail": (x, y, z + .2),
                             "parent": parent}
                            for i, ((x, y, z), parent) in enumerate(joints)], 6)
            expected = {0: "hips", 1: "spine", 2: "chest", 3: "head",
                        5: "upperarml", 6: "lowerarml", 7: "handl",
                        8: "upperarmr", 9: "lowerarmr", 10: "handr",
                        11: "upperlegl", 12: "lowerlegl", 13: "footl",
                        14: "upperlegr", 15: "lowerlegr", 16: "footr"}
            self.assertEqual(scene.infer_biped(rig), {f"bone_{i}": role for i, role in expected.items()})
            source = skeleton("pelvis", "leftarm", "rightshin")
            self.assertEqual(scene.mapping(source, rig, {"auto_map": True}),
                             {"pelvis": "bone_0", "leftarm": "bone_5", "rightshin": "bone_15"})

        def test_a_smaller_stride_swings_the_legs_less_and_keeps_a_foot_on_the_ground(self):
            rig = armature([dict(name=n, head=h, tail=t, parent=p) for n, h, t, p in (
                ("hips", (0, 0, 2), (0, 0, 2.3), None), ("upperleg.L", (.2, 0, 2), (.2, 0, 1), 0),
                ("lowerleg.L", (.2, 0, 1), (.2, 0, .1), 1), ("foot.L", (.2, 0, .1), (.2, -.3, 0), 2),
                ("upperleg.R", (-.2, 0, 2), (-.2, 0, 1), 0), ("lowerleg.R", (-.2, 0, 1), (-.2, 0, .1), 4),
                ("foot.R", (-.2, 0, .1), (-.2, -.3, 0), 5))], 6)
            pairs = {b.name: b.name for b in rig.data.bones}
            poses = []
            for angle in (80, 0, -80):
                turns = {n: Quaternion() for n in pairs}
                turns["upperleg.L"] = Quaternion((1, 0, 0), math.radians(angle))
                turns["upperleg.R"] = Quaternion((1, 0, 0), math.radians(-angle / 2))
                poses.append((turns, Vector((0, .4, .5))))
            scene.stride(pairs, poses, .4)
            self.assertAlmostEqual(math.degrees(poses[0][0]["upperleg.L"].angle), 32, places=3)
            self.assertAlmostEqual(poses[0][1].y, .16)
            to_local = rig.data.bones["hips"].matrix_local.to_3x3().inverted()
            scene.grounded(rig, pairs, "hips", to_local, poses)
            for turns, motion in poses:
                for name, q in turns.items():
                    rig.pose.bones[name].rotation_quaternion = q
                rig.pose.bones["hips"].location = to_local @ motion
                bpy.context.view_layer.update()
                low = min(p.z for n in ("foot.L", "foot.R") for p in (rig.pose.bones[n].head, rig.pose.bones[n].tail))
                self.assertAlmostEqual(low, 0, places=4)

        def test_the_sole_stands_on_the_ground_and_not_the_bone_in_the_foot(self):
            bpy.ops.wm.read_factory_settings(use_empty=True)
            rig = armature([dict(name="hips", head=(0, 0, 2), tail=(0, 0, 2.3), parent=None),
                            dict(name="lowerleg.L", head=(0, 0, 1), tail=(0, 0, .3), parent=0),
                            dict(name="foot.L", head=(0, 0, .3), tail=(0, -.3, .2), parent=1)], 6)
            mesh = bpy.data.meshes.new("boot")
            corners = [(x, y, z) for x in (-.1, .1) for y in (-.5, .3) for z in (0, .3)]
            mesh.from_pydata(corners, [], [(0, 1, 3, 2), (4, 6, 7, 5), (0, 2, 6, 4), (1, 5, 7, 3)])
            boot = bpy.data.objects.new("boot", mesh)
            bpy.context.collection.objects.link(boot)
            boot.vertex_groups.new(name="foot.L").add(range(8), 1, "REPLACE")
            boot.modifiers.new("Skin", "ARMATURE").object = rig
            pairs = {b.name: b.name for b in rig.data.bones}
            poses = [({"lowerleg.L": Quaternion((1, 0, 0), math.radians(a))}, Vector()) for a in (40, 0, -40)]
            to_local = rig.data.bones["hips"].matrix_local.to_3x3().inverted()
            scene.grounded(rig, pairs, "hips", to_local, poses)
            for turns, motion in poses:
                rig.pose.bones["lowerleg.L"].rotation_quaternion = turns["lowerleg.L"]
                rig.pose.bones["hips"].location = to_local @ motion
                bpy.context.view_layer.update()
                skin = boot.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
                self.assertAlmostEqual(min((boot.matrix_world @ v.co).z for v in skin.vertices), 0, places=4)

        def test_limb_warnings_distinguish_frozen_and_misdirected_limbs_from_deliberate_edits(self):
            x, y = Vector((1, 0, 0)), Vector((0, 1, 0))
            source = [dict(upperarmr=v, lowerarml=x, upperlegr=x) for v in (x, y, x)]
            result = [dict(upperarmr=x, lowerarml=y, upperlegr=y)] * 3
            job = dict(reference_pose="rest", arms="clip")
            self.assertEqual(scene.limb_warnings(source, source, job), [])
            notes = scene.limb_warnings(source, result, job)
            self.assertEqual(len(notes), 3)
            self.assertTrue(any("Right upper arm stays still" in n for n in notes))
            self.assertTrue(any("Left forearm points 90" in n for n in notes))
            self.assertEqual(scene.limb_warnings(source, result, dict(job, stride=.35), hanging="lr"), [])

        def test_a_single_prop_socket_is_not_a_palm_direction(self):
            rig = skeleton("hand.L", "handslot.L")
            self.assertEqual(scene.directions(rig, {"handl": "hand.L"}, rest=True), {})

        def test_mapped_fingers_inherit_the_palm_swing_and_keep_their_curl(self):
            def hand(axis):
                return armature([dict(name=name, head=axis * i, tail=axis * (i + 1), parent=parent)
                                 for name, i, parent in (("LeftArm", 0, None), ("LeftForeArm", 1, 0),
                                                         ("LeftHand", 2, 1), ("LeftHandIndex1", 3, 2),
                                                         ("LeftHandIndex2", 4, 3), ("LeftHandIndex3", 5, 4),
                                                         ("LeftHandMiddle1", 3, 2))], 6)

            bpy.ops.wm.read_factory_settings(use_empty=True)
            source, target = hand(Vector((1, 0, 0))), hand(Vector((0, 0, -1)))
            pairs = {b.name: b.name for b in source.data.bones}
            finger = source.pose.bones["LeftHandIndex1"]
            basis = finger.bone.matrix_local.to_quaternion()
            for frame, angle in ((1, 0), (2, .6), (3, 0)):
                finger.rotation_quaternion = basis.inverted() @ Quaternion((0, 1, 0), angle) @ basis
                finger.keyframe_insert("rotation_quaternion", frame=frame)
            job = dict(reference_pose="rest", arms="clip", scale=1, root_motion=False, loop=False, fps=24)
            observed = []
            root, back, poses = scene.samples(source, target, pairs, job, observed)
            scene.bake(target, root, back, poses, 24)
            bones = target.pose.bones
            actual = []
            for frame, angle in enumerate((0, .6, 0)):
                bpy.context.scene.frame_set(frame)
                expected = Vector((math.cos(angle), 0, -math.sin(angle)))
                for joint in ("LeftHandIndex1", "LeftHandIndex2"):
                    direction = bones[joint].children[0].head - bones[joint].head
                    self.assertGreater(direction.normalized().dot(expected), .999)
                actual.append(scene.directions(target, {scene.canonical(k): v for k, v in pairs.items()}))
            self.assertEqual(scene.limb_warnings(observed, actual, job), [])
            for frame in actual:
                frame["handl"] = Vector((0, 1, 0))
            self.assertTrue(any("finger" in w for w in scene.limb_warnings(observed, actual, job)))

        def test_clip_matches_moving_forearm_across_different_bind_poses(self):
            source = self.figure(90)
            target = self.figure(35, reset=False)
            pairs = {b.name: b.name for b in source.data.bones}
            elbow = source.pose.bones["lowerarm.R"]
            basis = elbow.bone.matrix_local.to_quaternion()
            for frame, angle in ((1, 0), (2, math.pi / 2), (3, 0)):
                elbow.rotation_quaternion = basis.inverted() @ Quaternion((0, 1, 0), angle) @ basis
                elbow.keyframe_insert("rotation_quaternion", frame=frame)
            job = dict(reference_pose="rest", arms="clip", scale=1, root_motion=False, loop=False, fps=24)
            root, back, poses = scene.samples(source, target, pairs, job)
            scene.bake(target, root, back, poses, 24)
            for frame, expected in enumerate(((-1, 0, 0), (0, 0, 1), (-1, 0, 0))):
                bpy.context.scene.frame_set(frame)
                bones = target.pose.bones
                direction = bones["hand.R"].head - bones["lowerarm.R"].head
                self.assertGreater(direction.normalized().dot(Vector(expected)), .999)

        def figure(self, degrees, waist=.17, reset=True):
            """A biped whose arms rest `degrees` from the body, with a box for the trunk and one for each limb of the arms."""
            if reset:
                bpy.ops.wm.read_factory_settings(use_empty=True)
            specs, boxes = [dict(name="hips", head=(0, 0, 1), tail=(0, 0, 1.5), parent=None)], []
            for side, x in (("L", 1), ("R", -1)):
                specs.append(dict(name="upperleg." + side, head=(.1 * x, 0, 1), tail=(.1 * x, 0, .1), parent=0))
                way = Vector((x * math.sin(math.radians(degrees)), 0, -math.cos(math.radians(degrees))))
                at, parent = Vector((.2 * x, 0, 1.45)), 0
                for role, length in (("upperarm", .28), ("lowerarm", .25), ("hand", .15)):
                    specs.append(dict(name=f"{role}.{side}", head=at, tail=at + way * length, parent=parent))
                    parent = len(specs) - 1
                    boxes.append((f"{role}.{side}", at, at + way * length, .035))
                    at = at + way * length
            rig = armature(specs, 6)
            for name, a, b, half in (*boxes, ("hips", Vector((0, 0, .7)), Vector((0, 0, 1.4)), waist)):
                across = Vector((0, 1, 0)).cross(b - a).normalized() * half
                deep = Vector((0, min(half, .1), 0))
                corners = [p + across * i + deep * j for p in (a, b) for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
                mesh = bpy.data.meshes.new(name)
                mesh.from_pydata(corners, [], [(0, 1, 2, 3), (4, 5, 6, 7), *((i, (i + 1) % 4, (i + 1) % 4 + 4, i + 4) for i in range(4))])
                obj = bpy.data.objects.new(name, mesh)
                bpy.context.collection.objects.link(obj)
                obj.vertex_groups.new(name=name).add(range(8), 1, "REPLACE")
                obj.modifiers.new("Skin", "ARMATURE").object = rig
            bpy.context.view_layer.update()
            return rig

        def wide_clip(self, rig):
            """Arms held 60 degrees off the body, 30 behind it, swinging 20 to each side against each other."""
            poses = []
            for swing in (20, 0, -20):
                turns = {b.name: Quaternion() for b in rig.data.bones}
                for side, x in (("L", 1), ("R", -1)):
                    rest = rig.data.bones["upperarm." + side].matrix_local.to_quaternion()
                    turn = Quaternion((1, 0, 0), math.radians(30 + swing * x)) @ Quaternion((0, 1, 0), math.radians(30 * x))
                    turns["upperarm." + side] = rest.inverted() @ turn @ rest
                poses.append((turns, Vector()))
            return poses

        def test_arms_hang_from_every_rest_pose_and_swing_as_the_clip_does(self):
            straight = {side: (Vector((x, 0, 0)),) * 2 for side, x in (("l", 1), ("r", -1))}
            for degrees in (90, 45, 8):
                with self.subTest(rest=degrees):
                    rig = self.figure(degrees)
                    pairs, poses = {b.name: b.name for b in rig.data.bones}, self.wide_clip(rig)
                    stand = scene.hang(rig, pairs, poses, straight, Vector((0, -1, 0)))
                    self.assertEqual(stand.keys(), {"l", "r"})
                    self.assertTrue(all(scene.NEAR <= v < 25 for v in stand.values()), stand)
                    forward = {"L": [], "R": []}
                    for turns, _ in poses:
                        for name, q in turns.items():
                            rig.pose.bones[name].rotation_quaternion = q
                        bpy.context.view_layer.update()
                        for side, x in (("L", 1), ("R", -1)):
                            bones = [rig.pose.bones[f"{role}.{side}"] for role in ("upperarm", "lowerarm", "hand")]
                            upper, lower = bones[1].head - bones[0].head, bones[2].head - bones[1].head
                            self.assertLess(math.degrees(math.atan2(upper.x * x, -upper.z)), 25)
                            self.assertTrue(5 < math.degrees(upper.angle(lower)) < 30)
                            self.assertLess(lower.y, upper.y)                       # the elbow bends forwards
                            self.assertGreater(min(b.tail.x * x for b in bones), .17 + .03)     # beside the trunk
                            forward[side].append(math.degrees(math.atan2(-upper.y, -upper.z)))
                    for side, order in (("L", 1), ("R", -1)):
                        swing = [v * order for v in forward[side]]
                        self.assertTrue(swing[0] < -5 < swing[1] < 5 < swing[2] or swing[0] > 5 > swing[1] > -5 > swing[2], swing)
                    self.assertLess(forward["L"][0] * forward["R"][0], 0)

        def test_arms_of_the_clip_stay_where_none_can_hang(self):
            rig = self.figure(90, waist=.75)
            pairs, poses = {b.name: b.name for b in rig.data.bones}, self.wide_clip(rig)
            before = [{k: q.copy() for k, q in turns.items()} for turns, _ in poses]
            straight = {side: (Vector((x, 0, 0)),) * 2 for side, x in (("l", 1), ("r", -1))}
            self.assertEqual(scene.hang(rig, pairs, poses, straight, Vector((0, -1, 0))), {})
            self.assertEqual([turns for turns, _ in poses], before)

        def test_arms_that_cannot_hang_point_as_in_the_clip_and_nothing_else_moves(self):
            source = self.figure(90)
            target = self.figure(35, waist=.75, reset=False)
            pairs = {b.name: b.name for b in source.data.bones}
            for name, axis, angle in (("upperarm.L", (0, 1, 0), .5), ("lowerarm.R", (0, 0, 1), .7), ("upperleg.L", (1, 0, 0), .6)):
                bone = source.pose.bones[name]
                basis = bone.bone.matrix_local.to_quaternion()
                for frame, turn in ((1, 0), (3, angle), (5, 0)):
                    bone.rotation_quaternion = basis.inverted() @ Quaternion(axis, turn) @ basis
                    bone.keyframe_insert("rotation_quaternion", frame=frame)
            job = dict(reference_pose="rest", arms="hang", scale=1, root_motion=True, loop=True, fps=24)
            observed = []
            root, back, poses = scene.samples(source, target, pairs, job, observed)
            before = [({k: q.copy() for k, q in turns.items()}, motion.copy()) for turns, motion in poses]
            clip = scene.samples(source, target, pairs, {**job, "arms": "clip"})[2]
            scene.arms_as_in_clip(target, pairs, poses, clip)
            for (turns, motion), (old, place), (wanted, _) in zip(poses, before, clip):
                self.assertEqual(motion, place)
                for name, q in turns.items():
                    self.assertEqual(q, wanted[name] if "arm" in name or "hand" in name else old[name])
            scene.bake(target, root, back, poses, 24)
            names = {scene.canonical(b): b for b in pairs}
            actual = []
            for i in range(len(poses)):
                bpy.context.scene.frame_set(i)
                actual.append(scene.directions(target, names))
            self.assertEqual(scene.limb_warnings(observed, actual, job), [])
            for want, got in zip(observed, actual):
                for role in ("upperarml", "upperarmr", "lowerarml", "lowerarmr"):
                    self.assertGreater(want[role].dot(got[role]), .999)

        def test_resampling_scales_translation_and_closes_loop(self):
            source = skeleton("pelvis")
            target = skeleton("hips")
            animated = source.pose.bones["pelvis"]
            animated.rotation_mode = "QUATERNION"
            for frame, pos, angle in ((1, (0, 0, 0), 0), (3, (2, 3, 4), math.pi / 2)):
                animated.location = pos
                animated.rotation_quaternion = Quaternion((0, 0, 1), angle)
                animated.keyframe_insert("location", frame=frame)
                animated.keyframe_insert("rotation_quaternion", frame=frame)
            sc = bpy.context.scene
            sc.render.fps = 2
            sc.render.fps_base = 1.
            options = dict(fps=4, scale=.5, reference_pose="rest", root_motion=False, loop=False)
            root, back, poses = scene.samples(source, target, {"pelvis": "hips"}, options)
            self.assertEqual((root, len(poses)), ("hips", 5))
            np.testing.assert_allclose(poses[0][1], [0, 0, 0], atol=1e-5)
            np.testing.assert_allclose(poses[-1][1], [0, 0, 2], atol=1e-5)
            self.assertAlmostEqual(poses[-1][0]["hips"].angle, math.pi / 2, places=5)
            low = scene.samples(source, target, {"pelvis": "hips"}, dict(options, rest_height=1))[2]
            np.testing.assert_allclose((low[0][1], low[-1][1]), [[0, 0, -.5], [0, 0, 1.5]], atol=1e-5)
            _, _, looping = scene.samples(source, target, {"pelvis": "hips"}, dict(options, root_motion=True, loop=True))
            self.assertAlmostEqual(looping[-1][0]["hips"].angle, 0, places=5)
            np.testing.assert_allclose(looping[-1][1], [1, 1.5, 0], atol=1e-5)
            scene.bake(target, root, back, poses, 4)
            self.assertEqual((sc.render.fps, sc.frame_start, sc.frame_end), (4, 0, 4))
            sc.frame_set(4)
            np.testing.assert_allclose(target.pose.bones[root].location, [0, 0, 2], atol=1e-5)
            with self.assertRaisesRegex(ValueError, "Trim exceeds"):
                scene.samples(source, target, {"pelvis": "hips"}, dict(options, trim=[0, 20]))

    check_in_blender(MotionChecks)
