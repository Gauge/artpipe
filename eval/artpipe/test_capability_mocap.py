import copy
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import registry
from capabilities.mocap import retarget, run, tracking


class MocapTests(unittest.TestCase):
    def test_no_late_settle(self):
        import numpy as np

        for count in (3, 9, 33):
            frames = [dict(confidence=1, xyz=[[x, 0, 0]]) for x in range(count)]
            np.testing.assert_allclose(tracking.interpolate(frames, .5, .6)[:, 0, 0], range(count), atol=1e-12)
            frames[count//2]["xyz"][0][1] = 1.
            values = tracking.interpolate(frames, .5, .6)[:, 0, 1]
            self.assertLess(values.max(), 1.)
            self.assertEqual(values.argmax(), count//2)
            np.testing.assert_allclose(values, values[::-1], atol=1e-12)

    def test_contact_jitter_and_gap(self):
        step = registry.normalize(dict(kind="mocap"))
        with self.assertRaisesRegex(ValueError, "unique"):
            registry.validate(dict(step, mapping={"hips": "spine"}))
        frames = [dict(confidence=c, xyz=[[x, 0, 0]]) for x, c in [(0, 1), (7, 0), (2, 1)]]
        self.assertEqual(tracking.interpolate(frames, .5, 0)[1, 0, 0], 1)
        self.assertTrue(frames[1]["interpolated"])
        positions = [{"foot.l": [x, 0, 0], "foot.r": [0, .4, 0]} for x in (0, .08, 0)]
        qa = retarget.diagnose(step, positions)
        self.assertEqual({w["kind"] for w in qa["warnings"]}, {"foot_skate", "jitter"})
        self.assertEqual(qa["contact_pairs"], 2)

        # The second-difference gate still flags a fast smooth arc. The fourth-difference
        # residual is extra information that separates oscillation from acceleration.
        smooth = [{"foot.l": [0, 0, 0], "foot.r": [0, 0.4, 0], "hand.l": [0, 0.04 * (t ** 2), 0]} for t in range(8)]
        qa = retarget.diagnose(step, smooth)
        self.assertTrue(any(w["kind"] == "jitter" for w in qa["warnings"]))
        self.assertLess(qa["max_high_frequency_m"], 1e-9)
        jittery = [dict(p, **{"hand.l": [0, 0.04 * (t ** 2) + (0.04 if t % 2 else -0.04), 0]}) for t, p in enumerate(smooth)]
        self.assertGreater(retarget.diagnose(step, jittery)["max_high_frequency_m"], 0.1)


class RetargetTests(unittest.TestCase):
    def setUp(self):
        self.nodes = []
        self.roles = {}

        def node(name, translation, parent=None, **extra):
            index = len(self.nodes)
            self.nodes.append(dict(name=name, translation=translation, **extra))
            if parent is not None:
                self.nodes[parent].setdefault("children", []).append(index)
            if name in retarget.ROLES:
                self.roles[name] = index
            return index

        root = node("carrier", [10, -1, 2], rotation=[0, 0, math.sqrt(.5), math.sqrt(.5)], scale=[.5]*3)
        hips = node("hips", [2, 0, 0], root)
        spine = node("spine", [0, 4, 0], hips)
        larm = node("upperarm.l", [2, 1, 0], spine)
        bridge = node("arm_twist", [.5, 0, 0], larm)
        lower = node("lowerarm.l", [1.5, 0, 0], bridge)
        node("hand.l", [1, 0, 0], lower)
        rarm = node("upperarm.r", [-2, 1, 0], spine)
        lower = node("lowerarm.r", [-3, 0, 0], rarm)
        node("hand.r", [-1.5, 0, 0], lower)
        lleg = node("upperleg.l", [1, -1, 0], hips)
        lower = node("lowerleg.l", [0, -4, 0], lleg)
        node("foot.l", [0, -3, 0], lower)
        rleg = node("upperleg.r", [-1, -1, 0], hips)
        lower = node("lowerleg.r", [0, -5, 0], rleg)
        node("foot.r", [0, -2, 0], lower)
        self.doc = dict(nodes=self.nodes, skins=[dict(joints=list(self.roles.values()))])
        self.pose = np.zeros((33, 3))
        for i, xyz in {
            11: [2, 1, 6], 12: [-2, 3, 6], 13: [3, 1, 6], 14: [-2, 7, 6],
            15: [3, 1, 8], 16: [-3, 7, 6], 23: [1, 2, 3], 24: [-1, 2, 1],
            25: [1, 2, 1], 26: [-1, -2, 1], 27: [3, 2, 1], 28: [-1, -2, 5],
        }.items():
            self.pose[i] = xyz

    def test_legs_below_the_picture_keep_their_rest_pose(self):
        from capabilities.mocap import tracking

        def frame(shoulders, hips, ankles):
            uv = np.full((33, 2), .5)
            uv[11:13, 1], uv[23:25, 1], uv[27:29, 1] = shoulders, hips, ankles
            return {"uv": uv.tolist()}

        for unseen, *body in ((True, .37, .72, .45),    # cut below the hips, legs invented beside the chest
                              (False, .2, .5, .9), (False, .37, .72, 1.3),
                              (False, .2, .5, .3), (False, .8, .85, .6)):   # high kick, lying with the legs up
            with self.subTest(body=body):
                self.assertIs(tracking.legs_unseen([frame(*body)]*3), unseen)
        still = [r for r in retarget.LIMBS if "leg" in r]
        moving, _ = retarget.solve(self.doc, self.roles, [self.pose])
        tracks, frames = retarget.solve(self.doc, self.roles, [self.pose], still)
        self.assertEqual(set(moving) - set(tracks), {self.roles[r] for r in still})
        self.assertIn("foot.l", frames[0])

    def test_binding_resolves_skin_names_and_reports_sorted_ambiguities(self):
        shoulder = self.roles["upperarm.r"]
        self.nodes[shoulder]["name"] = "clavicle_right"
        mapping = {"upperarm.r": "clavicle_right"}
        self.assertEqual(retarget.bind(self.doc, mapping), self.roles)
        self.nodes.append(dict(name="clavicle_right"))
        self.doc["skins"].append(dict(joints=[len(self.nodes)-1, shoulder]))
        self.nodes[self.roles["foot.l"]]["name"] = "not_a_role"
        with self.assertRaises(ValueError) as raised:
            retarget.bind(self.doc, mapping)
        self.assertEqual(str(raised.exception), "Map missing or ambiguous rig joints: ['foot.l', 'upperarm.r']")

    def test_retarget_tracks_local_quaternions_and_world_lengths_under_parent_scale(self):
        tracks, frames = retarget.solve(self.doc, self.roles, [self.pose, self.pose.copy()])
        self.assertEqual(set(tracks), {self.roles[role] for role in retarget.LIMBS})
        self.assertEqual(len(frames), 2)
        expected = {
            "hips": [10, 0, 2], "spine": [10, 0, 4],
            "upperarm.l": [10, 1, 4.5], "lowerarm.l": [11, 1, 4.5], "hand.l": [11, 1, 5],
            "upperarm.r": [10, -1, 4.5], "lowerarm.r": [10, .5, 4.5], "hand.r": [9.25, .5, 4.5],
            "upperleg.l": [10, .5, 1.5], "lowerleg.l": [10, .5, -.5], "foot.l": [11.5, .5, -.5],
            "upperleg.r": [10, -.5, 1.5], "lowerleg.r": [10, -3, 1.5], "foot.r": [10, -3, 2.5],
        }
        for frame in frames:
            self.assertEqual(set(frame), set(expected))
            for role, target in expected.items():
                np.testing.assert_allclose(frame[role], target, atol=1e-12, err_msg=role)
        np.testing.assert_allclose(tracks[self.roles["hips"]], [[math.sqrt(.5), 0, 0, math.sqrt(.5)]]*2, atol=1e-12)
        for values in tracks.values():
            np.testing.assert_allclose(np.linalg.norm(values, axis=1), [1, 1], atol=1e-12)
            np.testing.assert_allclose(values[0], values[1], atol=1e-12)

    def test_a_spine_joint_below_the_hips_does_not_turn_the_figure_over(self):
        def body(tracks):
            return {role: tracks[self.roles[role]] for role in ("hips", "upperarm.l", "lowerarm.r")}

        want = body(retarget.solve(self.doc, self.roles, [self.pose])[0])
        spine, shift = self.nodes[self.roles["spine"]], 5
        spine["translation"][1] -= shift
        for child in spine["children"]:
            self.nodes[child]["translation"][1] += shift
        for role, values in body(retarget.solve(self.doc, self.roles, [self.pose])[0]).items():
            np.testing.assert_allclose(values, want[role], atol=1e-12, err_msg=role)

    def test_sign_continuity_for_quaternions_including_orthogonal_keys(self):
        self.nodes[0].update(rotation=[0, 0, 0, 1], scale=[1, 1, 1])
        original = retarget.swing
        matrices = [np.eye(3), np.diag([-1, 1, -1]),
                    Rotation.from_euler("y", -175, degrees=True).as_matrix(),
                    Rotation.from_euler("y", 103, degrees=True).as_matrix(),
                    Rotation.from_euler("y", 250, degrees=True).as_matrix(),
                    Rotation.from_euler("y", 280, degrees=True).as_matrix()]
        calls = 0

        def swing(source, target):
            nonlocal calls
            frame, joint = divmod(calls, len(retarget.LIMBS))
            calls += 1
            return matrices[frame] if joint == 0 else original(source, target)

        with patch.object(retarget, "swing", side_effect=swing):
            tracks, _ = retarget.solve(self.doc, self.roles, [self.pose]*len(matrices))
        hips = np.asarray(tracks[self.roles["hips"]])
        np.testing.assert_allclose(hips[:2], [[0, 0, 0, 1], [0, 1, 0, 0]], atol=1e-12)
        angles = np.radians([185, 103, 250, 280]) / 2
        np.testing.assert_allclose(hips[2:, 1], np.sin(angles), atol=1e-12)
        np.testing.assert_allclose(hips[2:, 3], np.cos(angles), atol=1e-12)
        self.assertTrue(np.all((hips[:-1] * hips[1:]).sum(axis=1) >= 0))

    def test_retarget_normalizes_the_first_basis_axis_before_forming_quaternions(self):
        self.nodes[self.roles["hips"]]["scale"] = [1, 1.000001, 1]
        matrices = []

        class RecordRotation:
            @staticmethod
            def from_matrix(matrix):
                matrices.append(matrix.copy())
                return Rotation.from_matrix(matrix)

            from_rotvec = Rotation.from_rotvec

        with patch("scipy.spatial.transform.Rotation", RecordRotation):
            retarget.solve(self.doc, self.roles, [self.pose])
        self.assertEqual(len(matrices), len(retarget.LIMBS))
        self.assertAlmostEqual(np.linalg.norm(matrices[0][:, 0]), 1., places=13)
        self.assertAlmostEqual(np.linalg.norm(matrices[0][:, 1]), 1.000001, places=13)

    def test_invalid_transform_cycle_scale_and_non_descendant_are_specific_errors(self):
        cases = [
            (0, {"translation": [1, 2]}, r"nodes\[0\].translation must be a 3-element numeric array"),
            (self.roles["foot.l"], {"children": [0]}, "^Cyclic skeleton$"),
            (0, {"scale": [-.5] * 3}, "negative or non-uniform joint scales"),
            (0, {"scale": [1e-110] * 3}, "negative or non-uniform joint scales"),
            (0, {"scale": [.5, .5, .501]}, "negative or non-uniform joint scales"),
            (self.roles["lowerarm.r"], {"children": []}, "hand.r must descend from lowerarm.r"),
        ]
        for index, change, message in cases:
            doc = copy.deepcopy(self.doc)
            doc["nodes"][index].update(change)
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, message):
                retarget.solve(doc, self.roles, [self.pose])

    def test_spatial_diagnostics_use_floor_contact_in_xz_and_exact_warning_thresholds(self):
        positions = []
        for i, (height, x, z) in enumerate([
            (0, 0, 0), (.05, .125, 0), (0, .125, .25), (.051, .5, .5), (.05, 2, 1),
        ]):
            positions.append({"foot.l": [x, height, z], "foot.r": [0, 1, 0],
                              "hand.l": [[0, 0, .125, .125, .125][i], 0, 0]})
        for position in positions:
            for point in position.values():
                point[1] += .25
        report = retarget.diagnose(dict(skate_m=.125, jitter_m=.125), positions)
        warnings = report.pop("warnings")
        self.assertEqual(warnings[0], dict(kind="foot_skate", joint="foot.l", frame=2, metres=.25))
        self.assertTrue(all(w["joint"] == "foot.l" and w["kind"] == "jitter" for w in warnings[1:]))
        self.assertEqual([w["frame"] for w in warnings[1:]], [1, 2, 3])
        self.assertEqual((report["contact_pairs"], report["floor_m"], report["max_skate_m"]), (2, .25, .25))
        self.assertAlmostEqual(report["max_jitter_m"], math.sqrt(1.125**2 + .052**2 + .25**2))
        self.assertAlmostEqual(report["max_high_frequency_m"], math.sqrt(.25**2 + .354**2 + .5**2) / 6)
        single = retarget.diagnose(dict(skate_m=0, jitter_m=0), positions[:1])
        self.assertEqual(single, dict(warnings=[], max_skate_m=None, max_jitter_m=None,
                                      max_high_frequency_m=None, contact_pairs=0, floor_m=.25))


class BipedTests(unittest.TestCase):
    """An unnamed skeleton gets its roles from its shape."""
    CHAINS = [("hips", None, (0, 1, 0)), ("spine", "hips", (0, 1.2, 0)), ("chest", "spine", (0, 1.4, 0)),
              ("neck", "chest", (0, 1.6, 0)), ("head", "neck", (0, 1.8, 0))]

    def skeleton(self, prefix):
        rows = list(self.CHAINS)
        for side, x in ((".l", .2), (".r", -.2)):
            rows += [("upperarm" + side, "chest", (x, 1.4, 0)), ("lowerarm" + side, "upperarm" + side, (2*x, 1.4, 0)),
                     ("hand" + side, "lowerarm" + side, (3*x, 1.4, 0)), ("upperleg" + side, "hips", (x/2, .9, 0)),
                     ("lowerleg" + side, "upperleg" + side, (x/2, .5, 0)), ("foot" + side, "lowerleg" + side, (x/2, .1, 0))]
        at = {name: i for i, (name, _, _) in enumerate(rows)}
        nodes = [dict(name=f"{prefix}{i}") for i in range(len(rows))]
        for i, (name, parent, point) in enumerate(rows):
            origin = rows[at[parent]][2] if parent else (0, 0, 0)
            nodes[i]["translation"] = [a - b for a, b in zip(point, origin)]
            if parent:
                nodes[at[parent]].setdefault("children", []).append(i)
        return dict(nodes=nodes, skins=[dict(joints=list(range(len(rows))))]), at

    def test_unnamed_joints_bind_and_a_caller_map_wins(self):
        doc, at = self.skeleton("bone_")
        roles = retarget.bind(doc, {})
        self.assertEqual(roles, {r: at[r] for r in retarget.ROLES})
        self.assertEqual(retarget.bind(doc, {"spine": f"bone_{at['neck']}"})["spine"], at["neck"])

    def test_unknown_names_still_stop(self):
        doc, _ = self.skeleton("thing")
        with self.assertRaisesRegex(ValueError, "Map missing"):
            retarget.bind(doc, {})


class MocapRuntimeTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.dest = self.root / "out"
        self.dest.mkdir()
        self.step = {"rig": "rig.glb", "mapping": {"hips": "pelvis"}, "input": "motion.mp4", "fps": 24,
                     "start": .75, "confidence": .24, "smoothing": .3, "size": 64, "samples": 7, "seed": 161}
        self.doc = {"nodes": [{"name": "carrier"}, {"name": "pelvis"}]}
        self.roles = {"hips": 1}
        self.poses = np.arange(27, dtype=float).reshape(3, 3, 3) / 10
        self.frames = [{"time": i/24, "confidence": c, "landmarks": [[i, .25]]}
                       for i, c in enumerate([.9, .1, .95])]
        self.original_frames = copy.deepcopy(self.frames)
        self.tracks = {1: [[0, .5, 0, .8660254038]]*3}
        self.positions = [{"hips": [x, 1, 0]} for x in [0., .125, .3]]

    def test_estimate_alignment_export_and_review_artifacts_keep_all_clocks_and_metadata(self):
        import contacts

        def interpolate(frames, confidence, smoothing):
            self.assertEqual((frames, confidence, smoothing), (self.original_frames, .24, .3))
            recorded = json.loads((self.dest / "tracks.json").read_text())
            self.assertEqual(recorded["frames"], self.original_frames)
            self.assertNotIn("driving_xyz", recorded)
            for i, frame in enumerate(frames):
                frame["interpolated"] = i == 1
            return self.poses

        def animate(path, doc, output, actions):
            self.assertEqual((path, doc, output, actions), (self.root / "rig.glb", self.doc, self.dest / "animated.glb",
                                                            [("Capture", 24, self.tracks)]))
            output.write_bytes(b"animated fixture")

        def bake(job, path, src):
            self.assertEqual(job, dict(kind="dirsprite", directions=1, clips=["Capture"], fps=24, frames=3,
                                       size=64, samples=7, elevation=0, seed=161))
            self.assertEqual((path, src), (self.dest / "preview", self.dest / "animated.glb"))
            (path / "preview.webp").write_bytes(b"fixture preview")

        corrected = [{"hips": [x, 1, 0]} for x in [.02, .13, .26]]
        contact_report = {"anchors": [{"joint": "foot"}]}
        step = self.step | {"contacts": [{"joint": "foot", "start": 0, "end": 1}]}
        (self.dest / "preview.webp").write_bytes(b"previous preview")
        with (
            patch.object(run.animation, "skin", return_value=self.doc) as skin,
            patch.object(run.retarget, "bind", return_value=self.roles) as bind,
            patch.object(run.tracking, "estimate", return_value=self.frames) as estimate,
            patch.object(run.tracking, "interpolate", side_effect=interpolate),
            patch.object(run.tracking, "legs_unseen", return_value=False),
            patch.object(run.retarget, "solve", return_value=(self.tracks, self.positions)) as solve,
            patch.object(run.animation, "animate", side_effect=animate) as export,
            patch.object(run.retarget, "diagnose", side_effect=[{"max_jitter_m": .034}, {"max_jitter_m": .01}]) as diagnose,
            patch.object(contacts, "repair", return_value=(contact_report, corrected)) as repair,
            patch.object(run.spatial, "bake", side_effect=bake) as preview,
        ):
            result = run.run(step, self.dest, self.root.joinpath, None)
        self.assertEqual(result, self.dest / "animated.glb")
        self.assertEqual(result.read_bytes(), b"animated fixture")
        skin.assert_called_once_with(self.root / "rig.glb")
        bind.assert_called_once_with(self.doc, {"hips": "pelvis"})
        estimate.assert_called_once_with(step, self.root / "motion.mp4", self.dest)
        self.assertEqual(solve.call_args.args[:2], (self.doc, self.roles))
        np.testing.assert_array_equal(solve.call_args.args[2], self.poses)
        export.assert_called_once()
        repair.assert_called_once_with(result, step, "Capture", "pelvis", 3, self.roles)
        self.assertEqual([c.args[1] for c in diagnose.call_args_list], [self.positions, corrected])
        preview.assert_called_once()
        self.assertEqual((self.dest / "preview.webp").read_bytes(), b"fixture preview")
        self.assertFalse((self.dest / "preview/preview.webp").exists())
        self.assertEqual(json.loads((self.dest / "tracks.json").read_text()), {
            "schema": "artpipe.mocap.v1", "fps": 24, "source_start_s": .75, "landmarks": "MediaPipe Pose 0-32",
            "space": "metres, hip origin, +Y up, +Z toward camera", "uv": "normalized from top left",
            "frames": [f | {"interpolated": i == 1} for i, f in enumerate(self.original_frames)], "driving_xyz": self.poses.tolist(),
        })
        self.assertEqual(json.loads((self.dest / "motionqa.json").read_text()), {
            "contacts": contact_report, "before": {"max_jitter_m": .034}, "max_jitter_m": .01, "interpolated": [1],
            "mapping": {"hips": "pelvis"},
        })

    def test_interpolation_failure_keeps_original_tracking_records_and_skips_export(self):
        with (
            patch.object(run.animation, "skin", return_value=self.doc),
            patch.object(run.retarget, "bind", return_value=self.roles),
            patch.object(run.tracking, "estimate", return_value=self.frames),
            patch.object(run.tracking, "interpolate", side_effect=ValueError("missing joints")),
            patch.object(run.animation, "animate") as export,
            self.assertRaisesRegex(ValueError, "^missing joints$"),
        ):
            run.run(self.step, self.dest, self.root.joinpath, None)
        export.assert_not_called()
        tracks = json.loads((self.dest / "tracks.json").read_text())
        self.assertEqual(tracks["frames"], self.original_frames)
        self.assertNotIn("driving_xyz", tracks)
