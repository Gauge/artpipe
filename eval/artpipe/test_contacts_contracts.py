"""Offline contact fitting geometry and exact baked track semantics."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import contacts


def local_rig():
    matrices = {i: np.tile(np.eye(4), (7, 1, 1)) for i in range(4)}
    matrices[0][:, 0, 3] = np.arange(7) * .1
    matrices[1][:, :3, 3] = [.1, -.2, 0.]
    matrices[2][:, :3, 3] = [.2, -.5, 0.]
    matrices[3][:, :3, 3] = [-.15, -.5, .1]
    return matrices


class ContactContracts(unittest.TestCase):
    def test_validate_accepts_single_sample_at_start_and_rejects_overlapping_fades(self):
        contacts.validate({"contacts": [{"joint": "toe", "start": 0, "end": 0, "blend": 0}]})
        with self.assertRaisesRegex(ValueError, "^Overlapping contacts or blend frames for the same joint$"):
            contacts.validate({"contacts": [{"joint": "toe", "start": 0, "end": 2, "blend": 1},
                                            {"joint": "toe", "start": 4, "end": 6, "blend": 1}]})

    def test_samples_decode_exact_discrete_and_single_key_tracks(self):
        doc = {"nodes": [{}, {}], "accessors": [], "bufferViews": []}
        action = {"channels": [
            {"sampler": 0, "target": {"node": 0, "path": "translation"}},
            {"sampler": 1, "target": {"node": 0, "path": "scale"}},
            {"sampler": 2, "target": {"node": 1, "path": "translation"}},
            {"sampler": 3, "target": {"node": 0, "path": "weights"}},
        ], "samplers": [
            {"input": 0, "output": 1, "interpolation": "STEP"}, {"input": 2, "output": 3},
            {"input": 4, "output": 5}, {"interpolation": "CUBICSPLINE"},
        ]}
        arrays = {
            0: np.array([0., 1., 2.], np.float32),
            1: np.array([[0., 2., 3.], [1., 2., 5.], [4., 2., 8.]], np.float32),
            2: np.array([0.], np.float32), 3: np.array([[2., 2., 2.]], np.float32),
            4: np.array([0., 2.], np.float32), 5: np.array([[0., 0., 0.], [0., 4., 0.]], np.float32),
        }

        def read(i, *_):
            return arrays[i]

        with patch.object(contacts.glbcheck, "_read_accessor_array", side_effect=read):
            out = contacts.samples(doc, b"", action, np.array([-.5, .5, 1., 1.5, 3.]), [0, 1])
        np.testing.assert_array_equal(out[0][:, :3, 3], [[0., 2., 3.], [0., 2., 3.], [1., 2., 5.], [1., 2., 5.], [4., 2., 8.]])
        np.testing.assert_array_equal(out[0][:, 1, 1], [2.] * 5)
        np.testing.assert_array_equal(out[1][:, 1, 3], [0., 1., 2., 3., 4.])

    def test_samples_reject_mirrored_nonuniform_and_sheared_bases(self):
        time = np.array([0.])
        for node, message in (
            ({"scale": [-1., 1., 1.]}, "^Contacts require positive joint scales$"),
            ({"scale": [1., 1.001, 1.]}, "^Apply non-uniform scales or shear before fitting contacts$"),
            ({"matrix": [1., 0., 0., 0., .001, 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.]},
             "^Apply non-uniform scales or shear before fitting contacts$"),
        ):
            with self.subTest(node=node), self.assertRaisesRegex(ValueError, message):
                contacts.samples({"nodes": [node]}, b"", {"channels": []}, time, [0])

    def test_fit_pins_joint_with_and_without_horizontal_root_motion(self):
        for travel, target, reach, diagnostics, transition in (
            (True, [1.7, -1.3, .38], [.577153167873, -.453477489043, .156655859851],
             [1.382353066333, .848524867417, 38.211056002071], [.966154348, -.250308815, -.062380073]),
            (False, [.85, -1.35, .2], [0., -.254203778053, 0.],
             [.531507290637, .342314559254, 26.651968828105], [.997868492, -.050046641, -.041878464]),
        ):
            with self.subTest(travel=travel):
                local = local_rig()
                report, world = contacts.fit(local, {1: 0, 2: 1, 3: 2}, [0, 1, 2, 3], 0,
                                             [((1, 2, 3), {"start": 2, "end": 4, "blend": 1, "target": target})], travel)
                np.testing.assert_allclose(world[3][2:5, :3, 3], np.tile(target, (3, 1)), atol=1e-8)
                np.testing.assert_allclose(world[3][[0, -1], :3, 3], [[.15, -1.2, .1], [.75, -1.2, .1]], atol=1e-8)
                np.testing.assert_allclose(local[1][1, 0, :3], transition, atol=1e-8)
                np.testing.assert_allclose(report["root_offsets_m"][2], reach, atol=1e-9)
                np.testing.assert_allclose(report["root_displacement_m"], [.6, 0., 0.], atol=1e-12)
                window = report["windows"][0]
                self.assertAlmostEqual(window["before"]["max_slip_m"], .1)
                self.assertAlmostEqual(window["after"]["max_slip_m"], 0.)
                self.assertAlmostEqual(window["after"]["max_error_m"], 0.)
                np.testing.assert_allclose([window["before"]["max_error_m"], window["after"]["peak_second_difference_m"],
                                            window["after"]["peak_rotation_step_deg"]], diagnostics, atol=1e-8)

    def test_fit_preserves_orientation_during_hold_and_rejects_zero_length_links(self):
        rig = local_rig()
        angles = np.array([0., 0., 30., 50., 70., 90., 100.])[:, None]
        rig[3][:, :3, :3] = Rotation.from_euler("z", angles, degrees=True).as_matrix()
        _, result = contacts.fit(rig, {1: 0, 2: 1, 3: 2}, [0, 1, 2, 3], 0,
                                 [((1, 2, 3), {"start": 2, "end": 4, "blend": 1})], False)
        expected = Rotation.from_euler("z", 30, degrees=True).as_matrix()
        np.testing.assert_allclose(result[3][2:5, :3, :3], np.tile(expected, (3, 1, 1)), atol=1e-8)
        rig = local_rig()
        rig[2][:, :3, 3] = 0
        with self.assertRaisesRegex(ValueError, "^Contacts need two nonzero parent segments$"):
            contacts.fit(rig, {1: 0, 2: 1, 3: 2}, [0, 1, 2, 3], 0, [((1, 2, 3), {"start": 2, "end": 2})], False)

    def test_interior_bend_keeps_correct_pole_and_segment_lengths(self):
        rig = local_rig()
        parent = {1: 0, 2: 1, 3: 2}
        constraint = [((1, 2, 3), {"start": 2, "end": 4, "blend": 1, "target": [.51, -.9, .35]})]
        report, world = contacts.fit(rig, parent, [0, 1, 2, 3], 0, constraint, False)
        np.testing.assert_allclose(world[3][2:5, :3, 3], np.tile([.51, -.9, .35], (3, 1)), atol=1e-8)
        np.testing.assert_allclose(rig[1][2, :3, :3], [
            [.8449627264, -.5296089238, -.0745142856],
            [.5346916670, .8396258461, .0955680899],
            [.0119504069, -.1205936414, .9926300224],
        ], atol=1e-9)
        np.testing.assert_allclose(report["root_offsets_m"], 0.)

    def test_a_straight_leg_bends_towards_the_toes_and_a_bent_one_as_before(self):
        for side, forward in ((.03, True), (.4, False)):
            rig = {i: np.tile(np.eye(4), (3, 1, 1)) for i in range(4)}
            rig[0][:, 1, 3] = [0., -.3, 0.]
            rig[2][:, :3, 3] = [side, -1., 0.]
            rig[3][:, :3, 3] = [-side, -1., 0.]
            _, world = contacts.fit(rig, {1: 0, 2: 1, 3: 2}, [0, 1, 2, 3], 0,
                                    [((1, 2, 3), {"start": 0, "end": 2})], False, ahead={3: np.array([0., -.1, .3])})
            np.testing.assert_allclose(world[3][:, :3, 3], [[0., -2., 0.]] * 3, atol=1e-8)
            np.testing.assert_allclose(world[2][0, :3, 3], [side, -1., 0.], atol=1e-8)
            x, z = world[2][1, 0, 3], world[2][1, 2, 3]
            self.assertTrue(z > 5 * abs(x) if forward else x > .4 and abs(z) < 1e-8, (x, z))

    def test_rounding_in_an_exported_scale_is_not_a_scale(self):
        contacts.samples({"nodes": [{"scale": [1., 1.00002, 1.]}]}, b"", {"channels": []}, np.array([0.]), [0])

    def test_toes_are_found_on_a_leg_below_the_root_only(self):
        doc = {"nodes": [{}, {}, {}, {"children": [4]}, {"translation": [0., -.1, .2]}]}
        parent = {1: 0, 2: 1, 3: 2, 4: 3}
        np.testing.assert_array_equal(contacts.toes(doc, set(range(5)), parent, 0, 3), [0., -.1, .2])
        self.assertIsNone(contacts.toes(doc, set(range(5)), parent, 1, 3))
        self.assertIsNone(contacts.toes(doc, {0, 1, 2, 3}, parent, 0, 3))

    def test_scaled_root_parent_and_final_transition_keep_local_matrices_valid(self):
        rig = local_rig()
        rig[10] = rig.pop(0)
        rig[9] = np.tile(np.diag([2., 2., 2., 1.]), (7, 1, 1))
        rig[2][:, :3, :3] *= 1.25
        parent = {10: 9, 1: 10, 2: 1, 3: 2}
        target = [2.6, -3., .65]
        report, world = contacts.fit(rig, parent, [9, 10, 1, 2, 3], 10,
                                     [((1, 2, 3), {"start": 1, "end": 5, "blend": 2, "target": target})], True)
        np.testing.assert_allclose(world[3][3, :3, 3], target, atol=1e-8)
        np.testing.assert_allclose(report["root_offsets_m"][3], [.4586371063, -.6624758203, .1656189551], atol=1e-9)
        np.testing.assert_allclose(rig[2][3, 0, :3], [.97597374, -.73161771, .27333273], atol=1e-8)

    def test_reach_shell_inner_boundary_and_one_frame_metrics(self):
        rig = local_rig()
        parent = {1: 0, 2: 1, 3: 2}
        rig[1][:, :3, 3] = 0.
        rig[2][:, :3, 3] = [0., -1., 0.]
        rig[3][:, :3, 3] = [0., -.2, 0.]
        swing = contacts.glb_animation.swing
        with patch.object(contacts.glb_animation, "swing", wraps=swing) as solve, \
                patch.object(np, "copysign", wraps=np.copysign) as project:
            report, world = contacts.fit(rig, parent, [0, 1, 2, 3], 0,
                                         [((1, 2, 3), {"start": 0, "end": 0, "target": [.3, -.1, 0.]})], False)
        self.assertEqual(solve.call_count, 2)
        self.assertEqual(project.call_count, 2)
        np.testing.assert_allclose(report["root_offsets_m"][0], [0., .6416198487, 0.], atol=1e-9)
        np.testing.assert_allclose(world[3][0, :3, 3], [.3, -.1, 0.], atol=1e-8)
        rig = local_rig()
        with self.assertRaisesRegex(ValueError, "^Contact end exceeds last sample 6$"):
            contacts.fit(rig, parent, [0, 1, 2, 3], 0, [((1, 2, 3), {"start": 4, "end": 7})], False)

        for length, hold, angles, peak in (
            (2, 0, [0., 35.], 35.), (7, 3, [0., 0., 0., 0., 0., 40., 160.], 40.),
        ):
            rig = {i: arr[:length].copy() for i, arr in local_rig().items()}
            rig[3][:, :3, :3] = Rotation.from_euler("z", np.asarray(angles)[:, None], degrees=True).as_matrix()
            report, _ = contacts.fit(rig, parent, [0, 1, 2, 3], 0,
                                     [((1, 2, 3), {"start": hold, "end": hold})], False)
            self.assertAlmostEqual(report["windows"][0]["before"]["peak_rotation_step_deg"], peak)

    def test_vertical_projection_applies_correction_at_exact_solver_epsilon(self):
        rig = local_rig()
        rig[1][:, :3, 3] = 0.
        rig[2][:, :3, 3] = [1., 0., 0.]
        rig[3][:, :3, 3] = [1., 0., 0.]
        report, _ = contacts.fit(rig, {1: 0, 2: 1, 3: 2}, [0, 1, 2, 3], 0,
                                 [((1, 2, 3), {"start": 0, "end": 0, "target": [3., 1e-8, 0.]})], False)
        self.assertEqual(report["root_offsets_m"][0], [0., 1e-8, 0.])

    def test_fit_action_preserves_unaffected_sampling_and_remaps_sampler_indices(self):
        doc = {"nodes": [{"name": "parent", "children": [1]}, {"name": "root", "children": [2]},
                         {"name": "leg", "children": [3]}, {"name": "knee", "children": [4]},
                         {"name": "toe", "children": [5]}, {"name": "toe2"}],
               "skins": [{"joints": list(range(6))}]}
        step = {"fps": 4, "root_motion": False, "contacts": [
            {"joint": "toe", "start": 0, "end": 0}, {"joint": "toe", "start": 1, "end": 1},
        ]}
        channels = [{"target": {"node": 1, "path": "translation"}, "sampler": 0},
                    {"target": {"node": 4, "path": "rotation"}, "sampler": 1},
                    {"target": {"node": 0, "path": "translation"}, "sampler": 2}]
        action = {"channels": channels, "samplers": [{"input": 10 + i, "output": 20 + i} for i in range(3)]}
        local = {i: np.tile(np.eye(4), (3, 1, 1)) for i in range(5)}
        expected = Rotation.from_euler("x", np.array([-80., -100., -120.])[:, None], degrees=True)
        local[4][:, :3, :3] = expected.as_matrix()
        local[4][:, :3, 3] = [[3., 4., 5.], [6., 7., 8.], [9., 10., 11.]]
        buffer = SimpleNamespace(data=b"fixture")
        with patch.object(contacts, "samples", return_value=local) as samples, \
                patch.object(contacts, "fit", return_value=({"fixture": True}, local)) as fit, \
                patch.object(contacts.glb_animation, "append_tracks") as append:
            report, positions = contacts.fit_action(doc, buffer, action, step, "root", 3, roles={"end": 4})
        self.assertEqual(report, {"fixture": True})
        np.testing.assert_array_equal([p["end"] for p in positions], [[3., 4., 5.], [6., 7., 8.], [9., 10., 11.]])
        np.testing.assert_array_equal(samples.call_args.args[3], [0., .25, .5])
        self.assertEqual(samples.call_args.args[4], [0, 1, 2, 3, 4])
        self.assertEqual(fit.call_args.args[-1], False)
        self.assertEqual([chain for chain, _ in fit.call_args.args[4]], [(2, 3, 4), (2, 3, 4)])
        self.assertEqual(action, {"channels": [{"target": {"node": 0, "path": "translation"}, "sampler": 0}],
                                  "samplers": [{"input": 12, "output": 22}]})
        tracks = append.call_args.args[-1]
        self.assertEqual(set(tracks), {(1, "translation"), (2, "rotation"), (3, "rotation"), (4, "rotation")})
        np.testing.assert_allclose(tracks[4, "rotation"], expected.as_quat())
        default = {key: val for key, val in step.items() if key != "root_motion"}
        with patch.object(contacts, "samples", return_value=local), \
                patch.object(contacts, "fit", return_value=({}, local)) as fit, \
                patch.object(contacts.glb_animation, "append_tracks"):
            contacts.fit_action(doc, buffer, action, default, "root", 3)
        self.assertIs(fit.call_args.args[-1], True)
        with self.assertRaisesRegex(ValueError, "^Missing or ambiguous contact root absent$"):
            contacts.fit_action(doc, buffer, action, step, "absent", 3)
        mixed = dict(step, contacts=[{"joint": "toe", "start": 0, "end": 0},
                                     {"joint": "toe2", "start": 1, "end": 1}])
        with self.assertRaisesRegex(ValueError, "^Contact chains cannot share joints$"):
            contacts.fit_action(doc, buffer, action, mixed, "root", 3)
        doc["nodes"].append({"name": "independent"})
        doc["skins"][0]["joints"].append(6)
        with self.assertRaisesRegex(ValueError, "^Contact chain must descend from independent$"):
            contacts.fit_action(doc, buffer, action, step, "independent", 3)
