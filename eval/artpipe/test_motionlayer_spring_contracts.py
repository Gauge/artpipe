"""Spring bake timing, glTF metadata and known-answer world-space motion."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from capabilities.motionlayer import spring


def local_matrices(doc, blob, action, times, order):
    result = {}
    for i in order:
        mat = np.tile(np.eye(4), (len(times), 1, 1))
        mat[:, :3, 3] = {
            0: [0., 0., 0.], 1: [.1, 0., .1], 2: [.1, -.4, .2], 3: [0., -.35, .1], 4: [.2, -.4, .2],
        }[i]
        if i == 0:
            mat[:, 0, 3] = times * .6
        result[i] = mat
    return result


class SpringContracts(unittest.TestCase):
    def setUp(self):
        self.doc = {"nodes": [{"name": "anchor", "children": [1]}, {"name": "strand", "children": [2]},
                              {"name": "link", "children": [3]}, {"name": "tip"}, {"name": "sphere"}],
                    "skins": [{"joints": [0, 1, 2]}],
                    "animations": [{"name": "driver", "samplers": [{"input": 0}], "channels": [{}]}]}
        self.layer = {"driver": "driver", "name": "follow", "settle": .25, "springs": [{
            "joints": ["strand", "link", "tip"], "stiffness": 1.7, "radius": .08, "drag": .3,
            "gravity": [.1, -.6, .25], "spheres": [{"joint": "sphere", "radius": .27}],
        }]}
        self.buf = SimpleNamespace(data=b"fixture")
        self.payload = {"springs": []}

    def test_resolve_and_parameters_name_the_spring_and_preserve_collider_indices(self):
        self.assertEqual(spring.resolve(self.doc, "tip"), 3)
        for bad in ("missing", "duplicate"):
            nodes = self.doc["nodes"] + [{"name": "duplicate"}, {"name": "duplicate"}]
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, f"^Missing or ambiguous spring node {bad}$"):
                spring.resolve({"nodes": nodes}, bad)
        existing = {"node": 0, "shape": {"sphere": {"offset": [0, 0, 0], "radius": .1}}}
        self.payload["colliders"] = [existing]
        default = {"hitRadius": 0, "stiffness": 1, "gravityPower": 0., "gravityDir": [0, -1, 0], "dragForce": .4}
        self.assertEqual(spring.parameters(self.payload, "fixture", {}, [1, 2], [(4, [.5, 0., 0.], .25)]), default)
        self.assertEqual(self.payload, {
            "springs": [{"name": "fixture", "joints": [dict(node=1, **default), dict(node=2, **default)],
                         "colliderGroups": [0]}],
            "colliders": [existing, {"node": 4, "shape": {"sphere": {"offset": [.5, 0., 0.], "radius": .25}}}],
            "colliderGroups": [{"name": "fixture", "colliders": [1]}],
        })
        self.assertEqual(spring.parameters({"springs": []}, "gravity", {"gravity": [0, 3, 4]}, [], ()),
                         dict(default, gravityDir=[0., .6, .8], gravityPower=5.))
        np.testing.assert_array_equal(spring.unit(np.array([1e-9, 0., 0.]), [0., 1., 0.]), [0., 1., 0.])
        np.testing.assert_allclose(spring.unit(np.array([0., 3., 4.]), [0., 1., 0.]), [0., .6, .8])

    def test_baked_tracks_follow_a_moving_anchor_and_are_measured_against_colliders(self):
        def with_rest_epsilon(doc, blob, action, times, order):
            matrices = local_matrices(doc, blob, action, times, order)
            matrices[3][1:, 0, 3] += 7e-6
            return matrices

        with patch.object(spring, "read", return_value=np.array([0., .75])), \
                patch.object(spring.contacts, "samples", side_effect=with_rest_epsilon) as samples:
            times, tracks, report = spring.bake(self.doc, self.buf, self.layer, 4, self.payload)
        np.testing.assert_array_equal(times, [0., .25, .5, .75, 1.])
        self.assertEqual([call.args[-1] for call in samples.call_args_list], [[0, 1, 2, 3, 4]] * 2)
        self.assertEqual([len(call.args[-2]) for call in samples.call_args_list], [5, 1])
        self.assertEqual(list(tracks), [(1, "rotation"), (2, "rotation")])
        np.testing.assert_allclose(np.array(tracks[1, "rotation"])[[0, 2, 4]], [
            [-.17608512, -.05120678, -.01437099, .98293711],
            [-.13938831, -.04415019, -.01860622, .98907809],
            [.02645226, -.01225074, -.03772760, .99886277],
        ], atol=1e-8)
        np.testing.assert_allclose(np.array(tracks[2, "rotation"])[[0, 2, 4]], [
            [.173830549, .0102625125, .0359187937, .984066797],
            [-.0982753621, -.0207788283, -.0727258990, .992280775],
            [-.0549194846, .0009943676, .0034802867, .998484226],
        ], atol=1e-8)
        self.assertEqual([row["joint"] for row in report], ["strand", "link"])
        np.testing.assert_allclose([[r["peak_deg"], r["final_deg"], r["peak_penetration_m"]] for r in report], [
            [28.8462048926, 5.4655478917, .09422561734], [20.4831856830, 6.3101511610, 0.],
        ], atol=1e-8)
        self.assertEqual(self.payload["colliderGroups"], [{"name": "follow.1", "colliders": [0]}])
        self.assertEqual(self.payload["colliders"], [{"node": 4, "shape": {"sphere": {"offset": [0, 0, 0], "radius": .27}}}])
        self.assertEqual([item["node"] for item in self.payload["springs"][0]["joints"]], [1, 2, 3])

    def test_invalid_driver_time_animated_link_zero_length_and_internal_collider(self):
        with patch.object(spring, "read", return_value=np.array([0.])), \
                self.assertRaisesRegex(ValueError, "^Expected a driver with positive duration$"):
            spring.bake(self.doc, self.buf, dict(self.layer, settle=0), 4, self.payload)

        def displaced(doc, blob, action, times, order):
            matrices = local_matrices(doc, blob, action, times, order)
            if len(times) > 1:
                matrices[2][1, 1, 3] += .01
            return matrices

        def zero_link(doc, blob, action, times, order):
            matrices = local_matrices(doc, blob, action, times, order)
            matrices[2][:, :3, 3] = 0
            return matrices

        with patch.object(spring, "read", return_value=np.array([0., .75])):
            for samples, detail in ((displaced, "^Spring joints must be at rest in the driver$"),
                                    (zero_link, "^Spring links need nonzero length$")):
                with self.subTest(samples=samples), patch.object(spring.contacts, "samples", side_effect=samples), \
                        self.assertRaisesRegex(ValueError, detail):
                    spring.bake(self.doc, self.buf, self.layer, 4, self.payload)
            bad = dict(self.layer["springs"][0], spheres=[{"joint": "tip", "radius": .27}])
            with patch.object(spring.contacts, "samples", side_effect=local_matrices), self.assertRaisesRegex(
                ValueError, "^Spring anchors and colliders must be independent of simulated joints$",
            ):
                spring.bake(self.doc, self.buf, dict(self.layer, springs=[bad]), 4, self.payload)

    def test_quaternion_sign_flips_only_on_negative_dot_products(self):
        layer = {"driver": "driver", "name": "short", "springs": [{"joints": ["link", "tip"]}]}
        sign = iter(([0., 0., 0., 1.], [1., 0., 0., 0.], [-1., 0., 0., 0.]))

        def rotate(matrix):
            return Mock(as_quat=lambda: np.array(next(sign)), magnitude=lambda: 0.)

        with patch.object(spring, "read", return_value=np.array([0., .5])), \
                patch.object(spring.contacts, "samples", side_effect=local_matrices), \
                patch.object(spring, "Rotation", SimpleNamespace(from_matrix=rotate)):
            times, tracks, _ = spring.bake(self.doc, self.buf, layer, 4, self.payload)
        np.testing.assert_array_equal(times, [0., .25, .5])
        np.testing.assert_array_equal(tracks[2, "rotation"], [[0., 0., 0., 1.], [1., 0., 0., 0.], [1., 0., 0., 0.]])

    def test_root_chain_keeps_two_samples_and_accepts_exact_minimum_link_length(self):
        layer = {"driver": "driver", "name": "root", "springs": [{"joints": ["anchor", "strand"]}]}

        def short_link(doc, blob, action, times, order):
            result = {i: np.tile(np.eye(4), (len(times), 1, 1)) for i in order}
            result[1][:, 1, 3] = 1e-7
            return result

        with patch.object(spring, "read", return_value=np.array([0., .05])), \
                patch.object(spring.contacts, "samples", side_effect=short_link):
            times, tracks, report = spring.bake(self.doc, self.buf, layer, 4, self.payload)
        np.testing.assert_array_equal(times, [0., .05])
        np.testing.assert_array_equal(tracks[0, "rotation"], [[0., 0., 0., 1.], [0., 0., 0., 1.]])
        self.assertEqual(report, [{"joint": "anchor", "peak_deg": 0., "final_deg": 0., "peak_penetration_m": 0.}])
