"""Fast invariant tests for the secmotion capability plugin."""
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import acceptance
import main
import registry
from capabilities.secmotion import plan as sec_plan


class SecMotionTests(unittest.TestCase):
    def test_canvas_and_inline_bone_boundaries(self):
        root = {"name": "root", "length": 0.01, "ease": "linear"}
        sec_plan.validate({"canvas_size": [32, 2048], "bones": [root, {
            "name": "tip", "parent": "root", "ease": "hold",
        }]})
        sec_plan.validate({"input": "rig.json"})
        for canvas in ([31, 2048], [32, 2049], (32, 2048), [32, True], [32]):
            with self.subTest(canvas=canvas), self.assertRaisesRegex(ValueError, "canvas_size must be"):
                sec_plan.validate({"canvas_size": canvas, "bones": [root]})
        with self.assertRaisesRegex(ValueError, "bones must be a nonempty list"):
            sec_plan.validate({"input": "rig.json", "bones": []})
        cases = (
            ({"name": 7}, r"bones\[1\] needs a nonempty name"),
            ({"name": "  "}, r"bones\[1\] needs a nonempty name"),
            ({"name": "root"}, "duplicate bone root"),
            ({"name": "tip", "length": True}, r"bones\[1\]\.length must be positive"),
            ({"name": "tip", "length": float("inf")}, r"bones\[1\]\.length must be positive"),
            ({"name": "tip", "length": 0}, r"bones\[1\]\.length must be positive"),
            ({"name": "tip", "ease": ""}, r"bones\[1\]\.ease must be in"),
        )
        for bone, message in cases:
            with self.subTest(bone=bone), self.assertRaisesRegex(ValueError, message):
                sec_plan.validate({"bones": [root, bone]})

    def test_ik_chain_names_references_and_weight_bounds(self):
        bones = [{"name": "upper"}, {"name": "lower", "parent": "upper"}]
        chain = {"name": "leg", "upper": "upper", "lower": "lower", "target_keys": [{"frame": 0, "x": 2, "y": 3}]}
        for settings in ({}, {"bend": -1, "weight": 0}, {"bend": 1, "weight": 1}):
            sec_plan.validate({"bones": bones, "ik_chains": [dict(chain, **settings)]})
        sec_plan.validate({"input": "rig.json", "ik_chains": [chain]})
        cases = (
            ({"name": 7}, "needs a nonempty name"), ({"name": "  "}, "needs a nonempty name"),
            ({"lower": "  "}, "requires lower bone name"), ({"lower": None}, "requires lower bone name"),
            ({"upper": "missing"}, r"upper references unknown bone missing"),
            ({"lower": "missing"}, r"lower references unknown bone missing"),
            ({"bend": 2}, "bend must be -1 or 1"),
            ({"weight": -.01}, r"weight must be in 0\.\.1"),
            ({"weight": 1.01}, r"weight must be in 0\.\.1"),
            ({"weight": "1"}, r"weight must be in 0\.\.1"),
            ({"weight": float("nan")}, r"weight must be in 0\.\.1"),
            ({"target_keys": []}, "target_keys must be a nonempty list"),
            ({"target_keys": {}}, "target_keys must be a nonempty list"),
            ({"target_keys": {"frame": 0}}, "target_keys must be a nonempty list"),
        )
        for settings, message in cases:
            with self.subTest(settings=settings), self.assertRaisesRegex(ValueError, message):
                sec_plan.validate({"bones": bones, "ik_chains": [dict(chain, **settings)]})

    def test_foot_lock_requires_known_chain_and_nonnegative_frame_pairs(self):
        chain = {"name": "leg", "upper": "a", "lower": "b", "target_keys": [{"frame": 0, "x": 0, "y": 0}]}
        lock = {"chain": "leg", "ground_y": 0., "lock_frames": [[0, 3], [5, 7]]}
        sec_plan.validate({"input": "rig.json", "foot_locks": [lock]})
        sec_plan.validate({"input": "rig.json", "ik_chains": [chain], "foot_locks": [lock]})
        cases = (
            ({"chain": 1}, "needs chain name"), ({"chain": " "}, "needs chain name"),
            ({"chain": "missing"}, "references unknown IK chain missing"),
            ({"ground_y": float("inf")}, "needs finite ground_y"),
            ({"lock_frames": []}, "lock_frames must be a nonempty list"),
            ({"lock_frames": [[0]]}, "entries must be"),
            ({"lock_frames": [[0, -1]]}, "entries must be"),
            ({"lock_frames": [[0, 1.5]]}, "entries must be"),
            ({"lock_frames": [(0, 3)]}, "entries must be"),
        )
        for settings, message in cases:
            with self.subTest(settings=settings), self.assertRaisesRegex(ValueError, message):
                sec_plan.validate({"input": "rig.json", "ik_chains": [chain], "foot_locks": [dict(lock, **settings)]})

    def test_springs_and_settling_validate_positive_parameters_and_bone_references(self):
        spring = {"name": "tail", "parent": "root", "links": 1, "link_length": .01}
        settle = {"bone": "root", "frequency": .01, "damping_ratio": .01}
        for channel in ("angle", "x", "y"):
            sec_plan.validate({
                "bones": [{"name": "root"}], "springs": [spring, dict(spring, name="mane", links=32)],
                "settling": [dict(settle, channel=channel), {"bone": "root"}],
            })
        sec_plan.validate({"input": "rig.json", "springs": [spring], "settling": [settle]})
        cases = (
            ("springs", spring, {"name": "  "}, "needs a nonempty name"),
            ("springs", spring, {"name": None}, "needs a nonempty name"),
            ("springs", spring, {"links": 33}, "links must be an int"),
            ("springs", spring, {"link_length": 0}, "link_length must be positive"),
            ("springs", spring, {"link_length": "1"}, "link_length must be positive"),
            ("springs", spring, {"parent": "missing"}, "parent references unknown bone missing"),
            ("settling", settle, {"bone": None}, "needs bone name"),
            ("settling", settle, {"bone": "missing"}, "bone references unknown bone missing"),
            ("settling", settle, {"channel": "z"}, "channel must be in"),
            ("settling", settle, {"frequency": 0}, "frequency must be positive"),
            ("settling", settle, {"frequency": "1"}, "frequency must be positive"),
            ("settling", settle, {"damping_ratio": 0}, "damping_ratio must be positive"),
            ("settling", settle, {"damping_ratio": float("inf")}, "damping_ratio must be positive"),
        )
        for section, defaults, settings, message in cases:
            with self.subTest(section=section, settings=settings), self.assertRaisesRegex(ValueError, message):
                sec_plan.validate({"bones": [{"name": "root"}], section: [dict(defaults, **settings)]})

    def test_contract_validation(self):
        with self.assertRaisesRegex(ValueError, "bones"):
            main.plan({"goal": "secmotion"})
        with self.assertRaisesRegex(ValueError, "bend"):
            main.plan({
                "goal": "secmotion",
                "bones": [{"name": "a", "length": 20}, {"name": "b", "parent": "a", "length": 20}],
                "ik_chains": [{"name": "c", "upper": "a", "lower": "b", "bend": 0, "target_keys": [{"frame": 0, "x": 10, "y": 10}]}],
            })
        with self.assertRaisesRegex(ValueError, "unknown parent"):
            main.plan({"goal": "secmotion", "bones": [{"name": "a", "parent": "missing", "length": 20}]})

    def test_ik_foot_lock_spring_and_settling_invariants(self):
        mod = registry.run_module("secmotion")
        step = registry.normalize({
            "id": "sec", "kind": "secmotion", "seed": 1, "count": 20, "fps": 24, "loop": True,
            "warmup_cycles": 3, "substeps": 4, "canvas_size": [192, 192],
            "bones": [
                {"name": "root", "at": [96, 70], "length": 20, "angle": 90,
                 "keys": [{"frame": 0, "x": -10, "y": 0}, {"frame": 10, "x": 10, "y": 6}]},
                {"name": "head", "parent": "root", "at": [0, 0], "length": 16, "angle": 0,
                 "keys": [{"frame": 0, "angle": -20}, {"frame": 10, "angle": 20}], "ease": "hold"},
                {"name": "upper", "parent": "root", "at": [20, 0], "length": 44, "angle": 20},
                {"name": "lower", "parent": "upper", "at": [44, 0], "length": 44, "angle": -20},
            ],
            "ik_chains": [{
                "name": "leg", "upper": "upper", "lower": "lower", "bend": 1, "weight": 1.0,
                "target_keys": [
                    {"frame": 0, "x": 90, "y": 160},
                    {"frame": 10, "x": 115, "y": 160},
                    {"frame": 15, "x": 100, "y": 130},
                ],
            }],
            "foot_locks": [{
                "name": "stance", "chain": "leg", "ground_y": 160, "lock_frames": [[0, 9]], "blend_frames": 2,
            }],
            "springs": [{
                "name": "tail", "parent": "root", "attach": [6, 0], "links": 3, "link_length": 16,
                "rest_angle": 90, "stiffness": 150, "damping": 10, "gravity": 200,
            }],
            "settling": [{
                "bone": "head", "channel": "angle", "frequency": 3.0, "damping_ratio": 0.35, "response": 1.0,
            }],
            "max_foot_skate_px": 0.5,
        })
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            out = mod.run(step, dest, lambda p: Path(p), None)
            doc = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(doc["schema"], "artpipe.secmotion.v1")
            self.assertEqual(len(doc["frames"]), 20)
            # Foot lock keeps effector planted with near-zero skate and small IK error.
            self.assertLessEqual(doc["metrics"]["max_foot_skate_px"], 0.25)
            self.assertLessEqual(doc["metrics"]["max_ik_error_px"], 1.0)
            # Underdamped settling (zeta=0.35) produces real overshoot beyond [-20, 20].
            self.assertGreater(doc["metrics"]["max_settling_overshoot"], 0.5)
            # Spring chain produces non-trivial angular follow-through across frames.
            tip_xs = [f["springs"]["tail"][-1]["tip_x"] for f in doc["frames"]]
            self.assertGreater(max(tip_xs) - min(tip_xs), 4.0)
            # Reusable animate_parts exported for every bone + spring link.
            self.assertEqual(len(doc["animate_parts"]), 4 + 3)
            self.assertTrue((dest / "preview.png").is_file())
            self.assertTrue((dest / "preview.webp").is_file())
            checks = mod.measure(step, out)
            self.assertTrue(checks["finite_poses"])
            self.assertLessEqual(checks["foot_skate"], 0.5)
            # Strict impossible gate fails acceptance.
            strict = {**step, "max_loop_seam_px": 0.0}
            gates = acceptance.Gates(strict, {})
            if doc["metrics"]["max_loop_seam_px"] > 0:
                with self.assertRaisesRegex(acceptance.Rejected, "loop_seam"):
                    gates.measure(registry.PLUGINS["secmotion"], mod, out)


class SecMotionExecutionContractTests(unittest.TestCase):
    def setUp(self):
        self.mod = registry.run_module("secmotion")
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dest = Path(temp.name)

    def test_channel_sampling_spans_loop_seam_and_preserves_hold_key_boundaries(self):
        keys = [{"frame": 4, "x": 5}, {"frame": 6, "other": 18}, {"frame": 1, "x": 1}]
        sample = self.mod._sample_channel
        self.assertAlmostEqual(sample(keys, 0, 7, "x", 3, True, "smooth"), 1.625)
        self.assertEqual(sample(keys, 0, 7, "x", 3, False, "smooth"), 1)
        self.assertEqual(sample(keys, 4, 7, "x", 3, False, "hold"), 5)
        self.assertEqual(sample(keys, 3, 7, "x", 3, False, "hold"), 1)
        self.assertAlmostEqual(sample(keys, 2, 7, "x", 3, False, "linear"), 7 / 3)
        self.assertEqual(sample(keys, 6, 7, "y", 3, False, "linear"), 3)
        self.assertAlmostEqual(self.mod._wrap_rad(4 * math.pi + .1), .1)
        self.assertEqual(self.mod._wrap_rad(math.pi), -math.pi)

    def test_filter_warmup_and_lookahead_settle_to_expected_trajectory(self):
        signal = [-1., 3., -6., 8., 1.]
        expected = {
            False: [-1., .7632120192, .0503146021, -1.4099698077, 6.7385801182],
            True: [.8971414742, -1.1044550372, -.7035840767, -1.0630980194, 6.9778915385],
        }
        for loop, values in expected.items():
            with self.subTest(loop=loop):
                actual = self.mod._second_order_filter(signal, 18., 4., .4, 1.3, loop, 2, 3)
                np.testing.assert_allclose(actual, values, atol=1e-9, rtol=0)

    def test_forward_kinematics_and_soft_ik_use_default_lengths_and_relative_angles(self):
        skeleton = [{"name": "parent"}, {"name": "child", "parent": "parent"}]
        pose = {"parent": {"angle": 90., "x": 7., "y": 5.}, "child": {"angle": -90., "x": 2., "y": 4.}}
        world = self.mod._fk_frame(skeleton, pose)
        pivot, child = world["parent"], world["child"]
        np.testing.assert_allclose([pivot[k] for k in ("x", "y", "tip_x", "tip_y", "length")], [7., 5., 7., 25., 20.])
        np.testing.assert_allclose([child[k] for k in ("x", "y", "tip_x", "tip_y", "world_angle_deg")],
                                   [3., 7., 23., 7., 0.], atol=1e-12)
        angles = self.mod._solve_two_bone_ik(2, 3, 20, 20, 2, 53, -1, .9)
        np.testing.assert_allclose(angles, [1.9983085917397663, -.8550245298897394], atol=1e-10, rtol=0)
        self.assertAlmostEqual(20 * (math.sin(angles[0]) + math.sin(sum(angles))), 36.4)

    def test_wrapping_foot_locks_and_boundary_blends_keep_inclusive_endpoints(self):
        self.assertEqual(self.mod._lock_mask(6, [[5, 1]], True), [True, True, False, False, False, True])
        self.assertEqual(self.mod._lock_mask(6, [[1, 2]], False), [False, True, True, False, False, False])
        positions = [(4. * i, -2. * i) for i in range(6)]
        cases = [
            (True, [[5, 1]], [True, True, False, False, False, True],
             [[20, 12], [20, 12], [17, 8], [15.5, 1.875], [19, 7], [20, 12]]),
            (False, [[1, 2]], [False, True, True, False, False, False],
             [[3, 9], [4, 12], [4, 12], [6, 7.5], [13, -3], [20, -10]]),
            (False, [[4, 8]], [False, False, False, False, True, True],
             [[0, 0], [4, -2], [10, 0], [15, 7.5], [16, 12], [16, 12]]),
        ]
        for loop, ranges, mask, points in cases:
            with self.subTest(loop=loop, ranges=ranges):
                lock = dict(lock_frames=ranges, ground_y=12., blend_frames=2)
                trajectory, actual_mask = self.mod._apply_foot_locks(positions, [lock], 6, loop)
                self.assertEqual(actual_mask, mask)
                np.testing.assert_allclose(trajectory, points, atol=1e-12, rtol=0)
        lock_at_wrap = dict(lock_frames=[[4, 5]], ground_y=12., blend_frames=1)
        trajectory, _ = self.mod._apply_foot_locks(positions, [lock_at_wrap], 6, True)
        self.assertEqual(trajectory[0], (8., 6.))
        clipped = dict(lock_frames=[[8, 8]], ground_y=12., blend_frames=0)
        trajectory, mask = self.mod._apply_foot_locks(positions, [clipped], 6, False)
        self.assertEqual(mask, [False, False, False, False, False, True])
        self.assertEqual(trajectory[-1], (20., 12.))

    def test_spring_trajectory_includes_force_sign_and_velocity_caps(self):
        frames = [{"roof": {"x": x, "y": y, "world_angle_rad": math.radians(a)}}
                  for x, y, a in [(10., 20., 5.), (14., 21., 20.), (6., 19., -15.), (16., 35., 35.)]]
        spec = dict(name="tail", parent="roof", links=3, link_length=3.5, attach=[2., -1.],
                    rest_angle=30., wind=[12., 4.], gravity=30., inertia=.7,
                    stiffness=100., damping=3., max_angle_deg=15.)
        fields = ("x", "y", "tip_x", "tip_y", "local_angle_deg")
        expected = {
            True: [[14.5822, 21.6249, 16.8368, 24.302, 5.5452],
                   [21.6004, 25.1297, 24.953, 26.1348, -15.],
                   [14.1015, 20.1318, 16.6652, 22.5145, 13.2642],
                   [22.9555, 40.3939, 26.1434, 41.8387, -15.]],
            False: [[14.9466, 21.1856, 17.8136, 23.1932, 0.],
                    [20.3185, 26.4192, 22.2968, 29.3065, .6125],
                    [14.5661, 16.6577, 17.861, 15.4774, -5.506],
                    [22.9581, 40.4229, 26.0444, 42.0737, -13.0016]],
        }
        for loop, values in expected.items():
            with self.subTest(loop=loop):
                trajectory = self.mod._simulate_spring_chain(spec, frames, 7., loop, 1, 3)
                actual = [[trajectory[i][k][field] for field in fields] for i, k in enumerate([1, 2, 2, 2])]
                self.assertEqual(actual, values)

        still = [{"roof": {"x": 0., "y": 0., "world_angle_rad": 0.}}] * 2
        rope = dict(spec, links=6, link_length=13, rest_angle=80., stiffness=20., wind=[0., 0.], gravity=500., max_angle_deg=85.)
        hang = self.mod._simulate_spring_chain(rope, still * 20, 20., True, 3, 4)
        ends = [pose[-1]["tip_x"] for pose in hang]
        self.assertLess(max(ends) - min(ends), .5, "a rope on something that stands still comes to rest")
        for sign in (-1, 1):
            high_force = dict(spec, links=1, gravity=0, wind=[0., sign * 1e5], rest_angle=0, max_angle_deg=179)
            capped = self.mod._simulate_spring_chain(high_force, still, 5., False, 0, 1)
            self.assertEqual(capped[1][0]["world_angle_deg"], round(math.degrees(sign * 8), 4))

    def test_diagnostic_raster_keeps_grid_bones_ground_and_lock_colors(self):
        image = self.mod._draw_frame(
            (96, 96),
            {"bone": {"x": 5, "y": 15, "tip_x": 25, "tip_y": 15}},
            {"tail": [{"x": 5, "y": 57, "tip_x": 25, "tip_y": 57}]},
            {"locked": {"target": [49, 72], "locked": True},
             "free": {"target": [75, 71], "locked": False}},
            [47],
        )
        expected = {
            (1, 1): (22, 26, 34, 255), (32, 1): (32, 38, 48, 255), (33, 1): (22, 26, 34, 255),
            (1, 32): (32, 38, 48, 255), (65, 47): (84, 156, 108, 255),
            (25, 57): (255, 224, 140, 255), (28, 57): (22, 26, 34, 255),
            (25, 15): (160, 220, 255, 255), (49, 72): (80, 235, 130, 255),
            (75, 71): (245, 95, 115, 255), (70, 71): (245, 95, 115, 255), (75, 65): (22, 26, 34, 255),
        }
        self.assertEqual({point: image.getpixel(point) for point in expected}, expected)

    def test_clip_ref_merges_settings_and_exports_exact_keyframes_and_preview_timing(self):
        rig = dict(count=9, canvas_size=[96, 80], fps=23, loop=True, warmup_cycles=7,
                   bones=[
                       dict(name="hélice", at=[20.1, 25.12549], angle=12, keys=[
                            dict(frame=1, x=-2, y=.4), dict(frame=4, x=2.34567, y=2.6), dict(frame=8, x=0)]),
                       dict(name="upper", parent="hélice", at=[20, 0], keys=[
                            dict(frame=0, angle=2.12524), dict(frame=8, angle=5.88789)]),
                       dict(name="lower", parent="upper", at=[20, 0]),
                   ],
                   ik_chains=[dict(name="leg", upper="upper", lower="lower", weight=.65, bend=-1, ease="hold",
                                   target_keys=[dict(frame=0, x=60.11119, y=50.66559),
                                                dict(frame=4, x=42.12345, y=55.5), dict(frame=8, x=48.55, y=54.22)])],
                   foot_locks=[dict(chain="leg", ground_y=52.12342, lock_frames=[[8, 0]],
                                    blend_frames=1, pin_x=49.77882)],
                   springs=[dict(name="tail", parent="hélice", links=2, link_length=10,
                                 attach=[2, 1], rest_angle=39, max_angle_deg=12)])
        source = self.dest / "rig.json"
        source.write_text(json.dumps(rig), encoding="utf-8")
        step = {"input": str(source), "warmup_cycles": 1}
        save_image = Image.Image.save
        webp = []

        def save(image, path, **options):
            if path.suffix == ".webp":
                webp.append({k: options[k] for k in ("duration", "loop", "lossless", "method")})
            return save_image(image, path, **options)

        with patch.object(Image.Image, "save", save):
            result = self.mod.run(step, self.dest, Path, None)
        text = result.read_text(encoding="utf-8")
        self.assertIn("hélice", text)
        doc = json.loads(text)
        durations = [43, 44, 43, 44, 43, 44, 43, 44, 43]
        self.assertEqual(webp, [{"duration": durations, "loop": 0, "lossless": True, "method": 2}])
        self.assertEqual((doc["name"], doc["count"], doc["canvas_size"], doc["duration_ms"]),
                         ("clip", 9, [96, 80], 391))
        self.assertEqual(doc["metrics"], {
            "max_ik_error_px": 15.4331, "max_foot_skate_px": 1.1201, "max_loop_seam_px": 2.7993,
            "max_settling_overshoot": 0., "spring_link_count": 2,
        })
        self.assertEqual([(f["frame"], f["duration_ms"]) for f in doc["frames"]], list(enumerate(durations)))
        self.assertEqual(doc["frames"][3]["bones"]["hélice"], {
            "x": 21.319, "y": 27.1551, "tip_x": 40.882, "tip_y": 31.3134,
            "world_angle_deg": 12., "local_angle_deg": 12.,
        })
        self.assertEqual(doc["frames"][3]["ik"]["leg"], {
            "target": [60.1112, 50.6656], "effector": [69.1932, 50.9384], "error_px": 9.0861, "locked": False,
        })
        self.assertEqual(doc["animate_parts"][1]["keys"][3], {"frame": 3, "x": 0., "y": 0., "angle": 53.2775})
        self.assertEqual(doc["animate_parts"][1]["parent"], "hélice")
        self.assertEqual(doc["animate_parts"][-1], {
            "name": "tail_01", "parent": "tail_00", "at": [10., 0.], "ease": "linear",
            "keys": [{"frame": i, "angle": angle} for i, angle in enumerate(
                [.3942, .0029, .7153, 4.6317, 10.1113, 10.4694, 7.06, 2.1944, -1.6813]
            )],
        })
        with Image.open(self.dest / "preview.png") as strip:
            self.assertEqual(strip.size, (384, 160))
        self.assertEqual(self.mod.measure({"max_loop_seam_px": 3, "max_foot_skate_px": 2}, result),
                         {"finite_poses": True, "loop_seam": 2.7993, "foot_skate": 1.1201})

        ordinary = [dict(rig["foot_locks"][0], lock_frames=[[0, 1]])]
        result = self.mod.run(dict(step, foot_locks=ordinary), self.dest, Path, None)
        doc = json.loads(result.read_text())
        self.assertGreater(doc["metrics"]["max_foot_skate_px"], 0)
        a, b = (doc["frames"][i]["ik"]["leg"]["effector"] for i in (0, 1))
        self.assertEqual(doc["metrics"]["max_foot_skate_px"], round(math.dist(a, b), 4))

        for loop, count, expected_seam, expected_width in [(False, 3, 0., 288), (True, 3, .6606, 288), (True, 2, 0., 192)]:
            with self.subTest(loop=loop, count=count):
                result = self.mod.run(dict(step, count=count, loop=loop), self.dest, Path, None)
                doc = json.loads(result.read_text())
                self.assertEqual(doc["metrics"]["max_loop_seam_px"], expected_seam)
                with Image.open(self.dest / "preview.webp") as preview:
                    self.assertEqual(preview.info["loop"], 0 if loop else 1)
                with Image.open(self.dest / "preview.png") as strip:
                    self.assertEqual(strip.size, (expected_width, 80))

    def test_loop_seam_compares_the_last_two_spring_tips(self):
        def pose(x):
            return [{"name": "tail_00", "x": 20., "y": 20., "tip_x": x, "tip_y": 20.,
                     "local_angle_deg": 0., "world_angle_deg": 0.}]

        cfg = {"count": 3, "loop": True, "canvas_size": [64, 64],
               "bones": [{"name": "root", "at": [20, 20]}],
               "springs": [{"name": "tail", "links": 1, "parent": "root", "link_length": 15}]}
        with patch.object(self.mod, "_simulate_spring_chain", return_value=[pose(5), pose(21), pose(29)]):
            result = self.mod.run(cfg, self.dest, Path, None)
        self.assertEqual(json.loads(result.read_text())["metrics"]["max_loop_seam_px"], 16.)

    def test_measurement_is_finite_for_a_single_pose_and_rejects_nonfinite_data(self):
        with self.assertRaisesRegex(ValueError, "secmotion requires a nonempty bones list"):
            self.mod.run({}, self.dest, Path, None)
        clip = self.dest / "clip.json"
        for data, expected in (({"frames": [{"x": 1}]}, True), ({"frames": [{"x": float("nan")}]}, False),
                               ({"frames": []}, False)):
            with self.subTest(data=data):
                clip.write_text(json.dumps(data), encoding="utf-8")
                self.assertEqual(self.mod.measure({}, clip), {"finite_poses": expected})


if __name__ == "__main__":
    unittest.main()
