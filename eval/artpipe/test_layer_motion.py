"""Tests for `layer_motion`: 3D tilted turn, 3D hinge (including seen from behind), slide, bend, flow, uncovered."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import layer_motion  # noqa: E402
import layerset  # noqa: E402


def _project(pts3d, K):
    p = np.asarray(pts3d, dtype=np.float64) @ K.T
    return p[..., :2] / p[..., 2:3]


def _make_hinge_scene(*, width=320, height=240, focal_px=350.0, picture=None,
                      hinge_x=-0.6, hinge_z=4.0, L0=1.2, L1=0.6, rest_open_deg=25.0,
                      right_hinged=False, reverse_winding=False, range_deg=(-25, 130)):
    """Build an exact synthetic 3D hinged leaf and its tree + ground-truth projector."""
    cx = (picture[0] + picture[2]) / 2.0 if picture else width / 2.0
    cy = (picture[1] + picture[3]) / 2.0 if picture else height / 2.0
    K = np.array([[focal_px, 0.0, cx], [0.0, focal_px, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    t0 = np.array([hinge_x, -L0 / 2.0, hinge_z], dtype=np.float64)
    r1 = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    r2_flat = np.array([-1.0 if right_hinged else 1.0, 0.0, 0.0], dtype=np.float64)
    n_flat = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    ro = math.radians(rest_open_deg)
    r2 = math.cos(ro) * r2_flat + math.sin(ro) * n_flat
    n_view = -math.sin(ro) * r2_flat + math.cos(ro) * n_flat
    # Verify n_view actually points towards viewer at rest.
    C0 = t0 + 0.5 * L0 * r1 + 0.5 * L1 * r2
    if float(np.dot(n_view, C0)) > 0:
        n_view = -n_view

    def gt(angle_deg):
        th = math.radians(angle_deg)
        r2_t = math.cos(th) * r2 + math.sin(th) * n_view
        n_t = math.cos(th) * n_view - math.sin(th) * r2
        c3 = np.array([t0, t0 + L0 * r1, t0 + L0 * r1 + L1 * r2_t, t0 + L1 * r2_t])
        if reverse_winding:
            c3 = c3[[1, 0, 3, 2]]
        C_t = t0 + 0.5 * L0 * r1 + 0.5 * L1 * r2_t
        dot = float(np.dot(n_t, C_t) / np.linalg.norm(C_t))
        side = "front" if dot < -1e-4 else ("back" if dot > 1e-4 else "edge")
        return _project(c3, K), side

    rest_uv, _ = gt(0.0)
    tree = {
        "schema": "artpipe.parttree/1", "width": width, "height": height,
        "camera": {"focal_px": focal_px, "by": "caller"},
        **({"picture": picture} if picture is not None else {}),
        "parts": [{
            "name": "door", "role": "object", "parent": None,
            "faces": {"back": "door_back", "thick": 3},
            "motion": {"kind": "hinge", "range": list(range_deg), "plane": rest_uv.tolist(), "size": [L0, L1]},
        }],
    }
    return tree, rest_uv, gt


class MotionMathTests(unittest.TestCase):
    def test_2d_turn_and_parent_chain_composition(self):
        tree = {
            "schema": "artpipe.parttree/1", "width": 200, "height": 200,
            "parts": [
                {"name": "upper", "parent": None, "joint": {"x": 50, "y": 50},
                 "motion": {"kind": "turn", "range": [-90, 90]}},
                {"name": "lower", "parent": "upper", "joint": {"x": 100, "y": 50},
                 "motion": {"kind": "turn", "range": [-90, 90]}},
            ],
        }
        # Upper +90 CW around (50,50) moves elbow (100,50) -> (50,100); lower +90 CW around elbow moves hand (150,50) -> (0,100).
        got = layer_motion.points(tree, "lower", {"upper": 90, "lower": 90}, np.array([[100.0, 50.0], [150.0, 50.0]]))
        np.testing.assert_allclose(got, [[50.0, 100.0], [0.0, 100.0]], atol=1e-9)
        # Rest returns identity.
        np.testing.assert_allclose(layer_motion.matrix(tree, "lower", {}), np.eye(3), atol=1e-12)

    def test_tilted_wheel_matches_3d_projection_both_windings(self):
        K = np.array([[400.0, 0.0, 160.0], [0.0, 400.0, 120.0], [0.0, 0.0, 1.0]])
        center = np.array([0.4, -0.1, 3.8])
        R = 0.7
        yaw, pitch = math.radians(38.0), math.radians(-18.0)
        Ry = np.array([[math.cos(yaw), 0, math.sin(yaw)], [0, 1, 0], [-math.sin(yaw), 0, math.cos(yaw)]])
        Rx = np.array([[1, 0, 0], [0, math.cos(pitch), -math.sin(pitch)], [0, math.sin(pitch), math.cos(pitch)]])
        B = Rx @ Ry
        u, v = B[:, 0], B[:, 1]
        local = np.array([[-R, -R], [R, -R], [R, R], [-R, R]])

        def gt(angle_deg):
            th = math.radians(angle_deg)
            c, s = math.cos(th), math.sin(th)
            pts = [center + (c * x - s * y) * u + (s * x + c * y) * v for x, y in local]
            return _project(pts, K)

        rest = gt(0.0)
        hub_uv = _project(center[None, :], K)[0]
        for rev in (False, True):
            quad = rest[::-1] if rev else rest
            tree = {
                "schema": "artpipe.parttree/1", "width": 320, "height": 240,
                "camera": {"focal_px": 400.0, "by": "caller"},
                "parts": [{
                    "name": "wheel", "parent": None,
                    "joint": {"x": float(hub_uv[0]), "y": float(hub_uv[1])},
                    "motion": {"kind": "turn", "range": [-180, 180], "plane": quad.tolist(), "size": [1.0, 1.0]},
                }],
            }
            for ang in (-135, -90, 35, 90, 180):
                got = layer_motion.points(tree, "wheel", {"wheel": ang}, rest)
                np.testing.assert_allclose(got, gt(ang), atol=1e-6, err_msg=f"rev={rev} ang={ang}")

    def test_hinge_front_back_windings_and_picture_centre(self):
        # Test left-hinged, right-hinged, reversed corner winding, and enlarged canvas with `picture` rect!
        cases = [
            dict(right_hinged=False, reverse_winding=False, picture=None),
            dict(right_hinged=True, reverse_winding=False, picture=None),
            dict(right_hinged=False, reverse_winding=True, picture=None),
            dict(width=400, height=300, picture=[40, 30, 360, 270], right_hinged=False, reverse_winding=False),
        ]
        for kw in cases:
            tree, rest_uv, gt = _make_hinge_scene(**kw)
            for ang in (-25, 0, 30, 75, 110, 130):
                expected_uv, expected_side = gt(ang)
                M = layer_motion.matrix(tree, "door", {"door": ang})
                got_uv = layer_motion.points(tree, "door", {"door": ang}, rest_uv)
                got_side = layer_motion.facing(tree, "door", {"door": ang})
                np.testing.assert_allclose(got_uv, expected_uv, atol=1e-6, err_msg=f"kw={kw} ang={ang}")
                self.assertEqual(got_side, expected_side, f"kw={kw} ang={ang}")
                if expected_side == "back":
                    # Seen from behind: determinant flips negative, homogeneous w stays positive!
                    self.assertLess(np.linalg.det(M), 0.0)
                    hom = np.column_stack([rest_uv, np.ones(4)]) @ M.T
                    self.assertTrue(np.all(hom[:, 2] > 0.0))

    def test_hinge_exact_edge_on_is_finite_and_behind_camera_refused(self):
        # Centered door at x=0, z=4, flat at rest: exact edge-on is at +90 deg!
        tree, rest_uv, _ = _make_hinge_scene(hinge_x=0.0, hinge_z=4.0, L0=1.2, L1=0.6, rest_open_deg=0.0, range_deg=(-45, 140))
        M90 = layer_motion.matrix(tree, "door", {"door": 90.0})
        self.assertTrue(np.all(np.isfinite(M90)))
        self.assertEqual(layer_motion.facing(tree, "door", {"door": 90.0}), "edge")
        # Door very close to camera (z=0.4, leaf width L1=1.0) swings behind camera at +45 deg -> refused!
        tree_close, _, _ = _make_hinge_scene(hinge_x=-0.2, hinge_z=0.4, L0=0.5, L1=1.0, rest_open_deg=0.0, range_deg=(-10, 90))
        with self.assertRaisesRegex(ValueError, "behind the camera"):
            layer_motion.matrix(tree_close, "door", {"door": 45.0})

    def test_slide_flow_and_bend(self):
        tree = {
            "schema": "artpipe.parttree/1", "width": 200, "height": 200,
            "parts": [
                {"name": "drawer", "parent": None, "joint": {"x": 20, "y": 50},
                 "motion": {"kind": "slide", "range": [0, 40], "to": [60, 50]}},
                {"name": "river", "parent": None,
                 "motion": {"kind": "flow", "range": [-30, 30], "line": [[0, 100], [100, 100]]}},
                {"name": "ribbon", "parent": None,
                 "motion": {"kind": "bend", "range": [-90, 90], "line": [[100, 50], [100, 150]]}},
                {"name": "tassel", "parent": "ribbon", "joint": {"x": 100, "y": 150}},
            ],
        }
        # Slide 25 px along +x
        np.testing.assert_allclose(layer_motion.points(tree, "drawer", {"drawer": 25}, [20.0, 50.0]), [45.0, 50.0], atol=1e-9)
        # Flow 15 px along +x
        np.testing.assert_allclose(layer_motion.points(tree, "river", {"river": 15}, [10.0, 100.0]), [25.0, 100.0], atol=1e-9)
        # Bend 90 deg CW over length L=100 along +y: circular arc of radius R = L / (pi/2) = 200/pi.
        # Root stays fixed at (100, 50); tip moves to (100 - R, 50 + R) (curves left in y-down coords!).
        R = 100.0 / (math.pi / 2.0)
        got = layer_motion.points(tree, "ribbon", {"ribbon": 90}, np.array([[100.0, 50.0], [100.0, 150.0]]))
        np.testing.assert_allclose(got[0], [100.0, 50.0], atol=1e-9)
        np.testing.assert_allclose(got[1], [100.0 - R, 50.0 + R], atol=1e-6)
        # Child of bend inherits exact curved deformation via points().
        got_child = layer_motion.points(tree, "tassel", {"ribbon": 90}, [100.0, 150.0])
        np.testing.assert_allclose(got_child, [100.0 - R, 50.0 + R], atol=1e-6)


class MotionBrokenCasesTests(unittest.TestCase):
    def test_value_past_range_is_refused(self):
        tree = {
            "schema": "artpipe.parttree/1", "width": 100, "height": 100,
            "parts": [
                {"name": "arm", "parent": None, "joint": {"x": 50, "y": 50},
                 "motion": {"kind": "turn", "range": [-30, 45]}},
                {"name": "hand", "parent": "arm"},
            ],
        }
        with self.assertRaisesRegex(ValueError, "outside its range"):
            layer_motion.matrix(tree, "arm", {"arm": 46})
        with self.assertRaisesRegex(ValueError, "outside its range"):
            layer_motion.matrix(tree, "arm", {"arm": -31})
        with self.assertRaisesRegex(ValueError, "outside its range"):
            layer_motion.points(tree, "hand", {"arm": 60}, [50.0, 70.0])
        with self.assertRaisesRegex(ValueError, "has no motion"):
            layer_motion.matrix(tree, "hand", {"hand": 5})
        with self.assertRaisesRegex(ValueError, "finite"):
            layer_motion.matrix(tree, "arm", {"arm": float("nan")})

    def test_cycle_and_duplicate_name_are_refused(self):
        cyclic = {
            "schema": "artpipe.parttree/1",
            "parts": [{"name": "a", "parent": "b"}, {"name": "b", "parent": "a"}],
        }
        with self.assertRaisesRegex(ValueError, "cycle"):
            layer_motion.matrix(cyclic, "a", {})
        dup = {
            "schema": "artpipe.parttree/1",
            "parts": [{"name": "a", "parent": None}, {"name": "a", "parent": None}],
        }
        with self.assertRaisesRegex(ValueError, "more than once"):
            layer_motion.matrix(dup, "a", {})


class UncoveredTests(unittest.TestCase):
    def test_uncovered_marks_motion_joint_round_and_free_rim(self):
        w, h = 100, 80
        ls = layerset.LayerSet(w, h)
        bg = np.full((h, w, 4), (100, 120, 140, 255), dtype=np.uint8)
        slider = np.zeros((h, w, 4), dtype=np.uint8)
        slider[20:40, 20:40] = (200, 80, 60, 255)
        rock = np.zeros((h, w, 4), dtype=np.uint8)
        rock[45:75, 55:85] = (120, 110, 100, 255)
        arm = np.zeros((h, w, 4), dtype=np.uint8)
        arm[10:25, 60:75] = (60, 160, 90, 255)
        ls.add("bg", bg, role="background")
        ls.add("slider", slider)
        ls.add("rock", rock)
        ls.add("arm", arm)
        tree = {
            "schema": "artpipe.parttree/1", "width": w, "height": h,
            "parts": [
                {"name": "bg", "role": "scene", "parent": None},
                {"name": "slider", "role": "object", "parent": None, "joint": {"x": 30, "y": 30},
                 "motion": {"kind": "slide", "range": [0, 25], "to": [50, 30]}},
                {"name": "rock", "role": "object", "parent": None},
                {"name": "arm", "role": "character", "parent": "bg", "joint": {"x": 67, "y": 15, "half": 5},
                 "motion": {"kind": "turn", "range": [-30, 30]}},
            ],
        }
        unc = layer_motion.uncovered(ls, tree, step=10.0, free=0.08)
        # Slider moved right by 25 px -> all of bg[20:40, 20:40] was uncovered!
        self.assertTrue(unc["bg"][22:38, 22:38].all())
        # Rock is static foreground -> free=0.08 (8 px rim) uncovers its border on bg, leaving inner core covered!
        self.assertTrue(unc["bg"][46, 56])
        self.assertFalse(unc["bg"][60, 70])
        # With free=0, static rock uncovers nothing on bg!
        unc0 = layer_motion.uncovered(ls, tree, step=10.0, free=0.0)
        self.assertFalse(unc0["bg"][46, 56])
        # Joint round (half=5 + 4 px margin) is marked on both arm and its parent bg!
        self.assertTrue(unc["arm"][15, 67])
        self.assertTrue(unc["bg"][15, 67])


class ShadowAndFlowTests(unittest.TestCase):
    def test_a_shadow_goes_with_a_slide_and_stays_under_a_turn(self):
        tree = {
            "schema": "artpipe.parttree/1", "width": 200, "height": 200,
            "parts": [
                {"name": "box", "role": "object", "parent": None, "box": [40, 40, 80, 80],
                 "joint": {"x": 60, "y": 60}, "motion": {"kind": "slide", "range": [0, 50], "to": [110, 60]}},
                {"name": "box_sh", "role": "shadow", "of": "box", "parent": None, "box": [45, 75, 85, 95]},
                {"name": "sign", "role": "object", "parent": None, "box": [120, 40, 160, 80],
                 "joint": {"x": 140, "y": 40}, "motion": {"kind": "swing", "range": [-45, 45]}},
                {"name": "sign_sh", "role": "shadow", "of": "sign", "parent": None, "box": [120, 82, 160, 96]},
            ],
        }
        # Pure slide shifts shadow identically with full opacity.
        r_slide = layer_motion.shadow_motion(tree, "box_sh", {"box": 30.0})
        self.assertEqual(r_slide["mode"], "shift")
        self.assertEqual(r_slide["opacity"], 1.0)
        np.testing.assert_allclose(r_slide["matrix"][:2, 2], [30.0, 0.0], atol=1e-6)
        # Wheels that turn on the sliding box change nothing in its shadow.
        tree["parts"].append({"name": "wheel", "role": "object", "parent": "box", "of": "box", "box": [44, 70, 54, 80],
                              "joint": {"x": 49, "y": 75}, "motion": {"kind": "turn", "range": [0, 360]}})
        both = layer_motion.shadow_motion(tree, "box_sh", {"box": 30.0, "wheel": 90.0})
        np.testing.assert_allclose(both["matrix"], r_slide["matrix"], atol=1e-6)
        # A turning caster without ground and light leaves its shadow as drawn, and the reason is told.
        r_rot = layer_motion.shadow_motion(tree, "sign_sh", {"sign": 45.0})
        self.assertEqual((r_rot["mode"], r_rot["opacity"]), ("left", 1.0))
        np.testing.assert_array_equal(r_rot["matrix"], np.eye(3))
        self.assertIn("no plane is known", r_rot["why"])

    def test_a_turning_casters_shadow_moves_only_on_level_ground_and_not_for_wheels_or_awnings(self):
        ground = [[60, 120], [140, 120], [190, 190], [10, 190]]
        post = [[95, 40], [105, 40], [105, 140], [95, 140]]
        flap = [[60, 60], [140, 60], [140, 100], [60, 100]]
        wall = [[10, 20], [190, 20], [190, 150], [10, 150]]

        def told(plane, box, joint, kind="turn", ground=ground, light=(-.2, -.7, -.7)):
            tree = {"schema": "artpipe.parttree/1", "width": 200, "height": 200, "camera": {"focal_px": 200, "by": "caller"},
                    "parts": [{"name": "floor", "role": "scene", "parent": None, "plane": ground, "size": [2.0, 2.0]},
                              {"name": "cast", "role": "shadow", "of": "it", "on": "floor", "parent": None, "box": [100, 130, 150, 150]},
                              {"name": "it", "role": "object", "parent": None, "box": box, "joint": dict(zip("xy", joint)),
                               "motion": {"kind": kind, "range": [-40, 40], "plane": plane,
                                          "size": [(plane[1][0] - plane[0][0]) / 100, (plane[2][1] - plane[1][1]) / 100]}}]}
            if light:
                tree["light"] = {"dir": list(light), "by": "caller"}
            return layer_motion.shadow_motion(tree, "cast", {"it": 20.0})

        moved = told(post, [95, 40, 105, 140], (100, 140))
        self.assertEqual((moved["mode"], moved["on"]), ("plane", "floor"))
        self.assertIn("projected", moved["why"])
        for word, still in (("wheel", told(post, [50, 90, 150, 190], (100, 140))),
                            ("awning", told(flap, [60, 60, 140, 100], (100, 60), "hinge")),
                            ("level ground", told(post, [95, 40, 105, 140], (100, 140), ground=wall)),
                            ("no single light", told(post, [95, 40, 105, 140], (100, 140), light=None))):
            with self.subTest(word):
                self.assertEqual(still["mode"], "left")
                self.assertIn(word, still["why"])

    def test_prepare_flow_handles_repeating_and_curved_nonrepeating(self):
        h, w = 80, 120
        # 1) Already periodic horizontal sine texture -> no blending needed!
        rep = np.zeros((h, w, 4), dtype=np.uint8)
        yy, xx = np.mgrid[0:h, 0:w]
        mask = (xx >= 10) & (xx < 110) & (yy >= 20) & (yy < 60)
        val = (128 + 80 * np.sin(2.0 * np.pi * (xx - 10) / 100.0)).astype(np.uint8)
        rep[mask, 0] = val[mask]
        rep[mask, 1] = val[mask]
        rep[mask, 2] = 200
        rep[mask, 3] = 255
        row_rep = {"name": "belt", "motion": {"kind": "flow", "line": [[10, 40], [110, 40]], "range": [20, 40]}}
        fi_rep = layer_motion.prepare_flow(rep, row_rep)
        self.assertFalse(fi_rep["blended"])
        self.assertLess(fi_rep["seam_after"]["mean"], 6.0)

        # 2) Curved non-repeating smoke/river -> blends cleanly and stays inside alpha outline!
        curv = np.zeros((h, w, 4), dtype=np.uint8)
        line = [[15, 60], [60, 25], [105, 55]]
        t_x = np.clip((xx - 15.0) / 90.0, 0.0, 1.0)
        # Tube along the 2-segment V-curve.
        d1 = np.abs((yy - 60) * 45 - (xx - 15) * (-35)) / math.hypot(45, 35)
        d2 = np.abs((yy - 25) * 45 - (xx - 60) * 30) / math.hypot(45, 30)
        in_c = (((xx >= 15) & (xx <= 60) & (d1 <= 10)) | ((xx >= 60) & (xx <= 105) & (d2 <= 10)))
        curv[in_c, 0] = np.clip(40 + 180 * t_x, 0, 255)[in_c].astype(np.uint8)
        curv[in_c, 1] = np.clip(180 - 110 * t_x, 0, 255)[in_c].astype(np.uint8)
        curv[in_c, 2] = 220
        curv[in_c, 3] = 255
        row_curv = {"name": "smoke", "motion": {"kind": "flow", "line": line, "range": [15, 35]}}
        fi_curv = layer_motion.prepare_flow(curv, row_curv)
        self.assertFalse(fi_curv["straight"])
        self.assertTrue(fi_curv["blended"])
        self.assertGreater(fi_curv["seam_before"]["mean"], 50.0)
        self.assertLess(fi_curv["seam_after"]["mean"], 10.0)
        moved = layer_motion.render_flow(curv, fi_curv, 25.0)
        np.testing.assert_array_equal(moved[..., 3], curv[..., 3])

    def test_flow_keeps_broad_light_in_place(self):
        # Waves on a river that grows darker downstream: the waves run, the darkness stays where it is.
        h, w = 60, 240
        yy, xx = np.mgrid[0:h, 0:w]
        pic = np.full((h, w, 4), 255, dtype=np.uint8)
        ramp = 200.0 - 0.6 * xx
        pic[..., :3] = np.clip(ramp + 18 * np.sin(2 * np.pi * xx / 24.0 + yy / 5.0), 0, 255)[..., None].astype(np.uint8)
        row = {"name": "river", "motion": {"kind": "flow", "line": [[0, 30], [240, 30]], "range": [30, 30]}}
        info = layer_motion.prepare_flow(pic, row)
        self.assertTrue(info["blended"])
        for shift in (0.0, 40.0, 95.0, 150.0):
            got = layer_motion.render_flow(pic, info, shift)[..., 0].astype(float)
            for x in (40, 120, 200):
                self.assertLess(abs(got[:, x - 24:x + 24].mean() - ramp[0, x]), 10.0, (shift, x))
            self.assertGreater(got[:, 40:200].std(axis=0).mean(), 6.0)  # waves everywhere, also where the ends join
        self.assertGreater(np.abs(layer_motion.render_flow(pic, info, 12.0).astype(int) - layer_motion.render_flow(pic, info, 0.0)).mean(), 5.0)

    def test_squeeze_tells_pixels_per_pixel(self):
        kx, ky = layer_motion.squeeze(np.diag([0.25, 2.0, 1.0]), (10, 10, 50, 90))
        self.assertAlmostEqual(kx, 0.25)
        self.assertAlmostEqual(ky, 2.0)

    def test_broken_shadow_plane_reports_error_instead_of_silent_fallback(self):
        bad_plane = [[10, 10], [20, 10], [30, 10], [40, 10]]  # collinear -> degenerate homography
        tree = {
            "schema": "artpipe.parttree/1", "width": 200, "height": 200,
            "camera": {"focal_px": 200, "by": "caller"},
            "light": {"dir": [-0.2, -0.7, -0.7], "by": "caller"},
            "parts": [
                {"name": "floor", "role": "scene", "parent": None, "plane": bad_plane, "size": [2.0, 2.0]},
                {"name": "cart", "role": "object", "parent": None, "box": [40, 40, 80, 80],
                 "joint": {"x": 60, "y": 60}, "motion": {"kind": "slide", "range": [0, 50], "to": [110, 60]}},
                {"name": "cart_sh", "role": "shadow", "of": "cart", "on": "floor", "parent": None, "box": [45, 75, 85, 95]},
                {"name": "post", "role": "object", "parent": None, "box": [95, 40, 105, 140],
                 "joint": {"x": 100, "y": 140},
                 "motion": {"kind": "turn", "range": [-40, 40], "plane": [[95, 40], [105, 40], [105, 140], [95, 140]], "size": [0.1, 1.0]}},
                {"name": "post_sh", "role": "shadow", "of": "post", "on": "floor", "parent": None, "box": [100, 130, 150, 150]},
            ],
        }
        sh_slide = layer_motion.shadow_motion(tree, "cart_sh", {"cart": 25.0})
        self.assertEqual(sh_slide["mode"], "shift")
        self.assertIn("floor", sh_slide["why"])
        self.assertIn("floor", sh_slide.get("error", ""))

        sh_turn = layer_motion.shadow_motion(tree, "post_sh", {"post": 20.0})
        self.assertEqual(sh_turn["mode"], "left")
        self.assertIn("floor", sh_turn["why"])

        fit = layer_motion.shadow_unit(tree, "post_sh", ["post"], np.ones((200, 200), np.uint8) * 255, np.ones((200, 200), np.uint8) * 255)
        self.assertIsNotNone(fit)
        self.assertEqual(fit.get("status"), "not checked")
        self.assertIn("floor", fit.get("error", ""))


class TiedParts(unittest.TestCase):
    """A hook hangs on a boom that turns: it stays upright, in a pose, in a loop and after the boom got another name."""

    def tree(self, **tied):
        hook = {"kind": "swing", "range": [-20, 20], "tied": {"to": "boom", "values": [[-20, 20], [0, 0], [20, -20]], **tied}}
        return {"schema": "artpipe.parttree/1", "width": 80, "height": 60, "parts": [
            {"name": "boom", "role": "object", "parent": None, "joint": {"x": 10, "y": 50},
             "motion": {"kind": "turn", "range": [-20, 20], "seconds": 4}},
            {"name": "hook", "role": "object", "parent": "boom", "joint": {"x": 60, "y": 10}, "motion": hook}]}

    def layers(self):
        s = layerset.LayerSet(80, 60)
        for name, box in (("boom", (10, 8, 60, 14)), ("hook", (58, 10, 62, 40))):
            a = np.zeros((60, 80, 4), np.uint8)
            a[box[1]:box[3], box[0]:box[2]] = 255
            s.add(name, a)
        return s

    def test_what_is_tied_goes_with_its_driver(self):
        import layer_move
        import layer_tree

        tree, s = self.tree(), self.layers()
        self.assertEqual(layer_tree.problems(tree), [])
        self.assertEqual(layer_motion.tied_values(tree, {"boom": 10}), {"boom": 10, "hook": -10})
        self.assertEqual(layer_motion.tied_values(tree, {"boom": 10, "hook": 3})["hook"], 3)
        both = layer_motion.matrix(tree, "hook", layer_motion.tied_values(tree, {"boom": 20}))
        np.testing.assert_allclose(both[:2, :2], np.eye(2), atol=1e-9)
        stack = layer_move.Stack(s, tree)
        np.testing.assert_array_equal(stack.stack({"boom": 20}, [0, 0, 80, 60]), stack.stack({"boom": 20, "hook": -20}, [0, 0, 80, 60]))
        runs, still = layer_motion.running(tree, ["boom", "hook"])
        self.assertEqual((still, runs["hook"]["seconds"]), ([], 4.0))
        for u in (0, .1, .25, .6):
            self.assertAlmostEqual(layer_motion.loop_value(runs["hook"], u), -layer_motion.loop_value(runs["boom"], u))
        runs, still = layer_motion.running(tree, ["boom", "hook"], {"boom": False})
        self.assertEqual((runs, {x["name"] for x in still}), ({}, {"boom", "hook"}))

    def test_a_tie_that_cannot_hold_is_told(self):
        import layer_tree

        for tied, word in (({"to": "crane"}, "another part"), ({"to": "hook"}, "circle"), ({"values": [[0, 1], [20, 2]]}, "[0, 0]"),
                           ({"values": [[0, 0], [20, 40]]}, "range"), ({"values": [[0, 0]]}, "pairs")):
            with self.subTest(tied=tied):
                self.assertIn(word, " ".join(layer_tree.problems(self.tree(**tied))))
        tree = self.tree()
        layer_tree._rename_lists(tree, {"boom": "jib"})
        self.assertEqual(tree["parts"][1]["motion"]["tied"]["to"], "jib")
        layer_tree._rename_lists(tree, {"jib": None})
        self.assertNotIn("tied", tree["parts"][1]["motion"])

    def test_tied_pause_and_transitive_idle_scaling(self):
        from capabilities.cutoutrig import run as cutoutrig_run

        tree = {"schema": "artpipe.parttree/1", "width": 100, "height": 100, "parts": [
            {"name": "boom", "role": "object", "parent": None, "joint": {"x": 10, "y": 10},
             "motion": {"kind": "turn", "range": [-30, 30], "seconds": 4}},
            {"name": "hook", "role": "object", "parent": "boom", "joint": {"x": 40, "y": 10},
             "motion": {"kind": "swing", "range": [-30, 30], "tied": {"to": "boom", "values": [[-30, -30], [0, 0], [30, 30]]}}},
            {"name": "load", "role": "object", "parent": "hook", "joint": {"x": 40, "y": 40},
             "motion": {"kind": "swing", "range": [-30, 30], "tied": {"to": "hook", "values": [[-30, -30], [0, 0], [30, 30]]}}},
        ]}
        runs, still = layer_motion.running(tree, ["boom", "hook", "load"], {"*": True})
        self.assertEqual(still, [])
        vals = {n: round(cutoutrig_run._layerset_pose_value(None, r, 0.25, "idle"), 3) for n, r in runs.items()}
        self.assertEqual(vals, {"boom": 10.5, "hook": 10.5, "load": 10.5})

        paused, why = layer_motion.running(tree, ["boom", "hook", "load"], {"boom": True, "hook": False})
        self.assertEqual(list(paused), ["boom"])
        self.assertEqual({x["name"] for x in why}, {"hook", "load"})


if __name__ == "__main__":
    unittest.main()
