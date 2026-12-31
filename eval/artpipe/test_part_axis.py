"""Unit tests for `tools/artpipe/part_axis.py` (piece 5: moving parts, axis, plane, twins, door leaf)."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest
from unittest import mock

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import layer_motion
import part_axis


def _rot3(axis, deg):
    ax = np.asarray(axis, dtype=np.float64)
    ax /= np.linalg.norm(ax)
    a = math.radians(deg)
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]], dtype=np.float64)
    return np.eye(3) + math.sin(a) * K + (1.0 - math.cos(a)) * (K @ K)


def _proj(pts, focal, cx, cy):
    p = np.asarray(pts, dtype=np.float64)
    return np.column_stack([p[:, 0] / p[:, 2] * focal + cx, p[:, 1] / p[:, 2] * focal + cy])


def _make_tilted_wheel(w=480, h=360, focal=560.0, tilt_deg=32.0, yaw_deg=0.0, n_twins=4, occlude_first=True):
    """Render an exact perspective 4-sail wheel with directional place lighting and optional occlusion."""
    cx, cy = w / 2.0, h / 2.0
    R = _rot3([0, 1, 0], tilt_deg) @ _rot3([1, 0, 0], yaw_deg)
    origin = np.array([0.0, 0.0, 5.2], dtype=np.float64)
    true_center = _proj([origin], focal, cx, cy)[0]

    # Spatial lighting gradient across image (brighter top-left, darker bottom-right)
    yy, xx = np.mgrid[:h, :w]
    light = 1.0 + 0.18 * (0.5 - xx / w) + 0.16 * (0.5 - yy / h)

    rgb = np.full((h, w, 3), 185, dtype=np.uint8)
    masks = {}
    gt_rgbs = {}
    step = 360.0 / n_twins
    for k in range(n_twins):
        ang = math.radians(17.0 + k * step)
        ca, sa = math.cos(ang), math.sin(ang)
        # Asymmetric sail polygon in wheel local XY plane
        local = np.array([
            [0.18, -0.06, 0.0],
            [1.35, -0.06, 0.0],
            [1.35, 0.34, 0.0],
            [0.32, 0.34, 0.0],
        ], dtype=np.float64)
        rot_l = np.column_stack([
            local[:, 0] * ca - local[:, 1] * sa,
            local[:, 0] * sa + local[:, 1] * ca,
            local[:, 2],
        ])
        pts_3d = rot_l @ R.T + origin
        pts_2d = _proj(pts_3d, focal, cx, cy)
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [np.rint(pts_2d).astype(np.int32)], 1)
        mb = m > 0
        # Base warm tan colour modulated by spatial place lighting
        col = np.clip(np.rint(np.array([195, 145, 105])[None, None, :] * light[..., None]), 0, 255).astype(np.uint8)
        gt_rgbs[f"sail_{k+1}"] = np.dstack([col, mb.astype(np.uint8) * 255])
        rgb[mb] = col[mb]
        masks[f"sail_{k+1}"] = mb

    # Hub disc
    th = np.linspace(0, 2 * math.pi, 32, endpoint=False)
    hub_3d = np.column_stack([0.20 * np.cos(th), 0.20 * np.sin(th), np.zeros_like(th)]) @ R.T + origin
    hm = np.zeros((h, w), np.uint8)
    cv2.fillPoly(hm, [np.rint(_proj(hub_3d, focal, cx, cy)).astype(np.int32)], 1)
    masks["hub"] = hm > 0
    rgb[masks["hub"]] = (90, 65, 45)

    if occlude_first:
        # Occlude middle third of sail_1 with a dark foreground post
        ys, xs = np.nonzero(masks["sail_1"])
        px0, px1 = int(np.percentile(xs, 30)), int(np.percentile(xs, 72))
        post = np.zeros((h, w), bool)
        post[:, px0:px1] = True
        rgb[post] = (55, 48, 42)
        masks["post"] = post
        for k in range(n_twins):
            masks[f"sail_{k+1}"] = masks[f"sail_{k+1}"] & ~post

    return rgb, masks, gt_rgbs, true_center, tilt_deg


def _make_door(w=480, h=360, focal=540.0, open_deg=38.0, cam_yaw=16.0, aspect=2.1,
               knob=True, occlude_bottom=True):
    """Render an exact perspective door ajar with symmetric panels, optional knob, and optional occluder."""
    cx, cy = w / 2.0, h / 2.0
    R_wall = _rot3([0, 1, 0], cam_yaw)
    origin = np.array([-0.5, -aspect / 2.0, 4.6], dtype=np.float64)
    # Corners: [hinge_top, hinge_bot, latch_bot, latch_top] -> side 0->1 is hinge height `aspect`, side 1->2 is width 1
    rect = np.array([[0.0, 0.0, 0.0], [0.0, aspect, 0.0], [1.0, aspect, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)
    op_3d = rect @ R_wall.T + origin
    op_2d = _proj(op_3d, focal, cx, cy)

    # Positive open_deg swings latch towards camera (-Z): in camera coords (x right, y down, z into scene),
    # rotating [1,0,0] around +Y by +theta gives [cos, 0, -sin], moving latch towards -Z (camera)!
    D = _rot3([0, 1, 0], open_deg)
    lf_3d = rect @ D.T @ R_wall.T + origin
    lf_2d = _proj(lf_3d, focal, cx, cy)

    rgb = np.full((h, w, 3), 230, dtype=np.uint8)
    op_m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(op_m, [np.rint(op_2d).astype(np.int32)], 1)
    rgb[op_m > 0] = (95, 110, 130)  # room behind

    # Render textured panelled door leaf in canonical space then warp to lf_2d
    cw, ch = 160, int(round(160 * aspect))
    tex = np.full((ch, cw, 3), (155, 108, 68), dtype=np.uint8)
    # 2x2 symmetric raised panels
    for x0, x1 in ((22, 70), (90, 138)):
        for y0, y1 in ((28, 145), (185, 302)):
            tex[y0:y1, x0:x1] = (128, 86, 52)
            cv2.rectangle(tex, (x0, y0), (x1, y1), (95, 62, 36), 2)
    if knob:
        cv2.circle(tex, (146, ch // 2), 8, (220, 185, 55), -1)

    dst = np.array([[0.0, 0.0], [0.0, ch], [cw, ch], [cw, 0.0]], dtype=np.float64)
    H = part_axis._homography(dst, lf_2d)
    lf_rgb = cv2.warpPerspective(tex, H, (w, h), flags=cv2.INTER_LINEAR)
    lf_m = cv2.warpPerspective(np.full((ch, cw), 255, np.uint8), H, (w, h), flags=cv2.INTER_LINEAR) > 127
    if knob:
        # Small protruding doorknob bump on the latch edge
        mid_latch = 0.5 * (lf_2d[2] + lf_2d[3])
        cv2.circle(lf_m_u8 := lf_m.astype(np.uint8), (int(round(mid_latch[0] + 4)), int(round(mid_latch[1]))), 6, 1, -1)
        lf_m = lf_m_u8 > 0
        cv2.circle(lf_rgb, (int(round(mid_latch[0] + 4)), int(round(mid_latch[1]))), 6, (220, 185, 55), -1)

    rgb[lf_m] = lf_rgb[lf_m]
    gt_leaf = np.dstack([lf_rgb, lf_m.astype(np.uint8) * 255])

    masks = {"door_opening": op_m > 0, "door_leaf": lf_m.copy()}
    if occlude_bottom:
        # Occlude bottom-left corner of door leaf with a cyan vase
        bx0 = int(lf_2d[1, 0] - 18)
        bx1 = int(lf_2d[1, 0] + 0.65 * (lf_2d[2, 0] - lf_2d[1, 0]))
        by0 = int(lf_2d[0, 1] + 0.62 * (lf_2d[1, 1] - lf_2d[0, 1]))
        vase = np.zeros((h, w), bool)
        vase[by0:, max(0, bx0):min(w, bx1)] = True
        rgb[vase] = (75, 165, 195)
        masks["vase"] = vase
        masks["door_leaf"] = masks["door_leaf"] & ~vase

    return rgb, masks, gt_leaf, op_2d, lf_2d


class PartAxisTests(unittest.TestCase):
    def test_tilted_wheel_axis_and_repeat_with_place_lighting(self):
        rgb, masks, gt_rgbs, true_center, true_tilt = _make_tilted_wheel(tilt_deg=34.0, yaw_deg=10.0, occlude_first=True)
        h, w = rgb.shape[:2]
        twins = ["sail_1", "sail_2", "sail_3", "sail_4"]
        tree = {
            "schema": "artpipe.parttree/1", "width": w, "height": h,
            "parts": [{"name": "hub", "motion": {"kind": "turn"}}, *[{"name": t, "parent": "hub"} for t in twins]],
        }
        res = part_axis.measure(rgb, masks, tree, "hub")
        row = next(r for r in res["parts"] if r["name"] == "hub")
        est_c = np.array([row["joint"]["x"], row["joint"]["y"]])
        ys, xs = np.nonzero(np.any([masks[t] for t in twins], axis=0))
        size = max(xs.max() - xs.min(), ys.max() - ys.min())

        # Bar from WORK.md: within 2% of part size and 5 degrees
        self.assertLess(float(np.linalg.norm(est_c - true_center)) / size, 0.02)
        self.assertLess(abs(row["motion"]["tilt_deg"] - math.degrees(math.acos(math.cos(math.radians(34)) * math.cos(math.radians(10))))), 5.0)
        self.assertGreater(row["joint"]["sure"], 0.85)
        self.assertEqual(row["twins"]["step"], 90.0)
        rows = {r["name"]: r for r in res["parts"]}
        self.assertEqual([rows[t].get("motion") for t in twins], [None] * 4)  # carried, or they would turn twice
        play = part_axis.copy.deepcopy(res)
        play["parts"][0]["motion"]["seconds"] = 4
        for r in play["parts"][1:]:  # older files gave every twin the wheel's own plane
            r["motion"] = {k: v for k, v in play["parts"][0]["motion"].items() if k != "seconds"}
        self.assertIn("hub", layer_motion.running(play, ["hub", *twins])[0])
        play["parts"][1]["motion"]["plane"] = [[x + 5 * k, y] for k, (x, y) in enumerate(play["parts"][1]["motion"]["plane"])]
        self.assertNotIn("hub", layer_motion.running(play, ["hub", *twins])[0])

        # Twins complete each other with place-bound lighting; seen pixels untouched
        paint, made = part_axis.repeat(rgb, masks, res, twins)
        self.assertGreater(int(made["sail_1"].sum()), 200)
        # Seen pixels exact
        seen1 = masks["sail_1"]
        self.assertTrue(np.array_equal(paint["sail_1"][seen1, :3], rgb[seen1]))
        # Hidden pixels match ground truth closely (place lighting adapted!)
        gt_hidden = (gt_rgbs["sail_1"][..., 3] > 127) & ~seen1
        inter = made["sail_1"] & gt_hidden
        self.assertGreater(int(inter.sum()), 150)
        la = cv2.cvtColor(paint["sail_1"][..., :3].astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
        lb = cv2.cvtColor(gt_rgbs["sail_1"][..., :3].astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
        self.assertLess(float(np.linalg.norm(la[inter] - lb[inter], axis=-1).mean()), 8.0)

    def test_planted_fault_shifted_center_drops_twin_overlap(self):
        rgb, masks, _, _, _ = _make_tilted_wheel(tilt_deg=28.0, occlude_first=False)
        h, w = rgb.shape[:2]
        twins = ["sail_1", "sail_2", "sail_3", "sail_4"]
        tree = {
            "schema": "artpipe.parttree/1", "width": w, "height": h,
            "parts": [{"name": "hub", "motion": {"kind": "turn"}}, *[{"name": t, "parent": "hub"} for t in twins]],
        }
        res = part_axis.measure(rgb, masks, tree, "hub")
        row = next(r for r in res["parts"] if r["name"] == "hub")
        M_good = part_axis.motion_matrix(res, "hub", {"hub": 90.0})
        # Shift the pivot by 8% of the wheel size to test the alignment check.
        bad_tree = part_axis.copy.deepcopy(res)
        brow = next(r for r in bad_tree["parts"] if r["name"] == "hub")
        ys, xs = np.nonzero(np.any([masks[t] for t in twins], axis=0))
        shift = 0.08 * max(xs.max() - xs.min(), ys.max() - ys.min())
        brow["joint"]["x"] += shift
        M_bad = part_axis.motion_matrix(bad_tree, "hub", {"hub": 90.0})

        def overlap(M):
            scores = []
            ordered = row["twins"]["names"]
            for k in range(4):
                wm = cv2.warpPerspective(masks[ordered[k]].astype(np.float32), M, (w, h)) > 0.5
                tm = masks[ordered[(k + 1) % 4]]
                scores.append(float((wm & tm).sum()) / max(1.0, float((wm | tm).sum())))
            return float(np.mean(scores))

        self.assertGreater(overlap(M_good), 0.85)
        self.assertLess(overlap(M_bad), overlap(M_good) - 0.15)

    def test_hinge_door_positive_and_negative_closes_opening_and_builds_faces(self):
        for open_deg, cam_yaw, occ in ((38.0, 18.0, True), (-46.0, -20.0, False)):
            rgb, masks, gt_leaf, op_2d, lf_2d = _make_door(open_deg=open_deg, cam_yaw=cam_yaw, occlude_bottom=occ)
            h, w = rgb.shape[:2]
            tree = {
                "schema": "artpipe.parttree/1", "width": w, "height": h,
                "parts": [{"name": "door_leaf", "opening": "door_opening", "motion": {"kind": "hinge"}}],
            }
            res = part_axis.measure(rgb, masks, tree, "door_leaf")
            import layer_tree
            self.assertEqual(layer_tree.problems(res), [])
            row = next(r for r in res["parts"] if r["name"] == "door_leaf")
            mot = row["motion"]
            self.assertLess(abs(mot["open_deg"] - open_deg), 4.0)
            # LAYERS-FORMAT.md: size[0] = side 1->2 (hinge height), size[1] = side 2->3 (leaf width)
            self.assertGreater(mot["size"][0], mot["size"][1])

            lf = part_axis.leaf(rgb, masks, res, "door_leaf")
            self.assertIsNotNone(lf["edge"])
            self.assertGreater(lf["thick"], 0.0)
            # Closing door by -open_deg must close the opening!
            M_close = part_axis.motion_matrix(res, "door_leaf", {"door_leaf": -mot["open_deg"]})
            closed = cv2.warpPerspective(lf["front"], M_close, (w, h))
            closed_m = closed[..., 3] > 127
            op_m = masks["door_opening"]
            close_iou = float((closed_m & op_m).sum()) / max(1.0, float((closed_m | op_m).sum()))
            self.assertGreater(close_iou, 0.90)

            # Force wide range crossing edge-on -> back face must be built
            res_wide = part_axis.copy.deepcopy(res)
            next(r for r in res_wide["parts"] if r["name"] == "door_leaf")["motion"]["range"] = [-120.0, 120.0]
            lf_wide = part_axis.leaf(rgb, masks, res_wide, "door_leaf")
            self.assertTrue(lf_wide["passes_edge_on"])
            self.assertIsNotNone(lf_wide["back"])
            self.assertEqual(lf_wide["faces"]["back"], "door_leaf_back")

    def test_narrow_door_leaf_asks_question_instead_of_guessing(self):
        h, w = 240, 320
        rgb = np.full((h, w, 3), 200, dtype=np.uint8)
        op = np.zeros((h, w), bool); op[40:200, 100:180] = True
        leaf = np.zeros((h, w), bool); leaf[40:200, 100:106] = True  # only 6 px wide (< 10 px!)
        tree = {"schema": "artpipe.parttree/1", "width": w, "height": h,
                "parts": [{"name": "door_leaf", "opening": "door_opening", "motion": {"kind": "hinge"}}]}
        res = part_axis.measure(rgb, {"door_opening": op, "door_leaf": leaf}, tree, "door_leaf")
        self.assertTrue(any(q.get("about") == "door_leaf" for q in res.get("questions", [])))
        self.assertNotIn("open_deg", next(r for r in res["parts"] if r["name"] == "door_leaf").get("motion", {}))

    def test_slide_swing_bend_flow_and_candidates(self):
        h, w = 240, 320
        rgb = np.full((h, w, 3), 180, dtype=np.uint8)
        # Slide: horizontal rail + shutter
        rails = np.zeros((h, w), bool); rails[60:72, 40:280] = True; rails[150:162, 40:280] = True
        shutter = np.zeros((h, w), bool); shutter[66:156, 120:200] = True
        tree_s = {"schema": "artpipe.parttree/1", "width": w, "height": h,
                  "parts": [{"name": "rails"}, {"name": "shutter", "parent": "rails", "motion": {"kind": "slide"}}]}
        res_s = part_axis.measure(rgb, {"rails": rails, "shutter": shutter}, tree_s, "shutter")
        rs = next(r for r in res_s["parts"] if r["name"] == "shutter")
        d = np.array(rs["motion"]["to"]) - np.array([rs["joint"]["x"], rs["joint"]["y"]])
        self.assertLess(abs(math.degrees(math.atan2(d[1], d[0]))), 5.0)

        # Swing: hanging sign from top bracket
        bracket = np.zeros((h, w), bool); bracket[30:42, 80:200] = True
        sign = np.zeros((h, w), bool); sign[40:65, 136:144] = True; sign[65:130, 100:180] = True
        tree_w = {"schema": "artpipe.parttree/1", "width": w, "height": h,
                  "parts": [{"name": "bracket"}, {"name": "sign", "parent": "bracket", "motion": {"kind": "swing"}}]}
        res_w = part_axis.measure(rgb, {"bracket": bracket, "sign": sign}, tree_w, "sign")
        rw = next(r for r in res_w["parts"] if r["name"] == "sign")
        self.assertAlmostEqual(rw["joint"]["x"], 140.0, delta=4.0)
        self.assertAlmostEqual(rw["joint"]["y"], 41.0, delta=4.0)

        # Candidates should propose swing when caller names nothing
        cands = part_axis.candidates(rgb, {"bracket": bracket, "sign": sign},
                                     {"parts": [{"name": "bracket"}, {"name": "sign", "parent": "bracket"}]})
        self.assertTrue(any(c["about"] == "sign" and c["kind"] == "swing" for c in cands))

        # Bend: elongated pennant attached to pole
        pole = np.zeros((h, w), bool); pole[20:220, 40:50] = True
        flag = np.zeros((h, w), bool); flag[50:74, 48:230] = True
        tree_b = {"schema": "artpipe.parttree/1", "width": w, "height": h,
                  "parts": [{"name": "pole"}, {"name": "flag", "parent": "pole", "motion": {"kind": "bend"}}]}
        res_b = part_axis.measure(rgb, {"pole": pole, "flag": flag}, tree_b, "flag")
        rb = next(r for r in res_b["parts"] if r["name"] == "flag")
        self.assertGreaterEqual(len(rb["motion"]["line"]), 5)
        self.assertLess(rb["motion"]["line"][0][0], rb["motion"]["line"][-1][0])

        # Flow: horizontal water streaks
        yy, xx = np.mgrid[:h, :w]
        water_rgb = np.clip(120 + 60 * np.sin(yy * 0.7), 0, 255).astype(np.uint8)
        water_rgb = np.stack([water_rgb] * 3, axis=-1)
        water_m = np.zeros((h, w), bool); water_m[60:180, 40:280] = True
        tree_f = {"schema": "artpipe.parttree/1", "width": w, "height": h,
                  "parts": [{"name": "stream", "motion": {"kind": "flow"}}]}
        res_f = part_axis.measure(water_rgb, {"stream": water_m}, tree_f, "stream")
        rf = next(r for r in res_f["parts"] if r["name"] == "stream")
        p0, p1 = rf["motion"]["line"]
        self.assertLess(abs(math.degrees(math.atan2(p1[1] - p0[1], abs(p1[0] - p0[0])))), 10.0)

    def test_clockwise_sign_independent_of_plane_winding_and_picture_center(self):
        # Clockwise and counter-clockwise plane corners must rotate in the SAME viewer-clockwise direction
        plane_cw = [[100.0, 100.0], [200.0, 100.0], [200.0, 200.0], [100.0, 200.0]]
        plane_ccw = [[100.0, 100.0], [100.0, 200.0], [200.0, 200.0], [200.0, 100.0]]
        t_cw = {"width": 400, "height": 400, "picture": [50, 50, 350, 350],
                "parts": [{"name": "w", "joint": {"x": 150.0, "y": 150.0},
                           "motion": {"kind": "turn", "plane": plane_cw, "size": [1.0, 1.0], "range": [-180.0, 180.0]}}]}
        t_ccw = {"width": 400, "height": 400, "picture": [50, 50, 350, 350],
                 "parts": [{"name": "w", "joint": {"x": 150.0, "y": 150.0},
                            "motion": {"kind": "turn", "plane": plane_ccw, "size": [1.0, 1.0], "range": [-180.0, 180.0]}}]}
        pt = np.array([150.0, 100.0])  # top of wheel: +90 deg CW moves to right (200, 150)!
        p_cw = part_axis._apply_h(part_axis.motion_matrix(t_cw, "w", {"w": 90.0}), pt)
        p_ccw = part_axis._apply_h(part_axis.motion_matrix(t_ccw, "w", {"w": 90.0}), pt)
        self.assertTrue(np.allclose(p_cw, [200.0, 150.0], atol=0.5))
        self.assertTrue(np.allclose(p_ccw, [200.0, 150.0], atol=0.5))

    def test_piece1_fixture_wheel_measure_and_tree_valid(self):
        import layer_fixture
        import layer_tree

        ls, source, _ = layer_fixture.build()
        tree = ls.tree
        vis = {la.name: (la.alpha > 127) & (ls.visible_masks()[la.name] > 0.5) for la in ls.layers if la.visible}
        twins = [r["name"] for r in tree["parts"] if r.get("parent") == "wheel_hub"]
        t_in = {
            "schema": "artpipe.parttree/1", "width": ls.width, "height": ls.height,
            "camera": dict(tree["camera"]),
            "parts": [{"name": "wheel_hub", "motion": {"kind": "turn"}},
                      *[{"name": t, "parent": "wheel_hub"} for t in twins]],
        }
        res = part_axis.measure(source[..., :3], vis, t_in, "wheel_hub")
        self.assertEqual(layer_tree.problems(res), [])
        rw = next(r for r in res["parts"] if r["name"] == "wheel_hub")
        true_hub = next(r for r in tree["parts"] if r["name"] == "wheel_hub")
        self.assertLess(math.hypot(rw["joint"]["x"] - true_hub["joint"]["x"],
                                   rw["joint"]["y"] - true_hub["joint"]["y"]), 3.0)
        self.assertGreater(rw["joint"]["sure"], 0.9)

    def test_cap_carrying_other_way_parts_records_open_and_preserves_seconds(self):
        import layer_tree

        h, w = 240, 320
        rgb = np.full((h, w, 3), 180, dtype=np.uint8)
        cap = np.zeros((h, w), bool); cap[40:90, 120:200] = True
        hub = np.zeros((h, w), bool); hub[75:95, 150:170] = True
        pend = np.zeros((h, w), bool); pend[40:140, 60:74] = True
        case = np.zeros((h, w), bool); case[20:42, 40:95] = True

        # 1. Mill cap carrying forward-facing hub cannot turn from a single view -> record in `open`, do not fake!
        tree_cap = {
            "schema": layer_tree.SCHEMA, "width": w, "height": h,
            "parts": [
                {"name": "cap", "motion": {"kind": "turn"}},
                {"name": "hub", "parent": "cap", "motion": {"kind": "turn", "range": [-180.0, 180.0],
                 "plane": [[140.0, 65.0], [180.0, 65.0], [180.0, 105.0], [140.0, 105.0]], "size": [1.0, 1.0]}},
            ],
        }
        res_cap = part_axis.measure(rgb, {"cap": cap, "hub": hub}, tree_cap, "cap")
        self.assertEqual(layer_tree.problems(res_cap), [])
        rcap = next(r for r in res_cap["parts"] if r["name"] == "cap")
        self.assertNotIn("motion", rcap)
        self.assertTrue(rcap.get("open"))
        self.assertIn("more than one view", rcap["open"][0]["say"])

        # 2. Never invent `motion.seconds`; preserve it only when supplied by brief/caller!
        tree_p1 = {"schema": layer_tree.SCHEMA, "width": w, "height": h,
                   "parts": [{"name": "case"}, {"name": "pend", "parent": "case", "motion": {"kind": "swing"}}]}
        r1 = next(r for r in part_axis.measure(rgb, {"case": case, "pend": pend}, tree_p1, "pend")["parts"] if r["name"] == "pend")
        self.assertNotIn("seconds", r1["motion"])

        tree_p2 = {"schema": layer_tree.SCHEMA, "width": w, "height": h,
                   "parts": [{"name": "case"}, {"name": "pend", "parent": "case", "motion": {"kind": "swing", "seconds": 2.0}}]}
        r2 = next(r for r in part_axis.measure(rgb, {"case": case, "pend": pend}, tree_p2, "pend")["parts"] if r["name"] == "pend")
        self.assertEqual(r2["motion"].get("seconds"), 2.0)

    def test_hanging_lug_pivot_and_articulated_limb_chain_accuracy(self):
        # 1. Hanging sign with a protruding circular lug on the bracket (lug center at (160, 52), bar at y=20..38)
        h, w = 240, 320
        rgb = np.full((h, w, 3), 210, dtype=np.uint8)
        bracket = np.zeros((h, w), np.uint8)
        bracket[20:38, 40:260] = 1
        cv2.circle(bracket, (160, 52), 14, 1, -1)
        sign = np.zeros((h, w), np.uint8)
        sign[65:95, 155:166] = 1
        sign[95:195, 90:230] = 1
        masks = {"bracket": bracket > 0, "sign": sign > 0}
        tree = {"width": w, "height": h, "parts": [{"name": "bracket"}, {"name": "sign", "parent": "bracket", "motion": {"kind": "swing"}}]}
        res = part_axis.measure(rgb, masks, tree, "sign")
        j = next(r for r in res["parts"] if r["name"] == "sign")["joint"]
        self.assertLess(math.hypot(j["x"] - 160.0, j["y"] - 52.0), 3.0)

        # 2. Articulated 2D limb chain (torso -> upper_arm -> forearm) MUST NOT trigger multi-view refusal
        #    and MUST place elbow at the intersection of the two bone centerlines!
        torso = np.zeros((h, w), np.uint8)
        cv2.ellipse(torso, (60, 140), (45, 85), 0, 0, 360, 1, -1)
        ua = np.zeros((h, w), np.uint8)
        cv2.line(ua, (100, 120), (190, 90), 1, 24)
        ua[torso > 0] = 0
        fa = np.zeros((h, w), np.uint8)
        cv2.line(fa, (190, 90), (245, 25), 1, 20)
        fa[ua > 0] = 0
        lm = {"torso": torso > 0, "upper_arm": ua > 0, "forearm": fa > 0}
        ltree = {"width": w, "height": h, "parts": [
            {"name": "torso"},
            {"name": "upper_arm", "parent": "torso", "motion": {"kind": "turn"}},
            {"name": "forearm", "parent": "upper_arm", "motion": {"kind": "turn"}},
        ]}
        ltree = part_axis.measure(rgb, lm, ltree, "upper_arm")
        ltree = part_axis.measure(rgb, lm, ltree, "forearm")
        ru = next(r for r in ltree["parts"] if r["name"] == "upper_arm")
        rf = next(r for r in ltree["parts"] if r["name"] == "forearm")
        self.assertIn("joint", ru)
        self.assertLess(math.hypot(rf["joint"]["x"] - 190.0, rf["joint"]["y"] - 90.0), 3.0)

    def test_closed_door_local_slide_head_multiview_and_no_carve_openwork(self):
        # 1. Legacy carve_openwork has been removed in favour of layer_gaps.exact
        self.assertFalse(hasattr(part_axis, "carve_openwork"))
        h, w = 180, 180
        rgb = np.full((h, w, 3), (180, 210, 240), dtype=np.uint8)

        # 2. Closed door infers left hinge when handle is on the right edge (even with skewed bottom notch)
        door = np.zeros((h, w), bool); door[30:150, 60:110] = True
        door[132:150, 60:82] = False  # grass notch at bottom-left
        handle = np.zeros((h, w), bool); handle[85:97, 100:108] = True
        wall = np.zeros((h, w), bool); wall[10:170, 10:170] = True; wall[door] = False
        dt = {"width": w, "height": h, "parts": [
            {"name": "wall"},
            {"name": "door_leaf", "parent": "wall", "motion": {"kind": "hinge"}},
            {"name": "door_handle", "parent": "door_leaf", "motion": {"kind": "turn"}},
        ]}
        dt = part_axis.measure(rgb, {"wall": wall, "door_leaf": door, "door_handle": handle}, dt, "door_leaf")
        dr = next(r for r in dt["parts"] if r["name"] == "door_leaf")
        self.assertAlmostEqual(dr["joint"]["x"], 60.0, delta=3.0)
        self.assertEqual(dr["motion"]["open_deg"], 0.0)
        # Parallelogram guard keeps bottom edge horizontal despite bottom-left notch
        pl = dr["motion"]["plane"]
        self.assertLess(abs(pl[1][1] - pl[2][1]), 5.0)

        # 3. Split wheel rim behind vertical post fits one unified ellipse
        rim = np.zeros((h, w), np.uint8)
        cv2.circle(rim, (90, 90), 55, 1, 10)
        rim[:, 80:100] = 0  # split into left and right halves
        ell = part_axis._fit_ellipse_from_mask(rim > 0)
        self.assertIsNotNone(ell)
        self.assertLess(math.hypot(ell["cx"] - 90.0, ell["cy"] - 90.0), 3.0)
        self.assertGreater(ell["iou"], 0.90)

        # 4. L-shaped path local slide follows the local arm under the cart, not the L diagonal
        path = np.zeros((h, w), bool)
        path[110:150, 10:170] = True   # horizontal leg under cart
        path[10:150, 10:50] = True     # vertical leg far to the left
        cart = np.zeros((h, w), bool); cart[116:142, 110:150] = True
        st = {"width": w, "height": h, "parts": [
            {"name": "path"}, {"name": "cart", "parent": "path", "motion": {"kind": "slide"}}
        ]}
        st = part_axis.measure(rgb, {"path": path, "cart": cart}, st, "cart")
        sr = next(r for r in st["parts"] if r["name"] == "cart")
        dv = np.array(sr["motion"]["to"]) - np.array([sr["joint"]["x"], sr["joint"]["y"]])
        self.assertLess(abs(math.degrees(math.atan2(dv[1], abs(dv[0])))), 12.0)

        # 5. A carried perspective hinge needs more views regardless of name.
        for head_nm, cap_nm, lamp_nm in (("man_head", "peaked_cap", "headlamp"), ("p01", "p02", "p03"), ("kopf", "muetze", "lampe")):
            ht = {"width": w, "height": h, "parts": [
                {"name": head_nm, "motion": {"kind": "turn"}},
                {"name": cap_nm, "parent": head_nm, "motion": {"kind": "hinge"}},
                {"name": lamp_nm, "parent": cap_nm},
            ]}
            ht = part_axis.measure(rgb, {head_nm: door, cap_nm: handle, lamp_nm: handle}, ht, head_nm)
            hr = next(r for r in ht["parts"] if r["name"] == head_nm)
            self.assertNotIn("motion", hr)
            self.assertTrue(hr.get("open"))

        # 6. A declared hub anchors the wheel center independently of its label.
        wh = np.zeros((h, w), bool); cv2.ellipse(wh.view(np.uint8), (90, 90), (45, 32), 0, 0, 360, 1, -1)
        pin = np.zeros((h, w), bool); cv2.circle(pin.view(np.uint8), (98, 90), 6, 1, -1)
        for wn, hn in (("wheel", "hub"), ("p01", "p02"), ("rad", "nabe")):
            wt = {"width": w, "height": h, "parts": [{"name": wn, "motion": {"kind": "turn"}, "hub": hn}, {"name": hn, "parent": wn}]}
            wt = part_axis.measure(rgb, {wn: wh, hn: pin}, wt, wn)
            wj = next(r for r in wt["parts"] if r["name"] == wn)["joint"]
            self.assertAlmostEqual(wj["x"], 98.0, delta=0.5, msg=(wn, hn))
            self.assertAlmostEqual(wj["y"], 90.0, delta=0.5, msg=(wn, hn))

        # An extra round child cannot pick the hub by whichever row comes last.
        other = np.roll(pin, -16, axis=1)
        children = [{"name": "b", "parent": "a"}, {"name": "c", "parent": "a"}]
        for ordered in (children, children[::-1]):
            tree = {"parts": [{"name": "a", "motion": {"kind": "turn"}}, *ordered]}
            fitted = part_axis.measure(rgb, {"a": wh, "b": pin, "c": other}, tree, "a")
            self.assertAlmostEqual(fitted["parts"][0]["joint"]["x"], 90, delta=.5)
            tree["parts"][0]["joint"] = {"x": 98, "y": 90}
            refitted = part_axis.measure(rgb, {"a": wh, "b": pin, "c": other}, tree, "a")
            self.assertAlmostEqual(refitted["parts"][0]["joint"]["x"], 98, delta=.5)

    def test_contradictory_hinge_door_asks_caller_instead_of_flipping(self):
        # A door leaf with handles on BOTH vertical edges contradicts itself -> must rest and ask caller!
        rgb, masks, _, _, lf_2d = _make_door(open_deg=35.0, cam_yaw=14.0, occlude_bottom=False)
        h, w = rgb.shape[:2]
        # Place one knob right on the hinge edge (0->1) and one lever on the latch edge (2->3)
        h_mid = 0.5 * (lf_2d[0] + lf_2d[1])
        l_mid = 0.5 * (lf_2d[2] + lf_2d[3])
        knob_m = np.zeros((h, w), np.uint8)
        cv2.circle(knob_m, (int(round(h_mid[0] + 6)), int(round(h_mid[1]))), 7, 1, -1)
        lever_m = np.zeros((h, w), np.uint8)
        cv2.circle(lever_m, (int(round(l_mid[0] - 6)), int(round(l_mid[1]))), 7, 1, -1)
        masks["door_knob"] = knob_m > 0
        masks["door_lever"] = lever_m > 0
        tree = {
            "schema": "artpipe.parttree/1", "width": w, "height": h,
            "parts": [
                {"name": "door_leaf", "opening": "door_opening", "motion": {"kind": "hinge"}},
                {"name": "door_knob", "parent": "door_leaf"},
                {"name": "door_lever", "parent": "door_leaf"},
            ],
        }
        res = part_axis.measure(rgb, masks, tree, "door_leaf")
        row = next(r for r in res["parts"] if r["name"] == "door_leaf")
        self.assertNotIn("motion", row)
        self.assertTrue(row.get("open"))
        self.assertTrue(any(q.get("about") == "door_leaf" for q in res.get("questions", [])))

    def test_complete_hidden_wheel_repeat_self_and_x10_alone_handoff(self):
        # 1. Self-repeating spoked wheel with bottom arc occluded by a cyan water jet
        h, w = 240, 240
        rgb = np.full((h, w, 3), (200, 225, 240), dtype=np.uint8)
        gt = np.zeros((h, w), np.uint8)
        cv2.circle(gt, (120, 120), 75, 1, 14)
        for k in range(8):
            ang = math.radians(k * 45.0)
            cv2.line(gt, (120, 120), (int(round(120 + 72 * math.cos(ang))), int(round(120 + 72 * math.sin(ang)))), 1, 6)
        gt_b = gt > 0
        rgb[gt_b] = (145, 96, 52)
        # Black ink outline around wheel for crisp edge alignment
        edge = gt_b & ~cv2.erode(gt, np.ones((3, 3), np.uint8)).astype(bool)
        rgb[edge] = (30, 24, 20)

        jet = np.zeros((h, w), bool)
        jet[165:215, 95:145] = True
        rgb[jet] = (100, 200, 245)
        vis_wheel = gt_b & ~jet

        plane = [[45.0, 45.0], [195.0, 45.0], [195.0, 195.0], [45.0, 195.0]]
        tree = {
            "schema": "artpipe.parttree/1", "width": w, "height": h,
            "orders": [{"front": "water_jet", "behind": "wheel"}],
            "parts": [
                {"name": "wheel", "joint": {"x": 120.0, "y": 120.0},
                 "motion": {"kind": "turn", "plane": plane, "size": [1.0, 1.0], "range": [-180.0, 180.0]}},
                {"name": "water_jet"},
            ],
        }
        res = part_axis.complete_hidden(rgb, {"wheel": vis_wheel, "water_jet": jet}, tree, "wheel", step_deg=45.0)
        self.assertEqual(res["by"], "self_turn")
        self.assertGreater(int(res["made"].sum()), 250)
        # Seen pixels MUST stay bit-for-bit untouched!
        self.assertTrue(np.array_equal(res["rgba"][vis_wheel, :3], rgb[vis_wheel]))
        filled_m = res["rgba"][..., 3] > 127
        gt_hidden = gt_b & jet
        recall = float((filled_m & gt_hidden).sum()) / max(1.0, float(gt_hidden.sum()))
        self.assertGreater(recall, 0.80)

        # 2. Non-twin part (curtain behind chair) emits clean handoff question for x10-alone!
        curtain = np.zeros((h, w), bool); curtain[20:160, 40:100] = True
        chair = np.zeros((h, w), bool); chair[120:220, 50:140] = True
        curtain_vis = curtain & ~chair
        t_cur = {
            "schema": "artpipe.parttree/1", "width": w, "height": h,
            "orders": [{"front": "chair", "behind": "curtain"}],
            "parts": [
                {"name": "curtain", "motion": {"kind": "slide", "to": [140.0, 90.0], "range": [-40.0, 40.0]}},
                {"name": "chair"},
            ],
        }
        ho = part_axis.complete_hidden(rgb, {"curtain": curtain_vis, "chair": chair}, t_cur, "curtain")
        self.assertEqual(ho["by"], "none")
        self.assertTrue(ho["handoff_mask"].any())
        qs = [q for q in ho["tree"]["questions"] if q.get("for") == "x10-alone" and q.get("about") == "curtain"]
        self.assertEqual(len(qs), 1)
        self.assertEqual(qs[0]["kind"], "fill_hidden")


    def test_closed_hinge_does_not_animate_without_a_side_or_with_conflicting_hinges(self):
        rgb = np.zeros((100, 100, 3), np.uint8)
        leaf = np.zeros((100, 100), bool)
        leaf[12:89, 24:76] = True
        left = np.zeros_like(leaf)
        left[18:23, 23:27] = True
        right = np.zeros_like(leaf)
        right[77:83, 73:77] = True
        door = {"name": "door", "motion": {"kind": "hinge"}}

        for hardware, masks in (
            ([], {"door": leaf}),
            (
                [{"name": "hinge_top", "parent": "door"}, {"name": "hinge_bottom", "parent": "door"}],
                {"door": leaf, "hinge_top": left, "hinge_bottom": right},
            ),
            ([{"name": "unrelated_knob"}], {"door": leaf, "unrelated_knob": right}),
        ):
            result = part_axis.measure(rgb, masks, {"parts": [door, *hardware]}, "door")
            with self.subTest(hardware=hardware):
                self.assertTrue(result["questions"])
                self.assertNotIn("joint", result["parts"][0])
                self.assertNotIn("plane", result["parts"][0].get("motion", {}))

        explicit = {"name": "door", "motion": {"kind": "hinge", "hinge_side": "right"}}
        result = part_axis.measure(rgb, {"door": leaf}, {"parts": [explicit]}, "door")
        self.assertAlmostEqual(result["parts"][0]["joint"]["x"], 75, delta=0.5)


    def test_empty_twin_mask_asks_instead_of_fitting_a_smaller_group(self):
        rgb, masks, _, _, _ = _make_tilted_wheel(occlude_first=False)
        twins = [f"sail_{n}" for n in range(1, 5)]
        masks["sail_2"][:] = False
        tree = {"parts": [
            {"name": "hub", "motion": {"kind": "turn"}},
            *[{"name": name, "parent": "hub"} for name in twins],
        ]}
        result = part_axis.measure(rgb, masks, tree, "hub")
        self.assertIn("sail_2", result["questions"][0]["ask"])
        self.assertNotIn("joint", result["parts"][0])
        self.assertNotIn("plane", result["parts"][0]["motion"])


    def test_nearly_edge_on_rim_asks_for_another_view(self):
        rgb = np.zeros((220, 240, 3), np.uint8)
        rim = np.zeros(rgb.shape[:2], np.uint8)
        cv2.ellipse(rim, (120, 100), (90, 2), 0, 0, 360, 1, -1)
        tree = {"parts": [{"name": "wheel", "motion": {"kind": "turn"}}]}
        result = part_axis.measure(rgb, {"wheel": rim}, tree, "wheel")
        self.assertIn("edge-on", result["questions"][0]["ask"])
        self.assertNotIn("joint", result["parts"][0])

    def test_ten_pixel_bend_asks_for_usable_geometry(self):
        rgb = np.zeros((40, 40, 3), np.uint8)
        strip = np.zeros(rgb.shape[:2], bool)
        strip[5:7, 10:15] = True
        tree = {"parts": [{"name": "strip", "motion": {"kind": "bend"}}]}
        result = part_axis.measure(rgb, {"strip": strip}, tree, "strip")
        self.assertIn("strip", result["questions"][0]["ask"])
        self.assertNotIn("joint", result["parts"][0])


    def test_hidden_completion_accepts_list_of_twin_names(self):
        rgb = np.zeros((100, 100, 3), np.uint8)
        left = np.zeros(rgb.shape[:2], bool)
        right = np.zeros_like(left)
        occluder = np.zeros_like(left)
        left[44:56, 18:39] = True
        right[44:56, 61:82] = True
        occluder[44:56, 18:25] = True
        left &= ~occluder
        row = {
            "name": "blade_l",
            "twins": ["blade_l", "blade_r"],
            "motion": {"kind": "turn", "plane": [[0, 0], [99, 0], [99, 99], [0, 99]]},
        }
        out = part_axis.complete_hidden(rgb, {"blade_l": left, "blade_r": right},
                                        {"parts": [row]}, "blade_l", occluder)
        self.assertEqual(out["by"], "twins")
        self.assertTrue(out["made"].any())
        self.assertFalse((out["made"] & ~occluder).any())


    def test_open_hinge_ignores_unrelated_hardware(self):
        rgb, masks, _, _, leaf = _make_door(open_deg=35.0, occlude_bottom=False)
        hinge_midpoint = np.rint(0.5 * (leaf[0] + leaf[1])).astype(int)
        unrelated = np.zeros(rgb.shape[:2], np.uint8)
        cv2.circle(unrelated, tuple(hinge_midpoint), 5, 1, -1)
        masks["unrelated_knob"] = unrelated > 0
        tree = {"parts": [
            {"name": "door_leaf", "opening": "door_opening", "motion": {"kind": "hinge"}},
            {"name": "unrelated_knob", "parent": "cabinet"},
        ]}
        result = part_axis.measure(rgb, masks, tree, "door_leaf")
        self.assertAlmostEqual(result["parts"][0]["motion"]["open_deg"], 35.0, delta=4)


class GroupParent(unittest.TestCase):
    def test_a_group_without_pixels_is_measured_by_what_it_carries(self):
        shade, rod = np.zeros((2, 200, 160), bool)
        shade[60:150, 50:110], rod[20:60, 76:84] = True, True
        tree = {"schema": "artpipe.parttree/1", "width": 160, "height": 200, "questions": [], "parts": [
            {"name": "lamp", "role": "object", "parent": None, "motion": {"kind": "swing", "range": [-10, 10]}},
            {"name": "rod", "role": "object", "parent": "lamp"}, {"name": "shade", "role": "object", "parent": "rod"}]}
        got = part_axis.measure(np.full((200, 160, 3), 90, np.uint8), {"shade": shade, "rod": rod}, tree, "lamp")
        joint = got["parts"][0]["joint"]
        self.assertAlmostEqual(joint["x"], 80, delta=3)
        self.assertLess(joint["y"], 32)
        self.assertEqual(got["questions"], [])

    def test_a_wheel_is_measured_by_its_own_rim_and_stays_in_it(self):
        rgb, masks, *_ = _make_tilted_wheel(tilt_deg=40.0, n_twins=6, occlude_first=False)
        h, w = rgb.shape[:2]
        spokes = [f"sail_{n}" for n in range(1, 7)]
        rows = {"wheel": np.zeros((h, w), bool), "other": np.zeros((h, w), bool), **{n: masks[n] for n in spokes}}
        th = np.linspace(0, 2 * math.pi, 90, endpoint=False)
        ring = np.column_stack([1.45 * np.cos(th), 1.45 * np.sin(th), 0 * th]) @ _rot3([0, 1, 0], 40.0).T + [0, 0, 5.2]
        disc, small = np.zeros((h, w), np.uint8), np.zeros((h, w), np.uint8)
        cv2.fillPoly(disc, [np.rint(_proj(ring, 560.0, w / 2, h / 2)).astype(np.int32)], 1)
        cv2.ellipse(small, ((40.0, 60.0), (30, 90), 0), 1, -1)  # another wheel of the cart, turned otherwise
        rows["wheel"], rows["other"] = disc > 0, small > 0
        want = rows["wheel"].copy()
        for n in spokes:
            rows["wheel"] &= ~masks[n]
        tree = {"schema": "artpipe.parttree/1", "width": w, "height": h, "parts": [
            {"name": "other", "parent": "cart"}, {"name": "wheel", "parent": "cart", "motion": {"kind": "turn"}},
            {"name": "cart"}, *[{"name": n, "parent": "wheel"} for n in spokes]]}
        with mock.patch.object(part_axis, "_fit_turn_twins", wraps=part_axis._fit_turn_twins) as fit:
            got = part_axis.measure(rgb, rows, tree, "wheel")
        np.testing.assert_array_equal(fit.call_args.kwargs["rim_mask"], rows["wheel"])
        for angle in (90.0, 180.0):
            turned = cv2.warpPerspective(want.astype(np.uint8), layer_motion.matrix(got, "wheel", {"wheel": angle}), (w, h)) > 0
            self.assertGreater((turned & want).sum() / (turned | want).sum(), .93)

    def test_a_part_of_a_group_without_pixels_turns_where_it_meets_the_parts_beside_it(self):
        rgb = np.full((200, 240, 3), 220, np.uint8)
        arm, shade = np.zeros((2, 200, 240), bool)
        arm[96:104, 40:120] = True
        shade[84:116, 120:200] = True
        rgb[arm], rgb[shade] = 60, 120

        def joint(carrier, parent, extra):
            parts = [{"name": carrier, "role": "object", "parent": "lamp" if extra else None},
                     {"name": "shade", "role": "object", "parent": parent, "motion": {"kind": "turn", "range": [-20, 20]}}, *extra]
            rows = [{"name": carrier, "mask": arm}, {"name": "shade", "mask": shade}]
            out = part_axis.measure(rgb, rows, {"schema": "artpipe.parttree/1", "parts": parts, "questions": []}, "shade")
            return next(p for p in out["parts"] if p["name"] == "shade").get("joint")

        plain = joint("lamp", "lamp", [])
        group = joint("lamp_remainder", "lamp", [{"name": "lamp", "role": "object", "parent": None}])
        self.assertEqual(plain, group)
        self.assertLess(abs(group["x"] - 120), 25)

    def test_leaf_facing_error_is_reported_not_silently_false(self):
        h, w = 80, 80
        rgb = np.full((h, w, 3), 180, np.uint8)
        dm = np.zeros((h, w), np.float32); dm[15:65, 25:55] = 1.0
        bad = {
            "schema": "artpipe.parttree/1", "width": w, "height": h,
            "camera": {"focal_px": 100.0, "by": "caller"},
            "parts": [{"name": "p01", "parent": None, "joint": {"x": 25.0, "y": 40.0},
                       "motion": {"kind": "hinge", "plane": [[25.0, 15.0], [25.0, 65.0], [55.0, 65.0], [55.0, 15.0]],
                                  "size": [0.0, 1.0], "range": [-120.0, 120.0]}}],
        }
        out = part_axis.leaf(rgb, [{"name": "p01", "mask": dm}], bad, "p01")
        self.assertIsNone(out["passes_edge_on"])
        self.assertIn("p01", out.get("error", ""))
        self.assertTrue(any(q["about"] == "p01" for q in out["tree"].get("questions", [])))

    def test_leaf_width_and_contact_scale_at_half_and_double_size(self):
        # Narrow door leaf (7% of opening width) asks identically at 0.5x (160) and 2x (640)
        for scale in (0.5, 1.0, 2.0):
            h, w = int(240 * scale), int(320 * scale)
            rgb = np.full((h, w, 3), 200, np.uint8)
            op = np.zeros((h, w), bool); op[int(40 * scale):int(200 * scale), int(100 * scale):int(180 * scale)] = True
            leaf = np.zeros((h, w), bool); leaf[int(40 * scale):int(200 * scale), int(100 * scale):int(105 * scale)] = True
            tree = {"schema": "artpipe.parttree/1", "width": w, "height": h,
                    "parts": [{"name": "p01", "opening": "p02", "motion": {"kind": "hinge"}}]}
            res = part_axis.measure(rgb, {"p02": op, "p01": leaf}, tree, "p01")
            self.assertTrue(any(q.get("about") == "p01" for q in res.get("questions", [])), f"scale={scale}")
        # Contact region scales with canvas size: 2-px gap at 1024 px == 4-px gap at 2048 px
        for side, gap in ((512, 2), (1024, 4), (2048, 8)):
            p = np.zeros((side, side), bool); p[side // 2:side // 2 + 20, side // 2:side // 2 + 20] = True
            par = np.zeros((side, side), bool); par[side // 2 - gap - 20:side // 2 - gap, side // 2:side // 2 + 20] = True
            self.assertGreater(int(part_axis._contact_region(p, par, radius=5).sum()), 0, (side, gap))


if __name__ == "__main__":
    unittest.main()
