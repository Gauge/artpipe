"""Unit tests for slimmed `tools/artpipe/joint_under.py` (built on `layer_fill_shared`, `draft_join`, `cutout.dual_matte`)."""

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import joint_guard
import joint_under
import layer_build
import layer_cleanup
import layerset


class FrontRootTest(unittest.TestCase):
    def test_crop_includes_forearm_at_both_ends_of_the_shoulder_turn(self):
        layers = layerset.LayerSet(220, 220)
        upper = np.zeros((220, 220, 4), np.uint8)
        lower = upper.copy()
        upper[85:96, 81:105] = (20, 110, 160, 255)
        lower[85:96, 102:190] = (20, 110, 160, 255)
        layers.add("arm", upper)
        layers.add("forearm", lower)
        tree = {"parts": [{"name": "arm", "joint": {"x": 85, "y": 90, "half": 6},
                           "motion": {"kind": "turn", "range": [-40, 40]}},
                          {"name": "forearm", "parent": "arm"}]}
        x0, y0, x1, y1 = joint_under._joint_crop_box(layers, tree, "arm", carried=["forearm"])
        for angle in (-40, 40):
            posed = joint_under.render_pose(layers, tree, {"arm": angle})
            self.assertEqual(np.count_nonzero(posed[..., 3]), np.count_nonzero(posed[y0:y1, x0:x1, 3]))

    def test_cap_bridges_the_covered_cut_without_filling_open_ground(self):
        arm = np.zeros((128, 128, 4), np.uint8)
        blue = [10, 100, 150, 255]
        arm[68:106, 50:80] = blue
        arm[68:82, 50:60] = 0
        body = np.zeros(arm.shape[:2], bool)
        body[40:75, 45:81] = True
        held = np.zeros_like(body)
        held[73, 55] = True
        result, _ = joint_under.round_front_root(arm, (61, 68), body, held)
        np.testing.assert_array_equal(result[73, 54], blue)
        self.assertEqual(int(result[73, 55, 3]), 0)
        self.assertEqual(int(result[76, 53, 3]), 0)

    def test_rounding_drops_only_paint_detached_by_the_new_cut(self):
        arm = np.zeros((80, 70, 4), np.uint8)
        blue = [10, 100, 150, 255]
        arm[14:65, 26:35] = blue
        arm[18:22, 52:55] = blue
        body = np.ones(arm.shape[:2], bool)
        with mock.patch("joint_under._limb_axis_and_width", return_value=(np.array([0, 1]), 10)):
            result, _ = joint_under.round_front_root(arm, (30, 40), body)
        self.assertFalse(result[14:20, 26:35, 3].any())
        np.testing.assert_array_equal(result[20, 53], blue)
        np.testing.assert_array_equal(result[55, 30], blue)

    def test_the_seam_beside_the_standing_paint_stays_with_it(self):
        source = np.full((120, 120, 4), (40, 80, 160, 255), np.uint8)
        plate = source.copy()
        plate[10:100, 40:70] = (240, 230, 210, 255)          # the coat ends at 40 once the limb is gone
        limb = np.zeros_like(source)
        limb[10:100, 42:70] = source[10:100, 42:70]          # and the found outline begins two pixels later
        rounded = limb.copy()
        rounded[:40] = 0
        taken = limb[..., 3] > 0
        piece = joint_under.standing_root(limb, rounded, (55, 50), 14, source=source, plate=plate, taken=taken)
        self.assertTrue((piece[12:38, 40:42] == source[12:38, 40:42]).all())
        self.assertFalse(piece[60:100].any())                # not along the limb that moves

    def test_a_bent_limb_keeps_its_elbow_and_the_cut_paint_stands(self):
        blue = (10, 100, 150, 255)
        body = np.ones((160, 160), bool)
        bent = np.zeros((160, 160, 4), np.uint8)
        bent[60:100, 30:130] = blue         # the upper arm runs right, the forearm back up over the shoulder
        bent[10:100, 100:130] = blue
        bent[10:40, 60:130] = blue
        result, half = joint_under.round_front_root(bent, (50, 80), body)
        self.assertTrue((result[10:40, 60:130, 3] == 255).all())
        straight = np.zeros((160, 160, 4), np.uint8)
        straight[10:150, 60:90] = blue
        result, half = joint_under.round_front_root(straight, (75, 60), body)
        still = joint_under.standing_root(straight, result, (75, 60), half)
        self.assertFalse(result[10:40, 60:90, 3].any())
        self.assertTrue(((result[..., 3] > 0) | (still[..., 3] > 0))[10:150, 60:90].all())
        self.assertFalse(still[100:, :, 3].any())

    def test_a_turning_point_near_one_side_still_parts_the_pointed_shoulder(self):
        arm = np.zeros((400, 300, 4), np.uint8)
        for y in range(60, 380):                             # a sleeve that comes to a point at the shoulder
            arm[y, 100:100 + min(90, (y-60)*3//4 + 1)] = (10, 100, 150, 255)
        body = np.zeros((400, 300), bool)
        body[40:380, 40:100] = True
        middle, room = joint_under.limb_centre(arm, (104, 140))
        left, right = middle[0] - 100, 100 + (middle[1]-60)*3//4 - middle[0]
        self.assertLess(abs(left - right), .5*(left + right))
        rounded, _ = joint_under.round_front_root(arm, middle, body, most=room)
        self.assertFalse(rounded[:int(middle[1]-room)-2, :, 3].any())
        self.assertTrue((rounded[300:380, 100:190, 3] == 255).all())

    @staticmethod
    def _coat(draft_to, *, front=False):
        wall, coat = (240, 230, 210, 255), (40, 80, 160, 255)
        source = np.full((400, 300, 4), wall, np.uint8)
        plate = source.copy()
        source[60:380, 60:180] = coat
        plate[60:380, 60:draft_to] = coat
        if front:
            source[60:380, 100:130] = plate[60:380, 100:130] = wall       # the open front shows a shirt of the wall's colour
        body = np.zeros_like(plate)
        body[60:380, 60:draft_to] = plate[60:380, 60:draft_to]
        behind = layerset.LayerSet(300, 400)
        behind.add("wall", np.full((400, 300, 4), wall, np.uint8), role="background", z=0)
        behind.add("body", body, z=1)
        taken = np.zeros((400, 300), bool)
        taken[60:200, 176:230] = True                                      # the arm lies over the side of the coat, down to here
        source[taken] = (200, 90, 60, 255)
        return source, plate, behind, taken

    def test_shoulder_paint_is_solid_where_it_borders_on_the_body_and_soft_beside_the_ground(self):
        source = np.full((40, 60, 4), (200, 60, 70, 255), np.uint8)
        piece = np.zeros_like(source)
        piece[5:35, 20:40] = (200, 60, 70, 255)
        piece[5:35, 20] = piece[5:35, 39] = (90, 30, 40, 120)
        body = np.zeros((40, 60), bool)
        body[:, :20] = True
        out = joint_under.closed_to_body(piece, source, body)
        self.assertEqual(out[20, 20].tolist(), [200, 60, 70, 255])
        self.assertEqual(out[20, 39].tolist(), [90, 30, 40, 120])

    def test_the_body_ends_where_the_picture_shows_its_side(self):
        for draft_to, front in ((210, False), (160, False), (160, True)):
            with self.subTest(draft_to=draft_to, front=front):
                source, plate, behind, taken = self._coat(draft_to, front=front)
                before = behind.composite().copy()
                truth, out, report = joint_under.true_behind(source, plate, behind, "body", taken)
                np.testing.assert_array_equal(out.composite(), truth)
                np.testing.assert_array_equal(truth[210:], source[210:])               # in the open the picture is right
                np.testing.assert_array_equal(truth[taken], plate[taken])              # under the arm the draft is all there is
                self.assertTrue((out.get("body").alpha[210:380, 60:180] == 255).all())
                self.assertFalse(out.get("body").alpha[210:, 180:].any())
                self.assertGreater(report["wider_px"] if draft_to > 180 else report["narrower_px"], 14)
                np.testing.assert_array_equal(behind.composite(), before)

    def test_the_rim_of_a_limb_leaves_no_ghost_behind_it(self):
        source, plate, behind, taken = self._coat(180)
        source[60:200, 230:232] = (220, 160, 135, 255)                    # the soft rim of the arm over the wall
        truth, _, _ = joint_under.true_behind(source, plate, behind, "body", taken)
        self.assertTrue((truth[60:200, 230:232] == plate[60:200, 230:232]).all())

    def test_equal_pictures_change_nothing(self):
        source, plate, behind, taken = self._coat(180)
        truth, out, report = joint_under.true_behind(plate, plate, behind, "body", taken)
        self.assertIs(truth, plate)
        self.assertIs(out, behind)

    def test_a_raised_sleeve_leaves_a_strip_at_the_shoulder_and_none_in_the_armpit(self):
        body = np.zeros((400, 300), bool)
        body[100:390, 100:200] = True
        sleeve = np.zeros((400, 300, 4), np.uint8)
        sleeve[70:190, 20:104] = (200, 60, 60, 255)
        limb, piece, half = joint_under.whole_root(sleeve, [62, 130], body)
        yy, xx = np.mgrid[:400, :300]
        beyond = np.hypot(xx-62, yy-130) > half + 1
        strip, under = joint_under.shoulder_strip(sleeve[..., 3] > 0, [62, 130], half, body)
        twice = (limb[..., 3] > 0) & (piece[..., 3] > 0) & beyond
        np.testing.assert_array_equal(twice, under & beyond)              # beyond the round end only what a small turn uncovers
        self.assertTrue(strip.any() and not limb[strip].any())
        np.testing.assert_array_equal(np.maximum(limb, piece), sleeve)
        self.assertTrue((piece[92:100, 98:100, 3] == 255).all())
        self.assertFalse(piece[182:, :, 3].any())
        self.assertTrue((piece[125:135, 40:80, 3] == 255).all())

    def test_the_strip_of_the_shoulder_lies_along_the_body_and_never_in_the_armpit(self):
        body = np.zeros((300, 300), bool)
        body[90:290, 100:200] = True
        limb = np.zeros_like(body)
        limb[90:190, 40:100] = True
        strip, under = joint_under.shoulder_strip(limb, [70, 140], 36, body)
        self.assertFalse((strip & under).any())
        self.assertTrue(under[96:100, 80:86].all())                       # what a small turn uncovers beside it
        self.assertTrue(strip[100:108, 92:100].all())
        self.assertFalse(strip[141:].any())
        self.assertFalse(strip[:, :80].any())
        self.assertFalse(joint_under.shoulder_strip(limb, [70, 140], 36, np.zeros_like(body))[0].any())
        horn = limb.copy()
        horn[:106, :83] = False                                         # five pixels beside the strip would stand out of the limb
        self.assertTrue(joint_under.shoulder_strip(horn, [70, 140], 36, body)[0][94:102, 83:88].all())
        puff = limb.copy()
        puff[60:90, 78:100] = True                                      # hangs on the sleeve by what the body keeps beneath it as well
        self.assertFalse(joint_under.shoulder_strip(puff, [70, 140], 36, body)[0][60:84].any())
        limb = np.pad(limb, ((0, 0), (0, 200)))                         # one that sits is wider than high
        body = np.zeros_like(limb)
        body[90:210, 100:480] = True
        strip, _ = joint_under.shoulder_strip(limb, [70, 140], 30, body)
        self.assertTrue(strip[108:114, 92:99].all())
        self.assertFalse(strip[141:].any())


def _make_cover_joint(names=("p0", "p1"), *, front=False):
    """Type A (`cover`): teal cover over warm-beige limb."""
    h, w = 220, 220
    yy, xx = np.mgrid[:h, :w]
    cover_m = (yy >= 40) & (yy < 120) & (xx >= 60) & (xx < 160)
    limb_vis = (yy >= 120) & (yy < 200) & (xx >= 90) & (xx < 130)
    limb_full = (yy >= 45) & (yy < 200) & (xx >= 90) & (xx < 130)
    cover_rgb = np.full((h, w, 3), (20, 82, 84), np.uint8)
    limb_rgb = np.full((h, w, 3), (222, 198, 165), np.uint8)
    bg_rgb = np.full((h, w, 3), (128, 128, 128), np.uint8)
    src_rgb = bg_rgb.copy()
    src_rgb[limb_vis] = limb_rgb[limb_vis]
    src_rgb[cover_m] = cover_rgb[cover_m]
    draft_rgb = bg_rgb.copy()
    draft_rgb[limb_full] = limb_rgb[limb_full]

    ls = layerset.LayerSet(w, h)
    if front:
        # Moving cover (e.g. glove) on top of stationary limb (wrist/sleeve)
        ls.add(names[0], np.dstack([limb_rgb, limb_vis.astype(np.uint8) * 255]), z=0.0, role="part")
        ls.add(names[1], np.dstack([cover_rgb, cover_m.astype(np.uint8) * 255]), z=1.0, role="part")
        driver, parent = names[1], names[0]
    else:
        # Stationary cover (e.g. skirt) on top of moving limb (leg)
        ls.add(names[1], np.dstack([limb_rgb, limb_vis.astype(np.uint8) * 255]), z=0.0, role="part")
        ls.add(names[0], np.dstack([cover_rgb, cover_m.astype(np.uint8) * 255]), z=1.0, role="part")
        driver, parent = names[1], names[0]

    tree = {
        "schema": "artpipe.parttree/1", "width": w, "height": h,
        "parts": [
            {"name": parent, "role": "part"},
            {"name": driver, "role": "part", "parent": parent,
             "joint": {"x": 110.0, "y": 115.0, "half": 20.0, "by": "caller"},
             "motion": {"kind": "turn", "range": [-20.0, 20.0]}},
        ],
    }
    return ls, tree, src_rgb, draft_rgb, limb_full


def _make_divided_joint(names=("q0", "q1")):
    """Type B (`divided`): one continuous warm-brown surface split at y=110."""
    h, w = 220, 220
    yy, xx = np.mgrid[:h, :w]
    surf_rgb = np.full((h, w, 3), (175, 132, 86), np.uint8)
    top_m = (yy >= 40) & (yy < 110) & (xx >= 85) & (xx < 135)
    bot_m = (yy >= 110) & (yy < 190) & (xx >= 85) & (xx < 135)
    ls = layerset.LayerSet(w, h)
    ls.add(names[0], np.dstack([surf_rgb, top_m.astype(np.uint8) * 255]), z=1.0, role="part")
    ls.add(names[1], np.dstack([surf_rgb, bot_m.astype(np.uint8) * 255]), z=0.0, role="part")
    tree = {
        "schema": "artpipe.parttree/1", "width": w, "height": h,
        "parts": [
            {"name": names[0], "role": "part"},
            {"name": names[1], "role": "part", "parent": names[0],
             "joint": {"x": 110.0, "y": 110.0, "half": 24.0, "by": "caller"},
             "motion": {"kind": "turn", "range": [-20.0, 20.0]}},
        ],
    }
    return ls, tree


class JointUnderTests(unittest.TestCase):
    def test_hide_keeps_new_rest_patch_over_an_uncovered_rim(self):
        before = layerset.LayerSet(4, 4)
        before.add("ground", np.full((4, 4, 4), 255, np.uint8), z=0)
        ink = np.zeros((4, 4, 4), np.uint8)
        ink[1, 1:3, 3] = 255
        before.add("ink", ink, z=1)
        lifted = before.copy()
        owner = lifted.get("ink")
        owner.rgba[1, 1] = 0
        patch = layer_cleanup.rest_patch(
            lifted, owner, (np.array([1]), np.array([1])),
            np.array([[0, 0, 0]], np.uint8), suffix="rim_rest",
        )
        final, facts = joint_under.hide(before, lifted)
        self.assertTrue(facts["exact_ok"])
        self.assertEqual(final.validate(), [])
        self.assertEqual(final.get(patch.name).alpha[1, 1], 255)
        self.assertEqual(final.get("ink").alpha[1, 1], 0)

    def test_end_preview_shows_the_returned_stack_not_the_ground_draft(self):
        from PIL import Image

        ls, tree = _make_divided_joint()
        marker = np.zeros((ls.height, ls.width, 4), np.uint8)
        marker[6, 6] = [160, 220, 30, 255]
        ls.add("nearby", marker, z=20, role="element")
        plate = np.full((ls.height, ls.width, 3), 200, np.uint8)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ends.png"
            joint_under.render_ends_1to1(ls, tree, "q1", "q0", plate, path, box=(0, 0, 220, 220))
            with Image.open(path) as sheet:
                self.assertEqual(sheet.getpixel((104 + 6, 34 + 220 + 8 + 6)), (160, 220, 30))

    def test_conflicting_cover_does_not_change_the_source_order(self):
        ls, tree, *_ = _make_cover_joint(("p0", "p1"), front=True)
        # Both layers already cover the contact pixel, so exchanging them repaints the picture.
        ls.get("p0").rgba[115:125, 100:120] = [235, 120, 60, 255]
        before = ls.composite()
        with self.assertRaisesRegex(ValueError, "cover.*resting picture"):
            joint_under.run_joint(ls, tree, "p1", parent_name="p0", cover_name="p0")
        np.testing.assert_array_equal(ls.composite(), before)

    def test_invalid_pick_names_the_missing_candidate(self):
        with self.assertRaisesRegex(ValueError, "tight_9.*whole_1"):
            joint_under._pick_fill_candidate({"candidates": [{"id": "whole_1"}]}, "tight_9")

    def test_removal_ranking_and_default_pick_agree(self):
        candidates = [
            {"id": "unchecked", "removal_gone": None, "remaining_share": 0, "passed": True},
            {"id": "seam", "removal_gone": True, "remaining_share": 0.01, "passed": False},
            {"id": "clean", "removal_gone": True, "remaining_share": 0.02, "passed": True},
        ]
        ordered = sorted(candidates, key=joint_under._removal_rank)
        self.assertEqual([row["id"] for row in ordered], ["clean", "seam", "unchecked"])
        chosen, needs_review = joint_under._pick_fill_candidate({"candidates": ordered})
        self.assertEqual(chosen["id"], "clean")
        self.assertFalse(needs_review)

    def test_supplied_part_plate_reports_the_retained_moving_piece(self):
        ls, tree = _make_divided_joint()
        tree["parts"][1].pop("parent")
        base = np.full((ls.height, ls.width, 4), 255, np.uint8)
        ls.add("wall", base, z=-1, role="background")
        src = ls.composite()[..., :3].copy()
        out, facts = joint_under.run_joint(ls, tree, "q0", parent_name="q1",
                                           about=[110, 110, 24], range_deg=[-16, 18],
                                           behind_part_rgbs={"q1": src})
        check = facts["part_behind"]["completed"]["q1"]["removal"]
        self.assertFalse(check["gone"])
        self.assertIn("q1", facts["part_behind"]["needs_part_behind"])
        self.assertTrue(layer_cleanup.rest_error(out, ls)["ok"])

    def test_second_joint_keeps_earlier_motion_and_exact_rest(self):
        import layer_motion
        import layer_work

        ls, tree = _make_divided_joint(("upper", "forearm"))
        hand = np.zeros((ls.height, ls.width, 4), np.uint8)
        hand[190:207, 94:127] = [175, 132, 86, 255]
        ls.add("hand", hand, role="part")
        tree["parts"].append({"name": "hand", "role": "part"})
        ls.tree = tree
        src = ls.composite()
        with tempfile.TemporaryDirectory() as directory:
            dest = Path(directory)
            first, _ = layer_work.run(ls, src, "under", "forearm", joint_kind="divided", dest=dest/"first")
            saved = first.save(dest/"saved")
            second, report = layer_work.run(layerset.load(saved), src, "under", "hand", joint_kind="divided",
                                            parent="forearm", about=[109, 190, 15], range_deg=[-12, 12],
                                            dest=dest/"second")
        self.assertTrue(report["rest"]["ok"])
        self.assertEqual(layer_work.row(first.tree, "forearm")["motion"],
                         layer_work.row(second.tree, "forearm")["motion"])
        pivot = [[109, 190]]
        moved_parent = layer_motion.points(second.tree, "hand", {"forearm": 12}, pivot)
        np.testing.assert_allclose(layer_motion.points(second.tree, "hand", {"forearm": 12, "hand": 10}, pivot),
                                   moved_parent)
        self.assertFalse(np.array_equal(joint_under.render_pose(second, second.tree, {"forearm": 12}),
                                         joint_under.render_pose(second, second.tree, {"forearm": 12, "hand": 10})))

    def test_joint_plan_rejects_bad_geometry_with_the_field_named(self):
        from capabilities.layerwork import plan

        for field, bad in (("about", [3]), ("about", [0, 30, -5]), ("range", [20, -20]), ("range", [0, float("inf")])):
            with self.subTest(field=field, bad=bad), self.assertRaisesRegex(ValueError, field):
                plan.validate({"do": "under", field: bad})
        plan.validate({"do": "under", "about": [-10, 12, 2], "range": [0, 0]})

    def test_joint_plan_names_optional_outputs_and_runtime_matte_weights(self):
        from unittest.mock import patch
        from capabilities.layerwork import plan
        from model_records import lock_rows

        step = {"do": "under", "cover_say": "cover", "joint_kind": "cover"}
        self.assertTrue(plan.outputs(step)["ends.png"]["optional"])
        self.assertEqual(plan.outputs(step)["turn.webp"]["type"], "image")
        self.assertEqual(plan.outputs({"do": "clear"}), {})
        locks = lock_rows("workflows/artpipe/weights.lock.json")
        with patch("cutout.total_ram_gib", return_value=32):
            weights = plan.weights(step, locks)
            self.assertIn("pixelmatte", {r["group"] for r in weights})
            self.assertGreaterEqual(plan.ram_mib(step), 16384)
            self.assertNotIn("pixelmatte", {r["group"] for r in plan.weights(dict(step, joint_kind="divided"), locks)})

    def test_fixed_shadow_stays_at_its_original_position(self):
        import layer_move

        ls, tree = _make_divided_joint(("carrier", "driver"))
        rgba = np.zeros((ls.height, ls.width, 4), np.uint8)
        rgba[195:205, 70:100] = [60, 60, 60, 255]
        ls.add("cast", rgba, role="shadow", z=-1)
        tree["parts"].append({"name": "cast", "role": "shadow", "of": "driver"})
        out, _ = joint_under.run_joint(ls, tree, "driver", joint_kind="divided", shadow="fixed")
        stack = layer_move.Stack(out, out.tree)
        rest, rest_box = stack.moved("cast", {})
        moved, moved_box = stack.moved("cast", {}, shift={"carrier": (10, 0)})
        self.assertEqual(rest_box, moved_box)
        np.testing.assert_array_equal(rest, moved)

    def test_cover_stump_reaches_under_a_soft_cover_edge(self):
        import cv2

        for soft in (0, 1.5, 5.0):
            ls, tree, _, draft, full = _make_cover_joint()
            if soft:
                cover, limb = ls.get("p0"), ls.get("p1")
                edge = cv2.GaussianBlur((cover.alpha > 0).astype(np.float32), (0, 0), soft)
                whole = cv2.GaussianBlur(full.astype(np.float32), (0, 0), soft)
                cover.rgba[..., 3] = np.rint(edge * 255)
                limb.rgba[..., 3] = np.rint(whole * (1 - edge) * 255)
            out, rep = joint_under.apply_cover_candidate(
                ls, tree, "p1", draft_rgb=draft, cutout_alpha=full.astype(np.uint8) * 255)
            self.assertTrue(rep["reach_ok"], (soft, rep))
            self.assertLessEqual(layer_cleanup.rest_error(out, ls)["max"], 1)

    def test_fixed_shadow_shows_once_when_a_resting_one_is_there(self):
        import layer_move

        for pair in (False, True):
            ls, tree = _make_divided_joint(("carrier", "driver"))
            rgba = np.zeros((ls.height, ls.width, 4), np.uint8)
            rgba[195:205, 70:100] = [60, 60, 60, 120]
            for name, flag in (("rest_cast", "rest_only"), ("moved_cast", "moved_only"))[:1 + pair]:
                ls.add(name, rgba, role="shadow", z=-1, blend="multiply", extra={flag: True})
                tree["parts"].append({"name": name, "role": "shadow", "of": "driver", flag: True})
            out, _ = joint_under.run_joint(ls, tree, "driver", joint_kind="divided", shadow="fixed")
            stack = layer_move.Stack(out, out.tree)
            casts = [la.name for la in out.layers if la.role == "shadow"]
            for values, shift in (({}, {}), ({"driver": 15.0}, {}), ({}, {"carrier": (10, 0)})):
                seen = [(p, b) for n in casts for p, b in [stack.moved(n, values, shift=shift)] if p[..., 3].any()]
                self.assertEqual(len(seen), 1, (pair, values, shift))
                self.assertEqual(int((seen[0][0][..., 3] > 0).sum()), 300)
            self.assertTrue(ls.get("rest_cast").extra.get("rest_only"))     # the set it was given stays as it was

    def test_one_draft_subject_search_and_figure_interior_rule(self):
        """ONE draft removing only the arm + ONE subject search divides newly visible pixels across
        same-subject layers, puts unclaimed interior pixels onto direct-behind body (never scene),
        and takes scene only outside the figure outline."""
        h, w = 220, 220
        park_col = np.array([75, 145, 70], dtype=np.uint8)
        body_col = np.array([62, 52, 48], dtype=np.uint8)
        blouse_col = np.array([235, 232, 228], dtype=np.uint8)
        belt_col = np.array([120, 72, 40], dtype=np.uint8)
        sleeve_col = np.array([210, 208, 202], dtype=np.uint8)
        arm_col = np.array([218, 175, 145], dtype=np.uint8)
        bench_col = np.array([165, 125, 85], dtype=np.uint8)

        # Arm overlaps: blouse (y=90..110, x=80..135), dark waist gap (y=110..120, x=80..135),
        # belt (y=120..135, x=80..135), AND green park outside torso (y=95..130, x=135..170).
        fig_m = np.zeros((h, w), bool)
        fig_m[40:195, 75:135] = True
        blouse_full = np.zeros((h, w), bool)
        blouse_full[50:110, 75:135] = True
        belt_full = np.zeros((h, w), bool)
        belt_full[120:145, 75:135] = True
        sleeve_m = np.zeros((h, w), bool)
        sleeve_m[60:95, 50:75] = True
        arm_m = np.zeros((h, w), bool)
        arm_m[90:135, 70:170] = True
        bench_m = np.zeros((h, w), bool)
        bench_m[150:190, 15:55] = True

        # Draft removes ONLY the arm: torso (blouse, waist, belt) and park are continuous underneath!
        draft = np.full((h, w, 3), park_col, dtype=np.uint8)
        draft[bench_m] = bench_col
        draft[fig_m] = body_col
        draft[blouse_full] = blouse_col
        draft[belt_full] = belt_col
        draft[sleeve_m] = sleeve_col

        src = draft.copy()
        src[arm_m] = arm_col

        def _mk(mask, col):
            arr = np.zeros((h, w, 4), dtype=np.uint8)
            arr[mask, :3] = col
            arr[mask, 3] = 255
            return arr

        park_vis = ~fig_m & ~sleeve_m & ~arm_m & ~bench_m
        body_vis = fig_m & ~blouse_full & ~belt_full & ~arm_m
        blouse_vis = blouse_full & ~arm_m
        belt_vis = belt_full & ~arm_m

        tree = {
            "schema": "artpipe.parttree/1", "width": w, "height": h,
            "parts": [
                {"name": "park", "role": "scene", "word": "park"},
                {"name": "bench", "role": "object", "word": "bench", "parent": "park_furniture"},
                {"name": "woman_remainder", "role": "character", "word": "woman", "parent": "woman"},
                {"name": "woman_blouse", "role": "clothing", "word": "white blouse", "parent": "woman"},
                {"name": "woman_belt", "role": "clothing", "word": "brown belt", "parent": "woman"},
                {"name": "woman_sleeve", "role": "clothing", "word": "sleeve", "parent": "woman"},
                {"name": "woman_forearm", "role": "object", "word": "forearm", "parent": "woman_sleeve",
                 "joint": {"x": 72.0, "y": 95.0, "half": 16.0},
                 "motion": {"kind": "turn", "range": [-16.0, 16.0]}},
            ],
        }
        ls = layerset.LayerSet(w, h, tree=tree)
        ls.add("park", _mk(park_vis, park_col), role="background", z=0.0)
        ls.add("bench", _mk(bench_m, bench_col), role="element", z=0.5)
        ls.add("woman_remainder", _mk(body_vis, body_col), role="figure", z=1.0)
        ls.add("woman_blouse", _mk(blouse_vis, blouse_col), role="element", z=2.0)
        ls.add("woman_belt", _mk(belt_vis, belt_col), role="element", z=3.0)
        ls.add("woman_sleeve", _mk(sleeve_m, sleeve_col), role="element", z=4.0)
        ls.add("woman_forearm", _mk(arm_m, arm_col), role="element", z=5.0)

        search_calls = []

        def fake_search(pic, words):
            search_calls.append(list(words))
            # Return whole-figure outline (`woman`) + same-subject part masks on the draft
            return [
                {"word": "woman", "mask": fig_m | sleeve_m, "score": 0.95},
                {"word": "white blouse", "mask": blouse_full, "score": 0.92},
                {"word": "brown belt", "mask": belt_full, "score": 0.91},
            ]

        out, rep = joint_under.run_joint(
            ls, tree, "woman_forearm", source_rgb=src, parent_name="woman_sleeve",
            behind_rgb=draft, joint_kind="divided", search_fn=fake_search,
        )
        # ONE search call on the draft, querying only same-subject words (never unrelated `bench`)
        self.assertEqual(len(search_calls), 1)
        self.assertNotIn("bench", " ".join(search_calls[0]).casefold())
        # Blouse got white blouse paint; belt got brown belt paint
        self.assertEqual(int(out.get("woman_blouse").alpha[100, 105]), 255)
        self.assertLess(np.abs(out.get("woman_blouse").rgba[100, 105, :3].astype(int) - blouse_col.astype(int)).max(), 4)
        self.assertEqual(int(out.get("woman_belt").alpha[127, 105]), 255)
        self.assertLess(np.abs(out.get("woman_belt").rgba[127, 105, :3].astype(int) - belt_col.astype(int)).max(), 4)
        # Unclaimed dark waist strip inside figure outline went to `woman_remainder`, NEVER to `park`!
        self.assertEqual(int(out.get("woman_remainder").alpha[115, 105]), 255)
        self.assertLess(np.abs(out.get("woman_remainder").rgba[115, 105, :3].astype(int) - body_col.astype(int)).max(), 4)
        self.assertEqual(int(out.get("park").alpha[115, 105]), 0)
        # Outside the figure outline (`x=155`), `park` received green park paint!
        self.assertEqual(int(out.get("park").alpha[110, 155]), 255)
        self.assertLess(np.abs(out.get("park").rgba[110, 155, :3].astype(int) - park_col.astype(int)).max(), 4)
        # Unrelated `bench` untouched
        np.testing.assert_array_equal(out.get("bench").rgba, ls.get("bench").rgba)
        # Automated no-eye check at both ends passes cleanly!
        self.assertTrue(rep["audit"]["figure_interior"]["ok"])
        self.assertEqual(rep["audit"]["figure_interior"]["worst_scene_px"], 0)
        self.assertEqual(rep["audit"]["figure_interior"]["worst_hole_px"], 0)
        self.assertLessEqual(layer_cleanup.rest_error(out, src)["max"], 1)
        self.assertEqual(out.validate(), [])

    def test_paired_drafts_report_a_retained_held_part_without_repairing(self):
        """Per-piece removal check catches a small retained `along` piece (<20% of sum) after `layer_work.join`,
        constrains the follow-up strictly to the stayed piece + halo so outside pixels stay byte-exact,
        and never auto-attaches an independent `character` child without explicit `along`."""
        from unittest.mock import patch
        import layer_work as lw

        h, w = 200, 200
        wall_col = np.array([210, 205, 195], dtype=np.uint8)
        sleeve_col = np.array([165, 175, 190], dtype=np.uint8)
        arm_col = np.array([195, 130, 95], dtype=np.uint8)
        glove_col = np.array([55, 38, 28], dtype=np.uint8)
        child_col = np.array([190, 70, 95], dtype=np.uint8)

        wall = np.full((h, w, 4), [*wall_col, 255], dtype=np.uint8)
        sleeve = np.zeros((h, w, 4), dtype=np.uint8)
        sleeve[40:80, 25:65] = [*sleeve_col, 255]
        # Large forearm (80x35 = 2800 px) + small glove (18x20 = 360 px, only 11.4% of combined mask!)
        arm = np.zeros((h, w, 4), dtype=np.uint8)
        arm[80:115, 45:125] = [*arm_col, 255]
        glove = np.zeros((h, w, 4), dtype=np.uint8)
        glove[85:105, 125:143] = [*glove_col, 255]
        # Independent carried character child (`role="character"`) must NOT be swept into `moving_items`!
        carried = np.zeros((h, w, 4), dtype=np.uint8)
        carried[135:175, 145:180] = [*child_col, 255]

        tree = {
            "schema": "artpipe.parttree/1", "width": w, "height": h,
            "parts": [
                {"name": "wall", "role": "scene"},
                {"name": "sleeve", "role": "clothing", "parent": "hero"},
                {"name": "forearm", "role": "part", "parent": "sleeve",
                 "joint": {"x": 50.0, "y": 80.0, "half": 16.0},
                 "motion": {"kind": "turn", "range": [-15.0, 15.0]}},
                {"name": "glove", "role": "clothing", "parent": "hero"},
                {"name": "carried_figure", "role": "character", "parent": "forearm"},
            ],
        }
        ls = layerset.LayerSet(w, h, tree=tree)
        ls.add("wall", wall, role="background", z=0.0)
        ls.add("sleeve", sleeve, role="element", z=1.0)
        ls.add("forearm", arm, role="element", z=2.0)
        ls.add("glove", glove, role="element", z=3.0)
        ls.add("carried_figure", carried, role="figure", z=4.0)
        src = ls.composite()[..., :3]

        # Draft 1 erases the large forearm cleanly, but keeps 100% of the small glove (11.4% of combined mask)!
        draft1 = src.copy()
        draft1[80:115, 45:125] = wall_col
        calls = []

        def fake_fill_behind(picture, thing_mask, thing_name, **kwargs):
            calls.append((thing_name, kwargs["show_target"]))
            return {"candidates": [{"id": "whole_1", "way": "words", "image": draft1}]}

        with tempfile.TemporaryDirectory() as tmp, \
             patch("layer_fill_shared.fill_behind", side_effect=fake_fill_behind):
            dest = Path(tmp)
            out, rep = lw.run(
                ls, src, "under", "forearm", along=["glove"], parent="sleeve",
                about=[50, 80, 16], range_deg=[-15, 15], joint_kind="divided",
                behind_say="plain wall", runner=lambda s, sd: ({}, {}), dest=dest, stop_at="drafts",
            )
            self.assertEqual(len(calls), 1)
            thing, way = calls[0]
            self.assertNotIn("carried", thing.casefold())
            self.assertEqual(way, "both")
            self.assertEqual(rep["under"]["behind"]["status"], "choose")
            choices = json.loads((dest / "candidates/index.json").read_text())["behind"]
            self.assertTrue(any(p["name"] == "glove" and not p["gone"] for p in choices[0]["per_piece"]))
            self.assertEqual(out.names(), ls.names())
            self.assertTrue(rep["rest"]["ok"])

    def test_ground_match_must_connect_to_seen_ground(self):
        mover = np.zeros((50, 60), bool)
        mover[12:38, 24:36] = True
        ground = np.zeros_like(mover)
        ground[:, :24] = True
        body = ~(mover | ground)
        draft = np.full((50, 60, 3), (205, 175, 145), np.uint8)
        draft[ground] = (68, 116, 42)
        draft[23:29, 24:30] = (68, 116, 42)
        draft[15:18, 30:34] = (68, 116, 42)
        gap = joint_under._ground_continuation(draft, mover, ground, body, 10)
        self.assertTrue(gap[23:29, 24:30].all())
        self.assertFalse(gap[15:18, 30:34].any())
        self.assertEqual(gap.sum(), 36)

    def test_figure_interior_check_flags_scene_and_holes_without_refusing(self):
        """Automated no-eye check flags scene-showing-through and transparent holes inside the figure
        at both ends as factual notes with bounding boxes, never refusing."""
        h, w = 200, 200
        park_col = np.array([60, 155, 65], dtype=np.uint8)
        body_col = np.array([230, 225, 220], dtype=np.uint8)
        arm_col = np.array([195, 145, 115], dtype=np.uint8)

        fig_m = np.zeros((h, w), bool)
        fig_m[40:180, 60:140] = True
        arm_m = np.zeros((h, w), bool)
        arm_m[90:120, 65:135] = True

        # Intentionally leave `body` missing under `arm`: left half shows `park` (scene), right half is transparent hole!
        park = np.zeros((h, w, 4), dtype=np.uint8)
        park[:, :100] = [*park_col, 255]
        body = np.zeros((h, w, 4), dtype=np.uint8)
        body[fig_m & ~arm_m] = [*body_col, 255]
        arm = np.zeros((h, w, 4), dtype=np.uint8)
        arm[arm_m] = [*arm_col, 255]

        tree = {
            "schema": "artpipe.parttree/1", "width": w, "height": h,
            "parts": [
                {"name": "park", "role": "scene"},
                {"name": "body", "role": "character", "parent": "woman"},
                {"name": "arm", "role": "part", "parent": "body",
                 "joint": {"x": 68.0, "y": 105.0, "half": 15.0},
                 "motion": {"kind": "turn", "range": [-18.0, 18.0]}},
            ],
        }
        ls = layerset.LayerSet(w, h, tree=tree)
        ls.add("park", park, role="background", z=0.0)
        ls.add("body", body, role="figure", z=1.0)
        ls.add("arm", arm, role="element", z=2.0)

        chk = joint_under.check_figure_interior_at_ends(ls, tree, "arm", fig_m, orig_tree=tree)
        self.assertFalse(chk["ok"])
        self.assertGreater(chk["worst_scene_px"], 0)
        self.assertGreater(chk["worst_hole_px"], 0)
        self.assertTrue(len(chk["notes"]) >= 1)
        for end in chk["ends"]:
            self.assertIsNotNone(end["scene_box"])
            self.assertIsNotNone(end["hole_box"])
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "ends.png"
            info = joint_under.render_ends_1to1(ls, tree, "arm", "body", ls.composite()[..., :3], p, figure_interior=chk)
            self.assertTrue(p.is_file())
            self.assertFalse(info["figure_interior"]["ok"])

    def test_classify_joint_kind_is_name_invariant(self):
        """English, neutral IDs, and German names produce identical joint kinds."""
        ls_en, tr_en, _, _, _ = _make_cover_joint(("pleated_skirt", "wooden_door"))
        ls_id, tr_id, _, _, _ = _make_cover_joint(("p01", "p02"))
        ls_de, tr_de, _, _, _ = _make_cover_joint(("rock", "bein"))
        for ls_x, tr_x, drv in ((ls_en, tr_en, "wooden_door"), (ls_id, tr_id, "p02"), (ls_de, tr_de, "bein")):
            self.assertEqual(joint_under.classify_joint_kind(ls_x, tr_x, drv)["kind"], "cover")

    def test_straight_cut_checker_flags_box_cut_and_passes_organic_outline(self):
        """Cause 1: straight box cuts on free outer silhouettes are caught; curved outlines & canvas borders pass."""
        h, w = 200, 200
        yy, xx = np.mgrid[:h, :w]
        # Clean disk (organic curved outline) -> ok
        disk = (xx - 100) ** 2 + (yy - 100) ** 2 <= 45 ** 2
        self.assertTrue(joint_under.check_straight_cuts(disk, half=30.0)["ok"])
        # Disk chopped off horizontally by a finder box at y=120 -> flagged!
        chopped = disk & (yy < 120)
        res = joint_under.check_straight_cuts(chopped, half=30.0)
        self.assertFalse(res["ok"])
        self.assertGreater(res["count"], 0)
        self.assertEqual(res["straight_cuts"][0]["axis"], "horizontal")
        # Disk clipped only by the canvas bottom edge -> ok (canvas border is natural framing)
        at_edge = (xx - 100) ** 2 + (yy - 180) ** 2 <= 45 ** 2
        self.assertTrue(joint_under.check_straight_cuts(at_edge, half=30.0)["ok"])

    def test_cover_stump_under_moving_cover_never_peeks_out_far_side(self):
        """Cause 2: under a moving front cover (glove/boot), hidden paint is a ~1-width stump hidden by the cover."""
        ls, tree, src_rgb, draft_rgb, limb_full = _make_cover_joint(("wrist", "glove"), front=True)
        # Put a wide extra hand blob far up inside the cover (y=40..70) in the draft cutout
        bloated_cut = limb_full.copy()
        bloated_cut[42:75, 65:155] = True
        out, rep = joint_under.apply_cover_candidate(
            ls, tree, "glove",
            draft_rgb=draft_rgb, cutout_alpha=bloated_cut.astype(np.uint8) * 255,
            source_rgb=src_rgb, step=5.0,
        )
        self.assertEqual(rep["joint_kind"], "cover")
        self.assertLessEqual(rep["rest_max_diff"], 1)
        # Stump must NOT include the bloated far-end hand pixels at y=42..55!
        self.assertEqual(int((out.get("wrist").alpha[42:55, 65:155] >= 128).sum()), 0)
        notes = joint_under.audit(ls, out, tree, "glove", step=5.0)
        self.assertEqual(notes["rest_max_diff"], 0)
        self.assertEqual(notes["worst_gap_px"], 0)
        self.assertEqual(notes["worst_spill_px"], 0)

    def test_cover_stump_under_stationary_cover_keeps_rounded_limb_stump(self):
        """Type A (`front=False`, e.g. leg under skirt): rounded stump up to ~1 limb width inside cover."""
        ls, tree, src_rgb, draft_rgb, limb_full = _make_cover_joint(("p0", "p1"), front=False)
        out, rep = joint_under.apply_cover_candidate(
            ls, tree, "p1",
            draft_rgb=draft_rgb, cutout_alpha=limb_full.astype(np.uint8) * 255,
            source_rgb=src_rgb, step=5.0,
        )
        self.assertEqual(rep["rest_max_diff"], 0)
        self.assertGreaterEqual(rep["reach_px"], 35.0)
        notes = joint_under.audit(ls, out, tree, "p1", step=5.0)
        self.assertEqual(notes["worst_gap_px"], 0)
        self.assertEqual(notes["holds_range_note"], [-20.0, 20.0])

    def test_divided_surface_uses_source_pixels_and_zero_model_paint(self):
        """Type B (`divided`): rig-artist round cap uses source pixels only, 0/255 exact at rest, 0 gap."""
        ls, tree = _make_divided_joint(("q0", "q1"))
        self.assertEqual(joint_under.classify_joint_kind(ls, tree, "q1")["kind"], "divided")
        out, rep = joint_under.apply_divided_surface(ls, tree, "q1", step=5.0)
        self.assertEqual(rep["rest_max_diff"], 0)
        self.assertEqual(rep["model_px"], 0)
        self.assertGreater(rep["back_source_px"], 0)
        notes = joint_under.audit(ls, out, tree, "q1", step=5.0)
        self.assertEqual(notes["worst_gap_px"], 0)
        self.assertEqual(notes["worst_spill_px"], 0)
        self.assertEqual(notes["holds_range_note"], [-20.0, 20.0])

    def test_opening_layer_behind_both_is_exact_at_rest_and_shows_when_opened(self):
        """Cause 4: opening interior sits behind both parts, 0/255 exact at rest, visible when turned."""
        ls, tree = _make_divided_joint(("upper_jaw", "lower_jaw"))
        h, w = ls.height, ls.width
        op_rgb = np.full((h, w, 3), (38, 18, 22), np.uint8)
        op_mask = np.zeros((h, w), dtype=bool)
        op_mask[95:130, 88:132] = True
        out, rep = joint_under.apply_divided_surface(
            ls, tree, "lower_jaw",
            opening_rgba=np.dstack([op_rgb, op_mask.astype(np.uint8) * 255]),
            step=5.0,
        )
        self.assertIn("lower_jaw_opening", out.names())
        self.assertGreater(rep["opening_px"], 0)
        self.assertEqual(rep["rest_max_diff"], 0)
        self.assertEqual(layer_cleanup.rest_error(out, ls)["max"], 0)
        turned = joint_under.render_pose(out, tree, {"lower_jaw": 20.0})
        self.assertEqual(turned.shape, (h, w, 4))
        notes = joint_under.audit(ls, out, tree, "lower_jaw", step=5.0, joint_kind="divided")
        self.assertEqual(notes["rest_max_diff"], 0)

    def test_extract_outline_delegates_to_shared_dual_matte(self):
        """Outline extraction delegates cleanly to shared `cutout.dual_matte`."""
        rgb = np.full((48, 48, 3), 120, np.uint8)
        rgb[12:36, 12:36] = (200, 90, 40)
        fake_a = np.zeros((48, 48), np.float32)
        fake_a[12:36, 12:36] = 1.0
        alpha_u8, info = joint_under.extract_outline(rgb, zoom=False, runner=lambda img: (fake_a, fake_a))
        self.assertEqual(alpha_u8.dtype, np.uint8)
        self.assertEqual(int(alpha_u8[24, 24]), 255)
        self.assertEqual(int(alpha_u8[2, 2]), 0)
        self.assertIn("agree_share", info)

    def test_run_joint_honest_not_painted_without_draft_and_assembly_export(self):
        """Cover joint with no draft stays unchanged (`not painted`); divided joint exports cleanly."""
        ls_c, tr_c, _, _, _ = _make_cover_joint(("p0", "p1"))
        out_c, rep_c = joint_under.run_joint(ls_c, tr_c, "p1")
        self.assertTrue(rep_c["paint"]["not_painted"])
        np.testing.assert_array_equal(out_c.get("p1").rgba, ls_c.get("p1").rgba)

        ls_d, tr_d = _make_divided_joint(("q0", "q1"))
        out_d, rep_d = joint_under.run_joint(ls_d, tr_d, "q1")
        rows = joint_under.to_assembly_rows(ls_d, out_d, tr_d, "q1", apply_report=rep_d["apply"], audit_report=rep_d["audit"])
        self.assertEqual(layer_cleanup.rest_error(out_d, ls_d)["max"], 0)
        assembled, _ = layer_build.assemble(ls_d.composite()[..., :3], rows, tree=tr_d)
        fg = ls_d.composite()[..., 3] >= 128
        self.assertTrue(np.array_equal(assembled.composite()[fg, :3], ls_d.composite()[fg, :3]))
        with tempfile.TemporaryDirectory() as tmp:
            psd = Path(tmp) / "joint.psd"
            assembled.export_psd(psd)
            self.assertTrue(psd.is_file() and psd.stat().st_size > 100)

    def test_no_machine_paths_in_joint_modules(self):
        root = Path(__file__).resolve().parents[2] / "tools/artpipe"
        for fname in ("joint_under.py", "joint_guard.py"):
            txt = (root / fname).read_text(encoding="utf-8")
            self.assertNotIn("/home/", txt, fname)
            self.assertNotIn("nvme-art", txt, fname)

    def test_lift_delegates_to_layer_rounds_lift_and_splits_owners_exact_rest(self):
        """Joint lifting calls `layer_rounds.lift` (not duplicate cleanup/hull code): clean edges + owner split."""
        import layer_rounds
        from unittest import mock

        self.assertFalse(hasattr(joint_under, "clean_one_piece"))
        self.assertFalse(hasattr(joint_under, "build_behind_plate"))

        # Scene: green sky bg (z=0), brown body carrier (z=1), blue front arm overlapping BOTH body and sky (z=2),
        # plus an unrelated bystander pillar (z=0.5) far away that must remain byte-for-byte untouched!
        h, w = 220, 220
        sky_col = np.array([120, 175, 220], np.uint8)
        body_col = np.array([150, 95, 55], np.uint8)
        arm_col = np.array([50, 100, 190], np.uint8)
        pillar_col = np.array([80, 130, 85], np.uint8)

        emptied = np.full((h, w, 3), sky_col, np.uint8)
        emptied[40:180, 10:40] = pillar_col
        emptied[50:190, 75:145] = body_col

        arm_mask = np.zeros((h, w), bool)
        arm_mask[95:130, 105:195] = True  # overlaps body (105..145) AND sky (145..195)
        src = emptied.copy()
        src[arm_mask] = arm_col

        bg_rgba = np.zeros((h, w, 4), np.uint8)
        bg_vis = ~arm_mask & ~((np.arange(h)[:, None] >= 40) & (np.arange(h)[:, None] < 180) & (np.arange(w)[None, :] >= 10) & (np.arange(w)[None, :] < 40)) & ~((np.arange(h)[:, None] >= 50) & (np.arange(h)[:, None] < 190) & (np.arange(w)[None, :] >= 75) & (np.arange(w)[None, :] < 145))
        bg_rgba[bg_vis] = (*sky_col, 255)
        pillar_rgba = np.zeros((h, w, 4), np.uint8)
        pillar_rgba[40:180, 10:40] = (*pillar_col, 255)
        body_rgba = np.zeros((h, w, 4), np.uint8)
        body_vis = np.zeros((h, w), bool)
        body_vis[50:190, 75:145] = True
        body_vis &= ~arm_mask
        body_rgba[body_vis] = (*body_col, 255)
        arm_rgba = np.zeros((h, w, 4), np.uint8)
        arm_rgba[arm_mask] = (*arm_col, 255)

        tree = {
            "schema": "artpipe.parttree/1", "width": w, "height": h,
            "parts": [
                {"name": "sky", "role": "scene", "word": "sky"},
                {"name": "pillar", "role": "object", "word": "pillar"},
                {"name": "body", "role": "object", "word": "body"},
                {"name": "arm", "role": "object", "word": "arm", "parent": "body",
                 "joint": {"x": 110.0, "y": 112.0, "half": 17.0, "by": "test"},
                 "motion": {"kind": "turn", "range": [-18.0, 18.0]}},
            ],
        }
        ls = layerset.LayerSet(w, h, tree=tree)
        ls.add("sky", bg_rgba, role="background", z=0.0)
        ls.add("pillar", pillar_rgba, role="element", z=1.0)
        ls.add("body", body_rgba, role="element", z=2.0)
        ls.add("arm", arm_rgba, role="element", z=3.0)

        with mock.patch("layer_rounds.lift", wraps=layer_rounds.lift) as spy_lift:
            out, rep = joint_under.run_joint(
                ls, tree, "arm", source_rgb=src, behind_rgb=emptied, joint_kind="divided",
            )
            self.assertEqual(spy_lift.call_count, 1)

        # Unrelated bystander stayed byte-for-byte untouched!
        np.testing.assert_array_equal(out.get("pillar").rgba, pillar_rgba)
        self.assertNotIn("pillar", rep["rest_updated"])
        # Carrier `body` got hidden body pixels under arm; `sky` got hidden sky pixels under arm!
        self.assertEqual(int(out.get("body").alpha[112, 135]), 255)
        self.assertLess(np.abs(out.get("body").rgba[112, 135, :3].astype(int) - body_col.astype(int)).max(), 4)
        self.assertEqual(int(out.get("sky").alpha[112, 175]), 255)
        self.assertLess(np.abs(out.get("sky").rgba[112, 175, :3].astype(int) - sky_col.astype(int)).max(), 4)
        # Exact rest composite <= 1/255 and zero validate() problems (including soft-edge hidden checks)!
        self.assertLessEqual(layer_cleanup.rest_error(out, src)["max"], 1)
        self.assertEqual(out.validate(), [])

    def test_one_call_layerwork_under_writes_alone_behind_turn_webp_and_candidates(self):
        """One layerwork do=under call produces clean layers, behind.png, alone.png, turn.png, turn.webp, and 1:1 candidates."""
        from PIL import Image
        import layer_work as lw

        ls, tree, src_rgb, draft_rgb, _ = _make_cover_joint(("apron", "leg"))
        # Remove joint/parent from tree to prove caller fields (`parent`, `about`, `range`, `shadow`) work in one call
        bare_ls = ls.copy()
        # Include a dangling virtual-group parent on the carrier (as emitted by `layerfind apart`)
        bare_ls.tree = {"schema": "artpipe.parttree/1", "width": ls.width, "height": ls.height,
                        "parts": [{"name": "apron", "role": "clothing", "parent": "figure_group"}, {"name": "leg", "role": "object"}]}

        def fake_runner(steps, seed):
            reports, dirs = {}, {}
            for st in steps:
                sd = Path(st["input"]).parent / f"out_{st['id']}"
                sd.mkdir(parents=True, exist_ok=True)
                im = Image.open(st["input"]).convert("RGB")
                # Return clean filled image matching step input size
                out_im = Image.fromarray(draft_rgb).resize(im.size, Image.Resampling.LANCZOS)
                out_im.save(sd / "pass-01.png")
                reports[st["id"]] = {"id": st["id"], "state": "ok"}
                dirs[st["id"]] = str(sd)
            return reports, dirs

        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "under_out"
            out, rep = lw.run(
                bare_ls, src_rgb, "under", "leg",
                parent="apron", about=[110, 115, 22], range_deg=[-20, 20],
                cover_say="apron | apron shadow | leg continuing smoothly up under apron",
                behind_say="standing figure | leg shadow | plain studio ground", pick={"behind": "whole_1"},
                shadow="fixed",
                cutout_second_look=False,
                runner=fake_runner, dest=dest,
            )
            self.assertTrue(rep["rest"]["ok"])
            self.assertEqual(out.validate(), [])
            self.assertEqual(rep["under"]["shadow_mode"], "fixed")
            self.assertTrue((dest / "alone.png").is_file())
            self.assertTrue((dest / "ends.png").is_file())
            self.assertTrue((dest / "behind.png").is_file())
            self.assertTrue((dest / "turn.png").is_file())
            self.assertTrue((dest / "turn.webp").is_file())
            self.assertTrue((dest / "candidates" / "index.json").is_file())
            ends_meta = rep["under"]["ends_1to1"]
            self.assertEqual(ends_meta["scale"], 1.0)
            bw, bh = ends_meta["tile_size"]
            with Image.open(dest / "ends.png") as ends_im:
                ew, eh = ends_im.size
            self.assertEqual(ew, 96 + 2 * bw + 24)
            self.assertEqual(eh, 34 + 2 * bh + 24)
            cands = list((dest / "candidates").glob("*.png"))
            self.assertGreaterEqual(len(cands), 4)

    def test_multi_layer_behind_completes_covered_subject_layer_with_own_paint_not_wall(self):
        """Ground comes from whole-subject edit; covered subject layer (apron behind bowl) gets its own paint via layer_rounds.lift."""
        h, w = 220, 220
        wall_col = np.array([210, 195, 175], dtype=np.uint8)
        apron_col = np.array([35, 60, 120], dtype=np.uint8)
        cuff_col = np.array([185, 195, 205], dtype=np.uint8)
        bowl_col = np.array([185, 100, 55], dtype=np.uint8)

        wall = np.zeros((h, w, 4), dtype=np.uint8)
        wall[..., :3] = wall_col
        wall[..., 3] = 255

        apron = np.zeros((h, w, 4), dtype=np.uint8)
        apron[70:200, 95:190, :3] = apron_col
        apron[70:200, 95:190, 3] = 255

        cuff = np.zeros((h, w, 4), dtype=np.uint8)
        cuff[60:105, 55:100, :3] = cuff_col
        cuff[60:105, 55:100, 3] = 255

        arm_bowl = np.zeros((h, w, 4), dtype=np.uint8)
        arm_bowl[105:155, 65:135, :3] = bowl_col
        arm_bowl[105:155, 65:135, 3] = 255

        # Remove pixels of apron where arm_bowl covers it (as layerorder does)
        apron[105:155, 95:135, 3] = 0

        tree = {
            "schema": "artpipe.parttree/1", "width": w, "height": h,
            "parts": [
                {"name": "wall", "role": "scene"},
                {"name": "apron", "role": "clothing"},
                {"name": "cuff", "role": "clothing"},
                {"name": "arm_bowl", "role": "object", "parent": "cuff",
                 "joint": {"x": 80.0, "y": 105.0, "half": 16.0},
                 "motion": {"kind": "turn", "range": [-18.0, 18.0]}},
            ],
        }
        ls = layerset.LayerSet(w, h, tree=tree)
        ls.add("wall", wall, role="background", z=0.0)
        ls.add("apron", apron, role="element", z=1.0)
        ls.add("cuff", cuff, role="element", z=2.0)
        ls.add("arm_bowl", arm_bowl, role="element", z=3.0)
        src = ls.composite()[..., :3]

        # Whole-subject ground plate: ONLY wall everywhere (erases apron too!)
        ground_plate = np.full((h, w, 3), wall_col, dtype=np.uint8)
        # Part-only plate: bowl removed, apron intact!
        apron_plate = np.full((h, w, 3), wall_col, dtype=np.uint8)
        apron_plate[70:200, 95:190] = apron_col
        apron_plate[60:105, 55:100] = cuff_col

        out, rep = joint_under.run_joint(
            ls, tree, "arm_bowl", source_rgb=src, parent_name="cuff", cover_name="cuff",
            behind_rgb=ground_plate, behind_part_rgbs={"apron": apron_plate},
            joint_kind="cover",
        )
        # Apron behind bowl (y=130, x=115) MUST be indigo apron colour, NOT beige wall colour!
        self.assertEqual(int(out.get("apron").alpha[130, 115]), 255)
        self.assertLess(np.abs(out.get("apron").rgba[130, 115, :3].astype(int) - apron_col.astype(int)).max(), 6)
        # Wall outside apron behind arm (y=130, x=75) MUST be wall colour!
        self.assertEqual(int(out.get("wall").alpha[130, 75]), 255)
        self.assertLess(np.abs(out.get("wall").rgba[130, 75, :3].astype(int) - wall_col.astype(int)).max(), 6)
        self.assertIn("apron", rep["rest_updated"])
        self.assertLessEqual(layer_cleanup.rest_error(out, src)["max"], 1)
        self.assertEqual(out.validate(), [])

    def test_contact_seam_gap_and_stationary_cover_protrusion_clip(self):
        """A 1-px unowned seam crack between moving limb and stationary cover is bridged on BOTH sides,
        and a wide hidden cutout is clipped across [lo, hi] so zero crumbs poke out the cover side wall."""
        h, w = 220, 220
        bg_col = np.array([170, 200, 230], dtype=np.uint8)
        sleeve_col = np.array([215, 165, 55], dtype=np.uint8)
        glove_col = np.array([50, 55, 65], dtype=np.uint8)
        ink_col = np.array([20, 20, 24], dtype=np.uint8)

        bg = np.zeros((h, w, 4), dtype=np.uint8)
        bg[..., :3] = bg_col
        bg[..., 3] = 255
        # Remainder holds a 1-px black ink line at y=100 right between sleeve (y<100) and glove (y>100)
        rem = np.zeros((h, w, 4), dtype=np.uint8)
        rem[100, 92:128, :3] = ink_col
        rem[100, 92:128, 3] = 255

        sleeve = np.zeros((h, w, 4), dtype=np.uint8)
        sleeve[45:100, 88:132, :3] = sleeve_col
        sleeve[45:100, 88:132, 3] = 255

        glove = np.zeros((h, w, 4), dtype=np.uint8)
        glove[101:165, 92:128, :3] = glove_col
        glove[101:165, 92:128, 3] = 255

        tree = {
            "schema": "artpipe.parttree/1", "width": w, "height": h,
            "parts": [
                {"name": "bg", "role": "scene"},
                {"name": "rem", "role": "character"},
                {"name": "glove", "role": "object", "parent": "sleeve",
                 "joint": {"x": 110.0, "y": 100.0, "half": 18.0},
                 "motion": {"kind": "turn", "range": [-20.0, 20.0]}},
                {"name": "sleeve", "role": "clothing"},
            ],
        }
        ls = layerset.LayerSet(w, h, tree=tree)
        ls.add("bg", bg, role="background", z=0.0)
        ls.add("rem", rem, role="element", z=1.0)
        ls.add("glove", glove, role="element", z=2.0)
        ls.add("sleeve", sleeve, role="element", z=3.0)
        src = ls.composite()[..., :3]

        # Cover-removed draft with intentionally over-wide cutout extending out into sleeve side walls
        draft = np.full((h, w, 3), bg_col, dtype=np.uint8)
        draft[50:165, 88:132] = glove_col
        cut_a = np.zeros((h, w), dtype=np.uint8)
        cut_a[50:165, 88:132] = 255

        out, rep = joint_under.apply_cover_candidate(
            ls, tree, "glove", draft_rgb=draft, cutout_alpha=cut_a, source_rgb=src, parent_name="sleeve",
        )
        # 1. Exact rest <= 1/255
        self.assertLessEqual(layer_cleanup.rest_error(out, src)["max"], 1)
        # 2. The 1-px seam crack at y=100 is bridged solidly on BOTH sleeve (top) and glove (underneath)!
        self.assertEqual(int(out.get("sleeve").alpha[100, 110]), 255)
        self.assertEqual(int(out.get("glove").alpha[100, 110]), 255)
        # 3. No hidden stump pixel pokes out past the sleeve's outer wall at +20 deg!
        pose_p20 = joint_under.render_pose(out, tree, {"glove": 20.0}, names={"glove", "sleeve"})
        # Upper-right outside sleeve (y=60..85, x=134..150) must remain completely transparent!
        self.assertEqual(int((pose_p20[60:85, 134:150, 3] >= 128).sum()), 0)

    def test_rest_updated_lists_every_layer_touched_and_preserves_untouched_in_layerwork(self):
        """A layer whose made mask had exposed pixels is not silently mutated without being listed in rest_updated."""
        import layer_work as lw

        h, w = 160, 160
        bg_col = np.array([200, 200, 190], dtype=np.uint8)
        shirt_col = np.array([30, 50, 110], dtype=np.uint8)
        cuff_col = np.array([180, 185, 190], dtype=np.uint8)
        arm_col = np.array([210, 165, 135], dtype=np.uint8)

        bg = np.full((h, w, 4), [*bg_col, 255], dtype=np.uint8)
        shirt = np.zeros((h, w, 4), dtype=np.uint8)
        shirt[40:150, 75:140] = [*shirt_col, 255]
        cuff = np.zeros((h, w, 4), dtype=np.uint8)
        cuff[45:75, 45:80] = [*cuff_col, 255]
        arm = np.zeros((h, w, 4), dtype=np.uint8)
        arm[75:125, 50:80] = [*arm_col, 255]

        tree = {
            "schema": "artpipe.parttree/1", "width": w, "height": h,
            "parts": [
                {"name": "bg", "role": "scene"},
                {"name": "shirt", "role": "clothing"},
                {"name": "cuff", "role": "clothing"},
                {"name": "arm", "role": "object"},
            ],
        }
        ls = layerset.LayerSet(w, h, tree=tree)
        ls.add("bg", bg, role="background", z=0.0)
        shirt_la = ls.add("shirt", shirt, role="element", z=1.0)
        # Pre-seed an exposed `made` pixel on unrelated `shirt` to test `_only_hidden` guard!
        shirt_la.made = np.zeros((h, w), dtype=np.uint8)
        shirt_la.made[50:55, 120:125] = 1
        shirt_la.completed = shirt_la.made > 0
        shirt_la.ways = [{"way": "fill_behind", "seed": 1}]
        ls.add("cuff", cuff, role="element", z=2.0)
        ls.add("arm", arm, role="element", z=3.0)
        pic = ls.composite()

        # Must succeed cleanly through `layer_work.run` (never raising Refused("shirt changed..."))!
        with tempfile.TemporaryDirectory() as tmp:
            out, rep = lw.run(
                ls, pic, "under", "arm",
                parent="cuff", cover="cuff", about=[65, 75, 14], range_deg=[-15, 15],
                joint_kind="divided", dest=Path(tmp),
            )
            self.assertTrue(rep["rest"]["ok"])
            np.testing.assert_array_equal(out.get("shirt").rgba, shirt)

    def test_one_paired_call_names_along_parts_and_saves_all_drafts(self):
        """Rule 1: `along`/held pieces are named together, kept drafts rank last on the sheet,
        and when all drafts keep part of the moving piece, the follow-up runs ON the best draft naming only the remainder."""
        from PIL import Image
        from unittest.mock import patch

        h, w = 180, 180
        wall_col = np.array([210, 200, 185], dtype=np.uint8)
        arm_col = np.array([195, 130, 95], dtype=np.uint8)
        bowl_col = np.array([45, 85, 145], dtype=np.uint8)
        sleeve_col = np.array([165, 175, 190], dtype=np.uint8)

        wall = np.full((h, w, 4), [*wall_col, 255], dtype=np.uint8)
        sleeve = np.zeros((h, w, 4), dtype=np.uint8)
        sleeve[40:80, 30:75] = [*sleeve_col, 255]
        arm = np.zeros((h, w, 4), dtype=np.uint8)
        arm[80:115, 45:105] = [*arm_col, 255]
        bowl = np.zeros((h, w, 4), dtype=np.uint8)
        bowl[75:125, 105:155] = [*bowl_col, 255]

        tree = {
            "schema": "artpipe.parttree/1", "width": w, "height": h,
            "parts": [
                {"name": "wall", "role": "scene"},
                {"name": "sleeve", "role": "clothing", "parent": "figure"},
                {"name": "forearm", "role": "part", "parent": "sleeve",
                 "joint": {"x": 55.0, "y": 80.0, "half": 16.0},
                 "motion": {"kind": "turn", "range": [-16.0, 16.0]}},
                {"name": "bowl", "role": "object", "parent": "forearm"},
            ],
        }
        ls = layerset.LayerSet(w, h, tree=tree)
        ls.add("wall", wall, role="background", z=0.0)
        ls.add("sleeve", sleeve, role="element", z=1.0)
        ls.add("forearm", arm, role="element", z=2.0)
        ls.add("bowl", bowl, role="element", z=3.0)
        src = ls.composite()[..., :3]

        # Draft 1 kept ALL of arm + bowl (100% kept); draft 2 removed forearm but kept bowl (~55% kept).
        kept_all = src.copy()
        kept_bowl_only = src.copy()
        kept_bowl_only[80:115, 45:105] = wall_col  # forearm gone, bowl remains!
        calls = []

        def fake_fill_behind(picture, thing_mask, thing_name, **kwargs):
            calls.append((thing_name, kwargs["show_target"]))
            return {"candidates": [
                {"id": "whole_1", "way": "words", "image": kept_all},
                {"id": "tight_2", "way": "hole", "image": kept_bowl_only},
            ]}

        with tempfile.TemporaryDirectory() as tmp, \
             patch("layer_fill_shared.fill_behind", side_effect=fake_fill_behind):
            dest = Path(tmp)
            out, rep = joint_under.run_joint(
                ls, tree, "forearm", source_rgb=src, parent_name="sleeve",
                along_names=("bowl",), behind_say="plain studio wall",
                joint_kind="divided", runner=lambda s, sd: ({}, {}), dest=dest, stop_at="drafts",
            )
            self.assertEqual(len(calls), 1)
            thing, mode = calls[0]
            self.assertIn("bowl", thing.casefold())
            self.assertIn("forearm", thing.casefold())
            self.assertEqual(mode, "both")
            idx = json.loads((dest / "candidates" / "index.json").read_text())["behind"]
            self.assertEqual({c["way"] for c in idx}, {"words", "hole"})
            self.assertTrue((dest / "candidates" / "behind_sheet.png").is_file())
            self.assertEqual(rep["behind"]["status"], "choose")
            self.assertLessEqual(layer_cleanup.rest_error(out, ls)["max"], 1)

    def test_scale_and_mirror_invariance_cover_and_divided(self):
        """Rule 2: 50%, 200%, and horizontally mirrored inputs yield the same joint kind and clean results."""
        from PIL import Image

        def _scale_ls(ls, scale):
            nw, nh = int(round(ls.width * scale)), int(round(ls.height * scale))
            out = layerset.LayerSet(nw, nh, tree=copy.deepcopy(ls.tree))
            for la in ls.ordered():
                r = np.asarray(Image.fromarray(la.rgba, "RGBA").resize((nw, nh), Image.Resampling.NEAREST), np.uint8)
                out.add(la.name, r, id=la.id, z=la.z, role=la.role, blend=la.blend)
            return out

        def _mirror_ls(ls):
            out = layerset.LayerSet(ls.width, ls.height, tree=copy.deepcopy(ls.tree))
            for la in ls.ordered():
                out.add(la.name, np.ascontiguousarray(la.rgba[:, ::-1, :]), id=la.id, z=la.z, role=la.role, blend=la.blend)
            return out

        ls_c, tr_c, src_c, draft_c, limb_c = _make_cover_joint(("p0", "p1"), front=False)
        bg = np.full((ls_c.height, ls_c.width, 4), (128, 128, 128, 255), np.uint8)
        ls_c.add("bg", bg, z=-1.0, role="background")
        tr_c["parts"].insert(0, {"name": "bg", "role": "scene"})
        for mode, scale in (("50%", 0.5), ("100%", 1.0), ("200%", 2.0), ("mirror", 1.0)):
            if mode == "mirror":
                ls_m = _mirror_ls(ls_c)
                src_m = np.ascontiguousarray(src_c[:, ::-1, :])
                dr_m = np.ascontiguousarray(draft_c[:, ::-1, :])
                cut_m = np.ascontiguousarray((limb_c.astype(np.uint8) * 255)[:, ::-1])
                ab = [ls_c.width - 1 - 110.0, 115.0, 20.0]
            else:
                ls_m = _scale_ls(ls_c, scale)
                nw, nh = ls_m.width, ls_m.height
                src_m = np.asarray(Image.fromarray(src_c).resize((nw, nh), Image.Resampling.BILINEAR), np.uint8)
                dr_m = np.asarray(Image.fromarray(draft_c).resize((nw, nh), Image.Resampling.BILINEAR), np.uint8)
                cut_m = np.asarray(Image.fromarray(limb_c.astype(np.uint8) * 255).resize((nw, nh), Image.Resampling.BILINEAR), np.uint8)
                ab = [110.0 * scale, 115.0 * scale, 20.0 * scale]
            tr_m = copy.deepcopy(tr_c)
            tr_m["width"], tr_m["height"] = ls_m.width, ls_m.height
            tr_m["parts"][1]["joint"] = {"x": ab[0], "y": ab[1], "half": ab[2], "by": "test"}
            self.assertEqual(joint_under.classify_joint_kind(ls_m, tr_m, "p1")["kind"], "cover", mode)
            out, rep = joint_under.run_joint(
                ls_m, tr_m, "p1", source_rgb=src_m, draft_rgb=dr_m, cutout_alpha=cut_m, about=ab, range_deg=[-20, 20]
            )
            self.assertEqual(rep["shape"]["joint_kind"], "cover", mode)
            self.assertLessEqual(layer_cleanup.rest_error(out, ls_m)["max"], 1, mode)
            self.assertEqual(rep["audit"]["worst_gap_px"], 0, mode)

        # Also verify zero-range divided joint adds 0 hidden cap pixels
        ls_d, tr_d = _make_divided_joint(("q0", "q1"))
        out0, rep0 = joint_under.run_joint(ls_d, tr_d, "q1", range_deg=[0, 0])
        self.assertEqual(rep0["apply"]["back_source_px"], 0)
        np.testing.assert_array_equal(out0.get("q1").rgba, ls_d.get("q1").rgba)

    def test_the_ground_beside_a_hidden_rim_is_no_seam(self):
        """A limb already painted beneath its cover up to the cover's outline: no ground goes to either layer there."""
        h, w = 200, 200
        ground = np.full((h, w, 4), (30, 60, 170, 255), np.uint8)
        limb, cover = np.zeros((h, w, 4), np.uint8), np.zeros((h, w, 4), np.uint8)
        limb[90:190, 80:120] = (220, 220, 220, 255)
        limb[59:90, 49:151] = (150, 30, 30, 255)            # what an earlier step painted, a thread wider than the cover
        cover[60:90, 50:150] = (200, 30, 30, 255)
        cover[30:60, 70:130] = (240, 220, 90, 255)
        ls = layerset.LayerSet(w, h, tree={"schema": "artpipe.parttree/1", "width": w, "height": h, "parts": [
            {"name": "ground", "role": "scene"}, {"name": "limb", "role": "object"}, {"name": "cover", "role": "object", "parent": "limb"}]})
        for name, rgba in (("ground", ground), ("limb", limb), ("cover", cover)):
            ls.add(name, rgba, role="background" if name == "ground" else "element")
        draft = ground[..., :3].copy()
        draft[60:190, 80:120] = (220, 220, 220)
        alpha = np.zeros((h, w), np.uint8)
        alpha[60:190, 80:120] = 255
        out, _ = joint_under.run_joint(ls, ls.tree, "cover", source_rgb=ls.composite()[..., :3], parent_name="limb", cover_name="cover",
                                       about=[100.0, 90.0, 20.0], range_deg=[-12.0, 12.0], joint_kind="cover", draft_rgb=draft, cutout_alpha=alpha)
        far = np.ones((h, w), bool)
        far[84:96, 74:126] = False                          # the place where the limb is seen beside its cover
        for name in ("limb", "cover"):
            la = out.get(name)
            blue = (la.alpha > 0) & (la.rgba[..., 2].astype(int) > la.rgba[..., 0].astype(int) + 60) & far
            self.assertEqual(int(blue.sum()), 0, name)

    def test_subject_tree_scope_protects_unrelated_and_asks_about_unknown_layers(self):
        """Rule 3: Only same-subject (via virtual tree root) or caller-named layers are touched;
        unrelated layers in the sweep stay untouched & un-reordered, and unknown standalone layers add a question."""
        h, w = 200, 200
        wall_col = np.array([210, 205, 195], dtype=np.uint8)
        apron_col = np.array([40, 70, 130], dtype=np.uint8)
        plant_col = np.array([50, 140, 65], dtype=np.uint8)
        mystery_col = np.array([175, 120, 50], dtype=np.uint8)
        arm_col = np.array([205, 155, 125], dtype=np.uint8)
        sleeve_col = np.array([180, 185, 195], dtype=np.uint8)

        wall = np.full((h, w, 4), [*wall_col, 255], dtype=np.uint8)
        # Same-subject layer (`parent="hero"`) overlapping arm
        apron = np.zeros((h, w, 4), dtype=np.uint8)
        apron[85:180, 60:110] = [*apron_col, 255]
        # Unrelated layer from a DIFFERENT subject (`parent="pot"`) right in the arm's sweep!
        plant = np.zeros((h, w, 4), dtype=np.uint8)
        plant[90:155, 110:155] = [*plant_col, 255]
        # Standalone layer with NO parent/children (`tree` does not say who owns it) right in the arm's sweep!
        mystery = np.zeros((h, w, 4), dtype=np.uint8)
        mystery[115:165, 85:130] = [*mystery_col, 255]
        sleeve = np.zeros((h, w, 4), dtype=np.uint8)
        sleeve[45:85, 75:115] = [*sleeve_col, 255]
        arm = np.zeros((h, w, 4), dtype=np.uint8)
        arm[85:135, 80:140] = [*arm_col, 255]

        # Cut out pixels under arm so layers match layerorder
        for arr in (apron, plant, mystery):
            arr[85:135, 80:140, 3] = 0

        tree = {
            "schema": "artpipe.parttree/1", "width": w, "height": h,
            "parts": [
                {"name": "wall", "role": "scene"},
                {"name": "apron", "role": "clothing", "parent": "hero"},
                {"name": "plant", "role": "object", "parent": "pot"},
                {"name": "mystery", "role": "object"},
                {"name": "sleeve", "role": "clothing", "parent": "pot"},
                {"name": "arm", "role": "part", "parent": "hero",
                 "joint": {"x": 95.0, "y": 85.0, "half": 18.0},
                 "motion": {"kind": "turn", "range": [-18.0, 18.0]}},
            ],
        }
        ls = layerset.LayerSet(w, h, tree=tree)
        ls.add("wall", wall, role="background", z=0.0)
        ls.add("apron", apron, role="element", z=1.0)
        ls.add("plant", plant, role="element", z=2.0)
        ls.add("mystery", mystery, role="element", z=3.0)
        ls.add("sleeve", sleeve, role="element", z=4.0)
        ls.add("arm", arm, role="element", z=5.0)
        src = ls.composite()[..., :3]

        # Plate removes arm and reveals wall/apron/plant/mystery underneath
        plate = np.full((h, w, 3), wall_col, dtype=np.uint8)
        plate[85:180, 60:110] = apron_col
        plate[90:155, 110:155] = plant_col
        plate[115:165, 85:130] = mystery_col
        plate[45:85, 75:115] = sleeve_col

        out, rep = joint_under.run_joint(
            ls, tree, "arm", source_rgb=src, parent_name="sleeve",
            behind_rgb=plate, joint_kind="divided",
        )
        # Same-subject `apron` IS in covered_subject_layers; `plant` & `mystery` are NOT!
        self.assertIn("apron", rep["part_behind"]["covered_subject_layers"])
        self.assertNotIn("plant", rep["part_behind"]["covered_subject_layers"])
        self.assertNotIn("mystery", rep["part_behind"]["covered_subject_layers"])
        # Unknown standalone `mystery` produces a caller question; unrelated `plant` does not!
        self.assertIn("mystery", rep["part_behind"]["unknown_subject_layers"])
        same, unknown, other = joint_under._subject_membership(None, ls, "arm", "sleeve")
        self.assertEqual(same, {"arm", "sleeve"})
        self.assertEqual(unknown, {"apron", "plant", "mystery"})
        self.assertFalse(other)
        self.assertTrue(any("mystery" in q for q in rep["part_behind"]["questions"]))
        # Both `plant` and `mystery` are 100% byte-for-byte untouched and keep their exact z order!
        np.testing.assert_array_equal(out.get("plant").rgba, plant)
        np.testing.assert_array_equal(out.get("mystery").rgba, mystery)
        self.assertEqual([la.name for la in out.ordered() if la.name in ls.names()],
                         [la.name for la in ls.ordered()])
        self.assertTrue(all(out.rest_patch_carrier(out.get(name)) in {"sleeve", "arm", "apron"}
                            for name in out.names() - ls.names()))
        self.assertLessEqual(layer_cleanup.rest_error(out, ls)["max"], 1)



class LiftedLimbTests(unittest.TestCase):
    """What a limb takes along, and where the picture without it counts."""

    def _drawing(self):
        yy, xx = np.mgrid[:240, :240]
        plate = np.full((240, 240, 4), 255, np.uint8)
        plate[..., :3] = (180, 200, 220)
        source = plate.copy()
        near = np.abs(xx - 120)
        long = (yy > 40) & (yy < 200)
        source[(near <= 23) & long, :3] = (20, 15, 15)         # the line
        source[(near <= 20) & long, :3] = (190, 60, 50)
        limb = np.zeros_like(source)
        held = (near <= 21) & long                              # a cutout that ends in the middle of it
        limb[held] = source[held]
        return source, plate, limb

    def test_drawn_line_goes_with_the_limb(self):
        source, plate, limb = self._drawing()
        free, body = np.ones((240, 240), bool), np.zeros((240, 240), bool)
        got = joint_under.with_line(limb, source, plate, body, free)
        self.assertGreaterEqual(int(got[100, [97, 98, 142, 143], 3].min()), 200)
        self.assertEqual(int(got[100, [90, 150], 3].max()), 0)
        part = got[..., 3:] / 255
        laid = np.rint(got[..., :3]*part + plate[..., :3]*(1 - part))
        self.assertLessEqual(int(np.abs(laid[50:190] - source[50:190, :, :3]).max()), 1)

    def test_lighter_ground_and_photo_stay(self):
        source, plate, limb = self._drawing()
        free, body = np.ones((240, 240), bool), np.zeros((240, 240), bool)
        halo = source.copy()
        halo[(source == plate).all(axis=2) & ndimage.binary_dilation(limb[..., 3] > 0, iterations=4), :3] = (215, 235, 250)
        got = joint_under.with_line(limb, halo, plate, body, free)
        self.assertEqual(int(got[100, [95, 145], 3].max()), 0)
        grain = np.random.default_rng(3).integers(-15, 16, source[..., :3].shape)
        rough = source.copy()
        rough[..., :3] = np.clip(rough[..., :3] + grain, 0, 255)                       # paper with a grain: the line all round tells the drawing
        self.assertGreaterEqual(int(np.median(joint_under.with_line(limb, rough, plate, body, free)[60:180, 142, 3])), 200)
        xx = np.mgrid[:240, :240][1]
        photo = plate.copy()
        lit = np.where(limb[..., 3] > 0, 1, np.clip((26 - np.abs(xx - 120))/8, 0, 1)*(xx < 120))[..., None]*(np.mgrid[:240, :240][0] > 40)[..., None]
        photo[..., :3] = np.clip(photo[..., :3]*(1 - .3*lit) + grain, 0, 255)          # a soft shade on one side is no line
        photo[limb[..., 3] > 0, :3] = np.clip(np.array((190, 60, 50)) + grain[limb[..., 3] > 0], 0, 255)
        kept = limb.copy()
        kept[..., :3] = np.where(limb[..., 3:] > 0, photo[..., :3], 0)
        self.assertIs(joint_under.with_line(kept, photo, plate, body, free), kept)

    def test_soft_edge_of_the_body_beneath_the_limb_does_not_shine_through(self):
        source = np.full((240, 240, 4), 255, np.uint8)
        source[..., :3] = (60, 90, 150)
        limb, everywhere = np.zeros_like(source), np.ones((240, 240), bool)
        source[:, 120:, :3] = (190, 60, 50)
        limb[:, 120:] = source[:, 120:]
        plate = source.copy()
        plate[:, 121:, :3], plate[:, 123:, :3] = (170, 190, 220), (240, 240, 230)          # the drawn body ends beneath the limb, half ground
        alpha = np.where(np.arange(240) < 121, 255, np.where(np.arange(240) < 123, 160, 0))*np.ones((240, 1), int)
        piece = joint_under.seam_beneath(limb, source, plate, alpha >= 128, everywhere, everywhere, firm=alpha == 255)
        np.testing.assert_array_equal(piece[:, 121:124], np.broadcast_to((60, 90, 150, 255), (240, 3, 4)))

    def test_cloth_led_on_in_the_armpit_never_stands_out(self):
        import layerset

        cloth, red = (60, 90, 150), (190, 60, 50)
        yy, xx = np.mgrid[:300, :300]
        body = (xx >= 140) & (xx < 240) & (yy >= 40)
        body &= ~((xx < 146) & (yy >= 96))                          # the cut of the armhole ends in a step
        limb, plate = np.zeros((300, 300, 4), np.uint8), np.full((300, 300, 4), 255, np.uint8)
        plate[..., :3] = np.where(body[..., None], cloth, (230, 220, 200))
        line = [[118, 70], [118, 100]]
        limb[(xx >= 90) & (xx < 146) & (yy >= 44) & (yy < 260) & ~body] = (*red, 255)
        self.assertFalse(joint_under.led_beneath(limb, plate, body, line)[..., 3].any())       # it lies along the body far past the bend: no corner to close
        limb[xx >= 146 - np.maximum(0, yy - 104)] = 0                                          # here the two part, so there is an armpit
        piece = joint_under.led_beneath(limb, plate, body, line)
        led = piece[..., 3] > 0
        self.assertGreater(int(led.sum()), 20)
        np.testing.assert_array_equal(np.unique(piece[led], axis=0), [[*cloth, 255]])     # the body's cloth, never the arm's paint
        self.assertTrue((limb[led, 3] == 255).all())
        small = layerset.LayerSet(300, 300)
        small.add("limb", limb, id="L1", role="element")
        import layer_tree
        tree = dict(schema=layer_tree.SCHEMA, width=300, height=300, parts=[dict(name="limb", id="L1", role="object", parent=None, joint=dict(x=118, y=70, by="caller"),
                                                                              motion=dict(kind="bend", range=[-40, 40], line=line))])
        ball = joint_under.cv2.getStructuringElement(joint_under.cv2.MORPH_ELLIPSE, (9, 9)) > 0
        for angle in (-15, -11, -6, 6, 11, 15):
            seen = joint_under.render_pose(small, tree, {"limb": angle})[..., 3] >= 128
            free = np.pad(led & ~seen & ~body, 20)
            closed = joint_under.ndimage.binary_closing(np.pad(seen | body, 20), ball)
            self.assertLessEqual(int((free & ~closed).sum()), 3, angle)

    def test_line_between_fingers_leaves_with_the_hand(self):
        cloth, skin, dark = (150, 110, 80), (230, 180, 150), (30, 20, 20)
        plate = np.full((240, 240, 4), 255, np.uint8)
        plate[..., :3] = cloth
        source = plate.copy()
        source[100:140, 60:160, :3], source[117:122, 100:160, :3], source[100:140, 175:180, :3] = skin, dark, dark     # a line between two fingers, a seam beside them
        limb = np.where((source[..., :3] == skin).all(axis=2)[..., None], source, 0).astype(np.uint8)
        everywhere, nowhere = np.ones((240, 240), bool), np.zeros((240, 240), bool)
        got = joint_under.between_fingers(limb, source, plate, everywhere, nowhere)
        np.testing.assert_array_equal(got[117:122, 100:150], source[117:122, 100:150])
        self.assertEqual(int(got[:, 165:, 3].max()), 0)
        for kept in (joint_under.between_fingers(limb, source, plate, nowhere, nowhere),         # ground shows between them
                     joint_under.between_fingers(limb, source, plate, everywhere, everywhere),   # it is the armhole
                     joint_under.between_fingers(limb, source, source, everywhere, nowhere)):    # the draft shows it too, so it is drawn on the cloth
            np.testing.assert_array_equal(kept, limb)

    def test_front_layer_holds_no_paint_over_the_seen_arm(self):
        import layerset
        ground = np.full((60, 60, 4), 255, np.uint8)
        body, vest, arm, limb = np.zeros_like(ground), np.zeros_like(ground), np.zeros((60, 60), bool), np.zeros_like(ground)
        body[10:50, 20:50] = (60, 90, 150, 255)
        vest[10:40, 15:50] = (90, 30, 30, 255)
        arm[20:55, 10:25] = True
        limb[arm] = (200, 160, 60, 255)
        behind = layerset.LayerSet(60, 60)
        behind.add("ground", ground, role="background")
        behind.add("body", body)
        behind.add("vest", vest)
        plate = behind.composite()
        source = np.where(limb[..., 3:] > 0, limb, plate)
        for parent in ("body", "vest"):
            out = joint_under.kept_in_front(plate, behind, "vest", parent, limb, source)
            self.assertFalse((out.get("vest").alpha[arm] > 0).any())
            np.testing.assert_array_equal(out.composite(), plate)

    def test_joint_is_looked_for_on_the_limb_not_in_a_broad_body(self):
        yy, xx = np.mgrid[:300, :300]
        limb = (xx >= 60) & (xx < 100) & (yy >= 60) & (yy < 220)
        body = (xx >= 100) & (xx < 280) & (yy >= 30)
        joint = joint_under.turning_point(limb, [96, 85], body)
        self.assertLess(joint["middle"][0], 105)
        self.assertGreater(joint["way"][1], .9)

    def test_pivot_beside_the_limb_still_finds_the_joint(self):
        yy, xx = np.mgrid[:400, :300]
        limb, body = (xx >= 60) & (xx < 100) & (yy >= 60) & (yy < 340), (xx >= 100) & (xx < 220) & (yy >= 50)
        for pivot in ([99, 90], [104, 90], [118, 90]):
            with self.subTest(pivot=pivot):
                joint = joint_under.turning_point(limb, pivot, body)
                self.assertTrue(60 <= joint["middle"][0] < 100 and joint["way"][1] > .8)
        self.assertIsNone(joint_under.turning_point(np.zeros_like(limb), [80, 90], body))

    def test_joint_is_looked_for_no_further_off_than_the_limb_is_wide(self):
        limb, body = np.zeros((200, 200), bool), np.zeros((200, 200), bool)
        limb[42:48, 74:130] = limb[29:69, 53:76] = body[20:175, 125:190] = True          # a narrow shoulder, and a broad hand far from it
        for pivot in ([127, 45], [127, 57]):
            with self.subTest(pivot=pivot):
                self.assertIsNone(joint_under.turning_point(limb, pivot, body))
        yy, xx = np.mgrid[:400, :300]
        limb, body = (xx >= 60) & (xx < 100) & (yy >= 60) & (yy < 340), (xx >= 100) & (xx < 220) & (yy >= 50)
        near, far = (joint_under.turning_point(limb, pivot, body) for pivot in ([99, 90], [190, 90]))
        self.assertLessEqual(near["off"], near["width"])
        self.assertGreater(far["off"], far["width"])

    def test_a_thing_apart_from_the_limb_is_no_hand(self):
        yy, xx = np.mgrid[:500, :300]
        limb, thing = (xx >= 180) & (xx < 240) & (yy >= 100) & (yy < 400), (xx >= 40) & (xx < 115) & (yy >= 120) & (yy < 240)
        line = [[210, 200], [210, 290]]
        own, beyond = joint_under.back_beside(limb | thing, line)
        self.assertTrue(beyond is None and own[thing].all())
        own, beyond = joint_under.back_beside(limb | thing | (xx >= 105) & (xx < 190) & (yy == 210), line)      # a wrist of one pixel
        self.assertTrue(beyond is not None and not own[thing].any())

    def test_a_line_that_the_draft_has_elsewhere_is_marked(self):
        limbs, place, body = (np.zeros((400, 400), bool) for _ in range(3))
        limbs[50:350, 60:100] = place[100:300, 100:130] = body[40:360, 100:300] = True
        cloth = np.full((400, 400, 4), (150, 90, 140, 255), np.uint8)
        shaded = cloth.copy()
        shaded[place, :3] = (125, 72, 116)
        def seam(image, x, y):
            out = image.copy()
            if x:
                out[60:340, x:x+3, :3] = 20
            if y:
                out[y:y+3, 100:300, :3] = 20
            return out
        for name, there, draft, breaks in (("plain cloth", (0, 0), (0, 0), False), ("the same seam across", (0, 200), (0, 200), False), ("the same seam along", (115, 0), (115, 0), False),
                                           ("a step in it", (0, 200), (0, 206), True), ("none in the draft", (115, 0), (0, 0), True), ("beside the join", (128, 0), (126, 0), True)):
            with self.subTest(name):
                got = joint_under.lines_cut(seam(shaded, *there), seam(cloth, *draft), place, limbs, body)
                self.assertEqual(bool(got.any()), breaks)
                self.assertFalse((got & ~place).any())

    def test_hand_behind_a_thin_wrist_turns_with_the_forearm(self):
        yy, xx = np.mgrid[:500, :300]
        limb = (xx >= 180) & (xx < 240) & (yy >= 100) & (yy < 400) | (xx >= 80) & (xx < 240) & (yy >= 350) & (yy < 400) | (xx >= 80) & (xx < 120) & (yy >= 260) & (yy < 400)
        fist = (xx >= 40) & (xx < 115) & (yy >= 120) & (yy < 240)
        limb |= fist | (xx >= 99) & (xx < 101) & (yy >= 230) & (yy < 270)             # a wrist of two pixels
        own, beyond = joint_under.back_beside(limb, [[210, 200], [210, 290]])
        self.assertIsNotNone(beyond)
        self.assertFalse((own & fist).any())
        self.assertLess(min(y for _, y in beyond), 200)

    def test_hand_that_comes_back_beside_the_shoulder_turns_whole(self):
        import layer_motion

        limb = np.zeros((300, 300), bool)
        limb[40:200, 40:70] = limb[180:200, 40:200] = limb[60:200, 180:200] = True      # down, across and up again
        limb[62, 74] = True                                                            # a crumb is no hand
        line = [[55, 60], [55, 84]]
        own, beyond = joint_under.back_beside(limb, line)
        self.assertTrue(own[60, 55] and own[62, 74] and not own[70, 190])
        self.assertGreater(beyond[-1][0], 170)                    # its middle runs on into the hand
        row = {"motion": {"kind": "bend", "range": [-40, 40], "line": line, "beyond": beyond}}
        rest = np.array([[185, 65], [195, 90], [185, 150]], float)
        got = layer_motion._bend_points(row, 15, rest)
        for p, q in ((0, 1), (1, 2)):
            self.assertAlmostEqual(np.linalg.norm(got[p] - got[q]), np.linalg.norm(rest[p] - rest[q]), places=4)
        self.assertGreater(np.linalg.norm(got[0] - rest[0]), 20)
        limb[60:200, 180:200] = False
        self.assertIsNone(joint_under.back_beside(limb, line)[1])

    def test_box_edge_moves_to_where_the_two_agree(self):
        source = np.full((200, 200, 4), 255, np.uint8)
        source[..., :3] = 150
        plate = source.copy()
        plate[60:140, 60:140, :3] = 90
        box, held = np.zeros((200, 200), bool), np.zeros((200, 200), bool)
        box[50:150, 50:150] = held[90:110, 90:110] = True
        shape, share = joint_under.cut_to_agreement(source, plate, box, held)
        self.assertTrue(shape[62:138, 62:80].all())
        edge = shape & ~ndimage.binary_erosion(shape | held)
        self.assertTrue((source[edge] == plate[edge]).all())
        far = plate.copy()
        far[..., :3] = 90                                       # they agree nowhere, so it fades
        shape, share = joint_under.cut_to_agreement(source, far, box, held)
        self.assertLess(float(share[shape & ~ndimage.binary_erosion(shape | held)].max()), .8)

    def test_tone_under_the_limb_follows_the_picture(self):
        source = np.full((200, 200, 4), 255, np.uint8)
        source[..., :3] = (120, 130, 140)
        plate = source.copy()
        plate[..., :3] += 5
        taken = np.zeros((200, 200), bool)
        taken[60:140, 80:120] = True
        got = joint_under.levelled(source, plate, taken)
        self.assertLessEqual(int(np.abs(got[taken][:, :3].astype(int) - (120, 130, 140)).max()), 1)

    def test_ground_between_fingers_is_found_by_its_colour(self):
        import layer_matte

        picture = np.full((400, 400, 3), (40, 50, 110), np.uint8)
        mask = np.zeros((400, 400), bool)
        mask[100:300, 150:250] = True
        picture[mask] = (230, 180, 150)
        picture[104:114, 190:196] = (40, 50, 110)               # ground
        picture[200:206, 190:210] = (90, 30, 30)                # a mark of its own that the ground has not
        got = layer_matte.like_outside(picture, mask)
        self.assertTrue(got[106:112, 191:195].all())
        self.assertFalse(got[190:230].any())
        noisy = np.clip(picture + np.random.default_rng(1).integers(-15, 16, picture.shape), 0, 255).astype(np.uint8)
        self.assertFalse(layer_matte.like_outside(noisy, mask).any())


if __name__ == "__main__":
    unittest.main()
