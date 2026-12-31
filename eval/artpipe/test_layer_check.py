"""layer_move and layer_check on a small exact picture: true layers stay quiet, each planted fault is found, motion is right."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1] / "tools/artpipe"), str(HERE), str(HERE / "blocks/layertruth")]
import layer_check as lc  # noqa: E402
import layer_move as lm  # noqa: E402
import layer_plain  # noqa: E402
import layer_tree  # noqa: E402
import layerset  # noqa: E402


class LayerCheck(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PIL import Image

        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name) / "set"
        cls.ls, cls.tree = layer_plain.make()
        cls.ls.save(cls.dir)
        Image.fromarray(cls.ls.composite()[..., :3]).save(cls.dir / "picture.png")
        cls.s = lm.read(cls.dir)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_missing_depth_empty_layer_and_disabled_checks_are_explicit(self):
        ls = layerset.LayerSet(20, 16)
        ls.add("opaque", np.full((16, 20, 4), 255, np.uint8))
        ls.add("empty", np.zeros((16, 20, 4), np.uint8))
        out = lc.look(None, ls, limits={"holes": None, "rest": None, "order": .2})
        reasons = {(r["check"], r["name"]): r for r in out.not_measured}
        self.assertIn(("order", "opaque"), reasons)
        self.assertIn(("layer", "empty"), reasons)
        self.assertNotIn(("holes", "opaque"), reasons)
        with self.assertRaisesRegex(ValueError, "unknown"):
            lc.look(None, ls, limits={"typo": 0})

    def test_explicit_source_alpha_does_not_claim_half_opacity_is_an_unowned_hole(self):
        ls = layerset.LayerSet(20, 16)
        rgba = np.full((16, 20, 4), (220, 80, 40, 128), np.uint8)
        rgba[:2, :, 3] = 0
        ls.add("glass", rgba, role="background")
        findings = lc.look(rgba, ls)
        self.assertFalse({r["check"] for r in findings} & {"rest", "owners"})

    def test_stack_does_not_eagerly_materialize_every_layer(self):
        from unittest.mock import patch
        ls = layerset.LayerSet(120, 120)
        raw = np.full((120, 120, 4), 255, np.uint8)
        for name in ("one", "two"):
            ls.add(name, raw)
        with patch("numpy.dstack", side_effect=AssertionError("premultiplied eagerly")):
            stack = lm.Stack(ls)
        np.testing.assert_array_equal(stack.pix["one"], 1.0)

    def test_parent_and_child_have_the_same_global_translation(self):
        ls = layerset.LayerSet(100, 100)
        raw = np.zeros((100, 100, 4), np.uint8)
        raw[20:35, 20:35] = 255
        ls.add("root", raw)
        ls.add("tip", raw)
        tree = {"parts": [{"name":"root", "joint":{"x":20,"y":20}, "motion":{"kind":"slide", "range":[0, 20], "to":[40,20]}},
                          {"name":"tip", "parent":"root"}]}
        stack = lm.Stack(ls, tree)
        _, pose, shift = lm.ends(stack, "root", ["root", "tip"])[2]
        self.assertEqual(stack.moved("root", pose, shift)[1], stack.moved("tip", pose, shift)[1])
        self.assertNotEqual(stack.moved("tip", pose, shift)[1], stack.box["tip"])

    def test_rim_keeps_a_small_parts_samples_when_the_canvas_grows(self):
        values = []
        for side in (64, 1152):
            ls = layerset.LayerSet(side, 64)
            ls.add("plate", np.full((64, side, 4), (255, 255, 255, 255), np.uint8))
            part = np.zeros((64, side, 4), np.uint8)
            part[12:28, 12:28] = (245, 245, 245, 255)
            part[13:27, 13:27] = (20, 30, 40, 255)
            ls.add("small", part, z=1)
            value, _, support = lc.rim(lm.Stack(ls), "small")
            self.assertGreater(support, 0)
            values.append((value, support))
        self.assertEqual(values[0], values[1])

    def test_ink_overlay_is_not_reported_as_an_unfilled_solid(self):
        ls = layerset.LayerSet(100, 100)
        depth = np.full((100, 100), 22000, np.uint16)
        ls.add("paper", np.full((100, 100, 4), 255, np.uint8), depth=depth)
        ink = np.zeros((100, 100, 4), np.uint8)
        ink[10:90, 10:90, 3] = 255
        ink[20:80, 20:80, 3] = 0
        ls.add("ink", ink, role="effect", depth=depth)
        self.assertNotIn("hollow", {r["check"] for r in lc.look(None, ls) if r["name"] == "ink"})

    def test_moving_an_isolated_cutout_does_not_require_an_invented_background(self):
        ls = layerset.LayerSet(100, 90)
        cutout = np.zeros((90, 100, 4), np.uint8)
        cutout[20:65, 20:70] = 255
        ls.add("sticker", cutout)
        result = lc.look(cutout, ls)
        self.assertNotIn("holes", [row["check"] for row in result])
        self.assertIn("holes", [row["check"] for row in result.not_measured])

    def test_outline_inside_its_box_is_measured_on_all_sides(self):
        ls = layerset.LayerSet(120, 120)
        a = np.zeros((120, 120, 4), np.uint8)
        a[20:100, 20:65] = 255
        b = np.zeros_like(a)
        b[20:100, 65:95] = 255
        ls.add("cut", a)
        ls.add("cover", b, z=1)
        value, where, support = lc.cut(lm.Stack(ls), "cut")
        self.assertGreater(value, .2)
        self.assertIsNotNone(where)

    def test_linear_document_with_explicit_background_uses_its_own_composite(self):
        ls = layerset.LayerSet(22, 17, space="linear", background="#aaccee")
        ls.add("glass", np.full((17, 22, 4), (180, 90, 45, 128), np.uint8))
        result = lc.look(ls.composite(), ls, details=True)
        self.assertFalse({r["check"] for r in result["findings"]} & {"rest", "owners"})
        self.assertTrue(any(r["check"] == "order" for r in result["not_measured"]))

    def test_translucent_blend_composite_matches_document(self):
        for blend in ("multiply", "screen", "add"):
            with self.subTest(blend=blend):
                ls = layerset.LayerSet(22, 17)
                ls.add("glass", np.full((17, 22, 4), (180, 170, 45, 128), np.uint8))
                ls.add("tint", np.full((17, 22, 4), (40, 220, 110, 110), np.uint8), blend=blend)
                rows = lc.whole(lm.Stack(ls, source=ls.composite()))
                self.assertLessEqual(rows[0]["value"], 1)

    def test_loop_does_not_bake_a_part_that_only_moves_in_the_second_half(self):
        from unittest.mock import Mock, patch

        ls = layerset.LayerSet(20, 20)
        ls.add("turn", np.full((20, 20, 4), 255, np.uint8))
        row = {"name": "turn", "joint": {"x": 10, "y": 10}, "motion": {"kind": "turn", "range": [-25, 0]}}
        stack = lm.Stack(ls, {"parts": [row]})
        encoder = Mock()
        encoder.wait.return_value = 0
        with patch("layer_check.subprocess.Popen", return_value=encoder), patch.object(stack, "stack", wraps=stack.stack) as draw:
            lc.loop(stack, self.dir, seconds=1, fps=4)
        self.assertEqual(draw.call_args_list[0].kwargs["names"], [])

    def test_nearly_full_and_shifted_ranges_make_valid_preview_poses(self):
        ls = layerset.LayerSet(20, 20)
        ls.add("turn", np.full((20, 20, 4), 255, np.uint8))
        for bounds in ([0, 300], [40, 400]):
            tree = {"parts": [{"name":"turn", "joint":{"x":10,"y":10}, "motion":{"kind":"turn", "range":bounds}}]}
            stack = lm.Stack(ls, tree)
            poses = [v["turn"] for _, v, _ in lm.ends(stack, "turn", ["turn"])[1:]]
            poses += [lc.pose_at(stack, i / 32)[0]["turn"] for i in range(32)]
            self.assertTrue(all(bounds[0] <= v <= bounds[1] for v in poses), poses)

    def test_the_picture_itself_is_valid(self):
        self.assertEqual(layer_tree.problems(self.tree, self.ls), [])
        self.assertEqual(self.ls.validate(), [])

    def test_true_layers_are_quiet(self):
        loud = [r for r in lc.look(self.s.source, self.ls) if r["check"] != "paint"]  # paint has faults of its own on 540 px
        self.assertEqual(loud, [])

    def test_planted_faults_are_found(self):
        import plant

        got = plant.run(self.dir, picks=1)["planted"]
        want = {"rest", "owners", "holes", "gap", "seam", "rim", "scraps", "left", "tree", "axis", "hollow", "paint"}
        self.assertEqual(want - {r["check"] for r in got if r["value"] > lc.LIMITS[r["check"]]}, set())

    def test_a_row_says_where_and_what_to_do(self):
        s = lm.Stack(self.ls, None, self.s.source)
        rows = lc.findings(s, [{"check": "rim", "name": "leaf", "value": .9, "limit": .3, "at": [1, 2, 3, 4]}])
        self.assertEqual(set(rows[0]), {"check", "name", "at", "value", "limit", "say", "mend"})
        self.assertIn("leaf", rows[0]["say"])

    def test_names_limit_the_look_to_neighbours(self):
        import copy

        ls = self.ls.copy()
        ls.tree = copy.deepcopy(self.tree)
        for r in ls.tree["parts"]:
            if r["name"] in ("lower", "arm_1"):
                r["parent"] = "ball"
        far = {r["name"] for r in lc.look(self.s.source, ls, names=["lower"]) if r["check"] == "tree"}
        self.assertEqual(far, {"lower"})

    def test_peace_names_layers_a_mend_had_no_leave_to_change(self):
        ls = self.ls.copy()
        ls.get("ball").rgba[230, 210] = 0
        ls.get("leaf").rgba[100, 300] = 0
        self.assertEqual([r["name"] for r in lc.peace(self.ls, ls, allowed=["leaf"])], ["ball"])

    def test_wheel_turns_onto_itself(self):
        a, b = self.s.moved("arm_1", {"arm_1": 90})
        u, v = np.zeros((300, 420, 4), np.float32), np.zeros((300, 420, 4), np.float32)
        full = [0, 0, 420, 300]
        lm.lay(u, a, b, full)
        lm.lay(v, self.s.pix["arm_2"], self.s.box["arm_2"], full)
        self.assertLess(np.abs(u[..., 3] - v[..., 3]).mean(), .002)

    def test_shadow_goes_with_its_caster_and_with_what_it_falls_on(self):
        import copy

        ls = self.ls.copy()
        ls.tree = copy.deepcopy(self.tree)
        z = np.zeros((300, 420, 4), np.uint8)
        z[240:255, 200:240, 3] = 90
        i = next(l.z for l in ls.layers if l.name == "ground")
        ls.add("shade", z, z=i + .5, role="shadow", blend="multiply")
        ls.tree["parts"].append({"name": "shade", "say": "shadow", "role": "shadow", "of": "ball", "parent": "ground", "over": ["ground"]})
        s = lm.Stack(ls)
        self.assertEqual(s.top("shade"), "ball")
        self.assertIn("shade", s.gone(["ball"]))
        self.assertIn("shade", s.gone(["ground"]))
        self.assertEqual(s.moved("shade", {}, {"ball": (12, 0)})[1][0], s.box["shade"][0] + 12 - 2)

    def test_joints_from_a_small_file(self):
        ls = self.ls.copy()
        ls.tree = None
        s = lm.supply(lm.Stack(ls), {"joints": {"ball": {"x": 215, "y": 213, "kind": "swing", "range": [-20, 20]}}, "of": {"arm_1": "wheel"}})
        self.assertEqual(s.movers(), ["ball"])
        self.assertNotEqual(s.moved("ball", {"ball": 20})[1], s.box["ball"])
        self.assertEqual(s.top("arm_1"), "wheel")
        with self.assertRaises(ValueError):
            lm.supply(s, {"joints": {"nobody": {"x": 1, "y": 1, "range": [0, 1]}}})

    def test_bend_comes_back_through_its_map(self):
        import copy

        ls = self.ls.copy()
        ls.tree = copy.deepcopy(self.tree)
        r = next(r for r in ls.tree["parts"] if r["name"] == "post")
        r["motion"] = {"kind": "bend", "range": [-30, 30], "line": [[165, 300], [165, 180], [165, 60]]}
        s = lm.Stack(ls)
        p, b = s.moved("post", {"post": 25})
        self.assertAlmostEqual(p[..., 3].sum() / s.pix["post"][..., 3].sum(), 1, delta=.04)
        self.assertGreater(b[2], s.box["post"][2] + 15)

    def test_truth_comparison_treats_an_empty_submission_as_missing(self):
        import score

        empty = lm.Stack(layerset.LayerSet(self.s.w, self.s.h))
        result = score.compare(empty, self.s, self.dir)["all"]
        self.assertEqual(result["owner"], 1)
        self.assertEqual(result["found"], 0)
        self.assertIsNone(result["order"])

    def test_score_against_the_truth(self):
        """The true layers score zero; a layer that lost its hidden part, one that took a neighbour and a swap are named."""
        from PIL import Image
        import score

        (self.dir / "truth/lit").mkdir(parents=True, exist_ok=True)
        for l in self.ls.layers:
            Image.fromarray(l.rgba).save(self.dir / f"truth/lit/{l.name}.png")
        self.ls.tree["orders"] = [{"front": "post", "behind": "arm_1", "at": [150, 60, 180, 200], "by": "caller", "sure": 1}]
        true = lm.Stack(self.ls)
        best = score.compare(true, true, self.dir)["all"]
        self.assertEqual([best[k] for k in ("owner", "edge", "shape", "colour", "order")], [0, 0, 0, 0, 0])
        ls = self.ls.copy()
        room = ls.get("room")
        room.rgba[room.completed] = 0
        post = ls.get("post")
        post.rgba[80:300, 175:200] = ls.composite()[80:300, 175:200]
        post.z = -1
        for l in ls.layers:
            if l.name in ("wall", "ground"):
                l.z = -2
        got = score.compare(lm.Stack(ls), true, self.dir)
        self.assertGreater(got["parts"]["room"]["shape"], .5)
        self.assertGreater(got["parts"]["wall"].get("owner", 0), 0)
        self.assertEqual(got["wrong_order"][0]["front"], "post")
        self.ls.tree["orders"] = []

    def test_a_turned_shadow_is_measured_against_its_render(self):
        import copy
        import cv2
        import layer_motion
        import score

        W, H = 400, 300
        ls = layerset.LayerSet(W, H, profile="scene", background="transparent")
        floor, leaf, dark = (np.zeros((H, W, 4), np.uint8) for _ in range(3))
        floor[:] = 200, 190, 170, 255
        leaf[60:160, 200:260] = 90, 60, 40, 255
        light = {"dir": [-.6, -.7, -.4], "by": "caller"}
        ground = {"plane": [[100, 180], [300, 180], [390, 290], [10, 290]], "size": [2.0, 1.4]}
        swing = {"motion": {"kind": "hinge", "plane": [[200, 160], [200, 60], [260, 60], [260, 160]], "size": [1.0, .6]}}
        k, corners, cast = layer_motion._shadow_rays({"camera": {"focal_px": 380}, "width": W, "height": H, "light": light}, ground, swing)
        cv2.fillPoly(dark, [np.rint(layer_motion._project_3d_pts(k, cast(corners(0.0), 1.0))).astype(np.int32)], (0, 0, 0, 128))
        for n, c, role, z in (("floor", floor, "background", 0), ("cast", dark, "shadow", 1), ("leaf", leaf, "part", 2)):
            ls.add(n, c, role=role, z=z, blend="multiply" if role == "shadow" else "normal")
        ls.tree = {"schema": "artpipe.parttree/1", "width": W, "height": H, "camera": {"focal_px": 380, "by": "caller"}, "light": light, "orders": [],
                   "questions": [], "parts": [
                       {"name": "floor", "role": "scene", "parent": None},
                       {"name": "cast", "role": "shadow", "of": "leaf", "parent": "floor", **ground},
                       {"name": "leaf", "role": "object", "parent": None, "joint": {"x": 200, "y": 110, "half": 0, "by": "caller", "sure": 1.0},
                        "motion": {"kind": "hinge", "range": [-40, 40], "plane": [[200, 160], [200, 60], [260, 60], [260, 160]], "size": [1.0, .6]}}]}
        s = lm.Stack(ls)

        def shade(values):
            p, b = s.moved("cast", values)
            f = np.zeros((H, W), np.float32)
            f[b[1]:b[3], b[0]:b[2]] = p[..., 3] - p[..., :3].mean(-1)
            return f[::2, ::2].astype(np.float16)
        d = Path(self.tmp.name) / "moved_scene/truth/moved"
        d.mkdir(parents=True)
        np.savez_compressed(d / "leaf.npz", dark=shade({"leaf": 35.0}), rest=shade({}), seen=np.ones((H // 2, W // 2), bool), value=35.0)
        good = score.shadows(s, d.parents[1])[0]
        self.assertGreater(good["overlap"], .97)
        self.assertLess(good["still"], .9)
        bad = copy.deepcopy(ls)  # planted: the shadow belongs to nobody, so it stays
        bad.tree["parts"][1].pop("of")
        self.assertLess(score.shadows(lm.Stack(bad), d.parents[1])[0]["overlap"], .9)

    def test_command_writes_sheets_and_numbers(self):
        import argparse

        p = argparse.ArgumentParser()
        lc.add_parser(p.add_subparsers())
        out = Path(self.tmp.name) / "out"
        got = lc.command(p.parse_args(["layermove", str(self.dir), "--out", str(out), "--no-clip"]))
        self.assertTrue(got["ok"])
        self.assertTrue((out / "move-1.png").is_file() and (out / "sheet-1.png").is_file())
        self.assertGreater(len(json.loads((out / "numbers.json").read_text())["numbers"]), 50)

    def test_paint_value_error_reports_not_checked_instead_of_pass(self):
        from unittest.mock import patch

        ls = layerset.LayerSet(64, 64)
        rgba = np.full((64, 64, 4), (100, 120, 140, 255), np.uint8)
        made = np.ones((64, 64), np.uint8)
        cov = np.full((64, 64, 4), (20, 30, 40, 255), np.uint8)
        ls.add("bg", rgba, role="background", completed=(made > 0), made=made, z=0)
        ls.add("fg", cov, role="element", z=1)
        src = np.full((64, 64, 3), 100, np.uint8)
        with patch("layer_fill_check.measure", side_effect=ValueError("bad mask")):
            res = lc.look(src, ls, details=True)
        nm = [r for r in res["not_measured"] if r["check"] == "paint" and r["name"] == "bg"]
        self.assertEqual(len(nm), 1)
        self.assertIn("not checked", nm[0]["reason"])
        self.assertIn("bad mask", nm[0]["reason"])

    def test_seam_rim_and_holes_scale_across_half_and_double_size(self):
        # Thin 14-px limb seam is caught (previously blind because inner > 8)
        ls_thin = layerset.LayerSet(120, 120)
        rgba = np.zeros((120, 120, 4), np.uint8)
        rgba[10:110, 53:67] = (200, 200, 200, 255)
        rgba[60:110, 53:67, :3] = (40, 40, 40)
        made = np.zeros((120, 120), np.uint8); made[60:110, 53:67] = 1
        cov = np.zeros((120, 120, 4), np.uint8); cov[60:110, 53:67] = (90, 90, 200, 255)
        ls_thin.add("limb", rgba, completed=(made > 0), made=made, z=0)
        ls_thin.add("cover", cov, z=1)
        self.assertGreater(lc.seam(lm.Stack(ls_thin), "limb")[0], lc.LIMITS["seam"])

        # Same seam & hole at 0.5x (512) and 2x (2048? use 128 vs 256 vs 512 for speed) agree closely
        seams, holes_vals = [], []
        for side in (128, 256, 512):
            ls = layerset.LayerSet(side, side)
            q = side // 4
            bg = np.full((side, side, 4), (180, 180, 180, 255), np.uint8)
            bg[q:3 * q, q:3 * q, 3] = 0  # hole uncovered when fg slides
            fg = np.zeros((side, side, 4), np.uint8)
            fg[q:3 * q, q:3 * q] = (200, 200, 200, 255)
            fg[2 * q:3 * q, q:3 * q, :3] = (50, 50, 50)
            m = np.zeros((side, side), np.uint8); m[2 * q:3 * q, q:3 * q] = 1
            cv = np.zeros((side, side, 4), np.uint8); cv[2 * q:3 * q, q:3 * q] = (60, 120, 200, 255)
            ls.add("bg", bg, role="background", z=0)
            ls.add("fg", fg, completed=(m > 0), made=m, z=1)
            ls.add("cv", cv, z=2)
            tree = {"schema": "artpipe.parttree/1", "width": side, "height": side, "parts": [
                {"name": "bg", "role": "scene"},
                {"name": "fg", "joint": {"x": 2 * q, "y": 2 * q}, "motion": {"kind": "slide", "to": [3 * q, 2 * q], "range": [0, q]}},
                {"name": "cv"},
            ]}
            st = lm.Stack(ls, tree)
            seams.append(lc.seam(st, "fg")[0])
            holes_vals.append(lc.holes(st, "fg", ["fg"])[0])
        self.assertAlmostEqual(seams[0], seams[2], delta=0.15)
        self.assertAlmostEqual(holes_vals[0], holes_vals[2], delta=holes_vals[1] * 0.05)


if __name__ == "__main__":
    unittest.main()
