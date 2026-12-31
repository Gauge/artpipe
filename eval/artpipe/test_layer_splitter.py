"""Unit tests for tools/artpipe/layer_splitter.py using a fake model runner (no GPU needed)."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import layer_splitter as ls


def _make_fake_runner(layer_arrays: list[np.ndarray], *, capture: dict | None = None):
    """Build a fake comfygraph runner that stitches `layer_arrays` left-to-right into layered.png."""
    def runner(steps, seed):
        step = steps[0]
        graph = json.loads(Path(step["graph"]).read_text(encoding="utf-8"))
        if capture is not None:
            capture["step"] = step
            capture["graph"] = graph
            capture["prompt"] = graph["5"]["inputs"]["prompt"]
            capture["seed"] = seed
        out_dir = Path(step["graph"]).parent / "out"
        out_dir.mkdir(parents=True, exist_ok=True)
        stitched = np.concatenate(layer_arrays, axis=1)
        Image.fromarray(stitched, "RGBA").save(out_dir / "layered.png")
        return {step["id"]: {"id": step["id"], "state": "ok"}}, {step["id"]: out_dir}
    return runner


class LayerSplitterTests(unittest.TestCase):
    def test_outline_takes_batch_both_seeds_and_never_fit_ming_paint(self):
        def runner(steps, seed):
            self.assertEqual([s["id"] for s in steps], ["A", "B"])
            self.assertEqual([s["seed"] for s in steps], [17, 29])
            reports, folders = {}, {}
            for i, step in enumerate(steps):
                reply = Path(step["graph"]).with_suffix("")
                reply.mkdir()
                with Image.open(step["files"][0]) as image:
                    w, h = image.size
                strips = np.full((h, 2 * w, 4), (255, 30, 230, 0), np.uint8)
                strips[:, i * w:(i + 1) * w, 3] = 255
                Image.fromarray(strips).save(reply / "layered.png")
                reports[step["id"]] = {"state": "ok"}
                folders[step["id"]] = reply
            return reports, folders

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(ls, "card_plan", return_value={"bucket": 32}), \
                mock.patch.object(ls, "fit_to_source", side_effect=AssertionError("Ming paint must be discarded")):
            masks = ls.outline_takes(np.zeros((20, 32, 4), np.uint8),
                                     [{"name": "handle"}, {"name": "body"}], tmp, runner=runner)
            self.assertTrue(masks["A"][0].all())
            self.assertFalse(masks["A"][1].any())
            self.assertTrue(masks["B"][1].all())
            self.assertEqual(masks["B"][0].dtype, np.bool_)

    def test_layer_labels_do_not_reach_the_model(self):
        a = ls.build_prompt([("轮", "the front wheel"), ("grass", "the grass behind it")])
        b = ls.build_prompt([("separate_name", "the front wheel"), ("p2", "the grass behind it")])
        self.assertEqual(a, b)

    def test_missing_model_returns_empty_list_with_plain_reason(self):
        with mock.patch.object(ls, "installed", return_value=(False, "Ming-Image-0.2-Design-Layer weights are not installed")):
            src = np.full((64, 64, 3), 120, dtype=np.uint8)
            res = ls.split(src, {"fg": "object", "bg": "background"})
        self.assertIsInstance(res, list)
        self.assertEqual(res, [])
        self.assertIn("not installed", res.reason)

    def test_seen_pixels_exact_source_soft_edge_and_hidden_kept(self):
        H, W = 96, 96
        src = np.zeros((H, W, 3), dtype=np.uint8)
        src[:, :] = [40, 80, 200]            # blue background
        src[21:60, 20:60] = [220, 50, 30]    # red foreground square
        src[20:21, 20:60] = [130, 65, 115]   # 50% anti-aliased top edge over blue background

        fg = np.zeros((H, W, 4), dtype=np.uint8)
        fg[21:60, 20:60] = [210, 55, 35, 255]
        fg[20:21, 20:60] = [210, 55, 35, 128]

        bg = np.zeros((H, W, 4), dtype=np.uint8)
        bg[:, :] = [42, 78, 198, 255]
        bg[25:55, 25:55] = [30, 210, 40, 255]

        cap = {}
        res = ls.split(src, {"fg": "red square", "bg": "blue backdrop"},
                       runner=_make_fake_runner([fg, bg], capture=cap), seed=23, bucket=96)
        self.assertEqual(len(res), 2)
        self.assertEqual([r["name"] for r in res], ["fg", "bg"])
        self.assertEqual(res[0]["engine"], ls.ENGINE)
        self.assertEqual(res[0]["seed"], 23)
        self.assertEqual(res[0]["box"], [20, 20, 60, 60])

        self.assertTrue(np.array_equal(res[0]["rgba"][25:55, 25:55, :3], src[25:55, 25:55]))
        self.assertTrue(100 <= int(res[0]["rgba"][20, 30, 3]) <= 155)
        self.assertTrue(np.array_equal(res[1]["rgba"][0:15, 0:15, :3], src[0:15, 0:15]))
        self.assertTrue(np.allclose(res[1]["rgba"][35:45, 35:45, :3], [30, 210, 40], atol=2))
        self.assertTrue(res[0]["facts"]["source_match"])
        self.assertIsNone(res[0]["facts"]["exists_in_source"])
        self.assertEqual(res[0]["facts"]["share_seen"], 1.0)
        self.assertGreater(res[0]["facts"]["source_agreement"], 0.95)
        self.assertGreater(res[1]["facts"]["hidden_px"], 1000)

    def test_cutout_flattening_is_only_for_the_model_input(self):
        src = np.zeros((31, 35, 4), dtype=np.uint8)
        src[:] = [17, 222, 13, 0]
        src[4:22, 4:22] = [220, 20, 30, 128]
        model = np.full(src.shape, [225, 225, 225, 255], dtype=np.uint8)
        seen = {}

        def runner(steps, seed):
            with Image.open(steps[0]["files"][0]) as image:
                seen["input"] = np.asarray(image).copy()
            return _make_fake_runner([model])(steps, seed)

        result = ls.split(src, {"fg": "red square"}, runner=runner, bucket=256)
        np.testing.assert_array_equal(seen["input"][0, 0], [225, 225, 225])
        np.testing.assert_array_equal(result[0]["rgba"][10, 10], [220, 20, 30, 128])
        np.testing.assert_array_equal(result[0]["rgba"][0, 0], [0, 0, 0, 0])

    def test_tiny_opacity_difference_and_boolean_masks_keep_source_alpha(self):
        src = np.full((33, 35, 4), [140, 40, 80, 255], dtype=np.uint8)
        src[0, 0, 3] = 250
        model = np.full(src.shape, [140, 40, 80, 255], dtype=np.uint8)
        result = ls.split(src, ["fg"], runner=_make_fake_runner([model]))
        self.assertEqual(int(result[0]["rgba"][0, 0, 3]), 250)
        result = ls.split(src, ["fg"], alpha=np.ones(src.shape[:2], bool),
                          runner=_make_fake_runner([model]))
        self.assertEqual(int(result[0]["rgba"][12, 13, 3]), 255)

    def test_pixels_counted_as_seen_do_not_mix_in_model_colour(self):
        src = np.full((31, 36, 3), [110, 30, 20], dtype=np.uint8)
        front = np.zeros((31, 36, 4), dtype=np.uint8)
        front[:, 18:22] = [110, 30, 20, 64]
        front[:, 22:] = [110, 30, 20, 255]
        back = np.full((31, 36, 4), [230, 200, 200, 255], dtype=np.uint8)
        fitted = ls.fit_to_source(src, [front, back], ["front", "back"])
        # Left half is truly uncovered -> seen and exact source; covered rim & interior are never seen.
        self.assertEqual(fitted[1]["facts"]["seen_px"], 31 * 18)
        np.testing.assert_array_equal(fitted[1]["rgba"][10, 5, :3], src[10, 5])
        np.testing.assert_array_equal(fitted[1]["rgba"][10, 20, :3], [230, 200, 200])
        np.testing.assert_array_equal(fitted[1]["rgba"][10, 27, :3], [230, 200, 200])

    def test_turning_spoke_wheel_away_leaves_no_ghost_on_background(self):
        import layerset

        H, W = 128, 128
        cy, cx = H / 2.0, W / 2.0
        yy, xx = np.mgrid[:H, :W]
        dy, dx = yy - cy, xx - cx
        r = np.hypot(dx, dy)
        ang = np.arctan2(dy, dx)

        # Crisp dark wooden spoke wheel over bright sky
        rim_dist = np.abs(r - 44.0)
        hub_dist = r - 10.0
        spoke_dist = np.min(
            [np.abs(dx * np.sin(k * np.pi / 3.0) - dy * np.cos(k * np.pi / 3.0)) for k in range(3)],
            axis=0,
        )
        spoke_dist = np.where(r <= 46.0, spoke_dist, 99.0)
        d = np.minimum(np.minimum(rim_dist - 3.5, hub_dist), spoke_dist - 2.5)
        # True anti-aliased wheel alpha (0 outside, 1..254 on soft rim, 255 inside)
        true_a = np.clip((1.5 - d) / 2.5, 0.0, 1.0)
        sky_col = np.array([180, 220, 250], dtype=np.float32)
        wood_col = np.array([35, 25, 18], dtype=np.float32)
        src = np.clip(np.rint(true_a[..., None] * wood_col + (1.0 - true_a[..., None]) * sky_col), 0, 255).astype(np.uint8)

        # Model returns slightly softer/shifted wheel alpha (realistic upscaling) + clean sky background
        model_a = np.clip(np.rint(np.clip((1.1 - d) / 3.0, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8)
        wheel_raw = np.dstack([np.broadcast_to(wood_col.astype(np.uint8), (H, W, 3)), model_a])
        sky_raw = np.dstack([np.broadcast_to(sky_col.astype(np.uint8), (H, W, 3)), np.full((H, W), 255, dtype=np.uint8)])

        fitted = ls.fit_to_source(src, [wheel_raw, sky_raw], ["water_wheel", "background"])
        wheel_out, bg_out = fitted[0]["rgba"], fitted[1]["rgba"]

        # 1. At rest, stack recomposites cleanly to the picture
        rest = layerset.LayerSet(W, H)
        rest.add("background", bg_out)
        rest.add("water_wheel", wheel_out)
        comp_rest = rest.composite()
        self.assertLessEqual(int(np.abs(comp_rest[..., :3].astype(int) - src.astype(int)).max()), 2)

        # 2. Turn the spoke wheel away by 30 degrees and inspect where the original spokes were
        turned_wheel = np.asarray(Image.fromarray(wheel_out, "RGBA").rotate(30.0, resample=Image.BICUBIC))
        moved = layerset.LayerSet(W, H)
        moved.add("background", bg_out)
        moved.add("water_wheel", turned_wheel)
        comp_moved = moved.composite()

        # Pixels that were on the original spoke soft rim (alpha 9..250) and are now uncovered by the rotated wheel
        old_rim_now_open = (model_a > ls._NEARER_COVER_ALPHA) & (model_a < 255) & (turned_wheel[..., 3] == 0)
        self.assertGreater(int(old_rim_now_open.sum()), 200)
        ghost_err = np.abs(comp_moved[old_rim_now_open, :3].astype(int) - sky_col.astype(int)).max()
        self.assertLessEqual(int(ghost_err), 2)
        # Also verify background itself has zero dark ghost pixels anywhere behind the original wheel
        behind_wheel = model_a > ls._NEARER_COVER_ALPHA
        self.assertEqual(int((bg_out[behind_wheel, :3].mean(axis=1) < 150).sum()), 0)

    def test_every_soft_stack_is_exact_at_rest_and_unowned_pixels_are_told(self):
        import layer_cleanup
        import layerset

        y, x = np.mgrid[:120, :120].astype(float)
        sky, wood, red = np.array([180, 220, 250.]), np.array([35, 25, 18.]), np.array([170, 40, 40.])
        for edge in (1, 3, 10):
            ball = np.clip(.5 - (np.hypot(x - 60, y - 60) - 30) / edge, 0, 1)
            bar = np.clip(.5 - (np.abs(y - 70) - 8) / edge, 0, 1)
            both = ball + bar * (1 - ball)
            shown = ball[..., None] * wood + ((1 - ball) * bar)[..., None] * red
            for cutout in (False, True):
                with self.subTest(edge=edge, cutout=cutout):
                    layers = [(wood, ball * .97), (red, bar * .95)]
                    if cutout:
                        alpha = np.rint(both * 255).astype(np.uint8)
                        src = np.rint(shown / np.maximum(both, 1e-6)[..., None]).astype(np.uint8)
                        layers[1][1][:, :20] = 0                  # the model forgot the bar's end
                        names = ["ball", "bar"]
                    else:
                        alpha, src = None, np.rint(shown + (1 - both)[..., None] * sky).astype(np.uint8)
                        layers.append((sky, np.where(x + y > 200, .3, 1.0)))   # a backdrop that fades in a corner
                        names = ["ball", "bar", "background"]
                    raw = [np.dstack([np.broadcast_to(c, (120, 120, 3)), np.rint(a * 255)]).astype(np.uint8) for c, a in layers]
                    fitted = ls.fit_to_source(src, raw, names, fg_alpha=alpha, is_cutout=cutout)
                    rest = layerset.LayerSet(120, 120)
                    for r in reversed(fitted):
                        rest.add(r["name"], r["rgba"])
                    facts = fitted[0]["facts"]
                    self.assertTrue(facts["rest"]["ok"])
                    self.assertEqual((facts["rest"]["over"], facts["rest"]["unscored"]), (0, 0))
                    self.assertGreater(facts["unnamed_px"], 200)
                    self.assertEqual(facts["unowned_px"], facts["assigned_crumb_px"] + facts["unnamed_px"])
                    want = src if alpha is None else np.dstack([src, alpha])
                    self.assertTrue(layer_cleanup.rest_error(rest, want)["ok"])

    def test_crumbs_need_an_unambiguous_colour_and_edge(self):
        import layer_cleanup
        import layerset

        src = np.zeros((56, 75, 4), np.uint8)
        left, right = np.zeros_like(src), np.zeros_like(src)
        left[10:45, 8:32] = (177, 61, 30, 255)
        right[10:45, 33:57] = (52, 139, 202, 255)
        src[:] = left | right
        src[10:27, 32] = (177, 61, 30, 255)  # a strip touches both, but matches only the left
        src[29:45, 32] = (98, 175, 73, 255)  # equally close, different paint
        src[14:22, 60:70] = (52, 139, 202, 101)  # detached, despite matching the right
        fitted = ls.split(src, ["handle", "pot"], runner=_make_fake_runner([left, right]))
        self.assertEqual([r["name"] for r in fitted], ["handle", "pot", "unnamed", "unnamed_2"])
        self.assertEqual(fitted.facts["assigned_crumb_px"], 17)
        self.assertEqual(fitted.facts["unnamed_px"], 96)
        self.assertEqual(fitted[2]["box"], [60, 14, 70, 22])
        self.assertEqual(fitted[2]["facts"]["touches"], [])
        self.assertEqual(fitted[3]["box"], [32, 29, 33, 45])
        self.assertEqual([t["name"] for t in fitted[3]["facts"]["touches"]], ["handle", "pot"])
        self.assertIn("touches handle, pot", fitted[3]["facts"]["description"])
        board = layerset.LayerSet(75, 56)
        for layer in reversed(fitted):
            board.add(layer["name"], layer["rgba"])
        self.assertTrue(layer_cleanup.rest_error(board, src)["ok"])
        np.testing.assert_array_equal(board.composite(), src)

    def test_quantized_opacity_matches_the_cutout_itself(self):
        import layerset

        alphas = np.arange(19, 255, dtype=np.uint8).reshape(4, 59)
        src = np.dstack([np.broadcast_to([44, 197, 217], (*alphas.shape, 3)), alphas]).astype(np.uint8)
        raw = [np.full(src.shape, [8, 11, 221, level], np.uint8) for level in (25, 128, 222, 182)]
        fitted = ls.fit_to_source(src[..., :3], raw, ["veil", "ribbon", "cloth", "tint"],
                                  fg_alpha=alphas, is_cutout=True)
        board = layerset.LayerSet(59, 4)
        for layer in reversed(fitted):
            board.add(layer["name"], layer["rgba"])
        np.testing.assert_array_equal(board.composite()[..., 3], alphas)
        self.assertTrue(fitted[0]["facts"]["rest"]["ok"])

    def test_unnamed_groups_keep_small_regions_together_at_two_scales(self):
        import layer_cleanup
        import layerset

        left = np.zeros((224, 240, 4), np.uint8)
        right = np.zeros_like(left)
        left[30:190, 30:90] = [140, 70, 200, 255]
        right[30:190, 150:210] = [62, 142, 90, 255]
        src = left | right
        src[85:109, 108:130] = [243, 188, 51, 255]   # a substantial missed part
        src[40:42, 90:92] = [220, 120, 66, 255]     # touches the left
        src[61:63, 95:97] = [220, 120, 66, 255]     # near the left
        src[61:63, 142:144] = [220, 120, 66, 255]   # near the right
        src[13:15, 115:117] = [220, 120, 66, 255]   # near neither
        src[207:211, 23:115] = [160, 123, 80, 3]    # wide, but faint stray source opacity
        for scale in (1, 2):
            with self.subTest(scale=scale):
                def resize(array):
                    return array.repeat(scale, 0).repeat(scale, 1)
                source = resize(src)
                result = ls.split(source, ["left", "right"], runner=_make_fake_runner(list(map(resize, (left, right)))))
                rows = result.facts["unnamed"]
                self.assertEqual([r["name"] for r in rows],
                                 ["unnamed", "unnamed_near_left", "unnamed_near_right",
                                  "unnamed_apart"])
                self.assertTrue(all(layerset.valid_layer_name(r["name"]) for r in rows))
                self.assertEqual([r["regions"] for r in rows], [1, 2, 1, 2])
                self.assertEqual([r["pixels"] for r in rows], [n*scale**2 for n in (528, 8, 4, 372)])
                self.assertEqual(result.facts["source_opacity_specks"]["pixels"], 368*scale**2)
                self.assertEqual(len(result.facts["unnamed_report"]), 5)
                board = layerset.LayerSet(source.shape[1], source.shape[0])
                for row in reversed(result):
                    board.add(row["name"], row["rgba"])
                self.assertTrue(layer_cleanup.rest_error(board, source)["ok"])
                np.testing.assert_array_equal(board.composite(), source)

    def test_soft_rim_behind_glass_keeps_the_picture_and_a_clean_background(self):
        import layerset

        y, x = np.mgrid[:120, :120].astype(float)
        true = np.clip((30 - np.hypot(x - 60, y - 60)) / 2.5 + .5, 0, 1)
        soft = np.clip(true * 1.15 - .1, 0, 1) * .97          # a model's rim never fits exactly
        glass = np.where(x > 60, .5, 0)
        sky, wood, green = np.array([180, 220, 250.]), np.array([35, 25, 18.]), np.array([120, 200, 150.])
        under = true[..., None] * wood + (1 - true[..., None]) * sky
        src = np.rint(glass[..., None] * green + (1 - glass[..., None]) * under).astype(np.uint8)
        raw = [np.dstack([np.broadcast_to(c, (120, 120, 3)), np.rint(a * 255)]).astype(np.uint8)
               for c, a in ((green, glass), (wood, soft), (sky, np.ones((120, 120))))]
        fitted = ls.fit_to_source(src, raw, ["glass", "ball", "background"])
        rest = layerset.LayerSet(120, 120)
        for r in reversed(fitted):
            rest.add(r["name"], r["rgba"])
        self.assertLessEqual(int(np.abs(rest.composite()[..., :3].astype(int) - src).max()), 2)
        rim = (soft > .1) & (soft < .95)
        self.assertLess(float(np.abs(fitted[2]["rgba"][rim, :3] - sky).max(axis=1).mean()), 3)

    def test_see_through_layers_over_each_other_sum_to_the_picture(self):
        import layerset

        src = np.full((40, 60, 4), [110, 30, 20, 255], dtype=np.uint8)
        src[:, 30:, 3] = 128                              # the right half of the picture is see-through itself
        front = np.full((40, 60, 4), [20, 200, 40, 160], dtype=np.uint8)
        back = np.full((40, 60, 4), [120, 60, 200, 255], dtype=np.uint8)
        back[:, 30:, 3] = 100
        front[:, 55:, 3], back[:, 55:, 3] = 40, 120
        front[:, :4, 3] = 255                             # wholly covered: the lower drawing stays as it was made
        fitted = ls.fit_to_source(src[..., :3], [front, back], ["veil", "chest_plate"], fg_alpha=src[..., 3],
                                  is_cutout=True)
        stack = layerset.LayerSet(60, 40)
        for part in reversed(fitted):
            stack.add(part["name"], part["rgba"])
        shown, a = stack.composite().astype(float), src[..., 3:] / 255
        self.assertLessEqual(np.abs(shown[..., 3] - src[..., 3]).max(), 1)
        self.assertLessEqual(np.abs(shown[..., :3] * shown[..., 3:] / 255 - src[..., :3] * a).max(), 2)
        veil, plate = fitted[0]["rgba"], fitted[1]["rgba"]
        np.testing.assert_array_equal(plate[10, 2], [120, 60, 200, 255])
        self.assertEqual([int(veil[10, 20, 3]), int(plate[10, 20, 3])], [160, 255])   # both whole where the picture is
        self.assertEqual([int(veil[10, 40, 3]), int(plate[10, 40, 3])], [128, 0])     # the front one fills it alone
        self.assertEqual(int(plate[10, 57, 3]), 120)                                  # what shows most keeps its share
        self.assertLess(int(veil[10, 57, 3]), 40)

    def test_off_part_alpha_floor_is_removed_but_soft_edges_survive(self):
        src = np.full((31, 35, 3), 150, dtype=np.uint8)
        layer = np.full((31, 35, 4), [150, 150, 150, 7], dtype=np.uint8)
        layer[8:23, 9:24, 3] = 255
        layer[7, 9:24, 3] = 12
        source_alpha = np.zeros(layer.shape[:2], np.uint8)
        source_alpha[7:23, 9:24] = layer[7:23, 9:24, 3]
        fitted, = ls.fit_to_source(src, [layer], ["part"], fg_alpha=source_alpha, is_cutout=True)
        alpha = fitted["rgba"][..., 3]
        self.assertEqual(int(alpha[0, 0]), 0)
        self.assertEqual(int(alpha[7, 15]), 12)
        self.assertEqual(int(alpha[14, 15]), 255)
        self.assertEqual(fitted["facts"]["isolated_low_alpha_px_removed"], 724)

    def test_four_failure_kinds_detected_and_cutout_sanitized(self):
        H, W = 128, 128
        src = np.zeros((H, W, 4), dtype=np.uint8)
        src[20:100, 40:88] = [140, 40, 45, 255]

        sleeves = np.zeros((H, W, 4), dtype=np.uint8)
        sleeves[50:60, 40:50] = [140, 40, 45, 255]
        torso = np.zeros((H, W, 4), dtype=np.uint8)
        torso[20:80, 40:88] = [140, 40, 45, 255]
        near_leg = np.zeros((H, W, 4), dtype=np.uint8)
        near_leg[75:100, 42:82] = [80, 90, 60, 255]
        far_leg = np.zeros((H, W, 4), dtype=np.uint8)
        far_leg[75:100, 44:84] = [80, 90, 60, 255]
        back_hair = np.zeros((H, W, 4), dtype=np.uint8)
        back_hair[30:70, 50:78] = [20, 20, 20, 255]
        bg = np.full((H, W, 4), [30, 90, 40, 255], dtype=np.uint8)

        for nm in (
            ("sleeves", "torso", "near_leg", "far_leg", "back_hair", "background"),
            ("p01", "p02", "p03", "p04", "p05", "p06"),
            ("aermel_l", "oberkoerper", "bein_v", "bein_h", "haare", "hintergrund"),
        ):
            cap = {}
            asks = [
                {"name": nm[0], "desc": "coat sleeves and hands", "part": "limb"},
                {"name": nm[1], "desc": "maroon wool coat", "part": "body"},
                {"name": nm[2], "desc": "near leg"},
                {"name": nm[3], "desc": "far leg"},
                {"name": nm[4], "desc": "long back hair and cape"},
                {"name": nm[5], "desc": "misty forest and stormy sky behind", "role": "background"},
            ]
            res = ls.split(src, asks,
                           runner=_make_fake_runner([sleeves, torso, near_leg, far_leg, back_hair, bg], capture=cap),
                           bucket=128)
            by_name = {r["name"]: r for r in res}

            self.assertNotIn("misty forest", cap["prompt"].lower())
            self.assertTrue(any("cutout_background_sanitized" in n for n in res.facts["prompt_notes"]))
            self.assertFalse(by_name[nm[4]]["facts"]["source_match"])
            self.assertIn("phantom_slot", by_name[nm[4]]["facts"]["issues"])
            self.assertIn("undersized_or_merged", by_name[nm[0]]["facts"]["issues"])
            self.assertIn(f"duplicate_pair:{nm[3]}", by_name[nm[2]]["facts"]["issues"])
            self.assertIn(f"duplicate_pair:{nm[2]}", by_name[nm[3]]["facts"]["issues"])
            self.assertIn("cutout_background_hallucination", by_name[nm[5]]["facts"]["issues"])
            self.assertIsNone(by_name[nm[5]]["box"])
            self.assertFalse(by_name[nm[5]]["rgba"].any())
            self.assertTrue(res.facts["rest"]["ok"])

    def test_same_colour_phantom_and_overlapping_layers_are_never_verified(self):
        src = np.full((51, 53, 3), 160, dtype=np.uint8)
        first = np.full((51, 53, 4), [160, 160, 160, 0], dtype=np.uint8)
        first[5:40, 5:40, 3] = 255
        second = np.roll(first, 8, axis=1)
        res = ls.fit_to_source(src, [first, second], ["absent_car", "absent_van"])
        for part in res[:2]:
            self.assertIsNone(part["facts"]["exists_in_source"])
            self.assertEqual(part["facts"]["existence_status"], "ambiguous_duplicate")
            self.assertTrue(part["facts"]["source_match"])
        fitted = ls.fit_to_source(src, [first], ["absent_car"])[0]
        self.assertIsNone(fitted["facts"]["exists_in_source"])
        self.assertEqual(fitted["facts"]["existence_status"], "unverified")

    def test_small_part_over_completed_parent_not_flagged_as_duplicate(self):
        H, W = 128, 128
        src = np.full((H, W, 3), 180, dtype=np.uint8)
        src[20:110, 30:98] = [130, 100, 75]   # wooden tower
        src[80:108, 56:72] = [70, 50, 35]     # small door on tower
        door = np.zeros((H, W, 4), dtype=np.uint8)
        door[80:108, 56:72] = [70, 50, 35, 255]
        tower = np.zeros((H, W, 4), dtype=np.uint8)
        tower[20:110, 30:98] = [130, 100, 75, 255]
        bg = np.full((H, W, 4), [180, 180, 180, 255], dtype=np.uint8)
        res = ls.split(src, {"door": "door", "tower": "tower", "background": "bg"},
                       runner=_make_fake_runner([door, tower, bg]), bucket=128)
        self.assertEqual(res[0]["facts"]["issues"], [])
        self.assertEqual(res[1]["facts"]["issues"], [])

    def test_box_mode_normalizes_pixels_to_0_999(self):
        src = np.full((100, 200, 3), 180, dtype=np.uint8)
        fg = np.zeros((100, 200, 4), dtype=np.uint8)
        fg[20:80, 40:160] = [180, 180, 180, 255]
        bg = np.full((100, 200, 4), [180, 180, 180, 255], dtype=np.uint8)
        cap = {}
        res = ls.split(src, {"wheel": "wooden water wheel"}, box=[40, 20, 160, 80],
                       runner=_make_fake_runner([fg, bg], capture=cap), bucket=128)
        self.assertEqual(len(res), 2)
        self.assertIn("[200, 200, 800, 800]", cap["prompt"])
        self.assertEqual(res[0]["name"], "wheel")
        self.assertEqual(res[1]["name"], "background")

    def test_box_normalization_keeps_a_one_pixel_box_at_odd_canvas_edges(self):
        for box in ([2048, 1024, 2049, 1025], [2048, 22, 2049, 23]):
            with self.subTest(box=box):
                left, top, right, bottom = ls._normalize_box(box, 2049, 1025)
                self.assertTrue(0 <= left < right <= 999)
                self.assertTrue(0 <= top < bottom <= 999)
        with self.assertRaises(ValueError):
            ls._normalize_box([2048, 22, 2050, 23], 2049, 1025)

    def test_odd_canvas_edge_round_trip_uses_canvas_coordinates(self):
        height, width = 301, 379
        src = np.full((height, width, 3), [90, 61, 15], dtype=np.uint8)
        x0, y0 = 275, 180

        def runner(steps, seed):
            graph = json.loads(Path(steps[0]["graph"]).read_text())
            work = graph["7"]["inputs"]
            h, w = work["height"], work["width"]
            # Pixel centers sampled over the full canvas, independently of Pillow resize.
            y, x = np.ogrid[:h, :w]
            has_part = ((x + 0.5) * width / w >= x0) & ((y + 0.5) * height / h >= y0)
            tile = np.full((h, w, 4), [255, 0, 0, 0], dtype=np.uint8)
            tile[has_part] = [90, 61, 15, 255]
            bg = np.full((h, w, 4), [90, 61, 15, 255], dtype=np.uint8)
            return _make_fake_runner([tile, bg])(steps, seed)

        parts = ls.split(src, ["piece"], box=[x0, y0, width, height], runner=runner, bucket=256)
        matte = parts[0]["rgba"][..., 3] >= 128
        ys, xs = np.nonzero(matte)
        self.assertLessEqual(abs(int(xs.min()) - x0), 1)
        self.assertLessEqual(abs(int(ys.min()) - y0), 1)
        self.assertEqual((int(xs.max()), int(ys.max())), (width - 1, height - 1))
        np.testing.assert_array_equal(parts[0]["rgba"][matte, :3], src[matte])

    def test_concurrent_seeds_get_isolated_stage_and_graph(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier

        inputs = Barrier(2, timeout=6)
        paths = {}

        def caller(seed):
            src = np.full((31, 35, 3), seed, dtype=np.uint8)
            layer = np.full((31, 35, 4), [seed, seed, seed, 255], dtype=np.uint8)
            def runner(steps, sent_seed):
                path = Path(steps[0]["graph"])
                paths[seed] = path.parent
                inputs.wait()
                graph = json.loads(path.read_text())
                self.assertEqual(graph["13"]["inputs"]["noise_seed"], seed)
                self.assertEqual(sent_seed, seed)
                with Image.open(steps[0]["files"][0]) as image:
                    self.assertEqual(image.getpixel((0, 0)), (seed,) * 3)
                return _make_fake_runner([layer])(steps, sent_seed)

            return ls.split(src, ["piece"], runner=runner, seed=seed)

        with ThreadPoolExecutor(2) as threads:
            first, second = threads.map(caller, [17, 191])
        self.assertNotEqual(paths[17], paths[191])
        self.assertFalse(any(path.exists() for path in paths.values()))
        self.assertEqual([first[0]["seed"], second[0]["seed"]], [17, 191])
        self.assertEqual([int(first[0]["rgba"][0, 0, 0]), int(second[0]["rgba"][0, 0, 0])], [17, 191])

    def test_ming_graph_weights_pinned_and_valid(self):
        import model_registry
        import supplied_graph as sg

        g = ls.ming_graph("input.png", "Decompose this image into 2 layers.", 2, 512, 512, seed=17)
        sg.check(g)
        self.assertEqual(g["16"]["inputs"]["dim"], "t")
        rows, problems = sg.pinned(sg.models(g), model_registry.load_locks())
        self.assertEqual(problems, [])
        self.assertEqual(len(rows), 3)

    def test_refuses_missing_alpha_and_truncated_stitched_width(self):
        src = np.full((31, 35, 3), 130, dtype=np.uint8)
        for mode, size in (("RGB", (70, 31)), ("RGBA", (69, 31))):
            with self.subTest(mode=mode, size=size):
                def runner(steps, seed):
                    dest = Path(steps[0]["graph"]).parent
                    Image.new(mode, size).save(dest / "layered.png")
                    return {"ming_split": {"state": "ok"}}, {"ming_split": dest}

                result = ls.split(src, ["foreground", "background"], runner=runner)
                self.assertEqual(result, [])
                self.assertIn("layout", result.reason)

    def test_real_runner_refuses_stitch_missing_an_entire_tile(self):
        src = np.full((31, 35, 3), 130, dtype=np.uint8)

        def runner(steps, seed):
            dest = Path(steps[0]["graph"]).parent
            with Image.open(dest / "input.png") as picture:
                Image.new("RGBA", picture.size).save(dest / "layered.png")
            return {"ming_split": {"state": "ok"}}, {"ming_split": dest}

        with mock.patch.object(ls, "installed", return_value=(True, "")), \
             mock.patch.object(ls, "card_plan", return_value={"bucket": 256, "tier": "24gb"}), \
             mock.patch.object(ls, "_default_runner", side_effect=runner):
            result = ls.split(src, ["foreground", "background"])
        self.assertEqual(result, [])
        self.assertIn("layout", result.reason)

    def test_runner_errors_return_the_reason_and_clean_the_stage(self):
        src = np.full((31, 35, 3), 130, dtype=np.uint8)
        for exc in (RuntimeError("GPU refused the graph"), ConnectionRefusedError("server unavailable"),
                    MemoryError("host RAM reservation refused")):
            with self.subTest(error=str(exc)):
                def runner(steps, seed):
                    paths.append(Path(steps[0]["graph"]).parent)
                    raise exc

                paths = []
                result = ls.split(src, ["foreground"], runner=runner)
                self.assertEqual(result, [])
                self.assertIn(str(exc), result.reason)
                self.assertFalse(paths[0].exists())

    def test_failing_manifest_preserves_main_error_when_step_has_no_error(self):
        import broker_runner
        import main
        import tempfile
        import paths as art_paths

        with tempfile.TemporaryDirectory() as dest:
            manifest = Path(dest) / "manifest.json"
            manifest.write_text(json.dumps({"error": "Insufficient VRAM",
                                             "steps": [{"id": "ming_split", "state": "failed"}]}))
            with mock.patch.object(broker_runner, "group"), mock.patch.object(art_paths, "runtime_home", Path(dest)), \
                 mock.patch.object(main, "run", return_value={"manifest": manifest.name, "error": "Insufficient VRAM"}):
                reports, _ = ls._default_runner([], 23)
        self.assertEqual(reports["ming_split"]["error"], "Insufficient VRAM")

    def test_card_plan_and_broker_estimate_respect_16gb_vs_24gb(self):
        import broker_runner
        import model_registry
        import paths as art_paths

        p16 = ls.card_plan(15.5, n_layers=6, box_mode=False)
        p16_box = ls.card_plan(15.5, n_layers=2, box_mode=True)
        p24 = ls.card_plan(23.5, n_layers=6, box_mode=False)
        self.assertEqual(p16["tier"], "16gb_offload")
        self.assertEqual(p16["bucket"], 384)
        self.assertEqual(p16_box["bucket"], 512)
        self.assertTrue(p16["measured"])
        self.assertEqual(p24["tier"], "24gb")
        self.assertEqual(p24["bucket"], 512)

        g = ls.ming_graph("input.png", "Decompose this image into 2 layers.", 2, 512, 512, seed=17)
        step = {"id": "ming_split", "kind": "comfygraph", "graph": "g.json"}
        locks = model_registry.load_locks
        est16 = broker_runner.estimate(
            step, g, art_paths.runtime_home,
            {"devices": [{"name": "cuda:0 Example 16 GiB GPU", "type": "cuda", "vram_total": 16 * 1024**3}]},
            locks,
        )
        est24 = broker_runner.estimate(
            step, g, art_paths.runtime_home,
            {"devices": [{"name": "cuda:0 Example 24 GiB GPU", "type": "cuda", "vram_total": 24 * 1024**3}]},
            locks,
        )
        self.assertEqual(est16["model"], "minglayer")
        self.assertEqual(est16["resources"]["vram_mib"], 14441)
        self.assertEqual(est16["resources"]["source"], "estimated_splitter")
        self.assertTrue(est16["resources"]["estimated"])
        self.assertEqual(est24["resources"]["vram_mib"], 23052)
        self.assertTrue(est24["resources"]["estimated"])


if __name__ == "__main__":
    unittest.main()
