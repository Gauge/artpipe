"""Offline unit tests for measured hand anatomy checks (tools/artpipe/hand_check.py)
and the generic masked hand repair loop (tools/artpipe/hand_repair.py)."""

from contextlib import redirect_stdout
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import comfy_graphs  # noqa: E402
import hand_check  # noqa: E402
import hand_repair  # noqa: E402
import main  # noqa: E402
import model_profiles as profiles  # noqa: E402
import steer  # noqa: E402
import visual  # noqa: E402

BG = (200, 200, 200)
SKIN = (236, 196, 176)

# Canonical 5-finger geometry in a 256x256 crop: wrist at bottom, fingers pointing up.
BASE_SPECS = {
    "thumb": ((104, 176), (-52, -48)),
    "index": ((112, 140), (-26, -78)),
    "middle": ((128, 134), (0, -86)),
    "ring": ((144, 138), (22, -79)),
    "little": ((158, 148), (40, -62)),
}


def draw_synthetic_hand(
    size=256,
    *,
    bg=BG,
    skin=SKIN,
    drop_fingers=(),
    little_scale=1.0,
    extra_stub=False,
    ghost_sliver=False,
    outline=False,
):
    """Render a synthetic palm + forearm + fingers and return (PIL.Image, 21x2 keypoints)."""
    im = Image.new("RGB", (size, size), bg)
    s = size / 256.0
    d = ImageDraw.Draw(im)

    # Forearm entering from bottom border + rounded palm
    d.line([(128 * s, 255 * s), (128 * s, 192 * s)], fill=skin, width=max(4, round(34 * s)))
    d.ellipse([96 * s, 132 * s, 164 * s, 204 * s], fill=skin)

    wrist = [128.0 * s, 198.0 * s]
    pts21 = [wrist]
    active = [fn for fn in hand_check.FINGER_NAMES if fn not in drop_fingers]

    for fn in hand_check.FINGER_NAMES:
        base_xy, delta = BASE_SPECS[fn]
        scale_f = little_scale if fn == "little" else 1.0
        bx, by = base_xy[0] * s, base_xy[1] * s
        dx, dy = delta[0] * s * scale_f, delta[1] * s * scale_f
        if fn in active:
            w_px = max(3, round((13 if fn == "thumb" else 11) * s))
            tx, ty = bx + dx, by + dy
            d.line([(bx, by), (tx, ty)], fill=skin, width=w_px)
            r = w_px * 0.48
            d.ellipse([tx - r, ty - r, tx + r, ty + r], fill=skin)
        else:
            # Collapsed onto neighbour finger when dropped (models a 3-finger / 4-digit hand)
            ref_base, ref_delta = BASE_SPECS["middle" if fn in ("index", "ring") else "ring"]
            bx, by = ref_base[0] * s, ref_base[1] * s
            dx, dy = ref_delta[0] * s, ref_delta[1] * s
        for frac in (0.0, 0.36, 0.70, 1.0):
            pts21.append([bx + dx * frac, by + dy * frac])

    if extra_stub:
        # 6th stub digit sticking out behind the thumb
        sx0, sy0, sx1, sy1 = 100 * s, 184 * s, 60 * s, 174 * s
        sw = max(3, round(12 * s))
        d.line([(sx0, sy0), (sx1, sy1)], fill=skin, width=sw)
        d.ellipse([sx1 - sw * 0.45, sy1 - sw * 0.45, sx1 + sw * 0.45, sy1 + sw * 0.45], fill=skin)

    if ghost_sliver:
        # Faint detached finger sliver floating near the fingertips on the backdrop
        faint = tuple(int(round(0.75 * b + 0.25 * c)) for b, c in zip(bg, skin))
        d.line([(184 * s, 82 * s), (194 * s, 114 * s)], fill=faint, width=max(2, round(4 * s)))

    if outline:
        arr = np.asarray(im).copy()
        from scipy import ndimage as ndi

        fg = np.abs(arr.astype(int) - np.array(bg)).max(axis=2) > 10
        ring = ndi.binary_dilation(fg, iterations=3) & ~fg
        arr[ring] = (45, 35, 35)
        im = Image.fromarray(arr)

    return im, pts21


def make_detector(pts21, *, confidence=0.94, flip_jitter=0.0):
    """Build a deterministic offline detector callable for unit testing without MediaPipe."""
    base = np.asarray(pts21, dtype=float)

    def detect(rgb):
        h, w = rgb.shape[:2]
        comp = hand_check.hand_component(rgb)
        if comp is None:
            return []
        scale = w / 256.0
        pts = base * scale
        # Thumb tip is at (52*s, 128*s) when unflipped, and at (w - 52*s, 128*s) when flipped
        ty = int(np.clip(round(128 * scale), 0, h - 1))
        tx_l = int(np.clip(round(56 * scale), 0, w - 1))
        tx_r = int(np.clip(w - 1 - tx_l, 0, w - 1))
        is_flipped = float(comp["dev"][ty, tx_r]) > float(comp["dev"][ty, tx_l])
        if is_flipped:
            out_pts = np.column_stack([w - pts[:, 0] + flip_jitter * w, pts[:, 1]])
        else:
            out_pts = pts.copy()
        return [{"keypoints": out_pts.tolist(), "confidence": confidence, "handedness": "Left"}]

    return detect


class HandCheckAndRepairTests(unittest.TestCase):
    def setUp(self):
        tmp_base = ROOT / "data/artpipe/tmp"
        tmp_base.mkdir(parents=True, exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(dir=tmp_base)
        self.root = Path(self.tmp.name)
        self.dest = self.root / "out"
        self.dest.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def save(self, name, im):
        p = self.root / name
        im.save(p)
        return str(p)

    def test_hand_landmarker_lookup_uses_configured_search_order(self):
        import paths

        extra = self.root / "extra"
        runtime = self.root / "runtime"
        checkout = self.root / "checkout"
        with (patch.dict(os.environ, {"ARTPIPE_EXTRA_MODELS": os.pathsep.join(map(str, (extra, extra, runtime / "models")))}),
              patch.multiple(paths, runtime_home=runtime, code_root=checkout)):
            self.assertEqual(hand_check.model_dirs(), [extra, runtime / "models", checkout / "models"])
            with self.assertRaisesRegex(FileNotFoundError, "mediapipe/hand_landmarker.task not found"):
                hand_check.find_hand_landmarker_model()
            for folder in (extra, runtime / "models"):
                fake = folder / "mediapipe/hand_landmarker.task"
                fake.parent.mkdir(parents=True)
                fake.touch()
            self.assertEqual(hand_check.find_hand_landmarker_model(), extra / "mediapipe/hand_landmarker.task")

    def test_mediapipe_adapter_maps_padded_and_mirrored_coordinates(self):
        adapter = hand_check.MediaPipeDetector.__new__(hand_check.MediaPipeDetector)
        adapter._mp = SimpleNamespace(Image=Mock(side_effect=lambda **attrs: attrs), ImageFormat=SimpleNamespace(SRGB="rgb"))
        adapter._landmarker = Mock()
        adapter._landmarker.detect.return_value = SimpleNamespace(
            hand_landmarks=[[SimpleNamespace(x=.25, y=.75), SimpleNamespace(x=.5, y=.5)]],
            handedness=[[SimpleNamespace(score=.924, category_name="Left")]],
        )
        rgb = np.full((80, 120, 3), (30, 50, 70), dtype=np.uint8)
        rgb[20:60, 30:90] = (203, 179, 155)
        self.assertEqual(adapter.detect_padded(rgb, .25, 90), [{
            "keypoints": [[15., 70.], [60., 40.]], "confidence": .924, "handedness": "Left",
        }])
        sent = adapter._landmarker.detect.call_args.args[0]
        self.assertEqual(sent["image_format"], "rgb")
        self.assertEqual(sent["data"].shape, (60, 90, 3))
        np.testing.assert_array_equal(sent["data"][[0, 30], [0, 45]], [[30, 50, 70], [203, 179, 155]])

        wide = np.tile(rgb, (7, 5, 1))
        detections = [
            [{"keypoints": [[180., 300.]], "confidence": .97}],
            [{"keypoints": [[420., 299.]], "confidence": .96, "handedness": "Right"}],
            [{"keypoints": [[181., 301.]], "confidence": .99}],
        ]
        with patch.object(adapter, "detect_padded", side_effect=detections) as detect:
            result = adapter.detect(wide)
        self.assertEqual(result, {"orig": detections[0], "hires": detections[2], "flip": [
            {"keypoints": [[180., 299.]], "confidence": .96, "handedness": "Right"},
        ]})
        self.assertEqual([call.args[1:] for call in detect.call_args_list], [(.25, 512), (.25, 512), (.05, 600)])
        np.testing.assert_array_equal(detect.call_args_list[1].args[0], wide[:, ::-1])

    def test_pose_formats_keep_crop_centres_and_aggregate_failures(self):
        image = np.full((100, 200, 3), [140, 150, 160], dtype=np.uint8)
        image[15:20, 5:10] = [50, 100, 180]
        pose = {"pixels": {"l_elbow": [25, 15, 1], "l_wrist": [5, 15, 1],
                           "r_elb": [100, 40], "r_wri": [120, 40]}, "figure_height": 100.}
        self.assertEqual(hand_check._arm_joints(pose, "l", (200, 100)), ([25, 15], [5, 15], 100.))
        self.assertEqual(hand_check._arm_joints(pose, "r", (200, 100)), ([100, 40], [120, 40], 100.))
        coco = [[0., 0., 0]] * 18
        coco[6], coco[7] = [1.5, .5, .98], [1.25, .25, .94]
        self.assertEqual(hand_check._arm_joints(coco, "l", (200, 100)), ([300., 50.], [250., 25.], 86.))
        crop, direction, bounds = hand_check.crop_from_pose(image, pose, "l")
        self.assertEqual((crop.shape, direction, bounds), ((64, 64, 3), [-1., 0.], [-32, -17, 32, 47]))
        np.testing.assert_array_equal(crop[32, 37], [50, 100, 180])
        np.testing.assert_array_equal(crop[0, 0], [140, 150, 160])
        more = dict(pose, figure_height=560.)
        _, direction, bounds = hand_check.crop_from_pose(image, more, "r")
        self.assertEqual((direction, bounds), ([1., 0.], [102, -3, 188, 83]))
        with patch.object(hand_check, "measure", side_effect=[
            {"ok": None, "rank_score": .1234, "cannot_judge_reason": "covered"},
            {"ok": False, "rank_score": 4.4733, "failed": ["missing digit"]},
        ]):
            merged = hand_check.measure_pose_hands(image, pose)
        self.assertFalse(merged["ok"])
        self.assertEqual(merged["failed"], {"r": ["missing digit"]})
        self.assertEqual(merged["cannot_judge"], {"l": "covered"})
        self.assertEqual(merged["rank_score"], 2.298)
        self.assertEqual(merged["hands"]["l"]["crop_box"], [-32, -17, 32, 47])

    def test_hand_check_cli_serializes_one_result_with_pose_and_both_sides(self):
        image = self.save("fixture.png", Image.new("RGB", (16, 16), "white"))
        pose = self.root / "pose.json"
        pose.write_text(json.dumps({"fixture": True}))
        out = self.root / "hand.json"
        result = {"ok": False, "failed": {"l": ["missing digit"]}}
        stream = io.StringIO()
        with patch.object(hand_check, "measure_pose_hands", return_value=result) as measure, redirect_stdout(stream):
            status = hand_check.main([image, "--pose", str(pose), "--side", "both", "--out", str(out)])
        self.assertEqual(status, 1)
        self.assertEqual(measure.call_args.args[1], {"fixture": True})
        self.assertEqual(measure.call_args.kwargs["sides"], ("l", "r"))
        self.assertEqual(json.loads(stream.getvalue()), result)
        self.assertEqual(out.read_text(), stream.getvalue())

    def test_background_colour_segmentation_and_medial_axis_measurements(self):
        border = np.arange(8*10*3, dtype=np.uint8).reshape(8, 10, 3) * 3
        np.testing.assert_array_equal(hand_check.border_bg(border), [99.5, 102.5, 105.5])
        self.assertAlmostEqual(hand_check.border_spread(border), .44764325, places=6)
        tones = np.array([[[130, 60, 67], [130, 60, 90], [236, 196, 176], [200, 200, 200], [54, 43, 35]]], dtype=np.uint8)
        np.testing.assert_array_equal(hand_check.skin_mask(tones), [[True, False, True, False, False]])
        blank = np.full((32, 32, 3), 175, dtype=np.uint8)
        self.assertIsNone(hand_check.hand_component(blank))
        self.assertEqual(hand_check.medial_axis_detector(blank), {
            "digit_count": 0, "digit_tips": [], "extra_stubs": 0, "sliver_spurs": 0,
            "ghost_sliver_px": 0, "ghost_limit": 16, "hand_outline": 0.,
        })
        im, points = draw_synthetic_hand()
        pix, pts = np.asarray(im), np.array(points)
        comp = hand_check.hand_component(im)
        self.assertEqual(comp["palm_xy"], (130., 168.))
        self.assertAlmostEqual(comp["palm_r"], 34.713109915, places=8)
        self.assertEqual((int(comp["mask"].sum()), int(comp["inner"].sum())), (10307, 46656))
        detector_report = hand_check.medial_axis_detector(pix, comp=comp, wrist_xy=pts[0], forward_dir=[0., -1.],
                                                           tip_points=pts[[4, 8, 12, 16, 20]])
        self.assertEqual(detector_report, {"digit_count": 5, "digit_tips": [[127., 49.], [165., 60.], [86., 62.],
                                                                          [197., 86.], [51., 127.]],
                                           "extra_stubs": 0, "sliver_spurs": 0, "ghost_sliver_px": 0, "ghost_limit": 16,
                                           "hand_outline": 0., "wrist_kink": .0749})
        for skin, expected_glove, count, pos in ((SKIN, False, 23248, (123., 106.)),
                                                  ((40, 35, 35), True, 6111, (130., 168.))):
            with self.subTest(skin=skin):
                image, pts = draw_synthetic_hand(skin=skin)
                chosen, gloved = hand_check.seeded_hand_component(np.asarray(image), np.asarray(pts))
                self.assertEqual(gloved, expected_glove)
                self.assertEqual(chosen["palm_xy"], pos)
                self.assertEqual(int(chosen["mask"].sum()), count)

    def test_cannot_judge_reasons_keep_confidence_and_rejection_distinct(self):
        image, points = draw_synthetic_hand()
        pts = np.asarray(points)
        pixel = np.asarray(image)

        def body(points, confidence):
            record = {"keypoints": points.tolist(), "confidence": confidence}
            return lambda _: {"orig": [record], "flip": [record]}

        low = hand_check.measure(pixel, detector=body(pts/4, .7427))
        self.assertIsNone(low["ok"])
        self.assertEqual(low["verdict"], "cannot_judge")
        self.assertEqual(low["cannot_judge_reason"], "hand_too_small(37.5px)")
        self.assertEqual((low["confidence"], low["flip_error"], low["failed"], low["advisory"]), (.743, 0., [], []))
        self.assertEqual((low["ghost_limit"], low["tip_separations"], low["keypoints"][0]), (16, {}, [32., 49.5]))
        with patch.object(hand_check, "border_spread", return_value=.14):
            self.assertEqual(hand_check.measure(pixel, detector=body(pts, .4123))["cannot_judge_reason"],
                             "low_detector_confidence(0.41)")
        comp = hand_check.hand_component(pixel)
        for gloved, reason in ((True, "gloved_or_covered_hand"), (False, "flat_unshaded_hand_style(l_iqr=0.00)")):
            with (self.subTest(gloved=gloved), patch.object(hand_check, "border_spread", return_value=.14),
                  patch.object(hand_check, "seeded_hand_component", return_value=(comp, gloved))):
                self.assertEqual(hand_check.measure(pixel, detector=body(pts, .94127))["cannot_judge_reason"], reason)
        miss = hand_check.measure(pixel, detector=lambda _: [], limits={"allow_cannot_judge": False},
                                  second_detector=lambda *a, **k: {"digit_count": 4, "ghost_sliver_px": 3,
                                                                  "ghost_limit": 16, "hand_outline": .1})
        self.assertEqual((miss["ok"], miss["verdict"], miss["failed"], miss["second_finger_count"]),
                         (False, "reject", ["primary_no_hand"], 4))
        with patch.object(hand_check, "seeded_hand_component", return_value=(None, False)):
            empty = hand_check.measure(np.zeros_like(pixel), detector=body(pts, .94127), limits={"allow_cannot_judge": False})
        self.assertEqual((empty["ok"], empty["failed"], empty["confidence"], empty["ghost_limit"]), (False, ["no_hand_skin"], .941, 16))

    def test_infer_arm_from_mask_scales_at_256_1024_and_4096(self):
        import hand_repair
        for side in (256, 1024, 4096):
            h = max(64, side // 16)
            rgb = np.full((h, side, 3), (30, 40, 60), dtype=np.uint8)
            mid_y = h // 2
            hand_w = max(12, round(0.06 * side))
            gap = max(2, round(0.01 * side))
            hx0 = side // 2
            # Forearm skin to the left of the hand mask across a 1% cuff gap.
            rgb[mid_y - h // 4:mid_y + h // 4, hx0 - gap - hand_w:hx0 - gap] = (210, 165, 135)
            mask = np.zeros((h, side), dtype=np.uint8)
            mask[mid_y - h // 4:mid_y + h // 4, hx0:hx0 + hand_w] = 255
            elbow, wrist, hand_len = hand_repair._infer_arm_from_mask(rgb, Image.fromarray(mask, "L"))
            self.assertLess(elbow[0], wrist[0], f"side={side}: failed to find left forearm")
            self.assertGreater(hand_len, 0)

    def test_rank_preserves_exact_ratios_and_high_confidence_tip_measurements(self):
        image, points = draw_synthetic_hand()
        pts = np.array(points)
        high = pts.copy()
        high[8] = [79., 48.]
        detector = lambda _: {"orig": [{"keypoints": pts, "confidence": .94127}],
                              "flip": [{"keypoints": pts + [2.5, 0], "confidence": .94}],
                              "hires": [{"keypoints": high, "confidence": .5}]}
        second = lambda *args, **kwargs: {"digit_count": 5, "ghost_sliver_px": 16, "ghost_limit": 16,
                                          "hand_outline": .127, "wrist_kink": .19}
        report = hand_check.measure(image, detector=detector, second_detector=second)
        self.assertEqual((report["verdict"], report["confidence"], report["flip_error"], report["rank_score"]),
                         ("reject", .941, .039, 4.011))
        self.assertEqual(report["finger_ratios"], {"thumb": .823, "index": .956, "middle": 1., "ring": .954, "little": .858})
        self.assertEqual(report["tip_separations"], {"thumb-index": 1.319, "index-middle": .766, "middle-ring": .618, "ring-little": .654})
        self.assertEqual((report["failed"], report["advisory"], report["mid_over_palm"]),
                         (["ghost_sliver(px=16/16,spurs=0)"], ["hand_outline(0.127)"], 1.344))
        strict = hand_check.measure(image, detector=detector, second_detector=second, limits={
            "max_flip_error": .02, "max_outline": .08, "outline_blocks": True, "max_wrist_kink": .1,
        })
        self.assertEqual(strict["failed"], ["detector_flip_disagree(0.04)", "ghost_sliver(px=16/16,spurs=0)",
                                            "hand_outline(0.127)", "wrist_kink(0.190)"])

    def test_rank_preserves_bent_digits_landmark_choice_and_exact_limits(self):
        im, points = draw_synthetic_hand()
        pts = np.array(points)
        pts[10] += [-9., 6.]
        pts[18] += [8., -1.]
        alt = pts.copy()
        alt[9] = [12., 8.]
        selected, rejected = ({"keypoints": p, "confidence": .92} for p in (pts, alt))
        detector = lambda _: {"orig": [rejected, selected], "flip": [rejected, selected]}
        second = Mock(return_value={"digit_count": 5, "ghost_limit": 16})
        report = hand_check.measure(im, detector=detector, second_detector=second)
        lengths = {digit: sum(math.dist(pts[i], pts[i + 1]) for i in range(start, start + 3))
                   for digit, start in zip(("thumb", "index", "middle", "ring", "little"), (1, 5, 9, 13, 17))}
        palm = math.dist(pts[0], pts[9])
        margin = float(np.linalg.norm(pts[12] - pts[16]) / np.linalg.norm(pts[9] - pts[0]))
        ratio = lengths["middle"] / palm
        self.assertEqual(report["finger_ratios"], {d: round(n / lengths["middle"], 3) for d, n in lengths.items()})
        self.assertEqual(report["keypoints"], [[round(x, 2), round(y, 2)] for x, y in pts])
        self.assertEqual(report["min_finger_sep"], round(min(math.dist(pts[a], pts[b]) / palm
                                                             for a, b in ((8, 12), (12, 16), (16, 20))), 3))
        self.assertEqual((report["flip_error"], report["hand_outline"]), (0., 0.))
        np.testing.assert_allclose(second.call_args.kwargs["forward_dir"], (pts[9] - pts[0]) / palm)
        strict = hand_check.measure(im, detector=detector, second_detector=second, limits={
            "max_outline": None, "min_finger_sep": margin, "mid_over_palm": (0., ratio),
            "min_ratios": {"little": report["finger_ratios"]["little"]}, "min_joints_on_hand": 22,
        })
        self.assertIn("keypoints_off_hand(21/21,tips=5/5)", strict["failed"])
        self.assertFalse(any(reason.startswith(("mid_over_palm", "finger_length_ratio")) for reason in strict["failed"]))
        self.assertEqual(strict["finger_count"], 5)
        default = hand_check.measure(im, detector=detector, second_detector=second, limits={
            "max_outline": .1, "min_finger_sep": margin, "mid_over_palm": (0., ratio),
            "min_ratios": {"little": report["finger_ratios"]["little"]}, "min_joints_on_hand": 22,
        })
        self.assertEqual(default["rank_score"], strict["rank_score"])

    def test_background_colour_compact_masks_and_ghost_radius_boundaries(self):
        rgba = np.full((4, 4, 4), [210, 220, 230, 255], dtype=np.uint8)
        rgba[1, 2, :3] = [215, 161, 134]
        comp = hand_check.hand_component(rgba)
        self.assertEqual((comp["palm_xy"], comp["palm_r"], int(comp["mask"].sum())), ((2., 1.), 1., 1))
        self.assertTrue(comp["inner"].all())
        np.testing.assert_array_equal(comp["bg"], [210, 220, 230])
        rgb = np.full((50, 70, 3), 220, dtype=np.uint8)
        rgb[15:25, 32:42] = SKIN
        rgb[15:25, 58:68] = SKIN
        result = hand_check.hand_component(rgb)
        self.assertEqual(result["palm_xy"], (36., 19.))
        self.assertEqual(int(result["mask"].sum()), 100)
        mask = np.zeros((40, 40), dtype=bool)
        mask[10:28, 10:16] = True
        bg = np.array([235., 200., 185.])
        pixels = np.broadcast_to(bg, (40, 40, 3)).astype(np.uint8).copy()
        pixels[12, 19] = [249, 200, 185]  # radius 4
        pixels[14, 20] = [248, 200, 185]  # radius 5
        pixels[16, 19] = [250, 220, 185]  # distance 25 in RGB
        pixels[17, 9] = [135, 160, 20]  # dark outline within the ring
        dev = np.abs(pixels - bg).max(axis=2)
        comp = {"mask": mask, "dist": np.zeros_like(dev), "inner": np.ones_like(mask), "bg": bg,
                "dev": dev, "palm_r": 4., "palm_xy": (12., 19.)}
        report = hand_check.medial_axis_detector(pixels, comp=comp, wrist_xy=(12, 19),
                                                   limits={"ghost_area_frac": 1.2, "min_ghost_px": 0})
        self.assertEqual((report["ghost_sliver_px"], report["ghost_limit"], report["hand_outline"]),
                         (1, 19, .0064))
        empty = np.zeros_like(mask)
        report = hand_check.medial_axis_detector(pixels, comp={**comp, "mask": empty})
        self.assertEqual((report["digit_count"], report["wrist_kink"]), (0, 0.))

    def test_cannot_judge_uses_component_limits_and_keeps_full_fallback_shape(self):
        im, points = draw_synthetic_hand()
        base = np.asarray(points)
        precise = base + [.123, .456]
        args = {"ghost_limit": 32, "digit_count": 3, "ghost_sliver_px": 5, "hand_outline": .1234}
        doc = hand_check._cannot_judge_result("fixture", hand_check.DEFAULTS, sec=args, pts=precise)
        self.assertEqual((doc["ghost_limit"], doc["second_finger_count"], doc["ghost_sliver_px"]), (32, 3, 5))
        self.assertEqual(doc["keypoints"][0], [128.12, 198.46])
        second = Mock(return_value=dict(args, digit_count=1))
        with patch.object(hand_check, "border_spread", return_value=.08):
            result = hand_check.measure(im, detector=lambda _: [], second_detector=second)
        self.assertEqual((result["ok"], result["failed"], result["second_finger_count"]), (False, ["primary_no_hand"], 1))
        empty = Image.new("RGB", (64, 64), "white")
        miss = hand_check.measure(empty, detector=lambda _: [], limits={"allow_cannot_judge": False})
        self.assertEqual((miss["tip_separations"], miss["ghost_limit"]), ({}, 16))

        record = {"keypoints": base, "confidence": .91}
        with patch.object(hand_check, "seeded_hand_component", return_value=(None, False)):
            absent = hand_check.measure(empty, detector=lambda _: {"orig": [record]}, limits={"allow_cannot_judge": False})
        self.assertEqual((absent["verdict"], absent["finger_count"], absent["finger_ratios"]),
                         ("reject", 0, {d: 0. for d in ("thumb", "index", "middle", "ring", "little")}))

    def test_pose_formats_ignore_confidence_for_zero_origin_and_keep_raw_pixels(self):
        points = [[0., 0., 0.]] * 18
        points[3], points[4] = [0., .5, 2.0], [.25, 0., 20.0]
        self.assertEqual(hand_check._arm_joints(points, "r", (120, 80)), ([0., 40.], [30., 0.], 68.8))
        points[3], points[4] = [12., 52.5, .91], [16., 71., .85]
        self.assertEqual(hand_check._arm_joints({"keypoints": points, "figure_height": 75}, "r", (120, 80)),
                         ([12., 52.5], [16., 71.], 75.))

    def test_cannot_judge_applies_knuckle_gate_to_best_centered_landmarks(self):
        im, points = draw_synthetic_hand()
        rgb = np.asarray(im).copy()
        points = np.asarray(points)
        centered = points.copy()
        centered[5] = [111, 133]
        centered[17] = [144, 135]
        far_x = centered + [99, 0]
        far_y = centered + [0, 148]
        comp = hand_check.hand_component(rgb)
        yy, xx = np.indices(rgb.shape[:2])
        rgb[comp["mask"] & ((xx + yy) % 2 == 0)] = [180, 120, 115]
        det = lambda _: {
            "orig": [{"keypoints": p, "confidence": c} for p, c in ((far_x, .81), (far_y, .82), (centered, .921))],
            "flip": [{"keypoints": centered, "confidence": .92}],
        }
        sec = Mock(return_value={"digit_count": 5, "ghost_limit": 20})
        with (patch.object(hand_check, "border_spread", return_value=.15),
              patch.object(hand_check, "seeded_hand_component", return_value=(comp, False))):
            rejected = hand_check.measure(rgb, detector=det, second_detector=sec,
                                          limits={"min_knuckle_width_ratio": .6})
            checked = hand_check.measure(rgb, detector=det, second_detector=sec)
        self.assertEqual(rejected["cannot_judge_reason"], "curled_or_foreshortened(kw=0.52,mp=1.34)")
        self.assertEqual((checked["confidence"], checked["isolated_backdrop"], checked["flip_error"]), (.921, False, 0.))
        self.assertEqual((checked["verdict"], checked["failed"]), ("accept", []))
        sec.assert_called_once()

    def test_rank_preserves_flip_cap_and_marker_when_only_intermediate_joint_touches(self):
        im, points = draw_synthetic_hand()
        pts = np.array(points)
        pts[8] = [-1.25, 47.12345]
        sec = lambda *args, **kw: {"digit_count": 5, "ghost_limit": 16}
        flip = pts + [123, 0]
        record = {"keypoints": pts, "confidence": .95}
        det = lambda _: {"orig": [record], "flip": [{"keypoints": flip, "confidence": .95}]}
        result = hand_check.measure(im, detector=det, second_detector=sec, limits={"max_flip_error": 3})
        self.assertEqual((result["rank_score"], result["flip_error"], result["min_finger_sep"]), (9.132, 1.922, .618))
        self.assertEqual(result["keypoints"][8], [-1.25, 47.12])
        self.assertNotIn("keypoints_off_hand(20/21,tips=4/5)", result["failed"])
        self.assertEqual(result["finger_count"], 5)

    def test_background_colour_seeded_border_points_and_glove_contrast(self):
        from scipy import ndimage

        # A landmark on the upper-left pixel samples only the two in-bounds rows/columns.
        rgb = np.full((16, 16, 3), [225, 225, 225], dtype=np.uint8)
        lab = np.empty_like(rgb)
        lab[:] = [125, 128, 128]
        lab[0, :, 0] = 100
        lab[1, :, 0] = 100
        pts = np.zeros((21, 2))
        pts[[4, 8, 12, 16, 20], :] = (0., 5.)
        with patch("cv2.cvtColor", return_value=lab):
            result, covered = hand_check.seeded_hand_component(rgb, pts)
        self.assertFalse(covered)  # Lightness difference is exactly 25 Lab units.
        self.assertEqual(int(result["mask"].sum()), 22)
        lab[2:, :, 0] = 126
        with patch("cv2.cvtColor", return_value=lab):
            result, covered = hand_check.seeded_hand_component(rgb, pts)
        self.assertTrue(covered)
        self.assertEqual(int(result["mask"].sum()), 22)

        lab[0, :, 0] = 80
        lab[1:3, :, 0] = 120
        with patch("cv2.cvtColor", return_value=lab):
            _, covered = hand_check.seeded_hand_component(rgb, pts)
        self.assertTrue(covered)

        # Components near border landmarks are retained when they touch the clipped sample window.
        lab[3:, :, 0] = 150
        lab[2, :, 0] = 100
        labels = np.zeros(rgb.shape[:2], dtype=int)
        labels[2, 3] = 1
        labels[3, 2] = 2
        with patch("cv2.cvtColor", return_value=lab), patch.object(ndimage, "label", return_value=(labels, 2)):
            result, _ = hand_check.seeded_hand_component(rgb, np.zeros((21, 2)))
        self.assertIsNone(result)

    def test_background_colour_medial_border_and_ghost_component_geometry(self):
        from scipy.ndimage import distance_transform_edt

        shape = (40, 40)
        bg = np.array([100., 100., 100.])
        rgb = np.broadcast_to(bg, (*shape, 3)).astype(np.uint8).copy()
        mask = np.zeros(shape, dtype=bool)
        mask[10:30, 21:35] = True
        rgb[15, 26] = [110, 100, 100]
        rgb[17, 17] = [134, 100, 100]
        rgb[19, 37:40] = [124, 100, 100]
        d = np.where(mask, 1., 0.)
        d[15, 26] = 4.
        comp = {"mask": mask, "dist": d, "inner": np.ones(shape, dtype=bool), "bg": bg,
                "dev": np.abs(rgb - bg).max(2), "palm_xy": (26., 17.), "palm_r": 6.}
        report = hand_check.medial_axis_detector(rgb, comp=comp)
        self.assertEqual(report["ghost_sliver_px"], 1)  # only the interior island survives
        self.assertEqual(report["ghost_limit"], 16)

        shape = (32, 32)
        line = np.zeros(shape, dtype=bool)
        line[16, 8:28] = True
        mask = np.zeros(shape, dtype=bool)
        mask[15:18, 7:32] = True
        bg = np.array([225., 225., 225.])
        rgb = np.broadcast_to(bg, (*shape, 3)).astype(np.uint8).copy()
        rgb[mask] = SKIN
        comp = {"mask": mask, "dist": distance_transform_edt(mask), "inner": np.ones(shape, dtype=bool), "bg": bg,
                "dev": np.abs(rgb - bg).max(2), "palm_xy": (16., 16.), "palm_r": 10.}
        with patch("skimage.morphology.skeletonize", return_value=line):
            report = hand_check.medial_axis_detector(rgb, comp=comp, wrist_xy=(16, 16), forward_dir=(1, 0))
        self.assertEqual(report["digit_tips"], [])
        line[16, 28:32] = True
        with patch("skimage.morphology.skeletonize", return_value=line):
            report = hand_check.medial_axis_detector(rgb, comp=comp, wrist_xy=(31, 16), forward_dir=(-1, 0))
        self.assertEqual(report["digit_tips"], [[8., 16.]])

    def test_rank_preserves_terminal_clipping_and_three_decimal_separation(self):
        im, points = draw_synthetic_hand()
        pts = np.array(points)
        pts[8, 0] = 260.65
        pts[12, 1] -= .25
        result = hand_check.measure(im, detector=lambda _: {"orig": [{"keypoints": pts, "confidence": .93}]},
                                    second_detector=lambda *a, **k: {"digit_count": 5, "ghost_limit": 16})
        palm = math.dist(pts[0], pts[9])
        minimum = min(math.dist(pts[a], pts[b]) / palm for a, b in ((8, 12), (12, 16), (16, 20)))
        self.assertEqual(result["min_finger_sep"], round(minimum, 3))
        self.assertEqual(result["finger_count"], 5)
        self.assertEqual(result["joints_on_hand"], 20)

    def test_background_colour_wrist_kink_uses_internal_rows_and_forward_bins(self):
        from scipy.ndimage import distance_transform_edt

        y, x = np.indices((75, 40))
        background = np.array([230., 230., 230.])
        for offset, palm, left, right, wrist, expected in (
            (0, 12., 4, 34, 24, .145), (0, 12., 4, 34, 40, .225), (3, 90., 13, 21, 50, .0222),
        ):
            with self.subTest(wrist=wrist):
                lower = left + ((y + offset) // 4) % 3
                upper = right - ((y + offset) // 5) % 3
                mask = (x >= lower) & (x <= upper) & (y >= 5) & (y < 70)
                rgb = np.where(mask[..., None], SKIN, background).astype(np.uint8)
                comp = {"mask": mask, "dist": distance_transform_edt(mask), "inner": np.ones_like(mask),
                        "bg": background, "dev": np.abs(rgb - background).max(2),
                        "palm_xy": (20., wrist), "palm_r": palm}
                scored = hand_check.medial_axis_detector(rgb, comp=comp, wrist_xy=(20, wrist), forward_dir=(0, 0))
                self.assertEqual(scored["wrist_kink"], expected)

    def test_background_colour_medial_branches_stop_at_the_palm_and_use_radius_quartile(self):
        from scipy import ndimage

        mask = np.zeros((32, 32), dtype=bool)
        mask[12:21, 5:25] = True
        line = np.zeros_like(mask)
        line[16, 7:22] = True
        rgb = np.where(mask[..., None], SKIN, [225, 225, 225]).astype(np.uint8)
        bg = np.array([225., 225., 225.])
        comp = {"mask": mask, "dist": ndimage.distance_transform_edt(mask), "inner": np.ones_like(mask),
                "bg": bg, "dev": np.abs(rgb - bg).max(2), "palm_xy": (15., 16.), "palm_r": 10.}
        radii = np.full(mask.shape, 2.)
        radii[16, 7] = 7.3
        with (patch("skimage.morphology.skeletonize", return_value=line),
              patch.object(ndimage, "distance_transform_edt", return_value=radii)):
            report = hand_check.medial_axis_detector(rgb, comp=comp, wrist_xy=(29, 16), forward_dir=(-1, 0))
        self.assertEqual(report["digit_tips"], [[21., 16.]])
        self.assertEqual(report["digit_count"], 1)

        # The quartile includes samples from thin and broad parts of the same branch.
        line[:] = False
        line[16, 7:12] = True
        radii[16, 7:12] = [2., 2., 3., 5.8, 7.]
        with (patch("skimage.morphology.skeletonize", return_value=line),
              patch.object(ndimage, "distance_transform_edt", return_value=radii)):
            report = hand_check.medial_axis_detector(rgb, comp=comp, wrist_xy=(8, 16), forward_dir=(1, 0))
        self.assertEqual(report["digit_tips"], [[11., 16.]])

    def test_rank_preserves_chain_sampling_on_style_and_at_crop_boundary(self):
        im, points = draw_synthetic_hand()
        rgb = np.asarray(im)
        comp = hand_check.hand_component(rgb)
        for boundary in (False, True):
            pts = np.array(points)
            visible = comp["mask"].copy()
            if boundary:
                visible[-1, 36] = True
                pts[6:9] = [41., 255.]
            else:
                pts[7] = [128., 42.]
            rec = {"keypoints": pts}
            with (patch.object(hand_check, "border_spread", return_value=.15),
                  patch.object(hand_check, "seeded_hand_component", return_value=({**comp, "mask": visible}, False))):
                report = hand_check.measure(rgb, detector=lambda _: {"orig": [rec], "flip": [rec]},
                                            limits={"allow_cannot_judge": False}, wrist_dir=(0, 1),
                                            second_detector=lambda *a, **kw: {"digit_count": 5, "ghost_limit": 16})
            self.assertFalse(any(reason.startswith("missing_finger_skin") for reason in report["failed"]))
            self.assertEqual(report["finger_count"], 5)

    def test_hand_check_rejects_known_bad_defects_and_accepts_clean_five_finger_hand(self):
        # 1. Known-bad 4-digit (missing ring finger) fails first on both detectors
        bad_4digit, pts_4 = draw_synthetic_hand(drop_fingers=("ring",))
        res_4 = hand_check.measure(bad_4digit, wrist_dir=[0, -1], detector=make_detector(pts_4))
        self.assertFalse(res_4["ok"])
        self.assertEqual(res_4["finger_count"], 4)
        self.assertEqual(res_4["second_finger_count"], 4)
        self.assertTrue(any(r.startswith("kp_finger_count(4)") for r in res_4["failed"]), res_4["failed"])
        self.assertTrue(any(r.startswith("medial_axis_digits(4<5)") for r in res_4["failed"]), res_4["failed"])

        # 2. Known-bad 6-digit hand with stub behind thumb fails extra_stub_digits
        bad_stub, pts_stub = draw_synthetic_hand(extra_stub=True)
        res_stub = hand_check.measure(bad_stub, wrist_dir=[0, -1], detector=make_detector(pts_stub))
        self.assertFalse(res_stub["ok"])
        self.assertGreaterEqual(res_stub["second_finger_count"], 6)
        self.assertTrue(any(r.startswith("extra_stub_digits") for r in res_stub["failed"]), res_stub["failed"])

        # 3. Known-bad ghost finger sliver fails ghost_sliver
        bad_ghost, pts_ghost = draw_synthetic_hand(ghost_sliver=True)
        res_ghost = hand_check.measure(bad_ghost, wrist_dir=[0, -1], detector=make_detector(pts_ghost))
        self.assertFalse(res_ghost["ok"])
        self.assertTrue(any(r.startswith("ghost_sliver") for r in res_ghost["failed"]), res_ghost["failed"])

        # 4. Known-bad stunted finger length ratio fails finger_length_ratio
        bad_short, pts_short = draw_synthetic_hand(little_scale=0.35)
        res_short = hand_check.measure(bad_short, wrist_dir=[0, -1], detector=make_detector(pts_short))
        self.assertFalse(res_short["ok"])
        self.assertTrue(any("finger_length_ratio(little)" in r for r in res_short["failed"]), res_short["failed"])

        # 5. A dark drawn outline is reported (cel styles draw one) and fails only when asked
        bad_line, pts_line = draw_synthetic_hand(outline=True)
        res_line = hand_check.measure(bad_line, wrist_dir=[0, -1], detector=make_detector(pts_line))
        self.assertTrue(res_line["ok"], res_line["failed"])
        self.assertTrue(any(r.startswith("hand_outline") for r in res_line["advisory"]), res_line["advisory"])
        res_line = hand_check.measure(bad_line, wrist_dir=[0, -1], detector=make_detector(pts_line),
                                      limits={"outline_blocks": True})
        self.assertFalse(res_line["ok"])
        self.assertTrue(any(r.startswith("hand_outline") for r in res_line["failed"]), res_line["failed"])

        # 6. Known-bad mirror-flip disagreement fails detector_flip_disagree
        clean_im, pts_clean = draw_synthetic_hand()
        res_flip = hand_check.measure(
            clean_im, wrist_dir=[0, -1], detector=make_detector(pts_clean, flip_jitter=0.15)
        )
        self.assertFalse(res_flip["ok"])
        self.assertTrue(any(r.startswith("detector_flip_disagree") for r in res_flip["failed"]), res_flip["failed"])

        # 7. Known-bad wrist silhouette notch fails when max_wrist_kink is set
        notched_arr = np.asarray(clean_im).copy()
        notched_arr[208:224, 140:166] = BG  # sharp notch cut into the right side of the wrist shaft
        res_notch = hand_check.measure(
            Image.fromarray(notched_arr),
            wrist_dir=[0, -1],
            limits={"max_wrist_kink": 0.11},
            detector=make_detector(pts_clean),
        )
        self.assertFalse(res_notch["ok"])
        self.assertTrue(any(r.startswith("wrist_kink") for r in res_notch["failed"]), res_notch["failed"])

        # 8. Clean 5-finger hand passes every check (including max_wrist_kink) with high rank_score
        res_ok = hand_check.measure(
            clean_im, wrist_dir=[0, -1], limits={"max_wrist_kink": 0.11}, detector=make_detector(pts_clean)
        )
        self.assertTrue(res_ok["ok"], res_ok["failed"])
        self.assertEqual(res_ok["finger_count"], 5)
        self.assertEqual(res_ok["second_finger_count"], 5)
        self.assertGreater(res_ok["rank_score"], 10.0)

        # 9. Non-flat illustrated crop border + dark sleeve cuff: shaded 5-digit passes, 4-digit fails,
        # while flat unshaded cel, dark-gloved, and foreshortened poses abstain with cannot_judge.
        def make_cluttered_illustrated_crop(*, drop=(), dark_glove=False, foreshortened=False, shaded=True):
            base_skin = (242, 224, 212)
            im, pts = draw_synthetic_hand(256, skin=base_skin, drop_fingers=drop, outline=True)
            arr = np.asarray(im).copy()
            if shaded:
                # Smooth painted shading gradient across the skin pixels so l_iqr >= 3.0 (painted/semi-realistic)
                sk_m = (np.abs(arr.astype(int) - np.array(base_skin)).max(axis=2) <= 4)
                yy = np.linspace(-14.0, 14.0, arr.shape[0], dtype=np.float32)[:, None]
                for c_i in range(3):
                    arr[..., c_i] = np.where(sk_m, np.clip(arr[..., c_i].astype(np.float32) + yy, 0, 255), arr[..., c_i]).astype(np.uint8)
            # Cluttered crop borders (saturated hair on left border, dark clothing on right border, dark sleeve on wrist)
            arr[:, :28] = (120, 70, 190)
            arr[170:, -36:] = (38, 44, 64)
            arr[206:, 92:164] = (36, 36, 42)
            if dark_glove:
                arr[128:208, 92:168] = (32, 32, 38)
            pts_a = np.asarray(pts, float)
            if foreshortened:
                cx_p = pts_a[9, 0]
                pts_a[:, 0] = cx_p + (pts_a[:, 0] - cx_p) * 0.25

            def fixed_det(_rgb):
                orig = [{"keypoints": pts_a.tolist(), "confidence": 0.92, "handedness": "Left"}]
                return {"orig": orig, "flip": orig, "hires": []}

            return Image.fromarray(arr), fixed_det

        ill_ok_im, ill_ok_det = make_cluttered_illustrated_crop()
        res_ill_ok = hand_check.measure(ill_ok_im, wrist_dir=[0, -1], detector=ill_ok_det)
        self.assertTrue(res_ill_ok["ok"], res_ill_ok)
        self.assertFalse(res_ill_ok["isolated_backdrop"])

        ill_bad_im, ill_bad_det = make_cluttered_illustrated_crop(drop=("index",))
        res_ill_bad = hand_check.measure(ill_bad_im, wrist_dir=[0, -1], detector=ill_bad_det)
        self.assertFalse(res_ill_bad["ok"], res_ill_bad)

        flat_cel_im, flat_cel_det = make_cluttered_illustrated_crop(shaded=False)
        res_flat_cel = hand_check.measure(flat_cel_im, wrist_dir=[0, -1], detector=flat_cel_det)
        self.assertIsNone(res_flat_cel["ok"])
        self.assertEqual(res_flat_cel["verdict"], "cannot_judge")

        glove_im, glove_det = make_cluttered_illustrated_crop(dark_glove=True)
        res_glove = hand_check.measure(glove_im, wrist_dir=[0, -1], detector=glove_det)
        self.assertIsNone(res_glove["ok"])
        self.assertEqual(res_glove["verdict"], "cannot_judge")
        self.assertTrue(res_glove["cannot_judge"])

        side_im, side_det = make_cluttered_illustrated_crop(foreshortened=True)
        res_side = hand_check.measure(side_im, wrist_dir=[0, -1], detector=side_det)
        self.assertIsNone(res_side["ok"])
        self.assertEqual(res_side["verdict"], "cannot_judge")

    def test_hand_repair_stops_at_first_pass_and_preserves_backdrop_edge_and_outside(self):
        # Source image has a known-bad 3-finger hand inside a larger 320x320 frame
        bad_crop, pts_bad = draw_synthetic_hand(256, drop_fingers=("index", "ring"))
        good_crop, pts_good = draw_synthetic_hand(256)

        canvas = Image.new("RGB", (320, 320), BG)
        canvas.paste(bad_crop, (32, 32))
        # Forearm continues below the crop so match_edge has an unmasked wrist band
        ImageDraw.Draw(canvas).line([(160, 224), (160, 318)], fill=SKIN, width=34)

        mask = Image.new("L", (320, 320), 0)
        ImageDraw.Draw(mask).ellipse([56, 44, 264, 240], fill=255)

        src_path = self.save("source.png", canvas)
        mask_path = self.save("mask.png", mask)

        # Offline detector maps the 256px hand pasted at (32, 32) onto the 320x320 evaluation frame
        pts_bad_320 = [[p[0] + 32.0, p[1] + 32.0] for p in pts_bad]
        pts_good_320 = [[p[0] + 32.0, p[1] + 32.0] for p in pts_good]

        def offline_detector(rgb):
            h, w = rgb.shape[:2]
            comp = hand_check.hand_component(rgb)
            if comp is None:
                return []
            sec = hand_check.medial_axis_detector(rgb, comp=comp, wrist_xy=[160, 230], forward_dir=[0, -1])
            pts = np.asarray(pts_good_320 if sec["digit_count"] >= 5 else pts_bad_320, dtype=float)
            # Thumb tip is at (32+52, 32+128) = (84, 160) when unflipped
            is_flipped = float(comp["dev"][160, w - 1 - 88]) > float(comp["dev"][160, 88])
            out_pts = np.column_stack([w - pts[:, 0], pts[:, 1]]) if is_flipped else pts
            return [{"keypoints": out_pts.tolist(), "confidence": 0.95, "handedness": "Left"}]

        seen_seeds = []

        def mock_render(graph):
            noise = next(n["inputs"] for n in graph.values() if n["class_type"] == "RandomNoise")
            latent = next(n["inputs"] for n in graph.values() if n["class_type"] == "EmptyFlux2LatentImage")
            # Klein hand_repair attaches input + hand_guide.png as ReferenceLatent nodes
            ref_latents = [n for n in graph.values() if n["class_type"] == "ReferenceLatent"]
            self.assertGreaterEqual(len(ref_latents), 4)  # 2 refs x (pos + neg)
            seed = noise["noise_seed"]
            seen_seeds.append(seed)
            w, h = latent["width"], latent["height"]

            # Seed 10 -> bad 3-finger hand; Seed 11 -> passing 5-finger hand (with darker backdrop + paler skin
            # to verify keep_backdrop and match_edge run during paste!)
            drawn, _ = draw_synthetic_hand(
                256,
                bg=(184, 184, 184),
                skin=(226, 196, 186),
                drop_fingers=("index", "ring") if seed == 10 else (),
            )
            full_sim = Image.new("RGB", (320, 320), (184, 184, 184))
            full_sim.paste(drawn, (32, 32))
            ImageDraw.Draw(full_sim).line([(160, 224), (160, 318)], fill=(226, 196, 186), width=34)
            # Crop to the exact box element_crop requested
            cbox = (0, 0, 320, 320)
            out_im = full_sim.crop(cbox).resize((w, h), Image.Resampling.LANCZOS)
            out_file = self.root / f"raw_{seed}.png"
            out_im.save(out_file)
            return out_file

        job = {
            "goal": "edit",
            "input": src_path,
            "mask": mask_path,
            "prompt": "Redraw the open five-finger hand.",
            "seed": 10,
            "crop_context": 0.35,
            "keep_backdrop": 22,
            "match_edge": 10,
            "ramp": 8,
            "hand_repair": {
                "tries": 4,
                "side": "l",
                "keypoints": {"elbow": [160, 310], "wrist": [160, 230], "hand_length": 96},
                "cleanup": {"flatten": 6, "islands": 80},
            },
        }
        step = main.validate(job)["steps"][0]
        out_path = hand_repair.run(
            step, self.dest, Path, mock_render, visual.visual, "edited.png", detector=offline_detector
        )
        # Seed 10 failed, Seed 11 passed -> stopped immediately without running Seeds 12 or 13!
        self.assertEqual(seen_seeds, [10, 11])
        report = json.loads((self.dest / "hand_repair.json").read_text())
        self.assertTrue(report["ok"])
        self.assertTrue(report["stopped_early"])
        self.assertEqual(report["candidates_run"], 2)
        self.assertEqual(report["selected_seed"], 11)
        self.assertFalse(report["candidates"][0]["ok"])
        self.assertTrue(report["candidates"][1]["ok"])
        self.assertTrue((self.dest / "hand_guide.png").is_file())
        self.assertEqual(json.loads((self.dest / "changes.json").read_text())["outside_changed"], 0)

        out_rgb = np.asarray(Image.open(out_path).convert("RGB")).astype(int)
        cand_win_rgb = np.asarray(Image.open(self.dest / "candidates/try-02-s11/edited.png").convert("RGB")).astype(int)
        self.assertTrue((out_rgb == cand_win_rgb).all())  # no double-ramp degradation
        src_rgb = np.asarray(canvas).astype(int)
        mask_bool = np.asarray(mask) > 0
        self.assertTrue((out_rgb[~mask_bool] == src_rgb[~mask_bool]).all())
        # Backdrop inside mask was restored from 184 back to 200 by keep_backdrop
        self.assertLessEqual(np.abs(out_rgb[60, 80] - 200).max(), 2)

        # Re-running with skip_if_ok=True on the repaired output performs 0 renders
        dest_skip = self.root / "out_skip"
        dest_skip.mkdir()
        seen_seeds.clear()
        skip_step = dict(step, input=str(out_path), hand_repair={**step["hand_repair"], "skip_if_ok": True})
        hand_repair.run(
            skip_step, dest_skip, Path, mock_render, visual.visual, "edited.png", detector=offline_detector
        )
        self.assertEqual(seen_seeds, [])
        skip_rep = json.loads((dest_skip / "hand_repair.json").read_text())
        self.assertTrue(skip_rep["skipped"])
        self.assertEqual(skip_rep["candidates_run"], 0)

    def test_hand_repair_supports_klein_sdxl_and_zimage_preflight_and_dependencies(self):
        im, _ = draw_synthetic_hand(128)
        src = self.save("h.png", im)
        m = Image.new("L", (128, 128), 0)
        m.paste(255, (24, 16, 104, 104))
        mp = self.save("hm.png", m)
        locks = profiles.locks()

        # 1. Klein edit
        k_step = main.validate({
            "goal": "edit", "input": src, "mask": mp, "prompt": "five fingers", "seed": 1, "hand_repair": True,
        })["steps"][0]
        k_graph = comfy_graphs.build(k_step)
        self.assertTrue(any(n["class_type"] == "ReferenceLatent" for n in k_graph.values()))
        self.assertEqual(
            set(steer.runtime_packages([k_step])),
            {"PIL", "numpy", "scipy", "cv2", "skimage", "mediapipe"},
        )

        # 2. SDXL repair (xinsir-union pose ControlNet)
        s_step = main.validate({
            "goal": "repair", "mode": "inpaint", "engine": "sdxl",
            "input": src, "mask": mp, "prompt": "five fingers", "seed": 1,
            "hand_repair": {"tries": 3, "side": "r", "palms": "down"},
        })["steps"][0]
        s_graph = comfy_graphs.build(s_step)
        self.assertTrue(any(n["class_type"] == "SetUnionControlNetType" for n in s_graph.values()))
        self.assertTrue(any(n["class_type"] == "ControlNetApplyAdvanced" for n in s_graph.values()))
        s_deps = steer.dependencies([s_step], locks)
        self.assertIn("SetUnionControlNetType", s_deps["nodes"])
        self.assertTrue(any("xinsir-union" in f["path"] for f in s_deps["files"]))

        # 3. Z-Image repair (ZImageFunControlnet with target pose image)
        z_step = main.validate({
            "goal": "repair", "mode": "inpaint", "engine": "zimage",
            "input": src, "mask": mp, "prompt": "five fingers", "seed": 1,
            "keep_backdrop": 16, "match_edge": 10, "ramp": 8, "crop_context": 0.3,
            "hand_repair": {"tries": 2, "control_strength": 0.85},
        })["steps"][0]
        z_graph = comfy_graphs.build(z_step)
        cn_nodes = [n["inputs"] for n in z_graph.values() if n["class_type"] == "ZImageFunControlnet"]
        self.assertEqual(len(cn_nodes), 1)
        self.assertEqual(cn_nodes[0]["strength"], 0.85)
        self.assertTrue({"image", "inpaint_image", "mask"} <= cn_nodes[0].keys())

        # 4. Invalid options rejected cleanly
        for bad in (
            {"goal": "edit", "input": src, "prompt": "hand", "seed": 1, "hand_repair": True},  # missing mask
            {"goal": "edit", "input": src, "mask": mp, "prompt": "hand", "seed": 1, "hand_repair": {"tries": 0}},
            {"goal": "edit", "input": src, "mask": mp, "prompt": "hand", "seed": 1, "hand_repair": {"unknown": 1}},
            {"goal": "repair", "mode": "inpaint", "engine": "anime", "input": src, "mask": mp, "prompt": "hand",
             "seed": 1, "hand_repair": True},
        ):
            with self.assertRaises(ValueError):
                main.validate(bad)


class HandRepairContractTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.dest = self.root / "out"
        self.dest.mkdir()
        self.rgb = np.full((120, 160, 3), [214, 223, 231], dtype=np.uint8)
        self.mask = Image.new("L", (160, 120))
        ImageDraw.Draw(self.mask).rectangle((34, 23, 103, 76), fill=255)
        self.job = {"kind": "edit", "engine": "klein", "seed": 17, "input": "input.png",
                    "mask": "mask.png", "prompt": "Repair the fingers.", "hand_repair": {}}

    def test_repair_validation_checks_all_forms_and_numeric_boundaries(self):
        self.assertTrue(hand_repair.wanted(self.job))
        self.assertFalse(hand_repair.wanted(dict(self.job, hand_repair=False)))
        opts = hand_repair.options(self.job)
        self.assertEqual((opts["keep_backdrop"], opts["match_edge"], opts["skip_if_ok"]), (16, 12, False))
        for options in (
            {"tries": 1, "seeds": [0, 2**63 - 1], "control_strength": 0},
            {"tries": 16, "control_strength": 2., "keypoints": [[.1, .2, True]] * 18},
            {"keypoints": {"wrist": [12, 32], "elbow": [16, 20], "hand_length": 19}, "cleanup": False},
            {"keypoints": [[.2, .4]] * 21, "cleanup": True},
            {"keypoints": {"pixels": {"l_elb": [1, 2], "l_wri": [1, 4]}}},
        ):
            with self.subTest(options=options):
                self.assertIsNone(hand_repair.validate(dict(self.job, hand_repair=options)))
        for options, error in (
            ({"keypoints": {"elbow": [12, 32], "wrist": [12, 37], "hand_length": 0}}, "hand_length must be positive"),
            ({"keypoints": {}}, "keypoints object needs"),
            ({"keypoints": [[.1]] * 21}, "21-point hand keypoints"),
            ({"keypoints": [[.1, "near"]] * 21}, "21-point hand keypoints"),
            ({"keypoints": [[.2, .3]] * 19}, "must be 21 hand"),
            ({"seeds": [2**63]}, "nonnegative integers"),
            ({"seeds": []}, "nonnegative integers"),
            ({"seeds": (3,)}, "nonnegative integers"),
            ({"side": "left"}, "side must be"),
            ({"cleanup": {"mask": "mask.png"}}, "cleanup takes flatten"),
        ):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, error):
                hand_repair.validate(dict(self.job, hand_repair=options))
        for field in ("tile_size", "pose", "regions", "keypoints", "size"):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "takes batch_size|takes no top-level size"):
                hand_repair.validate(dict(self.job, **{field: [1]}))
        with patch("pose_edits.which", return_value="cpu"):
            with self.assertRaisesRegex(ValueError, "cannot combine with CPU pose_edits"):
                hand_repair.validate(self.job)

    def test_repair_preview_and_guide_follow_engine_capabilities(self):
        job = dict(self.job, references=["first.png"])
        preview = hand_repair.preview_step(job)
        self.assertEqual(preview["references"], ["first.png", "hand_guide.png"])
        self.assertNotIn("hand_repair", preview)
        self.assertNotIn("control", preview)
        self.assertEqual(hand_repair.preview_step(dict(job, engine="qwenedit"))["references"],
                         ["first.png", "hand_guide.png"])
        self.assertEqual(hand_repair.preview_step(dict(job, hand_repair={"control_strength": 0}))["references"],
                         ["first.png"])
        for engine in ("sdxl", "zimage"):
            preview = hand_repair.preview_step(dict(job, kind="repair", engine=engine, hand_repair={"control_strength": .68}))
            self.assertEqual((preview["control"], preview["control_type"], preview["control_strength"]),
                             ("control.png", "pose", .68))
            preview = hand_repair.preview_step(dict(job, kind="repair", engine=engine, control="external.png"))
            self.assertEqual(preview["control"], "external.png")
        self.assertNotIn("control", hand_repair.preview_step(dict(job, kind="repair", engine="anime")))

    def test_repair_target_sources_use_pixels_confidence_and_body_extent(self):
        norm = [[.1, .2, .95]] * 21
        norm[9] = [.3, .5, 2.]
        points, elbow, wrist = hand_repair.target_hand_points(hand_repair.options(dict(
            self.job, hand_repair={"keypoints": norm})), self.rgb, self.mask)
        self.assertEqual((points[9], wrist), ([48., 60.], [16., 24.]))
        np.testing.assert_allclose(elbow, [-54.4, -55.2])
        raw = [[42, 21]] * 21
        raw[1] = [50, 25]
        raw[9] = [30, 10]
        points, elbow, wrist = hand_repair.target_hand_points(hand_repair.options(dict(
            self.job, hand_repair={"keypoints": raw})), self.rgb, self.mask)
        self.assertEqual((points[1], wrist), ([50., 25.], [42., 21.]))
        np.testing.assert_allclose(elbow, [68.4, 45.2])

        def target(keypoints, **options):
            with patch.object(hand_repair, "_aligned_refrig_hand", return_value=[]) as fit:
                _, elbow, wrist = hand_repair.target_hand_points(
                    hand_repair.options(dict(self.job, hand_repair={"keypoints": keypoints, **options})), self.rgb, self.mask)
                side, w, e, length, shape, palms = fit.call_args.args
                self.assertEqual((w, e), (wrist, elbow))
                return side, elbow, wrist, length, shape, palms

        self.assertEqual(target({"pixels": {"l_elb": [10, 12], "l_wri": [16, 27]}, "figure_height": 200}),
                         ("l", [10, 12], [16, 27], 21., "open", "back"))
        self.assertAlmostEqual(target({"pixels": {"l_elb": [10, 12], "l_wri": [16, 27]}, "figure_height": .8})[3],
                               .084)
        self.assertEqual(target({"wrist": [10, 20]}, side="r")[0], "r")
        self.assertEqual(target({"wrist": [10, 20], "elbow": [10, 12], "hand_length": 31}, side="r", shape="fist",
                                palms="forward"), ("r", [10, 12], [10, 20], 31., "fist", "forward"))
        self.assertEqual(target({"wrist": [10, 20], "elbow": [10, 12]})[3], 47.6)
        coco = [[.25, .5, 0]] * 18
        coco[3], coco[4] = [0, .2, .9], [.25, .35, .9]
        coco[:3] = [[.25, .1, .92], [.25, .15, .92], [.25, .55, .92]]
        coco[5] = [.25, .8, .92]
        coco[6] = [.25, 1.1, .1]
        side, elbow, wrist, length, *_ = target(coco, side="r")
        self.assertEqual((side, elbow, wrist), ("r", [0., 24.], [40., 42.]))
        self.assertAlmostEqual(length, .105 * 84 / .88)
        # When six valid body joints span exactly 40% of the canvas, fall back to forearm length.
        coco[0] = [.25, 0, .9]
        coco[2] = [.25, .4, .9]
        coco[5] = [.25, .3, .9]
        self.assertAlmostEqual(target(coco, side="r")[3], .74 * math.hypot(40, 18))
        coco = [[x * 160, y * 120 + 12, c] for x, y, c in coco]
        self.assertAlmostEqual(target(coco, side="r")[3], .74 * math.hypot(40, 18))
        coco[5] = [15., 118., .92]
        self.assertAlmostEqual(target(coco, side="r")[3], .105 * 106 / .88)

    def test_repair_mask_arm_inference_and_projected_guide_geometry(self):
        import refrig
        import cv2

        elbow, wrist, length = hand_repair._infer_arm_from_mask(self.rgb, self.mask)
        np.testing.assert_allclose(wrist, [68.5, 31.1])
        self.assertAlmostEqual(length, 47.6)
        np.testing.assert_allclose(elbow, [68.5, 31.1 - 47.6/.74])
        arm = self.rgb.copy()
        arm[11:23, 65:69] = SKIN
        elbow, wrist, length = hand_repair._infer_arm_from_mask(arm, self.mask)
        self.assertEqual(wrist[0], 66.5)
        self.assertTrue(11.0 <= wrist[1] < 23.0, wrist)
        self.assertGreater(length, 40.0)
        self.assertLess(elbow[1], wrist[1])
        narrow = self.rgb.copy()
        narrow[11:23, 65] = SKIN
        _, narrow_wrist, _ = hand_repair._infer_arm_from_mask(narrow, self.mask)
        self.assertEqual(narrow_wrist[0], 65.0)
        self.assertTrue(11.0 <= narrow_wrist[1] < 23.0, narrow_wrist)
        lengths = [[0., 0.]] * 21
        lengths[9], lengths[12] = [2., 0.], [4., 0.]
        with (patch.object(refrig, "solve", return_value="world") as solve,
              patch.object(refrig, "project", return_value={"r_hand": lengths}) as project):
            out = hand_repair._aligned_refrig_hand("r", [20, 45], [20, 25], 25, "relaxed", "down")
        solve.assert_called_once_with({"arm_angle": 45, "palms": "down", "hands": "relaxed"})
        project.assert_called_once_with("world", yaw=0., size=(1000, 1000), figure_scale=.86)
        np.testing.assert_allclose([out[0], out[9], out[12]], [[20, 45], [20, 57.5], [20, 70]])
        canvas = np.zeros((100, 200, 3), dtype=np.uint8)
        with (patch.object(refrig, "draw", return_value=canvas) as draw,
              patch.object(cv2, "line") as line, patch.object(cv2, "circle") as circle):
            image = hand_repair.render_guide(out, [12, 22], [20, 40], [10, 20, 60, 70], "r", (200, 100))
        self.assertEqual(image.size, (200, 100))
        self.assertEqual(draw.call_args.args[0]["r_hand"][12], [40., 100.])
        self.assertEqual(draw.call_args.args[0]["size"], [200, 100])
        self.assertEqual(line.call_args.args[1:], ((8, 4), (40, 40), (180, 180, 60), 6, cv2.LINE_AA))
        self.assertEqual(circle.call_args.args[1:], ((40, 40), 6, (255, 255, 0), -1, cv2.LINE_AA))

    def test_repair_evaluation_tiles_and_alpha_cleanup(self):
        import pose_edits

        self.rgb[18:32, 12:26] = [11, 23, 42]
        mask = Image.new("L", self.mask.size)
        ImageDraw.Draw(mask).rectangle((10, 10, 28, 32), fill=255)
        out, direction, box = hand_repair._evaluation_crop(self.rgb, mask, {}, [10, 16], [10, 16])
        self.assertEqual((out.shape, direction, box), ((64, 64, 3), [0., 1.], [-12, -10, 52, 54]))
        np.testing.assert_array_equal(out[28, 24], [11, 23, 42])
        np.testing.assert_array_equal(out[0, 0], [214, 223, 231])
        medium = Image.new("L", self.mask.size)
        ImageDraw.Draw(medium).rectangle((12, 12, 131, 71), fill=255)
        out, direction, box = hand_repair._evaluation_crop(self.rgb, medium, {}, [5, 20], [9, 17])
        self.assertIs(out, self.rgb)
        self.assertEqual((direction, box), ([.8, -.6], [0, 0, 160, 120]))
        kp = [[.25, .24, .88]] * 18
        with patch.object(hand_check, "crop_from_pose", return_value="posed") as posed:
            self.assertEqual(hand_repair._evaluation_crop(self.rgb, mask, {"keypoints": kp, "side": "r"},
                                                         [5, 20], [9, 17]), "posed")
            posed.assert_called_once_with(self.rgb, kp, "r")
        im = Image.fromarray(self.rgb).convert("RGBA")
        im.putalpha(76)
        for cleanup, expected in ((True, {"flatten": 6, "islands": 80, "backdrop": None, "halo": 0}),
                                  ({"backdrop": "#12aBfe", "halo": 6},
                                   {"flatten": 0, "islands": 0, "backdrop": [18, 171, 254], "halo": 6})):
            with patch.object(pose_edits, "cleanup_pixels", return_value=(self.rgb, None, {"done": True})) as clean:
                result, report = hand_repair._apply_masked_cleanup(im, mask, cleanup)
            self.assertEqual(result.getpixel((0, 0)), (214, 223, 231, 76))
            self.assertEqual(report, {"done": True})
            opts = clean.call_args.kwargs.copy()
            np.testing.assert_array_equal(opts.pop("region"), np.asarray(mask) > 0)
            self.assertEqual(opts, expected)

    def test_repair_run_skips_work_when_original_pixels_pass(self):
        import repaint

        Image.fromarray(self.rgb).save(self.root / "input.png")
        self.mask.save(self.root / "mask.png")
        job = dict(self.job, feather=3, hand_repair={"skip_if_ok": True, "seeds": [12, 15]})
        initial = {"ok": True, "rank_score": 9., "failed": []}
        with (patch.object(hand_check, "measure", return_value=initial) as measure,
              patch.object(repaint, "run_cropped") as render):
            result = hand_repair.run(job, self.dest, self.root.joinpath, None, None, "final.png")
        measure.assert_called_once()
        render.assert_not_called()
        self.assertEqual(json.loads((self.dest / "hand_repair.json").read_text()), {
            "ok": True, "skipped": True, "stopped_early": True, "candidates_run": 0, "seeds_planned": [12, 15],
            "selected_seed": None, "selected_index": None, "eval_box": [32, 14, 105, 87],
            "initial_check": initial, "candidates": [],
        })
        with Image.open(result) as output:
            np.testing.assert_array_equal(np.asarray(output.convert("RGB")), self.rgb)
        doc = json.loads((self.dest / "crop.json").read_text())
        self.assertEqual((doc["feather"], doc["ramp"], doc["skipped"]), (3, 0, True))
        Image.new("L", self.mask.size, 255).save(self.root / "protect.png")
        with self.assertRaisesRegex(ValueError, "mask is empty"):
            hand_repair.run(dict(job, protect="protect.png"), self.dest, self.root.joinpath, None, None, "final.png")

    @staticmethod
    def _failed_score(rank, count):
        return {"ok": False, "rank_score": rank, "failed": ["count"], "finger_count": count,
                "second_finger_count": 5, "confidence": .92, "flip_error": .01,
                "finger_ratios": {"index": 0.8}, "ghost_sliver_px": 0, "hand_outline": 0.}

    def test_repair_run_uses_best_rejected_candidate_and_retains_exact_protocol(self):
        import repaint

        Image.fromarray(self.rgb).save(self.root / "input.png")
        self.mask.save(self.root / "mask.png")
        for kind, engine in (("repair", "sdxl"), ("edit", "qwenedit")):
            with self.subTest(kind=kind, engine=engine):
                dest = self.dest / engine
                dest.mkdir()
                (dest / "crop").mkdir()
                (dest / "crop/old.txt").write_text("stale")
                passing = engine == "qwenedit"
                picks = [self._failed_score(3., 4), self._failed_score(7., 4)]
                if passing:
                    picks[1].update(ok=True, failed=[], finger_count=5)
                job = dict(self.job, kind=kind, engine=engine, references=["original.png"],
                           feather=3, hand_repair={"tries": 2, "seeds": [43, 42], "cleanup": True,
                                                               "control_strength": .8, "limits": {"example": 17}})

                def fake_crop(inner_job, folder, resolve, render, inner, leaf):
                    self.assertTrue(folder.is_dir())
                    self.assertEqual(inner_job["match_edge"], 12)
                    self.assertNotIn("hand_repair", inner_job)
                    self.assertNotIn("ramp", inner_job)
                    self.assertEqual(inner_job["feather"], 3)
                    self.assertEqual(inner_job["prompt"], self.job["prompt"])
                    guide = dest / "hand_guide.png"
                    if kind == "repair":
                        self.assertEqual((inner_job["control_type"], inner_job["control_strength"]), ("pose", .8))
                        self.assertEqual(resolve(inner_job["control"]), guide)
                    else:
                        self.assertEqual(inner_job["references"], ["original.png", str(guide)])
                        self.assertEqual(resolve(inner_job["references"][1]), guide)
                    seed = inner_job["seed"]
                    (folder / "crop").mkdir(exist_ok=True)
                    (folder / "crop" / f"{seed}.txt").write_text("fixture")
                    (folder / "crop.json").write_text(json.dumps({"seed": seed}))
                    path = folder / leaf
                    Image.new("RGBA", self.mask.size, (seed, 100, 150, 255)).save(path)
                    return path

                def cleanup(image, mask, options):
                    self.assertEqual(options, True)
                    self.assertEqual(mask.tobytes(), self.mask.tobytes())
                    return image, {"done": True}

                def fake_repair(recipe, folder, resolve, render):
                    self.assertEqual(recipe["kind"], "repaint")
                    return fake_crop(recipe, folder, resolve, render, None, "retouched.png")

                with (patch.object(repaint, "run_cropped", side_effect=fake_crop) as run,
                      patch.object(repaint, "run_repair_recipe", side_effect=fake_repair) as repair_run,
                      patch.object(hand_check, "measure", side_effect=picks) as score,
                      patch.object(hand_repair, "_apply_masked_cleanup", side_effect=cleanup) as clean):
                    result = hand_repair.run(job, dest, self.root.joinpath, None, None, "final.png")
                uses_repaint = kind == "repair"
                actual = repair_run if uses_repaint else run
                unused = run if uses_repaint else repair_run
                unused.assert_not_called()
                self.assertEqual(([r.args[0]["seed"] for r in actual.call_args_list], clean.call_count), ([43, 42], 2))
                self.assertEqual(score.call_args.kwargs["limits"], {"example": 17})
                with Image.open(result) as output:
                    expected_px = (42, 100, 150) if passing else tuple(int(v) for v in self.rgb[35, 60])
                    self.assertEqual(output.convert("RGB").getpixel((60, 35)), expected_px)
                    self.assertEqual(output.convert("RGB").getpixel((0, 0)), (214, 223, 231))
                if not passing:
                    with Image.open(dest / "best_failed.png") as failed_im:
                        self.assertEqual(failed_im.convert("RGB").getpixel((60, 35)), (42, 100, 150))
                report_text = (dest / "hand_repair.json").read_text()
                self.assertTrue(report_text.endswith("\n"))
                report = json.loads(report_text)
                self.assertEqual([report[k] for k in ("ok", "selected_seed", "selected_index", "selected_rank_score",
                                                       "candidates_run", "stopped_early", "guide")],
                                 [passing, 42, 1, 7., 2, False, "hand_guide.png"])
                self.assertEqual([r["folder"] for r in report["candidates"]],
                                 ["candidates/try-01-s43", "candidates/try-02-s42"])
                self.assertEqual(report["candidates"][1]["eval_box"], [32, 14, 105, 87])
                self.assertEqual(report["candidates"][1]["cleanup"], {"done": True})
                self.assertEqual(report["ranking"], [
                    {"index": 1, "seed": 42, "ok": passing, "rank_score": 7.},
                    {"index": 0, "seed": 43, "ok": False, "rank_score": 3.},
                ])
                self.assertEqual(json.loads((dest / "crop.json").read_text()), {"seed": 42})
                self.assertEqual([f.name for f in (dest / "crop").iterdir()], ["42.txt"])
                first_pass = dict(picks[0], ok=True, failed=[], finger_count=5)
                with (patch.object(repaint, "run_cropped", side_effect=fake_crop) as run,
                      patch.object(repaint, "run_repair_recipe", side_effect=fake_repair) as repair_run,
                      patch.object(hand_check, "measure", return_value=first_pass),
                      patch.object(hand_repair, "_apply_masked_cleanup", side_effect=cleanup)):
                    hand_repair.run(job, dest, self.root.joinpath, None, None, "final.png")
                (repair_run if uses_repaint else run).assert_called_once()
                first_report = json.loads((dest / "hand_repair.json").read_text())
                self.assertEqual((first_report["stopped_early"], first_report["selected_seed"]), (True, 43))

    def test_detail_goal_accepts_hand_repair_and_delegates(self):
        import main
        import repaint
        from capabilities.repaint import run as repaint_run

        src_file = self.root / "draft.png"
        Image.fromarray(self.rgb).save(src_file)
        brief = {
            "goal": "detail", "input": str(src_file), "part": "hand", "denoise": 0.45,
            "engine": "sdxl", "prompt": "five natural fingers", "steps": 20, "cfg": 5.0,
            "sampler": "dpmpp_2m", "scheduler": "karras", "hand_repair": True, "seed": 17,
        }
        with patch.object(main, "local", lambda p: Path(p)):
            plan = main.plan(brief, brief=True)
        self.assertTrue(plan["ok"], plan)
        # Also verify hand_repair options dict validates and invalid options fail
        with patch.object(main, "local", lambda p: Path(p)):
            plan_opts = main.plan({**brief, "hand_repair": {"tries": 2, "side": "r", "shape": "open"}}, brief=True)
            with self.assertRaisesRegex(ValueError, "unknown hand_repair options"):
                main.plan({**brief, "hand_repair": {"unknown_key": 1}}, brief=True)
        self.assertTrue(plan_opts["ok"], plan_opts)

        # Execution delegates to hand_repair.run using the resolved hand mask and writes retouched.png + paste.json
        dest = self.root / "detail_hr"
        dest.mkdir()
        called = {}
        def fake_hr(job, folder, resolve, render, run_step, out_name):
            called["job"] = job
            out = folder / out_name
            Image.fromarray(self.rgb).save(out)
            (folder / "hand_repair.json").write_text(json.dumps({"ok": True, "selected_seed": 17}) + "\n")
            return out

        step = {
            "id": "fix", "kind": "repaint", "method": "paint", "input": str(src_file),
            "box": [34, 23, 103, 76], "strength": 0.45, "engine": "sdxl",
            "prompt": "five natural fingers", "steps": 20, "cfg": 5.0,
            "sampler": "dpmpp_2m", "scheduler": "karras", "hand_repair": True, "seed": 17,
        }
        with patch.object(hand_repair, "run", side_effect=fake_hr):
            out = repaint_run.run(step, dest, Path, lambda g: None)
        self.assertEqual(out, dest / "retouched.png")
        self.assertTrue(out.is_file())
        self.assertTrue((dest / "paste.json").is_file())
        self.assertTrue(called["job"].get("mask"))

    def test_hand_repair_guide_warning_failed_keeps_source_and_plan_scales_tries(self):
        """Finding 8: no-guide warning in plan/result, failed tries keep source, plan scales time by tries."""
        import main
        import repaint
        from capabilities.repaint import run as repaint_run

        src_file = self.root / "draft.png"
        Image.fromarray(self.rgb).save(src_file)
        # (a) flux1/chroma/krea2 warn in plan that hand_repair runs without a hand pose guide, and time scales by tries
        for eng, extra in (
            ("flux1", {"steps": 20, "guidance": 3.5, "sampler": "euler", "scheduler": "simple"}),
            ("chroma", {"steps": 20, "cfg": 4.0, "sampler": "euler", "scheduler": "simple"}),
        ):
            brief1 = {"goal": "detail", "input": str(src_file), "part": "hand", "denoise": 0.45,
                      "engine": eng, "prompt": "five fingers", "hand_repair": {"tries": 1}, "seed": 17, **extra}
            brief8 = {**brief1, "hand_repair": {"tries": 8}}
            with patch.object(main, "local", lambda p: Path(p)):
                p1 = main.plan(brief1, brief=True)
                p8 = main.plan(brief8, brief=True)
            self.assertTrue(p1["ok"], p1)
            self.assertTrue(any("without a hand pose guide" in w.lower() for w in (p1.get("warnings") or ())),
                            f"{eng}: {p1.get('warnings')}")
            self.assertGreater(p8["timing"]["steps"][0]["seconds"][1], p1["timing"]["steps"][0]["seconds"][1] * 3.0)

        # (b) When all tries fail hand_check, output keeps original picture, notes say so, and flux1 notes no guide
        dest = self.root / "flux_fail"
        dest.mkdir()
        def fake_crop(inner_job, folder, resolve, render, inner, leaf):
            (folder / "crop.json").write_text(json.dumps({"seed": inner_job["seed"]}))
            path = folder / leaf
            Image.new("RGBA", self.mask.size, (10, 200, 10, 255)).save(path)
            return path

        fail_score = self._failed_score(4.0, 3)
        step = {
            "id": "fix", "kind": "repaint", "method": "paint", "input": str(src_file),
            "box": [34, 23, 103, 76], "strength": 0.45, "engine": "flux1",
            "prompt": "five natural fingers", "steps": 20, "guidance": 3.5,
            "sampler": "euler", "scheduler": "simple", "hand_repair": {"tries": 2}, "seed": 17,
        }
        with patch.object(repaint, "run_cropped", side_effect=fake_crop), \
             patch.object(repaint, "repair_recipe", return_value=None), \
             patch.object(hand_check, "measure", return_value=fail_score):
            out = repaint_run.run(step, dest, Path, lambda g: None)
        with Image.open(out) as out_im:
            np.testing.assert_array_equal(np.asarray(out_im.convert("RGB")), self.rgb)
        self.assertTrue((dest / "best_failed.png").is_file())
        notes = " ".join(repaint.warnings(dest)).lower()
        self.assertIn("without a hand pose guide", notes)
        self.assertIn("passed", notes)
        self.assertIn("original", notes)


if __name__ == "__main__":
    unittest.main()
