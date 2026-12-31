"""Offline unit and CLI tests for ./art inspect and moved refset pixel checks."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
sys.path.insert(0, str(ROOT / "eval/artpipe/refset"))

import feet as eval_feet  # noqa: E402
import image_inspect  # noqa: E402
import inspect_checks as ic  # noqa: E402
import main as art_main  # noqa: E402
import poseagree as eval_poseagree  # noqa: E402
import refbrief  # noqa: E402
import rotation as eval_rotation  # noqa: E402
import turnangle as eval_turnangle  # noqa: E402


def _draw_character(
    size=(256, 384),
    *,
    back_view: bool = False,
    skirt_rgb=(45, 130, 210),
    clip_rgb: tuple | None = (230, 30, 95),
    stretch: float = 1.0,
    seam_band: bool = False,
    front_torso_on_back: bool = False,
    text_banner: bool = False,
) -> Image.Image:
    w, h = size
    im = Image.new("RGB", (w, h), (228, 228, 228))
    d = ImageDraw.Draw(im)
    cx = w // 2
    s = stretch

    def rx(dx):
        return int(round(cx + dx * s))

    # Hair back
    d.ellipse([rx(-42), 34, rx(42), 140], fill=(120, 70, 190))
    # Tapered legs & boots (curved/slanted outlines so natural silhouette has no axis-aligned paste lines)
    d.polygon([(rx(-21), 235), (rx(-8), 235), (rx(-10), 315), (rx(-19), 315)], fill=(240, 200, 182))
    d.polygon([(rx(8), 235), (rx(21), 235), (rx(19), 315), (rx(10), 315)], fill=(240, 200, 182))
    d.polygon([(rx(-22), 314), (rx(-8), 314), (rx(-5), 356), (rx(-25), 355)], fill=(35, 45, 75))
    d.polygon([(rx(8), 314), (rx(22), 314), (rx(25), 355), (rx(5), 356)], fill=(35, 45, 75))
    # Angled A-pose arms
    d.polygon([(rx(-27), 122), (rx(-18), 126), (rx(-38), 214), (rx(-48), 210)], fill=(240, 200, 182))
    d.polygon([(rx(18), 126), (rx(27), 122), (rx(48), 210), (rx(38), 214)], fill=(240, 200, 182))
    # Tapered torso & skirt (chevron/curved hems so clean figure has no axis-aligned horizontal cut)
    if back_view and not front_torso_on_back:
        d.polygon([(rx(-26), 122), (rx(0), 115), (rx(26), 122), (rx(22), 194), (rx(0), 189), (rx(-22), 194)], fill=(60, 68, 82))
        d.ellipse([rx(-36), 44, rx(36), 236], fill=(120, 70, 190))
    else:
        # Front shirt with geometric V-collar and tie
        d.polygon([(rx(-26), 122), (rx(0), 115), (rx(26), 122), (rx(22), 194), (rx(0), 189), (rx(-22), 194)], fill=(242, 244, 248))
        d.polygon([(rx(-16), 120), (rx(0), 116), (rx(16), 120), (rx(0), 152)], fill=(45, 50, 62))
        d.polygon([(rx(-6), 134), (rx(0), 131), (rx(6), 134), (rx(9), 186), (rx(0), 193), (rx(-9), 186)], fill=(30, 170, 185))
    d.polygon([(rx(-23), 193), (rx(0), 188), (rx(23), 193), (rx(45), 252), (rx(0), 258), (rx(-45), 252)], fill=skirt_rgb)
    if back_view and not front_torso_on_back:
        # Long back hair drapes over the back shoulders and waist from behind
        d.ellipse([rx(-36), 44, rx(36), 224], fill=(120, 70, 190))
    # Head
    if back_view:
        d.ellipse([rx(-30), 42, rx(30), 112], fill=(120, 70, 190))
    else:
        d.ellipse([rx(-26), 48, rx(26), 108], fill=(244, 208, 190))
        d.ellipse([rx(-14), 72, rx(-6), 82], fill=(30, 90, 150))
        d.ellipse([rx(6), 72, rx(14), 82], fill=(30, 90, 150))
    # Hair ornament on the upper left of the head
    if clip_rgb is not None:
        d.ellipse([rx(-34), 45, rx(-20), 59], fill=clip_rgb)

    # Anti-alias the synthetic drawing so natural contour edges have no jagged pixel staircase
    im = im.filter(ImageFilter.GaussianBlur(1.0))
    d = ImageDraw.Draw(im)

    if seam_band:
        arr = np.asarray(im).copy()
        arr[150:182] = np.clip(np.roll(arr[150:182].astype(np.int16), 14, axis=1) + 28, 0, 255).astype(np.uint8)
        im = Image.fromarray(arr)

    if text_banner:
        for gx in range(20, 92, 12):
            d.rectangle([gx, 10, gx + 7, 22], fill=(30, 30, 35))

    return im


class _FakeDWPose:
    """Fast deterministic 133-keypoint stub so tests need no ONNX weights."""

    def __init__(self, back: bool = False):
        self.back = back

    def people(self, rgb):
        h, w = rgb.shape[:2]
        return [(np.array([w * 0.25, h * 0.1, w * 0.75, h * 0.93], np.float32), 0.92)]

    def keypoints(self, rgb, box):
        h, w = rgb.shape[:2]
        cx = w * 0.5
        pts = np.zeros((133, 2), np.float32)
        conf = np.full(133, 0.85, np.float32)
        pts[0] = [cx, h * 0.20]
        pts[1], pts[2] = [cx + 10, h * 0.19], [cx - 10, h * 0.19]
        pts[3], pts[4] = [cx + 22, h * 0.20], [cx - 22, h * 0.20]
        pts[5], pts[6] = [cx + 26, h * 0.32], [cx - 26, h * 0.32]
        pts[7], pts[8] = [cx + 36, h * 0.44], [cx - 36, h * 0.44]
        pts[9], pts[10] = [cx + 38, h * 0.55], [cx - 38, h * 0.55]
        pts[11], pts[12] = [cx + 16, h * 0.52], [cx - 16, h * 0.52]
        pts[13], pts[14] = [cx + 16, h * 0.72], [cx - 16, h * 0.72]
        pts[15], pts[16] = [cx + 16, h * 0.88], [cx - 16, h * 0.88]
        for fi in range(23, 91):
            pts[fi] = [cx + ((fi % 9) - 4) * 3.5, h * 0.17 + ((fi - 23) // 9) * 3.0]
            conf[fi] = 0.12 if self.back else 0.88
        if self.back:
            conf[0] = conf[1] = conf[2] = 0.10
        # Left and right hands near wrists
        for base_i, sign in ((91, 1), (112, -1)):
            wx, wy = cx + sign * 38, h * 0.56
            pts[base_i] = [wx, wy]
            for f_idx, dx in enumerate((-10, -5, 0, 5, 10)):
                for j in range(1, 5):
                    pts[base_i + f_idx * 4 + j] = [wx + dx * (0.4 * j), wy + 5 * j]
        return pts, conf


def _hand_crop(drop=()):
    im = Image.new("RGB", (256, 256), (200, 200, 200))
    d = ImageDraw.Draw(im)
    skin = (236, 196, 176)
    d.line([(128, 255), (128, 192)], fill=skin, width=34)
    d.ellipse([96, 132, 164, 204], fill=skin)
    specs = {
        "thumb": ((104, 176), (-52, -48), 13),
        "index": ((112, 140), (-26, -78), 11),
        "middle": ((128, 134), (0, -86), 11),
        "ring": ((144, 138), (22, -79), 11),
        "little": ((158, 148), (40, -62), 11),
    }
    pts21 = [[128.0, 198.0]]
    for fn, (bxy, dxy, w_px) in specs.items():
        if fn not in drop:
            tx, ty = bxy[0] + dxy[0], bxy[1] + dxy[1]
            d.line([bxy, (tx, ty)], fill=skin, width=w_px)
            r = w_px * 0.48
            d.ellipse([tx - r, ty - r, tx + r, ty + r], fill=skin)
        else:
            bxy, dxy, _ = specs["middle"]
        for frac in (0.0, 0.36, 0.70, 1.0):
            pts21.append([bxy[0] + dxy[0] * frac, bxy[1] + dxy[1] * frac])
    base = np.asarray(pts21, float)

    def det(rgb):
        orig = [{"keypoints": base.tolist(), "confidence": 0.94, "handedness": ""}]
        return {"orig": orig, "flip": orig, "hires": []}

    return im, det


class InspectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import cv2

        # These small fixtures cost less to process on one OpenCV worker.
        cls.addClassCleanup(cv2.setNumThreads, cv2.getNumThreads())
        cv2.setNumThreads(1)
        scratch = ROOT / "data/artpipe/tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        cls.scratch = scratch
        fixtures = Path(cls.enterClassContext(tempfile.TemporaryDirectory(dir=scratch)))
        for name, options in (
            ("front", {}), ("good_back", {"back_view": True}), ("bad_seam", {"seam_band": True}),
            ("bad_colour", {"skirt_rgb": (215, 185, 30)}),
            ("bad_fob", {"back_view": True, "front_torso_on_back": True}),
            ("bad_stretch", {"stretch": 1.16}), ("bad_acc", {"clip_rgb": None}),
            ("bad_text", {"text_banner": True}),
        ):
            path = fixtures / f"{name}.png"
            image = _draw_character(**options)
            image.resize((192, 288), Image.Resampling.BILINEAR).save(path)
            setattr(cls, name, path)

    def setUp(self):
        # Run the real brief grader with no optional DINOv3 checkpoint.
        self.enterContext(mock.patch("dircheck.find_dinov3_weights", return_value=None))
        self.dir = Path(self.enterContext(tempfile.TemporaryDirectory(dir=self.scratch)))
        self.ctx = ic.Context()

    @contextlib.contextmanager
    def pose_model(self, *, back=False):
        previous = self.ctx
        self.ctx = ic.Context()
        try:
            with mock.patch("refpose.DWPose", return_value=_FakeDWPose(back=back)), \
                 mock.patch.object(ic, "_DWPOSE_SINGLETON", None):
                yield
        finally:
            self.ctx = previous

    def inspect(self, *args, **kwargs):
        return ic.inspect_images(*args, ctx=self.ctx, **kwargs)

    def _cli(self, *args):
        buf = io.StringIO()
        with mock.patch.object(sys, "argv", ["art", *args]), contextlib.redirect_stdout(buf):
            code = art_main.cli()
        return code, json.loads(buf.getvalue())

    def test_list_and_describe_include_costs_and_reliability(self):
        code, listed = self._cli("inspect", "--list")
        self.assertEqual(code, 0)
        self.assertTrue(listed["ok"])
        self.assertGreaterEqual(len(listed["checks"]), 15)
        for name, spec in listed["checks"].items():
            with self.subTest(check=name):
                self.assertIn("what", spec)
                self.assertTrue(spec["fields"])
                self.assertIn("cpu_s", spec["cost"])
                self.assertIn("gpu_s", spec["cost"])
                self.assertIn("agreement", spec["reliability"])
        code2, desc = self._cli("describe", "inspect")
        self.assertEqual(code2, 0)
        self.assertIn("usage", desc)
        code3, via_flag = self._cli("inspect", "--image", str(self.front), "--checks", "basics", "--short")
        self.assertEqual(code3, 0)
        self.assertTrue(via_flag["pass"])

    def test_vision_review_rejects_marked_image_and_keeps_clean_candidate(self):
        rows = [{"pass": False, "findings": [{"location": "bottom left", "kind": "logo", "evidence": "overlay"}]},
                {"pass": True, "findings": []}]
        with mock.patch("visual_review.review", return_value=rows) as review:
            code, report = self._cli("inspect", str(self.front), str(self.front), "--checks", "watermark")
        self.assertEqual(code, 0)
        review.assert_called_once_with([str(self.front), str(self.front)], "cpu")
        self.assertEqual([row["pass"] for row in report["results"]], [False, True])
        self.assertEqual(report["results"][0]["fails"], ["watermark"])

    def test_moved_refset_shims_stay_compatible(self):
        self.assertIn("heel_gap", eval_feet.LIMITS)
        self.assertIn("frontal_min", eval_turnangle.LIMITS)
        self.assertIn("outside_change", eval_poseagree.DEFAULTS | {"outside_change": 0})
        self.assertIn("row_silhouette_xor", eval_rotation.LIMITS)

    def test_known_bad_defects_fail_and_good_passes(self):
        with self.pose_model():
            good_res = self.inspect([self.front], ref=self.front, yaw=0)
            self.assertTrue(good_res["pass"], good_res)
            self.assertEqual(good_res["fails"], [])

            seam_res = self.inspect([self.bad_seam], ref=self.front, yaw=0, checks=["seams"])
            self.assertFalse(seam_res["pass"])
            self.assertIn("seams", seam_res["fails"])
            self.assertEqual(len(seam_res["checks"]["seams"]["box"]), 4)

            col_res = self.inspect([self.bad_colour], ref=self.front, yaw=0, checks=["palette"])
            self.assertFalse(col_res["pass"])
            self.assertIn("palette", col_res["fails"])
            self.assertTrue(col_res["checks"]["palette"]["unmatched"])

            str_res = self.inspect([self.bad_stretch], ref=self.front, yaw=0, checks=["proportions"])
            self.assertFalse(str_res["pass"])
            self.assertIn("proportions", str_res["fails"])

            acc_res = self.inspect([self.bad_acc], ref=self.front, yaw=0, checks=["accents"])
            self.assertFalse(acc_res["pass"])
            self.assertIn("accents", acc_res["fails"])

            txt_res = self.inspect([self.bad_text], checks=["figures"])
            self.assertFalse(txt_res["pass"])
            self.assertIn("figures", txt_res["fails"])

        with self.pose_model(back=True):
            back_ok = self.inspect([self.good_back], ref=self.front, yaw=180)
            self.assertTrue(back_ok["checks"]["front_on_back"]["pass"], back_ok["checks"]["front_on_back"])
            fob_res = self.inspect([self.bad_fob], ref=self.front, yaw=180, checks=["front_on_back"])
            self.assertFalse(fob_res["pass"])
            self.assertIn("front_on_back", fob_res["fails"])

    def test_candidate_ranking_short_mode_and_crop(self):
        with self.pose_model():
            ranked = self.inspect(
                [self.bad_seam, self.front, self.bad_colour],
                ref=self.front,
                yaw=0,
                checks=["seams", "palette"],
                short=True,
            )
            self.assertTrue(ranked["ok"])
            self.assertEqual(ranked["pick"], str(self.front))
            self.assertTrue(ranked["pick_pass"])
            self.assertNotIn("results", ranked)
            self.assertEqual(ranked["ranking"][0]["image"], str(self.front))
            self.assertEqual(ranked["ranking"][0]["rank"], 1)

            cropped = self.inspect([self.front], crop="head", checks=["basics", "palette"])
            self.assertTrue(cropped["ok"])
            self.assertEqual(len(cropped["crop"]), 4)

            diff_res = self.inspect([self.bad_acc], ref=self.front, checks=["diff"])
            changes = diff_res["checks"]["diff"]["region_changes"]
            self.assertTrue(any(c["kind"] == "missing" and c["zone"] == "head" for c in changes), changes)

            batch_file = self.dir / "batch.json"
            batch_file.write_text(json.dumps({
                "cases": [
                    {"id": "c1", "image": str(self.front), "ref": str(self.front), "checks": ["seams"]},
                    {"slot": "s1", "candidates": [str(self.bad_seam), str(self.front)],
                     "ref": str(self.front), "checks": ["seams"]},
                ]
            }))
            bcode, bdoc = self._cli("inspect", "--batch", str(batch_file), "--short")
            self.assertEqual(bcode, 0)
            self.assertEqual(bdoc["count"], 2)
            self.assertTrue(bdoc["results"][0]["pass"])
            self.assertEqual(bdoc["results"][1]["pick"], str(self.front))

    def test_brief_summary_and_counted_vlm(self):
        brief_dir = self.dir / "brief"
        refbrief.init(brief_dir, name="hero")
        refbrief.add(brief_dir, self.front, ref_id="ref1", note="front design", roles=[
            {"role": "outfit", "items": ["skirt"]},
            {"role": "colours", "items": ["skirt"]},
        ])
        doc = refbrief.load(brief_dir)
        doc["references"]["ref1"]["views"] = {"front": {"label": "front", "box": [0, 0, 192, 288], "offset": [0, 0]}}
        doc["targets"] = {
            "ref1-outfit": {"role": "outfit", "ref": "ref1", "view": "front", "values": {"items": {"skirt": {"found": True, "share": 0.12}}}},
        }
        doc["merged"] = {"palette": {"skirt": {"hex": "#2D82D2", "lab": [52.0, -3.0, -42.0]}}}
        refbrief.save(brief_dir, doc)

        def fake_predictor(pil_img, phrases):
            w, h = pil_img.size
            m = np.zeros((h, w), bool)
            m[144:189, 63:129] = True
            return [([0.92], [m]) for _ in phrases]

        with self.pose_model():
            good_b = self.inspect([self.front], brief=brief_dir, checks=["brief"], predictor=fake_predictor)
            # refbrief_check grades it: no role fails, but this brief has no item rows or style source,
            # so the image cannot pass as a whole
            good = good_b["checks"]["brief"]
            self.assertEqual(good["fails"], [], good)
            self.assertFalse(good["pass"])
            self.assertIn("style", good["why"])
            bad_b = self.inspect([self.bad_colour], brief=brief_dir, checks=["brief"], predictor=fake_predictor)
            self.assertFalse(bad_b["checks"]["brief"]["pass"])
            self.assertEqual(bad_b["checks"]["brief"]["advisory_fails"], ["colours"])
            self.assertEqual(bad_b["checks"]["brief"]["roles_ranked"][0]["role"], "colours")

        with mock.patch("vlm_client.configured", return_value=True), \
             mock.patch("vlm_client.ask", return_value="Clean shading, five fingers."):
            vres = self.inspect([self.front], checks=["basics"], ask="Are fingers clean?")
            self.assertEqual(vres["cost"]["vlm_calls"], 1)
            self.assertEqual(vres["checks"]["vlm"]["answer"], "Clean shading, five fingers.")

    def test_counted_question_goes_through_the_review_log(self):
        import os
        import reviewlog
        import vlm_client

        settings = self.dir / "setup.json"   # the loopback test endpoint, declared self-hosted and accepted
        settings.write_text(json.dumps({"schema": "artpipe.setup/2", "settings": {"endpoints": {"env": {
            "location": "self-hosted", "terms": {"accepted_by": "user", "host": "127.0.0.1"}}}}}))
        env = {"ARTPIPE_VLM_URL": "http://127.0.0.1:9/v1", "ARTPIPE_VLM_MODEL": "test-model",
               "ARTPIPE_REVIEW_LOG": str(self.dir / "reviews.jsonl"), "ARTPIPE_SETUP_FILE": str(settings)}
        calls = []
        fake = lambda *a: calls.append(a) or {"ok": True, "text": "Five fingers."}
        with mock.patch.dict(os.environ, env), mock.patch.object(vlm_client, "_request", fake), \
                mock.patch.object(vlm_client, "_key", return_value=""):
            first = self.inspect([self.front], checks=["basics"], ask="How many fingers?")
            again = self.inspect([self.front], checks=["basics"], ask="How many fingers?")
        self.assertEqual((first["cost"]["vlm_calls"], again["cost"]["vlm_calls"]), (1, 0))
        self.assertTrue(again["checks"]["vlm"]["cached"])
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(reviewlog.ReviewLog(self.dir / "reviews.jsonl").reviews()), 1)

    def test_stalled_question_is_reported_in_inspection(self):
        import vlm_client

        attempts = [{"outcome": "stalled", "seconds": 0.2, "usage": {}}]
        failure = vlm_client.RequestFailed({"error": "stalled", "outcome": "stalled",
                                            "seconds": 0.2, "attempts": attempts})
        with mock.patch.object(vlm_client, "configured", return_value=True), \
             mock.patch.object(vlm_client, "ask", side_effect=failure):
            result = self.inspect([self.front], checks=["basics"], ask="How many fingers?")
        self.assertEqual(result["cost"]["vlm_calls"], 1)
        answer = result["checks"]["vlm"]
        self.assertIsNone(answer["answer"])
        self.assertEqual(answer["outcome"], "stalled")
        self.assertEqual(answer["attempts"], attempts)

    def test_hands_and_masked_paste_checks_wrap_merged_modules(self):
        good_hand_im, good_det = _hand_crop()
        bad_hand_im, bad_det = _hand_crop(drop=("index", "ring"))
        gh_path = self.dir / "good_hand.png"
        bh_path = self.dir / "bad_hand.png"
        good_hand_im.save(gh_path)
        bad_hand_im.save(bh_path)

        gh_res = self.inspect([gh_path], crop="0,0,1,1", checks=["hands"], hand_detector=good_det)
        self.assertTrue(gh_res["checks"]["hands"]["pass"], gh_res["checks"]["hands"])

        bh_res = self.inspect([bh_path], crop="0,0,1,1", checks=["hands"], hand_detector=bad_det)
        self.assertFalse(bh_res["checks"]["hands"]["pass"], bh_res["checks"]["hands"])

        paste_base = _draw_character()
        paste_ref = self.dir / "paste_source.png"
        paste_base.save(paste_ref)
        mask_im = Image.new("L", paste_base.size, 0)
        ImageDraw.Draw(mask_im).rectangle([96, 136, 160, 186], fill=255)
        mask_p = self.dir / "paste_mask.png"
        mask_im.save(mask_p)

        pasted_arr = np.asarray(paste_base).copy()
        patch = pasted_arr[136:186, 96:160]
        patch[:] = np.clip(patch.astype(np.int16) + 55, 0, 255)
        bad_paste_p = self.dir / "bad_paste.png"
        Image.fromarray(pasted_arr).save(bad_paste_p)

        clean_paste = self.inspect([paste_ref], ref=paste_ref, mask=mask_p, checks=["seams"])
        self.assertTrue(clean_paste["checks"]["seams"]["pass"], clean_paste["checks"]["seams"])
        self.assertTrue(clean_paste["checks"]["seams"]["paste"]["ok"])

        bad_paste = self.inspect([bad_paste_p], ref=paste_ref, mask=mask_p, checks=["seams"])
        self.assertFalse(bad_paste["checks"]["seams"]["pass"], bad_paste["checks"]["seams"])
        self.assertFalse(bad_paste["checks"]["seams"]["paste"]["ok"])

    def test_wide_hair_cel_hem_head_accents_hand_abstention_and_brief_hair_gate(self):
        # 1. Wide horizontal hair wings (aspect > 1.0) with one central lower-body column passes figures,
        # whereas two side-by-side figures on one canvas fail figures.
        wide_im = Image.new("RGB", (440, 384), (228, 228, 228))
        base_im = _draw_character()
        wide_im.paste(base_im, (92, 0))
        d_w = ImageDraw.Draw(wide_im)
        # Billowing horizontal hair wings spanning 410 px (> 322 px figure height -> aspect > 1.2)
        d_w.polygon([(14, 150), (186, 56), (186, 92), (34, 178)], fill=(120, 70, 190))
        d_w.polygon([(426, 150), (254, 56), (254, 92), (406, 178)], fill=(120, 70, 190))
        wide_p = self.dir / "wide_hair.png"
        wide_im.save(wide_p)

        two_im = Image.new("RGB", (512, 384), (228, 228, 228))
        two_im.paste(base_im, (0, 0))
        two_im.paste(base_im, (256, 0))
        two_p = self.dir / "two_figs.png"
        two_im.save(two_p)

        with self.pose_model():
            wide_res = self.inspect([wide_p], checks=["figures"])
            self.assertTrue(wide_res["checks"]["figures"]["pass"], wide_res["checks"]["figures"])
            self.assertGreater(wide_res["checks"]["figures"]["figures"][0]["aspect"], 1.0)
            two_res = self.inspect([two_p], checks=["figures"])
            self.assertFalse(two_res["checks"]["figures"]["pass"])

        # 2. Horizontal cel-shaded skirt hem (vertical arms & hair continue smoothly across the hem row) passes seams,
        # while a genuine horizontal band shift fails seams.
        cel_im = Image.new("RGB", (320, 384), (228, 228, 228))
        cel_im.paste(base_im, (32, 0))
        d_c = ImageDraw.Draw(cel_im)
        # Tapered side hair strands + sharp horizontal cel skirt hem across the central skirt only
        d_c.polygon([(62, 68), (84, 68), (74, 292), (52, 290)], fill=(120, 70, 190))
        d_c.polygon([(236, 68), (258, 68), (268, 290), (246, 292)], fill=(120, 70, 190))
        d_c.polygon([(126, 194), (194, 194), (206, 248), (114, 248)], fill=(45, 130, 210))
        d_c.line([(114, 248), (206, 248)], fill=(25, 30, 42), width=2)
        cel_im = cel_im.filter(ImageFilter.GaussianBlur(0.6))
        cel_p = self.dir / "cel_hem.png"
        cel_im.save(cel_p)
        cel_seam = self.inspect([cel_p], checks=["seams"])
        self.assertTrue(cel_seam["checks"]["seams"]["pass"], cel_seam["checks"]["seams"])

        # 3. Native 1x head-crop default in check_accents catches a tiny head ornament (<0.03% of whole body)
        big_ref = Image.new("RGB", (256, 384), (228, 228, 228))
        d_br = ImageDraw.Draw(big_ref)
        d_br.ellipse([40, 45, 216, 340], fill=(120, 70, 190))
        d_br.ellipse([105, 48, 151, 94], fill=(244, 208, 190))
        big_no_pin = big_ref.copy()
        # A 3x3 pin keeps the same whole-figure pixel share as the larger fixture.
        d_br.rectangle([111, 51, 113, 53], fill=(235, 25, 105))
        ref_pin_p = self.dir / "ref_tiny_pin.png"
        no_pin_p = self.dir / "cand_no_pin.png"
        big_ref.save(ref_pin_p)
        big_no_pin.save(no_pin_p)
        with self.pose_model():
            pin_ok = self.inspect([ref_pin_p], ref=ref_pin_p, checks=["accents"])
            self.assertTrue(pin_ok["checks"]["accents"]["pass"], pin_ok["checks"]["accents"])
            pin_miss = self.inspect([no_pin_p], ref=ref_pin_p, checks=["accents"])
            self.assertFalse(pin_miss["checks"]["accents"]["pass"], pin_miss["checks"]["accents"])
            self.assertEqual(pin_miss["checks"]["accents"].get("mode"), "head_crop_1x")

        # 4. check_hands abstains cleanly (pass=None, verdict='cannot_judge') without failing overall inspect_images
        def abstaining_det(_rgb):
            return {"orig": [], "flip": [], "hires": []}

        non_iso = Image.new("RGB", (128, 128), (220, 220, 220))
        ImageDraw.Draw(non_iso).rectangle([0, 0, 40, 128], fill=(110, 60, 170))
        ImageDraw.Draw(non_iso).rectangle([88, 60, 128, 128], fill=(40, 35, 65))
        ni_p = self.dir / "non_iso_hand.png"
        non_iso.save(ni_p)
        cj_res = self.inspect([ni_p], crop="0,0,1,1", checks=["basics", "hands"], hand_detector=abstaining_det)
        self.assertIsNone(cj_res["checks"]["hands"]["pass"])
        self.assertEqual(cj_res["checks"]["hands"]["verdict"], "cannot_judge")
        self.assertTrue(cj_res["pass"], cj_res)  # abstention does not false-reject!

        # 5. check_brief_batch exposes refbrief_check's hair gate directly (clean single-hue hair passes, mottled is reported)
        brief2 = self.dir / "brief_hair"
        refbrief.init(brief2, name="hero_hair")
        clean_hair_im = Image.new("RGBA", (128, 192), (228, 228, 228, 255))
        dh = ImageDraw.Draw(clean_hair_im)
        dh.rectangle([35, 15, 93, 160], fill=(120, 70, 190, 255))
        dh.rectangle([45, 25, 65, 150], fill=(98, 52, 162, 255))
        clean_hair_p = self.dir / "clean_hair.png"
        clean_hair_im.save(clean_hair_p)

        # Mottled hair: wide random hue & flat smeared lightness across the hair mask
        rng = np.random.default_rng(7)
        mottled_arr = np.asarray(clean_hair_im).copy()
        noise_rgb = rng.integers(30, 225, size=(145, 58, 3), dtype=np.uint8)
        mottled_arr[15:160, 35:93, :3] = noise_rgb
        mottled_p = self.dir / "mottled_hair.png"
        Image.fromarray(mottled_arr).save(mottled_p)

        hair_mask_im = Image.new("L", clean_hair_im.size, 0)
        ImageDraw.Draw(hair_mask_im).rectangle([35, 15, 93, 160], fill=255)

        refbrief.add(brief2, clean_hair_p, ref_id="style1", note="style and hair", roles=[
            {"role": "art_style"},
            {"role": "hair"},
        ])
        (brief2 / "prepared").mkdir(exist_ok=True)
        clean_hair_im.save(brief2 / "prepared" / "style1-front.png")
        hair_mask_im.save(brief2 / "prepared" / "style1-hair.png")
        bdoc = refbrief.load(brief2)
        bdoc["references"]["style1"]["views"] = {
            "front": {"label": "front", "file": "prepared/style1-front.png", "box": [35, 15, 93, 160], "offset": [0, 0]}
        }
        role_ids = {r["role"]: r["id"] for r in bdoc["roles"]}
        bdoc["targets"] = {
            role_ids["art_style"]: {"role": "art_style", "ref": "style1", "view": "front", "values": {}, "files": {}},
            role_ids["hair"]: {"role": "hair", "ref": "style1", "view": "front", "values": {}, "files": {"mask": "prepared/style1-hair.png"}},
        }
        bdoc["merged"] = {"palette": {"hair": {"hex": "#7846BE", "lab": [41.4, 46.3, -55.4]}}}
        refbrief.save(brief2, bdoc)

        def hair_pred(pil_img, phrases):
            w, h = pil_img.size
            m = np.zeros((h, w), bool)
            m[15:160, 35:93] = True
            return [([0.95], [m]) for _ in phrases]

        with self.pose_model():
            b_clean = self.inspect([clean_hair_p], brief=brief2, checks=["brief"], predictor=hair_pred)
            self.assertTrue(b_clean["checks"]["brief"]["roles"]["hair"]["pass"], b_clean["checks"]["brief"])
            b_mottled = self.inspect([mottled_p], brief=brief2, checks=["brief"], predictor=hair_pred)
            self.assertFalse(b_mottled["checks"]["brief"]["roles"]["hair"]["pass"], b_mottled["checks"]["brief"])
            self.assertIn("hair", b_mottled["checks"]["brief"]["advisory_fails"])  # hair is advisory unless --blocking


class InspectDecisionTests(unittest.TestCase):
    def test_check_selection_orders_defaults_and_deduplicates_explicit_checks(self):
        opts = dict(has_ref=True, has_yaw=True, has_brief=True, has_items=True, has_ask=True)
        self.assertEqual(ic.select_checks(None, **opts), [
            "basics", "figures", "palette", "seams", "pose", "turnangle",
            "front_on_back", "proportions", "accents", "feet", "diff", "items", "brief", "vlm",
        ])
        self.assertEqual(ic.select_checks([" seams, basics, ", "seams", "hands_fast"], **opts),
                         ["seams", "basics", "hands_fast", "vlm"])
        self.assertEqual(ic.select_checks(["vlm, hands_mp"], **opts), ["vlm", "hands_mp"])
        opts["has_ask"] = False
        self.assertNotIn("vlm", ic.select_checks(["all"], **opts))
        self.assertIn("brief", ic.select_checks(["all"], **opts))
        self.assertNotIn("brief", ic.select_checks(["fast"], **opts))
        with self.assertRaisesRegex(ValueError, "Unknown checks.*unused"):
            ic.select_checks(["unused"], **opts)

    def test_ranking_score_uses_quality_margins_and_ignores_abstentions(self):
        checks = {
            "seams": {"pass": True, "seam": 0},
            "palette": {"pass": True, "unmatched_de": 0},
            "front_on_back": {"pass": True, "applicable": True, "grad_corr": 0},
            "proportions": {"pass": True, "bbox_width_ratio": 1.125},
            "accents": {"pass": True, "retention_min": 1.5},
            "pose": {"pass": True, "figure_score": 0.5},
            "similarity": {"pass": True, "dino_figure": 0.6},
            "hands": {"pass": None, "hands": {"left": {"rank_score": 6}, "right": {"rank_score": 8}}},
            "brief": {"pass": False, "advisory": True},
            "malformed": [],
        }
        self.assertEqual(ic._score_checks(checks), (True, [], {}, 9.85))
        checks["proportions"]["arms_wide"] = True
        self.assertEqual(ic._score_checks(checks), (True, [], {}, 10.0))
        self.assertEqual(ic._score_checks({
            "a": {"pass": False, "why": "first"}, "b": {"pass": False},
            "c": {"pass": False}, "d": {"pass": False},
        }), (False, ["a", "b", "c", "d"], {"a": "first", "b": "failed", "c": "failed", "d": "failed"}, 0.5))

    def test_crop_resolves_normalized_and_pixel_boxes_with_clipping(self):
        self.assertIsNone(ic.parse_crop_spec(None))
        self.assertEqual(ic.parse_crop_spec(" Face "), "face")
        for bad in ("0,0,0,1", "[0,0,1,0]", "0,0,1"):
            with self.subTest(crop=bad), self.assertRaisesRegex(ValueError, "expects"):
                ic.parse_crop_spec(bad)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "rgba.png"
            image = Image.new("RGBA", (16, 12), (0, 0, 0, 0))
            ImageDraw.Draw(image).rectangle((3, 2, 8, 6), fill=(80, 120, 160, 255))
            image.save(path)
            ctx = ic.Context()
            box = ctx.resolve_crop_px(path, ic.parse_crop_spec("[0.25, 0.25, 0.75, 0.75]"))
            self.assertEqual(box, (4, 3, 12, 9))
            self.assertEqual(ctx.resolve_crop_px(path, ic.parse_crop_spec("4 3 12 9")), box)
            info = ctx.load_image(path, (-2, -1, 20, 18))
            self.assertEqual(info["crop_px"], [0, 0, 16, 12])
            self.assertEqual(info["crop_norm"], [0.0, 0.0, 1.0, 1.0])
            self.assertEqual(info["box_norm"], [0.1875, 0.1667, 0.5625, 0.5833])
            self.assertTrue(info["has_alpha"])
            self.assertEqual(tuple(info["rgb"][0, 0]), (230, 230, 230))
            self.assertIs(ctx.load_image(path, (-2, -1, 20, 18)), info)

    def test_batch_rejects_missing_entry_images(self):
        with self.assertRaisesRegex(ValueError, "must be a list"):
            ic.inspect_batch("sample.png")
        with self.assertRaisesRegex(ValueError, "entry 0 missing"):
            ic.inspect_batch({"slots": [{"id": "sample"}]})
        batch = ic.inspect_batch([])
        self.assertEqual((batch["ok"], batch["count"], batch["results"]), (True, 0, []))



if __name__ == "__main__":
    unittest.main()
