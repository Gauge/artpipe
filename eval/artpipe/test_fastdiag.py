"""Offline tests for fast diagnostics (`./art inspect --diag`, tools/artpipe/fastdiag.py)."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image, ImageDraw, ImageFont, PngImagePlugin

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
sys.path.insert(0, str(ROOT / "eval/artpipe/fastdiag"))

import fastdiag_bench as bench  # noqa: E402
import fastdiag  # noqa: E402
import main as art_main  # noqa: E402


def _scene(w=256, h=256, seed=0):
    """Smooth gradient background, a few shapes and mild texture: a stand-in for a clean render."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.stack([60 + 120 * xx / w, 80 + 100 * yy / h, 140 + 60 * (xx + yy) / (w + h)], -1)
    for _ in range(5):
        cx, cy, r = rng.integers(30, w - 30), rng.integers(30, h - 30), rng.integers(10, 40)
        disk = (xx - cx) ** 2 + (yy - cy) ** 2 < r * r
        img[disk] = rng.integers(20, 235, 3)
    img += rng.normal(0, 1.0, img.shape)
    return img.clip(0, 255).astype(np.uint8)


def _figure(w=200, h=300):
    """A plain light background with one upright figure-like shape."""
    a = np.full((h, w, 3), 225, np.uint8)
    a[40:260, 80:120] = (60, 90, 160)
    a[20:60, 85:115] = (230, 180, 150)
    return a


class FastDiagTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _save(self, name, arr, **kw):
        p = self.dir / name
        Image.fromarray(arr).save(p, **kw)
        return str(p)

    def _m(self, path, groups=None, **kw):
        return fastdiag.measure(path, groups, **kw)

    def test_top_level_imports_stay_stdlib(self):
        code = "import sys; sys.path.insert(0, 'tools/artpipe'); import fastdiag, image_inspect; " \
               "print('numpy' in sys.modules, 'PIL' in sys.modules)"
        out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
        self.assertEqual(out.stdout.strip(), "False False")

    def test_clean_image_measures_every_group(self):
        m = self._m(self._save("clean.png", _scene()))
        self.assertNotIn("decode_error", m)
        for g in fastdiag.DEFAULT_GROUPS:
            with self.subTest(group=g):
                self.assertIn(g, m["groups"])
                self.assertNotIn("error", m["groups"][g])
        self.assertEqual(m["facts"], {})
        self.assertIn(m["style"]["detected"], fastdiag.COARSE)

    def test_catastrophic_frames_are_facts(self):
        for name, arr, fact in (("blank.png", np.full((128, 128, 3), 120, np.uint8), "uniform"),
                                ("black.png", np.zeros((128, 128, 3), np.uint8), "black_frame"),
                                ("magenta.png", np.tile(np.uint8([255, 0, 255]), (128, 128, 1)), "magenta_frame")):
            with self.subTest(case=name):
                self.assertIn(fact, self._m(self._save(name, arr), ["catastrophic"])["facts"])

    def test_noise_raises_the_noise_estimate(self):
        clean = _scene()
        noisy = (clean + np.random.default_rng(1).normal(0, 15, clean.shape)).clip(0, 255).astype(np.uint8)
        a = self._m(self._save("c.png", clean), ["noise", "catastrophic"])
        b = self._m(self._save("n.png", noisy), ["noise", "catastrophic"])
        self.assertGreater(b["groups"]["noise"]["noise_sigma"], 4 * a["groups"]["noise"]["noise_sigma"])
        self.assertLess(b["groups"]["catastrophic"]["autocorr"], a["groups"]["catastrophic"]["autocorr"])

    def test_jpeg_quality_blocking_and_format_fact(self):
        arr = _scene(320, 320)
        png = self._m(self._save("a.png", arr), ["file", "tone"], style="pixel_art")
        jpg = self._m(self._save("a.jpg", arr, quality=20), ["file", "tone"], style="pixel_art")
        self.assertAlmostEqual(jpg["groups"]["file"]["jpeg_quality"], 20, delta=3)
        self.assertGreater(jpg["groups"]["tone"]["blockiness"], png["groups"]["tone"]["blockiness"] + 0.1)
        self.assertIn("format_unsuited", jpg["facts"])
        self.assertNotIn("format_unsuited", png["facts"])
        # The style fact needs a declared style; the detected class never states one.
        self.assertNotIn("format_unsuited", self._m(self._save("b.jpg", arr, quality=20), ["file"])["facts"])

    def test_truncated_file_is_reported_and_still_measured(self):
        p = Path(self._save("t.png", _scene()))
        data = p.read_bytes()
        p.write_bytes(data[: len(data) // 2])
        m = self._m(str(p), ["file", "catastrophic"])
        self.assertTrue(m["groups"]["file"]["truncated"])
        self.assertIn("truncated", m["facts"])

    def test_undecodable_file_is_a_fact(self):
        p = self.dir / "x.png"
        p.write_bytes(b"not an image")
        m = self._m(str(p))
        self.assertIn("decode_error", m)
        self.assertEqual(m["groups"], {})

    def test_banding_raises_the_step_height(self):
        yy, xx = np.mgrid[0:256, 0:256].astype(np.float32)
        grad = np.stack([xx * 0.4 + 40, yy * 0.3 + 60, (xx + yy) * 0.2 + 50], -1).astype(np.uint8)
        a = self._m(self._save("g.png", grad), ["tone"])["groups"]["tone"]
        b = self._m(self._save("b.png", (grad >> 4) << 4), ["tone"])["groups"]["tone"]
        self.assertGreater(b["band_step"], 2 * a["band_step"])

    def test_straight_seam_and_duplicate(self):
        arr = _scene(256, 256).astype(np.int16)
        seam = arr.copy()
        seam[:, 128:] += 9
        a = self._m(self._save("s0.png", arr.astype(np.uint8)), ["catastrophic", "resolution"])["groups"]
        b = self._m(self._save("s1.png", seam.clip(0, 255).astype(np.uint8)), ["catastrophic"])["groups"]
        self.assertGreater(b["catastrophic"]["seam_peak"], a["catastrophic"]["seam_peak"] + 1.0)
        half = arr[:, :128].astype(np.uint8)
        d = self._m(self._save("d.png", np.concatenate([half, half], 1)), ["resolution"])["groups"]["resolution"]
        self.assertGreater(d["dup_peak"], a["resolution"]["dup_peak"])
        self.assertAlmostEqual(abs(d["dup_shift"][0]), 0.5, delta=0.02)

    def test_saturation_and_washout_move_guidance(self):
        arr = _scene()
        grey = arr.astype(np.float32).mean(-1, keepdims=True)
        burnt = (grey + (arr - grey) * 2.5).clip(0, 255).astype(np.uint8)
        washed = (grey + (arr - grey) * 0.3).clip(0, 255).astype(np.uint8)
        g = {n: self._m(self._save(f"{n}.png", a), ["guidance"])["groups"]["guidance"]
             for n, a in (("c", arr), ("b", burnt), ("w", washed))}
        self.assertGreater(g["b"]["sat_clip"], g["c"]["sat_clip"])
        self.assertGreater(g["b"]["chroma_p95"], g["c"]["chroma_p95"])
        self.assertLess(g["w"]["chroma_p95"], g["c"]["chroma_p95"])

    def test_upscale_softness_and_exact_pixel_grid(self):
        arr = _scene(256, 256)
        soft = np.asarray(Image.fromarray(arr).resize((64, 64), Image.Resampling.BOX).resize((256, 256), Image.Resampling.BICUBIC))
        a = self._m(self._save("a.png", arr), ["sharpness"])["groups"]["sharpness"]
        b = self._m(self._save("b.png", soft), ["sharpness"])["groups"]["sharpness"]
        self.assertLess(b["octave"], 0.5 * a["octave"])
        sprite = np.random.default_rng(3).integers(0, 4, (24, 24))
        pal = np.uint8([[20, 20, 30], [200, 60, 60], [60, 180, 90], [240, 230, 200]])
        big = np.repeat(np.repeat(pal[sprite], 8, 0), 8, 1)
        m = self._m(self._save("px.png", big), ["style"])
        self.assertEqual(m["groups"]["style"]["exact_grid"], 8)
        self.assertEqual(m["style"]["detected"], "pixel_art")

    def test_matte_separates_remote_specks_compact_holes_and_fringe(self):
        from scipy.ndimage import binary_dilation

        yy, xx = np.ogrid[:256, :256]
        disc = (xx - 128) ** 2 + (yy - 128) ** 2 < 65 ** 2
        base = np.zeros((256, 256, 4), np.uint8)
        base[disc] = [50, 90, 160, 255]
        clean = self._m(self._save("disc.png", base), ["matte"])["groups"]["matte"]
        ring = base.copy()
        ring[binary_dilation(disc, iterations=3) & ~disc] = [250, 250, 250, 160]
        halo = self._m(self._save("halo.png", ring), ["matte"])["groups"]["matte"]
        self.assertGreater(halo["fringe_contrast"], 0.3)
        self.assertGreater(halo["edge_alpha_profile"], clean["edge_alpha_profile"])

        dots = base.copy()
        for x in range(20, 240, 22):
            dots[20:23, x:x + 3] = [50, 90, 160, 255]
        measured = self._m(self._save("dots.png", dots), ["matte"])["groups"]["matte"]
        self.assertGreater(measured["speck_area_share"], 0.005)
        gaps = base.copy()
        gaps[121:127, 121:127, 3] = 0
        gaps[143:146, 100:121, 3] = 0
        measured = self._m(self._save("gaps.png", gaps), ["matte"])["groups"]["matte"]
        self.assertEqual(measured["stray_holes"], 1)

    def test_safety_uses_model_probabilities_and_pinned_operating_point(self):
        p = self._save("safety.png", _scene())
        with mock.patch("fastdiag_safety.classify", return_value={"nsfw": 0.7, "normal": 0.3}):
            result = self._m(p, ["safety"])
        values = result["groups"]["safety"]
        self.assertEqual(values["explicit_score"], 0.7)
        self.assertEqual(values["operating_point"]["score"], 0.5)
        self.assertIn("revision", values["model"])
        self.assertIn("explicit", result["facts"])
        with mock.patch("fastdiag_safety.classify", return_value=None):
            self.assertIsNone(self._m(p, ["safety"])["groups"]["safety"]["explicit_score"])

    def test_niqe_degrades_on_noise_and_blurred_upscale(self):
        from scipy.ndimage import gaussian_filter

        rng = np.random.default_rng(12)
        grey = _scene(384, 384).mean(-1) + 3 * gaussian_filter(rng.normal(0, 10, (384, 384)), 1)
        scene = np.repeat(np.uint8(np.clip(grey, 0, 255))[..., None], 3, axis=2)
        blurred = Image.fromarray(scene).resize((96, 96), Image.Resampling.BOX).resize((384, 384), Image.Resampling.BICUBIC)
        noise = rng.normal(0, 15, size=scene.shape[:2])[..., None]
        paths = [self._save("clean.png", scene), self._dump("blurred", blurred),
                 self._save("noisy.png", np.uint8(np.clip(scene + noise, 0, 255)))]
        scores = [self._m(path, ["quality"])["groups"]["quality"]["niqe"] for path in paths]
        self.assertLess(scores[0], scores[1])
        self.assertLess(scores[0], scores[2])
        self.assertEqual(self._m(paths[0], ["quality"])["groups"]["quality"]["niqe"], scores[0])

    def test_style_phrases_match_the_bench_recipe(self):
        import fastdiag_prompt
        recipe = Path(__file__).resolve().parent / "blocks/corpus/recipe.json"
        self.assertEqual(fastdiag_prompt.style_descriptions(), json.loads(recipe.read_text())["styles"])

    def test_prompt_group_settings_phrases_and_rank(self):
        p = self._save("prompt.png", _scene())
        with mock.patch("fastdiag_prompt.style_descriptions", return_value={"photoreal": "photo", "line_art": "ink"}), \
                mock.patch("fastdiag_prompt.scores", return_value=[1.0, 0.8, 0.2, 0.75, 0.3]) as score:
            data = self._m(p, ["prompt"], style="photoreal",
                           settings={"prompt": "a river, pine trees"})["groups"]["prompt"]
        self.assertEqual(score.call_args.args[1], ["a river, pine trees", "a river", "pine trees", "photo", "ink"])
        self.assertEqual(data["prompt_score"], 1.0)
        self.assertEqual(data["weakest_phrase"], "pine trees")
        self.assertEqual(data["style_rank"], 1)

        graph = {"1": {"class_type": "CLIPTextEncode", "inputs": {"text": "positive"}},
                 "2": {"class_type": "CLIPTextEncode", "inputs": {"text": "negative"}},
                 "3": {"class_type": "KSampler", "inputs": {"positive": ["1", 0], "negative": ["2", 0]}}}
        self.assertEqual(fastdiag.embedded_settings({"prompt": json.dumps(graph)})["prompt"], "positive")

    def test_body_diagnostics_visible_limbs_and_face_ratio(self):
        p = self._save("body.png", _scene())
        points = np.full((33, 2), 0.5)
        with mock.patch("fastdiag_body.poses", return_value=[(points, np.ones(33))]), \
                mock.patch("fastdiag_body.faces", return_value=[[1, 1, 30, 40], [40, 1, 65, 38]]), \
                mock.patch("fastdiag_body.unexplained", return_value=0):
            data = self._m(p, ["body"])["groups"]["body"]
        self.assertEqual(data["people"], 1)
        self.assertEqual(data["faces_per_person"], 2.0)
        self.assertEqual(data["limbs"], [{"arms": 2, "legs": 2, "limb_conf_min": 1.0}])

    def test_hand_diagnostics_judgeability_and_missing_detector(self):
        detector = mock.Mock()
        points = [[70 + 4 * i, 78 + (i % 5) * 18] for i in range(21)]
        detector.detect_padded.return_value = [{"keypoints": points, "confidence": 0.92, "handedness": "Right"}]
        p = self._save("hand.png", _scene())
        measured = {"cannot_judge": False, "keypoints": points, "finger_count": 5, "second_finger_count": 5}
        with mock.patch.object(fastdiag, "_hand_detector", return_value=detector), \
                mock.patch("hand_check.measure", return_value=measured):
            data = self._m(p, ["hands"])["groups"]["hands"]
            self.assertEqual(data["digit_counts"], [5])
            self.assertTrue(data["hands"][0]["judgeable"])
            self.assertEqual(data["hands"][0]["score"], 0.92)
            detector.detect_padded.return_value = []
            self.assertEqual(self._m(p, ["hands"])["groups"]["hands"]["hands_found"], 0)
        with mock.patch.object(fastdiag, "_hand_detector", return_value=None):
            self.assertIsNone(self._m(p, ["hands"])["groups"]["hands"]["hands_found"])

    def test_periodic_seam_pitch_and_scene_rotation(self):
        x = np.arange(1024)
        base = np.uint8(40 + x * 0.14)
        clean = np.repeat(np.broadcast_to(base[None, :, None], (384, 1024, 1)), 3, axis=-1)
        planted = clean + np.uint8((x // 256 % 2) * 4)[None, :, None]
        c = self._m(self._save("gradient.png", clean), ["catastrophic"])["groups"]["catastrophic"]
        s = self._m(self._save("seams.png", planted), ["catastrophic"])["groups"]["catastrophic"]
        self.assertLess(c["seam_pitch_ratio"], 1.5)
        self.assertEqual(s["seam_pitch"], 256)
        self.assertGreater(s["seam_pitch_ratio"], 3)
        striped = Image.new("RGB", (512, 512), "white")
        for y in range(0, 512, 40):
            ImageDraw.Draw(striped).rectangle((0, y, 511, y + 15), fill="black")
        rotated = striped.rotate(5, Image.Resampling.BILINEAR).crop((28, 28, 484, 484))
        frame = self._m(self._dump("rotated", rotated), ["framing"])["groups"]["framing"]
        self.assertAlmostEqual(frame["scene_tilt"], 5, delta=1)

    def test_sheet_grid_baseline_and_frame_scale(self):
        def sheet(shift):
            rgba = np.zeros((128, 256, 4), dtype=np.uint8)
            for row in range(2):
                for col in range(4):
                    y = 24 + 64 * row + (shift if (row, col) == (0, 2) else 0)
                    x = 16 + 64 * col
                    rgba[y:y + 32, x:x + 32] = (40, 110, 200, 255)
            return rgba

        clean = self._m(self._save("sheet.png", sheet(0)), ["sheet"])["groups"]["sheet"]
        self.assertEqual(clean["grid"], [4, 2])
        self.assertEqual(clean["baseline_spread"], 0)
        self.assertEqual(clean["scale_spread"], 0)
        shifted = self._m(self._save("shifted.png", sheet(5)), ["sheet"],
                          settings={"sheet": {"columns": 4, "rows": 2}})["groups"]["sheet"]
        self.assertEqual(shifted["baseline_spread"], 5)

    def test_line_art_width_and_detached_ink(self):
        line = Image.new("RGB", (512, 512), "white")
        draw = ImageDraw.Draw(line)
        draw.rectangle((130, 130, 382, 382), outline="black", width=3)
        clean = self._m(self._dump("line", line), ["style"], style="line_art")["groups"]["style"]
        self.assertLess(clean["stroke_width_cv"], 0.15)
        self.assertEqual(clean["stray_marks"], 0)
        self.assertGreater(clean["paper_purity"], 0.99)
        for x in range(20, 500, 48):
            draw.rectangle((x, 28, x + 1, 29), fill="black")
        dotted = self._m(self._dump("dotted", line), ["style"], style="line_art")["groups"]["style"]
        self.assertEqual(dotted["stray_marks"], 10)

    def test_cell_palette_merges_perceptually_close_colours(self):
        palette = np.uint8([[[150, 150, 150], [154, 150, 150], [230, 230, 230]]])
        self.assertEqual(fastdiag._cell_palette_size(palette, fastdiag.oklab_u8(palette)), 2)

    def test_pixel_extras_separate_soft_edges_from_mixed_scale(self):
        palette = np.uint8([[15, 20, 30], [210, 40, 60], [40, 190, 80], [240, 220, 190]])
        im = Image.fromarray(palette[np.random.default_rng(3).integers(0, 4, (24, 24))])
        exact = im.resize((192, 192), Image.Resampling.NEAREST)
        soft = im.resize(exact.size, Image.Resampling.BILINEAR)
        mixed = Image.new("RGB", (288, 192), tuple(np.asarray(im)[0, 0]))
        mixed.paste(exact)
        mixed.paste(im.resize((96, 96), Image.Resampling.NEAREST), (192, 0))
        results = [self._m(self._dump(name, image), ["style"], style="pixel_art")["groups"]["style"]
                   for name, image in (("exact", exact), ("soft", soft), ("mixed", mixed))]
        self.assertEqual(results[0]["aa_share"], 0)
        self.assertEqual(results[0]["scale_mix"], 0)
        self.assertEqual(results[0]["cells"], [24, 24])
        self.assertEqual(results[0]["palette_cells"], 4)
        self.assertGreater(results[1]["aa_share"], 0.1)
        self.assertGreater(results[2]["scale_mix"], 0.05)

    def test_text_group_measures_strokes_and_mocked_recognition(self):
        base = np.broadcast_to(np.arange(256, dtype=np.uint8)[None, :, None], (256, 256, 3))
        clean = self._save("gradient.png", base)
        lettering = Image.fromarray(base)
        ImageDraw.Draw(lettering).text((10, 16), "HELLO WORLD",
                                      font=ImageFont.load_default(size=24), fill="black")
        path = self._dump("lettering", lettering)
        with mock.patch("fastdiag_ocr.read_text", return_value=None):
            self.assertEqual(self._m(clean, ["text"])["groups"]["text"]["text_components"], 0)
            signature = dict(bench.text_corruptions(Image.fromarray(base)))["signature"]
            sig = self._m(self._dump("signature", signature), ["text"])["groups"]["text"]
            self.assertEqual(sig["corner"], "br")
            self.assertGreater(sig["corner_mark"], 1)
        with mock.patch("fastdiag_ocr.read_text", return_value=[("hello world 10 xxyyz", 0.92)]):
            result = self._m(path, ["text"])
        self.assertGreaterEqual(result["groups"]["text"]["text_components"], 1)
        self.assertEqual(result["groups"]["text"]["gibberish"], 0.25)
        self.assertIn("text_present", result["facts"])
        rows = {"metrics": {"text.text_components": {"all": {"lo": 0, "hi": 0, "n": 8}}}}
        with mock.patch("fastdiag_ocr.read_text", return_value=None):
            advisory = fastdiag.diagnose([path], ["text"], ranges=rows)["results"][0]
        self.assertEqual(advisory["groups"]["text"]["text_components"]["outside"], "high")
        self.assertEqual(advisory["findings"], [])

    def test_detected_style_uses_ranges_only_with_strong_evidence(self):
        rng = np.random.default_rng(4)
        palette = np.uint8([[5, 20, 30], [220, 40, 60], [40, 190, 80], [240, 220, 200]])
        cells = palette[rng.integers(0, 4, (24, 24))]
        sprite = np.repeat(np.repeat(cells, 6, axis=0), 6, axis=1)
        p = self._save("sprite.png", sprite)
        smooth = self._save("smooth.png", np.broadcast_to(np.arange(192, dtype=np.uint8)[None, :, None],
                                                        (192, 192, 3)))
        rows = {"metrics": {"noise.noise_sigma": {
            "pixel_art": {"lo": 0, "hi": 1, "n": 8}, "all": {"lo": 0, "hi": 6, "n": 90},
        }}}
        pixel, gradient = fastdiag.diagnose([p, smooth], ["noise"], ranges=rows)["results"]
        self.assertEqual(pixel["style"]["detected"], "pixel_art")
        self.assertEqual(pixel["style"]["confidence"], "high")
        self.assertEqual(pixel["groups"]["noise"]["noise_sigma"]["range_of"], "pixel_art (n=8)")
        self.assertEqual(gradient["style"]["confidence"], "low")
        self.assertNotEqual(gradient["style"]["detected"], "pixel_art")
        self.assertEqual(gradient["groups"]["noise"]["noise_sigma"]["range_of"], "all (n=90)")
        declared = fastdiag.diagnose([p], ["noise"], style="photoreal", ranges=rows)["results"][0]
        self.assertEqual(declared["groups"]["noise"]["noise_sigma"]["range_of"], "all (n=90)")

    def test_advisory_semantic_groups_stay_off_the_default_path(self):
        # Project decision: hands, body, prompt and quality are opt-in and advisory.
        for name in ("hands", "body", "prompt", "quality", "safety", "text"):
            self.assertNotIn(name, fastdiag.DEFAULT_GROUPS)
            self.assertNotIn(name, fastdiag.parse_groups(None))
        rows = {"metrics": {"quality.niqe": {"all": {"lo": 0, "hi": 1, "n": 90}}}}
        groups = {"quality": {"niqe": 50.0}}
        self.assertEqual(fastdiag._attach(groups, rows, None, None, {}), [])
        self.assertEqual(groups["quality"]["niqe"]["outside"], "high")

    def test_framing_reports_edge_contact_and_one_figure(self):
        a = _figure()
        f = self._m(self._save("f.png", a), ["framing"])["groups"]["framing"]
        self.assertEqual(f["background"], "flat")
        self.assertEqual(f["figures"], 1)
        self.assertEqual(f["max_contact"], 0.0)
        cut = np.ascontiguousarray(a[120:, :])
        g = self._m(self._save("cut.png", cut), ["framing"])["groups"]["framing"]
        self.assertGreater(g["max_contact"], 0.05)

    def test_matte_on_transparent_image(self):
        rgba = np.zeros((128, 128, 4), np.uint8)
        rgba[30:100, 30:100] = (200, 80, 40, 255)
        rgba[5, 5] = (200, 80, 40, 255)
        rgba[60:64, 60:64, 3] = 0
        m = self._m(self._save("m.png", rgba), ["matte", "file"])
        mt = m["groups"]["matte"]
        self.assertTrue(mt["transparent"])
        self.assertEqual(mt["specks"], 1)
        self.assertEqual(mt["holes"], 1)
        self.assertGreater(m["groups"]["file"]["alpha_used"], 0.5)

    def test_embedded_comfyui_and_a1111_settings(self):
        graph = {"3": {"class_type": "KSampler", "inputs": {"steps": 6, "cfg": 14.0, "sampler_name": "euler",
                                                           "scheduler": "normal", "denoise": 1.0, "seed": 5,
                                                           "model": ["4", 0]}},
                 "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "sd_xl_base_1.0.safetensors"}},
                 "5": {"class_type": "EmptyLatentImage", "inputs": {"width": 256, "height": 256, "batch_size": 1}}}
        info = PngImagePlugin.PngInfo()
        info.add_text("prompt", json.dumps(graph))
        p = self.dir / "e.png"
        Image.fromarray(_scene()).save(p, pnginfo=info)
        m = self._m(str(p), ["file", "resolution"])
        s = m["settings"]
        self.assertEqual((s["steps"], s["cfg"], s["sampler"], s["width"]), (6, 14.0, "euler", 256))
        self.assertEqual(m["groups"]["resolution"]["family"], "sdxl")
        a1111 = fastdiag.embedded_settings({"parameters": "a cat\nNegative prompt: x\nSteps: 20, Sampler: Euler a, "
                                                           "CFG scale: 7, Seed: 1, Size: 512x768, Model: v1-5"})
        self.assertEqual((a1111["steps"], a1111["cfg"], a1111["width"], a1111["height"]), (20, 7, 512, 768))

    def test_ranges_attach_findings_and_associated_settings(self):
        p = self._save("n.png", (_scene() + np.random.default_rng(2).normal(0, 20, (256, 256, 3))).clip(0, 255).astype(np.uint8))
        rows = {"metrics": {"noise.noise_sigma": {"flat": {"lo": 0.0, "hi": 2.0, "n": 30, "clean_outside": 0.125},
                                                  "all": {"lo": 0.0, "hi": 3.0, "n": 90}},
                            "noise.hf_mf": {"photoreal": {"lo": 0.0, "hi": 99.0, "n": 3}}},
                "schema": fastdiag.RANGES_SCHEMA, "clean_outside": {"flat": {"n": 30, "rate": 0.25}}}
        res = fastdiag.diagnose([p], ["noise"], style="cel_anime", settings={"steps": 3}, ranges=rows)
        r = res["results"][0]
        ns = r["groups"]["noise"]["noise_sigma"]
        self.assertEqual(ns["outside"], "high")
        self.assertEqual(ns["range_of"], "flat (n=30)")
        self.assertEqual(ns["clean_outside"], 0.125)
        self.assertEqual(r["clean_outside"], 0.25)
        self.assertEqual(ns["associated"]["steps"], 3)
        self.assertIsNone(r["groups"]["noise"]["hf_mf"]["range"])  # no row with enough images
        self.assertEqual(r["findings"][0]["metric"], "noise.noise_sigma")
        self.assertEqual(r["findings"][0]["kind"], "outside_range")
        self.assertEqual(res["ranges"]["file"], "workflows/artpipe/tuning/fastdiag_ranges.json")
        # Weak style evidence and unrecognised declarations use the all-images row.
        for declared in (None, "watercolour"):
            rows["metrics"]["noise.noise_sigma"][r["style"]["detected"]] = {"lo": 0.0, "hi": 2.5, "n": 30}
            r = fastdiag.diagnose([p], ["noise"], style=declared, ranges=rows)["results"][0]
            self.assertEqual(r["groups"]["noise"]["noise_sigma"]["range_of"], "all (n=90)")
        blank = fastdiag.diagnose([self._save("blank.png", np.full((64, 64, 3), 120, np.uint8))], ["catastrophic"],
                                  ranges=rows)["results"][0]
        self.assertEqual(blank["findings"][0], {"kind": "fact", "fact": "uniform",
                                                "detail": blank["findings"][0]["detail"]})

    def test_denoise_calibration_jobs_keep_seed_and_reuse_midpoint(self):
        from types import SimpleNamespace

        prompt = bench.prompts()[0]
        pid = prompt["pid"]
        recorded = [{"id": f"gen/{pid}_k_clean", "source": {"manifest": "output/artpipe/run/manifest.json",
                                                           "step": f"{pid}_k_clean"}},
                    {"id": f"gen/{pid}_i2i_mid"}]
        with mock.patch.object(bench, "load_manifest", return_value={"cases": recorded}):
            report = bench._calibration_jobs(self.dir, [prompt], SimpleNamespace(name="calibration"))
        steps = json.loads(Path(report["jobs"][0]).read_text())["steps"]
        self.assertEqual([s["denoise"] for s in steps], [0.2, 0.35, 0.6, 0.75])
        self.assertTrue(all(s["seed"] == 17 and s["input"] == f"@run:{pid}_k_clean/primary" for s in steps))

    def test_denoise_and_batch_ranges_use_the_requested_context(self):
        rows = {"denoise:0.2": {"lo": 0.85, "hi": 1, "n": 7},
                "denoise:0.45": {"lo": 0.5, "hi": 0.95, "n": 7},
                "denoise:0.75": {"lo": 0.1, "hi": 0.75, "n": 7}}
        self.assertEqual(fastdiag._range_row(rows, None, None, 0.39)[0], "denoise:0.45")
        self.assertEqual(fastdiag._range_row(rows, None, None, 1.0)[0], "denoise:0.75")
        p = self._save("batch-1.png", _scene(seed=11))
        q = self._save("batch-2.png", _scene(seed=12))
        ranges = {"metrics": {"batch.max_pair_corr": {"rendered": {"lo": 0.5, "hi": 0.8, "n": 8}}}}
        batch = fastdiag.diagnose([p, q], ["batch"], style="photoreal", ranges=ranges)["batch"]
        self.assertEqual(batch["metrics"]["max_pair_corr"]["range_of"], "rendered (n=8)")
        self.assertEqual(batch["metrics"]["max_pair_corr"]["value"], batch["max_pair_corr"])

    def test_input_and_batch_groups(self):
        a = _scene(seed=1)
        pa, pb = self._save("a.png", a), self._save("b.png", _scene(seed=7))
        res = fastdiag.diagnose([pa, pa, pb], ["input"], init=pa, ranges={})
        self.assertAlmostEqual(res["results"][0]["groups"]["input"]["init_corr"]["value"], 1.0, places=3)
        self.assertLess(res["results"][2]["groups"]["input"]["init_corr"]["value"], 0.9)
        self.assertAlmostEqual(res["batch"]["max_pair_corr"], 1.0, places=3)
        with self.assertRaises(ValueError):
            fastdiag.diagnose([pa], ["input"])
        with self.assertRaises(ValueError):
            fastdiag.parse_groups(["nope"])

    def test_cli_diag_and_list(self):
        p = self._save("c.png", _scene())
        buf = io.StringIO()
        with mock.patch.object(sys, "argv", ["art", "inspect", p, "--diag", "file,noise", "--style", "photoreal",
                                             "--settings", '{"steps": 4}']), contextlib.redirect_stdout(buf):
            code = art_main.cli()
        doc = json.loads(buf.getvalue())
        self.assertEqual(code, 0)
        self.assertEqual(doc["schema"], "artpipe.inspect/1")
        self.assertEqual(sorted(doc["results"][0]["groups"]), ["file", "noise"])
        self.assertEqual(doc["results"][0]["settings"]["steps"], 4)
        self.assertEqual(doc["cost"]["vlm_calls"], 0)
        buf = io.StringIO()
        with mock.patch.object(sys, "argv", ["art", "inspect", "--list"]), contextlib.redirect_stdout(buf):
            art_main.cli()
        self.assertIn("noise", json.loads(buf.getvalue())["diag_groups"])

    def test_clean_outside_counts_use_held_out_rows_and_valid_values(self):
        from collections import Counter, defaultdict

        rows = [{"style": "line_art", "values": {"style.ink_share": 0.2}} for _ in range(8)]
        rows.append({"style": "line_art", "values": {"style.ink_share": 0.8}})
        rows.append({"style": "line_art", "values": {}})
        counts = defaultdict(Counter)
        for i, row in enumerate(rows):
            held_out = bench.fit_ranges(rows[:i] + rows[i + 1:])
            bench._record_clean_outside(row, held_out, counts)
        self.assertEqual(counts[("style.ink_share", "line_art")], {"n": 9, "outside": 1})
        self.assertEqual(bench._rate(counts[("style.ink_share", "all")]), 0.1111)

    def test_external_ranges_preserve_the_last_expected_catch(self):
        from fastdiag_external_ranges import fit

        range_row = {"lo": 0.0, "hi": 1.0, "n": 12}
        ranges = {"metrics": {name: {"all": dict(range_row)}
                              for name in ("noise.noise_sigma", "tone.clip_black")}}
        corruptions = [{"label": "noise", "style": "photoreal", "denoise": None, "facts": [],
                        "values": {"noise.noise_sigma": 1.5, "tone.clip_black": 1.5}}]
        tuning = [{"family": str(i % 4), "diag": {"undeclared": {"values": {
            "noise.noise_sigma": 2.0, "tone.clip_black": 2.0}}}} for i in range(16)]
        table, accepted, rejected, caught = fit(ranges, corruptions, tuning, [])
        self.assertAlmostEqual(table["noise.noise_sigma"]["all"]["hi"], 1.499999)
        self.assertGreaterEqual(table["tone.clip_black"]["all"]["hi"], 2.0)
        self.assertEqual(set(accepted), {("noise.noise_sigma", "all"), ("tone.clip_black", "all")})
        self.assertEqual(rejected[0]["metric"], "noise.noise_sigma")
        self.assertTrue(rejected[0]["clamped"])
        self.assertEqual(caught, {"noise": 1})

    def test_denoise_colour_change_caps_the_upper_band_tail(self):
        metric = "input.init_de"
        values = (0.0249, 0.0257, 0.0318, 0.038, 0.0421, 0.0441, 0.0469, 0.0488,
                  0.0502, 0.06, 0.0602, 0.0717, 0.0836, 0.0872)
        rows = [{"style": "photoreal", "denoise": 0.75, "values": {metric: value}} for value in values]
        table = bench.fit_ranges(rows)[metric]
        self.assertEqual(table["denoise:0.75"]["hi"], 0.0972)
        self.assertGreater(table["photoreal"]["hi"], table["denoise:0.75"]["hi"])

    def test_bench_fences_and_synthetic_labels(self):
        lo, hi = bench.fence([0.0] * 10, floor=0.01)
        self.assertEqual((lo, hi), (-0.01, 0.01))
        lo, hi = bench.fence([0.6, 0.62, 0.65, 0.66, 0.7, 0.72, 0.75, 0.8], bounded=True)
        self.assertLess(hi, 0.99)
        self.assertGreater(lo, 0.0)
        lo, hi = bench.fence([1.0, 2.0, 3.0, 4.0, 200.0])
        self.assertLess(lo, 1.0)
        self.assertGreaterEqual(hi, 200.0)
        src = {"path": self._save("s.png", _scene(96, 96)), "id": "x"}
        import random

        labels = [lab for lab, _ in bench.corruptions(src, random.Random(1))]
        self.assertEqual(set(labels) - set(bench.EXPECT), set())
        self.assertEqual(len(labels), len(set(labels)))
        rgba = np.zeros((160, 160, 4), np.uint8)
        rgba[30:130, 40:120] = (90, 60, 200, 255)
        cut = {"path": self._save("cut.png", rgba), "id": "y"}
        made = dict(bench.matte_corruptions(cut, random.Random(1)))
        self.assertEqual(sorted(made), ["matte_halo", "matte_holes", "matte_specks"])
        m = {k: fastdiag.measure(self._dump(k, v), ["matte"])["groups"]["matte"] for k, v in made.items()}
        clean = fastdiag.measure(cut["path"], ["matte"])["groups"]["matte"]
        self.assertGreater(m["matte_specks"]["specks"], clean["specks"])
        self.assertGreater(m["matte_holes"]["holes"], clean["holes"])
        self.assertGreater(m["matte_halo"]["partial_share"], clean["partial_share"])

    def _dump(self, name, im):
        p = self.dir / f"{name}.png"
        im.save(p)
        return str(p)


if __name__ == "__main__":
    unittest.main()
