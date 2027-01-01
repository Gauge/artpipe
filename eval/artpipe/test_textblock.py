"""Unit tests for the `textblock` building block (find and remove text)."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest
import unittest.mock

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools" / "artpipe") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools" / "artpipe"))

import capabilities.textblock.plan as tb_plan  # noqa: E402
import capabilities.textblock.run as tb_run  # noqa: E402
import registry  # noqa: E402
import textblock  # noqa: E402


def _font(size: int = 32, cjk: bool = False):
    candidates = (
        [
            "/usr/share/fonts/google-noto-sans-cjk-vf-fonts/NotoSansCJK-VF.ttc",
            "/usr/share/fonts/google-droid-sans-fonts/DroidSansFallbackFull.ttf",
        ]
        if cjk
        else [
            "/usr/share/fonts/liberation-sans-fonts/LiberationSans-Bold.ttf",
            "/usr/share/fonts/adwaita-mono-fonts/AdwaitaMono-Regular.ttf",
            "/usr/share/fonts/google-carlito-fonts/Carlito-BoldItalic.ttf",
        ]
    )
    for p in candidates:
        if Path(p).is_file():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _has_ppocr() -> bool:
    try:
        from startup_env import load_onnxruntime
        load_onnxruntime()

        textblock.find_ppocr_dir()
        return True
    except (ImportError, FileNotFoundError):
        return False


class TextblockPlanTests(unittest.TestCase):
    def test_no_ocr_regions_still_deliver_a_valid_mask_directory(self):
        import acceptance

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "café.png"
            Image.new("RGB", (32, 24), "#5588bb").save(src)
            mask = Image.new("L", (32, 24))
            ImageDraw.Draw(mask).rectangle((7, 8, 15, 13), fill=255)
            mask.save(root / "letters.png")
            for mode in ("find", "remove"):
                with self.subTest(mode=mode):
                    step = dict(kind="textblock", input=str(src), mode=mode)
                    if mode == "remove":
                        step["mask"] = str(root / "letters.png")
                    empty = dict(count=0, regions=[], mask=np.zeros((24, 32), dtype=np.uint8))
                    with unittest.mock.patch.object(textblock, "find_text", return_value=empty):
                        result = tb_run.run(step, root / mode, Path, None)
                    self.assertEqual(json.loads(result.read_text())["regions"], [])
                    masks = result.parent / "masks"
                    acceptance.Gates(step, {}).inspect(masks, primary=False)
                    self.assertEqual(list(masks.glob("*.png")), [])
                    self.assertEqual(json.loads((masks / "index.json").read_text())["regions"], [])

    def test_lama_clustering_and_dilation_scale_at_256_1024_and_4096(self):
        for side in (256, 1024, 4096):
            # Two text lines separated by 2% of image height must form ONE cluster at all three sizes.
            h, w = side, max(64, side // 16)
            rgb = np.full((h, w, 3), 120, dtype=np.uint8)
            hole = np.zeros((h, w), dtype=bool)
            gap = max(4, round(0.02 * side))
            band = max(4, round(0.01 * side))
            y0 = side // 2 - gap // 2 - band
            hole[y0:y0 + band, 4:w - 4] = True
            hole[y0 + band + gap:y0 + 2 * band + gap, 4:w - 4] = True
            calls = []

            class FakeSess:
                def run(self, _, feeds):
                    calls.append(feeds["mask"].copy())
                    return [feeds["image"] * 255.0]

            with unittest.mock.patch.object(textblock, "find_lama_path", return_value="lama.onnx"), \
                 unittest.mock.patch.object(textblock, "_lama_session", return_value=FakeSess()):
                textblock._lama_fill_rgb(rgb, hole)
            self.assertEqual(len(calls), 1, f"side={side}: expected 1 cluster, got {len(calls)}")
            # Mask in 512x512 LaMa space must remain non-empty and dilated.
            self.assertGreater(float(calls[0].sum()), 0.0, f"side={side}")

    def test_plugin_registered_without_errors(self):
        self.assertIn("textblock", registry.PLUGINS)
        self.assertNotIn("textblock", registry.ERRORS)

    def test_validation_and_conditional_outputs(self):
        tb_plan.validate({"kind": "textblock", "input": "a.png", "mode": "find", "engine": "ppocr"})
        tb_plan.validate({"kind": "textblock", "input": "a.png", "mode": "remove", "fill": "cpu"})
        tb_plan.validate({"kind": "textblock", "input": "a.png", "mode": "remove", "fill": "sdxl"})

        self.assertEqual(tb_plan.outputs({"mode": "find"}), {})
        rem_out = tb_plan.outputs({"mode": "remove"})
        self.assertIn("clean.png", rem_out)
        self.assertIn("text_layer.png", rem_out)

        self.assertEqual(tb_plan.needs({"mode": "find", "engine": "ppocr"})["group"], "cpu")
        self.assertEqual(tb_plan.needs({"mode": "remove", "fill": "cpu"})["group"], "cpu")
        self.assertEqual(tb_plan.needs({"mode": "remove", "fill": "sdxl"})["group"], "comfy/sdxl")

        lic = tb_plan.licence({"mode": "remove", "engine": "ppocr", "fill": "sdxl"})
        self.assertEqual(lic["ocr"]["license"], "Apache-2.0")
        self.assertIn("fill", lic)

        with self.assertRaises(ValueError):
            tb_plan.validate({"kind": "textblock", "input": "a.png", "mode": "find", "mask": "m.png"})
        with self.assertRaises(ValueError):
            tb_plan.validate({"kind": "textblock", "input": "a.png", "engine": "ppocr", "device": "cuda"})
        with self.assertRaises(ValueError):
            tb_plan.validate({"kind": "textblock", "input": "a.png", "mode": "remove", "mask_grow": -1})

    def test_unreadable_scripts_are_refused_in_plain_words_and_unreadable_regions_warn(self):
        tb_plan.validate({"kind": "textblock", "input": "a.png", "mode": "find", "engine": "ppocr", "script": "latin"})
        tb_plan.validate({"kind": "textblock", "input": "a.png", "mode": "find", "engine": "ppocr", "script": "chinese"})
        tb_plan.validate({"kind": "textblock", "input": "a.png", "mode": "find", "engine": "florence2", "script": "latin"})
        tb_plan.validate({"kind": "textblock", "input": "a.png", "mode": "find", "engine": "qwen3_vl", "script": "cyrillic"})
        tb_plan.validate({"kind": "textblock", "input": "a.png", "mode": "remove", "engine": "ppocr", "script": "arabic"})
        with self.assertRaisesRegex(ValueError, "Latin and Chinese.*cyrillic.*ppocr_v5"):
            tb_plan.validate({"kind": "textblock", "input": "a.png", "mode": "find", "engine": "ppocr", "script": "cyrillic"})
        with self.assertRaisesRegex(ValueError, "only read Latin.*japanese"):
            tb_plan.validate({"kind": "textblock", "input": "a.png", "mode": "find", "engine": "florence2", "script": "japanese"})
        with self.assertRaisesRegex(ValueError, "cannot reliably read.*korean"):
            tb_plan.validate({"kind": "textblock", "input": "a.png", "mode": "find", "engine": "qwen3_vl", "script": "korean"})
        for name in ("english", "Latin", "han"):
            tb_plan.validate({"kind": "textblock", "input": "a.png", "mode": "find", "engine": "ppocr", "script": name})
        with self.assertRaisesRegex(ValueError, "Latin and Chinese.*russian"):
            tb_plan.validate({"kind": "textblock", "input": "a.png", "mode": "find", "engine": "ppocr", "script": "russian"})
        with self.assertRaisesRegex(ValueError, "not a known script name"):
            tb_plan.validate({"kind": "textblock", "input": "a.png", "mode": "find", "engine": "ppocr", "script": "runes"})
        fake_region = [{
            "id": "text_000", "text": None, "readable": False, "confidence": 0.9, "text_confidence": None,
            "box": [10, 10, 50, 30], "box_norm": [0.1, 0.1, 0.5, 0.3], "polygon": [], "angle": 0.0,
            "curved": False, "area_px": 40, "kind": None, "kind_evidence": {}, "mask": np.ones((100, 100), np.uint8),
        }]
        with unittest.mock.patch.object(textblock, "_find_with_ppocr", return_value=fake_region):
            res = textblock.find_text(np.zeros((100, 100, 3), np.uint8), engine="ppocr")
        self.assertEqual(len(res["warnings"]), 1)
        self.assertIn("ppocr could not read", res["warnings"][0])
        self.assertIn("qwen3_vl", res["warnings"][0])

    def test_caller_mask_remove_without_ocr(self):
        # Caller-supplied mask removes text and keeps every pixel outside mask == 0 byte-identical
        h, w = 120, 200
        bg = np.full((h, w, 4), (65, 130, 185, 240), dtype=np.uint8)
        txt = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        ImageDraw.Draw(txt).text((24, 40), "REMOVE ME", fill=(250, 240, 60, 255), font=_font(26))
        comp = np.asarray(Image.alpha_composite(Image.fromarray(bg, "RGBA"), txt), dtype=np.uint8)
        mask = np.where(np.asarray(txt)[..., 3] > 0, 255, 0).astype(np.uint8)

        res = textblock.remove_text(comp, mask=mask, fill="cpu", mask_grow=1)
        self.assertEqual(res["outside_changed"], 0)
        self.assertEqual(res["alpha_max"], 0)
        self.assertEqual(res["fill_used"], "cpu_flat")
        # Flat background must recover exact background RGB (65, 130, 185) everywhere!
        rgb_err = int(np.abs(res["clean"][..., :3].astype(np.int16) - bg[..., :3].astype(np.int16)).max())
        self.assertEqual(rgb_err, 0)
        self.assertTrue(np.array_equal(res["clean"][..., 3], comp[..., 3]))
        self.assertLessEqual(res["recomposite_max"], 2)

    def test_mark_boxes_remove_the_strokes_and_keep_the_ground(self):
        rng = np.random.default_rng(5)
        for ground, ink in ((190, 40), (60, 215)):          # a dark and a light signature on rough ground
            plate = np.clip(ground + rng.normal(0, 5, (400, 600, 1)), 0, 255).astype(np.uint8).repeat(3, axis=2)
            im = Image.fromarray(plate)
            draw = ImageDraw.Draw(im)
            draw.line((0, 352, 599, 352), fill=(ink,) * 3, width=3)       # a line of the drawing that runs through the box
            plate = np.asarray(im).copy()
            draw.line([(430, 330), (445, 300), (460, 332), (475, 305), (490, 330), (530, 318)], fill=(ink,) * 3, width=3)
            signed = np.asarray(im)
            pen = (signed != plate).any(axis=2)
            with self.subTest(ink=ink):
                res = textblock.remove_text(signed, mark_boxes=[[420, 290, 540, 360]], fill="cpu")
                self.assertEqual((res["mask_source"], res["outside_changed"]), ("mark_boxes", 0))
                self.assertTrue((res["mask"][pen] > 0).all())
                self.assertLess((res["mask"] > 0).sum(), 5 * pen.sum())       # the strokes, not the 8400 px box
                self.assertLess(np.abs(res["clean"][..., 0].astype(int) - plate[..., 0])[pen].max(), 40)
                self.assertTrue(np.array_equal(res["clean"][345:, :, :3], plate[345:]))
                self.assertEqual(res["warnings"], [])
                empty = [100, 100, 300, 200]
                res = textblock.remove_text(plate, mark_boxes=[empty], fill="cpu")
                self.assertFalse(res["has_text"])
                self.assertIn(str(empty), res["warnings"][0])
                with tempfile.TemporaryDirectory() as tmp:      # one good and one empty box: the empty one is named
                    Image.fromarray(signed).save(Path(tmp) / "a.png")
                    step = {"input": "a.png", "mode": "remove", "mark_boxes": [[420, 290, 540, 360], empty], "fill": "cpu"}
                    tb_run.run(step, Path(tmp) / "out", lambda ref: Path(tmp) / ref, None)
                    note, = tb_run.warnings(step, Path(tmp) / "out")
                    self.assertIn(str(empty), note)
        for wrong in ([], [[1, 2, 3]], [[5, 5, 5, 9]], [[-1, 0, 4, 4]], [[0.5, 0, 4, 4]], "box"):
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                tb_plan.validate({"input": "a.png", "mode": "remove", "mark_boxes": wrong})
        for other in ({"mode": "find"}, {"mode": "remove", "mask": "m.png"}):
            with self.subTest(other=other), self.assertRaises(ValueError):
                tb_plan.validate({"input": "a.png", "mark_boxes": [[0, 0, 4, 4]], **other})
        with self.assertRaisesRegex(ValueError, "outside the 600x400 picture"):
            textblock.remove_text(plate, mark_boxes=[[500, 300, 700, 390]], fill="cpu")

    def test_opaque_plate_rounding_does_not_make_a_pale_text_rim(self):
        source = np.full((24, 32, 4), (254, 254, 254, 255), dtype=np.uint8)
        source[7:17, 11, :3] = (25, 25, 25)
        source[8:16, 12, :3] = (252, 255, 252)
        mask = np.zeros(source.shape[:2], dtype=np.uint8)
        mask[7:17, 11] = 255
        mask[8:16, 12] = 3

        result = textblock.remove_text(source, mask=mask, fill="cpu")
        alpha = result["text_layer"][..., 3]
        np.testing.assert_array_equal(alpha[7:17, 11], 255)
        self.assertLessEqual(int(alpha[8:16, 12].max()), 3)
        self.assertLessEqual(result["recomposite_max"], 2)

    def test_generative_fill_runs_through_the_capability_render(self):
        rng = np.random.default_rng(0)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            Image.fromarray(rng.integers(0, 255, (256, 256, 3), dtype=np.uint8), "RGB").save(tmp_p / "a.png")
            mask = np.zeros((256, 256), np.uint8)
            mask[100:120, 80:160] = 255
            Image.fromarray(mask, "L").save(tmp_p / "m.png")
            painted = tmp_p / "painted.png"
            Image.new("RGB", (1024, 1024), (10, 200, 30)).save(painted)
            step = {"kind": "textblock", "input": str(tmp_p / "a.png"), "mask": str(tmp_p / "m.png"), "mode": "remove", "fill": "sdxl"}
            with unittest.mock.patch.object(textblock, "_scratch_dir", lambda prefix: tempfile.TemporaryDirectory(prefix=prefix)):
                out = tb_run.run(step, tmp_p / "out", lambda p: Path(p), lambda graph: painted)
            self.assertEqual(json.loads(out.read_text())["fill_used"], "repaint_sdxl")
            with Image.open(tmp_p / "out/clean.png") as im:
                np.testing.assert_allclose(im.convert("RGB").getpixel((120, 110)), (10, 200, 30), atol=3)

    def test_palette_transparency_survives_and_a_full_mask_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            pixels = np.zeros((64, 64), np.uint8)
            pixels[20:40, 20:40] = 1
            im = Image.fromarray(pixels, "P")
            im.putpalette([255, 0, 0] + [0, 0, 255] * 255)
            im.save(tmp_p / "p.png", transparency=0)
            mask = np.zeros((64, 64), np.uint8)
            mask[25:30, 25:30] = 255
            Image.fromarray(mask, "L").save(tmp_p / "m.png")
            step = {"input": str(tmp_p / "p.png"), "mask": str(tmp_p / "m.png"), "mode": "remove", "fill": "cpu"}
            tb_run.run(step, tmp_p / "out", lambda p: Path(p), None)
            with Image.open(tmp_p / "out/clean.png") as clean:
                np.testing.assert_array_equal(np.asarray(clean.convert("RGBA"))[..., 3], pixels * 255)
        with self.assertRaisesRegex(ValueError, "whole picture"):
            textblock.remove_text(np.zeros((32, 32, 3), np.uint8), mask=np.full((32, 32), 255, np.uint8))

    def test_reading_order_does_not_depend_on_letter_size(self):
        boxes = [[10, 200, 300, 300], [200, 100, 260, 120], [10, 102, 90, 118], [320, 240, 360, 262]]
        got = textblock._reading_order([{"box": b} for b in boxes])
        self.assertEqual([r["box"] for r in got], [boxes[2], boxes[1], boxes[0], boxes[3]])
        self.assertEqual([r["id"] for r in got], [f"text_{i:03d}" for i in range(4)])

    def test_tight_mask_and_kind_classification_without_onnx(self):
        # Exercises _tight_letter_mask, _enclosed_hollow_fill, _detect_pixel_grid and _classify_kind directly
        w, h = 400, 240
        bg = Image.new("RGBA", (w, h), (52, 86, 134, 255))
        db = ImageDraw.Draw(bg)
        db.ellipse([90, 44, 310, 144], fill=(252, 252, 250, 255), outline=(22, 20, 28, 255), width=3)
        txt = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        ImageDraw.Draw(txt).text((128, 76), "ROOM 08", fill=(24, 22, 28, 255), font=_font(32))
        comp = np.asarray(Image.alpha_composite(bg, txt), dtype=np.uint8)
        rgb = comp[..., :3]
        truth_a = np.asarray(txt, dtype=np.uint8)[..., 3]

        prob = (truth_a.astype(np.float32) / 255.0) * 0.95
        reg = np.zeros((h, w), dtype=bool)
        reg[66:124, 118:288] = True
        tight = textblock._tight_letter_mask(comp, rgb, prob, reg, reg, has_alpha=False, grid_period=0)
        pred_m = tight >= 112
        truth_m = truth_a >= 112
        iou = float((pred_m & truth_m).sum()) / float(max(1, (pred_m | truth_m).sum()))
        self.assertGreater(iou, 0.85)

        ys, xs = np.nonzero(pred_m)
        box = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
        kind, _ = textblock._classify_kind(rgb, tight, box, angle=0.0, curved=False, text="ROOM 08")
        self.assertEqual(kind, "speech_bubble")

        # Nearest-neighbour 3x pixel grid detection
        small = np.random.default_rng(7).integers(0, 4, size=(32, 32), dtype=np.uint8)
        pal = np.array([[30, 40, 70], [90, 150, 95], [220, 180, 75], [180, 85, 70]], dtype=np.uint8)
        pix_rgb = np.asarray(Image.fromarray(pal[small], "RGB").resize((96, 96), Image.Resampling.NEAREST))
        self.assertEqual(textblock._detect_pixel_grid(pix_rgb), 3)


class WholeLetterTests(unittest.TestCase):
    def test_grey16_mask_keeps_partial_coverage(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mask.png"
            Image.fromarray(np.array([[0, 128, 255]], dtype=np.uint16) * 257).save(path)
            self.assertEqual(textblock._load_mask_u8(path, (3, 1)).tolist(), [[0, 128, 255]])

    def test_grey16_preserves_midtones(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gradient.png"
            Image.fromarray(np.array([[64, 128, 192]], dtype=np.uint16) * 257).save(path)
            self.assertEqual(textblock._load_rgba(path)[0][0, :, 0].tolist(), [64, 128, 192])

    def _word(self):
        """Solid 'o i l' with a cut last letter, as the detector returns it, and a frame around it."""
        full = Image.new("L", (420, 220))
        d = ImageDraw.Draw(full)
        d.ellipse((60, 80, 130, 150), fill=255)
        d.ellipse((80, 98, 110, 132), fill=0)           # the counter
        d.rectangle((160, 80, 176, 150), fill=255)
        d.ellipse((159, 52, 177, 70), fill=255)         # the dot
        d.rectangle((205, 80, 221, 150), fill=255)
        d.rectangle((240, 60, 256, 150), fill=255)      # the last letter
        found = np.asarray(full).copy()
        found[:75] = 0
        found[:, 230:] = 0
        d.rectangle((20, 15, 400, 205), outline=255, width=4)
        picture = np.full((220, 420, 3), (225, 220, 205), np.uint8)
        picture[np.asarray(full) > 0] = (60, 50, 70)
        return picture, found, np.asarray(full)

    def test_dots_and_the_last_letter_join_the_mask_and_a_frame_does_not(self):
        picture, found, full = self._word()
        got = textblock._whole_glyphs(picture, found, np.zeros(found.shape, bool)) > 127
        self.assertTrue(got[55:67, 165:171].all() and got[62:148, 242:254].all())
        self.assertFalse(got[:40].any() or got[:, :30].any() or got[108:122, 88:102].any())

    def test_a_speck_inside_a_letter_does_not_close_its_counter(self):
        _, found, _ = self._word()
        strokes = found > 0
        strokes[112:114, 94:97] = True                  # paper grain in the counter
        region = np.zeros(found.shape, bool)
        region[70:160, 50:235] = True
        filled = textblock._enclosed_hollow_fill(strokes, region)
        self.assertFalse(filled[102:110, 88:102].any())


@unittest.skipUnless(_has_ppocr(), "PP-OCRv4 ONNX weights not staged")
class TextblockRuntimeTests(unittest.TestCase):
    def test_no_text_and_text_like_patterns_return_empty(self):
        # Brick wall + picket fence + diagonal stripes (no text)
        im = Image.new("RGB", (480, 360), (185, 172, 158))
        d = ImageDraw.Draw(im)
        for row in range(0, 160, 24):
            off = 22 if (row // 24) % 2 else 0
            for col in range(-22 + off, 480, 46):
                d.rectangle([col, row, col + 42, row + 20], outline=(112, 86, 70), width=2)
        for col in range(16, 464, 20):
            d.rectangle([col, 200, col + 10, 340], fill=(232, 232, 226), outline=(88, 88, 82))

        found = textblock.find_text(im, engine="ppocr")
        self.assertEqual(found["count"], 0)
        self.assertFalse(found["has_text"])
        self.assertEqual(int(found["mask"].max()), 0)

        removed = textblock.remove_text(im, engine="ppocr", fill="cpu")
        self.assertEqual(removed["removed_pixels"], 0)
        self.assertTrue(np.array_equal(removed["clean"][..., :3], np.asarray(im)))
        self.assertEqual(int(removed["text_layer"].max()), 0)

    def test_find_tight_mask_counters_and_hollow_outlines(self):
        # Solid '0000' has 4 open counter holes; tight mask must NOT be a solid bounding rectangle
        w, h = 360, 160
        bg = Image.new("RGBA", (w, h), (45, 75, 125, 255))
        txt = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        ImageDraw.Draw(txt).text((40, 48), "ROOM 2008", fill=(245, 242, 230, 255), font=_font(40))
        comp = Image.alpha_composite(bg, txt)
        truth_m = np.asarray(txt)[..., 3] >= 128

        found = textblock.find_text(comp, engine="ppocr")
        self.assertGreaterEqual(found["count"], 1)
        joined_text = " ".join(r["text"] or "" for r in found["regions"]).replace(" ", "")
        self.assertIn("2008", joined_text)

        pred_m = found["mask"] >= 128
        iou = float((pred_m & truth_m).sum()) / float(max(1, (pred_m | truth_m).sum()))
        self.assertGreater(iou, 0.78)
        # Bounding box fill ratio is much larger than tight glyph fill
        x0, y0, x1, y1 = found["regions"][0]["box"]
        box_area = (x1 - x0) * (y1 - y0)
        self.assertLess(int(pred_m.sum()), int(0.65 * box_area))

    def test_measurable_kinds_and_ambiguous_abstention(self):
        w, h = 640, 480
        # 1. Speech bubble: white oval with dark ink border over cel backdrop
        im_bub = Image.new("RGB", (w, h), (95, 130, 175))
        db = ImageDraw.Draw(im_bub)
        db.ellipse([160, 90, 470, 220], fill=(252, 252, 250), outline=(22, 20, 26), width=4)
        db.text((215, 138), "HELLO THERE", fill=(24, 22, 28), font=_font(28))
        res_bub = textblock.find_text(im_bub)
        self.assertEqual(res_bub["count"], 1)
        self.assertEqual(res_bub["regions"][0]["kind"], "speech_bubble")

        # 2. Semi-transparent watermark
        im_wm = Image.new("RGBA", (w, h), (110, 135, 120, 255))
        wm = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        ImageDraw.Draw(wm).text((420, 425), "SAMPLE 2026", fill=(255, 255, 255, 85), font=_font(26))
        res_wm = textblock.find_text(Image.alpha_composite(im_wm, wm))
        self.assertEqual(res_wm["count"], 1)
        self.assertEqual(res_wm["regions"][0]["kind"], "watermark")

        # 3. Bottom full-width caption bar
        im_cap = Image.new("RGB", (w, h), (120, 140, 110))
        dc = ImageDraw.Draw(im_cap)
        dc.rectangle([0, 412, w, h], fill=(18, 18, 22))
        dc.text((170, 428), "ARRIVING AT DAWN", fill=(245, 245, 240), font=_font(28))
        res_cap = textblock.find_text(im_cap)
        self.assertEqual(res_cap["count"], 1)
        self.assertEqual(res_cap["regions"][0]["kind"], "caption")

        # 4. In-scene tilted dark signboard
        im_sgn = Image.new("RGBA", (w, h), (145, 175, 200, 255))
        board = Image.new("RGBA", (260, 96), (0, 0, 0, 0))
        dbd = ImageDraw.Draw(board)
        dbd.rectangle([4, 4, 255, 91], fill=(32, 78, 52, 255), outline=(235, 235, 225, 255), width=3)
        dbd.text((28, 30), "NORTH EXIT", fill=(245, 245, 240, 255), font=_font(30))
        board = board.rotate(14, resample=Image.Resampling.BICUBIC, expand=True)
        im_sgn.paste(board, (180, 160), board)
        res_sgn = textblock.find_text(im_sgn)
        self.assertGreaterEqual(res_sgn["count"], 1)
        self.assertEqual(res_sgn["regions"][0]["kind"], "sign")

        # 5. Ambiguous plain mid-canvas text on uniform backdrop -> must abstain (kind is None)
        im_amb = Image.new("RGB", (w, h), (225, 228, 232))
        ImageDraw.Draw(im_amb).text((210, 220), "PLAIN NOTE", fill=(30, 32, 36), font=_font(30))
        res_amb = textblock.find_text(im_amb)
        self.assertEqual(res_amb["count"], 1)
        self.assertIsNone(res_amb["regions"][0]["kind"])

    def test_capability_file_roundtrip_and_outside_protection(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            w, h = 420, 240
            truth_bg = np.zeros((h, w, 3), dtype=np.uint8)
            truth_bg[:] = (72, 118, 162)
            txt = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            ImageDraw.Draw(txt).text((60, 90), "STAGE CLEAR", fill=(255, 220, 60, 255), stroke_width=2, stroke_fill=(20, 18, 24, 255), font=_font(34))
            src = Image.alpha_composite(Image.fromarray(truth_bg, "RGB").convert("RGBA"), txt).convert("RGB")
            src_path = tmp_p / "input.png"
            src.save(src_path)

            out_dir = tmp_p / "out_remove"
            step = {"kind": "textblock", "input": str(src_path), "mode": "remove", "fill": "cpu"}
            json_path = tb_run.run(step, out_dir, lambda p: Path(p), None)
            measured = tb_run.measure(step, json_path)
            self.assertEqual(measured, {"outside_unchanged": True, "alpha_preserved": True})

            doc = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(doc["outside_changed"], 0)
            self.assertGreaterEqual(doc["count"], 1)
            self.assertTrue((out_dir / "clean.png").is_file())
            self.assertTrue((out_dir / "text_layer.png").is_file())
            self.assertTrue((out_dir / "mask.png").is_file())
            self.assertTrue((out_dir / "preview.png").is_file())

            clean_arr = np.asarray(Image.open(out_dir / "clean.png").convert("RGB"), dtype=np.uint8)
            mask_arr = np.asarray(Image.open(out_dir / "mask.png").convert("L"), dtype=np.uint8)
            src_arr = np.asarray(src, dtype=np.uint8)
            self.assertTrue(np.array_equal(clean_arr[mask_arr == 0], src_arr[mask_arr == 0]))
            # Flat background recovered cleanly
            max_err = int(np.abs(clean_arr.astype(np.int16) - truth_bg.astype(np.int16)).max())
            self.assertLessEqual(max_err, 2)


if __name__ == "__main__":
    unittest.main()
