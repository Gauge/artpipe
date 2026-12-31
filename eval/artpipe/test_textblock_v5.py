"""Unit tests for textblock PP-OCRv5 multilingual reader and LaMa-ONNX CPU filler."""
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import textblock  # noqa: E402


def _ready(find):
    """The files and onnxruntime are here; the development environment has no onnxruntime."""
    try:
        find()
    except FileNotFoundError:
        return False
    return importlib.util.find_spec("onnxruntime") is not None


def _readings(latin="", chinese="", korean="", arabic="", eslav="", sure={}):
    return {lang: (text, sure.get(lang, 0.95 if text else 0.0), 0.5) for lang, text in
            dict(latin=latin, chinese=chinese, korean=korean, arabic=arabic, eslav=eslav).items()}


class TextblockV5ContractTests(unittest.TestCase):
    def test_the_new_reader_and_fill_are_used_unless_the_caller_names_others(self):
        needs = textblock.licences({"mode": "remove"})
        self.assertEqual((needs["ocr"]["engine"], needs["fill"]["engine"]), ("ppocr_v5", "lama"))
        named = textblock.licences({"mode": "remove", "engine": "ppocr", "fill": "cpu"})
        self.assertEqual((named["ocr"]["engine"], named["fill"]["engine"]), ("ppocr", "cpu"))
        textblock.validate_step({"mode": "find", "engine": "ppocr_v5", "device": "cpu"})
        textblock.validate_step({"mode": "remove", "engine": "ppocr_v5", "fill": "lama", "device": "cpu"})
        with self.assertRaisesRegex(ValueError, "CPU ONNX only"):
            textblock.validate_step({"mode": "find", "engine": "ppocr_v5", "device": "cuda"})
        with self.assertRaisesRegex(ValueError, "not a known script name"):
            textblock.validate_step({"mode": "find", "engine": "ppocr_v5", "script": "klingon"})
        lic = textblock.licences({"mode": "remove", "engine": "ppocr_v5", "fill": "lama"})
        self.assertEqual(lic["ocr"]["license"], "Apache-2.0")
        self.assertEqual(lic["fill"]["license"], "Apache-2.0")
        needs = textblock.step_needs({"mode": "remove", "engine": "ppocr_v5", "fill": "lama"})
        self.assertEqual(needs["group"], "cpu")
        self.assertIn("onnxruntime", needs["packages"])

    def test_missing_files_name_the_install_command_and_the_other_way(self):
        with tempfile.TemporaryDirectory() as empty, mock.patch.object(textblock, "_model_roots", return_value=[Path(empty)]):
            for find, component, other in ((textblock.find_ppocr_v5_dir, "ppocr-v5", "engine='ppocr'"),
                                           (textblock.find_lama_path, "lama-onnx", "fill='cpu'")):
                with self.subTest(component=component), self.assertRaises(FileNotFoundError) as caught:
                    find()
                self.assertEqual(caught.exception.fix_cmd, f"./art install --component {component}")
                self.assertIn(other, str(caught.exception))

    def test_a_fill_method_is_refused_where_lama_would_ignore_it(self):
        with self.assertRaisesRegex(ValueError, "fill='cpu'"):
            textblock.validate_step({"mode": "remove", "fill_method": "telea"})
        textblock.validate_step({"mode": "remove", "fill_method": "telea", "fill": "cpu"})

    def test_latin_counts_when_the_recognizers_agree_whatever_the_word_is(self):
        for word in ("B2B SALE", "H2O", "iPHONE", "KRZYK", "XHYLA", "TPONA"):
            with self.subTest(word=word):
                read = textblock._read_line_v5(_readings(word, word, word, word, word), 0.65)
                self.assertEqual(read[:2], ("latin", word))
        self.assertEqual(textblock._read_line_v5(_readings("CAFÉ", "CAFE", "CAFE", "CAFE", "CAFE"), 0.65)[1], "CAFÉ")

    def test_a_script_no_recognizer_knows_is_left_unread(self):
        for readings in (_readings("D71V", "071v", "D7UV", "D71l", "D7V", sure={"latin": 0.73}),       # Hebrew
                         _readings("vecatu", "Ueealu", "UeeaLu", "ecaluى", "веелlи", sure={"latin": 0.76, "eslav": 0.43, "arabic": 0.78}),
                         _readings("EEO∆OM", "E三O△OM", "E=O∆£", "EEOAOE", "ΕΕΟ∆ΟΣ"),
                         _readings("KAAHMEPA", "KAΛHMEPA", "KAAHMEPA", "KAAHMEPA", "КАЛНМЕРА", sure={"eslav": 0.93})):
            with self.subTest(readings=readings["latin"][0]):
                self.assertIsNone(textblock._read_line_v5(readings, 0.65))

    def test_cyrillic_is_read_although_it_shares_letters_with_greek(self):
        for readings in (_readings("OTO", "ΦOTO", "OTO", "OTO", "ФОТО", sure={"chinese": 0.99}),
                         _readings("", "CKΛAA", "CKJA", "CKJA", "СКЛАД", sure={"chinese": 0.86})):
            self.assertEqual(textblock._read_line_v5(readings, 0.65)[0], "eslav")

    def test_a_script_only_one_recognizer_knows_needs_it_to_be_sure(self):
        self.assertEqual(textblock._read_line_v5(_readings("5", "", "커피", "", ""), 0.65)[0], "korean")
        self.assertIsNone(textblock._read_line_v5(_readings("", "", "노노스는", "", "", sure={"korean": 0.72}), 0.65))
        self.assertIsNone(textblock._read_line_v5(_readings("", "", "", "ه", "", sure={"arabic": 0.94}), 0.65))       # a drawn ring

    def test_reverse_rtl_arabic_keeps_digits_ltr(self):
        self.assertEqual(textblock._reverse_rtl_arabic("ةنيدملا قوس"), "سوق المدينة")
        self.assertEqual(textblock._reverse_rtl_arabic("2026 ةنيدملا"), "المدينة 2026")
        self.assertEqual(textblock._reverse_rtl_arabic("HELLO"), "HELLO")


@unittest.skipUnless(_ready(textblock.find_ppocr_v5_dir) and _ready(textblock.find_lama_path), "needs onnxruntime and the PP-OCRv5 and LaMa models")
class TextblockV5RuntimeTests(unittest.TestCase):
    def test_ppocr_v5_reads_cyrillic_and_lama_keeps_outside_identical(self):
        font = Path("/usr/share/fonts/google-noto-vf/NotoSans[wght].ttf")
        if not font.is_file():
            self.skipTest("missing NotoSans font")
        rng = np.random.default_rng(11)
        yy, xx = np.mgrid[0:256, 0:384]
        bg = np.stack([
            150 + 25 * np.sin(xx / 9.0) + rng.integers(-6, 7, (256, 384)),
            145 + 20 * np.cos(yy / 11.0) + rng.integers(-6, 7, (256, 384)),
            135 + 15 * np.sin((xx + yy) / 13.0) + rng.integers(-6, 7, (256, 384)),
        ], axis=-1).clip(0, 255).astype(np.uint8)
        im = Image.fromarray(bg, "RGB")
        ImageDraw.Draw(im).text((36, 100), "СЕВЕРНЫЙ", fill=(18, 18, 22), font=ImageFont.truetype(str(font), 42))

        found = textblock.find_text(im, engine="ppocr_v5")
        self.assertGreaterEqual(found["count"], 1)
        joined = " ".join(r["text"] or "" for r in found["regions"])
        self.assertIn("СЕВЕР", joined.upper())

        removed = textblock.remove_text(im, engine="ppocr_v5", fill="lama")
        self.assertEqual(removed["outside_changed"], 0)
        self.assertEqual(removed["alpha_max"], 0)
        self.assertIn("lama_onnx", removed["fill_used"])

    def test_ppocr_v5_whole_picture_korean_keeps_short_word_and_second_word(self):
        cjk_font = Path("/usr/share/fonts/google-noto-sans-cjk-vf-fonts/NotoSansCJK-VF.ttc")
        if not cjk_font.is_file():
            self.skipTest("missing NotoSansCJK font")
        im = Image.new("RGB", (600, 220), (242, 238, 228))
        draw = ImageDraw.Draw(im)
        fnt = ImageFont.truetype(str(cjk_font), 54)
        draw.text((40, 75), "따뜻한 차와 빵", fill=(20, 22, 26), font=fnt)

        found = textblock.find_text(im, engine="ppocr_v5")
        self.assertEqual(found["warnings"], [])
        scripts = {r.get("script") for r in found["regions"] if r.get("readable")}
        self.assertEqual(scripts, {"korean"})
        joined = "".join((r["text"] or "").replace(" ", "") for r in found["regions"])
        self.assertEqual(joined, "따뜻한차와빵")

    def test_ordinary_latin_signs_and_two_scripts_on_one_sign_are_read(self):
        latin = Path("/usr/share/fonts/google-noto-vf/NotoSans[wght].ttf")
        cjk = Path("/usr/share/fonts/google-noto-sans-cjk-vf-fonts/NotoSansCJK-VF.ttc")
        if not latin.is_file() or not cjk.is_file():
            self.skipTest("missing Noto fonts")
        for lines in ((("B2B SALE", latin),), (("KRZYK", latin),), (("H2O WATER", latin),), (("ラーメン", cjk), ("OPEN", latin))):
            with self.subTest(lines=[line for line, _ in lines]):
                im = Image.new("RGB", (560, 110 + 100 * len(lines)), (236, 231, 214))
                for row, (line, font) in enumerate(lines):
                    ImageDraw.Draw(im).text((40, 45 + 100 * row), line, fill=(28, 34, 60), font=ImageFont.truetype(str(font), 46))
                found = textblock.find_text(im)
                self.assertEqual([r["text"] for r in found["regions"]], [line for line, _ in lines])
                self.assertEqual(found["warnings"], [])

    def test_a_tilted_board_is_not_part_of_its_letters(self):
        font = Path("/usr/share/fonts/google-noto-vf/NotoSans[wght].ttf")
        if not font.is_file():
            self.skipTest("missing NotoSans font")
        board = Image.new("RGBA", (290, 90), (32, 78, 52, 255))
        letters = Image.new("L", board.size, 0)
        ImageDraw.Draw(board).rectangle((1, 1, 288, 88), outline=(235, 235, 225), width=3)
        ImageDraw.Draw(letters).text((34, 22), "OPEN LATE", fill=255, font=ImageFont.truetype(str(font), 40))
        board.paste((245, 245, 240), mask=letters)
        board, letters = (im.rotate(14, resample=Image.Resampling.BICUBIC, expand=True) for im in (board, letters))
        im = Image.new("RGB", (640, 480), (145, 175, 200))
        im.paste(board, (170, 160), board)
        found = textblock.find_text(im)
        self.assertEqual([r["text"] for r in found["regions"]], ["OPEN LATE"])
        self.assertLess((found["mask"] >= 64).sum(), 1.5 * (np.asarray(letters) >= 64).sum())

    def test_drawn_lines_are_not_letters(self):
        im = Image.new("RGB", (512, 512), (205, 196, 178))
        draw = ImageDraw.Draw(im)
        for staff in range(5):
            for line in range(5):
                draw.line((0, 60 + staff * 90 + line * 10, 512, 60 + staff * 90 + line * 10), fill=(40, 40, 40), width=2)
        for x in range(20, 500, 37):
            draw.ellipse((x, 60 + (x * 7) % 380, x + 14, 70 + (x * 7) % 380), fill=(20, 20, 20))
        self.assertEqual(textblock.find_text(im)["count"], 0)

    def test_unsupported_scripts_refused_with_clear_warning_no_lookalikes(self):
        font = Path("/usr/share/fonts/google-noto-vf/NotoSans[wght].ttf")
        if not font.is_file():
            self.skipTest("missing NotoSans font")
        fnt = ImageFont.truetype(str(font), 42)

        # Greek is left unread with a clear warning.
        greek_im = Image.new("RGB", (540, 180), (242, 240, 234))
        ImageDraw.Draw(greek_im).text((32, 65), "ΚΑΛΗΜΕΡΑ", fill=(22, 22, 28), font=fnt)
        res = textblock.find_text(greek_im)
        self.assertGreaterEqual(res["count"], 1)
        self.assertTrue(all(r["text"] is None and not r["readable"] for r in res["regions"]))
        self.assertIn("could not read them", res["warnings"][0])

        # ppocr_v5 reads Cyrillic. ppocr cannot, and the message for a named script says which reader can.
        cyr_im = Image.new("RGB", (540, 180), (242, 240, 234))
        ImageDraw.Draw(cyr_im).text((32, 65), "СЕВЕРНЫЙ ПОРТ", fill=(22, 22, 28), font=fnt)
        with self.assertRaisesRegex(ValueError, "ppocr_v5"):
            textblock.find_text(cyr_im, engine="ppocr", script="cyrillic")

        res_v5 = textblock.find_text(cyr_im, engine="ppocr_v5")
        self.assertEqual(res_v5["warnings"], [])
        self.assertIn("СЕВЕР", " ".join(r["text"] or "" for r in res_v5["regions"]))


if __name__ == "__main__":
    unittest.main()
