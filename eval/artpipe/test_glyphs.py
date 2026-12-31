import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

from PIL import Image, ImageChops, ImageDraw, ImageFont, features

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import glyphs
import sheet

TEXTS = {"Japanese": "設定を保存", "Korean": "게임 저장", "Arabic": "حفظ اللعبة", "Cyrillic": "Сохранить игру",
         "emoji": "🎉"}
NOBODY = "\U000F0001"                                                # private use, in no font


def draw(text, font, size=(420, 60)):
    image = Image.new("L", size)
    ImageDraw.Draw(image).text((10, 5), text, fill=255, font=font)
    return image


def same(a, b):
    return ImageChops.difference(a, b).getbbox() is None


class GlyphTests(unittest.TestCase):
    def setUp(self):
        self.font = glyphs.font(30)

    def need(self, text):
        if not features.check("raqm"):
            self.skipTest("Pillow without RAQM")
        have = set().union(*(glyphs.coverage(*row[:2]) for row in (*glyphs._others(glyphs.language(text)), *glyphs._emoji())))
        if set(map(ord, text)) - have - self.font.codes:
            self.skipTest(f"no font here for {text}")

    def test_covered_text_looks_as_pillow_draws_it(self):
        for size in (10, 26, 40):
            self.assertTrue(same(draw("Save game, 96x64 px", glyphs.font(size)),
                                 draw("Save game, 96x64 px", ImageFont.load_default(size))))

    def test_each_script_is_drawn_without_empty_boxes(self):
        for name, text in TEXTS.items():
            with self.subTest(name):
                self.need(text)
                self.assertTrue(self.font.others(text))
                own = glyphs.font(30, fallback=False)
                self.assertEqual(set(own.missing(text)), set(text) - {" "})
                self.assertFalse(same(draw(text, self.font), draw(text, ImageFont.load_default(30))))
                self.assertEqual(glyphs.warning(self.font, [text]), [])
                box = ImageDraw.Draw(Image.new("L", (1, 1))).textbbox((10, 5), text, font=self.font)
                ink = draw(text, self.font).getbbox()
                self.assertTrue(box[0]-1 <= ink[0] and box[1]-1 <= ink[1] and ink[2] <= box[2]+1 and ink[3] <= box[3]+1)

    def test_the_result_names_the_fonts_taken(self):
        self.assertEqual(glyphs.used(self.font, ["Save game", None]), [" ".join(self.font.getname())])
        self.need(TEXTS["Japanese"])
        self.assertEqual(glyphs.used(self.font, [TEXTS["Japanese"]])[1:], self.font.others(TEXTS["Japanese"]))

    def test_arabic_joins_and_runs_right_to_left(self):
        word = "حفظ"
        self.need(word)
        row = self.font.runs(word)[0][0]
        plain = ImageFont.truetype(row[0], 30, index=row[1])
        glyphs._variation(plain, row[2])
        size = (200, 80)
        mine, right, apart = (Image.new("L", size) for _ in range(3))
        ImageDraw.Draw(mine).text((10, 50), word, fill=255, font=self.font, anchor="ls")
        ImageDraw.Draw(right).text((10, 50), word, fill=255, font=plain, anchor="ls", direction="rtl")
        ImageDraw.Draw(apart).text((10, 50), "\u200c".join(word), fill=255, font=plain, anchor="ls", direction="rtl")
        self.assertTrue(same(mine, right))
        self.assertFalse(same(mine, apart))

    def test_mixed_directions_follow_the_unicode_order(self):
        for text, order in (("Level مرحبا 12.5 ok", ["Level", "12.5", "مرحبا", "ok"]),
                            ("مرحبا Artpipe 12 نص", ["نص", "Artpipe 12", "مرحبا"])):
            self.need(text)
            parts = [part.strip() for _, part, _ in self.font._parts(text, None)]
            self.assertEqual([part for part in parts if part], order)

    def test_word_with_one_foreign_letter_stays_in_one_font(self):
        # Splitting it would break the joins on both sides.
        self.need("پاسخ")
        self.font.codes |= set(map(ord, "اسخ"))
        self.assertEqual(len(self.font.runs("پاسخ")), 1)

    def test_character_without_a_font_is_named_and_shown_as_its_code(self):
        self.assertEqual(self.font.missing("a" + NOBODY), [NOBODY])
        self.assertIn("U+F0001", glyphs.warning(self.font, ["ok", None, NOBODY])[0])
        self.assertTrue(same(draw("a" + NOBODY, self.font), draw("a[U+F0001]", ImageFont.load_default(30))))

    def test_without_other_fonts_every_script_is_reported(self):
        with mock.patch.object(glyphs, "_others", return_value=()), mock.patch.object(glyphs, "_emoji", return_value=()):
            for text in TEXTS.values():
                self.assertEqual(set(self.font.missing(text)), set(text) - {" "})
            self.assertIn("を U+3092", glyphs.warning(self.font, [TEXTS["Japanese"]])[0])

    def test_arabic_without_a_shaper_is_reported(self):
        with mock.patch.object(glyphs.features, "check", return_value=False):
            self.assertIn("neither joined", glyphs.warning(self.font, ["حفظ"])[-1])
            self.assertEqual(glyphs.warning(self.font, ["Save"]), [])

    def test_character_map_agrees_with_fonttools(self):
        try:
            from fontTools.ttLib import TTFont
        except ImportError:
            self.skipTest("no fontTools")
        for text in TEXTS.values():
            for path, index, _ in filter(None, (row for row, _ in self.font.runs(text))):
                with TTFont(path, fontNumber=index, lazy=True) as font:
                    self.assertEqual(glyphs.coverage(path, index), set(font.getBestCmap()))

    def test_sheet_names_missing_characters_and_keeps_clusters_whole(self):
        with tempfile.TemporaryDirectory() as temp:
            home = Path(temp)
            layout = {"title": "Plan " + NOBODY, "rows": [{"label": "", "cells": [{"empty": "none"}]}]}
            result = sheet.build(layout, home / "s.png", home)
            self.assertIn("U+F0001", result["warnings"][0])
            self.assertEqual(json.loads((home / "s.json").read_text())["warnings"], result["warnings"])
        probe = ImageDraw.Draw(Image.new("L", (1, 1)))
        lines = sheet.wrap(probe, "e\u0301" * 9, self.font, 50)
        self.assertGreater(len(lines), 1)
        self.assertFalse([line for line in lines if line[0] == "\u0301"])


if __name__ == "__main__":
    unittest.main()
