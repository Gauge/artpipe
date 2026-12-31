import hashlib
import json
import tempfile
import sys
from pathlib import Path
import unittest
from unittest.mock import Mock, call, patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import acceptance
import registry
from capabilities.accessibility import plan, run


class AccessibilityTests(unittest.TestCase):
    def test_explicit_limits_are_inclusive(self):
        path = Mock()
        path.read_text.return_value = '{"metrics":{"missing":1,"contrast":4.5,"cps":20}}'
        spec = registry.PLUGINS["accessibility"]
        acceptance.Gates({"min_contrast": 4.5, "max_cps": 20}, {}).measure(spec, run, path)
        with self.assertRaisesRegex(acceptance.Rejected, "missing, cps"):
            acceptance.Gates({"max_missing": 0, "max_cps": 19}, {}).measure(spec, run, path)

    def test_bidi_graphemes_wrap_and_contrast(self):
        self.assertEqual(run.glyphs.direction("42 مرحبا"), "rtl")
        self.assertEqual(run.expanded("e\u0301", 50), "e\u0301 e\u0301")
        self.assertEqual(run.wrap_lines("日本語。", lambda s: len(s) <= 2), ["日本", "語。"])
        self.assertEqual(run.wrap_lines("one two", lambda s: len(s) <= 4), ["one", "two"])
        self.assertEqual(run.contrast((255, 255, 255), (0, 0, 0)), 21)
        with self.assertRaisesRegex(ValueError, "captions"):
            plan.validate({"labels": ["test"], "max_cps": 20})

    def test_color_vision_transforms_have_exact_linear_rgb_known_answers(self):
        colors = np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255], [45, 130, 215], [78, 19, 95],
                            [240, 242, 200], [15, 59, 97], [255, 255, 255], [1, 1, 1]]], np.uint8)
        values = {
            "protan": [[109, 95, 0], [255, 229, 0], [0, 89, 255], [89, 136, 218], [0, 44, 97],
                       [249, 238, 197], [41, 61, 99], [255, 255, 255], [1, 1, 1]],
            "deutan": [[163, 144, 0], [239, 214, 58], [0, 61, 251], [61, 121, 213], [21, 49, 93],
                       [250, 240, 202], [29, 54, 96], [255, 255, 255], [1, 1, 1]],
            "tritan": [[255, 0, 15], [0, 247, 217], [0, 107, 150], [0, 150, 162], [77, 35, 56],
                       [246, 237, 230], [0, 68, 73], [255, 255, 255], [1, 1, 1]],
        }
        self.assertEqual(list(run.MATRICES), list(values))
        for name, expected in values.items():
            with self.subTest(name=name):
                got = run.simulate(Image.fromarray(colors), run.MATRICES[name])
                self.assertEqual((got.mode, got.size), ("RGB", (9, 1)))
                np.testing.assert_array_equal(got, [expected])

    def test_font_resolver_masks_instance_bits_and_fingerprints_selected_face(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "fixture.ttf"
            path.write_bytes(b"font fixture")
            font = Mock()
            font.getname.return_value = ("Fixture family", "Regular")
            answer = Mock(stdout=f"{path}\n65547\nwght=400\n")
            with (
                patch.object(run.features, "check", return_value=True),
                patch.object(run.glyphs.subprocess, "run", return_value=answer),
                patch.object(run.glyphs, "Font", return_value=font) as load,
            ):
                loaded, info = run.face("Fixture", 18)
            self.assertIs(loaded, font)
            self.assertEqual(info, {"request": "Fixture", "resolved": ("Fixture family", "Regular"), "index": 11,
                                    "sha256": hashlib.sha256(b"font fixture").hexdigest()})
            load.assert_called_once_with(str(path), 18, 11, "wght=400", fallback=True, lang=None)
        with patch.object(run.features, "check", return_value=False):
            with self.assertRaisesRegex(ValueError, "Pillow with RAQM is needed"):
                run.face("Fixture", 18)
        with patch.object(run.glyphs, "match", return_value=()), self.assertRaisesRegex(ValueError, "no font"):
            run.face("Nothing", 18)

    def test_other_fonts_fill_in_and_the_caller_hears_of_it(self):
        with tempfile.TemporaryDirectory() as temp:
            dest = Path(temp)
            step = dict(labels=["設定", "\U000F0001"], font="sans-serif:lang=en", size=20, direction="auto", expand_pct=0,
                        width=200, height=40, foreground="#fff", background="#000", wrap=False)
            if not run.features.check("raqm") or not run.glyphs.match(step["font"]):
                self.skipTest("needs RAQM and Fontconfig")
            others = [row for row in run.glyphs.match("sans-serif:lang=zh-cn", True)
                      if set(map(ord, "設定")) <= run.glyphs.coverage(*row[:2])]
            if not others or run.glyphs.match(step["font"])[0] in others:
                self.skipTest("needs a second font with Japanese")
            doc = json.loads(run.run(step, dest, None, None).read_text(encoding="utf-8"))
            self.assertEqual([row["not_drawn"] for row in doc["labels"]], [[], ["U+F0001"]])
            self.assertEqual((doc["metrics"]["missing"], doc["metrics"]["not_drawn"]), (3, 1))
            self.assertTrue(doc["labels"][0]["other_fonts"])
            first, second = run.warnings(step, dest)
            self.assertIn("U+F0001", first)
            self.assertIn("定 U+5B9A", second)

    def test_longer_text_repeats_the_label_as_a_new_word(self):
        self.assertEqual(run.expanded("Save game", 50), "Save game Save ")
        self.assertEqual(run.expanded("Volume", 200), "Volume Volume Volume")
        self.assertEqual(run.expanded("保存", 100), "保存保存")
        self.assertEqual(run.expanded("Volume", 0), "Volume")
        self.assertEqual(run.expanded("Volume ", 100), "Volume Volume ")

    def test_bidi_direction_and_paragraph_break_rules(self):
        self.assertEqual(run.glyphs.direction("42 Text עברית"), "ltr")
        self.assertEqual(run.glyphs.direction("42 עברית text"), "rtl")
        self.assertEqual(run.glyphs.direction(" .42\t"), "ltr")
        self.assertEqual(run.clusters("A\u0308👨\u200d👩\u200d👧"), ["Ä", "👨‍👩‍👧"])
        self.assertEqual(run.expanded("s" * 101, 100), "s" * 101 + " " + "s" * 101)
        self.assertEqual(run.expanded("A\u0308B", 49), "ÄB Ä")
        self.assertEqual(run.expanded("", 100), "")
        examples = [
            ("甲「乙丙」丁", 2, ["甲", "「乙", "丙」", "丁"]),
            ("甲　乙，丙。丁", 2, ["甲", "乙，", "丙。", "丁"]),
            ("A日BＣD", 2, ["A日", "BＣ", "D"]),
            ("A日", 1, ["A", "日"]),
            ("甲乙（丙）", 2, ["甲乙", "（丙）"]),
            ("longword more", 4, ["longword", "more"]),
            ("first\n\nsecond", 4, ["first", "", "second"]),
        ]
        for text, width, expected in examples:
            with self.subTest(text=text):
                self.assertEqual(run.wrap_lines(text, lambda s: len(s) <= width), expected)

    def test_layout_uses_exact_origins_anchors_and_inclusive_box_size(self):
        options = dict(width=12, height=16, background="#1A2A3A", foreground="#EE1133", wrap=False)
        font = Mock(getmetrics=Mock(return_value=(5, 3)), getlength=Mock(side_effect=lambda text, **_: len(text) * 4))
        for flow, x, anchor in (("ltr", 0, "la"), ("rtl", 12, "ra")):
            draw = Mock()
            boxes = [(0, 0, 12, 8), (0, 8, 4, 16)]
            draw.textbbox.side_effect = boxes
            with self.subTest(flow=flow), patch.object(run.ImageDraw, "Draw", return_value=draw):
                summary, image = run.layout("abc\nx", options, font, flow)
            self.assertEqual(summary, {"lines": ["abc", "x"], "boxes": boxes, "overflow": False})
            self.assertEqual((image.mode, image.size, image.getpixel((0, 0))), ("RGB", (12, 16), (26, 42, 58)))
            self.assertEqual(draw.text.call_args_list, [
                call((x, 0), "abc", font=font, fill="#EE1133", anchor=anchor, direction=flow),
                call((x, 8), "x", font=font, fill="#EE1133", anchor=anchor, direction=flow),
            ])
        for bounds in ((-5, 0, 8, 8), (0, -1, 8, 8), (0, 0, 13, 8), (0, 0, 8, 18)):
            draw = Mock(textbbox=Mock(return_value=bounds))
            with self.subTest(bounds=bounds), patch.object(run.ImageDraw, "Draw", return_value=draw):
                summary, _ = run.layout("a", options, font, "ltr")
            self.assertTrue(summary["overflow"])
        draw = Mock(textbbox=Mock(return_value=(0, 0, 8, 8)))
        with patch.object(run.ImageDraw, "Draw", return_value=draw):
            self.assertTrue(run.layout("abcdef", options, font, "ltr")[0]["overflow"])
            self.assertEqual(run.layout("aa bb cc", {**options, "wrap": True}, font, "ltr")[0]["lines"],
                             ["aa", "bb", "cc"])

    def test_review_renders_timed_graphemes_at_each_color_and_expansion(self):
        with tempfile.TemporaryDirectory() as temp:
            dest = Path(temp)
            timed = dest / "cues.json"
            cues = [{"start": 1.5, "end": 2.5, "text": "أب"}, {"start": 3., "end": 3.5, "text": "e\u0301Z"}]
            timed.write_text(json.dumps(cues), encoding="utf-8-sig")
            options = dict(labels=["A\ufe0f\u200d\n"], captions="cues.json", font="Fixture", size=11,
                           direction="auto", expand_pct=50, width=4, height=3, foreground="#FFFFFF",
                           background="#000000", wrap=True)
            font = Mock(codes={ord(c) for c in "Aأe\u0301"}, missing=Mock(return_value=[]), others=Mock(return_value=["B.ttf"]),
                        fallback=True)
            samples = ("A\ufe0f\u200d\n", "A\ufe0f\u200d\nA\ufe0f\u200d", "أب", "أب أ", "e\u0301Z", "e\u0301Z e\u0301")
            tiles = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (240, 242, 200), (78, 19, 95), (45, 130, 215)]
            used = []
            def layout(text, step, selected, flow):
                self.assertEqual(step, options)
                self.assertIs(selected, font)
                used.append((text, flow))
                return ({"lines": [text], "boxes": [[0, 0, 4, 3]], "overflow": text in ("أب أ", "e\u0301Z")},
                        Image.new("RGB", (4, 3), tiles[len(used) - 1]))
            with (patch.object(run, "face", return_value=(font, {"request": "Fixture", "resolved": ["Fixture"]})) as choose,
                  patch.object(run, "layout", side_effect=layout)):
                report_path = run.run(options, dest, lambda reference: dest / reference, None)
            self.assertEqual(used, list(zip(samples, ["ltr", "ltr", "rtl", "rtl", "ltr", "ltr"])))
            choose.assert_called_once_with("Fixture", 11)
            self.assertEqual(report_path, dest / "accessibility.json")
            text = report_path.read_text(encoding="utf-8")
            self.assertIn("أب", text)
            report = json.loads(text)
            self.assertEqual(report["columns"], ["normal", "protan", "deutan", "tritan"])
            self.assertEqual(report["font"], {"request": "Fixture", "resolved": ["Fixture"]})
            self.assertEqual(report["cues"], [dict(start=1.5, end=2.5, cps=2.), dict(start=3., end=3.5, cps=4.)])
            self.assertEqual([r["missing"] for r in report["labels"]], [[], ["U+0628"], ["U+005A"]])
            self.assertTrue(all(set(r) == {"direction", "missing", "not_drawn", "other_fonts", "base", "expanded"} for r in report["labels"]))
            self.assertEqual(run.measure(options, report_path), dict(missing=2, not_drawn=0, cps=4., contrast=21., overflow=2))
            with Image.open(dest / "preview.png") as preview:
                self.assertEqual(preview.size, (19, 23))
                self.assertEqual([preview.getpixel((5 * i, 0)) for i in range(4)],
                                 [(255, 0, 0), (109, 95, 0), (163, 144, 0), (255, 0, 15)])
                self.assertEqual([preview.getpixel((0, 4 * i)) for i in range(6)], tiles)
                self.assertEqual(preview.getpixel((4, 3)), (128, 128, 128))

    def test_unexpanded_review_honors_explicit_direction_and_missing_cues(self):
        with tempfile.TemporaryDirectory() as temp:
            dest = Path(temp)
            step = dict(labels=["One", "Two"], font="Fixture", size=11, direction="rtl", expand_pct=0,
                        width=7, height=4, foreground="#181818", background="#F5F5F5", wrap=False)
            result = {"lines": ["fixture"], "boxes": [[0, 1, 6, 4]], "overflow": False}
            with (
                patch.object(run, "face", return_value=(Mock(codes={ord(c) for c in "OneTw"}, missing=Mock(return_value=[]),
                                                             others=Mock(return_value=[])), {"resolved": ["Fixture"]})),
                patch.object(run, "layout", return_value=(result, Image.new("RGB", (7, 4), "#fff"))) as layout,
            ):
                path = run.run(step, dest, None, None)
            doc = json.loads(path.read_text())
            self.assertEqual(doc["cues"], [])
            self.assertIsNone(doc["metrics"]["cps"])
            self.assertEqual([row["direction"] for row in doc["labels"]], ["rtl", "rtl"])
            self.assertTrue(all(set(row) == {"direction", "missing", "not_drawn", "other_fonts", "base"} for row in doc["labels"]))
            self.assertEqual(layout.call_count, 2)
            with Image.open(dest / "preview.png") as preview:
                self.assertEqual(preview.size, (31, 9))


class VerdictTests(unittest.TestCase):
    step = dict(width=120, height=30, size=18, expand_pct=30, foreground="#777777", background="#888888")

    def test_labels_that_do_not_fit_and_faint_text_are_named(self):
        fits, cut = ({"overflow": wide, "boxes": [(0, 0, 150 if wide else 50, 20)]} for wide in (False, True))
        notes = run.verdict(self.step, ["Save", "Preferences"], [{"base": fits}, {"base": cut}], 1.3)
        self.assertEqual(len(notes), 2)
        self.assertIn('1 of 2 labels do not fit 120 x 30 px: "Preferences"', notes[0])
        self.assertIn("150 x 20 px", notes[0])
        self.assertIn("1.3", notes[1])
        self.assertEqual(run.verdict(self.step, ["Save"], [{"base": fits, "expanded": fits}], 4.5), [])
        self.assertIn("at 30% longer text", run.verdict(self.step, ["Save"], [{"base": fits, "expanded": cut}], 9)[0])

    def test_large_text_may_have_less_contrast(self):
        self.assertEqual(run.verdict({**self.step, "size": 24}, [], [], 3.2), [])
        self.assertTrue(run.verdict({**self.step, "size": 23}, [], [], 3.2))
