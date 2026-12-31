import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import main
import registry
from capabilities.fontatlas import artwork, plan, run as font_run
from capabilities.fontatlas.run import bmfont


class FontAtlasTests(unittest.TestCase):
    def test_font_file_and_mode(self):
        job = {"goal": "fontatlas", "input": "art.py", "charset": "AB"}
        with self.assertRaisesRegex(ValueError, "ttf"):
            main.plan(job)
        with self.assertRaisesRegex(ValueError, "pxrange"):
            main.plan({**job, "pxrange": 4})

    def test_font_file_accepts_ttf_and_otf_names(self):
        for name in ("face.ttf", "face.otf", "face.TTF"):
            plan.validate_file("input", Path(name))
        for name in ("face.ttc", "face.woff2", "face"):
            with self.assertRaisesRegex(ValueError, "input expects a .ttf or .otf font"):
                plan.validate_file("input", Path(name))

    def test_pixel_edges_baseline_and_space(self):
        data = {"atlas": {"type": "softmask", "size": 20, "width": 64, "height": 32},
                "metrics": {"ascender": 0.8, "lineHeight": 1.2},
                "glyphs": [{"unicode": 32, "advance": 0.25},
                           {"unicode": 86, "advance": 0.55,
                            "atlasBounds": {"left": 2.5, "right": 11.5, "bottom": 8.5, "top": 23.5},
                            "planeBounds": {"left": -0.025, "top": 0.675}}],
                "kerning": [{"unicode1": 86, "unicode2": 86, "advance": -0.05}]}
        text = bmfont(data, True)
        self.assertIn("lineHeight=24 base=16", text)
        self.assertIn("char id=32 x=0 y=0 width=0 height=0 xoffset=0 yoffset=0 xadvance=5", text)
        self.assertIn("char id=86 x=2 y=8 width=10 height=16 xoffset=-1 yoffset=2 xadvance=11", text)
        self.assertIn("kerning first=86 second=86 amount=-1", text)


class FontArtworkTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.fonts = [self.root / "primary.ttf", self.root / "fallback.ttf"]
        self.glyph = dict(g=1, cl=0, dx=10, dy=-8, ax=320, ay=12, xb=-58, yb=218, w=291, h=-322)

    def glyphs(self, *rows):
        return json.dumps([{**self.glyph, **row} for row in rows]).encode()

    def png(self, size, fill, mode="RGBA"):
        out = io.BytesIO()
        Image.new(mode, size, fill).save(out, format="PNG")
        return out.getvalue()

    def test_command_captures_tool_output_and_trims_invalid_stderr(self):
        args = ["fixture", "font.ttf"]
        with patch.object(artwork.subprocess, "run", return_value=subprocess.CompletedProcess(args, 0, b"ok", b"")) as run:
            self.assertEqual(artwork.command(args), b"ok")
        run.assert_called_once_with(args, capture_output=True, timeout=30)
        failure = subprocess.CompletedProcess(args, 5, b"", b"x" * 600 + b" refused\xff")
        with patch.object(artwork.subprocess, "run", return_value=failure):
            with self.assertRaises(ValueError) as raised:
                artwork.command(args)
        self.assertEqual(str(raised.exception), "x" * 491 + " refused�")

    def test_run_shaping_keeps_graphemes_and_adjacent_face_pieces_in_rtl_order(self):
        opts = ["--direction=rtl", "--features=kern,liga", "--language=el"]
        called = []
        def shape(cmd):
            tool, path, string, *options = cmd
            self.assertEqual(tool, "hb-shape")
            self.assertEqual(options, [*opts, "--font-size=720.0", "-O", "json", "--no-glyph-names", "--show-extents"])
            text = string.removeprefix("--text=")
            self.assertEqual(string, "--text=" + text)
            called.append((Path(path).name, text))
            if Path(path) == self.fonts[0]:
                return self.glyphs({"g": 0 if "Ω" in text else 23})
            if text == "Ω":
                return self.glyphs({"g": 89})
            return self.glyphs({"g": 0})

        with patch.object(artwork, "command", side_effect=shape):
            runs = list(artwork.runs("A Ωé B", self.fonts, opts, "rtl", 11.25))
        self.assertEqual([(idx, start, text, found[0]["g"]) for idx, start, text, found in runs],
                         [(0, 3, "é B", 23), (1, 2, "Ω", 89), (0, 0, "A ", 23)])
        self.assertIn(("primary.ttf", "Ωé"), called)
        self.assertIn(("primary.ttf", "é"), called)
        self.assertEqual(called[-3:], [("primary.ttf", "é B"), ("fallback.ttf", "Ω"), ("primary.ttf", "A ")])

    def test_missing_glyph_reports_the_actual_cluster_offset(self):
        with patch.object(artwork, "command", return_value=self.glyphs({"g": 4}, {"g": 0, "cl": 2})):
            with self.assertRaisesRegex(ValueError, "Missing glyph at cluster 2"):
                list(artwork.runs("abc", self.fonts[:1], [], "ltr", 9))

        def missing(cmd):
            if cmd[2] == "--text=你好":
                return self.glyphs({"g": 41})
            return b"[]"
        with patch.object(artwork, "command", side_effect=missing):
            with self.assertRaisesRegex(ValueError, "Missing glyph at cluster 2: ' '"):
                list(artwork.runs("你好 Ｚ", self.fonts, [], "ltr", 12))

    def test_render_records_fixed_point_origins_and_real_composited_pixels(self):
        rendered_a = self.png((6, 9), (218, 14, 26), "RGB")
        rendered_b = self.png((7, 10), (22, 91, 166, 128))
        step = {"charset": "a Ω", "size": 18, "input": "primary.ttf", "fallback": ["fallback.ttf"],
                "artwork": {"direction": "ltr", "language": "el", "features": ["kern", "liga"], "color": "#ad3c71"}}
        opts = ["--direction=ltr", "--features=kern,liga", "--language=el"]
        one = self.glyph
        space = {**self.glyph, "g": 2, "cl": 1, "dx": 0, "dy": 0, "ax": 119, "ay": 7, "w": 0}
        other = dict(g=81, cl=2, dx=-19, dy=61, ax=351, ay=-43, xb=41, yb=166, w=302, h=-210)
        shaped = [(0, 0, "a ", [one, space]), (1, 2, "Ω", [other])]
        with (
            patch.object(artwork, "runs", return_value=iter(shaped)) as shaping,
            patch.object(artwork, "command", side_effect=[rendered_a, rendered_b]) as invoke,
        ):
            result = artwork.render(step, self.root, lambda name: self.root / name)
        shaping.assert_called_once_with("a Ω", self.fonts, opts, "ltr", 18)
        args = ["--font-size=18", "--ink", "--draw", "--margin=2", "--background=none", "-O", "png", "--foreground=ad3c71"]
        self.assertEqual([call.args[0] for call in invoke.call_args_list], [
            ["hb-view", str(self.fonts[0]), "--text=a ", *opts, *args],
            ["hb-view", str(self.fonts[1]), "--text=Ω", *opts, *args],
        ])
        self.assertEqual(result, self.root / "atlas.png")
        report_path = self.root / "atlas.json"
        text = report_path.read_text(encoding="utf-8")
        self.assertTrue(text.startswith('{\n  "text": "a Ω"'))
        self.assertEqual(json.loads(text), {
            "text": "a Ω", "fonts": ["primary.ttf", "fallback.ttf"], "direction": "ltr",
            "settings": step["artwork"], "pixels_per_em": 18, "size": [17, 10], "baseline": [3, 6],
            "advance": [12.34375, .375],
            "glyphs": [
                {"font": 0, "glyph": 1, "cluster": 0, "origin": [3.15625, 6.125], "advance": [5., -.1875]},
                {"font": 0, "glyph": 2, "cluster": 1, "origin": [8., 5.8125], "advance": [1.859375, -.109375]},
                {"font": 1, "glyph": 81, "cluster": 4, "origin": [9.5625, 4.75], "advance": [5.484375, .671875]},
            ],
        })
        with Image.open(result) as out:
            self.assertEqual((out.mode, out.size), ("RGBA", (17, 10)))
            self.assertEqual(out.getpixel((0, 0)), (218, 14, 26, 255))
            self.assertEqual(out.getpixel((10, 4)), (22, 91, 166, 128))

    def test_artwork_ignores_empty_runs_and_checks_size_before_rendering(self):
        default = {"input": "primary.ttf", "artwork": {}, "charset": " ", "size": 14}
        empty = [(0, 0, " ", [{**self.glyph, "g": 2, "w": 0, "h": -122}])]
        with patch.object(artwork, "runs", return_value=empty), patch.object(artwork, "command") as invoke:
            with self.assertRaisesRegex(ValueError, "no visible outlines in artwork"):
                artwork.render(default, self.root, lambda name: self.root / name)
        invoke.assert_not_called()
        huge = [(0, 0, "a", [{**self.glyph, "dx": 0, "dy": 0, "xb": 0, "yb": 0,
                              "w": 557 * 64, "h": -57037 * 64}])]
        with patch.object(artwork, "runs", return_value=huge), patch.object(artwork, "command") as invoke:
            with self.assertRaisesRegex(ValueError, "artwork exceeds 32 megapixels"):
                artwork.render({**default, "charset": "a"}, self.root, lambda name: self.root / name)
        invoke.assert_not_called()
        normal = [(0, 0, "a", [self.glyph])]
        with (
            patch.object(artwork, "runs", return_value=normal) as shape,
            patch.object(artwork, "command", return_value=self.png((8, 9), (0, 0, 0, 255))) as view,
        ):
            artwork.render({**default, "charset": "a"}, self.root, lambda name: self.root / name)
        shape.assert_called_once_with("a", self.fonts[:1], ["--direction=ltr", "--features="], "ltr", 14)
        self.assertEqual(view.call_args.args[0][-1], "--foreground=000000")

    def test_budget_covers_raster_dimensions_when_they_exceed_shape_extents(self):
        from unittest.mock import MagicMock

        step = {"input": "primary.ttf", "artwork": {}, "charset": "a", "size": 18}
        huge = MagicMock(width=8192, height=4096)
        huge.__enter__.return_value = huge
        with (
            patch.object(artwork, "runs", return_value=[(0, 0, "a", [self.glyph])]),
            patch.object(artwork, "command", return_value=b"fake oversized raster header"),
            patch.object(artwork.Image, "open", return_value=huge),
            patch.object(artwork.Image, "new", side_effect=AssertionError("allocated oversized canvas")),
        ):
            with self.assertRaisesRegex(ValueError, "artwork exceeds 32 megapixels"):
                artwork.render(step, self.root, lambda name: self.root / name)
        huge.convert.assert_not_called()

    def test_canvas_includes_the_origin_and_fractional_ink_extents(self):
        step = {"input": "primary.ttf", "artwork": {}, "charset": "a", "size": 18}
        glyph = {**self.glyph, "dx": 0, "dy": 0, "xb": 256, "yb": -256, "w": 257, "h": -257}
        with (
            patch.object(artwork, "runs", return_value=[(0, 0, "a", [glyph])]),
            patch.object(artwork, "command", return_value=self.png((1, 1), (11, 22, 33, 255))),
        ):
            result = artwork.render(step, self.root, lambda name: self.root / name)
        data = json.loads((self.root / "atlas.json").read_text())
        self.assertEqual((data["baseline"], data["size"], data["glyphs"][0]["origin"]), ([0, 0], [11, 11], [0, 0]))
        with Image.open(result) as image:
            self.assertEqual(image.getbbox(), (2, 2, 3, 3))


class FontAtlasOutputTests(unittest.TestCase):
    def setUp(self):
        scratch = ROOT / "data/artpipe/tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        temp = tempfile.TemporaryDirectory(dir=scratch)
        self.addCleanup(temp.cleanup)
        self.dest = Path(temp.name)
        self.image = self.dest / "atlas.png"
        self.layout = self.dest / "atlas.json"
        self.font = self.dest / "sample.otf"
        self.step = {"input": "sample.otf", "mode": "bitmap", "charset": "éA A", "size": 20, "seed": 31}
        self.data = {
            "atlas": {"type": "softmask", "size": 20, "width": 9, "height": 7},
            "metrics": {"ascender": .8, "lineHeight": 1.25},
            "glyphs": [
                {"unicode": 32, "advance": .25},
                {"unicode": 65, "advance": .7, "atlasBounds": {"left": 0, "right": 9, "bottom": 0, "top": 7},
                 "planeBounds": {"left": .075, "top": .65}},
                {"unicode": 233, "advance": .5, "atlasBounds": {"left": 2.5, "right": 6.5, "bottom": 1.5, "top": 5.5}},
            ],
            "kerning": [{"unicode1": 65, "unicode2": 233, "advance": -.1}],
        }

    def test_atlas_generator_preserves_numeric_charset_and_writes_bitmap_or_distance_field(self):
        for mode in ("bitmap", "msdf", "mtsdf"):
            with self.subTest(mode=mode):
                bitmap = mode == "bitmap"
                self.data["atlas"].update(type="softmask" if bitmap else mode, distanceRange=6)

                def generate(args, *, capture_output, text):
                    chars = Path(args[args.index("-charset") + 1])
                    self.assertEqual(chars.name, "charset.txt")
                    self.assertEqual(chars.read_bytes(), b"32 65 233")
                    self.assertEqual(args[1:], [
                        "-font", str(self.font), "-charset", str(chars), "-size", "20",
                        "-type", "softmask" if bitmap else mode, "-seed", "31", "-imageout", str(self.image),
                        "-json", str(self.layout), "-yorigin", "bottom",
                    ] + ([] if bitmap else ["-pxrange", "6"]))
                    self.assertTrue(capture_output)
                    self.assertTrue(text)
                    image = Image.new("RGB", (9, 7), 0)
                    image.putpixel((2, 3), (77, 77, 77) if bitmap else (77, 88, 99))
                    image.save(self.image)
                    self.layout.write_text(json.dumps(self.data), encoding="utf-8")
                    return SimpleNamespace(returncode=0)

                with patch.object(font_run.subprocess, "run", side_effect=generate):
                    step = dict(self.step, mode=mode, pxrange=6)
                    self.assertEqual(font_run.run(step, self.dest, lambda name: self.dest / name, None), self.image)
                with Image.open(self.image) as image:
                    self.assertEqual(image.mode, "RGBA" if bitmap else "RGB")
                    self.assertEqual(image.getpixel((2, 3)), (255, 255, 255, 77) if bitmap else (77, 88, 99))
                channel = 8 if bitmap else 15
                if bitmap:
                    channels = "alphaChnl=0 redChnl=4 greenChnl=4 blueChnl=4"
                else:
                    channels = f"alphaChnl={0 if mode == 'mtsdf' else 4} redChnl=0 greenChnl=0 blueChnl=0"
                lines = (self.dest / "atlas.fnt").read_text().splitlines(keepends=True)
                expected = [
                    'info face="atlas" size=20 bold=0 italic=0 charset="" unicode=1 stretchH=100 '
                    'smooth=1 aa=1 padding=0,0,0,0 spacing=0,0 outline=0',
                    f"common lineHeight=25 base=16 scaleW=9 scaleH=7 pages=1 packed=0 {channels}",
                    'page id=0 file="atlas.png"',
                ]
                if not bitmap:
                    expected.append(f"distanceField fieldType={mode} distanceRange=6")
                expected.extend([
                    "chars count=3",
                    f"char id=32 x=0 y=0 width=0 height=0 xoffset=0 yoffset=0 xadvance=5 page=0 chnl={channel}",
                    f"char id=65 x=0 y=0 width=9 height=7 xoffset=1 yoffset=2 xadvance=14 page=0 chnl={channel}",
                    f"char id=233 x=2 y=1 width=5 height=5 xoffset=0 yoffset=0 xadvance=10 page=0 chnl={channel}",
                    "kernings count=1", "kerning first=65 second=233 amount=-2",
                ])
                self.assertEqual(lines, [f"{line}\n" for line in expected])
                self.assertEqual(font_run.measure(step, self.image), {"glyphs": True})

    def test_generator_errors_preserve_failure_context_and_limit_diagnostics(self):
        stderr = "begin" + "x" * 996 + "tail"
        with patch.object(font_run.subprocess, "run", return_value=SimpleNamespace(returncode=1, stderr=stderr)):
            with self.assertRaises(ValueError) as failed:
                font_run.run(self.step, self.dest, lambda _: self.font, None)
        self.assertEqual(str(failed.exception), f"msdf-atlas-gen failed: {'x' * 996}tail")

        missing = "ZYXWVUTSRQPONMLKJ"
        self.layout.write_text(json.dumps(self.data), encoding="utf-8")
        with patch.object(font_run.subprocess, "run", return_value=SimpleNamespace(returncode=0)):
            with self.assertRaises(ValueError) as failed:
                font_run.run(dict(self.step, charset=missing), self.dest, lambda _: self.font, None)
        expected = ", ".join(f"U+{ord(glyph):04X}" for glyph in "JKLMNOPQRSTUVWXY")
        self.assertEqual(str(failed.exception), f"Font lacks {expected}")

    def test_measure_detects_wrong_size_codepoint_and_each_invalid_bound(self):
        Image.new("RGBA", (9, 7), "white").save(self.image)
        cases = [
            {"left": -1, "right": 6, "bottom": 1, "top": 5},
            {"left": 6, "right": 5, "bottom": 1, "top": 5},
            {"left": 2, "right": 10, "bottom": 1, "top": 5},
            {"left": 2, "right": 6, "bottom": 1, "top": 8},
            {"left": 2, "right": 6, "bottom": 5, "top": 4},
            {"left": 2, "right": 6, "bottom": -1, "top": 5},
        ]
        for bounds in cases:
            with self.subTest(bounds=bounds):
                self.data["glyphs"][1]["atlasBounds"] = bounds
                self.layout.write_text(json.dumps(self.data), encoding="utf-8")
                self.assertEqual(font_run.measure(self.step, self.image), {"glyphs": False})
        self.data["glyphs"][1].pop("atlasBounds")
        self.layout.write_text(json.dumps(self.data), encoding="utf-8")
        self.assertEqual(font_run.measure(dict(self.step, charset=" Aô"), self.image), {"glyphs": False})
        for wrong_size in ((10, 7), (9, 8)):
            with self.subTest(size=wrong_size):
                Image.new("RGBA", wrong_size, "white").save(self.image)
                self.assertEqual(font_run.measure(self.step, self.image), {"glyphs": False})

    def test_artwork_uses_shaping_and_checks_text_size_ink_and_glyph_ids(self):
        step = dict(self.step, artwork={"language": "fr"})
        with patch.object(artwork, "render", return_value=self.image) as render:
            resolver = lambda name: self.dest / name
            self.assertEqual(font_run.run(step, self.dest, resolver, None), self.image)
            render.assert_called_once_with(step, self.dest, resolver)
        data = {"text": step["charset"], "size": [9, 7], "glyphs": [{"glyph": 1}, {"glyph": 2}]}
        for changes, color, valid in (({}, "white", True), ({"text": "A"}, "white", False),
                                       ({"size": [9, 8]}, "white", False), ({}, (0, 0, 0, 0), False),
                                       ({"glyphs": [{"glyph": 0}, {"glyph": 2}]}, "white", False)):
            with self.subTest(changes=changes, color=color):
                Image.new("RGBA", (9, 7), color).save(self.image)
                self.layout.write_text(json.dumps(dict(data, **changes)), encoding="utf-8")
                self.assertEqual(font_run.measure(step, self.image), {"glyphs": valid})
class FontArtworkSettingsTests(unittest.TestCase):
    """The artwork settings the plan accepts and refuses, judged without a font or harfbuzz."""

    def check(self, spec, **options):
        registry.validate(dict(kind="fontatlas", input="face.ttf", charset="AB", artwork=spec, **options))

    def test_artwork_settings_are_optional_and_the_defaults_are_usable(self):
        self.check({"direction": "ltr", "language": "el", "features": ["liga=1"], "color": "#ad3c71"})
        self.check({"features": ["kern", "liga=1"]})
        self.check({})

    def test_artwork_takes_each_writing_direction(self):
        for direction in ("ltr", "rtl", "ttb"):
            self.check({"direction": direction})

    def test_artwork_refuses_another_mode_or_an_unknown_setting(self):
        with self.assertRaisesRegex(ValueError, "artwork requires bitmap"):
            self.check({}, mode="msdf")
        with self.assertRaisesRegex(ValueError, "artwork requires bitmap"):
            self.check({"direction": "ltr", "spacing": 2})

    def test_artwork_refuses_an_unknown_direction(self):
        with self.assertRaisesRegex(ValueError, "expected ltr, rtl or ttb"):
            self.check({"direction": "up"})

    def test_artwork_refuses_a_malformed_color_or_language(self):
        for color in ("#ad3c7", "#ad3c711", 42):
            with self.assertRaisesRegex(ValueError, "invalid artwork color"):
                self.check({"color": color})
        with self.assertRaisesRegex(ValueError, "invalid artwork language"):
            self.check({"language": "el_GR"})

    def test_artwork_refuses_features_that_are_not_open_type_tags(self):
        for features in (["zz"], "liga=1", {"liga": 1}):
            with self.assertRaisesRegex(ValueError, "features must list OpenType tags"):
                self.check({"features": features})


class KerningTests(unittest.TestCase):
    def test_pair_spacing_comes_from_the_layout_engine_when_the_old_table_is_empty(self):
        class Face:
            def getlength(self, text, features):
                assert "-liga" in features
                return 1200 - (74 if text == "AV" and "kern" in features else 0)

        with patch("PIL.features.check", return_value=True), patch("PIL.ImageFont.truetype", return_value=Face()):
            found = font_run.kerning("face.otf", "AV \u6f22", [])
            kept = font_run.kerning("face.otf", "AV", [{"unicode1": 1, "unicode2": 2, "advance": .1}])
        self.assertEqual(found, [{"unicode1": 65, "unicode2": 86, "advance": -.074}])
        self.assertEqual(kept, [{"unicode1": 1, "unicode2": 2, "advance": .1}])
