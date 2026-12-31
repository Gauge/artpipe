"""Fast invariant tests for the uikit HUD widget plugin."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import execution
import main
from capabilities.uikit.plan import compute_layout
from runs import Run


def _make_panel(path, size=(96, 48)):
    im = Image.new("RGBA", size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(im)
    w, h = size
    draw.rounded_rectangle([2, 2, w - 3, h - 3], radius=8, fill=(52, 74, 112, 255), outline=(180, 200, 230, 255), width=2)
    im.save(path)


class UikitTests(unittest.TestCase):
    def setUp(self):
        scratch = ROOT / "data/artpipe/tmp"
        scratch.mkdir(exist_ok=True, parents=True)
        temp = tempfile.TemporaryDirectory(dir=scratch)
        self.addCleanup(temp.cleanup)
        base = Path(temp.name)
        self.home, self.tree = base / "runtime", base / "checkout"
        self.tree.mkdir()
        self.home.mkdir()
        self.panel = self.tree / "panel.png"
        _make_panel(self.panel, (48, 32))
        self.enterContext(mock.patch.object(main, "ROOT", self.tree))
        self.enterContext(mock.patch.object(main, "OUT", self.home / "output/artpipe"))
        self.enterContext(mock.patch.object(main, "locks", return_value=[]))
        self.enterContext(mock.patch.object(execution, "_backend", return_value={"test": 1}))
        self.enterContext(mock.patch.object(execution, "fingerprint", return_value={"code": "1"}))
        self.enterContext(contextlib.redirect_stderr(io.StringIO()))

    def run_step(self, cache=True, **options):
        brief = {"goal": "uikit", "input": "panel.png", "margins": [8, 8, 8, 8], "seed": 17, **options}
        result = main.run(brief, cache=cache)
        return Run(self.tree, result["manifest"], self.home)

    def test_label_is_dark_on_a_pale_panel_and_light_on_a_dark_one(self):
        from capabilities.uikit.run import _readable
        box = {"x": 4, "y": 4, "w": 20, "h": 10}
        for panel, dark in (((236, 220, 180, 255), True), ((190, 160, 90, 255), True), ((52, 74, 112, 255), False)):
            self.assertEqual(_readable(Image.new("RGBA", (32, 20), panel), box)[0] < 128, dark)

    def test_layout_only(self):
        path = self.run_step(layout_only=True).verified("asset")
        data = json.loads(path.read_text())
        self.assertEqual(data["regions"]["center"]["rect"], {"x": 8, "y": 8, "w": 32, "h": 16})
        self.assertEqual(data["splits"]["v"], [0., .25, .75, 1.])
        self.assertTrue((path.parent / data["source"]).is_file())
        self.assertFalse((path.parent / "atlas.png").exists())

    def test_states_atlas_ninepatch_and_cache(self):
        first = self.run_step(label="Play", scales=[1, 2], sizes=[[48, 32], [96, 32]])
        uikit_path = first.verified("asset")
        doc = json.loads(uikit_path.read_text(encoding="utf-8"))
        self.assertEqual(doc["schema"], "artpipe.uikit.v1")
        self.assertEqual(doc["ninepatch"], compute_layout(48, 32, [8, 8, 8, 8]))
        self.assertEqual(set(doc["states"]), {"normal", "hover", "pressed", "focus", "disabled"})

        atlas_path = first.verified("asset", "atlas.png")
        atlas_meta = json.loads(first.verified("asset", "atlas.json").read_text(encoding="utf-8"))
        self.assertEqual(len(atlas_meta["frames"]), 5)
        self.assertTrue(atlas_path.is_file())
        self.assertTrue(first.verified("asset", "preview.png").is_file())

        arrays = {}
        for name in doc["states"]:
            p = uikit_path.parent / "states" / f"{name}.png"
            with Image.open(p) as im:
                self.assertEqual(im.size, (48, 32))
                arrays[name] = np.asarray(im)
        # Every synthesized state must differ from normal and disabled must lower alpha.
        for name in ("hover", "pressed", "focus", "disabled"):
            self.assertFalse(np.array_equal(arrays["normal"], arrays[name]), f"{name} identical to normal")
        self.assertLess(arrays["disabled"][..., 3].mean(), arrays["normal"][..., 3].mean())

        # Label boxes match target_size - scaled_margins.
        scale2 = [s for s in doc["scales"] if s["scale"] == 2][0]
        box0 = scale2["boxes"][0]
        self.assertEqual(box0["pixel_size"], [96, 64])
        self.assertEqual(box0["label_box"], {"x": 16, "y": 16, "w": 64, "h": 32})

        second = self.run_step(label="Play", scales=[1, 2], sizes=[[48, 32], [96, 32]])
        self.assertEqual(second.done["asset"]["cache"]["state"], "hit")

    def test_states_of_a_large_panel_lie_on_one_page_that_grows(self):
        _make_panel(self.panel, (1024, 512))
        run = self.run_step(margins=[96, 64, 96, 64], scales=[1], sizes=[[1024, 512]])
        step = next(iter(run.done))
        doc = json.loads((run.folder / step / "uikit.json").read_text())
        frames = [row["atlas_frame"] for row in doc["states"].values()]
        self.assertEqual(sorted(p.name for p in (run.folder / step).glob("atlas*.png")), ["atlas.png"])
        self.assertTrue(all(f["x"] + f["w"] <= doc["atlas"]["size"]["w"] and f["y"] + f["h"] <= doc["atlas"]["size"]["h"] for f in frames))
        self.assertGreater(max(doc["atlas"]["size"].values()), 2048)
        self.assertIn("larger than 2048", " ".join(doc["warnings"]))
        self.assertEqual(self.run_step().state["state"], "ok")

    def test_overflow_gate_rejects_long_label(self):
        with self.assertRaisesRegex(RuntimeError, "overflow_ratio") as fail:
            self.run_step(
                label="An excessively long localized button caption that overflows",
                sizes=[[72, 36]],
                scales=[1],
                font_size=18,
                max_overflow_ratio=1.0,
            )
        run = Run(self.tree, fail.exception.manifest, self.home)
        self.assertFalse(run.summary()["ok"])
        self.assertGreater(run.current["checks"][-1]["actual"], 1.0)

    def test_long_label_wraps_at_the_requested_size_before_shrinking(self):
        label = "The Amber Anchor and the Humming Signal of Broken Clouds"
        run = self.run_step(label=label, sizes=[[242, 104], [539, 104]], scales=[1, 2], max_overflow_ratio=1.0)
        doc = json.loads(run.verified("asset").read_text())
        self.assertEqual(doc["warnings"], [])
        for entry in doc["scales"]:
            narrow, wide = (box["label_metrics"] for box in entry["boxes"])
            self.assertGreater(len(narrow["lines"]), 1)
            self.assertEqual(" ".join(narrow["lines"]), label)
            self.assertEqual(wide["lines"], [label])
            self.assertEqual(narrow["font_px"], 16 * entry["scale"])
            self.assertLessEqual(narrow["overflow_ratio"], 1.0)

    def test_label_shrinks_when_wrapping_at_base_size_is_too_tall(self):
        run = self.run_step(label="Play again", sizes=[[84, 36]], scales=[1], font_size=26,
                            max_overflow_ratio=1.0)
        box = json.loads(run.verified("asset").read_text())["scales"][0]["boxes"][0]
        self.assertGreaterEqual(box["label_metrics"]["font_px"], 10)
        self.assertLess(box["label_metrics"]["font_px"], 26)
        self.assertEqual(" ".join(box["label_metrics"]["lines"]), "Play again")

    def test_label_characters_without_a_font_are_named(self):
        from capabilities.uikit import run as uikit

        path = self.run_step(label="Rune \U000F0001", sizes=[[300, 60]], scales=[1]).verified("asset")
        self.assertIn("U+F0001", uikit.warnings({}, path.parent)[0])

    def test_unfit_label_warns_by_panel_and_keeps_ink_out_of_the_preview(self):
        from capabilities.uikit import run as uikit

        label = "UnbreakableWordUnbreakableWordUnbreakableWord"
        run = self.run_step(label=label, sizes=[[18, 18]], scales=[1], font_size=20)
        path = run.verified("asset")
        doc = json.loads(path.read_text())
        metrics = doc["scales"][0]["boxes"][0]["label_metrics"]
        self.assertEqual(metrics["font_px"], 10)
        self.assertTrue(metrics["overflows"])
        self.assertEqual(metrics["text"], label)
        expected = ["Label for panel 1x 18x18 exceeds its inner area at 10 px."]
        self.assertEqual(doc["warnings"], expected)
        self.assertEqual(uikit.warnings({}, path.parent), expected)
        with Image.open(run.verified("asset", "preview.png")) as preview:
            self.assertFalse(np.any(np.all(np.asarray(preview) == (248, 250, 252, 255), axis=-1)))

    def test_validation_rejects_bad_options(self):
        with self.assertRaisesRegex(ValueError, "states"):
            main.validate({"goal": "uikit", "input": "panel.png", "margins": [8, 8, 8, 8], "states": ["bogus"]})
        with self.assertRaisesRegex(ValueError, "focus_color"):
            main.validate({"goal": "uikit", "input": "panel.png", "margins": [8, 8, 8, 8], "focus_color": "blue"})
        with self.assertRaisesRegex(ValueError, "margins"):
            main.validate({"goal": "uikit", "input": "panel.png", "margins": [8, 8]})


class UikitPlanContractTests(unittest.TestCase):
    def test_optical_sizes_name_the_package_they_load(self):
        import registry

        step = {"kind": "uikit", "input": "panel.png", "margins": [8, 8, 8, 8]}
        self.assertEqual(registry.needs(step)["packages"], ["PIL", "numpy"])
        self.assertEqual(registry.needs({**step, "optical_sizes": [16]})["packages"], ["PIL", "numpy", "scipy"])
    def test_validation_preserves_closed_scale_and_size_limits(self):
        from capabilities.uikit import plan

        base = {"margins": [0, 0, 1, 0]}
        plan.validate(base)
        accepted = dict(base, scales=[.125, 16], sizes=[[4, 4096], [4096, 4]],
                        states=["normal", "disabled"], label_padding=[0, 0, 0, 0], focus_color="#99aacc80")
        plan.validate(accepted)
        invalid = [
            ({"margins": [0, -1, 0, 0]}, "margins must be four nonnegative integer pixels"),
            ({"label_padding": [0, -1, 0, 0]}, "label_padding must be four nonnegative integer pixels"),
            ({"label_padding": (0, 0, 0, 0)}, "label_padding must be four nonnegative integer pixels"),
            ({"layout_only": True, "max_overflow_ratio": 1}, "max_overflow_ratio requires label previews"),
            ({"optical_sizes": [1]}, "optical sizes must be unique integers in 4..2048"),
            ({"states": []}, "states must be a nonempty list"),
            ({"states": ("normal",)}, "states must be a nonempty list"),
            ({"states": ["focus", "focus"]}, "states must not contain duplicates"),
            ({"scales": []}, "scales must be a nonempty list of positive numbers"),
            ({"scales": (1., 2.)}, "scales must be a nonempty list of positive numbers"),
            ({"scales": [0]}, r"scales entries must be finite numbers in \(0, 16\]"),
            ({"scales": [16.5]}, r"scales entries must be finite numbers in \(0, 16\]"),
            ({"scales": [True]}, r"scales entries must be finite numbers in \(0, 16\]"),
            ({"scales": [float("nan")]}, r"scales entries must be finite numbers in \(0, 16\]"),
            ({"sizes": []}, "sizes must be a nonempty list of"),
            ({"sizes": [[3, 10]]}, "each size must be"),
            ({"sizes": [[100, 4097]]}, "each size must be"),
            ({"sizes": [[40, 5.]]}, "each size must be"),
            ({"sizes": [[40]]}, "each size must be"),
            ({"sizes": [(30, 40)]}, "each size must be"),
        ]
        for options, message in invalid:
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, message):
                plan.validate(dict(base, **options))

    def test_layout_partitions_asymmetric_margins_and_has_normalized_uvs(self):
        layout = compute_layout(40, 25, [7, 2, 11, 5])
        self.assertEqual({k: layout[k] for k in ("size", "origin", "margins", "center", "splits")}, {
            "origin": "top-left", "size": {"w": 40, "h": 25},
            "margins": {"left": 7, "top": 2, "right": 11, "bottom": 5},
            "center": {"x": 7, "y": 2, "w": 22, "h": 18},
            "splits": {"u": [0., .175, .725, 1.], "v": [0., .08, .8, 1.]},
        })
        expected = {
            "top_left": ([0, 0, 7, 2], [0., 0., .175, .08]),
            "top": ([7, 0, 22, 2], [.175, 0., .725, .08]),
            "top_right": ([29, 0, 11, 2], [.725, 0., 1., .08]),
            "left": ([0, 2, 7, 18], [0., .08, .175, .8]),
            "center": ([7, 2, 22, 18], [.175, .08, .725, .8]),
            "right": ([29, 2, 11, 18], [.725, .08, 1., .8]),
            "bottom_left": ([0, 20, 7, 5], [0., .8, .175, 1.]),
            "bottom": ([7, 20, 22, 5], [.175, .8, .725, 1.]),
            "bottom_right": ([29, 20, 11, 5], [.725, .8, 1., 1.]),
        }
        self.assertEqual(layout["regions"], {
            name: {"rect": dict(zip(("x", "y", "w", "h"), rect)), "uv": dict(zip(("u0", "v0", "u1", "v1"), uv))}
            for name, (rect, uv) in expected.items()
        })
        self.assertEqual(compute_layout(1, 1, [0, 0, 0, 0])["center"], {"x": 0, "y": 0, "w": 1, "h": 1})

    def test_layout_rejects_single_axis_errors_and_zero_center_dimensions(self):
        for width, height in ((True, 10), (10, True), (0, 10), (10, 0), (10., 10), (10, 10.)):
            with self.subTest(width=width, height=height), self.assertRaisesRegex(
                    ValueError, "image width and height must be positive integers"):
                compute_layout(width, height, [0, 0, 0, 0])
        with self.assertRaisesRegex(ValueError, "margins must be four nonnegative integer pixels"):
            compute_layout(10, 11, (0, 0, 0, 0))
        for margins in ([4, 1, 6, 1], [2, 5, 2, 6]):
            with self.subTest(margins=margins), self.assertRaisesRegex(
                    ValueError, r"leave no positive center in 10x11$"):
                compute_layout(10, 11, margins)

    def test_output_types_and_delivery_flags_match_the_requested_widget_mode(self):
        from capabilities.uikit import plan

        self.assertEqual(plan.outputs({"layout_only": True}), {"panel.png": {"type": "image", "deliver": True}})
        self.assertEqual(plan.outputs({"layout_only": False}), {
            "atlas.png": {"type": "image", "deliver": True}, "atlas.json": {"type": "atlas", "deliver": True},
            "states": {"type": "directory", "deliver": True}, "preview.png": {"type": "image", "deliver": True},
        })
        for mode in (True, False):
            companions = plan.outputs({"layout_only": mode, "optical_sizes": [8]})
            self.assertEqual(companions["optical"], {"type": "directory", "deliver": True})
            self.assertEqual(companions["optical/metrics.json"], {"type": "metadata", "deliver": False})
            self.assertEqual(companions["optical/8-icon.png"], {"type": "image", "deliver": False})


class UikitRunContractTests(unittest.TestCase):
    def setUp(self):
        from capabilities.uikit import run

        self.mod = run
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.dest = Path(directory.name)

    def test_state_palette_preserves_alpha_and_press_motion_exactly(self):
        base = Image.new("RGBA", (8, 8), (30, 80, 211, 255))
        for point, color in {
            (1, 1): (20, 220, 45, 1), (4, 4): (240, 17, 160, 0),
            (2, 2): (250, 4, 70, 128), (2, 3): (40, 211, 9, 16), (1, 2): (100, 200, 80, 2),
        }.items():
            base.putpixel(point, color)
        points = [(1, 1), (2, 2), (2, 3), (2, 4), (1, 2), (4, 4), (0, 0), (6, 6)]
        expected = {
            "hover": [(34, 255, 63, 1), (255, 16, 91, 128), (57, 252, 22, 16), (46, 103, 252, 255),
                      (126, 240, 103, 2), (255, 31, 194, 0), (46, 103, 252, 255), (46, 103, 252, 255)],
            "pressed": [(10, 178, 31, 1), (204, 0, 52, 128), (204, 0, 52, 128), (27, 171, 1, 16),
                        (78, 162, 61, 2), (195, 8, 128, 0), (19, 61, 171, 255), (19, 61, 171, 255)],
            "disabled": [(137, 174, 141, 1), (111, 65, 77, 70), (137, 169, 131, 8), (81, 91, 115, 140),
                         (155, 174, 151, 1), (118, 76, 103, 0), (81, 91, 115, 140), (81, 91, 115, 140)],
            "focus": [(20, 220, 45, 1), (190, 54, 179, 192), (40, 211, 9, 16), (95, 79, 222, 255),
                      (100, 200, 80, 2), (240, 17, 160, 0), (95, 79, 222, 255), (95, 79, 222, 255)],
        }
        for state, pixels in expected.items():
            with self.subTest(state=state):
                result = self.mod._build_state(base, state, [2, 2, 4, 3], "#a04fe980", 2)
                self.assertEqual([result.getpixel(q) for q in points], pixels)
        self.assertEqual(self.mod._hex_rgba("#aa446680"), (170, 68, 102, 128))

    def test_focus_ring_uses_circular_erosion_and_has_a_border_for_tiny_or_transparent_widgets(self):
        empty = Image.new("RGBA", (3, 3))
        opaque = Image.new("RGBA", (3, 3), "black")
        for source in (empty, opaque):
            with self.subTest(pixel=source.getpixel((1, 1))):
                result = self.mod._build_state(source, "focus", [0, 0, 0, 0], "#123456", 4)
                self.assertEqual(result.getpixel((0, 1)), (18, 52, 86, 255))
                self.assertEqual(result.getpixel((1, 1)), source.getpixel((1, 1)))
                self.assertEqual(result.getpixel((2, 1)), (18, 52, 86, 255))
                self.assertEqual(result.getpixel((1, 0)), (18, 52, 86, 255))
        shape = Image.new("RGBA", (12, 12))
        shape.paste((255, 255, 255, 255), (2, 2, 10, 10))
        shape.putpixel((3, 3), (0, 0, 0, 0))
        result = self.mod._build_state(shape, "focus", [0, 0, 0, 0], "#123456", 2)
        self.assertEqual(result.getpixel((5, 4)), (255, 255, 255, 255))
        self.assertEqual(result.getpixel((3, 4)), (18, 52, 86, 255))
        self.assertEqual(result.getpixel((0, 4)), (0, 0, 0, 0))

    def test_font_fallback_loads_small_glyphs_and_measures_signed_offsets(self):
        from PIL import ImageFont

        with mock.patch.object(self.mod.glyphs, "font") as load:
            self.mod._load_font(4.9)
            load.assert_called_once_with(6, *self.mod._SYSTEM_FONTS)
        with mock.patch.object(self.mod, "_SYSTEM_FONTS", (__file__,)):   # not a font
            self.assertEqual(self.mod._load_font(10.5).getname(), ImageFont.load_default(10).getname())
        font = ImageFont.load_default()
        with mock.patch.object(ImageDraw.ImageDraw, "textbbox", return_value=(-2, 3, 11, 14)):
            self.assertEqual(self.mod._measure_text("glyph", font), (13, 11, -2, 3))
        self.assertEqual(self.mod._measure_text("", font), (0, 0, 0, 0))

    def test_nine_slice_sampling_preserves_asymmetric_corners_and_skips_zero_edges(self):
        source = Image.new("RGBA", (5, 5))
        for y in range(5):
            for x in range(5):
                source.putpixel((x, y), (10 * x, 20 * y, 0, 255))
        stretched, margins = self.mod._stretch_ninepatch(source, [1, 2, 2, 1], 9, 8, 1, "nearest")
        self.assertEqual(margins, (1, 2, 2, 1))
        np.testing.assert_array_equal(np.asarray(stretched)[0, :, 0], [0, 10, 10, 10, 20, 20, 20, 30, 40])
        np.testing.assert_array_equal(np.asarray(stretched)[:, 8, 1], [0, 20, 40, 40, 60, 60, 60, 80])
        narrow = self.mod._stretch_ninepatch(source, [1, 2, 2, 1], 4, 4, 1, "nearest")[0]
        self.assertEqual(narrow.size, (4, 4))
        self.assertEqual(self.mod._stretch_ninepatch(source, [0, 0, 0, 0], 5, 5, 1, "nearest")[0].tobytes(),
                         source.tobytes())
        box = self.mod._stretch_ninepatch(source, [0, 0, 0, 0], 8, 8, 1, "lanczos")[0]
        self.assertEqual(box.tobytes(), source.resize((8, 8), Image.Resampling.LANCZOS).tobytes())
        for width, height in ((3, 8), (9, 3)):
            with self.subTest(width=width, height=height), self.assertRaisesRegex(ValueError, "too small for scaled margins"):
                self.mod._stretch_ninepatch(source, [1, 2, 2, 1], width, height, 1, "nearest")

    def test_contact_sheet_rows_and_label_positions_have_exact_geometry(self):
        states = [("normal", Image.new("RGBA", (8, 10), (1, 2, 3, 255))),
                  ("hover", Image.new("RGBA", (7, 11), (6, 3, 4, 255)))]
        cards = [{"image": Image.new("RGBA", (18, 12), (30 + i, 32, 35, 255)),
                  "scale": 1, "size": [18, 12], "overflows": bool(i % 2),
                  "label": ("Go", "fixture-font", 14, (5, 4, -2, 1)),
                  "label_box": {"x": 2, "y": 3, "w": 11, "h": 8}} for i in range(5)]
        with (mock.patch.object(ImageDraw.ImageDraw, "text") as text,
              mock.patch.object(self.mod, "_load_font", return_value="fixture-font")):
            preview = self.mod._render_preview(states, cards)
        self.assertEqual(preview.size, (640, 181))
        self.assertEqual(preview.getpixel((0, 0)), (28, 31, 38, 255))
        self.assertEqual(preview.getpixel((18, 98)), (30, 32, 35, 255))
        self.assertEqual(preview.getpixel((18, 97)), (90, 220, 140, 255))
        self.assertEqual(preview.getpixel((16, 38)), (1, 2, 3, 255))
        self.assertEqual(preview.getpixel((40, 38)), (6, 3, 4, 255))
        self.assertEqual(preview.getpixel((16, 87)), (30, 32, 35, 255))
        self.assertEqual(preview.getpixel((16, 137)), (34, 32, 35, 255))
        self.assertEqual(preview.getpixel((18, 90)), (90, 220, 140, 255))
        self.assertEqual(preview.getpixel((28, 91)), (90, 220, 140, 255))
        self.assertEqual(preview.getpixel((174, 90)), (255, 85, 85, 255))
        self.assertEqual(preview.getpixel((17, 88)), (30, 32, 35, 255))
        titles = [((16 + i * 156, 65), f"1x 18x12 {'OVERFLOW' if i % 2 else 'OK'}") for i in range(4)]
        titles.append(((16, 115), "1x 18x12 OK"))
        self.assertEqual([c.args for c in text.call_args_list if c.args[1].startswith("1x")], titles)
        self.assertEqual([c.kwargs["fill"][:3] for c in text.call_args_list if c.args[1].startswith("1x")],
                         [(180, 230, 190), (255, 110, 110), (180, 230, 190), (255, 110, 110), (180, 230, 190)])
        labels = [c.args for c in text.call_args_list if c.args[1] == "Go"]
        self.assertEqual(labels, [((23, 91), "Go"), ((335, 91), "Go"), ((23, 141), "Go")])

    def test_export_preserves_atlas_coordinates_and_exact_label_fit_boundaries(self):
        from capabilities.uikit import plan
        import optical

        src = self.dest / "source.png"
        Image.new("RGB", (40, 32), (10, 20, 40)).save(src)
        step = {
            "input": "placeholder", "margins": [3, 2, 4, 5], "layout_only": False,
            "optical_sizes": [8], "states": ["normal", "focus"], "focus_color": "#224466",
            "focus_width": 2, "padding": 0, "scales": [1.5, .5], "sizes": [[40, 24], [60, 32]],
            "label": "Open", "font_size": 10, "label_padding": [4, 2, 3, 1], "resample": "nearest",
            "max_overflow_ratio": 1.0,
        }
        resolver = mock.Mock(return_value=src)
        measurements = [(15, 39, 22), (15, 60, 26), (6, 14, 7), (6, 17, 9)]
        layouts = [("Open", "fixture-font", px, (w, h, 0, 0)) for px, w, h in measurements]
        with (mock.patch.object(optical, "export") as export,
              mock.patch.object(self.mod, "_fit_label", side_effect=layouts) as fit,
              mock.patch.object(self.mod.atlaspack, "atlaspack", wraps=self.mod.atlaspack.atlaspack) as pack,
              mock.patch.object(self.mod, "_render_preview", return_value=Image.new("RGBA", (2, 2))) as preview):
            result = self.mod.run(step, self.dest, resolver, None)
        self.assertEqual(result, self.dest / "uikit.json")
        resolver.assert_called_once_with("placeholder")
        export.assert_called_once()
        self.assertEqual(export.call_args.args[0], step)
        self.assertEqual(export.call_args.args[1].mode, "RGBA")
        self.assertEqual(export.call_args.args[2:], (self.dest, resolver))
        doc = json.loads(result.read_text())
        self.assertTrue(result.read_text().endswith("\n"))
        self.assertEqual(doc["source"], {"file": "source.png", "size": {"w": 40, "h": 32}, "mode": "RGB"})
        self.assertEqual(doc["ninepatch"], plan.compute_layout(40, 32, step["margins"]))
        actual_atlas = json.loads((self.dest / "atlas.json").read_text())
        aw, ah = (actual_atlas["meta"]["size"][k] for k in ("w", "h"))
        self.assertEqual(doc["atlas"], {"image": "atlas.png", "meta": "atlas.json", "size": {"w": aw, "h": ah}, "padding": 0})
        for name, source_frame in zip(step["states"], actual_atlas["frames"], strict=True):
            frame = source_frame["frame"]
            x, y, w, h = (frame[k] for k in ("x", "y", "w", "h"))
            self.assertEqual(doc["states"][name], {
                "file": f"states/{name}.png", "size": {"w": 40, "h": 32}, "atlas_frame": frame,
                "uv": {"u0": x / aw, "v0": y / ah, "u1": (x + w) / aw, "v1": (y + h) / ah},
            })
        box = doc["scales"][0]["boxes"][0]
        self.assertEqual(box, {
            "logical_size": [40, 24], "pixel_size": [60, 36],
            "scaled_margins": {"left": 4, "top": 3, "right": 6, "bottom": 8},
            "label_box": {"x": 10, "y": 6, "w": 40, "h": 20},
            "label_metrics": {"text": "Open", "lines": ["Open"], "font_px": 15, "width": 39, "height": 22, "overflow_x": False,
                              "overflow_y": True, "overflows": True, "overflow_ratio": 1.1},
        })
        self.assertEqual(doc["summary"], {"state_count": 2, "scale_count": 2, "box_count": 4,
                                          "overflow_count": 2, "max_overflow_ratio": 1.1667})
        self.assertEqual(len(preview.call_args.args[1]), 4)
        self.assertEqual([(call.args[1], call.args[2]) for call in fit.call_args_list],
                         [(10, 1.5), (10, 1.5), (10, .5), (10, .5)])
        self.assertEqual(pack.call_args.args[0]["extrude"], 0)
        self.assertEqual(self.mod.measure(step, result), {
            "states_complete": True, "valid_label_boxes": True, "overflow_ratio": 1.1667,
        })

        doc["scales"][0]["boxes"][0]["label_box"]["w"] = 0
        result.write_text(json.dumps(doc), encoding="utf-8")
        self.assertFalse(self.mod.measure(step, result)["valid_label_boxes"])
        (self.dest / "states/focus.png").unlink()
        self.assertFalse(self.mod.measure(step, result)["states_complete"])

    def test_default_sizes_and_layout_measure_separate_a_zero_dimension(self):
        src = self.dest / "input.png"
        Image.new("RGBA", (100, 32)).save(src)
        step = {
            "input": src, "margins": [5, 3, 6, 4], "padding": 1, "states": ["normal"],
            "focus_color": "#224466", "focus_width": 1, "scales": [1], "font_size": 10,
            "label_padding": [0, 0, 0, 0], "resample": "nearest",
        }
        result = self.mod.run(step, self.dest, Path, None)
        doc = json.loads(result.read_text())
        self.assertEqual([box["logical_size"] for box in doc["scales"][0]["boxes"]], [[100, 32], [200, 32]])
        layout = dict(step, layout_only=True)
        result = self.mod.run(layout, self.dest, Path, None)
        doc = json.loads(result.read_text())
        self.assertEqual(result.read_text(), json.dumps(doc, indent=2) + "\n")
        self.assertEqual(self.mod.measure(layout, result), {"states_complete": True, "valid_label_boxes": True})
        for changes in ({"w": 0}, {"h": 0}):
            changed = dict(doc, center=dict(doc["center"], **changes))
            result.write_text(json.dumps(changed), encoding="utf-8")
            self.assertEqual(self.mod.measure(layout, result), {"states_complete": True, "valid_label_boxes": False})

    def test_minimum_rendered_label_area_and_nonpositive_height_are_distinct(self):
        src = self.dest / "tiny-input.png"
        Image.new("RGB", (4, 4), (10, 20, 40)).save(src)
        step = {
            "input": src, "margins": [0, 0, 0, 0], "states": ["normal"], "focus_color": "#224466",
            "focus_width": 1, "padding": 0, "scales": [.125], "sizes": [[4, 4]], "label": "O",
            "font_size": 8, "label_padding": [0, 0, 0, 0], "resample": "nearest",
        }
        output_dir = self.dest / "parent" / "child"
        with (mock.patch.object(self.mod, "_measure_text", return_value=(1, 1, 0, 0)),
              mock.patch.object(self.mod, "_render_preview", return_value=Image.new("RGBA", (1, 1)))):
            path = self.mod.run(step, output_dir, Path, None)
            first = json.loads(path.read_text())["scales"][0]["boxes"][0]
            self.assertEqual(first["pixel_size"], [1, 1])
            self.assertEqual(first["label_box"], {"x": 0, "y": 0, "w": 1, "h": 1})
            self.assertFalse(first["label_metrics"]["overflows"])
            self.assertEqual(first["label_metrics"]["overflow_ratio"], 1.)
            self.assertTrue(self.mod.measure(step, path)["valid_label_boxes"])

            # Input and output geometry can be valid while padding consumes the label height.
            bad = dict(step, scales=[1.], label_padding=[0, 2, 0, 2])
            path = self.mod.run(bad, output_dir, Path, None)
            second = json.loads(path.read_text())["scales"][0]["boxes"][0]
            self.assertEqual(second["label_box"]["h"], 0)
            self.assertTrue(second["label_metrics"]["overflows"])
            self.assertEqual(second["label_metrics"]["overflow_ratio"], 9999.)
            self.assertFalse(self.mod.measure(bad, path)["valid_label_boxes"])
