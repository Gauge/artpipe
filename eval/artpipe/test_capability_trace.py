"""Fast hermetic invariant tests for the trace vector art plugin."""
import contextlib
import io
import json
from pathlib import Path
import stat
import sys
import tempfile
import unittest

import numpy as np
from unittest import mock
from xml.etree import ElementTree as ET

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
sys.path.insert(0, str(ROOT / "eval/artpipe"))
import block_needs
import execution
import fake_resvg
import main
import vectorise
from runs import Run
from capabilities.trace import run as trace_run


def _make_icon(path, size=(64, 64)):
    im = Image.new("RGBA", size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(im)
    draw.polygon([(32, 6), (56, 24), (48, 56), (16, 56), (8, 24)], fill=(220, 72, 58, 255))
    draw.ellipse([22, 22, 42, 42], fill=(248, 214, 72, 255))
    im.save(path)


def _write_fake_vtracer(path):
    """Hermetic vtracer CLI stub emitting realistic SVG paths without live package access."""
    script = f"""#!{sys.executable}
import sys
args = sys.argv[1:]
if "--version" in args:
    print("vtracer 1.0.0-fixture")
    raise SystemExit(0)
out = args[args.index("--output") + 1]
clustering = args[args.index("--clustering") + 1] if "--clustering" in args else "color-cluster"
if clustering == "bw":
    body = '<path d="M32,6 L56,24 L48,56 L16,56 L8,24 Z" fill="#000000"/>'
else:
    body = (
        '<path d="M32,6 L56,24 L48,56 L16,56 L8,24 Z" fill="#DC483A"/>'
        '<path d="M22,32 A10,10 0 1,0 42,32 A10,10 0 1,0 22,32 Z" fill="#F8D648"/>'
    )
import re
from PIL import Image
scale = Image.open(args[args.index("--input") + 1]).width / 64
body = re.sub(r'(?<= d=")[^"]*', lambda d: re.sub(r"[0-9.]+(?=[, ])|(?<=,)[0-9.]+", lambda n: n[0] if n[0] in "01" else str(float(n[0]) * scale), d[0]), body)
svg = (
    '<?xml version="1.0" encoding="UTF-8"?>\\n'
    '<svg version="1.1" xmlns="http://www.w3.org/2000/svg" width="64" height="64">'
    + body + '</svg>\\n'
)
open(out, "w", encoding="utf-8").write(svg)
"""
    path.write_text(script, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


class TraceTests(unittest.TestCase):
    def setUp(self):
        scratch = ROOT / "data/artpipe/tmp"
        scratch.mkdir(exist_ok=True, parents=True)
        temp = tempfile.TemporaryDirectory(dir=scratch)
        self.addCleanup(temp.cleanup)
        base = Path(temp.name)
        self.home, self.tree = base / "runtime", base / "checkout"
        self.tree.mkdir()
        self.home.mkdir()
        self.icon = self.tree / "icon.png"
        _make_icon(self.icon)
        self.fake_vtracer = base / "vtracer"
        _write_fake_vtracer(self.fake_vtracer)
        self.enterContext(mock.patch.object(main, "ROOT", self.tree))
        self.enterContext(mock.patch.object(vectorise, "load_resvg", lambda: fake_resvg))
        self.enterContext(mock.patch.object(block_needs, "commands", return_value=[]))  # fakes stand in
        self.enterContext(mock.patch.object(main, "OUT", self.home / "output/artpipe"))
        self.enterContext(mock.patch.object(main, "locks", return_value=[]))
        self.enterContext(mock.patch.object(execution, "_backend", return_value={"test": 1}))
        self.enterContext(mock.patch.object(execution, "fingerprint", return_value={"code": "1"}))
        self.enterContext(mock.patch.object(trace_run, "find_vtracer", return_value=str(self.fake_vtracer)))
        self.enterContext(contextlib.redirect_stderr(io.StringIO()))

    def run_step(self, cache=True, **options):
        brief = {"goal": "trace", "input": "icon.png", "preview_sizes": [64], "seed": 17, **options}
        result = main.run(brief, cache=cache)
        return Run(self.tree, result["manifest"], self.home)

    def test_color_and_silhouette_trace_and_cache(self):
        first = self.run_step(clustering="color-cluster", mode="spline", preview_sizes=[32, 64])
        svg_path = first.verified("asset")
        root = ET.fromstring(svg_path.read_text(encoding="utf-8"))
        self.assertEqual(root.attrib.get("viewBox"), "0 0 64 64")
        meta = json.loads(first.verified("asset", "trace.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["schema"], "artpipe.trace.v1")
        self.assertGreaterEqual(meta["svg"]["path_count"], 2)
        self.assertGreater(meta["fidelity"]["silhouette_iou"], 0.85)
        self.assertTrue((svg_path.parent / "previews/scale-32.png").is_file())
        self.assertTrue((svg_path.parent / "previews/scale-64.png").is_file())
        self.assertTrue(first.verified("asset", "preview.png").is_file())

        second = self.run_step(clustering="color-cluster", mode="spline", preview_sizes=[32, 64])
        self.assertEqual(second.done["asset"]["cache"]["state"], "hit")

        mono = self.run_step(
            clustering="bw",
            input_mode="alpha_mask",
            fill_color="#112233",
            cache=False,
        )
        mono_meta = json.loads(mono.verified("asset", "trace.json").read_text(encoding="utf-8"))
        self.assertEqual(mono_meta["svg"]["fills"], ["#112233"])
        self.assertGreater(mono_meta["fidelity"]["silhouette_iou"], 0.85)

    def test_soft_edges_reach_the_tracer_as_a_clean_outline(self):
        """VTracer draws any pixel that is not clear as solid, so stray colours in a soft edge became loose shapes."""
        art = np.zeros((40, 60, 4), np.uint8)
        art[10:14, 8:50] = (200, 120, 40, 255)          # a bar four pixels thick
        art[9, 8:50] = art[14, 8:50] = (0, 0, 0, 40)    # its soft edge, with leftover black under the cover
        src = self.tree / "bar.png"
        Image.fromarray(art).save(src)
        for mode, scale in (("spline", 4), ("pixel", 1)):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory(dir=self.tree) as tmp:
                prepared, *_ = trace_run._prepare_input(src, tmp, "color-cluster", "rgba", 128, mode)
                with Image.open(prepared) as im:
                    got = np.asarray(im)
                self.assertEqual(got.shape, (40 * scale, 60 * scale, 4))
                self.assertEqual(set(np.unique(got[..., 3])), {0, 255})
                shown = got[got[..., 3] > 0]
                self.assertEqual({tuple(c) for c in shown[:, :3]}, {(200, 120, 40)})
                rows = np.nonzero(got[:, 30 * scale, 3])[0]
                self.assertAlmostEqual(len(rows) / scale, 4, delta=.51)

    def test_max_paths_gate_rejects_excess_paths(self):
        with self.assertRaisesRegex(RuntimeError, "path_count") as fail:
            self.run_step(clustering="color-cluster", max_paths=1)
        run = Run(self.tree, fail.exception.manifest, self.home)
        self.assertFalse(run.summary()["ok"])
        self.assertGreater(run.current["checks"][-1]["actual"], 1)

    def test_validation_rejects_bad_options(self):
        with self.assertRaisesRegex(ValueError, "fill_color"):
            main.validate({"goal": "trace", "input": "icon.png", "fill_color": "#112233"})
        with self.assertRaisesRegex(ValueError, "alpha_mask"):
            main.validate({"goal": "trace", "input": "icon.png", "input_mode": "alpha_mask"})
        with self.assertRaisesRegex(ValueError, "preview_sizes"):
            main.validate({"goal": "trace", "input": "icon.png", "preview_sizes": [4]})


class ContourCompatibilityTests(unittest.TestCase):
    def test_trace_contour_wrapper_preserves_svg_name_and_rasterizer(self):
        from capabilities.trace import contours

        step = {"mode": "contours"}
        src, dest, temp = Path("source.png"), Path("destination"), Path("scratch")
        rasterize = mock.Mock()
        expected = dest / "vector.svg"
        with mock.patch.object(vectorise, "build_contours", return_value=expected) as build:
            result = contours.build(step, src, dest, temp, rasterize=rasterize)
        self.assertEqual(result, expected)
        build.assert_called_once_with(step, src, dest, temp, rasterize_fn=rasterize, svg_filename="vector.svg")


class TraceOutputContractTests(unittest.TestCase):
    def test_colour_trace_rejects_invisible_art(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "invisible.png"
            Image.new("RGBA", (8, 8), (100, 90, 80, 0)).save(src)
            with self.assertRaisesRegex(ValueError, "foreground"):
                trace_run._prepare_input(src, tmp, "color-cluster", "rgba", 128)

    def test_colour_trace_keeps_grey16(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "mid.png"
            Image.fromarray(np.full((2, 3), 128 * 257, dtype=np.uint16)).save(src)
            path, *_ = trace_run._prepare_input(src, tmp, "color-cluster", "rgba", 128)
            with Image.open(path) as image:
                self.assertEqual(image.getpixel((0, 0)), (128, 128, 128, 255))

    def test_prepared_raster_uses_alpha_and_white_compositing_boundaries(self):
        with tempfile.TemporaryDirectory() as temp:
            src = Path(temp) / "icon.png"
            icon = Image.new("RGBA", (3, 1))
            icon.putdata([(255, 0, 0, 128), (0, 0, 0, 127), (0, 0, 0, 249)])
            icon.save(src)
            red = (255, 0, 0)
            examples = [
                ("bw", "alpha_mask", "RGB", [(0, 0, 0), (255, 255, 255), (0, 0, 0)]),
                ("color-cluster", "luma_white", "RGB", [(255, 127, 127), (128, 128, 128), (6, 6, 6)]),
                ("bw", "rgba", "RGB", [(255, 127, 127), (128, 128, 128), (6, 6, 6)]),
                ("color-cluster", "rgba", "RGBA", [(*red, 255), (0, 0, 0, 0), (0, 0, 0, 255)]),
            ]
            for clustering, mode, expected_mode, expected_pixels in examples:
                with self.subTest(clustering=clustering, mode=mode):
                    path, original, original_mode, has_alpha = trace_run._prepare_input(src, temp, clustering, mode, 128)
                    self.assertEqual((path.name, original_mode, has_alpha), ("prepared.png", "RGBA", True))
                    self.assertEqual([tuple(p) for p in np.asarray(original)[0]], [tuple(p) for p in np.asarray(icon)[0]])
                    with Image.open(path) as prepared:
                        self.assertEqual((prepared.mode, [tuple(p) for p in np.asarray(prepared)[0]]), (expected_mode, expected_pixels))

            Image.new("RGBA", (1, 1), (8, 16, 32, 250)).save(src)
            path, _, _, has_alpha = trace_run._prepare_input(src, temp, "bw", "rgba", 128)
            self.assertFalse(has_alpha)
            with Image.open(path) as prepared:
                self.assertEqual((prepared.mode, prepared.getpixel((0, 0))), ("RGBA", (8, 16, 32, 250)))

            Image.new("RGB", (1, 1), (8, 16, 32)).save(src)
            path, original, original_mode, has_alpha = trace_run._prepare_input(src, temp, "color-cluster", "rgba", 128)
            self.assertEqual((original.mode, original_mode, has_alpha), ("RGBA", "RGB", False))
            with Image.open(path) as prepared:
                self.assertEqual(prepared.getpixel((0, 0)), (8, 16, 32, 255))


    def test_fidelity_counts_union_and_compares_colors_at_the_alpha_boundary(self):
        source = Image.new("RGBA", (3, 1))
        source.putdata([(127, 0, 0, 128), (255, 255, 255, 127), (0, 0, 255, 0)])
        compared = Image.new("RGBA", source.size)
        compared.putdata([(64, 0, 255, 128), (255, 255, 255, 127), (255, 0, 0, 0)])
        self.assertEqual(trace_run._fidelity_metrics(source, compared),
                         {"silhouette_iou": 1.0, "rgb_rmse": 0.5947})
        compared.putpixel((1, 0), (255, 255, 255, 128))
        self.assertEqual(trace_run._fidelity_metrics(source, compared),
                         {"silhouette_iou": 0.5, "rgb_rmse": 0.4205})
        empty = Image.new("RGBA", source.size)
        self.assertEqual(trace_run._fidelity_metrics(empty, empty),
                         {"silhouette_iou": 1.0, "rgb_rmse": 0.0})

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dest = Path(temp.name)
        self.src = self.dest / "icon.png"
        self.source = Image.new("RGBA", (10, 5), (45, 65, 85, 250))
        self.source.save(self.src)
        self.step = {
            "input": "input-ref", "clustering": "bw", "hierarchical": "stacked",
            "mode": "pixel", "input_mode": "alpha_mask", "filter_speckle": 3,
            "color_precision": 6, "gradient_step": 12, "path_precision": 7,
            "optimize": "quality", "threshold": 128, "simplify": 0.5,
            "max_colors": 5, "fill_color": "#123456", "preview_sizes": [4, 10],
        }
        self.resolver = mock.Mock(return_value=self.src)

    def test_vtracer_arguments_previews_and_report(self):
        import optical

        self.step["optical_sizes"] = [4]
        logs = []
        arrays = {}

        def invoke(args, **options):
            prepared = Path(args[2])
            self.assertEqual(prepared.name, "prepared.png")
            with Image.open(prepared) as raster:
                self.assertEqual(raster.getpixel((0, 0)), (0, 0, 0))
            expected = [
                "trace-bin", "--input", str(prepared), "--output", str(self.dest / "vector.svg"),
                "--clustering", "bw", "--hierarchical", "stacked", "--mode", "pixel",
                "--filter-speckle", "3", "--color-precision", "6", "--gradient-step", "12",
                "--path-precision", "7", "--optimize", "quality", "--threshold", "128",
                "--simplify", "0.5", "--max-colors", "5",
            ]
            self.assertEqual(args, expected)
            self.assertEqual(options, {"capture_output": True, "text": True, "timeout": 120})
            (self.dest / "vector.svg").write_text("<svg/>", encoding="utf-8")
            return mock.Mock(returncode=0)

        def rasterise(svg, width, height, *, out_png=None, crisp_edges=False):
            self.assertEqual(svg, self.dest / "vector.svg")
            logs.append((width, height, out_png, crisp_edges))
            pixels = np.asarray(self.source.resize((width, height)))
            arrays[(width, height)] = pixels
            return pixels

        with (mock.patch.object(vectorise, "find_vtracer", return_value="trace-bin") as find,
              mock.patch.object(vectorise, "vtracer_version", return_value="fixture-1.2") as version,
              mock.patch.object(trace_run.subprocess, "run", side_effect=invoke) as command,
              mock.patch.object(vectorise, "normalize_svg", return_value={"fills": ["#123456"]}) as normalize,
              mock.patch.object(vectorise, "rasterise_svg", side_effect=rasterise),
              mock.patch.object(vectorise, "build_preview_sheet", return_value=self.source) as sheet,
              mock.patch.object(optical, "export") as export):
            result = trace_run.run(self.step, self.dest, self.resolver, mock.Mock())
        self.assertEqual(result, self.dest / "vector.svg")
        find.assert_called_once_with()
        version.assert_called_once_with("trace-bin")
        command.assert_called_once()
        self.resolver.assert_called_once_with("input-ref")
        normalize.assert_called_once_with(result, 10, 5, fill_color="#123456", canonical_hex_lower=False)
        self.assertEqual(logs, [(4, 2, self.dest / "previews/scale-4.png", True),
                                (10, 5, self.dest / "previews/scale-10.png", True)])
        export.assert_called_once()
        step, native, dest, resolver = export.call_args.args
        self.assertEqual((step, native.mode, dest, resolver), (self.step, "RGBA", self.dest, self.resolver))
        np.testing.assert_array_equal(np.asarray(native), arrays[(10, 5)])
        pixels, rendered = sheet.call_args.args
        np.testing.assert_array_equal(pixels, np.asarray(self.source))
        self.assertEqual([(item["box"], item["path"], item["size"]) for item in rendered], [
            (4, self.dest / "previews/scale-4.png", [4, 2]),
            (10, self.dest / "previews/scale-10.png", [10, 5]),
        ])
        self.assertTrue((self.dest / "preview.png").exists())
        expected = {
            "schema": "artpipe.trace.v1",
            "tool": {"name": "vtracer", "version": "fixture-1.2"},
            "source": {"file": "icon.png", "size": {"w": 10, "h": 5}, "mode": "RGBA", "has_transparency": False},
            "settings": {key: self.step[key] for key in (
                "clustering", "hierarchical", "mode", "input_mode", "filter_speckle", "color_precision",
                "gradient_step", "simplify", "path_precision", "max_colors", "optimize", "threshold", "fill_color",
            )},
            "svg": {"fills": ["#123456"]},
            "fidelity": {"silhouette_iou": 1.0, "rgb_rmse": 0.0},
            "previews": [{"target_box": box, "file": f"previews/scale-{box}.png", "size": [box, box // 2]}
                         for box in (4, 10)],
        }
        report = (self.dest / "trace.json").read_text(encoding="utf-8")
        self.assertEqual(json.loads(report), expected)
        self.assertEqual(report, json.dumps(json.loads(report), indent=2, allow_nan=False) + "\n")

    def test_external_failure_checks_status_and_missing_output_and_limits_message(self):
        err = "x" * 401
        with (mock.patch.object(trace_run, "find_vtracer", return_value="trace-bin"),
              mock.patch.object(vectorise, "vtracer_version", return_value="test"),
              mock.patch.object(trace_run.subprocess, "run") as command):
            for status, write_svg, stderr, stdout in [(0, False, "", f" {err} "), (3, True, f" {err} ", "ignored")]:
                with self.subTest(status=status):
                    if write_svg:
                        (self.dest / "vector.svg").touch()
                    command.return_value = mock.Mock(returncode=status, stderr=stderr, stdout=stdout)
                    with self.assertRaises(RuntimeError) as raised:
                        trace_run.run(self.step, self.dest, self.resolver, None)
                    self.assertEqual(str(raised.exception), "vtracer failed: " + "x" * 400)

    def test_polygon_requires_contours_and_contours_use_native_raster_for_metrics(self):
        from capabilities.trace import contours

        self.src = self.dest / "shape.JSON"
        self.resolver.return_value = self.src
        self.step.update(mode="spline", preview_sizes=[4])
        with self.assertRaisesRegex(ValueError, "^polygon input requires contours$"):
            trace_run.run(self.step, self.dest, self.resolver, None)
        self.step["contours"] = {"fixture": True}
        self.dest = self.dest / "new" / "trace"
        pixels = np.asarray(self.source)

        def build(step, src, dest, tmp, raster):
            self.assertEqual((step, src, dest, tmp.parent), (self.step, self.src, self.dest, self.dest))
            self.assertIs(raster(dest / "vector.svg", dest / "contour.png", 10, 5), pixels)
            return self.source, {"paths": 3}

        with (mock.patch.object(contours, "build", side_effect=build),
              mock.patch.object(vectorise, "rasterise_svg", return_value=pixels) as raster,
              mock.patch.object(vectorise, "normalize_svg", return_value={}),
              mock.patch.object(vectorise, "build_preview_sheet", return_value=self.source)):
            result = trace_run.run(self.step, self.dest, self.resolver, None)
        self.assertEqual(raster.call_args_list, [
            mock.call(result, 10, 5, out_png=self.dest / "contour.png"),
            mock.call(result, 4, 2, out_png=self.dest / "previews/scale-4.png", crisp_edges=False),
            mock.call(result, 10, 5, crisp_edges=False),
        ])
        report = json.loads((self.dest / "trace.json").read_text(encoding="utf-8"))
        self.assertEqual(report["tool"], {"name": "manifold3d", "version": "3.2.1"})
        self.assertEqual(report["contours"], {"paths": 3})
        self.assertEqual(report["source"], {
            "file": "shape.JSON", "size": {"w": 10, "h": 5}, "mode": "silhouette", "has_transparency": True,
        })

    def test_report_rejects_nonfinite_svg_metrics(self):

        self.step["contours"] = {}
        self.step["preview_sizes"] = [10]
        with (mock.patch("capabilities.trace.contours.build", return_value=(self.source, {})),
              mock.patch.object(vectorise, "normalize_svg", return_value={"score": float("nan")}),
              mock.patch.object(vectorise, "rasterise_svg", return_value=np.asarray(self.source)),
              mock.patch.object(vectorise, "build_preview_sheet", return_value=self.source),
              self.assertRaisesRegex(ValueError, "Out of range float values")):
            trace_run.run(self.step, self.dest, self.resolver, None)
