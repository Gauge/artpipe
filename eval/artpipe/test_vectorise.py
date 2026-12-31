"""Fast deterministic unit and 5-case harness tests for the vectorise building block (block 10)."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import types
import unittest
from unittest import mock
from xml.etree import ElementTree as ET

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools/artpipe") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools/artpipe"))
if str(ROOT / "eval/artpipe") not in sys.path:
    sys.path.insert(0, str(ROOT / "eval/artpipe"))

import block_needs
from blocks import harness
from capabilities.fracture import run as fracture
import execution
import main
import recolour
from runs import Run
import fake_resvg
import vectorise

VECTORISE_LOAD_RESVG = vectorise.load_resvg


def _find_vtracer() -> str | None:
    """Reuse the production lookup: tracing needs the binary, discovery must not be reimplemented here."""
    try:
        return vectorise.find_vtracer()
    except FileNotFoundError:
        return None


VTRACER_BIN = _find_vtracer()


def _make_wbg_aa_badge(path: Path, size: tuple[int, int] = (96, 96)) -> None:
    """4x supersampled White circle on Black hex with a separate Grey bar (AA fringe trap)."""
    w, h = size
    W, H = w * 4, h * 4
    big = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(big)
    d.rounded_rectangle([int(W * 0.06), int(H * 0.06), int(W * 0.94), int(H * 0.94)], radius=int(W * 0.10), fill=(14, 16, 22, 255))
    d.ellipse([int(W * 0.24), int(H * 0.24), int(W * 0.76), int(H * 0.76)], fill=(246, 248, 250, 255))
    d.ellipse([int(W * 0.39), int(H * 0.39), int(W * 0.61), int(H * 0.61)], fill=(14, 16, 22, 255))
    d.rectangle([int(W * 0.10), int(H * 0.14), int(W * 0.19), int(H * 0.86)], fill=(128, 130, 134, 255))
    big.resize(size, Image.Resampling.BILINEAR).save(path)


class VectoriseBlockTests(unittest.TestCase):
    def setUp(self):
        scratch = ROOT / "data/artpipe/tmp"
        scratch.mkdir(exist_ok=True, parents=True)
        temp = tempfile.TemporaryDirectory(dir=scratch)
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.enterContext(mock.patch.object(vectorise, "load_resvg", lambda: fake_resvg))

    def test_svg_safety_rejects_xxe_scripts_and_external_uris(self):
        bad_docs = [
            '<!DOCTYPE svg [<!ENTITY xxe "boom">]><svg xmlns="http://www.w3.org/2000/svg"/>',
            '<svg xmlns="http://www.w3.org/2000/svg"><script>alert(1)</script></svg>',
            '<svg xmlns="http://www.w3.org/2000/svg"><foreignObject width="10" height="10"/></svg>',
            '<svg xmlns="http://www.w3.org/2000/svg" onload="evil()"><rect width="4" height="4"/></svg>',
            '<svg xmlns="http://www.w3.org/2000/svg"><image href="https://example.com/a.png" width="8" height="8"/></svg>',
            '<svg xmlns="http://www.w3.org/2000/svg"><rect width="8" height="8" fill="url(http://example.com/x#p)"/></svg>',
        ]
        for doc in bad_docs:
            with self.assertRaises(ValueError):
                vectorise.rasterise_svg(doc, 16, 16)

    def test_option_validation_rejects_invalid_combinations(self):
        with self.assertRaisesRegex(ValueError, "colors or palette"):
            main.validate({"goal": "vectorise", "input": "a.png", "mode": "layered", "colors": 4, "palette": ["#112233", "#445566"]})
        with self.assertRaisesRegex(ValueError, "fill_color"):
            main.validate({"goal": "vectorise", "input": "a.png", "mode": "layered", "fill_color": "#112233"})
        with self.assertRaisesRegex(ValueError, "contours"):
            main.validate({"goal": "vectorise", "input": "poly.json", "mode": "silhouette"})
        with self.assertRaisesRegex(ValueError, "preview_sizes"):
            main.validate({"goal": "vectorise", "input": "a.png", "preview_sizes": [4]})

    @unittest.skipUnless(VTRACER_BIN, "requires the vtracer binary in packages/vtracer/vtracer or on PATH")
    def test_three_modes_knobs_formats_and_gradient_facts(self):
        badge = self.base / "badge.png"
        _make_wbg_aa_badge(badge)

        # 1. Layered mode: exact 3 colours, 0 shared-edge gaps > 1 px, enclosed hole kept, previews rendered
        d_lay = self.base / "out_layered"
        meta_lay = vectorise.vectorise_image(
            badge,
            d_lay,
            mode="layered",
            colors=3,
            layering="stacked",
            preview_sizes=[32, 64],
            write_previews=True,
        )
        self.assertEqual(meta_lay["schema"], "artpipe.vector.v1")
        self.assertEqual(meta_lay["svg"]["color_count"], 3)
        self.assertEqual(meta_lay["metrics"]["gaps_over_1px"], 0)
        self.assertGreaterEqual(meta_lay["metrics"]["mean_color_iou"], 0.95)
        self.assertEqual(meta_lay["metrics"]["lost_counters"], 0)
        self.assertEqual(meta_lay["input_facts"]["gradient_status"], "none")
        self.assertTrue((d_lay / "out.svg").is_file())
        self.assertTrue((d_lay / "preview.png").is_file())
        self.assertTrue((d_lay / "previews/scale-32.png").is_file())

        # Corner threshold 180 treats every anchor above the corner spacing as sharp: more straight runs than the default
        d_poly = self.base / "out_corner180"
        meta_poly = vectorise.vectorise_image(
            badge,
            d_poly,
            mode="layered",
            colors=3,
            corner_threshold=180.0,
            write_previews=False,
        )
        self.assertGreater(meta_poly["svg"]["segment_counts"]["line"], meta_lay["svg"]["segment_counts"]["line"])
        self.assertGreater(meta_poly["svg"]["segment_counts"]["line"], 4)

        # 2. Silhouette mode on 16-bit PNG + Manifold contours offset
        arr8, _ = vectorise.load_rgba(badge)
        p16 = self.base / "badge16.png"
        cv2.imwrite(str(p16), (arr8.astype(np.uint16) * 257)[..., [2, 1, 0, 3]])
        d_sil = self.base / "out_sil"
        meta_sil = vectorise.vectorise_image(
            p16,
            d_sil,
            mode="silhouette",
            fill_color="#123456",
            contours={"offset_px": 1.0, "fill_rule": "evenodd"},
            write_previews=False,
        )
        self.assertEqual(meta_sil["svg"]["fills"], ["#123456"])
        self.assertTrue((d_sil / "contours.json").is_file())

        # 3. Lineart mode with adaptive threshold on uneven paper lighting + mode-P sprite test
        H, W = 96, 96
        yy, xx = np.linspace(0, 1, H)[:, None], np.linspace(0, 1, W)[None, :]
        paper = 245.0 - 75.0 * (0.5 * xx + 0.5 * yy)
        ink = np.zeros((H, W), dtype=bool)
        ink[20:76, 20:23] = True
        ink[20:76, 73:76] = True
        ink[20:23, 20:76] = True
        ink[73:76, 20:76] = True
        ink[42:54, 42:54] = True
        ink[45:51, 45:51] = False  # enclosed hole!
        luma = np.where(ink, 24.0, paper)
        p_line = self.base / "uneven_line.png"
        Image.fromarray(np.repeat(np.clip(np.rint(luma), 0, 255).astype(np.uint8)[..., None], 3, axis=-1), mode="RGB").save(p_line)
        d_line = self.base / "out_line"
        meta_line = vectorise.vectorise_image(p_line, d_line, mode="lineart", adaptive=True, write_previews=False)
        self.assertGreaterEqual(meta_line["metrics"]["mean_color_iou"], 0.90)
        self.assertEqual(meta_line["metrics"]["lost_counters"], 0)

        # Mode-P indexed pixel sprite
        spr = np.zeros((24, 24, 4), dtype=np.uint8)
        spr[4:20, 4:20] = (220, 60, 50, 255)
        spr[8:12, 8:16] = (250, 220, 70, 255)
        p_idx = self.base / "sprite_p.png"
        recolour.export_indexed_png(p_idx, spr)
        meta_pix = vectorise.vectorise_image(p_idx, self.base / "out_pix", mode="layered", colors=2, curve_mode="pixel", write_previews=False)
        self.assertEqual(meta_pix["metrics"]["mean_color_iou"], 1.0)

        # 4. Smooth continuous gradient reports 'banded' in layered and 'unsupported' in silhouette
        ch_r, ch_g, ch_b = np.broadcast_arrays(240.0 * xx, 120.0 * yy + 40.0, 240.0 * (1.0 - xx))
        grad_rgb = np.clip(np.rint(np.stack([ch_r, ch_g, ch_b], axis=-1)), 0, 255).astype(np.uint8)
        p_grad = self.base / "grad.png"
        Image.fromarray(grad_rgb, mode="RGB").save(p_grad)
        m_gb = vectorise.vectorise_image(p_grad, self.base / "out_gb", mode="layered", colors=5, write_previews=False)
        self.assertTrue(m_gb["input_facts"]["has_gradients"])
        self.assertEqual(m_gb["input_facts"]["gradient_status"], "banded")
        m_gu = vectorise.vectorise_image(p_grad, self.base / "out_gu", mode="silhouette", write_previews=False)
        self.assertEqual(m_gu["input_facts"]["gradient_status"], "unsupported")

    @unittest.skipUnless(VTRACER_BIN, "requires the vtracer binary in packages/vtracer/vtracer or on PATH")
    def test_capability_pipeline_and_max_nodes_gate(self):
        tree = self.base / "checkout"
        home = self.base / "runtime"
        tree.mkdir()
        home.mkdir()
        _make_wbg_aa_badge(tree / "icon.png", size=(64, 64))

        with (
            mock.patch.object(main, "ROOT", tree),
            mock.patch.object(main, "OUT", home / "output/artpipe"),
            mock.patch.object(main, "locks", return_value=[]),
            mock.patch.object(execution, "_backend", return_value={"test": 1}),
            mock.patch.object(execution, "fingerprint", return_value={"code": "1"}),
            mock.patch.object(block_needs, "commands", return_value=[]),  # the rasteriser is a stand-in
            contextlib.redirect_stderr(io.StringIO()),
        ):
            res = main.run({"goal": "vectorise", "input": "icon.png", "mode": "layered", "colors": 3, "preview_sizes": [32, 64], "seed": 7})
            run_ok = Run(tree, res["manifest"], home)
            self.assertTrue(run_ok.summary()["ok"])
            self.assertTrue(run_ok.verified("asset").name == "out.svg")
            self.assertTrue(run_ok.verified("asset", "vector.json").is_file())
            self.assertTrue(run_ok.verified("asset", "preview.png").is_file())

            with self.assertRaisesRegex(RuntimeError, "node_count"):
                main.run({"goal": "vectorise", "input": "icon.png", "mode": "layered", "colors": 3, "preview_sizes": [32], "max_nodes": 3, "seed": 8}, cache=False)

    def test_five_case_bench_subset(self):
        val_root = harness.validation_root()
        if not (val_root / "chars/manifest.json").is_file():
            self.skipTest("shared validation corpus not mounted")
        summary = harness.run("vectorise", out=self.base / "bench5", root=val_root, limit=5, fresh=True, jobs=1)
        self.assertEqual(summary["overall"]["n"], 5)
        self.assertEqual(summary["overall"]["pass"], 5)
        self.assertEqual(summary["errors"], [])

    def test_first_run_builds_the_corpus_then_loads_it_with_the_running_harness(self):
        """A machine without the frozen corpus builds it inside the bench; the load must not need a `blocks` package."""
        sys.path.insert(0, str(ROOT / "eval/artpipe/blocks"))   # where `python harness.py` and `art-dev bench` put it
        self.addCleanup(sys.path.remove, str(ROOT / "eval/artpipe/blocks"))
        suite = harness.load_suite("vectorise")
        with tempfile.TemporaryDirectory() as tmp:
            def build(root, force=False):
                folder = Path(root) / suite.SET
                folder.mkdir()
                (folder / "manifest.json").write_text(json.dumps({"schema": "artpipe.block_cases/1", "set": suite.SET, "cases": []}))
            with mock.patch.object(suite.build_corpus, "build_vectorise_corpus", build), \
                    mock.patch.dict(sys.modules, {"blocks": None}):   # an `import blocks` raises, as in the bench
                self.assertEqual(suite.items([], {"root": tmp, "cases": {}}), [])


CUBIC_FIT = [[[0., 0.], [0., 4.000310336], [8., 4.000310336], [8., 0.]]]


class SilhouetteTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mock.patch.object(vectorise, "load_resvg", lambda: fake_resvg))
        self.enterContext(mock.patch.object(vectorise, "vtracer_version", return_value="pinned"))

    def test_a_thing_in_a_picture_without_transparency_is_said_to_miss_parts(self):
        from capabilities.vectorise import run

        def notes(draw, **step):
            with tempfile.TemporaryDirectory() as folder:
                draw.save(Path(folder) / "a.png")
                vectorise.vectorise_image(Path(folder) / "a.png", folder, mode="silhouette", curve_mode="pixel", preview_sizes=[32], write_previews=False,
                                          vtracer_bin="fixture-vtracer", **step)
                return run.warnings(step, folder)
        bird = Image.new("RGB", (160, 120), (80, 130, 170))
        ImageDraw.Draw(bird).ellipse((40, 20, 120, 100), fill=(20, 20, 24))
        ImageDraw.Draw(bird).ellipse((70, 40, 110, 95), fill=(245, 245, 240))
        self.assertIn("is dark in it. Bright parts", notes(bird)[0])
        self.assertIn("is bright in it. Dark parts", notes(bird, input_source="luma_inv")[0])
        cut = bird.convert("RGBA")
        mask = Image.new("L", bird.size, 0)
        ImageDraw.Draw(mask).ellipse((40, 20, 120, 100), fill=255)
        cut.putalpha(mask)
        self.assertEqual(notes(cut), [])
        stamp = Image.new("L", (640, 480), 250)
        ImageDraw.Draw(stamp).ellipse((160, 80, 480, 400), fill=12)
        self.assertEqual(notes(stamp.resize((161, 121), Image.Resampling.LANCZOS)), [])

    def test_labels_of_the_preview_have_room(self):
        import compose

        tall = np.full((256, 90, 4), 200, np.uint8)
        with mock.patch.object(ImageDraw.ImageDraw, "text", autospec=True, side_effect=ImageDraw.ImageDraw.text) as drawn, \
                mock.patch.object(compose, "compose_layers", side_effect=compose.compose_layers):
            vectorise.build_preview_sheet(tall, [{"box": box, "rgba": tall[::256 // box, ::256 // box]} for box in (64, 128, 256)])
        rows = {}
        for call in drawn.call_args_list:
            (x, y), text, font = call.args[1], call.args[2], call.kwargs["font"]
            rows.setdefault(y, []).append((x, x + font.getlength(text)))
        self.assertEqual(len(rows), 2)
        for row in rows.values():
            for (_, end), (start, _) in zip(sorted(row), sorted(row)[1:]):
                self.assertGreater(start, end + 4)


class VectoriseGeometryTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.enterContext(mock.patch.object(vectorise, "load_resvg", return_value=fake_resvg))

    def svg(self, body, size=(24, 20)):
        w, h = size
        return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}">{body}</svg>'

    def test_the_bench_sees_a_flat_colour_that_no_swatch_shows(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("vectorise_suite", ROOT / "eval/artpipe/blocks/vectorise/suite.py")
        suite = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(suite)
        with tempfile.TemporaryDirectory() as tmp:
            picture = np.zeros((40, 40, 4), np.uint8)
            picture[:, :20] = 200, 40, 40, 255
            picture[:, 20:] = 40, 40, 200, 255
            Image.fromarray(picture).save(Path(tmp) / "p.png")
            case = {"image": str(Path(tmp) / "p.png"), "props": {"truth_palette": ["#c82828", "#2828c8", "#28c828"]}}
            self.assertEqual(suite.lost_colors(case, ["#c82828", "#2a2ac6"]), 0)      # the third is in no pixel
            self.assertEqual(suite.lost_colors(case, ["#c82828"]), 1)

    def test_without_a_count_a_picture_gets_the_colours_it_needs(self):
        few = np.repeat(np.array([[20, 20, 20], [250, 250, 250], [200, 40, 40]], np.uint8), 4000, axis=0)
        self.assertLessEqual(len(vectorise.needed_palette(few)), 8)
        steps = np.array([0, 85, 170, 255])
        many = np.array([(r, g, b) for r in steps for g in steps[::3] for b in steps[::3]], np.uint8)       # 16 far apart
        found = vectorise.needed_palette(np.repeat(many, 800, axis=0))
        self.assertTrue(8 < len(found) <= 16)
        import recolour
        there, here = (recolour._to_space(c, "oklab") for c in (many, found))
        self.assertLess(np.linalg.norm(there[:, None] - here[None], axis=-1).min(1).max(), vectorise.OFF_COLOR)

    def test_validate_coordinate_and_raster_limits(self):
        self.assertIsNone(vectorise.validate_options({"smoothing": 0, "threshold": 1, "subpixel": 4, "max_nodes": 1}))
        self.assertIsNone(vectorise.validate_contours_config({"dpi": 300, "offset_mm": .2, "stroke_px": 0}))
        for key, invalid in (("smoothing", -1), ("adaptive_window", 2), ("subpixel", 5), ("max_nodes", 0),
                             ("max_paths", 1.2), ("preview_sizes", [5]), ("palette", ["red"]), ("fill_color", "blueberry")):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                vectorise.validate_options({key: invalid})
        for cfg, msg in (({"offset_mm": .2}, "offset_mm requires dpi"), ({"stroke_px": -1}, "stroke_px must be nonnegative"),
                         ({"dpi": 0}, "dpi positive")):
            with self.subTest(cfg=cfg), self.assertRaisesRegex(ValueError, msg):
                vectorise.validate_contours_config(cfg)
        with self.assertRaisesRegex(ValueError, "fill_color must be a #RRGGBB"):
            vectorise.validate_options({"mode": "silhouette", "fill_color": "blue"})
        self.assertEqual(vectorise.TRACE_SOURCE, "spline")

    def test_path_rescaling_preserves_arc_angles_flags_and_relative_endpoints(self):
        path = "M2,4 6,4 h2 v4 c1,0 1,2 2,2 s3,1 4,2 q2,0 2,3 t3,1 a2,3 45 0,1 2,5 z"
        self.assertEqual(vectorise.rescale_path_d(path, .5), "M1,2 3,2 h1 v2 c0.5,0 0.5,1 1,1 "
                         "s1.5,0.5 2,1 q1,0 1,1.5 t1.5,0.5 a1,1.5 45 0,1 1,2.5 Z")
        sp, = vectorise._path_to_subpaths_abs(path)
        self.assertEqual(sp, {"start": (2., 4.), "closed": True, "segments": [
            ("L", (2., 4.), (6., 4.), None, None), ("L", (6., 4.), (8., 4.), None, None),
            ("L", (8., 4.), (8., 8.), None, None), ("C", (8., 8.), (10., 10.), (9., 8.), (9., 10.)),
            ("C", (10., 10.), (14., 12.), (11., 10.), (13., 11.)),
            ("Q", (14., 12.), (16., 15.), (16., 12.), None),
            ("Q", (16., 15.), (19., 16.), (16., 18.), None),
            ("A", (19., 16.), (21., 21.), (2., 3., 45., 0., 1.), None),
            ("L", (21., 21.), (2., 4.), None, None),
        ]})
        self.assertEqual(vectorise._path_to_subpaths_abs("L2,0")[0]["start"], (0., 0.))
        self.assertFalse(vectorise._path_to_subpaths_abs("m2,2 1,0")[0]["closed"])
        self.assertEqual(len(vectorise._path_to_subpaths_abs("M0,0 L.2,0 Z")[0]["segments"]), 2)

    def test_smooth_absolute_and_relative_curves_preserve_control_points(self):
        implicit, = vectorise._path_to_subpaths_abs("L3,2")
        self.assertFalse(implicit["closed"])
        first, second = vectorise._path_to_subpaths_abs(
            "M8,3 C9,2 11,4 12,6 S14,10 18,12 M10,12 s3,5 8,2"
        )
        self.assertEqual(first["segments"][-1], ("C", (12., 6.), (18., 12.), (13., 8.), (14., 10.)))
        self.assertEqual(second["segments"], [("C", (10., 12.), (18., 14.), (10., 12.), (13., 17.))])

    def test_cubic_and_quadratic_flattening_preserves_anchors_and_closure(self):
        path = "M0,0 C0,4 8,4 8,0 Q10,-4 12,0 L12,0 Z"
        sp, = vectorise._path_to_subpaths_abs(path)
        points, anchors = vectorise._flatten_subpath(sp, per_curve=2)
        np.testing.assert_array_equal(points, [[0, 0], [4, 3], [8, 0], [10, -2], [12, 0]])
        np.testing.assert_array_equal(anchors, [True, False, True, False, True])
        controls = np.array([[0., 0.], [0., 4.], [8., 4.], [8., 0.]])
        np.testing.assert_allclose(vectorise._bezier(controls, np.array([.25, .5, .75])),
                                   [[1.25, 2.25], [4, 3], [6.75, 2.25]])

    def test_cubic_fit_respects_tangents_and_splits_irregular_runs(self):
        left = np.array([0., 1.])
        right = np.array([0., 1.])
        endpoints = np.array([[0., 0.], [9., 0.]])
        np.testing.assert_array_equal(vectorise._fit_cubic(endpoints, left, right, .01),
                                      [[[0., 0.], [0., 3.], [9., 3.], [9., 0.]]])
        smooth = np.array([[0, 0], [1.25, 2.25], [4, 3], [6.75, 2.25], [8, 0]], float)
        fit = vectorise._fit_cubic(smooth, left, right, .25)
        np.testing.assert_allclose(fit, CUBIC_FIT, atol=1e-6)
        rough = np.array([[0, 0], [1, 4], [3, 3], [4, 8], [6, 2], [8, 0]], float)
        pieces = vectorise._fit_cubic(rough, left, right, .04)
        self.assertEqual(len(pieces), 5)
        np.testing.assert_array_equal([p[3] for p in pieces], rough[1:])

    def test_fit_and_inspect_preserve_shapes_rings_and_segments(self):
        compound = "M1,1 L19,1 L19,15 L1,15 Z M5,5 L5,9 L10,9 L10,5 Z"
        curves = "M22,1 Q25,2 22,6 C21,7 22,10 23,11 A3,4 0 1 0 22,1 Z"
        svg = self.svg(f'<g><path fill="#a050b0" d="{compound}"/><path fill="#335577" d="{curves}"/></g>')
        facts = vectorise.inspect_svg(svg)
        self.assertEqual({key: facts[key] for key in ("path_count", "subpath_count", "hole_subpath_count",
                                                      "closed_subpath_count", "node_count", "segment_counts")},
                         dict(path_count=2, subpath_count=3, hole_subpath_count=1, closed_subpath_count=3,
                              node_count=11, segment_counts={"line": 8, "quad": 1, "cubic": 1, "arc": 1}))
        self.assertEqual(facts["colors_in_order"], [
            {"color": "#a050b0", "path_count": 1, "subpath_count": 2, "node_count": 8},
            {"color": "#335577", "path_count": 1, "subpath_count": 1, "node_count": 3},
        ])
        self.assertEqual(vectorise.fit_path_d(compound, .35), "M1,1 L19,1 L19,15 L1,15 Z M5,5 L5,9 L10,9 L10,5 Z")
        self.assertEqual(vectorise.fit_path_d("M0,0 L4,0", .35), "M0,0 L4,0")
        self.assertEqual(vectorise.needed_nodes(svg, .35, "polygon"), 13)
        self.assertEqual(vectorise.inspect_svg(self.svg('<path d="M3,4"/>'))["node_count"], 1)

    def test_curve_anchors_preserve_sharp_snap_and_closed_fit_controls(self):
        points = np.array([[0, 1], [1, 3], [2, 7], [4, 6], [7, 2], [3, 3]], float)
        smooth = vectorise.fit_points(points, closed=True, tolerance=.3, reach=100.)
        self.assertEqual([seg[0] for seg in smooth], ["C", "C", "C", "C"])
        np.testing.assert_allclose(smooth[0][1], [1.706998, 2.137999], atol=1e-5)
        offsets = np.array([[0., 0.], [-.2, -.1], [.1, .3], [.3, 0.]])
        snaps = [point + offsets for point in points]
        snapped = vectorise.fit_points(points, closed=True, tolerance=.3, reach=1.5, snap=snaps)
        np.testing.assert_allclose([seg[-1] for seg in snapped], [[2.1, 7.3], [7.3, 2], [3.1, 3.3], [-.2, .9]])
        oval = "M0,6 C0,-2 12,-2 12,6 C12,14 0,14 0,6 Z"
        self.assertEqual(vectorise.fit_path_d(oval, .1), oval)

    def test_curve_angles_keep_closest_cusp_and_open_endpoints(self):
        loop = np.array([[4, 8], [8, 7], [7, 8], [2, 5], [5, 0], [2, 6]])
        closed = vectorise.fit_points(loop, closed=True, tolerance=.3, reach=1.5)
        self.assertEqual([seg[0] for seg in closed], ["C", "L", "L", "L", "L"])
        np.testing.assert_allclose([seg[-1] for seg in closed], loop[[2, 3, 4, 5, 0]])
        stroke = np.array([[8, 7], [3, 8], [4, 6], [2, 2], [8, 7], [2, 5], [5, 2], [0, 6], [4, 2], [3, 3]])
        opened = vectorise.fit_points(stroke, closed=False, tolerance=.3, reach=1.5)
        self.assertEqual([seg[0] for seg in opened], ["L"] * 8)
        np.testing.assert_array_equal([seg[-1] for seg in opened], stroke[[1, 2, 3, 4, 5, 6, 7, 9]])

    def test_curve_splitting_handles_long_jagged_outline(self):
        points = np.random.default_rng(3).integers(0, 80, (85, 2))
        segments = vectorise._fit_cubic(points, np.array([1., 0.]), np.array([-1., 0.]), .001)
        self.assertEqual(len(segments), 74)
        np.testing.assert_array_equal(segments[0][0], [64, 6])
        np.testing.assert_array_equal(segments[-1][-1], [45, 77])
        np.testing.assert_array_equal([c[-1] for c in segments[:-1]], [c[0] for c in segments[1:]])

    def test_rasterization_infers_missing_viewbox_and_uses_requested_size(self):
        target = self.root / "shape.png"
        markup = '<svg width="8" height="4"><path d="M0,0 L4,0 L4,4 L0,4 Z" fill="#112233"/></svg>'
        raster = vectorise.rasterise_svg(markup, 16, 8, out_png=target, crisp_edges=True)
        expected = np.zeros((8, 16, 4), np.uint8)
        expected[:, :8] = (17, 34, 51, 255)
        np.testing.assert_array_equal(raster, expected)
        with Image.open(target) as png:
            np.testing.assert_array_equal(png, expected)
        implicit = '<svg><path d="M0,0 L2,0 L2,2 L0,2 Z" fill="#112233"/></svg>'
        actual = vectorise.rasterise_svg(implicit, 8, 5)
        expected = np.zeros((5, 8, 4), np.uint8)
        expected[:2, :2] = (17, 34, 51, 255)
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(vectorise.rasterizer_info()["name"], "resvg-py")
        with mock.patch.object(vectorise, "load_resvg", return_value=None):
            with self.assertRaisesRegex(FileNotFoundError, "No SVG rasteriser"):
                vectorise.rasterizer_info()
        with self.assertRaisesRegex(ValueError, "invalid target raster size"):
            vectorise.rasterise_svg(markup, 0, 1)

    def test_rgba_loading_preserves_gray_alpha_and_16_bit_scaling(self):
        cases = (
            (Image.fromarray(np.array([[0, 32768, 65535]], np.uint16)), "L", 16,
             [[[0, 0, 0, 255], [128, 128, 128, 255], [255, 255, 255, 255]]]),
            (Image.fromarray(np.array([[[200, 1], [210, 0]]], np.uint8)), "LA", 8,
             [[[200, 200, 200, 1], [0, 0, 0, 0]]]),
            (Image.new("RGBA", (1, 1), (3, 4, 5, 0)), "RGBA", 8, [[[0, 0, 0, 0]]]),
            (Image.new("RGBA", (1, 1), (7, 12, 1, 250)), "RGBA", 8, [[[7, 12, 1, 250]]]),
        )
        for image, mode, bits, expected in cases:
            with self.subTest(mode=mode, bits=bits):
                target = self.root / "image.png"
                image.save(target)
                raster, meta = vectorise.load_rgba(target)
                np.testing.assert_array_equal(raster, expected)
                self.assertEqual((meta["mode"], meta["bits"], meta["has_transparency"]), (mode, bits, expected[0][0][3] < 250))

    def test_cv2_16bit_bgr_and_bgra_preserve_colour_and_zero_hidden_rgb(self):
        cases = (
            (np.array([[[65535, 32768, 257]]], np.uint16), [[[1, 128, 255, 255]]], False),
            (np.array([[[65535, 32768, 257, 514], [12, 13, 14, 0]]], np.uint16),
             [[[1, 128, 255, 2], [0, 0, 0, 0]]], True),
        )
        for bgr, expected, transparent in cases:
            with self.subTest(transparent=transparent):
                target = self.root / "16bit.png"
                self.assertTrue(cv2.imwrite(str(target), bgr))
                raster, meta = vectorise.load_rgba(target)
                np.testing.assert_array_equal(raster, expected)
                self.assertEqual((meta["bits"], meta["has_transparency"]), (16, transparent))

    def test_measures_gradient_swatch_adjacency_and_thin_alpha(self):
        colors = np.arange(72, dtype=np.uint8).reshape(8, 9)
        raster = np.full((8, 9, 4), 255, np.uint8)
        raster[..., :3] = colors[..., None]
        self.assertEqual(vectorise.measure_input_facts(raster, mode="silhouette"), {
            "size": {"w": 9, "h": 8}, "foreground_pixels": 72, "unique_colors": 72,
            "flat_adjacency_share": 0., "gradient_ratio": 1., "has_gradients": True, "gradient_status": "unsupported",
            "soft_alpha_share": 0., "thin_stroke_share": 0., "typical_width_px": 9.,
        })
        region = np.zeros((8, 9), dtype=bool)
        region[2, 1:7] = True
        raster[2, 2, 3] = 1
        facts = vectorise.measure_input_facts(raster, region=region)
        self.assertEqual((facts["gradient_status"], facts["soft_alpha_share"], facts["thin_stroke_share"],
                          facts["typical_width_px"]), ("none", .0139, 1., 2.))
        self.assertEqual(vectorise.default_smoothing(facts), .16)
        self.assertEqual(vectorise.default_smoothing({"typical_width_px": 2.3467}), .188)
        self.assertEqual(vectorise.measure_input_facts(raster, region=np.zeros_like(region))["gradient_status"], "none")

    def test_coverage_thresholds_alpha_dark_ink_and_inverted_luma(self):
        raster = np.array([[[0, 0, 0, 255], [0, 0, 0, 128], [255, 255, 255, 0],
                            [128, 128, 128, 255], [255, 255, 255, 255]]], np.uint8)
        for source, coverage, mask, fill in (
            ("alpha", [[255, 128, 0, 255, 255]], [[1, 1, 0, 1, 1]], "#404040"),
            ("luma", [[255, 128, 0, 128, 0]], [[1, 1, 0, 1, 0]], "#000000"),
            ("luma_inv", [[0, 0, 0, 128, 255]], [[0, 0, 0, 1, 1]], "#bfbfbf"),
        ):
            with self.subTest(source=source):
                selected, actual, hexcode, facts = vectorise.extract_coverage_and_mask(
                    raster, mode="silhouette", input_source=source, paper=(0, 0, 0) if source == "luma_inv" else (255, 255, 255),
                    threshold=128, min_area=1)
                np.testing.assert_array_equal(actual, coverage)
                np.testing.assert_array_equal(selected, mask)
                self.assertEqual(hexcode, fill)
                if source != "alpha":
                    self.assertIn("paper_luma_range", facts)
        with self.assertRaisesRegex(ValueError, "produced an empty foreground at threshold=128"):
            vectorise.extract_coverage_and_mask(np.zeros_like(raster), mode="silhouette")

    def test_lineart_auto_selects_luma_for_white_paper_and_colored_ink(self):
        pixels = np.array([[[255, 255, 255, 255], [235, 245, 255, 255], [200, 0, 0, 255],
                            [0, 0, 0, 0], [0, 0, 0, 255], [65, 65, 65, 160]]], np.uint8)
        mask, coverage, _, _ = vectorise.extract_coverage_and_mask(pixels, mode="lineart", min_area=1)
        np.testing.assert_array_equal(mask, [[False, False, True, False, True, False]])
        np.testing.assert_array_equal(coverage, [[0, 12, 196, 0, 255, 119]])
        pixels[0, :2, :3] = [170, 190, 140]
        mask, coverage, _, _ = vectorise.extract_coverage_and_mask(pixels, mode="lineart", min_area=1)
        np.testing.assert_array_equal(mask, [[True, True, True, False, True, True]])
        np.testing.assert_array_equal(coverage, pixels[..., 3])
        blue = np.array([[[255, 255, 255, 0], [100, 200, 1, 120], [0, 0, 0, 255], [19, 82, 1, 240]]], np.uint8)
        _, coverage, _, info = vectorise.extract_coverage_and_mask(blue, mode="lineart", input_source="luma", min_area=1)
        np.testing.assert_array_equal(coverage, [[0, 44, 255, 187]])
        self.assertEqual(info["paper_luma"], 247.4)

    def test_speckle_cleanup_preserves_each_color_optionally_and_respects_diagonals(self):
        raster = np.array([[0, 0, -1, 2, -1], [-1, 1, 1, -1, -1], [0, 1, -1, 2, -1],
                           [0, -1, -1, -1, 2]])
        fg = raster >= 0
        copy = vectorise.clean_speckles_8conn(raster, fg, 1)
        self.assertIsNot(copy, raster)
        np.testing.assert_array_equal(copy, raster)
        strict = vectorise.clean_speckles_8conn(raster, fg, 2)
        np.testing.assert_array_equal(strict, [[0, 0, -1, 1, -1], [-1, 1, 1, -1, -1],
                                               [0, 1, -1, 2, -1], [0, -1, -1, -1, 2]])
        keep = vectorise.clean_speckles_8conn(raster, fg, 3)
        drop = vectorise.clean_speckles_8conn(raster, fg, 3, preserve_each_color=False)
        np.testing.assert_array_equal(keep, [[0, 0, -1, 1, -1], [-1, 1, 1, -1, -1], [1, 1, -1, 2, -1],
                                             [1, -1, -1, -1, 2]])
        np.testing.assert_array_equal(drop, [[1, 1, -1, 1, -1], [-1, 1, 1, -1, -1], [1, 1, -1, 1, -1],
                                             [1, -1, -1, -1, 1]])

    def test_fixed_vtracer_palette_and_preview_artifacts(self):
        src = self.root / "source.png"
        bitmap = np.zeros((16, 20, 4), np.uint8)
        bitmap[2:14, 2:10] = (200, 20, 30, 255)
        bitmap[2:14, 10:18] = (30, 200, 20, 255)
        Image.fromarray(bitmap).save(src)
        for mode, color, previews in (("layered", None, False), ("silhouette", "#123456", True)):
            folder = self.root / mode
            with self.subTest(mode=mode), mock.patch.object(vectorise, "vtracer_version", return_value="pinned"):
                meta = vectorise.vectorise_image(src, folder, mode=mode, colors=2 if color is None else None,
                                                 curve_mode="pixel", fill_color=color, write_previews=previews,
                                                 preview_sizes=[10], vtracer_bin="fixture-vtracer", min_area=1)
            self.assertEqual(meta["mode"], mode)
            self.assertEqual((folder / "preview.png").exists(), previews)
            facts = vectorise.inspect_svg(folder / "out.svg")
            self.assertEqual(facts["fills"], ["#1ec814", "#c8141e"] if color is None else [color])

    def test_default_preview_and_invalid_smoothing_from_api(self):
        image = self.root / "mark.png"
        pixels = np.zeros((8, 8, 4), np.uint8)
        pixels[2:6, 2:6] = [70, 110, 170, 255]
        Image.fromarray(pixels).save(image)
        folder = self.root / "preview"
        with mock.patch.object(vectorise, "vtracer_version", return_value="pinned"):
            with self.assertRaisesRegex(ValueError, "smoothing must be"):
                vectorise.vectorise_image(image, folder, smoothing=-1, vtracer_bin="fixture-vtracer")
            vectorise.vectorise_image(image, folder, mode="silhouette", curve_mode="pixel",
                                     vtracer_bin="fixture-vtracer", preview_sizes=[8])
        with Image.open(folder / "previews/scale-8.png") as preview:
            self.assertEqual(preview.size, (8, 8))
            self.assertEqual(preview.getpixel((3, 3))[3], 255)

    def test_palette_estimation_samples_exactly_enough_flat_pixels(self):
        source = self.root / "stripes.png"
        colors = np.array([[70, 20, 80], [190, 30, 50], [25, 215, 90], [13, 20, 190], [120, 100, 10]], np.uint8)
        strip = np.repeat(colors, [18, 18, 18, 18, 17], axis=0)[None]
        Image.fromarray(strip).save(source)
        with (
            mock.patch.object(vectorise, "vtracer_version", return_value="fixture"),
            mock.patch.object(vectorise, "_fit_exact_palette", wraps=vectorise._fit_exact_palette) as fit,
        ):
            meta = vectorise.vectorise_image(source, self.root / "stripes", colors=5, curve_mode="pixel",
                                             min_area=1, write_previews=False, vtracer_bin="fixture-vtracer")
        expected = np.repeat(colors, [17, 16, 16, 16, 16], axis=0)
        np.testing.assert_array_equal(fit.call_args.args[0], expected)
        self.assertEqual(meta["svg"]["color_count"], 5)

    def test_preview_sheet_places_exact_size_tiles_on_both_backdrops(self):
        rgba = np.full((5, 8, 4), [234, 134, 34, 255], np.uint8)
        with mock.patch.object(ImageFont, "load_default", wraps=ImageFont.load_default) as load_font:
            sheet = vectorise.build_preview_sheet(rgba, [{"rgba": rgba[:3, :4], "box": 4}])
        load_font.assert_called_once_with(size=12)
        self.assertEqual(sheet.size, (240, 98))
        self.assertEqual(sheet.getpixel((17, 38)), (234, 134, 34, 255))
        self.assertEqual(sheet.getpixel((17, 79)), (234, 134, 34, 255))

    def test_local_tool_discovery_caches_version_and_loads_bundled_rasterizer(self):
        with mock.patch.dict(vectorise._VTRACER_VER_CACHE, clear=True):
            with mock.patch.object(vectorise.subprocess, "run",
                                   return_value=types.SimpleNamespace(returncode=0, stdout="vtracer 0.6.5\n")) as proc:
                self.assertEqual(vectorise.vtracer_version("fixture-vtracer"), "vtracer 0.6.5")
                self.assertEqual(vectorise.vtracer_version("fixture-vtracer"), "vtracer 0.6.5")
            self.assertEqual(proc.call_count, 1)
            self.assertEqual(proc.call_args.args[0], ["fixture-vtracer", "--version"])
        package = self.root / "resvg_py"
        package.mkdir()
        (package / "__init__.py").write_text("__version__ = 'fixture'\n")
        original_loader = vectorise.load_resvg
        # Replace the setUp stub with the live discovery function for this test only.
        with (
            mock.patch.object(vectorise, "_RESVG_MOD", None),
            mock.patch.object(vectorise.paths, "runtime_path", return_value=self.root),
            mock.patch.dict(sys.modules, {"resvg_py": types.SimpleNamespace(__version__="fixture")}),
            mock.patch.object(sys, "path", sys.path.copy()),
        ):
            found = VECTORISE_LOAD_RESVG()
            self.assertEqual(found.__version__, "fixture")
            self.assertNotIn(str(self.root), sys.path)
        self.assertIs(vectorise.load_resvg, original_loader)

    def test_tracer_serializes_input_and_reports_process_failures(self):
        path = self.root / "result.svg"
        mask = np.array([[True, False, False], [True, True, False]])
        rgb = np.full((2, 3, 4), 255, np.uint8)
        rgb[mask] = [12, 34, 56, 255]
        palettes = np.array([[12, 34, 56], [255, 255, 255]], np.uint8)
        common = dict(layering="stacked", curve_mode="polygon", eff_subpixel=2, path_precision=2,
                      optimize=2, eff_smoothing=0, corner_eff=135., target_fg=mask, eff_min_area=1)
        calls = (
            (vectorise._trace_layered_vtracer, (rgb, palettes, 3, 2), dict(tgt_idx=mask.astype(int)),
             ("--clustering", "color-cluster"), rgb),
            (vectorise._trace_mono_vtracer, (mask, 3, 2), dict(mode="silhouette", chosen_fill="#0c2238"),
             ("--clustering", "bw"), np.where(mask[..., None], 0, 255).repeat(3, axis=-1)),
        )
        for tracer, values, extra, clustering, expected in calls:
            def invoke(args, **kwargs):
                self.assertEqual(args[0], "fixture-vtracer")
                options = dict(zip(args[1::2], args[2::2]))
                self.assertEqual(options[clustering[0]], clustering[1])
                self.assertEqual(options["--path-precision"], "3")
                if clustering[1] == "color-cluster":
                    self.assertEqual(options["--gradient-step"], "0")
                with Image.open(options["--input"]) as png:
                    np.testing.assert_array_equal(png, expected)
                Path(options["--output"]).write_text(self.svg('<path d="M0,0 L4,0 L4,4 Z"/>', (6, 4)))
                return types.SimpleNamespace(returncode=0, stderr="", stdout="")
            with self.subTest(tracer=tracer), mock.patch.object(vectorise.subprocess, "run", side_effect=invoke):
                with (
                    mock.patch.object(vectorise, "_recover_dropped_components_and_holes", return_value=2),
                    mock.patch.object(vectorise, "normalize_svg", wraps=vectorise.normalize_svg) as normalize,
                ):
                    result = tracer("fixture-vtracer", self.root, path, *values, **common, **extra)
                self.assertTrue(normalize.call_args.kwargs["fit_lines"])
                self.assertEqual(result, 2)
            with mock.patch.object(vectorise.subprocess, "run",
                                   return_value=types.SimpleNamespace(returncode=1, stderr="failed", stdout="")):
                with self.assertRaisesRegex(RuntimeError, "vtracer failed: failed"):
                    tracer("fixture-vtracer", self.root, path, *values, **common, **extra)

    def test_polygon_contacts_reading_and_svg_dimensions(self):
        rings = [[[1, 1], [6, 5], [1, 5], [6, 1], [1, 1]], [[10, 1], [12, 1], [12, 3], [10, 3]]]
        target = self.root / "polygons.json"
        target.write_text(json.dumps({"size": [15, 9], "paths": rings}))
        size, parsed = vectorise.read_contour_paths(target)
        self.assertEqual((size, parsed), ((15, 9), [rings[0][:-1], rings[1]]))
        self.assertEqual(vectorise.contour_intersections(parsed), 1)
        self.assertEqual(vectorise.contour_intersections([[[1, 1], [3, 1], [3, 3], [1, 3]],
                                                           [[3, 1], [5, 1], [5, 3], [3, 3]]]), 7)
        self.assertEqual(vectorise.contour_intersections([[[0, 0], [8, 0], [8, 6], [0, 6]],
                                                           [[1, 1], [5, 1], [5, 4], [1, 4]]]), 0)
        target.write_text(json.dumps({"size": [15, 9]}))
        with self.assertRaisesRegex(ValueError, "expects size and paths"):
            vectorise.read_contour_paths(target)
        shape = mock.Mock()
        shape.to_polygons.return_value = [np.array([[1, 1], [2, 1], [2, 2], [1, 2]])]
        svg = self.root / "polygons.svg"
        self.assertEqual(vectorise.write_contour_svg(svg, shape, (15, 9), 2, "#ab2345", 25.4),
                         [[[3, 3], [4, 3], [4, 4], [3, 4]]])
        root = ET.fromstring(svg.read_text())
        self.assertEqual(root.attrib, {"width": "15.0mm", "height": "9.0mm", "viewBox": "0 0 15 9"})
        self.assertTrue(root[0].get("d").endswith(" Z"))

    @unittest.skipUnless(Path(fracture.needs({})["commands"][0]).is_file(), "requires Manifold wheel")
    def test_contours_keeps_dark_16_bit_midtones(self):
        gray = np.full((10, 12), 50000, dtype=np.uint16)
        gray[2:8, 3:9] = 16384
        image = self.root / "gris été.png"
        Image.fromarray(gray).save(image)
        proof, stats = vectorise.build_contours({"contours": {}, "input_mode": "luma_white", "threshold": 128},
                                                 image, self.root, self.root)
        self.assertEqual(stats["input_rings"], 1)
        self.assertEqual(proof.getchannel("A").getbbox(), (3, 2, 9, 8))

    @unittest.skipUnless(Path(fracture.needs({})["commands"][0]).is_file(), "requires Manifold wheel")
    def test_manifold_contours_build_alpha_proof_and_apply_stroke(self):
        rgba = np.zeros((16, 20, 4), np.uint8)
        rgba[3:13, 4:16] = [220, 230, 240, 255]
        bitmap = self.root / "contour.png"
        Image.fromarray(rgba).save(bitmap)
        step = {"contours": {"dpi": 25.4, "offset_mm": 1, "stroke_px": 2}, "threshold": 128}
        proof, stats = vectorise.build_contours(step, bitmap, self.root, self.root)
        self.assertEqual((stats["applied_offset_px"], stats["padding_px"], stats["input_contacts"],
                          stats["input_rings"], stats["output_rings"]), (1, 2, None, 1, 2))
        np.testing.assert_array_equal(np.asarray(proof)[..., 3], np.pad(rgba[..., 3], 2))
        target = self.root / "contours.json"
        self.assertEqual(json.loads(target.read_text())["size"], [24, 20])
        svg = vectorise.rasterise_svg(self.root / "vector.svg", 24, 20)
        self.assertEqual(svg[10, 12, 3], 0)
        self.assertEqual(svg[3, 10, 3], 255)
        self.assertEqual(int((svg[..., 3] >= 128).sum()), 100)      # as the real rasteriser has it
        polygon = self.root / "single.json"
        polygon.write_text(json.dumps({"size": [20, 16], "paths": [[[2, 2], [8, 2], [8, 8], [2, 8]]]}))
        def save_proof(_svg, png, width, height):
            Image.new("RGBA", (width, height), (1, 2, 3, 64)).save(png)
        with mock.patch.object(vectorise, "rasterise_svg", side_effect=AssertionError("expected proof callback")):
            image, meta = vectorise.build_contours({"contours": {}}, polygon, self.root, self.root, rasterize_fn=save_proof)
        self.assertEqual(image.getpixel((0, 0)), (1, 2, 3, 64))
        self.assertEqual(meta["applied_offset_px"], 0)
        shape = self.root / "shape.json"
        shape.write_text(json.dumps({"size": [8192, 3072], "paths": [[[1, 1], [2, 1], [2, 2]]]}))
        with self.assertRaisesRegex(ValueError, "exceeds raster budget"):
            vectorise.build_contours({"contours": {}}, shape, self.root, self.root)


    @unittest.skipUnless(Path(fracture.needs({})["commands"][0]).is_file(), "requires Manifold wheel")
    def test_vectorise_contours_respects_inverted_luma(self):
        src = self.root / "bright.png"
        picture = Image.new("L", (12, 10), 0)
        picture.paste(255, (3, 2, 9, 8))
        picture.save(src)
        dest = self.root / "inverted"
        vectorise.vectorise_image(src, dest, mode="silhouette", contours={}, input_source="luma_inv",
                                  write_previews=False)
        svg = vectorise.rasterise_svg(dest / "out.svg", 12, 10)
        self.assertEqual(int(svg[1, 1, 3]), 0)
        self.assertEqual(int(svg[5, 6, 3]), 255)

    @unittest.skipUnless(Path(fracture.needs({})["commands"][0]).is_file(), "requires Manifold wheel")
    def test_vectorise_api_emits_requested_contour_fill_colour(self):
        src = self.root / "polygon.json"
        src.write_text(json.dumps({"size": [20, 16], "paths": [[[2, 2], [8, 2], [8, 8], [2, 8]]]}))
        meta = vectorise.vectorise_image(src, self.root / "out", mode="silhouette",
                                         fill_color="#123456", contours={}, write_previews=False)
        self.assertEqual(meta["svg"]["fills"], ["#123456"])
        self.assertEqual(meta["metrics"]["matched_color_delta_e_max"], 0.)

    def test_color_palettes_and_fringe_unmix_choose_actual_plateau_label(self):
        rgb = np.zeros((5, 10, 3), np.uint8)
        rgb[:, :4] = [250, 20, 20]
        rgb[:, 6:] = [20, 20, 240]
        rgb[:, 4:6] = [[190, 20, 75], [85, 20, 177]]
        pal = np.array([[250, 20, 20], [20, 20, 240], [190, 20, 75]], np.uint8)
        active = np.ones((5, 10), bool)
        active[1:, 4] = False
        actual = vectorise.unmix_to_palette(rgb, active, pal, space="srgb")
        expected = np.tile([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], (5, 1))
        expected[~active] = -1
        np.testing.assert_array_equal(actual, expected)
        palette = np.array([[4, 4, 4], [5, 5, 5]], np.uint8)
        plateau = np.tile([4, 4, 4], (12, 1))
        edges = np.tile([120, 200, 30], (10, 1))
        result, swaps, placed = vectorise.refine_redundant_swatches(edges, plateau, palette)
        self.assertEqual(swaps, 1)
        np.testing.assert_array_equal(result, [[4, 4, 4], [120, 200, 30]])
        np.testing.assert_array_equal(placed, [False, True])
        third = np.array([[30, 80, 90]], np.uint8)
        with mock.patch.object(recolour, "fit_palette", return_value=palette[:1]):
            fitted = vectorise._fit_exact_palette(np.concatenate((plateau, edges, third)), 2, space="srgb")
        np.testing.assert_array_equal(fitted, [[4, 4, 4], [120, 200, 30]])

    def test_a_small_coloured_thing_in_a_shaded_grey_scene_keeps_its_colour(self):
        """Six swatches of plain k-means are six greys here, so the one red thing came out grey."""
        y, x = np.mgrid[0:120, 0:160]
        grey = 30 + 190 * (x + y) / 280 + 6 * np.sin(x * 1.7) * np.sin(y * 1.3)
        rgb = np.repeat(grey[..., None], 3, 2)
        thing = (x - 110) ** 2 + (y - 70) ** 2 < 12 ** 2
        rgb[thing] = np.stack([grey * 1.1, grey * .35, grey * .3], 2)[thing]
        rgb = rgb.clip(0, 255).astype(np.uint8)
        pal = vectorise._fit_exact_palette(rgb.reshape(-1, 3), 6, accents=True).astype(int)
        self.assertEqual(len(pal), 6)
        idx = vectorise.unmix_to_palette(rgb, np.ones(thing.shape, bool), pal, accents=True)
        redness = (pal[:, 0] - pal[:, 2])[idx]
        self.assertGreater(np.median(redness[thing]), 60)
        self.assertLess(np.percentile(redness[~thing], 99), 25)

    def test_unmix_extrapolation_keeps_valid_segments_and_thin_palette_members(self):
        samples = (
            ([[75, 46, 151], [114, 17, 104], [246, 153, 122]],
             [[[63, 22, 110], [187, 176, 201]], [[162, 196, 214], [195, 109, 61]],
              [[13, 61, 13], [222, 173, 74]], [[147, 40, 15], [33, 12, 235]]],
             [[0, 2], [0, 2], [1, 2], [1, 0]]),
            ([[249, 223, 37], [120, 237, 185], [10, 130, 102]],
             [[[183, 148, 82], [237, 201, 27]], [[230, 12, 240], [161, 226, 39]],
              [[205, 111, 169], [205, 171, 173]], [[213, 236, 166], [114, 201, 65]]],
             [[0, 0], [1, 0], [1, 1], [1, 2]]),
        )
        for colors, mixed, expected in samples:
            pal = np.array(colors, np.uint8)
            rgb = np.tile(pal[0], (4, 10, 1))
            rgb[:, 4:6] = mixed
            rgb[:, 6:] = pal[1]
            got = vectorise.unmix_to_palette(rgb, np.ones((4, 10), bool), pal, space="srgb")
            np.testing.assert_array_equal(got[:, :4], 0)
            np.testing.assert_array_equal(got[:, 4:6], expected)
            np.testing.assert_array_equal(got[:, 6:], 1)

    def test_layered_recovery_restores_first_and_leaves_covered_shapes_alone(self):
        labels = np.full((22, 26), -1)
        labels[3:6, 4:11] = 0
        labels[9:20, 10:22] = 0
        svg = self.root / "recover-first.svg"
        svg.write_text(self.svg('<path d="M10,9 L22,9 L22,20 L10,20 Z" fill="#0f2d4b"/>', size=(26, 22)))
        count = vectorise._recover_dropped_components_and_holes(
            svg, mode="layered", fg_mask=labels >= 0, tgt_idx=labels,
            pal_rgb=np.array([[15, 45, 75]]), min_area=4,
        )
        self.assertEqual(count, 2)
        root = ET.fromstring(svg.read_text())
        self.assertEqual(len(root), 3)
        points = [segment[2] for shape in vectorise._path_to_subpaths_abs(root[1].attrib["d"])
                  for segment in shape["segments"]]
        xs, ys = zip(*points)
        self.assertEqual((min(xs), min(ys), max(xs), max(ys)), (4., 3., 11., 6.))

    def test_missing_color_recovery_preserves_existing_large_shape_and_replaces_tiny_accent(self):
        labels = np.full((24, 30), -1)
        labels[2:14, 2:12] = 0
        labels[17:20, 3:7] = 0
        labels[9:11, 24:26] = 1
        colors = np.array([[15, 45, 75], [240, 80, 20]], np.uint8)
        svg = self.root / "missing.svg"
        svg.write_text(self.svg('<path d="M2,2 L12,2 L12,14 L2,14 Z" fill="#0f2d4b"/>'
                                '<path d="M23,8 L28,8 L28,12 L23,12 Z" fill="#f05014"/>', size=(30, 24)))
        count = vectorise._recover_dropped_components_and_holes(
            svg, mode="layered", fg_mask=labels >= 0, tgt_idx=labels,
            pal_rgb=colors, min_area=4,
        )
        self.assertEqual(count, 3)
        rgba = vectorise.rasterise_svg(svg, 30, 24)
        expected = np.zeros((24, 30, 4), np.uint8)
        for label, color in enumerate(colors):
            expected[labels == label] = [*color, 255]
        np.testing.assert_array_equal(rgba, expected)

    def test_monochrome_recovery_writes_a_single_island_without_a_clip(self):
        labels = np.zeros((12, 12), bool)
        labels[2:5, 3:6] = True
        svg = self.root / "island.svg"
        svg.write_text(self.svg("", size=(12, 12)))
        self.assertEqual(vectorise._recover_dropped_components_and_holes(
            svg, mode="silhouette", fg_mask=labels, tgt_idx=None, pal_rgb=None, min_area=4,
        ), 1)
        rgba = vectorise.rasterise_svg(svg, 12, 12)
        np.testing.assert_array_equal(rgba[..., 3], labels.astype(np.uint8) * 255)

    def test_recovery_leaves_right_edge_open_and_keeps_minimum_missing_area(self):
        fg = np.ones((16, 16), bool)
        fg[5:10, -1] = False
        svg = self.root / "open.svg"
        svg.write_text(self.svg('<path d="M0,0 L16,0 L16,16 L0,16 Z" fill="#0f2d4b"/>', size=(16, 16)))
        self.assertEqual(vectorise._recover_dropped_components_and_holes(
            svg, mode="silhouette", fg_mask=fg, tgt_idx=None, pal_rgb=None, min_area=4,
        ), 0)
        labels = np.full((24, 28), -1)
        labels[2:9, 2:12] = 0
        labels[14:20, 12:22] = 0
        svg = self.root / "minimum.svg"
        svg.write_text(self.svg('<path d="M12,14 L22,14 L22,20 L12,20 Z" fill="#0f2d4b"/>', size=(28, 24)))
        self.assertEqual(vectorise._recover_dropped_components_and_holes(
            svg, mode="layered", fg_mask=labels >= 0, tgt_idx=labels,
            pal_rgb=np.array([[15, 45, 75]]), min_area=80,
        ), 1)
        result = vectorise.rasterise_svg(svg, 28, 24)
        self.assertEqual(result[2, 3, 3], 0)
        self.assertEqual(result[3, 3, 3], 255)

    def test_truth_counters_depend_on_host_and_canvas_contacts(self):
        labels = np.full((32, 40), -1)
        labels[:15, 3:20] = 1
        labels[:10, 6:17] = 0
        labels[2:5, 8:11] = -1
        labels[17:27, :16] = 1
        labels[19:25, :10] = 0
        labels[21:23, 4:8] = -1
        labels[16:30, 22:36] = 1
        labels[17:27, 25:34] = 0
        labels[19:23, 26:29] = -1
        labels[25:, 17:21] = 1
        labels[27:, 18:20] = -1
        counters = [(sl[0].start, sl[1].start, int(mask.sum()))
                    for _, sl, mask, kind in vectorise.truth_regions(labels, 2) if kind == "counter"]
        self.assertEqual(counters, [(2, 8, 9), (21, 4, 8)])

    def test_gap_measurement_covers_short_shared_edge_hole(self):
        truth = np.zeros((14, 16, 4), np.uint8)
        truth[2:12, 2:8] = [17, 34, 51, 255]
        truth[2:12, 8:14] = [51, 34, 17, 255]
        svg = self.root / "small-gap.svg"
        svg.write_text(self.svg('<path fill="#112233" d="M2,2 L8,2 L8,6 L7,6 L7,8 L8,8 L8,12 L2,12 Z"/>'
                                '<path fill="#332211" d="M8,2 L14,2 L14,12 L8,12 L8,8 L9,8 L9,6 L8,6 Z"/>',
                                size=(16, 14)))
        facts = vectorise.compare_svg(svg, truth, min_area=1, curve_mode="pixel")
        self.assertEqual((facts["gaps_over_1px"], facts["gap_max_px"]), (1, 2.))

    def test_gap_measurement_in_tiles_matches_one_drawing(self):
        svg = self.svg('<path fill="#112233" d="M2,2 L8,2 L8,6 L7,6 L7,8 L8,8 L8,12 L2,12 Z"/>'
                       '<path fill="#332211" d="M8,2 L14,2 L14,12 L9,11 Z"/>', size=(16, 14))
        whole = vectorise.rasterise_svg(svg, 64, 56, crisp_edges=True)[..., 3] < 128
        inside = np.ones((14, 16), bool)
        inside[:3] = False
        whole[:12] = False
        np.testing.assert_array_equal(vectorise.uncovered(svg, inside, 4), whole)
        for tile in (24, 16):       # a slanted edge may round differently in single subpixels
            self.assertLess((vectorise.uncovered(svg, inside, 4, tile=tile) != whole).sum(), 10)

    def test_a_picture_whose_enlarged_drawing_exceeds_the_limit_is_compared(self):
        w, h = 4200, 8          # four times as large is wider than the 16384 the rasteriser takes
        truth = np.zeros((h, w, 4), np.uint8)
        truth[:, :4150] = [17, 34, 51, 255]
        truth[:, 4150:] = [51, 34, 17, 255]
        svg = self.root / "wide.svg"
        svg.write_text(self.svg('<path fill="#112233" d="M0,0 L4150,0 L4150,8 L0,8 Z"/>'
                                '<path fill="#332211" d="M4152,0 L4200,0 L4200,8 L4152,8 Z"/>', size=(w, h)))
        facts = vectorise.compare_svg(svg, truth, min_area=1, curve_mode="pixel")
        self.assertEqual((facts["gaps_over_1px"], facts["gap_max_px"]), (1, 2.))

    def test_truth_counter_inside_a_host_touching_top_or_left(self):
        for transpose in (False, True):
            img = np.full((14, 17), -1)
            img[:8, 3:13] = 0
            img[2:5, 6:9] = -1
            with self.subTest(transpose=transpose):
                labels = img.T if transpose else img
                regions = vectorise.truth_regions(labels, 2)
                self.assertEqual([(i, kind, int(mask.sum())) for i, _, mask, kind in regions],
                                 [(-1, "counter", 9), (0, "shape", 71)])

    def test_known_answer_metrics_find_counter_gap_and_missing_shape(self):
        truth = np.zeros((20, 24, 4), np.uint8)
        truth[2:18, 2:12] = [210, 30, 30, 255]
        truth[2:18, 12:22] = [30, 30, 210, 255]
        truth[6:11, 5:9] = 0
        truth[0:2, 0:2] = [20, 200, 80, 255]
        labels, palette = vectorise._label_image(truth)
        np.testing.assert_array_equal(palette, [[20, 200, 80], [30, 30, 210], [210, 30, 30]])
        self.assertEqual([(label, kind, int(region.sum())) for label, _box, region, kind in vectorise.truth_regions(labels, 3)],
                         [(-1, "counter", 20), (0, "shape", 4), (1, "shape", 160), (2, "shape", 140)])
        svg = self.root / "gap.svg"
        svg.write_text(self.svg('<path d="M2,2 L10,2 L10,18 L2,18 Z" fill="#d21e1e"/>'
                                '<path d="M13,2 L22,2 L22,18 L13,18 Z" fill="#1e1ed2"/>'
                                '<path d="M9,4 L10,4 L10,6 L9,6 Z" fill="#cc22ee"/>'))
        facts = vectorise.compare_svg(svg, truth, min_area=3, curve_mode="pixel")
        self.assertEqual(facts, {
            "truth_colors": 3, "output_colors": 3, "per_color_iou": [0.0, 0.9, 0.6625],
            "min_color_iou": 0.0, "mean_color_iou": 0.5208, "weighted_color_iou": 0.7788,
            "silhouette_iou": 0.7778, "matched_color_delta_e_max": 50.21,
            "shapes": 3, "lost_shapes": 1, "lost_shape_areas": [4], "counters": 1, "lost_counters": 1,
            "shared_edge_px": 32, "gaps_over_1px": 1, "gap_max_px": 3.0, "aa_seam_px": 24,
            "edge_slivers": 1, "occluded_px": 2, "occluded_share": 0.01075,
            "nodes": 12, "reference_nodes": 16, "node_ratio": 0.75, "needed_nodes": 12, "node_bloat": 1.0,
        })

    def test_recovery_reinstates_missing_shapes_and_enclosed_holes(self):
        fg = np.zeros((24, 28), bool)
        fg[3:19, 3:19] = True
        fg[7:11, 7:11] = False
        fg[12:15, 22:26] = True
        for mode in ("silhouette", "layered"):
            with self.subTest(mode=mode):
                svg = self.root / f"{mode}.svg"
                svg.write_text(self.svg('<path d="M3,3 L19,3 L19,19 L3,19 Z" fill="#112233"/>', size=(28, 24)))
                if mode == "layered":
                    labels = np.where(fg, 0, -1)
                    colors = np.array([[17, 34, 51]], np.uint8)
                else:
                    labels = colors = None
                count = vectorise._recover_dropped_components_and_holes(svg, mode=mode, fg_mask=fg, tgt_idx=labels,
                                                                        pal_rgb=colors, min_area=4, fill_hex="#112233")
                self.assertEqual(count, 3 if mode == "layered" else 2)
                root = ET.fromstring(svg.read_text())
                self.assertEqual(root[-1].attrib["clip-path"], "url(#artpipe-holes)")
                clip = root.find(f".//{{{vectorise.SVG_NS}}}clipPath")
                self.assertEqual(clip.attrib, {"id": "artpipe-holes"})
                self.assertEqual(clip[0].attrib["clip-rule"], "evenodd")
                self.assertEqual(len(root[-1]), 3 if mode == "layered" else 2)
                np.testing.assert_array_equal(vectorise.rasterise_svg(svg, 28, 24)[..., 3] >= 128, fg)


class OutlineTests(unittest.TestCase):
    """What keeps a drawing's lines whole and its edges where the picture has them."""

    @staticmethod
    def drawing(size=160):
        big = Image.new("RGB", (size * 4,) * 2, (240, 240, 235))
        pen = ImageDraw.Draw(big)
        box = [size // 2] * 2 + [size * 7 // 2] * 2
        pen.ellipse(box, fill=(210, 90, 60), outline=(20, 16, 24), width=6)       # a line of a pixel and a half
        pen.line([size * 2, size // 2, size * 2, size * 7 // 2], fill=(20, 16, 24), width=6)
        return np.asarray(big.resize((size, size), Image.Resampling.BOX)).copy()

    def test_a_thin_outline_is_found_as_one_unbroken_line(self):
        rgb = self.drawing()
        line, seam, ink = vectorise.ink_lines(rgb, np.ones(rgb.shape[:2], bool), 3)
        self.assertEqual(cv2.connectedComponents(line.astype(np.uint8), connectivity=8)[0], 2)
        self.assertEqual(cv2.connectedComponents((~line).astype(np.uint8), connectivity=4)[0], 4)     # two halves and the paper
        self.assertLess(ink.max(), 60)
        self.assertTrue(seam[80, 80])

    def test_a_picture_without_thin_dark_lines_has_no_outline(self):
        rgb = np.full((120, 120, 3), 230, np.uint8)
        rgb[30:90, 30:90] = 20
        self.assertIsNone(vectorise.ink_lines(rgb, np.ones((120, 120), bool), 3))

    def test_faint_crumbs_go_and_what_stands_out_stays(self):
        labels = np.zeros((40, 40), int)
        labels[5:7, 5:7], labels[20:22, 20:22] = 1, 2
        out = vectorise.merge_faint(labels, np.ones(labels.shape, bool), [[200, 180, 160], [204, 184, 164], [20, 20, 200]])
        self.assertEqual((out[5, 5], out[20, 20]), (0, 2))

    def test_the_edge_follows_the_blends_and_a_hard_edge_stays(self):
        y, x = np.mgrid[:240, :240]
        fine = (np.hypot(x - 119.5, y - 119.5) < 80).astype(np.float32)
        pal = np.array([[250, 250, 250], [30, 60, 160]], np.float32)
        cover = fine.reshape(60, 4, 60, 4).mean((1, 3))[..., None]
        rgb = pal[0] * (1 - cover) + pal[1] * cover
        first = (cover[..., 0] >= .5).astype(int).repeat(3, 0).repeat(3, 1)
        lead = np.zeros(first.shape)
        out = vectorise.settle_edges(first, 1 - first, lead, rgb, pal, 3)
        y, x = np.mgrid[:180, :180]
        true = np.hypot(x - 89.5, y - 89.5) < 60
        self.assertLess((out != true).sum(), (first != true).sum() / 2)
        hard = pal[(cover[..., 0] >= .5).astype(int)]
        np.testing.assert_array_equal(vectorise.settle_edges(first, 1 - first, lead, hard, pal, 3), first)

    def test_a_tiny_spot_is_not_swallowed_when_its_border_moves(self):
        pal = np.array([[250, 250, 250], [30, 60, 160]], np.float32)
        spot = np.zeros((20, 20), int)
        spot[9:11, 9:11] = 1
        rgb = np.where(spot[..., None], 0.55 * pal[1] + 0.45 * pal[0], pal[0])           # two pixels wide and pale
        first = spot.repeat(3, 0).repeat(3, 1)
        out = vectorise.settle_edges(first, 1 - first, np.zeros(first.shape), rgb, pal, 3)
        self.assertGreaterEqual(out.sum(), 0.7 * first.sum())

    def test_pixels_half_covered_are_left_out_of_the_overlap(self):
        from blocks.vectorise import suite
        truth = np.zeros((4, 6, 4), np.uint8)
        truth[:, :3], truth[:, 3:] = [0, 0, 0, 255], [200, 200, 200, 255]
        source = truth.copy()
        source[:, 2, :3] = 90
        half = suite.half_covered(source, truth)
        self.assertEqual(half.sum(0).tolist(), [0, 0, 4, 0, 0, 0])

    def test_the_outline_follows_the_soft_rim(self):
        from scipy import ndimage
        y, x = np.mgrid[:240, :240]
        cover = (np.hypot(x - 119.5, y - 119.5) < 81).astype(np.float32).reshape(60, 4, 60, 4).mean((1, 3))
        solid = cover >= .5
        sdf = ndimage.distance_transform_edt(solid) - ndimage.distance_transform_edt(~solid)
        up = solid.repeat(3, 0).repeat(3, 1)
        y, x = np.mgrid[:180, :180]
        true = np.hypot(x - 89.5, y - 89.5) < 60.75
        self.assertLess((vectorise.settle_outline(up, sdf, cover, 3) != true).sum(), (up != true).sum() / 2)
        np.testing.assert_array_equal(vectorise.settle_outline(up, sdf, solid.astype(np.float32), 3), up)
        shade = np.maximum(cover, .3)                                                    # uneven paper
        np.testing.assert_array_equal(vectorise.settle_outline(up, sdf, shade, 3), up)

    def test_roughness_separates_soft_circles_from_pixel_steps(self):
        from blocks.vectorise import suite

        fine = 4
        y, x = np.mgrid[:240, :240]
        distance = np.hypot(x - 119.5, y - 119.5)
        for radius in (57, 83):
            circle = distance < radius
            cover = circle.reshape(60, fine, 60, fine).mean((1, 3))
            stepped = (cover >= .5).repeat(fine, 0).repeat(fine, 1)
            self.assertLess(suite.outline_roughness(circle.astype(np.uint8) * 255),
                            suite.outline_roughness(stepped.astype(np.uint8) * 255))

    def test_lost_counter_ignores_only_openings_wholly_in_the_soft_alpha_band(self):
        from blocks.vectorise import suite

        self.enterContext(mock.patch.object(vectorise, "load_resvg", return_value=fake_resvg))
        with tempfile.TemporaryDirectory() as tmp:
            svg = Path(tmp) / "filled.svg"
            svg.write_text('<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20">'
                           '<path fill="#114477" d="M2,2H18V18H2Z"/></svg>')
            truth = np.zeros((20, 20, 4), np.uint8)
            truth[2:18, 2:18] = [17, 68, 119, 255]
            truth[8:10, 8:10] = 0
            cmp = vectorise.compare_svg(svg, truth)
            self.assertEqual((cmp["counters"], cmp["lost_counters"]), (1, 1))
            for corner_alpha, expected in ((105, (0, 0)), (0, (1, 1)), (40, (1, 1))):
                with self.subTest(corner_alpha=corner_alpha):
                    source = truth.copy()
                    source[8:10, 8:10] = [17, 68, 119, 105]
                    source[8, 8, 3] = corner_alpha
                    score = dict(cmp)
                    suite._ignore_soft_alpha_counters(svg, source, truth, min_area=4, cmp=score)
                    self.assertEqual((score["counters"], score["lost_counters"]), expected)

    def test_borders_off_by_a_pixel_are_seen_where_the_overlap_does_not_judge(self):
        from blocks.vectorise import suite
        self.enterContext(mock.patch.object(vectorise, "load_resvg", return_value=fake_resvg))
        source = np.zeros((40, 40, 4), np.uint8)
        source[...] = [250, 250, 250, 255]
        source[10:30, 10:30] = [20, 40, 120, 255]
        source[10:30, 30] = [135, 145, 185, 255]                                         # the edge runs through its middle
        truth = source.copy()
        truth[10:30, 30] = [250, 250, 250, 255]

        def rate(x, width):
            svg = Path(tempfile.mkdtemp()) / "a.svg"
            svg.write_text('<svg xmlns="http://www.w3.org/2000/svg" width="40" height="40" viewBox="0 0 40 40">'
                           '<path d="M0,0H40V40H0Z" fill="#fafafa"/>'
                           f'<path d="M{x},10h{width}v20h-{width}Z" fill="#142878"/></svg>')
            self.addCleanup(shutil.rmtree, svg.parent)
            return suite.half_covered_error(svg, source, truth)
        limit = suite.LIMITS["half_covered_error"][1]
        self.assertLess(rate(10, 20.5), .02)
        for x, width in ((11, 20.5), (9.5, 21.5), (10.5, 19.5)):
            self.assertGreater(rate(x, width), limit)


if __name__ == "__main__":
    unittest.main()
