"""Fast invariant tests for the materialset capability plugin."""

import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import acceptance
from capabilities.materialset import plan
import main
import registry
import surface_capture
from capabilities.materialset import run as material


class MaterialSetTests(unittest.TestCase):
    def test_plan_applies_default_pbr_mode_to_a_nondefault_pattern(self):
        step = {"id": "maps", "kind": "materialset", "pattern": "tiles", "size": 128}
        implicit = main.plan({"steps": [step]})
        explicit = main.plan({"steps": [step | {"mode": "pbr"}]})
        self.assertTrue(implicit["ok"])
        self.assertEqual(implicit["bundle"], explicit["bundle"])

    def _render(self, dest, **options):
        if "kit" not in options:
            options.setdefault("texels_per_meter", 32)
        step = registry.normalize(dict(kind="materialset", id="maps", seed=87, size=64, padding=2, **options))
        registry.validate(step)
        mod = registry.run_module("materialset")
        primary = mod.run(step, dest, Path, None)
        acceptance.Gates(step, {}).measure(registry.PLUGINS["materialset"], mod, primary)
        for leaf in registry.outputs(step):
            self.assertTrue((dest / leaf).exists(), leaf)
        return json.loads(primary.read_text())

    def test_reuse_named_trim_and_palette(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            part = dict(id="rail", rect=[0, 2, 64, 24], albedo="#207020",
                        height={"layers": [{"shape": "wave", "repeat": [4, 1]}]})
            self._render(base, mode="trim", parts=[part])
            self.assertGreater(np.ptp(np.asarray(Image.open(base / "normal.png"))[..., 0]), 0)
            layout = json.loads((base / "uv_layout.json").read_text())
            self.assertEqual(layout["regions"][0]["physical_size_m"], [2, .75])
            edited = base / "edit"
            self._render(edited, mode="trim", sources=[str(base / "parts/rail")],
                         parts=[dict(id="rail", rect=part["rect"], reuse=0)], palette=["#330033", "#ffffff"])
            for leaf in ("normal.png", "orm.png", "height.png", "uv_layout.json", "parts/rail/roughness.png"):
                self.assertEqual((base / leaf).read_bytes(), (edited / leaf).read_bytes())
            self.assertEqual(Image.open(edited / "albedo.png").getpixel((0, 3)), (51, 0, 51))
            third = self._render(base / "match", kit=str(edited / "materialset.json"), pattern="noise")
            self.assertEqual(third["conventions"]["texels_per_meter"], 32)
            self.assertEqual(third["palette"], ["#330033", "#ffffff"])
            colors = Image.open(base / "match/albedo.png").getcolors()
            self.assertTrue(all(rgb in ((51, 0, 51), (255, 255, 255)) for _, rgb in colors))
            with self.assertRaisesRegex(ValueError, "kit"):
                main.plan({"steps": [dict(kind="materialset", id="first", seed=3),
                                     dict(kind="materialset", id="second", seed=4, kit="@first", texels_per_meter=64)]})

    def test_card_alpha_and_decal_append(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            source = base / "input.png"
            Image.new("RGBA", (10, 8), (44, 88, 99, 157)).save(source)
            original = dict(id="sign", rect=[2, 2, 28, 28], albedo=0, roughness=.2)
            self._render(base, mode="decal", parts=[original], sources=[str(source)])
            card = dict(id="beam", rect=[34, 2, 28, 44], bounds=[.6, .9, 0, .5],
                        feather=[.1, .2], relief=-.6, mask={"layers": [{"shape": "constant", "amount": .4}]})
            edit = base / "edit"
            self._render(edit, mode="decal", parts=[dict(id="sign", rect=original["rect"], reuse=0), card],
                         sources=[str(base / "parts/sign")])
            for file in (base / "parts/sign").iterdir():
                self.assertEqual(file.read_bytes(), (edit / "parts/sign" / file.name).read_bytes())
            self.assertEqual(Image.open(edit / "parts/sign/alpha.png").getpixel((0, 0)), 157)
            self.assertEqual(Image.open(edit / "parts/sign/roughness.png").getextrema(), (51, 51))
            self.assertEqual(Image.open(edit / "albedo.png").getpixel((0, 0)), (44, 88, 99, 0))
            for leaf in ("albedo.png", "normal.png", "orm.png"):
                a, b = (np.asarray(Image.open(folder / leaf))[:, :32] for folder in (base, edit))
                np.testing.assert_array_equal(a, b)
            mask = np.asarray(Image.open(edit / "parts/beam/alpha.png"))
            self.assertEqual(mask.max(), 102)
            self.assertGreater(len(np.unique(mask)), 4)
            self.assertFalse(mask[0, 0])
            self.assertLess(np.asarray(Image.open(edit / "parts/beam/height.png")).min(), 128)

    def test_layer_swap_and_linear_mix(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            rows = [dict(id="first", albedo=0, mask=1, normal=2), dict(id="second", albedo=3, mask=4)]
            paths = []
            for i, color in enumerate(["#000000", 255, "#ff8080", "#ffffff", 255, "#ff0000"]):
                path = base / f"{i}.png"
                image = Image.new("L" if type(color) is int else "RGB", (16, 8), color)
                if i == 4:
                    image.putpixel((0, 0), 0)
                image.save(path)
                paths.append(str(path))
            a, b = base / "a", base / "b"
            report = self._render(a, sources=paths[:5], layers=rows)
            self.assertEqual(report["layers"][0]["repeats"], [4, 8])
            self.assertEqual(Image.open(a / "albedo.png").getpixel((63, 63)), (188, 188, 188))
            nx, ny, nz = Image.open(a / "normal.png").getpixel((63, 63))
            self.assertTrue(215 <= nx <= 220 and 215 <= nz <= 220 and ny == 128)
            self._render(b, sources=paths[:3] + [paths[5], paths[4]], layers=rows)
            self.assertEqual(Image.open(b / "albedo.png").getpixel((0, 0)), (0, 0, 0))
            self.assertEqual(Image.open(b / "albedo.png").getpixel((63, 63)), (188, 0, 0))
            for leaf in ("normal.png", "orm.png", "layers/first/albedo.png", "layers/second/mask.png"):
                self.assertEqual((a / leaf).read_bytes(), (b / leaf).read_bytes())
            Image.new("L", (16, 8)).save(paths[1])
            with self.assertRaisesRegex(ValueError, "uncovered"):
                self._render(base / "c", sources=paths[:5], layers=rows)

    def test_sheet_rejects_bad_ids_geometry_and_bindings(self):
        row = dict(id="mark", rect=[2, 2, 16, 16])
        for extra in ({"parts": []}, {"parts": [dict(row, id="../x")]},
                      {"parts": [row, dict(row, id="b", rect=[18, 2, 8, 8])]},
                      {"parts": [dict(row, rect=[60, 45, 4, 12])]},
                      {"parts": [dict(row, mask=1)], "sources": ["$mask"]},
                      {"parts": [dict(row, levels=[0, 0])]}, {"palette": ["red"]}):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                main.plan(dict(goal="materialset", mode="decal", size=64, padding=2, **extra))
        job = main.plan({"steps": [
            dict(kind="terrain", id="land", seed=10, layers=[{"id": "a"}]),
            dict(kind="materialset", id="tiles", seed=20, mode="trim", padding=2,
                 parts=[dict(id="strip", rect=[0, 2, 512, 32])]),
            dict(kind="materialset", id="mix", seed=30, kit="@tiles", sources=["@land/masks/a", "@tiles/parts/strip/albedo"],
                 layers=[dict(id="rock", albedo=1, mask=0)])]})
        self.assertEqual(job["needs"], ["cpu"])

    def test_contract_and_validation(self):
        self.assertIn("materialset", registry.PLUGINS)
        job = main.plan({"goal": "materialset", "mode": "trim", "size": 256, "strip_count": 4})
        self.assertEqual(job["needs"], ["cpu"])
        with self.assertRaisesRegex(ValueError, "base_color"):
            main.plan({"goal": "materialset", "base_color": "red"})
        with self.assertRaisesRegex(ValueError, "roughness_range"):
            main.plan({"goal": "materialset", "roughness_range": [0.9, 0.2]})
        with self.assertRaisesRegex(ValueError, "strip_count"):
            main.plan({"goal": "materialset", "mode": "trim", "size": 64, "strip_count": 8, "padding": 16})

    def test_declares_nested_source_indices_and_deliverable_maps(self):
        self.assertEqual(plan.NESTED["layers"][0]["orm?"], "int")
        part_schema = plan.NESTED["parts"][0]
        self.assertEqual(part_schema["height?"], ("int", {"layers": ["any"]}))
        self.assertEqual(part_schema["orm?"], "int")
        self.assertEqual(part_schema["mask?"], ("int", {"layers": ["any"]}))
        self.assertIn("Top-left pixel rect [x,y,w,h]", plan.CONDITIONS["parts"])

        step = {"kind": "materialset", "mode": "decal", "parts": [{"id": "mark"}], "pack": [0, 0, 1]}
        published = {"type": "image", "deliver": True}
        internal = {"type": "image", "deliver": False}
        self.assertEqual(plan.outputs(step), {
            "packed.png": published, "parts/mark": {"type": "directory", "deliver": True},
            **{f"parts/mark/{role}.png": internal
               for role in ("albedo", "normal", "height", "orm", "roughness", "alpha")},
        })
        self.assertNotIn("parts/mark/alpha.png", plan.outputs({**step, "mode": "trim"}))
        self.assertEqual(plan.outputs({"kind": "materialset", "mode": "pbr",
                                       "layers": [{"id": "ink", "mask": 0, "albedo": 1}]}), {
            "layers/ink": {"type": "directory", "deliver": True},
            "layers/ink/albedo.png": internal, "layers/ink/mask.png": internal,
        })

    def test_resolves_material_kit_and_distinguishes_directories_from_maps(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            kit = root / "materialset.json"
            image = root / "map.png"
            image.touch()
            paths = SimpleNamespace(path=lambda ref: root / ref)
            for doc, diagnostic in (
                ({"conventions": {"texels_per_meter": 32}}, "kit requires a materialset.json"),
                ({"schema": "artpipe.materialset.v1", "conventions": {"texels_per_meter": 15}},
                 "Invalid kit texels_per_meter"),
            ):
                kit.write_text(json.dumps(doc), encoding="utf-8")
                with self.subTest(doc=doc), self.assertRaises(ValueError) as error:
                    plan.check_inputs({"kit": kit.name}, paths)
                self.assertEqual(str(error.exception), diagnostic)
            kit.write_text(json.dumps({"schema": "artpipe.materialset.v1",
                                      "conventions": {"texels_per_meter": 16}, "palette": ["#abcdef"]}),
                           encoding="utf-8")
            self.assertEqual(plan.kit_options(kit), {"texels_per_meter": 16, "palette": ["#abcdef"]})

            plan.check_inputs({"parts": [{"reuse": 0, "albedo": 1}], "sources": [".", image.name]}, paths)
            for group, role, source in (("parts", "reuse", image.name), ("parts", "albedo", "."),
                                        ("layers", "mask", ".")):
                with self.subTest(group=group, role=role), self.assertRaisesRegex(
                    ValueError, "^Use a part directory for reuse and images for maps$",
                ):
                    plan.check_inputs({group: [{role: 0}], "sources": [source]}, paths)
            with self.assertRaisesRegex(ValueError, "^parts replaces strip_count and decal_count$"):
                plan.check_inputs({"parts": [], "decal_count": 2}, paths)

    def test_validates_sources_roles_and_part_boundaries(self):
        row = {"id": "mark", "rect": [2, 2, 3, 3]}
        step = registry.normalize({"kind": "materialset", "mode": "decal", "size": 64, "padding": 2})
        for options, diagnostic in (
            ({"sources": ["$map"]}, "sources require parts or layers"),
            ({"parts": [row], "field": {}}, "Use parts or layers without input or field"),
            ({"parts": [row], "input": "$map"}, "Use parts or layers without input or field"),
            ({"parts": [dict(row, albedo=1)], "sources": ["$map"]}, "Invalid sources index for mark.albedo"),
            ({"parts": [dict(row, height={"layers": [{"shape": "alpha"}]})]}, "Alpha and distance require input"),
            ({"parts": [row], "sources": ["$map"]}, "Supply a nonempty list and reference every entry in sources"),
            ({"parts": [dict(row, roughness=1.1)]}, "Use roughness 0..1 or orm"),
            ({"parts": [dict(row, roughness=.5, orm=0)], "sources": ["$map"]}, "Use roughness 0..1 or orm"),
            ({"parts": [dict(row, relief=-1.1)]}, "Use relief -1..1 or height"),
            ({"parts": [dict(row, relief=.5, height=0)], "sources": ["$map"]}, "Use relief -1..1 or height"),
            ({"parts": [dict(row, bounds=[.3, .3, 0, 1])]},
             "Use normalized bounds [top left, top right, bottom left, bottom right]"),
            ({"parts": [dict(row, bounds=[0, 1.2, 0, 1])]},
             "Use normalized bounds [top left, top right, bottom left, bottom right]"),
            ({"parts": [dict(row, bounds=[0, 1, 0, 1.2])]},
             "Use normalized bounds [top left, top right, bottom left, bottom right]"),
            ({"parts": [dict(row, feather=[0, 1.1])]}, "Use feather [horizontal, vertical] in 0..1"),
            ({"parts": [dict(row, levels=[.5, .5])]}, "levels requires distinct black and white values in 0..1"),
            ({"roughness_range": [0, 1.1]}, "roughness_range must be [min, max] in [0, 1] with min <= max"),
            ({"pack": ["absent.r", 0, 1]}, "pack expects a supplied map.channel, !map.channel or 0..1"),
        ):
            with self.subTest(options=options), self.assertRaises(ValueError) as error:
                plan.validate({**step, **options})
            self.assertEqual(str(error.exception), diagnostic)
        touching = [row, {"id": "right", "rect": [9, 2, 3, 3]}, {"id": "below", "rect": [2, 9, 3, 3]}]
        plan.validate({**step, "parts": touching})
        plan.validate({**step, "parts": touching[::-1]})
        plan.validate({**step, "pack": ["normal.r", "ao.r", "roughness.r"]})

    def test_validates_capture_and_sheet_layout_modes(self):
        step = registry.normalize({"kind": "materialset", "mode": "pbr", "size": 64})
        lights = {"input": "$first", "views": ["$second", "$third"],
                  "lights": [[0, 0, 1], [0, 1, 1], [1, 0, 1]]}
        with self.assertRaisesRegex(ValueError, "^Keep measured albedo separate from palette mapping$"):
            plan.validate({**step, **lights, "palette": ["#123456"]})
        trim = {**step, "mode": "trim", "padding": 4, "strip_count": 4}
        for option in ({"mask": {"layers": [{"shape": "constant"}]}}, {"feather": [0, 1]}):
            row = {"id": "rail", "rect": [0, 4, 64, 8], **option}
            with self.subTest(option=option), self.assertRaisesRegex(
                ValueError, "^Use full-width trim without decal opacity controls$",
            ):
                plan.validate({**trim, "parts": [row]})
        with self.assertRaisesRegex(ValueError, "^field requires pbr mode$"):
            plan.validate({**trim, "field": {"layers": [{"shape": "constant"}]}})
        plan.validate({**step, "field": {"layers": [{"shape": "alpha"}]}, "input": "$map"})
        plan.validate(trim)

        decal = {**step, "mode": "decal", "size": 72, "decal_count": 6, "padding": 8}
        plan.validate(decal)
        with self.assertRaisesRegex(ValueError, "^decal_count and padding leave insufficient cell size in decal atlas$"):
            plan.validate({**decal, "size": 69})

    def test_stripe_metallic_covers_every_row(self):
        with tempfile.TemporaryDirectory() as tmp:
            for scale, wrap in [(3, True), (5, False)]:
                dest = Path(tmp) / str(scale)
                self._render(dest, mode="pbr", pattern="stripes", scale=scale, metallic=.7, tileable=wrap)
                with Image.open(dest / "orm.png") as packed, Image.open(dest / "metallic.png") as metal:
                    self.assertEqual(packed.size, (64, 64))
                    rows = np.asarray(metal)
                    np.testing.assert_array_equal(rows, np.asarray(packed)[:, :, 2])
                    np.testing.assert_array_equal(np.ptp(rows, axis=0), 0)
                    self.assertGreater(np.ptp(rows), 0)

    def test_pbr_trim_decal_and_input_invariants(self):
        mod = registry.run_module("materialset")
        spec = registry.PLUGINS["materialset"]
        scratch = ROOT / "data/artpipe/tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as tmp:
            base = Path(tmp)
            for mode, extra in (
                ("pbr", {"pattern": "bricks", "scale": 4, "max_seam_delta": 0.05}),
                ("trim", {"strip_count": 4, "padding": 4, "uv_origin": "top-left", "max_seam_delta": 0.08}),
                ("decal", {"decal_count": 6, "padding": 4, "normal_convention": "directx"}),
            ):
                with self.subTest(mode=mode):
                    dest = base / mode
                    step = registry.normalize({
                        "id": f"m_{mode}",
                        "kind": "materialset",
                        "seed": 17,
                        "mode": mode,
                        "size": 128,
                        **extra,
                    })
                    primary = mod.run(step, dest, lambda p: Path(p), None)
                    for leaf in spec["outputs"]:
                        self.assertTrue((dest / leaf).is_file(), f"missing {leaf}")
                    gates = acceptance.Gates(step, {})
                    gates.inspect(primary, solid=False)
                    gates.measure(spec, mod, primary)

                    # Verify ORM matches individual AO/Roughness/Metallic channels byte-for-byte
                    orm = np.asarray(Image.open(dest / "orm.png"))
                    ao = np.asarray(Image.open(dest / "ao.png"))
                    rough = np.asarray(Image.open(dest / "roughness.png"))
                    metal = np.asarray(Image.open(dest / "metallic.png"))
                    self.assertTrue(np.array_equal(orm[:, :, 0], ao))
                    self.assertTrue(np.array_equal(orm[:, :, 1], rough))
                    self.assertTrue(np.array_equal(orm[:, :, 2], metal))

            # Verify input image tiling via visual.tile
            src = base / "src.png"
            grad = np.linspace(40, 220, 64, dtype=np.uint8)
            img_arr = np.stack((np.tile(grad, (64, 1)), np.tile(grad[:, None], (1, 64)), np.full((64, 64), 120, dtype=np.uint8)), axis=-1)
            Image.fromarray(img_arr, mode="RGB").save(src)
            step_in = registry.normalize({
                "id": "m_in",
                "kind": "materialset",
                "seed": 5,
                "mode": "pbr",
                "size": 64,
                "input": str(src),
                "tileable": True,
                "max_seam_delta": 0.05,
            })
            out_in = mod.run(step_in, base / "from_input", lambda p: Path(p), None)
            rep = json.loads(out_in.read_text(encoding="utf-8"))
            self.assertTrue(rep["input_used"])
            self.assertLessEqual(rep["metrics"]["seam_delta"], 0.05)


class PatternTests(unittest.TestCase):
    def test_a_pattern_that_nothing_draws_is_said_at_planning(self):
        for mode, more, said in (("trim", {}, "trim mode"), ("decal", {}, "decal mode"), ("pbr", {"field": {"layers": [{"shape": "wave"}]}}, "beside field"),
                                 ("pbr", {}, None)):
            with self.subTest(mode=mode, more=more):
                warnings = " ".join(main.plan({"goal": "materialset", "mode": mode, "pattern": "hex", "seed": 1, **more}).get("warnings", ()))
                self.assertEqual("pattern hex draws nothing" in warnings, said is not None)
                self.assertIn(said or "", warnings)

    def test_boards_are_long(self):
        for scale in (2, 4, 6, 8):
            with self.subTest(scale=scale):
                gap = material._pattern_fields("planks", 480, scale, np.random.default_rng(1))[1] > .5
                rows = int((np.diff((gap.mean(axis=1) > .9).astype(int)) == 1).sum())
                line = np.concatenate([gap[(gap.mean(axis=1) < .5)][0]] * 2)
                starts = np.nonzero(np.diff(line.astype(int)) == 1)[0]
                self.assertGreaterEqual(np.diff(starts).max() / (480 / max(rows, 1)), 5)
                self.assertLess(line.mean(), .06)       # and end in a joint, not in a brick's mortar


class MaterialOutputTests(unittest.TestCase):
    def setUp(self):
        scratch = ROOT / "data/artpipe/tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        temp = tempfile.TemporaryDirectory(dir=scratch)
        self.addCleanup(temp.cleanup)
        self.dest = Path(temp.name)

    def render(self, **options):
        step = registry.normalize(dict({
            "kind": "materialset", "id": "maps", "seed": 91, "size": 64, "padding": 2, "scale": 3,
            "texels_per_meter": 32, "roughness_range": [.07, .61], "metallic": .23,
        }, **options))
        registry.validate(step)
        primary = material.run(step, self.dest, lambda name: self.dest / name, None)
        return step, primary, json.loads(primary.read_text())

    def pixel(self, name, point):
        with Image.open(self.dest / f"{name}.png") as image:
            return image.getpixel(point)

    def test_seeded_pattern_height_and_surface_weight_fields(self):
        means = {
            "noise": (.500289558, .142274706, .549599347), "bricks": (.622809310, .360177176, .515353491),
            "tiles": (.663547319, .294531250, .515353491), "planks": (.728708388, .169421387, .433921531),
            "hex": (.729144550, .202521368, .508445434), "voronoi": (.575264627, .360600021, .315745345),
            "stripes": (.544959935, .500000000, .549599347),
        }
        for pattern, expected in means.items():
            with self.subTest(pattern=pattern):
                fields = material._pattern_fields(pattern, 64, 1, np.random.default_rng(91))
                self.assertEqual([field.shape for field in fields], [(64, 64)] * 3)
                np.testing.assert_allclose([float(field.mean()) for field in fields], expected, atol=1e-9, rtol=0)
        # Cracks keep one width, however close two stones have their centres: no 9 texel patch is all crack.
        joint = material._pattern_fields("voronoi", 256, 7, np.random.default_rng(91))[1]
        self.assertFalse(np.lib.stride_tricks.sliding_window_view(joint > .5, (9, 9)).all(axis=(2, 3)).any())
        planks = material._pattern_fields("planks", 64, 5, np.random.default_rng(91))
        np.testing.assert_allclose([float(field.mean()) for field in planks],
                                   [.738078189, .161163330, .447895678], atol=1e-9, rtol=0)
        self.assertAlmostEqual(planks[2][35, 10], .727496073, places=8)

    def test_hexagons_of_an_odd_scale_meet_at_the_edge_as_they_do_inside(self):
        for scale in (3, 4, 7):
            with self.subTest(scale=scale):
                joint = material._pattern_fields("hex", 240, scale, np.random.default_rng(3))[1]
                self.assertLess(joint[[0, -1]].mean(axis=1).max(), .8)  # a row that is all joint is a cut through the cells

    def test_generated_colour_keeps_the_joints_of_the_height_map_up_to_the_border(self):
        for pattern in ("planks", "bricks"):
            self.render(mode="pbr", pattern=pattern, scale=7, size=256, base_color="#39E42B", accent_color="#6D11B6")
            colour = np.asarray(Image.open(self.dest / "albedo.png"))[..., 1].astype(int)
            height = np.asarray(Image.open(self.dest / "height.png")).astype(int)
            joint, border = height < 90, np.ones_like(height, bool)
            border[24:-24, 24:-24] = False
            self.assertLess(colour[joint & border].max(), 90, pattern)
            self.assertGreater(colour[(height > 160) & border].min(), 130, pattern)

    def test_pbr_map_channels_metadata_and_vertical_seam_measurement(self):
        step, primary, report = self.render(mode="pbr", pattern="bricks", tileable=False, uv_origin="top-left")
        conventions = report["conventions"]
        self.assertEqual(conventions["alpha"], "opaque")
        self.assertEqual(conventions["uv_axes"], "+U right, +V down")
        self.assertEqual(conventions["color_spaces"]["albedo"], "sRGB")
        self.assertEqual(conventions["physical_size_m"], [2., 2.])
        self.assertEqual(report["metrics"], {"seam_delta": 0., "region_count": 1, "roughness_mean": .3041,
                                             "metallic_mean": .1729, "ao_mean": .7672})
        self.assertEqual(report["files"]["ao"], "ao.png")
        self.assertEqual(self.pixel("height", (36, 23)), 210)
        self.assertEqual(self.pixel("albedo", (36, 23)), (138, 132, 122))
        self.assertEqual(self.pixel("normal", (36, 23)), (125, 210, 224))
        self.assertEqual(self.pixel("orm", (36, 23)), (255, 43, 56))
        layout = self.dest / "uv_layout.json"
        self.assertTrue(layout.read_bytes().endswith(b"\n"))
        uv = json.loads(layout.read_text())
        self.assertEqual((uv["size"], uv["uv_origin"], uv["wrap_mode"]), ([64, 64], "top-left", {"u": "clamp", "v": "clamp"}))
        self.assertEqual(material.measure(step, primary), {"maps_aligned": True, "uv_valid": True, "seam_delta": 0.0})
        edge = np.broadcast_to(np.array([0, 51], dtype=np.uint8)[:, None, None], (2, 3, 3))
        self.assertEqual(material._seam_delta(edge, wrap_u=True, wrap_v=False), 0.0)
        self.assertEqual(material._seam_delta(edge, wrap_u=False, wrap_v=True), .2)
        Image.new("RGBA", (8, 8), (45, 111, 180, 170)).save(self.dest / "input.png")
        self.render(mode="pbr", input="input.png", tileable=False)
        self.assertEqual(self.pixel("albedo", (10, 16)), (45, 111, 180))
        self.assertEqual(self.pixel("orm", (10, 16)), (255, 100, 59))

    def test_tile_wrap_survives_denied_temporary_file_cleanup(self):
        real_cleanup = material.shutil.rmtree

        def cleanup(path, *, ignore_errors=False):
            if Path(path) == self.dest / "_tile_tmp":
                if not ignore_errors:
                    raise PermissionError("temporary tile is held open")
                return
            real_cleanup(path, ignore_errors=ignore_errors)

        with patch.object(material.shutil, "rmtree", side_effect=cleanup):
            _, _, report = self.render(mode="pbr", pattern="noise", tileable=True)
        self.assertTrue(report["tileable"])
        self.assertEqual(report["conventions"]["wrap_mode"], {"u": "repeat", "v": "repeat"})
        self.assertEqual(report["metrics"]["seam_delta"], 0.)

    def test_trim_profiles_uv_padding_and_preview_stripes(self):
        _, _, report = self.render(mode="trim", strip_count=6, size=128, uv_origin="top-left")
        self.assertTrue(report["tileable"])
        self.assertEqual(report["metrics"], {"seam_delta": .00432, "region_count": 6, "roughness_mean": .3939,
                                             "metallic_mean": .2007, "ao_mean": .8444})
        uv = json.loads((self.dest / "uv_layout.json").read_text())
        self.assertEqual(uv["wrap_mode"], {"u": "repeat", "v": "clamp"})
        self.assertEqual([reg["profile"] for reg in uv["regions"]], [
            "bevel_panel", "grooves", "rivet_band", "molding", "fluted", "step_trim",
        ])
        self.assertEqual([reg["pixel_rect"] for reg in uv["regions"]], [
            [0, 2, 128, 17], [0, 23, 128, 18], [0, 45, 128, 17], [0, 66, 128, 17], [0, 87, 128, 18], [0, 109, 128, 17],
        ])
        self.assertEqual(uv["regions"][1]["uv_rect"], [0., .179688, 1., .320312])
        self.assertEqual(uv["regions"][1]["physical_size_m"], [4., .5625])
        with Image.open(self.dest / "height.png") as image:
            height = np.asarray(image)
            self.assertEqual(int(height.sum()), 2388550)
            for _, y, _, rows in (r["pixel_rect"] for r in uv["regions"]):
                np.testing.assert_array_equal(height[y - 2], height[y])
                np.testing.assert_array_equal(height[y + rows + 1], height[y + rows - 1])
        self.assertEqual(self.pixel("preview", (511, 46)), (245, 200, 70))
        self.assertEqual(self.pixel("preview", (0, 46)), (245, 200, 70))
        self.assertEqual(self.pixel("preview", (300, 111)), self.pixel("preview", (44, 111)))
        self.assertEqual(self.pixel("albedo", (24, 50)), (130, 123, 114))
        _, _, coarse = self.render(mode="trim", strip_count=6, size=128, scale=1)
        self.assertEqual(coarse["metrics"]["ao_mean"], .8491)
        self.assertEqual(self.pixel("height", (12, 51)), 184)

        Image.new("RGBA", (8, 8), (75, 100, 150, 255)).save(self.dest / "input.png")
        self.render(mode="trim", strip_count=6, size=128, input="input.png")
        self.assertEqual(self.pixel("albedo", (1, 2)), (63, 84, 125))

    def test_decal_layout_alpha_and_surface_totals(self):
        step, primary, report = self.render(mode="decal", decal_count=6, normal_convention="directx")
        self.assertFalse(report["tileable"])
        self.assertEqual(report["conventions"]["wrap_mode"], {"u": "clamp", "v": "clamp"})
        self.assertEqual(report["conventions"]["alpha"], "straight")
        self.assertEqual(report["conventions"]["normal_y_axis"], "+Y down")
        self.assertEqual(report["metrics"], {"seam_delta": 0., "region_count": 6, "roughness_mean": .5395,
                                             "metallic_mean": .0852, "ao_mean": .9522})
        uv = json.loads((self.dest / "uv_layout.json").read_text())
        self.assertEqual(uv["regions"][0], {
            "id": "decal_0", "kind": "decal", "shape": "plate", "pixel_rect": [2, 2, 17, 28],
            "uv_rect": [.03125, .53125, .296875, .96875], "wrap": {"u": "clamp", "v": "clamp"},
            "padding_px": 2, "physical_size_m": [.53125, .875],
        })
        for name, expected in (("height", 559423), ("albedo", [294585, 279470, 259570, 281605]),
                               ("orm", [994539, 563459, 88986])):
            with self.subTest(name=name), Image.open(self.dest / f"{name}.png") as image:
                self.assertEqual(np.asarray(image).sum(axis=(0, 1)).tolist(), expected)
        self.assertEqual(self.pixel("albedo", (1, 2)), (119, 113, 105, 0))
        self.assertEqual(self.pixel("preview", (1, 2)), (165, 165, 165))
        Image.new("RGBA", (64, 62), "red").save(self.dest / "albedo.png")
        self.assertFalse(material.measure(step, primary)["maps_aligned"])
        Image.new("RGB", (64, 64), "red").save(self.dest / "albedo.png")
        self.assertFalse(material.measure(step, primary)["maps_aligned"])

        Image.new("RGBA", (7, 5), (45, 111, 180, 170)).save(self.dest / "input.png")
        self.render(mode="decal", decal_count=6, input="input.png")
        self.assertEqual(self.pixel("albedo", (10, 16)), (45, 111, 180, 170))
        self.assertEqual(self.pixel("height", (10, 16)), 110)
        self.assertEqual(self.pixel("orm", (10, 16)), (249, 119, 59))
        self.render(mode="decal", decal_count=3, size=110)
        self.assertEqual(self.pixel("albedo", (82, 9)), (140, 133, 123, 255))
        self.assertEqual(self.pixel("albedo", (82, 10)), (80, 76, 72, 255))

    def test_field_and_capture_supply_relief_and_packed_channels(self):
        pack = ["orm.b", "!orm.g", "normal.r", 1]
        _, _, field = self.render(mode="pbr", tileable=False, pack=pack,
                                  field={"layers": [{"shape": "constant", "amount": .4}],
                                         "stops": [[0, "#204060"], [1, "#204060"]]})
        self.assertEqual(field["pattern"], "field")
        self.assertEqual(field["field"], {
            axis: {"mean_step": 0.0, "wrap_step": 0.0, "wrap_slope_change": 0.0} for axis in ("x", "y")
        })
        self.assertFalse(field["tileable"])
        self.assertEqual(field["files"]["packed"], "packed.png")
        self.assertEqual(field["conventions"]["packed"], pack)
        self.assertEqual(self.pixel("albedo", (3, 5)), (32, 64, 96))
        self.assertEqual(self.pixel("height", (3, 5)), 102)
        self.assertEqual(self.pixel("packed", (3, 5)), (59, 155, 128, 255))

        def capture(step, dest, resolve, resize):
            rgb = resize(np.tile(np.array([50, 100, 150], dtype=np.uint8), (9, 11, 1)))
            normal = np.tile(np.array([140, 120, 220], dtype=np.uint8), (64, 64, 1))
            return rgb, normal, np.full((64, 64), .25), {"sample_count": 3}

        with patch.object(surface_capture, "solve", side_effect=capture):
            _, _, measured = self.render(mode="pbr", input="front.png", views=["left.png", "right.png"],
                                         lights=[[0, 0, 1], [1, 0, 1], [0, 1, 1]])
        self.assertEqual(measured["pattern"], "measured")
        self.assertEqual(measured["capture"], {"sample_count": 3})
        self.assertEqual(measured["files"]["known"], "known.png")
        self.assertEqual(self.pixel("albedo", (3, 5)), (50, 100, 150))
        self.assertEqual(self.pixel("normal", (3, 5)), (140, 120, 220))
        self.assertEqual(self.pixel("orm", (3, 5)), (255, 121, 59))

    def test_uv_accepts_shared_edges_but_rejects_overlap_and_bad_axes(self):
        step, primary, _ = self.render(mode="pbr", pattern="noise", tileable=False)
        layout = self.dest / "uv_layout.json"
        first = [0., 0., .5, 1.]
        for second, valid in (([.5, 0., 1., 1.], True), ([.49, 0., 1., 1.], False),
                              ([.6, 1., 1., .5], False), ([.6, 0., .5, 1.], False)):
            with self.subTest(rect=second):
                layout.write_text(json.dumps({"regions": [{"uv_rect": first}, {"uv_rect": second}]}))
                self.assertEqual(material.measure(step, primary)["uv_valid"], valid)
        layout.write_text(json.dumps({"regions": [{"uv_rect": [0., 0., 1., .5 + 1e-6]},
                                                   {"uv_rect": [0., .5, 1., 1.]}]}))
        self.assertTrue(material.measure(step, primary)["uv_valid"])


if __name__ == "__main__":
    unittest.main()
