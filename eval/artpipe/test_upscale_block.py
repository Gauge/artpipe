"""Fast deterministic unit tests for building block 7 (upscale): the engine choice, the CPU engines, alpha-safe
model input and the bench's checks (each fails on a known-bad output and passes on a clean one)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT / "eval/artpipe/blocks/upscale"), str(ROOT / "eval/artpipe/blocks"), str(ROOT / "tools/artpipe")):
    # Keep production modules ahead of same-named benchmark packages such as vectorise.
    sys.path.insert(0, _p)

import uplants
import umetrics as M
import upscale


def _image(w=48, h=40, alpha=False, seed=3):
    """Smooth gradient with a bright disc: edges, a flat area and (optionally) a soft-edged cutout."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rgb = np.stack([60 + xx * 2, 90 + yy * 2, np.full_like(xx, 120)], -1)
    rgb[(xx - w / 2) ** 2 + (yy - h / 2) ** 2 < (h / 4) ** 2] = (230, 200, 40)
    rgb[:8, :16] = 128  # flat patch
    a = np.full((h, w), 255.0, np.float32)
    if alpha:
        d = np.sqrt((xx - w / 2) ** 2 + (yy - h / 2) ** 2)
        a = np.clip((h / 2.2 - d) * 40, 0, 255)
        rgb = np.where(a[..., None] > 0, rgb, rng.integers(0, 255, rgb.shape))
    return np.dstack([np.clip(rgb, 0, 255), a]).astype(np.uint8)


SPRITE = np.zeros((8, 8, 4), np.uint8)
SPRITE[2:6, 2:6] = (200, 30, 30, 255)


def _up(lr, s, engine):
    return np.asarray(upscale.resample(Image.fromarray(lr, "RGBA"), (lr.shape[1] * s, lr.shape[0] * s), engine))


class EngineChoiceTests(unittest.TestCase):
    def test_validate_rejects_bad_options(self):
        for bad in ({"method": "bogus"}, {"style": "unknown"}, {"scale": 0}, {"scale": 99},
                    {"method": "nearest", "scale": 2.5}, {"method": "lanczos", "tile_size": 128}):
            with self.assertRaises(ValueError, msg=bad):
                upscale.validate(bad)
        upscale.validate({"method": "nearest", "scale": 3})
        upscale.validate({"method": "esrgan", "tile_size": 128, "overlap": 16})

    def test_auto_enlarges_with_the_learned_model_and_keeps_sprites_and_shrinks(self):
        for step in ({}, {"scale": 3}, {"scale": 1.5}, {"target": [100, 90]}, {"style": "photoreal"}):
            self.assertEqual(upscale.resolve_engine(step, _image())[0], "esrgan", step)
            self.assertEqual(upscale.variant_of(step), upscale.DEFAULT_VARIANT)
            self.assertFalse(upscale.cpu_engine(step))
        for step in ({"scale": 1}, {"scale": .5}, {"target": [20, 20]}):
            self.assertEqual(upscale.resolve_engine(step, _image()), ("lanczos", "not larger"))
        self.assertTrue(upscale.cpu_engine({"scale": .5}))
        self.assertEqual(upscale.resolve_engine({"scale": 4}, SPRITE)[0], "nearest")
        self.assertEqual(upscale.resolve_engine({"scale": 4, "style": "pixel_art"}, SPRITE)[0], "nearest")
        self.assertEqual(upscale.resolve_engine({"scale": 2.5}, SPRITE), ("lanczos", "uneven sprite"))
        for step in ({"method": "lanczos"}, {"method": "bicubic"}, {"method": "nearest"}, {"method": "esrgan"}):
            self.assertEqual(upscale.resolve_engine(step, SPRITE), (step["method"], "requested"))
        self.assertEqual(upscale.resolve_engine({"tile_size": 128}, SPRITE)[0], "esrgan")
        with patch.object(upscale, "MAX_MODEL_PIXELS", 48 * 40 * 15):
            self.assertEqual(upscale.resolve_engine({}, _image()), ("lanczos", "too large"))
        with patch.object(upscale, "MAX_MODEL_PIXELS", 48 * 40 * 100):
            self.assertEqual(upscale.passes({"scale": 8}, 8, (48, 40)), (1, 4))
            self.assertEqual(upscale.passes({"scale": 8, "method": "esrgan"}, 8, (48, 40)), (2, 16))

    def test_only_the_picture_decides_and_a_missing_model_stops_with_the_other_ways(self):
        import model_profiles
        import ways
        with patch.object(model_profiles, "installed", return_value=False):
            self.assertEqual(upscale.resolve_engine({}, _image())[0], "esrgan")
            self.assertFalse(upscale.cpu_engine({}))
        with patch.object(ways, "to_install", return_value=None), self.assertRaises(ways.CannotRun) as stopped:
            ways.require_card([{"id": "big", "kind": "upscale", "input": "in.png"}], {}, [])
        self.assertIn("no GPU detected", str(stopped.exception))
        self.assertIn("method=lanczos", str(stopped.exception))
        ways.require_card([{"id": "big", "kind": "upscale", "input": "in.png", "method": "lanczos"}], {}, [])

    def test_sprites_are_seen_in_the_picture(self):
        rng = np.random.default_rng(1)
        many = np.dstack([rng.integers(0, 255, (12, 12, 3)), np.full((12, 12), 255)]).astype(np.uint8)
        self.assertFalse(upscale.is_sprite(many))
        self.assertTrue(upscale.is_sprite(many, {"style": "pixel_art"}))    # 144 colours, and the caller says what it is
        self.assertTrue(upscale.is_sprite(many.repeat(3, 0).repeat(3, 1)))
        self.assertFalse(upscale.is_sprite(_image(alpha=True)))
        # Flat-vector 2-colour diagonal art must NOT be misclassified as pixel art.
        yy, xx = np.mgrid[0:256, 0:256]
        vec = np.where((xx > yy)[..., None], np.array([20, 60, 180, 255], np.uint8), np.array([240, 240, 240, 255], np.uint8))
        self.assertFalse(upscale.is_sprite(vec))
        self.assertEqual(upscale.resolve_engine({"scale": 2}, vec)[0], "esrgan")
        self.assertEqual(upscale.resolve_engine({"scale": 2, "style": "pixel_art"}, vec)[0], "nearest")

    def test_the_plan_names_the_engine_of_a_picture_it_can_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            Image.fromarray(SPRITE).save(tmp / "sprite.png")
            Image.fromarray(_image()).save(tmp / "photo.png")
            for step, method in (({"input": "sprite.png"}, "nearest"), ({"input": "photo.png"}, None),
                                 ({"input": "photo.png", "target": [24, 20]}, "lanczos"), ({"input": "@draw"}, None),
                                 ({"input": "sprite.png", "method": "bicubic"}, "bicubic"), ({"input": "gone.png"}, None)):
                upscale.choose_way(step, lambda p: tmp / p)
                self.assertEqual(step.get("method"), method, step)
            # Corrupt existing inputs fail fast instead of being silently swallowed during planning.
            (tmp / "bad.png").write_bytes(b"not a png")
            (tmp / "bad.json").write_text("{corrupt", encoding="utf-8")
            with self.assertRaises(ValueError):
                upscale.choose_way({"input": "bad.png"}, lambda p: tmp / p)
            with self.assertRaises(ValueError):
                upscale.planned_method({"input": "bad.png", "scale": 2}, {}, lambda p: tmp / p)
            from capabilities.pixelicon import plan as pix_plan
            from capabilities.relight import plan as rel_plan
            with patch("paths.code_root", tmp), patch("paths.runtime_home", tmp):
                with self.assertRaises(ValueError):
                    pix_plan.plan_notes({"id": "p", "engine": "pixelize", "input": "bad.png"})
                self.assertEqual(pix_plan.plan_notes({"id": "p", "engine": "pixelize", "input": "missing.png"}), [])
            with self.assertRaises(ValueError):
                rel_plan.classify({"input": "bad.json"}, [], lambda p: tmp / p)
            self.assertEqual(rel_plan.classify({"input": "missing.json"}, [], lambda p: tmp / p)["input"], "missing.json")

    def test_style_hint_reads_the_table(self):
        self.assertEqual(upscale.variant_of({"style": "line_art"}), "upscale")
        self.assertEqual(upscale.variant_of({"style": "cel_anime"}), "hfa2k-plksr")
        self.assertEqual(upscale.variant_of({"style": "cel_anime", "variant": "animesharp-rcan"}), "animesharp-rcan")
        self.assertEqual(upscale.variant_of({"style": "cel_anime", "method": "lanczos"}), "upscale")
        self.assertEqual(upscale.variant_of({"method": "esrgan"}), "upscale")

    def test_cpu_steps_take_no_gpu(self):
        self.assertTrue(upscale.cpu_engine({"method": "lanczos"}))
        self.assertFalse(upscale.cpu_engine({"method": "esrgan"}))
        self.assertFalse(upscale.cpu_engine({"method": "auto"}))
        self.assertFalse(upscale.cpu_engine({"method": "auto", "tile_size": 128}))

    def test_an_exact_target_needs_no_tiles(self):
        import refine
        refine.validate({"kind": "upscale", "target": [300, 200]})
        for bad in ({"kind": "upscale", "target": [300, 0]}, {"kind": "upscale", "target": [300, 200], "scale": 2},
                    {"kind": "upscale", "overlap": 8}, {"kind": "repair", "target": [300, 200]}):
            with self.assertRaises(ValueError, msg=bad):
                refine.validate(bad)


class VariantTests(unittest.TestCase):
    def test_variant_selects_the_model_and_the_pass_count(self):
        self.assertEqual(upscale.passes({}, 2), (1, 4))
        self.assertEqual(upscale.passes({"variant": "animesharp-rcan"}, 2), (1, 2))
        self.assertEqual(upscale.passes({"variant": "animesharp-rcan"}, 4), (2, 4))
        self.assertEqual(upscale.passes({"variant": "animesharp-rcan"}, 3), (2, 4))
        self.assertEqual(upscale.resolve_engine({"variant": "hfa2k-plksr"}, None)[0], "esrgan")
        self.assertFalse(upscale.cpu_engine({"variant": "hfa2k-plksr"}))

    def test_plan_honours_single_dimension_and_pixel_art_for_upstream_input(self):
        draw = {"id": "draw", "kind": "image", "width": 4608, "prompt": "Stone cottage"}
        step = {"kind": "upscale", "input": "@draw", "scale": 2}
        answer = upscale.planned_method(step, {"draw": draw}, None)
        self.assertEqual(answer["source_size"], [4608, 1024])
        self.assertEqual(answer["method"], "lanczos")
        self.assertEqual(answer["if_pixel_art"], "nearest")

    def test_plain_resize_of_known_drawing_needs_no_model_in_plan_or_doctor(self):
        import main
        import test_ways
        import comfy_env
        for side, opts in ((2240, {"scale": 4}), (1024, {"target": [512, 512]})):
            doc = {"steps": [{"kind": "image", "id": "draw", "engine": "klein", "steps": 4, "sampler": "euler", "scheduler": "simple", "size": side, "prompt": "A cottage"},
                             {"kind": "upscale", "id": "up", "input": "@draw", **opts}]}
            with patch.object(main, "diagnostic_hardware", return_value=test_ways.machine(0)), \
                    patch.object(main, "api", side_effect=ConnectionError("offline")), \
                    patch.object(main.art_config, "endpoint_probes", return_value={}), \
                    patch.object(comfy_env, "verify", return_value={"ok": True}):
                plan = main.plan(doc)
                steps = main.validate(json.loads(json.dumps({"steps": plan["steps"]})))["steps"]
                doctor = main.doctor(False, steps=steps)
            for answer in (plan, doctor):
                self.assertEqual(answer["runnability"][-1]["vram_mib"], 0)
            self.assertNotIn(upscale.DEFAULT_VARIANT, plan["engine_licenses"])
            self.assertEqual(plan["upscale_methods"]["up"]["method"], "lanczos")
            self.assertEqual(upscale.resolve_engine(steps[-1], SPRITE)[0], "nearest")

    def test_run_keeps_the_cpu_choice_for_a_known_shrink(self):
        import installation
        import main
        import steer
        with tempfile.TemporaryDirectory() as tmp, patch.object(main, "ROOT", Path(tmp)):
            Image.new("RGB", (128, 128), "blue").save(Path(tmp) / "in.png")
            doc = {"steps": [{"kind": "recolour", "id": "a", "input": "in.png", "shift": [10, 0, 0]},
                             {"kind": "upscale", "id": "b", "input": "@a", "target": [64, 64]}]}
            with patch.object(installation, "Plan", side_effect=RuntimeError("inventory")) as inventory, \
                    self.assertRaisesRegex(RuntimeError, "inventory"):
                main.run(doc)
            self.assertEqual(steer.resources(inventory.call_args.args[2]), ["cpu"])
            doc["steps"][1]["target"] = [256, 256]
            self.assertIn("comfy/upscale", steer.resources(main.validate(doc)["steps"]))

    def test_plan_names_auto_upscale_method_and_guide_states_input_limit(self):
        import main

        normal = main.plan({"steps": [
            {"id": "draw", "kind": "image", "engine": "klein", "steps": 4, "sampler": "euler", "scheduler": "simple", "size": [1024, 1024], "prompt": "Stone cottage"},
            {"id": "up", "kind": "upscale", "input": "@draw", "scale": 4, "method": "auto"},
        ]})
        self.assertEqual(normal["upscale_methods"]["up"]["method"], "esrgan")
        self.assertEqual(normal["upscale_methods"]["up"]["variant"], upscale.DEFAULT_VARIANT)
        self.assertEqual(normal["upscale_methods"]["up"]["source_size"], [1024, 1024])
        self.assertEqual(normal["upscale_methods"]["up"]["target_size"], [4096, 4096])

        huge = main.plan({"steps": [
            {"id": "draw", "kind": "image", "engine": "klein", "steps": 4, "sampler": "euler", "scheduler": "simple", "size": [2240, 2240], "prompt": "Stone cottage"},
            {"id": "up", "kind": "upscale", "input": "@draw", "scale": 4, "method": "auto"},
        ]})
        self.assertEqual(huge["upscale_methods"]["up"]["method"], "lanczos")
        self.assertEqual(huge["upscale_methods"]["up"]["reason"], "too large")
        self.assertTrue(any("too large for one model pass" in w for w in huge.get("warnings", ())))

        scratch = ROOT / "data/artpipe/tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as tmp:
            root = Path(tmp)
            Image.fromarray(SPRITE).save(root / "sprite.png")
            with patch.object(main, "ROOT", root), patch.object(main, "OUT", root / "output/artpipe"):
                pix = main.plan({"goal": "upscale", "input": "sprite.png", "scale": 4})
            self.assertEqual(pix["upscale_methods"]["asset"]["method"], "nearest")

        guide = (ROOT / "docs/artpipe/kinds/upscale.md").read_text(encoding="utf-8")
        self.assertIn("input", guide[guide.index("2100") - 80:guide.index("2100") + 80].lower())
        self.assertIn("upscale_methods", guide)

    def test_style_defaults_use_commercial_weights_only(self):
        # Project decision: non-commercial profiles (animesharp-rcan) are opt-in through `variant`, never a default.
        lock = json.loads((ROOT / "workflows/artpipe/model-terms.lock.json").read_text())
        component = {"upscale": "realesrgan-x4plus"}
        defaults = set(upscale.STYLE_VARIANT.values()) | {upscale.DEFAULT_VARIANT}
        for profile in defaults:
            terms = lock["components"][component.get(profile, f"upscale.{profile}")]["terms"]
            self.assertEqual(lock["terms"][terms]["commercial_use"], "yes", profile)
        self.assertNotIn("animesharp-rcan", defaults)

    def test_validate_variant(self):
        upscale.validate({"method": "esrgan", "variant": "hfa2k-plksr", "tile_size": 128})
        for bad in ({"variant": "nope"}, {"method": "lanczos", "variant": "hfa2k-plksr"},
                    {"method": "esrgan", "variant": "animesharp-rcan", "tile_size": 128}):
            with self.assertRaises(ValueError, msg=bad):
                upscale.validate(bad)


class AnchorTests(unittest.TestCase):
    def test_model_failure_is_reported_before_anchoring(self):
        import visual

        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            source, raw = dest / "input.png", dest / "pass-01.png"
            Image.fromarray(_image()).save(source)
            step = {"kind": "upscale", "input": str(source), "method": "esrgan", "scale": 2}
            for mode, colour, size, message in (("RGB", "black", (96, 80), "black"),
                                                ("RGBA", (0, 0, 0, 255), (96, 80), "black"),
                                                ("RGBA", (30, 40, 50, 0), (96, 80), "transparent"),
                                                ("RGB", "blue", (3, 4), "size")):
                with self.subTest(message=message):
                    Image.new(mode, size, colour).save(raw)
                    visual.visual(step, dest, Path, lambda graph: raw)
                    self.assertIn(message, " ".join(upscale.warnings(dest)))

    def test_anchor_returns_low_frequencies_to_the_source(self):
        lr = _image(24, 20)
        src = Image.fromarray(lr, "RGBA")
        shifted = Image.fromarray(np.clip(_up(lr, 2, "lanczos")[..., :3].astype(int) + 25, 0, 255).astype(np.uint8))
        fixed = upscale.anchor(shifted, src)
        ref = _up(lr, 2, "lanczos")[..., :3].astype(int)
        self.assertLess(abs(np.asarray(fixed).astype(int) - ref).mean(), abs(np.asarray(shifted).astype(int) - ref).mean() / 4)

    def test_finish_model_resizes_anchors_and_restores_alpha(self):
        lr = _image(24, 20, alpha=True)
        src = Image.fromarray(lr, "RGBA")
        model = Image.fromarray(upscale.bleed(lr)).resize((96, 80), Image.Resampling.BICUBIC)
        out = upscale.finish_model(model, src.getchannel("A"), (48, 40), source=src)
        self.assertEqual(out.size, (48, 40))
        self.assertEqual(np.asarray(out).shape, (40, 48, 4))
        ref = _up(lr, 2, "lanczos")
        self.assertLess(abs(np.asarray(out)[..., 3].astype(int) - ref[..., 3]).max(), 3)

    def test_the_automatic_choice_adds_no_colour_the_source_lacks_nearby(self):
        src = np.full((20, 20, 3), 100, np.uint8)
        src[:, 10:] = 200
        src = Image.fromarray(src)
        model = np.full((40, 40, 3), 100, np.uint8)
        model[:, 20:] = 200         # a crisp edge
        crisp = model.copy()
        model[::2, :10] = 60        # ruled lines in a plain area
        out = np.asarray(upscale.finish_model(Image.fromarray(model), None, (40, 40), within=src))
        self.assertTrue((out == crisp).all())
        self.assertTrue((np.asarray(upscale.finish_model(Image.fromarray(model), None, (40, 40))) == model).all())

    def test_the_edge_of_a_cutout_has_no_rim_from_the_model(self):
        src = np.zeros((20, 20, 4), np.uint8)
        src[4:16, 4:16] = (30, 30, 30, 255)
        src[3, 4:16] = src[16, 4:16] = (200, 200, 200, 90)      # traces of a light background
        src = Image.fromarray(src)
        model = Image.new("RGB", (40, 40), (250, 250, 250))
        smooth = np.asarray(upscale.resample(src, (40, 40), "lanczos")).astype(int)
        out = np.asarray(upscale.finish_model(model, src.getchannel("A"), (40, 40), cutout=src)).astype(int)
        edge = (smooth[..., 3] > 0) & (smooth[..., 3] < 200)
        self.assertTrue((out[edge] == smooth[edge]).all())
        self.assertEqual(tuple(out[20, 20, :3]), (250, 250, 250))       # the inside is the model's
        glass = Image.new("RGBA", (20, 20), (30, 30, 30, 127))      # evenly half-transparent: there is no edge
        out = upscale.finish_model(model, glass.getchannel("A"), (40, 40), cutout=glass)
        self.assertEqual(out.getpixel((20, 20)), (250, 250, 250, 127))

    def test_validate_anchor(self):
        upscale.validate({"method": "esrgan", "anchor": False})
        for bad in ({"method": "esrgan", "anchor": "yes"}, {"method": "lanczos", "anchor": True}):
            with self.assertRaises(ValueError):
                upscale.validate(bad)


class CpuEngineTests(unittest.TestCase):
    def test_nearest_copies_pixels_and_keeps_the_palette(self):
        lr = _image(12, 10)
        out = _up(lr, 3, "nearest")
        self.assertEqual(out.shape, (30, 36, 4))
        self.assertTrue((out[::3, ::3] == lr).all())
        new, multi = M.cell_stats(out, lr, 3)
        self.assertEqual((new, multi), (0.0, 0.0))

    def test_resampling_ignores_colour_hidden_under_alpha_zero(self):
        lr = _image(alpha=True)
        other = lr.copy()
        other[..., :3][lr[..., 3] == 0] = 0
        a, b = _up(lr, 2, "lanczos"), _up(other, 2, "lanczos")
        self.assertEqual(M.hidden_leak(a, b), 0.0)

    def test_run_cpu_writes_the_asked_size_and_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            Image.fromarray(_image(alpha=True), "RGBA").save(tmp / "in.png")
            out = upscale.run_cpu({"input": "in.png", "scale": 2, "method": "lanczos"}, tmp, lambda p: tmp / p, "lanczos")
            with Image.open(out) as im:
                self.assertEqual(im.size, (96, 80))
                self.assertEqual(im.mode, "RGBA")
            self.assertTrue((tmp / "upscale.json").is_file())

    def test_cpu_resize_keeps_16_bit_gray_tones_and_transparency(self):
        with tempfile.TemporaryDirectory() as directory:
            dest = Path(directory)
            samples = np.array([[0, 4096, 32768, 65535]], dtype=np.uint16)
            Image.fromarray(samples).save(dest / "gray.png", transparency=0)
            out = upscale.run_cpu({"input": "gray.png", "scale": 2}, dest, dest.joinpath, "nearest")
            with Image.open(out) as image:
                self.assertEqual(image.size, (8, 2))
                self.assertEqual([image.getpixel((x, 0)) for x in range(0, 8, 2)], [
                    (0, 0, 0, 0), (16, 16, 16, 255), (128, 128, 128, 255), (255, 255, 255, 255),
                ])

    def test_learned_resize_takes_its_tones_from_a_16_bit_gray_source(self):
        import visual
        with tempfile.TemporaryDirectory() as directory:
            dest = Path(directory)
            Image.fromarray(np.full((32, 32), 32768, np.uint16)).save(dest / "gray.png")

            def render(graph):
                Image.new("RGB", (64, 64), (128, 128, 128)).save(dest / "model.png")
                return dest / "model.png"

            step = {"kind": "upscale", "input": "gray.png", "method": "esrgan", "scale": 2}
            out = visual.visual(step, dest, dest.joinpath, render)
            with Image.open(out) as image:
                self.assertEqual(image.convert("L").getextrema(), (128, 128))

    def test_plan_and_cpu_resize_use_display_dimensions_of_local_photo(self):
        with tempfile.TemporaryDirectory() as directory:
            dest = Path(directory)
            original = Image.new("RGB", (24, 16), "blue")
            original.paste("red", (0, 0, 12, 16))
            exif = original.getexif()
            exif[274] = 6
            original.save(dest / "photo.jpg", exif=exif)
            step = {"input": "photo.jpg", "target": [16, 20]}
            plan = upscale.planned_method(step, {}, dest.joinpath)
            self.assertEqual((plan["source_size"], plan["method"]), ([16, 24], "lanczos"))
            out = upscale.run_cpu({"input": "photo.jpg", "scale": 2}, dest, dest.joinpath, "nearest")
            with Image.open(out) as image:
                self.assertEqual(image.size, (32, 48))
                self.assertGreater(image.getpixel((16, 12))[0], 240)
                self.assertGreater(image.getpixel((16, 36))[2], 240)

    def test_bleed_grows_visible_colour_into_hidden_pixels(self):
        a = np.zeros((6, 6, 4), np.uint8)
        a[2:4, 2:4] = (10, 20, 30, 255)
        a[0, 0] = (200, 0, 0, 0)
        out = upscale.bleed(a)
        self.assertTrue((out == (10, 20, 30)).all())
        self.assertTrue((upscale.bleed(np.full((3, 3, 4), 255, np.uint8)) == 255).all())


class CheckTests(unittest.TestCase):
    """Each deciding measure on a clean upscale and on its planted defect."""

    def setUp(self):
        self.lr = _image()
        self.s = 2
        self.clean = _up(self.lr, self.s, "lanczos")
        self.ref = M.lanczos_ref(self.lr, self.s)

    def plant(self, check, i=0, lr=None, extra=None):
        name, args = uplants.PLANTS[check][i]
        lr = self.lr if lr is None else lr
        clean = self.clean if lr is self.lr else _up(lr, self.s, "lanczos")
        return uplants.apply(check, name, args, clean, lr, self.s, 7, extra)

    def test_clean_output_passes_every_measure(self):
        self.assertEqual(M.size_error(self.clean, (80, 96)), 0)
        self.assertAlmostEqual(M.sharpness_ratio(self.clean, self.ref), 1.0)
        self.assertEqual(M.overshoot_share(self.clean, self.lr, 2), M.overshoot_share(self.ref, self.lr, 2))
        self.assertLess(M.colour_shift(self.clean, self.lr, 2), 1.5)
        self.assertLess(M.content_drift(self.clean, self.lr, 2), 4.0)
        self.assertLess(M.flat_noise(self.clean, self.lr, 2), 1.0)
        self.assertLess(M.blockiness(self.clean, self.ref, 2), 0.05)

    def test_size(self):
        out, _ = self.plant("size_exact", 0)
        self.assertGreater(M.size_error(out, (80, 96)), 0)

    def test_blur_is_caught_by_sharpness(self):
        out, _ = self.plant("sharpness_ratio", 4)
        self.assertLess(M.sharpness_ratio(out, self.ref), 0.97)

    def test_sharpening_is_caught_by_the_halo_check(self):
        truth = _image(80, 96)
        lr = M.area_down(truth, 2)
        ref = M.lanczos_ref(lr, 2)
        name, args = uplants.PLANTS["halo_excess"][5]
        out, _ = uplants.apply("halo_excess", name, args, ref, lr, 2, 1)
        self.assertLess(M.halo_excess(ref, truth), 0.010)
        self.assertGreater(M.halo_excess(out, truth), 0.010)
        self.assertGreater(M.overshoot_share(out, lr, 2) - M.overshoot_share(ref, lr, 2), 0.005)  # the old blind measure

    def test_fidelity_loss_counts_lost_detail_not_gained_detail(self):
        truth = _image(80, 96)
        lr = M.area_down(truth, 2)
        ref = M.lanczos_ref(lr, 2)
        mse = lambda a, b: float(((a.astype(float) - b.astype(float)) ** 2).mean()) / 255.0  # noqa: E731
        self.assertEqual(M.fidelity(ref, truth, ref, mse)["loss"], 0.0)
        name, args = uplants.PLANTS["fidelity_loss"][8]
        bad, _ = uplants.apply("fidelity_loss", name, args, ref, lr, 2, 1)
        self.assertGreater(M.fidelity(bad, truth, ref, mse)["loss"], 1.0)
        self.assertEqual(M.fidelity(truth, truth, ref, mse)["loss"], 0.0)  # the answer itself loses nothing

    def test_tile_offsets_are_caught_by_the_seam_check(self):
        big = _image(160, 160)
        clean = _up(big, 2, "lanczos")
        ref = M.lanczos_ref(big, 2)
        name, args = uplants.PLANTS["tile_seam"][3]
        out, meta = uplants.apply("tile_seam", name, args, clean, big, 2, 1)
        self.assertGreater(M.tile_seam(out, ref, meta["lines"]), 2.0)
        self.assertLess(M.tile_seam(clean, ref, meta["lines"]), 0.5)
        self.assertIsNone(M.tile_seam(clean, ref, ((), ())))

    def test_colour_shift_and_drift(self):
        out, _ = self.plant("colour_shift", 4)
        self.assertGreater(M.colour_shift(out, self.lr, 2), 3.0)
        out, _ = self.plant("content_drift", 3)
        self.assertGreater(M.content_drift(out, self.lr, 2), 8.0)

    def test_noise_on_flat_regions(self):
        out, _ = self.plant("flat_noise", 3)
        self.assertGreater(M.flat_noise(out, self.lr, 2), 1.5)

    def test_nearest_is_blocky_and_caught(self):
        out, _ = self.plant("blockiness", 5)
        self.assertGreater(M.blockiness(out, self.ref, 2), 0.10)

    def test_alpha_damage(self):
        lr = _image(alpha=True)
        clean = _up(lr, 2, "lanczos")
        ref_alpha = M.lanczos_ref(lr, 2)[..., 3]
        self.assertEqual(M.alpha_error(clean, ref_alpha), 0.0)
        for check, i in (("alpha_error", 3), ("alpha_shift", 3)):
            name, args = uplants.PLANTS[check][i]
            out, _ = uplants.apply(check, name, args, clean, lr, 2, 1)
            self.assertGreater(M.alpha_error(out, ref_alpha) if check == "alpha_error" else M.alpha_shift(out, ref_alpha),
                               1.5 if check == "alpha_error" else 1.0)

    def test_straight_resampling_leaks_hidden_colour(self):
        lr = _image(alpha=True)
        kept = lr.copy()
        lr = lr.copy()
        lr[..., :3][lr[..., 3] == 0] = 0
        out, meta = uplants.apply("hidden_leak", "straight", {"filt": "lanczos"}, _up(lr, 2, "lanczos"), lr, 2, 1, {"lr_other": kept})
        self.assertGreater(M.hidden_leak(out, meta["other"]), 2.0)

    def test_pixel_art_smear_and_new_colours(self):
        lr = np.zeros((10, 10, 4), np.uint8)
        lr[2:8, 2:8] = (200, 40, 40, 255)
        lr[4:6, 4:6] = (30, 30, 220, 255)
        clean = _up(lr, 4, "nearest")
        for check, i in (("edge_smear", 0), ("palette_new_share", 0)):
            name, args = uplants.PLANTS[check][i]
            out, _ = uplants.apply(check, name, args, clean, lr, 4, 1)
            new, multi = M.cell_stats(out, lr, 4)
            self.assertGreater(multi if check == "edge_smear" else new, 0.001)
        new, multi = M.cell_stats(_up(lr, 4, "lanczos"), lr, 4)
        self.assertGreater(multi, 0.0)

    def test_seam_lines_from_tile_records(self):
        tiles = [{"target": [0, 0, 100, 100]}, {"target": [80, 0, 200, 100]}, {"target": [0, 80, 100, 200]}]
        xs, ys = M.seam_lines(tiles, 200, 200)
        self.assertEqual(xs, [90])
        self.assertEqual(ys, [90])


if __name__ == "__main__":
    unittest.main()
