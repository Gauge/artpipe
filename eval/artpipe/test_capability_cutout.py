"""Real dispatch and bundle path, with the loopback renderer replaced by a small fixture."""
import contextlib
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image, PngImagePlugin

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import main
import acceptance
import cutout
import execution
import registry
import step_cache
import visual
from runs import Run, sha, source_digest, upstream


class CutoutTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mock.patch.object(main.probe, "nvidia", return_value=[{"name": "GPU", "type": "cuda", "vram_mib": 16384}]))
        scratch = ROOT / "data/artpipe/tmp"
        scratch.mkdir(exist_ok=True, parents=True)
        temp = tempfile.TemporaryDirectory(dir=scratch)
        self.addCleanup(temp.cleanup)
        base = Path(temp.name)
        self.home, self.tree = base / "runtime", base / "checkout"
        self.tree.mkdir()
        self.home.mkdir()
        image = Image.new("RGBA", (2, 2), (0, 0, 0, 255))
        image.putpixel((0, 0), (255, 0, 10, 255))
        image.save(self.tree / "input.png")
        self.step = {"goal": "cutout", "engine": "birefnet", "input": "input.png", "seed": 17}
        weight = self.home / "model"
        weight.write_bytes(b"weight")
        self.pin = {"group": "fixture", "path": "model", "license": "unknown", "bytes": 6, "sha256": sha(weight)}
        self.enterContext(mock.patch.object(main, "ROOT", self.tree))
        self.enterContext(mock.patch.object(main, "OUT", self.home / "output/artpipe"))
        self.enterContext(mock.patch.object(main, "locks", return_value=[]))
        self.enterContext(mock.patch.object(main.profiles, "weight_rows", return_value=[self.pin]))
        self.enterContext(mock.patch("paths.runtime_path", return_value=weight))
        self.enterContext(mock.patch.object(main.comfy_graphs, "preflight", return_value={"ok": True}))
        self.enterContext(mock.patch.object(execution, "_backend", return_value={"test": 1}))
        self.enterContext(mock.patch.object(execution, "fingerprint", return_value={"code": "1"}))
        self.enterContext(contextlib.redirect_stderr(io.StringIO()))
        self.render = self.enterContext(mock.patch.object(main, "execute", side_effect=self.draw))

    def draw(self, graph, dest, report, checkpoint, *runtime, fresh=False):
        self.assertFalse(fresh)
        self.assertIn("RemoveBackground", {node["class_type"] for node in graph.values()})
        with Image.open(self.tree / "input.png") as image:
            image.putalpha(Image.frombytes("L", image.size, bytes([255, 0, 0, 0])))
            path = dest / "pass-01.png"
            image.save(path)
        return path

    def run_step(self, cache=True, **options):
        result = main.run({**self.step, **options}, cache=cache)
        return Run(self.tree, result["manifest"], self.home)

    def test_a_run_that_fails_before_its_first_step_names_the_cause(self):
        with (mock.patch("concurrent.futures.ThreadPoolExecutor", side_effect=RuntimeError("can't start new thread")),
              self.assertRaisesRegex(RuntimeError, "can't start new thread")):
            self.run_step()

    def test_photo_hair_advice_for_an_unspecified_engine_or_first_matte(self):
        notes = cutout.choose
        step = dict(id="subject", kind="cutout", input="portrait.png")
        for options in ({}, {"engine": "pixelmatte"}):
            note = notes(dict(step, **options)) or ""
            self.assertIn("engine=pixelmatte", note)
            self.assertIn("first_matte=birefnet_dynamic", note)
            self.assertIn("feynobg", note)
        for options in ({"engine": "flat"}, {"matting": "birefnet"}, {"engine": "feynobg"},
                        {"engine": "pixelmatte", "first_matte": "birefnet_dynamic"}):
            self.assertFalse(notes(dict(step, **options)))

    def test_misaligned_model_cutout_is_refused_before_export(self):
        from capabilities.cutout import run

        path = self.tree / "pass-01.png"
        Image.new("RGBA", (1, 1), "red").save(path)
        with self.assertRaisesRegex(ValueError, "source size"):
            run.run({"kind": "cutout", "engine": "birefnet", "input": "input.png"}, self.tree, self.tree.joinpath, lambda graph: path)
        self.assertFalse((self.tree / "mask.png").exists())

    def test_shared_cache_and_bundle(self):
        first = self.run_step()
        self.assertFalse((self.tree / "output").exists())
        source = first.verified("asset")
        cutout_digest = sha(source)
        relative = source.relative_to(self.home).as_posix()
        self.assertEqual(upstream(source, relative), first.done["asset"]["provenance"])
        package = first.verified("asset", "25d.json")
        self.assertNotEqual(source_digest(package), sha(package))
        record = json.loads(first.verified("asset", "25d.json").read_text())
        self.assertEqual(record["provenance"], first.done["asset"]["provenance"])
        component, = record["provenance"]["models"]
        self.assertEqual(component["verification"], "verified")
        self.assertEqual(component["commercial_use"], "unknown")
        self.assertEqual(first.done["asset"]["selections"], [component["id"]])
        source.write_bytes(source.read_bytes()[:-5])
        with self.assertRaisesRegex(ValueError, "Corrupt PNG"):
            main.asset25d.validate(record, source.parent)
        with self.assertRaisesRegex(ValueError, "changed output"):
            upstream(source, relative)
        with self.assertRaisesRegex(ValueError, "Corrupt PNG"):
            source_digest(package)
        other = self.tree.parent / "other"
        other.mkdir()
        shutil.copyfile(self.tree / "input.png", other / "input.png")
        parents = main.model_registry.resolve("ipadapter.plus")["components"]
        with (mock.patch.object(main, "ROOT", other),
              mock.patch.object(main, "upstream", return_value={"models": parents})):
            second = self.run_step(id="another")
        self.assertEqual(self.render.call_count, 1)
        row = second.done["another"]
        self.assertEqual(row["cache"]["state"], "hit")
        self.assertEqual(row["graphs"], [])
        self.assertEqual(row["inputs"]["input.png"]["path"], "input.png")
        self.assertEqual(row["provenance"]["models"][-1]["sha256"], self.pin["sha256"])
        rebound = json.loads(second.verified("another", "25d.json").read_text())
        self.assertEqual(rebound["provenance"], row["provenance"])
        self.assertEqual(len(row["selections"]), 1)
        self.assertEqual(len(second.state["provenance"]["models"]), 4)
        self.assertEqual(rebound["provenance"]["models"][:3], parents)
        rebound["provenance"]["models"].pop(1)
        with self.assertRaisesRegex(ValueError, "Unknown model parent"):
            main.asset25d.validate(rebound)
        self.assertEqual(sha(second.verified("another")), cutout_digest)
        review = self.home / second.bundle(["another"])["review"]
        self.assertTrue((review.parent / "another/25d.json").is_file())
        self.assertNotIn("cache", self.run_step(cache=False).done["asset"])
        self.assertEqual(self.render.call_count, 2)
        entry = self.home / "data/artpipe/cache/steps" / row["cache"]["key"]
        (entry / "payload/pass-01.png").write_bytes(b"corrupt")
        empty = self.tree / "fresh"
        empty.mkdir()
        self.assertIsNone(step_cache.Cache(self.home).restore(entry.name, empty, "pass-01.png"))
        self.assertEqual(list(empty.iterdir()), [])

    def test_threshold_failure_and_recovery(self):
        with self.assertRaisesRegex(RuntimeError, "coverage") as fail:
            self.run_step(min_coverage=0.5)
        run = Run(self.tree, fail.exception.manifest, self.home)
        self.assertFalse(run.summary()["ok"])
        self.assertEqual(run.current["checks"][-1]["actual"], 0.25)
        self.assertEqual(run.remaining()["steps"][0]["id"], "asset")
        self.assertFalse(step_cache.Cache(self.home).entry(run.current["cache"]["key"]).exists())
        with self.assertRaises(ValueError):
            run.bundle(["asset"])
        (self.tree / "input.png").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Changed source"):
            run.remaining()

    def test_default_gate_records_overrides(self):
        path = self.tree / "input.png"
        Image.new("RGBA", (2, 2)).save(path)
        self.assertEqual(acceptance.Gates({}, {}).inspect(path)["health"]["metrics"]["alpha_coverage"], 0)
        with self.assertRaisesRegex(acceptance.Rejected, "visible"):
            acceptance.Gates({"integrity": {"visible": True}}, {}).inspect(path)
        report = {}
        gates = acceptance.Gates({"integrity": {"visible": False}, "min_coverage": 0}, report)
        gates.inspect(path)
        gates.measure(registry.PLUGINS["cutout"], registry.run_module("cutout"), path)
        self.assertTrue(any(r.get("skipped") and r["override"] is False for r in report["checks"]))
        self.assertEqual(report["checks"][-1]["actual"], 0)
        Image.new("RGB", (2, 2)).save(path)
        with self.assertRaisesRegex(acceptance.Rejected, "has_alpha"):
            acceptance.Gates({}, {}).measure(registry.PLUGINS["cutout"], registry.run_module("cutout"), path)
        with self.assertRaisesRegex(ValueError, "Unknown integrity"):
            self.run_step(integrity={"typo": True})

    def test_health_on_cache_hit_and_rejection(self):
        run = self.run_step()
        first = run.done["asset"]["result"]["health"]
        self.assertEqual(first["metrics"]["alpha_coverage"], .25)
        self.assertEqual(run.summary()["health"]["asset"]["alpha_coverage"], .25)
        with self.assertRaisesRegex(RuntimeError, "health.alpha_coverage") as failure:
            self.run_step(health={"limits": {"alpha_coverage": {"min": .5}}})
        retry = Run(self.tree, failure.exception.manifest, self.home)
        self.assertEqual(retry.current["cache"]["state"], "hit")
        self.assertEqual(retry.current["result"]["health"]["metrics"], first["metrics"])
        self.assertEqual([c["name"] for c in retry.current["checks"] if not c["ok"]], ["health.alpha_coverage"])
        self.assertFalse(retry.summary()["ok"])

    def test_model_changed(self):
        (self.home / "model").write_bytes(b"WEIGHT")
        with self.assertRaisesRegex(RuntimeError, "Model digest mismatch"):
            self.run_step(cache=False)
        (self.home / "model").write_bytes(b"changed")
        with self.assertRaisesRegex(RuntimeError, "Model digest mismatch"):
            self.run_step()
        self.render.assert_not_called()

    def test_local_selection_and_trimap(self):
        import numpy as np
        import cutout
        from checks import figure as fig

        step = {"kind": "cutout", "input": "input.png", "matting": "feynobg"}
        self.assertFalse(main.profiles.selected([step]))
        self.assertIsNone(main.comfy_graphs.build(step))
        import comfy_smoke
        self.assertIsNone(comfy_smoke._build(step, Path("sample.png")))
        self.assertEqual(registry.needs(step)["nodes"], [])
        weights = registry.hook("cutout", "weights")
        for refine in (True, False):
            rows = weights(registry.normalize(dict(step, refine=refine)), [])
            self.assertEqual("pymatting" in {r["group"] for r in rows}, refine)
        for eng, group in (
            ("birefnet_matting", "birefnet_matting"),
            ("birefnet_dynamic", "birefnet_dynamic"),
            ("pixelmatte", "pixelmatte"),
            ("lucida", "lucida"),
            ("ben2", "ben2"),
        ):
            s = {"kind": "cutout", "input": "input.png", "engine": eng}
            self.assertFalse(main.profiles.selected([s]))
            self.assertEqual(registry.needs(s)["nodes"], [])
            self.assertIn(group, {r["group"] for r in weights(registry.normalize(s), [])})
        for first, group in ((None, "FeyNobg"), ("birefnet_dynamic", "birefnet_dynamic")):
            s = {"kind": "cutout", "input": "input.png", "engine": "pixelmatte", **({"first_matte": first} if first else {})}
            self.assertLessEqual({"pixelmatte", group}, {r["group"] for r in weights(registry.normalize(s), [])})
        with self.assertRaisesRegex(ValueError, "requires engine=pixelmatte"):
            registry.hook("cutout", "validate")({"kind": "cutout", "input": "input.png", "engine": "ben2", "first_matte": "feynobg"})
        for n in (1, 2, 3):
            guide = cutout.trimap(np.pad(np.ones((n, 4)), 4), n)
            self.assertEqual(set(np.unique(guide)), {0., .5, 1.})

        # Verify CPU flat, alpha, despill, hard_alpha, and companion outputs (cutout.png, mask.png, cutout.json)
        canvas = np.full((32, 32, 3), [240, 240, 240], dtype=np.uint8)
        canvas[8:24, 10:22] = [30, 80, 200]
        # Distinct bright white paint inside subject stays solid while exact-ground enclosed pockets clear.
        canvas[12:18, 13:19] = [252, 252, 255]
        flat_src = self.tree / "flat_src.png"
        Image.fromarray(canvas, "RGB").save(flat_src)
        mask, bg = fig.foreground(canvas, fill_holes=False)
        self.assertEqual(bg, [240, 240, 240])
        self.assertTrue(bool(mask[15, 15]))
        self.assertFalse(bool(mask[1, 1]))

        out_dir = self.tree / "flat_out"
        stats = cutout.extract(flat_src, out_dir, engine="flat", hard_alpha=True, despill=True)
        self.assertEqual(stats["method"], "flat")
        self.assertTrue(stats["binary_alpha"])
        self.assertEqual(stats["holes"], 0)
        self.assertTrue((out_dir / "cutout.png").is_file())
        self.assertTrue((out_dir / "mask.png").is_file())
        self.assertTrue((out_dir / "cutout.json").is_file())


class CutoutPlanTests(unittest.TestCase):
    """What a cutout step declares it needs, and what the planner rejects."""

    def needs(self, **options):
        return registry.needs({"kind": "cutout", "input": "input.png", **options})

    def validate(self, **options):
        return registry.validate({"kind": "cutout", "input": "input.png", **options})

    def test_deprecated_matting_alias_is_described(self):
        self.assertIn("matting", registry.detail(registry.PLUGINS["cutout"])["deprecated"])

    def test_feynobg_weights_resolve_to_the_feynobg_lock_groups(self):
        weights = registry.hook("cutout", "weights")
        step = registry.normalize({"kind": "cutout", "input": "input.png", "engine": "feynobg"})
        self.assertEqual({row["group"] for row in weights(step, [])}, {"FeyNobg", "nobg"})

    def test_cpu_engine_leaves_the_comfy_group(self):
        needs = self.needs(engine="flat")
        self.assertEqual(needs["group"], "cpu")
        self.assertEqual(needs["nodes"], [])
        self.assertEqual(set(needs["packages"]), {"PIL", "numpy", "scipy", "cv2"})

    def test_direct_model_engines_pull_ml_runtime_packages(self):
        expected = {"PIL", "numpy", "scipy", "cv2", "transformers", "torch", "torchvision", "safetensors"}
        self.assertEqual(set(self.needs(matting="feynobg")["packages"]), expected)
        self.assertEqual(set(self.needs(engine="feynobg")["packages"]), expected)
        self.assertEqual(set(self.needs(engine="pixelmatte")["packages"]), expected)

    def test_refine_adds_numpy_and_scipy_to_a_model_engine(self):
        needs = self.needs(engine="birefnet", refine=True)
        self.assertEqual(set(needs["packages"]), {"PIL", "numpy", "scipy"})
        self.assertIs(needs.get("cacheable"), False)

    def test_edge_options_on_a_model_engine_need_numpy_and_cv2(self):
        for option in ("despill", "hard_alpha"):
            with self.subTest(option=option):
                self.assertEqual(set(self.needs(engine="birefnet", **{option: True})["packages"]), {"PIL", "numpy", "cv2"})

    def test_custom_profile_requires_the_birefnet_engine(self):
        self.validate(engine="flat")
        with self.assertRaisesRegex(ValueError, "Custom cutout profiles require engine=birefnet"):
            self.validate(engine="flat", model="custom")
        with self.assertRaisesRegex(ValueError, "Custom cutout profiles"):
            self.validate(engine="birefnet", device="cpu", model="custom")

    def test_settings_of_the_comfyui_profile_reach_birefnet_and_no_other_engine(self):
        lowvram = {"method": "server", "flags": ["--disable-dynamic-vram", "--lowvram"]}
        for options in ({"variant": "my_birefnet"}, {"offload": lowvram}):
            name = next(iter(options))
            with self.subTest(option=name):
                self.assertIn(name, registry.PLUGINS["cutout"]["options"])
                step = {"kind": "cutout", "input": "input.png", **options}
                self.assertIn(name, cutout.choose(step))
                registry.validate(step)
                self.validate(engine="birefnet", **options)
                for other in ({"engine": "flat"}, {"engine": "feynobg"}, {"engine": "birefnet", "device": "cpu"}):
                    with self.assertRaisesRegex(ValueError, f"{name} requires engine=birefnet"):
                        self.validate(**other, **options)
        # The loader of the matte takes no cast, so the field is no setting of this step.
        self.assertEqual(cutout.comfy_settings({"weight_dtype": "fp16"}), [])

    def test_resolution_is_a_model_engine_option(self):
        with self.assertRaisesRegex(ValueError, "resolution applies to model engines"):
            self.validate(engine="flat", resolution=512)
        self.validate(resolution=512)

    def test_resolution_must_be_a_multiple_of_32(self):
        with self.assertRaisesRegex(ValueError, "resolution must be a multiple of 32"):
            self.validate(resolution=300)


class CutoutBackendTests(unittest.TestCase):
    """What each cutout engine writes into the step folder, and what the runner asks a backend to do.

    ComfyUI, the isolated neural worker and PyMatting all stay mocked: this is the runner's own
    wiring, so every case runs offline on a twelve-pixel canvas.
    """

    SUBJECT = (30, 80, 200)
    BACKDROP = (240, 240, 240)
    MIX = (135, 160, 220)  # the subject half covered by the backdrop

    def setUp(self):
        scratch = ROOT / "data/artpipe/tmp"
        scratch.mkdir(exist_ok=True, parents=True)
        temp = tempfile.TemporaryDirectory(dir=scratch)
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.runner = registry.run_module("cutout")
        self.stamp = PngImagePlugin.PngInfo()
        self.stamp.add_text("comment", "written by the graph")
        # The input carries a colour no render produces, so a run cannot hide which pixels it read.
        colour = np.zeros((12, 12, 3), np.uint8)
        colour[...] = (200, 30, 10)
        self.input = Image.fromarray(colour, "RGB")

    def canvas(self, band=0, *, uniform=False, alpha=True):
        """A subject block on a transparent backdrop, `band` alpha on the row just above it."""
        pixels = np.zeros((12, 12, 4), np.uint8)
        if uniform:
            pixels[...] = (*self.SUBJECT, 255)
        else:
            pixels[...] = (*self.BACKDROP, 0)
            pixels[4:8, 4:8] = (*self.SUBJECT, 255)
            pixels[3, :] = (*self.MIX, band)
        if not alpha:
            return Image.fromarray(np.ascontiguousarray(pixels[:, :, :3]), "RGB")
        return Image.fromarray(pixels, "RGBA")

    def dispatch(self, options, name, *, source, render=None, refiner=None):
        """Run one cutout step into its own folder; `render` stands in for the ComfyUI result."""
        dest = self.base / name
        dest.mkdir(parents=True, exist_ok=True)
        source.save(self.base / "source.png")

        def comfy(job, dest_dir, resolve, render_call):
            out = dest_dir / "pass-01.png"
            render.save(out, pnginfo=self.stamp)
            return out

        rendered = mock.patch.object(visual, "visual", comfy) if render is not None else contextlib.nullcontext()
        refine = mock.patch.object(cutout, "laplacian_refine", refiner) if refiner else contextlib.nullcontext()
        with rendered, refine:
            path = self.runner.run({"kind": "cutout", "input": "source.png", **({} if "matting" in options else {"engine": "birefnet"}), **options}, dest,
                                   lambda value: self.base / str(value), mock.Mock())
        self.assertEqual(path, dest / "pass-01.png")
        return dest

    @staticmethod
    def untouched_refinement(rgb, alpha_u8, radius):
        """Stand in for PyMatting with a refinement that leaves the pixels alone."""
        stack = np.dstack((np.rint(np.asarray(rgb, dtype=np.float64) * 255.0), alpha_u8))
        return Image.fromarray(stack.astype(np.uint8), "RGBA")

    @staticmethod
    def worker(items, **options):
        """Stand in for the isolated neural worker, which writes the files it is pointed at."""
        for entry in items:
            with Image.open(entry["input"]) as im:
                rgba = im.convert("RGBA")
                rgba.save(entry["out_cutout"])
                rgba.getchannel("A").save(entry["out_mask"])
            Path(entry["out_json"]).write_text("{}")
        return {"items": []}

    def record(self, dest):
        return json.loads((dest / "cutout.json").read_text())

    def pixels(self, dest, name="pass-01.png"):
        with Image.open(dest / name) as image:
            return np.asarray(image)

    def test_a_plain_model_run_keeps_the_rendered_png_bytes(self):
        render = self.canvas()
        render.save(self.base / "graph.png", pnginfo=self.stamp)
        dest = self.dispatch({}, "plain", source=self.input, render=render)
        self.assertEqual((dest / "pass-01.png").read_bytes(), (self.base / "graph.png").read_bytes())
        self.assertEqual((dest / "cutout.png").read_bytes(), (self.base / "graph.png").read_bytes())

    def test_a_stroke_track_run_rewrites_its_primary(self):
        # The track found no soft edge, so it changed nothing; the run still wrote its own primary.
        render = self.canvas(uniform=True)
        render.save(self.base / "graph.png", pnginfo=self.stamp)
        dest = self.dispatch({"edge_radius": 1}, "track", source=self.input, render=render)
        self.assertTrue((dest / "matte.json").is_file())
        self.assertNotEqual((dest / "pass-01.png").read_bytes(), (self.base / "graph.png").read_bytes())

    def test_the_record_names_the_method_and_the_postprocessing_that_ran(self):
        render = self.canvas()
        cases = (({}, "off", 1024), ({"despill": True}, "auto", 1024),
                 ({"hard_alpha": True}, "off", 1024), ({"resolution": 512}, "off", 512))
        for index, (options, despill, resolution) in enumerate(cases):
            with self.subTest(options=options):
                record = self.record(self.dispatch(options, f"record-{index}", source=self.input, render=render))
                self.assertEqual(record["engine"], "birefnet")
                self.assertEqual(record["method"], "model")
                self.assertEqual(record["despill"], despill)
                self.assertEqual(record["resolution"], resolution)

    def test_a_render_without_alpha_is_still_read_as_rgba(self):
        dest = self.dispatch({"hard_alpha": True}, "opaque-render", source=self.input,
                             render=self.canvas(alpha=False))
        self.assertTrue((dest / "cutout.json").is_file())
        self.assertEqual(set(np.unique(self.pixels(dest, "mask.png"))), {255})

    def test_hard_alpha_snaps_a_fractional_model_pixel(self):
        pixels = np.array(self.canvas())
        pixels[0, 0] = (7, 7, 7, 64)  # one fractional pixel from the model
        dest = self.dispatch({"hard_alpha": True}, "hard", source=self.input,
                             render=Image.fromarray(pixels, "RGBA"))
        self.assertEqual(int(self.pixels(dest, "mask.png")[0, 0]), 0)
        self.assertEqual(self.pixels(dest)[0, 0].tolist(), [0, 0, 0, 0])

    def test_postprocessing_keeps_the_model_pixels_when_nothing_asked_for_the_source(self):
        dest = self.dispatch({"hard_alpha": True}, "model-pixels", source=self.input, render=self.canvas())
        self.assertEqual(self.pixels(dest)[5, 5, :3].tolist(), list(self.SUBJECT))

    def test_despill_unmixes_the_original_source_pixels(self):
        dest = self.dispatch({"despill": True}, "despill-source", source=self.input, render=self.canvas())
        self.assertEqual(self.pixels(dest)[5, 5, :3].tolist(), [200, 30, 10])

    def test_the_asked_refine_radius_reaches_the_refiner(self):
        render = self.canvas()
        for index, options in enumerate(({}, {"engine": "alpha"})):
            with self.subTest(engine=options.get("engine", "birefnet")):
                refiner = mock.Mock(side_effect=self.untouched_refinement)
                dest = self.dispatch({**options, "refine": True, "radius": 1}, f"refine-{index}",
                                     source=self.input, render=render, refiner=refiner)
                self.assertEqual(refiner.call_args.args[2], 1)
                self.assertTrue((dest / "cutout.json").is_file())

    def test_a_model_run_does_not_soften_its_edges_unless_asked(self):
        # The input carries several colours, so an unwanted edge projection would fringe the matte.
        record = self.record(self.dispatch({"despill": True}, "model-edges", source=self.canvas(),
                                            render=self.canvas()))
        self.assertTrue(record["binary_alpha"])
        self.assertEqual(record["fractional_pixels"], 0)

    def test_the_alpha_engine_keeps_its_binary_alpha_unless_an_edge_is_asked_for(self):
        record = self.record(self.dispatch({"engine": "alpha"}, "alpha-edges", source=self.canvas()))
        self.assertTrue(record["binary_alpha"])
        self.assertEqual(record["fractional_pixels"], 0)

    def test_a_cpu_run_writes_its_companions_and_names_its_own_method(self):
        dest = self.dispatch({"engine": "alpha"}, "alpha-run", source=self.canvas())
        self.assertEqual((dest / "cutout.png").read_bytes(), (dest / "pass-01.png").read_bytes())
        self.assertTrue((dest / "mask.png").is_file())
        record = self.record(dest)
        self.assertEqual(record["engine"], "alpha")
        self.assertEqual(record["method"], "alpha")
        self.assertEqual(record["despill"], "off")
        self.assertIsNone(record["detected_background_rgb"])

    def test_the_flat_engine_reports_the_despill_it_applied(self):
        colour = np.zeros((12, 12, 3), np.uint8)
        colour[...] = self.BACKDROP
        colour[4:8, 4:8] = self.SUBJECT
        source = Image.fromarray(colour, "RGB")
        for options, despill in (({}, "auto"), ({"despill": False}, "off")):
            with self.subTest(options=options):
                record = self.record(self.dispatch({"engine": "flat", **options}, f"flat-{despill}", source=source))
                self.assertEqual(record["method"], "flat")
                self.assertEqual(record["despill"], despill)
                self.assertEqual(record["detected_background_rgb"], list(self.BACKDROP))

    def test_the_flat_engine_despills_by_default(self):
        source = self.canvas(band=128)
        auto = self.pixels(self.dispatch({"engine": "flat"}, "flat-auto", source=source))
        off = self.pixels(self.dispatch({"engine": "flat", "despill": False}, "flat-off", source=source))
        self.assertNotEqual(auto[3, 5].tolist(), off[3, 5].tolist())

    def test_a_planned_flat_cutout_despills_too(self):
        source = self.canvas(band=128)
        planned = {k: v for k, v in registry.normalize({"kind": "cutout", "input": "source.png", "engine": "flat"}).items()
                   if k not in ("kind", "input")}
        flat = self.dispatch(planned, "flat-planned", source=source)
        direct = self.dispatch({"engine": "flat"}, "flat-direct", source=source)
        self.assertEqual(self.record(flat)["despill"], "auto")
        self.assertEqual(self.pixels(flat).tolist(), self.pixels(direct).tolist())
        alpha = self.dispatch({**planned, "engine": "alpha"}, "alpha-planned", source=source)
        self.assertEqual(self.record(alpha)["despill"], "off")

    def test_a_spill_colour_is_recorded_as_the_despill_that_ran(self):
        cases = (({"spill": "#ff0000"}, self.input, self.canvas()),
                 ({"engine": "alpha", "spill": "#ff0000"}, self.canvas(), None))
        for index, (options, source, render) in enumerate(cases):
            with self.subTest(options=options):
                record = self.record(self.dispatch(options, f"spill-{index}", source=source, render=render))
                self.assertEqual(record["despill"], "#ff0000")

    def test_explicit_cpu_birefnet_uses_the_worker_and_its_pinned_weights(self):
        import steer
        step = {"kind": "cutout", "id": "c", "input": "$image", "engine": "birefnet", "device": "cpu"}
        with mock.patch.object(cutout, "extract_batch", side_effect=self.worker) as worker:
            self.dispatch({"device": "cpu"}, "cpu-birefnet", source=self.canvas(), render=self.canvas())
        worker.assert_called_once()
        self.assertEqual((worker.call_args.kwargs["engine"], worker.call_args.kwargs["device"]), ("birefnet", "cpu"))
        deps = steer.dependencies([step], main.locks())
        self.assertEqual(steer.backend(step), "cpu")
        self.assertFalse(deps["nodes"])
        self.assertEqual([r["path"] for r in deps["files"]], [cutout.ENGINES["birefnet"]["weights"]])

    def test_the_offline_cpu_downgrade_belongs_to_the_deprecated_alias(self):
        batch = mock.Mock(side_effect=self.worker)
        for options, device in (({"matting": "feynobg"}, "cpu"), ({"engine": "feynobg"}, "auto")):
            with self.subTest(options=options):
                with mock.patch.object(cutout, "extract_batch", batch):
                    self.dispatch(options, f"device-{device}", source=self.canvas())
                self.assertEqual(batch.call_args.kwargs["device"], device)

    def test_the_neural_worker_is_told_where_to_write_each_output(self):
        batch = mock.Mock(side_effect=self.worker)
        with mock.patch.object(cutout, "extract_batch", batch):
            dest = self.dispatch({"engine": "ben2"}, "neural", source=self.canvas())
        entry, = batch.call_args.args[0]
        self.assertEqual(entry["input"], str(self.base / "source.png"))
        self.assertEqual(entry["out_cutout"], str(dest / "cutout.png"))
        self.assertEqual(entry["out_mask"], str(dest / "mask.png"))
        self.assertEqual(entry["out_json"], str(dest / "cutout.json"))
        self.assertEqual((dest / "pass-01.png").read_bytes(), (dest / "cutout.png").read_bytes())
