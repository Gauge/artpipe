import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
from picture_choice import SETTINGS


def dataset(root, sizes, captions):
    from PIL import Image

    folder = root / "samples/train"
    folder.mkdir(parents=True)
    rows = []
    for i, (size, text) in enumerate(zip(sizes, captions)):
        Image.new("RGB", size, (40 * i, 90, 160)).save(folder / f"{i:06d}.png")
        rows.append({"file_name": f"{i:06d}.png", "text": text})
    (folder / "metadata.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    path = root / "dataset.json"
    path.write_text(json.dumps({"base": "klein", "splits": {"train": {
        "index": "samples/train/metadata.jsonl", "count": len(rows)}}}))
    return path


def safetensors(path, metadata=None):
    header = {"a.lora_up.weight": {"dtype": "BF16", "shape": [2, 1], "data_offsets": [0, 4]}}
    if metadata:
        header["__metadata__"] = metadata
    raw = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\x01\x02\x03\x04")


class LoraTrainTests(unittest.TestCase):
    def test_recovery_keeps_trained_adapters_out_of_the_model_store(self):
        import contract
        import looklock
        from runs import Bindings, Run, input_digest

        folder = self.root / "output/artpipe/first"
        path = folder / "learn/lora.safetensors"
        path.parent.mkdir(parents=True)
        safetensors(path)
        digest = input_digest(path, self.root)
        manifest = folder / "manifest.json"
        result = dict(path=str(path.relative_to(self.root)), sha256=digest)
        row = dict(id="learn", state="ok", result=result, files={path.name: digest})
        for kind in ("image", "repaint"):
            for fields in (dict(lora="@learn"), dict(loras=[dict(file="@learn/lora.safetensors", weight=1)])):
                with self.subTest(kind=kind, fields=fields):
                    steps = [dict(id="learn", kind="loratrain"), dict(id="pic", kind=kind, **fields)]
                    manifest.write_text(json.dumps(dict(id="first", manifest=manifest.relative_to(self.root).as_posix(),
                                                        state="failed", steps=[row], job=dict(steps=steps))))
                    draw, = Run(self.root, "first", self.root).remaining()["steps"]
                    adapter, = looklock.adapters(draw)
                    self.assertTrue(adapter["file"].startswith("@first:learn"))
                    bindings = Bindings(self.root, self.root)
                    self.assertEqual(bindings.bind(adapter["file"], draw), path)
                    contract.check_inputs(draw, bindings.used, self.root.joinpath)
        path.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "changed output"):
            Run(self.root, "first", self.root).remaining()

    def test_stamp_refuses_empty_and_inconsistent_weights(self):
        from capabilities.loratrain import run

        path = self.root / "lora.safetensors"
        safetensors(path)
        data = path.read_bytes()
        for damaged in (b"", data[:-1], data[:-4] + bytes(4), data.replace(b"[2, 1]", b"[3, 1]")):
            path.write_bytes(damaged)
            with self.subTest(size=len(damaged)), self.assertRaisesRegex(ValueError, "LoRA"):
                run.stamp(path, {})
            self.assertEqual(path.read_bytes(), damaged)

    def test_plan_and_doctor_use_the_measured_training_and_say_what_is_not_measured(self):
        import job_fit
        import job_timing
        import registry

        notes = registry.hook("loratrain", "plan_notes")
        run = self.step(steps=300, model="klein")          # took 367 s
        low, high = job_timing.estimate([run], lambda _: "comfy/klein", home=self.root)["steps"][0]["seconds"]
        self.assertTrue(250 < low < 367 < high < 600, (low, high))
        self.assertEqual(job_fit.declarations(run, "comfy/klein")[1], 12000)
        self.assertEqual(notes(run), [])
        for extra in ({"megapixels": 1.0}, {"offloading": True}, {"batch_size": 2}, {"rank": 32}):
            with self.subTest(extra):
                other = self.step(steps=300, model="klein", **extra)
                self.assertIsNone(job_fit.declarations(other, "comfy/klein")[1])
                self.assertIn("not measured", notes(other)[0])
                self.assertGreater(job_timing.estimate([other], lambda _: "comfy/klein", home=self.root)["steps"][0]["seconds"][1], high)
        self.assertIn("ran out of memory", notes(self.step(model="klein", megapixels=1.0))[1])

    def test_training_never_borrows_the_drawing_figures_and_offloading_keeps_its_own_times(self):
        import model_records
        import step_measure

        self.assertFalse(model_records.default_size(self.step()))
        keys = [next(step_measure.identities([self.step(offloading=on)], lambda _: "comfy/klein", self.root))
                for on in (False, True)]
        self.assertNotEqual(*(key[2] for key in keys))

    def setUp(self):
        scratch = ROOT / "data/artpipe/tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(dir=scratch)
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def step(self, **extra):
        import registry
        return registry.normalize({"kind": "loratrain", "id": "train", "seed": 7, "dataset": "x", **extra})

    def test_undistilled_defaults_and_fast_drawing_note(self):
        from unittest.mock import patch
        import main
        import registry

        prep = registry.normalize(dict(kind="loraprep", images=["x"], rights=[{}]))
        self.assertEqual(prep["base"], "klein-base-4b")
        train = self.step(dataset=str(dataset(self.root, [(64, 64)] * 2, ["front", "back"])))
        self.assertEqual((train["model"], train["steps"]), ("klein-base-4b", 1000))
        self.assertEqual(train["learning_rate"], 0.0003)
        self.assertEqual(self.step(steps=300)["steps"], 300)
        self.assertEqual(self.step(model="klein")["model"], "klein")
        for model, weight, warn in [("klein", 1, True), ("klein", 0, False), ("klein-base-4b", 1, False)]:
            draw = dict(id="draw", kind="image", model=model, engine="klein", prompt="a kettle", **SETTINGS, **({} if model == "klein" else {"cfg": 4}),
                        loras=[dict(file="@train/lora.safetensors", weight=weight)])
            with patch.object(main, "diagnostic_hardware", return_value={}):
                plan = main.plan({"steps": [train, draw]})
            self.assertEqual(any("fast Klein" in note for note in plan.get("warnings", [])), warn)

    def test_plan_warns_about_fast_training_on_base_only_when_active(self):
        from unittest.mock import patch
        import main

        path = dataset(self.root, [(64, 64)] * 2, ["front", "back"])
        train = self.step(dataset=str(path), model="klein")
        adapter = self.root / "fast.safetensors"
        safetensors(adapter, {"artpipe": json.dumps({"base": "klein"})})
        for source in ("@train/lora.safetensors", str(adapter)):
            for weight in (0, 1):
                draw = dict(id="draw", kind="image", model="klein-base-4b", engine="klein", prompt="a kettle", cfg=4, **SETTINGS,
                            loras=[dict(file=source, weight=weight)])
                with patch.object(main, "diagnostic_hardware", return_value={}):
                    plan = main.plan({"steps": [train, draw]})
                self.assertEqual(any("texture" in note for note in plan.get("warnings", [])), bool(weight))

    def test_undistilled_training_has_its_own_files_and_no_drawing_measurement(self):
        from unittest.mock import patch
        import main
        import steer
        import visual
        from capabilities.loratrain import run

        path = dataset(self.root, [(64, 64)] * 2, ["front", "back"])
        model = "klein-base-4b"
        config = dict(json.loads(path.read_text()), base=model)
        path.write_text(json.dumps(config))
        step = self.step(dataset=str(path), model=model, steps=300)
        with patch.object(main, "diagnostic_hardware", return_value={}):
            planned = main.plan({"steps": [step]})
        row, = planned["runnability"]
        self.assertEqual(row["model"], model)
        import comfy_graphs
        self.assertIsNone(comfy_graphs.build(step))
        self.assertEqual(row["vram_mib"], 12136)
        from capabilities.loratrain import plan
        self.assertIsNone(plan.vram_mib(dict(step, model="klein-base-4b-bf16")))
        files = steer.dependencies([step], main.locks())["files"]
        denoiser = "flux-2-klein-base-4b-fp8.safetensors"
        self.assertEqual([Path(f["path"]).name for f in files if "diffusion_models" in f["path"]], [denoiser])
        dest, rendered = self.root / "output/train", self.root / "rendered"
        dest.mkdir(parents=True)
        rendered.mkdir()
        safetensors(rendered / "lora_00001_.safetensors")
        graphs = []
        with patch.object(run, "runtime_path", side_effect=lambda p: rendered if not Path(p).is_absolute() else p):
            target = run.run(step, dest, Path, graphs.append)
        loader, = [n["inputs"] for n in graphs[0].values() if n["class_type"] == "UNETLoader"]
        self.assertEqual(loader["unet_name"], denoiser)
        self.assertEqual(json.loads((dest / "train.json").read_text())["base"], model)
        data = target.read_bytes()
        header = json.loads(data[8:8 + int.from_bytes(data[:8], "little")])
        self.assertEqual(json.loads(header["__metadata__"]["artpipe"])["base"], model)
        for draw, steps in ((model, 28), ("klein", 4)):
            job = dict(kind="image", id="draw", prompt="a kettle", model=draw, engine="klein", seed=7,
                       loras=[dict(file=str(target), weight=.5)])
            graph = visual.visual(job, None, Path, lambda g: g)
            adapter, = [k for k, n in graph.items() if n["class_type"] == "LoraLoaderModelOnly"]
            self.assertTrue(any(n["inputs"].get("model") == [adapter, 0] for n in graph.values()))
            self.assertEqual(next(n["inputs"]["steps"] for n in graph.values() if n["class_type"] == "Flux2Scheduler"), steps)

    def test_one_condition_per_image_in_latent_order(self):
        from capabilities.loratrain import run

        path = dataset(self.root, [(64, 96)] * 3, ["front view", "side view", "back view"])
        for file in (path, path.parent / "samples/train/metadata.jsonl"):
            file.write_bytes(file.read_text().replace("\n", "\r\n").encode("utf-8-sig"))
        _, pairs = run.samples(path)
        graph = run.graph(self.step(trigger="sks"), pairs, "artpipe/r/train/lora")
        nodes = list(graph.values())
        texts = [n["inputs"]["text"] for n in nodes if n["class_type"] == "CLIPTextEncode"]
        self.assertEqual(texts, ["sks front view", "sks side view", "sks back view"])
        self.assertEqual(sum(n["class_type"] == "LatentBatch" for n in nodes), 2)
        self.assertEqual(sum(n["class_type"] == "ConditioningCombine" for n in nodes), 2)
        train = next(n["inputs"] for n in nodes if n["class_type"] == "TrainLoraNode")
        self.assertEqual((train["seed"], train["rank"], train["steps"], train["bypass_mode"]), (7, 8, 1000, True))
        self.assertEqual(train["checkpoint_depth"], 2)
        self.assertEqual({key: train[key] for key in (
            "grad_accumulation_steps", "optimizer", "loss_function", "training_dtype",
            "lora_dtype", "quantized_backward", "algorithm", "gradient_checkpointing",
            "existing_lora", "bucket_mode",
        )}, {
            "grad_accumulation_steps": 1, "optimizer": "AdamW", "loss_function": "MSE",
            "training_dtype": "bf16", "lora_dtype": "bf16", "quantized_backward": False,
            "algorithm": "LoRA", "gradient_checkpointing": True,
            "existing_lora": "[None]", "bucket_mode": False,
        })
        loaded = [key for key, node in graph.items() if node["class_type"] == "LoadImage"]
        scaled = [node["inputs"] for node in nodes if node["class_type"] == "ImageScaleToTotalPixels"]
        self.assertEqual(scaled, [
            {"image": [key, 0], "upscale_method": "lanczos",
             "megapixels": self.step()["megapixels"], "resolution_steps": 16}
            for key in loaded
        ])
        self.assertEqual(sum(node["class_type"] == "VAEEncode" for node in nodes), 3)
        pass_record = next(node["inputs"] for node in nodes if node["class_type"] == "SaveImage")
        self.assertEqual(pass_record["images"], [loaded[0], 0])
        saved = next(n["inputs"] for n in nodes if n["class_type"] == "SaveLoRA")
        self.assertEqual(saved["prefix"], "artpipe/r/train/lora")

    def test_rejects_mixed_sizes_and_blank_captions(self):
        from capabilities.loratrain import run

        with self.assertRaisesRegex(ValueError, "buckets"):
            run.samples(dataset(self.root / "a", [(64, 96), (96, 64)], ["a", "b"]))
        with self.assertRaisesRegex(ValueError, "caption"):
            run.samples(dataset(self.root / "b", [(64, 96)], [" "]))
        empty = self.root / "empty.json"
        empty.write_text('{"splits":{}}')
        with self.assertRaisesRegex(ValueError, "^dataset has no train split$"):
            run.samples(empty)

    def test_plan_rejects_the_same_invalid_local_datasets_as_training(self):
        import main

        mixed = dataset(self.root / "mixed", [(64, 96), (96, 64)], ["blue robot", "red robot"])
        blank = dataset(self.root / "blank", [(64, 96)], [" "])
        for path, message in ((mixed, "training images differ in size"), (blank, "needs a caption")):
            job = {"steps": [self.step(dataset=str(path))]}
            with self.subTest(dataset=path.parent.name), self.assertRaisesRegex(ValueError, message):
                main.plan(job)

    def test_training_dataset_paths_cannot_leave_the_dataset_folder(self):
        from capabilities.loratrain import run

        outside = dataset(self.root / "original", [(64, 64)], ["blue robot"])
        imported = dataset(self.root / "imported", [(64, 64)], ["blue robot"])
        config = json.loads(imported.read_text())
        split = config["splits"]["train"]
        local_index = imported.parent / split["index"]
        other_index = outside.parent / split["index"]
        for path in (str(other_index), "../original/" + split["index"]):
            poisoned = {"splits": {"train": {"index": path}}}
            imported.write_text(json.dumps(poisoned))
            with self.subTest(index=path), self.assertRaisesRegex(ValueError, "train index.*dataset folder"):
                run.samples(imported)
        imported.write_text(json.dumps(config))
        local_index.write_text(json.dumps({"file_name": str(other_index.parent / "000000.png"), "text": "blue robot"}))
        with self.assertRaisesRegex(ValueError, "file_name.*dataset folder"):
            run.samples(imported)

    def test_single_training_image_warns_in_plan_and_successful_run(self):
        from unittest.mock import patch
        import main
        from capabilities.loratrain import plan, run

        for i, size in enumerate([(80, 112), (48, 64), (96, 80), (112, 48)]):
            with self.subTest(size=size):
                path = dataset(self.root / f"data{i}", [size, size], ["near", "far"])
                index = path.parent / "samples/train/metadata.jsonl"
                first, second = index.read_text().splitlines()
                dest = self.root / f"run{i}/train"
                dest.mkdir(parents=True)
                rendered = self.root / f"rendered{i}"
                rendered.mkdir()
                safetensors(rendered / "lora_00001_.safetensors")
                step = self.step(dataset=str(path))
                self.assertFalse(plan.plan_notes(step))
                index.write_text(first + "\n")
                with patch.object(main, "diagnostic_hardware", return_value={}):
                    planned = main.plan({"steps": [step]})
                note, = planned["warnings"]
                self.assertIn("one training image", note)
                self.assertIn("overfit", note)
                with patch.object(run, "runtime_path", side_effect=lambda p: rendered if not Path(p).is_absolute() else p):
                    run.run(step, dest, Path, lambda graph: None)
                self.assertEqual(run.warnings(step, dest), [note])
                self.assertEqual(json.loads((dest / "train.json").read_text())["warnings"], [note])
                index.write_text(first + "\n" + second + "\n")
                self.assertFalse(plan.plan_notes(step))

    def test_render_must_save_exactly_one_lora(self):
        from unittest.mock import patch
        from capabilities.loratrain import run

        path = dataset(self.root, [(64, 96)], ["front"])
        dest = self.root / "run1/train"
        dest.mkdir(parents=True)
        out = self.root / "rendered"
        out.mkdir()
        with patch.object(run, "runtime_path", return_value=out):
            with self.assertRaisesRegex(RuntimeError, r"Expected one saved LoRA .* found 0$"):
                run.run(self.step(), dest, lambda value: path, lambda graph: None)
            for name in ("lora_a.safetensors", "lora_b.safetensors"):
                safetensors(out / name)
            with self.assertRaisesRegex(RuntimeError, r"Expected one saved LoRA .* found 2$"):
                run.run(self.step(), dest, lambda value: path, lambda graph: None)
        self.assertEqual(list(dest.iterdir()), [])

    def test_run_moves_the_saved_lora_and_pins_settings_in_its_metadata(self):
        from unittest.mock import patch
        from capabilities.loratrain import run

        path = dataset(self.root, [(64, 96)] * 2, ["front view", "back view"])
        dest = self.root / "run1/train"
        dest.mkdir(parents=True)
        out = self.root / "comfy"

        def render(graph):
            prefix = next(n["inputs"]["prefix"] for n in graph.values() if n["class_type"] == "SaveLoRA")
            folder = out / Path(prefix).parent
            folder.mkdir(parents=True)
            safetensors(folder / "lora_00001_.safetensors", {"format": "pt"})
            return folder / "pass-01.png"

        step = self.step(model="klein", steps=20)
        with patch.object(run, "runtime_path", lambda p: out / Path(p).relative_to("comfyui/output")
                          if not Path(p).is_absolute() else Path(p)), \
                patch.object(run.time, "monotonic", side_effect=[20.0, 21.24]):
            target = run.run(step, dest, lambda v: path if v == "x" else Path(v), render)
        data = target.read_bytes()
        size = struct.unpack("<Q", data[:8])[0]
        header = json.loads(data[8:8 + size])
        self.assertEqual(data[8 + size:], b"\x01\x02\x03\x04")
        self.assertEqual(size % 8, 0)
        meta = json.loads(header["__metadata__"]["artpipe"])
        self.assertEqual(header["__metadata__"]["format"], "pt")
        self.assertEqual((meta["settings"]["seed"], meta["settings"]["steps"], meta["base"]), (7, 20, "klein"))
        self.assertEqual([i["caption"] for i in meta["dataset"]["images"]], ["front view", "back view"])
        from step_cache import sha

        self.assertEqual(meta, {
            "base": "klein",
            "settings": {key: step.get(key) for key in (
                "engine", "steps", "rank", "learning_rate", "batch_size", "megapixels",
                "trigger", "offloading", "seed",
            )},
            "dataset": {"path": "x", "base": "klein", "sha256": sha(path), "images": [
                {"file": f"{i:06d}.png", "sha256": sha(self.root / f"samples/train/{i:06d}.png"),
                 "caption": text}
                for i, text in enumerate(("front view", "back view"))
            ]},
            "trainer": "ComfyUI TrainLoraNode (lora, AdamW, MSE, bf16, gradient checkpointing, bypass)",
        })
        record = dict(meta, seconds=1.2, sha256=sha(target), bytes=len(data))
        self.assertEqual((dest / "train.json").read_text(), json.dumps(record, indent=2) + "\n")
        self.assertFalse(list(out.rglob("*.safetensors")))


class SuppliedLoraTests(unittest.TestCase):
    def test_output_reference_resolves_and_store_names_stay(self):
        import looklock

        job = {"kind": "edit", "loras": [{"file": "@train/lora.safetensors", "weight": 0.8},
                                          {"file": "style.safetensors", "weight": 0.5}]}
        looklock.validate_options(job)
        with self.assertRaisesRegex(ValueError, "safetensors"):
            looklock.validate_options({"kind": "edit", "loras": [{"file": "@train/x.json", "weight": 1}]})
        out = looklock.resolved(job, lambda v: Path("/runs/r1/train/lora.safetensors"))
        self.assertEqual([i["file"] for i in out["loras"]], ["/runs/r1/train/lora.safetensors", "style.safetensors"])
        self.assertEqual(job["loras"][0]["file"], "@train/lora.safetensors")
        single = looklock.resolved({"kind": "edit", "lora": "@t/lora.safetensors", "lora_weight": 0.6},
                                   lambda v: Path("/x/lora.safetensors"))
        self.assertEqual(single, {"kind": "edit", "loras": [{"file": "/x/lora.safetensors", "weight": 0.6}]})

    def test_a_job_can_draw_with_the_lora_it_trains(self):
        import looklock
        import main

        def job(**draw):
            return {"steps": [{"id": "learn", "kind": "loratrain", "seed": 1, "dataset": "$set"},
                              {"id": "pic", "kind": "illustration", "seed": 1, "prompt": "a kettle", **draw}]}

        for ref in ("@learn", "@learn/lora.safetensors"):
            for draw in ({"loras": [{"file": ref, "weight": 1}]}, {"lora": ref, "lora_weight": 1}):
                main.validate(job(**draw), slots={})
        with self.assertRaisesRegex(ValueError, "expected .'lora'."):
            main.validate({"steps": [{"id": "a", "kind": "illustration", "seed": 1, "prompt": "x"},
                                     {"id": "b", "kind": "illustration", "seed": 1, "prompt": "x",
                                      "loras": [{"file": "@a", "weight": 1}]}]}, slots={})
        with self.assertRaisesRegex(ValueError, "is no LoRA"):
            looklock.resolved({"loras": [{"file": "@pic", "weight": 1}]}, lambda _: Path("/runs/pic.png"))

    def test_contract_exposes_the_reference_and_graph_check_allows_staging(self):
        import comfy_graphs
        import contract

        item = {"file": "@train/lora.safetensors", "weight": 1}
        owners = list(contract.paths({"kind": "edit", "loras": [item, {"file": "a.safetensors", "weight": 1}]}))
        self.assertEqual(owners, [(item, "file")])
        spec = [["a.safetensors"]]
        for value in ("/abs/lora.safetensors", "artpipe/" + "0" * 64 + ".safetensors"):
            self.assertIsNone(comfy_graphs._input_error(value, spec, {}, {}, "lora_name", "LoraLoaderModelOnly"))
        self.assertEqual(comfy_graphs._input_error("b.safetensors", spec, {}, {}, "lora_name",
                                                   "LoraLoaderModelOnly")[0], "missing_model")

    def test_staging_preserves_links_and_checks_existing_weight_bytes(self):
        from unittest.mock import patch
        import main
        from step_cache import sha

        with tempfile.TemporaryDirectory(dir=ROOT / "data/artpipe/tmp") as d:
            root = Path(d)
            source, original = root / "lora.safetensors", root / "original"
            source.write_bytes(b"weights")
            original.write_bytes(b"keep")
            name = f"artpipe/{sha(source)}.safetensors"
            target = root / "comfyui/output/loras" / name
            target.parent.mkdir(parents=True)
            partial = target.with_suffix(".safetensors.partial")
            partial.symlink_to(original)
            with (patch.object(main, "local", Path), patch.object(main, "runtime_path", lambda v: root / v),
                  patch.object(main, "OUT", root / "output/artpipe"),
                  patch.object(main, "api", side_effect=[[], [name], [name]])):
                self.assertEqual(main.stage_lora(str(source)), name)
                with self.subTest("partial"):
                    self.assertEqual(original.read_bytes(), b"keep")
                    self.assertTrue(partial.is_symlink())
                target.write_bytes(b"changed")
                with self.subTest("corrupt"), self.assertRaisesRegex(ValueError, "LoRA"):
                    main.stage_lora(str(source))
                self.assertEqual(target.read_bytes(), b"changed")

    def test_staging_uses_the_output_folder_and_fails_when_the_server_cannot_see_it(self):
        from unittest.mock import patch
        import main
        from step_cache import sha

        with tempfile.TemporaryDirectory(dir=ROOT / "data/artpipe/tmp") as d:
            root = Path(d)
            source = root / "lora.safetensors"
            source.write_bytes(b"weights")
            loras = root / "comfyui/output/loras"
            name = f"artpipe/{sha(source)}.safetensors"

            def stage(*listings):
                with patch.object(main, "local", lambda v: Path(v)), \
                        patch.object(main, "runtime_path", lambda v: root / v), \
                        patch.object(main, "api", side_effect=listings):
                    return main.stage_lora(str(source))

            # The model folder can be a read-only view, so nothing may be written there.
            self.assertEqual(stage([], [name]), name)
            self.assertEqual((loras / name).read_bytes(), b"weights")
            self.assertFalse((root / "comfyui/models").exists())
            with self.assertRaisesRegex(RuntimeError, "does not list the staged LoRA"):
                stage([], [])
            (loras / name).unlink()
            self.assertEqual(stage([name]), name)
            self.assertFalse((loras / name).exists())


if __name__ == "__main__":
    unittest.main()


class LoraTrainPlanTests(unittest.TestCase):
    def test_training_profile_job_inherits_engine_id_and_uses_the_base_weight_pins(self):
        from unittest.mock import patch
        from capabilities.loratrain import plan

        self.assertEqual(plan.CONDITIONS, {"dataset": "Every training image must share one size. Use loraprep buckets"})
        self.assertEqual(plan.base_job({"engine": "klein"}), {"kind": "edit", "engine": "klein", "model": "klein-base-4b", "id": "train"})
        self.assertEqual(plan.base_job({"engine": "klein", "id": "custom"}), {"kind": "edit", "engine": "klein", "model": "klein-base-4b", "id": "custom"})
        self.assertEqual(plan.needs({"engine": "klein"}), {"group": "comfy/klein"})
        locks = [{"path": "models/diffusion_models/fixture.safetensors"}]
        profile = {"files": {"denoiser": "fixture.safetensors"}}
        job = {"kind": "edit", "engine": "klein", "model": "klein-base-4b", "id": "test"}
        with (
            patch.object(plan.model_profiles, "model_id", return_value="fixture") as model,
            patch.object(plan.model_profiles, "load", return_value=profile) as load,
            patch.object(plan.model_profiles, "weight_rows", return_value=locks) as rows,
        ):
            self.assertIs(plan.weights({"engine": "klein", "id": "test"}, locks), locks)
        model.assert_called_once_with(job)
        load.assert_called_once_with("fixture")
        rows.assert_called_once_with({"fixture": profile}, locks)

    def test_trigger_accepts_absence_and_inner_spaces_but_rejects_padding(self):
        from capabilities.loratrain import plan

        self.assertIsNone(plan.validate({}))
        self.assertIsNone(plan.validate({"trigger": "art token"}))
        for bad in [" token", "token ", "\ttoken"]:
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "^trigger must not start or end with spaces$"):
                plan.validate({"trigger": bad})
