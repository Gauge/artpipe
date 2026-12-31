"""Model resolution and lineage must work offline without installed models."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import execution
from picture_choice import KLEIN, SDXL, SETTINGS  # noqa: E402
import main
import model_profiles as profiles
import model_registry as models


def ids(components):
    return {row["id"] for row in components}


# A label, job options, characteristic components and aggregate weight-use facts.
# Each job has a different seed. Mesh masks are generated in memory below.
VARIANTS = (
    ("ink", dict(kind="prop", engine="anime", prompt="Ink teapot", width=256, height=384, cutout=True),
     "anima.v1.1 birefnet", "no"),
    ("pastel", dict(kind="portrait", engine="sdxl", prompt="Pastel baker", width=512, height=512),
     "sdxl.base", "conditional"),
    ("panorama", dict(kind="background", engine="klein", prompt="Wide chalk cliffs", width=1024, height=512),
     "flux.klein4b klein.qwen3", "yes"),
    ("wave", dict(kind="pose", prompt="Waving dancer", pose="wave", reference="$dancer",
                  **({"controlnet": "openposexl2"} if "openposexl2" in profiles.BASE else {})),
     "sdxl.base ipadapter.plus openposexl2.sdxl", "no"),
    ("clay", dict(kind="mesh", input="$flask", material="clay", resolution=512, faces=2000),
     "trellis2.int8 dinov3.vit-l", "conditional"),
    ("pbr", dict(kind="mesh", input="$chair", material="pbr", resolution=1024, faces=30000),
     "trellis2.texture-vae birefnet", "conditional"),
    ("vertex", dict(kind="mesh", input="$leaf", material="vertex", matte="alpha", faces=4500),
     "trellis2.texture-vae", "conditional"),
    ("short", dict(kind="voice", text="Ready."), "kokoro.af_heart", "yes"),
    ("dialogue", dict(kind="voice", voice="bm_george", text="Good evening. Come inside!", speed=0.8),
     "kokoro.bm_george", "yes"),
    ("spanish", dict(kind="voice", text="Buen viaje.", engine="qwen", voice="Ryan", language="Spanish"),
     "qwen-tts.model.safetensors qwen-tts.speech_tokenizer.model.safetensors", "yes"),
    ("foley", dict(kind="sfx", prompt="Paper rustle", seconds=0.2), "sa3.sfx t5gemma", "conditional"),
    ("strings", dict(kind="music", prompt="String quartet waltz", seconds=16), "acestep.base acestep_base.qwen17b acestep_xl.qwen06b acestep_xl.vae", "yes"),
    ("strings_turbo", dict(kind="music", engine="acestep", prompt="String quartet waltz", seconds=16), "acestep.turbo", "yes"),
    ("strings_sa", dict(kind="music", engine="stable_audio", prompt="String quartet waltz", seconds=16), "sa3.music t5gemma", "conditional"),
    ("strings_xl", dict(kind="music", engine="acestep_xl", prompt="String quartet waltz", seconds=16), "acestep_xl.dit acestep_xl.qwen4b acestep_xl.qwen06b acestep_xl.vae", "yes"),
)


def selections(db, job):
    step, = main.validate({"steps": [job]}, slots={})["steps"]
    # A new home, without the Turbo checkpoint that acestep_base also accepts.
    with mock.patch("model_profiles.loader_path", side_effect=lambda home, path: Path("new-home") / path):
        rows = main.steer.dependencies([step], db.rows)["files"]
    if step["kind"] == "mesh":
        import spatial
        from PIL import Image
        size, alpha = {"clay": ((8, 12), 0), "pbr": ((12, 8), 255), "vertex": ((7, 7), 127)}[step["material"]]
        image = Image.new("RGBA", size, (10, 20, 30, 255))
        image.putpixel((0, 0), (10, 20, 30, alpha))
        with mock.patch.object(Image, "open", side_effect=lambda path: image.copy()):
            decoded = models.mesh_rows(spatial.trellis(step, step["input"]), rows)
            if step["material"] == "clay":
                rows = decoded
            else:
                graph = spatial.trellis(step, step["input"], Path("surface.glb"))
                rows = models.mesh_rows(graph, rows)
                if not {r["path"] for r in decoded} <= {r["path"] for r in rows}:
                    raise AssertionError("Material pass lost decoder weight pins")
    return db.chain(rows)


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = models.Registry()

    def test_metadata_only_and_rights(self):
        with (mock.patch("paths.runtime_path", side_effect=AssertionError("opened model")),
              mock.patch.object(profiles, "_file", side_effect=AssertionError("probed model"))):
            main.plan({"goal": "prop", "prompt": "a jar", "lora": "uninstalled.safetensors"})
            index = profiles.catalog()
            for name in [*index["base"], *index["groups"]]:
                model = self.db.resolve(name)
                self.assertEqual(index["licenses"][name], model["license"])
                self.assertEqual(index["commercial_use"][name], model["commercial_use"])
                for item in model["components"]:
                    self.assertTrue({"id", "path", "source", "license", "commercial_use",
                                     "commercial_outputs", "bytes", "sha256", "parents"} <= item.keys())
        self.assertEqual(index["commercial_use"]["anime"], "no")
        self.assertEqual(index["commercial_outputs"]["anime"], "yes")
        self.assertEqual(index["commercial_use"]["reference"], "conditional")
        self.assertEqual(index["commercial_use"]["xinsir-union"], "conditional")
        self.assertEqual(index["commercial_use"]["wan"], "yes")
        self.assertEqual(ids(self.db.resolve("wan.ti2v-5b")["components"]),
                         {"wan.ti2v-5b", "wan.umt5", "wan.vae"})
        self.assertIn("Gemma", index["licenses"]["sfx"])
        self.assertIn("DINOv3", index["licenses"]["mesh"])
        self.assertEqual(profiles.licenses()["sdxl"], profiles.catalog("sdxl")["license"])

    def test_image_defaults_and_explicit_noncommercial_choice(self):
        import choice
        brief = dict(goal="sprite", prompt="A blue kettle", **KLEIN)
        fields = main.contract.describe()
        for kind in profiles.IMAGE_KINDS:
            expected = "klein" if kind in profiles.DRAW + ["edit"] else "sdxl"
            self.assertEqual(profiles.model_id({"kind": kind}), expected)
            route = main.steer.route(kind, main.KINDS, main.ROUTE)
            self.assertEqual(route["requires"]["backends"][0], "comfy/" + expected)
            if kind in (*choice.KINDS, "edit"):       # the caller chooses
                self.assertIn("fall back to Klein" if kind == "edit" else "No default", route["choose_model"])
                self.assertNotIn("default_engine", route.keys() | fields[kind].keys())
                continue
            self.assertEqual(route["default_engine"], expected)
            self.assertEqual(fields[kind]["default_engine"], expected)
            for key, backend in route.get("engine_if_set", {}).items():
                self.assertIn(key, fields[kind]["fields"])
                self.assertEqual(backend, "cpu" if key == "recolor" else "sdxl")
        self.assertEqual(main.plan(brief)["needs"], ["comfy/klein"])      # a sprite stops after its picture
        self.assertCountEqual(main.plan({**brief, "goal": "prop", "cutout": True})["needs"], ["comfy/klein", "comfy/cutout"])
        self.assertEqual(main.plan({**brief, **SDXL})["steps"][0]["engine"], "sdxl")
        for compact in (False, True):
            result = main.plan(dict(brief, engine="anime", cfg=4.5), brief=compact)
            facts = result["engine_licenses"]["anime"]
            self.assertIn("non-production", facts["notice"])
            self.assertEqual((facts["commercial_use"], facts["commercial_outputs"]), ("no", "yes"))

    def test_style_graphs_and_pins(self):
        import visual
        import installation
        for model, family, use in (("zimage", "zimage", "yes"), ("animagine", "sdxl", "conditional")):
            with self.subTest(model=model):
                plan = main.plan(dict(goal="illustration", prompt="A teapot", model=model, seed=17, finish=False, **SETTINGS, cfg=1.0))
                job, = plan["steps"]
                self.assertEqual(job["engine"], family)
                self.assertEqual(profiles.catalog(model)["family"], family)
                self.assertEqual(plan["engine_licenses"][model]["commercial_use"], use)
                rows = main.steer.dependencies([job], self.db.rows)["files"]
                self.assertTrue(all(installation.source(self.db, row) for row in rows))
                graph = visual.visual(job, None, Path, lambda g: g)
                inputs = {node["class_type"]: node["inputs"] for node in graph.values()}
                if model == "zimage":
                    self.assertEqual(inputs["CLIPLoader"]["type"], "lumina2")
                    self.assertEqual(inputs["VAELoader"]["vae_name"], "ae.safetensors")
                    self.assertIn("EmptySD3LatentImage", inputs)
                    self.assertEqual(inputs["KSampler"]["steps"], SETTINGS["steps"])
                    self.assertEqual(inputs["KSampler"]["cfg"], 1.0)
                else:
                    self.assertEqual(inputs["CheckpointLoaderSimple"]["ckpt_name"], "animagine-xl-4.0.safetensors")
                    self.assertEqual(ids(self.db.chain(rows)[1]), {"animagine.xl4", "sdxl.base"})

    def test_varied_job_selections(self):
        for seed, (label, options, expected, use) in enumerate(VARIANTS, 1701):
            with self.subTest(label=label, seed=seed):
                direct, chain = selections(self.db, dict(options, id=label, seed=seed))
                self.assertTrue(set(expected.split()) <= ids(direct))
                self.assertEqual(len(chain), len(ids(chain)))
                models.validate_chain(chain)
                self.assertEqual(min((r["commercial_use"] for r in chain), key=models.RIGHTS.index), use)
                if options["kind"] == "mesh":
                    self.assertEqual("birefnet" in ids(direct), label == "pbr")
                    self.assertEqual("trellis2.texture-vae" in ids(chain), label != "clay")
                if options["kind"] == "voice":
                    voices = [r for r in direct if r["path"].endswith(".bin")]
                    self.assertEqual(len(voices), 0 if label == "spanish" else 1)

    def test_transitive_parents_and_nested_names(self):
        voice = models.resolve("kokoro.af_heart")["components"]
        self.assertEqual(ids(voice), {"kokoro.af_heart", "kokoro.onnx", "kokoro.tokenizer"})
        adapter = self.db.resolve("ipadapter.plus")
        self.assertEqual(ids(adapter["components"]), {"ipadapter.plus", "ipadapter.vit-h", "sdxl.base"})
        self.assertEqual(adapter["commercial_use"], "conditional")
        tts = self.db.resolve("qwen-voice")["components"]
        self.assertEqual(len(ids([r for r in tts if Path(r["path"]).name == "model.safetensors"])), 2)
        snapshot = execution.lineage(voice, [{"models": voice}, {"models": adapter["components"]}])
        self.assertEqual(len(snapshot), 6)
        models.validate_chain(snapshot)
        with self.assertRaisesRegex(ValueError, "cycle"):
            models.validate_chain([{"id": "a", "parents": ["b"]}, {"id": "b", "parents": ["a"]}])
        with self.assertRaisesRegex(ValueError, "Unknown model parent"):
            models.validate_chain([{"id": "a", "parents": ["missing"]}])

    def test_swapped_encoder_is_unknown_and_replaces_the_original(self):
        profile = profiles.load("sfx")
        profile.update(license="local terms", source="private",
                       pins={"encoder": {"bytes": 12, "sha256": "9"*64}})
        profile["files"]["encoder"] = "swapped.safetensors"
        with mock.patch.object(profiles, "metadata", return_value=profile):
            result = self.db.resolve("custom")
        self.assertNotIn("t5gemma", ids(result["components"]))
        self.assertEqual(result["commercial_use"], "unknown")
        self.assertEqual(result["commercial_outputs"], "unknown")
        checkpoint, encoder = result["components"]
        self.assertEqual(checkpoint["parents"], [encoder["id"]])
        self.assertEqual(encoder["license"], "local terms")
        self.assertEqual(encoder["source"], "private")
        row = {**self.db.rows[0], "sha256": "0"*64}
        self.assertEqual(self.db.component(row)["commercial_use"], "unknown")

    def test_job_subset_and_dynamic_mesh(self):
        job = main.plan({"goal": "voice", "text": "Hello", "voice": "bm_george"})
        rows = main.steer.dependencies(job["steps"], self.db.rows)["files"]
        self.assertEqual(ids(self.db.chain(rows)[0]), {"kokoro.onnx", "kokoro.tokenizer", "kokoro.bm_george"})
        self.assertEqual(self.db.required({}, rows)["commercial_use"], {"voice": "yes"})
        with self.assertRaisesRegex(ValueError, "Unpinned voice"):
            main.steer.dependencies(job["steps"], rows[:-1])
        step = {"kind": "mesh", "input": "image.png", "material": "clay", "matte": "auto"}
        rows = main.steer.dependencies([step], self.db.rows)["files"]
        self.assertEqual(len(rows), 4)
        files = profiles.files(step)
        graph = {"1": {"class_type": "UNETLoader", "inputs": {"unet_name": files["denoiser"]}},
                 "2": {"class_type": "CLIPVisionLoader", "inputs": {"clip_name": files["vision"]}},
                 "3": {"class_type": "VAELoader", "inputs": {"vae_name": files["vae"]}}}
        selected = models.mesh_rows(graph, rows)
        self.assertEqual(ids(self.db.chain(selected)[0]),
                         {"trellis2.int8", "trellis2.shape-vae", "dinov3.vit-l"})
        graph["1"]["inputs"]["unet_name"] = "different.safetensors"
        with self.assertRaisesRegex(ValueError, "Unpinned"):
            models.mesh_rows(graph, rows)

    def test_unpinned_lora_observed_and_same_size_change_detected(self):
        import weight_pins

        scratch = ROOT / "data/artpipe/tmp"
        scratch.mkdir(exist_ok=True, parents=True)
        home = Path(self.enterContext(tempfile.TemporaryDirectory(dir=scratch)))
        path = home / "weights.safetensors"
        path.write_bytes(b"before")
        row = {"path": "comfyui/models/loras/style.safetensors", "group": "lora"}
        with mock.patch("paths.runtime_path", return_value=path):
            direct, _ = models.Verifier(self.db, home).verify([row])
            self.assertEqual(direct[0]["verification"], "observed")
            self.assertEqual(direct[0]["commercial_use"], "unknown")
            pin = {**row, "bytes": path.stat().st_size, "sha256": direct[0]["sha256"]}
            with mock.patch.object(weight_pins.hashlib, "file_digest", side_effect=AssertionError("hashed twice")):
                checked, _ = models.Verifier(self.db, home).verify([pin])
            self.assertEqual(checked[0]["verification"], "verified")
            path.write_bytes(b"edited")
            with self.assertRaisesRegex(ValueError, "Model digest mismatch"):
                models.Verifier(self.db, home).verify([pin])

    def test_backend_failure_retains_upstream_license_chain(self):
        report = {"id": "solid", "inputs": {}}
        state = {"steps": [report], "code_sha256": "0"*64, "provenance": {"models": []}}
        source = self.db.resolve("trellis2.int8")["components"]

        def resolve(name):
            report["inputs"][name] = {"path": name, "sha256": "1"*64, "models": source}
            return Path(name)

        def reject(job, dest, checked, submit):
            checked("source.glb")
            raise ValueError("Invalid baked topology")

        with (mock.patch("spatial.spatial", side_effect=reject),
              self.assertRaisesRegex(ValueError, "Invalid baked topology")):
            execution.dispatch({"kind": "meshprep", "id": "solid", "seed": 1729}, ROOT, resolve,
                               None, "spatial", report, state, [], None, None, models.Verifier(self.db), None)
        self.assertEqual(report["selections"], [])
        self.assertEqual(report["provenance"]["models"], source)
        self.assertEqual(state["provenance"]["models"], source)

    def test_failed_pin_verification_records_pre_dispatch_time(self):
        report = {"id": "solid", "inputs": {}}
        state = {"steps": [report], "code_sha256": "0"*64, "provenance": {"models": []}}
        verifier = mock.Mock()
        verifier.verify.side_effect = ValueError("Model digest mismatch")
        weights = [{"path": "models/weights.safetensors"}]
        with (mock.patch.object(execution, "time") as clock,
              mock.patch("spatial.spatial") as worker,
              self.assertRaisesRegex(ValueError, "Model digest mismatch")):
            clock.monotonic.side_effect = [10, 173.25]
            execution.dispatch({"kind": "meshprep", "id": "solid", "seed": 1729}, ROOT, None,
                               None, "spatial", report, state, weights, None, None, verifier, None)
        verifier.verify.assert_called_once_with(weights)
        worker.assert_not_called()
        self.assertEqual(report["model_verification_seconds"], 163.25)

    def test_checked_table_updates_only_generated_region(self):
        scratch = ROOT / "data/artpipe/tmp"
        scratch.mkdir(exist_ok=True, parents=True)
        with tempfile.TemporaryDirectory(dir=scratch) as temp:
            path = Path(temp) / "LICENSES.md"
            original = "prefix\n" + models.BEGIN + "\nstale\n" + models.END + "\nsuffix\n"
            path.write_text(original)
            with self.assertRaisesRegex(ValueError, "--write-licenses"):
                models.license_doc(self.db, path)
            self.assertEqual(path.read_text(), original)
            self.assertTrue(models.license_doc(self.db, path, write=True)["changed"])
            self.assertFalse(models.license_doc(self.db, path)["changed"])
            self.assertTrue(path.read_text().startswith("prefix\n"))
            self.assertTrue(path.read_text().endswith("\nsuffix\n"))
            generated = path.read_text()
            for name in self.db.by_id:
                self.assertIn(name, generated)
