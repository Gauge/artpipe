"""Offline look records and planned ComfyUI graphs. Never submit a render."""

import contextlib
import hashlib
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import contract
import looklock
import main
import model_profiles as profiles
import paths
import runs
import steer
import visual


def inputs(graph, kind):
    return [node["inputs"] for node in graph.values() if node["class_type"] == kind]


class LookTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mock.patch.object(main.probe, "nvidia", return_value=[{"name": "GPU", "type": "cuda", "vram_mib": 16384}]))
        folder = ROOT / "data/artpipe/tmp"
        folder.mkdir(parents=True, exist_ok=True)
        scratch = tempfile.TemporaryDirectory(dir=folder)
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.runtime = Path(self.enterContext(tempfile.TemporaryDirectory(dir=folder)))
        work = self.root / "workflows/artpipe"
        (work / "models").mkdir(parents=True)
        # Tiny synthetic files exercise normal profile and SHA-256 checks.
        groups = {"edit", "anime", "sdxl", "xinsir-union", "reference"}
        rows = [row for row in profiles.locks() if row["group"] in groups]
        for row in rows:
            path = self.runtime / row["path"]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(path.name.encode())
            row.update(sha256=runs.sha(path), bytes=path.stat().st_size)
        (work / "weights.lock.json").write_text(json.dumps(rows))
        for group in ("voice", "sdxl", "multiview"):
            (work / (group + ".lock.json")).write_text("[]")
        self.enterContext(mock.patch.multiple(main, ROOT=self.root, WORK=work, OUT=self.root / "output/artpipe"))
        self.enterContext(mock.patch.multiple(profiles, ROOT=self.root, STORE=work / "models",
                                              runtime_home=self.runtime))
        self.enterContext(mock.patch.object(paths, "runtime_home", self.runtime))
        self.enterContext(mock.patch.object(main, "api", side_effect=AssertionError("unexpected API call")))
        self.enterContext(mock.patch("installation.Plan.require"))
        self.enterContext(mock.patch("ways.warnings", return_value=[]))      # the lock list above has only the files of one way
        self.enterContext(mock.patch("execution.fingerprint", return_value={"fixture": "0" * 64}))
        self.enterContext(mock.patch.object(main.comfy_graphs, "preflight", return_value={"ok": True}))
        self.graphs = {}
        self.enterContext(mock.patch.object(main, "execute", side_effect=self.capture))
        self.enterContext(contextlib.redirect_stderr(io.StringIO()))
        for name, color in (("a", "white"), ("b", "blue"), ("guide", "green")):
            image = Image.new("RGB", (64, 80), color)
            image.paste("black", (0, 0, 32, 40))
            image.save(self.root / (name + ".png"))
        self.loras = self.runtime / "comfyui/models/loras"
        self.loras.mkdir()
        for name in ("one", "two"):
            (self.loras / (name + ".safetensors")).write_bytes(name.encode())

    def capture(self, graph, dest, report, checkpoint, *args, **kwargs):
        self.graphs[dest.name] = graph
        return shutil.copyfile(self.root / "a.png", dest / "pass-01.png")

    def run_job(self, job):
        result = main.run(job)
        return runs.Run(self.root, result["manifest"], home=self.root)

    def lock(self, **settings):
        return {"id": "lock", "kind": "looklock", "model": "klein", "name": "subject",
                "references": ["a.png"], **settings}

    def save(self, **settings):
        run = self.run_job({"steps": [self.lock(**settings)]})
        self.assertFalse(self.graphs)
        return run.done["lock"]["result"]["path"]

    def edit(self, **settings):
        return {"id": "edit", "kind": "edit", "look": "@lock", "prompt": "Smile.", **settings}

    def test_reusable_record_and_identical_graphs(self):
        loras = [{"file": "one.safetensors", "weight": 0.5}, {"file": "two.safetensors", "weight": 0}]
        path = self.save(references=["a.png", "guide.png"], style="Keep framing.",
                         loras=loras, palette=["#123456"], seed_policy="fixed", seed=0)
        record = main.read_job(path)
        self.assertEqual(record["name"], "subject")
        self.assertEqual(record["loras"], loras)
        self.assertEqual(record["profile"]["files"], profiles.BASE["klein"])
        self.assertEqual(len(record["sha256"]), 7)  # two images, two LoRAs, three model weights
        for name, digest in record["sha256"].items():
            base = self.runtime if name.startswith("comfyui/models/") else self.root
            self.assertEqual(digest, runs.sha(base / name))
        brief = {"goal": "identity", "look": path, "prompt": "Smile."}
        first = main.plan(brief, save="first")
        self.assertNotIn("look_overrides", first)
        step, = first["steps"]
        self.assertEqual(step["look_hash"], record["look_hash"])
        self.assertEqual(step["seed"], 0)
        self.assertIn("LoraLoaderModelOnly", steer.dependencies([step], profiles.locks())["nodes"])
        graph = visual.visual(step, self.root, main.local, lambda graph: graph)
        self.assertEqual(inputs(graph, "EmptyFlux2LatentImage")[0]["height"], 80)
        self.run_job(main.read_job(first["job"]))
        self.assertEqual(graph, self.graphs["asset"])
        self.assertEqual(inputs(graph, "RandomNoise"), [{"noise_seed": 0}])
        self.assertEqual(inputs(graph, "CLIPTextEncode")[0]["text"], "Smile. " + looklock.KEEP + " Keep framing. Palette: #123456")
        self.assertEqual([Path(n["image"]).name for n in inputs(graph, "LoadImage")], ["a.png", "guide.png"])
        self.assertEqual([(n["lora_name"], n["strength_model"]) for n in inputs(graph, "LoraLoaderModelOnly")],
                         [(item["file"], item["weight"]) for item in loras])

    def test_reference_lora_model_and_record_drift(self):
        path = self.save(lora="one.safetensors")
        brief = {"goal": "edit", "look": path, "prompt": "Smile."}
        for file in (self.root / "a.png", self.loras / "one.safetensors"):
            original = file.read_bytes()
            file.write_bytes(original[::-1])
            with self.assertRaisesRegex(ValueError, "look hash drift.*" + file.name):
                main.plan(brief)
            file.write_bytes(original)
        model = self.runtime / profiles._file("vae", profiles.BASE["klein"]["vae"])
        model.write_bytes(model.read_bytes()[::-1])
        with self.assertRaisesRegex(RuntimeError, "Model digest mismatch") as error:
            self.run_job(brief)
        self.assertIsInstance(error.exception.__cause__, ValueError)
        record = main.read_job(path)
        record["style"] = "New text."
        (self.root / path).write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, "look hash drift"):
            main.plan(brief)
        self.assertFalse(self.graphs)

    def test_saved_plan_pins_inline_files_and_rejects_record_substitution(self):
        result = main.plan({"steps": [self.lock(), self.edit()]}, save="pinned")
        shutil.copyfile(self.root / "b.png", self.root / "a.png")
        with self.assertRaisesRegex(ValueError, "look hash drift"):
            main.plan(main.read_job(result["job"]))
        a = self.save()
        b = self.save(style="Another brief.")
        result = main.plan({"steps": [self.edit(look=a)]}, save="external")
        shutil.copyfile(self.root / b, self.root / a)
        with self.assertRaisesRegex(ValueError, "look hash drift"):
            main.plan(main.read_job(result["job"]))

    def test_plan_refuses_a_lora_outside_the_project_and_names_the_folder(self):
        with tempfile.TemporaryDirectory() as folder:
            home, away = Path(folder) / "home", Path(folder) / "away.safetensors"
            store = home / "comfyui/models/loras"
            store.mkdir(parents=True)
            step = {"id": "a", "kind": "image", "prompt": "a cup", "seed": 3}
            with mock.patch.object(profiles, "runtime_home", home.resolve()), mock.patch.object(paths, "runtime_home", home.resolve()):
                for given in ({"lora": str(away)}, {"loras": [{"file": str(away), "weight": .8}]}):
                    with self.assertRaisesRegex(ValueError, r"outside this project.*comfyui.models.loras.*away\.safetensors"):
                        looklock.inside(step | given, main.local)
                for given in ({}, {"lora": "own.safetensors"}, {"lora": "@train"}, {"lora": str(store / "own.safetensors")},
                              {"lora": str(home / "models/own.safetensors")}):
                    looklock.inside(step | given, main.local)
            with self.assertRaisesRegex(ValueError, "a: The LoRA .* outside this project"):      # planning itself asks it
                contract.step(step | {"lora": str(away), "engine": "klein"}, set(), main.local)

    def test_batch_seed_policy_and_registered_profile(self):
        alternate = self.runtime / profiles._file("denoiser", "alternate.safetensors")
        alternate.write_bytes(b"test denoiser")
        profiles.register("alternate", "klein", {"files": {"denoiser": alternate.name}})
        path = self.save(model="alternate", seed=37, seed_policy="fixed")
        brief = {"goal": "portrait", "look": path, "prompt": "Keep framing.", "finish": False}
        plan = main.plan({"seed": 5, "assets": [brief, brief, dict(brief, seed=12)]})
        self.assertEqual([s["seed"] for s in plan["steps"]], [37, 37, 12])
        self.assertEqual(plan["look_overrides"], {"asset3": ["seed"]})
        graph = visual.visual(plan["steps"][0], None, main.local, lambda graph: graph)
        self.assertEqual(inputs(graph, "UNETLoader")[0]["unet_name"], alternate.name)
        variants = main.plan(dict(brief, variants=2, seed=9))
        self.assertEqual([s["seed"] for s in variants["steps"]], [9, 10])
        self.assertEqual(variants["look_overrides"], {"asset_01": ["seed"], "asset_02": ["seed"]})
        # Clearing the inherited references is explicit when switching away from Klein.
        result = main.plan(dict(brief, model="sdxl", references=[]))
        self.assertEqual(result["look_overrides"], {"asset": ["model", "references"]})

    def test_run_keeps_a_tuned_profile_and_warns_when_the_host_cannot_be_told(self):
        record = self.runtime / profiles.model_records.TUNED / "klein.json"
        record.parent.mkdir(parents=True, exist_ok=True)
        record.write_text(json.dumps({
            "schema": "artpipe.tuned_profile/1", "confidence": "validated", "promoted": True, "recommended_model": "klein",
            "recommended_settings": {"steps": 7}, "conditions": {"host_fingerprint": {"id": "sha256:recorded"}}}))
        now = {"id": "sha256:partial", "unidentified": "nvidia-smi failed with exit code 9, so it is unknown which card is there"}
        summary = {**profiles.configured_host_summary(self.runtime), "host_fingerprint": now}
        with mock.patch.object(profiles, "configured_host_summary", return_value=summary):
            run = self.run_job({"steps": [self.edit(id="kept", input="a.png", look=self.save(), use_tuned_profile=True)]})
        self.assertEqual(inputs(self.graphs["kept"], "Flux2Scheduler")[0]["steps"], 7)
        warning, = [w for w in run.summary()["warnings"]["kept"] if "without a mask" not in w and "Nothing changed" not in w]
        self.assertIn("could not be identified this time: nvidia-smi failed", warning)
        self.assertIn("klein is used all the same (steps)", warning)

    def test_the_words_artpipe_adds_are_shown_and_can_be_left_out(self):
        look = {"id": "e", "kind": "edit", "prompt": "Smile.", "look": "@l"}
        pose = {"id": "p", "kind": "pose", "prompt": "a red robot", "pose": "stand_apy"}
        self.assertEqual(visual.added_words(look), looklock.KEEP)
        self.assertIn(visual.added_words(pose), visual.pose_prompt(pose))
        for step, sent in ((look, visual._prompt), (pose, visual.pose_prompt)):
            self.assertIn(visual.added_words(step), sent(step))
            off = {**step, "added_words": False}
            self.assertIsNone(visual.added_words(off))
            self.assertEqual(sent(off), step["prompt"])
        self.assertIsNone(visual.added_words({"id": "e", "kind": "edit", "prompt": "Smile."}))

    def test_overrides_are_audited_without_changing_the_original(self):
        job = {"steps": [
            self.lock(style="Keep framing.", palette=["#abcdef"], seed_policy="fixed", seed=11,
                      lora="one.safetensors", lora_weight=0.5),
            self.edit(style="", palette=[], seed=12, input="b.png", lora_weight=0.25),
            self.edit(id="again", seed=11),
        ]}
        result = main.plan(job, save="explicit")
        changed = ["input", "loras", "palette", "seed", "style"]
        self.assertEqual(result["look_overrides"], {"edit": changed})
        run = self.run_job(main.read_job(result["job"]))
        self.assertEqual(run.done["edit"]["look_overrides"], changed)
        self.assertEqual(run.done["again"]["look_overrides"], [])
        self.assertEqual(len({row["look_hash"] for row in run.done.values()}), 1)
        self.assertIn("Look overrides", " ".join(run.summary(4096)["warnings"]["edit"]))
        self.assertTrue(run.summary()["warnings"]["edit"])      # some are left when not all fit
        self.assertEqual(inputs(self.graphs["edit"], "CLIPTextEncode")[0]["text"], "Smile. " + looklock.KEEP)
        self.assertEqual(inputs(self.graphs["edit"], "LoraLoaderModelOnly")[0]["strength_model"], 0.25)
        self.assertEqual(inputs(self.graphs["again"], "LoraLoaderModelOnly")[0]["strength_model"], 0.5)
        review = main.read_job(run.bundle(["edit"])["review"])
        self.assertEqual(review["assets"][0]["look_hash"], run.done["lock"]["look_hash"])

    def test_guide_places_added_words_on_the_identity_consumer(self):
        guide = (ROOT / "docs/artpipe/kinds/looklock.md").read_text()
        brief = json.loads(guide.split("```json\n", 1)[1].split("```", 1)[0])
        brief["look"] = self.save()
        planned = main.plan(brief)
        self.assertTrue(planned["ok"])
        self.assertNotIn("added_words", planned)
        with_words = main.plan({**brief, "added_words": True})
        self.assertEqual(with_words["added_words"]["asset"], looklock.KEEP)

    def test_an_edit_with_a_look_asks_for_the_same_character(self):
        text = visual._prompt({"kind": "edit", "look": "@lock", "prompt": "Smile.", "style": "Soft light."})
        self.assertEqual(text, "Smile. " + looklock.KEEP + " Soft light.")
        self.assertEqual(visual._prompt({"kind": "edit", "prompt": "Smile."}), "Smile.")
        self.assertEqual(visual._prompt({"kind": "portrait", "look": "@lock", "prompt": "Smile."}), "Smile.")

    def test_two_looks_and_unlocked_step_do_not_share_references(self):
        job = {"seed": 91, "steps": [
            self.lock(style="A.", id="first", references=["a.png", "guide.png"], seed=1),
            self.lock(style="B.", id="second", references=["b.png"], seed=2),
            self.edit(kind="portrait", id="a", look="@first/look.json"),
            self.edit(kind="portrait", id="b", look="@second"),
            {"kind": "portrait", "id": "plain", "model": "klein", "prompt": "Smile."},
        ]}
        run = self.run_job(job)
        self.assertNotEqual(run.done["a"]["look_hash"], run.done["b"]["look_hash"])
        self.assertNotIn("look_hash", run.done["plain"])
        for name, refs, text in (("a", ["a.png", "guide.png"], "Smile. A."),
                                 ("b", ["b.png"], "Smile. B."), ("plain", [], "Smile.")):
            graph = self.graphs[name]
            self.assertEqual(inputs(graph, "RandomNoise")[0]["noise_seed"], 91)
            self.assertEqual(inputs(graph, "CLIPTextEncode")[0]["text"], text)
            self.assertEqual([Path(n["image"]).name for n in inputs(graph, "LoadImage")], refs)

    def test_recipe_resolves_a_prior_result_and_recovery_uses_the_same_record(self):
        doc = json.loads((ROOT / "workflows/artpipe/looklock.json").read_text())
        run = self.run_job(doc)
        path = run.done["subject"]["result"]["path"]
        record = main.read_job(path)
        portrait = run.done["portrait"]["result"]
        self.assertEqual(record["references"], [portrait["path"]])
        self.assertEqual(record["sha256"][portrait["path"]], portrait["sha256"])
        for name in ("smile", "brow"):
            self.assertEqual(run.done[name]["look_hash"], record["look_hash"])
            self.assertEqual(run.done[name]["inputs"]["@subject"]["path"], path)
            self.assertEqual(inputs(self.graphs[name], "LoadImage"), [{"image": str(self.root / portrait["path"])}])
        run.state.update(state="failed", steps=run.state["steps"][:2])
        (self.root / run.manifest).write_text(json.dumps(run.state))
        pending = runs.Run(self.root, run.manifest, home=self.root).remaining()
        plan = main.plan(pending)
        self.assertNotIn("look_overrides", plan)
        self.assertEqual(plan["steps"][0]["look"], path)

    def test_pose_repair_and_profile_compatibility(self):
        job = {"steps": [
            self.lock(model="sdxl", style="Keep framing."),
            self.edit(kind="pose", id="pose", control="guide.png"),
            self.edit(kind="img2img", id="repair", engine="anime"),
        ]}
        run = self.run_job(job)
        self.assertEqual(run.done["repair"]["look_overrides"], ["model"])
        self.assertEqual(Path(inputs(self.graphs["pose"], "LoadImage")[1]["image"]).name, "a.png")
        for name in ("pose", "repair"):
            self.assertEqual(inputs(self.graphs[name], "CLIPTextEncode")[0]["text"], "Smile. Keep framing.")
        with self.assertRaisesRegex(ValueError, "incompatible"):
            main.plan({"steps": [self.lock(model="sdxl"), self.edit()]})
        with self.assertRaisesRegex(ValueError, "only one"):
            main.plan({"steps": [self.lock(model="sdxl", references=["a.png", "b.png"]), self.edit(kind="pose")]})

    def test_unknown_model_raises_instead_of_silently_skipping_lora_check(self):
        with self.assertRaises(ValueError):
            looklock._target_engine_and_model({"kind": "image", "model": "nonexistent_model_xyz"})
        self.assertEqual(looklock._target_engine_and_model({"kind": "edit", "recolor": []}), (None, None))
        self.assertEqual(looklock._target_engine_and_model({"kind": "image", "engine": "graph:custom"}), (None, None))

    def test_inputs_and_validation(self):
        slots = {}
        main.validate({"goal": "identity", "look": "$record", "prompt": "Smile."}, slots=slots)
        self.assertEqual(slots, {"record": ["look"]})
        (self.root / "bad.json").write_text('{"schema":"artpipe.look.v1"}')
        with self.assertRaisesRegex(ValueError, "expected an Artpipe look"):
            main.plan({"steps": [self.edit(look="bad.json")]})
        self.assertIn("look", contract.describe()["edit"]["fields"])
        for bad in ({"model": "music"}, {"name": ""}, {"palette": ["red"]}, {"lora": "../one.safetensors"},
                    {"seed_policy": "random"}, {"loras": [{"file": "one.safetensors", "weight": True}]},
                    {"references": ["../a.png"]}, {"references": ["@future"]}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                main.plan({"steps": [self.lock(**bad)]})
        with self.assertRaisesRegex(ValueError, "expected earlier looklock"):
            main.plan({"steps": [self.edit()]})
        with self.assertRaisesRegex(ValueError, "gives look"):
            main.plan({"steps": [self.lock(), {"id": "bad", "kind": "cutout", "input": "@lock"}]})


    def test_explicit_clip_adapter_weight_survives_look_binding(self):
        job = {"steps": [
            self.lock(model="sdxl", references=[]),
            {"id": "hero", "kind": "character", "look": "@lock", "prompt": "A courier carrying a cup.",
             "lora": "one.safetensors", "lora_weight": .45, "lora_clip_weight": .23},
        ]}
        planned = main.plan(job)
        hero = planned["steps"][1]
        self.assertEqual(hero["loras"], [{"file": "one.safetensors", "weight": .45, "clip_weight": .23}])
        self.assertNotIn("lora_clip_weight", hero)



    def test_describe_exposes_look_defaults_reference_recipe_and_record_name(self):
        doc = contract.describe()["looklock"]
        self.assertEqual(doc["defaults"], {"references": [], "palette": [], "style": "", "loras": [], "seed_policy": "step"})
        self.assertEqual(doc["name"], "Record label, independent of the step ID")
        self.assertEqual(doc["model"], "Visual profile ID")
        self.assertEqual(doc["references"], "Ordered approved images. First is the edit or repair input or pose reference.")
        self.assertIn("#rrggbb", doc["palette"])
        self.assertIn("@train/lora.safetensors", doc["loras"])
        self.assertEqual(doc["seed_policy"], {"step": "Step seed or job default", "fixed": "Lock seed unless a step or variant supplies one"})
        self.assertEqual(doc["output"], "look.json")
        self.assertEqual(doc["use"]["look"], "@id or project-relative look.json")

    def test_fetched_lookup_excludes_paths_and_resolves_only_lora_records(self):
        record = {"type": "lora", "slot_file": "fetched/demo.safetensors"}
        keys = ["demo", "missing", "other"]
        other = {"type": "checkpoint"}
        with mock.patch("model_fetch.fetched_records", return_value={"demo": record, "other": other}) as lookup:
            for value in (None, 5, "@train/lora.safetensors", "folder/file", "folder\\file", "demo.safetensors"):
                self.assertIsNone(looklock.fetched_lora(value))
            lookup.assert_not_called()
            self.assertEqual([looklock.fetched_lora(k) for k in keys], [record, None, None])
            job = {"model": "sdxl", "loras": [{"file": "demo", "weight": .45, "clip_weight": .14},
                                             {"file": "@train/lora.safetensors", "weight": -.3},
                                             {"file": "one.safetensors", "weight": .4}]}
            resolve = mock.Mock(return_value=self.loras / "two.safetensors")
            expanded = looklock.resolved(job, resolve)
        self.assertEqual(expanded, {"model": "sdxl", "loras": [
            {"file": "fetched/demo.safetensors", "weight": .45, "clip_weight": .14},
            {"file": str(self.loras / "two.safetensors"), "weight": -.3},
            {"file": "one.safetensors", "weight": .4},
        ]})
        self.assertEqual(job["loras"][0]["file"], "demo")
        self.assertIsNot(job, expanded)
        resolve.assert_called_once_with("@train/lora.safetensors")
        self.assertTrue(all(call.args == (self.runtime,) for call in lookup.call_args_list))

    def test_adapter_validation_rejects_conflicts_and_nonfinite_clip_weights(self):
        item = {"file": "one.safetensors", "weight": .5}
        self.assertEqual(looklock.adapters({"lora": "one.safetensors", "lora_clip_weight": .21}),
                         [{"file": "one.safetensors", "weight": .75, "clip_weight": .21}])
        conflicts = ({"loras": [item], "lora": "one.safetensors"}, {"loras": [item], "lora_weight": .5},
                     {"loras": [item], "lora_clip_weight": .5})
        for bad in conflicts:
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "use loras or lora with lora_weight"):
                looklock.adapters(bad)
        with self.assertRaisesRegex(ValueError, "lora_weight needs one LoRA"):
            looklock.adapters({"lora_weight": .4})
        for wrong, said in (({"name": "a.safetensors", "weight": 1}, "loras\\[1\\] needs the field `file`, not `name`"), ({"weight": 1}, "needs the field `file`:")):
            with self.assertRaisesRegex(ValueError, said):
                looklock.adapters({"loras": [{"file": "b.safetensors", "weight": 1}, wrong]})
        with self.assertRaisesRegex(ValueError, "loras must be a list"):
            looklock.validate_options({"loras": item})
        self.assertIsNone(looklock.validate_options({"loras": [{**item, "clip_weight": .11}]}))
        for weight in (False, float("nan"), float("inf"), "weight"):
            with self.subTest(weight=weight), self.assertRaisesRegex(ValueError, "clip_weight must be a finite number"):
                looklock.validate_options({"loras": [{**item, "clip_weight": weight}]})
        with self.assertRaisesRegex(ValueError, "supplied LoRA"):
            looklock.validate_options({"lora": "@train/not-a-weight.png"})

    def test_adapter_compatibility_checks_use_metadata_or_supplied_header(self):
        fetched = {"type": "lora", "slot_file": "fetched/demo.safetensors"}
        path = self.loras / "two.safetensors"
        with (
            mock.patch("model_fetch.fetched_records", return_value={"demo": fetched}),
            mock.patch("civitai.check_lora_compatibility", return_value={"compatible": True}) as compatible,
        ):
            options = {"model": "sdxl", "loras": [
                {"file": "demo", "weight": .4}, {"file": str(path), "weight": .6},
                {"file": "one.safetensors", "weight": .7}, {"file": "@train/lora.safetensors", "weight": .8},
            ]}
            looklock.validate_options(options)
            expected = [mock.call(target, "sdxl", target_model="sdxl", inspect_header=header, home=self.runtime)
                        for target, header in [(fetched, False), (path, True), ("one.safetensors", False)]]
            self.assertEqual(compatible.call_args_list, expected)
            compatible.reset_mock()
            with mock.patch.object(profiles, "model_id", return_value="sdxl"):
                looklock.validate_options({"kind": "character", "lora": "one.safetensors"})
            compatible.assert_called_once_with("one.safetensors", "sdxl", target_model="sdxl", inspect_header=False,
                                               home=self.runtime)

    def test_look_validation_reports_type_bounds_and_malformed_digest(self):
        for bad, msg in (
            ({"name": 1}, "look name must be nonempty text"),
            ({"style": []}, "style must be text"),
            ({"seed": 2**63}, "seed must be a nonnegative 63-bit integer"),
            ({"seed": True}, "seed must be a nonnegative 63-bit integer"),
            ({"references": [""]}, "ordered list of project-relative images"),
            ({"references": [str(self.root / "a.png")]}, "ordered list of project-relative images"),
            ({"references": [3]}, "ordered list of project-relative images"),
            ({"look_hash": 1}, "look_hash must be a SHA-256 digest"),
            ({"look_hash": "A" * 64}, "look_hash must be a SHA-256 digest"),
        ):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, msg):
                looklock.validate(self.lock(**bad))
        self.assertIsNone(looklock.validate(self.lock(seed=0, look_hash="a" * 64)))
        self.assertIsNone(looklock.validate(self.lock(seed=2**63 - 1, seed_policy="fixed")))
        with self.assertRaisesRegex(ValueError, "look_hash needs look"):
            looklock.validate_options({"kind": "character", "look_hash": "a" * 64})

    def test_saved_record_canonical_digest_validates_entire_document(self):
        local = lambda path: self.root / path
        cfg = self.lock(model="sdxl", name="Météore", palette=["#022041"], seed_policy="fixed", seed=15)
        record = looklock.snapshot(cfg, local)
        body = {k: v for k, v in record.items() if k != "look_hash"}
        encoded = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        self.assertEqual(record["look_hash"], hashlib.sha256(encoded).hexdigest())
        self.assertEqual(record["seed"], 15)
        self.assertEqual(record["sha256"]["a.png"], runs.sha(local("a.png")))
        dest = self.root / "saved"
        dest.mkdir()
        output = looklock.looklock(cfg, dest, local, render=None)
        self.assertEqual(output, dest / "look.json")
        self.assertTrue(output.read_text().startswith('{\n  "schema":'))
        self.assertTrue(output.read_text().endswith("\n"))
        self.assertEqual(looklock.read(output, local), record)
        self.assertEqual(looklock.verify({"id": "hero", "look": str(output)}, Path, local), record["look_hash"])
        with self.assertRaisesRegex(ValueError, "look hash drift"):
            looklock.verify({"id": "hero", "look": str(output), "look_hash": "0" * 64}, Path, local)
        with self.assertRaisesRegex(ValueError, "look hash drift"):
            looklock.looklock({**cfg, "look_hash": "0" * 64}, dest, local, render=None)
        look = {**cfg, "name": ""}
        output.write_text(json.dumps(looklock.snapshot(look, local)))
        with self.assertRaisesRegex(ValueError, "look name must be nonempty"):
            looklock.read(output, local)
        other = dest / "record.txt"
        other.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, "expected a look JSON file"):
            looklock.read(other, local)
        with self.assertRaisesRegex(ValueError, "expected a look JSON file"):
            looklock.read(dest / "missing.json", local)
        output.write_text("[]")
        with self.assertRaisesRegex(ValueError, "expected an Artpipe look record"):
            looklock.read(output, local)
        with mock.patch.object(profiles, "load", return_value={"family": "audio"}):
            with self.assertRaisesRegex(ValueError, "not a visual generation profile"):
                looklock.snapshot(cfg, local)

    def test_bind_rejects_invalid_look_paths_before_trying_record_resolution(self):
        for source in (" ", None, str(self.root / "abs.json")):
            with self.subTest(source=source), self.assertRaisesRegex(ValueError, "look needs a looklock step"):
                looklock.bind(self.edit(look=source), {}, lambda _: self.fail("should not resolve invalid source"))
        with self.assertRaisesRegex(ValueError, "Out of range float values"):
            looklock.snapshot(self.lock(style=float("nan")), lambda path: self.root / path)



if __name__ == "__main__":
    unittest.main()
