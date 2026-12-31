"""Offline music planning, graph, delivery and sample-accurate edit checks."""
import contextlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
import wave

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import ace_edit
import acestep
import comfy_graphs
import contract
import main
import model_profiles
import music_tempo
import runs
import sound
import steer
import wavcheck


def step(**fields):
    return main.validate({"goal": "music", "engine": "acestep", "tags": "Piano",
                          "seed": 17, **fields}, slots={})["steps"][0]


def sent_key(graph):
    """The key text the encoder receives, through a link when the node's own list lacks it."""
    value = graph["2"]["inputs"]["keyscale"]
    while isinstance(value, list):
        source = graph[value[0]]
        value = source["inputs"]["on_true" if source["class_type"] == "ComfySwitchNode" else "value"]
    return value


@contextlib.contextmanager
def ace_checkpoint(there):
    """A home with or without the 10 GB Turbo checkpoint."""
    name = model_profiles.BASE["acestep"]["checkpoint"]
    with tempfile.TemporaryDirectory() as tmp:
        found = Path(tmp) / name
        if there:
            found.touch()
        real = model_profiles.loader_path
        with mock.patch.object(model_profiles, "loader_path", side_effect=lambda home, path: (
                found if Path(path).name == name else real(home, path))):
            yield


class MusicTests(unittest.TestCase):
    def test_keys_use_the_spelling_the_model_writes(self):
        cases = {"Eb major": "E\u266d major", "D# major": "E\u266d major", "Bb major": "B\u266d major",
                 "A# minor": "B\u266d minor", "Ab major": "A\u266d major", "Ab minor": "G# minor",
                 "Db major": "C# major", "Gb minor": "F# minor", "F# minor": "F# minor", "B minor": "B minor"}
        for asked, sent in cases.items():
            for engine in ("acestep_base", "acestep", "acestep_xl"):
                with self.subTest(asked=asked, engine=engine):
                    job = step(key=asked, engine=engine)
                    graph = acestep.graph(job, 24)
                    self.assertEqual(sent_key(graph), sent)
                    # Only list names may be inline, or ComfyUI refuses the graph.
                    inline = graph["2"]["inputs"]["keyscale"]
                    self.assertTrue(isinstance(inline, list) or inline in acestep.KEYS)
                    helpers = {n["class_type"] for n in graph.values()} & {"PrimitiveString", "ComfySwitchNode"}
                    self.assertEqual(helpers, set(acestep.extra_nodes(job)) & {"PrimitiveString", "ComfySwitchNode"})
                    # Reports keep the caller's own spelling.
                    self.assertEqual(acestep.conditions(job, 24)["keyscale"], asked)
        for key in acestep.KEYS:
            self.assertEqual(music_tempo.parse_key_str(acestep.model_key(key).replace("\u266d", "b")),
                             music_tempo.parse_key_str(key))

    def test_xl_is_sized_from_its_own_files_not_the_base_profile(self):
        import broker_runner
        import comfy_memory
        import model_registry
        import residency

        job = step(engine="acestep_xl")
        rows = model_registry.Registry().rows
        estimate = broker_runner.estimate(job, acestep.graph(job, 24), Path("runtime"), {}, lambda: rows)
        self.assertEqual(estimate["model"], "acestep_xl")
        self.assertEqual(estimate["weights"], {residency.canonical(r["path"]): r["bytes"] for r in acestep.weights(job, rows)})
        self.assertEqual(len(estimate["weights"]), 4)
        self.assertEqual(estimate["resources"]["vram_mib"], acestep.ENGINE_CHOICES["acestep_xl"]["vram_mib"])
        # What ./art doctor reads.
        self.assertEqual(comfy_memory.batches(Path("runtime"), [job], {}, {}, {"devices": []}), [])

    def test_flat_key_link_passes_the_graph_check(self):
        match = ["COMFY_MATCHTYPE_V3", {}]
        nodes = {"PrimitiveString": {"output": ["STRING"]}, "ComfySwitchNode": {"output": [match[0]]}}
        graph = acestep.graph(step(key="Eb major"), 24)
        check = comfy_graphs._input_error
        self.assertIsNone(check(graph["21"]["inputs"]["on_true"], match, graph, nodes, "on_true", "ComfySwitchNode"))
        keys = ["COMBO", {"options": sorted(acestep.KEYS)}]
        encoder = (graph, nodes, "keyscale", "TextEncodeAceStepAudio1.5")
        self.assertIsNone(check(graph["2"]["inputs"]["keyscale"], keys, *encoder))
        self.assertEqual(check("E\u266d major", keys, *encoder)[0], "invalid_enum")
        self.assertEqual(check(["20", 0], keys, *encoder)[0], "type_mismatch")

    def test_duration_seed_and_conditioning_across_briefs(self):
        # Exercise both duration bounds and the 25 Hz rounding without allocating
        # a long recording or resolving model files for each case.
        cases = [
            ("piano", 1, 10, 2, "C major"), ("chiptune", 1.125, 160, 3, "F# minor"),
            ("flute", 9, 120, 6, "G minor"), ("waltz", 8, 90, 3, "Bb major"),
            ("folk", 12, 80, 4, "D minor"), ("rock", 6.001, 160, 4, "E minor"),
            ("march", 5, 96, 2, "Eb major"), ("ambient", 9.375, 60, 4, "Db minor"),
            ("duet", 23.999, 115, 6, "A major"), ("percussion", 180, 300, 4, "B minor"),
        ]
        for index, (text, seconds, bpm, meter, key) in enumerate(cases):
            seed = 2**63 - 1 if seconds == 180 else index * 7307
            field = ("tags", "style", "prompt")[index % 3]
            job = dict(kind="music", engine="acestep", seconds=seconds, seed=seed, bpm=bpm,
                       beats_per_bar=meter, key=key, loop=bool(index % 2))
            job[field] = text
            if text in ("folk", "duet"):
                job.update(lyrics="Sing along", language="en")
            with self.subTest(text=text), mock.patch.object(model_profiles, "files", return_value={"checkpoint": "aio"}):
                contract.settings(job)
                graph, length, blend = sound.audio_graph(job)
                cond = graph["2"]["inputs"]
                self.assertEqual((cond["seed"], graph["6"]["inputs"]["seed"]), (seed, seed))
                self.assertEqual((cond["tags"], cond["bpm"], sent_key(graph), cond["timesignature"]),
                                 (text, bpm, acestep.model_key(key), str(meter)))
                self.assertEqual(cond["lyrics"], job.get("lyrics", "[Instrumental]"))
                self.assertEqual(graph["5"]["inputs"]["seconds"], cond["duration"])
                self.assertEqual(length, round(seconds * 48000))
                self.assertEqual(bool(blend), job["loop"])
                # Music renders extra pre-trim samples for loop search, non-silent tails, and fast-BPM stretch headroom.
                extra = max(blend, sound._pretrim_extra_samples(job, length, blend))
                padding = round(cond["duration"] * 48000) - length - extra
                self.assertTrue(0 <= padding < acestep.HOP)

    def test_native_graph_and_instrumental_defaults(self):
        graph = sound._graph(step(), 24)
        self.assertEqual({node["class_type"] for node in graph.values()}, set(steer.NODES["acestep"].split()))
        self.assertEqual(graph["1"]["inputs"]["ckpt_name"], "ace_step_1.5_turbo_aio.safetensors")
        self.assertEqual(graph["2"]["class_type"], "TextEncodeAceStepAudio1.5")
        cond, sampler = graph["2"]["inputs"], graph["6"]["inputs"]
        self.assertEqual(cond["clip"], ["1", 1])
        self.assertEqual(cond["lyrics"], "[Instrumental]")
        self.assertEqual(cond["tags"], "Piano")
        self.assertEqual(cond["seed"], 17)
        self.assertEqual(sampler["seed"], cond["seed"])
        self.assertEqual(graph["5"]["inputs"]["seconds"], cond["duration"])
        self.assertEqual(graph["3"]["inputs"]["conditioning"], sampler["positive"])
        self.assertEqual((sampler["model"], sampler["latent_image"], sampler["negative"]),
                         (["4", 0], ["5", 0], ["3", 0]))
        self.assertEqual(graph["7"]["inputs"], {"samples": ["6", 0], "vae": ["1", 2]})
        self.assertEqual(graph["8"]["inputs"]["audio"], ["7", 0])

    def test_published_music_mode_and_changed_timing_limits(self):
        for brief in ({"goal": "score", "bars": 4, "bpm": 100.5},
                      {"goal": "score", "bars": 4, "bpm": 100, "beats_per_bar": 5},
                      {"goal": "music", "seconds": .25},
                      {"goal": "audio", "mode": "music", "seconds": .25}):
            with self.subTest(brief=brief):
                doc = {**brief, "prompt": "test"}
                with self.assertRaisesRegex(ValueError, "1.0.*acestep_base.*stable_audio"):
                    main.validate(doc)
                main.validate({**doc, "engine": "stable_audio"})
        step, = main.validate({"goal": "music", "prompt": "test", "mode": "music"})["steps"]
        self.assertEqual(acestep.edit_mode(step), "generate")

    def test_lyrics_score_and_variants(self):
        steps = main.validate({"goal": "score", "model": "acestep", "style": "Waltz",
                               "lyrics": "One two three", "language": "en", "key": "Bb minor",
                               "bars": 8, "beats_per_bar": 3, "bpm": 90, "seed": 0, "variants": 2})["steps"]
        self.assertEqual([s["seed"] for s in steps], [0, 1, 0, 1])
        for music, check in zip(steps[:2], steps[2:]):
            self.assertEqual(music["engine"], "acestep")
            self.assertEqual(music["seconds"], 16)
            self.assertEqual(check["bpm"], music["bpm"])
            self.assertEqual(check["beats_per_bar"], music["beats_per_bar"])
            self.assertTrue(music["loop"])
            graph = sound._graph(music, 16)
            params = graph["2"]["inputs"]
            self.assertEqual((params["lyrics"], params["language"], sent_key(graph)),
                             ("One two three", "en", "B\u266d minor"))
            self.assertEqual((params["bpm"], params["timesignature"]), (90, "3"))
            self.assertEqual(params["seed"], music["seed"])

    def test_acestep_base_default_and_stable_audio_swappable(self):
        default = main.validate({"goal": "music", "prompt": "Piano"})["steps"][0]
        self.assertEqual(model_profiles.resolved_audio_engine(default), "acestep_base")
        with ace_checkpoint(True):
            base_graph = sound._graph(default, 15)
            base_deps = steer.dependencies([default], main.locks())
        self.assertEqual(base_graph["5"]["class_type"], "EmptyAceStep1.5LatentAudio")
        self.assertEqual(base_graph["9"]["inputs"]["ckpt_name"], "acestep_v1.5_base.safetensors")
        self.assertEqual((base_graph["6"]["inputs"]["steps"], base_graph["6"]["inputs"]["cfg"]), (50, 6.0))
        self.assertEqual(steer.backend(default), "comfy/acestep")
        self.assertEqual({Path(r["path"]).name for r in base_deps["files"]},
                         {"ace_step_1.5_turbo_aio.safetensors", "acestep_v1.5_base.safetensors"})

        sa_step = main.validate({"goal": "music", "engine": "stable_audio", "prompt": "Piano"})["steps"][0]
        self.assertEqual(sound._graph(sa_step, 15)["5"]["class_type"], "EmptyLatentAudio")
        self.assertEqual(steer.backend(sa_step), "comfy/music")
        restored, _ = model_profiles.derive({"steps": [default]}, "music", "asset")
        self.assertEqual(main.validate(restored)["steps"][0]["engine"], "stable_audio")
        changed, _ = model_profiles.derive(restored, "acestep", "asset")
        self.assertEqual(main.validate(changed)["steps"][0]["engine"], "acestep")
        for bad in ({"bpm": 90}, {"tags": "Piano"}, {"mode": "extend"}, {"stems": ["bass"]}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                contract.settings({"kind": "music", "engine": "stable_audio", "prompt": "Piano", **bad})

    def test_edit_device_verdict_follows_the_worker(self):
        import host_info
        import job_fit

        host = {"devices": [], "ram_mib": 32000, "ram_available_mib": 30000}
        for device in ("auto", "cpu", "cuda"):
            for fields in (dict(mode="stems", stems=["drums"]), dict(mode="extend", seconds=30),
                           dict(mode="repaint", region=[1, 3])):
                job = step(input="$src", device=device, **fields)
                row, = job_fit.rows([job], host, [], steer.backend)
                if device == "cuda":
                    self.assertEqual(row["verdict"], "never")
                else:
                    self.assertEqual(host_info.resolve_runtime_device(device, cuda_count=0), ("cpu", None))
                    self.assertFalse(job_fit.needs_card(job, host))
                    self.assertNotEqual(row["verdict"], "never")
                    self.assertEqual(row["vram_mib"], 0)
        self.assertTrue(job_fit.needs_card(step(), host))

    def test_stems_in_a_turbo_job_share_the_missing_checkpoint(self):
        import installation
        import model_registry

        with ace_checkpoint(False), tempfile.TemporaryDirectory() as tmp:
            stems = step(mode="stems", input="$src", stems=["bass"])
            turbo = dict(step(), id="song")
            plan = installation.Plan(Path(tmp), model_registry.Registry(), [stems, turbo], lambda names: [])
            checkpoint = model_profiles.relative_file("checkpoint", model_profiles.BASE["acestep"]["checkpoint"])
            self.assertIn(checkpoint, plan.problems)
            self.assertIn(checkpoint, plan.step_problems(stems))

    def test_base_needs_only_the_encoders_and_vae_of_the_checkpoint(self):
        import broker_runner
        import installation
        import model_registry

        db = model_registry.Registry()

        def needs(*jobs):
            return steer.dependencies(list(jobs), db.rows)

        def names(*jobs):
            return {Path(r["path"]).name for r in needs(*jobs)["files"]}

        turbo, dit = "ace_step_1.5_turbo_aio.safetensors", "acestep_v1.5_base.safetensors"
        parts = {"qwen_0.6b_ace15.safetensors", "qwen_1.7b_ace15.safetensors", "ace_1.5_vae.safetensors"}
        base = step(engine="acestep_base")
        with ace_checkpoint(False):
            graph, req = acestep.graph(base, 24), needs(base)
            self.assertEqual(names(base), parts | {dit})
            self.assertEqual(sum(r["bytes"] for r in req["files"]), 10_025_368_944)
            for row in req["files"]:
                self.assertEqual(row["license"], "apache-2.0")
                self.assertTrue(installation.source(db, row))
            self.assertEqual(graph["1"], {"class_type": "DualCLIPLoader", "inputs": {
                "clip_name1": "qwen_0.6b_ace15.safetensors", "clip_name2": "qwen_1.7b_ace15.safetensors", "type": "ace"}})
            self.assertEqual((graph["2"]["inputs"]["clip"], graph["7"]["inputs"]["vae"]), (["1", 0], ["10", 0]))
            self.assertEqual(graph["10"]["inputs"], {"vae_name": "ace_1.5_vae.safetensors"})
            self.assertLessEqual({n["class_type"] for n in graph.values()}, req["nodes"])
            # The queue counts the files that the graph loads.
            estimate = broker_runner.estimate(base, graph, Path("runtime"), {}, lambda: db.rows)
            self.assertEqual({Path(p).name for p in estimate["weights"]}, parts | {dit})
            # Stems load only the small encoder and the VAE beside the denoiser, whichever engine is named.
            for engine in ("acestep_base", "acestep", "acestep_turbo"):
                stems = step(engine=engine, mode="stems", input="$src", stems=["drums"])
                self.assertEqual(names(stems), {dit, "qwen_0.6b_ace15.safetensors", "ace_1.5_vae.safetensors"})
                self.assertEqual(model_profiles.files(stems), {
                    "lego": dit, "encoder": "qwen_0.6b_ace15.safetensors", "vae": "ace_1.5_vae.safetensors"})
                self.assertNotIn("DualCLIPLoader", needs(stems)["nodes"])
                for jobs in ((base, stems), (stems, base)):
                    self.assertEqual(names(*jobs), parts | {dit})
            # Turbo, repaint, extend and a profile of one's own take the checkpoint, and then Base shares it.
            edit = step(engine="acestep_base", mode="extend", input="$src", seconds=30)
            for other in (step(engine="acestep"), edit):
                self.assertIn(turbo, names(other))
                for jobs in ((base, other), (other, base)):
                    self.assertEqual(names(*jobs), {turbo, dit})
            self.assertEqual(model_profiles.files(edit)["checkpoint"], turbo)
            with mock.patch.object(model_profiles, "model_id", return_value="my-ace"):
                self.assertFalse(model_profiles.ace_parts(base))
        # An installation from before this change needs nothing new and sends the same graph.
        with ace_checkpoint(True):
            graph = acestep.graph(base, 24)
            self.assertEqual(names(base), {turbo, dit})
            self.assertEqual((graph["1"]["inputs"], graph["2"]["inputs"]["clip"], graph["7"]["inputs"]["vae"]),
                             ({"ckpt_name": turbo}, ["1", 1], ["1", 2]))
            self.assertNotIn("10", graph)
            self.assertEqual(model_profiles.files(stems), {"checkpoint": turbo, "lego": dit})

    def test_route_describe_and_acestep_xl_install_pins(self):
        import installation
        import model_registry

        route_info = steer.route("music", main.KINDS, main.ROUTE)
        self.assertEqual(route_info["default_engine"], "acestep_base")
        self.assertTrue({"acestep_base", "acestep_xl", "acestep", "stable_audio", "symbolic"} <= route_info["engines"].keys())
        desc_info = contract.describe()["music"]
        self.assertEqual(desc_info["default_engine"], "acestep_base")
        self.assertEqual(desc_info["engines"], route_info["engines"])
        short = main.compact_description("music", desc_info)
        self.assertNotIn("engines", short)
        self.assertIn("engine=acestep_xl", short["ways"])

        xl_step = main.validate({"goal": "music", "engine": "acestep_xl", "prompt": "Chamber strings at 96 BPM in G major", "seed": 21})["steps"][0]
        xl_graph = sound._graph(xl_step, 16)
        self.assertEqual(xl_graph["1"]["inputs"]["unet_name"], "acestep_v1.5_xl_turbo_bf16.safetensors")
        self.assertEqual((xl_graph["9"]["inputs"]["clip_name1"], xl_graph["9"]["inputs"]["clip_name2"], xl_graph["9"]["inputs"]["type"]),
                         ("qwen_0.6b_ace15.safetensors", "qwen_4b_ace15.safetensors", "ace"))
        self.assertEqual(xl_graph["10"]["inputs"]["vae_name"], "ace_1.5_vae.safetensors")
        self.assertEqual((xl_graph["2"]["inputs"]["bpm"], xl_graph["2"]["inputs"]["keyscale"]), (96, "G major"))

        db = model_registry.Registry()
        xl_deps = steer.dependencies([xl_step], db.rows)
        self.assertEqual(len(xl_deps["files"]), 4)
        self.assertTrue({"UNETLoader", "DualCLIPLoader", "VAELoader"} <= xl_deps["nodes"])
        for row in xl_deps["files"]:
            self.assertEqual(row["license"], "apache-2.0")
            self.assertTrue(installation.source(db, row))
        with self.assertRaisesRegex(ValueError, "generate mode only"):
            contract.settings({"kind": "music", "engine": "acestep_xl", "mode": "repaint",
                               "input": "$src", "region": [0, 1], "prompt": "Bridge"})

    def test_auto_ending_is_rejected_where_it_would_be_ignored(self):
        for fields in ({"trim_db": -45}, {"mode": "extend", "input": "$src", "seconds": 8},
                       {"mode": "repaint", "input": "$src", "region": [0, 1]}):
            job = {"kind": "music", "engine": "acestep", "tags": "Piano", **fields}
            contract.settings(job)
            with self.subTest(fields=fields), self.assertRaisesRegex(ValueError, "ending"):
                contract.settings({**job, "ending": "auto"})

    def test_trim_start_cannot_silently_disable_an_explicit_ending(self):
        job = {"kind": "audio", "mode": "music", "prompt": "Piano", "trim_start": True}
        contract.settings(job)
        with self.assertRaisesRegex(ValueError, "ending"):
            contract.settings({**job, "ending": "auto"})

    def test_bad_options_rejected_before_render(self):
        for bad in ({"engine": "unknown"}, {"model": "music"}, {"seed": -1}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                step(**bad)
        # Exercise the option contract without resolving model paths for every case.
        invalid = [
            {"prompt": "Two captions"}, {"tags": " "}, {"tags": ["Piano"]}, {"lyrics": True},
            {"bpm": 9}, {"bpm": 301}, {"bpm": 100.4}, {"bpm": True}, {"key": "E# major"},
            {"beats_per_bar": 5}, {"seconds": 0.5}, {"seconds": float("nan")},
            {"language": "English"}, {"mode": "extract"}, {"input": "$source"},
            {"device": "cuda"}, {"region": [0, 1]}, {"mode": "stems"}, {"stems": ["bass"]},
            {"mode": "extend", "input": "$src"}, {"mode": "extend", "seconds": 5},
            {"mode": "repaint", "input": "$src", "region": [2, 1]},
            {"mode": "repaint", "input": "$src", "region": [0, True]},
            {"mode": "repaint", "input": "$src", "region": [0, 0.001]},
            {"mode": "stems", "input": "$src", "stems": ["bass"], "loop": True},
            {"mode": "stems", "input": "$src", "stems": ["bass"], "seconds": 4},
            {"mode": "stems", "input": "$src", "stems": ["bass"], "lyrics": "A line"},
        ]
        for tracks in (None, [], "drums", ["bass", "bass"], ["../bass"], [True]):
            invalid.append({"mode": "stems", "input": "$src", "stems": tracks})
        for bad in invalid:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                contract.settings({"kind": "music", "engine": "acestep", "tags": "Piano", **bad})

    def test_profile_dependencies_and_references(self):
        job = json.loads((ROOT / "workflows/artpipe/music-acestep.json").read_text())
        steps = main.validate(job)["steps"]
        generate = steer.dependencies([steps[0]], main.locks())
        self.assertEqual(len(generate["files"]), 1)
        self.assertIn("ffmpeg", generate["commands"])
        self.assertNotIn("CLIPLoader", generate["nodes"])
        self.assertFalse(generate["ace_edit"])
        with ace_checkpoint(True):
            edit = steer.dependencies([steps[2]], main.locks())
        self.assertEqual(len(edit["files"]), 2)
        self.assertTrue(edit["ace_edit"])
        self.assertFalse(edit["nodes"])
        self.assertIn("stem_drums.wav", contract.outputs(steps[2], {}))
        self.assertEqual(contract.outputs(steps[2], {})["audio.json"], "metadata")
        job["steps"][-1]["input"] = "@layers/stem_synth.wav"
        with self.assertRaisesRegex(ValueError, "unavailable"):
            main.validate(job)
        self.assertEqual(contract.describe()["music"]["acestep"]["modes"], list(acestep.MODES))

    def test_task_instruction_and_native_caption_are_distinct(self):
        clip = mock.Mock()
        clip.tokenize.return_value = {"lyrics": "native lyrics"}
        clip.tokenizer._metas_to_cap.return_value = "tempo"
        ace_edit.encode_text(clip, acestep.conditions(step(key="Eb major"), 8), "drums")
        for call in (clip.tokenize, clip.tokenizer._metas_to_cap):
            self.assertEqual(call.call_args.kwargs["keyscale"], "E\u266d major")
        text = clip.tokenizer.qwen3_06b.tokenize_with_weights.call_args.args[0]
        self.assertIn("# Instruction\nGenerate the DRUMS track based on the audio context:", text)
        self.assertIn("# Caption\nPiano", text)
        self.assertFalse(clip.tokenize.call_args.kwargs["generate_audio_codes"])
        self.assertIn("Repaint", ace_edit.instruction(""))

    def test_lego_uses_base_and_only_the_caption_encoder(self):
        core, text = mock.Mock(), mock.Mock()
        state = {"text_encoders.qwen3_2b.layer": "language model",
                 "text_encoders.qwen3_06b.layer": "caption encoder"}
        core.utils.load_torch_file.return_value = (state, {})
        core.sd.load_state_dict_guess_config.return_value = (None, None, "vae", None)
        core.sd.load_diffusion_model.return_value = "base"
        modules = {"comfy": core, "comfy.supported_models_base": mock.Mock(),
                   "comfy.text_encoders.ace15": text}
        weights = {"checkpoint": "aio.safetensors", "lego": "base.safetensors"}
        with mock.patch.dict(sys.modules, modules), mock.patch.object(ace_edit, "runtime_path", str):
            model, _, vae = ace_edit.load_components(weights, lego=True)
        self.assertEqual((model, vae), ("base", "vae"))
        text.te.assert_called_once_with(lm_model="qwen3_06b")
        self.assertEqual(core.sd.CLIP.call_args.kwargs["state_dict"],
                         {"qwen3_06b.layer": "caption encoder"})
        options = core.sd.load_state_dict_guess_config.call_args.kwargs
        self.assertFalse(options["output_model"] or options["output_clip"])
        self.assertTrue(core.sd.load_diffusion_model.call_args.args[0].endswith(weights["lego"]))

        # The same parts from files of their own. The checkpoint is not opened.
        core.utils.load_torch_file.side_effect = lambda path, **_: (
            {"model.layer": "caption encoder"} if path.endswith("encoder.safetensors") else {"decoder.layer": "vae"}, None)
        core.sd.VAE.return_value = "split vae"
        core.sd.load_state_dict_guess_config.reset_mock()
        weights = {"encoder": "encoder.safetensors", "vae": "vae.safetensors", "lego": "base.safetensors"}
        with mock.patch.dict(sys.modules, modules), mock.patch.object(ace_edit, "runtime_path", str):
            model, _, vae = ace_edit.load_components(weights, lego=True)
        self.assertEqual((model, vae), ("base", "split vae"))
        self.assertEqual(core.sd.CLIP.call_args.kwargs["state_dict"],
                         {"qwen3_06b.transformer.model.layer": "caption encoder"})
        self.assertEqual(core.sd.VAE.call_args.kwargs["sd"], {"decoder.layer": "vae"})
        core.sd.load_state_dict_guess_config.assert_not_called()


class DeliveryTests(unittest.TestCase):
    def setUp(self):
        tmp_root = ROOT / "data/artpipe/tmp"
        tmp_root.mkdir(parents=True, exist_ok=True)
        temp = tempfile.TemporaryDirectory(dir=tmp_root)
        self.addCleanup(temp.cleanup)
        self.dest = Path(temp.name)
        self.source = self.dest / "original.wav"
        self.pcm = (np.sin(np.arange(96000) * .02) * 6000).astype("<i2")
        with wave.open(str(self.source), "wb") as wav:
            wav.setparams((1, 2, 48000, 0, "NONE", ""))
            wav.writeframes(self.pcm.tobytes())

    def worker(self, spec, source, work, log):
        self.assertEqual(len(source), len(self.pcm))
        for track, seed in (spec["stems"] or {"": 17}).items():
            samples = np.sin(np.arange(spec["length"]) * .01 * seed) * .2
            samples = np.repeat(samples[:, None], 2, axis=1)
            samples.astype("<f4").tofile(work / (f"stem_{track}.f32" if track else "edit.f32"))
        return {"device": "cpu", "peak_allocated_bytes": 0}

    def edit(self, mode, **fields):
        job = step(mode=mode, input="$src", **fields)
        with mock.patch.object(sound, "_ace_worker", side_effect=self.worker):
            path = sound.sound(job, self.dest, lambda _: self.source, None)
        return wavcheck.read_wav16(path)[0]

    def test_edits_preserve_samples_outside_span(self):
        out = self.edit("repaint", region=[.5, 1.5])[:, 0]
        np.testing.assert_array_equal(out[:24000], self.pcm[:24000])
        np.testing.assert_array_equal(out[72000:], self.pcm[72000:])
        self.assertFalse(np.array_equal(out[24000:72000], self.pcm[24000:72000]))
        extended = self.edit("extend", seconds=2.75)[:, 0]
        self.assertEqual(len(extended), 132000)
        np.testing.assert_array_equal(extended[:96000], self.pcm)
        with self.assertRaisesRegex(ValueError, "exceeds"):
            self.edit("repaint", region=[1, 3])
        with self.assertRaisesRegex(ValueError, "exceed"):
            self.edit("extend", seconds=2)

    def test_source_header_checked_when_planning(self):
        path = self.source.relative_to(ROOT).as_posix()
        job = step(mode="extend", input=path, seconds=4)
        self.assertEqual(acestep.source_span(job, self.source), (192000, 96000, 192000))
        with self.assertRaisesRegex(ValueError, "exceeds"):
            step(mode="repaint", input=path, region=[1, 3])
        with wave.open(str(self.source), "wb") as wav:
            wav.setparams((1, 2, 44100, 0, "NONE", ""))
            wav.writeframes(self.pcm.tobytes())
        with self.assertRaisesRegex(ValueError, "48 kHz"):
            step(mode="stems", input=path, stems=["drums"])

    def test_stems_metadata_and_bundle(self):
        tracks = ["bass", "drums"]
        mix = self.edit("stems", stems=tracks, bpm=100, key="D minor")
        meta = json.loads((self.dest / "audio.json").read_text())
        self.assertEqual((meta["bpm"], meta["key"], meta["duration"]), (100, "D minor", 2))
        self.assertEqual(meta["stem_seeds"], {"bass": 17, "drums": 18})
        self.assertNotIn("warnings", meta)
        # Latent-frame (40/80 ms) broadband buzz or >=14 kHz static collapse on dry MIDI/sine inputs emits a caller warning.
        rng = np.random.default_rng(7)
        cell = rng.standard_normal((acestep.HOP * 2, 2)).astype(np.float32) * 0.25
        buzzed = np.tile(cell, (25, 1))
        self.assertIsNotNone(sound._stem_collapse_warning("bass", buzzed))
        self.assertEqual(mix.shape, (96000, 2))
        for leaf in ("music.wav", *meta["stems"].values()):
            pcm, rate = wavcheck.read_wav16(self.dest / leaf)
            self.assertEqual(rate, 48000)
            self.assertEqual(pcm.shape, mix.shape)
            check = wavcheck.analyze_pcm(pcm, rate)
            self.assertFalse(check["silent"] or check["hard_clipping"])
        job = step(mode="stems", input="$src", stems=tracks)
        run = mock.Mock(done={job["id"]: {}})
        run.verified.side_effect = lambda name, leaf="music.wav": self.dest / leaf
        files = [p.name for p in runs.Run.delivery(run, job)]
        self.assertEqual(files, ["music.wav", "audio.json", "stem_bass.wav", "stem_drums.wav"])
        self.assertEqual(runs.bundle_files([job])[job["id"]], files)

    def test_generate_metadata_and_exact_loop_length(self):
        job = step(loop=True, seconds=1.125, bpm=90, key="Gb major")
        data = self.pcm.astype("f4")[:, None].repeat(2, axis=1) / 32768
        render = mock.Mock()
        with mock.patch.object(sound, "_decode", return_value=data):
            path = sound.sound(job, self.dest, None, render)
        meta = json.loads((self.dest / "audio.json").read_text())
        self.assertEqual(meta["loop_samples"], [0, 54000])
        self.assertEqual((meta["bpm"], meta["key"], meta["seconds"]), (90, "Gb major", 1.125))
        self.assertEqual(wavcheck.read_wav16(path)[0].shape, (54000, 2))
        self.assertEqual(render.call_args_list[0].args[0]["6"]["inputs"]["seed"], 17)

    def test_how_much_longer_a_take_is_asked_for(self):
        def asked(**kw):
            job = main.validate({"goal": "music", "prompt": "Folk guitar and bass", "seed": 1, **kw})["steps"][0]
            return sound.audio_graph(job)[0]["5"]["inputs"]["seconds"] - kw["seconds"]

        words = {"lyrics": "[Verse]\nPaper boats on a silver stream"}
        for seconds in (30, 60, 120):
            self.assertAlmostEqual(asked(seconds=seconds, bpm=120), 10, delta=0.6)
            self.assertAlmostEqual(asked(seconds=seconds, bpm=120, **words), 4, delta=0.1)
        self.assertGreater(asked(seconds=60, bpm=120, ending="cut"), 15)

    def test_joins_use_the_asked_tempo_unless_the_measured_one_fits(self):
        job = main.validate({"goal": "music", "prompt": "Folk guitar", "bpm": 104, "seconds": 8, "seed": 1})["steps"][0]
        take = self._synth_progression([(45, 52, 57, 61, 64)] * 10, chord_s=1.0)
        # Beyond 0.60-1.75 times the asked tempo nothing is stretched.
        for pulse, used in ((52.5, 105), (210, 105), (41.75, 104), (104.5, 104.5)):
            tempo = {"pulse_bpm": pulse, "confidence": 0.5}
            with mock.patch.object(sound.music_tempo, "estimate_bpm", return_value=tempo), \
                    mock.patch.object(sound.music_ending, "finish", wraps=sound.music_ending.finish) as finish:
                sound._shape_music_take(take, job, 8 * 48000, 0)
            self.assertAlmostEqual(finish.call_args.kwargs["bpm"], used)

    def test_a_short_song_states_its_length_and_beds_get_no_ending(self):
        take = np.concatenate([self._synth_progression([(45, 52, 57, 61, 64)] * 24, chord_s=1.0),
                               np.zeros((10 * 48000, 2), np.float32)])
        out = self.dest / "short_song"
        out.mkdir()
        job = main.validate({"goal": "music", "prompt": "Folk song", "lyrics": "[Verse]\nPaper boats", "seconds": 30,
                             "seed": 1})["steps"][0]
        with mock.patch.object(sound, "_decode", return_value=take):
            path = sound.sound(job, out, None, mock.Mock())
        meta = json.loads((out / "audio.json").read_text())
        pcm, _ = wavcheck.read_wav16(path)
        self.assertAlmostEqual(meta["seconds"], 24.0, delta=0.1)
        self.assertEqual((len(pcm) / 48000, meta["duration"]), (meta["seconds"], meta["seconds"]))
        self.assertTrue(any("ends after 24.0 s of the 30 s asked" in w for w in meta["warnings"]))
        steps = main.validate({"goal": "score", "prompt": "Electric piano", "bars": 4, "bpm": 80, "audioloop": {}, "seed": 1})["steps"]
        self.assertEqual(steps[0]["ending"], "cut")
        for bad in ({"ending": "soft"}, {"ending": "auto", "loop": True}):
            with self.assertRaisesRegex(ValueError, "ending"):
                main.validate({"goal": "music", "prompt": "Piano", "seed": 1, **bad})

    def test_tempo_correction_nonsilent_tail_and_asked_vs_measured_report(self):
        # Prompt asks for 172 BPM in D minor over 8 s (loop=False), while the mocked generator
        # plays at 115 BPM in D minor for 14 s and leaves 6 s of dead silence at the tail.
        job = main.validate({
            "goal": "music",
            "prompt": "Fast 172 BPM breakbeat in D minor with piano chords and snare",
            "seconds": 8,
            "seed": 33,
        })["steps"][0]
        graph, length, blend = sound.audio_graph(job)
        self.assertEqual(length, 8 * 48000)
        self.assertEqual(blend, 0)
        # Longer pre-trim take requested so 1.5x tempo stretch and early cadence never run short.
        self.assertGreaterEqual(graph["5"]["inputs"]["seconds"], 14.0)
        self.assertEqual((graph["2"]["inputs"]["bpm"], graph["2"]["inputs"]["keyscale"]), (172, "D minor"))

        sr = 48000
        active_s, silent_s = 14.5, 6.0
        t = np.arange(round(active_s * sr), dtype=np.float64) / sr
        src_bpm = 115.0
        beat_s = 60.0 / src_bpm
        phase = (t % beat_s) / beat_s
        env = np.exp(-5.5 * phase)
        sig = np.zeros_like(t)
        for idx, midi in enumerate((62, 65, 69)):  # D minor triad
            freq = 440.0 * (2.0 ** ((midi - 69) / 12.0))
            sig += (0.28 if idx == 0 else 0.18) * env * (np.sin(2 * np.pi * freq * t) + 0.3 * np.sin(4 * np.pi * freq * t))
        rng = np.random.default_rng(19)
        sig += 0.08 * rng.standard_normal(len(t)) * np.exp(-26.0 * phase)
        active = np.stack([sig, sig], axis=1).astype(np.float32)
        raw_take = np.concatenate([active, np.zeros((round(silent_s * sr), 2), dtype=np.float32)], axis=0)

        out_dir = self.dest / "stretched"
        out_dir.mkdir()
        render = mock.Mock(return_value=out_dir / "raw.wav")
        with mock.patch.object(sound, "_decode", return_value=raw_take):
            path = sound.sound(job, out_dir, None, render)

        pcm, rate = wavcheck.read_wav16(path)
        self.assertEqual((rate, pcm.shape), (48000, (8 * 48000, 2)))
        meta = json.loads((out_dir / "audio.json").read_text())
        self.assertEqual(meta["engine"], "acestep_base")
        self.assertEqual(meta["asked_bpm"], 172)
        self.assertTrue(meta["tempo_corrected"])
        self.assertAlmostEqual(meta["raw_measured_bpm"], 115.0, delta=3.0)
        self.assertAlmostEqual(meta["measured_bpm"], 172.0, delta=4.0)
        self.assertEqual((meta["asked_key"], meta["measured_key"], meta["key_relation"]),
                         ("D minor", "D minor", "exact"))
        # Verify the piece plays on until its closing fade, without dead air.
        fade = round(meta["ending"].get("fade_seconds", 0.15) * sr)
        self.assertLessEqual(fade, 2 * sr)
        tail_slice = pcm[-fade - sr // 2 : -fade].astype(np.float64) / 32768.0
        tail_rms_db = 20.0 * np.log10(max(float(np.sqrt(np.mean(tail_slice ** 2))), 1e-9))
        self.assertGreater(tail_rms_db, -30.0)

    @staticmethod
    def _synth_progression(chords_midi, *, sr=48000, chord_s=2.0, harmonics=(1.0, 0.7, 0.55, 0.35, 0.30, 0.20)):
        """Synthesize a rich multi-harmonic stereo chord progression for key-estimation & pitch-shift tests."""
        parts = []
        n = round(chord_s * sr)
        t = np.arange(n, dtype=np.float64) / sr
        env = 0.75 + 0.25 * np.exp(-2.5 * (t % 0.5))
        for notes in chords_midi:
            seg = np.zeros(n, dtype=np.float64)
            for idx, midi in enumerate(notes):
                f0 = 440.0 * (2.0 ** ((midi - 69.0) / 12.0))
                weight = 0.34 if idx == 0 else 0.20
                for h_idx, h_amp in enumerate(harmonics, start=1):
                    if f0 * h_idx < sr * 0.45:
                        seg += weight * h_amp * env * np.sin(2.0 * np.pi * f0 * h_idx * t)
            parts.append(seg)
        mono = np.concatenate(parts, axis=0)
        mono /= max(float(np.max(np.abs(mono))), 1e-6) / 0.65
        return np.stack([mono, mono], axis=1).astype(np.float32)

    def test_estimate_key_resolves_dominant_heavy_minor_and_bass_overtones(self):
        import music_tempo

        # Dominant-heavy D minor: Dm -> A7 -> A -> Dm with strong 3rd/5th harmonics.
        dm_prog = self._synth_progression([
            (38, 50, 57, 62, 65),
            (45, 52, 57, 61, 67),
            (45, 57, 61, 64, 69),
            (38, 50, 57, 62, 65),
        ])
        est_dm = music_tempo.estimate_key(dm_prog, 48000, prefer_spelling="D minor")
        self.assertTrue(est_dm["tonal"])
        self.assertEqual(est_dm["key"], "D minor")

        # Sub-bass-driven F# minor (F#1 + F#2 + F#m triad) where 5th harmonic A# previously skewed toward F# major.
        fsm_prog = self._synth_progression([
            (30, 42, 57, 61, 66),
            (30, 42, 54, 57, 61),
            (38, 50, 57, 62, 66),
            (30, 42, 57, 61, 66),
        ])
        est_fsm = music_tempo.estimate_key(fsm_prog, 48000, prefer_spelling="F# minor")
        self.assertTrue(est_fsm["tonal"])
        self.assertEqual(est_fsm["key"], "F# minor")

        # Fast quarter/eighth-note upper-register melody + thin 2-voice chords without low bass (D minor & Ab major).
        dm_thin = self._synth_progression([
            (62, 65, 74), (62, 65, 77), (58, 62, 76), (58, 62, 74),
            (65, 69, 77), (64, 67, 76), (61, 69, 73), (62, 65, 74),
        ], chord_s=0.45)
        est_thin = music_tempo.estimate_key(dm_thin, 48000, prefer_spelling="D minor")
        self.assertTrue(est_thin["tonal"])
        self.assertEqual(est_thin["key"], "D minor")

    def test_drums_only_and_atonal_skip_key_enforcement(self):
        import music_tempo

        self.assertTrue(music_tempo.is_non_tonal_prompt(
            "Driving 128 BPM drum loop with punchy kick, crisp snare, bass drum and hi-hat"
        ))
        self.assertTrue(music_tempo.is_non_tonal_prompt("Atonal industrial noise texture"))
        self.assertFalse(music_tempo.is_non_tonal_prompt(
            "Fast 172 BPM breakbeat in D minor with piano chords and snare"
        ))

        # Even if a pitched waveform (E major) or explicit key is present, drums-only / atonal prompts
        # must never trigger seed retry, pitch shift, or key-miss warnings.
        e_major_take = self._synth_progression([(40, 52, 56, 59, 64)] * 4, chord_s=2.2)
        for idx, job_spec in enumerate([
            {"goal": "music", "prompt": "Driving 120 BPM drum loop with kick, snare, bass drum and hi-hat",
             "key": "A major", "seconds": 4, "seed": 501},
            {"goal": "music", "prompt": "Atonal metallic noise texture", "seconds": 4, "seed": 502},
        ]):
            job = main.validate(job_spec)["steps"][0]
            out_dir = self.dest / f"nontonal_{idx}"
            out_dir.mkdir()
            render = mock.Mock(return_value=out_dir / "raw.wav")
            with mock.patch.object(sound, "_decode", return_value=e_major_take):
                sound.sound(job, out_dir, None, render)
            self.assertEqual(render.call_count, 1)
            meta = json.loads((out_dir / "audio.json").read_text())
            self.assertTrue(meta["non_tonal"])
            self.assertIsNone(meta["measured_key"])
            self.assertEqual(meta["key_relation"], "non_tonal")
            self.assertFalse(meta["key_corrected"])
            self.assertEqual(meta["key_pitch_shift_semitones"], 0)
            self.assertIsNone(meta["key_retry_seed"])
            self.assertNotIn("warnings", meta)

    def test_key_miss_retries_new_seed_before_pitch_shift(self):
        job = main.validate({
            "goal": "music",
            "prompt": "Warm acoustic folk guitar and upright bass",
            "key": "A major",
            "bpm": 120,
            "seconds": 4,
            "seed": 100,
        })["steps"][0]
        # Pass 1 renders E major (fifth -> misses both A major and relative F# minor); Pass 2 hits A major.
        e_maj = self._synth_progression([
            (40, 52, 56, 59, 64),
            (45, 52, 57, 61, 64),
            (47, 54, 59, 63, 66),
            (40, 52, 56, 59, 64),
        ] * 2, chord_s=1.0)
        a_maj = self._synth_progression([
            (45, 52, 57, 61, 64),
            (38, 50, 54, 57, 62),
            (40, 52, 56, 59, 64),
            (45, 52, 57, 61, 64),
        ] * 2, chord_s=1.0)
        out_dir = self.dest / "retry_hit"
        out_dir.mkdir()
        p1, p2 = out_dir / "p1.wav", out_dir / "p2.wav"
        render = mock.Mock(side_effect=[p1, p2])
        with mock.patch.object(sound, "_decode", side_effect=[e_maj, a_maj]):
            sound.sound(job, out_dir, None, render)

        self.assertEqual(render.call_count, 2)
        self.assertEqual(render.call_args_list[0].args[0]["6"]["inputs"]["seed"], 100)
        self.assertEqual(render.call_args_list[1].args[0]["6"]["inputs"]["seed"], 100 + sound.KEY_RETRY_SEED_OFFSET)
        meta = json.loads((out_dir / "audio.json").read_text())
        self.assertEqual(meta["asked_key"], "A major")
        self.assertEqual(meta["raw_measured_key"], "E major")
        self.assertEqual(meta["measured_key"], "A major")
        self.assertEqual(meta["key_relation"], "exact")
        self.assertTrue(meta["key_corrected"])
        self.assertEqual(meta["key_action"], "seed_retry")
        self.assertEqual(meta["key_takes_made"], 2)
        self.assertEqual(meta["key_retry_seeds"], [100 + sound.KEY_RETRY_SEED_OFFSET])
        self.assertEqual(meta["key_pitch_shift_semitones"], 0)
        self.assertEqual(meta["seed"], 100 + sound.KEY_RETRY_SEED_OFFSET)
        self.assertNotIn("unshifted_file", meta)
        self.assertFalse((out_dir / "unshifted.wav").exists())
        self.assertNotIn("warnings", meta)

    def test_retry_judges_the_stretch_that_is_delivered(self):
        # The take only reaches the asked key after the delivered end, as a longer probe would still accept.
        e_maj = [(40, 52, 56, 59, 64), (45, 52, 57, 61, 64), (47, 54, 59, 63, 66), (40, 52, 56, 59, 64)]
        a_maj = [(45, 52, 57, 61, 64), (38, 50, 54, 57, 62), (40, 52, 56, 59, 64), (45, 52, 57, 61, 64)]
        late = self._synth_progression(e_maj + a_maj[:1] * 6, chord_s=1.0)
        hit = self._synth_progression(a_maj * 2, chord_s=1.0)
        for key, loop in (("A major", False), ("A major", True)):
            job = main.validate({"goal": "music", "prompt": "Folk guitar and bass", "key": key, "bpm": 120,
                                 "seconds": 4, "seed": 100, "loop": loop})["steps"][0]
            length = 4 * 48000
            judged = []
            measure = sound.music_tempo.estimate_key
            out_dir = self.dest / f"truth_{loop}"
            out_dir.mkdir()

            def record(samples, *args, **kwargs):
                judged.append(np.array(samples))
                return measure(samples, *args, **kwargs)

            with self.subTest(loop=loop), mock.patch.object(sound, "_decode", side_effect=[late, hit, hit, hit]), \
                    mock.patch.object(sound.music_tempo, "estimate_key", side_effect=record):
                path = sound.sound(job, out_dir, None, mock.Mock(side_effect=[out_dir / f"{i}.wav" for i in range(4)]))
                meta = json.loads((out_dir / "audio.json").read_text())
                delivered = wavcheck.read_wav16(path)[0].astype(np.float64) / 32768
                self.assertEqual({len(x) for x in judged}, {length})
                self.assertEqual(meta["measured_key"], measure(delivered, 48000, prefer_spelling=key)["key"])
                if not loop:
                    self.assertEqual((meta["raw_measured_key"], meta["key_takes_made"]), ("E major", 2))
                # One of the judged stretches is the delivered one, apart from gain and the end fades.
                mid = slice(48000, 96000)
                best = max(np.corrcoef(x[mid, 0], delivered[mid, 0])[0, 1] for x in judged)
                self.assertGreater(best, 0.999)

    def test_a_take_that_fails_keeps_the_best_one_and_a_cancelled_run_stops(self):
        job = main.validate({"goal": "music", "prompt": "Warm folk guitar", "key": "A major", "seconds": 4,
                             "seed": 100})["steps"][0]
        e_maj = self._synth_progression([(40, 52, 56, 59, 64), (45, 52, 57, 61, 64), (47, 54, 59, 63, 66),
                                         (40, 52, 56, 59, 64)] * 2, chord_s=1.0)
        out = self.dest / "retry_fails"
        out.mkdir()
        failure = RuntimeError("ComfyUI 1234 failed in KSampler out of memory")
        with mock.patch.object(sound, "_decode", return_value=e_maj):
            sound.sound(job, out, None, mock.Mock(side_effect=[out / "p1.wav", failure]))
            meta = json.loads((out / "audio.json").read_text())
            self.assertEqual((meta["seed"], meta["key_takes_made"]), (100, 1))
            self.assertTrue(any("failed in KSampler" in line for line in meta["warnings"]))
            with self.assertRaisesRegex(RuntimeError, "cancelled"):
                sound.sound(job, out, None, mock.Mock(side_effect=[out / "p1.wav", RuntimeError("Prompt 1 cancelled")]))

    def test_key_miss_applies_bounded_formant_pitch_shift_and_warns_when_far(self):
        import acceptance

        # Case 1: Asked A major; Pass 1 is E major (+7/-5 st), Pass 2 is D# major (6 st),
        # Pass 3 is B major (+2 st -> closest), Pass 4 is D major (+5 st). All 4 takes run (1 + 3 retries),
        # Pass 3 wins as closest, and shifts -2 semitones to hit A major cleanly.
        job = main.validate({
            "goal": "music",
            "prompt": "Indie vocal song with guitar and bass",
            "lyrics": "[Verse]\nMorning light across the floor",
            "key": "A major",
            "bpm": 120,
            "seconds": 4,
            "seed": 200,
        })["steps"][0]
        e_maj = self._synth_progression([
            (40, 52, 56, 59, 64),
            (45, 52, 57, 61, 64),
            (47, 54, 59, 63, 66),
            (40, 52, 56, 59, 64),
        ] * 2, chord_s=1.0)
        eb_maj = self._synth_progression([
            (39, 51, 55, 58, 63),
            (44, 51, 56, 60, 63),
            (46, 53, 58, 62, 65),
            (39, 51, 55, 58, 63),
        ] * 2, chord_s=1.0)
        b_maj = self._synth_progression([
            (47, 54, 59, 63, 66),
            (40, 52, 56, 59, 64),
            (42, 54, 58, 61, 66),
            (47, 54, 59, 63, 66),
        ] * 2, chord_s=1.0)
        d_maj = self._synth_progression([
            (38, 50, 54, 57, 62),
            (43, 50, 55, 59, 62),
            (45, 52, 57, 61, 64),
            (38, 50, 54, 57, 62),
        ] * 2, chord_s=1.0)
        out_shift = self.dest / "shift_hit"
        out_shift.mkdir()
        render_shift = mock.Mock(side_effect=[out_shift / f"p{i}.wav" for i in range(1, 5)])
        with mock.patch.object(sound, "_decode", side_effect=[e_maj, eb_maj, b_maj, d_maj]), \
                mock.patch("song_words.installed", return_value=True), mock.patch("song_words.count", return_value=5):
            wav_path = sound.sound(job, out_shift, None, render_shift)
        self.assertEqual(wav_path, out_shift / "music.wav")          # what @id gives the next step

        self.assertEqual(render_shift.call_count, 4)
        pcm, rate = wavcheck.read_wav16(wav_path)
        self.assertEqual((rate, pcm.shape), (48000, (4 * 48000, 2)))
        meta_shift = json.loads((out_shift / "audio.json").read_text())
        self.assertEqual(meta_shift["asked_key"], "A major")
        self.assertEqual(meta_shift["raw_measured_key"], "E major")
        self.assertEqual(meta_shift["measured_key"], "A major")
        self.assertEqual(meta_shift["key_relation"], "exact")
        self.assertEqual(meta_shift["key_takes_made"], 4)
        self.assertEqual(len(meta_shift["key_retry_seeds"]), 3)
        self.assertEqual(meta_shift["seed"], 200 + 2 * sound.KEY_RETRY_SEED_OFFSET)
        self.assertEqual(meta_shift["key_pitch_shift_semitones"], -2)
        self.assertEqual(meta_shift["key_action"], "seed_retry+pitch_shift")
        self.assertTrue(meta_shift["key_corrected"])
        self.assertEqual(meta_shift["unshifted_file"], "unshifted.wav")
        self.assertEqual(meta_shift["unshifted_key"], "B major")
        self.assertTrue((out_shift / "unshifted.wav").is_file())
        unshifted_pcm, unshifted_rate = wavcheck.read_wav16(out_shift / "unshifted.wav")
        self.assertEqual((unshifted_rate, unshifted_pcm.shape), (48000, (4 * 48000, 2)))
        run_mock = mock.Mock(done={job["id"]: {"files": {"music.wav": {}, "audio.json": {}, "unshifted.wav": {}}}})
        run_mock.verified.side_effect = lambda _name, leaf="music.wav": out_shift / leaf
        self.assertEqual([p.name for p in runs.Run.delivery(run_mock, job)], ["music.wav", "audio.json", "unshifted.wav"])
        batch = dict(job, batch_size=2)
        run_mock.done[job["id"]]["files"]["batch/0002/unshifted.wav"] = {}
        self.assertEqual([p.relative_to(out_shift).as_posix() for p in runs.Run.delivery(run_mock, batch)],
                         ["music.wav", "batch/0002/music.wav", "audio.json", "unshifted.wav", "batch/0002/unshifted.wav"])
        # Pre-roll warmup prevents Rubberband LPC formant startup spikes from dragging RMS down.
        self.assertGreater(meta_shift["rms_dbfs"], -16.0)
        self.assertNotIn("warnings", meta_shift)

        # Case 2: Asked Eb major; all 4 takes render A major (6 semitones away -> beyond +-2 semitone bound).
        job_far = main.validate({
            "goal": "music",
            "prompt": "Smooth chamber cue",
            "key": "Eb major",
            "bpm": 120,
            "seconds": 4,
            "seed": 300,
        })["steps"][0]
        a_maj = self._synth_progression([
            (45, 52, 57, 61, 64),
            (38, 50, 54, 57, 62),
            (40, 52, 56, 59, 64),
            (45, 52, 57, 61, 64),
        ] * 2, chord_s=1.0)
        out_far = self.dest / "far_warn"
        out_far.mkdir()
        render_far = mock.Mock(side_effect=[out_far / f"p{i}.wav" for i in range(1, 5)])
        with mock.patch.object(sound, "_decode", side_effect=[a_maj] * 4):
            sound.sound(job_far, out_far, None, render_far)

        self.assertEqual(render_far.call_count, 4)
        meta_far = json.loads((out_far / "audio.json").read_text())
        self.assertEqual(meta_far["asked_key"], "Eb major")
        self.assertEqual(meta_far["measured_key"], "A major")
        self.assertEqual(meta_far["key_takes_made"], 4)
        self.assertEqual(meta_far["key_pitch_shift_semitones"], 0)
        self.assertFalse(meta_far["key_corrected"])
        self.assertTrue(any("Requested key Eb major" in w for w in meta_far.get("warnings", [])))
        info = acceptance.Gates(job_far, {}).inspect(out_far / "audio.json", primary=False)
        self.assertTrue(any("Requested key Eb major" in w for w in info.get("warnings", [])))
        self.assertFalse((out_far / "unshifted.wav").exists())
        self.assertNotIn("unshifted_file", meta_far)

    def test_single_take_reports_undetermined_key_and_short_cut_take(self):
        rng = np.random.default_rng(7)
        noise = (0.15 * rng.standard_normal((sound.RATE * 6, 2))).astype(np.float32)
        _, meta_key, _ = sound._prepare_music_take(
            noise, {"kind": "music", "prompt": "synth", "key": "Eb major", "seconds": 6, "seed": 1}, sound.RATE * 6, 0
        )
        self.assertEqual(meta_key["key_relation"], "miss")
        self.assertTrue(any("Requested key Eb major" in w and "undetermined" in w for w in meta_key.get("warnings", [])))

        tone = (0.2 * np.sin(2 * np.pi * 220 * np.arange(sound.RATE * 5) / sound.RATE)[:, None] * np.ones((1, 2))).astype(np.float32)
        _, meta_short, _ = sound._prepare_music_take(
            tone, {"kind": "music", "prompt": "piano", "seconds": 20, "ending": "cut", "seed": 1}, sound.RATE * 20, 0
        )
        self.assertTrue(any("ends after 5.0 s of the 20 s asked" in w for w in meta_short.get("warnings", [])))

    def test_equal_key_rank_prefers_clean_ending_over_dead_silence_or_broken_cutoff(self):
        job = main.validate({
            "goal": "music",
            "prompt": "Warm acoustic pop song",
            "key": "A major",
            "bpm": 120,
            "seconds": 4,
            "seed": 400,
        })["steps"][0]
        # Pass 1: E major (fifth -> triggers retries).
        e_maj = self._synth_progression([
            (40, 52, 56, 59, 64), (45, 52, 57, 61, 64),
            (47, 54, 59, 63, 66), (40, 52, 56, 59, 64),
        ] * 2, chord_s=1.0)
        b_base = self._synth_progression([
            (47, 54, 59, 63, 66), (40, 52, 56, 59, 64),
            (42, 54, 58, 61, 66), (47, 54, 59, 63, 66),
        ] * 2, chord_s=1.0)
        # Pass 2: B major (+2 st) but dies into dead silence for the last 1.2 s of the 4 s window.
        b_dead = b_base.copy()
        b_dead[round(2.8 * 48000) : round(4.5 * 48000)] = 0.0
        # Pass 3: B major (+2 st) with an abrupt loud surge right across the 4.0 s cut boundary.
        b_broken = b_base.copy()
        b_broken[: round(3.75 * 48000)] *= 0.45
        b_broken[round(3.82 * 48000) : round(4.35 * 48000)] *= 1.45
        # Pass 4: B major (+2 st) with a natural phrase decay into 4.0 s.
        b_clean = b_base.copy()
        fade = np.linspace(1.0, 0.25, round(0.8 * 48000), dtype=np.float32)[:, None]
        b_clean[round(3.2 * 48000) : round(4.0 * 48000)] *= fade
        b_clean[round(4.0 * 48000) :] *= 0.20

        out_tie = self.dest / "tie_ending"
        out_tie.mkdir()
        render_tie = mock.Mock(side_effect=[out_tie / f"p{i}.wav" for i in range(1, 5)])
        with mock.patch.object(sound, "_decode", side_effect=[e_maj, b_dead, b_broken, b_clean]):
            sound.sound(job, out_tie, None, render_tie)

        meta = json.loads((out_tie / "audio.json").read_text())
        # Pass 2, 3 and 4 all share key rank (2, 2) (B major -> -2 st to A major); Pass 4 wins on clean ending.
        self.assertEqual(meta["seed"], 400 + 3 * sound.KEY_RETRY_SEED_OFFSET)
        self.assertEqual(meta["measured_key"], "A major")
        self.assertEqual(meta["unshifted_file"], "unshifted.wav")
        self.assertEqual(meta["unshifted_key"], "B major")

    def test_take_select_full_default_and_single_opt_out(self):
        # Generate mode defaults to full (up to 4 takes); single opts out to 1 take.
        with self.assertRaisesRegex(ValueError, "take_select"):
            contract.settings({"kind": "music", "engine": "acestep_base", "tags": "Piano", "take_select": "bogus"})
        with self.assertRaisesRegex(ValueError, "generate mode"):
            contract.settings({"kind": "music", "engine": "acestep_base", "mode": "extend",
                               "input": "$src", "seconds": 10, "tags": "Piano", "take_select": "full"})

        a_maj = self._synth_progression([
            (45, 52, 57, 61, 64), (38, 50, 54, 57, 62),
            (40, 52, 56, 59, 64), (45, 52, 57, 61, 64),
        ] * 2, chord_s=1.0)
        e_maj = self._synth_progression([
            (40, 52, 56, 59, 64), (45, 52, 57, 61, 64),
            (47, 54, 59, 63, 66), (40, 52, 56, 59, 64),
        ] * 2, chord_s=1.0)

        # take_select="single" stops after 1 take even on a key miss.
        job_single = main.validate({
            "goal": "music", "prompt": "Warm folk guitar", "key": "A major",
            "bpm": 120, "seconds": 4, "seed": 500, "take_select": "single",
        })["steps"][0]
        self.assertEqual(sound.key_takes(job_single), 1)
        out_single = self.dest / "single_take"
        out_single.mkdir()
        render_single = mock.Mock(side_effect=[out_single / "p1.wav", out_single / "p2.wav"])
        with mock.patch.object(sound, "_decode", side_effect=[e_maj, a_maj]):
            sound.sound(job_single, out_single, None, render_single)
        self.assertEqual(render_single.call_count, 1)
        meta_single = json.loads((out_single / "audio.json").read_text())
        self.assertEqual((meta_single["take_select"], meta_single["takes_tried"]), ("single", 1))

        # Omitting take_select uses full by default: retries when take 1 is in key but drops words, and picks take 2.
        job_full = main.validate({
            "goal": "music", "prompt": "Indie folk ballad", "key": "A major",
            "lyrics": "[Verse]\nPaper boats on silver water\nDrifting past the lantern light",
            "bpm": 120, "seconds": 4, "seed": 600,
        })["steps"][0]
        self.assertEqual(sound.key_takes(job_full), 4)
        out_full = self.dest / "full_words"
        out_full.mkdir()
        render_full = mock.Mock(side_effect=[out_full / f"p{i}.wav" for i in range(1, 5)])
        word_checks = [
            {"words": 4, "missing_lines": [(2, "Drifting past the lantern light")], "cut_line": None},
            {"words": 10, "missing_lines": [], "cut_line": None},
        ]
        with (
            mock.patch.object(sound, "_decode", side_effect=[a_maj, a_maj]),
            mock.patch("song_words.installed", return_value=True),
            mock.patch("song_words.check", side_effect=word_checks),
            mock.patch.object(sound, "_full_take_tempo_status", return_value=(True, 0.01, 120.0)),
        ):
            sound.sound(job_full, out_full, None, render_full)
        self.assertEqual(render_full.call_count, 2)
        meta_full = json.loads((out_full / "audio.json").read_text())
        self.assertEqual(meta_full["take_select"], "full")
        self.assertEqual(meta_full["takes_tried"], 2)
        self.assertEqual(meta_full["seed"], 600 + sound.KEY_RETRY_SEED_OFFSET)
        self.assertEqual(len(meta_full["takes_summary"]), 2)
        self.assertFalse(meta_full["takes_summary"][0]["words_ok"])
        self.assertTrue(meta_full["takes_summary"][1]["words_ok"])

        # Half/double-time pulse equivalence in _full_take_tempo_status (matches sound.py ending tempo logic)
        with mock.patch("music_tempo.estimate_bpm", return_value={"pulse_bpm": 47.5, "confidence": 0.12}):
            ok_half, err_half, matched_half = sound._full_take_tempo_status(a_maj, len(a_maj), 0, {"bpm": 96})
        self.assertTrue(ok_half)
        self.assertLessEqual(err_half, sound.TEMPO_TOLERANCE)
        self.assertEqual(matched_half, 95.0)
        with mock.patch("music_tempo.estimate_bpm", return_value={"pulse_bpm": 115.0, "confidence": 0.6}):
            ok_off, err_off, _ = sound._full_take_tempo_status(a_maj, len(a_maj), 0, {"bpm": 96})
        self.assertFalse(ok_off)
        self.assertGreater(err_off, sound.TEMPO_TOLERANCE)
