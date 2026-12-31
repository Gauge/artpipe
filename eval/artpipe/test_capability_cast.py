from contextlib import nullcontext
import json
import os
import subprocess
from pathlib import Path
import sys
import tempfile
import types
import unittest
import wave
from unittest import mock

import numpy as np
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
from capabilities.cast import plan, run, worker
from capabilities.cast.run import measure
import main
import registry
import sound


class CastTests(unittest.TestCase):
    def test_plan_checks_cast_lines_and_declares_intermediate_tracks(self):
        step = {"language": "English", "device": "cpu", "lines": [{"id": "take_1", "text": "Hello"}]}
        plan.validate(step)
        self.assertEqual(plan.outputs(step), {"lines/take_1.wav": {"type": "audio", "deliver": False}})
        self.assertEqual(plan.needs(step), {"group": "qwen-cpu"})
        for changes in ({"language": "Auto"}, {"lines": []}):
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, "^Provide lines and an anchor language"):
                plan.validate({**step, **changes})
        for line in ({"id": "one", "text": "  "}, {"id": "one", "text": 3},
                     {"id": "bad id", "text": "Hello"}, {"id": "one", "text": "Hi", "language": "Auto"},
                     {"id": "one", "text": "Hi", "extra": "x"}, {"id": 42, "text": "Hi"}):
            with self.subTest(line=line), self.assertRaisesRegex(ValueError, "^Each line needs unique id, text and optional language"):
                plan.validate({**step, "lines": [line]})

    def test_cpu_budget_covers_the_measured_process_tree(self):
        resources = registry.PLUGINS["cast"]["resources"]
        self.assertEqual(resources["vram_mib"], 0)
        self.assertEqual(resources["ram_mib"], 6125.3 + 2066.7)

    def test_anchors_and_outputs(self):
        job = json.loads((ROOT / "workflows/artpipe/cast.json").read_text())
        main.validate(job)
        step = job["steps"][1]
        self.assertIn("lines/puerto.wav", plan.outputs(step))
        self.assertEqual(len(plan.weights(step, [])), 16)
        for bad in ("arrival", "../escape"):
            step["lines"][2]["id"] = bad
            with self.assertRaisesRegex(ValueError, "unique"):
                main.validate(job)

    def test_comparison_and_line_seeds(self):
        from unittest.mock import Mock
        self.assertEqual(worker.distance(["a", "b"], ["a", "c", "d"]), 2)
        self.assertNotEqual(worker.seed_for(7, "a"), worker.seed_for(7, "b"))
        path = Mock()
        path.read_text.return_value = json.dumps({"lines": [
            {"similarity": 0.6, "phone_error": 0.0}, {"similarity": 0.8, "phone_error": 0.3}]})
        self.assertEqual(measure({}, path), {"similarity": 0.6, "phone_error": 0.3})


class CastWorkerTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_distance_and_language_specific_pronunciation_units(self):
        self.assertEqual(worker.distance(["one", "two"], []), 2)
        self.assertEqual(worker.distance(["one", "two", "three"], ["one"]), 2)
        self.assertEqual(worker.distance([], ["one", "two"]), 2)
        self.assertEqual(worker.distance(["one", "two"], ["one", "two"]), 0)
        self.assertEqual(worker.seed_for(7, "a"), 1746844977)
        with mock.patch.object(worker.subprocess, "run", return_value=types.SimpleNamespace(stdout="e\u0301_n _a\n")) as espeak:
            self.assertEqual(worker.phones("  ", "en"), [])
            self.assertEqual(worker.phones("青い、灯。", "ja"), ["青", "い", "灯"])
            espeak.assert_not_called()
            for language, voice in (("zh", "cmn"), ("en", "en-us"), ("es", "es")):
                espeak.reset_mock()
                self.assertEqual(worker.phones("sample", language), ["é", "n", "a"])
                espeak.assert_called_once_with(["espeak-ng", "--stdin", "-q", "--ipa=1", "-v", voice],
                                               input="sample", text=True, check=True, capture_output=True)

    def test_synthesis_loads_once_clones_prompt_and_exports_each_seed(self):
        dtype = {name: object() for name in ("bfloat16", "float32")}
        torch = mock.Mock(**dtype)
        torch.inference_mode.return_value = nullcontext()
        torch.cosine_similarity.return_value.item.return_value = .12345678
        anchor = np.array([[1., 5.], [.25, .75]], dtype=np.float32)
        reader = mock.Mock(return_value=(anchor, 24000))
        model_load = mock.Mock()
        model = model_load.from_pretrained.return_value
        prompt = [types.SimpleNamespace(ref_spk_embedding=mock.Mock())]
        model.create_voice_clone_prompt.return_value = prompt
        wave = np.arange(72, dtype=np.float32).reshape(18, 4) / 100
        model.generate_voice_clone.return_value = ([wave, np.zeros(3)], 24000)
        decoded = np.full((144, 1), .2, dtype=np.float32)

        def export(pcm, flags, folder, sample_count, index):
            np.testing.assert_array_equal(pcm, decoded)
            self.assertEqual((flags, sample_count, index), ({"kind": "take"}, 144, 0))
            (folder / "audio.json").write_text("{}")
            take = folder / "take.wav"
            take.write_bytes(b"fixture speech")
            return take

        for device in ("cpu", "cuda"):
            with self.subTest(device=device):
                dest = self.root / device
                dest.mkdir()
                job = {"device": device, "seed": 12, "path": str(self.root / "anchor.wav"), "transcript": "A bell"}
                rows = [dict(id=name, text=text, language=lang, seed=seed, file=f"lines/{name}.wav")
                        for name, text, lang, seed in (("first", "one", "English", 3), ("next", "dos", "Spanish", 4))]
                model_load.reset_mock()
                torch.reset_mock()
                reader.reset_mock()
                with (
                    mock.patch.dict(sys.modules, {"torch": torch, "soundfile": types.SimpleNamespace(read=reader),
                                                 "qwen_tts": types.SimpleNamespace(Qwen3TTSModel=model_load)}),
                    mock.patch.object(worker, "runtime_home", self.root),
                    mock.patch.object(worker.capacity, "threads", return_value=2) as threads,
                    mock.patch.object(worker, "render_lock", return_value=nullcontext()) as lock,
                    mock.patch.object(sound, "_decode", return_value=decoded) as decode,
                    mock.patch.object(sound, "_export", side_effect=export),
                ):
                    worker.synthesize(job, dest, rows)
                threads.assert_called_once_with(8)
                torch.set_num_threads.assert_called_once_with(2)
                self.assertEqual(torch.manual_seed.call_args_list, [mock.call(12), mock.call(3), mock.call(4)])
                self.assertEqual(lock.call_count, int(device == "cuda"))
                model_load.from_pretrained.assert_called_once_with(
                    str(self.root / "models/voice/base"), local_files_only=True,
                    dtype=dtype["bfloat16" if device == "cuda" else "float32"],
                    device_map="cuda:0" if device == "cuda" else "cpu", attn_implementation="sdpa")
                reader.assert_called_once_with(job["path"], dtype="float32", always_2d=True)
                np.testing.assert_array_equal(model.create_voice_clone_prompt.call_args.kwargs["ref_audio"][0], [3., .5])
                self.assertEqual(model.create_voice_clone_prompt.call_args.kwargs["ref_audio"][1], 24000)
                self.assertEqual(model.create_voice_clone_prompt.call_args.kwargs["ref_text"], job["transcript"])
                self.assertEqual(model.generate_voice_clone.call_args_list,
                                 [mock.call(text=row["text"], language=row["language"], voice_clone_prompt=prompt) for row in rows])
                self.assertEqual(torch.cosine_similarity.call_args.kwargs, {"dim": 0})
                expected_decode = mock.call(["-f", "f32le", "-ar", "24000", "-ac", "1", "-i", "pipe:0"],
                                            1, wave.astype("<f4").tobytes())
                self.assertEqual(decode.call_args_list, [expected_decode] * 2)
                for row in rows:
                    self.assertEqual(row["similarity"], .12346)
                    self.assertEqual((dest / row["file"]).read_bytes(), b"fixture speech")
                self.assertFalse((dest / "audio.json").exists())

    def test_synthesis_rejects_nonfinite_or_short_audio(self):
        model_load = mock.Mock()
        torch = mock.Mock()
        torch.inference_mode.return_value = nullcontext()
        model = model_load.from_pretrained.return_value
        model.create_voice_clone_prompt.return_value = [types.SimpleNamespace(ref_spk_embedding=mock.Mock())]
        reader = mock.Mock(return_value=(np.ones((24, 1), np.float32), 24000))
        job = dict(device="cpu", seed=7, path="fixture.wav", transcript="tone")
        rows = [dict(id="short", seed=5, text="tone", language="English", file="lines/short.wav")]
        for i, invalid in enumerate((np.ones(71), np.full(100, np.nan))):
            folder = self.root / str(i)
            folder.mkdir()
            model.generate_voice_clone.return_value = ([invalid], 24000)
            with (
                mock.patch.dict(sys.modules, {"torch": torch, "soundfile": types.SimpleNamespace(read=reader),
                                             "qwen_tts": types.SimpleNamespace(Qwen3TTSModel=model_load)}),
                mock.patch.object(sound, "_decode") as decode,
                self.assertRaisesRegex(ValueError, "Invalid voice output for short"),
            ):
                worker.synthesize(job, folder, rows)
            decode.assert_not_called()

    def test_compare_measures_duration_phone_error_pitch_and_rms(self):
        signal = .3 * np.sin(2 * np.pi * 240 * np.arange(2001, dtype=float) / 48000)
        path = self.root / "voice.wav"
        row = {"language": "Japanese", "text": "青い鐘。"}
        model = mock.Mock()
        model.transcribe.return_value = ([types.SimpleNamespace(text=" 青い"), types.SimpleNamespace(text="灯。 ")], {})
        with mock.patch.object(sound, "_decode", return_value=signal[:, None]) as decode:
            worker.compare(model, row, path)
        decode.assert_called_once_with(["-i", str(path)], 1)
        args, kwargs = model.transcribe.call_args
        np.testing.assert_allclose(args[0], resample_poly(signal, 1, 3))
        self.assertEqual(kwargs, {"language": "ja", "beam_size": 3, "vad_filter": False})
        self.assertEqual(row, dict(language="Japanese", text="青い鐘。", heard="青い灯。", units="characters",
                                   expected=["青", "い", "鐘"], observed=["青", "い", "灯"], phone_error=.3333,
                                   seconds=.042, rms_dbfs=-13.47, units_per_second=71.96, pitch_hz=238.81))

    def test_compare_preserves_level_on_equal_stereo_anchor(self):
        rate = 48000
        t = np.arange(rate // 2) / rate
        tone = (np.sin(2 * np.pi * 220 * t) * (10 ** (-2.6 / 20)) * 32767).astype("<i2")
        mono_path = self.root / "anchor_mono.wav"
        stereo_path = self.root / "anchor_stereo.wav"
        for path, ch, data in ((mono_path, 1, tone), (stereo_path, 2, np.column_stack([tone, tone]))):
            with wave.open(str(path), "wb") as out:
                out.setnchannels(ch)
                out.setsampwidth(2)
                out.setframerate(rate)
                out.writeframes(data.tobytes())
        dec_mono = sound._decode(["-i", str(mono_path)], 1)
        dec_stereo = sound._decode(["-i", str(stereo_path)], 1)
        self.assertLess(float(np.max(np.abs(dec_stereo))), 0.80)
        np.testing.assert_allclose(dec_stereo, dec_mono, atol=1e-4)
        model = mock.Mock()
        model.transcribe.return_value = ([types.SimpleNamespace(text=" bell ")], {})
        row_mono = {"language": "English", "text": "bell"}
        row_stereo = {"language": "English", "text": "bell"}
        with mock.patch.object(worker, "phones", return_value=["b"]):
            worker.compare(model, row_mono, mono_path)
            worker.compare(model, row_stereo, stereo_path)
        self.assertAlmostEqual(row_stereo["rms_dbfs"], row_mono["rms_dbfs"], places=2)

    def test_compare_pitch_accepts_threshold_power_and_both_edge_lags(self):
        model = mock.Mock()
        model.transcribe.return_value = ([types.SimpleNamespace(text="fixture")], {})
        pcm = np.tile([-2., 4.], 1440)[:, None]
        samples = np.tile([-1., 1.], 480)
        for lag, value, expected in ((40, 6., 400.), (228, 6., 70.18), (229, 6., None), (55, 4., None)):
            with self.subTest(lag=lag, value=value):
                corr = np.zeros(1279)
                corr[639] = 10.
                corr[639 + lag] = value
                row = dict(language="English", text="fixture")
                with (
                    mock.patch.object(sound, "_decode", return_value=pcm),
                    mock.patch("scipy.signal.resample_poly", return_value=samples),
                    mock.patch.object(worker, "phones", return_value=["a"]),
                    mock.patch.object(np, "correlate", return_value=corr) as correlate,
                ):
                    worker.compare(model, row, "fixture.wav")
                self.assertEqual(correlate.call_count, 2)
                self.assertEqual(correlate.call_args.args[2], "full")
                self.assertEqual(row["pitch_hz"], expected)
                self.assertEqual(row["units"], "IPA")
                self.assertEqual(row["phone_error"], 0)

    def test_compare_rejects_silence_and_empty_pronunciation(self):
        model = mock.Mock()
        model.transcribe.return_value = ([], {})
        with mock.patch.object(sound, "_decode", return_value=np.zeros((1920, 1))):
            with self.assertRaisesRegex(ValueError, "Silent speech"):
                worker.compare(model, {"language": "Japanese", "text": "鐘"}, "fixture.wav")
            with self.assertRaisesRegex(ValueError, "No pronunciation units in 。"):
                worker.compare(model, {"language": "Japanese", "text": "。"}, "fixture.wav")

    def test_main_authors_cross_language_deltas_and_a_single_report(self):
        job = {"anchor": "anchor.wav", "digest": "fixture", "language": "English", "transcript": "A bell",
               "speaker": "generic", "seed": 5, "path": str(self.root / "anchor.wav"), "lines": [
                   {"id": "same", "text": "Same"}, {"id": "cross", "text": "鐘", "language": "Japanese"},
               ]}
        model = mock.Mock()

        def compare(whisper, row, path):
            self.assertIs(whisper, model.return_value)
            metrics = (
                ("IPA", -12.25, 12.5, None, .21) if "source" in row else
                ("IPA", -13.34, 13., 100., .33333) if row["id"] == "same" else
                ("characters", -7.1, 25., None, .12345)
            )
            row.update(zip(("units", "rms_dbfs", "units_per_second", "pitch_hz", "phone_error"), metrics))
            if "source" in row:
                self.assertEqual(path, job["path"])
            else:
                self.assertEqual(path, self.root / row["file"])

        with (
            mock.patch.dict(sys.modules, {"faster_whisper": types.SimpleNamespace(WhisperModel=model)}),
            mock.patch.object(worker, "runtime_home", self.root),
            mock.patch.object(worker.capacity, "threads", return_value=2),
            mock.patch.object(worker, "synthesize") as synthesize,
            mock.patch.object(worker, "compare", side_effect=compare),
        ):
            worker.main(job, self.root)
        model.assert_called_once_with(str(self.root / "models/audioqa/faster-whisper-large-v3-turbo"),
                                      device="cpu", compute_type="int8", cpu_threads=2, local_files_only=True)
        expected_anchor = dict(source="anchor.wav", sha256="fixture", language="English", text="A bell",
                               units="IPA", rms_dbfs=-12.25, units_per_second=12.5, pitch_hz=None, phone_error=.21)
        same = dict(id="same", text="Same", language="English", file="lines/same.wav", seed=worker.seed_for(5, "same"),
                    units="IPA", rms_dbfs=-13.34, units_per_second=13., pitch_hz=100., phone_error=.33333,
                    delta={"rms_dbfs": -1.09, "units_per_second": .5, "phone_error": .1233})
        cross = dict(id="cross", text="鐘", language="Japanese", file="lines/cross.wav",
                     seed=worker.seed_for(5, "cross"), units="characters", rms_dbfs=-7.1, units_per_second=25.,
                     pitch_hz=None, phone_error=.12345, delta={"rms_dbfs": 5.15})
        expected = {"speaker": "generic", "anchor": expected_anchor, "lines": [same, cross]}
        self.assertEqual((self.root / "cast.json").read_text(), json.dumps(expected, indent=2, ensure_ascii=False) + "\n")
        synthesize.assert_called_once_with(job, self.root, [same, cross])

    def test_main_rejects_nonfinite_report_values(self):
        job = {"anchor": "anchor.wav", "digest": "fixture", "language": "English", "transcript": "A bell",
               "speaker": "generic", "seed": 5, "path": str(self.root / "anchor.wav"), "lines": []}

        def compare(_model, row, _path):
            row["rms_dbfs"] = float("nan")

        with (
            mock.patch.dict(sys.modules, {"faster_whisper": types.SimpleNamespace(WhisperModel=mock.Mock())}),
            mock.patch.object(worker, "synthesize"),
            mock.patch.object(worker, "compare", side_effect=compare),
            self.assertRaisesRegex(ValueError, "Out of range float values"),
        ):
            worker.main(job, self.root)
        self.assertFalse((self.root / "cast.json").exists())


class CastRunnerTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.dest = self.root / "cast-output"
        self.dest.mkdir()
        self.anchor = self.root / "anchor.wav"
        with wave.open(str(self.anchor), "wb") as wav:
            wav.setparams((1, 2, 8000, 0, "NONE", ""))
            wav.writeframes(bytes(64))

    def test_dispatch_uses_project_dependencies_offline_and_suppresses_cuda_for_cpu(self):
        cache = self.root / "data/artpipe/qwen"
        self.assertFalse(cache.exists())
        self.assertEqual(run.measure({}, self.fake_report()), {"similarity": .6, "phone_error": .33})

        def invoke(command, **kwargs):
            self.assertEqual(command, [sys.executable, "-B", "-m", "capabilities.cast.worker", str(self.dest)])
            self.assertTrue(kwargs["text"])
            self.assertEqual(kwargs["stderr"], subprocess.STDOUT)
            self.assertEqual(Path(kwargs["stdout"].name), self.dest / "cast.log")
            kwargs["stdout"].write("worker fixture completed\n")
            job = json.loads(kwargs["input"])
            self.assertEqual(job, step | {"path": str(self.anchor), "digest": run.sha(self.anchor)})
            env = kwargs["env"]
            keys = ("PYTHONPATH", "ARTPIPE_HOME", "HOME", "NUMBA_CACHE_DIR", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE",
                    "HF_HUB_DISABLE_TELEMETRY", "TOKENIZERS_PARALLELISM", "CUDA_CACHE_PATH", "OMP_NUM_THREADS",
                    "CUDA_VISIBLE_DEVICES")
            selected = {key: env.get(key) for key in keys}
            self.assertEqual(selected, {
                "PYTHONPATH": os.pathsep.join(map(str, (ROOT / "tools/artpipe", self.root / "packages/voice",
                                                      self.root / "packages/audioqa"))),
                "ARTPIPE_HOME": str(self.root), "HOME": str(cache), "NUMBA_CACHE_DIR": str(cache / "numba"),
                "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
                "TOKENIZERS_PARALLELISM": "false", "CUDA_CACHE_PATH": str(cache / "cuda"),
                "OMP_NUM_THREADS": "3", "CUDA_VISIBLE_DEVICES": "" if step["device"] == "cpu" else "2",
            })
            self.assertTrue(cache.is_dir())
            return types.SimpleNamespace(returncode=0)

        for device in ("cpu", "cuda"):
            step = {"anchor": "anchor.wav", "device": device, "speaker": "fixture"}
            with (
                mock.patch.object(run, "runtime_home", self.root),
                mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "2"}),
                mock.patch.object(run.capacity, "threads", return_value=3) as threads,
                mock.patch.object(run.subprocess, "run", side_effect=invoke) as subprocess_run,
            ):
                self.assertEqual(run.run(step, self.dest, self.root.joinpath, None), self.dest / "cast.json")
            threads.assert_called_once_with(8)
            subprocess_run.assert_called_once()
            self.assertEqual((self.dest / "cast.log").read_text(), "worker fixture completed\n")

    def fake_report(self):
        dest = self.dest / "fixture-report.json"
        dest.write_text(json.dumps({"lines": [{"similarity": .89, "phone_error": .33},
                                             {"similarity": .6, "phone_error": .04}]}), encoding="utf-8")
        return dest

    def test_invalid_anchor_stops_before_worker_and_failure_keeps_exact_log_tail(self):
        step = {"anchor": "anchor.wav", "device": "cpu"}
        with mock.patch.object(run, "runtime_home", self.root), mock.patch.object(run.subprocess, "run") as spawn:
            (self.root / "bad.wav").write_bytes(b"bad audio")
            with self.assertRaises((EOFError, wave.Error, ValueError)):
                run.run(step | {"anchor": "bad.wav"}, self.dest, self.root.joinpath, None)
            spawn.assert_not_called()

            def failed(*args, **kwargs):
                kwargs["stdout"].write("early lines\n" + "a" * 648 + "終!")
                return types.SimpleNamespace(returncode=8)

            spawn.side_effect = failed
            with self.assertRaises(RuntimeError) as raised:
                run.run(step, self.dest, self.root.joinpath, None)
        self.assertEqual(str(raised.exception), f"See {self.dest / 'cast.log'}: " + "a"*648 + "終!")
        self.assertTrue((self.dest / "cast.log").read_text().startswith("early lines\n"))
