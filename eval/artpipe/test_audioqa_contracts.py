"""Offline audio measurements and speech/model adapter contracts."""
from contextlib import nullcontext
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import audioqa
from music_grid import write_pcm


class Embedding(np.ndarray):
    def __new__(cls, value):
        return np.asarray(value, dtype=float).view(cls)

    def to(self, device):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return np.asarray(self)

    def norm(self, *, dim, keepdim):
        return Embedding(np.linalg.norm(self, axis=dim, keepdims=keepdim))

    def clamp_min(self, value):
        return np.maximum(self, value)

    def sum(self, dim=None, **kwargs):
        if dim is not None:
            kwargs["axis"] = dim
        return super().sum(**kwargs)

    def mean(self, dim=None, **kwargs):
        if dim is not None:
            kwargs["axis"] = dim
        return super().mean(**kwargs)


class AudioQaContracts(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_options_and_explicit_threshold_boundaries(self):
        opts = audioqa._params({"expected_frames": 128, "expected_time_reference": 0, "expected_loop_samples": [0, 64],
                               "device": "cpu", "max_true_peak_dbtp": -60., "silence_threshold_dbfs": -120.,
                               "max_tempo_drift_ms": 1.5, "min_loop_spectral_similarity": 0.})
        self.assertEqual(opts["expected"], {"frames": 128, "time_reference": 0, "loop_samples": [0, 64]})
        self.assertEqual((opts["device"], opts["max_true_peak_dbtp"], opts["silence_threshold_dbfs"],
                          opts["max_tempo_drift_ms"], opts["min_loop_spectral_similarity"]), ("cpu", -60., -120., 1.5, 0.))
        self.assertEqual((audioqa._params({})["device"], audioqa._params({})["max_loop_rms_diff_db"]), ("auto", 3.))
        self.assertEqual(audioqa._params({"max_loop_onset_ratio": .5})["max_loop_onset_ratio"], .5)
        for options, error in (
            ({"expected_time_reference": -1}, "^invalid expected_time_reference$"),
            ({"max_true_peak_dbtp": -60.5}, "max_true_peak_dbtp must be >= -60"),
            ({"silence_threshold_dbfs": -120.5}, "silence_threshold_dbfs must be >= -120"),
        ):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, error):
                audioqa._params(options)
        with patch.object(audioqa, "_runtime_home", return_value=self.root):
            self.assertEqual(audioqa._packages_dir(), self.root / "packages/audioqa")
            self.assertEqual(audioqa._whisper_model_dir(), self.root / "models/audioqa/faster-whisper-large-v3-turbo")

    def test_loudness_windows_silence_edges_and_peak_measurement(self):
        # A low rate bypasses both weighting stages and makes the window sums exact.
        pcm = np.concatenate([np.zeros(12), np.full(320, .25), np.zeros(68)])
        self.assertEqual(audioqa.measure_loudness(pcm, 64), {
            "integrated_lufs": -12.90, "momentary_max_lufs": -12.73, "short_term_max_lufs": -12.73,
        })
        self.assertEqual(audioqa.measure_silence(np.array([0., 0., .2, .2, 0., 0.]), 100, -20.), {
            "silence_ratio": .4, "active_seconds": .036, "leading_silence_s": .01, "trailing_silence_s": .01,
        })
        self.assertEqual(audioqa.measure_silence(np.zeros(5), 100, -30.)["leading_silence_s"], .05)
        self.assertEqual(audioqa.measure_silence(np.array([.1]), 100, -20.)["silence_ratio"], 0.)
        _, peak = audioqa.measure_true_peak(np.array([[.125], [-.125], [.125], [-.125]]))
        self.assertEqual(peak, -17.02)
        self.assertEqual(len(audioqa._k_weighting_filters(3600)), 2)
        self.assertEqual(len(audioqa._k_weighting_filters(100)), 1)
        shelf, _ = audioqa._k_weighting_filters(48000)
        np.testing.assert_allclose(shelf[0], [1.535124859587, -2.691696189406, 1.198392810853], atol=1e-12)
        self.assertEqual(audioqa.measure_silence(np.array([.00095]), 100)["silence_ratio"], 1.)
        self.assertEqual(audioqa.measure_silence(np.array([.095]), 100, -20.)["silence_ratio"], 1.)
        self.assertEqual(audioqa.measure_loudness(np.r_[0., 0., np.ones(8) * .25], 10)["integrated_lufs"], -13.22)
        quiet = .22941573387056177
        self.assertEqual(audioqa.measure_loudness(np.array([quiet, 1.]), 1),
                         {"integrated_lufs": -.69, "momentary_max_lufs": -.69, "short_term_max_lufs": -3.48})
        # One complete momentary window, tuned to the rounding boundary.
        window = np.array([8, 7, 5, 9, 6, 5, 5, 3, 1, 6, 9, 1, 9, 9, 3, 7, 2, 8, 8, 4, 1, 10, 5, 9])
        self.assertEqual(audioqa.measure_loudness(window / 15 * .605015657133232, 60),
                         {"integrated_lufs": -12.35, "momentary_max_lufs": -12.35, "short_term_max_lufs": -12.35})
        impulse = np.array([[1.], [0.], [0.], [0.]])
        np.testing.assert_allclose(audioqa._apply_biquad(impulse, [1., 0., 0.], [1., .5, 0.]).ravel(),
                                   [1., -.5, .25, -.125], atol=1e-10)

    def test_loop_reports_exact_stft_similarity_and_boundary_cutoffs(self):
        ramp = np.arange(512)
        pcm = (np.sin(ramp / 23.) * 8192).astype("<i2")[:, None]
        opts = audioqa._params({"max_loop_jump": .012, "loop_window_ms": 50.})
        result, warnings = audioqa.analyze_loop(pcm, 4800, opts)
        self.assertEqual({key: result[key] for key in ("window_ms", "boundary_jump_pcm", "spectral_similarity",
                                                       "seam_spectral_flux_ratio", "seam_onset_ratio",
                                                       "head_onset_mean", "tail_onset_mean", "head_tail_onset_ratio")},
                         {"window_ms": 50., "boundary_jump_pcm": 1837, "spectral_similarity": .9994,
                          "seam_spectral_flux_ratio": 2.287, "seam_onset_ratio": 2.986,
                          "head_onset_mean": .00401, "tail_onset_mean": .009, "head_tail_onset_ratio": 2.242})
        self.assertEqual(result["click_risk"], True)
        self.assertTrue(warnings)
        silence, _ = audioqa.analyze_loop(np.zeros((40, 1), dtype="<i2"), 48000, opts)
        self.assertEqual((silence["seam_spectral_flux_ratio"], silence["spectral_similarity"],
                          silence["head_onset_mean"], silence["head_tail_onset_ratio"]), (1., 1., 0., 1.))
        one_sided = np.r_[np.zeros(32), np.ones(32) * .125].astype(np.float32).reshape(-1, 1)
        report, _ = audioqa.analyze_loop(one_sided, 640, opts)
        self.assertEqual((report["head_rms_dbfs"], report["tail_rms_dbfs"], report["tail_head_rms_diff_db"]),
                         (None, -18.06, 96.))
        for sr, n, fft, onset, flux in ((100, 64, 16, .0788, 9.196),
                                        (4800, 2048, 128, .00401, 2.722)):
            pcm = (np.sin(np.arange(n) / 23.) * 8192).astype("<i2")[:, None]
            with patch.object(audioqa, "_stft_mag", wraps=audioqa._stft_mag) as stft:
                report, _ = audioqa.analyze_loop(pcm, sr, opts)
            self.assertEqual([call.args[1] for call in stft.call_args_list[-2:]], [fft, fft])
            self.assertEqual((report["head_onset_mean"], report["seam_spectral_flux_ratio"]), (onset, flux))
        t = np.arange(17)
        short = (np.sin(t / 11.) * np.where(t >= 8, .05, .19) * 32768).astype(np.int16)[:, None]
        short_report, _ = audioqa.analyze_loop(short, 100, opts)
        self.assertEqual(short_report["seam_spectral_flux_ratio"], 6673.266)

    def test_word_alignment_and_fft_resampling_keep_order_length_and_nyquist(self):
        wer = audioqa.compute_wer("one two", "first second one two")
        self.assertEqual((wer["extra_words"], wer["insertions"], wer["wer"]), (["first", "second"], 2, 1.))
        for source, rates, expected in (
            ([1., -1., 1., -1.], (4, 8), [1., 0., -1., 0., 1., 0., -1., 0.]),
            ([1., 0., -1., 0., 1., 0., -1., 0.], (8, 4), [1., -1., 1., -1.]),
            ([], (4, 8), []), ([.5, .75], (4, 4), [.5, .75]),
        ):
            with self.subTest(source=source, rates=rates):
                signal = audioqa._resample_mono_f32(np.asarray(source), *rates)
                self.assertEqual(signal.dtype, np.float32)
                np.testing.assert_allclose(signal, expected, atol=1e-10)

    def test_transcript_uses_local_weights_and_keeps_only_nonempty_word_timings(self):
        (self.root / "model.bin").touch()
        segment = SimpleNamespace(text=" hello world ", words=[
            SimpleNamespace(word=" hello ", start=.01234, end=.23456, probability=.98765),
            SimpleNamespace(word="  "),
            SimpleNamespace(word="world", start=.25, end=.72, probability=.79),
        ])
        reader = Mock(return_value=(iter([segment]), SimpleNamespace(language="en", language_probability=.99123)))
        model = Mock(return_value=SimpleNamespace(transcribe=reader))
        path = self.root / "input.wav"
        write_pcm(path, np.full((160, 1), .25))
        with patch.object(audioqa, "_whisper_model_dir", return_value=self.root), \
                patch.object(audioqa, "_ensure_audioqa_packages"), \
                patch.dict(sys.modules, {"faster_whisper": SimpleNamespace(WhisperModel=model),
                                         "ctranslate2": SimpleNamespace(get_cuda_device_count=lambda: 2)}), \
                patch("host_info.resolve_runtime_device", return_value=("cuda:1", 1)), \
                patch("render_lock.render_lock", return_value=nullcontext()):
            data = audioqa.transcribe_audio(path, language="en", device="cuda")
        self.assertEqual(data, {"model": "faster-whisper-large-v3-turbo", "device": "cuda", "language": "en",
                                "language_probability": .9912, "transcript": "hello world", "words": [
            {"word": "hello", "start": .012, "end": .235, "probability": .9877},
            {"word": "world", "start": .25, "end": .72, "probability": .79},
        ]})
        self.assertEqual({k: model.call_args.kwargs[k] for k in ("device", "device_index", "local_files_only", "compute_type")},
                         {"device": "cuda", "device_index": 1, "local_files_only": True, "compute_type": "float16"})
        np.testing.assert_array_equal(reader.call_args.args[0], np.full(53, .25, np.float32))
        self.assertEqual(reader.call_args.kwargs, {"language": "en", "word_timestamps": True,
                                                   "beam_size": 5, "vad_filter": False})

    def test_local_clap_scores_cpu_and_cuda_and_releases_only_cuda_cache(self):
        (self.root / "model.safetensors").touch()
        language = SimpleNamespace(
            tokenizer=Mock(return_value={"labels": Embedding([[1.]])}),
            feature_extractor=Mock(return_value={"audio": Embedding([[1.]])}),
        )
        network = Mock()
        network.to.return_value = network
        network.get_text_features.return_value = SimpleNamespace(pooler_output=Embedding([[1., 0.]]))
        network.get_audio_features.return_value = Embedding([[3., 4.]])
        processor = Mock(from_pretrained=Mock(return_value=language))
        model = Mock(from_pretrained=Mock(return_value=network))
        torch = SimpleNamespace(cuda=SimpleNamespace(empty_cache=Mock()), set_num_threads=Mock(),
                                inference_mode=nullcontext,
                                stack=lambda xs, dim: Embedding(np.stack(xs, axis=dim)))
        dsp = np.zeros(20, np.float32)
        with patch.object(audioqa, "_clap_model_dir", return_value=self.root), \
                patch.dict(sys.modules, {"torch": torch, "transformers": SimpleNamespace(
                    ClapModel=model, ClapProcessor=processor,
                )}), patch("render_lock.render_lock", return_value=nullcontext()), \
                patch.object(audioqa, "_resolve_cuda_target", return_value=("cuda:1", 1)) as resolve:
            report = audioqa.score_clap(dsp, 48000, "fixture")
            self.assertEqual(report, {"model": "laion/larger_clap_general", "device": "cpu", "prompt": "fixture",
                                      "similarity": .6, "chunks": 1})
            torch.cuda.empty_cache.assert_not_called()
            resolve.assert_not_called()
            report = audioqa.score_clap(dsp, 48000, "fixture", device="cuda:1")
            self.assertEqual((report["device"], report["similarity"]), ("cuda:1", .6))
        torch.cuda.empty_cache.assert_called_once_with()
        resolve.assert_called_once_with("cuda:1", min_free_gib=2.)
        self.assertEqual(language.tokenizer.call_args.kwargs, {"return_tensors": "pt", "padding": True})
        self.assertEqual(model.from_pretrained.call_args.kwargs, {"local_files_only": True})

    def test_clap_balances_normalized_embeddings_across_multiple_chunks(self):
        (self.root / "model.safetensors").touch()
        processor = SimpleNamespace(tokenizer=lambda *a, **k: {}, feature_extractor=Mock(return_value={}))
        model = Mock()
        model.to.return_value = model
        model.get_text_features.return_value = Embedding([[1, 0]])
        model.get_audio_features.side_effect = [Embedding([[.3, .4]]), Embedding([[0, 3]])]
        torch = SimpleNamespace(set_num_threads=Mock(), inference_mode=nullcontext,
                                stack=lambda xs, dim: Embedding(np.stack(xs, axis=dim)))
        fake = SimpleNamespace(ClapModel=Mock(from_pretrained=Mock(return_value=model)),
                               ClapProcessor=Mock(from_pretrained=Mock(return_value=processor)))
        with patch.dict(sys.modules, {"torch": torch, "transformers": fake}), \
                patch.object(audioqa, "_clap_model_dir", return_value=self.root):
            report = audioqa.score_clap(np.zeros(480001, dtype=np.float32), 48000, "fixture")
        self.assertEqual((report["chunks"], report["similarity"]), (2, .3162))
        self.assertEqual([len(call.args[0][0]) for call in processor.feature_extractor.call_args_list], [480000, 240001])

    def test_local_packages_and_cuda_ordinals_can_be_inspected_without_hardware(self):
        local = self.root / "packages/audioqa"
        local.mkdir(parents=True)
        with patch.object(audioqa, "_runtime_home", return_value=self.root), patch.object(sys, "path", ["primary"]):
            audioqa._ensure_audioqa_packages()
            audioqa._ensure_audioqa_packages()
            self.assertEqual(sys.path, [str(local), "primary"])
        import host_info
        import setup_settings

        cuda = SimpleNamespace(is_available=lambda: False, mem_get_info=Mock(return_value=(2**32, 2**32)))
        with patch.dict(sys.modules, {"torch": SimpleNamespace(cuda=cuda)}), \
                patch.object(setup_settings, "configured_gpu_device", return_value=None), \
                patch.object(host_info, "resolve_runtime_device", return_value=("cuda:0", None)) as resolver:
            self.assertEqual(audioqa._resolve_cuda_target("cuda", 2.), ("cuda:0", 0))
            self.assertEqual(resolver.call_args.kwargs["cuda_count"], 0)
            cuda.mem_get_info.assert_called_once_with()
            cuda.is_available = lambda: True
            cuda.device_count = lambda: 2
            resolver.return_value = ("cuda:1", 1)
            self.assertEqual(audioqa._resolve_cuda_target("cuda:1", 2.), ("cuda:1", 1))
            self.assertEqual(resolver.call_args.kwargs["cuda_count"], 2)
            cuda.mem_get_info.assert_called_with(1)

    def test_audio_delivery_reports_loudness_thresholds_and_prompt_warning(self):
        path = self.root / "source.wav"
        samples = np.sin(np.arange(1600) * .2) * .25
        write_pcm(path, np.stack([samples, -samples], axis=1))
        score = Mock(return_value={"similarity": .1})
        opts = audioqa._params({"input": path.name, "prompt": "test cue", "max_silence_ratio": .25})
        report = audioqa.inspect_audio(path, opts, clap_scorer=score)
        self.assertIn("high mono downmix cancellation risk", report["warnings"])
        self.assertIn("CLAP prompt similarity 0.1000 below min_clap 0.2000", report["warnings"])
        self.assertEqual(report["thresholds"]["max_silence_ratio"], .25)
        np.testing.assert_array_equal(score.call_args.args[0].astype(float),
                                      np.rint(np.stack([samples, -samples], axis=1) * 32768) / 32768)
        with patch.object(audioqa, "inspect_audio", return_value=report):
            output = audioqa.audioqa({"input": path.name}, self.root, self.root.joinpath, None)
        self.assertEqual(output.read_text(), json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")

        spec = self.root / "spec.png"
        self.assertEqual(audioqa.write_spectrogram(np.zeros((64, 1)), 48000, spec), spec)
        with Image.open(spec) as image:
            self.assertEqual((image.size, image.getpixel((0, 0))), ((640, 256), (0, 0, 4)))
        audioqa.write_spectrogram(np.full((64, 1), .25), 48000, spec)
        with Image.open(spec) as image:
            self.assertEqual(image.getpixel((50, 255)), (252, 253, 191))
            self.assertEqual(image.getpixel((50, 0)), (0, 0, 4))
