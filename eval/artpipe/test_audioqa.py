"""Self-contained offline unit checks for tools/artpipe/audioqa.py."""

import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch
import wave

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import audioqa  # noqa: E402
import contract  # noqa: E402


def _forbid_render(*_args, **_kwargs):
    raise AssertionError("audioqa must not call ComfyUI render")


def _write_wav16(path: Path, pcm: np.ndarray, sample_rate: int) -> Path:
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(int(pcm.shape[1]))
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm.astype("<i2", copy=False).tobytes())
    return path


def _sine_pcm(freq: float, seconds: float, sr: int = 48000, amp: float = 0.25, channels: int = 2) -> np.ndarray:
    n = int(round(seconds * sr))
    t = np.arange(n, dtype=np.float64)
    sig = np.rint(amp * 32767.0 * np.sin(2.0 * np.pi * freq * t / sr)).astype(np.int16)
    return np.repeat(sig[:, None], channels, axis=1)


class AudioQATests(unittest.TestCase):
    def setUp(self):
        tmp_root = ROOT / "data/artpipe/tmp"
        tmp_root.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=tmp_root)
        self.addCleanup(self.temp.cleanup)
        self.dest = Path(self.temp.name)

    def test_score_clap_returns_result_and_clears_cache_only_on_cuda(self):
        (self.dest / "model.safetensors").touch()
        torch = MagicMock(inference_mode=nullcontext)

        def vector(*values):
            unit = Mock()
            unit.cpu.return_value.numpy.return_value = np.array([values])
            out = MagicMock(spec=["norm", "__truediv__"])
            out.__truediv__.return_value = unit
            return out
        transformers = SimpleNamespace(ClapModel=Mock(), ClapProcessor=Mock())
        model = transformers.ClapModel.from_pretrained.return_value.to.return_value
        model.get_text_features.return_value = vector(1, 0)
        model.get_audio_features.return_value = vector(.625, (1 - .625 ** 2) ** .5)
        processor = transformers.ClapProcessor.from_pretrained.return_value
        processor.tokenizer.return_value = {}
        processor.feature_extractor.return_value = {}
        for requested, resolved, cache_calls in (
            ("auto", "cpu", 0), ("cuda:1", "cuda:1", 1),
        ):
            with (
                self.subTest(device=requested),
                patch.dict(sys.modules, {"torch": torch, "transformers": transformers}),
                patch.dict(audioqa.os.environ),
                patch.object(audioqa, "_clap_model_dir", return_value=self.dest),
                patch.object(audioqa, "_resolve_cuda_target", return_value=("cuda:1", 1)),
                patch("render_lock.render_lock", return_value=nullcontext()) as lock,
            ):
                torch.cuda.empty_cache.reset_mock()
                result = audioqa.score_clap([0.25], 48000, "soft bell", device=requested)
                self.assertEqual(result, {
                    "model": "laion/larger_clap_general", "device": resolved,
                    "prompt": "soft bell", "similarity": 0.625, "chunks": 1,
                })
                self.assertEqual(torch.cuda.empty_cache.call_count, cache_calls)
                self.assertEqual(lock.call_count, cache_calls)

    def test_module_contract_and_describe(self):
        self.assertEqual(audioqa.REQUIRED, "input")
        fields = audioqa.FIELDS.split()
        for expected in (
            "input", "text", "transcribe", "language", "prompt", "bpm",
            "beats_per_bar", "loop", "loop_window_ms", "spectrogram", "device",
            "min_lufs", "max_lufs", "max_true_peak_dbtp", "max_clipped_samples",
            "silence_threshold_dbfs", "max_silence_ratio", "max_tempo_drift_ms",
            "max_loop_jump", "max_loop_rms_diff_db", "min_loop_spectral_similarity",
            "max_loop_seam_flux_ratio", "max_loop_onset_ratio", "max_wer", "min_clap",
        ):
            self.assertIn(expected, fields)
        self.assertTrue(callable(audioqa.validate))
        self.assertTrue(callable(audioqa.audioqa))
        if "audioqa" in contract.FIELDS:
            desc = contract.describe()["audioqa"]
            self.assertEqual(desc["required"], ["input"])
            self.assertEqual(desc["fields"], fields)
            self.assertEqual(desc["defaults"], audioqa.DEFAULTS)

    def test_validate_preflight(self):
        audioqa.validate({"input": "$audio"})
        audioqa.validate({
            "input": "@voice",
            "text": "Hello world.",
            "transcribe": True,
            "language": "en",
            "prompt": "Warm synth pad",
            "bpm": 120,
            "beats_per_bar": 4,
            "loop": True,
            "loop_window_ms": 400,
            "spectrogram": True,
            "device": "cpu",
            "min_lufs": -30.0,
            "max_lufs": -8.0,
            "max_true_peak_dbtp": -1.5,
            "max_clipped_samples": 2,
            "silence_threshold_dbfs": -55.0,
            "max_silence_ratio": 0.4,
            "max_tempo_drift_ms": 3.0,
            "max_loop_jump": 0.03,
            "max_loop_rms_diff_db": 2.5,
            "min_loop_spectral_similarity": 0.8,
            "max_loop_seam_flux_ratio": 2.0,
            "max_loop_onset_ratio": 2.0,
            "max_wer": 0.1,
            "min_clap": 0.25,
        })
        audioqa.validate({
            "input": "a.wav",
            "min_lufs": None,
            "max_lufs": None,
            "max_true_peak_dbtp": None,
            "max_silence_ratio": None,
            "max_wer": None,
            "min_clap": None,
        })

        bad_jobs = [
            "not-a-dict",
            {"input": "a.wav", "unknown": 1},
            {"input": ""},
            {"text": "   "},
            {"prompt": 123},
            {"language": ""},
            {"transcribe": "yes"},
            {"loop": 1},
            {"spectrogram": "true"},
            {"device": "tpu"},
            {"bpm": 0},
            {"bpm": 1001},
            {"bpm": True},
            {"bpm": float("nan")},
            {"beats_per_bar": 0},
            {"beats_per_bar": 33},
            {"beats_per_bar": 4.0},
            {"loop_window_ms": 10},
            {"loop_window_ms": 5000},
            {"min_lufs": -5.0, "max_lufs": -20.0},
            {"min_lufs": 1.0},
            {"max_true_peak_dbtp": 10.0},
            {"max_clipped_samples": -1},
            {"max_clipped_samples": True},
            {"silence_threshold_dbfs": 2.0},
            {"max_silence_ratio": 1.5},
            {"max_tempo_drift_ms": 0},
            {"max_loop_jump": 0},
            {"max_loop_rms_diff_db": -1},
            {"min_loop_spectral_similarity": 1.5},
            {"max_loop_seam_flux_ratio": 0},
            {"max_loop_onset_ratio": 0},
            {"max_wer": -0.1},
            {"min_clap": -2.0},
        ]
        for bad in bad_jobs:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    audioqa.validate(bad)

    def test_technical_lufs_true_peak_silence_and_clipping(self):
        sr = 48000
        # Clean 1 kHz stereo sine at ~ -12 dBFS peak -> passes neutral defaults.
        pcm = _sine_pcm(1000.0, 2.0, sr=sr, amp=0.25, channels=2)
        opts = audioqa._params({"input": "tone.wav", "bpm": 120, "beats_per_bar": 4})
        tech, warnings = audioqa.analyze_technical(pcm, sr, opts)
        self.assertEqual(warnings, [])
        self.assertEqual(tech["channels"], 2)
        self.assertEqual(tech["seconds"], 2.0)
        self.assertIsNotNone(tech["integrated_lufs"])
        self.assertGreater(tech["integrated_lufs"], -16.0)
        self.assertLess(tech["integrated_lufs"], -10.0)
        self.assertIsNotNone(tech["true_peak_dbtp"])
        self.assertAlmostEqual(tech["true_peak_dbtp"], tech["peak_dbfs"], delta=0.2)
        self.assertFalse(tech["true_peak_clipping"])
        self.assertEqual(tech["silence_ratio"], 0.0)
        self.assertTrue(tech["tempo_grid"]["on_grid"])

        # Intersample true peak overshoot: fs/4 cosine sampled at +/-45 deg gives 0.85 samples
        # (-1.41 dBFS sample peak) but 0.85 * sqrt(2) = 1.202 (+1.60 dBTP true peak).
        t = np.arange(sr // 2, dtype=np.float64)
        amp_cont = 0.85 / math.cos(0.25 * np.pi)
        intersample = np.rint(amp_cont * 32767.0 * np.cos(0.5 * np.pi * t + 0.25 * np.pi)).astype(np.int16)[:, None]
        tp_tech, tp_warn = audioqa.analyze_technical(intersample, sr, audioqa._params({"input": "tp.wav", "max_true_peak_dbtp": -1.0}))
        self.assertLess(tp_tech["peak_dbfs"], -1.3)
        self.assertGreater(tp_tech["true_peak_dbtp"], 0.5)
        self.assertTrue(tp_tech["true_peak_clipping"])
        self.assertTrue(any("true peak" in w for w in tp_warn))

        # Hard clipping respects explicit max_clipped_samples threshold.
        clipped = pcm.copy()
        clipped[100:103, 0] = 32767
        _, clip_w0 = audioqa.analyze_technical(clipped, sr, audioqa._params({"input": "c.wav", "max_clipped_samples": 0}))
        self.assertTrue(any("hard clipping" in w for w in clip_w0))
        _, clip_w5 = audioqa.analyze_technical(clipped, sr, audioqa._params({"input": "c.wav", "max_clipped_samples": 5, "max_true_peak_dbtp": 6.0}))
        self.assertFalse(any("hard clipping" in w for w in clip_w5))

        # Leading and trailing silence measurement.
        pad = np.zeros((sr // 2, 1), dtype=np.int16)
        mid = _sine_pcm(440.0, 1.0, sr=sr, amp=0.25, channels=1)
        padded = np.concatenate([pad, mid, pad], axis=0)
        sil_tech, sil_w = audioqa.analyze_technical(
            padded, sr, audioqa._params({"input": "s.wav", "max_silence_ratio": 0.4})
        )
        self.assertAlmostEqual(sil_tech["leading_silence_s"], 0.5, delta=0.03)
        self.assertAlmostEqual(sil_tech["trailing_silence_s"], 0.5, delta=0.03)
        self.assertAlmostEqual(sil_tech["silence_ratio"], 0.5, delta=0.05)
        self.assertTrue(any("silence ratio" in w for w in sil_w))

        # Pure silence fails.
        zeros = np.zeros((sr, 1), dtype=np.int16)
        z_tech, z_w = audioqa.analyze_technical(zeros, sr, audioqa._params({"input": "z.wav"}))
        self.assertTrue(z_tech["silent"])
        self.assertIsNone(z_tech["integrated_lufs"])
        self.assertTrue(any("silent" in w for w in z_w))

        # Explicit LUFS range thresholds.
        quiet = _sine_pcm(1000.0, 1.0, sr=sr, amp=0.01, channels=1)
        _, q_w = audioqa.analyze_technical(quiet, sr, audioqa._params({"input": "q.wav", "min_lufs": -25.0}))
        self.assertTrue(any("below min_lufs" in w for w in q_w))
        loud = _sine_pcm(1000.0, 1.0, sr=sr, amp=0.7, channels=2)
        _, l_w = audioqa.analyze_technical(loud, sr, audioqa._params({"input": "l.wav", "max_lufs": -12.0, "max_true_peak_dbtp": 0.0}))
        self.assertTrue(any("exceeds max_lufs" in w for w in l_w))

    def test_loop_perception_clean_and_defects(self):
        sr = 48000
        # 1) Seamless 2-second periodic stereo loop (400 Hz = 800 exact cycles).
        clean = _sine_pcm(400.0, 2.0, sr=sr, amp=0.25, channels=2)
        opts = audioqa._params({"input": "loop.wav", "loop": True})
        rep_clean, w_clean = audioqa.analyze_loop(clean, sr, opts)
        self.assertTrue(rep_clean["passed"], w_clean)
        self.assertFalse(rep_clean["click_risk"])
        self.assertGreater(rep_clean["spectral_similarity"], 0.99)
        self.assertLess(rep_clean["tail_head_rms_diff_db"], 0.1)

        # 2) Loudness imbalance across wrap despite zero boundary jump (mirrors score/music.wav defect).
        imbalanced = clean.astype(np.float64)
        # Attenuate first 500 ms by ~10 dB with smooth cosine ramp so PCM wrap jump stays tiny.
        n_half = sr // 2
        env = np.ones(len(imbalanced), dtype=np.float64)
        env[:n_half] = 0.316
        ramp = np.linspace(0.316, 1.0, sr // 10)
        env[n_half:n_half + len(ramp)] = ramp
        # Make exact last sample match first sample (0) so wavcheck boundary_jump_pcm is tiny.
        imbalanced = np.rint(imbalanced * env[:, None]).astype(np.int16)
        imbalanced[0] = 0
        imbalanced[-1] = 0
        rep_imb, w_imb = audioqa.analyze_loop(imbalanced, sr, opts)
        self.assertFalse(rep_imb["click_risk"])
        self.assertGreater(rep_imb["tail_head_rms_diff_db"], 9.0)
        self.assertFalse(rep_imb["passed"])
        self.assertTrue(any("RMS imbalance" in w for w in w_imb))

        # 3) Spectral discontinuity: 250 Hz in first half, 4000 Hz in second half.
        n_half_clip = sr
        t1 = np.arange(n_half_clip, dtype=np.float64)
        low_part = np.rint(0.25 * 32767.0 * np.sin(2.0 * np.pi * 250.0 * t1 / sr)).astype(np.int16)
        high_part = np.rint(0.25 * 32767.0 * np.sin(2.0 * np.pi * 4000.0 * t1 / sr)).astype(np.int16)
        spec_bad = np.concatenate([low_part, high_part])[:, None]
        rep_spec, w_spec = audioqa.analyze_loop(spec_bad, sr, opts)
        self.assertLess(rep_spec["spectral_similarity"], 0.5)
        self.assertFalse(rep_spec["passed"])
        self.assertTrue(any("spectral similarity" in w for w in w_spec))

        # 4) Abrupt seam click (half-cycle DC offset jump at wrap).
        click = clean.copy()
        click[-1, :] = -16000
        click[0, :] = 16000
        rep_click, w_click = audioqa.analyze_loop(click, sr, opts)
        self.assertTrue(rep_click["click_risk"])
        self.assertFalse(rep_click["passed"])
        self.assertTrue(any("boundary jump" in w for w in w_click))

        # 5) Onset imbalance: quiet steady tone at head, sharp percussive clicks in tail.
        onset_bad = _sine_pcm(400.0, 2.0, sr=sr, amp=0.15, channels=1).astype(np.float64)
        rng = np.random.default_rng(7)
        for pos in (int(1.55 * sr), int(1.70 * sr), int(1.85 * sr)):
            burst = rng.standard_normal(400) * np.hanning(400) * 18000.0
            onset_bad[pos:pos + 400, 0] += burst
        onset_pcm = np.clip(np.rint(onset_bad), -32767, 32767).astype(np.int16)
        rep_onset, w_onset = audioqa.analyze_loop(onset_pcm, sr, opts)
        self.assertGreater(rep_onset["head_tail_onset_ratio"], 2.5)
        self.assertFalse(rep_onset["passed"])
        self.assertTrue(any("onset" in w for w in w_onset))

    def test_wer_and_speech_analysis(self):
        exact = audioqa.compute_wer("The path is clear. We'll head back now!", "the path is clear we’ll head back now")
        self.assertEqual(exact["wer"], 0.0)
        self.assertEqual(exact["missing_words"], [])
        self.assertEqual(exact["extra_words"], [])
        self.assertEqual(exact["substitutions_detail"], [])
        self.assertEqual(exact["hits"], 8)

        for said, heard in (("closed at exactly eleven forty", "closed at exactly 1140"),
                            ("closed at eleven forty.", "closed at 11:40."),
                            ("we counted a hundred and five crates", "we counted 105 crates"),
                            ("two thousand three hundred and twenty-six", "2326"), ("one thousand and five", "1005"),
                            ("three, two, one", "3, 2, 1"), ("gate 7 and gate twelve", "gate seven and gate 12"),
                            ("Remember, the tide leaves the cellar dry, so we leave at a quarter to six.",
                             "Remember, the tide leaves the cellar dry, so we leave at ¼ to 6."),
                            ("wait half an hour or a half hour", "wait ½ an hour or ½ hour"),
                            ("three quarters of the barrels", "¾ of the barrels")):
            with self.subTest(said=said):
                self.assertEqual(audioqa.compute_wer(said, heard)["wer"], 0.0)
        self.assertEqual(audioqa.compute_wer("at eleven forty", "at 1114")["wer"], 0.5)
        self.assertEqual(audioqa.compute_wer("no one came", "no one")["missing_words"], ["came"])

        diff = audioqa.compute_wer(
            "the lights will turn on at sunset",
            "the light will quickly turn on at",
        )
        # 1 sub (lights->light), 1 ins (quickly), 1 del (sunset) over 7 ref words = 3/7
        self.assertEqual(diff["substitutions"], 1)
        self.assertEqual(diff["insertions"], 1)
        self.assertEqual(diff["deletions"], 1)
        self.assertEqual(diff["missing_words"], ["sunset"])
        self.assertEqual(diff["extra_words"], ["quickly"])
        self.assertEqual(diff["substitutions_detail"], [{"expected": "lights", "heard": "light"}])
        self.assertAlmostEqual(diff["wer"], 3.0 / 7.0, places=4)

        fake_words = [
            {"word": "The", "start": 0.0, "end": 0.12, "probability": 0.99},
            {"word": "path", "start": 0.13, "end": 0.41, "probability": 0.98},
        ]

        def mock_asr(_path, *, language=None, device="auto"):
            return {
                "model": "faster-whisper-large-v3-turbo",
                "device": device,
                "language": language or "en",
                "language_probability": 0.99,
                "transcript": "The path.",
                "words": fake_words,
            }

        opts_ok = audioqa._params({"input": "v.wav", "text": "The path.", "max_wer": 0.15})
        sp_ok, w_ok = audioqa.analyze_speech(Path("v.wav"), opts_ok, transcriber=mock_asr)
        self.assertTrue(sp_ok["passed"])
        self.assertEqual(sp_ok["wer"], 0.0)
        self.assertEqual(sp_ok["words"], fake_words)
        self.assertEqual(w_ok, [])

        opts_bad = audioqa._params({"input": "v.wav", "text": "The path is clear now.", "max_wer": 0.15})
        sp_bad, w_bad = audioqa.analyze_speech(Path("v.wav"), opts_bad, transcriber=mock_asr)
        self.assertFalse(sp_bad["passed"])
        self.assertEqual(sp_bad["missing_words"], ["is", "clear", "now"])
        self.assertTrue(any("WER" in w for w in w_bad))

        opts_sub = audioqa._params({"input": "v.wav", "text": "The gate.", "max_wer": 0.15})
        sp_sub, w_sub = audioqa.analyze_speech(Path("v.wav"), opts_sub, transcriber=mock_asr)
        self.assertFalse(sp_sub["passed"])
        self.assertTrue(any("substituted=" in w and "gate->path" in w for w in w_sub), w_sub)

    def test_prompt_adherence_clap_thresholds(self):
        samples = np.zeros((4800, 1), dtype=np.float64)

        def mock_clap(_samples, _sr, prompt, *, device="auto"):
            return {
                "model": "laion/larger_clap_general",
                "device": device,
                "prompt": prompt,
                "similarity": 0.3456,
                "chunks": 1,
            }

        opts_ok = audioqa._params({"input": "sfx.wav", "prompt": "Wooden door creak", "min_clap": 0.25})
        res_ok, w_ok = audioqa.analyze_prompt(samples, 48000, opts_ok, scorer=mock_clap)
        self.assertTrue(res_ok["passed"])
        self.assertEqual(res_ok["similarity"], 0.3456)
        self.assertEqual(w_ok, [])

        opts_fail = audioqa._params({"input": "sfx.wav", "prompt": "Wooden door creak", "min_clap": 0.50})
        res_fail, w_fail = audioqa.analyze_prompt(samples, 48000, opts_fail, scorer=mock_clap)
        self.assertFalse(res_fail["passed"])
        self.assertTrue(any("CLAP" in w for w in w_fail))

    def test_step_entrypoint_and_spectrogram_output(self):
        sr = 48000
        # 2.0 s = exact 1 bar at 120 BPM in 4/4 time.
        src = _write_wav16(self.dest / "clean.wav", _sine_pcm(440.0, 2.0, sr=sr, amp=0.25, channels=2), sr)
        out_dir = self.dest / "out_qa"
        out_dir.mkdir()

        out = audioqa.audioqa(
            {"kind": "audioqa", "input": "$audio", "loop": True, "bpm": 120, "spectrogram": True},
            out_dir,
            lambda _ref: src,
            _forbid_render,
        )
        self.assertEqual(out, out_dir / "audioqa.json")
        rep = json.loads(out.read_text(encoding="utf-8"))
        self.assertTrue(rep["ok"], rep["warnings"])
        self.assertEqual(rep["spectrogram"], "spectrogram.png")
        self.assertIsNone(rep["speech"])
        self.assertIsNone(rep["prompt_adherence"])
        self.assertTrue(rep["loop"]["passed"])

        spec_path = out_dir / "spectrogram.png"
        self.assertTrue(spec_path.is_file())
        with Image.open(spec_path) as im:
            self.assertEqual(im.mode, "RGB")
            self.assertGreaterEqual(im.width, 640)
            self.assertEqual(im.height, 256)

    def test_inspect_audio_with_injected_models_and_integrity_rejection(self):
        sr = 16000
        src = _write_wav16(self.dest / "voice.wav", _sine_pcm(300.0, 1.0, sr=sr, amp=0.2, channels=1), sr)
        opts = audioqa._params({
            "input": str(src),
            "text": "hello world",
            "prompt": "clean voice",
            "max_wer": 0.1,
            "min_clap": 0.2,
        })
        rep = audioqa.inspect_audio(
            src,
            opts,
            transcriber=lambda p, **kw: {
                "model": "faster-whisper-large-v3-turbo",
                "device": "cpu",
                "language": "en",
                "language_probability": 0.99,
                "transcript": "hello world",
                "words": [
                    {"word": "hello", "start": 0.0, "end": 0.4, "probability": 0.99},
                    {"word": "world", "start": 0.45, "end": 0.9, "probability": 0.98},
                ],
            },
            clap_scorer=lambda s, r, pr, **kw: {
                "model": "laion/larger_clap_general",
                "device": "cpu",
                "prompt": pr,
                "similarity": 0.42,
                "chunks": 1,
            },
        )
        self.assertTrue(rep["ok"], rep["warnings"])
        self.assertEqual(rep["speech"]["wer"], 0.0)
        self.assertEqual(rep["prompt_adherence"]["similarity"], 0.42)
        self.assertIn("max_wer", rep["thresholds"])
        self.assertIn("min_clap", rep["thresholds"])

        bad = self.dest / "bad.wav"
        bad.write_bytes(b"not a wav file")
        with self.assertRaises(ValueError):
            audioqa.audioqa({"input": str(bad)}, self.dest, Path, _forbid_render)


if __name__ == "__main__":
    unittest.main()
