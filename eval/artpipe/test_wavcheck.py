"""Self-contained offline unit checks for tools/artpipe/wavcheck.py."""

import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
import wave

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import wavcheck  # noqa: E402


def _forbid_render(*_args, **_kwargs):
    raise AssertionError("wavcheck is CPU-only and must not call render")


def _write_wav16(path: Path, pcm: np.ndarray, sample_rate: int) -> Path:
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(int(pcm.shape[1]))
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm.astype("<i2", copy=False).tobytes())
    return path


def _wav_header(channels: int, sample_rate: int, bits: int, data_bytes: int) -> bytes:
    byte_rate = sample_rate * channels * (bits // 8)
    block_align = channels * (bits // 8)
    return struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF", 36 + data_bytes, b"WAVE",
        b"fmt ", 16, 1, channels, sample_rate, byte_rate, block_align, bits,
        b"data", data_bytes,
    )


class WavCheckTests(unittest.TestCase):
    def setUp(self):
        tmp_root = ROOT / "data/artpipe/tmp"
        tmp_root.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=tmp_root)
        self.addCleanup(self.temp.cleanup)
        self.dest = Path(self.temp.name)

    def test_module_contract(self):
        self.assertEqual(
            wavcheck.FIELDS.split(),
            ["input", "bpm", "beats_per_bar", "loop", "reference", "true_peak_dbtp"],
        )
        self.assertEqual(wavcheck.REQUIRED, "input")
        self.assertTrue(callable(wavcheck.wavcheck))
        self.assertTrue(callable(wavcheck.validate))

    def test_validate_preflight(self):
        wavcheck.validate({"input": "$audio"})
        wavcheck.validate({"input": "@clip", "bpm": 80, "beats_per_bar": 4, "loop": True})
        wavcheck.validate({"bpm": 128.5, "beats_per_bar": 3, "loop": False})

        bad_jobs = [
            "not-a-dict",
            {"input": "a.wav", "unknown": 1},
            {"input": ""},
            {"input": 123},
            {"bpm": 0},
            {"bpm": -80},
            {"bpm": 1001},
            {"bpm": True},
            {"bpm": "80"},
            {"bpm": None},
            {"bpm": float("nan")},
            {"bpm": float("inf")},
            {"beats_per_bar": 0},
            {"beats_per_bar": 33},
            {"beats_per_bar": 4.0},
            {"beats_per_bar": True},
            {"beats_per_bar": None},
            {"loop": 1},
            {"loop": "true"},
            {"loop": None},
        ]
        for bad in bad_jobs:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    wavcheck.validate(bad)

    def test_synthetic_stereo_loop_and_tempo_wav(self):
        # 1 bar at 80 BPM, 4/4, 1000 Hz = 3000 frames (3.0 s)
        sr, frames = 1000, 3000
        t = np.arange(frames, dtype=np.float64)
        tone = np.rint(12000.0 * np.cos(2.0 * np.pi * 10.0 * t / sr)).astype(np.int16)
        stereo = np.stack([tone, tone], axis=1)
        src = _write_wav16(self.dest / "loop.wav", stereo, sr)

        out_dir = self.dest / "out_loop"
        out_dir.mkdir()
        out = wavcheck.wavcheck(
            {"kind": "wavcheck", "input": "$audio", "bpm": 80, "beats_per_bar": 4, "loop": True},
            out_dir,
            lambda _ref: src,
            _forbid_render,
        )
        self.assertEqual(out, out_dir / "wavcheck.json")
        rep = json.loads(out.read_text(encoding="utf-8"))
        self.assertTrue(rep["ok"])
        self.assertTrue(rep["integrity_ok"])
        self.assertEqual(rep["channels"], 2)
        self.assertEqual(rep["sample_rate"], sr)
        self.assertEqual(rep["frames"], frames)
        self.assertEqual(rep["seconds"], 3.0)
        self.assertFalse(rep["silent"])
        self.assertFalse(rep["hard_clipping"])
        self.assertEqual(rep["clipped_samples"], 0)
        self.assertEqual(rep["mono_downmix"]["cancellation_risk"], "low")
        self.assertEqual(rep["mono_downmix"]["level_change_db"], 0.0)
        self.assertFalse(rep["loop"]["click_risk"])
        self.assertEqual(rep["tempo_grid"]["nearest_bars"], 1)
        self.assertEqual(rep["tempo_grid"]["drift_samples"], 0)
        self.assertTrue(rep["tempo_grid"]["on_grid"])

        # Off-grid BPM against the same synthetic WAV triggers tempo drift warning.
        off_dir = self.dest / "out_off"
        off_dir.mkdir()
        off = wavcheck.wavcheck(
            {"kind": "wavcheck", "input": "$audio", "bpm": 90},
            off_dir,
            lambda _ref: src,
            _forbid_render,
        )
        off_rep = json.loads(off.read_text(encoding="utf-8"))
        self.assertFalse(off_rep["tempo_grid"]["on_grid"])
        self.assertNotEqual(off_rep["tempo_grid"]["drift_samples"], 0)
        self.assertTrue(any("tempo grid drift" in w for w in off_rep["warnings"]))

    def test_synthetic_mono_wav(self):
        sr, frames = 8000, 800
        t = np.arange(frames, dtype=np.float64)
        mono = np.rint(10000.0 * np.sin(2.0 * np.pi * 200.0 * t / sr)).astype(np.int16)[:, None]
        src = _write_wav16(self.dest / "mono.wav", mono, sr)

        out_dir = self.dest / "out_mono"
        out_dir.mkdir()
        out = wavcheck.wavcheck({"input": str(src)}, out_dir, Path, _forbid_render)
        rep = json.loads(out.read_text(encoding="utf-8"))
        self.assertTrue(rep["ok"])
        self.assertEqual(rep["channels"], 1)
        self.assertEqual(rep["seconds"], 0.1)
        self.assertIsNone(rep["mono_downmix"])
        self.assertIsNone(rep["loop"])
        self.assertIsNone(rep["tempo_grid"])

    def test_math_silence_clipping_and_mono_cancellation(self):
        zero = np.zeros((480, 1), dtype=np.int16)
        rep = wavcheck.analyze_pcm(zero, 48000)
        self.assertTrue(rep["silent"])
        self.assertFalse(rep["ok"])
        self.assertIsNone(rep["peak_dbfs"])
        self.assertIsNone(rep["rms_dbfs"])

        clipped = np.array([[0], [32767], [-32768], [1000]], dtype=np.int16)
        rep = wavcheck.analyze_pcm(clipped, 48000)
        self.assertTrue(rep["hard_clipping"])
        self.assertEqual(rep["clipped_samples"], 2)
        self.assertFalse(rep["ok"])

        t = np.arange(4800, dtype=np.float64)
        sine = np.rint(12000.0 * np.sin(2.0 * np.pi * 440.0 * t / 48000.0)).astype(np.int16)
        inv = np.stack([sine, -sine], axis=1)
        rep = wavcheck.analyze_pcm(inv, 48000)
        self.assertEqual(rep["mono_downmix"]["cancellation_risk"], "high")
        self.assertAlmostEqual(rep["mono_downmix"]["correlation"], -1.0, places=3)
        self.assertIsNone(rep["mono_downmix"]["level_change_db"])
        self.assertTrue(any("phase cancellation" in w for w in rep["warnings"]))

        # Slight negative correlation -> moderate risk
        cos_w = np.rint(12000.0 * np.cos(2.0 * np.pi * 440.0 * t / 48000.0)).astype(np.int16)
        mod_r = np.rint(0.95 * cos_w - 0.15 * sine).astype(np.int16)
        rep_mod = wavcheck.analyze_pcm(np.stack([sine, mod_r], axis=1), 48000)
        self.assertEqual(rep_mod["mono_downmix"]["cancellation_risk"], "moderate")

        # Hard-panned single channel -> -3.01 dB, low risk
        panned = np.stack([sine, np.zeros_like(sine)], axis=1)
        rep_pan = wavcheck.analyze_pcm(panned, 48000)
        self.assertEqual(rep_pan["mono_downmix"]["cancellation_risk"], "low")

    def test_math_loop_boundary_and_tempo_grid(self):
        n = 4800
        t = np.arange(n, dtype=np.float64)
        smooth = np.rint(10000.0 * np.cos(2.0 * np.pi * 10.0 * t / n)).astype(np.int16)[:, None]
        self.assertFalse(wavcheck.analyze_pcm(smooth, 48000, loop=True)["loop"]["click_risk"])

        broken = smooth.copy()
        broken[-1, 0] = -10000
        rep_broken = wavcheck.analyze_pcm(broken, 48000, loop=True)
        self.assertTrue(rep_broken["loop"]["click_risk"])
        self.assertGreater(rep_broken["loop"]["boundary_jump"], 0.5)
        self.assertTrue(any("loop boundary jump" in w for w in rep_broken["warnings"]))

        # 3/4 meter at 120 BPM, 1000 Hz: 1 bar = 1500 samples -> 2 bars = 3000 samples
        waltz = np.full((3000, 1), 1000, dtype=np.int16)
        rep_waltz = wavcheck.analyze_pcm(waltz, 1000, bpm=120, beats_per_bar=3)
        self.assertEqual(rep_waltz["tempo_grid"]["nearest_bars"], 2)
        self.assertEqual(rep_waltz["tempo_grid"]["drift_samples"], 0)
        self.assertTrue(rep_waltz["tempo_grid"]["on_grid"])

        # Short clip (< 0.5 bar) clamps nearest_bars to 1
        short = np.full((500, 1), 1000, dtype=np.int16)
        rep_short = wavcheck.analyze_pcm(short, 1000, bpm=120, beats_per_bar=4)
        self.assertEqual(rep_short["tempo_grid"]["nearest_bars"], 1)
        self.assertEqual(rep_short["tempo_grid"]["drift_samples"], -1500)
        self.assertFalse(rep_short["tempo_grid"]["on_grid"])

    def test_file_integrity_rejections(self):
        not_wav = self.dest / "meta.json"
        not_wav.write_text('{"not":"wav"}\n', encoding="utf-8")
        with self.assertRaises(ValueError):
            wavcheck.read_wav16(not_wav)
        with self.assertRaises(ValueError):
            wavcheck.read_wav16(self.dest)

        trunc = self.dest / "trunc.wav"
        trunc.write_bytes(_wav_header(1, 48000, 16, 200) + b"\x00" * 10)
        with self.assertRaises(ValueError):
            wavcheck.read_wav16(trunc)

        bit8 = self.dest / "bit8.wav"
        bit8.write_bytes(_wav_header(1, 48000, 8, 4) + b"\x80" * 4)
        with self.assertRaises(ValueError):
            wavcheck.read_wav16(bit8)

        ch3 = self.dest / "ch3.wav"
        ch3.write_bytes(_wav_header(3, 48000, 16, 6) + b"\x00" * 6)
        with self.assertRaises(ValueError):
            wavcheck.read_wav16(ch3)

        empty = self.dest / "empty.wav"
        empty.write_bytes(_wav_header(1, 48000, 16, 0))
        with self.assertRaises(ValueError):
            wavcheck.read_wav16(empty)

    def test_every_bar_switch_catches_loudness_inversion_click_and_peak_limit(self):
        # 4 bars at 120 BPM, 4/4, 48 kHz -> 2.0 s/bar -> 384000 frames total
        sr, frames = 48000, 384000
        t = np.arange(frames, dtype=np.float64) / sr
        calm_f = 0.14 * np.sin(2.0 * np.pi * 240.0 * t)
        tense_f = calm_f + 0.12 * np.sin(2.0 * np.pi * 360.0 * t)
        calm_pcm = np.rint(calm_f * 32768.0).astype(np.int16)
        tense_pcm = np.rint(tense_f * 32768.0).astype(np.int16)
        calm_wav = _write_wav16(self.dest / "calm_4bar.wav", np.stack([calm_pcm, calm_pcm], axis=1), sr)
        tense_wav = _write_wav16(self.dest / "tense_4bar.wav", np.stack([tense_pcm, tense_pcm], axis=1), sr)

        ok_dir = self.dest / "switch_ok"
        ok_dir.mkdir()
        out = wavcheck.wavcheck(
            {
                "kind": "wavcheck", "input": str(tense_wav), "reference": str(calm_wav),
                "bpm": 120, "beats_per_bar": 4, "loop": True, "true_peak_dbtp": -1.0,
            },
            ok_dir, Path, _forbid_render,
        )
        rep = json.loads(out.read_text(encoding="utf-8"))
        self.assertTrue(rep["ok"], rep["warnings"])
        self.assertEqual(rep["bar_switch"]["bars"], 4)
        self.assertTrue(rep["bar_switch"]["relation_preserved"])
        self.assertFalse(rep["bar_switch"]["click_risk"])
        self.assertEqual(len(rep["bar_switch"]["per_bar"]), 4)
        self.assertTrue(all(row["delta_db"] > 1.5 for row in rep["bar_switch"]["per_bar"]))

        # Inverted loudness (urgent quieter than gentle, as happens under separate stem-averaged mastering) fails.
        inv_dir = self.dest / "switch_inv"
        inv_dir.mkdir()
        inv_rep = json.loads(wavcheck.wavcheck(
            {
                "kind": "wavcheck", "input": str(calm_wav), "reference": str(tense_wav),
                "bpm": 120, "beats_per_bar": 4, "loop": True, "true_peak_dbtp": -1.0,
            },
            inv_dir, Path, _forbid_render,
        ).read_text(encoding="utf-8"))
        self.assertFalse(inv_rep["ok"])
        self.assertFalse(inv_rep["bar_switch"]["relation_preserved"])

        # Hard step discontinuity at bar 3 boundary triggers click_risk on bar 3.
        clicked = np.stack([tense_pcm, tense_pcm], axis=1).copy()
        clicked[frames // 2] = 24000
        click_wav = _write_wav16(self.dest / "tense_click.wav", clicked, sr)
        click_dir = self.dest / "switch_click"
        click_dir.mkdir()
        click_rep = json.loads(wavcheck.wavcheck(
            {
                "kind": "wavcheck", "input": str(click_wav), "reference": str(calm_wav),
                "bpm": 120, "beats_per_bar": 4, "loop": True, "true_peak_dbtp": -1.0,
            },
            click_dir, Path, _forbid_render,
        ).read_text(encoding="utf-8"))
        self.assertFalse(click_rep["ok"])
        self.assertTrue(click_rep["bar_switch"]["click_risk"])
        self.assertIn(3, click_rep["bar_switch"]["click_bars"])

        # Peak limit violation fails wavcheck.
        ceil_dir = self.dest / "switch_ceil"
        ceil_dir.mkdir()
        ceil_rep = json.loads(wavcheck.wavcheck(
            {
                "kind": "wavcheck", "input": str(tense_wav), "reference": str(calm_wav),
                "bpm": 120, "beats_per_bar": 4, "loop": True, "true_peak_dbtp": -20.0,
            },
            ceil_dir, Path, _forbid_render,
        ).read_text(encoding="utf-8"))
        self.assertFalse(ceil_rep["ok"])
        self.assertTrue(any("exceeds ceiling" in w for w in ceil_rep["warnings"]))

    def test_loop_band_energy_warns_when_mid_loop_high_layer_enters(self):
        sr = 48000
        frames = 8 * sr  # 8.0 s sustained loop
        t = np.arange(frames, dtype=np.float64) / sr
        chord = 0.14 * np.sin(2.0 * np.pi * 220.0 * t) + 0.08 * np.sin(2.0 * np.pi * 440.0 * t)

        # Clean sustained loop: consistent spectrum across start and end.
        clean_pcm = np.rint(chord * 32768.0).astype(np.int16)
        clean_rep = wavcheck.analyze_pcm(np.stack([clean_pcm, clean_pcm], axis=1), sr, loop=True)
        self.assertTrue(clean_rep["ok"], clean_rep["warnings"])
        self.assertFalse(clean_rep["loop"]["click_risk"])
        self.assertFalse(clean_rep["loop"]["timbre_shift_risk"])
        self.assertLess(clean_rep["loop"]["max_band_delta_db"], 1.0)

        # Mid-loop shaker enters at 3.0 s with zero-crossing edge match (no sample-0 click, audible return jump).
        rng = np.random.default_rng(7)
        noise = rng.standard_normal(frames)
        # Simple high-frequency band (~6-12 kHz) modulated at 8 Hz shaker pulse, entering smoothly at 3.0 s.
        carrier = np.sin(2.0 * np.pi * 7800.0 * t) * (0.5 + 0.5 * np.sin(2.0 * np.pi * 8.0 * t))
        env = np.clip((t - 3.0) / 0.5, 0.0, 1.0)
        # Fade the final 40 ms back to match sample 0 so sample-level boundary_jump is near zero.
        tail_fade = np.ones(frames, dtype=np.float64)
        fade_n = round(0.04 * sr)
        tail_fade[-fade_n:] = np.linspace(1.0, 0.0, fade_n)
        shaker = 0.045 * noise * carrier * env * tail_fade
        mixed = np.rint(np.clip(chord + shaker, -0.95, 0.95) * 32768.0).astype(np.int16)
        mixed[0] = 0
        mixed[-1] = 0
        shaker_rep = wavcheck.analyze_pcm(np.stack([mixed, mixed], axis=1), sr, loop=True)
        self.assertFalse(shaker_rep["loop"]["click_risk"])
        self.assertTrue(shaker_rep["loop"]["timbre_shift_risk"])
        self.assertGreaterEqual(shaker_rep["loop"]["band_delta_db"]["5000-16000"], 12.0)
        self.assertFalse(shaker_rep["ok"])
        self.assertTrue(any("band energy differs" in w and "5000-16000 Hz" in w for w in shaker_rep["warnings"]))

        # Short (< 4.0 s) foley loops skip band-shift warning to avoid single-crackle false alarms.
        short_frames = 3 * sr
        t_short = t[:short_frames]
        short_sig = 0.12 * np.sin(2.0 * np.pi * 220.0 * t_short)
        short_sig[short_frames // 2 :] += 0.05 * np.sin(2.0 * np.pi * 8000.0 * t_short[short_frames // 2 :])
        short_pcm = np.rint(short_sig * 32768.0).astype(np.int16)
        short_pcm[0] = 0
        short_pcm[-1] = 0
        short_rep = wavcheck.analyze_pcm(np.stack([short_pcm, short_pcm], axis=1), sr, loop=True)
        self.assertFalse(short_rep["loop"]["timbre_shift_risk"])
        self.assertIsNone(short_rep["loop"]["band_delta_db"])


if __name__ == "__main__":
    unittest.main()
