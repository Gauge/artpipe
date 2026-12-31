"""Unit tests for one-shot leading-silence trimming (trim_start) on sfx, sfx_moss and audio."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
import wave

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import contract
import main
import sound


class SfxTrimStartTests(unittest.TestCase):
    def setUp(self):
        scratch = ROOT / "data/artpipe/tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        directory = tempfile.TemporaryDirectory(dir=scratch)
        self.addCleanup(directory.cleanup)
        self.dest = Path(directory.name)

    def test_off_by_default_keeps_full_length_and_omits_trim_fields(self):
        rate = sound.RATE
        n = 2 * rate
        t = np.arange(n, dtype=np.float32) / rate
        samples = np.zeros((n, 2), dtype=np.float32)
        onset = int(0.60 * rate)
        samples[onset:] = (0.4 * np.sin(2.0 * np.pi * 440.0 * t[onset:]) * np.exp(-3.0 * (t[onset:] - 0.60)))[:, None]

        path = sound._export(samples.copy(), {"kind": "sfx"}, self.dest, n, 0)
        with wave.open(str(path), "rb") as wf:
            self.assertEqual(wf.getnframes(), n)
        meta = json.loads((self.dest / "audio.json").read_text())
        self.assertNotIn("trimmed_start_samples", meta)
        self.assertNotIn("trimmed_start_seconds", meta)

    def test_trim_start_cuts_infrasonic_drift_lead_in_keeps_tail_and_records_cut(self):
        rate = sound.RATE
        n = 3 * rate
        t = np.arange(n, dtype=np.float32) / rate
        samples = np.zeros((n, 2), dtype=np.float32)
        # Simulate -36 dB 10 Hz sub-bass/DC VAE wander in leading 0.85 s silence (fools raw peak trim_db=-45)
        samples[: int(0.85 * rate)] = (0.015 * np.sin(2.0 * np.pi * 10.0 * t[: int(0.85 * rate)]))[:, None]
        onset = int(0.85 * rate)
        decay = np.exp(-2.2 * (t[onset:] - 0.85))
        samples[onset:, 0] = 0.7 * np.sin(2.0 * np.pi * 620.0 * (t[onset:] - 0.85)) * decay
        samples[onset:, 1] = 0.5 * np.sin(2.0 * np.pi * 930.0 * (t[onset:] - 0.85)) * decay

        path = sound._export(samples.copy(), {"kind": "sfx", "trim_start": True}, self.dest, n, 0)
        meta = json.loads((self.dest / "audio.json").read_text())
        cut = meta["trimmed_start_samples"]
        # Keeps ~8 ms pre-onset pad (within 800..850 ms cut) and never trims the 2.15 s tail decay
        self.assertGreaterEqual(cut, int(0.81 * rate))
        self.assertLessEqual(cut, onset - int(0.004 * rate))
        self.assertEqual(meta["trimmed_start_seconds"], round(cut / rate, 4))
        self.assertEqual(meta["frames"], n - cut)
        with wave.open(str(path), "rb") as wf:
            self.assertEqual(wf.getnframes(), n - cut)
            pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
        pcm = pcm.reshape(-1, 2)
        # Fade-in ensures zero click at frame 0 despite non-zero sub-bass drift
        self.assertEqual(float(np.max(np.abs(pcm[0]))), 0.0)

    def test_trim_start_preserves_quiet_slow_creak_before_loud_latch(self):
        rate = sound.RATE
        n = 3 * rate
        t = np.arange(n, dtype=np.float32) / rate
        rng = np.random.default_rng(7)
        samples = (1e-4 * rng.standard_normal((n, 1))).astype(np.float32)
        # 0.00..0.40 s dead floor (-80 dB), 0.40..1.80 s quiet -52 dB wooden creak, 1.85 s 0 dB latch slam
        creak_s, creak_e = int(0.40 * rate), int(1.80 * rate)
        ct = t[creak_s:creak_e] - 0.40
        env = np.minimum(1.0, ct / 0.04)
        samples[creak_s:creak_e, 0] += (0.0025 * env * np.sin(2.0 * np.pi * 260.0 * ct)).astype(np.float32)
        slam = int(1.85 * rate)
        st = t[slam:] - 1.85
        samples[slam:, 0] += (0.90 * np.sin(2.0 * np.pi * 190.0 * st) * np.exp(-14.0 * st)).astype(np.float32)

        # Fixed peak trim_db=-36 destroys the entire 1.4 s quiet creak; trim_start preserves all of it
        _, bad_bounds = sound.trim(samples.copy(), -36)
        self.assertGreater(bad_bounds[0], int(1.80 * rate))

        path = sound._export(samples.copy(), {"kind": "sfx", "trim_start": True}, self.dest, n, 0)
        meta = json.loads((self.dest / "audio.json").read_text())
        cut = meta["trimmed_start_samples"]
        self.assertGreaterEqual(cut, int(0.35 * rate))
        self.assertLessEqual(cut, creak_s)
        with wave.open(str(path), "rb") as wf:
            self.assertEqual(wf.getnframes(), n - cut)

    def test_a_quiet_start_that_begins_at_once_is_not_taken_for_the_noise_floor(self):
        rate = sound.RATE
        t = np.arange(3 * rate) / rate
        rng = np.random.default_rng(7)
        slam = np.where(t >= 1.7, 0.9 * np.sin(2 * np.pi * 190 * t) * np.exp(-(t - 1.7)), 0)     # rings to the end
        for db in (-36, -45, -54):
            creak = np.where(t < 1.6, 10 ** (db / 20) * np.sin(2 * np.pi * 260 * t), 0)
            rain = 10 ** (db / 20) * rng.standard_normal(len(t))
            for name, quiet in (("creak", creak), ("rain", rain)):
                with self.subTest(name, db=db):
                    self.assertEqual(sound.trim_start((slam + quiet).astype(np.float32)[:, None])[1], 0)
        swell = 10 ** (np.minimum(0, 30 * t - 60) / 20) * np.sin(2 * np.pi * 300 * t)
        self.assertLess(sound.trim_start(swell.astype(np.float32)[:, None])[1], 0.1 * rate)

    def test_contract_and_briefs_reject_loops_and_conflicting_trim_options(self):
        for step, pattern in (
            ({"kind": "sfx", "prompt": " brook ", "loop": True, "trim_start": True},
             "trim_start is for one-shots[.] Loops keep their length"),
            ({"kind": "sfx", "prompt": " coin ", "trim_start": "yes"},
             "trim_start must be true or false"),
            ({"kind": "sfx", "prompt": " coin ", "trim_start": True, "trim_db": -45},
             "use either trim_start or trim_db, not both"),
        ):
            with self.subTest(step=step), self.assertRaisesRegex(ValueError, pattern):
                contract.settings(step)

        for brief in (
            {"goal": "ambienceloop", "prompt": "Steady wind", "trim_start": True},
            {"goal": "foley", "prompt": "Steady wind", "audioloop": {}, "trim_start": True},
        ):
            with self.subTest(brief=brief), self.assertRaisesRegex(
                ValueError, "trim_start is for one-shots[.] Loops keep their length"
            ):
                main.validate(brief)

        planned_sa = main.validate({"goal": "foley", "prompt": "Brass coin drop", "trim_start": True})
        self.assertTrue(planned_sa["steps"][0]["trim_start"])
        planned_moss = main.validate({"goal": "foley", "engine": "moss", "prompt": "Brass coin drop", "trim_start": True})
        self.assertEqual(planned_moss["steps"][0]["kind"], "sfx_moss")
        self.assertTrue(planned_moss["steps"][0]["trim_start"])


if __name__ == "__main__":
    unittest.main()
