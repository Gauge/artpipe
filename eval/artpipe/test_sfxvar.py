"""Offline unit checks for tools/artpipe/sfxvar.py."""

import contextlib
import io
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

import contract  # noqa: E402
import main  # noqa: E402
import runs  # noqa: E402
import sfxvar  # noqa: E402
import steer  # noqa: E402
import wavcheck  # noqa: E402


def _forbid_render(*_args, **_kwargs):
    raise AssertionError("sfxvar is CPU-only and must not call render")


def _write_wav16(path: Path, pcm: np.ndarray, sample_rate: int = 48000) -> Path:
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(int(pcm.shape[1]))
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm.astype("<i2", copy=False).tobytes())
    return path


def _synthetic_foley(sr: int = 48000, seconds: float = 0.6, channels: int = 2, seed: int = 7) -> np.ndarray:
    """Create a realistic percussive + resonant broadband foley-like test clip."""
    rng = np.random.default_rng(seed)
    n = int(round(sr * seconds))
    t = np.arange(n, dtype=np.float64) / sr
    # Impact noise burst + wooden modal body resonances.
    noise = rng.standard_normal(n) * np.exp(-t / 0.045)
    body = (
        0.55 * np.sin(2.0 * np.pi * 240.0 * t) * np.exp(-t / 0.14)
        + 0.35 * np.sin(2.0 * np.pi * 590.0 * t + 0.4) * np.exp(-t / 0.09)
        + 0.25 * np.sin(2.0 * np.pi * 1340.0 * t + 1.1) * np.exp(-t / 0.05)
    )
    sig = 0.45 * noise + body
    sig -= float(np.mean(sig))
    sig *= (10.0 ** (-3.0 / 20.0)) / float(np.max(np.abs(sig)))
    pcm = np.clip(np.rint(sig * 32767.0), -32766, 32766).astype(np.int16)
    if channels == 2:
        return np.stack([pcm, pcm], axis=1)
    return pcm[:, None]


def _pairwise_max_corr(waves: list[np.ndarray]) -> float:
    """Max absolute normalized Pearson correlation across all distinct pairs."""
    max_corr = 0.0
    for i in range(len(waves)):
        for j in range(i + 1, len(waves)):
            a = np.mean(waves[i].astype(np.float64), axis=1)
            b = np.mean(waves[j].astype(np.float64), axis=1)
            m = min(len(a), len(b))
            a = a[:m] - float(np.mean(a[:m]))
            b = b[:m] - float(np.mean(b[:m]))
            denom = float(np.linalg.norm(a) * np.linalg.norm(b))
            if denom > 1e-12:
                corr = abs(float(np.dot(a, b) / denom))
                max_corr = max(max_corr, corr)
    return max_corr


class SfxVarTests(unittest.TestCase):
    def setUp(self):
        tmp_root = ROOT / "data/artpipe/tmp"
        tmp_root.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=tmp_root)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def _dir(self, name: str) -> Path:
        d = self.root / name
        d.mkdir(parents=True, exist_ok=True)
        return d

    def test_contract_and_describe(self):
        desc = contract.describe()["sfxvar"]
        self.assertEqual(desc["required"], ["input"])
        self.assertEqual(desc["fields"], sfxvar.FIELDS.split())
        self.assertEqual(desc["defaults"]["count"], 6)
        self.assertEqual(steer.runtime_packages([{"kind": "sfxvar"}]), ["numpy"])
        req = steer.dependencies([{"kind": "sfxvar", "input": "clip.wav"}], main.locks())
        self.assertIn("ffmpeg", req["commands"])
        self.assertFalse(req["nodes"] or req["files"])

    def test_validate_rejections(self):
        sfxvar.validate({"input": "a.wav"})
        sfxvar.validate({"input": ["a.wav", "b.wav"], "count": 4, "weights": [1, 2, 1, 1], "channels": 1})
        bad_jobs = [
            "not-a-dict",
            {"input": "a.wav", "unknown": 1},
            {"input": ""},
            {"input": []},
            {"input": ["a.wav", ""]},
            {"input": "a.wav", "count": 0},
            {"input": "a.wav", "count": 65},
            {"input": "a.wav", "count": True},
            {"input": "a.wav", "pitch_cents": -5},
            {"input": "a.wav", "pitch_cents": [200, -200]},
            {"input": "a.wav", "stretch": 0.8},
            {"input": "a.wav", "stretch": [0.4, 1.2]},
            {"input": "a.wav", "eq_tilt_db": 15},
            {"input": "a.wav", "transient_mix": 1.5},
            {"input": "a.wav", "start_offset_ms": -1},
            {"input": "a.wav", "gain_db": 9},
            {"input": "a.wav", "peak_dbfs": -0.5},
            {"input": "a.wav", "sample_rate": 4000},
            {"input": "a.wav", "channels": 4},
            {"input": "a.wav", "no_repeat": -1},
            {"input": "a.wav", "count": 3, "weights": [1.0, 1.0]},
            {"input": "a.wav", "count": 2, "weights": [1.0, 0.0]},
        ]
        for bad in bad_jobs:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                sfxvar.validate(bad)

    def test_seed_determinism_decorrelation_and_wavcheck(self):
        src = _write_wav16(self.root / "foley.wav", _synthetic_foley(channels=2))
        job = {"kind": "sfxvar", "input": str(src), "count": 6, "seed": 1234, "no_repeat": 2}

        out_a = sfxvar.sfxvar(job, self._dir("run_a"), Path, _forbid_render)
        out_b = sfxvar.sfxvar(job, self._dir("run_b"), Path, _forbid_render)
        out_c = sfxvar.sfxvar({**job, "seed": 5678}, self._dir("run_c"), Path, _forbid_render)

        self.assertEqual(out_a.name, "variations.json")
        self.assertEqual(out_a.read_bytes(), out_b.read_bytes())

        meta_a = json.loads(out_a.read_text(encoding="utf-8"))
        meta_c = json.loads(out_c.read_text(encoding="utf-8"))
        self.assertEqual(meta_a["schema"], sfxvar.SCHEMA)
        self.assertEqual(meta_a["count"], 6)
        self.assertEqual(len(meta_a["variations"]), 6)
        self.assertEqual(meta_a["playback"]["no_repeat"], 2)
        self.assertEqual(meta_a["playback"]["avoid_last_n"], 2)
        self.assertAlmostEqual(sum(v["probability"] for v in meta_a["variations"]), 1.0, places=4)
        self.assertNotEqual(meta_a["variations"][0]["pitch_cents"], meta_c["variations"][0]["pitch_cents"])

        waves = []
        for row in meta_a["variations"]:
            wav_a = out_a.parent / row["file"]
            wav_b = out_b.parent / row["file"]
            self.assertTrue(wav_a.is_file())
            self.assertEqual(wav_a.read_bytes(), wav_b.read_bytes())
            pcm, sr = wavcheck.read_wav16(wav_a)
            rep = wavcheck.analyze_pcm(pcm, sr)
            self.assertTrue(rep["ok"], rep["warnings"])
            self.assertLessEqual(rep["peak_dbfs"], -1.0)
            self.assertEqual(rep["clipped_samples"], 0)
            self.assertTrue(row["wavcheck_ok"])
            waves.append(pcm)

        max_corr = _pairwise_max_corr(waves)
        self.assertLess(max_corr, 0.95, f"pairwise correlation too high: {max_corr:.4f}")

    def test_multi_source_weights_mono_and_chaining_bundle(self):
        src1 = _write_wav16(self.root / "hit_a.wav", _synthetic_foley(channels=1, seed=11))
        src2 = _write_wav16(self.root / "hit_b.wav", _synthetic_foley(channels=1, seed=29))
        job = {
            "steps": [
                {
                    "id": "bank",
                    "kind": "sfxvar",
                    "input": [src1.name, src2.name],
                    "count": 4,
                    "weights": [3.0, 2.0, 1.0, 1.0],
                    "channels": 1,
                    "no_repeat": 2,
                    "seed": 77,
                },
                {"id": "check_v1", "kind": "wavcheck", "input": "@bank/variations/var_01.wav"},
                {"id": "check_v4", "kind": "wavcheck", "input": "@bank/variations/var_04.wav"},
            ]
        }
        with (
            mock.patch.object(main, "ROOT", self.root),
            mock.patch.object(main, "OUT", self.root / "output/artpipe"),
            mock.patch.object(main, "api", side_effect=_forbid_render),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            result = main.run(job)

        self.assertTrue(result["ok"])
        self.assertEqual(result["warnings"], {})
        meta = json.loads((self.root / result["results"]["bank"]).read_text(encoding="utf-8"))
        self.assertEqual(len(meta["sources"]), 2)
        self.assertEqual({v["source_index"] for v in meta["variations"]}, {0, 1})
        self.assertEqual([v["weight"] for v in meta["variations"]], [3.0, 2.0, 1.0, 1.0])
        self.assertAlmostEqual(meta["variations"][0]["probability"], 3.0 / 7.0, places=5)

        record = runs.Run(self.root, result["manifest"], home=self.root)
        bundle = record.bundle(["bank"])
        review = json.loads((self.root / bundle["review"]).read_text(encoding="utf-8"))
        staged_files = set(review["assets"][0]["files"])
        self.assertIn("variations.json", staged_files)
        for i in range(1, 5):
            self.assertIn(f"variations/var_{i:02d}.wav", staged_files)


if __name__ == "__main__":
    unittest.main()
