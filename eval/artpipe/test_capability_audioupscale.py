import json
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))


def _make_fake_novasr_safetensors(path: Path) -> None:
    """Write a deterministic 15-tensor FP16 `.safetensors` fixture that generates upper harmonics."""
    from capabilities.audioupscale.run import REQUIRED_SHAPES

    rng = np.random.default_rng(7)
    arrays: dict[str, np.ndarray] = {}
    for key, shape in REQUIRED_SHAPES.items():
        if "upsample.filter" in key or "downsample.lowpass.filter" in key:
            # Smooth symmetric windowed sinc-like tap
            n = np.arange(12, dtype=np.float32) - 5.5
            filt = np.sinc(n / 2.0) * np.hanning(12)
            filt = (filt / np.sum(filt)).reshape(1, 1, 12).astype(np.float16)
            arrays[key] = filt
        elif "act.alpha" in key:
            arrays[key] = np.linspace(0.2, 1.1, shape[0], dtype=np.float32).astype(np.float16)
        elif "act.beta" in key:
            arrays[key] = np.full(shape, -0.5, dtype=np.float16)
        elif "bias" in key:
            arrays[key] = np.zeros(shape, dtype=np.float16)
        else:
            scale = 0.25 / np.sqrt(np.prod(shape[1:]))
            arrays[key] = rng.normal(0.0, scale, size=shape).astype(np.float16)

    header: dict[str, dict] = {}
    blobs: list[bytes] = []
    offset = 0
    for key in sorted(arrays):
        raw = arrays[key].astype("<f2").tobytes()
        header[key] = {
            "dtype": "F16",
            "shape": list(arrays[key].shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        blobs.append(raw)
        offset += len(raw)
    h_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(h_bytes) % 8)) % 8
    h_bytes += b" " * pad
    path.write_bytes(struct.pack("<Q", len(h_bytes)) + h_bytes + b"".join(blobs))


def _write_wav16(path: Path, samples: np.ndarray, rate: int) -> None:
    if samples.ndim == 1:
        samples = samples[:, None]
    pcm = np.clip(np.rint(samples * 32767.0), -32767, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(pcm.shape[1])
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(pcm.tobytes())


class AudioUpscaleTests(unittest.TestCase):
    def test_16khz_stereo_upscales_to_48khz_and_synthesizes_high_band(self):
        from capabilities.audioupscale import plan, run

        plan.validate({"sample_rate": 48000, "band_merge": True, "crossover_hz": 7400.0})
        self.assertEqual(plan.licence({})["upscale"]["license"], "Apache-2.0")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            fake_weights = tmp_dir / "NovaSR.safetensors"
            _make_fake_novasr_safetensors(fake_weights)
            sd = run.load_novasr_safetensors(fake_weights, expected_sha256=None)

            sr_in = 16000
            t = np.arange(sr_in, dtype=np.float32) / sr_in
            left = 0.45 * np.sin(2.0 * np.pi * 440.0 * t) + 0.25 * np.sin(2.0 * np.pi * 2600.0 * t)
            right = 0.40 * np.sin(2.0 * np.pi * 660.0 * t) + 0.20 * np.sin(2.0 * np.pi * 3200.0 * t)
            src_wav = tmp_dir / "in16k.wav"
            _write_wav16(src_wav, np.stack([left, right], axis=1), sr_in)

            dest = tmp_dir / "out"
            dest.mkdir()
            with patch.object(run, "find_weights", return_value=fake_weights), patch.object(
                run, "NOVASR_SHA256", None
            ):
                out_path = run.run(
                    {"input": str(src_wav), "sample_rate": 48000, "band_merge": True},
                    dest,
                    lambda p: p,
                    None,
                )

            self.assertTrue(out_path.is_file())
            metrics = run.measure({}, out_path)
            self.assertEqual(metrics["input_rate"], 16000)
            self.assertEqual(metrics["sample_rate"], 48000)
            self.assertEqual(metrics["channels"], 2)
            self.assertEqual(metrics["output_frames"], 48000)
            self.assertTrue(metrics["clean_clock"])
            self.assertGreater(metrics["highband_gain_db"], 10.0)

    def test_8khz_telephony_clamps_crossover_and_supports_44100_output(self):
        from capabilities.audioupscale import plan, run

        with self.assertRaises(ValueError):
            plan.validate({"sample_rate": 32000})

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            fake_weights = tmp_dir / "NovaSR.safetensors"
            _make_fake_novasr_safetensors(fake_weights)
            sd = run.load_novasr_safetensors(fake_weights, expected_sha256=None)

            sr_in = 8000
            t = np.arange(4000, dtype=np.float32) / sr_in
            mono = (0.5 * np.sin(2.0 * np.pi * 500.0 * t))[:, None]
            out, report = run.upscale_audio(mono, sr_in, sd, out_rate=44100, band_merge=True, crossover_hz=7400.0)
            self.assertEqual(out.shape, (22050, 1))
            self.assertEqual(report["effective_crossover_hz"], 3600.0)
            self.assertTrue(report["clean_clock"])

            # Verify SHA-256 enforcement rejects mismatched digests
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                run.load_novasr_safetensors(fake_weights, expected_sha256="0" * 64)

    def test_silence_stays_silent_without_clicks_at_the_ends(self):
        from capabilities.audioupscale import run

        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "NovaSR.safetensors"
            _make_fake_novasr_safetensors(weights)
            sd = run.load_novasr_safetensors(weights, expected_sha256=None)
        sd["dec.conv_pre.bias"] = np.full(32, 0.3, dtype=np.float32)  # real weights have biases like this
        for merge in (True, False):
            out, _ = run.upscale_audio(np.zeros((8000, 1), np.float32), 16000, sd, band_merge=merge)
            self.assertLess(float(np.abs(out).max()), 1e-4)

    def test_ultra_quiet_speech_pre_normalizes_for_novasr_and_audible_output(self):
        from capabilities.audioupscale import run

        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "NovaSR.safetensors"
            _make_fake_novasr_safetensors(weights)
            sd = run.load_novasr_safetensors(weights, expected_sha256=None)

        sr_in = 12000
        t = np.arange(sr_in, dtype=np.float32) / sr_in
        quiet = (0.008 * np.sin(2.0 * np.pi * 420.0 * t) + 0.004 * np.sin(2.0 * np.pi * 2100.0 * t))[:, None]
        out, report = run.upscale_audio(quiet, sr_in, sd, out_rate=44100, band_merge=True)
        self.assertGreater(float(np.max(np.abs(out))), 0.25)
        self.assertGreater(report["highband_gain_db"], 5.0)


if __name__ == "__main__":
    unittest.main()
