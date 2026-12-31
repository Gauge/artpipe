import json
import shutil
import sys
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import registry
from capabilities.audiorepair import run


class AudiorepairTests(unittest.TestCase):
    def test_repairs_clipping_click_hum_and_hiss_preserving_48khz_clock(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sr = 48000
            t = np.arange(sr * 2) / sr
            rng = np.random.default_rng(7)
            # Clean 440 Hz + 10 kHz air tone in middle, quiet noise lead-in/out, plus 60 Hz hum, click and clip
            env = np.zeros_like(t)
            env[int(0.4 * sr) : int(1.6 * sr)] = 1.0
            clean = env * (0.85 * np.sin(2 * np.pi * 440.0 * t) + 0.12 * np.sin(2 * np.pi * 10000.0 * t))
            hum = 0.08 * np.sin(2 * np.pi * 60.0 * t) + 0.04 * np.sin(2 * np.pi * 120.0 * t)
            hiss = rng.normal(0.0, 0.015, len(t))
            damaged = clean * 1.45 + hum + hiss + 0.03  # DC + hard clip
            damaged[int(0.2 * sr)] = 0.98  # Isolated spike click
            pcm = np.clip(np.rint(damaged * 32767.0), -32768, 32767).astype("<i2")

            src = root / "damaged.wav"
            with wave.open(str(src), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(sr)
                w.writeframes(pcm.tobytes())

            dest = root / "out"
            dest.mkdir()
            step = registry.normalize({
                "kind": "audiorepair",
                "input": str(src),
                "declip": True,
                "declick": True,
                "denoise_db": 14.0,
                "hum_hz": 60.0,
            })
            out = run.run(step, dest, Path, None)
            self.assertTrue(out.is_file())
            report = json.loads((dest / "audiorepair.json").read_text())
            self.assertGreater(report["before"]["clipped_samples"], 100)
            self.assertEqual(report["after"]["clipped_samples"], 0)
            self.assertLess(report["after"]["noise_floor_dbfs"], report["before"]["noise_floor_dbfs"] - 5.0)
            self.assertEqual(run.measure(step, out), {"clean_clock": True})

    def test_dehum_keeps_strong_program_tones_and_removes_quiet_harmonics(self):
        for mains, note, hum in ((50, 100, 150), (60, 240, 120)):
            with self.subTest(mains=mains, note=note), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                rate = 24000
                t = np.arange(rate * 4) / rate

                def tone(freq):
                    return np.sin(2 * np.pi * freq * t)

                interference = .04 * tone(mains) + .02 * tone(hum)
                music = .45 * tone(note) * ((t >= 1.25) & (t < 2.75))
                unrelated = .12 * tone(523.25)
                dry = np.column_stack((music + unrelated + interference, unrelated + interference))
                src = root / "input.wav"
                with wave.open(str(src), "wb") as wav:
                    wav.setparams((2, 2, rate, 0, "NONE", ""))
                    wav.writeframes(np.rint(dry * 32767).astype("<i2").tobytes())
                step = {"input": str(src), "declip": False, "declick": False, "denoise_db": 0, "hum_hz": mains}
                path = run.run(step, root, Path, None)
                restored, _, _ = run.wavcheck.read_pcm(path)

                def level(data, freq):
                    mid = slice(rate * 3 // 2, rate * 5 // 2)
                    return abs(np.mean(data[mid, 0] * np.exp(-2j * np.pi * freq * t[mid])))

                for freq in (note, 523.25):
                    retained = level(restored / 32768, freq) / level(dry, freq)
                    self.assertGreater(retained, .95)
                for freq in (mains, hum):
                    retained = level(restored / 32768, freq) / level(dry, freq)
                    self.assertLess(retained, .10)
                report = json.loads((root / "audiorepair.json").read_text())
                self.assertEqual(report["hum_notches_skipped"], [{"hz": note, "reason": "stronger_than_fundamental"}])

    def test_the_repaired_sound_starts_when_the_source_does(self):
        if shutil.which("ffmpeg") is None:
            self.skipTest("ffmpeg is not installed")
        for rate in (16000, 44100, 48000):
            with self.subTest(rate), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                pcm = np.random.default_rng(4).normal(0, 60, rate)
                at = rate // 2
                pcm[at:at + rate // 100] += 9000 * np.sin(np.arange(rate // 100) * .4)
                with wave.open(str(root / "in.wav"), "wb") as wav:
                    wav.setparams((1, 2, rate, 0, "NONE", ""))
                    wav.writeframes(pcm.astype("<i2").tobytes())
                out = run.run({"input": str(root / "in.wav"), "declick": False}, root, Path, None)
                with wave.open(str(out), "rb") as wav:
                    heard = np.frombuffer(wav.readframes(rate), "<i2").astype(float)
                lags = np.correlate(heard[at - 3000:at + 3000], pcm[at - 1000:at + 1000], "valid")
                self.assertEqual(int(lags.argmax()) - 2000, 0)

    def test_the_speech_model_replaces_the_filter_and_a_missing_one_stops(self):
        from unittest.mock import patch
        import main
        import ways
        from capabilities.audiorepair import plan
        from capabilities.isolate import run as isolate

        self.assertEqual(registry.normalize({"kind": "audiorepair", "input": "x.wav"})["engine"], "afftdn")
        self.assertEqual(plan.weights({"engine": "afftdn"}, main.locks()), [])
        self.assertEqual(plan.weights({"engine": "deepfilternet3", "denoise_db": 0}, main.locks()), [])
        self.assertEqual(len(plan.weights({"engine": "deepfilternet3"}, main.locks())), 2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "in.wav"
            pcm = np.rint(0.3 * np.sin(2 * np.pi * 440.0 * np.arange(4800) / 48000.0) * 32767.0).astype("<i2")
            with wave.open(str(src), "wb") as wav:
                wav.setparams((1, 2, 48000, 0, "NONE", ""))
                wav.writeframes(pcm.tobytes())
            limits = []

            def quieter(x, rate, atten_lim_db):
                limits.append(atten_lim_db)
                return x / 2

            step = {"input": str(src), "declip": False, "declick": False, "engine": "deepfilternet3"}
            with patch.object(isolate, "denoiser", return_value=quieter):
                for db in (12.0, 48.0):
                    out = run.run({**step, "denoise_db": db}, root, Path, None)
            self.assertEqual(limits, [12.0, None])
            self.assertEqual(json.loads((root / "audiorepair.json").read_text())["operations"], ["dc_remove", "denoise_deepfilternet3"])
            with wave.open(str(out), "rb") as wav:
                self.assertAlmostEqual(np.frombuffer(wav.readframes(4800), "<i2").max(), pcm.max() / 2, delta=2)
            with (patch.object(isolate, "runtime_home", root), patch.object(ways, "to_install", return_value="install it"),
                  patch.dict("os.environ", {"ARTPIPE_EXTRA_MODELS": "", "ARTPIPE_DEV_ROOT": ""}),
                  self.assertRaisesRegex(ways.CannotRun, "deepfilter.onnx is not installed.*engine=afftdn.*install it")):
                run.run(step, root, Path, None)


if __name__ == "__main__":
    unittest.main()
