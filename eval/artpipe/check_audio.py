"""Offline audio pipeline regression checks. Run with comfyui/.venv/bin/python -B."""
from pathlib import Path
import json
import sys
import tempfile
import unittest
import wave

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import sound


class AudioChecks(unittest.TestCase):
    def setUp(self):
        tmp_root = ROOT / "data/artpipe/tmp"
        tmp_root.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=tmp_root)
        self.addCleanup(self.temp.cleanup)
        self.dest = Path(self.temp.name)

    def test_final_phoneme_and_speaker_files(self):
        exclaim = sound._phonemes("Test!", False)
        self.assertTrue(exclaim.endswith("!") and len(exclaim) > 1)
        period = sound._phonemes("Check the audio signal.", False)
        self.assertTrue(period.endswith(".") and len(period) > 1)
        for name in sound.VOICES:
            self.assertEqual((sound.KOKORO / (name + ".bin")).stat().st_size, 510 * 256 * 4)

    def test_end_to_start_and_metadata(self):
        t = np.arange(sound.RATE * 4)
        data = (0.5 * np.cos(2 * np.pi * 415.2 * t / sound.RATE)).astype("f4").reshape(-1, 1)
        length = 3 * sound.RATE
        path = sound._export(data, {"kind": "music"}, self.dest, length, 24000)
        with wave.open(str(path)) as f:
            self.assertEqual(f.getnframes(), length)
            self.assertEqual(f.getsampwidth(), 2)
            audio = np.frombuffer(f.readframes(length), dtype="<i2") / 32768.0
        self.assertLess(abs(audio[0] - audio[-1]), 0.06)
        meta = json.loads((self.dest / "audio.json").read_text())
        self.assertEqual(meta["loop_samples"], [0, length])
        self.assertAlmostEqual(meta["sample_peak_dbfs"], -3, places=1)

    def test_bad_inputs(self):
        failures = [(np.zeros((540, 1)), 540), (np.full((540, 2), np.nan), 540),
                    (np.ones((540, 2)), 5500), (np.zeros((0, 2)), 5500)]
        for samples, size in failures:
            with self.assertRaises(ValueError):
                sound._export(samples, {"kind": "sfx"}, self.dest, size, 0)

    def test_voice(self):
        job = {"kind": "voice", "text": "Signal check one. Ready!", "voice": "af_heart"}
        def no_network(*_args):
            raise AssertionError("Kokoro must run offline")
        path = sound.sound(job, self.dest, no_network, no_network)
        cues = json.loads((self.dest / "cues.json").read_text())
        self.assertEqual(len(cues), 2)
        self.assertGreater(cues[1]["start"], cues[0]["end"])
        with wave.open(str(path)) as f:
            self.assertAlmostEqual(f.getnframes() / f.getframerate(), cues[1]["end"], places=4)
            self.assertEqual(f.getnchannels(), 1)


if __name__ == "__main__":
    unittest.main()
