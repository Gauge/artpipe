"""Exact sample positions and PCM delivery for fixed-tempo scores."""
from fractions import Fraction
from pathlib import Path
import sys
import tempfile
import unittest
import wave

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))

import music_grid


class MusicGridTests(unittest.TestCase):
    def test_fractional_tempo_rounds_absolute_positions_once(self):
        grid = music_grid.Grid({"meter": [7, 8], "bpm": 123.5})
        self.assertEqual([grid.bar(i) for i in (0, 1, 2, 9, 100)],
                         [0, 81619, 163239, 734575, 8161943])
        self.assertEqual(grid.frame(Fraction(1, 3)), 7773)

    def test_meter_limits_and_number_validation(self):
        for meter in ([1, 1], [32, 32], [4, 2], [4, 4], [4, 16]):
            with self.subTest(meter=meter):
                self.assertEqual(music_grid.Grid({"meter": meter, "bpm": 120}).bar(1),
                                 96000 * meter[0] // meter[1])
        for meter in ([4], [4, 4, 4], [0, 4], [33, 4], [4, 3], [4, 64], [True, 4], [4, 4.0]):
            with self.subTest(meter=meter), self.assertRaisesRegex(ValueError, "meter expects"):
                music_grid.Grid({"meter": meter, "bpm": 120})
        for value in (0, 0.5, 1):
            self.assertEqual(music_grid.number(value, "gain", high=1), value)
        for value in (True, "1", -1, 1.01, float("inf"), float("nan")):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "Invalid gain"):
                music_grid.number(value, "gain", high=1)
        with self.assertRaisesRegex(ValueError, "Invalid tempo"):
            music_grid.number(float("inf"), "tempo")

    def test_pcm_saturates_and_preserves_layout(self):
        import numpy as np

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "tiny.wav"
            music_grid.write_pcm(path, np.array([[-1.25, 1.25], [1.5 / 32768, -0.25]]))
            with wave.open(str(path), "rb") as wav:
                self.assertEqual((wav.getnchannels(), wav.getsampwidth(), wav.getframerate(),
                                  wav.getnframes(), wav.getcomptype()), (2, 2, 48000, 2, "NONE"))
                self.assertEqual(wav.readframes(2), b"\x00\x80\xff\x7f\x02\x00\x00\xe0")
            self.assertTrue(music_grid.aligned(path, 2, 2))
            self.assertFalse(music_grid.aligned(path, 3, 2))
            self.assertFalse(music_grid.aligned(path, 2, 1))
            low_rate = Path(folder) / "low-rate.wav"
            with wave.open(str(low_rate), "wb") as wav:
                wav.setparams((1, 2, 24000, 0, "NONE", ""))
                wav.writeframes(b"\x00\x00")
            self.assertFalse(music_grid.aligned(low_rate, 1, 1))
            with self.assertRaisesRegex(ValueError, "Non-finite audio"):
                music_grid.write_pcm(path, np.array([[float("nan")]]))
            self.assertTrue(music_grid.aligned(path, 2, 2))
