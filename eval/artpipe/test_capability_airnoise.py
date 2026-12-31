"""Wind and room tone from noise: exact loops at the asked loudness."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import audioqa
import wavcheck
from capabilities.airnoise import noise, run


class AirNoise(unittest.TestCase):
    def test_noise_repeats_without_a_step_and_follows_its_seed(self):
        for kind in ("room", "wind"):
            with self.subTest(kind=kind):
                sound = noise.make(kind, 48000, 48000, 3)
                np.testing.assert_array_equal(sound, noise.make(kind, 48000, 48000, 3))
                self.assertFalse(np.array_equal(sound, noise.make(kind, 48000, 48000, 4)))
                self.assertLessEqual(np.abs(sound[0] - sound[-1]).max(), np.abs(np.diff(sound, axis=0)).max())

    def render(self, **options):
        with tempfile.TemporaryDirectory() as folder:
            path = run.run({"seconds": 4, "rate": 48000, "seed": 5, **options}, Path(folder), None, None)
            pcm, rate = wavcheck.read_wav16(path)
            self.assertEqual(json.loads(path.with_name("audio.json").read_text())["loop_samples"], [0, len(pcm)])
            return audioqa.measure_loudness(pcm / 32768, rate)["integrated_lufs"]

    def test_a_room_is_far_quieter_than_a_wind(self):
        self.assertAlmostEqual(self.render(sound="wind"), -26, delta=.3)
        self.assertAlmostEqual(self.render(sound="room"), -48, delta=.3)
        with self.assertRaisesRegex(ValueError, "would clip"):
            self.render(sound="wind", target_lufs=-3)


if __name__ == "__main__":
    unittest.main()
