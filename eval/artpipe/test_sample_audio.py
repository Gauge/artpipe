"""Check shared PCM operations with tiny mono and stereo samples."""
from pathlib import Path
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import Mock, patch
import wave

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))

import sample_audio


class SampleAudioTests(unittest.TestCase):
    def test_numbers_and_clip_indices(self):
        for value in (-2, 0.25, 3):
            self.assertTrue(sample_audio.number(value, -2, 3))
        for value in (-2.01, 3.01, True, "1", float("inf"), float("nan")):
            with self.subTest(value=value):
                self.assertFalse(sample_audio.number(value, -2, 3))
        self.assertFalse(sample_audio.number(float("inf")))
        sample_audio.check_clips([0, 2, 0], 3)
        for clips in ([], (0,), 0, [True], [-1], [3], [0.0]):
            with self.subTest(clips=clips), self.assertRaisesRegex(ValueError, "zero-based"):
                sample_audio.check_clips(clips, 3)

    def test_pcm_sample_scaling_and_resampling(self):
        import numpy as np

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "tiny.wav"
            with wave.open(str(path), "wb") as wav:
                wav.setparams((2, 2, 12000, 0, "NONE", ""))
                wav.writeframes(np.array([[-32768, 16384], [16384, -8192]], dtype="<i2").tobytes())
            expected = [[-1, 0.5], [0.5, -0.25]]
            exact = sample_audio.sample(path, 12000)
            np.testing.assert_array_equal(exact, expected)
            self.assertEqual(exact.dtype, np.float32)
            resampled = np.array([[-1, 0.5], [-0.25, 0.125], [0.5, -0.25]], dtype=np.float32)
            scipy = ModuleType("scipy")
            signal = ModuleType("scipy.signal")
            signal.resample_poly = Mock(return_value=resampled)
            with patch.dict(sys.modules, {"scipy": scipy, "scipy.signal": signal}):
                changed = sample_audio.sample(path, 18000)
            pcm, up, down = signal.resample_poly.call_args.args
            np.testing.assert_array_equal(pcm, expected)
            self.assertEqual((up, down, signal.resample_poly.call_args.kwargs), (3, 2, {"axis": 0}))
            np.testing.assert_array_equal(changed, resampled)

    def test_pan_keeps_centered_stereo_and_uses_equal_power_for_mono(self):
        import numpy as np

        mono = np.array([[1.0], [-0.5]], dtype=np.float32)
        stereo = np.array([[0.5, -0.25]], dtype=np.float32)
        np.testing.assert_allclose(sample_audio.stereo(mono, 0),
                                   [[2**-0.5, 2**-0.5], [-0.5 * 2**-0.5] * 2], atol=1e-7)
        np.testing.assert_allclose(sample_audio.stereo(mono, 1), [[0, 1], [0, -0.5]], atol=1e-7)
        np.testing.assert_allclose(sample_audio.stereo(stereo, -1), [[0.5, 0]], atol=1e-7)
        np.testing.assert_allclose(sample_audio.stereo(stereo, 0), stereo, atol=1e-7)

    def test_gain_and_write_keep_signed_pcm_below_the_rails(self):
        import numpy as np

        silent = np.zeros((1, 2))
        self.assertEqual(sample_audio.gain_for(silent), 1)
        self.assertEqual(sample_audio.gain_for(np.array([[0.5]])), 1)
        track = np.array([[0.25, -2], [2, 1]])
        gain = sample_audio.gain_for(silent, track)
        self.assertEqual(gain, 16383 / 32768)
        with self.assertRaisesRegex(ValueError, "non-finite audio"):
            sample_audio.gain_for(np.array([[float("inf")]]))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "tiny.wav"
            self.assertEqual(sample_audio.write(path, track, 16000, gain), path)
            with wave.open(str(path), "rb") as wav:
                self.assertEqual((wav.getnchannels(), wav.getsampwidth(), wav.getframerate(),
                                  wav.getnframes(), wav.getcomptype()), (2, 2, 16000, 2, "NONE"))
                self.assertEqual(wav.readframes(2), b"\x00\x10\x02\x80\xfe\x7f\xff\x3f")
            for bad in (-1, 1, float("nan")):
                with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "invalid PCM level"):
                    sample_audio.write(path, np.array([[bad]]), 16000, 1)
