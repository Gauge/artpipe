import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import music_ending
import sound
from capabilities.audioupscale import run as upscale
from capabilities.isolate import run as isolate


class AudioAuditTests(unittest.TestCase):
    def test_upscale_checks_each_prediction_before_band_merge(self):
        samples = np.full((128, 1), .25, np.float32)
        for bad in (np.zeros(384), np.ones(1), np.empty(0)):
            with (self.subTest(length=len(bad)), patch.object(upscale, "novasr_16k_to_48k", return_value=bad),
                  self.assertRaisesRegex(ValueError, "NovaSR")):
                upscale.upscale_audio(samples, 16000, {})

    def test_separation_cannot_broadcast_a_one_frame_estimate(self):
        mix = np.full((1024, 2), .25)
        with self.assertRaisesRegex(ValueError, "shape"):
            isolate.separate(mix, mix[:1])

    def test_bad_stem_duration_cannot_reach_the_report(self):
        mix = np.full((1024, 2), .25)
        with tempfile.TemporaryDirectory() as folder, self.assertRaisesRegex(ValueError, "shape"):
            isolate.export(Path(folder), {"voice": mix[:1]}, 48000, mix)

    def test_truncated_audio_refused_before_fading_or_measuring_an_ending(self):
        samples = np.full((68, 2), .25)
        with tempfile.TemporaryDirectory() as folder, self.assertRaisesRegex(ValueError, "short"):
            sound._export(samples, {"kind": "voice"}, Path(folder), len(samples), 0)

    def test_subframe_ending_is_refused_before_analysis(self):
        samples = np.full((68, 2), .25)
        with self.assertRaisesRegex(ValueError, "short"):
            music_ending.finish(samples, 48000, 48000)

    def test_isolate_checks_model_shape_before_mixing(self):
        from unittest.mock import Mock

        mix = np.arange(16, dtype=np.float32)[:, None]
        session = Mock()
        for shape in ((1, 4, 2, 1), (1, 4, 2, 16)):
            session.run.return_value = [np.zeros(shape)]
            with self.subTest(shape=shape), self.assertRaisesRegex(ValueError, "separation"):
                isolate.music(session, mix, 44100, window=16)
