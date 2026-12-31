import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import sound
from capabilities.cast import worker
from capabilities.lipsync import run as lipsync
from capabilities.transcriptalign import run as align


class VoiceAuditTests(unittest.TestCase):
    def test_lipsync_retains_grey_face_in_preview(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "visage gris.png"
            Image.new("I;16", (100, 80), 32768).save(path)
            place = dict(mouth=[50, 55], width=24, eyes_apart=40, angle=0)
            frames, _, _ = lipsync.face_frames(path, place)
            self.assertEqual(frames["X"].getpixel((3, 2)), (128, 128, 128))

    def test_energy_refuses_audio_that_rounds_to_zero(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "one.wav"
            with wave.open(str(path), "wb") as wav:
                wav.setparams((1, 2, 48000, 0, "NONE", ""))
                wav.writeframes(b"\x01\x20")
            with self.assertRaisesRegex(ValueError, "short"):
                align.run(dict(input=str(path), engine="energy", text="one two"), path.parent, Path, None)
            self.assertFalse((path.parent / "cues.json").exists())

    def test_cast_rejects_empty_and_truncated_speech_before_recognition(self):
        model = Mock()
        model.transcribe.return_value = ([], {})
        for length in (0, 1):
            with (self.subTest(length=length), patch.object(sound, "_decode", return_value=np.ones((length, 1))),
                  self.assertRaisesRegex(ValueError, "short")):
                worker.compare(model, {"language": "Japanese", "text": "音"}, "fixture.wav")
        model.transcribe.assert_not_called()
