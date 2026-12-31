"""Independent audio timing readback with tiny RIFF and decoder fixtures."""
import json
from pathlib import Path
import shutil
import struct
from subprocess import CompletedProcess
import sys
import tempfile
import unittest
from unittest.mock import patch
import wave

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))

import audio_timing


def riff_chunk(tag, data):
    return struct.pack("<4sI", tag, len(data)) + data + b"\0" * (len(data) % 2)


class AudioTimingTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))

    @unittest.skipUnless(shutil.which("ffprobe") and shutil.which("ffmpeg"), "ffprobe and ffmpeg required")
    def test_decode_reads_exact_pcm_from_a_real_wav(self):
        path = self.folder / "pcm.wav"
        with wave.open(str(path), "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", ""))
            wav.writeframes(struct.pack("<3h", 8192, -16384, 0))
        samples, facts = audio_timing.decode(path)
        self.assertEqual(samples.tolist(), [[0.25], [-0.5], [0.0]])
        self.assertEqual(facts, {
            "codec": "pcm_s16le", "frames": 3, "sample_rate": 16000, "skip_samples": 0,
            "discard_padding": 0, "loop_samples": None, "time_reference": None,
        })

    def test_wav_loop_and_64_bit_origin_after_padded_chunks(self):
        path = self.folder / "tiny.WAV"
        reference = 2**40 + 37
        chunks = (
            riff_chunk(b"JUNK", b"x")
            + riff_chunk(b"bext", b"\0" * 345)
            + riff_chunk(b"bext", b"\0" * 338 + struct.pack("<Q", reference))
            + riff_chunk(b"smpl", struct.pack("<15I", 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 2, 0, 0))
        )
        path.write_bytes(riff_chunk(b"RIFF", b"WAVE" + chunks))
        probe = {"streams": [{"channels": 1, "sample_rate": "44100", "codec_name": "pcm_s16le"}],
                 "format": {"tags": {"LOOPSTART": "12", "LOOPLENGTH": "34"}}}
        decoded = struct.pack("<3f", 0.0, 0.25, -0.5)
        with patch.object(audio_timing.subprocess, "run", side_effect=self.results(probe, decoded)):
            samples, facts = audio_timing.decode(path)
        self.assertEqual(samples.tolist(), [[0.0], [0.25], [-0.5]])
        self.assertEqual(facts, {
            "codec": "pcm_s16le", "frames": 3, "sample_rate": 44100, "skip_samples": 0,
            "discard_padding": 0, "loop_samples": [1, 3], "time_reference": reference,
        })
        path.write_bytes(riff_chunk(b"RIFF", b"WAVE" + riff_chunk(b"JUNK", b"x")))
        self.assertIsNone(audio_timing.origin(path))

    def test_tagged_stereo_and_packet_side_data(self):
        path = self.folder / "tiny.opus"
        stream = {"channels": 2, "sample_rate": "48000", "codec_name": "opus",
                  "tags": {"LoopStart": "1"}}
        probe = {
            "streams": [stream],
            "format": {"tags": {"loopstart": "20", "looplength": "2"}},
            "packets": [{"side_data_list": [{"skip_samples": 120}, {"skip_samples": 80}]},
                        {"side_data_list": [{"discard_padding": 30}, {"discard_padding": 10}]}, {}],
        }
        decoded = struct.pack("<6f", 0.25, -0.5, -0.125, 0.75, 0.5, -0.25)
        with patch.object(audio_timing.subprocess, "run", side_effect=self.results(probe, decoded)):
            samples, facts = audio_timing.decode(path)
        self.assertEqual(samples.tolist(), [[0.25, -0.5], [-0.125, 0.75], [0.5, -0.25]])
        self.assertEqual(facts, {
            "codec": "opus", "frames": 3, "sample_rate": 48000, "skip_samples": 200,
            "discard_padding": 40, "loop_samples": [1, 3], "time_reference": None,
        })
        for tags in ({"LOOPSTART": "1"}, {"LOOPLENGTH": "2"}):
            probe["format"]["tags"] = tags
            stream["tags"] = {}
            with patch.object(audio_timing.subprocess, "run", side_effect=self.results(probe, decoded)):
                self.assertIsNone(audio_timing.decode(path)[1]["loop_samples"])

    @staticmethod
    def results(probe, decoded, decode_code=0):
        return [CompletedProcess("ffprobe", 0, json.dumps(probe).encode()),
                CompletedProcess("ffmpeg", decode_code, decoded)]

    def test_invalid_probe_and_decoder_outputs(self):
        path = self.folder / "tiny.flac"
        stream = {"channels": 1, "sample_rate": "48000", "codec_name": "flac"}
        probe = {"streams": [stream], "format": {}}
        for results, error in (
            ([CompletedProcess("ffprobe", 1, b"")], "cannot probe audio"),
            (self.results({}, b""), "expected mono/stereo"),
            (self.results({"streams": [{**stream, "channels": 3}]}, b""), "expected mono/stereo"),
            (self.results(probe, struct.pack("<f", 0.5), 1), "invalid decoded audio"),
            (self.results(probe, b""), "invalid decoded audio"),
            (self.results(probe, struct.pack("<f", float("nan"))), "invalid decoded audio"),
        ):
            with (
                self.subTest(error=error, results=results),
                patch.object(audio_timing.subprocess, "run", side_effect=results),
                self.assertRaisesRegex(ValueError, error),
            ):
                audio_timing.decode(path)

    def test_compare_records_expected_facts_and_signed_delta(self):
        actual = {"frames": 3, "loop_samples": [1, 3], "time_reference": 10}
        self.assertEqual(audio_timing.compare(actual, {"frames": 3}), [])
        self.assertEqual(actual["frame_delta"], 0)
        self.assertEqual(audio_timing.compare(
            actual, {"frames": 4, "loop_samples": None, "time_reference": 9}),
            ["decoded frames 3 differs from expected 4",
             "decoded loop_samples [1, 3] differs from expected None",
             "decoded time_reference 10 differs from expected 9"])
        self.assertEqual(actual, {
            "frames": 3, "loop_samples": [1, 3], "time_reference": 10, "frame_delta": -1,
            "expected_frames": 4, "expected_loop_samples": None, "expected_time_reference": 9,
        })
