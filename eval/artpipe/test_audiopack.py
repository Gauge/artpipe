"""Offline audio delivery checks using deterministic PCM fixtures and installed FFmpeg."""

from contextlib import redirect_stderr
from functools import lru_cache
import io
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import wave

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import audiopack
import main
import runs
import steer
import wavcheck

RATE = 48000


@lru_cache(maxsize=8)
def _tone(n=RATE):
    return np.rint(5000 * np.sin(2 * np.pi * 1000 * np.arange(n) / RATE))


def _wav(path, samples, rate=RATE):
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1 if samples.ndim == 1 else samples.shape[1])
        out.setframerate(rate)
        out.setsampwidth(2)
        out.writeframes(samples.astype("<i2").tobytes())
    return path


def _measure(path):
    # Independent readback of the delivered file, including decoder effects.
    proc = subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-nostats", "-i", str(path),
                           "-af", "ebur128=peak=true", "-f", "null", "-"],
                          check=True, capture_output=True, text=True)
    lufs = re.search(r"Integrated loudness:\s+I:\s+([-0-9.]+) LUFS", proc.stderr)
    peak = re.search(r"True peak:\s+Peak:\s+([-0-9.]+) dBFS", proc.stderr)
    return float(lufs[1]), float(peak[1])


@lru_cache(maxsize=32)
def _stream(path):
    info = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "a:0",
                                    "-show_entries", "stream=codec_name,sample_rate:stream_tags",
                                    "-of", "json", str(path)])
    return json.loads(info)["streams"][0]


def _smpl(path, rate=RATE):
    raw = path.read_bytes()
    if struct.unpack_from("<4sI4s", raw) != (b"RIFF", len(raw) - 8, b"WAVE"):
        raise AssertionError("invalid RIFF size or type")
    pos = 12
    while pos < len(raw):
        tag, length = struct.unpack_from("<4sI", raw, pos)
        pos += 8
        if tag == b"smpl":
            if struct.unpack_from("<I", raw, pos + 8)[0] != round(1e9 / rate):
                raise AssertionError("incorrect smpl sample period")
            count, _, _, mode, start, last, _, repeats = struct.unpack_from("<8I", raw, pos + 28)
            if (length, count, mode, repeats) != (60, 1, 0, 0):
                raise AssertionError("expected a single forward repeating loop")
            return [start, last + 1]
        pos += length + length % 2
    return None


class AudioPackTests(unittest.TestCase):
    def setUp(self):
        folder = ROOT / "data/artpipe/tmp"
        folder.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=folder)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_channel_map_clock_and_label_checks(self):
        import spatial_audio
        samples = np.eye(6, dtype=np.int16) * 8192
        src = _wav(self.root / "bed.wav", samples, 24000)
        labels = ["LFE", "FR", "SL", "FC", "FL", "SR"]
        dest, report = self.pack(src, channel_map=labels, loop_samples=[2, 5], time_reference=777)
        pcm, rate, bits = wavcheck.read_pcm(dest / "master.wav", multichannel=True)
        self.assertEqual((rate, bits, report["channel_mask"]), (24000, 16, 0x60f))
        self.assertEqual(report["master"]["timing"]["time_reference"], 777)
        self.assertEqual(_smpl(dest / "master.wav", 24000), [2, 5])
        np.testing.assert_array_equal(pcm, samples[:, [4, 1, 3, 0, 2, 5]])
        stereo, _ = wavcheck.read_wav16(dest / "downmix.wav")
        np.testing.assert_array_equal(stereo[:2], [[0, 0], [0, 8192]])
        with self.assertRaisesRegex(ValueError, "mask"):
            spatial_audio.check_labels(dest / "master.wav", labels)
        for opts in (dict(channel_map=["FL", "FC", "FL"]), dict(channel_map=["W", "Y", "X"]),
                     dict(channel_map=labels, formats=["opus"]), dict(channel_map=labels, bits=16)):
            with self.assertRaises(ValueError):
                audiopack.validate(dict(input="input.wav", **opts))

        # Odd-sized PCM24 data needs one RIFF pad byte. Preserve the sign bit.
        wide = np.array([[-8388608, 0, 8388607], [123, -456, -1], [0, 0, 0]], dtype="<i4")
        path = self.root / "wide.wav"
        spatial_audio.deliver(path, wide, 32000, 24, ["FL", "FC", "FR"])
        np.testing.assert_array_equal(wavcheck.read_pcm(path, multichannel=True)[0], wide[:, [0, 2, 1]])

    def pack(self, src, **opts):
        dest = self.root / (src.stem + "_pack")
        dest.mkdir()
        job = {"input": str(src), **opts}
        out = audiopack.audiopack(job, dest, Path, self.fail)
        self.assertEqual(out, dest / "audiopack.json")
        report = json.loads(out.read_text())
        self.assertEqual({p.name for p in dest.iterdir()}, {out.name, *report["files"].values()})
        return dest, report

    def assert_delivery(self, dest, report, target, ceiling=-1.5, rate=RATE):
        self.assertEqual(report["target_lufs"], target)
        self.assertEqual(report["ceiling_dbtp"], ceiling)
        for fmt, name in report["files"].items():
            with self.subTest(fmt=fmt):
                path = dest / name
                stream = _stream(path)
                self.assertEqual(int(stream["sample_rate"]), RATE if fmt == "opus" else rate)
                measured, peak = _measure(path)
                self.assertAlmostEqual(measured, target, delta=0.5)
                self.assertLessEqual(peak, ceiling + 0.1)
                qa = report["qa"] if fmt == "wav" else report["encoded"][fmt]
                self.assertEqual(qa["integrated_lufs"], measured)
                self.assertEqual(qa["true_peak_dbtp"], peak)

    def test_neutral_defaults_for_sine_noise_and_padded_voice(self):
        sine = _tone()
        noise = np.random.default_rng(17).normal(0, 1800, (len(sine), 2))
        padded = np.pad(sine, (RATE, RATE // 2))
        for kind, samples in (("music", sine), ("sfx", noise), ("voice", padded)):
            with self.subTest(kind=kind):
                src = _wav(self.root / f"{kind}.wav", samples)
                before = src.read_bytes()
                dest, report = self.pack(src, formats=["wav"])
                self.assertEqual(src.read_bytes(), before)
                self.assertEqual(report["files"], {"wav": "master.wav"})
                self.assertIsNone(report["class"])
                self.assert_delivery(dest, report, -18)
                self.assertIsNone(_smpl(dest / "master.wav"))
                with wave.open(str(dest / "master.wav"), "rb") as master:
                    self.assertEqual(master.getnframes(), len(samples))
                    self.assertEqual(master.getsampwidth(), 2)
                    self.assertEqual(master.getnchannels(), 2 if kind == "sfx" else 1)

    def test_explicit_class_presets(self):
        for i, (preset, target) in enumerate((("music", -16), ("sfx", -18), ("dialogue", -19))):
            with self.subTest(preset=preset):
                src = _wav(self.root / f"clip{i}.wav", _tone(3 * RATE))
                dest, report = self.pack(src, **{"class": preset}, formats=["wav"])
                self.assertEqual(report["class"], preset)
                self.assert_delivery(dest, report, target)

    def test_explicit_interior_loop_all_codecs_and_24_bit_qa(self):
        src = _wav(self.root / "clip.wav", _tone(3 * RATE + 1))
        # The file edges meet at zero, but the marked region jumps from trough to crest.
        points = [RATE + 12, 2 * RATE + 37]
        dest, report = self.pack(src, **{"class": "music"}, bits=24, loop_samples=points)
        self.assertEqual(set(report["files"]), {"wav", "ogg", "opus"})
        self.assert_delivery(dest, report, -16)
        master = dest / "master.wav"
        self.assertEqual(_smpl(master), points)
        self.assertEqual(_stream(master)["codec_name"], "pcm_s24le")
        self.assertEqual(report["qa"]["bits"], 24)
        self.assertEqual(report["qa"]["loop"]["loop_samples"], points)
        self.assertTrue(report["qa"]["loop"]["click_risk"])
        self.assertTrue(any("may click" in w for w in report["warnings"]))
        for fmt, codec in (("ogg", "vorbis"), ("opus", "opus")):
            stream = _stream(dest / report["files"][fmt])
            self.assertEqual(stream["codec_name"], codec)
            tags = {k.upper(): int(v) for k, v in stream["tags"].items() if k.upper().startswith("LOOP")}
            self.assertEqual(tags, {"LOOPSTART": points[0], "LOOPLENGTH": points[1] - points[0]})

    def test_inherit_audio_json_and_bundle_verified_outputs(self):
        _wav(self.root / "music.wav", _tone(3 * RATE))
        points = [0, 3 * RATE]
        (self.root / "audio.json").write_text(json.dumps({"loop_samples": points, "frames": points[1]}))
        steps = [{"id": "pack", "kind": "audiopack", "input": "music.wav"},
                 {"id": "check", "kind": "wavcheck", "input": "@pack/master.wav"}]
        with mock.patch.multiple(main, ROOT=self.root, OUT=self.root / "output/artpipe"), redirect_stderr(io.StringIO()):
            result = main.run({"steps": steps})
        report = json.loads((self.root / result["results"]["pack"]).read_text())
        self.assertEqual(report["target_lufs"], -18)
        self.assertIsNone(report["class"])
        self.assertEqual(report["qa"], json.loads((self.root / result["results"]["check"]).read_text()))
        self.assertEqual(report["loop_samples"], points)
        run = runs.Run(self.root, result["manifest"], home=self.root)
        self.assertIn("audio.json", {item["path"] for item in run.done["pack"]["inputs"].values()})
        review = self.root / run.bundle(["pack"])["review"]
        bundle = review.parent / "pack"
        self.assertEqual({p.name for p in bundle.iterdir()}, {"audiopack.json", "master.wav", "master.ogg", "master.opus"})
        self.assertEqual(_smpl(bundle / "master.wav"), points)
        (run.folder / "pack/master.ogg").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "changed output"):
            run.bundle(["pack"])

    def test_target_and_format_overrides(self):
        src = _wav(self.root / "voice.wav", _tone())
        dest, report = self.pack(src, **{"class": "music"}, formats=["opus"], target_lufs=-21, true_peak_dbtp=-4)
        self.assertEqual(report["files"], {"opus": "master.opus"})
        self.assert_delivery(dest, report, -21, -4)
        self.assertNotIn("LOOPSTART", _stream(dest / "master.opus")["tags"])

    def test_selectable_sample_rate_and_codec_loop_clocks(self):
        src = _wav(self.root / "clip.wav", _tone(3 * RATE))
        dest, report = self.pack(src, sample_rate=44100, loop_samples=[24000, 96000])
        self.assert_delivery(dest, report, -18, rate=44100)
        self.assertEqual(_smpl(dest / "master.wav", 44100), [22050, 88200])
        for fmt, rate in (("ogg", 44100), ("opus", 48000)):
            tags = _stream(dest / report["files"][fmt])["tags"]
            self.assertEqual(int(tags["LOOPSTART"]), rate // 2)
            self.assertEqual(int(tags["LOOPLENGTH"]), 3 * rate // 2)
            self.assertEqual(report["encoded"][fmt]["loop_samples"], [rate // 2, 2 * rate])

    def test_peak_limited_transient(self):
        samples = _tone(4 * RATE).copy()
        samples[RATE] = 32440
        src = _wav(self.root / "music.wav", samples)
        dest, report = self.pack(src, target_lufs=-16, true_peak_dbtp=-4)
        self.assertGreater(report["source"]["true_peak_dbtp"], -1)
        self.assert_delivery(dest, report, -16, -4)

    def test_short_effect_duration_and_resampled_loop(self):
        src = _wav(self.root / "sfx.wav", _tone(2400)[::2], rate=24000)
        dest, report = self.pack(src, formats=["wav"], loop_samples=[100, 1200])
        self.assertEqual(report["qa"]["frames"], 2400)
        self.assertIsNone(report["qa"]["integrated_lufs"])
        self.assertIsNotNone(report["qa"]["true_peak_dbtp"])
        self.assertEqual(_smpl(dest / "master.wav"), [200, 2400])
        self.assertTrue(report["warnings"])

    def test_wavcheck_flags_clipping_and_silence(self):
        clipped = _wav(self.root / "clipped.wav", np.clip(_tone() * 10, -32768, 32767))
        silence = _wav(self.root / "silent.wav", np.zeros(RATE))
        for src, flag in ((clipped, "hard_clipping"), (silence, "silent")):
            out = wavcheck.wavcheck({"input": str(src)}, self.root, Path, self.fail)
            qa = json.loads(out.read_text())
            self.assertFalse(qa["ok"])
            self.assertTrue(qa[flag])
            self.assertTrue(qa["warnings"])
        self.assertIsNone(qa["integrated_lufs"])
        self.assertIsNone(qa["true_peak_dbtp"])
        with self.assertRaisesRegex(ValueError, "silent"):
            self.pack(silence)
        dest, report = self.pack(clipped, formats=["wav"])
        self.assert_delivery(dest, report, -18)
        self.assertTrue(any("clipping" in w for w in report["warnings"]))

    def test_validation_and_missing_ffmpeg(self):
        for bad in ({"class": "bad"}, {"bits": 32}, {"target_lufs": float("nan")}, {"true_peak_dbtp": 1},
                    {"sample_rate": 0}, {"sample_rate": 44100.5}, {"sample_rate": True},
                    {"formats": []}, {"formats": "wav"}, {"formats": ["wav", "wav"]}, {"formats": ["unknown"]},
                    {"loop_samples": [2, 1]}, {"loop_samples": [True, 2]}, {"loop_samples": [0, 2.5]}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                audiopack.validate({"input": "@source", **bad})
        src = _wav(self.root / "test.wav", _tone())
        with mock.patch.dict(os.environ, PATH=""), self.assertRaisesRegex(RuntimeError, "ffmpeg not found"):
            self.pack(src)

    def test_optional_goals_and_typed_references(self):
        for goal in ("score", "foley", "dialogue"):
            brief = {"goal": goal, **steer.EXAMPLES[goal]}
            original = main.validate(brief)["steps"]
            opts = {"formats": ["ogg"], "sample_rate": 44100}
            steps = main.validate({**brief, "audiopack": opts})["steps"]
            self.assertEqual(steps[:-1], original)
            self.assertEqual(steps[-1], {"kind": "audiopack", "id": "asset_audiopack",
                                         "seed": 42, "input": "@asset", **opts})
            with self.assertRaisesRegex(ValueError, "unavailable"):
                main.validate({"steps": [*steps, {"id": "check", "kind": "wavcheck",
                                                  "input": "@asset_audiopack/master.wav"}]})
        req = steer.dependencies([{"kind": "audiopack"}], [])
        self.assertEqual(req["commands"], ["ffmpeg", "ffprobe"])
        self.assertEqual(req["packages"], ["numpy"])
        self.assertFalse(req["nodes"])

    def test_pair_reference_applies_one_common_gain_and_respects_peak_ceiling(self):
        n = 4 * RATE
        t = np.arange(n) / RATE
        shared = 1400 * np.sin(2 * np.pi * 220 * t) + 900 * np.sin(2 * np.pi * 330 * t)
        urgent_layer = 1300 * np.sin(2 * np.pi * 440 * t) + 800 * np.sin(2 * np.pi * 550 * t)
        calm_src = _wav(self.root / "calm_pair.wav", np.rint(shared))
        tense_src = _wav(self.root / "tense_pair.wav", np.rint(shared + urgent_layer))

        calm_dest, calm_rep = self.pack(
            calm_src, reference=str(tense_src), **{"class": "music"}, true_peak_dbtp=-1.0, formats=["wav"]
        )
        tense_dest, tense_rep = self.pack(
            tense_src, reference=str(calm_src), **{"class": "music"}, true_peak_dbtp=-1.0, formats=["wav"]
        )
        self.assertEqual(calm_rep["common_gain_db"], tense_rep["common_gain_db"])
        self.assertFalse(calm_rep["warnings"])
        self.assertFalse(tense_rep["warnings"])
        calm_lufs, calm_tp = _measure(calm_dest / "master.wav")
        tense_lufs, tense_tp = _measure(tense_dest / "master.wav")
        self.assertAlmostEqual(tense_lufs, -16.0, delta=0.25)
        self.assertGreater(tense_lufs - calm_lufs, 1.5)
        self.assertLessEqual(calm_tp, -1.0)
        self.assertLessEqual(tense_tp, -1.0)

        # Peak-ceiling-limited pair still receives one identical common linear gain <= -1.0 dBTP.
        spiked = np.rint(shared + urgent_layer)
        spiked[RATE] = 22000
        spiked_src = _wav(self.root / "tense_spiked.wav", spiked)
        c2_dest = self.root / "c2_pack"
        t2_dest = self.root / "t2_pack"
        c2_dest.mkdir()
        t2_dest.mkdir()
        c2_rep = json.loads(audiopack.audiopack(
            {"input": str(calm_src), "reference": str(spiked_src), "class": "music", "true_peak_dbtp": -1.0, "formats": ["wav"]},
            c2_dest, Path, self.fail,
        ).read_text())
        t2_rep = json.loads(audiopack.audiopack(
            {"input": str(spiked_src), "reference": str(calm_src), "class": "music", "true_peak_dbtp": -1.0, "formats": ["wav"]},
            t2_dest, Path, self.fail,
        ).read_text())
        self.assertEqual(c2_rep["common_gain_db"], t2_rep["common_gain_db"])
        self.assertLessEqual(_measure(c2_dest / "master.wav")[1], -1.0)
        self.assertLessEqual(_measure(t2_dest / "master.wav")[1], -1.0)


if __name__ == "__main__":
    unittest.main()
