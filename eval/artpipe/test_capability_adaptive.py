import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import registry
from music_grid import write_pcm
from wavcheck import read_wav16
from capabilities.adaptive import run


class AdaptiveTests(unittest.TestCase):
    def test_stereo_decode_resamples_and_quantizes_signed_pcm(self):
        source = np.array([[-32768], [-1], [32767]], dtype="<i2")
        decoded = np.array([[-2], [-.125], [.5 / 32768], [.25], [2]], dtype=np.float32)
        with patch.object(run, "read_wav16", return_value=(source, 24000)), \
                patch("sound._decode", return_value=decoded) as decode:
            result = run.stereo(Path("mono.wav"))
        decode.assert_called_once_with(["-f", "s16le", "-ar", "24000", "-ac", "1", "-i", "pipe:0"],
                                       1, source.tobytes())
        np.testing.assert_array_equal(result * 32768, np.repeat(
            [[-32768], [-4096], [0], [8192], [32767]], 2, axis=1))
        with patch.object(run, "read_wav16", return_value=(source, 48000)), \
                patch("sound._decode", side_effect=AssertionError("already at the project rate")):
            np.testing.assert_array_equal(run.stereo(Path("mono.wav")) * 32768, np.repeat(source, 2, axis=1))

    def test_normalizes_to_target_rms_with_peak_headroom(self):
        quiet = np.array([[2e-6, 0], [0, 0]])
        self.assertIs(run._normalize_stem(quiet, -6), quiet)
        varying = np.array([[.125, -.25], [1., -1.]])
        normalized = run._normalize_stem(varying, 0)
        self.assertEqual(normalized.dtype, np.float32)
        np.testing.assert_array_equal(normalized * 32768, [[3651, -7301], [29204, -29204]])

    def test_small_timeline_delivers_exact_silence_loop_and_report(self):
        for pad_mode, offset, expected in (
            (None, 2, [0, 0, 2048, 4096, 6144, 0, 0, 0]),
            ("loop", 4, [0, 0, 0, 0, 2048, 4096, 6144, 2048]),
        ):
            with self.subTest(pad_mode=pad_mode), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                step = {"bpm": 360000, "meter": [1, 4], "bars": 1, "stems": ["a"], "offsets": [offset],
                        "stingers": ["hit"]}
                if pad_mode:
                    step["pad_mode"] = pad_mode
                write_pcm(root / "a", np.array([[1], [2], [3]]) / 16)
                write_pcm(root / "hit", np.array([[-1, 2], [3, -4]]) / 16)
                path = run.run(step, root, root.joinpath, None)
                for artifact in (path, root / "stems/0.wav"):
                    pcm, rate = read_wav16(artifact)
                    self.assertEqual(rate, 48000)
                    np.testing.assert_array_equal(pcm, np.repeat(np.array(expected)[:, None], 2, axis=1))
                pcm, _ = read_wav16(root / "stingers/0.wav")
                np.testing.assert_array_equal(pcm, [[-2048, 4096], [6144, -8192]])
                text = (root / "layers.json").read_text()
                report = json.loads(text)
                self.assertEqual(text, json.dumps(report, indent=2) + "\n")
                self.assertEqual(report["stingers"], [{"path": "stingers/0.wav", "frames": 2}])
                self.assertEqual(report["frames"], 8)
                self.assertEqual(len(report["stems"]), 1)
                row, = report["stems"]
                self.assertEqual(row["source_frames_48k"], 3)
                self.assertEqual(row["active_frames"], [offset, 8 if pad_mode else 5])
                self.assertEqual(row["active_ratio"], .5 if pad_mode else .375)

    def test_stem_with_no_audio_left_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            step = {"bpm": 120, "meter": [1, 32], "bars": 1, "stems": ["a"], "offsets": [-1]}
            write_pcm(root / "a", np.array([[.25]]))
            with self.assertRaisesRegex(ValueError, "^Stem 0 has no frames in the preview$"):
                run.run(step, root, root.joinpath, None)

    def test_single_remaining_sample_and_report_precision(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            step = {"bpm": 960000, "meter": [1, 4], "bars": 1, "stems": ["a"], "offsets": [-1]}
            write_pcm(root / "a", np.array([[.25], [.5]]))
            preview, _ = read_wav16(run.run(step, root, root.joinpath, None))
            np.testing.assert_array_equal(preview, [[16384, 16384], [0, 0], [0, 0]])
            row, = json.loads((root / "layers.json").read_text())["stems"]
            self.assertEqual((row["active_frames"], row["active_ratio"], row["rms_db"]), ([0, 1], .3333, -10.79))

    def test_aligned_stems_and_stingers(self):
        step = registry.normalize(dict(kind="adaptive", bpm=137, meter=[3, 8], bars=5,
            stems=["a", "b"], offsets=[1, -1], stingers=["hit"]))
        registry.validate(step)
        plugin = registry.run_module("adaptive")
        frames = round(48000 * 60 * 7.5 / 137)
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            write_pcm(dest / "a", np.full((frames, 1), 0.25))
            write_pcm(dest / "b", np.full((frames, 2), [0.5, 0.125]))
            write_pcm(dest / "hit", np.full((16, 1), 0.125))
            path = plugin.run(step, dest, lambda name: dest / name, None)
            self.assertTrue(plugin.measure(step, path)["aligned"])
            pcm, rate = read_wav16(path)
            self.assertEqual((len(pcm), rate), (frames, 48000))
            np.testing.assert_array_equal(pcm[[0, 1, -1]], [[8192, 2048], [12288, 6144], [4096, 4096]])
            hit, _ = read_wav16(dest / "stingers/0.wav")
            self.assertEqual(hit.shape, (16, 2))
            write_pcm(dest / "stems/1.wav", np.ones((frames - 1, 2)) * 0.1)
            self.assertFalse(plugin.measure(step, path)["aligned"])

    def test_loop_pad_mode_and_target_rms(self):
        step = registry.normalize(dict(kind="adaptive", bpm=120, bars=3, stems=["a", "b"],
                                       pad_mode="loop", target_rms_db=-16, sustain_bars=[1, 2]))
        registry.validate(step)
        plugin = registry.run_module("adaptive")
        frames = round(48000 * 60 * 12 / 120)
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            t = np.arange(frames // 3) / 48000
            bar = 0.04 * np.sin(2 * np.pi * 220 * t)[:, None]
            write_pcm(dest / "a", np.tile(bar, (2, 1)))
            write_pcm(dest / "b", np.tile(bar, (3, 1)))
            path = plugin.run(step, dest, lambda name: dest / name, None)
            self.assertTrue(plugin.measure(step, path)["aligned"])
            layers = json.loads((dest / "layers.json").read_text())
            self.assertEqual(layers["stems"][0]["active_ratio"], 1.0)
            self.assertAlmostEqual(layers["stems"][0]["rms_db"], -16.0, delta=0.5)
            self.assertEqual(layers["parts"]["reconstruction_peak_error"], 0)
            preview, _ = read_wav16(path)
            sustain, _ = read_wav16(dest / "parts/mix/sustain.wav")
            start, end = layers["source_samples"]
            np.testing.assert_array_equal(sustain, preview[start:end])
            rel, _ = read_wav16(dest / "parts/0/release.wav")
            self.assertGreater(np.max(np.abs(rel)), 1000)

    def test_fixed_stem_gain_preserves_shared_stem_level_across_layered_states(self):
        frames = round(48000 * 60 * 12 / 120)
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            t = np.arange(frames) / 48000
            for idx, freq in enumerate((220, 330, 440, 550, 660)):
                write_pcm(dest / f"s{idx}", (0.18 * np.sin(2 * np.pi * freq * t))[:, None])
            calm_dir = dest / "calm"
            tense_dir = dest / "tense"
            calm_dir.mkdir()
            tense_dir.mkdir()
            plugin = registry.run_module("adaptive")
            calm_step = registry.normalize(dict(
                kind="adaptive", bpm=120, bars=3, stems=["s0", "s1", "s2"],
                stem_gain=0.2, sustain_bars=[1, 2],
            ))
            tense_step = registry.normalize(dict(
                kind="adaptive", bpm=120, bars=3, stems=["s0", "s1", "s2", "s3", "s4"],
                stem_gain=0.2, sustain_bars=[1, 2],
            ))
            registry.validate(calm_step)
            registry.validate(tense_step)
            calm_wav = plugin.run(calm_step, calm_dir, lambda name: dest / name, None)
            tense_wav = plugin.run(tense_step, tense_dir, lambda name: dest / name, None)
            calm_pcm, _ = read_wav16(calm_wav)
            tense_pcm, _ = read_wav16(tense_wav)
            s3_pcm, _ = read_wav16(tense_dir / "stems/3.wav")
            s4_pcm, _ = read_wav16(tense_dir / "stems/4.wav")
            added = np.rint((s3_pcm.astype(np.float64) + s4_pcm.astype(np.float64)) * 0.2)
            self.assertLessEqual(int(np.max(np.abs((tense_pcm.astype(np.float64) - calm_pcm) - added))), 1)
            calm_layers = json.loads((calm_dir / "layers.json").read_text())
            self.assertEqual(calm_layers["stem_gain"], 0.2)
            self.assertLessEqual(calm_layers["parts"]["reconstruction_peak_error"], 1 / 32768)
