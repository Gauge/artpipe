"""Audio loop sample-clock and seam contracts using synthetic PCM."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import audioloop as loop


def tone(frames=5000):
    return np.rint(2000 * np.sin(np.arange(frames) * np.pi / 18)).astype(np.int16)[:, None]


class AudioLoopContracts(unittest.TestCase):
    def test_describe_matches_overlap_and_highpass_validation(self):
        import main

        with patch.object(sys, "argv", ["art", "describe", "audioloop", "--full"]):
            types = main.main()["step_fields"]["audioloop"]["types"]
        self.assertEqual(types["overlap"], "bool")
        self.assertEqual(types["highpass_hz"], "num|auto")
        for cutoff in (100.5, "auto"):
            loop.validate({"input": "take.wav", "mode": "ambience", "highpass_hz": cutoff, "overlap": True})

    def test_validate_timing_bounds_and_stems_contract(self):
        self.assertEqual(loop.REQUIRED, "input")
        loop.validate({"input": "take.wav", "split": True, "stems": ["first.wav"], "start_sample": 2**32 - 1})
        loop.validate({"input": "take.wav", "mode": "ambience", "seconds": 2**32, "crossfade_ms": 5000})
        for job, message in (
            ({"split": True, "stems": [""]}, "^stems requires split=true and a list of audio paths$"),
            ({"split": True, "stems": [17]}, "^stems requires split=true and a list of audio paths$"),
            ({"split": False, "stems": ["part.wav"]}, "^stems requires split=true and a list of audio paths$"),
            ({"seconds": 2**32 + 1}, "^seconds must be a positive duration$"),
            ({"start_sample": 2**32}, "^start_sample must be an integer >= 0 within the WAV frame range$"),
            ({"mode": "music", "seconds": 2}, "^use seconds for ambience or a bar grid for music$"),
            ({"crossfade_ms": 5001}, r"^crossfade_ms must be in 0\.\.5000$"),
        ):
            with self.subTest(job=job), self.assertRaisesRegex(ValueError, message):
                loop.validate({"input": "take.wav", **job})
        self.assertEqual(loop.render_options(180, {}), (180, {"mode": "ambience", "seconds": 180}))
        self.assertEqual(loop.render_options(3, {"crossfade_ms": 125}),
                         (6.125, {"mode": "ambience", "seconds": 3, "crossfade_ms": 125}))
        for invalid in ("3", 180.1):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "0.05 to 180 seconds"):
                loop.render_options(invalid, {})

    def test_onset_clock_preserves_three_ticks_and_phase(self):
        pcm = np.repeat([0., 2., 1.], 2)[:, None]
        np.testing.assert_array_equal(loop._onsets(pcm, 400), [0., 2., 0.])
        np.testing.assert_array_equal(loop._onsets(pcm[:4], 400), [])
        np.testing.assert_array_equal(loop._onsets(np.zeros((6, 1)), 400), [0., 0., 0.])
        np.testing.assert_array_equal(loop._onsets(np.ones((6, 1)), 400), [])
        self.assertEqual(loop._phase(np.array([]), 365, 1000), 0)
        self.assertEqual(loop._phase(np.zeros(1500), 365, 1000), 0)
        onsets = np.zeros(1500)
        onsets[12::73] = 1
        self.assertEqual(loop._phase(onsets, 365, 1000), 55)
        self.assertEqual(loop._tempo(onsets), 164.3836)
        self.assertIsNone(loop._tempo(np.zeros(600)))
        rfft = np.fft.rfft
        with patch.object(np.fft, "rfft", wraps=rfft) as transform:
            self.assertEqual(loop._tempo(onsets), 164.3836)
        self.assertEqual(transform.call_args.args[1], 4096)
        faster = np.zeros(1500)
        faster[12::50] = 1
        self.assertEqual(loop._tempo(faster), 120)
        corr = np.zeros(202)
        corr[0] = 1.
        corr[66:72] = [.52, .51, .49, .55, .60, .30]
        with patch.object(np.fft, "irfft", return_value=corr):
            self.assertEqual(loop._tempo(onsets), 172.3077)

    def test_level_db_and_audible_ranges_distinguish_dropouts(self):
        pcm = np.r_[np.zeros(1000), np.full(1400, .4), np.zeros(600)][:, None]
        level = loop._Level(pcm, 1000)
        self.assertEqual((level.hop, level.span, level.edge, level.audible()), (10, 100, 25, (1010, 2400)))
        np.testing.assert_allclose(level.db[[0, 55, 100, 200, 280]],
                                   [-232.04119983, -13.01029996, -3.01029996, -.45757491, -10.], atol=1e-8)
        np.testing.assert_allclose([level.penalty(i, 1000) for i in (0, 500, 1100, 1800, 2500)],
                                   [20.8255076997, .8153741011, 0., .4017949940, 19.5317927087], atol=1e-8)
        level.hop, level.span = 10, 4
        for db, expected in (
            ([-31.] * 8, (0, 80)), ([-30.] + [-31.] * 6 + [-30.], (0, 80)),
            ([-31.] * 2 + [-29.] + [-31.] * 5, (0, 80)), ([-30.] * 4 + [-31.] * 4, (0, 20)),
            ([-31.] * 2 + [-30.] * 5 + [-31.], (40, 50)),
        ):
            level.db = np.array(db)
            self.assertEqual(level.audible(), expected)
        level.db = np.array([0., -31., -8.])
        self.assertAlmostEqual(level.penalty(0, 30), 4 / 3 + 5 / 12)
        ramp = loop._Level(np.linspace(.02, .9, 2000)[:, None], 1000)
        np.testing.assert_allclose(ramp.db[[0, 80, 120, 160]],
                                   [-16.44706973, -4.74777629, -1.63332050, -.05267846], atol=1e-8)

    def test_search_uses_continuity_and_falls_back_only_for_bad_downbeats(self):
        pcm = tone()
        level = Mock()
        level.penalty.side_effect = lambda start, length: {10: .05, 21: 0.}[start]
        with patch.object(loop, "_search", side_effect=[10, 21]) as search:
            self.assertEqual(loop._find_start(pcm, 1000, 200, 4, 100, 400, 330, level, 100), 21)
        self.assertEqual([item.args[5:7] for item in search.call_args_list], [(400, 330), (100, 30)])
        self.assertEqual(loop._search(pcm, 1000, 200, 2, 10, 500, 0), 0)
        self.assertEqual(loop._search(pcm, 1000, 200, 2, 346, None, 0), 7)
        sample = np.linspace
        with patch.object(np, "linspace", wraps=sample) as linspace:
            loop._search(pcm, 1000, 200, 0, 1410, 10, 0)
            loop._search(pcm, 1000, 200, 0, 220, None, 0)
        self.assertEqual([item.args[:3] for item in linspace.call_args_list], [(0, 141, 128), (0, 220, 128)])
        level.penalty.side_effect = lambda start, length: .1 if start == 0 else 1.6
        self.assertEqual(loop._search(np.ones((500, 1)), 1000, 200, 2, 100, 100, 0, level), 0)

    def test_explicit_cut_preserves_sample_windows_and_crossfade_methods(self):
        # The rumble filter that ambience has by default is off here: it changes every sample.
        pcm = tone()
        for job, method, source, samples in (
            ({"mode": "ambience", "seconds": .2, "start_sample": 15, "crossfade_ms": 3, "highpass_hz": 0}, "tail_fold", [15, 215],
             [-347, 342, 347, -1286, -1000, -684]),
            ({"mode": "music", "bpm": 120, "beats_per_bar": 1, "bars": 1, "start_sample": 10, "crossfade_ms": 2},
             "pre_roll", [10, 510], [1970, 1879, 1732, 1000, 1286, 2000]),
            ({"mode": "music", "bpm": 120, "beats_per_bar": 1, "bars": 1, "start_sample": 0, "crossfade_ms": 2},
             "edge_blend", [0, 500], [0, 347, 684, -1879, -1732, 0]),
        ):
            with self.subTest(method=method):
                result, info = loop.cut(pcm, 1000, job)
                self.assertEqual((info["method"], info["mode"], info["source_samples"], info["loop_samples"]),
                                 (method, job["mode"], source, [0, source[1] - source[0]]))
                np.testing.assert_array_equal(result[[0, 1, 2, -3, -2, -1], 0], samples)
        _, exact_margin = loop.cut(pcm, 1000, {"mode": "music", "bpm": 120, "beats_per_bar": 1,
                                               "bars": 1, "start_sample": 2, "crossfade_ms": 6})
        self.assertEqual((exact_margin["method"], exact_margin["crossfade_samples"]), ("pre_roll", 2))
        _, automatic = loop.cut(pcm, 1000, {"mode": "ambience", "crossfade_ms": 7, "highpass_hz": 0})
        self.assertEqual((automatic["source_samples"], automatic["crossfade_samples"]), ([0, 4943], 7))
        _, pinned = loop.cut(pcm, 1000, {"mode": "ambience", "crossfade_ms": 7, "start_sample": 99})
        self.assertEqual(pinned["source_samples"], [99, 4943])

    def test_music_detection_and_interior_split_constraints(self):
        pcm = tone()
        grid = {"mode": "music", "bpm": 120, "beats_per_bar": 4, "bars": 1, "crossfade_ms": 2}
        with patch.object(loop, "_onsets", return_value=np.array([])):
            with self.assertRaisesRegex(ValueError, "^no reliable pulse found"):
                loop.cut(pcm, 1000, {"bars": 1})
            with patch.object(loop, "_tempo", return_value=120):
                _, ambient = loop.cut(pcm[:120], 1000, {})
                self.assertEqual((ambient["mode"], ambient["source_samples"]), ("ambience", [0, 84]))
            with patch.object(loop, "_find_start", return_value=0) as search:
                _, split = loop.cut(pcm, 1000, dict(grid, split=True))
                self.assertEqual(split["source_samples"], [1, 2001])
                self.assertEqual(search.call_args.args[4:7], (2999, 2000., 2000))
                self.assertEqual(search.call_args.args[-1], 500.)
                loop.cut(pcm, 1000, grid)
                self.assertEqual(search.call_args.args[-1], 500.)
            with self.assertRaisesRegex(ValueError, "^no interior downbeat fits"):
                loop.cut(pcm[:3200], 1000, dict(grid, split=True))
        with patch.object(loop, "_find_start", return_value=0):
            _, split = loop.cut(pcm[:202], 1000, {"mode": "ambience", "seconds": .2, "split": True})
        self.assertEqual((split["source_samples"], split["crossfade_samples"]), ([1, 201], 2))

    def test_protected_intro_and_dropout_tail_preserve_real_in_out_points(self):
        pcm = tone()
        with patch.object(loop, "_onsets", return_value=np.array([1., 0., 0.])), \
                patch.object(loop, "_Level", return_value=Mock(penalty=Mock(return_value=0.))) as level:
            _, info = loop.cut(pcm, 1000, {"mode": "ambience", "seconds": .2, "crossfade_ms": 3}, protect_intro=True)
        self.assertEqual((info["source_samples"], info["method"]), ([0, 200], "edge_blend"))
        self.assertEqual(level.call_count, 1)
        self.assertEqual(level.call_args.args[1], 1000)
        with patch.object(loop, "_Level", return_value=Mock(audible=Mock(return_value=(500, 3000)),
                                                           penalty=Mock(return_value=0.))):
            _, info = loop.cut(pcm, 1000, {"mode": "ambience", "crossfade_ms": 10})
        self.assertEqual(info["loop_samples"], [0, 2940])

    def test_split_parts_reconstruct_aligned_twenty_four_bit_mix(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = np.array([-8388608, -270000, 530000, -25000, 70000, 800000, 8388607], np.int32)[:, None]
            loop.write_pcm(root / "stem.wav", data, 8000, 24)
            pcm, rate, bits = loop.wavcheck.read_pcm(root / "stem.wav")
            self.assertEqual((rate, bits), (8000, 24))
            np.testing.assert_array_equal(pcm, data)
            info = {"source_samples": [2, 6], "crossfade_samples": 0, "method": "cut"}
            report = loop.export_parts(root, pcm, rate, bits, info, ["stem.wav"], root.joinpath, average=True)
            self.assertEqual((report["frames"], report["mix_rule"], report["reconstruction_peak_error"]),
                             ([2, 4, 1], "mean", 0.))
            self.assertEqual(report["tracks"], [
                {**{"track": label}, "intro_jump": 800000 / 8388608, "loop_jump": 270000 / 8388608,
                 "release_jump": 7588607 / 8388608, "edit_peak_error": 0.} for label in ("mix", 0)
            ])
            expected = {label: (data[:2], data[2:6], data[6:]) for label in ("mix", "0")}
            self.assertEqual(report["files"], [f"parts/{label}/{part}.wav" for label in expected
                                               for part in ("intro", "sustain", "release")])
            for label, parts in expected.items():
                for name, samples in zip(("intro", "sustain", "release"), parts):
                    actual, _, _ = loop.wavcheck.read_pcm(root / "parts" / label / f"{name}.wav")
                    np.testing.assert_array_equal(actual, samples)

    def test_entry_writes_exact_sidecar_and_rejects_nonfinite_meta(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = tone(3000)
            loop.write_pcm(root / "input.wav", src, 8000, 16)
            j = {"input": "input.wav", "mode": "ambience", "seconds": .125, "start_sample": 19, "crossfade_ms": 0}
            result = loop.audioloop(j, root, root.joinpath, None)
            self.assertEqual(result.name, "loop.wav")
            report = result.with_name("audio.json").read_text()
            self.assertEqual(report.splitlines()[1], '  "mode": "ambience",')
            details = json.loads(report)
            self.assertEqual((details["source_samples"], details["frames"], details["sample_rate"], details["bits"]),
                             ([19, 1019], 1000, 8000, 16))
            another = root / "invalid"
            another.mkdir()
            with patch.object(loop, "cut", return_value=(src, {"mode": "ambience", "bpm": float("nan")})), \
                    self.assertRaisesRegex(ValueError, "Out of range float values"):
                loop.audioloop(j, another, root.joinpath, None)

    def test_auto_mode_excludes_silence_tail_from_bar_count_and_filters_subsonic_rumble(self):
        sr = 8000
        # 1) 120 BPM (bar=2.0s=16000 frames): 0.5s silence + 4.5s active pulse (2.25 bars) + 1.0s silence = 6.0s (3 bars raw).
        # Auto bar count must choose 2 active bars (4.0s), never 3 bars with 1.0s dead silence.
        n = 6 * sr
        music = np.zeros((n, 1), dtype=np.int16)
        for beat in range(9):
            i0 = int((0.5 + beat * 0.5) * sr)
            t = np.arange(int(0.42 * sr)) / sr
            music[i0 : i0 + len(t), 0] = np.rint(12000 * np.exp(-t / 0.12) * np.sin(2 * np.pi * 330.0 * t)).astype(np.int16)
        out_m, meta_m = loop.cut(music, sr, {})
        self.assertEqual((meta_m["mode"], meta_m["bpm"], meta_m["bars"], len(out_m)), ("music", 120, 2, 4 * sr))

        # Soft attacks and fast subdivisions keep their pulse.
        for bpm, div, attack in ((120, 4, 0.08), (140, 4, 0.004), (90, 6, 0.03)):
            song, step = np.zeros(12 * sr), 60 / bpm / div
            for k in range(int(12 / step)):
                i0 = int(k * step * sr)
                t = np.arange(min(len(song) - i0, sr // 2)) / sr
                note = np.minimum(1, t / attack) * np.exp(-np.maximum(0, t - attack) / 0.09)
                song[i0 : i0 + len(t)] += (1 if k % div == 0 else 0.5) * note * np.sin(2 * np.pi * 330.0 * t)
            pcm = np.rint(song / abs(song).max() * 20000).astype(np.int16)[:, None]
            with self.subTest(bpm=bpm, div=div, attack=attack):
                self.assertEqual(loop.cut(pcm, sr, {})[1]["mode"], "music")
                self.assertLess(abs(loop.cut(pcm, sr, {"mode": "music"})[1]["bpm"] / bpm - 1), 0.05)

        # 2) Stationary noise bed + 45 Hz subsonic sine rumble in default mode="auto" must classify as
        # ambience (not false-beat music) and apply the default 80 Hz rumble highpass in audioloop().
        rng = np.random.default_rng(91)
        t_b = np.arange(5 * sr) / sr
        bed = np.rint(5000 * np.sin(2 * np.pi * 45.0 * t_b) + rng.normal(0, 900, len(t_b))).astype(np.int16)[:, None]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            loop.write_pcm(root / "bed.wav", bed, sr, 16)
            out_dir = root / "out"
            out_dir.mkdir()
            out_path = loop.audioloop({"input": "bed.wav"}, out_dir, root.joinpath, None)
            rep = json.loads(out_path.with_name("audio.json").read_text())
            self.assertEqual(rep["mode"], "ambience")
            self.assertEqual(rep["highpass_hz"], 80.0)
            out_bed, _, _ = loop.wavcheck.read_pcm(out_path)
            # 45 Hz subsonic energy must drop substantially after the 80 Hz highpass.
            f_in = np.abs(np.fft.rfft(bed[:, 0].astype(float)))
            f_out = np.abs(np.fft.rfft(out_bed[:, 0].astype(float)))
            k45_in = round(45.0 * len(bed) / sr)
            k45_out = round(45.0 * len(out_bed) / sr)
            self.assertLess(f_out[k45_out] / len(out_bed), 0.45 * (f_in[k45_in] / len(bed)))
