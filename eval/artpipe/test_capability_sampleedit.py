"""Fast invariant tests for the sampleedit capability plugin."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
import wave

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import execution
import main
import registry
import wavcheck
from capabilities.sampleedit import run as sample


def _write_wav(path: Path, samples: np.ndarray, sr: int = 16000) -> Path:
    pcm = np.clip(np.rint(samples * 32767.0), -32766, 32766).astype("<i2")
    with wave.open(str(path), "wb") as out:
        out.setnchannels(int(pcm.shape[1]))
        out.setsampwidth(2)
        out.setframerate(sr)
        out.writeframes(pcm.tobytes())
    return path


def _multi_hit_take(sr: int = 16000, channels: int = 1, noise_amp: float = 0.002) -> np.ndarray:
    rng = np.random.default_rng(7)
    total = int(sr * 2.2)
    t_all = np.arange(total, dtype=np.float64) / sr
    # Gentle tonal room tone + subtle noise floor (realistic mic ambience)
    room = (0.004 * np.sin(2.0 * np.pi * 60.0 * t_all))[:, None]
    buf = room + rng.normal(0.0, noise_amp * 0.25, size=(total, channels))
    for start_s, freq in ((0.25, 320.0), (0.90, 520.0), (1.55, 760.0)):
        s0 = int(start_s * sr)
        length = int(0.28 * sr)
        t = np.arange(length, dtype=np.float64) / sr
        env = np.minimum(1.0, t / 0.004) * np.exp(-t * 14.0)
        hit = 0.65 * env * np.sin(2.0 * np.pi * freq * t)
        buf[s0 : s0 + length] += hit[:, None]
    return buf


class SampleEditTests(unittest.TestCase):
    def test_split_detects_hits_in_stereo_that_cancel_in_mono(self):
        rate = 16000
        signal = np.zeros(rate)
        hit = .5 * np.sin(2 * np.pi * 400 * np.arange(rate // 10) / rate)
        for start in (rate // 5, 3 * rate // 5):
            signal[start:start + len(hit)] = hit
        src = _write_wav(self.tree / "stéréo.wav", np.column_stack((signal, -signal)), rate)
        dest = self.tree / "out"
        dest.mkdir()
        result = sample.run(registry.normalize({"kind": "sampleedit", "input": str(src), "mode": "oneshot"}),
                            dest, Path, None)
        clips = json.loads(result.read_text())["oneshots"]
        self.assertEqual(len(clips), 2)
        for clip, onset in zip(clips, (.2, .6)):
            self.assertAlmostEqual(clip["onset_s"], onset, delta=.015)
            pcm, _ = wavcheck.read_wav16(dest / clip["file"])
            np.testing.assert_array_equal(pcm[:, 0], -pcm[:, 1])

    def test_layer_plan_names_aligned_exports_and_preflight_errors(self):
        from capabilities.sampleedit import plan

        step = {"mode": "oneshot", "prefix": "impact", "bed_name": "bed",
                "layers": [{"attack_sample": 0}, {"offset_ms": 5}], "components": ["$click"]}
        plan.validate(step)
        self.assertEqual(plan.outputs(step), {
            f"exports/layers/{name}.wav": {"type": "audio", "deliver": False}
            for name in ("mix", "0", "1")
        })
        self.assertEqual(plan.needs(step), {"commands": ["ffmpeg"]})
        self.assertEqual(plan.needs({}), {})
        for options, diagnostic in (
            ({**step, "mode": "ambience"}, "^use oneshot mode for layers$"),
            ({**step, "layers": [{}]}, "^supply one layers object per input, at least two$"),
            ({k: v for k, v in step.items() if k != "layers"}, "^supply one layers object per input, at least two$"),
            ({k: v for k, v in step.items() if k != "components"}, "^supply one layers object per input, at least two$"),
            ({**step, "names": []}, "^names must be a nonempty list when supplied$"),
            ({**step, "names": ["bad name"]}, "^invalid clip name 'bad name'$"),
        ):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, diagnostic):
                plan.validate(options)

    def setUp(self):
        scratch = ROOT / "data/artpipe/tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        temp = tempfile.TemporaryDirectory(dir=scratch)
        self.addCleanup(temp.cleanup)
        base = Path(temp.name)
        self.tree = base / "checkout"
        self.home = base / "runtime"
        self.tree.mkdir()
        self.home.mkdir()
        self.enterContext(mock.patch.object(main, "ROOT", self.tree))
        self.enterContext(mock.patch.object(main, "OUT", self.home / "output/artpipe"))
        self.enterContext(mock.patch.object(execution, "fingerprint", return_value={"code": "1"}))
        self.enterContext(mock.patch.object(execution, "_backend", return_value={"test": 1}))
        self.enterContext(contextlib.redirect_stderr(io.StringIO()))

    def test_plan_validation_and_describe(self):
        spec = registry.PLUGINS["sampleedit"]
        self.assertEqual(spec["primary"], "sampleedit.json")
        src = _write_wav(self.tree / "sample.wav", _multi_hit_take(sr=8000, channels=1), sr=8000)
        job = main.plan({"goal": "sampleedit", "input": src.name, "mode": "both", "names": ["hit_a", "hit_b"]})
        self.assertEqual(job["needs"], ["cpu"])
        with self.assertRaisesRegex(ValueError, "duplicate clip name"):
            main.validate({"goal": "sampleedit", "input": "$audio", "names": ["dup", "dup"]}, slots={})
        with self.assertRaisesRegex(ValueError, "min_clips"):
            main.validate({"goal": "sampleedit", "input": "$audio", "mode": "ambience", "min_clips": 2}, slots={})
        with self.assertRaisesRegex(ValueError, "prefix"):
            main.validate({"goal": "sampleedit", "input": "$audio", "prefix": "../escape"}, slots={})

    def test_rms_window_rounding_and_threshold_branches(self):
        mono = np.arange(76, dtype=np.float64) / 80.
        envelope, win, hop = sample._envelope_rms(mono, 2000, win_ms=10.255, hop_ms=7.5)
        self.assertEqual((win, hop), (21, 15))
        starts = (0, 15, 30, 45)
        expected = [np.sqrt(np.mean(mono[k:k + 21] ** 2)) for k in starts]
        np.testing.assert_allclose(envelope, expected, atol=1e-15)
        rms, win, hop = sample._envelope_rms(np.array([.25, -.25]), 100)
        self.assertEqual((rms.tolist(), win, hop), ([.25], 8, 4))
        cases = (
            ([.004, .007, .013, .02, .15, .3], None, 10., [-44.313229443, -34.313229443, -40.313229443]),
            ([0.] * 7, None, 10., [-80., -70., -76.]),
            ([.9] * 5, None, 10., [-24., -14., -20.]),
            ([10 ** (-75 / 20)] * 3, None, 80., [-75., -6., -12.]),
            ([.025, .03, .04], None, 60., [-31.566112350, -28.566112350, -34.566112350]),
            ([0., 0., 0., .1], None, 80., [-80., -32., -38.]),
            ([.04, .05, .06], -35., 13., [-35., -35., -41.]),
        )
        for rms, floor, margin, levels in cases:
            with self.subTest(rms=rms, floor=floor):
                np.testing.assert_allclose(sample._estimate_thresholds(np.array(rms), floor, margin), levels, atol=1e-8, rtol=0)

    def test_zero_crossing_snaps_in_direction_and_falls_back_to_quiet_sample(self):
        mono = np.array([-.6, .5, .2, -.2, -.08, .92, .5, -.9])
        for index, search, direction, expected in (
            (4, 3, -1, 2), (3, 3, 1, 4), (4, 3, 0, 4), (-1, 1, 0, 0), (8, 1, 0, 7),
            (4, 1, -1, 4), (0, 4, -1, 0),
        ):
            with self.subTest(index=index, search=search, direction=direction):
                self.assertEqual(sample._snap_zero_crossing(mono, index, search, direction), expected)
        self.assertEqual(sample._snap_zero_crossing(np.array([.5, .4, .1, .6, .7]), 3, 3, -1), 2)
        self.assertEqual(sample._snap_zero_crossing(np.array([0., .7, -.5]), 1, 10, 1), 1)
        self.assertEqual(sample._snap_zero_crossing(np.array([-.8, -.5, 0., .7, .8]), 1, 3, 1), 2)

    def test_segments_split_at_inclusive_flux_threshold_and_recover_short_regions(self):
        levels = [0, .25, .25, .25, .25, .25, .5, .5, .25, 0, 0, .25, .25, .25, 0, 0]
        mono = np.zeros(len(levels)*8)
        self.assertEqual(sample._detect_segments(mono, 1000, np.array(levels), 8, -15, -20, 4, 16, 16),
                         [(8, 8, 56), (48, 48, 80), (88, 88, 120)])
        for levels, hop, active, release, min_clip, expected in (
            ([0, .125, .125, 0, 0], 8, -12., -20., 40, [(8, 8, 32)]),
            ([0, .5, .5, .5, .5, .5, 0, 0], 4, -12., -20., 128, [(4, 4, 28)]),
            ([0, .5, 0, 0], 4, -12., -20., 40, [(0, 0, 16)]),
            ([0, .5, .5, 0, 0], 8, -12., -20., 24, [(8, 8, 32)]),
            ([0, 0, 0, 0], 8, -12., -20., 24, [(0, 0, 32)]),
        ):
            with self.subTest(levels=levels, hop=hop):
                self.assertEqual(sample._detect_segments(np.zeros(hop*len(levels)), 1000, np.array(levels),
                                                        hop, active, release, 4, 2*hop, min_clip), expected)
        # A minimum-length hit remains a separate segment. A longer requested minimum combines short regions.
        levels = np.array([0., .5, 0., 0., .5, 0., 0.])
        self.assertEqual(sample._detect_segments(np.zeros(56), 1000, levels, 8, -12., -20., 3., 16., 5.),
                         [(8, 8, 24), (32, 32, 48)])
        self.assertEqual(sample._detect_segments(np.zeros(56), 1000, levels, 8, -12., -20., 3., 16., 40.),
                         [(8, 8, 48)])
        self.assertEqual(sample._detect_segments(np.zeros(48), 1000, np.array([0., 1., 1., 0., 0., 0.]),
                                                 8, 1., 0., 3., 16., 5.), [(8, 8, 32)])
        self.assertEqual(sample._detect_segments(np.zeros(56), 1000, np.array([0., .25, .25, 1., 1., 0., 0.]),
                                                 8, 0., -20., 3., 16., 5.), [(24, 24, 48)])
        levels = np.array([0., .75, .125, .125, .125, .125, .5, .5, 0., 0.])
        threshold = float(20 * np.log10(.5))
        self.assertEqual(sample._detect_segments(np.zeros(80), 1000, levels, 8, threshold, -24., 4., 16., 16.),
                         [(8, 8, 56), (48, 48, 72)])

    def test_quantization_preserves_fades_dc_removal_and_pcm_dynamics(self):
        left = np.r_[np.zeros(11), np.linspace(.4, -.7, 62)]
        samples = np.stack((left, -.625*left), axis=1)
        index = [0, 1, 6, 11, 13, 21, 52, 60, -2, -1]
        shaped = sample._shape_and_quantize(samples, 1999, 10.26, 12.26, False, -6.)
        np.testing.assert_array_equal(shaped[index], [
            [0, 0], [85, -53], [2384, -1490], [17281, -10801], [16099, -10062], [11372, -7108],
            [-6945, 4341], [-9353, 5846], [-155, 97], [0, 0],
        ])
        self.assertEqual(shaped.sum(axis=0).tolist(), [118472, -74048])
        normalized = sample._shape_and_quantize(samples, 1999, 10.26, 12.26, True, -6.)
        self.assertEqual(np.max(np.abs(normalized)), 16422)
        self.assertEqual(normalized.sum(axis=0).tolist(), [112586, -70364])
        for bad in (np.ones((24, 2)), np.full((24, 2), np.nan)):
            with self.assertRaisesRegex(ValueError, "exported clip is silent or non-finite"):
                sample._shape_and_quantize(bad, 1000, 0., 0., False, -3.)
        long = np.linspace(-.5, .5, 100)[:, None]
        shaped = sample._shape_and_quantize(long, 2000, .5, 10.255, False, -6.)
        self.assertEqual(shaped[0, 0], -16384)
        self.assertEqual(shaped[-1, 0], 0)
        expected = round(long[-2, 0]*32767 * .5*(1 + np.cos(19*np.pi/20)))
        self.assertEqual(shaped[-2, 0], expected)

    def test_ambience_bed_uses_trimmed_slice_or_tiles_short_audio(self):
        t = np.arange(333)
        raw = np.stack((.32*np.sin(.147*t), .48*np.sin(.255*t)), axis=1)
        rms = np.array([0., 0., .24, .24, .26, .24, .24, 0., 0.])
        cases = (
            (raw, rms, (31, -21., 4.05, 5.312, .09, 8.12, True, -4.), (178, 2),
             (.027369, .117587, 16), [-98046, -146226], [[-12192, -15204], [3271, 10398], [-12752, -18211]]),
            (raw[:33]*5, np.array([0., .25, 0.]), (13, -24., 0., 0., .11, 9.12, False, -4.), (217, 2),
             (0., .016726, 18), [-37448, -138074], [[-1257, -25036], [-71, 32746], [918, -25067]]),
            (raw, rms, (31, -21., 4.05, 5.312, None, 8.12, False, -4.), (173, 2),
             (.027369, .115053, 16), [-45989, -90178], [[-9917, -15401], [-2500, -2220], [-9907, -15870]]),
        )
        for source, envelope, options, shape, metadata, total, edge in cases:
            with self.subTest(options=options):
                pcm, info = sample._build_ambience_bed(source, source.mean(axis=1), 1973, envelope, *options)
                self.assertEqual(pcm.shape, shape)
                self.assertEqual((info["trim_start_s"], info["trim_end_s"], info["crossfade_samples"]), metadata)
                self.assertEqual(pcm.sum(axis=0).tolist(), total)
                np.testing.assert_array_equal(pcm[[0, 8, -1]], edge)

    def test_ambience_minimum_length_tail_padding_and_stable_window_selection(self):
        def bed(source, rms, *, hop, floor, tail_ms=0., seconds=None, fade_ms=0.):
            return sample._build_ambience_bed(source, source[:, 0], 1000, np.array(rms), hop, floor,
                                              0., tail_ms, seconds, fade_ms, False, -6.)

        raw = np.sin(np.arange(240)*.19)[:, None] * .2
        pcm, counts = bed(raw, [0., .09, .09, .09, 0.], hop=20, floor=-21., tail_ms=3.501, fade_ms=120.)
        self.assertEqual(pcm.shape, (64, 1))
        self.assertEqual(counts, {"trim_start_s": .020, "trim_end_s": .084, "crossfade_samples": 16})
        pcm, info = bed(raw[:80], [0., .3, .3, .3], hop=20, floor=-21., seconds=.06)
        self.assertEqual(pcm.shape, (64, 1))
        self.assertEqual(info["trim_end_s"], .064)
        pcm, info = bed(raw[:100], [1.]*10, hop=10, floor=-21., fade_ms=120.)
        self.assertEqual(pcm.shape, (100, 1))
        self.assertEqual(info["crossfade_samples"], 25)
        with mock.patch.object(sample, "_envelope_rms", return_value=(np.array([.4, .1, .4, .2, .2, .2]), 20, 20)):
            _, info = bed(raw, [1.]*12, hop=20, floor=-21., seconds=.06)
        self.assertGreaterEqual(info["trim_start_s"], .060)
        self.assertLessEqual(info["trim_start_s"], .064)
        _, info = bed(raw*.001, [0.]*12, hop=20, floor=-21., seconds=.064)
        self.assertLessEqual(info["trim_start_s"], .004)

        short = raw[:70].copy()
        short[63:70, 0] = [.1, .6, .93, .75, .52, .37, .37]
        _, info = bed(short, [1.]*7, hop=10, floor=-21., seconds=.064)
        self.assertEqual(info["trim_start_s"], .004)

        near_limit = np.tile([32764.2/32767, -32764.2/32767], 32)[:, None]
        pcm, _ = bed(near_limit, [1.]*8, hop=8, floor=-21., seconds=.064)
        np.testing.assert_array_equal(pcm[:, 0], np.tile([32764, -32764], 32))

    def test_export_caps_clips_disambiguates_names_and_reports_exact_audio_timing(self):
        sr = 8017
        src = _write_wav(self.tree / "hits.wav", _multi_hit_take(sr, 2), sr)
        step = registry.normalize({
            "kind": "sampleedit", "input": src.name, "mode": "both", "prefix": "tap", "names": ["tap_02"], "max_clips": 2,
            "attack_pad_ms": 10.29, "tail_pad_ms": 43.527, "bed_seconds": .317, "bed_crossfade_ms": 74.79,
            "normalize": True, "peak_dbfs": -6,
        })
        path = sample.run(step, self.tree, lambda name: self.tree / name, None)
        doc = json.loads(path.read_text())
        self.assertEqual(doc["source"], {"sample_rate": 8017, "channels": 2, "frames": 17637, "seconds": 2.19995,
                                         "peak_dbfs": -4.28, "rms_dbfs": -20.2})
        self.assertEqual(doc["analysis"], {"noise_floor_dbfs": -51.31, "active_threshold_dbfs": -39.31,
                                           "release_threshold_dbfs": -45.31})
        self.assertEqual(doc["counts"], {"oneshots": 2, "ambience": 1, "total": 3, "total_clipped_samples": 0})
        self.assertEqual(doc["oneshots"], [
            {"id": "tap_02", "file": "exports/oneshots/tap_02.wav", "start_s": .233753, "onset_s": .244480,
             "end_s": .578895, "attack_preserved_ms": 10.73, "tail_preserved_ms": 45.03, "frames": 2767,
             "seconds": .345142, "peak_dbfs": -6., "rms_dbfs": -18.61, "wavcheck_ok": True, "clipped_samples": 0},
            {"id": "tap_02_02", "file": "exports/oneshots/tap_02_02.wav", "start_s": .882749, "onset_s": .893102,
             "end_s": 1.226020, "attack_preserved_ms": 10.35, "tail_preserved_ms": 43.53, "frames": 2752,
             "seconds": .343271, "peak_dbfs": -6., "rms_dbfs": -18.62, "wavcheck_ok": True, "clipped_samples": 0},
        ])
        self.assertEqual(doc["ambience"], {"id": "ambience", "file": "exports/beds/ambience.wav", "loop": True,
                                           "trim_start_s": 1.891106, "trim_end_s": 2.19995, "crossfade_samples": 600,
                                           "frames": 2541, "seconds": .316951, "peak_dbfs": -6., "rms_dbfs": -13.1,
                                           "clipped_samples": 0, "loop_boundary_jump": .018799, "loop_click_risk": False,
                                           "wavcheck_ok": True})

    def test_layered_export_reuses_transient_render_and_writes_manifest(self):
        import transients

        source = {"kind": "sampleedit", "input": "body.wav", "components": ["click.wav"], "layers": [{"source": 0}, {"source": 1}],
                  "mode": "oneshot", "normalize": False, "peak_dbfs": -9.0}
        for normalize in (False, True):
            with self.subTest(normalize=normalize):
                dest = self.tree / str(normalize)
                dest.mkdir()
                stems = {"file": "mix.wav", "tracks": [{"file": "body.wav"}, {"file": "click.wav"}]}
                with mock.patch.object(transients, "render", return_value=stems) as render:
                    report = sample.run(dict(source, normalize=normalize), dest, lambda ref: self.tree / ref, None)
                self.assertEqual(report, dest / "sampleedit.json")
                self.assertTrue((dest / "exports").is_dir())
                render.assert_called_once_with([self.tree / "body.wav", self.tree / "click.wav"], source["layers"],
                                               dest / "exports", ceiling=-9.0 if normalize else None)
                self.assertEqual(json.loads(report.read_text()), {
                    "schema": "artpipe.sampleedit.v1", "mode": "oneshot", "counts": {"oneshots": 1, "ambience": 0,
                                                                                "total": 1, "total_clipped_samples": 0},
                    "oneshots": [{"file": "exports/mix.wav", "tracks": [{"file": "exports/body.wav"}, {"file": "exports/click.wav"}]}],
                    "ambience": None,
                })
                self.assertEqual(sample.measure(source, report), {"exported_nonempty": True, "clip_count": 1,
                                                                 "total_clipped_samples": 0})

    def test_oneshot_export_honors_minimum_frame_count_and_ambience_only_mode(self):
        source = _write_wav(self.tree / "tiny.wav", np.sin(np.arange(90)*.3)[:, None] * .2, 1000)
        step = registry.normalize({"kind": "sampleedit", "input": source.name, "attack_pad_ms": 0,
                                   "tail_pad_ms": 0, "fade_in_ms": 0, "fade_out_ms": 0, "mode": "oneshot"})
        with (mock.patch.object(sample, "_detect_segments", return_value=[(1, 1, 17)]),
              mock.patch.object(sample, "_snap_zero_crossing", side_effect=lambda data, index, search, direction: index) as snap):
            path = sample.run(step, self.tree, lambda _: source, None)
        hit, = json.loads(path.read_text())["oneshots"]
        self.assertEqual(hit["frames"], 16)
        self.assertEqual([c.kwargs["direction"] for c in snap.call_args_list], [-1, 1])
        with (mock.patch.object(sample, "_detect_segments", return_value=[(1, 1, 17), (26, 26, 43)]),
              mock.patch.object(sample, "_snap_zero_crossing", side_effect=lambda data, index, search, direction: index)):
            path = sample.run(dict(step, tail_pad_ms=20), self.tree, lambda _: source, None)
        hits = json.loads(path.read_text())["oneshots"]
        self.assertEqual((hits[0]["end_s"], hits[1]["start_s"]), (.026, .026))
        with (mock.patch.object(sample, "_detect_segments", return_value=[]),
              self.assertRaisesRegex(ValueError, "no valid one-shot clips could be exported")):
            sample.run(step, self.tree, lambda _: source, None)
        path = sample.run(dict(step, mode="ambience", bed_seconds=.08), self.tree, lambda _: source, None)
        info = json.loads(path.read_text())
        self.assertEqual(info["counts"], {"oneshots": 0, "ambience": 1, "total": 1, "total_clipped_samples": 0})

    def test_split_onsets_preserve_attack_tail_and_export_ambience(self):
        src = _write_wav(self.tree / "hits.wav", _multi_hit_take(sr=8000, channels=2), sr=8000)
        res = main.run(
            {
                "goal": "sampleedit",
                "input": src.name,
                "mode": "both",
                "names": ["wood", "metal", "stone"],
                "attack_pad_ms": 12.0,
                "tail_pad_ms": 80.0,
                "bed_name": "room",
                "bed_seconds": 0.6,
                "bed_crossfade_ms": 100.0,
                "normalize": True,
                "min_clips": 3,
                "max_clipped": 0,
            },
            cache=True,
        )
        self.assertTrue(res["ok"])
        out_json = self.home / res["results"]["asset"]
        data = json.loads(out_json.read_text(encoding="utf-8"))
        self.assertEqual(data["schema"], "artpipe.sampleedit.v1")
        self.assertEqual(data["counts"]["oneshots"], 3)
        self.assertEqual([item["id"] for item in data["oneshots"]], ["wood", "metal", "stone"])
        for item in data["oneshots"]:
            wav_path = out_json.parent / item["file"]
            self.assertTrue(wav_path.is_file())
            self.assertGreaterEqual(item["attack_preserved_ms"], 5.0)
            self.assertGreater(item["seconds"], 0.1)
            self.assertTrue(item["wavcheck_ok"])
            pcm, sr = wavcheck.read_wav16(wav_path)
            self.assertEqual((sr, pcm.shape[1]), (8000, 2))
        bed = data["ambience"]
        self.assertIsNotNone(bed)
        self.assertTrue((out_json.parent / bed["file"]).is_file())
        self.assertAlmostEqual(bed["seconds"], 0.6, places=2)
        self.assertFalse(bed["loop_click_risk"])

    def test_acceptance_check_rejects_too_few_clips(self):
        import acceptance

        src = _write_wav(self.tree / "hits.wav", _multi_hit_take(sr=8000, channels=1), sr=8000)
        dest = self.tree / "out"
        dest.mkdir()
        step = registry.normalize({"kind": "sampleedit", "input": src.name, "mode": "oneshot", "min_clips": 8})
        mod = registry.run_module("sampleedit")
        out_json = mod.run(step, dest, lambda _r: src, None)
        with self.assertRaisesRegex(acceptance.Rejected, "clip_count"):
            acceptance.Gates(step, {}).measure(registry.PLUGINS["sampleedit"], mod, out_json)

    def test_ambience_bed_excludes_foreground_hits_and_keeps_full_length(self):
        sr = 16000
        rng = np.random.default_rng(42)
        total = int(sr * 3.4)
        t = np.arange(total, dtype=np.float64) / sr
        steady = (0.045 * np.convolve(rng.standard_normal(total), np.ones(16) / 16.0, mode="same")
                  + 0.015 * np.sin(2.0 * np.pi * 85.0 * t))[:, None]
        steady_peak = float(np.max(np.abs(steady)))

        # Case 1: front-loaded field take (4 loud hits in first half, steady bed in second half)
        field = steady.copy()
        for onset_s, freq in ((0.18, 240.0), (0.62, 410.0), (1.06, 310.0), (1.48, 520.0)):
            p = int(onset_s * sr)
            hl = int(0.22 * sr)
            ht = np.arange(hl, dtype=np.float64) / sr
            field[p : p + hl, 0] += 0.72 * np.sin(2.0 * np.pi * freq * ht) * np.exp(-ht / 0.05)

        # Case 2: scattered clinks across the entire clip (no single gap reaches full length)
        scattered = steady.copy()
        for onset_s, freq in ((0.30, 920.0), (1.02, 1340.0), (1.78, 740.0), (2.52, 1580.0), (3.08, 1120.0)):
            p = int(onset_s * sr)
            hl = int(0.18 * sr)
            ht = np.arange(hl, dtype=np.float64) / sr
            scattered[p : p + hl, 0] += 0.68 * np.sin(2.0 * np.pi * freq * ht) * np.exp(-ht / 0.035)

        for name, buf, expected_hits in (("field", field, 4), ("scattered", scattered, 5)):
            with self.subTest(case=name):
                src = _write_wav(self.tree / f"{name}.wav", buf, sr=sr)
                dest = self.tree / f"{name}_out"
                dest.mkdir()
                step = registry.normalize({"kind": "sampleedit", "input": src.name, "mode": "both", "normalize": False})
                out_json = sample.run(step, dest, lambda _r: src, None)
                doc = json.loads(out_json.read_text())
                self.assertEqual(doc["counts"]["oneshots"], expected_hits)
                self.assertEqual(doc["ambience"]["frames"], total)
                self.assertAlmostEqual(doc["ambience"]["seconds"], 3.4, places=4)
                self.assertFalse(doc["ambience"]["loop_click_risk"])
                bed_pcm, _ = wavcheck.read_wav16(dest / doc["ambience"]["file"])
                bed_peak = float(np.max(np.abs(bed_pcm))) / 32768.0
                # No foreground hit (> 0.50) leaked into the unnormalized steady bed (~0.05 peak).
                self.assertLess(bed_peak, steady_peak * 1.8)


if __name__ == "__main__":
    unittest.main()
