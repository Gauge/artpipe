"""Fast invariant tests for the mixpreview capability plugin."""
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
import wavcheck


def _write_tone(path: Path, freq: float, seconds: float, amp: float = 0.4, sr: int = 16000, channels: int = 1) -> Path:
    n = int(round(sr * seconds))
    t = np.arange(n, dtype=np.float64) / sr
    sig = amp * np.sin(2.0 * np.pi * freq * t)
    arr = np.repeat(sig[:, None], channels, axis=1)
    pcm = np.clip(np.rint(arr * 32767.0), -32766, 32766).astype("<i2")
    with wave.open(str(path), "wb") as out:
        out.setnchannels(channels)
        out.setsampwidth(2)
        out.setframerate(sr)
        out.writeframes(pcm.tobytes())
    return path


class MixPreviewTests(unittest.TestCase):
    def test_timeline_validation_reports_exact_field_and_boundaries(self):
        from capabilities.mixpreview import plan

        step = dict(dialogue=["$voice"], effects=["$impact"], music=["$music"],
                    bus_gains_db={}, ducking={})
        plan.validate({**step, "bus_gains_db": {"dialogue": -60, "music": 24},
                       "ducking": {"threshold_db": -90, "reduction_db": 48, "attack_ms": 2000},
                       "placements": [{"bus": "dialogue", "clip": 0, "gain_db": -60, "pan": -1,
                                       "fade_in_ms": 0, "fade_out_ms": 10000, "duration_s": None},
                                      {"bus": "music", "gain_db": 24, "pan": 1, "loop": False}]})
        plan.validate({**step, "ducking": {"threshold_db": 0, "reduction_db": 0, "attack_ms": 0}})
        plan.validate({**step, "ducking": {"source": "music"}})
        self.assertEqual(plan.NESTED["bus_gains_db"], {"dialogue?": "num", "effects?": "num", "music?": "num"})
        self.assertEqual(plan.NESTED["ducking"]["enabled?"], "bool")
        placement = plan.NESTED["placements"][0]
        self.assertEqual({key: placement[key] for key in ("fade_in_ms?", "fade_out_ms?", "loop?")},
                         {"fade_in_ms?": "num", "fade_out_ms?": "num", "loop?": "bool"})
        self.assertEqual(plan.CONDITIONS["bus"], ("dialogue", "effects", "music"))

        for gains, diagnostic in (
            ({"vocals": 0}, "bus_gains_db has unknown buses ['vocals']"),
            ({"dialogue": True}, "bus_gains_db.dialogue must be in [-60, 24]"),
            ({"dialogue": -60.5}, "bus_gains_db.dialogue must be in [-60, 24]"),
            ({"music": 24.5}, "bus_gains_db.music must be in [-60, 24]"),
        ):
            with self.subTest(gains=gains):
                with self.assertRaises(ValueError) as error:
                    plan.validate({**step, "bus_gains_db": gains})
                self.assertEqual(str(error.exception), diagnostic)

        for ducking, diagnostic in (
            ({"enabled": 0}, "ducking.enabled must be boolean"),
            ({"source": "vocals"}, "ducking.source must be one of ['dialogue', 'effects', 'music']"),
            ({"targets": []}, "ducking.targets must be a nonempty list of ['dialogue', 'effects', 'music']"),
            ({"targets": ["vocals"]}, "ducking.targets must be a nonempty list of ['dialogue', 'effects', 'music']"),
            ({"threshold_db": -90.5}, "ducking.threshold_db must be in [-90, 0]"),
            ({"threshold_db": .5}, "ducking.threshold_db must be in [-90, 0]"),
            ({"reduction_db": 48.5}, "ducking.reduction_db must be in [0, 48]"),
            ({"attack_ms": 2000.5}, "ducking.attack_ms must be in [0, 2000.0]"),
            ({"enabled": True, "targets": ["dialogue"]}, "ducking.targets cannot include ducking.source"),
            ({"enabled": True, "source": "music"}, "ducking.targets cannot include ducking.source"),
        ):
            with self.subTest(ducking=ducking):
                with self.assertRaises(ValueError) as error:
                    plan.validate({**step, "ducking": ducking})
                self.assertEqual(str(error.exception), diagnostic)

        with self.assertRaisesRegex(ValueError, "^placements must be a nonempty list when supplied$"):
            plan.validate({**step, "placements": []})
        for placement, diagnostic in (
            ({"extra": 0}, "has unsupported keys ['extra']"),
            ({"bus": "vocals"}, ".bus must be one of ['dialogue', 'effects', 'music']"),
            ({"clip": 1}, ".clip=1 out of range for bus dialogue (1 clips)"),
            ({"start_s": -.01}, ".start_s must be nonnegative"),
            ({"gain_db": 24.5}, ".gain_db must be in [-60, 24]"),
            ({"pan": -1.5}, ".pan must be in [-1, 1]"),
            ({"pan": 1.5}, ".pan must be in [-1, 1]"),
            ({"fade_in_ms": 10000.5}, ".fade_in_ms must be in [0, 10000]"),
            ({"fade_out_ms": -1}, ".fade_out_ms must be in [0, 10000]"),
            ({"loop": 0}, ".loop must be boolean"),
            ({"duration_s": 0}, ".duration_s must be positive or null"),
            ({"label": " "}, ".label must be nonempty text"),
        ):
            with self.subTest(placement=placement):
                with self.assertRaises(ValueError) as error:
                    plan.validate({**step, "placements": [{"bus": "dialogue", **placement}]})
                separator = "" if diagnostic.startswith(".") else " "
                self.assertEqual(str(error.exception), f"placements[0]{separator}{diagnostic}")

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

    def test_validation_checks(self):
        with self.assertRaisesRegex(ValueError, "at least one clip"):
            main.validate({"goal": "mixpreview"}, slots={})
        with self.assertRaisesRegex(ValueError, "ducking.targets"):
            main.validate({
                "goal": "mixpreview",
                "dialogue": ["$d"],
                "ducking": {"enabled": True, "source": "dialogue", "targets": ["dialogue"]},
            }, slots={})
        with self.assertRaisesRegex(ValueError, "out of range"):
            main.validate({
                "goal": "mixpreview",
                "music": ["$m"],
                "placements": [{"bus": "music", "clip": 2, "start_s": 0.0}],
            }, slots={})

    def test_timeline_bus_gains_ducking_and_peak_checks(self):
        dlg = _write_tone(self.tree / "dlg.wav", 440.0, 0.25, amp=0.5, sr=8000, channels=1)
        sfx = _write_tone(self.tree / "sfx.wav", 880.0, 0.12, amp=0.4, sr=8000, channels=1)
        mus = _write_tone(self.tree / "mus.wav", 220.0, 0.75, amp=0.4, sr=8000, channels=2)

        res = main.run(
            {
                "goal": "mixpreview",
                "dialogue": [dlg.name],
                "effects": [sfx.name],
                "music": [mus.name],
                "sample_rate": 8000,
                "bus_gains_db": {"dialogue": 0.0, "effects": -6.0, "music": -6.0},
                "ducking": {
                    "enabled": True,
                    "source": "dialogue",
                    "targets": ["music"],
                    "threshold_db": -30.0,
                    "reduction_db": 10.0,
                    "attack_ms": 10.0,
                    "hold_ms": 25.0,
                    "release_ms": 60.0,
                },
                "placements": [
                    {"bus": "music", "clip": 0, "start_s": 0.0, "duration_s": 0.75},
                    {"bus": "dialogue", "clip": 0, "start_s": 0.2},
                    {"bus": "effects", "clip": 0, "start_s": 0.55, "pan": 0.5},
                ],
                "max_peak_dbfs": -1.0,
                "min_duck_db": 6.0,
            },
            cache=True,
        )
        self.assertTrue(res["ok"])
        out_wav = self.home / res["results"]["asset"]
        report = json.loads((out_wav.parent / "mix.json").read_text(encoding="utf-8"))
        self.assertEqual(report["schema"], "artpipe.mixpreview.v1")
        self.assertEqual(len(report["timeline"]), 3)
        self.assertGreaterEqual(report["ducking"]["max_reduction_db"], 8.0)
        self.assertLess(
            report["buses"]["music"]["post_duck"]["rms_dbfs"],
            report["buses"]["music"]["pre_duck"]["rms_dbfs"] - 1.0,
        )
        self.assertLessEqual(report["master"]["peak_dbfs"], -1.0)
        self.assertEqual(report["master"]["clipped_samples"], 0)
        pcm, sr = wavcheck.read_wav16(out_wav)
        self.assertEqual((sr, pcm.shape[1]), (8000, 2))

    def test_peak_check_and_limiter_behavior(self):
        import acceptance
        import registry

        loud = _write_tone(self.tree / "loud.wav", 330.0, 0.15, amp=0.85, sr=8000, channels=2)
        mod = registry.run_module("mixpreview")
        spec = registry.PLUGINS["mixpreview"]

        # Without limiter, summing two loud clips fails peak/clipping gates
        raw_dest = self.tree / "raw_out"
        raw_dest.mkdir()
        raw_step = registry.normalize({
            "kind": "mixpreview",
            "music": [loud.name],
            "effects": [loud.name],
            "sample_rate": 8000,
            "max_peak_dbfs": -3.0,
        })
        raw_wav = mod.run(raw_step, raw_dest, lambda _r: loud, None)
        with self.assertRaisesRegex(acceptance.Rejected, "clipped_samples"):
            acceptance.Gates(dict(raw_step, integrity={"max_clipped_samples": 0}), {}).inspect(raw_wav)

        # With limiter enabled at -2.0 dBFS, render passes both inspect and measure gates cleanly
        lim_dest = self.tree / "lim_out"
        lim_dest.mkdir()
        lim_step = registry.normalize({
            "kind": "mixpreview",
            "music": [loud.name],
            "effects": [loud.name],
            "sample_rate": 8000,
            "limiter": True,
            "ceiling_dbfs": -2.0,
            "max_peak_dbfs": -1.5,
        })
        lim_wav = mod.run(lim_step, lim_dest, lambda _r: loud, None)
        gates = acceptance.Gates(lim_step, {})
        gates.inspect(lim_wav)
        gates.measure(spec, mod, lim_wav)
        report = json.loads((lim_dest / "mix.json").read_text(encoding="utf-8"))
        self.assertEqual(report["master"]["clipped_samples"], 0)
        self.assertLessEqual(report["master"]["peak_dbfs"], -1.5)
        self.assertGreater(report["limiter"]["max_reduction_db"], 1.0)


class MixPreviewNumericContractTests(unittest.TestCase):
    def setUp(self):
        from capabilities.mixpreview import run

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.mix = run

    def put_pcm(self, name, samples, sample_rate):
        arr = np.asarray(samples, dtype="<i2")
        with wave.open(str(self.folder / name), "wb") as output:
            output.setnchannels(arr.shape[1])
            output.setsampwidth(2)
            output.setframerate(sample_rate)
            output.writeframes(arr.tobytes())

    def render(self, options, destination=None):
        step = {"sample_rate": 8000, "channels": 2, "ducking": {}, "bus_gains_db": {},
                "master_gain_db": 0., "limiter": False, "ceiling_dbfs": -2., **options}
        folder = destination or self.folder
        wav = self.mix.run(step, folder, self.folder.joinpath, None)
        report = json.loads((folder / "mix.json").read_text())
        samples, sr = wavcheck.read_wav16(wav)
        self.assertEqual(sr, report["sample_rate"])
        return samples, report, wav

    def test_mix_resampling_and_stereo_pan_use_samples_axes_and_equal_power(self):
        from scipy import signal

        samples = np.array([[.25, .6], [.5, -.2], [-.5, .9]])
        self.assertIs(self.mix._resample(samples, 7200, 7200), samples)
        with mock.patch.object(signal, "resample_poly", return_value=np.ones((5, 2))) as resample:
            np.testing.assert_array_equal(self.mix._resample(samples, 7200, 4800), np.ones((5, 2)))
            resample.assert_called_once_with(samples, 2, 3, axis=0)
        with mock.patch.object(signal, "resample_poly", side_effect=RuntimeError("unavailable")):
            np.testing.assert_allclose(self.mix._resample(samples, 2, 4),
                                       [[.25, .6], [.375, .2], [.5, -.2], [0., .35], [-.5, .9], [-.5, .9]],
                                       rtol=0, atol=1e-12)
        np.testing.assert_allclose(self.mix._to_channels(samples, 1, .8), [[.425], [.15], [.2]])
        np.testing.assert_allclose(self.mix._to_channels(samples, 2, 0.), samples, atol=1e-12)
        np.testing.assert_allclose(self.mix._to_channels(samples[:, :1], 2, -1.),
                                   np.concatenate([samples[:, :1], np.zeros((3, 1))], axis=1), atol=1e-12)
        np.testing.assert_allclose(self.mix._to_channels(samples, 2, .4), samples * [.6420395219, 1], atol=1e-9)

    def test_mix_fade_and_ducking_curves_use_exact_sample_and_block_timings(self):
        samples = np.ones((18, 2))
        ramp = self.mix._apply_fades(samples, 2000, 3, 3)
        end = [.0, .0954915028, .3454915028, .6545084972, .9045084972, 1.]
        np.testing.assert_allclose(ramp[:, 0], [*end, *([1] * 6), *reversed(end)], atol=1e-10)
        np.testing.assert_allclose(ramp[:, 0], ramp[:, 1])

        source = np.zeros((144, 1))
        source[20:40] = 1
        options = dict(self.mix.DUCK_DEFAULTS, enabled=True, threshold_db=-10., reduction_db=6., attack_ms=10.,
                       hold_ms=10., release_ms=25.)
        curve, report = self.mix._compute_ducking_curve(source, 4000, options)
        np.testing.assert_allclose(curve[[0, 19, 20, 40, 60, 80, 100, 120, 143]],
                                   [2.3608160417, 3.7211279874, 3.7927233530, 4.6612190391, 5.1879883006,
                                    4.2475655683, 3.4776125565, 2.8472283473, 2.3311134090], atol=1e-10)
        self.assertEqual(report, {"enabled": True, "source": "dialogue", "targets": ["music"], "threshold_db": -10.,
                                  "target_reduction_db": 6., "max_reduction_db": 5.19,
                                  "mean_active_reduction_db": 3.75, "ducked_seconds": .036})
        curve, report = self.mix._compute_ducking_curve(source, 4000, dict(options, enabled=False))
        np.testing.assert_array_equal(curve, np.zeros(144))
        self.assertEqual(report, {"enabled": False, "source": "dialogue", "targets": ["music"],
                                  "max_reduction_db": 0., "mean_active_reduction_db": 0., "ducked_seconds": 0.})
        flat = np.ones((57, 2))
        curve, report = self.mix._compute_ducking_curve(flat, 8000, dict(options, threshold_db=0., reduction_db=.25,
                                                                       attack_ms=0., release_ms=0.))
        np.testing.assert_array_equal(curve, np.full(57, .25))
        self.assertEqual((report["max_reduction_db"], report["ducked_seconds"]), (.25, 0.))

    def test_mix_limiter_catches_interblock_peaks_and_keeps_release_timing(self):
        src = np.full((44, 1), .1)
        src[18:21], src[24], src[31] = 1.4, 1.2, 1.1
        out, report = self.mix._apply_limiter(src, 1000, -6)
        self.assertEqual(report, 8.92)
        np.testing.assert_allclose(out[[0, 7, 17, 18, 19, 20, 23, 24, 31, 39, 43], 0],
                                   [.1, .0438242021, .0358921856, .5011872336, .5011872336, .5011872336,
                                    .0364507708, .4385264201, .4782223529, .0505306175, .0513971505], atol=1e-10)
        self.assertEqual(self.mix._approx_true_peak_dbfs(np.array([-.5, .5, .5, -.5])[:, None]), -4.08)
        self.assertEqual(self.mix._approx_true_peak_dbfs(np.array([0., .7, .7, 0.])[:, None]), -2.07)
        self.assertEqual(self.mix._bus_stats(np.zeros((0, 2)), 1000),
                         {"peak_dbfs": None, "rms_dbfs": None, "active_seconds": 0.})

    def test_mix_automatic_placements_layer_together_and_sequential_opt_in_keeps_gaps(self):
        loaded = {
            "music": [{"seconds": .425657, "is_loop": True}, {"seconds": .7, "is_loop": True}],
            "dialogue": [{"seconds": .425657, "is_loop": False}, {"seconds": .7, "is_loop": False}],
            "effects": [{"seconds": .425657, "is_loop": True}, {"seconds": .7, "is_loop": False}],
        }
        self.assertEqual(self.mix._auto_placements(loaded), [
            {"bus": "music", "clip": 0, "start_s": 0., "label": "music_01", "loop": True, "duration_s": .7},
            {"bus": "music", "clip": 1, "start_s": 0., "label": "music_02"},
            {"bus": "dialogue", "clip": 0, "start_s": 0., "label": "dialogue_01"},
            {"bus": "dialogue", "clip": 1, "start_s": 0., "label": "dialogue_02"},
            {"bus": "effects", "clip": 0, "start_s": 0., "label": "effect_01", "loop": True, "duration_s": .7},
            {"bus": "effects", "clip": 1, "start_s": 0., "label": "effect_02"},
        ])
        self.assertEqual(self.mix._auto_placements(loaded, sequential=True), [
            {"bus": "music", "clip": 0, "start_s": 0., "label": "music_01"},
            {"bus": "music", "clip": 1, "start_s": .4257, "label": "music_02"},
            {"bus": "dialogue", "clip": 0, "start_s": .25, "label": "dialogue_01"},
            {"bus": "dialogue", "clip": 1, "start_s": .9257, "label": "dialogue_02"},
            {"bus": "effects", "clip": 0, "start_s": 0., "label": "effect_01"},
            {"bus": "effects", "clip": 1, "start_s": .9257, "label": "effect_02"},
        ])
        loaded["music"] = []
        self.assertEqual(self.mix._auto_placements(loaded, sequential=True)[0]["start_s"], 0.)

    def test_mix_pcm_and_report_reflect_loop_pan_gain_and_truncated_steps(self):
        self.put_pcm("voice.wav", np.tile([[16384]], (8, 1)), 8000)
        self.put_pcm("fx.wav", np.tile([[8192, 4096]], (8, 1)), 8000)
        samples, doc, wav = self.render({"dialogue": ["voice.wav"], "effects": ["fx.wav"], "master_gain_db": .27891,
                                         "bus_gains_db": {"dialogue": -4.4567}, "duration_s": .010125,
                                         "placements": [
                                             {"bus": "dialogue", "duration_s": .002125, "loop": True, "start_s": .001125,
                                              "gain_db": 1.1345, "fade_in_ms": 0., "fade_out_ms": 0., "pan": -1.},
                                             {"bus": "effects", "duration_s": .000375, "start_s": .003125,
                                              "pan": .4567, "fade_in_ms": 0., "fade_out_ms": 0., "label": "detail"},
                                             {"bus": "effects", "start_s": .2},
                                         ]})
        self.assertEqual((doc["sample_rate"], doc["frames"], doc["seconds"], doc["channels"], doc["master_gain_db"]),
                         (8000, 81, .010125, 2, .28))
        self.assertEqual(doc["timeline"], [
            {"index": 0, "label": "dialogue_01", "bus": "dialogue", "clip": 0, "source": "voice.wav",
             "start_s": .001125, "end_s": .00325, "duration_s": .002125, "gain_db": 1.13, "pan": -1., "loop": True},
            {"index": 1, "label": "detail", "bus": "effects", "clip": 0, "source": "fx.wav",
             "start_s": .003125, "end_s": .0035, "duration_s": .000375, "gain_db": 0., "pan": .457, "loop": False},
        ])
        self.assertEqual(doc["limiter"], {"enabled": False, "ceiling_dbfs": -2., "max_reduction_db": 0.})
        self.assertEqual(doc["buses"]["dialogue"]["gain_db"], -4.46)
        self.assertEqual(doc["master"]["pre_limiter_overs"], 0)
        self.assertEqual(doc["master"]["clipped_samples"], 0)
        self.assertEqual(self.mix.measure({}, wav), {"mix_valid": True, "peak_dbfs": doc["master"]["peak_dbfs"],
                                                    "ducking_applied_db": 0.})
        np.testing.assert_array_equal(samples[[0, 8, 9, 24, 25, 26, 27, 28, 80]],
                                      [[0, 0], [0, 0], [11541, 0], [11541, 0], [16492, 4230], [4951, 4230],
                                       [4951, 4230], [0, 0], [0, 0]])

    def test_mix_short_nonlooping_clip_keeps_requested_window_and_silence(self):
        self.put_pcm("short.wav", np.tile([[8192]], (8, 1)), 8000)
        samples, report, _ = self.render({
            "effects": ["short.wav"], "channels": 1,
            "placements": [{"bus": "effects", "start_s": .008, "duration_s": .003,
                            "fade_in_ms": 0., "fade_out_ms": 0.}],
        })
        self.assertEqual(len(samples), 88)
        expected = np.zeros((88, 1), dtype=np.int16)
        expected[64:72] = 8192
        np.testing.assert_array_equal(samples, expected)
        self.assertEqual((report["timeline"][0]["duration_s"], report["timeline"][0]["end_s"]), (.001, .009))

    def test_mix_zero_release_and_short_tail_follow_the_exact_rms_gate(self):
        options = dict(self.mix.DUCK_DEFAULTS, enabled=True, threshold_db=-1., reduction_db=.8, hold_ms=0.,
                       attack_ms=0., release_ms=0.)
        audio = np.zeros((17, 1))
        audio[-1, 0] = 1
        curve, report = self.mix._compute_ducking_curve(audio, 1000, options)
        np.testing.assert_allclose(curve, np.linspace(0, .8, 17), atol=1e-12)
        self.assertEqual((report["ducked_seconds"], report["max_reduction_db"]), (.011, .8))
        audio = np.zeros((48, 1))
        audio[:16, 0] = .5
        curve, report = self.mix._compute_ducking_curve(audio, 1000, options)
        np.testing.assert_array_equal(curve[:32], np.zeros(32))
        self.assertEqual(report["mean_active_reduction_db"], 0.)
        curve, _ = self.mix._compute_ducking_curve(audio, 1000, dict(options, threshold_db=-6.1))
        self.assertEqual((curve[0], curve[16], curve[-1]), (.8, 0., 0.))
        curve, _ = self.mix._compute_ducking_curve(audio, 1000, dict(options, threshold_db=-6.1, attack_ms=.3))
        self.assertAlmostEqual(curve[0], .8 * (1 - np.exp(-32)), places=14)

    def test_mix_uses_default_duck_threshold_hold_and_exact_fade_rounding(self):
        audio = np.zeros((512, 1))
        audio[16:32, 0] = .015
        options = dict(self.mix.DUCK_DEFAULTS, enabled=True, attack_ms=0., release_ms=0.)
        curve, report = self.mix._compute_ducking_curve(audio, 3200, options)
        np.testing.assert_array_equal(curve, np.zeros_like(curve))
        self.assertEqual((report["threshold_db"], report["mean_active_reduction_db"]), (-36., 0.))
        audio[16:32, 0] = 1.
        curve, _ = self.mix._compute_ducking_curve(audio, 3080, options)
        self.assertEqual((curve[15 * 16], curve[16 * 16], curve[17 * 16]), (6., 6., 0.))
        left = self.mix._to_channels(np.array([[.5, .25]]), 2, -.4)
        np.testing.assert_allclose(left, [[.5, .1605098805]])
        fade = self.mix._apply_fades(np.ones((40, 1)), 1000, 0., 7.501)
        np.testing.assert_allclose(fade[-8:, 0], (1 + np.cos(np.linspace(0, np.pi, 8))) / 2, atol=1e-12)

    def test_mix_automatic_and_explicit_clips_preserve_submillisecond_rounding(self):
        sr = 60090
        self.put_pcm("quiet.wav", np.full((3, 1), 1200), sr)
        self.put_pcm("second.wav", np.full((4, 1), 2500), sr)
        placements = self.mix._auto_placements

        def checked_placements(loaded, **kwargs):
            self.assertEqual([clip["seconds"] for clip in loaded["music"]], [.00005, .000067])
            return placements(loaded, **kwargs)

        with mock.patch.object(self.mix, "_auto_placements", side_effect=checked_placements):
            pcm, report, _ = self.render({"sample_rate": sr, "channels": 1, "music": ["quiet.wav", "second.wav"]})
        self.assertEqual(report["frames"], 64)
        self.assertEqual([(row["start_s"], row["end_s"], row["label"], row["loop"]) for row in report["timeline"]],
                         [(0., .000067, "music_01", True), (0., .000067, "music_02", False)])
        with mock.patch.object(self.mix, "_auto_placements", side_effect=checked_placements):
            _, seq_report, _ = self.render({"sample_rate": sr, "channels": 1, "sequential": True,
                                            "music": ["quiet.wav", "second.wav"]})
        self.assertEqual([(row["start_s"], row["end_s"], row["label"]) for row in seq_report["timeline"]],
                         [(0., .00005, "music_01"), (.0001, .000166, "music_02")])
        options = {"sample_rate": sr, "channels": 2, "music": ["quiet.wav", "second.wav"],
                   "placements": [{"bus": "music", "clip": 1, "fade_in_ms": 0., "fade_out_ms": 0.}]}
        pcm, report, _ = self.render(options)
        self.assertEqual((report["frames"], report["timeline"][0]["source"], report["timeline"][0]["pan"]),
                         (64, "second.wav", 0.))
        np.testing.assert_array_equal(pcm[:5], [[1768, 1768]] * 4 + [[0, 0]])

    def test_mix_layers_shorter_loops_and_normalizes_quiet_dialogue(self):
        sr = 8000
        t_amb = np.arange(sr // 2, dtype=np.float64) / sr
        amb_pcm = np.rint(0.18 * np.sin(2.0 * np.pi * 220.0 * t_amb) * 32767.0).astype("<i2")[:, None]
        t_mus = np.arange(2 * sr, dtype=np.float64) / sr
        mus_pcm = np.rint(0.28 * np.sin(2.0 * np.pi * 330.0 * t_mus) * 32767.0).astype("<i2")[:, None]
        t_dlg = np.arange(sr, dtype=np.float64) / sr
        # Very quiet speech (~ -55 dBFS) that previously disappeared under music without auto-leveling
        dlg_pcm = np.rint(0.0018 * np.sin(2.0 * np.pi * 440.0 * t_dlg) * 32767.0).astype("<i2")[:, None]
        amb_dir = self.folder / "amb"
        amb_dir.mkdir()
        with wave.open(str(amb_dir / "loop.wav"), "wb") as out:
            out.setparams((1, 2, sr, len(amb_pcm), "NONE", ""))
            out.writeframes(amb_pcm.tobytes())
        (amb_dir / "audio.json").write_text(json.dumps({"loop_samples": [0, len(amb_pcm)]}))
        self.put_pcm("music.wav", mus_pcm, sr)
        self.put_pcm("quiet_dlg.wav", dlg_pcm, sr)

        _, report, _ = self.render({
            "sample_rate": sr,
            "channels": 2,
            "effects": ["amb/loop.wav"],
            "music": ["music.wav"],
            "dialogue": ["quiet_dlg.wav"],
            "ducking": {"enabled": True, "source": "dialogue", "targets": ["music"], "threshold_db": -32.0, "reduction_db": 6.0},
        })
        by_bus = {row["bus"]: row for row in report["timeline"]}
        self.assertEqual(by_bus["effects"]["start_s"], 0.0)
        self.assertTrue(by_bus["effects"]["loop"])
        self.assertEqual(by_bus["effects"]["duration_s"], 2.0)
        self.assertEqual(by_bus["music"]["start_s"], 0.0)
        self.assertEqual(by_bus["dialogue"]["start_s"], 0.0)
        self.assertGreater(report["buses"]["dialogue"]["pre_duck"]["rms_dbfs"], -25.0)
        self.assertGreater(report["ducking"]["max_reduction_db"], 4.0)

    def test_mix_saturates_positive_peaks_and_distinguishes_silent_reports(self):
        self.put_pcm("loud.wav", np.full((200, 1), 24000), 8000)
        pcm, report, _ = self.render({"dialogue": ["loud.wav"], "music": ["loud.wav"], "channels": 1,
                                      "placements": [{"bus": key, "fade_in_ms": 0., "fade_out_ms": 0.}
                                                     for key in ("dialogue", "music")]})
        self.assertEqual(report["master"]["pre_limiter_overs"], 200)
        self.assertEqual(pcm.min(), 32767)
        self.assertEqual(pcm.max(), 32767)
        self.put_pcm("silent.wav", np.zeros((200, 1), dtype=np.int16), 8000)
        _, report, wav = self.render({"music": ["silent.wav"]})
        self.assertIsNone(report["master"]["headroom_db"])
        (self.folder / "mix.json").write_text(json.dumps({"schema": "artpipe.mixpreview.v1", "timeline": [{}],
                                                        "master": {"silent": False, "peak_dbfs": -18.}}))
        self.assertEqual(self.mix.measure({}, wav), {"mix_valid": True, "peak_dbfs": -18., "ducking_applied_db": 0.})


if __name__ == "__main__":
    unittest.main()
