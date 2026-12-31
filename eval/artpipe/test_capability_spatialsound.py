"""Fast invariant tests for spatialsound (pure CPU room IR, convolution and binaural preview)."""
import contextlib
import io
import json
import math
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
from capabilities.spatialsound import run as sp_run
from runs import Run
import wavcheck


def _write_mono_wav(path, seconds=0.12, freq=440.0, rate=48000):
    t = np.arange(int(round(seconds * rate))) / rate
    env = np.minimum(1.0, t / 0.01) * np.minimum(1.0, (seconds - t) / 0.01)
    sig = 0.4 * env * np.sin(2.0 * math.pi * freq * t)
    pcm = np.clip(np.rint(sig * 32767.0), -32766, 32766).astype("<i2")
    with wave.open(str(path), "wb") as out:
        out.setparams((1, 2, rate, 0, "NONE", ""))
        out.writeframes(pcm.tobytes())


class SpatialSoundTests(unittest.TestCase):
    def setUp(self):
        scratch = ROOT / "data/artpipe/tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        temp = tempfile.TemporaryDirectory(dir=scratch)
        self.addCleanup(temp.cleanup)
        base = Path(temp.name)
        self.home = base / "runtime"
        self.tree = base / "checkout"
        self.home.mkdir()
        self.tree.mkdir()
        self.dry = self.tree / "dry.wav"
        _write_mono_wav(self.dry, seconds=0.12)
        self.enterContext(mock.patch.object(main, "ROOT", self.tree))
        self.enterContext(mock.patch.object(main, "OUT", self.home / "output/artpipe"))
        self.enterContext(mock.patch.object(main, "locks", return_value=[]))
        self.enterContext(mock.patch.object(main.profiles, "weight_rows", return_value=[]))
        self.enterContext(mock.patch.object(execution, "fingerprint", return_value={"code": "1"}))
        self.enterContext(contextlib.redirect_stderr(io.StringIO()))

    def test_seeded_room_retains_reflections_stereo_delay_and_fade(self):
        rir, report = sp_run.generate_rir(
            (7, 5, 4), (2, 3, 1), (4, 1.5, 2.25), yaw=27, rt60=.23,
            damping=.63, max_order=3, seed=19, rate=8000,
        )
        self.assertEqual(rir.shape, (2116, 2))
        self.assertEqual(report, {"sabine_absorption": .5904, "mixing_time_ms": 80.0, "drr_db": -2.19})
        self.assertEqual(sp_run.measure_ir_rt60(rir, 8000), .3461)
        np.testing.assert_allclose(rir[[0, 1, 8, 31, 125, 300, 888, 1500, -4, -1]], [
            [.026953032, .288004224], [.006383483, .068210145], [0, 0],
            [.030527288, .094126047], [.010170979, .005141170],
            [.002323849, -.002166701], [.000796857, -.002097241], [-.000026215, .000705373],
            [.000001018, -.000001594], [0, 0],
        ], rtol=0, atol=1e-9)
        self.assertAlmostEqual(float(np.sum(rir * rir)), .269349980, places=8)

    def test_short_room_has_sample_length_floor_and_a_rightward_direct_path(self):
        rir, metadata = sp_run.generate_rir(
            (2, 3, 2), (1, 1, 1), (1.1, 1, 1), rate=2000, max_order=0, rt60=.1,
        )
        self.assertEqual(rir.shape, (500, 2))
        # The source is 0.1 m away and the minimum gain distance is 0.25 m.
        # Its direct ray reaches the right channel between samples zero and one.
        np.testing.assert_allclose(rir[:2], [[0, 4 * .1 * 2000 / 343], [0, 0]], atol=1e-12)
        self.assertEqual(metadata, {"sabine_absorption": .6037, "mixing_time_ms": 25.25, "drr_db": -.13})
        self.assertEqual(sp_run.measure_ir_rt60(rir, 2000), .105)

    def test_room_defaults_absorption_and_direct_energy_boundaries(self):
        rir, report = sp_run.generate_rir((6, 5, 3), (3, 2.5, 1.5), (3, 4, 1.5), rate=8000)
        self.assertEqual(rir.shape, (5520, 2))
        self.assertEqual(report, {"sabine_absorption": .1917, "mixing_time_ms": 69.15, "drr_db": -6.03})
        np.testing.assert_allclose(rir[110], [.0829251705, .0829251705], atol=1e-10)
        _, close = sp_run.generate_rir((.5, .5, .5), (.125, .125, .125), (.25, .125, .125),
                                      rt60=.05, max_order=0, rate=2000)
        self.assertEqual(close["sabine_absorption"], .2683)
        # The 85.75 m direct ray reaches sample 500, just beyond the allocated 500 samples.
        distant, report = sp_run.generate_rir((100, 5, 3), (1, 2, 1), (86.75, 2, 1),
                                             rt60=.1, max_order=0, rate=2000)
        self.assertEqual(distant.shape, (500, 2))
        np.testing.assert_array_equal(distant[:2], np.zeros((2, 2)))
        self.assertEqual(report["drr_db"], -76.78)
        _, low_rate = sp_run.generate_rir((4, 4, 3), (1.5, 1.5, 1.5), (1.75, 1.75, 1.75), rate=1000)
        self.assertEqual(low_rate["drr_db"], -2.18)

    def test_pcm_encoder_and_ffmpeg_fallback_use_exact_shapes(self):
        signal = np.zeros((16, 2))
        signal[0] = [.5, -1]
        encoded = self.tree / "levels.wav"
        pcm = sp_run._write_wav16(encoded, signal, peak_dbfs=-6, rate=8000)
        self.assertEqual(pcm[0].tolist(), [8211, -16422])
        with wave.open(str(encoded), "rb") as wav:
            self.assertEqual((wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getnframes()),
                             (2, 2, 8000, 16))
        for invalid in (np.zeros((16, 1)), np.zeros((15, 2)), np.zeros((16, 2)), np.full((16, 2), np.nan)):
            with self.subTest(shape=invalid.shape), self.assertRaises(ValueError):
                sp_run._write_wav16(encoded, invalid)
        with self.assertRaisesRegex(ValueError, "expected non-empty stereo array"):
            sp_run._write_wav16(encoded, np.ones((16, 1)))
        sp_run._write_wav16(encoded, np.full((16, 2), 1e-8))
        expected = np.linspace(-.75, .75, 16, dtype="<f4")
        with mock.patch.object(sp_run.subprocess, "run", return_value=mock.Mock(stdout=expected.tobytes())) as ffmpeg:
            decoded = sp_run._decode_48k(encoded, channels=1)
        ffmpeg.assert_called_once_with([
            "ffmpeg", "-nostdin", "-v", "error", "-i", str(encoded), "-ar", "48000",
            "-ac", "1", "-f", "f32le", "pipe:1",
        ], check=True, capture_output=True)
        self.assertEqual(decoded.dtype, np.float64)
        np.testing.assert_array_equal(decoded[:, 0], expected)
        with mock.patch.object(sp_run.subprocess, "run", return_value=mock.Mock(stdout=expected[:-1].tobytes())):
            with self.assertRaisesRegex(ValueError, "decoded audio too short"):
                sp_run._decode_48k(encoded, channels=1)

    def test_lowpass_impulse_and_rt60_degenerate_inputs(self):
        signal = np.zeros(21)
        signal[0] = 1
        alpha = math.exp(-2 * math.pi * 500 / 8000)
        np.testing.assert_allclose(sp_run._one_pole_lowpass(signal, 500, rate=8000),
                                   (1 - alpha) * alpha ** np.arange(21), atol=1e-15)
        np.testing.assert_array_equal(sp_run._one_pole_lowpass(signal, 3360, rate=8000), signal)
        # A pole of 0.39 keeps taps 0 through 15 in the truncated impulse response.
        pole = .39
        cutoff = -8000 * math.log(pole) / (2 * math.pi)
        expected = np.r_[(1 - pole) * pole ** np.arange(16), np.zeros(5)]
        np.testing.assert_allclose(sp_run._one_pole_lowpass(signal, cutoff, rate=8000), expected, rtol=0, atol=1e-15)
        self.assertEqual(sp_run.measure_ir_rt60(np.zeros((12, 2)), 8000), 0.0)
        self.assertEqual(sp_run.measure_ir_rt60(np.array([[1., 1.], [0., 0.]]), 1000), .002)
        self.assertEqual(sp_run.measure_ir_rt60(np.ones((1, 2)), 1000), .001)
        remaining = 10 ** (-25 / 10)
        amplitude = math.sqrt(remaining / (1 - remaining))
        self.assertEqual(sp_run.measure_ir_rt60(np.array([[1, 1], [amplitude, amplitude], [0, 0], [0, 0]]), 1000),
                         .004)
        preview = sp_run._audition_impulse(8000)
        self.assertEqual(len(preview), 200)
        np.testing.assert_allclose(preview[:8], [
            .5, .670650933, .539371417, .191743879, .362703683, .601217058, .189575462, -.475887778,
        ], rtol=0, atol=1e-9)

    def test_supplied_ir_preserves_wet_predelay_channels_and_report(self):
        dry, impulse = np.zeros((64, 2), "<i2"), np.zeros((4096, 2), "<i2")
        dry[[0, 8, 20]] = [(13000, -3000), (0, 5000), (-2000, 0)]
        impulse[[0, 4, 32]] = [(12000, 5000), (0, 1500), (1000, -500)]
        for name, signal in (("short.wav", dry), ("impulse.wav", impulse)):
            with wave.open(str(self.tree / name), "wb") as wav:
                wav.setparams((2, 2, 48000, 0, "NONE", ""))
                wav.writeframes(signal.tobytes())
        output = sp_run.run({
            "input": "short.wav", "ir": "impulse.wav", "wet": .45, "predelay_ms": .5,
            "peak_dbfs": -6, "room_size": [7, 5, 4], "listener_yaw": 23,
        }, self.tree, lambda name: self.tree / name, None)
        self.assertEqual(output, self.tree / "spatial.wav")
        result, rate = wavcheck.read_wav16(output)
        self.assertEqual((result.shape, rate), ((2464, 2), 48000))
        np.testing.assert_array_equal(result[[0, 8, 20, 24, 28, 32, 44, 56, -1]], [
            [15534, -3585], [0, 5975], [-2390, 0], [16422, -1579], [0, -474], [0, 2632],
            [-2527, 0], [1369, 158], [0, 0],
        ])
        report = json.loads((self.tree / "spatial.json").read_text())
        self.assertEqual(report["schema"], "artpipe.spatialsound.v1")
        self.assertEqual(report["axes"], "+X right, +Y forward, +Z up")
        self.assertEqual(report["geometry"], {"room_size": [7, 5, 4], "listener_pos": [3.5, 2.5, 1.6],
                                             "source_pos": [3.5, 4., 1.6], "listener_yaw_deg": 23})
        self.assertEqual(report["reverb"], {
            "target_rt60_s": None, "measured_ir_rt60_s": .002, "ir_seconds": .0853, "wet": .45,
            "predelay_ms": .5, "sabine_absorption": None, "mixing_time_ms": None, "drr_db": None,
        })
        self.assertEqual(report["output"]["seconds"], .051333)
        self.assertEqual(report["output"]["channels"], 2)
        self.assertTrue(report["stereo_output"])
        self.assertEqual(sp_run.measure({}, output), {"stereo_output": True, "mono_ratio": .6005, "tail_dbfs": -76.56})

    def test_generated_room_uses_requested_decay_and_damping(self):
        dry = np.zeros((32, 1))
        dry[[0, 31], 0] = [.7, -.12]
        with mock.patch.object(sp_run, "_decode_48k", return_value=dry):
            output = sp_run.run({"input": "dry.wav", "wet": .54, "max_order": 0, "rt60": .17, "damping": .25},
                                self.tree, Path, None)
        report = json.loads((self.tree / "spatial.json").read_text())
        self.assertEqual(report["ir_source"], "generated")
        self.assertEqual(report["reverb"], {
            "target_rt60_s": .17, "measured_ir_rt60_s": .337, "ir_seconds": .25, "wet": .54,
            "predelay_ms": 0.0, "sabine_absorption": .6765, "mixing_time_ms": 69.15, "drr_db": 3.47,
        })
        self.assertEqual(report["output"]["peak_dbfs"], -3.0)
        pcm, _ = wavcheck.read_wav16(output)
        np.testing.assert_array_equal(pcm[0], [23197, 23197])

    def test_audition_remains_fully_wet_and_fades_to_zero(self):
        impulse = np.zeros((128, 2))
        impulse[[0, 3, 75, 127]] = [(.8, .4), (.247, .38), (.0003, .00015), (.13, -.09)]
        with mock.patch.object(sp_run, "_decode_48k", return_value=impulse):
            output = sp_run.run({"ir": "ir.wav", "predelay_ms": .75}, self.tree, Path, None)
        report = json.loads((self.tree / "spatial.json").read_text())
        self.assertEqual(report["input_mode"], "ir_audition")
        self.assertEqual(report["reverb"]["wet"], 1.0)
        pcm, _ = wavcheck.read_wav16(output)
        self.assertEqual(pcm.shape, (1363, 2))
        np.testing.assert_array_equal(pcm[[0, 35, 36, 60, 163, -1]], [
            [0, 0], [0, 0], [12836, 6418], [10995, 7247], [-7982, -9755], [0, 0],
        ])
        self.assertEqual(report["output"]["tail_dbfs"], -18.31)

    def test_trim_respects_tail_threshold_and_default_wet(self):
        dry = np.r_[.7, np.zeros(15)].reshape(-1, 1)
        impulse = np.zeros((6800, 2))
        impulse[[0, 2800, 4000, 5800]] = [(.8, .4), (.022, .031), (.015, .005), (.00019, .00015)]
        for settings, expected in (({}, [23197, 18501]), ({"wet": 1.0}, [23197, 11599])):
            with self.subTest(settings=settings), mock.patch.object(sp_run, "_decode_48k", side_effect=[impulse, dry]):
                output = sp_run.run({"input": "dry.wav", "ir": "ir.wav", **settings}, self.tree, Path, None)
                pcm, _ = wavcheck.read_wav16(output)
                # The last above-threshold arrival is sample 4000, followed by a 40 ms margin.
                self.assertEqual(pcm.shape, (5920, 2))
                np.testing.assert_array_equal(pcm[0], expected)
                np.testing.assert_array_equal(pcm[-1], [0, 0])

    def test_short_mix_fades_its_last_reflection_and_rejects_silent_analysis(self):
        impulse = np.zeros((16, 2))
        impulse[[0, 15]] = [(.5, .25), (.375, -.125)]
        dry = np.zeros((128, 1))
        dry[[0, 124], 0] = [.75, .5]
        analyze_pcm = wavcheck.analyze_pcm

        def analyze_silent(pcm, rate):
            return {**analyze_pcm(pcm, rate), "silent": True}

        with (mock.patch.object(sp_run, "_decode_48k", side_effect=[impulse, dry]),
              mock.patch.object(wavcheck, "analyze_pcm", side_effect=analyze_silent)):
            output = sp_run.run({"ir": "ir.wav", "input": "dry.wav", "wet": 1.}, self.tree, Path, None)
        pcm, _ = wavcheck.read_wav16(output)
        self.assertEqual(pcm.shape, (143, 2))
        np.testing.assert_array_equal(pcm[[0, 15, 124, 139, 142]], [
            [23197, 11599], [17398, -5799], [15465, 7732], [2175, -725], [0, 0],
        ])
        self.assertFalse(json.loads((self.tree / "spatial.json").read_text())["stereo_output"])

    def test_validation_and_geometry(self):
        with self.assertRaisesRegex(ValueError, "room_size"):
            main.plan({"goal": "spatialsound", "room_size": [0, 5, 3]})
        with self.assertRaisesRegex(ValueError, "strictly inside"):
            main.plan({"goal": "spatialsound", "room_size": [6, 5, 3], "source_pos": [7, 2, 1]})

    def test_cardinals_yaw_and_stem_alignment(self):
        import spatial_audio
        from capabilities.spatialsound import plan

        angles = [[0, 0], [90, 0], [0, 90], [180, 0]]
        expected = [[1, 0, 0, 1], [1, -1, 0, 0], [1, 0, 1, 0], [1, 0, 0, -1]]
        np.testing.assert_allclose(spatial_audio.directions(angles, 0), expected, atol=1e-12)
        np.testing.assert_allclose(spatial_audio.directions([[0, 0]], 90), [[1, 1, 0, 0]], atol=1e-12)
        for bad in (dict(stems=["a"], directions=[[0, 91]]), dict(stems=["a"], channel_map=["FL", "FR"]),
                    dict(directions=angles), dict(stems=["a"], directions=[[0, 0]], wet=.2)):
            with self.assertRaises(ValueError):
                plan.validate(bad)

        stems = []
        for i in range(4):
            name = f"take{i}.wav"
            with wave.open(str(self.tree / name), "wb") as file:
                file.setparams((1, 2, 44100, 19, "NONE", ""))
                signal = np.zeros(19, "<i2")
                signal[i] = 5000
                file.writeframes(signal.tobytes())
            stems.append(name)
        dest = self.tree / "field"
        dest.mkdir()
        path = sp_run.run(dict(stems=stems, directions=angles), dest, lambda p: self.tree / p, None)
        pcm, hz, _ = wavcheck.read_pcm(path, multichannel=True)
        self.assertEqual(hz, 44100)
        np.testing.assert_array_equal(pcm[:4], np.array(expected) * 5000)
        stereo, _ = wavcheck.read_wav16(dest / "downmix.wav")
        self.assertGreater(stereo[1, 1], stereo[1, 0])
        self.assertGreater(stereo[0, 0], stereo[3, 0])
        self.assertEqual(stereo[2, 0], stereo[2, 1])
        with self.assertRaisesRegex(ValueError, "frame count"):
            sp_run.run(dict(stems=[stems[0], "dry.wav"], channel_map=["FR", "FL"]),
                       dest, lambda p: self.tree / p, None)

    def test_rir_determinism_and_rt60_monotonicity(self):
        ir_a, _ = sp_run.generate_rir([6.0, 5.0, 3.0], [3.0, 2.5, 1.5], [4.0, 4.0, 1.5],
                                      rt60=0.25, max_order=2, seed=17)
        ir_b, _ = sp_run.generate_rir([6.0, 5.0, 3.0], [3.0, 2.5, 1.5], [4.0, 4.0, 1.5],
                                      rt60=0.25, max_order=2, seed=17)
        np.testing.assert_allclose(ir_a, ir_b)
        ir_long, _ = sp_run.generate_rir([12.0, 10.0, 5.0], [6.0, 5.0, 1.5], [7.0, 7.0, 1.5],
                                         rt60=0.9, max_order=2, seed=17)
        self.assertGreater(sp_run.measure_ir_rt60(ir_long), sp_run.measure_ir_rt60(ir_a))

    def test_supplied_ir_and_gates(self):
        resolve = lambda p: self.tree / p
        d_sup, d_ir = [self.tree / name for name in ("sup", "ir")]
        d_sup.mkdir()
        d_ir.mkdir()
        sp_run.run({"room_size": [5.0, 4.0, 2.8], "rt60": 0.25, "max_order": 2, "seed": 14},
                   d_ir, resolve, None)
        rep_ir = json.loads((d_ir / "spatial.json").read_text(encoding="utf-8"))
        self.assertEqual(rep_ir["input_mode"], "ir_audition")
        self.assertEqual(rep_ir["reverb"]["measured_ir_rt60_s"], .3222)
        sp_run.run({"input": "dry.wav", "ir": "ir/ir.wav",
                    "wet": 0.5, "predelay_ms": 15.0, "seed": 12}, d_sup, resolve, None)
        rep_sup = json.loads((d_sup / "spatial.json").read_text(encoding="utf-8"))
        self.assertEqual(rep_sup["ir_source"], "supplied")
        pcm, rate = wavcheck.read_wav16(d_sup / "spatial.wav")
        self.assertEqual((rate, pcm.shape[1]), (48000, 2))

        # Full runner dispatch + acceptance gate enforcement.
        res = main.run({"goal": "spatialsound", "input": "dry.wav", "wet": 0.2, "rt60": 0.18, "max_order": 2, "seed": 15})
        run = Run(self.tree, res["manifest"], self.home)
        self.assertTrue(run.verified("asset").is_file())
        self.assertTrue((run.verified("asset").parent / "ir.wav").is_file())

        with self.assertRaisesRegex(RuntimeError, "mono_ratio"):
            main.run({"goal": "spatialsound", "input": "dry.wav", "wet": 0.2, "rt60": 0.18, "max_order": 2, "min_mono_ratio": 1.0, "source_pos": [5, 2, 1]})


if __name__ == "__main__":
    unittest.main()
