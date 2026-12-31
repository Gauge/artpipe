from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import random
from capabilities.ambience.run import layer_audio, schedule


class AmbienceTests(unittest.TestCase):
    def test_layers(self):
        import numpy as np
        samples = [np.ones((n, 1)) for n in (12, 21, 32)]
        layer = dict(clips=[0, 1, 2], interval_s=[.2, .4], pan=-1, envelope=[[0, 0], [2, 1]])
        for frames in (290, 505, 800):
            def take():
                return layer_audio(layer, samples, 100, frames, random.Random(42))
            mix, log = take()
            self.assertEqual(log, take()[1])
            self.assertEqual(mix.shape, (frames, 2))
            self.assertFalse(mix[:, 1].any())
            self.assertEqual(mix[0, 0], 0)
            events = log["events"]
            for a, b in zip(events, events[1:]):
                self.assertTrue(20 <= b["start"] - a["start"] <= 40)
                self.assertNotEqual(a["clip"], b["clip"])
            self.assertLessEqual(events[-1]["start"] + events[-1]["frames"], frames)

    def test_a_long_sound_does_not_end_the_layer_while_a_shorter_one_fits(self):
        layer = {"clips": [0, 1, 2], "interval_s": [1, 1]}
        for seed in range(20):
            events = list(schedule(layer, [9, 1, 1], 1, 20, random.Random(seed)))
            self.assertEqual(events[-1]["start"], 19, seed)
            self.assertTrue(all(e["start"] + e["frames"] <= 20 for e in events))

    def test_bed_repeats_loop_wrap_and_trailing_accents_do_not_click_or_chop(self):
        import numpy as np

        rate = 2000
        frames = 6 * rate
        t_bed = np.arange(int(2.5 * rate), dtype=np.float32) / rate
        # Continuous bed whose raw ends mismatch (+0.40 at start, -0.35 at end) like real field/noise cuts
        bed = (0.35 * np.cos(2.0 * np.pi * 17.3 * t_bed) + 0.05)[:, None].astype(np.float32)
        t_chime = np.arange(int(0.8 * rate), dtype=np.float32) / rate
        # Ringing chime that still carries amplitude at 0.8s (-14 dBFS), like samples_make melody tones
        chime = (0.45 * np.sin(2.0 * np.pi * 220.0 * t_chime) * np.exp(-t_chime / 0.55))[:, None].astype(np.float32)

        bed_out, _ = layer_audio({"clips": [0], "envelope": [[0, 0.9], [3.0, 0.6], [5.5, 0.85]]},
                                 [bed, chime], rate, frames, random.Random(7))
        acc_out, acc_info = layer_audio({"clips": [1], "interval_s": [0.9, 1.1], "envelope": [[0, 0.5], [5.5, 0.5]]},
                                        [bed, chime], rate, frames, random.Random(7))

        # 1) Bed must crossfade internal period joins AND wrap tail->head without a step click
        bed_steps = float(np.max(np.abs(np.diff(bed_out, axis=0))))
        bed_wrap = float(np.max(np.abs(bed_out[0] - bed_out[-1])))
        self.assertLess(bed_steps, 0.08)
        self.assertLess(bed_wrap, 0.05)

        # 2) Trailing scattered accents must not be chopped mid-ring at `frames`, and clip ends must not click
        self.assertGreaterEqual(len(acc_info["events"]), 3)
        self.assertLess(float(np.max(np.abs(acc_out[-1]))), 1e-3)
        acc_steps = float(np.max(np.abs(np.diff(acc_out, axis=0))))
        self.assertLess(acc_steps, 0.35)

    def test_default_highpass_and_quiet_bed_normalization(self):
        import json
        import tempfile
        import wave
        import numpy as np
        from capabilities.ambience import run as amb_run

        rate = 4000
        t = np.arange(2 * rate, dtype=np.float64) / rate
        # Quiet rumble+air bed (peak ~ 0.004) + normal chime (peak ~ 0.35)
        bed = 0.003 * np.sin(2.0 * np.pi * 30.0 * t) + 0.0015 * np.sin(2.0 * np.pi * 520.0 * t)
        chime = 0.35 * np.sin(2.0 * np.pi * 880.0 * t[: rate // 4]) * np.exp(-t[: rate // 4] * 12.0)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, arr in (("bed.wav", bed), ("chime.wav", chime)):
                pcm = np.rint(arr * 32767.0).astype("<i2")
                with wave.open(str(root / name), "wb") as wav:
                    wav.setparams((1, 2, rate, len(pcm), "NONE", ""))
                    wav.writeframes(pcm.tobytes())
            base_step = {
                "samples": ["bed.wav", "chime.wav"],
                "seconds": 3.0,
                "rate": rate,
                "seed": 11,
                "layers": [
                    {"clips": [0], "envelope": [[0, 0.3], [3.0, 0.3]]},
                    {"clips": [1], "interval_s": [1.5, 1.6], "envelope": [[0, 0.4], [3.0, 0.4]]},
                ],
            }
            hp_dir, raw_dir = root / "hp", root / "raw"
            hp_dir.mkdir()
            raw_dir.mkdir()
            amb_run.run(base_step, hp_dir, root.joinpath, None)
            amb_run.run({**base_step, "highpass_hz": 0}, raw_dir, root.joinpath, None)
            hp_events = json.loads((hp_dir / "events.json").read_text())
            self.assertEqual(hp_events["highpass_hz"], 80.0)
            # Row 20: quiet input clip raise is explicitly recorded in events.json; normal-level clip is not listed.
            self.assertEqual(len(hp_events["raised_samples"]), 1)
            raised = hp_events["raised_samples"][0]
            self.assertEqual((raised["index"], raised["sample"]), (0, "bed.wav"))
            self.assertGreater(raised["gain"], 100.0)
            self.assertGreater(raised["gain_db"], 40.0)
            self.assertLess(raised["source_peak_dbfs"], -40.0)
            self.assertIn("gain_db", hp_events)
            # A nearly silent clip is raised with its noise, so the caller is told; a merely quiet one is not.
            note, = amb_run.warnings(base_step, hp_dir)
            self.assertIn("samples[0] is nearly silent", note)
            hp_events["raised_samples"][0]["source_peak"] = 0.05
            (raw_dir / "events.json").write_text(json.dumps(hp_events))
            self.assertEqual(amb_run.warnings(base_step, raw_dir), [])
            with wave.open(str(hp_dir / "stems/0.wav"), "rb") as w_hp, wave.open(str(raw_dir / "stems/0.wav"), "rb") as w_raw:
                s_hp = np.frombuffer(w_hp.readframes(w_hp.getnframes()), dtype="<i2").reshape(-1, 2)[:, 0].astype(np.float64)
                s_raw = np.frombuffer(w_raw.readframes(w_raw.getnframes()), dtype="<i2").reshape(-1, 2)[:, 0].astype(np.float64)
            # Quiet bed stem is normalized into audible range rather than near-zero, and 30 Hz rumble is removed by default.
            self.assertGreater(float(np.sqrt(np.mean(s_hp ** 2))), 300.0)
            freqs = np.fft.rfftfreq(len(s_hp), 1.0 / rate)
            low = (freqs >= 20.0) & (freqs <= 45.0)
            self.assertLess(float(np.mean(np.abs(np.fft.rfft(s_hp))[low])),
                            float(np.mean(np.abs(np.fft.rfft(s_raw))[low])) * 0.3)

    def test_default_background_bed_loudness_and_stem_sum_preservation(self):
        import json
        import tempfile
        import wave
        import numpy as np
        import audioqa
        from capabilities.ambience import run as amb_run

        rate = 48000
        rng = np.random.default_rng(23)
        # Hot -3 dBFS broadband wind noise bed (~-13 LUFS raw)
        bed = (0.22 * rng.standard_normal(3 * rate)).clip(-0.7, 0.7)
        chime = 0.25 * np.sin(2.0 * np.pi * 660.0 * (np.arange(rate // 3) / rate))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, arr in (("bed.wav", bed), ("chime.wav", chime)):
                pcm = np.rint(arr * 32767.0).astype("<i2")
                with wave.open(str(root / name), "wb") as wav:
                    wav.setparams((1, 2, rate, len(pcm), "NONE", ""))
                    wav.writeframes(pcm.tobytes())
            step = {
                "samples": ["bed.wav", "chime.wav"],
                "seconds": 3.0,
                "rate": rate,
                "seed": 5,
                "layers": [
                    {"clips": [0]},
                    {"clips": [1], "interval_s": [1.2, 1.4], "envelope": [[0, 0.25], [3.0, 0.25]]},
                ],
            }
            bed_dir, unity_dir = root / "bed", root / "unity"
            bed_dir.mkdir()
            unity_dir.mkdir()
            amb_run.run(step, bed_dir, root.joinpath, None)
            amb_run.run({**step, "target_lufs": 0}, unity_dir, root.joinpath, None)

            def read_f64(p):
                with wave.open(str(p), "rb") as w:
                    return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").reshape(-1, 2).astype(np.float64) / 32768.0

            mix_bed = read_f64(bed_dir / "mix.wav")
            stems_sum = read_f64(bed_dir / "stems/0.wav") + read_f64(bed_dir / "stems/1.wav")
            mix_unity = read_f64(unity_dir / "mix.wav")
            lufs_bed = audioqa.measure_loudness(mix_bed, rate)["integrated_lufs"]
            lufs_unity = audioqa.measure_loudness(mix_unity, rate)["integrated_lufs"]
            self.assertEqual(json.loads((bed_dir / "events.json").read_text())["target_lufs"], -26.0)
            self.assertAlmostEqual(lufs_bed, -26.0, delta=1.2)
            self.assertGreater(lufs_unity, -18.0)
            self.assertLessEqual(float(np.max(np.abs(mix_bed - stems_sum))) * 32768.0, 2.0)


class AmbiencePlanTests(unittest.TestCase):
    def setUp(self):
        self.step = {"samples": ["bed.wav", "branch.wav", "tap.wav"], "seconds": .5, "rate": 64,
                     "layers": [{"clips": [0]}, {"clips": [1, 2], "interval_s": [1/64, .25], "pan": -1,
                                               "envelope": [[0, 0], [.125, 2], [.5, .25]]}]}

    def test_public_nested_contract_and_outputs(self):
        from capabilities.ambience import plan

        self.assertEqual(plan.NESTED, {"layers": [
            {"clips": ["int"], "interval_s?": "num[2]", "pan?": "num", "envelope?": ["num[2]"]},
        ]})
        self.assertIsNone(plan.validate(self.step))
        self.assertIsNone(plan.validate(self.step | {"seconds": 1/64, "layers": [{"clips": [0], "pan": 1}]}))
        self.assertIsNone(plan.validate(self.step | {"layers": [{"clips": [2], "interval_s": [1/64, 1/64]}]}))
        self.assertEqual(plan.outputs(self.step), {
            "stems/0.wav": {"type": "audio", "deliver": True}, "stems/1.wav": {"type": "audio", "deliver": True},
        })
        self.assertEqual(plan.outputs({"layers": []}), {})

    def test_rejects_empty_or_subframe_plans_and_invalid_sample_choices(self):
        from capabilities.ambience import plan

        cases = [
            ({"layers": []}, "use at least one layer and one sample frame"),
            ({"seconds": .5/64}, "use at least one layer and one sample frame"),
            ({"layers": ["bed"]}, "expected layer with clips and optional interval_s, pan, envelope"),
            ({"layers": [{"clips": [0], "extra": True}]}, "expected layer with clips and optional interval_s, pan, envelope"),
            ({"layers": [{"clips": [0, 1]}]}, "use a single clip for a looping bed"),
        ]
        cases += [({"layers": [{"clips": indices}]}, "clips needs a nonempty list of zero-based sample indices")
                  for indices in (None, [], [True], [3], [-1], [0.])]

        for changes, message in cases:
            with self.subTest(changes=changes), self.assertRaises(ValueError) as raised:
                plan.validate(self.step | changes)
            self.assertEqual(str(raised.exception), message)

    def test_exact_pan_interval_and_envelope_bounds(self):
        from capabilities.ambience import plan

        pans = [{"pan": value} for value in [-1.01, 1.01, True, float("nan")]]
        intervals = [{"interval_s": value} for value in [(1/64, .25), [1/64], [1/64, .25, .5],
                                       [0, .25], [1/128, .25], [.125, .0625], [1/64, float("inf")]]]
        malformed = [{"envelope": value} for value in [[], ((0, .1),), "silence"]]
        points = [{"envelope": value} for value in [[(0, .1)], [[0]], [[0, .1, 1]],
                                       [[-.1, 1]], [[.5001, 1]], [[0, -.01]], [[0, True]],
                                       [[.125, 2], [.125, 3]], [[.25, .1], [.125, 1]], [[.25, 1], [.4, float("inf")]]]]
        for extras, message in [
            (pans, "pan must be between -1 and 1"),
            (intervals, "interval_s expects increasing bounds of at least one frame"),
            (malformed, "expected gain envelope points"),
            (points, "use increasing [seconds, nonnegative gain] pairs"),
        ]:
            for extra in extras:
                with self.subTest(extra=extra), self.assertRaises(ValueError) as raised:
                    plan.validate(self.step | {"layers": [{"clips": [0], **extra}]})
                self.assertEqual(str(raised.exception), message)
