from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import registry
from capabilities.voicefx import plan
from capabilities.voicefx.run import process


class VoiceTests(unittest.TestCase):
    def test_cue_clock(self):
        import numpy as np
        for rate, channels in [(8000, 1), (48000, 2)]:
            x = np.zeros((rate // 5, channels))
            onset = rate // 20
            x[onset] = .4
            job = registry.normalize({"kind": "voicefx"})
            np.testing.assert_array_equal(process(x, rate, job), x)
            job.update(layers=[{"delay_ms": 10, "gain": .2}], ring_hz=60)
            out = process(x, rate, job)
            self.assertEqual(out.shape, x.shape)
            self.assertEqual(np.argmax(abs(out[:, 0])), onset)
            self.assertTrue(out[onset + rate // 100].any())


class VoiceEffectsPlanTests(unittest.TestCase):
    def test_filter_boundaries_and_overlay_layer_fields(self):
        step = {"highpass_hz": 100, "lowpass_hz": 0, "layers": []}
        self.assertIsNone(plan.validate(step))
        self.assertIsNone(plan.validate(step | {"lowpass_hz": 100.5, "layers": [
            {"gain": .25, "delay_ms": 0, "ring_hz": 0},
            {"gain": -.2, "delay_ms": .25, "ring_hz": .25},
            {"gain": 0, "delay_ms": 3},
        ]}))
        for cutoff in [100, 73]:
            with self.assertRaisesRegex(ValueError, "^lowpass_hz must exceed highpass_hz$"):
                plan.validate(step | {"lowpass_hz": cutoff})
        for item in [False, {}, {"gain": 1}, {"gain": False, "delay_ms": 0},
                     {"gain": .2, "delay_ms": -.01}, {"gain": .2, "delay_ms": 0, "ring_hz": -.01},
                     {"gain": .2, "delay_ms": float("nan")}, {"gain": .2, "delay_ms": 0, "unlisted": True}]:
            with self.subTest(item=item), self.assertRaisesRegex(ValueError, "^layer needs gain, nonnegative delay_ms and optional ring_hz$"):
                plan.validate(step | {"layers": [item]})

    def test_outputs_are_advertised_only_for_requested_cue_sources(self):
        self.assertEqual(plan.outputs({}), {})
        self.assertEqual(plan.outputs({"mouth": "mouth.json"}), {"mouth.json": {"type": "mouthcues", "deliver": True}})
        self.assertEqual(plan.outputs({"cues": "subtitles.json"}), {"cues.json": {"type": "cues", "deliver": True}})
        self.assertEqual(plan.outputs({"mouth": "one.json", "cues": "two.json"}), {
            "mouth.json": {"type": "mouthcues", "deliver": True}, "cues.json": {"type": "cues", "deliver": True},
        })


class VoiceExecutionContractTests(unittest.TestCase):
    def test_fully_dry_mix_keeps_quiet_samples_and_reports_silence(self):
        import json
        import wave
        from capabilities.voicefx import run

        for channels in (1, 2):
            for level in (100, 0):
                with self.subTest(channels=channels, level=level):
                    pcm = level.to_bytes(2, "little") * channels
                    with wave.open(str(self.root / "input.wav"), "wb") as wav:
                        wav.setparams((channels, 2, 8000, 0, "NONE", ""))
                        wav.writeframes(pcm)
                    result = run.run(dict(self.step, wet=0, drive=2), self.root, self.root.joinpath, None)
                    with wave.open(str(result)) as wav:
                        self.assertEqual(wav.readframes(1), pcm)
                    report = json.loads((self.root / "effects.json").read_text())
                    self.assertEqual(report.get("silent", False), level == 0)

    def setUp(self):
        import tempfile

        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.step = registry.normalize({"kind": "voicefx", "input": "input.wav"})

    def test_processing_exact_drive_ring_and_layer_timing(self):
        import numpy as np

        dry = np.array([[.25, -.25], [.5, .75], [-.25, .125], [0., -.5]])
        shaped = np.tanh(2 * dry) / np.tanh(2)
        expected = .25 * dry + .75 * shaped * np.array([[1], [0], [-1], [0]])
        expected[1:] += .5 * dry[:3] * np.array([[1], [0], [-1]])
        settings = dict(self.step, drive=2, wet=.75, ring_hz=250,
                        layers=[dict(gain=.5, delay_ms=1, ring_hz=250)])
        np.testing.assert_allclose(process(dry, 1000, settings), expected, atol=1e-12)
        expected = dry.copy()
        expected[3] += .5 * dry[0]
        unmodulated = dict(self.step, layers=[dict(delay_ms=2.502, gain=.5)])
        np.testing.assert_array_equal(process(dry, 1000, unmodulated), expected)
        expected = dry.copy()
        expected[1:] += .5 * dry[:3]
        np.testing.assert_array_equal(
            process(dry, 1000, dict(self.step, layers=[dict(delay_ms=1, gain=.5)])), expected,
        )
        phases = np.array([1., -.8090169943749475, .30901699437494745, .30901699437494745])
        np.testing.assert_allclose(
            process(dry, 1000, dict(self.step, ring_hz=400)), dry * phases[:, None], atol=1e-12,
        )
        for settings in (dict(ring_hz=500), dict(layers=[dict(gain=.5, delay_ms=0, ring_hz=500)])):
            with self.subTest(settings=settings):
                with self.assertRaisesRegex(ValueError, "^ring_hz must be below Nyquist$"):
                    process(dry, 1000, dict(self.step, **settings))
        with self.assertRaisesRegex(ValueError, "^layer starts outside take$"):
            process(dry, 1000, dict(self.step, layers=[dict(gain=.5, delay_ms=4)]))

    def test_filter_order_axes_and_padding_at_both_limits(self):
        import numpy as np
        from scipy.signal import butter, sosfiltfilt

        settings = dict(self.step, highpass_hz=80, lowpass_hz=280)
        highpass = butter(2, 80, fs=1000, btype="highpass", output="sos")
        lowpass = butter(2, 280, fs=1000, btype="lowpass", output="sos")
        for count, pad_length in [(5, 4), (17, 9)]:
            with self.subTest(frames=count):
                x = np.arange(count)
                dry = np.stack((np.sin(.7 * x), np.cos(1.2 * x)), axis=1)
                expected = sosfiltfilt(highpass, dry, axis=0, padlen=pad_length)
                expected = sosfiltfilt(lowpass, expected, axis=0, padlen=pad_length)
                np.testing.assert_allclose(process(dry, 1000, settings), expected, atol=1e-12)

    def write_pcm(self):
        import wave
        import numpy as np

        pcm = np.array([[16384, -8192], [-1024, 3072], [0, 1], [127, -128]], dtype="<i2")
        with wave.open(str(self.root / "input.wav"), "wb") as wav:
            wav.setparams((2, 2, 1000, 0, "NONE", ""))
            wav.writeframes(pcm.tobytes())
        return pcm

    def write_json(self, key, data):
        import json

        filename = key + "-input.json"
        (self.root / filename).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        return filename

    def test_windows_cues_and_mouth_are_delivered_without_bom(self):
        from capabilities.voicefx import run

        self.write_pcm()
        dest = self.root / "out"
        dest.mkdir()
        cues = '[\r\n{"start":0,"end":0.001,"text":"café"}]'
        for key, data in (("cues", cues), ("mouth", '{"metadata":{"duration":0.004},"mouthCues":' + cues + '}')):
            raw = data.encode("utf-8-sig")
            path = self.root / (key + ".json")
            path.write_bytes(raw)
            run.run(dict(self.step, **{key: path.name}), dest, self.root.joinpath, None)
            self.assertEqual((dest / path.name).read_bytes(), raw[3:])
            self.assertEqual(path.read_bytes(), raw)

    def test_run_copies_cues_and_keeps_pcm_clock(self):
        import json
        import wave
        import numpy as np
        from unittest.mock import patch
        from capabilities.voicefx import run

        pcm = self.write_pcm()
        mouth = self.write_json("mouth", {
            "metadata": {"duration": .004 + .010001},
            "mouthCues": [{"start": 0, "end": .002, "value": "A"}],
        })
        cues = self.write_json("cues", [{"start": .004, "end": .014, "text": "café"}])
        step = dict(self.step, mouth=mouth, cues=cues, layers=[dict(gain=.5, delay_ms=1)])
        dest = self.root / "output"
        dest.mkdir()
        with patch.object(run, "process", wraps=run.process) as process_pcm:
            out = run.run(step, dest, self.root.joinpath, None)
            np.testing.assert_array_equal(process_pcm.call_args.args[0], pcm.astype(float) / 32768)
            self.assertEqual(process_pcm.call_args.args[1:], (1000, step))
        self.assertEqual(out, dest / "voice.wav")
        for filename, original in [("dry.wav", "input.wav"), ("mouth.json", mouth), ("cues.json", cues)]:
            self.assertEqual((dest / filename).read_bytes(), (self.root / original).read_bytes())
        self.assertEqual(json.loads((dest / "effects.json").read_text()), {
            "sample_rate": 1000, "frames": 4, "gain": 1, "cue_offset_samples": 0,
        })
        wet, rate = run.read_wav16(out)
        self.assertEqual(rate, 1000)
        self.assertEqual(wet.tolist(), [[16384, -8192], [7168, -1024], [-512, 1537], [127, -128]])
        self.assertEqual(run.measure(step, out), {"sync": True})
        with wave.open(str(out), "wb") as wav:
            wav.setparams((2, 2, 1000, 0, "NONE", ""))
            wav.writeframes(pcm[:1].tobytes())
        self.assertEqual(run.measure(step, out), {"sync": False})

    def test_run_validates_timed_sidecars_and_allows_absence(self):
        from capabilities.voicefx import run

        self.write_pcm()
        dest = self.root / "output"
        dest.mkdir()
        self.assertEqual(run.run(self.step, dest, self.root.joinpath, None), dest / "voice.wav")
        self.assertFalse((dest / "mouth.json").exists())
        self.assertFalse((dest / "cues.json").exists())
        cases = [
            ("mouth", {"metadata": {"duration": .01401}, "mouthCues": [{"start": 0, "end": .001}]},
             "mouth duration differs from dry take"),
            ("cues", [], "expected nonempty timed cues"),
            ("cues", {"start": 0, "end": .001}, "expected nonempty timed cues"),
            ("cues", [{"start": -.001, "end": .001}], "cue start must be nonnegative"),
            ("cues", [{"start": .005, "end": .006}], "cue exceeds take"),
            ("cues", [{"start": .003, "end": .002}], "cue exceeds take"),
            ("cues", [{"start": 0, "end": .01401}], "cue exceeds take"),
        ]
        for key, data, error in cases:
            with self.subTest(key=key, data=data):
                step = dict(self.step, **{key: self.write_json(key, data)})
                with self.assertRaisesRegex(ValueError, f"^{error}$"):
                    run.run(step, dest, self.root.joinpath, None)

    def test_run_normalizes_ultra_quiet_input_before_drive_saturation(self):
        import json
        import wave
        import numpy as np
        from capabilities.voicefx import run

        t = np.arange(400, dtype=np.float32) / 8000.0
        quiet_pcm = np.rint(260.0 * np.sin(2.0 * np.pi * 320.0 * t)).astype("<i2")[:, None]
        quiet_wav = self.root / "quiet.wav"
        with wave.open(str(quiet_wav), "wb") as wf:
            wf.setparams((1, 2, 8000, 0, "NONE", ""))
            wf.writeframes(quiet_pcm.tobytes())
        dest = self.root / "quiet_out"
        dest.mkdir()
        out = run.run(dict(self.step, input="quiet.wav", drive=3.8, wet=1.0), dest, self.root.joinpath, None)
        wet_pcm, _ = run.read_wav16(out)
        self.assertGreater(float(np.abs(wet_pcm).max()) / 32768.0, 0.25)
        rep = json.loads((dest / "effects.json").read_text())
        self.assertGreater(rep["input_gain"], 10.0)
