import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))


class IsolationTests(unittest.TestCase):
    def test_enhancement_uses_continuous_fft_windows_and_recurrent_state(self):
        import numpy as np
        from capabilities.isolate import run
        from scipy import signal

        class Session:
            seen = []

            def get_inputs(self):
                return [SimpleNamespace(name="mix"), SimpleNamespace(name="state", shape=(1,))]

            def run(self, names, feeds):
                self.seen.append((feeds["mix"].shape, feeds["state"].item()))
                return [feeds["mix"], feeds["state"] + 1]

        samples = np.linspace(-.3, .17, 769)
        session = Session()
        with patch.object(signal, "resample_poly", wraps=signal.resample_poly) as resample:
            np.testing.assert_allclose(run.enhance(session, samples, 16000), samples, rtol=0, atol=8e-8)
            self.assertEqual(resample.call_args.args[0].shape, samples.shape)
        self.assertEqual(session.seen, [((1, 257, 1, 2), state) for state in range(5)])
        self.assertAlmostEqual(run.sdr(np.array([1.0]), np.array([1.0])), 240)
        with self.assertRaisesRegex(ValueError, "^Need a non-silent clean voice reference$"):
            run.sdr(np.zeros(1), np.ones(1))

    def test_music_input_is_normalized_and_padding_stays_centered(self):
        import numpy as np
        from capabilities.isolate import run, plan

        class Session:
            def __init__(self):
                self.padding = []

            def run(self, names, feeds):
                values = feeds["mix"]
                self.padding.append((values.shape, np.flatnonzero(values[0, 0]).tolist(), float(values.max())))
                return [np.broadcast_to(values[:, None] / len(plan.MUSIC), (1, len(plan.MUSIC), *values.shape[1:]))]

        # An odd window deficit exposes which side gets the extra zero.
        samples = np.array([[-2e-9], [2e-9], [-2e-9]])
        short = Session()
        decoded = run.music(short, samples, 44100, window=8)
        shape, nonzero, amplitude = short.padding[0]
        self.assertEqual((shape, nonzero), ((1, 2, 8), [2, 3, 4]))
        self.assertAlmostEqual(amplitude, 4 / 15)
        np.testing.assert_allclose(sum(decoded.values()), samples, rtol=0, atol=5e-16)
        default = Session()
        run.music(default, samples, 44100)
        self.assertEqual(default.padding[0][0], (1, 2, 343980))

    def test_export_reports_exact_scaling_metadata_and_pair_similarity(self):
        import json
        import numpy as np
        from capabilities.isolate import run

        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            voice = np.array([[2.0, -2.0], [0.0, 0.0]])
            stems = {"voice": voice, "harmonic": voice / 2, "percussive": np.zeros_like(voice)}
            path = run.export(dest, stems, 24000, sum(stems.values()))
            text = (dest / "isolation.json").read_text(encoding="utf-8")
            self.assertTrue(text.startswith('{\n  "sample_rate": 24000,'))
            report = json.loads(text)
            self.assertEqual((report["frames"], report["channels"], report["mode"]), (2, 2, "speech"))
            self.assertEqual(report["gain"], 32766 / (2 * 32768))
            self.assertEqual(report["sum_residual_rms"], 0)
            self.assertAlmostEqual(report["cosine"]["harmonic_voice"], 1)
            self.assertIsNone(report["cosine"]["percussive_voice"])
            pcm, rate = run.read_wav16(path)
            self.assertEqual(rate, 24000)
            np.testing.assert_array_equal(pcm, [[32766, -32766], [0, 0]])
            run.export(dest, {"voice": voice / 4, "drums": voice / 4}, 24000, voice / 2)
            quieter = run.measure({}, path)
            self.assertEqual((quieter["gain"], quieter["mode"]), (1, "music"))
            with self.assertRaisesRegex(ValueError, "^Non-finite separation$"):
                run.export(dest, {"voice": voice, "percussive": np.full_like(voice, np.nan)}, 24000, voice)

    def test_speech_separation_preserves_tonal_and_transient_shape(self):
        import numpy as np
        from capabilities.isolate import run

        time = np.arange(4096)
        signal = .15 * np.sin(time * 2 * np.pi / 64)
        signal[2048] += .6
        voice = np.tile([[.05, .025]], (len(time), 1))
        mix = voice + np.stack((signal, signal / 2), axis=1)
        stems = run.separate(mix, voice)
        self.assertEqual(set(stems), {"voice", "harmonic", "percussive"})
        np.testing.assert_allclose(sum(stems.values()), mix, rtol=0, atol=1e-12)
        picks = [0, 2048, 2050, 2300, 4094]
        np.testing.assert_allclose(stems["harmonic"][picks, 0],
                                   [.0021951508, .0035130524, .0326912093, -.0562319766, -.0166889840],
                                   rtol=0, atol=1e-8)
        self.assertAlmostEqual(stems["percussive"][2048, 0], .5964869476)
        np.testing.assert_allclose(stems["harmonic"][:, 1], stems["harmonic"][:, 0] / 2, rtol=0, atol=1e-12)
        quiet = (mix - voice) * 1e-10
        tiny = run.separate(quiet, np.zeros_like(quiet))["harmonic"]
        np.testing.assert_allclose(tiny[picks, 0],
                                   [7.80932228e-16, 1.22948377e-15, 1.39900412e-14, -3.92776689e-14, -7.17799354e-15],
                                   rtol=2e-7, atol=1e-22)

    def test_run_selects_the_cpu_session_and_validates_reference_alignment(self):
        import numpy as np
        from capabilities.isolate import run, plan

        samples = np.array([[100], [200]], dtype=np.int16)
        options = SimpleNamespace()
        ort = SimpleNamespace(SessionOptions=lambda: options, InferenceSession=Mock(return_value=object()))
        with (patch.dict(sys.modules, {"onnxruntime": ort}),
              patch.dict("os.environ", {"OMP_NUM_THREADS": "", "ARTPIPE_EXTRA_MODELS": "", "ARTPIPE_DEV_ROOT": ""}),
              patch.object(run, "read_wav16", return_value=(samples, 16000)) as read,
              patch.object(run, "files", side_effect=lambda step, *names: [run._model_path(n) for n in names]),
              patch.object(run, "enhance", side_effect=lambda _, data, __: data / 2),
              patch.object(run, "separate", return_value={"voice": samples / 65536}),
              patch.object(run, "music", return_value=dict.fromkeys(plan.MUSIC, samples)),
              patch.object(run, "export", return_value=Path("voice.wav")) as export):
            self.assertEqual(run.run({"input": "mix.wav", "engine": "gtcrn", "reference": "clean.wav"}, Path("."), Path, None),
                             Path("voice.wav"))
            self.assertEqual(read.call_args.args, (Path("clean.wav"),))
            self.assertEqual(options.intra_op_num_threads, 1)
            ort.InferenceSession.assert_called_with(str(run.runtime_home / "models/gtcrn/gtcrn_simple.onnx"),
                                                    options, providers=["CPUExecutionProvider"])
            np.testing.assert_array_equal(export.call_args.args[-2], samples / 32768)
            names = [f"{stem}.wav" for stem in plan.MUSIC]
            self.assertEqual(run.run({"input": "mix.wav", "mode": "music", "engine": "htdemucs", "references": names}, Path("."), Path, None),
                             Path("voice.wav"))
            self.assertEqual(tuple(export.call_args.args[-2]), plan.MUSIC)
            self.assertEqual(options.intra_op_num_threads, 4)
            ort.InferenceSession.assert_called_with(str(run.runtime_home / "models/demucs/htdemucs.onnx"),
                                                    options, providers=["CPUExecutionProvider"])
            with tempfile.TemporaryDirectory() as extra_tmp:
                staged = Path(extra_tmp) / "demucs/htdemucs.onnx"
                staged.parent.mkdir(parents=True)
                staged.write_bytes(b"onnx")
                with (patch.object(run, "runtime_home", Path(extra_tmp) / "empty_home"),
                      patch.dict("os.environ", {"ARTPIPE_EXTRA_MODELS": extra_tmp, "OMP_NUM_THREADS": "2"})):
                    run.run({"input": "mix.wav", "mode": "music", "engine": "htdemucs"}, Path("."), Path, None)
                    self.assertEqual(options.intra_op_num_threads, 2)
                    ort.InferenceSession.assert_called_with(str(staged), options, providers=["CPUExecutionProvider"])
            with self.assertRaisesRegex(ValueError, "zip[(][)] argument"):
                run.run({"input": "mix.wav", "mode": "music", "engine": "htdemucs", "references": names[:-1]}, Path("."), Path, None)
            for wrong in ((samples, 8000), (samples[:1], 16000)):
                read.side_effect = [(samples, 16000), wrong]
                with self.subTest(shape=wrong[0].shape, rate=wrong[1]), self.assertRaisesRegex(
                    ValueError, "^Reference must match mix rate, channels and length$",
                ):
                    run.run({"input": "mix.wav", "engine": "gtcrn", "reference": "clean.wav"}, Path("."), Path, None)

    def test_reconstruction(self):
        import numpy as np
        from capabilities.isolate import run, plan

        scratch = ROOT / "data/artpipe/tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as base:
            for n, channels in ((7, 1), (513, 2), (3017, 1)):
                x = np.random.default_rng(n).uniform(-1, 1, (n, channels))
                stems = {"voice": -2*x, "harmonic": x, "percussive": 2*x}
                path = run.export(Path(base), stems, 24000, x)
                report = run.measure({}, path)
                self.assertLess(report["gain"], 1)
                self.assertGreater(run.sdr(x, .7*x), run.sdr(x, .1*x))
                self.assertLess(report["reconstruction_peak_error"] * report["gain"], 2/32768)
                for stem in stems:
                    pcm, rate = run.read_wav16(Path(base) / (stem + ".wav"))
                    self.assertEqual((pcm.shape, rate), (x.shape, 24000))
                    self.assertLess(abs(pcm.astype(float)).max(), 32767)
        with self.assertRaises(ValueError):
            plan.validate({"min_sdr_db": 0})

    def test_music_windows_and_reference_scores(self):
        import numpy as np
        from capabilities.isolate import run, plan

        class Session:
            def run(self, names, feeds):
                # Identity sum reveals padding, clock or overlap mistakes.
                return [np.repeat(feeds["mix"][:, None], 4, axis=1) / 4]

        for n, ch, hz in ((17, 1, 44100), (193, 2, 48000), (409, 2, 44100)):
            x = np.random.default_rng(n).normal(0, .05, (n, ch))
            stems = run.music(Session(), x, hz, window=64)
            self.assertEqual(tuple(stems), plan.MUSIC)
            self.assertEqual(sum(stems.values()).shape, x.shape)
            if hz == 44100:
                np.testing.assert_allclose(sum(stems.values()), x, atol=1e-7)

        class Boundary:
            count = 0

            def run(self, names, feeds):
                y = np.full((1, 4, 2, 64), self.count, dtype=np.float32)
                self.count += 1
                return [y]

        # With a heavily padded final window the second prediction should
        # enter gradually at the first real sample, not at full weight.
        source = np.ones((66, 1))
        source[::2] *= -1
        y = run.music(Boundary(), source, 44100, window=64)["bass"].ravel()
        self.assertAlmostEqual(y[48], 1/17)
        self.assertAlmostEqual(y[63], 16/17)
        self.assertAlmostEqual(y[64], 1)
        clean = {k: col[:, None] for k, col in zip(plan.MUSIC, np.eye(6) * .2)}
        clean["voice"] *= 0
        y = dict(clean, bass=clean["bass"] + .5*clean["drums"])
        y["bass"][4] = .03
        checks = run.compare(clean, y, sum(clean.values()))
        self.assertAlmostEqual(checks["stems"]["bass"]["bleed_db"], -6.020599913)
        self.assertAlmostEqual(checks["stems"]["bass"]["artifact_rms"], .03/np.sqrt(6))
        self.assertEqual(checks["stems"]["drums"]["lag_samples"], 0)
        self.assertIsNone(checks["stems"]["voice"]["sdr_db"])
        self.assertEqual(checks["sdr_db"], checks["stems"]["bass"]["sdr_db"])
        contaminated = dict(y, voice=.5 * clean["drums"])
        stats = run.compare(clean, contaminated, sum(clean.values()))["stems"]["voice"]
        self.assertAlmostEqual(stats["bleed_rms"], .1 / np.sqrt(6))
        self.assertIsNone(stats["bleed_db"])
        for bad in (dict(mode="music", reference="x"), dict(mode="speech", references=["a"]),
                    dict(mode="music", references=["x"]), dict(mode="music", min_sdr_db=1),
                    dict(mode="speech", engine="bsroformer"), dict(mode="speech", engine="htdemucs"),
                    dict(mode="music", engine="deepfilternet3"), dict(mode="music", engine="gtcrn")):
            with self.assertRaises(ValueError):
                plan.validate(bad)
        for good in (dict(mode="speech", engine="deepfilternet3"), dict(mode="music", engine="bsroformer")):
            plan.validate(good)

    def test_deepfilternet3_dsp_identity_and_engine_dispatch(self):
        import numpy as np
        from capabilities.isolate import deepfilternet3, run

        # Vorbis window satisfies Princen-Bradley so STFT -> ISTFT is identity.
        i = np.arange(deepfilternet3.FFT_SIZE, dtype=np.float64)
        s = np.sin(0.5 * np.pi * (i + 0.5) / deepfilternet3.HOP_SIZE)
        win = np.sin(0.5 * np.pi * s * s).astype(np.float32)
        erb_fb = np.zeros((deepfilternet3.FREQ_BINS, deepfilternet3.ERB_BANDS), dtype=np.float32)
        erb_inv = np.zeros((deepfilternet3.ERB_BANDS, deepfilternet3.FREQ_BINS), dtype=np.float32)
        erb_fb[:32, :32] = np.eye(32, dtype=np.float32)
        erb_inv[:32, :32] = np.eye(32, dtype=np.float32)

        sig = np.random.default_rng(7).normal(0, 0.2, 4800).astype(np.float32)
        spec = deepfilternet3.stft_analysis(np.pad(sig, (0, deepfilternet3.FFT_SIZE)), win)
        rec = deepfilternet3.istft_synthesis(spec, win)[deepfilternet3.HOP_SIZE:deepfilternet3.HOP_SIZE + len(sig)]
        np.testing.assert_allclose(rec, sig, atol=2e-6, rtol=0)

        class IdentityDFSession:
            def run(self, names, feeds):
                t = feeds["feat_erb"].shape[2]
                mask = np.ones((1, 1, t, deepfilternet3.ERB_BANDS), dtype=np.float32)
                coefs = np.zeros((1, deepfilternet3.DF_ORDER, t, deepfilternet3.DF_BINS, 2), dtype=np.float32)
                # Tap index 2 corresponds to lag 0 (current frame).
                coefs[0, 2, :, :, 0] = 1.0
                return [mask, coefs]

        # All-pass ERB mask (ones on bins >= 96) + unit tap-2 DF coefs reproduces input.
        erb_inv_all = np.ones((deepfilternet3.ERB_BANDS, deepfilternet3.FREQ_BINS), dtype=np.float32) / deepfilternet3.ERB_BANDS
        out = deepfilternet3.enhance_channel(IdentityDFSession(), sig, 48000, erb_fb, erb_inv_all, win)
        np.testing.assert_allclose(out, sig, atol=2e-6, rtol=0)

    def test_a_missing_model_stops_with_the_install_command_and_the_other_way(self):
        import numpy as np
        import ways
        from capabilities.isolate import run

        samples = np.array([[100], [200]], dtype=np.int16)
        with tempfile.TemporaryDirectory() as empty:
            for step, own, other in (({}, "deepfilternet3", "gtcrn"), ({"mode": "music"}, "bsroformer", "htdemucs")):
                with (self.subTest(own), patch.object(run, "read_wav16", return_value=(samples, 48000)),
                      patch.object(run, "runtime_home", Path(empty)),
                      patch.object(ways, "to_install", side_effect=lambda job, **_: f"install {job.get('engine')}"),
                      patch.dict("os.environ", {"ARTPIPE_EXTRA_MODELS": "", "ARTPIPE_DEV_ROOT": ""}),
                      self.assertRaises(ways.CannotRun) as stopped):
                    run.run({"input": "mix.wav", **step}, Path(empty), Path, None)
                text = str(stopped.exception)
                self.assertIn(own, text)
                self.assertIn(f"engine={other}", text)
                self.assertRegex(text, "is not installed.*install ")
                self.assertNotIn("engine=" + ("gtcrn" if step else "htdemucs"), text)

    def test_the_default_engine_reads_its_own_pinned_files(self):
        import main
        import ways
        from capabilities.isolate import plan

        locks = main.locks()
        for step, found in (({"mode": "speech"}, "deepfilternet3"), ({"mode": "music"}, "bsroformer")):
            self.assertEqual({row["group"] for row in plan.weights(step, locks)}, {found})
            self.assertEqual(ways.chosen({"kind": "isolate", "input": "x.wav", **step})["set"]["engine"], found)
            self.assertEqual({row["license"].lower() for row in plan.weights(step, locks)}, {"mit"})
        self.assertNotIn("torch", plan.needs({"mode": "speech"}).get("packages", ()))
        self.assertIn("torch", plan.needs({"mode": "music"})["packages"])

    def test_song_windows_join_without_a_step_or_a_lost_first_sample(self):
        import numpy as np
        try:
            import torch
        except ImportError:
            self.skipTest("torch is not installed")
        from capabilities.isolate import bsroformer

        def model(batch):       # each stem a quarter, so the parts add up to the mix
            return batch[:, None].expand(-1, 4, -1, -1) / 4

        sound = np.random.default_rng(3).normal(0, .2, (1037, 1))
        parts = bsroformer.separate_music(model, sound, 44100, chunk_size=200, overlap_size=100)
        self.assertEqual(tuple(parts), ("drums", "bass", "other", "voice"))
        np.testing.assert_allclose(sum(parts.values()), sound, rtol=0, atol=1e-6)
        with self.assertRaisesRegex(ValueError, "only silence"):
            bsroformer.separate_music(lambda b: torch.zeros(1, 4, 2, b.shape[-1]), sound, 44100)
