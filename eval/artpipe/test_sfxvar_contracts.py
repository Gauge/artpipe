"""Seeded SFX variation settings, FFmpeg filters and PCM receipts."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
import wave

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import sfxvar


class SfxVariationContracts(unittest.TestCase):
    def test_validation_includes_both_endpoints_and_preserves_scalar_ranges(self):
        options = sfxvar._parse({"input": "effect.wav"})
        self.assertEqual((options["eq_tilt_db"], options["gain_db"], options["no_repeat"]),
                         ((-3., 3.), (-1.5, 1.5), 2))
        edge = sfxvar._parse({"input": "effect.wav", "seed": 0, "count": 1, "pitch_cents": 1200.,
                             "peak_dbfs": -18., "transient_mix": .3})
        self.assertEqual((edge["seed"], edge["pitch_cents"], edge["transient_mix"]), (0, (-1200., 1200.), (0., .3)))
        self.assertEqual(sfxvar._parse({"count": 64, "peak_dbfs": -1.})["count"], 64)
        self.assertEqual(sfxvar.variation_files({"count": 1}), ["variations/var_01.wav"])
        self.assertEqual(sfxvar.variation_files({"count": 3}),
                         ["variations/var_01.wav", "variations/var_02.wav", "variations/var_03.wav"])
        for value in (False, 0, 65):
            with self.subTest(count=value), self.assertRaisesRegex(ValueError, r"^count must be an integer in 1\.\.64$"):
                sfxvar.variation_files({"count": value})
        with self.assertRaisesRegex(ValueError, "pitch_cents scalar"):
            sfxvar.validate({"pitch_cents": 1200.1})
        with self.assertRaisesRegex(ValueError, "^channels must be 'source', 1, or 2$"):
            sfxvar.validate({"channels": 3})
        with self.assertRaisesRegex(ValueError, r"^sfxvar requires input WAV path\(s\)$"):
            sfxvar.sfxvar({}, Path("."), Path, None)

    def test_stratified_sampling_avoids_permutation_only_below_the_epsilon(self):
        np.testing.assert_allclose(sfxvar._stratified(np.random.default_rng(7), 3, 2., 8.),
                                   [3.250190933, 5.794427602, 7.551371380], atol=1e-9)
        np.testing.assert_array_equal(sfxvar._stratified(np.random.default_rng(7), 3, 2., 2.), [2., 2., 2.])
        rng = Mock()
        rng.uniform.side_effect = [.1, .2]
        rng.permutation.return_value = [1, 0]
        self.assertEqual(sfxvar._stratified(rng, 2, 0., 1e-12), [.2, .1])
        rng.permutation.assert_called_once_with(2)

    def test_ffmpeg_filter_spec_preserves_tempo_endpoints_and_eq_thresholds(self):
        class SlowTempo(float):
            def __truediv__(tempo, divisor):
                self.assertEqual(divisor, .5)
                return super().__truediv__(divisor)

        self.assertEqual(sfxvar._atempo_chain(SlowTempo(.3)), ["atempo=0.5", "atempo=0.600000"])
        self.assertEqual(sfxvar._atempo_chain(.5), ["atempo=0.500000"])
        self.assertEqual(sfxvar._atempo_chain(4.), ["atempo=2.0", "atempo=2.000000"])
        source = Path("effect.wav")
        audio = np.array([.25, -.75, .125, -.5], dtype="<f4").tobytes()
        process = subprocess.CompletedProcess([], 0, stdout=audio, stderr=b"")
        with patch.object(sfxvar.subprocess, "run", return_value=process) as run:
            pcm = sfxvar._ffmpeg_transform(source, 16000, 12000, 2, pitch_cents=1200., stretch=1.,
                                            eq_tilt_db=2., mid_hz=1250., mid_db=.75)
        np.testing.assert_array_equal(pcm, [[.25, -.75], [.125, -.5]])
        self.assertEqual(pcm.dtype, np.float64)
        run.assert_called_once_with([
            "ffmpeg", "-nostdin", "-v", "error", "-threads", "1", "-i", str(source), "-af",
            "asetrate=32000,aresample=12000,atempo=0.500000,lowshelf=f=900:g=-1.0000:t=s:w=0.65,"
            "highshelf=f=1200:g=1.0000:t=s:w=0.65,equalizer=f=1250.00:t=q:w=1.4:g=0.7500",
            "-ar", "12000", "-ac", "2", "-f", "f32le", "pipe:1",
        ], capture_output=True)
        with patch.object(sfxvar.subprocess, "run", return_value=process) as run:
            sfxvar._ffmpeg_transform(source, 16000, 12000, 2, pitch_cents=0., stretch=1.,
                                     eq_tilt_db=.0001, mid_hz=1250., mid_db=.0001)
        self.assertEqual(run.call_args.args[0][9], "asetrate=16000,aresample=12000,atempo=1.000000")
        with patch.object(sfxvar.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, stdout=b"")), \
                self.assertRaisesRegex(RuntimeError, r"^ffmpeg produced empty audio for effect\.wav$"):
            sfxvar._ffmpeg_transform(source, 16000, 12000, 1, pitch_cents=0., stretch=1.,
                                     eq_tilt_db=0., mid_hz=1000., mid_db=0.)

    def test_transient_grain_and_dc_fade_have_known_samples(self):
        long = (np.sin(np.arange(400) / 10.) * .4)[:, None]
        stereo = sfxvar._extract_transient_grain(long, 8000, 12000, 2, np.random.default_rng(17))
        self.assertEqual(stereo.shape, (307, 2))
        np.testing.assert_allclose(stereo[[0, 1, 3, 7, -1]], [
            [.058392206, .054075624], [.058355157, .054041314], [.051706237, .047883908],
            [.004504382, .004171400], [.058392206, .054075624],
        ], rtol=0., atol=2e-9)
        short = sfxvar._extract_transient_grain(long[:25], 8000, 12000, 1, np.random.default_rng(17))
        self.assertEqual(short.shape, (42, 1))
        np.testing.assert_allclose(short[[0, 1, 3, 7, -1], 0],
                                   [-.755798852, -.767453676, -.713321631, -.038386876, -.755798852],
                                   rtol=0., atol=2e-9)
        source = (.4 + np.sin(np.arange(90) / 10.) * .25)[:, None]
        shaped = sfxvar._remove_dc_and_fade(source, 1600)
        self.assertAlmostEqual(float(shaped.mean()), 0., places=14)
        np.testing.assert_allclose(shaped[[0, 3, 9, 10, 25, 70, 85, 89], 0],
                                   [.01138969, .01772951, .15021374, .16492477,
                                    .10866088, .12304256, .03499154, .01138969], atol=1e-8)
        tiny = np.array([[0.], [1e-12], [1e-12], [0.]])
        grain = sfxvar._extract_transient_grain(tiny, 8000, 12000, 1, np.random.default_rng(17))
        self.assertEqual(grain.shape, (32, 1))
        np.testing.assert_allclose(grain[[0, 2, 4, 7], 0],
                                   [-.30671706, -.48002075, -.61629675, -.04518450], atol=1e-8)
        slow = (.5 * np.cos(2 * np.pi * np.arange(32000) / 32000))[:, None]
        shaped = sfxvar._remove_dc_and_fade(slow, 8000)
        np.testing.assert_allclose(shaped[[1000, 8000, 16000, 24000, 30000], 0],
                                   [9.4699824e-5, 1.02478321e-7, -9.6348139e-5, 1.02478321e-7, 8.92112295e-5],
                                   atol=1e-12)

    def test_variation_entry_writes_exact_weighted_receipt_and_pcm(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for stem, frames, rate in (("a", 165, 8000), ("b", 195, 11025)):
                signal = np.rint(np.sin(np.arange(frames) / 13) / 5 * 32767)[:, None]
                sfxvar._write_wav16(root / f"{stem}.wav", signal, rate)
            job = {"input": ["a.wav", "b.wav"], "count": 2, "seed": 7, "sample_rate": 12000,
                   "transient_mix": [.2, .2], "start_offset_ms": [80, 80], "pitch_cents": [123.45678] * 2,
                   "stretch": [1.092345] * 2, "weights": [1, 3], "gain_db": [.83456] * 2}
            with patch.object(sfxvar, "_ffmpeg_transform",
                              side_effect=lambda *args, **kwargs: (.2 + .3 * np.sin(np.arange(300) / 10.))[:, None]) as ff:
                output = sfxvar.sfxvar(job, root, root.joinpath, None)
            self.assertEqual(output, root / "variations.json")
            bank = json.loads(output.read_text())
            self.assertEqual(bank["sources"], [
                {"index": 0, "file": "a.wav", "sample_rate": 8000, "channels": 1, "frames": 165, "seconds": .020625},
                {"index": 1, "file": "b.wav", "sample_rate": 11025, "channels": 1, "frames": 195, "seconds": .017687},
            ])
            self.assertEqual(bank["playback"], {
                "mode": "weighted_random", "no_repeat": 1, "avoid_last_n": 1, "max_consecutive": 1,
                "pitch_cents_range": [123.457, 123.457], "stretch_range": [1.0923, 1.0923],
                "gain_db_range": [.835, .835],
            })
            self.assertEqual([call.args for call in ff.call_args_list],
                             [(root / "b.wav", 11025, 12000, 1), (root / "a.wav", 8000, 12000, 1)])
            rows = [
                (1, 4105104353944625864, 1., .25, 2.621, 3213.61, 1.189, -7.45, [-1128, -1598, 17383, 12834, 571]),
                (0, 4653636302916549518, 3., .75, -2.1, 2317.98, 1.407, -7.82, [-1256, -1736, 16851, 7064, 1802]),
            ]
            for index, (source, seed, weight, prob, tilt, mid, db, rms, samples) in enumerate(rows, 1):
                ident = f"var_{index:02d}"
                file = f"variations/{ident}.wav"
                self.assertEqual(bank["variations"][index - 1], {
                    "id": ident, "file": file, "source_index": source, "seed": seed, "weight": weight,
                    "probability": prob, "pitch_cents": 123.457, "stretch": 1.0923, "eq_tilt_db": tilt,
                    "mid_eq_hz": mid, "mid_eq_db": db, "transient_mix": .2, "start_offset_ms": 4.167,
                    "gain_db": .835, "frames": 250, "seconds": .020833, "peak_dbfs": -3.,
                    "rms_dbfs": rms, "wavcheck_ok": True,
                })
                with wave.open(str(root / file), "rb") as wav:
                    self.assertEqual((wav.getframerate(), wav.getnframes(), wav.getsampwidth()), (12000, 250, 2))
                    pcm = np.frombuffer(wav.readframes(250), dtype="<i2")
                np.testing.assert_array_equal(pcm[[0, 3, 25, 80, 140]], samples)

    def test_layered_variation_trims_and_bounds_the_onset_on_one_sample_clock(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mix = {"file": "layers/mix.wav", "frames": 85, "sample_rate": 12000}
            (root / "layers").mkdir()
            sfxvar._write_wav16(root / mix["file"], np.full((85, 1), 200), 12000)
            layers = [{"attack_sample": 0}, {"attack_sample": 3}]
            job = {"input": ["a.wav", "b.wav"], "count": 1, "sample_rate": 12000, "seed": 7, "layers": layers,
                   "transient_mix": [.212345, .212345], "start_offset_ms": [1., 1.]}
            make_rng = np.random.default_rng
            local_rngs = []

            def rng(seed):
                generator = Mock(wraps=make_rng(seed))
                local_rngs.append(generator)
                return generator

            with patch.object(sfxvar.transients, "render", return_value=mix) as render, \
                    patch.object(sfxvar, "_ffmpeg_transform", return_value=np.sin(np.arange(300) / 10.)[:, None]) as ff, \
                    patch.object(sfxvar, "_extract_transient_grain", return_value=np.full((10, 1), .05)), \
                    patch.object(np.random, "default_rng", side_effect=rng):
                data = json.loads(sfxvar.sfxvar(job, root, root.joinpath, None).read_text())
            render.assert_called_once_with([root / "a.wav", root / "b.wav"], layers, root, rate=12000)
            self.assertEqual(ff.call_args.args, (root / mix["file"], 12000, 12000, 1))
            self.assertEqual(data["layers"], mix)
            self.assertEqual(data["variations"][0]["frames"], 288)
            self.assertEqual(data["variations"][0]["start_offset_ms"], 1.)
            self.assertEqual(data["variations"][0]["transient_mix"], .2123)
            start, stop = local_rngs[1].uniform.call_args.args
            self.assertEqual(start, 0.)
            self.assertAlmostEqual(stop, 3.6)

    def test_render_errors_include_silent_nonfinite_and_analysis_warning(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sfxvar._write_wav16(root / "a.wav", np.zeros((64, 1)), 8000)
            job = {"input": "a.wav", "transient_mix": 0, "start_offset_ms": 0, "count": 1}
            for sample in (0., np.nan):
                with self.subTest(sample=sample), patch.object(sfxvar, "_ffmpeg_transform", return_value=np.full((64, 1), sample)), \
                        self.assertRaisesRegex(ValueError, "^variation 1 rendered silent or non-finite$"):
                    sfxvar.sfxvar(job, root, root.joinpath, None)
            with patch.object(sfxvar, "_ffmpeg_transform", return_value=np.sin(np.arange(80))[:, None]), \
                    patch.object(sfxvar.wavcheck, "analyze_pcm", return_value={"ok": False, "warnings": ["fixture warning"]}), \
                    self.assertRaisesRegex(ValueError, r"variation 1 failed wavcheck: \['fixture warning'\]"):
                sfxvar.sfxvar(job, root, root.joinpath, None)
