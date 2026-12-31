"""Offline checks of synchronized edits, delivery metadata and speech boundaries."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import audioloop
import audiopack
import audioqa
import main
import speech_fit
import transients
import wavcheck
from capabilities.lipsync.run import close_tail


class DeliveryTests(unittest.TestCase):
    def setUp(self):
        scratch = ROOT / "data/artpipe/tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        directory = tempfile.TemporaryDirectory(dir=scratch)
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.rate = 16000
        self.pcm = np.rint(4000 * np.sin(np.arange(self.rate)[:, None] * .12)).astype("<i2")
        self.source = self.save("take.wav", self.pcm)

    def save(self, name, pcm):
        path = self.root / name
        audioloop.write_pcm(path, pcm, self.rate, 16)
        return str(path)

    def test_shared_seam_and_sum(self):
        job = dict(input=self.source, split=True, start_sample=3200, seconds=.5, crossfade_ms=0,
                   stems=[self.save("a.wav", self.pcm//2), self.save("b.wav", self.pcm-self.pcm//2)])
        audioloop.audioloop(job, self.root, Path, None)
        parts = json.loads((self.root / "audio.json").read_text())["parts"]
        self.assertEqual(parts["frames"], [3200, 8000, 4800])
        self.assertEqual(parts["reconstruction_peak_error"], 0)
        rendered = np.concatenate([wavcheck.read_wav16(self.root / f)[0] for f in parts["files"][:3]])
        np.testing.assert_array_equal(rendered, self.pcm)

    def test_layers_preserve_preroll_and_report_cancellation(self):
        shifted = np.pad(-self.pcm//2, ((12, 0), (0, 0)))
        paths = [self.source, self.save("shift.wav", shifted)]
        mix = transients.render(paths, [{"attack_sample": 1}, {}], self.root)
        self.assertEqual(mix["onset_spread_samples"], 0)
        self.assertEqual(mix["frames"], len(shifted))
        self.assertTrue(mix["cancellation"])
        with self.assertRaises(ValueError):
            transients.validate([{}, {"gain_db": True}], 2)

    def test_layer_option_boundaries_and_deliverables(self):
        low = {"attack_sample": 0, "offset_ms": -10000, "gain_db": -120, "pitch_cents": -2400,
               "fade_in_ms": 0, "fade_out_ms": 0}
        high = {"attack_sample": 2**32, "offset_ms": 10000, "gain_db": 24, "pitch_cents": 2400,
                "fade_in_ms": 10000, "fade_out_ms": 10000}
        transients.validate([low, high], 2)
        transients.validate([{}, {}], 2)
        self.assertEqual(transients.files([low, high]), ["layers/mix.wav", "layers/0.wav", "layers/1.wav"])
        self.assertEqual(transients.files(None), [])
        for layers, count in (([{}], 1), ([{}, {}], 3), ({"0": {}}, 1)):
            with self.subTest(layers=layers), self.assertRaisesRegex(ValueError, "one layers object per input"):
                transients.validate(layers, count)
        for layer in (0, {"pan": .8}):
            with self.subTest(layer=layer), self.assertRaisesRegex(ValueError, "layer options are"):
                transients.validate([layer, {}], 2)
        for name, invalid in (("attack_sample", 2**32+1), ("offset_ms", -10001), ("offset_ms", 10001),
                              ("gain_db", -121), ("pitch_cents", -2401), ("pitch_cents", 2401),
                              ("fade_in_ms", 10001), ("fade_out_ms", -1)):
            with self.subTest(name=name, invalid=invalid), self.assertRaisesRegex(ValueError, f"invalid layer {name}"):
                transients.validate([{name: invalid}, {}], 2)
        with self.assertRaisesRegex(ValueError, "attack_sample must be an integer"):
            transients.validate([{"attack_sample": .5}, {}], 2)

    def test_pitch_conversion_keeps_exact_sample_clock_stereo_fades_and_mix(self):
        a, b = self.root / "transient.wav", self.root / "body.wav"
        first = np.zeros((136, 1), dtype="<i2")
        first[1, 0] = 20
        first[[3, 34, 44, 56, 124], 0] = [1000, 10000, 4000, -5000, 2500]
        second = np.zeros((70, 2), dtype="<i2")
        second[[24, 25, 40, 47, 66], :] = [(7500, -6000), (50, 60), (4000, -1300), (1700, 3300), (32767, 33)]
        audioloop.write_pcm(a, first, 8000, 16)
        audioloop.write_pcm(b, second, 4000, 16)
        converted = np.zeros((114, 2), dtype="<f4")
        converted[[8, 38, 42, 70, 100], :] = [(.1, -.05), (.4, .2), (.25, .17), (-.37, .12), (.27, .36)]
        layers = [{"fade_in_ms": 4.314, "gain_db": -6.}, {"attack_sample": 25, "pitch_cents": 587.5,
                                                          "offset_ms": -2.314, "fade_out_ms": 3.314, "gain_db": 2.3}]
        with patch.object(transients.subprocess, "run", return_value=Mock(stdout=converted.tobytes())) as ffmpeg:
            mix = transients.render([a, b], layers, self.root, rate=8000, ceiling=-8.)
        ffmpeg.assert_called_once_with(["ffmpeg", "-nostdin", "-v", "error", "-i", str(b),
                                       "-af", "asetrate=5616,aresample=8000", "-f", "f32le", "-"],
                                      capture_output=True, check=True)
        self.assertEqual((mix["file"], mix["frames"], mix["sample_rate"], mix["channels"], mix["onset_spread_samples"]),
                         ("layers/mix.wav", 188, 8000, 2, 19))
        self.assertAlmostEqual(mix["common_gain"], .7637302669, places=9)
        self.assertAlmostEqual(mix["summed_peak"], .5212667191, places=9)
        self.assertFalse(mix["cancellation"])
        self.assertTrue(mix["tail_clipped"])
        self.assertEqual(mix["tracks"], [
            {"file": "layers/0.wav", "source_attack": 3, "estimated": True, "start": 52, "attack": 55, "frames": 136,
             "source_rate": 8000, "tail_clipped": False, "end_level": 0., "settings": layers[0]},
            {"file": "layers/1.wav", "source_attack": 25, "estimated": False, "start": 0, "attack": 36, "frames": 114,
             "source_rate": 4000, "tail_clipped": True, "end_level": 0., "settings": layers[1]},
        ])
        pcm, _ = wavcheck.read_wav16(self.root / mix["file"])
        a_pcm, _ = wavcheck.read_wav16(self.root / "layers/0.wav")
        b_pcm, _ = wavcheck.read_wav16(self.root / "layers/1.wav")
        np.testing.assert_array_equal(pcm, a_pcm + b_pcm)
        np.testing.assert_array_equal(pcm[[8, 38, 42, 55, 70, 86, 96, 100, 108, 176]], [
            [3261, -1631], [13045, 6523], [8153, 5544], [34, 34], [-12067, 3914], [3828, 3828],
            [1531, 1531], [4403, 5870], [-1914, -1914], [957, 957],
        ])

    def test_cancellation_at_half_energy_and_shared_gain_limit(self):
        first = np.zeros((160, 1), dtype="<i2")
        second = first.copy()
        first[[0, 1], 0] = [24001, 24001]
        second[[0, 2], 0] = [-24001, 24001]
        paths = [self.save("first.wav", first), self.save("second.wav", second)]
        layers = [{"attack_sample": 0}, {"attack_sample": 0}]
        out = transients.render(paths, layers, self.root)
        self.assertEqual(out["interference_db"], -3.010)
        self.assertFalse(out["cancellation"])
        self.assertEqual(out["common_gain"], 1.)
        actual, _ = wavcheck.read_wav16(self.root / out["file"])
        np.testing.assert_array_equal(actual, first + second)

        dest = self.root / "loud"
        dest.mkdir()
        first[0, 0] = 32767
        loud = self.save("loud.wav", first)
        out = transients.render([loud, loud], layers, dest)
        self.assertTrue(out["tail_clipped"])
        pcm, _ = wavcheck.read_wav16(dest / out["file"])
        self.assertEqual(pcm[0, 0], 32765)
        self.assertAlmostEqual(out["interference_db"], 3.010, places=3)

    def test_resampled_attack_is_clamped_to_last_frame_and_tail_uses_final_level(self):
        signal = np.full((32, 1), 2000, dtype="<i2")
        path = self.root / "short.wav"
        audioloop.write_pcm(path, signal, 8000, 16)
        converted = np.full((16, 1), .125, dtype="<f4")
        converted[-1, 0] = .25
        with patch.object(transients.subprocess, "run", return_value=Mock(stdout=converted.tobytes())):
            mix = transients.render([path, path], [{"attack_sample": 0}, {"attack_sample": 31, "pitch_cents": 1200}], self.root)
        layer = mix["tracks"][1]
        self.assertEqual((layer["start"], layer["attack"], layer["frames"], layer["end_level"]), (0, 15, 16, .25))

        folder = self.root / "low-rate"
        folder.mkdir()
        path = folder / "clip.wav"
        signal[-2, 0] = 32767
        audioloop.write_pcm(path, signal, 80, 16)
        mix = transients.render([path, path], [{}, {}], folder)
        self.assertFalse(mix["tail_clipped"])

    def test_layer_render_rejects_silent_invalid_and_empty_components(self):
        mono = np.zeros((32, 1), dtype="<i2")
        mono[3, 0] = 2000
        valid = self.save("passed.wav", mono)
        silent = self.save("silent.wav", np.zeros_like(mono))
        inverse = self.save("inverse.wav", -mono)
        for i, (other, layers, message) in enumerate((
            (silent, [{}, {}], "silent component 1"), (valid, [{}, {"attack_sample": 32}], "attack_sample outside component 1"),
            (inverse, [{}, {}], "silent mix, check layer envelopes and polarity"),
        )):
            with self.subTest(i=i):
                folder = self.root / str(i)
                folder.mkdir()
                with self.assertRaisesRegex(ValueError, message):
                    transients.render([valid, other], layers, folder)
        folder = self.root / "empty"
        folder.mkdir()
        with (patch.object(transients.subprocess, "run", return_value=Mock(stdout=b"")),
              self.assertRaisesRegex(ValueError, "layer too short to resample")):
            transients.render([valid, valid], [{}, {"pitch_cents": 12}], folder)

    def test_anchor_and_bounds(self):
        step = {"fit": {"seconds": 1.3, "max_seconds": 1.2, "leading_ms": 100, "trailing_ms": 100,
                        "anchors": [{"word": 1, "at": .6, "source": .5}]}}
        speech_fit.validate(step)
        tokens = [dict(text="one", start=0, end=.4), dict(text="two", start=.4, end=1)]
        output = self.root / "fit.wav"
        result = speech_fit.render(step, Path, self.pcm, self.rate, tokens, output)
        self.assertEqual(result["duration_residual_ms"], -100)
        self.assertEqual(tokens[1]["start"], .6)
        pcm, rate = wavcheck.read_wav16(output)
        np.testing.assert_array_equal(pcm, np.pad(self.pcm, ((1600,1600),(0,0))))
        with self.assertRaises(ValueError):
            speech_fit.validate({"fit": {"anchors": [{"word": 1, "at": -1}]}})

    def test_float_origin_and_decoded_loop(self):
        origin = 2**32 + 123
        path = audiopack.audiopack(dict(input=self.source, time_reference=origin, bits="float32",
                                      loop_samples=[800, 8000], formats=["wav", "flac"]), self.root, Path, None)
        result = json.loads(path.read_text())
        self.assertEqual(result["master"]["timing"]["time_reference"], origin)
        self.assertEqual(result["qa"], wavcheck.inspect_wav(self.root / "master.wav"))
        self.assertEqual(result["encoded"]["flac"]["timing"]["frame_delta"], 0)
        self.assertEqual(result["encoded"]["flac"]["loop_samples"], [2400, 24000])
        wrong = audioqa._params(dict(expected_frames=48001, expected_time_reference=origin-1))
        report = audioqa.inspect_audio(self.root / "master.wav", wrong)
        self.assertFalse(report["ok"])
        self.assertEqual(report["technical"]["timing"]["frame_delta"], -1)
        self.assertTrue(any("time_reference" in w for w in report["warnings"]))

    def test_peak_limited_correction_keeps_timing(self):
        path = self.root / "limited.wav"
        levels = [dict(integrated_lufs=-17.5, true_peak_dbtp=-1.5),
                  dict(integrated_lufs=-16, true_peak_dbtp=-1.7)]

        def encode(src, flag, chain, *args):
            audioloop.write_pcm(path, self.pcm, self.rate, 16)

        with patch.object(wavcheck, "levels", side_effect=levels), patch.object(
                wavcheck, "ffmpeg", side_effect=encode) as encoder:
            report = audiopack._encode(self.source, path, "anull", [], None, self.rate,
                                       -16, -1.5, len(self.pcm))
        self.assertEqual(encoder.call_count, 2)
        self.assertIn("latency=true", encoder.call_args.args[2])
        self.assertEqual(report["integrated_lufs"], -16)
        self.assertEqual(report["timing"]["frame_delta"], 0)

    def test_low_noise_does_not_reopen_mouth(self):
        self.pcm[self.rate//2:] //= 25
        data = dict(metadata=dict(duration=1), mouthCues=[dict(start=0, end=.55, value="D"),
                    dict(start=.55, end=.75, value="X"), dict(start=.75, end=1., value="A")])
        close_tail(data, self.pcm, self.rate)
        self.assertEqual(data["mouthCues"][-1], dict(start=.55, end=1., value="X"))

    def test_typed_delivery_chains(self):
        main.plan({"steps": [
            dict(kind="voice", id="reader", text="One two", fit=dict(seconds=2)),
            dict(kind="transcriptalign", id="words", input="@reader", cues="@reader/cues.json",
                 engine="energy", reference="@reader/original.wav"),
            dict(kind="audiopack", id="pack", input="@words/fitted.wav", formats=["aac", "mp3"]),
            dict(kind="audioqa", id="check", input="@pack/master.m4a", expected_frames=96000)]})


class SpeechFitContractTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.output = self.root / "fitted.wav"

    def test_fit_validation_accepts_exact_bounds_and_rejects_invalid_options(self):
        speech_fit.validate({"fit": {"seconds": 1., "min_seconds": 1., "max_seconds": 1.,
                                     "leading_ms": 0, "trailing_ms": 0, "anchors": [
                                         {"word": 0, "at": 0, "source": 0}, {"word": 1, "at": .5, "source": .25},
                                     ]}})
        for fit, message in [
            ({"unexpected": 1}, "unknown speech fit option"),
            ({"seconds": 0}, "invalid fit.seconds"),
            ({"leading_ms": -.01}, "invalid fit.leading_ms"),
            ({"trailing_ms": True}, "invalid fit.trailing_ms"),
            ({"trailing_ms": float("inf")}, "invalid fit.trailing_ms"),
            ({"min_seconds": 2, "max_seconds": 1}, "inverted speech duration bounds"),
            ({"anchors": {"word": 1}}, "anchors must be a list"),
        ]:
            with self.subTest(fit=fit), self.assertRaisesRegex(ValueError, message):
                speech_fit.validate({"fit": fit})
        with self.assertRaisesRegex(ValueError, "choose reference or fit.seconds"):
            speech_fit.validate({"reference": "fixture.wav", "fit": {"seconds": 1.}})
        error = "use increasing zero-based word anchors with at and optional source seconds"
        one = {"word": 0, "at": .25, "source": .2}
        for anchors in ([one, dict(one, at=.5)], [one, dict(one, word=1)], [dict(one, word=-1)],
                        [dict(one, at=float("inf"))], [dict(one, source="0")], [dict(one, source=-.01)],
                        [dict(one, source=float("inf"))], [dict(one, at=-.5)], [dict(one, other=1)]):
            with self.subTest(anchors=anchors), self.assertRaisesRegex(ValueError, error):
                speech_fit.validate({"fit": {"anchors": anchors}})

    def test_stretch_subprocess_keeps_stereo_channels_and_bounded_tempo(self):
        source = np.array([[.5, -.5], [.25, -.25]], dtype=np.float64)
        short = np.array([[.125, -.125], [.25, -.25], [.5, -.5]], dtype="<f4")
        expected = ["ffmpeg", "-v", "error", "-nostdin", "-f", "f32le", "-ar", "8000", "-ac", "2",
                    "-i", "-", "-af", "atempo=0.5", "-f", "f32le", "-"]
        with patch.object(speech_fit.subprocess, "run", return_value=Mock(stdout=short.tobytes())) as command:
            result, excess = speech_fit._stretch(source, 8000, 4)
            command.assert_called_once_with(expected, input=source.astype("<f4").tobytes(), capture_output=True, check=True)
            np.testing.assert_array_equal(result, np.pad(short, ((0, 1), (0, 0))))
            self.assertEqual(excess, -1)

            shortened, excess = speech_fit._stretch(source, 8000, 1)
            np.testing.assert_array_equal(shortened, short[:1])
            self.assertEqual(excess, 2)
            self.assertEqual(command.call_args.args[0][13], "atempo=2.0")
            command.reset_mock()
            result, excess = speech_fit._stretch(source, 8000, 2)
            self.assertIs(result, source)
            self.assertEqual(excess, 0)
            command.assert_not_called()
            with self.assertRaisesRegex(ValueError, "anchor interval needs tempo outside"):
                speech_fit._stretch(source, 8000, 5)
            with self.assertRaisesRegex(ValueError, "anchor interval needs tempo outside"):
                speech_fit._stretch(np.tile(source, (3, 1)), 8000, 2)
            command.return_value = Mock(stdout=b"")
            with self.assertRaisesRegex(ValueError, "speech interval too short to stretch"):
                speech_fit._stretch(source, 8000, 4)

    def test_render_reports_exact_source_corrections_duration_and_sample_fades(self):
        rate = 2000
        pcm = np.full((20, 2), [8000, -4096], dtype=np.int16)
        reference = self.root / "timing.wav"
        audioloop.write_pcm(reference, np.full((24, 1), 1200, dtype=np.int16), rate, 16)
        tokens = [dict(text="one", start=0, end=.003), dict(text="two", start=.003, end=.01)]
        fit = {"min_seconds": .016, "leading_ms": 1, "trailing_ms": 2,
               "anchors": [{"word": 0, "at": .001}, {"word": 1, "source": .004, "at": .00624}]}

        def stretch(x, sample_rate, frames):
            self.assertEqual(sample_rate, rate)
            self.assertEqual(x.shape[1], 2)
            np.testing.assert_array_equal(x[0], [8000 / 32768, -4096 / 32768])
            return np.tile([.375, -.25], (frames, 1)), -2

        with patch.object(speech_fit, "_stretch", side_effect=stretch) as stretch_mock:
            report = speech_fit.render({"fit": fit, "reference": "timing"}, lambda ref: reference,
                                       pcm, rate, tokens, self.output)
        self.assertEqual([call.args[2] for call in stretch_mock.call_args_list], [10, 16])
        self.assertEqual(report["anchors"], [
            {"word": 0, "text": "one", "source_sample": 0, "sample": 2, "residual_ms": 0.},
            {"word": 1, "text": "two", "source_sample": 8, "sample": 12, "residual_ms": -.24},
        ])
        self.assertEqual(report["intervals"], [
            {"source": [0, 8], "output": [2, 12], "tempo": .8, "stretch_excess_samples": -2},
            {"source": [8, 20], "output": [12, 28], "tempo": .75, "stretch_excess_samples": -2},
        ])
        self.assertEqual((report["seconds"], report["requested_seconds"], report["duration_residual_ms"], report["gain"]),
                         (.016, .012, 4., 1.))
        self.assertEqual(tokens, [{"text": "one", "start": .001, "end": .006},
                                  {"text": "two", "start": .006, "end": .014}])
        rendered, output_rate = wavcheck.read_wav16(self.output)
        self.assertEqual(output_rate, rate)
        self.assertEqual(rendered.shape, (32, 2))
        envelope = np.concatenate((np.zeros(2), np.linspace(0, 1, 4), np.ones(2), np.linspace(1, 0, 4),
                                   np.linspace(0, 1, 4), np.ones(8), np.linspace(1, 0, 4), np.zeros(4)))
        expected = envelope[:, None] * np.array([[12288, -8192]])
        np.testing.assert_array_equal(rendered, np.rint(expected))
        self.assertEqual(report["sample_peak_dbfs"], wavcheck._dbfs(.375))
        rms = float(np.sqrt(np.mean((expected / 32768) ** 2)))
        self.assertEqual(report["rms_dbfs"], wavcheck._dbfs(rms))

    def test_speech_windows_and_aligned_anchor_order_fail_at_both_equal_edges(self):
        rate = 100
        pcm = np.ones((20, 1), dtype=np.int16)
        windows_error = "anchors must increase inside the source and target speech windows"
        tokens = [{"text": "a", "start": 0, "end": .08}, {"text": "b", "start": .08, "end": .2}]
        for anchor, error in [
            ({"word": 8, "at": .1}, "anchor word outside transcript"),
            ({"word": 0, "source": 0, "at": .07}, windows_error),
            ({"word": 1, "source": .2, "at": .1}, windows_error),
            ({"word": 1, "source": .08, "at": 0}, windows_error),
            ({"word": 1, "source": .08, "at": .2}, windows_error),
            ({"word": 1, "source": 0, "at": 0}, windows_error),
        ]:
            with self.subTest(anchor=anchor), self.assertRaisesRegex(ValueError, error):
                speech_fit.render({"fit": {"anchors": [anchor]}}, Path, pcm, rate, tokens, self.output)
        bad = [tokens[0], dict(tokens[1], start=0.)]
        with self.assertRaisesRegex(ValueError, "anchors need distinct aligned word starts"):
            speech_fit.render({"fit": {"anchors": [{"word": 1, "source": .1, "at": .1}]}}, Path, pcm, rate,
                              bad, self.output)
        with self.assertRaisesRegex(ValueError, "speech does not fit inside the silence bounds"):
            speech_fit.render({"fit": {"trailing_ms": 200}}, Path, pcm, rate, [], self.output)
        with self.assertRaisesRegex(ValueError, "silent fitted speech"):
            speech_fit.render({}, Path, pcm * 0, rate, [], self.output)

    def test_wav_capacity_and_global_tempo_fail_before_allocating_samples(self):
        rate = 1
        pcm = np.ones((4, 1), dtype=np.int16)
        max_frames = (2**32 - 44) // 2
        messages = [(max_frames, "speech fit requires tempo outside 0.5–2"),
                    (max_frames + 1, "fit exceeds WAV frame capacity"),
                    (1, "speech fit requires tempo outside 0.5–2"),
                    (9, "speech fit requires tempo outside 0.5–2")]
        with patch.object(speech_fit, "_stretch") as stretch, patch.object(np, "zeros") as allocate:
            for seconds, error in messages:
                with self.subTest(seconds=seconds), self.assertRaisesRegex(ValueError, error):
                    speech_fit.render({"fit": {"seconds": seconds}}, Path, pcm, rate, [], self.output)
            stretch.assert_not_called()
            allocate.assert_not_called()

    def test_capacity_scales_with_channels_and_tempo_uses_the_window_without_silence(self):
        stereo = np.ones((5, 2), dtype=np.int16)
        with patch.object(np, "zeros") as allocate:
            with self.assertRaisesRegex(ValueError, "fit exceeds WAV frame capacity"):
                speech_fit.render({"fit": {"seconds": (2**32 - 44) // 4 + 1}},
                                  Path, stereo, 1, [], self.output)
            with self.assertRaisesRegex(ValueError, "speech fit requires tempo outside 0.5–2"):
                speech_fit.render({"fit": {"seconds": 4, "leading_ms": 2000}},
                                  Path, stereo, 1, [], self.output)
            allocate.assert_not_called()

    def test_aligned_first_word_at_the_first_two_sample_positions(self):
        rate = 100
        pcm = np.full((20, 1), 500, dtype=np.int16)
        tokens = [{"text": "a", "start": 0., "end": .2}]
        speech_fit.render({}, Path, pcm, rate, tokens, self.output)
        self.assertEqual(tokens, [{"text": "a", "start": 0., "end": .2}])
        fit = {"seconds": .23, "leading_ms": 30, "anchors": [{"word": 0, "source": .02, "at": .05}]}
        for start in (0., .01):
            with self.subTest(start=start):
                tokens = [{"text": "a", "start": start, "end": .1}]
                report = speech_fit.render({"fit": fit}, Path, pcm, rate, tokens, self.output)
                self.assertEqual(tokens[0]["start"], .05)
                self.assertEqual(report["intervals"][0], {
                    "source": [0, 2], "output": [3, 5], "tempo": 1., "stretch_excess_samples": 0,
                })
                self.assertEqual(tokens[0]["end"], .14 if start == 0. else .135263)

    def test_stretch_overshoot_gain_applies_to_reported_peak_and_rms(self):
        pcm = np.ones((12, 1), dtype=np.int16)
        rate = 2000
        transformed = np.ones((16, 1), dtype="<f4")
        transformed[8, 0] = 1.25
        with patch.object(speech_fit.subprocess, "run", return_value=Mock(stdout=transformed.tobytes())):
            report = speech_fit.render({"fit": {"seconds": .008}}, Path, pcm, rate, [], self.output)
        gain = .9999 / 1.25
        taper = np.concatenate((np.linspace(0, 1, 4), np.ones(8), np.linspace(1, 0, 4)))[:, None]
        self.assertEqual(report["gain"], gain)
        self.assertEqual(report["sample_peak_dbfs"], wavcheck._dbfs(1.25 * gain))
        self.assertEqual(report["rms_dbfs"], wavcheck._dbfs(float(np.sqrt(np.mean((transformed * taper * gain) ** 2)))))
        actual, _ = wavcheck.read_wav16(self.output)
        self.assertEqual(actual[8, 0], 32765)

    def test_full_scale_samples_and_short_edited_joins_preserve_identity_intervals(self):
        pcm = np.array([[-32768], [8000], [12000], [4000]], dtype=np.int16)
        report = speech_fit.render({}, Path, pcm, 1000, [], self.output)
        self.assertEqual(report["gain"], .9999)
        rendered, _ = wavcheck.read_wav16(self.output)
        np.testing.assert_array_equal(rendered[:, 0], [-32765, 7999, 11999, 4000])

        rate = 2000
        fit = {"seconds": .0025, "anchors": [{"word": 1, "at": .001}]}
        tokens = [{"text": "a", "start": 0, "end": .0005}, {"text": "b", "start": .0005, "end": .002}]
        original = speech_fit._stretch

        def stretch(x, rate, frames):
            if frames == 2:
                return np.array([[.125], [.125]]), 0
            return original(x, rate, frames)

        with patch.object(speech_fit, "_stretch", side_effect=stretch):
            report = speech_fit.render({"fit": fit}, Path, pcm, rate, tokens, self.output)
        rendered, _ = wavcheck.read_wav16(self.output)
        np.testing.assert_array_equal(rendered[:, 0], [0, 0, 8000, 12000, 4000])
        self.assertEqual(report["intervals"][0], {
            "source": [0, 1], "output": [0, 2], "tempo": .5, "stretch_excess_samples": 0,
        })
