"""Fast invariant tests for transcriptalign (no 1.6 GB model load in unit tests)."""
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
import installation
import main
from capabilities.transcriptalign import plan as align_plan
from capabilities.transcriptalign import run as align_run
from runs import Run


def _write_wav(path, seconds=1.0, rate=48000):
    t = np.arange(int(round(seconds * rate))) / rate
    samples = 0.35 * np.sin(2.0 * math.pi * 330.0 * t)
    pcm = np.clip(np.rint(samples * 32767.0), -32767, 32767).astype("<i2")
    with wave.open(str(path), "wb") as out:
        out.setparams((1, 2, rate, 0, "NONE", ""))
        out.writeframes(pcm.tobytes())


class TranscriptAlignTests(unittest.TestCase):
    def test_energy_estimates_do_not_certify_transcript_matches(self):
        step = {"input": str(self.wav), "engine": "energy", "text": "one two"}
        with wave.open(str(self.wav), "wb") as out:
            out.setparams((2, 2, 8000, 0, "NONE", ""))
            out.writeframes(bytes(3200))
        result = align_run.run(step, self.tree, Path, None)
        summary = json.loads(result.read_text())["summary"]
        self.assertEqual(summary["matched_count"], 0)
        self.assertEqual(summary["matched_ratio"], 0)
        self.assertTrue(summary["silent"])
        for key in ("max_error_rate", "max_mismatches", "min_matched_ratio"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                align_plan.validate(dict(step, **{key: 0}))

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
        self.wav = self.tree / "speech.wav"
        _write_wav(self.wav, seconds=1.5)
        self.enterContext(mock.patch.object(main, "ROOT", self.tree))
        self.enterContext(mock.patch.object(main, "OUT", self.home / "output/artpipe"))
        self.enterContext(mock.patch.object(main, "locks", return_value=[]))
        self.enterContext(mock.patch.object(main.profiles, "weight_rows", return_value=[]))
        self.enterContext(mock.patch.object(execution, "fingerprint", return_value={"code": "1"}))
        self.enterContext(contextlib.redirect_stderr(io.StringIO()))

    def test_advertised_language_aliases_and_locale_normalization(self):
        aliases = {
            "en": ("English",), "ja": ("Japanese", "jp"), "ko": ("Korean", "kr"),
            "zh": ("Chinese", "Mandarin"), "es": ("Spanish",), "fr": ("French",),
            "de": ("German",), "it": ("Italian",), "pt": ("Portuguese",),
            "ru": ("Russian",), "ar": ("Arabic",), "hi": ("Hindi",), "nl": ("Dutch",),
            "pl": ("Polish",), "tr": ("Turkish",), "vi": ("Vietnamese",), "th": ("Thai",),
        }
        self.assertEqual(align_plan.route(), {"languages": sorted(aliases), "engines": ["whisper", "energy"]})
        for code, names in aliases.items():
            for name in (code, *names):
                with self.subTest(language=name):
                    self.assertEqual(align_plan.normalize_language(f" {name.upper()} "), code)
        for locale, code in (("JP_JP", "ja"), ("kr-KR", "ko"), ("zh-Hant-TW", "zh"), ("sv-SE", "sv")):
            with self.subTest(locale=locale):
                self.assertEqual(align_plan.normalize_language(locale), code)
        for automatic in (None, " AUTO "):
            self.assertIsNone(align_plan.normalize_language(automatic))
        for invalid in ("", "x2-EN", "swe-SE"):
            with self.subTest(language=invalid), self.assertRaisesRegex(ValueError, "unsupported language"):
                align_plan.normalize_language(invalid)

    def test_engines_and_speech_fit_declare_dependencies_and_deliverables(self):
        fit = {"fit": {"seconds": 1.25}, "cues": "captions.srt", "engine": "energy"}
        align_plan.validate(fit)
        with self.assertRaisesRegex(ValueError, "invalid fit.seconds"):
            align_plan.validate(dict(fit, fit={"seconds": 0}))
        self.assertEqual(align_plan.outputs(fit), {"fitted.wav": {"type": "audio", "deliver": True}})
        self.assertEqual(align_plan.outputs({"text": "Hello."}), {})
        self.assertEqual(align_plan.needs({}), {
            "group": "whisper-cpu", "packages": ["numpy", "scipy"], "cacheable": False,
        })
        self.assertEqual(align_plan.needs({"engine": "whisper", "device": "cuda", "reference": "timing.wav"}), {
            "group": "whisper-cuda", "packages": ["numpy", "scipy"], "cacheable": False, "commands": ["ffmpeg"],
        })
        self.assertEqual(align_plan.needs(fit), {
            "group": "cpu", "packages": ["numpy"], "cacheable": True, "commands": ["ffmpeg"],
        })

    def test_plan_validation_and_tokenization(self):
        with self.assertRaisesRegex(ValueError, "text or cues"):
            main.plan({"goal": "transcriptalign", "input": "speech.wav"})
        with self.assertRaisesRegex(ValueError, "unsupported language"):
            main.plan({"goal": "transcriptalign", "input": "speech.wav", "text": "Hi.", "language": "klingon123"})

        self.assertEqual(align_run.choose_unit("Hello world.", "auto"), "word")
        self.assertEqual(align_run.choose_unit("準備完了です。", "auto"), "char")
        ja_toks = align_run.tokenize("準備完了。", "char")
        self.assertEqual([t["norm"] for t in ja_toks], ["準", "備", "完", "了"])
        self.assertTrue(ja_toks[-1]["sentence_end"])

    def test_offline_audioqa_inventory_depends_on_engine(self):
        models = main.model_registry.Registry([])
        step, = installation.defaults(["transcriptalign"])
        def inventory(**settings):
            return installation.Plan(self.home, models, [dict(step, **settings)], lambda names: [])

        whisper = inventory()
        self.assertIn("packages/audioqa/faster_whisper/__init__.py", whisper.problems)
        self.assertIn("packages/audioqa/ctranslate2/__init__.py", whisper.problems)
        self.assertIn("models/audioqa/faster-whisper-large-v3-turbo/model.bin", whisper.problems)
        self.assertFalse([item for item in whisper.required
                          if "local_only" not in item.info and item.stage != "audioqa"])
        with self.assertRaisesRegex(RuntimeError, "packages/audioqa"):
            whisper.require()
        energy = inventory(engine="energy")
        self.assertFalse(energy.required)
        self.assertTrue(energy.report()["ready"])

    def test_alignment_mismatches_and_interpolation(self):
        ref = align_run.tokenize("Open the iron gate now.", "word")
        hyp = align_run.expand_timed_tokens([
            {"word": "Open", "start": 0.1, "end": 0.3, "probability": 0.99},
            {"word": "wooden", "start": 0.5, "end": 0.8, "probability": 0.91},
            {"word": "gate", "start": 0.85, "end": 1.1, "probability": 0.95},
            {"word": "right", "start": 1.15, "end": 1.3, "probability": 0.88},
            {"word": "now", "start": 1.3, "end": 1.45, "probability": 0.97},
        ], "word", 1.5)
        aligned, mismatches = align_run.align_sequences(ref, hyp, 1.5)
        self.assertTrue(align_run.check_monotonic(aligned, 1.5))
        statuses = [t["status"] for t in aligned]
        self.assertEqual(statuses, ["matched", "missing", "substituted", "matched", "matched"])
        types = sorted(m["type"] for m in mismatches)
        self.assertEqual(types, ["extra", "missing", "substituted"])
        # Missing token "the" should be interpolated between 0.3 and 0.5.
        self.assertGreaterEqual(aligned[1]["start"], 0.3)
        self.assertLessEqual(aligned[1]["end"], 0.5)

    def test_spoken_number_words_and_digits_align_without_false_mismatches(self):
        ref = align_run.tokenize(
            "Harbour gate seven closes at nine fifteen with forty five or 312 guests.",
            "word",
        )
        hyp = align_run.expand_timed_tokens([
            {"word": "Harbour", "start": 0.0, "end": 0.3, "probability": 0.99},
            {"word": "Gate", "start": 0.3, "end": 0.5, "probability": 0.99},
            {"word": "7", "start": 0.5, "end": 0.8, "probability": 0.98},
            {"word": "closes", "start": 0.8, "end": 1.2, "probability": 0.99},
            {"word": "at", "start": 1.2, "end": 1.3, "probability": 0.99},
            {"word": "9", "start": 1.3, "end": 1.5, "probability": 0.97},
            {"word": ".15", "start": 1.5, "end": 1.8, "probability": 0.95},
            {"word": "with", "start": 1.8, "end": 2.0, "probability": 0.99},
            {"word": "45", "start": 2.0, "end": 2.4, "probability": 0.96},
            {"word": "or", "start": 2.4, "end": 2.5, "probability": 0.99},
            {"word": "three", "start": 2.5, "end": 2.7, "probability": 0.97},
            {"word": "hundred", "start": 2.7, "end": 3.0, "probability": 0.97},
            {"word": "twelve", "start": 3.0, "end": 3.3, "probability": 0.97},
            {"word": "guests.", "start": 3.3, "end": 3.7, "probability": 0.99},
        ], "word", 3.8)
        aligned, mismatches = align_run.align_sequences(ref, hyp, 3.8)
        self.assertEqual(mismatches, [])
        self.assertTrue(all(t["status"] == "matched" for t in aligned))

    def test_end_to_end_whisper_mock_and_energy_fallback(self):
        fake_words = [
            {"word": "Signal", "start": 0.1, "end": 0.4, "probability": 0.98},
            {"word": "check", "start": 0.45, "end": 0.75, "probability": 0.97},
            {"word": "done.", "start": 0.8, "end": 1.2, "probability": 0.95},
        ]
        with (mock.patch.object(installation.Plan, "require"),
              mock.patch.object(main.model_registry.Verifier, "verify", return_value=([], [])),
              mock.patch.object(align_run, "_whisper_transcribe",
                                return_value=(fake_words, "Signal check done.", "en", 0.99, "cpu"))):
            res = main.run({
                "steps": [
                    {"id": "al", "kind": "transcriptalign", "input": "speech.wav",
                     "text": "Signal check complete.", "language": "en-US", "max_error_rate": 0.5},
                    {"id": "sub", "kind": "subtitles", "input": "@al/cues.json", "format": "vtt"},
                ]
            })
            run = Run(self.tree, res["manifest"], self.home)
            report = json.loads(run.verified("al").read_text(encoding="utf-8"))
            self.assertEqual(report["summary"]["substituted_count"], 1)
            self.assertAlmostEqual(report["summary"]["error_rate"], 1 / 3, places=3)
            self.assertTrue(run.verified("sub").read_text(encoding="utf-8").startswith("WEBVTT"))

            with self.assertRaisesRegex(RuntimeError, "mismatches"):
                main.run({"goal": "transcriptalign", "input": "speech.wav",
                          "text": "Signal check complete.", "max_mismatches": 0})

        # Pure CPU energy engine runs without whisper weights.
        res_e = main.run({"goal": "transcriptalign", "input": "speech.wav",
                          "text": "Ready for launch.", "engine": "energy", "unit": "char"})
        run_e = Run(self.tree, res_e["manifest"], self.home)
        rep_e = json.loads(run_e.verified("asset").read_text(encoding="utf-8"))
        self.assertEqual(rep_e["unit"], "char")
        self.assertTrue(rep_e["summary"]["monotonic_timings"])
        cues_e = json.loads((run_e.verified("asset").parent / "cues.json").read_text(encoding="utf-8"))
        self.assertEqual(" ".join(c["text"] for c in cues_e), "Ready for launch")
        self.assertTrue(all("Readyfor" not in c["text"] for c in cues_e))


class TranscriptTimingContractTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_unicode_units_keep_script_boundaries_digits_and_punctuation(self):
        for code in (0x3040, 0x30FF, 0x3400, 0x4DBF, 0x4E00, 0x9FFF, 0xF900, 0xFAFF, 0x0E00, 0x0E7F):
            with self.subTest(code=code):
                self.assertTrue(align_run._is_nospace_char(chr(code)))
        for code in (0x303F, 0x3100, 0x33FF, 0x4DC0, 0xA000, 0xF8FF, 0xFB00, 0x0DFF, 0x0E80):
            with self.subTest(code=code):
                self.assertFalse(align_run._is_nospace_char(chr(code)))
        self.assertEqual(align_run.choose_unit("..."), "word")
        self.assertEqual(align_run.choose_unit("4xAな"), "char")
        self.assertEqual(align_run.choose_unit("aな!!!"), "char")
        self.assertEqual(align_run.choose_unit("4xAなb"), "word")
        self.assertEqual(align_run.choose_unit("かな", "word"), "word")
        self.assertEqual(align_run.normalize_token("'Don'T!'"), "don't")
        keys = ("text", "norm", "sentence_end")
        chars = align_run.tokenize("Ａ9！é'Ｚ。!", "char")
        self.assertEqual([tuple(t[k] for k in keys) for t in chars], [
            ("Ａ", "a", False), ("9", "9", True), ("é", "é", False), ("Ｚ", "z", True),
        ])
        words = align_run.tokenize("Ｇo, can't ９! かな。A１０。", "word")
        self.assertEqual([tuple(t[k] for k in keys) for t in words], [
            ("Ｇo,", "go", False), ("can't", "can't", False), ("９!", "9", True),
            ("か", "か", False), ("な", "な", False), ("A１０", "a10", True),
        ])

    def test_timed_words_allocate_duration_by_normalized_token_length(self):
        rows = align_run.expand_timed_tokens([
            {"word": "I signal", "start": -.2, "end": 1.4, "probability": .987654},
            {"word": "Test!", "start": 1.2, "end": 5., "probability": float("inf")},
            {"word": "...", "start": 3, "end": 4},
            {"word": "new", "start": 2.5, "end": 2.7},
        ], "word", 2.)
        partial = align_run.expand_timed_tokens([{"word": "OK", "start": .125569, "end": .23344}], "word", 1)
        self.assertEqual(partial[0]["start"], .1256)
        self.assertEqual(rows, [
            {"text": "I", "norm": "i", "start": 0., "end": .2, "confidence": .9877},
            {"text": "signal", "norm": "signal", "start": .2, "end": 1.4, "confidence": .9877},
            {"text": "Test!", "norm": "test", "start": 1.2, "end": 2., "confidence": None},
            {"text": "new", "norm": "new", "start": 2., "end": 2., "confidence": None},
        ])

    def test_alignment_sorts_mismatches_and_interpolates_leading_and_trailing_words(self):
        ref = align_run.tokenize("Open the iron gate now.", "word")
        hyp = align_run.expand_timed_tokens([
            {"word": word, "start": .2 + i * .3, "end": .3 + i * .3, "probability": .99321}
            for i, word in enumerate("Open wooden gate right now".split())
        ], "word", 1.6)
        aligned, mismatches = align_run.align_sequences(ref, hyp, 1.6)
        self.assertEqual(mismatches, [
            {"type": "missing", "ref_index": 1, "expected": "the", "heard": None, "start": .3, "end": .5},
            {"type": "substituted", "ref_index": 2, "expected": "iron", "heard": "wooden", "start": .5, "end": .6},
            {"type": "extra", "ref_index": None, "expected": None, "heard": "right", "start": 1.1, "end": 1.2},
        ])
        self.assertEqual(aligned[2], {"index": 2, "text": "iron", "norm": "iron", "start": .5, "end": .6,
                                      "confidence": .9932, "status": "substituted", "heard": "wooden", "sentence_end": False})

        tail = align_run.tokenize("Wait signal then go", "word")
        single = align_run.expand_timed_tokens([{"word": "signal", "start": .21234, "end": .81267}], "word", 1.7654)
        aligned, mismatches = align_run.align_sequences(tail, single, 1.7654)
        self.assertEqual([(t["start"], t["end"]) for t in aligned],
                         [(0., .2123), (.2123, .8127), (.8127, 1.2891), (1.2891, 1.7654)])
        self.assertTrue(all(row["heard"] is None for row in mismatches))
        _, extra = align_run.align_sequences([], hyp, 1.6)
        self.assertEqual([row["heard"] for row in extra], ["Open", "wooden", "gate", "right", "now"])

        aligned, errors = align_run.align_sequences(align_run.tokenize("alpha beta gamma", "word"), [], 1.6)
        self.assertEqual([t["start"] for t in aligned], [0., .5333, 1.0667])
        self.assertEqual([t["end"] for t in aligned], [.5333, 1.0667, 1.6])
        self.assertEqual([e["ref_index"] for e in errors], [0, 1, 2])
        self.assertEqual(aligned[1]["heard"], None)
        microscopic, _ = align_run.align_sequences(align_run.tokenize("a b c d e f", "word"), [], .0003)
        self.assertEqual(microscopic[1]["start"], 0.)
        precise = [{"text": "alpha", "norm": "alpha", "start": .23456, "end": .345678, "confidence": .98}]
        normalized, _ = align_run.align_sequences(align_run.tokenize("alpha", "word"), precise, 1.)
        self.assertEqual(normalized[0]["start"], .2346)

    def test_energy_timing_uses_active_audio_windows_and_falls_back_to_clip_bounds(self):
        pcm = np.zeros((96, 2), dtype=np.int16)
        pcm[24:72] = [8000, 16000]
        tokens = align_run.tokenize("I run.", "word")
        result, mismatches, text, locale, probability = align_run.energy_tokens(pcm, 800, tokens, .12)
        self.assertEqual((mismatches, text, locale, probability), ([], "", None, None))
        self.assertEqual(result, [
            {"index": 0, "text": "I", "norm": "i", "start": .025, "end": .0425,
             "confidence": None, "status": "estimated", "heard": None, "sentence_end": False},
            {"index": 1, "text": "run.", "norm": "run", "start": .0425, "end": .095,
             "confidence": None, "status": "estimated", "heard": None, "sentence_end": True},
        ])
        silent, *_ = align_run.energy_tokens(np.zeros_like(pcm), 800, tokens, .12)
        self.assertEqual([(t["start"], t["end"]) for t in silent], [(0., .03), (.03, .12)])
        clipped, *_ = align_run.energy_tokens(pcm, 800, tokens, .01)
        self.assertEqual([(t["start"], t["end"]) for t in clipped], [(0., .0025), (.0025, .01)])
        last = np.zeros((8, 1), dtype=np.int16)
        last[-1] = 20000
        late, *_ = align_run.energy_tokens(last, 100, tokens, .08)
        self.assertEqual([(t["start"], t["end"]) for t in late], [(.07, .0725), (.0725, .08)])
        subthreshold = np.zeros((15, 1), dtype=np.int16)
        subthreshold[-1] = 900
        quiet, *_ = align_run.energy_tokens(subthreshold, 1000, tokens, .015)
        self.assertEqual([(t["start"], t["end"]) for t in quiet], [(0., .0037), (.0037, .015)])

    def test_cues_and_monotonic_checks_handle_degenerate_and_equal_windows(self):
        self.assertEqual(align_run.build_cues([], "word", 8, .01), [{"start": 0., "end": .05, "text": ""}])
        self.assertEqual(align_run.build_cues([{"text": "alone", "start": .1, "end": .1}], "word", 8, 1.),
                         [{"start": .1, "end": .15, "text": "alone", "tokens": 1}])
        self.assertEqual(align_run.build_cues([
            {"text": "し", "start": .12, "end": .12, "sentence_end": True},
            {"text": "丸", "start": .1, "end": .07},
        ], "char", 1, .13), [
            {"start": .12, "end": .17, "text": "し", "tokens": 1},
            {"start": .12, "end": .17, "text": "丸", "tokens": 1},
        ])
        self.assertEqual(align_run.build_cues([
            {"text": "日", "start": 0., "end": .1}, {"text": "本", "start": .1, "end": .2},
        ], "char", 8, 1.), [{"start": 0., "end": .2, "text": "日本", "tokens": 2}])
        self.assertTrue(align_run.check_monotonic([{"start": 0., "end": 0.}, {"start": 0., "end": 1.06}], 1.))
        for rows in ([], [{"start": "0", "end": .5}], [{"start": .5, "end": "0"}],
                     [{"start": .1, "end": float("nan")}], [{"start": -1., "end": 0.}],
                     [{"start": .5, "end": .4}], [{"start": .1, "end": 1.061}],
                     [{"start": .5, "end": .6}, {"start": .4, "end": .5}]):
            with self.subTest(rows=rows):
                self.assertFalse(align_run.check_monotonic(rows, 1.))

    def test_reference_loader_and_full_output_preserve_cues_language_and_fitted_audio(self):
        cues = self.root / "input.json"
        wav = self.root / "fixture.wav"
        _write_wav(wav, seconds=.5, rate=8000)
        for data, error in (({}, "must be a non-empty JSON array"), ([], "must be a non-empty JSON array"),
                            ([{}, "spare", {"text": " "}], "contains no non-empty text")):
            cues.write_text(json.dumps(data), encoding="utf-8")
            with self.subTest(data=data), self.assertRaisesRegex(ValueError, error):
                align_run._load_reference_text({"cues": str(cues)}, Path)
        cues.write_text(json.dumps([{"text": " one two three four "}, {"text": "five six seven eight nine ten "}]),
                        encoding="utf-8")
        words = align_run._load_reference_text({"cues": str(cues)}, Path)
        self.assertEqual(words, "one two three four five six seven eight nine ten")
        with mock.patch.object(align_run, "_whisper_transcribe", return_value=(
                [{"word": words, "start": .01, "end": .49, "probability": .99371}],
                "exact audio transcript", "en", .988814, "cpu",
        )) as transcribe:
            out = align_run.run({"input": str(wav), "cues": str(cues),
                                 "language": "English", "fit": {"seconds": .5}}, self.root, Path, None)
        transcribe.assert_called_once_with(wav, "en", "cpu")
        report = json.loads(out.read_text())
        self.assertEqual((report["reference_text"], report["transcribed_text"], report["audio_seconds"]),
                         (words, "exact audio transcript", .5))
        self.assertEqual((report["language_probability"], report["language_detected"], report["audio"]),
                         (.9888, "en", "fitted.wav"))
        self.assertTrue((self.root / "fitted.wav").is_file())
        self.assertEqual(report["summary"], {
            "token_count": 10, "matched_count": 10, "substituted_count": 0, "missing_count": 0, "extra_count": 0,
            "mismatch_count": 0, "matched_ratio": 1., "error_rate": 0., "monotonic_timings": True, "cue_count": 2,
        })
        self.assertEqual([c["tokens"] for c in json.loads((self.root / "cues.json").read_text())], [8, 2])

        with mock.patch.object(align_run, "_whisper_transcribe", return_value=([], "", "en", .71, "cpu")):
            out = align_run.run({"input": str(wav), "text": "Hear"}, self.root, Path, None)
        missing = json.loads(out.read_text())
        self.assertEqual(tuple(missing["summary"][k] for k in ("missing_count", "mismatch_count", "error_rate")),
                         (1, 1, 1.))
        self.assertNotIn("fit", missing)

    def test_mono_resampling_and_local_whisper_selection_use_exact_cpu_and_cuda_options(self):
        from types import SimpleNamespace
        from scipy.signal import resample_poly
        import host_info
        import setup_settings

        wav = self.root / "signal.wav"
        _write_wav(wav, seconds=.05, rate=8000)
        pcm, _ = align_run.wavcheck.read_wav16(wav)
        expected = resample_poly(pcm[:, 0].astype(np.float32) / 32768, 2, 1)
        mono = align_run._load_mono_16k(wav)
        self.assertEqual(mono.dtype, np.float32)
        np.testing.assert_array_equal(mono, expected)

        model_dir = self.root / "models/audioqa/faster-whisper-large-v3-turbo"
        model_dir.mkdir(parents=True)
        cap = SimpleNamespace(get_cuda_device_count=lambda: 3)
        segment = SimpleNamespace(text=" 一 ", words=[SimpleNamespace(word="一", start=.1, end=.2, probability=.8)])
        segment2 = SimpleNamespace(text=" 二 ", words=None)
        model = mock.Mock()
        model.return_value.transcribe.return_value = ([segment, segment2],
                                                       SimpleNamespace(language="ja", language_probability=.97))
        stub_modules = {"ctranslate2": cap, "faster_whisper": SimpleNamespace(WhisperModel=model)}
        with (mock.patch.object(align_run, "runtime_home", self.root),
              mock.patch.dict(sys.modules, stub_modules),
              mock.patch.object(setup_settings, "configured_gpu_device", return_value="explicit"),
              mock.patch.object(host_info, "resolve_runtime_device") as resolve,
              mock.patch.object(align_run.capacity, "threads", return_value=3),
              mock.patch.object(align_run, "render_lock", return_value=contextlib.nullcontext()) as lock):
            with self.assertRaisesRegex(FileNotFoundError, "Missing faster-whisper-large-v3-turbo weights"):
                align_run._whisper_transcribe(wav, "ja", "cpu")
            (model_dir / "model.bin").touch()
            for device, ordinal, config in [
                ("cpu", None, {"device": "cpu", "local_files_only": True, "compute_type": "int8", "cpu_threads": 3}),
                ("cuda", 0, {"device": "cuda", "local_files_only": True, "compute_type": "float16"}),
                ("cuda", 2, {"device": "cuda", "local_files_only": True, "compute_type": "float16", "device_index": 2}),
            ]:
                with self.subTest(device=device, ordinal=ordinal):
                    resolve.return_value = (device if device == "cpu" else f"cuda:{ordinal}", ordinal)
                    words, text, language, probability, used = align_run._whisper_transcribe(wav, "ja", device)
                    self.assertEqual(words, [{"word": "一", "start": .1, "end": .2, "probability": .8}])
                    self.assertEqual((text, language, probability, used), ("一 二", "ja", .97, device))
                    self.assertEqual(model.call_args, mock.call(str(model_dir), **config))
                    self.assertEqual(resolve.call_args, mock.call(device, cuda_count=3, configured="explicit"))
                    args, kwargs = model.return_value.transcribe.call_args
                    np.testing.assert_array_equal(args[0], expected)
                    self.assertEqual(kwargs, {"language": "ja", "word_timestamps": True, "beam_size": 5, "vad_filter": False})
            self.assertEqual(lock.call_count, 2)


if __name__ == "__main__":
    unittest.main()
