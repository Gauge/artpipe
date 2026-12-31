import json
import math
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import acceptance
from capabilities.voice import plan
import main
import registry
from capabilities.voice import run as voice
from capabilities.transcriptalign import run as align


class VoiceTests(unittest.TestCase):
    def test_speaker_and_runtime_projections(self):
        voices = ("af_heart", "af_bella", "af_sarah", "am_michael", "am_fenrir", "bf_emma", "bm_george", "bm_fable")
        speakers = ("Ryan", "Aiden", "Ono_Anna", "Sohee", "Vivian", "Serena", "Dylan", "Eric", "Uncle_Fu")
        languages = "English Japanese Korean Chinese Spanish French German Italian Portuguese Russian Auto".split()
        self.assertEqual(plan.route(), {"speakers": {"kokoro": voices, "qwen": speakers}, "languages": languages})
        self.assertEqual(plan.install_options(), [{"engine": "qwen"}, *({"voice": voice} for voice in voices)])
        self.assertEqual(plan.needs({"engine": "kokoro"}), {
            "group": "kokoro", "packages": ["numpy", "onnxruntime"], "commands": ["espeak-ng", "ffmpeg"],
        })
        self.assertEqual(plan.needs({"engine": "qwen", "device": "cpu"}), {"group": "qwen-cpu", "cacheable": False})
        self.assertEqual(plan.outputs({"fit": {"seconds": 1}}), {"original.wav": {"type": "audio", "deliver": False}})
        locks = [{"group": "voice", "path": f"models/voice/kokoro/{name}"}
                 for name in ("model.onnx", "tokenizer.json", "af_heart.bin")]
        self.assertEqual(plan.weights({}, locks), locks)

    def test_english_backend_and_pronunciation_contract(self):
        text = {"text": "Hello 42"}
        plan.validate(text)
        plan.validate({**text, "engine": "kokoro", "voice": "af_heart", "language": "english", "device": "cpu",
                       "pronunciations": {"quay": "key"}})
        plan.validate({**text, "engine": "qwen", "language": "japanese", "voice": "ono_anna"})
        diagnostic = "use qwen for acting, non-English speech or GPU voice"
        pronunciation = "pronunciations requires nonempty terms and spoken spellings"
        for options, expected in (
            ({"fit": {"seconds": 0}}, "invalid fit.seconds"),
            ({"pronunciations": {"": "key"}}, pronunciation),
            ({"pronunciations": {"quay": False}}, pronunciation),
            ({"pronunciations": {"quay": " "}}, pronunciation),
            ({"voice": "unknown"}, f"choose voice from {list(plan.VOICES)}"),
            ({"language": "Japanese"}, diagnostic),
            ({"device": "cuda"}, diagnostic),
            ({"instruction": "speak slowly"}, diagnostic),
            ({"text": "…"}, "Kokoro needs English text"),
            ({"engine": "qwen", "voice": "unknown"}, f"choose voice from {plan.SPEAKERS}"),
            ({"engine": "qwen", "language": "unknown"}, f"choose language from {plan.LANGUAGES}"),
        ):
            with self.subTest(options=options):
                with self.assertRaises(ValueError) as error:
                    plan.validate({**text, **options})
                self.assertEqual(str(error.exception), expected)

    def test_qwen_voice_and_dialoguebank_share_the_measured_budgets(self):
        voice_engine = registry.PLUGINS["voice"]["engines"]["qwen"]
        self.assertEqual(voice_engine["vram_mib"], 5410 + 734)
        self.assertEqual(voice_engine["ram_mib"], 11638.7 + 1673.3)
        self.assertEqual(registry.PLUGINS["dialoguebank"]["engines"]["qwen"], voice_engine)

    def test_dependencies(self):
        for engine, backend, group in (("kokoro", "kokoro", "voice"), ("qwen", "qwen-auto", "qwen-voice")):
            job = main.plan({"goal": "voice", "engine": engine, "text": "Testing"})
            self.assertEqual(job["needs"], [backend])
            req = main.steer.dependencies(job["steps"], main.locks())
            self.assertEqual({r["group"] for r in req["files"]}, {group})
            self.assertFalse(req["nodes"])
        with self.assertRaisesRegex(ValueError, "pace"):
            main.plan({"goal": "voice", "engine": "qwen", "text": "Hello", "speed": 1})

    def test_pcm_silence_clipping_and_overrides(self):
        scratch = ROOT / "data/artpipe/tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as temp:
            path = Path(temp) / "take.wav"
            for sample, name, override in [(0, "audible", {"audible": False}),
                                           (-32768, "clipped_samples", {"max_clipped_samples": 12})]:
                with wave.open(str(path), "wb") as stream:
                    stream.setparams((1, 2, 48000, 0, "NONE", ""))
                    stream.writeframes(sample.to_bytes(2, "little", signed=True) * 12)
                result = acceptance.Gates({}, {}).inspect(path)
                self.assertEqual(result["health"]["media"], "audio")
                limit = {"audible": True} if not sample else {"max_clipped_samples": 0}
                with self.assertRaisesRegex(acceptance.Rejected, name):
                    acceptance.Gates({"integrity": limit}, {}).inspect(path)
                acceptance.Gates({"integrity": override}, {}).inspect(path)


class VoiceRuntimeTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.dest = Path(scratch.name)
        self.output = self.dest / "audio.wav"
        self.cues = self.dest / "cues.json"
        self.meta = self.dest / "audio.json"
        self.rate = 8000
        self.samples = ((np.arange(3200) % 1200) - 600).astype("<i2").reshape(-1, 1)

    def fake_voice(self, cues):
        with wave.open(str(self.output), "wb") as wav:
            wav.setparams((1, 2, self.rate, 0, "NONE", ""))
            wav.writeframes(self.samples.tobytes())
        self.cues.write_text(json.dumps(cues))
        self.meta.write_text(json.dumps({"engine": "fixture", "model": "média", "seconds": .4, "frames": 3200}))
        return self.output

    def test_plain_speech_keeps_output_and_forwards_only_meaningful_executor_options(self):
        step = {"text": "No edits"}
        for fields, expected in [({}, {}), ({"priority": 5}, {"priority": 5, "timeout": None}),
                                 ({"timeout": 0}, {"priority": 0, "timeout": 0})]:
            with self.subTest(fields=fields), patch.object(voice.sound, "sound", return_value=self.output) as invoke:
                self.assertEqual(voice.run(step, self.dest, Path, None, **fields), self.output)
            invoke.assert_called_once_with(step, self.dest, Path, None, **expected)
        self.assertFalse(self.cues.exists())

    def test_pronunciations_respect_word_boundaries_and_restore_original_subtitle_spelling(self):
        original = "A B met B.\nC++ by Café, then xA and Bx!"
        step = {"text": original, "pronunciations": {"A": "aye", "A B": "double", "B": "bee", "C++": "cee plus plus",
                                                     "Café": "coffee"}}
        cues = [dict(start=.01, end=.18, text="voice one"), dict(start=.19, end=.41, text="voice two")]
        self.fake_voice(cues)
        with patch.object(voice.sound, "sound", return_value=self.output) as invoke:
            self.assertEqual(voice.run(step, self.dest, Path, None), self.output)
        self.assertEqual(invoke.call_args.args[0]["text"], "double met bee.\ncee plus plus by coffee, then xA and Bx!")
        self.assertEqual(step["text"], original)
        expected = [dict(start=.01, end=.18, text="A B met B."),
                    dict(start=.19, end=.41, text="C++ by Café, then xA and Bx!")]
        self.assertEqual(self.cues.read_text(), json.dumps(expected, indent=2, ensure_ascii=False) + "\n")
        self.assertFalse((self.dest / "original.wav").exists())

    def test_pronunciations_recover_one_cue_when_substitutions_change_sentence_count(self):
        original = "Café"
        step = {"text": original, "pronunciations": {"Café": "Kaf. Fay."}}
        self.fake_voice([dict(start=.03, end=.17, text="Kaf."), dict(start=.21, end=.39, text="Fay.")])
        with patch.object(voice.sound, "sound", return_value=self.output):
            voice.run(step, self.dest, Path, None)
        self.assertEqual(json.loads(self.cues.read_text()), [{"start": .03, "end": .39, "text": "Café"}])

    def test_fit_moves_actual_pcm_and_preserves_exact_token_and_cue_times_and_metadata(self):
        text = "Café noir.\nÜber dem See!"
        step = {"text": text, "pronunciations": {"Café": "Coffee"}, "fit": {"seconds": .5, "leading_ms": 50, "trailing_ms": 50}}
        generated = [dict(start=.025, end=.15, text="Coffee noir."), dict(start=.205, end=.35, text="Über dem See!")]
        self.fake_voice(generated)

        def local(data, rate, tokens, duration):
            index = len(calls)
            pairs = [[(.025, .05), (.06, .115)], [(.01, .035), (.0475, .065), (.08, .13)]][index]
            expected = [(200, 1200), (1640, 2800)][index]
            np.testing.assert_array_equal(data, self.samples[expected[0]:expected[1]])
            self.assertEqual(rate, self.rate)
            self.assertEqual(duration, [0.125, 0.145][index])
            calls.append(tokens)
            return ([dict(t, start=a, end=b) for t, (a, b) in zip(tokens, pairs)], "fixture confidence")

        calls = []
        with (
            patch.object(voice.sound, "sound", return_value=self.output),
            patch.object(align, "energy_tokens", side_effect=local),
        ):
            self.assertEqual(voice.run(step, self.dest, Path, None), self.output)
        for file, samples in [(self.dest / "original.wav", self.samples),
                              (self.output, np.pad(self.samples, ((400, 400), (0, 0))))]:
            with wave.open(str(file), "rb") as wav:
                self.assertEqual(wav.getparams()[:4], (1, 2, 8000, len(samples)))
                self.assertEqual(wav.readframes(wav.getnframes()), samples.tobytes())
        self.assertEqual([[t["text"] for t in tokens] for tokens in calls], [["Café", "noir."], ["Über", "dem", "See!"]])
        expected = [{"start": .1, "end": .19, "text": "Café noir.", "tokens": 2},
                    {"start": .265, "end": .385, "text": "Über dem See!", "tokens": 3}]
        self.assertEqual(self.cues.read_text(), json.dumps(expected, ensure_ascii=False, indent=2) + "\n")
        report_text = self.meta.read_text()
        self.assertTrue(report_text.startswith('{\n  "engine": "fixture",\n  "model": "média",'))
        self.assertTrue(report_text.endswith("}\n"))
        report = json.loads(report_text)
        self.assertEqual((report["engine"], report["model"], report["seconds"], report["frames"]), ("fixture", "média", .5, 4000))
        self.assertEqual(report["sample_peak_dbfs"], round(20*math.log10(600/32768), 2))
        rms = math.sqrt(np.square(self.samples.astype(float)).sum()/4000) / 32768
        self.assertEqual(report["rms_dbfs"], round(20*math.log10(rms), 2))
        fitting = report["fit"]
        self.assertEqual((fitting["source_frames"], fitting["frames"], fitting["timing"]), (3200, 4000, "energy"))
        self.assertEqual([(t["index"], t["text"], t["start"], t["end"]) for t in fitting["tokens"]], [
            (0, "Café", .1, .125), (1, "noir.", .135, .19), (2, "Über", .265, .29),
            (3, "dem", .3025, .32), (4, "See!", .335, .385),
        ])
        self.assertEqual(fitting["intervals"], [dict(source=[0, 3200], output=[400, 3600], tempo=1., stretch_excess_samples=0)])

    def test_fit_rejects_empty_tokens_and_zero_length_cues_before_renaming_audio(self):
        for cue in [dict(start=.1, end=.15, text="..."), dict(start=.1, end=.1, text="word")]:
            self.fake_voice([cue])
            with (
                self.subTest(cue=cue),
                patch.object(voice.sound, "sound", return_value=self.output),
                patch.object(align, "energy_tokens") as energy,
                self.assertRaisesRegex(ValueError, "^speech fit needs spoken words$"),
            ):
                voice.run({"text": "word", "fit": {}}, self.dest, Path, None)
            energy.assert_not_called()
            self.assertTrue(self.output.is_file())
            self.assertFalse((self.dest / "original.wav").exists())

    def test_kokoro_phonemes_keep_stress_and_word_boundary_on_i_am_and_im(self):
        import shutil
        if not shutil.which("espeak-ng"):
            self.skipTest("espeak-ng not installed")
        us = voice.sound._phonemes("I am quite sure. I'm ready.", british=False)
        gb = voice.sound._phonemes("I am quite sure. I'm ready.", british=True)
        self.assertIn("ˈI æm ", us)
        self.assertIn("ˈIm ", us)
        self.assertNotIn("Iɐm", us)
        self.assertIn("ˈI am ", gb)
        self.assertIn("ˈIm ", gb)
        self.assertNotIn("Iɐm", gb)

    def test_ordinary_words_that_look_like_abbreviations_end_a_sentence(self):
        split = voice.sound.split_sentences
        for text in ("No. I won't go.", "He sat. Then she left.", "We saw the sun. It was red.", "Ask Ed. He knows.",
                     "We leave at 5 p.m. Be there.", "I met Smith Jr. The rest left.", "That was the last rep. Rest now."):
            with self.subTest(text=text):
                self.assertEqual(len(split(text)), 2)
                self.assertEqual(voice.sound._split_prosodic_clauses(text)[1::2].count("."), 2)
        for text in ("Take No. 5 to town.", "See Dr. Lee.", "Come on Sat. at noon.", "It opens at 5 p.m. on Friday.",
                     "Bring pens, paper, etc. to class.", "Born Jan. 3 in Rome.", "Gen. Hale spoke.", "Smith v. Jones was heard."):
            with self.subTest(text=text):
                self.assertEqual(split(text), [text])

    def test_quoted_sentences_get_their_own_cues(self):
        split = voice.sound.split_sentences
        self.assertEqual(split('“The door is locked.” “Try the window.”'),
                         ['“The door is locked.”', '“Try the window.”'])
        self.assertEqual(split('"Run!" she shouted. "The gate is open."'),
                         ['"Run!" she shouted.', '"The gate is open."'])
        self.assertEqual(split("„Die Tür ist zu.“ „Nimm das Fenster.“"), ["„Die Tür ist zu.“", "„Nimm das Fenster.“"])

    def test_split_sentences_and_phonemes_preserve_abbreviations_times_and_decimals(self):
        import shutil
        text = "Platform 14B departs at 06:45 with 3.14 tons. Did Dr. Patel meet Mr. J. Smith?"
        self.assertEqual(
            voice.sound.split_sentences(text),
            [
                "Platform 14B departs at 06:45 with 3.14 tons.",
                "Did Dr. Patel meet Mr. J. Smith?",
            ],
        )
        if not shutil.which("espeak-ng"):
            self.skipTest("espeak-ng not installed")
        ph1 = voice.sound._phonemes("Platform 14B departs at 06:45.", british=False)
        self.assertNotIn(":", ph1)
        ph2 = voice.sound._phonemes("Did Dr. Patel confirm?", british=False)
        self.assertNotIn(".", ph2)
        self.assertTrue(ph2.endswith("?"))

    def test_trim_speech_fragment_removes_excess_pad_and_preserves_silent_arrays(self):
        zeros = np.zeros(128, dtype=np.float32)
        np.testing.assert_array_equal(voice.sound._trim_speech_fragment(zeros, rate=24000), zeros)
        padded = np.zeros(24000, dtype=np.float32)
        padded[8000:14000] = 0.5 * np.sin(np.linspace(0.0, 40.0, 6000, dtype=np.float32))
        trimmed = voice.sound._trim_speech_fragment(padded, rate=24000, lead_ms=45.0, tail_ms=90.0)
        self.assertLess(len(trimmed), 6000 + round(24000 * 0.16))
        self.assertGreater(len(trimmed), 6000 + round(24000 * 0.10))
