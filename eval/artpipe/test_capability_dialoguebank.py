"""Fast invariant tests for the dialoguebank capability (no live TTS weights required)."""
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
import main
import execution
import installation
from capabilities.dialoguebank import plan as db_plan
from capabilities.dialoguebank import run as db_run
from runs import Run


def _write_wav(path, samples, rate=48000):
    pcm = np.clip(np.rint(samples * 32767.0), -32767, 32767).astype("<i2")
    with wave.open(str(path), "wb") as out:
        out.setparams((1, 2, rate, 0, "NONE", ""))
        out.writeframes(pcm.tobytes())


def _tone(seconds, *, lead_s=0.05, tail_s=0.08, amp=0.4, rate=48000):
    total = int(round(seconds * rate))
    buf = np.zeros(total, dtype=np.float64)
    a = int(round(lead_s * rate))
    b = max(a + 1, total - int(round(tail_s * rate)))
    t = np.arange(b - a) / rate
    buf[a:b] = amp * np.sin(2.0 * math.pi * 440.0 * t)
    return buf


def _square(seconds, amp, rate=48000):
    """Alternating constant-magnitude samples, so every analysis frame reads the same RMS."""
    buf = np.full(int(round(seconds * rate)), amp, dtype=np.float64)
    buf[1::2] = -amp
    return buf


class DialogueBankTests(unittest.TestCase):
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
        self.enterContext(mock.patch.object(main, "ROOT", self.tree))
        self.enterContext(mock.patch.object(main, "OUT", self.home / "output/artpipe"))
        self.enterContext(mock.patch.object(main, "locks", return_value=[]))
        self.enterContext(mock.patch.object(main.profiles, "weight_rows", return_value=[]))
        self.enterContext(mock.patch.object(execution, "fingerprint", return_value={"code": "1"}))
        self.enterContext(mock.patch.object(installation.Plan, "require", return_value=None))
        self.enterContext(contextlib.redirect_stderr(io.StringIO()))

    def test_plan_validation_and_dependencies(self):
        job = main.plan({
            "goal": "dialoguebank",
            "speakers": {"a": {"voice": "af_heart"}},
            "lines": [{"id": "l1", "speaker": "a", "text": "Ready."}],
        })
        self.assertEqual(job["needs"], ["kokoro"])

        directed = main.plan({
            "goal": "dialoguebank",
            "speakers": {"a": {"voice": "af_heart", "qwen_voice": "Ryan"}},
            "lines": [{"id": "l1", "speaker": "a", "locale": "ja-JP", "text": "準備完了。", "direction": "Calm."}],
        })
        self.assertEqual(directed["needs"], ["qwen-auto"])

        with self.assertRaisesRegex(ValueError, "unknown speaker"):
            main.plan({"goal": "dialoguebank", "speakers": {"a": {"voice": "af_heart"}},
                       "lines": [{"id": "l1", "speaker": "missing", "text": "Hi."}]})
        with self.assertRaisesRegex(ValueError, "duplicate line id"):
            main.plan({"goal": "dialoguebank", "lines": [
                {"id": "dup", "text": "One."}, {"id": "dup", "text": "Two."}
            ]})
        with self.assertRaisesRegex(ValueError, "either script or inline lines"):
            main.plan({"goal": "dialoguebank"})

    def test_placeholder_extraction_and_substitution(self):
        tokens, issues = db_run.extract_placeholders("Hello {player}, found {count:d} %s items.")
        self.assertEqual([k for _, _, k in tokens], ["player", "count", "pos_0"])
        self.assertEqual(issues, [])
        rendered, unresolved = db_run.substitute_placeholders(
            "Hello {player}, found {count:d} %s items.", tokens, {"player": "Nova", "0": "gold"}
        )
        self.assertIn("Nova", rendered)
        self.assertIn("gold", rendered)
        self.assertEqual(len(unresolved), 1)
        self.assertEqual(unresolved[0]["key"], "count")

        _, bad = db_run.extract_placeholders("Broken {unclosed and {} tag")
        self.assertTrue(any(i["code"] == "malformed_placeholder" for i in bad))

    def test_malformed_brace_details_name_the_problem(self):
        cases = [
            ("oops}", ["unmatched closing brace"]),
            ("{oops", ["unclosed opening brace"]),
            ("{} now", ["empty brace placeholder {}"]),
            ("say {hi there}", ["invalid placeholder {hi there}"]),
            ("{a{b}", ["nested brace in text", "unclosed opening brace"]),
        ]
        for text, details in cases:
            with self.subTest(text=text):
                _, issues = db_run.extract_placeholders(text)
                self.assertEqual([(i["code"], i["detail"]) for i in issues],
                                 [("malformed_placeholder", d) for d in details])

    def test_an_escaped_double_brace_is_masked_not_removed(self):
        # The escaped "}}" stands for a literal character, so a brace span crossing it is not a
        # placeholder: it stays malformed instead of turning into a substitutable {a}.
        tokens, issues = db_run.extract_placeholders("{a}}}")
        self.assertEqual(tokens, [])
        self.assertEqual([i["code"] for i in issues], ["malformed_placeholder"])

    def test_named_printf_placeholder_is_replaced_by_its_value(self):
        text = "%(hero_name)s arrives"
        tokens, _ = db_run.extract_placeholders(text)
        rendered, unresolved = db_run.substitute_placeholders(text, tokens, {"hero_name": "Nova"})
        self.assertEqual(rendered, "Nova arrives")
        self.assertEqual(unresolved, [])

    def test_unresolved_named_printf_keeps_a_readable_key(self):
        text = "%(guild_name)s arrives"
        tokens, _ = db_run.extract_placeholders(text)
        rendered, unresolved = db_run.substitute_placeholders(text, tokens, {})
        self.assertEqual(rendered, "guild name arrives")
        self.assertEqual(unresolved, [{"code": "unresolved_placeholder", "key": "guild_name",
                                       "detail": "no substitution value supplied for %(guild_name)s"}])

    def test_unresolved_brace_placeholder_keeps_a_readable_key(self):
        text = "{user.display_name} joins"
        tokens, _ = db_run.extract_placeholders(text)
        rendered, unresolved = db_run.substitute_placeholders(text, tokens, {})
        self.assertEqual(rendered, "user display name joins")
        self.assertEqual(unresolved, [{"code": "unresolved_placeholder", "key": "user.display_name",
                                       "detail": "no substitution value supplied for {user.display_name}"}])

    def test_unresolved_positional_placeholder_is_numbered_from_one(self):
        text = "%s and %s"
        tokens, _ = db_run.extract_placeholders(text)
        rendered, unresolved = db_run.substitute_placeholders(text, tokens, {})
        self.assertEqual(rendered, "value 1 and value 2")
        self.assertEqual(unresolved, [
            {"code": "unresolved_placeholder", "key": "pos_0",
             "detail": "no substitution value supplied for positional %s"},
            {"code": "unresolved_placeholder", "key": "pos_1",
             "detail": "no substitution value supplied for positional %s"}])

    def test_cold_start_and_clipped_ending_detection(self):
        clean_wav = self.tree / "clean.wav"
        _write_wav(clean_wav, _tone(0.6, lead_s=0.04, tail_s=0.08))
        qa_clean = db_run.analyze_line_audio(clean_wav, [{"start": 0.0, "end": 0.6, "text": "Clean."}], "Clean.")
        self.assertFalse(qa_clean["cold_start_dead_air"])
        self.assertTrue(qa_clean["audioqa_reused"])
        self.assertIsInstance(qa_clean["integrated_lufs"], float)
        self.assertIsInstance(qa_clean["true_peak_dbtp"], float)
        self.assertFalse(qa_clean["cold_start_abrupt"])
        self.assertFalse(qa_clean["clipped_ending"])
        self.assertEqual(qa_clean["cue_issues"], [])

        dead_air_wav = self.tree / "dead_air.wav"
        _write_wav(dead_air_wav, _tone(0.8, lead_s=0.35, tail_s=0.08))
        qa_dead = db_run.analyze_line_audio(dead_air_wav, [{"start": 0.0, "end": 0.8, "text": "Late."}], "Late.")
        self.assertTrue(qa_dead["cold_start_dead_air"])
        self.assertGreater(qa_dead["leading_silence_ms"], 300.0)

        clipped_wav = self.tree / "clipped.wav"
        _write_wav(clipped_wav, _tone(0.5, lead_s=0.0, tail_s=0.0))
        qa_clip = db_run.analyze_line_audio(clipped_wav, [{"start": 0.0, "end": 0.5, "text": "Clip."}], "Clip.")
        self.assertTrue(qa_clip["cold_start_abrupt"])
        self.assertTrue(qa_clip["clipped_ending"])

    def test_onset_and_trailing_silence_follow_the_frame_grid(self):
        wav = self.tree / "grid.wav"
        # 10 ms frames on a 5 ms hop: audio from 40 ms is first caught by the frame that starts
        # at 35 ms, and the last frame still holding audio ends at 525 ms of the 600 ms clip.
        _write_wav(wav, _tone(0.6, lead_s=0.04, tail_s=0.08))
        qa = db_run.analyze_line_audio(wav, [{"start": 0.0, "end": 0.6, "text": "Grid."}], "Grid.")
        self.assertEqual(qa["leading_silence_ms"], 35.0)
        self.assertEqual(qa["trailing_silence_ms"], 75.0)

    def test_audio_starting_one_frame_in_is_not_an_abrupt_cold_start(self):
        wav = self.tree / "onset.wav"
        # Audio from 11 ms lands in the second frame, so the measured onset is 5.0 ms: past the
        # cutoff for an abrupt cold start, even though the opening window already carries tone.
        _write_wav(wav, _tone(0.6, lead_s=0.011, tail_s=0.08))
        qa = db_run.analyze_line_audio(wav, [{"start": 0.0, "end": 0.6, "text": "Onset."}], "Onset.")
        self.assertEqual(qa["leading_silence_ms"], 5.0)
        self.assertFalse(qa["cold_start_abrupt"])

    def test_a_line_that_stops_fifteen_ms_early_is_not_clipped(self):
        wav = self.tree / "early.wav"
        # The last frame holding audio ends 15 ms before the end, and the ending window stays
        # below -24 dBFS, so neither clause of the clipped-ending test fires.
        _write_wav(wav, _tone(0.5, lead_s=0.04, tail_s=1000 / 48000, amp=0.05))
        qa = db_run.analyze_line_audio(wav, [{"start": 0.0, "end": 0.5, "text": "Fading."}], "Fading.")
        self.assertEqual(qa["trailing_silence_ms"], 15.0)
        self.assertFalse(qa["clipped_ending"])

    def test_a_silent_line_reports_the_whole_clip_as_leading_silence(self):
        wav = self.tree / "silent.wav"
        _write_wav(wav, np.zeros(2880))
        qa = db_run.analyze_line_audio(wav, [{"start": 0.0, "end": 0.06, "text": "Hush."}], "Hush.")
        self.assertEqual(qa["leading_silence_ms"], 60.0)
        self.assertEqual(qa["trailing_silence_ms"], 0.0)
        self.assertIsNone(qa["active_rms_dbfs"])

    def test_a_line_below_the_silence_threshold_has_no_active_audio(self):
        wav = self.tree / "murmur.wav"
        # -45.5 dBFS sits just under the -45 dBFS default threshold, so no frame is active.
        _write_wav(wav, _square(0.05, 10 ** (-45.5 / 20.0)))
        qa = db_run.analyze_line_audio(wav, [{"start": 0.0, "end": 0.05, "text": "Murmur."}], "Murmur.")
        self.assertIsNone(qa["active_rms_dbfs"])
        self.assertEqual(qa["leading_silence_ms"], 50.0)

    def test_a_clip_shorter_than_one_frame_has_no_active_frame(self):
        wav = self.tree / "blip.wav"
        # 500 samples: the blip falls after the last whole 10 ms frame, so no frame is active.
        _write_wav(wav, np.concatenate([np.zeros(480), np.full(20, 0.4)]))
        qa = db_run.analyze_line_audio(wav, [{"start": 0.0, "end": 0.01, "text": "Blip."}], "Blip.")
        self.assertIsNone(qa["active_rms_dbfs"])

    def test_a_constant_level_line_measures_the_same_level_in_every_window(self):
        wav = self.tree / "level.wav"
        _write_wav(wav, _square(0.5, 0.25))
        qa = db_run.analyze_line_audio(wav, [{"start": 0.0, "end": 0.5, "text": "Level."}], "Level.")
        self.assertEqual(qa["initial_rms_dbfs"], -12.04)
        self.assertEqual(qa["ending_rms_dbfs"], -12.04)
        self.assertEqual(qa["active_rms_dbfs"], -12.04)

    def test_a_clip_shorter_than_a_measurement_window_reports_no_level(self):
        wav = self.tree / "tick.wav"
        # 48 samples: neither the opening window nor the ending window fits inside the clip.
        _write_wav(wav, np.zeros(48))
        qa = db_run.analyze_line_audio(wav, [{"start": 0.0, "end": 0.001, "text": "Tick."}], "Tick.")
        self.assertIsNone(qa["initial_rms_dbfs"])
        self.assertIsNone(qa["ending_rms_dbfs"])

    def test_cue_validation_names_each_problem(self):
        wav = self.tree / "cues.wav"
        _write_wav(wav, _tone(0.5, lead_s=0.04, tail_s=0.08))
        cases = [
            ([], ["missing_cues"]),
            ([{"start": 0.0, "end": 0.5, "text": "a"},
              {"start": "0.1", "end": 0.2, "text": "b"}], ["cue_1_non_finite"]),
            ([{"start": 0.0, "end": 0.5, "text": "a"},
              {"start": float("nan"), "end": 0.2, "text": "b"}], ["cue_1_non_finite"]),
            ([{"start": 0.0, "end": 4.0, "text": "a"}], ["cue_0_exceeds_audio"]),
        ]
        for cues, expected in cases:
            with self.subTest(cues=cues):
                qa = db_run.analyze_line_audio(wav, cues, "Text.")
                self.assertEqual(qa["cue_issues"], expected)

    def test_cue_drift_is_the_gap_between_the_last_cue_and_the_clip(self):
        wav = self.tree / "drift.wav"
        # 2401 samples, so the clip is 50.0208 ms long and the drift keeps a third decimal.
        _write_wav(wav, _tone(2401 / 48000, lead_s=0.005, tail_s=0.005))
        qa = db_run.analyze_line_audio(wav, [{"start": 0.0, "end": 0.05, "text": "Gap."}], "Gap.")
        self.assertEqual(qa["cue_drift_ms"], 0.02)
        qa_no_end = db_run.analyze_line_audio(wav, [{"start": 0.0, "text": "Gap."}], "Gap.")
        self.assertEqual(qa_no_end["cue_drift_ms"], 50.02)

    def test_end_to_end_run_and_gates(self):
        self.enterContext(mock.patch.object(main.probe, "nvidia", return_value=[{"name": "GPU", "type": "cuda", "vram_mib": 16384}]))
        def fake_voice(vstep, dest, resolve, render):
            wav = Path(dest) / "voice.wav"
            tail = 0.0 if "CLIP" in vstep["text"] else 0.08
            _write_wav(wav, _tone(0.5, lead_s=0.04, tail_s=tail))
            (Path(dest) / "cues.json").write_text(
                json.dumps([{"start": 0.0, "end": 0.5, "text": vstep["text"]}]), encoding="utf-8"
            )
            return wav

        with mock.patch.object(db_run.voice_run, "run", side_effect=fake_voice):
            res = main.run({
                "steps": [
                    {
                        "id": "bank",
                        "kind": "dialoguebank",
                        "seed": 17,
                        "speakers": {"hero": {"voice": "af_heart", "locales": {"ja-JP": {"voice": "Ono_Anna"}}}},
                        "placeholder_values": {"item": "key"},
                        "lines": [
                            {"id": "found_01", "speaker": "hero", "locale": "en-US", "text": "Found {item}."},
                            {"id": "found_01", "speaker": "hero", "locale": "ja-JP", "text": "{item}を見つけた。"},
                        ],
                        "subtitle_format": "vtt",
                        "max_placeholder_errors": 0,
                        "max_clipped_endings": 0,
                    },
                    {"id": "subs", "kind": "subtitles", "input": "@bank/cues.json", "format": "srt"},
                ]
            })
            run = Run(self.tree, res["manifest"], self.home)
            report = json.loads(run.verified("bank").read_text(encoding="utf-8"))
            self.assertEqual(report["summary"]["line_count"], 2)
            self.assertEqual(report["summary"]["placeholder_errors"], 0)
            self.assertEqual(report["summary"]["clipped_endings"], 0)
            self.assertTrue((run.verified("bank").parent / "lines/en-US/found_01.vtt").is_file())
            self.assertTrue(run.verified("subs").read_text(encoding="utf-8").startswith("1\n"))

            # Cross-locale placeholder mismatch must trip max_placeholder_errors=0.
            with self.assertRaisesRegex(RuntimeError, "placeholder_errors"):
                main.run({
                    "goal": "dialoguebank",
                    "lines": [
                        {"id": "mismatch_01", "locale": "en-US", "text": "Take {item} now."},
                        {"id": "mismatch_01", "locale": "ja-JP", "text": "今すぐ取って。"},
                    ],
                    "placeholder_values": {"item": "lantern"},
                    "max_placeholder_errors": 0,
                })

            # Clipped ending must trip max_clipped_endings=0.
            with self.assertRaisesRegex(RuntimeError, "clipped_endings"):
                main.run({
                    "goal": "dialoguebank",
                    "lines": [{"id": "cut_01", "text": "CLIP end"}],
                    "max_clipped_endings": 0,
                })


class LinePlanTests(unittest.TestCase):
    """Resolver invariants for capabilities.dialoguebank.plan (pure, no runtime or audio)."""

    LOCALE_LANGUAGES = {
        "en": "English", "ja": "Japanese", "jp": "Japanese", "ko": "Korean", "kr": "Korean",
        "zh": "Chinese", "es": "Spanish", "fr": "French", "de": "German", "it": "Italian",
        "pt": "Portuguese", "ru": "Russian", "auto": "Auto",
    }

    def resolve(self, line, speakers=None, defaults=None):
        return db_plan.resolve_line_plan(line, speakers or {}, defaults or {})

    def test_locale_code_maps_to_its_language(self):
        for code, language in self.LOCALE_LANGUAGES.items():
            with self.subTest(locale=code):
                self.assertEqual(db_plan.locale_to_language(code), language)
                self.assertEqual(db_plan.locale_to_language(code + "-XX"), language)

    def test_route_advertises_the_locale_codes_it_resolves(self):
        self.assertEqual(sorted(self.LOCALE_LANGUAGES), db_plan.route()["locales"])

    def test_step_locale_applies_to_lines_without_one(self):
        entry = self.resolve({"id": "l1", "text": "Ready."}, defaults={"locale": "ja-JP"})
        self.assertEqual(entry["locale"], "ja-JP")
        self.assertEqual(entry["voice_step"]["language"], "Japanese")

    def test_blank_text_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "text must be nonempty string"):
            self.resolve({"id": "l1", "text": "   "})

    def test_invalid_locale_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "invalid locale"):
            self.resolve({"id": "l1", "text": "Ready.", "locale": "not a locale"})

    def test_blank_speaker_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "speaker must be nonempty string"):
            self.resolve({"id": "l1", "text": "Ready.", "speaker": "  "}, {"hero": {"voice": "af_heart"}})

    def test_speaker_locales_must_be_an_object(self):
        with self.assertRaisesRegex(ValueError, "locales must be an object"):
            self.resolve({"id": "l1", "text": "Ready.", "speaker": "hero"},
                         {"hero": {"locales": ["ja-JP"]}})

    def test_locale_settings_must_be_an_object(self):
        with self.assertRaisesRegex(ValueError, "locale 'en-US' must be an object"):
            self.resolve({"id": "l1", "text": "Ready.", "speaker": "hero", "locale": "en-US"},
                         {"hero": {"locales": {"en-US": "calm"}}})

    def test_locale_settings_may_key_on_the_bare_language(self):
        entry = self.resolve({"id": "l1", "text": "Ready.", "speaker": "hero", "locale": "en-US"},
                             {"hero": {"locales": {"en": {"instruction": "Soft."}}}})
        self.assertEqual(entry["direction"], "Soft.")

    def test_explicit_language_wins_over_the_locale(self):
        entry = self.resolve({"id": "l1", "text": "Ready.", "locale": "en-US", "language": "Japanese"})
        self.assertEqual(entry["voice_step"]["language"], "Japanese")

    def test_direction_parts_are_stripped_and_joined_with_a_space(self):
        entry = self.resolve({"id": "l1", "text": "Ready.", "speaker": "hero", "instruction": " Calm. "},
                             {"hero": {"instruction": "Warm.", "locales": {"en-US": {"instruction": "Soft."}}}})
        self.assertEqual(entry["direction"], "Warm. Soft. Calm.")

    def test_line_voice_is_taken_from_the_line(self):
        entry = self.resolve({"id": "l1", "text": "Ready.", "voice": "am_michael"})
        self.assertEqual(entry["voice_step"]["voice"], "am_michael")
        self.assertEqual(entry["voice_step"]["engine"], "kokoro")

    def test_explicit_engine_is_honoured(self):
        entry = self.resolve({"id": "l1", "text": "Ready.", "engine": "qwen"})
        self.assertEqual(entry["voice_step"]["engine"], "qwen")

    def test_unknown_engine_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "engine must be kokoro or qwen"):
            self.resolve({"id": "l1", "text": "Ready.", "engine": "elevenlabs"})

    def test_direction_selects_the_qwen_engine(self):
        entry = self.resolve({"id": "l1", "text": "Ready.", "locale": "en-US", "direction": "Calm."})
        self.assertEqual(entry["voice_step"]["engine"], "qwen")

    def test_instruction_is_carried_into_the_voice_step(self):
        entry = self.resolve({"id": "l1", "text": "Ready.", "direction": "Calm."})
        self.assertEqual(entry["voice_step"]["instruction"], "Calm.")
        self.assertNotIn("instruction", self.resolve({"id": "l2", "text": "Ready."})["voice_step"])

    def test_named_voice_is_not_replaced_by_the_qwen_default(self):
        on_line = self.resolve({"id": "l1", "text": "Ready.", "locale": "ja-JP", "voice": "af_heart"})
        self.assertEqual(on_line["voice_step"]["voice"], "af_heart")
        on_locale = self.resolve({"id": "l2", "text": "Ready.", "speaker": "hero", "locale": "ja-JP"},
                                 {"hero": {"locales": {"ja-JP": {"voice": "af_heart"}}}})
        self.assertEqual(on_locale["voice_step"]["voice"], "af_heart")

    def test_directed_line_cannot_discard_a_speaker_setting(self):
        lines = [{"id": "one", "speaker": "a", "text": "Hello."},
                 {"id": "two", "speaker": "a", "text": "Hello!", "direction": "Quietly."}]
        for profile, error in (({"speed": 1.2}, "pace"),
                               ({"locales": {"en-US": {"speed": 0.9}}}, "pace"),
                               ({"voice": "am_fenrir"}, "voice"),
                               ({"engine": "kokoro"}, "qwen")):
            with self.subTest(profile=profile), self.assertRaisesRegex(ValueError, error):
                db_plan.validate_bank_spec({"a": profile}, lines, {})

    def test_explicit_qwen_engine_uses_its_named_voice(self):
        lines = [{"id": "one", "speaker": "a", "text": "Hello."}]
        speakers = {"a": {"voice": "af_heart", "qwen_voice": "Vivian", "engine": "qwen"}}
        entry, = db_plan.validate_bank_spec(speakers, lines, {})
        self.assertEqual(entry["voice_step"]["voice"], "Vivian")

    def test_qwen_voice_comes_from_the_speaker_profile_or_the_default(self):
        unnamed = self.resolve({"id": "l1", "text": "Ready.", "speaker": "hero", "locale": "ja-JP"},
                               {"hero": {"voice": "af_heart"}})
        self.assertEqual(unnamed["voice_step"]["voice"], "af_heart")
        named = self.resolve({"id": "l2", "text": "Ready.", "speaker": "hero", "locale": "ja-JP"},
                             {"hero": {"voice": "af_heart", "qwen_voice": "Ono_Anna"}})
        self.assertEqual(named["voice_step"]["voice"], "Ono_Anna")
        only_qwen = self.resolve({"id": "l3", "text": "Ready.", "speaker": "hero"},
                                 {"hero": {"qwen_voice": "Ono_Anna"}})
        self.assertEqual(only_qwen["voice_step"]["voice"], "Ono_Anna")

    def test_british_locale_defaults_to_the_british_voice(self):
        entry = self.resolve({"id": "l1", "text": "Ready.", "locale": "en-GB"})
        self.assertEqual(entry["voice_step"]["voice"], "bf_emma")

    def test_kokoro_speed_is_carried_only_when_set(self):
        self.assertEqual(self.resolve({"id": "l1", "text": "Ready.", "speed": 1.2})["voice_step"]["speed"], 1.2)
        self.assertNotIn("speed", self.resolve({"id": "l2", "text": "Ready."})["voice_step"])

    def test_qwen_speed_is_taken_from_the_line(self):
        entry = self.resolve({"id": "l1", "text": "Ready.", "locale": "ja-JP", "speed": 0.9})
        self.assertEqual(entry["voice_step"]["speed"], 0.9)

    def test_qwen_device_is_carried(self):
        entry = self.resolve({"id": "l1", "text": "Ready.", "locale": "ja-JP", "device": "cuda"})
        self.assertEqual(entry["voice_step"]["device"], "cuda")

    def test_plain_line_resolves_to_a_default_kokoro_step(self):
        entry = self.resolve({"id": "l1", "text": "Ready."})
        self.assertEqual(entry["id"], "l1")
        self.assertEqual(entry["locale"], "en-US")
        self.assertEqual(entry["voice_step"], {"kind": "voice", "engine": "kokoro", "text": "Ready.",
                                               "voice": "af_heart", "language": "English"})

    def test_the_plan_names_the_voices_it_picked_and_the_script_locale_counts(self):
        speakers = {"mara": {"voice": "af_bella"}, "tom": {}}
        lines = [{"id": "l1", "speaker": "mara", "text": "Ready."}, {"id": "l2", "speaker": "tom", "text": "Go."},
                 {"id": "l3", "speaker": "tom", "text": "Go!", "direction": "Shouted."}]
        def all_warnings():
            return main.plan({"goal": "dialoguebank", "speakers": speakers, "lines": lines}).get("warnings", ())
        def notes():
            return [note for note in all_warnings() if "voices picked" in note]

        # Qwen can speak both l2 and l3 for tom, so tom keeps one voice across both lines.
        resolved = db_plan.validate_bank_spec(speakers, lines, {})
        self.assertEqual(resolved[1]["voice_step"]["engine"], "qwen")
        self.assertEqual(resolved[2]["voice_step"]["engine"], "qwen")
        self.assertEqual(resolved[1]["voice_step"]["voice"], resolved[2]["voice_step"]["voice"])
        note, = notes()
        self.assertIn(f"tom {resolved[1]['voice_step']['voice']} (qwen)", note)
        self.assertNotIn("kokoro", note)
        self.assertNotIn("mara", note)
        self.assertFalse(any("no single engine" in w for w in all_warnings()))

        # When caller pins a Kokoro voice on tom while l3 needs Qwen direction, no single engine can speak all lines.
        speakers["tom"] = {"voice": "am_fenrir", "qwen_voice": "Ryan"}
        self.assertEqual(notes(), [])
        split_warn = [w for w in all_warnings() if "no single engine can speak all lines with one voice" in w]
        self.assertEqual(len(split_warn), 1)
        self.assertIn("tom gets am_fenrir (kokoro) in l2 and Ryan (qwen) in l3", split_warn[0])

        # Same when line l2 uses Kokoro-only speed while l3 uses Qwen direction (with no voices named).
        speakers["tom"] = {}
        lines_conflict = [{"id": "l1", "speaker": "mara", "text": "Ready."},
                          {"id": "l2", "speaker": "tom", "text": "Go.", "speed": 1.2},
                          {"id": "l3", "speaker": "tom", "text": "Go!", "direction": "Shouted."}]
        conflict_plan = main.plan({"goal": "dialoguebank", "speakers": speakers, "lines": lines_conflict})
        conflict_warns = conflict_plan.get("warnings", ())
        self.assertTrue(any("no single engine can speak all lines with one voice: tom gets" in w for w in conflict_warns))

        import registry
        with tempfile.TemporaryDirectory() as tmp:
            step = registry.normalize({"kind": "dialoguebank", "script": str(Path(tmp) / "s.json")})
            self.assertIn("not written yet", str(db_plan.plan_notes(step)))
            script = {"locale": "ja-JP", "lines": [{"id": "l1", "text": "準備完了。"}]}
            Path(step["script"]).write_bytes((json.dumps(script, ensure_ascii=False) + "\r\n").encode("utf-8-sig"))
            self.assertEqual(db_run._load_bank_inputs(step, Path)[1], script["lines"])
            self.assertIn("lines without a speaker", str(db_plan.plan_notes(step)))
            self.assertIn("(qwen)", str(db_plan.plan_notes(step)))
        lines = [{"id": "l1", "text": "Ready."}]
        for step, doc, locale in (({}, {"engine": ""}, "en-US"), ({}, {"locale": "de-DE"}, "de-DE"), ({"locale": "es-ES"}, {"locale": "de-DE"}, "es-ES")):
            entry, = db_plan.validate_bank_spec(*db_plan.bank_inputs(step, {"lines": lines, **doc}))
            self.assertEqual(entry["locale"], locale)

    def test_speaker_profile_locale_and_distinct_default_voices(self):
        speakers = {
            "captain": {"locale": "en-GB"},
            "scout": {"locale": "en-US"},
            "guard": {},
            "courier": {},
        }
        c_entry = self.resolve({"id": "l1", "speaker": "captain", "text": "Report."}, speakers)
        s_entry = self.resolve({"id": "l2", "speaker": "scout", "text": "Copy."}, speakers)
        g_entry = self.resolve({"id": "l3", "speaker": "guard", "text": "Halt."}, speakers)
        k_entry = self.resolve({"id": "l4", "speaker": "courier", "text": "Sealed."}, speakers)
        self.assertEqual(c_entry["locale"], "en-GB")
        self.assertEqual(c_entry["voice_step"]["voice"], "bf_emma")
        self.assertEqual(s_entry["locale"], "en-US")
        self.assertEqual(
            len({s_entry["voice_step"]["voice"], g_entry["voice_step"]["voice"], k_entry["voice_step"]["voice"]}),
            3,
        )


if __name__ == "__main__":
    unittest.main()
