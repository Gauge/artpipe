from contextlib import nullcontext
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock
import wave

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

from capabilities.voicefill import plan, run, worker
import main
import registry


def _make_word_burst(rate: int, seconds: float, freq_hz: float, amp: float) -> np.ndarray:
    n = int(round(rate * seconds))
    t = np.arange(n, dtype=np.float32) / float(rate)
    env = np.maximum(0.0, np.sin(np.pi * np.linspace(0.0, 1.0, n, dtype=np.float32))) ** 0.35
    sig = amp * env * (0.75 * np.sin(2.0 * np.pi * freq_hz * t) + 0.25 * np.sin(4.0 * np.pi * freq_hz * t))
    return sig.astype(np.float32)


def _write_test_recording(path: Path, rate: int = 24000, stereo: bool = True) -> tuple[bytes, dict]:
    """Build a synthetic 4-word stereo WAV with unique LSB background signature outside each word."""
    words = [
        ("check", 0.20, 0.55, 190.0, 0.28),
        ("channel", 0.65, 1.10, 220.0, 0.30),
        ("three", 1.22, 1.62, 260.0, 0.32),
        ("now", 1.76, 2.15, 180.0, 0.27),
    ]
    total_s = 2.40
    total_n = int(round(rate * total_s))
    # Deterministic non-zero integer background signature so bit-exactness checks every single sample
    idx = np.arange(total_n, dtype=np.int32)
    bg_l = ((idx * 17 + 5) % 19 - 9).astype(np.int16)
    bg_r = ((idx * 31 + 3) % 23 - 11).astype(np.int16)
    pcm = np.stack([bg_l, bg_r], axis=1) if stereo else bg_l[:, None]

    tokens = []
    for i, (word, t0, t1, f0, amp) in enumerate(words):
        a, b = int(round(t0 * rate)), int(round(t1 * rate))
        burst = _make_word_burst(rate, (b - a) / float(rate), f0, amp)
        if stereo:
            # Slight left pan (1.15 : 0.80) to verify stereo pan preservation too
            pcm[a:b, 0] = np.clip(pcm[a:b, 0].astype(np.int32) + np.rint(burst * 1.15 * 32767).astype(np.int32), -32768, 32767).astype(np.int16)
            pcm[a:b, 1] = np.clip(pcm[a:b, 1].astype(np.int32) + np.rint(burst * 0.80 * 32767).astype(np.int32), -32768, 32767).astype(np.int16)
        else:
            pcm[a:b, 0] = np.clip(pcm[a:b, 0].astype(np.int32) + np.rint(burst * 32767).astype(np.int32), -32768, 32767).astype(np.int16)
        tokens.append(
            {
                "index": i,
                "text": word,
                "norm": word,
                "start": t0,
                "end": t1,
                "confidence": 0.99,
                "status": "matched",
                "heard": word,
            }
        )

    raw_bytes = pcm.astype("<i2").tobytes()
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(pcm.shape[1])
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(raw_bytes)

    alignment = {
        "schema": "artpipe.transcriptalign.v1",
        "engine": "whisper",
        "unit": "word",
        "audio_seconds": total_s,
        "sample_rate": rate,
        "reference_text": "check channel three now",
        "transcribed_text": "check channel three now",
        "tokens": tokens,
        "mismatches": [],
    }
    return raw_bytes, alignment


class VoiceFillTests(unittest.TestCase):
    def test_plan_validates_and_guide_states_consent_rule(self):
        spec = registry.PLUGINS["voicefill"]
        self.assertNotIn("untested", spec)
        self.assertIn("Only voices whose owner agreed may be cloned", spec["doc"])
        self.assertEqual(len(plan.weights({}, [])), 16)
        self.assertEqual(plan.needs({"device": "cpu"}), {"group": "qwen-cpu"})
        self.assertEqual(plan.needs({"device": "cuda"}), {"group": "qwen-cuda"})

        with mock.patch("user_extensions.job_requirements", return_value=[]):
            planned = main.plan(
                main.validate(
                    {
                        "seed": 17,
                        "steps": [
                            {"id": "line", "kind": "voice", "text": "Check channel three now."},
                            {"id": "fix", "kind": "voicefill", "input": "@line", "find": "three", "replace": "seven"},
                        ],
                    }
                )
            )
        self.assertFalse(any("voicefill is untested." in w for w in planned.get("warnings", ())))

        for bad in (
            {"find": "  ", "replace": "seven"},
            {"find": "three", "replace": ""},
            {"find": "three", "replace": "seven", "language": "Klingon"},
            {"find": "three", "replace": "seven", "occurrence": 0},
            {"find": "three", "replace": "seven", "device": "mps"},
        ):
            with self.assertRaises(ValueError):
                plan.validate(bad)

    def test_word_and_phrase_replacement_keeps_outside_bytes_bit_exact_and_matches_level(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rec_path = root / "take.wav"
            orig_bytes, alignment = _write_test_recording(rec_path, rate=24000, stereo=True)
            align_path = root / "alignment.json"
            align_path.write_text(json.dumps(alignment), encoding="utf-8")

            # Stand-in voice returns a much quieter 16 kHz utterance ("seven" = 0.52s + 0.1s dead air each end)
            pad_zeros = np.zeros(1600, dtype=np.float32)
            core_standin = _make_word_burst(16000, 0.52, 245.0, 0.04)  # ~18 dB quieter than recording!
            standin_wave = np.concatenate([pad_zeros, core_standin, pad_zeros])

            dest = root / "out"
            dest.mkdir()
            with mock.patch.object(
                run,
                "synthesize_replacement",
                return_value=(standin_wave, 16000, 0.9412),
            ) as synth_mock:
                out_wav = run.run(
                    {
                        "input": str(rec_path),
                        "alignment": str(align_path),
                        "find": "channel three",
                        "replace": "sector seven",
                        "language": "English",
                        "device": "cpu",
                        "fade_ms": 15.0,
                        "pad_ms": 15.0,
                        "trim_db": -42.0,
                        "seed": 23,
                    },
                    dest,
                    Path,
                    None,
                )

            synth_mock.assert_called_once()
            self.assertEqual(synth_mock.call_args.kwargs["replace_text"], "sector seven")
            self.assertEqual(synth_mock.call_args.kwargs["transcript"], "check channel three now")

            report = json.loads((dest / "voicefill.json").read_text(encoding="utf-8"))
            self.assertTrue(report["outside_unchanged"])
            self.assertEqual(run.measure({}, out_wav), {"outside_unchanged": True})
            self.assertEqual(report["span"]["matched_text"], "channel three")

            # Direct byte-level verification on disk WAV
            with wave.open(str(out_wav), "rb") as wf:
                self.assertEqual((wf.getnchannels(), wf.getsampwidth(), wf.getframerate()), (2, 2, 24000))
                out_bytes = wf.readframes(wf.getnframes())

            frame_bytes = 4  # stereo 16-bit
            s0, s1 = report["replaced_input_frames"]
            _, new_s1 = report["replaced_output_frames"]
            self.assertGreater(s0, 0)
            self.assertLess(s1, report["input_frames"])
            self.assertEqual(out_bytes[: s0 * frame_bytes], orig_bytes[: s0 * frame_bytes])
            self.assertEqual(out_bytes[new_s1 * frame_bytes :], orig_bytes[s1 * frame_bytes :])

            # Verify quiet stand-in voice was boosted to match original recording's active RMS (+15..+20 dB)
            self.assertGreater(report["applied_gain_db"], 12.0)

            # Verify stereo pan ratio inside replaced span matches recording's left-heavy balance (1.15 : 0.80)
            mid_pcm = np.frombuffer(out_bytes[s0 * frame_bytes : new_s1 * frame_bytes], dtype="<i2").reshape(-1, 2)
            l_rms = float(np.sqrt(np.mean(mid_pcm[:, 0].astype(np.float64) ** 2)))
            r_rms = float(np.sqrt(np.mean(mid_pcm[:, 1].astype(np.float64) ** 2)))
            self.assertAlmostEqual(l_rms / r_rms, 1.15 / 0.80, delta=0.08)

    def test_occurrence_selects_second_match_and_missing_phrase_raises(self):
        tokens = [
            {"index": 0, "text": "red", "norm": "red", "start": 0.1, "end": 0.4, "heard": "red"},
            {"index": 1, "text": "key", "norm": "key", "start": 0.45, "end": 0.8, "heard": "key"},
            {"index": 2, "text": "red", "norm": "red", "start": 0.9, "end": 1.2, "heard": "red"},
            {"index": 3, "text": "door", "norm": "door", "start": 1.25, "end": 1.6, "heard": "door"},
        ]
        doc = {"unit": "word", "tokens": tokens}
        second = run.locate_target_span(doc, "red", occurrence=2, total_frames=32000, rate=16000, pad_ms=10.0)
        self.assertEqual(second["token_range"], [2, 3])
        self.assertGreaterEqual(second["start_s"], 0.8)

        with self.assertRaisesRegex(ValueError, "Could not find 'purple'"):
            run.locate_target_span(doc, "purple", occurrence=1, total_frames=32000, rate=16000)
        with self.assertRaisesRegex(ValueError, "only 2 match"):
            run.locate_target_span(doc, "red", occurrence=3, total_frames=32000, rate=16000)

    def test_locate_target_span_snaps_early_whisper_boundary_to_acoustic_closure(self):
        rate = 24000
        total_s = 2.0
        n = int(rate * total_s)
        audio = np.full((n, 1), 1e-4, dtype=np.float32)
        # True acoustic bursts:
        # "check": 0.20..0.48s, stop silence 0.48..0.52s
        # "three": 0.52..1.08s (vowel continues to 1.08s!), stop closure 1.08..1.12s
        # "before": 1.12..1.60s
        for a_s, b_s, f0 in ((0.20, 0.48, 190.0), (0.52, 1.08, 250.0), (1.12, 1.60, 210.0)):
            a, b = int(a_s * rate), int(b_s * rate)
            audio[a:b, 0] = _make_word_burst(rate, (b - a) / float(rate), f0, 0.30)

        # Whisper coarse timestamps place "three" end 160 ms early (at 0.92s instead of 1.10s!)
        doc = {
            "unit": "word",
            "tokens": [
                {"index": 0, "text": "check", "norm": "check", "start": 0.20, "end": 0.45, "heard": "check"},
                {"index": 1, "text": "three", "norm": "three", "start": 0.45, "end": 0.92, "heard": "3"},
                {"index": 2, "text": "before", "norm": "before", "start": 0.92, "end": 1.60, "heard": "before"},
            ],
        }
        span = run.locate_target_span(doc, "three", total_frames=n, rate=rate, samples_f32=audio)
        self.assertGreaterEqual(span["start_s"], 0.47)
        self.assertLessEqual(span["start_s"], 0.53)
        self.assertGreaterEqual(span["end_s"], 1.07)
        self.assertLessEqual(span["end_s"], 1.13)

    def test_locate_target_span_handles_vocal_fry_tail_wobble_and_early_preceding_vowel_split(self):
        rate = 24000
        n = int(rate * 2.4)
        audio = np.full((n, 1), 1e-4, dtype=np.float32)
        # Preceding word "outside" keeps loud vowel (-14 dB) through 0.78s, although Whisper set raw_start=0.58s!
        # True /p/ silent stop closure sits at 0.78..0.82s (-75 dB).
        # Target word "three" runs 0.82..1.30s (-15 dB), then decays with a minor -38 -> -33 dB vocal-fry wobble
        # at 1.32..1.38s (after Whisper raw_end=1.24s) before plunging into true pause silence at 1.39..1.65s.
        # Next word "before" actually starts speaking at 1.65..2.10s.
        audio[int(0.25 * rate) : int(0.78 * rate), 0] = _make_word_burst(rate, 0.53, 180.0, 0.32)
        audio[int(0.82 * rate) : int(1.28 * rate), 0] = _make_word_burst(rate, 0.46, 220.0, 0.30)
        t_dip = np.arange(int(0.05 * rate), dtype=np.float32) / rate
        audio[int(1.28 * rate) : int(1.33 * rate), 0] = 0.016 * np.sin(2.0 * np.pi * 150.0 * t_dip)
        t_fry = np.arange(int(0.05 * rate), dtype=np.float32) / rate
        audio[int(1.33 * rate) : int(1.38 * rate), 0] = 0.032 * np.sin(2.0 * np.pi * 140.0 * t_fry)
        audio[int(1.65 * rate) : int(2.10 * rate), 0] = _make_word_burst(rate, 0.45, 200.0, 0.28)
        doc = {
            "unit": "word",
            "tokens": [
                {"index": 0, "text": "outside", "norm": "outside", "start": 0.25, "end": 0.58, "heard": "outside"},
                {"index": 1, "text": "3", "norm": "3", "start": 0.58, "end": 1.24, "heard": "3"},
                {"index": 2, "text": "before", "norm": "before", "start": 1.24, "end": 2.10, "heard": "before"},
            ],
        }
        span = run.locate_target_span(doc, "three", total_frames=n, rate=rate, samples_f32=audio)
        self.assertGreaterEqual(span["start_s"], 0.77)
        self.assertLessEqual(span["start_s"], 0.83)
        self.assertGreaterEqual(span["end_s"], 1.38)
        self.assertLessEqual(span["end_s"], 1.49)

    def test_coarticulated_words_and_leading_silence_do_not_stutter_or_swallow_neighbors(self):
        rate = 24000
        n = int(rate * 2.0)
        audio = np.full((n, 1), 1e-4, dtype=np.float32)
        # 0.00..0.38s leading silence (lumped by Whisper into token 0 "The": 0.00..0.46s)
        # "The": 0.38..0.46s (-12 dB peak), coarticulated directly into "nor-": 0.46..0.60s
        # (gentle vowel slope without silence), internal fricative dip "-th-" at 0.60..0.66s (-34 dB),
        # "-ern relay": 0.66..1.10s, coarticulated into "opens": 1.10..1.55s (with internal stop at 1.24s).
        t_the = np.arange(int(0.08 * rate), dtype=np.float32) / rate
        audio[int(0.38 * rate) : int(0.46 * rate), 0] = 0.32 * np.sin(np.pi * np.linspace(0.05, 0.95, len(t_the))) * np.sin(2 * np.pi * 190 * t_the)
        t_nor = np.arange(int(0.14 * rate), dtype=np.float32) / rate
        # Gentle downhill slope from 0.28 -> 0.16 over "nor-", then deep internal fricative dip at 0.60..0.66s
        audio[int(0.46 * rate) : int(0.60 * rate), 0] = np.linspace(0.28, 0.16, len(t_nor), dtype=np.float32) * np.sin(2 * np.pi * 205 * t_nor)
        t_th = np.arange(int(0.06 * rate), dtype=np.float32) / rate
        audio[int(0.60 * rate) : int(0.66 * rate), 0] = 0.025 * np.sin(2 * np.pi * 320 * t_th)
        audio[int(0.66 * rate) : int(1.10 * rate), 0] = _make_word_burst(rate, 0.44, 210.0, 0.24)
        # Next word "opens" starts right at 1.10s with loud "o-" (1.10..1.22s) then internal "/p/" stop at 1.22..1.27s!
        t_o = np.arange(int(0.12 * rate), dtype=np.float32) / rate
        audio[int(1.10 * rate) : int(1.22 * rate), 0] = 0.25 * np.sin(2 * np.pi * 200 * t_o)
        audio[int(1.27 * rate) : int(1.55 * rate), 0] = _make_word_burst(rate, 0.28, 185.0, 0.22)

        doc = {
            "unit": "word",
            "tokens": [
                {"index": 0, "text": "The", "norm": "the", "start": 0.0, "end": 0.46, "heard": "The"},
                {"index": 1, "text": "northern", "norm": "northern", "start": 0.46, "end": 0.74, "heard": "northern"},
                {"index": 2, "text": "relay", "norm": "relay", "start": 0.74, "end": 1.10, "heard": "relay"},
                {"index": 3, "text": "opens", "norm": "opens", "start": 1.10, "end": 1.55, "heard": "opens"},
            ],
        }
        span = run.locate_target_span(doc, "northern relay", total_frames=n, rate=rate, samples_f32=audio)
        # Must NOT cut before "The"'s vowel peak (~0.42s), must NOT slide across "nor-" to 0.60s+,
        # and must NOT slide across "o-" of "opens" into "/p/" at 1.24s!
        self.assertGreaterEqual(span["start_s"], 0.43)
        self.assertLessEqual(span["start_s"], 0.49)
        self.assertGreaterEqual(span["end_s"], 1.07)
        self.assertLessEqual(span["end_s"], 1.13)

    def test_24bit_pcm_roundtrip_preserves_every_outside_byte(self):
        rng = np.random.default_rng(11)
        f32 = (0.25 * np.sin(np.linspace(0, 40.0, 2400, dtype=np.float32)))[:, None]
        raw24 = run.encode_pcm_bytes(f32, 3)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "in24.wav"
            with wave.open(str(p), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(3)
                wf.setframerate(24000)
                wf.writeframes(raw24)
            loaded_raw, loaded_f32, sr, ch, sw = run.read_pcm_raw(p)
            self.assertEqual((sr, ch, sw, loaded_raw), (24000, 1, 3, raw24))
            rep = (0.1 * rng.standard_normal(900)).astype(np.float32)
            out_raw, _, stats = run.splice_span(
                loaded_raw,
                loaded_f32,
                rate=24000,
                channels=1,
                sampwidth=3,
                s0=600,
                s1=1200,
                rep_wave_1d=rep,
                rep_rate=24000,
                fade_ms=5.0,
            )
            self.assertTrue(stats["outside_unchanged"])
            self.assertEqual(out_raw[: 600 * 3], raw24[: 600 * 3])
            new_s1 = stats["replaced_output_frames"][1]
            self.assertEqual(out_raw[new_s1 * 3 :], raw24[1200 * 3 :])

    def test_worker_clones_from_input_recording_with_qwen3_tts_base(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dtype = {"bfloat16": object(), "float32": object()}
            torch = mock.Mock(**dtype)
            torch.inference_mode.return_value = nullcontext()
            torch.cuda.is_available.return_value = True
            torch.cosine_similarity.return_value.item.return_value = 0.912345
            reader = mock.Mock(return_value=(np.ones((400, 2), dtype=np.float32) * 0.25, 24000))
            model_cls = mock.Mock()
            model = model_cls.from_pretrained.return_value
            prompt = [types.SimpleNamespace(ref_spk_embedding=mock.Mock())]
            model.create_voice_clone_prompt.return_value = prompt
            synth_wave = np.linspace(-0.2, 0.2, 320, dtype=np.float32)
            model.generate_voice_clone.return_value = ([synth_wave], 24000)

            with (
                mock.patch.dict(
                    sys.modules,
                    {
                        "torch": torch,
                        "soundfile": types.SimpleNamespace(read=reader),
                        "qwen_tts": types.SimpleNamespace(Qwen3TTSModel=model_cls),
                    },
                ),
                mock.patch.object(worker, "runtime_home", root),
                mock.patch.object(worker.capacity, "threads", return_value=2),
                mock.patch.object(worker, "render_lock", return_value=nullcontext()),
                mock.patch.object(worker.comfy_server, "make_room", return_value=8192),
            ):
                res = worker.synthesize_one(
                    {
                        "path": str(root / "take.wav"),
                        "transcript": "check channel three now",
                        "replace": "sector seven",
                        "language": "English",
                        "device": "cuda",
                        "seed": 19,
                    },
                    root,
                )
            self.assertEqual(res, {"sample_rate": 24000, "frames": 320, "similarity": 0.91234})
            model_cls.from_pretrained.assert_called_once_with(
                str(root / "models/voice/base"),
                local_files_only=True,
                dtype=dtype["bfloat16"],
                device_map="cuda:0",
                attn_implementation="sdpa",
            )
            model.generate_voice_clone.assert_called_once_with(
                text="sector seven.",
                language="English",
                voice_clone_prompt=prompt,
            )

    def test_splice_span_does_not_leak_deleted_phrase_consonants_across_fade(self):
        rate = 24000
        orig = np.zeros((2400, 1), dtype=np.float32)
        # Deleted span [600:1400] contains a loud 2000 Hz buzz; replacement is a pure 250 Hz tone.
        t_del = np.arange(800, dtype=np.float32) / rate
        orig[600:1400, 0] = 0.6 * np.sin(2.0 * np.pi * 2000.0 * t_del)
        orig_raw = run.encode_pcm_bytes(orig, 2)
        t_rep = np.arange(1000, dtype=np.float32) / rate
        rep = (0.3 * np.sin(2.0 * np.pi * 250.0 * t_rep)).astype(np.float32)
        _, spliced, stats = run.splice_span(
            orig_raw,
            orig,
            rate=rate,
            channels=1,
            sampwidth=2,
            s0=600,
            s1=1400,
            rep_wave_1d=rep,
            rep_rate=rate,
            fade_ms=20.0,
            trim_db=-60.0,
        )
        self.assertTrue(stats["outside_unchanged"])
        # FFT over the 20 ms fade-in window must have negligible 2000 Hz deleted-word energy.
        fade_n = stats["fade_frames"]
        spec = np.abs(np.fft.rfft(spliced[:fade_n, 0]))
        freqs = np.fft.rfftfreq(fade_n, d=1.0 / rate)
        hi_energy = float(np.max(spec[freqs >= 1500.0]))
        lo_energy = float(np.max(spec[freqs <= 600.0]))
        self.assertLess(hi_energy, 0.08 * lo_energy)


if __name__ == "__main__":
    unittest.main()
