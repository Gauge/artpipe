import json
import sys
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import registry
import vid2sheet
from capabilities.videoexport import plan, run


class VideoexportTests(unittest.TestCase):
    def test_inherited_rate_that_formats_as_zero(self):
        import contract

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "frames").mkdir()
            Image.new("RGBA", (4, 4)).save(root / "frames/0000.png")
            for rate in (1e-10, 1e-6):
                vid2sheet.write_sequence(root, 1, rate, [4, 4], [2, 2], "center", False, "normal")
                (root / "frames/playback.json").write_text(json.dumps({"fps": rate}))
                for name in ("frames.json", "frames"):
                    for kind, args in (("videoexport", {"input": name}), ("videocut", {"clips": [name]})):
                        step = registry.normalize(dict(kind=kind, **args))
                        if rate == 1e-10:
                            with self.assertRaisesRegex(ValueError, "fps.*zero"):
                                contract.check_inputs(step, {}, root.joinpath)
                        else:
                            contract.check_inputs(step, {}, root.joinpath)
                        contract.check_inputs(dict(step, fps=24), {}, root.joinpath)

    def test_fractional_frame_audio_is_never_cut_by_hold_or_replayed_by_trim(self):
        from unittest.mock import patch

        samples = run.AUDIO_RATE // 10
        for align, count, expected in (("hold_frame", samples + 1, 2 * samples),
                                       ("trim", samples - 1, samples),
                                       ("trim", 2 * samples - 1, samples)):
            audio = np.zeros((count, 2), dtype=np.float32)
            audio[0, 0] = audio[-1, 1] = .5
            source = dict(fps=10, size=(4, 4), paths=[None] * (1 if align == "hold_frame" else 2), audio=audio)
            with (self.subTest(align=align, count=count), tempfile.TemporaryDirectory() as tmp,
                  patch.object(run, "_load_source", return_value=source),
                  patch.object(run, "_write_wav16", side_effect=StopIteration) as write):
                with self.assertRaises(StopIteration):
                    run.run({"input": "seq", "align": align}, Path(tmp), Path, None)
                result = write.call_args.args[1]
                self.assertEqual(len(result), expected)
                np.testing.assert_array_equal(result[:count], audio[:expected])
                self.assertFalse(result[count:].any())

    def test_mux_sequence_audio_subtitles_mp4_webm_and_sync_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seq_dir = root / "seq"
            (seq_dir / "frames").mkdir(parents=True)
            for i in range(12):
                Image.new("RGBA", (64, 48), (40 + i * 10, 90, 180, 255)).save(seq_dir / "frames" / f"{i:04d}.png")
            frames_json = vid2sheet.write_sequence(seq_dir, 12, 12, [64, 48], [32, 24], "center", False, "normal")

            # 0.8s WAV (shorter than 1.0s video -> pad_audio reconciles to 1.0s)
            wav_path = root / "sound.wav"
            sr = 48000
            t = np.arange(int(0.8 * sr)) / sr
            pcm = np.rint(0.35 * np.sin(2 * np.pi * 440.0 * t) * 32767).astype("<i2")
            with wave.open(str(wav_path), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(sr)
                w.writeframes(pcm.tobytes())

            vtt_path = root / "captions.vtt"
            vtt_path.write_text("WEBVTT\n\n1\n00:00:00.000 --> 00:00:00.900\nHello harbour.\n", encoding="utf-8")

            dest = root / "out"
            dest.mkdir()
            step = registry.normalize({
                "kind": "videoexport",
                "input": str(frames_json),
                "audio": str(wav_path),
                "subtitles": str(vtt_path),
                "webm": True,
                "align": "pad_audio",
                "max_av_drift_ms": 80.0,
            })
            plan.validate(step)
            self.assertIn("video.webm", plan.outputs(step))
            mp4 = run.run(step, dest, Path, None)
            self.assertTrue(mp4.is_file())
            self.assertTrue((dest / "video.webm").is_file())
            report = json.loads((dest / "videoexport.json").read_text())
            self.assertTrue(report["av_sync_ok"])
            self.assertLessEqual(report["av_drift_ms"], 80.0)
            self.assertIsNotNone(report["containers"]["mp4"]["subtitle_codec"])
            self.assertEqual(report["warnings"], [])
            self.assertEqual(report["audio_cut_s"], 0.0)
            self.assertEqual(run.measure(step, mp4)["av_sync"], True)

    def test_cut_sound_warns_in_result_and_status_for_longer_equal_shorter_and_silence_only(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        import main

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture_dir = root / "output/artpipe/fixture_in"
            seq_dir = fixture_dir / "seq"
            (seq_dir / "frames").mkdir(parents=True)
            for i in range(10):  # 10 frames at 10 fps = 1.00 s video (1 frame = 0.10 s = 4800 samples)
                Image.new("RGBA", (32, 32), (30 + i * 15, 80, 160, 255)).save(seq_dir / "frames" / f"{i:04d}.png")
            frames_json = vid2sheet.write_sequence(seq_dir, 10, 10, [32, 32], [16, 16], "center", False, "normal")

            sr = 48000

            def write_wav(name: str, pcm_f64: np.ndarray) -> Path:
                p = fixture_dir / name
                pcm16 = np.clip(np.rint(pcm_f64 * 32767.0), -32767, 32767).astype("<i2")
                with wave.open(str(p), "wb") as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(sr)
                    wf.writeframes(pcm16.tobytes())
                return p

            tone_25 = 0.35 * np.sin(2.0 * np.pi * 440.0 * np.arange(int(2.5 * sr)) / sr)
            wav_longer = write_wav("longer.wav", tone_25)
            wav_equal = write_wav("equal.wav", tone_25[:sr])
            # +0.06 s (+2880 samples) is < 1 frame (0.10 s = 4800 samples) -> must be ignored
            wav_subframe = write_wav("subframe.wav", tone_25[: sr + int(0.06 * sr)])
            wav_shorter = write_wav("shorter.wav", tone_25[: int(0.6 * sr)])
            # 0.7 s active sound + 1.5 s trailing silence = 2.2 s WAV -> 1.20 s of silence cut
            sil_tail = np.concatenate([tone_25[: int(0.7 * sr)], np.zeros(int(1.5 * sr), dtype=np.float64)])
            wav_silence_cut = write_wav("silence_cut.wav", sil_tail)

            # 1. Longer sound: both pad_audio and trim warn in videoexport.json and ./art status with seconds + hold_frame hint
            rel_seq = frames_json.relative_to(root).as_posix()
            rel_long = wav_longer.relative_to(root).as_posix()
            with patch.object(main, "OUT", root / "output/artpipe"):
                for align in ("pad_audio", "trim"):
                    with self.subTest(case="longer_sound", align=align):
                        res = main.run(
                            main.validate({
                                "seed": 11,
                                "steps": [{
                                    "id": f"exp_{align}",
                                    "kind": "videoexport",
                                    "input": rel_seq,
                                    "audio": rel_long,
                                    "align": align,
                                }],
                            })
                        )
                        self.assertTrue(res["ok"])
                        step_warns = res["warnings"].get(f"exp_{align}", [])
                        self.assertEqual(len(step_warns), 1)
                        self.assertIn("1.50 s of sound", step_warns[0])
                        self.assertIn("align=hold_frame", step_warns[0])
                        manifest_rel = res["manifest"]
                        status_doc = main.statuses(SimpleNamespace(
                            manifest=[manifest_rel], wait=None, max_bytes=2048, outputs=False, full=False
                        ))
                        self.assertEqual(status_doc["warnings"].get(f"exp_{align}"), step_warns)
                        ve_rep = json.loads((root / Path(manifest_rel).parent / f"exp_{align}/videoexport.json").read_text())
                        self.assertAlmostEqual(ve_rep["audio_cut_s"], 1.5, places=2)
                        self.assertIs(ve_rep["audio_cut_silent"], False)
                        self.assertEqual(ve_rep["warnings"], step_warns)

            # 2. Equal length and sub-1-frame difference: no warning
            for label, wav_in in (("equal", wav_equal), ("subframe", wav_subframe)):
                for align in ("pad_audio", "trim"):
                    dest_eq = root / f"out_{label}_{align}"
                    dest_eq.mkdir()
                    step_eq = registry.normalize({
                        "kind": "videoexport", "input": str(frames_json), "audio": str(wav_in), "align": align,
                    })
                    run.run(step_eq, dest_eq, Path, None)
                    rep_eq = json.loads((dest_eq / "videoexport.json").read_text())
                    self.assertEqual(rep_eq["warnings"], [], f"{label} {align}: {rep_eq['warnings']}")
                    self.assertEqual(rep_eq["audio_cut_s"], 0.0)
                    self.assertEqual(run.warnings(step_eq, dest_eq), [])

            # 3. Shorter sound: pad_audio pads to 1.0 s with no warning; hold_frame holds final frame for longer sound with no warning
            dest_sh = root / "out_shorter_pad"
            dest_sh.mkdir()
            step_sh = registry.normalize({
                "kind": "videoexport", "input": str(frames_json), "audio": str(wav_shorter), "align": "pad_audio",
            })
            run.run(step_sh, dest_sh, Path, None)
            rep_sh = json.loads((dest_sh / "videoexport.json").read_text())
            self.assertEqual(rep_sh["duration_s"], 1.0)
            self.assertEqual(rep_sh["warnings"], [])
            self.assertEqual(rep_sh["audio_cut_s"], 0.0)

            dest_hf = root / "out_longer_hold"
            dest_hf.mkdir()
            step_hf = registry.normalize({
                "kind": "videoexport", "input": str(frames_json), "audio": str(wav_longer), "align": "hold_frame",
            })
            run.run(step_hf, dest_hf, Path, None)
            rep_hf = json.loads((dest_hf / "videoexport.json").read_text())
            self.assertEqual(rep_hf["duration_s"], 2.5)
            self.assertEqual(rep_hf["warnings"], [])

            # 4. Only silence cut: warns separately that trailing silence was cut
            for align in ("pad_audio", "trim", "loop_audio"):
                dest_sc = root / f"out_silcut_{align}"
                dest_sc.mkdir()
                step_sc = registry.normalize({
                    "kind": "videoexport", "input": str(frames_json), "audio": str(wav_silence_cut), "align": align,
                })
                run.run(step_sc, dest_sc, Path, None)
                rep_sc = json.loads((dest_sc / "videoexport.json").read_text())
                self.assertAlmostEqual(rep_sc["audio_cut_s"], 1.2, places=2)
                self.assertIs(rep_sc["audio_cut_silent"], True)
                self.assertEqual(len(rep_sc["warnings"]), 1)
                self.assertIn("1.20 s of trailing silence", rep_sc["warnings"][0])
                self.assertNotIn("of sound after", rep_sc["warnings"][0])
                self.assertIn("align=hold_frame", rep_sc["warnings"][0])


if __name__ == "__main__":
    unittest.main()
