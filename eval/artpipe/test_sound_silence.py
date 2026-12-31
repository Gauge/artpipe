"""Raw generated audio is screened before selection, shaping, or gain."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import execution
import sound


def quiet_floor(seconds):
    rng = np.random.default_rng(5020)
    return rng.normal(0, 0.00058, (round(seconds * sound.RATE), 2)).astype(np.float32)


def quiet_piano(seconds):
    t = np.arange(round(seconds * sound.RATE)) / sound.RATE
    notes = (np.sin(2 * np.pi * 196 * t) + 0.4 * np.sin(2 * np.pi * 392 * t)
             + 0.2 * np.sin(2 * np.pi * 588 * t))
    envelope = np.exp(-2 * (t % 0.7))
    return np.repeat((0.0016 * envelope * notes)[:, None].astype(np.float32), 2, axis=1)


class RawSilence(unittest.TestCase):
    def test_export_refuses_low_noise_but_accepts_very_quiet_pitched_music(self):
        rng = np.random.default_rng(5)
        click = quiet_floor(1)
        click[7200] = 0.011
        floor = quiet_floor(1)
        tone = quiet_piano(1)
        swell = floor * np.linspace(0.05, 3.0, len(floor), dtype=np.float32)[:, None] ** 2
        drizzle = rng.standard_normal((len(floor), 2)).cumsum(axis=0)
        drizzle *= 0.0005 / np.sqrt(np.mean(drizzle ** 2))
        job = {"kind": "sfx"}
        for name, samples, silent in (("floor", floor, True), ("floor with spike", click, True),
                                      ("piano", tone, False), ("swell", swell, False),
                                      ("quiet rain", drizzle.astype("f4"), False)):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp)
                if silent:
                    with self.assertRaisesRegex(ValueError, "Silent render"):
                        sound._export(samples, job, out, len(samples), 0)
                    self.assertFalse((out / "sfx.wav").exists())
                else:
                    self.assertTrue(sound._export(samples, job, out, len(samples), 0).is_file())

    def test_brief_quiet_notes_can_stand_clearly_above_a_quieter_floor(self):
        samples = quiet_floor(2) * .1
        # Brief notes on a low recording floor. The whole clip is still very quiet.
        lo, hi = sound.RATE // 2, sound.RATE // 2 + round(.16 * sound.RATE)
        t = np.arange(hi - lo) / sound.RATE
        samples[lo:hi] += (0.007 * np.sin(2 * np.pi * 310 * t))[:, None]
        self.assertFalse(sound._raw_audibility(samples)["silent"])

    def test_retries_a_silent_music_take_before_shaping_and_records_its_seed(self):
        job = {"kind": "music", "engine": "acestep", "tags": "Quiet piano", "seconds": 1,
               "seed": 5020, "ending": "cut"}
        length = sound.RATE
        shape = {"key": {"key": None, "confidence": 0.0}, "health": {"dead_silence": False, "broken_ending": False},
                 "ending": None}
        render = Mock(side_effect=[Path("bad.flac"), Path("good.flac")])
        good = quiet_piano(2)
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(sound, "_decode", side_effect=[quiet_floor(2), good]),
            patch.object(sound, "_shape_music_take", return_value=(good, shape)) as shaped,
            patch.object(sound, "_prepare_music_take", side_effect=lambda data, *_, **kw: (
                data, {"seed": kw["selected_seed"]}, None)),
            patch.object(sound, "_full_take_tempo_status", return_value=(True, 0.0, None)),
        ):
            out = Path(tmp)
            report = {"inputs": {}}
            state = {"code_sha256": "test", "steps": [report], "provenance": {}}
            verifier = Mock()
            verifier.verify.return_value = ([], [])
            result, delivery = execution.dispatch(job, out, None, render, "sound", report, state, [],
                                                  None, None, verifier, Mock())
            metadata = json.loads((out / "audio.json").read_text())
            self.assertTrue(result.is_file())
            self.assertEqual(delivery["warnings"], metadata["warnings"])
        shaped.assert_called_once()
        self.assertIs(shaped.call_args.args[0], good)
        self.assertEqual(len(render.call_args_list), 2)
        self.assertEqual(metadata["seed"], 5020 + sound.KEY_RETRY_SEED_OFFSET)
        self.assertEqual(metadata["takes_tried"], 2)
        self.assertEqual([r["seed"] for r in metadata["rejected_takes"]], [5020])
        self.assertTrue(any("5020" in item and "silent" in item for item in metadata["warnings"]))

    def test_full_selection_only_ranks_audible_takes(self):
        job = {"kind": "music", "engine": "acestep", "tags": "Quiet piano", "seconds": 1, "seed": 17,
               "ending": "cut"}
        shape = {"key": {"key": None, "confidence": 0.0}, "health": {"dead_silence": False, "broken_ending": False},
                 "ending": None}
        early, better = quiet_piano(2), quiet_piano(2) * .7
        render = Mock(side_effect=[Path(f"take-{i}.flac") for i in range(4)])
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(sound, "_decode", side_effect=[early, quiet_floor(2), better, quiet_floor(2)]),
            patch.object(sound, "_shape_music_take", side_effect=[(early, shape), (better, shape)]) as shaped,
            patch.object(sound, "_prepare_music_take", side_effect=lambda data, *_, **kw: (
                data, {"seed": kw["selected_seed"]}, None)),
            patch.object(sound, "_candidate_take_score", side_effect=[(1, False, False, 0.0, 0.0), (0, False, False, 0.0, 0.0)]),
            patch.object(sound, "_full_take_tempo_status", return_value=(False, .25, 150.0)),
        ):
            out = Path(tmp)
            sound.sound(job, out, None, render)
            metadata = json.loads((out / "audio.json").read_text())
        self.assertEqual(render.call_count, 4)
        self.assertEqual(shaped.call_count, 2)
        seeds = [17 + i * sound.KEY_RETRY_SEED_OFFSET for i in range(4)]
        self.assertEqual(metadata["seed"], seeds[2])
        self.assertEqual(metadata["takes_tried"], 4)
        self.assertEqual([row["seed"] for row in metadata["takes_summary"]], seeds[::2])
        self.assertEqual([row["seed"] for row in metadata["rejected_takes"]], seeds[1::2])

    def test_all_four_silent_takes_fail_without_shaping_or_writing_audio(self):
        job = {"kind": "music", "engine": "acestep", "tags": "Quiet piano", "seconds": 1,
               "seed": 5020, "loop": True}
        render = Mock(side_effect=[Path(f"take-{i}.flac") for i in range(4)])
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(sound, "_decode", return_value=quiet_floor(2)),
            patch.object(sound, "_shape_music_take") as shaped,
        ):
            out = Path(tmp)
            with self.assertRaisesRegex(ValueError, r"4.*silent.*5020"):
                sound.sound(job, out, None, render)
            self.assertFalse((out / "music.wav").exists())
        self.assertEqual(render.call_count, 4)
        shaped.assert_not_called()

    def test_voice_refuses_faint_noise(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(sound, "_dialogue", return_value=quiet_floor(2)):
            with self.assertRaisesRegex(ValueError, "Silent render"):
                sound.sound({"kind": "voice", "engine": "kokoro", "text": "Hello."}, Path(tmp), None, Mock())
            self.assertFalse((Path(tmp) / "voice.wav").exists())

    def test_faint_even_sound_effects_are_kept_with_a_warning(self):
        """Room tone and soft rain are faint, even noise: only the caller can say whether that was asked for."""
        job = {"kind": "sfx", "prompt": "Soft rain", "seconds": 1}
        for name, samples, kept in (("rain", quiet_floor(2), True), ("nothing", quiet_floor(2) * 1e-3, False)):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp, patch.object(sound, "_decode", return_value=samples):
                out = Path(tmp)
                if not kept:
                    with self.assertRaisesRegex(ValueError, "Silent render"):
                        sound.sound(job, out, None, Mock(return_value=Path("take.flac")))
                    continue
                self.assertTrue(sound.sound(job, out, None, Mock(return_value=Path("take.flac"))).is_file())
                report = json.loads((out / "audio.json").read_text())
                self.assertIn("faint, even noise", report["warnings"][0])
                self.assertTrue(report["raw_take"]["nearly_silent"])

    def test_a_batch_keeps_its_audible_songs_and_names_the_faint_one(self):
        job = {"kind": "music", "engine": "acestep", "tags": "Quiet piano", "seconds": 1, "seed": 5, "ending": "cut", "batch_size": 3}
        good, bad = quiet_piano(2), quiet_floor(2)

        def run(out, takes):
            for index in (2, 3):
                (out / f"batch/{index:04d}").mkdir(parents=True)
            decode = lambda args, channels: takes[int(Path(args[1]).parent.name) - 1 if "batch" in args[1] else 0].copy()      # noqa: E731
            with patch.object(sound, "_decode", side_effect=decode), \
                    patch.object(sound, "_prepare_music_take", side_effect=lambda data, *_, **kw: (data, {"seed": 5}, None)):
                sound.sound(job, out, None, Mock(return_value=out / "take.flac"))

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            run(out, [good, bad, good])
            self.assertTrue(all((folder / "music.wav").is_file() for folder in (out, out / "batch/0002", out / "batch/0003")))
            self.assertIn("Takes 2 of this batch of 3", json.loads((out / "audio.json").read_text())["warnings"][0])
        with tempfile.TemporaryDirectory() as tmp, self.assertRaisesRegex(ValueError, "All 3 takes of the batch"):
            run(Path(tmp), [bad, bad, bad])

    def test_a_faint_stem_is_named_and_the_others_stay(self):
        source = quiet_piano(1) * 100
        job = {"kind": "music", "engine": "acestep", "mode": "stems", "stems": ["drums", "bass"], "input": "a.wav", "seed": 3}

        def worker(spec, source, work, log):
            quiet_floor(1).tofile(work / "stem_drums.f32")
            (quiet_piano(1) * 50).tofile(work / "stem_bass.f32")
            return {}

        read = sound.wavcheck.read_wav16
        with (tempfile.TemporaryDirectory() as tmp, patch.object(sound.acestep, "source_span", return_value=(len(source), 0, len(source))),
              patch.object(sound.acestep, "conditions", return_value={}), patch.object(sound.profiles, "files", return_value={}),
              patch.object(sound, "_ace_metadata", return_value={"seed": 3}), patch.object(sound, "_ace_worker", side_effect=worker),
              patch.object(sound.wavcheck, "read_wav16", side_effect=lambda path: ((source * 32767).astype("<i2"), None)
                           if path == Path("source.wav") else read(path))):
            sound._ace_edit(job, Path(tmp), lambda _: Path("source.wav"))
            report = json.loads((Path(tmp) / "audio.json").read_text())
            self.assertEqual(set(report["stems"]), {"drums", "bass"})
            self.assertTrue(any("Stem drums holds only faint noise" in line for line in report["warnings"]))
            self.assertFalse(any("Stem bass" in line for line in report["warnings"]))

    def test_masked_edit_refuses_a_near_silent_region_even_with_a_loud_source(self):
        source = quiet_piano(2) * 100
        edited = source.copy()
        start, end = sound.RATE // 2, sound.RATE + sound.RATE // 2
        edited[start:end] = quiet_floor(1)
        with self.assertRaisesRegex(ValueError, "Silent.*edit"):
            sound._splice(source, edited, start, end)
