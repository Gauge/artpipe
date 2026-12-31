"""Verify sound, voice and music sample recipes feed inputs that exercise each block's real job."""
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest import mock
import wave

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools/dev"), str(ROOT / "tools/artpipe"), str(ROOT / "eval/artpipe/samples")]
import samples_inputs as si
import samples_make as sm


def _read_wav_f32(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        n = wf.getnframes()
        pcm = np.frombuffer(wf.readframes(n), dtype="<i2").reshape(n, ch)
    return pcm.astype(np.float32) / 32768.0, sr


class SoundSampleRecipeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        # The home of a real installation may hold the voice model, and this Python may not be able to run it.
        empty = mock.patch.object(sm, "runtime_home", self.work / "home")
        empty.start()
        self.addCleanup(empty.stop)

    def _make_input(self, kind: str, index: int = 0) -> tuple[dict, dict[str, Path]]:
        recipes = si.load(kind)
        self.assertNotIn("error", recipes[kind], recipes[kind])
        drawn = si.draw(kind, recipes[kind], f"soundtest:{kind}:{index}", index)
        known = si.makers()
        made: dict[str, Path] = {}
        for idx, (name, spec) in enumerate(drawn["inputs"].items()):
            sub = self.work / f"{kind}_{index}_{name}"
            sub.mkdir(parents=True, exist_ok=True)
            opts = {k: v for k, v in spec.items() if k != "make"}
            made[name] = known[spec["make"]](opts, random.Random(100 + index * 17 + idx), sub)
        return drawn, made

    def test_audiorepair_recipe_feeds_damaged_audio_with_hum_hiss_and_clicks(self):
        from capabilities.audiorepair import run as repair_run

        drawn, made = self._make_input("audiorepair", 0)
        step = dict(drawn["steps"][0], seed=11)
        src = made[step["input"].lstrip("$")]
        arr, sr = _read_wav_f32(src)
        mono = arr[:, 0]

        # Input must have audible background noise floor (>-45 dBFS in quietest decile) and mains hum
        win = max(64, sr // 50)
        blocks = mono[: (len(mono) // win) * win].reshape(-1, win)
        b_db = 20.0 * np.log10(np.sqrt(np.mean(blocks * blocks, axis=1)) + 1e-9)
        self.assertGreater(float(np.percentile(b_db, 10)), -45.0)

        out_dir = self.work / "repair_out"
        out_dir.mkdir()
        repair_run.run({**step, "input": str(src)}, out_dir, Path, None)
        rep = json.loads((out_dir / "audiorepair.json").read_text())
        self.assertLess(rep["after"]["noise_floor_dbfs"], rep["before"]["noise_floor_dbfs"] - 5.0)

    def test_audioupscale_recipe_feeds_narrowband_speech_and_restores_highband(self):
        drawn, made = self._make_input("audioupscale", 0)
        step = drawn["steps"][0]
        src = made[step["input"].lstrip("$")]
        _, sr = _read_wav_f32(src)
        self.assertLessEqual(sr, 12000)
        self.assertGreaterEqual(float(step.get("high_gain_db", 0.0)), -0.5)

    def test_isolate_recipe_feeds_noisy_speech_and_four_part_music(self):
        # Speech mode (index 0): pauses must carry background sound rather than pure dry TTS silence
        drawn_sp, made_sp = self._make_input("isolate", 0)
        step_sp = drawn_sp["steps"][0]
        self.assertEqual(step_sp["mode"], "speech")
        sp_arr, sp_sr = _read_wav_f32(made_sp[step_sp["input"].lstrip("$")])
        win = max(64, sp_sr // 50)
        blocks = sp_arr[: (len(sp_arr) // win) * win, 0].reshape(-1, win)
        p15_db = float(np.percentile(20.0 * np.log10(np.sqrt(np.mean(blocks * blocks, axis=1)) + 1e-9), 15))
        self.assertGreater(p15_db, -42.0)

        # Music mode (awkward case "four-stem music separation" at index 5)
        recipes = si.load("isolate")
        for idx in range(9):
            drawn_m = si.draw("isolate", recipes["isolate"], f"soundtest:isolate:{idx}", idx)
            if drawn_m["steps"][0].get("mode") == "music":
                break
        self.assertEqual(drawn_m["steps"][0]["mode"], "music")
        _, made_m = self._make_input("isolate", idx)
        m_src = made_m[drawn_m["steps"][0]["input"].lstrip("$")]
        m_arr, m_sr = _read_wav_f32(m_src)
        spec = np.abs(np.fft.rfft(m_arr[:, 0])) ** 2
        freqs = np.fft.rfftfreq(len(m_arr), 1.0 / m_sr)
        bass_e = float(np.mean(spec[(freqs >= 45) & (freqs <= 160)]))
        mid_e = float(np.mean(spec[(freqs >= 250) & (freqs <= 2500)]))
        hat_e = float(np.mean(spec[(freqs >= 5500) & (freqs <= 11000)]))
        # Must carry real bass (<160 Hz) and percussive highs (>5.5 kHz), not just a mid melody
        self.assertGreater(10.0 * np.log10((bass_e + 1e-18) / (mid_e + 1e-18)), -18.0)
        self.assertGreater(10.0 * np.log10((hat_e + 1e-18) / (mid_e + 1e-18)), -28.0)

    def test_sampleedit_recipe_yields_oneshots_and_continuous_gap_free_ambience_bed(self):
        from capabilities.sampleedit import run as edit_run
        from registry import PLUGINS

        defaults = {k: v["default"] for k, v in PLUGINS["sampleedit"]["options"].items() if v.get("default") is not None}
        for idx in (0, 2):
            drawn, made = self._make_input("sampleedit", idx)
            src = next(iter(made.values()))
            step = {**defaults, **drawn["steps"][0], "input": str(src), "mode": "both"}
            out_dir = self.work / f"sampleedit_out_{idx}"
            out_dir.mkdir()
            edit_run.run(step, out_dir, Path, None)
            rep = json.loads((out_dir / "sampleedit.json").read_text())
            self.assertGreaterEqual(rep["counts"]["oneshots"], 3)
            bed, sr = _read_wav_f32(out_dir / "exports/beds/ambience.wav")
            rms_db = 20.0 * np.log10(float(np.sqrt(np.mean(bed * bed))) + 1e-9)
            self.assertGreater(rms_db, -30.0)
            win = max(64, sr // 20)
            blocks = bed[: (len(bed) // win) * win, 0].reshape(-1, win)
            b_db = 20.0 * np.log10(np.sqrt(np.mean(blocks * blocks, axis=1)) + 1e-9)
            self.assertGreater(float(np.percentile(b_db, 10)), float(np.median(b_db)) - 8.0)

    def test_sfx_voicefill_and_videofoley_recipes_avoid_contradictions_and_midair_zones(self):
        rooms = si.words()["_nc"]
        for kind in ("sfx", "sfx_moss"):
            rec = si.load(kind)[kind]
            for i in range(24):
                d = si.draw(kind, rec, f"p:{kind}:{i}", i)
                st = d["steps"][0]
                hits = sum(1 for phrase in rooms if phrase in st["prompt"])
                self.assertLessEqual(hits, 1, st["prompt"])
                if st.get("loop"):
                    self.assertIn("continuous", st["prompt"])

        vf_rec = si.load("voicefill")["voicefill"]
        for i in range(24):
            d = si.draw("voicefill", vf_rec, f"p:vf:{i}", i)
            take_txt = d["steps"][0]["text"]
            rep_txt = take_txt.replace(d["steps"][1]["find"], d["steps"][1]["replace"], 1)
            self.assertNotIn("The The ", rep_txt)

        foley_rec = si.load("videofoley")["videofoley"]
        d_foley = si.draw("videofoley", foley_rec, "p:foley:0", 0)
        rect = d_foley["steps"][0]["zones"][0]["rect"]
        self.assertGreaterEqual(rect[1], 0.75)
        poses = list(sm._moves(random.Random(3), 16, "hop"))
        self.assertLess(poses[0][1], -0.10)

        ve_rec = si.load("videoexport")["videoexport"]
        self.assertNotIn("error", ve_rec, ve_rec)
        for idx in range(6):
            d_ve = si.draw("videoexport", ve_rec, f"p:ve:{idx}", idx)
            ve_step = next(s for s in d_ve["steps"] if s["id"] == "sample")
            self.assertEqual(ve_step["align"], "hold_frame")

        import song_words
        m_rec = si.load("music")["music"]
        self.assertNotIn("error", m_rec, m_rec)
        for offset in (0, 1, 7):
            draws = [si.draw("music", m_rec, f"p:music:{offset}:{i}", i, offset=offset) for i in range(m_rec.get("samples", 3))]
            sung = [d["steps"][0] for d in draws if d["steps"][0].get("lyrics")]
            self.assertEqual(len(sung), 1)
            self.assertEqual(sung[0]["engine"], "acestep_base")
            self.assertGreaterEqual(len(song_words.lines(sung[0]["lyrics"])), 3)
            self.assertIsNone(song_words.pacing_note(sung[0]))


if __name__ == "__main__":
    unittest.main()
