"""Offline bar selection, transition, metadata and audio goal checks."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
import wave

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import audioloop
import audiopack
import main
import sound
import steer
import wavcheck


def _beats(rate):
    # Four accented measures after a 225 ms pickup. The underlying note
    # deliberately completes a non-integral number of cycles per measure.
    t = np.arange(round(9.8 * rate)) / rate
    beat = (t - 0.225) % 0.5
    accent = np.where((t - 0.225) % 2 < 0.5, 0.55, 0.32)
    note = 0.05 * np.sin(2 * np.pi * 440.31 * t)
    y = note + accent * np.sin(2 * np.pi * 213 * beat) * np.exp(-60 * beat)
    return np.rint(np.column_stack((y, 0.8 * y + note)) * 32767).astype("<i2")


def _wav(path, pcm, rate):
    with wave.open(str(path), "wb") as wav:
        wav.setparams((pcm.shape[1], 2, rate, len(pcm), "NONE", ""))
        wav.writeframes(pcm.tobytes())
    return path


class AudioLoopTests(unittest.TestCase):
    def setUp(self):
        folder = ROOT / "data/artpipe/tmp"
        folder.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=folder)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def make_loop(self, src, **options):
        dest = self.root / "loop"
        dest.mkdir()
        path = audioloop.audioloop({"input": "@take", **options}, dest, lambda _: src, None)
        return path, json.loads((dest / "audio.json").read_text())

    def test_detect_offset_bars_and_wavcheck_seam(self):
        rate = 44100
        pcm = _beats(rate)
        source = _wav(self.root / "source.wav", pcm, rate)
        before = source.read_bytes()
        path, meta = self.make_loop(source)
        self.assertEqual(source.read_bytes(), before)
        self.assertEqual((meta["bpm"], meta["tempo_source"]), (120, "autocorrelation"))
        self.assertEqual((meta["bars"], meta["beats_per_bar"]), (4, 4))
        start, end = meta["source_samples"]
        self.assertAlmostEqual(start / rate, 0.225, delta=0.01)
        self.assertAlmostEqual((end - start) / rate, 8.0, delta=0.01)
        out, hz = wavcheck.read_wav16(path)
        self.assertEqual((hz, meta["sample_rate"]), (rate, rate))
        self.assertEqual(meta["loop_samples"], [0, len(out)])
        self.assertEqual(meta["frames"], end - start)
        self.assertEqual(meta["method"], "pre_roll")
        np.testing.assert_array_equal(out[-1], pcm[start - 1])
        n = meta["crossfade_samples"]
        np.testing.assert_array_equal(out[:-n], pcm[start:end - n])
        qa = wavcheck.analyze_pcm(out, hz, bpm=120, loop=True)
        self.assertTrue(qa["tempo_grid"]["on_grid"])
        self.assertFalse(qa["loop"]["click_risk"])
        self.assertTrue(qa["ok"], qa["warnings"])

    def test_pack_inherits_loop_metadata_and_retains_24_bit_samples(self):
        src = _wav(self.root / "take.wav", _beats(16000)[:16000], 16000)
        loop, before = self.make_loop(src, seconds=0.5)
        self.assertEqual(before["loop_samples"], [0, 8000])
        pack = self.root / "pack"
        pack.mkdir()
        report_path = audiopack.audiopack({"input": str(loop), "bits": 24, "formats": ["wav"]},
                                         pack, Path, None)
        report = json.loads(report_path.read_text())
        master = pack / "master.wav"
        self.assertEqual(wavcheck.embedded_loop(master), [0, 24000])
        self.assertEqual(report["loop_samples"], wavcheck.embedded_loop(master))
        again = audioloop.audioloop({"input": str(master), "seconds": 0.5, "start_sample": 0,
                                     "crossfade_ms": 0}, self.root, Path, None)
        pcm, hz, bits = wavcheck.read_pcm(again)
        self.assertEqual((hz, bits), (48000, 24))
        np.testing.assert_array_equal(pcm, wavcheck.read_pcm(master)[0])

    def test_supplied_fractional_tempo_exact_start_and_no_fade(self):
        pcm = _beats(8000)
        out, meta = audioloop.cut(pcm, 8000, {"bpm": 97.3, "beats_per_bar": 3, "bars": 4,
                                              "start_sample": 1000, "crossfade_ms": 0})
        frames = round(8000 * 60 * 3 * 4 / 97.3)
        self.assertEqual(meta["tempo_source"], "supplied")
        self.assertEqual(meta["loop_samples"], [0, frames])
        self.assertEqual(meta["method"], "cut")
        np.testing.assert_array_equal(out, pcm[1000:1000 + frames])

    def test_exact_take_with_no_continuation(self):
        pcm = np.linspace(-22000, 22000, 16000, dtype="<i2")[:, None]
        out, meta = audioloop.cut(pcm, 8000, {"bpm": 120, "bars": 1})
        self.assertEqual((len(out), meta["method"]), (16000, "edge_blend"))
        self.assertEqual(out[0], out[-1])
        np.testing.assert_array_equal(out[24:-24], pcm[24:-24])

    def test_unmetered_noise_and_silence(self):
        pcm = np.random.default_rng(239).integers(-8000, 8000, (48000, 1), dtype=np.int16)
        out, meta = audioloop.cut(pcm, 16000, {})
        self.assertEqual(meta["mode"], "ambience")
        self.assertEqual(meta["method"], "tail_fold")
        self.assertEqual(out[0], pcm[meta["source_samples"][1]])
        self.assertIsNone(meta["bpm"])
        self.assertFalse(wavcheck.analyze_pcm(out, 16000, loop=True)["loop"]["click_risk"])
        with self.assertRaisesRegex(ValueError, "supply bpm"):
            audioloop.cut(pcm, 16000, {"mode": "music"})
        with self.assertRaisesRegex(ValueError, "does not fit"):
            audioloop.cut(pcm, 16000, {"seconds": 4})
        with self.assertRaisesRegex(ValueError, "silent"):
            self.make_loop(_wav(self.root / "silence.wav", pcm * 0, 16000))
        self.assertFalse((self.root / "loop/loop.wav").exists())

    def test_legacy_generator_uses_search_and_preserves_duration(self):
        pcm = _beats(48000).astype(np.float32) / 32768
        path = sound._export(pcm, {"kind": "music"}, self.root, 384000, 3840)
        meta = json.loads((self.root / "audio.json").read_text())
        self.assertEqual(meta["loop_samples"], [0, 384000])
        self.assertIn(meta["method"], {"tail_fold", "edge_blend"})
        out, hz = wavcheck.read_wav16(path)
        self.assertEqual(len(out), 384000)
        self.assertFalse(wavcheck.analyze_pcm(out, hz, loop=True)["loop"]["click_risk"])

    def test_wrap_keeps_first_attack_when_continuation_is_silent(self):
        rate = 48000
        beat = rate // 2
        t = np.arange(beat) / rate
        attack = np.sin(2 * np.pi * 90 * t) * np.exp(-50 * t)
        # A 120 BPM take with a complete silent beat beyond the requested cut.
        pcm = np.r_[np.tile(attack, 16), np.zeros(beat)].astype("f4")[:, None]
        path = sound._export(pcm.copy(), {"kind": "music"}, self.root, 16 * beat, beat)
        generated, _ = wavcheck.read_wav16(path)
        selected, meta = audioloop.cut(pcm, rate, {"bars": 4, "bpm": 120, "crossfade_ms": 500})
        self.assertEqual(meta["source_samples"], [0, 16 * beat])
        for loop in (generated, selected):
            # Play across the join and check both spacing and strength, including
            # the first attack on the second pass.
            wrap = np.concatenate((loop[-beat:], loop[:2 * beat])).astype(float)
            blocks = wrap.reshape(3, beat)
            rms = np.sqrt(np.mean(blocks[:, :rate // 20] ** 2, axis=1))
            self.assertGreater(rms.min(), 0.95 * rms.max())
            peaks = np.argmax(abs(blocks), axis=1) + beat * np.arange(3)
            np.testing.assert_allclose(np.diff(peaks), beat, atol=rate // 100)

    def test_ambience_highpass_overlap_and_target_lufs(self):
        rate = 16000
        rng = np.random.default_rng(90210)
        t = np.arange(8 * rate, dtype=np.float64) / rate
        # Heavy 35 Hz rumble + gentle 650 Hz night air + one isolated transient bump
        rumble = 0.45 * np.sin(2.0 * np.pi * 35.0 * t)
        breeze = 0.06 * np.sin(2.0 * np.pi * 650.0 * t) + 0.02 * rng.standard_normal(len(t))
        bump = 0.25 * np.exp(-((t - 2.1) / 0.04) ** 2) * np.sin(2.0 * np.pi * 420.0 * t)
        sig = np.clip(rumble + breeze + bump, -0.95, 0.95)
        pcm = np.rint(np.column_stack((sig, sig)) * 32767.0).astype("<i2")
        src = _wav(self.root / "rumble_bed.wav", pcm, rate)

        dest_hp = self.root / "hp_default"
        dest_hp.mkdir()
        path_hp = audioloop.audioloop(
            {"input": "@take", "mode": "ambience", "seconds": 3.0, "overlap": True, "target_lufs": -26.0},
            dest_hp, lambda _: src, None,
        )
        meta_hp = json.loads((dest_hp / "audio.json").read_text())
        self.assertEqual(meta_hp["highpass_hz"], 80.0)
        self.assertEqual(meta_hp["overlap_layers"], 2)
        self.assertEqual(meta_hp["target_lufs"], -26.0)
        out_hp, _ = wavcheck.read_wav16(path_hp)

        dest_raw = self.root / "hp_off"
        dest_raw.mkdir()
        path_raw = audioloop.audioloop(
            {"input": "@take", "mode": "ambience", "seconds": 3.0, "highpass_hz": 0},
            dest_raw, lambda _: src, None,
        )
        out_raw, _ = wavcheck.read_wav16(path_raw)
        freqs = np.fft.rfftfreq(len(out_hp), 1.0 / rate)
        low = (freqs >= 20.0) & (freqs < 60.0)
        high = (freqs >= 500.0) & (freqs < 800.0)
        spec_hp = np.abs(np.fft.rfft(out_hp[:, 0].astype(np.float64)))
        spec_raw = np.abs(np.fft.rfft(out_raw[:, 0].astype(np.float64)))
        low_high_hp = float(np.mean(spec_hp[low]) / np.mean(spec_hp[high]))
        low_high_raw = float(np.mean(spec_raw[low]) / np.mean(spec_raw[high]))
        self.assertLess(low_high_hp, low_high_raw * 0.25)

    def test_validation(self):
        for invalid in ({"mode": "beat"}, {"bpm": True}, {"bpm": 0}, {"beats_per_bar": 0},
                        {"bars": 2.5}, {"bars": -1}, {"start_sample": False}, {"start_sample": -1},
                        {"crossfade_ms": float("inf")}, {"crossfade_ms": -1}, {"seconds": float("nan")},
                        {"mode": "ambience", "bars": 1}, {"seconds": 3, "bpm": 120},
                        {"mode": "music", "seconds": 1}, {"bogus": 2}):
            with self.subTest(invalid), self.assertRaises(ValueError):
                audioloop.validate({"input": "$audio", **invalid})


class LoopBriefTests(unittest.TestCase):
    def test_qa_reads_the_loop_and_preserves_generator(self):
        for goal in ("score", "foley", "ambienceloop"):
            with self.subTest(goal):
                brief = {"goal": goal, "id": "take", "seed": 31, **steer.EXAMPLES[goal]}
                if goal != "ambienceloop":
                    raw, check = main.validate(brief)["steps"]
                    self.assertEqual(check["input"], "@take")
                    self.assertEqual(check["loop"], goal == "score")
                raw, loop, check = main.validate({**brief, "audioloop": {"crossfade_ms": 65}})["steps"]
                self.assertFalse(raw.get("loop"))
                self.assertGreater(raw["seconds"], 12 if goal == "score" else brief["seconds"])
                self.assertEqual((loop["input"], loop["seed"], loop["crossfade_ms"]), ("@take", 31, 65))
                self.assertEqual((check["input"], check["loop"]), ("@take_audioloop", True))
                if goal == "score":
                    self.assertEqual((loop["bpm"], loop["beats_per_bar"], loop["bars"]), (80, 4, 4))
                else:
                    self.assertEqual((loop["mode"], loop["seconds"]), ("ambience", brief["seconds"]))

    def test_references_and_cpu_only_requirements(self):
        steps = [{"id": "loop", "kind": "audioloop", "input": "$audio", "mode": "ambience"},
                 {"id": "qa", "kind": "wavcheck", "input": "@loop/loop.wav", "loop": True}]
        slots = {}
        main.validate({"steps": steps}, slots=slots)
        self.assertEqual(slots, {"audio": ["audio"]})
        needs = steer.dependencies(steps[:1], [])
        self.assertEqual(needs["packages"], ["numpy"])
        self.assertFalse(needs["nodes"] or needs["commands"] or needs["blender"])
        with self.assertRaisesRegex(ValueError, "expected.*audio"):
            main.validate({"steps": [{"id": "image", "kind": "particles"},
                                     {**steps[0], "input": "@image"}]})
        for opts in ({"input": "@other"}, {"bars": 4}, None, {"crossfade_ms": -1}):
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                main.validate({"goal": "foley", "prompt": "A sound", "audioloop": opts})

    def test_optional_delivery_uses_loop_not_raw_take(self):
        for goal in ("score", "foley", "ambienceloop"):
            spec = {"goal": goal, **steer.EXAMPLES[goal], "audioloop": {}, "audiopack": {}}
            raw, loop, check, pack = main.validate(spec)["steps"]
            self.assertEqual(pack["kind"], "audiopack")
            self.assertEqual(pack["input"], "@" + loop["id"])
            self.assertEqual(check["input"], pack["input"])
            self.assertEqual(loop["input"], "@" + raw["id"])


class FilterByNeed(unittest.TestCase):
    def test_low_share_finds_a_hum_and_leaves_rain_alone(self):
        import numpy as np
        rng, t = np.random.default_rng(3), np.arange(48000 * 2) / 48000
        rain = rng.normal(0, .02, len(t))
        self.assertLess(audioloop.low_share(rain, 48000), audioloop.MAX_LOW_SHARE)
        self.assertGreater(audioloop.low_share(rain + .05 * np.sin(2 * np.pi * 105 * t), 48000), audioloop.MAX_LOW_SHARE)

    def test_auto_belongs_to_ambience(self):
        audioloop.validate({"input": "@bed", "mode": "ambience", "highpass_hz": "auto"})
        with self.assertRaisesRegex(ValueError, "needs mode ambience"):
            audioloop.validate({"input": "@bed", "mode": "music", "highpass_hz": "auto"})


if __name__ == "__main__":
    unittest.main()
