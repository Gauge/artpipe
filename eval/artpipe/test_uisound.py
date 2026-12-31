"""Offline unit checks for tools/artpipe/uisound.py."""

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import contract  # noqa: E402
import main  # noqa: E402
import runs  # noqa: E402
import steer  # noqa: E402
import uisound  # noqa: E402
import wavcheck  # noqa: E402


def _forbid_render(*_args, **_kwargs):
    raise AssertionError("uisound is CPU-only and must not call render")


def _spectral_centroid_hz(pcm: np.ndarray, sr: int) -> float:
    mono = np.mean(pcm.astype(np.float64) / 32768.0, axis=1)
    mag = np.abs(np.fft.rfft(mono * np.hanning(len(mono))))
    freqs = np.fft.rfftfreq(len(mono), d=1.0 / sr)
    total = float(np.sum(mag))
    return float(np.sum(freqs * mag) / total) if total > 1e-12 else 0.0


class UiSoundTests(unittest.TestCase):
    def setUp(self):
        tmp_root = ROOT / "data/artpipe/tmp"
        tmp_root.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=tmp_root)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def _dir(self, name: str) -> Path:
        d = self.root / name
        d.mkdir(parents=True, exist_ok=True)
        return d

    def test_contract_and_dependencies(self):
        desc = contract.describe()["uisound"]
        self.assertEqual(desc["required"], [])
        self.assertEqual(desc["fields"], uisound.FIELDS.split())
        self.assertEqual(desc["defaults"]["cues"], list(uisound.DEFAULT_CUES))
        self.assertEqual(steer.runtime_packages([{"kind": "uisound"}]), ["numpy"])
        req = steer.dependencies([{"kind": "uisound"}], main.locks())
        self.assertEqual(req["commands"], [])
        self.assertFalse(req["nodes"] or req["files"])

    def test_validate_rejections(self):
        uisound.validate({})
        uisound.validate({"cues": ["confirm", "cancel"], "style": "modal", "key": "F#4", "scale": "dorian"})
        bad_jobs = [
            "not-a-dict",
            {"unknown": 1},
            {"cues": []},
            {"cues": ["hover", "hover"]},
            {"cues": ["laser"]},
            {"style": "tape"},
            {"key": "H5"},
            {"key": "C9"},
            {"scale": "locrian_unknown"},
            {"duration_scale": 0.1},
            {"duration_scale": 3.0},
            {"brightness": -0.1},
            {"brightness": 1.2},
            {"peak_dbfs": -0.5},
            {"peak_dbfs": -24.0},
            {"sample_rate": 4000},
            {"channels": 3},
        ]
        for bad in bad_jobs:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                uisound.validate(bad)

    def test_seed_duration_and_gain_accept_exact_bounds(self):
        for settings in ({"seed": 0, "duration_scale": .5, "brightness": 0., "peak_dbfs": -18., "sample_rate": 8000},
                         {"seed": 2**63 - 1, "duration_scale": 2., "brightness": 1., "peak_dbfs": -1., "sample_rate": 192000}):
            uisound.validate(settings)
        for invalid in (-1, 2**63, 1.5, True):
            with self.subTest(seed=invalid), self.assertRaisesRegex(ValueError, "seed must be a nonnegative 63-bit integer"):
                uisound.validate({"seed": invalid})
        for key, midi, frequency in (("A4", 69, 440.), ("c#", 73, 554.365261954), (" Eb5 ", 75, 622.253967444),
                                     ("F4", 65, 349.228231433)):
            with self.subTest(key=key):
                name, observed, hz = uisound.parse_key(key)
                self.assertEqual(observed, midi)
                self.assertAlmostEqual(hz, frequency, places=8)
                self.assertIn(name, ("A4", "C#5", "Eb5", "F4"))

    def test_modes_keep_expected_scale_degrees_across_octaves(self):
        semitones = {
            "major": (0, 2, 4, 5, 7, 9, 11), "minor": (0, 2, 3, 5, 7, 8, 10),
            "pentatonic_major": (0, 2, 4, 7, 9), "pentatonic_minor": (0, 3, 5, 7, 10),
            "dorian": (0, 2, 3, 5, 7, 9, 10), "lydian": (0, 2, 4, 6, 7, 9, 11),
            "mixolydian": (0, 2, 4, 5, 7, 9, 10), "chromatic": tuple(range(12)),
        }
        for name, notes in semitones.items():
            with self.subTest(scale=name):
                size = len(notes)
                degrees = range(-1, size + 1)
                expected = [notes[-1] - 12, *notes, 12]
                found = [uisound._degree_hz(69, uisound.SCALES[name], degree) for degree in degrees]
                np.testing.assert_allclose(found, 440. * 2 ** (np.array(expected) / 12.), atol=1e-10, rtol=0)

    def test_full_seeded_kit_has_exact_note_recipes_timing_and_stereo_samples(self):
        job = {"cues": list(uisound.ALL_CUES), "key": "Eb5", "scale": "mixolydian", "seed": 103, "sample_rate": 8017,
               "channels": 2, "duration_scale": .75, "brightness": .32, "peak_dbfs": -5.}
        out = uisound.uisound(job, self._dir("all"), Path, _forbid_render)
        doc = json.loads(out.read_text())
        self.assertEqual({k: v for k, v in doc.items() if k != "cues"}, {
            "schema": "artpipe.uisound.v1", "seed": 103, "style": "hybrid", "key": "Eb5", "root_hz": 622.25,
            "scale": "mixolydian", "duration_scale": .75, "brightness": .32, "sample_rate": 8017, "channels": 2, "count": 16,
        })
        # Each tuple gives the engine, notes, frame count, peak and RMS dBFS, then six PCM samples.
        expected = {
            "hover": ("modal", [782.], 348, -9., -22.43, [-1, 1104, 291, -4191, -974, -1]),
            "click": ("sfxr", [620.67], 304, -6., -17.43, [-9, -534, -6327, -4615, -1133, -15]),
            "confirm": ("fm", [782., 929.96], 1155, -5., -16.49, [-4, 249, 10055, -2556, -548, -2]),
            "cancel": ("subtractive", [552.95, 464.98], 992, -5.5, -16.05, [-2, 171, -9174, -4735, -7300, -13]),
            "error": ("fm", [414.25, 391.], 1345, -5., -16.32, [20, 1923, -15519, -5623, 121, 34]),
            "toggle": ("sfxr", [620.67, 782.], 557, -6., -17.76, [-3, 330, -2790, -5770, 6626, -7]),
            "toggle_on": ("modal", [620.67, 828.5], 613, -6., -18.41, [-20, -1981, 9592, -2858, -4060, -17]),
            "toggle_off": ("modal", [696.68, 521.92], 630, -6.5, -17.34, [-18, -1802, 14684, 3330, -1659, -13]),
            "notification": ("modal", [620.67, 782., 929.96], 1947, -5., -17.29, [-5, -1859, 12828, 50, -7540, -4]),
            "open": ("subtractive", [521.92, 620.67, 782.], 1082, -6., -16.93, [0, 218, -7652, 3502, -2646, 15]),
            "close": ("subtractive", [696.68, 552.95, 464.98], 946, -6.5, -16.37, [-5, -214, 7486, -765, -2481, 9]),
            "slider": ("modal", [696.68], 255, -8.5, -19.94, [-33, -83, 7740, -616, 1681, -28]),
            "focus": ("fm", [828.5], 377, -8., -16.97, [-12, -54, 12287, -3904, -1898, -26]),
            "select": ("subtractive", [696.68], 421, -6.5, -16.33, [-15, -201, 9343, -560, -5701, -21]),
            "back": ("subtractive", [620.67, 521.92], 866, -6., -16.53, [-5, 17, -5912, 193, -4016, -5]),
            "unlock": ("fm", [696.68, 828.5, 1043.84], 2121, -5., -16.51, [-2, 1010, 10836, -2103, -12551, 12]),
        }
        self.assertEqual([cue["id"] for cue in doc["cues"]], list(expected))
        for row in doc["cues"]:
            name = row["id"]
            engine, notes, frames, peak, rms, samples = expected[name]
            with self.subTest(cue=name):
                self.assertEqual((row["engine"], row["notes_hz"], row["frames"], row["peak_dbfs"], row["rms_dbfs"]),
                                 (engine, notes, frames, peak, rms))
                pcm, sr = wavcheck.read_wav16(out.parent / row["file"])
                self.assertEqual((pcm.shape, sr), ((frames, 2), 8017))
                np.testing.assert_array_equal(pcm[[0, 5, 11, frames//5, frames//2, -13], 0], samples)
                self.assertEqual(pcm[0, 0], pcm[-1, 0])

    def test_oscillators_keep_seeded_envelopes_glides_and_dissonance(self):
        cases = (
            (uisound._synth_modal, {}, [0., .4878278391, .1671587369, .1965094507, -.0598535894, -.0942222138, .0260509111, 0.]),
            (uisound._synth_modal, {"dissonant": True}, [0., .3927234556, .5232415473, .2351261472,
                                                          -.0253354225, -.1049467211, .0259809446, 0.]),
            (uisound._synth_fm, {"freq_end": 480., "dissonant": True}, [0., .090060150, .013307384, -.298257459,
                                                                       -.3783560683, .3740855415, -.0784999805, 0.]),
            (uisound._synth_subtractive, {"freq_end": 380., "dissonant": True}, [0., .2539237295, .1325243722,
                                                                               -.116764108, -.745988800, -.4509753536, -.162092491, 0.]),
            (uisound._synth_sfxr, {"freq_end": 630., "click_noise": True}, [0., .3951172236, -.0086373298,
                                                                           -.0745115853, -.0383520164, .0285851058, -.1646530862, 0.]),
            (uisound._synth_sfxr, {"dissonant": True}, [0., .2593511731, .1086328607, -.0419316251,
                                                         -.071230427, -.019847559, .025343117, 0.]),
        )
        for oscillator, options, expected in cases:
            with self.subTest(oscillator=oscillator.__name__, options=options):
                y = oscillator(189, 8192, 324., .37, np.random.default_rng(8), **options)
                self.assertEqual(y.shape, (189,))
                np.testing.assert_allclose(y[[0, 5, 11, 36, 64, 91, 128, -1]], expected, atol=1e-9, rtol=0)
        high = uisound._synth_sfxr(189, 8192, 5500., .37, np.random.default_rng(8))
        np.testing.assert_allclose(high[[0, 5, 11, 36, 64, 91, 128, -1]],
                                   [0., -.0383158523, .123383377, -.1006698019, .3065399506, -.199358534, .1727968208, 0.],
                                   atol=1e-9, rtol=0)

    def test_short_envelope_and_pcm_peak_floor_keep_exact_samples(self):
        env = uisound._env_ad(21, 2000, .00025, .04)
        np.testing.assert_allclose(env[:6], [0., .246894450, .731482434, .963194418, .951229425, .939413063], atol=1e-9, rtol=0)
        self.assertEqual(env[-1], 0.)
        short = .1 + np.sin(np.arange(48)*.36)*.34
        pcm = uisound._clean_and_normalize(short, 8000, 1, -9., np.random.default_rng(8))
        self.assertEqual(int(np.max(np.abs(pcm))), 11626)
        np.testing.assert_array_equal(pcm[[0, 2, 7, 8, 10, 20, 38, -1], 0], [374, 1627, 6163, 2523, -5362, 8540, 6482, 374])
        tiny = np.zeros(128)
        tiny[40:42] = [1e-8, -1e-8]
        with mock.patch.object(np.fft, "irfft", return_value=tiny):
            pcm = uisound._clean_and_normalize(tiny.copy(), 8000, 1, -9., np.random.default_rng(8))
        self.assertEqual(pcm[40:42, 0].tolist(), [11626, -11626])
        low_tone = np.rint(16000*np.sin(2*np.pi*60*np.arange(8000)/8000)).astype(np.int16)[:, None]
        self.assertEqual(uisound._dominant_hz(low_tone, 8000), 60.)

    def test_slider_preserves_attack_noise_when_rendered_as_sfxr(self):
        dest = self._dir("retro-slider")
        uisound.uisound({"cues": ["slider"], "style": "sfxr", "sample_rate": 8017, "seed": 103}, dest, Path, _forbid_render)
        pcm, _ = wavcheck.read_wav16(dest / "cues/slider.wav")
        self.assertEqual(pcm[[0, 5, 11, 40, 110, -1], 0].tolist(), [-6, 300, -5907, -1983, 206, -6])

    def test_rejected_wavcheck_reports_the_exact_cue_and_reason(self):
        with (mock.patch.object(wavcheck, "analyze_pcm", return_value={"ok": False, "warnings": ["fixture warning"]}),
              self.assertRaisesRegex(ValueError, r"UI cue 'hover' failed wavcheck: \['fixture warning'\]")):
            uisound.uisound({"cues": ["hover"]}, self._dir("rejected"), Path, _forbid_render)

    def test_default_kit_counts_bounds_pitch_peak_dc_and_wavcheck(self):
        out = uisound.uisound({"kind": "uisound", "seed": 42}, self._dir("kit"), Path, _forbid_render)
        self.assertEqual(out.name, "uisound.json")
        meta = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(meta["schema"], uisound.SCHEMA)
        self.assertEqual(meta["count"], 6)
        self.assertEqual(len(meta["cues"]), 6)

        by_id = {}
        for row in meta["cues"]:
            wav_path = out.parent / row["file"]
            self.assertTrue(wav_path.is_file())
            pcm, sr = wavcheck.read_wav16(wav_path)
            rep = wavcheck.analyze_pcm(pcm, sr)
            self.assertTrue(rep["ok"], f"{row['id']} warnings: {rep['warnings']}")
            self.assertGreaterEqual(rep["seconds"], 0.025)
            self.assertLessEqual(rep["seconds"], 0.8)
            self.assertLessEqual(rep["peak_dbfs"], -1.0)
            self.assertEqual(rep["clipped_samples"], 0)
            dc = abs(float(np.mean(pcm.astype(np.float64) / 32768.0)))
            self.assertLess(dc, 1e-4, f"{row['id']} DC offset too large: {dc}")
            self.assertLess(abs(row["dc_offset"]), 1e-4)
            by_id[row["id"]] = (row, pcm, sr)

        confirm_row, confirm_pcm, sr = by_id["confirm"]
        cancel_row, cancel_pcm, _ = by_id["cancel"]
        self.assertGreater(confirm_row["dominant_hz"], cancel_row["dominant_hz"])
        self.assertGreater(np.mean(confirm_row["notes_hz"]), np.mean(cancel_row["notes_hz"]))
        self.assertGreater(_spectral_centroid_hz(confirm_pcm, sr), _spectral_centroid_hz(cancel_pcm, sr))

    def test_all_styles_and_scales_preserve_confirm_above_cancel_and_determinism(self):
        for style, key, scale in [
            ("hybrid", "C5", "major"),
            ("modal", "A4", "minor"),
            ("fm", "D5", "pentatonic_major"),
            ("subtractive", "G4", "dorian"),
            ("sfxr", "E5", "pentatonic_minor"),
        ]:
            with self.subTest(style=style, key=key, scale=scale):
                job = {
                    "kind": "uisound",
                    "style": style,
                    "key": key,
                    "scale": scale,
                    "cues": ["confirm", "cancel", "notification"],
                    "channels": 2 if style == "modal" else 1,
                    "seed": 99,
                }
                out1 = uisound.uisound(job, self._dir(f"{style}_1"), Path, _forbid_render)
                out2 = uisound.uisound(job, self._dir(f"{style}_2"), Path, _forbid_render)
                self.assertEqual(out1.read_bytes(), out2.read_bytes())
                meta = json.loads(out1.read_text(encoding="utf-8"))
                self.assertEqual(meta["count"], 3)
                rows = {r["id"]: r for r in meta["cues"]}
                self.assertGreater(rows["confirm"]["dominant_hz"], rows["cancel"]["dominant_hz"])
                for cue_id, row in rows.items():
                    self.assertEqual(
                        (out1.parent / row["file"]).read_bytes(),
                        (out2.parent / row["file"]).read_bytes(),
                    )
                    pcm, sr = wavcheck.read_wav16(out1.parent / row["file"])
                    rep = wavcheck.analyze_pcm(pcm, sr)
                    self.assertTrue(rep["ok"], f"{style}/{cue_id}: {rep['warnings']}")
                    self.assertLessEqual(rep["peak_dbfs"], -1.0)
                    dc = abs(float(np.mean(pcm.astype(np.float64) / 32768.0)))
                    self.assertLess(dc, 1e-4)

    def test_pack_cue_and_its_variation(self):
        cue = "@ui/cues/notification.wav"
        job = {"seed": 42, "steps": [
            {"id": "ui", "kind": "uisound", "cues": ["notification"], "duration_scale": 2},
            {"id": "bank", "kind": "sfxvar", "input": cue, "count": 1, "stretch": 0},
            {"id": "direct", "kind": "audiopack", "input": cue, "formats": ["wav"]},
            {"id": "varied", "kind": "audiopack", "input": "@bank/variations/var_01.wav", "formats": ["wav"]},
        ]}
        with (
            mock.patch.multiple(main, ROOT=self.root, OUT=self.root / "output/artpipe"),
            mock.patch.object(main, "api", side_effect=_forbid_render),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            result = main.run(job)
        self.assertTrue(result["ok"])
        for key in ("direct", "varied"):
            path = self.root / result["results"][key]
            report = json.loads(path.read_text(encoding="utf-8"))
            self.assertIsNone(report["class"])
            self.assertEqual(report["target_lufs"], -18)
            self.assertGreater(path.with_name("master.wav").stat().st_size, 44)

    def test_chaining_to_sfxvar_wavcheck_and_bundle(self):
        job = json.loads((ROOT / "workflows/artpipe/sfxvar.json").read_text(encoding="utf-8"))
        with (
            mock.patch.object(main, "ROOT", self.root),
            mock.patch.object(main, "OUT", self.root / "output/artpipe"),
            mock.patch.object(main, "api", side_effect=_forbid_render),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            result = main.run(job)
        self.assertTrue(result["ok"])
        self.assertEqual(result["warnings"], {})
        record = runs.Run(self.root, result["manifest"], home=self.root)
        bundle = record.bundle(["ui", "bank"])
        review = json.loads((self.root / bundle["review"]).read_text(encoding="utf-8"))
        by_id = {row["id"]: set(row["files"]) for row in review["assets"]}
        self.assertIn("uisound.json", by_id["ui"])
        self.assertIn("cues/confirm.wav", by_id["ui"])
        self.assertIn("variations.json", by_id["bank"])
        self.assertIn("variations/var_06.wav", by_id["bank"])


if __name__ == "__main__":
    unittest.main()
