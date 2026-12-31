"""The picking step: faults, crackle, and saying so when nothing is good enough."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import wave

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from capabilities.soundpick import plan, run

STEP = {"prompt": "Soft crickets, no speech.", "allow": [], "max_fault": 1.05, "max_burst": 2.2, "max_voice": .45, "device": "cpu",
        "second_engine": "none", "seed": 7}
CLEAN = {name: mean for name, (mean, _) in run.LEVEL.items()}


class SoundPick(unittest.TestCase):
    def test_words_stop_at_the_negation(self):
        self.assertEqual(run.wanted("Soft crickets at night, no distinct events or speech."), "Soft crickets at night")
        self.assertEqual(run.wanted("Wind over a north field"), "Wind over a north field")
        self.assertEqual(run.wanted("North wind"), "North wind")
        self.assertEqual(run.wanted("No traffic, just rain"), "")
        self.assertEqual(run.wanted("not speech"), "")
        self.assertEqual(run.wanted("Without hum or buzz"), "")

    def test_leading_negation_prompt_scores_faults_without_negated_fit_words(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            noise = np.random.default_rng(1).normal(0, 900, (48000, 1)).astype("<i2")
            with wave.open(str(root / "0.wav"), "wb") as out:
                out.setparams((1, 2, 48000, 0, "NONE", ""))
                out.writeframes(noise.tobytes())
            seen_words = []

            def fake_clap(clips, words, device="cpu"):
                seen_words.extend(words)
                n_faults = sum(len(group) for group in run.FAULTS.values())
                texts = np.eye(len(words))
                heard = [np.array([[*np.repeat([CLEAN[n] for n in run.FAULTS], 3)]]) if len(words) == n_faults
                         else np.array([[0.3, *np.repeat([CLEAN[n] for n in run.FAULTS], 3)]])]
                return heard, texts, device

            with patch.object(run.audioqa, "clap_embeddings", side_effect=fake_clap):
                rows = run.judged(["0.wav"], [root / "0.wav"], {**STEP, "prompt": "No traffic, just rain"})
        self.assertEqual(len(seen_words), sum(len(group) for group in run.FAULTS.values()))
        self.assertTrue(rows[0]["good"])
        self.assertEqual(rows[0]["fit"], 0.0)

    def test_a_crackle_is_peaky_and_steady_noise_is_not(self):
        rng = np.random.default_rng(5)
        noise = rng.normal(0, .01, 96000)
        clicks = np.tile(noise, 5)
        clicks[rng.integers(300000, 340000, 9)] += .8       # one short crackle in ten seconds
        self.assertLess(run.bursts(noise, 48000), 1.5)
        self.assertGreater(run.bursts(clicks, 48000), 2.2)

    def test_faults_reject_unless_they_belong_to_the_scene(self):
        self.assertTrue(run.judge(.3, CLEAN, 1.2, STEP)["good"])
        wet = {**CLEAN, "water": CLEAN["water"] + 2 * run.LEVEL["water"][1]}
        self.assertEqual(run.judge(.3, wet, 1.2, STEP)["why"], ["sounds like water"])
        self.assertTrue(run.judge(.3, wet, 1.2, {**STEP, "allow": ["water"]})["good"])
        self.assertEqual(run.judge(.3, CLEAN, 2.4, STEP)["why"], ["crackles"])
        with self.assertRaisesRegex(ValueError, "allow does not know"):
            plan.validate({**STEP, "allow": ["bees"]})

    def pick(self, similarities, *, sidecar=False, **options):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            noise = np.random.default_rng(1).normal(0, 900, (48000, len(similarities))).astype("<i2")
            for i in range(len(similarities)):
                with wave.open(str(root / f"{i}.wav"), "wb") as out:
                    out.setparams((1, 2, 48000, 0, "NONE", ""))
                    out.writeframes(noise[:, i].tobytes())
            texts = np.eye(1 + 3 * len(run.FAULTS))
            heard = [np.array([[fit, *np.repeat([CLEAN[n] + (.2 if n == bad else 0) for n in run.FAULTS], 3)]])
                     for fit, bad in similarities]
            if sidecar:
                (root / "audio.json").write_bytes('{"label":"été"}\r\n'.encode("utf-8-sig"))
            (root / "out").mkdir()
            with patch.object(run.audioqa, "clap_embeddings", return_value=(heard, texts, "cpu")):
                try:
                    path = run.run({**STEP, **options, "takes": [f"{i}.wav" for i in range(len(similarities))]},
                                   root / "out", root.joinpath, None)
                    return path.read_bytes(), [(root / f"{i}.wav").read_bytes() for i in range(len(similarities))]
                finally:
                    self.report = json.loads((root / "out/soundpick.json").read_text())
                    facts = root / "out/audio.json"
                    self.facts = json.loads(facts.read_text()) if facts.is_file() else {}

    def test_windows_sidecar(self):
        self.pick([(.3, None)], sidecar=True)
        self.assertEqual(self.facts, {"label": "été"})

    def test_the_best_good_take_is_delivered(self):
        taken, takes = self.pick([(.5, "hum"), (.2, None), (.3, None)])
        self.assertEqual(taken, takes[2])
        self.assertEqual(self.report["chosen"], 2)

    def test_rain_crackle_advice_requires_an_explicit_choice(self):
        rain = {"prompt": "Steady soft rain on leaves", "allow": ["water", "static"]}
        with patch.object(run, "bursts", return_value=8.06):
            with self.assertRaisesRegex(ValueError, 'add "crackle" to `allow`'):
                self.pick([(.3, None)], **rain)
            self.assertEqual(self.report["takes"][0]["why"], ["crackles"])
            self.assertIn("rain", self.report["hint"])
            self.pick([(.3, None)], allow=["crackle"])
            self.assertNotIn("hint", self.report)
        self.pick([(.5, "crackle"), (.2, None)], **rain)
        self.assertEqual(self.report["chosen"], 1)
        self.assertIn('add "crackle" to `allow`', self.report["hint"])

    def test_no_good_take_is_an_answer(self):
        with self.assertRaisesRegex(ValueError, "No take is good enough: take 1 sounds like hum; take 2 sounds like voice"):
            self.pick([(.5, "hum"), (.5, "voice")])
        self.assertIsNone(self.report["chosen"])

    def test_a_voice_in_one_stretch_is_enough(self):
        spoken = {**CLEAN, "voice": CLEAN["voice"] + .6 * run.LEVEL["voice"][1]}
        self.assertEqual(run.judge(.3, spoken, 1.2, STEP)["why"], ["sounds like voice"])

    def test_the_second_engine_is_asked_only_when_no_take_is_good(self):
        def moss(step, index, like, dest):
            path = dest / f"{index}.wav"
            path.write_bytes((dest.parent / "0.wav").read_bytes()[:-4] + bytes([index, 0, 0, 0]))
            return path

        def rows(names, paths, step):
            return [{"take": n, "good": n == "moss/1", "why": ["hums"], "score": 1} for n in names]

        with patch.object(run, "moss_take", side_effect=moss) as asked, patch.object(run, "judged", side_effect=rows):
            taken, takes = self.pick([(.5, "hum")] * 3, second_engine="moss")
            self.assertEqual(asked.call_count, 2)
            self.assertEqual((taken[-4], self.report["chosen"]), (1, 4))
            self.assertEqual((self.facts["engine"], self.facts["license"]), ("moss", "Apache-2.0 + MIT"))
        with patch.object(run, "moss_take") as asked:
            self.pick([(.5, None)], second_engine="moss")
            asked.assert_not_called()
            self.assertNotIn("engine", self.facts)

    def test_the_plan_names_the_model_it_needs_and_the_one_it_may_use(self):
        import main
        import registry
        import steer
        self.assertEqual({row["group"] for row in steer.dependencies([{**STEP, "id": "p", "kind": "soundpick", "takes": ["a.wav"]}], main.locks())["files"]},
                         {"clap-general"})
        licence = registry.hook("soundpick", "licence")
        self.assertEqual(licence({"second_engine": "none"}), {})
        self.assertEqual(licence({"second_engine": "moss"})["second_engine"]["engine"], "moss")

    def test_a_missing_second_engine_is_named(self):
        with patch.object(run, "moss_take", side_effect=FileNotFoundError("sfx_moss is not installed")), \
                self.assertRaisesRegex(ValueError, "second engine did not run: sfx_moss is not installed"):
            self.pick([(.5, "hum")], second_engine="moss")


if __name__ == "__main__":
    unittest.main()
