import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import main
import song_words
import sound

LYRICS = "[Verse]\nMorning light across the floor\n[Chorus]\nCarry me, carry me home"      # 10 words


def take(seed, words, *, in_key=True, short=False, rank=0):
    return {"seed": seed, "words": words, "in_key": in_key, "engine": "acestep_base",
            "score": ((rank, 0), short, False, 0.0, -0.5)}


class SongWordTests(unittest.TestCase):
    def test_words_are_counted_in_order_without_section_tags(self):
        wanted = song_words.asked({"lyrics": LYRICS})
        self.assertEqual((len(wanted), wanted[0], wanted[-1]), (10, "morning", "home"))
        for heard, count in (("Morning light across the floor, carry me home", 8), ("home floor light", 1), ("", 0),
                             ("Verse. Chorus. Thank you.", 0)):
            self.assertEqual(song_words.in_order(wanted, song_words.words(heard)), count, heard)
        self.assertEqual(song_words.asked({"lyrics": "[Instrumental]"}), [])
        self.assertEqual(len(song_words.asked({"lyrics": "[Verse]\n夜空の星"})), 4)

    def test_the_words_decide_among_takes_in_the_asked_key(self):
        first = take(1, 20, in_key=False, rank=4)
        for takes, chosen in (
                ([first, take(2, 18), take(3, 25)], 3),
                ([first, take(2, 0)], 1),                               # in key, but the singing is gone
                ([first, take(2, 9), take(3, 12)], 3),
                ([take(1, 20, short=True), take(2, 0)], 1),
                ([take(1, 20, short=True), take(2, 20)], 2),            # same words: the ending decides
                ([take(1, 0, in_key=False, rank=4), take(2, 0)], 2),    # nobody sings: the key decides
                ([take(1, None, in_key=False, rank=4), take(2, None)], 2),
                ([take(1, None), take(2, None)], 1)):
            with self.subTest([(t["seed"], t["words"], t["in_key"]) for t in takes]):
                self.assertEqual(song_words.pick(takes)["seed"], chosen)

    def test_a_song_that_seems_to_lose_its_words_is_heard_again_in_parts(self):
        import audioqa
        heard = []

        def listen(samples, rate, *, language, device):
            heard.append((len(samples) // rate, language, device))
            text = "Thank you." if len(heard) == 1 else ("morning light across the floor" if len(heard) == 2 else "")
            return {"transcript": text,
                    "words": [{"word": w, "start": i, "end": i + 1} for i, w in enumerate(text.split())]}

        with mock.patch.object(audioqa, "transcribe_samples", side_effect=listen):
            self.assertEqual(song_words.count(np.zeros((30 * 100, 2)), 100, {"lyrics": LYRICS}), 5)
        self.assertEqual(heard, [(30, "en", "cpu"), (15, "en", "cpu"), (15, "en", "cpu"), (6, "en", "cpu")])
        self.assertEqual([lang for _, lang in song_words._looks(np.zeros(10), 1, "es")], ["es"])

    def test_missing_lines_names_whole_unheard_lines_and_ignores_single_misheard_words(self):
        pop = (
            "[Verse]\n"
            "Neon bicycles race down the avenue\n"
            "Paper lanterns are glowing in silver blue\n"
            "[Chorus]\n"
            "Turn the radio loud while the summer begins\n"
            "We are chasing the dawn till the skyline spins\n"
            "Hold my hand on the bridge tonight"
        )
        # Line 3 has "radio" misheard as "radical" and is repeated; line 5 is completely missing (even though "the" appeared earlier)
        pop_heard = song_words.words(
            "Neon bicycles race down the avenue. Paper lanterns are glowing in silver blue. "
            "Turn the radical loud. While the summer blue. Turn the radical loud. While the summer begins. "
            "We are chasing the dawn till the skyline spins."
        )
        self.assertEqual(song_words.missing_lines(pop, pop_heard), [(5, "Hold my hand on the bridge tonight")])
        chosen = {"seed": 1, "words": 29, "missing_lines": [(5, "Hold my hand on the bridge tonight")],
                  "engine": "acestep_base", "in_key": True, "score": ((0, 0), False, False, 0.0, 0.0)}
        facts, notes = song_words.report(chosen, [chosen], 37, True)
        self.assertEqual(facts["missing_lines"], [5])
        self.assertEqual(notes, ['Line 5 "Hold my hand on the bridge tonight" was not heard; try more seconds or another seed.'])

        # Single misheard words across lines give no missing-line warning
        rap = (
            "[Verse]\n"
            "Check the ledger on the corner of the baker street\n"
            "Chalk lines shimmer where the morning shadows meet\n"
            "Pocket full of brass keys, stepping on the beat\n"
            "Every crooked alley knows the story we repeat\n"
            "No shortcuts taken when the winter concrete freezes"
        )
        rap_heard = song_words.words(
            "Check a ledger on the corner of the Baker Street Chalk lines shimmer where the morning shadows meet "
            "Pocket full of keys, keys stepping on the beat Every crooked alley knows the story we repeat "
            "No shortcuts taken when the winter conch freeze freezes"
        )
        self.assertEqual(song_words.missing_lines(rap, rap_heard), [])

    def test_key_retry_losing_a_whole_line_does_not_beat_a_complete_take_unless_all_takes_miss_it(self):
        complete_off = {**take(1, 33, in_key=False, rank=3), "missing_lines": []}
        cut_in_key = {**take(2, 29, in_key=True, rank=0), "missing_lines": [(5, "Hold my hand on the bridge tonight")]}
        complete_in_key = {**take(3, 35, in_key=True, rank=0), "missing_lines": []}

        # Retry 2 lost line 5 while take 1 had all lines -> lost() is True so take 1 beats take 2 if no better retry exists
        self.assertTrue(song_words.lost(cut_in_key, [complete_off, cut_in_key]))
        self.assertEqual(song_words.pick([complete_off, cut_in_key])["seed"], 1)
        _, notes = song_words.report(complete_off, [complete_off, cut_in_key], 37, False)
        self.assertTrue(any('left out line 5 "Hold my hand on the bridge tonight"' in n for n in notes), notes)

        # When a further retry keeps all lines in key, it wins cleanly
        self.assertEqual(song_words.pick([complete_off, cut_in_key, complete_in_key])["seed"], 3)

        # When all takes miss a line (duration too short), the in-key take still wins
        both_cut_off = {**take(1, 19, in_key=False, rank=3), "missing_lines": [(4, "I will cross the quiet bay once more")]}
        both_cut_in = {**take(2, 20, in_key=True, rank=0), "missing_lines": [(4, "I will cross the quiet bay once more")]}
        self.assertEqual(song_words.pick([both_cut_off, both_cut_in])["seed"], 2)

    def test_cut_last_line_fires_on_slow_ballad_38s_and_stays_quiet_on_four_finished_songs(self):
        ballad_lyrics = (
            "[Verse]\nCold rain settles on the harbour stone\nOne last ferry leaves the pier alone\n"
            "[Chorus]\nKeep a candle by the cedar door\nI will cross the quiet bay once more"
        )
        ballad_38s_transcript = (
            "Cold rain settles on the harbored stone One last ferry leaves the pier alone "
            "Keep a candle by the cedar door I will cross the door"
        )
        unheard, cut_last = song_words.analyze_lines(ballad_lyrics, song_words.words(ballad_38s_transcript))
        self.assertEqual(unheard, [])
        self.assertEqual(cut_last, (4, "I will cross the quiet bay once more"))
        cut_take = {**take(1, 24, in_key=True, rank=0), "missing_lines": [], "cut_line": cut_last}
        facts, notes = song_words.report(cut_take, [cut_take], 29, True)
        self.assertEqual(facts["cut_line"], 4)
        self.assertEqual(
            notes,
            ['Line 4 "I will cross the quiet bay once more" was cut off: the song ended before it was finished; try more seconds or another seed.'],
        )

        # A take with a cut last line loses against one that finishes it, the same way as a missing line
        finished_off = {**take(1, 28, in_key=False, rank=3), "missing_lines": [], "cut_line": None}
        cut_in_key = {**take(2, 24, in_key=True, rank=0), "missing_lines": [], "cut_line": cut_last}
        finished_in_key = {**take(3, 29, in_key=True, rank=0), "missing_lines": [], "cut_line": None}
        self.assertTrue(song_words.lost(cut_in_key, [finished_off, cut_in_key]))
        self.assertEqual(song_words.pick([finished_off, cut_in_key])["seed"], 1)
        _, tradeoff = song_words.report(finished_off, [finished_off, cut_in_key], 29, False)
        self.assertTrue(any('cut off line 4 "I will cross the quiet bay once more" before it was finished' in n for n in tradeoff), tradeoff)
        self.assertEqual(song_words.pick([finished_off, cut_in_key, finished_in_key])["seed"], 3)

        # Saved transcripts of fast_pop_31s, rap_spoken, spanish_song and 03-lighthouse-song must all stay quiet
        quiet_saved = [
            (
                "fast_pop_31s",
                "[Verse]\nNeon bicycles race down the avenue\nPaper lanterns are glowing in silver blue\n"
                "[Chorus]\nTurn the radio loud while the summer begins\nWe are chasing the dawn till the skyline spins\n"
                "Hold my hand on the bridge tonight",
                "Neon bi-stickles race down the avenue Paper lanterns a-glow in silver blue "
                "Turn the radio loud while the summer begins We are chasing the dawn till the skyline spins "
                "Hold my hand on the bridge Tuna games",
            ),
            (
                "rap_spoken",
                "[Verse]\nCheck the ledger on the corner of the baker street\nChalk lines shimmer where the morning shadows meet\n"
                "[Verse]\nPocket full of brass keys, stepping on the beat\nEvery crooked alley knows the story we repeat\n"
                "No shortcuts taken when the winter concrete freezes",
                "Check a ledger on the corner of the Baker Street Chalk lines shimmer where the morning shadows meet "
                "Pocket full of keys, keys stepping on the beat Every crooked alley knows the story we repeat "
                "No shortcuts taken when the winter conch freeze freezes",
            ),
            (
                "spanish_song",
                "[Verse]\nBrilla la luna sobre el viejo jardín\nCanta la brisa entre flores de jazmín\n"
                "[Chorus]\nAbre la ventana cuando llegue el sol\nGuarda mi canción cerca de tu corazón\n"
                "Camina conmigo hacia el mar azul",
                "Brilla la luna sobre el viejo jardín, canta la brisa entre flores de jazmín. "
                "Abre la ventana cuando no llegue el sol, guarda mi canción cerca de tu corazón, "
                "camina conmigo hacia el mar azul.",
            ),
            (
                "03-lighthouse-song",
                "[Verse]\nHigh on the granite cliff above the dark sea\nOne steady lantern turns where cold breakers roll\n"
                "Guiding the tired ships through fog to the shore\nKeeping a quiet watch until morning comes\n\n"
                "[Chorus]\nShine over silver waves tonight\nLead every wandering sailor home",
                "High on the granite cliff above the dark sea One steady lantern turns where cold breakers roll "
                "Guy on the tired ships through fog to the shore Keepin' the quiet watch until morning comes "
                "Shine over silver waves tonight Lead every wandering sailor home",
            ),
        ]
        for label, lyr, tr in quiet_saved:
            with self.subTest(song=label):
                self.assertEqual(song_words.analyze_lines(lyr, song_words.words(tr)), ([], None))

    def test_pacing_note_warns_in_plan_and_doctor_only_when_tempo_lines_and_seconds_clearly_disagree(self):
        ballad_lyrics = (
            "[Verse]\nCold rain settles on the harbour stone\nOne last ferry leaves the pier alone\n"
            "[Chorus]\nKeep a candle by the cedar door\nI will cross the quiet bay once more"
        )
        short_ballad = {"goal": "music", "prompt": "Slow acoustic ballad with low voice", "lyrics": ballad_lyrics,
                        "bpm": 68, "key": "E minor", "seconds": 28, "seed": 4102}
        plan_short = main.plan(short_ballad)
        self.assertTrue(any("try seconds: 48" in w for w in plan_short.get("warnings", ())), plan_short.get("warnings"))
        self.assertEqual([w for w in song_words.plan_notes(plan_short["steps"]) if "try seconds:" in w],
                         [w for w in plan_short["warnings"] if "try seconds:" in w])

        # Fits at the suggested 48 s -> quiet
        fit_ballad = {**short_ballad, "seconds": 48}
        self.assertFalse(any("try seconds:" in w for w in main.plan(fit_ballad).get("warnings", ())))

        # No tempo given -> quiet
        no_bpm = {"goal": "music", "prompt": "Slow acoustic ballad with low voice", "lyrics": ballad_lyrics, "seconds": 20}
        self.assertFalse(any("try seconds:" in w for w in main.plan(no_bpm).get("warnings", ())))

        # Rap (94 BPM, 5 lines, 24 s) and Spanish (108 BPM, 5 lines, 26 s) stay quiet
        rap_lines = "\n".join(["[Verse]"] + ["Check the ledger on the corner of the baker street"] * 5)
        rap_brief = {"goal": "music", "prompt": "Crisp boom-bap hip hop rap with spoken vocal", "lyrics": rap_lines,
                     "bpm": 94, "seconds": 24}
        self.assertFalse(any("try seconds:" in w for w in main.plan(rap_brief).get("warnings", ())))

        es_lines = (
            "[Verse]\nBrilla la luna sobre el viejo jardín\nCanta la brisa entre flores de jazmín\n"
            "[Chorus]\nAbre la ventana cuando llegue el sol\nGuarda mi canción cerca de tu corazón\nCamina conmigo hacia el mar azul"
        )
        es_brief = {"goal": "music", "prompt": "Warm Latin acoustic pop song", "lyrics": es_lines,
                    "bpm": 108, "language": "es", "seconds": 26}
        self.assertFalse(any("try seconds:" in w for w in main.plan(es_brief).get("warnings", ())))


class DeliveredSongTests(unittest.TestCase):
    """The recogniser and the measured keys are stood in for; the choice and the report are the product's."""

    def deliver(self, keys, counts, *, installed=True, tempo=120.0, health=None, **options):
        job = main.validate({"goal": "music", "prompt": "Folk song with a clear voice", "lyrics": LYRICS, "seconds": 4,
                             "seed": 100, "bpm": 120, **options})["steps"][0]
        rng = np.random.default_rng(1)
        pcm = (rng.standard_normal((8 * 48000, 2)) * 0.1).astype(np.float32)
        shapes = iter({"key": {"key": key, "confidence": 0.8, "tonal": True}, "tempo_corrected": False,
                       "health": health or {"dead_silence": False, "broken_ending": False, "cut_severity": 0.0}, "ending": None,
                       "tempo": {"pulse_bpm": tempo, "confidence": 0.9}, "stretch_ratio": 1.0} for key in keys)
        with tempfile.TemporaryDirectory(dir=self.scratch) as tmp, \
                mock.patch.object(sound, "_decode", return_value=pcm), \
                mock.patch.object(sound, "_shape_music_take", side_effect=lambda x, *_: (x[:4 * 48000], next(shapes))), \
                mock.patch.object(song_words, "installed", return_value=installed), \
                mock.patch.object(song_words, "count", side_effect=counts) as count:
            (Path(tmp) / "batch/0002").mkdir(parents=True)
            render = mock.Mock(side_effect=lambda graph: Path(tmp) / "take.wav")
            sound.sound(job, Path(tmp), None, render)
            meta = json.loads((Path(tmp) / "audio.json").read_text())
        return meta, render.call_count, count.call_count

    def setUp(self):
        self.scratch = ROOT / "data/artpipe/tmp"
        self.scratch.mkdir(parents=True, exist_ok=True)

    def test_one_take_names_its_words_and_warns_when_most_are_missing(self):
        meta, drawn, _ = self.deliver(["C major"], [9])
        self.assertEqual((drawn, meta["words"]["heard"], meta["words"]["asked"]), (1, 9, 10))
        self.assertNotIn("warnings", meta)
        meta, drawn, _ = self.deliver(["C major"], [2], take_select="single")
        self.assertEqual(drawn, 1)      # take_select=single draws nothing again
        self.assertRegex(" ".join(meta["warnings"]), "2 of 10 words")
        # Default full selection retries up to 4 takes when most words are missing and warns if still off
        meta, drawn, _ = self.deliver(["C major"] * 4, [2, 1, 3, 2])
        self.assertEqual((drawn, meta["words"]["heard"]), (4, 3))
        self.assertRegex(" ".join(meta["warnings"]), "3 of 10 words")

    def test_a_take_without_singing_never_wins_for_its_key(self):
        off, asked = "Eb minor", "A major"
        meta, drawn, _ = self.deliver([off, asked, asked], [9, 0, 8], key=asked)
        self.assertEqual((drawn, meta["seed"], meta["words"]["heard"]), (3, 100 + 2 * sound.KEY_RETRY_SEED_OFFSET, 8))
        self.assertNotIn("warnings", meta)
        meta, drawn, _ = self.deliver([off, asked, asked, asked], [9, 0, 1, 0], key=asked)
        self.assertEqual((drawn, meta["seed"], meta["words"]["heard"]), (4, 100, 9))
        self.assertRegex(" ".join(meta["warnings"]), "the words came before the key")
        self.assertRegex(" ".join(meta["warnings"]), "Requested key A major")

    def test_when_every_take_misses_the_best_one_comes_with_what_is_off(self):
        meta, drawn, _ = self.deliver(["Eb minor"] * 4, [2, 1, 3, 2], key="A major", tempo=90.0)
        said = " ".join(meta["warnings"])
        self.assertEqual((drawn, meta["takes_tried"], meta["seed"]), (4, 4, 100 + 2 * sound.KEY_RETRY_SEED_OFFSET))
        for part in ("Requested key A major", "Requested tempo 120 BPM", "3 of 10 words"):
            self.assertIn(part, said)
        again, _, _ = self.deliver(["Eb minor"] * 4, [2, 1, 3, 2], key="A major", tempo=90.0)
        self.assertEqual(again["seed"], meta["seed"])

    def test_further_takes_for_the_words_say_nothing_wrong_about_the_key(self):
        meta, drawn, _ = self.deliver(["A major"] * 4, [3, 2, 1, 2], key="A major")
        self.assertEqual((drawn, meta["seed"], meta["key_action"], meta["key_corrected"]), (4, 100, "none", False))
        meta, drawn, _ = self.deliver(["A major"] * 2, [3, 10])
        self.assertEqual((drawn, meta["key_action"], meta["key_corrected"]), (2, "seed_retry", False))

    def test_a_loud_end_is_wanted_where_the_piece_is_cut(self):
        loud = {"dead_silence": False, "broken_ending": True, "cut_severity": 1.2}
        meta, drawn, _ = self.deliver(["C major"], [10], health=loud, ending="cut")
        self.assertEqual(drawn, 1)
        self.assertNotIn("warnings", meta)
        meta, drawn, _ = self.deliver(["C major"] * 4, [10] * 4, health=loud)
        self.assertEqual(drawn, 4)
        self.assertRegex(" ".join(meta["warnings"]), "ends abruptly")

    def test_drums_and_batches_say_one_take(self):
        meta, drawn, _ = self.deliver(["C major"] * 2, [10] * 2, batch_size=2)
        self.assertEqual((drawn, meta["take_select"], meta["takes_tried"]), (1, "single", 1))

    def test_the_estimate_holds_four_takes_and_their_word_checks(self):
        import job_timing
        import steer

        def high(**options):
            step = main.validate({"goal": "music", "prompt": "Folk song", "seconds": 45, "seed": 1, "bpm": 120, **options})["steps"][0]
            with tempfile.TemporaryDirectory(dir=self.scratch) as home:
                return job_timing.estimate([step], steer.backend, costs=[({"id": step["id"], "seconds": 10}, None)],
                                           home=Path(home))["steps"][0]["seconds"][1]

        once, full = high(take_select="single"), high()
        sung_once, sung = high(take_select="single", lyrics=LYRICS), high(lyrics=LYRICS)
        self.assertAlmostEqual(full - once, 3 * 13, delta=.01)
        self.assertAlmostEqual(sung_once - once, 45 * .8, delta=.01)
        self.assertAlmostEqual(sung - full, 4 * 45 * .8, delta=.01)

    def test_without_a_recogniser_the_choice_stays_and_the_result_says_so(self):
        off, asked = "Eb minor", "A major"
        meta, drawn, counted = self.deliver([off, asked], [], key=asked, installed=False)
        self.assertEqual((drawn, counted, meta["seed"]), (2, 0, 100 + sound.KEY_RETRY_SEED_OFFSET))
        self.assertNotIn("words", meta)
        self.assertRegex(" ".join(meta["warnings"]), "not checked")
        meta, drawn, _ = self.deliver([off, asked], [9, RuntimeError("no memory")], key=asked)
        self.assertEqual((drawn, meta["seed"]), (2, 100 + sound.KEY_RETRY_SEED_OFFSET))
        self.assertNotIn("words", meta)
        self.assertRegex(" ".join(meta["warnings"]), "not checked: RuntimeError: no memory")

    def test_the_plan_says_when_words_cannot_be_checked(self):
        song = {"id": "s", "kind": "music", "prompt": "x", "lyrics": LYRICS}
        with mock.patch.object(song_words, "installed", return_value=False):
            self.assertRegex(song_words.missing_note(song), "^s: .*install")
            self.assertIsNone(song_words.missing_note({"id": "s", "kind": "music", "prompt": "x"}))
        with mock.patch.object(song_words, "installed", return_value=True):
            self.assertIsNone(song_words.missing_note(song))

    def edit(self, source, part, start, lyrics, *, mode="repaint", deaf=()):
        """Check an edit of a piece that sings one listed word a second (None: no singing). `deaf`: looks without words."""
        import audioqa
        rate, names = 10, [None]
        looked = []

        def tape(sung):
            for word in sung:
                if word not in names:
                    names.append(word)
            return np.repeat([names.index(word) for word in sung], rate).astype(float)[:, None]

        def listen(samples, rate, *, language, device):
            looked.append(len(samples) // rate)
            ids = [int(v) for v in samples[rate // 2:: rate, 0]]
            sung = [] if len(looked) in deaf else [(at, names[i]) for at, i in enumerate(ids) if i]
            return {"transcript": " ".join(word for _, word in sung),
                    "words": [{"word": word, "start": at, "end": at + 1} for at, word in sung]}

        before = tape(source)
        after = np.concatenate([before[:start * rate], tape(part), before[(start + len(part)) * rate:]])
        with mock.patch.object(audioqa, "transcribe_samples", side_effect=listen):
            found = song_words.check_edit(before, after, start * rate, (start + len(part)) * rate, rate, {"lyrics": lyrics})
        return found and song_words.report_edit(found, mode)

    def test_overlap_cannot_sing_a_second_chorus_for_a_silent_extension(self):
        source = [None] * 12 + ["green", "river", "bend"] + [None] * 5
        result = self.edit(source, [None] * 4, 20, "green river bend\ngreen river bend", mode="extend")
        self.assertIsNotNone(result)
        facts, notes = result
        self.assertEqual((facts["lines"], facts["heard"]), ([2, 2], 0))
        self.assertTrue(notes)

    def test_a_repeated_line_inside_a_long_edit_counts_once_per_performance(self):
        part = [None] * 12 + ["green", "river", "bend"] + [None] * 5
        facts, notes = self.edit([None] * 20, part, 0, "green river bend\n" * 3)
        self.assertEqual(facts["heard"], 3)
        self.assertTrue(notes)

    def test_neighbouring_words_do_not_count_in_a_silent_repaint(self):
        facts, notes = self.edit(["red", None, None, "blue"], [None, None], 1, "red blue")
        self.assertEqual(facts["heard"], 0)
        self.assertTrue(notes)

    def test_an_edit_answers_only_for_the_words_of_its_own_part(self):
        one, two, three = "Morning light across the floor", "Carry me over silver water", "Seven years beneath the stars"
        song = f"[Verse]\n{one}\n[Chorus]\n{two}\n[Verse]\n{three}"
        rest, a, b, c = [None] * 5, one.split(), two.split(), three.split()
        source = rest + a + b + c + rest
        good = {"asked": 5, "heard": 5, "lines": [2, 2], "recogniser": song_words.RECOGNISER}
        self.assertEqual(self.edit(source, b, 10, song), (good, []))
        facts, notes = self.edit(source, rest, 10, song)            # the edit lost its own line
        self.assertEqual((facts["asked"], facts["heard"], facts["missing_lines"]), (5, 0, [2]))
        self.assertRegex(notes[0], "0 of 5 words were heard there; try another seed or a longer region")
        self.assertRegex(notes[1], 'line 2 "Carry me over silver water"')
        self.assertNotIn("seconds", " ".join(notes))
        # Nothing to say about an intro, an ending or a solo, though the job holds the lyrics of the whole song.
        self.assertIsNone(self.edit(source, rest, 0, song))
        self.assertIsNone(self.edit(source, rest, 20, song))
        self.assertIsNone(self.edit(a + rest + b + c, rest, 5, song))
        self.assertIsNone(self.edit(source, rest, 25, song, mode="extend"))
        # A chorus on both sides is not taken for the one that the edit should sing.
        chorus = f"{two}\n{one}\n{two}"
        self.assertEqual(self.edit(b + a + b, a, 5, chorus)[0]["lines"], [2, 2])
        self.assertEqual(self.edit(b + a + b, rest, 5, chorus)[0]["missing_lines"], [2])
        # Lyrics for the changed part alone.
        self.assertEqual(self.edit(rest * 3, b, 5, two), ({**good, "lines": [1, 1]}, []))
        self.assertEqual(len(self.edit(rest * 3, rest, 5, two)[1]), 2)

    def test_an_extension_is_asked_for_the_lines_that_the_source_does_not_sing(self):
        one, two = "Morning light across the floor", "Carry me over silver water"
        song, a, b = f"{one}\n{two}", one.split(), two.split()
        self.assertEqual(self.edit(a, b, 5, song, mode="extend")[0]["lines"], [2, 2])
        facts, notes = self.edit(a, [None] * 6, 5, song, mode="extend")
        self.assertEqual(facts["missing_lines"], [2])
        self.assertRegex(notes[0], "added part are missing.*more seconds")
        facts, notes = self.edit(a, b[:2], 5, song, mode="extend")
        self.assertEqual((facts["cut_line"], len(notes)), (2, 2))
        self.assertRegex(notes[1], "cut off at the end")

    def test_a_line_misheard_outside_is_not_blamed_on_an_instrumental_part(self):
        one, two = "Morning light across the floor", "Carry me over silver water"
        song, rest = f"{one}\n{two}", [None] * 6
        # The first look at what follows hears nothing, a later one does.
        self.assertIsNone(self.edit(rest + one.split() + two.split() + rest, rest, 0, song, deaf=(1,)))
        # The changed part alone is not understood, with the music around it it is.
        edited = self.edit(one.split() + rest, two.split() + [None], 5, song, deaf=(2, 3))
        self.assertEqual((edited[0]["heard"], edited[1]), (5, []))
        # No look ever hears line 1, and nobody sang in this part before: a fact without a warning.
        facts, notes = self.edit(rest + rest + two.split(), rest, 0, song)
        self.assertEqual((facts["missing_lines"], notes), ([1], []))

    def test_repainted_and_extended_songs_count_words_like_new_songs(self):
        import wave

        with tempfile.TemporaryDirectory(dir=self.scratch) as tmp:
            root = Path(tmp)
            src = root / "source.wav"
            pcm = (np.sin(np.arange(96000) * 0.02) * 6000).astype("<i2")
            with wave.open(str(src), "wb") as wf:
                wf.setparams((1, 2, 48000, 0, "NONE", ""))
                wf.writeframes(pcm.tobytes())

            def fake_worker(spec, source, work, log):
                samples = np.repeat((np.sin(np.arange(spec["length"]) * 0.03) * 0.2)[:, None], 2, axis=1)
                samples.astype("<f4").tofile(work / "edit.f32")
                return {"device": "cpu", "peak_allocated_bytes": 0}

            rel_src = src.relative_to(ROOT).as_posix()
            for mode, extra in (("repaint", {"region": [0.5, 1.5]}), ("extend", {"seconds": 3.0})):
                with self.subTest(mode=mode):
                    brief = {"goal": "music", "engine": "acestep_base", "mode": mode, "input": rel_src,
                             "prompt": "Soft vocal bridge", "lyrics": LYRICS, "seed": 44, **extra}
                    with mock.patch.object(song_words, "installed", return_value=False):
                        plan_doc = main.plan(brief)
                        self.assertTrue(any("not checked" in w for w in plan_doc.get("warnings", ())))
                        out_no_rec = root / f"{mode}_norec"
                        out_no_rec.mkdir()
                        with mock.patch.object(sound, "_ace_worker", side_effect=fake_worker):
                            sound.sound(plan_doc["steps"][0], out_no_rec, lambda _: src, None)
                        meta_no_rec = json.loads((out_no_rec / "audio.json").read_text())
                        self.assertNotIn("words", meta_no_rec)
                        self.assertTrue(any("not checked" in w for w in meta_no_rec.get("warnings", ())))

                    for heard, expect_warn in ((9, False), (2, True)):
                        out_dir = root / f"{mode}_{heard}"
                        out_dir.mkdir()
                        step_cfg = main.validate(brief)["steps"][0]
                        with mock.patch.object(sound, "_ace_worker", side_effect=fake_worker), \
                                mock.patch.object(song_words, "installed", return_value=True), \
                                mock.patch.object(song_words, "count", return_value=heard) as counter:
                            sound.sound(step_cfg, out_dir, lambda _: src, None)
                        self.assertEqual(counter.call_count, 1)
                        meta = json.loads((out_dir / "audio.json").read_text())
                        self.assertEqual((meta["words"]["asked"], meta["words"]["heard"]), (10, heard))
                        if expect_warn:
                            self.assertRegex(" ".join(meta.get("warnings", ())), "2 of 10 words")
                        else:
                            self.assertNotIn("warnings", meta)


if __name__ == "__main__":
    unittest.main()
