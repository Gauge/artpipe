"""One-shot music keeps an ending at the asked length: joins, fades, short takes and holes."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import music_ending

RATE = 48000


def tune(bars, *, bpm=120, ending=True, seed=3):
    """Four chords in turn, a click on each beat, and a held last chord that dies away."""
    beat = round(60 / bpm * RATE)
    rng = np.random.default_rng(seed)
    t = np.arange(beat) / RATE
    click = rng.standard_normal(beat) * np.exp(-60 * t) * 0.3
    out = []
    for i in range(bars * 4):
        root = (220.0, 174.6, 261.6, 196.0)[i // 4 % 4]
        tone = sum(np.sin(2 * np.pi * root * r * t + 0.3 * k) for k, r in enumerate((1, 1.25, 1.5, 2)))
        out.append(tone * 0.12 * (0.5 + 0.5 * np.exp(-4 * t)) + click * (1.6 if i % 4 == 0 else 1))
    if ending:
        t = np.arange(round(2.5 * RATE)) / RATE
        out.append(sum(np.sin(2 * np.pi * 220 * r * t) for r in (1, 1.25, 1.5, 2)) * 0.14 * np.exp(-2.2 * t))
    mono = np.concatenate(out).astype(np.float32)
    return np.stack([mono, mono], axis=1)


def silence(seconds):
    return np.zeros((round(seconds * RATE), 2), np.float32)


def quiet_tail(x):
    level = music_ending.levels(x, RATE)
    return (len(level) - 1 - np.flatnonzero(level > music_ending.SILENT_DB)[-1]) * music_ending.HOP


class EndingTests(unittest.TestCase):
    def finish(self, x, seconds, **kw):
        out, report = music_ending.finish(x, round(seconds * RATE), RATE, bpm=120, **kw)
        self.assertTrue(np.isfinite(out).all())
        self.assertLess(np.abs(out[-1]).max(), 1e-3)
        return out, report

    def test_a_longer_take_is_joined_by_whole_bars_and_keeps_its_own_ending(self):
        take = np.concatenate([tune(18), silence(3)])  # over at 38.5 s
        out, report = self.finish(take, 30)
        self.assertEqual((len(out), report["ending"], len(report["removed"])), (30 * RATE, "natural", 1))
        bars = report["removed"][0]["seconds"] / 2
        self.assertAlmostEqual(bars, round(bars), delta=0.05)
        self.assertLessEqual(quiet_tail(out), 1.1)
        # The last chord is the take's own, sample for sample apart from the closing fade.
        end = len(out) - round(max(quiet_tail(out), 0.5) * RATE)
        piece = out[end - RATE: end - RATE // 4, 0]
        search = take[36 * RATE: 39 * RATE, 0]
        score = np.correlate(search[::8], piece[::8], "valid")
        self.assertGreater(score.max() / np.sum(piece[::8] ** 2), 0.98)

    def test_no_join_that_would_move_the_accents(self):
        # About 5.5 to 7.4 s are too many: beats fit in there, but no whole number of these long bars.
        _, report = self.finish(np.concatenate([tune(18), silence(3)]), 31.9, beats_per_bar=8)
        self.assertEqual((report["ending"], report["removed"]), ("fade", []))

    def test_a_short_take_is_lengthened_or_its_real_length_stated(self):
        take = np.concatenate([tune(11), silence(6)])  # over at 24.5 s
        out, report = self.finish(take, 30)
        self.assertEqual((len(out), report["ending"], len(report["repeated"])), (30 * RATE, "natural", 1))
        out, report = self.finish(take, 30, sung=True)
        self.assertEqual((report["removed"], report["repeated"], report["ending"]), ([], [], "natural"))
        self.assertAlmostEqual(len(out) / RATE, 24.2, delta=0.5)

    def test_a_song_or_an_endless_take_fades_at_the_asked_length(self):
        for take, sung in ((np.concatenate([tune(18), silence(2)]), True), (tune(20, ending=False), False)):
            out, report = self.finish(take, 30, sung=sung)
            self.assertEqual((len(out), report["ending"], report["removed"]), (30 * RATE, "fade", []))
            np.testing.assert_allclose(out[RATE: 25 * RATE], take[RATE: 25 * RATE], atol=1e-6)

    def test_a_quiet_ending_is_kept_and_unrelated_places_are_not_joined(self):
        take = tune(15, ending=False)
        take[-6 * RATE:] *= np.linspace(1, 0.01, 6 * RATE, dtype=np.float32)[:, None] ** 2
        out, report = self.finish(np.concatenate([take, silence(2)]), 30)
        self.assertEqual((report["ending"], report["removed"]), ("natural", []))
        np.testing.assert_allclose(out[RATE: 28 * RATE], take[RATE: 28 * RATE], atol=1e-6)
        rng = np.random.default_rng(1)
        t = np.arange(RATE // 2) / RATE
        notes = [sum(np.sin(2 * np.pi * f * t) for f in rng.uniform(80, 6000, 5)) * 0.1 for _ in range(80)]
        never = np.concatenate(notes)  # no two half seconds alike
        out, report = self.finish(np.concatenate([np.stack([never, never], 1).astype(np.float32), silence(2)]), 30)
        self.assertEqual((report["ending"], report["removed"]), ("fade", []))

    def test_a_long_faint_decay_does_not_cost_bars(self):
        take = tune(13)     # the last chord is over at 28.5 s, then a room rings on almost unheard
        ring = np.sin(2 * np.pi * 220 * np.arange(6 * RATE) / RATE) * 0.25 * 10 ** (-38 / 20)
        take = np.concatenate([take, np.stack([ring, ring], axis=1).astype(np.float32), silence(0.5)])
        out, report = self.finish(take, 30)
        self.assertEqual((len(out), report["ending"], report["removed"]), (30 * RATE, "natural", []))
        np.testing.assert_array_equal(out[: 28 * RATE], take[: 28 * RATE])

    def test_holes_are_exceptions_in_the_music_not_its_character(self):
        x = tune(18)
        hole = x.copy()
        hole[12 * RATE: round(13.5 * RATE)] = 0
        level = music_ending.levels(hole, RATE)
        self.assertEqual(len(music_ending.holes(level)), 1)
        self.assertEqual(music_ending.holes(level, "Sparse piano with long pauses"), [])
        out, report = self.finish(hole, 30)
        self.assertEqual((report["holes"], len(out)), ([], 30 * RATE))
        out, report = self.finish(hole, 30, sung=True)
        self.assertEqual(len(report["holes"]), 1)
        rests = x.copy()
        for i in range(8):
            rests[(3 + 4 * i) * RATE: round((3.8 + 4 * i) * RATE)] = 0
        self.assertEqual(music_ending.holes(music_ending.levels(rests, RATE)), [])
        # A sound left over behind the ending does not count as music, nor a lone sound before the start.
        stub = np.concatenate([tune(14), silence(4), x[: RATE // 2], silence(0.5)])
        self.assertAlmostEqual(music_ending.music_end(music_ending.levels(stub, RATE)) * music_ending.HOP, 30.2, delta=0.5)
        early = np.concatenate([x[: RATE // 4], silence(1.6), x])
        out, _ = self.finish(early, 30, sung=True)
        self.assertEqual(music_ending.quiet_spans(music_ending.levels(out, RATE), 0.5), [])
        self.assertGreater(np.abs(out[: RATE // 10]).max(), 0.1)

    def test_a_take_that_stops_while_loud_fades(self):
        take = np.concatenate([tune(16, ending=False)[: round(29.6 * RATE)], silence(5)])
        out, report = self.finish(take, 30)
        self.assertEqual((report["ending"], report["removed"], len(out)), ("fade", [], 30 * RATE))
        self.assertGreaterEqual(report["fade_seconds"], 3.0)
        longer = np.concatenate([tune(18, ending=False), silence(5)])  # nothing to join towards
        self.assertEqual(self.finish(longer, 30)[1]["ending"], "fade")

    def test_a_silent_take_is_reported_as_silence(self):
        _, report = self.finish(silence(40), 30)
        self.assertEqual(report["holes"], [[0.0, 30.0]])


if __name__ == "__main__":
    unittest.main()
