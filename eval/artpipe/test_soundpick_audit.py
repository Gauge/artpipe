"""A damaged CLAP result or an empty take must not win the audition."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from capabilities.soundpick import run as picker


class SoundPickAuditTests(unittest.TestCase):
    def setUp(self):
        self.step = dict(prompt="rain", device="cpu", allow=[], max_fault=1.05, max_voice=.45, max_burst=2.2)
        self.texts = np.eye(1 + 3 * len(picker.FAULTS))
        self.audio = self.texts[:1]
        self.take = np.ones((480, 1))

    def judge(self, heard, samples, texts=None):
        result = (heard, self.texts if texts is None else texts, "cpu")
        names = [str(i) for i in range(len(samples))]
        with (patch.object(picker, "read", side_effect=[(x, 48000) for x in samples]),
              patch.object(picker.audioqa, "clap_embeddings", return_value=result)):
            return picker.judged(names, names, self.step)

    def test_bad_embeddings_never_count_as_a_good_fit(self):
        for heard in ([], [self.audio[:0]], [self.audio * 0], [self.audio[:, :1]], [self.audio * np.nan]):
            with self.subTest(heard=heard), self.assertRaisesRegex(ValueError, "CLAP"):
                self.judge(heard, [self.take])
        for texts in (self.texts[:1], self.texts * 0, self.texts * np.nan):
            with self.subTest(texts=texts), self.assertRaisesRegex(ValueError, "CLAP"):
                self.judge([self.audio], [self.take], texts)

    def test_short_and_silent_takes_lose_without_hiding_the_good_take(self):
        rows = self.judge([self.audio] * 3, [self.take[:1], self.take * 0, self.take])
        self.assertEqual([row["good"] for row in rows], [False, False, True])
        self.assertIn("short", str(rows[0]["why"]))
        self.assertIn("silent", str(rows[1]["why"]))

    def test_audioqa_cannot_report_a_perfect_match_for_a_failed_embedding(self):
        import audioqa

        text = self.texts[:1]
        for heard, words in [(self.audio, text[:0]), (self.audio, text * 0),
                             (self.audio[:0], text), (self.audio * 0, text),
                             (self.audio[:, :1], text), (self.audio * np.nan, text)]:
            with (self.subTest(heard=heard, text=words),
                  patch.object(audioqa, "clap_embeddings", return_value=([heard], words, "cpu")),
                  self.assertRaisesRegex(ValueError, "CLAP")):
                audioqa.score_clap(self.take, 48000, "rain")
        with (patch.object(audioqa, "clap_embeddings", return_value=([], text, "cpu")),
              self.assertRaisesRegex(ValueError, "CLAP")):
            audioqa.score_clap(self.take, 48000, "rain")
