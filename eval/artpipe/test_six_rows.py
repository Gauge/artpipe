"""The rows of a list of clothes: doubtful ones first, one line corrects a word."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import paths  # noqa: E402
import six_rows  # noqa: E402

LIKE = {"hat": {"openings": ["neck"], "binding": "soft", "lies": "round", "over": ["body"]},
        "feather": {"openings": [], "binding": "soft", "lies": "on", "over": ["body"], "unsure": ["lies"]}, "belt": {"openings": ["waist"], "binding": "soft", "lies": "round", "over": ["body"]}}


class Rows(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.root = Path(self.dir.name) / "guide"
        (self.root / "2-layers").mkdir(parents=True)
        (self.root / "character.json").write_text(json.dumps({"id": "guide 1"}))
        self.book = Path(self.dir.name) / "output/six/guide_1/_wardrobe/list.json"
        self.book.parent.mkdir(parents=True)
        self.write(LIKE)
        at = mock.patch.object(paths, "code_root", Path(self.dir.name))
        at.start()
        self.addCleanup(at.stop)

    def write(self, like):
        self.book.write_text(json.dumps({"answer": [{"id": n, "name": f"brown {n}", "type": "hat"} for n in LIKE] + [{"id": "hair", "name": "hair", "type": "hair"}], "grown": [], "like": like,
                                         "open": ["shirt (grey shirt): seen in 1 of 3 passes only, left out, but nobody knows", "belt: its mark also shows hat, look at it"], "unsaid": []}))

    def like(self):
        return json.loads(self.book.read_text())["like"]

    def test_doubtful_rows_stand_first_with_the_reason_and_the_line_that_corrects_them(self):
        got = six_rows.listed(self.root)
        self.assertEqual([x["row"] for x in got["doubtful"]], ["feather", "belt"])
        self.assertEqual([x["row"] for x in got["rows"]], ["hat"])   # hair has no such words
        self.assertIn("lies", got["doubtful"][0]["doubt"][0])
        self.assertEqual(len(got["left_out"]), 1)
        self.assertIn("--fix feather", got["fix"])

    def test_one_line_corrects_the_list_and_the_finished_step(self):
        step = self.root / "2-layers/step.json"
        step.write_text(json.dumps({"layers": [{"id": "feather", "over": ["body"], "seed": 7}, {"id": "hat", "over": ["body"]}]}))
        said = six_rows.fix(self.root, "feather", "over=hat lies=on")
        self.assertIn("over is now hat", said)
        self.assertEqual(self.like()["feather"]["over"], ["hat"])
        self.assertEqual(json.loads(step.read_text())["layers"][0], {"id": "feather", "over": ["hat"], "seed": 7, "lies": "on"})
        self.assertEqual(self.like()["hat"], LIKE["hat"])
        self.assertEqual([x["row"] for x in six_rows.listed(self.root)["doubtful"]], ["belt"])      # corrected, so no doubt is left

    def test_a_correction_made_before_the_step_is_finished_comes_in_later(self):
        self.write({})
        six_rows.fix(self.root, "hat", "openings=")
        self.assertEqual(self.like(), {})                            # else the questions would never be asked
        own = six_rows.keep(self.root, {"layers": [{"id": "hat", "openings": ["neck"]}, {"id": "belt"}]})
        self.assertEqual(own["layers"], [{"id": "hat", "openings": []}, {"id": "belt"}])

    def test_a_wrong_word_changes_nothing_and_names_the_right_ones(self):
        for row, text, says in (("cap", "over=hat", "rows are"), ("feather", "over=cap", "It takes"), ("feather", "colour=red", "word=value"), ("feather", "lies=on,hangs", "one word"), ("feather", "", "Nothing"),
                                ("feather", "over=feather", "itself")):
            with self.assertRaisesRegex(ValueError, says):
                six_rows.fix(self.root, row, text)
        self.assertEqual(self.like(), LIKE)
        self.assertFalse((self.root / "_rows.json").exists())


if __name__ == "__main__":
    unittest.main()
