"""One main block per job: the list route shows, and what ./art check reports about it."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import block_jobs
import held
import main
import steer
import model_profiles as profiles


class BlockJobs(unittest.TestCase):
    def test_every_kind_and_goal_has_a_valid_job(self):
        self.assertEqual(block_jobs.problems(main.ROUTE, steer.FLOWS), {})

    def test_list_names_every_kind_once_or_leaves_it_to_its_main_block(self):
        shown = steer.route(None, main.KINDS, main.ROUTE)
        listed = {name for rows in shown["blocks"].values() for name in rows}
        tools = {name for names in shown["tools"].values() for name in names.split()}
        self.assertFalse(listed & tools)
        for kind in held.offered(list(main.ROUTE)):
            if kind in profiles.ALIAS_OF:
                continue
            place = block_jobs.place(kind)
            self.assertTrue(place.get("tool") or place.get("main_block"), kind)
            self.assertEqual("tool" in place and kind not in listed, kind in tools, kind)

    def test_music_index_distinguishes_a_song_from_a_looping_score(self):
        music = steer.route(None, main.KINDS, main.ROUTE)["blocks"]["music pieces"]
        self.assertIn("lyrics", music["music"])
        self.assertIn("loops", music["score"])
        self.assertEqual(steer.route("music", main.KINDS, main.ROUTE)["steps"], ["music"])

    def test_a_helper_still_answers_and_names_its_main_block(self):
        for kind in block_jobs.helpers("repaint"):
            with self.subTest(kind=kind):
                route = steer.route(kind, main.KINDS, main.ROUTE)
                self.assertEqual(route["main_block"], "repaint")
                self.assertNotIn("helpers", route)
        self.assertIn("repair", steer.route("repaint", main.KINDS, main.ROUTE)["helpers"])

    def test_check_reports_a_missing_or_wrong_job(self):
        with patch.dict(block_jobs.BUILTIN):
            del block_jobs.BUILTIN["repair"]
            self.assertIn("job of repair", block_jobs.problems(main.ROUTE, steer.FLOWS))
            block_jobs.BUILTIN["repair"] = {"helps": "outpaint"}
            wrong = block_jobs.problems(main.ROUTE, steer.FLOWS)["job of repair"]
            self.assertIn("not a main block", wrong)


if __name__ == "__main__":
    unittest.main()
