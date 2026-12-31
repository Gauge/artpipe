"""Checker comparison: first answers, unusable answers, paired differences and the selection rule."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vision_r15_checkers as C

HAND, GRAIN = {"type": "hands", "note": "bent"}, {"type": "artifact", "note": "grain"}
MAJOR = [{"type": "hands", "severity": "major"}]


def row(item, *found, sample=1, error=None, secs=10):
    return {"item": item, "sample": sample, "error": error, "findings": list(found), "secs": secs, "tokens": 5}


def run(*rows):
    return {(r["item"], r["sample"]): r for r in rows}


class Checkers(unittest.TestCase):
    def setUp(self):
        self.set = [{"id": f"g{i}", "flaws": []} for i in range(10)] + [{"id": f"m{i}", "flaws": MAJOR} for i in range(10)]
        fast = patch.object(C, "BOOTS", 200)
        fast.start(); self.addCleanup(fast.stop)

    def answers(self, good_kept, major_kept, secs=10):
        """keeps the first N good and the first N major pictures"""
        return run(*(row(f"{g}{i}", *([] if i < n else [HAND]), secs=secs) for g, n in (("g", good_kept), ("m", major_kept)) for i in range(10)))

    def test_first_answer_counts_and_a_failed_request_is_no_answer(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "a.jsonl")
            path.write_text("".join(json.dumps(r) + "\n" for r in (row("g0", error="TimeoutError: x"), row("g0", error="cut"), row("g0"), row("g1"))) + '{"item": "g2"')
            got = C.first_answers(path)
        self.assertEqual({k[0]: r["error"] for k, r in got.items()}, {"g0": "cut", "g1": None})
        self.assertTrue(C.rejects(got["g0", 1], "text_hands"))

    def test_rules_and_missing_looks(self):
        one = run(row("g0", GRAIN), row("g1", HAND), row("m0"), row("m0", HAND, sample=2), row("g0", sample=2))
        self.assertEqual(C.table(self.set, [one], "text_hands", 1), [("good", 1.0), ("good", 0.0), ("major", 1.0)])
        self.assertEqual(C.table(self.set, [one], "strict", 1), [("good", 0.0), ("good", 0.0), ("major", 1.0)])
        self.assertEqual(C.table(self.set, [one], "text_hands", 2), [("good", 1.0), ("major", 0.5)])
        self.assertEqual(C.table(self.set, [one], "text_hands", 2, reject_at=1), [("good", 1.0), ("major", 0.0)])
        self.assertEqual(C.table(self.set, [one], "text_hands", 2, reject_at=2), [("good", 1.0), ("major", 1.0)])

    def test_rates_and_paired_difference(self):
        old, new = self.answers(5, 4), self.answers(9, 1)
        t = C.table(self.set, [old, new], "text_hands", 1)
        self.assertEqual(C.stats(t, 1), {"accepted": .45, "good_kept": .5, "major_let_through": .4, "major_among_accepted": 4 / 9})
        d = C.spread(t, C.difference)
        self.assertEqual((d["good_kept"][0], d["major_let_through"][0], d["balance"][0]), (.4, -.3, .7))
        self.assertGreater(d["balance"][1], 0)
        none = C.spread(C.table(self.set, [self.answers(0, 0)], "text_hands", 1), C.stats)
        self.assertIsNone(none["major_among_accepted"])

    def test_pick_takes_the_faster_one_only_when_not_clearly_worse(self):
        got = C.pick(self.set, {"slow": self.answers(9, 1, 100), "quick": self.answers(8, 1, 20), "bad": self.answers(3, 8, 1)}, "text_hands", 1)
        self.assertEqual((got["winner"], got["level"]), ("quick", ["slow", "quick"]))

    def test_command_line_with_and_without_a_look_rule(self):
        with tempfile.TemporaryDirectory() as folder:
            labels, path = Path(folder, "set.json"), Path(folder, "a.jsonl")
            labels.write_text(json.dumps(self.set))
            path.write_text("".join(json.dumps(r) + "\n" for r in self.answers(9, 1).values()))
            for extra, want in (([], 0), (["--any-look"], 1), (["--reject-at", "1"], 1)):
                with patch("builtins.print") as said:
                    C.main(["rates", "--set", str(labels), "--run", f"a={path}", *extra])
                got = json.loads(said.call_args[0][0])
                self.assertEqual((got["reject_at"], got["good_kept"][0]), (want, .9))


if __name__ == "__main__":
    unittest.main()
