"""Tests for the round-15 vision study (no network, no model)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vision_r15 as A  # noqa: E402
import vision_r15_crops as C  # noqa: E402

FLAWED = {"id": "a", "size": [1000, 1000], "path": "x", "flaws": [{"type": "hands", "severity": "major", "region": [0.1, 0.1, 0.3, 0.3]}],
          "single": [{"type": "text", "severity": "minor", "region": [0.7, 0.7, 0.9, 0.9]}]}
CLEAN = {"id": "b", "size": [4000, 3000], "path": "x", "flaws": [], "single": []}


def look(item, findings, sample=1, name="whole"):
    return {"item": item, "look": name, "sample": sample, "secs": 2.0, "tokens": 5, "findings": findings}


def hand(box):
    return {"type": "hands", "box": box, "note": ""}


class VisionR15Tests(unittest.TestCase):
    def test_parse_never_reads_a_bad_answer_as_clean(self):
        self.assertIsNone(A.parse("I see nothing wrong", [0, 0, 1, 1]))
        self.assertIsNone(A.parse('{"verdict": "ok"}', [0, 0, 1, 1]))
        self.assertEqual(A.parse('{"flaws": []}', [0, 0, 1, 1]), [])
        f = A.parse('```json\n{"flaws":[{"type":"Hands","box":[0,0,500,1000],"note":"n"}]}\n```', [0.5, 0.5, 1, 1])[0]
        self.assertEqual((f["type"], f["box"]), ("hands", [0.5, 0.5, 0.75, 1.0]))

    def test_native_side_only_shrinks_above_the_cap(self):
        self.assertEqual(A.native_side([1024, 1024], "qwen4"), 1024)
        self.assertLessEqual(A.native_side([4000, 3000], "qwen4") ** 2 * 0.75, 3.6e6)

    def test_score_counts_catches_single_marks_and_missing(self):
        run = {"a": {1: look("a", [hand([0.1, 0.1, 0.3, 0.3]), {"type": "text", "box": [0.7, 0.7, 0.9, 0.9], "note": ""}])},
               "b": {1: look("b", [hand([0, 0, 0.1, 0.1])])}}
        s = A.score([FLAWED, CLEAN, dict(CLEAN, id="c")], [run])
        self.assertEqual(s["missing"], ["c"])
        self.assertEqual(s["all"]["flaws_caught"]["rate"], 1.0)
        self.assertEqual(s["all"]["single_marks_per_flawed"]["k"], 1)
        self.assertEqual(s["all"]["unlabelled_per_flawed"]["k"], 0)
        self.assertEqual(s["all"]["clean_images_flagged"]["k"], 1)
        self.assertEqual(s["text"]["clean_images_flagged"]["k"], 0)

    def test_vote_counts_samples_not_repeats(self):
        box = [0.1, 0.1, 0.3, 0.3]
        self.assertEqual(A.merged([look("a", [hand(box), hand(box)])], 2), [])
        self.assertEqual(len(A.merged([look("a", [hand(box)]), look("a", [hand(box)], 2)], 2)), 1)

    def test_judge_keeps_confirmed_findings_and_never_clears_an_unjudged_picture(self):
        r = look("a", [hand([0, 0, 0.1, 0.1]), hand([0.5, 0.5, 0.6, 0.6])]) | {"rid": "a:1"}
        v = [{"rid": "a:1#0", "real": True, "secs": 1, "tokens": 1}, {"rid": "a:1#1", "real": False, "secs": 1, "tokens": 1}]
        self.assertEqual(len(A.keep_judged([r], v)[0]["findings"]), 1)
        self.assertEqual(A.keep_judged([r], v[:1])[0]["error"], "not judged")
        self.assertEqual(r["secs"], 2.0)
        t = look("a", [{"type": "text", "box": [0, 0, 1, 1], "note": ""}]) | {"rid": "a:1"}
        self.assertEqual(len(A.keep_judged([t], [], ("text",))[0]["findings"]), 1)

    def test_confirmation_keeps_text_and_agreed_places_only(self):
        box, far = [0.1, 0.1, 0.3, 0.3], [0.6, 0.6, 0.8, 0.8]
        r = look("a", [hand(box), hand(far), {"type": "text", "box": far, "note": ""}])
        got = A.confirmed([r], [[look("a", [hand(box)], 2), look("a", [], 3)]], 1)[0]
        self.assertEqual([f["type"] for f in got["findings"]], ["hands", "text"])
        self.assertEqual(got["secs"], 6.0)

    def test_gate_rejects_at_the_asked_number_of_looks_and_skips_incomplete_pictures(self):
        rows = [FLAWED, CLEAN, dict(CLEAN, id="c")]
        run = {"a": {1: look("a", [hand([0, 0, 1, 1])]), 2: look("a", [], 2)}, "b": {1: look("b", []), 2: look("b", [], 2)}, "c": {1: look("c", [])}}
        one, two = A.gate(rows, [run], 1), A.gate(rows, [run], 2)
        self.assertEqual((one["pictures"], one["missing"], one["accepted"]["k"], one["major"]["k"]), (2, 1, 1, 0))
        self.assertEqual((two["accepted"]["k"], two["major"]["k"]), (2, 1))

    def test_union_keeps_every_report_of_a_place_for_matching(self):
        wide, tight = hand([0.0, 0.0, 0.6, 0.3]), hand([0.1, 0.1, 0.3, 0.3])
        got = A.merged([look("a", [wide]), look("a", [tight], name="crop0")])
        self.assertTrue(any(A.hits(f, FLAWED["flaws"][0]) for f in got))

    def test_rows_drop_a_line_cut_by_a_power_loss(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "o.jsonl"
            p.write_text('{"rid": 1}\n{"rid": 2, "fin')
            self.assertEqual([r["rid"] for r in A.rows_of(p)], [1])

    def test_crop_requests_send_the_whole_picture_and_a_native_crop(self):
        q = A.build([CLEAN], "qwen4", crops={"b": [[0, 0, 0.5, 0.5]]})[0]
        self.assertEqual(q["images"][1]["side"], 2000)
        self.assertIn("image 2", q["prompt"])

    def test_crops_put_people_first_and_keep_a_place_for_a_busy_area(self):
        busy = [[0.0, 0.0, 0.5, 0.5], [0.5, 0.5, 1.0, 1.0]]
        got = C.pick([[0.0, 0.0, 0.4, 0.4], [0.6, 0.0, 0.8, 0.3], [0.3, 0.6, 0.5, 0.9]], busy, 3)
        self.assertEqual(len(got), 3)
        self.assertIn(busy[1], got)              # the first window mostly repeats a figure
        self.assertEqual(len(C.pick([[0.0, 0.0, 1.0, 1.0]], busy, 3)[:2]), 2)
        self.assertEqual(C.pick([], busy, 3), busy)


class SharedEngine(unittest.TestCase):
    def test_counts_others_and_drops_to_three_when_a_request_waits(self):
        import io
        load = {"running": 6, "queued": 0}
        with mock.patch.object(A.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(json.dumps(load).encode())):
            s = A.Shared("x", 8, 4, every=.01)
            rec = s.run(lambda: s.look() or {"rid": "a"})
            self.assertEqual((rec["others"], rec["queued_max"], s.limit()), (5, 0, 4))
            load["queued"] = 1; s.look()
            self.assertEqual(s.limit(), 3)
            s.waited -= 601
            self.assertEqual(s.limit(), 4)
            load.update(running=0, queued=0); s.look(); s.met -= 601
            self.assertEqual(s.limit(), 8)

    def test_waits_while_another_profile_is_loaded_or_the_router_is_silent(self):
        import io
        state = {"running": 0, "queued": 0, "profile": "ours", "loaded": True, "switching": False}
        with mock.patch.object(A.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(json.dumps(state).encode())):
            s = A.Shared("x", 4, profile="ours")
            self.assertEqual(s.limit(), 0)
            s.look(); self.assertEqual(s.limit(), 4)
            for change in ({"profile": "other"}, {"switching": True}, {"loaded": False}):
                kept = dict(state); state.update(change); s.look()
                self.assertEqual(s.limit(), 0, change)
                state.update(kept); s.look()
                self.assertEqual(s.limit(), 4)
        with mock.patch.object(A.urllib.request, "urlopen", side_effect=OSError):
            s.look()
        self.assertEqual(s.limit(), 0)

    def test_stop_file_lets_running_requests_finish_and_a_restart_asks_the_rest(self):
        with tempfile.TemporaryDirectory() as folder:
            reqs, out = Path(folder, "q.json"), Path(folder, "a.jsonl")
            reqs.write_text(json.dumps([{"rid": str(i)} for i in range(4)]))

            def answer(ep, q, a):
                if q["rid"] == "1":
                    Path(str(out) + ".stop").touch()
                return {"rid": q["rid"], "error": None}
            with mock.patch.object(A, "ask_one", answer), mock.patch("builtins.print"):
                A.main(["ask", "--requests", str(reqs), "--out", str(out), "--workers", "1"])
                self.assertEqual([r["rid"] for r in A.rows_of(out)], ["0", "1"])
                reqs.write_text(json.dumps([{"rid": i} for i in "023"]))
                A.main(["ask", "--requests", str(reqs), "--out", str(out), "--workers", "1"])
            self.assertEqual([r["rid"] for r in A.rows_of(out)], ["0", "1", "2", "3"])


if __name__ == "__main__":
    unittest.main()
