"""Review log and cache, ranked review, check trust and replay (tools/artpipe/reviewlog.py, reviewrank.py),
the cache hook in vlm_client, and the one-defect copies (eval/artpipe/refset/defects.py). No weights, no network."""

from pathlib import Path
import argparse
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
sys.path.insert(0, str(ROOT / "eval/artpipe/refset"))

import reviewlog  # noqa: E402
import reviewrank  # noqa: E402
import vlm_client  # noqa: E402


def figure_image(shift=0, hair=(40, 175, 175), w=320, h=520):
    a = np.full((h, w, 3), 200, np.uint8)
    cx = w // 2 + shift
    a[40:130, cx - 35:cx + 35] = hair
    a[60:70, cx + 20:cx + 30] = (230, 40, 60)          # a small red hair ornament
    a[130:270, cx - 40:cx + 40] = (240, 242, 250)
    a[270:460, cx - 85:cx + 85] = (175, 205, 240)
    a[460:500, cx - 30:cx + 30] = (65, 130, 225)
    return Image.fromarray(a)


def gate_row(ok=True, lean=0.0, palette=3.0, identity=0.9, advisory_fail=False):
    return {"identity_body": {"ok": identity >= 0.7, "value": identity, "limit": 0.7},
            "palette": {"ok": palette <= 6.0, "value": palette, "limit": 6.0},
            "turn_lean": {"ok": -0.4 <= lean <= 0.12, "value": {"lean": lean}, "limit": [-0.4, 0.12]},
            "resolution": {"ok": ok, "value": [832, 1216], "limit": [832, 1216]},
            "front_on_back": {"ok": True, "advisory": True, "would_fail": advisory_fail}}


class Base(unittest.TestCase):
    def setUp(self):
        scratch = ROOT / "data/artpipe/tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        self._tmp = tempfile.TemporaryDirectory(dir=scratch)
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        self.log = reviewlog.ReviewLog(self.tmp / "reviews.jsonl")


class LogAndCacheTest(Base):
    def test_the_log_stays_under_the_project(self):
        self.assertEqual(reviewlog.log_path().parts[-4:], ("data", "artpipe", "reviews", "log.jsonl"))
        with self.assertRaises(ValueError):
            reviewlog.ReviewLog(Path(ROOT.anchor) / "artpipe-outside" / "log.jsonl")

    def test_pixel_hash_follows_pixels_not_files(self):
        a, b = self.tmp / "a.png", self.tmp / "b.webp"
        figure_image().save(a)
        figure_image().save(b, lossless=True)
        self.assertEqual(reviewlog.pixel_hash(a), reviewlog.pixel_hash(b))
        changed = np.asarray(figure_image()).copy()
        changed[300, 160] = (0, 0, 0)                          # known-bad: one pixel differs
        self.assertNotEqual(reviewlog.pixel_hash(a), reviewlog.pixel_hash(Image.fromarray(changed)))

    def test_identical_request_is_served_from_the_log_and_marked_cached(self):
        calls = []

        def call():
            calls.append(1)
            return {"ok": True, "accept": False, "score": 4.0}

        key = dict(image="a" * 64, question="q", refs=["b" * 64], prompt_version="v1", model="m")
        first, row = reviewlog.cached_call(self.log, call=call, checks={"x": {"ok": True}}, **key)
        self.assertFalse(first.get("cached"))
        self.assertEqual((row["verdict"], row["score"], row["checks"]), ("reject", 4.0, {"x": {"ok": True}}))
        again, _ = reviewlog.cached_call(self.log, call=call, **key)
        self.assertTrue(again["cached"])
        self.assertEqual((len(calls), again["score"]), (1, 4.0))
        for change in ({"question": "other"}, {"prompt_version": "v2"}, {"model": "n"}, {"refs": []}):
            reviewlog.cached_call(self.log, call=call, **{**key, **change})
        self.assertEqual(len(calls), 5)
        reviewlog.cached_call(self.log, call=call, fresh=True, **key)    # controls skip the lookup
        self.assertEqual(len(calls), 6)
        st = reviewlog.stats(self.log)
        self.assertEqual((st["reviews"], st["cached"], st["live"]), (6, 1, 6))

    def test_failed_answers_and_controls_never_serve_as_cache(self):
        key = dict(image="c" * 64, question="q", model="m")
        reviewlog.cached_call(self.log, call=lambda: {"ok": False, "error": "HTTP 503"}, **key)
        ans, _ = reviewlog.cached_call(self.log, call=lambda: {"ok": True, "accept": True}, **key)
        self.assertFalse(ans.get("cached"))
        self.assertIsNone(self.log.lookup(reviewlog.request_key("d" * 64, "q", model="m")))

        def boom():
            raise TimeoutError("no reply")
        with self.assertRaises(TimeoutError):
            reviewlog.cached_call(self.log, call=boom, **dict(key, image="e" * 64))
        last = self.log.reviews()[-1]
        self.assertEqual((last["image"], last["ok"], last["verdict"]), ("e" * 64, False, None))
        self.assertIn("no reply", last["error"])

    def test_import_is_idempotent_and_hashes_paths(self):
        img = self.tmp / "v.png"
        figure_image().save(img)
        items = [{"image": str(img), "question": "blind review", "model": "panel", "score": 8, "verdict": "accept",
                  "reviewer_id": "r1", "group": "g"},
                 {"image": str(img), "question": "blind review", "model": "panel", "score": 5, "accept": False,
                  "reviewer_id": "r2", "group": "g"}]
        self.assertEqual(reviewlog.import_records(self.log, items, "old")["added"], 2)
        self.assertEqual(reviewlog.import_records(self.log, items, "old"), {"added": 0, "skipped": 2})
        rows = self.log.reviews()
        self.assertEqual({r["image"] for r in rows}, {reviewlog.pixel_hash(img)})
        self.assertEqual([r["verdict"] for r in rows], ["accept", "reject"])

    def test_split_vote_is_decided_by_the_mean_score(self):
        rows = [{"image": "i", "question": "q", "model": "m", "verdict": v, "score": s, "pass_score": 7.5}
                for v, s in (("accept", 8), ("reject", 6))]
        self.assertFalse(reviewlog.units(rows)[0]["accept"])         # mean 7.0 < 7.5
        rows[1]["score"] = 7.5
        self.assertTrue(reviewlog.units(rows)[0]["accept"])

    def test_units_report_the_model_and_question_they_pool(self):
        rows = [{"image": "i", "question": "q", "model": "m", "verdict": "accept"},
                {"image": "i", "question": "q", "model": "m", "verdict": "reject"}]
        unit = reviewlog.units(rows)[0]
        self.assertEqual((unit["image"], unit["question"], unit["model"]), ("i", "q", "m"))

    def test_import_keeps_an_explicit_key_and_dedupes_on_it(self):
        items = [{"image": "a" * 64, "question": "q", "model": "m", "verdict": "accept", "key": "k1",
                  "reviewer_id": "r1"},
                 {"image": "b" * 64, "question": "q", "model": "m", "verdict": "reject", "key": "k1",
                  "reviewer_id": "r1"}]
        self.assertEqual(reviewlog.import_records(self.log, items, "old"), {"added": 1, "skipped": 1})
        self.assertEqual([r["key"] for r in self.log.reviews()], ["k1"])

    def test_imported_rows_carry_the_schema_fields_and_not_the_input_shells(self):
        self.assertEqual(reviewlog.import_records(
            self.log, [{"image": "c" * 64, "question": "q", "model": "m", "accept": True, "score": 9}],
            "old")["added"], 1)
        row = self.log.reviews()[0]
        self.assertEqual(row["verdict"], "accept")                    # the accept flag became the verdict
        self.assertNotIn("accept", row)                               # the input shell is not stored twice

    def test_stats_counts_reviews_by_their_source(self):
        for k, src in enumerate(("live", "old", None)):
            row = {"image": str(k) * 64, "question": "q", "model": "m", "verdict": "accept"}
            if src:
                row["source"] = src
            self.log.record(**row)
        self.assertEqual(reviewlog.stats(self.log)["by_source"], {"live": 1, "old": 1, "?": 1})

    def test_the_show_action_takes_an_image_and_returns_its_stored_rows(self):
        img = "a" * 64
        self.log.record(image=img, question="q", model="m", verdict="accept")
        parser = argparse.ArgumentParser()
        reviewlog.add_parser(parser.add_subparsers())
        try:
            args = parser.parse_args(["reviews", "show", img, "--log", str(self.log.path)])
        except SystemExit:
            self.fail("the reviews show action must take an image argument")
        out = reviewlog.dispatch(args)
        self.assertEqual((out["ok"], out["image"]), (True, img))
        self.assertEqual([r["verdict"] for r in out["rows"]], ["accept"])


class VlmClientCacheTest(Base):
    def test_ask_is_logged_and_repeated_requests_are_cached(self):
        img = self.tmp / "v.png"
        figure_image().save(img)
        settings = self.tmp / "setup.json"   # the loopback test endpoint, declared self-hosted and accepted
        settings.write_text(json.dumps({"schema": "artpipe.setup/2", "settings": {"endpoints": {"env": {"location": "self-hosted", "terms": {"accepted_by": "user", "host": "127.0.0.1"}}}}}))
        env = {"ARTPIPE_VLM_URL": "http://127.0.0.1:9/v1", "ARTPIPE_VLM_MODEL": "test-model",
               "ARTPIPE_REVIEW_LOG": str(self.tmp / "vlm.jsonl"), "ARTPIPE_SETUP_FILE": str(settings)}
        sent = []

        def fake(ep, prompt, images, max_tokens, timeout, temperature, parse, thinking, max_side, seed):
            sent.append(prompt)
            text = '{"verdict": "fail", "reason": "cut off"}'
            return {"ok": True, "text": text, "parsed": parse(text) if parse else None}

        with mock.patch.dict(os.environ, env), mock.patch.object(vlm_client, "_request", fake):
            first = vlm_client.ask_json("Is the crop usable?", [img])
            second = vlm_client.ask_json("Is the crop usable?", [img])
            other = vlm_client.ask("Another question?", [img])
            fresh = vlm_client.ask("Another question?", [img], cache=False)
        self.assertEqual(len(sent), 3)
        self.assertEqual(first, {"verdict": "fail", "reason": "cut off"})
        self.assertFalse(getattr(first, "cached", False))
        self.assertTrue(second.cached)
        self.assertEqual(second, first)
        self.assertFalse(isinstance(other, vlm_client.Cached) or isinstance(fresh, vlm_client.Cached))
        rows = reviewlog.ReviewLog(self.tmp / "vlm.jsonl").reviews()
        self.assertEqual(rows[0]["verdict"], "reject")             # the parsed verdict is stored
        self.assertEqual(rows[0]["image"], reviewlog.pixel_hash(img))
        with mock.patch.dict(os.environ, env), mock.patch.object(vlm_client, "_request", return_value={"ok": False, "text": "no json here", "parsed": None,
                                                                         "error": "unparseable", "outcome": "unparseable"}):
            self.assertIsNone(vlm_client.ask_json("Unparsed?", [img]))
            self.assertIsNone(vlm_client.ask_json("Unparsed?", [img]))
        self.assertEqual([r["ok"] for r in reviewlog.ReviewLog(self.tmp / "vlm.jsonl").reviews()[-2:]], [False, False])


class RankTest(unittest.TestCase):
    def test_margins_read_one_sided_two_sided_and_dict_limits(self):
        m = reviewrank.margins(gate_row(lean=0.10, palette=3.0, identity=0.85))
        self.assertAlmostEqual(m["identity_body"], 0.5)            # 0.15 of the 0.30 room above 0.7
        self.assertAlmostEqual(m["palette"], 0.5)                  # 3.0 of 6.0 below the limit
        self.assertAlmostEqual(m["turn_lean"], 0.02 / 0.52 * 2)    # 0.02 inside the 0.52-wide band
        self.assertNotIn("resolution", m)                          # exact-match rules carry no margin
        self.assertNotIn("front_on_back", m)                       # advisory checks never rank
        self.assertLess(reviewrank.check_margin({"ok": False, "value": 7.0, "limit": 6.0}), 0)
        both = reviewrank.check_margin({"ok": True, "value": {"error": 0.0175, "pck": 1.0},
                                        "limit": {"error": 0.035, "pck": 0.75}})
        self.assertAlmostEqual(both, 0.5)

    def test_a_dict_answer_is_read_under_every_documented_key(self):
        for key in ("value", "change", "error", "lean", "drift", "distance", "min", "max", "share"):
            with self.subTest(key=key):
                self.assertAlmostEqual(reviewrank.check_margin({"ok": False, "value": {key: 9.0}, "limit": 6.0}), -0.5)

    def test_a_limit_of_exactly_one_still_leaves_room_below_it(self):
        self.assertAlmostEqual(reviewrank.check_margin({"ok": False, "value": 0.5, "limit": 1.0}), -0.5)

    def test_an_advisory_check_never_ranks_even_when_it_can_be_measured(self):
        checks = {"identity": {"ok": True, "value": 0.85, "limit": 0.7},
                  "colour": {"ok": True, "advisory": True, "would_fail": False, "value": 3.0, "limit": 6.0}}
        self.assertEqual(list(reviewrank.margins(checks)), ["identity"])

    def test_an_explicit_operator_fixes_the_side_a_value_is_measured_from(self):
        # the parts of a dict limit inherit the parent's ok, so a part can sit over its limit and still pass
        over = reviewrank.check_margin({"ok": True, "value": {"pck": 1.0}, "limit": {"pck": 0.75}, "op": "<="})
        under = reviewrank.check_margin({"ok": True, "value": {"pck": 0.5}, "limit": {"pck": 0.75}, "op": "<="})
        self.assertAlmostEqual(over, (0.75 - 1.0) / 0.75)
        self.assertAlmostEqual(under, (0.75 - 0.5) / 0.75)

    def test_several_answers_against_one_limit_take_their_side_from_the_op_or_from_a_passing_check(self):
        # a fail with no op is not measurable; a passing check is measured on the side its answers sit on
        self.assertIsNone(reviewrank.check_margin({"ok": False, "value": {"front": 0.4, "side": 0.3}, "limit": 0.5}))
        self.assertAlmostEqual(reviewrank.check_margin({"ok": True, "value": {"front": 0.8, "side": 0.9}, "limit": 0.5}), 0.6)
        self.assertAlmostEqual(reviewrank.check_margin({"ok": True, "value": {"front": 0.2, "side": 0.3}, "limit": 0.5}), 0.4)
        self.assertAlmostEqual(reviewrank.check_margin({"ok": False, "value": {"front": 0.4, "side": 0.3},
                                                        "limit": 0.5, "op": ">="}), -0.4)

    def test_margins_stay_inside_the_documented_minus_one_to_one(self):
        self.assertEqual(reviewrank.check_margin({"ok": True, "value": -12.0, "limit": 6.0}), 1.0)
        self.assertEqual(reviewrank.check_margin({"ok": False, "value": -50.0, "limit": [0.0, 1.0]}), -1.0)

    def test_gate_fails_are_never_reviewed_and_review_stops_at_first_accept(self):
        cands = [{"id": "fail", "checks": gate_row(ok=False)},
                 {"id": "weak", "checks": gate_row(identity=0.72)},
                 {"id": "best", "checks": gate_row(identity=0.95, palette=1.0)},
                 {"id": "mid", "checks": gate_row(identity=0.85)}]
        seen = []
        verdict = {"best": False, "mid": True, "weak": True}

        def review(c):
            seen.append(c["id"])
            return {"accept": verdict[c["id"]], "score": 8.0 if verdict[c["id"]] else 4.0}

        out = reviewrank.review_ranked(cands, review, final=True)
        self.assertEqual(seen, ["best", "mid"])
        self.assertEqual((out["pick"]["id"], out["gate_fails"], out["review_count"]), ("mid", 1, 2))
        seen.clear()
        out = reviewrank.review_ranked(cands, lambda c: (seen.append(c["id"]), {"accept": False})[1], max_reviews=2)
        self.assertEqual((seen, out["pick"], out["status"]), (["best", "mid"], None, "no accept within the limit"))

    def test_an_explicit_gate_ok_wins_over_the_checks(self):
        cands = [{"id": "held", "gate_ok": False, "checks": gate_row(identity=0.95)},
                 {"id": "free", "gate_ok": True, "checks": gate_row(ok=False)}]
        self.assertEqual([c["id"] for c in reviewrank.rank(cands)], ["free"])

    def test_ranked_lists_the_ids_of_the_gate_passes_in_rank_order(self):
        cands = [{"id": "best", "image": "best.png", "checks": gate_row(identity=0.95, palette=1.0)},
                 {"id": "mid", "image": "mid.png", "checks": gate_row(identity=0.85)},
                 {"id": "bad", "image": "bad.png", "checks": gate_row(ok=False)}]
        out = reviewrank.review_ranked(cands, lambda c: {"accept": False})
        self.assertEqual((out["ranked"], out["gate_fails"]), (["best", "mid"], 1))

    def test_each_review_record_carries_its_candidate_id_verdict_score_and_cache(self):
        cands = [{"id": "named", "image": "named.png", "checks": gate_row(identity=0.95)},
                 {"image": "anon.png", "checks": gate_row(identity=0.85)}]
        answers = {"named.png": {"accept": False, "score": 4.0},
                   "anon.png": {"accept": True, "score": 8.0, "cached": True}}
        out = reviewrank.review_ranked(cands, lambda c: answers[c["image"]])
        self.assertEqual([(r["id"], r["accept"], r["score"], r["cached"]) for r in out["reviews"]],
                         [("named", False, 4.0, False), ("anon.png", True, 8.0, True)])
        self.assertEqual((out["pick"]["image"], out["review_count"], out["cached_count"]), ("anon.png", 1, 1))

    def test_chain_steps_skip_review_unless_checks_sit_near_a_limit_or_disagree(self):
        clean = [{"id": "a", "checks": gate_row(identity=0.95)}]
        out = reviewrank.review_ranked(clean, lambda c: self.fail("reviewed a clean chain step"), final=False)
        self.assertEqual(out["pick"]["id"], "a")
        near = [{"id": "b", "checks": gate_row(identity=0.71)}]          # known-bad: 0.01 above the 0.7 limit
        out = reviewrank.review_ranked(near, lambda c: {"accept": False}, final=False)
        self.assertEqual((out["pick"], len(out["reviews"])), (None, 1))
        self.assertIn("identity_body", out["escalated"][0])
        odd = [{"id": "c", "checks": gate_row(identity=0.95, advisory_fail=True)}]
        out = reviewrank.review_ranked(odd, lambda c: {"accept": True}, final=False)
        self.assertIn("advisory front_on_back", out["escalated"][0])
        out = reviewrank.review_ranked(clean, lambda c: {"accept": True}, final=False, review_at="every")
        self.assertEqual(len(out["reviews"]), 1)

    def test_second_pass_confirms_only_an_accepted_final_pick(self):
        cands = [{"id": "x", "checks": gate_row(identity=0.95)}, {"id": "y", "checks": gate_row(identity=0.9)}]
        second = {"x": False, "y": True}
        out = reviewrank.review_ranked(cands, lambda c: {"accept": True}, second_pass=True,
                                       second=lambda c: {"accept": second[c["id"]]})
        self.assertEqual(out["pick"]["id"], "y")
        self.assertEqual([r.get("pass", 1) for r in out["reviews"]], [1, 2, 1, 2])

    def test_one_fresh_control_per_run_and_a_missed_control_is_reported(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "data/artpipe/tmp") as tmp:
            log = reviewlog.ReviewLog(Path(tmp) / "r.jsonl")
            calls = []
            caught = reviewrank.control_once(log, "run1", lambda: (calls.append(1), {"accept": False, "score": 2})[1])
            again = reviewrank.control_once(log, "run1", lambda: (calls.append(1), {"accept": False})[1])
            missed = reviewrank.control_once(log, "run2", lambda: {"accept": True, "score": 9})
        self.assertEqual((caught["caught"], again["reused"], len(calls)), (True, True, 1))
        self.assertFalse(missed["caught"])

    def test_the_control_reports_its_run_verdict_and_score_fresh_and_reused(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "data/artpipe/tmp") as tmp:
            log = reviewlog.ReviewLog(Path(tmp) / "ctl.jsonl")
            fresh = reviewrank.control_once(log, "run1", lambda: {"accept": False, "score": 2.0})
            self.assertEqual((fresh["run"], fresh["caught"], fresh["reused"], fresh["score"]),
                             ("run1", True, False, 2.0))
            again = reviewrank.control_once(log, "run1", lambda: self.fail("the control was reviewed twice"))
            self.assertEqual((again["run"], again["caught"], again["reused"], again["score"]),
                             ("run1", True, True, 2.0))
            reviewrank.control_once(log, "run2", lambda: {"accept": True, "score": 9.0})
            missed = reviewrank.control_once(log, "run2", lambda: self.fail("the control was reviewed twice"))
        self.assertEqual((missed["run"], missed["caught"], missed["reused"]), ("run2", False, True))

    def test_candidates_from_a_refset_gate_file(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "data/artpipe/tmp") as tmp:
            doc = {"results": {"body_back": [
                {"candidate": 0, "file": "c0.png", "checks": gate_row(), "failed": {"vlm": "not run"}},
                {"candidate": 1, "file": "c1.png", "checks": gate_row(ok=False), "failed": {"resolution": "x"}}]}}
            path = Path(tmp) / "gate.json"
            path.write_text(json.dumps(doc))
            slots = reviewrank.candidates_from(path)
        self.assertEqual([c["gate_ok"] for c in slots["body_back"]], [True, False])

    def test_refset_candidates_are_named_by_view_and_candidate_and_slots_pick_views(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "data/artpipe/tmp") as tmp:
            doc = {"results": {"front": [{"candidate": 3, "file": "c3.png", "checks": gate_row()}],
                               "back": [{"candidate": 1, "file": "c1.png", "checks": gate_row(ok=False)}]}}
            path = Path(tmp) / "gate.json"
            path.write_text(json.dumps(doc))
            self.assertEqual([c["id"] for c in reviewrank.candidates_from(path)["front"]], ["front#3"])
            self.assertEqual(list(reviewrank.candidates_from(path, slots=["back"])), ["back"])

    def test_a_brief_check_file_becomes_one_slot_of_candidates(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "data/artpipe/tmp") as tmp:
            doc = {"results": [{"image": "out/ok.png", "pass": True,
                                "colour": {"pass": True, "value": 3.0, "limit": 6.0}},
                               {"image": "out/bad.png", "pass": False, "note": "cut off"}]}
            path = Path(tmp) / "check.json"
            path.write_text(json.dumps(doc))
            slots = reviewrank.candidates_from(path)
        self.assertEqual(list(slots), ["check"])
        self.assertEqual([(c["id"], c["image"], c["gate_ok"], sorted(c["checks"])) for c in slots["check"]],
                         [("ok.png", "out/ok.png", True, ["colour"]), ("bad.png", "out/bad.png", False, [])])

    def test_an_unrecognised_candidate_file_is_refused(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "data/artpipe/tmp") as tmp:
            path = Path(tmp) / "other.json"
            path.write_text(json.dumps({"frames": []}))
            with self.assertRaises(ValueError):
                reviewrank.candidates_from(path)


class TrustAndReplayTest(Base):
    def rows(self):
        out = []
        for i in range(30):
            group = f"g{i % 3}"
            bad_feet = i % 2 == 0
            checks = {"feet": {"ok": not bad_feet}, "style": {"ok": True}}
            out.append({"event": "review", "image": f"{i:064x}", "question": "q", "model": "m", "group": group,
                        "verdict": "reject" if bad_feet or i % 5 == 0 else "accept", "checks": checks})
        return out

    def test_trust_reports_which_checks_decide_alone(self):
        doc = reviewlog.trust(self.rows(), {"trust": {"min_samples": 10, "min_groups": 3, "min_agreement": 0.7}})
        feet, style = doc["checks"]["feet"], doc["checks"]["style"]
        self.assertEqual((feet["fails"], feet["fail_rejected"]), (15, 15))
        self.assertEqual(feet["decides_alone"], ["fail"])
        self.assertTrue(feet["review_adds"])                       # passes still include rejects
        self.assertEqual(style["decides_alone"], [])               # never fails, so never decides a fail
        self.assertTrue(feet["worst_missed"])
        strict = reviewlog.trust(self.rows(), {"trust": {"min_samples": 10, "min_groups": 4, "min_agreement": 0.7}})
        self.assertEqual(strict["checks"]["feet"]["decides_alone"], [])   # too few groups
        self.assertIn("| feet |", reviewlog.trust_markdown(doc))

    def test_acceptance_review_reads_the_review_block_of_a_limits_file(self):
        path = self.tmp / "limits.json"
        path.write_text(json.dumps({"review": {"trust": {"min_samples": 5}}, "checks": {}}))
        self.assertEqual(reviewlog.acceptance_review(path), {"trust": {"min_samples": 5}})
        path.write_text(json.dumps({"checks": {}}))
        self.assertEqual(reviewlog.acceptance_review(path), {})

    def test_a_check_that_never_failed_reports_a_zero_fail_lower_bound(self):
        style = reviewlog.trust(self.rows())["checks"]["style"]
        self.assertEqual((style["fails"], style["fail_rejected"], style["fail_reject_low"]), (0, 0, 0.0))

    def test_trust_bounds_are_reported_to_three_places(self):
        style = reviewlog.trust(self.rows())["checks"]["style"]
        self.assertEqual(style["pass_accept_low"], 0.246)              # the Wilson lower bound of 12 of 30

    def test_trust_cases_carry_the_check_value_limit_and_the_review_context(self):
        reviews = [{"event": "review", "image": "i" * 64, "question": "q", "model": "m", "group": "g1",
                    "verdict": "accept", "score": 8.5, "path": "p.png",
                    "checks": {"feet": {"ok": False, "value": 7.0, "limit": 6.0}}}]
        case = reviewlog.trust(reviews)["checks"]["feet"]["worst_false_fails"][0]
        self.assertEqual((case["value"], case["limit"], case["score"], case["reviews"],
                          case["image"], case["path"], case["group"]),
                         (7.0, 6.0, 8.5, 1, "i" * 12, "p.png", "g1"))

    def test_replay_counts_reviews_cache_hits_and_changed_picks(self):
        h = {k: k * 64 for k in "abcd"}
        for k, verdict in (("a", "reject"), ("b", "accept"), ("c", "accept")):
            self.log.record(image=h[k], question="q", model="qwen", verdict=verdict)
            self.log.record(image=h[k], question="q", model="panel", verdict="accept" if k != "b" else "reject")
        slots = [{"slot": "s1", "run": "r", "actual": {"pick": h["c"], "reviews": 6},
                  "candidates": [{"image": h["a"], "checks": gate_row(identity=0.95)},
                                 {"image": h["b"], "checks": gate_row(identity=0.9)},
                                 {"image": h["c"], "checks": gate_row(identity=0.8)},
                                 {"image": h["d"], "checks": gate_row(ok=False)}]},
                 {"slot": "s2", "run": "r", "actual": {"pick": h["b"], "reviews": 2},
                  "candidates": [{"image": h["b"], "checks": gate_row()}]}]
        out = reviewrank.replay(slots, self.log, prefer=["qwen"], truth=["panel"], controls_actual={"r": 2})
        t = out["totals"]
        self.assertEqual((t["reviews_new"], t["cached_new"], t["controls_new"]), (3, 1, 1))
        self.assertEqual((t["reviews_actual"], t["changed_picks"]), (10, 1))
        s1 = out["slots"][0]
        self.assertEqual((s1["pick"]["image"], s1["pick"]["truth"], s1["actual_pick"]["truth"]), (h["b"][:12], False, True))
        self.assertIsNotNone(s1["pick"]["low_margin"])

    def test_a_candidate_the_policy_reviews_but_no_label_covers_is_listed(self):
        h = "a" * 64
        slots = [{"slot": "s1", "run": "r", "actual": {"pick": h, "reviews": 2},
                  "candidates": [{"image": h, "id": "one", "checks": gate_row(identity=0.95)}]}]
        out = reviewrank.replay(slots, self.log)
        self.assertEqual(out["unlabelled"], [{"slot": "s1", "image": h, "id": "one", "pass": 1}])
        self.assertIsNone(out["slots"][0]["pick"])

    def test_a_sequential_slot_reviews_each_attempt_until_the_first_accept(self):
        h = {"a": "a" * 64, "b": "b" * 64}
        for k, verdict in (("a", "reject"), ("b", "accept")):
            self.log.record(image=h[k], question="q", model="m", verdict=verdict)
        slots = [{"slot": "s", "run": "r", "sequential": True, "actual": {"pick": h["b"], "reviews": 3},
                  "candidates": [{"image": h["a"], "checks": gate_row(identity=0.9)},
                                 {"image": h["b"], "checks": gate_row(identity=0.95)}]}]
        out = reviewrank.replay(slots, self.log)
        row = out["slots"][0]
        self.assertEqual((row["run"], row["candidates"], row["gate_passes"], row["reviews"], row["cached"]),
                         ("r", 2, 2, 2, 0))
        self.assertEqual((row["pick"]["image"], row["changed"]), (h["b"][:12], False))


class DefectsTest(unittest.TestCase):
    def setUp(self):
        import defects
        self.d = defects
        self.rgb = np.asarray(figure_image())

    def test_each_defect_changes_only_what_it_names(self):
        out, rec = self.d.colour(self.rgb, seed=1)
        self.assertGreater(rec["changed_px"], 500)
        changed = np.abs(out.astype(int) - self.rgb).sum(-1) > 30
        self.assertFalse(changed[:30].any())                       # the backdrop is untouched
        out, rec = self.d.seam(self.rgb, seed=1)
        self.assertGreater(rec["changed_px"], 0)
        out, rec = self.d.stretch(self.rgb)
        box0, box1 = self.d.figure(self.rgb)["box"], self.d.figure(out)["box"]
        self.assertAlmostEqual((box1[2] - box1[0]) / (box0[2] - box0[0]), 1.10, delta=0.02)
        out, rec = self.d.accessory(self.rgb, seed=1)
        self.assertIsNotNone(out)
        self.assertLess(np.abs(out[60:70, 180:190].astype(int) - (230, 40, 60)).sum(-1).min(), 400 * 3)
        self.assertGreater(np.abs(out[60:70, 180:190].astype(int) - (230, 40, 60)).sum(-1).mean(), 60)

    def test_front_on_back_needs_a_front_and_fingers_need_a_hand(self):
        back = np.asarray(figure_image(hair=(40, 120, 175)))
        front = np.asarray(figure_image()).copy()
        front[150:240, 150:170] = (20, 60, 200)                    # a front-only tie
        out, rec = self.d.front_on_back(back, front=front)
        self.assertGreater(rec["changed_px"], 100)
        self.assertTrue((np.abs(out[150:240, 150:170].astype(int) - (20, 60, 200)).sum(-1) < 30).any())
        self.assertIsNone(self.d.front_on_back(back)[0])
        hands = {"l_hand": None, "r_hand": None, "body": {}}
        self.assertIsNone(self.d.finger_removed(self.rgb, detector=lambda rgb, fallback_box=None: hands)[0])
        pts = [(160.0, 300.0)] * 21
        for k, (x, y) in enumerate([(150, 300), (150, 290), (150, 280), (150, 270)], start=5):
            pts[k] = (float(x), float(y))
        for k in range(9, 13):
            pts[k] = (158.0, 300.0 - (k - 9) * 10)
        found = {"l_hand": pts, "r_hand": None, "body": {}}
        out, rec = self.d.finger_removed(self.rgb, detector=lambda rgb, fallback_box=None: found)
        self.assertEqual(rec["finger"], "index")
        out, rec = self.d.finger_added(self.rgb, detector=lambda rgb, fallback_box=None: found)
        self.assertGreater(rec["changed_px"], 0)


class GateEndpointTest(unittest.TestCase):
    """The refset gate without a local VLM: endpoint yes/no questions in one request, SAM 3 items."""

    def gate(self, answers):
        import gate
        g = gate.Gate.__new__(gate.Gate)
        g.crit = json.loads(gate.ACCEPTANCE.read_text())["checks"]
        g.corpus, g.calls = None, []

        def ask_fn(prompt, images):
            g.calls.append(prompt)
            n = sum(1 for line in prompt.splitlines() if line[:1].isdigit())
            return {"answers": answers(prompt, n)}
        g.judge = gate.EndpointJudge(ask_fn=ask_fn)
        return g

    def entry(self, yaw):
        return {"camera": {"framing": "full_body", "yaw": yaw, "size": [64, 96]}, "pose": {}, "visible": []}

    INV = [{"name": "a bow at the waist", "front_only": True, "visible_yaws": [0, 45, 90, 270, 315],
            "back_questions": [{"q": "Is there a bow at the waist?", "max": 0.5}]},
           {"name": "blue shoes", "visible_yaws": [0, 45, 90, 135, 180, 225, 270, 315]}]

    def test_one_request_per_image_and_a_front_bow_on_a_back_view_is_flagged(self):
        style = {"checks": ["Is it a 3D render?"]}
        clean = self.gate(lambda p, n: [False] * (n - 2) + [True, False])  # defects no, style yes, bow no
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "v.png"
            figure_image().save(path)
            out = clean.vlm_checks(path, self.entry(180), style, self.INV)
            self.assertEqual(len(clean.calls), 1)
            self.assertTrue(all(c["ok"] and not c.get("would_fail") for c in out.values()), out)
            bow = self.gate(lambda p, n: [False] * (n - 2) + [True, True])
            res = bow.vlm_checks(path, self.entry(180), style, self.INV)["front_on_back"]
            self.assertTrue(res.get("would_fail") or not res["ok"])
            extra = self.gate(lambda p, n: [("more than one person" in q or "3D render" in q)
                                            for q in p.splitlines() if q[:1].isdigit()])
            self.assertFalse(extra.vlm_checks(path, self.entry(0), style, self.INV)["artifacts"]["ok"])
            short = self.gate(lambda p, n: [False])
            self.assertFalse(short.vlm_checks(path, self.entry(0), style, self.INV)["vlm"]["ok"])

    def test_inventory_needs_sam3_to_find_each_visible_item(self):
        g = self.gate(lambda p, n: [])
        lim = g.crit["inventory"]["min_share"]
        rows = [{"checks": {}}, {"checks": {}}]
        pending = [(rows[0], "a.png", self.entry(0)), (rows[1], "b.png", self.entry(180))]
        seen = []

        def segment(jobs):
            seen.extend(jobs)
            return [{"a bow at the waist": 0.05, "blue shoes": 0.04}, {"blue shoes": lim / 2}]
        g.inventory_checks(pending, self.INV, segment=segment)
        self.assertEqual([names for _, names in seen], [["a bow at the waist", "blue shoes"], ["blue shoes"]])
        self.assertTrue(all(c["ok"] for c in rows[0]["checks"].values()))
        self.assertFalse(rows[1]["checks"]["inventory:blue shoes"]["ok"])   # known bad: shoes barely there


if __name__ == "__main__":
    unittest.main()
