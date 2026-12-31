"""Block bench harness: case loading from both manifest schemas, engine grouping, caching, planted
check validation and the exact pass rule, on a tiny in-memory suite."""

import json
from pathlib import Path
import sys
import tempfile
import types
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval/artpipe/blocks"))

import harness  # noqa: E402


def _suite(calls):
    s = types.ModuleType("dummy_suite")
    s.BLOCK = "dummy"
    s.RULE = {"kind": "exact"}
    s.VARIABLES = [{"name": "size", "values": ["small", "large", "odd"], "why": "test"}]

    def items(cases, ctx):
        for c in cases:
            yield {"case": c["id"], "variant": "same", "engine": "cpu", "vars": {"size": c["props"].get("size")}}
            yield {"case": c["id"], "variant": "model", "engine": "m1", "vars": {"size": c["props"].get("size")}}
            yield {"case": c["id"], "variant": "planted", "expect": "fail", "targets": "equal"}

    def run(item, ctx):
        calls.append(item["engine"])
        bad = item["variant"] == "planted"
        return {"checks": [{"name": "equal", "value": 3 if bad else 0, "op": "<=", "limit": 0}]}

    s.items, s.run = items, run
    return s


class HarnessTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name) / "validation"
        (root / "chars/cases/a").mkdir(parents=True)
        (root / "chars/cases/a/clean.png").write_bytes(b"x")
        (root / "chars/manifest.json").write_text(json.dumps({
            "schema": "artpipe.char_validation_manifest/1",
            "cases": [{"id": "a", "style": "painterly", "clean_image": "cases/a/clean.png", "known_bad": []}]}))
        (root / "things").mkdir()
        (root / "things/one.png").write_bytes(b"y")
        (root / "things/manifest.json").write_text(json.dumps({
            "schema": harness.SCHEMA, "set": "things",
            "cases": [{"id": "one", "style": "pixel_art", "subject": "object", "image": "one.png",
                       "props": {"size": "small"}}]}))
        self.root = root

    def tearDown(self):
        self.tmp.cleanup()

    def test_loads_both_schemas_and_filters(self):
        cases = harness.load_cases(self.root)
        self.assertEqual([c["id"] for c in cases], ["chars/a", "things/one"])
        self.assertEqual(cases[0]["subject"], "character")
        self.assertTrue(cases[1]["image"].endswith("things/one.png"))
        f = harness.parse_filters("style=pixel_art|line_art,subject=object")
        self.assertEqual([c["id"] for c in cases if harness.match(c, f)], ["things/one"])

    def test_manifest_blocks_list_limits_which_benches_load_a_set(self):
        (self.root / "own").mkdir()
        (self.root / "own" / "manifest.json").write_text(json.dumps({
            "schema": harness.SCHEMA, "blocks": ["vectorise"],
            "cases": [{"id": "s", "style": "pixel_art", "subject": "object", "image": "s.png"}]}))
        ids = lambda **kw: [c["id"] for c in harness.load_cases(self.root, **kw)]
        self.assertNotIn("own/s", ids(block="transform"))
        self.assertNotIn("own/s", ids())
        self.assertIn("own/s", ids(block="vectorise"))
        self.assertIn("own/s", ids(sets={"own"}))

    def test_groups_by_engine_caches_and_validates_planted_checks(self):
        calls = []
        out = Path(self.tmp.name) / "out"
        s = harness.run("dummy", root=self.root, out=out, suite=_suite(calls))
        self.assertEqual(calls, ["cpu"] * 4 + ["m1"] * 2)  # cpu first, then each engine together
        self.assertTrue(s["decision"]["pass"], s["decision"])
        self.assertEqual(s["check_validation"]["equal"]["caught"], 2)
        # The header tally counts the same thing as the check validation table.
        self.assertEqual((s["planted"]["caught"], s["planted"]["n"], s["planted"]["missed"]), (2, 2, []))
        self.assertIn("planted defects caught 2/2;", (out / "summary.md").read_text())
        # Worst cases: failures first, then the tightest margin.
        rows = [{"uid": u, "case": u, "variant": "v", "engine": "cpu", "pass": ok, "expect": "pass", "checks": [harness.score(
            {"name": "equal", "value": v, "op": "<=", "limit": 4})]} for u, ok, v in
            (("loose", True, 0), ("tight", True, 3.9), ("bad", False, 9), ("mid", True, 2))]
        worst = harness.summarize(_suite([]), rows, [])["worst"]
        self.assertEqual([w["uid"] for w in worst], ["bad", "tight", "mid", "loose"])
        self.assertEqual(s["groups"]["subject"]["object"]["rate"], 1.0)
        cov = {v["name"]: v for v in s["coverage"]}["size"]
        self.assertEqual(cov["missing"], ["large", "odd"])
        self.assertTrue((out / "summary.md").read_text().startswith("# dummy bench"))
        calls.clear()
        s2 = harness.run("dummy", root=self.root, out=out, suite=_suite(calls))
        self.assertEqual((calls, s2["cached"]), ([], 6))

    def test_a_corrected_answer_key_is_scored_again(self):
        case = {"id": "a", "style": "cel_anime", "answer": {"nose": [1, 2]}}
        key = lambda c: harness.item_key({"case": "a", "variant": "v"}, {"a": c}, {}, "code")
        self.assertEqual(key(case), key(dict(case)))
        self.assertNotEqual(key(case), key({**case, "answer": {"nose": [1, 3]}}))

    def test_exact_rule_fails_on_one_clean_failure_or_missed_plant(self):
        rule = {"kind": "exact"}
        ok = {"n": 4, "pass": 4, "rate": 1.0}
        missed = {"equal": {"planted": 10, "caught": 8, "catch_rate": .8, "clean": 4, "clean_fails": 0,
                            "false_fail_rate": 0}}
        self.assertFalse(harness.decide(rule, ok, ok, {}, missed)["pass"])
        self.assertFalse(harness.decide(rule, {"n": 4, "pass": 3, "rate": .75}, ok, {}, {})["pass"])
        model = {"kind": "model"}
        groups = {"style": {"a": {"rate": .7}}}
        self.assertIn("style a at 0.7", harness.decide(model, {"n": 9, "pass": 8, "rate": .9},
                                                        {"rate": .96}, groups, {})["reasons"])
        # The written floor applies within seeds: a single-try group under it is a fact, not a failure.
        within_ok = {"style": {"a": {"rate": .8}}}
        d = harness.decide(model, {"n": 9, "pass": 8, "rate": .9}, {"rate": .96}, groups, {}, within_ok)
        self.assertTrue(d["pass"], d)
        self.assertEqual(d["facts"], ["single-try style a at 0.7 (floor 0.75 applies within seeds)"])
        d = harness.decide(model, {"n": 9, "pass": 8, "rate": .9}, {"rate": .96}, groups, {}, {"style": {"a": {"rate": .74}}})
        self.assertIn("style a at 0.74 within seeds", d["reasons"])

    def test_unvalidated_check_is_demoted_to_advisory(self):
        """A check that misses its plants may not decide: the row passes on the validated checks alone."""
        mk = lambda name, v: harness.score({"name": name, "value": v, "op": "<=", "limit": 1})
        rows = [{"uid": "m", "case": "m", "variant": "v", "engine": "m1", "expect": "pass", "pass": False,
                 "checks": [mk("good", 0), mk("weak", 5)]}]
        rows += [{"uid": f"p{i}", "case": "c", "variant": f"p{i}", "engine": "cpu", "expect": "fail",
                  "targets": "weak", "pass": False, "checks": [mk("weak", 0 if i else 5)]} for i in range(4)]
        rows += [{"uid": f"q{i}", "case": "c", "variant": f"q{i}", "engine": "cpu", "expect": "fail",
                  "targets": "good", "pass": False, "checks": [mk("good", 5)]} for i in range(4)]
        suite = _suite([])
        suite.RULE = {"kind": "model", "single": 0.5, "within": 0.5, "advisory_unvalidated": True}
        s = harness.summarize(suite, rows, [])
        self.assertEqual(s["decision"]["advisory"], ["weak"])
        self.assertTrue(s["check_validation"]["weak"]["advisory"])
        self.assertEqual(s["overall"]["pass"], 1)
        self.assertTrue(s["decision"]["pass"], s["decision"])
        suite.RULE = {"kind": "model", "single": 0.5, "within": 0.5}  # without opting in, the block fails
        rows[0]["pass"] = False
        self.assertFalse(harness.summarize(suite, rows, [])["decision"]["pass"])


if __name__ == "__main__":
    unittest.main()


class RuleKeyTests(unittest.TestCase):
    def test_unread_rule_keys_and_kinds_are_rejected(self):
        old = {"kind": "ai", "single_seed": 0.70, "within_seeds": 0.90, "group_min": 0.60,
               "check_catch": 0.90, "check_false_fail": 0.10}
        with self.assertRaises(ValueError):
            harness.check_rule(old, "repro_canary")
        with self.assertRaises(ValueError):
            harness.check_rule({"kind": "model", "single_seed": 0.7}, "x")
        self.assertEqual(harness.check_rule({"kind": "model", "within": 0.9})["within"], 0.9)

    def test_every_checked_in_suite_declares_only_keys_the_harness_reads(self):
        for path in sorted((ROOT / "eval/artpipe/blocks").glob("*/suite.py")):
            block = path.parent.name
            text = path.read_text(encoding="utf-8")
            ns = {}
            # RULE is a literal in every suite; read it without importing the block's heavy dependencies.
            import ast
            tree = ast.parse(text)
            for node in tree.body:
                if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "RULE" for t in node.targets):
                    ns["RULE"] = ast.literal_eval(node.value)
            self.assertIn("RULE", ns, block)
            harness.check_rule(ns["RULE"], block)
