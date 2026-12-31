"""Calibration gates and threshold boundary regression tests."""

from datetime import datetime, timezone
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "tools" / part) for part in ("dev", "artpipe")]
import unliked_sweep as sweep


class UnlikedSweepTests(unittest.TestCase):
    def test_eligible_requires_explicit_zero_counts_rating_and_age(self):
        cutoff = datetime(2026, 12, 13, tzinfo=timezone.utc)
        row = {"id": 123, "created": "2026-12-13T00:00:00Z", "nsfw_level": "None",
               "stats": dict.fromkeys(sweep.STATS, 0)}
        self.assertTrue(sweep.eligible(row, cutoff))
        for change in (
            {"nsfw_level": None}, {"nsfw_level": "Soft"}, {"created": "2026-12-13T00:00:01Z"},
            {"created": "2026-12-10"}, {"stats": {}},
            {"stats": {**row["stats"], "heartCount": 1}}, {"stats": {**row["stats"], "commentCount": 1}},
        ):
            self.assertFalse(sweep.eligible({**row, **change}, cutoff))

    def test_stratified_sample_fills_from_other_stratum(self):
        rows = [
            {"id": iid, "diagnostics": {"findings": ["flag"] if iid < 3 else []}}
            for iid in range(20)
        ]
        sample = sweep.sample(rows, 10, .625)
        self.assertEqual(len({row["id"] for row in sample}), 10)
        self.assertEqual(sum(sweep.flagged(row) for row in sample), 3)
        self.assertEqual(sample, sweep.sample(list(reversed(rows)), 10, .625))

    def test_thresholds_keep_ties_missing_and_immutable_checks(self):
        observations = [(None, {"liked": 1}), (0, {"liked": 1}), (2, {"liked": 2}),
                        (2, {"VLM broken": 3}), (float("inf"), {"synthetic": 1})]
        cohorts = {"liked": 4, "unliked": 0, "VLM broken": 3, "synthetic": 1, "liked VLM intact": 0}
        curve = list(sweep.threshold_curve(observations, cohorts))
        self.assertEqual(dict(curve)[0], {**dict.fromkeys(cohorts), "liked": .5, "VLM broken": 1, "synthetic": 1})
        self.assertEqual(curve[-1][1]["synthetic"], 1)
        self.assertEqual(dict(sweep.targets(curve))["Liked flag rate ≤0.5%"][0], 2)
        self.assertEqual(dict(sweep.targets(curve))["VLM broken caught ≥90%"][0], 0)

    def test_unliked_label_sample_oversamples_catastrophic_findings(self):
        rows = []
        for iid in range(100):
            finding = {"metric": "catastrophic.lum_std" if iid < 8 else "tone.clip_black"}
            rows.append({"id": iid, "cohort": "unliked", "diagnostics": {
                "findings": [finding] if iid < 50 else []}})
        sample = sweep.label_sample(rows, 20, "unliked")
        self.assertEqual(len({row["id"] for row in sample}), 20)
        self.assertGreaterEqual(sum(sweep.stratum(row) == "catastrophic" for row in sample), 6)

    def test_binary_fact_uses_recorded_flag_at_rounded_boundary(self):
        diagnostic = {"groups": {"catastrophic": {"lum_std": {"range": [.001, .9], "value": .01}}},
                      "findings": [{"kind": "fact", "fact": "uniform"}]}
        scores = sweep.scores(diagnostic)
        self.assertGreater(scores["uniform"], 0)
        self.assertGreater(scores["all findings OR"], 0)
        self.assertLess(scores["lum_std"], 0)

    def test_labels_require_consistent_category_and_boolean(self):
        self.assertEqual(sweep.parse_label('{"broken":true,"reason":"tiling_seams"}'),
                         {"broken": True, "reason": "tiling_seams"})
        self.assertIsNone(sweep.parse_label('{"broken":false,"reason":"tiling_seams"}'))
        self.assertIsNone(sweep.parse_label('{"broken":1,"reason":"tiling_seams"}'))


if __name__ == "__main__":
    unittest.main()
