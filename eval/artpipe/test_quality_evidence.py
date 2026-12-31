"""Exercise the evidence collector with a small, offline review tree."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools/dev"), str(ROOT / "tools/artpipe")]

import quality_evidence as evidence
from step_cache import digest


class EvidenceTests(unittest.TestCase):
    maxDiff = None

    def setUp(self):
        scratch = ROOT / "data/artpipe/tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory(dir=scratch)))

    def write(self, path, value):
        target = self.home / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(value if isinstance(value, str) else json.dumps(value), encoding="utf8")
        return target

    def test_verdict_aliases(self):
        for aliases, expected in [
            (("works", "pass", "good"), "pass"),
            (("works with defects", "partial", "needs work"), "partial"),
            (("broken", "fail", "reject"), "fail"),
            (("unreviewed", None), None),
        ]:
            for alias in aliases:
                with self.subTest(alias=alias):
                    self.assertEqual(evidence.verdict(f" **{str(alias).upper()}.** "), expected)

    def test_collect_preserves_identity_health_review_and_follow_ups(self):
        run = "output/artpipe/20261219T000000Z-abc"
        asset = f"{run}/paint/result.png"
        self.write(f"{run}/manifest.json", {
            "tools": {"paint": "v2"},
            "job": {"steps": [{"id": "paint", "kind": "draw", "prompt": "blue kettle", "text": "label", "seed": 37}, {}]},
            "steps": [{}, {
                "id": "paint", "kind": "fallback",
                "inputs": {"b": {"path": "b.png"}, "a": {"path": "ignored.png", "sha256": "abc"}, "c": "skip", "d": {}},
                "result": {"path": asset, "health": {"width": 128}},
            }],
        })
        stray = self.write("output/artpipe/untrusted/manifest.json", [])
        (stray.parent.parent / "alias").symlink_to(stray.parent, target_is_directory=True)
        self.write("output/battery/ratings.csv",
                   "source,kind,verdict,note,case,style_tag,subject_tag,owner\n"
                   f"{asset},draw,works,clear,blue,pixel,object,True\n"
                   f"{asset},draw,broken,duplicate,blue,,,False\n"
                   "missing,,pass,ignored,,,,\n")
        self.write("output/review/run/review.json", {
            "manifest": f"{run}/manifest.json", "reviewer": "Reviewer", "reviewer_type": "human",
            "assets": [{"id": "paint", "kind": "draw", "reviewed": True, "verdict": "needs work",
                        "defects": "jagged", "provenance": {"code_sha256": "review-sha"}},
                       {"id": "ignored", "kind": "draw", "reviewed": False}],
        })
        self.write("data/artpipe/tmp/purpose-audit.md",
                   "<td>draw</td><td>CORE</td>\n2. **draw** — check contour\n")
        self.write("data/artpipe/tmp/discover.md", "| R1 draw | x | compare edges |\n")
        self.write("data/artpipe/tmp/discover2.md", "- `draw` — compare palette\n")
        report = "output/validation/paint/check.md"
        self.write(report, f"## Draw — samples\n- Works with defects. rough {asset}\n")
        identity = digest([["abc", "b.png"], {"prompt": "blue kettle", "text": "label"}])
        common = dict(path=asset, input=identity)
        self.assertEqual(dict(evidence.collect(self.home, ["draw", "empty"])), {
            "empty": dict(observations=[], follow_ups=[], reports=[]),
            "draw": dict(
                purpose_class="CORE", audit_rank=2, reports=[report],
                follow_ups=[
                    dict(report="purpose-audit.md", note="check contour"),
                    dict(report="discover.md", note="compare edges"),
                    dict(report="discover2.md", note="compare palette"),
                ],
                observations=[
                    dict(common, source="battery", verdict="pass", note="clear", case="blue",
                         style="pixel", subject="object", requested=True, revision=digest({"paint": "v2"}),
                         report="output/battery/ratings.csv"),
                    dict(common, source="human", verdict="partial", note="jagged", reviewer="Reviewer",
                         revision="review-sha", report="output/review/run/review.json"),
                    dict(common, source="validation", verdict="partial", note=f"rough {asset}",
                         revision=digest({"paint": "v2"}), report=report),
                    dict(common, source="health", health={"width": 128}, revision=digest({"paint": "v2"})),
                ],
            ),
        })

    def test_validation_parses_slice_and_independent_rechecks(self):
        report = "output/validation/e2e-slice/REPORT.md"
        self.write(report, "| Step | Kind | Inputs | Result | Seconds | Output |\n"
                   "|---|---|---|---|---|---|\n"
                   "| 1 | draw | kettle | works with defects | 1 | run/paint/result.png |\n")
        self.write("output/validation/e2e-slice/REVIEW.json", {
            "commit": "checked", "runs": {"run": {"manifest": "output/artpipe/sample/manifest.json",
                                                 "defects": "rough"}},
        })
        independent = "output/validation/fixes/INDEPENDENT.md"
        self.write(independent, "| Finding | Seeded verdict | Broader results and limits |\n"
                   "|---|---|---|\n"
                   "| Sky depth | **Fixed** | two samples |\n"
                   "| Outpaint | Fixed | wide crop |\n"
                   "| Blank face | Fixed | visible |\n"
                   "| Identity background | Fixed | unchanged |\n"
                   "| Pose drift | Partly fixed | motion |\n"
                   "| Recolor at 0.48 | Fixed | palette |\n"
                   "| Model, reconstruct and clay | Fixed | closed |\n"
                   "| Gameprop | Partly fixed | holes remain |\n")
        records = evidence.collect(self.home, [])
        self.assertEqual(records["draw"]["observations"], [
            dict(source="e2e", path="output/artpipe/sample/paint/result.png", verdict="partial",
                 note="rough", report=report, revision="checked", references="kettle"),
        ])
        for kind, verdict, note, finding, limit in [
            ("depth", "pass", "Fixed", "Sky depth", "two samples"),
            ("outpaint", "pass", "Fixed", "Outpaint", "wide crop"),
            ("character", "pass", "Fixed", "Blank face", "visible"),
            ("edit", "pass", "Fixed", "Identity background", "unchanged"),
            ("pose", "partial", "Partly fixed", "Pose drift", "motion"),
            ("img2img", "pass", "Fixed", "Recolor at 0.48", "palette"),
            ("mesh", "pass", "Fixed", "Model, reconstruct and clay", "closed"),
            ("meshprep", "partial", "Partly fixed", "Gameprop", "holes remain"),
        ]:
            self.assertEqual(records[kind]["observations"],
                             [dict(source="validation", verdict=verdict, note=note, report=independent, finding=finding)])
            self.assertEqual(records[kind]["follow_ups"], [dict(report=independent, note=limit)])

    def test_validation_tables_use_original_output_and_keep_provenance(self):
        run = "output/artpipe/20261219T000001Z-def"
        original = f"{run}/paint/result.png"
        report = "output/validation/paint/review/NOTES.md"
        self.write(f"{run}/manifest.json", {
            "code_sha256": "render-sha",
            "steps": [{"id": "paint", "kind": "draw", "result": {"path": original}}],
        })
        self.write("output/validation/paint/review/provenance.json",
                   {"paint": {"head": "validation-sha", "results": [f"{run}/other/image.png", original]}})
        self.write(report, "| Kind | Verdict | Output | Review |\n"
                   "|---|---|---|---|\n"
                   "| [Drawing](paint/guide.md) | good | [image](paint/result.png) | crisp |\n"
                   "| [Drawing](paint/guide.md) | reject | | missing image |\n"
                   "| [Drawing](paint/guide.md) | unreviewed | placeholder.png | pending |\n"
                   "\n## Draw\n"
                   "Works end to end on 0/1 cases.\n"
                   f"- Failed replay {original}\n"
                   "Works end to end on 1/1 cases.\n"
                   f"- Replayed {run}/paint/\n"
                   f"- Unlinked {run}/missing/result.png\n"
                   f"Additional reference {original}\n")
        records = evidence.collect(self.home, ["draw"])
        self.assertEqual(set(records), {"draw"})
        self.assertEqual(records["draw"]["observations"], [
            dict(source="validation", path=original, verdict="pass", note="crisp", report=report,
                 revision="validation-sha", workflow="paint"),
            dict(source="validation", path=original, verdict="pass", note=f"- Replayed {run}/paint/",
                 report=report, revision="render-sha"),
        ])

    def test_manifest_scan_spans_batches_and_skips_symlinked_documents(self):
        for index in range(35):
            path = f"output/artpipe/run-{index:02}/manifest.json"
            self.write(path, {"code_revision": str(index), "steps": [{"id": "paint", "kind": "draw"}]})
        base = self.home / "output/artpipe"
        self.write("output/artpipe/revision/manifest.json", {
            "code_revision": "recorded", "tools": {"draw": "v4"}, "steps": [{"id": "paint", "kind": "draw"}],
        })
        self.write("output/artpipe/no-revision/manifest.json", {"steps": [{"id": "paint", "kind": "draw"}]})
        (base / "alias").symlink_to(base / "run-00", target_is_directory=True)
        (base / "linked").mkdir()
        (base / "linked/manifest.json").symlink_to(base / "run-01/manifest.json")
        values = evidence.manifests(self.home)
        self.assertEqual(values.pop("output/artpipe/revision/paint")["revision"], "recorded")
        self.assertIsNone(values.pop("output/artpipe/no-revision/paint")["revision"])
        self.assertEqual({key: row["revision"] for key, row in values.items()},
                         {f"output/artpipe/run-{i:02}/paint": str(i) for i in range(35)})
        self.assertEqual({row["kind"] for row in values.values()}, {"draw"})

    def test_review_source_disambiguates_human_agent_and_battery_rows(self):
        path = "output/artpipe/20261219T000002Z-abc/paint/result.png"
        self.write("output/battery/ratings.csv",
                   "source,kind,verdict,note\n"
                   f"{path},draw,pass,battery baseline\n")
        self.write("output/review/rerun/review.json", {
            "reviewer_type": "human",
            "reviewer": "agent",
            "assets": [
                {"id": "first", "source": path, "reviewed": True, "kind": "draw",
                 "verdict": "partial", "reviewer": "person", "defects": "owner saw roughness"},
                {"id": "second", "source": path, "reviewed": True, "kind": "draw", "rubric": "checked",
                 "verdict": "fail", "reviewer_type": "agent", "defects": "duplicate automated rating"},
                {"id": "third", "source": "separate.png", "reviewed": True, "kind": "draw",
                 "verdict": "works", "reviewer": "owner", "defects": "clean"},
            ],
        })
        self.write("output/artpipe/20261219T000002Z-abc/manifest.json", {
            "steps": [{"id": "paint", "kind": "draw", "result": {"path": path}}],
        })
        alternate = path.replace("result.png", "detail.png")
        self.write("output/review/single/review.json", {
            "reviewer": "agent",
            "assets": [
                {"source": alternate, "reviewed": True, "kind": "draw", "verdict": "pass", "reviewer": "contributor"},
                {"source": "unknown/", "reviewed": True, "kind": "draw", "verdict": "partial"},
            ],
        })
        observations = evidence.collect(self.home, ["draw"])["draw"]["observations"]
        self.assertEqual([(r["source"], r["path"], r["verdict"], r.get("reviewer")) for r in observations],
                         [("battery", path, "pass", None), ("human", path, "partial", "person"),
                          ("human", "separate.png", "pass", "owner"), ("human", alternate, "pass", "contributor"),
                          ("agent", "unknown/", "partial", "agent")])

    def test_reports_link_by_heading_or_run_reference_and_ignore_archives(self):
        run = "output/artpipe/20261219T000003Z-abc"
        self.write(f"{run}/manifest.json", {"steps": [{"id": "paint", "kind": "draw", "health": "unscored"}]})
        prose = "output/validation/notes/GEOMETRY.md"
        heading = "output/validation/notes/SECTION.md"
        self.write(prose, f"See {run}/paint/output.png\n")
        self.write(heading, "## Draw\ncheck history\n")
        self.write("output/worktrees/old/validation/REPORT.md", f"## Draw\nSee {run}/paint/output.png\n")
        self.assertEqual(evidence.collect(self.home, ["draw"])["draw"],
                         {"observations": [], "follow_ups": [], "reports": [prose, heading]})
