"""Tiny independent runtime for workflow evidence, with no model or media reads."""

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/dev"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import gallery
import quality
import review_server


class QualityTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name).resolve()
        self.run = "20261216T115936Z-03618eac"
        self.root = "output/artpipe/" + self.run
        self.path = self.root + "/a/frame.png"

    def put(self, name, data):
        path = self.home / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(data if isinstance(data, str) else json.dumps(data))

    def build(self, kind="illustration"):
        kinds = [kind, "untested"]
        quality.command(self.home, kinds, None)
        return quality.command(self.home, kinds, kind)["quality"]

    def test_dedup_inputs_outcomes_health_and_revision(self):
        health = dict(media="image", metrics=dict(width=16, halo=None))
        self.put(self.root + "/manifest.json", dict(
            code_sha256="b"*64, job=dict(steps=[dict(id=i, kind="illustration", prompt="tree", seed=n)
                                               for n, i in enumerate("ab")]),
            steps=[dict(id=i, result=dict(path=f"{self.root}/{i}/frame.png", health=health)) for i in "ab"]))
        self.put("output/battery/ratings.csv",
                 "kind,source,style_tag,subject_tag,verdict,note,owner\n"
                 f"illustration,{self.path},flat,plant,partial,halo,True\n")
        agent = dict(kind="illustration", source=self.path, reviewed=True, reviewer="Codex agent")
        self.put("output/review/r/review.json", dict(manifest=self.root + "/manifest.json", assets=[
            dict(agent, verdict="partial", rubric={"style": 3}),
            dict(id="b", kind="illustration", reviewed=True, reviewer="Codex", defects="check stem")]))
        info = self.build()
        self.assertEqual((info["outputs"], info["inputs"], info["styles"]), (2, 1, ["flat"]))
        self.assertEqual(info["counts"]["battery"]["partial"], 1)
        self.assertEqual(info["counts"]["agent"]["unscored"], 1)
        self.assertFalse(info["human_reviewed"])
        self.assertEqual(info["worst"][0]["path"], self.path)
        self.assertEqual(info["last_verified"], "b"*64)
        self.assertEqual(info["metrics"], {"width": 2})
        self.assertLessEqual(len(quality.brief(info)), 3)
        self.assertEqual(quality.records(self.home, ["untested"])["untested"]["counts"], {})

    def test_slice_and_reports(self):
        self.put("output/validation/e2e-slice/REPORT.md",
                 f"A = {self.run}\n|Step|Kind|Inputs|Result|Seconds|Output|\n|---|---|---|---|---|---|\n"
                 "|A.a|mesh|-|works|1|A/a/model.glb|\n|A.b|mesh|@a|broken|3|A/error.log|\n")
        self.put("output/validation/e2e-slice/REVIEW.json", dict(commit="abcdef1"))
        self.put("output/validation/group/REPORT.md",
                 "|Kind|Status|Output|Review|\n|---|---|---|---|\n"
                 "|mesh|works with defects|[Model](model.glb)|Tear|\n")
        self.put("data/artpipe/tmp/purpose-audit.md",
                 "<td>mesh</td><td>ASSET</td><td>high</td>\n2. **mesh** — Check edges.\n")
        info = self.build("mesh")
        self.assertEqual((info["outputs"], info["inputs"]), (2, 0))
        self.assertEqual(info["counts"]["e2e"], {"pass": 1, "partial": 0, "fail": 1, "unscored": 0})
        self.assertEqual(info["counts"]["validation"]["partial"], 1)
        self.assertEqual(info["last_verified"], "abcdef1")
        self.assertEqual(info["worst"][0]["path"], self.root + "/error.log")
        self.assertEqual((info["purpose_class"], info["audit_rank"]), ("ASSET", 2))
        self.assertEqual(info["follow_ups"][0]["note"], "Check edges.")

    def test_live_owner_no_threshold_or_log_rewrite(self):
        row = dict(kind="voice", path=self.path)
        log = self.home / quality.LOG
        original = json.dumps(dict(row, note="Automated gallery save check")) + "\n" + json.dumps(row) + "\n"
        self.put(quality.LOG, original)
        self.assertFalse(self.build("voice")["human_reviewed"])
        self.assertEqual(log.read_text(), original)
        catalog = type("Index", (), dict(kinds=["voice"], items={"a": row}))
        with patch.object(quality, "collect", side_effect=AssertionError):
            for edit in (dict(rating=1, verdict="good"), dict(rating=5, verdict="needs work")):
                review_server.save(self.home, catalog, "abc", dict(kind="voice", id="a", **edit))
            info = quality.records(self.home, ["voice"])["voice"]
            self.assertEqual(info["owner_ratings"], {"5": 1})
            self.assertEqual(info["counts"]["owner"]["partial"], 1)
            self.assertTrue(info["human_reviewed"])
            review_server.save(self.home, catalog, "abc", dict(kind="voice", id="a"))
            self.assertFalse(quality.records(self.home, ["voice"])["voice"]["human_reviewed"])
        self.assertTrue(log.read_text().startswith(original))

    def test_static_gallery(self):
        self.put(self.root + "/manifest.json", dict(id=self.run, state="ok",
                 job=dict(steps=[dict(id="a", kind="illustration")]),
                 steps=[dict(id="a", state="ok", result=dict(path=self.path))]))
        self.put(self.path, "")
        self.put("output/battery/ratings.csv", "kind,source,verdict,note\nillustration," + self.path + ",fail,<bad>\n")
        self.build()
        page = gallery.build(home=self.home, include_worktrees=False)
        html = Path(page["path"]).read_text()
        self.assertIn("Evidence · 1 output", html)
        self.assertIn("&lt;bad&gt;", html)

    def test_independent_ratings_are_live_and_read_only(self):
        self.build()
        kinds = ["illustration", "mesh", "image"]
        cache = (self.home / quality.CACHE).read_bytes()
        row = dict(kind="illustration", id="example", outputs=[self.path], reviewer="blinded",
                   rating="poor", defect="seam")
        text = "\n".join(json.dumps(dict(row, id=str(i), rating=r))
                         for i, r in enumerate(("usable", "usable with fixes", "poor", "broken")))
        text += "\n" + json.dumps(dict(row, kind="mesh")) + "\n[]\n{"
        self.put(quality.INDEPENDENT, text)
        with patch.object(quality, "collect", side_effect=AssertionError):
            info = quality.command(self.home, kinds, kinds[0])["quality"]
            self.assertEqual(info["counts"]["independent"],
                             {"pass": 1, "partial": 1, "fail": 2, "unscored": 0})
            self.assertFalse(info["human_reviewed"])
            item = info["evidence"][2]
            self.assertEqual([item[k] for k in ("id", "rating", "reviewer", "defect", "path")],
                             ["2", "poor", "blinded", "seam", self.path])
            with patch.object(quality, "snapshot", side_effect=AssertionError):
                self.assertEqual(len(quality.command(self.home, kinds, None, "independent")["ratings"]), 5)
                self.assertEqual(quality.command(self.home, kinds, kinds[0], "independent")["ratings"],
                                 info["evidence"])
                self.assertEqual(quality.command(self.home, kinds, "image", "independent")["ratings"],
                                 info["evidence"])
        self.assertEqual((self.home / quality.INDEPENDENT).read_text(), text)
        self.assertEqual((self.home / quality.CACHE).read_bytes(), cache)

    @unittest.skipUnless(shutil.which("node"), "queue behavior test needs Node")
    def test_owner_queue(self):
        code = (review_server.UI / "queue.js").read_text()
        subprocess.run(["node", "--input-type=module"], check=True, input=code + """
import assert from 'node:assert/strict'
const rows = ['icon','icon','voice','voice','mesh','depth'].map((kind,i) =>
  ({kind, key:'showcase/' + kind + '/' + i}))
const notes = {legacy:{kind:'icon',rating:2}}
const order = () => ownerQueue(rows,notes).map(i => i.kind)
assert.deepEqual(order(), ['icon','voice','mesh','depth','icon','voice'])
notes[rows[0].key] = {kind:'icon', rating:5}
assert.deepEqual(order(), ['icon','voice','mesh','depth','voice'])
""", text=True)
