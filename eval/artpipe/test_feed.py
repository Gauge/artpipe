"""The gallery feed: index, filters, search, cached thumbnails, background tagging and the key-free startup log."""

from contextlib import closing, redirect_stderr
import http.client
import io
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/dev"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from PIL import Image

import feed
import feed_tagger
import feed_tags
import latest
import review_server as server

RUN = "artpipe/20261217T100000Z-abcd1234"


class FeedCase(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.home = Path(folder.name).resolve() / "home"
        self.output = self.home / "output"
        self.output.mkdir(parents=True)
        self.now = time.time()

    def png(self, name, size=(64, 96), minutes=10, color=(200, 30, 30, 255)):
        path = self.output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGBA", size, color).save(path)
        stamp = self.now - minutes * 60
        os.utime(path, (stamp, stamp))
        return str(path)

    def raw(self, name, data=b"x", minutes=10):
        path = self.output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        stamp = self.now - minutes * 60
        os.utime(path, (stamp, stamp))
        return str(path)

    def manifest(self, run, steps):
        self.raw(f"artpipe/{run}/manifest.json", json.dumps(
            {"state": "ok", "job": {"seed": 1, "steps": steps}}).encode())

    def build(self, watch=()):
        self.view = latest.Latest(self.home, watch)
        index = feed.Feed(self.home, self.view)
        index.refresh()
        return index

    def ids(self, index, **params):
        return [r["id"] for r in index.query({k: [v] for k, v in params.items()})["items"]]

    def paths(self, index, **params):
        return [index.by_id[i].path.rsplit("/", 1)[-1] for i in self.ids(index, **params)]

    def populate(self):
        """Three steps of one run (two engines), a sheet, a sequence, a video-less folder and non-viewable files."""
        self.manifest("20261217T100000Z-abcd1234", [
            {"id": "s1", "kind": "character", "engine": "klein", "seed": 17, "prompt": "A girl with twintails in a forest"},
            {"id": "s2", "kind": "pose", "engine": "sdxl", "seed": 18, "prompt": "Pixel art knight, side view", "character": "Ada"},
            {"id": "s3", "kind": "fx", "engine": "klein", "seed": 19, "prompt": "Blue sparks"}])
        self.png(f"{RUN}/s1/a.png", (64, 96), 30)
        self.png(f"{RUN}/s2/b.png", (128, 64), 20)
        self.png(f"{RUN}/s3/c.png", (512, 512), 10)
        self.png("showcase/_set/checkpoints/review-pass.png", (200, 100), 5)
        self.png("showcase/_set/contact-grid.png", (300, 300), 4)
        for i in range(5):
            self.png(f"showcase/_walk/walk_{i:03}.png", (32, 32), 3)
        self.raw("showcase/_set/data.json", b'{"a": 1}', 2)
        self.raw("showcase/_set/line.wav", b"RIFF", 1)
        self.raw("showcase/_set/model.glb", b"glTF", 1)
        self.raw("showcase/_set/lone.glb", b"glTF", 1)
        self.png("showcase/_set/model.png", (80, 80), 1)


class IndexTests(FeedCase):
    def test_every_render_is_one_record_newest_first_with_its_own_aspect(self):
        self.populate()
        index = self.build()
        tiles = index.query({})["items"]
        self.assertEqual([i["m"] for i in tiles], sorted((i["m"] for i in tiles), reverse=True))
        by_name = {Path(index.by_id[i["id"]].path).name: i for i in tiles}
        self.assertEqual((by_name["a.png"]["w"], by_name["a.png"]["h"]), (64, 96))
        self.assertEqual((by_name["b.png"]["w"], by_name["b.png"]["h"]), (128, 64))
        # Each render of every run step is listed on its own, with no group in between.
        self.assertTrue({"a.png", "b.png", "c.png"} <= set(by_name))

    def test_types_badges_and_default_hiding(self):
        self.populate()
        index = self.build()
        kinds = {Path(r.path).name: r.type for r in index.recs}
        self.assertEqual(kinds["a.png"], "image")
        self.assertEqual(kinds["review-pass.png"], "sheet")
        self.assertEqual(kinds["contact-grid.png"], "sheet")
        self.assertEqual(kinds["walk_000.png"], "animation")  # a numbered sequence is one animation
        self.assertEqual(kinds["data.json"], "data")
        shown = self.paths(index)
        self.assertNotIn("review-pass.png", shown)  # sheets are filtered out until asked for
        self.assertNotIn("line.wav", shown)
        self.assertNotIn("data.json", shown)
        self.assertNotIn("lone.glb", shown)
        self.assertNotIn("model.glb", shown)
        self.assertIn("walk_000.png", shown)
        self.assertEqual(set(self.paths(index, type="sheet")), {"review-pass.png", "contact-grid.png"})

    def test_non_viewable_assets_show_only_when_asked(self):
        self.populate()
        index = self.build()
        self.assertEqual({"data.json", "line.wav", "lone.glb"} <= set(self.paths(index, nv="0")), True)
        self.assertEqual(self.paths(index, nv="0").count("model.glb"), 0)  # a 3D file with a preview needs its own switch
        self.assertIn("line.wav", self.paths(index, audio="1"))
        self.assertNotIn("data.json", self.paths(index, audio="1"))
        self.assertIn("model.glb", self.paths(index, m3d="1"))
        self.assertNotIn("lone.glb", self.paths(index, m3d="1"))

    def test_sizes_come_from_the_cache_on_restart(self):
        self.populate()
        first = self.build()
        calls = []
        real = feed.probe_image
        with mock.patch.object(feed, "probe_image", side_effect=lambda p: calls.append(p) or real(p)):
            second = feed.Feed(self.home, latest.Latest(self.home))
            second.refresh()
        self.assertEqual(calls, [])
        self.assertEqual(self.ids(first), self.ids(second))

    def test_new_files_appear_and_old_ones_stay(self):
        self.populate()
        view = latest.Latest(self.home)
        index = feed.Feed(self.home, view)
        index.refresh()
        before = self.ids(index)
        self.png("showcase/_later/new.png", (40, 40), 0)
        view.scan()
        index.refresh()
        after = self.ids(index)
        self.assertEqual(after[0] not in before, True)
        self.assertEqual(set(before) | {after[0]}, set(after))

    def test_run_facts_come_from_the_manifest(self):
        self.populate()
        index = self.build()
        rec = next(r for r in index.recs if Path(r.path).name == "b.png")
        detail = index.detail(rec.id)
        self.assertEqual((detail["workflow"], detail["engine"], detail["seed"], detail["character"]), ("pose", "sdxl", 18, "Ada"))
        self.assertEqual((detail["run"], detail["step"], detail["position"]), ("20261217T100000Z-abcd1234", "s2", (2, 3)))
        self.assertIn("Pixel art knight", detail["prompt"])
        self.assertEqual(detail["w"], 128)
        self.assertTrue(detail["manifest"])


class FilterTests(FeedCase):
    def setUp(self):
        super().setUp()
        self.populate()
        self.index = self.build()

    def test_workflow_engine_style_and_subject(self):
        self.assertEqual(self.paths(self.index, wf="pose"), ["b.png"])
        self.assertEqual(self.paths(self.index, wf="fx,pose"), ["c.png", "b.png"])
        self.assertEqual(sorted(self.paths(self.index, engine="klein")), ["a.png", "c.png"])
        self.assertEqual(self.paths(self.index, style="pixel art"), ["b.png"])
        self.assertEqual(self.paths(self.index, subject="Ada"), ["b.png"])

    def test_shape_and_minimum_size(self):
        self.assertEqual(self.paths(self.index, shape="portrait"), ["a.png"])
        self.assertEqual(self.paths(self.index, shape="landscape"), ["b.png"])
        self.assertEqual(sorted(self.paths(self.index, shape="square")), ["c.png", "model.png", "walk_000.png"])
        self.assertEqual(sorted(self.paths(self.index, min="70")), ["c.png", "model.png"])  # the shorter side counts
        self.assertEqual(self.paths(self.index, min="500"), ["c.png"])

    def test_date_and_sort(self):
        old = self.png("showcase/_old/old.png", (10, 10), 60 * 24 * 40)
        index = self.build()
        self.assertNotIn("old.png", self.paths(index, date="month"))
        self.assertIn("old.png", self.paths(index, date="all"))
        self.assertEqual(self.paths(index)[-1], "old.png")
        self.assertEqual(self.paths(index, sort="oldest")[0], "old.png")
        self.assertEqual(self.paths(index, sort="largest")[0], "c.png")
        self.assertEqual(self.paths(index, sort="smallest")[0], "old.png")
        self.assertTrue(os.path.exists(old))

    def test_filters_combine(self):
        self.assertEqual(self.paths(self.index, engine="klein", shape="square", min="70"), ["c.png"])
        self.assertEqual(self.paths(self.index, engine="klein", wf="pose"), [])

    def test_status_and_reviewer_verdicts(self):
        index = self.index
        a, b, c = (next(r for r in index.recs if Path(r.path).name == n) for n in ("a.png", "b.png", "c.png"))
        feedback = self.home / "data/artpipe/feedback/owner.jsonl"
        feedback.parent.mkdir(parents=True)
        rows = [dict(kind="x", path=str(Path(a.path).relative_to(self.home)), verdict="good", reviewer="owner", timestamp="2026-12-17T10:00:00+00:00"),
                dict(kind="x", path=str(Path(b.path).relative_to(self.home)), verdict="reject", reviewer="owner", timestamp="2026-12-17T10:00:00+00:00")]
        feedback.write_text("".join(json.dumps(r) + "\n" for r in rows))
        bundle = self.output / "review/20261217T100000Z-abcd1234-1/review.json"
        bundle.parent.mkdir(parents=True)
        bundle.write_text(json.dumps({"manifest": f"output/{RUN}/manifest.json", "assets": [
            {"id": "s3", "reviewed": True, "defects": "edge halo on the left"}]}))
        index.refresh()
        index.built = 0
        index.rejoin()
        self.assertEqual(sorted(self.paths(index, status="unreviewed")), ["model.png", "walk_000.png"])
        self.assertEqual(self.paths(index, status="rejected"), ["b.png"])
        self.assertEqual(sorted(self.paths(index, status="notfinal")), ["a.png", "c.png"])
        self.assertEqual(self.paths(index, verdict="pass"), ["a.png"])
        self.assertEqual(self.paths(index, verdict="fail"), ["b.png"])
        self.assertEqual(self.paths(index, verdict="defects"), ["c.png"])
        self.assertEqual(index.detail(c.id)["review"]["defects"], ["edge halo on the left"])
        self.assertEqual(self.paths(index, status="notfinal,rejected", verdict="pass"), ["a.png"])

    def test_catalog_final_pick_and_log_verdict_by_pixel_hash(self):
        index = self.index
        a = next(r for r in index.recs if Path(r.path).name == "a.png")
        db = self.home / "data/artpipe/catalog.sqlite3"
        db.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(db) as conn:
            conn.execute("CREATE TABLE assets (id TEXT PRIMARY KEY, kind TEXT, goal TEXT, seed INTEGER, model TEXT, date TEXT, review TEXT, detail TEXT)")
            conn.execute("INSERT INTO assets VALUES('r/s1','k','g',1,'m','2026-12-17','accepted',?)", (json.dumps(
                {"reviewer": "someone", "files": [{"path": str(Path(a.path).relative_to(self.home))}]}),))
        index.rejoin()
        self.assertEqual(self.paths(index, status="final"), ["a.png"])
        # A review-log row is joined by pixel hash, once the tagger has read the image.
        _, pixel = None, feed_tagger.load_image(a.path)[0]
        log = self.home / "data/artpipe/reviews/log.jsonl"
        log.parent.mkdir(parents=True)
        log.write_text(json.dumps({"event": "review", "key": "k", "image": pixel, "reviewer": "bot", "verdict": None, "score": 7, "at": "2026-12-17T10:00:00Z"}) + "\n")
        index.accept([dict(path=a.path, mtime=a.time, sha="f" * 64, pixel=pixel)])
        index.joins = feed.Joins(self.home, index.output, index.bundles)
        index.rejoin()
        self.assertEqual(self.paths(index, verdict="advisory"), ["a.png"])
        self.assertEqual(index.detail(a.id)["review"]["reviews"][-1]["reviewer"], "bot")

    def test_include_or_exclude_and_groups_and(self):
        # populate(): a=character/klein, b=pose/sdxl/pixel art/Ada, c=fx/klein, plus model.png and the walk animation.
        one = lambda **p: sorted(self.paths(self.index, **p))
        # Included values of one group are OR-ed.
        self.assertEqual(one(wf="fx,pose"), ["b.png", "c.png"])
        # An excluded value removes its records; with no include it keeps everything else.
        rest = one(wf_not="pose")
        self.assertNotIn("b.png", rest)
        self.assertEqual(set(rest), set(one()) - {"b.png"})
        # Exclusion wins over inclusion of the same value, and removes only what it matches.
        self.assertEqual(one(wf="fx,pose", wf_not="pose"), ["c.png"])
        self.assertEqual(one(wf="pose", wf_not="pose"), [])
        # Groups are AND-ed: klein records that are not fx.
        self.assertEqual(one(engine="klein", wf_not="fx"), ["a.png"])
        self.assertEqual(one(engine_not="klein", wf="pose,fx"), ["b.png"])
        # Records with no value for a group pass an exclusion and fail an inclusion.
        self.assertIn("walk_000.png", one(engine_not="klein"))
        self.assertNotIn("walk_000.png", one(engine="klein,sdxl"))
        # Multi-valued groups (a record can have several styles) drop on any excluded value.
        self.assertEqual(one(style_not="pixel art"), sorted(set(one()) - {"b.png"}))
        self.assertEqual(one(subject_not="Ada"), sorted(set(one()) - {"b.png"}))
        self.assertEqual(one(shape_not="square,portrait"), ["b.png"])
        # Types are three-state too: excluding images leaves the default animations.
        self.assertEqual(one(type_not="image"), ["walk_000.png"])
        self.assertEqual(sorted(self.paths(self.index, type="sheet", type_not="sheet")), [])
        self.assertIn("review-pass.png", self.paths(self.index, type="image,sheet"))

    def test_include_exclude_for_status_and_verdict(self):
        index = self.index
        a = next(r for r in index.recs if Path(r.path).name == "a.png")
        feedback = self.home / "data/artpipe/feedback/owner.jsonl"
        feedback.parent.mkdir(parents=True)
        feedback.write_text(json.dumps(dict(kind="x", path=str(Path(a.path).relative_to(self.home)), verdict="reject",
                                            reviewer="owner", timestamp="2026-12-17T10:00:00+00:00")) + "\n")
        index.rejoin()
        self.assertEqual(self.paths(index, status_not="unreviewed"), ["a.png"])
        self.assertNotIn("a.png", self.paths(index, status_not="rejected"))
        self.assertEqual(self.paths(index, verdict_not="fail", status="unreviewed", wf="character"), [])
        self.assertNotIn("a.png", self.paths(index, verdict_not="fail"))
        self.assertIn("a.png", self.paths(index, verdict_not="pass"))

    def test_tag_search_excludes_with_a_minus(self):
        rec = next(r for r in self.index.recs if Path(r.path).name == "a.png")
        self.index.accept([dict(path=rec.path, mtime=rec.time, sha="a" * 64, pixel=None,
                                data=dict(tags=["blue hair", "outdoors"], chars=[], caption="", objects=[]))])
        self.assertEqual(self.paths(self.index, q="tag:outdoors"), ["a.png"])
        self.assertNotIn("a.png", self.paths(self.index, q="-tag:outdoors"))
        self.assertIn("c.png", self.paths(self.index, q='-tag:"blue hair"'))
        self.assertEqual(self.paths(self.index, q="tag:outdoors -tag:outdoors"), [])

    def test_exclusions_round_trip_in_the_key_and_ignore_unknown_values(self):
        f = feed.Filters({"wf": ["a"], "wf_not": ["b,a"], "status_not": ["bogus,final"]})
        self.assertEqual((f.exclude["wf"], f.exclude["status"], f.include["wf"]), (("a", "b"), ("final",), ("a",)))
        self.assertNotEqual(feed.Filters({"wf": ["a"]}).key, feed.Filters({"wf_not": ["a"]}).key)
        self.assertEqual(feed.Filters({"wf_not": ["b,a"]}).key, feed.Filters({"wf_not": ["a,b"]}).key)

    def test_url_parameters_normalize(self):
        f = feed.Filters({})
        self.assertEqual((f.types, f.hide, f.sort, f.date), (("animation", "image"), True, "newest", "all"))
        f = feed.Filters({"type": ["sheet,junk"], "status": ["final,bad"], "min": ["x"], "date": ["never"], "sort": ["random"]})
        self.assertEqual((f.types, f.status, f.min, f.date, f.sort), (("sheet",), ("final",), 0, "all", "newest"))
        self.assertEqual(feed.Filters({"wf": ["b,a"]}).key, feed.Filters({"wf": ["a,b"]}).key)


class ClientStateTests(unittest.TestCase):
    """The page's three-state helpers, run in Node when it is installed."""

    SCRIPT = """
import {defaults, cycle, stateOf, toQuery, fromQuery, cycleTerm, termState} from %s
const st = defaults()
const out = {}
out.first = stateOf(st, 'wf', 'fx'); cycle(st, 'wf', 'fx')
out.second = stateOf(st, 'wf', 'fx'); cycle(st, 'wf', 'fx')
out.third = stateOf(st, 'wf', 'fx')
cycle(st, 'wf', 'pose'); cycle(st, 'style', 'pixel art'); cycle(st, 'style', 'pixel art'); cycle(st, 'type', 'image'); cycle(st, 'type', 'image')
out.query = toQuery(st).toString()
const back = fromQuery('?' + out.query)
out.roundtrip = toQuery(back).toString() === out.query && stateOf(back, 'style', 'pixel art') === 'out' && stateOf(back, 'type', 'image') === ''
out.defaultQuery = toQuery(defaults()).toString()
let q = 'blue'
q = cycleTerm(q, 'tag', 'blue hair'); out.q1 = q; out.s1 = termState(q, 'tag', 'blue hair')
q = cycleTerm(q, 'tag', 'blue hair'); out.q2 = q; out.s2 = termState(q, 'tag', 'blue hair')
q = cycleTerm(q, 'tag', 'blue hair'); out.q3 = q; out.s3 = termState(q, 'tag', 'blue hair')
console.log(JSON.stringify(out))
"""

    def test_cycle_url_and_search_terms(self):
        import shutil
        import subprocess
        node = shutil.which("node")
        if not node:
            self.skipTest("node is not installed")
        module = (Path(__file__).resolve().parents[2] / "tools/dev/review_ui/feed.js").as_uri()
        done = subprocess.run([node, "--input-type=module", "-e", self.SCRIPT % json.dumps(module)],
                              capture_output=True, text=True, timeout=30, check=True)
        out = json.loads(done.stdout)
        self.assertEqual((out["first"], out["second"], out["third"]), ("", "in", "out"))
        self.assertEqual(out["query"], "type=animation&wf=pose&wf_not=fx&style_not=pixel+art")
        self.assertTrue(out["roundtrip"])
        self.assertEqual(out["defaultQuery"], "")
        self.assertEqual((out["q1"], out["s1"]), ('blue tag:"blue hair"', "in"))
        self.assertEqual((out["q2"], out["s2"]), ('blue -tag:"blue hair"', "out"))
        self.assertEqual((out["q3"], out["s3"]), ("blue", ""))


class SearchTests(FeedCase):
    def setUp(self):
        super().setUp()
        self.populate()
        self.index = self.build()

    def tag(self, name, **data):
        rec = next(r for r in self.index.recs if Path(r.path).name == name)
        sha = (name[0] * 64)
        self.index.accept([dict(path=rec.path, mtime=rec.time, sha=sha, pixel=None, data=dict(dict(tags=[], chars=[], caption="", objects=[]), **data))])
        return rec

    def test_prompt_words_run_id_seed_and_workflow(self):
        self.assertEqual(self.paths(self.index, q="twintails forest"), ["a.png"])
        self.assertEqual(self.paths(self.index, q="knight"), ["b.png"])
        self.assertEqual(sorted(self.paths(self.index, q="run:abcd1234")), ["a.png", "b.png", "c.png"])
        self.assertEqual(self.paths(self.index, q="seed:19"), ["c.png"])
        self.assertEqual(self.paths(self.index, q="seed:1"), [])
        self.assertEqual(self.paths(self.index, q="wf:fx"), ["c.png"])
        self.assertEqual(self.paths(self.index, q="character:ada"), ["b.png"])

    def test_exclusion_phrases_and_no_match(self):
        self.assertEqual(sorted(self.paths(self.index, q="run:abcd1234 -knight")), ["a.png", "c.png"])
        self.assertEqual(self.paths(self.index, q='"blue sparks"'), ["c.png"])
        self.assertEqual(self.paths(self.index, q='"sparks blue"'), [])
        self.assertEqual(self.paths(self.index, q="nonsense"), [])

    def test_automatic_tags_captions_and_characters_are_searchable(self):
        self.tag("a.png", tags=["blue hair", "outdoors"], chars=["ada lovelace"], caption="an illustration of a girl", model="wd+florence")
        self.tag("c.png", objects=["tree"], caption="a tree at dusk")
        self.assertEqual(self.paths(self.index, q="outdoors"), ["a.png"])
        self.assertEqual(self.paths(self.index, q='tag:"blue hair"'), ["a.png"])
        self.assertEqual(self.paths(self.index, q="tag:tree"), ["c.png"])
        self.assertEqual(self.paths(self.index, q="dusk"), ["c.png"])
        self.assertEqual(self.paths(self.index, q="caption:girl"), ["a.png"])
        self.assertEqual(self.paths(self.index, subject="ada lovelace"), ["a.png"])
        self.assertIn("ada lovelace", [n for n, _ in self.index.facets()["subject"]])
        self.assertEqual(self.index.detail(next(r.id for r in self.index.recs if r.path.endswith("a.png")))["auto"], ["blue hair", "outdoors"])

    def test_tags_follow_the_content_hash(self):
        # Two files with the same bytes share one set of tags, and a restart keeps them.
        twin = self.png("showcase/_copy/twin.png", (64, 96), 9)
        a = self.tag("a.png", tags=["shared tag"])
        self.view.scan()
        self.index.refresh()
        self.index.accept([dict(path=twin, mtime=self.index.by_path[twin].time, sha="a" * 64, pixel=None)])
        self.assertEqual(self.paths(self.index, q="shared"), ["twin.png", "a.png"])
        again = feed.Feed(self.home, latest.Latest(self.home))
        again.refresh()
        self.assertEqual(sorted(self.paths(again, q="shared")), ["a.png", "twin.png"])
        self.assertEqual(a.sha, "a" * 64)

    def test_style_facet_uses_prompts_and_tags(self):
        self.tag("c.png", tags=["watercolor (medium)"], caption="a painting")
        names = dict(self.index.facets()["style"])
        self.assertEqual(names["pixel art"], 1)
        self.assertEqual(names["painterly"], 1)


class TaggerTests(FeedCase):
    def test_batches_start_with_the_newest_and_results_are_stored(self):
        self.populate()
        index = self.build()
        seen = []

        def runner(jobs):
            seen.append([Path(j["path"]).name for j in jobs])
            for i, job in enumerate(jobs):
                if i == 0:
                    yield dict(path=job["path"], mtime=job["mtime"], error="unreadable")
                else:
                    yield dict(path=job["path"], mtime=job["mtime"], sha=f"{i:064}", pixel=None,
                               data=dict(tags=["t%d" % i], chars=[], caption="cap", objects=[], model="florence"))
        tagger = feed_tags.Tagger(index, self.home, index.store_path, runner=runner, batch=3)
        self.assertEqual(tagger.once(), 3)
        self.assertEqual(seen[0][0], "model.png")  # newest renders first
        self.assertEqual(len(seen[0]), 3)
        self.assertEqual(tagger.once(), 3)
        self.assertNotIn(seen[0][0], seen[1])  # a file that failed to read is not retried until it changes
        self.assertEqual(len(index.store.skips()), 2)
        self.assertTrue(any(r.auto for r in index.recs))

    def test_transient_failures_back_off_and_are_not_remembered(self):
        self.populate()
        index = self.build()
        tagger = feed_tags.Tagger(index, self.home, index.store_path, batch=2,
                                  runner=lambda jobs: iter([dict(path=j["path"], mtime=j["mtime"], error="no GPU", retry=True) for j in jobs]))
        self.assertIsNone(tagger.once())
        self.assertEqual(index.store.skips(), {})
        self.assertEqual(len(index.pending(2)), 2)

    def test_illustration_hint_routes_the_wd_tagger(self):
        self.populate()
        index = self.build()
        hints = {Path(j["path"]).name: j["illustration"] for j in index.pending(20)}
        self.assertTrue(hints["a.png"] and hints["b.png"])  # character, pose and anime-like prompts
        self.assertFalse(hints["c.png"])

    def test_spawned_worker_streams_results_and_reports_a_crash(self):
        self.populate()
        index = self.build()
        stub = self.home / "stub.py"
        stub.write_text("import json, sys\njobs = json.load(sys.stdin)\n"
                        "print('not json')\n"
                        "for j in jobs:\n    print(json.dumps(dict(path=j['path'], mtime=j['mtime'], sha='b' * 64, pixel=None, data=dict(tags=['streamed']))), flush=True)\n"
                        "sys.stderr.write('x' * 200000)\nsys.exit(int(len(sys.argv) > 99))\n")
        tagger = feed_tags.Tagger(index, self.home, index.store_path, batch=2)
        with mock.patch.object(feed_tags, "WORKER", stub):
            self.assertEqual(tagger.once(), 2)  # a worker that writes 200 KB to stderr must not stall
        self.assertEqual(self.paths(index, q="streamed")[:1], ["model.png"])
        crash = self.home / "crash.py"
        crash.write_text("import sys\nsys.stderr.write('boom')\nsys.exit(3)\n")
        with mock.patch.object(feed_tags, "WORKER", crash), self.assertRaisesRegex(RuntimeError, "boom"):
            tagger.once()

    def test_worker_is_pinned_and_hashes_like_the_review_log(self):
        import reviewlog
        path = self.png("x.png", (30, 20))
        pixel, small = feed_tagger.load_image(path)
        self.assertEqual(pixel, reviewlog.pixel_hash(path))
        self.assertEqual(small.size, (30, 20))
        self.assertLessEqual(feed_tagger.CPUS + 2, 8)  # six for the worker, two for thumbnails
        self.assertTrue(feed_tagger.ILLUSTRATION.search("an anime girl"))
        self.assertEqual(feed_tags.THREADS["OMP_NUM_THREADS"], "2")


class ServerTests(FeedCase):
    def test_routes_thumbnails_details_and_files(self):
        self.populate()
        with server.ReviewServer(self.home) as app:
            app.feed.refresh()
            worker = threading.Thread(target=app.serve_forever, args=(.01,), daemon=True)
            worker.start()

            def get(route, **headers):
                with closing(http.client.HTTPConnection(app.host, timeout=5)) as client:
                    client.request("GET", route, headers=headers)
                    response = client.getresponse()
                    return response.status, response.read(), response.getheader("Content-Type")

            try:
                status, body, _ = get("/feed?limit=2")
                data = json.loads(body)
                self.assertEqual((status, len(data["items"]), data["ready"]), (200, 2, True))
                self.assertGreater(data["total"], 2)
                second = json.loads(get("/feed?limit=2&offset=2")[1])["items"]
                self.assertFalse({i["id"] for i in data["items"]} & {i["id"] for i in second})
                self.assertEqual(json.loads(get("/feed?wf=pose&type=image,animation")[1])["total"], 1)
                rec = next(r for r in app.feed.recs if r.path.endswith("c.png"))
                status, body, mime = get("/feed/thumb/" + rec.id)
                self.assertEqual((status, mime), (200, "image/webp"))
                with Image.open(io.BytesIO(body)) as thumb:
                    self.assertEqual(thumb.size, (feed.THUMB, feed.THUMB))  # a 512 px square, scaled to the column
                small = next(r for r in app.feed.recs if r.path.endswith("a.png"))
                with Image.open(io.BytesIO(get("/feed/thumb/" + small.id)[1])) as thumb:
                    self.assertEqual(thumb.size, (64, 96))  # never enlarged
                cached = list((self.home / feed.CACHE / "thumbs").rglob("*.webp"))
                self.assertEqual(len(cached), 2)
                with mock.patch.object(feed, "make_thumb", side_effect=AssertionError("cached")):
                    self.assertEqual(get("/feed/thumb/" + rec.id)[0], 200)
                detail = json.loads(get("/feed/item/" + small.id)[1])
                self.assertEqual((detail["workflow"], detail["seed"]), ("character", 17))
                self.assertEqual(get("/media/" + small.id)[0], 200)
                self.assertEqual(get("/feed/manifest/" + small.id)[0], 200)
                blob = next(r for r in app.feed.recs if r.path.endswith("data.json"))
                self.assertEqual(get("/feed/file/" + blob.id)[1], b'{"a": 1}')
                self.assertEqual(get("/feed/thumb/" + blob.id)[0], 404)
                self.assertEqual(get("/feed/item/nope")[0], 404)
                self.assertEqual(get("/feed", Host="example.com")[0], 403)
                self.assertIn("wf", json.loads(get("/feed/facets")[1]))
            finally:
                app.shutdown()

    def test_serve_prints_no_key(self):
        log = io.StringIO()
        with mock.patch.object(server.ReviewServer, "serve_forever", lambda self: None), \
                mock.patch.object(server.threading, "Thread"), redirect_stderr(log), \
                mock.patch.object(server, "lan_addresses", return_value=["127.0.0.2"]):
            server.serve(self.home, 0, host="0.0.0.0", tags=False)
        key = (self.home / server.KEY_FILE).read_text().strip()
        self.assertGreaterEqual(len(key), 32)
        self.assertNotIn(key, log.getvalue())
        self.assertIn(server.KEY_FILE, log.getvalue())


if __name__ == "__main__":
    unittest.main()
