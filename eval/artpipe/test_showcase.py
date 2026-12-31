"""Curated cards, incremental publication and append-only example assessments."""

from contextlib import closing
import http.client
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/dev"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import gallery
import quality
import review_index
import review_server
import showcase


class ShowcaseTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name).resolve()
        self.shelf = showcase.Shelf(self.home, review_index.TYPES, ["cardrig", "pixelcam"])

    def publish(self, kind, *, summary="Move the camera. Watch the foreground.", path="output/asset.wav"):
        target = self.home / "output/showcase" / kind / "showcase.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        example = dict(id="one", use_case="Changing light", caption="Check <edges>", style="Ink",
                       result="limitation", note="A gap", run="output/artpipe/run/manifest.json", seed=12,
                       inputs=[dict(path="input/start.glb", label="Model")],
                       outputs=[dict(path=path, label="Result"), dict(path="output/mix.mid", label="Notes")])
        target.write_text(json.dumps(dict(kind=kind, title="Sunrise", summary=summary,
                                         examples=[example, dict(example, id="two")])))
        return target

    def test_incremental_and_partial_files(self):
        for kind in ("level", "branchstage", "continuousbank", "roadmesh", "fastimage",
                     "mapart", "controlprompts", "cardfaces"):
            self.publish(kind)
            self.assertNotIn(kind, review_index.AREA)
        self.publish("escape", path="../outside.png")
        self.publish("other", path="/outside.png")
        path = self.publish("voice")
        self.assertTrue(self.shelf.update())
        self.assertEqual(list(self.shelf.entries), ["voice", "cardrig"])
        self.assertFalse(self.shelf.entries["cardrig"][2])
        self.assertIn("strokes", self.shelf.entries["cardrig"][1]["summary"])
        with patch.object(showcase, "workflow", side_effect=AssertionError):
            path.parent.parent.joinpath("escape/showcase.json").unlink()
            path.parent.parent.joinpath("other/showcase.json").unlink()
            self.assertFalse(self.shelf.update())
        path.write_text("{")
        self.assertFalse(self.shelf.update())
        self.publish("voice", summary="A second edit.")
        self.publish("icon")
        self.assertTrue(self.shelf.update())
        self.assertEqual(list(self.shelf.entries), ["icon", "voice", "cardrig"])
        self.assertEqual(self.shelf.entries["voice"][1]["summary"], "A second edit.")
        unchanged = self.shelf.entries["voice"]
        self.publish("music")
        self.shelf.update()
        self.assertIs(unchanged, self.shelf.entries["voice"])
        path.unlink()
        self.assertTrue(self.shelf.update())
        self.assertNotIn("voice", self.shelf.entries)

    def test_display_edit_expires_when_source_changes(self):
        self.shelf.copy["icon"] = dict(source=showcase.uid("Draft."), summary="Edited.")
        self.publish("icon", summary="Draft.", path="output/custom.extension")
        self.shelf.update()
        _, meta, examples = self.shelf.entries["icon"]
        self.assertEqual(meta["summary"], "Edited.")
        self.assertEqual(examples[0]["outputs"][0]["type"], "file")
        self.publish("icon", summary="A new description.")
        self.shelf.update()
        self.assertEqual(self.shelf.entries["icon"][1]["summary"], "A new description.")

    def test_owner_feedback_and_media_without_run_scan(self):
        self.publish("voice")
        (self.home / "output/asset.wav").write_bytes(b"sound")
        with review_server.ReviewServer(self.home) as server, patch.object(
                review_index, "inventory", side_effect=AssertionError):
            server.update_showcase()
            worker = threading.Thread(target=server.serve_forever, args=(.01,), daemon=True)
            worker.start()
            try:
                def request(url, body=None):
                    with closing(http.client.HTTPConnection(server.host, timeout=3)) as client:
                        client.request("POST" if body else "GET", url, json.dumps(body) if body else None,
                                       {"Content-Type": "application/json", "Origin": "http://" + server.host})
                        res = client.getresponse()
                        self.assertEqual(res.status, 200)
                        return res.read()

                data = json.loads(request("/showcase"))
                self.assertEqual(json.loads(request("/showcase?" + data["version"])), {"version": data["version"]})
                first, second = data["items"]
                self.assertEqual(first["outputs"][1]["wav"], first["outputs"][0]["id"])
                self.assertEqual(request("/media/" + first["outputs"][0]["id"]), b"sound")
                self.assertEqual(first["inputs"][0]["type"], "model")
                self.assertEqual(first["run"], "run")
                for item, rating in ((first, 5), (second, 2), (first, None)):
                    request("/feedback", dict(scope="showcase", kind="voice", id=item["id"], rating=rating))
                refreshed = json.loads(request("/showcase?" + data["version"]))
                self.assertNotEqual(refreshed["version"], data["version"])
                feedback = refreshed["feedback"]
                self.assertEqual(list(feedback), [second["key"]])
                self.assertEqual(feedback[second["key"]]["example_id"], "two")
                self.assertEqual(quality.records(self.home, ["voice"])["voice"]["owner_ratings"], {"2": 1})
                self.assertEqual(len((self.home / quality.LOG).read_text().splitlines()), 3)
                self.assertIsNone(server.catalog)
            finally:
                server.shutdown()
                worker.join(1)

    def test_feedback_snapshots_and_clears(self):
        log = self.home / quality.LOG
        log.parent.mkdir(parents=True)
        workflow = dict(kind="voice", path=None)
        one = dict(workflow, example_id="one", path="output/shared.wav")
        two = dict(one, example_id="two")
        history = [dict(workflow, note="T" * n) for n in range(1, 229)]
        history += [dict(one, note="draft", path="output/old.wav", rating=1),
                    dict(two, note="second"), dict(workflow, note=""),
                    dict(one, note="final", rating=4, example_key="showcase/voice/one")]
        original = "".join(json.dumps(row) + "\n" for row in history)
        with log.open("a") as f:
            f.write(original)
        summary = review_server.summary(self.home)["kinds"]["voice"]
        self.assertEqual(summary["reviewed"], 2)
        self.assertEqual(summary["notes"], {"showcase/voice/one": "final", "showcase/voice/two": "second"})
        self.assertEqual(summary["note"], "")
        self.assertEqual(quality.command(self.home, ["voice"], None)["sources"]["owner"], 2)
        info = quality.command(self.home, ["voice"], "voice")["quality"]
        self.assertEqual(info["owner_ratings"], {"4": 1})
        self.assertEqual(len(info["owner"]), 2)
        self.assertEqual(info["follow_ups"], [])
        self.assertEqual(log.read_text(), original)
        with log.open("a") as f:
            for row in (dict(workflow, note="new"), dict(workflow, note="latest"), one):
                f.write(json.dumps(row) + "\n")
        self.assertEqual(review_server.summary(self.home)["kinds"]["voice"]["note"], "latest")
        info = quality.records(self.home, ["voice"])["voice"]
        self.assertEqual(info["owner_ratings"], {})
        self.assertEqual(info["follow_ups"], [dict(report=quality.LOG, note="latest")])
        self.assertEqual(set(quality.latest(self.home)), {"voice", "showcase/voice/two"})

    @unittest.skipUnless(shutil.which("node"), "note behavior test needs Node")
    def test_notes_wait_for_idle_or_blur(self):
        code = (review_server.UI / "notes.js").read_text()
        subprocess.run(["node", "--input-type=module"], check=True, input=code + """
import assert from 'node:assert/strict'
const timers = new Set(), writes = []
function setTimeout(fn, ms) { assert.equal(ms, 1500); timers.add(fn); return fn }
function clearTimeout(fn) { timers.delete(fn) }
const notes = noteEditor((item, change) => writes.push([item,change.note]), () => {})
const workflow = {value:''}, example = {value:'draft'}
let kind = 'voice'
notes.bind(workflow, () => ({kind}))
notes.bind(example, () => ({kind, id:'one'}))
for (let i = 0; i < 228; i++) { workflow.value += 'T'; workflow.oninput() }
assert.equal(notes.dirty, true)
assert.equal(timers.size, 1)
assert.deepEqual(writes, [])
for (const fire of timers) fire()
workflow.onblur()
assert.equal(notes.dirty, false)
assert.deepEqual(writes, [[{kind}, 'T'.repeat(228)]])
workflow.value = ''
workflow.oninput()
workflow.onblur()
assert.equal(timers.size, 0)
assert.deepEqual(writes[1], [{kind}, ''])
example.oninput()
example.value = 'complete'
example.oninput()
kind = 'icon'
notes.flush()
notes.flush()
assert.deepEqual(writes.slice(2), [[{kind:'voice', id:'one'}, 'complete']])
assert.equal(timers.size, 0)
""", text=True)

    def test_static_and_archive(self):
        path = self.publish("icon", path="output/made.png")
        before = path.read_bytes()
        self.publish("bake")
        page = gallery.build(home=self.home, include_worktrees=False, kinds=["icon", "bake"])
        html = Path(page["path"]).read_text()
        self.assertEqual(html.count("<h2>Sunrise</h2>"), 1)
        self.assertIn('Check &lt;edges&gt;', html)
        self.assertIn('class="warn">Limitation', html)
        self.assertLess(html.index("<h1>Showcase"), html.index('<details id="archive">'))
        self.assertEqual(path.read_bytes(), before)
        chunks = {"output/artpipe/run": dict(files=[], meta=dict(run="run", steps={
            "old": dict(kind="bake"), "keep": dict(kind="mesh")})),
                  "output/artpipe/run/old": dict(files=["model.glb"], meta={}),
                  "output/artpipe/run/keep": dict(files=["model.glb"], meta={})}
        archive = review_server.Catalog(self.home, chunks)
        self.assertEqual(list(archive.kinds), ["mesh"])
        self.assertEqual(len(archive.items), 1)
