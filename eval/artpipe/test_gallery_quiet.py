"""The gallery is easy on the disk: a saved folder list, a slow scan, nothing during a card job, and reports on their own."""
from contextlib import closing
import http.client
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).parents[2]
sys.path[:0] = [str(ROOT / "tools/dev"), str(ROOT / "tools/artpipe")]
import feed
import gentle
import latest
import review_server
import samples
import samples_past

HOLD = "import fcntl,sys; f=open(sys.argv[1],'a'); fcntl.flock(f, fcntl.LOCK_EX); print(1, flush=True); sys.stdin.read()"


class Reads:
    """Records every path that Python lists, stats or opens below `root`."""
    def __init__(self, root):
        self.root, self.paths = str(root), []

    def __enter__(self):
        if not hasattr(Reads, "hooked"):
            Reads.hooked, Reads.active = True, None
            sys.addaudithook(lambda name, args: Reads.active and Reads.active.note(name, args))
        self.stat, Reads.active = os.stat, self
        self.patch = patch.object(os, "stat", lambda path, *a, **k: (self.add(path), self.stat(path, *a, **k))[1])
        self.patch.start()
        return self

    def __exit__(self, *_):
        self.patch.stop()
        Reads.active = None

    def note(self, name, args):
        if name in ("open", "os.scandir", "os.listdir"):
            self.add(args[0])

    def add(self, path):
        if isinstance(path, (str, os.PathLike)) and str(path).startswith(self.root):
            self.paths.append(os.path.relpath(str(path), self.root))

    def below(self, folder):
        return [p for p in self.paths if p == folder or p.startswith(folder + "/")]


class Base(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.home = Path(folder.name).resolve()
        (self.home / "output").mkdir()
        for name, value in dict(CALM=.1, LOOK=.05, REST=0).items():
            p = patch.object(gentle.Gentle, name, value)
            p.start()
            self.addCleanup(p.stop)

    def run_folder(self, name, days=3, kind="icon"):
        from PIL import Image
        run = self.home / "output/artpipe" / name
        (run / "one").mkdir(parents=True)
        Image.new("RGB", (64, 48), "red").save(run / "one/a.png")
        (run / "manifest.json").write_text(json.dumps(dict(state="done", job=dict(steps=[dict(id="one", kind=kind, seed=4)]))))
        old = time.time() - days * 86400
        for path in (run / "one/a.png", run / "manifest.json", run / "one", run, run.parent, run.parent.parent):
            os.utime(path, (old, old))

    def index(self):
        pace = gentle.Gentle(self.home)
        return feed.Feed(self.home, latest.Latest(self.home, gentle=pace, index=self.home / review_server.FOLDERS))

    def lease(self):
        lock = self.home / "data/artpipe/render.lock"
        lock.parent.mkdir(parents=True, exist_ok=True)
        lock.touch()
        job = subprocess.Popen([sys.executable, "-c", HOLD, str(lock)], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        job.stdout.readline()

        def end():
            if job.poll() is None:
                job.communicate()
        self.addCleanup(end)
        return end

    def until(self, test, seconds=10):
        end = time.monotonic() + seconds
        while not test() and time.monotonic() < end:
            time.sleep(.02)
        self.assertTrue(test())


class ScanTests(Base):
    def shown(self, index):
        return {(r.meta.run, r.meta.workflow, r.w) for r in index.recs}

    def test_a_restart_reads_only_changed_folders(self):
        for name in ("a", "b", "c"):
            self.run_folder(name)
        first = self.index()
        first.refresh()
        self.assertIsNone(first.error)
        self.assertEqual(self.shown(first), {(n, "icon", 64) for n in "abc"})
        self.run_folder("d")
        again = self.index()
        with Reads(self.home / "output") as reads:
            again.refresh()
        self.assertIsNone(again.error)
        self.assertEqual(self.shown(again), {(n, "icon", 64) for n in "abcd"})
        self.assertEqual([p for n in "abc" for p in reads.below(f"artpipe/{n}")], [])
        self.assertTrue(reads.below("artpipe/d"))

    def test_a_removed_run_leaves_the_saved_list(self):
        self.run_folder("a")
        self.run_folder("b")
        self.index().refresh()
        import shutil
        shutil.rmtree(self.home / "output/artpipe/a")
        for _ in range(2):
            index = self.index()
            index.refresh()
            self.assertEqual(self.shown(index), {("b", "icon", 64)})
        self.assertFalse([p for p in index.latest.index.folders() if "/artpipe/a" in p])

    def test_every_folder_is_checked_again_after_an_hour(self):
        self.run_folder("a")
        self.index().refresh()
        run = self.home / "output/artpipe/a"
        (run / "one/b.png").write_bytes((run / "one/a.png").read_bytes())
        for path in (run / "one/b.png", run / "one"):
            os.utime(path, (time.time() - 7200,) * 2)
        index = self.index()
        index.refresh()
        self.assertEqual(len(index.recs), 1)
        index.latest.checked -= 3700
        index.latest.scanned -= 60
        index.refresh()
        self.assertEqual(len(index.recs), 2)

    def test_the_scan_shows_parts_and_goes_on(self):
        for i in range(6):
            self.run_folder(f"r{i}")
        index = self.index()
        with patch.object(latest, "BUDGET_SECONDS", 0):
            index.latest.refresh()
            self.assertTrue(index.latest.more)
        index.refresh()
        self.assertEqual(len(index.recs), 6)

    def test_the_file_cache_fills_the_first_view_after_the_change(self):
        self.run_folder("a")
        self.index().refresh()
        (self.home / review_server.FOLDERS).unlink()
        index = self.index()
        end = self.lease()
        work = threading.Thread(target=index.refresh)
        work.start()
        self.until(lambda: index.recs and index.state()["waiting"])
        self.assertEqual(index.recs[0].w, 64)
        end()
        work.join(10)
        self.assertIsNone(index.error)
        self.assertEqual(self.shown(index), {("a", "icon", 64)})

    def test_a_damaged_list_starts_new(self):
        self.run_folder("a")
        self.index().refresh()
        (self.home / review_server.FOLDERS).write_bytes(b"no database at all" * 100)
        index = self.index()
        index.refresh()
        self.assertIsNone(index.error)
        self.assertEqual(self.shown(index), {("a", "icon", 64)})

    @unittest.skipUnless(Path("/proc/locks").exists(), "needs /proc/locks")
    def test_nothing_is_read_during_a_card_job(self):
        self.run_folder("a")
        self.index().refresh()
        self.run_folder("b")
        end = self.lease()
        index = self.index()
        with Reads(self.home / "output/artpipe") as reads:
            work = threading.Thread(target=index.refresh)
            work.start()
            self.until(lambda: index.ready and index.state()["waiting"])
            time.sleep(.3)
            self.assertEqual(reads.paths, [])
            self.assertEqual(self.shown(index), {("a", "icon", 64)})  # the saved list is there
            end()
            work.join(10)
        self.assertEqual(self.shown(index), {(n, "icon", 64) for n in "ab"})

    def test_review_bundles_are_kept_and_found(self):
        self.run_folder("a")
        self.index().refresh()
        bundle = self.home / "output/review/x"
        bundle.mkdir(parents=True)
        (bundle / "review.json").write_text(json.dumps(dict(manifest="output/artpipe/a/manifest.json", assets=[dict(id="one", reviewed=True, defects="thin rim")])))
        for _ in range(2):
            index = self.index()
            index.refresh()
            self.assertEqual(index.detail(index.recs[0].id)["review"]["defects"], ["thin rim"])

    def test_rests_between_reads(self):
        with patch.object(gentle.Gentle, "REST", 4):
            pace = gentle.Gentle(self.home)
            pace()
            time.sleep(.05)
            began = time.monotonic()
            pace()
            self.assertGreater(time.monotonic() - began, .15)


class SampleTests(Base):
    def report(self, name, findings=()):
        rows = [dict(id=f"{k}-1", kind=k, index=0, number=1, category="3d", status="done", findings=list(findings), made={}, outputs=["out/m.glb"],
                     prepared=[], steps=[], inputs={}, seed=1, awkward=None) for k in ("mesh", "lathe")]
        samples.write(self.home / "output/samples" / name / "report.json", dict(
            report=name, seed=1, missing={}, command="", kinds={r["kind"]: dict(category="3d", look_for="") for r in rows}, samples=rows))

    def serve(self, **options):
        app = review_server.ReviewServer(self.home, **options)
        threading.Thread(target=app.serve_forever, args=(.01,), daemon=True).start()
        self.addCleanup(app.server_close)
        self.addCleanup(app.shutdown)
        return app

    def ask(self, app, path, method="GET", body=None):
        with closing(http.client.HTTPConnection(app.host, timeout=10)) as link:
            link.request(method, path, body, {"Origin": f"http://{app.host}", "Content-Type": "application/json"} if body else {})
            answer = link.getresponse()
            return answer.status, answer.read(), answer.getheader("Location")

    def test_a_report_opens_without_the_others(self):
        self.report("r1", ["broken"])
        self.report("r2")
        (self.home / "output/samples/started").mkdir()
        app = self.serve()
        self.ask(app, "/samples/data")
        self.until(lambda: set(app.past.known) == {"r1", "r2"} and not app.past.busy.locked())
        end = self.lease()
        app = self.serve()  # a restart during a card job
        with Reads(self.home / "output") as reads:
            page = json.loads(self.ask(app, "/samples/data?report=r2")[1])
            time.sleep(.2)
        self.assertEqual({p.split("/")[1] for p in reads.paths if p.startswith("samples/")} - {"r2", "marks.jsonl", "started"}, set())
        self.assertFalse([p for p in reads.paths if p.endswith(".webp")])
        self.assertEqual((page["reports"], page["pending"], page["only"]), (["r2", "r1"], False, False))
        self.assertEqual(page["kinds"]["mesh"]["before"], dict(report="r1", state="finding"))
        end()

    def test_missing_earlier_reports_are_read_later(self):
        self.report("r1", ["broken"])
        self.report("r2")
        end = self.lease()
        app = self.serve()
        page = json.loads(self.ask(app, "/samples/data")[1])
        self.assertEqual((page["report"], page["pending"], page["kinds"]["mesh"]["before"]), ("r2", True, None))
        end()
        self.until(lambda: not json.loads(self.ask(app, "/samples/data")[1])["pending"])
        self.assertEqual(json.loads(self.ask(app, "/samples/data")[1])["kinds"]["mesh"]["before"]["state"], "finding")

    def test_samples_only_serves_nothing_else(self):
        self.report("r1")
        self.run_folder("a")
        app = self.serve(samples_only=True, tags=True)
        self.assertEqual((app.feed, app.latest, app.tagger, app.shelf), (None,) * 4)
        self.assertEqual(self.ask(app, "/")[::2], (303, "/samples"))
        for path in ("/samples", "/samples.js", "/samples.css", "/orbit.js", "/samples/data"):
            self.assertEqual(self.ask(app, path)[0], 200, path)
        self.assertTrue(json.loads(self.ask(app, "/samples/data")[1])["only"])
        self.assertEqual(self.ask(app, "/samples/file/r1/../report.json")[0], 404)
        for path in ("/feed", "/feed/state", "/latest", "/state", "/showcase", "/index", "/label", "/label/sets", "/media/x", "/thumb/x"):
            self.assertEqual(self.ask(app, path)[0], 404, path)
        for path in ("/refresh", "/feedback", "/label/answer"):
            self.assertEqual(self.ask(app, path, "POST", "{}")[0], 404, path)
        self.assertEqual(self.ask(app, "/samples/mark", "POST", json.dumps(dict(report="r1", sample="mesh-1", mark="good")))[0], 200)

    def test_samples_only_starts_no_background_work(self):
        with patch.object(review_server, "ReviewServer") as made, patch.object(review_server.threading, "Thread") as thread:
            made.return_value.__enter__.return_value.lan = False
            made.return_value.__enter__.return_value.tagger = None
            review_server.serve(self.home, 0, samples_only=True)
        thread.assert_not_called()

    def test_saved_showcase_is_shown_during_a_card_job(self):
        folder = self.home / "output/showcase/icon"
        folder.mkdir(parents=True)
        (folder / "showcase.json").write_text(json.dumps(dict(kind="icon", title="Icons", summary="Small pictures.", examples=[])))
        app = self.serve()
        app.update_showcase()
        self.assertTrue((self.home / review_server.SHOWCASE).is_file())
        again = self.serve()
        self.assertTrue(again.shelf.load(self.home / review_server.SHOWCASE))
        self.assertEqual(json.loads(json.dumps(again.shelf.entries)), json.loads(json.dumps(app.shelf.entries)))
        self.assertFalse(again.shelf.update())


if __name__ == "__main__":
    unittest.main()
