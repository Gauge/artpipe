"""A voice or music worker may unload the shared ComfyUI only when it is ours, idle, and the GPU lock is this job's."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import comfy_server
import render_lock

def setUpModule():
    """These queues are real: how much memory other programs leave free on this machine must not decide."""
    unittest.enterModuleContext(mock.patch("host_info._physical_ram_mib", return_value=64000))


class MakeRoomTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.lock = self.root / "data/artpipe/render.lock"
        self.queue = {"queue_running": [], "queue_pending": []}
        self.posts = []
        self.free = 1000
        for name, value in (("ROOT", self.root), ("GUARD", self.root / "comfyui.guard"), ("LOCAL", True),
                            ("_record", lambda: {"pid": 1}), ("_process", lambda record: record), ("api", self.api)):
            patch = mock.patch.object(comfy_server, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def api(self, path, body=None, **_):
        if path == "/queue":
            return self.queue
        self.assertIsNotNone(render_lock.holder(comfy_server.GUARD), "no prompt may be sent meanwhile")
        self.posts.append(path)
        self.free = 9000
        return {}

    def room(self, need=8000):
        return comfy_server.make_room(lambda: self.free, need, sleep=lambda _: None)

    def test_idle_managed_server_is_unloaded_under_our_lock(self):
        with render_lock.file_lock(self.lock):
            self.assertEqual(self.room(), 9000)
        self.assertEqual(self.posts, ["/free"])

    def test_enough_memory_asks_nothing(self):
        with render_lock.file_lock(self.lock):
            self.assertEqual(self.room(need=500), 1000)
        self.assertEqual(self.posts, [])

    def test_running_or_waiting_work_is_left_alone(self):
        for key in self.queue:
            with self.subTest(key), mock.patch.dict(self.queue, {key: [["job"]]}), render_lock.file_lock(self.lock):
                self.assertEqual(self.room(), 1000)
        self.assertEqual(self.posts, [])

    def test_a_server_artpipe_did_not_start_is_left_alone(self):
        for name, value in (("LOCAL", False), ("_process", lambda record: None)):
            with self.subTest(name), mock.patch.object(comfy_server, name, value), render_lock.file_lock(self.lock):
                self.assertEqual(self.room(), 1000)
        self.assertEqual(self.posts, [])

    def test_without_the_gpu_lock_or_with_a_shared_one_nothing_happens(self):
        self.assertEqual(self.room(), 1000)
        if os.name != "nt":
            with render_lock.file_lock(self.lock, shared=True):
                self.assertEqual(self.room(), 1000)
        self.assertEqual(self.posts, [])

    def test_lock_of_another_job_and_of_a_parent(self):
        """A child process holds it: refused. The other way round, a child of the holder may ask."""
        code = ("import sys; sys.path.insert(0, sys.argv[1]); import render_lock; from pathlib import Path\n"
                "with render_lock.file_lock(Path(sys.argv[2])):\n print('held', flush=True); sys.stdin.read()")
        with subprocess.Popen([sys.executable, "-B", "-c", code, str(ROOT / "tools/artpipe"), str(self.lock)],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as other:
            self.assertEqual(other.stdout.readline(), "held\n")
            self.assertEqual(self.room(), 1000)
            other.stdin.close()
        ask = ("import sys; sys.path.insert(0, sys.argv[1]); import comfy_server; from pathlib import Path\n"
               "comfy_server.ROOT = Path(sys.argv[2]); print(comfy_server._own_gpu())")
        with render_lock.file_lock(self.lock):
            told = subprocess.run([sys.executable, "-B", "-c", ask, str(ROOT / "tools/artpipe"), str(self.root)],
                                  capture_output=True, text=True, check=True)
        self.assertEqual((self.posts, told.stdout), ([], "True\n"))

    def test_unreadable_owner_record_falls_back_to_the_queue(self):
        """After a power cut the record gave an input/output error for days. The lease in the queue answers instead."""
        from contextlib import closing
        import sqlite3
        import broker
        import broker_runner
        self.lock.parent.mkdir(parents=True)
        self.lock.with_suffix(".lock.owner.json").mkdir()                     # can be neither read nor replaced
        job = {"model": "x", "transient": True, "resources": {"vram_mib": 10}}

        def change(sql, *values):
            with closing(sqlite3.connect(self.lock.with_name("broker.sqlite3"))) as db, db:
                db.execute(sql, values)
        with broker_runner.gpu(job, 0, None, home=self.root):
            self.assertEqual(render_lock.holder(self.lock)["pid"], os.getpid())
            self.assertEqual(self.room(), 9000)
            self.free = 1000
            process = json.dumps({"host": render_lock.socket.gethostname(), "pid": 2**22 + 1})
            for name, sql, values in (("shared", "UPDATE jobs SET usage='{\"shared_gpu\":true}'", ()),
                                      ("expired", "UPDATE jobs SET usage='{}',deadline=1", ()),
                                      ("another job", "UPDATE jobs SET deadline=9e9,process=?", (process,))):
                with self.subTest(name):
                    change(sql, *values)
                    self.assertEqual(self.room(), 1000)
            change("UPDATE jobs SET deadline=9e9,process=?", json.dumps(broker.owner()))
            self.assertEqual(render_lock.holder(self.lock)["pid"], os.getpid())
            columns = "job,state,deadline,process,claimed,usage"
            for name, state, deadline, usage in (("second lease", "running", 9e9, "{}"),
                                                 ("expired beside ours", "running", 1, "{}"),
                                                 ("shared and expired beside ours", "leased", 1, '{"shared_gpu":true}'),
                                                 ("prompt still waited for", "waiting", None, "{}")):
                with self.subTest(name):
                    change(f"INSERT INTO jobs(id,{columns}) SELECT 'other',job,?,?,?,claimed,? FROM jobs",
                           state, deadline, process, usage)
                    self.assertEqual(self.room(), 1000)
                    change("DELETE FROM jobs WHERE id='other'")
            if sys.platform.startswith("linux"):
                with self.subTest("our PID, but an earlier process"):
                    change("UPDATE jobs SET process=?", json.dumps(dict(broker.owner(), birth="1")))
                    self.assertEqual(self.room(), 1000)
            change("UPDATE jobs SET process=?", json.dumps(broker.owner()))      # the lease ends in order
        self.assertEqual(self.posts, ["/free"])

    def test_a_stopped_or_broken_server_does_not_stop_the_job(self):
        for problem in (ConnectionRefusedError("down"), json.JSONDecodeError("bad", "", 0)):
            with self.subTest(problem), mock.patch.object(comfy_server, "api", side_effect=problem), \
                    render_lock.file_lock(self.lock), mock.patch("sys.stderr"):
                self.assertEqual(self.room(), 1000)


if __name__ == "__main__":
    unittest.main()
