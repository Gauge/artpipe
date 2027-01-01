"""A lease ends with the caller it computes for, in the middle of a long computation too, and the waiting jobs hear who holds the card."""
import contextlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import broker  # noqa: E402
import broker_runner  # noqa: E402
import callers  # noqa: E402
import main  # noqa: E402,F401 - the command line reads the same positions
import warm_worker  # noqa: E402

TOOLS = str(ROOT / "tools/artpipe")
# Enter one blocking native call, so the computing thread never returns to Python on its own.
COMPUTE = """
import os, sys
from pathlib import Path
from unittest import mock
sys.path.insert(0, %r)
import broker_runner, host_info, residency
host_info._physical_ram_mib = lambda available=False: 64000
def compute():
    with mock.patch.object(residency, "observe", return_value=None), broker_runner.gpu({"model": "segment:fake", "transient": True}, 2, None):
        reader, writer = os.pipe()
        try:
            marked = Path(os.environ["ARTPIPE_HOME"]) / "native-ready"
            marked.with_suffix(".tmp").write_text(str(os.getpid()))
            marked.with_suffix(".tmp").replace(marked)
            os.read(reader, 1)
        finally:
            os.close(reader)
            os.close(writer)
""" % TOOLS
HELPER = COMPUTE + """
import warm_worker
def answer(said):
    os.environ.update(said["env"])
    compute()
sys.exit(warm_worker.serve(sys.argv[1], answer, short=lambda: False, crowded=lambda: False, wanted=lambda since: False))
"""
ASK_HELPER = """
import os, subprocess, sys
sys.path.insert(0, %r)
import warm_worker
warm_worker.usable = lambda env: True
warm_worker._own_scope = list
warm_worker._start = lambda where, env, *before: subprocess.Popen([sys.executable, "-c", sys.argv[1], where[1:]], env=env, start_new_session=True)
warm_worker.ask("segment", {}, dict(os.environ), "segment fake")
""" % TOOLS
ASK_WORKER = """
import os, sys
sys.path.insert(0, %r)
import worker_run
worker_run.run([sys.executable, "-c", sys.argv[1]], dict(os.environ), "segment fake")
""" % TOOLS
ASK_MIDDLE = ASK_WORKER.replace("sys.argv[1]]", repr(ASK_HELPER) + ", sys.argv[1]]")
WAYS = {"helper behind a worker": (ASK_MIDDLE, HELPER), "warm helper": (ASK_HELPER, HELPER), "own worker": (ASK_WORKER, COMPUTE + "compute()\n")}
SERVED = mock.Mock(PORT=0)

def setUpModule():
    """These queues are real: how much memory other programs leave free on this machine must not decide."""
    unittest.enterModuleContext(mock.patch("host_info._physical_ram_mib", return_value=64000))


def alive(pid):
    """Until its last thread has ended: the main thread can be a zombie while another still holds the lock of the card."""
    with contextlib.suppress(OSError):
        for task in Path(f"/proc/{pid}/task").iterdir():
            with contextlib.suppress(OSError):          # this thread ended meanwhile
                if (task / "stat").read_text().rsplit(")", 1)[1].split()[0] not in "ZX":
                    return True
    return False


@unittest.skipUnless(sys.platform.startswith("linux"), "reads /proc")
class CallerGone(unittest.TestCase):
    def begin(self, way, card):
        """(queue of its own, process that asked, the row of the lease that computes for it)"""
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        env = {k: v for k, v in os.environ.items() if not k.startswith("ARTPIPE_") and k != "CUDA_VISIBLE_DEVICES"}
        env.update(ARTPIPE_HOME=folder.name, ARTPIPE_GPU_DEVICE=card, OMP_NUM_THREADS="1")
        ask, compute = WAYS[way]
        for p in (mock.patch.dict(os.environ, {"ARTPIPE_GPU_DEVICE": card}), mock.patch("residency.observe", return_value=None)):
            p.start()
            self.addCleanup(p.stop)
        self.now = time.time()
        queue = broker.Broker(Path(folder.name), clock=lambda: self.now, server=SERVED)
        self.assertEqual(queue.path.parent, Path(folder.name) / ("data/artpipe" + ("/cuda-1" if card == "cuda:1" else "")))
        self.addCleanup(queue.close)
        asker = subprocess.Popen([sys.executable, "-c", ask, compute], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.addCleanup(asker.wait)
        self.addCleanup(asker.kill)
        marker = Path(folder.name) / "native-ready"
        until = time.monotonic() + 60
        while time.monotonic() < until and asker.poll() is None:
            with queue._db() as db:
                row = db.execute("SELECT * FROM jobs WHERE state IN ('leased','running')").fetchone()
            if row and marker.exists():
                holder = json.loads(row["process"])
                self.addCleanup(lambda: alive(holder["pid"]) and os.kill(holder["pid"], signal.SIGKILL))
                self.assertNotEqual(holder["pid"], asker.pid)
                self.assertEqual(int(marker.read_text()), holder["pid"])
                return queue, asker, row, holder["pid"]
            time.sleep(.02)
        self.fail("worker did not enter the native call under its lease")

    def gone(self, pid, seconds):
        until = time.monotonic() + seconds
        while alive(pid) and time.monotonic() < until:
            time.sleep(.1)
        return not alive(pid)

    def test_a_killed_caller_ends_the_computation_and_the_next_job_gets_the_card(self):
        for card in ("cuda:0", "cuda:1"):
            for way in WAYS:
                with self.subTest(card=card, way=way):
                    queue, asker, row, pid = self.begin(way, card)
                    asker.kill()
                    asker.wait()
                    self.assertTrue(self.gone(pid, 6), "the worker computes on for nobody")
                    key = queue.submit({"model": "next"})
                    lease = queue.claim("next", None, [])
                    self.assertEqual(lease and lease["id"], key)
                    self.assertEqual(queue.status(row["id"])["result"], {"error": "caller exited"})
                    queue.finish(lease, {"ok": True})

    def test_the_lock_of_a_worker_is_found_on_every_file_system(self):
        """Btrfs names another device in stat than in the lock table."""
        import fcntl

        base = ROOT / "data/artpipe/tmp"
        base.mkdir(parents=True, exist_ok=True)
        for place in (None, base):
            with self.subTest(place=place), tempfile.TemporaryDirectory(dir=place) as folder:
                path = Path(folder) / "render.lock"
                with path.open("w") as held:
                    self.assertFalse(broker._holds_flock(path, os.getpid()))
                    fcntl.flock(held, fcntl.LOCK_EX)
                    self.assertTrue(broker._holds_flock(path, os.getpid()))
                    self.assertFalse(broker._holds_flock(path, os.getppid()))

    def test_the_queue_ends_a_worker_that_cannot_end_itself(self):
        for card in ("cuda:0", "cuda:1"):
            with self.subTest(card=card):
                queue, asker, row, pid = self.begin("warm helper", card)
                os.kill(pid, signal.SIGSTOP)                         # its watcher stands still too
                key = queue.submit({"model": "next"})
                self.assertIsNone(queue.claim("next", None, []))
                asker.kill()
                asker.wait()
                self.assertIsNone(queue.claim("next", None, []))
                self.assertTrue(alive(pid))                          # it gets time to end in order
                self.now += broker.ORPHAN_SECONDS + 1                # expire the queue's grace period
                until, lease = time.monotonic() + 15, None
                while not lease and time.monotonic() < until:
                    time.sleep(.25)
                    lease = queue.claim("next", None, [])
                self.assertEqual(lease and lease["id"], key)
                queue.finish(lease, {"ok": True})

    def test_a_living_caller_keeps_its_idle_card_and_is_named(self):
        for card in ("cuda:0", "cuda:1"):
            with self.subTest(card=card):
                queue, asker, row, pid = self.begin("warm helper", card)
                key = queue.submit({"model": "next"})
                with queue._db(True) as db:
                    db.execute("UPDATE jobs SET claimed=claimed-600, usage=? WHERE id=?",
                               (json.dumps({"gpu_idle": {"sampled_seconds": 590, "utilization_at_most_pct": 5}}), row["id"]))
                queue._orphans = {row["id"]: 0}
                for delay in (0, 1, broker.ORPHAN_SECONDS + 1):
                    self.now += delay
                    self.assertIsNone(queue.claim("next", None, []))
                self.assertTrue(alive(pid))
                info = broker.positions(queue.home, [key])[key]
                self.assertEqual((info["holder"]["pid"], info["holder"]["callers"][-1]["pid"], info["holder"]["gpu_idle_seconds"]), (pid, asker.pid, 590))
                self.assertRegex(info["reason"], rf"segment:fake.*PID {pid}.*for PID {asker.pid} .*held the card for 6\d\d s.*at most 5%.*590 s")
                self.assertNotIn("far beyond", info["reason"])       # nobody knows yet how long such a job takes


class Reason(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        for p in (mock.patch.dict(os.environ, {"ARTPIPE_GPU_DEVICE": "cuda:0"}), mock.patch("residency.observe", return_value=None)):
            p.start()
            self.addCleanup(p.stop)
        self.now = time.time()
        self.queue = broker.Broker(Path(folder.name), clock=lambda: self.now, server=SERVED)
        self.addCleanup(self.queue.close)

    def held(self, idle, seconds, blocked=False):
        with contextlib.suppress(AttributeError):
            self.queue.finish(self.lease, {"ok": False})
        for _ in range(3):
            self.queue.submit({"model": "sam3"})
            lease = self.queue.claim("a", None, [])
            self.now += 20
            self.queue.finish(lease, {"ok": True})
        self.queue.submit({"model": "sam3"})
        self.lease = self.queue.claim("a", None, [])
        self.queue.heartbeat(self.lease, {"gpu_idle": idle and {"sampled_seconds": idle, "utilization_at_most_pct": 5}})
        key = self.queue.submit({"model": "next"})
        if blocked:
            with self.queue._db(True) as db:
                db.execute("UPDATE jobs SET state='blocked',usage=? WHERE id=?", (json.dumps(blocked), key))
        with mock.patch.object(broker.time, "time", return_value=self.now + seconds):
            return broker.positions(self.queue.home, [key])[key]

    def test_far_beyond_its_time_with_an_idle_card_is_said_and_only_then(self):
        info = self.held(590, 600)
        self.assertTrue(info["holder"]["overdue"])
        self.assertIn("far beyond the 25 s", info["reason"])
        for idle, seconds in ((None, 600), (590, 50)):
            info = self.held(idle, seconds)
            self.assertNotIn("overdue", info["holder"])
            self.assertNotIn("far beyond", info["reason"])
        self.assertIn("held the card for 50 s", info["reason"])

    def test_a_prompt_whose_client_left_is_named_as_such(self):
        key = self.held(590, 600)["id"]
        with self.queue._db(True) as db:
            db.execute("UPDATE jobs SET state='waiting', prompt_id='prompt' WHERE id=?", (self.lease["id"],))
        info = broker.positions(self.queue.home, [key])[key]
        self.assertRegex(info["reason"], rf"waiting for the ComfyUI prompt.*queue cancel {self.lease['id']}")
        self.assertNotIn("client has left", info["reason"])

    def test_waiting_without_a_prompt_does_not_claim_comfyui_is_running(self):
        key = self.held(590, 600)["id"]
        with self.queue._db(True) as db:
            db.execute("UPDATE jobs SET state='waiting' WHERE id=?", (self.lease["id"],))
        reason = broker.positions(self.queue.home, [key])[key]["reason"]
        self.assertNotIn("ComfyUI", reason)
        self.assertIn("waiting for the worker to finish", reason)

    def test_a_blocked_job_keeps_its_own_reason(self):
        info = self.held(590, 600, {"blocked_reason": "shared_ram", "reason": "needs RAM"})
        self.assertEqual(info["reason"], "needs RAM")
        self.assertTrue(info["holder"]["overdue"])
        self.assertIn("far beyond", self.held(590, 600, {"blocked_reason": "insufficient_available_vram"})["reason"])

    def test_the_queue_command_says_it_too(self):
        key = self.held(590, 600)["id"]
        with mock.patch.object(broker_runner, "Broker", return_value=self.queue), mock.patch.object(broker.time, "time", return_value=self.now + 600):
            self.assertIn("far beyond", broker_runner.command(mock.Mock(action="status", id=key), None)["reason"])
            self.assertIn("far beyond", broker_runner.command(mock.Mock(action="list", all=False), None)["held"])


class OrphanSafety(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        patches = (mock.patch.dict(os.environ, {"ARTPIPE_GPU_DEVICE": "cuda:0"}),
                   mock.patch("residency.observe", return_value=None))
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        self.queue = broker.Broker(Path(folder.name), server=SERVED)
        self.addCleanup(self.queue.close)

    @unittest.skipUnless(sys.platform.startswith("linux"), "requires kernel flock ownership")
    def test_stale_lease_cannot_end_a_process_that_no_longer_holds_render_lock(self):
        self.queue.submit({"model": "fake", "transient": True, "callers": [dict(callers.process(), pid=2**24)]})
        lease = self.queue.claim("test", None, [])
        self.queue.close()
        with mock.patch("broker._stop_orphan") as stop, mock.patch("broker.ORPHAN_SECONDS", 0):
            self.queue._end_orphans()
        stop.assert_not_called()

    @unittest.skipUnless(sys.platform.startswith("linux"), "requires kernel flock ownership")
    def test_finishing_a_lease_during_orphan_detection_prevents_termination(self):
        me = callers.process()
        dead = dict(me, pid=2**24)
        self.queue.submit({"model": "fake", "transient": True, "callers": [dead]})
        lease = self.queue.claim("test", None, [])
        observed = False

        def exited(identity):
            nonlocal observed
            if not observed:
                observed = True
                self.queue.finish(lease, {"ok": True})
            return True

        with mock.patch("broker._stop_orphan") as stop, mock.patch("broker.ORPHAN_SECONDS", 0), \
             mock.patch("callers.exited", side_effect=exited):
            self.queue._end_orphans()
        self.assertTrue(observed)
        stop.assert_not_called()

    def test_unverifiable_caller_is_never_marked_exited(self):
        for record in ({}, {"pid": -1}, {"pid": 0}, {"host": broker.owner()["host"], "pid": 2**24}):
            with self.subTest(record=record):
                self.assertFalse(callers.exited(record))


class Watch(unittest.TestCase):
    @unittest.skipUnless(sys.platform == "linux", "warm workers use Linux abstract Unix sockets")
    def test_a_lost_connection_ends_the_helper_and_an_answer_does_not(self):
        import threading

        left, go, listening, entered = (threading.Event() for _ in range(4))
        name = f"lease-caller-{os.getpid()}-{time.monotonic_ns()}"

        def answer(said):
            entered.set()
            go.wait()
            return {}

        clock = mock.Mock(wraps=time)
        now, finishing = [1000.0], threading.Event()

        def monotonic():
            if threading.current_thread() is helper:
                listening.set()
            if finishing.is_set():
                now[0] += 1
            return now[0]

        clock.monotonic.side_effect = monotonic
        helper = threading.Thread(daemon=True, target=lambda: warm_worker.serve(
            name, answer, idle=.5, short=lambda: False, crowded=lambda: False,
            wanted=lambda since: False, leave=left.set))
        with mock.patch.object(warm_worker, "time", clock):
            helper.start()
            try:
                self.assertTrue(listening.wait(5))
                for cancelled in (False, True):
                    entered.clear()
                    go.clear()
                    with warm_worker._connect("\0" + name) as s:
                        s.settimeout(10)
                        with s.makefile("rw") as line:
                            line.readline()
                            line.write(json.dumps({"kind": "segment", "job": {}, "env": {}, "priority": 1}) + "\n")
                            line.flush()
                            self.assertTrue(entered.wait(5))
                            self.assertFalse(left.is_set())
                            if not cancelled:
                                go.set()
                                self.assertEqual(json.loads(line.readline()), {"answer": {}})
                self.assertTrue(left.wait(5))
            finally:
                finishing.set()
                go.set()
                helper.join(10)

    def test_the_whole_chain_is_handed_on_and_a_detached_run_starts_without_it(self):
        me, outer = broker.owner(), dict(broker.owner(os.getppid()), command="art run")
        with mock.patch.dict(os.environ, {callers.ENV: json.dumps([outer])}):
            handed = json.loads(callers.environment({"A": "1"})[callers.ENV])
            self.assertEqual([c["pid"] for c in handed], [outer["pid"], me["pid"]])
            self.assertFalse(callers.gone())
            self.assertNotIn(callers.ENV, callers.detached(os.environ))
        for wrong in ("", "{", "3", '["x"]', '[{"pid":"1"}]'):
            with mock.patch.dict(os.environ, {callers.ENV: wrong}):
                self.assertEqual((callers.chain(), callers.gone()), ([], False))

    def test_a_process_of_another_namespace_is_never_taken_for_gone(self):
        dead = dict(broker.owner(), pid=2**22 + 5, space="pid:[1]")
        with mock.patch.dict(os.environ, {callers.ENV: json.dumps([dead])}):
            self.assertFalse(callers.gone())
            self.assertFalse(callers.exited({k: v for k, v in dead.items() if k != "space"}))
            self.assertTrue(callers.exited(dict(dead, space=callers.process().get("space"))))


if __name__ == "__main__":
    unittest.main()
