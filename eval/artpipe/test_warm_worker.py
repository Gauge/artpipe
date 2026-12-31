"""The helper that stays: one per card, the urgent question first, gone after a quiet time, and never in the way when there is none."""
import json
import os
from pathlib import Path
import sys
import threading
import time
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import warm_worker  # noqa: E402

ENV = {"ARTPIPE_HOME": "/nowhere", "ARTPIPE_GPU_DEVICE": "cuda:0"}


class Clock:
    """Controlled clock for module-level `time` imports so tests never race wall time under heavy load."""

    def __init__(self, start=1000.0, *, sleep=time.sleep):
        self._lock = threading.Lock()
        self._now = float(start)
        self._sleep = sleep
        self._watchers = []

    @property
    def now(self):
        with self._lock:
            return self._now

    def advance(self, seconds):
        with self._lock:
            self._now += seconds
            return self._now

    def seen(self, at_least, thread=None, *, other_than=None):
        ev = threading.Event()
        with self._lock:
            self._watchers.append((at_least, thread, other_than, ev))
        return ev

    def monotonic(self):
        with self._lock:
            val = self._now
            cur = threading.current_thread()
            keep = []
            for target, thread, other_than, ev in self._watchers:
                if val >= target and (thread is None or cur is thread) and (other_than is None or cur is not other_than):
                    ev.set()
                else:
                    keep.append((target, thread, other_than, ev))
            self._watchers = keep
            return val

    def time(self):
        return self.monotonic()

    def sleep(self, seconds):
        self._sleep(seconds)


@unittest.skipUnless(sys.platform.startswith("linux"), "the names of the helper are a thing of Linux")
class Warm(unittest.TestCase):
    def setUp(self):
        self.env = ENV | {"ARTPIPE_EXTRA_MODELS": f"{os.getpid()}-{self.id()}"}
        self.done, self.go = [], threading.Event()
        self.go.set()
        self.helpers, self.gave, self.threads = [], [], []
        self.clock = Clock()
        for p in (mock.patch.object(warm_worker, "time", self.clock),
                  mock.patch.object(warm_worker, "usable", return_value=True), mock.patch("step_measure.environment", lambda env: env),
                  mock.patch.object(warm_worker, "_start", self.start), mock.patch.object(warm_worker, "_own_scope", return_value=[])):
            p.start()
            self.addCleanup(p.stop)
        self.addCleanup(self._stop_helpers)

    def _stop_helpers(self):
        self.go.set()
        for _ in range(3):
            alive = [one for one in self.threads if one.is_alive()]
            if not alive:
                break
            self.clock.advance(10000)
            for one in alive:
                one.join(2)

    def wait_exit(self, thread, step=1.0):
        deadline = time.monotonic() + 20
        while thread.is_alive() and time.monotonic() < deadline:
            self.clock.advance(step)
            thread.join(1.5)
        self.assertFalse(thread.is_alive(), "helper did not exit")

    def start(self, where, env, **how):
        one = threading.Thread(target=lambda: self.helpers.append(warm_worker.serve(where[1:], self.answer, **{"idle": .6, "short": lambda: False, "crowded": lambda: False, "wanted": lambda since: False,
                                                                                                          "give_back": self.gave.append} | how)), daemon=True)
        ready = self.clock.seen(self.clock.now, one)
        self.threads.append(one)
        one.start()
        deadline = time.monotonic() + 20
        while not ready.is_set() and one.is_alive() and time.monotonic() < deadline:
            ready.wait(0.05)
        return mock.Mock(**{"poll.return_value": None})

    def answer(self, said):
        self.go.wait(20)
        self.done.append(said["job"]["n"])
        if said["job"].get("bad"):
            raise ValueError("no such word")
        if said["job"].get("timeout"):
            warm_worker.report_timeout.get()("segment sam3 exceeded its time limit")
        return {"n": said["job"]["n"], "card": said["env"]["ARTPIPE_GPU_DEVICE"], "kind": said["kind"]}

    def ask(self, n, **more):
        return warm_worker.ask("segment", {"n": n, **more}, self.env, "segment sam3")

    def test_parked_helper_exits_on_ram_wait_without_waiting_for_idle_expiration(self):
        where = warm_worker.address(self.env, "segment")
        with (mock.patch.dict(os.environ, ARTPIPE_HOME=self.env["ARTPIPE_HOME"]),
              mock.patch.object(warm_worker, "RAM_IDLE_GRACE_SECONDS", 0),
              mock.patch("broker.waiting_for_ram", return_value=True)):
            self.start(where, self.env, idle=60)
            warm_worker._connect(where, 20).close()
            self.assertEqual(self.ask(1)["n"], 1)
            self.threads[0].join(20)
            self.assertEqual(self.helpers, [0])

    def test_busy_knocker_cannot_pin_loaded_helper_when_broker_waits_for_ram(self):
        import socket
        from broker_runner import WorkerNotAdmitted

        where = warm_worker.address(self.env, "segment")
        exited = threading.Event()
        ram_needed = [True]
        answer = self.answer
        result = []

        def start_watching(addr, env, **how):
            first = not self.threads
            def run_helper():
                code = warm_worker.serve(addr[1:], self.answer, **{"idle": 60, "short": lambda: False, "crowded": lambda: False,
                                                                   "wanted": lambda since: False, "give_back": self.gave.append} | how)
                self.helpers.append(code)
                if first:
                    ram_needed[0] = False
                    exited.set()
            one = threading.Thread(target=run_helper, daemon=True)
            self.threads.append(one)
            one.start()
            return mock.Mock(**{"poll.return_value": None})

        knocks = [0]

        def admit(said):
            if said["job"]["n"] == 1 and ram_needed[0]:
                knocks[0] += 1
                if knocks[0] == 1:
                    self.clock.advance(1.0)                            # past grace time while P keeps knocking every 0.5 s
                raise WorkerNotAdmitted()
            return answer(said)

        with (mock.patch.dict(os.environ, ARTPIPE_HOME=self.env["ARTPIPE_HOME"]),
              mock.patch.object(warm_worker, "RAM_IDLE_GRACE_SECONDS", 0.8),
              mock.patch.object(warm_worker, "_start", start_watching),
              mock.patch.object(self, "answer", admit),
              mock.patch("broker.waiting_for_ram", side_effect=lambda home: ram_needed[0])):
            self.assertEqual(self.ask(0)["n"], 0)                      # helper 1 now holds a loaded model
            knocker = threading.Thread(target=lambda: result.append(self.ask(1, ticket="behind-x")), daemon=True)
            knocker.start()
            try:
                left_in_time = exited.wait(10.0)
            finally:
                ram_needed[0] = False
                knocker.join(10)
            self.assertTrue(left_in_time, "loaded helper stayed pinned while P knocked every 0.5 s")
            self.assertEqual(self.helpers[0], 0)
            self.assertGreaterEqual(len(self.threads), 2)
            self.assertEqual(result[0]["n"], 1)

        # Repeated 'again' replies (as from repeated memory exits) must not exhaust the closing-door retry limit.
        where_again = warm_worker.address(self.env, "cutout")
        again_left = [4]
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(where_again)
        srv.listen(8)

        def send_agains():
            own = warm_worker.version()
            while again_left[0] > 0:
                peer, _ = srv.accept()
                again_left[0] -= 1
                with peer, peer.makefile("rw", encoding="utf-8") as line:
                    line.write(json.dumps({"version": own}) + "\n")
                    line.flush()
                    line.readline()
                    line.write(json.dumps({"again": True}) + "\n")
                    line.flush()
            srv.close()

        t_again = threading.Thread(target=send_agains, daemon=True)
        t_again.start()
        try:
            got = warm_worker.ask("cutout", {"n": 9}, self.env, "cutout model")
        finally:
            t_again.join(5)
            srv.close()
        self.assertEqual(got["n"], 9)

        # A silent closing door without a word must still stop after its bounded tries so a caller never hangs.
        where_slam = warm_worker.address(self.env | {"ARTPIPE_GPU_DEVICE": "cuda:1"}, "cutout")
        slams = [0]
        stop_slam = threading.Event()
        bad_srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        bad_srv.bind(where_slam)
        bad_srv.listen(8)
        bad_srv.settimeout(0.2)

        def keep_slamming():
            while not stop_slam.is_set():
                try:
                    peer, _ = bad_srv.accept()
                except OSError:
                    continue
                slams[0] += 1
                peer.close()

        t_slam = threading.Thread(target=keep_slamming, daemon=True)
        t_slam.start()
        try:
            got_none = warm_worker.ask("cutout", {"n": 10}, self.env | {"ARTPIPE_GPU_DEVICE": "cuda:1"}, "cutout model")
        finally:
            stop_slam.set()
            bad_srv.close()
            t_slam.join(5)
        self.assertIsNone(got_none)
        self.assertEqual(slams[0], 4)

    def test_one_helper_answers_all_and_leaves_when_it_is_quiet(self):
        where = warm_worker.address(self.env, "segment")
        with mock.patch.object(warm_worker, "_start", side_effect=self.start) as started:
            for n in range(3):
                self.assertEqual(self.ask(n), {"n": n, "card": "cuda:0", "kind": "segment"})
            self.assertEqual(started.call_count, 1)
        self.assertEqual(warm_worker.serve(where[1:], self.answer), 0)      # a second one for this card goes at once
        self.wait_exit(self.threads[0], step=1.0)
        self.assertEqual(self.helpers, [0])
        self.assertIsNone(warm_worker._connect(where))
        self.assertNotEqual(where, warm_worker.address(self.env | {"ARTPIPE_GPU_DEVICE": "cuda:1"}, "segment"))
        self.assertNotEqual(where, warm_worker.address(self.env, "cutout"))

    def test_the_more_urgent_question_goes_first(self):
        self.go.clear()
        first_in = threading.Event()
        answer = self.answer

        def track(said):
            if said["job"]["n"] == 0:
                first_in.set()
            return answer(said)

        met, connect = [], warm_worker._connect

        def meet(*how):
            if (s := connect(*how)) is not None:
                met.append(s)
            return s

        asked = [threading.Thread(target=self.ask, args=(n,), kwargs={"priority": p}) for n, p in ((0, 1), (1, 1), (2, 3), (3, 2))]
        with mock.patch.object(self, "answer", track):
            asked[0].start()
            self.assertTrue(first_in.wait(20))
            with mock.patch.object(warm_worker, "_connect", meet):
                for t in asked[1:]:
                    t.start()
                until = time.monotonic() + 20
                while len(met) < 3 and time.monotonic() < until:
                    time.sleep(.02)
            self.go.set()
            for t in asked:
                t.join(20)
        self.assertEqual(self.done, [0, 2, 3, 1])

    def test_a_fault_is_told_and_the_next_one_gets_a_fresh_helper(self):
        with self.assertRaisesRegex(RuntimeError, "segment sam3 worker exited 1: ValueError: no such word"):
            self.ask(1, bad=True)
        self.assertEqual(self.ask(2)["n"], 2)
        self.threads[0].join(20)
        self.assertEqual(self.helpers[0], 1)

    def test_a_caller_at_a_closing_door_asks_the_next_helper(self):
        import socket

        # 1. A caller already accepted into the helper's queue when an earlier job faults retries on a fresh helper.
        self.go.clear()
        first_in = threading.Event()
        answer = self.answer
        results = {}

        def track(said):
            if said["job"]["n"] == 0:
                first_in.set()
            return answer(said)

        met, connect = [], warm_worker._connect

        def meet(*how):
            if (s := connect(*how)) is not None:
                met.append(s)
            return s

        t0 = threading.Thread(target=lambda: results.__setitem__(0, self.ask(0, priority=1)))
        t1 = threading.Thread(target=lambda: results.__setitem__(1, self.assertRaisesRegex(RuntimeError, "no such word", self.ask, 1, bad=True, priority=3)))
        t2 = threading.Thread(target=lambda: results.__setitem__(2, self.ask(2, priority=1)))
        with mock.patch.object(self, "answer", track):
            t0.start()
            self.assertTrue(first_in.wait(20))
            with mock.patch.object(warm_worker, "_connect", meet):
                t1.start()
                t2.start()
                until = time.monotonic() + 20
                while len(met) < 2 and time.monotonic() < until:
                    time.sleep(.02)
            self.go.set()
            for t in (t0, t1, t2):
                t.join(20)
        self.assertEqual(results[0]["n"], 0)
        self.assertEqual(results[2]["n"], 2)

        # 2. A door that closes without greeting (as when an idle or faulting helper exits right as we connect) retries once cleanly.
        where = warm_worker.address(self.env, "cutout")
        dying = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        dying.bind(where)
        dying.listen(4)

        def slam():
            peer, _ = dying.accept()
            dying.close()
            peer.close()

        slammer = threading.Thread(target=slam, daemon=True)
        slammer.start()
        try:
            got = warm_worker.ask("cutout", {"n": 3}, self.env, "cutout model")
        finally:
            slammer.join(5)
            dying.close()
        self.assertEqual(got["n"], 3)

    def test_a_cancel_keeps_its_type(self):
        from broker_runner import Cancelled

        with mock.patch.object(self, "answer", mock.Mock(side_effect=Cancelled("GPU job cancelled"))), self.assertRaisesRegex(Cancelled, "^GPU job cancelled$"):
            self.ask(1)

    def test_a_deadline_reply_is_not_retried_as_a_disconnection(self):
        with self.assertRaisesRegex(TimeoutError, "segment sam3 exceeded its time limit"):
            self.ask(1, timeout=True)
        self.assertEqual(self.done, [1])

    def test_a_stalled_helper_hands_back_once_to_a_fresh_process_with_a_log_line(self):
        import io
        from contextlib import redirect_stderr

        def stalled_answer(said):
            self.done.append(said["job"]["n"])
            warm_worker.report_stall.get()("segment sam3 made no progress and left the GPU idle for 180 s")
            return {"n": said["job"]["n"]}

        err = io.StringIO()
        with mock.patch.object(self, "answer", stalled_answer), redirect_stderr(err):
            res = self.ask(1)
        self.assertIsNone(res)
        self.assertEqual(self.done, [1])
        self.assertIn("left the GPU idle", err.getvalue())
        self.assertIn("fresh process", err.getvalue())

    def test_stall_watchdog_keeps_slow_working_helper_and_stops_idle_hung_one(self):
        import worker_run

        clock = Clock()
        exited = []
        reported = []
        token = worker_run.report_stall.set(reported.append)
        try:
            with mock.patch.object(worker_run, "time", clock):
                # 1. Slow helper actively using the GPU (no progress beats, GPU busy): must NOT be ended.
                deferred = threading.Event()
                started_at = clock.now

                def busy_past_deadline():
                    if clock.now - started_at >= 1.0:
                        deferred.set()
                    return True

                with worker_run.deadline(1.0, "segment sam3", active=busy_past_deadline, check_interval=0.01,
                                         exit_fn=exited.append), worker_run.gpu_work():
                    clock.advance(1.5)                                 # past 1x deadline, below 2x hard cap
                    self.assertTrue(deferred.wait(10))
                self.assertEqual(exited, [])
                self.assertEqual(reported, [])

                # 2. Helper making progress beats (GPU idle): must NOT be ended.
                main = threading.current_thread()
                with worker_run.deadline(1.0, "segment sam3", active=lambda: False, check_interval=0.01, exit_fn=exited.append):
                    for _ in range(5):
                        clock.advance(0.6)                             # each step < 1.0, total 3.0 > 1.0
                        self.assertTrue(clock.seen(clock.now, other_than=main).wait(10))
                        worker_run.progress.get()()
                self.assertEqual(exited, [])
                self.assertEqual(reported, [])

                # 3. Hung helper (no progress AND GPU idle): MUST report stall and exit.
                fired = threading.Event()

                def note_exit(code):
                    exited.append(code)
                    fired.set()

                with worker_run.deadline(1.0, "segment sam3", active=lambda: False, check_interval=0.01,
                                         exit_fn=note_exit), worker_run.gpu_work():
                    clock.advance(1.1)
                    self.assertTrue(fired.wait(10))
                self.assertEqual(exited, [worker_run.TIMEOUT_EXIT])
                self.assertEqual(len(reported), 1)
                self.assertIn("left the GPU idle", reported[0])
                # CPU work, loading and output-writing do not trigger a handback.
                fired.clear()
                with worker_run.deadline(1.0, "writing", active=lambda: False, check_interval=0.01, exit_fn=note_exit):
                    clock.advance(1.1)
                    self.assertTrue(fired.wait(10))
                self.assertEqual(len(exited), 2)
                self.assertEqual(len(reported), 1)
                # Another lease may keep the card busy. That cannot extend the timeout indefinitely.
                fired.clear()
                with worker_run.deadline(1.0, "busy card", active=lambda: True, check_interval=0.01,
                                         exit_fn=note_exit), worker_run.gpu_work():
                    clock.advance(2.1)
                    self.assertTrue(fired.wait(10))
                self.assertEqual(len(exited), 3)
                self.assertEqual(len(reported), 1)
        finally:
            worker_run.report_stall.reset(token)

    def test_another_version_is_left_alone(self):
        previous = warm_worker.address(self.env, "segment")
        self.start(previous, self.env)
        warm_worker._connect(previous, 20).close()
        real = warm_worker.version()
        with mock.patch.object(warm_worker, "version", return_value="old" + real):
            self.assertNotEqual(warm_worker.address(self.env, "segment"), previous)
            self.assertEqual(self.ask(1)["n"], 1)
        self.assertEqual(self.ask(2)["n"], 2)

    def test_busy_request_steps_aside_for_the_next_one(self):
        from broker_runner import WorkerNotAdmitted

        ready, busy = threading.Event(), threading.Event()
        result = []
        answer = self.answer

        def admit(said):
            if said["job"]["n"] == 1 and not ready.is_set():
                busy.set()
                raise WorkerNotAdmitted()
            return answer(said)

        with mock.patch.object(self, "answer", admit):
            waiting = threading.Thread(target=lambda: result.append(self.ask(1, ticket="first")), daemon=True)
            waiting.start()
            try:
                self.assertTrue(busy.wait(20))
                self.assertEqual(self.ask(2, ticket="next")["n"], 2)
            finally:
                ready.set()
                waiting.join(20)
        self.assertEqual(self.done, [2, 1])
        self.assertEqual(result[0]["n"], 1)

    def test_a_new_helper_hears_its_first_question_even_when_others_need_the_card(self):
        where = warm_worker.address(self.env, "segment")
        self.start(where, self.env, short=lambda: True, wanted=lambda since: True)
        self.clock.advance(warm_worker.FIRST_SECONDS / 2)
        saw = self.clock.seen(self.clock.now, self.threads[0])
        self.assertTrue(saw.wait(10))
        with mock.patch.object(warm_worker, "_start", side_effect=AssertionError("a second helper")):
            self.assertEqual(self.ask(1)["n"], 1)

    def test_a_short_memory_sends_an_idle_helper_home(self):
        where = warm_worker.address(self.env, "segment")
        self.start(where, self.env, idle=600, short=lambda: True)
        self.clock.advance(warm_worker.FIRST_SECONDS + 0.1)
        self.threads[0].join(20)
        self.assertEqual(self.helpers, [0])

    def test_a_crowded_card_sends_it_home_earlier_but_not_at_once(self):
        seg = warm_worker.address(self.env, "segment")
        crowded_checks = [0]

        def crowded_true():
            crowded_checks[0] += 1
            return True

        self.start(seg, self.env, idle=600, least=10, crowded=crowded_true)
        self.clock.advance(warm_worker.FIRST_SECONDS + 1)              # past FIRST_SECONDS, before least=10
        saw = self.clock.seen(self.clock.now, self.threads[0])
        self.assertTrue(saw.wait(10))
        self.assertEqual((self.helpers, crowded_checks[0]), ([], 0))   # not sent home before least
        self.clock.advance(10)                                         # past least=10, still well below idle=600
        self.threads[0].join(20)
        self.assertEqual((self.helpers, crowded_checks[0]), ([0], 1))

        cut = warm_worker.address(self.env, "cutout")
        room_checked = threading.Event()
        self.start(cut, self.env, idle=10, least=1, crowded=lambda: (room_checked.set(), False)[1])      # with room it waits its whole time
        self.clock.advance(warm_worker.FIRST_SECONDS + 2)              # past FIRST_SECONDS and least, below idle=10
        self.assertTrue(room_checked.wait(10))
        self.assertEqual(self.helpers, [0])
        self.clock.advance(10)                                         # past idle=10
        self.threads[1].join(20)
        self.assertEqual(self.helpers, [0, 0])

    def test_a_job_that_lacks_card_memory_sends_it_home_at_once(self):
        where = warm_worker.address(self.env, "segment")
        begun, told, looked = self.clock.now, [], threading.Event()

        def check_wanted(since):
            told.append(since)
            looked.set()
            return len(told) > 1

        self.start(where, self.env, idle=600, wanted=check_wanted)
        self.clock.advance(warm_worker.FIRST_SECONDS + 0.1)
        self.assertTrue(looked.wait(10))
        self.assertEqual(self.helpers, [])
        self.clock.advance(warm_worker.LOOK_SECONDS + 0.1)
        self.threads[0].join(20)
        self.assertEqual(self.helpers, [0])
        self.assertLess(self.clock.now - begun, 10)
        self.assertLess(told[0], told[1])                            # each look goes on where the last one ended

    def test_it_gives_its_model_back_between_two_questions_when_another_job_waits(self):
        where = warm_worker.address(self.env, "segment")
        for short, wanted, gave in ((False, False, []), (True, False, ["segment"]), (False, True, ["segment"])):
            with self.subTest(short=short, wanted=wanted):
                self.go.clear()
                self.gave.clear()
                self.start(where, self.env, short=lambda: short and bool(self.done), wanted=lambda since: wanted and bool(self.done))
                met, connect = [], warm_worker._connect

                def meet(*how):
                    if (s := connect(*how)) is not None:
                        met.append(s)
                    return s
                asked = [threading.Thread(target=self.ask, args=(n,)) for n in range(2)]
                with mock.patch.object(warm_worker, "_connect", meet), mock.patch.object(warm_worker, "_start", side_effect=AssertionError("a second helper")):
                    for t in asked:
                        t.start()
                    until = time.monotonic() + 20
                    while len(met) < 2 and time.monotonic() < until:      # both stand at the door before the first is answered, however slow the machine
                        time.sleep(.02)
                    self.go.set()
                    for t in asked:
                        t.join(20)
                self.assertEqual((sorted(self.done), self.gave), ([0, 1], gave))
                self.wait_exit(self.threads[-1], step=1.0)
                self.done.clear()

    def test_somebody_who_only_looks_and_leaves_ends_no_helper(self):
        where = warm_worker.address(self.env, "segment")
        self.start(where, self.env, idle=4)                          # held clock keeps idle from firing under load
        for _ in range(5):
            warm_worker._connect(where, 20).close()
        with mock.patch.object(warm_worker, "_start", side_effect=AssertionError("a second helper")):
            self.assertEqual(self.ask(1)["n"], 1)

    def test_a_model_given_back_is_let_go(self):
        import cutout
        import segment
        engine = mock.Mock()
        with mock.patch.object(segment, "_kept", {"a": engine}) as kept, mock.patch.object(cutout, "_kept", {"b": (1, 2, 3)}) as other:
            segment.give_back()
            cutout.give_back()
            self.assertEqual((kept, other), ({}, {}))
        engine.close.assert_called_once_with()
        for none in (segment, cutout):
            with mock.patch.object(none, "_kept", None):
                none.give_back()

    def test_a_job_in_the_queue_of_the_card_counts_as_waiting(self):
        for queued, refused, want in ((0, False, False), (1, False, True), (0, True, True)):
            with mock.patch("broker.waiting", return_value=queued), mock.patch("broker.short_of_vram", return_value=refused), mock.patch.dict(os.environ, {"ARTPIPE_HOME": "x"}):
                self.assertEqual(warm_worker._wanted(0), want)

    def test_the_queue_tells_who_waits_and_who_was_refused(self):
        import contextlib
        import sqlite3
        import tempfile
        import broker
        short = {"blocked_reason": "insufficient_available_vram"}
        rows = (("blocked", short, None, None, True), ("queued", short, None, None, True), ("blocked", {"blocked_reason": "out_of_memory_after_retry"}, None, None, True),
                ("blocked", {"blocked_reason": "shared_ram"}, None, None, False), ("queued", {}, None, None, False), ("succeeded", short, "{}", 200, False),
                ("failed", {}, '{"error":"CUDA out of memory. Tried to allocate 48.00 MiB"}', 200, True),
                ("failed", {}, '{"error":"needs about 10400 MiB VRAM, only 8146 MiB is free"}', 200, True),
                ("failed", {}, '{"error":"CUDA out of memory"}', 50, False), ("failed", {}, '{"error":"worker exited"}', 200, False))
        with tempfile.TemporaryDirectory() as home, mock.patch.object(broker.gpu_cards, "folder", lambda h: Path(h)):
            self.assertFalse(broker.short_of_vram(home, 100))        # no queue yet
            with contextlib.closing(sqlite3.connect(Path(home) / "broker.sqlite3")) as db:
                db.execute("CREATE TABLE jobs(state,usage,result,finished)")
                for state, usage, result, finished, wanted in rows:
                    with self.subTest(state=state, usage=usage, result=result, finished=finished):
                        db.execute("DELETE FROM jobs")
                        db.execute("INSERT INTO jobs VALUES(?,?,?,?)", (state, json.dumps(usage), result, finished))
                        db.commit()
                        self.assertEqual(broker.short_of_vram(home, 100), wanted)

    def test_a_helper_that_never_opens_is_not_waited_for_for_ever(self):
        child = mock.Mock()
        with mock.patch.object(warm_worker, "_start", return_value=child), mock.patch.object(warm_worker, "_connect", return_value=None):
            self.assertIsNone(self.ask(1))
        child.kill.assert_called_once()

    def test_a_scope_that_cannot_be_made_costs_no_waiting(self):
        used, sleeps_on_failed = [], []

        def count_sleep(seconds):
            if len(used) == 1:
                sleeps_on_failed.append(seconds)
            time.sleep(seconds)

        def start(where, env, *before):
            used.append(before)
            return mock.Mock(**{"poll.return_value": 1}) if before else self.start(where, env)

        with (mock.patch.object(self.clock, "_sleep", count_sleep),
              mock.patch.object(warm_worker, "_own_scope", return_value=["systemd-run", "--"]),
              mock.patch.object(warm_worker, "_start", start)):
            self.assertEqual(self.ask(1)["n"], 1)
        self.assertEqual(used, [(["systemd-run", "--"],), ()])
        self.assertEqual(sleeps_on_failed, [])


class Scope(unittest.TestCase):
    def test_the_helper_gets_a_scope_beside_the_one_of_the_asker(self):
        user = f"0::/user.slice/user-1.slice/user@{os.getuid()}.service"
        for place, group in ((user + "/work.slice/work-heavy.slice/run-1.scope", "work-heavy.slice"), (user + "/run-1.scope", None), ("0::/", False), ("0::/system.slice/x.service", False)):
            with mock.patch("shutil.which", return_value="/bin/systemd-run"), mock.patch.object(Path, "read_text", return_value=f"1:net_cls:/\n{place}\n"):
                got = warm_worker._own_scope()
            self.assertEqual(bool(got), group is not False, place)
            self.assertEqual([w for w in got if w.startswith("--slice")], [f"--slice={group}"] if group else [])
        with mock.patch("shutil.which", return_value=None):
            self.assertEqual(warm_worker._own_scope(), [])

    def test_low_priority_caller_starts_helper_at_nice_zero(self):
        scope = ["/bin/systemd-run", "--user", "--scope", "--quiet", "--collect", "--slice=work.slice",
                 "-p", "MemoryMax=12288M", "-p", "MemorySwapMax=2G", "--"]
        with mock.patch("os.nice", return_value=0):
            self.assertEqual(warm_worker._nice_service(scope, {"ARTPIPE_HOME": "/h"}, Path("/tmp/w.log")), scope)
        with mock.patch("os.nice", return_value=15):
            got = warm_worker._nice_service(scope, {"ARTPIPE_HOME": "/h", "BAD": "a\nb"}, Path("/tmp/w.log"))
        self.assertNotIn("--scope", got)
        self.assertIn("--service-type=exec", got)
        self.assertIn("Nice=0", got)
        self.assertIn("--setenv=ARTPIPE_HOME", got)
        self.assertFalse(any(arg == "--setenv=ARTPIPE_HOME=/h" for arg in got))
        self.assertFalse(any(x.startswith("--setenv=BAD") for x in got))
        self.assertEqual(got[-1], "--")


class Usable(unittest.TestCase):
    def test_without_a_card_of_its_own_nobody_asks(self):
        with mock.patch("gpu_admission.physical_sample", return_value={"free_vram_mib": 1}) as card, mock.patch("broker_runner.share_gpu") as shared:
            shared.get.return_value = False
            self.assertEqual(warm_worker.usable(ENV), sys.platform.startswith("linux"))
            for more in ({"ARTPIPE_WARM_WORKER": "0"}, {"ARTPIPE_BROKER_HELD": "1"}, {"CUDA_VISIBLE_DEVICES": ""}, {"CUDA_VISIBLE_DEVICES": "-1"}, {"ARTPIPE_GPU_DEVICE": "cpu"}):
                self.assertFalse(warm_worker.usable(ENV | more), more)
            shared.get.return_value = True
            self.assertFalse(warm_worker.usable(ENV))
            shared.get.return_value, card.return_value = False, None
            self.assertFalse(warm_worker.usable(ENV))


class Parked(unittest.TestCase):
    def test_a_parked_model_comes_back_as_it_was(self):
        try:
            import torch
        except ImportError:
            self.skipTest("no torch here")
        model = torch.nn.Sequential(torch.nn.Linear(3, 3), torch.nn.BatchNorm1d(3)).eval()
        before = {k: v.clone() for k, v in model.state_dict().items()}
        parked = warm_worker.Parked(model)
        for _ in range(2):
            with mock.patch.object(torch.Tensor, "to", lambda t, device: t.clone()):      # another place, without a card
                parked.up("cuda")
            self.assertTrue(all(t.data_ptr() != rest.data_ptr() for t, rest in parked.rows))
            parked.down()
            self.assertTrue(all(t.data_ptr() == rest.data_ptr() for t, rest in parked.rows))
        self.assertTrue(all(torch.equal(v, before[k]) for k, v in model.state_dict().items()))


if __name__ == "__main__":
    unittest.main()
