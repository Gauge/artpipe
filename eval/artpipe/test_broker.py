"""Offline GPU broker tests. No model imports or real timeouts."""

import argparse
import contextlib
import io
import json
import multiprocessing
import os
from pathlib import Path
import sqlite3
import time
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import broker
import broker_runner
import comfy_sandbox  # noqa: F401 - here, because comfy_env keeps the home it is first imported with
import comfy_server
import gpu_admission
import main
import render_lock
import residency

def setUpModule():
    """These queues are real: how much memory other programs leave free on this machine must not decide."""
    unittest.enterModuleContext(mock.patch("host_info._physical_ram_mib", return_value=64000))


def _enough_memory():
    """For a process of its own, which the patch of this module does not reach."""
    import host_info

    host_info._physical_ram_mib = lambda available=False: 64000


def _poll_waiter(home, pipe):
    _enough_memory()
    queue = broker.Broker(home)
    key = queue.submit({"client": broker.owner(), "resources": {"ram_mib": 512}}, broker.CALLER_PRIORITY)
    pipe.send(key)
    while pipe.recv() == "poll":
        lease = queue.claim({"name": "waiter", "job_id": key}, None, [])
        if lease:
            queue.finish(lease, {"ok": True})
        pipe.send(bool(lease))
        if lease:
            break


class WorkerRoomTests(unittest.TestCase):
    """Blocks with their own model process: their lease waits for memory, the block never starts short."""

    def run_with(self, readings, *, idle=False, need=12000, total=16000, programs=((16000, False),), **job):
        """Lease as sfx_moss does while the card reports these free MiB, the last one for good. Returns (states seen, unloads).
        `programs` holds what may leave the card as (MiB, is a ComfyUI server)."""
        states, unloads, left = [], [], list(readings)
        with tempfile.TemporaryDirectory() as folder:
            queue = broker.Broker(folder)

            def sample():
                return dict(device="card", total_vram_mib=total, free_vram_mib=left.pop(0) if len(left) > 1 else left[0], utilization_pct=0)

            def unload(any_server=False):
                unloads.append(any_server)
                return idle == "stranger" and any_server or idle is True

            def nap(_seconds):
                clock[0] += 5
                with queue._db() as db:
                    states.extend(row["state"] for row in db.execute("SELECT state FROM jobs"))
            clock = [0.0]
            with (mock.patch.object(gpu_admission, "physical_sample", sample), mock.patch("comfy_server.unload_own", unload),
                  mock.patch.object(gpu_admission, "programs", lambda: programs),
                  mock.patch("host_info._physical_ram_mib", return_value=64000),
                  mock.patch.object(broker_runner.time, "sleep", nap), mock.patch.object(broker_runner.time, "monotonic", lambda: clock[0])):
                with broker_runner.gpu({"model": "moss", "transient": True, "resources": {"vram_mib": need, "estimated": True}, **job}, 1, None, home=folder) as (lease, *_):
                    self.assertEqual(lease["state"], "leased")
        return states, len(unloads)

    def test_waits_in_the_queue_until_another_program_leaves(self):
        states, unloads = self.run_with([4224, 4224, 4224, 15000])
        self.assertIn("blocked", states)
        self.assertGreaterEqual(unloads, 1)

    def test_an_idle_comfyui_unloads_first(self):
        states, unloads = self.run_with([4224, 15000], idle=True)
        self.assertEqual((unloads, "blocked" in states), (1, False))

    def test_unload_rechecks_later_when_memory_takes_time_to_settle(self):
        states, unloads = self.run_with([4224, 4224, 15000], idle=True)
        self.assertEqual((unloads, states), (1, ["blocked"]))

    def test_starts_at_once_when_there_is_room(self):
        self.assertEqual(self.run_with([13000]), ([], 0))

    def test_a_budget_near_the_whole_card_does_not_wait_for_the_desktop(self):
        self.assertEqual(self.run_with([14600], need=15900), ([], 0))

    def test_an_estimate_that_never_fits_does_not_keep_a_block_that_can_run_with_less(self):
        # Rig on an 8 GB card with an open desktop: it tries the card and falls back to the processor.
        states, _ = self.run_with([6900], need=7200, total=8188, starts_short=True)
        self.assertIn("blocked", states)
        self.assertGreaterEqual(len(states) * 5, broker_runner.SHORT_WAIT)
        # Visual review and MV-Adapter with block offloading on a 16 GB card that is partly in use.
        self.run_with([9000], need=12288, total=15879, starts_short=True)

    def test_an_idle_comfyui_of_somebody_else_unloads_for_the_blocks_that_always_asked_it(self):
        states, unloads = self.run_with([4224, 15000], idle="stranger", any_server=True)
        self.assertEqual((unloads, "blocked" in states), (2, False))
        # It is asked once per ticket, and never by the other blocks.
        self.assertEqual(self.asked([4224] * 5 + [15000], any_server=True).count(True), 1)
        self.assertEqual(self.asked([4224] * 5 + [15000]).count(True), 0)

    def asked(self, readings, **job):
        calls, left, clock = [], list(readings), [0.0]
        sample = lambda: dict(total_vram_mib=16000, free_vram_mib=left.pop(0))
        with (mock.patch.object(gpu_admission, "physical_sample", sample), mock.patch.object(broker_runner.time, "monotonic", lambda: clock[0]),
              mock.patch.object(gpu_admission, "programs", lambda: [(16000, False)]),
              mock.patch("comfy_server.unload_own", lambda any_server=False: calls.append(any_server))):
            free = broker_runner._worker_memory(12000, None, **job)
            while not free()["worker_fits"]:
                clock[0] += 6
        return calls

    def test_a_budget_above_the_card_is_left_to_the_block(self):
        self.assertEqual(self.run_with([100], need=20000), ([], 0))

    def test_an_impossible_fixed_budget_fails_before_unload(self):
        with self.assertRaisesRegex(gpu_admission.InsufficientVRAM, "GPU needs 17000 MiB VRAM, device has 16000"):
            self.run_with([100], need=17000, resources={"vram_mib": 17000, "hard_limit": True})

    def test_memory_that_can_never_come_free_ends_the_wait_with_both_numbers(self):
        # 8 GB: the server has let go of its models and only the desktop holds the rest.
        for case in (dict(need=7854, resources={"vram_mib": 7854, "hard_limit": True}), dict(need=8100)):
            with self.subTest(case):
                with self.assertRaisesRegex(gpu_admission.UnreachableVRAM,
                                            r"moss needs \d+ MiB.*declared.*at most 7100 of 8192 MiB.*doctor") as caught:
                    self.run_with([7100], idle=True, total=8192, programs=[(300, True)], **case)
                self.assertNotIn("cpu", str(caught.exception).lower())

    def test_a_server_that_still_draws_or_another_program_is_waited_for(self):
        for programs in ([(5000, True)], [(5000, False)]):
            states, _ = self.run_with([2000] * 30 + [7100], need=6000, total=8192, programs=programs)
            self.assertGreater(len(states) * 5, 2 * broker_runner.SETTLE)
        # Without a list of programs only a long shortage ends the wait.
        states, _ = self.run_with([2000] * 30 + [7100], need=6000, total=8192, programs=None)
        self.assertGreater(len(states) * 5, 2 * broker_runner.SETTLE)
        with self.assertRaises(gpu_admission.UnreachableVRAM):
            self.run_with([2000], need=6000, total=8192, programs=None)

    def test_an_ended_wait_leaves_no_ticket_behind(self):
        with (tempfile.TemporaryDirectory() as folder, mock.patch.object(broker_runner, "SETTLE", 0),
              mock.patch.object(gpu_admission, "physical_sample", lambda: dict(total_vram_mib=8192, free_vram_mib=7000)),
              mock.patch.object(gpu_admission, "programs", lambda: []), mock.patch("comfy_server.unload_own", return_value=False)):
            with self.assertRaises(gpu_admission.UnreachableVRAM):
                with broker_runner.gpu({"model": "moss", "transient": True, "resources": {"vram_mib": 7300, "hard_limit": True}}, 1, None, home=folder):
                    pass
            self.assertEqual([row["state"] for row in broker.Broker(folder).list(history=True)], ["cancelled"])


def _worker_subprocess(home, pipe):
    _enough_memory()
    with broker_runner.gpu({"model": "cutout:worker", "transient": True, "resources": {"ram_mib": 512}}, 1, None, home=home):
        pipe.send("leased")


SHARED_CAPACITY = dict(device="card", total_vram_mib=16000, free_vram_mib=14000,
                       utilization_pct=0)


def _share_worker(home, pipe, measured):
    _enough_memory()
    queue = broker.Broker(home)
    resources = {"vram_mib": measured or 4000, "ram_mib": 1,
                 "source": "measured_step" if measured else "estimate",
                 "measured_worker_mib": measured, "shared_floor_mib": 4000}
    key = queue.submit({"client": broker.owner(), "transient": True, "share_gpu": True,
                        "resources": resources})
    pipe.send(key)
    lease = None
    with mock.patch.object(gpu_admission, "physical_sample", return_value=SHARED_CAPACITY):
        while action := pipe.recv():
            if action == "claim":
                lease = queue.claim({"name": "direct", "job_id": key}, None, [])
                if lease:
                    queue.heartbeat(lease, {})
                pipe.send(lease and lease["usage"].get("shared_gpu", False))
            elif action == "cancelled":
                pipe.send(queue.heartbeat(lease, {}))
            elif action == "finish":
                queue.finish(lease, {"ok": not queue.heartbeat(lease, {})})
                pipe.send(True)
                return


@unittest.skipUnless(sys.platform.startswith("linux"), "shared flock and boot identity")
class SharedGpuTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.home = Path(folder.name)
        self.enterContext(mock.patch("host_info._physical_ram_mib", return_value=64000))
        self.queue = broker.Broker(self.home)
        self.addCleanup(self.queue.close)
        self.ctx = multiprocessing.get_context("spawn")

    def worker(self, measured=4000):
        pipe, other = self.ctx.Pipe()
        process = self.ctx.Process(target=_share_worker, args=(self.home, other, measured))
        process.start()
        other.close()

        def cleanup():
            if process.is_alive():
                process.kill()
            process.join(5)
            pipe.close()
            process.close()

        self.addCleanup(cleanup)
        self.assertTrue(pipe.poll(10))
        return pipe.recv(), process, pipe

    def request(self, worker, action):
        pipe = worker[2]
        pipe.send(action)
        self.assertTrue(pipe.poll(10))
        return pipe.recv()

    def test_admission_caps_memory_and_preserves_ready_order(self):
        self.assertFalse(gpu_admission.shared_fit(8100, SHARED_CAPACITY))
        self.assertFalse(gpu_admission.shared_fit(6000, dict(SHARED_CAPACITY, free_vram_mib=10000), 5000))
        first = self.worker()
        self.assertIs(self.request(first, "claim"), True)
        for size in (None, 8500):
            blocked = self.worker(size)
            later = self.worker()
            self.assertIsNone(self.request(blocked, "claim"))
            self.assertIsNone(self.request(later, "claim"))
            self.assertTrue(self.queue.cancel(blocked[0]))
            self.assertIs(self.request(later, "claim"), True)
            third = self.worker()
            self.assertIsNone(self.request(third, "claim"))
            self.assertTrue(self.queue.cancel(third[0]))
            self.assertTrue(self.request(later, "finish"))
        self.assertTrue(self.request(first, "finish"))

    def test_crash_and_cancellation_leave_the_other_lease_fenced(self):
        first = self.worker()
        self.assertIs(self.request(first, "claim"), True)
        second = self.worker()
        self.assertIs(self.request(second, "claim"), True)
        first[1].kill()
        first[1].join(5)
        with self.assertRaises(BlockingIOError):
            with render_lock.idle_render_lock(self.queue.folder / "render.lock"):
                self.fail("Exclusive lock admitted while the other worker was active")
        self.assertIs(self.queue.cancel(second[0]), False)
        self.assertIs(self.request(second, "cancelled"), True)
        self.assertTrue(self.request(second, "finish"))
        self.assertEqual(self.queue.status(first[0])["state"], "failed")
        self.assertEqual(self.queue.status(second[0])["state"], "cancelled")

    def test_reopen_recovers_both_grants_after_abrupt_power_loss(self):
        workers = []
        for _ in range(2):
            worker = self.worker()
            self.assertIs(self.request(worker, "claim"), True)
            workers.append(worker)
        for _, process, _ in workers:
            process.kill()
            process.join(5)
        reopened = broker.Broker(self.home)
        self.addCleanup(reopened.close)
        next_job = reopened.submit({"model": "exclusive"})
        lease = reopened.claim("restarted", None, [])
        self.assertEqual(lease["id"], next_job)
        self.assertNotIn("shared_gpu", lease["usage"])
        self.assertEqual([reopened.status(w[0])["state"] for w in workers], ["failed", "failed"])
        reopened.finish(lease, {"ok": True})
        boot = broker.owner()
        self.assertTrue(broker.owner_exited(dict(boot, boot="before-power-loss")))

    def test_sampled_idle_warning_appears_in_status_and_clears(self):
        idle = broker_runner.IdleGPU()
        key = self.queue.submit({"step_scope": "example/mask", "model": "sam3",
                                 "callers": [{"pid": 42, "command": "search"}]})
        lease = self.queue.claim("worker", None, [])
        for now in (0, 30, 60, 90, 120, 150, 180):
            self.queue.heartbeat(lease, idle.observe(SHARED_CAPACITY, now, 30))
        info = broker.positions(self.home, [], scopes=["example/mask"])["example/mask"]
        self.assertEqual(info["gpu_idle"]["sampled_seconds"], 180)
        self.assertIn("PID 42 search", info["warning"])
        with mock.patch.object(broker_runner, "Broker", return_value=self.queue):
            listing = broker_runner.command(mock.Mock(action="list", all=False), None)
        self.assertIn("PID 42 search", listing["warning"])
        self.queue.heartbeat(lease, idle.observe(None, 210, 30))
        info = broker.positions(self.home, [key])[key]
        self.assertNotIn("gpu_idle", info)
        self.assertNotIn("warning", info)
        self.queue.finish(lease, {"ok": True})



def _sandbox_parent(home, pipe, early):
    _enough_memory()
    import comfy_sandbox

    def wait_for_kill(pid):
        pipe.send(broker.owner(pid))
        pipe.recv()

    script = home / "stand_in.py"
    script.write_text("from pathlib import Path\nimport time\nPath('started').touch()\ntime.sleep(90)\n")
    with broker_runner.gpu({"lane": "sandbox", "resources": {"ram_mib": 512}}, 2, None, home=home) as (_, heartbeat, _, _):
        def record(pid):
            if early:
                wait_for_kill(pid)
            heartbeat({"sandbox_child": broker.owner(pid)})

        with (home / "sandbox.log").open("wb") as log:
            proc = comfy_sandbox.start_child([sys.executable, "-B", "-u", str(script)],
                                             home, os.environ, log, record)
            try:
                wait_for_kill(proc.pid)
            finally:
                comfy_sandbox.stop(proc)

class DirectHandoffTests(unittest.TestCase):
    @unittest.skipUnless(hasattr(os, "pidfd_open") or sys.platform.startswith("linux") or os.name == "nt",
                         "stable process handles")
    def test_killed_parent_fences_sandbox_startup_and_reaps_a_started_child(self):
        ctx = multiprocessing.get_context("spawn")
        for early in (True, False):
            with self.subTest(before_record=early), tempfile.TemporaryDirectory() as tmp:
                home = Path(tmp)
                parent, child = ctx.Pipe()
                process = ctx.Process(target=_sandbox_parent, args=(home, child, early))
                process.start()
                child.close()
                identity = None
                try:
                    self.assertTrue(parent.poll(10), "sandbox launcher did not report its child")
                    identity = parent.recv()
                    deadline = time.monotonic() + 10
                    marker = home / "started"
                    if not early:
                        while not marker.exists() and time.monotonic() < deadline:
                            time.sleep(.01)
                        self.assertTrue(marker.exists())
                    process.kill()
                    process.join(10)
                    self.assertFalse(process.is_alive())
                    if early:
                        while not broker.owner_exited(identity) and time.monotonic() < deadline:
                            time.sleep(.01)
                        self.assertTrue(broker.owner_exited(identity))
                    q = broker.Broker(home)
                    key = q.submit({"resources": {"ram_mib": 512}})
                    while time.monotonic() < deadline:
                        lease = q.claim("next", None, [])
                        if lease and broker.owner_exited(identity):
                            break
                        if lease:
                            q.finish(lease, {"ok": True})
                            self.fail("grant issued before the registered sandbox child exited")
                        time.sleep(.01)
                    else:
                        self.fail("sandbox child still fences the queue")
                    self.assertEqual(lease["id"], key)
                    q.finish(lease, {"ok": True})
                    self.assertEqual(marker.exists(), not early)
                finally:
                    if process.is_alive():
                        process.kill()
                        process.join(10)
                    if identity and not broker.owner_exited(identity):
                        broker._stop_orphan(identity)
                    parent.close()
                    process.close()

    def test_bench_entry_points_handoff_and_leave_room_for_gpu_subprocesses(self):
        import importlib.util

        def load(name, path):
            spec = importlib.util.spec_from_file_location(name, ROOT / path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module

        generate = load("generate_bench_fixture", "eval/artpipe/blocks/generate/suite.py")
        shipset = load("shipset_leased_fixture", "eval/artpipe/shipset/leased_art.py")
        ctx = multiprocessing.get_context("spawn")
        for bench in ("generate", "shipset"):
            with (self.subTest(bench=bench), tempfile.TemporaryDirectory() as tmp,
                  mock.patch.object(broker.paths, "runtime_home", Path(tmp))):
                home = Path(tmp)
                job = home / "job.json"
                doc = {"steps": [{"id": "first"}, {"id": "second"}]}
                job.write_text(json.dumps(doc))
                queue = broker.Broker(home)

                def run(document, *, priority):
                    self.assertEqual(document, doc)
                    self.assertEqual(priority, 1)
                    parent, child = ctx.Pipe()
                    waiter = ctx.Process(target=_poll_waiter, args=(home, child))
                    with broker_runner.gpu({"model": "first", "resources": {"ram_mib": 512}}, priority, None) as (lease, *_):
                        self.assertEqual(lease["job"]["model"], "first")
                        waiter.start()
                        child.close()
                        self.assertTrue(parent.poll(10))
                        key = parent.recv()
                        parent.send("poll")
                        self.assertTrue(parent.poll(10))
                        self.assertFalse(parent.recv())
                    try:
                        self.assertIsNone(queue.claim("bench", None, []))
                        parent.send("poll")
                        self.assertTrue(parent.poll(10))
                        self.assertTrue(parent.recv())
                        self.assertEqual(queue.status(key)["state"], "succeeded")
                    finally:
                        if waiter.is_alive():
                            waiter.terminate()
                        waiter.join(10)
                        parent.close()
                        waiter.close()

                    parent, child = ctx.Pipe()
                    worker = ctx.Process(target=_worker_subprocess, args=(home, child))
                    worker.start()
                    child.close()
                    try:
                        self.assertTrue(parent.poll(10), "worker subprocess never got the GPU")
                        self.assertEqual(parent.recv(), "leased")
                    finally:
                        worker.join(10)
                        if worker.is_alive():
                            worker.terminate()
                            worker.join(10)
                        parent.close()
                        worker.close()
                    with broker_runner.gpu({"model": "second", "resources": {"ram_mib": 512}}, priority, None) as (lease, *_):
                        self.assertEqual(lease["job"]["model"], "second")
                    return 0

                if bench == "generate":
                    self.assertEqual(generate._run_leased(mock.Mock(run=run), doc), 0)
                else:
                    def launch(args):
                        _, verb, path, flag, priority = args
                        self.assertEqual((verb, flag), ("run", "--priority"))
                        return mock.Mock(returncode=run(json.loads(Path(path).read_text()), priority=int(priority)))

                    with mock.patch.object(shipset.subprocess, "run", side_effect=launch):
                        self.assertEqual(shipset.run(job), 0)

    def test_cross_process_release_wakes_oom_park_at_same_capacity(self):
        ctx = multiprocessing.get_context("spawn")
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            queue = broker.Broker(home)
            key = queue.submit({"client": broker.owner(), "resources": {"ram_mib": 512}})
            target = {"name": "graph", "job_id": key}
            lease = queue.claim(target, None, [])
            queue.finish(lease, {"retry_capacity": [None, None]})
            self.assertIsNone(queue.claim(target, None, []))
            parent, child = ctx.Pipe()
            process = ctx.Process(target=_poll_waiter, args=(home, child))
            process.start()
            child.close()
            try:
                self.assertTrue(parent.poll(10))
                parent.recv()
                parent.send("poll")
                self.assertTrue(parent.poll(10))
                self.assertTrue(parent.recv())
                resumed = queue.claim(target, None, [])
                self.assertEqual(resumed["id"], key)
                queue.finish(resumed, {"ok": True})
            finally:
                process.join(10)
                if process.is_alive():
                    process.terminate()
                    process.join(10)
                parent.close()
                process.close()

    def test_two_processes_prevent_sixteen_direct_reacquisitions(self):
        for blocking in (False, True):
            with self.subTest(blocking=blocking), tempfile.TemporaryDirectory() as tmp:
                home = Path(tmp)
                path = home / "data/artpipe/render.lock"
                ctx = multiprocessing.get_context("spawn")
                parent, child = ctx.Pipe()
                process = ctx.Process(target=_poll_waiter, args=(home, child))
                served = False

                def receive():
                    self.assertTrue(parent.poll(10), "broker waiter did not answer")
                    return parent.recv()

                def poll(_delay=None):
                    nonlocal served
                    if not served:
                        parent.send("poll")
                        served = receive()

                with render_lock.render_lock(path):
                    process.start()
                    child.close()
                    key = receive()
                    poll()
                    self.assertFalse(served, key)
                overtakes = 0
                try:
                    # Allow the waiter to poll only after the next direct attempt.
                    # For a blocking entrant, its first sleep is the failed attempt.
                    with mock.patch.object(broker_runner.time, "sleep", side_effect=poll):
                        for attempt in range(16):
                            try:
                                with render_lock.render_lock(path, blocking=blocking):
                                    overtakes += int(not served)
                                    if attempt < 15 and not served:
                                        poll()
                            except BlockingIOError:
                                poll()
                            if served:
                                break
                        poll()
                    self.assertTrue(served, key)
                    self.assertEqual(overtakes, 0)
                finally:
                    parent.close()
                    if process.is_alive() and not served:
                        process.terminate()
                    process.join(10)
                    process.close()


class RunnerTests(unittest.TestCase):
    def test_estimate_selects_profile_by_graph_weights_and_respects_batch_size(self):
        selected = {
            "first": {"files": {"model": "one.safetensors"}},
            "second": {"files": {"model": "two.safetensors"}, "budget": {
                "min_vram_mib": 5, "min_ram_mib": 9, "other_mib": 100,
            }},
        }
        graph = {"1": {"inputs": {"name": "two.safetensors", "steps": 10}}}
        step = {"kind": "prop"}
        locks = lambda: []
        with (mock.patch("model_profiles.selected", return_value=selected),
              mock.patch("model_profiles.fixed_video_engine", return_value=False),
              mock.patch("capacity.selections", return_value=[]),
              mock.patch("comfy_memory.batches", return_value=[]),
              mock.patch.object(residency, "weights", return_value={"two.safetensors": 2 * 2**20}) as weights):
            single = broker_runner.estimate(step, graph, Path("runtime"), {}, locks)
            batch = broker_runner.estimate({**step, "batch_size": 2}, graph, Path("runtime"), {}, locks)
        for found in (single, batch):
            self.assertNotIn("pixels", found.pop("ram_work")["sizes"])
        self.assertEqual(single, {"model": "second", "weights": {"two.safetensors": 2097152}, "resources": {
            "vram_mib": 5, "ram_mib": 9, "source": "profile_minimum",
        }})
        self.assertEqual(batch, {"model": "second", "weights": {"two.safetensors": 2097152}, "resources": {
            "vram_mib": 2, "source": "weight_bytes", "estimated": True,
        }})
        self.assertEqual([call.args for call in weights.call_args_list], [(selected["second"], [])] * 2)

    def test_estimate_uses_profile_cost_then_matching_measured_sample(self):
        selected = {"second": {"files": {"model": "two.safetensors"}}}
        costs = [
            ({"model": "unused", "vram_mib": 1024}, None),
            ({"model": "second", "vram_mib": 10, "ram_mib": 14, "method": "offload", "seconds": 2,
              "estimated": False, "slowdown": 1.5, "annotation": "ignored"}, None),
            ({"model": "second", "vram_mib": 20, "ram_mib": None}, None),
        ]
        measured = {"source": "sampled_delta", "required_mib": {"vram": 6, "ram": 8}, "manifest": "sample.json"}
        graph, step = {"1": {"class_type": "Loader", "inputs": {"name": "two.safetensors"}}}, {"kind": "prop"}
        root, stats, locks = Path("runtime"), {"fixture": 3}, mock.Mock(return_value=[])
        with (mock.patch("model_profiles.selected", return_value=selected),
              mock.patch("model_profiles.fixed_video_engine", return_value=False),
              mock.patch("model_profiles.model_id", side_effect=["other", "second"]),
              mock.patch("capacity.selections", return_value=costs) as select,
              mock.patch("comfy_memory.batches", side_effect=[
                  [measured], [measured, {**measured, "source": "projected", "required_mib": {"vram": 99}}],
              ]) as sample,
              mock.patch.object(residency, "weights", return_value={})):
            estimate = broker_runner.estimate(step, graph, root, stats, locks)
            run = broker_runner.estimate(step, graph, root, stats, locks)
        self.assertEqual(estimate["resources"], {
            "vram_mib": 10, "ram_mib": 14, "method": "offload", "seconds": 2,
            "estimated": False, "slowdown": 1.5, "source": "profile_cost",
        })
        self.assertEqual(run["resources"], {
            **estimate["resources"], "vram_mib": 6, "ram_mib": 8, "source": "sampled_delta", "manifest": "sample.json",
        })
        select.assert_called_with([step], [], selected)
        sample.assert_called_with(root, [step], selected, stats, {"devices": []}, [costs[1][0], costs[2][0]])

    def test_estimate_picks_pinned_weight_groups_for_supplied_graphs_and_video(self):
        graph = {}
        locks = lambda: ["lock"]
        rows = [{"path": "model-b", "bytes": 1048576, "group": "beta"},
                {"path": "model-a", "bytes": 1, "group": "alpha"}, {"path": "no-weights", "bytes": 0}]
        with (mock.patch("model_profiles.selected", return_value={}),
              mock.patch("model_profiles.fixed_video_engine", side_effect=[False, True, False]),
              mock.patch("capacity.selections", return_value=[]),
              mock.patch("comfy_memory.batches", return_value=[]),
              mock.patch.object(residency, "canonical", side_effect=lambda p: f"canonical/{p}"),
              mock.patch("supplied_graph.models", return_value=["named"]),
              mock.patch("supplied_graph.pinned", return_value=(rows, [])) as pinned,
              mock.patch("video.weights", return_value=[{"path": "video", "bytes": 1}])):
            custom = broker_runner.estimate({"kind": "comfygraph"}, graph, Path("runtime"), {}, locks)
            video = broker_runner.estimate({"kind": "video", "engine": "wan"}, graph, Path("runtime"), {}, locks)
            empty = broker_runner.estimate({"kind": "prop"}, graph, Path("runtime"), {}, locks)
        for found in (custom, video, empty):
            self.assertEqual(found.pop("ram_work")["sizes"], {})
        self.assertEqual(custom, {"model": "alpha", "weights": {
            "canonical/model-b": 1048576, "canonical/model-a": 1,
        }, "resources": {"vram_mib": 2, "source": "weight_bytes", "estimated": True}})
        self.assertEqual(video, {"model": "wan", "weights": {"canonical/video": 1},
                                 "resources": {"vram_mib": 1, "source": "weight_bytes", "estimated": True}})
        self.assertEqual(empty, {"model": "prop", "weights": {}, "resources": {}})
        pinned.assert_called_once_with(["named"], ["lock"])

    def test_comfygraph_model_name_comes_from_diffusion_weights_across_all_shared_file_pairs(self):
        import model_registry
        import supplied_graph

        runtime = Path(self.enterContext(tempfile.TemporaryDirectory()))
        locks = model_registry.load_locks()
        shipped = {
            "fibo-2.0.api.json": "fibo-2.0",
            "flux2-dev.api.json": "flux2-dev",
            "flux2-klein-9b.api.json": "klein-9b",
            "flux3-klein.api.json": "flux3-klein",
            "hidream-o1.api.json": "hidream-o1",
            "minimax-h3.api.json": "minimax-h3",
            "qwen-image-2.1.api.json": "qwen-image-2.1",
            "wan22-i2v-360rotation.api.json": "a14b-i2v",
        }
        for filename, expected in shipped.items():
            path = ROOT / "workflows/artpipe/graphs" / filename
            graph = supplied_graph.load(path)
            est = broker_runner.estimate({"id": path.stem, "kind": "comfygraph", "graph": str(path)},
                                         graph, runtime, {}, lambda: locks)
            self.assertEqual(est["model"], expected, filename)

        def make_graph(primary_cls, primary_field, primary_file, extras):
            # Put shared encoders, VAEs, LoRAs and ControlNets BEFORE the diffusion/checkpoint loader
            # so load order alone cannot hide a regression.
            graph = {}
            for idx, (cls, field, fname) in enumerate(extras, 1):
                graph[str(idx)] = {"class_type": cls, "inputs": {field: fname}}
            graph[str(len(extras) + 1)] = {"class_type": primary_cls, "inputs": {primary_field: primary_file}}
            return graph

        # One graph per model in every pair that shares an encoder, VAE, LoRA, ControlNet or vision model.
        cases = [
            # flux3-klein <-> fibo-2.0 (shared qwen3vl_4b_bf16 + flux2-vae)
            ("flux3-klein", "UNETLoader", "unet_name", "flux3-image-klein-bf16.safetensors",
             [("CLIPLoader", "clip_name", "qwen3vl_4b_bf16.safetensors"), ("VAELoader", "vae_name", "flux2-vae.safetensors")]),
            ("fibo-2.0", "UNETLoader", "unet_name", "fibo2_dev_bf16.safetensors",
             [("CLIPLoader", "clip_name", "qwen3vl_4b_bf16.safetensors"), ("VAELoader", "vae_name", "flux2-vae.safetensors")]),
            # klein-9b <-> fibo-2.0 (shared flux2-vae)
            ("klein-9b", "UNETLoader", "unet_name", "flux-2-klein-9b.safetensors",
             [("CLIPLoader", "clip_name", "qwen_3_8b_fp8mixed.safetensors"), ("VAELoader", "vae_name", "flux2-vae.safetensors")]),
            # zimage <-> edit (shared qwen_3_4b_fp8_mixed) & zimage <-> chroma (shared ae.safetensors)
            ("zimage", "UNETLoader", "unet_name", "z_image_turbo_int8_convrot.safetensors",
             [("CLIPLoader", "clip_name", "qwen_3_4b_fp8_mixed.safetensors"), ("VAELoader", "vae_name", "ae.safetensors")]),
            ("edit", "UNETLoader", "unet_name", "flux-2-klein-4b-fp8.safetensors",
             [("CLIPLoader", "clip_name", "qwen_3_4b_fp8_mixed.safetensors"), ("VAELoader", "vae_name", "klein-4b-vae.safetensors")]),
            ("chroma", "UNETLoader", "unet_name", "Chroma1-HD-fp8mixed.safetensors",
             [("CLIPLoader", "clip_name", "t5xxl_fp8_e4m3fn_scaled.safetensors"), ("VAELoader", "vae_name", "ae.safetensors")]),
            # klein-base-4b / klein-bf16 / klein-nvfp4 / klein-q4 / klein-q8 <-> edit (shared encoder and/or klein-4b-vae)
            ("klein-base-4b", "UNETLoader", "unet_name", "flux-2-klein-base-4b-fp8.safetensors",
             [("CLIPLoader", "clip_name", "qwen_3_4b_fp8_mixed.safetensors"), ("VAELoader", "vae_name", "klein-4b-vae.safetensors")]),
            ("klein-bf16", "UNETLoader", "unet_name", "flux-2-klein-4b.safetensors",
             [("CLIPLoader", "clip_name", "qwen_3_4b.safetensors"), ("VAELoader", "vae_name", "klein-4b-vae.safetensors")]),
            ("klein-nvfp4", "UNETLoader", "unet_name", "flux-2-klein-4b-nvfp4.safetensors",
             [("CLIPLoader", "clip_name", "qwen_3_4b_fp8_mixed.safetensors"), ("VAELoader", "vae_name", "klein-4b-vae.safetensors")]),
            ("klein-q4", "UNETLoader", "unet_name", "flux-2-klein-4b-Q4_0.gguf",
             [("CLIPLoader", "clip_name", "qwen_3_4b_fp8_mixed.safetensors"), ("VAELoader", "vae_name", "klein-4b-vae.safetensors")]),
            ("klein-q8", "UNETLoader", "unet_name", "flux-2-klein-4b-Q8_0.gguf",
             [("CLIPLoader", "clip_name", "qwen_3_4b_fp8_mixed.safetensors"), ("VAELoader", "vae_name", "klein-4b-vae.safetensors")]),
            # anima-base-v1 <-> anime (shared qwen_3_06b_base + qwen_image_vae)
            ("anima-base-v1", "UNETLoader", "unet_name", "freshset-anima-base-v1-0/anima-base-v1.0.safetensors",
             [("CLIPLoader", "clip_name", "qwen_3_06b_base.safetensors"), ("VAELoader", "vae_name", "qwen_image_vae.safetensors")]),
            ("anime", "UNETLoader", "unet_name", "anima-aesthetic-v1.1.safetensors",
             [("CLIPLoader", "clip_name", "qwen_3_06b_base.safetensors"), ("VAELoader", "vae_name", "qwen_image_vae.safetensors")]),
            # krea2 <-> qwenedit (shared qwen_image_vae_comfyorg) & qwenedit <-> anime (shared qwen_image_vae)
            ("krea2", "UNETLoader", "unet_name",
             "freshset-krea-2-turbo-official-comfy-org-checkpoints-krea2-/krea2_turbo_int8_convrot.safetensors",
             [("CLIPLoader", "clip_name", "freshset-qwen3vl-4b/qwen3vl_4b_fp8_scaled.safetensors"),
              ("VAELoader", "vae_name", "qwen_image_vae_comfyorg.safetensors")]),
            ("qwenedit", "UNETLoader", "unet_name", "qwen_image_edit_2511_int8_convrot.safetensors",
             [("CLIPLoader", "clip_name", "qwen_2.5_vl_7b_fp8_scaled.safetensors"),
              ("VAELoader", "vae_name", "qwen_image_vae.safetensors"),
              ("LoraLoaderModelOnly", "lora_name", "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors")]),
            # mesh <-> mesh-bf16 <-> pixal3d (shared trellis VAEs + dino vision)
            ("mesh", "UNETLoader", "unet_name", "trellis_2_int8_convrot.safetensors",
             [("CLIPVisionLoader", "clip_name", "dino_v3_vit_l.safetensors"),
              ("VAELoader", "vae_name", "trellis_2_shape_vae_bf16.safetensors")]),
            ("mesh-bf16", "UNETLoader", "unet_name", "trellis_2_bf16.safetensors",
             [("CLIPVisionLoader", "clip_name", "dino_v3_vit_l.safetensors"),
              ("VAELoader", "vae_name", "trellis_2_shape_vae_bf16.safetensors")]),
            ("pixal3d", "UNETLoader", "unet_name", "pixal3d_multiview_int8_convrot.safetensors",
             [("CLIPVisionLoader", "clip_name", "dino_v3_vit_l.safetensors"),
              ("VAELoader", "vae_name", "trellis_2_shape_vae_bf16.safetensors")]),
            # a14b-i2v / a14b-t2v / vace / vace14 <-> wan (shared umt5 encoder, wan_2.1_vae, LoRAs)
            ("a14b-i2v", "UNETLoader", "unet_name", "wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors",
             [("CLIPLoader", "clip_name", "umt5_xxl_fp8_e4m3fn_scaled.safetensors"),
              ("VAELoader", "vae_name", "wan_2.1_vae.safetensors"),
              ("LoraLoaderModelOnly", "lora_name", "wan2.2_i2v_a14b_lightning_4steps_seko_v1_high_noise.safetensors")]),
            ("a14b-t2v", "UNETLoader", "unet_name", "wan2.2_t2v_high_noise_14B_fp8_scaled.safetensors",
             [("CLIPLoader", "clip_name", "umt5_xxl_fp8_e4m3fn_scaled.safetensors"),
              ("VAELoader", "vae_name", "wan_2.1_vae.safetensors")]),
            ("vace", "UNETLoader", "unet_name", "wan2.1_vace_1.3B_fp16.safetensors",
             [("CLIPLoader", "clip_name", "umt5_xxl_fp8_e4m3fn_scaled.safetensors"),
              ("VAELoader", "vae_name", "wan_2.1_vae.safetensors")]),
            ("vace14", "UNETLoader", "unet_name", "wan2.1_vace_14B_fp16.safetensors",
             [("CLIPLoader", "clip_name", "umt5_xxl_fp8_e4m3fn_scaled.safetensors"),
              ("VAELoader", "vae_name", "wan_2.1_vae.safetensors")]),
            ("wan", "UNETLoader", "unet_name", "wan2.2_ti2v_5B_fp16.safetensors",
             [("CLIPLoader", "clip_name", "umt5_xxl_fp8_e4m3fn_scaled.safetensors"),
              ("VAELoader", "vae_name", "wan2.2_vae.safetensors"),
              ("LoraLoaderModelOnly", "lora_name", "wan2.2_360rotation_redmond_high_noise.safetensors")]),
            # SDXL checkpoints with shared ControlNet (openposexl2 sorts before sdxl/pony/wai/wildcardx)
            ("sdxl", "CheckpointLoaderSimple", "ckpt_name", "sd_xl_base_1.0.safetensors",
             [("ControlNetLoader", "control_net_name", "OpenPoseXL2.safetensors")]),
            ("pony-diffusion-v6-xl", "CheckpointLoaderSimple", "ckpt_name", "pony-diffusion-v6-xl/v6.safetensors",
             [("ControlNetLoader", "control_net_name", "OpenPoseXL2.safetensors")]),
            ("wai-illustrious-v14", "CheckpointLoaderSimple", "ckpt_name",
             "freshset-wai-illustrious-sdxl-v14-0/WAI-Nsfw-Illustrious-14.safetensors",
             [("ControlNetLoader", "control_net_name", "OpenPoseXL2.safetensors")]),
            ("wildcardx-xl-fusion", "CheckpointLoaderSimple", "ckpt_name",
             "freshset-wildcardx-xl-fusion-fusion-og/WildCardX-XL-Fusion OG.safetensors",
             [("ControlNetLoader", "control_net_name", "xinsir-union-sdxl-1.0.safetensors")]),
            # music <-> sfx (shared t5gemma_b_b_ul2)
            ("audio", "CheckpointLoaderSimple", "ckpt_name", "stable_audio_3_small_music.safetensors",
             [("CLIPLoader", "clip_name", "t5gemma_b_b_ul2.safetensors")]),
            ("audio", "CheckpointLoaderSimple", "ckpt_name", "stable_audio_3_small_sfx.safetensors",
             [("CLIPLoader", "clip_name", "t5gemma_b_b_ul2.safetensors")]),
        ]
        for expected, cls, field, primary, extras in cases:
            graph = make_graph(cls, field, primary, extras)
            est = broker_runner.estimate({"kind": "comfygraph"}, graph, runtime, {}, lambda: locks)
            self.assertEqual(est["model"], expected, (expected, primary))

    def test_comfygraph_model_name_handles_two_diffusion_models_unknown_weights_and_selected_profiles(self):
        import model_registry

        runtime = Path(self.enterContext(tempfile.TemporaryDirectory()))
        locks = model_registry.load_locks()
        # Two diffusion models: first loaded wins in either order.
        two_a = {
            "1": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen3vl_4b_bf16.safetensors"}},
            "2": {"class_type": "UNETLoader", "inputs": {"unet_name": "flux3-image-klein-bf16.safetensors"}},
            "3": {"class_type": "UNETLoader", "inputs": {"unet_name": "fibo2_dev_bf16.safetensors"}},
        }
        two_b = {
            "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "fibo2_dev_bf16.safetensors"}},
            "2": {"class_type": "UNETLoader", "inputs": {"unet_name": "flux3-image-klein-bf16.safetensors"}},
        }
        self.assertEqual(broker_runner.estimate({"kind": "comfygraph"}, two_a, runtime, {}, lambda: locks)["model"], "flux3-klein")
        self.assertEqual(broker_runner.estimate({"kind": "comfygraph"}, two_b, runtime, {}, lambda: locks)["model"], "fibo-2.0")

        # Unknown diffusion file + pinned shared encoder and VAE keeps the comfygraph fallback, never fibo-2.0.
        unknown = {
            "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "unpinned-custom-unet.safetensors"}},
            "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen3vl_4b_bf16.safetensors"}},
            "3": {"class_type": "VAELoader", "inputs": {"vae_name": "flux2-vae.safetensors"}},
        }
        self.assertEqual(broker_runner.estimate({"kind": "comfygraph"}, unknown, runtime, {}, lambda: locks)["model"], "comfygraph")

        # Standalone non-diffusion pinned weight (upscaler) still gets its group name.
        upscale_only = {
            "1": {"class_type": "UpscaleModelLoader", "inputs": {"model_name": "RealESRGAN_x4plus.safetensors"}},
        }
        self.assertEqual(broker_runner.estimate({"kind": "comfygraph"}, upscale_only, runtime, {}, lambda: locks)["model"], "upscale")

        # Non-comfygraph selected profile lookup also prefers primary denoiser/checkpoint over shared encoder/VAE.
        selected = {
            "fibo-2.0": {"files": {"denoiser": "fibo2_dev_bf16.safetensors", "encoder": "qwen3vl_4b_bf16.safetensors"}},
            "flux3-klein": {"files": {"denoiser": "flux3-image-klein-bf16.safetensors", "encoder": "qwen3vl_4b_bf16.safetensors"}},
        }
        graph = {
            "1": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen3vl_4b_bf16.safetensors"}},
            "2": {"class_type": "UNETLoader", "inputs": {"unet_name": "flux3-image-klein-bf16.safetensors"}},
        }
        with (mock.patch("model_profiles.selected", return_value=selected),
              mock.patch("model_profiles.fixed_video_engine", return_value=False),
              mock.patch("capacity.selections", return_value=[]),
              mock.patch("comfy_memory.batches", return_value=[]),
              mock.patch.object(residency, "weights", return_value={})):
            est = broker_runner.estimate({"kind": "edit"}, graph, Path("runtime"), {}, lambda: [])
        self.assertEqual(est["model"], "flux3-klein")

    def test_a_supplied_graph_is_named_after_the_model_that_draws_and_not_after_a_shared_encoder(self):
        import main
        graphs = Path(__file__).resolve().parents[2] / "workflows/artpipe/graphs"
        for file, name in {"flux3-klein": "flux3-klein", "fibo-2.0": "fibo-2.0", "flux2-klein-9b": "klein-9b"}.items():
            graph = json.loads((graphs / f"{file}.api.json").read_text())
            with mock.patch("comfy_memory.batches", return_value=[]):
                self.assertEqual(broker_runner.estimate({"kind": "comfygraph"}, graph, Path("runtime"), {}, main.locks)["model"], name)

    def test_nested_lease_reuses_parent_resources_without_touching_broker(self):
        resources = {"vram_mib": 17}
        with (mock.patch.dict(os.environ, {"ARTPIPE_BROKER_HELD": "1"}),
              mock.patch.object(broker_runner, "Broker") as create):
            with broker_runner.gpu({"resources": resources}, 0, None) as (lease, heartbeat, cancelled, result):
                self.assertEqual(lease, {"id": "sandbox-parent", "usage": resources})
                self.assertIsNot(lease["usage"], resources)
                self.assertEqual(result, {"ok": False})
                self.assertFalse(cancelled.is_set())
                self.assertIsNone(heartbeat({"unused": 1}))
            self.assertEqual(result, {"ok": True})
            with broker_runner.gpu({}, 0, None) as (lease, *_):
                self.assertEqual(lease["usage"], {})
        create.assert_not_called()

    def test_cancelled_waiter_cleans_queue_without_starting_lease(self):
        client = mock.Mock()
        client.submit.return_value = "request"
        client.claim.side_effect = [None, None, AssertionError("claim after cancellation")]
        client.queued.side_effect = [True, False]
        queued = mock.Mock()
        with (mock.patch.dict(os.environ, {"ARTPIPE_BROKER_HELD": "0"}),
              mock.patch.object(broker_runner, "Broker", return_value=client),
              mock.patch.object(broker_runner, "owner", return_value={"pid": 23}),
              mock.patch.object(broker_runner.time, "sleep") as sleep):
            with self.assertRaisesRegex(RuntimeError, "Queue job request cancelled"):
                with broker_runner.gpu({"model": "fixture"}, 2, None, queued):
                    self.fail("cancelled request entered a lease")
        queued.assert_called_once_with("request")
        sleep.assert_called_once_with(.25)
        client.cancel.assert_called_once_with("request")
        client.finish.assert_not_called()

    def test_lease_reports_heartbeat_failure_and_joins_before_finishing(self):
        client = mock.Mock(ttl=12)
        client.submit.return_value = "requested"
        client.claim.return_value = {"id": "requested"}
        stop, cancelled = mock.Mock(), mock.Mock()
        stop.wait.side_effect = [False, False]
        client.heartbeat.side_effect = [True, RuntimeError("x" * 510)]
        thread = mock.Mock()
        events = []

        def create_thread(target, daemon):
            self.assertTrue(daemon)
            thread.start.side_effect = target
            return thread

        thread.join.side_effect = lambda: events.append("join")
        client.finish.side_effect = lambda lease, result: events.append((lease, result))
        with (mock.patch.dict(os.environ, {"ARTPIPE_BROKER_HELD": "0"}),
              mock.patch.object(broker_runner, "Broker", return_value=client),
              mock.patch.object(broker_runner, "owner", return_value={"pid": 23}),
              mock.patch.object(gpu_admission, "physical_sample", return_value=None),
              mock.patch.object(broker_runner, "threading") as threads):
            threads.Event.side_effect = [stop, cancelled]
            threads.Thread.side_effect = create_thread
            with self.assertRaisesRegex(RuntimeError, "x{510}"):
                with broker_runner.gpu({"model": "fixture"}, 2, None) as (lease, heartbeat, flag, result):
                    self.assertEqual(result, {"ok": False})
                    self.assertIs(flag, cancelled)
                    heartbeat({"now": 1})
        self.assertEqual([call.args for call in stop.wait.call_args_list], [(4.,), (4.,)])
        cancelled.set.assert_called_once()
        stop.set.assert_called_once()
        self.assertEqual(events, ["join", ({"id": "requested"}, {"ok": False, "error": "x" * 500})])

    def test_caller_heartbeat_sets_cancellation_flag(self):
        client = mock.Mock(ttl=12)
        client.submit.return_value = "requested"
        client.claim.return_value = {"id": "requested"}
        client.heartbeat.return_value = True
        worker = mock.Mock()
        with (mock.patch.dict(os.environ, {"ARTPIPE_BROKER_HELD": "0"}),
              mock.patch.object(broker_runner, "Broker", return_value=client),
              mock.patch.object(broker_runner, "owner", return_value={"pid": 23}),
              mock.patch.object(broker_runner.threading, "Thread", return_value=worker)):
            with broker_runner.gpu({"model": "fixture"}, 2, None) as (lease, heartbeat, cancelled, result):
                self.assertFalse(cancelled.is_set())
                heartbeat({"peak_vram_mib": 1})
                self.assertTrue(cancelled.is_set())
        client.heartbeat.assert_called_once_with(lease, {"peak_vram_mib": 1})
        client.finish.assert_called_once_with(lease, {"ok": True})
        self.assertEqual(result, {"ok": True})

    def test_queue_cli_commands_forward_switches_and_record_read_samples(self):
        parser = argparse.ArgumentParser()
        commands = parser.add_subparsers(dest="action", required=True)
        broker_runner.add_parser(commands)
        self.assertIn("include terminal jobs", commands.choices["list"].format_help())
        client = mock.Mock(residency={"fixture": "warm"}, home=Path("/nowhere"))
        client.list.return_value = [{"id": "one"}]
        client.status.return_value = {"state": "queued"}
        client.cancel.return_value = True
        locks = mock.Mock(return_value=["lock"])
        with (mock.patch.object(broker_runner, "Broker", return_value=client),
              mock.patch.object(residency, "measure", return_value={"fixture": 17}) as measure):
            readings = broker_runner.command(parser.parse_args(["measure", "fixture"]), locks)
            listing = broker_runner.command(parser.parse_args(["list", "--all"]), locks)
            current = broker_runner.command(argparse.Namespace(action="status", id="one"), locks)
            cancelled = broker_runner.command(argparse.Namespace(action="cancel", id="one"), locks)
            broker_runner.command(argparse.Namespace(action="list"), locks)
        self.assertEqual(readings, {"ok": True, "model": "fixture", "reads": {"fixture": 17}})
        self.assertEqual(listing, {"ok": True, "jobs": [{"id": "one"}], "residency": {"fixture": "warm"}})
        self.assertEqual(current, {"ok": True, "state": "queued", "waiting_for": broker.WAIT_CARD})
        self.assertEqual(cancelled, {"ok": True, "id": "one", "cancelled": True})
        self.assertEqual([call.kwargs for call in client.list.call_args_list], [{"history": True}, {"history": False}])
        measure.assert_called_once_with("fixture", ["lock"])
        client.record_reads.assert_called_once_with({"fixture": 17})


class WantedCard(unittest.TestCase):
    def test_a_job_that_holds_or_awaits_the_card_counts_until_it_ends(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertFalse(broker.wanted(folder))                  # no queue yet
            queue = broker.Broker(folder)
            self.addCleanup(queue.close)
            self.assertFalse(broker.wanted(folder))
            key = queue.submit({"client": broker.owner()})
            self.assertTrue(broker.wanted(folder))
            queue.cancel(key)
            self.assertFalse(broker.wanted(folder))
            queue.path.write_bytes(b"not a queue")
            self.assertTrue(broker.wanted(folder))                   # unreadable: take a place first


class LockDiagnostics(unittest.TestCase):
    def test_process_identity_distinguishes_nested_names_and_zombies(self):
        stat_tail = ["S", *(str(value) for value in range(1, 20))]
        with mock.patch.object(Path, "read_text", return_value=f"42 (part) worker) {' '.join(stat_tail)}"):
            self.assertEqual(broker._stamp(42), "19")
        stat_tail[0] = "Z"
        with mock.patch.object(Path, "read_text", return_value=f"42 (worker) {' '.join(stat_tail)}"):
            self.assertEqual(broker._stamp(42), "dead")
        process = {"host": "local-test", "pid": 42, "birth": None}
        with (mock.patch.object(broker.socket, "gethostname", return_value="local-test"),
              mock.patch.object(broker.os, "kill") as kill,
              mock.patch.object(broker, "_stamp", return_value="dead")):
            self.assertIs(broker.owner_exited(process), True)
            kill.assert_called_once_with(42, 0)
            kill.side_effect = PermissionError
            self.assertIs(broker.owner_exited(process), False)

    def test_windows_process_handle_is_polled_without_sending_signals(self):
        import ctypes
        import ctypes.wintypes  # Load it before simulating os.name under the file audit hook.

        process = {"host": "local-test", "pid": 42, "birth": None}
        kernel = mock.Mock()
        with (mock.patch.object(broker.socket, "gethostname", return_value="local-test"),
              mock.patch.object(broker.os, "name", "nt"),
              mock.patch.object(ctypes, "windll", mock.Mock(kernel32=kernel), create=True)):
            kernel.OpenProcess.return_value = 45
            for status, expected in ((258, False), (0, True)):
                with self.subTest(status=status):
                    kernel.WaitForSingleObject.return_value = status
                    self.assertIs(broker.owner_exited(process), expected)
                    kernel.WaitForSingleObject.assert_called_with(45, 0)
                    kernel.CloseHandle.assert_called_with(45)
            kernel.OpenProcess.return_value = 0
            kernel.GetLastError.return_value = 87
            self.assertIs(broker.owner_exited(process), True)
            kernel.OpenProcess.return_value = 45
            kernel.WaitForSingleObject.return_value = 258
            with mock.patch.object(broker, "_windows_birth", return_value="different-start"):
                self.assertTrue(broker.owner_exited({**process, "birth": "old-start"}))

    def test_doctor_warns_only_over_ten_minutes(self):
        # An empty data folder: golden.json of a real installation adds a warning of its own on another host.
        with (tempfile.TemporaryDirectory() as home, mock.patch.object(main, "runtime_home", new=Path(home)),
              mock.patch("installation.Plan") as plan, mock.patch.object(main, "holder") as holder,
              mock.patch.object(main, "hardware_info", return_value={"devices": []}),
              mock.patch.object(main, "locks", return_value=[]),
              mock.patch.object(main.model_registry, "Registry") as registry,
              mock.patch.object(main.profiles, "licenses", return_value={})):
            registry.return_value.summary.return_value = {}
            plan.return_value.req = {"files": [], "nodes": set(), "server_flags": [], "server_packages": []}
            plan.return_value.storage_error.return_value = None
            plan.return_value.problems = []
            plan.return_value.report.return_value = {}
            for seconds in (0, 5, 599, 600, 601, 9000):
                holder.return_value = dict(held=True, pid=321, command="art run", held_s=seconds)
                result = main.doctor(False)
                self.assertTrue(result["ok"])
                self.assertEqual(result["render_lock"], holder.return_value)
                self.assertEqual(bool(result.get("warnings")), seconds > 600)

    def test_active_legacy_crashed_and_released_owners(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "render.lock"
            sidecar = path.with_suffix(".lock.owner.json")
            self.assertIsNone(render_lock.holder(path))
            for argv, command in ((["main.py", "run", "private brief"], "art run"),
                                  (["art", "comfy", "update", "--private"], "art comfy update"),
                                  (["custom.py", "private"], "custom.py")):
                with (self.subTest(command=command), mock.patch.object(sys, "argv", argv),
                      mock.patch.object(render_lock.time, "monotonic", return_value=100) as clock,
                      render_lock.file_lock(path)):
                    for seconds in (0, 599, 600, 601, 9000):
                        clock.return_value = 100 + seconds
                        self.assertEqual(render_lock.holder(path),
                                         dict(held=True, pid=os.getpid(), command=command, held_s=seconds))
                    self.assertNotIn("private", sidecar.read_text())
                self.assertFalse(sidecar.exists())
            with render_lock.file_lock(path, track=False):
                self.assertEqual(render_lock.holder(path), {"held": True})
                sidecar.write_text("{")
                self.assertEqual(render_lock.holder(path), {"held": True})
            self.assertIsNone(render_lock.holder(path))
            with self.assertRaisesRegex(RuntimeError, "cancelled"), render_lock.render_lock(path):
                raise RuntimeError("cancelled")
            self.assertFalse(sidecar.exists())
            self.assertIsNone(render_lock.holder(path))


class FakeComfy:
    PORT = 8188

    def __init__(self):
        self.state = "running"
        self.calls = []

    def prompt_state(self, prompt):
        self.calls.append(("inspect", prompt))
        if self.state == "offline":
            raise ConnectionError()
        return self.state, {}

    def api(self, path, body):
        self.calls.append((path, body))
        return {"cancelled": True}

    def queue(self):
        return {"running": 0, "pending": 0}


class BrokerTests(unittest.TestCase):
    def old_ticket(self, **record):
        key = self.queue.submit({})
        with self.queue._db(True) as db:
            db.execute("UPDATE jobs SET job=? WHERE id=?", (json.dumps(record), key))
        return key

    def test_cancel_uses_the_old_graph_root_even_when_the_manifest_is_shared(self):
        other = self.home / "other"
        other.mkdir(exist_ok=True)
        path = self.home / "output/artpipe/shared/manifest.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}")
        key = self.old_ticket(root=str(other), manifest=str(path))
        with mock.patch.object(broker.paths, "code_root", self.home):
            with self.assertRaisesRegex(ValueError, key):
                self.queue.cancel(key, checkout=self.home)
            self.assertTrue(self.queue.queued(key))
        with mock.patch.object(broker.paths, "code_root", other):
            self.assertTrue(self.queue.cancel(key, checkout=other))

    def test_cancel_accepts_a_recorded_root_without_a_remaining_manifest(self):
        key = self.old_ticket(root=str(ROOT), manifest="output/artpipe/no-longer-here/manifest.json")
        self.assertTrue(self.queue.cancel(key, checkout=ROOT))

    def test_cancel_refuses_an_unverifiable_owner_even_with_a_local_manifest(self):
        path = self.home / "output/artpipe/local/manifest.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}")
        with mock.patch.object(broker.paths, "code_root", self.home):
            for record in ({"manifest": str(path)}, {"resources": {"manifest": str(path)}},
                           {"root": ".", "manifest": str(path)}, {"root": str(self.home), "checkout": ""}):
                with self.subTest(record=record):
                    key = self.old_ticket(**record)
                    with self.assertRaisesRegex(ValueError, f"queue cancel {key} --other-project"):
                        self.queue.cancel(key, checkout=self.home)
                    self.assertTrue(self.queue.queued(key))

    def test_cancel_defaults_to_current_checkout_including_running_prompts(self):
        key = self.queue.submit({})
        lease = self.queue.claim("worker", 0, [])
        self.queue.heartbeat(lease, {"prompt_id": "running"})
        with mock.patch.object(broker.paths, "code_root", self.home):
            for kwargs in ({}, {"checkout": None}, {"checkout": ROOT}):
                with self.subTest(kwargs=kwargs), self.assertRaisesRegex(ValueError, key):
                    self.queue.cancel(key, **kwargs)
        self.assertEqual(self.server.calls, [])
        self.assertTrue(self.queue.cancel(key))
        self.assertEqual(self.server.calls, [("/api/jobs/running/cancel", {})])

    def test_cancel_override_needs_a_terminal_and_the_exact_ticket(self):
        for tty, reply in ((False, "exact"), (True, ""), (True, "prefix"), (True, "yes"), (True, "exact")):
            key = self.old_ticket()
            args = argparse.Namespace(action="cancel", id=key, other_project=True)
            answer = {"exact": key, "prefix": key[:8]}.get(reply, reply)
            with self.subTest(tty=tty, reply=reply), mock.patch.object(broker_runner, "Broker", return_value=self.queue), \
                    mock.patch("sys.stdin", io.StringIO(answer + "\n")), mock.patch("sys.stdout", io.StringIO()), \
                    mock.patch("sys.stderr", io.StringIO()):
                for stream in (sys.stdin, sys.stdout, sys.stderr):
                    stream.isatty = mock.Mock(return_value=tty)
                if tty and reply == "exact":
                    self.assertTrue(broker_runner.command(args, None)["cancelled"])
                    self.assertIn(key, sys.stderr.getvalue())
                    self.assertEqual(sys.stdout.getvalue(), "")
                else:
                    with self.assertRaisesRegex(ValueError, key):
                        broker_runner.command(args, None)
                    self.assertTrue(self.queue.queued(key))

    def test_cancel_checks_checkout_before_touching_the_ticket(self):
        queue = self.queue
        ticket = queue.submit({"resources": {}})
        with self.assertRaisesRegex(ValueError, "ownership could not be verified"):
            queue.cancel(ticket, checkout=self.home / "another-project")
        self.assertEqual(queue.status(ticket)["state"], "queued")
        self.assertTrue(queue.cancel(ticket, checkout=ROOT))

    @classmethod
    def setUpClass(cls):
        tmp = ROOT / "data/artpipe/tmp"
        tmp.mkdir(parents=True, exist_ok=True)
        folder = tempfile.TemporaryDirectory(dir=tmp)
        cls.addClassCleanup(folder.cleanup)
        cls.home = Path(folder.name)

    def setUp(self):
        self.now = 100.0
        self.server = FakeComfy()
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(mock.patch.object(broker.paths, "runtime_home", self.home))
        stack.enter_context(mock.patch.dict(os.environ, COLUMNS="80", LINES="24"))
        stack.enter_context(mock.patch.object(residency, "observe", return_value=None))
        stack.enter_context(mock.patch("host_info._physical_ram_mib", return_value=64000))
        stack.enter_context(mock.patch.object(comfy_server, "api", side_effect=AssertionError("live API")))
        if not self._testMethodName.startswith("test_legacy"):
            # Only the legacy boundary tests need kernel locks. Preserve mutual exclusion per lock file.
            held = set()

            @contextlib.contextmanager
            def lock(path, *, blocking=True):
                name = Path(path).name
                if name != "admit.lock":
                    self.assertFalse(blocking)
                if name in held:
                    raise BlockingIOError()
                held.add(name)
                try:
                    yield path
                finally:
                    held.discard(name)

            stack.enter_context(mock.patch.object(broker, "file_lock", lock))
        if self._testMethodName != "test_reopen":
            # Exercise real SQL but avoid fsync per heartbeat in scheduler tests.
            connect = sqlite3.connect
            uri = "file:artpipe-broker?mode=memory&cache=shared"
            stack.enter_context(contextlib.closing(connect(uri, uri=True)))
            stack.enter_context(mock.patch.object(sqlite3, "connect", lambda path, **kw:
                                                  connect(uri, **{**kw, "uri": True})))
        self.queue = self.open()

    def open(self):
        queue = broker.Broker(clock=lambda: self.now, ttl=10, server=self.server)
        self.addCleanup(queue.close)
        return queue

    def test_reopen(self):
        key = self.queue.submit({"model": "tiny"})
        self.assertEqual(broker.positions(self.home, [key, "missing"]), {
            key: {"id": key, "state": "queued", "waiting_for": broker.WAIT_CARD, "position": 1, "active": 0, "queued": 1,
                  "order": "aged_fifo", "wait": {"seconds": [0, 0], "samples": 0, "source": "dispatch"},
                  "duration": {"seconds": "unknown", "samples": 0}},
            "missing": {"id": "missing", "state": "unknown"},
        })
        missing_home = self.home / "not-created"
        self.assertEqual(broker.positions(missing_home, [key]), {key: {"id": key, "state": "unavailable"}})
        self.assertEqual(self.queue.path, self.home / "data/artpipe/broker.sqlite3")
        fresh = self.open()
        lease = fresh.claim("worker", 1, [])
        self.assertEqual(lease["id"], key)
        self.assertNotIn("token", fresh.status(key))
        fresh.finish(lease, {"ok": True, "sha": "digest"})
        row = self.open().status(key)
        self.assertEqual((row["attempts"], row["priority"], row["result"]["sha"]), (1, broker.CALLER_PRIORITY, "digest"))
        self.assertNotIn("token", row)

    def test_queue_snapshots_report_holder_and_estimate_when_known(self):
        active = self.queue.submit({"resources": {"seconds": 60}})
        lease = self.queue.claim("worker", 1, [])
        first = self.queue.submit({"resources": {"seconds": 20}}, priority=3)
        second = self.queue.submit({})
        last = self.queue.submit({})
        lock = {"held": True, "pid": broker.owner()["pid"]}
        with (mock.patch.object(broker, "holder", return_value=lock),
              mock.patch.object(broker.time, "time", return_value=self.now + 10)):
            rows = broker.positions(self.home, [first, second, last])
            self.assertEqual(rows[first]["wait"], {"seconds": [50, 50], "samples": 0, "source": "declared"})
            self.assertEqual(rows[second]["wait"]["seconds"], [70, 70])
            self.assertEqual(rows[second]["position"], 2)
            self.assertEqual(rows[last]["lock_holder_job_id"], active)
            self.assertEqual(rows[last]["wait"]["seconds"], "unknown")
            self.assertTrue(self.queue.queued(second))
        with mock.patch.object(broker, "holder", return_value={"held": True}):
            row = broker.positions(self.home, [first])[first]
            self.assertNotIn("lock_holder_job_id", row)
            self.assertEqual(row["wait"]["seconds"], "unknown")
        self.queue.finish(lease, {"ok": True})

    def test_eta_uses_completed_service_and_conditions_on_holder_elapsed(self):
        q = self.queue
        job = {"model": "tiny", "shape": {"width": 64, "steps": 3}}
        for sec in (10, 15, 20, 25, 30):
            q.submit(job)
            lease = q.claim("worker", None, [])
            self.now += sec
            q.ttl = 60
            if sec == 10:
                # Renew the initial fixture lease before advancing past its deadline.
                self.now -= sec
                q.heartbeat(lease, {})
                self.now += sec
            q.finish(lease, {"ok": True})
            self.now += 300  # Queue and idle time are not service samples.
        running = q.submit(job)
        lease = q.claim("worker", None, [])
        target = q.submit(dict(job, shape={"width": 128, "steps": 3}))
        with (mock.patch.object(broker, "holder", return_value={"pid": os.getpid()}),
              mock.patch.object(broker.time, "time", return_value=self.now + 17)):
            row = broker.positions(self.home, [target])[target]
        self.assertEqual(row["lock_holder_job_id"], running)
        self.assertEqual(row["holder_elapsed_seconds"], 17)
        self.assertEqual(row["wait"], {"seconds": [2.4, 16.2], "samples": 3,
                                        "source": "completed_leases"})
        self.assertEqual(row["duration"], {"seconds": "unknown", "samples": 0})
        q.finish(lease, {"ok": True})

    def test_submit_validates_resources_and_scheduler_limits(self):
        q = self.queue
        for job, priority, diagnostic in (
            ({}, True, "^priority must be an integer$"),
            ({"resources": []}, 0, "^Job and resources must be JSON objects$"),
            ({"resources": {"vram_mib": -1}}, 0, "^vram_mib must be a nonnegative number$"),
        ):
            with self.subTest(job=job, priority=priority), self.assertRaisesRegex(ValueError, diagnostic):
                q.submit(job, priority)
        self.assertEqual(q.list(), [])

    def test_queue_listing_projects_residency_and_prunes_departed_clients(self):
        q = self.queue
        key = q.submit({"client": broker.owner()})
        snapshot = {"source": "server_mappings", "models": [], "files": {"synthetic": 1234567}}
        with (mock.patch.object(residency, "observe", return_value=snapshot),
              mock.patch.object(broker, "owner_exited", return_value=True),
              mock.patch.object(q, "_db", wraps=q._db) as db):
            rows = q.list(history=True)
            self.assertEqual((rows[0]["id"], rows[0]["state"]), (key, "cancelled"))
            self.assertEqual(q.residency, {"source": "server_mappings", "models": [],
                                           "file_rss_mib": {"synthetic": 1.18}})
            self.assertIn(mock.call(True), db.call_args_list)  # The prune writes under an immediate transaction.
        self.assertEqual(self.server.calls, [])

    def test_recovery_guards_one_live_prompt_and_publishes_final_error(self):
        q = self.queue
        key = q.submit({"manifest": "fake-run", "port": self.server.PORT})
        lease = q.claim("worker", 6, [])
        q.heartbeat(lease, {"prompt_id": "queued-prompt"})
        q.close()
        other = self.open()
        self.assertIsNone(other.claim("another", 6, []))
        self.assertEqual(self.server.calls, [])
        self.now += 11
        self.server.PORT = 8190
        self.assertTrue(other._try_lock())
        try:
            self.assertIs(other.recover_locked(), False)
        finally:
            other.close()
        self.assertEqual(self.server.calls, [])
        self.server.PORT = FakeComfy.PORT
        with mock.patch.object(other, "_db", wraps=other._db) as db:
            self.assertEqual(other.status(key)["state"], "waiting")
            self.assertIn(mock.call(True), db.call_args_list)
        next_job = q.submit({"model": "other"})
        self.server.state = "offline"
        self.assertIsNone(other.claim("another", 6, []))
        self.assertTrue(q.queued(next_job))
        self.server.state = "success"
        with (mock.patch.object(self.server, "queue", return_value={"running": 1}),
              mock.patch("comfy_reconcile.reconcile") as reconcile):
            self.assertEqual(other.status(key)["state"], "waiting")
            self.assertIsNone(other.claim("another", 6, []))
            self.assertTrue(q.queued(next_job))
            reconcile.assert_not_called()
        with mock.patch("comfy_reconcile.reconcile", side_effect=ValueError("fixture output missing")):
            row = other.status(key)
            self.assertEqual(row["state"], "failed")
            self.assertEqual(row["result"], {"error": "fixture output missing", "prompt_id": "queued-prompt"})
            self.assertFalse(other.cancel(key))

    def test_job_transaction_respects_bound_clients_and_cancel_state(self):
        q = self.queue
        client = broker.owner()
        queued = q.submit({"client": client, "model": "bound"})
        fallback = q.submit({"model": "generic"})
        self.assertIsNone(q.claim("generic", 5, []))
        with mock.patch.object(broker, "owner_exited", side_effect=lambda owner: owner == client):
            lease = q.claim("generic", 5, [])
        self.assertEqual(lease["id"], fallback)
        self.assertEqual(q.status(queued)["state"], "cancelled")
        q.heartbeat(lease, {"prompt_id": "done"})
        with mock.patch.object(q, "_db", wraps=q._db) as db:
            self.assertTrue(q.cancel(fallback))
            self.assertEqual(db.call_args_list, [mock.call(True), mock.call(True)])
        q.finish(lease, {"ok": True, "output": "result.png"})
        self.assertEqual(q.status(fallback)["state"], "succeeded")
        self.assertFalse(q.cancel(fallback))

    def test_expired_nomination_parks_bound_ticket_until_its_client_polls(self):
        q, other = self.queue, self.open()
        low = q.submit({"client": broker.owner()})
        high = other.submit({"client": broker.owner()}, priority=3)
        waiter = {"name": "runner", "job_id": low}
        self.assertIsNone(q.claim(waiter, 4, []))
        self.now += broker.HANDOFF_SECONDS
        lease = q.claim(waiter, 4, [])
        self.assertEqual(lease["id"], low)
        self.assertEqual(other.status(high)["state"], "parked")
        # Clients from before tickets existed treat any state but 'queued' as cancelled.
        with q._db() as db:
            self.assertEqual(db.execute("SELECT state FROM jobs WHERE id=?", (high,)).fetchone()[0], "queued")
        self.assertTrue(other.queued(high))
        self.assertEqual([row["state"] for row in other.list() if row["id"] == high], ["parked"])
        q.finish(lease, {"ok": True})
        resumed = other.claim({"name": "resumed", "job_id": high}, 4, [])
        self.assertEqual(resumed["id"], high)
        self.assertEqual(resumed["submitted"], 100)
        other.finish(resumed, {"ok": True})

    def test_runner_wait_and_lease_renewal_use_simulated_time(self):
        q = self.queue
        claim = q.claim
        queued = []
        claims = 0

        def advance(seconds):
            self.assertEqual(self.now, 100, "a single claim retry was expected")
            self.now += seconds

        def try_claim(*args):
            nonlocal claims
            claims += 1
            self.assertLessEqual(claims, 2, "claim retry did not advance the simulated clock")
            return None if self.now == 100 else claim(*args)

        with (mock.patch.object(broker_runner, "Broker", return_value=q),
              mock.patch.object(q, "claim", side_effect=try_claim),
              mock.patch.object(broker_runner, "time") as clock,
              mock.patch.object(broker_runner, "threading") as threads):
            clock.sleep.side_effect = advance
            stopped, cancelled = mock.Mock(), mock.Mock()
            threads.Event.side_effect = [stopped, cancelled]
            stopped.wait.side_effect = [False, True]
            threads.Thread.side_effect = lambda target, daemon: mock.Mock(start=target)
            with mock.patch.object(q, "heartbeat", wraps=q.heartbeat) as renew:
                with broker_runner.gpu({"model": "a"}, 3, lambda: 128, queued.append) as lease_info:
                    lease, heartbeat, _, _ = lease_info
                    self.assertEqual(queued, [lease["id"]])
                    self.assertGreater(self.now, 100)
                    renew.assert_called_once_with(lease, {})
                    heartbeat({"peak_vram_mib": 19})
                row = q.status(lease["id"])
                self.assertEqual((row["state"], row["usage"]["peak_vram_mib"]), ("succeeded", 19))
            stopped.set.assert_called_once()
            self.assertFalse(self.server.calls)

    def test_grouped_bench_case_releases_lock_and_hands_off_to_lower_priority_waiter(self):
        q, rival = self.queue, self.open()
        first = q.submit({"client": broker.owner()}, 1)
        lease = q.claim({"name": "bench", "job_id": first}, None, [])
        q.finish(lease, {"ok": True})
        self.assertIsNone(q._lock)
        waiting = rival.submit({"client": broker.owner()}, -1)
        self.now += broker.AGE_FIRST
        next_case = q.submit({"client": broker.owner()}, 1)
        self.assertIsNone(q.claim({"name": "bench", "job_id": next_case}, None, []))
        lease = rival.claim({"name": "other", "job_id": waiting}, None, [])
        self.assertEqual(lease["id"], waiting)
        rival.finish(lease, {"ok": True})
        lease = q.claim({"name": "bench", "job_id": next_case}, None, [])
        self.assertEqual(lease["id"], next_case)
        q.finish(lease, {"ok": True})

    def test_rank_ignores_residency_and_fit_diagnostics(self):
        q = self.queue
        large = q.submit({"model": "B", "resources": {"vram_mib": 12, "ram_mib": 90,
                                                      "method": "offload", "slowdown": 3}})
        first = q.submit({"model": "B", "resources": {"vram_mib": 5}})
        other = q.submit({"model": "A", "resources": {"vram_mib": 5}})
        second = q.submit({"model": "B", "resources": {"vram_mib": 8}})
        urgent = q.submit({"model": "C", "resources": {"vram_mib": 15}}, 3)
        late = q.submit({"model": "A"}, -1)
        for expected, warm in [(urgent, ["A"]), (large, ["A"]), (first, []),
                               (other, None), (second, []), (late, [])]:
            lease = q.claim("worker", 10, warm)
            self.assertEqual(lease["id"], expected)
            if expected == large:
                self.assertEqual(lease["usage"]["vram_gap_mib"], 2)
                self.assertEqual(lease["job"]["resources"]["slowdown"], 3)
            q.finish(lease, {"ok": True})
            self.now += 1
        self.assertIsNone(q.claim("empty", 10, []))

    def test_admission_rejects_impossible_worker_budget_and_parks_measured_graph(self):
        import gpu_admission

        q = self.queue
        with self.assertRaisesRegex(gpu_admission.InsufficientVRAM, "8250 MiB.*8192 MiB"):
            q.submit({"resources": {"vram_mib": 8250, "hard_limit": True},
                      "device_capacity": {"total_vram_mib": 8192}})
        capacity = gpu_admission.graph_capacity({"type": "cuda", "vram_total": 8192 * 2**20,
                                                 "vram_free": 1024 * 2**20, "torch_vram_total": 6000 * 2**20})
        key = q.submit({"resources": {"vram_mib": 7000, "source": "measured_cold"},
                        "client": broker.owner()})
        waiter = {"name": "graph", "job_id": key}
        self.assertIsNone(q.claim(waiter, capacity, []))
        blocked = q.status(key)
        self.assertEqual(blocked["state"], "blocked")
        self.assertEqual(blocked["usage"]["required_vram_mib"], 7256)
        self.assertEqual(blocked["usage"]["available_vram_mib"], 7024)
        estimate = q.submit({"resources": {"vram_mib": 10000, "source": "weight_bytes"}})
        lease = q.claim("probe", capacity, [])
        self.assertEqual(lease["id"], estimate)
        self.assertFalse(lease["usage"]["vram_measured"])
        q.finish(lease, {"ok": True})
        lease = q.claim(waiter, {**capacity, "available_vram_mib": 7500}, [])
        self.assertEqual(lease["submitted"], blocked["submitted"])
        q.finish(lease, {"ok": True})

    def test_capacity_blocked_runner_rejoins_handoff_at_its_original_age(self):
        q, other = self.queue, self.open()
        waiter = {"name": "graph", "job_id": q.submit({
            "resources": {"vram_mib": 12099, "source": "measured_cold", "observed_graph": True},
            "client": broker.owner(),
        })}
        # 299 MiB short. A gap within the 256 MiB margin would not hold back a graph that ran here before.
        low = {"total_vram_mib": 15879, "available_vram_mib": 11800, "cache_released": True}
        high = {**low, "available_vram_mib": 14036}
        self.assertIsNone(q.claim(waiter, low, []))
        self.now += broker.AGE_FIRST
        newer = [{"name": "other", "job_id": other.submit({"client": broker.owner()}, 3)} for _ in range(2)]
        current = other.claim(newer[0], lambda: low, [])
        self.assertEqual(current["id"], newer[0]["job_id"])
        other.finish(current, {"ok": True})
        self.assertIsNone(other.claim(newer[1], lambda: high, []))
        self.assertEqual(q.status(waiter["job_id"])["state"], "queued")
        lease = q.claim(waiter, high, [])
        self.assertEqual((lease["id"], lease["submitted"], lease["attempts"]), (waiter["job_id"], 100, 1))
        q.finish(lease, {"ok": True})
        final = other.claim(newer[1], high, [])
        self.assertEqual(final["id"], newer[1]["job_id"])
        other.finish(final, {"ok": True})

    def test_memory_wait_does_not_probe_again_ahead_of_a_ready_smaller_job(self):
        q, other = self.queue, self.open()
        old = q.submit({"client": broker.owner(), "resources": {"vram_mib": 15038, "hard_limit": True}})
        waiter = {"name": "old", "job_id": old}
        low = {"total_vram_mib": 16303, "available_vram_mib": 13767}
        self.assertIsNone(q.claim(waiter, lambda: low, []))
        self.now += broker.AGE_FIRST
        small = other.submit({"client": broker.owner(), "resources": {"vram_mib": 10400, "hard_limit": True}})
        probe = mock.Mock(return_value=low)
        self.assertIsNone(q.claim(waiter, probe, []))
        probe.assert_not_called()
        lease = other.claim({"name": "small", "job_id": small}, lambda: low, [])
        self.assertEqual(lease["id"], small)
        other.finish(lease, {"ok": True})
        lease = q.claim(waiter, lambda: {**low, "available_vram_mib": 15200}, [])
        self.assertEqual(lease["id"], old)
        q.finish(lease, {"ok": True})

    def test_graph_peak_is_separate_from_the_successful_start_floor(self):
        resources = {"vram_mib": 14782, "source": "measured_cold", "observed_graph": True,
                     "successful_start_mib": 14480}
        job = {"lane": "main", "resources": resources}
        capacity = {"total_vram_mib": 16303, "free_vram_mib": 13767, "available_vram_mib": 13767}
        fit = gpu_admission.fit(job, capacity)
        self.assertEqual((fit["observed_peak_mib"], fit["required_vram_mib"]), (14782, 14480))
        self.assertFalse(fit["fits_vram"])
        self.assertTrue(gpu_admission.fit(job, dict(capacity, cache_released=True))["fits_vram"])
        self.assertIn("blocked_reason", gpu_admission.fit({"resources": resources}, capacity))
        impossible = {"resources": {"vram_mib": 16500, "source": "measured_cold", "observed_graph": True}}
        self.assertEqual(gpu_admission.fit(impossible, dict(capacity, cache_released=True))["blocked_reason"],
                         "exceeds_total_vram")

    def test_capacity_retry_requires_current_evidence_and_yields_if_still_short(self):
        q, other = self.queue, self.open()
        key = q.submit({"resources": {"vram_mib": 4000, "hard_limit": True}, "client": broker.owner()})
        waiter = {"name": "direct", "job_id": key}
        low = {"total_vram_mib": 8192, "available_vram_mib": 3900}
        self.assertIsNone(q.claim(waiter, low, []))
        next_job = other.submit({})
        lease = other.claim("worker", None, [])
        self.assertEqual(lease["id"], next_job)
        next_job = other.submit({})
        other.finish(lease, {"ok": True})
        self.assertIsNone(q.claim(waiter, None, []))
        self.assertEqual(q.status(key)["usage"]["available_vram_mib"], 3900)
        lease = other.claim("worker", None, [])
        self.assertEqual(lease["id"], next_job)
        other.finish(lease, {"ok": True})

    def test_dead_capacity_waiter_has_a_terminal_reason(self):
        q = self.queue
        key = q.submit({"resources": {"vram_mib": 4000, "hard_limit": True}, "client": broker.owner()})
        self.assertIsNone(q.claim({"name": "runner", "job_id": key},
                                  {"total_vram_mib": 8192, "available_vram_mib": 3900}, []))
        with mock.patch.object(broker, "owner_exited", return_value=True):
            result = q.status(key)
        self.assertEqual(result["state"], "cancelled")
        self.assertEqual(result["result"]["reason"], "client_exited")
        self.assertEqual(broker.positions(self.home, [key])[key]["reason"], "client_exited")

    def test_the_wait_of_a_warm_helper_is_told_to_the_step_it_works_for(self):
        q = self.queue
        for scope, told in (("run/find", True), (None, False)):
            ticket = q.submit({"model": "test", **({"step_scope": scope} if scope else {})}, 1)
            with mock.patch.object(broker_runner, "Broker", return_value=q):
                with broker_runner.gpu({"model": "test"}, 1, None, ticket=ticket) as (_, _, _, result):
                    self.assertEqual("step_wait" in result, told)
            if scope:
                self.assertGreaterEqual(q.step_leases(scope)[0]["step_wait"], 0)

    def test_model_weights_warm_before_ticket_exists(self):
        q = self.queue
        weights = (self.home / "model.safetensors",)

        def warm(paths):
            self.assertEqual(paths, weights)
            self.assertEqual(q.list(), [])
            return 0

        with (mock.patch.object(broker_runner, "Broker", return_value=q),
              mock.patch("weight_cache.warm", side_effect=warm) as read):
            with broker_runner.gpu({"model": "test"}, 1, None, warm_weights=weights) as (lease, *_):
                read.assert_called_once_with(weights)
                self.assertEqual(lease["job"]["weight_cache"]["read_bytes"], 0)

    def test_fault_pauses_queue_and_quarantines_the_configuration(self):
        from comfy_sandbox import FIRST_RUN_ENV, requires_probe

        q = self.queue
        graph = {"gpu_model_key": "model", "gpu_config_key": "config"}
        with mock.patch.dict(os.environ, {FIRST_RUN_ENV: "0"}):
            self.assertFalse(requires_probe(q.graph_evidence("model", "config")))
        with mock.patch.dict(os.environ, {FIRST_RUN_ENV: "1"}):
            self.assertTrue(requires_probe(q.graph_evidence("model", "config")))
        key = q.submit(graph)
        lease = q.claim("sandbox", None, [])
        q.finish(lease, {"ok": True, "cold_peak_mib": 2800})
        self.assertFalse(requires_probe(q.graph_evidence("model", "config")))
        self.assertFalse(requires_probe(q.graph_evidence("model", "other-config")))
        key = q.submit(graph)
        lease = q.claim("sandbox", None, [])
        self.assertEqual(lease["id"], key)
        q.finish(lease, {"ok": False, "device_fault": "illegal memory access"})
        pending = q.submit({})
        with mock.patch.object(self.server, "api", side_effect=ConnectionError):
            self.assertIsNone(q.claim("worker", None, []))
        self.assertTrue(q.queued(pending))
        self.assertEqual(q.graph_evidence("model", "config"),
                         {"measured": True, "peak": 2800, "fault": "illegal memory access"})
        self.assertTrue(requires_probe(q.graph_evidence("model", "config")))
        stats = {"system": {"argv": ["main.py"], "pytorch_version": "fixture"}, "devices": [{}]}
        with mock.patch.object(self.server, "api", return_value=stats):
            lease = q.claim("worker", None, [])
        self.assertEqual(lease["id"], pending)
        q.finish(lease, {"ok": True})

    def test_sandbox_child_must_exit_before_next_grant(self):
        q = self.queue
        q.submit({})
        lease = q.claim("sandbox", None, [])
        q.heartbeat(lease, {"sandbox_child": broker.owner()})
        q.finish(lease, {"ok": False})
        pending = q.submit({})
        self.assertIsNone(q.claim("next", None, []))
        with mock.patch.object(broker, "owner_exited", side_effect=lambda process: process is not None):
            lease = q.claim("next", None, [])
        self.assertEqual(lease["id"], pending)
        q.finish(lease, {"ok": True})

    def test_out_of_memory_retries_on_release_timeout_or_capacity_change(self):
        q = self.queue
        capacity = {"total_vram_mib": 8192, "available_vram_mib": 7680}
        for wake in ("release", "cancel", "timeout", "capacity"):
            with self.subTest(wake=wake):
                worker = {"name": "graph", "job_id": q.submit({"client": broker.owner()})}
                lease = q.claim(worker, capacity, [])
                q.heartbeat(lease, {"prompt_id": "failed"})
                q.finish(lease, {"retry_capacity": [8192, 7680]})
                self.assertIsNone(q.claim(worker, capacity, []))
                key = worker["job_id"]
                parked = q.status(key)
                self.assertEqual(parked["state"], "parked")
                self.assertEqual(parked["usage"]["blocked_reason"], "out_of_memory_after_retry")
                self.assertNotIn("prompt_id", parked)
                self.assertEqual(broker.positions(self.home, [key])[key]["state"], "parked")
                available = capacity
                if wake in ("release", "cancel"):
                    other = q.submit({})
                    newcomer = q.claim("worker", capacity, [])
                    self.assertEqual(newcomer["id"], other)
                    if wake == "cancel":
                        self.assertTrue(q.cancel(other))
                        with self.assertRaises(broker.StaleLease):
                            q.finish(newcomer, {"ok": True})
                    else:
                        q.finish(newcomer, {"ok": True})
                elif wake == "timeout":
                    self.now += broker.OOM_RETRY_SECONDS
                else:
                    available = {**capacity, "available_vram_mib": 7808}
                resumed = q.claim(worker, available, [])
                self.assertEqual(resumed["submitted"], lease["submitted"])
                self.assertEqual(resumed["attempts"], 2)
                q.finish(resumed, {"ok": True})

    def test_legacy_caller_priorities_rank_ahead_of_background_bench(self):
        q = self.queue
        bench = q.submit({}, 1)
        legacy = q.submit({})
        missing = q.submit({})
        explicit_zero = q.submit({}, 0)
        with q._db(True) as db:
            db.execute("UPDATE jobs SET priority=0 WHERE id=?", (legacy,))
            db.execute("UPDATE jobs SET priority=NULL WHERE id=?", (missing,))
        with mock.patch.object(broker.time, "time", return_value=self.now):
            rows = broker.positions(self.home, [bench, legacy, missing, explicit_zero])
        order = (legacy, missing, bench, explicit_zero)
        self.assertEqual([rows[key]["position"] for key in order], [1, 2, 3, 4])
        self.assertLess(broker.rank({"seq": 0, "submitted": self.now}, self.now),
                        broker.rank({"seq": 0, "submitted": self.now, "priority": 1}, self.now))
        for key in order:
            lease = q.claim("worker", None, [])
            self.assertEqual(lease["id"], key)
            q.finish(lease, {"ok": True})

    def test_graph_runner_frees_once_then_parks_after_second_oom(self):
        entry, result = {}, {}
        count = 0

        def fail():
            nonlocal count
            count += 1
            entry.update(prompt_id=str(count), diagnosis={"cause": "cuda_oom"})
            raise RuntimeError("CUDA out of memory")

        free, heartbeat = mock.Mock(return_value=True), mock.Mock()
        main.render_with_cold_retry(fail, free, entry, heartbeat, result, [8192, 7680])
        free.assert_called_once_with()
        self.assertEqual(heartbeat.call_args_list, [mock.call({"prompt_completed": True})] * 2)
        self.assertEqual([item["prompt_id"] for item in entry["oom_attempts"]], ["1", "2"])
        self.assertEqual(result, {"retry_capacity": [8192, 7680]})

    def test_server_disconnect_detects_only_new_device_fault_log_entries(self):
        log = self.home / "simulated-comfy.log"
        log.write_text("Earlier CUDA illegal memory access\n")
        result = {}

        def offline():
            raise ConnectionError("server offline")

        with self.assertRaises(ConnectionError):
            main.render_with_cold_retry(offline, None, {}, None, result, [], fault_log=log)
        self.assertEqual(result, {})

        def crash():
            with log.open("a") as stream:
                stream.write("GPU MMU fault during prompt\n")
            offline()

        with self.assertRaises(ConnectionError):
            main.render_with_cold_retry(crash, None, {}, None, result, [], fault_log=log)
        self.assertEqual(result, {"device_fault": "MMU fault"})

    def test_cold_peak_ignores_torch_growth_when_device_use_did_not_move(self):
        # Measured RealESRGAN run: device use stayed at 4644 MiB, torch grew 10 -> 113 MiB.
        for entry, expected in (
                ({"inflight_memory_samples": 6, "initial_vram_mib": 4644, "peak_vram_mib": 4644,
                  "initial_torch_vram_mib": 10, "peak_torch_vram_mib": 113}, None),
                ({"inflight_memory_samples": 2, "initial_vram_mib": 700, "peak_vram_mib": 2900}, 2200),
                ({"memory_samples": 2, "initial_vram_mib": 700, "peak_vram_mib": 2900}, None),
                ({"inflight_memory_samples": 3, "initial_vram_mib": 700, "peak_vram_mib": 700,
                  "initial_torch_vram_mib": 5, "peak_torch_vram_mib": 5}, None)):
            result = {}
            main.record_cold_peak(dict(entry, clean_start=True), result)
            self.assertEqual(result.get("cold_peak_mib"), expected)

    def test_first_graph_uses_probe_then_the_same_model_runs_on_main(self):
        from contextlib import nullcontext
        import comfy_sandbox

        stats = {"system": {}, "devices": [{"name": "stand-in", "type": "cuda",
                                             "vram_total": 8192 * 2**20, "vram_free": 7500 * 2**20}]}

        def render(_graph, entry, *_args, **kwargs):
            entry.update(memory_samples=2, inflight_memory_samples=1, initial_vram_mib=700, peak_vram_mib=2900)

        for first_run, model in (("1", "opt-in"), ("0", "default")):
            with self.subTest(first_run=first_run):
                q = self.queue
                dest = self.home / ("take-" + model)
                dest.mkdir(exist_ok=True)
                graph = {"1": {"class_type": "Sample", "inputs": {"width": 64}}}
                private = mock.Mock()
                private.api.side_effect = [stats, {"Sample": {}}]
                with (mock.patch.dict(os.environ, {comfy_sandbox.FIRST_RUN_ENV: first_run}),
                      mock.patch.object(main, "runtime_home", self.home),
                      mock.patch.object(main.comfy_server, "LOCAL", True),
                      mock.patch.object(main, "Broker", return_value=q),
                      mock.patch.object(main.broker_runner, "Broker", return_value=q),
                      mock.patch.object(main.broker_runner, "estimate",
                                        side_effect=lambda *_: {"model": model, "resources": {}}),
                      mock.patch.object(main, "api", return_value=stats),
                      mock.patch.object(main, "event"),
                      mock.patch.object(main, "free_idle_comfy", return_value=stats) as freed,
                      mock.patch.object(main, "prompt_on", side_effect=render) as prompt,
                      mock.patch.object(comfy_sandbox, "probe_lane",
                                        return_value=nullcontext((private, float("inf")))) as probe):
                    for _ in range(2):
                        main.submit(graph, {}, dest, lambda: None, None, {"kind": "comfygraph"}, "take.json", 2)
                if first_run == "1":
                    probe.assert_called_once()
                    freed.assert_not_called()
                    self.assertIs(prompt.call_args_list[0].kwargs["server"], private)
                else:
                    # Unmeasured graphs run on the main server after /free and record a cold peak.
                    probe.assert_not_called()
                    freed.assert_called_once()
                    self.assertFalse(prompt.call_args_list[0].kwargs)
                self.assertFalse(prompt.call_args_list[1].kwargs)
                with q._db() as db:
                    peaks = [row[0] for row in db.execute("SELECT peak FROM gpu_facts")]
                self.assertIn(2200, peaks)

    def test_async_admission_rechecks_physical_memory_after_idle_unload(self):
        mib = 2**20
        device = {"name": "cuda:0 fixture : cudaMallocAsync", "type": "cuda",
                  "vram_total": 8192*mib, "vram_free": 1028*mib,
                  "torch_vram_total": 32*mib, "torch_vram_free": 4*mib}
        self.assertEqual(gpu_admission.graph_capacity(device)["available_vram_mib"], 1024)
        stats = {"system": {}, "devices": [device]}
        q, graph = self.queue, {"1": {"class_type": "Sample", "inputs": {"width": 64}}}
        step, job = {"kind": "comfygraph"}, {"model": "async-test", "resources": {}}
        model, config = comfy_sandbox.graph_keys(job, step, graph, device, stats["system"])
        q.submit({"gpu_model_key": model, "gpu_config_key": config, "gpu_peak_key": "verified-clean-v1/" + config,
                  "lane": "main"})
        lease = q.claim("seed", {"free_vram_mib": 7400}, [])
        q.finish(lease, {"ok": True, "cold_peak_mib": 7200})

        def unload():
            device["vram_free"] = 7304*mib
            return True

        with (mock.patch.object(main, "runtime_home", self.home),
              mock.patch.object(main.comfy_server, "LOCAL", True),
              mock.patch.object(main, "Broker", return_value=q),
              mock.patch.object(main.broker_runner, "Broker", return_value=q),
              mock.patch.object(main.broker_runner, "estimate", return_value=job),
              mock.patch.object(main, "api", return_value=stats),
              mock.patch.object(main, "event"),
              mock.patch.object(main, "admission_unload_comfy", side_effect=unload) as freed,
              mock.patch.object(main, "prompt_on") as prompt):
            entry = {}
            main.submit(graph, entry, self.home / "async", lambda: None, None, step, "take.json", 2)
        freed.assert_called_once_with()
        prompt.assert_called_once()
        self.assertEqual(entry["fit"]["available_vram_mib"], 7300)
        self.assertEqual(entry["fit"]["required_vram_mib"], 7300)
        self.assertEqual(entry["fit"]["observed_peak_mib"], 7200)

    def test_async_admission_only_credits_a_live_matching_graph(self):
        import comfy_sandbox

        mib = 2**20
        device = {"name": "cuda:0 fixture : cudaMallocAsync", "type": "cuda",
                  "vram_total": 8192*mib, "vram_free": 1024*mib}
        stats = {"system": {}, "devices": [device]}
        q, graph = self.queue, {"1": {"class_type": "Sample", "inputs": {"width": 64}}}
        step, job = {"kind": "comfygraph"}, {"model": "test", "resources": {}, "weights": {"weight": 1}}
        model, config = comfy_sandbox.graph_keys(job, step, graph, device, stats["system"])
        prior = dict(job, gpu_model_key=model, gpu_config_key=config, gpu_peak_key="verified-clean-v1/" + config,
                     lane="main", port=main.comfy_server.PORT)

        for case in ("same prompt", "other prompt", "busy server", "not enough", "other lease"):
            with self.subTest(case=case):
                device["vram_free"] = 1024*mib
                q.submit(prior)
                previous = q.claim("prior", {"free_vram_mib": 7456}, [])
                q.heartbeat(previous, {"prompt_id": "previous"})
                q.finish(previous, {"ok": True, "cold_peak_mib": 7200})
                if case == "other lease":
                    q.submit({"transient": True})
                    q.finish(q.claim("other worker", None, []), {"ok": True})

                def request(path, **_):
                    return {"/system_stats": stats,
                            "/history?max_items=1": {"other" if case == "other prompt" else "previous":
                                                     {"status": {"status_str": "success"}}},
                            "/queue": {"queue_running": [1] if case == "busy server" else [],
                                       "queue_pending": []}}[path]

                def unload():
                    device["vram_free"] = 7600*mib
                    return True

                with (mock.patch.object(main, "runtime_home", self.home),
                      mock.patch.object(main.comfy_server, "LOCAL", True),
                      mock.patch.object(main, "Broker", return_value=q),
                      mock.patch.object(main.broker_runner, "Broker", return_value=q),
                      mock.patch.object(main.broker_runner, "estimate", side_effect=lambda *_: dict(job, resources={})),
                      mock.patch.object(main, "api", side_effect=request),
                      mock.patch.object(main.comfy_memory, "server_mib", return_value=7400 if case == "not enough" else 7800),
                      mock.patch.object(main, "event"),
                      mock.patch.object(main, "admission_unload_comfy", side_effect=unload) as freed,
                      mock.patch.object(main, "prompt_on") as prompt):
                    entry = {}
                    main.submit(graph, entry, self.home / "async", lambda: None, None, step, "take.json", 2)
                prompt.assert_called_once()
                if case == "same prompt":
                    freed.assert_not_called()
                    self.assertTrue(entry["warm"])
                    self.assertEqual(entry["fit"]["free_vram_mib"], 1024)
                    self.assertEqual(entry["fit"]["comfy_cache_credit_mib"], 6776)
                else:
                    freed.assert_called_once()
                    self.assertFalse(entry["warm"])
                    self.assertTrue(entry["fit"]["cache_released"])
                self.assertEqual(entry["fit"]["required_vram_mib"], 7456)

    def test_a_later_caller_cannot_probe_capacity_ahead_of_the_winner(self):
        q = self.queue
        first = q.submit({"client": broker.owner()}, 2)
        later = q.submit({"client": broker.owner()}, 1)
        probe = mock.Mock(return_value=None)
        self.assertIsNone(q.claim({"name": "later", "job_id": later}, probe, []))
        probe.assert_not_called()
        lease = q.claim({"name": "first", "job_id": first}, probe, [])
        self.assertEqual(lease["id"], first)
        probe.assert_called_once_with()
        q.finish(lease, {"ok": True})

    def test_legacy_cache_deltas_cannot_supply_or_lower_verified_graph_peak(self):
        q = self.queue
        job = {"gpu_model_key": "model", "gpu_config_key": "config"}

        def record(spec, **result):
            q.submit(spec)
            q.finish(q.claim("measure", None, []), {"ok": True, **result})

        record(job, cold_peak_mib=171, device_fault="device error")
        spec = dict(job, gpu_peak_key="verified")
        self.assertEqual(q.graph_evidence("model", "config", peak_config="verified"),
                         {"measured": True, "peak": None, "fault": "device error"})
        with mock.patch.object(q, "_healthy_after_fault", return_value=True):
            record(spec, cold_peak_mib=6900)
            record(spec, cold_peak_mib=240)
        self.assertEqual(q.graph_evidence("model", "config", peak_config="verified")["peak"], 6900)

    def test_varied_model_mix_preserves_priority_uniqueness_and_fifo(self):
        # Exercise the scheduler without real waits or 60 OS lock acquisitions.
        q = self.queue
        models = ("image", "mesh", "speech", "depth", "music", "matte")
        for i in range(12):
            with self.subTest(case=i):
                warm, cold = models[i % 6], models[(i + 1) % 6]
                free = (0, 256, 8192, None)[i % 4]
                priority = i + 1
                shared = {"resources": {"vram_mib": 2 ** (i + 1), "ram_mib": 512 * (i + 1)}}
                first = q.submit(dict(shared, model=cold), priority)
                wanted = q.submit(dict(shared, model=warm), priority)
                last = q.submit(dict(shared, model=cold), priority)
                one_up = q.submit(dict(shared, model=cold), priority + 1)
                urgent = q.submit(dict(shared, model=cold), priority + 2)
                actual = []
                for _ in range(5):
                    lease = q.claim("worker", free, [warm])
                    actual.append(lease["id"])
                    q.heartbeat(lease, {"sample": i})
                    q.finish(lease, {"ok": True})
                    self.now += 1
                self.assertEqual(actual, [urgent, one_up, first, wanted, last])
                self.assertIsNone(q.claim("worker", free, [warm]))

    def test_resubmitted_task_keeps_its_queue_time(self):
        # An agent's shell timeout kills the waiting client; its resubmit of the same task must not
        # start the wait again, or a stream of reusable jobs starves it on every try.
        q = self.queue
        dead = {"host": broker.owner()["host"], "pid": 999999999}
        first = q.submit({"model": "seg", "task": "t1", "client": dead})
        q.cancel(first)
        self.now += 150
        again = q.submit({"model": "seg", "task": "t1", "client": broker.owner()})
        other = q.submit({"model": "seg", "task": "t2", "client": broker.owner()})
        import sqlite3
        with q._db() as db:
            submitted = dict(db.execute("SELECT id,submitted FROM jobs WHERE id IN (?,?,?)", (first, again, other)))
        self.assertEqual(submitted[again], submitted[first])
        self.assertEqual(submitted[other], submitted[first] + 150)
        # A run of the same task long after the window starts a new wait.
        self.now += broker.REPLACE_WINDOW
        late = q.submit({"model": "seg", "task": "t2", "client": broker.owner()})
        with q._db() as db:
            self.assertEqual(db.execute("SELECT submitted FROM jobs WHERE id=?", (late,)).fetchone()[0], self.now)

    def test_three_minutes_then_oldest_submission_across_priorities(self):
        q = self.queue
        oldest = q.submit({"model": "old"}, -5)
        self.now += 1
        newer = q.submit({"model": "newer"}, 8)
        self.now += 178
        fresh = q.submit({"model": "fresh"}, 20)
        with mock.patch.object(broker.time, "time", side_effect=lambda: self.now):
            self.assertEqual(broker.positions(self.home, [oldest])[oldest]["position"], 3)
            self.now += 2
            rows = broker.positions(self.home, [oldest, newer, fresh])
            self.assertEqual([rows[k]["position"] for k in (oldest, newer, fresh)], [1, 2, 3])
        for key in (oldest, newer, fresh):
            lease = q.claim("runner", None, [])
            self.assertEqual(lease["id"], key)
            q.finish(lease, {"ok": True})

    def test_unstarted_attempt_reissued_and_fenced(self):
        q = self.queue
        key = q.submit({"model": "A"})
        lease = q.claim("first", 10, [])
        self.assertIsNone(self.open().claim("rival", 10, []))
        self.now += 11
        with self.assertRaises(broker.StaleLease):
            q.heartbeat(lease, {})
        q.close()
        winner = q.claim("second", 10, [])
        self.assertEqual((winner["id"], winner["attempts"]), (key, 2))
        with self.assertRaises(broker.StaleLease):
            q.finish(lease, {"ok": True})
        self.assertEqual(q.status(key)["state"], "leased")
        q.finish(winner, {"ok": True})

    def test_live_maps_override_last_job_and_report_read_cost(self):
        q = self.queue
        cold = q.submit({"model": "other", "weights": {"b": 4096}, "resources": {"vram_mib": 1}})
        warm = q.submit({"model": "custom", "weights": {"a": 2048}, "resources": {"vram_mib": 50}})
        q.record_reads({"b": {"bytes": 4096, "seconds": 4, "io": "direct"}})
        snapshot = {"source": "server_mappings", "models": [], "files": {"a": 1024}}
        with mock.patch.object(residency, "observe", return_value=snapshot):
            other = self.open()
            self.assertEqual(other.status(cold)["usage"]["residency"]["estimated_reload_seconds"], 4)
            lease = other.claim("worker", 10, None)
            self.assertEqual(lease["id"], cold)
            other.finish(lease, {"ok": True})
            snapshot["files"].clear()
            self.assertFalse(q.list()[0]["usage"]["residency"]["reuse"])
            snapshot["files"]["a"] = 1024
            lease = other.claim("worker", 10, None)
            self.assertEqual(lease["id"], warm)
            fact = lease["usage"]["residency"]
            self.assertEqual((fact["reuse"], fact["estimated_reload_seconds"], fact["cold_read_seconds"]),
                             (True, 0, 2))
            other.finish(lease, {"ok": True})
            self.assertEqual(other.status(warm)["usage"]["residency"], fact)

    def test_bound_clients_in_different_namespaces_agree_on_the_next_job(self):
        q = self.queue
        q.submit({"model": "B"})
        q.finish(q.claim("worker", 10, []), {"ok": True})
        first = q.submit({"model": "A", "client": broker.owner()})
        second = q.submit({"model": "B", "client": broker.owner()})
        # A different residency view cannot reorder the existing nomination.
        self.assertIsNone(q.claim({"name": "isolated", "job_id": second}, 10, None))
        live = {"source": "server_mappings", "models": ["A", "B"], "files": {}}
        with (mock.patch.object(residency, "observe", return_value=live),
              mock.patch.object(Path, "samefile", autospec=True, return_value=False) as samefile):
            host = self.open()
            picked = host.claim({"name": "host", "job_id": first}, 10, None)
            self.assertEqual(picked["id"], first)
            self.assertEqual(picked["usage"]["residency"]["source"], "last_success_hint")
            samefile.assert_called_once_with(Path("/proc/self/ns/user"), f"/proc/{os.getpid()}/ns/user")
            host.finish(picked, {"ok": True})
        self.assertTrue(q.queued(second))

    def test_bound_clients_wait_for_their_own_request(self):
        first, second = self.queue, self.open()
        low = first.submit({"model": "A", "client": broker.owner()})
        high = second.submit({"model": "B", "client": broker.owner()}, 3)
        waiter = {"name": "first", "job_id": low}
        self.assertIsNone(first.claim(waiter, 100, ["A"]))
        self.assertTrue(first.queued(low))
        lease = second.claim({"name": "second", "job_id": high}, 100, ["A"])
        self.assertEqual(lease["id"], high)
        self.assertIsNone(first.claim(waiter, 100, ["A"]))
        second.finish(lease, {"ok": True})
        lease = first.claim(waiter, 100, None)
        self.assertEqual(lease["id"], low)
        first.finish(lease, {"ok": True})

    def test_waiting_client_leaves_the_lock_to_the_chosen_job(self):
        # A bound client that is not the next job used to take render.lock on every poll, so the
        # chosen job's non-blocking claims kept failing (a SAM 3 waiter starved a queued Klein job).
        first, second = self.queue, self.open()
        chosen = second.submit({"model": "A", "client": broker.owner()}, 3)
        waiting = first.submit({"model": "B", "client": broker.owner()})
        waiter = {"name": "first", "job_id": waiting}
        locks = []
        real = broker.file_lock

        def counted(path, **kw):
            locks.append(path)
            return real(path, **kw)

        with mock.patch.object(broker, "file_lock", counted):
            self.assertIsNone(first.claim(waiter, 100, ["A"]))
            taken = len(locks)
            rival = self.open()
            urgent = rival.submit({"client": broker.owner()}, 9)
            self.assertIsNone(rival.claim({"name": "urgent", "job_id": urgent}, 100, []))
            rival.cancel(urgent)
            for _ in range(5):
                self.assertIsNone(first.claim(waiter, 100, ["A"]))
            self.assertEqual(len(locks), taken)
            lease = second.claim({"name": "second", "job_id": chosen}, 100, ["A"])
            self.assertEqual(lease["id"], chosen)
            second.finish(lease, {"ok": True})
        lease = first.claim(waiter, 100, None)
        self.assertEqual(lease["id"], waiting)
        first.finish(lease, {"ok": True})

    def test_waiting_client_checks_again_after_the_hold(self):
        first, second = self.queue, self.open()
        chosen = second.submit({"model": "A", "client": broker.owner()}, 3)
        waiting = first.submit({"model": "B", "client": broker.owner()})
        waiter = {"name": "first", "job_id": waiting}
        self.assertIsNone(first.claim(waiter, 100, ["A"]))
        second.cancel(chosen)                      # the chosen job goes away without running
        self.now += broker.HANDOFF_SECONDS + 1
        lease = first.claim(waiter, 100, None)
        self.assertEqual(lease["id"], waiting)
        first.finish(lease, {"ok": True})

    def test_legacy_mesh_collection_does_not_hold_the_card(self):
        from threading import Event, Thread
        import comfy_reconcile
        q = self.queue
        key = q.submit({"root": str(self.home), "manifest": "run", "shape": {"kind": "mesh"}})
        lease = q.claim("gone", 12, [])
        q.heartbeat(lease, {"prompt_id": "paint"})
        q.close()
        self.now += 11
        other = self.open()
        second = other.submit({"model": "next"})
        self.assertIsNone(other.claim("other", 12, []))  # still running
        self.server.state = "success"
        entered, release = Event(), Event()

        def slow(*args, **kwargs):
            entered.set()
            release.wait(5)
            return {"ok": True}

        with mock.patch.object(comfy_reconcile, "reconcile", side_effect=slow) as finish:
            # An explicit collector is already finishing this run.
            thread = Thread(target=comfy_reconcile.reconcile, args=(self.home, "run"))
            thread.start()
            try:
                self.assertTrue(entered.wait(2))
                live = other.claim("other", 12, [])
                self.assertEqual(live["id"], second)
                self.assertTrue(thread.is_alive())
                finish.assert_called_once_with(self.home, "run")
                other.finish(live, {"ok": True})
            finally:
                release.set()
                thread.join()
        first = other.status(key)
        self.assertEqual(first["state"], "succeeded")
        self.assertEqual(first["result"], {"prompt_id": "paint", "reconciled": False, "collect": "run"})

    def test_live_prompt_survives_lease_and_reconciles_once(self):
        q = self.queue
        key = q.submit({"root": str(self.home), "manifest": "run", "model": "A"})
        lease = q.claim("dying", 12, [])
        self.now += 7
        q.heartbeat(lease, {"prompt_id": "art", "peak_vram_mib": 6})
        self.assertEqual(q.status(key)["deadline"], self.now + 10)
        q.close()
        self.now += 11
        other = self.open()
        for state in ("running", "pending", "offline"):
            self.server.state = state
            self.assertIsNone(other.claim("rival", 12, []))
        self.server.state = "success"
        with mock.patch("comfy_reconcile.reconcile", return_value={"ok": True}) as reconcile:
            row = other.status(key)
            self.assertEqual((row["state"], row["attempts"], row["prompt_id"]), ("succeeded", 1, "art"))
            self.assertTrue(row["result"]["reconciled"])
            self.assertIsNone(other.claim("rival", 12, []))
            reconcile.assert_called_once_with(self.home, "run", prompt_id="art")
        self.assertTrue(all(call == ("inspect", "art") for call in self.server.calls))

    def test_dead_waiter_and_unknown_prompt_never_replay(self):
        q = self.queue
        key = q.submit({"client": dict(broker.owner(), birth="old")}, 10)
        with mock.patch("broker.owner_exited", return_value=True):
            self.assertEqual(q.status(key)["state"], "cancelled")
        key = q.submit({})
        lease = q.claim("dead", 100, [])
        q.heartbeat(lease, {"prompt_id": "lost"})
        q.finish(lease, {"waiting": True})
        self.server.state = "unknown"
        self.assertEqual(q.status(key)["state"], "unknown")
        self.assertEqual(q.status(key)["result"], {"prompt_id": "lost", "prompt_status": "unknown"})
        self.assertIsNone(q.claim("next", 100, []))

    def test_dead_runner_while_queued_leaves_recoverable_manifest(self):
        q = self.queue
        folder = self.home / "output/artpipe/abandoned"
        folder.mkdir(parents=True)
        path = folder / "manifest.json"
        manifest = path.relative_to(self.home).as_posix()
        client = dict(broker.owner(), pid=2**30)
        key = q.submit({"client": client, "root": str(self.home), "manifest": manifest})
        path.write_text(json.dumps({
            "id": folder.name, "manifest": manifest, "state": "running",
            "owner": dict(client, started=1),
            "job": {"steps": [{"id": "asset", "kind": "prop"}]},
            "steps": [{"id": "asset", "state": "running", "graphs": [{"queue_id": key}]}],
        }))
        self.assertEqual(q.status(key)["state"], "cancelled")
        self.assertEqual(json.loads(path.read_text())["state"], "interrupted")
        self.assertEqual(self.server.calls, [])

    def test_queue_json_and_scoped_cancellation(self):
        def cli(*args):
            output = io.StringIO()
            with mock.patch.object(sys, "argv", ["art", "queue", *args]), contextlib.redirect_stdout(output):
                main.cli()
            self.assertEqual(len(output.getvalue().splitlines()), 1)
            return json.loads(output.getvalue())

        q = self.queue
        key = q.submit({})
        self.assertEqual(cli("list")["jobs"][0]["id"], key)
        self.assertTrue(cli("cancel", key)["cancelled"])
        self.assertEqual(cli("status", key)["state"], "cancelled")
        self.assertFalse(cli("status", "absent")["ok"])
        key = q.submit({})
        lease = q.claim("worker", 0, [])
        q.heartbeat(lease, {"client_prompt_id": "requested"})
        self.assertEqual(q.status(key)["prompt_id"], "requested")
        q.heartbeat(lease, {"prompt_id": "mine"})
        with self.assertRaisesRegex(ValueError, "replace"):
            q.heartbeat(lease, {"prompt_id": "other"})
        self.assertTrue(q.cancel(key))
        self.assertEqual(self.server.calls, [("/api/jobs/mine/cancel", {})])
        self.assertTrue(q.heartbeat(lease, {}))
        q.finish(lease, {"ok": False})
        self.assertEqual(q.status(key)["state"], "cancelled")

    def test_legacy_exclusion_and_stop_during_claim_before_post(self):
        q = self.queue
        q.submit({})
        path = q.folder / "render.lock"
        with render_lock.file_lock(path):
            self.assertIsNone(q.claim("worker", 10, []))
        lease = q.claim("worker", 10, [])
        with self.assertRaises(BlockingIOError), render_lock.render_lock(path, blocking=False):
            self.fail("legacy renderer entered during lease")
        with mock.patch.object(comfy_server, "ROOT", self.home), mock.patch.object(
                comfy_server, "_process") as process:
            self.assertIn("busy", comfy_server.stop()["error"])
            process.assert_not_called()
        q.finish(lease, {"ok": True})
        with render_lock.render_lock(path, blocking=False):
            pass

    def test_legacy_lock_drains_exact_stranded_prompt(self):
        q = self.queue
        key = q.submit({"model": "A"})
        lease = q.claim("exited", 100, [])
        q.heartbeat(lease, {"prompt_id": "stranded"})
        q.finish(lease, {"waiting": True})
        path = q.folder / "render.lock"
        with (mock.patch.object(broker_runner, "Broker", side_effect=lambda home: self.open()),
              mock.patch.object(render_lock, "LOCK_PATH", path)):
            for target in (None, path):
                with self.assertRaises(BlockingIOError), render_lock.render_lock(target, blocking=False):
                    self.fail("entered before the prompt finished")
            self.server.state = "success"
            with render_lock.render_lock(blocking=False):
                self.assertEqual(q.status(key)["state"], "succeeded")
        self.assertEqual(self.server.calls, [("inspect", "stranded")] * 3)
