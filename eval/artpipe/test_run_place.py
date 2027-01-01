"""Steps of one run that use the same model keep the card for each other, for a short time. The queue alone, no card."""
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import types
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import broker
import broker_runner
import comfy_memory
import comfy_server
import gpu_cards
import host_info

GIB = 1024


class RunPlaceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.now = time.time()
        self.enterContext(patch.object(host_info, "_physical_ram_mib", return_value=64000))
        self.history, self.held, self.pid = {}, {}, {}
        self.server = types.SimpleNamespace(PORT=8188, queue=lambda: {}, api=self._api)
        self.enterContext(patch.object(comfy_server, "server_pid", side_effect=lambda home, port: self.pid.get(port)))
        self.enterContext(patch.object(comfy_memory, "held_mib", side_effect=lambda pid: self.held.get(pid, 0)))
        self.run_queue, self.other_queue = self._queue(), self._queue()

    def _queue(self, folder="data/artpipe"):
        with patch.object(gpu_cards, "folder", return_value=self.home / folder):
            queue = broker.Broker(self.home, clock=lambda: self.now, ttl=1000, server=self.server)
        self.addCleanup(queue.close)
        return queue

    def _api(self, path, **_options):
        self.assertEqual(path, "/history?max_items=1")
        return self.history

    def _process(self):
        process = subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read()"], stdin=subprocess.PIPE)
        self.addCleanup(process.communicate)
        return process

    def _step(self, n=1, **extra):
        job = {"model": "klein", "weights": {"models/a.safetensors": 9 * 2**30}, "port": 8188, "manifest": "output/run/manifest.json", "name": "run",
               "step": f"step{n}", "followed_by": f"step{n + 1}", "client": broker.owner(), "shape": {"width": 1024},
               "callers": [broker.owner()],
               "resources": {"ram_mib": 12 * GIB, "vram_mib": 9000}}
        return {**job, **extra}

    def _wait(self, priority=2, *, separate=False, **extra):
        """Another program's ticket, and what its next look at the queue brings."""
        job = {"model": "sam3", "client": broker.owner(self._process().pid), "resources": {"ram_mib": 2 * GIB}, **extra}
        if not separate:
            job["callers"] = [broker.owner()]
        return self.other_queue.submit(job, priority)

    def _claim(self, queue, key):
        return queue.claim({"name": "x", "job_id": key, "ticket": True}, 24000, [])

    def _run(self, seconds, step=None, *, others=False, **result):
        """One step of the run from its ticket to its end. With `others` somebody comes while it has the card: returns that ticket."""
        lease = self._claim(self.run_queue, self.run_queue.submit(step or self._step(), 2))
        self.assertIsNotNone(lease)
        waits = self._wait() if others else None
        self.run_queue.heartbeat(lease, {"prompt_id": lease["id"]})
        self.history = {lease["id"]: {"status": {"status_str": "success"}}}
        self.now += seconds
        self.run_queue.finish(lease, {"ok": True, **result})
        return waits

    def _turn(self, queue, key):
        """That this ticket gets the card now, and gives it back."""
        lease = self._claim(queue, key)
        self.assertIsNotNone(lease)
        self.now += 1
        queue.finish(lease, {"ok": True})

    def _places(self, queue=None):
        with (queue or self.run_queue)._db() as db:
            return [broker.json.loads(row["job"])["step"] for row in db.execute(
                "SELECT job FROM jobs WHERE state='queued' AND json_extract(job,'$.kept.until') IS NOT NULL")]

    def test_another_caller_gets_a_turn_before_a_large_series_continues(self):
        self._check_competing_series(submitted_ahead=False)

    def test_a_short_job_passes_a_siblings_prequeued_large_series(self):
        self._check_competing_series(submitted_ahead=True)

    def _check_competing_series(self, submitted_ahead):
        outer = broker.owner()
        memory = {"ram_mib": 32 * GIB, "vram_mib": 9000}
        with self._available(42 * GIB):
            first = self._step(resources=memory, callers=[outer])
            following = self._step(2, resources=memory, followed_by=None, callers=[outer],
                                   client=broker.owner(self._process().pid))
            running = self._claim(self.run_queue, self.run_queue.submit(first, 2))
            self.assertIsNotNone(running)
            ahead = self.run_queue.submit(following, 2) if submitted_ahead else None
            short = self._wait(separate=True)
            self.assertIsNone(self._claim(self.other_queue, short))
            self.now += 25
            self.run_queue.finish(running, {"ok": True})
            self.assertEqual(self._places(), [])

            ahead = ahead or self.run_queue.submit(following, 2)
            self.assertIsNone(self._claim(self.run_queue, ahead))
            self._turn(self.other_queue, short)
            self._turn(self.run_queue, ahead)

    def test_the_next_step_starts_before_those_that_wait_for_three_minutes_of_card_time(self):
        waits = self._run(50, others=True)
        for n in (2, 3):
            self.assertEqual(self._places(), [f"step{n}"])
            self.now += 4                                               # the runner writes its files
            self.assertIsNone(self._claim(self.other_queue, waits))
            self._run(50, self._step(n))
        self.assertEqual(self._places(), [])                            # 150 s are spent, another 50 s would be too many
        fourth = self.run_queue.submit(self._step(4), 2)
        self.assertIsNone(self._claim(self.run_queue, fourth))
        self._turn(self.other_queue, waits)
        self._turn(self.run_queue, fourth)

    def test_a_step_that_usually_takes_too_long_gives_the_place_back(self):
        long = self._step(2, shape={"width": 4096})
        self._run(170, long, lease_ram_mib=9000)
        waits = self._run(20, others=True)
        self.assertEqual(self._places(), ["step2"])
        key = self.run_queue.submit(long, 2)
        self.assertIsNone(self._claim(self.run_queue, key))
        self._turn(self.other_queue, waits)

    def test_other_work_and_more_memory_do_not_take_the_place(self):
        for other in (dict(model="qwen"), dict(resources={"ram_mib": 13 * GIB, "vram_mib": 9000}),
                      dict(manifest="output/second/manifest.json"),
                      dict(weights={"models/b.safetensors": 9 * 2**30})):
            with self.subTest(other=other):
                waits = self._run(5, others=True)
                self.assertEqual(self._places(), ["step2"])
                key = self.run_queue.submit(self._step(2, **other), 2)
                self.assertEqual(self._places(), [])
                self.assertIsNone(self._claim(self.run_queue, key))
                self._turn(self.other_queue, waits)
                self.run_queue.cancel(key)

    def test_a_step_that_needs_more_video_memory_takes_the_place_only_if_it_fits(self):
        for vram, fits in ((9200, True), (23000, False)):
            with self.subTest(vram=vram):
                waits = self._run(5, others=True)
                key = self.run_queue.submit(self._step(2, followed_by=None, resources={"ram_mib": 12 * GIB + 4, "vram_mib": vram, "source": "measured_step"}), 2)
                lease = self.run_queue.claim({"name": "x", "job_id": key, "ticket": True},
                                             {"total_vram_mib": 24000, "free_vram_mib": 12000, "available_vram_mib": 12000}, [])
                self.assertEqual(lease is not None, fits)
                if lease:
                    self.run_queue.finish(lease, {"ok": True})
                self._turn(self.other_queue, waits)
                self.run_queue.cancel(key)

    def test_more_urgent_work_goes_first_between_two_steps_and_the_run_goes_on_after_it(self):
        for in_the_gap in (False, True):
            with self.subTest(in_the_gap=in_the_gap):
                lease = self._claim(self.run_queue, self.run_queue.submit(self._step(), 2))
                waits = self._wait()
                urgent = None if in_the_gap else self._wait(3)
                self.now += 80 if in_the_gap else 5
                self.run_queue.finish(lease, {"ok": True})
                urgent = urgent or self._wait(3)
                following = self.run_queue.submit(self._step(2, followed_by=None), 2)
                self.assertIsNone(self._claim(self.run_queue, following))
                self.assertIsNone(self._claim(self.other_queue, waits))
                lease = self._claim(self.other_queue, urgent)
                self.assertIsNotNone(lease)
                self.now += 300                                         # by now everybody has waited so long that age alone would decide
                self.other_queue.finish(lease, {"ok": True})
                self.assertIsNone(self._claim(self.other_queue, waits))
                self._turn(self.run_queue, following)
                self._turn(self.other_queue, waits)

    def test_cancelling_a_crash_and_an_end_give_the_card_back_at_once(self):
        def cancel(_runner):
            with self.run_queue._db() as db:
                key, = db.execute("SELECT id FROM jobs WHERE json_extract(job,'$.kept.until') IS NOT NULL AND state='queued'").fetchone()
            self.assertTrue(self.other_queue.cancel(key))

        def crash(runner):
            runner.kill()
            runner.wait()

        def end(runner):
            with (patch.object(broker_runner, "owner", return_value=broker.owner(runner.pid)),
                  patch.object(broker_runner, "Broker", return_value=self.run_queue), self.assertRaises(SystemExit)):
                with broker_runner.place(self.home, True):
                    raise SystemExit(143)

        for ends in (cancel, crash, end):
            with self.subTest(ends=ends.__name__):
                runner = self._process()
                waits = self._run(5, self._step(client=broker.owner(runner.pid)), others=True)
                self.assertEqual(self._places(), ["step2"])
                self.assertIsNone(self._claim(self.other_queue, waits))
                ends(runner)
                self._turn(self.other_queue, waits)
                self.assertEqual(self._places(), [])

    def test_a_step_that_failed_or_was_cancelled_keeps_nothing(self):
        waits = self._run(5, others=True, ok=False)
        self.assertEqual(self._places(), [])
        self._turn(self.other_queue, waits)

    def test_a_place_that_nobody_takes_ends_after_ten_seconds(self):
        waits = self._run(5, others=True)
        self.now += broker.KEEP_SECONDS - 1
        self.assertIsNone(self._claim(self.other_queue, waits))
        self.now += 1
        self.assertIsNotNone(self._claim(self.other_queue, waits))
        self.assertEqual(self._places(), [])

    def test_the_nomination_that_older_clients_go_by_lasts_until_the_step_claims(self):
        self._run(5, others=True)
        self.now += 4
        key = self.run_queue.submit(self._step(2), 2)
        with self.run_queue._db() as db:
            nominated, until = db.execute("SELECT id,until FROM handoff").fetchone()
        self.assertEqual((nominated, until), (key, self.now + broker.KEEP_SECONDS))

    def test_a_second_runner_on_the_other_card_gives_the_place_back(self):
        waits = self._run(5, others=True)
        second = self._queue("data/artpipe/cuda-1")
        second.submit(self._step(2, port=8190, client=broker.owner(self._process().pid)), 2)
        self.assertEqual(self._places(), [])
        self.assertIsNotNone(self._claim(self.other_queue, waits))

    def test_another_checkout_cannot_release_a_reservation_by_manifest(self):
        self._run(5, others=True)
        with self.run_queue._db() as db:
            row = db.execute("SELECT id,job FROM jobs WHERE json_extract(job,'$.kept.until') IS NOT NULL").fetchone()
        held = broker.json.loads(row["job"])
        with patch.object(broker.paths, "code_root", self.home / "other"):
            self.run_queue.leave_place({}, held["manifest"])
        self.assertEqual(self._places(), ["step2"])
        self.assertEqual(held["checkout"], str(broker.paths.code_root))
        self.assertTrue(self.run_queue.cancel(row["id"]))

    def _available(self, mib):
        return patch.object(host_info, "_physical_ram_mib", side_effect=lambda available=False: mib if available else 64000)

    def test_the_other_card_counts_the_memory_of_a_kept_place_once(self):
        self.pid[8188] = 7
        self.held[7] = 10 * GIB + comfy_memory.SERVER_REST_MIB
        self._run(5, others=True)
        second = self._queue("data/artpipe/cuda-1")
        job = {"model": "sam3", "client": broker.owner(), "resources": {"ram_mib": 6 * GIB}}
        # The last one is another server, which holds as much of something else.
        for pid, held, free, fits in ((7, 10 * GIB, 16 * GIB, True), (7, 10 * GIB, 15 * GIB, False), (7, 0, 16 * GIB, False), (7, 0, 26 * GIB, True),
                                      (8, 10 * GIB, 16 * GIB, False)):
            self.pid[8188], self.held[pid] = pid, held + comfy_memory.SERVER_REST_MIB
            with self.subTest(pid=pid, held=held, free=free), self._available(free):
                reason = second._ram_wait(job)
                self.assertEqual(reason is None, fits, reason)
        peers = list(broker.Broker._peers(self.home, second.path))
        self.assertEqual(len(peers), 1)
        self.run_queue.leave_place(broker.owner())
        self.assertEqual(list(broker.Broker._peers(self.home, second.path)), [])

    def test_what_the_step_before_left_counts_only_if_it_is_certainly_still_there(self):
        """Hold 9 GiB of the next model with 6 GiB reserved on the other card and 17.5 GiB available."""
        second = self._queue("data/artpipe/cuda-1")
        self.assertIsNotNone(self._claim(second, second.submit({"model": "sam3", "client": broker.owner(), "resources": {"ram_mib": 6 * GIB}}, 2)))
        held = 11 * GIB + comfy_memory.SERVER_REST_MIB
        weights = self._step()["weights"]

        def same():
            pass

        def other_work():
            self._turn(self.other_queue, self._wait(3))

        def restart():
            self.pid[8188], self.held[8] = 8, held

        def pid_used_again():
            real = broker.owner
            self.enterContext(patch.object(broker, "owner", side_effect=lambda pid=None: dict(real(pid), birth="later") if pid == 7 else real(pid)))

        def prompt_from_outside():
            self.history = {"somebody": {}}

        def model_unloaded():
            self.held[7] = held - 2 * GIB

        def server_silent():
            self.server.api = lambda path, **options: self.fail("silent")

        for happens, before, after, fits in (
                (same, {}, {}, True), (other_work, {}, {}, False), (restart, {}, {}, False), (prompt_from_outside, {}, {}, False),
                (model_unloaded, {}, {}, False), (same, {"lane": "sandbox"}, {}, False), (same, {}, {"lane": "sandbox"}, False),
                (same, {"ram_weights": {}}, {"ram_weights": {}}, False), (pid_used_again, {}, {}, False), (server_silent, {}, {}, False)):
            with self.subTest(happens=happens.__name__, before=before, after=after):
                self.pid[8188], self.held[7] = 7, held
                waits = self._run(5, self._step(**{"lane": "main", "ram_weights": weights, **before}), others=True)
                key = self.run_queue.submit(self._step(2, followed_by=None, **{"lane": "main", "ram_weights": weights, **after}), 2)
                happens()
                with self._available(17.5 * GIB):
                    self.assertEqual(self.run_queue._left_for(self.run_queue.status(key)["job"]), 9 * GIB if fits else 0)
                    lease = self._claim(self.run_queue, key)
                    self.assertEqual(lease is not None, fits)
                if lease:
                    self.run_queue.finish(lease, {"ok": True})
                self.run_queue.cancel(key)
                self.other_queue.cancel(waits)

    def test_the_place_belongs_to_the_step_and_the_weights_it_was_kept_for(self):
        real = {**self._step()["weights"], "models/lora.safetensors": 128 * 2**20}
        for before, after, takes in (({}, {"step": "step8"}, False), ({}, {"ram_weights": real}, False), ({"ram_weights": real}, {}, False),
                                     ({"ram_weights": {}}, {"ram_weights": {}}, False), ({"ram_weights": real}, {"ram_weights": real}, True), ({}, {}, True)):
            with self.subTest(before=before, after=after):
                waits = self._run(5, self._step(**before), others=True)
                with self.run_queue._db() as db:
                    place, = db.execute("SELECT id FROM jobs WHERE state='queued' AND json_extract(job,'$.kept.until') IS NOT NULL").fetchone()
                with patch.object(broker.lease_ram, "profile", return_value="its profile"):
                    key = self.run_queue.submit(self._step(2, **after), 2)
                self.assertEqual(key == place, takes)
                self.assertEqual(self.run_queue.status(key)["job"].get("ram_profile"), "its profile")
                self.assertEqual(self.run_queue.status(place)["state"], "queued" if takes else "cancelled")
                self.run_queue.cancel(key)
                self.other_queue.cancel(waits)

    def test_giving_back_never_ends_the_step_that_has_just_taken_the_place(self):
        """The step takes the place between the look for places and the write that gives them back."""
        def other_card():
            self._queue("data/artpipe/cuda-1").submit(self._step(2, port=8190), 2)

        def runner_ends():
            self.other_queue.leave_place(broker.owner())

        def deadline():
            self.now += 2
            self.other_queue._prune()

        for gives_back in (other_card, runner_ends, deadline):
            with self.subTest(gives_back=gives_back.__name__):
                waits = self._run(5, others=True)
                self.now += broker.KEEP_SECONDS - 1
                real, taken = broker.Broker._db, []

                def first_the_step(queue, write=False):
                    if write and queue.path == self.run_queue.path and queue is not self.run_queue and not taken:
                        taken.append(None)
                        self.now, now = self.now - 2 * (gives_back is deadline), self.now
                        taken[0] = self.run_queue.submit(self._step(2, followed_by=None), 2)
                        self.now = now
                    return real(queue, write)

                with patch.object(broker.Broker, "_db", first_the_step):
                    gives_back()
                self.assertEqual(len(taken), 1)
                self.assertEqual(self.run_queue.status(taken[0])["state"], "queued")
                self._turn(self.run_queue, taken[0])
                self.other_queue.cancel(waits)

    def test_with_nobody_waiting_nothing_is_kept_and_nothing_waits(self):
        for n in range(1, 6):
            self._run(100, self._step(n))
            self.assertEqual(self._places(), [])
        with self.run_queue._db() as db:
            self.assertEqual(db.execute("SELECT count(*) FROM jobs").fetchone()[0], 5)
        self.assertIsNotNone(self._claim(self.other_queue, self._wait()))

    def test_only_neighbours_with_the_same_one_model_in_comfyui_follow_each_other(self):
        steps = [{"id": name, "kind": "edit", "engine": engine, "prompt": "x", "input": "a.png"} for name, engine in
                 (("a", "klein"), ("b", "klein"), ("c", "qwen"), ("d", "klein"), ("e", "klein"))]
        with patch("model_profiles.selected", side_effect=lambda steps: {steps[0]["engine"]: {}}):
            self.assertEqual(broker_runner.followers(steps, lambda step: "comfy/edit"), {"a": "b", "d": "e"})
            self.assertEqual(broker_runner.followers(steps, lambda step: "cuda"), {})


if __name__ == "__main__":
    unittest.main()
