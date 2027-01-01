"""Replay shared main-memory admission in private broker databases."""

import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))

import art_config
import broker
import broker_runner
import gpu_cards
import host_info
import lease_ram


GIB = 1024


class QueueMemory(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.total, self.external = 92 * GIB, 23 * GIB
        self.used = {}
        self.enterContext(patch.object(host_info, "_physical_ram_mib", side_effect=self.memory))
        self.enterContext(patch.object(broker.Broker, "_held_ram", side_effect=self.held))

    def memory(self, available=False):
        return self.total - self.external - sum(self.used.values()) if available else self.total

    def held(self, home, row, job, child):
        return row["id"], self.used.get(row["id"], 0)

    def lane(self, device):
        q = broker.Broker(self.home, device=device)
        self.addCleanup(q.close)
        return q

    def start(self, q, key):
        return q.claim({"name": "replay", "job_id": key}, None, [])

    def use(self, lease, gib):
        self.assertIsNotNone(lease)
        self.used[lease["id"]] = gib * GIB
        self.assertGreaterEqual(self.memory(True), lease_ram.headroom(self.total, self.home))

    def finish(self, q, lease, *, ok=True):
        q.finish(lease, {"ok": ok, "host_ram_peak_mib": self.used.pop(lease["id"])})

    def job(self, kind, gib, size, *, cpu=False):
        row = {"model": kind, "shape": {"kind": kind, "width": size, "height": size},
               "resources": {"ram_mib": gib * GIB}}
        if cpu:
            row.update(cpu_work=[kind, size], transient=True)
        return row

    def test_default_override_and_alone_floor_on_small_hosts(self):
        for total, reserve in ((16, 2), (32, 4), (92, 10)):
            with self.subTest(total=total):
                self.total, self.external = total * GIB, 0
                self.assertEqual(lease_ram.headroom(self.total, self.home), reserve * GIB)
                unknown = {"model": "unseen", "host_ram_mib": self.total}
                self.assertEqual(lease_ram.reservation(unknown), min(total // 2, 16) * GIB)
                job = self.job("run", 2, 2048)
                threshold = (2 + reserve) * GIB
                with patch.object(host_info, "_physical_ram_mib", side_effect=lambda available=False: threshold - 1 if available else self.total):
                    for wait in (0, 30, 3601):
                        self.assertIn("1 MiB short", broker.Broker.ram_wait(job, [], home=self.home, waited=wait))
                with patch.object(host_info, "_physical_ram_mib", side_effect=lambda available=False: threshold if available else self.total):
                    self.assertIsNone(broker.Broker.ram_wait(job, [], home=self.home))
        art_config.store(["ram_headroom_mib=3072"], home=self.home)
        self.assertEqual(lease_ram.headroom(16 * GIB, self.home), 3072)
        with self.assertRaisesRegex(ValueError, "below installed RAM"):
            lease_ram.headroom(3072, self.home)

    def test_machine_floor_applies_to_a_private_setup_file(self):
        private = self.home / "private-setup.json"
        with patch.dict(os.environ, {"ARTPIPE_SETUP_FILE": str(private)}):
            art_config.store(["ram_headroom_mib=3072"], home=self.home)
            self.assertEqual(lease_ram.headroom(self.total, self.home), 3072)
            policy = self.home / "data/artpipe/queue-policy.json"
            policy.parent.mkdir(parents=True, exist_ok=True)
            policy.write_text(json.dumps({"schema": 1, "state": "ready",
                                          "ram_headroom_mib": 15 * GIB}))
            self.assertEqual(lease_ram.headroom(self.total, self.home), 15 * GIB)
            art_config.store(["ram_headroom_mib=16384"], home=self.home)
            self.assertEqual(lease_ram.headroom(self.total, self.home), 16 * GIB)

    def test_paused_machine_policy_keeps_jobs_and_refuses_new_work(self):
        lane = self.lane("cpu")
        job = self.job("cpu-edit", 2, 256, cpu=True)
        active = self.start(lane, lane.submit(job))
        pending = lane.submit(job)
        policy = self.home / "data/artpipe/queue-policy.json"
        data = {"schema": 1, "state": "paused", "ram_headroom_mib": 15 * GIB}
        policy.write_text(json.dumps(data))
        self.use(active, 2)
        self.finish(lane, active)
        with self.assertRaisesRegex(RuntimeError, "paused for maintenance"):
            lane.submit(job)
        self.assertIsNone(self.start(lane, pending))
        self.assertEqual(lane.status(pending)["state"], "queued")
        policy.write_text(json.dumps(dict(data, state="ready")))
        resumed = self.start(lane, pending)
        self.use(resumed, 2)
        self.finish(lane, resumed)

    def test_mixed_24_to_35_gib_series_three_21_gib_jobs_and_2_gib_jobs(self):
        series, tiny, cpu = self.lane("cuda:0"), self.lane("cuda:1"), self.lane("cpu")
        short_job = self.job("cpu-bake", 21, 2048, cpu=True)
        tiny_job = self.job("thumbnail", 2, 256)
        for peak, size in zip((35, 24, 31), (4096, 2048, 3072), strict=True):
            long_job = self.job("render", 35, size)
            running = self.start(series, series.submit(long_job))
            self.use(running, peak)
            short_key = cpu.submit(short_job)
            short = self.start(cpu, short_key)
            if short is None:
                self.assertEqual(cpu.status(short_key)["usage"]["blocked_reason"], "shared_ram")
                self.finish(series, running)
                running = None
                short = self.start(cpu, short_key)
            self.use(short, 21)
            small_key = tiny.submit(tiny_job)
            small = self.start(tiny, small_key)
            if small is None:
                self.assertEqual(tiny.status(small_key)["usage"]["blocked_reason"], "shared_ram")
                self.finish(cpu, short)
                short = None
                small = self.start(tiny, small_key)
            self.use(small, 2)
            self.finish(tiny, small)
            if short:
                self.finish(cpu, short)
            if running:
                self.finish(series, running)
            # A caller saying 35 GiB for the 24 GiB run is corrected even if it changes cards.
            replay = tiny.submit(long_job)
            resources = tiny.status(replay)["job"]["resources"]
            self.assertEqual((resources["ram_mib"], resources["ram_basis"]),
                             (lease_ram._pad(peak * GIB), lease_ram.MEASURED))
            tiny.cancel(replay)
        self.assertEqual(self.used, {})

    def test_failed_and_different_size_samples_cannot_lower_a_guess(self):
        lane = self.lane("cpu")
        job = self.job("cpu-edit", 35, 4096, cpu=True)
        lease = self.start(lane, lane.submit(job))
        self.use(lease, 24)
        self.finish(lane, lease, ok=False)
        for size in (4096, 8192):
            key = lane.submit(self.job("cpu-edit", 35, size, cpu=True))
            self.assertEqual(lane.status(key)["job"]["resources"]["ram_mib"], 35 * GIB)
            lane.cancel(key)

    def test_missing_size_evidence_only_allows_increasing_a_budget(self):
        lane = self.lane("cpu")
        job = {"model": "cpu-archive", "cpu_work": ["unresolved-reference"], "cpu_sized": False,
               "transient": True, "resources": {"ram_mib": 8 * GIB}}
        for peak, expected in ((4, 8 * GIB), (10, lease_ram._pad(10 * GIB))):
            lease = self.start(lane, lane.submit(job))
            self.use(lease, peak)
            self.finish(lane, lease)
            key = lane.submit(job)
            self.assertEqual(lane.status(key)["job"]["resources"]["ram_mib"], expected)
            lane.cancel(key)

    def test_already_queued_work_uses_the_next_completed_reading(self):
        lane = self.lane("cuda:0")
        job = self.job("render", 35, 2048)
        first = self.start(lane, lane.submit(job))
        second = lane.submit(job)
        self.assertEqual(lane.status(second)["job"]["resources"]["ram_mib"], 35 * GIB)
        self.use(first, 24)
        self.finish(lane, first)
        self.external = 51 * GIB  # Original guess plus headroom no longer fits.
        lease = self.start(lane, second)
        self.use(lease, 24)
        self.assertEqual(lease["job"]["resources"]["ram_mib"], lease_ram._pad(24 * GIB))
        self.finish(lane, lease)

    def test_unqueued_allocations_can_block_the_next_grant(self):
        self.total = 91 * GIB
        gpu, cpu = self.lane("cuda:0"), self.lane("cpu")
        heavy = self.start(gpu, gpu.submit(self.job("render", 34, 4096)))
        self.use(heavy, 34)
        tiny = cpu.submit(self.job("thumbnail", 2, 256, cpu=True))
        self.external = 49 * GIB  # 8 GiB available, although the two leases ask for only 36 GiB.
        self.assertIsNone(self.start(cpu, tiny))
        self.assertIn("8192 MiB available", cpu.status(tiny)["usage"]["reason"])
        self.external = 45 * GIB
        light = self.start(cpu, tiny)
        self.use(light, 2)
        self.finish(cpu, light)
        self.finish(gpu, heavy)

    def test_fixed_gpu_budget_uses_physical_free_when_cache_is_unavailable(self):
        q = self.lane("cuda:1")
        key = q.submit({"resources": {"vram_mib": 6000, "hard_limit": True, "ram_mib": 512}})
        self.assertIsNone(q.claim("fixture", {"card": "cuda:1", "free_vram_mib": 4500, "total_vram_mib": 8192}, []))
        self.assertEqual(q.status(key)["usage"]["blocked_reason"], "insufficient_available_vram")
        lease = q.claim("fixture", {"card": "cuda:1", "free_vram_mib": 6500, "total_vram_mib": 8192}, [])
        self.assertEqual(lease["id"], key)
        q.finish(lease, {"ok": True})

    def test_free_memory_on_the_other_card_is_not_evidence(self):
        q = self.lane("cuda:1")
        key = q.submit({"resources": {"vram_mib": 6000, "hard_limit": True, "ram_mib": 512}})
        q_wrong = {"card": "cuda:0", "free_vram_mib": 19000, "total_vram_mib": 24000}
        self.assertIsNone(q.claim("fixture", q_wrong, []))
        self.assertIn("cuda:1", q.status(key)["usage"]["reason"])
        q.cancel(key)

    def test_doctor_mentions_host_pressure_even_with_an_empty_queue(self):
        self.external = self.total - 9 * GIB
        rows = [
            {"verdict": "now", "vram_mib": 0, "ram_mib": 512},
            {"verdict": "now", "vram_mib": 512, "ram_mib": 512},
        ]
        broker.Broker.mark_ram_waits(self.home, rows, peers=[])
        for row in rows:
            self.assertEqual(row["verdict"], "here")
            self.assertIn("9216 MiB available", row["reason"])

    def test_simultaneous_cpu_and_gpu_claims_share_one_free_window(self):
        self.external = self.total - 12 * GIB
        lanes = [self.lane("cpu"), self.lane("cuda:1")]
        keys = [lane.submit(self.job("fixture", 2, 256)) for lane in lanes]
        gate = threading.Barrier(2)
        from concurrent.futures import ThreadPoolExecutor

        def claim(lane):
            gate.wait(timeout=5)
            return lane.claim("fixture", None, [])

        with ThreadPoolExecutor(2) as pool:
            leases = list(pool.map(claim, lanes))
        self.assertEqual(sum(lease is not None for lease in leases), 1)
        for lane, key, lease in zip(lanes, keys, leases):
            if lease:
                lane.finish(lease, {"ok": True})
            else:
                self.assertEqual(lane.status(key)["usage"]["blocked_reason"], "shared_ram")
                lane.cancel(key)

    def test_recent_unbound_ram_waiter_gets_its_turn(self):
        q, other = self.lane("cuda:0"), self.lane("cuda:1")
        self.external = self.total - 12 * GIB
        older = q.submit(self.job("big waiting job", 16, 2048))
        self.assertIsNone(q.claim("drainer", None, []))
        now = time.time()
        with q._db(True) as db:
            db.execute("UPDATE jobs SET usage=json_set(usage,'$.ram_blocked_since',?) WHERE id=?",
                       (now - broker.RAM_TURN_SECONDS - 1, older))
        self.external = self.total - 26 * GIB
        younger = other.submit(self.job("new thumbnail", 2, 256))
        self.assertIsNone(other.claim("drainer", None, []))
        self.assertIn("big waiting job", other.status(younger)["usage"]["reason"])
        q.cancel(older)
        other.cancel(younger)

    def test_cpu_lane_records_its_process_without_a_gpu_probe(self):
        q = self.lane("cpu")
        job = self.job("cpu-preview", 8, 512, cpu=True)
        with (patch.object(broker_runner, "Broker", return_value=q),
              patch.object(broker_runner.gpu_admission, "physical_sample", side_effect=AssertionError("GPU used")),
              patch.object(lease_ram, "tree_mib", return_value=4 * GIB)):
            with broker_runner.cpu(job, 2, home=self.home) as (lease, *_):
                self.assertEqual(broker.shared_status(self.home)["cards"]["cpu"]["counts"]["running"], 1)
                self.assertEqual(gpu_cards.ticket(self.home, lease["id"]), "cpu")
                self.assertEqual(broker.positions(self.home, [lease["id"]])[lease["id"]]["state"], "leased")
            self.assertEqual(q.status(lease["id"])["result"]["host_ram_peak_mib"], 4 * GIB)
            other = q.submit(job)
            self.assertEqual(q.status(other)["job"]["resources"]["ram_mib"], lease_ram._pad(4 * GIB))
            q.cancel(other)
