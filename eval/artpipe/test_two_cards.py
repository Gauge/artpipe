"""Two physical GPUs, independent server addresses and leases, one RAM pool."""
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import art_config
import art_store
import broker
import comfy_server
import gpu_admission
import gpu_cards
import host_info
import job_queue
import lease_ram
import main
import probe
import render_lock


class TwoCards(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name)
        self.enterContext(patch.dict(os.environ, ARTPIPE_GPU_DEVICE="cuda:1"))
        for key in ("ARTPIPE_CARD_UUID", "CUDA_VISIBLE_DEVICES", "ARTPIPE_COMFY_URL", "COMFY_PORT"):
            os.environ.pop(key, None)
        self.cards = [{"id": f"cuda:{i}", "name": "Same card", "type": "cuda", "uuid": f"GPU-{i}",
                       "vram_mib": 16000 + 8000*i} for i in (1, 0)]
        self.enterContext(patch.object(probe, "nvidia", return_value=self.cards))
        self.enterContext(patch.object(host_info, "_physical_ram_mib", return_value=64000))

    def test_uuid_not_enumeration_order_controls_torch_comfy_and_sampling(self):
        gpu_cards.bind()
        self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "GPU-1")
        self.assertEqual(gpu_cards.flags(), ["--cuda-device", "GPU-1"])
        self.assertEqual(host_info.resolve_runtime_device("cuda:1", cuda_count=1, configured="cuda:1"), ("cuda:0", 0))
        with self.assertRaises(RuntimeError):
            host_info.resolve_runtime_device("cuda:0", cuda_count=1, configured="cuda:1")
        with patch("subprocess.check_output", return_value="1, GPU-1, 24000, 23000, 1") as query:
            sample = gpu_admission.physical_sample()
            self.assertEqual((sample["card"], sample["total_vram_mib"]), ("cuda:1", 24000))
            self.assertIn("--id=GPU-1", query.call_args.args[0])
        with patch.object(probe, "pcie"):
            info = probe.enrich_hardware(self.home, {"devices": [{"name": "cuda:0 Same card", "type": "cuda"}]})
        self.assertEqual(info["device_resolution"]["device"]["vram_mib"], 24000)

    def test_wrong_or_ambiguous_server_is_never_sent_a_prompt(self):
        gpu_cards.bind()
        stats = {"devices": [{"name": "cuda:0 Same card"}], "system": {"argv": gpu_cards.flags()}}
        gpu_cards.check_server(stats)
        for argv in ([], ["--cuda-device", "GPU-0"]):
            stats["system"]["argv"] = argv
            with self.assertRaisesRegex(ValueError, "ARTPIPE_COMFY_URL"):
                gpu_cards.check_server(stats)

    def test_managed_cpu_profile_is_healthy_without_a_card(self):
        gpu_cards.bind()
        record = dict(pid=7, owner="test", profile="cpu", flags=["--cpu"], idle_timeout=0, args=["--cpu"])
        stats = {"system": {"argv": ["--cpu"]}, "devices": [{"name": "cpu", "type": "cpu"}]}
        with (patch.multiple(comfy_server, LOCAL=True, _record=Mock(return_value=record),
                             _process=Mock(return_value=True), queue=Mock(return_value={}),
                             api=Mock(side_effect=lambda path, **kw: stats if path == "/system_stats" else {"node": {}})),
              patch.object(comfy_server.comfy_unit, "owns", return_value=False)):
            self.assertTrue(comfy_server.health()["ok"])
            self.assertIsNone(comfy_server._wrong_card(record))
        with self.assertRaises(ValueError):
            gpu_cards.check_server(stats)

    def test_defaults_and_override(self):
        def port(**env):
            return art_config.comfy(art_config.load(self.home, env=env))["port"]
        self.assertEqual(port(), 8188)
        self.assertEqual(port(ARTPIPE_GPU_DEVICE="cuda:0"), 8188)
        self.assertEqual(port(ARTPIPE_GPU_DEVICE="cuda:1"), 8190)
        self.assertEqual(port(ARTPIPE_GPU_DEVICE="cuda:1", COMFY_PORT="9010"), 9010)

    def test_parallel_cards_exclude_same_card_and_reserve_shared_ram(self):
        with patch.dict(os.environ, ARTPIPE_GPU_DEVICE="cuda:0"):
            first = broker.Broker(self.home)
        second = broker.Broker(self.home)
        third = broker.Broker(self.home)
        for q in (first, second, third):
            self.addCleanup(q.close)
        job = {"resources": {"ram_mib": 8000}}
        first.submit(job)
        a = first.claim("first", None, [])
        self.assertTrue(a)
        self.assertIsNone(render_lock.holder(self.home / "data/artpipe/render.lock"))
        key = second.submit(job)
        with patch.object(host_info, "_physical_ram_mib", return_value=15000):
            self.assertIsNone(second.claim("second", None, []))
            self.assertEqual(second.status(key)["usage"]["blocked_reason"], "shared_ram")
        with patch.object(host_info, "_physical_ram_mib", side_effect=lambda available=False: 24000 if available else 64000):
            b = second.claim("second", None, [])
        self.assertTrue(b)
        self.assertTrue(render_lock.holder(self.home / "data/artpipe/render.lock"))
        third.submit(job)
        self.assertIsNone(third.claim("third", None, []))
        first.finish(a, {"ok": True})
        second.finish(b, {"ok": True})
        self.assertTrue(third.claim("third", None, []))

    def idle_servers(self, free, kept):
        """Main memory with one idle server per card. An unload gives its models back, a running job takes its need."""
        pool = SimpleNamespace(free=free, kept=dict(kept), unloads=[])

        def server(card):
            def unload():
                pool.unloads.append(card)
                pool.free += pool.kept.pop(card, 0)
                return True
            return SimpleNamespace(**{k: getattr(comfy_server, k) for k in ("PORT", "OFFLINE", "api", "queue", "prompt_state")},
                                   releasable_ram_mib=lambda: pool.kept.get(card, 0), unload_own=unload)

        with patch.dict(os.environ, ARTPIPE_GPU_DEVICE="cuda:0"):
            first = broker.Broker(self.home, server=server("cuda:0"))
        second = broker.Broker(self.home, server=server("cuda:1"))
        for q in (first, second):
            self.addCleanup(q.close)
        self.enterContext(patch.object(host_info, "_physical_ram_mib", side_effect=lambda available=False: pool.free if available else 94000))
        return pool, first, second

    @staticmethod
    def start(queue, name, need=22528):
        key = queue.submit(dict(name=name, resources=dict(ram_mib=need)))
        return key, lambda: queue.claim({"name": name, "job_id": key}, None, [])

    def test_idle_server_gives_its_models_back_before_a_job_waits(self):
        pool, first, second = self.idle_servers(41000, {"cuda:1": 14500})
        _, claim = self.start(first, "a")
        lease = claim()
        self.assertTrue(lease)
        self.assertEqual(pool.unloads, [])      # nobody else reserves memory
        with patch.object(comfy_server, "releasable_ram_mib", return_value=14500):
            row = dict(verdict="now", vram_mib=12000, ram_mib=22528)
            broker.Broker.mark_ram_waits(self.home, [row])
            self.assertEqual(row["verdict"], "now")
        _, claim = self.start(second, "b")
        self.assertTrue(claim())
        self.assertEqual(pool.unloads, ["cuda:1"])

    def test_server_keeps_its_models_when_they_would_not_be_enough(self):
        pool, first, second = self.idle_servers(33000, {"cuda:1": 14500})
        self.assertTrue(self.start(first, "a")[1]())
        key, claim = self.start(second, "b")
        self.assertIsNone(claim())
        self.assertEqual(pool.unloads, [])
        self.assertIn("22296 MiB short", second.status(key)["usage"]["reason"])
        with patch.object(comfy_server, "releasable_ram_mib", return_value=14500):
            row = dict(verdict="now", vram_mib=12000, ram_mib=22528)
            broker.Broker.mark_ram_waits(self.home, [row])
            self.assertEqual(row["verdict"], "here")

    def test_two_starts_at_once_do_not_count_the_same_memory(self):
        import threading

        for free, kept, started in ((33000, 10000, 1), (35500, 20000, 2)):
            with self.subTest(kept=kept):
                pool, *queues = self.idle_servers(free, {"cuda:0": kept, "cuda:1": kept})
                keys, claims = zip(*(self.start(q, f"job-{i}") for i, q in enumerate(queues)))
                barrier, leases = threading.Barrier(2), [None, None]

                def run(i):
                    barrier.wait()
                    leases[i] = claims[i]()

                threads = [threading.Thread(target=run, args=(i,)) for i in (0, 1)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()
                # The later one may have looked before the other had its lease. It asks again, as in the queue.
                leases = [lease or claim() for lease, claim in zip(leases, claims)]
                self.assertEqual(sum(map(bool, leases)), started)
                self.assertGreaterEqual(pool.free, 22528 * started + 10240)
                self.assertLessEqual(len(pool.unloads), 1)     # never the server of the card that already works
                for q, key, lease in zip(queues, keys, leases):
                    q.finish(lease, {"ok": True}) if lease else q.cancel(key)

    def test_video_pair_and_mesh_main_memory(self):
        with patch.dict(os.environ, ARTPIPE_GPU_DEVICE="cuda:0"):
            first = broker.Broker(self.home)
        self.addCleanup(first.close)
        second = broker.Broker(self.home)
        self.addCleanup(second.close)
        first.submit(dict(name="video", resources=dict(ram_mib=22528)))
        lease = first.claim("video", None, [])
        for gib in (16, 32, 64):
            with patch.object(host_info, "_physical_ram_mib", return_value=gib * 1024):
                for kind, need in (("video", 22528), ("mesh", 21504)):
                    row = dict(id=kind, verdict="now", vram_mib=12000, ram_mib=need)
                    broker.Broker.mark_ram_waits(self.home, [row])
                    short = 22528 + need - gib * 1024
                    self.assertEqual(row["verdict"], "here" if short > 0 else "now")
                    key = second.submit(dict(name=kind, resources=dict(ram_mib=need)))
                    other = second.claim(kind, None, [])
                    if short > 0:
                        self.assertIsNone(other)
                        self.assertEqual(broker.positions(self.home, [key])[key]["reason"], row["reason"])
                        second.cancel(key)
                        for detail in ("cuda:1", "video on cuda:0", f"{gib * 1024} MiB installed", "RAM"):
                            self.assertIn(detail, row["reason"])
                    else:
                        self.assertTrue(other)
                        second.finish(other, {"ok": True})
        with patch.object(broker, "owner_exited", return_value=True):
            row = dict(verdict="now", vram_mib=12000, ram_mib=None)
            broker.Broker.mark_ram_waits(self.home, [row])
            self.assertEqual(row["verdict"], "now")
        first.finish(lease, {"ok": True})

    def test_main_ram_ignores_legacy_and_one_outlier_and_corrects_small_declarations(self):
        q = broker.Broker(self.home)
        self.addCleanup(q.close)
        for name, field, peak in (("helper", "worker_rss_mib", 41000),
                                  ("helper", "lease_ram_mib", 21000),
                                  ("helper", "lease_ram_mib", 7000),
                                  ("other", "lease_ram_mib", 32000),
                                  ("other", "lease_ram_mib", 32000)):
            q.submit(dict(model=name, resources={"ram_mib": 12000}))
            q.finish(q.claim("worker", None, []), {"ok": True, field: peak})
        for name, expected in (("helper", 12000), ("other", 35328), ("new", 12000)):
            key = q.submit(dict(model=name, resources={"ram_mib": 12000}))
            self.assertEqual(q.status(key)["job"]["resources"]["ram_mib"], expected)
            q.cancel(key)

    def test_older_direct_post_scripts_measure_only_their_card_server(self):
        import broker_runner

        q = broker.Broker(self.home)
        self.addCleanup(q.close)
        job = {"model": "qwenedit", "transient": False, "resources": {"ram_mib": 12000}}
        active = []

        def queue(path, *, port, timeout):
            self.assertEqual((path, port), ("/queue", 8190))
            return {"queue_running": active, "queue_pending": []}

        def memory(pid):
            self.assertEqual(pid, 42)
            return 36000 if active else 4000

        with (patch.object(broker_runner, "Broker", return_value=q),
              patch.object(comfy_server, "server_pid", return_value=42),
              patch.object(comfy_server, "api", side_effect=queue),
              patch("lease_ram.tree_mib", side_effect=memory)):
            for n in range(3):
                active.clear()
                with broker_runner.gpu(job, 2, None) as (lease, *_):
                    active.append((0, "own"))
                    if n == 2:
                        active.append((1, "other"))
                result = q.status(lease["id"])["result"]
                self.assertEqual(result.get("lease_ram_mib"), 32000 if n < 2 else None)
                self.assertEqual(result.get("server_ram_mib"), 36000 - lease_ram.SERVER_EMPTY_MIB if n < 2 else None)
            key = q.submit(job)
            self.assertEqual(q.status(key)["job"]["resources"]["ram_mib"], lease_ram._pad(36000 - lease_ram.SERVER_EMPTY_MIB))
            q.cancel(key)

    def test_a_graph_on_a_warm_server_records_all_that_the_server_held(self):
        import broker_runner

        q = broker.Broker(self.home)
        self.addCleanup(q.close)
        held = [8000]
        with (patch.object(broker_runner, "Broker", return_value=q), patch.object(comfy_server, "server_pid", return_value=42),
              patch.object(comfy_server, "empty_mib", return_value=2000), patch("lease_ram.tree_mib", side_effect=lambda pid: held[0])):
            with broker_runner.gpu({"model": "klein", "port": 8190, "weights": {"a": 1}}, 2, None) as (lease, heartbeat, *_):
                heartbeat({"client_prompt_id": "p"})
                held[0] = 11900
            result = q.status(lease["id"])["result"]
        self.assertEqual((result["lease_ram_mib"], result["server_ram_mib"]), (3900, 9900))

    def test_a_warm_ticket_steps_aside_and_keeps_its_queue_place(self):
        from broker_runner import WorkerNotAdmitted, gpu, worker_ticket

        server = SimpleNamespace(PORT=8190, releasable_ram_mib=lambda: 0)

        def open_broker(*args, **kwargs):
            return broker.Broker(self.home, server=server)

        free = [8000]
        big = {"model": "sam3", "require_available_ram": True, "resources": {"ram_mib": 12000}}
        small = dict(big, resources={"ram_mib": 1500})      # 6144 stay free beside it
        with (patch("broker_runner.Broker", side_effect=open_broker),
              patch.object(host_info, "_physical_ram_mib", side_effect=lambda available=False: free[0] if available else 32000),
              worker_ticket(big, 3) as first):
            book = open_broker()
            self.addCleanup(book.close)
            before = book.status(first)["submitted"]
            with self.assertRaises(WorkerNotAdmitted), gpu(big, 3, None, ticket=first, step_aside=True):
                self.fail("the first search cannot fit yet")
            self.assertEqual(book.status(first)["usage"]["blocked_reason"], "shared_ram")
            with worker_ticket(small, 2) as second, gpu(small, 2, None, ticket=second, step_aside=True):
                self.assertTrue(book.queued(first))
            free[0] = 18200
            with gpu(big, 3, None, ticket=first, step_aside=True) as (lease, *_):
                self.assertEqual((lease["id"], lease["submitted"]), (first, before))

    def test_another_process_claims_the_ticket_it_was_handed(self):
        """The caller and the warm helper are two processes. In one process this cannot fail."""
        import subprocess
        import sys

        from broker_runner import worker_ticket

        server = SimpleNamespace(PORT=8190, releasable_ram_mib=lambda: 0)
        real = broker.Broker
        job = {"model": "sam3", "require_available_ram": True, "resources": {"ram_mib": 100}}
        code = f"""
import json, sys
from types import SimpleNamespace
sys.path.insert(0, {str(Path(broker.__file__).parent)!r})
import broker, broker_runner, host_info
real, server = broker.Broker, SimpleNamespace(PORT=8190, releasable_ram_mib=lambda: 0)
broker_runner.Broker = lambda *a, **k: real({str(self.home)!r}, server=server)
host_info._physical_ram_mib = lambda available=False: 64000
with broker_runner.gpu(json.loads(sys.argv[1]), 3, None, ticket=sys.argv[2], step_aside=True) as (lease, *_):
    print(lease["id"])
"""
        with (patch("broker_runner.Broker", side_effect=lambda *a, **k: real(self.home, server=server)),
              worker_ticket(job, 3) as key):
            done = subprocess.run([sys.executable, "-c", code, json.dumps(job), key], capture_output=True, text=True, timeout=60)
            self.assertEqual(done.stdout.strip(), key, done.stderr[-800:])
            book = real(self.home, server=server)
            self.addCleanup(book.close)
            self.assertEqual(book.status(key)["state"], "succeeded")
            self.assertTrue(book.spent(key))
            # Without the ticket in hand nobody takes the turn of another client.
            with worker_ticket(job, 3) as other:
                with book._db(True) as db:
                    row = json.loads(book._row(db, other)["job"])
                    db.execute("UPDATE jobs SET job=? WHERE id=?", (json.dumps(dict(row, client=broker.owner(1))), other))
                self.assertIsNone(book.claim({"name": "x", "job_id": other}, None, None))

    def test_a_ticket_that_steps_aside_remembers_how_long_the_card_was_short(self):
        import broker_runner

        q = broker.Broker(self.home)
        self.addCleanup(q.close)
        asked, made = [], []

        def memory(*args, **kwargs):
            made.append(len(made))
            return lambda n=len(made): asked.append(n) or {"total_vram_mib": 16000, "free_vram_mib": 100, "available_vram_mib": 100, "worker_fits": False}

        job = {"model": "sam3", "transient": True, "resources": {"vram_mib": 6000, "hard_limit": True}}
        with patch.object(broker_runner, "Broker", return_value=q), patch.object(broker_runner, "_worker_memory", side_effect=memory), \
             broker_runner.worker_ticket(job, 3) as key:
            for _ in range(3):
                with self.assertRaises(broker_runner.WorkerNotAdmitted), broker_runner.gpu(job, 3, None, ticket=key, step_aside=True):
                    self.fail("the card is short")
        self.assertEqual(set(asked), {1})       # the first `free` serves every try
        broker_runner._tried.clear()

    def test_a_search_alone_keeps_its_reservation_and_headroom(self):
        now = [1000.0]
        q = broker.Broker(self.home, clock=lambda: now[0], server=SimpleNamespace(PORT=8190, releasable_ram_mib=lambda: 0))
        self.addCleanup(q.close)
        job = {"model": "sam3", "require_available_ram": True, "resources": {"ram_mib": 8192},
               "transient": True, "ram_hint": {"size": "small", "prompts": "few"}}
        with patch.object(host_info, "_physical_ram_mib", side_effect=lambda available=False: 7000 if available else 16000):
            key = q.submit(dict(job, client=broker.owner()))        # it never had a check before and would wait every time
            self.assertIsNone(q.claim({"name": "me", "job_id": key}, None, None))
            q.cancel(key)
        free = [7000]
        with patch.object(host_info, "_physical_ram_mib", side_effect=lambda available=False: free[0] if available else 32000):
            key = q.submit(dict(job, client=broker.owner()))
            me = {"name": "me", "job_id": key}
            self.assertIsNone(q.claim(me, None, None))
            self.assertEqual(q.status(key)["usage"]["blocked_reason"], "shared_ram")
            for _ in range(11):
                now[0] += 5
                self.assertIsNone(q.claim(me, None, None))
            now[0] += 5
            self.assertIsNone(q.claim(me, None, None))
            free[0] = 12192
            lease = q.claim(me, None, None)
            self.assertIsNotNone(lease)
            self.assertNotIn("ram_note", lease["usage"])
            q.finish(lease, {"ok": True})
        with patch.object(host_info, "_physical_ram_mib", side_effect=lambda available=False: 9000 if available else 32000):
            key = q.submit(dict(job, client=broker.owner()))
            me = {"name": "me", "job_id": key}
            self.assertIsNone(q.claim(me, None, None))
            self.assertEqual(q.status(key)["usage"]["blocked_reason"], "shared_ram")
            for _ in range(11):
                now[0] += 5
                self.assertIsNone(q.claim(me, None, None))
            now[0] += 5
            self.assertIsNone(q.claim(me, None, None))
            q.cancel(key)
            with patch("comfy_memory.held_mib", return_value=7400):     # a warm helper already holds most of what it needs
                key = q.submit(dict(job, client=broker.owner()))
                lease = q.claim({"name": "me", "job_id": key, "ticket": True}, None, None)
                self.assertEqual(lease["id"], key)
                q.finish(lease, {"ok": True})

    def test_both_cards_cannot_promise_more_ram_than_installed_and_alone_job_checks_free_ram(self):
        # 1. Two cards together cannot promise more RAM than installed (even when swap/credit inflates available).
        peer = dict(id="p1", card="cuda:0", job=json.dumps({"name": "a", "transient": True, "resources": {"ram_mib": 20000}}),
                    prompt_id="sent", usage="{}", process=json.dumps(broker.owner()))
        job = {"model": "minglayer", "resources": {"ram_mib": 19500}}
        with patch("comfy_memory.held_mib", return_value=20000), \
                patch.object(host_info, "_physical_ram_mib", side_effect=lambda available=False: 26000 if available else 32768):
            # Peer took 20000 (pending=0) and available=26000 (>= 19500+6144), yet 20000+19500=39500 > 32768 must block!
            reason = broker.Broker.ram_wait(job, [peer], home=self.home)
            self.assertIsNotNone(reason)
            self.assertIn("32768 MiB installed", reason)

        # 2. A job alone on a >=24 GiB host without require_available_ram must still check free RAM.
        with patch.object(host_info, "_physical_ram_mib", side_effect=lambda available=False: 10000 if available else 94000):
            reason = broker.Broker.ram_wait(job, [], home=self.home)
            self.assertIsNotNone(reason)
            self.assertIn("10000 MiB available", reason)
            # An estimate alone does not waive its reserve or the system headroom.
            self.assertIsNotNone(broker.Broker.ram_wait(job, [], home=self.home, waited=59))
            why, alone, note = broker.Broker.ram_check(job, [], home=self.home, waited=60)
            self.assertTrue(alone)
            self.assertIn("19740 MiB short", why)
            self.assertIsNone(note)

        # 3. The unallocated peer reservation and the 10 GiB floor both count on a large host.
        peer_fresh = dict(id="p2", card="cuda:0", job=json.dumps({"name": "a", "transient": True, "resources": {"ram_mib": 20000}}),
                          prompt_id=None, usage="{}", process=json.dumps(broker.owner()))
        with patch("comfy_memory.held_mib", return_value=0), \
                patch.object(host_info, "_physical_ram_mib", side_effect=lambda available=False: 40000 if available else 94000):
            # 20000 + 19500 = 39500 <= 40000, leaving only 500 MiB: must wait.
            self.assertIsNotNone(broker.Broker.ram_wait(job, [peer_fresh], home=self.home))
        with patch("comfy_memory.held_mib", return_value=0), \
                patch.object(host_info, "_physical_ram_mib", side_effect=lambda available=False: 49740 if available else 94000):
            self.assertIsNone(broker.Broker.ram_wait(job, [peer_fresh], home=self.home))

    def test_two_jobs_keep_the_size_based_headroom(self):
        first, lease, second, key = self.pair()
        for total, needed in ((16000, 16000), (32000, 16000), (94000, 16000)):       # nothing loaded: both in full
            with patch.object(host_info, "_physical_ram_mib", side_effect=lambda available=False: needed - 1 if available else total):
                self.assertIsNone(second.claim({"name": "second", "job_id": key}, None, []))
        first.heartbeat(lease, {"prompt_id": "sent"})
        with patch.object(comfy_server, "server_pid", return_value=5), patch("comfy_memory.held_mib", return_value=8000 + 6144):
            for total, rest in ((19000, 2375), (20000, 2500), (32000, 4000), (94000, 10240)):
                for free in (8000 + rest - 1, 8000 + rest):
                    with patch.object(host_info, "_physical_ram_mib", side_effect=lambda available=False: free if available else total):
                        reason = broker.Broker.ram_wait({"resources": {"ram_mib": 8000}}, second._peers(self.home, second.path), home=self.home)
                        self.assertEqual(reason is None, free == 8000 + rest, (total, free))

    def test_what_a_warm_server_grew_never_lowers_a_reservation(self):
        q = broker.Broker(self.home)
        self.addCleanup(q.close)
        graph = {"model": "unknown", "port": 8188, "weights": {"a": 20 * 2**30}}
        for _ in range(3):
            key = q.submit(graph)
            self.assertEqual(q.status(key)["job"]["resources"]["ram_mib"], broker.ram_reservation(graph))
            q.finish(q.claim("worker", None, []), {"ok": True, "lease_ram_mib": 300})
        inside = dict(graph, resources={"ram_beside_mib": 1500, "ram_step_mib": 21504})
        key = q.submit(inside)
        self.assertEqual(q.status(key)["job"]["resources"]["ram_mib"], 21504)

    def test_a_call_inside_layerise_reserves_its_own_ram_and_what_the_step_holds(self):
        import broker_runner
        import job_fit
        import step_measure

        q = broker.Broker(self.home)
        self.addCleanup(q.close)
        for peak in (25000, 5400, 6100):
            q.submit(dict(model="sam3", transient=True))
            q.finish(q.claim("worker", None, []), {"ok": True, "lease_ram_mib": peak})
        beside, taken = job_fit.layerise_process_mib(), []

        class Seen(Exception):
            pass

        def submit(self, job, *args, **kwargs):
            key = real(self, job, *args, **kwargs)
            taken.append(self.status(key)["job"]["resources"])
            self.cancel(key)
            raise Seen

        def reserved(job, **extra):
            run = dict(priority=1, name="n", manifest="m", step="s", owner={}, ram_mib=21504, **extra)
            token = step_measure.current.set(step_measure.Observation("scope", run_lease=run))
            try:
                with self.assertRaises(Seen), broker_runner.gpu(job, 1, lambda: None, home=self.home):
                    pass
            finally:
                step_measure.current.reset(token)
            return taken[-1]["ram_mib"]

        real = broker.Broker.submit
        edit = dict(model="layerise", resources=dict(vram_mib=12177, ram_own_mib=11622))
        finder = dict(model="sam3", transient=True, resources=dict(vram_mib=6000),
                      ram_hint={"size": "small", "prompts": "few"})
        unknown = dict(model="layerise", resources=dict(vram_mib=12177))
        import lease_ram
        finder_own = lease_ram.helper_mib(finder)
        with patch.object(broker.Broker, "submit", submit):
            self.assertEqual(reserved(edit, ram_beside_mib=beside), 11622 + beside)
            self.assertEqual(reserved(finder, ram_beside_mib=beside), finder_own + beside)
            self.assertEqual(reserved(unknown, ram_beside_mib=beside), 21504)       # no figure of its own
            self.assertEqual(set(taken[-1]) - {"vram_mib", "ram_mib", "ram_basis", "source"}, set())
            for job in (edit, unknown):                                     # non-transient ComfyUI steps keep step ram
                self.assertEqual(reserved(job), 21504)
            self.assertEqual(reserved(finder), finder_own)                  # transient helper keeps its own figure

    def test_the_layerise_process_counts_by_the_size_of_its_picture(self):
        import job_fit
        from PIL import Image

        for size, seen in (((1216, 832), 1230), ((864, 1536), 1275), ((4096, 3277), 5941)):
            path = Path(self.home) / "picture.png"
            Image.new("L", size).save(path)
            need = job_fit.layerise_process_mib(path)
            self.assertGreaterEqual(need, seen)
            self.assertLess(need, seen * 1.2)
        self.assertEqual(job_fit.layerise_process_mib(Path(self.home) / "none.png"), need)     # unknown counts as large

    def test_only_the_default_klein_files_have_a_figure_inside_layerise(self):
        import broker_runner
        import model_profiles

        files = model_profiles.selected([{"id": "e", "kind": "edit"}])["klein"]["files"].values()
        graph = {str(k): {"class_type": "Loader", "inputs": {"name": f}} for k, f in enumerate(files)}
        rows = [({"model": "klein", "weights_mib": 9574}, {})]
        import capacity
        with patch.object(capacity, "selections", return_value=rows):
            self.assertEqual(broker_runner.default_klein_mib(graph, {}), 11622)
            graph["9"] = {"class_type": "LoraLoader", "inputs": {"name": "extra.safetensors"}}
            self.assertIsNone(broker_runner.default_klein_mib(graph, {}))

    def test_cuda_checks_without_vram_estimates_wait_only_when_using_card(self):
        self.enterContext(patch.object(host_info, "_physical_ram_mib", return_value=30000))
        import job_fit
        import steer

        with patch.dict(os.environ, ARTPIPE_GPU_DEVICE="cuda:0"):
            first = broker.Broker(self.home)
        self.addCleanup(first.close)
        first.submit(dict(name="video", resources=dict(ram_mib=22528)))
        lease = first.claim("video", None, [])
        host = {"device_resolution": {"device": self.cards[0]}}
        steps = [dict(kind="audioqa", device="cuda", prompt="waves"),
                 dict(kind="dircheck", identity_check=True, identity_device="cuda"),
                 dict(kind="audioqa", device="cuda"),
                 dict(kind="dircheck", identity_check=True, identity_device="cpu")]
        rows = job_fit.rows(steps, host, [], steer.backend)
        broker.Broker.mark_ram_waits(self.home, rows)
        self.assertEqual([r["verdict"] for r in rows], ["here", "here", "now", "now"])
        for row in rows[:2]:
            self.assertIn("video on cuda:0", row["reason"])
        row = dict(verdict="here", vram_mib=None, ram_mib=None, reason="GPU memory unknown")
        broker.Broker.mark_ram_waits(self.home, [row])
        self.assertIn("GPU memory unknown", row["reason"])
        self.assertIn("video on cuda:0", row["reason"])
        first.finish(lease, {"ok": True})

    def test_helper_reserves_ram_on_submission_and_releases_it_at_finish(self):
        with patch.dict(os.environ, ARTPIPE_GPU_DEVICE="cuda:0"):
            first = broker.Broker(self.home)
        second = broker.Broker(self.home)
        for q in (first, second):
            self.addCleanup(q.close)
        key = first.submit(dict(model="sam3", transient=True, resources=dict(vram_mib=6000)))
        lease = first.claim("segment", None, [])
        second.submit(dict(model="klein", resources=dict(ram_mib=11622)))
        with patch.object(host_info, "_physical_ram_mib", return_value=53000):
            both = second.claim("draw", None, [])
            self.assertTrue(both)
        second.finish(both, {"ok": True})
        amount = first.status(key)["job"]["resources"]["ram_mib"]
        self.assertGreaterEqual(amount, 4096)
        draw = second.submit(dict(model="klein", resources=dict(ram_mib=11622)))
        with patch.object(host_info, "_physical_ram_mib", return_value=11622 + amount - 1):
            self.assertIsNone(second.claim("draw", None, []))
            reason = second.status(draw)["usage"]["reason"]
            self.assertIn("sam3", reason)
            self.assertIn(f"{amount} MiB", reason)
            first.finish(lease, {"ok": True})
            self.assertTrue(second.claim("draw", None, []))

    def test_unprofiled_helper_reserves_weights_plus_headroom(self):
        q = broker.Broker(self.home)
        self.addCleanup(q.close)
        job = dict(model="new", transient=True, weights={"m": 10000 * 2**20 + 1})
        key = q.submit(job)
        self.assertGreater(q.status(key)["job"]["resources"]["ram_mib"], 10001)
        self.assertNotIn("resources", job)

    def test_other_card_ram_wait(self):
        with patch.dict(os.environ, ARTPIPE_GPU_DEVICE="cuda:0"):
            first = broker.Broker(self.home)
        second = broker.Broker(self.home)
        for q in (first, second):
            self.addCleanup(q.close)
        first.submit(dict(name="training", step="sample", resources=dict(ram_mib=16384)))
        lease = first.claim("trainer", None, [])
        self.enterContext(patch.object(host_info, "_physical_ram_mib", return_value=30000))
        key = second.submit(dict(model="vace", step="drift", resources=dict(vram_mib=14146)))
        self.assertIsNone(second.claim("halo", None, []))
        position = broker.positions(self.home, [key])[key]
        self.assertEqual(position["blocked_reason"], "shared_ram")
        for detail in ("cuda:0", "training", "16384 MiB", "22338 MiB"):
            self.assertIn(detail, position["reason"])
        rows = [dict(verdict="now", vram_mib=14146, ram_mib=None)]
        broker.Broker.mark_ram_waits(self.home, rows)
        self.assertEqual((rows[0]["verdict"], rows[0]["reason"]), ("here", position["reason"]))
        with patch.object(host_info, "_physical_ram_mib", return_value=32000):
            rows = [dict(verdict="now", vram_mib=14146, ram_mib=None, ram_reservation_mib=n) for n in (16384, 8000)]
            broker.Broker.mark_ram_waits(self.home, rows)
            self.assertEqual([r["verdict"] for r in rows], ["here", "now"])
            self.assertIn("reserves 16384 MiB", rows[0]["reason"])
        out = self.home / "output/artpipe"
        folder = out / "halo"
        folder.mkdir(parents=True)
        with patch.object(main, "ROOT", self.home), patch.object(main, "OUT", out):
            main.write(folder / "manifest.json", dict(
                id="halo", state="running", owner=broker.owner(), manifest="output/artpipe/halo/manifest.json",
                job={"steps": [dict(id="drift", kind="guidedvideo", engine="vace")]},
                steps=[dict(id="drift", state="running", graphs=[{"queue_id": key}])]))
            with patch.object(sys, "argv", ["art", "status", "halo"]):
                self.assertEqual(main.main()["warning"],
                                 position["reason"] + " It starts when memory is free. Leave other jobs running.")
            with patch.object(sys, "argv", ["art", "doctor", "--run", "halo"]), patch.object(
                    main, "doctor", return_value={"ok": True}):
                self.assertIn(position["reason"], main.main()["warnings"])
        first.finish(lease, {"ok": True})
        self.assertTrue(second.claim("halo", None, []))
        self.assertNotIn("reason", broker.positions(self.home, [key])[key])

    def test_route_sees_the_same_peer_ram_wait_as_doctor(self):
        import installation

        with patch.dict(os.environ, ARTPIPE_GPU_DEVICE="cuda:0"):
            peer = broker.Broker(self.home)
        self.addCleanup(peer.close)
        peer.submit(dict(name="training", step="sample", resources=dict(ram_mib=16384)))
        lease = peer.claim("trainer", None, [])
        card = dict(self.cards[0], free_mib=23000)
        host = dict(devices=[card], device_resolution=dict(device=card), ram_mib=64000, ram_available_mib=17000)
        installed = SimpleNamespace(problems=[], required=[], download=0)
        with (patch.object(main, "runtime_home", self.home), patch.object(main, "diagnostic_hardware", return_value=host),
              patch.object(main, "comfy_cache", return_value=None), patch.object(installation, "Plan", return_value=installed),
              patch.object(host_info, "_physical_ram_mib", return_value=17000)):
            def route():
                return main.routes_for_host(["cutout"], full=True)["ways"][0]
            way = route()
            row = dict(way["doctor"][0])
            broker.Broker.mark_ram_waits(self.home, [row])
            self.assertIn("training on cuda:0", row["reason"])
            self.assertEqual(way["verdict"], "here: " + row["reason"])
            peer.finish(lease, {"ok": True})
            self.assertEqual(route()["verdict"], "now")

    def test_shared_workers_of_one_card_reserve_ram_too(self):
        with patch.dict(os.environ, ARTPIPE_GPU_DEVICE="cuda:0"):
            one, two = broker.Broker(self.home), broker.Broker(self.home)
        other = broker.Broker(self.home)
        for q in (one, two, other):
            self.addCleanup(q.close)
        self.enterContext(patch.object(gpu_admission, "physical_sample", return_value=dict(
            device="card", total_vram_mib=16000, free_vram_mib=15000, utilization_pct=0)))
        owners = [dict(broker.owner(), pid=os.getpid() + i) for i in (0, 1)]

        def shared(queue, who, **ram):
            job = {"client": who, "transient": True, "share_gpu": True, "resources": dict(
                ram, vram_mib=2000, source="measured_step", measured_worker_mib=2000, shared_floor_mib=2000)}
            return {"name": "worker", "job_id": queue.submit(job)}

        def claim(queue, who, worker, free):
            with patch.object(broker, "owner", return_value=who), patch.object(broker, "owner_exited", return_value=False), \
                    patch.object(host_info, "_physical_ram_mib", side_effect=lambda available=False: free if available else 64000):
                lease = queue.claim(worker, None, [])
                if lease:
                    queue.heartbeat(lease, {})
                return lease

        other.submit({"resources": {"ram_mib": 8000}})
        busy = claim(other, broker.owner(), "other", 24500)
        self.assertTrue(claim(one, owners[0], shared(one, owners[0], ram_mib=8000), 24500)["usage"]["shared_gpu"])
        worker = shared(two, owners[1], ram_mib=8000)
        self.assertIsNone(claim(two, owners[1], worker, 24500))     # 24000 plus headroom
        other.finish(busy, {"ok": True})
        self.assertIsNone(claim(two, owners[1], worker, 15000))     # the worker beside it counts without another card
        with sqlite3.connect(two.path) as db:
            db.execute("UPDATE jobs SET job=json_remove(job,'$.resources.ram_mib') WHERE id=?", (worker["job_id"],))
        db.close()
        self.assertIsNone(claim(two, owners[1], worker, 14000))     # older queued ticket still reserves the transient fallback (6144 MiB)
        with sqlite3.connect(two.path) as db:
            db.execute("UPDATE jobs SET job=json_set(job,'$.resources.ram_mib',8000) WHERE id=?", (worker["job_id"],))
        db.close()
        self.assertTrue(claim(two, owners[1], worker, 24500)["usage"]["shared_gpu"])

    def alone(self, gib, free, job):
        """(seconds until a job alone starts or None, last reason or the refusal, the note of its lease) on a machine of `gib` GiB."""
        now = [1000.0]
        q = broker.Broker(self.home, clock=lambda: now[0], server=SimpleNamespace(PORT=8190, releasable_ram_mib=lambda: 0))
        self.addCleanup(q.close)
        with patch.object(host_info, "_physical_ram_mib", side_effect=lambda available=False: free if available else gib * 1024):
            try:
                key = q.submit(dict(job, client=broker.owner()))
            except lease_ram.InsufficientRAM as refused:
                return None, str(refused), None
            me, said = {"name": "me", "job_id": key}, None
            for second in (*range(0, 70, 1), *range(70, 3610, 5)):
                now[0] = 1000.0 + second
                try:
                    lease = q.claim(me, None, None)
                except lease_ram.InsufficientRAM as ended:
                    q.cancel(key)
                    return None, str(ended), second
                if lease:
                    q.finish(lease, {"ok": True})
                    return second, said, lease["usage"].get("ram_note")
                said = q.status(key)["usage"]["reason"]
                listed = next(row for row in q.list() if row["id"] == key)
                self.assertIn(said, json.dumps(listed))     # whoever looks at the queue list reads why

    def test_a_job_alone_never_waits_without_end_on_16_24_and_32_gigabytes(self):
        edit = {"model": "edit", "port": 8188, "weights": {"a": 9 * 2**30, "b": 8 * 2**30}, "resources": {"vram_mib": 12000}}
        guess = {"model": "nobody_measured_this", "transient": True, "resources": {"vram_mib": 20000}}       # 28192 MiB
        search = lambda tier: {"model": "sam3", "transient": True, "resources": {}, "ram_hint": {"size": "large", "prompts": tier, "sam3_chunked": 1}}  # noqa: E731

        # Weights are read from the file, so an edit starts at once with room for the work beside them.
        for gib, free in ((16, 12000), (24, 20000), (32, 27000)):
            started, _, note = self.alone(gib, free, edit)
            self.assertEqual(started, 0, gib)
            if gib < 32:
                self.assertIn("17408 MiB of mapped weights", note)
            else:
                self.assertIsNone(note)
        # An estimate that never fits within the headroom ends with a reason.
        for gib, free in ((16, 12000), (24, 20000), (32, 27000)):
            started, why, ended = self.alone(gib, free, guess)
            self.assertEqual((started, ended), (None, 3600), gib)
            self.assertIn("28192 MiB", why)
            self.assertIn("headroom", why)
        # With chunked SAM 3 search, heavy search now fits on a 16 GB machine and starts at once.
        self.assertEqual(self.alone(16, 14000, search("heavy"))[0], 0)
        self.assertEqual(self.alone(16, 14000, search("many"))[0], 0)
        # A reading above the installed memory is refused at once, with both numbers (and the smaller way when one fits).
        vlarge_heavy = {"model": "sam3", "transient": True, "resources": {}, "ram_hint": {"size": "vlarge", "prompts": "heavy", "sam3_chunked": 1}}
        started, why, second = self.alone(4, 3500, vlarge_heavy)
        self.assertEqual((started, second), (None, None))
        for detail in ("4297 MiB", "4096 MiB installed"):
            self.assertIn(detail, why)
        # Both the measured workload's reservation and the headroom have to fit.
        self.assertEqual(self.alone(24, 9216, search("heavy"))[0], 0)
        started, why, second = self.alone(24, 3500, search("heavy"))
        self.assertEqual((started, second), (None, 3600))
        for detail in ("waited alone for 60 minutes", "3500 MiB available", "3072 MiB headroom"):
            self.assertIn(detail, why)
        self.assertEqual(self.alone(16, 14000, search("heavy"))[0::2], (0, None))

    def test_a_job_behind_others_never_ends_for_its_long_wait(self):
        now = [1000.0]
        with patch.dict(os.environ, ARTPIPE_GPU_DEVICE="cuda:0"):
            first = broker.Broker(self.home, clock=lambda: now[0])
        second, beside = broker.Broker(self.home, clock=lambda: now[0]), broker.Broker(self.home, clock=lambda: now[0])
        for q in (first, second, beside):
            q.ttl = 50000       # nobody keeps these leases alive here
            self.addCleanup(q.close)
        free = [13000]
        self.enterContext(patch.object(host_info, "_physical_ram_mib", side_effect=lambda available=False: free[0] if available else 94000))
        big = second.submit({"model": "sam3", "transient": True, "ram_hint": {"size": "large", "prompts": "heavy", "sam3_chunked": 1}, "client": broker.owner()})
        small = {"resources": {"ram_mib": 2000}, "client": broker.owner()}
        ask = lambda q, key: q.claim({"name": "me", "job_id": key}, None, [])  # noqa: E731

        def alone(seconds):
            for _ in range(0, seconds, 5):
                now[0] += 5
                self.assertIsNone(ask(second, big))
            return second.status(big)["usage"]

        self.assertIsNone(ask(second, big))
        self.assertEqual(alone(3000)["ram_alone_for"], 3000)
        # Two hours in which another job has this card: nobody looks at the memory, and none of it counts.
        running = ask(beside, beside.submit(small))
        self.assertTrue(running)
        now[0] += 7200
        self.assertIsNone(ask(second, big))
        beside.finish(running, {"ok": True})
        self.assertEqual(alone(100)["ram_alone_for"], 3095)
        # Hours beside a job of the other card: the count starts again.
        running = ask(first, first.submit(small))
        self.assertTrue(running)
        for _ in range(8):
            now[0] += 3600
            self.assertIsNone(ask(second, big))
            self.assertNotIn("ram_alone_for", second.status(big)["usage"])
        first.finish(running, {"ok": True})
        self.assertEqual(alone(3000)["ram_alone_for"], 2995)
        free[0] = 60000
        self.assertTrue(ask(second, big))

    def test_a_job_alone_asks_the_idle_server_of_the_other_card_before_it_counts_as_held_outside(self):
        now, free, asked = [1000.0], [6000], []

        def api(path, body=None, *, port=None, timeout=None):
            asked.append((path, port))
            if path == "/free":
                free[0] += 30000
            return {"queue_running": busy, "queue_pending": []}

        busy = []
        with patch.dict(os.environ, ARTPIPE_GPU_DEVICE="cuda:0"):
            first = broker.Broker(self.home, clock=lambda: now[0])
        second = broker.Broker(self.home, clock=lambda: now[0], server=SimpleNamespace(PORT=8190, api=api, releasable_ram_mib=lambda: 0))
        for q in (first, second):
            self.addCleanup(q.close)
        (self.home / "output").mkdir(exist_ok=True)
        for name in ("comfyui.lock", "comfyui-8190.lock"):
            (self.home / "output" / name).write_text("{}")
        self.enterContext(patch.object(host_info, "_physical_ram_mib", side_effect=lambda available=False: free[0] if available else 94000))
        self.enterContext(patch.object(comfy_server, "server_pid", side_effect=lambda home, port: port))
        self.enterContext(patch("comfy_memory.offloaded_mib", return_value=30000))
        key = second.submit({"model": "sam3", "transient": True, "ram_hint": {"size": "large", "prompts": "heavy", "sam3_chunked": 1}, "client": broker.owner()})

        def claim():
            now[0] += 5
            second._beside_asked = float("-inf")
            return second.claim({"name": "me", "job_id": key}, None, [])

        for _ in range(3):
            self.assertIsNone(claim())
        self.assertEqual(asked, [])                 # the first seconds are for helpers that give memory back by themselves
        with render_lock.file_lock(first.folder / "render.lock"):
            self.assertIsNone(claim())
            self.assertEqual(asked, [])             # its card works
        busy.append(1)
        self.assertIsNone(claim())
        self.assertEqual(asked, [("/queue", 8188)])  # somebody uses it without our queue
        busy.clear()
        self.assertTrue(claim())
        self.assertEqual(asked[-1], ("/free", 8188))

    def test_a_job_that_waited_long_for_the_other_card_gets_its_turn(self):
        now = [1000.0]
        with patch.dict(os.environ, ARTPIPE_GPU_DEVICE="cuda:0"):
            first = broker.Broker(self.home, clock=lambda: now[0])
        second = broker.Broker(self.home, clock=lambda: now[0])
        for q in (first, second):
            q.ttl = 5000        # nobody keeps these leases alive here
            self.addCleanup(q.close)
        self.enterContext(patch.object(host_info, "_physical_ram_mib", side_effect=lambda available=False: 23500 if available else 24576))
        big = second.submit({"resources": {"ram_mib": 20000}, "client": broker.owner()})
        small = {"resources": {"ram_mib": 8000}, "client": broker.owner()}
        ask = lambda q, key: q.claim({"name": "me", "job_id": key}, None, [])  # noqa: E731
        running = ask(first, first.submit(small))
        self.assertIsNone(ask(second, big))
        for waited, goes in ((120, True), (240, False)):
            while now[0] < 1000.0 + waited:
                now[0] += 30
                self.assertIsNone(ask(second, big))
            first.finish(running, {"ok": True})
            following = first.submit(small)
            running = ask(first, following)
            self.assertEqual(bool(running), goes)
        self.assertIn("on cuda:1 gets its turn", first.status(following)["usage"]["reason"])
        lease = ask(second, big)
        self.assertTrue(lease)
        second.finish(lease, {"ok": True})
        self.assertTrue(ask(first, following))

    def test_longest_ram_waiter_across_two_cards_keeps_turn_through_wake_and_vram_probe(self):
        now = [1000.0]
        with patch.dict(os.environ, ARTPIPE_GPU_DEVICE="cuda:0"):
            first = broker.Broker(self.home, clock=lambda: now[0])
        second = broker.Broker(self.home, clock=lambda: now[0])
        for q in (first, second):
            q.ttl = 5000
            self.addCleanup(q.close)
        free = [26000]
        self.enterContext(patch.object(host_info, "_physical_ram_mib", side_effect=lambda available=False: free[0] if available else 64000))
        self.enterContext(patch.object(lease_ram, "measured_mib", side_effect=lambda job: job.get("measured")))
        self.enterContext(patch.object(broker.Broker, "_held_ram", side_effect=lambda home, row, job, child: (row["id"], job.get("holds", 0))))
        small = {"name": "small", "holds": 4000, "resources": {"ram_mib": 6000}, "client": broker.owner()}
        big_a = {"name": "big_a", "measured": 20000, "resources": {"ram_mib": 24000, "vram_mib": 12000, "source": "measured_cold"}, "client": broker.owner()}
        big_b = {"name": "big_b", "measured": 20000, "resources": {"ram_mib": 24000}, "client": broker.owner()}

        def ask(q, key, later=0, cap=None):
            now[0] += later
            return q.claim({"name": "me", "job_id": key}, cap, [])

        # A running small job on cuda:0 holds RAM so big_a and later big_b on cuda:1 block on shared_ram.
        running = ask(first, first.submit(small))
        self.assertTrue(running)
        key_a = second.submit(big_a)
        self.assertIsNone(ask(second, key_a, 1))
        self.assertEqual(second.status(key_a)["usage"]["blocked_reason"], "shared_ram")
        # big_a waits 60s before big_b arrives, then both wait past RAM_TURN_SECONDS (180s).
        for _ in range(2):
            self.assertIsNone(ask(second, key_a, 30))
        key_b = second.submit(big_b, priority=3)
        self.assertIsNone(ask(second, key_b, 1))
        self.assertEqual(second.status(key_b)["usage"]["blocked_reason"], "shared_ram")
        for _ in range(6):
            now[0] += 30
            self.assertIsNone(ask(second, key_a))
            self.assertIsNone(ask(second, key_b))
        # A transient VRAM shortage on big_a must preserve ram_blocked_since when VRAM clears.
        orig_since = second.status(key_a)["usage"]["ram_blocked_since"]
        self.assertIsNone(ask(second, key_a, 1, cap={"total_vram_mib": 24000, "free_vram_mib": 4000, "available_vram_mib": 4000}))
        self.assertEqual(second.status(key_a)["usage"].get("ram_blocked_since"), orig_since)
        self.assertIsNone(ask(second, key_a, 1, cap={"total_vram_mib": 24000, "free_vram_mib": 20000, "available_vram_mib": 20000}))
        self.assertEqual(second.status(key_a)["usage"]["blocked_reason"], "shared_ram")
        self.assertEqual(second.status(key_a)["usage"]["ram_blocked_since"], orig_since)

        # Running job finishes and RAM opens up: even after _wake_shared_ram flips big_a to queued,
        # neither a fresh small job on cuda:0 nor the shorter-waiting big_b may steal the free RAM window from big_a.
        first.finish(running, {"ok": True})
        free[0] = 32000
        with second._db(True) as db:
            second._wake_shared_ram(db)
        self.assertEqual(second.status(key_a)["state"], "queued")
        self.assertIn("so that big_a on cuda:1 gets its turn", second.status(key_b)["usage"]["reason"])
        intruder = first.submit(small)
        self.assertIsNone(ask(first, intruder, 1))
        self.assertIn("so that big_a on cuda:1 gets its turn", first.status(intruder)["usage"]["reason"])
        self.assertIsNone(ask(second, key_b, 1))

        # big_a (longest waiter) gets the first free window; once it finishes, big_b (next longest) beats intruder.
        lease_a = ask(second, key_a, 1, cap={"total_vram_mib": 24000, "free_vram_mib": 20000, "available_vram_mib": 20000})
        self.assertTrue(lease_a)
        second.finish(lease_a, {"ok": True})
        self.assertIsNone(ask(first, intruder, 1))
        self.assertIn("so that big_b on cuda:1 gets its turn", first.status(intruder)["usage"]["reason"])
        lease_b = ask(second, key_b, 1)
        self.assertTrue(lease_b)
        second.finish(lease_b, {"ok": True})
        self.assertTrue(ask(first, intruder, 1))

    def turn(self, free, need, reserves):
        """A big job that waits on the first card for the memory of a small one on the second, 1000 seconds long."""
        now = [1000.0]
        with patch.dict(os.environ, ARTPIPE_GPU_DEVICE="cuda:0"):
            first = broker.Broker(self.home, clock=lambda: now[0])
        second = broker.Broker(self.home, clock=lambda: now[0])
        for q in (first, second):
            q.ttl = 5000
            self.addCleanup(q.close)
        self.enterContext(patch.object(host_info, "_physical_ram_mib", side_effect=lambda available=False: free[0] if available else 94000))
        self.enterContext(patch.object(lease_ram, "measured_mib", side_effect=lambda job: job.get("measured")))
        self.enterContext(patch.object(broker.Broker, "_held_ram", side_effect=lambda home, row, job, child: (row["id"], job["holds"])))
        big = {"name": "big", "measured": need, "resources": {"ram_mib": reserves}, "client": broker.owner()}
        small = {"name": "small", "holds": 6000, "resources": {"ram_mib": 8000}, "client": broker.owner()}

        def ask(q, key, later=0):
            now[0] += later
            return q.claim({"name": "me", "job_id": key}, None, [])

        running = ask(second, second.submit(small))
        self.assertTrue(running)
        waiting = first.submit(big)
        for _ in range(35):
            self.assertIsNone(ask(first, waiting, 30))
        return first, second, waiting, small, running, ask

    def test_a_job_that_waited_long_holds_back_its_own_card_too(self):
        free = [45000]
        first, second, big, small, running, ask = self.turn(free, 34000, 40000)
        beside = first.submit(small)
        self.assertIsNone(ask(first, beside))       # 45000 free and 6000 to come back: enough for the big one plus headroom
        self.assertIn("so that big on cuda:0 gets its turn", first.status(beside)["usage"]["reason"])
        second.finish(running, {"ok": True})
        free[0] = 51000
        following = second.submit(small)
        self.assertIsNone(ask(second, following))
        self.assertIsNone(ask(first, beside, 1))
        self.assertIsNone(ask(second, following, 1))
        lease = ask(first, big, 1)
        self.assertTrue(lease)
        first.finish(lease, {"ok": True})
        self.assertTrue(ask(first, beside, 1))

    def test_a_job_that_cannot_start_when_the_others_end_holds_back_nobody(self):
        first, second, big, small, running, ask = self.turn([25000], 34000, 40000)
        self.assertTrue(ask(first, first.submit(small)))
        second.finish(running, {"ok": True})
        self.assertTrue(ask(second, second.submit(small)))
        self.assertIn("MiB short", first.status(big)["usage"]["reason"])

    def test_a_program_that_lives_and_no_longer_asks_loses_its_turn(self):
        free = [45000]
        first, second, big, small, running, ask = self.turn(free, 34000, 40000)
        beside, following = first.submit(small), second.submit(small)
        second.finish(running, {"ok": True})
        free[0] = 51000
        self.assertIsNone(ask(first, beside, 10))
        self.assertIsNone(ask(second, following, 10))
        lease = ask(first, beside, 50)              # its owner is this living process, silent for more than a minute
        self.assertTrue(lease)
        self.assertTrue(ask(second, following))
        # It asks again: the 15 minutes start anew, and only then does it hold the others back once more.
        free[0] = 45000
        first.finish(lease, {"ok": True})
        self.assertIsNone(ask(first, big, 5))
        lease = ask(first, beside := first.submit(small), 1)
        self.assertTrue(lease)
        for _ in range(35):
            ask(first, big, 30)
        first.finish(lease, {"ok": True})
        self.assertIsNone(ask(first, first.submit(small), 1))

    def test_a_job_that_asks_but_does_not_start_loses_its_turn(self):
        free = [30000]
        first, second, big, small, running, ask = self.turn(free, 34000, 40000)
        free[0] = 60000                             # enough beside the running job, but another program holds the card of the big one
        second.finish(running, {"ok": True})
        following = second.submit(small)
        with patch.object(first, "_try_lock", return_value=False):
            for _ in range(6):
                self.assertIsNone(ask(first, big, 30))
                self.assertIsNone(ask(second, following))
            self.assertIsNone(ask(first, big, 30))
            self.assertIsNone(ask(first, big, 30))
            self.assertTrue(ask(second, following))

    def test_a_ram_turn_does_not_count_the_same_server_cache_twice(self):
        first, second, big, small, running, ask = self.turn([25000], 34000, 40000)
        # A lease can still be active while its ComfyUI queue is idle, after the prompt
        # completes and before the caller collects it. The two readings overlap.
        with patch.object(first.server, "releasable_ram_mib", return_value=6000):
            self.assertTrue(ask(first, first.submit(small)))

    def test_a_ram_turn_does_not_count_a_finished_orphan_prompt(self):
        first, second, big, small, running, ask = self.turn([30000], 34000, 40000)
        # The other card's orphan prompt has ended. Any memory still in the server
        # has already been excluded from the actual fit check's active reservations.
        with patch.object(first, "_finished_prompts", return_value={running["id"]}):
            self.assertTrue(ask(first, first.submit(small)))

    def test_stop_leaves_the_server_of_the_other_card_alone(self):
        lock = self.home / "server.json"
        hangs = RuntimeError("timed out")
        mine, other = (["--cuda-device", f"GPU-{i}"] for i in (1, 0))

        def stop(args, stats=hangs, uuid="GPU-1"):
            lock.write_text(json.dumps({"pid": 7, "args": args}))
            process = Mock()
            env = {"ARTPIPE_CARD_UUID": uuid} if uuid else {}
            with patch.dict(os.environ, env), patch.dict(sys.modules, psutil=SimpleNamespace(TimeoutExpired=TimeoutError)), \
                    patch.multiple(comfy_server, LOCK=lock, GUARD=self.home / "guard", LOCAL=True,
                                   queue=Mock(return_value={"running": 0, "pending": 0}),
                                   _process=Mock(return_value=process), api=Mock(side_effect=[stats])):
                result = comfy_server._stop_idle(None)
            self.assertEqual(process.terminate.called, result["ok"])
            return result

        def answer(name):
            return {"system": {"argv": []}, "devices": [{"name": f"cuda:0 {name}"}]}

        self.assertTrue(stop(mine)["ok"])
        self.assertIn("cuda:1", stop(other)["error"])               # known from its command line, also when it hangs
        self.assertTrue(stop([])["ok"])                             # hangs, and nothing names another card
        self.assertTrue(stop(other, uuid=None)["ok"])               # one card only
        self.cards[1]["name"] = "Small card"
        self.assertTrue(stop([], answer("Same card"))["ok"])
        self.assertIn("Not stopped", stop([], answer("Small card"))["error"])

    def pair(self):
        """A job of 8000 MiB on the first card, one on the second card that has to wait for it."""
        server = SimpleNamespace(PORT=8190, api=lambda *_, **__: self.queue, releasable_ram_mib=lambda: 0)
        self.queue = {"queue_running": [[0, "sent"]], "queue_pending": []}
        with patch.dict(os.environ, ARTPIPE_GPU_DEVICE="cuda:0"):
            first = broker.Broker(self.home, server=server)
        second = broker.Broker(self.home, server=server)
        for q in (first, second):
            self.addCleanup(q.close)
        self.enterContext(patch.object(host_info, "_physical_ram_mib", side_effect=lambda available=False: 15000 if available else 20000))
        job = {"resources": {"ram_mib": 8000}, "port": 8188}
        first.submit(job)
        lease = first.claim("first", None, [])
        key = second.submit(dict(job, client=broker.owner()))
        self.assertIsNone(second.claim({"name": "second", "job_id": key}, None, []))
        return first, lease, second, key

    def test_a_peer_counts_only_with_the_ram_it_has_not_taken_yet(self):
        """Its server took part of the reservation out of the available memory, so that part is not counted again."""
        import comfy_memory

        first, lease, second, key = self.pair()
        self.assertIn("3500 MiB short", second.status(key)["usage"]["reason"])
        me = {"name": "second", "job_id": key}
        held = {}
        self.enterContext(patch.object(comfy_server, "server_pid", side_effect=lambda home, port: port))
        self.enterContext(patch.object(comfy_server, "releasable_ram_mib", return_value=0))
        self.enterContext(patch.object(comfy_memory, "held_mib", side_effect=held.get))

        def doctor(free):
            row = dict(verdict="now", vram_mib=8000, ram_mib=8000)
            with patch.object(host_info, "_physical_ram_mib", side_effect=lambda available=False: free if available else 20000):
                broker.Broker.mark_ram_waits(self.home, [row])
            return row["verdict"]

        held[8188] = 9000
        self.assertEqual(doctor(15999), "here")     # an older cache, this lease has not sent its prompt
        first.heartbeat(lease, {"prompt_id": "sent"})
        for taken, needed in ((None, 18500),        # unreadable: count the full reservation
                              (0, 18500),           # not loaded yet
                              (3000, 15500),        # some already held
                              (6000, 12500),        # most already held
                              (8000, 10500),        # loaded: own need and the headroom
                              (30000, 10500)):      # another model beside it is not credited
            with self.subTest(taken=taken):
                held[8188] = taken and taken + comfy_memory.SERVER_REST_MIB
                self.assertEqual((doctor(needed - 1), doctor(needed)), ("here", "now"))
                with patch.object(host_info, "_physical_ram_mib", side_effect=lambda available=False: needed - 1 if available else 20000):
                    self.assertIsNone(second.claim(me, None, []))
        self.assertIn("8000 MiB reserved, 8000 MiB of it in use", second.status(key)["usage"]["reason"])
        with patch.object(host_info, "_physical_ram_mib", side_effect=lambda available=False: 10500 if available else 20000):
            self.assertTrue(second.claim(me, None, []))

    def test_a_sandbox_child_counts_its_own_memory_and_two_leases_share_one_server(self):
        import comfy_memory

        def row(key, usage=None):
            return dict(id=key, job=json.dumps({"name": key, "port": 8188, "resources": {"ram_mib": 8000}}), prompt_id=key,
                        usage=json.dumps(usage or {}), process=json.dumps(broker.owner()))

        job = {"resources": {"ram_mib": 8000}}
        with (patch.object(comfy_server, "server_pid", return_value=5),
              patch.object(comfy_memory, "held_mib", side_effect={5: 10000 + comfy_memory.SERVER_REST_MIB, 6: 7000}.get)):
            for peers, needed in (([row("a", {"sandbox_child": dict(broker.owner(), pid=6)})], 8000 + 1000 + 4096),
                                  ([row("a"), row("b")], 8000 + 6000 + 4096)):
                for free in (needed - 1, needed):
                    with patch.object(host_info, "_physical_ram_mib", side_effect=lambda available=False: free if available else 32768):
                        self.assertEqual(broker.Broker.ram_wait(job, peers, home=self.home) is None, free == needed)

    def test_pixelmatte_checks_file_cache_headroom_on_both_host_sizes(self):
        job = {"model": "cutout:pixelmatte", "transient": True, "resources": {"ram_mib": 6144}}
        for total in (16384, 32768):
            for free in (15359, 15360):
                with patch.object(host_info, "_physical_ram_mib", side_effect=lambda available=False: free if available else total):
                    self.assertEqual(broker.Broker.ram_wait(job, []) is None, free == 15360)
                    self.assertIsNone(broker.Broker.ram_wait(job, [], waited=120))      # read from the file again, only slower

    def test_idle_helpers_can_see_another_cards_ram_wait(self):
        first, lease, second, key = self.pair()
        self.assertTrue(broker.waiting_for_ram(self.home))
        second.cancel(key)
        self.assertFalse(broker.waiting_for_ram(self.home))
        first.finish(lease, {"ok": True})

    def test_held_ram_is_read_from_the_process_and_unknown_when_it_is_gone(self):
        import comfy_memory

        if sys.platform == "linux":
            self.assertGreater(comfy_memory.held_mib(os.getpid()), 0)
        self.assertIsNone(comfy_memory.held_mib(2**30))
        self.assertIsNone(comfy_server.server_pid(self.home, 8190))
        lock = self.home / "output/comfyui-8190.lock"
        lock.parent.mkdir(parents=True, exist_ok=True)
        lock.write_text(json.dumps({"pid": os.getpid(), "created": 1}))
        with patch.dict(sys.modules, psutil=SimpleNamespace(Process=lambda pid: SimpleNamespace(create_time=lambda: 2))):
            self.assertIsNone(comfy_server.server_pid(self.home, 8190))     # another process has this number now
        with patch.dict(sys.modules, psutil=SimpleNamespace(Process=lambda pid: SimpleNamespace(create_time=lambda: 1))):
            self.assertEqual(comfy_server.server_pid(self.home, 8190), os.getpid())

    def test_a_job_that_waited_for_ram_starts_by_itself_and_keeps_its_place(self):
        first, lease, second, key = self.pair()
        later = second.submit({"resources": {"ram_mib": 8000}, "client": broker.owner()})
        first.finish(lease, {"ok": True})
        # The later one asks first and has to give way, as if the older had never been blocked.
        self.assertIsNone(second.claim({"name": "second", "job_id": later}, lambda: None, []))
        self.assertTrue(second.claim({"name": "second", "job_id": key}, lambda: None, []))
        # What waits on the second card never holds the first one back.
        self.assertTrue(first.submit({"resources": {"ram_mib": 5000}}))
        with patch.object(host_info, "_physical_ram_mib", side_effect=lambda available=False: 16000 if available else 20000):
            self.assertTrue(first.claim("first", None, []))

    def test_sandbox_child_keeps_ram_after_parent_exit(self):
        first, lease, second, key = self.pair()
        child = dict(broker.owner(), pid=-2)
        first.heartbeat(lease, {"sandbox_child": child})
        first.close()
        with sqlite3.connect(first.path) as db:
            db.execute("UPDATE jobs SET process=? WHERE id=?", (json.dumps(dict(child, pid=-1)), lease["id"]))
        db.close()
        me = {"name": "second", "job_id": key}
        dead = {-1}
        with patch.object(broker, "owner_exited", side_effect=lambda p: p and p["pid"] in dead):
            self.assertIsNone(second.claim(me, None, []))
            dead.add(-2)
            self.assertTrue(second.claim(me, None, []))

    def test_a_dead_owner_holds_the_other_card_only_while_its_prompt_runs(self):
        first, lease, second, key = self.pair()
        first.heartbeat(lease, {"prompt_id": "sent"})
        first.close()
        with patch.object(broker, "owner_exited", side_effect=lambda process: process and process.get("pid") == -1):
            with sqlite3.connect(first.path) as db:
                process = json.dumps(dict(broker.owner(), pid=-1))
                db.execute("UPDATE jobs SET process=? WHERE id=?", (process, lease["id"]))
            db.close()
            me = {"name": "second", "job_id": key}
            self.assertIsNone(second.claim(me, None, []))
            self.queue = {"queue_running": [], "queue_pending": []}
            self.assertTrue(second.claim(me, None, []))

    def test_a_queue_that_is_just_being_created_is_empty(self):
        path = self.home / "data/artpipe/cuda-2/broker.sqlite3"
        path.parent.mkdir(parents=True)
        path.touch()
        q = broker.Broker(self.home)
        self.addCleanup(q.close)
        q.submit({"resources": {"ram_mib": 8000}})
        self.assertTrue(q.claim("only", None, []))

    def test_hidden_cards_stay_hidden(self):
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES=""):
            gpu_cards.bind()
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "")
            self.assertEqual(gpu_cards.flags(), [])

    def test_a_saved_job_number_never_means_the_job_of_another_card(self):
        names = {"cuda:0": "dirsprite", "cuda:1": "atlaspack"}
        for name in (*names.values(), "third"):
            (self.home / f"{name}.json").write_text("{}")

        def lane(card, use):
            with patch.dict(os.environ, ARTPIPE_GPU_DEVICE=card), \
                    patch("setup_settings.configured_gpu_device", return_value=card):
                gpu_cards.bind()
                with art_store.database(self.home, job_queue.SCHEMA, folder=gpu_cards.folder(self.home).relative_to(self.home)) as db:
                    result = use(db)
                for key in ("ARTPIPE_CARD_UUID", "CUDA_VISIBLE_DEVICES"):
                    os.environ.pop(key, None)
            return result

        def follow(key, action="cancel", card=None):
            """The card on which the command goes on."""
            args = SimpleNamespace(command="queue", action=action, id=key)
            env = {k: v for k, v in os.environ.items() if k != "ARTPIPE_GPU_DEVICE"} | ({"ARTPIPE_GPU_DEVICE": card} if card else {})
            with (patch.dict(os.environ, env, clear=True), patch.object(main, "ROOT", self.home), patch.object(os, "execv"),
                  patch("setup_settings.configured_gpu_device", return_value=card or "cuda:0")):
                main.follow_card(args)
                return dict(os.environ).get("ARTPIPE_GPU_DEVICE", "cuda:0")

        for card, name in names.items():
            row = lane(card, lambda db: job_queue.add(self.home, db, f"{name}.json", lambda doc: doc))
            self.assertEqual((row["id"], row["card"]), (1, card))
        lane("cuda:1", lambda db: job_queue.add(self.home, db, "third.json", lambda doc: doc))
        for action in ("status", "cancel", "retry"):
            with self.assertRaises(ValueError) as refused:
                follow(1, action)
            for card, name in names.items():
                self.assertRegex(str(refused.exception), f"{name}.*GPU_DEVICE={card} ./art queue {action} 1")
            self.assertEqual(follow(2, action), "cuda:1")
        self.assertEqual(follow(1, card="cuda:1"), "cuda:1")        # a named card always counts
        self.assertEqual(follow(1, card="cuda:0"), "cuda:0")
        self.assertEqual(follow(9), "cuda:0")                       # the command itself says it is unknown
        self.assertEqual([job["card"] for job in lane("cuda:1", job_queue.status)["jobs"]], ["cuda:1"] * 2)
        self.cards.pop(0)
        self.assertEqual(follow(1), "cuda:0")
        self.assertNotIn("card", lane("cuda:0", job_queue.status)["jobs"][0])

    def test_ticket_status_follows_its_database_when_card_is_offline(self):
        q = broker.Broker(self.home)
        self.addCleanup(q.close)
        key = q.submit({})
        self.cards.pop(0)
        os.environ.pop("ARTPIPE_GPU_DEVICE")
        with (patch.object(main, "OUT", self.home / "output/artpipe"), patch.object(os, "execv") as start,
              patch("setup_settings.configured_gpu_device", return_value="cuda:0")):
            main.follow_card(SimpleNamespace(command="queue", action="status", id=key))
            start.assert_called_once()
            self.assertEqual(dict(os.environ)["ARTPIPE_GPU_DEVICE"], "cuda:1")

        # After restarting on the saved card, other live GPUs must not block the lookup.
        self.cards.append(dict(self.cards[0], id="cuda:2"))
        with (patch.object(main, "OUT", self.home / "output/artpipe"), patch.object(broker.paths, "runtime_home", self.home),
              patch.object(sys, "argv", ["art", "queue", "status", key])):
            self.assertEqual(main.main()["id"], key)

    def test_triage_follows_a_waiting_manifest(self):
        run = SimpleNamespace(state={"state": "waiting", "config": {"gpu_device": "cuda:0"}})
        args = SimpleNamespace(command="comfy", comfy_command="triage", target="output/artpipe/test/manifest.json")
        with patch.object(main, "Run", return_value=run), self.assertRaisesRegex(ValueError, "GPU_DEVICE=cuda:0"):
            main.follow_card(args)

    def test_an_unfinished_run_and_a_ticket_are_looked_up_on_their_own_card(self):
        q = broker.Broker(self.home)
        self.addCleanup(q.close)
        key = q.submit({})
        self.assertEqual(gpu_cards.ticket(self.home, key), "cuda:1")
        self.assertIsNone(gpu_cards.ticket(self.home, "0" * 32))
        run = SimpleNamespace(state={"state": "running", "config": {"gpu_device": "cuda:1"}})
        args = SimpleNamespace(command="status", manifest=["take"])
        with patch.object(main, "Run", return_value=run), patch.object(os, "execv") as start:
            with patch.dict(os.environ, ARTPIPE_GPU_DEVICE="cuda:0"), self.assertRaisesRegex(ValueError, "GPU_DEVICE=cuda:1"):
                main.follow_card(args)
            unset = {key: value for key, value in os.environ.items() if key != "ARTPIPE_GPU_DEVICE"}
            with (patch.dict(os.environ, unset, clear=True),
                  patch("setup_settings.configured_gpu_device", return_value="cuda:0")):
                main.follow_card(args)
                self.assertEqual(dict(os.environ)["ARTPIPE_GPU_DEVICE"], "cuda:1")
                start.assert_called_once()
            run.state["state"] = "ok"       # nothing of it lies on a card any more
            with patch.dict(os.environ, ARTPIPE_GPU_DEVICE="cuda:0"):
                main.follow_card(args)
        with self.assertRaisesRegex(ValueError, "different cards"):
            gpu_cards.follow(["cuda:0", "cuda:1"], "These runs")

    def test_queue_status_does_not_create_a_saved_queue(self):
        with (patch.object(main, "ROOT", self.home), patch.object(main, "OUT", self.home / "output/artpipe"),
              patch.object(main, "runtime_home", self.home), patch("probe.nvidia", return_value=[]),
              patch.object(sys, "argv", ["art", "queue", "status"])):
            reply = main.main()
        self.assertEqual((reply["jobs"], reply["counts"]), ([], {}))
        self.assertFalse(list(self.home.rglob("catalog.sqlite3")))

    def test_queue_status_bounds_the_optional_card_probe(self):
        from diagnostics import remaining

        def listed_cards():
            self.assertLess(remaining(8), 1)
            return [{"id": "cuda:1"}]

        with patch("probe.nvidia", side_effect=listed_cards):
            report = broker.shared_status(self.home)
        self.assertIn("cuda:1", report["cards"])

    def test_queue_status_marks_an_unreadable_snapshot(self):
        import sqlite3

        q = broker.Broker(self.home)
        self.addCleanup(q.close)
        q.submit({"model": "fixture"})
        with (patch("probe.nvidia", return_value=[]),
              patch("broker.sqlite3.connect", side_effect=sqlite3.OperationalError("database is locked"))):
            report = broker.shared_status(self.home)
        self.assertIn("database is locked", report["cards"]["cuda:1"]["snapshot_error"])

    def test_queue_status_without_ticket_shows_both_cards_and_wait_reasons(self):
        with patch.dict(os.environ, ARTPIPE_GPU_DEVICE="cuda:0"):
            first = broker.Broker(self.home)
        second = broker.Broker(self.home)
        for q in (first, second):
            self.addCleanup(q.close)
        first.submit(dict(name="active0", step="draw", resources=dict(ram_mib=16384)))
        lease0 = first.claim("worker0", None, [])
        wait_card = first.submit(dict(name="queued0", step="edit", resources=dict(ram_mib=8192)))
        self.enterContext(patch.object(host_info, "_physical_ram_mib", return_value=24000))
        wait_ram = second.submit(dict(name="needram1", step="fill", resources=dict(vram_mib=12000, ram_mib=16384)))
        self.assertIsNone(second.claim("worker1", None, []))
        with (patch.object(main, "ROOT", self.home), patch.object(main, "OUT", self.home / "output/artpipe"),
              patch.object(main, "runtime_home", self.home),
              patch.object(sys, "argv", ["art", "queue", "status"])):
            reply = main.main()
        shared = reply["shared_queue"]
        self.assertEqual(shared["counts"], {"running": 1, broker.WAIT_CARD: 1, broker.WAIT_RAM: 1})
        c0 = shared["cards"]["cuda:0"]
        c1 = shared["cards"]["cuda:1"]
        self.assertEqual([r["id"] for r in c0["running"]], [lease0["id"]])
        self.assertEqual([r["id"] for r in c0["waiting_for_card"]], [wait_card])
        self.assertEqual(c0["waiting_for_card"][0]["waiting_for"], broker.WAIT_CARD)
        self.assertEqual([r["id"] for r in c1["waiting_for_ram"]], [wait_ram])
        self.assertEqual(c1["waiting_for_ram"][0]["waiting_for"], broker.WAIT_RAM)
        first.finish(lease0, {"ok": True})

    def test_flux3_booking_floor_and_followers_keep_model_loaded(self):
        import broker_runner
        import layer_fill_shared

        g = layer_fill_shared._build_flux3_edit_graph("in.png", "remove bench", 17, 1216, 896)
        g1 = self.home / "d1.json"
        g2 = self.home / "d2.json"
        g1.write_text(json.dumps(g))
        g2.write_text(json.dumps(g))
        s1 = {"id": "d1", "kind": "comfygraph", "graph": str(g1)}
        s2 = {"id": "d2", "kind": "comfygraph", "graph": str(g2)}
        pinned = [
            {"path": "comfyui/models/diffusion_models/flux3-image-klein-bf16.safetensors", "bytes": 11097404512, "group": "flux3-klein"},
            {"path": "comfyui/models/text_encoders/qwen3vl_4b_bf16.safetensors", "bytes": 8875719384},
            {"path": "comfyui/models/vae/flux2-vae.safetensors", "bytes": 336211292},
        ]
        with patch("supplied_graph.pinned", return_value=(pinned, [])):
            est0 = broker_runner.estimate(s1, g, self.home, {"devices": [{"name": "cuda:0 5080", "type": "cuda", "vram_total": 15879 * 2**20}]}, lambda: {})
            est1 = broker_runner.estimate(s1, g, self.home, {"devices": [{"name": "cuda:0 4000", "type": "cuda", "vram_total": 24047 * 2**20}]}, lambda: {})
        self.assertEqual(est0["resources"]["vram_mib"], 12800)
        self.assertEqual(est0["resources"]["vram_floor_mib"], 12288)
        self.assertEqual(est1["resources"]["vram_mib"], 19668)
        self.assertEqual(est1["resources"]["vram_floor_mib"], 12288)
        # Floor blocks even with stale low successful_start_mib or after cache_released when another job holds VRAM.
        job = {"lane": "main", "resources": {"vram_mib": 12800, "vram_floor_mib": 12288, "successful_start_mib": 1578}}
        short = gpu_admission.fit(job, {"total_vram_mib": 15879, "free_vram_mib": 9000, "available_vram_mib": 9000, "cache_released": True})
        self.assertEqual(short["blocked_reason"], "insufficient_available_vram")
        self.assertIn("12288", short["reason"])
        ok = gpu_admission.fit(job, {"total_vram_mib": 15879, "free_vram_mib": 12404, "available_vram_mib": 12404, "cache_released": True})
        self.assertTrue(ok["fits_vram"])
        self.assertNotIn("blocked_reason", ok)
        # Consecutive flux3 comfygraph drafts share a follower link to stay warm on one card.
        self.assertEqual(broker_runner.followers([s1, s2], lambda s: "comfy/graph"), {"d1": "d2"})

    def test_cold_vram_floor_blocks_sandbox_and_main_at_broker_claim(self):
        import broker_runner

        q = broker.Broker(self.home)
        self.addCleanup(q.close)
        short_cap = lambda: {"total_vram_mib": 16000, "free_vram_mib": 11000, "available_vram_mib": 11000}
        ok_cap = lambda: {"total_vram_mib": 16000, "free_vram_mib": 12400, "available_vram_mib": 12400}
        for lane in ("sandbox", "main", None):
            with self.subTest(lane=lane):
                job = {"resources": {"vram_mib": 12800, "vram_floor_mib": 12288}}
                if lane is not None:
                    job["lane"] = lane
                key = q.submit(job)
                self.assertIsNone(q.claim({"name": "w", "job_id": key}, short_cap, []))
                usage = q.status(key)["usage"]
                self.assertEqual(usage["blocked_reason"], "insufficient_available_vram")
                self.assertIn("12288", usage["reason"])
                pos = broker.positions(self.home, [key])[key]
                self.assertEqual(pos["blocked_reason"], "insufficient_available_vram")
                self.assertIn("12288", pos["reason"])
                lease = q.claim({"name": "w", "job_id": key}, ok_cap, [])
                self.assertTrue(lease)
                q.finish(lease, {"ok": True})
        # Both unbounded-wait regressions end cleanly within 1200 s when advancing the clock:
        # 1) available_vram_mib=None with free_vram_mib=11000 (both with driver reachable and blind fallback).
        for reachable_val in (11000, None):
            with self.subTest(case="avail_none", reachable=reachable_val):
                clock = [100.0]
                job = {"lane": "main", "resources": {"vram_mib": 12800, "vram_floor_mib": 12288}}
                guarded = broker_runner._floor_memory(
                    job, lambda: {"total_vram_mib": 16000, "free_vram_mib": 11000, "available_vram_mib": None, "cache_released": True},
                    worker="flux3-klein",
                )
                with (patch.object(broker_runner.time, "monotonic", side_effect=lambda: clock[0]),
                      patch.object(gpu_admission, "reachable", return_value=reachable_val),
                      self.assertRaisesRegex(gpu_admission.UnreachableVRAM, "12288.*11000")):
                    for _ in range(41):
                        guarded()
                        clock[0] += 30
        # 2) Cold server needing measured 13200 MiB while 12700 MiB is free for good (above floor 12288).
        for reachable_val in (12700, None):
            with self.subTest(case="measured_13200", reachable=reachable_val):
                clock = [100.0]
                job = {"lane": "sandbox", "resources": {"vram_mib": 13200, "vram_floor_mib": 12288, "source": "measured_cold"}}
                guarded = broker_runner._floor_memory(
                    job, lambda: {"total_vram_mib": 16000, "free_vram_mib": 12700, "available_vram_mib": 12700, "cache_released": True},
                    worker="flux3-klein",
                )
                with (patch.object(broker_runner.time, "monotonic", side_effect=lambda: clock[0]),
                      patch.object(gpu_admission, "reachable", return_value=reachable_val),
                      self.assertRaisesRegex(gpu_admission.UnreachableVRAM, "13200.*12700")):
                    for _ in range(41):
                        guarded()
                        clock[0] += 30

        # Measured graphs can evict cache whose size is unknown. Direct workers and fixed budgets cannot.
        plain_cold = {"lane": "sandbox", "resources": {"vram_mib": 6500, "source": "measured_cold"}}
        capacity = {"total_vram_mib": 16000, "free_vram_mib": 6000}
        plain_res = gpu_admission.fit(plain_cold, capacity)
        self.assertNotIn("blocked_reason", plain_res)
        self.assertEqual(plain_res["required_vram_mib"], 6500 + gpu_admission.MEASURED_MARGIN_MIB)
        plain_main = {"lane": "main", "resources": {"vram_mib": 6500, "successful_start_mib": 6500, "source": "measured_cold"}}
        for job in (plain_cold, plain_main):
            with self.subTest(lane=job["lane"]):
                self.assertNotIn("blocked_reason", gpu_admission.fit(job, capacity))
                self.assertEqual(gpu_admission.fit({**job, "transient": True}, capacity)["blocked_reason"],
                                 "insufficient_available_vram")
                fixed = {**job, "resources": {**job["resources"], "hard_limit": True}}
                self.assertEqual(gpu_admission.fit(fixed, capacity)["blocked_reason"], "insufficient_available_vram")
                self.assertNotIn("blocked_reason", gpu_admission.fit(fixed, {**capacity, "available_vram_mib": 8000}))

    def test_flux3_small_cards_offload_with_note_and_16gb_enforces_floor(self):
        import broker_runner
        import job_fit
        import layer_fill_shared
        import removal_drafts
        import steer

        step = {"id": "rm", "kind": "edit", "input": "a.png", "operation": "remove",
                "keep_unchanged": True, "behind": "wall", "edit_model": "flux3-klein"}
        g = layer_fill_shared._build_flux3_edit_graph("in.png", "remove bench", 17, 1216, 896)
        pinned = [
            {"path": "comfyui/models/diffusion_models/flux3-image-klein-bf16.safetensors", "bytes": 11097404512, "group": "flux3-klein"},
            {"path": "comfyui/models/text_encoders/qwen3vl_4b_bf16.safetensors", "bytes": 8875719384},
            {"path": "comfyui/models/vae/flux2-vae.safetensors", "bytes": 336211292},
        ]
        q = broker.Broker(self.home)
        self.addCleanup(q.close)
        # 8 GB and 12 GB cards are below the 12288 MiB floor: never refused with exceeds_total_vram,
        # job runs via offload as before, and doctor + run notes explain FLUX.3 is slow and Klein is quicker.
        for label, total_mib, free_mib in (("8gb", 8192, 6500), ("12gb", 12000, 10000)):
            with self.subTest(card=label):
                with patch("supplied_graph.pinned", return_value=(pinned, [])):
                    est = broker_runner.estimate(
                        {"id": "d1", "kind": "comfygraph"}, g, self.home,
                        {"devices": [{"name": f"cuda:0 {label}", "type": "cuda", "vram_total": total_mib * 2**20}]},
                        lambda: {},
                    )
                self.assertNotIn("vram_floor_mib", est["resources"])
                cap = lambda t=total_mib, f=free_mib: {"total_vram_mib": t, "free_vram_mib": f, "available_vram_mib": f}
                for lane in ("main", "sandbox"):
                    job = {"lane": lane, "resources": {"vram_mib": 12800, "vram_floor_mib": 12288, "source": "measured_peak"}}
                    admitted = gpu_admission.fit(job, cap())
                    self.assertNotIn("blocked_reason", admitted)
                    key = q.submit(job)
                    lease = q.claim({"name": "w", "job_id": key}, cap, [])
                    self.assertTrue(lease)
                    q.finish(lease, {"ok": True})
                    # Watch does not raise UnreachableVRAM on small cards over 1200 s.
                    clock = [100.0]
                    guarded = broker_runner._floor_memory(job, cap, worker="flux3-klein")
                    with patch.object(broker_runner.time, "monotonic", side_effect=lambda: clock[0]):
                        for _ in range(41):
                            guarded()
                            clock[0] += 30
                host = {"device_resolution": {"ok": True, "device": {"id": "cuda:0", "vram_mib": total_mib, "free_mib": free_mib}},
                        "ram_mib": 32768, "ram_available_mib": 24000}
                row = job_fit.rows([step], host, (), steer.backend)[0]
                self.assertEqual(row["verdict"], "here")
                self.assertIn("main memory", row["reason"])
                self.assertIn("Klein", row["reason"])
                self.assertEqual(row["note"], row["reason"])
                self.assertEqual(removal_drafts.step_small_card_note(step, total_mib), row["note"])
                self.assertEqual(removal_drafts.step_small_card_note({"id": "cg", "kind": "comfygraph", "graph": g}, total_mib), row["note"])
                # When main RAM does not allow it either, the refusal of before still counts.
                tiny_ram = {**host, "ram_mib": 512, "ram_available_mib": 256}
                refused = job_fit.rows([step], tiny_ram, (), steer.backend)[0]
                self.assertEqual(refused["verdict"], "never")
                self.assertNotIn("note", refused)
        # 16 GB card is at/above the 12288 MiB floor: floor applies and no small-card note is emitted.
        with patch("supplied_graph.pinned", return_value=(pinned, [])):
            est16 = broker_runner.estimate(
                {"id": "d1", "kind": "comfygraph"}, g, self.home,
                {"devices": [{"name": "cuda:0 5080", "type": "cuda", "vram_total": 15879 * 2**20}]},
                lambda: {},
            )
        self.assertEqual(est16["resources"]["vram_mib"], 12800)
        self.assertEqual(est16["resources"]["vram_floor_mib"], 12288)
        host16 = {"device_resolution": {"ok": True, "device": {"id": "cuda:0", "vram_mib": 15879, "free_mib": 13500}},
                  "ram_mib": 32768, "ram_available_mib": 24000}
        row16 = job_fit.rows([step], host16, (), steer.backend)[0]
        self.assertEqual(row16["verdict"], "now")
        self.assertNotIn("note", row16)
        self.assertIsNone(removal_drafts.step_small_card_note(step, 15879))

    def test_invalid_or_oversized_comfygraph_refused_before_run_dir_and_followers_fail_closed(self):
        import broker_runner
        import supplied_graph

        bad = self.home / "bad_graph.json"
        bad.write_text(json.dumps({"1": {}}))
        s1 = {"id": "g1", "kind": "comfygraph", "graph": str(bad), "save": {"out.png": "1"}}
        s2 = {"id": "g2", "kind": "comfygraph", "graph": str(bad), "save": {"out.png": "1"}}
        self.assertEqual(broker_runner.followers([s1, s2], lambda s: "comfy/graph"), {})
        big = self.home / "oversized.json"
        big.write_bytes(b" " * (2 * 1024 * 1024 + 16))
        with self.assertRaisesRegex(ValueError, "byte limit"):
            supplied_graph.load(big, max_bytes=2 * 1024 * 1024)
        big_step = {"id": "big1", "kind": "comfygraph", "graph": "oversized.json", "save": {"out.png": "1"}}
        with patch("paths.code_root", self.home), patch("paths.runtime_home", self.home):
            self.assertEqual(broker_runner.followers([big_step, dict(big_step, id="big2")], lambda s: "comfy/graph"), {})
        # main.run refuses an invalid external @run:step comfygraph before creating any run directory.
        out_root = self.home / "output/artpipe"
        out_root.mkdir(parents=True)
        prev_dir = out_root / "20261230T000001Z-aaaaaaaa"
        (prev_dir / "src").mkdir(parents=True)
        bad_ext = prev_dir / "src/bad.json"
        bad_ext.write_text(json.dumps({"1": {}}))
        (prev_dir / "manifest.json").write_text(json.dumps({
            "id": prev_dir.name, "state": "ok", "manifest": f"output/artpipe/{prev_dir.name}/manifest.json",
            "job": {"steps": [{"id": "src", "kind": "comfygraph", "graph": "x.json", "save": {"bad.json": "1"}}]},
            "steps": [{"id": "src", "state": "ok",
                       "result": {"path": f"output/artpipe/{prev_dir.name}/src/bad.json", "sha256": main.sha(bad_ext)},
                       "files": {"bad.json": main.sha(bad_ext)},
                       "outputs": {"primary": {"path": "bad.json", "type": "json"},
                                   "bad.json": {"path": "bad.json", "type": "json"}}}],
        }))
        before = {p.name for p in out_root.iterdir()}
        with (patch.object(main, "ROOT", self.home), patch.object(main, "OUT", out_root),
              patch.object(main, "runtime_home", self.home),
              patch.object(main, "diagnostic_hardware", return_value={"devices": [{"name": "cuda:0", "type": "cuda", "vram_total": 16000 * 2**20}], "ram_mib": 64000}),
              patch("installation.Plan.require", return_value=None),
              patch("ways.require_card", return_value=None),
              patch("ways.require_ram", return_value=None),
              self.assertRaisesRegex(ValueError, "class_type and inputs|invalid ComfyUI graph")):
            main.run({"steps": [{"id": "badstep", "kind": "comfygraph",
                                 "graph": f"@{prev_dir.name}:src/bad.json", "save": {"out.png": "1"}}]})
        self.assertEqual({p.name for p in out_root.iterdir()}, before)

    def test_run_records_card_without_changing_recovery(self):
        import runs

        run_dir = self.home / "output/artpipe/20261230T000000Z-abcd1234"
        run_dir.mkdir(parents=True)
        manifest = run_dir / "manifest.json"
        manifest.write_text(json.dumps({
            "id": run_dir.name, "manifest": f"output/artpipe/{run_dir.name}/manifest.json",
            "state": "failed", "card": "cuda:1",
            "config": {"gpu_device": "cuda:1"},
            "job": {"steps": [{"id": "d1", "kind": "edit", "input": "a.png", "operation": "remove",
                               "keep_unchanged": True, "behind": "wall", "edit_model": "flux3-klein"}]},
            "steps": [{"id": "d1", "state": "ok", "result": {"path": f"output/artpipe/{run_dir.name}/d1/pass-01.png"}, "files": {}}],
        }))
        record = runs.Run(self.home, str(manifest), self.home)
        self.assertEqual(record.card(), "cuda:1")
        self.assertEqual(record.summary()["card"], "cuda:1")
        with patch.object(record, "verified_input", return_value=self.home / "a.png"):
            rec_job = record.remaining(again="d1")
        self.assertNotIn("card", rec_job)
        # A CPU-only run without recorded "card" must not fall back to config.gpu_device.
        cpu_dir = self.home / "output/artpipe/20261230T000001Z-cpu00001"
        cpu_dir.mkdir(parents=True)
        cpu_manifest = cpu_dir / "manifest.json"
        cpu_manifest.write_text(json.dumps({
            "id": cpu_dir.name, "manifest": f"output/artpipe/{cpu_dir.name}/manifest.json",
            "state": "ok", "config": {"gpu_device": "cuda:1"},
            "job": {"steps": [{"id": "c1", "kind": "atlaspack"}]},
            "steps": [{"id": "c1", "state": "ok", "result": {"path": f"output/artpipe/{cpu_dir.name}/c1/out.png"}, "files": {}}],
        }))
        cpu_rec = runs.Run(self.home, str(cpu_manifest), self.home)
        self.assertIsNone(cpu_rec.card())
        self.assertNotIn("card", cpu_rec.summary())

    def test_small_gpu_device_config_setup_and_env(self):
        import setup_settings

        # Default (unset): small_card_env leaves env completely untouched and record omits the key.
        cfg0 = art_config.load(self.home, env={"ARTPIPE_GPU_DEVICE": "cuda:1"})
        self.assertIsNone(cfg0.get("small_gpu_device"))
        self.assertNotIn("small_gpu_device", art_config.record(cfg0))
        base_env = {"ARTPIPE_HOME": str(self.home), "ARTPIPE_GPU_DEVICE": "cuda:1",
                    "ARTPIPE_CARD_UUID": "GPU-1", "CUDA_VISIBLE_DEVICES": "GPU-1",
                    "ARTPIPE_COMFY_URL": "http://127.0.0.1:8190", "COMFY_PORT": "8190"}
        self.assertIs(gpu_cards.small_card_env(base_env, home=self.home), base_env)

        # Stored once via setup_settings, overridden/cleared via ARTPIPE_SMALL_GPU_DEVICE.
        setup_settings.store(["small_gpu_device=cuda:0"], self.home)
        self.assertEqual(setup_settings.configured_small_gpu_device(self.home), "cuda:0")
        cfg1 = art_config.load(self.home, env={"ARTPIPE_GPU_DEVICE": "cuda:1"})
        self.assertEqual(cfg1.get("small_gpu_device"), "cuda:0")
        self.assertEqual(art_config.record(cfg1)["small_gpu_device"], "cuda:0")
        with patch.dict(os.environ, ARTPIPE_SMALL_GPU_DEVICE="none"):
            self.assertIsNone(setup_settings.configured_small_gpu_device(self.home))
        with self.assertRaisesRegex(ValueError, "small_gpu_device.*never 'auto'"):
            setup_settings.store(["small_gpu_device=auto"], self.home)

        # After bind() narrows CUDA_VISIBLE_DEVICES on cuda:1, small_card_env routes to cuda:0
        # and strips the drawing card's ComfyUI endpoint env vars.
        gpu_cards.bind()
        worker_env = dict(os.environ, ARTPIPE_HOME=str(self.home),
                          ARTPIPE_COMFY_URL="http://127.0.0.1:8190", COMFY_PORT="8190")
        routed = gpu_cards.small_card_env(worker_env, home=self.home)
        self.assertEqual(routed["ARTPIPE_GPU_DEVICE"], "cuda:0")
        self.assertEqual(routed["ARTPIPE_CARD_UUID"], "GPU-0")
        self.assertEqual(routed["CUDA_VISIBLE_DEVICES"], "GPU-0")
        self.assertNotIn("ARTPIPE_COMFY_URL", routed)
        self.assertNotIn("COMFY_PORT", routed)
        self.assertEqual(os.environ["ARTPIPE_GPU_DEVICE"], "cuda:1")
        self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "GPU-1")

        # Explicit device="cpu", explicit "cuda:1", held broker, and hidden GPUs are respected.
        self.assertIs(gpu_cards.small_card_env(worker_env, device="cpu", home=self.home), worker_env)
        self.assertIs(gpu_cards.small_card_env(worker_env, device="cuda:1", home=self.home), worker_env)
        held = dict(worker_env, ARTPIPE_BROKER_HELD="1")
        self.assertIs(gpu_cards.small_card_env(held, home=self.home), held)
        hidden = dict(worker_env, CUDA_VISIBLE_DEVICES="")
        self.assertIs(gpu_cards.small_card_env(hidden, home=self.home), hidden)

        # Caller-restricted CUDA_VISIBLE_DEVICES (not set by bind()) is never widened.
        caller_only = {k: v for k, v in worker_env.items() if k != gpu_cards.BOUND_UUID_ENV}
        self.assertIs(gpu_cards.small_card_env(caller_only, home=self.home), caller_only)

        # Invalid card fails clearly; explicit cpu switches worker to CPU.
        with patch.dict(os.environ, ARTPIPE_SMALL_GPU_DEVICE="cuda:9"):
            with self.assertRaisesRegex(ValueError, "small_gpu_device=cuda:9"):
                gpu_cards.small_card_env(worker_env, home=self.home)
        with patch.dict(os.environ, ARTPIPE_SMALL_GPU_DEVICE="cpu"):
            cpu_env = gpu_cards.small_card_env(worker_env, home=self.home)
            self.assertEqual(cpu_env["ARTPIPE_GPU_DEVICE"], "cpu")
            self.assertEqual(cpu_env["CUDA_VISIBLE_DEVICES"], "")
            self.assertNotIn("ARTPIPE_CARD_UUID", cpu_env)

    def test_small_card_ticket_step_measure_and_vram_waits(self):
        import broker_runner
        import step_measure

        with patch.dict(os.environ, ARTPIPE_SMALL_GPU_DEVICE="cuda:0"):
            # worker_ticket(..., device="cuda:0") submits to cuda:0's broker, leaving cuda:1's untouched.
            with patch.object(broker_runner, "Broker", side_effect=lambda *a, **kw: broker.Broker(self.home, *a, **kw)):
                with broker_runner.worker_ticket({"model": "sam3", "transient": True, "resources": {"vram_mib": 4000}},
                                                 2, device="cuda:0") as key:
                    q0 = broker.Broker(self.home, device="cuda:0")
                    q1 = broker.Broker(self.home, device="cuda:1")
                    self.addCleanup(q0.close)
                    self.addCleanup(q1.close)
                    self.assertTrue(q0.queued(key))
                    self.assertEqual(q1.list(), [])

            # vram_waits and step_measure.record see child leases on small_gpu_device.
            q0 = broker.Broker(self.home, device="cuda:0")
            q1 = broker.Broker(self.home, device="cuda:1")
            self.addCleanup(q0.close)
            self.addCleanup(q1.close)
            scope = "run-1/rounds"
            t0 = q0.submit({"model": "sam3", "transient": True, "step_scope": scope, "resources": {"vram_mib": 6000}})
            lease0 = q0.claim({"name": "sam3", "job_id": t0}, None, [])
            q0.finish(lease0, {"ok": True, "step_wait": 4.5, "ram_note": "small card note",
                               "step_worker": "sam3", "step_peak_mib": 5100.0})
            blocked = q0.submit({"model": "sam3", "transient": True, "step_scope": scope, "resources": {"vram_mib": 6000}})
            with q0._db(True) as db:
                db.execute("UPDATE jobs SET state='blocked', submitted=?, usage=? WHERE id=?",
                           (1.0, json.dumps({"blocked_reason": "insufficient_available_vram",
                                             "required_vram_mib": 6000, "free_vram_mib": 2000,
                                             "vram_blocked_since": 1.0}), blocked))
            waits = broker.vram_waits(self.home, {scope})
            self.assertEqual(len(waits), 1)
            self.assertEqual(waits[0][1]["card"], "cuda:0")
            report = {}
            ident = ("layerise", "shared", "cfg", "in")
            with step_measure.record(q1, scope, ident, report) as obs:
                obs.children = True
            self.assertEqual(obs.wait, 4.5)
            self.assertEqual(obs.workers.get("sam3"), 5100.0)
            self.assertIn("small card note", report.get("warnings", []))

    def test_layerise_flux3_keeps_weights_and_stays_warm_across_canvas_sizes(self):
        import broker_runner
        import comfy_sandbox
        import residency

        mib = 2**20
        device = {"name": "cuda:0 fixture : cudaMallocAsync", "type": "cuda",
                  "vram_total": 24467 * mib, "vram_free": 4000 * mib}
        stats = {"system": {"comfyui_version": "0.5"}, "devices": [device]}
        q = broker.Broker(self.home)
        self.addCleanup(q.close)
        weights = {"canonical/flux3-image-klein.safetensors": 10 * 2**30}
        whole_g = {"1": {"class_type": "Sample", "inputs": {"width": 1216, "height": 832}}}
        tight_g = {"1": {"class_type": "Sample", "inputs": {"width": 1024, "height": 1024}}}
        step = {"kind": "layerise", "id": "rounds"}

        # broker_runner.estimate resolves pinned weights for layerise FLUX.3 graphs (not empty {}).
        rows = [{"path": "flux3-image-klein.safetensors", "bytes": 10 * 2**30, "group": "flux3-klein"}]
        with (patch("model_profiles.selected", return_value={}),
              patch("model_profiles.fixed_video_engine", return_value=False),
              patch("model_profiles.fixed_audio_engine", return_value=False),
              patch("capacity.selections", return_value=[]),
              patch("comfy_memory.batches", return_value=[]),
              patch.object(residency, "canonical", side_effect=lambda p: f"canonical/{p}"),
              patch("supplied_graph.models", return_value=["flux3"]),
              patch("supplied_graph.pinned", return_value=(rows, [])),
              patch("broker_runner.default_klein_mib", return_value=None)):
            est = broker_runner.estimate(step, whole_g, self.home, stats, lambda: [])
        self.assertEqual(est["weights"], weights)

        # Whole -> tight (different gpu_config_key, same gpu_model_key + weights) reuses ComfyUI cache without /free.
        job_w = {"model": "layerise", "resources": {}, "weights": weights}
        m_w, c_w = comfy_sandbox.graph_keys(job_w, step, whole_g, device, stats["system"])
        m_t, c_t = comfy_sandbox.graph_keys(job_w, step, tight_g, device, stats["system"])
        self.assertEqual(m_w, m_t)
        self.assertNotEqual(c_w, c_t)
        prior = dict(job_w, gpu_model_key=m_w, gpu_config_key=c_w, gpu_peak_key="verified-clean-v1/" + c_w,
                     lane="main", port=main.comfy_server.PORT)
        q.submit(prior)
        prev_lease = q.claim("whole", {"free_vram_mib": 20000}, [])
        q.heartbeat(prev_lease, {"prompt_id": "prompt-whole"})
        q.finish(prev_lease, {"ok": True, "cold_peak_mib": 18000})
        # Record cold peak for tight_g too so source == "measured_cold".
        with q._db(True) as db:
            db.execute("INSERT OR REPLACE INTO gpu_facts VALUES(?,?,?,NULL)", (m_t, "verified-clean-v1/" + c_t, 14000))
            db.execute("INSERT OR REPLACE INTO gpu_facts VALUES(?,?,?,NULL)", (m_t, c_t, 14000))

        def request(path, **_):
            return {"/system_stats": stats,
                    "/history?max_items=1": {"prompt-whole": {"status": {"status_str": "success"}}},
                    "/queue": {"queue_running": [], "queue_pending": []}}[path]

        with (patch.object(main, "runtime_home", self.home),
              patch.object(main.comfy_server, "LOCAL", True),
              patch.object(main, "Broker", return_value=q),
              patch.object(main.broker_runner, "Broker", return_value=q),
              patch.object(main.broker_runner, "estimate",
                           side_effect=lambda *_: dict(job_w, resources={"vram_floor_mib": 12288})),
              patch.object(main, "api", side_effect=request),
              patch.object(gpu_admission, "physical_sample", return_value=None),
              patch.object(main.comfy_memory, "server_mib", return_value=18000),
              patch.object(main, "event"),
              patch.object(main, "admission_unload_comfy") as freed,
              patch.object(main, "prompt_on") as prompt):
            entry = {}
            main.submit(tight_g, entry, self.home / "tight", lambda: None, None, step, "take.json", 2)
        prompt.assert_called_once()
        freed.assert_not_called()
        self.assertTrue(entry["warm"])
        self.assertGreater(entry["fit"]["comfy_cache_credit_mib"], 0)
