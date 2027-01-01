"""Step observations and caller estimates use only offline fixtures."""
import os
import re
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

TOOLS = str(Path(__file__).resolve().parents[2] / "tools/artpipe")
sys.path.insert(0, TOOLS)

from broker import Broker
import broker_runner
import gpu_admission
import job_fit
import film_subject
import job_timing
import main
import steer
import step_measure


# Whole steps of ACE-Step on a 24 GB card: seconds of music, sung, model already loaded, one take, up to four takes.
# In the third one ComfyUI answered from its cache and drew nothing. From the third on, up to four takes are the sum of
# separate runs; the fourth one loaded the model four times.
ACE_RUNS = (
    (30, 0, 0, 16.8, 18.4), (24, 0, 0, 15.7, 44.4), (30, 0, 1, 4.7, 27.8), (45, 0, 0, 24.0, 91.1),
    (20, 0, 0, 16.9, 33.5), (30, 0, 1, 13.7, 13.7), (60, 0, 1, 16.4, 16.4), (90, 0, 1, 23.1, 23.1),
    (10, 0, 1, 8.3, 8.3), (30, 0, 1, 12.0, 22.4), (60, 1, 1, 53.7, 188.4), (45, 1, 0, 33.6, 169.9),
    (60, 1, 0, 55.2, 55.2), (45, 1, 0, 32.8, 139.4), (45, 1, 0, 36.7, 106.5), (60, 1, 1, 45.6, 45.6),
)

def setUpModule():
    """These queues are real: how much memory other programs leave free on this machine must not decide."""
    unittest.enterModuleContext(patch("host_info._physical_ram_mib", return_value=64000))


class StepMeasurementTests(unittest.TestCase):
    def test_matted_video_timing_separates_different_frame_limits(self):
        with TemporaryDirectory() as folder:
            step = {"kind": "vid2sheet", "input": "clip.mp4", "alpha": "matte"}
            small, large = step_measure.identities(
                [dict(step, max_frames=8, start=0, end=1),
                 dict(step, max_frames=80, start=0, end=10)],
                lambda _: "cpu", Path(folder),
            )
        self.assertNotEqual(small, large)

    def test_mesh_1024_includes_cpu_finishing_and_separates_user_budgets(self):
        step = {"kind": "mesh", "input": "a.png", "resolution": 1024}
        self.assertEqual(self.identity(step), self.identity(dict(step, faces=64000)))
        self.assertNotEqual(self.identity(step), self.identity(dict(step, faces=16000)))
        row, = job_timing.estimate([step], steer.backend, home=self.home)["steps"]
        self.assertGreaterEqual(row["seconds"][1], row["finishing_seconds"][1])
        self.assertGreater(row["finishing_seconds"][0], 0)
        old, = job_timing.estimate([dict(step, resolution=512)], steer.backend, home=self.home)["steps"]
        self.assertNotIn("finishing_seconds", old)

    def setUp(self):
        folder = self.enterContext(TemporaryDirectory())
        self.home = Path(folder)
        self.broker = Broker(self.home)

    def identity(self, step):
        return next(step_measure.identities([step], steer.backend, self.home))

    def test_layerwork_old_times_do_not_cross_modes(self):
        job = {"kind": "layerwork", "do": "back", "input": "picture.png"}
        identity = self.identity(job)
        self.broker.record_step("old", (identity[0], "cpu", "legacy", identity[-1]), False, 60, None, None)
        self.broker.record_step("back", identity, False, 2, None, None)
        self.assertEqual(step_measure.typical(self.home, job, steer.backend)["first"], 2)
        self.assertIsNone(step_measure.typical(self.home, {**job, "do": "give"}, steer.backend))

    def test_segment_cpu_does_not_show_cuda_times(self):
        job = {"kind": "segment", "engine": "sam3", "input": "picture.png", "device": "cuda"}
        self.broker.record_step("card", self.identity(job), False, 30, 5000, None)
        self.assertIsNone(step_measure.typical(self.home, {**job, "device": "cpu"}, steer.backend))

    def test_reclaimed_ticket_excludes_only_this_attempts_wait(self):
        import time

        job = {"model": "fixture", "client": broker_runner.owner(), "resources": {"ram_mib": 1024}}
        key = self.broker.submit(job)
        with self.broker._db(True) as db:
            # An earlier claim already spent its wait and ran on this ticket.
            db.execute("UPDATE jobs SET submitted=?, attempts=1 WHERE id=?", (time.time() - 120, key))
        identity = self.identity({"kind": "image", "width": 512, "height": 512})
        with step_measure.record(self.broker, "retry", identity, {}):
            with broker_runner.gpu(job, 2, None, ticket=key, home=self.home) as (_, _, _, result):
                self.assertLess(result["step_wait"], 5)

    def test_recording_excludes_wait_and_faults(self):
        identity = self.identity({"kind": "image", "width": 512, "height": 512})
        with patch.object(step_measure.time, "monotonic", side_effect=[10, 22]):
            with step_measure.record(self.broker, "success", identity, {}) as observed:
                observed.collect({"step_wait": 7, "step_warm": True, "step_peak_mib": 1234})
        with self.assertRaisesRegex(RuntimeError, "CUDA out of memory"):
            with step_measure.record(self.broker, "error", identity, {}):
                raise RuntimeError("CUDA out of memory")
        with step_measure.record(self.broker, "cache-hit", identity, {}) as observed:
            observed.skip = True
        with self.broker._db() as db:
            rows = [tuple(row) for row in db.execute(
                "SELECT scope,warm,seconds,peak,fault FROM step_observations ORDER BY scope")]
        self.assertEqual(rows, [("error", 0, None, None, "oom"), ("success", 1, 5, 1234, None)])

    def test_nested_step_wait_never_enters_parent_work_estimate(self):
        outer_id = self.identity({"kind": "layerfill", "layerset": "a.json", "engine": "source"})
        inner_id = self.identity({"kind": "edit", "input": "a.png", "prompt": "bg"})
        # Outer elapsed = 150s, inner waited 120s (and took 10s work) plus a skipped inner waited 20s.
        ticks = iter([0, 5, 135, 136, 156, 160])
        with patch.object(step_measure.time, "monotonic", side_effect=lambda: next(ticks)):
            with step_measure.record(self.broker, "outer/fill", outer_id, {}):
                with step_measure.record(self.broker, "inner/draft1", inner_id, {}) as inner:
                    inner.collect({"step_wait": 120, "step_warm": False})
                with step_measure.record(self.broker, "inner/draft2", inner_id, {}) as skipped:
                    skipped.skip = True
                    skipped.collect({"step_wait": 20})
        with self.broker._db() as db:
            by_scope = {row["scope"]: row["seconds"] for row in db.execute(
                "SELECT scope, seconds FROM step_observations")}
        self.assertEqual(by_scope["inner/draft1"], 10)
        self.assertEqual(by_scope["outer/fill"], 20)
        self.assertNotIn("inner/draft2", by_scope)

    def test_auto_engine_gives_range_from_cheapest_to_dearest_way(self):
        steps = [
            {"id": "edge", "kind": "layeredge", "input": "a.png", "mask": "m.png", "engine": "auto"},
            {"id": "fill", "kind": "layerfill", "layerset": "l.json", "engine": "auto"},
            {"id": "vfill", "kind": "videofill", "input": "a", "mask_input": "m",
             "reuse_background": True, "engine": "auto"},
            {"id": "light", "kind": "light_split", "input": "@pic", "engine": "auto"},
        ]
        # Record fast local runs for one candidate way of layeredge (outline_cpu) to verify local evidence flows in.
        fast_id = self.identity({"id": "edge", "kind": "layeredge", "input": "a.png", "mask": "m.png",
                                 "engine": "outline_cpu"})
        for idx in range(3):
            self.broker.record_step(f"fast/{idx}", fast_id, False, 1.5, None, None)
        est = job_timing.estimate(steps, steer.backend, home=self.home)
        by_id = {row["id"]: row for row in est["steps"]}
        for name, expected_ways in (
            ("edge", {"outline_cpu", "vitmatte_base"}),
            ("fill", {"cpu", "shared"}),
            ("vfill", {"cpu", "vace"}),
            ("light", {"cpu", "marigold"}),
        ):
            row = by_id[name]
            self.assertEqual(set(row["ways"]), expected_ways)
            self.assertEqual(row["seconds"][0], min(span[0] for span in row["ways"].values()))
            self.assertEqual(row["seconds"][1], max(span[1] for span in row["ways"].values()))
            self.assertLess(row["seconds"][0], row["seconds"][1])
        self.assertEqual(by_id["edge"]["seconds"][0], 1.5)

    def test_child_leases_share_the_broker_and_report_peak(self):
        identity = self.identity({"kind": "segment", "engine": "sam2"})
        with step_measure.record(self.broker, "child", identity, {}):
            env = step_measure.environment({})
            token = step_measure.current.set(None)
            try:
                with patch.dict(os.environ, env):
                    with broker_runner.gpu({"model": "sam2", "transient": True}, 0, None, home=self.home):
                        step_measure.peak(1800)
            finally:
                step_measure.current.reset(token)
        with self.broker._db() as db:
            row = db.execute("SELECT seconds,peak FROM step_observations").fetchone()
        self.assertGreaterEqual(row["seconds"], 0)
        self.assertEqual(row["peak"], 1800)

    def test_run_attribution_reaches_native_and_isolated_worker_leases(self):
        self.enterContext(patch.object(sys, "path", [str(self.home), *sys.path]))
        from render_lock import render_lock
        import worker_run

        metadata = {"name": "depth comparison", "manifest": "output/artpipe/run/manifest.json",
                    "step": "depth", "owner": broker_runner.owner()}
        identity = self.identity({"kind": "segment", "engine": "sam2"})
        code = """
import sys
sys.path.insert(0, sys.argv[1])
import host_info
from broker_runner import gpu
host_info._physical_ram_mib = lambda available=False: 64000
with gpu({"model": "sam3", "transient": True}, 1, None):
    pass
"""
        with step_measure.record(self.broker, "run/depth", identity, {}, run_lease=dict(metadata, priority=0)):
            with render_lock(self.home / "data/artpipe/render.lock"):
                pass
            worker_run.run([sys.executable, "-I", "-c", code, TOOLS],
                           dict(os.environ, ARTPIPE_HOME=str(self.home)), "test segment worker")
        with broker_runner.gpu({"model": "standalone"}, 1, None, home=self.home):
            pass

        rows = {row["job"].get("model", "direct"): row for row in self.broker.list(history=True)}
        for model in ("direct", "sam3"):
            with self.subTest(model=model):
                row = rows[model]
                self.assertEqual(row["priority"], 0)
                self.assertEqual(row["job"]["step_scope"], "run/depth")
                self.assertEqual({key: row["job"][key] for key in metadata}, metadata)
        self.assertNotEqual(rows["sam3"]["job"]["client"]["pid"], metadata["owner"]["pid"])
        self.assertEqual(rows["standalone"]["priority"], 1)
        self.assertTrue(metadata.keys().isdisjoint(rows["standalone"]["job"]))

    def test_a_pose_drawn_before_still_gets_a_time(self):
        pose = {"kind": "pose", "id": "a", "pose": "point", "prompt": "a gardener", "width": 448, "height": 640, "seed": 1}
        for i in range(3):
            self.broker.record_step(f"pose/{i}", self.identity(pose), False, 20 + i, None, None)
        row = job_timing.estimate([pose], steer.backend, home=self.home)["steps"][0]
        self.assertEqual((row["samples"], row["seconds"][0]), (3, 20))

    def test_single_stalled_run_is_trimmed_for_all_kinds(self):
        step = {"kind": "cutout", "id": "c", "engine": "feynobg", "input": "$a", "seed": 1}
        identity = self.identity(step)
        for i, secs in enumerate((420.0, 0.4, 0.5, 0.45, 0.6)):
            self.broker.record_step(f"cut/{i}", identity, False, secs, None, None)
            row, = job_timing.estimate([step], steer.backend, home=self.home)["steps"]
            if i < 4:
                self.assertGreaterEqual(row["seconds"][1], 420.0)
        self.assertEqual(row["seconds"], [0.4, 0.6])
        self.assertEqual(step_measure._time_span([12, 14, 15, 16, 23]), (12, 23))
        self.assertEqual(step_measure._time_span([12, 14, 15, 80, 90]), (12, 90))
        # vid2sheet(alpha=matte) scales with frame count, and cutout(pixelmatte) gets its cold range.
        short, = job_timing.estimate([{"id": "v1", "kind": "vid2sheet", "input": "$a", "alpha": "matte", "max_frames": 17}], steer.backend, home=self.home)["steps"]
        long_, = job_timing.estimate([{"id": "v2", "kind": "vid2sheet", "input": "$a", "alpha": "matte", "max_frames": 121}], steer.backend, home=self.home)["steps"]
        self.assertGreater(long_["seconds"][1], short["seconds"][1] * 3)
        pm, = job_timing.estimate([{"id": "p", "kind": "cutout", "input": "$a", "engine": "pixelmatte"}], steer.backend, home=self.home)["steps"]
        self.assertGreaterEqual(pm["seconds"][1], 95)

    def test_warm_and_cold_have_independent_thresholds(self):
        image = {"kind": "image", "id": "a", "width": 512, "height": 512, "seed": 1}
        identity = self.identity(image)
        other = dict(image, id="b", seed=2)
        self.assertEqual(identity, self.identity(other))
        self.assertNotEqual(identity, self.identity(dict(image, width=768)))
        for i, seconds in enumerate((7, 9, 8)):
            self.broker.record_step(f"cold/{i}", identity, False, seconds, None, None)
        for i, seconds in enumerate((3, 4)):
            self.broker.record_step(f"warm/{i}", identity, True, seconds, 2200 + i, None)
        self.assertEqual(job_timing.estimate([image], steer.backend, home=self.home)["steps"][0]["peak_mib"],
                         2201)
        # One outlier among three or more samples does not set the need.
        self.broker.record_step("outlier", identity, True, None, 3900, None)
        self.broker.record_step("fault", identity, True, None, None, "oom")
        steps = [image, other]
        cold, warm = job_timing.estimate(steps, steer.backend, home=self.home)["steps"]
        self.assertEqual((cold["seconds"], cold["samples"], cold["peak_mib"], cold["peak_samples"]),
                         ([7, 9], 3, 2201, 3))
        self.assertEqual((warm["warm"], warm["samples"]), (True, 0))
        self.broker.record_step("warm/third", identity, True, 2.5, None, None)
        warm = job_timing.estimate(steps, steer.backend, home=self.home)["steps"][1]
        self.assertEqual((warm["seconds"], warm["samples"]), ([2.5, 4], 3))
        live = job_timing.estimate([image], steer.backend, home=self.home,
                                   live_residency=lambda: {"models": ["klein"]})["steps"][0]
        self.assertEqual((live["warm"], live["seconds"], live["samples"]), (True, [2.5, 4], 3))
        # As the queue does, up to one margin (256 MiB) less than the peak itself is let through.
        host = {"device_resolution": {"device": {"vram_mib": 4000, "free_mib": 1944}}}
        row, = job_fit.rows([image], host, (), steer.backend, measurements=[cold])
        self.assertEqual((row["verdict"], row["vram_mib"]), ("here", 2457))
        host["device_resolution"]["device"]["free_mib"] += 1
        row, = job_fit.rows([image], host, (), steer.backend, measurements=[cold])
        self.assertEqual(row["verdict"], "now")
        # A step that already ran here is never refused for peak plus headroom.
        host["device_resolution"]["device"].update(vram_mib=2300, free_mib=2300)
        row, = job_fit.rows([image], host, (), steer.backend, measurements=[cold])
        self.assertEqual((row["verdict"], row["vram_mib"]), ("now", 2300))

    def worker(self, name, declared, takes, free=7500, **job):
        """One GPU worker of a step on an 8 GB card whose idle server keeps the rest. Returns what it asked for."""
        sample = {"total_vram_mib": 8192, "free_vram_mib": free, "utilization_pct": 0}
        with patch.object(gpu_admission, "physical_sample", return_value=sample), \
                patch.object(gpu_admission, "programs", return_value=[(300, True)]), \
                patch.object(broker_runner, "SETTLE", 0), patch("comfy_server.unload_own", return_value=True):
            with broker_runner.gpu({"model": name, "transient": True, "resources": {
                    "vram_mib": declared, "source": "segment_engine_budget", "hard_limit": True}, **job}, 1, None,
                    home=self.home) as (lease, *_):
                step_measure.peak(takes)
        return next(row for row in self.broker.list(history=True) if row["id"] == lease["id"])["job"]["resources"]

    def step(self, scope, identity, *workers, drawing=None):
        known = step_measure.worker_history(self.home, [identity]).get(identity)
        with step_measure.record(self.broker, scope, identity, {}, worker_peaks=known) as observed:
            asked = [self.worker(*worker) for worker in workers]
            if drawing:
                observed.collect({"step_peak_mib": drawing})
        return [(row["vram_mib"], row["source"]) for row in asked]

    def test_worker_rss_does_not_add_the_forked_process_twice(self):
        resource = SimpleNamespace(RUSAGE_SELF=0, RUSAGE_CHILDREN=1,
                                   getrusage=lambda who: SimpleNamespace(ru_maxrss=(7756 + who) * 1024))
        with patch.dict(sys.modules, resource=resource), patch.object(sys, "platform", "linux"):
            self.assertEqual(step_measure.rss_peak_mib(), 7757)

    def test_direct_helper_reports_ram_without_a_parent_step(self):
        with patch("lease_ram.tree_mib", return_value=9000):
            for _ in range(2):
                self.worker("helper", 3000, 2000, resources={"ram_mib": 8000})
        # The 9000 MiB reading gets 20 percent headroom, rounded up to 256 MiB.
        self.assertEqual(self.worker("helper", 3000, 2000, resources={"ram_mib": 8000})["ram_mib"], 11008)
        self.assertEqual(self.worker("helper", 3000, 2000, resources={"ram_mib": 13000})["ram_mib"], 13000)

    def test_a_small_worker_beside_a_large_drawing_never_waits_for_the_steps_peak(self):
        identity = self.identity({"kind": "segment", "engine": "sam3"})
        workers = ("sam3", 6000, 4800), ("depth", 1500, 900)
        self.assertEqual(self.step("run1", identity, *workers, drawing=7854),
                         [(6000, "segment_engine_budget"), (1500, "segment_engine_budget")])
        self.assertEqual(step_measure.summary(step_measure.history(self.home, [identity])[identity], False)[1]["peak_mib"], 7854)
        self.assertEqual(self.step("run2", identity, *workers, drawing=7854), [(4800, "measured_step"), (900, "measured_step")])
        # A worker that was never measured keeps its declared need.
        self.assertEqual(self.step("run3", identity, ("matte", 2000, 1700)), [(2000, "segment_engine_budget")])

    def test_a_declared_need_that_is_too_low_is_corrected_by_the_workers_own_peak(self):
        identity = self.identity({"kind": "segment", "engine": "sam3"})
        self.step("run1", identity, ("sam3", 3000, 5200))
        self.assertEqual(self.step("run2", identity, ("sam3", 3000, 5200)), [(5200, "measured_step")])
        # One outlier among three or more runs does not set the need.
        self.step("run3", identity, ("sam3", 3000, 7000))
        self.assertEqual(self.step("run4", identity, ("sam3", 3000, 5200)), [(5200, "measured_step")])
        self.assertEqual(step_measure.worker_history(self.home, [identity])[identity]["sam3"], [5200, 7000])

    def test_a_worker_that_ran_here_starts_within_the_margin_of_its_peak(self):
        identity = self.identity({"kind": "segment", "engine": "sam3"})
        self.step("run1", identity, ("sam3", 6000, 7600))
        self.assertEqual(self.step("run2", identity, ("sam3", 6000, 7600)), [(7600, "measured_step")])
        self.step("run3", identity, ("sam3", 6000, 7900))
        self.broker.record_workers("run4", identity, {"sam3": 7900})
        with self.assertRaisesRegex(gpu_admission.UnreachableVRAM, "sam3 needs 7900 MiB.*measured here.*at most 7500 of 8192"):
            self.step("run5", identity, ("sam3", 6000, 7600))

    def test_a_worker_in_a_process_of_its_own_gets_and_leaves_its_own_peak(self):
        self.enterContext(patch.object(sys, "path", [str(self.home), *sys.path]))
        import worker_run

        identity = self.identity({"kind": "segment", "engine": "sam2"})
        code = """
import sys
sys.path.insert(0, sys.argv[1])
import gpu_admission, host_info, step_measure
from broker_runner import gpu
host_info._physical_ram_mib = lambda available=False: 64000
gpu_admission.physical_sample = lambda: {"total_vram_mib": 8192, "free_vram_mib": 7900}
with gpu({"model": "sam3", "transient": True, "resources": {"vram_mib": 3000}}, 1, None):
    step_measure.peak(4100)
"""
        for scope in ("run1", "run2"):
            known = step_measure.worker_history(self.home, [identity]).get(identity)
            with step_measure.record(self.broker, scope, identity, {}, worker_peaks=known) as observed:
                worker_run.run([sys.executable, "-I", "-c", code, TOOLS],
                               dict(os.environ, ARTPIPE_HOME=str(self.home)), "test segment worker")
        self.assertEqual(sorted(row["job"]["resources"]["vram_mib"] for row in self.broker.list(history=True)), [3000, 4100])
        self.assertEqual(step_measure.worker_history(self.home, [identity])[identity], {"sam3": [4100, 4100]})

    def test_doctor_names_a_worker_that_could_never_start(self):
        step = {"kind": "segment", "id": "a", "engine": "sam3", "device": "cuda", "image": "a.png", "prompt": "cat"}
        host = {"ram_mib": 32000, "ram_available_mib": 30000, "device_resolution": {"device": {"vram_mib": 8192, "free_mib": 5000}}}
        def row(most, **known):
            return job_fit.rows([step], host, (), steer.backend, reachable_mib=most, measurements=[
                {"id": "a", "peak_mib": None, "worker_peaks_mib": known}])[0]
        self.assertRegex(row(5000)["reason"], "sam3 needs 6000 MiB.*declared.*at most 5000 of 8192 MiB.*Free memory on this card")
        self.assertEqual(row(5000)["verdict"], "here")
        self.assertRegex(row(7000)["reason"], "^free 1000 MiB more")
        self.assertRegex(row(7000, sam3=7400)["reason"], "sam3 needs 7400 MiB.*measured here")
        self.assertRegex(row(7200, sam3=7400)["reason"], "^free ")

    def test_segment_declared_limit_is_not_relaxed_to_nine_tenths_of_the_card(self):
        step = {"kind": "segment", "id": "a", "engine": "sam3", "device": "cuda"}
        host = {"ram_mib": 32000, "ram_available_mib": 30000,
                "device_resolution": {"device": {"vram_mib": 6144, "free_mib": 5800}}}
        row, = job_fit.rows([step], host, (), steer.backend, reachable_mib=5800)
        self.assertIn("at most 5800 of 6144 MiB can come free", row["reason"])

    def test_step_admission_caps_at_total_vram(self):
        job = {"resources": {"vram_mib": 15900, "source": "measured_step"}}
        fit = gpu_admission.fit(job, {"total_vram_mib": 16000, "available_vram_mib": 16000})
        self.assertEqual((fit["required_vram_mib"], fit.get("blocked_reason")), (16000, None))
        cold = {"resources": {"vram_mib": 15900, "source": "measured_cold"}}
        self.assertEqual(gpu_admission.fit(cold, {"total_vram_mib": 16000})["blocked_reason"],
                         "exceeds_total_vram")

    def test_a_graph_that_filled_a_small_card_does_not_wait_forever_for_the_last_mib(self):
        job = {"resources": {"vram_mib": 7590, "source": "measured_cold", "observed_graph": True}}
        room = {"total_vram_mib": 7861, "free_vram_mib": 7563, "available_vram_mib": 7563}
        self.assertTrue(gpu_admission.fit(job, {**room, "cache_released": True})["fits_vram"])
        self.assertFalse(gpu_admission.fit(job, room)["fits_vram"])  # not before the cache was released
        busy = gpu_admission.fit(job, {**room, "available_vram_mib": 7000, "cache_released": True})
        self.assertEqual((busy["required_vram_mib"], busy["blocked_reason"]), (7590, "insufficient_available_vram"))

    def test_plan_and_compact_doctor_fields(self):
        hardware = {"devices": [], "ram_mib": 8192, "ram_available_mib": 8192}
        step = {"kind": "particles", "id": "asset", "seed": 17}
        identity = self.identity(step)
        for i, seconds in enumerate((1.1, 1.2, 1.3)):
            self.broker.record_step(f"cpu/{i}", identity, False, seconds, None, None)
        with patch.object(main, "runtime_home", self.home), patch.object(
                main, "diagnostic_hardware", return_value=hardware), patch.object(
                    main, "missing_packages", return_value=[]):
            plan = main.plan({"steps": [step]})
            doctor = main.compact_doctor(main.doctor(False, [step]))
        for report in (plan, doctor):
            row, = report["timing"]["steps"]
            self.assertEqual((row["seconds"], row["samples"]), ([1.1, 1.3], 3))
            self.assertEqual((row["peak_mib"], row["peak_samples"]), (None, 0))
            self.assertEqual(report["runnability"][0]["verdict"], "now")

    def test_compact_doctor_reports_endpoint_metering(self):
        cfg_api = main.art_config
        cfg_api.store(["endpoints.s.url=https://a.example/v1", "endpoints.s.metered=false"], home=self.home, env={})
        cfg = cfg_api.load(self.home, env={})
        hardware = {"devices": [], "ram_mib": 8192, "ram_available_mib": 8192}
        with patch.object(main, "runtime_home", self.home), patch.object(cfg_api, "load", return_value=cfg), \
                patch.object(main, "diagnostic_hardware", return_value=hardware), \
                patch.object(main, "missing_packages", return_value=[]):
            doctor = main.compact_doctor(main.doctor(False, [{"kind": "particles", "id": "asset", "seed": 17}]))
        fact = doctor["endpoint_metering"]["s"]
        self.assertEqual((fact["metered"], fact["metered_by"], fact["metered_host"]), (False, "caller", "a.example"))
        self.assertTrue(fact["metered_at"])


class WholeProcessTests(unittest.TestCase):
    """A worker's need is all it holds on the card: torch's cache and the CUDA context too, not only its tensors."""

    def setUp(self):
        self.home = Path(self.enterContext(TemporaryDirectory()))

    def torch(self, now, most):
        cuda = SimpleNamespace(memory_reserved=lambda device: now * 2**20, max_memory_reserved=lambda device: most * 2**20,
                               max_memory_allocated=lambda device: 900 * 2**20)
        return SimpleNamespace(cuda=cuda)

    def test_the_drivers_figure_for_the_process_brings_the_context(self):
        listed = f"{os.getpid()}, 1400\n{os.getpid() + 1}, 6000\n"
        with patch.object(gpu_admission.subprocess, "check_output", return_value=listed):
            self.assertEqual(step_measure.process_peak(self.torch(1000, 1000)), 1400)
            # The driver sees this moment; the higher cache of before had the same context beside it.
            self.assertEqual(step_measure.process_peak(self.torch(1000, 3000)), 3400)

    def test_where_the_driver_names_no_process_the_context_is_measured_once_per_card(self):
        calls, card = [], {"device": "GPU-a"}

        def run(command, **options):
            calls.append(command[0])
            return "[N/A], [N/A]\n" if command[0] == "nvidia-smi" else "382\n"
        with patch.object(gpu_admission.subprocess, "check_output", side_effect=run), \
                patch.object(gpu_admission, "physical_sample", side_effect=lambda: card), \
                patch("paths.resolve_runtime_home", return_value=self.home):
            for _ in range(2):
                self.assertEqual(step_measure.process_peak(self.torch(0, 2000)), 2382)
            self.assertEqual(calls.count(sys.executable), 2)  # one measurement and its repeat
            card = {"device": "GPU-b"}
            step_measure.process_peak(self.torch(0, 2000))
            self.assertEqual(calls.count(sys.executable), 4)

    def test_no_worker_reports_torchs_own_counter_as_its_peak(self):
        tools = Path(step_measure.__file__).parent
        reported = [(file.name, line.strip()) for file in tools.rglob("*.py")
                    for line in file.read_text(encoding="utf-8").splitlines()
                    if re.search(r"\bpeak\(\s*(round\()?torch\.|\"peak\", torch\.", line)]
        self.assertEqual(reported, [])

    def test_an_unknown_or_disturbed_context_records_nothing(self):
        for answers in (["", "300", "900"], ["", "-40", "310"], ["", OSError("no driver")]):
            with patch.object(gpu_admission.subprocess, "check_output", side_effect=answers), \
                    patch.object(gpu_admission, "physical_sample", return_value={"device": "GPU-a"}), \
                    patch("paths.resolve_runtime_home", return_value=self.home):
                self.assertIsNone(step_measure.process_peak(self.torch(0, 2000)))
        self.assertFalse((self.home / "data").exists())

    def test_old_records_keep_their_times_but_only_a_graphs_own_reading_stays_a_peak(self):
        broker = Broker(self.home)
        keys = {name: (name, "", "", "") for name in ("cutout", "image")}
        lease = broker.submit({"model": "klein", "step_scope": "image/0"})
        with broker._db(True) as db:
            db.execute("DROP TABLE whole_peaks")
            db.execute("UPDATE jobs SET result='{\"cold_peak_mib\": 6000}' WHERE id=?", (lease,))
            for name, mib in (("cutout", 1200.5), ("image", 6000)):
                db.execute("INSERT INTO step_observations VALUES(?,?,?,?,?,?,?,?,?)",
                           (name + "/0", *keys[name], 0, 9, mib, None))
        found = step_measure.history(self.home, keys.values())     # planning before any new run
        self.assertEqual([found[keys[name]][0] for name in keys], [(0, 1, 9, 9, 0, None, None)] * 2)
        # Interrupt the first upgrade after creating the marker but before importing the peaks.
        import sqlite3
        connect = sqlite3.connect

        def interrupted(*args, **kwargs):
            db = connect(*args, **kwargs)
            db.set_authorizer(lambda action, table, *_: sqlite3.SQLITE_DENY
                              if action == sqlite3.SQLITE_INSERT and table == "whole_peaks" else sqlite3.SQLITE_OK)
            return db

        with patch.object(sqlite3, "connect", interrupted), self.assertRaises(sqlite3.DatabaseError):
            Broker(self.home)
        broker = Broker(self.home)
        found = step_measure.history(self.home, keys.values())
        self.assertEqual([found[keys[name]][0][4:6] for name in keys], [(0, None), (1, 6000)])
        broker.record_step("cutout/1", keys["cutout"], False, 9, 1650, None)
        self.assertEqual(step_measure.history(self.home, keys.values())[keys["cutout"]][0][1:6], (2, 9, 9, 1, 1650))


class HostSpeedTests(unittest.TestCase):
    """Fallback ranges follow a measured or declared factor, never a device name."""

    def setUp(self):
        folder = self.enterContext(TemporaryDirectory())
        self.home = Path(folder)
        self.broker = Broker(self.home)
        self.enterContext(patch.dict(os.environ, {}, clear=False))
        os.environ.pop("ARTPIPE_HOST_SPEED", None)
        self.draw = {"kind": "image", "id": "a", "engine": "klein", "width": 512, "height": 512, "seed": 1}
        self.other = {"kind": "image", "id": "b", "engine": "sdxl", "width": 512, "height": 512, "seed": 1}

    def record(self, step, warm, seconds, peak=2000, count=3):
        identity = next(step_measure.identities([step], steer.backend, self.home))
        for i in range(count):
            self.broker.record_step(f"{step['id']}/{warm}/{seconds}/{i}", identity, warm, seconds, peak, None)

    def fallback(self, step=None):
        return job_timing.estimate([step or self.other], steer.backend, home=self.home)

    def test_no_samples_leave_the_ranges_alone(self):
        report = self.fallback()
        row, = report["steps"]
        self.assertEqual(report["host_speed"]["source"], "none")
        self.assertIn("unscaled reference figures", report["estimate_basis"])
        self.assertEqual((row["samples"], row["seconds"], "fallback_scale" in row),
                         (0, [7 + 1, 40 + 6], False))

    def test_each_person_searched_for_held_things_or_clothes_adds_a_model_load(self):
        step = {"id": "s", "kind": "partsplit", "input": "p.png", "mask": "m.png", "parts": ["arm"]}

        def high(**more):
            row, = self.fallback({**step, **more})["steps"]
            return row["seconds"][1]
        plain, load = high(parts=None), job_timing.GPU_RANGES["segment"][1]
        self.assertEqual([high() - plain, high(figures=3) - plain, high(parts=None, body="person") - plain], [load, 3 * load, load])
        self.assertEqual([high(held=False) - plain, high(parts=None, body="bird") - plain], [load, 0])

    def test_a_film_that_may_be_drawn_again_raises_only_the_upper_time(self):
        step = {"id": "s", "kind": "video", "prompt": "A boat", "seed": 1}
        low, high = job_timing.GPU_RANGES["video"]

        def seconds(**more):
            row, = self.fallback({**step, **more})["steps"]
            return row["seconds"]
        once = seconds(retries=0)
        film = high + film_subject.SECONDS
        self.assertEqual([seconds()[0] - once[0], seconds()[1] - once[1], seconds(retries=3)[1] - once[1]], [0, film, 3 * film])
        self.assertEqual(once[0], low + job_timing.COLD_LOAD[0])
        for retries, row in ((0, [60, 70]), (1, [60, 120])):
            film = {**step, "id": f"s{retries}", "retries": retries}
            self.record(film, False, 60, count=2)
            self.record(film, False, 70, count=1)
            self.assertEqual(seconds(retries=retries), row)

    def test_unmeasured_video_estimate_is_in_realistic_range(self):
        step = {"id": "v", "kind": "video", "prompt": "A boat", "seed": 1}
        est = self.fallback(step)
        self.assertLess(est["estimated_seconds"], 200)
        self.assertGreater(est["estimated_seconds"], 60)
        # Measured on a 16 GB card: vace 58 to 249 s, a14b 172 to 249 s. A larger model must not get the small one's time.
        for engine, low, high in (("vace", 58, 249), ("a14b", 172, 249)):
            row, = self.fallback({**step, "engine": engine})["steps"]
            self.assertLessEqual(row["seconds"][0], low + job_timing.COLD_LOAD[0])
            self.assertGreaterEqual(row["seconds"][1], high)
        self.record({**step, "engine": "a14b"}, False, 210)
        self.assertLess(job_timing.host_speed(self.home)["gpu"], 1.2)

    def test_a_piece_may_be_drawn_four_times_unless_it_asks_for_one_take(self):
        step = {"id": "s", "kind": "music", "tags": "slow piano", "seed": 1}

        def seconds(**more):
            row, = self.fallback({**step, **more})["steps"]
            return row["seconds"]
        single = {"take_select": "single"}
        plain = seconds(**single)
        take = job_timing.ace_range({"seconds": 24}, {"gpu": 1, "cpu": 1})[1]
        for full in ({}, {"key": "D minor"}, {"tags": "slow piano in D minor"}):
            self.assertEqual([round(a - b, 3) for a, b in zip(seconds(**full), plain)], [0, round(3 * take, 3)])
        self.assertEqual([a - b for a, b in zip(seconds(engine="stable_audio", key="D minor"), seconds(engine="stable_audio"))],
                         [0, 3 * job_timing.RUN_RANGES["music/stable_audio"][1]])
        for once in ({"batch_size": 2}, {"tags": "drums only"}):
            self.assertEqual(seconds(**once, key="D minor"), seconds(**once, **single))
        self.record(step, False, 80)
        self.assertEqual(seconds(**single), plain)
        self.record({**step, **single}, False, 20)
        self.assertEqual(seconds(**single), [20, 20])
        self.assertEqual(seconds(), [80, 320])

    def test_finished_runs_replace_the_shared_range(self):
        def row(speed=1, **step):
            with patch.object(job_timing, "host_speed", return_value={"gpu": speed, "cpu": 1, "source": "declared"}):
                return self.fallback({"id": "s", **step})["steps"][0]["seconds"]
        for name, (low, high) in job_timing.RUN_RANGES.items():
            kind, model = name.split("/")
            self.assertTrue(kind in main.contract.FIELDS and 0 < low < high, name)
            self.assertFalse(kind in job_timing.CPU_RANGES and model == "cpu", name)
            self.assertIsNone(job_timing.registry.hook(kind, "seconds"), name)
        ranges = job_timing.RUN_RANGES
        self.assertEqual(row(kind="charrig", input="a.png"), list(ranges["charrig/cpu"]))                # its loads are in it
        self.assertEqual(row(kind="voice", text="Hello"), list(ranges["voice/kokoro"]))
        self.assertEqual(row(kind="voice", text="Hello", engine="qwen", speed=1), list(ranges["voice/qwen"]))
        self.assertEqual(row(2, kind="guidedvideo", prompt="x"), [2 * n for n in ranges["guidedvideo/wan"]])
        self.assertEqual(row(kind="atlas", inputs=["a.png"]), [.1, 45])
        for named in ({}, {"engine": "auto"}, {"engine": "dwpose"}):
            self.assertEqual(row(kind="keypoints", input="a.png", **named), list(ranges["keypoints/onnx"]))
        self.assertGreater(row(kind="keypoints", input="a.png", engine="sam3d_body")[1], 45)

    def ace_seconds(self, length, sung=False, warm=False, **more):
        step = {"id": "s", "kind": "music", "engine": "acestep_base", "tags": "folk", "seconds": length, "seed": 1, **more,
                **({"lyrics": "[Verse]\nMorning light across the floor"} if sung else {})}
        rows = job_timing.estimate([{**step, "id": "before"}] * warm + [step], steer.backend, home=self.home)["steps"]
        self.assertEqual((rows[-1]["warm"], rows[-1]["samples"]), (bool(warm), 0))
        return rows[-1]["seconds"]

    def test_the_ranges_of_ace_step_hold_its_timed_runs(self):
        # As measured, and by the speed the older runs gave this machine. At least 30 of the 32 times must be in range.
        for factor, missed in ((1, [(3, "take_select")]), (.803, [(3, "take_select"), (4,)])):
            speed = {"gpu": factor, "cpu": 1.0, "source": "measured"}
            outside = []
            with patch.object(job_timing, "host_speed", return_value=speed):
                for number, (length, sung, warm, one, up_to_four) in enumerate(ACE_RUNS, 1):
                    for seconds, more in ((one, {"take_select": "single"}), (up_to_four, {})):
                        low, high = self.ace_seconds(length, sung, warm, **more)
                        if not low <= seconds <= high:
                            outside.append((number, *more))
            self.assertEqual(outside, missed)

    def test_a_song_of_30_seconds_plans_in_minutes_not_in_ten(self):
        for more, most in (({"take_select": "single"}, 45), ({}, 105), ({"sung": True}, 200)):
            self.assertLess(self.ace_seconds(30, **more)[1], most)
        self.assertLess(self.ace_seconds(10)[1], self.ace_seconds(90)[1])

    def test_ace_ranges_follow_the_speed_of_the_machine(self):
        with patch.object(job_timing, "host_speed", return_value={"gpu": 4, "cpu": 2, "source": "declared"}):
            slow = self.ace_seconds(30, True, True, take_select="single")
        self.assertEqual(slow, [round(4 * 3.8 + 2 * (3 + 4.5), 3), round(4 * 11 + 2 * (9 + 24), 3)])

    def test_steps_that_check_their_own_result_may_draw_again(self):
        def seconds(kind, **more):
            step = {"id": "a", "kind": kind, "input": "a.png", "seed": 1, **more}
            with patch.object(job_timing, "own_tries", wraps=job_timing.own_tries) as own:
                full = job_timing.estimate([step], lambda s: "mvadapter", home=self.home)["steps"][0]["seconds"]
                own.side_effect = lambda s: 1
                return full, job_timing.estimate([step], lambda s: "mvadapter", home=self.home)["steps"][0]["seconds"]
        for kind, more, draws in (("mesh", {}, 3), ("multiview", {}, 3), ("multiview", {"tries": 1}, 1), ("multiview", {"tries": 2}, 2)):
            with self.subTest(kind, **more):
                full, once = seconds(kind, **more)
                upper = job_timing.GPU_RANGES[kind][1]
                self.assertEqual([round(a - b, 3) for a, b in zip(full, once)], [0, (draws - 1) * upper])

    def test_tries_of_a_multiview_ask_for_no_vision_model(self):
        import picture_gate
        import user_extensions
        with patch.object(picture_gate, "endpoint", side_effect=AssertionError("asked for a vision model")):
            self.assertEqual(user_extensions.job_requirements([{"id": "v", "kind": "multiview", "tries": 3}], {}), [])

    def test_measured_times_with_and_without_held_things_stay_apart(self):
        step = {"id": "s", "kind": "partsplit", "input": "p.png", "mask": "m.png", "parts": ["arm"]}
        keys = [list(step_measure.identities([{**step, **more}], steer.backend, self.home))[0]
                for more in ({}, {"held": True}, {"held": False}, {"held": True, "figures": 2})]
        self.assertEqual(len(set(keys)), 4)

    def test_a_larger_job_never_borrows_the_peak_of_a_smaller_one(self):
        """Doctor lets a step pass on its own peak, so a peak must belong to that size and length only."""
        for kind, base, larger in (
                ("video", {"prompt": "a"}, ({"frames": 121}, {"width": 1280})), ("music", {"prompt": "a"}, ({"seconds": 180},)),
                ("image", {"prompt": "a"}, ({"size": [2048, 2048]}, {"batch_size": 4})),
                ("mesh", {"input": "p.png"}, ({"resolution": 1024}, {"texture_size": 4096})),
                ("repaint", {"input": "p.png", "mask": "m.png", "prompt": "a"}, ({"work_pixels": 4194304},)),
                ("videoupscale", {"input": "p.mp4"}, ({"scale": 4}, {"frame_batch": 8})),
                ("loratrain", {"input": "set"}, ({"megapixels": 2},))):
            step = {"id": "s", "kind": kind, **base}
            known = next(step_measure.identities([step], steer.backend, self.home))
            for more in larger:
                with self.subTest(kind, **more):
                    self.assertNotEqual(next(step_measure.identities([{**step, **more}], steer.backend, self.home)), known)

    def test_measured_factor_scales_unmeasured_gpu_steps(self):
        low, high = job_timing.GPU_RANGES["klein"]
        self.record(self.draw, True, 3 * low)
        self.record(self.draw, False, 3 * (high + job_timing.COLD_LOAD[1]))
        # Fewer than three timed runs say nothing about the host.
        self.record(self.other, True, 900, count=2)
        report = self.fallback()
        row, = report["steps"]
        self.assertEqual((report["host_speed"]["source"], report["host_speed"]["gpu"],
                          report["host_speed"]["classes"]), ("measured", 3.0, 2))
        low, high = job_timing.GPU_RANGES["sdxl"]
        self.assertEqual((row["samples"], row["fallback_scale"], row["seconds"]),
                         (0, 3.0, [round(3 * low + 1, 3), round(3 * high + 6, 3)]))
        measured, = job_timing.estimate([self.draw], steer.backend, home=self.home)["steps"]
        self.assertNotIn("fallback_scale", measured)
        self.assertEqual(measured["samples"], 3)

    def test_warm_runs_count_when_the_same_step_recorded_a_peak(self):
        self.record(self.draw, True, 30, peak=None)
        self.assertEqual(self.fallback()["host_speed"]["source"], "none")
        self.record(self.draw, False, 5, peak=1234, count=1)
        report = self.fallback()
        self.assertEqual((report["host_speed"]["source"], report["host_speed"]["gpu"]), ("measured", 7.5))

    def test_profile_cost_uses_host_speed_until_local_samples_exist(self):
        self.record(self.draw, True, 12)
        costs = [({"id": "b", "seconds": 10}, {})]

        def estimate():
            return job_timing.estimate([self.other], steer.backend, costs=costs, home=self.home)["steps"][0]

        row = estimate()
        self.assertEqual((row["fallback_scale"], row["seconds"]), (3.0, [25, 45]))
        with patch.dict(os.environ, {"ARTPIPE_HOST_SPEED": "2"}):
            self.assertEqual(estimate()["seconds"], [17, 32])
        self.record(self.other, False, 55)
        row = estimate()
        self.assertEqual((row["samples"], row["seconds"]), (3, [55, 55]))
        self.assertNotIn("fallback_scale", row)

    def test_cpu_profile_cost_uses_only_declared_speed(self):
        self.record(self.draw, True, 12)
        cost = ({"id": "b", "seconds": 10, "method": "cpu"}, {})
        with patch.dict(os.environ, {"ARTPIPE_HOST_SPEED": "2"}):
            cpu = job_timing.estimate([self.other], steer.backend, costs=[cost], home=self.home)["steps"][0]
        self.assertEqual(cpu["seconds"], [16, 26])
        cpu = job_timing.estimate([self.other], steer.backend, costs=[cost], home=self.home)["steps"][0]
        self.assertEqual(cpu["seconds"], [8, 13])

    def test_lookreview_fallback_includes_verification_once_in_total(self):
        step = {"id": "r", "kind": "lookreview", "device": "cuda",
                "reference": "ref.png", "takes": ["take.png"], "brief": "A lantern"}
        from vision_detail import LOCAL_PROFILE

        # Unmeasured lookreview also budgets native detail views at the local cap (GPU prefill rate 25).
        native = (4 * LOCAL_PROFILE[0] - 2 * 1024**2) / 32**2 / 25
        row = self.fallback(step)["steps"][0]
        self.assertEqual(row["model_verification_seconds"], [8, 180])
        self.assertEqual(row["seconds"], [14, round(261 + native, 3)])
        with patch("capabilities.lookreview.plan.verification_cached", return_value=True):
            cached = self.fallback(step)["steps"][0]
            self.assertEqual(cached["seconds"], [6, round(81 + native, 3)])
            self.assertNotIn("model_verification_seconds", cached)
        self.record(step, False, 240)
        row = self.fallback(step)["steps"][0]
        self.assertEqual(row["seconds"], [240, 240])
        self.assertNotIn("model_verification_seconds", row)

    def test_lookreview_fallback_uses_header_sizes_and_recorded_device_rate(self):
        from PIL import Image
        from capabilities.lookreview import plan

        step = {"id": "r", "kind": "lookreview", "device": "cuda", "brief": "A lantern",
                "reference": "output/artpipe/fixture/ref.png", "takes": ["output/artpipe/fixture/take.png"]}
        fixture = self.home / "output/artpipe/fixture"
        fixture.mkdir(parents=True)
        Image.new("RGB", (1024, 1024)).save(fixture / "ref.png")
        Image.new("RGB", (512, 512)).save(fixture / "take.png")
        with patch.object(plan, "verification_cached", return_value=True):
            self.assertEqual(self.fallback(step)["steps"][0]["seconds"], [6, 81])
            Image.new("RGB", (2048, 1024)).save(fixture / "take.png")
            self.assertEqual(self.fallback(step)["steps"][0]["seconds"], [6, 121.96])
            key = plan.prefill_key("cuda", self.home)
            with step_measure.record(self.broker, "prefill-fixture", ("fixture", "", "", ""), {}) as obs:
                obs.prefill[key] = 1 / 64
            self.assertEqual(self.fallback(step)["steps"][0]["seconds"], [6, 97])
            cpu = self.fallback(dict(step, device="cpu"))["steps"][0]
            self.assertEqual(cpu["seconds"], [27, 524.8])

    def test_measured_factor_ignores_cpu_runs_and_is_bounded(self):
        self.record(self.draw, True, 9999, peak=None)
        self.assertEqual(self.fallback()["host_speed"]["source"], "none")
        self.record(self.draw, True, 10000)
        self.assertEqual(self.fallback()["host_speed"]["gpu"], job_timing.SPEED_BOUNDS[1])
        cpu = {"kind": "particles", "id": "p", "seed": 1}
        self.assertEqual(job_timing.estimate([cpu], steer.backend, home=self.home)["steps"][0]
                         .get("fallback_scale"), None)

    def test_declared_factor_wins_and_scales_cpu_ranges(self):
        low, high = job_timing.GPU_RANGES["klein"]
        self.record(self.draw, True, 3 * low)
        cpu = {"kind": "particles", "id": "p", "seed": 1}
        base = job_timing.estimate([cpu], steer.backend, home=self.home)["steps"][0]["seconds"]
        with patch.dict(os.environ, {"ARTPIPE_HOST_SPEED": "2.5"}):
            report = job_timing.estimate([self.other, cpu], steer.backend, home=self.home)
        self.assertEqual((report["host_speed"]["source"], report["host_speed"]["gpu"]), ("declared", 2.5))
        gpu_row, cpu_row = report["steps"]
        self.assertEqual(gpu_row["seconds"][0], round(job_timing.GPU_RANGES["sdxl"][0] * 2.5 + 1, 3))
        self.assertEqual(cpu_row["seconds"], [round(base[0] * 2.5, 3), round(base[1] * 2.5, 3)])
        with patch.dict(os.environ, {"ARTPIPE_HOST_SPEED": "0"}):
            self.assertEqual(job_timing.estimate([self.other], steer.backend,
                                                 home=self.home)["host_speed"]["source"], "measured")

    def test_no_device_name_selects_a_factor(self):
        source = Path(job_timing.__file__).read_text().lower()
        for name in ("rtx", "geforce", "8192", "laptop", "3080", "5080"):
            self.assertNotIn(name, source)


class FreeSettlesTests(unittest.TestCase):
    """The clean-start sample comes after ComfyUI has dropped its cache, not before."""

    def readings(self, values):
        calls = []
        pending = iter(values)

        def api(path, body=None, **kwargs):
            calls.append(path)
            if path == "/system_stats":
                mib = 2**20
                return {"devices": [{"type": "cuda", "name": "gpu", "vram_total": 16000 * mib,
                                     "vram_free": next(pending) * mib}]}
            return {}
        return api, calls

    def test_waits_until_the_cache_is_gone(self):
        api, calls = self.readings([100, 100, 3000, 9000, 14000] + [14000] * 6)
        with TemporaryDirectory() as folder, patch.object(main, "api", api), patch.object(
                main, "runtime_home", Path(folder)), patch.object(main.time, "sleep"):
            main.settle_after_free()
        self.assertEqual(calls, ["/system_stats"] * 9)

    def test_verified_baseline_waits_through_a_flat_cached_plateau(self):
        api, _ = self.readings([6000] * 6 + [15300] * 6)
        with (patch.object(main, "api", api), patch.object(main.time, "sleep"),
              patch.object(main.comfy_memory, "server_mib", return_value=9600) as usage):
            self.assertTrue(main.settle_after_free(verify=True))
        usage.assert_called_once()

    def test_verified_baseline_rejects_unknown_process_at_high_occupancy(self):
        api, _ = self.readings([6000] * 6)
        with (patch.object(main, "api", api), patch.object(main.time, "sleep"),
              patch.object(main.comfy_memory, "server_mib", return_value=None)):
            self.assertFalse(main.settle_after_free(verify=True))

    def test_free_idle_comfy_settles_after_the_request(self):
        api, calls = self.readings([14000] * 6)
        with TemporaryDirectory() as folder, patch.object(main, "api", api), patch.object(
                main, "runtime_home", Path(folder)), patch.object(main.time, "sleep"), patch.object(
                    main.comfy_server, "queue", return_value={"queue_running": [], "queue_pending": []}):
            self.assertTrue(main.free_idle_comfy())
        self.assertEqual(calls[0], "/free")
        self.assertEqual(calls[1:], ["/system_stats"] * 5)

    def test_gives_up_when_comfyui_does_not_answer_or_never_settles(self):
        def offline(path, body=None, **kwargs):
            raise next(iter(main.comfy_server.OFFLINE))("down")
        with patch.object(main, "api", offline), patch.object(main.time, "sleep"):
            main.settle_after_free()
        api, calls = self.readings(range(0, 100000, 100))
        clock = iter(range(1000))
        with TemporaryDirectory() as folder, patch.object(main, "api", api), patch.object(
                main, "runtime_home", Path(folder)), patch.object(main.time, "sleep"), patch.object(
                    main.time, "monotonic", side_effect=lambda: next(clock) * 4):
            main.settle_after_free(timeout=12)
        self.assertEqual(len(calls), 2)


class GraphPeakTests(unittest.TestCase):
    def test_peak_is_device_growth_from_the_clean_start(self):
        entry = {"clean_start": True, "inflight_memory_samples": 4, "initial_vram_mib": 155, "peak_vram_mib": 7069,
                 "initial_torch_vram_mib": 0, "peak_torch_vram_mib": 1548}
        self.assertEqual(main.graph_peak(entry), 6914)
        result = {}
        main.record_cold_peak(entry, result)
        self.assertEqual(result, {"cold_peak_mib": 6914})

    def test_peak_needs_samples_and_growth(self):
        entry = {"memory_samples": 1, "initial_vram_mib": 155, "peak_vram_mib": 7069}
        self.assertIsNone(main.graph_peak(entry))
        self.assertIsNone(main.graph_peak({"clean_start": True, "inflight_memory_samples": 2,
                                           "initial_torch_vram_mib": 10, "peak_torch_vram_mib": 700}))
        self.assertIsNone(main.graph_peak({"memory_samples": 3, "initial_vram_mib": 500, "peak_vram_mib": 500}))
        result = {}
        main.record_cold_peak({"memory_samples": 3}, result)
        self.assertEqual(result, {})

    def test_placement_peak_counts_for_other_steps_but_never_for_a_larger_or_heavier_job(self):
        import broker
        import job_timing
        import steer
        import step_measure

        with TemporaryDirectory() as folder:
            home = Path(folder)
            q = broker.Broker(home)
            self.addCleanup(q.close)
            first = {"id": "a", "kind": "image", "engine": "krea2", "offload": "encoder_cpu",
                     "steps": 8, "sampler": "euler", "scheduler": "normal", "cfg": 1,
                     "width": 864, "height": 1536, "prompt": "a" * 700, "seed": 1}
            second = {"id": "b", "kind": "image", "engine": "krea2", "offload": "encoder_cpu",
                      "steps": 10, "sampler": "euler", "scheduler": "simple", "cfg": 1,
                      "width": 1280, "height": 960, "prompt": "short", "seed": 2}
            ident, = step_measure.identities([first], steer.backend, home)
            pkey, = step_measure.peak_keys([first], steer.backend, home)
            q.record_step("run1/a", ident, False, 26.0, 12805.0, None, peak_key=pkey)
            est = job_timing.estimate([second], steer.backend, home=home)["steps"][0]
            self.assertEqual(est["peak_mib"], 12805.0)
            self.assertEqual(est["peak_samples"], 1)
            for heavier in ({"width": 1536, "height": 1024}, {"batch_size": 2}, {"cfg": 4}, {"steps": 8, "scheduler": "normal", "width": 2048}):
                with self.subTest(heavier=heavier):
                    est = job_timing.estimate([{**second, **heavier}], steer.backend, home=home)["steps"][0]
                    self.assertIsNone(est["peak_mib"])
