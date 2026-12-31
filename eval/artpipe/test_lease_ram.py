"""Tests for central local-helper RAM reservations and profile scoping."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import broker
import broker_runner
import host_info
import lease_ram
import step_measure
from test_graph_ram import Jobs


class LeaseRamTests(Jobs, unittest.TestCase):
    def test_mixed_queue_reserves_by_the_sam3_search_version(self):
        old = {"model": "sam3", "transient": True, "ram_hint": {"size": "vlarge", "prompts": "heavy"},
               "resources": {"source": "segment_engine_budget", "vram_mib": 6000}}
        new = {**old, "ram_hint": {**old["ram_hint"], "sam3_chunked": 1}}
        q = broker.Broker(self.home)
        self.addCleanup(q.close)
        old_job, new_job = [q.status(q.submit(job))["job"] for job in (old, new)]
        self.assertEqual(old_job["resources"]["ram_mib"], 26112)
        self.assertEqual(new_job["resources"]["ram_mib"], 6656)
        self.assertNotEqual(lease_ram.profile(old), lease_ram.profile(new))

    def test_mask_ordering_and_non_sam3_workers_keep_their_canvas_budget(self):
        pixels = 3840 * 2160
        with patch.object(lease_ram, "image_pixels", return_value=pixels):
            unchunked = lease_ram.ram_hint(["image"], prompts=90)
            chunked = lease_ram.ram_hint(["image"], prompts=90, sam3_chunked=True)
        # The ordering stage needs three unpacked bools per part, beside the packed mask.
        self.assertGreaterEqual(chunked["extra_mib"] * 2**20, (90 - 16) * pixels * 3.125)
        self.assertGreaterEqual(unchunked["extra_mib"] * 2**20, (90 - 16) * pixels * 12)

    def test_ram_hint_reads_dimensions_lazily_and_buckets_sizes_and_prompts(self):
        small = self._png("small.png", (512, 512))
        large = self._png("large.png", (1536, 1024))
        vlarge = self._png("vlarge.png", (3840, 2160))

        self.assertEqual(lease_ram.ram_hint([small]), {"size": "small"})
        self.assertEqual(lease_ram.ram_hint([small, large]), {"size": "large"})
        self.assertEqual(lease_ram.ram_hint([vlarge]), {"size": "vlarge"})
        self.assertEqual(lease_ram.ram_hint([small], pixels=3840 * 2160), {"size": "vlarge"})
        self.assertEqual(lease_ram.ram_hint([small], prompts=1), {"size": "small", "prompts": "few"})
        self.assertEqual(lease_ram.ram_hint([large], prompts=10), {"size": "large", "prompts": "many"})
        self.assertEqual(lease_ram.ram_hint([large], prompts=25), {"size": "large", "prompts": "heavy", "extra_mib": 256})
        self.assertEqual(lease_ram.ram_hint([small], prompts=2, heavy=True), {"size": "small", "prompts": "heavy"})

    def test_profile_separates_size_and_prompt_buckets_and_stays_compatible_without_hint(self):
        base = {"model": "sam3", "transient": True}
        small_few = {**base, "ram_hint": {"size": "small", "prompts": "few"}}
        large_heavy = {**base, "ram_hint": {"size": "large", "prompts": "heavy"}}

        p_base = lease_ram.profile(base)
        p_small = lease_ram.profile(small_few)
        p_heavy = lease_ram.profile(large_heavy)
        self.assertEqual(len({p_base, p_small, p_heavy}), 3)

        # Two huge heavy sam3 runs must NOT poison a small 1-prompt sam3 reservation.
        q = broker.Broker(self.home)
        self.addCleanup(q.close)
        for peak in (20434, 20638):
            key = q.submit(large_heavy)
            lease = q.claim("w", None, [])
            q.finish(lease, {"ok": True, "lease_ram_mib": peak})
        heavy_key = q.submit(large_heavy)
        small_key = q.submit(small_few)
        heavy_ram = q.status(heavy_key)["job"]["resources"]["ram_mib"]
        small_ram = q.status(small_key)["job"]["resources"]["ram_mib"]
        self.assertGreaterEqual(heavy_ram, 20638)
        self.assertLess(small_ram, 12000)

    def test_known_helpers_reserve_realistic_size_scaled_ram_without_prior_history(self):
        q = broker.Broker(self.home)
        self.addCleanup(q.close)

        def reserved(job):
            key = q.submit(job)
            ram = q.status(key)["job"]["resources"]["ram_mib"]
            q.cancel(key)
            return ram

        # depth-anything-v2-small: previously 16,384 standalone / 21,504 inside layerise
        depth_small = reserved({"model": "depth-anything-v2-small", "transient": True,
                                "ram_hint": {"size": "small"}, "resources": {"vram_mib": 1500}})
        depth_vlarge = reserved({"model": "depth-anything-v2-small", "transient": True,
                                 "ram_hint": {"size": "vlarge"}, "resources": {"vram_mib": 1500}})
        self.assertGreaterEqual(depth_small, 1038)
        self.assertLessEqual(depth_vlarge, 2048)

        # cutout:feynobg: previously 4,096..20,480
        fey_small = reserved({"model": "cutout:feynobg", "transient": True,
                              "ram_hint": {"size": "small"}, "resources": {"vram_mib": 4000}})
        fey_vlarge = reserved({"model": "cutout:feynobg", "transient": True,
                               "ram_hint": {"size": "vlarge"}, "resources": {"vram_mib": 4000}})
        self.assertGreaterEqual(fey_small, 2662)
        self.assertGreaterEqual(fey_vlarge, 3495)
        self.assertGreater(fey_vlarge, fey_small)
        self.assertLessEqual(fey_vlarge, 5120)

        # cutout:birefnet_matting: previously 20,692
        bm_large = reserved({"model": "cutout:birefnet_matting", "transient": True,
                             "ram_hint": {"size": "large"}, "resources": {"vram_mib": 12500}})
        bm_vlarge = reserved({"model": "cutout:birefnet_matting", "transient": True,
                              "ram_hint": {"size": "vlarge"}, "resources": {"vram_mib": 12500}})
        self.assertGreaterEqual(bm_large, 2082)
        self.assertGreaterEqual(bm_vlarge, 3429)
        self.assertLessEqual(bm_vlarge, 5120)

        # cutout:pixelmatte: previously 16,384 (counted 13.5 GiB reclaimable RssFile)
        pm_small = reserved({"model": "cutout:pixelmatte", "transient": True,
                             "ram_hint": {"size": "small"}, "resources": {"vram_mib": 4500}})
        pm_vlarge = reserved({"model": "cutout:pixelmatte", "transient": True,
                              "ram_hint": {"size": "vlarge"}, "resources": {"vram_mib": 4500}})
        self.assertGreaterEqual(pm_small, 2899)
        self.assertGreaterEqual(pm_vlarge, 4991)
        self.assertLessEqual(pm_vlarge, 7168)

        # vitmatte_base: previously 16,384 via fallback; tiled 1024px peaked at 1,052..1,157 MiB
        vm_small = reserved({"model": "vitmatte_base", "transient": True,
                             "ram_hint": {"size": "small"}, "resources": {"vram_mib": 3500}})
        vm_vlarge = reserved({"model": "vitmatte_base", "transient": True,
                              "ram_hint": {"size": "vlarge"}, "resources": {"vram_mib": 3500}})
        self.assertGreaterEqual(vm_small, 1052)
        self.assertGreaterEqual(vm_vlarge, 1157)
        self.assertLessEqual(vm_vlarge, 2048)

        # sam3 heavy must never reserve less than the measured chunked peak, and stays under 10 GiB
        sam3_heavy = reserved({"model": "sam3", "transient": True,
                               "ram_hint": {"size": "large", "prompts": "heavy", "sam3_chunked": 1}, "resources": {"vram_mib": 6000}})
        self.assertGreaterEqual(sam3_heavy, lease_ram.SAM3_PEAKS_MIB["heavy"]["large"])
        self.assertLess(sam3_heavy, 10 * 1024)
        sam3_vlarge = reserved({"model": "sam3", "transient": True,
                                "ram_hint": {"size": "vlarge", "prompts": "heavy", "sam3_chunked": 1}, "resources": {"vram_mib": 6000}})
        self.assertGreaterEqual(sam3_vlarge, lease_ram.SAM3_PEAKS_MIB["heavy"]["vlarge"])
        self.assertLess(sam3_vlarge, 10 * 1024)

    def test_unknown_transient_helper_keeps_the_conservative_fallback(self):
        low_vram = lease_ram.reservation({"model": "brand_new_helper", "transient": True,
                                          "resources": {"vram_mib": 2000}})
        high_vram = lease_ram.reservation({"model": "brand_new_helper", "transient": True,
                                           "resources": {"vram_mib": 12500}})
        self.assertGreaterEqual(low_vram, 5120)
        self.assertEqual(high_vram, 20692)

        # With weights: covers weights plus headroom (never drops below weights).
        weighted = lease_ram.reservation({"model": "brand_new_helper", "transient": True,
                                          "weights": {"w": 10000 * 2**20 + 1}})
        self.assertGreater(weighted, 10001)
        self.assertEqual(weighted, 18193)

    def test_8k_and_90_named_masks_do_not_share_the_ordinary_heavy_budget(self):
        with patch.object(lease_ram, "image_pixels", return_value=7680 * 4320):
            hint = lease_ram.ram_hint(["image"], prompts=90, sam3_chunked=True)
        job = {"model": "sam3", "transient": True}
        normal = lease_ram.helper_mib({**job, "ram_hint": {"size": "vlarge", "prompts": "heavy", "sam3_chunked": 1}})
        self.assertGreater(lease_ram.helper_mib({**job, "ram_hint": {**hint, "sam3_chunked": 1}}), normal + 3 * 1024)

    def test_the_plan_names_the_figure_the_lease_table_has_for_a_usual_search(self):
        import job_fit
        import segment

        self.assertEqual(segment.SAM3_RAM_MIB, lease_ram.helper_mib(segment._search_job("sam3", [], 6000)))
        self.assertLess(segment.SAM3_RAM_MIB, 10 * 1024)
        picture = str(self._png("scene_plan.png", (1536, 1024)))
        self.assertLess(job_fit.layerise_process_mib(picture) + segment.SAM3_RAM_MIB, 10 * 1024)

    def test_doctor_and_run_refuse_only_what_was_measured(self):
        import job_fit
        import steer
        import ways

        picture = str(self._png("scene.png", (1536, 1024)))
        vlarge_pic = str(self._png("vlarge_scene.png", (3840, 2160)))
        many = {"id": "find", "kind": "segment", "input": picture, "parts": {f"thing_{i}": f"thing {i}" for i in range(20)}}
        few = {**many, "parts": {"cup": "a cup"}}
        whole = {"id": "scene", "kind": "layerfind", "input": picture}
        whole_4k = {"id": "scene4k", "kind": "layerfind", "input": vlarge_pic}
        host = lambda gib: {"ram_mib": gib * 1024, "ram_available_mib": gib * 1024 - 2000,  # noqa: E731
                            "device_resolution": {"device": {"id": "cuda:0", "vram_mib": 16000, "free_mib": 15000}}}
        # With chunked search, both 20-name segment and layerfind fit a 16 GB machine.
        for gib in (16, 24, 32):
            for step in (many, whole):
                row, = job_fit.rows([step], host(gib), [], steer.backend)
                self.assertNotEqual(row["verdict"], "never", (gib, step["kind"], row["reason"]))
                ways.require_ram([few, step], host(gib))
        # A 4 GB host (4096 MiB) refuses 4K layerfind (measured 4297 MiB).
        row4k, = job_fit.rows([whole_4k], host(4), [], steer.backend)
        self.assertEqual(row4k["verdict"], "never")
        for detail in ("4297 MiB", "4096 MiB installed"):
            self.assertIn(detail, row4k["reason"])
        with self.assertRaisesRegex(ways.CannotRun, "4297 MiB.*4096 MiB installed"):
            ways.require_ram([few, whole_4k], host(4))
        # Weights that only add up are an estimate: doctor says so and does not refuse.
        edit = {"id": "e", "kind": "edit", "input": picture, "engine": "klein", "prompt": "x"}
        cost = {"id": "e", "model": "klein", "vram_mib": None, "ram_mib": None, "weights_mib": 17408, "method": "default"}
        for gib, over in ((16, True), (32, False)):
            row, = job_fit.rows([edit], host(gib), [(cost, {})], steer.backend)
            self.assertNotEqual(row["verdict"], "never")
            self.assertEqual("estimate of 19456 MiB" in row["reason"], over, row["reason"])

    def test_two_cold_jobs_do_not_start_on_the_word_of_warm_runs(self):
        q = broker.Broker(self.home)
        self.addCleanup(q.close)
        files = {"internal/weights/a.safetensors": 10240 * 2**20}
        job = self._graph(weights=files, resources={"ram_mib": 13000}, shape={"width": 1024, "height": 1024})
        for held in (None, 8500, 12000):        # growth alone, a part of the weights, all the server held
            self._ran(q, job, 8500, 8500, 8500, held=held)
            reserved = self._asks(q, job)[0]
            self.assertEqual(reserved, 13000)
            lease = {**job, "resources": {"ram_mib": reserved}}
            peer = {"job": broker.json.dumps(lease), "usage": "{}", "id": "other", "process": "{}", "prompt_id": "runs", "card": "cuda:1"}
            with (patch.object(host_info, "_physical_ram_mib", return_value=24000),
                  patch.object(broker.Broker, "_held_ram", return_value=(1, 0))):
                self.assertIsNotNone(broker.Broker.ram_check(lease, [peer])[0])

    def test_two_cold_jobs_wait_when_one_run_measured_a_higher_total(self):
        q = broker.Broker(self.home)
        self.addCleanup(q.close)
        files = {"internal/weights/a.safetensors": 10240 * 2**20}
        job = self._graph(weights=files, resources={"ram_mib": 16000})
        self._held(q, job, 10500, 10500, 15000)
        reserved, basis = self._asks(q, job)
        lease = {**job, "resources": {"ram_mib": reserved, "ram_basis": basis}}
        peer = {"job": broker.json.dumps(lease), "usage": "{}", "id": "other",
                "process": "{}", "prompt_id": "runs", "card": "cuda:1"}
        with (patch.object(host_info, "_physical_ram_mib", return_value=24000),
              patch.object(broker.Broker, "_held_ram", return_value=(1, 0))):
            self.assertIsNotNone(broker.Broker.ram_check(lease, [peer])[0])
        self.assertEqual(reserved, 16000)

    def test_readings_of_the_search_in_one_go_do_not_raise_the_search_in_parts(self):
        q = broker.Broker(self.home)
        self.addCleanup(q.close)
        old = {"model": "sam3", "transient": True, "ram_hint": {"size": "small", "prompts": "many"}}
        new = {**old, "ram_hint": {**old["ram_hint"], "sam3_chunked": 1}}
        with patch.dict(lease_ram.WORK_VERSION, clear=True):        # what older checkouts write into the same queue
            for job in (old, new):
                self._ran(q, job, 18421, 18000)
                self.assertEqual(self._asks(q, job), (19968, "measured for this"))
        self.assertEqual(self._asks(q, new), (6144, "measured for this"))
        self._ran(q, new, 6000, 6100)       # its own readings still raise it
        self.assertEqual(self._asks(q, new), (6656, "measured for this"))

    def test_doctor_and_the_queue_say_where_a_figure_comes_from(self):
        import job_fit
        import steer

        q = broker.Broker(self.home)
        self.addCleanup(q.close)
        step = {"id": "p", "kind": "image", "engine": "klein", "prompt": "x", "width": 1024, "height": 1024}
        host = {"ram_mib": 64000, "ram_available_mib": 60000,
                "device_resolution": {"device": {"id": "cuda:0", "vram_mib": 24000, "free_mib": 23000}}}
        cost = {"id": "p", "model": "klein", "vram_mib": 9574, "ram_mib": 18640, "method": "default"}

        def row():
            known = job_fit.ram_known([step], steer.backend, self.home, [], host)
            found, = job_fit.rows([step], host, [(cost, {})], steer.backend, ram_known=known)
            return found["ram_mib"], found["ram_basis"]

        with patch("residency.weights", return_value=self._graph()["weights"]):
            self.assertEqual(row(), (18640, "estimated"))
            self._held(q, self._graph(**{"device_capacity": {"total_vram_mib": 24000}}), 12000, 12000, 12000)
            self.assertEqual(row(), (18640, "estimated"))       # the graph is not known yet, so nothing lowers
            cost["ram_mib"] = 9000
            self.assertEqual(row(), (9472, "measured for the same weights"))
        lease = {"resources": {"ram_mib": 10752, "ram_basis": "measured for the same weights"}}
        with patch.object(host_info, "_physical_ram_mib", side_effect=lambda available=False: 4000 if available else 64000):
            self.assertIn("reserves 10752 MiB of RAM (measured for the same weights)", broker.Broker.ram_wait(lease, []))

    def test_a_step_says_once_that_it_started_with_less_memory(self):
        report = {"result": {"path": "a.png", "warnings": ["one"]}}
        with step_measure.record(None, "run/step", ("edit", "klein", "x", "y"), report) as seen:
            for _ in range(2):
                seen.collect({"ok": True, "ram_note": "Started alone with 9000 MiB."})
        self.assertEqual(report["result"]["warnings"], ["one", "Started alone with 9000 MiB."])

    def test_mixed_queue_keeps_old_finder_reservations_conservative(self):
        old = {"model": "sam3", "transient": True,
               "resources": {"ram_mib": 9216, "source": "segment_engine_budget"}}
        self.assertGreaterEqual(lease_ram.peer_reservation(old), 20638)
        old["ram_hint"] = {"size": "small", "prompts": "few"}
        self.assertEqual(lease_ram.peer_reservation(old), 9216)

    def test_transient_helper_never_inherits_parent_comfy_step_ram(self):
        q = broker.Broker(self.home)
        self.addCleanup(q.close)
        taken = []
        real = broker.Broker.submit

        class Seen(Exception):
            pass

        def capture(self_b, job, *args, **kwargs):
            key = real(self_b, job, *args, **kwargs)
            taken.append(self_b.status(key)["job"]["resources"]["ram_mib"])
            self_b.cancel(key)
            raise Seen

        # Inside a parent step like view/turn3d (20,480 MiB, no ram_beside_mib):
        # cutout:feynobg must NOT inherit 20,480 MiB.
        run_view = dict(priority=1, name="garments", manifest="m", step="view", owner={}, ram_mib=20480)
        token = step_measure.current.set(step_measure.Observation("scope", run_lease=run_view))
        try:
            with patch.object(broker.Broker, "submit", capture), self.assertRaises(Seen):
                with broker_runner.gpu({"model": "cutout:feynobg", "transient": True,
                                        "ram_hint": {"size": "large"}, "resources": {"vram_mib": 4000}},
                                       1, lambda: None, home=self.home):
                    pass
        finally:
            step_measure.current.reset(token)
        self.assertLess(taken[-1], 6000)

        # Inside layerise (21,504 MiB, ram_beside_mib=1300) with 0 prior runs:
        # depth-anything-v2-small must reserve its own need + beside, NOT 21,504 MiB.
        run_lay = dict(priority=1, name="lay", manifest="m", step="s", owner={}, ram_mib=21504, ram_beside_mib=1300)
        token = step_measure.current.set(step_measure.Observation("scope", run_lease=run_lay))
        try:
            with patch.object(broker.Broker, "submit", capture), self.assertRaises(Seen):
                with broker_runner.gpu({"model": "depth-anything-v2-small", "transient": True,
                                        "ram_hint": {"size": "large"}, "resources": {"vram_mib": 1500}},
                                       1, lambda: None, home=self.home):
                    pass
        finally:
            step_measure.current.reset(token)
        self.assertLess(taken[-1], 4000)


if __name__ == "__main__":
    unittest.main()
