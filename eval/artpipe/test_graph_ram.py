"""What a graph reserves in main memory, out of the readings of earlier runs."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import broker
import comfy_sandbox
import host_info
import lease_ram


class Jobs:
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.enterContext(patch.object(host_info, "_physical_ram_mib", return_value=64000))

    def _png(self, name, size):
        path = self.home / name
        Image.new("RGB", size, (120, 140, 160)).save(path)
        return path

    def _ran(self, queue, job, *peaks, ok=True, held=None):
        for peak in peaks:
            queue.submit(job)
            result = {"ok": ok, "lease_ram_mib": peak, **({"server_ram_mib": held} if held else {})}
            queue.finish(queue.claim("w", None, []), result)

    def _held(self, queue, job, *held, **options):
        """Runs on a server that kept 8,000 MiB, so it grew by little."""
        for mib in held:
            self._ran(queue, job, 8500, held=mib, **options)

    def _asks(self, queue, job):
        key = queue.submit(job)
        resources = queue.status(key)["job"]["resources"]
        queue.cancel(key)
        return resources["ram_mib"], resources["ram_basis"]

    def _graph(self, n=0, side=1024, *, links="edit", server="0.50", sizes=None, **extra):
        return {"model": "picture", "port": 8188, "gpu_config_key": f"config{n}", "resources": {"ram_mib": 18640},
                "weights": {"models/a.safetensors": 4000 * 2**20, "models/b.safetensors": 5574 * 2**20},
                "ram_work": {"links": links, "server": server, "options": [], "sizes": sizes or {"pixels": side * side}}, **extra}

    def _drawn(self, n=0, side=1024, kind="edit", **extra):
        return self._graph(n, side, **{"shape": {"kind": kind, "engine": "e", "width": [side], "height": [side], "batch_size": [1]}, **extra})


class GraphRam(Jobs, unittest.TestCase):
    def test_only_the_same_graph_lowers_an_estimate(self):
        q = broker.Broker(self.home)
        self.addCleanup(q.close)
        for n in (0, 1, 2, 9):
            self._held(q, self._graph(n), 12000)
        self._held(q, self._graph(9, links="other"), 12000, 12000, 12000)
        self.assertEqual(self._asks(q, self._graph(9)), (18640, "estimated"))       # one reading of its own
        self._held(q, self._graph(9), 11500)
        self.assertEqual(self._asks(q, self._graph(9)), (13312, "measured for this"))
        turned = dict(reversed(self._graph()["weights"].items()))
        self.assertEqual(self._asks(q, self._graph(9, weights=turned))[0], 13312)
        self.assertEqual(self._asks(q, self._graph(8)), (18640, "estimated"))
        key = q.submit(self._graph(9))
        self.assertNotIn("ram_file_mib", q.status(key)["job"]["resources"])     # the system cannot drop such memory

    def test_a_graph_that_enlarges_another_picture_keeps_its_estimate(self):
        q = broker.Broker(self.home)
        self.addCleanup(q.close)
        paths = {name: self._png(f"{name}.png", size) for name, size in
                 dict(small=(1024, 1024), large=(4096, 4096), less=(512, 512), tall=(512, 2048)).items()}

        def job(enlarged="1", first="small", second="large"):
            graph = {"1": {"class_type": "LoadImage", "inputs": {"image": str(paths[first])}},
                     "2": {"class_type": "LoadImage", "inputs": {"image": str(paths[second])}},
                     "3": {"class_type": "ImageScaleBy", "inputs": {"image": [enlarged, 0], "scale_by": 4}}}
            found = self._graph()
            found["gpu_config_key"] = comfy_sandbox.graph_keys(found, {"kind": "edit"}, graph, {}, {})[1]
            return {**found, **lease_ram.graph_work(graph, found["weights"], None, Path, {"system": {"comfyui_version": "0.50"}})}

        self.assertEqual(job("1")["gpu_config_key"], job("2")["gpu_config_key"])        # that key does not see the connection
        self._held(q, job(), 11000, 11000, 11000)
        for same in (job(), job(first="less")):
            self.assertEqual(self._asks(q, same), (12288, "measured for this"))
        for other in (job("2"), job(first="large", second="small"), job(first="tall")):
            self.assertEqual(self._asks(q, other), (18640, "estimated"))

    def test_growth_only_raises(self):
        q = broker.Broker(self.home)
        self.addCleanup(q.close)
        self._ran(q, self._graph(), 8500, 9770, 9770, 9798)
        for job in (self._graph(), self._graph(9)):
            self.assertEqual(self._asks(q, job), (18640, "estimated"))
        small = dict(self._graph(9), resources={"ram_mib": 1024})
        self.assertEqual(self._asks(q, small), (11008, "measured for the same weights"))
        old = {k: v for k, v in small.items() if k != "ram_work"}       # a ticket of older code
        self.assertEqual(self._asks(q, old), (11008, "measured for the same weights"))
        # Neither a run that failed nor one whose server did not even hold the weights lowers anything.
        self._held(q, self._graph(1), 12000, 12000, 12000, ok=False)
        self._held(q, self._graph(1), 9500, 9500, 9500)
        self.assertEqual(self._asks(q, self._graph(9))[1], "estimated")

    def test_a_cold_run_of_the_same_files_and_kind_lowers_an_estimate(self):
        q = broker.Broker(self.home)
        self.addCleanup(q.close)
        self._ran(q, self._drawn(), 5000)                       # warm: a part was there already
        self.assertEqual(self._asks(q, self._drawn(9)), (18640, "estimated"))
        self._ran(q, self._drawn(1), 9700)
        self._ran(q, self._drawn(2, side=2048), 9800)
        self.assertEqual(self._asks(q, self._drawn(9)), (11520, "measured for the same weights"))       # 9800 and 15 %
        files, own = self._graph()["weights"], self._drawn()["ram_work"]
        for other in (dict(side=2049), dict(kind="repaint"), dict(shape={"width": [1024], "height": [1024]}), dict(shape={"kind": "edit", "engine": "e"}),
                      dict(ram_weights={**files, "models/lora.safetensors": 9}), dict(ram_weights={}), dict(server="0.51"), dict(ram_work=None),
                      dict(sizes={"pixels": 1024 * 1024, "length": 81}), dict(sizes={"pixels": 1024 * 1024, "scale_by": 4}), dict(sizes={"batch_size": 1}),
                      dict(ram_work={**own, "options": ["weight_dtype=bf16"]})):
            self.assertEqual(self._asks(q, self._drawn(9, **other)), (18640, "estimated"), other)
        floor = dict(self._drawn(9), resources={"ram_mib": 18640, "ram_floor_mib": 13312})
        self.assertEqual(self._asks(q, floor)[0], 13312)
        # What the server kept of other models is no need of this graph: the lower figure counts.
        self._held(q, self._drawn(9), 12000, 12000)
        self.assertEqual(self._asks(q, self._drawn(9)), (11520, "measured for the same weights"))
        self._held(q, self._drawn(8), 10000, 10000)
        self.assertEqual(self._asks(q, self._drawn(8)), (11008, "measured for this"))

    def test_a_repaint_that_loads_a_control_file_reserves_it_before_the_first_reading(self):
        import job_fit

        for total in (15879, 24467):
            self.assertEqual(job_fit._graph_ram_delta({"kind": "repaint", "engine": "zimage"}, "comfy/zimage", total), 19762)
            self.assertEqual(job_fit._graph_ram_delta({"kind": "inpaint", "engine": "zimage"}, "comfy/zimage", total), 19762)
            for step in ({"kind": "img2img", "engine": "zimage"}, {"kind": "repaint", "engine": "klein"}):
                self.assertIsNone(job_fit._graph_ram_delta(step, "comfy/x", total))

    def test_small_weights_do_not_decide_for_the_pictures(self):
        q = broker.Broker(self.home)
        self.addCleanup(q.close)
        files = {"models/a.safetensors": 2000 * 2**20}
        self._ran(q, self._drawn(weights=files), 2500)
        self.assertEqual(self._asks(q, self._drawn(9, weights=files))[1], "estimated")

    def test_one_reading_above_the_reserve_raises_it_at_once(self):
        q = broker.Broker(self.home)
        self.addCleanup(q.close)
        unsized = {"shape": {"kind": "repaint", "engine": "e", "width": [], "height": [], "batch_size": []}, "ram_work": None}
        low = {"resources": {"ram_mib": 13653}}
        self._ran(q, self._drawn(**unsized, **low), 19762)
        for n in (0, 9):
            self.assertEqual(self._asks(q, self._drawn(n, **unsized, **low)), (21760, "measured for the same weights"))
        self.assertEqual(self._asks(q, self._drawn(9, kind="repaint", **low))[0], 21760)        # nobody knows that it is smaller
        card = lambda mib: {"device_capacity": {"total_vram_mib": mib}}  # noqa: E731
        self._ran(q, self._drawn(**unsized, **low, **card(15879), weights={"models/c.safetensors": 5000 * 2**20}), 19762)
        other = self._drawn(**unsized, **low, **card(24467), weights={"models/c.safetensors": 5000 * 2**20})
        self.assertEqual(self._asks(q, other)[0], 21760)                                        # nothing is known of its own card yet
        self._ran(q, other, 12000)
        self.assertEqual(self._asks(q, other)[0], 13653)
        for other in (dict(kind="edit"), dict(kind="repaint", ram_weights={"models/c.safetensors": 9})):
            self.assertEqual(self._asks(q, self._drawn(9, **other, **low)), (13653, "estimated"), other)
        self._ran(q, self._drawn(3, side=2048, **low), 16000)
        self.assertEqual(self._asks(q, self._drawn(9, side=2048, **low))[0], 17664)

    def test_other_or_larger_work_keeps_its_estimate(self):
        q = broker.Broker(self.home)
        self.addCleanup(q.close)
        self._held(q, self._graph(), 12000, 12000, 12000)
        files, own = self._graph()["weights"], self._graph()["ram_work"]
        for other in (dict(weights={**files, "models/a.safetensors": 1}), dict(ram_weights={**files, "models/lora.safetensors": 9}),
                      dict(ram_weights={}), dict(ram_work={**own, "options": ["weight_dtype=bf16"]}), dict(side=1025), dict(server="0.51"),
                      dict(server=None), dict(sizes={"batch_size": 1}), dict(sizes={"pixels": 1024 * 1024, "length": 81}),
                      dict(ram_work=None), dict(shape={"offload": "cpu_vae"})):
            for n in (0, 9):
                self.assertEqual(self._asks(q, self._graph(n, **other)), (18640, "estimated"), (n, other))
        with patch.dict(lease_ram.WORK_VERSION, picture=2):
            for n in (0, 9):
                self.assertEqual(self._asks(q, self._graph(n)), (18640, "estimated"))
            self._held(q, self._graph(), 12000, 12000, 12000)
            self.assertEqual(self._asks(q, self._graph())[1], "measured for this")
        # A lease that names no graph is never its own reading, and without sizes there is none at all.
        script = {k: v for k, v in self._graph(server=None).items() if k != "gpu_config_key"}
        self._held(q, {**script, "ram_work": None, "shape": {"width": 1024, "height": 1024}}, 12000, 12000, 12000)
        for size in (1024, 3840):
            self.assertEqual(self._asks(q, {**script, "ram_work": None, "shape": {"width": size, "height": size}})[1], "estimated")

    def test_what_a_step_holds_and_was_measured_for_stays(self):
        q = broker.Broker(self.home)
        self.addCleanup(q.close)
        self._held(q, self._graph(), 10000, 10000, 10000)
        floor = dict(self._graph(), resources={"ram_mib": 18640, "ram_floor_mib": 13312})
        self.assertEqual(self._asks(q, floor)[0], 13312)
        inside = dict(self._graph(), resources={"ram_own_mib": 11622, "ram_beside_mib": 1500, "ram_step_mib": 21504})
        self.assertEqual(self._asks(q, inside)[0], 11008 + 1500)

    def test_the_other_queue_counts_only_for_a_card_of_the_same_size(self):
        import gpu_cards

        queues = []
        for folder in ("data/artpipe", "data/artpipe/cuda-1"):
            with patch.object(gpu_cards, "folder", return_value=self.home / folder):
                queues.append(broker.Broker(self.home))
            self.addCleanup(queues[-1].close)
        card = lambda mib: {"device_capacity": {"total_vram_mib": mib}}  # noqa: E731
        self._held(queues[1], self._graph(**card(24047)), 12000, 12000, 12000)
        self.assertEqual(self._asks(queues[0], self._graph(**card(24467)))[1], "measured for this")
        self.assertEqual(self._asks(queues[0], self._graph(**card(15879)))[1], "estimated")
        self.assertEqual(self._asks(queues[0], self._graph())[1], "estimated")

    def test_a_graph_names_its_files_sizes_and_server(self):
        small, large = self._png("small.png", (1024, 1024)), self._png("large.png", (3840, 2160))
        graph = {"1": {"class_type": "UNETLoader", "inputs": {"unet_name": "a.safetensors", "weight_dtype": "default"}},
                 "2": {"class_type": "Latent", "inputs": {"width": 832, "height": 480, "length": 81}}}
        files, rows = {"models/unet/a.safetensors": 5}, [{"path": "models/unet/a.safetensors", "bytes": 5}]
        never = lambda: self.fail("every file was known")  # noqa: E731
        find = lambda graph, pinned=never, **options: lease_ram.graph_work(graph, files, pinned, Path, **options)  # noqa: E731
        plain = find(graph)
        self.assertEqual(plain["ram_work"]["sizes"], {"pixels": 832 * 480, "length": 81})
        self.assertNotIn("ram_weights", plain)
        pictures = [find({**graph, "3": {"class_type": "LoadImage", "inputs": {"image": str(p)}}})["ram_work"] for p in (small, large)]
        self.assertEqual([p["sizes"]["pixels"] for p in pictures], [1024 * 1024, 3840 * 2160])
        self.assertEqual([p["pictures"] for p in pictures], [{"3": [1024, 1024]}, {"3": [3840, 2160]}])
        self.assertEqual(pictures[0]["links"], pictures[1]["links"])
        self.assertNotEqual(pictures[0]["links"], plain["ram_work"]["links"])
        for kind, name in (("LoadImage", "gone.png"), ("LoadVideo", "clip.mp4"), ("IPAdapterUnifiedLoader", "PLUS")):
            self.assertNotIn("pixels", find({**graph, "3": {"class_type": kind, "inputs": {"image": name}}})["ram_work"]["sizes"])
        graph["1"]["inputs"]["weight_dtype"] = "fp8_e4m3fn"
        graph["3"] = {"class_type": "LoraLoader", "inputs": {"lora_name": "l.safetensors"}}
        lora = {"path": "models/loras/l.safetensors", "bytes": 2}
        work = find(graph, lambda: ([*rows, lora], []))
        self.assertEqual((work["ram_work"]["options"], work["ram_weights"]), (["weight_dtype=fp8_e4m3fn"], {**files, lora["path"]: 2}))
        self.assertEqual(find(graph, lambda: (rows, [{"file": "l.safetensors"}]))["ram_weights"], {})
        stats = lambda version, *argv: {"system": {"comfyui_version": version, "argv": ["main.py", "--port", "8188", *argv]}}  # noqa: E731
        server = lambda *given: find(graph, lambda: (rows, []), stats=stats(*given))["ram_work"]["server"]  # noqa: E731
        self.assertEqual(server("0.50"), server("0.50", "--cuda-device", "1"))
        self.assertEqual(len({server("0.50"), server("0.51"), server("0.50", "--cache-none"), work["ram_work"]["server"]}), 4)
        keys = {lease_ram.profile({"model": "m", "ram_work": {"server": server(v)}}) for v in ("0.50", "0.51")}
        self.assertEqual(len(keys), 2)

    def test_large_batches_do_not_reuse_readings_from_small_batched_canvases(self):
        q = broker.Broker(self.home)
        self.addCleanup(q.close)
        stats = {"system": {"comfyui_version": "0.50"}}

        def job(small_batch, large_batch):
            graph = {
                "1": {"class_type": "EmptyLatentImage",
                      "inputs": {"width": 1024, "height": 1024, "batch_size": small_batch}},
                "2": {"class_type": "EmptyLatentImage",
                      "inputs": {"width": 4096, "height": 4096, "batch_size": large_batch}},
            }
            base = self._graph(n=large_batch)
            return {**base, **lease_ram.graph_work(graph, base["weights"], None, Path, stats)}

        self._held(q, job(small_batch=8, large_batch=1), 11000, 11000, 11000)
        self.assertEqual(self._asks(q, job(small_batch=1, large_batch=8)), (18640, "estimated"))

    def test_a_reading_is_all_that_the_server_held_above_an_empty_one(self):
        import comfy_server

        def reading(steps, empty, **sampler):
            steps = iter(steps)
            with (patch.object(lease_ram, "tree_mib", side_effect=lambda pid: next(steps)), patch.object(lease_ram.Sampler, "_watch"),
                  patch.object(comfy_server, "server_pid", return_value=7), patch.object(comfy_server, "empty_mib", return_value=empty)):
                seen = lease_ram.Sampler(**sampler)
                seen.follow(7, growth=True)
                seen._sample()
                return seen.finish(), lease_ram.server_reading(seen, self.home, 8188)

        self.assertEqual(reading((2100, 11900, 5000), 2000), (9800, 9900))       # cold
        self.assertEqual(reading((8000, 11900, 5000), 2000), (3900, 9900))       # the same work, warm
        self.assertEqual(reading((8000, 11900, 5000), None), (3900, 11300))      # no note of the start: too high, never too low
        with patch.object(comfy_server, "server_pid", return_value=8):
            self.assertIsNone(lease_ram.server_reading(SimpleNamespace(ambiguous=False, pid=7, top=9000), self.home, 8188))

    def test_a_server_notes_what_it_holds_before_its_first_prompt(self):
        import comfy_memory
        import comfy_server

        (self.home / "output").mkdir()
        (self.home / "output/comfyui.lock").write_text('{"pid": 7, "created": 1.5}')
        with (patch.object(comfy_server, "ROOT", self.home), patch.object(comfy_server, "PORT", 8188),
              patch.object(comfy_server, "_record", return_value={"pid": 7, "created": 1.5}), patch.object(comfy_server, "server_pid", return_value=7),
              patch.object(comfy_memory, "held_mib", return_value=2100), patch.object(comfy_server, "queue", return_value={"running": 0})):
            for history, noted in (({"a": 1}, None), ({}, 2100)):
                with patch.object(comfy_server, "api", return_value=history):
                    comfy_server._note_empty(7)
                self.assertEqual(comfy_server.empty_mib(self.home, 8188, 7), noted)
            (self.home / "output/comfyui.lock").write_text('{"pid": 7, "created": 2.5}')        # another server with the same number
            self.assertIsNone(comfy_server.empty_mib(self.home, 8188, 7))


if __name__ == "__main__":
    unittest.main()
