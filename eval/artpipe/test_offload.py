"""Offline placement, capacity, loader and recovery checks. Never submit a prompt."""

from copy import deepcopy
import contextlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import capacity
import host_info
import main
import model_profiles as profiles
import paths
import placement
import probe
import render_lock
import runs
import sound
import spatial
import steer
import visual
from picture_choice import SETTINGS


def step(**settings):
    return main.validate({"goal": "prop", "prompt": "A cup", **settings})["steps"][0]


class Options(unittest.TestCase):
    def test_neutral_and_unsupported_controls(self):
        self.assertEqual(step(), {"kind":"prop", "seed":42, "id":"asset", "prompt":"A cup", "engine":"klein"})
        self.assertEqual(step(variant="klein", offload="encoder_cpu")["engine"], "klein")
        self.assertEqual(main.validate({"goal":"voice", "device":"cpu", "text":"Hello"})["steps"][0]["device"], "cpu")
        for bad in ({"offload":None}, {"offload":False}, {"offload":"gpu"},
                    {"offload":{"method":"blocks", "count":12}}, {"offload":{"method":"encoder_cpu","count":0}},
                    {"offload":{"method":"server","flags":["--listen"]}}, {"offload":"server"},
                    {"offload":{"method":"server", "flags":["--reserve-vram=nan"]}},
                    {"offload":{"method":"novram", "flags":["--enable-dynamic-vram"]}},
                    {"offload":"encoder_cpu", "model":"sdxl"}, {"model":"anime", "variant":"klein"},
                    {"variant":"../test"}, {"model":"mesh"}, {"weight_dtype":"q4"},
                    {"goal":"voice","offload":"cpu","text":"Hi"}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                main.validate({"goal":"prop", "prompt":"A cup", **bad})

    def test_cost_schema(self):
        row = {"method":"default", "vram_mib":100, "ram_mib":None, "slowdown":1, "estimated":False,
               "hardware":"GPU", "workload":{"batch":1}, "source":"test"}
        profile = profiles.load("klein")
        placement.validate_costs(dict(profile, costs=[row]))
        for change in ({"vram_mib":True}, {"ram_mib":-2}, {"disk_mib":-1}, {"seconds":float("inf")},
                       {"slowdown":0}, {"slowdown":float("nan")}, {"method":"blocks"}, {"source":""},
                       {"workload":"test"}, {"estimated":1}, {"unrecognized":None}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                placement.validate_costs(dict(profile, costs=[dict(row, **change)]))

    def test_register_pin_discovery_and_reset(self):
        tmp = ROOT / "data/artpipe/tmp"
        tmp.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=tmp) as folder:
            root = Path(folder)
            store = root / "profiles"
            store.mkdir()
            weights = root / "comfyui/models/diffusion_models"
            weights.mkdir(parents=True)
            (weights / "a.gguf").write_bytes(b"sample")
            (weights / "b.safetensors").write_bytes(b"other")
            with mock.patch.multiple(profiles, ROOT=root, STORE=store, runtime_home=root):
                row = {"method":"encoder_cpu","vram_mib":15,"ram_mib":10,"hardware":"test",
                       "estimated":True,"source":"test","workload":{"batch":1}}
                profiles.register("test", "klein", {"files":{"denoiser":"a.gguf"},
                                  "precision":{"denoiser":"q4_0"}, "license":"test", "costs":[row]})
                profile = profiles.load("test")
                self.assertEqual(profile["variant_of"], "klein")
                self.assertEqual(profile["pins"]["denoiser"]["bytes"], 6)
                self.assertEqual(profile["costs"], [row])
                self.assertIn("a.gguf", profiles.catalog("klein", True)["unclassified"]["diffusion_models"])
                self.assertNotIn("a.gguf", profiles.catalog("mesh", True)["unclassified"]["diffusion_models"])
                chosen = step(model="klein", variant="test", offload="encoder_cpu")
                original = deepcopy(chosen)
                job,_ = profiles.derive({"steps":[chosen]}, "klein")
                self.assertNotIn("variant", job["steps"][0])
                self.assertEqual(chosen, original)
                profiles.register("other", "test", {"files":{"denoiser":"b.safetensors"}})
                changed = profiles.load("other")
                self.assertNotIn("costs", changed)
                self.assertNotIn("denoiser", changed["precision"])
                for family, slot, path in (("mesh","denoiser","a.gguf"), ("sdxl","checkpoint","a.gguf"),
                                           ("klein","vae","a.gguf"), ("sfx","encoder","a.gguf"),
                                           ("klein","denoiser","../a.gguf"), ("klein","denoiser","/a.gguf")):
                    with self.assertRaises(ValueError):
                        profiles._file(slot, path, family)
                del profile["pins"]["denoiser"]
                with self.assertRaisesRegex(ValueError, "Missing pin"):
                    profiles._validate(profile)


class LoaderTests(unittest.TestCase):
    def test_graphs(self):
        def image(**options):
            graph = visual.visual(step(**options), None, Path, lambda g:g)
            return {n["class_type"]:n["inputs"] for n in graph.values()}
        self.assertNotIn("device", image()["CLIPLoader"])
        for variant in ("anime", "klein", "klein-bf16", "klein-nvfp4", "klein-fp4-encoder"):
            graph = image(variant=variant, offload="encoder_cpu")
            self.assertEqual(graph["CLIPLoader"]["device"], "cpu")
            self.assertEqual(graph["UNETLoader"]["weight_dtype"], "default")
        graph = image(weight_dtype="fp8_e4m3fn")
        self.assertEqual(graph["UNETLoader"]["weight_dtype"], "fp8_e4m3fn")
        for kind in ("sfx", "music"):
            node = sound._graph({"kind":kind, "engine":"stable_audio", "prompt":"Tick", "offload":"encoder_cpu"}, 2)["2"]
            self.assertEqual(node["inputs"]["device"], "cpu")
            self.assertEqual(node["inputs"]["type"], "stable_audio")
        with mock.patch("PIL.Image.open") as source:
            source.return_value.__enter__.return_value.convert.return_value.getchannel.return_value.getextrema.return_value = (0, 255)
            graph = spatial.trellis({"kind":"mesh", "variant":"mesh-bf16", "offload":"lowvram"}, "sample")
        unet, = [n["inputs"] for n in graph.values() if n["class_type"] == "UNETLoader"]
        self.assertEqual(unet, {"unet_name":"trellis_2_bf16.safetensors", "weight_dtype":"default"})

    def test_mixed_loaders_and_dependencies(self):
        q4 = step(model="klein", variant="klein-q4", offload="encoder_cpu")
        encoder = step(variant="klein-q4-encoder")
        with self.assertRaises(ValueError):
            step(variant="klein-q4-encoder", offload="encoder_cpu")
        with self.assertRaises(ValueError):
            step(variant="klein-q8", weight_dtype="fp8_e5m2")
        graph = visual.visual(q4, None, Path, lambda g:g)
        self.assertEqual(graph["1"]["class_type"], "UnetLoaderGGUF")
        self.assertEqual(set(graph["1"]["inputs"]), {"unet_name"})
        self.assertEqual(graph["2"]["inputs"]["device"], "cpu")
        req = steer.dependencies([q4], main.locks())
        self.assertNotIn("UNETLoader", req["nodes"])
        self.assertIn("gguf", req["server_packages"])
        self.assertIn("CLIPLoader", req["nodes"])
        req = steer.dependencies([q4, encoder], main.locks())
        self.assertTrue({"CLIPLoaderGGUF", "UnetLoaderGGUF", "CLIPLoader", "UNETLoader"} <= req["nodes"])
        self.assertEqual(len(req["files"]), 5)

    def test_server_requirements_and_combined_conflicts(self):
        requested = step(offload={"method":"lowvram","flags":["--reserve-vram=3","--async-offload","2"]})
        flags = placement.requirements([requested])
        self.assertEqual(flags["--reserve-vram"], [3])
        self.assertTrue(placement.server_errors(flags, {"system":{}}))
        argv = ["main.py","--reserve-vram","3.0","--lowvram","--async-offload"]
        self.assertTrue(placement.server_errors(flags, {"system":{"argv":argv}}))
        argv.append("--disable-dynamic-vram")
        self.assertFalse(placement.server_errors(flags, {"system":{"argv":argv}}))
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            main.validate({"steps":[requested, step(id="next", offload="novram")]})

    def test_doctor_loader_and_flags(self):
        responses = {"/system_stats":{"system":{"comfyui_version":"test","argv":["main.py"]}},
                     "/object_info":{"CLIPLoader":{"input":{"optional":{"device":[["default"]]}}}},
                     "/queue":{"queue_running":[],"queue_pending":[]}}
        with mock.patch.object(main, "api", side_effect=lambda path, **kwargs: responses[path]), mock.patch.object(main.probe, "nvidia", return_value=[]):
            info = main.doctor(False, [step(variant="klein-q4", offload="encoder_cpu"), step(id="b",offload="lowvram")])
        self.assertFalse(info["ok"])
        self.assertIn("--lowvram", info["server_flags"])
        self.assertTrue(info["flag_errors"])
        self.assertIn("UnetLoaderGGUF", info["missing_nodes"])
        self.assertIn("CLIPLoader.device does not offer cpu", info["input_errors"])


class CostTests(unittest.TestCase):
    def test_footprint_and_two_placements(self):
        usual = {**SETTINGS, "steps": 4}      # the count the cost figures are for
        steps = [step(model="klein",**usual), step(id="other",model="klein",offload="encoder_cpu",cutout=True,**usual)]
        result = main.plan({"steps":steps}, brief=True)
        resident, cpu, matte = result["costs"]
        self.assertEqual([r["model"] for r in result["costs"]], ["klein","klein","cutout"])
        self.assertEqual(resident["weights_mib"], 9574)
        self.assertEqual(matte["id"], cpu["id"])
        self.assertGreater(resident["vram_mib"], cpu["vram_mib"])
        self.assertEqual(resident["weights_mib"], cpu["weights_mib"])
        self.assertGreater(result["estimated_seconds"], 0)
        timed = main.plan({"steps":[step(model="klein",**usual),step(id="sfx",goal="sfx",offload="novram")]},brief=True)
        self.assertGreater(timed["estimated_seconds"], sum(row["seconds"] for row in timed["costs"]))
        choices = profiles.variants(main.locks(), ("mesh",))
        self.assertIn("mesh-bf16", choices)
        self.assertGreater(choices["mesh-bf16"]["weights_mib"], choices["mesh"]["weights_mib"])
        self.assertTrue(all(r["estimated"] for r in choices.values()))
        json.dumps(result,allow_nan=False)

    def test_cost_scope_placement_and_disk(self):
        req = [step(model="klein",offload="cpu"), step(model="klein",offload="encoder_cpu",width=512),
               step(model="klein",offload="encoder_cpu"), step(model="klein")]
        model = profiles.load("klein")
        model["budget"] = {"min_vram_mib":15000,"min_ram_mib":5,"min_disk_mib":8}
        estimates = capacity.selections(req,main.locks(),{"klein":model})
        (_,cpu), (unknown,custom), (_,partial), (_,legacy) = estimates
        self.assertEqual(cpu["min_vram_mib"],0)
        self.assertEqual(custom, {"min_disk_mib":8})
        self.assertIsNone(unknown["vram_mib"])
        self.assertLess(partial["min_vram_mib"],legacy["min_vram_mib"])
        self.assertEqual(legacy,model["budget"])
        self.assertEqual(host_info.budget({},{"min_vram_mib":0}),[])
        batch, = capacity.selections([dict(req[2],batch_size=2)],main.locks())
        self.assertIsNone(batch[0]["vram_mib"])

    def test_typed_cost_and_changed_file(self):
        profile = profiles.load("klein-bf16")
        args = {"method":"server","flags":["--reserve-vram=2"]}
        profile["costs"] = [{**args, "vram_mib":512,"ram_mib":4096,"slowdown":2,"estimated":False,
                            "source":"test","hardware":"test","workload":{"batch":1}}]
        job = step(variant="klein-bf16",offload={"method":"server","flags":["--reserve-vram","2.0"]})
        chosen = {"klein-bf16":profile}
        locks = main.locks()
        row, = capacity.selections([job],locks,chosen)
        self.assertEqual(row[0]["slowdown"],2)
        self.assertEqual(row[1]["min_ram_mib"],4096)
        with mock.patch.object(Path, "is_file", return_value=True), mock.patch.object(Path,"stat") as stat:
            stat.return_value.st_size = 1
            info = profiles.facts("klein-bf16",profile,locks)
        self.assertTrue(info["stale"])
        self.assertFalse(info["installed"])
        self.assertEqual(info["costs"],[])

    def test_spill_is_advisory_and_pools_are_independent(self):
        card = {"name":"GPU","type":"cuda","vram_mib":8,"free_mib":1}
        host = {"devices":[card,dict(card)],"ram_mib":24,"ram_available_mib":2}
        def assess(peak):
            return capacity.assess(host,[({"id":"a","model":"test","method":"default"},
                                         {"min_vram_mib":peak,"min_ram_mib":12})])
        warnings = assess(32)
        self.assertIn("spill",warnings[0])
        self.assertIn("available system RAM",warnings[1])
        self.assertIn("below 1000 MiB",assess(1000)[0])
        self.assertIn("12 MiB",assess(1000)[1])
        host.update(devices=[dict(card,shared_memory=True)])
        warnings = assess(25)
        self.assertTrue(any("shared memory" in w for w in warnings))
        host["ram_mib"] = None
        self.assertTrue(any("RAM unavailable" in w for w in assess(40)))
        host["devices"] = []
        self.assertIn("VRAM unavailable",assess(40)[0])

    def test_doctor_shortfalls_do_not_refuse_a_job(self):
        self.enterContext(mock.patch.object(main.probe, "nvidia", return_value=[{"name": "GPU", "type": "cuda", "vram_mib": 16384}]))
        selected = step(model="klein")
        nodes = {k:{} for k in steer.NODES["klein"].split()}
        for name, fields in placement.loaders(profiles.load("klein"),selected).values():
            nodes[name] = {"input":{"required":{k:[[v]] for k,v in fields.items()}}}
        system = {"comfyui_version":"test","ram_total":64*2**30,"ram_free":0}
        responses = {"/system_stats":{"system":system,
                       "devices":[{"name":"small","type":"cuda","vram_total":2**20,"vram_free":0}]},
                     "/object_info":nodes, "/queue":{"queue_running":[],"queue_pending":[]}}
        req = steer.dependencies([selected],main.locks())
        req["files"] = []
        with (mock.patch.object(steer,"dependencies",return_value=req),
              mock.patch("comfy_env.verify", return_value={"ok": True}) as verify,
              mock.patch.object(main,"api",side_effect=lambda path, **kwargs: responses[path])):
            report = main.doctor(False,[selected])
            verify.assert_called_once_with(main.runtime_home, read_only=True)
            system["ram_total"] = 2**20
            impossible = main.doctor(False,[selected])
        self.assertTrue(report["ok"], report.get("not_ok"))
        self.assertFalse(impossible["ok"])      # less memory installed than the step needs is no shortfall of the moment
        self.assertIn("cannot run here. RAM need exceeds installed RAM", impossible["not_ok"][0])
        self.assertGreaterEqual(len(report["warnings"]),2)
        self.assertEqual(report["costs"][0]["seconds"], 6.5)
        self.assertGreater(report["estimated_seconds"], 6.5)

    def test_pcie_and_ram_inventory(self):
        info = host_info.inventory(ROOT, {"system":{"ram_total":64*2**30,"ram_free":16*2**30}})
        self.assertEqual((info["ram_mib"],info["ram_available_mib"]), (65536,16384))
        devices = [{"name":"cuda:0 NVIDIA GPU : driver"}]
        with mock.patch.object(probe.shutil,"which",return_value="cli"), mock.patch.object(
                probe.subprocess,"check_output",return_value="NVIDIA GPU, 5, 8, 5, 16\n"):
            probe.pcie(devices)
        self.assertEqual(devices[0]["pcie"], {"gen":5,"lanes":8,"max_gen":5,"max_lanes":16})


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mock.patch.object(main.probe, "nvidia", return_value=[{"name": "GPU", "type": "cuda", "vram_mib": 16384}]))
        tmp = ROOT / "data/artpipe/tmp"
        tmp.mkdir(parents=True, exist_ok=True)
        folder = tempfile.TemporaryDirectory(dir=tmp)
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.dest = self.root / "output/artpipe/take/asset"
        self.dest.mkdir(parents=True)
        self.job = step(model="klein",offload="encoder_cpu")
        self.report = {"id":"asset","state":"failed","graphs":[]}
        self.state = {"id":"take", "manifest":"output/artpipe/take/manifest.json", "job":{"steps":[self.job]},
                      "state":"failed", "steps":[self.report]}
        self.calls = []
        self.locked = False
        self.entries = 0
        self.enterContext(mock.patch("installation.Plan.require"))
        self.enterContext(mock.patch.object(main.comfy_graphs, "preflight", return_value={"ok": True}))

    def test_explicit_offload_reports_how_to_start_comfyui(self):
        with (mock.patch("ways.require_card"),
              mock.patch.object(main, "api", side_effect=ConnectionRefusedError())):
            result = main.run({"steps": [self.job]})
        self.assertFalse(result["ok"])
        self.assertIn("ComfyUI is not running", result["error"])
        self.assertEqual(result["fix_cmd"], "./art comfy start")

    def checkpoint(self):
        main.write(self.dest.parent/"manifest.json",self.state)

    @contextlib.contextmanager
    def lease(self, job, priority, free, queued):
        self.assertFalse(self.locked)
        self.entries += 1
        with render_lock.render_lock(self.root / "render.lock"):
            self.locked = True
            try:
                yield {"usage": {}}, lambda usage: None, mock.Mock(is_set=lambda: False), {}
            finally:
                self.locked = False

    def submit(self, timeout, ready=False):
        entry = {}
        self.report["graphs"].append(entry)
        clock = mock.Mock()
        clock.monotonic.side_effect = [0, 2, 3601] if timeout is None else [0, 2, 2, 2]
        def checked(path, body=None, **kwargs):
            if path == "/system_stats":
                return {}
            self.assertTrue(self.locked)
            self.calls.append(path)
            if path == "/prompt":
                return {"prompt_id": "my-id"}
            self.assertEqual(path, "/history/my-id")
            self.assertEqual(runs.Run(self.root, "take", home=self.root).current["graphs"][0]["prompt_id"], "my-id")
            if len(self.calls) == 2 and not ready:
                return {}
            return {"my-id": {"status": {"status_str": "success"}}}

        with (mock.patch.object(main.broker_runner, "gpu", self.lease),
              mock.patch.object(main.broker_runner, "estimate", return_value={}),
              mock.patch.object(main, "render_lock", contextlib.nullcontext),
              mock.patch.object(main, "api", checked), mock.patch.object(main, "event"),
              mock.patch.object(main, "time", clock)):
            with mock.patch.object(main, "GONE_LOOK", float("inf")):          # the clock here has only the ticks of the wait itself
                main.submit({}, entry, self.dest, self.checkpoint, timeout, self.job, self.state["manifest"], 0)
        return entry

    def test_a_result_that_is_there_when_the_time_is_up_is_taken(self):
        entry = self.submit(1, ready=True)
        self.assertNotIn("waiting", entry)
        self.assertEqual(self.calls, ["/prompt", "/history/my-id"])

    def test_timeout_retains_id_and_blocks_live_recovery(self):
        with self.assertRaises(TimeoutError):
            self.submit(1)
        self.assertEqual(self.entries, 1)
        self.assertFalse(self.locked)
        self.assertEqual(self.calls, ["/prompt", "/history/my-id"])
        run = runs.Run(self.root, "take", home=self.root)
        self.assertEqual(run.current["graphs"][0]["prompt_id"], "my-id")
        for status in ("pending", "running", "unknown", "success"):
            with self.subTest(status=status), mock.patch("comfy_server.prompt_state", return_value=(status, {})):
                with self.assertRaises(ValueError):
                    run.remaining()
        with mock.patch("comfy_server.prompt_state", return_value=("error", {})):
            self.assertEqual(run.remaining()["steps"], [self.job])

    def test_release_after_polling(self):
        entry = self.submit(None)
        self.assertFalse(self.locked)
        self.assertEqual(self.entries, 1)
        self.assertEqual(entry["seconds"], 3601)
        self.assertNotIn("waiting", entry)

    def test_default_needs_no_placement_probe(self):
        with (mock.patch.object(main, "api", side_effect=AssertionError("unexpected placement probe")),
              mock.patch.object(main.secrets, "token_hex", side_effect=StopIteration("run ID"))):
            with self.assertRaisesRegex(StopIteration, "run ID"):
                main.run({"steps": [step()]})

    def test_flag_conflict_before_submission(self):
        with (mock.patch.object(main, "api", return_value={"system":{"argv":["main.py"]}}) as api,
              mock.patch.object(main, "hardware_info", return_value={"devices": [{"type": "cuda"}]})):
            with self.assertRaisesRegex(ValueError, "--cpu-vae"):
                main.run({"steps":[step(offload="cpu_vae")]})
        api.assert_called_once_with("/system_stats")

    def test_missing_loader_input_before_submission(self):
        with (mock.patch.object(main, "api", side_effect=[{"system":{}},{"CLIPLoader":{"input":{}}}]) as api,
              mock.patch.object(main, "hardware_info", return_value={"devices": [{"type": "cuda"}]})):
            with self.assertRaisesRegex(ValueError, "CLIPLoader has no input device"):
                main.run({"steps":[step(offload="encoder_cpu")]})
        self.assertEqual(api.call_args_list,[mock.call("/system_stats"),mock.call("/object_info")])
