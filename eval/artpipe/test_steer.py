"""Offline brief, prompt and dependency checks. No server, driver or renderer."""

import json
from pathlib import Path
import subprocess
import tempfile
import threading
import sys
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import artifacts
import comfy_env
import contract
import held
import main
from runs import Run
import steer
import ways

NVIDIA = main.probe.nvidia
import visual


class SteeringTests(unittest.TestCase):
    def test_catalogue_describes_sprite_and_videosprite_deliveries(self):
        blocks = steer.route(None, main.KINDS, main.ROUTE)["blocks"]
        self.assertEqual(blocks["2d pictures"]["sprite"], "still sprite image")
        self.assertEqual(blocks["game sprites"]["videosprite"], "sprite animation clip")

    def test_videosprite_generates_only_the_clip_and_explains_old_picture_options(self):
        job = {"goal": "videosprite", "prompt": "A flag ripples", "seed": 17, "steps": 20}
        self.assertEqual([step["kind"] for step in main.validate(job)["steps"]], ["video"])
        with self.assertRaisesRegex(ValueError, "Generate the opening picture separately"):
            main.validate({**job, "start": "picture", "picture": {"prompt": "A flag"}})

    def test_goal_and_steps_are_mutually_exclusive(self):
        with self.assertRaisesRegex(ValueError, "remove goal and give each array item a kind and id"):
            main.plan({"goal": "image", "steps": [{"id": "asset", "kind": "image", "prompt": "A cube"}]})
        video = main.validate({"goal": "video", "prompt": "A flag ripples", "steps": 20})
        self.assertEqual(video["steps"][1]["steps"], 20)

    def test_reference_error_names_status_command_and_selector(self):
        run = "20261223T233458Z-df664be0"
        with self.assertRaisesRegex(ValueError, f"Use @{run}:video") as failure:
            artifacts.external(f"@RUN:{run}/video/frames.json")
        self.assertEqual(failure.exception.fix_cmd, f"./art status {run} --outputs")
        self.assertEqual(artifacts.external(f"@{run}:video/frames.json"), (run, "video"))

    def test_run_lookup_points_saved_plan_callers_to_doctor(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            for arg in ("take1", "data/artpipe/jobs/take1.json"):
                with self.subTest(arg=arg), self.assertRaisesRegex(
                        ValueError, r"from \./art run.*doctor --job JOB"):
                    Run(root, arg, root)

    def test_route_points_at_short_planning_guides(self):
        for kind in ("image", "cutout", "guidedvideo", "repaint", "segment", "textblock", "music"):
            with self.subTest(kind=kind):
                route = steer.route(kind, main.KINDS, main.ROUTE)
                guide = f"docs/artpipe/kinds/{kind}.md"
                self.assertIn(guide, route["guides"])
                self.assertTrue((ROOT / guide).is_file())

    def test_doctor_uses_runtime_jobs_and_reports_unsaved_names(self):
        scratch = ROOT / "data/artpipe/tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as tmp:
            root, home = Path(tmp) / "checkout", Path(tmp) / "home"
            root.mkdir()
            home.mkdir()
            # The command chooses this machine's card for its process, which here is the one of all tests.
            with mock.patch.multiple(main, ROOT=root, OUT=home / "output/artpipe"), mock.patch.dict(main.os.environ):
                with mock.patch.object(sys, "argv", ["art", "doctor", "--job", "unsaved"]), \
                        mock.patch("builtins.print") as output:
                    self.assertEqual(main.cli(), 1)
                    error = json.loads(output.call_args.args[0])
                self.assertEqual(error["code"], "invalid_request")
                self.assertIn(str(home / "data/artpipe/jobs/unsaved.json"), error["error"])
                self.assertIn("on standard input", error["error"])
                self.assertEqual(error["next"], "./art plan - --save unsaved")
                result = main.plan({"goal": "fx", "seed": 17}, save="take1")
                saved = home / result["job"]
                self.assertTrue(saved.is_file())
                self.assertEqual(main.read_job("take1"), main.read_job(saved))
                legacy = root / "data/artpipe/jobs/older.json"
                legacy.parent.mkdir(parents=True)
                legacy.write_text('{"goal":"fx"}')
                self.assertEqual(main.read_job("older"), {"goal": "fx"})

    def test_shared_save_cannot_hide_a_legacy_job(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, home = Path(tmp) / "checkout", Path(tmp) / "home"
            legacy = root / "data/artpipe/jobs/older.json"
            legacy.parent.mkdir(parents=True)
            legacy.write_text('{"goal":"fx","seed":1}')
            home.mkdir()
            with mock.patch.multiple(main, ROOT=root, OUT=home / "output/artpipe"):
                moved = main.plan({"goal": "fx", "seed": 2}, save="older")
                self.assertEqual(moved["saved_as"], "older-2")
                self.assertEqual(main.read_job("older")["seed"], 1)
                self.assertEqual(main.read_job("older-2")["steps"][0]["seed"], 2)
                main.plan({"goal": "fx", "seed": 2}, save="taken")
                second = main.plan({"goal": "fx", "seed": 3}, save="taken")
                self.assertEqual(second["saved_as"], "taken-2")
                self.assertIn("taken was taken; saved as taken-2", second["save_note"])
                self.assertEqual(main.read_job("taken")["steps"][0]["seed"], 2)
                self.assertEqual(main.read_job("taken-2")["steps"][0]["seed"], 3)
                shared = home / "data/artpipe/jobs/older.json"
                shared.parent.mkdir(parents=True, exist_ok=True)
                shared.write_text('{"goal":"fx","seed":3}')
                with self.assertRaisesRegex(ValueError, "Ambiguous"):
                    main.read_job("older")
                self.assertEqual(main.read_job(shared)["seed"], 3)
                self.assertEqual(main.read_job(legacy)["seed"], 1)

    def test_saved_job_name_and_external_path_hint(self):
        import io

        scratch = ROOT / "data/artpipe/tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as tmp:
            root = Path(tmp)
            with mock.patch.multiple(main, ROOT=root, OUT=root / "output/artpipe"):
                job = main.plan({"goal": "fx", "seed": 17}, save="take1")
                self.assertEqual(main.read_job("take1"), main.read_job(job["job"]))
                with self.assertRaisesRegex(ValueError, "data/artpipe/jobs/unknown.json"):
                    main.read_job("unknown")
                with self.assertRaisesRegex(ValueError, "Write job files under the project root or pass - on stdin"):
                    main.read_job(ROOT / "outside.json")
                with mock.patch.object(sys, "stdin", io.StringIO('{"goal":"fx"}')):
                    self.assertEqual(main.read_job("-"), {"goal": "fx"})

    def test_describe_full_returns_image_schema_when_device_probe_stalls(self):
        import diagnostics

        release = threading.Event()
        self.addCleanup(release.set)
        with (mock.patch.object(diagnostics, "SECONDS", 0.1),
              mock.patch.dict(main.profiles._HOST_SUMMARY_CACHE, clear=True),
              mock.patch.object(main.probe, "nvidia", side_effect=lambda: release.wait()),
              mock.patch.object(sys, "argv", ["art", "describe", "image", "--full"])):
            report = main.main()
        self.assertTrue(report["ok"])
        self.assertIn("image", report["step_fields"])
        self.assertEqual(report["hardware_probe"], "hardware_probe_timeout")

    def test_describe_workflow_template_shows_slots_and_steps(self):
        with mock.patch.object(sys, "argv", ["art", "describe", "sprite-touchup"]):
            report = main.main()
        self.assertTrue(report["ok"])
        tmpl = report["templates"]["sprite-touchup"]
        self.assertEqual(tmpl["template"], "workflows/artpipe/sprite-touchup.json")
        self.assertEqual(tmpl["inputs"], {"back": ["image"], "front": ["image"]})
        self.assertEqual([s["id"] for s in tmpl["steps"]], ["stack", "split", "repack"])
        self.assertIn("./art plan workflows/artpipe/sprite-touchup.json --inputs", tmpl["plan"])
        with mock.patch.object(sys, "argv", ["art", "describe", "sprite-touchup", "--full"]):
            full = main.main()
        self.assertIn("document", full["templates"]["sprite-touchup"])
        with (mock.patch.object(sys, "argv", ["art", "describe", "no-such-template-xyz"]),
              self.assertRaisesRegex(ValueError, "Unknown kind or goal")):
            main.main()

    def test_visual_routes_say_that_the_look_needs_eyes(self):
        for goal in ("image", "sprite", "backdrop", "recolour"):
            route = steer.route(goal, main.KINDS, main.ROUTE)
            self.assertTrue(any("needs eyes" in check for check in route["review"]), goal)
            self.assertNotIn("--vision", " ".join(route["review"]))

    def test_describe_field_types_and_grain_patch_shape(self):
        schemas = contract.describe()
        for kind in ("repair", "inpaint", "outpaint", "edit", "pose"):
            self.assertEqual(steer.describe(kind, schemas[kind])["types"]["added_words"], "bool", kind)
        for kind in ("repair", "inpaint", "outpaint", "img2img", "edit", "video"):
            self.assertEqual(steer.describe(kind, schemas[kind])["types"]["work_pixels"], "int", kind)
        for kind in ("repair", "inpaint", "img2img", "edit"):
            self.assertEqual(steer.describe(kind, schemas[kind])["types"]["check_paste"], "bool|object", kind)
        self.assertEqual(steer.describe("dirsprite", schemas["dirsprite"])["types"]["toon"], "bool")
        self.assertEqual(steer.describe("edit", schemas["edit"])["types"]["keep_source"], "bool")
        self.assertEqual(steer.describe("edit", schemas["edit"])["types"]["distill"], "bool")
        self.assertEqual(steer.describe("multiview", schemas["multiview"])["types"]["views"], "int")
        self.assertEqual(steer.describe("multiview", schemas["multiview"])["types"]["unload_idle"], "bool")
        repaint_help = steer.describe("repaint", schemas["repaint"])["help"]["grain_patches"]
        self.assertIn("width, height", repaint_help.replace(", ", ", ").replace(",", ", ").replace("  ", " "))
        self.assertNotIn("[x, y, size]", repaint_help)
        for kind, sc in schemas.items():
            info = steer.describe(kind, sc)
            types, defs = info.get("types", {}), info.get("defaults", {})
            for key, default in defs.items():
                if key not in types or default is None:
                    continue
                label = types[key]
                if isinstance(default, bool):
                    self.assertIn("bool", label, f"{kind}.{key}")
                elif type(default) is int:
                    self.assertTrue(any(tok in label for tok in ("int", "num", "|", "16")), f"{kind}.{key}: {label}")

    def test_sprite_stops_after_prop_and_cutout_lists_cleanups(self):
        import cutout

        base = {"goal": "sprite", "prompt": "An orange ceramic mug", "engine": "klein",
                "steps": 4, "sampler": "euler", "scheduler": "simple", "size": [1024, 1024], "seed": 17}
        plan = main.plan(base)
        self.assertTrue(plan["ok"], plan)
        self.assertEqual([s["kind"] for s in plan["steps"]], ["prop"])
        self.assertEqual([s["goal"] for s in plan["next_steps"]], ["cutout", "edit"])
        # Legacy nested cutout key is refused clearly so callers inspect the picture first.
        with self.assertRaisesRegex(ValueError, "stops after its prop step"):
            main.plan({**base, "cutout": {"engine": "pixelmatte"}})
        # Chained cutout uses default engine, allows override, and lists cleanups.
        prop = {"id": "p", "kind": "prop", "prompt": "An orange ceramic mug", "engine": "klein",
                "steps": 4, "sampler": "euler", "scheduler": "simple", "size": [1024, 1024], "seed": 17}
        plan_cut = main.plan({"steps": [prop, {"id": "cut", "kind": "cutout", "input": "@p"}]})
        cut_step = next(s for s in plan_cut["steps"] if s["kind"] == "cutout")
        self.assertEqual(cut_step.get("engine", cutout.DEFAULT_ENGINE), cutout.DEFAULT_ENGINE)
        self.assertIn("cleanups", plan_cut)
        self.assertTrue(any("despill=false" in c for c in plan_cut["cleanups"][cut_step["id"]]))
        self.assertTrue(any("clean_haze=false" in c for c in plan_cut["cleanups"][cut_step["id"]]))
        plan_pm = main.plan({"steps": [prop, {"id": "cut", "kind": "cutout", "input": "@p", "engine": "pixelmatte"}]})
        self.assertEqual(next(s for s in plan_pm["steps"] if s["kind"] == "cutout")["engine"], "pixelmatte")
        # cutout:true with restore_drawn:false lists only clean_haze.
        plan_inline = main.plan({"steps": [{"id": "p", "kind": "prop", "prompt": "a mug", "engine": "klein",
                                            "steps": 4, "sampler": "euler", "scheduler": "simple", "size": [1024, 1024],
                                            "cutout": True, "restore_drawn": False, "seed": 17}]})
        self.assertFalse(any("restore_drawn" in c for c in plan_inline["cleanups"]["p"]))
        self.assertTrue(any("clean_haze=false" in c for c in plan_inline["cleanups"]["p"]))

    def test_route_examples_plan_with_input_slots(self):
        for goal in held.offered(list(steer.FLOWS)):
            with self.subTest(goal=goal):
                route = steer.route(goal, main.KINDS, main.ROUTE)
                brief = dict(route["brief"], seed=17)
                if "input" in brief:
                    brief["input"] = "$source"
                steps = main.validate(brief, slots={})["steps"]
                self.assertEqual([s["kind"] for s in steps], route["steps"])
                self.assertEqual({s["seed"] for s in steps}, {17})

    def test_variants_keep_their_own_references_and_prompts(self):
        doc = steer.expand({"goal": "backdrop", "seed": 9, "variants": 2, "prompt": "A plaza"})
        first, second, far, near = doc["steps"]
        self.assertEqual([first["seed"], second["seed"]], [9, 10])
        self.assertEqual([far["input"], near["input"]], ["@" + first["id"], "@" + second["id"]])
        for step in (first, second):
            self.assertEqual(step["prompt"], "A plaza")
            self.assertFalse({"style", "negative", "reference", "references"} & step.keys())
        with self.assertRaisesRegex(ValueError, r"^id must be a string$"):
            steer.expand({"id": 17, "goal": "backdrop", "variants": 2, "prompt": "A plaza"})

    def graph(self, kind, **settings):
        step = {"kind": kind, "seed": 17, "prompt": "The subject", **settings}
        # Return the graph in memory. No files are opened or submitted.
        nodes = visual.visual(step, None, Path, lambda graph: graph).values()
        texts = [n["inputs"]["text"] for n in nodes if n["class_type"] == "CLIPTextEncode"]
        images = [n["inputs"]["image"] for n in nodes if n["class_type"] == "LoadImage"]
        return texts, images

    def test_visual_graph_uses_only_brief_text_and_references(self):
        for kind in contract.DRAW:
            with self.subTest(kind=kind):
                self.assertEqual(self.graph(kind), (["The subject"], []))
        self.assertEqual(self.graph("pose", control="rig.png"), (["The subject", ""], ["rig.png"]))
        for kind in ["prop", "pose"]:
            with self.subTest(kind=kind):
                inputs = {"control": "rig.png", "reference": "subject.png"} if kind == "pose" else {}
                texts, images = self.graph(kind, style="Ink", negative="Glare", **inputs)
                self.assertEqual(texts, ["The subject Ink", "Glare"])
                self.assertEqual(images, list(inputs.values()))
        self.assertEqual(self.graph("portrait", engine="klein", references=["approved.png"]),
                         (["The subject"], ["approved.png"]))

    def test_packages_follow_step_dependencies(self):
        for step, expected in [
            ({"kind": "subtitles"}, []),
            ({"kind": "sfx"}, ["numpy"]),
            ({"kind": "particles"}, ["PIL", "numpy"]),
            ({"kind": "pose", "control": "rig.png"}, ["PIL"]),
            ({"kind": "pose"}, ["PIL", "numpy", "cv2"]),
            ({"kind": "voice"}, ["numpy", "onnxruntime"]),
        ]:
            with self.subTest(step=step):
                self.assertEqual(steer.runtime_packages([step]), expected)

    def test_run_checks_mask_pixels_and_mesh_content_before_execution(self):
        pil = mock.MagicMock()
        image = pil.Image.open.return_value.__enter__.return_value
        image.size = (8, 8)
        image.convert.return_value.getbbox.return_value = None
        with (mock.patch.object(main, "local") as local,
              mock.patch.dict(sys.modules, {"PIL": pil}),
              mock.patch.object(main, "locks", side_effect=AssertionError("unexpected execution"))):
            local.return_value.suffix = ".png"
            with self.assertRaisesRegex(ValueError, "empty mask"):
                main.run({"goal": "inpaint", "input": "panel.png", "mask": "mask.png", "prompt": "Repair"})
            local.return_value.suffix = ".glb"
            with mock.patch("glbcheck.inspect_glb", side_effect=ValueError("bad mesh")) as inspect:
                with self.assertRaisesRegex(ValueError, "bad mesh"):
                    main.run({"goal": "motion", "input": "model.glb"})
                inspect.assert_called_once_with(local.return_value, require_animation=True, check_quality=False)


class DoctorTests(unittest.TestCase):
    steps = [{"kind": "prop", "engine": "sdxl"}]
    card = {"name": "GPU", "type": "cuda", "vram_mib": 8192, "free_mib": 2048}

    def setUp(self):
        # The made-up card must not be compared with what the real installation recorded.
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.home = Path(folder.name)
        self.patch(main, "runtime_home", new=self.home)
        # Nor chosen by the card this machine or an earlier test named in the environment.
        environ = mock.patch.dict(main.os.environ)
        environ.start()
        self.addCleanup(environ.stop)
        main.os.environ.pop("ARTPIPE_GPU_DEVICE", None)
        # Isolate weight and package availability from device and server findings.
        self.patch(comfy_env, "verify", return_value={"ok": True, "drift": {}})
        self.selected = self.patch(main.profiles, "selected", return_value={
            "sdxl": {**main.profiles.load("sdxl"), "budget": {"min_vram_mib": 4096}}
        })
        self.patch(main.profiles, "weight_rows", return_value=[])
        self.patch(main, "locks", return_value=[])
        self.packages = self.patch(main, "missing_packages", return_value=[])
        self.patch(ways, "warnings", return_value=[])       # test_ways covers the other ways; only sdxl is known here
        self.api = self.patch(main, "api")
        self.probe = self.patch(main.probe, "nvidia", return_value=[self.card])
        # Offline discovery falls back to sysfs and Apple Silicon: keep the real host out of these tests.
        self.patch(main.probe, "pci_gpus", return_value=[])
        self.patch(main.probe, "apple_silicon", return_value=[])
        self.patch(main.probe, "test_memory", side_effect=AssertionError("unexpected allocation"))

    def patch(self, obj, attr, **kwargs):
        patch = mock.patch.object(obj, attr, **kwargs)
        self.addCleanup(patch.stop)
        return patch.start()

    def test_offline_server_does_not_hide_device_or_budget(self):
        self.api.side_effect = ConnectionRefusedError()
        self.packages.return_value = ["PIL"]
        report = main.doctor(False, self.steps)
        self.api.assert_called_once_with("/system_stats", timeout=2.0)
        self.assertFalse(report["ok"])
        self.assertEqual(report["server_error"], "ComfyUI offline")
        self.assertTrue(report["start_cmd"].startswith("./art comfy start"))
        self.assertEqual(report["missing_or_changed"], ["PIL"])
        self.assertIn("ComfyUI offline", report["not_ok"])
        self.assertTrue(any(r.startswith("files or tools missing") for r in report["not_ok"]))
        self.assertEqual(report["devices"], ["GPU"])
        self.assertEqual(report["vram_mib"], [8192])
        self.assertIn("2048 MiB free VRAM", report["warnings"][0])

    def test_missing_comfy_does_not_advise_start_or_restart(self):
        self.api.side_effect = ConnectionRefusedError()
        missing = {
            "ok": False,
            "error": "ComfyUI is not installed here. Install it with ./art setup --tools --stage comfy.",
            "fix_cmd": "./art setup --tools --stage comfy",
            "next": "./art setup --tools --stage comfy",
            "drift": {"inspection": "Missing Git installation: comfyui"},
        }
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(main, "runtime_home", Path(tmp)), \
                mock.patch("comfy_env.verify", return_value=missing):
            report = main.doctor(False, self.steps)
        self.assertFalse(report["ok"])
        self.assertNotIn("start_cmd", report)
        self.assertNotIn("server_error", report)
        self.assertNotIn("model_paths_restart", report)
        self.assertNotIn("ComfyUI offline", report["not_ok"])
        self.assertIn("comfyui", report["missing_or_changed"])
        self.assertEqual(report["comfy_env"]["fix_cmd"], "./art setup --tools --stage comfy")

    def test_missing_comfy_suppresses_restart_notice_when_other_server_answers(self):
        self.api.side_effect = lambda path, timeout=2.0: {
            "/system_stats": {"system": {"comfyui_version": "0.50.0"}, "devices": []},
            "/object_info": {"CheckpointLoaderSimple": {}, "CLIPTextEncode": {}, "EmptyLatentImage": {}, "KSampler": {}, "VAEDecode": {}, "SaveImage": {}},
            "/queue": {"queue_running": [], "queue_pending": []},
        }[path]
        missing = {
            "ok": False,
            "error": "ComfyUI is not installed here. Install it with ./art setup --tools --stage comfy.",
            "fix_cmd": "./art setup --tools --stage comfy",
            "next": "./art setup --tools --stage comfy",
            "drift": {"inspection": "Missing Git installation: comfyui"},
        }
        notice = {"folders": ["models/vae"], "stop_cmd": "./art comfy stop", "start_cmd": "./art comfy start"}
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(main, "runtime_home", Path(tmp)), \
                mock.patch("comfy_env.verify", return_value=missing), \
                mock.patch("installation.Plan.restart_notice", return_value=notice):
            report = main.doctor(False, self.steps)
        self.assertFalse(report["ok"])
        self.assertNotIn("model_paths_restart", report)
        self.assertIn("comfyui", report["missing_or_changed"])

    def test_slow_server_returns_partial_facts(self):
        import diagnostics

        release = threading.Event()
        self.addCleanup(release.set)
        self.api.side_effect = lambda *args, **kwargs: release.wait()
        self.probe.return_value = []
        with mock.patch.object(diagnostics, "SECONDS", 0.1):
            report = main.doctor(False, self.steps)
        self.assertEqual(report["server_probe"], "comfyui_busy")
        self.assertEqual(report["devices"], [])
        self.assertIn("VRAM unavailable", report["warnings"][0])

    def test_busy_comfyui_is_no_failure_of_doctor(self):
        import diagnostics

        release = threading.Event()
        self.addCleanup(release.set)
        self.api.side_effect = lambda *args, **kwargs: release.wait()
        with mock.patch.object(diagnostics, "SECONDS", 0.1):
            report = main.doctor(False, self.steps)
        self.assertTrue(report["ok"])
        self.assertEqual(report["server_probe"], "comfyui_busy")
        self.assertEqual(report["server"], "busy")
        self.assertNotIn("server_error", report)
        self.assertTrue(any("busy" in w for w in report["warnings"]))
        self.assertTrue(all(row["verdict"] == "now" and "waits in the queue" in row["reason"]
                            for row in report["runnability"]))

    def test_busy_server_under_load_stays_ok_and_low_free_vram_waits_in_queue(self):
        import diagnostics

        release = threading.Event()
        self.addCleanup(release.set)
        self.api.side_effect = lambda *args, **kwargs: release.wait()
        self.probe.return_value = [{"id": "cuda:0", "name": "GPU", "type": "cuda", "vram_mib": 16384, "free_mib": 1000}]
        with (mock.patch.object(diagnostics, "SECONDS", 0.1),
              mock.patch.object(comfy_env, "verify", side_effect=lambda *a, **kw: release.wait())):
            report = main.doctor(False, self.steps)
        self.assertTrue(report["ok"])
        self.assertEqual(report["server"], "busy")
        self.assertNotIn("not_ok", report)
        self.assertEqual(report["runnability"][0]["verdict"], "now")
        self.assertEqual(report["runnability"][0]["reason"], "waits in the queue")

    def test_a_job_with_a_fault_does_not_wait_in_the_queue(self):
        import job_fit

        rows = [{"vram_mib": 9000, "verdict": v, "reason": ""} for v in ("now", "never", "here")] + [
            {"vram_mib": 0, "verdict": "now", "reason": "CPU step"}]
        job_fit.mark_busy(rows, "ComfyUI lacks nodes")
        self.assertEqual([row["verdict"] for row in rows], ["here", "never", "here", "now"])
        self.assertEqual(rows[0]["reason"], "ComfyUI lacks nodes")

    def test_online_devices_preferred_and_empty_list_falls_back(self):
        devices = [{"name": "Online", "type": "cuda", "vram_total": 16 * 2**30, "vram_free": 8 * 2**30}]
        responses = {
            "/system_stats": {"system": {"comfyui_version": "test"}, "devices": devices},
            "/object_info": dict.fromkeys(steer.NODES["sdxl"].split()),
            "/queue": {"queue_running": [], "queue_pending": []},
        }
        responses["/object_info"]["CheckpointLoaderSimple"] = {
            "input":{"required":{"ckpt_name":[["sd_xl_base_1.0.safetensors"]]}}}
        self.api.side_effect = lambda path, **kwargs: responses[path]
        report = main.doctor(False, self.steps)
        self.assertTrue(report["ok"])
        self.assertEqual(report["devices"], ["Online"])
        self.assertEqual(report["vram_mib"], [16384])
        self.assertEqual(report["warnings"], [])
        # nvidia-smi may only fill compute capability and driver onto the live rows.
        self.probe.reset_mock()
        devices.clear()
        report = main.doctor(False, self.steps)
        self.assertTrue(report["ok"])  # Budget warnings are advisory.
        self.assertEqual(report["devices"], ["GPU"])
        self.probe.assert_called_once_with()

    def test_golden_recorded_on_another_host_is_a_warning(self):
        self.api.side_effect = ConnectionRefusedError()
        golden = self.home / "data/artpipe/comfy/golden.json"
        golden.parent.mkdir(parents=True)
        golden.write_text('{"host_fingerprint": "another-host", "families": {}}')
        self.probe.return_value = [self.CARD]
        report = main.doctor(False, self.steps)
        self.assertEqual([row["recorded_host_fingerprint"] for row in report["stale_host"]], ["another-host"])
        self.assertTrue(any("golden.json was recorded on host another-host" in text for text in report["warnings"]))
        golden.write_text(json.dumps({"host_fingerprint": report["host_fingerprint"], "families": {}}))
        self.assertNotIn("stale_host", main.doctor(False, self.steps))

    CARD = {**card, "compute_capability": "12.0", "driver": "610.1"}

    def recorded(self, driver="610.1", facts=True):
        """Write a golden.json that this same card recorded with a driver, with or without the facts behind the id."""
        import comfy_canary
        import host_info

        inventory = host_info.inventory(self.home)
        made = host_info.host_facts(inventory, device={**self.CARD, "driver": driver})
        comfy_canary.save(self.home, {"host_fingerprint": host_info.facts_id(made), "families": {},
                                      **({"host_facts": made} if facts else {})})
        return host_info.facts_id(made)

    def server(self):
        live = {"name": "cuda:0 GPU : cudaMallocAsync", "type": "cuda", "vram_total": 8 * 2**30, "vram_free": 6 * 2**30}
        answers = {"/system_stats": {"system": {"comfyui_version": "test"}, "devices": [live]}, "/object_info": {},
                   "/queue": {"queue_running": [], "queue_pending": []}}
        self.api.side_effect = lambda path, **kwargs: answers[path]

    def nvidia_smi(self, answer):
        """The real `probe.nvidia` over a made-up nvidia-smi."""
        self.probe.side_effect = NVIDIA
        self.patch(main.probe.shutil, "which", return_value="nvidia-smi")
        self.patch(main.probe.subprocess, "check_output", side_effect=answer)

    def check_unidentified(self, reason):
        self.recorded()
        self.server()
        report = main.doctor(False, self.steps)
        self.assertNotIn("stale_host", report)
        self.assertIsNone(report["host_fingerprint"])
        self.assertIn(reason, report["host_unidentified"])
        said = [text for text in report["warnings"] if "golden.json" in text]
        self.assertEqual(len(said), 1)
        self.assertIn("could not be identified this time", said[0])
        self.assertIn(reason, said[0])
        self.assertNotIn("recorded on host", said[0])
        self.assertNotIn("--record", str(report.get("fix_cmd")))

    def test_failing_nvidia_smi_does_not_make_this_another_host(self):
        self.nvidia_smi(subprocess.CalledProcessError(9, "nvidia-smi"))
        self.check_unidentified("nvidia-smi failed with exit code 9")

    def test_nvidia_smi_that_times_out_does_not_make_this_another_host(self):
        self.nvidia_smi(subprocess.TimeoutExpired("nvidia-smi", 8))
        self.check_unidentified("nvidia-smi did not answer in time")

    def test_hardware_check_out_of_time_does_not_make_this_another_host(self):
        self.probe.side_effect = TimeoutError("Diagnostic probe timed out")
        self.check_unidentified("ran out of time before nvidia-smi answered")

    def test_offline_with_failing_nvidia_smi_is_not_another_host_either(self):
        self.recorded()
        self.api.side_effect = ConnectionRefusedError()
        self.nvidia_smi(subprocess.CalledProcessError(9, "nvidia-smi"))
        report = main.doctor(False, self.steps)
        self.assertNotIn("stale_host", report)
        self.assertIn("nvidia-smi failed", report["host_unidentified"])

    def test_same_host_is_the_same_with_and_without_the_server(self):
        expected = self.recorded()
        self.probe.return_value = [self.CARD]
        for start in (self.server, lambda: setattr(self.api, "side_effect", ConnectionRefusedError())):
            start()
            report = main.doctor(False, self.steps)
            self.assertEqual(report["host_fingerprint"], expected)
            self.assertFalse({"stale_host", "host_unidentified"} & report.keys())

    def test_driver_update_is_named_when_the_recorded_facts_allow_it(self):
        self.server()
        self.probe.return_value = [self.CARD]
        for facts in (True, False):
            old = self.recorded(driver="600.5", facts=facts)
            report = main.doctor(False, self.steps)
            said = next(text for text in report["warnings"] if "golden.json" in text)
            self.assertIn("--record", said)
            self.assertEqual("graphics driver 600.5" in said and "now has 610.1" in said, facts)
            self.assertEqual(f"recorded on host {old}" in said, not facts)
        # Another card with another driver is another host, not a driver update.
        self.recorded(driver="600.5")
        self.probe.return_value = [{**self.CARD, "compute_capability": "8.9"}]
        self.assertNotIn("driver", main.doctor(False, self.steps)["stale_host"][0])

    def test_id_recorded_without_driver_is_not_compared(self):
        self.recorded()
        import comfy_canary
        import host_info
        bare = host_info.host_facts(host_info.inventory(self.home), device=self.card)
        comfy_canary.save(self.home, {"host_fingerprint": host_info.facts_id(bare), "families": {}})
        self.server()
        self.probe.return_value = [self.CARD]
        report = main.doctor(False, self.steps)
        self.assertNotIn("stale_host", report)
        self.assertTrue(any("recorded while its host could not be identified" in text for text in report["warnings"]))

    def test_cpu_job_does_not_require_server(self):
        self.selected.return_value = {}
        report = main.doctor(False, [{"kind": "subtitles"}])
        self.assertTrue(report["ok"])
        self.assertNotIn("server_error", report)
        self.api.assert_not_called()
        self.probe.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
