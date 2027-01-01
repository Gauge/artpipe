"""Offline model selection, repair hints and failure-safe transfers with tiny generated pins."""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import installation as install
from picture_choice import KLEIN, SDXL  # noqa: E402
import held
import main
import model_records
import model_registry
import paths
import registry
import setup_runtime
import setup_windows
import workbench_jobs

Registry = model_registry.Registry


def response(data, status=200, interval=None):
    stream = io.BytesIO(data)
    stream.status = status
    stream.headers = {"Content-Range": interval}
    return stream


class InstallTests(unittest.TestCase):
    def test_vector_text_install_action_quotes_the_selected_python(self):
        for platform, executable, home, expected in (
            ("linux", "/caller python/bin/python", PurePosixPath("/art project"),
             "uv --cache-dir '/art project/data/artpipe/cache/uv' pip install --python "
             "'/caller python/bin/python' --only-binary=:all: matplotlib==3.11.2"),
            ("win32", r"C:\caller python\Scripts\python.exe", PureWindowsPath(r"C:\art project"),
             r'uv --cache-dir "C:\art project\data\artpipe\cache\uv" pip install --python '
             r'"C:\caller python\Scripts\python.exe" --only-binary=:all: matplotlib==3.11.2'),
        ):
            with self.subTest(platform=platform), mock.patch.object(
                    workbench_jobs, "sys", mock.Mock(platform=platform, executable=executable)):
                self.assertEqual(workbench_jobs.relief_text_install_command(home), expected)

    def test_dresslook_doctor_offers_advisory_vision_configuration(self):
        with mock.patch.dict(os.environ, {"ARTPIPE_VLM_URL": "", "ARTPIPE_VLM_MODEL": ""}):
            report = self.cli("doctor", "--plan", "dresslook")
        self.assertFalse(report.get("needs_config"), report)
        advice, = report["advice"]
        self.assertIn("Optional Dresslook vision", advice["detail"])
        self.assertIn("./art config --set roles.vision=NAME", advice["configure"])

    def test_optional_crossing_setup_names_action_without_a_managed_install(self):
        import printprep_runtime

        step = {"id": "solid", "kind": "printprep", "mode": "solidify", "crossing_python": sys.executable}
        with mock.patch.object(printprep_runtime, "import_fault", side_effect=["is missing igl", "", ""]) as probe:
            report = install.Plan(self.home, self.db, [step], lambda names: []).report()
        self.assertTrue(probe.call_args_list[0].kwargs["isolated"])
        self.assertTrue(report["ready"])
        self.assertNotIn("setup_fix_cmd", report)
        advice, = report["advice"]
        for detail in ("is missing igl", "separate Python", "GPL lane", "repaired source mesh"):
            self.assertIn(detail, advice["detail"])

        del step["crossing_python"]
        with mock.patch.object(printprep_runtime, "import_fault", return_value="") as probe:
            report = install.Plan(self.home, self.db, [step], lambda names: []).report()
        self.assertTrue(report["ready"])
        self.assertNotIn("advice", report)
        self.assertTrue(all(not call.kwargs for call in probe.call_args_list))

    def test_newton_manual_action_requires_a_supported_python(self):
        path = str(self.home / install.NEWTON_PYTHON)
        req = {"files": [], "packages": [], "commands": [path], "blender": False, "qwen": False}
        with mock.patch.object(install, "sys", mock.Mock(platform="linux")), \
                mock.patch.object(install.steer, "dependencies", return_value=req):
            report = install.Plan(self.home, self.db, [], lambda names: []).report()
        command = report["fix_cmd"]
        self.assertIn("python3.11 -m venv", command)
        self.assertIn("sys.version_info < (3, 11)", command)
        self.assertIn("Python >=3.11", report["advice"][0]["detail"])

    def test_windows_newton_reports_unsupported_in_doctor_and_install_preview(self):
        from capabilities.clothbake import plan

        job = json.dumps({"goal": "clothbake", "solver": "newton", "pins": [0, 4, 8]})
        python = self.home / install.NEWTON_PYTHON
        with mock.patch.object(install, "sys", mock.Mock(platform="win32", executable=sys.executable)), \
                mock.patch.object(plan, "newton_python", return_value=python):
            for missing in ([], ["numpy"]):
                with self.subTest(missing=missing), mock.patch.object(main, "missing_packages", return_value=missing):
                    doctor = self.cli("doctor", "--job", job, ok=False)
                    full = self.cli("doctor", "--job", job, "--full", ok=False)
                    preview = self.cli("install", "--dry-run", "--job", job, "--full")
                    self.assertFalse(preview["ready"])
                    for report in (doctor, full, preview):
                        self.assertNotIn("command -v python3.11", json.dumps(report))
                        self.assertNotIn("/bin/pip install newton", json.dumps(report))
                    for report in (doctor, full["install_plan"], preview):
                        self.assertNotIn("fix_cmd", report)
                        self.assertNotIn("setup_fix_cmd", report)
                        advice, = report["advice"]
                        self.assertIn("does not support the Newton solver on Windows", advice["detail"])
                        self.assertIn('"pbd"', advice["detail"])

    def test_printprep_import_timeout_has_no_setup_action(self):
        import printprep_runtime

        model = self.home / "model.glb"
        model.write_bytes(b"glTF")
        job = {"goal": "printprep", "mode": "check", "model": str(model), "wall_mm": 1}
        with mock.patch.object(printprep_runtime, "import_fault", return_value=printprep_runtime.PROBE_TIMEOUT):
            report = self.cli("doctor", "--job", json.dumps(job), ok=False)
        self.assertNotIn("setup_fix_cmd", report)
        self.assertNotIn("fix_cmd", report)
        self.assertIn("Retry doctor", report["runnability"][0]["reason"])

    def test_route_names_system_packages_alongside_setup_and_weights(self):
        import ways
        voice = main.validate({"goal": "voice", "engine": "kokoro", "text": "Hello"}, slots={})["steps"][0]
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(paths, "find_command", return_value=None):
            plan = install.Plan(Path(tmp), Registry(), [voice], lambda names: [])
            verdict = ways._verdict([{"verdict": "here"}], [plan], plan.download)
            for needed in ("espeak-ng", "package manager", "--stage ffmpeg", "./art install voice"):
                self.assertIn(needed, verdict)

    def test_doctor_fails_when_the_only_step_cannot_fit_installed_ram(self):
        from PIL import Image

        image = self.home / "line.png"
        Image.new("RGB", (24, 24), "white").save(image)
        job = {"steps": [{"id": "split", "kind": "line_split", "input": image.relative_to(ROOT).as_posix()}]}
        host = {"devices": [], "ram_mib": 1024, "ram_available_mib": 768}
        with mock.patch.object(main, "diagnostic_hardware", return_value=host):
            result = self.cli("doctor", "--job", json.dumps(job), ok=False)
        row, = result["runnability"]
        self.assertEqual(row["verdict"], "never")
        self.assertIn("2048 MiB declared, 1024 MiB installed", row["reason"])
        self.assertTrue(any("split" in reason and row["reason"] in reason for reason in result["not_ok"]))
        self.assertEqual(result["next"], "./art route")

    def test_doctor_leaves_the_card_and_memory_of_a_remote_comfyui_to_that_server(self):
        import comfy_server

        job = {"steps": [{"id": "cup", "kind": "image", "engine": "klein", "prompt": "A cup", "size": [640, 384],
                          "steps": 12, "sampler": "euler", "scheduler": "normal"}]}
        steps = main.validate(job)["steps"]
        for devices, ram in (([], 65536), ([{"name": "card", "type": "cuda", "vram_mib": 2048}], 2048)):
            host = {"devices": devices, "ram_mib": ram, "ram_available_mib": ram}
            for local in (True, False):
                with (self.subTest(ram=ram, local=local), mock.patch.object(comfy_server, "LOCAL", local),
                      mock.patch.object(main, "diagnostic_hardware", return_value=host)):
                    result = main.doctor(False, steps)
                    self.assertEqual(result["runnability"][0]["verdict"], "never")
                    self.assertEqual(any("cannot run here" in reason for reason in result["not_ok"]), local)

    def test_layerise_finders_are_explained_before_rendering(self):
        import importlib.util
        import refpose
        import segment
        from PIL import Image

        image = self.home / "picture.png"
        Image.new("RGB", (64, 64)).save(image)
        step = dict(kind="layerise", id="split", input=image.relative_to(ROOT).as_posix(), profile="coarse",
                    matte="none", depth=False, fill="cpu")
        real = importlib.util.find_spec
        absent = set()

        def packages(name, *args, **kwargs):
            if name in ("cv2", "onnxruntime"):
                return None if name in absent else object()
            return real(name, *args, **kwargs)

        with (mock.patch.object(importlib.util, "find_spec", side_effect=packages),
              mock.patch.object(segment, "find_sam3_weights", return_value=image),
              mock.patch.object(segment, "find_sam3_code", return_value=self.home) as code,
              mock.patch.object(refpose, "find", return_value=image) as pose):
            for missing, target in ((code, "sam3"), (pose, "dwpose"), (None, None)):
                if missing:
                    missing.side_effect = FileNotFoundError("missing file")
                for call in (lambda: main.plan({"steps": [step]}), lambda: main.doctor(False, [step])):
                    with self.subTest(target=target, call=call):
                        notes = [w for w in call().get("warnings", []) if "held and worn" in w]
                        self.assertEqual(len(notes), int(bool(target)))
                        if target:
                            self.assertIn("split:", notes[0])
                            self.assertIn(f"./art install --component {target}", notes[0])
                if missing:
                    missing.side_effect = None
            for package in ("onnxruntime", "cv2"):
                absent.clear()
                absent.add(package)
                for info in (main.plan({"steps": [step]}), main.doctor(False, [step])):
                    notes = " ".join(info.get("warnings", []))
                    self.assertIn(package, notes)
                    self.assertIn("DWPose", notes)
                    self.assertNotIn("--component dwpose", notes)

    def test_doctor_checks_segment_weights_and_names_the_repair(self):
        import segment

        step = {"kind": "segment", "id": "region", "input": "$image", "parts": {"part": "enamel body"}}
        with mock.patch.object(segment, "_model_roots", return_value=[self.home / "models"]):
            missing = main.doctor(False, [step])
            self.assertFalse(missing["ok"])
            need, = missing["install_plan"]["model_needs"]
            self.assertEqual(need["model"], "sam3")
            # SAM 3 has locked rows (weights plus the pinned code archive), so doctor names the install.
            self.assertEqual(need["fix_cmd"], "./art install --component sam3")
            self.assertNotIn("fallback", need)

            florence = main.doctor(False, [{**step, "engine": "florence2"}])
            self.assertFalse(florence["ok"])
            self.assertEqual(florence["install_plan"]["model_needs"][0]["model"], "florence-2-large-ft")

            geometric = {**step, "engine": "sam2", "sam2_variant": "small",
                         "parts": {"part": {"box": [0, 0, 16, 16]}}}
            missing = main.doctor(False, [geometric])
            self.assertFalse(missing["ok"])
            self.assertEqual(missing["fix_cmd"], "./art install --component sam2.1-hiera-small")
            target = self.home / "models/sam2.1-hiera-small"
            target.mkdir(parents=True)
            (target / "model.safetensors").write_bytes(b"stand-in")
            self.assertNotIn("model_needs", main.doctor(False, [geometric])["install_plan"])

    def test_doctor_names_the_weights_of_the_engine_a_block_picks(self):
        """On a machine without weights every engine choice that loads a model is reported before the run."""
        import cutout
        import layer_matte
        import light_models
        import segment

        def problems(kind, **options):
            step = {"id": "a", "kind": kind, "input": "$image", **options}
            with mock.patch.object(segment, "_model_roots", return_value=[self.home / "models"]):
                report = main.doctor(False, [step])
            files = report["missing_or_changed"]
            self.assertTrue(report["ok"] is False or not files, (kind, options))
            return " ".join(files)

        no_model = {*layer_matte.CPU_ENGINES, "none"}
        for engine in registry.PLUGINS["layeredge"]["options"]["engine"]["enum"]:
            with self.subTest(layeredge=engine):
                found = problems("layeredge", mask="$mask", engine=engine)
                if engine in no_model:
                    self.assertNotIn("models/", found)
                    self.assertNotIn("matting/", found)
                else:
                    self.assertIn(cutout.ENGINES[engine]["weights"] if engine in cutout.ENGINES
                                  else layer_matte.VITMATTE_MODELS["vitmatte_base" if engine == "auto" else engine], found)
        # layeredge hands pixelmatte a trimap, so the model for a first matte is not asked for.
        self.assertNotIn("FeyNobg", problems("layeredge", mask="$mask", engine="pixelmatte"))
        for matte in registry.PLUGINS["layerise"]["options"]["matte"]["enum"]:
            with self.subTest(layerise=matte):
                found = problems("layerise", profile="coarse", matte=matte)
                if matte in no_model:
                    self.assertNotIn("FeyNobg", found)
                    self.assertNotIn("PixelMatte", found)
                else:
                    self.assertIn(cutout.ENGINES[matte]["weights"], found)

        for engine in ("auto", "sam3"):
            self.assertIn("sam3.safetensors", problems("layershadow", engine=engine))
        for free in ({"engine": "cpu"}, {"engine": "support"}, {"proposal": "$mask"}):
            self.assertNotIn("sam3", problems("layershadow", **free))

        painted = {"prompt": "red enamel", "seed": 17}
        self.assertIn("sam3.safetensors", problems("repaint", element="teapot", **painted))
        self.assertNotIn("sam3", problems("repaint", box=[0, 0, 64, 64], **painted))
        self.assertIn("birefnet.safetensors", problems("repaint", element="foreground", **painted))
        for kind in ("edit", "repaint"):
            crop = {**painted, "engine": "klein", "mask": "$mask", "crop_context": 0.5, "references": ["$a", "$b"]}
            with self.subTest(reference_crops=kind):
                self.assertIn("sam3.safetensors", problems(kind, reference_crops=["same", {"element": "lid"}], **crop))
                self.assertNotIn("sam3", problems(kind, reference_crops=["same", {"box": [0, 0, 64, 64]}], **crop))
                self.assertNotIn("sam3", problems(kind, reference_crops="same", **crop))
        self.assertIn("sam3.safetensors", problems("region_variant", part="lid", **painted))
        self.assertIn("sam3.safetensors", problems("region_variant", box=[0, 0, 64, 64], cut="object", **painted))
        self.assertIn("flux-2-klein", problems("textblock", mode="remove", fill="klein"))
        self.assertNotIn("flux-2-klein", problems("textblock", mode="remove", fill="cpu"))
        for name in light_models.MODELS.values():
            self.assertIn(name["dir"], problems("light_split", engine="marigold"))
            self.assertIn(name["dir"], problems("light_split", engine="auto"))      # may fill its canvas
        self.assertNotIn("marigold", problems("light_split", engine="cpu"))

        def direct(**options):
            step = {"id": "a", "kind": "dircheck", **options}
            return {r["path"] for r in install.steer.dependencies([step], main.locks())["files"]}

        self.assertTrue(any(p.endswith("dino_v3_vit_l.safetensors") for p in direct(identity_check=True)))
        self.assertTrue(any(p.endswith("sam3.safetensors") for p in direct(masks="sam3")))
        self.assertEqual(direct(masks="inventory"), set())

    def files_of(self, kind, **options):
        """What doctor and install name for one step, as one text."""
        step = registry.normalize({"id": "a", "kind": kind, "input": "$image", **options}) if kind in registry.PLUGINS else {
            "id": "a", "kind": kind, "input": "$image", **options}
        return " ".join(r["path"] for r in install.steer.dependencies([step], main.locks())["files"])

    def test_retexture_names_klein_when_it_paints(self):
        for options in ({}, {"part": "handle"}, {"mask": "$mask"}):
            self.assertIn("flux-2-klein", self.files_of("retexture", prompt="oak", **options))
        self.assertEqual(self.files_of("retexture"), "")

    def test_relight_names_klein_for_a_redraw_only(self):
        light = {"lights": [{"direction": [1, 1, 1]}]}
        self.assertIn("flux-2-klein", self.files_of("relight", engine="redraw", **light))
        self.assertNotIn("flux-2-klein", self.files_of("relight", **light))

    def test_keypoints_name_the_animal_model_when_an_animal_is_asked_for(self):
        self.assertIn("rtmpose-m_ap10k", self.files_of("keypoints", subject="animal"))
        for subject in ("auto", "person"):              # auto goes on without it and says so
            found = self.files_of("keypoints", subject=subject)
            self.assertIn("dw-ll_ucoco", found)
            self.assertNotIn("ap10k", found)

    def test_partsplit_names_the_pose_model_of_the_body(self):
        self.assertIn("rtmpose-m_ap10k", self.files_of("partsplit", mask="$mask", body="quadruped"))
        self.assertNotIn("ap10k", self.files_of("partsplit", mask="$mask", body="person"))
        self.assertNotIn("dw-ll_ucoco", self.files_of("partsplit", mask="$mask", body="bird"))
        for body, wanted in (("person", True), ("bird", False)):
            packages = registry.needs({"kind": "partsplit", "input": "$image", "mask": "$mask", "body": body})["packages"]
            self.assertIn("cv2", packages)
            self.assertEqual("onnxruntime" in packages, wanted)

    def test_refset_names_the_pose_model_and_its_library(self):
        step = {"id": "a", "kind": "refset", "input": "$image", "style": "anime_realistic", "images": ["group:body"]}
        self.assertIn("dw-ll_ucoco", self.files_of("refset", style=step["style"], images=step["images"]))
        self.assertIn("onnxruntime", install.steer.dependencies([step], main.locks())["packages"]
                      + registry.needs(step)["packages"])

    def test_layershadow_names_sdxl_when_the_ground_is_to_be_drawn(self):
        self.assertIn("sd_xl_base", self.files_of("layershadow", ground="redraw"))
        for ground in ("auto", "rebuild"):
            self.assertNotIn("sd_xl_base", self.files_of("layershadow", ground=ground))

    def test_refset_names_only_the_engines_and_loras_it_draws_with(self):
        def named(**options):
            found = self.files_of("refset", **{"style": "anime_realistic", "images": ["body_front", "body_side", "body_back"], **options})
            return [key for key in ("qwen_image_edit", "flux-2-klein", "birefnet", "turnaround", "multiple-angles") if key in found]

        def own_style(folder, engine):
            source = Path(main.ROOT) / "workflows/artpipe/refset/styles/anime_realistic.json"
            file = Path(folder) / "style.json"
            file.write_text(json.dumps({**json.loads(source.read_text()), "engine": engine}))
            return {"style": None, "style_file": str(file)}

        self.assertEqual(named(), ["qwen_image_edit", "birefnet"])
        self.assertEqual(named(engine="klein", matte=False), ["flux-2-klein"])
        self.assertEqual(named(images=["body_side"], turn_method="direct_edit", matte=False),
                         ["qwen_image_edit", "flux-2-klein"])           # the front comes first, in the style's engine
        self.assertEqual(named(images=["body_side"], turn_method="direct_edit", canon_body="$front", matte=False), ["flux-2-klein"])
        self.assertEqual(named(images=["body_back"], turn_method="direct_edit", engine="klein",
                               canon_body="$front", matte=False), ["flux-2-klein"])
        self.assertEqual(named(images=["body_back"], turn_method="direct_edit",
                               canon_body="$front", matte=False), ["qwen_image_edit"])
        self.assertEqual(named(images=["body_front"], front_method="arms_edit", matte=False), ["flux-2-klein"])
        self.assertEqual(named(images=["body_front"], front_method="keep", matte=False), [])
        self.assertEqual(named(turnaround_sheet=True), ["qwen_image_edit", "birefnet", "turnaround"])
        self.assertEqual(named(view_lora=True), ["qwen_image_edit", "birefnet", "multiple-angles"])
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(named(**own_style(folder, "klein")), ["flux-2-klein", "birefnet"])
            self.assertEqual(named(**own_style(folder, "qwenedit")), ["qwen_image_edit", "birefnet"])
        self.assertEqual(named(style=None, style_file="$style"), ["qwen_image_edit", "flux-2-klein", "birefnet"])

    def test_install_brings_the_face_and_body_finder_from_their_exact_addresses(self):
        files = install.Plan(self.home, model_registry.Registry(main.locks()), [], lambda p: [], components=["mediapipe-figure"]).required
        self.assertEqual([f.row["path"] for f in files], [f"models/mediapipe/{n}.task" for n in ("face_landmarker", "pose_landmarker_full")])
        for file in files:
            self.assertTrue(install.PIN.fullmatch(file.url))
            for other in (file.url.replace("/1/", "/latest/"), file.url + ".zip", file.url.replace(".task", "_x.task")):
                self.assertFalse(install.PIN.fullmatch(other), other)

    def test_no_step_counts_a_vision_model_for_a_look_at_its_picture(self):
        import picture_gate

        steps = [{"id": "a", "kind": "image", "prompt": "a cup"}, {"id": "p", "kind": "pose", "prompt": "a cook", "pose": "wave"},
                 {"id": "q", "kind": "qacheck", "media": "image", "takes": {"a": "@a"}, "vision_mode": "gate"}]
        with mock.patch.object(picture_gate, "_here", return_value=False):
            plan = install.Plan(self.home, model_registry.Registry(main.locks()), steps, main.missing_packages, check_tools=False)
        self.assertFalse([i.row["path"] for i in plan.required if picture_gate.MODEL in i.row["path"]])

    def test_hand_repair_names_its_hand_model_and_install_brings_only_that_file(self):
        for kind, options in (("edit", {}), ("inpaint", {}), ("repair", {}), ("img2img", {})):
            self.assertIn("hand_landmarker", self.files_of(kind, mask="$mask", prompt="a hand", hand_repair=True, **options))
            self.assertNotIn("hand_landmarker", self.files_of(kind, mask="$mask", prompt="a hand", **options))
        file, = install.Plan(self.home, model_registry.Registry(main.locks()), [], lambda p: [], components=["hand_landmarker"]).required
        self.assertEqual((file.row["path"], file.row["bytes"]), ("models/mediapipe/hand_landmarker.task", 7819105))
        self.assertTrue(install.PIN.fullmatch(file.url))
        for other in (file.url.replace("hand_landmarker.task", "face_landmarker.task"), file.url + ".zip",
                      file.url.replace("/1/", "/latest/"), "https://storage.googleapis.com/other/hand_landmarker.task"):
            self.assertFalse(install.PIN.fullmatch(other), other)

    def test_the_plan_says_that_a_default_is_missing_and_what_else_there_is(self):
        import segment
        from PIL import Image

        Image.new("RGB", (24, 24)).save(self.home / "input.png")
        image = (self.home / "input.png").relative_to(ROOT).as_posix()
        steps = {"steps": [{"id": "s", "kind": "layershadow", "input": image}]}
        with mock.patch.object(segment, "_model_roots", return_value=[self.home / "models"]):
            said = main.plan(steps)["warnings"]
            report = main.doctor(False, steps["steps"][:1])
            plan = install.Plan(self.home, main.model_registry.Registry(main.locks()), steps["steps"][:1], main.missing_packages)
            with self.assertRaisesRegex(RuntimeError, "s: engine=auto cannot run here.*engine=support.*engine=cpu"):
                plan.require()
        self.assertFalse(report["ok"])
        shadow, = [w for w in said if w.startswith("s: engine=auto cannot run here")]
        for text in ("engine=support", "engine=cpu", "misses most shadows", "./art install"):
            self.assertIn(text, shadow)

    @mock.patch.object(main, "diagnostic_hardware", return_value={"devices": [], "ram_mib": 16384})
    def test_installed_job_is_ready_over_storage_cap(self, hardware):
        from PIL import Image

        import segment
        import setup_settings

        models = self.home / "models"
        weight = models / "sam2.1-hiera-small/model.safetensors"
        weight.parent.mkdir(parents=True)
        with weight.open("wb") as stream:
            stream.truncate(2**30)
        setup_settings.store(["downloads=yes", "model_storage_gb=0.5"], self.home, by="user")
        image = self.home / "input.png"
        Image.new("RGB", (24, 24)).save(image)
        step = {"kind": "segment", "id": "region", "input": image.relative_to(ROOT).as_posix(), "engine": "sam2",
                "sam2_variant": "small", "parts": {"part": {"box": [0, 0, 16, 16]}}}

        with mock.patch.object(segment, "_model_roots", return_value=[models]):
            planned = main.plan({"steps": [step]})
            doctor = main.doctor(False, planned["steps"])
        self.assertTrue(planned["ok"], planned)
        self.assertNotIn("storage_error", planned)
        self.assertTrue(doctor["storage"]["cap_exceeded"])
        self.assertEqual(doctor["install_plan"]["download_bytes"], 0)
        compact = main.compact_doctor(doctor)
        self.assertTrue(compact["ok"], compact)
        self.assertNotIn("storage_error", compact)
        self.assertIn("owner", compact["storage_notice"])

    @mock.patch("comfy_env.verify", return_value={"ok": False})
    @mock.patch.object(main, "api", side_effect=OSError("offline fixture"))
    @mock.patch.object(main, "diagnostic_hardware", return_value={"devices": [], "ram_mib": 16384})
    def test_sprite_preflight_reports_minimal_setup_and_storage_cap(self, hardware, api, verify):
        import setup_settings

        doc = {"goal": "sprite", "prompt": "a character", "seed": 17, **KLEIN}
        setup_settings.store(["downloads=yes", "model_storage_gb=9"], self.home, by="user")
        planned = main.plan(doc)
        self.assertFalse(planned["ok"])
        self.assertEqual(planned["storage_error"]["code"], "download_exceeds_storage_cap")
        self.assertEqual(planned["storage_error"]["cap_set_by"], "user")
        self.assertGreater(planned["storage_error"]["download_gib"], 0)
        self.assertIn("owner", planned["not_ok"][0])
        self.assertIn("unscaled reference figures", planned["estimate_basis"])
        steps = planned["steps"]
        inventory = install.Plan(self.home, self.db, steps, lambda packages: ["scipy"] if "scipy" in packages else [])
        report = install.dry_run(inventory)
        self.assertEqual(report["setup_fix_cmd"], "./art setup --tools --stage comfy")
        self.assertEqual(report["storage_error"]["minimum_cap_bytes"],
                         planned["storage_error"]["minimum_cap_bytes"])
        with self.assertRaises(RuntimeError) as caught:
            inventory.require()
        self.assertEqual(caught.exception.setup_fix_cmd, report["setup_fix_cmd"])
        doctor = main.doctor(False, steps)
        self.assertFalse(doctor["ok"])
        self.assertIn(doctor["storage_error"]["detail"], doctor["not_ok"])
        for args in (("models", "--job", json.dumps(doc)), ("install", "--job", json.dumps(doc))):
            result = self.cli(*args, ok=False)
            self.assertEqual(result["storage_error"]["download_gib"], planned["storage_error"]["download_gib"])
            self.assertEqual(result["storage_error"]["cap_set_by"], "user")

        hardware = {"os": "linux", "arch": "x86_64", "support": {"fixture": True}}
        with (mock.patch.object(setup_runtime, "hardware", return_value=hardware),
              mock.patch.object(setup_runtime.platform, "libc_ver", return_value=("glibc", "")),
              mock.patch.object(setup_runtime.shutil, "which", return_value="git"),
              mock.patch.object(setup_runtime, "install") as apply):
            result = self.cli("setup", "--job", json.dumps(doc), ok=False)
        for field in ("code", "cap_set_by", "download_bytes", "minimum_cap_bytes"):
            self.assertEqual(result["storage_error"][field], planned["storage_error"][field])
        apply.assert_not_called()
        self.http.assert_not_called()

    def test_records_only_verified_downloads_without_duplicates(self):
        import download_licenses

        doc = self.home / "LICENSES.md"
        doc.write_text("# Licences\n")
        logfile = self.home / install.LOG
        logfile.parent.mkdir(parents=True)
        row = {"id": "local.test", "source": "https://example.org/model", "license": "MIT",
               "sha256": "a" * 64, "bytes": 4, "path": "models/test.safetensors", "status": "verified"}
        with self.assertRaisesRegex(ValueError, r"^Nothing has been downloaded with Artpipe yet\.$"):
            download_licenses.record(self.home, doc, ["local.test"])
        installed = {key: value for key, value in row.items() if key != "source"}
        logfile.write_text("\n".join(map(json.dumps, [row, installed, {**row, "id": "bad", "status": "failed"}])) + "\n{")
        with self.assertRaisesRegex(ValueError, "No verified download for: bad"):
            download_licenses.record(self.home, doc, ["local.test", "bad"])
        self.assertEqual(doc.read_text(), "# Licences\n")
        self.assertEqual(download_licenses.record(self.home, doc, ["local.test"])["recorded"], ["local.test"])
        saved = doc.read_text()
        self.assertIn(row["source"], saved)
        self.assertEqual(download_licenses.record(self.home, doc, ["local.test"])["already_recorded"], ["local.test"])
        self.assertEqual(doc.read_text(), saved)

    def test_full_disk_preserves_the_existing_licence_document(self):
        import errno
        from contextlib import contextmanager
        from types import SimpleNamespace

        import download_licenses
        import model_fetch

        doc = self.home / "LICENSES.md"
        original = "# Licences\n\nExisting rows must survive.\n"
        doc.write_text(original, encoding="utf-8")
        log = self.home / install.LOG
        log.parent.mkdir(parents=True, exist_ok=True)
        row = {"id": "local.test", "source": "https://example.org/model", "license": "MIT",
               "sha256": "a" * 64, "bytes": 4, "path": "models/test.safetensors", "status": "verified"}
        log.write_text(json.dumps(row) + "\n", encoding="utf-8")
        open_path = Path.open

        @contextmanager
        def partial_file(path, mode, *args, **kwargs):
            with open_path(path, mode, *args, **kwargs) as file:
                def write(text):
                    file.write(text[:8])
                    raise OSError(errno.ENOSPC, "fixture disk full")

                yield SimpleNamespace(write=write)

        def write_partial(path, mode="r", *args, **kwargs):
            writer = partial_file if path.parent == doc.parent and mode in ("w", "x") else open_path
            return writer(path, mode, *args, **kwargs)

        fetch_row = dict(row, source_url=row["source"], version="1", license={"name": "MIT"})
        writers = [lambda: download_licenses.record(self.home, doc, [row["id"]]),
                   lambda: model_fetch.append_license_log(doc, fetch_row)]
        for name, save in zip(("licenses", "fetch"), writers):
            with self.subTest(writer=name):
                doc.write_text(original, encoding="utf-8")
                with mock.patch.object(Path, "open", write_partial), self.assertRaisesRegex(OSError, "fixture disk full"):
                    save()
                self.assertEqual(doc.read_text(encoding="utf-8"), original)
                self.assertEqual([path.name for path in doc.parent.glob("*.tmp")], [])

    @classmethod
    def setUpClass(cls):
        cls.db = model_registry.Registry()
        cls.ledger = model_records.terms_ledger()

    def setUp(self):
        scratch = ROOT / "data/artpipe/tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        folder = tempfile.TemporaryDirectory(dir=scratch)
        self.addCleanup(folder.cleanup)
        self.home = Path(folder.name)
        self.enterContext(mock.patch.object(main, "runtime_home", self.home))
        self.enterContext(mock.patch.object(main, "OUT", self.home / "output/artpipe"))
        self.enterContext(mock.patch.object(main, "missing_packages", return_value=[]))
        self.enterContext(mock.patch.object(install.shutil, "which", return_value=None))
        self.enterContext(mock.patch.object(install.capacity, "blender_available", return_value=False))
        self.enterContext(mock.patch.object(main, "locks", return_value=self.db.rows))
        self.enterContext(mock.patch.object(main.model_registry, "Registry", return_value=self.db))
        self.http = self.enterContext(mock.patch.object(install, "urlopen", side_effect=AssertionError("network")))

    def cli(self, *args, ok=True):
        out = io.StringIO()
        with mock.patch.object(sys, "argv", ["art", *args]), contextlib.redirect_stdout(out):
            self.assertEqual(main.cli(), int(not ok), out.getvalue())
        result = json.loads(out.getvalue())
        self.assertIs(result["ok"], ok)
        return result

    def test_varied_sets(self):
        for kinds in ("cutout upscale depth", "prop portrait", "sfx music sfx", "voice", "mesh",
                      "lathe dirsprite", "pose", "fx", "gameprop", "prop voice mesh sfx", "vid2sheet", "pixel"):
            if held.names().intersection(kinds.split()):
                continue
            with self.subTest(kinds=kinds):
                steps = install.defaults(kinds.split())
                info = install.Plan(self.home, self.db, steps, main.missing_packages,
                                    kinds=kinds.split(), optional=True).report()
                required = [i for i in info["models"] if not i.get("optional")]
                self.assertEqual(len(required), len({i["id"] for i in required}))
                self.assertTrue(all(i["state"] == "missing" and "local_only" not in i for i in required))
                self.assertTrue(all(i["license"] and i["commercial_use"] for i in info["models"]))
                self.assertEqual(info["disk_bytes"], sum(i["bytes"] for i in required))
                self.assertEqual(info["download_bytes"], info["disk_bytes"])
                self.assertGreater(info["free_bytes"], 0)
                if "music" in kinds:
                    self.assertEqual(sum(i["id"] == "t5gemma" for i in required), 1)
                if kinds == "voice":
                    self.assertEqual(len(required), 3)
                    self.assertTrue(any(i.get("optional") and i["id"] == "qwen_tts" for i in info["tools"]))
        self.http.assert_not_called()
        self.assertFalse((self.home / "models").exists())

    def test_rejects_unknown_kind_and_lists_exact_optional_dependency_variants(self):
        with self.assertRaisesRegex(ValueError, r"^Unknown kind nonexistent\. See \./art list$"):
            install.defaults(["nonexistent"])
        fields = {"audio": "prompt", "music": "prompt", "pose": "reference cutout",
                  "other": "prompt"}
        plugins = {"sfx_override": {"engine_for": "sfx", "example": {"prompt": "fixture"}},
                   "audio_override": {"engine_for": "audio", "example": {"prompt": "beats"}}}
        families = {"audio": ("sfx",), "music": ("music",)}
        with mock.patch.object(install.contract, "FIELDS", fields), \
                mock.patch.object(install.registry, "PLUGINS", plugins), \
                mock.patch.object(install.profiles, "FAMILIES", families), \
                mock.patch.object(install.profiles, "model_id", return_value="base"), \
                mock.patch.object(install.profiles, "CONTROL_TYPES", []):
            variants = list(install.alternatives([{"kind": kind} for kind in fields]))
        self.assertEqual(variants, [
            {"kind": "sfx_override", "prompt": "fixture"},
            {"kind": "audio_override", "prompt": "beats"},
            {"kind": "audio", "model": "sfx", "engine": "stable_audio"},
            {"kind": "audio", "model": "acestep", "engine": "acestep", "mode": "stems",
             "input": "$source", "stems": ["drums"]},
            {"kind": "music", "model": "music", "engine": "stable_audio"},
            {"kind": "music", "model": "acestep", "engine": "acestep", "mode": "stems",
             "input": "$source", "stems": ["drums"]},
            {"kind": "pose", "cutout": True},
            {"kind": "pose", "reference": "$reference"},
        ])

    def test_tool_inventory_preserves_providers_and_uses_pinned_archive_terms(self):
        req = {"packages": ["PIL"], "commands": ["espeak-ng", "ffprobe"], "blender": True,
               "qwen": True, "ace_edit": True, "files": []}
        worker = self.home / "fixture-python"
        worker.touch()
        with mock.patch.object(paths, "find_command", side_effect=[None, "/bin/ffprobe"]), \
                mock.patch.object(install.capacity, "blender_available", return_value=True), \
                mock.patch.object(install.capacity, "blender_command", return_value=["flatpak", "run"]), \
                mock.patch.object(install.subprocess, "run", return_value=mock.Mock(returncode=1)) as ctl, \
                mock.patch("acestep.worker_python", return_value=worker):
            actual = list(install.tool_states(self.home, req, lambda packages: ["PIL", "extra"]))
        ctl.assert_called_once_with(["flatpak", "info", "org.blender.Blender"], capture_output=True, timeout=2)
        self.assertEqual(actual, [
            ("PIL", False, "setup"), ("extra", False, "setup"),
            ("espeak-ng", False, "system"), ("ffprobe", True, "setup"),
            ("Blender", False, "setup"), ("qwen_tts", False, "setup"), ("packages/acestep", True, "setup"),
        ])
        with mock.patch.object(install.capacity, "blender_available", return_value=True), \
                mock.patch.object(install.capacity, "blender_command", return_value=["blender"]), \
                mock.patch.object(install.subprocess, "run", side_effect=AssertionError("native Blender")):
            self.assertEqual(list(install.tool_states(
                self.home, dict(req, packages=[], commands=[], qwen=False, ace_edit=False), lambda packages: []
            )), [("Blender", True, "setup")])

        lock = self.home / "setup.lock.json"
        lock.write_text(json.dumps({"archives": {"ffmpeg": {"bytes": 17, "license": "fixture",
                                                           "commercial_use": "allowed"}}}))
        install.archives.cache_clear()
        self.addCleanup(install.archives.cache_clear)
        with mock.patch.object(paths, "code_root", self.home), \
                mock.patch.object(install, "tool_states", return_value=[("ffprobe", True, "setup")]):
            self.assertEqual(list(install.tools(self.home, {}, lambda packages: [], {})), [
                {"id": "ffprobe", "state": "present", "provider": "setup",
                 "bytes": 17, "license": "fixture", "commercial_use": "allowed"},
            ])

    def test_inventory_separates_required_optional_and_tool_problems(self):
        base, optional = (
            {"group": "test", "path": f"models/{name}", "sha256": hashlib.sha256(data).hexdigest(),
             "bytes": len(data), "url": f"https://huggingface.co/test/tiny/resolve/{'a' * 40}/{name}"}
            for name, data in (("base", b"base"), ("extra", b"extra"))
        )
        db = Registry([base, optional], self.ledger)
        needs = {"packages": [], "commands": [], "blender": False, "qwen": False}
        downstream = ["RIFE environment (run ./art setup --tools --stage rife)"]
        with mock.patch.object(install.steer, "dependencies", side_effect=[
            dict(needs, files=[base]), dict(needs, files=[optional]), dict(needs, files=[]),
        ]), mock.patch.object(install.interpolate, "environment_problems", return_value=downstream), \
                mock.patch.object(install, "alternatives", return_value=[{"kind": "mesh"}]):
            plan = install.Plan(self.home, db, [{"kind": "prop"}], lambda packages: [], deep=True, optional=True)
            report = plan.report()
        self.assertEqual((report["download_bytes"], report["disk_bytes"]), (4, 4))
        self.assertEqual((report["optional_download_bytes"], report["optional_disk_bytes"]), (5, 5))
        self.assertEqual(report["tools"], [{"id": downstream[0], "state": "missing", "provider": "setup"}])
        self.assertEqual(report["missing_tools"], downstream)
        self.assertEqual(report["setup_fix_cmd"], "./art setup --tools --stage rife")
        self.assertEqual(plan.problems, ["models/base", *downstream])
        self.assertEqual([row.get("optional") for row in report["models"]], [None, True])
        with self.assertRaisesRegex(RuntimeError, r"Missing RIFE environment .* models \(4 bytes\)"):
            with mock.patch.object(plan, "install_command", return_value="./art install --component base"), \
                    mock.patch.object(plan, "_other_ways", return_value=""):    # the made-up registry knows no other way
                plan.require()

    def test_missing_files_of_a_setup_stage_are_named(self):
        steps = [{"kind": "interpolate", "id": "s", "input": "frames"}]
        with (mock.patch.object(install.interpolate, "environment_problems", return_value=[]),
              mock.patch.object(install, "tool_states", return_value=[])):     # every tool is there, only files lack
            plan = install.Plan(self.home, main.model_registry.Registry(main.locks()), steps, lambda _: [])
        with self.assertRaisesRegex(RuntimeError, r"^Missing models/frame_interpolation/rife-v426-safetensors/rife_v4\.26\.safetensors") as caught:
            plan.require()
        self.assertEqual(caught.exception.fix_cmd, "./art setup --tools --stage rife")

    def test_optional_inventory_stays_shallow_during_a_deep_required_check(self):
        base, extra = (
            {"path": f"models/{name}", "group": "test", "bytes": len(data),
             "sha256": hashlib.sha256(data).hexdigest()}
            for name, data in (("base", b"base"), ("extra", b"extra"))
        )
        db = Registry([base, extra], self.ledger)
        fallback = {"packages": [], "commands": [], "blender": False, "qwen": False}
        (self.home / "models").mkdir()
        (self.home / base["path"]).write_bytes(b"bad!")
        (self.home / extra["path"]).write_bytes(b"wrong")
        with mock.patch.object(install.steer, "dependencies",
                               side_effect=[dict(fallback, files=[base]), dict(fallback, files=[extra])]), \
                mock.patch.object(install, "alternatives", return_value=[{"kind": "pose"}]):
            plan = install.Plan(self.home, db, [{"kind": "prop"}], lambda packages: [], deep=True, optional=True)
        self.assertEqual([item.state for item in plan.required + plan.extra], ["changed", "present"])
        with mock.patch.object(install.steer, "dependencies", return_value=dict(fallback, files=[base])), \
                mock.patch.object(install, "alternatives", side_effect=AssertionError("optional is opt-in")):
            plan = install.Plan(self.home, db, [{"kind": "prop"}], lambda packages: [])
        self.assertEqual(plan.extra, [])
        self.assertEqual(plan.required[0].state, "present")
        (self.home / base["path"]).write_bytes(b"shorter or longer")
        with mock.patch.object(install.steer, "dependencies", return_value=dict(fallback, files=[base])):
            self.assertEqual(install.Plan(self.home, db, [], lambda packages: []).required[0].state, "changed")
        (self.home / base["path"]).unlink()
        (self.home / base["path"]).mkdir()
        with mock.patch.object(install.steer, "dependencies", return_value=dict(fallback, files=[base])):
            self.assertEqual(install.Plan(self.home, db, [], lambda packages: []).required[0].state, "changed")

    def test_staged_lookup_reports_only_matching_existing_or_pinned_files(self):
        extra = self.home / "staged"
        extra.mkdir()
        local = self.home / "models"
        local.mkdir()
        backing = local / "actual.bin"
        backing.write_bytes(b"content")
        logical = local / "alias.bin"
        logical.symlink_to(backing)
        unrelated = extra / logical.name
        unrelated.write_bytes(b"unrelated")
        row = {"path": "models/alias.bin", "sha256": hashlib.sha256(b"content").hexdigest()}
        with mock.patch.dict(os.environ, {"ARTPIPE_EXTRA_MODELS": str(extra)}):
            self.assertIsNone(install._staged_location(self.home, logical, row))
            staged = extra / backing.name
            staged.hardlink_to(backing)
            self.assertEqual(install._staged_location(self.home, logical, row), ("staged", staged))
            logical.unlink()
            os.environ.pop("ARTPIPE_STAGED_PINS", None)
            self.assertIsNone(install._staged_location(self.home, logical, row))
            with mock.patch.dict(os.environ, ARTPIPE_STAGED_PINS=json.dumps({row["path"]: row["sha256"]})):
                self.assertEqual(install._staged_location(self.home, logical, row), ("staged", unrelated))
                unrelated.unlink()
                self.assertIsNone(install._staged_location(self.home, logical, row))
                unrelated.symlink_to(staged)
                self.assertIsNone(install._staged_location(self.home, logical, row))

    def test_install_plan_diagnostics_distinguish_local_files_and_mapping(self):
        with mock.patch.object(install.interpolate, "environment_problems", return_value=["helper"]):
            plan = self.pin(b"content", revision="main")()
        with self.assertRaisesRegex(RuntimeError, r"^Missing local model models/test/asset\.bin\. Ask the model owner for the pinned file.*Missing tools: helper$"):
            plan.require()
        (self.home / "comfyui").mkdir()
        (self.home / "comfyui/main.py").touch()
        build = self.pin(b"xyz", "comfyui/models/vae/tiny")
        artifact, = build().required
        self.assertTrue(artifact.info["mapping_needed"])
        artifact.path.parent.mkdir(parents=True)
        artifact.path.write_bytes(b"xyz")
        ready_files = build()
        self.assertEqual(ready_files.report()["mapping_fix_cmd"], install.MAPPING_FIX)
        with self.assertRaisesRegex(RuntimeError, "^Model paths need offline registration$"):
            ready_files.require()

    def test_a_civitai_file_is_held_to_one_version_and_asks_for_a_login(self):
        import model_fetch
        from urllib.error import HTTPError
        url = "https://civitai.com/api/download/models/12?fileId=34"
        self.assertTrue(install.PIN.fullmatch(url))
        for other in ("https://civitai.com/api/download/models/12", url + "&token=x", url.replace(".com", ".com.example"), url.replace("https", "http")):
            self.assertFalse(install.PIN.fullmatch(other), other)
        opened = []

        def answer(request, timeout):
            opened.append(request.get_header("Authorization"))
            if not opened[-1]:
                raise HTTPError(url, 401, "Unauthorized", {}, None)
            return response(b"ok")

        with mock.patch.object(model_fetch, "_opener", return_value=mock.Mock(open=answer)):
            with mock.patch.object(model_fetch, "read_token", return_value=""), self.assertRaisesRegex(PermissionError, "only to a login.*civitai_token"):
                install._open(install.Request(url))
            with mock.patch.object(model_fetch, "read_token", return_value="secret"):
                self.assertEqual(install._open(install.Request(url)).read(), b"ok")
        self.assertEqual(opened, [None, "Bearer secret"])

    def test_transfer_status_length_partial_and_competing_publication(self):
        data = b"pinned"
        build = self.pin(data)
        item, = build().required
        item.part.parent.mkdir(parents=True)
        item.part.write_bytes(data[:2])
        partial, = build().required
        self.assertEqual((partial.info["partial_bytes"], partial.download), (2, 4))
        self.http.side_effect = [response(b"unused", 503)]
        with self.assertRaisesRegex(ValueError, "^Unexpected HTTP status 503$"):
            install._transfer(partial)
        valid = response(data, 200)
        valid.headers["Content-Length"] = str(len(data))
        self.http.side_effect = [valid]
        self.assertEqual(install._transfer(partial), len(data))
        other = response(b"changed!", 200)
        other.headers["Content-Length"] = "8"
        self.http.side_effect = [other]
        with self.assertRaisesRegex(ValueError, "The server offers 8 bytes, the lock expects 6"):
            install._transfer(self.pin(data, "models/test/other.bin")().required[0])
        npart = self.pin(data, "models/test/later.bin")().required[0]
        npart.part.write_bytes(data)
        npart.path.write_bytes(b"someone else's file")
        log = io.StringIO()
        with mock.patch.object(install, "_transfer", return_value=0):
            with self.assertRaisesRegex(RuntimeError, "Target changed during download, existing file preserved") as err:
                install._download(self.home, npart, log)
        self.assertEqual(err.exception.fix_cmd, "./art install --component " + npart.info["id"])
        self.assertEqual(npart.path.read_bytes(), b"someone else's file")
        self.assertEqual(json.loads(log.getvalue())["status"], "failed")
        item.part.write_bytes(data + b"x")
        with self.assertRaisesRegex(ValueError, "Invalid partial file"):
            install._transfer(item)

    def test_install_events_and_mapping_publish_exact_receipts(self):
        build = self.pin(b"receipt")
        artifact, = build().required
        self.http.side_effect = [response(b"receipt")]
        event = mock.Mock()
        result = install.install(build, self.home, event)
        event.assert_called_once_with(install=artifact.info["id"], download_bytes=7)
        self.assertEqual(result["downloaded_bytes"], 7)
        row, = (self.home / install.LOG).read_text().splitlines()
        receipt = json.loads(row)
        self.assertEqual({key: receipt[key] for key in ("id", "path", "bytes", "status")}, {
            "id": artifact.info["id"], "path": "models/test/asset.bin", "bytes": 7, "status": "verified",
        })

    def test_disabled_downloads_report_the_documented_error(self):
        import setup_settings

        setup_settings.store(["downloads=no", "model_storage_gb=1"], self.home, by="user")
        inventory = self.pin(b"pinned")(deep=True)
        with mock.patch.object(install, "Plan", return_value=inventory):
            result = self.cli("install", "--component", "sdxl.base", ok=False)
        self.assertEqual(result["code"], "downloads_disabled")
        self.assertEqual(result["fix_cmd"], "./art setup")
        self.assertEqual(result["action"], "ask_user")
        self.http.assert_not_called()

    def test_segmenter_copies_keep_distinct_inventory_ids(self):
        plan = self.cli("models", "--plan", "maskparts")
        items = [row for row in plan["models"] if row["group"].startswith("sam2.1-hiera-")]
        self.assertEqual(len({row["id"] for row in items}), len(items))
        for variant in ("small", "tiny"):
            group = "sam2.1-hiera-" + variant
            selected = [row for row in items if row["group"] == group]
            self.assertTrue(selected)
            self.assertTrue(all(row.get("optional", False) == (variant == "tiny") for row in selected))
        self.http.assert_not_called()

    def test_explicit_choices_and_run_fix(self):
        for goal, choice, expected in [
            ("prop", {**SDXL, "prompt": "etching"}, "sdxl.base"),
            ("voice", {"voice": "af_bella", "text": "Daybreak."}, "kokoro.af_bella"),
            ("voice", {"engine": "qwen", "text": "Bonjour."}, "qwen-tts.model.safetensors"),
            ("mesh", {"material": "clay", "matte": "alpha", "input": "$image"}, "trellis2.int8"),
        ]:
            if goal in held.names():
                continue
            job = json.dumps({"goal": goal, **choice})
            info = self.cli("models", "--job", job)
            self.assertTrue(all(not i.get("optional") for i in info["models"]))
            ids = {i["id"] for i in info["models"]}
            self.assertIn(expected, ids)
            self.assertFalse(ids & {"trellis2.texture-vae", "birefnet", "kokoro.af_heart"})
            if goal != "mesh":
                fail = self.cli("run", job, ok=False)
                self.assertEqual(fail["download_bytes"], info["download_bytes"])
                self.assertTrue(fail["fix_cmd"].startswith("./art install --component "))
                self.assertEqual(set(fail["fix_cmd"].split()[3:]), ids)
        profile = self.cli("models", "--plan", "portrait", "--model", "sdxl")
        self.assertEqual([i["id"] for i in profile["models"] if not i.get("optional")], ["sdxl.base"])
        self.assertFalse((self.home / "output").exists())
        self.http.assert_not_called()

    def test_doctor_preflight_matches_preview(self):
        expected = self.cli("models", "--plan", "prop")
        gpu = {"devices": [{"id": "cuda:0", "name": "GPU", "type": "cuda", "vram_mib": 16384, "free_mib": 16000}]}
        with (mock.patch.object(main, "api", side_effect=ConnectionRefusedError()),
              mock.patch.object(main, "hardware_info", return_value=gpu)):
            report = self.cli("doctor", "--plan", "prop", "--full", ok=False)
        fail = self.cli("run", json.dumps({"goal": "prop", "prompt": "ceramic vase", **KLEIN}), ok=False)
        self.assertEqual(report["fix_cmd"], "./art install prop")
        self.assertEqual(fail["fix_cmd"], report["fix_cmd"])
        self.assertIn(str(expected["download_bytes"]), fail["error"])
        for field in ("models", "tools", "disk_bytes", "download_bytes"):
            self.assertEqual(report["install_plan"][field], expected[field])
        self.http.assert_not_called()

    def pin(self, payload, name="models/test/asset.bin", revision="a" * 40):
        row = {"group": "test", "path": name, "sha256": hashlib.sha256(payload).hexdigest(),
               "bytes": len(payload), "url": f"https://huggingface.co/test/tiny/resolve/{revision}/file",
               "license": "fixture"}
        db = Registry([row], self.ledger)
        component, = db.by_id

        def build(deep=False):
            return install.Plan(self.home, db, [], main.missing_packages, components=[component], deep=deep)

        return build

    def test_one_pinned_file_comes_out_of_a_pinned_zip(self):
        import zipfile
        model, buffer = b"model bytes", io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("release/end2end.onnx", model)
            archive.writestr("release/readme.txt", "not wanted")
        packed = buffer.getvalue()
        row = {"group": "test", "path": "models/test/pose.onnx", "sha256": hashlib.sha256(model).hexdigest(),
               "bytes": len(model), "license": "fixture",
               "url": "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/pose_20230206.zip",
               "archive": {"member": "release/end2end.onnx", "sha256": hashlib.sha256(packed).hexdigest(), "bytes": len(packed)}}

        def plan(deep=False):
            db = Registry([row], self.ledger)
            return install.Plan(self.home, db, [], main.missing_packages, components=list(db.by_id), deep=deep)

        folder = self.home / "models/test"
        self.assertEqual(plan().download, len(packed))
        self.http.side_effect = lambda *args, **kw: response(packed, 200)
        row["sha256"] = "0" * 64
        with self.assertRaisesRegex(RuntimeError, "differs from its pin"):
            install.install(plan, self.home, mock.Mock(), register=False)
        self.assertFalse((folder / "pose.onnx").exists())
        row["sha256"] = hashlib.sha256(model).hexdigest()
        other = self.home / "other.txt"
        other.write_text("mine")
        (folder / "pose.onnx.partial").symlink_to(other)
        install.install(plan, self.home, mock.Mock(), register=False)
        self.assertEqual(other.read_text(), "mine")
        self.assertEqual([p.name for p in folder.iterdir()], ["pose.onnx"])
        self.assertEqual((folder / "pose.onnx").read_bytes(), model)
        self.assertTrue(plan().report()["ready"])

    def test_a_model_trained_here_says_so_and_the_public_ones_install(self):
        step = {"kind": "layeredge", "id": "e", "input": "$a", "mask": "$m"}
        import segment
        with mock.patch.object(segment, "_model_roots", return_value=[self.home / "models"]):
            plan = install.Plan(self.home, self.db, [step], lambda p: [])
        self.assertEqual({i.info["group"] for i in plan.required}, {"vitmatte_base"})
        light = install.Plan(self.home, self.db, [{"kind": "light_split", "id": "l", "input": "$a", "engine": "marigold"}], lambda p: [])
        big = max(light.required, key=lambda i: i.row["bytes"])
        self.assertEqual((big.info["group"], big.info["commercial_use"]), ("marigold", "conditional"))
        for name in ("vitmatte_base", "sdxl-inpaint", "xinsir-union-promax", "rtmpose-ap10k"):
            files = install.Plan(self.home, self.db, [], lambda p: [], components=[name]).required
            self.assertTrue(files and all(i.url for i in files), name)

    def archive(self, entries, *, link=None):
        import tarfile
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
            for name, data in entries.items():
                info = tarfile.TarInfo("pkg-0123/" + name)
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
            if link:
                info = tarfile.TarInfo("pkg-0123/" + link[0])
                info.type, info.linkname = tarfile.SYMTYPE, link[1]
                tar.addfile(info)
        return buffer.getvalue()

    def archive_pin(self, payload, members=("pkg/", "LICENSE")):
        url = "https://codeload.github.com/org/pkg/tar.gz/" + "c" * 40
        row = {"group": "code", "path": "models/pkg/code/pkg.tar.gz", "sha256": hashlib.sha256(payload).hexdigest(),
               "bytes": len(payload), "url": url, "license": "fixture",
               "extract": {"to": "packages/pkg", "format": "tar.gz", "strip": 1, "members": list(members)}}
        db = Registry([row], self.ledger)
        component, = db.by_id
        return lambda deep=False: install.Plan(self.home, db, [], main.missing_packages, components=[component],
                                               deep=deep)

    def test_code_archive_extracts_named_members_once_with_a_receipt(self):
        payload = self.archive({"pkg/__init__.py": b"x = 1\n", "pkg/assets/vocab.txt.gz": b"v",
                                "LICENSE": b"terms", "tests/test_pkg.py": b"skip", "setup.py": b"skip"})
        build = self.archive_pin(payload)
        item, = build().required
        self.assertEqual((item.state, item.info["extract"]), ("missing", "packages/pkg"))
        self.http.side_effect = [response(payload)]
        self.apply(build)
        dest = self.home / "packages/pkg"
        self.assertEqual((dest / "pkg/__init__.py").read_bytes(), b"x = 1\n")
        self.assertEqual(sorted(p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file()),
                         [install.RECEIPT, "LICENSE", "pkg/__init__.py", "pkg/assets/vocab.txt.gz"])
        self.assertEqual(build().required[0].state, "present")
        self.assertEqual(self.apply(build)["installed"], [])
        self.assertEqual(self.http.call_count, 1)
        # A downloaded archive whose folder was removed is extracted again without a download.
        import shutil
        import setup_settings

        setup_settings.store(["downloads=no", "model_storage_gb=0"], self.home, by="user")
        shutil.rmtree(dest)
        item, = build().required
        self.assertEqual((item.state, item.download), ("missing", 0))
        self.assertTrue(install.dry_run(build(deep=True))["ok"])
        self.apply(build)
        self.assertTrue((dest / "LICENSE").is_file())
        self.assertEqual(self.http.call_count, 1)
        log = [json.loads(line) for line in (self.home / install.LOG).read_text().splitlines()]
        self.assertEqual([r.get("unpacked") for r in log if "unpacked" in r], ["packages/pkg", "packages/pkg"])

    def test_code_archive_refuses_links_missing_members_and_an_unreceipted_folder(self):
        cases = ((self.archive({"pkg/a.py": b"a", "LICENSE": b"t"}, link=("pkg/evil", "/etc/passwd")), "Refusing"),
                 (self.archive({"pkg/a.py": b"a"}), "lacks LICENSE"))
        for payload, message in cases:
            build = self.archive_pin(payload)
            self.http.side_effect = [response(payload)]
            with self.assertRaisesRegex(ValueError, message):
                self.apply(build)
            self.assertFalse((self.home / "packages/pkg").exists())
            self.assertEqual([p.name for p in (self.home / "packages").iterdir()], [])
            (self.home / "models/pkg/code/pkg.tar.gz").unlink()
        payload = self.archive({"pkg/a.py": b"a", "LICENSE": b"t"})
        (self.home / "packages/pkg").mkdir(parents=True)
        build = self.archive_pin(payload)
        self.http.side_effect = [response(payload)]
        with self.assertRaisesRegex(ValueError, "existing folder preserved"):
            self.apply(build)
        self.assertEqual(list((self.home / "packages/pkg").iterdir()), [])
        self.assertEqual(build().required[0].state, "changed")

    def test_a_library_wheel_is_unpacked_and_counts_as_missing_until_then(self):
        import setup_settings
        import zipfile

        def wheel(*extra):
            buffer = io.BytesIO()
            with zipfile.ZipFile(buffer, "w") as z:
                for name, data in (("nobg/__init__.py", "x = 1\n"), ("nobg-0.3.2.dist-info/RECORD", ""), *extra):
                    z.writestr(name, data)
            return buffer.getvalue()

        name, lib = "packages/altvisual/nobg-0.3.2-py3-none-any.whl", self.home / "packages/altvisual/lib"
        payload = wheel()
        build = self.pin(payload, name)
        self.http.side_effect = [response(payload)]
        self.apply(build)
        self.assertEqual((lib / "nobg/__init__.py").read_text(), "x = 1\n")
        self.assertEqual(build().required[0].state, "present")
        self.assertEqual(self.apply(build)["installed"], [])
        # An install that only has the wheel is told so, and unpacks it without a download.
        setup_settings.store(["downloads=no", "model_storage_gb=0"], self.home, by="user")
        import shutil
        shutil.rmtree(lib)
        item, = build().required
        self.assertEqual((item.state, item.download), ("missing", 0))
        self.apply(build)
        self.assertTrue((lib / "nobg-0.3.2.dist-info/RECORD").is_file())
        self.assertEqual(self.http.call_count, 1)
        # Unpacked by hand without the metadata folder: all files are there, so it counts and nothing is touched.
        shutil.rmtree(lib / "nobg-0.3.2.dist-info")
        self.assertEqual((build().required[0].state, self.apply(build)["installed"]), ("present", []))
        # Unpacking that stopped half way is finished.
        (lib / "nobg/__init__.py").write_text("x =")
        self.assertEqual(build().required[0].state, "missing")
        self.apply(build)
        self.assertEqual((lib / "nobg/__init__.py").read_text(), "x = 1\n")
        self.assertEqual(sorted(p.name for p in lib.parent.iterdir()), ["lib", Path(name).name])
        shutil.rmtree(lib / "nobg-0.3.2.dist-info")
        # A folder nobody can vouch for stays as it is.
        (lib / "nobg/__init__.py").write_text("x = 12345\n")
        with self.assertRaisesRegex(ValueError, "existing folder preserved"):
            self.apply(build)
        self.assertEqual([p.name for p in lib.iterdir()], ["nobg"])
        # Wheels that are read as they are need no folder.
        self.assertIsNone(install._wheel_info("packages/moss/ftfy-6.3.1-py3-none-any.whl"))

    def test_wheel_receipt_does_not_hide_missing_code_or_links(self):
        import zipfile
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as z:
            z.writestr("nobg/main.py", "pass")
            z.writestr("nobg-1.dist-info/RECORD", "")
        payload = buffer.getvalue()
        build = self.pin(payload, "packages/altvisual/nobg-1-py3-none-any.whl")
        self.http.side_effect = [response(payload)]
        self.apply(build)
        code = self.home / "packages/altvisual/lib/nobg/main.py"
        code.unlink()
        self.assertEqual(build().required[0].state, "missing")
        self.apply(build)
        self.assertEqual(code.read_bytes(), b"pass")
        outside = self.home / "other.py"
        code.rename(outside)
        code.symlink_to(outside)
        with self.assertRaisesRegex(ValueError, "existing folder preserved"):
            self.apply(build)
        self.assertTrue(code.is_symlink())

    def test_interrupted_wheel_preserves_unrelated_cache_contents(self):
        package = self.home / "lib/pkg"
        cache = package / "__pycache__"
        cache.mkdir(parents=True)
        (cache / "notes.txt").write_text("keep")
        self.assertFalse(install._broken_off(package, self.home / "stage/pkg"))

    def test_a_library_wheel_with_an_outside_path_is_refused(self):
        import zipfile
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as z:
            z.writestr("nobg-0.3.2.dist-info/RECORD", "")
            z.writestr("../evil.py", "x")
        build = self.pin(buffer.getvalue(), "packages/altvisual/nobg-0.3.2-py3-none-any.whl")
        self.http.side_effect = [response(buffer.getvalue())]
        with self.assertRaisesRegex(ValueError, "Refusing wheel member"):
            self.apply(build)
        self.assertEqual([p.name for p in (self.home / "packages/altvisual").iterdir()],
                         ["nobg-0.3.2-py3-none-any.whl"])

    def test_segment_installs_the_text_prompted_engines(self):
        steps = install.defaults(["segment"])
        rows = install.steer.dependencies(steps, self.db.rows)["files"]
        self.assertEqual({r["group"] for r in rows}, {"sam3"})
        self.assertIn("packages/sam3", {r.get("extract", {}).get("to") for r in rows})
        self.assertTrue(any(r["path"].endswith("sam3.safetensors") for r in rows))
        variants = install.steer.dependencies(list(install.alternatives(steps)), self.db.rows)["files"]
        self.assertIn("florence-2-large-ft", {r["group"] for r in variants})
        for row in rows + variants:
            self.assertRegex(install.source(self.db, row), install.PIN)
            self.assertFalse(row["path"].endswith((".pt", ".pth", ".ckpt", ".bin")))

    def test_a_locked_group_name_installs_every_file_of_the_group(self):
        rows = [{"group": "encoder", "path": f"models/encoder/{n}", "sha256": hashlib.sha256(n.encode()).hexdigest(),
                 "bytes": len(n), "url": f"https://huggingface.co/test/enc/resolve/{'b' * 40}/{n}", "license": "fixture"}
                for n in ("model.bin", "config.json")]
        db = Registry(rows, self.ledger)
        plan = install.Plan(self.home, db, [], main.missing_packages, components=["encoder"])
        self.assertEqual(sorted(i.row["path"] for i in plan.required), sorted(r["path"] for r in rows))
        with self.assertRaisesRegex(ValueError, "Unknown component"):
            install.Plan(self.home, db, [], main.missing_packages, components=["nope"])
        self.http.assert_not_called()

    def test_siglip_match_weights_are_locked_with_reviewed_terms(self):
        db = Registry()
        rows = db.groups["siglip-so400m"]
        import tune_metrics
        folder = tune_metrics.siglip_constants()["model_dir"]
        self.assertIn(folder + "/model.safetensors", {r["path"] for r in rows})
        self.assertTrue(all(r["path"].startswith(folder + "/") and "/resolve/" in r["url"] for r in rows))
        self.assertTrue(all(db.by_path[r["path"]]["license"] == "apache-2.0" for r in rows))

    def apply(self, build):
        return install.install(build, self.home, mock.Mock())

    def test_pinned_download_requires_one_time_confirmation(self):
        import setup_settings
        from model_fetch import FetchPolicyError

        setup_settings.store(["downloads=ask_each_time", "model_storage_gb=1"], self.home, by="user")
        payload = b"pinned"
        build = self.pin(payload)
        event = mock.Mock()
        self.http.side_effect = [response(payload)]
        with self.assertRaises(FetchPolicyError) as refused:
            install.install(build, self.home, event)
        self.assertEqual(refused.exception.code, "confirm_download")
        self.assertEqual(refused.exception.confirm_flag, "--user-confirmed")
        self.http.assert_not_called()
        result = install.install(build, self.home, event, user_confirmed=True)
        self.assertEqual(result["downloaded_bytes"], len(payload))
        self.assertTrue(install.install(build, self.home, event)["ready"])
        self.http.assert_called_once()

    def test_install_checks_free_bytes_at_the_download_destination(self):
        models = self.home / "models"
        models.mkdir()
        build = self.pin(b"pinned")
        for root_free, model_free, ok in ((100, 1, False), (1, 100, True)):
            def disk_usage(path):
                return mock.Mock(free=model_free if path == models else root_free)

            with self.subTest(root_free=root_free, model_free=model_free), \
                    mock.patch.object(install.shutil, "disk_usage", side_effect=disk_usage):
                report = install.dry_run(build())
                self.assertEqual(report["ok"], ok, report)
                if not ok:
                    self.assertEqual(report["storage_error"]["free_bytes"], model_free)
                    self.assertEqual(report["storage_error"]["additional_free_bytes"], 5)

    def test_staged_inventory_and_install_share_one_verified_original(self):
        (self.home / "comfyui").mkdir()
        (self.home / "comfyui/main.py").touch()
        extra = self.home / "staged/models"
        name = "models/family/new.bin"
        src = extra / "family/new.bin"
        src.parent.mkdir(parents=True)
        src.write_bytes(b"pinned")
        build = self.pin(b"pinned", "comfyui/" + name)
        sha = hashlib.sha256(b"pinned").hexdigest()
        with mock.patch.dict(os.environ, ARTPIPE_EXTRA_MODELS=str(extra),
                             ARTPIPE_STAGED_PINS=json.dumps({name: sha})):
            report = self.apply(build)
            self.assertTrue(report["ready"])
            self.assertEqual(report["downloaded_bytes"], 0)
            self.assertFalse((self.home / name).exists())
            self.assertEqual(report["models"][0]["storage_path"], str(src))
            with mock.patch.dict(os.environ, ARTPIPE_STAGED_PINS="{}"):
                self.assertFalse(build().report()["ready"])
                alias = self.home / "comfyui" / name
                alias.parent.mkdir(parents=True)
                alias.hardlink_to(src)
                self.assertEqual(build().report()["models"][0]["storage"], "staged")
                src.write_bytes(b"edited")
                self.assertFalse(build(deep=True).report()["ready"])
        self.http.assert_not_called()

    def test_resumes_and_verifies_existing_files(self):
        for length, offset, code in ((9, 0, 200), (23, 4, 206), (64, 16, 200), (77, 77, None)):
            data = bytes(range(length))
            build = self.pin(data, f"models/fixture/{length}")
            item, = build().required
            item.part.parent.mkdir(exist_ok=True, parents=True)
            item.part.write_bytes(data[:offset])
            self.assertEqual(build().download, length - offset)
            self.http.reset_mock()
            self.http.side_effect = [response(data[offset:] if code == 206 else data, code,
                                              f"bytes {offset}-{length - 1}/{length}")] if code else []
            installed = self.apply(build)
            self.assertEqual(installed["downloaded_bytes"], length if code == 200 else length - offset)
            self.assertEqual(item.path.read_bytes(), data)
            self.assertFalse(item.part.exists())
            if code and offset:
                self.assertEqual(self.http.call_args.args[0].get_header("Range"), f"bytes={offset}-")
            self.assertEqual(self.apply(build)["installed"], [])
            self.assertEqual(self.http.call_count, int(bool(code)))
            item.path.write_bytes(data[::-1])
            with self.assertRaisesRegex(RuntimeError, "digest mismatch"):
                self.apply(build)
            self.assertEqual(item.path.read_bytes(), data[::-1])
        log = [json.loads(line) for line in (self.home / install.LOG).read_text().splitlines()]
        self.assertEqual(len(log), 4)
        self.assertTrue(all(i["status"] == "verified" and i["source"] and i["license"] == "fixture" for i in log))

    def test_failed_transfers_never_publish(self):
        build = self.pin(b"abcdef")
        item, = build().required
        self.http.side_effect = [response(b"abc"), response(b"def", 206, "bytes 2-4/6"),
                                 response(b"!!!", 206, "bytes 3-5/6"), response(b"abcdefg")]
        for message in ("Incomplete", "Content-Range", "SHA-256", "exceeds"):
            with self.assertRaisesRegex(RuntimeError, message):
                self.apply(build)
            self.assertFalse(item.path.exists())
        self.assertTrue(all(json.loads(i)["status"] == "failed" for i in
                            (self.home / install.LOG).read_text().splitlines()))

    def test_no_implicit_download_or_external_write(self):
        with self.assertRaisesRegex(RuntimeError, "local model"):
            self.apply(self.pin(b"pin", revision="main"))
        with mock.patch.object(install.shutil, "disk_usage", return_value=mock.Mock(free=1)):
            with self.assertRaisesRegex(RuntimeError, "free"):
                self.apply(self.pin(b"xyz"))
        with self.assertRaisesRegex(ValueError, "Invalid install target"):
            self.apply(self.pin(b"pin", "output/source"))
        with self.assertRaisesRegex(ValueError, "Invalid model path"):
            self.pin(b"pin", "models/../source")
        self.http.assert_not_called()

    def test_existing_aliases_are_read_only(self):
        store = self.home / "models"
        loaders = self.home / "comfyui/models"
        shared = store / "ip_adapter"
        shared.mkdir(parents=True)
        loaders.mkdir(parents=True)
        try:
            (loaders / "ipadapter").symlink_to(shared, target_is_directory=True)
        except OSError as exc:
            self.skipTest(str(exc))
        (shared / "alias.blob").write_bytes(b"original")
        (shared / "alias").symlink_to("alias.blob")
        build = self.pin(b"original", "comfyui/models/ipadapter/alias")
        self.assertEqual(self.apply(build)["installed"], [])
        self.assertEqual(build().download, 0)
        self.assertFalse((store / "ipadapter").exists())
        self.assertTrue((shared / "alias").is_symlink())
        self.http.assert_not_called()

    def test_all_locked_sources_are_pinned(self):
        for revision in ("main", "v1.2.3", "a" * 39, "f" * 41):
            self.assertIsNone(install.PIN.fullmatch(f"https://raw.githubusercontent.com/org/project/{revision}/file"))
        for row in self.db.rows:
            if install.file_stage(row):  # these files come with a setup stage, not a download
                self.assertIsNone(install.source(self.db, row))
            else:
                self.assertRegex(install.source(self.db, row), install.PIN)
        self.assertIsNone(install.source(self.db, {**self.db.rows[0], "path": "models/private"}))

    def test_every_kind_and_option_names_a_command_that_installs_it(self):
        """On an empty machine nothing may end in "ask the owner" when a pin exists."""
        lock = json.loads((ROOT / "setup.lock.json").read_text())
        stages = {"comfy", *setup_runtime.standalone(lock), *lock["environments"]}
        import segment
        self.enterContext(mock.patch.object(segment, "_model_roots", return_value=[self.home / "models"]))
        for kind in held.offered([*install.steer.FLOWS, *install.contract.FIELDS]):
            steps = install.defaults([kind])
            for variant in [steps, *([step] for step in install.alternatives(steps))]:
                plan = install.Plan(self.home, self.db, variant, lambda packages: list(packages))
                with self.subTest(kind=kind, step=variant[0]):
                    self.assertEqual([i.row["path"] for i in plan.required if i.unavailable], [])
                    # Files a block loads by itself need a pinned source too, not only a hint where they came from.
                    self.assertEqual([need["model"] for need in plan.model_needs if "fix_cmd" not in need], [])
                    self.assertEqual([name for name in plan.missing_tools
                                      if name not in install.SYSTEM and not install.setup_stage(name, plan.req)], [])
                    self.assertLessEqual(set(plan.setup_stages), stages)
                    # The comfy stage installs exactly its pinned requirements. Anything else needs its own.
                    self.assertEqual([name for name in plan.missing_tools if name.lower() == "pyopencolorio"
                                      and install.setup_stage(name, plan.req) == "comfy"], [])
                    self.assertEqual(len(plan.setup_stages), len(set(plan.setup_stages)))
                    if [name for name in plan.problems if name not in install.SYSTEM]:
                        self.assertTrue(plan.fix())

    @unittest.skipUnless(sys.platform.startswith("linux"), "bubblewrap is the Linux work area")
    def test_workbench_names_bubblewrap_as_a_system_package(self):
        with mock.patch.object(paths, "find_command", return_value=None):
            for kind in ("delivery3d", "finish3d"):
                with self.subTest(kind=kind):
                    plan = install.Plan(self.home, self.db, install.defaults([kind]), lambda packages: [])
                    report = plan.report()
                    tool = next(row for row in report["tools"] if row["id"] == "bwrap")
                    self.assertEqual((tool["state"], tool["provider"]), ("missing", "system"))
                    self.assertIn("bubblewrap", report["system_packages"])

    def test_scripted_build_preview_matches_doctor_for_missing_cad_python(self):
        from workbench import closed

        def check(engine, *, missing):
            job = json.dumps({"goal": "build3d", "mode": "script", "engine": engine,
                              "script": "tools/artpipe/workbench/inside/quads.py"})
            doctor = self.cli("doctor", "--job", job, ok=not missing)
            preview = self.cli("install", "--dry-run", "--job", job)
            row, = doctor["runnability"]
            if missing:
                self.assertEqual(row["verdict"], "never")
                self.assertIn("CAD Python is missing", row["reason"])
            self.assertIs(preview["ready"], not missing, preview)
            expected = [{"step": row["id"], "detail": row["reason"]}] if missing else []
            self.assertEqual(preview.get("advice", []), expected)
            self.assertEqual(preview["downloaded_bytes"], 0)
            self.assertNotIn("setup_fix_cmd", preview)

        override = self.home / "custom cad/python.exe"
        with mock.patch.object(paths, "runtime_home", self.home), \
                mock.patch.object(paths, "find_command", return_value="bwrap"), \
                mock.patch.object(install.capacity, "blender_available", return_value=True), \
                mock.patch.object(install.capacity, "blender_command", return_value=["blender"]):
            for platform, python, configured in (
                ("linux", self.home / "packages/cad/.venv/bin/python", sys.executable),
                ("win32", self.home / "packages/cad/.venv/Scripts/python.exe", ""),
                ("win32", override, str(override)),
            ):
                with self.subTest(platform=platform, override=bool(configured)), \
                        mock.patch.object(closed, "sys", mock.Mock(wraps=sys, platform=platform)), \
                        mock.patch.object(workbench_jobs, "sys", mock.Mock(wraps=sys, platform=platform)), \
                        mock.patch.dict(os.environ, {"ARTPIPE_CAD_PYTHON": configured}):
                    check("cad", missing=True)
                    check("blender", missing=False)
                    python.parent.mkdir(parents=True, exist_ok=True)
                    python.touch()
                    check("cad", missing=False)

    def test_audioqa_announces_its_speech_and_prompt_models_before_the_run(self):
        def files(**options):
            step = {"kind": "audioqa", "id": "qa", "input": "$clip", **options}
            plan = install.Plan(self.home, self.db, [step], lambda packages: [])
            return {i.row["path"].split("/")[2] for i in plan.required}, plan.fix() or ""

        self.assertEqual(files()[0], set())
        speech, command = files(text="Ready.")
        self.assertIn("faster-whisper-large-v3-turbo", speech)
        self.assertIn("faster-whisper-large-v3-turbo", command)
        prompt, command = files(prompt="Rain on tin")
        self.assertEqual(prompt, {"clap-general"})
        self.assertEqual(command, "./art install --component clap-general")

    def test_blocks_announce_the_models_and_tools_they_load_at_run_time(self):
        def wanted(kind, **options):
            step = {**install.defaults([kind])[0], **options}
            plan = install.Plan(self.home, self.db, [step], lambda packages: [])
            self.assertTrue(plan.fix() or plan.report()["ready"])
            return {i.info["group"] for i in plan.required} | set(plan.setup_stages)

        with mock.patch.object(paths, "find_command", return_value=None):
            self.assertIn("sam3", wanted("layerfind"))
            self.assertLessEqual({"sam3", "depth-v2-small", "FeyNobg"}, wanted("layerise", profile="coarse"))
            self.assertLessEqual({"sam3", "depth-v2-small", "edit"}, wanted("layerise"))
            self.assertNotIn("FeyNobg", wanted("layerise"))      # rounds need no matting model
            for there in (False, True):     # a model on disk is still named, so that its file is checked against its pin
                with mock.patch.object(main.profiles, "installed", return_value=there):
                    self.assertIn("edit", wanted("layerise"))
                    self.assertIn("edit", wanted("layerfill"))
                    self.assertNotIn("edit", wanted("layerfill", engine="cpu"))
                    self.assertNotIn("edit", wanted("layerise", fill="cpu"))
            self.assertIn("depth-v2-small", wanted("layerise", depth=False))      # layers always use depth
            self.assertEqual(wanted("textblock"), {"ppocr-v5", "fastdiag-ocr"})
            self.assertEqual(wanted("textblock", engine="ppocr"), {"fastdiag-ocr"})
            self.assertEqual(wanted("textblock", mode="remove"), {"ppocr-v5", "fastdiag-ocr", "lama-onnx"})
            self.assertEqual(wanted("textblock", mode="remove", fill="cpu"), {"ppocr-v5", "fastdiag-ocr"})
            self.assertEqual(wanted("textblock", mode="remove", mark_boxes=[[1, 1, 9, 9]]), {"lama-onnx"})
            self.assertEqual(wanted("textblock", engine="florence2"), {"florence-2-large-ft"})
            self.assertEqual(wanted("relight"), {"depth-v2-small"})
            self.assertEqual(wanted("relight", depth="$depth"), set())
            self.assertLessEqual({"resvg", "vtracer"}, wanted("vectorise"))

    def test_install_names_the_painting_model_of_layerfill_on_an_empty_folder(self):
        import registry
        klein, base = "flux-2-klein-4b-fp8.safetensors", "flux-2-klein-base-4b"
        step = install.defaults(["layerfill"])[0]
        again = {**step, "proposals": "@first/proposals.json", "choose": "a1"}

        def files(step):
            plan = install.Plan(self.home, self.db, [step], lambda packages: [])
            return " ".join(Path(i.row["path"]).name for i in plan.required), plan.report()["ready"]

        for case in (step, {**step, "edit_model": "klein-4b"},
                     registry.FillResume(again, {"kind": "layerfill", "edit_model": None, "seed": 1}, (1, 1), True)):
            named, ready = files(case)
            self.assertIn(klein, named)
            self.assertFalse(ready)
        self.assertIn(base, files({**step, "drafts": [{"edit_model": "klein-4b"}, {"edit_model": "klein-base-4b"}]})[0])
        self.assertIn(base, files(registry.FillResume(again, {"kind": "layerfill", "edit_model": "klein-base-4b", "seed": 1}, (1, 1), False, remaining=1))[0])
        self.assertEqual(files({**step, "engine": "cpu"})[0], "")

    def test_the_documented_default_cutout_engine_needs_the_same_files_as_none(self):
        def files(**options):
            step = {**install.defaults(["cutout"])[0], "id": "a", **options}
            main.profiles.bind(step)
            return {i.info["group"] for i in install.Plan(self.home, self.db, [step], lambda packages: []).required}

        self.assertTrue(files())
        self.assertEqual(files(engine="feynobg"), files())

    def test_a_missing_system_program_names_its_package(self):
        with mock.patch.object(paths, "find_command", return_value=None):
            plan = install.Plan(self.home, self.db, install.defaults(["accessibility"]), lambda packages: [])
        self.assertIn("package manager", plan.report()["system_packages"])
        self.assertIn("fontconfig", plan.report()["system_packages"])
        self.assertNotIn("fix_cmd", plan.report())
        with self.assertRaisesRegex(RuntimeError, "Missing fc-match.*fontconfig"):
            plan.require()

    def test_install_command_names_whole_groups_and_downloads_a_shared_file_per_path(self):
        db = self.db
        plan = install.Plan(self.home, db, [{"kind": "pixelicon", **registry.PLUGINS["pixelicon"]["example"]}],
                            lambda packages: [])
        with mock.patch.object(install, "defaults", return_value=[]):  # not a kind's default set
            command = plan.install_command()
        self.assertIn("siglip-base-patch16-224", command.split())
        again = install.Plan(self.home, db, [], lambda packages: [], components=command.split()[3:])
        self.assertEqual({i.row["path"] for i in again.required}, {i.row["path"] for i in plan.required})

    def test_doctor_uses_the_same_symbolic_install_command_in_a_mixed_job(self):
        steps = [*install.defaults(["symbolic"]), {"kind": "image", "id": "still", "engine": "sdxl",
                                                  "prompt": "A cup"}]
        artifact = install.Artifact

        def installed_except_soundfont(*args, **kwargs):
            item = artifact(*args, **kwargs)
            if item.row["group"] != "symbolic-soundfont":
                item.state, item.mapping = "present", False
                item.info["state"] = "present"
            return item

        with (mock.patch.object(install, "Artifact", side_effect=installed_except_soundfont),
              mock.patch.object(main, "api", side_effect=OSError("offline"))):
            report = main.doctor(False, steps)
        command = "./art install symbolic"
        self.assertEqual(report["fix_cmd"], command)
        self.assertTrue(any(f"To install synth=soundfont: {command}" in warning for warning in report["warnings"]))
        self.assertNotIn("./art install --component symbolic-soundfont", json.dumps(report))
        dry = self.cli("install", "symbolic", "--dry-run")
        self.assertEqual({row["group"] for row in dry["models"]}, {"symbolic-soundfont"})
        self.assertEqual(len(dry["models"]), 3)

    def test_new_comfy_model_folder_needs_restart_for_doctor_and_install(self):
        import comfy_env

        core = self.home / "comfyui"
        core.mkdir()
        (core / "main.py").touch()
        stats = {"system": {"comfyui_version": "fixture"}, "devices": []}
        responses = {"/system_stats": stats, "/object_info": {"FixtureLoader": {}},
                     "/queue": {"queue_running": [], "queue_pending": []}}
        for category in ("fixture-encoders", "fixture_matte", "fixture_depth", "fixture_motion"):
            with self.subTest(category=category):
                path = f"comfyui/models/{category}/tiny.safetensors"
                model = self.pin(b"xyz", path)
                inventory = model()
                inventory.req["nodes"] = {"FixtureLoader"}
                self.assertFalse((self.home / "models" / category).exists())
                config = json.loads(comfy_env._model_config(self.home, model_folders=[category]))
                self.assertEqual(config["artpipe"][category], f"models/{category}")
                with (mock.patch.object(install, "Plan", return_value=inventory),
                      mock.patch.object(main, "api", side_effect=lambda key, **_: responses[key]),
                      mock.patch.object(main, "diagnostic_hardware", return_value={"devices": []}),
                      mock.patch.object(comfy_env, "verify", return_value={"ok": True})):
                    doctor = main.compact_doctor(main.doctor(False))
                with mock.patch.object(comfy_env.socket, "create_connection"):
                    preview = install.dry_run(inventory)
                with mock.patch.object(comfy_env, "ensure_model_paths", side_effect=comfy_env.LiveServer("Live server")):
                    with self.assertRaises(RuntimeError) as error:
                        self.apply(model)
                for notice in (doctor["model_paths_restart"], preview["model_paths_restart"],
                               error.exception.model_paths_restart):
                    self.assertEqual(notice["folders"], [f"models/{category}"])
                    self.assertIn("startup", notice["detail"])
                    self.assertEqual(notice["stop_cmd"], "./art comfy stop")
                    self.assertEqual(notice["start_cmd"], "./art comfy start")
                self.assertEqual(error.exception.fix_cmd, "./art comfy stop")
                self.http.assert_not_called()
                with mock.patch.object(comfy_env.socket, "create_connection", side_effect=ConnectionRefusedError):
                    self.assertNotIn("model_paths_restart", install.dry_run(inventory))

    def test_mapping_via_comfyenv_only(self):
        folder = self.home / "comfyui"
        folder.mkdir()
        (folder / "main.py").touch()
        build = self.pin(b"xyz", "comfyui/models/vae/tiny")
        import comfy_env
        with mock.patch.object(comfy_env, "ensure_model_paths", side_effect=RuntimeError("server running")) as register_paths:
            with self.assertRaises(RuntimeError) as err:
                self.apply(build)
            self.assertEqual(err.exception.fix_cmd, install.MAPPING_FIX)
            self.http.assert_not_called()

            def register(root, *, apply, model_folders):
                self.assertTrue(apply)
                self.assertEqual(model_folders, ["vae"])
                config = b'{"artpipe":{"base_path":"..","vae":"models/vae"}}'
                (folder / "extra_model_paths.yaml").write_bytes(config)
                lock = {"extra_model_paths_sha256": hashlib.sha256(config).hexdigest()}
                (root / "comfyui.lock.json").write_text(json.dumps(lock))
                return {"ok": True, "write_model_paths": True, "snapshot": "fixture"}

            register_paths.side_effect = register
            self.http.side_effect = [response(b"xyz")]
            installed = self.apply(build)
            self.assertTrue(installed["ready"])
            self.assertEqual(installed["model_paths"], {"write_model_paths": True, "snapshot": "fixture"})
            self.assertFalse((folder / "models").exists())
            self.assertEqual(paths.loader_path(self.home, "comfyui/models/vae/tiny").read_bytes(), b"xyz")
            self.assertEqual(self.apply(build)["installed"], [])
            self.assertEqual(register_paths.call_count, 2)
            (folder / "extra_model_paths.yaml").write_text("{}")
            self.assertTrue(build().mapping)
            self.assertEqual(build().download, 0)
            # A matching digest alone must not enable a malformed search path.
            for invalid in (b"{", b"null", b"{}", b'{"artpipe":[]}', b'{"artpipe":{"base_path":".."}}'):
                with self.subTest(config=invalid):
                    (folder / "extra_model_paths.yaml").write_bytes(invalid)
                    lock = {"extra_model_paths_sha256": hashlib.sha256(invalid).hexdigest()}
                    (self.home / "comfyui.lock.json").write_text(json.dumps(lock))
                    self.assertIsNone(paths.shared_models(self.home, "vae"))

    def test_windows_fallback_from_guide(self):
        response = setup_windows.manual_steps()
        detail = "Automatic setup for this selection needs Windows x86-64."
        self.assertEqual({key: value for key, value in response.items() if key != "manual_steps"}, {
            "ok": False, "code": "manual_setup", "type": "urn:artpipe:manual_setup",
            "title": "Manual Windows setup", "error": detail, "detail": detail,
            "guide": "docs/artpipe/SETUP-WINDOWS.md",
        })
        guide = (ROOT / response["guide"]).read_text().splitlines()
        self.assertLessEqual(len(guide), 50)
        self.assertFalse(response["ok"])
        for cmd in ("Blender ZIP", "ARTPIPE_BLENDER"):
            self.assertTrue(any(cmd in line for line in response["manual_steps"]))
        self.assertTrue(all(any(line in row for row in guide) for line in response["manual_steps"]))

    def _stage_fake_unirig(self, folder_name):
        pkg = self.home / "packages" / folder_name
        py = pkg / ".venv/bin/python"
        py.parent.mkdir(parents=True, exist_ok=True)
        py.write_text("#!/bin/sh\n")
        ar = pkg / "src/src/model/unirig_ar.py"
        ar.parent.mkdir(parents=True, exist_ok=True)
        ar.write_text("# stub\n")
        site = pkg / ".venv/lib/python3.12/site-packages"
        for mod in ("torch", "torch_cluster", "transformers", "lightning", "trimesh"):
            init = site / mod / "__init__.py"
            init.parent.mkdir(parents=True, exist_ok=True)
            init.write_text("")

    def test_missing_step_tool_with_weights_present_reports_here_and_now_when_tool_present(self):
        import capacity
        import rigging

        ckpt = self.home / rigging.CHECKPOINT
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        ckpt.write_bytes(b"weights")
        self._stage_fake_unirig("unirig")
        host = {
            "devices": [{"name": "Example 8 GiB GPU", "type": "cuda", "vram_mib": 8192, "free_mib": 7710}],
            "device_resolution": {
                "ok": True,
                "device": {"id": "cuda:0", "name": "Example 8 GiB GPU", "type": "cuda", "vram_mib": 8192, "free_mib": 7710},
            },
            "ram_mib": 23552,
            "ram_available_mib": 20480,
        }
        step = {"id": "asset", "kind": "rig", "input": "input/ph.glb"}
        fake_pin = [{**rigging.pins()[0], "bytes": 7, "sha256": hashlib.sha256(b"weights").hexdigest()}, rigging.pins()[1]]
        with (mock.patch.object(rigging, "pins", return_value=fake_pin),
              mock.patch.object(capacity, "blender_available", return_value=True),
              mock.patch.object(capacity, "blender_command", return_value=["/usr/bin/blender"]),
              mock.patch.object(main, "diagnostic_hardware", return_value=host),
              mock.patch("host_info._physical_ram_mib",
                         side_effect=lambda available=False: host["ram_available_mib" if available else "ram_mib"]),
              mock.patch.object(main, "api", side_effect=ConnectionRefusedError("offline"))):
            missing = main.doctor(False, [step])
            self.assertFalse(missing["ok"])
            self.assertNotEqual(missing["runnability"][0]["verdict"], "now")
            self.assertEqual(missing["runnability"][0]["verdict"], "here")
            self.assertEqual(missing["runnability"][0]["reason"], "install required files or tools")
            self.assertEqual(missing["fix_cmd"], "./art setup --tools --stage unirig-cuda")

            self._stage_fake_unirig("unirig-cuda")
            ready = main.doctor(False, [step])
            self.assertTrue(ready["ok"], ready)
            self.assertEqual(ready["runnability"][0]["verdict"], "now")

    def test_missing_step_tool_with_weights_present_names_installed_cpu_way_in_doctor_and_run(self):
        import capacity
        import rigging

        ckpt = self.home / rigging.CHECKPOINT
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        ckpt.write_bytes(b"weights")
        self._stage_fake_unirig("unirig")
        host = {
            "devices": [{"name": "Example 8 GiB GPU", "type": "cuda", "vram_mib": 8192, "free_mib": 7710}],
            "device_resolution": {
                "ok": True,
                "device": {"id": "cuda:0", "name": "Example 8 GiB GPU", "type": "cuda", "vram_mib": 8192, "free_mib": 7710},
            },
            "ram_mib": 23552,
            "ram_available_mib": 20480,
        }
        step = {"id": "asset", "kind": "rig", "input": "input/ph.glb"}
        fake_pin = [{**rigging.pins()[0], "bytes": 7, "sha256": hashlib.sha256(b"weights").hexdigest()}, rigging.pins()[1]]
        with (mock.patch.object(rigging, "pins", return_value=fake_pin),
              mock.patch.object(capacity, "blender_available", return_value=True),
              mock.patch.object(capacity, "blender_command", return_value=["/usr/bin/blender"]),
              mock.patch.object(main, "diagnostic_hardware", return_value=host),
              mock.patch.object(main, "api", side_effect=ConnectionRefusedError("offline"))):
            report = main.doctor(False, [step])
            self.assertTrue(any("Installed ways you can name instead: device=cpu" in w for w in report.get("warnings", ())),
                            report.get("warnings"))
            plan = install.Plan(self.home, Registry(main.locks()), [step], main.missing_packages)
            with self.assertRaises(RuntimeError) as err:
                plan.require()
            self.assertIn("Installed ways you can name instead: device=cpu", str(err.exception))
            self.assertEqual(err.exception.fix_cmd, "./art setup --tools --stage unirig-cuda")

    def test_install_by_component_id_resolves_group_without_keyerror(self):
        for comp in ("sdxl.base", "birefnet"):
            with self.subTest(component=comp):
                dry = self.cli("install", "--dry-run", "--component", comp)
                self.assertTrue(dry["ok"], dry)
                self.assertEqual([row["id"] for row in dry["models"]], [comp])
        models = Registry(main.locks())
        held_id = next(
            (cid for cid, entry in models.by_id.items()
             if entry["path"] != main.held.SHARED
             and any(r["path"] == entry["path"] and r["group"] in main.held.MODELS for r in models.rows)),
            None,
        )
        if held_id:
            with mock.patch.dict(os.environ, {"ARTPIPE_THREE_D": "0"}):
                refused = self.cli("install", "--dry-run", "--component", held_id, ok=False)
            self.assertFalse(refused["ok"])
            self.assertNotEqual(refused.get("error"), "'group'")

    def test_doctor_does_not_list_present_comfyui_lock_as_missing_when_comfyui_uninstalled(self):
        import comfy_env
        steps = install.defaults(["image"])
        with (mock.patch.object(main, "api", side_effect=OSError("offline")),
              mock.patch.object(comfy_env, "verify",
                                return_value={"ok": False, "drift": {"inspection": "Missing Git installation: comfyui"}})):
            report = main.doctor(False, steps)
        self.assertIn("comfyui", report["missing_or_changed"])
        self.assertNotIn("comfyui.lock.json", report["missing_or_changed"])

    def test_cpu_tools_request_cli_stage_not_comfy(self):
        for kind in ("fx", "uisound", "voice", "spritesheet", "atlaspack", "audioloop"):
            with self.subTest(kind=kind):
                steps = install.defaults([kind])
                plan = install.Plan(self.home, self.db, steps, lambda pkgs: list(pkgs))
                self.assertIn("cli", plan.setup_stages)
                self.assertNotIn("comfy", plan.setup_stages)
                self.assertIn("--stage cli", plan.setup_command())
                self.assertNotIn("--stage comfy", plan.setup_command())
        (self.home / "comfyui").mkdir(exist_ok=True)
        (self.home / "comfyui/main.py").touch()
        plan = install.Plan(self.home, self.db, install.defaults(["fx"]), lambda pkgs: list(pkgs))
        self.assertIn("--stage comfy", plan.setup_command())        # the environment in use lacks something
        self.assertNotIn("cli", plan.setup_stages)
        (self.home / "comfyui/main.py").unlink()
        # A ComfyUI GPU job still asks for comfy only, not a duplicate cli stage.
        img_plan = install.Plan(self.home, self.db, install.defaults(["image"]), lambda pkgs: list(pkgs))
        self.assertIn("comfy", img_plan.setup_stages)
        self.assertNotIn("cli", img_plan.setup_stages)

