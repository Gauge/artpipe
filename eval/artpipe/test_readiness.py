"""`./art doctor` without a job: goals and one next command, never the whole catalogue as a download list."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import held  # noqa: E402
import main  # noqa: E402
import model_registry  # noqa: E402
import readiness  # noqa: E402
import setup_settings  # noqa: E402
import workbench_jobs  # noqa: E402

DEVICE = {"id": "cuda:0", "device": "cuda:0", "name": "fixture", "vram_mib": 16384, "free_mib": 16384}
CARD = {"devices": [DEVICE], "ram_mib": 65536, "ram_available_mib": 65536, "device_resolution": {"ok": True, "device": DEVICE}}
NONE = {"devices": [], "ram_mib": 65536, "ram_available_mib": 65536,
        "device_resolution": {"ok": False, "code": "no_gpu", "available_devices": []}}


class ReadinessTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name)
        self.enterContext(held.opened())

    def report(self, hardware, packages, info=(), answered=True):
        pinned = main.locks()
        found = readiness.goals(main.ROUTE, self.home, hardware, model_registry.Registry(pinned), pinned, packages)
        info = {"not_ok": [readiness.FILES, "too large for this disk"], "storage_error": {"detail": "too large for this disk"},
                "missing_or_changed": ["comfyui", "models/never/there.onnx"], **dict(info)}
        compact = {"ok": False, "fix_cmd": "./art install everything", "download_bytes": 740 * 10**9, **info}
        with mock.patch.object(setup_settings, "complete", return_value=answered):
            return readiness.overview(compact, info, found, self.home)

    def test_a_new_computer_hears_goals_and_one_command_but_no_download_list(self):
        new = self.report(CARD, list, answered=False)
        self.assertEqual((new["ok"], new["next"], new["fix_cmd"], new["ready"]), (False, "./art setup", "./art setup", ""))
        self.assertEqual(new["not_ok"], ["no goal is ready yet (see next)"])
        self.assertIn("image", new["needs_files"].split())
        self.assertFalse({"missing_or_changed", "download_bytes", "storage_error", "comfy_env"} & new.keys())
        self.assertLess(len(json.dumps(new)), 2200)
        self.assertEqual(self.report(CARD, list)["next"], "./art setup --tools --stage comfy")

    def test_without_a_card_the_small_stage_comes_next_and_pictures_are_named_as_impossible(self):
        report = self.report(NONE, list)
        self.assertEqual(report["next"], "./art setup --tools --stage cli")
        self.assertIn("image", report["cannot_run"].split())
        self.assertIn("fx", report["needs_files"].split())
        report = self.report(NONE, lambda names: [])
        self.assertIn("fx", report["ready"].split())
        self.assertEqual((report["ok"], report["next"]), (True, "./art route"))

    def test_real_trouble_is_still_reported(self):
        (self.home / "models").mkdir()
        (self.home / "models/changed.onnx").write_bytes(b"x")
        report = self.report(CARD, lambda names: [], {"missing_or_changed": ["models/changed.onnx", "models/never/there.onnx"]})
        self.assertEqual((report["ok"], report["missing_or_changed"], report["next"]),
                         (False, ["models/changed.onnx"], "./art doctor --full"))
        choose = {"code": "multi_gpu_unconfigured", "fix_cmd": "./art setup --set gpu_device=cuda:0 --by caller"}
        report = self.report(CARD, lambda names: [], {"device_error": choose, "missing_or_changed": ["gpu_device"]})
        self.assertEqual((report["ok"], report["next"], "missing_or_changed" in report), (False, choose["fix_cmd"], False))

    def test_the_whole_catalogue_comes_only_on_request(self):
        whole = {"ok": False, "not_ok": [readiness.FILES], "missing_or_changed": ["models/a.onnx"] * 400, "install_plan": {}}
        for words, short in ((["doctor"], True), (["doctor", "--full"], False)):
            out = io.StringIO()
            with (mock.patch.object(main, "doctor", return_value=dict(whole)), mock.patch.object(main, "diagnostic_hardware", return_value=CARD),
                  mock.patch.object(sys, "argv", ["art", *words]), contextlib.redirect_stdout(out)):
                main.cli()
            said = json.loads(out.getvalue())
            self.assertEqual(("summary" in said, len(said.get("missing_or_changed", ()))), (short, 0 if short else 400))


    def test_raw_photosheet_doctor_shows_child_card_requirements(self):
        step = {"id": "sheet", "kind": "photosheet", "photos": ["front.png", "back.png"], "seed": 17, "fill": 1}
        hardware = {**NONE, "device_resolution": main.host_info.resolve_device([])}
        with (mock.patch.object(main, "diagnostic_hardware", return_value=hardware),
              mock.patch.object(main, "api", side_effect=OSError("ComfyUI offline"))):
            report = main.compact_doctor(main.doctor(False, [step]))

        rows = {row["id"]: row for row in report["runnability"]}
        self.assertEqual(rows["sheet"]["vram_mib"], 0)
        self.assertEqual({key for key, row in rows.items() if row.get("parent") == "sheet"},
                         {"sheet/cutout", "sheet/reconstruct", "sheet/inpaint"})
        for key in ("sheet/reconstruct", "sheet/inpaint"):
            self.assertGreater(rows[key]["vram_mib"], 0)
            self.assertEqual(rows[key]["verdict"], "never")
        self.assertFalse(report["ok"])
        with_cutouts = {**step, "fill": 0, "cutouts": ["front-cut.png", "back-cut.png"]}
        _, children = readiness.with_photosheet_children([with_cutouts])
        self.assertEqual(set(children), {"sheet/reconstruct"})

    def test_delivery_picture_modes_require_opencv_before_dispatch(self):
        scratch = ROOT / "data/artpipe/tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        folder = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="delivery-deps-", dir=scratch)))
        model = folder / "model.glb"
        model.write_bytes(b"glTF")
        hardware = {**NONE, "device_resolution": main.host_info.resolve_device([])}
        modes = {
            "reduce": {"options": {"triangles": 12}},
            "pack": {},
            "bake": {"low": str(model)},
            "lod": {"options": {"triangles": [12], "distances": [1], "geometry_only": True}},
            "qualify": {"levels": [str(model)], "options": {"distances": [1]}},
        }
        with (mock.patch.object(main, "runtime_home", self.home),
              mock.patch.object(main, "diagnostic_hardware", return_value=hardware),
              mock.patch.object(main, "missing_packages", side_effect=lambda names: [n for n in names if n == "cv2"]),
              mock.patch("capacity.blender_available", return_value=True),
              mock.patch("capacity.blender_command", return_value=["blender"]),
              mock.patch("paths.find_command", return_value="bwrap")):
            for mode, fields in modes.items():
                with self.subTest(mode=mode):
                    step = {"kind": "delivery3d", "id": mode, "mode": mode, "model": str(model), **fields}
                    needs_cv2 = mode in {"lod", "qualify"}
                    planned = main.plan({"steps": [step]})
                    diagnosed = main.compact_doctor(main.doctor(False, [step]))
                    for report in (planned, diagnosed):
                        row, = report["runnability"]
                        self.assertEqual(row["verdict"], "here" if needs_cv2 else "now")
                    self.assertEqual(diagnosed.get("missing_or_changed", []), ["cv2"] if needs_cv2 else [])
                    self.assertEqual(diagnosed.get("setup_fix_cmd"),
                                     "./art setup --tools --stage cli" if needs_cv2 else None)

    def test_relief_plan_and_doctor_require_matplotlib_only_for_vector_text(self):
        scratch = ROOT / "data/artpipe/tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        folder = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="relief-deps-", dir=scratch)))
        model = folder / "model.glb"
        model.write_bytes(b"glTF")
        spec = folder / "spec with space.json"
        step = {"kind": "partedit", "mode": "relief", "id": "surface", "model": str(model), "spec": str(spec)}
        hardware = {**NONE, "device_resolution": main.host_info.resolve_device([])}

        with (mock.patch.object(main, "diagnostic_hardware", return_value=hardware),
              mock.patch.object(main, "missing_packages", side_effect=lambda names: [n for n in names if n == "matplotlib"])):
            for document, needs_text in (({"kind": "text"}, True),
                                         ({"features": [{"kind": "ornament"}, {"kind": "TeXT"}]}, True),
                                         ({"kind": "text", "features": [{"kind": "thread", "text": "annotation"}]}, False)):
                with self.subTest(document=document):
                    spec.write_text(json.dumps(document), encoding="utf-8-sig")
                    doc = {"steps": [step]}
                    for report in (main.plan(doc), main.compact_doctor(main.doctor(False, [step]))):
                        row, = report["runnability"]
                        self.assertEqual(row["verdict"], "here" if needs_text else "now")
                        self.assertEqual(report.get("missing_or_changed", []), ["matplotlib"] if needs_text else [])
                        self.assertNotIn("setup_fix_cmd", report)
                        self.assertEqual(report.get("fix_cmd"),
                                         workbench_jobs.relief_text_install_command() if needs_text else None)

            producer = {"kind": "partedit", "id": "before", "model": str(model), "part": "cover"}
            planned = main.plan({"steps": [producer, {**step, "spec": "@before/evidence.json"}]})
            self.assertEqual(planned["runnability"][1]["verdict"], "now")
            self.assertNotIn("fix_cmd", planned)


if __name__ == "__main__":
    unittest.main()
