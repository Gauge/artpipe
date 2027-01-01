"""Exercise the same order, answer and output names through the public CLI."""

import json
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

from eval.artpipe.test_workbench_part_edit import q
from workbench_run import short_answer


ROOT = Path(__file__).resolve().parents[2]


class WorkbenchJobTests(unittest.TestCase):
    def setUp(self):
        scratch = ROOT / "data/artpipe/tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        temp = tempfile.TemporaryDirectory(prefix="test-workbench-", dir=scratch)
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name)

    def art(self, *args, code=0):
        process = subprocess.run([str(ROOT / "art"), *args], cwd=ROOT, check=False, text=True,
                                 capture_output=True, env={**os.environ, "ARTPIPE_HOME": str(self.home),
                                                           "ARTPIPE_PYTHON": sys.executable,
                                                           "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
        self.assertEqual(process.returncode, code, process.stdout + process.stderr[-2000:])
        return json.loads(process.stdout)

    def model(self):
        model = self.home / "source.glb"
        q.write(model, {"body": q.block((12, 12, 4), (0, 0, 2)),
                        "cover": q.block((6, 6, 1), (0, 0, 5))})
        return model

    def cut_job(self, spec):
        from capabilities.fracture.plan import needs
        from paths import runtime_home

        library = Path(needs({})["commands"][0])
        if not library.is_file():
            self.skipTest("Plane cuts need the Manifold runtime")
        local = self.home / library.relative_to(runtime_home)
        local.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(library, local)
        order = self.home / "cut.json"
        order.write_text(json.dumps(spec))
        return {"kind": "partedit", "id": "split", "mode": "split", "by": "cut",
                "model": str(self.model()), "part": "body", "spec": str(order)}

    def test_refused_plane_cut_is_not_a_completed_edit(self):
        split = self.cut_job({"plane": {"at_mm": [0, 0, 2], "normal": [0, 0, 1]}})
        self.art("plan", json.dumps({"steps": [split]}), "--save", "cut")
        run = self.art("run", "cut", code=1)
        self.assertFalse(run["ok"])
        self.assertEqual(run["state"], "failed")
        self.assertNotIn("split", run["results"])
        folder = Path(run["manifest"]).parent
        dest = folder / "split"
        native = json.loads((dest / "workbench.log").read_text())
        self.assertEqual(native["status"], "not edited")
        self.assertEqual(json.loads((dest / "evidence.json").read_text()), native)
        self.assertFalse((dest / "model.glb").exists())
        answer = run["answers"]["split"]
        self.assertEqual(answer, json.loads((dest / "answer.json").read_text()))
        self.assertEqual(answer["status"], "fail")
        self.assertFalse(answer["done"])
        self.assertIn("not done", run["error"].lower())
        self.assertIn("cuts[0].plane", answer["next"])
        self.assertIn(answer["next"], run["error"])
        status = self.art("status", folder.name, "--outputs", code=1)
        self.assertEqual(status["answers"], run["answers"])
        self.assertEqual(set(status["outputs"]["split"]), {"primary", "answer", "evidence"})
        summary = self.art("status", folder.name, code=1)
        self.assertEqual(summary["done"], 0)
        self.assertEqual(summary["answers"], run["answers"])
        self.assertNotIn("diagnosis", summary)

    def test_valid_plane_cut_makes_both_pieces(self):
        split = self.cut_job({"cuts": [{"plane": {"at": [0, 0, 2], "normal": [0, 0, 1]}}]})
        run = self.art("run", json.dumps({"steps": [split]}))
        self.assertEqual(run["answers"]["split"]["status"], "pass")
        folder = Path(run["manifest"]).parent
        self.assertIn("model", self.art("status", folder.name, "--outputs")["outputs"]["split"])
        native = json.loads((folder / "split/evidence.json").read_text())
        self.assertEqual(native["status"], "ok")
        self.assertEqual(len(native["parts"]), 2)
        self.assertTrue(all(piece["closed"] for piece in native["parts"]))
        self.assertEqual([piece["volume_mm3"] for piece in native["parts"]], [288, 288])

    def test_inspection_proposal_and_measurement_do_not_require_a_mesh_output(self):
        steps = [{"id": "look", "kind": "separate3d", "mode": "propose", "model": str(self.model()),
                  "views": [[0, 0]]},
                 {"id": "measure", "kind": "measure3d", "mode": "picture", "picture": "@look/data/proposal.png"}]
        run = self.art("run", json.dumps({"steps": steps}))
        folder = Path(run["manifest"]).parent
        self.assertTrue((folder / "look/data/proposal.png").is_file())
        self.assertTrue((folder / "measure/data/measured.json").is_file())
        self.assertEqual([run["answers"][s["id"]]["status"] for s in steps], ["not checked", "not checked"])

    def test_preview_runs_with_no_diagnostics_on_stderr(self):
        run = self.art("run", json.dumps({"goal": "check3d", "mode": "preview",
                                          "model": str(self.model())}))
        dest = Path(run["manifest"]).parent / "asset"
        self.assertTrue((dest / "preview.png").is_file())
        self.assertFalse((dest / "workbench.stderr.log").exists())

    def test_every_workbench_mode_needs_a_native_success_and_nonempty_products(self):
        import workbench_jobs as jobs

        for kind, modes in jobs.MODES.items():
            for mode, item in modes.items():
                step = {"kind": kind, "mode": mode}
                dest = self.home / kind / mode
                data = dest / "data"
                data.mkdir(parents=True)
                status = "proposed" if mode == "suggest" else "ok" if kind == "partedit" else "pass"
                native = {"ok": True, "status": status, "every_triangle_unchanged": True, "rebuilt": "rebuilt.glb",
                          "schema": "artpipe.measure/1", "edited_texels": 1, "delivered": {}, "form": "form.json",
                          "views": 1, "files": [{"file": "custom.json"}], "levels": [str(data / "lod0.glb")]}
                files = {leaf for leaf, rule in jobs.outputs(step).items() if rule["type"] != "directory"}
                files.update(("evidence.json", "data/order.json", "data/custom.json", "data/lod0.glb", "data/part.stl",
                              "data/front.png", "data/contact.png", "data/plate.3mf", "data/model.glb"))
                if kind == "check3d" and mode == "fit":
                    native["views"] = [{"view": "front"}]
                    files.add("fit.png/front.png")
                if kind == "check3d" and mode == "repeat":
                    native["parts"] = {"body": {}}
                    files.add("data/body.png")
                if kind == "finish3d" and mode == "bake":
                    step["options"] = {"mesh_only": True}
                for leaf in files:
                    (dest / leaf).parent.mkdir(parents=True, exist_ok=True)
                    (dest / leaf).write_text("{}")
                for leaf in ("views.json", "sheet_views.json", "cameras.json"):
                    (data / leaf).write_text('{"views":[{"name":"front","image":"front.png"}]}')
                (data / "print.json").write_text('{"plates":{"plate.3mf":["part"]},"pieces":{"part":{"stl":"part.stl"}}}')
                (data / "recipe.json").write_text('{"assets":[{"file":"model.glb"}]}')
                with self.subTest(kind=kind, mode=mode, case="native refusal despite files"):
                    refusal = {**native, "ok": False, "error": "fixture refused"}
                    answer = short_answer(step, refusal, 0, {}, dest=dest)
                    self.assertIs(answer.get("done"), False, answer)
                    self.assertIn("fixture refused", answer["why"])
                with self.subTest(kind=kind, mode=mode, case="complete"):
                    answer = short_answer(step, native, 0, {}, dest=dest)
                    self.assertIsNot(answer.get("done"), False, answer)
                required = [leaf for leaf, rule in jobs.outputs(step).items() if not rule.get("optional")]
                if item.dynamic:
                    required += item.dynamic(jobs.field_values(step), native, dest)
                for leaf in [*required, "evidence.json"]:
                    path = dest / leaf
                    saved = path.read_bytes()
                    for state in ("missing", "empty"):
                        with self.subTest(kind=kind, mode=mode, leaf=leaf, case=state):
                            if state == "missing":
                                path.unlink()
                            else:
                                path.write_bytes(b"")
                            answer = short_answer(step, native, 0, {}, dest=dest)
                            self.assertIs(answer.get("done"), False, answer)
                            self.assertIn(leaf, answer["why"])
                    path.write_bytes(saved)

    def test_conditional_outputs_follow_the_order(self):
        from workbench_jobs import outputs

        for step, required, optional in (
            ({"kind": "check3d", "mode": "apart"}, [], ["pose.glb"]),
            ({"kind": "check3d", "mode": "apart", "options": {"pose": True}}, ["pose.glb"], []),
            ({"kind": "build3d", "mode": "build", "parts": ["body"]}, ["data/part.glb"], ["data/high.glb"]),
            ({"kind": "build3d", "mode": "build", "to": "shape"}, ["data/high.glb", "data/low.glb"], ["data/model.glb"]),
            ({"kind": "build3d", "mode": "build", "to": "finish"}, ["data/model.glb"], ["data/part.glb"]),
            ({"kind": "separate3d", "mode": "propose"}, ["data/proposal.png"], ["data/proposal.npz"]),
        ):
            with self.subTest(step=step):
                files = outputs(step)
                for leaf in required:
                    self.assertFalse(files[leaf]["optional"])
                for leaf in optional:
                    self.assertTrue(files[leaf]["optional"])

    def test_directory_and_intermediate_files_cannot_stand_in_for_products(self):
        data = self.home / "data"
        data.mkdir()
        (self.home / "evidence.json").write_text("{}")
        for name in ("log.txt", "build.py", "order.json", "report.json", "lod0.glb"):
            (data / name).write_text("staged")
        step = {"kind": "build3d", "mode": "script", "script": "build.py"}
        native = {"ok": True, "files": [{"file": name} for name in ("build.py", "log.txt", "order.json")]}
        self.assertFalse(short_answer(step, native, 0, {}, dest=self.home)["done"])
        levels = [str(data / "lod0.glb"), str(data / "lod1.glb")]
        step = {"kind": "delivery3d", "mode": "lod", "options": {"triangles": [100, 50]}}
        for reported in (levels[:1], levels):
            answer = short_answer(step, {"ok": True, "levels": reported}, 0, {}, dest=self.home)
            self.assertFalse(answer["done"])
        (data / "lod1.glb").write_text("second level")
        answer = short_answer(step, {"ok": True, "levels": levels}, 0, {}, dest=self.home)
        self.assertEqual(answer["status"], "not checked")

    def test_inconclusive_fit_without_measured_views_only_needs_the_report(self):
        (self.home / "evidence.json").write_text("{}")
        step = {"kind": "check3d", "mode": "fit"}
        answer = short_answer(step, {"status": "not checked", "why": "no reference"}, 2, {}, dest=self.home)
        self.assertEqual(answer["status"], "not checked")

    def test_script_files_beyond_the_native_listing_are_checked(self):
        (self.home / "evidence.json").write_text("{}")
        data = self.home / "data"
        data.mkdir()
        step = {"kind": "build3d", "mode": "script", "script": "build.py"}
        listed = [{"file": f"{i:02}.svg"} for i in range(60)]
        native = {"ok": True, "files": listed, "more_files": 1}
        for name in ("log.txt", "build.py", *(row["file"] for row in listed)):
            (data / name).write_text("content")
        self.assertIs(short_answer(step, native, 0, {}, dest=self.home).get("done"), False)
        (data / "last.svg").touch()
        self.assertIn("last.svg", short_answer(step, native, 0, {}, dest=self.home)["why"])
        (data / "last.svg").write_text("content")
        self.assertEqual(short_answer(step, native, 0, {}, dest=self.home)["status"], "pass")

    def test_native_reason_precedes_review_and_missing_product_advice(self):
        step = {"kind": "finish3d", "mode": "render"}
        refusal = {"ok": False, "error": "No camera fits", "views": 0, "next": "Correct the scale."}
        answer = short_answer(step, refusal, 1, {}, dest=self.home)
        self.assertIn(refusal["error"], answer["why"])
        self.assertEqual(answer["next"], refusal["next"])
        step = {"kind": "separate3d", "mode": "cut"}
        (self.home / "evidence.json").write_text("{}")
        answer = short_answer(step, {"ok": True}, 0, {}, dest=self.home)
        self.assertIn("parts.glb", answer["why"])

    def test_node_only_cut_does_not_make_an_overview(self):
        (self.home / "evidence.json").write_text("{}")
        data = self.home / "data"
        data.mkdir()
        (data / "order.json").write_text('{"nodes":["body"]}')
        for name in ("parts.glb", "parts.json", "source_triangles.npz", "inferred_triangles.npz", "verify.json"):
            (data / name).write_text("{}")
        step = {"kind": "separate3d", "mode": "cut", "proposal": "proposal"}
        native = {"ok": True, "every_triangle_unchanged": True}
        self.assertEqual(short_answer(step, native, 0, {}, dest=self.home)["status"], "pass")
        (data / "order.json").write_text("{}")
        self.assertIn("parts.png", short_answer(step, native, 0, {}, dest=self.home)["why"])

    def test_every_ordered_sheet_variant_and_image_is_required(self):
        (self.home / "evidence.json").write_text("{}")
        spec = self.home / "spec.json"
        spec.write_text('{"off":{"open":["lid"]}}')
        step = {"kind": "photosheet", "spec": str(spec)}
        data = self.home / "data"
        (data / "open").mkdir(parents=True)
        for leaf in ("report.json", "check.png", "sheet.png", "front.png", "open/sheet.png"):
            (data / leaf).write_text("{}")
        for leaf in ("cameras.json", "sheet_views.json", "open/sheet_views.json"):
            (data / leaf).write_text('{"views":[{"image":"front.png"}]}')
        answer = short_answer(step, {"ok": True}, 0, {}, dest=self.home)
        self.assertIs(answer.get("done"), False)
        self.assertIn("open/front.png", answer["why"])
        (data / "open/front.png").write_text("image")
        self.assertIsNot(short_answer(step, {"ok": True}, 0, {}, dest=self.home).get("done"), False)

    def blender_run(self, order, *, code=0):
        from workbench import closed

        if sys.platform != "win32" and not shutil.which("bwrap"):
            self.skipTest("Needs the closed work area")
        try:
            blender = closed.blender()
        except ValueError as error:
            self.skipTest(str(error))
        with patch.dict(os.environ, ARTPIPE_BLENDER=str(blender)):
            run = self.art("run", json.dumps(order), code=code)
            folder = Path(run["manifest"]).parent
            status = self.art("status", folder.name, "--outputs", code=code)
        self.assertEqual(status["answers"], run["answers"])
        self.assertEqual(run["ok"], code == 0)
        return run, folder, status["outputs"]

    def test_render_requires_views_and_keeps_the_camera_remedy(self):
        from PIL import Image

        model = self.model()
        picture = self.home / "reference.png"
        Image.new("RGB", (96, 128), "orange").save(picture)
        sources = {path: path.read_bytes() for path in (model, picture)}
        camera = {"name": "front", "image": picture.name, "size": [96, 128], "yaw": 0, "pitch": 0,
                  "centre": [0, .002], "scale": 6000}
        views = self.home / "views.json"
        views.write_text(json.dumps({"views": [camera]}))
        order = {"goal": "finish3d", "mode": "render", "model": str(model),
                 "views": str(views), "options": {"samples": 1}, "seed": 17}
        _, folder, outputs = self.blender_run(order)
        dest = folder / "asset"
        sheet = json.loads((dest / outputs["asset"]["data/views"]["path"]).read_text())
        self.assertEqual(sheet["views"], [{**camera, "image": "front_model.png"}])
        with Image.open(dest / outputs["asset"]["data/front_model"]["path"]) as rendered:
            self.assertEqual(rendered.size, tuple(camera["size"]))
            self.assertIsNotNone(rendered.getchannel("A").getbbox())
        self.assertEqual({path: path.read_bytes() for path in sources}, sources)

        views.write_text(json.dumps({"views": [{**camera, "size": [48, 64]}]}))
        run, folder, outputs = self.blender_run(order, code=1)
        native = json.loads((folder / "asset/evidence.json").read_text())
        self.assertFalse(native["ok"])
        self.assertFalse(run["answers"]["asset"]["done"])
        self.assertIn("render not done", run["error"])
        self.assertIn(native["error"], run["error"])
        self.assertIn("camera canvas is 48 x 64, picture is 96 x 128", run["error"])
        self.assertIn('"resize": [96, 128]', run["error"])
        self.assertIn('"crop"', run["error"])
        self.assertEqual(set(outputs["asset"]), {"primary", "answer", "evidence"})

    def test_render_with_zero_cameras_is_incomplete(self):
        views = self.home / "empty.json"
        views.write_text('{"views":[]}')
        run, folder, _ = self.blender_run({"goal": "finish3d", "mode": "render", "model": str(self.model()),
                                         "views": str(views)}, code=1)
        self.assertEqual(json.loads((folder / "asset/evidence.json").read_text())["views"], 0)
        self.assertIn("at least one camera", run["error"])

    def test_reduce_requires_a_model_and_preserves_the_keep_error(self):
        from workbench.posed import Model

        model = self.home / "bevel.glb"
        q.write(model, {"body": q.block((12, 12, 4), bevel=.5)})
        order = {"goal": "delivery3d", "mode": "reduce", "model": str(model), "triangles": 16, "seed": 17}
        _, folder, outputs = self.blender_run(order)
        dest = folder / "asset"
        reduced = Model(dest / outputs["asset"]["data/lod0"]["path"])
        count = len(reduced.parts["body"][1])
        self.assertLessEqual(count, 16)
        self.assertLess(count, len(Model(model).parts["body"][1]))
        report = json.loads((dest / outputs["asset"]["data/report"]["path"]).read_text())
        self.assertEqual(report["levels"][0]["triangles"], count)

        run, _, outputs = self.blender_run({**order, "options": {"keep": ["missing"]}}, code=1)
        self.assertIn("--keep patterns must match named parts", run["error"])
        self.assertIn("options.keep", run["answers"]["asset"]["next"])
        self.assertEqual(set(outputs["asset"]), {"primary", "answer", "evidence"})

    def test_delivery_and_script_refusals_retain_independent_files(self):
        source = str(self.model())
        custom = self.home / "custom.py"
        custom.write_text("from pathlib import Path\nPath('custom.json').write_text('{}')\n")
        bad = self.home / "bad.py"
        bad.write_text("from pathlib import Path\nPath('partial.json').write_text('{}')\nraise ValueError('missing material')\n")
        empty = self.home / "empty.py"
        empty.write_text("from pathlib import Path\nPath('empty.json').touch()\n")
        delivery = {"kind": "delivery3d", "model": source}
        script = {"kind": "build3d", "mode": "script", "engine": "blender"}
        steps = [{**delivery, "id": "pack", "mode": "pack", "options": {"texture_size": 16}},
                 {**delivery, "id": "bake", "mode": "bake", "low": source, "options": {"texture_size": 16}},
                 {**delivery, "id": "lod", "mode": "lod", "triangles": 16,
                  "options": {"distances": [1], "keep": ["missing"]}},
                 {**script, "id": "bad", "script": str(bad)},
                 {**script, "id": "empty", "script": str(empty)},
                 {**script, "id": "made", "script": str(custom)},
                 {**delivery, "id": "packed", "mode": "pack", "options": {"texture_size": 128}}]
        run, folder, outputs = self.blender_run({"steps": steps}, code=1)
        self.assertEqual(set(run["results"]), {"made", "packed"})
        for name in ("pack", "bake", "lod", "bad"):
            self.assertIn("not done", run["errors"][name])
        self.assertIn("missing material", run["errors"]["bad"])
        self.assertIn("data/partial", outputs["bad"])
        self.assertIn("empty.json", run["errors"]["empty"])
        self.assertNotIn("data/empty", outputs["empty"])
        self.assertNotIn("data", outputs["empty"])
        self.assertTrue((folder / "made" / outputs["made"]["data/custom"]["path"]).is_file())
        self.assertIn("data/model", outputs["packed"])
        self.assertIn("data/report", outputs["packed"])

    def test_fit_refusal_is_distinct_from_a_retained_finish_and_qualification(self):
        for mode in ("lights", "direction"):
            with self.subTest(mode=mode):
                step = {"kind": "finish3d", "mode": mode}
                stopped = {"status": "not checked", "error": "camera evidence missing", "exit_code": 1}
                answer = short_answer(step, stopped, 1, {}, dest=self.home)
                self.assertEqual(answer["status"], "fail")
                self.assertIn("camera evidence missing", answer["why"])
        (self.home / "data").mkdir()
        (self.home / "evidence.json").write_text('{"delivered":{}}')
        (self.home / "data/report.json").write_text('{"levels":[]}')
        shutil.copy2(self.model(), self.home / "data/model.glb")
        retained = {"finish_gate": {"accepted": False}, "delivered": {"finish": "original"}}
        answer = short_answer({"kind": "finish3d", "mode": "lights"}, retained, 0, {}, dest=self.home)
        self.assertEqual(answer["status"], "not checked")
        answer = short_answer({"kind": "delivery3d", "mode": "qualify"}, {"ok": True}, 0, {}, dest=self.home)
        self.assertEqual(answer["status"], "not checked")

    def test_refused_edit_skips_dependants_and_keeps_independent_work(self):
        source = str(self.model())
        steps = [{"kind": "partedit", "id": "remove", "model": source, "part": "missing"},
                 {"kind": "check3d", "id": "preview", "mode": "preview", "model": "@remove/model"},
                 {"kind": "partedit", "id": "seams", "mode": "suggest", "model": source, "part": "body"}]
        run = self.art("run", json.dumps({"steps": steps}), code=1)
        manifest = json.loads(Path(run["manifest"]).read_text())
        self.assertEqual([row["state"] for row in manifest["steps"]], ["failed", "skipped", "ok"])
        self.assertEqual(set(run["results"]), {"seams"})
        self.assertEqual(run["answers"]["seams"]["status"], "not checked")
        self.assertEqual(run["errors"]["preview"], "Needs the result of remove.")
        self.assertIn("missing", run["error"])
        status = self.art("status", manifest["id"], "--outputs", code=1)
        self.assertEqual(set(status["outputs"]), {"remove", "seams"})
        self.assertEqual(status["answers"], run["answers"])

    def test_edit_with_unchecked_disassembly_still_makes_a_model(self):
        plan = self.home / "apart.json"
        plan.write_text("{}")
        run = self.art("run", json.dumps({"goal": "partedit", "part": "cover",
                                          "model": str(self.model()), "apart": str(plan)}))
        dest = Path(run["manifest"]).parent / "asset"
        self.assertEqual(json.loads((dest / "evidence.json").read_text())["status"], "review")
        self.assertEqual(run["answers"]["asset"]["status"], "not checked")
        self.assertTrue((dest / "model.glb").is_file())

    def test_refused_workbench_outputs_are_not_successful_checks(self):
        source = str(self.model())
        views = self.home / "views.json"
        views.write_text(json.dumps({"views": [{"name": "front", "reference": False}]}))
        proposal = self.home / "proposal"
        proposal.mkdir()
        (proposal / "order.json").write_text(json.dumps({"model": source, "parts": ["body"]}))
        (proposal / "proposal.json").write_text(json.dumps({"model_sha256": "old"}))
        np.savez(proposal / "proposal.npz", label=np.zeros(1))
        steps = [
            {"id": "joint", "kind": "joints3d", "mode": "separate", "model": source,
             "moving": ["cover"], "joint": {"name": "pivot"}},
            {"id": "peel", "kind": "scenepeel", "model": source, "cameras": str(views), "objects": ["missing"]},
            {"id": "fill", "kind": "complete3d", "mode": "fill", "model": source, "without": ["missing"]},
            {"id": "cut", "kind": "separate3d", "mode": "cut", "proposal": str(proposal)},
            {"id": "project", "kind": "finish3d", "mode": "project", "model": source, "views": str(views)},
            {"id": "carve", "kind": "build3d", "mode": "carved", "sheet": str(views)},
            {"id": "preview", "kind": "check3d", "mode": "preview", "model": source, "options": {"near": "missing"}},
            # The same incomplete camera cannot check visibility, but the scene is rebuilt.
            {"id": "rebuilt", "kind": "scenepeel", "model": source, "cameras": str(views), "objects": ["cover"]},
        ]
        run = self.art("run", json.dumps({"steps": steps}), code=1)
        folder = Path(run["manifest"]).parent
        self.assertEqual(set(run["results"]), {"rebuilt"})
        self.assertEqual(run["answers"]["rebuilt"]["status"], "not checked")
        self.assertTrue((folder / "rebuilt/data/rebuilt.glb").is_file())
        for step in steps[:-1]:
            name = step["id"]
            with self.subTest(name=name):
                self.assertIn("not done", run["errors"][name])
                self.assertEqual(run["answers"][name]["status"], "fail")
                self.assertFalse(list((folder / name).rglob("*.glb")))

    def test_withheld_photosheet_keeps_the_cutouts_and_camera_report(self):
        from PIL import Image
        import main
        import workbench_run

        photos = []
        for name in ("front", "side"):
            path = self.home / f"{name}.png"
            image = Image.new("RGBA", (96, 96))
            image.paste("orange", (16, 16, 80, 80))
            image.save(path)
            photos.append(str(path))
        shape = self.home / "rough.glb"
        q.write(shape, {"body": q.block((10, 10, 10))})
        # Supply a symmetric rough shape in place of the reconstruction model.
        argv_for = workbench_run.argv_for
        with (patch.object(main, "OUT", self.home / "output/artpipe"),
              patch.object(workbench_run.jobs, "child_briefs", return_value=[]),
              patch.object(workbench_run, "argv_for",
                           lambda dest, order: [*argv_for(dest, order), "--shape", str(shape)])):
            run = main.run({"goal": "photosheet", "photos": photos, "px": 64, "seed": 17})
        folder = Path(run["manifest"]).parent
        dest = folder / "asset"
        self.assertIn("provisional for front, side", json.loads((dest / "evidence.json").read_text())["error"])
        self.assertFalse(run["ok"], run)
        self.assertIn("Registered sheet not done", run["error"])
        self.assertIn("Cutouts are ready", run["error"])
        answer = run["answers"]["asset"]
        for word in ("camera report", "omit", "replace"):
            self.assertIn(word, answer["next"])
        self.assertNotIn("build3d", answer["next"])
        shown = self.art("status", folder.name, "--outputs", code=1)
        outputs = shown["outputs"]["asset"]
        self.assertNotIn("data/sheet_views", outputs)
        self.assertIn("data/start/start", outputs)
        for name in ("front", "side"):
            with Image.open(dest / outputs[f"data/start/cut/{name}"]["path"]) as cutout:
                self.assertEqual(cutout.getchannel("A").getextrema(), (0, 255))

    def test_photosheet_only_publishes_a_registered_sheet_for_calibrated_views(self):
        from eval.artpipe.test_photosheet import photos

        _, cameras = photos(self.home)
        order = self.home / "sheet.json"
        order.write_text(json.dumps({"views": "views.json", "shape": "true.glb"}))
        brief = json.dumps({"goal": "photosheet", "spec": str(order), "px": 96, "seed": 17})
        for held in (False, True):
            with self.subTest(provisional=held):
                views = [{"name": key, "image": f"{key}.cut.png", "provisional": held, **camera.told()}
                         for key, camera in list(cameras.items())[:2]]
                (self.home / "views.json").write_text(json.dumps({"views": views}))
                run = self.art("run", brief, code=int(held))
                dest = Path(run["manifest"]).parent / "asset"
                self.assertEqual((dest / "data/sheet_views.json").is_file(), not held)
                self.assertEqual((dest / "data/sheet.png").is_file(), not held)
                if held:
                    self.assertIn("provisional for one, two", run["error"])
                    self.assertNotIn("Cutouts are ready", run["error"])

    def test_replacement_outside_original_envelope_needs_review(self):
        donor = self.home / "donor.glb"
        q.write(donor, {"wide_cover": q.block((8, 8, 1), (0, 0, 12))})
        run = self.art("run", json.dumps({"goal": "partedit", "mode": "replace", "part": "cover",
                                          "model": str(self.model()), "donor": str(donor)}))
        self.assertEqual(run["answers"]["asset"]["status"], "not checked")
        self.assertIn("bounds", run["answers"]["asset"]["why"])
        self.assertTrue((Path(run["manifest"]).parent / "asset/model.glb").is_file())

    def test_bounds_fit_does_not_certify_mating(self):
        donor = self.home / "donor.glb"
        q.write(donor, {"lid": q.block((8, 8, 3), (0, 0, 12))})
        run = self.art("run", json.dumps({"goal": "partedit", "mode": "replace", "part": "cover",
                                          "model": str(self.model()), "donor": str(donor),
                                          "options": {"fit_bounds": True}}))
        answer = run["answers"]["asset"]
        self.assertEqual(answer["status"], "not checked")
        self.assertIn("mating", answer["why"])
        self.assertTrue((Path(run["manifest"]).parent / "asset/model.glb").is_file())

    def test_contact_answer_describes_its_connectivity_scope(self):
        step = {"kind": "check3d", "mode": "contact"}
        answer = short_answer(step, {"free": [], "touches": {"part": ["base"]}}, 0, {})
        self.assertEqual(answer["status"], "pass")
        self.assertIn("overlap", answer["why"])
        self.assertIn("clearance", answer["next"])

    def test_lossless_split_with_missing_labels_needs_review(self):
        step = {"kind": "separate3d", "mode": "cut"}
        evidence = {"ok": True, "every_triangle_unchanged": True, "not_found": ["left_root"]}
        answer = short_answer(step, evidence, 0, {})
        self.assertEqual(answer["status"], "not checked")
        self.assertEqual(answer["place"]["part"], "left_root")

    def test_workbench_aliases_need_a_choice_on_the_public_cli(self):
        from workbench_jobs import search

        for words, goal, mode in (("a 3D model from these photos", "photosheet", None),
                                  ("take this part off", "partedit", None),
                                  ("split this model", "partedit", "split"),
                                  ("split this model into named parts", "separate3d", None),
                                  ("fill the hidden surface where a part was removed", "complete3d", None)):
            name, fields = search(words)
            self.assertEqual((name, fields.get("mode")), (goal, mode))
            self.assertEqual(self.art("route", words)["action"], "choose_first_step")
            self.assertEqual(self.art("route", name)["brief"]["goal"], goal)
        described = self.art("describe", "partedit")["step_fields"]["partedit"]
        self.assertEqual(described["modes"]["split"], "model")
        self.assertEqual(described["brief"]["goal"], "partedit")

    def test_photosheet_cutout_does_not_reuse_an_obsolete_saved_child_plan(self):
        from PIL import Image
        from workbench import photostart

        photo = self.home / "photo.png"
        Image.new("RGB", (8, 8), (10, 20, 30)).save(photo)
        child = self.home / "runs/child"
        cutout = child / "asset/cutout.png"
        cutout.parent.mkdir(parents=True)
        Image.new("RGBA", (8, 8), (10, 20, 30, 128)).save(cutout)
        brief = {"goal": "cutout", "input": "photo.png"}

        def run(command, order, *args):
            if command == "plan":
                raise ValueError("saved job already exists")
            if not order.startswith("{"):
                raise ValueError("The output equals its source. Choose a repair or stop.")
            self.assertEqual((command, json.loads(order)), ("run", brief))
            return {"manifest": str(child / "manifest.json")}

        with patch.object(photostart, "ROOT", self.home), patch.object(photostart, "art", side_effect=run):
            self.assertEqual(photostart.made(brief, "start-cut", "cutout.png"), cutout)

            with patch.object(photostart, "art", side_effect=ValueError("The output equals its source")):
                with self.assertRaisesRegex(ValueError, "equals its source"):
                    photostart.made(brief, "another-cut", "cutout.png")

    def test_photosheet_plan_and_doctor_show_the_same_child_passes(self):
        from PIL import Image

        photos, cutouts = [], []
        for side in ("front", "back"):
            photo, cutout = self.home / f"{side}.png", self.home / f"{side}-cut.png"
            Image.new("RGB", (8, 8), "gray").save(photo)
            Image.new("RGBA", (8, 8), (128, 128, 128, 128)).save(cutout)
            photos.append(str(photo))
            cutouts.append(str(cutout))
        for name, fields, goals in (("raw", {"fill": 1}, ("cutout", "reconstruct", "inpaint")),
                                     ("prepared", {"cutouts": cutouts}, ("reconstruct",))):
            with self.subTest(name=name):
                job = {"goal": "photosheet", "id": "sheet", "photos": photos, "seed": 17, **fields}
                plan = self.art("plan", json.dumps(job), "--save", name)
                doctor = self.art("doctor", "--job", name, "--full", code=1)
                child_rows = [(f"sheet/{goal}", "sheet", goal) for goal in goals]
                for report in (plan, doctor):
                    self.assertEqual([(row["id"], row.get("parent"), row.get("goal"))
                                      for row in report["runnability"]], [("sheet", None, None), *child_rows])
                    self.assertEqual([row["id"] for row in report["timing"]["steps"]], ["sheet"])
                self.assertEqual(plan["needs"], doctor["needs"])
                self.assertGreater(len(plan["needs"]), 1)
                self.assertEqual([row["id"] for row in plan["steps"]], ["sheet"])
                saved = json.loads((self.home / "data/artpipe/jobs" / f"{name}.json").read_text())
                self.assertEqual([row["id"] for row in saved["steps"]], ["sheet"])

    def test_2d_requests_do_not_pick_a_workbench_job(self):
        from workbench_jobs import search

        for request in ("Fill a hole in this photograph", "Split this image into named parts",
                        "Separate a picture into objects", "Make a contact sheet from photos"):
            with self.subTest(request=request):
                self.assertIsNone(search(request))

    def test_edit_and_verify_chain_with_failed_evidence(self):
        model = self.model()
        before = model.read_bytes()
        self.art("plan", json.dumps({"steps": [
            {"kind": "partedit", "id": "remove", "model": str(model), "part": "cover"},
            {"kind": "verify3d", "id": "verify", "before": str(model), "after": "@remove/model",
             "parts": ["body", {"id": "cover", "before": ["cover"], "after": []}]},
            {"kind": "verify3d", "id": "unchecked", "before": str(model), "after": "@remove/model",
             "parts": ["missing"]},
        ]}), "--save", "testjob")
        self.assertTrue(self.art("doctor", "--job", "testjob")["ok"])
        run = self.art("run", "testjob")
        self.assertEqual({name: row["status"] for name, row in run["answers"].items()},
                         {"remove": "pass", "verify": "fail", "unchecked": "not checked"})
        self.assertIn("triangle", run["answers"]["verify"]["place"])
        run_id = Path(run["manifest"]).parent.name
        self.assertEqual(run["next"], f"./art view3d {run_id}/remove")
        shown = self.art("status", run_id, "--outputs")
        self.assertEqual(shown["answers"], run["answers"])
        self.assertEqual(shown["outputs"]["remove"]["model"]["type"], "glb")
        self.assertEqual(shown["outputs"]["verify"]["evidence"]["type"], "json")
        self.assertEqual(model.read_bytes(), before)

    def test_bundle_directory_can_go_to_a_later_run(self):
        model = self.model()
        self.art("plan", json.dumps({"goal": "joints3d", "model": str(model),
                                     "parts": ["cover", "body"], "name": "assembly"}), "--save", "joinjob")
        joined = self.art("run", "joinjob")
        self.assertEqual(joined["answers"]["asset"]["status"], "pass")
        run_id = Path(joined["manifest"]).parent.name
        self.art("plan", json.dumps({"goal": "joints3d", "mode": "restore", "bundle": f"@{run_id}:asset/data"}),
                 "--save", "restorejob")
        restored = self.art("run", "restorejob")
        self.assertEqual(restored["answers"]["asset"]["status"], "pass")
        directory = self.home / Path(restored["manifest"]).parent
        self.assertEqual((directory / "asset/data/restored.glb").read_bytes(), model.read_bytes())

    def test_mismatched_mode_refused_by_plan(self):
        result = self.art("plan", '{"goal":"partedit","mode":"split","model":"$model","by":"cut"}', code=1)
        self.assertIn("spec", result["error"])
        result = self.art("plan", '{"goal":"printprep","mode":"export","bundle":"$bundle","bed_mm":[200]}', code=1)
        self.assertIn("two positive dimensions", result["error"])

    def test_failed_check_summarizes_a_native_witness_without_a_child_verdict(self):
        answer = short_answer({"kind": "check3d", "mode": "thin"}, {"status": "fail", "slivers": [
            {"part": "rim", "say": "thin at the lip"}
        ]}, 1, {})
        self.assertEqual(answer["status"], "fail")
        self.assertEqual(answer["place"]["part"], "rim")

    def test_form_proposal_declares_the_same_solid_kernel_as_build(self):
        from workbench_jobs import needs

        proposal = needs({"kind": "build3d", "mode": "propose", "sheet": "$sheet"})
        build = needs({"kind": "build3d", "mode": "build", "form": "$form"})
        self.assertTrue(build["commands"])
        self.assertEqual(proposal["commands"], build["commands"])

    def test_form_with_no_measured_outline_preserves_the_unchecked_verdict(self):
        answer = short_answer({"kind": "build3d", "mode": "build"}, {
            "ok": True, "shape_status": "not checked", "outline_worst_pct": None,
        }, 0, {"checks": {"outline": {"status": "not checked"}}})
        self.assertEqual(answer["status"], "not checked")
        self.assertIn("incomplete", answer["why"])

    def test_cut_copies_proposal_and_feeds_native_verifier(self):
        from workbench import separate

        model = self.home / "one.glb"
        q.write(model, {"whole": q.block((10, 10, 6), (0, 0, 3))})
        proposal = self.home / "proposal"
        proposal.mkdir()
        (proposal / "order.json").write_text(json.dumps({"model": str(model), "parts": ["body", "cap"]}))
        (proposal / "proposal.json").write_text(json.dumps({
            "model_sha256": hashlib.sha256(model.read_bytes()).hexdigest(), "names": ["body", "cap"],
            "selection": separate.selection(separate.read_order(proposal / "order.json")),
            "found_in_views": {"body": 3, "cap": 2}, "minimum_views": 2,
        }))
        np.savez_compressed(proposal / "proposal.npz", label=np.array([1] * 2 + [0] * 10),
                            unsure=np.zeros(12, dtype=bool), patch=np.array([1] * 2 + [0] * 10))
        original = {p.name: p.read_bytes() for p in proposal.iterdir()}
        self.art("plan", json.dumps({"steps": [
            {"id": "cut", "kind": "separate3d", "mode": "cut", "proposal": str(proposal)},
            {"id": "check", "kind": "verify3d", "spec": "@cut/data/verify"},
        ]}), "--save", "cutproof")
        run = self.art("run", "cutproof")
        self.assertEqual(run["answers"]["cut"]["status"], "pass")
        self.assertEqual(run["answers"]["check"]["status"], "pass")
        self.assertEqual(original, {p.name: p.read_bytes() for p in proposal.iterdir()})

    def test_complete_exposes_verification_order(self):
        model = self.home / "closed.glb"
        q.write(model, {"body": q.block((10, 10, 6), (0, 0, 3))})
        self.art("plan", json.dumps({"steps": [
            {"id": "fill", "kind": "complete3d", "mode": "fill", "model": str(model), "colour": "plain",
             "cut_out": [{"part": "body", "triangles": [{"first": 0, "count": 2}]}]},
            {"id": "check", "kind": "verify3d", "spec": "@fill/data/verify"},
        ]}), "--save", "fillproof")
        run = self.art("run", "fillproof")
        fill = run["answers"]["fill"]
        self.assertEqual(fill["status"], "not checked")
        self.assertIn("No new protected-surface crossings", fill["why"])
        self.assertEqual(run["answers"]["check"]["status"], "pass")
        run_id = Path(run["manifest"]).parent.name
        self.assertIn("data/complete", self.art("status", run_id, "--outputs")["outputs"]["fill"])

    def test_fill_reports_a_crossing_with_the_protected_part(self):
        model = self.home / "open.glb"
        body = q.block((10, 10, 6), (0, 0, 3))
        # Existing opening at z=6. The small wall passes through that plane inside the opening.
        kept = [i for i, face in enumerate(body["faces"]) if (body["points"][list(face), 2] < 6).any()]
        body = q.mesh(body["points"], [body["faces"][i] for i in kept], [body["uv"][i] for i in kept])
        q.write(model, {"body": body, "wall": q.block((1, 3, 4), (1, 0, 6))})
        run = self.art("run", json.dumps({"goal": "complete3d", "mode": "fill", "model": str(model),
                                         "holes": {"1": "flat"}, "colour": "plain"}))
        answer = run["answers"]["asset"]
        run_id = Path(run["manifest"]).parent.name
        self.assertEqual(answer["status"], "fail", answer)
        self.assertEqual(answer["place"]["part"], "body")
        self.assertEqual(answer["place"]["protected_location"]["node"], "wall")
        self.assertAlmostEqual(answer["place"]["at_mm"][2], 6)
        self.assertIn("at_mm", answer["place"]["protected_location"])
        for action in ("Inspect the witness", "revise the rim or fill", "verify again"):
            self.assertIn(action, answer["next"])
        shown = self.art("status", run_id, "--outputs")
        self.assertEqual(shown["answers"]["asset"], answer)
        self.assertEqual(run["next"], f"./art view3d {run_id}/asset")
        for leaf in ("data/complete", "data/verify"):
            self.assertIn(leaf, shown["outputs"]["asset"])
        dest = Path(run["manifest"]).parent / "asset"
        evidence = json.loads((dest / "evidence.json").read_text())
        self.assertFalse(evidence["ok"])
        self.assertGreater(evidence["crossings"]["pairs"], 0)
        self.assertEqual(evidence["open_edges"]["body"], 0)


if __name__ == "__main__":
    unittest.main()
