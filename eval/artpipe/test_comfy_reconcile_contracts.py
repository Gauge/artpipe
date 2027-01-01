"""Checkpoint reconciliation from exact saved artifacts with a fake ComfyUI."""
from contextlib import nullcontext
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import comfy_reconcile as reconcile


class ReconcileContracts(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = self.root / "runs" / "fixture-run"
        self.folder.mkdir(parents=True)
        self.enterContext(patch.object(reconcile.server, "ROOT", self.root))
        for method in ("api", "mirror_outputs", "queue"):
            self.enterContext(patch.object(reconcile.server, method, side_effect=AssertionError("server must be stubbed")))
        self.enterContext(patch.object(reconcile, "render_lock", return_value=nullcontext()))

    def test_legacy_ownership_checks_exact_timestamp_window_and_live_cli(self):
        file = self.folder / "manifest.json"
        file.write_text("{}")
        os.utime(file, (100., 100.))
        record = SimpleNamespace(folder=self.folder, state={})
        def proc(pid, started, *args):
            return SimpleNamespace(pid=pid, info={"create_time": started, "cmdline": list(args)})
        safe = [
            proc(os.getpid(), 99., "tools/artpipe/main.py", "run"),
            proc(os.getpid() + 1, 101.5, "tools/artpipe/main.py", "make"),
            proc(os.getpid() + 2, 99., "tools/artpipe/main.py", "config"),
            proc(os.getpid() + 3, 99., "somewhere/else.py", "run"),
            proc(os.getpid() + 4, None),
        ]
        with patch.object(psutil, "process_iter", return_value=safe) as processes:
            self.assertEqual(reconcile._owner_exited(record), "legacy manifest, no live pre-checkpoint Artpipe CLI")
        processes.assert_called_once_with(["pid", "create_time", "cmdline"])
        for action in ("run", "retry"):
            running = proc(-1, 101., r"fixture\tools\artpipe\main.py", action)
            with self.subTest(action=action), patch.object(psutil, "process_iter", return_value=[running]):
                with self.assertRaisesRegex(ValueError, "^Legacy manifest has a possible live Artpipe runner$"):
                    reconcile._owner_exited(record)
        os.utime(file, (-.5, -.5))
        running = proc(-1, None, "tools/artpipe/main.py", "run")
        with patch.object(psutil, "process_iter", return_value=[running]):
            with self.assertRaisesRegex(ValueError, "^Legacy manifest has a possible live Artpipe runner$"):
                reconcile._owner_exited(record)

    def test_collect_matches_graph_and_run_id_then_publishes_each_batch_member(self):
        path = self.folder / "asset"
        path.mkdir()
        key = "fixture/prompt"
        remote_run = "saved-original"
        remote_dir = Path("artpipe") / remote_run / "asset"
        raw_dir = self.root / "comfyui/output" / remote_dir
        raw_dir.mkdir(parents=True)
        graph = {"9": {"inputs": {"filename_prefix": (remote_dir / "pass-01").as_posix()}}}
        saved = path / "pass-01.api.json"
        saved.write_text(json.dumps(graph))
        record = SimpleNamespace(folder=self.folder, current={"id": "asset"})
        entry = {"prompt_id": key, "graph": saved.name, "output_run": remote_run, "waiting": True}
        files = []
        for number in (1, 2):
            name = f"pass-01_{number:05d}_.png"
            (raw_dir / name).write_bytes(f"fixture-{number}".encode())
            files.append({"type": "output", "filename": name, "subfolder": remote_dir.as_posix()})
        history = {key: {
            "status": {"status_str": "success", "completed": True},
            "prompt": [1, key, graph, {"client_id": remote_run}],
            "outputs": {"9": {"images": files}},
        }}
        staging = self.root / "stage"
        with patch.object(reconcile.server, "api", return_value=history) as api, \
                patch.object(reconcile.server, "mirror_outputs") as mirror:
            result = reconcile._collect(record, entry, 1, staging, 2)
            self.assertEqual(result, staging / "pass-01.png")
            self.assertEqual(result.read_bytes(), b"fixture-1")
            self.assertEqual((staging / "batch/0002/pass-01.png").read_bytes(), b"fixture-2")
            self.assertNotIn("waiting", entry)
            self.assertIs(entry["reconciled"], True)
            api.assert_called_once_with("/history/fixture%2Fprompt")
            mirror.assert_called_once_with(key, remote_dir)
            with self.assertRaisesRegex(ValueError, "^Invalid saved graph path$"):
                reconcile._collect(record, dict(entry, graph="other.api.json"), 1, staging, 2)
            with self.assertRaisesRegex(ValueError, "^Expected 3 outputs for prompt fixture/prompt, got 2$"):
                reconcile._collect(record, entry, 1, staging, 3)
            for row, name in zip(files, ("pass-01_00003.exr", "pass-01_00004.exr")):      # as SaveImageAdvanced names them
                (raw_dir / row["filename"]).unlink()
                (raw_dir / name).write_bytes(b"distances")
                row["filename"] = name
            self.assertEqual(reconcile._collect(record, entry, 1, staging, 2), staging / "pass-01.exr")
            (raw_dir / files[0]["filename"]).unlink()
            with self.assertRaisesRegex(ValueError, "^Missing or unsafe prompt output"):
                reconcile._collect(record, entry, 1, staging, 2)

    def test_local_finish_fast_paths_and_replay_dispatch(self):
        image = self.root / "pass-01.png"
        sound = self.root / "pass-01.wav"
        for step in ({"kind": "pose"}, {"kind": "depth", "engine": "da3"}):
            with self.subTest(kind=step["kind"]):
                self.assertEqual(reconcile._finish(step, None, self.root, [image]), image)
                with self.assertRaisesRegex(ValueError, "^Expected a single image pass$"):
                    reconcile._finish(step, None, self.root, [sound])
        cases = (("pose", "visual", {"protect": "cover"}), ("depth", "visual", {"bits": 16}), ("audio", "sound", {}), ("music", "sound", {}),
                 ("vid2sheet", "sprites", {}), ("video", "sprites", {}))
        for kind, route, options in cases:
            with self.subTest(kind=kind):
                step = {"kind": kind, **options}
                fn = Mock(side_effect=lambda job, folder, resolve, render: render({"fixture": True}))
                with patch.object(importlib, "import_module", return_value=SimpleNamespace(**{route: fn})) as load:
                    self.assertEqual(reconcile._finish(step, None, self.root, [image]), image)
                    self.assertEqual(fn.call_args.args[:2], (step, self.root))
                    load.assert_called_once_with(route)
                    with self.assertRaisesRegex(ValueError, "^The runner exited before submitting all required prompts$"):
                        reconcile._finish(step, None, self.root, [])
                    with self.assertRaisesRegex(ValueError, "^Unexpected additional prompt outputs$"):
                        reconcile._finish(step, None, self.root, [image, sound])

    def test_mesh_collects_checked_clay_without_running_blender(self):
        import spatial
        record = self.fixture_record(batch=1)
        dest = self.folder / "asset"
        dest.mkdir()
        source = self.root / "in.png"
        source.write_bytes(b"image")
        record.store.local = self.root.joinpath
        record.current.update(inputs={"in.png": {"path": "in.png"}}, graphs=[{}, {}])
        step = {"kind": "mesh", "input": "in.png", "material": "vertex"}
        raw = self.root / "pass-01.glb"
        painted = self.root / "pass-02.glb"
        raw.write_bytes(b"raw")
        painted.write_bytes(b"painted")
        (dest / "decoded.glb").write_bytes(raw.read_bytes())
        (dest / "blender.log").write_text("original")
        surface = dest / "surface.glb"
        surface.write_bytes(b"surface")
        graph = {"1": {"class_type": "Load3DAdvanced",
                       "inputs": {"model_file": f"3d/artpipe/{reconcile.sha(surface)}.glb"}}}
        spatial.write_json(dest / "pass-02.api.json", graph)
        spatial.write_json(dest / "stages.json", [{"triangles": 4, "ok": True, "top_patch": {"flat": True}, "repair_cells": 256,
                                                "removed_flakes": 0, "volume_256": 1, "volume": 1, "warning": "MESH_VOLUME"}])
        extra = {"kept_try": 1, "tries": [{"seed": 42}], "outline": {"front_iou": .9}, "warnings": ["MESH_PLATE"]}
        geo = {"vertices": 4, "triangles": 4, "topology": {}, "attributes": ["COLOR_0"]}
        with patch("glbcheck._inspect", return_value=({"geometry": geo, "images": {"items": []}}, [])), \
                patch("mesh_quality.quality_codes", return_value=[]), \
                patch.object(spatial, "glb_info", return_value={}), \
                patch.object(spatial, "run_blender", side_effect=AssertionError):
            spatial.check_surface(dict(step, material="clay"), dest, extra, None).rename(surface)
            tmp = self.folder / "staging"
            upgrades = {}
            with self.assertRaisesRegex(ValueError, "art retry"):
                reconcile._finish(step, record, tmp, [raw], upgrades=upgrades)
            surface.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "surface differs"):
                reconcile._finish(step, record, tmp, [raw, painted], upgrades=upgrades)
            surface.write_bytes(b"surface")
            record.step.return_value = step
            record.steps = [step]
            old = (dest / "mesh.json").read_bytes()
            final = dest / "pass-01.glb"
            final.write_bytes(b"keep")
            with patch.object(reconcile, "Run", return_value=record), \
                    patch.object(reconcile, "_owner_exited", return_value="owner exited"), \
                    patch.object(reconcile, "_collect", side_effect=[raw, painted, raw, painted]), \
                    patch.object(reconcile.acceptance, "Gates") as gates, \
                    patch.object(reconcile.artifacts, "recorded", return_value={}), patch("main.write"):
                gates.return_value.inspect.return_value = {"sha256": reconcile.sha(painted)}
                with self.assertRaisesRegex(ValueError, "Refusing to replace"):
                    reconcile.reconcile(self.root, record.manifest)
                self.assertEqual(final.read_bytes(), b"keep")
                self.assertEqual((dest / "mesh.json").read_bytes(), old)
                final.unlink()
                painted.write_bytes(b"painted")  # fresh server copy for the second collection
                self.assertEqual(reconcile.reconcile(self.root, record.manifest)["state"], "ok")
            self.assertEqual(final.read_bytes(), b"painted")
            report = json.loads((dest / "mesh.json").read_text())
            self.assertEqual(report["stages"][-1]["stage"], "vertex")
            self.assertEqual(report["outline"], {"front_iou": .9})
            self.assertEqual([w.split(":")[0] for w in report["warnings"]], ["MESH_PLATE", "MESH_FLAT_TOP", "MESH_VOLUME"])
            self.assertEqual((dest / "blender.log").read_text(), "original")

    def test_videofill_replays_its_plugin_with_the_exact_saved_prompt(self):
        raw = self.root / "pass-01.png"
        final = self.root / "video.mp4"
        source = self.root / "source.mp4"
        source.write_bytes(b"video fixture")
        record = SimpleNamespace(
            current={"inputs": {"source.mp4": {"path": source.name, "sha256": reconcile.step_cache.content(source)}}},
            store=SimpleNamespace(local=self.root.joinpath),
        )

        def finish(step, folder, resolve, render):
            self.assertEqual(step["work_side"], 832)
            self.assertEqual(folder, self.root)
            self.assertEqual(resolve(step["input"]), source)
            self.assertEqual(render({"fixture": True}), raw)
            return final

        step = {"kind": "videofill", "input": source.name, "pad": [8, 0, 0, 0]}
        module = importlib.import_module("capabilities.videofill.run")
        with patch.object(module, "run", side_effect=finish) as worker:
            self.assertEqual(reconcile._finish(step, record, self.root, [raw]), final)
        worker.assert_called_once()

    def fixture_record(self, *, state="running", batch=2, done=None):
        return SimpleNamespace(
            folder=self.folder, manifest="runs/fixture-run/manifest.json", state={"state": state, "error": "interrupted"},
            current={"id": "asset", "state": "running", "graphs": [{"prompt_id": "p1", "queue_id": "q1"}]},
            done=done or {}, step=Mock(return_value={"kind": "pose", "batch_size": batch}),
            steps=["earlier", "asset", "later"], verified=Mock(return_value=self.folder / "saved.png"),
            store=SimpleNamespace(relative=lambda path: path.relative_to(self.root).as_posix()),
        )

    def test_interrupted_changes_only_matching_stranded_checkpoint(self):
        for state, queue_id, entries in (
            ("ok", "q1", True), ("running", "other", True), ("running", "q1", False),
        ):
            record = self.fixture_record(state=state)
            if not entries:
                record.current["graphs"] = []
            with self.subTest(state=state, queue_id=queue_id, entries=entries), \
                    patch.object(reconcile, "Run", return_value=record), patch("main.write") as write, \
                    patch.object(reconcile, "_owner_exited") as owner:
                reconcile.interrupted(self.root, record.manifest, queue_id, "reason")
                owner.assert_not_called()
                write.assert_not_called()
        record = self.fixture_record()
        with patch.object(reconcile, "Run", return_value=record), patch("main.write") as write, \
                patch.object(reconcile, "_owner_exited") as owner:
            reconcile.interrupted(self.root, record.manifest, "q1", "reason")
        owner.assert_called_once_with(record)
        self.assertEqual(record.current["state"], "failed")
        write.assert_called_once_with(self.folder / "manifest.json", {"state": "interrupted", "error": "reason"})

    def test_reconcile_is_idempotent_for_matching_published_prompt_and_rejects_bad_states(self):
        record = self.fixture_record(state="ok", done={"older": {"graphs": [{"prompt_id": "p0"}]}})
        with patch.object(reconcile, "Run", return_value=record):
            self.assertEqual(reconcile.reconcile(self.root, record.manifest, prompt_id="p0"), {
                "ok": True, "state": "ok", "manifest": record.manifest, "result": "runs/fixture-run/saved.png",
                "already_collected": True,
            })
            record.verified.assert_called_once_with("older")
            with self.assertRaisesRegex(ValueError, "^Manifest does not match the broker prompt$"):
                reconcile.reconcile(self.root, record.manifest, prompt_id="missing")
            with self.assertRaisesRegex(ValueError, "^Expected a stranded run with recorded prompts$"):
                reconcile.reconcile(self.root, record.manifest, prompt_id="p1")
            record.state["state"] = "waiting"
            record.current["graphs"] = []
            with self.assertRaisesRegex(ValueError, "^Expected a stranded run with recorded prompts$"):
                reconcile.reconcile(self.root, record.manifest)

    def test_a_completed_fill_prompt_is_not_the_finished_layer_stack(self):
        import main

        for kind in ("layerise", "layerfill"):
            with self.subTest(kind=kind):
                record = self.fixture_record(state="interrupted", batch=1)
                record.step.return_value = {"kind": kind}
                command = f"./art retry {record.manifest}"
                with (patch.object(reconcile, "Run", return_value=record),
                      patch.object(reconcile, "_owner_exited", return_value="owner exited"),
                      patch.object(reconcile, "_collect") as collect):
                    with self.assertRaisesRegex(ValueError, f"^{kind} needs more work after its prompts") as error:
                        reconcile.reconcile(self.root, record.manifest, prompt_id="p1")
                    self.assertIn(command, str(error.exception))
                    collect.assert_not_called()

                record.root = self.root
                record.steps = [{"id": "asset", "kind": kind}]      # whole steps, as a run saves them
                record.observed = Mock(return_value=record.state)
                record.queue_id = Mock(return_value="q1")
                record.inner_run_id = Mock(return_value=None)
                record.summary = lambda _, status, extra: {"state": status, "prompts": ["p1"], **extra}
                args = SimpleNamespace(outputs=False, full=False, max_bytes=1000)
                with patch.object(main.comfy_triage, "triage", return_value={"prompt_status": "success"}):
                    result = main.run_status(record, args, {})
                self.assertEqual(result["collect"], command)

    def test_reconcile_publishes_batch_and_records_owner_check_and_remaining_steps(self):
        for batch in (1, 2):
            record = self.fixture_record(batch=batch, done={"earlier": {}})

            def collect(saved, graph, index, staging, count):
                self.assertEqual((saved, graph, index, count), (record, record.current["graphs"][0], 1, batch))
                for member, folder in enumerate(reconcile.contract.batch_dirs(staging, batch), 1):
                    folder.mkdir(exist_ok=True, parents=True)
                    (folder / "final.png").write_text(f"fixture-{member}")
                return staging / "final.png"

            def inspect(path, *, leaf):
                return {"bytes": len(path.read_bytes()), "leaf": leaf}

            def run():
                with patch.object(reconcile, "Run", return_value=record), \
                        patch.object(reconcile.server, "queue", return_value={"running": 0, "pending": 0}), \
                        patch.object(reconcile, "_owner_exited", return_value="owner exited"), \
                        patch.object(reconcile, "_collect", side_effect=collect), \
                        patch.object(reconcile.acceptance, "Gates", return_value=SimpleNamespace(inspect=inspect)), \
                        patch.object(reconcile, "inventory", return_value={"saved": "asset"}), \
                        patch.object(reconcile.artifacts, "recorded", return_value={"default": "final.png"}), \
                        patch("main.write") as write:
                    result = reconcile.reconcile(self.root, record.manifest, prompt_id="p1")
                write.assert_called_once_with(self.folder / "manifest.json", record.state)
                return result

            self.assertEqual(run(), {"ok": True, "state": "interrupted", "manifest": record.manifest,
                                     "result": "runs/fixture-run/asset/final.png", "remaining": 1,
                                     "owner_check": "owner exited"})
            self.assertEqual(record.state, {"state": "interrupted", "reconciled": {"owner_check": "owner exited", "step": "asset"}})
            self.assertEqual(record.current["result"], {"bytes": 9, "leaf": "final.png",
                                                        "path": "runs/fixture-run/asset/final.png"})
            self.assertEqual(record.current["files"], {"saved": "asset"})
            self.assertEqual(record.current["outputs"], {"default": "final.png"})
            record.verified.assert_called_once_with("earlier")
            if batch == 1:
                self.assertNotIn("batch", record.current)
            else:
                self.assertEqual([member["leaf"] for member in record.current["batch"]], ["final.png", "batch/0002/final.png"])
                self.assertEqual((self.folder / "asset/batch/0002/final.png").read_text(), "fixture-2")
                (self.folder / "asset/final.png").write_text("keep")
                with self.assertRaisesRegex(ValueError, "^Refusing to replace a changed output"):
                    run()
                self.assertEqual((self.folder / "asset/final.png").read_text(), "keep")
