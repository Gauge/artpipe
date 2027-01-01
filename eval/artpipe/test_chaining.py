"""Small, offline handoffs across independent execution, planning and review calls."""
import contextlib
import io
import json
import os
from pathlib import Path
import signal
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import broker
import broker_runner
import contract
import execution
import held
import job_queue
import main
import runs


def particles(name="source"):
    return dict(id=name, kind="particles", size=[16, 16], count=3, seed=17, preview=False)


class Chains(unittest.TestCase):
    def setUp(self):
        scratch = ROOT / "data/artpipe/tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(dir=scratch)))
        self.home = self.root / "runtime"
        self.enterContext(mock.patch.object(main, "ROOT", self.root))
        self.enterContext(mock.patch.object(main, "OUT", self.home / "output/artpipe"))
        self.enterContext(mock.patch.object(execution, "fingerprint", return_value={"test": "1"}))
        self.enterContext(contextlib.redirect_stderr(io.StringIO()))

    def test_checkpoint_retries_a_windows_sharing_conflict(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "manifest.json"
            target.write_text('{"state":"queued"}', encoding="utf-8")
            blocked = PermissionError("busy fixture")
            blocked.winerror = 5
            original = Path.replace

            def replace(source, dest):
                if replace.attempts == 0:
                    replace.attempts += 1
                    raise blocked
                return original(source, dest)

            replace.attempts = 0
            with (mock.patch.object(main, "os", wraps=os) as windows, mock.patch.object(Path, "replace", replace),
                  mock.patch.object(main.time, "sleep") as pause):
                windows.name = "nt"
                main.write(target, {"state": "done", "label": "étude 雪"})
            pause.assert_called_once()
            self.assertEqual(json.loads(target.read_text(encoding="utf-8")), {"state": "done", "label": "étude 雪"})

    """Boundary cases of paths.py that need no Git, server or weights."""

    def cli(self, *args):
        with mock.patch.object(sys, "argv", ["art", *args]):
            return main.main()

    def record(self, result):
        return runs.Run(self.root, result["manifest"], self.home)

    def test_retarget_warning_survives_a_later_step(self):
        message = "Right forearm stays still despite motion in the clip."
        dispatch = execution.dispatch

        def simulate(step, dest, *args, **kwargs):
            if step["kind"] == "particles":
                return dispatch(step, dest, *args, **kwargs)
            (dest / "mapping.json").write_text(json.dumps({"warnings": [message]}))
            (dest / "glbcheck.json").write_text("{}")
            path = dest / "animated.glb"
            path.write_bytes(b"test")
            return path, {"sha256": main.input_digest(path, self.home)}

        (self.root / "skin.glb").touch()
        (self.root / "clip.bvh").touch()
        self.enterContext(mock.patch("installation.Plan.require"))
        with mock.patch.object(execution, "dispatch", simulate), mock.patch.object(contract, "step"):
            for step in (dict(kind="retarget", input="skin.glb", motion="clip.bvh"),
                         dict(kind="textmotion", device="cpu", rig="skin.glb", prompt="wave", seed=17)):
                result = main.run({"steps": [dict(id="move", **step), particles()]})
                self.assertEqual(result["warnings"], {"move": [message]})
                self.assertEqual(self.record(result).warnings(), result["warnings"])

    def test_primary_named_typed_and_legacy(self):
        one = particles()
        two = dict(id="uv", kind="flipbook", input="@source/atlas")
        job = {"steps": [one, two]}
        planned = main.plan(job)
        self.assertEqual(planned["outputs"]["source"]["atlas"], dict(type="atlas", path="atlas.json"))
        run = self.record(main.run(job))
        ref = "@" + run.folder.name + ":source"
        outputs = self.cli("status", run.manifest, "--outputs")["outputs"]["source"]
        self.assertEqual(outputs["sheet"]["type"], "image")
        for suffix in ("", "/primary", "/sheet", "/atlas.png", "/=image", "/frames/0000.png"):
            main.plan({"goal": "normalmap", "input": ref + suffix})
        for suffix in ("/atlas.json", "/atlas", "/=atlas"):
            main.plan({"goal": "flipbook", "input": ref + suffix})
        bound = main.bind_inputs({"goal": "atlas", "input": "$frames"}, json.dumps({"frames": ref + "/frames"}))
        self.assertTrue(main.plan(bound)["ok"])
        self.assertTrue(main.can_overlap(bound["steps"][0], {}))
        for bad in ("/=audio", "/../sheet", "/unknown", "/frames/0999.png", "/atlas"):
            with self.subTest(bad=bad), self.assertRaises((OSError, ValueError)):
                main.plan({"goal": "normalmap", "input": ref + bad})
        with self.assertRaisesRegex(ValueError, "earlier"):
            main.validate({"steps": [two, one]})
        # Previous versions published paths and SHA-256 inventory only.
        del run.done["source"]["outputs"]
        main.write(run.folder / "manifest.json", run.state)
        follow = self.record(main.run({"goal": "animexport", "input": ref + "/=atlas"}))
        row = follow.done["asset"]["inputs"][ref + "/=atlas"]
        self.assertEqual(row["origin"], dict(run=run.folder.name, step="source", seed=17,
                                             kind="particles", type="atlas"))
        self.assertEqual(row["sha256"], run.done["source"]["files"]["atlas.json"])
        review = main.read_job(follow.bundle(["asset"])["review"])
        self.assertEqual(review["assets"][0]["origins"][ref + "/=atlas"], row["origin"])
        self.assertEqual(follow.verified("asset", "sheet.png").read_bytes(), run.verified("source").read_bytes())
        run.verified("source").write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "changed output"):
            main.plan({"goal": "normalmap", "input": ref + "/sheet"})
        with self.assertRaisesRegex(ValueError, "changed output"):
            main.plan({"goal": "animexport", "input": ref + "/atlas"})

    def test_outline_primary_survives_reference_bundle_and_recovery(self):
        from PIL import Image

        Image.new("RGB", (64, 64), (41, 115, 170)).save(self.root / "picture.png")
        mask = Image.new("L", (64, 64))
        mask.paste(255, (5, 15, 25, 40))
        mask.save(self.root / "mark.png")
        outline = dict(id="outline", kind="repaint", method="paint", input="picture.png",
                       mask="mark.png", outline_only=True, seed=17)
        next_step = dict(id="read", kind="normalmap", input="@outline/target.png", seed=17)
        job = {"steps": [outline, next_step]}
        dispatch = execution.dispatch

        def interrupt(step, dest, *args, **kwargs):
            if step["id"] == "read":
                Image.new("RGB", (1, 1), (17, 19, 23)).save(dest / "normal.png")
                raise ValueError("test interruption")
            return dispatch(step, dest, *args, **kwargs)

        with mock.patch.object(execution, "dispatch", interrupt), self.assertRaises(RuntimeError) as error:
            main.run(job)
        run = runs.Run(self.root, error.exception.manifest, self.home)
        status = self.cli("status", run.manifest, "--outputs")["outputs"]["outline"]
        self.assertEqual(status["primary"]["path"], "outline-preview.png")
        self.assertNotIn("retouched", status)
        self.assertTrue(run.bundle(["outline"])["ok"])
        main.plan({"goal": "normalmap", "input": f"@{run.folder.name}:outline/target.png"})
        recovery = self.cli("recover", run.manifest, "--save", "again")
        self.assertEqual(list(recovery["carried"]), ["outline"])
        recovered = self.record(main.run(main.read_job(recovery["job"])))
        self.assertEqual(list(recovered.done), ["read"])
        with Image.open(recovered.verified("read")) as image:
            self.assertEqual(image.size, (64, 64))

    def test_optional_encodings_do_not_change_names(self):
        mesh = contract.declaration(dict(kind="shadowproxy"), {})
        self.assertEqual(mesh["named"]["mesh"]["path"], "proxy.glb")
        sheet = contract.declaration(dict(particles(), image_formats=["avif"]), {})
        self.assertEqual(sheet["named"]["atlas"]["path"], "atlas.json")
        self.assertEqual(sheet["named"]["sheet"]["path"], "atlas.png")
        self.assertEqual(sheet["outputs"]["atlas.avif"], "image")

    def test_unanswered_step_lets_the_others_finish_and_stays_open(self):
        import whole_edit

        job = {"steps": [dict(particles(), id="ask"), dict(id="uv", kind="flipbook", input="@ask/=atlas"), dict(particles(), id="other")]}
        dispatch = execution.dispatch

        def ask(step, *args, **kwargs):
            if step["id"] == "ask":
                raise whole_edit.NeedsEditAnswer("Nothing was joined.")
            return dispatch(step, *args, **kwargs)

        with mock.patch.object(execution, "dispatch", ask):
            result = main.run(job)
        self.assertFalse(result["ok"])
        run = self.record(result)
        self.assertEqual([row["state"] for row in run.state["steps"]], ["failed", "skipped", "ok"])
        self.assertEqual(set(run.unanswered), {"ask", "uv"})
        self.assertEqual(run.summary()["state"], "failed")
        notes = []
        self.assertEqual([step["id"] for step in run.remaining(notes=notes)["steps"]], ["ask", "uv"])
        self.assertEqual(len(notes), 1)
        self.assertIn("Nothing was joined.", notes[0])

    def test_failure_then_retry_and_combined_review(self):
        job = {"steps": [particles(), dict(id="uv", kind="flipbook", input="@source/=atlas")]}
        dispatch = execution.dispatch

        def fail(step, *args, **kwargs):
            if step["id"] == "uv":
                raise ValueError("interrupted second step")
            return dispatch(step, *args, **kwargs)

        with mock.patch.object(execution, "dispatch", fail), self.assertRaises(RuntimeError) as error:
            main.run(job)
        parent = runs.Run(self.root, error.exception.manifest, self.home)
        self.assertEqual(parent.summary()["bundle"], ["source"])
        self.assertTrue(parent.bundle(["source"])["ok"])
        with self.assertRaises(ValueError):
            parent.bundle(["uv"])
        recovered = self.cli("recover", parent.manifest, "--save", "again")
        self.assertEqual(list(recovered["bundle"]), ["source", "uv"])
        result = main.run(main.read_job(recovered["job"]))
        retry = self.record(result)
        expected = parent.summary()["health"]["source"]
        self.assertEqual(result["health"]["source"], expected)
        self.assertEqual(self.cli("status", retry.manifest)["health"]["source"], expected)
        self.assertEqual(list(retry.done), ["uv"])
        self.assertEqual(retry.summary()["bundle"], ["source", "uv"])
        self.assertEqual(retry.summary()["done"], 2)
        review = main.read_job(retry.bundle(["source", "uv"])["review"])
        self.assertEqual(review["assets"][0]["manifest"], parent.manifest)
        self.assertEqual(review["assets"][0]["provenance"], parent.done["source"]["provenance"])
        main.plan({"goal": "flipbook", "input": f"@{retry.folder.name}:source/atlas"})
        parent.verified("source", "atlas.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "changed output"):
            retry.bundle(["source"])

    def test_after_a_cancel_no_later_step_starts_and_the_first_is_kept(self):
        dispatch, asked, sent = execution.dispatch, [], []

        def cancelled(graph, *_, **__):
            sent.append(graph)
            raise broker_runner.Cancelled("Prompt 1 cancelled")

        def step(job, dest, resolve, render, *args, **kwargs):
            asked.append(job["id"])
            for _ in range(2):                          # a step that goes on without a drawing it wanted
                with contextlib.suppress(RuntimeError):
                    render({})
            return dispatch(job, dest, resolve, render, *args, **kwargs)
        job = {"steps": [particles("a"), particles("b"), particles("c")]}
        with mock.patch.object(execution, "dispatch", step), mock.patch.object(main, "execute", cancelled), \
                self.assertRaisesRegex(RuntimeError, "Prompt 1 cancelled. a keeps what was drawn before that. Not started: 2 later steps") as error:
            main.run(job)
        self.assertEqual((asked, len(sent)), (["a"], 1))
        run = runs.Run(self.root, error.exception.manifest, self.home)
        self.assertEqual(run.summary()["bundle"], ["a"])
        self.assertEqual([s["id"] for s in run.remaining()["steps"]], ["b", "c"])
        with mock.patch.object(execution, "dispatch", step), mock.patch.object(main, "execute", cancelled):
            self.assertTrue(main.run({"steps": [particles("a")]})["ok"])         # nothing comes after it

    def test_a_finished_step_can_be_redone_with_what_uses_it(self):
        dispatch = execution.dispatch

        def fail(step, *args, **kwargs):
            if step["id"] == "last":
                raise ValueError("nothing good enough")
            return dispatch(step, *args, **kwargs)

        job = {"steps": [particles("a"), particles("b"), dict(id="uv", kind="flipbook", input="@a/=atlas"), particles("last")]}
        with mock.patch.object(execution, "dispatch", fail), self.assertRaises(RuntimeError) as error:
            main.run(job)
        run = runs.Run(self.root, error.exception.manifest, self.home)
        self.assertEqual([s["id"] for s in run.remaining()["steps"]], ["last"])
        again = run.remaining(again="a", seed=99)
        self.assertEqual([s["id"] for s in again["steps"]], ["a", "uv", "last"])
        self.assertEqual((again["steps"][0]["seed"], again["steps"][1]["input"]), (99, "@a/=atlas"))
        self.assertEqual(list(again["carried"]), ["b"])
        finished = self.record(main.run(again))
        self.assertEqual(finished.summary()["bundle"], ["b", "a", "uv", "last"])
        with self.assertRaisesRegex(ValueError, "No step gone in this run"):
            run.remaining(again="gone")

    def test_a_failed_step_ends_only_those_that_need_it(self):
        dispatch, asked = execution.dispatch, []

        def fail(step, *args, **kwargs):
            asked.append(step["id"])
            if step["id"] in ("b", "e"):
                raise error(step["id"] + " broke")
            return dispatch(step, *args, **kwargs)

        job = {"steps": [particles("a"), particles("b"), dict(id="c", kind="flipbook", input="@b/=atlas"), particles("d"),
                         particles("e"), dict(id="f", kind="flipbook", input="@d/=atlas"), dict(id="g", kind="flipbook", input="@c/=image")]}
        job["steps"].pop()
        for overlap in (False, True):
            for error, ran in ((ValueError, "abdef"), (broker_runner.Cancelled, "ab"), (ConnectionRefusedError, "ab")):
                asked.clear()
                with self.subTest(error=error.__name__, overlap=overlap), mock.patch.object(execution, "dispatch", fail):
                    with self.assertRaises(RuntimeError) as raised:
                        main.run(job, overlap_cpu=overlap)
                    self.assertEqual("".join(asked), ran)
                    run = runs.Run(self.root, raised.exception.manifest, self.home)
                    self.assertEqual((run.state["state"], run.current["id"]), ("failed", "b"))
                    self.assertEqual("".join(sorted(run.done)), "adf" if len(ran) > 2 else "a")
                    if len(ran) > 2:
                        self.assertRegex(run.state["error"], "(?s)^b broke.*do not need b: d, f.*e failed too: e broke")
                        rest = run.remaining()
                        self.assertEqual([s["id"] for s in rest["steps"]], ["b", "c", "e"])
        self.assertEqual(set(self.record(main.run(rest)).done), {"b", "c", "e"})

    def test_what_ends_a_later_step_ends_the_run_as_it_would_have_alone(self):
        """b fails, d and e do not need it. d is stopped, each time in another way, and the order of events is kept."""
        job = {"steps": [particles("a"), particles("b"), dict(id="c", kind="flipbook", input="@b/=atlas"), particles("d"), particles("e")]}
        dispatch, asked, seen = execution.dispatch, [], {}

        def step(job, dest, resolve, render, route, report, state, *args, **kwargs):
            asked.append(job["id"])
            if job["id"] == "b":
                raise ValueError("b broke")
            if job["id"] == "d":
                if ends in ("wait", "signal"):
                    report["graphs"].append({"prompt_id": "p1", "queue_id": "q1"})
                    args[4]()                           # the checkpoint that `execute` writes after it has sent a prompt
                    run = self.record(state)
                    seen[ends] = run.current["id"], run.queue_id(), run.queue_scope().partition("/")[2]
                if ends == "wait":
                    report["graphs"][-1]["waiting"] = True
                    raise TimeoutError("p1 is still drawn")
                if ends == "signal":
                    os.kill(os.getpid(), signal.SIGTERM)
                if ends == "cancel":
                    raise broker_runner.Cancelled("taken back")
                report["cancelled"] = "Prompt 1 cancelled"          # it goes on with what it has
            return dispatch(job, dest, resolve, render, route, report, state, *args, **kwargs)

        def run():
            started = []
            asked.clear()
            with mock.patch.object(execution, "dispatch", step):
                try:
                    result = main.run(job, on_start=started.append)
                except (RuntimeError, SystemExit) as exc:
                    result = exc
            self.assertEqual("".join(asked), "abd")     # nothing starts after the stop
            return result, runs.Run(self.root, started[0], self.home)

        for ends, state, rows, done in (("soft", "failed", "fo", "ad"), ("cancel", "failed", "ff", "a"),
                                        ("wait", "waiting", "fw", "a"), ("signal", "interrupted", "fi", "a")):
            with self.subTest(ends=ends):
                result, record = run()
                self.assertEqual(record.state["state"], state)
                self.assertEqual(record.state["steps"][-1]["state"][0] + record.state["unpublished"][-1]["state"][0], rows)
                self.assertEqual(record.state["steps"][-1]["error"], "b broke")
                self.assertEqual("".join(record.done), done)
                self.assertEqual(record.state.get("cancelled", False), ends in ("soft", "cancel"))
                left = ["b", "c", *([] if ends == "soft" else ["d"]), "e"]
                self.assertEqual([s["id"] for s in record.remaining(prompt_state=lambda key: ("error", None))["steps"]], left)
                if ends in ("soft", "cancel"):
                    self.assertTrue(broker_runner.cancelled(result))
                if ends != "signal":
                    self.assertIn("Before that b failed: b broke", record.state["error"])
                if ends == "soft":
                    self.assertIn("d keeps what was drawn before that. Not started: e", record.state["error"])
                if ends in ("wait", "signal"):
                    self.assertEqual((seen[ends], record.current["id"]), (("d", "q1", "d"), "d"))
                    for answer in ("running", "pending"):       # drawn on by the server, so nothing is asked for twice
                        with self.assertRaisesRegex(ValueError, f"Prompt p1 is {answer}"):
                            record.remaining(prompt_state=lambda key: (answer, None))
                    with self.assertRaisesRegex(ValueError, "p1 succeeded. Use ./art retry"):
                        record.remaining(prompt_state=lambda key: ("success", {}))
                    with self.assertRaisesRegex(ValueError, "Unresolved prompt p1"), contextlib.redirect_stdout(io.StringIO()):
                        job_queue._recover(self.root, record.manifest, lambda path: {}, True, self.home)
                if ends == "wait":
                    self.assertEqual((result["state"], result["prompt_id"]), ("waiting", "p1"))
                if ends == "signal":
                    self.assertEqual(record.state["interruption"]["step"], "d")
                    record.state["unpublished"][-1]["graphs"][-1]["endpoint"] = "sandbox"
                    main.write(record.folder / "manifest.json", record.state)
                    with self.assertRaisesRegex(ValueError, "Check sandbox prompt p1"):
                        self.record(record.state).remaining(prompt_state=lambda key: ("error", None))

    def test_a_later_prompt_that_is_still_drawn_holds_recovery_back(self):
        original = self.record(main.run({"steps": [particles("a"), particles("b")]}))
        state = original.state
        state["steps"] = [dict(id="a", state="failed", graphs=[])]
        state.update(state="failed", unpublished=[dict(id="b", state="failed", graphs=[{"prompt_id": "p1", "waiting": True}])])
        main.write(original.folder / "manifest.json", state)
        run = self.record(state)
        with self.assertRaisesRegex(ValueError, "Prompt p1 is running"):
            run.remaining(prompt_state=lambda key: ("running", None))
        self.assertEqual([s["id"] for s in run.remaining(prompt_state=lambda key: ("error", None))["steps"]], ["a", "b"])

    def test_a_pixel_picture_says_that_it_has_no_real_grid(self):
        def draw(step, dest, *args, **kwargs):
            path = dest / "asset.png"
            path.write_bytes(b"picture")
            return path, {"sha256": main.input_digest(path, self.home)}

        self.enterContext(mock.patch("installation.Plan.require"))
        self.enterContext(mock.patch("ways.require_card"))
        self.enterContext(mock.patch.object(main, "diagnostic_hardware", return_value={"devices": [{"type": "cuda"}]}))
        self.enterContext(mock.patch.object(main.comfy_graphs, "preflight", return_value={"ok": True}))
        self.enterContext(mock.patch.object(execution, "dispatch", draw))
        brief = dict(prompt="a brass lantern", engine="klein", steps=12, sampler="euler", scheduler="normal", size=[1024, 1024], seed=3)
        for goal, said in (("pixel", True), ("sprite", False)):
            with self.subTest(goal=goal):
                result = main.run({"goal": goal, **brief})
                notes = " ".join(sum(result["warnings"].values(), []))
                self.assertEqual("1024 x 1024 px in pixel style" in notes and "./art route pixelize" in notes, said)
        result = main.run({"goal": "pixel", **brief, "size": 512})
        self.assertIn("512 x 512 px in pixel style", " ".join(sum(result["warnings"].values(), [])))

    def test_unpublished_step_survives_two_recoveries(self):
        original = self.record(main.run({"steps": [particles("a"), particles("b"), particles("c")]}))
        state = original.state
        background = state["steps"].pop()
        background["health"] = {"checks": []}
        background["result"]["warnings"] = ["check motion"]
        state["steps"][-1] = dict(id="b", state="failed", graphs=[])
        state.update(state="failed", unpublished=[background])
        main.write(original.folder / "manifest.json", state)
        partial = self.record(state)
        self.assertEqual(partial.summary()["bundle"], ["a", "c"])
        first = partial.remaining()
        self.assertEqual([s["id"] for s in first["steps"]], ["b"])
        with mock.patch.object(execution, "dispatch", side_effect=ValueError("stopped")):
            with self.assertRaises(RuntimeError) as error:
                main.run(first)
        second = runs.Run(self.root, error.exception.manifest, self.home).remaining()
        self.assertEqual(first["carried"], second["carried"])
        self.assertEqual(set(main.plan(second)["outputs"]), {"a", "b", "c"})
        finished = self.record(main.run(second))
        self.assertEqual(finished.summary()["warnings"], {"c": ["check motion"]})
        self.assertEqual(finished.summary()["done"], 3)
        self.assertTrue(finished.bundle(["a", "b", "c"])["ok"])
        background["health"]["checks"].append("changed")
        main.write(original.folder / "manifest.json", state)
        with self.assertRaisesRegex(ValueError, "changed recovered step"):
            finished.bundle(["c"])

    def test_broker_status_and_read_batch_leave_jobs_untouched(self):
        queue = broker.Broker(self.home)
        jobs = [queue.submit({}, n) for n in (0, 1, 2)]
        for index, key in enumerate(jobs):
            name = f"test{index}"
            folder = main.OUT / name
            folder.mkdir(parents=True)
            main.write(folder / "manifest.json", dict(
                id=name, state="running", owner=broker.owner(), manifest=main.rel(folder / "manifest.json"),
                job={"steps": [particles()]},
                steps=[dict(id="source", state="running", graphs=[{"queue_id": key}])]))
        with mock.patch.object(broker, "positions", wraps=broker.positions) as snapshots:
            rows = self.cli("status", "test0", "test1", "test2")["runs"]
            snapshots.assert_called_once()
        self.assertEqual([row["queue"]["position"] for row in rows], [3, 2, 1])
        for row, key in zip(rows, jobs):
            self.assertEqual(row["state"], "queued")
            self.assertTrue(row["runner"]["pid"])
            if broker.owner()["birth"]:
                self.assertTrue(row["runner"]["alive"])
            self.assertTrue(queue.queued(key))
        self.assertEqual(self.cli("status", "test1", "--full")["queue"]["id"], jobs[1])
        with mock.patch.object(main, "doctor", return_value={"ok": True}):
            detail = self.cli("doctor", "--run", "test1")
        self.assertEqual(detail["broker_queue"], rows[1]["queue"])

    def test_nested_describe_and_planning(self):
        info = self.cli("describe", "animqa", "atlaspack", "animexport", "cutoutrig", "mixpreview",
                        *held.offered(["environment"]), "animate", "--full")["step_fields"]
        self.assertEqual(info["animqa"]["types"]["max_slide_px"], "num")
        self.assertEqual(info["atlaspack"]["types"]["trim"], "bool")
        self.assertEqual(info["animexport"]["types"]["texturepacker"], "hash|array|both")
        self.assertEqual(info["cutoutrig"]["nested"]["bones"]["*"]["keys?"][0]["frame"], "int")
        self.assertEqual(info["mixpreview"]["nested"]["placements"][0]["loop?"], "bool")
        if held.on():
            self.assertIn("conditions", info["environment"])
        for key in ({"frame": 1, "x": False}, {"frame": "0"}, {"frame": 3}, {"frame": 0, "opactiy": 0}):
            with self.subTest(key=key), self.assertRaises(ValueError):
                main.validate({"goal": "animate", "count": 3,
                               "parts": [{"input": "$image", "name": "piece", "keys": [key]}]}, slots={})
        with self.assertRaisesRegex(ValueError, "physical" if held.on() else held.SAID):
            main.validate({"goal": "environment", "input": "$sky", "samples": 8}, slots={})

    def test_channel_and_sheet_handoffs(self):
        lit = dict(id="a", kind="litsprite", input="$first")
        rgb = dict(id="b", kind="normalmap", input="$second")
        atlas = dict(id="c", kind="mapatlas", albedo=["$first", "$second"], normal=["@a/normal", "@b"])
        main.validate({"steps": [lit, rgb, atlas]}, slots={})
        main.validate({"steps": [lit, dict(lit, id="b", input="$second"),
                                 dict(atlas, normal=["@a/normal.png", "@b/normal"])]}, slots={})
        source = dict(id="pack", kind="atlaspack", input="@source/frames", trim=True)
        consumer = dict(id="meta", kind="animmeta", input="@source/atlas", target="@pack")
        self.assertTrue(main.plan({"steps": [particles(), source, consumer]})["ok"])
        self.assertTrue(main.plan({"steps": [particles(), source, dict(id="export", kind="animexport", input="@pack")]})["ok"])
        for opts in ({"events": [{"frame": 3, "tag": "tick"}]}, {"frame_map": [1, 3, 0]},
                     {"sockets": {"tip": [None, None]}}):
            with self.subTest(opts=opts), self.assertRaisesRegex(ValueError, "3 frames|frame .*3"):
                main.plan({"steps": [particles(), dict(id="tag", kind="animmeta", input="@source/atlas", **opts)]})

    def test_banks_and_kit_selectors(self):
        kit = dict(id="kit", kind="uisound", cues=["confirm"])
        bank = dict(id="bank", kind="sfxvar", input="@kit/cues/confirm", count=2)
        run = self.record(main.run({"steps": [kit, bank]}))
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            main.plan({"goal": "audioqa", "input": f"@{run.folder.name}:bank/=audio"})

    def test_animqa_loop_preview_chains_when_input_is_a_known_tiny_loop(self):
        from PIL import Image

        def save_strip(name, side):
            strip = Image.new("RGBA", (side * 4, side), (0, 0, 0, 0))
            for i in range(4):
                for y in range(side // 6, side - side // 6):
                    for x in range(side // 6 + (i % 2), side - side // 6 + (i % 2)):
                        strip.putpixel((i * side + x, y), (200, 90 + i * 20, 50, 255))
            strip.save(self.root / name)

        save_strip("tiny.png", 16)
        save_strip("large.png", 64)

        # Tiny looping sprite: same-job and cross-run @RUN:STEP/loop-preview-800.png both work.
        tiny_qa = dict(id="qa", kind="animqa", input="tiny.png", columns=4, loop=True, seed=17)
        self.assertIn("loop-preview-800.png", contract.outputs(tiny_qa, {}, self.root.joinpath))
        self.assertNotIn("loop-preview-800.png", contract.outputs(tiny_qa, {}))
        follow = dict(id="nm", kind="normalmap", input="@qa/loop-preview-800.png", seed=17)
        self.assertTrue(main.plan({"steps": [tiny_qa, follow]})["ok"])
        tiny_run = self.record(main.run({"steps": [tiny_qa, follow]}))
        self.assertTrue(tiny_run.verified("nm").is_file())
        tiny_out = self.cli("status", tiny_run.manifest, "--outputs")["outputs"]["qa"]
        self.assertEqual(tiny_out["loop-preview-800"], {"type": "image", "path": "loop-preview-800.png"})
        ref = f"@{tiny_run.folder.name}:qa/loop-preview-800.png"
        self.assertTrue(main.plan({"goal": "normalmap", "input": ref})["ok"])
        cross = self.record(main.run({"steps": [dict(id="nm", kind="normalmap", input=ref, seed=17)]}))
        self.assertTrue(cross.verified("nm").is_file())

        # Large sprites cannot promise a same-job preview either.
        large_qa = dict(id="qa", kind="animqa", input="large.png", columns=4, loop=True, seed=17)
        with self.assertRaisesRegex(ValueError, "loop-preview-800.png unavailable"):
            main.plan({"steps": [large_qa, follow]})
        large_run = self.record(main.run({"steps": [large_qa]}))
        large_out = self.cli("status", large_run.manifest, "--outputs")["outputs"]["qa"]
        self.assertNotIn("loop-preview-800", large_out)
        with self.assertRaises(ValueError):
            main.plan({"goal": "normalmap", "input": f"@{large_run.folder.name}:qa/loop-preview-800.png"})

        one = dict(tiny_qa, columns=1)
        with self.assertRaisesRegex(ValueError, "at least two frames"):
            main.plan({"steps": [one, follow]})

        inherited = self.root / "inherited"
        (inherited / "frames").mkdir(parents=True)
        with Image.open(self.root / "tiny.png") as strip:
            for i in range(4):
                strip.crop((16 * i, 0, 16 * (i + 1), 16)).save(inherited / "frames" / f"{i:04d}.png")
        (inherited / "frames.json").write_text(json.dumps({
            "schema": "artpipe.frames.v1", "size": [16, 16], "anchor": [8, 15],
            "fps": 8, "loop": False, "blend": "normal", "count": 4,
        }))
        inherited_qa = {k: v for k, v in tiny_qa.items() if k not in ("columns", "loop")}
        inherited_qa["input"] = "inherited/frames.json"
        with self.assertRaisesRegex(ValueError, "loop-preview-800.png unavailable"):
            main.plan({"steps": [inherited_qa, follow]})

        # Non-looping check: preview is neither declared nor written.
        noloop_qa = dict(id="qa", kind="animqa", input="tiny.png", columns=4, loop=False, seed=17)
        self.assertNotIn("loop-preview-800.png", contract.outputs(noloop_qa, {}, self.root.joinpath))
        with self.assertRaisesRegex(ValueError, "loop-preview-800.png unavailable"):
            main.plan({"steps": [noloop_qa, follow]})
