"""Read-only status waiting with a fake clock and a changing manifest."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import main
from runs import Run


class StatusWait(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.run_id = "20261223T120000Z-abcd1234"
        self.path = self.root / "output/artpipe" / self.run_id / "manifest.json"
        self.path.parent.mkdir(parents=True)
        self.args = SimpleNamespace(manifest=[self.run_id], wait=240, max_bytes=2048, outputs=False, full=False)
        self.now = 0

    def save(self, state):
        row = {"id": "draw", "state": state, "graphs": [],
               "result": {"path": f"output/artpipe/{self.run_id}/draw/pass-01.png"}}
        self.path.write_text(json.dumps({
            "state": state, "id": self.run_id, "manifest": self.path.relative_to(self.root).as_posix(),
            "job": {"steps": [{"id": "draw", "kind": "image"}]},
            "steps": [row],
        }))

    def snapshot(self, queue=None):
        record = Run(self.root, self.run_id, self.root)
        return [(record, {record.queue_scope(): queue} if queue else {})]

    def tick(self, seconds):
        self.now += seconds

    def test_status_only_asks_the_recorded_server_and_keeps_saved_state_on_failure(self):
        import comfy_server

        self.save("waiting")
        self.args.wait = None
        record, _ = self.snapshot()[0]
        record.current["graphs"] = [{"prompt_id": "private"}]
        remote = {"type": "comfy", "url": "https://user:secret@other.invalid/x?key=secret"}
        record.state["config"] = {"roles": {"generate": "old"}, "endpoints": {"old": remote}}
        with (patch.object(main, "status_records", return_value=[(record, {})]),
              patch.object(comfy_server, "stopped", return_value=False),
              patch.object(comfy_server, "prompt_state", side_effect=ConnectionRefusedError()) as ask):
            row = main.statuses(self.args)
            ask.assert_not_called()
            self.assertIn("other.invalid:443", row["server_notice"])
            self.assertNotIn("secret", str(row))
            self.assertEqual(row["state"], "waiting")
            remote["url"] = comfy_server.URL
            with patch.dict(comfy_server.COMFY, terms_ok=False):
                self.assertIn("terms", main.statuses(self.args)["server_notice"])
                ask.assert_not_called()
            row = main.statuses(self.args)
            ask.assert_called_once_with("private")
            self.assertIn(comfy_server.COMFY["host"], row["server"])
            self.assertIn("saved", row["server_notice"])
            self.assertEqual(row["state"], "waiting")

    def drawn(self, state):
        self.save(state)
        record, _ = self.snapshot()[0]
        record.current["graphs"] = [{"prompt_id": "private"}]
        return record

    def test_a_stopped_local_server_has_lost_the_prompt(self):
        import comfy_server

        self.args.wait = None
        with (patch.object(main, "status_records", return_value=[(self.drawn("waiting"), {})]),
              patch.object(comfy_server, "stopped", return_value=True),
              patch.object(comfy_server, "prompt_state", side_effect=ConnectionRefusedError())):
            row = main.statuses(self.args)
        self.assertEqual((row["state"], row["ok"], row["prompt_status"]), ("interrupted", False, "unknown"))
        self.assertIn("recover", row["next"])
        self.assertNotIn("server_notice", row)

    def test_a_failed_run_keeps_its_saved_cause_when_no_server_answers(self):
        import comfy_server

        self.args.wait = None
        record = self.drawn("failed")
        record.current["graphs"][0]["diagnosis"] = {"cause": "missing_model", "message": "saved"}
        for answer, terms in ((TimeoutError(), True), (AssertionError("asked"), False)):
            with (patch.object(main, "status_records", return_value=[(record, {})]),
                  patch.dict(comfy_server.COMFY, terms_ok=terms),
                  patch.object(comfy_server, "prompt_state", side_effect=answer)):
                row = main.statuses(self.args)
            self.assertEqual((row["state"], row["diagnosis"]["cause"]), ("failed", "missing_model"))
            self.assertIn("saved state", row["server_notice"])

    def test_wait_goes_on_after_a_slow_answer_and_ends_where_asking_cannot_help(self):
        import comfy_server

        record = self.drawn("waiting")
        self.args.wait = 60
        answers = [TimeoutError(), TimeoutError(), ("success", {})]
        with (patch.object(main, "status_records", return_value=[(record, {})]),
              patch.object(main.time, "monotonic", side_effect=lambda: self.now),
              patch.object(main.time, "sleep", side_effect=self.tick),
              patch.object(comfy_server, "prompt_state", side_effect=answers) as ask):
            self.assertEqual(main.statuses(self.args)["state"], "ready")
            self.assertEqual(ask.call_count, 3)
            record.state["config"] = {"roles": {"generate": "old"}, "endpoints": {"old": {"url": "https://other.invalid"}}}
            before = self.now
            self.assertIn("other.invalid", main.statuses(self.args)["server_notice"])
            self.assertEqual((ask.call_count, self.now), (3, before))

    def test_status_shares_a_deadline_across_manifests(self):
        import comfy_server
        import diagnostics

        self.save("waiting")
        self.args.wait = None
        record, _ = self.snapshot()[0]
        record.current["graphs"] = [{"prompt_id": "private"}]

        def late(_):
            self.assertLessEqual(diagnostics.remaining(None), 2)
            self.tick(3)
            raise TimeoutError

        with (patch.object(main, "status_records", return_value=[(record, {})] * 2),
              patch.object(main.time, "monotonic", side_effect=lambda: self.now),
              patch.object(comfy_server, "prompt_state", side_effect=late) as ask):
            rows = main.statuses(self.args)["runs"]
            self.assertEqual(ask.call_count, 1)
            self.assertTrue(all(r["state"] == "waiting" and r["server_notice"] for r in rows))

    def test_wait_reports_transition_and_returns_final_status(self):
        self.save("running")
        queued = self.snapshot({"state": "queued"})
        running = self.snapshot()
        self.save("ok")
        done = self.snapshot()
        with (patch.object(main, "status_records", side_effect=[queued, running, running, done]),
              patch.object(main, "event") as event,
              patch.object(main.time, "monotonic", side_effect=lambda: self.now),
              patch.object(main.time, "sleep", side_effect=self.tick)):
            result = main.statuses(self.args)
        self.assertEqual(result["state"], "ok")
        self.assertEqual([c.kwargs["waiting_for"] for c in event.call_args_list],
                         ["waiting for the card (draw)", "run progress (draw)"])
        self.assertEqual(self.now, 15)

    def test_wait_keeps_polling_a_shared_ram_ticket(self):
        import broker

        self.save("waiting")
        doc = json.loads(self.path.read_text())
        doc["steps"][0]["graphs"] = [{"prompt_id": "earlier-pass"}]
        self.path.write_text(json.dumps(doc))
        queue = broker.Broker(self.root)
        self.addCleanup(queue.close)
        key = queue.submit({"step_scope": f"{self.run_id}/draw", "model": "klein"})
        with queue._db(True) as db:
            db.execute("UPDATE jobs SET state='blocked', usage=? WHERE id=?",
                       (json.dumps({"blocked_reason": "shared_ram", "reason": "Another job holds main memory."}), key))

        def complete(seconds):
            self.tick(seconds)
            self.save("ok")

        with (patch.object(main, "ROOT", self.root), patch.object(main, "OUT", self.root / "output/artpipe"),
              patch.object(main.time, "monotonic", side_effect=lambda: self.now),
              patch.object(main.time, "sleep", side_effect=complete) as sleep,
              patch.object(main, "event") as event,
              patch.object(main.comfy_triage, "status_probe", return_value=({"prompt_status": "success"}, {})) as probe):
            result = main.statuses(self.args)
        self.assertEqual(result["state"], "ok")
        sleep.assert_called_once()
        event.assert_called_once_with(run=self.run_id, waiting_for="waiting for main memory (draw)")
        probe.assert_not_called()

    def test_deadline_returns_the_current_outputs_view_and_wait_command(self):
        self.save("running")
        self.args.outputs, self.args.wait = True, 7
        with (patch.object(main, "status_records", side_effect=lambda _: self.snapshot()),
              patch.object(main, "event"),
              patch.object(main.time, "monotonic", side_effect=lambda: self.now),
              patch.object(main.time, "sleep", side_effect=self.tick) as sleep):
            result = main.statuses(self.args)
        self.assertEqual((result["state"], result["outputs"], result["next"]),
                         ("running", {}, f"./art status {self.run_id} --wait"))
        self.assertEqual([c.args[0] for c in sleep.call_args_list], [5, 2])

    def test_returns_when_a_file_needs_action(self):
        for state in ("failed", "needs_answer"):
            with self.subTest(state=state):
                self.save(state)
                with (patch.object(main, "status_records", return_value=self.snapshot()),
                      patch.object(main.time, "sleep") as sleep):
                    self.assertEqual(main.statuses(self.args)["state"], state)
                sleep.assert_not_called()

    def test_a_stranded_prompt_ready_to_collect_returns_immediately(self):
        self.save("waiting")
        self.args.full = True
        with (patch.object(main, "status_records", return_value=self.snapshot()),
              patch.object(main.comfy_triage, "triage", return_value={"prompt_status": "success"}),
              patch.object(main.time, "sleep") as sleep):
            state = main.statuses(self.args)
        self.assertEqual(state["state"], "ready")
        self.assertEqual(state["next"], state["collect"])
        sleep.assert_not_called()

    def test_a_stranded_prompt_missing_from_history_returns_for_recovery(self):
        self.save("waiting")
        with (patch.object(main, "status_records", return_value=self.snapshot()),
              patch.object(main.comfy_triage, "triage", return_value={"prompt_status": "unknown"}),
              patch.object(main.time, "sleep") as sleep):
            state = main.statuses(self.args)
        self.assertEqual(state["state"], "interrupted")
        self.assertIn("./art recover ", state["next"])
        sleep.assert_not_called()

    def test_bare_wait_uses_default_and_explicit_seconds_override_it(self):
        for flags, seconds in (([], None), (["--wait"], 90), (["--wait", "7"], 7)):
            with (patch.object(sys, "argv", ["art", "status", self.run_id, *flags]),
                  patch.object(main, "statuses") as statuses):
                main.main()
            self.assertEqual(statuses.call_args.args[0].wait, seconds)

    def test_status_shows_inner_run_queue_position_and_consistent_wait_words(self):
        import broker
        import broker_runner

        inner_id = "20261223T120100Z-ef567890"
        inner_path = self.root / "output/artpipe" / inner_id / "manifest.json"
        inner_path.parent.mkdir(parents=True)
        outer_doc = {
            "state": "running", "id": self.run_id, "manifest": self.path.relative_to(self.root).as_posix(),
            "job": {"steps": [{"id": "fill", "kind": "layerfill"}]},
            "steps": [{"id": "fill", "state": "running", "graphs": [], "inner_run": inner_id}],
        }
        self.path.write_text(json.dumps(outer_doc))

        # The places must not depend on the memory that is free on this machine just now.
        self.enterContext(patch("host_info._physical_ram_mib", return_value=64000))
        q = broker.Broker(self.root)
        self.addCleanup(q.close)
        q.submit({"model": "busy", "step": "other", "resources": {"ram_mib": 16384}})
        lease = q.claim("holder", None, [])
        key = q.submit({"model": "klein", "step": "draft1", "step_scope": f"{inner_id}/draft1",
                        "resources": {"vram_mib": 10000, "ram_mib": 16384}})
        inner_doc = {
            "state": "running", "id": inner_id, "manifest": inner_path.relative_to(self.root).as_posix(),
            "job": {"steps": [{"id": "draft0", "kind": "edit"}, {"id": "draft1", "kind": "edit"}]},
            "steps": [
                {"id": "draft0", "state": "ok", "graphs": [], "result": {"path": f"output/artpipe/{inner_id}/draft0/out.png"}},
                {"id": "draft1", "state": "running", "graphs": [{"queue_id": key}]},
            ],
        }
        # An earlier finder in the outer step finished before the inner render queued.
        old_ticket = q.submit({"model": "sam3", "step_scope": f"{self.run_id}/fill"})
        with q._db(True) as db:
            db.execute("UPDATE jobs SET state='succeeded',finished=1 WHERE id=?", (old_ticket,))
        inner_path.write_text(json.dumps(inner_doc))
        self.args.wait = None
        out = self.root / "output/artpipe"
        with (patch.object(main, "ROOT", self.root), patch.object(main, "OUT", out),
              patch.object(broker_runner, "Broker", return_value=q)):
            row = main.statuses(self.args)
            ticket_row = broker_runner.command(SimpleNamespace(action="status", id=key), lambda: [])
        self.assertEqual(row["state"], "queued")
        self.assertEqual(row["waiting_for"], broker.WAIT_CARD)
        self.assertEqual(ticket_row["waiting_for"], broker.WAIT_CARD)
        self.assertEqual(row["inner_run"]["id"], inner_id)
        self.assertEqual(row["inner_run"]["step"], "draft1")
        self.assertEqual((row["inner_run"]["done"], row["inner_run"]["total"]), (1, 2))
        self.assertEqual((row["inner_run"]["position"], row["inner_run"]["queued"]), (1, 1))
        self.assertEqual(row["inner_run"]["waiting_for"], broker.WAIT_CARD)
        self.assertEqual((row["queue"]["position"], row["queue"]["waiting_for"]), (1, broker.WAIT_CARD))

        # When waiting for main memory, all surfaces report the same waiting wording and queue position.
        with q._db(True) as db:
            db.execute("UPDATE jobs SET state='blocked', usage=? WHERE id=?",
                       (json.dumps({"blocked_reason": "shared_ram", "reason": "Waiting for main memory on cuda:0."}), key))
        with (patch.object(main, "ROOT", self.root), patch.object(main, "OUT", out),
              patch.object(broker_runner, "Broker", return_value=q)):
            row_ram = main.statuses(self.args)
            ticket_ram = broker_runner.command(SimpleNamespace(action="status", id=key), lambda: [])
        self.assertEqual(row_ram["state"], "queued")
        self.assertEqual(row_ram["waiting_for"], broker.WAIT_RAM)
        self.assertEqual(row_ram["inner_run"]["waiting_for"], broker.WAIT_RAM)
        self.assertEqual((row_ram["inner_run"]["position"], row_ram["inner_run"]["queued"]), (1, 1))
        self.assertEqual(ticket_ram["waiting_for"], broker.WAIT_RAM)
        q.cancel(key)
        with patch.object(main, "ROOT", self.root), patch.object(main, "OUT", out):
            cancelled = main.statuses(self.args)
        self.assertEqual(cancelled["inner_run"]["queue_state"], "cancelled")
        self.assertNotIn("waiting_for", cancelled)
        q.finish(lease, {"ok": True})

    def test_nested_main_run_records_and_clears_inner_run_on_parent_checkpoint(self):
        import execution

        seen_inner = []
        out = self.root / "output/artpipe"
        out.mkdir(parents=True, exist_ok=True)

        def fake_dispatch(j, dest, resolve, render, route, report, state, *args, **kwargs):
            if j["id"] == "outer":
                inner_res = main.run({"steps": [{"id": "inner", "kind": "particles", "preset": "burst", "seed": 3}]})
                self.assertTrue(inner_res["ok"])
                target = dest / "atlas.png"
                target.write_bytes(b"ok")
                return target, {"path": main.rel(target), "sha256": "0" * 64}
            for m in out.glob("*/manifest.json"):
                doc = json.loads(m.read_text(encoding="utf-8"))
                if doc["id"] != state["id"] and doc["steps"] and doc["steps"][0]["id"] == "outer":
                    seen_inner.append((doc["steps"][0].get("inner_run"), state["id"]))
            target = dest / "atlas.png"
            target.write_bytes(b"inner")
            return target, {"path": main.rel(target), "sha256": "1" * 64}

        with (patch.object(main, "ROOT", self.root), patch.object(main, "OUT", out),
              patch.object(execution, "dispatch", side_effect=fake_dispatch),
              patch.object(main, "event")):
            res = main.run({"steps": [{"id": "outer", "kind": "particles", "preset": "burst", "seed": 2}]})
        self.assertTrue(res["ok"])
        self.assertEqual(len(seen_inner), 1)
        self.assertEqual(seen_inner[0][0], seen_inner[0][1])
        outer_final = json.loads((self.root / res["manifest"]).read_text(encoding="utf-8"))
        self.assertEqual(outer_final["owner"].get("checkout"), str(self.root))
        self.assertNotIn("inner_run", outer_final["steps"][0])

    def test_wait_does_not_exit_early_on_queued_informational_warning(self):
        self.save("running")
        queued_warn = self.snapshot({"state": "queued", "warning": "holder gpu idle for 240s"})
        self.save("ok")
        done = self.snapshot()
        with (patch.object(main, "status_records", side_effect=[queued_warn, queued_warn, done]),
              patch.object(main, "event"),
              patch.object(main.time, "monotonic", side_effect=lambda: self.now),
              patch.object(main.time, "sleep", side_effect=self.tick) as sleep):
            result = main.statuses(self.args)
        self.assertEqual(result["state"], "ok")
        self.assertEqual(sleep.call_count, 2)

    def test_cancel_run_cancels_only_named_run_and_detached_reply_names_it(self):
        import broker
        import detached_run

        out = self.root / "output/artpipe"
        q = broker.Broker(self.root)
        self.addCleanup(q.close)
        mine = q.submit({"model": "klein", "step": "draw", "step_scope": f"{self.run_id}/draw"})
        other = q.submit({"model": "klein", "step": "draw", "step_scope": "20261223T120999Z-99999999/draw"})
        self.save("running")
        with patch.object(main, "ROOT", self.root), patch.object(main, "OUT", out):
            res = main.cancel_run(self.run_id)
        self.assertTrue(res["ok"])
        self.assertTrue(res["cancelled"])
        self.assertEqual(res["cancelled_tickets"], [mine])
        self.assertEqual(q.status(mine)["state"], "cancelled")
        self.assertEqual(q.status(other)["state"], "queued")
        with patch.object(detached_run, "start", return_value=({"manifest": f"output/artpipe/{self.run_id}/manifest.json",
                                                                "next": f"./art status {self.run_id} --wait"}, {}, None)):
            reply = detached_run.reply(SimpleNamespace(), out, cwd=self.root,
                                       state=lambda m: {"ok": True, "state": "queued", "next": f"./art status {self.run_id} --wait"})
        self.assertEqual(reply["cancel"], f"./art cancel {self.run_id}")

    def test_run_cancellation_checks_checkout_even_if_the_step_scope_matches(self):
        import broker
        queue = broker.Broker(self.root)
        self.addCleanup(queue.close)
        scope = {"step_scope": self.run_id + "/draw"}
        with patch.object(broker.paths, "code_root", self.root / "other"):
            foreign = queue.submit(scope)
        own = queue.submit(scope)
        self.save("running")
        with patch.object(main, "ROOT", self.root), patch.object(main, "OUT", self.root / "output/artpipe"):
            result = main.cancel_run(self.run_id)
        self.assertTrue(queue.queued(foreign))
        self.assertEqual(result["cancelled_tickets"], [own])
        self.assertEqual(result["unconfirmed_tickets"], [foreign])
        self.assertIn(f"queue cancel {foreign} --other-project", result["note"])

    def shared_runner(self):
        import broker
        import run_cancel

        caller = self.root / "caller"
        caller.mkdir()
        client = dict(broker.owner(), pid=123456, birth="fixture")
        self.save("running")
        self.enterContext(patch.object(sys, "argv", ["art", "cancel", self.run_id]))
        self.enterContext(patch.object(main, "OUT", self.root / "output/artpipe"))
        self.enterContext(patch.object(main, "ROOT", caller))
        self.enterContext(patch.object(broker.paths, "code_root", caller))
        self.enterContext(patch.object(broker, "_stamp", return_value=client["birth"]))
        self.enterContext(patch.object(broker, "owner_exited", return_value=False))
        self.enterContext(patch.object(run_cancel, "STOP_SECONDS", 0))
        signal = self.enterContext(patch.object(broker, "_stop_orphan", return_value=True))
        return client, signal

    def test_cancel_checks_shared_runner_and_tickets_before_sending_a_signal(self):
        import broker
        import run_cancel

        client, signal = self.shared_runner()
        other = self.root / "other"
        other.mkdir()
        queue = broker.Broker(self.root)
        self.addCleanup(queue.close)
        with patch.object(broker.paths, "code_root", other):
            key = queue.submit({"client": client})
        doc = json.loads(self.path.read_text())
        doc["steps"][0]["graphs"] = [{"queue_id": key}]
        for identity in ({}, {"checkout": str(other)}, {"checkout": str(main.ROOT)}):
            with self.subTest(identity=identity):
                doc["owner"] = {**client, "alone": True, **identity}
                self.path.write_text(json.dumps(doc))
                result = main.main()
                signal.assert_not_called()
                self.assertFalse((self.path.parent / run_cancel.ASKED).exists())
                self.assertFalse(result["stopped"] or result["cancelled"])
                self.assertEqual(result["unconfirmed_tickets"], [key])
                self.assertTrue(queue.queued(key))
        with patch.object(main, "ROOT", other), patch.object(broker.paths, "code_root", other):
            doc["owner"] = {**client, "alone": True}  # legacy runner identified by its own ticket
            self.path.write_text(json.dumps(doc))
            result = main.main()
            signal.assert_called_once()
            self.assertTrue(result["stopped"])
            self.assertEqual(result["cancelled_tickets"], [key])

    def test_cancel_checks_the_cpu_queue_before_signalling_an_owned_runner(self):
        import broker

        client, signal = self.shared_runner()
        doc = json.loads(self.path.read_text())
        doc["owner"] = {**client, "alone": True, "checkout": str(main.ROOT)}
        self.path.write_text(json.dumps(doc))
        cpu = broker.Broker(self.root, device="cpu")
        self.addCleanup(cpu.close)
        with patch.object(broker.paths, "code_root", self.root / "other"):
            key = cpu.submit({"step_scope": f"{self.run_id}/draw"})
        result = main.main()
        signal.assert_not_called()
        self.assertEqual(result["unconfirmed_tickets"], [key])
        self.assertTrue(cpu.queued(key))

    def test_cancel_between_tickets_needs_the_runners_checkout(self):
        client, signal = self.shared_runner()
        doc = json.loads(self.path.read_text())
        for identity in ({}, {"checkout": str(self.root / "other")}, {"checkout": str(main.ROOT)}):
            with self.subTest(identity=identity):
                signal.reset_mock()
                doc["owner"] = {**client, "alone": True, **identity}
                self.path.write_text(json.dumps(doc))
                result = main.main()
                owned = identity.get("checkout") == str(main.ROOT)
                self.assertEqual((signal.called, result["stopped"]), (owned, owned))
                if not owned:
                    self.assertIn("checkout", result["note"])

    def test_shared_home_and_matching_scope_do_not_identify_a_legacy_runner(self):
        import broker

        client, signal = self.shared_runner()
        doc = json.loads(self.path.read_text())
        doc["owner"] = {**client, "alone": True}
        self.path.write_text(json.dumps(doc))
        with patch.object(main, "ROOT", self.root), patch.object(broker.paths, "code_root", self.root):
            queue = broker.Broker(self.root)
            self.addCleanup(queue.close)
            key = queue.submit({"step_scope": f"{self.run_id}/draw", "client": {**client, "birth": "different"}})
            result = main.main()
            self.assertEqual(result["cancelled_tickets"], [key])
            signal.assert_not_called()

    def test_wait_returns_at_once_when_a_run_with_a_queue_warning_has_failed(self):
        self.save("failed")
        with (patch.object(main, "status_records", return_value=self.snapshot({"state": "queued", "warning": "busy"})),
              patch.object(main.time, "sleep", side_effect=self.tick) as sleep):
            self.assertFalse(main.statuses(self.args)["ok"])
        sleep.assert_not_called()

    def cancel_with(self, state, **owner):
        """Cancel the run while a live process stands in its manifest. Returns the reply and whether that process ended."""
        import broker
        import subprocess

        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        self.addCleanup(child.wait)
        self.addCleanup(child.kill)
        self.save(state)
        doc = json.loads(self.path.read_text())
        doc["owner"] = {**broker.owner(child.pid), "checkout": str(self.root), **owner}
        self.path.write_text(json.dumps(doc))
        with patch.object(main, "ROOT", self.root), patch.object(main, "OUT", self.root / "output/artpipe"):
            replies = [main.cancel_run(self.run_id) for _ in range(2)]
        return replies, broker.owner_exited(broker.owner(child.pid)) or child.poll() is not None

    def test_a_cancelled_run_says_so_and_another_signal_does_not(self):
        import run_cancel

        folder = self.path.parent
        for asked in (True, False):
            with self.subTest(asked=asked):
                self.save("running")
                state = json.loads(self.path.read_text())
                if asked:
                    (folder / run_cancel.ASKED).touch()
                main.record_interruption(state, folder, "SIGTERM", 1.0)
                saved = json.loads(self.path.read_text())
                self.assertEqual((saved["state"], saved.get("cancelled", False)), ("interrupted", asked))
                self.assertEqual("Cancelled with ./art cancel" in saved["error"], asked)
                self.assertFalse((folder / run_cancel.ASKED).exists())

    def test_a_prompt_stopped_with_its_run_does_not_turn_the_run_into_a_failed_one(self):
        import comfy_triage

        for state, cause, shown in (("interrupted", "interrupted", "interrupted"), ("interrupted", "oom", "failed"),
                                    ("failed", "interrupted", "failed")):
            with self.subTest(state=state, cause=cause):
                self.save(state)
                doc = json.loads(self.path.read_text())
                doc["steps"][-1:] = [{"id": "draw", "kind": "image", "state": state, "graphs": [{"prompt_id": "p1"}]}]
                self.path.write_text(json.dumps({**doc, "cancelled": True}))
                with (patch.object(main, "ROOT", self.root), patch.object(main, "OUT", self.root / "output/artpipe"),
                      patch.object(comfy_triage, "status_probe", return_value=({"prompt_status": "error", "cause": cause}, {}))):
                    info = main.statuses(self.args)
                self.assertEqual((info["state"], info["cancelled"]), (shown, True))

    def test_cancel_ends_only_a_live_process_that_belongs_to_the_run_alone(self):
        (first, again), ended = self.cancel_with("running", alone=True)
        self.assertTrue(ended)
        self.assertTrue(first["stopped"] and first["cancelled"])
        self.assertFalse(again["stopped"] or again["cancelled"])        # a second call finds nothing left
        self.assertEqual(again["state"], "interrupted")

        for state, owner, said in (("running", {}, "also does other work"), ("ok", {"alone": True}, "ended before"),
                                   ("failed", {"alone": True}, "ended before"), ("running", {"alone": True, "birth": "1"}, "ended before")):
            with self.subTest(state=state, owner=owner):
                (first, _), ended = self.cancel_with(state, **owner)
                self.assertFalse(ended or first["stopped"] or first["cancelled"])
                self.assertIn(said, first["note"])


if __name__ == "__main__":
    unittest.main()
