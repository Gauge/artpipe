"""Regression tests for what a first-time user stumbled over: cancel, refusals, the way to layers and plain reports."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "artpipe"))

import broker
import broker_runner
import catalog_cli
import cutout
import layer_order
import layer_rounds
import layer_steps
import main
import paths
import run_cancel
import remove_shared
import runs
import steer


class CancelRunTests(unittest.TestCase):
    RID, OTHER = "20261230T010101Z-aaaaaaaa", "20261230T020202Z-bbbbbbbb"

    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(mock.patch.object(main, "ROOT", self.home))
        self.enterContext(mock.patch.object(main, "OUT", self.home / "output/artpipe"))
        self.enterContext(mock.patch.object(run_cancel, "STOP_SECONDS", 3))
        self.queue = broker.Broker(self.home)
        self.addCleanup(self.queue.close)

    def save(self, run_id, state="running", *, owner=None, **step):
        folder = self.home / "output/artpipe" / run_id
        folder.mkdir(parents=True, exist_ok=True)
        done = {"state": "ok", "result": {"path": f"output/artpipe/{run_id}/scene/out.png"}} if state == "ok" else {"state": state}
        (folder / "manifest.json").write_text(json.dumps({
            "id": run_id, "manifest": f"output/artpipe/{run_id}/manifest.json", "state": state,
            "job": {"steps": [{"id": "scene", "kind": "layerise", "input": "a.png"}]},
            "steps": [{"id": "scene", "inputs": {}, "graphs": [], **done, **step}], "owner": owner or broker.owner()}))
        return folder

    def ticket(self, run_id):
        return self.queue.submit({"step_scope": f"{run_id}/scene", "model": "klein"})

    def sleeper(self):
        process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        self.addCleanup(process.wait)
        self.addCleanup(process.kill)
        return process

    def test_only_the_tickets_of_the_named_run_are_taken_back(self):
        self.save(self.RID)
        self.save(self.OTHER)
        mine, also, other = self.ticket(self.RID), self.ticket(self.RID), self.ticket(self.OTHER)
        for tickets in ({mine, also}, set()):       # the second time there is nothing left to take back
            res = main.cancel_run(self.RID)
            self.assertEqual((set(res["cancelled_tickets"]), res["cancelled"]), (tickets, bool(tickets)))
        self.assertEqual(self.queue.status(other)["state"], "queued")

    def test_only_a_process_of_this_run_alone_is_ended(self):
        """Not one that also serves other runs, nor another program that has the PID now, nor one nobody can tell apart."""
        for change, stops in (({"alone": True}, True), ({}, False), ({"alone": True, "birth": "1"}, False),
                              ({"alone": True, "birth": None}, False), ({"alone": True, "host": "elsewhere"}, False)):
            with self.subTest(change=change):
                process = self.sleeper()
                self.save(self.RID, owner={**broker.owner(process.pid), "checkout": str(self.home), **change})
                self.assertEqual(main.cancel_run(self.RID)["stopped"], stops)
                if stops:
                    self.assertIsNotNone(process.wait(5))
                else:
                    self.assertIsNone(process.poll())

    def test_what_has_ended_keeps_its_state_and_its_error(self):
        for state in ("ok", "failed", "interrupted"):
            with self.subTest(state=state):
                path = self.save(self.RID, state) / "manifest.json"
                before = path.read_bytes()
                res = main.cancel_run(self.RID)
                self.assertEqual((res["state"], res["cancelled"], path.read_bytes()), (state, False, before))

    def test_a_run_that_finishes_in_the_same_moment_stays_finished(self):
        process = self.sleeper()
        folder = self.save(self.RID, owner={**broker.owner(process.pid), "checkout": str(self.home), "alone": True})
        real = broker._stop_orphan

        def finish(*args):
            self.save(self.RID, "ok", owner=broker.owner(process.pid))
            return real(*args)

        with mock.patch.object(broker, "_stop_orphan", finish):
            res = main.cancel_run(self.RID)
        self.assertEqual((res["state"], res["cancelled"], res["stopped"]), ("ok", False, False))
        self.assertFalse((folder / run_cancel.ASKED).exists())

    def test_an_inner_run_goes_along_only_where_the_same_process_draws_it(self):
        mine = broker.owner()
        for owner, goes in ((mine, True), ({**mine, "birth": "1"}, False), ({**mine, "pid": 1}, False)):
            with self.subTest(owner=owner):
                self.save(self.RID, owner=mine, inner_run=self.OTHER)
                self.save(self.OTHER, owner=owner)
                ticket = self.ticket(self.OTHER)
                self.assertEqual(main.cancel_run(self.RID)["cancelled_tickets"], [ticket] if goes else [])
                self.queue.cancel(ticket)

    def test_status_names_a_finished_step_whose_drawing_was_cancelled(self):
        self.save(self.RID, "ok", cancelled="GPU job cancelled")
        self.save(self.OTHER, "ok")
        said = [runs.Run(self.home, key, self.home).summary(4096).get("cancelled_drawings") for key in (self.RID, self.OTHER)]
        self.assertEqual(said, [{"scene": "GPU job cancelled"}, None])

    def test_queue_cancel_leads_to_the_cancel_of_a_run(self):
        with self.assertRaisesRegex(argparse.ArgumentTypeError, f"./art cancel {self.RID}"):
            catalog_cli.cancel_target(self.RID)
        self.assertEqual(catalog_cli.cancel_target("7"), 7)
        for row, says in (({"state": "running"}, f"./art cancel {self.RID}"), ({"state": "succeeded", "finished": 5.0}, "already ended")):
            with self.subTest(row=row), mock.patch.object(broker_runner, "Broker") as cls:
                cls.return_value.cancel.return_value = False
                cls.return_value.status.return_value = {**row, "job": {"step_scope": f"{self.RID}/scene"}}
                out = broker_runner.command(argparse.Namespace(action="cancel", id="a" * 32), lambda: {})
                self.assertFalse(out["cancelled"])
                self.assertIn(says, out["message"])


class OutsideInputTests(unittest.TestCase):
    def test_outside_project_input_names_input_folder_and_plan_save_says_not_saved(self):
        with tempfile.TemporaryDirectory() as td:
            store = paths.Store(Path(td), Path(td))
            with self.assertRaisesRegex(ValueError, "copy it into input/"):
                store.local("/etc/hostname")
            with mock.patch.object(paths, "runtime_home", Path(td)):
                with self.assertRaisesRegex(ValueError, "copy it into input/"):
                    paths.runtime_path("/etc/hostname")


class RouteLayersAndPlanValidationTests(unittest.TestCase):
    def test_an_earlier_layer_file_is_still_read_as_layers(self):
        with mock.patch.object(steer.contract, "reference") as reference, mock.patch("runs.Bindings"):
            for media, kind in (("ora", "layers"), ("layout", "layers"), ("image", "layerise")):
                reference.return_value = ("x", media)
                spec = {"goal": "layers", "input": "@20261230T010101Z-aaaaaaaa:pack"}
                self.assertEqual(steer.expand(spec)["steps"][0]["kind"], kind)

    def test_a_refused_plan_keeps_its_class_and_fields(self):
        class Special(ValueError):
            pass

        error = Special("size is too large")
        error.code, error.field, error.valid, error.fix_cmd, error.missing = "too_large", "size", [1, 2], "./art x", ["m"]
        with mock.patch.object(main, "plan", side_effect=error), mock.patch.object(main, "follow_card"), \
                mock.patch.object(main.gpu_cards, "bind"), \
                mock.patch.object(sys, "argv", ["art", "plan", '{"goal":"fx","seed":1}', "--save", "x"]):
            with self.assertRaises(Special) as raised:
                main.main()
        self.assertIs(raised.exception, error)
        self.assertEqual((error.code, error.missing, error.saved), ("too_large", ["m"], False))
        self.assertRegex(str(error), "^size is too large. Job 'x' was not saved")

    def test_route_layers_leads_to_layerise_and_layers_guide_first(self):
        info = steer.route("layers", main.KINDS, main.ROUTE)
        self.assertEqual(info["goal"], "layers")
        self.assertEqual(info["main_block"], "layerise")
        self.assertEqual(info["steps"], ["layerise"])
        self.assertEqual(info["guides"][0], "docs/artpipe/LAYERS.md")
        self.assertEqual(info["brief"], {"goal": "layers", "input": "$picture"})
        self.assertIn("docs/artpipe/LAYERS.md", info["start"])
        expanded = steer.expand({"goal": "layers", "input": "input/pic.png"})
        self.assertEqual(expanded["steps"][0]["kind"], "layerise")
        legacy = steer.expand({"goal": "layers", "layers": ["input/a.png"]})
        self.assertEqual(legacy["steps"][0]["kind"], "layers")

    def test_layerise_edit_model_accepts_fill_klein_and_names_fill_not_engine_on_refusal(self):
        step_ok = {"id": "s", "kind": "layerise", "input": "a.png", "fill": "klein", "edit_model": "flux3-klein"}
        layer_steps.check_fill(step_ok, "fill")

        step_bad = {"id": "s", "kind": "layerise", "input": "a.png", "fill": "cpu", "edit_model": "flux3-klein"}
        with self.assertRaises(ValueError) as cm:
            layer_steps.check_fill(step_bad, "fill")
        self.assertIn("fill", str(cm.exception))
        self.assertNotIn("engine", str(cm.exception))

    def test_layerise_formats_empty_and_field_hints(self):
        from capabilities.layerise import plan as layerise_plan

        layer_steps.check_formats([])
        self.assertEqual(layer_steps.layerise_formats([]), ("png",))
        hints = layerise_plan.field_hints()
        self.assertNotIn("shared", hints["fill"])
        self.assertIn("auto", hints["fill"])
        self.assertIn("klein", hints["fill"])


class PlainReportMessagesTests(unittest.TestCase):
    def test_a_note_whose_name_holds_another_gets_its_own_words(self):
        import remove_shared

        said = remove_shared._plain_reason("changed_outside_removed; changed_outside; own_note")
        self.assertEqual(said, "staying paint was redrawn outside the removed area; pixels changed outside the removed area; own_note")

    def test_cutout_warnings_use_plain_words_and_keep_rims_left_prefix(self):
        from cutout_opinion import UNCLEAR

        with tempfile.TemporaryDirectory() as td:
            doc = {
                "offers": [
                    {"id": "P1", "kind": UNCLEAR, "box": [0, 0, 10, 10]},
                    {"id": "P2", "kind": "open", "box": [20, 20, 30, 30]},
                ],
                "rims_unclear": [[0, 0, 10, 10]],
                "offers_sheet": "pockets-preview.png",
            }
            (Path(td) / "cutout.json").write_text(json.dumps(doc), encoding="utf-8")
            notes = cutout.warnings(td)
            self.assertTrue(any(n.startswith("Rims left P1") and "background" in n for n in notes))
            self.assertTrue(any("Possible background openings" in n and "drop" in n and "keep" in n for n in notes))


if __name__ == "__main__":
    unittest.main()
