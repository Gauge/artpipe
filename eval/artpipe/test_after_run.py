import json
import os
import shlex
import subprocess
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))

import after_run
import health
import main
from runs import Run


class AfterRunTest(unittest.TestCase):
    def record(self, folder, kind, files, *, error=None):
        home = Path(folder)
        path = home / "output/artpipe/take"
        (path / "asset").mkdir(parents=True)
        for leaf, text in files.items():
            file = path / "asset" / leaf
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(text)
        manifest = "output/artpipe/take/manifest.json"
        state = "failed" if error else "ok"
        row = {"id": "asset", "state": state, "graphs": [],
               "result": {"path": f"output/artpipe/take/asset/{next(iter(files))}"}}
        doc = {"id": "take", "manifest": manifest, "state": state,
               "job": {"steps": [{"id": "asset", "kind": kind, "input": "input/source.png", "seed": 217}]}, "steps": [row]}
        if error:
            doc["error"] = error
        (home / manifest).write_text(json.dumps(doc))
        return Run(home, "take", home)

    def test_public_next_keeps_model_and_picture_review_facts_offline(self):
        from paths import cli_command

        for kind, leaf in (("meshimport", "model.glb"), ("image", "image.png")):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as folder:
                record = self.record(folder, kind, {leaf: "output placeholder"})
                manifest = record.folder / "manifest.json"
                doc = json.loads(manifest.read_text())
                doc["steps"][0]["outputs"] = {"primary": {"path": leaf, "type": leaf.split(".")[-1]}}
                manifest.write_text(json.dumps(doc))
                env = dict(os.environ, ARTPIPE_HOME=folder, ARTPIPE_CALLER_CWD=folder, ARTPIPE_PYTHON=sys.executable)

                def cli(*args):
                    return json.loads(subprocess.check_output(cli_command(*args), cwd=folder, env=env))

                reply = cli("next", "take/asset")
                self.assertEqual(reply["review_state"], "required")
                self.assertTrue(reply["open"][0].endswith(leaf))
                self.assertIn("./art saw take/asset", reply["record"])
                self.assertNotIn("decision", reply)
                status = cli("status", "take")
                if kind == "meshimport":
                    self.assertEqual(reply["next"], "./art view3d take/asset")
                    self.assertEqual(status["next"], reply["next"])
                    self.assertIn("asset", status["results"])
                    full = cli("next", "take/asset", "--full")
                    self.assertEqual(full["outputs"]["primary"]["path"], leaf)
                    self.assertEqual(full["open"], reply["open"])
                    self.assertEqual(full["looks"], [])
                else:
                    self.assertEqual(reply["action"], "review_picture")
                    self.assertEqual(status["review_state"], "required")
                    self.assertEqual(status["open"], reply["open"])
                    self.assertNotIn("view3d", json.dumps(reply))

    def test_follow_up_uses_the_exact_reviewed_clip_and_accept_is_explicit(self):
        with tempfile.TemporaryDirectory() as folder:
            record = self.record(folder, "video", {"video.mp4": "saved clip"})
            first = after_run.review(record, "asset", None)
            self.assertEqual(first["action"], "review_output")
            self.assertNotIn("choices", first)
            after_run.flow.say(record, "asset", "Motion steady.", "continue")
            reviewed = after_run.review(record, "asset", None)
            self.assertEqual(reviewed["choices"]["add_sound"]["order"],
                             {"goal": "videoexport", "input": "@take:asset", "audio": "?"})
            self.assertNotIn("next", reviewed)
            after_run.flow.say(record, "asset", "Clip approved.", "accept")
            approved = after_run.review(record, "asset", None)
            self.assertEqual(approved["next"], "./art bundle take asset")
            self.assertNotIn("choices", approved)

    def test_layer_round_requires_a_pick_and_carries_the_saved_source(self):
        with tempfile.TemporaryDirectory() as folder:
            report = {"state": "round 1 waits", "questions": [{"field": "changes", "ask": "Which is in front?"}],
                      "review_round": {"next_round": 1, "answer": {
                "take": {"resume": "/example/steps/rounds/00.json",
                         "picks": [{"round": 1, "thing": "cup", "sheet": "signed", "take": "suggested"}]}}}}
            record = self.record(folder, "layerise", {
                "layerset.json": "{}", "report.json": json.dumps(report),
                "source.png": "copied picture", "steps/rounds/00.json": "{}"})
            status = main.run_status(record, Namespace(outputs=False, full=False, max_bytes=None), {})
            self.assertEqual(status["state"], "needs_review")
            self.assertEqual(status["bundle"], [])
            self.assertEqual(status["next"], "./art next take/asset")
            self.assertIn("ask_viewer", status)
            self.assertEqual(status["choices"]["take"]["order"]["picks"][0]["take"], "?")
            correction = status["choices"]["order_layers"]["order"]
            self.assertEqual(correction["changes"], [{"front": ["?", "?"]}])
            self.assertNotIn("picks", correction)
            after_run.flow.say(record, "asset", "The opening needs one of the shown drafts.", "continue")
            pick = after_run.review(record, "asset", None)["choices"]["take"]["order"]
            self.assertEqual(pick["input"], "@take:asset/source.png")
            self.assertEqual(pick["resume"], "@take:asset/steps/rounds/00.json")
            self.assertEqual(pick["seed"], 217)
            self.assertEqual(pick["picks"], [{"round": 1, "thing": "cup", "sheet": "signed", "take": "?"}])
            self.assertEqual(after_run.bundle_choices(record), [])

    def test_public_unchanged_picture_records_stop_without_bundling(self):
        from paths import cli_command

        with tempfile.TemporaryDirectory() as folder:
            record = self.record(folder, "edit", {"edit.png": "same picture"})
            manifest = record.folder / "manifest.json"
            doc = json.loads(manifest.read_text())
            doc["steps"][0]["result"]["comparison"] = {"changed_pixels": 0, "pixels": 4}
            doc["steps"][0]["outputs"] = {"primary": {"path": "edit.png", "type": "png"}}
            manifest.write_text(json.dumps(doc))
            env = dict(os.environ, ARTPIPE_HOME=folder, ARTPIPE_CALLER_CWD=folder, ARTPIPE_PYTHON=sys.executable)

            def cli(*args):
                process = subprocess.run(cli_command(*args), cwd=folder, env=env, capture_output=True)
                return process.returncode, json.loads(process.stdout)

            def follow(command, replacements=None):
                launcher, *args = shlex.split(command)
                self.assertEqual(launcher, "./art")
                return cli(*[(replacements or {}).get(arg, arg) for arg in args])

            _, initial = cli("status", "take")
            _, opened = follow(initial["next"])
            self.assertEqual(opened["review_state"], "required")
            for decision, error in (("accept", "Choose continue or stop"), ("discard", "invalid choice")):
                code, rejected = follow(opened["record"], {"OBSERVATION": "No pixels changed.", "DECISION": decision})
                self.assertEqual(code, 1)
                self.assertEqual(rejected["code"], "invalid_request")
                self.assertIn(error, rejected["error"])

            _, previous = follow(opened["record"], {"OBSERVATION": "Try a different edit.", "DECISION": "continue"})
            self.assertEqual(previous["decision"], "continue")
            code, reply = follow(opened["record"], {"OBSERVATION": "No pixels changed.", "DECISION": "stop"})
            self.assertEqual(code, 1)
            self.assertEqual(reply["decision"], "stop")
            code, status = follow(reply["next"])
            self.assertEqual(code, 1)
            self.assertEqual(status["decision"], "stop")
            self.assertEqual(status["state"], "unchanged")
            self.assertFalse(status["ok"])
            self.assertEqual(status["measured"], "No pixels changed.")
            self.assertEqual(status["bundle"], [])
            self.assertEqual(status["open"], opened["open"])

            full_code, full_status = follow(status["details"])
            next_code, next_full = cli("next", "take/asset", "--full")
            bounded_code, bounded = cli("status", "take", "--max-bytes", "256")
            self.assertEqual((full_code, next_code, bounded_code), (1, 1, 1))
            for terminal in (status, full_status, next_full, bounded):
                with self.subTest(fields=sorted(terminal)):
                    self.assertEqual(terminal.get("decision"), "stop")
                    self.assertNotIn("next", terminal)
                    self.assertNotIn("choices", terminal)
                    self.assertNotIn("record", terminal)
                    self.assertNotIn("Choose", terminal.get("error", ""))
            for detail in (full_status, next_full):
                self.assertEqual([look["decision"] for look in detail["looks"]], ["continue", "stop"])
                self.assertEqual(detail["looks"][-1]["saw"], "No pixels changed.")
                self.assertEqual(detail["outputs"]["primary"]["path"], "edit.png")
            self.assertEqual(full_status["steps"][0]["result"]["comparison"], {"changed_pixels": 0, "pixels": 4})

            _, note = cli("saw", "take/asset", "The source is still available.")
            _, noted_status = follow(note["next"])
            self.assertEqual(noted_status, status)

    def test_public_unchanged_picture_keeps_an_open_review_after_observations(self):
        from paths import cli_command

        for kind in ("cutout", "edit"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as folder:
                record = self.record(folder, kind, {"picture.png": "same picture"})
                manifest = record.folder / "manifest.json"
                doc = json.loads(manifest.read_text())
                if kind == "edit":
                    doc["job"]["steps"][0]["transform"] = {"rotate": 0}
                doc["steps"][0]["result"]["comparison"] = {"changed_pixels": 0, "pixels": 4}
                manifest.write_text(json.dumps(doc))
                env = dict(os.environ, ARTPIPE_HOME=folder, ARTPIPE_CALLER_CWD=folder, ARTPIPE_PYTHON=sys.executable)

                def cli(*args):
                    process = subprocess.run(cli_command(*args), cwd=folder, env=env, capture_output=True)
                    self.assertEqual(process.returncode, 1)
                    return json.loads(process.stdout)

                for decision in ((), ("--decision", "continue")):
                    with self.subTest(decision=decision):
                        reply = cli("saw", "take/asset", "Try another approach.", *decision)
                        self.assertEqual(reply.get("decision"), "continue" if decision else None)
                        if kind == "cutout":
                            self.assertEqual(reply["choices"]["pixelize"]["order"]["input"], "@take:asset")
                            self.assertEqual(reply["save"], "./art plan JSON --save NAME --receipt")
                        self.assertEqual(reply["next"], "./art next take/asset")
                        review = cli(*shlex.split(reply["next"])[1:])
                        self.assertEqual(review["decision_values"], ["continue", "stop"])
                        self.assertEqual(review["record"], "./art saw take/asset OBSERVATION --decision DECISION")
                        self.assertNotIn("next", review)

    def test_pixel_change_reports_area_and_literal_requested_color(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as folder:
            source, output = (Path(folder) / name for name in ("source.png", "output.png"))
            image = Image.new("RGB", (3, 4), "black")
            image.save(source)
            image.putpixel((2, 1), (255, 0, 0))
            image.save(output)
            comparison = health.picture_change(source, output, color="#ff0000")
            self.assertEqual(comparison, {"changed_pixels": 1, "pixels": 12, "bounds": [2, 1, 3, 2],
                                          "color_match": {"color": "#ff0000", "changed_pixels": 1}})
            self.assertEqual(after_run.flow.place("/runtime/output/artpipe/take/asset/output.png"), ("take", "asset"))

    def test_status_keeps_the_wav_report_when_the_source_is_unavailable(self):
        with tempfile.TemporaryDirectory() as folder:
            record = self.record(folder, "wavcheck", {"report.json": "{}"})
            record.steps[0]["input"] = "@20250101T000000Z-00000001:layers/stem_drums.wav"
            args = Namespace(outputs=False, full=False, max_bytes=None)
            status = main.run_status(record, args, {})
            self.assertTrue(status["ok"], status)
            self.assertEqual([record.store.local(path) for path in status["open"]], [record.output_path("asset")])
            self.assertIn("Cannot open the checked audio", status["source_warning"])
            self.assertIn("Restore the source", status["check"])
            review = after_run.review(record, "asset", None, full=True)
            self.assertNotIn("choices", review)

            audio = record.root / "input/source.wav"
            audio.parent.mkdir()
            audio.touch()
            record.steps[0]["input"] = "input/source.wav"
            review = after_run.review(record, "asset", None, full=True)
            self.assertEqual([record.store.local(path) for path in review["open"]], [audio, record.output_path("asset")])
            self.assertEqual(review["choices"]["master"]["order"]["input"], "input/source.wav")
            self.assertNotIn("source_warning", review)

    def test_failed_run_first_reply_gives_cause_and_recovery(self):
        with tempfile.TemporaryDirectory() as folder:
            record = self.record(folder, "videoexport", {"video.mp4": ""}, error="Encoder stopped.")
            with patch.object(main, "ROOT", record.root), patch.object(main, "OUT", record.root / "output/artpipe"):
                reply = main.caller_run({"ok": False, "manifest": record.manifest}, full=False)
            self.assertEqual(reply["error"], "Encoder stopped.")
            self.assertEqual(reply["step"], "asset")
            self.assertEqual(reply["next"], "./art recover output/artpipe/take/manifest.json --save retry1 --receipt")
            self.assertNotIn("after_recover", reply)

    def test_promptless_failure_can_be_recovered_without_switching_cards(self):
        with tempfile.TemporaryDirectory() as folder:
            record = self.record(folder, "videoexport", {"video.mp4": ""}, error="Encoder stopped.")
            record.state["config"] = {"gpu_device": "cuda:1"}
            with patch.object(main, "Run", return_value=record), patch.object(main.gpu_cards, "follow") as follow:
                main.follow_card(Namespace(command="recover", manifest="take"))
            self.assertEqual(follow.call_args.args[0], [])


if __name__ == "__main__":
    unittest.main()
