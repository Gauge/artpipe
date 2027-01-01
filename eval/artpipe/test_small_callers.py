"""Wire replies for the small local caller workflow."""

import contextlib
import io
import json
import os
from pathlib import Path
import shlex
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import main
import choice


def art(*args):
    output = io.StringIO()
    with (patch.object(sys, "argv", ["art", *args]), patch.object(main.gpu_cards, "bind"),
          contextlib.redirect_stdout(output), contextlib.redirect_stderr(io.StringIO())):
        code = main.cli()
    reply = json.loads(output.getvalue())
    assert (code == 0) == bool(reply["ok"]), reply
    return reply


class SmallCallerTests(unittest.TestCase):
    def test_describe_catalogue_is_short_and_one_contract_is_reachable(self):
        summary = art("describe")
        self.assertLess(len(json.dumps(summary).encode()), 1100)
        self.assertEqual(summary["next"], "./art route")
        self.assertEqual(summary["examples"]["image"], "./art describe image")
        self.assertIn("normalmap", art("describe", "--all")["step_fields"])

    def test_image_statistics_are_opt_in_and_keep_their_shape(self):
        full = art("describe", "image", "--full")
        self.assertLess(len(json.dumps(full).encode()), 80_000)
        self.assertEqual(full["statistics"], "./art describe image --field community_priors")
        priors = art("describe", "image", "--field", "community_priors")["value"]
        self.assertTrue(priors["families"])
        legacy = art("describe", "image", "--full", "--with-priors")
        self.assertEqual(legacy["community_priors"], priors)

    def test_route_shortlists_ways_and_keeps_the_original_numbers(self):
        ways = [{"set": {"model": f"model{i}"}, "good": "a picture", "verdict": "never: no GPU detected",
                 "commercial": "yes"} for i in range(8)]
        ways[5].update(verdict="now", commercial="no")
        ways[6].update(verdict="now")
        fixture = {"ok": True, "goal": "image", "ways": ways}
        with patch.object(main, "routes_for_host", return_value=fixture):
            shortlist = art("route", "image")
            self.assertLessEqual(len(shortlist["ways"]), 5)
            self.assertEqual(shortlist["next"], "./art route image --way 7")
            self.assertEqual(shortlist["ways"][0][-1], shortlist["next"])
            self.assertEqual(art("route", "image", "--way", "7")["way"], ways[6])
            self.assertEqual(art("route", "image", "--full")["ways"], ways)

    def test_unknown_route_offers_the_short_menu_and_catalogue_command(self):
        for flags in ((), ("--full",)):
            reply = art("route", "something wholly unknown", *flags)
            self.assertEqual(reply["action"], "choose_first_step")
            self.assertNotIn("blocks", reply)
            self.assertIn("blocks", art(*shlex.split(reply["more"])[1:]))

    def test_invalid_way_leads_back_to_the_numbered_ways_for_the_goal(self):
        fixture = {"ok": True, "goal": "image", "ways": [{"set": {"engine": "sdxl"}, "verdict": "now"}]}
        with patch.object(main, "routes_for_host", return_value=fixture):
            for wrong in ("two", "8"):
                reply = art("route", "image", "--way", wrong)
                self.assertFalse(reply["ok"])
                follow = art(*shlex.split(reply["next"])[1:])
                self.assertEqual(follow["goal"], "image")
                self.assertEqual(len(follow["ways"]), 1)

    def test_unknown_route_with_a_bad_way_keeps_the_goal_correction(self):
        reply = art("route", "vidoe", "--way", "two")
        self.assertEqual(reply["next"], "./art route video")
        self.assertNotIn("blocks", reply)

    def test_plan_model_question_links_to_kind_and_keeps_detailed_rows(self):
        raw = '{"goal":"image","prompt":"A clay jug"}'
        rows = [{"set": {"engine": "klein"}, "liked": "survey " * 900}]
        with patch.object(choice, "rows", return_value=(rows, "alternatives")), patch.object(main, "choice_judge"):
            response = art("plan", raw, "--save", "jug")
            self.assertLess(len(json.dumps(response)), 1200)
            self.assertEqual(response["next"], "./art route image")
            details = art(*shlex.split(response["details"])[1:])
            self.assertEqual(details["ways"], rows)
            self.assertFalse(details["saved"])

    def test_plan_settings_command_has_real_json_values(self):
        raw = '{"goal":"image","engine":"sdxl","prompt":"A clay jug","size":"832 X 1216"}'
        hardware = {"devices": [], "ram_mib": 8192, "ram_available_mib": 8192, "device_resolution": {}}
        with patch.object(main, "diagnostic_hardware", return_value=hardware):
            response = art("plan", raw, "--brief")
            self.assertEqual(response["code"], "choose_settings")
            self.assertIsInstance(response["form"]["steps"], int)
            self.assertEqual(set(response["form"]), set(response["set"]))
            args = shlex.split(response["next"])[1:]
            self.assertTrue(art(*args)["ok"])
            job = art("plan", args[1])
            self.assertEqual(job["steps"][0]["size"], [832, 1216])

    def test_doctor_bounds_inline_details_and_keeps_stdin_scope_explicit(self):
        job = json.dumps({"steps": [{"id": "cue", "kind": "subtitles", "input": "cues.json",
                                   "text": "clay jug " * 750}]})
        with (patch.object(main, "validate", return_value={"steps": []}),
              patch.object(main, "doctor", return_value={"ok": True})):
            report = art("doctor", "--job", job, "--verify")
            self.assertLess(len(json.dumps(report)), 1000)
            self.assertEqual(shlex.split(report["next"]), ["./art", "run", "-", "--detach"])
            self.assertEqual(shlex.split(report["details"]), ["./art", "doctor", "--job", "-", "--full", "--verify"])
            self.assertIn("standard input", report["input"])
            with patch.object(sys, "stdin", io.StringIO(job)):
                via_stdin = art("doctor", "--job", "-")
            self.assertEqual(via_stdin["next"], report["next"])

    def test_doctor_keeps_a_manual_storage_action(self):
        error = {"detail": "Free 4 GiB on the runtime volume."}
        with (patch.object(main, "doctor", return_value={"ok": False, "storage_error": error}),
              patch.object(main, "read_job", return_value={"goal": "fx"})):
            reply = art("doctor", "--job", "dry-fx")
        self.assertEqual(reply["action"], "free_disk")
        self.assertNotIn("next", reply)

    def test_kind_scoped_doctor_uses_the_available_launch_command(self):
        with patch.object(main, "doctor", return_value={"ok": False, "start_cmd": "./art comfy start"}):
            reply = art("doctor", "--plan", "image")
        self.assertEqual(reply["next"], "./art comfy start")

    def test_doctor_names_one_next_action_for_the_job(self):
        fixtures = [
            ({"ok": True}, "./art run 'clay job' --detach"),
            ({"ok": False, "next": "./art route", "start_cmd": "./art comfy start"}, "./art route"),
            ({"ok": False, "fix_cmd": "./art install image", "install_plan": {
                "setup_fix_cmd": "./art setup --tools --stage cli", "download_bytes": 12}},
             "./art setup --tools --stage cli"),
            ({"ok": False, "fix_cmd": "./art install image", "install_plan": {"download_bytes": 12}},
             "./art install --dry-run --job 'clay job'"),
        ]
        for info, command in fixtures:
            with (self.subTest(command=command), patch.object(main, "doctor", return_value=info),
                  patch.object(main, "read_job", return_value={"goal": "fx"})):
                reply = art("doctor", "--job", "clay job")
                self.assertEqual(reply["next"], command)
                self.assertEqual(reply["details"], "./art doctor --job 'clay job' --full")
                if "fix_cmd" in info:
                    self.assertEqual(reply["fix_cmd"], info["fix_cmd"])

    def test_run_returns_the_status_command_on_success_and_step_failure(self):
        with tempfile.TemporaryDirectory(dir=main.ROOT) as folder:
            home = Path(folder)
            output = home / "output/artpipe"
            path = home / "cues.json"
            job = json.dumps({"steps": [{"id": "caption", "kind": "subtitles", "input": str(path)}]})
            with patch.object(main, "runtime_home", home), patch.object(main, "OUT", output):
                for cues in ([{"start": 0, "end": 1, "text": "A clay jug."}], [{"end": 1}]):
                    path.write_text(json.dumps(cues), encoding="utf-8")
                    reply = art("run", job)
                    run = Path(reply["manifest"]).parent.name
                    self.assertEqual(reply["next"], f"./art status {run}")
                    self.assertEqual(reply["ok"], "start" in cues[0])

    def test_starting_run_log_can_be_followed_to_its_manifest(self):
        import detached_run

        with tempfile.TemporaryDirectory(dir=main.ROOT) as folder:
            home = Path(folder)
            output = home / "output/artpipe"
            output.mkdir(parents=True)
            log = output / ".starting-ticket.log"
            log.write_text("", encoding="utf-8")
            with patch.object(main, "OUT", output):
                args = ["status", str(log), "--startup"]
                starting = art(*args)
                self.assertEqual(starting["state"], "starting")
                self.assertEqual(shlex.split(starting["next"])[1:], args)
                log.write_text('{"manifest":"output/artpipe/take/manifest.json","next":"./art status take --wait"}\n', encoding="utf-8")
                connected = art(*args)
                self.assertEqual(connected["next"], "./art status take --wait")
                with patch.object(detached_run, "start", return_value=(None, {"ok": True, "state": "starting", "log": str(log)}, None)):
                    reply = art("run", "jobs/tiny.json", "--detach")
                    self.assertEqual(shlex.split(reply["next"])[1:], args)

    def test_startup_preserves_a_finished_failure_with_a_manifest(self):
        with tempfile.TemporaryDirectory(dir=main.ROOT) as folder:
            output = Path(folder)
            log = output / ".starting-ticket.log"
            manifest = "output/artpipe/take/manifest.json"
            log.write_text("\n".join((json.dumps({"manifest": manifest, "next": "./art status take --wait"}),
                                      json.dumps({"ok": False, "manifest": manifest, "state": "failed",
                                                  "error": "Missing input", "next": "./art status take"}))), encoding="utf-8")
            with patch.object(main, "OUT", output):
                reply = art("status", str(log), "--startup")
            self.assertFalse(reply["ok"])
            self.assertEqual(reply["state"], "failed")
            self.assertEqual(reply["error"], "Missing input")
            self.assertEqual(reply["next"], "./art status take")

    def test_picture_followup_shortlists_stages_and_respects_the_decision(self):
        with tempfile.TemporaryDirectory(dir=main.ROOT) as folder:
            output = Path(folder) / "output/artpipe"
            picture = Path("output/artpipe/take/asset/picture.png")
            manifest = Path("output/artpipe/take/manifest.json")
            (Path(folder) / picture).parent.mkdir(parents=True)
            (Path(folder) / picture).touch()
            (Path(folder) / manifest).write_text(json.dumps({"id": "take", "manifest": str(manifest), "state": "ok",
                "job": {"steps": [{"kind": "image", "id": "asset", "engine": "sdxl", "prompt": "A clay jug", "size": [768, 768]}]},
                "steps": [{"id": "asset", "state": "ok", "result": {"path": str(picture)}}]}), encoding="utf-8")
            with patch.object(main, "OUT", output):
                brief = art("next", "take/asset")
                self.assertLess(len(json.dumps(brief).encode()), 1800)
                self.assertEqual(brief.get("action"), "review_picture", brief)
                self.assertNotIn("next", brief)
                detail = art("next", "take/asset", "--stage", "detail")
                self.assertIn("ranges", detail["options"]["detail"])
                self.assertIn("enlarge", art("next", "take/asset", "--full")["next"])
                self.assertNotIn("next", art("saw", "take/asset", "The edge is wrong.", "--decision", "stop"))
                self.assertNotIn("next", art("next", "take/asset"))
                accepted = art("saw", "take/asset", "The edge is clear.", "--decision", "accept")
                self.assertEqual(accepted["next"], "./art bundle take asset")
                self.assertEqual(art("next", "take/asset")["next"], accepted["next"])

    def test_picture_removal_retry_is_the_first_followup(self):
        import flow

        command = """./art plan '{"goal":"edit","operation":"remove"}'"""
        retry = {"ok": True, "picture": "failed.png", "stage": "The target remains.",
                 "next": {"new_draft": {"command": command, "fields": {"goal": "edit"}}}}
        with patch.object(flow, "full", return_value=retry):
            record = type("Record", (), {"folder": Path("take")})()
            brief = flow.review_reply(record, "asset")
            detail = flow.review_reply(record, "asset", selected="new_draft")
        self.assertEqual(brief["next"], "./art next take/asset --stage new_draft")
        self.assertEqual(detail["next"], command)

    def test_errors_point_to_the_right_command_and_keep_legacy_detail_opt_in(self):
        for argv, command in ((["plan", '{"goal":"fx"}', "--wrong"], "./art plan --help"),
                              (["brief", "status", "DIR", "--wrong"], "./art brief status --help"),
                              (["saw"], "./art saw --help")):
            with self.subTest(argv=argv):
                problem = art(*argv)
                self.assertEqual(problem["next"], command)
                self.assertIn(command.removesuffix(" --help"), problem["usage"])
                self.assertNotIn("detail", problem)
                if "DIR" in argv:
                    self.assertIn("DIR", problem["replace"])
        with patch.dict(os.environ, ARTPIPE_ERROR_DETAILS="1"):
            legacy = art("describe", "--wrong")
        self.assertEqual(legacy["detail"], legacy["error"])

    def test_unknown_job_field_lists_valid_fields_and_the_next_command(self):
        problem = art("plan", '{"goal":"fx","efect":"sparks"}')
        self.assertIn("effect", problem["valid"])
        self.assertIn("efect", problem["error"])
        self.assertEqual(problem["next"], "./art describe particles")

    def test_brief_commands_keep_the_actual_folder_and_conflict_topic(self):
        import refbrief
        import refbrief_intake

        with tempfile.TemporaryDirectory() as root:
            folder = str(Path(root) / "a caller's brief")
            art("brief", "init", folder)
            doc = refbrief.load(folder)
            topic = "colour: left cuff"
            doc["conflicts"] = [{"topic": topic, "values": {"note": "blue", "reference": "green"}, "status": "open"}]
            refbrief.save(folder, doc)
            summary = refbrief_intake.summary(folder)
            self.assertIsNone(summary["next"])
            self.assertEqual(summary["action"], "choose_conflict_source")
            self.assertEqual(shlex.split(summary["choose"])[3:5], [folder, topic])
            self.assertEqual(shlex.split(summary["conflicts"][0]["change"])[3:5], [folder, topic])
            response = art("brief", "decide", folder, topic, "--use", "note", "--reason", "Requested colour")
            self.assertEqual(shlex.split(response["next"]), ["./art", "brief", "merge", folder])
            summary = refbrief_intake.summary(folder)
            self.assertEqual(shlex.split(summary["next"]), ["./art", "brief", "approve", folder, "--reviewer", "agent"])

    def test_install_preview_keeps_details_available_and_waits_for_permission(self):
        import installation
        import setup_settings

        checks = [{"id": f"component.{i}", "state": "missing", "license": "Apache-2.0"} for i in range(8)]
        report = {"ok": True, "ready": False, "dry_run": True, "download_bytes": 1024,
                  "downloaded_bytes": 0, "checks": checks, "models": checks, "fix_cmd": "./art install image"}
        with (patch.object(installation, "Plan"), patch.object(installation, "dry_run", return_value=report),
              patch.object(setup_settings, "get", return_value="ask_each_time")):
            preview = art("install", "--dry-run", "image")
            self.assertNotIn("checks", preview)
            self.assertLessEqual(len(preview["preview"]), 3)
            self.assertEqual(preview["action"], "confirm_with_user")
            self.assertNotIn("next", preview)
            self.assertEqual(preview["confirm_cmd"], "./art install image --user-confirmed")
            details = art(*shlex.split(preview["details"])[1:])
            self.assertEqual(details["checks"], checks)
            confirmed = art("install", "--dry-run", "image", "--user-confirmed")
            self.assertEqual(confirmed["next"], preview["confirm_cmd"])

    def test_install_preview_preserves_the_registration_flag_and_policy(self):
        import installation
        import setup_settings

        checks = [{"id": f"component.{i}", "state": "missing"} for i in range(4)]
        report = {"ok": True, "ready": False, "checks": checks, "download_bytes": 1024}
        args = ["install", "--dry-run", "image", "--no-register-model-paths"]
        with (patch.object(installation, "Plan"), patch.object(installation, "dry_run", return_value=report),
              patch.object(setup_settings, "get", return_value="ask_each_time") as setting):
            preview = art(*args)
            for key in ("confirm_cmd", "details"):
                self.assertIn("--no-register-model-paths", shlex.split(preview[key]))
            setting.return_value = "no"
            refused = art(*args)
            self.assertEqual(refused["action"], "downloads_disabled")
            self.assertNotIn("next", refused)

    def test_install_preview_uses_the_offline_model_path_command(self):
        import installation

        report = {"ok": True, "ready": False, "download_bytes": 0, "mapping_fix_cmd": installation.MAPPING_FIX}
        with patch.object(installation, "Plan"), patch.object(installation, "dry_run", return_value=report):
            reply = art("install", "image", "--dry-run")
        self.assertEqual(reply["next"], installation.MAPPING_FIX)

    def test_install_preview_does_not_suggest_changing_storage_for_a_broken_pin(self):
        import installation

        storage = {"detail": "Storage cap reached", "fix_cmd": "./art setup --set model_storage_gb=99 --by user"}
        report = {"ok": False, "ready": False, "download_bytes": 10, "storage_error": storage,
                  "errors": ["Storage cap reached", "Missing pinned checksum."]}
        with patch.object(installation, "Plan"), patch.object(installation, "dry_run", return_value=report):
            reply = art("install", "image", "--dry-run")
        self.assertEqual(reply["action"], "review_install_errors")
        self.assertNotIn("next", reply)

    def test_install_stdin_preview_tells_the_caller_how_to_replay_confirmation(self):
        import installation
        import setup_settings

        checks = [{"id": f"component.{i}", "state": "missing"} for i in range(4)]
        report = {"ok": True, "ready": False, "checks": checks, "download_bytes": 1024}
        job = '{"goal":"fx"}'
        with (patch.object(installation, "Plan"), patch.object(installation, "dry_run", return_value=report),
              patch.object(setup_settings, "get", return_value="ask_each_time"),
              patch.object(sys, "stdin", io.StringIO(job))):
            reply = art("install", "--dry-run", "--job", "-")
        self.assertEqual(shlex.split(reply["confirm_cmd"]), ["./art", "install", "--job", "-", "--user-confirmed"])
        self.assertIn("same job JSON on standard input", reply["input"])

    def test_install_with_an_explicit_model_does_not_check_the_default_model(self):
        import installation

        report = {"ok": True, "ready": True, "download_bytes": 0}
        with patch.object(installation, "Plan"), patch.object(installation, "dry_run", return_value=report):
            reply = art("install", "--dry-run", "image", "--model", "sdxl")
        self.assertNotIn("next", reply)
        self.assertIn("job that uses", reply["message"])

    def test_setup_names_the_first_unanswered_owner_question(self):
        import setup_settings

        with tempfile.TemporaryDirectory() as folder:
            initial = setup_settings.status(folder)
            self.assertEqual(initial["action"], "ask_user")
            self.assertEqual(initial["question"], initial["ask"][0])
            self.assertNotIn("next", initial)
            with patch.object(setup_settings, "_read", return_value={"answers": {
                    "downloads": {"value": "no"}, "model_storage_gb": {"value": 0}}}):
                done = setup_settings.status(folder)
            self.assertTrue(done["complete"])
            self.assertEqual(done["next"], "./art route")
