"""Catalog and saved-job CLI parsing, documentation receipts and local dispatch."""
import argparse
from contextlib import nullcontext, redirect_stderr
from io import StringIO
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch, sentinel

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import catalog_cli as cli


class CatalogCliContracts(unittest.TestCase):
    def setUp(self):
        self.parser = argparse.ArgumentParser(prog="fixture")
        self.commands = self.parser.add_subparsers(dest="command")
        cli.register(self.commands)
        self.args = self.parser.parse_args

    def test_ids_keep_numeric_bounds_and_lowercase_gpu_receipts(self):
        self.assertEqual(cli.queue_id("fF" * 16), "ff" * 16)
        self.assertEqual(cli.queue_id("1" * 32), "1" * 32)
        self.assertEqual(cli.queue_id("00007"), 7)
        self.assertEqual(cli.queue_id(str(2**63 - 1)), 2**63 - 1)
        for invalid in ("0", str(2**63), "١", "Z" * 32, "anything"):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(
                ValueError, "^Expected a saved job number or GPU queue ID$",
            ):
                cli.queue_id(invalid)

    def test_parser_exposes_exact_defaults_and_required_command_arguments(self):
        for help_text in ("index, find and approve reviewed outputs", "schedule saved jobs or inspect the shared GPU queue"):
            self.assertIn(help_text, self.parser.format_help())
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            self.args(["catalog"])
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            self.args(["catalog", "promote"])
        query = self.commands.choices["catalog"]._subparsers._group_actions[0].choices
        self.assertIn("UTC run date", query["query"].format_help())
        self.assertEqual(self.args(["catalog", "query"]).limit, 10)
        self.assertIn("RUN/STEP", query["show"].format_help())
        self.assertIn("required if omitted from the review entry", query["promote"].format_help())
        self.assertEqual(vars(self.args(["catalog", "promote", "run/part", "--reviewer", "fixture"])),
                         {"command": "catalog", "action": "promote", "id": "run/part", "reviewer": "fixture"})
        self.assertEqual(vars(self.args(["queue", "add", "saved.json"])),
                         {"command": "queue", "action": "add", "job": "saved.json", "retries": 1})
        self.assertEqual(vars(self.args(["queue", "status"])),
                         {"command": "queue", "action": "status", "id": None, "limit": 10})
        self.assertEqual(vars(self.args(["queue", "cancel", "Ab" * 16])),
                         {"command": "queue", "action": "cancel", "id": "ab" * 16, "other_project": False})
        self.assertEqual(vars(self.args(["queue", "retry", "7"])),
                         {"command": "queue", "action": "retry", "id": 7})
        self.assertTrue(self.args(["queue", "list", "--all"]).all)

    def test_describe_returns_the_exact_machine_readable_schema(self):
        self.assertEqual(cli.describe(), {
            "ok": True, "guide": "docs/artpipe/CATALOG.md",
            "catalog": {
                "index": "", "query": "--kind --goal --tag --seed --model --review --date --limit",
                "show": "RUN/STEP", "promote": "RUN/STEP [--reviewer NAME]",
            },
            "asset": ["id", "kind", "goal", "seed", "model", "profile", "brief", "date", "tags", "path",
                      "sha256", "bytes", "size", "files", "warnings", "manifest", "manifest_sha256", "rights",
                      "defects", "manual_edits", "review", "reviewer", "review_path", "review_sha256", "accepted_at"],
            "review": cli.catalog.STATES, "review_entry": ["reviewed", "reviewer", "rights", "defects", "manual_edits", "tags"],
            "queue": {"add": "JOB [--retries N]", "run": "", "status": "[ID] [--limit N]",
                      "cancel": "ID [--other-project]", "retry": "NUMBER", "list": "[--all]", "measure": "MODEL"},
            "ids": {"saved": "job number", "gpu": "32 hexadecimal characters"},
            "counts": ["queued", "running", "succeeded", "failed", "cancelled"],
            "job": ["id", "job", "state", "attempts", "retries", "pid", "stale", "last", "history"],
            "attempt": ["n", "manifest", "log", "exit_code", "ok", "duration", "error"],
            "max_retries": cli.job_queue.MAX_RETRIES,
        })

    def test_dispatch_uses_correct_store_and_preserves_broker_arguments(self):
        root = Path("home")
        checkout = Path("checkout")

        def dispatch(*words):
            args = self.args(list(words))
            return cli.dispatch(root, args, sentinel.validate, sentinel.run, sentinel.api,
                                checkout=checkout, locks=sentinel.locks)

        with patch.object(cli, "database", return_value=nullcontext(sentinel.db)) as database, \
                patch.object(cli.catalog, "promote", return_value=sentinel.promoted) as promote, \
                patch.object(cli.job_queue, "cancel", return_value=sentinel.cancelled) as cancel, \
                patch.object(cli.job_queue, "retry", return_value=sentinel.retried) as retry, \
                patch.object(cli.broker_runner, "command", return_value=sentinel.broker) as broker:
            self.assertIs(dispatch("catalog", "promote", "run/part", "--reviewer", "fixture"), sentinel.promoted)
            database.assert_called_once_with(root, cli.catalog.SCHEMA)
            promote.assert_called_once_with(root, sentinel.db, "run/part", "fixture")
            self.assertIs(dispatch("queue", "cancel", "7"), sentinel.cancelled)
            with self.assertRaisesRegex(ValueError, "full ticket ID"):
                dispatch("queue", "cancel", "7", "--other-project")
            cancel.assert_called_once_with(sentinel.db, 7)
            database.assert_called_with(checkout, cli.job_queue.SCHEMA, folder=Path("data/artpipe"))
            self.assertIs(dispatch("queue", "retry", "17"), sentinel.retried)
            retry.assert_called_once_with(sentinel.db, 17)
            database.reset_mock()
            self.assertIs(dispatch("queue", "list", "--all"), sentinel.broker)
            self.assertIs(dispatch("queue", "measure", "fixture-model"), sentinel.broker)
            self.assertIs(dispatch("queue", "cancel", "Ab" * 16), sentinel.broker)
            self.assertEqual([(c.args[0].action, c.args[1]) for c in broker.call_args_list],
                             [("list", sentinel.locks), ("measure", sentinel.locks), ("cancel", sentinel.locks)])
            database.assert_not_called()

    def test_drain_converts_saved_job_success_to_exit_status(self):
        run = Mock(side_effect=[{"ok": True}, {"ok": False}])
        root, checkout = Path("home"), Path("checkout")
        results = []

        def drain(workspace, db, runner, api, *, home):
            self.assertEqual((workspace, db, api, home), (checkout, sentinel.db, sentinel.api, root))
            results.extend(runner({"id": value}, on_start=sentinel.callback) for value in (1, 2))
            return sentinel.drained

        with patch.object(cli, "database", return_value=nullcontext(sentinel.db)), \
                patch.object(cli.job_queue, "drain", side_effect=drain):
            reply = cli.dispatch(root, self.args(["queue", "run"]), sentinel.validate, run, sentinel.api,
                                 checkout=checkout, locks=sentinel.locks)
        self.assertIs(reply, sentinel.drained)
        self.assertEqual(results, [(0, {"ok": True}), (1, {"ok": False})])
        self.assertEqual([call.kwargs["on_start"] for call in run.call_args_list], [sentinel.callback] * 2)
