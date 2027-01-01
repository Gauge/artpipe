"""Guided setup keeps the agent CLI and uses the real saved-answer store."""

from contextlib import redirect_stdout
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import comfy_env
import main as art
import setup_guided as guided
import setup_settings


class GuidedSetup(unittest.TestCase):
    def test_a_running_server_without_templates_does_not_fail_setup(self):
        started = SimpleNamespace(stdout='{"ok":true,"address":"127.0.0.1:8190","started":false}')
        with (patch.object(guided, "ask", return_value="yes"),
              patch("comfy_launch.interpreter", return_value="python"),
              patch.object(guided.subprocess, "run", return_value=started),
              redirect_stdout(io.StringIO()) as out):
            guided.start("./art", [])
        self.assertIn("ComfyUI is running at 127.0.0.1:8190", out.getvalue())
        self.assertIn("comfyui_nodes/Artpipe/example_workflows/", out.getvalue())

    def test_wrong_answer_enter_defaults_and_saved_answers(self):
        with TemporaryDirectory() as folder, patch.dict(os.environ, ARTPIPE_HOME=folder):
            storage = {"models_used_bytes": 0, "disk_free_bytes": 40 * guided.GIB}
            with patch("builtins.input", side_effect=["maybe", "", "", ""]) as read, redirect_stdout(io.StringIO()) as out:
                self.assertEqual(guided.answers(storage, "./art"), {
                    "downloads": "yes", "model_storage_gb": 20, "commercial_use": "unsure",
                })
            self.assertIn("Enter yes, no, or ask each time.", out.getvalue())
            self.assertEqual(read.call_args_list[0], read.call_args_list[1])
            self.assertIn("[20]", read.call_args_list[2].args[0])
            with patch("builtins.input") as read, redirect_stdout(io.StringIO()) as out:
                self.assertEqual(guided.answers(storage, "./art")["model_storage_gb"], 20)
            read.assert_not_called()
            self.assertIn("Using your saved answers", out.getvalue())

    def cli(self, *args, tty=False):
        with (patch.object(sys, "argv", ["art", "setup", *args]),
              patch.object(sys.stdin, "isatty", return_value=tty),
              redirect_stdout(io.StringIO()) as out,
              patch.object(out, "isatty", return_value=tty)):
            return art.cli(), out.getvalue()

    def test_plain_setup_still_prints_json_on_a_terminal(self):
        with TemporaryDirectory() as folder, patch.dict(os.environ, ARTPIPE_HOME=folder):
            setup_settings.store(["downloads=no", "model_storage_gb=20", "commercial_use=unsure"], by="user")
            expected = setup_settings.status()
            import json

            code, text = self.cli(tty=True)
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(text), expected)

    def test_guided_refuses_without_tty_or_with_other_options_in_one_sentence(self):
        def check(args, tty, expected):
            code, text = self.cli(*args, tty=tty)
            self.assertEqual(code, 1)
            self.assertEqual(len(text.splitlines()), 1)
            self.assertIn(expected, text)

        check(("--guided",), False, "needs an interactive terminal")
        for args in (("--unattended",), ("--tools", "--stage", "comfy"), ("--set", "downloads=yes"), ("image",)):
            with self.subTest(args=args):
                check(("--guided", *args), True, "setup --guided on its own")

    def test_interrupt_or_end_of_input_give_one_line_and_preserve_answers(self):
        for signal in (KeyboardInterrupt, EOFError):
            with self.subTest(signal=signal), patch.object(guided, "install", side_effect=signal):
                self.assertEqual(self.cli("--guided", tty=True), (130, guided.INTERRUPTED + "\n"))

    def test_downloads_no_installs_tools_without_models(self):
        model = SimpleNamespace(state="missing", info={"id": "birefnet"})
        plan = SimpleNamespace(required=[model])
        with (patch.object(guided.setup_settings, "storage_facts", return_value={"disk_free_bytes": 0}),
              patch.object(guided, "answers", return_value={"downloads": "no"}),
              patch.object(guided.setup_runtime, "template_cards", return_value=[]),
              patch.object(guided, "template_steps", return_value=[]),
              patch.object(guided.installation, "Plan", return_value=plan),
              patch.object(guided.model_registry, "Registry"),
              patch.object(guided, "record_downloads"),
              patch.object(guided, "ask", return_value="yes"),
              patch.object(guided, "start"),
              patch.object(guided.setup_runtime, "command", return_value={"ok": True}) as tools,
              patch.object(guided.installation, "install") as models,
              redirect_stdout(io.StringIO()) as out):
            fake_art = SimpleNamespace(locks=lambda: {}, missing_packages=lambda _: [])
            self.assertEqual(guided.install(fake_art, "./art"), 0)
        self.assertEqual(tools.call_args.args, ({"comfy", "ffmpeg"},))
        models.assert_not_called()
        self.assertIn("leave", out.getvalue())
        self.assertIn("The templates need their models", out.getvalue())

    def test_cpu_guided_setup_requests_only_the_foreground_model(self):
        models = guided.model_registry.Registry(art.locks())
        with TemporaryDirectory() as folder:
            home = Path(folder).resolve()   # like the runtime home; Windows may name the folder RUNNER~1
            for gpu in (False, True):
                steps = guided.template_steps(art, gpu=gpu)
                plan = guided.installation.Plan(home, models, steps, art.missing_packages, check_tools=False)
                ids = {item.info["id"] for item in plan.required}
                if gpu:
                    self.assertIn("plugin.models.sam3.aemotion-5eac5d5.sam3.safetensors", ids)
                    self.assertTrue({"flux.klein4b", "klein.qwen3", "klein.vae", "birefnet"} <= ids)
                else:
                    self.assertEqual(ids, {"birefnet"})
                    self.assertLess(plan.download, 2 * guided.GIB)

    def test_start_later_names_the_cpu_profile_when_there_is_no_supported_card(self):
        with patch.object(guided, "ask", return_value="no"), redirect_stdout(io.StringIO()) as out:
            guided.start("./art", [])
        self.assertIn("Start it later with ./art comfy start --profile cpu.", out.getvalue())

    def test_frozen_windows_environments_keep_pytorch_versions(self):
        pins = (ROOT / comfy_env.PINS).read_text(encoding="utf-8")
        cuda = comfy_env._windows_freeze(pins, "cuda")
        cpu = comfy_env._windows_freeze(pins, "cpu")
        self.assertIn("torch==2.14.1+cu130\n", cuda)
        self.assertIn("torch==2.14.1+cpu\n", cpu)
        self.assertNotIn("triton==", cuda)
        self.assertNotIn("onnxruntime-gpu==", cpu)
        with self.assertRaisesRegex(ValueError, "freeze pin"):
            comfy_env._windows_freeze(pins.replace("torch==2.14.1", "torch==2.14.0"), "cuda")


@unittest.skipUnless(sys.platform.startswith("linux") and shutil.which("bash"), "needs Bash")
class LauncherSelection(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        shutil.copy(ROOT / "art", self.root)
        (self.root / "tools/artpipe").mkdir(parents=True)
        shutil.copy(ROOT / "tools/artpipe/bootstrap_python.sh", self.root / "tools/artpipe")
        (self.root / "old").mkdir()
        (self.root / "new").mkdir()
        old = self.root / "old/python3"
        old.write_text("#!/bin/sh\nexit 1\n")
        old.chmod(0o755)
        new = self.root / "new/python3"
        new.write_text('#!/bin/sh\nif [ "$5" = "import sys; sys.exit(sys.version_info < (3, 11, 4))" ]; then exit 0; fi\nprintf "new:%s\\n" "${ARTPIPE_PYTHON-unset}"\n')
        new.chmod(0o755)
        self.env = dict(os.environ, PATH=os.pathsep.join(map(str, (self.root / "old", self.root / "new", "/usr/bin"))),
                        ARTPIPE_HOME=str(self.root))
        self.env.pop("ARTPIPE_PYTHON", None)

    def launch(self, *args, shell=None):
        return subprocess.run([shutil.which("bash"), *(shell or ["./art"]), *args], cwd=self.root,
                              env=self.env, capture_output=True, text=True)

    def test_old_python_first_and_old_override_are_skipped(self):
        for override in (None, str(self.root / "old/python3")):
            with self.subTest(override=override):
                if override:
                    self.env["ARTPIPE_PYTHON"] = override
                result = self.launch("list")
                self.assertEqual((result.returncode, result.stdout), (0, "new:unset\n"), result.stderr)

    def test_no_python_keeps_guided_noninteractive_error(self):
        result = self.launch("setup", "--guided", shell=[
            "-c", 'command() { return 1; }; source ./art "$@"', "art",
        ])
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stdout, "Guided setup needs an interactive terminal; use ./art setup for JSON.\n")
