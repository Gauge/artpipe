"""Systemd command and timeout contracts without invoking the service manager."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import comfy_unit as unit


class ComfyUnitContracts(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.tools = self.root / "checkout/tools/artpipe"
        self.home = self.root / "home"
        self.scratch = self.root / "scratch"
        self.env = {}
        self.enterContext(patch.object(unit, "os", SimpleNamespace(environ=self.env, getpid=lambda: 42)))
        self.enterContext(patch.object(unit.subprocess, "run", side_effect=AssertionError("systemd must be stubbed")))

    def test_availability_requires_both_programs_and_exact_manager_version(self):
        with patch.object(unit.sys, "platform", "linux"), patch.object(unit, "owns", return_value=False) as owns, \
                patch.object(unit.shutil, "which", return_value="/fixture/bin") as which, \
                patch.object(unit.subprocess, "run", return_value=SimpleNamespace(stdout="250", returncode=0)) as run:
            self.assertIs(unit.available(8188), True)
            self.assertIs(unit.available(8189), False)
            owns.assert_called_once_with(42)
            self.assertEqual([call.args for call in which.call_args_list], [("systemd-run",), ("systemctl",)])
            run.assert_called_once_with(["systemctl", "--user", "show", "-p", "Version", "--value"],
                                        capture_output=True, text=True, timeout=3)
            for paths in ({"systemd-run": None, "systemctl": "/fixture"}, {"systemd-run": "/fixture", "systemctl": None}):
                which.side_effect = paths.__getitem__
                run.reset_mock()
                self.assertIs(unit.available(8188), False)
                run.assert_not_called()
            which.side_effect = None
            run.side_effect = OSError("fixture unavailable")
            self.assertIs(unit.available(8188), False)

    def test_owner_cgroup_and_load_state_use_exact_names(self):
        subjects = [
            ("0::/user.slice/" + unit.UNIT + "\n", True),
            ("0::/user.slice/other-" + unit.UNIT + "\n", False),
        ]
        for line, result in subjects:
            with self.subTest(line=line), patch.object(Path, "read_text", return_value=line, autospec=True) as read:
                self.assertIs(unit.owns(17), result)
                read.assert_called_once_with(Path("/proc/17/cgroup"))
        with patch.object(Path, "read_text", side_effect=OSError):
            self.assertIs(unit.owns(17), False)
        with patch.object(unit.subprocess, "run", return_value=SimpleNamespace(stdout="loaded\n")) as run:
            self.assertTrue(unit._loaded())
        run.assert_called_once_with(["systemctl", "--user", "show", "-p", "LoadState", "--value", unit.UNIT],
                                    capture_output=True, text=True, timeout=2)

    def test_launcher_preserves_custom_environment_and_waits_for_collection(self):
        launcher = self.root / "fixture-cli"
        self.env.update({
            "ARTPIPE_SERVICE_TOOLS": str(self.tools), "ARTPIPE_LAUNCHER": str(launcher),
            "ARTPIPE_SERVICE_TMP": str(self.root / "service"), "ARTPIPE_EXTRA_MODELS": str(self.root / "extra"),
            "ARTPIPE_LAUNCHER_ENV": json.dumps({"PYTHONPATH": "extra-packages", "MUST_SKIP": 42,
                                               "ORT_DISABLE_TELEMETRY": "0",
                                               "ARTPIPE_PYTHON": "/worker/cli/python"}),
        })
        clock = SimpleNamespace(monotonic=Mock(side_effect=[4., 5., 6.]), sleep=Mock())
        response = SimpleNamespace(returncode=0, stderr="")
        with patch.object(unit, "_loaded", side_effect=[True, False]), patch.object(unit, "time", clock), \
                patch.object(unit.subprocess, "run", return_value=response) as run:
            unit.launch(self.home, self.tools, self.scratch, 8188, "lowvram", 7, ["--cpu-vae"], 4.)
        clock.sleep.assert_called_once_with(.2)
        self.assertTrue(self.scratch.is_dir())
        argv, = run.call_args.args
        self.assertEqual(argv[:10], [
            "systemd-run", "--user", "--quiet", "--collect", f"--unit={unit.UNIT}",
            "--property=Type=forking", "--property=ExitType=cgroup", "--property=TimeoutStartSec=2000ms",
            "--property=TimeoutStopSec=15s",
            f"--working-directory={self.root / 'checkout'}",
        ])
        self.assertEqual(dict(token.removeprefix("--setenv=").split("=", 1) for token in argv[10:-9]), {
            "ARTPIPE_HOME": str(self.home), "ARTPIPE_PYTHON": str(self.home / "comfyui/.venv" / unit.comfy_launch.PYTHON),
            "COMFY_PORT": "8188", unit.comfy_launch.START_DEADLINE: "8.0",
            "TMPDIR": str(self.scratch), unit.UNIT_FLAGS: '["--cpu-vae"]', "ARTPIPE_LAUNCHER": str(launcher),
            "ARTPIPE_SERVICE_TOOLS": str(self.tools), "ARTPIPE_SERVICE_TMP": str(self.root / "service"),
            "ARTPIPE_EXTRA_MODELS": str(self.root / "extra"), "PYTHONPATH": "extra-packages",
            **unit.comfy_launch.handed_on(), **unit.REPORTING_OFF,
        })
        self.assertEqual(argv[-9:], [str(launcher), "comfy", "start", "--profile", "lowvram", "--idle-timeout", "7",
                                    "--startup-timeout", "2"])
        self.assertEqual(run.call_args.kwargs, {"capture_output": True, "text": True, "timeout": 17.})

    def test_default_launcher_and_exact_timeout_boundaries(self):
        for elapsed, limit in ((6., None), (2., 2.)):
            clock = SimpleNamespace(monotonic=Mock(side_effect=[0., elapsed]), sleep=Mock(side_effect=AssertionError("already expired")))
            with self.subTest(elapsed=elapsed), patch.object(unit, "time", clock), patch.object(unit, "_loaded", return_value=True), \
                    self.assertRaisesRegex(TimeoutError, "^Previous artpipe-comfyui.service has not exited"):
                unit.launch(self.home, self.tools, self.scratch, 8188, "default", 0, [], limit)
        for env in (
            {"ARTPIPE_SERVICE_TOOLS": str(self.root / "wrong/tools"), "ARTPIPE_LAUNCHER": str(self.root / "override")},
            {"ARTPIPE_SERVICE_TOOLS": str(self.tools), "ARTPIPE_LAUNCHER": "relative"},
        ):
            self.env.clear()
            self.env.update(env)
            clock = SimpleNamespace(monotonic=Mock(side_effect=[0., 1.]), sleep=Mock())
            with self.subTest(env=env), patch.object(unit, "_loaded", return_value=False), patch.object(unit, "time", clock), \
                    patch.object(unit.subprocess, "run", return_value=SimpleNamespace(returncode=0, stderr="")) as run:
                unit.launch(self.home, self.tools, self.scratch, 8188, "cpu", 0, [], 2.)
            self.assertEqual(run.call_args.args[0][-9], str(self.root / "checkout/art"))
            self.assertEqual(run.call_args.kwargs["timeout"], 16.)
        with patch.object(unit, "_loaded", return_value=False), \
                patch.object(unit.time, "monotonic", side_effect=[0., 2.]), \
                patch.object(unit.subprocess, "run") as run:
            with self.assertRaisesRegex(TimeoutError, "expired before starting"):
                unit.launch(self.home, self.tools, self.scratch, 8188, "cpu", 0, [], 2.)
            run.assert_not_called()

    def test_custom_launcher_does_not_require_extra_environment_and_bounds_error_text(self):
        self.env.update(ARTPIPE_SERVICE_TOOLS=str(self.tools), ARTPIPE_LAUNCHER=str(self.root / "fixture-cli"))
        bad = SimpleNamespace(returncode=1, stderr=" " + "x" * 510)
        with patch.object(unit, "_loaded", return_value=False), patch.object(unit.subprocess, "run", return_value=bad):
            with self.assertRaises(RuntimeError) as caught:
                unit.launch(self.home, self.tools, self.scratch, 8188, "cpu", 0, [], None)
        self.assertEqual(str(caught.exception),
                         f"{unit.UNIT} launch failed. See journalctl --user -u {unit.UNIT}. " + "x" * 500)
