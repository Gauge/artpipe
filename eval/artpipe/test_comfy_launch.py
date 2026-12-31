"""Managed startup environment checks with only local fixtures."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import comfy_launch


class ComfyLaunchTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_installed_python_probes_torch_without_importing_it(self):
        comfy = self.root / "comfyui"
        python = comfy_launch.interpreter(comfy)
        python.parent.mkdir(parents=True)
        with patch.object(comfy_launch.subprocess, "run") as run:
            with self.assertRaisesRegex(FileNotFoundError, "ComfyUI Python is missing"):
                comfy_launch.check_python(python, 20)
            run.assert_not_called()
            python.touch()
            run.return_value = SimpleNamespace(returncode=1, stderr="")
            with self.assertRaisesRegex(RuntimeError, "ComfyUI Python has no torch"):
                comfy_launch.check_python(python, 20)
            argv = run.call_args.args[0]
            self.assertEqual(argv[:4], [str(python), "-I", "-B", "-c"])
            self.assertIn("find_spec('torch')", argv[-1])
            self.assertEqual(run.call_args.kwargs["timeout"], 15)
            run.side_effect = subprocess.TimeoutExpired(argv, 2)
            with self.assertRaisesRegex(TimeoutError, "did not answer the torch check"):
                comfy_launch.check_python(python, 2)

    def test_manager_prestartup_is_disabled_without_losing_other_nodes(self):
        comfy = self.root / "comfyui"
        nodes = comfy / "custom_nodes"
        nodes.mkdir(parents=True)
        (nodes / "ComfyUI-Manager").mkdir()
        self.assertEqual(comfy_launch.node_flags(comfy), ["--disable-all-custom-nodes"])
        (nodes / "KJNodes").mkdir()
        (nodes / "other-pack.disabled").mkdir()
        (nodes / "local.py").touch()
        (comfy / "more-nodes/Depth").mkdir(parents=True)
        (comfy / "extra_model_paths.yaml").write_text("extra:\n  custom_nodes: more-nodes\n")
        self.assertEqual(comfy_launch.node_flags(comfy),
                         ["--disable-all-custom-nodes", "--whitelist-custom-nodes", "Depth", "KJNodes", "local.py"])
        self.assertEqual(comfy_launch.node_flags(comfy, ["--disable-all-custom-nodes"]), [])
