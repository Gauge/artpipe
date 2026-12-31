"""Ordinary lookups should leave render dependencies and unrelated planning hooks unloaded."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


class CLIStartup(unittest.TestCase):
    def test_image_plan_and_route_imports(self):
        script = """
import importlib.util
import sys
sys.path.insert(0, 'tools/artpipe')
class RejectHeavyImports:
    def find_spec(self, fullname, path, target=None):
        if fullname in {'torch', 'numpy', 'PIL', 'cv2', 'onnxruntime', 'scipy', 'capabilities.livesplash.plan'}:
            # Doctor may check package availability without importing it.
            return importlib.util.spec_from_loader(fullname, self)
    def create_module(self, spec):
        raise AssertionError(spec.name)
    def exec_module(self, module):
        raise AssertionError(module.__name__)
sys.meta_path.insert(0, RejectHeavyImports())
import host_info, main
main.diagnostic_hardware = lambda *_: dict(devices=[], ram_mib=8192, ram_available_mib=6144,
                                           device_resolution=host_info.resolve_device([]))
for args in (['route'], ['plan', '{"goal":"image","prompt":"a blue vase","finish":false,"engine":"klein","steps":12,"sampler":"euler","scheduler":"simple","size":[1024,1024]}'], ['route','image']):
    sys.argv = ['art', *args]
    result = main.main()
    assert result['ok'], result
"""
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run([sys.executable, "-I", "-B", "-S", "-c", script], cwd=ROOT, check=True,
                           env=dict(os.environ, ARTPIPE_HOME=tmp, ARTPIPE_GPU_DEVICE="cpu", PATH=tmp, HOME=tmp))

    def test_setup_bytecode_detects_a_same_size_edit_with_restored_mtime(self):
        import importlib.util
        from types import SimpleNamespace
        from unittest import mock
        sys.path.insert(0, str(ROOT / "tools/artpipe"))
        self.addCleanup(sys.path.pop, 0)
        import setup_settings

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            source = folder / "sample.py"
            source.write_text("value = 1")
            stamp = source.stat().st_mtime_ns
            with mock.patch.object(sys, "pycache_prefix", None):
                setup_settings.prepare_cli(folder, [SimpleNamespace(__file__=str(source))])
                self.assertTrue(Path(importlib.util.cache_from_source(str(source))).is_file())
            source.write_text("value = 2")
            os.utime(source, ns=(stamp, stamp))
            actual = subprocess.check_output([sys.executable, "-I", "-B", "-S", "-c",
                                              "import sys; sys.path.insert(0, '.'); import sample; print(sample.value)"],
                                             cwd=tmp, text=True)
            self.assertEqual(actual.strip(), "2")
