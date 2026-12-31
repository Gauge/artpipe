"""Run focused Blender-side assertions through the shared headless test session."""

from pathlib import Path
import sys
import tempfile
import unittest

from blender_session import BlenderSession, ROOT as PROJECT_ROOT
sys.path.insert(0, str(PROJECT_ROOT / "tools/artpipe"))


def run_checks(script):
    scratch = PROJECT_ROOT / "data/artpipe/tmp"
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as folder:
        dest = Path(folder)
        session = BlenderSession(dest, threads=1)
        try:
            session.run(dest, f"../../eval/artpipe/{Path(script).name}")
        finally:
            session.close()


def check_in_blender(case):
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(case)
    if not unittest.TextTestRunner().run(suite).wasSuccessful():
        raise AssertionError("Blender scene checks failed")


def intercept_render(script, argument, callback):
    """Run a scene script with genuine scene operations and an observed render boundary."""
    import runpy
    from types import SimpleNamespace
    from unittest.mock import patch

    import bpy

    class Operations:
        render = SimpleNamespace(render=callback)

        def __getattr__(self, name):
            return getattr(bpy.ops, name)

    class SceneAPI:
        ops = Operations()

        def __getattr__(self, name):
            return getattr(bpy, name)

    with patch.dict(sys.modules, {"bpy": SceneAPI()}), patch.object(sys, "argv", ["blender", "--", str(argument)]):
        return runpy.run_path(str(script), run_name="__main__")
