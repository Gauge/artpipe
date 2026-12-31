"""Another Blender than the pinned one changes a fit, so it never runs unnoticed."""
import os
import sys
from pathlib import Path
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from capabilities.objectfit import blender


class FitBlender(unittest.TestCase):
    def ask(self, text, override=""):
        with patch.object(blender.capacity, "blender_command", return_value=["/some/blender"]), \
             patch.object(blender.subprocess, "check_output", return_value=text.encode()), \
             patch.dict(os.environ, {"ARTPIPE_BLENDER": override}):
            return blender.version()

    def test_the_pinned_version_runs(self):
        self.assertEqual(self.ask(f"Blender {blender.pinned()} LTS\n"), blender.pinned())

    def test_another_version_is_refused_unless_it_was_chosen(self):
        with self.assertRaisesRegex(ValueError, "is Blender 9.9.1"):
            self.ask("Blender 9.9.1\n")
        self.assertEqual(self.ask("Blender 9.9.1\n", "/some/blender"), "9.9.1")


if __name__ == "__main__":
    unittest.main()
