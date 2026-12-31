"""Keeps the inputs of drawings that tests stage out of the checkout. Use as `setUpModule = item_stage_folder.away`."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import item_draw


def away():
    folder = tempfile.TemporaryDirectory()
    unittest.addModuleCleanup(folder.cleanup)
    held = patch.object(item_draw, "stage_folder", lambda key: Path(folder.name) / key)
    held.start()
    unittest.addModuleCleanup(held.stop)
