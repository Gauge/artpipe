"""Route, plan, doctor, install --dry-run, status, recover and the start of run for every kind in a used home: one measurement or only faults, an older queue, settings of candidate 2, and ComfyUI off."""
import os
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lived_home


@unittest.skipIf(os.name == "nt", "its stand-in for nvidia-smi is a shell script")
class LivedHomeFewTests(lived_home.Walk, unittest.TestCase):
    life = "few"
