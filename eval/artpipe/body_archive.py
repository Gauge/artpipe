"""Where the tests find the pinned body: in this checkout, else in the installation that ARTPIPE_CANONICAL names. It is only read."""
import os
from pathlib import Path
from unittest import mock

from capabilities.charbase import base

OWN = Path(base.archive())
SHARED = os.environ.get("ARTPIPE_CANONICAL")
ARCHIVE = next((p for p in (OWN, *([Path(SHARED) / "models/charbase" / OWN.name] if SHARED else [])) if p.is_file()), None)
STEPS = os.environ.get("ARTPIPE_TEST_STEPS") == "1"
LONG = "too long for the suite, tools/dev/steps_run.py runs it"


def use(case):
    """A setUpClass or test that reads the body through it."""
    p = mock.patch.object(base, "archive", lambda: ARCHIVE)
    p.start()
    (case.addClassCleanup if isinstance(case, type) else case.addCleanup)(p.stop)
