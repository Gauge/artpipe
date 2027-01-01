"""Paths exposed by the closed runner on Linux and Windows."""

import os
from pathlib import Path, PurePosixPath

WORK = Path(os.environ.get("ARTPIPE_WORKBENCH_WORK", "/work"))
_inputs = os.environ.get("ARTPIPE_WORKBENCH_INPUTS", "/in")
INPUTS = Path(_inputs) if _inputs else None
TOOLS = Path(os.environ.get("ARTPIPE_WORKBENCH_TOOLS", "/tool"))


def job_path(value):
    """Resolve the logical path stored in a Workbench job document."""
    path = PurePosixPath(value)
    for name, folder in (("/work", WORK), ("/in", INPUTS), ("/tool", TOOLS)):
        if path.is_relative_to(name):
            if folder is None:
                raise ValueError("this Workbench job needs an input folder; supply --inputs")
            return folder.joinpath(*path.relative_to(name).parts)
    return Path(value)
