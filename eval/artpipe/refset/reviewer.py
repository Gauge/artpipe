"""Development entry point for the shipped visual reviewer."""

from pathlib import Path
import runpy
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools/artpipe"))

if __name__ == "__main__":
    runpy.run_module("standard_reviewer", run_name="__main__")
else:
    import standard_reviewer
    sys.modules[__name__] = standard_reviewer
