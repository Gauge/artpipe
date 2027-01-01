"""Start ComfyUI with the project-local Visual C++ runtime in its DLL search path."""

import os
from pathlib import Path
import runpy
import sys


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        from startup_env import disable_reporting
    finally:
        sys.path.pop(0)
    disable_reporting()

    runtime, server, *args = sys.argv[1:]
    sys.argv[:] = [server, *args]
    sys.path.insert(0, str(Path(server).parent))
    with os.add_dll_directory(runtime):
        runpy.run_path(server, run_name="__main__")


if __name__ == "__main__":
    main()
