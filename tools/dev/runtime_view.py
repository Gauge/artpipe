"""Enter the optional developer NVMe view for a command that can load models."""

import os
from pathlib import Path
import shutil
import sys


def model_command(args):
    if not args:
        return False
    if args[0] == "inspect":
        return any(arg.partition("=")[0] in {"--vision", "--vision-mode", "--ask", "--items"} for arg in args)
    if args[0] in {"run", "make", "retry", "samples", "bench", "regress", "tune", "sweep"}:
        return True
    return tuple(args[:2]) in {("queue", "run"), ("set", "replay"), ("comfy", "sandbox"), ("comfy", "start")}


def enter(root, home, args):
    """Keep the selected runtime home. Only use a view staged from that installation."""
    if (not model_command(args) or os.environ.get("ARTPIPE_NVME") == "0"
            or os.environ.get("ARTPIPE_NVME_VIEW") == str(home)):
        return
    if not sys.platform.startswith("linux") or not shutil.which("bwrap"):
        return
    if not (development := os.environ.get("ARTPIPE_DEV_ROOT")):
        if os.environ.get("ARTPIPE_NVME") == "1":
            raise SystemExit("Set ARTPIPE_DEV_ROOT to use the staged runtime")
        return
    base = Path(development).expanduser()
    launcher = root / "tools/dev/nvme-art"
    ready = base / "runtime/ready"
    try:
        source = Path((ready / "source").read_text(encoding="utf-8").strip())
        if not source.is_absolute() or source.resolve() != home:
            return
        if not (ready / "models.json").is_file() or not launcher.is_file():
            return
    except (OSError, ValueError):
        return
    # The marker also stops a second entry if the launcher decides that the command needs no view.
    env = dict(os.environ, ARTPIPE_DEV_ROOT=str(base.resolve()), ARTPIPE_CANONICAL=str(home), ARTPIPE_NVME_VIEW=str(home))
    os.chdir(root)
    os.execve(sys.executable, [sys.executable, "-IB", str(launcher), *args], env)
