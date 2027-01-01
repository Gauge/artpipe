"""Run the shared managed launcher outside the lifetime of its calling terminal."""

import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

from startup_env import REPORTING_OFF
import comfy_launch

UNIT = "artpipe-comfyui.service"
UNIT_FLAGS = "ARTPIPE_COMFY_UNIT_FLAGS"


def available(port):
    # Keep private fixtures and staged installations out of the shared unit.
    if sys.platform != "linux" or port != 8188 or UNIT_FLAGS in os.environ or owns(os.getpid()):
        return False
    if not shutil.which("systemd-run") or not shutil.which("systemctl"):
        return False
    try:
        manager = subprocess.run(["systemctl", "--user", "show", "-p", "Version", "--value"],
                                 capture_output=True, text=True, timeout=3)
    except (OSError, subprocess.TimeoutExpired):
        return False
    version = re.match(r"\d+", manager.stdout)
    # ExitType=cgroup keeps the server and optional idle watcher together.
    return manager.returncode == 0 and version is not None and int(version[0]) >= 250


def owns(pid):
    try:
        groups = Path(f"/proc/{pid}/cgroup").read_text().splitlines()
    except OSError:
        return False
    return any(line.endswith("/" + UNIT) for line in groups)


def _loaded():
    result = subprocess.run(["systemctl", "--user", "show", "-p", "LoadState", "--value", UNIT],
                            capture_output=True, text=True, timeout=2)
    return result.stdout.strip() == "loaded"


def launch(home, tools, scratch, port, profile, idle_timeout, flags, timeout=None, *, deadline=None):
    """Re-enter the managed CLI in systemd, rebuilding any configured launcher environment."""
    checkout = tools.parents[1]
    launcher = checkout / "art"
    env = {"ARTPIPE_HOME": str(home), "COMFY_PORT": str(port),
           "TMPDIR": str(scratch), UNIT_FLAGS: json.dumps(flags), **comfy_launch.handed_on()}
    if os.environ.get("ARTPIPE_CARD_UUID"):
        env["ARTPIPE_GPU_DEVICE"] = os.environ["ARTPIPE_GPU_DEVICE"]
    svc_tools = Path(os.environ.get("ARTPIPE_SERVICE_TOOLS", ""))
    custom_launcher = Path(os.environ.get("ARTPIPE_LAUNCHER", ""))
    if svc_tools.is_absolute() and tools == svc_tools and custom_launcher.is_absolute():
        launcher = custom_launcher
        env["ARTPIPE_LAUNCHER"] = str(custom_launcher)
        env["ARTPIPE_SERVICE_TOOLS"] = str(svc_tools)
        if os.environ.get("ARTPIPE_SERVICE_TMP"):
            env["ARTPIPE_SERVICE_TMP"] = os.environ["ARTPIPE_SERVICE_TMP"]
        if os.environ.get("ARTPIPE_EXTRA_MODELS"):
            env["ARTPIPE_EXTRA_MODELS"] = os.environ["ARTPIPE_EXTRA_MODELS"]
        extra_env = json.loads(os.environ.get("ARTPIPE_LAUNCHER_ENV", "{}"))
        if isinstance(extra_env, dict):
            for k, v in extra_env.items():
                if isinstance(k, str) and isinstance(v, str):
                    env[k] = v
    env.update(REPORTING_OFF)
    env["ARTPIPE_PYTHON"] = str(comfy_launch.interpreter(home / "comfyui"))
    scratch.mkdir(parents=True, exist_ok=True)
    try:
        # After a guarded stop the idle watcher may sleep for up to five more
        # seconds. Give systemd time to collect it, without replacing a live unit.
        started = time.monotonic()
        if deadline is None:
            deadline = started + (timeout or comfy_launch.START_TIMEOUT)
        while _loaded():
            now = time.monotonic()
            if now - started >= 6 or now >= deadline:
                raise TimeoutError(f"Previous {UNIT} has not exited. Check ./art comfy health")
            time.sleep(.2)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"ComfyUI readiness wait expired before starting {UNIT}")
        env[comfy_launch.START_DEADLINE] = str(deadline)
        # The unit owns its server until readiness. Bound the unit as well as its caller.
        command = ["systemd-run", "--user", "--quiet", "--collect", f"--unit={UNIT}",
                   "--property=Type=forking", "--property=ExitType=cgroup",
                   f"--property=TimeoutStartSec={math.ceil(remaining * 1000)}ms",
                   "--property=TimeoutStopSec=15s", f"--working-directory={checkout}",
                   *(f"--setenv={key}={value}" for key, value in env.items()),
                   str(launcher), "comfy", "start", "--profile", profile, "--idle-timeout", str(idle_timeout),
                   "--startup-timeout", str(math.ceil(remaining))]
        result = subprocess.run(command, capture_output=True, text=True, timeout=remaining + 15)
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError(f"Readiness wait expired. Check ./art comfy health and {UNIT}") from exc
    if result.returncode:
        raise RuntimeError(f"{UNIT} launch failed. See journalctl --user -u {UNIT}. "
                           f"{result.stderr.strip()[:500]}")
