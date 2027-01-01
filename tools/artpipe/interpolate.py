"""Frame timing and Practical-RIFE subprocess. Planning needs only the stdlib."""

import json
import math
import os
from fractions import Fraction
from pathlib import Path
import subprocess

import capacity
import paths
from paths import package_path
import vid2sheet


FIELDS = "input multiplier fps target_fps loop"
REQUIRED = "input"
LOCK = Path(__file__).resolve().parents[2] / "workflows/artpipe/rife.lock.json"
INSTALL_CMD = "./art setup --tools --stage rife"
_INITIAL_HOME = paths.runtime_home
runtime_home = _INITIAL_HOME


def _home(home=None):
    if home is not None:
        return Path(home)
    return Path(runtime_home if runtime_home != _INITIAL_HOME else paths.runtime_home)


def python_path(home=None):
    binary = "Scripts/python.exe" if os.name == "nt" else "bin/python"
    return package_path(_home(home), "rife") / ".venv" / binary


def required_files():
    from model_records import recipe
    return tuple(row["path"] for row in recipe("rife")["files"])


def missing_files(home=None):
    base = _home(home)
    return [rel for rel in required_files() if not (base / rel).is_file()]


def environment_problems(steps, home=None):
    """An interrupted uv install can leave a Python binary and empty package directories."""
    if steps is not None and not any(j["kind"] == "interpolate" for j in steps):
        return []
    py = python_path() if home is None else python_path(home)
    if not py.is_file():
        return [f"RIFE environment (run {INSTALL_CMD})"]
    probe = ("from importlib.util import find_spec\n"
             "for name in ('PIL', 'numpy', 'torch'):\n"
             "    spec = find_spec(name)\n"
             "    if not spec or not spec.origin: print('RIFE ' + name)")
    try:
        result = subprocess.run([str(py), "-I", "-B", "-c", probe], text=True,
                                capture_output=True, timeout=2)
    except subprocess.TimeoutExpired:  # a cold or busy disk, not a missing program: look at the files instead
        site = "Lib/site-packages" if os.name == "nt" else "lib/python*/site-packages"
        return ["RIFE " + name for name in ("PIL", "numpy", "torch")
                if not any(py.parent.parent.glob(f"{site}/{name}/__init__.py"))]
    except OSError:
        return ["RIFE Python"]
    return result.stdout.splitlines() if not result.returncode else ["RIFE Python"]


def rife_status(home=None):
    base = _home(home)
    missing = [*missing_files(base), *environment_problems([{"kind": "interpolate"}], home=base)]
    installed = not missing
    info = {
        "rife_installed": installed,
        "engine": "Practical-RIFE 4.26",
        "device": "cpu",
        "fallback": "none",
        "note": ("Runs Practical-RIFE 4.26 on the CPU; never falls back to frame blending."
                 if installed else
                 f"Practical-RIFE 4.26 is not installed; interpolate stops instead of falling back to frame blending. Install with {INSTALL_CMD}."),
    }
    if not installed:
        info.update(missing=missing, install=INSTALL_CMD)
    return info


def validate(job):
    if "multiplier" in job and "target_fps" in job:
        raise ValueError("choose multiplier or target_fps")
    m = job.get("multiplier", 2)
    if type(m) is not int or m < 2:
        raise ValueError("multiplier must be an integer >= 2")
    for key in ("fps", "target_fps"):
        value = job.get(key, 24)
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value <= 1000:
            raise ValueError(f"{key} must be in (0,1000]")
    if "fps" in job:
        rates(job, job["fps"])


def rates(job, source):
    fps = Fraction(str(source))
    target = Fraction(str(job["target_fps"])) if "target_fps" in job else fps * job.get("multiplier", 2)
    if not fps < target <= 1000:
        raise ValueError("output fps must exceed source fps and be at most 1000")
    return float(target), target / fps


def frame_count(n, ratio, loop):
    # Round the number of intervals once. Spread any sub-tick error evenly.
    ticks = int((n if loop else n - 1) * ratio + Fraction(1, 2))
    return ticks if loop else ticks + 1


def interpolate(job, dest, resolve, render):
    from PIL import Image

    validate(job)
    source = resolve(job["input"])
    if source.is_dir():
        metadata = source.with_name("frames.json")
        paths = vid2sheet.png_sequence(source)
        defaults = vid2sheet.directory_playback(source, len(paths))
        if not defaults and source.name == "frames" and vid2sheet.is_sequence(metadata):
            if metadata.is_symlink():
                raise ValueError("Expected local frames.json beside the frames directory")
            defaults, paths = vid2sheet.read_sequence(resolve(metadata))
    else:
        defaults, paths = vid2sheet.read_sequence(source)
    if len(paths) < 2:
        raise ValueError("interpolation needs at least two PNG frames")
    paths = [resolve(p) for p in paths]
    size = None
    for path in paths:
        with Image.open(path) as frame:
            if frame.format != "PNG" or (size and frame.size != size):
                raise ValueError("interpolation requires equal-size PNG frames")
            size = frame.size
    loop = job.get("loop", defaults.get("loop", False))
    fps, ratio = rates(job, job.get("fps", defaults.get("fps", 24)))
    count = frame_count(len(paths), ratio, loop)
    status = rife_status()
    if not status["rife_installed"]:
        raise RuntimeError(status["note"])
    folder = dest / "frames"
    folder.mkdir()
    spec = {"paths": list(map(str, paths)), "folder": str(folder), "count": count, "loop": loop,
            "weights": str(_home() / required_files()[0]), "threads": capacity.threads(4)}
    proc = subprocess.run(
        [str(python_path()), "-I", "-B", str(Path(__file__).with_name("rife_worker.py"))],
        input=json.dumps(spec), capture_output=True, text=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
    )
    if proc.returncode:
        raise RuntimeError("RIFE failed: " + proc.stderr.strip()[-1200:])
    pivot = defaults.get("pivot", (0.5, 0.5))
    anchor = [round(n * p) for n, p in zip(size, pivot)]
    return vid2sheet.write_sequence(dest, count, fps, size, anchor, "fixed", loop,
                                    defaults.get("blend", "normal"))
