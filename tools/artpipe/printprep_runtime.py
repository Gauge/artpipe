"""Select and check the interpreter that runs Print Prep geometry."""

from functools import lru_cache
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

if __name__ != "__main__":
    from paths import runtime_home


STAGE = "printprep"
TOOL = "Print Prep Python"
IMPORTS = ("numpy", "scipy.spatial", "PIL.Image", "manifold3d", "embreex.rtcore_scene",
           "rtree", "numba", "trimesh.ray.ray_pyembree")
PROBE_TIMEOUT = "timed out during its import check"


def needs_geometry(step):
    return step["kind"] == "printprep" and step.get("mode") != "ranges"


def venv_python(venv):
    return venv / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


def worker_python(home=None):
    if override := os.environ.get("ARTPIPE_PRINT_PYTHON"):
        return shutil.which(override) or override
    managed = venv_python((home or runtime_home) / "packages" / STAGE)
    return str(managed) if managed.is_file() else sys.executable


def setup_command(stages=(STAGE,)):
    if platform.machine().lower() not in ("x86_64", "amd64"):
        return None
    args = " setup --tools" + "".join(f" --stage {stage}" for stage in stages)
    if sys.platform == "win32":
        return r".\art.cmd" + args
    if sys.platform == "linux":
        libc, version = platform.libc_ver()
        parts = version.split(".")[:2]
        if libc == "glibc" and all(part.isdecimal() for part in parts) and tuple(map(int, parts)) >= (2, 27):
            return "./art" + args


def can_setup():
    return not os.environ.get("ARTPIPE_PRINT_PYTHON") and setup_command() is not None


@lru_cache(maxsize=8)
def import_fault(python, modules=IMPORTS, *, timeout=15, isolated=False):
    """Load the native modules in the worker, without network or geometry work."""
    env = {**os.environ, **dict.fromkeys(("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS",
                                         "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "TBB_NUM_THREADS"), "1")}
    args = ["-I", "-B"] if isolated else ["-B"]
    try:
        result = subprocess.run([python, *args, str(Path(__file__).resolve()), *modules], env=env,
                                check=True, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return PROBE_TIMEOUT
    except OSError as error:
        return f"could not start its import check ({error.strerror or error})"
    except subprocess.CalledProcessError as error:
        return f"exited during its import check (status {error.returncode})"
    return result.stdout.strip()


def worker_fault(python, modules=IMPORTS):
    if fault := import_fault(python, modules):
        detail = f"Print Prep Python ({python}) {fault}."
        if fault == PROBE_TIMEOUT:
            return detail + " Retry doctor when the host is less busy to verify the installation."
        if os.environ.get("ARTPIPE_PRINT_PYTHON"):
            return detail + " Set ARTPIPE_PRINT_PYTHON to a Python with the listed dependencies or unset it to use the managed runtime."
        if command := setup_command():
            return f"{detail} Run {command}"
        return detail + " Set ARTPIPE_PRINT_PYTHON to a Python with the listed dependencies."


def crossing_advice(step):
    if step["kind"] != "printprep" or step.get("mode") != "solidify" or not (value := step.get("crossing_python")):
        return None
    if value.startswith(("@", "$")):
        return None  # A generated or bound path may only be available when the job runs.
    python = str(Path(value).expanduser().absolute())
    required = ("numpy", "igl:FastWindingNumberBVH,winding_number",
                "igl.copyleft.cgal:remesh_self_intersections,mesh_boolean")
    if fault := import_fault(python, required, isolated=True):
        return (f"crossing_python ({python}) {fault}. For crossing repair, set crossing_python to a separate "
                "Python with NumPy and libigl/CGAL (the optional GPL lane in docs/artpipe/PRINT-PREP.md), "
                "or supply a repaired source mesh and remove crossing_python.")


def inspect_preview(path):
    """Use the selected geometry Python for the plate's proof PNG."""
    try:
        result = subprocess.run([worker_python(), "-B", str(Path(__file__).resolve()), "--preview", str(path)],
                                check=True, capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError) as error:
        raise ValueError("Print Prep Python could not check the plate preview") from error
    facts = json.loads(result.stdout)
    if "error" in facts:
        raise ValueError(facts["error"])
    return facts


def preview_facts(path):
    from acceptance import verified_image

    try:
        with verified_image(path) as image:
            image.load()
            return {"size": list(image.size), "mode": image.mode}
    except (OSError, ValueError, SyntaxError, ImportError) as error:
        return {"error": str(error)}


def probe(modules):
    import importlib

    missing, broken = [], []
    for name in modules:
        try:
            module, _, members = name.partition(":")
            imported = importlib.import_module(module)
            if members:
                for member in members.split(","):
                    getattr(imported, member)
        except ModuleNotFoundError as error:
            if error.name:
                base = error.name.split(".", 1)[0]
                if base not in missing:
                    missing.append(base)
            else:
                broken.append(f"{name}: {error}")
        except Exception as error:
            broken.append(f"{name}: {error}")
    faults = []
    if missing:
        faults.append("is missing " + ", ".join(missing))
    if broken:
        faults.append("cannot import " + ", ".join(broken))
    print("; ".join(faults))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--preview":
        print(json.dumps(preview_facts(Path(sys.argv[2]))))
    else:
        probe(sys.argv[1:])
