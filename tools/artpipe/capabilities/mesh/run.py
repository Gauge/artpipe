"""Run lean Pixal3D in a short-lived worker under the Artpipe card lease."""
import json
import os
from pathlib import Path
import platform
import subprocess
import tempfile
import time

import mesh_views

HERE = Path(__file__).parent
PIXAL = "pixal3d"
VRAM_MIB = 10500
RAM_MIB = 15100


def selected(job):
    return job["kind"] == "mesh" and job.get("loading") == "lean"


def preflight(job):
    """Return an admission error and a caller command before any GPU ticket."""
    if not selected(job):
        return None
    guide = "./art describe mesh --field loading"
    if platform.system() != "Linux":
        return ("Lean mesh workers require Linux with CUDA. Run on a Linux CUDA host, or use "
                "loading=comfy with model=mesh for one image or model=pixal3d for named views.", guide)
    if len(mesh_views.pictures(job)) > 1:
        return ("Lean mesh admission currently covers one cutout. Multi-view memory is unmeasured. "
                "For named views, use loading=comfy with model=pixal3d.", guide)
    return None


def require_ready(job):
    if issue := preflight(job):
        error = ValueError(issue[0])
        error.fix_cmd = issue[1]
        raise error


def validate(job):
    if job.get("loading", "comfy") not in ("comfy", "lean"):
        raise ValueError("mesh loading must be comfy or lean")
    if not selected(job):
        return
    if job.get("model", PIXAL) != PIXAL or job.get("variant", PIXAL) != PIXAL:
        raise ValueError("lean mesh uses model=pixal3d")
    if job.get("matte", "alpha") != "alpha":
        raise ValueError("lean mesh uses transparent cutouts. Run cutout first for a flat background.")
    if job.keys() & {"offload", "weight_dtype", "remesh"}:
        raise ValueError("lean mesh uses staged loading and its own solid mesh reconstruction")
    if job.get("material", "pbr") != "pbr":
        raise ValueError("lean Pixal3D generates a PBR mesh")


def python_path():
    from paths import runtime_home

    return runtime_home / "comfyui" / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def child_env():
    from comfy_env import environment
    from paths import runtime_home

    env = environment(runtime_home)
    env["PYTHONPATH"] = str(HERE.parents[1])
    env.update(dict.fromkeys(("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                              "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS", "MAX_JOBS",
                              "CMAKE_BUILD_PARALLEL_LEVEL"), "1"))
    return env


def launch(command, env, log, cancelled):
    import psutil

    from broker_runner import Cancelled

    floor = int(env.get("ARTPIPE_MESH_RAM_FLOOR_MIB", "0"))
    with subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT) as process:
        try:
            while process.poll() is None:
                if cancelled.wait(.2):
                    raise Cancelled("Mesh generator cancelled")
                if floor and psutil.virtual_memory().available < floor * 2**20:
                    raise RuntimeError(f"Mesh stopped at the configured {floor} MiB free RAM floor")
            if process.returncode:
                raise RuntimeError(f"Mesh worker exited {process.returncode}. See generator.log.")
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def _pixal(job, source, command, folder, invoke):
    import model_profiles as profiles
    from mesh_quality import face_target
    from paths import runtime_home, runtime_path

    args = [*command, "--comfy", str(runtime_home / "comfyui"), "--out", str(folder),
            "--seed", str(job["seed"]), "--faces", str(face_target(job)),
            "--resolution", str(job.get("resolution", 512)), "--tex-size", str(job.get("texture_size", 1024)),
            "--front", str(source), "--center-fill", "0.90"]
    for slot, file in profiles.files(job).items():
        args.extend(("--" + slot.replace("_", "-"), str(runtime_path(profiles.relative_file(slot, file, "mesh")))))
    invoke(args)
    report = json.loads((folder / "metrics.json").read_text())
    return {"peak_host_mib": report["peak_host_rumaxrss_mib"],
            "peak_gpu_mib": report.get("peak_gpu_mib"),
            "peak_torch_reserved_mib": report["peak_vram_reserved_mib"]}


def run(job, dest, source, *, priority=0):
    require_ready(job)
    from PIL import Image
    import broker_runner
    import gpu_cards
    from glbcheck import inspect_glb
    from mesh_quality import face_target
    import step_measure

    with Image.open(source) as image:
        lo, hi = image.convert("RGBA").getchannel("A").getextrema()
    if lo >= 128 or hi <= 127:
        raise ValueError("lean mesh requires an image with a visible subject and transparent background")
    gpu_cards.bind(launching=True)
    if not gpu_cards.current():
        raise ValueError("Choose a CUDA card with gpu_device before running a lean mesh")
    python = python_path()
    if not python.is_file():
        raise FileNotFoundError(f"Install the local Artpipe ComfyUI runtime for Pixal3D: {python}")
    command = [str(python), "-u", str(HERE / "pixal.py")]
    request = {"kind": "direct", "step": job["id"], "model": f"{PIXAL}-lean",
               "transient": True, "any_server": True,
               "resources": {"vram_mib": VRAM_MIB, "ram_mib": RAM_MIB, "estimated": True}}
    env = child_env()
    if floor := int(env.get("ARTPIPE_MESH_RAM_FLOOR_MIB", "0")):
        from lease_ram import headroom
        from paths import runtime_home
        import psutil

        memory = psutil.virtual_memory()
        reserve = headroom(memory.total // 2**20, runtime_home)
        request["resources"]["ram_mib"] += max(0, floor - reserve)
    with tempfile.TemporaryDirectory(dir=dest, prefix="mesh-worker-") as temporary:
        folder = Path(temporary)
        with (dest / "generator.log").open("w") as log:
            with broker_runner.gpu(request, priority, None) as (_, _, cancelled, _):
                started = time.monotonic()
                report = _pixal(job, source, command, folder,
                                lambda args: launch(args, env, log, cancelled))
                report["seconds"] = round(time.monotonic() - started, 2)
                step_measure.peak(report["peak_gpu_mib"])
        mesh = folder / "model.glb"
        check = inspect_glb(mesh, allow_open=job.get("allow_open", False))
        geometry = check["geometry"]
        if not check["images"]["items"] or "TEXCOORD_0" not in geometry["attributes"]:
            raise ValueError("Pixal3D did not generate a textured surface")
        path = dest / "pass-01.glb"
        mesh.replace(path)
    report.update(ok=True, generator=PIXAL, loading="lean", geometry=geometry, seed=job["seed"],
                  target_triangles=face_target(job), target_met=geometry["triangles"] <= face_target(job))
    (dest / "mesh.json").write_text(json.dumps(report, indent=2))
    return path
