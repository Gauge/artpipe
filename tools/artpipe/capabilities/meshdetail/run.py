"""Finer shape for a mesh from its front picture, with Direct3D-V3 in one process per stage."""
import json
import os
from pathlib import Path
import subprocess

from PIL import Image

from .plan import FILES, need_mib, stages

WORKER = Path(__file__).with_name("infer.py")


def jobs(step, picture, cut, home):
    """What each process gets, in order. The first and the last work on the processor only."""
    todo = stages(step)
    names = {name: str(home / path) for name, path in FILES.items()}
    base = {"stages": todo, "seed": step["seed"], "steps": 15, "strength": float(step["strength"]), "faces": step["faces"], "picture": str(picture),
            "cut": cut, "comfyui": str(home / "comfyui"), "weights": names}
    return [dict(base, stage="count", loads=[])] + [dict(base, stage=stage, loads=[str(stage)] + (["vision"] + ([] if cut else ["matte"]) if stage == todo[0] else []))
            for stage in todo] + [dict(base, stage="reduce", loads=[])]


def surface(job, work):
    """Patches the stage works on: counted before the first one, found in the file the stage before left for the others."""
    from safetensors import safe_open

    if job["stage"] == job["stages"][0]:
        return json.loads((work / "stagecount.json").read_text())[0]["patches"]
    with safe_open(work / "latent.safetensors", "np") as f:
        return f.get_slice("coords").get_shape()[0]


def stage(job, work, name):
    """Run one process and return its report."""
    from broker_runner import gpu
    import gpu_admission
    import segment
    from step_measure import peak

    env = segment._worker_env()
    log = work / f"stage{job['stage']}.log"

    def process():
        (work / "job.json").write_text(json.dumps(job))
        with log.open("w") as errors, log.with_suffix(".out").open("w") as out:
            code = subprocess.run([str(segment.ml_python()), "-I", "-B", str(WORKER), str(work)], env=env,
                                  stdin=subprocess.DEVNULL, stdout=out, stderr=errors).returncode
        if code:
            lines = [x.strip() for x in log.read_text(errors="replace").splitlines() if x.strip()]
            raise RuntimeError(f"Direct3D-V3 stopped in its {job['stage']} part: " + (lines[-1][:300] if lines else f"code {code}"))
        return json.loads((work / f"stage{job['stage']}.json").read_text())

    if job["stage"] in ("count", "reduce"):
        env["CUDA_VISIBLE_DEVICES"] = ""
        return process()
    need = need_mib(job["stage"], surface(job, work))
    total = (gpu_admission.physical_sample() or {}).get("total_vram_mib")
    if total and need > total:
        raise RuntimeError(f"This shape needs {need} MiB of graphics memory at {job['stage']}, the card has {total}"
                           + (". Use resolution 512" if job["stage"] == 1024 else ""))
    job = dict(job, vram_mib=need)
    with gpu({"model": "direct3d-v3", "transient": True, "step": name, "resources": {"vram_mib": need, "estimated": True}},
             int(os.environ.get("ARTPIPE_GPU_PRIORITY", "1")), None,
             warm_weights=[Path(job["weights"][part]) for part in job["loads"]]):
        report = process()      # the card is given back only after this process is gone
        peak(max(row.get("peak_mib") or 0 for row in report))
    return report


def smooth_normals(vertices, faces):
    """Vertex normals weighted by triangle area. The reduction leaves tiny folded triangles. Weighted by angle, as
    trimesh does it, they turn a normal around and show as dark specks."""
    import numpy as np

    if (vertices.shape[1:] != (3,) or not np.isfinite(vertices).all()
            or faces.shape[1:] != (3,) or not len(faces) or faces.dtype.kind not in "iu"
            or faces.min() < 0 or faces.max() >= len(vertices)):
        raise ValueError("Detail model returned an invalid triangle mesh")
    a, b, c = (np.asarray(vertices, "<f8")[faces[:, i]] for i in range(3))
    cross = np.cross(b - a, c - a)
    if not cross.any():
        raise ValueError("Detail model returned a mesh with no triangle area")
    total = np.stack([sum(np.bincount(faces[:, i], cross[:, axis], len(vertices)) for i in range(3)) for axis in range(3)], 1)
    length = np.linalg.norm(total, axis=1, keepdims=True)
    return np.where(length > 0, total / np.where(length > 0, length, 1), (0., 0., 1.))


def run(step, dest, resolve, render):
    import numpy as np
    from safetensors.numpy import load_file, save_file
    import trimesh
    from paths import runtime_home

    source = resolve(step["picture"])
    with Image.open(source) as im:
        low, high = im.convert("RGBA").getchannel("A").getextrema()
    if not high:
        raise ValueError("The picture is fully transparent")
    mesh = trimesh.load(resolve(step["mesh"]), force="mesh", process=False)
    if not len(mesh.faces):
        raise ValueError("The mesh has no triangles")
    work = dest / "work"
    work.mkdir()
    save_file({"vertices": np.ascontiguousarray(mesh.vertices, "<f4"), "faces": np.ascontiguousarray(mesh.faces, "<i8")},
              work / "input.safetensors")
    log = {str(job["stage"]): stage(job, work, dest.name) for job in jobs(step, source, low < 128, runtime_home)}
    fine = load_file(work / "fine.safetensors")
    # Without a metal value viewers draw the surface as metal, nearly black.
    plain = trimesh.visual.material.PBRMaterial(name="Surface", baseColorFactor=[200, 200, 200, 255], metallicFactor=0.,
                                                roughnessFactor=.8)
    result = trimesh.Trimesh(fine["vertices"], fine["faces"], process=False,
                             vertex_normals=smooth_normals(fine["vertices"], fine["faces"]),
                             visual=trimesh.visual.TextureVisuals(material=plain))
    path = dest / "detailed.glb"
    trimesh.Scene(result).export(path, include_normals=True)
    for file in work.iterdir():
        file.unlink()
    work.rmdir()
    (dest / "meshdetail.json").write_text(json.dumps(
        {"resolution": int(step["resolution"]), "strength": step["strength"], "faces_in": len(mesh.faces), "faces": len(result.faces), "stages": log}, indent=2))
    return path
