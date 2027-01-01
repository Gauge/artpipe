"""Model engines for `light_split`: Marigold IID Lighting v1.1 (albedo, diffuse shading, residual) and
Marigold Normals v1.1, run in an isolated `python -I` worker under one GPU lease per batch.

`intrinsics(images)` returns per image {"albedo", "shading", "residual"} as linear float32 (H, W, 3) in 0..1
(shading and residual are up to scale). `normals(images)` returns per image unit normals (H, W, 3) in the
view space of `light_split` (x right, y up, z toward the viewer).

Weights load only from `models/marigold-iid-lighting-v1-1` and `models/marigold-normals-v1-1` (fp16
safetensors, `local_files_only`, `use_safetensors`); nothing is downloaded or unpickled. The worker needs an
interpreter with Diffusers' Marigold pipelines (`diffusers_python`): `ARTPIPE_DIFFUSERS_PYTHON`, the ML
interpreter (with its own Diffusers, or an unpacked `packages/diffusers-*` or the pinned wheel, which
`./art install --component marigold` brings, put on its path), or
`packages/mvadapter/.venv`.
"""

from __future__ import annotations

from contextlib import nullcontext
import json
import os
from pathlib import Path
import sys
import tempfile

MODELS = {
    "intrinsics": {"dir": "marigold-iid-lighting-v1-1", "repo": "prs-eth/marigold-iid-lighting-v1-1",
                   "revision": "08c3930bb641abf786ba44ce92547507ebefbc16"},
    "normals": {"dir": "marigold-normals-v1-1", "repo": "prs-eth/marigold-normals-v1-1",
                "revision": "09cfdd258cb281fa006cf1afcd2284376d16687d"},
}
LICENCE = {"licence": "CreativeML Open RAIL++-M (card metadata: openrail++)",
           "commercial": "conditional: use-based restrictions of the OpenRAIL++ licence",
           "source": "https://huggingface.co/prs-eth", "format": "fp16 safetensors (diffusers)"}
DIFFUSERS_WHEEL = "moss/diffusers-0.43.0-py3-none-any.whl"     # one pinned file for sfx_moss and the marigold group
VRAM_MIB = 7000
STEPS = 4
RESOLUTION = 768


def model_dir(kind) -> Path:
    import segment

    for root in segment._model_roots():
        d = root / MODELS[kind]["dir"]
        if (d / "model_index.json").is_file() and (d / "unet/diffusion_pytorch_model.fp16.safetensors").is_file():
            return d
    raise FileNotFoundError(f"{MODELS[kind]['dir']} not found under the model roots; ./art install --component marigold fetches it")


def available(kind) -> bool:
    try:
        model_dir(kind)
        return diffusers_python() is not None
    except FileNotFoundError:
        return False


def _staged_diffusers():
    """What to put on the path: an unpacked `packages/diffusers-*`, newest first, else the installed wheel, or None."""
    import segment

    roots = [Path(p) for p in os.environ.get("ARTPIPE_EXTRA_PACKAGES", "").split(os.pathsep) if p]
    roots.append(Path(os.environ.get("ARTPIPE_HOME") or segment._runtime_home()) / "packages")
    for root in roots:
        found = sorted(root.glob("diffusers-*/diffusers/pipelines/marigold/pipeline_marigold_intrinsics.py"), reverse=True)
        if found:
            return found[0].parents[3]
        if (root / DIFFUSERS_WHEEL).is_file():      # imported from the wheel itself, as sfx_moss does
            return root / DIFFUSERS_WHEEL
    return None


def diffusers_python():
    """(interpreter, extra sys.path entry or None) able to run the Marigold pipelines, or None.

    Order: ARTPIPE_DIFFUSERS_PYTHON; the ML interpreter with its own Diffusers, an unpacked
    `packages/diffusers-*` or the installed wheel; `packages/mvadapter/.venv`. A file check, not an import: importing Diffusers
    from a cold disk takes minutes."""
    import comfy_launch
    import segment

    def has(py):
        venv = Path(py).parent.parent
        pipeline = "diffusers/pipelines/marigold/pipeline_marigold_intrinsics.py"
        return ((venv / "Lib/site-packages" / pipeline).is_file()
                or any(path.is_file() for path in (venv / "lib").glob(f"python3*/site-packages/{pipeline}")))

    override = os.environ.get("ARTPIPE_DIFFUSERS_PYTHON")
    if override and Path(override).is_file():
        return override, None
    try:
        ml = str(segment.ml_python())
    except Exception:  # noqa: BLE001 - no ML interpreter is a normal state
        ml = None
    if ml and Path(ml).is_file():
        if has(ml):
            return ml, None
        staged = _staged_diffusers()
        if staged is not None:
            return ml, str(staged)
    home = Path(os.environ.get("ARTPIPE_HOME") or segment._runtime_home())
    mv = comfy_launch.interpreter(home / "packages/mvadapter")
    if mv.is_file() and has(mv):
        return str(mv), None
    return None


def _run(kinds, images, *, priority=1, steps=STEPS, resolution=RESOLUTION, seed=0):
    """One worker and one lease for all `kinds`: a second start would import the libraries and queue again."""
    import numpy as np
    import segment
    import worker_run

    found = diffusers_python()
    if found is None:
        raise RuntimeError("no interpreter with diffusers Marigold pipelines (set ARTPIPE_DIFFUSERS_PYTHON)")
    py, extra_path = found
    folders = {kind: str(model_dir(kind)) for kind in kinds}
    with tempfile.TemporaryDirectory(prefix="light-") as tmp:
        job = {"models": folders, "images": [str(p) for p in images], "out": tmp,
               "priority": priority, "steps": steps, "resolution": resolution, "seed": seed, "path": extra_path}
        job_file = Path(tmp) / "job.json"
        job_file.write_text(json.dumps(job))
        worker_run.run([py, "-I", str(Path(__file__).resolve()), str(job_file)], segment._worker_env(),
                       f"marigold {' and '.join(kinds)}")
        out = []
        for i in range(len(images)):
            out.append({k: np.load(p) for k, p in ((p.stem.split(".", 1)[1], p) for p in sorted(Path(tmp).glob(f"{i:04d}.*.npy")))})
        return out


def intrinsics(images, **kw):
    """[{"albedo", "shading", "residual"}] linear float32 (H, W, 3) per image (match input resolution)."""
    return _run(["intrinsics"], images, **kw)


def normals(images, **kw):
    """[unit normals (H, W, 3) float32, view space x right, y up, z toward the viewer] per image."""
    return [r["normals"] for r in _run(["normals"], images, **kw)]


def maps(images, **kw):
    """`intrinsics` and `normals` ("normals" key) of each image in one go."""
    return _run(["intrinsics", "normals"], images, **kw)


def _worker(job_file) -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    job = json.loads(Path(job_file).read_text())
    if job.get("path"):
        sys.path.insert(0, job["path"])
    import hashlib
    import numpy as np
    import torch
    from PIL import Image
    from diffusers import MarigoldIntrinsicsPipeline, MarigoldNormalsPipeline
    from broker_runner import gpu
    from host_info import worker_card

    device = worker_card(torch)
    dtype = torch.float16 if device == "cuda" else torch.float32
    kinds = job["models"]
    lease_job = {"model": "marigold-" + "+".join(kinds), "transient": True, "starts_short": True, "any_server": True,
                 "task": "light_models:" + hashlib.sha256(json.dumps(job["images"]).encode()).hexdigest()[:16],
                 "resources": {"vram_mib": VRAM_MIB, "source": "light_models_budget", "hard_limit": True}}
    pipelines = {"intrinsics": MarigoldIntrinsicsPipeline, "normals": MarigoldNormalsPipeline}
    weights = tuple(Path(folder) / name for folder in kinds.values() for name in ("unet", "vae"))
    lease = gpu(lease_job, int(job["priority"]), None, warm_weights=weights) if device == "cuda" else nullcontext()
    with lease:
        if device == "cuda":
            try:  # an idle shared ComfyUI may still hold its models; ask it to unload (no-op while it is busy)
                import comfy_server
                comfy_server.free_idle()
            except Exception as exc:  # noqa: BLE001 - no local ComfyUI is a normal state
                print(f"light_models: ComfyUI unload skipped ({type(exc).__name__}: {exc})", file=sys.stderr)
        for kind, folder in kinds.items():
            pipe = pipelines[kind].from_pretrained(folder, variant="fp16", torch_dtype=dtype, local_files_only=True,
                                                   use_safetensors=True).to(device)
            pipe.set_progress_bar_config(disable=True)
            for i, path in enumerate(job["images"]):
                with Image.open(path) as im:
                    rgb = im.convert("RGB")
                gen = torch.Generator(device=device).manual_seed(int(job["seed"]))
                with torch.no_grad():
                    res = pipe(rgb, num_inference_steps=int(job["steps"]), processing_resolution=int(job["resolution"]),
                               match_input_resolution=True, generator=gen, output_type="np")
                pred = np.asarray(res.prediction, dtype=np.float32)
                if kind == "intrinsics":
                    names = pipe.target_properties["target_names"]
                    for t, name in enumerate(names):
                        np.save(Path(job["out"]) / f"{i:04d}.{name}.npy", pred[t])
                else:
                    n = pred[0]
                    n = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)
                    np.save(Path(job["out"]) / f"{i:04d}.normals.npy", n.astype(np.float32))
            del pipe
            if device == "cuda":
                torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    sys.exit(_worker(sys.argv[1]))
