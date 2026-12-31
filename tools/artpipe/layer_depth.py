"""Relative depth for layer ordering: Depth Anything V2 Small (Apache-2.0, safetensors, transformers port).

`estimate(images)` returns one float32 map per image, normalised to 0..1 with larger meaning nearer. The
model runs in an isolated `python -I` worker under one priority-1 GPU lease for the whole batch, loads
only `model.safetensors` from `models/depth-anything-v2-small-abstract` and never downloads. With `device="cpu"`
it hides the GPU and takes no lease (under a second a picture on a desktop CPU).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile

MODEL_DIR = "depth-anything-v2-small-abstract"
VRAM_MIB = 1500
LICENCE = {"model": "depth-anything/Depth-Anything-V2-Small-hf", "licence": "Apache-2.0", "commercial": True}


def model_dir() -> Path:
    import segment

    return segment.find_model_dir(MODEL_DIR)


INSTALL = "./art install --component depth-v2-small"
STEP = .02           # least step between neighbouring places that tells one thing from another
STEPS = 5e-4         # least share of the picture with such a step


def has_steps(depth):
    """Whether a map (0..1) has steps at all. On a flat or an evenly falling one nothing lies in front of anything."""
    import cv2
    import numpy as np

    small = cv2.resize(np.asarray(depth, np.float32), (256, 256), interpolation=cv2.INTER_AREA)
    even = cv2.blur(small, (9, 9))
    return bool((np.abs(small - even)[4:-4, 4:-4] > STEP).mean() > STEPS)


def estimate(images, *, priority=1, device="auto", clip=True):
    """`clip=False` keeps the nearest and farthest hundredth past 0..1 instead of cutting them off flat."""
    import numpy as np
    import segment
    import worker_run

    folder = model_dir()
    if not (folder / "model.safetensors").is_file():
        raise FileNotFoundError(f"{folder}/model.safetensors not found")
    with tempfile.TemporaryDirectory(prefix="layer-depth-") as tmp:
        job = {"images": [str(p) for p in images], "model": str(folder), "out": tmp, "priority": priority,
               "device": device}
        job_file = Path(tmp) / "job.json"
        job_file.write_text(json.dumps(job))
        env = segment._worker_env()
        if device == "cpu":
            env = {**(os.environ if env is None else env), "CUDA_VISIBLE_DEVICES": ""}
        worker_run.run([str(segment.ml_python()), "-I", str(Path(__file__).resolve()), str(job_file)], env, "layer depth")
        maps = [np.load(Path(tmp) / f"{i:04d}.npy") for i in range(len(images))]
        return [np.clip(m, 0, 1) for m in maps] if clip else maps


def _worker(job_file) -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import hashlib
    from contextlib import nullcontext
    import numpy as np
    import torch
    from PIL import Image, ImageOps
    from broker_runner import gpu
    from host_info import worker_card

    job = json.loads(Path(job_file).read_text())
    device = worker_card(torch, job["device"])
    import lease_ram
    lease_job = {"model": "depth-anything-v2-small", "transient": True, "starts_short": True,
                 "task": "layer_depth:" + hashlib.sha256(json.dumps(job["images"]).encode()).hexdigest()[:16],
                 "resources": {"vram_mib": VRAM_MIB, "source": "layer_depth_budget", "hard_limit": True}}
    if hint := lease_ram.ram_hint(job["images"]):
        lease_job["ram_hint"] = hint
    lease = gpu(lease_job, int(job["priority"]), lambda: None, warm_weights=(job["model"],))
    with lease if device != "cpu" else nullcontext():
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        proc = AutoImageProcessor.from_pretrained(job["model"], local_files_only=True)
        model = AutoModelForDepthEstimation.from_pretrained(job["model"], local_files_only=True,
                                                            use_safetensors=True).to(device).eval()
        for i, path in enumerate(job["images"]):
            with Image.open(path) as im:
                rgb = ImageOps.exif_transpose(im).convert("RGB")
            inputs = proc(images=rgb, return_tensors="pt").to(device)
            with torch.no_grad():
                pred = model(**inputs).predicted_depth
            pred = torch.nn.functional.interpolate(pred[:, None], size=rgb.size[::-1], mode="bicubic",
                                                   align_corners=False)[0, 0].float().cpu().numpy()
            lo, hi = np.percentile(pred, 1), np.percentile(pred, 99)
            norm = ((pred - lo) / max(hi - lo, 1e-6)).astype(np.float32)
            np.save(Path(job["out"]) / f"{i:04d}.npy", norm)
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    sys.exit(_worker(sys.argv[1]))
