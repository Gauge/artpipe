"""Generate in an isolated process, then reuse Artpipe's PCM and loop exporter."""
import json
import os
from pathlib import Path
import subprocess
import sys

import capacity
from paths import runtime_home
import sound
from step_measure import environment
from .plan import frames

WEIGHT_SHARDS = (
    "models/moss/text_encoder/model-00001-of-00002.safetensors",
    "models/moss/text_encoder/model-00002-of-00002.safetensors",
    "models/moss/transformer/diffusion_pytorch_model.safetensors",
)
SAFETENSORS_VAE = "models/moss/vae/diffusion_pytorch_model.safetensors"


def weight_files(home: Path | None = None):
    """Model components in the pinned pipeline's load order."""
    base = runtime_home if home is None else Path(home)
    text_first, text_second, transformer = (base / rel for rel in WEIGHT_SHARDS)
    return text_first, text_second, base / SAFETENSORS_VAE, transformer


def run(step, dest, resolve, render):
    import numpy as np
    length, blend = frames(step)
    extra = min(length, 30 * 48000 - (length + blend)) if blend else 0
    env = dict(os.environ, HF_HUB_OFFLINE="1", TORCHDYNAMO_DISABLE="1",
               MOSS_THREADS=str(capacity.threads(8)), TOKENIZERS_PARALLELISM="false")
    env.setdefault("ARTPIPE_GPU_PRIORITY", "2")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    with (dest / "moss.log").open("w") as log:
        proc = subprocess.run([sys.executable, "-B", "-s", str(Path(__file__).with_name("infer.py")), str(dest)],
                              input=json.dumps(dict(step, frames=length + blend + extra)), text=True,
                              env=environment(env), stdout=log, stderr=subprocess.STDOUT)
    if proc.returncode:
        raise ValueError(f"MOSS worker exited {proc.returncode}, see {dest / 'moss.log'}")
    raw = dest / "wave.f32"
    samples = np.fromfile(raw, dtype="<f4").reshape(-1, 1)
    path = sound._export(samples, dict(step, kind="sfx"), dest, length, blend,
                         metadata={"engine": "moss", "seed": step["seed"]})
    raw.unlink()
    return path
