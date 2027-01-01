"""Isolate voice dependencies from the runner."""
import json
import os
from pathlib import Path
import subprocess
import sys

import capacity
from paths import contained, package_path, runtime_home
from step_cache import sha
from startup_env import REPORTING_OFF
from step_measure import environment
from wavcheck import read_wav16


def run(step, dest, resolve, render):
    anchor = resolve(step["anchor"])
    read_wav16(anchor)
    home = contained(runtime_home, "data/artpipe/qwen")
    home.mkdir(parents=True, exist_ok=True)
    tools = Path(__file__).resolve().parents[2]
    packages = [tools, package_path(runtime_home, "voice"), package_path(runtime_home, "audioqa")]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, packages)),
               ARTPIPE_HOME=str(runtime_home), HOME=str(home), NUMBA_CACHE_DIR=str(home / "numba"),
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", **REPORTING_OFF,
               TOKENIZERS_PARALLELISM="false", CUDA_CACHE_PATH=str(home / "cuda"),
               OMP_NUM_THREADS=str(capacity.threads(8)))
    if step["device"] == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    log = dest / "cast.log"
    job = dict(step, path=str(anchor), digest=sha(anchor))
    with log.open("w") as stream:
        process = subprocess.run([sys.executable, "-B", "-m", "capabilities.cast.worker", str(dest)],
                                 env=environment(env), input=json.dumps(job), text=True, stdout=stream, stderr=subprocess.STDOUT)
    if process.returncode:
        raise RuntimeError(f"See {log}: " + log.read_text(errors="replace")[-650:])
    return dest / "cast.json"


def measure(step, path):
    lines = json.loads(path.read_text(encoding="utf-8"))["lines"]
    return {"similarity": min(row["similarity"] for row in lines),
            "phone_error": max(row["phone_error"] for row in lines)}
