"""Run the extend bench with the GPU held only for drawing: one broker lease per seed, scoring after its release.

Each round draws the seed that every case not passed yet still lacks, in one `broker_runner.gpu` lease at
priority 1, then scores without it. A lease takes no new batch after `--lease-minutes`; the rest waits for
another ticket. Last, the harness scores the render store with EXTEND_CACHE_ONLY=1, where a missing render is an
error and never a GPU call.

    "$PY" eval/artpipe/blocks/extend/held.py [--engine sdxl] [--out DIR] [--seeds 4] [--lease-minutes 30]
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path[:0] = [str(HERE), str(HERE.parent), str(ROOT / "tools/artpipe")]

import harness  # noqa: E402
import suite  # noqa: E402


def drawn(case, engine, seed):
    return (suite._store(case, engine, seed) / "retouched.png").is_file()


def draw(engine, seed, todo, minutes, vram_mib):
    """Draw `todo` cases, one ticket after another; returns {case id: error}."""
    import broker_runner

    errors, todo = {}, sorted(todo, key=suite.loops)
    while todo:
        job = {"model": engine, "transient": True, "task": f"draw:extend:{engine}:{seed}", "resources": {"vram_mib": vram_mib}}
        with broker_runner.gpu(job, 1, None) as (_lease, _beat, _cancelled, result):
            start, held = time.monotonic(), os.environ.get("ARTPIPE_BROKER_HELD")
            os.environ["ARTPIPE_BROKER_HELD"] = "1"
            try:
                while todo and time.monotonic() - start < minutes * 60:
                    batch, todo = todo[: suite.JOBS_PER_RUN], todo[suite.JOBS_PER_RUN:]
                    failed = suite._render(engine, [(c, seed, suite._store(c, engine, seed)) for c in batch])
                    errors.update({c["id"]: failed[n] for c in batch if (n := suite._store(c, engine, seed).name) in failed})
            finally:
                os.environ["ARTPIPE_BROKER_HELD"] = held or "0"
            result["ok"] = not errors
        print(json.dumps({"seed": seed, "lease_seconds": round(time.monotonic() - start), "left": len(todo)}), flush=True)
    return errors


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--engine", default="sdxl", choices=suite.ENGINES)
    ap.add_argument("--out")
    ap.add_argument("--seeds", type=int, default=len(suite.SEEDS))
    ap.add_argument("--lease-minutes", type=float, default=30.0)
    ap.add_argument("--vram-mib", type=int, default=8192)
    args = ap.parse_args(argv)
    live = [c for c in harness.load_cases(block="extend") if c.get("set") in suite.SETS]
    errors = {}
    for seed in suite.SEEDS[: args.seeds]:
        todo = [c for c in live if not drawn(c, args.engine, seed)]
        if todo:
            errors.update(draw(args.engine, seed, todo, args.lease_minutes, args.vram_mib))
        live = [c for c in live if not (drawn(c, args.engine, seed) and suite.passes(
            suite.score_stored(c, suite._store(c, args.engine, seed))))]
        print(json.dumps({"seed": seed, "drawn": len(todo), "not_passed": [c["id"] for c in live]}), flush=True)
    if errors:
        print(json.dumps({"errors": errors}), flush=True)
    cmd = [sys.executable, str(HERE.parent / "harness.py"), "extend", "--engine", args.engine, "-j", "2"]
    env = {**os.environ, "EXTEND_CACHE_ONLY": "1", "EXTEND_SEEDS": str(args.seeds)}
    return subprocess.run(cmd + (["--out", args.out] if args.out else []), cwd=ROOT, env=env).returncode


if __name__ == "__main__":
    raise SystemExit(main())
