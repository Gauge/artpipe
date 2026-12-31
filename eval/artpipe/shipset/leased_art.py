#!/usr/bin/env python3
"""Run an Artpipe benchmark job with per-step GPU tickets.

    leased_art.py run JOB.json [--priority 1]        # drop-in for `art run` (usable as ARTPIPE_BIN)
    leased_art.py split JOB.json OUTDIR [--max 60]   # one job per model group, at most --max steps each
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MAX_STEPS = 60


def _group(step):
    return f"{step.get('engine') or 'default'}:{step.get('model') or ''}".rstrip(":")


def split(job, outdir, max_steps=MAX_STEPS):
    doc = json.loads(Path(job).read_text())
    groups = {}
    for s in doc["steps"]:
        groups.setdefault(_group(s), []).append(s)
    out = []
    Path(outdir).mkdir(parents=True, exist_ok=True)
    for g, steps in groups.items():
        for k in range(0, len(steps), max_steps):
            p = Path(outdir) / f"{Path(job).stem}__{g.replace(':', '_')}_{k // max_steps}.json"
            p.write_text(json.dumps({"steps": steps[k:k + max_steps]}, indent=1) + "\n")
            out.append(str(p))
    return out


def run(job, priority=1):
    launcher = os.environ.get("ARTPIPE_LAUNCHER") or str(ROOT / "art")
    return subprocess.run([launcher, "run", str(job), "--priority", str(priority)]).returncode


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["run"]:
        pr = int(a[a.index("--priority") + 1]) if "--priority" in a else 1
        sys.exit(run(a[1], pr))
    if a[:1] == ["split"]:
        mx = int(a[a.index("--max") + 1]) if "--max" in a else MAX_STEPS
        print(json.dumps(split(a[1], a[2], mx)))
        sys.exit(0)
    sys.exit(__doc__)
