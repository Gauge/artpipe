"""Prove a repaint change leaves existing steps alone: re-render a few bench cases and compare the bytes with
the stored renders of the same render key.

    "$PY" eval/artpipe/blocks/repaint/fresh_sample.py OUT.json [--engine sdxl] [--per-regime 1]

A missing stored render means the render key changed; it is reported as `no_stored_render`, not rendered twice.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parents[3] / "tools/artpipe")]


def main():
    import numpy as np
    from PIL import Image
    import harness
    import suite

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--engine", default="sdxl")
    ap.add_argument("--per-regime", type=int, default=1)
    args = ap.parse_args()
    cases = [c for c in harness.load_cases(sets={"repaint_cases"}) if suite._case_supported(args.engine, c["props"]["mode"])]
    picked, regimes = [], sorted({c["props"]["regime"] for c in cases})
    for i, regime in enumerate(regimes):                        # a different style for each regime
        pool = [c for c in cases if c["props"]["regime"] == regime]
        picked += [pool[(i * 3 + k * 5) % len(pool)] for k in range(args.per_regime)]
    seed, rows, wave = suite.SEEDS[0], [], []
    tmp = Path(tempfile.mkdtemp(prefix="fresh-sample-", dir=args.out.resolve().parent))
    try:
        for c in picked:
            stored = suite.render_root() / args.engine / suite._render_key(args.engine, c, seed)
            if not (stored / "retouched.png").is_file():
                rows.append({"case": c["id"], "no_stored_render": True, "identical": False})
                continue
            fresh = tmp / c["id"].replace("/", "_")
            wave.append(({"uid": c["id"], "case": c["id"], "seed": seed, "params": {}}, c, fresh, stored))
        errors = suite._render_wave(args.engine, [w[:3] for w in wave], lambda d: print(json.dumps(d), flush=True)) if wave else {}
        for item, c, fresh, stored in wave:
            if item["uid"] in errors:
                rows.append({"case": c["id"], "error": errors[item["uid"]], "identical": False})
                continue
            a, b = (np.asarray(Image.open(p / "retouched.png").convert("RGBA")).astype(int) for p in (fresh, stored))
            same = a.shape == b.shape and not (a != b).any()
            rows.append({"case": c["id"], "identical": bool(same), "render_key": stored.name,
                         "max": int(np.abs(a - b).max()) if a.shape == b.shape else None,
                         "mean": round(float(np.abs(a - b).mean()), 4) if a.shape == b.shape else None})
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    doc = {"n": len(rows), "identical": sum(r["identical"] for r in rows), "rows": rows}
    args.out.write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps({k: doc[k] for k in ("n", "identical")}))
    return 0 if doc["identical"] == doc["n"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
