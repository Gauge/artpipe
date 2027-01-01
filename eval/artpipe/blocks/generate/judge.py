"""Second reading: the existing `./art inspect` basics check on finished bench rows, compared with the bench's own verdict.

    python judge.py RESULTS_DIR [RESULTS_DIR...] [--engines klein,sdxl] [--max 80]

`basics` (sharp, unclipped, no colour cast, cleanly backgrounded, inside the frame) is an existing measured tool with a reliability
record in `./art describe inspect`; it reads no brief, so it can only agree or disagree on the shared ground (blur, framing, a flat
backdrop). The table says how often the two agree on first-seed rows, and which way they differ. `aligned_review` is not run: it
reads an edit of a source image, and a text brief has no source (`aligned_review.review` answers `applies: false` for a pair that is not
an edit); the report states that rather than feeding it unrelated pairs. The vision-model reviewers need an endpoint the setup has not
configured (`./art config`: `vision` and `judge` unset), so no model verdict is read here.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3] / "tools/artpipe"))
if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--engines", default="")
    ap.add_argument("--max", type=int, default=80)
    a = ap.parse_args(argv)
    want = {e for e in a.engines.split(",") if e}
    rows = []
    for d in a.dirs:
        for line in (Path(d) / "results.jsonl").read_text().splitlines():
            r = json.loads(line)
            if r.get("expect") == "pass" and r.get("output") and not r.get("retry") and not r.get("role") and (not want or r["engine"] in want):
                rows.append(r)
    rows.sort(key=lambda r: r["uid"])
    step = max(1, len(rows) // a.max)
    rows = rows[::step][:a.max]
    import inspect_checks
    res = inspect_checks.inspect_images([r["output"] for r in rows], checks=["basics"])
    by_image = {Path(x["image"]).as_posix(): x for x in res.get("images", res.get("results", []))} if isinstance(res, dict) else {}
    table, detail = Counter(), []
    for r in rows:
        x = by_image.get(Path(r["output"]).as_posix())
        if x is None:
            table["not read"] += 1
            continue
        ours = bool(r["pass"])
        theirs = bool(x.get("pass"))
        table[f"bench {'pass' if ours else 'fail'} / basics {'pass' if theirs else 'fail'}"] += 1
        if ours != theirs:
            detail.append({"uid": r["uid"], "bench_failed": [c["name"] for c in r["checks"] if not c["pass"]],
                           "basics_fails": x.get("fails", [])})
    n = sum(v for k, v in table.items() if k != "not read")
    agree = sum(v for k, v in table.items() if k.split(" / ")[0].split()[-1] == k.split(" / ")[-1].split()[-1]) if n else 0
    print(json.dumps({"rows": len(rows), "agreement": round(agree / n, 3) if n else None, "table": dict(table), "disagreements": detail[:30]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
