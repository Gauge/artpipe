"""Round 6: what the automatic tuner gates say about the reviewer bench pairs (CPU).
Per pair: render health ok, DINOv3 cosine (limit 0.42), Oklab distance (limit 0.34). `auto_pass` = all gates pass.
Usage: python -I eval/artpipe/reviewer_auto_r6.py --home HOME --out FILE   (ComfyUI venv python)"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe")); sys.path.insert(0, str(ROOT / "eval/artpipe"))
import tune_metrics  # noqa: E402
import reviewer_bench_r6 as B  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--home", required=True); ap.add_argument("--out", required=True); ap.add_argument("--chars", type=int, default=10); a = ap.parse_args()
    home = Path(a.home); V, cases = B.pick_cases(home, a.chars)
    rows = []
    for c in cases:
        o = V / c["clean_image"]
        fo = tune_metrics.extract_dinov3_features([o], home=home, device_pref="cpu")[0]
        for b in c["known_bad"]:
            if not b.get("applicable", True):
                continue
            p = V / b["image"]
            fb = tune_metrics.extract_dinov3_features([p], home=home, device_pref="cpu")[0]
            h = tune_metrics.measure_render_health(p)
            cos = tune_metrics.dinov3_cosine(fo, fb); ok = tune_metrics.ms_oklab_distance(p, o)
            rows.append({"id": f"{c['id']}:{b['id']}", "gate": b["gate"], "severity": b["severity"], "health_ok": bool(h["ok"]), "cosine": cos, "oklab": ok,
                         "auto_pass": bool(h["ok"] and cos >= 0.42 and ok <= 0.34)})
    Path(a.out).write_text(json.dumps(rows, indent=1))
    print(len(rows), "pairs; auto gates pass:", sum(r["auto_pass"] for r in rows))
    by = {}
    for r in rows:
        by.setdefault(r["gate"], []).append(r["auto_pass"])
    print({k: f"{sum(v)}/{len(v)}" for k, v in by.items()})


if __name__ == "__main__":
    main()
