"""Round 10: fail rates of every reference-free check on unusual-prompt images versus ordinary-prompt control images.
Norm-style checks (quality score, limb ratios) fail when they fall outside the CONTROL group's 5%/95% range, so the control fails 5% by
construction and the unusual group's excess is the norm effect. Fixed rules: tagger error tag > 0.5, Florence hand count >= 3, aligned review margin > 0
on any harmless variant, VLM flaw answer true, Swift defect flag true.
Usage: python -I unusual_report_r10.py --home HOME --dir DIR [--vlm NAME=FILE ...] [--swift FILE]
"""
import argparse, json, math
from pathlib import Path
import numpy as np


def rate(v):
    v = [x for x in v if x is not None]; return (sum(bool(x) for x in v) / len(v), len(v)) if v else (float("nan"), 0)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--home", required=True); ap.add_argument("--dir", required=True); ap.add_argument("--vlm", action="append", default=[]); ap.add_argument("--swift"); a = ap.parse_args()
    d = Path(a.dir); rows = [json.loads(l) for f in sorted(d.glob("measure_*.jsonl")) for l in f.read_text().splitlines()]; cur = {m["id"] for m in json.load(open(Path(a.home) / "data/artpipe/civitai/unusual/manifest.json"))}; ok = [r for r in rows if "error" not in r and r["id"] in cur]   # only images in the current (reaction-weighted) selection
    U = [r for r in ok if r["group"] == "unusual"]; C = [r for r in ok if r["group"] == "control"]
    print(f"images measured: unusual {len(U)}, control {len(C)} (errors {len(rows) - len(ok)})")
    out = []
    def add(name, cls, fu, fc, n=None):
        out.append((name, cls, fu, fc))
    for q in ("q_sharp", "q_clean", "q_anatomy"):
        th = np.percentile([r[q] for r in C], 5); add(f"quality {q[2:]} (below control 5%)", "universal technical (sharp/clean) / norm (anatomy)", rate([r[q] < th for r in U]), rate([r[q] < th for r in C]))
    rk = sorted({k for r in ok for k in r if k.startswith("r_")})
    for k in rk:
        c = [r[k] for r in C if k in r]; 
        if len(c) < 10:
            continue
        med = np.median(c); dev = lambda r: abs(math.log(r[k] / med)); th = np.percentile([dev(r) for r in C if k in r], 95)
        add(f"limb ratio {k[2:]} (outside control 95%)", "norm (anatomy / proportion)", rate([dev(r) > th for r in U if k in r]), rate([dev(r) > th for r in C if k in r]))
    add("tagger error tags > 0.5", "norm (anatomy) / technical", rate([r["tag_err_max"] > 0.5 for r in U]), rate([r["tag_err_max"] > 0.5 for r in C]))
    add("Florence hands >= 3", "norm (anatomy)", rate([r["flo_hand_n"] >= 3 for r in U]), rate([r["flo_hand_n"] >= 3 for r in C]))
    add("aligned review on harmless variants", "universal technical (edit check)", rate([any(v > 0 for v in r["aligned_margin"].values()) for r in U]), rate([any(v > 0 for v in r["aligned_margin"].values()) for r in C]))
    add("people detected (DWPose)", "applicability only", rate([r["people"] > 0 for r in U]), rate([r["people"] > 0 for r in C]))
    for spec in a.vlm:
        name, f = spec.split("=", 1); A = {}
        for l in open(f):
            r = json.loads(l); A[r["id"]] = r["answers"]
        for q in ("hands", "head", "body"):
            for suf, cls in (("", "norm (anatomy), no brief"), ("_brief", "brief-dependent")):
                add(f"{name} crop {q}{suf}", cls, rate([A[r["id"]].get(q + suf) for r in U if r["id"] in A]), rate([A[r["id"]].get(q + suf) for r in C if r["id"] in A]))
    if a.swift:
        S = {}
        for l in open(a.swift):
            r = json.loads(l); S[r["id"]] = r["flag"]
        mu = {r["id"]: r for r in ok}; allu = [i for i, v in S.items() if i.startswith("unusual")]; allc = [i for i, v in S.items() if i.startswith("control")]
        add("Swift whole image + brief", "brief-dependent / taste", rate([S[i] for i in allu]), rate([S[i] for i in allc]))
    print(f"{'check':46s} {'class':44s} {'unusual fail':>14s} {'control fail':>14s}")
    for name, cls, fu, fc in out:
        print(f"{name:46s} {cls:44s} {fu[0]:7.3f} (n {fu[1]:3d}) {fc[0]:7.3f} (n {fc[1]:3d})")


if __name__ == "__main__":
    main()
