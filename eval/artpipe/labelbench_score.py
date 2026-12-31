"""Round 14: score labellers (people-style flaw lists from different models) against a truth set with the r13 strict matcher.

A labeller file is a JSON list of {"id", "flaws": [{"box", "type", "severity", "evidence"}], "seconds"} (several part files
LABEL.p1.json ... are merged). The labeller's own type maps to a reviewer kind, then the r14 kind-to-truth-type table decides
whether the kinds are compatible; the box must be near the truth region and the evidence must name the flaw (the truth's cue
groups; text flaws need a lettering word).

Reported per labeller: flaws caught (all, major, by type), flawed images with a caught flaw, clean images flagged, unmatched
findings per clean and per flawed image, box IoU of caught flaws (mean and share >= 0.3), reported seconds per image, and,
when --runs gives them, wall seconds and tokens per image. --unmatched OUT writes every finding that matched no truth flaw,
for checking at full resolution (real new flaws go into the truth with a note, see --extra:
{"add": {id: [flaw]}, "ignore": {id: [box]}}; findings in an ignored, ambiguous region count neither way).

Usage: python -I labelbench_score.py --truth SET.json --dir LABELBENCH [--labels a,b] [--runs RUNS.json] [--extra EXTRA.json]
         [--unmatched OUT.json] [--json OUT]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vision_r13 as V  # noqa: E402
import vision_r14_score as S  # noqa: E402

TYPE_KIND = {"text": "lettering", "hands": "hands_fingers", "face": "face", "limbs": "limbs_body", "anatomy": "limbs_body",
             "parts": "merged_or_duplicated_parts", "geometry": "geometry_perspective", "physics": "geometry_perspective",
             "artifact": "artifact", "request": "wrong_element"}


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / u if u > 0 else 0.0


def as_finding(f: dict) -> dict:
    t = str(f.get("type", "")).lower()
    return {"kind": TYPE_KIND.get(t, t), "box": f.get("box"), "evidence": f.get("evidence") or f.get("note") or "", "type": t,
            "severity": f.get("severity")}


def load_label(d: Path, label: str) -> dict:
    files = [d / f"{label}.json"] if (d / f"{label}.json").is_file() else sorted(d.glob(f"{label}.p*.json"))
    out = {}
    for f in files:
        doc = json.loads(f.read_text())
        items = doc.get("items", doc) if isinstance(doc, dict) else doc
        for it in items:
            if isinstance(it, dict) and it.get("id"):      # skip summary rows (total wall time)
                out[it["id"]] = it
    return out


def score(truth: list[dict], lab: dict) -> dict:
    caught = major = n_major = flawed_hit = clean_flag = un_clean = un_flawed = 0
    by_type = defaultdict(lambda: [0, 0]); ious = []; secs = []; unmatched = []; covered = 0
    n_flaws = sum(len(e["flaws"]) for e in truth)
    for e in truth:
        it = lab.get(e["id"])
        if it is None:
            fs = []
        else:
            covered += 1
            fs = [as_finding(f) for f in it.get("flaws", []) if isinstance(f, dict)]
            if it.get("seconds") is not None:
                secs.append(float(it.get("seconds") or 0))
        used = set(); hit_any = False
        for fl in e["flaws"]:
            by_type[fl["type"]][1] += 1
            n_major += fl.get("severity") == "major"
            best = None
            for j, f in enumerate(fs):
                if S.hits(f, fl):
                    v = iou(f["box"], fl["region"])
                    if best is None or v > best[0]:
                        best = (v, j)
            if best:
                caught += 1; hit_any = True; used.add(best[1]); ious.append(best[0])
                by_type[fl["type"]][0] += 1
                major += fl.get("severity") == "major"
        # a finding near any truth flaw is not counted as false even when it lost the one-to-one match
        # and a finding in a region checked as ambiguous (e["ignore"]) counts neither way
        extra = [f for j, f in enumerate(fs) if j not in used and not any(f.get("box") and V.near(f["box"], fl["region"]) for fl in e["flaws"])
                 and not any(f.get("box") and V.near(f["box"], b, 0.0) for b in e.get("ignore", []))]
        if e["role"] == "clean":
            un_clean += len(extra); clean_flag += bool(extra)
        else:
            un_flawed += len(extra); flawed_hit += hit_any
        unmatched += [{"id": e["id"], **f} for f in extra]
    n_clean = sum(e["role"] == "clean" for e in truth); n_flawed = len(truth) - n_clean
    return {"images_labelled": covered, "caught": caught, "flaws": n_flaws, "catch": round(caught / max(1, n_flaws), 3),
            "catch_ci": S.wilson(caught, n_flaws), "major": f"{major}/{n_major}", "flawed_images_caught": f"{flawed_hit}/{n_flawed}",
            "clean_flagged": f"{clean_flag}/{n_clean}", "false_per_clean": round(un_clean / max(1, n_clean), 2),
            "unmatched_per_flawed": round(un_flawed / max(1, n_flawed), 2),
            "by_type": {k: f"{v[0]}/{v[1]}" for k, v in sorted(by_type.items())},
            "box_iou_mean": round(sum(ious) / len(ious), 3) if ious else None,
            "box_iou_ge_0.3": round(sum(v >= 0.3 for v in ious) / len(ious), 3) if ious else None,
            "reported_secs_per_image": round(sum(secs) / len(secs), 1) if secs else None, "unmatched": unmatched}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--truth", required=True); ap.add_argument("--dir", required=True); ap.add_argument("--labels")
    ap.add_argument("--runs"); ap.add_argument("--extra"); ap.add_argument("--unmatched"); ap.add_argument("--json")
    a = ap.parse_args(argv)
    truth = V.load_set(a.truth) if hasattr(V, "load_set") else json.loads(Path(a.truth).read_text())
    if a.extra:      # new real flaws found by a labeller and confirmed at full resolution
        ex = json.loads(Path(a.extra).read_text())
        for e in truth:
            for fl in ex.get("add", {}).get(e["id"], []):
                e["flaws"].append(fl)
                e["role"] = "flawed"
            e["ignore"] = ex.get("ignore", {}).get(e["id"], [])
    d = Path(a.dir)
    labels = a.labels.split(",") if a.labels else sorted({re.sub(r"(\.p\d+)?\.json$", "", p.name) for p in d.glob("*.json") if p.name != "images.json"})
    runs = json.loads(Path(a.runs).read_text()) if a.runs else {}
    res, um = {}, {}
    for lb in labels:
        lab = load_label(d, lb)
        if not lab:
            continue
        r = score(truth, lab)
        um[lb] = r.pop("unmatched")
        if lb in runs:
            n = max(1, r["images_labelled"])
            r["wall_secs_per_image"] = round(runs[lb].get("wall_secs", 0) / n, 1)
            if runs[lb].get("tokens"):
                r["tokens_per_image"] = round(runs[lb]["tokens"] / n)
        res[lb] = r
        print(lb, json.dumps(r))
    if a.unmatched:
        Path(a.unmatched).write_text(json.dumps(um, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
