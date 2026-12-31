"""Round 12: score the no-reference evaluation (see reviewer_noref_r12.py) against the labelled sets.

Truth: new set  = truth_new.jsonl (labelled by looking at each render alone, with its brief for the adherence dimension);
       broad set = the defects of the unaligned broad set that are visible without the reference (noref_labels.json), every pass-labelled render as clean;
       defects that need the reference are left out of this bench (neither flaw nor clean).
A finding matches a true flaw when it has the same dimension and, if both have a box, the boxes overlap (IoU >= 0.1 or one centre inside the other).
Configs combine: judges (union, agreement), variant (neutral | tiles), consistency re-asks (mirror, shuf), specialists (hand keypoints, OCR), confidence rule.
Scores come from the findings by a fixed rule: penalty per finding = {1: 3, 2: 10, 3: 25} x (1.0 if high confidence else 0.4); dimension score = 100 - sum of its
penalties (floor 0); overall = 100 - sum of all penalties (floor 0). Confidence is high when the judge's own confidence >= 0.6 and, with several judges, the other judge
has a matching finding, and, with consistency re-asks, the finding survives (rule: at least one re-ask by default, `--survive 2` both).
Usage: python -I reviewer_noref_eval_r12.py --dir NOREF_DIR --judge NAME=SUBDIR ... [--set new|broad|both] [--configs ...] [--by style,group]
"""
from __future__ import annotations

import argparse, json, re, sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import reviewer_set_r12 as S  # noqa: E402

SEV = {1: 3, 2: 10, 3: 25}
BROAD_KIND = {"pixel_art_pixel_knight__v5": "hands_fingers", "painterly_old_traveller__v5": "limbs_body", "toon_3d_stone_golem__v4": "limbs_body", "ink_comic_forest_dragon__v4": "artifact",
              "low_poly_robot_dog__v1": "merged_or_duplicated_parts", "flat_vector_armchair__v0": "merged_or_duplicated_parts", "flat_vector_armchair__v5": "hands_fingers",
              "toon_3d_rocket_ship__v5": "artifact", "watercolour_sail_boat__v2": "merged_or_duplicated_parts", "low_poly_market_stall__v1": "merged_or_duplicated_parts",
              "flat_vector_cabin_bedroom__v4": "geometry_perspective", "flat_vector_tea_set__v3": "artifact", "flat_vector_poster__v2": "lettering"}
DIM = {"hands_fingers": "anatomy", "limbs_body": "anatomy", "face": "anatomy", "artifact": "rendering", "geometry_perspective": "rendering", "texture_pattern": "rendering",
       "merged_or_duplicated_parts": "rendering", "lettering": "text", "missing_element": "adherence", "wrong_element": "adherence"}
GROUP = {sid: g for g, sid, *_ in S.SUBJECTS}; GROUP.update({sid: g for g, sid, _ in S.T2I})


NR_DIM = {"hands": "anatomy", "anatomy": "anatomy", "proportions": "anatomy", "text": "text"}      # every other label kind is a rendering flaw


def load_nr_truth(d, sev, adh):
    """independent no-reference labels (noref_eval/labels.jsonl): findings with boxes (0-1) and major/minor severity; adherence wrong/missing = adherence flaw."""
    out = {}
    for l in (d.parent / "noref_eval/labels.jsonl").read_text().splitlines():
        if not l.strip():
            continue
        r = json.loads(l); fl = []
        for f in r["findings"]:
            fl.append({"kind": f["kind"], "dim": NR_DIM.get(f["kind"], "rendering"), "box": [v * 1000 for v in f["box"]] if f.get("box") else None, "sev": f["severity"]})
        if adh:
            for a in r["adherence"]:
                if a["status"] in ("wrong", "missing"):
                    fl.append({"kind": "adherence", "dim": "adherence", "box": None, "sev": "major"})
        if sev == "major":
            if fl and not any(f["sev"] == "major" for f in fl):
                continue                      # only minor flaws: neither flawed nor clean for the major-only view
            fl = [f for f in fl if f["sev"] == "major"]
        out[r["id"]] = fl
    return out


def load_truth(d, which, broad_truth="mine", sev="all", adh=True):
    items = {i["id"]: i for i in json.loads((d / "items.json").read_text())}
    truth = {}
    if which in ("new", "both") and (d / "truth_new.jsonl").is_file():
        for l in (d / "truth_new.jsonl").read_text().splitlines():
            if l.strip():
                r = json.loads(l); truth[r["id"]] = r["flaws"]          # last row wins
    if which in ("broad", "both") and broad_truth == "nr":
        nr = load_nr_truth(d, sev, adh)
        for i, it in items.items():
            if it["set"] == "broad" and i in nr:
                truth[i] = nr[i]
    elif which in ("broad", "both"):
        nl = json.loads((d.parent / "set/noref_labels.json").read_text())
        lab = {}
        for l in (d.parent / "set/labels_claude_r12.jsonl").read_text().splitlines():
            if l.strip():
                r = json.loads(l); lab[r["id"]] = r
        for i, it in items.items():
            if it["set"] != "broad" or i not in lab:
                continue
            if lab[i]["verdict"] == "pass":
                truth[i] = []
            elif nl.get(i, {}).get("visible_alone"):
                k = BROAD_KIND[i]; truth[i] = [{"kind": k, "dim": DIM[k], "box": nl[i]["box"], "note": nl[i]["note"]}]
    return items, {i: f for i, f in truth.items() if i in items}


def iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0); u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def cen_in(a, b):
    cx, cy = (a[0] + a[2]) / 2, (a[1] + a[3]) / 2
    return b[0] <= cx <= b[2] and b[1] <= cy <= b[3]


def loc_ok(a, b):
    return iou(a, b) >= 0.1 or cen_in(a, b) or cen_in(b, a)


def same(f, g):
    """two findings are about the same thing: same dimension and overlapping boxes (a missing box matches by dimension)."""
    if f["dim"] != g["dim"]:
        return False
    return f.get("box") is None or g.get("box") is None or loc_ok(f["box"], g["box"])


def read_variant(path):
    out = defaultdict(list)
    if path.is_file():
        for l in path.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                if not r.get("error"):
                    out[r["id"]] = r.get("findings", []) if "findings" in r else r.get("flaws", [])
    return out


def specialists(prep, it, cut):
    """hand keypoint plausibility and OCR findings for one image (fixed rules, thresholds set from the unlabelled feature distribution)."""
    fs = []
    for h in (prep or {}).get("hands", []):
        if h["conf"] < cut["hand_conf"] or not h["monotone"] or min(h["fingers"]) < cut["finger_lo"] or max(h["fingers"]) > cut["finger_hi"]:
            fs.append({"kind": "hands_fingers", "dim": "anatomy", "box": h["box"], "severity": 2, "confidence": 0.5, "evidence": "hand keypoints implausible", "checker": "hand_keypoints"})
    words = None
    for o in (prep or {}).get("ocr", []):
        t = re.sub(r"[^A-Za-z ]", " ", o["text"]).lower().split()
        bad = [w for w in t if len(w) >= 4 and w not in cut["words"]]
        if bad:
            fs.append({"kind": "lettering", "dim": "text", "box": o["box"], "severity": 1, "confidence": 0.4, "evidence": "OCR words not in the dictionary: " + ",".join(bad[:3]), "checker": "ocr"})
    exp = re.findall(r'"([^"]+)"', it["brief"])
    if exp and (prep or {}).get("ocr") is not None:
        got = " ".join(o["text"] for o in prep["ocr"]).lower(); got = re.sub(r"[^a-z0-9 ]", "", got)
        miss = [e for e in exp if re.sub(r"[^a-z0-9 ]", "", e.lower()) not in got]
        if miss:
            fs.append({"kind": "lettering", "dim": "text", "box": None, "severity": 2, "confidence": 0.5, "evidence": "OCR does not read: " + ", ".join(miss), "checker": "ocr"})
    return fs


def build(cfg, its, runs, preps, cut, survive):
    """findings per image for one config: list of dicts with kind, dim, box, severity, conf_high (bool), checkers."""
    res = {}
    base = cfg["variant"]
    for i, it in its.items():
        per = {}
        for j in cfg["judges"]:
            if i not in runs[j][base]:
                per = None; break
            per[j] = runs[j][base][i]
        if per is None:
            continue
        out = []
        for j, fs in per.items():
            for f in fs:
                g = dict(f); g["checkers"] = [j]; g["high"] = f.get("confidence", 0.5) >= 0.6
                if cfg.get("consistency"):
                    n = 0
                    for v in cfg["consistency"]:
                        other = runs[j][v].get(i)
                        n += any(same(f, h) for h in other) if other is not None else 0
                    g["high"] = g["high"] and n >= survive
                out.append(g)
        if len(cfg["judges"]) > 1:
            merged = []
            for g in out:
                m = next((x for x in merged if same(x, g) and g["checkers"][0] not in x["checkers"]), None)
                if m:
                    m["checkers"] = m["checkers"] + g["checkers"]; m["high"] = m["high"] and g["high"]; m["agree"] = True
                else:
                    g["agree"] = False; merged.append(g)
            for m in merged:
                if not m["agree"]:
                    m["high"] = False
            out = merged
        if cfg.get("specialists"):
            for f in specialists(preps.get(i), it, cut):
                g = dict(f); g["checkers"] = [f["checker"]]; g["high"] = any(same(f, h) for h in out if h["high"] and len(h["checkers"]) and h["checkers"][0] != f["checker"]); out.append(g)
        res[i] = out
    return res


def score_of(fs):
    pen = defaultdict(float)
    for f in fs:
        pen[f["dim"]] += SEV.get(int(f.get("severity", 1)), 3) * (1.0 if f["high"] else 0.4)
    dims = {d: max(0.0, 100 - pen[d]) for d in ("anatomy", "rendering", "text", "adherence")}
    return max(0.0, 100 - sum(pen.values())), dims


def auc(pos, neg):
    """P(score of a flawed image < score of a clean image); ties 0.5."""
    if not pos or not neg:
        return None
    w = sum((p < n) + 0.5 * (p == n) for p in pos for n in neg)
    return w / (len(pos) * len(neg))


def evaluate(found, truth, its, only_high):
    rows = []
    for i, fs in found.items():
        if i not in truth:
            continue
        fl = [f for f in fs if f["high"] or not only_high]; T = truth[i]
        matched_true = [any(same(f, t) for f in fl) for t in T]
        unmatched = [f for f in fl if not any(same(f, t) for t in T)]
        locs = []
        for t in T:
            if t.get("box"):
                c = [f for f in fl if f["dim"] == t["dim"] and f.get("box")]
                if c:
                    locs.append(any(loc_ok(f["box"], t["box"]) for f in c))
        sc, dims = score_of(fl)
        rows.append({"id": i, "style": its[i]["style"], "group": GROUP.get(its[i]["subject"], "?"), "flawed": bool(T), "n_true": len(T), "hit": sum(matched_true), "flag": bool(fl),
                     "n_find": len(fl), "false": len(unmatched), "locs": locs, "score": sc, "dims": dims, "true_dims": sorted({t["dim"] for t in T})})
    return rows


def summarise(rows):
    fl = [r for r in rows if r["flawed"]]; cl = [r for r in rows if not r["flawed"]]
    nt = sum(r["n_true"] for r in fl); hit = sum(r["hit"] for r in fl); locs = [x for r in fl for x in r["locs"]]
    a = auc([r["score"] for r in fl], [r["score"] for r in cl])
    out = {"images": len(rows), "flawed": len(fl), "clean": len(cl), "recall_img": (sum(r["flag"] for r in fl) / len(fl)) if fl else None, "recall_flaw": (hit / nt) if nt else None,
           "false_per_clean": (sum(r["n_find"] for r in cl) / len(cl)) if cl else None, "clean_flagged": (sum(r["flag"] for r in cl) / len(cl)) if cl else None,
           "false_per_flawed": (sum(r["false"] for r in fl) / len(fl)) if fl else None, "loc_acc": (sum(locs) / len(locs)) if locs else None, "loc_n": len(locs), "auc": a,
           "mean_score_flawed": (sum(r["score"] for r in fl) / len(fl)) if fl else None, "mean_score_clean": (sum(r["score"] for r in cl) / len(cl)) if cl else None}
    dsc = {}
    for d in ("anatomy", "rendering", "text", "adherence"):
        pos = [r["dims"][d] for r in rows if d in r["true_dims"]]; neg = [r["dims"][d] for r in rows if d not in r["true_dims"]]
        dsc[d] = auc(pos, neg), len(pos)
    out["dim_auc"] = dsc
    return out


def fmt(x, p=2):
    return "  -  " if x is None else (f"{x:.{p}f}" if isinstance(x, float) else str(x))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", required=True); ap.add_argument("--judge", action="append", required=True, help="NAME=SUBDIR (relative to --dir), one per judge")
    ap.add_argument("--set", default="both"); ap.add_argument("--survive", type=int, default=1); ap.add_argument("--by", default="style,group"); ap.add_argument("--json")
    ap.add_argument("--configs", default="all"); ap.add_argument("--broad-truth", default="mine", choices=["mine", "nr"]); ap.add_argument("--sev", default="all", choices=["all", "major"]); ap.add_argument("--no-adh", action="store_true"); a = ap.parse_args()
    d = Path(a.dir); its, truth = load_truth(d, a.set, a.broad_truth, a.sev, not a.no_adh)
    runs = {}; preps = {}
    for jd in a.judge:
        n, sub = jd.split("=", 1); runs[n] = {v: read_variant(d / sub / f"{v}.jsonl") for v in ("plain", "neutral", "tiles", "mirror", "shuf")}
    for sub in ("new", "broad"):
        p = d / sub / "prep.json"
        if p.is_file():
            preps.update(json.loads(p.read_text()))
    words = {w.strip().lower() for w in open("/usr/share/dict/words")} if Path("/usr/share/dict/words").is_file() else set()
    hs = [h for p in preps.values() for h in p.get("hands", [])]
    q = lambda xs, f: sorted(xs)[int(f * (len(xs) - 1))] if xs else 0
    cut = {"hand_conf": q([h["conf"] for h in hs], 0.08), "finger_lo": q([min(h["fingers"]) for h in hs], 0.04), "finger_hi": q([max(h["fingers"]) for h in hs], 0.96), "words": words}
    names = list(runs); J1 = [names[0]]
    cfgs = {}
    for n in names:
        cfgs[f"{n}:neutral"] = {"judges": [n], "variant": "neutral"}
        cfgs[f"{n}:tiles"] = {"judges": [n], "variant": "tiles"}
    cfgs[f"{J1[0]}:tiles+consistency"] = {"judges": J1, "variant": "tiles", "consistency": ["mirror", "shuf"]}
    cfgs["specialists only"] = {"judges": [], "variant": "tiles", "specialists": True}
    if len(names) > 1:
        cfgs["2 judges:tiles"] = {"judges": names[:2], "variant": "tiles"}
        cfgs["2 judges:tiles+consistency"] = {"judges": names[:2], "variant": "tiles", "consistency": ["mirror", "shuf"]}
    last = [k for k in cfgs if k.endswith("consistency")][-1]
    cfgs["best: " + last + "+specialists"] = dict(cfgs[last], specialists=True)
    report = {}
    print(f"truth: {len(truth)} images, {sum(bool(v) for v in truth.values())} flawed, {sum(len(v) for v in truth.values())} true flaws; hand cut {cut['hand_conf']:.2f} fingers [{cut['finger_lo']:.2f},{cut['finger_hi']:.2f}]")
    # plain baseline (the judge's own flaws list and its own 0-10 score)
    for n in names:
        pl = {}
        for l in (d / dict(j.split("=", 1) for j in a.judge)[n] / "plain.jsonl").read_text().splitlines() if (d / dict(j.split("=", 1) for j in a.judge)[n] / "plain.jsonl").is_file() else []:
            r = json.loads(l)
            if not r.get("error"):
                pl[r["id"]] = r
        fl = [i for i in pl if i in truth and truth[i]]; cl = [i for i in pl if i in truth and not truth[i]]
        if pl:
            flag = lambda i: bool(pl[i].get("flaws"))
            sc = lambda i: float(pl[i].get("score") or 0)
            print(f"[plain baseline {n}] images {len(fl) + len(cl)} flawed {len(fl)} clean {len(cl)}: flagged flawed {sum(map(flag, fl))}/{len(fl)}  flagged clean {sum(map(flag, cl))}/{len(cl)}  AUC of own score {fmt(auc([sc(i) for i in fl], [sc(i) for i in cl]))}")
    for name, cfg in cfgs.items():
        if a.configs != "all" and a.configs not in name:
            continue
        found = build(cfg, its, runs, preps, cut, a.survive) if cfg["judges"] else {i: specialists(preps.get(i), its[i], cut) for i in its if i in truth}
        if not cfg["judges"]:
            for i, fs in found.items():
                for f in fs:
                    f["high"] = True; f["checkers"] = [f["checker"]]
        for only_high in (False, True):
            rows = evaluate(found, truth, its, only_high); s = summarise(rows)
            tag = f"{name} [{'high only' if only_high else 'all findings'}]"
            print(f"\n== {tag}: images {s['images']} (flawed {s['flawed']}, clean {s['clean']})  flaw recall {fmt(s['recall_flaw'])}  image recall {fmt(s['recall_img'])}  clean flagged {fmt(s['clean_flagged'])}  "
                  f"false/clean {fmt(s['false_per_clean'])}  false/flawed {fmt(s['false_per_flawed'])}  loc acc {fmt(s['loc_acc'])} (n={s['loc_n']})  AUC {fmt(s['auc'])}  score flawed/clean {fmt(s['mean_score_flawed'], 1)}/{fmt(s['mean_score_clean'], 1)}")
            print("   dimension AUC (n flawed): " + "  ".join(f"{k} {fmt(v[0])} ({v[1]})" for k, v in s["dim_auc"].items()))
            report[tag] = {"summary": s}
            for key in a.by.split(","):
                groups = defaultdict(list)
                for r in rows:
                    groups[r[key]].append(r)
                line = []
                for g, rs in sorted(groups.items()):
                    t = summarise(rs); line.append(f"{g}: {t['flawed']}fl/{t['clean']}cl rec {fmt(t['recall_img'])} fp/cl {fmt(t['false_per_clean'])}")
                print(f"   by {key}: " + "; ".join(line))
    if a.json:
        Path(a.json).write_text(json.dumps(report, indent=1, default=str))


if __name__ == "__main__":
    main()
