"""Round 13: score vision-model runs.

  r12   a run on the round-12 broad renders against the independent no-reference labels (noref_eval/labels.jsonl):
        flaw recall (all and major), image recall, clean images flagged, false findings per clean image, seconds per image.
        Matching follows the round-12 scorer: same dimension and boxes near (IoU >= 0.05 or a centre inside the other).
  set   runs on the r13 real-flaw set and its variants: per flaw and variant, found or not (vision_r13.finding_hits).

Usage:
  python -I vision_r13_score.py r12 --labels LABELS.jsonl --run NAME=RUN.jsonl [--run ...] [--scale1000 NAME]
  python -I vision_r13_score.py set --set set.json --run NAME=RUN.jsonl [--run ...] [--out summary.json]
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vision_r13 as V  # noqa: E402

NR_DIM = {"hands": "anatomy", "anatomy": "anatomy", "proportions": "anatomy", "text": "text"}   # other label kinds: rendering
KIND_DIM = {"hands_fingers": "anatomy", "limbs_body": "anatomy", "face": "anatomy", "artifact": "rendering", "geometry_perspective": "rendering",
            "texture_pattern": "rendering", "merged_or_duplicated_parts": "rendering", "lettering": "text", "missing_element": "adherence", "wrong_element": "adherence"}


def read_run(path: str | Path, scale1000: bool = False) -> dict:
    """{item: {"findings": [...], "secs": s}}; the last row without an error wins. Accepts r12 rows (id) and r13 rows (item)."""
    out = {}
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("error"):
            continue
        fs = []
        for f in r.get("findings", []) or []:
            g = dict(f)
            if g.get("box") and scale1000:
                g["box"] = [v / 1000 for v in g["box"]]
            fs.append(g)
        key = r.get("item") or r.get("id")
        if "item" in r and r.get("variant") not in (None, "orig"):   # r13 rows; r12 rows use "variant" for the prompt
            key = f"{key}@{r['variant']}"
        out[key] = {"findings": fs, "secs": r.get("secs")}
    return out


def load_labels(path: str | Path, renders_only: bool = True) -> dict:
    lab = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            if renders_only and r.get("role") != "render":
                continue
            lab[r["id"]] = [{"dim": NR_DIM.get(f["kind"], "rendering"), "box": f.get("box"), "sev": f["severity"], "kind": f["kind"]} for f in r["findings"]]
    return lab


BODY_CUES = [("hand", "finger", "thumb", "palm", "arm", "leg", "limb", "paw", "foot", "feet", "face", "eye", "head", "body", "tail", "ear",
              "wing", "claw", "neck", "torso", "mouth", "nose", "proportion", "anatom", "knee", "elbow", "shoulder")]


def same_r12(f: dict, t: dict, evidence: bool = False) -> bool:
    if KIND_DIM.get(f.get("kind")) != t["dim"]:
        return False
    if evidence and t["dim"] in ("text", "anatomy"):
        if not V.evidence_ok(f, {"type": "x", "cues": V.TEXT_CUES if t["dim"] == "text" else BODY_CUES}):
            return False
    if not f.get("box") or not t.get("box"):
        return True
    return V.iou(f["box"], t["box"]) >= 0.05 or V.centre_in(f["box"], t["box"]) or V.centre_in(t["box"], f["box"])


def score_r12(lab: dict, run: dict, evidence: bool = False) -> dict:
    ids = [i for i in lab if i in run]
    flawed = [i for i in ids if lab[i]]; clean = [i for i in ids if not lab[i]]
    n_all = hit_all = n_maj = hit_maj = 0; img_hit = img_hit_maj = 0; n_img_maj = 0
    for i in flawed:
        fs = [f for f in run[i]["findings"] if KIND_DIM.get(f.get("kind")) != "adherence"]
        got_any = False; got_maj = False; has_maj = False
        for t in lab[i]:
            h = any(same_r12(f, t, evidence) for f in fs)
            n_all += 1; hit_all += h; got_any |= h
            if t["sev"] == "major":
                n_maj += 1; hit_maj += h; got_maj |= h; has_maj = True
        img_hit += got_any; n_img_maj += has_maj; img_hit_maj += got_maj
    fl_clean = [len([f for f in run[i]["findings"] if KIND_DIM.get(f.get("kind")) != "adherence"]) for i in clean]
    flagged_flawed = sum(1 for i in flawed if any(KIND_DIM.get(f.get("kind")) != "adherence" for f in run[i]["findings"]))
    secs = [run[i]["secs"] for i in ids if run[i].get("secs") is not None]
    return {"images": len(ids), "flawed": len(flawed), "clean": len(clean),
            "flaw_recall": round(hit_all / n_all, 3) if n_all else None, "flaws": n_all,
            "major_recall": round(hit_maj / n_maj, 3) if n_maj else None, "major_flaws": n_maj,
            "image_recall_located": round(img_hit / len(flawed), 3) if flawed else None,
            "image_recall_major_located": round(img_hit_maj / n_img_maj, 3) if n_img_maj else None,
            "flawed_flagged": round(flagged_flawed / len(flawed), 3) if flawed else None,
            "clean_flagged": round(sum(1 for n in fl_clean if n) / len(clean), 3) if clean else None,
            "false_per_clean": round(sum(fl_clean) / len(clean), 2) if clean else None,
            "secs_median": round(statistics.median(secs), 2) if secs else None}


ORACLE = ("zoom",)          # views placed with the labelled flaw region: an upper bound, never a recommendation


def vtype(variant: str) -> str:
    """variant family: zoom_f0 -> zoom, tile_2 -> tile, g_seed stays g_seed."""
    return variant if variant.startswith("g_") or variant == "orig" else variant.split("_")[0]


def presence(variants: list[dict], min_in_view: float = 0.5) -> dict:
    """verdict-shaped presence for deterministic views: a flaw counts on a view only when at least half of its box is in it."""
    out = defaultdict(dict)
    for v in variants:
        if v.get("kind") == "deterministic":
            out[v["item"]][v["variant"]] = [{"status": "kept" if f["in_view"] >= min_in_view else "vanished"} for f in v.get("flaws", [])]
    return dict(out)


def score_set(rows: list[dict], runs: dict[str, dict], verdicts: dict | None = None, evidence: bool = True) -> dict:
    """per (run, flaw): found on the original / on each variant. runs: name -> {item: rec}; items are 'ID' or 'ID@variant'.
    verdicts: {item: {variant: [per-flaw {"status", "region"}]}} for generative variants."""
    res = {}
    for name, run in runs.items():
        per = []
        for e in rows:
            keys = [k for k in run if k == e["id"] or k.startswith(e["id"] + "@")]
            for j, fl in enumerate(e["flaws"]):
                hits = {}
                for k in keys:
                    var = k.split("@", 1)[1] if "@" in k else "orig"
                    g = fl
                    vv = (verdicts or {}).get(e["id"], {}).get(var)
                    if var.startswith("g_") or vv is not None:
                        st = vv[j] if vv and j < len(vv) else None
                        if not st or st.get("status") not in ("kept", "moved"):     # vanished, unclear or unchecked
                            continue
                        g = {**fl, "region": st.get("region") or fl["region"]}
                    hits[var] = any(V.finding_hits(f, g, evidence=evidence) for f in run[k]["findings"])
                per.append({"item": e["id"], "flaw": j, "type": fl["type"], "severity": fl["severity"], "class": fl.get("class"), "hits": hits})
        clean = [e for e in rows if e["role"] == "clean"]
        cf = {e["id"]: len(run[e["id"]]["findings"]) for e in clean if e["id"] in run}
        cvar = defaultdict(list)
        for e in clean:
            for k in run:
                if k.startswith(e["id"] + "@"):
                    cvar[vtype(k.split("@", 1)[1])].append(len(run[k]["findings"]))
        by_var = defaultdict(lambda: [0, 0])
        by_type_var = defaultdict(lambda: [0, 0])
        for p in per:
            fam = defaultdict(bool)
            for var, h in p["hits"].items():
                fam[vtype(var)] |= h
            for f, h in fam.items():
                by_var[f][0] += h; by_var[f][1] += 1
                by_type_var[f"{p['type']}|{f}"][0] += h; by_type_var[f"{p['type']}|{f}"][1] += 1
        orig = [p for p in per if "orig" in p["hits"]]
        res[name] = {"flaws_scored": len(orig), "found_on_original": sum(p["hits"]["orig"] for p in orig),
                     "found_on_any": sum(any(p["hits"].values()) for p in per),
                     "found_on_any_variant_only": sum(1 for p in orig if not p["hits"]["orig"] and any(v for k, v in p["hits"].items() if k != "orig")),
                     "found_on_any_blind": sum(any(v for k, v in p["hits"].items() if vtype(k) not in ORACLE) for p in per),
                     "found_on_blind_variant_only": sum(1 for p in orig if not p["hits"]["orig"] and any(v for k, v in p["hits"].items() if k != "orig" and vtype(k) not in ORACLE)),
                     "clean_flagged": sum(1 for n in cf.values() if n), "clean_n": len(cf), "false_per_clean": round(sum(cf.values()) / len(cf), 2) if cf else None,
                     "by_variant": {k: {"found": v[0], "present": v[1]} for k, v in sorted(by_var.items())},
                     "clean_by_variant": {k: {"flagged": sum(1 for n in v if n), "n": len(v), "false_per_clean": round(sum(v) / len(v), 2)} for k, v in sorted(cvar.items())},
                     "by_type_variant": {k: {"found": v[0], "present": v[1]} for k, v in sorted(by_type_var.items())},
                     "per_flaw": per}
    return res


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("r12"); p.add_argument("--labels", required=True); p.add_argument("--run", action="append", required=True); p.add_argument("--scale1000", action="append", default=[]); p.add_argument("--evidence", action="store_true", help="text and anatomy hits must name text or a body part")
    q = sp.add_parser("set"); q.add_argument("--set", required=True); q.add_argument("--run", action="append", required=True); q.add_argument("--scale1000", action="append", default=[]); q.add_argument("--out"); q.add_argument("--verdicts"); q.add_argument("--variants"); q.add_argument("--loose", action="store_true", help="location and kind only (round-12 style)")
    a = ap.parse_args(argv)
    runs = {}
    for spec in a.run:
        name, paths = spec.split("=", 1)
        runs[name] = {}
        for path in paths.split(","):
            runs[name].update(read_run(path, name in a.scale1000))
    if a.cmd == "r12":
        lab = load_labels(a.labels)
        print(json.dumps({n: score_r12(lab, r, a.evidence) for n, r in runs.items()}, indent=1))
    else:
        verd = presence(json.loads(Path(a.variants).read_text())) if a.variants else {}
        if a.verdicts:
            for item, vs in json.loads(Path(a.verdicts).read_text()).items():
                verd.setdefault(item, {}).update(vs)
        res = score_set(V.load_set(a.set), runs, verd, evidence=not a.loose)
        if a.out:
            Path(a.out).write_text(json.dumps(res, indent=1))
        print(json.dumps({n: {k: v for k, v in r.items() if k not in ("per_flaw", "by_type_variant")} for n, r in res.items()}, indent=1))


if __name__ == "__main__":
    main()
