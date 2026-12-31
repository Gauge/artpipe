"""Round 14: score review regimes on a labelled set with the strict matcher (kind, place and evidence; vision_r13.finding_hits).

A regime is one or more run files (looks). An item's findings are the union over its looks, or clusters confirmed by at least
--vote looks. Reported per regime: flaws caught (all, major, by class and type), flawed images with a caught flaw, clean images
flagged, false findings per clean image, false findings per flawed image, looks per image and seconds per image (sum of look
seconds; divide by the server's parallel slots for wall time). Rates carry 95% Wilson intervals.

Usage: python -I vision_r14_score.py --set SET [--split dev|test|all] [--ids FILE] --regime NAME=RUN1.jsonl,RUN2.jsonl [--regime ...]
         [--vote 1] [--min-sev 1] [--filter-prefix VARIANTPREFIX] [--json OUT]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vision_r13 as V  # noqa: E402

KIND_TYPES = {k: set(v) for k, v in V.KIND_TYPES.items()}
for k in ("artifact", "texture_pattern"):
    KIND_TYPES[k] |= {"artifact"}
for k in ("wrong_element", "missing_element", "lettering", "limbs_body", "merged_or_duplicated_parts"):
    KIND_TYPES.setdefault(k, set()).add("request")
KIND_TYPES["wrong_element"] |= {"request", "text", "parts", "geometry"}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(max(0.0, c - h), 3), round(min(1.0, c + h), 3))


def hits(f: dict, flaw: dict) -> bool:
    if not f.get("box") or flaw["type"] not in KIND_TYPES.get(f.get("kind", ""), set()):
        return False
    return V.evidence_ok(f, flaw) and V.near(f["box"], flaw["region"])


def read_looks(path: str, prefix: str = "") -> dict:
    """{item: [{"findings", "secs", "variant", "tokens"}]}; the last row without an error per rid wins; errored rids are kept
    as failed looks (no findings) so coverage shows."""
    rows = {}
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if prefix and not str(r.get("variant", "")).startswith(prefix):
            continue
        if r["rid"] in rows and not rows[r["rid"]].get("error") and r.get("error"):
            continue
        rows[r["rid"]] = r
    out = defaultdict(list)
    for r in rows.values():
        out[r["item"]].append({"findings": [] if r.get("error") else (r.get("findings") or []), "secs": r.get("secs") or 0.0,
                               "variant": r.get("variant"), "tokens": r.get("tokens"), "error": r.get("error")})
    return out


def cluster(fs: list[dict]) -> list[list[dict]]:
    """group findings (each tagged with its look index) by place"""
    groups: list[list[dict]] = []
    for f in fs:
        if not f.get("box"):
            continue
        for g in groups:
            if any(V.near(f["box"], h["box"], 0.0) for h in g):
                g.append(f); break
        else:
            groups.append([f])
    return groups


def item_findings(looks: list[dict], vote: int, min_sev: int) -> list[dict]:
    fs = []
    for n, lk in enumerate(looks):
        for f in lk["findings"]:
            try:
                sev = int(f.get("severity") or 0)
            except (TypeError, ValueError):
                sev = 0
            if sev >= min_sev:
                fs.append(dict(f, _look=n))
    if vote <= 1:
        return fs
    keep = []
    for g in cluster(fs):
        if len({f["_look"] for f in g}) >= vote:
            keep += g
    return keep


def score(rows: list[dict], runs: list[dict], vote: int = 1, min_sev: int = 1) -> dict:
    n_flaw = n_hit = n_major = hit_major = 0
    by_class = defaultdict(lambda: [0, 0]); by_type = defaultdict(lambda: [0, 0])
    img_hit = n_flawed = n_clean = clean_flag = 0
    false_clean = false_flawed = 0
    places_clean = places_flawed = 0     # distinct false places: one wrong spot reported again (same answer or another look) counts once
    secs, looks_n, missing = [], [], 0
    for e in rows:
        looks = [lk for run in runs for lk in run.get(e["id"], [])]
        if not looks:
            missing += 1
            continue
        secs.append(sum(lk["secs"] for lk in looks)); looks_n.append(len(looks))
        fs = item_findings(looks, vote, min_sev)
        if e["flaws"]:
            n_flawed += 1
            got = False
            for fl in e["flaws"]:
                h = any(hits(f, fl) for f in fs)
                n_flaw += 1; n_hit += h
                if fl.get("severity") == "major":
                    n_major += 1; hit_major += h
                by_class[fl.get("class", "?")][0] += h; by_class[fl.get("class", "?")][1] += 1
                by_type[fl["type"]][0] += h; by_type[fl["type"]][1] += 1
                got |= h
            img_hit += got
            wrong = [f for f in fs if not any(hits(f, fl) for fl in e["flaws"])]
            false_flawed += len(wrong); places_flawed += len(cluster(wrong))
        else:
            n_clean += 1
            nf = len(cluster(fs)) if vote > 1 else len(fs)
            false_clean += nf; places_clean += len(cluster(fs))
            clean_flag += nf > 0
    r = lambda k, n: {"k": k, "n": n, "rate": round(k / n, 3) if n else None, "ci": wilson(k, n)}  # noqa: E731
    return {"caught": r(n_hit, n_flaw), "major": r(hit_major, n_major), "flawed_images_caught": r(img_hit, n_flawed),
            "clean_flagged": r(clean_flag, n_clean), "false_per_clean": round(false_clean / n_clean, 2) if n_clean else None,
            "false_per_flawed": round(false_flawed / n_flawed, 2) if n_flawed else None,
            "false_places_per_clean": round(places_clean / n_clean, 2) if n_clean else None,
            "false_places_per_flawed": round(places_flawed / n_flawed, 2) if n_flawed else None,
            "by_class": {k: f"{v[0]}/{v[1]}" for k, v in sorted(by_class.items())}, "by_type": {k: f"{v[0]}/{v[1]}" for k, v in sorted(by_type.items())},
            "looks_per_image": round(sum(looks_n) / len(looks_n), 2) if looks_n else 0, "secs_per_image": round(sum(secs) / len(secs), 1) if secs else 0,
            "images": len(secs), "missing": missing}


def select(rows: list[dict], split: str, ids: str | None) -> list[dict]:
    if ids:
        keep = {x.strip() for x in Path(ids).read_text().split() if x.strip()}
        rows = [r for r in rows if r["id"] in keep]
    if split != "all":
        rows = [r for r in rows if r.get("split", "dev") == split]
    return rows


def fmt(name: str, s: dict) -> str:
    c, cl = s["caught"], s["clean_flagged"]
    return (f"{name:38s} caught {c['k']}/{c['n']} {c['ci']}  major {s['major']['k']}/{s['major']['n']}  {s['by_class']}  "
            f"clean flagged {cl['k']}/{cl['n']} {cl['ci']}  false/clean {s['false_per_clean']}  false/flawed {s['false_per_flawed']}  places/clean {s['false_places_per_clean']}  places/flawed {s['false_places_per_flawed']}  "
            f"looks {s['looks_per_image']}  s/img {s['secs_per_image']}  n={s['images']} miss={s['missing']}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True); ap.add_argument("--split", default="all"); ap.add_argument("--ids")
    ap.add_argument("--regime", action="append", required=True); ap.add_argument("--vote", type=int, default=1)
    ap.add_argument("--min-sev", type=int, default=1); ap.add_argument("--json")
    ap.add_argument("--max-crop", type=int, default=-1, help="keep only crop looks with index < N (crop budget); other looks kept")
    a = ap.parse_args(argv)
    rows = select(json.loads(Path(a.set).read_text()), a.split, a.ids)
    out = {}
    for spec in a.regime:
        name, files = spec.split("=", 1)
        runs = []
        for f in files.split(","):
            run = read_looks(f)
            if a.max_crop >= 0:
                import re
                for it in run:
                    run[it] = [lk for lk in run[it] if not re.match(r"^(busy|figure|crop)(\d+)$", str(lk["variant"]))
                               or int(re.match(r"^\D+(\d+)$", lk["variant"]).group(1)) < a.max_crop]
            runs.append(run)
        out[name] = score(rows, runs, a.vote, a.min_sev)
        print(fmt(name, out[name]))
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
