"""Round 14: build the candidate pool for the labelled set (about 400 rated-safe images over styles and model families).

Sources (paths relative to the runtime home):
  r13       the r13 real-flaw set (55: r12 renders, r12 first-generation renders, Civitai-prompt reproductions)
  r12       further r12 broad renders (output/tuning/r12/noref_eval/labels.jsonl, role render)
  gen       generate-bench renders (output/blocks/generate/vision_queue.jsonl): Klein 4B/9B variants, Z-Image, Anima, SDXL
  liked     Civitai liked pool (data/artpipe/civitai/liked_pool, nsfw level None)
  unliked   Civitai unliked sweep (output/review/unliked_sweep, nsfw level None, zero reactions), and its per-family corpora
            (families.sqlite3, downloaded candidates; prompt and tag names must pass the same filter)

Every row keeps its generation prompt, cleaned (vision_r14.clean_prompt: subject and style terms, weights stripped, negatives
dropped) and, for our renders, the brief request. Prompts with body-focused or adult terms are skipped (conservative set).
Selection is stratified (round robin over family, then style, then subject) with a fixed seed.

Usage: python -I vision_r14_set.py --home RUNTIME --out output/tuning/r14/pool.json [--n-r12 75 --n-gen 110 --n-liked 80 --n-unliked 80]
       python -I vision_r14_set.py --home RUNTIME --out POOL --extend --n-gen 40 --n-liked 120 --n-family 300 --n-unliked 40
         (append-only: existing rows keep their place; new rows exclude every id and Civitai image already in the pool)
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vision_r14 as R  # noqa: E402

UNSAFE = re.compile(r"\b(nsfw|nude|naked|nipple|breast|boob|cleavage|lingerie|bikini|underwear|panties|thong|bra\b|sexy|seductive|erotic|"
                    r"lewd|ass\b|butt|thigh|crotch|groin|busty|curvy|voluptuous|sensual|kiss|romance|lover|bed\b|bedroom eyes|swimsuit|"
                    r"loli|shota|child|kid\b|kids|teen|schoolgirl|underage|young girl|little girl|petite|bdsm|bondage|fetish|gore|blood|"
                    r"corpse|wet\b|chest|hips|cleavage|tight dress|figure-hugging|form-fitting|leather outfit|skin tight|skintight|latex|stockings|pantyhose|garter|navel|midriff|topless|shirtless|cameltoe|spread)\b", re.I)


# the absolute minor exclusion; for Civitai's rated-safe sets (nsfw level None) the rating decides everything else (owner 2026-12-20)
MINOR = re.compile(r"\b(loli|shota|child|kid|kids|teen|schoolgirl|underage|young girl|little girl|petite)\b", re.I)


def rated_safe_prompt(text: str) -> bool:
    return bool(str(text or "").strip()) and not MINOR.search(str(text))


def safe_prompt(text: str) -> bool:
    return bool(str(text or "").strip()) and not UNSAFE.search(str(text))


def family_of_engine(engine: str) -> str:
    e = engine.lower()
    if e.startswith("klein9b"):
        return "Flux.2 Klein 9B (ours)"
    if e.startswith("klein"):
        return "Flux.2 Klein 4B (ours)"
    if e.startswith("zimage"):
        return "Z-Image (ours)"
    if e.startswith("anime"):
        return "Anima (ours)"
    if e.startswith("sdxl"):
        return "SDXL (ours)"
    return engine


def strat_pick(rows: list[dict], n: int, keys=("family", "style", "subject"), seed: int = 14) -> list[dict]:
    """round robin: families in turn, within a family the least-used style, then the least-used subject"""
    rnd = random.Random(seed)
    rows = rows[:]
    rnd.shuffle(rows)
    by_fam: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_fam[r.get(keys[0]) or "?"].append(r)
    used = {k: defaultdict(int) for k in keys[1:]}
    out: list[dict] = []
    fams = sorted(by_fam)
    while len(out) < n and any(by_fam.values()):
        for f in fams:
            if len(out) >= n or not by_fam[f]:
                continue
            cand = min(by_fam[f], key=lambda r: tuple(used[k][r.get(k) or "?"] for k in keys[1:]))
            by_fam[f].remove(cand)
            for k in keys[1:]:
                used[k][cand.get(k) or "?"] += 1
            out.append(cand)
    return out


def jl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def r13_rows(home: Path) -> list[dict]:
    out = []
    for e in json.loads((home / "output/tuning/r13/set.json").read_text()):
        step = (e.get("recipe") or {}).get("job_step") or {}
        civ = e.get("civitai")
        fam = (civ or {}).get("family") or "Flux.2 Klein 4B (ours)"
        if civ:
            fam = f"{family_of_engine(civ.get('engine') or 'klein')} [Civitai prompt]"
        out.append({"id": e["id"], "source": "r13", "family": fam, "style": e.get("style"), "subject": e.get("subject"), "path": e["path"],
                    "request": R.clean_prompt(e.get("brief", "")), "gen_prompt": R.clean_prompt(step.get("prompt") or e.get("brief", "")),
                    "ours": True, "prior": {"r13_role": e["role"], "r13_flaws": len(e.get("flaws", []))}})
    return out


def r12_rows(home: Path, skip: set) -> list[dict]:
    by = {}
    for r in jl(home / "output/tuning/r12/noref_eval/labels.jsonl"):
        if r.get("role") == "render" and (r["id"] not in by or r["pass"] == "adjudicated"):
            by[r["id"]] = r
    out = []
    for r in by.values():
        if r["id"] in skip or not Path(r["path"]).is_file():
            continue
        out.append({"id": r["id"], "source": "r12", "family": "Flux.2 Klein 4B (ours)", "style": r["style"], "subject": r.get("family"),
                    "path": r["path"], "request": R.clean_prompt(r.get("prompt", "")), "gen_prompt": R.clean_prompt(r.get("prompt", "")),
                    "ours": True, "prior": {"r12_clean": r.get("clean")}})
    return out


def gen_rows(home: Path) -> list[dict]:
    out, seen = [], set()
    for r in jl(home / "output/blocks/generate/vision_queue.jsonl"):
        p = home / r["image"]
        engine = r["image"].split("/")[4]
        key = (r["brief"], engine)
        if key in seen or not p.is_file():
            continue
        seen.add(key)
        req = " ".join(x for x in (r.get("prompt"), r.get("style_text")) if x)
        if not safe_prompt(req):
            continue
        out.append({"id": f"g_{r['id']}", "source": "gen", "family": family_of_engine(engine), "engine": engine, "style": r.get("style"),
                    "subject": r.get("subject"), "path": str(p), "request": R.clean_prompt(req), "gen_prompt": R.clean_prompt(req),
                    "ours": True, "prior": {"bench_pass": {k: v.get("pass") for k, v in (r.get("verdicts") or {}).items()}, "seed": r.get("seed"),
                                            "brief": r.get("brief"), "text": r.get("text")}})
    return out


def civ_rows(corpus: Path, images: Path, source: str) -> list[dict]:
    names = {}
    for n in os.listdir(images):
        stem, _, ext = n.rpartition(".")
        if ext.lower() in ("png", "jpg", "jpeg", "webp"):
            names[stem] = n
    out = []
    for r in jl(corpus):
        n = names.get(str(r["id"]))
        if not n or r.get("nsfw_level") != "None" or not rated_safe_prompt(r.get("prompt")):
            continue
        gp = R.clean_prompt(r.get("prompt", ""))
        if len(gp) < 12:
            continue
        out.append({"id": f"{source[0]}{r['id']}", "source": source, "family": r.get("base_model") or "unknown", "style": r.get("style"),
                    "subject": r.get("subject"), "path": str(images / n), "request": "", "gen_prompt": gp, "ours": False,
                    "civitai": {"id": r["id"], "base_model": r.get("base_model"), "weight": r.get("weight"), "created": r.get("created")}})
    return out


def family_rows(db: Path, base: Path) -> list[dict]:
    """downloaded unliked candidates from the per-family sweep (families.sqlite3, read only)"""
    import sqlite3
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    out = []
    for fam, rec, fi in con.execute("select family, record, file from candidates where tier='unliked' and file is not null and file != ''"
                                    " and (error is null or error = '')"):
        r = json.loads(rec)
        p = base / fi
        tags = " ".join(str(t.get("name", "")) for t in (r.get("tags") or []) if isinstance(t, dict))
        if r.get("nsfw_level") != "None" or not rated_safe_prompt(r.get("prompt")) or MINOR.search(tags) or not p.is_file():
            continue
        gp = R.clean_prompt(r.get("prompt", ""))
        if len(gp) < 12:
            continue
        out.append({"id": f"u{r['id']}", "source": "unliked", "family": fam, "style": r.get("style"), "subject": r.get("subject"),
                    "path": str(p), "request": "", "gen_prompt": gp, "ours": False,
                    "civitai": {"id": r["id"], "base_model": fam, "weight": r.get("weight"), "created": r.get("created"), "corpus": "family"}})
    return out


def extend(home: Path, pool: list[dict], n_gen: int, n_liked: int, n_family: int, n_unliked: int) -> list[dict]:
    have = {r["id"] for r in pool} | {f"u{(r.get('civitai') or {}).get('id')}" for r in pool} | {f"l{(r.get('civitai') or {}).get('id')}" for r in pool}
    keep = lambda rows: [r for r in rows if r["id"] not in have]  # noqa: E731
    new = strat_pick(keep(gen_rows(home)), n_gen, ("family", "style", "subject"), seed=141)
    new += strat_pick(keep(civ_rows(home / "data/artpipe/civitai/liked_pool/corpus.jsonl", home / "data/artpipe/civitai/liked_pool/images", "liked")),
                      n_liked, ("family", "style", "subject"), seed=141)
    new += strat_pick(keep(family_rows(home / "output/review/unliked_sweep/families.sqlite3", home / "output/review/unliked_sweep")),
                      n_family, ("family", "style", "subject"), seed=141)
    seen = {r["id"] for r in new}
    new += strat_pick([r for r in keep(civ_rows(home / "output/review/unliked_sweep/corpus.jsonl", home / "output/review/unliked_sweep/images",
                                                 "unliked")) if r["id"] not in seen], n_unliked, ("family", "style", "subject"), seed=141)
    for r in new:
        r["tranche"] = 2
    rows = pool + new
    ids = [r["id"] for r in rows]
    assert len(ids) == len(set(ids)), "duplicate ids"
    return rows


def build(home: Path, n_r12: int, n_gen: int, n_liked: int, n_unliked: int) -> list[dict]:
    rows = r13_rows(home)
    skip = {r["id"] for r in rows}
    rows += strat_pick(r12_rows(home, skip), n_r12, ("subject", "style", "family"))
    rows += strat_pick(gen_rows(home), n_gen, ("family", "style", "subject"))
    rows += strat_pick(civ_rows(home / "data/artpipe/civitai/liked_pool/corpus.jsonl", home / "data/artpipe/civitai/liked_pool/images", "liked"),
                       n_liked, ("family", "style", "subject"))
    rows += strat_pick(civ_rows(home / "output/review/unliked_sweep/corpus.jsonl", home / "output/review/unliked_sweep/images", "unliked"),
                       n_unliked, ("family", "style", "subject"))
    ids = [r["id"] for r in rows]
    assert len(ids) == len(set(ids)), "duplicate ids"
    return rows


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--home", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--n-r12", type=int, default=75); ap.add_argument("--n-gen", type=int, default=110)
    ap.add_argument("--n-liked", type=int, default=80); ap.add_argument("--n-unliked", type=int, default=80)
    ap.add_argument("--extend", action="store_true"); ap.add_argument("--n-family", type=int, default=300)
    a = ap.parse_args(argv)
    home = Path(a.home)
    out = Path(a.out); out = out if out.is_absolute() else home / out
    if a.extend:
        rows = extend(home, json.loads(out.read_text()), a.n_gen, a.n_liked, a.n_family, a.n_unliked)
    else:
        rows = build(home, a.n_r12, a.n_gen, a.n_liked, a.n_unliked)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=1))
    from collections import Counter
    print(json.dumps({"images": len(rows), "by_source": Counter(r["source"] for r in rows), "families": len({r["family"] for r in rows}),
                      "styles": len({r["style"] for r in rows})}))


if __name__ == "__main__":
    main()
