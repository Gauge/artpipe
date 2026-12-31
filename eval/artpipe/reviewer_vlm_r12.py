"""Round 12: one bench for every vision-language model on the labelled unaligned sets.

Sets (all from output/tuning/r8, ids and truth as in reviewer_threestage_r10.score):
  full    the 204 items of the r10e run: 156 planted defects, 25 renders failed by the adjudicated or agent labels, 23 clean passes.
  screen  a fixed subset of full, the same for every model: all 23 clean, all 25 real-defect renders, 24 plants (5 per kind, 4 for accents), chosen by
          a seeded shuffle of the sorted ids (SCREEN_SEED), so the choice never depends on any model's answers.
Truth: plant => defect; clean render => defect only when the adjudicated verdict, else the agent verdict, is fail.
The prompt is the round 8 direct question (reviewer_bench_r7.UNALIGNED) so numbers compare with Swift's 55% / 4%.
The endpoint comes from --url/--model and a key read by reference: --key-env NAME, or ARTPIPE_VLM_KEY_FILE/_PATH (never printed).
Usage:
  python -I reviewer_vlm_r12.py sets --home HOME --out DIR
  python -I reviewer_vlm_r12.py newset --home HOME --out DIR   (broad set: set_jobs.json, set_truth.json from the agent labels; run with --generic)
  python -I reviewer_vlm_r12.py run --jobs DIR/screen_jobs.json --out RUNDIR --url U --model M [--think|--nothink] [--workers 4] [--side 640] [--max-tokens N]
  python -I reviewer_vlm_r12.py score RUNDIR... [--truth DIR/truth.json] [--bootstrap]
"""
from __future__ import annotations

import argparse, json, os, random, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1] / "tools/artpipe"))
from reviewer_bench_r7 import request, thumb_url, parse, key_from_env, UNALIGNED  # noqa: E402

# Broad set (round 12): references are characters, creatures, props, vehicles, buildings, interiors, scenery, food or text, so the question is not about "a character".
GENERIC = ("Image 1 is the reference design of a subject (a character, creature, object, vehicle, building, interior, scene, food item or lettering). "
           "Image 2 is a new render of the same subject, possibly from a different angle, crop, lighting or setting. Angle, framing, lighting and background may differ. "
           "Does image 2 show a defect relative to the design: distorted shape or proportions, malformed, missing or extra parts or hands, changed colours or materials, "
           "wrong or garbled text, or visible artefacts? Reply with JSON only: {\"defect\": true or false, \"kind\": \"short text\"}")
SCREEN_SEED = 12012
PLANT_QUOTA = {"accents": 4, "hair": 5, "hands": 5, "pose": 5, "proportions": 5}


def truth_of(home: Path):
    t = home / "output/tuning"
    jobs = {j["id"]: j for j in json.loads((t / "r8/swift_unaligned_jobs2.json").read_text())}
    done = [json.loads(l) for l in (t / "r10_three/direct.jsonl").read_text().splitlines()]
    ids = sorted({d["id"] for d in done if not d.get("error")})
    lab = {l["id"]: l for l in json.loads((t / "r8/labels_claude.json").read_text())["labels"]}
    for i, v in json.loads((t / "r8/labels_adjudicated.json").read_text())["labels"].items():
        lab[i]["verdict"] = v["verdict"]
    rows = []
    for i in ids:
        j = jobs[i]; plant = j["label"] == "bad"
        defect = plant or lab.get(i, {}).get("verdict") == "fail"
        rows.append({"id": i, "subject": j["subject"], "style": j["style"], "cond": j["cond"], "ref": j["ref"], "cand": j["cand"], "plant": plant,
                     "gate": j["gate"] if plant else "clean", "defect": bool(defect), "kinds": lab.get(i, {}).get("kinds", []) if not plant else [j["gate"]]})
    return rows


def sets(a):
    home = Path(a.home); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = truth_of(home)
    for r in rows:
        for k in ("ref", "cand"):
            p = Path(r[k]); r[k] = str(p if p.is_absolute() else home / p)
    rng = random.Random(SCREEN_SEED)
    pick = [r["id"] for r in rows if not r["plant"]]
    for g, n in PLANT_QUOTA.items():
        c = sorted(r["id"] for r in rows if r["plant"] and r["gate"] == g); rng.shuffle(c); pick += c[:n]
    scr = [r for r in rows if r["id"] in set(pick)]
    for name, rs in (("full", rows), ("screen", scr)):
        (out / f"{name}_jobs.json").write_text(json.dumps(rs, indent=1))
        d = sum(r["defect"] for r in rs)
        print(f"{name}: {len(rs)} items, {d} defect ({sum(r['plant'] for r in rs)} planted, {sum(r['defect'] and not r['plant'] for r in rs)} real), {len(rs) - d} clean; styles {len({r['style'] for r in rs})}, subjects {len({r['subject'] for r in rs})}")
    (out / "truth.json").write_text(json.dumps(rows))


def newset(a):
    """Jobs and truth for the broad set from set/sheets/items.json (render id, ref, cand) and the agent labels (labels_claude_r12.jsonl, last row per id wins)."""
    home = Path(a.home); sd = home / "output/tuning/r12/set"
    items = json.loads((sd / "sheets/items.json").read_text())
    lab = {}
    for l in (sd / a.labels).read_text().splitlines():
        if l.strip():
            r = json.loads(l); lab[r["id"]] = r
    rows = []
    for it in items:
        if it["id"] not in lab:
            continue
        L = lab[it["id"]]; subj = it["subject"]; style, _, noun = subj.partition("_")
        for st in ("cel_anime", "pixel_art", "flat_vector", "painterly", "photoreal", "toon_3d", "ink_comic", "watercolour", "low_poly"):
            if subj.startswith(st + "_"):
                style, noun = st, subj[len(st) + 1:]
        rows.append({"id": it["id"], "subject": noun, "style": style, "cond": it["id"].rsplit("__", 1)[-1], "ref": str(home / it["ref"]), "cand": str(home / it["cand"]),
                     "plant": False, "gate": "clean" if L["verdict"] == "pass" else (L["kinds"][0] if L.get("kinds") else "other"), "defect": L["verdict"] == "fail", "kinds": L.get("kinds", [])})
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "set_jobs.json").write_text(json.dumps(rows, indent=1)); (Path(a.out) / "set_truth.json").write_text(json.dumps(rows))
    print(f"{len(rows)} labelled renders, {sum(r['defect'] for r in rows)} defect, {sum(not r['defect'] for r in rows)} pass")


def flagof(r):
    v = r.get("defect") if isinstance(r, dict) else None
    return None if v is None else (v.strip().lower() == "true" if isinstance(v, str) else bool(v))


def run(a):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    key = key_from_env(a.key_env)
    jobs = json.loads(Path(a.jobs).read_text())[: a.limit or None]
    f = out / "answers.jsonl"
    done = {json.loads(l)["id"] for l in f.read_text().splitlines() if not json.loads(l).get("error")} if f.is_file() else set()
    todo = [j for j in jobs if j["id"] not in done]
    (out / "meta.json").write_text(json.dumps({"model": a.model, "think": a.think, "side": a.side, "max_tokens": a.max_tokens, "prompt": GENERIC if a.generic else UNALIGNED, "jobs": str(a.jobs), "n": len(jobs)}))

    def one(j):
        t0 = time.time(); rec = {"id": j["id"], "error": None}
        try:
            txt, use = request(a.url, a.model, key, (GENERIC if a.generic else UNALIGNED), [thumb_url(j["ref"], a.side), thumb_url(j["cand"], a.side)], a.max_tokens, a.timeout, not a.think)
            rec["tokens"] = use.get("completion_tokens"); rec["reasoning_tokens"] = (use.get("completion_tokens_details") or {}).get("reasoning_tokens")
            r = parse(txt); rec["flag"] = flagof(r)
            if rec["flag"] is None:   # a bare "false" / "true, kind" answer is an answer
                w = txt.strip().lower().split()[:1]
                rec["flag"] = {"true": True, "false": False}.get(w[0].strip(".,:;\"'`*") if w else ""); rec["kind"] = str((r or {}).get("kind", ""))[:100]
            if rec["flag"] is None:
                rec["error"] = "unparsed"; rec["raw"] = txt[-200:]
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {str(e)[:100]}"
        rec["secs"] = round(time.time() - t0, 1); return rec
    truth = {t["id"]: t["defect"] for t in json.loads(Path(a.truth).read_text())} if a.truth else {}
    stop = None
    with f.open("a") as fh, ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(one, j) for j in todo]
        for k, fu in enumerate(futs):
            rec = fu.result()
            fh.write(json.dumps(rec) + "\n"); fh.flush()
            if a.stop_below is not None and truth:
                seen = [json.loads(l) for l in f.read_text().splitlines()]; ok = {r["id"]: r for r in seen if not r.get("error")}
                n_def = sum(1 for i in ok if truth.get(i)); caught = sum(1 for i, r in ok.items() if truth.get(i) and r["flag"])
                if len(ok) >= a.stop_after and n_def and caught / n_def < a.stop_below:
                    stop = {"after_items": len(ok), "caught": caught, "defects_seen": n_def, "rate": round(caught / n_def, 3), "threshold": a.stop_below}
                    for g in futs[k + 1:]:
                        g.cancel()
                    break
    if stop:
        (out / "stopped.json").write_text(json.dumps(stop)); print(f"EARLY STOP {stop}")
    print(f"{out}: {len(todo)} calls, {sum(1 for l in f.read_text().splitlines() if json.loads(l).get('error'))} errors on file")


def wilson(k, n, z=1.96):
    if not n:
        return (0.0, 1.0)
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** .5)
    return ((c - h) / d, (c + h) / d)


def load_run(d, truth):
    ans = {}
    for l in (Path(d) / "answers.jsonl").read_text().splitlines():
        r = json.loads(l)
        if not r.get("error"):
            ans[r["id"]] = bool(r["flag"])
    return ans, [t for t in truth if t["id"] in ans]


def rates(rows, ans):
    pos = [r for r in rows if r["defect"]]; neg = [r for r in rows if not r["defect"]]
    k = sum(ans[r["id"]] for r in pos); f = sum(ans[r["id"]] for r in neg)
    return k, len(pos), f, len(neg)


def score(a):
    truth = json.loads(Path(a.truth).read_text())
    for d in a.runs:
        ans, rows = load_run(d, truth); meta = json.loads((Path(d) / "meta.json").read_text())
        errs = sum(1 for l in (Path(d) / "answers.jsonl").read_text().splitlines() if json.loads(l).get("error"))
        k, n, f, m = rates(rows, ans)
        print(f"== {Path(d).name} model {meta['model']} think {meta['think']}: {len(rows)} scored, {errs} error rows")
        print(f"   caught {k}/{n} = {k / max(n, 1):.3f} (95% {wilson(k, n)[0]:.2f}-{wilson(k, n)[1]:.2f})   false fail {f}/{m} = {f / max(m, 1):.3f} (95% {wilson(f, m)[0]:.2f}-{wilson(f, m)[1]:.2f})   J {k / max(n, 1) - f / max(m, 1):+.3f}")
        for field in ("style", "gate"):
            parts = []
            for v in sorted({r[field] for r in rows}):
                g = [r for r in rows if r[field] == v]; kk, nn, ff, mm = rates(g, ans)
                parts.append(f"{v} {kk}/{nn}" + (f" ff {ff}/{mm}" if mm else ""))
            print(f"   by {field}: " + "; ".join(parts))
        recs = [json.loads(l) for l in (Path(d) / "answers.jsonl").read_text().splitlines() if l.strip()]
        recs = [r for r in recs if not r.get("error")]; tk = sorted(r["tokens"] for r in recs if r.get("tokens")); sc = sorted(r["secs"] for r in recs)
        rt = sorted(r["reasoning_tokens"] for r in recs if r.get("reasoning_tokens"))
        if sc:
            print(f"   per image: median {sc[len(sc) // 2]:.0f} s (max {sc[-1]:.0f} s)" + (f", completion tokens median {tk[len(tk) // 2]} (max {tk[-1]})" if tk else "") + (f", reasoning tokens median {rt[len(rt) // 2]} (max {rt[-1]})" if rt else ""))
        real = [r for r in rows if r["defect"] and not r["plant"]]
        print(f"   real-defect renders {sum(ans[r['id']] for r in real)}/{len(real)}; plants {sum(ans[r['id']] for r in rows if r['plant'])}/{sum(r['plant'] for r in rows)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sets"); s.add_argument("--home", required=True); s.add_argument("--out", required=True)
    r = sub.add_parser("run"); r.add_argument("--jobs", required=True); r.add_argument("--out", required=True); r.add_argument("--url", required=True); r.add_argument("--model", required=True)
    r.add_argument("--key-env"); g = r.add_mutually_exclusive_group(); g.add_argument("--think", action="store_true"); g.add_argument("--nothink", action="store_true")
    r.add_argument("--truth", help="truth.json (needed for --stop-below)"); r.add_argument("--stop-below", type=float, help="stop once caught is below this rate after --stop-after answered items (best same-mode caught minus 0.15)"); r.add_argument("--stop-after", type=int, default=30)
    r.add_argument("--generic", action="store_true", help="the broad-set prompt (any subject, not only characters)")
    r.add_argument("--workers", type=int, default=4); r.add_argument("--side", type=int, default=640); r.add_argument("--max-tokens", type=int, default=6000); r.add_argument("--timeout", type=int, default=1200); r.add_argument("--limit", type=int, default=0)
    n = sub.add_parser("newset"); n.add_argument("--home", required=True); n.add_argument("--out", required=True); n.add_argument("--labels", default="labels_claude_r12.jsonl")
    c = sub.add_parser("score"); c.add_argument("runs", nargs="+"); c.add_argument("--truth", required=True)
    a = ap.parse_args(); {"sets": sets, "newset": newset, "run": run, "score": score}[a.cmd](a)
