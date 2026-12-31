"""Markdown tables for the generate block from finished bench runs.

    python report.py --tune DIR [DIR...] [--held DIR [DIR...]] [--compose]

Each DIR is a bench output folder (`results.jsonl`, `summary.json`). Tuning runs and held-out runs are separate folders; the
report never mixes the two splits. Per recipe and style it prints the single-seed rate (first seed only) and the within-seeds rate
(any of the seeds), the failing checks on first-seed rows (failure kinds), the median render seconds per image, the tune-to-held
gap, and the check validation of each run. `--compose` adds the default per style and licence class: the commercial recipe with
the best tuning rates, replacing the baseline (`klein`) only when it gains at least `GAIN` (and `MIN_BRIEFS` briefs) on the
single-seed or within-seeds rate and loses nothing on the other; recipes of the non-commercial class are listed as opt-in facts, never defaults.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gbriefs  # noqa: E402

BASELINE = "klein"
GAIN = 0.10
BARS = {"single": 0.70, "within": 0.95}  # the harness `model` rule (suite.RULE)
FLOOR = 0.75  # group floor on the within-seeds rate
MIN_BRIEFS = 2  # and the gain is at least this many briefs: with three or four briefs per group one brief is 0.25 to 0.33, which is noise
ORDER = ("klein", "klein_exp", "klein_tuned", "klein_retry", "klein_tretry", "klein_t1", "klein_t2", "klein_px8", "klein_px16", "klein_base", "sdxl", "sdxl_neg", "sdxl_px8",
         "zimage", "zimage_tuned")  # tie-break
GLOBAL_CANDIDATES = ("klein", "klein_exp", "klein_tuned", "klein_retry", "klein_tretry")  # plain engine recipes that run on every brief
ARM_ONLY = ("klein_ref",)  # the reference arm: its own table, never a candidate default
NON_COMMERCIAL = ("klein9b", "anime", "anime_mecha")  # recipes whose weights forbid commercial use (suite.RECIPES `class`)
MODEL_ROWS = lambda r: r.get("engine") not in ("zplants", "zlearned") and r.get("expect") == "pass" and not r.get("skip")


def load(dirs) -> list[dict]:
    """Result rows; each carries `_advisory`, the checks that run demoted to advisory (they do not decide the row)."""
    rows = []
    for d in dirs:
        adv = set(json.loads((Path(d) / "summary.json").read_text()).get("decision", {}).get("advisory", []))
        for line in (Path(d) / "results.jsonl").read_text().split("\n"):
            if not line.strip():
                continue
            r = json.loads(line)
            r["_dir"] = str(d)
            r["_advisory"] = sorted(adv)
            rows.append(r)
    return rows


def grp(r: dict, dim: str):
    """A row's group of dimension `dim` (style and subject sit on the row, the other variables under `vars`)."""
    return r[dim] if dim in r else (r.get("vars") or {}).get(dim)


def rates(rows: list[dict], dim: str = "style") -> dict:
    """{(engine, group): {'n', 'single', 'within'}} over model rows (group = the row's `dim`): single = first seed, within = any seed."""
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if MODEL_ROWS(r):
            by[(r["engine"], grp(r, dim))][r["case"]].append(r)
    out = {}
    for key, cases in by.items():
        first = [next((x for x in rs if not x.get("retry")), None) for rs in cases.values()]
        first = [x for x in first if x is not None]
        single = sum(bool(x["pass"]) for x in first)
        within = sum(any(x["pass"] for x in rs) for rs in cases.values())
        out[key] = {"n": len(cases), "single": single, "within": within}
    return out


def pooled(r: dict, engine: str, styles=None) -> dict:
    """Sum over the groups of `styles` (any group dimension) or over every group when None."""
    keys = [k for k in r if k[0] == engine and (styles is None or k[1] in styles)]
    n = sum(r[k]["n"] for k in keys)
    return {"n": n, "single": sum(r[k]["single"] for k in keys), "within": sum(r[k]["within"] for k in keys)}


def frac(a: int, n: int) -> str:
    return f"{a / n:.2f}" if n else "-"


def failure_kinds(rows: list[dict], engine: str) -> dict:
    """Checks that failed on first-seed rows of an engine, with the number of rows."""
    bad = defaultdict(int)
    errors = 0
    for r in rows:
        if r.get("engine") != engine or not MODEL_ROWS(r) or r.get("retry"):
            continue
        if r.get("error"):
            errors += 1
        for c in r["checks"]:
            if not c["pass"] and c["name"] not in r["_advisory"]:
                bad[c["name"]] += 1
    if errors:
        bad["(render error)"] = errors
    return dict(sorted(bad.items(), key=lambda kv: -kv[1]))


def seconds(rows: list[dict], engine: str):
    s = [r["seconds"] for r in rows if r.get("engine") == engine and MODEL_ROWS(r) and isinstance(r.get("seconds"), (int, float))
         and r["seconds"] > 0]
    return (round(statistics.median(s), 1), len(s)) if s else (None, 0)


def seconds_p25(rows: list[dict], engine: str):
    s = sorted(r["seconds"] for r in rows if r.get("engine") == engine and MODEL_ROWS(r) and isinstance(r.get("seconds"), (int, float))
               and r["seconds"] > 0)
    return round(s[len(s) // 4], 1) if s else None


def table(r: dict, engines: list[str], styles=gbriefs.STYLES, label: str = "Style") -> list[str]:
    head = f"| {label} | " + " | ".join(f"{e} single / within" for e in engines) + " |"
    lines = [head, "|---|" + "---|" * len(engines)]
    for st in styles:
        cells = []
        for e in engines:
            v = r.get((e, st))
            cells.append(f"{frac(v['single'], v['n'])} / {frac(v['within'], v['n'])} (n={v['n']})" if v else "-")
        lines.append(f"| {st} | " + " | ".join(cells) + " |")
    cells = []
    for e in engines:
        p = pooled(r, e, list(styles))
        cells.append(f"{frac(p['single'], p['n'])} / {frac(p['within'], p['n'])} (n={p['n']})" if p["n"] else "-")
    lines.append(f"| {'all' if len(list(styles)) in (len(gbriefs.STYLES), len(gbriefs.SUBJECTS)) else 'all listed'} | " + " | ".join(cells) + " |")
    return lines


def default_rows(rows: list[dict], pick: dict) -> list[dict]:
    """Model rows of the recipe each style defaults to, relabelled engine `default` (to tabulate the composite by another dimension)."""
    return [{**r, "engine": "default"} for r in rows if MODEL_ROWS(r) and r["engine"] == pick.get(r["style"])]


def taxonomy_section() -> list[str]:
    t = gbriefs.TAXONOMY
    out = ["## Taxonomy and source counts", "",
           f"Derived from {t['prompts']} Civitai prompts with {t['reaction_total']} reactions ({t['source']}). A prompt can match several "
           "groups. Share = mean of image share and reaction-weight share among matched prompts, lifted to a floor for game-asset "
           "groups the survey under-counts, then renormalised. Briefs per group follow the share.", ""]
    for part, dim, label in (("styles", "style", "Style group"), ("subjects", "subject", "Subject group")):
        out += [f"| {label} | Prompts | Reactions | Share | Game need | Tune briefs | Held briefs |", "|---|---|---|---|---|---|---|"]
        for k, v in sorted(t[part].items(), key=lambda kv: -kv[1]["share"]):
            n = {p: sum(b[dim] == k for b in gbriefs.briefs(p)) for p in ("tune", "held")}
            out.append(f"| {k} | {v['images']} | {v['weight']} | {v['share']:.3f} | {v['game_need'] or '-'} | {n['tune']} | {n['held']} |")
        out.append("")
    out += ["| Gap cluster | Gap-corpus clusters | Popularity | Styles | Subjects | Tune briefs | Held briefs |", "|---|---|---|---|---|---|---|"]
    for k, v in t["gap_clusters"].items():
        n = {p: sum(b.get("cluster") == k for b in gbriefs.briefs(p)) for p in ("tune", "held")}
        out.append(f"| {k} | {v['corpus_clusters']} | {v['popularity']:.3f} | {', '.join(v['styles'])} | {', '.join(v['subjects'])} | {n['tune']} | {n['held']} |")
    out.append("")
    return out


def group_failures(rows: list[dict], pick: dict, dim: str, groups, top: int = 3) -> list[str]:
    """Deciding checks that failed on first-seed rows of each style's default recipe, by group of `dim`."""
    bad = defaultdict(lambda: defaultdict(int))
    n = defaultdict(int)
    for r in rows:
        if r.get("engine") != pick.get(r["style"]) or not MODEL_ROWS(r) or r.get("retry"):
            continue
        n[grp(r, dim)] += 1
        for c in r["checks"]:
            if not c["pass"] and c["name"] not in r["_advisory"]:
                bad[grp(r, dim)][c["name"]] += 1
    out = []
    for g in groups:
        if n[g]:
            top_kinds = ", ".join(f"{k} {v}" for k, v in sorted(bad[g].items(), key=lambda kv: -kv[1])[:top]) or "none"
            out.append(f"- {g} (n={n[g]}): {top_kinds}")
    return out


def validation(dirs, label) -> list[str]:
    lines = [f"### Check validation, {label}", "", "| Run | Check | Planted caught | Clean false fails | Decides |", "|---|---|---|---|---|"]
    for d in dirs:
        s = json.loads((Path(d) / "summary.json").read_text())
        for name, v in s["check_validation"].items():
            if v["planted"] or v["clean"]:
                lines.append(f"| {Path(d).name} | {name} | {v['caught']}/{v['planted']} | {v['clean_fails']}/{v['clean']} | "
                             f"{'advisory' if v.get('advisory') else 'yes'} |")
    return lines + [""]


def global_pick(tune: dict, engines: list[str]) -> str:
    """The commercial recipe with the best pooled tuning rates (within first, then single) among those that ran on every brief; it is the
    baseline the per-style rule compares against, and a tie keeps the earlier of `ORDER`. A recipe replaces `klein` only by `GAIN`."""
    full = max((pooled(tune, e)["n"] for e in engines), default=0)
    rate = lambda e: (pooled(tune, e)["within"] / full, pooled(tune, e)["single"] / full)
    best = BASELINE
    for e in sorted((e for e in engines if e in GLOBAL_CANDIDATES and pooled(tune, e)["n"] == full), key=lambda e: ORDER.index(e) if e in ORDER else 99):
        if e != BASELINE and (rate(e)[0] - rate(best)[0] >= GAIN / 2 or rate(e)[1] - rate(best)[1] >= GAIN) and rate(e) > rate(best):
            best = e
    return best


def choose(tune: dict, engines: list[str], nc: dict | None = None, baseline: str = BASELINE) -> dict:
    """Default recipe per style. Commercial class (`nc` None): the best commercial recipe over the baseline. Non-commercial class
    (`nc` = the commercial picks): the best non-commercial recipe over the commercial pick, else that pick itself."""
    pick = {}
    for st in gbriefs.STYLES:
        start = (nc or {}).get(st, baseline)
        base = tune.get((start, st))
        best, best_key = start, None
        for e in engines:
            v = tune.get((e, st))
            if not v or e == start or (e in NON_COMMERCIAL) != (nc is not None) or not base:
                continue
            ds, dw = v["single"] - base["single"], v["within"] - base["within"]
            gs, gw = ds / v["n"], dw / v["n"]
            if ((gs >= GAIN and ds >= MIN_BRIEFS and dw >= 0) or (gw >= GAIN and dw >= MIN_BRIEFS and ds >= 0)):
                key = (gw, gs, -ORDER.index(e) if e in ORDER else -99)
                if best_key is None or key > best_key:
                    best, best_key = e, key
        pick[st] = best
    return pick


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune", nargs="+", required=True)
    ap.add_argument("--held", nargs="*", default=[])
    ap.add_argument("--held1", nargs="*", default=[], help="finished runs on round 1's held briefs (tag=held1): the same-briefs comparison")
    ap.add_argument("--ref", nargs="*", default=[], help="finished runs of the reference arm (tag=ref)")
    ap.add_argument("--compose", action="store_true")
    a = ap.parse_args(argv)
    tune_rows, held_rows, held1_rows = load(a.tune), load(a.held), load(a.held1)
    tune, held, held1 = rates(tune_rows), rates(held_rows), rates(held1_rows)
    t_engines = sorted({k[0] for k in tune} - set(ARM_ONLY), key=lambda e: (e in NON_COMMERCIAL, e))
    h_engines = sorted({k[0] for k in held} - set(ARM_ONLY), key=lambda e: (e in NON_COMMERCIAL, e))
    out = ["# generate: pass rates by style group", "", gbriefs.SPLIT_NOTE, "",
           "Single seed = first seed only; within = any of the seeds (17, 29, 41, 53). A row passes when every deciding check passes.", ""]
    out += taxonomy_section()
    out += ["## Tuning briefs (recipes chosen here)", ""] + table(tune, t_engines) + [""]
    out += ["### Tuning briefs by subject group", ""] + table(rates(tune_rows, "subject"), t_engines, gbriefs.SUBJECTS, "Subject") + [""]
    out += ["### Tuning briefs by gap cluster", ""] + table(rates(tune_rows, "cluster"), t_engines, tuple(gbriefs.CLUSTER_NOUNS), "Cluster") + [""]
    if held:
        out += ["## Held-out briefs (never used to choose)", ""] + table(held, h_engines) + [""]
        out += ["### Held-out briefs by subject group", ""] + table(rates(held_rows, "subject"), h_engines, gbriefs.SUBJECTS, "Subject") + [""]
        out += ["### Held-out briefs by gap cluster", ""] + table(rates(held_rows, "cluster"), h_engines, tuple(gbriefs.CLUSTER_NOUNS), "Cluster") + [""]
    if held1:
        h1 = sorted({k[0] for k in held1} - set(ARM_ONLY), key=lambda e: (e in NON_COMMERCIAL, e))
        out += ["## Round 1's held-out briefs, scored again (same briefs, round-2 judge)", "",
                "The 126 briefs of round 1's held-out set (20 style groups, 14 subject groups). Round 1 reported klein 0.81 single / 0.87 within, "
                "the default composite 0.84 / 0.90, under its own judge (the 20-class style model, no text reading). These rows use the round-2 "
                "judge, so the like-for-like comparison is between recipes in the same table.", ""]
        out += table(held1, h1) + [""]
        out += ["### Round 1 held briefs by subject group", ""] + table(rates(held1_rows, "subject"), h1, [s for s in gbriefs.SUBJECTS if any(k[1] == s for k in rates(held1_rows, "subject"))], "Subject") + [""]
    out += ["## Failure kinds on first-seed rows (checks that failed)", ""]
    for label, rows, engines in (("tune", tune_rows, t_engines), ("held", held_rows, h_engines)):
        for e in engines:
            fk = failure_kinds(rows, e)
            if fk:
                out.append(f"- {label} {e}: " + ", ".join(f"{k} {v}" for k, v in list(fk.items())[:8]))
    out += ["", "## Seconds per image (median step time with the quarter-fastest in brackets; the GPU and the model disk are shared, so the "
            "median includes queue waits and model loads, and the bracket is closer to an idle machine)", ""]
    for label, rows, engines in (("tune", tune_rows, t_engines), ("held", held_rows, h_engines)):
        for e in engines:
            sec, n = seconds(rows, e)
            if sec is not None:
                out.append(f"- {label} {e}: {sec} s [{seconds_p25(rows, e)} s] (n={n})")
    if a.compose:
        base = global_pick(tune, t_engines)
        pick = choose(tune, t_engines, baseline=base)
        out += ["", "## Default per style (commercial class)", "",
                f"The global default is `{base}`: among the plain commercial recipes that ran on every tuning brief it has the best pooled tuning "
                f"rates (it replaces `{BASELINE}` only on a gain of {GAIN / 2:.2f} within seeds or {GAIN:.2f} single). Another commercial recipe "
                f"replaces it for a style only when it gains at least {GAIN:.2f} (and {MIN_BRIEFS} briefs) on the tuning single-seed or "
                "within-seeds rate and loses nothing on the other.", "",
                f"| Style | Default | Tune single / within | Held single / within | `{BASELINE}` held single / within | Group floor (held within >= 0.75) |",
                "|---|---|---|---|---|---|"]
        for st in gbriefs.STYLES:
            e = pick[st]
            tv, hv, bv = tune.get((e, st)), held.get((e, st)), held.get((BASELINE, st))
            f = lambda v: f"{frac(v['single'], v['n'])} / {frac(v['within'], v['n'])} (n={v['n']})" if v else "-"
            floor = "-" if not hv else ("met" if hv["within"] / hv["n"] >= FLOOR else "below")
            out.append(f"| {st} | {e} | {f(tv)} | {f(hv)} | {f(bv)} | {floor} |")
        # composite and gap
        sel_t = {"n": 0, "single": 0, "within": 0}
        sel_h = {"n": 0, "single": 0, "within": 0}
        for st, e in pick.items():
            for acc, src in ((sel_t, tune), (sel_h, held)):
                v = src.get((e, st))
                if v:
                    for k in acc:
                        acc[k] += v[k]
        out += ["", f"Composite of the defaults: tune single {frac(sel_t['single'], sel_t['n'])}, within {frac(sel_t['within'], sel_t['n'])} "
                    f"(n={sel_t['n']}); held single {frac(sel_h['single'], sel_h['n'])}, within {frac(sel_h['within'], sel_h['n'])} (n={sel_h['n']}). "
                    f"Bars: single >= {BARS['single']:.2f}, within >= {BARS['within']:.2f}"
                    + (f"; held {'meets' if sel_h['single'] / sel_h['n'] >= BARS['single'] else 'misses'} the single bar and "
                       f"{'meets' if sel_h['within'] / sel_h['n'] >= BARS['within'] else 'misses'} the within bar." if sel_h["n"] else "."), ""]
        for label, rows in (("Tuning", tune_rows), ("Held-out", held_rows)):
            if rows:
                d = rates(default_rows(rows, pick), "subject")
                out += [f"### {label} rate of the defaults by subject group", ""] + table(d, ["default"], gbriefs.SUBJECTS, "Subject") + [""]
        pick_nc = choose(tune, t_engines, nc=pick, baseline=base)
        out += ["### Non-commercial class defaults (opt-in)", "",
                "Chosen on the tuning briefs by the same rule against the commercial default of each style; a style without a gain keeps its commercial default.", "",
                "| Style | Non-commercial default | Tune single / within | Held single / within |", "|---|---|---|---|"]
        for st in gbriefs.STYLES:
            e = pick_nc[st]
            f = lambda v: f"{frac(v['single'], v['n'])} / {frac(v['within'], v['n'])} (n={v['n']})" if v else "-"
            out.append(f"| {st} | {e} | {f(tune.get((e, st)))} | {f(held.get((e, st)))} |")
        out.append("")
        if held_rows:
            out += ["### Held-out failure kinds of the defaults (deciding checks, first seed)", "", "By subject group:", ""]
            out += group_failures(held_rows, pick, "subject", gbriefs.SUBJECTS) + ["", "By style group:", ""]
            out += group_failures(held_rows, pick, "style", gbriefs.STYLES) + [""]
        nc = [e for e in h_engines if e in NON_COMMERCIAL]
        if nc:
            out += ["### Non-commercial recipes (opt-in facts, never defaults)", ""]
            for e in nc:
                p = pooled(held, e)
                out.append(f"- {e}: held single {frac(p['single'], p['n'])}, within {frac(p['within'], p['n'])} (n={p['n']})")
            out.append("")
    if a.ref:
        ref_rows = load(a.ref)
        ref = rates(ref_rows)
        out += ["", "## Reference arm (klein with `references`: draw the same subject again)", "",
                "The reference is a passing render of a tuning brief; the reading that decides beyond the pixel checks is the SigLIP reference match.", ""]
        out += table(ref, ["klein_ref"], styles=gbriefs.STYLES)
        fk = failure_kinds(ref_rows, "klein_ref")
        out += ["", "Failure kinds: " + (", ".join(f"{k} {v}" for k, v in list(fk.items())[:8]) or "none")]
        sec, n = seconds(ref_rows, "klein_ref")
        out += [f"Seconds per image: {sec} (n={n})", ""] + validation(a.ref, "reference arm")
    out += [""] + validation(a.tune, "tune") + (validation(a.held, "held-out") if a.held else [])
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
