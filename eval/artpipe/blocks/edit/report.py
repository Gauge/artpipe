"""Tables for the edit report: one line per engine run, then per-engine group rates and the checks that fail.

    python eval/artpipe/blocks/edit/report.py OUT_DIR [OUT_DIR ...]

Each OUT_DIR is a finished bench run (`summary.json` and `results.jsonl`). Prints Markdown."""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path


def load(out: Path):
    summary = json.loads((out / "summary.json").read_text())
    rows = [json.loads(line) for line in (out / "results.jsonl").read_text().splitlines()]
    return summary, rows


def engine_of(summary, rows) -> str:
    engines = {r["engine"] for r in rows if r["engine"] != "cpu"}
    return ", ".join(sorted(engines)) or "cpu"


def rate(n, d) -> str:
    return f"{n}/{d} = {n / d:.3f}" if d else "-"


def main(dirs):
    runs = [(Path(d), *load(Path(d))) for d in dirs]
    print("| Engine | Single seed | Within seeds | Worst style | Worst subject | Decision |")
    print("|---|---|---|---|---|---|")
    for out, s, rows in runs:
        g = s["groups_within_seeds"]
        worst = {k: min(g[k].items(), key=lambda kv: kv[1]["rate"]) for k in ("style", "subject")}
        d = s["decision"]
        print(f"| {engine_of(s, rows)} | {rate(s['overall']['pass'], s['overall']['n'])} | "
              f"{rate(s['within_seeds']['pass'], s['within_seeds']['n'])} | "
              f"{worst['style'][0]} {worst['style'][1]['rate']} | {worst['subject'][0]} {worst['subject'][1]['rate']} | "
              f"{'PASS' if d['pass'] else 'FAIL'} |")
    for out, s, rows in runs:
        eng = engine_of(s, rows)
        if eng == "cpu":
            continue
        print(f"\n### {eng}\n")
        clean = [r for r in rows if r["expect"] == "pass" and r.get("role") != "control" and not r.get("skip")]
        first = [r for r in clean if not r.get("retry")]
        for key in ("style", "subject"):
            print(f"| {key} | single seed | within seeds |\n|---|---|---|")
            within = s["groups_within_seeds"][key]
            single = s["groups"][key]
            for name in sorted(within):
                print(f"| {name} | {single.get(name, {}).get('rate')} | {within[name]['rate']} |")
            print()
        for key in ("instr", "kind", "region_share", "input_mp", "size_mod16"):
            bucket = collections.defaultdict(list)
            for r in first:
                bucket[r["vars"].get(key)].append(r["pass"])
            if len(bucket) > 1:
                print(f"| {key} | single seed |\n|---|---|")
                for name, v in sorted(bucket.items(), key=lambda kv: str(kv[0])):
                    print(f"| {name} | {rate(sum(v), len(v))} |")
                print()
        fails = collections.Counter()
        advisory = set(s["decision"]["advisory"])
        for r in first:
            for c in r["checks"]:
                if not c["pass"] and c["name"] not in advisory:
                    fails[c["name"]] += 1
        if fails:
            print("Checks failed on first-seed rows: " + ", ".join(f"{k} {v}" for k, v in fails.most_common()) + f" (of {len(first)})\n")
        secs = [r["seconds"] for r in rows if r["engine"] == eng and r.get("seconds")]
        if secs:
            print(f"Render time per job (median of {len(secs)}): {sorted(secs)[len(secs) // 2]:.1f} s\n")
    print("\n### Check validation (first run)\n")
    s = runs[0][1]
    print("| Check | Planted caught | Clean false fails | Decides |\n|---|---|---|---|")
    for name, v in s["check_validation"].items():
        print(f"| {name} | {v['caught']}/{v['planted']} | {v['clean_fails']}/{v['clean']} | {'advisory' if v['advisory'] else 'yes'} |")


NON_COMMERCIAL = ("klein9b", "klein9b_masked")


def per_input(rows, engine):
    """{(case, variant): (first-seed pass, any-seed pass, style, subject)} for one engine's rows."""
    out: dict = {}
    for r in rows:
        if r["engine"] != engine or r.get("skip") or r.get("role") == "control" or r["expect"] != "pass":
            continue
        key = (r["case"], r["variant"].split("@seed")[0])
        first, anyp, style, subject = out.get(key, (False, False, r["style"], r["subject"]))
        out[key] = (first or (not r.get("retry") and r["pass"]), anyp or r["pass"], style, subject)
    return out


def compose(dirs):
    """Per-style engine table and the composite of the best commercial engine per style."""
    tables = {}
    for d in dirs:
        _, rows = load(Path(d))
        for eng in sorted({r["engine"] for r in rows} - {"cpu"}):
            tables[eng] = per_input(rows, eng)
    styles = sorted({v[2] for t in tables.values() for v in t.values()})
    print("| Style | " + " | ".join(f"{e} single / within" for e in tables) + " | Default |")
    print("|---|" + "---|" * (len(tables) + 1))
    chosen = {}
    for style in styles:
        cells, best = [], None
        for eng, t in tables.items():
            v = [x for x in t.values() if x[2] == style]
            if not v:
                cells.append("-")
                continue
            single, within = sum(x[0] for x in v) / len(v), sum(x[1] for x in v) / len(v)
            cells.append(f"{single:.2f} / {within:.2f} (n={len(v)})")
            if eng not in NON_COMMERCIAL and (best is None or (within, single) > best[0]):
                best = ((within, single), eng)
        chosen[style] = best[1] if best else None
        print(f"| {style} | " + " | ".join(cells) + f" | {chosen[style]} |")
    pooled = [x for style, eng in chosen.items() if eng for x in tables[eng].values() if x[2] == style]
    if pooled:
        n = len(pooled)
        print(f"\nComposite of the defaults: single seed {sum(x[0] for x in pooled)}/{n} = {sum(x[0] for x in pooled) / n:.3f}, "
              f"within seeds {sum(x[1] for x in pooled)}/{n} = {sum(x[1] for x in pooled) / n:.3f}")
        for subject in sorted({x[3] for x in pooled}):
            g = [x for x in pooled if x[3] == subject]
            print(f"- {subject}: single {sum(x[0] for x in g) / len(g):.3f}, within {sum(x[1] for x in g) / len(g):.3f} (n={len(g)})")


INSTRUCTION_CHECKS = ("recolour_hit", "backdrop_hit", "backdrop_flat")
ALIGNED = ("aligned_margin", "aligned_outside")


def aligned(dirs):
    """tools/artpipe/aligned_review as an advisory preservation fact, two readings (whole picture; region put back from the input):
    caught on planted preservation defects, flagged on clean controls, and agreement with the deciding checks on engine outputs.
    Nothing here decides."""
    plants, controls, outs = [], [], collections.defaultdict(list)
    for i, d in enumerate(dirs):
        _, rows = load(Path(d))
        for r in rows:
            m = {c["name"]: c["value"] > 0 for c in r["checks"] if c["name"] in ALIGNED and c["value"] is not None}
            if not m or r.get("skip") or r.get("skipped"):
                continue
            if r["engine"] == "cpu":
                if i:
                    continue  # every bench repeats the cpu rows: count them once
                if r.get("role") == "control" and r["expect"] == "pass":
                    controls.append((r["vars"]["style"], m))
                elif r["expect"] == "fail" and r.get("targets") and r["targets"] not in INSTRUCTION_CHECKS:
                    plants.append((r["vars"]["style"], m))
            elif r["expect"] == "pass" and not r.get("retry"):
                outs[r["engine"]].append((m, r["pass"]))
    head = " | ".join(f"{n} caught | {n} clean flagged" for n in ALIGNED)
    print(f"| Group | {head} |\n|---|" + "---|" * (2 * len(ALIGNED)))
    flat = lambda items, n, sel: [m.get(n, False) for st, m in items if sel(st)]
    for label, sel in [("all", lambda st: True)] + [(st, (lambda x: lambda st: st == x)(st)) for st in sorted({st for st, _ in plants + controls})]:
        cells = []
        for n in ALIGNED:
            p, c = flat(plants, n, sel), flat(controls, n, sel)
            cells += [rate(sum(p), len(p)), rate(sum(c), len(c))]
        print(f"| {label} | " + " | ".join(cells) + " |")
    print("\n| Engine output | Reading | Suspected, deciding checks pass | Suspected, deciding checks fail |\n|---|---|---|---|")
    for eng, v in sorted(outs.items()):
        for n in ALIGNED:
            ok, bad = [m.get(n, False) for m, p in v if p], [m.get(n, False) for m, p in v if not p]
            print(f"| {eng} | {n} | {rate(sum(ok), len(ok))} | {rate(sum(bad), len(bad))} |")


if __name__ == "__main__":
    if sys.argv[1] == "--aligned":
        aligned(sys.argv[2:])
    elif sys.argv[1] == "--compose":
        compose(sys.argv[2:])
    else:
        main(sys.argv[1:])
