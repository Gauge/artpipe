"""Assemble the gap tables (markdown) from the corpus analysis files.

    python gap_report.py [--root DIR] > tables.md

Reads clusters.json, cluster_names.json, cluster_meta.json, repro_scores.json, diag_rows.json, diag_summary.json,
select_summary.json under the corpus root. Prints sections 'coverage', 'repro', 'gaps', 'diag' as markdown tables.
Ranking: gap score = popularity weight share x shortfall; shortfall is the mean of the reproduction shortfall (our render's
closeness to the original against what a same-cluster peer gives) and the coverage deficit (how far our generate-bench renders
sit from the cluster, against a random draw of corpus images), when both exist.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import numpy as np

import gap_embed


def load(root: Path, name: str, default=None):
    p = root / name
    return json.loads(p.read_text()) if p.is_file() else default


def uses_lora(r: dict) -> bool:
    import re
    m = r["meta"]
    res = (m.get("resources") or []) + (m.get("civitaiResources") or [])
    return bool(re.search(r"<lora:", r["prompt"], re.I)) or any(
        isinstance(x, dict) and str(x.get("type", "")).lower() in ("lora", "lycoris") for x in res) or any(
        str(k).startswith("lora:") for k in (m.get("hashes") or {}))


def cluster_meta(root: Path) -> dict:
    """Per cluster: images and how many used a LoRA (prompt tag, resource list or hash entry)."""
    assign = load(root, "assign.json")
    lab = dict(zip(assign["ids"], assign["label"]))
    out: dict = defaultdict(lambda: {"n": 0, "lora": 0})
    for line in (root / "corpus.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["id"] in lab:
            o = out[str(lab[r["id"]])]
            o["n"] += 1
            o["lora"] += int(uses_lora(r))
    return out


def corpus_facts(root: Path) -> str:
    """Markdown lines on how much of each liked image a prompt-only reproduction can carry."""
    import re
    rows = [json.loads(line) for line in (root / "corpus.jsonl").read_text().splitlines()]
    rows = [r for r in rows if r.get("tier", "liked") == "liked"]
    n = len(rows)

    def meta_has(r, pat):
        return any(re.search(pat, str(k), re.I) for k in r["meta"] if k != "comfy")

    lora = sum(uses_lora(r) for r in rows)
    hires = sum(meta_has(r, r"hires|upscal|adetailer|denois") for r in rows)
    steps = sum(bool(r["meta"].get("steps")) for r in rows)
    cfg = sum(bool(r["meta"].get("cfgScale")) for r in rows)
    samp = sum(bool(r["meta"].get("sampler")) for r in rows)
    neg = sum(bool(r["negative"]) for r in rows)
    comfy = sum(bool(r["meta"].get("comfy")) or bool(r["meta"].get("comfy_dropped")) for r in rows)
    fam = defaultdict(lambda: [0, 0])
    for r in rows:
        fam[r["family"]][0] += 1
        fam[r["family"]][1] += uses_lora(r)
    lines = [f"- {n} liked-tier images. Prompt present: 100%. Steps {steps*100//n}%, CFG {cfg*100//n}%, sampler {samp*100//n}%, negative prompt {neg*100//n}%.",
             f"- A LoRA in the recipe: {lora*100//n}%. A hires, upscale, ADetailer or denoise setting: {hires*100//n}%. Embedded ComfyUI graph: {comfy*100//n}%.",
             "- LoRA share by family (families with 40+ images): " + ", ".join(
                 f"{f} {v[1]*100//v[0]}%" for f, v in sorted(fam.items(), key=lambda kv: -kv[1][0]) if v[0] >= 40)]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=gap_embed.DEFAULT_ROOT)
    a = ap.parse_args()
    root = Path(a.root)
    cl = load(root, "clusters.json")
    names = load(root, "cluster_names.json", {})
    meta = cluster_meta(root)
    rep = load(root, "repro_scores.json", {"rows": []})["rows"]
    k = {c["cluster"]: c for c in cl["clusters"]}
    by_c: dict[int, list] = defaultdict(list)
    for r in rep:
        by_c[r["cluster"]].append(r)
    max_def = max(max(0.0, (c["ref_nn_median"] or 0) - c["cov_by_group"]["generate_bench"]) for c in k.values() if c["n"] >= 8) or 1.0
    table = []
    for cid, c in k.items():
        if c["n"] < 8:  # too few images for a stable median
            continue
        cov_def = max(0.0, (c["ref_nn_median"] or 0) - c["cov_by_group"]["generate_bench"]) / max_def
        rs = [r["shortfall"] for r in by_c.get(cid, []) if r["shortfall"] is not None]
        rep_sf = float(np.mean(rs)) if len(rs) >= 2 else None
        parts = [x for x in (rep_sf, cov_def) if x is not None]
        sf = float(np.mean(parts))
        table.append({"cluster": cid, "name": names.get(str(cid), ""), "n": c["n"], "pop": c["weight_share"], "cov_def": cov_def,
                      "repro_n": len(rs), "repro_sf": rep_sf, "shortfall": sf, "score": c["weight_share"] * sf,
                      "lora": (meta.get(str(cid)) or {}).get("lora", 0) / max(c["n"], 1), "heavy": c["heavy_ids"][:3]})
    print("## facts\n")
    print(corpus_facts(root))
    print("\n## coverage\n")
    print("| # | cluster (named from contact sheets) | images | popularity share | NN-sim: random corpus draw | generate bench | validation sets | Civitai-derived refs | LoRA share |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for c in sorted(cl["clusters"], key=lambda c: -c["weight_share"]):
        g = c["cov_by_group"]
        print(f"| {c['cluster']} | {names.get(str(c['cluster']), '')}{' (small: unreliable)' if c['n'] < 8 else ''} | {c['n']} | {c['weight_share']*100:.1f}% | {(c['ref_nn_median'] or float('nan')):.3f} | "
              f"{g['generate_bench']:.3f} | {g['validation']:.3f} | {g['civitai_refs']:.3f} | {(meta.get(str(c['cluster'])) or {}).get('lora', 0) / c['n'] * 100:.0f}% |")
    print("\n## repro\n")
    if rep:
        def agg(rows):
            return (len(rows), np.median([r["sim"] for r in rows]), np.mean([r["shortfall"] for r in rows if r["shortfall"] is not None]),
                    np.mean([r["style_agree"] for r in rows]), np.mean([r["subject_agree"] for r in rows]),
                    np.mean([r["prompt_sim_ours"] - r["prompt_sim_orig"] for r in rows]))
        print("| group | n | median SigLIP sim | mean shortfall | style agrees | subject agrees | prompt-sim (ours - original) |")
        print("|---|---:|---:|---:|---:|---:|---:|")
        print("| all | %d | %.3f | %.2f | %.0f%% | %.0f%% | %+.3f |" % (agg(rep)[:3] + (agg(rep)[3] * 100, agg(rep)[4] * 100, agg(rep)[5])))
        for key, lab in (("engine", "engine"), ("uses_lora", "uses a LoRA"), ("family", "family")):
            groups = defaultdict(list)
            for r in rep:
                groups[str(r[key])].append(r)
            for gname, rows in sorted(groups.items(), key=lambda kv: -len(kv[1])):
                if len(rows) < 4:
                    continue
                n, s, sf, st, su, pp = agg(rows)
                print(f"| {lab}: {gname} | {n} | {s:.3f} | {sf:.2f} | {st*100:.0f}% | {su*100:.0f}% | {pp:+.3f} |")
    print("\n## gaps\n")
    print("| rank | # | cluster | popularity | coverage deficit | repro shortfall (n) | score | examples (Civitai image ids) |")
    print("|---:|---:|---|---:|---:|---:|---:|---|")
    for i, t in enumerate(sorted(table, key=lambda t: -t["score"]), 1):
        rs = "n/a" if t["repro_sf"] is None else f"{t['repro_sf']:.2f} ({t['repro_n']})"
        print(f"| {i} | {t['cluster']} | {t['name']} | {t['pop']*100:.1f}% | {t['cov_def']:.2f} | {rs} | {t['score']*100:.2f} | "
              + ", ".join(str(x) for x in t["heavy"]) + " |")
    rows = load(root, "diag_rows.json")
    if rows:
        print("\n## diag\n")
        print("| metric | liked p2 | p50 | p98 | shipped lo..hi | below lo | above hi |")
        print("|---|---:|---:|---:|---|---:|---:|")
        ms = rows["metrics"]
        for m in sorted(ms, key=lambda m: -((ms[m]["share_below_lo"] or 0) + (ms[m]["share_above_hi"] or 0)))[:16]:
            e = ms[m]
            print(f"| {m} | {e['liked']['p2']} | {e['liked']['p50']} | {e['liked']['p98']} | {e['shipped_all']['lo']}..{e['shipped_all']['hi']} | "
                  f"{(e['share_below_lo'] or 0)*100:.1f}% | {(e['share_above_hi'] or 0)*100:.1f}% |")


if __name__ == "__main__":
    main()
