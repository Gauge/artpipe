"""Engine study tables from a bench run's results.jsonl: per style and engine, the pass rate on the deciding checks,
the checks that failed, and the known-answer gain over Lanczos (PSNR and VGG feature distance to the original).

    python eval/artpipe/blocks/upscale/report.py OUT_DIR [--ship]    # prints markdown; reads OUT_DIR/results.jsonl

The default engine per style is the study's rule (docs/dev/blocks/upscale.md): the cheapest engine that passes.
Lanczos is the baseline. A learned engine replaces it for a style only when it passes the deciding checks on at
least QUALIFY of that style's items AND gains on the known answer: median PSNR gain of at least GAIN_PSNR dB, median
VGG distance ratio to Lanczos of at most GAIN_VGG, and closer than Lanczos on both for at least WIN_SHARE of items.
The three gain constants are tunable; they are the price of choosing the slower engine.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

QUALIFY, GAIN_PSNR, GAIN_VGG, WIN_SHARE = 0.95, 0.25, 0.90, 0.60
ENGINES = ("lanczos", "bicubic", "nearest", "esrgan", "esrgan_anchor", "hfa2k", "animesharp", "hfa2k_tiled",
           "esrgan_tiled", "esrgan_tiled_raw", "esrgan_tiled_tight")
LEARNED = ("esrgan_anchor", "hfa2k", "animesharp", "esrgan")
# A default must be safe for any project: weights that allow commercial use. Others stay opt-in (docs/artpipe/LICENSES.md).
COMMERCIAL_OK = {"esrgan_anchor": True, "esrgan": True, "hfa2k": True, "animesharp": False}
ADVISORY = {"psnr_truth", "ssim_truth", "wrap_step", "ring_src", "truth_psnr_gain", "truth_vgg_ratio", "vgg_truth"}


def load(out):
    rows = [json.loads(line) for line in (Path(out) / "results.jsonl").read_text().splitlines()]
    return [r for r in rows if r["expect"] == "pass" and r.get("role") != "control" and not r.get("skip")]


def value(row, name):
    for c in row["checks"]:
        if c["name"] == name:
            return c["value"]
    return None


def table(rows, key, kinds=None):
    """{(group, engine): {n, pass, fails: Counter, sharp, psnr, ssim, gain, ratio, win: [..]}}"""
    out = defaultdict(lambda: {"n": 0, "pass": 0, "fails": defaultdict(int), "sharp": [], "psnr": [], "ssim": [],
                               "gain": [], "ratio": [], "win": []})
    for r in rows:
        if kinds and r["vars"]["kind"] not in kinds:
            continue
        cell = out[(r["vars"][key] if key in r["vars"] else r.get(key), r["engine"])]
        cell["n"] += 1
        cell["pass"] += bool(r["pass"])
        for c in r["checks"]:
            if not c["pass"] and c["name"] not in ADVISORY:
                cell["fails"][c["name"]] += 1
        for name, slot in (("sharpness_ratio", "sharp"), ("psnr_truth", "psnr"), ("ssim_truth", "ssim"),
                           ("truth_psnr_gain", "gain"), ("truth_vgg_ratio", "ratio")):
            v = value(r, name)
            if v is not None:
                cell[slot].append(v)
        g, v = value(r, "truth_psnr_gain"), value(r, "truth_vgg_ratio")
        if g is not None and v is not None:
            cell["win"].append(g >= 0 and v <= 1.0)
    return out


def _med(x):
    return f"{median(x):.3f}" if x else "-"


def markdown(rows):
    lines = []
    for key, title, kinds in (("style", "By style, opaque and cutout images", ("photo", "alpha")),
                              ("style", "By style, native pixel-art sprites", ("sprite",)),
                              ("scale", "By scale, opaque and cutout images", ("photo", "alpha")),
                              ("kind", "By input kind", None)):
        t = table(rows, key, kinds)
        groups = sorted({g for g, _ in t})
        engines = [e for e in ENGINES if any(e == k[1] for k in t)]
        lines += [f"### Pass rate: {title}", "", "| Group | " + " | ".join(engines) + " |", "|---|" + "---|" * len(engines)]
        for g in groups:
            cells = []
            for e in engines:
                c = t.get((g, e))
                cells.append("-" if not c else f"{c['pass']}/{c['n']} ({c['pass'] / c['n']:.2f})")
            lines.append(f"| {g} | " + " | ".join(cells) + " |")
        lines.append("")
    t = table(rows, "style", ("photo", "alpha"))
    styles = sorted({g for g, _ in t if g != "synthetic"})
    for what, slot, fmt in (("Median PSNR gain over Lanczos on the known answer (dB, higher is better)", "gain", "{:+.2f}"),
                            ("Median VGG feature distance to the original, as a ratio of Lanczos's (lower is better)", "ratio", "{:.3f}"),
                            ("Share of items closer to the original than Lanczos on both PSNR and VGG distance", "win", "{:.2f}")):
        engines = [e for e in LEARNED + ("bicubic",) if any(e == k[1] for k in t)]
        lines += [f"### {what}, by style", "", "| Style | " + " | ".join(engines) + " |", "|---|" + "---|" * len(engines)]
        for g in styles:
            cells = []
            for e in engines:
                c = t.get((g, e))
                if not c or not c[slot]:
                    cells.append("-")
                else:
                    v = (sum(c[slot]) / len(c[slot])) if slot == "win" else median(c[slot])
                    cells.append(fmt.format(v))
            lines.append(f"| {g} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += ["### Failed checks and advisory facts, opaque and cutout images (without synthetic), by engine", "",
              "| Engine | Rows | Pass | Failed checks | Median sharpness ratio | Median PSNR | Median SSIM |", "|---|---|---|---|---|---|---|"]
    for e in ENGINES:
        cells = [c for (g, en), c in t.items() if en == e and g != "synthetic"]
        if not cells:
            continue
        n, p = sum(c["n"] for c in cells), sum(c["pass"] for c in cells)
        fails = defaultdict(int)
        for c in cells:
            for k, v in c["fails"].items():
                fails[k] += v
        sh, ps, ss = (sum((c[k] for c in cells), []) for k in ("sharp", "psnr", "ssim"))
        lines.append(f"| {e} | {n} | {p / n:.2f} | " + ", ".join(f"{k} {v}" for k, v in sorted(fails.items(), key=lambda kv: -kv[1])) +
                     f" | {_med(sh)} | {_med(ps)} | {_med(ss)} |")
    return "\n".join(lines) + "\n"


def choose(rows):
    """Study rule -> {style: {"engine", "learned_best"}} for opaque and cutout images: the cheapest engine that
    passes and, for a learned engine, gains on the known answer and allows commercial use. `learned_best` is the
    closest learned engine to the original per style whatever its licence, as an opt-in."""
    t = table(rows, "style", ("photo", "alpha"))
    chosen = {}
    for style in sorted({g for g, _ in t if g != "synthetic"}):
        best, optin = None, None
        for e in LEARNED:
            c = t.get((style, e))
            if not c or not c["ratio"]:
                continue
            gain, ratio = median(c["gain"]), median(c["ratio"])
            win = sum(c["win"]) / len(c["win"])
            if optin is None or ratio < optin[1]:
                optin = (e, ratio, gain)
            if (COMMERCIAL_OK[e] and c["pass"] / c["n"] >= QUALIFY and gain >= GAIN_PSNR and ratio <= GAIN_VGG
                    and win >= WIN_SHARE):
                if best is None or ratio < best[1]:
                    best = (e, ratio)
        chosen[style] = {"engine": best[0] if best else "lanczos",
                         "learned_best": {"engine": optin[0], "vgg_ratio": round(optin[1], 3), "psnr_gain": round(optin[2], 2)} if optin else None}
    return chosen


if __name__ == "__main__":
    rows = load(sys.argv[1])
    print(markdown(rows))
    print("Study rule:", json.dumps(choose(rows)))
