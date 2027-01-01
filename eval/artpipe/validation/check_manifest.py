#!/usr/bin/env python3
"""Run a 2D character check over a validation manifest and report per-style rates and worst cases.

    python eval/artpipe/validation/check_manifest.py [--manifest PATH] [--out results.json]

Generic validation runner (not an ./art command). By default runs `refbrief_check.check` with
`blocking="all"` in one shared SAM 3 batch across every case in the manifest, then prints per-gate
and per-style clean false-fail rates, known-bad catch rates, worst cases, and the generality-audit
promotion verdict (separates known-bad from clean on >= 6 of 8 styles with <= 10% clean false fails).
Other checks can supply `--runner module:function` where `function(manifest_dir, cases)` returns
`{case_id: {"clean": {gate: dict}, "known_bad": {bad_id: {gate: dict}}}}`.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "tools/artpipe") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools/artpipe"))
if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

DEFAULT_REL = Path("data/artpipe/validation/chars/manifest.json")


def resolve_manifest(arg: str | Path | None = None) -> Path:
    cand = Path(arg) if arg else DEFAULT_REL
    if cand.is_file():
        return cand.resolve()
    if not cand.is_absolute():
        for env in ("ARTPIPE_HOME", "ARTPIPE_CANONICAL"):
            base = os.environ.get(env)
            if base and (Path(base) / cand).is_file():
                return (Path(base) / cand).resolve()
        if (ROOT / cand).is_file():
            return (ROOT / cand).resolve()
    raise FileNotFoundError(f"Validation manifest not found: {cand}")


def metric_scalar(gate: str, rec: dict | None) -> float | None:
    """Primary numeric severity from a gate result dict for worst-case ranking (higher = worse)."""
    if not isinstance(rec, dict):
        return None
    if gate == "pose":
        return rec.get("worst")
    if gate == "proportions":
        return rec.get("median")
    if gate == "hands":
        if rec.get("found") is False:
            return 999.0
        de = rec.get("de")
        area = rec.get("area_ratio")
        if de is None and area is None:
            return None
        # Normalize against limits (de/10, 0.5/area) so either colour or area failure ranks properly.
        s_de = float(de) / max(1e-6, float(rec.get("limit") or 10.0)) if de is not None else 0.0
        s_ar = (0.5 / max(0.01, float(area))) if area is not None else 0.0
        return round(max(s_de, s_ar), 3)
    if gate == "hair":
        lim = rec.get("limit") or {}
        iqr, peak = rec.get("hue_iqr"), rec.get("tone_peak")
        if iqr is None or peak is None or not isinstance(lim, dict):
            return 999.0 if rec.get("pass") is False else None
        r_hue = float(iqr) / max(1e-6, float(lim.get("hue_iqr") or 6.0))
        r_tone = float(lim.get("tone_peak") or 0.3) / max(1e-3, float(peak))
        return round(max(r_hue, r_tone), 3)
    if gate == "accents":
        missing = rec.get("missing") or {}
        if not missing:
            return 0.0
        worst_ratio = 1.0
        for bins in missing.values():
            for got, want in bins.values():
                if want:
                    worst_ratio = min(worst_ratio, float(got) / float(want))
        return round(1.0 - worst_ratio, 4)
    if gate == "colours":
        de_map = rec.get("de") or {}
        return max((float(v) for v in de_map.values()), default=999.0 if rec.get("missing") else 0.0)
    if gate == "style":
        ratios = [float(x) for x in (rec.get("ratio") or []) if x is not None]
        return max(ratios) if ratios else None
    return 1.0 if rec.get("pass") is False else (0.0 if rec.get("pass") is True else None)


def run_brief_check(
    manifest_dir: Path,
    cases: list[dict],
    *,
    out_dir: Path | None = None,
    view_mode: str = "front",
    predictor=None,
    pose_fn=None,
    embed_fn=False,
) -> dict:
    """Evaluate every clean case and its known-bad copies with `refbrief_check.check(..., blocking='all')`
    using one shared SAM 3 batch across all cases.
    """
    import refbrief
    import refbrief_check as rc

    out_root = Path(out_dir) if out_dir else manifest_dir / "_eval_cache"
    out_root.mkdir(parents=True, exist_ok=True)

    # First build each case's SAM 3 element queries so all cases run in one SAM 3 worker pass.
    all_jobs: dict[str, tuple[Path, dict]] = {}
    case_plans: list[tuple[dict, Path, str, list[tuple[str, Path]]]] = []
    for case in cases:
        cid = case["id"]
        brief_dir = manifest_dir / case["brief"]
        doc = refbrief.load(brief_dir)
        home = refbrief.brief_path(brief_dir).parent
        view = (case.get("view") or "front") if view_mode == "brief" else "front"
        p = rc.plan(doc, home, view)
        els = rc.phrases(p)
        query_els = {**els, rc.HANDS: ["hand"]} if p["hands"] else els
        imgs: list[tuple[str, Path]] = [("clean", manifest_dir / case["clean_image"])]
        for bad in case.get("known_bad") or []:
            imgs.append((bad["id"], manifest_dir / bad["image"]))
        for idx, (_, ipath) in enumerate(imgs):
            all_jobs[f"{cid}__img{idx}"] = (ipath, query_els)
        if p["hands"]:
            all_jobs[f"{cid}__hands_source"] = (Path(p["hands"]), {rc.HANDS: ["hand"]})
        case_plans.append((case, brief_dir, view, imgs))

    import numpy as np
    from PIL import Image

    sam_root = out_root / "sam3_shared"
    shared_masks: dict[str, dict] = {}
    pending_jobs: dict[str, tuple[Path, dict]] = {}
    for key, (ipath, qels) in all_jobs.items():
        inv_p = sam_root / key / "sam3" / "el_inventory.json"
        req_p = sam_root / key / "sam3" / "requested.json"
        if inv_p.is_file() and req_p.is_file():
            try:
                prev_req = json.loads(req_p.read_text())
                if prev_req.get("image") == str(ipath) and set(qels) <= set(prev_req.get("elements", {})):
                    inv = json.loads(inv_p.read_text())
                    found = {}
                    for e in inv.get("elements") or []:
                        name = e["name"].rsplit("~", 1)[0]
                        m = np.asarray(Image.open(inv_p.parent / e["mask"])) > 0
                        found[name] = found.get(name, np.zeros_like(m)) | m
                    shared_masks[key] = found
                    continue
            except Exception:
                pass
        pending_jobs[key] = (ipath, qels)

    if pending_jobs:
        fresh = rc.sam3_masks(pending_jobs, sam_root, predictor=predictor)
        for key, (ipath, qels) in pending_jobs.items():
            rpath = sam_root / key / "sam3" / "requested.json"
            if rpath.parent.is_dir():
                rpath.write_text(json.dumps({"image": str(ipath), "elements": qels}))
        shared_masks.update(fresh)

    evaluated = {}
    for case, brief_dir, view, imgs in case_plans:
        cid = case["id"]
        local_masks = {f"img{idx}": shared_masks.get(f"{cid}__img{idx}", {}) for idx in range(len(imgs))}
        if f"{cid}__hands_source" in shared_masks:
            local_masks["hands_source"] = shared_masks[f"{cid}__hands_source"]
        res = rc.check(
            brief_dir,
            [str(ipath) for _, ipath in imgs],
            out=out_root / "cases" / cid,
            view=view,
            masks_from=local_masks,
            pose_fn=pose_fn,
            embed_fn=embed_fn,
            blocking="all",
        )
        by_tag = dict(zip([tag for tag, _ in imgs], res["results"]))
        evaluated[cid] = {
            "view": view,
            "clean": by_tag["clean"],
            "known_bad": {tag: rec for tag, rec in by_tag.items() if tag != "clean"},
        }
    return evaluated


def summarize(
    manifest: dict,
    evaluated: dict,
    *,
    gates: list[str] | None = None,
    min_styles: int = 6,
    max_false_fail: float = 0.10,
    bad_filter=None,
) -> dict:
    """Aggregate clean false-fail rates, known-bad catch rates, promotion rule, and worst cases."""
    styles = list(manifest.get("styles") or sorted({c["style"] for c in manifest["cases"]}))
    cases = manifest["cases"]
    if not gates:
        sample = next(iter(evaluated.values()))["clean"] if evaluated else {}
        gates = [g for g in ("pose", "proportions", "hands", "hair", "accents", "figure", "colours", "items", "style")
                 if g in sample]

    report_gates = {}
    for gate in gates:
        per_style = {}
        clean_n = clean_measured = clean_ff = clean_unmeasured = 0
        bad_n = bad_caught = 0
        by_defect: dict[str, dict[str, int]] = {}
        worst_clean = []
        worst_missed = []

        for style in styles:
            scases = [c for c in cases if c["style"] == style]
            s_clean_n = len(scases)
            s_clean_meas = s_clean_ff = s_clean_unmeas = 0
            s_bad_n = s_bad_caught = 0

            for c in scases:
                cid = c["id"]
                ev = evaluated[cid]
                crec = ev["clean"].get(gate) or {}
                cpass = crec.get("pass")
                cval = metric_scalar(gate, crec)
                if cpass is None:
                    s_clean_unmeas += 1
                else:
                    s_clean_meas += 1
                    if cpass is False:
                        s_clean_ff += 1
                if cpass is False or cval is not None:
                    worst_clean.append({
                        "case": cid,
                        "style": style,
                        "pass": cpass,
                        "metric": cval,
                        "note": crec.get("note") or crec.get("fails") or crec.get("over") or crec.get("missing"),
                    })

                for bad in c.get("known_bad") or []:
                    if bad.get("gate") != gate or bad.get("applicable", True) is False:
                        continue
                    if bad_filter and not bad_filter(bad):
                        continue
                    bid = bad["id"]
                    brec = (ev["known_bad"].get(bid) or {}).get(gate) or {}
                    bpass = brec.get("pass")
                    caught = bpass is False
                    s_bad_n += 1
                    s_bad_caught += int(caught)
                    dkey = bad.get("defect") or bid
                    dstat = by_defect.setdefault(dkey, {"total": 0, "caught": 0})
                    dstat["total"] += 1
                    dstat["caught"] += int(caught)
                    if not caught:
                        worst_missed.append({
                            "case": cid,
                            "style": style,
                            "bad_id": bid,
                            "defect": dkey,
                            "pass": bpass,
                            "metric": metric_scalar(gate, brec),
                            "note": brec.get("note"),
                        })

            ff_rate = round(s_clean_ff / s_clean_n, 4) if s_clean_n else None
            catch_rate = round(s_bad_caught / s_bad_n, 4) if s_bad_n else None
            # Separates known-bad from clean on this style: clean false-fail <= 10%, clean measured,
            # and known-bad copies are caught (strictly all applicable clear bad copies, or > clean ff).
            separates_strict = bool(
                s_clean_n > 0
                and s_clean_meas > 0
                and s_bad_n > 0
                and ff_rate is not None
                and ff_rate <= max_false_fail
                and catch_rate == 1.0
            )
            separates_majority = bool(
                s_clean_n > 0
                and s_clean_meas > 0
                and s_bad_n > 0
                and ff_rate is not None
                and ff_rate <= max_false_fail
                and catch_rate is not None
                and catch_rate >= 0.75
            )
            per_style[style] = {
                "clean_total": s_clean_n,
                "clean_measured": s_clean_meas,
                "clean_unmeasured": s_clean_unmeas,
                "clean_false_fails": s_clean_ff,
                "false_fail_rate": ff_rate,
                "bad_total": s_bad_n,
                "bad_caught": s_bad_caught,
                "catch_rate": catch_rate,
                "separates": separates_strict,
                "separates_75pct": separates_majority,
            }
            clean_n += s_clean_n
            clean_measured += s_clean_meas
            clean_unmeasured += s_clean_unmeas
            clean_ff += s_clean_ff
            bad_n += s_bad_n
            bad_caught += s_bad_caught

        overall_ff = round(clean_ff / clean_n, 4) if clean_n else 0.0
        overall_catch = round(bad_caught / bad_n, 4) if bad_n else None
        styles_sep = sum(1 for s in per_style.values() if s["separates"])
        styles_sep75 = sum(1 for s in per_style.values() if s["separates_75pct"])
        promote = bool(styles_sep >= min_styles and overall_ff <= max_false_fail)

        worst_clean.sort(key=lambda r: (0 if r["pass"] is False else 1, -(r["metric"] if r["metric"] is not None else -1)))
        worst_missed.sort(key=lambda r: (r["metric"] if r["metric"] is not None else 9999.0))

        report_gates[gate] = {
            "clean_total": clean_n,
            "clean_measured": clean_measured,
            "clean_unmeasured": clean_unmeasured,
            "clean_false_fails": clean_ff,
            "false_fail_rate": overall_ff,
            "bad_total": bad_n,
            "bad_caught": bad_caught,
            "catch_rate": overall_catch,
            "styles_total": len(styles),
            "styles_separated": styles_sep,
            "styles_separated_75pct": styles_sep75,
            "promote_to_blocking": promote,
            "by_defect": {
                k: {**v, "catch_rate": round(v["caught"] / v["total"], 4) if v["total"] else None}
                for k, v in sorted(by_defect.items())
            },
            "per_style": per_style,
            "worst_clean": worst_clean[:5],
            "worst_missed_bad": worst_missed[:5],
        }

    return {
        "schema": "artpipe.char_validation_results/1",
        "rule": {"min_styles": min_styles, "total_styles": len(styles), "max_clean_false_fail_rate": max_false_fail},
        "gates": report_gates,
    }


def format_table(summary: dict) -> str:
    lines = []
    rule = summary["rule"]
    lines.append(
        f"Promotion rule: >= {rule['min_styles']}/{rule['total_styles']} styles separated, "
        f"clean false-fail <= {rule['max_clean_false_fail_rate']:.0%}"
    )
    for gate, g in summary["gates"].items():
        verdict = "PROMOTE (blocking)" if g["promote_to_blocking"] else "KEEP ADVISORY"
        c_str = "n/a" if g["catch_rate"] is None else f"{g['catch_rate']:.1%} ({g['bad_caught']}/{g['bad_total']})"
        ff_str = f"{g['false_fail_rate']:.1%} ({g['clean_false_fails']}/{g['clean_total']}, unmeas={g['clean_unmeasured']})"
        lines.append(
            f"\n=== Gate: {gate} -> {verdict} | catch={c_str} | clean_ff={ff_str} | "
            f"styles_sep={g['styles_separated']}/{g['styles_total']} (75%+: {g['styles_separated_75pct']}) ==="
        )
        lines.append(f"  {'Style':16s} {'Clean FF':14s} {'Unmeas':8s} {'Bad Catch':16s} {'Separates':10s}")
        for st, sr in g["per_style"].items():
            ff = "-" if sr["false_fail_rate"] is None else f"{sr['clean_false_fails']}/{sr['clean_total']} ({sr['false_fail_rate']:.0%})"
            bc = "-" if sr["catch_rate"] is None else f"{sr['bad_caught']}/{sr['bad_total']} ({sr['catch_rate']:.0%})"
            lines.append(f"  {st:16s} {ff:14s} {sr['clean_unmeasured']:<8d} {bc:16s} {str(sr['separates']):10s}")
        if g["by_defect"]:
            parts = [f"{k}: {v['caught']}/{v['total']}" for k, v in g["by_defect"].items()]
            lines.append("  By defect: " + ", ".join(parts))
        bad_clean = [w for w in g["worst_clean"] if w["pass"] is False]
        if bad_clean:
            lines.append("  Worst clean false-fails: " + ", ".join(
                f"{w['case']} ({w['style']}, metric={w['metric']})" for w in bad_clean
            ))
        if g["worst_missed_bad"]:
            lines.append("  Worst missed known-bad: " + ", ".join(
                f"{w['case']}:{w['bad_id']} ({w['style']}, metric={w['metric']})" for w in g["worst_missed_bad"]
            ))
    return "\n".join(lines)


def load_runner(spec: str):
    mod_name, _, fn_name = spec.partition(":")
    if not fn_name:
        raise ValueError("--runner expects MODULE:FUNCTION")
    mod = importlib.import_module(mod_name)
    return getattr(mod, fn_name)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", help=f"Path to manifest.json (default: {DEFAULT_REL})")
    ap.add_argument("--out", type=Path, help="Write detailed JSON results to this file")
    ap.add_argument("--work-dir", type=Path, help="Scratch directory for SAM 3 masks and per-case check JSON")
    ap.add_argument("--gates", help="Comma-separated gate names to summarize (default: all present)")
    ap.add_argument("--view-mode", choices=("front", "brief"), default="front",
                    help="'front' passes view='front' (default CLI); 'brief' uses each case's detected view label")
    ap.add_argument("--exclude-subtle", action="store_true",
                    help="Exclude subtle 5%% stretch controls when scoring strict separation")
    ap.add_argument("--runner", help="Custom check runner MODULE:FUNCTION instead of brief check")
    args = ap.parse_args(argv)

    mpath = resolve_manifest(args.manifest)
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    mdir = mpath.parent

    if args.runner:
        runner = load_runner(args.runner)
        evaluated = runner(mdir, manifest["cases"])
    else:
        evaluated = run_brief_check(mdir, manifest["cases"], out_dir=args.work_dir, view_mode=args.view_mode)

    gates = [g.strip() for g in args.gates.split(",") if g.strip()] if args.gates else None
    bfilter = (lambda b: b.get("severity") != "subtle_5pct") if args.exclude_subtle else None
    summary = summarize(manifest, evaluated, gates=gates, bad_filter=bfilter)
    print(format_table(summary))

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        payload = {"manifest": str(mpath), "view_mode": args.view_mode, "summary": summary, "cases": evaluated}
        args.out.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
