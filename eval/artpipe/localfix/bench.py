"""Local element fix benchmark: write one Artpipe job per method over every case, then score the
written outputs.

    python bench.py jobs CASES.json CASEDIR METHODS.json JOBDIR
    python bench.py score CASES.json CASEDIR RUNS.json OUT.json   # RUNS maps method -> manifest
    python bench.py controls CASES.json CASEDIR OUT.json          # known-bad outputs, checks must fail

Cases come from plant.py (before.png, mask.png, truth.png) or from real defects (no truth.png).
A method is {"name", "template": {...job keys...}, "prompt": "edit"|"describe", "cases": [...]?,
"references": {case: [paths]}?, "extra": {case: {...}}?, "blend": {...}?}.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import metrics  # noqa: E402


def _case_dir(casedir, case):
    return Path(casedir) / case["name"]


def jobs(cases, casedir, methods, jobdir):
    jobdir = Path(jobdir)
    jobdir.mkdir(parents=True, exist_ok=True)
    for m in methods:
        steps = []
        for c in cases:
            if m.get("cases") and c["name"] not in m["cases"]:
                continue
            d = _case_dir(casedir, c)
            extra = m.get("extra", {}).get(c["name"], {})
            if extra is None:
                continue
            step = {"id": c["name"], **m["template"], "input": str(d / "before.png"), "mask": str(d / "mask.png"),
                    "prompt": c["prompts"][m.get("prompt", "edit")], "seed": m.get("seed", 17), **extra}
            if refs := m.get("references", {}).get(c["name"]):
                step["references"] = refs
                step["prompt"] = c["prompts"].get("reference", step["prompt"])
            for key in [k for k, v in step.items() if v is None]:
                step.pop(key)
            steps.append(step)
            if blend := m.get("blend"):
                steps.append({"id": c["name"] + "_blend", **blend, "input": f"@{c['name']}",
                              "mask": f"@{c['name']}/seam", "prompt": c["prompts"]["describe"],
                              "seed": m.get("seed", 17)})
        (jobdir / f"{m['name']}.json").write_text(json.dumps({"steps": steps}, indent=1) + "\n")


def element(img, check, box_key="box"):
    return metrics.select(img, check["hue"], check.get("sat_min", 0.25), check.get("val_min", 0.2), check[box_key])


def score_one(case, casedir, result_path):
    d = _case_dir(casedir, case)
    before = metrics.load(d / "before.png")
    mask = metrics.load_mask(d / "mask.png")
    after = metrics.load(result_path, before.shape[1::-1])
    truth = metrics.load(d / "truth.png") if (d / "truth.png").exists() else None
    ref = truth if truth is not None else before
    row = metrics.outside(before, after, mask)
    row["seam"] = round(metrics.seam(after, ref, mask), 2)
    row["inside_change"] = round(float(np.abs(after - before)[mask].mean()), 1)
    if truth is not None:
        row["inside_gt"] = round(metrics.inside_gt(after, truth, mask), 1)
        row["before_gt"] = round(metrics.inside_gt(before, truth, mask), 1)
        # Share of the planted error removed inside the mask (1 = back to truth, 0 = unchanged).
        row["error_removed"] = round(1 - row["inside_gt"] / max(row["before_gt"], 1e-6), 3)
    chk = case.get("check", {})
    t = chk.get("type")
    if t == "length":
        want = metrics.lowest_row(element(truth, chk))
        got = metrics.lowest_row(element(after, chk))
        row.update(length_target=want, length=got, defect_gone=bool(abs(got - want) <= 0.02 * want))
    elif t in ("palette", "presence", "count"):
        sel_a = element(after, chk)
        sel_t = element(truth if truth is not None else before, chk)
        if t == "palette":
            # Fixed element masks, so the measured pixels do not depend on the result's colours.
            em = metrics.load_mask(chk["element_mask"])
            vm = metrics.load_mask(chk["view_mask"])
            other = metrics.load(chk["view"])
            got = metrics.mean_colour(after, em)
            view_c = metrics.mean_colour(other, vm)
            refc = metrics.mean_colour(truth, em) if truth is not None else view_c
            dist = metrics.colour_distance(got, refc)
            row.update(colour=got, colour_target=refc, colour_dist=dist,
                       colour_dist_view=metrics.colour_distance(got, view_c),
                       view_match=metrics.view_match(after, em, other, vm),
                       view_match_truth=metrics.view_match(ref, em, other, vm),
                       defect_gone=bool(dist is not None and dist <= 20))
        elif t == "presence":
            ratio = float(sel_a.sum()) / max(1, sel_t.sum())
            row.update(element_pixels=int(sel_a.sum()), truth_pixels=int(sel_t.sum()), presence=round(ratio, 2),
                       defect_gone=bool(0.7 <= ratio <= 1.3))
        else:
            got, want = int((sel_a & mask).sum()), int((sel_t & mask).sum())
            row.update(stray_pixels=got, truth_pixels=want, defect_gone=bool(got <= want + 15))
        if "view" in chk and t != "palette":
            other = metrics.load(chk["view"])
            row["view_match"] = metrics.view_match(after, sel_a & mask if t != "palette" else sel_a,
                                                   other, element(other, chk, "view_box"))
            row["view_match_truth"] = metrics.view_match(ref, sel_t, other, element(other, chk, "view_box"))
    if t == "ground":
        fg = after.min(axis=2) < 235
        rows = np.nonzero(fg.sum(axis=1) > 3)[0]
        row.update(ground=int(rows.max()), ground_target=chk["target"],
                   defect_gone=bool(abs(int(rows.max()) - chk["target"]) <= chk.get("tolerance", 4)))
    if t == "mirror":
        other = metrics.load(chk["view"]) .min(axis=2) < 235
        want = other[:, ::-1]

        def xor(img):
            fg = img.min(axis=2) < 235
            # Align horizontally by silhouette centre so only shape, not placement, counts.
            shift = int(round(np.nonzero(want.any(0))[0].mean() - np.nonzero(fg.any(0))[0].mean()))
            fg = np.roll(fg, shift, axis=1)
            return float((fg ^ want).sum() / max(1, want.sum()))
        row.update(mirror_xor=round(xor(after), 4), mirror_xor_before=round(xor(before), 4))
        row["defect_gone"] = bool(row["mirror_xor"] <= chk["limit"])
    if t == "lines":
        jumps = [metrics.line_jump(after, line) for line in chk["lines"]]
        before_j = [metrics.line_jump(before, line) for line in chk["lines"]]
        row.update(line_jump=round(float(np.mean(jumps)), 2), line_jump_before=round(float(np.mean(before_j)), 2),
                   defect_gone=bool(np.mean(jumps) <= 1.5))
    if t == "pair":
        sel = metrics.load_mask(chk["mask"]) if "mask" in chk else mask
        other = np.zeros_like(sel)
        x0, y0, x1, y1 = chk["pair_box"]
        other[y0:y1, x0:x1] = True
        row["pair_match"] = metrics.view_match(after, sel, after, other)
        row["pair_match_before"] = metrics.view_match(before, sel, before, other)
        row["defect_gone"] = bool(row["pair_match"] >= chk.get("pass", 0.6))
    if truth is not None and "defect_gone" not in row:
        # Generic planted check: few mask pixels still far from the truth.
        far = (np.abs(after - truth).max(axis=2) > 48) & mask
        far_before = (np.abs(before - truth).max(axis=2) > 48) & mask
        row.update(far_pixels=int(far.sum()), far_before=int(far_before.sum()),
                   defect_gone=bool(far.sum() <= 0.25 * far_before.sum()))
    return row


def _manifest_rows(manifest):
    data = json.loads(Path(manifest).read_text())
    root = Path(manifest).parent
    for sid, step in data["steps"].items() if isinstance(data["steps"], dict) else (
            (s["id"], s) for s in data["steps"]):
        result = step.get("result", {})
        path = result.get("path")
        if not path:
            yield sid, None, step
            continue
        p = Path(path)
        if not p.is_absolute():
            # Local runs sit under output/artpipe/RUN; copied runs keep RUN/<step>/<leaf>.
            for guess in (root.parent.parent.parent / p, root / p, root / sid / p.name):
                if guess.exists():
                    p = guess
                    break
        yield sid, p, step


def _timing(step):
    graphs = [g for g in step.get("graphs", []) if isinstance(g, dict)]
    # Graph seconds are ComfyUI execution time; step seconds also include queue waits and loading.
    out = {"seconds": round(sum(g.get("seconds") or 0 for g in graphs), 2) if graphs else step.get("seconds"),
           "wall_seconds": step.get("seconds")}
    vram = [g.get("peak_vram_mib") or g.get("vram_peak_mib") for g in step.get("graphs", []) if isinstance(g, dict)]
    vram = [v for v in vram if v]
    if vram:
        out["vram_mib"] = max(vram)
    return out


def score(cases, casedir, runs, out):
    by_name = {c["name"]: c for c in cases}
    table = {}
    for method, manifest in runs.items():
        rows = {}
        steps = dict((sid, (p, s)) for sid, p, s in _manifest_rows(manifest))
        for sid, (p, step) in steps.items():
            name = sid.removesuffix("_blend")
            if name not in by_name or (sid == name and sid + "_blend" in steps):
                continue
            if p is None or not p.exists():
                rows[name] = {"error": step.get("state", "missing")}
                continue
            row = score_one(by_name[name], casedir, p)
            row.update(_timing(step), result=str(p))
            if sid != name:
                first = steps[name][1]
                row["seconds"] = round((_timing(first)["seconds"] or 0) + (row["seconds"] or 0), 2)
            rows[name] = row
        table[method] = rows
    Path(out).write_text(json.dumps(table, indent=1) + "\n")
    return table


def controls(cases, casedir, out):
    """Known-bad outputs: unchanged, a flat grey patch, and a global shift. Checks must fail."""
    from PIL import Image

    rows = {}
    tmp = Path(out).with_suffix("")
    tmp.mkdir(parents=True, exist_ok=True)
    for c in cases:
        d = _case_dir(casedir, c)
        before = metrics.load(d / "before.png").astype(np.uint8)
        mask = metrics.load_mask(d / "mask.png")
        grey = before.copy()
        grey[mask] = 128
        shift = np.clip(before.astype(np.int16) + 6, 0, 255).astype(np.uint8)
        for label, img in (("unchanged", before), ("grey_patch", grey), ("global_shift", shift)):
            p = tmp / f"{c['name']}_{label}.png"
            Image.fromarray(img).save(p)
            rows.setdefault(c["name"], {})[label] = score_one(c, casedir, p)
    Path(out).write_text(json.dumps(rows, indent=1) + "\n")
    return rows


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    load = lambda p: json.loads(Path(p).read_text())  # noqa: E731
    if cmd == "jobs":
        jobs(load(args[0]), args[1], load(args[2]), args[3])
    elif cmd == "score":
        t = score(load(args[0]), args[1], load(args[2]), args[3])
        for m, rows in t.items():
            for n, r in rows.items():
                print(m, n, {k: r.get(k) for k in ("outside_changed", "seam", "error_removed", "defect_gone",
                                                     "view_match", "seconds", "error")})
    elif cmd == "controls":
        t = controls(load(args[0]), args[1], args[2])
        for n, rows in t.items():
            for label, r in rows.items():
                print(n, label, {k: r.get(k) for k in ("outside_changed", "seam", "error_removed", "defect_gone")})
