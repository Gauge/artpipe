"""Measure individual layer blocks on rendered keys with controlled inputs."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path
import statistics
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tools/artpipe"))
    from startup_env import disable_reporting
    disable_reporting()

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lightkeys.build_cases import harness, layerset  # noqa: E402
from lightkeys.gpu_batch import gpu_batch  # noqa: E402


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def foreground(truth):
    return [l for l in truth.layers if l.blend == "normal" and l.role != "background"]


def element_rows(truth, *, visible):
    """Oracle masks. Reverse the input order so list order does not supply the answer."""
    masks = truth.visible_masks() if visible else {l.name: l.alpha / 255 for l in truth.layers}
    rows = []
    for layer in sorted(foreground(truth), key=lambda l: l.name, reverse=True):
        mask = masks[layer.name].astype(np.float32)
        y, x = np.nonzero(mask >= .5)
        if x.size:
            rows.append({"name": layer.name, "role": layer.role, "mask": mask,
                         "box": [int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1]})
    return rows


def rough_rows(exact, width):
    """An imperfect, deterministic coarse mask without any model-discovery errors."""
    radius = max(1, round(width / 340))
    rows = []
    for row in exact:
        hard = ndimage.binary_dilation(row["mask"] >= .5, iterations=radius)
        rough = ndimage.gaussian_filter(hard.astype(np.float32), sigma=radius)
        y, x = np.nonzero(hard)
        box = [int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1]
        rows.append({**row, "mask": rough, "box": box})
    return rows


def check(name, value, limit, op=">="):
    return harness.score({"name": name, "value": float(value), "op": op, "limit": limit})


def score_find(exact, found):
    """One-to-one foreground instance matching; extra entities reduce precision."""
    import segment

    pred = [r for r in found if r["role"] in ("figure", "element")]
    iou = np.array([[segment.mask_iou(r["mask"], p["mask"]) for p in pred] for r in exact])
    left, right = linear_sum_assignment(-iou)
    match = {int(i): (int(j), float(iou[i, j])) for i, j in zip(left, right) if iou[i, j] > 0}
    matches = [{"truth": r["name"], "prediction": pred[match[i][0]]["name"] if i in match else None,
                "iou": match[i][1] if i in match else 0.0} for i, r in enumerate(exact)]
    metrics = {"mask_iou_min": min(m["iou"] for m in matches),
               "mask_iou_mean": statistics.mean(m["iou"] for m in matches),
               "precision_at_50": sum(m["iou"] >= .5 for m in matches) / max(1, len(pred)),
               "found": len(pred), "expected": len(exact), "matches": matches}
    return metrics, [check("mask_iou_min", metrics["mask_iou_min"], .90),
                     check("precision_at_50", metrics["precision_at_50"], .90)]


def score_edge(exact, rough, edged):
    import segment

    metrics = {"before": [], "after": [], "boundary": []}
    for oracle, start, result in zip(exact, rough, edged, strict=True):
        mask = oracle["mask"]
        refined = result.get("alpha", np.clip((result["mask"] - .3) / .4, 0, 1))
        metrics["before"].append(segment.mask_iou(start["mask"], mask))
        metrics["after"].append(segment.mask_iou(refined, mask))
        metrics["boundary"].append(segment.boundary_f_score(refined >= .5, mask >= .5, tol=2))
    metrics = {"rough_iou_min": min(metrics["before"]), "mask_iou_min": min(metrics["after"]),
               "boundary_f_min": min(metrics["boundary"])}
    return metrics, [check("mask_iou_min", metrics["mask_iou_min"], .90),
                     check("boundary_f_min", metrics["boundary_f_min"], .90)]


def score_order(truth, order):
    """Coverage-weighted order of intersecting foreground pairs, excluding trivial background pairs."""
    names = {name: i for i, name in enumerate(order)}
    layers = [l for l in truth.ordered() if l.blend == "normal" and l.role != "background"]
    total, right, pairs = 0.0, 0.0, 0
    for i, back in enumerate(layers):
        for front in layers[i+1:]:
            overlap = float(np.minimum(back.alpha, front.alpha).sum()) / 255
            if overlap >= 12:
                total += overlap
                right += overlap if names[back.name] < names[front.name] else 0
                pairs += 1
    accuracy = right / total if total else None
    return {"pair_count": pairs, "z_order": accuracy, "order": order}, (
        [check("z_order", accuracy, .95)] if accuracy is not None else [])


def with_source_background(truth, source):
    plain = truth.copy()
    plain.layers = [l for l in plain.layers if l.blend == "normal"]
    plain.get("background").rgba[..., :3] = source[..., :3]
    return plain


def factor(rgba):
    return 1 - (rgba[..., 3:4] / 255) * (1 - rgba[..., :3] / 255)


def shadow_bench(truth, source, *, known_support=False):
    import layer_shadow

    plain = with_source_background(truth, source)
    shadows = [l for l in truth.layers if l.role == "shadow"]
    if known_support:
        rows = [{"name": l.name, "role": "shadow", "mask": l.alpha >= 1,
                 "caster": l.source["caster"], "receiver": l.source["receiver"]} for l in shadows]
    else:
        rows = layer_shadow.detect(source, element_rows(truth, visible=True))
    pred, report = layer_shadow.split(plain, source, rows)
    below = plain.visible_masks()["background"] >= .98
    errors, counts = [], []
    predicted = {}
    for layer in pred.layers:
        if layer.role == "shadow":
            predicted.setdefault(layer.source.get("caster"), []).append(layer)
    for l in shadows:
        visible = below & (l.alpha >= 32)
        if visible.sum() < 16:
            continue
        caster = l.source["caster"]
        found = predicted.get(caster, [])
        where = visible.copy()
        for candidate in found:
            where |= below & (candidate.alpha >= 32)
        expected = factor(l.rgba[where])
        actual = np.ones_like(expected)
        for candidate in found:
            actual *= factor(candidate.rgba[where])
        errors.append(float(np.abs(expected - actual).mean()))
        counts.append({"caster": caster, "pixels": int(visible.sum()), "estimated": bool(found)})
    expected_casters = {l.source["caster"] for l in shadows}
    extras = sum((below & (l.alpha >= 32)).sum() >= 16 for name, layers in predicted.items()
                 if name not in expected_casters for l in layers)
    metrics = {"shadow_factor_mae_max": max(errors) if errors else None,
               "shadow_factor_mae_mean": statistics.mean(errors) if errors else None,
               "casters": counts, "estimated": report, "unmatched_visible_results": int(extras)}
    checks = [check("shadow_factor_mae_max", max(errors), .05, "<="),
              check("caster_recall", statistics.mean(r["estimated"] for r in counts), 1.0),
              check("unmatched_visible_results", extras, 0, "<=")] if errors else []
    return pred, metrics, checks


def fill_bench(truth, source):
    harness.load_suite("layers")
    import layer_fill
    import layer_scoring
    import layer_steps

    visible = layer_fill.strip_hidden(truth, keep_extent=False)
    result, facts = layer_steps.fill(visible, source, engine="cpu", extent="hull")
    metrics = layer_scoring.score(truth, result, recolour=False)
    metrics["fill"] = facts
    gates = {"hidden_coverage_min", "hidden_de", "seam_de", "recomposite_max"}
    checks = [harness.score(c) for c in layer_scoring.checks(metrics) if c["name"] in gates]
    return result, visible, metrics, checks


def row(tag, case, block, metrics, checks):
    return {"set": tag, "case": case["id"], "style": case["style"], "block": block,
            "pass": all(c["pass"] for c in checks) if checks else None, "metrics": metrics, "checks": checks}


def score_cpu(task):
    import layer_steps

    tag, case, dest = task
    truth = layerset.load(case["files"]["layerset"])
    source = layer_steps.load_source(case["image"])
    shadow, metrics, checks = shadow_bench(truth, source)
    shadow.save(dest / "layershadow")
    a = row(tag, case, "layershadow", metrics, checks)
    shadow, metrics, checks = shadow_bench(truth, source, known_support=True)
    shadow.save(dest / "layershadow_with_support")
    b = row(tag, case, "layershadow_with_support", metrics, checks)
    fill, visible, metrics, checks = fill_bench(truth, source)
    visible.save(dest / "fill-input")
    fill.save(dest / "layerfill")
    return [a, b, row(tag, case, "layerfill", metrics, checks)]


def score_gpu(block, cases, work):
    import cutout
    import layer_build
    import layer_depth
    import layer_discover
    import layer_matte
    import layer_steps
    import segment

    images = [case["image"] for _, case, _ in cases]
    truths = [layerset.load(case["files"]["layerset"]) for _, case, _ in cases]
    exact = [element_rows(t, visible=block != "layerorder") for t in truths]
    if block == "layerfind":
        with gpu_batch("sam3", segment.SAM3_VRAM_MIB):
            results = layer_discover.discover(images, out_root=work / "segment", priority=1)
        predictions = [r["elements"] for r in results]
        inputs = exact
    elif block == "layeredge":
        inputs = [rough_rows(e, t.width) for e, t in zip(exact, truths, strict=True)]
        predictions = [[dict(r) for r in rs] for rs in inputs]
        inputs_with_images = [(layer_steps.load_source(img), rs) for img, rs in zip(images, predictions)]
        with gpu_batch("cutout:feynobg", cutout.ENGINES["feynobg"]["vram_mib"]):
            layer_matte.refine(inputs_with_images, workdir=work / "matte", engine="feynobg", priority=1)
    else:
        inputs = exact
        with gpu_batch("depth-anything-v2-small", layer_depth.VRAM_MIB):
            predictions = layer_depth.estimate(images, priority=1)
    print(f"{block} inferred {len(predictions)} cases", flush=True)
    results = []
    for task, truth, oracle, supplied, predicted in zip(cases, truths, exact, inputs, predictions, strict=True):
        tag, case, dest = task
        size = (truth.width, truth.height)
        source = Path(case["image"]).name
        if block == "layerfind":
            layer_discover.save_elements(predicted, dest / block, size=size, source=source)
            metrics, checks = score_find(oracle, predicted)
        elif block == "layeredge":
            layer_discover.save_elements(supplied, dest / "edge-input", size=size, source=source)
            layer_discover.save_elements(predicted, dest / block, size=size, source=source)
            metrics, checks = score_edge(oracle, supplied, predicted)
        else:
            requested = [r["name"] for r in layer_build.order_elements(supplied, predicted)]
            layer_discover.save_elements(supplied, dest / "order-input", size=size, source=source)
            metrics, checks = score_order(truth, requested)
            save_json(dest / "order-input" / "order.json", metrics)
        results.append(row(tag, case, block, metrics, checks))
    return results


def run(datasets, out, phase, *, limit=None, jobs=4, resume=False):
    cases = [(tag, c, out / "cases" / tag / Path(c["id"]).name) for tag, root in datasets.items()
             for c in harness.load_cases(root, block="layers")[:limit]]
    if not cases:
        raise ValueError("no rendered cases found")
    out.mkdir(parents=True, exist_ok=resume)
    errors = {}
    if phase == "gpu":
        results = []
        expected = [(tag, case["id"]) for tag, case, _ in cases]
        for block in ("layerfind", "layeredge", "layerorder"):
            checkpoint = out / f"{block}.json"
            if checkpoint.is_file():
                batch = json.loads(checkpoint.read_text(encoding="utf-8"))
                if [(r["set"], r["case"]) for r in batch] != expected:
                    raise ValueError(f"{checkpoint} belongs to a different set of cases")
            else:
                try:
                    batch = score_gpu(block, cases, out)
                except (RuntimeError, OSError) as exc:
                    errors[block] = str(exc)
                    print(f"{block}: {exc}", file=sys.stderr, flush=True)
                    continue
                save_json(checkpoint, batch)
            results.extend(batch)
    else:
        with ProcessPoolExecutor(max_workers=jobs, mp_context=get_context("spawn")) as pool:
            results = [row for batch in pool.map(score_cpu, cases) for row in batch]
    summary = {}
    for r in results:
        key = f'{r["set"]}/{r["block"]}/{r["style"]}'
        stats = summary.setdefault(key, {"passed": 0, "scored": 0, "not_applicable": 0, "failed_checks": Counter()})
        if r["pass"] is None:
            stats["not_applicable"] += 1
            continue
        stats["passed"] += r["pass"]
        stats["scored"] += 1
        stats["failed_checks"].update(c["name"] for c in r["checks"] if not c["pass"])
    (out / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in results), encoding="utf-8")
    save_json(out / "summary.json", summary)
    if errors:
        save_json(out / "errors.json", errors)
        raise RuntimeError("block execution failed for " + ", ".join(errors))
    (out / "errors.json").unlink(missing_ok=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", nargs=2, action="append", metavar=("LABEL", "DIR"), required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--phase", choices=("cpu", "gpu"), required=True)
    parser.add_argument("--limit", type=int, help="cap each set for a smoke run")
    parser.add_argument("-j", "--jobs", type=int, default=4)
    parser.add_argument("--resume", action="store_true", help="reuse completed GPU block results in the output folder")
    args = parser.parse_args()
    print(json.dumps(run(dict(args.data), args.out, args.phase, limit=args.limit, jobs=args.jobs,
                         resume=args.resume), indent=2))
