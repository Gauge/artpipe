"""Paired resolution comparison with global albedo fits and existing light-split gates."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lightkeys.build_cases import harness, layerset, light_split  # noqa: E402
from lightkeys.gpu_batch import gpu_batch  # noqa: E402


def albedo_alignment(keys, roles, prediction):
    """Fit one scalar and one RGB diagonal per image in linear RGB, then score ΔE00."""
    from checks import colour

    pairs = []
    for ls in prediction.layers:
        if ls.name not in keys or roles[ls.name] in ("effect", "shadow"):
            continue
        key = keys[ls.name]
        sel = (key["visible"] >= .5) & (key["alpha"] > 0)
        if sel.sum() >= 30:
            pairs.append((ls.albedo[sel], key["albedo"][sel]))
    if not pairs:
        return {}
    pred, truth = (np.concatenate(arrays) for arrays in zip(*pairs))
    p, t = light_split.to_linear(pred), light_split.to_linear(truth)
    product, squared = (p*t).sum(0), (p*p).sum(0)
    gains = [np.clip(product.sum() / max(squared.sum(), 1e-9), .25, 4),
             np.clip(product / np.maximum(squared, 1e-9), .25, 4)]
    true_lab = colour.srgb_to_lab(truth, scale="byte")

    def error(gain):
        adjusted = np.rint(light_split.encode(np.clip(p * gain, 0, 1)) * 255).astype(np.uint8)
        return round(float(colour.delta_e(colour.srgb_to_lab(adjusted, scale="byte"), true_lab).mean()), 4)

    return {"albedo_de_global": error(gains[0]), "albedo_de_global_rgb": error(gains[1]),
            "albedo_global_gain": float(gains[0]), "albedo_global_rgb_gain": gains[1].tolist()}


def evaluate(task):
    tag, case, engine, inference = task
    from PIL import Image

    suite = harness.load_suite("lightsplit")
    import light_scenes
    import scoring

    lit = layerset.load(case["files"]["layerset"])
    keys, doc = light_scenes.load_truth(case["files"])
    with Image.open(case["image"]) as im:
        source = np.asarray(im.convert("RGBA"))
    if engine == "cpu":
        control = scoring.answer_key_split(lit, keys, doc)
        preds = [("answer_key", control)]
    else:
        neural_normal, neural_albedo = (np.load(path, allow_pickle=False) for path in inference)
        preds = []
    for variant, (backend, opts) in suite.VARIANTS.items():
        if backend == engine:
            extra = {}
            if engine == "marigold":
                extra["normal_map"] = neural_normal
                if opts["engine"] == "marigold":
                    extra["albedo"] = neural_albedo
            preds.append((variant, light_split.split(source, lit, **opts, **extra)))
    rows = []
    for variant, pred in preds:
        metrics = scoring.score(keys, doc, pred, source)
        metrics.update(albedo_alignment(keys, doc["roles"], pred))
        checks = [harness.score(c) for c in scoring.checks(metrics)]
        rows.append({"set": tag, "case": case["id"], "style": case["style"], "variant": variant,
                     "engine": engine, "size": [lit.width, lit.height], "pass": all(c["pass"] for c in checks),
                     "checks": checks, "metrics": metrics})
    return rows


def infer(cases, out):
    """Checkpoint each model batch so a later stage can retry without another GPU lease."""
    import light_models

    cache = out / "inference"
    cache.mkdir(exist_ok=True)
    ids = []
    for tag, case in cases:
        with open(case["image"], "rb") as f:
            digest = hashlib.sha256(f.read()).hexdigest()
        ids.append([tag, case["id"], digest])
    signature = {"cases": ids, "models": light_models.MODELS, "steps": light_models.STEPS,
                 "resolution": light_models.RESOLUTION}
    marker = cache / "inputs.json"
    if marker.exists() and json.loads(marker.read_text()) != signature:
        raise ValueError("inference folder belongs to different inputs or model settings")
    marker.write_text(json.dumps(signature, indent=2) + "\n", encoding="utf-8")
    normals = [cache / f"{i:03d}.normal.npy" for i in range(len(cases))]
    albedos = [cache / f"{i:03d}.albedo.npy" for i in range(len(cases))]
    images = [case["image"] for _, case in cases]
    for stage, paths, predict in (("intrinsics", albedos, light_models.intrinsics),
                                  ("normals", normals, light_models.normals)):
        done = cache / f"{stage}.complete"
        if not done.is_file() or not all(p.is_file() for p in paths):
            with gpu_batch(f"marigold-{stage}", light_models.VRAM_MIB):
                batch = predict(images, priority=1)
            for path, result in zip(paths, batch, strict=True):
                np.save(path, result["albedo"] if stage == "intrinsics" else result)
            done.touch()
            del batch
        print(f"Marigold {stage} ready for {len(paths)} cases", flush=True)
    return list(zip(normals, albedos))


def run(datasets, out, engine, jobs=4):
    cases = [(tag, case) for tag, root in datasets.items()
             for case in harness.load_cases(root, block="lightsplit")]
    if not cases:
        raise ValueError("no light-split cases found")
    out.mkdir(parents=True, exist_ok=True)
    paths = infer(cases, out) if engine == "marigold" else [None] * len(cases)
    tasks = [(tag, case, engine, path) for (tag, case), path in zip(cases, paths, strict=True)]
    rows = []
    with ProcessPoolExecutor(max_workers=jobs, mp_context=get_context("spawn")) as pool:
        with (out / "results.jsonl").open("w", encoding="utf-8") as raw:
            for batch in pool.map(evaluate, tasks):
                raw.write("".join(json.dumps(row) + "\n" for row in batch))
                raw.flush()
                rows.extend(batch)
    summary = {}
    metrics = ("albedo_de_raw", "albedo_de_global", "albedo_de_global_rgb", "albedo_de", "leak",
               "relight_de", "normal_skill", "normal_deg", "light_deg", "recomposite_mean")
    for tag in datasets:
        members = [r for r in rows if r["set"] == tag]
        summary[tag] = {}
        for variant in sorted({r["variant"] for r in members}):
            batch = [r for r in members if r["variant"] == variant]
            summary[tag][variant] = {
                "n": len(batch), "passed": sum(r["pass"] for r in batch),
                "median": {k: round(statistics.median(r["metrics"][k] for r in batch
                                                    if r["metrics"].get(k) is not None), 4)
                           for k in metrics if any(r["metrics"].get(k) is not None for r in batch)},
                "failed_checks": dict(Counter(c["name"] for r in batch for c in r["checks"] if not c["pass"])),
            }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", nargs=2, action="append", metavar=("LABEL", "DIR"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--engine", choices=("cpu", "marigold"), required=True)
    parser.add_argument("-j", "--jobs", type=int, default=4)
    args = parser.parse_args()
    print(json.dumps(run(dict(args.data), args.out, args.engine, args.jobs), indent=2))
