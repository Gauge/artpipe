"""Paint left in a whole picture, engine cpu against marigold: each rendered key is given as one flat picture.

    PY eval/artpipe/blocks/lightkeys/build_cases.py --root KEYS --holdout --size 640 512 --seed 9100 -j 8
    PY eval/artpipe/blocks/lightsplit/whole.py KEYS OUT       (one card booking for all pictures)

Per picture: `albedo_de`, CIEDE2000 of the albedo against the true paint after one gain, and `leak`, the slope of
log(albedo / true paint) against log(true light): 1 when all the light is still in the paint, 0 when none is."""

import json
from pathlib import Path
import statistics
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parents[3] / "tools/artpipe")]

import harness  # noqa: E402
import light_scenes  # noqa: E402
import light_split  # noqa: E402
import scoring  # noqa: E402


def true_paint(case):
    """(H, W, 3) uint8: the front layer's own paint at each pixel."""
    keys, doc = light_scenes.load_truth(case["files"])
    paint = None
    for name in doc["layers"]:                     # back to front
        rgb, a = keys[name]["albedo"].astype(float), keys[name]["alpha"][..., None] / 255.0
        paint = rgb if paint is None else rgb * a + paint * (1 - a)
    return np.rint(paint).astype(np.uint8)


def measure(albedo, paint, source):
    p, t, s = (light_split.to_linear(a) for a in (albedo, paint, source))
    gain = np.clip((p * t).sum() / max((p * p).sum(), 1e-9), .25, 4)
    fitted = np.rint(light_split.encode(np.clip(p * gain, 0, 1)) * 255).astype(np.uint8)
    lp, lt, ls = (np.maximum(light_split.luminance(a), 1e-4) for a in (p, t, s))
    use = lt > .01
    light, left = np.log(ls / lt)[use], np.log(lp / lt)[use]
    cov = np.cov(light, left)
    return {"albedo_de": round(float(scoring._de(fitted, paint).mean()), 2), "leak": round(float(cov[0, 1] / cov[0, 0]), 3)}


def main(keys, out):
    from PIL import Image
    from capabilities.light_split.run import model_split
    import light_models

    out, rows, paths = Path(out).resolve(), [], []
    out.mkdir(parents=True, exist_ok=True)
    cases = harness.load_cases(Path(keys), block="lightsplit")
    for i, case in enumerate(cases):
        paths.append(out / f"{i:02d}.source.png")
        Image.open(case["image"]).convert("RGBA").save(paths[-1])
    for i, (case, path, maps) in enumerate(zip(cases, paths, light_models.maps(paths, priority=0), strict=True)):
        source, paint = np.asarray(Image.open(path)), true_paint(case)
        found = {"cpu": light_split.split(source, None, seed=1), "marigold": model_split(source, None, maps, 1)}
        found = {name: split.layers[0].albedo for name, split in found.items()}
        rows.append({"case": case["id"], **{name: measure(a, paint, source[..., :3]) for name, a in found.items()}})
        Image.fromarray(np.hstack((source[..., :3], paint, *found.values()))).save(out / f"{i:02d}.png")
        print(json.dumps(rows[-1]), flush=True)
    total = {name: {key: round(statistics.median(r[name][key] for r in rows), 3) for key in ("albedo_de", "leak")}
             for name in ("cpu", "marigold")}
    better = {key: sum(r["marigold"][key] < r["cpu"][key] for r in rows) for key in ("albedo_de", "leak")}
    doc = {"cases": len(rows), "median": total, "marigold_better": better, "rows": rows}
    (out / "whole.json").write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps({k: doc[k] for k in ("cases", "median", "marigold_better")}))


if __name__ == "__main__":
    main(*sys.argv[1:])
