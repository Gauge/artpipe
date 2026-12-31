"""Angle between litsprite's normals and the true ones, for each method on sprites rendered from models (render.py).

    PY measure.py job SPRITES JOB.json          the depth pictures come from the card: run JOB.json first
    PY measure.py score SPRITES RUN_FOLDER OUT.json

`flat` is the score of no relief at all. Edge pixels are left out: they mix two surfaces."""
import json
from pathlib import Path
import resource
import statistics
import sys
import tempfile
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import litsprite  # noqa: E402

LIGHTS = [[-1, 0, 1], [1, 0, 1], [0, 1, 1], [0, -1, 1]]
SETTINGS = {"bevel": [{}, {"strength": 2}, {"strength": 3}, {"strength": 6}],
            "luminance": [{}, {"blur": 1, "strength": 12}, {"blur": 3, "strength": 12}, {"blur": 5, "strength": 30}],
            "depth": [{}, *({"blur": b, "strength": s} for b in (2, 5) for s in (50, 100, 200, 400))],
            "photometric": [{}]}


def folders(root):
    return sorted(p.parent for p in Path(root).glob("*/normal.png"))


def job(root, path):
    steps = [{"id": f.name, "kind": "litsprite", "method": "depth", "input": str((f / "sprite.png").resolve().relative_to(ROOT))}
             for f in folders(root)]
    Path(path).write_text(json.dumps({"steps": steps}, indent=1) + "\n")


def normals(path):
    import cv2

    n = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)[..., 2::-1].astype(np.float32)
    n = n / (65535 if n.max() > 255 else 255) * 2 - 1
    return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)


def angle(a, b, use):
    return np.degrees(np.arccos(np.clip((a * b).sum(-1), -1, 1)))[use]


def score(root, run, out):
    from PIL import Image
    from scipy import ndimage

    rows = {}
    for folder in folders(root):
        alpha = np.asarray(Image.open(folder / "sprite.png"))[..., 3]
        use, true = ndimage.binary_erosion(alpha == 255, iterations=2), normals(folder / "normal.png")
        rows[folder.name] = found = {"flat": {"default": round(float(angle(np.array([0, 0, 1.0]), true, use).mean()), 1)}}
        depth = np.asarray(Image.open(Path(run) / folder.name / "height.png").convert("L"), np.float32) / 255
        litsprite._depths = lambda *a, depth=depth: iter([depth])
        for method, choices in SETTINGS.items():
            for setting in choices:
                step = {"kind": "litsprite", "method": method, "input": str(folder / "sprite.png"), **setting}
                if method == "photometric":
                    step.update(input=[str(folder / f"light{i}.png") for i in range(4)], lights=LIGHTS)
                with tempfile.TemporaryDirectory() as tmp:
                    start = time.monotonic()
                    litsprite.litsprite(step, Path(tmp) / "out", Path, None)
                    took = time.monotonic() - start
                    made = next((Path(tmp) / "out").glob("normal*/0000.png"), Path(tmp) / "out/normal.png")      # a list gives folders
                    name = " ".join(f"{k}={v}" for k, v in setting.items()) or "default"
                    found.setdefault(method, {})[name] = round(float(angle(normals(made), true, use).mean()), 1)
                    found[method].setdefault("seconds", round(took, 2))
    summary = {m: {s: round(statistics.mean(r[m][s] for r in rows.values()), 2) for s in next(iter(rows.values()))[m]}
               for m in next(iter(rows.values()))}
    doc = {"mean_degrees": summary, "memory_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024), "sprites": rows}
    Path(out).write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps(doc["mean_degrees"], indent=1), doc["memory_mib"], "MiB")


if __name__ == "__main__":
    {"job": job, "score": score}[sys.argv[1]](*sys.argv[2:])
