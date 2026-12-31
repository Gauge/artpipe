"""Build `pose_scenes`: posed people, animals and shapes with known points for the keypoints bench.

    "$PY" eval/artpipe/blocks/keypoints/build_cases.py --mesh hm08.obj --rig mpfb2.tar.gz [--photos VALIDATION_ROOT]
        [--animals DIR] [--root DIR]

`--photos` gives photographic backdrops (`scenes` set). `--animals` holds the ten generated pictures that
`animal_marks.json` marks by hand; without them the animal cases are left out.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[3] / "tools/artpipe"))

import harness  # noqa: E402
import pose_scenes as ps  # noqa: E402

SET = "pose_scenes"
PHOTOS = ("photoreal_street", "photoreal_clearing")
LICENCE = "procedural render of the CC0 hm08 body"
_BODY = None


def jobs(photos):
    n = 0
    for i, style in enumerate(ps.STYLES):
        for j, pose in enumerate(ps.POSES):
            back = "flat" if (i + j) % 3 or style == "photoreal" else "none"
            if style == "photoreal" and photos and j % 2:
                back = "photo"
            yield {"id": f"{style}_{pose}", "kind": "person", "style": style, "pose": pose, "seed": n, "head": 1.0, "backdrop": back}
            n += 1
        for pose in ("a_pose", "walk"):
            yield {"id": f"{style}_{pose}_bighead", "kind": "person", "style": style, "pose": pose, "seed": n, "head": 1.9, "backdrop": "flat"}
            n += 1
        for j, shape in enumerate(ps.SHAPES):
            yield {"id": f"{style}_{shape}", "kind": "object", "style": style, "shape": shape, "seed": n,
                   "angle": (0, 0, 0, 35, -20)[(i + j) % 5], "backdrop": "flat" if (i + j) % 2 else "none"}
            n += 1


def build(args):
    global _BODY
    root, job, opts = args
    folder = Path(root) / SET / "cases" / job["id"]
    folder.mkdir(parents=True, exist_ok=True)
    row = {"id": job["id"], "style": job["style"], "image": f"cases/{job['id']}/image.png", "licence": LICENCE,
           "source": {"kind": "procedural", "recipe": job}}
    back = {"none": None, "flat": ps.BACKS.get(job["style"], (200, 200, 205))}.get(job["backdrop"])
    if job["kind"] == "object":
        picture, answer = ps.shape(job["shape"], job["angle"], job["style"], seed=job["seed"], backdrop=back)
        x0, y0, x1, y1 = answer["box"]
        row.update(subject="object", vars={"kind": "object", "backdrop": job["backdrop"], "pose": None, "proportions": None})
        answer = json.loads(json.dumps(answer, default=float))
    else:
        if _BODY is None:
            _BODY = ps.Body(opts["mesh"], opts["rig"])
        if job["backdrop"] == "photo":
            with Image.open(Path(opts["photos"]) / "scenes/cases" / PHOTOS[job["seed"] % 2] / "image.png") as im:
                w, h = ps.SIZE
                im = im.convert("RGB")
                k = max(w / im.width, h / im.height)
                im = im.resize((round(im.width * k), round(im.height * k)))
                back = np.asarray(im.crop((im.width // 3, 0, im.width // 3 + w, h)))
        picture, answer, mask = ps.figure(_BODY, job["pose"], job["style"], seed=job["seed"], head_scale=job["head"], backdrop=back)
        ys, xs = np.nonzero(mask)
        x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
        row.update(subject="character", vars={"kind": "person", "backdrop": job["backdrop"], "pose": job["pose"],
                                              "proportions": "big_head" if job["head"] > 1 else "adult"})
    Image.fromarray(picture).save(folder / "image.png")
    return {**row, "answer": answer, "size_px": float(max(x1 - x0, y1 - y0))}


def animals(root, source):
    marks = json.loads((HERE / "animal_marks.json").read_text(encoding="utf-8"))
    for name, row in marks["pictures"].items():
        folder = Path(root) / SET / "cases" / f"animal_{name}"
        folder.mkdir(parents=True, exist_ok=True)
        with Image.open(Path(source) / f"{name}.png") as im:
            im.convert("RGB").save(folder / "image.png")
        xs, ys = zip(*(p[:2] for p in row["points"].values()))
        yield {"id": f"animal_{name}", "style": name.rsplit("_", 1)[0], "subject": "character", "image": f"cases/animal_{name}/image.png",
               "licence": marks["licence"], "source": {"kind": "generated", "recipe": row["recipe"]}, "answer": row["points"],
               "size_px": float(max(max(xs) - min(xs), max(ys) - min(ys))),
               "vars": {"kind": "animal", "backdrop": row["backdrop"], "pose": None, "proportions": None}}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name in ("mesh", "rig"):
        ap.add_argument(f"--{name}", required=True)
    for name in ("photos", "animals", "root"):
        ap.add_argument(f"--{name}")
    args = ap.parse_args()
    root = Path(args.root) if args.root else harness.validation_root()
    opts = {"mesh": args.mesh, "rig": args.rig, "photos": args.photos}
    with ProcessPoolExecutor(min(10, os.cpu_count() or 1)) as pool:
        rows = list(pool.map(build, [(root, j, opts) for j in jobs(args.photos)]))
    if args.animals:
        rows += animals(root, args.animals)
    doc = {"schema": harness.SCHEMA, "set": SET, "blocks": ["keypoints"], "builder": "eval/artpipe/blocks/keypoints/build_cases.py",
           "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "cases": rows}
    (root / SET / "manifest.json").write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps({"ok": True, "cases": len(rows), "root": str(root / SET)}))


if __name__ == "__main__":
    main()
