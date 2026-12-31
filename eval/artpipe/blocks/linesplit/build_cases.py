"""Build `line_scenes`: strokes over known colour, plus line-free negatives, for the linesplit bench.

    "$PY" eval/artpipe/blocks/linesplit/build_cases.py --source VALIDATION_ROOT [--root DIR]

`--source` holds the original generated `chars`, `objects` and `scenes` sets: their line drawings give the inked cases,
their photographs give photo fills, and pictures without line art are the negatives. `corpus_*` and `licensed_*` rows
are never used.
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

import harness  # noqa: E402
import line_scenes as ls  # noqa: E402

SET = "line_scenes"
DRAWINGS = ("chars/line_art_aviator", "chars/line_art_monk", "objects/line_art_fern", "scenes/line_art_clearing",
            "scenes/line_art_street")
PHOTO = "scenes/photoreal_street"       # its road and river: photographic grain and tone without thin dark objects
PHOTO_BOX = (420, 520, 940, 864)
# Checked by eye: no drawn outlines. Mixed pictures (painted lines on some objects) are left out.
NEGATIVES = ("chars/flat_vector_courier", "chars/painterly_scholar", "chars/painterly_traveller", "chars/photoreal_artisan",
             "chars/photoreal_ranger", "chars/toon_3d_captain", "chars/toon_3d_mage", "objects/flat_vector_lantern",
             "objects/painterly_fern", "objects/painterly_lantern", "objects/photoreal_fern", "objects/photoreal_lantern",
             "objects/semi_real_fern", "objects/semi_real_lantern", "objects/toon_3d_fern", "objects/toon_3d_lantern",
             "scenes/flat_vector_clearing", "scenes/flat_vector_street", "scenes/painterly_clearing", "scenes/painterly_street",
             "scenes/photoreal_clearing", "scenes/photoreal_street", "scenes/semi_real_clearing", "scenes/semi_real_street",
             "scenes/toon_3d_clearing", "scenes/toon_3d_street")
# Generated pictures with drawn outlines; no key for the layers, so only the decision is scored.
POSITIVES = ("chars/cel_anime_apprentice", "chars/cel_anime_knight", "chars/chibi_guard", "chars/line_art_aviator",
             "chars/line_art_monk", "objects/cel_anime_fern", "objects/cel_anime_lantern", "objects/line_art_fern",
             "objects/line_art_lantern", "objects/pixel_art_fern", "objects/pixel_art_lantern", "scenes/line_art_clearing",
             "scenes/line_art_street")


def picture(source, key):
    folder = Path(source) / key.split("/")[0] / "cases" / key.split("/")[1]
    path = folder / "image.png"
    with Image.open(path if path.is_file() else folder / "clean.png") as im:
        return np.asarray(im.convert("RGB"))


def jobs():
    n = 0
    for style in ls.STYLES:
        for i, ink in enumerate(ls.INKS):
            for j in range(2):
                width = ls.WIDTHS[(i + 2 * j + ls.STYLES.index(style)) % len(ls.WIDTHS)]
                if style == "pixel_art":
                    width = (4, 8)[j]
                yield {"id": f"drawn_{style}_{ink}_{j}", "make": "drawn", "seed": 700 + n, "style": style, "ink": ink,
                       "width": width, "layer": bool((i + j) % 2)}
                n += 1
    for i, key in enumerate(DRAWINGS):
        for j, style in enumerate(("flat_vector", "cel_anime", "painterly", "photoreal")):
            yield {"id": f"inked_{key.split('_')[-1]}_{style}", "make": "inked", "seed": 900 + 10 * i + j, "style": style,
                   "ink": ls.INKS[(i + j) % len(ls.INKS)], "drawing": key}
    for truth, keys in ((False, NEGATIVES), (True, POSITIVES)):
        for key in keys:
            yield {"id": f"{'lined' if truth else 'free'}_{key.split('/')[1]}", "make": "decide", "picture": key, "truth": truth}


def build(args):
    root, source, job = args
    folder = Path(root) / SET / "cases" / job["id"]
    folder.mkdir(parents=True, exist_ok=True)
    row = {"id": job["id"], "image": f"cases/{job['id']}/image.png", "licence": ls.LICENCE,
           "source": {"kind": "procedural", "recipe": job}}
    if job["make"] == "decide":
        rgb = picture(source, job["picture"])
        style = job["picture"].split("/")[1].rsplit("_", 1)[0]
        Image.fromarray(rgb).save(folder / "image.png")
        return {**row, "style": "cel_anime" if style == "chibi" else style, "subject": job["picture"].split("/")[0][:-1].replace("char", "character"),
                "source": {"kind": "generated", "recipe": job}, "licence": "project generated validation picture",
                "vars": {"source": "picture", "ink": None, "width": None, "layer": False}, "has_line_art": job["truth"]}
    x0, y0, x1, y1 = PHOTO_BOX
    photo = picture(source, PHOTO)[y0:y1, x0:x1] if job["style"] == "photoreal" else None
    if job["make"] == "drawn":
        case = ls.drawn_case(job["seed"], style=job["style"], ink=job["ink"], width=job["width"], layer=job["layer"], photo=photo)
    else:
        case = ls.inked_case(job["seed"], picture(source, job["drawing"]), style=job["style"], ink=job["ink"], photo=photo)
    for name in ("image", "lines", "color"):
        Image.fromarray(case[name]).save(folder / f"{name}.png")
    return {**row, "style": job["style"], "subject": "synthetic", "vars": case["vars"], "has_line_art": True,
            "files": {k: f"cases/{job['id']}/{k}.png" for k in ("lines", "color")}}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", required=True)
    ap.add_argument("--root", default=None)
    args = ap.parse_args()
    root = Path(args.root) if args.root else harness.validation_root()
    with ProcessPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
        rows = list(pool.map(build, [(root, args.source, j) for j in jobs()]))
    doc = {"schema": harness.SCHEMA, "set": SET, "blocks": ["linesplit"], "builder": "eval/artpipe/blocks/linesplit/build_cases.py",
           "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "cases": rows}
    (root / SET / "manifest.json").write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps({"ok": True, "cases": len(rows), "root": str(root / SET)}))


if __name__ == "__main__":
    main()
