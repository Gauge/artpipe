"""Build `part_far`: pictures of `part_keys` as a small element of a canvas four times as wide and high.

The segmenter works at about 1008 px, so on a large picture a small element loses detail when the whole canvas is
asked. `part_keys` fills its canvas and cannot show that. The surroundings are the same picture, blurred, so nothing
new can be found there. Masks move with the picture and are not resampled.

    "$PY" eval/artpipe/blocks/partsplit/build_far.py [--root DIR]
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys

from PIL import Image, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SET, SOURCE, FACTOR = "part_far", "part_keys", 4
MAX_SIDE = 700      # larger sources would make canvases of over 2800 px


def place(case, source, folder, k):
    base = folder / "cases" / case["id"]
    base.mkdir(parents=True)
    with Image.open(source / case["image"]) as im:
        im = im.convert("RGB")
    w, h = im.size
    size = (w * FACTOR, h * FACTOR)
    at = ((size[0] - w) * (1 + k % 3) // 4, (size[1] - h) * (1 + k // 3 % 3) // 4)
    canvas = im.resize((w // 8, h // 8)).filter(ImageFilter.GaussianBlur(6)).resize(size, Image.Resampling.BICUBIC)
    canvas.paste(im, at)
    canvas.save(base / "image.png")
    out = {**case, "image": f"cases/{case['id']}/image.png", "props": {"size": list(size)},
           "source": {"kind": "placed", "from": f"{SOURCE}/{case['id']}"}}
    for field in ("masks", "files"):
        out[field] = {}
        for name, rel in case[field].items():
            mask = Image.new("L", size)
            with Image.open(source / rel) as m:
                mask.paste(m.convert("L"), at)
            out[field][name] = f"cases/{case['id']}/{field}_{name}.png"
            mask.save(folder / out[field][name])
    return out


def main(argv=None):
    import harness

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path)
    root = ap.parse_args(argv).root or harness.validation_root()
    folder, source = root / SET, root / SOURCE
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    doc = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    cases = [c for c in doc["cases"] if max(c["props"]["size"]) <= MAX_SIDE]
    with ThreadPoolExecutor(6) as pool:
        rows = list(pool.map(place, cases, [source] * len(cases), [folder] * len(cases), range(len(cases))))
    (folder / "manifest.json").write_text(json.dumps(
        {**{k: v for k, v in doc.items() if k != "cases"}, "set": SET, "cases": rows, "builder":
         "eval/artpipe/blocks/partsplit/build_far.py",
         "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"ok": True, "cases": len(rows), "manifest": str(folder / "manifest.json")}))


if __name__ == "__main__":
    main()
