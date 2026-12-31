"""Contact sheet of `region_variant` steps from finished runs: one row per picture, one column per engine and variant.

Step ids are CASE_ENGINE. Each cell shows the region with its surroundings, the part over a checkerboard and the
measured checks. For people to look at; it decides nothing.

    "$PY" eval/artpipe/blocks/regionvariant/compare.py --out SHEET.png [--cell 420] MANIFEST...
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3] / "tools/artpipe"))


def checker(part, step=12):
    h, w = part.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w] // step
    base = np.where(((xx + yy) % 2)[..., None], 205, 245).astype(np.uint8).repeat(3, 2)
    import region_variant
    return region_variant.over(part, base)


def collect(manifests):
    rows = {}
    for path in manifests:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
        for step in doc["steps"]:
            folder = Path(path).parent / step["id"]
            if (folder / "variants.json").is_file():
                rec = json.loads((folder / "variants.json").read_text(encoding="utf-8"))
                case = step["id"][: -len(rec["engine"]) - 1]
                rows.setdefault(case, []).append((rec, folder))
    return rows


def view(folder, rec):
    """Crop box around the region: half its size again on every side."""
    with Image.open(folder / rec["region"]) as im:
        x0, y0, x1, y1 = im.convert("L").getbbox()
        w, h = im.size
    m = max(24, int(0.5 * max(x1 - x0, y1 - y0)))
    return max(0, x0 - m), max(0, y0 - m), min(w, x1 + m), min(h, y1 + m)


def fit(img, cell):
    k = min(cell / img.width, cell / img.height)
    return img.resize((max(1, round(img.width * k)), max(1, round(img.height * k))), Image.Resampling.LANCZOS)


def source_of(folder, rec):
    """The original picture: the composite with the pasted region put back from the crop given to the engine."""
    first = rec["variants"][0]
    comp = Image.open(folder / first["composite"]).convert("RGB")
    work = folder / "work/01"
    box = json.loads((work / "paste.json").read_text(encoding="utf-8"))["box"]
    with Image.open(work / "crop/input.png") as crop:
        comp.paste(crop.convert("RGB"), tuple(box[:2]))
    return comp


def sheet(rows, out, cell=420):
    columns = max(1 + sum(len(rec["variants"]) for rec, _ in recs) for recs in rows.values())
    line = cell + 54
    img = Image.new("RGB", (columns * (cell + 8), 2 * line * len(rows)), "white")
    draw = ImageDraw.Draw(img)
    for r, (case, recs) in enumerate(rows.items()):
        y = 2 * line * r
        rec, folder = recs[0]
        box = view(folder, rec)
        src = source_of(folder, rec)
        with Image.open(folder / rec["region"]) as im:
            edge = im.convert("L").getbbox()
        marked = src.copy()
        ImageDraw.Draw(marked).rectangle([edge[0], edge[1], edge[2] - 1, edge[3] - 1], outline=(255, 0, 255), width=2)
        img.paste(fit(marked.crop(box), cell), (0, y + 50))
        draw.text((4, y + 4), f"{case}: original", fill="black")
        x = cell + 8
        for rec, folder in recs:
            for v in rec["variants"]:
                c = v["checks"]
                reg = c["registration"] or {}
                draw.text((x + 4, y + 4), f"{rec['engine']} seed {v['seed']}\nshift {reg.get('shift_px')} left {reg.get('residual_px')} "
                          f"changed {c['changed_share']}\ntouch {c['boundary']['touch']} spill {c['boundary']['spill']} "
                          f"seam {c['seam_band']}", fill="black")
                img.paste(fit(Image.open(folder / v["composite"]).convert("RGB").crop(box), cell), (x, y + 50))
                part = np.asarray(Image.open(folder / v["part"]).convert("RGBA").crop(box))
                img.paste(fit(Image.fromarray(checker(part)), cell), (x, y + line + 50))
                x += cell + 8
    img.save(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("manifests", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cell", type=int, default=420)
    args = ap.parse_args(argv)
    rows = collect(args.manifests)
    sheet(rows, args.out, args.cell)
    print(json.dumps({"ok": True, "sheet": args.out, "cases": {k: len(v) for k, v in rows.items()}}))


if __name__ == "__main__":
    main()
