"""Write element crops and one `./art sheet` layout per method: before (mask outlined), after,
truth or reference, with the measured numbers in the caption.

    python sheets.py CASES.json CASEDIR SCORES.json OUTDIR
"""

import json
import sys
from pathlib import Path

from PIL import Image, ImageFilter


def crop_box(mask, pad=48):
    x0, y0, x1, y1 = mask.getbbox()
    w, h = mask.size
    return max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)


def enlarge(im, factor):
    return im if factor == 1 else im.resize((im.width * factor, im.height * factor), Image.Resampling.LANCZOS)


def caption(row):
    keys = [("outside_changed", "outside px"), ("seam", "seam"), ("error_removed", "error removed"),
            ("colour_dist", "colour dist"), ("length", "tip y"), ("presence", "presence"),
            ("line_jump", "line jump"), ("pair_match", "pair match"), ("view_match", "view match"),
            ("seconds", "GPU s")]
    bits = [f"{label} {row[k]}" for k, label in keys if row.get(k) is not None]
    verdict = "fixed" if row.get("defect_gone") else "not fixed"
    return f"{verdict}; " + ", ".join(bits)


def main(cases, casedir, scores, outdir):
    outdir = Path(outdir)
    crops = outdir / "crops"
    crops.mkdir(parents=True, exist_ok=True)
    layouts = {}
    for method, rows in scores.items():
        table = []
        for c in cases:
            row = rows.get(c["name"])
            if not row:
                continue
            d = Path(casedir) / c["name"]
            mask = Image.open(d / "mask.png").convert("L")
            box = crop_box(mask)
            # The sheet never upscales, so enlarge small crops by a whole factor and say so.
            factor = max(1, 480 // max(box[2] - box[0], box[3] - box[1]))
            shown = f" (shown {factor}x)" if factor > 1 else ""
            cells = []
            before = Image.open(d / "before.png").convert("RGB").crop(box)
            edge = mask.crop(box).filter(ImageFilter.FIND_EDGES)
            outlined = before.copy()
            outlined.paste((255, 0, 0), (0, 0), edge)
            p = crops / f"{c['name']}_before.png"
            enlarge(outlined, factor).save(p)
            cells.append({"image": str(p), "caption": "before, mask in red" + shown})
            if row.get("result"):
                p = crops / f"{c['name']}_{method}.png"
                enlarge(Image.open(row["result"]).convert("RGB").resize(mask.size).crop(box), factor).save(p)
                cells.append({"image": str(p), "caption": caption(row)})
            else:
                cells.append({"empty": row.get("error", "failed")})
            if (d / "truth.png").exists():
                p = crops / f"{c['name']}_truth.png"
                enlarge(Image.open(d / "truth.png").convert("RGB").crop(box), factor).save(p)
                cells.append({"image": str(p), "caption": "original (planted case truth)"})
            else:
                cells.append({"empty": "real defect, no truth"})
            table.append({"label": c["name"], "cells": cells})
        layout = {"title": f"Local fix: {method} (local trial only)",
                  "columns": ["before", "after", "truth"], "rows": table}
        path = outdir / "layouts" / f"{method}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(layout, indent=1) + "\n")
        layouts[method] = str(path)
    return layouts


if __name__ == "__main__":
    load = lambda p: json.loads(Path(p).read_text())  # noqa: E731
    print(json.dumps(main(load(sys.argv[1]), sys.argv[2], load(sys.argv[3]), sys.argv[4]), indent=1))
