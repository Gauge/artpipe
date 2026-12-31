"""Plant known mistakes in a clean image so each local fix has ground truth.

Each case: {"name", "source", "op", "box":[x0,y0,x1,y1], "hue":[lo,hi], ...}. The planted image,
the edit mask (changed pixels grown by `grow`) and the clean source as truth are written to
OUT/NAME/{before,mask,truth}.png.

ops
- shorten: remove the bottom `fraction` of a colour selection's height inside box (a short tail)
- recolor: rotate the hue of a colour selection by `degrees` (a wrong colour)
- erase: remove a colour selection inside box (a missing accessory)
- strand: draw a curve through `points` in `color`, `width` px wide (a stray strand)
- paste: copy a colour selection inside box by `offset` (an extra element)
- double: blend a copy of box shifted by `offset` over the selection (a malformed hand)
Removed pixels are filled with OpenCV Telea inpainting, which matches flat backgrounds.
"""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import metrics  # noqa: E402


def _fill(img, hole):
    import cv2

    hole = (hole * 255).astype(np.uint8)
    hole = cv2.dilate(hole, np.ones((3, 3), np.uint8), iterations=2)
    return cv2.inpaint(img.astype(np.uint8), hole, 5, cv2.INPAINT_TELEA).astype(np.int16), hole > 0


def _sel(img, case):
    from scipy import ndimage

    sel = metrics.select(img, case["hue"], case.get("sat_min", 0.25), case.get("val_min", 0.2), case["box"])
    sel = ndimage.binary_closing(sel, iterations=1)
    if case.get("dark_lines", True):
        # Include the element's own dark outline so no ring is left behind.
        h, s, v = metrics.rgb_to_hsv(img)
        near = ndimage.binary_dilation(sel, iterations=3) & (v < 0.35)
        sel = sel | near
    return sel


def plant(case, out):
    src = metrics.load(case["source"])
    img = src.copy()
    op = case["op"]
    sel = _sel(src, case) if "hue" in case else None
    if op == "shorten":
        rows = np.nonzero(sel.any(axis=1))[0]
        top, bottom = rows.min(), rows.max()
        cut = int(round(bottom - case["cut"])) if "cut" in case else int(round(bottom - (bottom - top) * case["fraction"]))
        hole = sel.copy()
        hole[:cut] = False
        img, changed = _fill(img, hole)
    elif op == "recolor":
        import colorsys

        pix = img[sel].astype(np.float32) / 255
        out_pix = []
        for r, g, b in pix:
            h, s, v = colorsys.rgb_to_hsv(r, g, b)
            out_pix.append(colorsys.hsv_to_rgb((h + case["degrees"] / 360) % 1, s, v))
        img[sel] = (np.asarray(out_pix) * 255).round().astype(np.int16)
        changed = sel
    elif op == "erase":
        img, changed = _fill(img, sel)
    elif op == "strand":
        from PIL import ImageDraw

        canvas = Image.fromarray(img.astype(np.uint8))
        layer = Image.new("L", canvas.size, 0)
        pts = [tuple(p) for p in case["points"]]
        ImageDraw.Draw(layer).line(pts, fill=255, width=case.get("width", 3), joint="curve")
        layer_arr = np.asarray(layer) > 0
        colour = np.array(case["color"], np.int16)
        img[layer_arr] = colour
        changed = layer_arr
    elif op == "paste":
        dx, dy = case["offset"]
        ys, xs = np.nonzero(sel)
        keep = (ys + dy >= 0) & (ys + dy < img.shape[0]) & (xs + dx >= 0) & (xs + dx < img.shape[1])
        ys, xs = ys[keep], xs[keep]
        img[ys + dy, xs + dx] = src[ys, xs]
        changed = np.zeros(sel.shape, bool)
        changed[ys + dy, xs + dx] = True
    elif op == "double":
        dx, dy = case["offset"]
        x0, y0, x1, y1 = case["box"]
        region = np.zeros(src.shape[:2], bool)
        region[y0:y1, x0:x1] = True
        shifted = np.roll(np.roll(src, dy, axis=0), dx, axis=1)
        moved_sel = np.roll(np.roll(sel, dy, axis=0), dx, axis=1) & region
        img[moved_sel] = shifted[moved_sel]
        changed = moved_sel
    else:
        raise ValueError(op)
    changed = changed & (np.abs(img - src).max(axis=2) > 0)
    from scipy import ndimage

    mask = ndimage.binary_dilation(changed, iterations=case.get("grow", 10))
    if "mask_extra" in case:  # Fixes that must also redraw where the element should be.
        x0, y0, x1, y1 = case["mask_extra"]
        mask[y0:y1, x0:x1] |= True
    folder = Path(out) / case["name"]
    folder.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img.astype(np.uint8)).save(folder / "before.png")
    Image.fromarray(src.astype(np.uint8)).save(folder / "truth.png")
    Image.fromarray((mask * 255).astype(np.uint8)).save(folder / "mask.png")
    info = dict(case, changed_pixels=int(changed.sum()), mask_pixels=int(mask.sum()))
    (folder / "case.json").write_text(json.dumps(info, indent=1) + "\n")
    return info


if __name__ == "__main__":
    cases = json.loads(Path(sys.argv[1]).read_text())
    for c in (c for c in cases if "op" in c):
        print(json.dumps({k: plant(c, sys.argv[2])[k] for k in ("name", "changed_pixels", "mask_pixels")}))
