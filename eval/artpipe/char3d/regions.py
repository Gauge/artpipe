"""Line-art regions as element masks (CPU): outlines split the figure into closed regions with flat fills,
and each located element grows from the region under its point over neighbours of similar colour inside
its box. Boundaries then follow the drawn lines instead of a segmentation model's soft edge.

  python eval/artpipe/char3d/regions.py --segment DIR --out DIR [--de 14] [--canny 40 100]
"""
import argparse
import json
from collections import deque
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def line_regions(rgb, fg, canny=(40, 100), dark=25, min_px=30):
    """Label map of closed regions between outlines (0 = background), plus mean Lab colour per label."""
    import cv2
    from skimage.color import rgb2lab

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), *canny) > 0
    local = cv2.blur(gray.astype(np.float32), (15, 15))
    ink = ndi.binary_dilation(gray.astype(np.float32) < local - dark, iterations=1)
    lines = ndi.binary_dilation(edges, iterations=1) | ink
    lab_map, n = ndi.label(fg & ~lines)
    sizes = np.bincount(lab_map.ravel(), minlength=n + 1)
    small = sizes < min_px
    small[0] = True
    keep = ~small[lab_map] & (lab_map > 0)
    _, (iy, ix) = ndi.distance_transform_edt(~keep, return_indices=True)
    lab_map = np.where(fg, lab_map[iy, ix], 0)
    lab_map, _, _ = relabel(lab_map)
    lab = rgb2lab(rgb)
    n = lab_map.max()
    cnt = np.maximum(np.bincount(lab_map.ravel(), minlength=n + 1), 1)
    mean = np.stack([np.bincount(lab_map.ravel(), weights=lab[..., k].ravel(), minlength=n + 1) / cnt
                     for k in range(3)], -1)
    closed, _ = ndi.label(fg & ~ink)
    _, (iy, ix) = ndi.distance_transform_edt(closed == 0, return_indices=True)
    closed = np.where(fg, closed[iy, ix], 0)
    area = np.zeros(n + 1, int)
    for r in range(1, n + 1):
        vals = closed[lab_map == r]
        area[r] = np.bincount(vals).argmax() if len(vals) else 0
    return lab_map, mean, area


def relabel(lab_map):
    from skimage.segmentation import relabel_sequential

    return relabel_sequential(lab_map)


def adjacency(lab_map):
    pairs = set()
    for a, b in ((lab_map[:, :-1], lab_map[:, 1:]), (lab_map[:-1, :], lab_map[1:, :])):
        m = (a != b) & (a > 0) & (b > 0)
        for x, y in zip(a[m].tolist(), b[m].tolist()):
            pairs.add((x, y))
            pairs.add((y, x))
    adj = {}
    for x, y in pairs:
        adj.setdefault(x, set()).add(y)
    return adj


def grow(lab_map, mean, adj, seed, box, de, inside=0.5, area=None):
    """Regions reachable from the seed through neighbours within de (Lab) of the seed colour, mostly in the box."""
    x0, y0, x1, y1 = box
    inbox = np.zeros(lab_map.shape, bool)
    inbox[int(y0):int(y1) + 1, int(x0):int(x1) + 1] = True
    n = lab_map.max()
    tot = np.bincount(lab_map.ravel(), minlength=n + 1)
    ins = np.bincount(lab_map[inbox].ravel(), minlength=n + 1)
    ok = lambda r: ins[r] >= inside * tot[r]
    chosen, todo = {seed}, deque([seed])
    while todo:
        r = todo.popleft()
        for q in adj.get(r, ()):
            if (q not in chosen and ok(q) and np.linalg.norm(mean[q] - mean[seed]) < de
                    and (area is None or area[q] == area[seed])):
                chosen.add(q)
                todo.append(q)
    return np.isin(lab_map, list(chosen))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--segment", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--de", type=float, default=14.0)
    ap.add_argument("--canny", type=int, nargs=2, default=(40, 100))
    args = ap.parse_args()
    from view_segment import figure_mask, write_results

    seg, out = Path(args.segment), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for inv_path in sorted(seg.glob("*_inventory.json")):
        res = json.loads(inv_path.read_text())
        stem = inv_path.name[:-len("_inventory.json")]
        rgba = np.array(Image.open(res["image"]).convert("RGBA"))
        rgb = rgba[..., :3]
        fg = figure_mask(rgba)
        lab_map, mean, area = line_regions(rgb, fg, tuple(args.canny))
        adj = adjacency(lab_map)
        Image.fromarray((lab_map * 37 % 251).astype(np.uint8)).save(out / f"{stem}_regions.png")
        h, w = lab_map.shape
        items = []
        for el in res["elements"]:
            b, p = el.get("bbox_2d"), el.get("point_2d")
            if not (isinstance(b, list) and len(b) == 4):
                continue
            box = [b[0] * w / 1000, b[1] * h / 1000, b[2] * w / 1000, b[3] * h / 1000]
            box = [min(box[0], box[2]), min(box[1], box[3]), max(box[0], box[2]), max(box[1], box[3])]
            if isinstance(p, list) and len(p) == 2:
                px, py = int(min(p[0] * w / 1000, w - 1)), int(min(p[1] * h / 1000, h - 1))
            else:
                px, py = int((box[0] + box[2]) / 2), int((box[1] + box[3]) / 2)
            seed = lab_map[py, px]
            if seed == 0:
                ys, xs = np.nonzero(lab_map[int(box[1]):int(box[3]) + 1, int(box[0]):int(box[2]) + 1])
                if not len(ys):
                    continue
                k = np.argmin((ys + box[1] - py) ** 2 + (xs + box[0] - px) ** 2)
                seed = lab_map[int(ys[k] + box[1]), int(xs[k] + box[0])]
            el = {k: v for k, v in el.items() if k not in ("mask", "id", "overlapped")}
            items.append((el, grow(lab_map, mean, adj, seed, box, args.de, area=area)))
        res = {"image": res["image"], "view": res.get("view"), "method": "line regions grown from grounded points",
               "elements": [el for el, _ in items], "_masks": items, "_out": str(out), "_stem": stem}
        write_results([res], out)
        print(stem, len(items), "elements,", lab_map.max(), "regions")


if __name__ == "__main__":
    sys.exit(main())
