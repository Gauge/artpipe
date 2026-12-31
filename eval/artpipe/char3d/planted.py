"""Planted-element benchmark on a character's own reference views: exact 2D ground truth.

Each case pastes a real element cutout (from the character's inventory) onto one of its views at a new
place on the figure. The untouched view is the exact removal truth, and the pasted alpha is the exact
mask truth.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageFilter
from scipy.ndimage import binary_dilation, distance_transform_edt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

REGIONS = ((0.16, "head"), (0.34, "chest"), (0.50, "waist"), (0.82, "skirt or legs"), (1.01, "feet"))


def region_word(mask, fg, yaw):
    from view_segment import geo_side

    ys = np.nonzero(fg)[0]
    h = (np.nonzero(mask)[0].mean() - ys.min()) / max(ys.max() - ys.min(), 1)
    where = next(w for t, w in REGIONS if h < t)
    side = geo_side(mask, fg, yaw, "center")
    return where + (f", on the character's {side} side" if side in ("left", "right") else "")


def cmd_make(args):
    from view_segment import figure_mask

    inv = json.loads(Path(args.inventory).read_text())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    views = {v["id"]: v for v in inv["views"]}
    rgba_map = {k: np.array(Image.open(v["image"]).convert("RGBA")) for k, v in views.items()}
    imgs = {k: im[..., :3] for k, im in rgba_map.items()}
    fgs = {k: figure_mask(im) for k, im in rgba_map.items()}
    donors = []
    for e in inv["elements"]:
        if e["type"] not in args.types:
            continue
        for vid, ve in e["views"].items():
            if not ve.get("mask"):
                continue
            mp = Path(ve["mask"])
            if not mp.is_absolute():
                mp = Path(args.inventory).parent / mp
            m = np.array(Image.open(mp)) > 127
            frac = m.sum() / m.size
            if args.min_frac <= frac <= args.max_frac:
                donors.append((e, vid, m))
    if not donors:
        raise SystemExit("no donor elements of the requested types and size")
    faces = {}
    for e in inv["elements"]:
        if e["type"] == "face":
            for vid, ve in e["views"].items():
                if ve.get("mask"):
                    mp = Path(ve["mask"])
                    if not mp.is_absolute():
                        mp = Path(args.inventory).parent / mp
                    faces[vid] = np.array(Image.open(mp)) > 127
    cases, ground = [], []
    for vid, v in views.items():
        fg = fgs[vid]
        H, W = fg.shape
        for k in range(args.per_view):
            for _ in range(400):
                eids = sorted({d[0]["id"] for d in donors})
                pick = eids[rng.integers(len(eids))]
                pool = [d for d in donors if d[0]["id"] == pick]
                e, dvid, m = pool[rng.integers(len(pool))]
                ys, xs = np.nonzero(m)
                crop = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
                rgb = imgs[dvid][ys.min():ys.max() + 1, xs.min():xs.max() + 1]
                h, w = crop.shape
                y0, x0 = rng.integers(0, H - h), rng.integers(0, W - w)
                place = np.zeros_like(fg)
                place[y0:y0 + h, x0:x0 + w] = crop
                own_mask_path = e["views"].get(vid, {}).get("mask")
                if own_mask_path and not Path(own_mask_path).is_absolute():
                    own_mask_path = Path(args.inventory).parent / own_mask_path
                if (fg[place].mean() < 0.97
                        or (vid in faces and (place & binary_dilation(faces[vid], iterations=8)).any())
                        or (own_mask_path and (place & (np.array(Image.open(own_mask_path)) > 127)).any())):
                    continue
                break
            else:
                continue
            cid = f"{vid}-{k}"
            d = out / cid
            d.mkdir(exist_ok=True)
            alpha = Image.fromarray((place * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.7))
            a = np.array(alpha).astype(float)[..., None] / 255
            src = np.zeros_like(imgs[vid])
            src[y0:y0 + h, x0:x0 + w] = rgb
            iy, ix = distance_transform_edt(~place, return_distances=False, return_indices=True)
            src = src[iy, ix]
            planted = (imgs[vid] * (1 - a) + src * a).round().astype(np.uint8)
            Image.fromarray(planted).save(d / "planted.png")
            truth = np.array(alpha) > 127
            Image.fromarray((truth * 255).astype(np.uint8)).save(d / "alpha.png")
            words = [w for w in e["id"].replace("-", "_").split("_") if w not in ("left", "right", "front", "back", "center")]
            desc = words[-1] if words else e["name"]
            where = region_word(truth, fg, v["yaw"])
            cases.append({"id": cid, "view": vid, "yaw": v["yaw"], "clean": v["image"], "planted": str(d / "planted.png"),
                          "alpha": str(d / "alpha.png"), "donor": e["id"], "donor_view": dvid, "type": e["type"],
                          "desc": desc, "where": where, "area_px": int(truth.sum()), "box": [int(x0), int(y0), int(w), int(h)]})
            ground.append({"element": "extra-item", "type": e["type"], "side": "center",
                           "views": {cid: f"an extra {desc} on the {where}"}})
    merged = {"element": "extra-item", "type": "accessory", "side": "center",
              "views": {k: g["views"][k] for g in ground for k in g["views"]}}
    (out / "ground.json").write_text(json.dumps([merged], indent=1))
    (out / "ground_map.json").write_text(json.dumps(
        [{"image": c["planted"], "view": str(int(c["yaw"])), "out": str(out / "segment"), "stem": c["id"]} for c in cases],
        indent=1))
    (out / "cases.json").write_text(json.dumps({"inventory": str(args.inventory), "cases": cases}, indent=1))
    print(len(cases), "cases", out / "cases.json")


def cmd_score(args):
    from view_segment import boundary_f

    data = json.loads(Path(args.cases).read_text())
    rows = []
    for c in data["cases"]:
        A = np.array(Image.open(c["alpha"])) > 127
        row = {"id": c["id"], "type": c["type"], "area_px": c["area_px"]}
        if args.segment:
            segd = Path(args.segment)
            f = segd / f"{c['id']}_inventory.json"
            els = json.loads(f.read_text())["elements"] if f.exists() else []
            masks = [np.array(Image.open(segd / el["mask"])) > 127 for el in els if el.get("mask")]
            P = np.logical_or.reduce(masks) if masks else np.zeros_like(A)
            row["iou"] = round(float((P & A).sum() / max((P | A).sum(), 1)), 3)
            row["bf"] = round(boundary_f(P, A), 3)
        rows.append(row)
    summary = {}
    if args.segment:
        summary["iou_median"] = float(np.median([r["iou"] for r in rows]))
        summary["bf_median"] = float(np.median([r["bf"] for r in rows]))
        summary["found@0.5"] = float(np.mean([r["iou"] >= 0.5 for r in rows]))
    out = Path(args.out or Path(args.cases).parent / f"score-{args.method or 'segment'}.json")
    out.write_text(json.dumps({"method": args.method, "segment": args.segment, "summary": summary, "cases": rows}, indent=1))
    print(json.dumps(summary), out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--inventory", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--per-view", type=int, default=3)
    m.add_argument("--seed", type=int, default=5)
    m.add_argument("--types", nargs="+", default=["accessory"])
    m.add_argument("--min-frac", type=float, default=0.0008)
    m.add_argument("--max-frac", type=float, default=0.012)
    s = sub.add_parser("score")
    s.add_argument("--cases", required=True)
    s.add_argument("--method")
    s.add_argument("--segment")
    s.add_argument("--out")
    args = ap.parse_args()
    return {"make": cmd_make, "score": cmd_score}[args.cmd](args) or 0


if __name__ == "__main__":
    sys.exit(main())
