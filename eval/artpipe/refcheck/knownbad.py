"""Known-bad copies of a good reference set, and a runner that shows which check catches
each case and whether the fix passes repair it.

Cases (each changes one view of a copy, pixels and masks together):
  shorten   ELEMENT VIEW [FRAC]   cut the bottom FRAC (0.10) of an element, fill from the
                                  removal image or by inpainting
  recolour  ELEMENT VIEW [DEG]    rotate the element's hue by DEG (120) inside its mask
  remove    ELEMENT VIEW          delete the element from that view
  scale     VIEW [FACTOR]         scale the view about its ground point (1.03)
  speck     VIEW                  add a 3x3 dark speck in the background
  stretch   ELEMENT VIEW [FACTOR] [top|bottom]  stretch one element of a pair away from
                                  its top (default) or bottom row (1.15)
  ground    VIEW [PX]             move the whole view down (12 px)
"""
import argparse
import json
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import numpy as np
from PIL import Image
import refcheck  # noqa: E402

# Which check should catch each case.
EXPECT = {"shorten": ("rows", "hull"), "recolour": ("palette",), "remove": ("hull", "counts"),
          "scale": ("framing",), "speck": ("faults",), "stretch": ("pairs", "rows", "hull"), "ground": ("framing",)}
DETERMINISTIC = {"recolour", "scale", "speck", "stretch", "ground"}


def _bg(view):
    return view.bg if view.bg is not None else (0, 0, 0)


def _fill(rs, e, view, region):
    """Paint region from the element's removal image, else inpaint it."""
    import cv2

    rem = e.removed.get(view.name)
    if rem and Path(rem).is_file():
        src = refcheck.read_rgba(rem)
        view.rgba[region] = src[region]
    else:
        # Where the nearest untouched pixel is backdrop, paint backdrop; inpaint the rest.
        from scipy.ndimage import distance_transform_edt

        lab = refcheck.labels(rs, view)
        context = ~(region | e.masks[view.name])
        _, (iy, ix) = distance_transform_edt(~context, return_indices=True)
        open_air = region & (lab[iy, ix] == 0)
        rgb = cv2.inpaint(view.rgba[:, :, :3].copy(), region.astype(np.uint8) * 255, 5, cv2.INPAINT_TELEA)
        view.rgba[:, :, :3][region] = rgb[region]
        view.rgba[:, :, 3][region] = 255
        if view.bg is not None:
            view.rgba[open_air] = (*view.bg, 255)
        else:
            view.rgba[open_air] = 0
    e.masks[view.name] = e.masks[view.name] & ~region
    _relabel(rs, view, region, e)


def _relabel(rs, view, region, edited):
    """Give revealed figure pixels to the nearest other element, as a segmenter would."""
    from scipy.ndimage import distance_transform_edt

    refcheck.refresh(rs, view)
    lab = refcheck.labels(rs, view).copy()
    lab[region] = np.where(lab[region] > 0, -1, lab[region])
    own = rs.elements.index(edited) + 1
    lab[lab == own] = -1
    if not (lab > 0).any():
        return
    _, (iy, ix) = distance_transform_edt(lab <= 0, return_indices=True)
    near = lab[iy, ix]
    revealed = region & view.fg & (lab <= 0)
    for k, e in enumerate(rs.elements):
        add = revealed & (near == k + 1)
        if add.any():
            e.masks[view.name] = e.masks.get(view.name, add & False) | add


def shorten(rs, element, view, frac=0.10):
    e = _el(rs, element)
    v = rs.view(view)
    m = e.masks[view]
    top, bottom, _, _ = refcheck.extent(m)
    cut = int(round(bottom - frac * (bottom - top + 1)))
    region = m.copy()
    region[: cut + 1] = False
    _fill(rs, e, v, refcheck.grow(region, 1) & (refcheck.grow(m, 1)))
    return {"case": "shorten", "element": element, "view": view, "rows": int(bottom - cut)}


def recolour(rs, element, view, deg=120):
    import cv2

    e = _el(rs, element)
    v = rs.view(view)
    m = e.masks[view]
    hsv = cv2.cvtColor(v.rgba[:, :, :3], cv2.COLOR_RGB2HSV_FULL)
    hsv[..., 0] = np.where(m, (hsv[..., 0].astype(int) + int(deg / 360 * 256)) % 256, hsv[..., 0])
    hsv[..., 1] = np.where(m, np.maximum(hsv[..., 1], 90), hsv[..., 1])
    v.rgba[:, :, :3] = np.where(m[..., None], cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB_FULL), v.rgba[:, :, :3])
    return {"case": "recolour", "element": element, "view": view, "degrees": deg}


def remove(rs, element, view):
    e = _el(rs, element)
    v = rs.view(view)
    _fill(rs, e, v, refcheck.grow(e.masks[view], 1))
    return {"case": "remove", "element": element, "view": view}


def _affine(rs, view, mat):
    import cv2

    v = rs.view(view)
    w, h = rs.size
    fill = (*_bg(v), 255) if v.bg is not None else (0, 0, 0, 0)
    v.rgba = cv2.warpAffine(v.rgba, mat, (w, h), flags=cv2.INTER_LANCZOS4, borderValue=fill)
    for e in rs.elements:
        if view in e.masks:
            e.masks[view] = cv2.warpAffine(e.masks[view].astype(np.uint8) * 255, mat, (w, h), flags=cv2.INTER_LINEAR) >= 128


def scale(rs, view, factor=1.03):
    v = rs.view(view)
    ex = refcheck.extent(v.fg)
    cx, gy = rs.size[0] / 2, ex[1] + 1
    mat = np.array([[factor, 0, cx * (1 - factor)], [0, factor, gy * (1 - factor)]])
    _affine(rs, view, mat)
    return {"case": "scale", "view": view, "factor": factor}


def ground(rs, view, px=12):
    _affine(rs, view, np.array([[1.0, 0, 0], [0, 1, px]]))
    return {"case": "ground", "view": view, "px": px}


def speck(rs, view, size=3):
    v = rs.view(view)
    w, h = rs.size
    env = refcheck.grow(refcheck._envelope(v.fg, 24), 40)
    ys, xs = np.nonzero(~env[: h // 2])
    i = len(ys) // 3
    y, x = int(ys[i]), int(xs[i])
    v.rgba[y:y + size, x:x + size, :3] = 30
    v.rgba[y:y + size, x:x + size, 3] = 255
    return {"case": "speck", "view": view, "at": [x, y]}


def stretch(rs, element, view, factor=1.15, anchor="top"):
    """Stretch an element away from its top (or bottom) row and draw it over the view."""
    import cv2

    e = _el(rs, element)
    v = rs.view(view)
    m = e.masks[view]
    ex = refcheck.extent(m)
    fixed = ex[0] if anchor == "top" else ex[1]
    w, h = rs.size
    mat = np.array([[1.0, 0, 0], [0, factor, fixed * (1 - factor)]])
    big = cv2.warpAffine(m.astype(np.uint8) * 255, mat, (w, h), flags=cv2.INTER_NEAREST) >= 128
    pix = cv2.warpAffine(v.rgba, mat, (w, h), flags=cv2.INTER_LINEAR)
    v.rgba[big] = pix[big]
    for other in rs.elements:
        if other is not e and view in other.masks:
            other.masks[view] = other.masks[view] & ~big
    e.masks[view] = big
    return {"case": "stretch", "element": element, "view": view, "factor": factor}


CASES = {"shorten": shorten, "recolour": recolour, "remove": remove, "scale": scale, "speck": speck,
         "stretch": stretch, "ground": ground}


def _el(rs, name):
    for e in rs.elements:
        if e.name == name:
            return e
    raise ValueError(f"no element {name!r}")


def apply(rs, case, *args):
    info = CASES[case](rs, *args)
    for v in rs.views:
        refcheck.refresh(rs, v)
    return info


def save(rs, out):
    """Write a set (views, masks, inventory) so it can be checked again from files."""
    out = Path(out)
    views, elements = [], []
    for v in rs.views:
        p = out / "views" / f"{v.name}.png"
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(v.rgba).save(p, compress_level=1)
        views.append({"id": v.name, "image": f"views/{v.name}.png", "yaw": v.yaw})
    for e in rs.elements:
        ve = {}
        for name, m in e.masks.items():
            p = out / "masks" / name / f"{e.name}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(m).convert("1").save(p)
            ve[name] = {"visible": bool(m.any()), "mask": f"masks/{name}/{e.name}.png"}
            if name in e.removed:
                ve[name]["removed"] = e.removed[name]
        elements.append({"id": e.name, "type": e.type, "side": e.side, "layer": e.layer, "canonical": e.canonical,
                         "pair": e.pair, "pair_differs": e.pair_differs, "views": ve})
    doc = {"schema": "artpipe.char3d.inventory/1", "views": views, "elements": elements}
    (out / "inventory.json").write_text(json.dumps(doc, indent=1) + "\n")
    return out / "inventory.json"


def keyset(findings):
    return {(f["check"], f["view"], f["element"], f["metric"]) for f in refcheck.failing(findings)}


def experiment(inventory, cases, out, passes=3, tol=None, sheets=False):
    """Run each case on a fresh copy. Returns rows with what was caught and what was repaired."""
    out = Path(out)
    good = refcheck.load_inventory(inventory)
    base_findings, _ = refcheck.check_all(good, tol)
    base = keyset(base_findings)
    originals = {v.name: v.rgba.copy() for v in good.views}
    rows = [{"case": "good", "failing": len(base), "measures": len(base_findings)}]
    for spec in cases:
        case, args = spec[0], spec[1:]
        rs = refcheck.load_inventory(inventory)
        info = apply(rs, case, *args)
        folder = out / "_".join(str(a) for a in spec)
        t = time.time()
        result = refcheck.run(rs, folder, tol=tol, passes=passes, sheets=sheets)
        first = json.loads((folder / "pass-0" / "report.json").read_text())["findings"]
        new = sorted((keyset(first) - base) | refcheck.worsened(base_findings, first))
        caught = sorted({k[0] for k in new})
        view = info.get("view")
        last = json.loads((Path(result["final"]) / "report.json").read_text())["findings"]
        left = sorted((keyset(last) - base) | refcheck.worsened(base_findings, last))
        made = sorted(set(map(tuple, left)) & set(new))
        diff = None
        if view:
            final = refcheck.read_rgba(Path(result["final"]) / "views" / f"{view}.png")
            a = final[:, :, :3].astype(int) - originals[view][:, :, :3].astype(int)
            diff = round(float(np.abs(a).mean()), 3)
        rows.append({**info, "expected": list(EXPECT[case]), "caught_by": caught,
                     "caught": bool(set(caught) & set(EXPECT[case])),
                     "new_failing": [list(k) for k in new],
                     "passes": len(result["passes"]) - 1, "actions": [a for p in result["passes"] for a in p["actions"]],
                     "repaired": not made, "still_failing": [list(k) for k in made],
                     "fix_side_effects": [list(k) for k in left if k not in made],
                     "mean_abs_diff_to_good": diff, "seconds": round(time.time() - t, 1), "folder": str(folder)})
    (out / "experiment.json").write_text(json.dumps(rows, indent=1) + "\n")
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inventory")
    ap.add_argument("out")
    ap.add_argument("--case", action="append", required=True, help="CASE[,ARG...] e.g. shorten,tail_left,front")
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--sheets", action="store_true")
    args = ap.parse_args(argv)
    cases = []
    for c in args.case:
        parts = c.split(",")
        conv = []
        for p in parts[1:]:
            try:
                conv.append(float(p) if "." in p else int(p))
            except ValueError:
                conv.append(p)
        cases.append([parts[0], *conv])
    for row in experiment(args.inventory, cases, args.out, args.passes, sheets=args.sheets):
        print(json.dumps({k: v for k, v in row.items() if k not in ("new_failing", "still_failing", "actions")}))


if __name__ == "__main__":
    main()
