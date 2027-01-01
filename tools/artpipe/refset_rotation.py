"""Row-to-row agreement and 360-degree endpoint drift measures for bidirectional rotation sets.

All checks operate on the written pixels of two opposing rotation rows (e.g. counter-clockwise
and clockwise from the same 0-degree front anchor) placed at matching target angles, plus each
row's 360-degree return image compared against the 0-degree front anchor.

The limits in LIMITS are starting values tested only on synthetic known-bad cases. Calibrate them
on blind-reviewed rotation sets before relying on them as a gate; pass `limits` to override.

The one implementation (eval/artpipe/refset/rotation.py re-exports it). Top-level imports stay
stdlib-only so CLI startup and ./art check need no numeric packages.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Provisional: synthetic cases plus one ball-gown rotation trial (10 cases, 2026-12-17).
LIMITS = {
    "row_silhouette_xor": 0.12,
    "row_element_de": 8.0,
    "row_items_disagree": 0,
    "drift360_silhouette_xor": 0.08,
    "drift360_lab_de_mean": 8.0,
    "drift360_element_de": 6.0,
    "drift360_changed_share": 0.25,
}


def rgb2lab(rgb):
    """sRGB uint8/float [0..255] -> CIELAB (D65)."""
    from checks import colour

    return colour.srgb_to_lab(rgb, scale="byte")


def _lab_distance(rgb_a, rgb_b):
    """Per-pixel CIELAB DeltaE76 of two pictures on one canvas."""
    import numpy as np
    from checks.colour import by_rows

    return by_rows(lambda a, b: np.linalg.norm(rgb2lab(a) - rgb2lab(b), axis=-1), rgb_a, rgb_b)


def foreground(rgb, mask=None, tol: int = 12):
    """Boolean foreground mask from an explicit matte or shared border flood-fill."""
    from checks import figure as fig

    return fig.figure_mask(rgb, mask=mask, fill_holes=True)


def silhouette_agreement(fg_a, fg_b) -> dict:
    """IoU and XOR/union of two foreground masks on the same canvas."""
    if fg_a.shape != fg_b.shape:
        raise ValueError(f"foreground mask shape mismatch: {fg_a.shape} vs {fg_b.shape}")
    union = int((fg_a | fg_b).sum())
    if union == 0:
        return {"iou": 1.0, "xor": 0.0, "area_a": 0, "area_b": 0}
    inter = int((fg_a & fg_b).sum())
    xor = int((fg_a ^ fg_b).sum())
    return {
        "iou": round(inter / union, 4),
        "xor": round(xor / union, 4),
        "area_a": int(fg_a.sum()),
        "area_b": int(fg_b.sum()),
    }


def element_colour_disagreement(rgb_a, rgb_b, elements_a: dict, elements_b: dict, min_px: int = 25) -> dict:
    """Per-element median CIELAB DeltaE76 between two views' element masks."""
    import numpy as np

    per = {}
    shared_keys = sorted(set(elements_a) | set(elements_b))
    missing = []
    for name in shared_keys:
        ma = elements_a.get(name)
        mb = elements_b.get(name)
        ca = int(ma.sum()) if ma is not None else 0
        cb = int(mb.sum()) if mb is not None else 0
        if ca < min_px or cb < min_px:
            if (ca >= min_px) != (cb >= min_px):
                missing.append(name)
            continue
        med_a = np.median(rgb2lab(rgb_a[ma]), axis=0)
        med_b = np.median(rgb2lab(rgb_b[mb]), axis=0)
        per[name] = round(float(np.linalg.norm(med_a - med_b)), 3)
    vals = list(per.values())
    return {
        "per_element_de": per,
        "mean_de": round(float(np.mean(vals)), 3) if vals else 0.0,
        "max_de": round(float(np.max(vals)), 3) if vals else 0.0,
        "mask_presence_mismatch": missing,
    }


def items_disagreement(items_a: dict[str, bool], items_b: dict[str, bool]) -> dict:
    """Compare boolean item-presence maps for one angle across two rows."""
    names = sorted(set(items_a) | set(items_b))
    present_a = [n for n in names if items_a.get(n)]
    present_b = [n for n in names if items_b.get(n)]
    disagree = [n for n in names if bool(items_a.get(n)) != bool(items_b.get(n))]
    missing_both = [n for n in names if not items_a.get(n) and not items_b.get(n)]
    return {
        "present_a": present_a,
        "present_b": present_b,
        "disagree": disagree,
        "missing_both": missing_both,
        "count_disagree": len(disagree),
    }


def disagreement_mask(
    rgb_a,
    rgb_b,
    fg_a=None,
    fg_b=None,
    *,
    de_threshold: float = 18.0,
    min_blob_px: int = 80,
    dilate_px: int = 6,
):
    """Build a binary repair mask covering regions where two same-angle views disagree."""
    import numpy as np
    from scipy import ndimage

    if rgb_a.shape != rgb_b.shape:
        raise ValueError(f"image shape mismatch: {rgb_a.shape} vs {rgb_b.shape}")
    fa = foreground(rgb_a) if fg_a is None else fg_a
    fb = foreground(rgb_b) if fg_b is None else fg_b
    sil_diff = fa ^ fb
    col_diff = (fa & fb) & (_lab_distance(rgb_a, rgb_b) > de_threshold)
    raw = ndimage.binary_opening(sil_diff | col_diff, iterations=1)
    labels, n = ndimage.label(raw)
    if n > 0:
        sizes = np.bincount(labels.ravel())[1:]
        keep = np.flatnonzero(sizes >= min_blob_px) + 1
        cleaned = np.isin(labels, keep)
    else:
        cleaned = np.zeros_like(raw)
        keep = np.array([], dtype=int)
    mask = ndimage.binary_dilation(cleaned, iterations=dilate_px) if dilate_px > 0 and cleaned.any() else cleaned
    union = max(1, int((fa | fb).sum()))
    stats = {
        "disagree_share": round(float(cleaned.sum()) / union, 4),
        "mask_px": int(mask.sum()),
        "regions": int(len(keep)),
    }
    return mask, stats


def row_disagreement(
    rgb_a,
    rgb_b,
    *,
    fg_a=None,
    fg_b=None,
    elements_a=None,
    elements_b=None,
    items_a=None,
    items_b=None,
    limits=None,
) -> dict:
    """Full per-angle disagreement summary between Row 1 and Row 2."""
    if rgb_a.shape != rgb_b.shape:
        raise ValueError(f"image shape mismatch: {rgb_a.shape} vs {rgb_b.shape}")
    lim = {**LIMITS, **(limits or {})}
    fa = foreground(rgb_a) if fg_a is None else fg_a
    fb = foreground(rgb_b) if fg_b is None else fg_b
    sil = silhouette_agreement(fa, fb)
    el = element_colour_disagreement(rgb_a, rgb_b, elements_a or {}, elements_b or {})
    it = items_disagreement(items_a or {}, items_b or {})
    _, dstats = disagreement_mask(rgb_a, rgb_b, fa, fb)
    reasons = []
    if sil["xor"] > lim["row_silhouette_xor"]:
        reasons.append(f"silhouette xor {sil['xor']:.3f} > {lim['row_silhouette_xor']}")
    if el["max_de"] > lim["row_element_de"]:
        reasons.append(f"element max dE {el['max_de']:.2f} > {lim['row_element_de']}")
    if el["mask_presence_mismatch"]:
        reasons.append(f"element in one view only ({', '.join(el['mask_presence_mismatch'])})")
    if it["count_disagree"] > lim["row_items_disagree"]:
        reasons.append(f"items disagree ({', '.join(it['disagree'])})")
    return {
        "ok": not reasons,
        "reasons": reasons,
        "silhouette": sil,
        "elements": el,
        "items": it,
        "disagree_regions": dstats,
    }


def drift_360(
    front_rgb,
    end_rgb,
    *,
    front_fg=None,
    end_fg=None,
    front_elements=None,
    end_elements=None,
    change_de: float = 12.0,
    limits=None,
) -> dict:
    """Measure full-turn 360-degree drift against the 0-degree front anchor on final pixels."""
    import numpy as np

    if front_rgb.shape != end_rgb.shape:
        raise ValueError(f"image shape mismatch: {front_rgb.shape} vs {end_rgb.shape}")
    lim = {**LIMITS, **(limits or {})}
    ff = foreground(front_rgb) if front_fg is None else front_fg
    ef = foreground(end_rgb) if end_fg is None else end_fg
    sil = silhouette_agreement(ff, ef)
    union = ff | ef
    if union.any():
        de = _lab_distance(front_rgb, end_rgb)[union]
        de_mean = round(float(de.mean()), 3)
        de_p95 = round(float(np.percentile(de, 95)), 3)
        changed = round(float((de > change_de).mean()), 4)
    else:
        de_mean, de_p95, changed = 0.0, 0.0, 0.0
    el = element_colour_disagreement(front_rgb, end_rgb, front_elements or {}, end_elements or {})
    reasons = []
    if sil["xor"] > lim["drift360_silhouette_xor"]:
        reasons.append(f"360 silhouette xor {sil['xor']:.3f} > {lim['drift360_silhouette_xor']}")
    if de_mean > lim["drift360_lab_de_mean"]:
        reasons.append(f"360 Lab dE mean {de_mean:.2f} > {lim['drift360_lab_de_mean']}")
    if el["max_de"] > lim["drift360_element_de"]:
        reasons.append(f"360 element dE {el['max_de']:.2f} > {lim['drift360_element_de']}")
    if el["mask_presence_mismatch"]:
        reasons.append(f"360 element in one view only ({', '.join(el['mask_presence_mismatch'])})")
    if changed > lim["drift360_changed_share"]:
        reasons.append(f"360 changed share {changed:.3f} > {lim['drift360_changed_share']}")
    return {
        "ok": not reasons,
        "reasons": reasons,
        "silhouette": sil,
        "lab_de_mean": de_mean,
        "lab_de_p95": de_p95,
        "changed_share": changed,
        "elements": el,
    }


def _load_rgb(path: str | Path):
    import numpy as np
    from PIL import Image

    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def main(argv: list[str] | None = None) -> int:
    from startup_env import disable_reporting
    disable_reporting()

    import numpy as np
    from PIL import Image

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_dis = sub.add_parser("disagree", help="measure disagreement between two same-angle views")
    p_dis.add_argument("view_a")
    p_dis.add_argument("view_b")
    p_dis.add_argument("--mask-out", help="optional PNG path for the repair disagreement mask")
    p_dis.add_argument("--json")
    p_dr = sub.add_parser("drift", help="measure 360-degree endpoint drift against the front")
    p_dr.add_argument("front")
    p_dr.add_argument("end360")
    p_dr.add_argument("--json")
    args = ap.parse_args(argv)
    from owned_paths import new_text, unused
    unused(*(path for path in (args.json, getattr(args, "mask_out", None),) if path))
    if args.cmd == "disagree":
        ra, rb = _load_rgb(args.view_a), _load_rgb(args.view_b)
        res = row_disagreement(ra, rb)
        if args.mask_out:
            m, _ = disagreement_mask(ra, rb)
            Image.fromarray((m * 255).astype(np.uint8), "L").save(args.mask_out)
    else:
        rf, re = _load_rgb(args.front), _load_rgb(args.end360)
        res = drift_360(rf, re)
    txt = json.dumps(res, indent=1)
    print(txt)
    if args.json:
        new_text(args.json, txt + "\n")
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
