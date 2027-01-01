"""Footwear agreement across views, measured on the final pixels of matted full-body views.

Two measures against a reference view (normally the anchor front):

- ``heel_gap``: background showing under the shoe between its ground contacts, in pixels. A flat
  sole touches the ground along its length; a raised heel leaves a gap under the arch. Only
  meaningful where the foot is seen from the side (three-quarter, side views); the front and the
  back hide the arch.
- ``ankle_de``: CIEDE76 colour distance between the leg just above the shoes and the reference
  view's, so bare ankles against tights (or the reverse) fail.
- ``ankle_skin``: share of skin-coloured pixels (warm hue, moderate chroma) in the 25 rows above
  the shoes, minus the reference's share. Against a shaded, slightly pink tights reference bare
  skin and white tights both lie about 10 from it in ``ankle_de``; the skin share separates them
  (bare backs 0.53-0.79, tights 0.00).
- ``shoe_dab``: the shoes' median colour against the reference's, in chroma only (Lab a, b). The
  shoes of a back view are lit from another side: flats with the reference's colour measured
  ΔE76 10-16 from behind on 40 blind-reviewed back three-quarters that reviewers did not fault,
  while chroma alone stayed at 3-5.3; heels and other shoes measured 7.3-13.4. ``shoe_de`` (with
  lightness) is still reported.

``heel_gap`` is measured per foot (each connected shoe), so the background between two feet seen
from behind no longer counts as a heel (one accepted back measured 25 across both feet, 0 per foot).
Callers mark side-on views; back three-quarters are not side-on: flat shoes seen from behind at
135/225 trap 11-12 px under the toe spring.

Shoes are found as the foreground pixels in the bottom band of the figure whose chroma is close
to the reference shoe colour, which is taken from the reference's bottom band.

python eval/artpipe/refset/feet.py REF.png REF_MASK.png VIEW.png VIEW_MASK.png [...] [--json OUT]

The one implementation (eval/artpipe/refset/feet.py re-exports it). Top-level imports stay
stdlib-only so CLI startup and ./art check need no numeric packages.
"""

from __future__ import annotations

import argparse
import json
import sys

# Provisional: set on back three-quarters of one design (56 reviewed views, 2026-12-17).
LIMITS = {"heel_gap": 6, "ankle_de": 15.0, "ankle_skin": 0.15, "shoe_dab": 6.5}


def rgb2lab(rgb):
    from checks import colour

    return colour.srgb_to_lab(rgb, scale="byte")


def load(path, mask=None):
    import numpy as np
    from PIL import Image

    with Image.open(path) as im:
        rgba = np.asarray(im.convert("RGBA"), dtype=np.uint8)
    rgb = rgba[..., :3]
    if mask is not None:
        fg = np.asarray(Image.open(mask).convert("L")) > 127
    else:
        import segment

        fg = segment.figure_mask(rgba)
    if int(rgba[..., 3].min()) < 250:
        flat = Image.new("RGBA", (rgba.shape[1], rgba.shape[0]), (230, 230, 230, 255))
        flat.alpha_composite(Image.fromarray(rgba, "RGBA"))
        rgb = np.asarray(flat.convert("RGB"), dtype=np.uint8)
    return rgb, fg


def _band(fg, frac):
    import numpy as np

    ys = np.nonzero(fg.any(1))[0]
    top, ground = int(ys.min()), int(ys.max())
    return ground, max(top, ground - int(frac * (ground - top)))


def shoe_colour(rgb, fg, frac=0.035):
    """Median Lab of the most chromatic foreground pixels in the bottom band (the shoes)."""
    import numpy as np

    ground, y0 = _band(fg, frac)
    lab = rgb2lab(rgb[y0:ground + 1])
    sel = fg[y0:ground + 1]
    chroma = np.hypot(lab[..., 1], lab[..., 2])
    pick = sel & (chroma >= np.percentile(chroma[sel], 60))
    return np.median(lab[pick], 0)


def shoe_mask(rgb, fg, ref_lab, frac=0.12, tol=22.0):
    import numpy as np

    ground, y0 = _band(fg, frac)
    lab = rgb2lab(rgb)
    d = np.hypot(lab[..., 1] - ref_lab[1], lab[..., 2] - ref_lab[2])
    m = fg & (d < tol)
    m[:y0] = False
    return m, ground


def heel_gap_per_foot(fg, shoe, ground, band=25, min_share=0.15):
    """Largest heel gap over the separate feet (connected shoe regions >= min_share of largest)."""
    import numpy as np
    from scipy import ndimage as ndi

    lbl, n = ndi.label(ndi.binary_dilation(shoe, iterations=2))
    if n == 0:
        return None
    sizes = np.asarray(ndi.sum(shoe, lbl, range(1, n + 1)), float)
    gaps = [heel_gap(fg, (lbl == k + 1) & shoe, ground, band) for k in range(n) if sizes[k] >= min_share * sizes.max()]
    gaps = [g for g in gaps if g is not None]
    return max(gaps) if gaps else None


def heel_gap(fg, shoe, ground, band=25):
    """Background trapped under the feet between ground contacts."""
    import numpy as np

    cols = np.nonzero(shoe.any(0))[0]
    if cols.size == 0:
        return None
    cols = np.arange(cols.min(), cols.max() + 1)
    top = max(0, ground - band)
    d = np.array([(np.nonzero(fg[top:ground + 1, x])[0].max() + top) if fg[top:ground + 1, x].any() else top
                  for x in cols], float)
    left = np.maximum.accumulate(d)
    right = np.maximum.accumulate(d[::-1])[::-1]
    return float((np.minimum(left, right) - d).max())


def ankle_pixels(rgb, fg, shoe, rows=10):
    """Lab of the foreground just above the shoes, in the shoes' columns."""
    import numpy as np

    pix = []
    for x in np.nonzero(shoe.any(0))[0]:
        top = np.nonzero(shoe[:, x])[0].min()
        pix.extend(rgb[y, x] for y in range(max(0, top - rows), top) if fg[y, x] and not shoe[y, x])
    return rgb2lab(np.array(pix)) if pix else None


def ankle_colour(rgb, fg, shoe, rows=10):
    import numpy as np

    lab = ankle_pixels(rgb, fg, shoe, rows)
    return None if lab is None else np.median(lab, 0)


def skin_share(lab):
    import numpy as np

    if lab is None:
        return None
    chroma = np.hypot(lab[:, 1], lab[:, 2])
    return float(((lab[:, 1] > 3) & (lab[:, 2] > 3) & (chroma > 8) & (chroma < 40)).mean())


def measure_arrays(rrgb, rfg, vrgb, vfg, side_on: bool = False) -> dict:
    """Measure footwear agreement directly on (rgb, fg) arrays."""
    import numpy as np

    if not rfg.any() or not vfg.any():
        return {"ok": False, "why": "empty foreground mask"}
    ref_lab = shoe_colour(rrgb, rfg)
    rshoe, _ = shoe_mask(rrgb, rfg, ref_lab)
    vshoe, ground = shoe_mask(vrgb, vfg, ref_lab)
    out = {}
    if vshoe.sum() < 50 or rshoe.sum() < 50:
        return {"ok": False, "why": "no shoe pixels found near the reference shoe colour"}
    gap = heel_gap_per_foot(vfg, vshoe, ground) if side_on else None
    ra, va = ankle_colour(rrgb, rfg, rshoe), ankle_colour(vrgb, vfg, vshoe)
    out["heel_gap"] = gap
    out["ankle_de"] = None if ra is None or va is None else round(float(np.linalg.norm(ra - va)), 2)
    rs_, vs_ = skin_share(ankle_pixels(rrgb, rfg, rshoe, 25)), skin_share(ankle_pixels(vrgb, vfg, vshoe, 25))
    out["ankle_skin"] = None if rs_ is None or vs_ is None else round(vs_ - rs_, 3)
    vlab, rlab = np.median(rgb2lab(vrgb[vshoe]), 0), np.median(rgb2lab(rrgb[rshoe]), 0)
    out["shoe_dab"] = round(float(np.linalg.norm(vlab[1:] - rlab[1:])), 2)
    bad = [k for k, v in out.items() if v is not None and v > LIMITS[k]]
    out["shoe_de"] = round(float(np.linalg.norm(vlab - rlab)), 2)
    out["ok"] = not bad
    out["failing"] = bad
    return out


def measure(ref, view, side_on: bool) -> dict:
    rrgb, rfg = load(*ref) if isinstance(ref, (tuple, list)) else load(ref)
    vrgb, vfg = load(*view) if isinstance(view, (tuple, list)) else load(view)
    return measure_arrays(rrgb, rfg, vrgb, vfg, side_on)


def main(argv=None):
    from startup_env import disable_reporting
    disable_reporting()

    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("ref_mask")
    ap.add_argument("views", nargs="+", help="VIEW.png VIEW_MASK.png pairs; suffix :side for side-on views")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    res = {}
    for img, mask in zip(a.views[::2], a.views[1::2]):
        side_on = img.endswith(":side")
        img = img.removesuffix(":side")
        res[img] = measure((a.ref, a.ref_mask), (img, mask), side_on)
    print(json.dumps(res, indent=1))
    if a.json:
        open(a.json, "w").write(json.dumps(res, indent=1) + "\n")
    return 0 if all(r.get("ok") for r in res.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
