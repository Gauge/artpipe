"""Pose agreement: a re-posed image against the image it was re-posed from.

Changing a pose (arms out, arms up) should move only the limbs. Everything the limbs no longer
cover or newly cover is the "zone"; everything else should keep the source's pixels, and the hair
or clothing just behind a moved limb should continue the source's, not be redrawn. Two blind reviews
rejected an arms edit whose gate passed: loose hair pieces between arm and body, a redrawn strand
behind the forearm and smeared strands. These measures look at the final pixels for exactly that.

  python eval/artpipe/refset/poseagree.py SOURCE.png CANDIDATE.png [--out m.json] [--debug dbg.png]

Measures (limits in workflows/artpipe/refset/acceptance.json under "pose_agreement"):
- outside_change: share of source-figure pixels outside the zone whose colour changed (ΔE76 > 12).
- behind_change: share of non-skin pixels within `ring` px of the new limbs (outside the old limbs)
  whose colour changed: the hair and clothing behind the moved limb were redrawn.
- islands: small hair-coloured pieces (hue band `hair_hue`, `--hair-hue`; between `min_island` and `max_island` px) in the candidate
  that overlap no source hair piece by half; loose pieces left where a limb moved. The band is the
  character's hair colour, so there is no default: without it islands are not measured (None).
Skin is found by colour, so a source and candidate with bare arms are needed; inputs share a canvas.

The one implementation (eval/artpipe/refset/poseagree.py re-exports it). Top-level imports stay
stdlib-only so CLI startup and ./art check need no numeric packages.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

DEFAULTS = {
    "delta_e": 12.0,
    "zone_px": 12,
    "ring": 40,
    "min_island": 25,
    "max_island": 2500,
    "hair_hue": None,      # (lo, hi) degrees: the character's hair hue; None leaves islands unmeasured
    "hair_min_sat": 0.35,
}
# Default pose-agreement tolerances (workflows/artpipe/refset/acceptance.json pose_agreement).
LIMITS = {"outside_change": 0.05, "behind_change": 0.10, "islands": 0, "hand_outline": 0.10}
# Under-calibrated: a dark band around the hand is a defect only in outline-free styles; line-art,
# gloved and outlined hands have one by design. Reported under "advisory_fails"; blocks only when
# named in `blocking` (`--blocking hand_outline` or `--blocking all`).
ADVISORY = ("hand_outline",)


def _lab(rgb):
    from checks import colour

    return colour.srgb_to_lab(rgb, scale="byte")


def skin(rgb):
    import numpy as np

    from checks.colour import by_colour

    def warm(band):
        a = band.astype(float) / 255
        mx, mn = a.max(-1), a.min(-1)
        r, g, b = a[..., 0], a[..., 1], a[..., 2]
        sat = (mx - mn) / np.maximum(mx, 1e-6)
        return (r > g) & (g >= b - 0.02) & (r - b > 0.06) & (sat > 0.08) & (sat < 0.45) & (mx > 0.45)

    return by_colour(warm, rgb)


def hair(rgb, hue, min_sat=0.35):
    """Saturated hair-coloured pixels in a hue band (degrees); set it per character (cfg hair_hue).
    A band whose start is above its end wraps through 0 (red hair: 340 20)."""
    import numpy as np

    from checks.colour import by_colour

    def in_hue(pixels):
        a = pixels.astype(float) / 255
        mx, mn = a.max(-1), a.min(-1)
        d = np.maximum(mx - mn, 1e-6)
        r, g, b = a[..., 0], a[..., 1], a[..., 2]
        h = np.where(mx == r, (g - b) / d % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) * 60
        sat = (mx - mn) / np.maximum(mx, 1e-6)
        band = ((h >= hue[0]) & (h <= hue[1])) if hue[0] <= hue[1] else ((h >= hue[0]) | (h <= hue[1]))
        return band & (sat >= min_sat) & (mx > 0.2)

    return by_colour(in_hue, rgb)


def _grow(m, r: int):
    import cv2
    import numpy as np

    if r <= 0:
        return m
    return cv2.dilate(np.asarray(m, np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)) > 0


def _shrink(m, r: int):
    return ~_grow(~m, r)


def figure(rgb):
    """Foreground against the flat backdrop sampled at the border."""
    from checks import figure as fig

    return fig.figure_mask(rgb, fill_holes=True)


def measure(src, cand, cfg: dict | None = None, debug: Path | None = None) -> dict:
    import numpy as np
    from PIL import Image
    from scipy import ndimage
    from checks.colour import by_rows

    cfg = {**DEFAULTS, **(cfg or {})}
    if src.shape != cand.shape:
        raise ValueError(f"source {src.shape} and candidate {cand.shape} must share one canvas")
    s_skin, c_skin = _shrink(skin(src), 1), _shrink(skin(cand), 1)
    old = s_skin & ~_grow(c_skin, 3)
    new = c_skin & ~_grow(s_skin, 3)
    for m in (old, new):
        lab, n = ndimage.label(m)
        if n:
            m &= (np.bincount(lab.ravel()) >= 150)[lab]
    zone = _grow(old | new, cfg["zone_px"])
    changed = by_rows(lambda a, b: np.linalg.norm(_lab(a) - _lab(b), axis=-1) > cfg["delta_e"], src, cand)
    fig = figure(src) | figure(cand)
    outside = fig & ~zone
    ring = _grow(new, cfg["ring"]) & ~_grow(new | c_skin, 3) & ~_grow(old | s_skin, 4)
    ring_fig = ring & fig
    islands = []
    n = 0
    if cfg["hair_hue"] is not None:
        s_hair = hair(src, tuple(cfg["hair_hue"]), cfg["hair_min_sat"])
        c_hair = hair(cand, tuple(cfg["hair_hue"]), cfg["hair_min_sat"])
        lab, n = ndimage.label(c_hair)
    if n:
        sizes = ndimage.sum(c_hair, lab, range(1, n + 1))
        overlap = ndimage.sum(s_hair, lab, range(1, n + 1))
        for i in range(n):
            if cfg["min_island"] <= sizes[i] <= cfg["max_island"] and overlap[i] < 0.5 * sizes[i]:
                ys, xs = np.nonzero(lab == i + 1)
                islands.append({"area": int(sizes[i]), "box": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]})
    out = {
        "outside_change": round(float(changed[outside].mean()) if outside.any() else 0.0, 4),
        "behind_change": round(float(changed[ring_fig].mean()) if ring_fig.any() else 0.0, 4),
        "islands": len(islands) if cfg["hair_hue"] is not None else None,
        "island_px": int(sum(i["area"] for i in islands)),
        "island_boxes": islands[:12],
        "zone_px": int(zone.sum()),
        "old_px": int(old.sum()),
        "new_px": int(new.sum()),
    }
    if debug:
        vis = cand.copy()
        vis[zone] = (vis[zone] * 0.6 + np.array([0, 0, 255]) * 0.4).astype(np.uint8)
        vis[ring_fig & changed] = [255, 0, 255]
        vis[outside & changed] = [255, 128, 0]
        for i in islands:
            x0, y0, x1, y1 = i["box"]
            vis[y0:y1 + 1, [x0, x1]] = [255, 0, 0]
            vis[[y0, y1], x0:x1 + 1] = [255, 0, 0]
        Image.fromarray(vis).save(debug)
    return out


def hand_outline(rgb, region, band: int = 3, dark: float = 150.0, ignore_hue=None):
    """Share of the band just outside the hand's skin (inside `region`) that is dark: a drawn outline.

    ignore_hue: (lo, hi) degrees of saturated pixels to leave out, such as dark hair behind the hand."""
    import numpy as np

    a = rgb.astype(float)
    lum = a @ np.array([0.299, 0.587, 0.114])
    sk = skin(rgb) & region
    eff_dark = dark
    if sk.sum() < 100:
        # Adapt to darker or cool-lit skin tones where the light-warm threshold finds < 100 pixels.
        fg_reg = figure(rgb) & region
        if fg_reg.sum() < 100:
            return None
        core = _shrink(fg_reg, band + 1)
        med_lum = float(np.median(lum[core if core.sum() >= 25 else fg_reg]))
        eff_dark = min(dark, 0.62 * med_lum)
        sk = fg_reg & (lum >= eff_dark)
        if sk.sum() < 100:
            return None
    ring = _grow(sk, band) & ~sk & _shrink(region, band + 1)
    if ignore_hue is not None:
        ring &= ~hair(rgb, tuple(ignore_hue))
    if not ring.any():
        return None
    return round(float((lum[ring] < eff_dark).mean()), 3)


def verdict(m: dict, limits: dict | None = None, blocking=()) -> dict:
    """Measures over their limits: blocking ones under "failed", ADVISORY ones under "advisory_fails"
    unless named in `blocking` (names, comma lists or "all")."""
    lim = LIMITS if limits is None else limits
    over = {k: m[k] for k in ("outside_change", "behind_change", "islands", "hand_outline")
            if k in lim and m.get(k) is not None and m[k] > lim[k]}
    blocks = blocking_measures(blocking)
    fails = {k: v for k, v in over.items() if k in blocks}
    return {"ok": not fails, "failed": fails, "advisory_fails": {k: v for k, v in over.items() if k not in blocks}}


def blocking_measures(blocking=()) -> set:
    names = [blocking] if isinstance(blocking, str) else list(blocking or ())
    names = [n.strip() for item in names for n in str(item).split(",") if n.strip()]
    measures = {"outside_change", "behind_change", "islands", "hand_outline"}
    if "all" in names:
        return measures
    unknown = set(names) - set(ADVISORY)
    if unknown:
        raise ValueError(f"Unknown advisory measure {', '.join(sorted(unknown))}; choose from {', '.join(ADVISORY)} or all")
    return (measures - set(ADVISORY)) | set(names)


def _rgb(path):
    import numpy as np
    from PIL import Image

    im = Image.open(path)
    if im.mode in ("RGBA", "LA"):
        bg = Image.new("RGB", im.size, (200, 200, 200))
        bg.paste(im.convert("RGBA"), mask=im.convert("RGBA").split()[-1])
        im = bg
    return np.asarray(im.convert("RGB"))


def main(argv=None):
    from startup_env import disable_reporting
    disable_reporting()

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("source")
    ap.add_argument("candidate")
    ap.add_argument("--out")
    ap.add_argument("--debug")
    ap.add_argument("--hair-hue", nargs=2, type=float, metavar=("LO", "HI"),
                    help="the character's hair hue band in degrees; islands are measured only with it")
    ap.add_argument("--blocking", action="append", default=[], metavar="MEASURE,...|all",
                    help=f"advisory measures that also fail the image ({', '.join(ADVISORY)}, or all)")
    a = ap.parse_args(argv)
    from owned_paths import new_text, unused
    unused(*(path for path in (a.debug, a.out,) if path))
    limits = dict(LIMITS)
    acc = Path(__file__).resolve().parents[2] / "workflows/artpipe/refset/acceptance.json"
    if acc.exists():
        limits = json.loads(acc.read_text()).get("pose_agreement", {}).get("max", limits)
    cfg = {"hair_hue": tuple(a.hair_hue)} if a.hair_hue else None
    m = measure(_rgb(a.source), _rgb(a.candidate), cfg, debug=Path(a.debug) if a.debug else None)
    m.update(verdict(m, limits, a.blocking) if limits else {})
    text = json.dumps(m)
    if a.out:
        new_text(a.out, text + "\n")
    print(text)


if __name__ == "__main__":
    main()
