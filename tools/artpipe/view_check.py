"""Checks a set of drawn views against their source: cut off at the frame, loose pieces, changed colours."""
import numpy as np

import design_views

PIECE = 0.0015           # a loose piece has at least this share of the subject's area
EDGE = 0.004             # the subject touches the frame when it comes this close, share of the side
BANDS = 24               # turning keeps every part at its height, so colours are compared band by band
FAR = 0.06               # distance of two tints (Oklab a and b over lightness) that is another material
SHOWN = 0.10             # share of a front band that must show a tint before it is known from the front
DRIFT = 0.10             # share of the height in colours the front lacks there before a view is named


def subject(rgba):
    """Foreground of a view on the grey ground it was drawn on, or of a cutout."""
    return design_views.extract_foreground(rgba)[1]


def pieces(mask):
    """Areas of the separate parts, largest first. Parts that meet only at a corner are separate."""
    from scipy import ndimage
    labels, _ = ndimage.label(mask)
    areas = np.sort(np.bincount(labels.ravel())[1:])[::-1]
    return [int(a) for a in areas if a >= max(12, PIECE * mask.sum())]


def margin(mask):
    """Smallest free share between subject and frame."""
    ys, xs = np.nonzero(mask)
    h, w = mask.shape
    return float(min(xs.min() / w, ys.min() / h, 1 - (xs.max() + 1) / w, 1 - (ys.max() + 1) / h))


def tints(rgba, mask):
    """Colours without their lightness, from top to bottom: one array per band. Shading does not change them."""
    from scipy import ndimage
    from checks import figure
    inner = ndimage.binary_erosion(mask, iterations=3)
    if not inner.any():
        inner = mask
    lab = figure._srgb_to_oklab(ndimage.uniform_filter(rgba[..., :3], (5, 5, 0)))
    ys, xs = np.nonzero(inner)
    band = (ys - ys.min()) * BANDS // (np.ptp(ys) + 1)
    seen = lab[ys, xs]
    bright = seen[:, 0] > 0.25          # nearly black has no tint
    return [seen[(band == i) & bright][:, 1:] / seen[(band == i) & bright][:, :1] for i in range(BANDS)]


def drift(front, other):
    """Share of the height where a view is mainly in a colour the front does not show there, 0 to 1."""
    known = changed = 0
    for i, band in enumerate(other):
        near = np.concatenate(front[max(0, i - 1):i + 2])
        if len(band) < 30 or len(near) < 30:
            continue
        known += 1
        tint = np.median(band, axis=0)
        strong, own = np.linalg.norm(tint), np.linalg.norm(near, axis=1)
        same = np.linalg.norm(near - tint, axis=1) <= FAR
        same |= (near @ tint > 0.5 * strong * own) & (np.minimum(own, strong) > 0.02)    # paler or deeper, same hue
        changed += same.mean() < SHOWN
    return float(changed / known) if known else 0.0


def inspect(source, views, names):
    """Findings for RGBA views in order. The first name is the front the colours are compared with."""
    allowed = max(1, len(pieces(subject(source))))
    cut, loose, colour, free = [], {}, {}, []
    front = None
    for name, rgba in zip(names, views):
        mask = subject(rgba)
        if not mask.any():
            cut.append(name)
            continue
        space = margin(mask)
        free.append(space)
        if space < EDGE:
            cut.append(name)
        # Every view of one connected thing is connected, so more parts than the source has are broken off.
        extra = len(pieces(mask)) - allowed
        if extra > 0:
            loose[name] = extra
        own = tints(rgba, mask)
        if front is None:
            front = own
        colour[name] = round(drift(front, own), 3)
    return {"cut_off": cut, "loose": loose, "colour_change": colour,
            "margin": round(min(free), 3) if free else 0.0, "ok": not (cut or loose)}


def score(found):
    """Lower is better: views with a defect first, then loose pieces, then colour."""
    bad = set(found["cut_off"]) | set(found["loose"])
    return len(bad), sum(found["loose"].values()), max(found["colour_change"].values(), default=1.0)


def warnings(found, tries):
    """What is left, in short sentences a caller can act on."""
    said = []
    after = f" after {tries} tries" if tries > 1 else ""
    if found["cut_off"]:
        said.append(f"Subject touches the frame in {', '.join(found['cut_off'])}{after}. "
                    "Use another seed or an input with less perspective.")
    if found["loose"]:
        said.append(f"Loose pieces in {', '.join(found['loose'])}{after} that the source does not have. "
                    "Use another seed, or erase them.")
    if off := [f"{name} ({share:.0%})" for name, share in found["colour_change"].items() if share >= DRIFT]:
        said.append(f"Colours differ from the front in {', '.join(off)}. "
                    "Name the material of each part in prompt, or use another seed.")
    return said
