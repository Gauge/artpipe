import json
from pathlib import Path

import numpy as np
from PIL import Image

from capabilities.environment.projection import cube_faces
from . import join
from .plan import GOES_ON
import gapfill
import visual


BAND = .22          # share of the width that is drawn anew
TRIES = 3           # further drawings if the join or a border of the band still shows; the best one stays


def metrics(rgb):
    seen = join.visible(rgb)
    pixels = rgb.astype(np.float32) / 255
    # Include nearby latitudes so a single painted row cannot hide a pinched cap.
    band = max(1, pixels.shape[0] // 64)
    poles = np.concatenate([pixels[:band], pixels[-band:]])
    return {"seam": float(np.abs(pixels[:, 0] - pixels[:, -1]).mean()),
            "pole": float(poles.std(axis=1).mean(axis=1).max()),
            "pole_border_free": not any(pole_border_rows(rgb).values()),
            **seen}


def pole_border_rows(rgb):
    """Find a flat strip followed by a short, broad transition into actual picture content."""
    height = len(rgb)
    limit = max(2, height // 12)
    transition = max(3, height // 100)

    def count(edge):
        band = edge[:limit + transition + 2].astype(np.int16)
        colour = np.median(band[0], axis=0)
        diff = np.abs(band - colour).max(axis=2)
        exact = (diff[:2] <= 1).mean() >= .99
        tolerance = 2 if exact else 5 if colour.max() < 16 else 3
        nonflat = np.flatnonzero((diff > tolerance).mean(axis=1) >= .15)
        if not len(nonflat) or not 2 <= nonflat[0] <= limit:
            return 0
        start = int(nonflat[0])
        # A genuine dark pole may be even or contain sparse stars. A discarded strip needs
        # a fast, sustained change across most longitudes, irrespective of its colour.
        changed = (diff > 2 * tolerance).mean(axis=1) >= .60
        jumps = np.abs(np.diff(band, axis=0)).max(axis=2).mean(axis=1)
        for row in range(start, min(start + transition, len(band) - 1)):
            if changed[row:row + 2].all() and jumps[start - 1:row].max() >= (4 if exact else 6):
                return row
        return 0

    return {"north": count(rgb), "south": count(rgb[::-1])}


def restore_latitudes(rgb, borders):
    """Map the surviving image back to a sphere without moving the equator."""
    north, south = borders["north"], borders["south"]
    if north == south == 0:
        return rgb
    height = len(rgb)
    mid = (height - 1) / 2
    rows = np.interp(np.arange(height), [0, mid, height - 1], [north, mid, height - 1 - south])
    low = rows.astype(int)
    fraction = (rows - low)[:, None, None]
    return (rgb[low] * (1 - fraction) + rgb[np.minimum(low + 1, height - 1)] * fraction).round().astype(np.uint8)


def fade(count):
    t = np.arange(count) / count
    return (1 - t*t*(3 - 2*t))[:, None]


def close_sphere(rgb, wrap, cap, redraw=None):
    """Spread the difference in colour over `wrap` on each side of the join, close what is left, soften the poles.

    `redraw` takes and returns a panorama turned half around, with the join in the middle. Without it, the last few
    columns are blended."""
    image = join.spread(rgb.astype(np.float32), wrap)
    height, width = rgb.shape[:2]
    if redraw:
        half = width // 2
        turned = np.roll(image, half, axis=1).clip(0, 255).round().astype(np.uint8)
        image = np.roll(redraw(turned), -half, axis=1).astype(np.float32)
    elif wrap:
        m = min(round(width * wrap), max(2, width // 256))
        rest = (image[:, -1] - image[:, 0]) * .5
        image[:, :m] += rest[:, None] * fade(m)
        image[:, -1:-m-1:-1] -= rest[:, None] * fade(m)
    n = round(height * cap)
    if n:
        smooth_pole(image, n)
        smooth_pole(image[::-1], n)
    return image.clip(0, 255).round().astype(np.uint8)


def smooth_pole(image, n):
    """Soften the first `n` rows more and more towards the pole, in place. It is done on a flat disc around the pole:
    there every direction counts alike, so nothing spreads along a row and shows as a stripe or a ring."""
    from scipy import ndimage
    height, width = image.shape[:2]
    widest = n / 16                                         # more leaves a blot on a detailed ground
    reach = min(int(np.ceil(n + 3 * widest)), height - 1)
    y, x = np.mgrid[-reach:reach + 1, -reach:reach + 1].astype(np.float32)
    row = np.hypot(x, y) - .5                               # row 0 lies half a pixel from the pole
    column = np.arctan2(y, x) / (2 * np.pi) * width - .5
    rim = np.pad(image[:reach + 2], ((0, 0), (1, 1), (0, 0)), mode="wrap")
    disc = np.dstack([ndimage.map_coordinates(rim[..., c], [np.clip(row, 0, len(rim) - 1), column % width + 1], order=1, mode="nearest")
                      for c in range(3)])
    r, turn = np.arange(n)[:, None] + .5, (np.arange(width) + .5) / width * 2 * np.pi
    at = [reach + r * np.sin(turn), reach + r * np.cos(turn)]
    sigma = widest * fade(n) ** 2
    widths = [0, *np.geomspace(min(.7, widest / 2), widest, 7)]
    out = np.zeros((n, width, 3), np.float32)
    for i, w in enumerate(widths):
        share = np.interp(sigma, widths, np.eye(len(widths))[i])[..., None]
        if i:
            soft = ndimage.gaussian_filter(disc, (w, w, 0), mode="nearest")
            level = np.dstack([ndimage.map_coordinates(soft[..., c], at, order=1, mode="nearest") for c in range(3)])
        else:
            level = image[:n]
        out += share * level
    image[:n] = out


def redraw_join(step, dest, resolve, render):
    """Draw a band over the join anew with the model, which sees the picture on both sides of it."""
    def redraw(turned):
        height, width = turned.shape[:2]
        half = round(width * BAND / 2)
        band = np.zeros((height, width), bool)
        band[:, width // 2 - half:width // 2 + half] = True
        found = []
        for attempt in range(TRIES):
            drawn, fit = gapfill.fill(turned, band, GOES_ON.format(step["prompt"]), step["seed"] + 1 + attempt,
                                      dest / "join" / str(attempt + 1), resolve, render, model=step["model"])
            # The borders of the band must not show either.
            closed = np.roll(drawn, width // 2, axis=1)
            seen, cut = join.visible(closed, BAND / 2 + .03), join.cut(closed, BAND / 2)
            worst = max(cut / join.DOUBT, *(seen[name] / limit for name, limit in join.LIMITS.items()))
            # A patch of another colour is seen at once, while a cut below CUT is a doubt that masts and trunks raise too.
            found.append((fit["left"] > .002, cut > join.CUT, seen["join_colour"] > join.LIMITS["join_colour"], worst, attempt, drawn))
            if worst <= 1 and not found[-1][0]:
                break
        return min(found, key=lambda f: f[:5])[5]
    return redraw


def run(step, dest, resolve, render):
    width = step["width"]
    raw = visual.visual(dict(step, height=width//2, engine="klein"), dest, resolve, render)
    with Image.open(raw) as source:
        if source.size != (width, width//2):
            raise ValueError("Expected a 2:1 panorama at the requested resolution")
        rgb = np.array(source.convert("RGB"))
    borders = pole_border_rows(rgb)
    whole = restore_latitudes(rgb, borders)
    closed = close_sphere(whole, step["wrap"], step["cap"],
                          redraw_join(step, dest, resolve, render) if step["redraw"] else None)
    path = dest / "panorama.png"
    Image.fromarray(closed).save(path)
    (dest / "cube").mkdir()
    for name, face in cube_faces(closed, width//4):
        Image.fromarray(face.round().astype(np.uint8)).save(dest / "cube" / (name + ".png"))
    report = {"raw": metrics(rgb), "result": metrics(closed), "pole_rows_removed": borders, "warnings": []}
    if not step["redraw"]:
        # The blended columns agree, but things that did not meet before still do not.
        report["result"]["join_lines"] = max(report["result"]["join_lines"], join.visible(whole)["join_lines"])
    else:
        report["redrawn_band"] = {**join.visible(closed, BAND / 2 + .03), "cut": join.cut(closed, BAND / 2)}
        if report["redrawn_band"]["cut"] > join.CUT:
            report["warnings"].append("A straight cut still runs through the band behind the viewer. "
                                      "Turn the panorama half around to look at it, and use another seed.")
    if seen := join.shows(report["result"]):
        report["warnings"].append(f"The join behind the viewer still shows in {' and '.join(seen)}. "
                                  "Turn the panorama half around to look at it, or use another seed.")
    (dest / "quality.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return path


def measure(step, path):
    with Image.open(path) as image:
        seen = metrics(np.array(image))
    report = path.with_name("quality.json")
    if path.name == "panorama.png" and report.is_file():    # it knows what a blend hides in the picture
        seen["join_lines"] = max(seen["join_lines"], json.loads(report.read_text())["result"]["join_lines"])
    return seen
