"""Crop pictures of one object to one shared scale, and record how to go back."""
from pathlib import Path
import hashlib
import json

VIEWS = ("front", "left", "back", "right")
SIDE, SPAN = 1024, 900
ENLARGE = 1.5     # drawings that gave good shapes were enlarged up to 1.4 times, those from 2.3 times on had no detail left
MIRROR = .8      # opposite outlines of one straight object: good drawings reach .85 to 1, a boot drawn in two positions .73
LIGHT = .3       # lifted shadows bring the middle brightness of a dark object here


def spans(line):
    """First and last+1 of every filled stretch."""
    import numpy as np
    edge = np.diff(np.r_[0, line.astype(int), 0])
    return list(zip(np.flatnonzero(edge == 1), np.flatnonzero(edge == -1)))


def solid(alpha):
    """The object without isolated specks: every island of at least a hundredth of the largest."""
    import numpy as np
    from scipy import ndimage
    marks, n = ndimage.label(alpha >= 128, np.ones((3, 3)))
    if not n:
        raise ValueError("is empty")
    size = np.bincount(marks.ravel())[1:]
    return np.isin(marks, 1 + np.flatnonzero(size * 100 >= size.max()))


def member(mask, view):
    """One of a pair: the figure's own left, which stands right in the front picture and left in the back one."""
    import numpy as np
    parts = spans(mask.any(0))
    if view in ("left", "right"):      # the near one hides its mate
        return mask
    if len(parts) != 2:
        raise ValueError(f"shows {len(parts)} separate parts from left to right, a pair needs two with a clean gap")
    start, stop = parts[1 if view == "front" else 0]
    one = np.zeros_like(mask)
    one[:, start:stop] = mask[:, start:stop]
    return one


def mirrored(one, other):
    """How far an outline covers the mirrored outline of the opposite view, both centred."""
    import numpy as np
    size = np.maximum(one.shape, other.shape)
    laid = []
    for mask in (one, other[:, ::-1]):
        sheet, (y, x) = np.zeros(size, bool), (size - mask.shape) // 2
        sheet[y:y + mask.shape[0], x:x + mask.shape[1]] = mask
        laid.append(sheet)
    return float((laid[0] & laid[1]).sum() / (laid[0] | laid[1]).sum())


def grey(pixels):
    return pixels[..., :3] @ [.2126, .7152, .0722]


def lifted(pixels, power):
    """Brighter shadows, the colour difference unchanged, so that blotches do not grow with the light."""
    import numpy as np
    out, light = pixels.copy(), grey(pixels / 255)
    out[..., :3] = np.clip(pixels[..., :3] + 255 * (light ** power - light)[..., None], 0, 255).round()
    return out


def run(step, dest, resolve, render):
    import numpy as np
    from PIL import Image

    dest, found, outline = Path(dest), {}, {}
    for view in VIEWS:
        if not step.get(view):
            continue
        path = resolve(step[view])
        with Image.open(path) as im:
            if im.mode != "RGBA":
                raise ValueError(f"{view} needs a transparent background")
            pixels = np.asarray(im)
        try:
            mask = solid(pixels[..., 3])
            if step.get("pair"):
                mask = member(mask, view)
        except ValueError as e:
            raise ValueError(f"{view} {e}") from None
        rows, cols = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
        box = [int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1]
        if box[0] == 0 or box[1] == 0 or box[2] == pixels.shape[1] or box[3] == pixels.shape[0]:
            raise ValueError(f"{view} is cut off by the edge of its picture")
        keep = mask[box[1]:box[3], box[0]:box[2]]
        outline[view] = keep
        # The soft rim around the kept part stays; the mate and the specks go.
        from scipy import ndimage
        rim = ndimage.binary_dilation(keep, iterations=2)
        crop = pixels[box[1]:box[3], box[0]:box[2]].copy()
        crop[~rim] = 0
        found[view] = (path, pixels.shape, box, crop)

    heights = {v: b[3] - b[1] for v, (_, _, b, _) in found.items()}
    apart = 100 * (max(heights.values()) / min(heights.values()) - 1)
    limit = step.get("tolerance", 8)
    if apart > limit:
        raise ValueError(f"The views differ by {apart:.0f} percent in height ({', '.join(f'{v} {h}' for v, h in heights.items())} pixels); "
                         f"one shared scale allows {limit:g}. Draw them again at one height.")
    match = {f"{a}/{b}": round(mirrored(outline[a], outline[b]), 3) for a, b in (("front", "back"), ("left", "right")) if a in outline and b in outline}
    if step.get("straight") and (bad := [f"{names} {fit:.2f}" for names, fit in match.items() if fit < MIRROR]):
        raise ValueError(f"The views do not show one position: opposite outlines must mirror each other, {MIRROR:g} or more, but {' and '.join(bad)}. "
                         "Draw the object in its own straight position, turned by exactly 0, 90, 180 and 270 degrees.")
    power = 1
    if step.get("lift"):      # one curve for all views
        middle = float(np.median(np.concatenate([grey(crop[crop[..., 3] >= 128] / 255) for *_, crop in found.values()])))
        power = min(1, max(.4, float(np.log(LIGHT) / np.log(min(max(middle, .01), .99)))))
    scale = SPAN / max(max(b[2] - b[0], b[3] - b[1]) for _, _, b, _ in found.values())
    if scale > ENLARGE:
        raise ValueError(f"The object is only {SPAN / scale:.0f} pixels large and would be enlarged {scale:.1f} times; {ENLARGE:g} is the most. "
                         f"Draw this object larger: at least {SPAN / ENLARGE:.0f} pixels.")
    views = {}
    for view, (path, shape, box, crop) in found.items():
        size = [round((box[2] - box[0]) * scale), round((box[3] - box[1]) * scale)]
        at = tuple((SIDE - n) // 2 for n in size)
        for name, colours in {view: crop, **({f"light_{view}": lifted(crop, power)} if step.get("lift") else {})}.items():
            im = Image.fromarray(colours, "RGBA").convert("RGBa").resize(size, Image.Resampling.LANCZOS).convert("RGBA")      # colours weighed by cover: no dark rim
            frame = Image.new("RGBA", (SIDE, SIDE))
            frame.paste(im, at)
            frame.save(dest / f"{name}.png")
        views[view] = {"sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(), "picture_size": [shape[1], shape[0]],
                       "source_box": box, "framed_box": [*at, at[0] + size[0], at[1] + size[1]]}
    (dest / "views.json").write_text(json.dumps({
        "schema": "artpipe.objectviews/1", "scale": scale, "height_difference_percent": round(apart, 1), "mirror_match": match, "light_power": round(power, 3),
        "mirror_side": "left" if step.get("pair") else None,
        "back_to_source": "source = source_box[0:2] + (framed - framed_box[0:2]) / scale", "views": views}, indent=1) + "\n")
    return dest / "front.png"
