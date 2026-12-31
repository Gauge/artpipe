import json

import cv2
import numpy as np
from PIL import Image

import asset25d
import visual
import transform
from .plan import size


def linear(rgb):
    a = np.asarray(rgb, dtype=np.float32) / 255
    return np.where(a <= .04045, a / 12.92, ((a + .055) / 1.055) ** 2.4)


def rectify(rgb, corners, output, gains, rim=(0, 0, 0, 0)):
    """The surface between the corners as an output picture; `rim` pixels (left, top, right, bottom) fall outside."""
    w, h = output
    left, top, right, bottom = rim
    src = np.float32(corners)
    if (src < 0).any() or (src > [rgb.shape[1]-1, rgb.shape[0]-1]).any():
        raise ValueError("Corner outside image")
    # Where the photo has more pixels than the tile, each one counts: the tile is averaged from a larger one.
    sides = np.linalg.norm(src - np.roll(src, -1, axis=0), axis=1)
    k = int(np.clip(np.ceil(max(max(sides[0], sides[2]) / w, max(sides[1], sides[3]) / h)), 1, max(1, 16384 // max(w, h))))
    place = np.float32([[-left, -top], [w-1+right, -top], [w-1+right, h-1+bottom], [-left, h-1+bottom]])
    matrix = cv2.getPerspectiveTransform(src, np.float32(place * k + (k - 1) / 2))
    a = cv2.warpPerspective(linear(rgb), matrix, (w * k, h * k), borderMode=cv2.BORDER_REPLICATE)
    a = (cv2.resize(a, output, interpolation=cv2.INTER_AREA) if k > 1 else a) * gains
    encoded = np.where(a <= .0031308, 12.92 * a, 1.055 * a ** (1/2.4) - .055)
    return np.rint(255 * encoded.clip(0, 1)).astype("uint8")


def outside_rim(crop):
    """Border lines (left, top, right, bottom) that may show what lies beyond the surface.

    Corners sit a pixel or two off in practice. Such a line is made of colours the surface itself does not
    have, and it would come back as a drawn line at every repeat."""
    from scipy.spatial import cKDTree

    lab = cv2.cvtColor(crop.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    h, w = lab.shape[:2]
    reach = max(3, round(min(h, w) * .03))
    if min(h, w) < 8 * reach:
        return (0, 0, 0, 0)
    inner = lab[2*reach:-2*reach, 2*reach:-2*reach].reshape(-1, 3)
    known = cKDTree(inner[::max(1, len(inner) // 20000)])
    rim = []
    for side in (lab.transpose(1, 0, 2), lab, lab[:, ::-1].transpose(1, 0, 2), lab[::-1]):
        lines = side[:reach, reach:-reach]
        foreign = (known.query(lines.reshape(-1, 3))[0] > 6).reshape(reach, -1).mean(1) > .2
        # A whole band of its own colour, such as a painted frame, belongs to the surface.
        # One more line, because the outermost pixels of a surface are half mixed with what lies beyond it.
        rim.append(1 if foreign.all() else int(foreign.argmin()) + 1)
    return tuple(rim)


def even_light(crop, grid=12):
    """The surface under even light, and how many times brighter the light was at its brightest than at its darkest place.

    Light that falls off across a photo changes slowly, so a gentle curve through the colour of small fields finds it.
    A stain or a drawing is not such a curve: the fields it covers are left out."""
    h, w = crop.shape[:2]
    a = np.log(linear(crop) + .02)
    y, x = np.mgrid[:h, :w].astype(np.float32)
    x, y = x / max(1, w - 1) * 2 - 1, y / max(1, h - 1) * 2 - 1
    terms = lambda x, y: np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], axis=-1)
    fields = [(ys, xs) for ys in np.array_split(np.arange(h), min(grid, h)) for xs in np.array_split(np.arange(w), min(grid, w))]
    colour = np.array([np.median(a[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1], axis=(0, 1)) for ys, xs in fields])
    at = terms(*np.array([(x[0, xs].mean(), y[ys, 0].mean()) for ys, xs in fields]).T)
    trust = np.ones(len(fields))
    for _ in range(12):
        curve = np.linalg.lstsq(at * trust[:, None], colour * trust[:, None], rcond=None)[0]
        off = np.abs(colour - at @ curve).max(axis=1)
        trust = np.sqrt(1 / (1 + (off / max(.02, 1.5 * float(np.median(off)))) ** 2))
    light = terms(x, y) @ curve
    light -= light.mean(axis=(0, 1))
    bright = light.mean(axis=2)
    a = (linear(crop) * np.exp(-light)).clip(0, None)
    encoded = np.where(a <= .0031308, 12.92 * a, 1.055 * a ** (1/2.4) - .055)
    return np.rint(255 * encoded.clip(0, 1)).astype("uint8"), float(np.exp(bright.max() - bright.min()))


def run(step, dest, resolve, render):
    rgb = np.asarray(Image.open(resolve(step["input"])).convert("RGB"))
    gains = np.ones(3)
    if "reference" in step:
        x, y, w, h, *target = step["reference"]
        patch = rgb[y:y+h, x:x+w]
        if patch.shape[:2] != (h, w) or (patch.max(axis=(0, 1)) == 0).any():
            raise ValueError("Missing or black reference channel")
        gains = linear(target) / linear(patch).mean(axis=(0, 1))
    output = size(step)
    crop = rectify(rgb, step["corners"], output, gains)
    rim = outside_rim(crop)
    if any(rim):
        crop = rectify(rgb, step["corners"], output, gains, rim)
    mask = crop.mean(2) >= step.get("glare", 255)
    if "crossed" in step:
        other = np.asarray(Image.open(resolve(step["crossed"])).convert("RGB"))
        clean = rectify(other, step.get("crossed_corners", step["corners"]), output, gains, rim)
        if "glare" in step:
            mask = crop.mean(2) - clean.mean(2) >= step["glare"]
            crop[mask] = clean[mask]
        else:
            crop = clean
    if "lights" in step:
        import surface_capture
        crop, normal, _, capture = surface_capture.solve(
            step, dest, resolve, lambda a: rectify(a, step["corners"], output, gains, rim))
        Image.fromarray(normal).save(dest / "normal.png")
        mask = np.asarray(Image.open(dest / "known.png")) == 0
    Image.fromarray(mask.astype("uint8") * 255).save(dest / "glare.png")
    fall = None
    if "lights" not in step and min(output) >= 48:
        even, fall = even_light(crop)
        crop = even if step.get("even_light", True) else crop
    Image.fromarray(crop).save(dest / "crop.png")
    y = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    means = [q.mean() for row in np.array_split(y, 2) for q in np.array_split(row, 2, axis=1)]
    report = dict(metres=step["metres"], pixels=output, ppm=step["ppm"], linear_gains=gains.tolist(), outside_rim_pixels=list(rim),
                  glare_pixels=int(mask.sum()), quadrant_luma_range=float(np.ptp(means)))
    if fall:
        report["light"] = {"brightest_to_darkest": round(fall, 2), "evened_out": step.get("even_light", True)}
    if "lights" in step:
        report["capture"] = capture
    (dest / "capture.json").write_text(json.dumps(report, allow_nan=False))
    return visual.tile({"input": dest / "crop.png"}, dest, lambda p: p, preserve_size=True)


def measure(step, path):
    with Image.open(path) as im:
        if im.size != size(step):
            return {"repeat": False}
        metrics = transform.seam_metrics(im, channels="all")
        repeat = not transform.has_seam(metrics)
        # Keep sparse border dots rejecting even when the absolute seam floor hides them.
        # Tiny images need the legacy conservative case; elsewhere require a sparse interior
        # distribution so a normal periodic wrap step is not mistaken for a dot.
        tiny = min(im.size) <= 4
        for axis in ("h", "v"):
            seam = metrics[f"{axis}_seam"]
            interior = metrics[f"{axis}_interior"]
            peak = metrics[f"{axis}_max_interior"]
            sparse = metrics[f"{axis}_p95"] < 0.5 * seam
            if seam > 0 and seam > 1.35 * interior and seam >= peak - 1e-6 and (tiny or sparse):
                repeat = False
        return {"repeat": repeat}


def asset(step, path, provenance):
    dims = list(size(step))
    return {"schema": asset25d.VERSION, "pixels_per_unit": step["ppm"], "pivot": None,
            "pages": [{"image": path.name, "size": dims, "alpha": "opaque", "maps": {}}],
            "frames": [{"page": 0, "rect": [0, 0, *dims]}], "directions": [], "clips": [],
            "provenance": provenance}
