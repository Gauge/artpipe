"""Look for marks that come again and again on the parts of a finished model.

    python repeat_check.py MODEL.glb [--parts NAME ...] [--out FOLDER]

A part's colour is rolled out flat, its even tone and slow changes are taken away, and what is left is compared with itself. `rhythm`
shifts the whole along the part: 1 is the same again after `every_mm`. `returns` counts how often marks come back anywhere on the
part, against how often their mirror images do: a material has no liking for either, so 1 is chance, and pieces that were laid down
again and again lift it. Exit 1 names the parts that repeat: give them more seen surface (a second picture, a misfit mended) or a
`swatch`. Marks that only resemble each other do not count; when those disturb, look at what was taken for material. FOLDER gets the
rolled-out colours. Parts under an eighth of the model's size are left out unless named.
"""
import argparse
import fnmatch
import json
import os
from pathlib import Path
import sys

for limit in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(limit, "1")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import numpy as np
from PIL import Image
from scipy import fft, ndimage

from paths import entry_name
from workbench.output_paths import empty_folder
from capabilities.retexture.mesh import to_linear
from workbench import likeness

RHYTHM, RETURNS = .35, 1.15                 # materials lie under .25 and at 1.00 +- .05
ALIKE = .8                                  # two marks that agree this much are one mark
WINDOWS = 240
CELLS = 60000


def rolled(points, normals, value, way=None, round_at=None):
    """(sheet of one side after the other round the part x along it, where it is known, millimetres of a cell)."""
    size = np.ptp(points, axis=0)
    way = np.eye(3)[size.argmax()] if way is None else way
    laid = likeness.Laid(points, normals, way, round_at)
    long = laid.high[2] - laid.low[2]
    wide, thick, _ = laid.high - laid.low
    if round_at is None and wide < 1.8 * thick:             # a bar: by the angle about its own middle at each height
        q = points @ laid.frame
        step = np.minimum(((q[:, 2] - laid.low[2]) / long * 60).astype(int), 59)
        ends = np.array([[f(step, q[:, k]) for f in (_least, _most)] for k in (0, 1)])
        middle = np.array([ndimage.gaussian_filter1d(e.mean(0), 2) for e in ends])
        round_u = np.arctan2(q[:, 1] - middle[1][step], q[:, 0] - middle[0][step]) / (2 * np.pi) + .5
        laid.about = np.pi * (wide + thick) / 2
        laid.u = round_u * laid.about
    cell = max(np.sqrt(laid.about * long / CELLS), 1e-6)
    use = ~laid.end
    u, s = (np.maximum((v[use] / cell).astype(int), 0) for v in (laid.u, laid.s))
    shape = (max(int(laid.about / cell) + 1, u.max() + 1), s.max() + 1)
    key = u * shape[1] + s
    many = np.bincount(key, minlength=shape[0] * shape[1])
    sheet = np.stack([np.bincount(key, value[use, c], len(many)) for c in range(value.shape[1])], -1) / np.maximum(many, 1)[:, None]
    return sheet.reshape(*shape, -1), (many > 0).reshape(shape), cell


def _least(step, v):
    out = np.full(60, np.inf)
    np.minimum.at(out, step, v)
    return np.where(np.isfinite(out), out, np.median(v))


def _most(step, v):
    return -_least(step, -v)


def repeats(light, known, cell, mark):
    """How much a rolled-out surface comes again. `light` is a logarithm, `mark` the size in mm of the marks that are looked for."""
    w = max(10, round(mark / cell))
    long = light.shape[1]
    if long < 6 * w or light.shape[0] < w + 4:
        return None
    pad = lambda v: np.concatenate([v[-w:], v])             # round the part the sheet closes
    light, known = pad(light), ndimage.binary_closing(pad(known), iterations=2).astype(float)
    fine, _ = likeness.blurred(light, known, .05 * w)
    broad, held = likeness.blurred(light, known, .6 * w)
    band = np.where((known > 0) & (held > .5), fine - broad, 0.)
    # A ring that runs round the part is drawn once and no copy, though each of its places looks like the next.
    rings = band.sum(0) / np.maximum(known.sum(0), 1)
    band = np.where(band != 0, band - rings, 0.)
    spread = band[known > 0].std()
    out = {"rhythm": 0., "every_mm": 0., "returns": 1., "contrast": round(float(spread), 3)}
    if spread < .012:                       # nothing is drawn on it
        return out
    band = np.clip(band / spread, -4, 4)
    # As a whole, shifted along the part. A grain that runs along it changes slowly and is no rhythm.
    both = np.maximum(fft.irfft(np.abs(fft.rfft(known, 2 * long, axis=1)) ** 2, axis=1).sum(0)[:long], 1)
    curve = fft.irfft(np.abs(fft.rfft(band, 2 * long, axis=1)) ** 2, axis=1).sum(0)[:long] / both
    curve = curve / curve[0]
    curve = curve - ndimage.gaussian_filter1d(curve, w)
    span = np.arange(long)
    at = int(np.where((span > 1.2 * w) & (span < .75 * long), curve, -1).argmax())
    # Place by place: how often a mark is found again, and how often in the mirrored surface, which holds no copies.
    h, size = band.shape[0], (fft.next_fast_len(band.shape[0] + w), fft.next_fast_len(long + w))
    box = np.conj(fft.rfft2(np.ones((w, w)), size))
    ready = lambda v: (fft.rfft2(v, size), np.sqrt(np.maximum(fft.irfft2(fft.rfft2(v ** 2, size) * box, size)[:h - w + 1, :long - w + 1], .3 * w * w)))
    peaks = lambda v: int(((v == ndimage.maximum_filter(v, 5)) & (v > ALIKE)).sum())
    itself, mirror, rng = ready(band), ready(band[:, ::-1]), np.random.default_rng(3)
    marks, again, chance = 0, 0, 0
    for y, x in zip(rng.integers(0, h - w + 1, WINDOWS), rng.integers(0, long - w + 1, WINDOWS)):
        piece = band[y:y + w, x:x + w]
        if known[y:y + w, x:x + w].mean() < .9 or (piece ** 2).mean() < .5:
            continue
        piece = piece - piece.mean()
        there, strong = np.conj(fft.rfft2(piece, size)), np.sqrt((piece ** 2).sum())
        hit, by_chance = (fft.irfft2(v * there, size)[:h - w + 1, :long - w + 1] / (n * strong) for v, n in (itself, mirror))
        near = slice(max(0, x - w), x + w)
        for turn in (0, h - w, w - h):      # itself, also where the sheet was closed
            hit[max(0, y + turn - w):max(0, y + turn + w), near] = 0
        marks, again, chance = marks + 1, again + peaks(hit), chance + peaks(by_chance)
    few = .5 * marks + 1
    if marks < 40:                          # too few marks to speak
        again = chance = 0
    return {**out, "rhythm": round(float(curve[at]), 2), "every_mm": round(at * cell, 1), "returns": round((again + few) / (chance + few), 2), "marks": marks, "window_mm": round(w * cell, 1)}


def told(name, row):
    said = []
    if row["returns"] > RETURNS:
        said.append(f"its marks come back {row['returns']:.2f} times as often as chance would have it")
    if row["rhythm"] > RHYTHM:
        said.append(f"it comes again every {row['every_mm']:.0f} mm")
    return f"the surface of {name} repeats: {' and '.join(said)}" if said else None


def looked(surface, index, count=400000):
    """Points spread over one part, the way out there and its colour as a logarithm."""
    faces = np.flatnonzero(surface.owner == index)
    tri = surface.position[faces].astype(float)
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    rng = np.random.default_rng(1)
    pick = np.searchsorted(np.cumsum(area), np.sort(rng.random(count)) * area.sum()).clip(0, len(faces) - 1)
    a, b = rng.random((2, count))
    a, b = np.where(a + b > 1, 1 - a, a), np.where(a + b > 1, 1 - b, b)
    weights = np.column_stack((1 - a - b, a, b)).astype(np.float32)
    base = surface.samples(faces[pick], weights)
    base = to_linear(base[0])
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]) / np.maximum(area, 1e-12)[:, None]
    return (tri[pick] * weights[..., None]).sum(1), n[pick], np.log(np.maximum(base, .002))


def check(model, parts=(), out=None, round_axes=None):
    from workbench.check_surface import Surface
    surface, rows, notes = Surface(model), {}, []
    if out:
        empty_folder(out)
    whole = np.ptp(surface.position.reshape(-1, 3), axis=0).max()
    for i, part in enumerate(surface.parts):
        long = np.ptp(surface.position[surface.owner == i].reshape(-1, 3), axis=0).max()
        if parts and not any(fnmatch.fnmatch(part.name, p) for p in parts) or not parts and long < whole / 8:
            continue
        points, normals, value = looked(surface, i)
        turned = (round_axes or {}).get(part.name)
        sheet, known, cell = rolled(points, normals, value, *((turned["axis"], turned["at"]) if turned else ()))
        size = np.sort(np.ptp(points, axis=0))
        row = repeats(sheet @ likeness.LUMA, known, cell, float(np.clip(.35 * size[1], .01 * size[2], .05 * size[2])))
        if out:
            entry_name(part.name, "part")
            Image.fromarray(np.rint(255 * np.clip(np.exp(sheet), 0, 1) ** (1 / 2.2)).astype("u1")).save(Path(out) / f"{part.name}.png")
        if row is None:
            continue
        if note := told(part.name, row):
            notes.append(note)
        rows[part.name] = row
    return {"status": "fail" if notes else "pass", "notes": notes, "parts": rows}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model")
    parser.add_argument("--parts", nargs="*", default=[])
    parser.add_argument("--out")
    args = parser.parse_args(argv)
    try:
        result = check(args.model, args.parts, args.out)
    except (OSError, ValueError, KeyError) as error:
        result = {"status": "not checked", "why": str(error)}
    print(json.dumps(result))
    return {"pass": 0, "fail": 1, "not checked": 2}[result["status"]]


if __name__ == "__main__":
    sys.exit(main())
