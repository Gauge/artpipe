"""The cameras of several photos of one object, solved together from places marked on the object itself.

    python together.py MARKS.json --out FOLDER [--leave-out]

`sight.py solve` takes one photo. Here all photos share one lens and every marked place is one place in space, so a photo with few
known sizes is held by the others. Use it when the object was turned or turned over in front of a camera that stood still: the
ground then says nothing about the cameras. Any roll is allowed, a photo of the underside needs no turning of the picture.

Millimetres, Z up, the front looks towards -Y, +X is the object's own left. MARKS.json:

{"photos": {"side": {"picture": "side.jpg", "hint": {"yaw": 90, "pitch": 40, "roll": 0}}, ...},
 "lens":   "free",                       one lens for all: free, long or the opening of the longer side in degrees
 "values": {"half": 6.0, "length": null, "top": null},      lengths with a name. null is found, a number is known
 "points": {"corner": {"at": ["half", "length", "top"], "seen": {"side": [x, y], "back": [x, y]}},
            "speck":  {"at": [null, null, null], "seen": {"side": [x, y], "back": [x, y], "top": [x, y]}},
            "rim":    {"at": ["-half", null, 0], "seen": {...}, "px": 3}}}

`at` holds a number, null (found for this place alone), or the name of a value, with - for the other side. `px` is how well the
place can be read, 1 if not given. `hint` needs to be right within about 30 degrees: yaw 0 sees the front, 90 the object's own left, pitch 90
is from above, and a photo of the underside with the object rolled over has a negative pitch and a roll near 180.
FOLDER gets views.json for all other blocks, solved.json with every length, its give or take and what each mark is off, and one
NAME.marks.png per photo (yellow marked, blue solved). `--leave-out` solves again without each photo's marks of unknown places
and tells how far the others then put them from where that photo shows them.
"""
import argparse
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import numpy as np

from workbench.output_paths import empty_folder
from workbench.sight import Sight, WIDE
from workbench.photostart import file_label, open_photo, same_sensor

NEAR = .05              # a place may not come nearer to the eye than this share of the object's distance


class Photos:
    """What is sought as one row of numbers: the lens, six for each photo, then the lengths and places."""

    def __init__(self, row, sizes):
        unknown = set(row) - {"photos", "lens", "values", "points", "note"}
        if unknown:
            raise ValueError(f"MARKS.json knows no {', '.join(sorted(unknown))}")
        self.names, self.sizes = [file_label(n) for n in row["photos"]], sizes
        if len(self.names) < 2:
            raise ValueError("give at least two photos, or use sight.py solve for one")
        self.long = float(max(max(s) for s in sizes.values()))
        same_sensor(list(sizes.values()))
        lens = row.get("lens", "free")
        self.lens = None if lens == "free" else 1e-4 if lens == "long" else 2 * np.tan(np.radians(float(lens)) / 2)
        self.start, self.labels = [], []
        self.values = {k: self.number(f"value {k}", v) for k, v in (row.get("values") or {}).items()}
        self.places, self.marks = [], []
        for name, p in row["points"].items():
            if len(p["at"]) != 3:
                raise ValueError(f"point {name} needs three entries in `at`")
            at = [self.entry(name, w, v) for w, v in zip("xyz", p["at"])]
            self.places.append((name, at))
            for photo, seen in p["seen"].items():
                if photo not in self.names:
                    raise ValueError(f"point {name} is seen in {photo}, which is no photo. It knows: {', '.join(self.names)}")
                xy, precision = np.asarray(seen, float), float(p.get("px", 1))
                if (xy.shape != (2,) or not np.isfinite(xy).all() or not np.isfinite(precision) or precision <= 0
                        or (xy < 0).any() or (xy >= sizes[photo]).any()):
                    raise ValueError(f"point {name} in {photo} needs a pixel inside the upright photo and a positive px uncertainty")
                self.marks.append((len(self.places) - 1, self.names.index(photo), xy, precision))
        self.hints = [{"roll": 0, **(row["photos"][n].get("hint") or {})} for n in self.names]
        for n, h in zip(self.names, self.hints):
            if "yaw" not in h or "pitch" not in h:
                raise ValueError(f"photo {n} needs a rough hint with yaw and pitch")
        self.fixed = [not any(unknown is not None for _, unknown, _ in at) for _, at in self.places]
        known = [np.array([v for v, _, _ in at]) for (_, at), f in zip(self.places, self.fixed) if f]
        if len(known) < 2:
            raise ValueError("no length is known: give `at` of two points in numbers or known values")
        self.apart = [max((np.linalg.norm(a - b) for a in known for b in known), default=0.)]
        if self.apart[0] <= 1e-9:
            raise ValueError("the points with known coordinates coincide; mark a known length between different points")
        self.anchored = np.linalg.matrix_rank(known - known[0]) >= 2
        counts = np.bincount([p for _, p, _, _ in self.marks], minlength=len(self.names))
        if short := [n for n, count in zip(self.names, counts) if count < 3]:
            raise ValueError(f"mark at least three places in each photo. Too few in {', '.join(short)}")

    def number(self, label, value, start=0.):
        """(known number, place among the unknown or None, sign)"""
        if value is not None:
            return float(value), None, 1.
        self.labels.append(label)
        self.start.append(start)
        return 0., len(self.labels) - 1, 1.

    def entry(self, name, way, v):
        if isinstance(v, str):
            sign, key = (-1., v[1:]) if v[:1] == "-" else (1., v)
            if key not in self.values:
                raise ValueError(f"point {name} names the value {key}, which `values` does not hold")
            known, unknown, _ = self.values[key]
            return sign * known, unknown, sign
        return self.number(f"{name}.{way}", v)

    def split(self, v):
        lens = v[0] if self.lens is None else self.lens
        k = int(self.lens is None)
        n = 6 * len(self.names)
        return lens, v[k:k + n].reshape(-1, 6), v[k + n:]

    def points(self, free):
        return np.array([[known if at is None else sign * free[at] for known, at, sign in row] for _, row in self.places])

    def camera(self, v, i):
        """yaw, pitch, roll, log of the scale, and where the object's zero point lies from the middle of the photo."""
        lens, poses, _ = self.split(v)
        yaw, pitch, roll, s, right, down = poses[i]
        scale, size = np.exp(s), self.sizes[self.names[i]]
        flat = Sight(yaw, pitch, roll, scale, (0, 0, 0), np.array(size) / 2)
        at = -flat.right * right / scale + flat.up * down / scale
        return Sight(yaw, pitch, roll, scale, at, np.array(size) / 2, max(size) / lens / scale if lens > 1e-3 else None, size)

    def errors(self, v, marks=None, plain=False):
        _, _, free = self.split(v)
        points, out = self.points(free), []
        cams = [self.camera(v, i) for i in range(len(self.names))]
        for place, photo, seen, px in self.marks if marks is None else marks:
            cam, p = cams[photo], points[place]
            off = cam.project(p)[0] - seen
            if cam.distance and (p - cam.at) @ cam.back > (1 - NEAR) * cam.distance:
                off = np.full(2, self.long)
            out.append(off if plain else np.clip(off, -self.long, self.long) / px)
        return np.array(out) if plain else np.concatenate(out)

    def first(self):
        """Poses from the hints: each photo's marks of known places give scale and shift."""
        lens = .9 if self.lens is None else self.lens
        row = [lens] if self.lens is None else []
        points = self.points(np.array(self.start) if self.start else np.zeros(0))
        scales = []
        for i, h in enumerate(self.hints):
            flat = Sight(h["yaw"], h["pitch"], h["roll"], 1., (0, 0, 0), (0, 0))
            mine = [(flat.project(points[k])[0], seen) for k, photo, seen, _ in self.marks if photo == i and self.fixed[k]]
            if len(mine) < 2:
                scales.append(None)
                row += [h["yaw"], h["pitch"], h["roll"], None, None, None]
                continue
            a, b = (np.array(m) for m in zip(*mine))
            scale = max(np.sqrt(((b - b.mean(0)) ** 2).sum() / max(((a - a.mean(0)) ** 2).sum(), 1e-9)), 1e-6)
            scales.append(scale)
            shift = b.mean(0) - scale * a.mean(0) - np.array(self.sizes[self.names[i]]) / 2
            row += [h["yaw"], h["pitch"], h["roll"], np.log(scale), *shift]
        known = [s for s in scales if s]
        if not known:
            raise ValueError("no photo shows two places with known coordinates: mark the known size in at least one photo")
        k = int(self.lens is None)
        for i, s in enumerate(scales):
            if s is None:
                seen = np.array([m[2] for m in self.marks if m[1] == i])
                row[k + 6 * i + 3:k + 6 * i + 6] = [np.log(np.median(known)), *(seen.mean(0) - np.array(self.sizes[self.names[i]]) / 2)]
        return np.array(row + self.start, float)


def solve(row, sizes):
    """(Photos, the numbers found, what was found in words and numbers)"""
    from scipy.optimize import least_squares

    m = Photos(row, sizes)
    v, free, k = m.first(), m.lens is None, int(m.lens is None)
    low, high = np.full(len(v), -np.inf), np.full(len(v), np.inf)
    if free:
        low[0], high[0] = 1e-3, WIDE
    known = [q for q in m.marks if m.fixed[q[0]]]
    posed = [i for i in range(len(m.names)) if sum(q[1] == i for q in known) >= 3]
    fit = lambda f, x, lo, hi, loss: least_squares(f, x, bounds=(lo, hi), x_scale="jac", loss=loss, f_scale=3., max_nfev=400)
    for i in posed:                     # each photo by itself on what is known, with the lens as it stands
        here, part = [q for q in known if q[1] == i], slice(k + 6 * i, k + 6 * i + 6)

        def alone(x):
            full = v.copy()
            full[part] = x
            return np.concatenate([m.errors(full, here), .02 * (x[:3] - v[part][:3])])
        v[part] = fit(alone, v[part], low[part], high[part], "soft_l1").x
    poses = slice(k, k + 6 * len(m.names))
    if len(v) > poses.stop:             # the unknown places with the cameras held, then everything
        def places(x):
            return m.errors(np.concatenate([v[:poses.stop], x]))
        v[poses.stop:] = fit(places, v[poses.stop:], low[poses.stop:], high[poses.stop:], "soft_l1").x
    best = fit(m.errors, v, low, high, "soft_l1")
    off = m.errors(best.x, plain=True)
    far = np.linalg.norm(off, axis=1)
    rough = float(np.sqrt(np.mean(off ** 2)))
    left = len(best.fun) - len(best.x)
    share = np.linalg.norm(best.jac, axis=0)
    _, strong, turned = np.linalg.svd(best.jac / np.maximum(share, 1e-12), full_matrices=False)
    weak = strong < 1e-6 * strong[0]
    loose = (np.abs(turned[weak]) > .02).any(0) if weak.any() else np.zeros(len(v), bool)
    span = np.linalg.pinv(best.jac / np.maximum(share, 1e-12), rcond=1e-7)
    noise = max(.5, float(np.sqrt(np.mean(best.fun ** 2) * len(best.fun) / max(left, 1))))
    wander = np.sqrt((span ** 2).sum(1)) / np.maximum(share, 1e-12) * noise
    lens, rows, _ = m.split(best.x)
    angle = float(np.degrees(2 * np.arctan(lens / 2)))
    names = [m.names[i] for i in range(len(m.names))]
    cams = {}
    for i, n in enumerate(names):
        cam, at = m.camera(best.x, i), k + 6 * i
        mine = far[[q[1] == i for q in m.marks]]
        cams[n] = {"yaw": round((cam.yaw + 180) % 360 - 180, 2), "pitch": round(cam.pitch, 2), "roll": round((cam.roll + 180) % 360 - 180, 2),
                   "px_per_mm": round(cam.scale, 2), "eye_mm": round(cam.distance, 1) if cam.distance else "far",
                   "give_or_take": {"yaw": round(float(wander[at]), 2), "pitch": round(float(wander[at + 1]), 2), "roll": round(float(wander[at + 2]), 2)},
                   "marks": len(mine), "off_px": round(float(np.sqrt(np.mean(mine ** 2) / 2)), 2) if len(mine) else None}
    found = {label: {"mm": round(float(best.x[poses.stop + j]), 3), "give_or_take": "not held" if loose[poses.stop + j] else round(float(wander[poses.stop + j]), 3)}
             for j, label in enumerate(m.labels)}
    marks = {}
    for (place, photo, _, _), d in zip(m.marks, far):
        marks.setdefault(m.places[place][0], {})[names[photo]] = round(float(d), 2)
    worst = sorted(((d, p, n) for p, some in marks.items() for n, d in some.items()), reverse=True)[:5]
    result = {"lens_degrees": round(angle, 2) if lens > 1e-3 else "long",
              "lens_give_or_take": round(float(np.degrees(wander[0]) / (1 + lens ** 2 / 4)), 2) if free else 0.,
              "marks_off_px": round(rough, 2), "more_marks_than_unknowns": left, "cameras": cams, "found": found, "off_px": marks,
              "worst": [f"{p} in {n}: {d} px" for d, p, n in worst]}
    loose_names = [l for l, f in found.items() if f["give_or_take"] == "not held"]
    say = [f"{len(names)} photos through one lens of {result['lens_degrees']}° (give or take {result['lens_give_or_take']}°). Marks are {result['marks_off_px']} px off on average, worst: {result['worst'][0]}."]
    if left <= 0:
        say.append("There are no more readings than unknowns, so a wrong mark would not show: mark more places in two or more photos.")
    if loose_names:
        say.append(f"Not held by the marks: {', '.join(loose_names)}. Mark them in another photo or fix the value.")
    if unheld := [n for i, n in enumerate(names) if loose[k + 6 * i:k + 6 * i + 6].any()]:
        say.append(f"The marks do not hold the camera of {', '.join(unheld)}: mark more shared places there.")
    if not m.anchored:
        say.append("The known points leave an axis free to turn. Give at least three noncollinear known points to anchor the cameras.")
    lens_weak = free and (result["lens_give_or_take"] > 4 or best.active_mask[0] != 0)
    if lens_weak:
        say.append("The lens is weak. Give `lens` if it is known from the camera, or mark places nearer and farther in one photo.")
    photo_fit = all(cams[n]["off_px"] < .004 * max(sizes[n]) for n in names)
    result["sure"] = bool(best.success and m.anchored and left > 0 and not loose.any() and not lens_weak and photo_fit)
    result["said"] = say
    return m, best.x, result


def left_out(row, sizes):
    """Each photo's marks of unknown places against where the other photos put them."""
    out = {}
    for n in row["photos"]:
        kept = json.loads(json.dumps(row))
        hidden = {}
        for name, p in kept["points"].items():
            known = all(v is not None and (not isinstance(v, str) or (row.get("values") or {}).get(v.lstrip("-")) is not None) for v in p["at"])
            if n in p["seen"] and not known and len(p["seen"]) > 2:
                hidden[name] = p["seen"].pop(n)
        if not hidden:
            continue
        m, v, _ = solve(kept, sizes)
        points, cam = m.points(m.split(v)[2]), m.camera(v, m.names.index(n))
        where = {name: k for k, (name, _) in enumerate(m.places)}
        off = {name: round(float(np.linalg.norm(cam.project(points[where[name]])[0] - seen)), 2) for name, seen in hidden.items()}
        out[n] = {"off_px": off, "middle_px": round(float(np.median(list(off.values()))), 2),
                  "middle_mm": round(float(np.median(list(off.values()))) / cam.scale, 3)}
    return out


def drawn(image, m, v, i):
    """One photo with its marks in yellow and where the solution puts them in blue."""
    from PIL import ImageDraw
    image = image.convert("RGB")
    draw, points, cam = ImageDraw.Draw(image), m.points(m.split(v)[2]), m.camera(v, i)
    for place, photo, seen, _ in m.marks:
        if photo == i:
            there = cam.project(points[place])[0]
            draw.line([tuple(seen), tuple(there)], fill=(255, 60, 60))
            for (x, y), c in ((seen, (255, 220, 0)), (there, (40, 140, 255))):
                draw.ellipse([x - 3, y - 3, x + 3, y + 3], outline=c)
    return image


def run(argv=None):
    from PIL import Image

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("marks")
    parser.add_argument("--out", required=True)
    parser.add_argument("--leave-out", action="store_true")
    args = parser.parse_args(argv)
    file, out = Path(args.marks), Path(args.out)
    row = json.loads(file.read_text())
    pictures = {n: (file.parent / p["picture"]).resolve() for n, p in row["photos"].items()}
    images = {n: open_photo(p) for n, p in pictures.items()}
    sizes = {n: im.size for n, im in images.items()}
    m, v, found = solve(row, sizes)
    if args.leave_out:
        found["left_out"] = left_out(row, sizes)
    empty_folder(out)
    views = []
    for i, name in enumerate(m.names):
        source = pictures[name]
        with Image.open(source) as image:
            orientation = image.getexif().get(274, 1)
        if orientation != 1:
            (out / "upright").mkdir(exist_ok=True)
            source = (out / "upright" / f"{name}.png").resolve()
            images[name].convert("RGBA").save(source)
        views.append({"name": name, "image": str(source), **m.camera(v, i).told(), "unanchored_axes": [],
                      "provisional": not found["sure"]})
    (out / "views.json").write_text(json.dumps({"views": views}, indent=1) + "\n", encoding="utf-8")
    (out / "solved.json").write_text(json.dumps(found, indent=1) + "\n", encoding="utf-8")
    for i, n in enumerate(m.names):
        drawn(images[n], m, v, i).save(out / f"{n}.marks.png")
    print(json.dumps({"ok": True, "sure": found["sure"], "said": found["said"], "lens_degrees": found["lens_degrees"], "cameras": found["cameras"], "worst": found["worst"],
                      **({"left_out": {n: {k: q[k] for k in ("middle_px", "middle_mm")} for n, q in found["left_out"].items()}} if args.leave_out else {}),
                      "files": [str(out / "views.json"), str(out / "solved.json")]}))


def main(argv=None):
    try:
        run(argv)
        return 0
    except KeyError as e:
        what = f"{e} is missing"
    except (ValueError, OSError) as e:
        what = str(e)
    print(json.dumps({"ok": False, "error": what}))
    return 1


if __name__ == "__main__":
    sys.exit(main())
