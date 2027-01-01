"""Pictures of made-up things whose sizes are known, for the measuring helper: `scene(number)` gives the picture and the truth.

World: x right, y up, z towards the viewer when the camera stands in front. No graphics card, no Blender."""
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from capabilities.retexture.raster import nearest_faces

cv2.setNumThreads(1)
SIZE = 1000
STYLES = ("shaded", "line", "painted")


def unit(v):
    return np.asarray(v, float) / np.linalg.norm(v)


def frame(axis):
    """Two directions square to the axis, so that (u, v, axis) is a right-handed set."""
    axis = unit(axis)
    u = unit(np.cross([0, 1, 0] if abs(axis[1]) < .9 else [1, 0, 0], axis))
    return u, np.cross(axis, u), axis


def grid(p, close_u=True, close_v=True):
    """Triangles over an (n, m, 3) net of points."""
    n, m = p.shape[:2]
    i, j = np.meshgrid(np.arange(n if close_u else n - 1), np.arange(m if close_v else m - 1), indexing="ij")
    a, b, c, d = i * m + j, (i + 1) % n * m + j, (i + 1) % n * m + (j + 1) % m, i * m + (j + 1) % m
    return p.reshape(-1, 3), np.concatenate((np.stack((a, b, c), -1).reshape(-1, 3), np.stack((a, c, d), -1).reshape(-1, 3)))


def turned(profile, centre=(0, 0, 0), axis=(0, 1, 0), n=240, close=False, swell=None):
    """Turn (radius, height) points round an axis. `swell` (n,) multiplies the largest radii: teeth."""
    u, v, w = frame(axis)
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    r, h = np.asarray(profile, float).T
    big = np.repeat(r[None], n, 0)
    if swell is not None:
        big = np.where(r[None] >= r.max() - 1e-9, r[None] * swell[:, None], big)
    p = np.asarray(centre) + big[..., None] * (np.cos(a)[:, None, None] * u + np.sin(a)[:, None, None] * v) + h[None, :, None] * w
    return grid(p, close_v=close)


def band(radius, inner, width, centre=(0, 0, 0), axis=(0, 1, 0), swell=None, n=240):
    """A ring of rectangular cross-section."""
    k = width / 2
    return turned([(radius, -k), (radius, k), (inner, k), (inner, -k)], centre, axis, n, True, swell)


def wire(radius, thick, centre=(0, 0, 0), axis=(0, 1, 0)):
    a = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    return turned(np.stack((radius + thick * np.cos(a), thick * np.sin(a)), 1), centre, axis, 240, True)


def rod(p, q, r0, r1=None, n=32):
    p, q = np.asarray(p, float), np.asarray(q, float)
    r1 = r0 if r1 is None else r1
    length = np.linalg.norm(q - p)
    return turned([(1e-6, 0), (r0, 0), (r1, length), (1e-6, length)], p, q - p, n)


def box(low, size, turn=None):
    x, y, z = np.meshgrid([0, 1], [0, 1], [0, 1], indexing="ij")
    p = np.stack((x, y, z), -1).reshape(-1, 3) * size + low
    f = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    return p, np.array(f)


def ball(centre, r, n=40):
    a = np.linspace(-np.pi / 2, np.pi / 2, n // 2)
    return turned(np.stack((np.maximum(1e-6, r * np.cos(a)), r * np.sin(a)), 1), centre, (0, 1, 0), n)


class View:
    """A camera: turned by yaw (from the front towards +x) and pitch (looking down), `field` degrees across the picture."""

    def __init__(self, yaw, pitch, field, points, size=SIZE, fill=.86, roll=0.):
        a, e, q = np.radians([yaw, pitch, roll])
        back = np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)])
        right = np.array([np.cos(a), 0, -np.sin(a)])
        up = np.cross(back, right)
        right, up = np.cos(q) * right + np.sin(q) * up, np.cos(q) * up - np.sin(q) * right
        self.R = np.stack((right, -up, -back))        # rows: right, down, away
        self.size, self.field = size, field
        self.f = size / 2 / np.tan(np.radians(field) / 2)
        mid = (points.min(0) + points.max(0)) / 2
        reach = np.linalg.norm(points - mid, axis=1).max()
        far = reach / np.tan(np.radians(field) / 2)
        for _ in range(12):                         # come close until the thing fills the picture, keep the middle in the middle
            self.t = -self.R @ mid + [0, 0, far]
            q = self.project(points)[:, :2]
            mid = mid + self.R.T @ np.r_[((q.min(0) + q.max(0)) / 2 - (size - 1) / 2) / self.f * far, 0]
            far *= np.ptp(q, 0).max() / (fill * size) if far * np.ptp(q, 0).max() / (fill * size) > reach * 1.05 else 1
        self.t = -self.R @ mid + [0, 0, far]
        self.far = far

    def project(self, p):
        c = np.asarray(p, float) @ self.R.T + self.t
        return np.concatenate((c[..., :2] / c[..., 2:] * self.f + (self.size - 1) / 2, c[..., 2:]), -1)

    def thickness(self, p, d, r):
        """Pixels across a rod of radius r round the line through p along d, at p: its outline as the eye sees it."""
        d, eye = unit(d), self.R.T @ -self.t
        to = eye - p
        to = to - (to @ d) * d
        far = np.linalg.norm(to)
        to, side = to / far, np.cross(d, to / far)
        a, b = (self.project(p + to * r * r / far + s * side * r * np.sqrt(1 - (r / far) ** 2))[:2] for s in (1, -1))
        line = self.project(p + d * .01)[:2] - self.project(p - d * .01)[:2]
        return float(abs((a - b) @ [-line[1], line[0]]) / np.hypot(*line))

    def circle(self, centre, axis, radius):
        u, v, w = frame(axis)
        a = np.linspace(0, 2 * np.pi, 180, endpoint=False)[:, None]
        q = self.project(np.asarray(centre) + radius * (np.cos(a) * u + np.sin(a) * v))[:, :2]
        ray = unit(self.R @ np.asarray(centre) + self.t)
        axis = self.R @ w
        return {"points": q, "tilt": float(np.degrees(np.arccos(min(1, abs(ray @ axis))))), "axis": axis, "radius": radius, "centre": np.asarray(centre, float)}


def picture(parts, view, style="shaded", seed=0, ground=238, clean=False):
    """(colour picture, mask, part number per pixel). parts: [(points, triangles, colour)]."""
    rng = np.random.default_rng(seed)
    over = 2
    n = view.size * over
    points = np.concatenate([p for p, _, _ in parts])
    base = np.cumsum([0] + [len(p) for p, _, _ in parts])
    tri = np.concatenate([f + b for (_, f, _), b in zip(parts, base)])
    who = np.concatenate([np.full(len(f), i) for i, (_, f, _) in enumerate(parts)])
    q = view.project(points)
    xy = (q[:, :2] + .5) * over
    face = nearest_faces(xy, tri, -1 / q[:, 2], (n, n))
    cam = points @ view.R.T + view.t
    a, b, c = (cam[tri[:, i]] for i in range(3))
    normal = np.cross(b - a, c - a)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True) + 1e-12
    normal *= -np.sign((normal * a).sum(1, keepdims=True))        # towards the viewer
    colours = np.array([p[2] for p in parts], float)[who]
    light = unit([-.5, -.75, -.6])
    shade = .38 + .62 * np.clip(normal @ light, 0, 1) + .12 * normal[:, :1].ravel()
    lit = np.clip(colours * shade[:, None], 0, 255)
    seen = face >= 0
    ids = np.where(seen, who[face], -1)
    if style == "line":
        nm = np.where(seen[..., None], normal[face], 0).astype(np.float32)
        edge = np.zeros((n, n), bool)
        for dy, dx in ((0, 1), (1, 0)):
            other, on = np.roll(ids, (-dy, -dx), (0, 1)), np.roll(nm, (-dy, -dx), (0, 1))
            edge |= (ids != other) | ((nm * on).sum(2) < .82) & seen
        ink = cv2.dilate(edge.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        img = np.where(seen[..., None], 250., ground) * np.ones(3)
        img = np.where(ink[..., None] > 0, 35., img)
    else:
        img = np.where(seen[..., None], lit[face], float(ground))
    img = cv2.resize(img.astype(np.float32), (view.size,) * 2, interpolation=cv2.INTER_AREA)
    mask = cv2.resize(seen.astype(np.float32), (view.size,) * 2, interpolation=cv2.INTER_AREA)
    ids = ids[over // 2::over, over // 2::over]
    if style == "painted":
        img, mask = paint(img, mask, rng)
    elif not clean:
        img = img + rng.normal(0, 2.5, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8), mask > .5, ids


def paint(img, mask, rng):
    """Uneven hand: outlines wander a little, colour lies in strokes, small tones run together."""
    h, w = mask.shape
    move = [cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 22) for _ in range(2)]
    move = [m / m.std() * .0011 * w for m in move]
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    img = cv2.remap(img, x + move[0], y + move[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    mask = cv2.remap(mask, x + move[0], y + move[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    img = cv2.medianBlur(img.clip(0, 255).astype(np.uint8), 5).astype(np.float32)
    stroke = rng.normal(0, 1, (h, w)).astype(np.float32)
    kernel = np.zeros((21, 21), np.float32)
    cv2.line(kernel, (2, 15), (18, 5), 1, 2)
    stroke = cv2.filter2D(stroke, -1, kernel / kernel.sum())
    img += (stroke / stroke.std() * 7)[..., None] * (mask[..., None] > .5)
    return img + rng.normal(0, 1.2, img.shape), mask


BRONZE, WOOD, STEEL, STONE, GREEN, RED = (190, 140, 80), (150, 105, 65), (150, 160, 175), (200, 190, 175), (90, 140, 105), (175, 70, 60)


def teeth(n, depth, samples=960, duty=.5):
    phase = (np.arange(samples) * n / samples) % 1
    ramp = np.clip((np.abs(phase - .5) - (duty / 2 - .06)) / .12, 0, 1)
    return 1 - depth * ramp


def thing(kind, rng):
    """(parts, truth in world terms)."""
    parts, truth = [], {"circles": [], "repeats": [], "rods": [], "boxes": [], "balls": [], "wires": []}

    def ring(c, axis, r, name):
        truth["circles"].append((np.asarray(c, float), unit(axis), float(r), name))

    if kind == "armillary":
        for i, r in enumerate((1., .84, .66)):
            axis = unit(rng.normal(size=3)) if i else unit([rng.uniform(-.5, .5), rng.uniform(-.5, .5), 1])
            form = rng.integers(3)
            if form == 0:
                parts.append((*wire(r, .022), BRONZE))
                truth["circles"].append((np.zeros(3), axis, r, "wire"))
                truth["wires"].append((np.zeros(3), axis, r, .022))
                parts[-1] = (*wire(r, .022, axis=axis), (BRONZE, GREEN, RED)[i])
            else:
                width, deep = ((.03, .1) if form == 1 else (.12, .02))
                parts.append((*band(r, r - deep, width, axis=axis), (BRONZE, GREEN, RED)[i]))
                for side in (-1, 1):
                    ring(side * width / 2 * axis, axis, r, "band")
                    ring(side * width / 2 * axis, axis, r - deep, "band")
        parts.append((*rod((0, -1.3, 0), (0, -1.02, 0), .1, .05), BRONZE))
        parts.append((*ball((0, 0, 0), .2), GREEN))
        truth["balls"].append((np.zeros(3), .2))
    elif kind == "wheel":
        n = int(rng.integers(5, 15))
        axis = unit([rng.uniform(-.2, .2), rng.uniform(-.2, .2), 1])
        u, v, w = frame(axis)
        parts.append((*band(1., .86, .12, axis=axis), WOOD))
        parts.append((*band(.2, .07, .22, axis=axis), STEEL))
        for i in range(n):
            a = 2 * np.pi * (i + .3) / n
            d = np.cos(a) * u + np.sin(a) * v
            parts.append((*rod(.18 * d, .88 * d, .035, .028), WOOD))
        for side in (-1, 1):
            ring(side * .06 * axis, axis, 1., "rim")
            ring(side * .06 * axis, axis, .86, "rim")
            ring(side * .11 * axis, axis, .2, "hub")
            ring(side * .11 * axis, axis, .07, "bore")
        truth["repeats"].append({"what": "spokes", "count": n, "centre": 0 * axis, "axis": axis, "radius": .5, "ring": 1.})
    elif kind == "gear":
        n = int(rng.integers(12, 49))
        axis = unit([rng.uniform(-.2, .2), rng.uniform(-.2, .2), 1])
        deep = 2.6 / n
        thick = .16
        parts.append((*band(1., .32, thick, axis=axis, swell=teeth(n, deep), n=960), STEEL))
        parts.append((*band(.31, .14, .3, axis=axis), BRONZE))
        for side in (-1, 1):
            ring(side * thick / 2 * axis, axis, 1., "tips")
            ring(side * thick / 2 * axis, axis, 1 - deep, "roots")
            ring(side * .15 * axis, axis, .31, "hub")
            ring(side * .15 * axis, axis, .14, "bore")
        truth["repeats"].append({"what": "teeth", "count": n, "centre": thick / 2 * axis, "axis": axis, "radius": 1 - deep / 2, "ring": 1.})
    elif kind == "turned":
        h, profile = 0., [(1e-6, 0)]
        for i in range(int(rng.integers(3, 6))):
            r, step = rng.uniform(.3, 1.), rng.uniform(.25, .6)
            r2 = r if rng.random() < .5 else r * rng.uniform(.7, 1.2)
            profile += [(r, h), (r2, h + step)]
            ring((0, h, 0), (0, 1, 0), r, "step")
            ring((0, h + step, 0), (0, 1, 0), r2, "step")
            h += step
        profile.append((1e-6, h))
        parts.append((*turned(profile), STONE))
    elif kind == "house":
        w, d, h = rng.uniform(1.6, 3), rng.uniform(1.2, 2.2), rng.uniform(1.2, 2.6)
        parts.append((*box((0, 0, 0), (w, h, d)), STONE))
        n, m = int(rng.integers(3, 9)), int(rng.integers(1, 4))
        pitch = w / n
        for i in range(n):
            for j in range(m):
                parts.append((*box(((i + .25) * pitch, h * (j + .3) / m, d - .01), (.5 * pitch, .45 * h / m, .03)), (70, 80, 110)))
        parts.append((*box((-.06, h, -.06), (w + .12, .1, d + .12)), RED))
        truth["boxes"].append({"low": np.zeros(3), "size": np.array([w, h, d]), "name": "house"})
        y = h * .5 / m
        truth["repeats"].append({"what": "windows", "count": n, "line": [np.array([0, y, d + .02]), np.array([w, y, d + .02])]})
    elif kind == "fence":
        n = int(rng.integers(6, 22))
        gap = .2
        for i in range(n):
            parts.append((*box((i * gap, 0, 0), (gap * .62, 1.2, .05)), WOOD))
        for y in (.3, .9):
            parts.append((*box((-.05, y, -.06), (n * gap, .1, .06)), (120, 80, 50)))
        truth["repeats"].append({"what": "planks", "count": n, "line": [np.array([-.04, .6, .05]), np.array([n * gap - .04, .6, .05])]})
        truth["boxes"].append({"low": np.zeros(3), "size": np.array([n * gap - gap * .38, 1.2, .05]), "name": "fence"})
    elif kind == "flange":
        n = int(rng.integers(6, 25))
        axis = unit([rng.uniform(-.2, .2), rng.uniform(-.2, .2), 1])
        u, v, w = frame(axis)
        parts.append((*band(1., .5, .14, axis=axis), STEEL))
        r = min(.05, 1.6 / n)
        for i in range(n):
            a = 2 * np.pi * i / n
            c = .07 * axis + .8 * (np.cos(a) * u + np.sin(a) * v)
            parts.append((*ball(c, r, 20), BRONZE))
            truth["balls"].append((c, r))
        for side in (-1, 1):
            ring(side * .07 * axis, axis, 1., "rim")
            ring(side * .07 * axis, axis, .5, "bore")
        truth["repeats"].append({"what": "rivets", "count": n, "centre": .07 * axis, "axis": axis, "radius": .8, "ring": 1.})
    elif kind == "masts":
        parts.append((*box((-1.2, 0, -.3), (2.4, .3, .6)), WOOD))
        for i, x in enumerate((-.8, .1, .9)):
            r0, h = rng.uniform(.035, .07), rng.uniform(1.6, 2.8)
            r1 = r0 * rng.uniform(.35, 1)
            parts.append((*rod((x, .3, 0), (x, .3 + h, 0), r0, r1), WOOD))
            truth["rods"].append({"a": np.array([x, .3, 0]), "b": np.array([x, .3 + h, 0]), "r": (r0, r1), "part": len(parts) - 1})
        parts.append((*rod((-1.0, 1.4, .06), (1.1, 1.5, .06), .02), WOOD))
        truth["rods"].append({"a": np.array([-1.0, 1.4, .06]), "b": np.array([1.1, 1.5, .06]), "r": (.02, .02), "part": len(parts) - 1})
    elif kind == "mirror":
        parts.append((*band(1., .8, .1, axis=(0, 0, 1)), STEEL))
        for side in (-1, 1):
            ring((0, 0, side * .05), (0, 0, 1), 1., "rim")
            ring((0, 0, side * .05), (0, 0, 1), .8, "bore")
        parts.append((*box((-.1, -1.5, -.04), (.2, .55, .08)), WOOD))
        parts.append((*box((-.5, -1.7, -.06), (1., .2, .12)), WOOD))
        parts.append((*box((-.75, .95, -.05), (.18, .4, .1)), RED))
        parts.append((*box((.57, .95, -.05), (.18, .4, .1)), RED))
        truth["mirror"] = {"point": np.zeros(3), "normal": np.array([1., 0, 0]), "breaker": None}
        if rng.random() < .6:
            parts.append((*box((.98, -.25, -.05), (.45, .16, .1)), GREEN))
            truth["mirror"]["breaker"] = np.array([1.2, -.17, 0])
    return parts, truth


KINDS = ("armillary", "wheel", "gear", "turned", "house", "fence", "flange", "masts", "mirror")
FIELDS = (6, 18, 32, 50, 65)


def scene(number, style=None, size=SIZE):
    """Scene `number`: always the same for one number. Kinds, lenses, angles and styles walk at different paces."""
    rng = np.random.default_rng(7000 + number)
    kind = KINDS[number % len(KINDS)]
    style = style or STYLES[(number + number // len(KINDS)) % 3]
    field = FIELDS[(number * 2 + number // 5) % 5]
    parts, truth = thing(kind, rng)
    yaw, pitch = rng.uniform(-55, 55), rng.uniform(5, 40)
    if kind in ("gear", "wheel", "flange"):
        yaw, pitch = rng.uniform(-50, 50), rng.uniform(-30, 35)
    if kind == "masts":
        yaw, pitch = rng.uniform(-30, 30), rng.uniform(-5, 15)
    if kind == "mirror":
        yaw, pitch = (0, 0) if number // len(KINDS) % 3 else (rng.uniform(20, 45), 10)
    view = View(yaw, pitch, field, np.concatenate([p for p, _, _ in parts]), size)
    img, mask, ids = picture(parts, view, style, number)
    seen = {"kind": kind, "style": style, "field": field, "yaw": yaw, "pitch": pitch, "view": view, "size": size}
    seen["circles"] = [dict(view.circle(c, a, r), name=n) for c, a, r, n in truth["circles"]]
    for c, r in truth["balls"]:                # the outline of a ball is the circle of tangent rays
        eye = view.R.T @ -view.t
        way, far = unit(eye - c), np.linalg.norm(eye - c)
        seen["circles"].append(dict(view.circle(c + way * r * r / far, way, r * np.sqrt(1 - (r / far) ** 2)), name="ball"))
    for c, axis, r, thick in truth["wires"]:    # a round wire shows two edges, one on each side of its middle line, as far off as it is thick there
        mid = view.circle(c, axis, r)
        q, eye = mid["points"], view.R.T @ -view.t
        out = q - q.mean(0)
        way = np.roll(q, -1, 0) - np.roll(q, 1, 0)
        way = np.stack((way[:, 1], -way[:, 0]), 1) / np.hypot(*way.T)[:, None]
        way *= np.sign((way * out).sum(1))[:, None]
        half = thick * view.f / np.linalg.norm(eye - c)
        for side in (-1, 1):
            seen["circles"].append(dict(mid, points=q + side * half * way, radius=r + side * thick, name="wire edge"))
    seen["world"] = truth
    return {"image": img, "mask": mask, "ids": ids, "parts": len(parts), "truth": seen}
