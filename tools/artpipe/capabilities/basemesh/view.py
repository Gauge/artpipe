"""The sheet's cameras, and plain clay or coloured pictures of a mesh through them."""
import copy

import numpy as np

from scipy.spatial import cKDTree

from capabilities.charbase import outline, raster
from capabilities.retexture.raster import sample

LIGHT = (-.35, .55, .75)
SOFT = (0., .25, 1.)
CLAY = (190, 190, 190)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


class Camera:
    """One angle of the sheet: a pinhole camera from camera.json. `shift` (pixels) and `yaw` say how a drawing strays."""

    def __init__(self, sheet, angle):
        view = sheet["views"][str(angle)]
        self.distance, self.height = float(sheet["distance_m"]), float(sheet["height_m"])
        self.focal, self.column = float(view["focal_pixels"]), float(view["axis_column"])
        self.tilt, self.turn = np.radians([view["tilt_down_degrees"], view["turn"]])
        self.middle = float(view.get("middle_row", sheet["picture_size"][1] / 2))
        self.size = tuple(sheet["picture_size"])
        self.shift, self.yaw = np.zeros(2), 0.

    def __call__(self, x, slope=False):
        """Pixels and depth of points in metres; with slope also what a metre in x, y, z does to a pixel."""
        a = self.turn + self.yaw
        ca, sa, ct, st = np.cos(a), np.sin(a), np.cos(self.tilt), np.sin(self.tilt)
        right, toward = x[..., 0] * ca - x[..., 2] * sa, x[..., 0] * sa + x[..., 2] * ca
        up = x[..., 1] - self.height
        depth = (self.distance - toward) * ct - up * st
        rise = up * ct + (self.distance - toward) * st
        at = np.stack([self.column + self.shift[0] + self.focal * right / depth,
                       self.middle + self.shift[1] - self.focal * rise / depth], -1)
        if not slope:
            return at, depth
        dr, dt, du = np.array([ca, 0, -sa]), np.array([sa, 0, ca]), np.array([0, 1., 0])
        dd, dl = -dt * ct - du * st, du * ct - dt * st
        far = depth[..., None]
        return at, depth, self.focal * np.stack([dr / far - (right / depth ** 2)[..., None] * dd,
                                                 -(dl / far - (rise / depth ** 2)[..., None] * dd)], -2)

    def axes(self):
        a = self.turn + self.yaw
        return np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]])

    def place(self):
        a = self.turn + self.yaw
        return np.array([self.distance * np.sin(a), self.height, self.distance * np.cos(a)])

    def height_at(self, row):
        """Height above the ground of a point on the figure's axis that is drawn on this row."""
        q, c, s = (self.middle - row) / self.focal, np.cos(self.tilt), np.sin(self.tilt)
        return self.height + self.distance * (q * c - s) / (c + q * s)

    def row_at(self, height):
        """The row on which a height on the figure's axis is drawn: height_at turned round."""
        height = np.asarray(height, float)
        return self(np.stack([0 * height, height, 0 * height], -1))[0][..., 1]

    def turned(self, degrees, tilt=0., aim=None):
        """The same lens from another side; aim is a height to look at."""
        c = copy.copy(self)
        c.shift, c.yaw, c.turn = np.zeros(2), 0., np.radians(degrees)
        if aim is not None:
            c.tilt = np.radians(tilt)
            c.height = aim + self.distance * np.sin(c.tilt)
            c.distance = self.distance * np.cos(c.tilt)
        return c


LENS, FAR = (.03, .06), (25., 45.)  # size (share) and place (pixels) of a drawing: good up to the first, usable up to the second


def overlap(one, two):
    return float((one & two).sum() / (one | two).sum())


def placed(sheet, points, quads, masks, least=.9):
    """The sheet with the camera of every side but the front where its drawing really stands: lens and middle.

    Matched by the whole outline of the model. Also returns what is said about sides that are far off, and the sides
    no camera brings near enough. Those keep their camera and have to be drawn again."""
    sheet, front, notes, bad = copy.deepcopy(sheet), Camera(sheet, 0), {}, []
    rows = np.flatnonzero(masks[0].any(1))
    ends = np.array([[0, front.height_at(row), 0] for row in (rows[0], rows[-1] + 1)])
    for y, mask in masks.items():
        if y == 0:
            continue
        view, start = sheet["views"][str(y)], Camera(sheet, y)
        goal, way = outline.contour(mask)
        tree = cKDTree(goal)

        def own(camera):
            return outline.silhouette(camera(points)[0], quads, mask.shape)

        def moved(camera, lens, column, row):
            camera = copy.copy(camera)
            camera.focal, camera.column, camera.middle = camera.focal * (1 + lens), camera.column + column, camera.middle + row
            return camera
        # Once from where the sheet says, once from equal height of both outlines.
        there, here = (np.nonzero(m) for m in (mask, own(start)))
        lens = np.ptp(there[0]) / np.ptp(here[0]) - 1
        even = moved(start, lens, 0, 0)
        here = np.nonzero(own(even))
        even = moved(even, 0, there[1].mean() - here[1].mean(), there[0].min() - here[0].min())
        found = []
        for camera in (start, even):
            for _ in range(25):
                line, normal = outline.contour(own(camera))
                far, near = tree.query(line, k=12)
                near = near[np.arange(len(line)), (far + 20 * ((way[near] * normal[:, None]).sum(2) < .5)).argmin(1)]
                gap = ((goal[near] - line) * way[near]).sum(1)
                slope = np.c_[way[near], (way[near] * (line - [camera.column, camera.middle])).sum(1)]
                weight = 1 / (1 + (gap / max(2., np.median(np.abs(gap)))) ** 2)
                step = np.linalg.lstsq(slope * weight[:, None], gap * weight, rcond=None)[0]
                camera = moved(camera, step[2], *step[:2])
                if np.abs(step * [1, 1, 500]).max() < .05:
                    break
            found += [camera, start if camera is start else even]
        camera = max(found, key=lambda c: overlap(own(c), mask))
        best, size = overlap(own(camera), mask), np.array([.008, 4., 4.])
        while size[1] > .3:  # and then straight for the largest overlap
            near = [moved(camera, *(size * way)) for way in np.r_[np.eye(3), -np.eye(3)]]
            score, k = max((overlap(own(c), mask), k) for k, c in enumerate(near))
            if score > best:
                best, camera = score, near[k]
            else:
                size /= 2
        lens, off = camera.focal / start.focal - 1, np.abs(camera(ends)[0] - start(ends)[0]).max()
        said = f"{100 * lens:+.1f} % larger than its camera says, {off:.0f} pixels off, outline {best:.3f}"
        if abs(lens) > LENS[1] or off > FAR[1] or best < least:
            notes[y] = "draw again: " + said
            bad.append(y)
            continue
        if abs(lens) > LENS[0] or off > FAR[0]:
            notes[y] = said
        view.update(focal_pixels=camera.focal, axis_column=camera.column, middle_row=camera.middle)
    return sheet, notes, bad


def rasterize(at, near, tris, w, h):
    """The nearest triangle at each pixel (-1: none) and the place in it."""
    face, best, place = np.full((h, w), -1), np.full((h, w), -np.inf), np.zeros((h, w, 3))
    p, z = at[tris], near[tris]
    low = np.maximum(np.floor(p.min(1)).astype(int), 0)
    high = np.minimum(np.ceil(p.max(1)).astype(int), [w - 1, h - 1])
    (ax, ay), (bx, by), (cx, cy) = p[:, 0].T, p[:, 1].T, p[:, 2].T
    area = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
    for t in np.flatnonzero((high >= low).all(1) & (np.abs(area) > 1e-12)):
        (x0, y0), (x1, y1) = low[t], high[t]
        x, y = np.arange(x0, x1 + 1)[None] + .5 - cx[t], np.arange(y0, y1 + 1)[:, None] + .5 - cy[t]
        a = ((by[t] - cy[t]) * x + (cx[t] - bx[t]) * y) / area[t]
        b = ((cy[t] - ay[t]) * x + (ax[t] - cx[t]) * y) / area[t]
        c = 1 - a - b
        deep = a * z[t, 0] + b * z[t, 1] + c * z[t, 2]
        part = np.s_[y0:y1 + 1, x0:x1 + 1]
        win = (a >= -1e-6) & (b >= -1e-6) & (c >= -1e-6) & (deep > best[part])
        if win.any():
            best[part][win], face[part][win] = deep[win], t
            place[part][win] = np.stack([a, b, c], -1)[win]
    return face, place


def draw(meshes, camera, box, size, back=235., soft=False):
    """Picture of [(points, triangles, paint)], cut to a box of the drawing and enlarged.

    Paint is None for clay, a colour per triangle, or (uv in pixels per triangle corner, texture, own light of it if any).
    soft: even light from the front, so that no shadow looks like a wrong colour, and little of it on paint, which has the drawn shading already.
    Also returns which triangle each pixel of the doubled picture shows."""
    start = np.cumsum([0] + [len(m[0]) for m in meshes])
    points = np.concatenate([m[0] for m in meshes])
    tris = np.concatenate([m[1] + s for m, s in zip(meshes, start)])
    at, depth = camera(points)
    k = 2 * size / (box[2] - box[0])
    high = 2 * int(round((box[3] - box[1]) * k / 2))
    face, place = rasterize((at - box[:2]) * k, -depth, tris, 2 * size, high)
    hit = face >= 0
    normals = np.concatenate([raster.normals(m[0] @ camera.axes().T, m[1]) for m in meshes])
    shade = np.clip(unit((normals[tris[face[hit]]] * place[hit][..., None]).sum(1)) @ unit(np.array(SOFT if soft else LIGHT)), 0, 1)
    which = face[hit]
    flat = np.zeros(len(which), bool)
    colour, glow, first = np.empty((len(which), 3)), np.zeros((len(which), 3)), 0
    for _, own, paint in meshes:
        here = (which >= first) & (which < first + len(own))
        if isinstance(paint, tuple) and np.ndim(paint[0]):
            uv = (paint[0][which[here] - first] * place[hit][here][..., None]).sum(1)
            colour[here] = sample(paint[1], *uv.T)
            flat |= here
            if len(paint) > 2:
                glow[here] = sample(paint[2], *uv.T)
        else:
            colour[here] = np.broadcast_to(np.array(CLAY if paint is None else paint, float), (len(own), 3))[which[here] - first]
        first += len(own)
    im = np.full((high, 2 * size, 3), back)
    im[hit] = np.clip(colour * (np.where(flat, .8 + .22 * shade, .6 + .42 * shade) if soft else (.42 + .62 * shade))[:, None] + glow, 0, 255)
    return im.reshape(high // 2, 2, size, 2, 3).mean((1, 3)).astype(np.uint8), face
