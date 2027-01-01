"""Ordinary photos in, one reference sheet out: every side of the object straight on, at one scale.

    python photosheet.py PHOTO PHOTO ... --out SHEET --fill 3 [--longest MM | --known PHOTO:X,Y:X,Y:MM]
    python photosheet.py JOB.json --out SHEET [--fill N] [--px 1024] [--threads N]

With photos alone everything is found by itself: `photostart.py` cuts the object out, builds a rough shape and finds the cameras. It
leaves SHEET/start/job.json, which you may correct and run again in the second way. Then colour differences are compared on jointly visible surfaces, and each photo is turned into straight views.
Places no photo shows are left open and marked, or drawn with `--fill N`: N tries by a picture model, and the try that agrees best
with the seen places is kept. A drawn place never replaces a seen one.

JOB.json holds what `together.py` reads (photos, lens, values, points) or {"views": "views.json"} with solved cameras, and a rough
shape in millimetres (Z up, the front looks towards -Y, +X is the object's own left):

 "shape": "rough.glb"                                named parts, or simple solids:
 "solids": [{"part": "body", "outline": [[-20, 0], [20, 0], [20, 60], [-20, 60]], "from": -4, "to": 4, "crown": 2, "axis": "z"},
            {"part": "cap",  "profile": [[0, 0], [9, 0], [9, 14], [0, 14]], "at": [0, 60, 0], "axis": "y"}]
 "parts":  {"body": {"is": "matt grey plastic"}, "cap": {"is": "brushed steel", "mirror": true}}      words for the picture model
 "off":    {"bare": ["label"]}                       more sheets with parts taken off: what lay under them is always drawn

`outline` is the shape seen along `axis`, a list of x,y (x,z along y, y,z along x). `crown` raises both faces towards the middle line.
`wall` makes it a tube of that thickness, open at `from`, and `floor` closes it that deep from the mouth.
`profile` is a turned part, radius and height along its axis. A number may be the name of a value, with - for the other side.

SHEET gets NAME.png per view with transparency, NAME.from.png (green seen, yellow seen at a slant, blue drawn, red still open),
sheet_views.json for the inferred straight views, sheet.png with the photos beside the views, rough.glb, photos/ with the cut out photos and
cameras.json that goes with them (`fit_check.py MODEL.glb SHEET/cameras.json`), and report.json: how much of each view is
seen, and for each photo how far the sheet, put back through its camera, lies from it in colour and place.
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
from PIL import Image, ImageDraw
from scipy import ndimage

from workbench.output_paths import empty_folder
sys.path.insert(0, str(Path(__file__).resolve().parent / "inside"))
from depth_map import eight_bit
from capabilities.retexture.raster import nearest_faces
from workbench import photostart, together
from workbench.sides import Scene
from workbench.sight import Sight, to_glb

VIEWS = [("front", 0, 0), ("right", -90, 0), ("back", 180, 0), ("left", 90, 0), ("top", 0, 90), ("bottom", 0, -90),
         ("front_left", 45, 0), ("back_left", 135, 0), ("back_right", 225, 0), ("front_right", 315, 0),
         ("high_front_left", 45, 40), ("high_back_right", 225, 40)]
SLANT = .5              # below this share of its full size in the photo (30 degrees) a place counts as seen at a slant
LEAST = .12             # flatter than this (7 degrees) a photo shows no surface
COLOURS = {"seen": (70, 170, 90), "slanted": (235, 190, 50), "drawn": (70, 120, 230), "open": (220, 60, 50)}
KINDS = list(COLOURS)


def smooth(low, high, x):
    t = np.clip((x - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)


# --- the rough shape -------------------------------------------------------------------------------------------------------------

def solids(rows, values, out):
    """A rough GLB from simple solids."""
    import quads
    import trimesh

    def n(v):
        if isinstance(v, str):
            key = v.lstrip("-")
            if key not in values:
                raise ValueError(f"a solid names the value {key}, which `values` does not hold")
            return values[key] * (-1 if v[:1] == "-" else 1)
        return float(v)
    parts = {}
    spans = [max(np.ptp([[n(v) for v in p] for p in row["outline"]], axis=0)) for row in rows if "outline" in row]
    fine = max(spans, default=1.) / 40                  # one fineness for all: a bend needs no more than the longest part shows
    for row in rows:
        axis = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}[row.get("axis", "z")]
        if "profile" in row:
            part = quads.turned([(n(r), n(h)) for r, h in row["profile"]], int(row.get("round", 64)), at=[n(v) for v in row.get("at", (0, 0, 0))], axis=axis)
        elif "outline" in row:
            o, low, high, crown = np.array([[n(v) for v in p] for p in row["outline"]]), n(row["from"]), n(row["to"]), n(row.get("crown", 0))
            if (wall := n(row.get("wall", 0))) > 0:
                flat = tube(o, low, high, wall, n(row.get("floor", abs(high - low))))
            else:
                flat = quads.plate(o, low, high)
            points, faces = flat["points"], quads.triangles(flat)
            if crown:
                points, faces = trimesh.remesh.subdivide_to_size(points, faces, fine, max_iter=30)
                half, middle = np.ptp(o[:, 0]) / 2, (o[:, 0].max() + o[:, 0].min()) / 2
                up = (points[:, 2] - low) / max(high - low, 1e-9) * 2 - 1
                points = points.copy()
                points[:, 2] += up * crown * (1 - ((points[:, 0] - middle) / half) ** 2)
            turn = {"z": np.eye(3), "y": np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0]]), "x": np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]])}[row.get("axis", "z")]
            points = points @ turn.T
            part = quads.taken(points, faces)
        else:
            raise ValueError(f"solid {row.get('part')} needs an outline or a profile")
        part = quads.outward(part)
        name = row["part"]
        parts[name] = quads.joined(parts[name], part) if name in parts else part
    quads.write(str(out), parts)
    return out


def tube(outline, low, high, wall, floor):
    """A thin-walled box with its mouth at `low` and a floor `floor` deep inside."""
    import quads
    if (outline[:, 0] * np.roll(outline[:, 1], -1) - np.roll(outline[:, 0], -1) * outline[:, 1]).sum() < 0:
        outline = outline[::-1]
    side = np.roll(outline, -1, 0) - outline
    out = np.stack([side[:, 1], -side[:, 0]], 1) / np.linalg.norm(side, axis=1)[:, None]
    before = np.roll(out, 1, 0)
    inner = outline - wall * (before + out) / (1 + (before * out).sum(1))[:, None]
    way, n = np.sign(high - low), len(outline)
    rings = [(outline, high), (outline, low), (inner, low), (inner, low + way * min(floor, abs(high - low)))]
    points = np.concatenate([np.column_stack((r, np.full(n, h))) for r, h in rings])
    faces = [(r * n + i, r * n + (i + 1) % n, (r + 1) * n + (i + 1) % n, (r + 1) * n + i) for r in range(3) for i in range(n)]
    faces = [tuple(f[::-1]) for f in faces] + [tuple(f) for f in quads.plate_cap(outline)]
    faces += [tuple(3 * n + i for i in f[::-1]) for f in quads.plate_cap(inner)]
    if way < 0:
        faces = [f[::-1] for f in faces]
    # the mouth's floor looks back at the mouth
    faces = [f if f[0] < 3 * n or min(f) < 3 * n else f[::-1] for f in faces]
    return quads.taken(points, faces)


def without(scene, gone):
    """The shape with some parts taken off."""
    from copy import copy
    keep = [j for j, n in enumerate(scene.names) if n not in gone]
    if not keep:
        raise ValueError("`off` takes every part off")
    out, mine = copy(scene), np.isin(scene.owner, keep)
    used, index = np.unique(scene.faces[mine], return_inverse=True)
    out.points, out.faces, out.way = scene.points[used], index.reshape(-1, 3), scene.way[mine]
    out.names, out.owner = [scene.names[j] for j in keep], np.searchsorted(keep, scene.owner[mine])
    return out


# --- what a camera sees of the shape -----------------------------------------------------------------------------------------------

class Look:
    """Which face and which place of the shape lies at each pixel of a camera."""

    def __init__(self, scene, cam, size, normals):
        self.cam, self.size = cam, size
        xy, depth = cam.project(scene.points)
        face = nearest_faces(xy, scene.faces, depth, size)
        self.face = np.asarray(face[0] if isinstance(face, tuple) else face).reshape(size[1], size[0])
        self.hit = self.face >= 0
        ys, xs = np.nonzero(self.hit)
        self.at = (ys, xs)
        start, way = cam.rays(np.column_stack((xs, ys)) + .5)
        f = self.face[self.hit]
        flat, first = scene.way[f], scene.points[scene.faces[f, 0]]
        slope = (way * flat).sum(1)
        t = ((first - start) * flat).sum(1) / np.where(np.abs(slope) < 1e-6, np.nan, slope)
        self.points = np.nan_to_num(start + way * t[:, None])
        corners = scene.points[scene.faces[f]]
        self.points = np.clip(self.points, corners.min(1) - .05, corners.max(1) + .05)
        self.owner = scene.owner[f]
        n = normals[scene.faces[f]] if normals.ndim == 2 and len(normals) == len(scene.points) else None
        self.normal = flat
        if n is not None:                   # smooth over small bends, flat over real edges
            e0, e1, e2 = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0], self.points - corners[:, 0]
            d00, d01, d11 = (e0 * e0).sum(1), (e0 * e1).sum(1), (e1 * e1).sum(1)
            d20, d21 = (e2 * e0).sum(1), (e2 * e1).sum(1)
            den = np.maximum(d00 * d11 - d01 * d01, 1e-12)
            b, c = (d11 * d20 - d01 * d21) / den, (d00 * d21 - d01 * d20) / den
            mix = n[:, 0] * (1 - b - c)[:, None] + n[:, 1] * b[:, None] + n[:, 2] * c[:, None]
            mix /= np.maximum(np.linalg.norm(mix, axis=1), 1e-9)[:, None]
            self.normal = np.where(((mix * flat).sum(1) > .85)[:, None], mix, flat)

    def depth(self, fill=np.inf):
        """How far each pixel's place lies from the camera."""
        out = np.full(self.hit.shape, fill)
        out[self.hit] = -((self.points - self.cam.at) @ self.cam.back)
        return out


def corner_normals(scene):
    """One direction for each corner, from the faces around it that bend little."""
    key = np.unique(np.round(scene.points, 4), axis=0, return_inverse=True)[1].reshape(-1)
    total = np.zeros((key.max() + 1, 3))
    a = scene.points[scene.faces]
    area = np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0])
    for i in range(3):
        np.add.at(total, key[scene.faces[:, i]], area)
    total /= np.maximum(np.linalg.norm(total, axis=1), 1e-12)[:, None]
    return total[key]


class Photo:
    def __init__(self, name, image, cam, scene, normals, cutout=None, finest=np.inf):
        """`finest`: pixels for each unit of length that are of use. A photo with more is worked on reduced."""
        px, _ = cam.project(scene.points)
        pad = .3 * np.ptp(px, axis=0).max()             # only the piece of the photo around the object is worked on
        box = [int(v) for v in (*np.maximum(px.min(0) - pad, 0), *np.minimum(px.max(0) + pad, image.size))]
        if box[2] - box[0] < 8 or box[3] - box[1] < 8:
            raise ValueError(f"photo {name} does not show the shape: its camera or the shape is wrong")
        if cutout is not None and (cutout.size != image.size or ("A" not in cutout.getbands() and "transparency" not in cutout.info)):
            raise ValueError(f"the cutout of photo {name} needs transparency and the upright photo's size")
        if cutout is None and ("A" in image.getbands() or "transparency" in image.info):
            if image.convert("RGBA").getchannel("A").getextrema()[0] < 128:
                cutout = image
        alpha = None if cutout is None else cutout.convert("RGBA").getchannel("A").point(lambda a: 255 if a > 127 else 0)
        if alpha is not None and (bounds := alpha.getbbox()):
            box = [min(box[0], bounds[0]), min(box[1], bounds[1]), max(box[2], bounds[2]), max(box[3], bounds[3])]
        image = eight_bit(image.crop(box)).convert("RGB")
        if alpha is not None:
            alpha = alpha.crop(box)
        zoom = max(finest / cam.scale, 8 / min(image.size))
        if zoom >= .8:
            zoom = 1.
        if zoom < 1:
            size = [max(8, int(v * zoom)) for v in image.size]
            part = (0, 0, *(min(v / zoom, full) for v, full in zip(size, image.size)))
            image = image.resize(size, Image.Resampling.LANCZOS, box=part)
            if alpha is not None:
                alpha = alpha.resize(size, Image.Resampling.LANCZOS, box=part)
        cam = Sight(cam.yaw, cam.pitch, cam.roll, cam.scale * zoom, cam.at, (cam.pixel - box[:2]) * zoom, cam.distance, image.size)
        self.name, self.cam, self.box, self.zoom = name, cam, box, zoom
        self.rgb, alpha = np.asarray(image, np.uint8), None if alpha is None else np.asarray(alpha) > 127
        self.look = Look(scene, cam, image.size, normals)
        if not self.look.hit.any():
            raise ValueError(f"photo {name} does not show the shape: its camera or the shape is wrong")
        self.far = self.look.depth()
        own = np.where(self.look.hit, scene.owner[self.look.face], -1)
        step = .01 * np.ptp(scene.points, axis=0).max()
        edge = np.zeros(own.shape, bool)
        far = np.where(np.isfinite(self.far), self.far, 1e6)
        for axis in (0, 1):
            jump = (np.diff(own, axis=axis) != 0) | (np.abs(np.diff(far, axis=axis)) > step)
            edge |= np.pad(jump, [(0, 1) if i == axis else (0, 0) for i in range(2)]) | np.pad(jump, [(1, 0) if i == axis else (0, 0) for i in range(2)])
        self.border, self.own = ndimage.distance_transform_edt(~edge), own
        self.step = step
        self.mask = self.cut(alpha)
        if not (self.mask & self.look.hit).any():
            raise ValueError(f"the cutout and shape do not overlap in {name}; check their camera and crop")

    def whole_mask(self, size):
        """The object in the photo as it was given."""
        mask = Image.fromarray((self.mask * 255).astype("u1"))
        if self.zoom < 1:
            mask = mask.resize([round(v / self.zoom) for v in mask.size], Image.Resampling.BILINEAR)
        out = Image.new("L", size)
        out.paste(mask, self.box[:2])
        return out

    def cut(self, alpha=None):
        """Use the supplied cutout, or learn the object's rim from its colours."""
        import cv2
        hit = self.look.hit if alpha is None else alpha
        ys, xs = np.nonzero(hit)
        if not len(ys):
            raise ValueError(f"the cutout of photo {self.name} is empty")
        if alpha is not None:
            return hit
        side = max(np.ptp(ys), np.ptp(xs))
        pad, band = int(.25 * side) + 8, max(3, round(.02 * side))
        y0, y1, x0, x1 = max(0, ys.min() - pad), min(hit.shape[0], ys.max() + pad), max(0, xs.min() - pad), min(hit.shape[1], xs.max() + pad)
        part = hit[y0:y1, x0:x1]
        inner, outer = ndimage.binary_erosion(part, iterations=band), ndimage.binary_dilation(part, iterations=band)
        if not inner.any() or not (~outer).any():
            raise ValueError(f"cannot separate {self.name} from its background; give a transparent cutout aligned to the upright photo")
        state = np.where(inner, cv2.GC_FGD, np.where(outer, np.where(part, cv2.GC_PR_FGD, cv2.GC_PR_BGD), cv2.GC_BGD)).astype("u1")
        cv2.setRNGSeed(17)
        cv2.grabCut(self.rgb[y0:y1, x0:x1, ::-1].copy(), state, None, np.zeros((1, 65)), np.zeros((1, 65)), 4, cv2.GC_INIT_WITH_MASK)
        mask = np.zeros(hit.shape, bool)
        mask[y0:y1, x0:x1] = ndimage.binary_opening((state == cv2.GC_FGD) | (state == cv2.GC_PR_FGD)) | inner
        return mask

    def sample(self, points, normal, hidden=(), owner=None):
        """(log colour, trust, share of full size) of places of the shape. Places behind a part in `hidden` are not seen."""
        px, _ = self.cam.project(points)
        h, w = self.mask.shape
        x, y = np.floor(px[:, 0]).astype(int), np.floor(px[:, 1]).astype(int)
        inside = (x >= 2) & (y >= 2) & (x < w - 2) & (y < h - 2)
        x, y = np.clip(x, 2, w - 3), np.clip(y, 2, h - 3)
        eye = self.cam.at + self.cam.back * self.cam.distance - points if self.cam.distance else np.broadcast_to(self.cam.back, points.shape)
        long = np.linalg.norm(eye, axis=1)
        facing = (eye * normal).sum(1) / long
        mine = -((points - self.cam.at) @ self.cam.back)
        near = np.min([self.far[y + j, x + i] for j in (-1, 0, 1) for i in (-1, 0, 1)], axis=0)
        near = np.where(np.isfinite(near), near, 1e6)
        seen = inside & (facing > LEAST) & (mine < self.far[y, x] + self.step) & (mine < near + 3 * self.step)
        if owner is not None:
            seen &= self.own[y, x] == owner
        if len(hidden):
            seen &= ~ndimage.binary_dilation(np.isin(self.own, hidden), iterations=2)[y, x]
        coords = [px[:, 1] - .5, px[:, 0] - .5]
        value = np.stack([ndimage.map_coordinates(self.rgb[..., c], coords, output=np.float32, order=1, mode="nearest") for c in range(3)], 1)
        scale = (self.cam.distance / long if self.cam.distance else 1.) * self.cam.scale
        trust = seen * self.mask[y, x] * smooth(0, 3, self.border[y, x] + .5) * smooth(LEAST, .7, facing) * (scale / 10) ** .5
        return linear_log(value), np.where(seen, trust, 0.), np.where(seen, facing, 0.)


def linear_log(value):
    v = np.clip(value, 0, 255) / 255
    lin = np.where(v <= .04045, v / 12.92, ((v + .055) / 1.055) ** 2.4)
    return np.log(lin + .004)


def shown(log):
    lin = np.clip(np.exp(log) - .004, 0, 1)
    return np.where(lin <= .0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - .055)


# --- the room's light --------------------------------------------------------------------------------------------------------------

class Light:
    """A slow change relative to the other views, fitted at mutually observed points."""

    def __init__(self, points, normal, value, trust, middle, reach):
        self.middle, self.reach = middle, reach
        keep = np.flatnonzero(trust > .02)
        self.tone = np.zeros((42, 3))
        self.good = len(keep) >= 60
        if not self.good:
            return
        if len(keep) > 12000:
            keep = keep[np.linspace(0, len(keep) - 1, 12000).astype(int)]
        x, y, w = self.table(points[keep], normal[keep]), value[keep], trust[keep]
        pull = np.full(x.shape[1], 3e-2 * w.sum() / 7)
        pull[::7] *= .02
        centre, soft = np.median(y, 0), np.ones(len(y))
        for _ in range(12):
            a = x * (w * soft)[:, None]
            self.tone = np.linalg.solve(x.T @ a + np.diag(pull), a.T @ (y - centre))
            off = (y - centre - x @ self.tone).mean(1)
            wide = max(1.48 * np.median(np.abs(off)), .03)
            soft = 1 / (1 + (off / (2 * wide)) ** 2) ** 2
        self.tone[::7] += centre

    def table(self, points, normal):
        q = (points - self.middle) / self.reach
        place = np.column_stack((np.ones(len(q)), q, q * q - 1 / 3))
        lobe = np.concatenate([np.maximum(normal, 0) ** 2, np.maximum(-normal, 0) ** 2], 1)
        return (lobe[:, :, None] * place[:, None]).reshape(len(q), 42)

    def __call__(self, points, normal):
        return self.table(points, normal) @ self.tone


class Room:
    """Relative colour corrections learned only where several photos see the same surface."""

    def __init__(self, photos, looks, scene, parts):
        self.photos, self.scene = photos, scene
        self.mirrors = np.array([j for j, n in enumerate(scene.names) if (parts.get(n) or {}).get("mirror")], int)
        rng = np.random.default_rng(17)
        ends = np.r_[0, np.cumsum([len(look.points) for look in looks])]
        pick = np.sort(rng.choice(int(ends[-1]), min(int(ends[-1]), 160000), replace=False))
        stops = np.searchsorted(pick, ends)
        selected = [pick[a:b] - first for a, b, first in zip(stops, stops[1:], ends)]
        self.points, self.normal, self.owner = (
            np.concatenate([getattr(look, key)[at] for look, at in zip(looks, selected)])
            for key in ("points", "normal", "owner")
        )
        self.rows = [p.sample(self.points, self.normal, owner=self.owner) for p in photos]
        self.regions = []
        for j in range(len(scene.names)):
            own = scene.points[np.unique(scene.faces[scene.owner == j])]
            self.regions.append(((own.max(0) + own.min(0)) / 2, np.maximum(np.ptp(own, axis=0) / 2, 1e-3)))
        self.light = self.fit(range(len(photos)))
        self.base = np.zeros((len(scene.names), 3))
        for j in range(len(scene.names)):
            mine = self.owner == j
            tones = [value[mine & (trust > .02)] for value, trust, _ in self.rows]
            if any(len(tone) for tone in tones):
                self.base[j] = np.median(np.concatenate(tones), axis=0)

    def fit(self, used):
        """Fit changes between photos, giving the same marks the same base colour."""
        mass = np.stack([self.rows[k][1] for k in used])
        mass[mass <= .02] = 0
        common = (mass > 0).sum(0) >= 2
        mass *= common
        value = np.stack([self.rows[k][0] for k in used])
        level = value.mean(2)
        darkest = np.where(mass > 0, level, np.inf).min(0)
        limit = np.where(np.isin(self.owner, self.mirrors), .18, .45)
        weaker = np.maximum(level - darkest - limit, 0)
        weight = mass * np.exp(-(weaker / .25) ** 2)
        reference = (value * weight[..., None]).sum(0) / np.maximum(weight.sum(0), 1e-12)[:, None]
        lights = {}
        for j, region in enumerate(self.regions):
            mine = self.owner == j
            for k, v, w in zip(used, value, mass):
                lights[k, j] = Light(self.points[mine], self.normal[mine], v[mine] - reference[mine], w[mine], *region)
        return lights

    def surface(self, points, normal, owner, hidden=(), without=()):
        """Sample real photographs. Unsupported colour remains uncorrected and keeps its source."""
        used = [k for k in range(len(self.photos)) if k not in without]
        if not used:
            return []
        lights = self.fit(used) if without else self.light
        rows = [self.photos[k].sample(points, normal, hidden, owner) for k in used]
        trust = np.stack([r[1] for r in rows])
        overlap = (trust > .02).sum(0) >= 2
        for k, (value, _, _) in zip(used, rows):
            for j in range(len(self.regions)):
                light = lights[k, j]
                mine = (owner == j) & overlap
                if light.good and mine.any():
                    value[mine] -= light(points[mine], normal[mine])
            if not without:
                value -= self.base[owner]
        levels = np.stack([r[0].mean(1) for r in rows])
        dim = np.where(trust > .02, levels, np.inf).min(0)
        # A competing, darker observation can distinguish a reflection from a printed mark.
        mirror = np.isin(owner, self.mirrors)
        limit = np.where(mirror, .16, .45)
        for value, have, facing in rows:
            excess = np.where(overlap, np.maximum(value.mean(1) - dim - limit, 0), 0)
            have *= np.exp(-(excess / .3) ** 2).clip(.12)
        return rows


# --- the views ---------------------------------------------------------------------------------------------------------------------

def sheet_cameras(scene, px, wanted=VIEWS):
    """Long lenses at one scale around one middle."""
    low, high = scene.points.min(0), scene.points.max(0)
    middle = (low + high) / 2
    wide = 0.
    for _, yaw, pitch in wanted:
        cam = Sight(yaw, pitch, 0, 1, middle, (0, 0))
        wide = max(wide, np.abs(cam.project(scene.points)[0]).max())
    scale = np.floor(px / 2 * .94 / wide * 100) / 100
    return [(name, Sight(yaw, pitch, 0, scale, middle, (px / 2, px / 2), None, (px, px))) for name, yaw, pitch in wanted]


def joined(rows, look, px_mm):
    """Each place from the photo that sees it best; slow changes from all that see it."""
    if not rows or not look.hit.any():
        return np.zeros((*look.hit.shape, 3)), np.zeros_like(look.hit)
    ys, xs = look.at
    pad = int(2 * px_mm) + 2
    y0, x0 = max(0, ys.min() - pad), max(0, xs.min() - pad)
    box = (slice(y0, ys.max() + pad), slice(x0, xs.max() + pad))
    shape, at = look.hit[box].shape, (ys - y0, xs - x0)
    low_sum, low_w = 0., 0.
    detail, best = np.zeros((*shape, 3), np.float32), np.zeros(shape, np.float32)
    wide = .8 * px_mm
    for value, trust, *_ in rows:
        grid, w = np.zeros((*shape, 3), np.float32), np.zeros(shape, np.float32)
        grid[at], w[at] = value, trust
        flat = ndimage.gaussian_filter(w, wide, truncate=3)
        slow = np.stack([ndimage.gaussian_filter(grid[..., c] * w, wide, truncate=3) for c in range(3)], -1) / np.maximum(flat, 1e-6)[..., None]
        calm = ndimage.gaussian_filter(w, .25 * px_mm)
        weight = w * calm
        low_sum, low_w = low_sum + weight[..., None] * slow, low_w + weight
        use = weight > best
        detail[use], best[use] = (grid - slow)[use], weight[use]
    out = low_sum / np.maximum(low_w[..., None], 1e-12) + detail
    whole, known = np.zeros((*look.hit.shape, 3)), np.zeros(look.hit.shape, bool)
    whole[box], known[box] = out, low_w > 1e-5
    return whole, known & look.hit


def view_of(room, scene, look, owner, hidden=(), without=()):
    """One straight view: colour, alpha, and for each pixel how it is known. `owner` names each pixel's part as `room` counts them."""
    cam = look.cam
    rows = room.surface(look.points, look.normal, owner, hidden, without)
    surface, known = joined(rows, look, cam.scale)
    facing = np.zeros(look.hit.shape)
    facing[look.at] = np.max([np.where(r[1] > .01, r[2], 0) for r in rows], 0)
    log = np.zeros((*look.hit.shape, 3))
    log[look.at] = room.base[owner]
    log = log + np.where(known[..., None], surface, 0)
    kind = np.where(~look.hit, -1, np.where(~known, KINDS.index("open"), np.where(facing >= SLANT, KINDS.index("seen"), KINDS.index("slanted"))))
    own = np.full(look.hit.shape, -1)
    own[look.at] = owner
    return {"look": look, "log": log, "kind": kind, "cam": cam, "base": room.base[owner], "owner": owner,
            "own": own, "far": look.depth()}


def cover(scene, cam, size, fine=3):
    big = Sight(cam.yaw, cam.pitch, cam.roll, cam.scale * fine, cam.at, cam.pixel * fine, None, (size[0] * fine, size[1] * fine))
    xy, depth = big.project(scene.points)
    face = nearest_faces(xy, scene.faces, depth, big.size)
    face = np.asarray(face[0] if isinstance(face, tuple) else face).reshape(big.size[1], big.size[0]) >= 0
    return face.reshape(size[1], fine, size[0], fine).mean((1, 3))


def picture(view, scene):
    rgb = shown(view["log"])
    hit = view["look"].hit
    near = ndimage.distance_transform_edt(~hit, return_distances=False, return_indices=True)
    rgb = rgb[tuple(near)]
    alpha = cover(scene, view["cam"], view["cam"].size)
    return Image.fromarray(np.concatenate([np.rint(rgb * 255), np.rint(alpha * 255)[..., None]], -1).astype("u1"), "RGBA")


def coloured(kind):
    out = np.full((*kind.shape, 3), 255, "u1")
    for i, name in enumerate(KINDS):
        out[kind == i] = COLOURS[name]
    return Image.fromarray(out)


# --- what no photo shows -----------------------------------------------------------------------------------------------------------

class Drawer:
    """Lets Artpipe's picture model draw the open places of one view, several tries, each place shared with the views after it."""

    def __init__(self, folder, tries, thing, words):
        self.folder, self.tries, self.thing, self.words, self.done = folder, tries, thing, words, []

    def known(self, view):
        """Places that an earlier view has drawn already."""
        look, open_ = view["look"], view["kind"][view["look"].at] == KINDS.index("open")
        for other in self.done:
            if not open_.any():
                return
            cam = other["cam"]
            points, normal = look.points[open_], look.normal[open_]
            value, supported = reproject(other, points, view["owner"][open_], ("drawn",), 1.5 / cam.scale)
            good = supported & (normal @ cam.back > .35)
            rows = np.flatnonzero(open_)[good]
            at = (look.at[0][rows], look.at[1][rows])
            view["log"][at], view["kind"][at] = value[good], KINDS.index("drawn")
            open_[rows] = False

    def prompt(self, name, view, names, large):
        parts, count = np.unique(view["owner"][large[view["look"].at]], return_counts=True)
        parts = parts[count > .1 * count.sum()]                 # a part named for a few pixels would be drawn all over the place
        said = ", ".join(f"the {names[j].replace('_', ' ')} is {self.words[names[j]]['is']}" for j in parts if self.words.get(names[j], {}).get("is"))
        side = {"front": "front end", "back": "back end", "top": "top", "bottom": "underside"}.get(name.split(".")[-1], name.split(".")[-1].replace("_", " ") + " side")
        return (f"Continue the surface of {self.thing}, seen straight on from its {side}, into the empty place, with the same plain surface, colour and even light as beside it"
                + (f": {said}" if said else "") + ". No text, no logo, no new parts.")

    def draw(self, name, view, names, scene):
        """Fill the open places of a view. Small ones are continued from beside them, larger ones drawn."""
        self.known(view)
        open_ = view["kind"] == KINDS.index("open")
        told = {"open_px": int(open_.sum())}
        if open_.any():
            thick = max(2, round(.008 * max(np.ptp(q) for q in view["look"].at)))
            core = ndimage.binary_erosion(open_, iterations=thick)
            core = ndimage.binary_opening(core) if core.sum() > 60 else np.zeros_like(core)
            large = ndimage.binary_dilation(core, iterations=thick + 1) & open_
            beside(view, open_)                                 # also the calm guess the model starts from and the scores compare with
            told["by"] = "continued from beside"
            if self.tries and large.any():
                told.update(self.model(name, view, large, names, scene))
            view["kind"][open_] = KINDS.index("drawn")
        self.done.append(view)
        return told

    def model(self, name, view, open_, names, scene):
        import hashlib
        import shutil
        calm, rgb = view["log"].copy(), picture(view, scene)
        ys, xs = np.nonzero(view["look"].hit)
        pad = 12
        box = (max(0, xs.min() - pad), max(0, ys.min() - pad), min(rgb.width, xs.max() + pad), min(rgb.height, ys.max() + pad))
        times = max(1., 1024 / max(box[2] - box[0], box[3] - box[1]))
        size = tuple(max(16, int(round((box[i + 2] - box[i]) * times / 16)) * 16) for i in (0, 1))
        paper = Image.new("RGB", rgb.size, (236, 236, 236))
        paper.paste(rgb, mask=rgb.getchannel("A"))
        work = photostart.ROOT / "output" / "photosheet" / hashlib.sha256(str(self.folder.resolve()).encode()).hexdigest()[:12]
        work.mkdir(parents=True, exist_ok=True)
        start, mask = work / f"{name}.png", work / f"{name}.mask.png"
        paper.crop(box).resize(size, Image.LANCZOS).save(start)
        Image.fromarray((ndimage.binary_dilation(open_, iterations=1) * 255).astype("u1")).crop(box).resize(size, Image.BILINEAR).save(mask)
        words, best, rows = self.prompt(name, view, names, open_), None, []
        for seed in range(17, 17 + self.tries):
            brief = {"goal": "inpaint", "input": str(start.relative_to(photostart.ROOT)), "mask": str(mask.relative_to(photostart.ROOT)), "prompt": words, "method": "fill", "seed": seed}
            file = photostart.made(brief, "sheet-" + name.replace(".", "-").replace("_", "-"), "retouched.png")
            drawn = paper.copy()
            with Image.open(file) as image:
                drawn.paste(image.convert("RGB").resize((box[2] - box[0], box[3] - box[1]), Image.LANCZOS), box[:2])
            value = linear_log(np.asarray(drawn, float).reshape(-1, 3)).reshape(calm.shape)
            score = self.score(value, calm, open_, view)
            rows.append({"seed": seed, **score})
            shutil.copyfile(file, self.folder / "tries" / f"{name}.{seed}.png")
            if score["rim"] is not None and score["rim"] > .18:
                continue
            if best is None or score["off"] < best[0]:
                best = (score["off"], value, seed)
        if best is None:
            return {"by": "continued from beside", "tries": rows, "kept": None,
                    "why": "every drawn try disagreed with the photographed rim"}
        tone = (calm[open_].mean(0) - best[1][open_].mean(0)) * .5                # half the way back to the tone beside it
        view["log"] = np.where(open_[..., None], best[1] + tone, calm)
        return {"by": "drawn", "prompt": words, "tries": rows, "kept": best[2]}

    @staticmethod
    def score(value, calm, open_, view):
        """How little a try disagrees with what is seen: its tone beside the seen rim, its tone in all, and lines where the shape has none."""
        observed = np.isin(view["kind"], [KINDS.index("seen"), KINDS.index("slanted")])
        rim = observed & ndimage.binary_dilation(open_, iterations=3)
        grey = value.mean(-1)
        edge = np.hypot(ndimage.sobel(grey, 0), ndimage.sobel(grey, 1)) / 8
        flat = np.hypot(ndimage.sobel(calm.mean(-1), 0), ndimage.sobel(calm.mean(-1), 1)) / 8
        here = view["look"].face.copy()
        own = np.full(here.shape, -1)
        own[view["look"].at] = view["owner"]
        quiet = open_ & ~ndimage.binary_dilation((ndimage.maximum_filter(own, 3) != ndimage.minimum_filter(own, 3)), iterations=3)
        told = {"rim": float(np.abs(value - calm)[rim].mean()) if rim.any() else None, "tone": float(np.abs(value[open_].mean(0) - calm[open_].mean(0)).mean()),
                "new_lines": float(np.maximum(edge - flat, 0)[quiet].mean() * 4) if quiet.any() else 0.}
        return {**{k: round(v, 3) if v is not None else None for k, v in told.items()},
                "off": round(sum(v for v in told.values() if v is not None), 3)}


def beside(view, open_):
    """Continue the nearest known places of the same part, calmly."""
    look, log = view["look"], view["log"]
    own = np.full(look.hit.shape, -1)
    own[look.at] = view["owner"]
    base = np.zeros((*look.hit.shape, 3))
    base[look.at] = view["base"]
    for j in np.unique(own[open_]):
        mine, gap = (own == j) & ~open_, (own == j) & open_
        wide = max(2., .6 * view["cam"].scale)
        near = ndimage.gaussian_filter(mine.astype(float), wide, truncate=6)
        for c in range(3):
            rest = ndimage.gaussian_filter(np.where(mine, log[..., c] - base[..., c], 0), wide, truncate=6)
            log[..., c][gap] = (base[..., c] + np.clip(rest / np.maximum(near, .02), -.6, .6))[gap]


# --- back into the photos ----------------------------------------------------------------------------------------------------------

def lab(rgb):
    lin = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
    xyz = lin @ np.array([[.4124, .3576, .1805], [.2126, .7152, .0722], [.0193, .1192, .9505]]).T / (.9505, 1, 1.089)
    f = np.where(xyz > .008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def shifts(a, b, use, tile=24, reach=4):
    """How far small pieces with a pattern lie apart in two pictures, in pixels."""
    import cv2
    out, a, b = [], a.astype(np.float32), b.astype(np.float32)
    for y in range(reach, a.shape[0] - tile - reach, tile // 2):
        for x in range(reach, a.shape[1] - tile - reach, tile // 2):
            if use[y:y + tile, x:x + tile].mean() < .95:
                continue
            piece = b[y:y + tile, x:x + tile]
            if piece.std() < 8 or a[y:y + tile, x:x + tile].std() < 8:
                continue
            match = cv2.matchTemplate(a[y - reach:y + tile + reach, x - reach:x + tile + reach], piece, cv2.TM_CCOEFF_NORMED)
            _, best, _, (i, j) = cv2.minMaxLoc(match)
            if best < .6:
                continue
            fine = [0., 0.]
            for n, (p, line) in enumerate(((i, match[j]), (j, match[:, i]))):
                if 0 < p < len(line) - 1:
                    l, m, r = line[p - 1:p + 2]
                    fine[n] = float((l - r) / (2 * (l - 2 * m + r) - 1e-9))
            out.append((x + tile / 2, y + tile / 2, i + fine[0] - reach, j + fine[1] - reach))
    return np.array(out).reshape(-1, 4)


def reproject(view, points, owners, allowed, tolerance):
    """Sample only pixels with the requested provenance, on the same part and at the same depth."""
    cam = view["cam"]
    px = cam.project(points)[0] - .5
    low = np.floor(px).astype(int)
    frac = px - low
    depth = -((points - cam.at) @ cam.back)
    target = np.array([KINDS.index(name) for name in allowed])
    value, weight = np.zeros((len(points), 3)), np.zeros(len(points))
    for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
        corner = low + (dx, dy)
        inside = ((corner >= 0) & (corner < cam.size)).all(1)
        x, y = np.clip(corner, 0, np.array(cam.size) - 1).T
        good = inside & np.isin(view["kind"][y, x], target) & (view["own"][y, x] == owners)
        good &= np.abs(view["far"][y, x] - depth) < tolerance
        blend = (frac[:, 0] if dx else 1 - frac[:, 0]) * (frac[:, 1] if dy else 1 - frac[:, 1]) * good
        value += view["log"][y, x] * blend[:, None]
        weight += blend
    return value / np.maximum(weight, 1e-12)[:, None], weight >= .5


def put_back(room, scene, views):
    """Each photo beside the sheet in the same camera and light, and beside what the other photos alone say."""
    told, panels = {}, []
    for k, photo in enumerate(room.photos):
        look = photo.look
        base = room.base[look.owner]
        light = base.copy()
        for j in range(len(scene.names)):
            mine = look.owner == j
            if room.light[k, j].good:
                light[mine] += room.light[k, j](look.points[mine], look.normal[mine])
        log, best = np.full((len(look.points), 3), np.nan), np.zeros(len(look.points))
        for view in views:
            cam = view["cam"]
            facing = look.normal @ cam.back
            candidate = np.flatnonzero(facing > best + .02)
            value, supported = reproject(view, look.points[candidate], look.owner[candidate], ("seen", "slanted"), photo.step)
            good = candidate[supported]
            log[good], best[good] = value[supported] - base[good], facing[good]
        rows = room.surface(look.points, look.normal, look.owner, without=(k,))
        other, known = joined(rows, look, photo.cam.scale)
        alone = np.where(known[look.at][:, None], other[look.at], np.nan)
        inner = photo.mask[look.at] & (photo.border[look.at] > 1.5)
        real, row = photo.rgb / 255., {}
        for name, value, tone in (("sheet", log, light), ("others", alone, 0)):
            use = np.isfinite(value).all(1) & inner
            image = real.copy()
            image[look.at] = np.where(np.isfinite(value).all(1)[:, None], shown(np.nan_to_num(value) + tone), .5)
            coverage = round(float(use.sum() / max(inner.sum(), 1)), 3)
            row[name + "_image"] = image
            if use.sum() < 200:
                row[name] = {"covers": coverage, "why": "too few pixels with photographic evidence to score"}
                continue
            off = np.linalg.norm(lab(image[look.at][use]) - lab(real[look.at][use]), axis=1)
            full = np.zeros(look.hit.shape, bool)
            full[look.at] = use
            moved = shifts(real.mean(-1) * 255, image.mean(-1) * 255, full)
            far = np.hypot(moved[:, 2], moved[:, 3])
            row[name] = {"covers": coverage, "colour_off": round(float(np.median(off)), 2), "colour_off_90": round(float(np.percentile(off, 90)), 2),
                         "place_off_px": round(float(np.median(far)) / photo.zoom, 2) if len(far) else None, "place_off_mm": round(float(np.median(far)) / photo.cam.scale, 3) if len(far) else None, "pieces": len(far)}
        rim_a, rim_b = (m ^ ndimage.binary_erosion(m) for m in (photo.mask, look.hit))
        away = np.r_[ndimage.distance_transform_edt(~rim_a)[rim_b], ndimage.distance_transform_edt(~rim_b)[rim_a]]
        row["outline"] = {"mean_px": round(float(away.mean()) / photo.zoom, 2), "mean_mm": round(float(away.mean() / photo.cam.scale), 3), "worst_20th_px": round(float(np.percentile(away, 95)) / photo.zoom, 2)}
        ys, xs = np.nonzero(look.hit)
        cut = (slice(max(0, ys.min() - 8), ys.max() + 8), slice(max(0, xs.min() - 8), xs.max() + 8))
        panels.append((photo.name, real[cut].copy(), row.pop("sheet_image", real)[cut].copy(),
                       row.pop("others_image", real)[cut].copy()))
        told[photo.name] = row
    return told, panels


def check_board(panels, out, high=420):
    rows = []
    for name, real, sheet, others in panels:
        off = np.clip(np.linalg.norm(lab(sheet) - lab(real), axis=-1)[..., None] / 40, 0, 1) * (1., .55, .2)
        cells = [(name, real), ("sheet in the same camera and light", sheet), ("from the other photos alone", others), ("colour off, white at 40", off)]
        images = [Image.fromarray((np.clip(c, 0, 1) * 255).astype("u1")) for _, c in cells]
        ratio = min(high / images[0].height, 560 / images[0].width)
        rows.append([(n, i.resize((round(i.width * ratio), round(i.height * ratio)), Image.LANCZOS)) for (n, _), i in zip(cells, images)])
    sheet = Image.new("RGB", (max(sum(i.width + 8 for _, i in r) for r in rows) + 8, sum(r[0][1].height + 22 for r in rows) + 8), (255, 255, 255))
    draw, y = ImageDraw.Draw(sheet), 4
    for r in rows:
        x = 8
        for name, image in r:
            draw.text((x, y), name, fill=(0, 0, 0))
            sheet.paste(image, (x, y + 14))
            x += image.width + 8
        y += r[0][1].height + 22
    sheet.save(out)


# --- the whole run -----------------------------------------------------------------------------------------------------------------

class ProvisionalCameras(ValueError):
    """The views are available for inspection but cannot support a sheet."""


def load(file, out):
    """(photos as {name: path}, cameras, named lengths, what the camera solve says)"""
    row = json.loads(file.read_text())
    unknown = set(row) - {"photos", "lens", "values", "points", "note", "views", "shape", "solids", "parts", "off", "object"}
    if unknown:
        raise ValueError(f"JOB.json knows no {', '.join(sorted(unknown))}")
    if "views" in row:
        source = (file.parent / row["views"]).resolve()
        rows = json.loads(source.read_text())["views"]
        if not rows or len({v["name"] for v in rows}) != len(rows):
            raise ValueError("the camera file needs at least one view and each must have a different name")
        held = [v["name"] for v in rows if v.get("provisional") or not v.get("reference", True)]
        if held:
            raise ProvisionalCameras(f"Camera evidence is provisional for {', '.join(held)}.")
        paths = {photostart.file_label(v["name"]): (source.parent / v["image"]).resolve() for v in rows}
        cams = {}
        for v in rows:
            name = v["name"]
            size = photostart.photo_size(paths[name])
            cams[name] = Sight.read(v, size)
            if cams[name].scale <= 0 or not np.isfinite(cams[name].scale):
                raise ValueError(f"photo {name} needs a positive camera scale")
        return row, paths, cams, dict(row.get("values") or {}), []
    paths = {n: (file.parent / p["picture"]).resolve() for n, p in row["photos"].items()}
    sizes = {n: photostart.photo_size(p) for n, p in paths.items()}
    m, v, found = together.solve({k: row[k] for k in ("photos", "lens", "values", "points") if k in row}, sizes)
    values = {k: x if x is not None else found["found"][f"value {k}"]["mm"] for k, x in (row.get("values") or {}).items()}
    (out / "solved.json").write_text(json.dumps(found, indent=1) + "\n")
    if not found["sure"]:
        raise ProvisionalCameras(f"The marked cameras are provisional. The camera report is in {out / 'solved.json'}.")
    return row, paths, {n: m.camera(v, i) for i, n in enumerate(m.names)}, values, found["said"]


def sheet_views(views, out, files):
    """The sheet in the form the 3D blocks read."""
    middle = views[0]["cam"].at
    low = min(v["look"].points[:, 2].min() for v in views if len(v["look"].points))
    high = max(v["look"].points[:, 2].max() for v in views if len(v["look"].points))
    rows = []
    for view, (name, file) in zip(views, files):
        told = view["cam"].told()
        rows.append({"name": name, "image": file, **told, "reference": False, "provenance": f"{name}.from.png"})
    flat = {"camera_axes": ["right", "up", "toward_camera"],
            "sun": {"direction_camera": [0., 0., 1.], "strength_watts_per_square_metre": 0., "angular_diameter_radians": .2},
            "environment": {"type": "constant", "linear_rgb": [1., 1., 1.], "strength": 1.}, "exposure_stops": 0,
            "tone_curve": "Blender Standard", "look": "None", "gamma": 1, "display": "sRGB", "transparent_background": True,
            "image_mapping": {"views": "standard"},
            "render": {"integrator": "Blender Cycles", "samples": 16, "seed": 17, "denoise": True, "max_bounces": 2, "diffuse_bounces": 1,
                       "glossy_bounces": 1, "transmission_bounces": 2}}
    (out / "sheet_views.json").write_text(json.dumps({"height": round(float(high - low) / 1000, 6), "views": rows, "lighting": flat}, indent=1) + "\n")
    return middle


def board(photos, views, names, pictures, out, px=430):
    """The photos in the first row, the straight views below, every view with its map of how it is known."""
    cells = []
    for p in photos:
        ys, xs = np.nonzero(p.look.hit)
        c, r = ((xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2), max(np.ptp(xs), np.ptp(ys)) * .58
        box = [int(c[0] - r), int(c[1] - r), int(c[0] + r), int(c[1] + r)]
        cells.append((f"photo {p.name}", Image.fromarray(p.rgb).crop(box).resize((px, px), Image.LANCZOS), None))
    for view, name, image in zip(views, names, pictures):
        paper = Image.new("RGB", image.size, (236, 236, 236))
        paper.paste(image, mask=image.getchannel("A"))
        cells.append((name, paper.resize((px, px), Image.LANCZOS), coloured(view["kind"]).resize((px // 4, px // 4), Image.NEAREST)))
    across = max(len(photos), 4)
    first = len(photos)
    rows = 1 + -(-(len(cells) - first) // across)
    sheet = Image.new("RGB", (across * (px + 8) + 8, rows * (px + 26) + 30), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    for i, (name, image, small) in enumerate(cells):
        x, y = (i, 0) if i < first else ((i - first) % across, 1 + (i - first) // across)
        at = (8 + x * (px + 8), 4 + y * (px + 26))
        draw.text((at[0] + 4, at[1]), name, fill=(0, 0, 0))
        sheet.paste(image, (at[0], at[1] + 14))
        if small:
            sheet.paste(small, (at[0] + px - small.width, at[1] + 14 + px - small.height))
    x = 12
    for name in KINDS:
        draw.rectangle([x, sheet.height - 20, x + 12, sheet.height - 8], fill=COLOURS[name])
        draw.text((x + 16, sheet.height - 20), name, fill=(0, 0, 0))
        x += 90
    sheet.save(out)


def shares(view):
    kind = view["kind"][view["kind"] >= 0]
    return {n: round(float((kind == i).mean()), 3) if kind.size else 0. for i, n in enumerate(KINDS)}


def run(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", nargs="+", metavar="PHOTO or JOB.json")
    parser.add_argument("--out", required=True)
    parser.add_argument("--px", type=int, default=1024)
    parser.add_argument("--fill", type=int, default=0)
    parser.add_argument("--longest", type=float)
    parser.add_argument("--known")
    parser.add_argument("--shape", type=Path, help="rough GLB seed to pose with the photos")
    parser.add_argument("--cutouts", nargs="+")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args(argv)
    if args.px < 16 or args.fill < 0:
        raise ValueError("give --px of at least 16 and a nonnegative --fill count")
    out, first = Path(args.out), []
    empty_folder(out)
    if args.source[0].lower().endswith(".json"):
        if len(args.source) > 1 or args.longest is not None or args.known or args.cutouts or args.shape:
            raise ValueError("JOB.json stands alone: photos, shape, sizes and cutouts belong inside it")
        file = Path(args.source[0])
    else:
        photostart.THREADS = max(1, args.threads)
        first = photostart.start(args.source, out / "start", args.longest, args.known, shape=args.shape, cutouts=args.cutouts)["said"]
        file = out / "start" / "job.json"
    row, paths, cams, values, say = load(file, out)
    say = first + say
    say.append("The straight views use the rough shape. Use cameras.json to compare with the actual photos.")
    if len(paths) == 1:
        say.append("Only one camera is available. Its colour is kept without estimating a light or checking another photo.")
    if "shape" in row:
        shape = (file.parent / row["shape"]).resolve()
    elif "solids" in row:
        shape = solids(row["solids"], values, out / "rough.glb")
    else:
        raise ValueError("give `shape`, a GLB with named parts, or `solids`")
    scene = Scene(str(shape))
    normals = corner_normals(scene)
    cutouts = {n: (file.parent / p["cutout"]).resolve() for n, p in (row.get("photos") or {}).items() if "cutout" in p}
    cameras = sheet_cameras(scene, args.px)
    finest = 1.3 * cameras[0][1].scale
    photos, records = [], []
    (out / "photos").mkdir(exist_ok=True)               # the photos without their ground: what fit_check.py and the other blocks read
    for name, path in paths.items():
        whole = photostart.open_photo(path)
        mask = photostart.open_photo(cutouts[name]) if name in cutouts else None
        photo = Photo(name, whole, cams[name], scene, normals, mask, finest)
        photos.append(photo)
        whole = whole.convert("RGBA")
        whole.putalpha(photo.whole_mask(whole.size))
        whole.save(out / "photos" / f"{photo.name}.png")
        records.append({"name": name, "image": f"photos/{name}.png", **cams[name].told(), "size": list(whole.size), "unanchored_axes": []})
    (out / "cameras.json").write_text(json.dumps({"views": records}, indent=1) + "\n")
    names, words = [n for n, _ in cameras], row.get("parts") or {}
    looks = [Look(scene, cam, cam.size, normals) for _, cam in cameras]
    room = Room(photos, looks, scene, words)
    (out / "tries").mkdir(exist_ok=True)
    thing, report = row.get("object", "the object"), {"said": say, "views": {}, "drawn": {}}
    for sheet, gone in {"": [], **(row.get("off") or {})}.items():
        if sheet:
            photostart.file_label(sheet)
        if wrong := set(gone) - set(scene.names):
            raise ValueError(f"`off` names {', '.join(sorted(wrong))}, which is no part. The parts are {', '.join(scene.names)}")
        here, part, seen = scene, normals, looks
        if gone:
            here = without(scene, gone)
            part = corner_normals(here)
            seen = [Look(here, cam, cam.size, part) for _, cam in cameras]
        real = np.array([scene.names.index(n) for n in here.names])
        views = [view_of(room, here, look, real[look.owner], [scene.names.index(n) for n in gone]) for look in seen]
        folder = out / sheet if sheet else out
        (folder / "tries").mkdir(parents=True, exist_ok=True)
        drawer = Drawer(folder, args.fill, thing, words)
        for name, view in sorted(zip(names, views), key=lambda v: (names.index(v[0]) >= 6, -(v[1]["kind"] == KINDS.index("open")).sum())):
            label = f"{sheet}.{name}" if sheet else name
            if args.fill:
                report["drawn"][label] = drawer.draw(name, view, scene.names, here)
            report["views"][label] = shares(view)
        pictures = [picture(v, here) for v in views]
        for name, view, image in zip(names, views, pictures):
            image.save(folder / f"{name}.png")
            coloured(view["kind"]).save(folder / f"{name}.from.png")
        sheet_views(views, folder, [(n, f"{n}.png") for n in names])
        board(photos, views, names, pictures, folder / "sheet.png")
        if not sheet:
            report["photos"], panels = put_back(room, scene, views)
            check_board(panels, out / "check.png")
    (out / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({"ok": True, "said": say, "photos": report["photos"],
                      "open": {n: v["open"] for n, v in report["views"].items() if v["open"] > .02},
                      "drawn": {n: v["drawn"] for n, v in report["views"].items() if v["drawn"] > 0},
                      "files": [str(out / n) for n in ("sheet.png", "check.png", "sheet_views.json", "cameras.json", "report.json")]}))


def main(argv=None):
    try:
        run(argv)
        return 0
    except ProvisionalCameras as e:
        print(json.dumps({"ok": False, "error": str(e),
                          "next": "Read the camera report, then omit the provisional views or replace them with calibrated views."}))
        return 1
    except KeyError as e:
        what = f"{e} is missing"
    except (ValueError, OSError) as e:
        what = str(e)
    print(json.dumps({"ok": False, "error": what}))
    return 1


if __name__ == "__main__":
    sys.exit(main())
