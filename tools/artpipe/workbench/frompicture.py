"""Give every named part of a model its surface from one picture or a few, and continue it where they show nothing.

    python frompicture.py MODEL.glb VIEWS.json --out FOLDER [--look LOOK.json] [--rounds 3] [--threads 3]

VIEWS.json is what `sight.py solve` writes, or `sight.py join` for several pictures of one object: light and shine are taken off
each by itself, all are brought to the first through the same places or else the same material, and they run into each other. The model needs named parts at true size and nothing else: each part gets its own
flat layout and texture. Light and shadow are taken off, then each part continues its own material and never that of another.
FOLDER gets model.glb, maps/PART/, source.png pictures (green seen, yellow tone only, blue continued, red marks), views.json
with the light found and the finish you declared (`finish_check.py` reads both), compare.png and report.json. LOOK.json, with only what you know:

{"parts": {"leg_*": {"like": "legs", "rough": 0.8, "metal": 0, "shine": 0.5, "grain": [0, 0, 1], "directed": "wood"},
           "seat_*": {"turned": {"at": [0, 0, 0], "axis": [0, 0, 1]}, "piece_mm": 16}},
 "marks": [{"kind": "stain", "at": [492, 508, 14]}, {"kind": "mirror", "outline": [[500, 340], [540, 340], [540, 430]]}],
 "lamp":  {"glints": [[512, 285]]},
 "unseen": [{"part": "leg_*", "facing": [0, 0, -1], "kind": "end_grain", "tone": -0.15}]}

Parts with the same `like` lend each other their surface. `grain` is the way fibres or tool marks run,
the long way of the part if you give none. `directed` says what runs along it: wood, brushed or cloth. How strongly it runs is
measured where the part is seen (`likeness.py`), and the unseen sides get the same contrast, direction and share of spots and wear;
report.json tells the numbers. `swatch` may name a flat picture of the material, its direction upright, drawn by a picture model from
the seen surface: it is brought to the same numbers. Look first whether it shows nails, knots or joints that the object has not. `turned` names an axis for
a part that is a piece of something round. Marks stay where the picture shows them and are never repeated: stain, dent, ornament,
label. A part whose painted or printed ornament runs all round gets `"pattern": true` instead: all of it goes on over one ground colour.
`mirror` (a reflection or cast shadow) gives its fine detail but not its tone, `glint` gives nothing. `at` is x, y and
radius in pixels. Strong single spots are found alone and treated like stains. `lamp` may give `towards` (right, up, to the
camera) and `share` (lamp over sky) instead of glints. With several pictures `lamp` and the marks are those of the first; `lamps`
gives the others theirs by the picture's name, and a mark says `"view": NAME`. `unseen` faces get a `plain` surface or `end_grain`; `tone` is added to
the logarithm of the colour. Wood is cut across wherever a face stands across its `grain`, said or not: name `end_grain` only to change its tone. Surfaces seen under less than 15 degrees give their tone alone."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import fnmatch
import functools
import json
import os
from pathlib import Path, PureWindowsPath
import re
import sys
import tempfile
import types

os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")
for limit in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(limit, "1")

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent / "inside")]
if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from capabilities.retexture import raster
from capabilities.retexture.mesh import to_linear, to_srgb, unit
from depth_map import eight_bit
from host_info import inventory
import quads
from workbench import fit_check, likeness, patches, photograph, repeat_check, unwrap
from workbench.check_surface import Surface
from workbench.output_paths import empty_folder
from workbench.sight import Sight, cover_of

STEEP = np.sin(np.radians([15, 23]))        # below the first only the tone counts, above the second everything
MARKS = ("stain", "dent", "ornament", "label", "mirror", "glint")
UNSEEN = ("plain", "end_grain")
KINDS = ("wood", "brushed", "cloth")          # they have a direction; how strong it is, the seen surface tells
LUMA = np.array([.2126, .7152, .0722])
DARKEST = .004
MOST = 1.8e6                                # texels of one part
MIB = 2**20


@dataclass(frozen=True)
class PhotoPlan:
    ratio: float
    mapped: bool
    estimated_mib: int


def photo_budget(dimensions, free_mib, disk_mib, *, surface_mib=lambda ratio: 0.):
    """Choose a joint scale before allocating photo arrays, with room for one active photo."""
    pixels = [w * h for w, h in dimensions]
    available = (free_mib if free_mib is not None else 10 * 1024) - 2048
    disk = ((disk_mib if disk_mib is not None else 0) - 64) * MIB

    def estimate(ratio, mapped):
        sizes = [max(1, round(w * ratio)) * max(1, round(h * ratio)) for w, h in dimensions]
        # Visibility, lighting and comparison temporaries for the current view, plus live image data across views.
        active, retained = (768, 128) if mapped else (640, 384)
        return int(np.ceil((active * max(sizes) + retained * sum(sizes)) / MIB + surface_mib(ratio)))

    if estimate(1., False) <= available:
        return PhotoPlan(1., False, estimate(1., False))
    # Budget all spill files, including the decoded inputs, visibility, lamps and masks.
    choices = []
    for mapped in (True, False):
        if mapped and disk <= 0:
            continue
        low, high = 0., 1.
        if mapped:
            high = min(high, (disk / (400 * sum(pixels))) ** .5)
        if estimate(high, mapped) <= available:
            choices.append(PhotoPlan(high, mapped, estimate(high, mapped)))
            continue
        for _ in range(24):
            ratio = (low + high) / 2
            if estimate(ratio, mapped) <= available:
                low = ratio
            else:
                high = ratio
        if low >= .1:
            choices.append(PhotoPlan(low, mapped, estimate(low, mapped)))
    if choices:
        return max(choices, key=lambda option: option.ratio)
    raise ValueError("too little free memory or job disk space for photo projection; free memory or use smaller pictures with their resized cameras")


class PhotoStore:
    """Hold immutable full-frame arrays in the job folder for the duration of one projection."""

    def __init__(self, folder):
        self.folder = folder
        self.mappings = []

    def keep(self, values):
        path = self.folder / f"{len(self.mappings)}.npy"
        np.save(path, values, allow_pickle=False)
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        self.mappings.append(array)
        return array

    def close(self):
        for array in self.mappings:
            array._mmap.close()
        self.mappings.clear()


def smooth(low, high, x):
    t = np.clip((x - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)


def aslant(facing, seen):
    """1 where a surface turns away, 0 where it is seen as straight as this part ever is."""
    return 1 - smooth(.7, .95, facing / np.percentile(facing[seen], 95)) if seen.any() else np.zeros(len(facing))


def ball(count):
    i = np.arange(count) + .5
    z, a = 1 - 2 * i / count, np.pi * (1 + 5 ** .5) * i
    return np.stack([np.sqrt(1 - z * z) * np.cos(a), np.sqrt(1 - z * z) * np.sin(a), z], 1)


def reach(tri, points, normals, ways, size=420, lift=.6):
    """Whether each point is open towards each way: (points, ways) as true or false, from flat depth pictures."""
    corners = tri.reshape(-1, 3)
    middle = (corners.min(0) + corners.max(0)) / 2
    far = np.linalg.norm(corners - middle, axis=1).max() * 1.02
    index, out = np.arange(len(corners)).reshape(-1, 3), np.zeros((len(points), len(ways)), bool)
    start = points + normals * lift - middle
    for k, way in enumerate(ways):
        f = unwrap.axes_of(None, way)
        a = (corners - middle) @ f
        px, deep = (a[:, :2] / far * .5 + .5) * size, -a[:, 2]
        face = raster.nearest_faces(px, index, deep, (size, size))
        y, x = np.nonzero(face >= 0)
        t = index[face[y, x]]
        p, u, v = px[t[:, 0]], px[t[:, 1]] - px[t[:, 0]], px[t[:, 2]] - px[t[:, 0]]
        d, det = np.stack([x, y], 1) + .5 - p, u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
        s, r = (d[:, 0] * v[:, 1] - d[:, 1] * v[:, 0]) / det, (u[:, 0] * d[:, 1] - u[:, 1] * d[:, 0]) / det
        near = np.full((size, size), np.inf)
        near[y, x] = deep[t[:, 0]] * (1 - s - r) + deep[t[:, 1]] * s + deep[t[:, 2]] * r
        e = start @ f
        at = np.clip(np.floor((e[:, :2] / far * .5 + .5) * size - .5).astype(int), 0, size - 2)
        deep = -e[:, 2] - 2 * far / size
        hidden = sum((near[at[:, 1] + j, at[:, 0] + i] < deep).astype(int) for i in (0, 1) for j in (0, 1))
        out[:, k] = hidden < 2
    return out


def away_from_seen(points, seen, width, threads):
    # Beyond nine widths the remaining Gaussian is below half a float64 ulp at 1.
    limit = 9 * abs(width) if width else np.inf
    source = points[seen]
    # Regular partitions can shorten traversal without approximating nearest distances.
    dense = len(source) >= 16384
    tree = cKDTree(source, leafsize=64 if dense else 16, compact_nodes=not dense)
    far = tree.query(points, distance_upper_bound=limit, workers=threads)[0]
    return 1 - np.exp(-.5 * (far / width) ** 2)


def setting(rows, name, key, default=None):
    """The first pattern that fits the part and knows the key counts."""
    return next((row[key] for pattern, row in rows.items() if fnmatch.fnmatch(name, pattern) and key in row), default)


def checked(look):
    unknown = set(look) - {"parts", "marks", "lamp", "lamps", "unseen", "note"}
    keys = {"like", "rough", "metal", "shine", "grain", "turned", "piece_mm", "directed", "swatch", "pattern", "note"}
    unknown |= {k for row in look.get("parts", {}).values() for k in set(row) - keys}
    if unknown:
        raise ValueError(f"LOOK.json knows no {', '.join(sorted(unknown))}")
    if wrong := [str(row["directed"]) for row in look.get("parts", {}).values() if row.get("directed") not in (None, *KINDS)]:
        raise ValueError(f"`directed` is {', '.join(KINDS)}, not {', '.join(wrong)}")
    for part, row in look.get("parts", {}).items():
        for field in ("rough", "metal", "shine"):
            if field in row and (type(row[field]) not in (int, float) or not 0 <= row[field] <= 1):
                raise ValueError(f"{part}: {field} needs a number from 0 to 1")
    for m in look.get("marks", ()):
        if m.get("kind") not in MARKS or ("at" in m) == ("outline" in m):
            raise ValueError(f"a mark needs a kind ({', '.join(MARKS)}) and either `at` or `outline`")
    for u in look.get("unseen", ()):
        if u.get("kind") not in UNSEEN or len(u.get("facing", ())) != 3:
            raise ValueError(f"an unseen surface needs `facing` and a kind ({', '.join(UNSEEN)})")
    return look


class Part:
    """One named part: its corners, its own layout and its texels."""

    def __init__(self, name, tri, normal, look, per_mm):
        self.name, self.tri, self.normal, self.look = name, tri, normal, look
        self.get = lambda key, default=None: setting(look, name, key, default)
        points = tri.reshape(-1, 3)
        area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        rng = np.random.default_rng(5)
        pick, w = rng.choice(len(tri), 6000, p=area / area.sum()), rng.dirichlet((1, 1, 1), 6000)
        self.sample = (tri[pick] * w[..., None]).sum(1)
        self.round = self.get("turned") or self.turned()
        self.frame = unwrap.axes_of(self.sample, self.round["axis"] if self.round else None)
        per_mm = min(per_mm, (MOST / area.sum() * 2) ** .5)
        uv, self.size, self.per_mm = unwrap.flat(tri, self.frame, per_mm)
        self.uv = uv / np.array(self.size)
        face, bary, _ = raster.fill(uv, self.size)
        self.y, self.x = np.nonzero(face >= 0)
        self.f, b = face[self.y, self.x], bary[self.y, self.x][..., None]
        self.p, self.n = (tri[self.f] * b).sum(1), unit((normal[self.f] * b).sum(1))
        self.low, self.high = points.min(0), points.max(0)
        box = np.sort(np.ptp(self.sample @ self.frame, axis=0))
        # A plate is as large as its faces, not as its edge is thick.
        self.piece = float(self.get("piece_mm") or np.clip(.45 * (box[1] if box[0] < .12 * box[1] else box[0]), 6, 45))
        self.face = float(self.get("piece_mm") or np.clip(.45 * (box[1] if box[0] < .35 * box[1] else box[0]), 6, 45))       # what a board shows
        way = self.get("grain")
        self.grain = unit(np.asarray(way, float)) if way is not None else self.frame[:, 2]
        self.second = self.frame[:, 0] if abs(self.frame[:, 0] @ self.grain) < .7 else self.frame[:, 2]
        self.long = float(np.ptp(self.sample @ self.frame[:, 2]))

    def turned(self):
        """The axis of a part that looks the same from all sides round it, else nothing."""
        tree, size = cKDTree(self.sample), np.ptp(self.sample, axis=0).max()
        gap = np.percentile(tree.query(self.sample[:800], k=2)[0][:, 1], 95)
        middle = (self.sample.min(0) + self.sample.max(0)) / 2
        base = unwrap.axes_of(self.sample)
        for axis in base.T[::-1]:
            f = unwrap.axes_of(None, axis)
            turns = np.linspace(0, np.pi, 6, endpoint=False)
            wide = np.ptp(self.sample @ (f[:, :1] * np.cos(turns) + f[:, 1:2] * np.sin(turns)), axis=0)
            if wide.min() < .92 * wide.max():       # an oval bar is not turned, however long and thin it is
                continue
            for at in (middle, self.sample.mean(0)):
                q, worst = (self.sample[:800] - at) @ f, 0.
                for turn in (.7, 1.9, 3.6, 5.1):
                    c, s = np.cos(turn), np.sin(turn)
                    moved = np.column_stack((c * q[:, 0] - s * q[:, 1], s * q[:, 0] + c * q[:, 1], q[:, 2])) @ f.T + at
                    worst = max(worst, np.percentile(tree.query(moved)[0], 90))
                if worst < 1.6 * gap + .004 * size:
                    return {"at": at.tolist(), "axis": np.asarray(axis).tolist(), "found": True}
        return None

    def along_itself(self):
        """A turned part whose direction is its own axis keeps the tone of each height."""
        return bool(self.round) and abs(self.frame[:, 2] @ self.grain) > .9

    def place(self, points):
        """Where on the part a point lies, for carrying a tone: along and round about count little against along the axis."""
        at = np.asarray(self.round["at"], float) if self.round else (self.low + self.high) / 2
        q = (points - at) @ self.frame
        if self.round:
            r = np.hypot(q[:, 0], q[:, 1])
            return np.column_stack((q[:, 2], r, .22 * q[:, :2]))
        return np.column_stack((q[:, 2], .35 * q[:, :2]))


class Eye:
    """One picture of the object: its camera, what it sees of each part, and the light that fell on it there."""

    def __init__(self, work, view, folder, name, *, store=None, ratio=1., prepared=None):
        self.work, self.name = work, name
        self.store, self.ratio = store, ratio
        self.original = (folder / view["image"]).resolve()
        with Image.open(self.original) as image:
            self.cam = Sight.read(view, image.size)
            self.original_size = image.size
            picture = eight_bit(image).convert("RGBA")
            if prepared is not None:
                size = tuple(max(1, round(d * ratio)) for d in self.original_size)
                picture = picture.resize(size, Image.Resampling.LANCZOS)
                picture.save(prepared)
                self.cam.size = size
                self.cam.scale *= ratio
                self.cam.pixel *= ratio
            self.rgba = self.keep(np.asarray(picture))
        self.view = {**{k: v for k, v in view.items() if k not in ("crop", "resize", "centre")},
                     **self.cam.told(), "name": name, "image": str(prepared.resolve() if prepared is not None else self.original)}
        self.picture = self.keep(to_linear(self.rgba[..., :3] / 255.).astype(float))

    def keep(self, values):
        return self.store.keep(values) if self.store is not None else values

    def see(self):
        """What the camera sees at twice the picture's size, and which picture belongs to the object."""
        w, h = self.view["size"]
        px, deep = self.cam.project(self.work.tri.reshape(-1, 3))
        face, bary, _, near = raster.fill(px.reshape(-1, 3, 2) * 2, (2 * w, 2 * h), deep.reshape(-1, 3))
        own = np.where(face >= 0, self.work.owner[np.maximum(face, 0)], -1)
        bare = own[::2, ::2] < 0
        border_width = .02 * max(w, h)
        clear = ndimage.distance_transform_edt(bare) > border_width
        close = ndimage.distance_transform_edt(~bare) / border_width
        cover, self.ground = cover_of(self.rgba, clear, close)
        self.mask = self.keep(cover >= .5)
        inner = ndimage.binary_erosion(self.mask)
        # Beside a border that lies elsewhere in the picture stands another part's colour, or its shadow: nothing is taken there.
        still, far, front = fit_check.drawn(self.cam, self.work.tri, self.work.owner, (w, h))
        self.misfits, self.strip, told = fit_check.compared(self.cam, still, far, front, self.rgba[..., :3] / 255., cover, self.work.tri, [p.name for p in self.work.parts])
        self.borders = {k: told[k] for k in ("fit", "off", "no_edge")}
        del still, far, front, cover, clear, close
        inner &= ~self.strip
        if self.ground is not None:         # the ground seen through a narrow gap that the model has not, or not just there
            off = np.abs(self.rgba[..., :3].astype(float) - self.ground)
            line = (off.max(-1) < 60) & (ndimage.median_filter(off.max(-1), 11) > 100)
            edge = np.ones((h, w), bool)
            edge[tuple(np.clip(told["at"][:, ::-1].astype(int), 0, (h - 1, w - 1)).T)] = False
            label, _ = ndimage.label(line)
            by_edge = ndimage.mean(ndimage.distance_transform_edt(edge) < .01 * max(w, h), label, np.arange(label.max() + 1)) > .5
            self.strip |= ndimage.binary_dilation(by_edge[label] & line, iterations=2)
            inner &= ~self.strip
        self.strip = self.keep(self.strip)
        depth = np.zeros(own.shape)
        boxes = ndimage.find_objects(own + 1, max_label=len(self.work.parts))
        for i, box in enumerate(boxes):
            if box:
                y, x = (slice(max(0, s.start - 1), s.stop + 1) for s in box)
                depth[y, x] = np.where(own[y, x] == i, ndimage.distance_transform_edt(own[y, x] == i), depth[y, x])
        depth = np.minimum(depth, ndimage.distance_transform_edt(np.kron(inner, np.ones((2, 2), bool)))) / 2
        self.face, self.bary, self.near, self.own, self.depth = map(self.keep, (face, bary, near, own, depth))
        shown = own[::2, ::2] >= 0
        # Going to the texture and back costs a third of the finest detail (measured on three objects): it is given back here.
        blur = lambda v: ndimage.gaussian_filter(v, 1)
        soft = np.stack([blur(self.picture[..., c] * self.mask) for c in range(3)], -1) / np.maximum(blur(self.mask.astype(float)), .05)[..., None]
        self.crisp = self.keep(np.clip(.4 * (self.picture - soft), -.3 * self.picture, .3 * self.picture) * self.mask[..., None])
        self.fit = float((shown & self.mask).sum() / max((shown | self.mask).sum(), 1))

    @functools.cached_property
    def glare(self):
        """Lamps mirrored by metal: how much brighter than its part the picture is around each burnt-out core (h, w, 3, logarithm), and the core,
        where no detail is left. Pale wear has no such core and stays colour."""
        light, burnt = np.zeros(self.picture.shape), np.zeros(self.mask.shape)
        own, value = self.own[::2, ::2], np.log(np.maximum(self.picture, DARKEST))
        fine = max(1.5, .004 * max(self.view["size"]))
        for i, p in enumerate(self.work.parts):
            inside = (own == i) & self.mask
            core = inside & (self.picture.min(2) > .62)
            if float(p.get("metal", 0)) <= .5 or core.sum() < 6 or core.mean() > .5 * inside.mean():
                continue
            weight = np.maximum(ndimage.gaussian_filter(inside.astype(float), fine), 1e-3)
            soft = np.stack([ndimage.gaussian_filter(value[..., c] * inside, fine) / weight for c in range(3)], -1)
            over = soft - np.median(value[inside & ~core], 0)
            pieces, _ = ndimage.label(inside & (over @ LUMA > .08))
            lit = np.isin(pieces, np.setdiff1d(np.unique(pieces[core]), 0))
            soft_edge = np.clip(1.6 * ndimage.gaussian_filter(lit.astype(float), 2 * fine), 0, 1)
            light += over.clip(0) * (np.maximum(soft_edge, lit) * inside)[..., None]
            burnt += np.clip(1.6 * ndimage.gaussian_filter(ndimage.binary_dilation(core, iterations=2).astype(float), fine), 0, 1) * inside
        return self.keep(light), self.keep(burnt)

    @functools.cached_property
    def clean(self):
        """The picture without the lamps that metal mirrors."""
        return self.keep(self.picture * np.exp(-self.glare[0]))

    def mirrored(self, x, y):
        """The way, in the camera's axes, from which light reaches the camera over the surface at a pixel."""
        f = self.face[int(2 * y), int(2 * x)]
        n = unit((self.work.normal[f] * self.bary[int(2 * y), int(2 * x)][:, None]).sum(0))
        _, ray = self.cam.rays(np.array([x, y], float))
        return self.axes() @ (ray - 2 * (ray @ n) * n)

    def shine(self):
        """The lamp as metal shows it: its way from the burnt-out cores, and how strong it must be to burn them out."""
        y, x = np.nonzero(self.glare[1] > .9)
        keep = self.face[2 * y, 2 * x] >= 0
        y, x = y[keep], x[keep]
        if len(y) < 30:
            return None
        some = np.linspace(0, len(y) - 1, min(len(y), 300)).astype(int)
        ways = np.array([self.mirrored(x[i], y[i]) for i in some])
        i = np.bincount(self.own[2 * y, 2 * x]).argmax()
        p, own = self.work.parts[i], (self.own[::2, ::2] == i) & self.mask
        usual = float(np.median(self.picture[own] @ LUMA))
        # The peak of a rough mirror (GGX) is colour / (4 pi rough^4) times the lamp's power, seen nearly straight.
        return {"way": unit(np.median(ways, 0)), "power": float(np.clip((1 - usual) * 4 * np.pi * float(p.get("rough", .7)) ** 4 / max(usual, .05), 0, 6))}

    def marked(self, kinds):
        """Pixels under marks of these kinds."""
        image = Image.new("L", tuple(self.view["size"]), 0)
        draw = ImageDraw.Draw(image)
        for m in self.work.look.get("marks", ()):
            if m["kind"] in kinds and m.get("view", self.work.eyes[0].name) == self.name:
                if "at" in m:
                    x, y, r = (v * self.ratio for v in m["at"])
                    draw.ellipse([x - r, y - r, x + r, y + r], fill=255)
                else:
                    draw.polygon([tuple(v * self.ratio for v in p) for p in m["outline"]], fill=255)
        return np.asarray(image) > 0

    def axes(self):
        return np.stack([self.cam.right, self.cam.up, self.cam.back])

    def fit_lamp(self):
        """Direction and strength of one lamp beside an even sky, from how the same material changes with its direction."""
        shine = self.shine() if len(self.work.eyes) > 1 else None
        given, cam = (self.work.look.get("lamp") if self is self.work.eyes[0] else (self.work.look.get("lamps") or {}).get(self.name)) or {}, self.cam
        texels = [self.look_at(p) for p in self.work.parts]
        rows = []
        rng = np.random.default_rng(1)
        for k, (p, t) in enumerate(zip(self.work.parts, texels)):
            use = np.flatnonzero((t["depth"] > 2) & (t["facing"] > .3) & t["seen"])
            if len(use) > 40:
                use = rng.choice(use, min(len(use), 30000 // len(self.work.parts) + 400), replace=False)
                rows.append(np.column_stack((np.full(len(use), k), p.sky[use], p.n[use] @ self.axes().T, np.log(np.maximum(t["colour"][use] @ LUMA, 1e-4)), p.p[use], p.n[use])))
        rows = np.concatenate(rows)
        group = [self.work.parts[int(k)].get("like") or self.work.parts[int(k)].name for k in rows[:, 0]]
        group = np.unique(group, return_inverse=True)[1]
        sky, turn, y = rows[:, 1], rows[:, 2:5], rows[:, 5]
        lift = .002 * np.ptp(self.work.tri.reshape(-1, 3), axis=0).max()

        def error(v, way, shade):
            way = way if way is not None else v[1:4] / np.linalg.norm(v[1:4])
            light = np.log(np.maximum(sky, .02) + np.exp(v[0]) * np.clip(turn @ way, 0, None) * shade + .02)
            left = y - light
            order = np.argsort(left)
            order = order[np.argsort(group[order], kind="stable")]
            count = np.bincount(group)
            middle = left[order][np.cumsum(count) - count + count // 2]
            return left - middle[group]

        def tried(way, shade, first):
            start = [first] if way is not None else [first[0], *first[1]]
            f = least_squares(lambda v: np.concatenate([error(v, way, shade), [.6 * v[0]] if way is not None else [.6 * v[0], 30 * (np.linalg.norm(v[1:4]) - 1)]]),
                              start, loss="soft_l1", f_scale=.15, max_nfev=40)
            return f
        flat = float(np.mean(np.minimum(np.abs(error([-20.], np.array([0, 0, 1.]), 1.)), .5) ** 2) ** .5)
        way, how = None, "fitted"
        if "towards" in given:
            way, how = unit(np.asarray(given["towards"], float)), "given"
        elif given.get("glints"):
            found = []
            for x, y_ in given["glints"]:
                x, y_ = x * self.ratio, y_ * self.ratio
                if self.face[int(2 * y_), int(2 * x)] < 0:
                    raise ValueError(f"the glint at {x}, {y_} misses the model")
                found.append(self.mirrored(x, y_))
            way, how = unit(np.mean(found, 0)), "from glints"
        elif shine:
            way, how = shine["way"], "from its shine on metal"
        else:
            starts = [np.array(v, float) / np.linalg.norm(v) for v in ((.4, .7, .6), (-.4, .7, .6), (0, .9, .2), (.8, .3, .4), (-.8, .3, .4), (0, .2, 1))]
            best = min((tried(None, 1., (0., s)) for s in starts), key=lambda f: f.cost)
            way = unit(best.x[1:4])
        shade, best = 1., None
        for _ in range(1 if how != "fitted" else 2):
            shade = reach(self.work.tri, rows[:, 6:9], rows[:, 9:12], (way @ self.axes())[None], 900, lift)[:, 0].astype(float)
            if how == "fitted":
                best = tried(None, shade, (0., way))
                way = unit(best.x[1:4])
            else:
                best = tried(way, shade, 0.)
        share = float(given["share"]) if "share" in given else float(np.exp(best.x[0]))
        left = float(np.mean(np.minimum(np.abs(error([np.log(max(share, 1e-6))], way, shade)), .5) ** 2) ** .5)
        if len(self.work.eyes) > 1 and how == "fitted" and left > .95 * flat:        # it explains nothing here: an even sky, or colours would be bent by a guess
            share, how = 0., "none found"
        self.lamp = {"towards": [round(float(v), 3) for v in way], "share": round(share, 2), "how": how, "left_over": round(left, 3), "without_lamp": round(flat, 3),
                     "sure": how not in ("fitted", "none found") or left < .8 * flat}
        # The lamp has some width: five ways side by side.
        f = unwrap.axes_of(None, way @ self.axes())
        ways = np.stack([unit(f[:, 2] + .08 * (a * f[:, 0] + b * f[:, 1])) for a, b in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))])
        strength = 1 / (1 + share / 3)
        power = max(strength * share * np.pi, shine["power"] if shine else 0)      # the shine came off the colour: the lamp has to give it back
        self.recipe = {**photograph.LIGHT, "sun": {"direction_camera": unit(way).tolist(), "strength_watts_per_square_metre": power, "angular_diameter_radians": .2},
                       "environment": {"type": "constant", "linear_rgb": [1., 1., 1.], "strength": strength}}
        shades = reach(self.work.tri, *(np.concatenate([getattr(p, k) for p in self.work.parts]) for k in "pn"), ways, 900, lift).mean(1)
        self.light, start = [], 0
        for p in self.work.parts:
            shade, start = shades[start:start + len(p.p)], start + len(p.p)
            self.light.append(strength * (p.sky + share * np.clip(p.n @ (way @ self.axes()), 0, None) * shade))

    def look_at(self, p, haze=None):
        """The picture's colour at each texel of a part and how well it is seen there."""
        w, h = self.view["size"]
        px, deep = self.cam.project(p.p)
        x, y = (np.clip((2 * px[:, k]).astype(int), 0, 2 * s - 1) for k, s in ((0, w), (1, h)))
        towards = unit(self.cam.at + self.cam.back * self.cam.distance - p.p) if self.cam.distance else self.cam.back
        facing = (p.n * towards).sum(1)
        slack = (2.5 + 1.2 / np.maximum(facing, .1)) / self.cam.scale * (1 / self.cam.distance if self.cam.distance else 1)
        seen = (self.own[y, x] == self.work.parts.index(p)) & (deep <= self.near[y, x] + slack) & (facing > .02)
        metal = float(p.get("metal", 0))
        unlit = metal > .5 and len(self.work.eyes) > 1
        colour = raster.sample((self.clean if unlit else self.picture) + self.crisp, px[:, 0], px[:, 1])
        if haze is not None and unlit:          # its shine is off already: the render tells how bright the part is, and no pattern
            straight = seen & (aslant(facing, seen) < .5)
            if straight.any():
                colour = np.maximum(colour - np.median(raster.sample(haze, px[straight, 0], px[straight, 1]), 0), .35 * colour)
        elif haze is not None:
            less = raster.sample(np.maximum(self.picture - haze, .35 * self.picture) + self.crisp, px[:, 0], px[:, 1])
            # What a metal mirrors at a slant is measured by itself (`slanting`): the comparison with the render would take it off twice.
            colour += (less - colour) * (1 - metal * aslant(facing, seen))[:, None]
        return {"colour": colour, "facing": facing, "seen": seen, "depth": self.depth[y, x] * seen, "px": px}

    def bare(self, p, t):
        """Logarithm of the colour without light. A mirror-like metal shows the room and not the lamp's fall."""
        polish, lit = self.work.polish(p), self.light[self.work.parts.index(p)]
        usual = np.median(lit[t["seen"]]) if t["seen"].any() else np.median(lit)
        light = np.maximum(lit, .4 * usual)
        return np.log(np.clip(t["colour"] / np.maximum(light ** (1 - polish) * usual ** polish, 1e-3)[:, None], DARKEST, 1.))

    def spots(self):
        """Strong single spots of the picture, found part by part in its fine detail."""
        own, found = self.own[::2, ::2], np.zeros(self.mask.shape, bool)
        light, tint = np.log(np.maximum(self.picture @ LUMA, DARKEST)), np.log(np.maximum(self.picture, DARKEST)) @ (-1, 0, 1)
        for i, p in enumerate(self.work.parts):
            inside = (own == i) & self.mask & (self.depth[::2, ::2] > 2)
            if inside.sum() < 400:
                continue
            blur = lambda v, s: ndimage.gaussian_filter(np.where(inside, v, 0), s) / np.maximum(ndimage.gaussian_filter(inside.astype(float), s), 1e-3)
            strong = 0
            for value in (light, tint):                 # brighter, darker or of another hue than what lies about it
                gap = blur(value, 1.2) - blur(value, max(4., .35 * p.piece * self.cam.scale))
                middle = np.median(gap[inside])
                strong = np.maximum(strong, np.abs(gap - middle) / (1.48 * np.median(np.abs(gap[inside] - middle)) + 1e-6))
            limit = max(3.2, np.percentile(strong[inside], 88))
            core = ndimage.binary_opening((strong > limit) & inside, iterations=1) | (strong > 1.4 * limit) & inside
            found |= ndimage.binary_dilation(core, iterations=max(2, round(1.2 * self.cam.scale))) & (own == i)
        return found


class Work:
    leave = None            # for a trial, a function of a part: which of its points count as unseen

    def __init__(self, model, views, look, threads=3, *, store=None, photo_out=None):
        self.path, self.look, self.threads = Path(model).resolve(), checked(look), threads
        folder = Path(views).resolve().parent
        rows = [v for v in json.loads(Path(views).read_text())["views"] if v.get("reference", True)]
        names = [v.get("name") or Path(v["image"]).stem for v in rows]
        if not rows or len(set(names)) < len(names):
            raise ValueError("VIEWS.json needs at least one picture, and each a name of its own")
        if lost := ({str(m["view"]) for m in look.get("marks", ()) if "view" in m} | set(look.get("lamps", ()))) - set(names):
            raise ValueError(f"no picture is named {', '.join(sorted(lost))}. There are: {', '.join(names)}")
        surface = Surface(self.path)
        if surface.model.doc.get("animations"):
            raise ValueError("the model moves: give a resting copy")
        names = [p.name for p in surface.parts]
        self.tri, self.normal = surface.position.astype(float), surface.normal.astype(float)
        order = list(dict.fromkeys(names))
        self.owner = np.array([order.index(n) for n in names])[surface.owner]
        solid = np.linalg.norm(np.cross(self.tri[:, 1] - self.tri[:, 0], self.tri[:, 2] - self.tri[:, 0]), axis=1) > 1e-7
        self.tri, self.normal, self.owner = self.tri[solid], self.normal[solid], self.owner[solid]
        del surface
        self.photo_plan = PhotoPlan(1., False, 0)
        prepared = None
        if store is not None:
            dimensions, scales = [], []
            for row in rows:
                with Image.open(folder / row["image"]) as image:
                    dimensions.append(image.size)
                    scales.append(Sight.read(row, image.size).scale)
            host = inventory(photo_out)
            cross = np.cross(self.tri[:, 1] - self.tri[:, 0], self.tri[:, 2] - self.tri[:, 0])
            area = np.bincount(self.owner, np.linalg.norm(cross, axis=1) / 2)
            del cross
            texels = area * (max(scales) * 1.6) ** 2

            def surface_mib(ratio):
                count = np.minimum(2 * MOST, texels * ratio ** 2).sum()
                return count * (768 + 128 * len(rows)) / MIB

            self.photo_plan = photo_budget(dimensions, host["ram_available_mib"], host["disk_free_mib"], surface_mib=surface_mib)
            if self.photo_plan.ratio < 1.:
                prepared = Path(tempfile.mkdtemp(prefix="photos-", dir=photo_out))
        self.eyes = [Eye(self, v, folder, n, store=store if self.photo_plan.mapped else None,
                         ratio=self.photo_plan.ratio, prepared=prepared / f"view-{i + 1:02}.png" if prepared else None)
                     for i, (v, n) in enumerate(zip(rows, names))]
        for eye in self.eyes:
            middle = eye.cam.project(self.tri.reshape(-1, 3))[0]
            inside = ((middle > 0) & (middle < eye.view["size"])).all(1).mean()
            if inside < .5:
                raise ValueError(f"most of the model lies outside the picture {eye.name}: check the camera")
        scale = max(eye.cam.scale for eye in self.eyes) * 1.6
        inputs = [(n, self.tri[self.owner == i], self.normal[self.owner == i], look.get("parts", {}), scale)
                  for i, n in enumerate(order)]
        if threads == 1:
            self.parts = list(map(Part_, inputs))
        else:
            with ProcessPoolExecutor(threads) as pool:
                self.parts = list(pool.map(Part_, inputs))
        for p in self.parts:
            p.get = lambda key, default=None, name=p.name: setting(look.get("parts", {}), name, key, default)
        for eye in self.eyes:
            eye.see()

    # The first picture leads: its light goes with the model.
    cam, view, lamp, recipe, mask, fit = (property(lambda self, key=key: getattr(self.eyes[0], key)) for key in ("cam", "view", "lamp", "recipe", "mask", "fit"))

    def fit_lamp(self):
        for eye in self.eyes:
            eye.fit_lamp()

    def spots(self):
        return [eye.spots() for eye in self.eyes]

    def look_at(self, p, haze=None):
        return self.eyes[0].look_at(p, haze)

    def bare(self, p, t):
        return self.eyes[0].bare(p, t)


    # ---------- light
    def open_sky(self):
        """How open every part is to the sky (coarse nodes) and the light model of all texels."""
        ways = ball(96)
        for i, p in enumerate(self.parts):
            step = max(1.2, p.piece / 10)
            p.node, p.count = patches.nodes(p.p, p.n, step)
            p.np, _ = patches.mean_at(p.node, p.count, p.p)
            p.nn = unit(patches.mean_at(p.node, p.count, p.n)[0])
        points, normals = (np.concatenate([getattr(p, k) for p in self.parts]) for k in ("np", "nn"))
        lift = .0015 * np.ptp(self.tri.reshape(-1, 3), axis=0).max()
        open_ = reach(self.tri, points, normals, ways, lift=lift)
        c = np.clip(normals @ ways.T, 0, None)
        sky, start = (c * open_).sum(1) / np.maximum(c.sum(1), 1e-9), 0
        for p in self.parts:
            p.node_sky = sky[start:start + p.count]
            start += p.count
            d, i = cKDTree(np.hstack([p.np, 3 * p.nn])).query(np.hstack([p.p, 3 * p.n]), k=min(6, p.count), workers=self.threads)
            d, i = d.reshape(len(p.p), -1), i.reshape(len(p.p), -1)
            w = 1 / (d + .3)
            p.sky = (p.node_sky[i] * w).sum(1) / w.sum(1)

    # ---------- colour
    @staticmethod
    def polish(p):
        return float(p.get("metal", 0)) * float(np.clip((.5 - float(p.get("rough", .7))) / .25, 0, 1))

    def rings(self, p, detail, known):
        """What is alike all round a turned part: lines at one height that nearly the whole seen side shows."""
        at = np.asarray(p.round["at"], float)
        q = (p.p - at) @ p.frame
        r, angle = np.hypot(q[:, 0], q[:, 1]), np.arctan2(q[:, 1], q[:, 0])
        step = 1.3 / p.per_mm
        key = np.unique(np.column_stack((np.floor(q[:, 2] / step), np.floor(r / step))).astype(int), axis=0, return_inverse=True)[1].reshape(-1)
        if known.sum() < 300:
            return np.zeros_like(detail)
        mean = np.arctan2(np.sin(angle[known]).mean(), np.cos(angle[known]).mean())
        off = (angle - mean + np.pi) % (2 * np.pi) - np.pi
        low, high = off[known].min(), off[known].max()
        sector = np.clip(((off - low) / max(high - low, 1e-6) * 9).astype(int), 0, 8)
        size, count = key.max() + 1, np.bincount(key)
        cell, held = patches.mean_at(key * 9 + sector, 9 * size, detail, known + 0.)
        cell, held = cell.reshape(size, 9, 3), held.reshape(size, 9) > 2
        line = (cell * held[..., None]).sum(1) / np.maximum(held.sum(1), 1)[:, None]
        # A ring is seldom quite level in the picture: every ninth of the seen side is asked for its strongest value close by.
        at_key = np.column_stack([np.bincount(key, v, size) / np.maximum(count, 1) for v in (q[:, 2], r)])
        light, level = cell @ LUMA, line @ LUMA
        strong, sure = np.zeros(size), np.zeros(size)
        near = cKDTree(at_key).query_ball_point(at_key, 2.6 * step)
        for row in np.flatnonzero(np.abs(level) > .01):
            shown = held[near[row]].any(0)
            if shown.sum() >= 6:
                deep = np.max(light[near[row]] * np.sign(level[row]), axis=0, where=held[near[row]], initial=-9.)[shown]
                strong[row], sure[row] = np.median(deep), np.percentile(deep, 25)
        usual = np.median(strong[strong > 0]) if (strong > 0).any() else 0
        most = np.array([np.abs(level[n]).max() for n in near])
        same = (strong > max(.06, 2.2 * usual)) & (sure > .5 * strong) & (most > .3 * strong)
        line = np.where(same[:, None], line * np.clip(strong / np.maximum(most, .01), 1, 3)[:, None], 0)
        return line[key]

    @staticmethod
    def steady(p, value, sure):
        """The tone a part has all round: its usual one, and at each height what nearly every seen side shows apart from that.
        Paint and dirt in rings stay; what lies on one side only, light or a stain, does not."""
        good = sure > .3
        usual = np.median(value[good], 0)
        at = np.asarray(p.round["at"], float) if p.round else (p.low + p.high) / 2
        q = (p.p - at) @ p.frame
        step = max(.12 * p.piece, 1.3 / p.per_mm)
        r = np.hypot(q[:, 0], q[:, 1]) if p.round else np.zeros(len(q))
        rows, key = np.unique(np.column_stack((np.floor(q[:, 2] / step), np.floor(r / step))).astype(int), axis=0, return_inverse=True)
        key, angle = key.reshape(-1), np.arctan2(q[:, 1], q[:, 0])
        middle = np.arctan2(np.sin(angle[good]).mean(), np.cos(angle[good]).mean())
        off = (angle - middle + np.pi) % (2 * np.pi) - np.pi
        low, high = np.percentile(off[good], (2, 98))
        sector = np.clip(((off - low) / max(high - low, 1e-6) * 9).astype(int), 0, 8)
        cell, held = patches.mean_at(key * 9 + sector, 9 * len(rows), value - usual, sure * good)
        cell, held = cell.reshape(-1, 9, 3), held.reshape(-1, 9) > 2
        some = (held.sum(1) >= 6) & (high - low > np.radians(110))      # one face alone does not speak for the others
        out = np.zeros((len(rows), 3))
        if some.any():
            shown = np.where(held[..., None], cell, np.nan)[some]
            below, above = np.nanpercentile(shown, (20, 80), axis=1)
            out[some] = np.where(below > 0, below, np.where(above < 0, above, 0))
            near = cKDTree(rows * step)
            d, i = near.query(rows * step, k=min(9, len(rows)))
            w = np.exp(-.5 * (d.reshape(len(rows), -1) / (.22 * p.piece)) ** 2)
            i = i.reshape(len(rows), -1)
            out = (out[i] * w[..., None]).sum(1) / w.sum(1)[:, None]
        return usual + out[key]

    def net(self, p):
        """Coarse points over a part for its tone: (how far a tone reaches, which point each texel belongs to, how many, where they lie,
        a function that spreads values of the points over the texels)."""
        if not hasattr(p, "known_net"):
            width, place = .22 * p.piece, p.place(p.p)
            step = max(.8, width / 4)
            node, count = patches.nodes(place[:, :3], p.n, step)
            where, _ = patches.mean_at(node, count, place)
            d, i = cKDTree(where).query(place, k=min(8, count), workers=self.threads)
            d, i = d.reshape(len(place), -1), i.reshape(len(place), -1)
            w = np.exp(-.5 * (d / step) ** 2) + 1e-9
            p.known_net = width, node, count, where, lambda level: (level[i] * w[..., None]).sum(1) / w.sum(1)[:, None]
        return p.known_net

    def taken_by(self, p, eye, haze, found):
        """What one picture tells of a part: colour without light, how far it can be trusted, and marks."""
        s, w = types.SimpleNamespace(), eye.shades
        t = s.t = eye.look_at(p, haze)
        s.left_out = np.zeros(len(p.p), bool)
        if self.leave:                      # for a trial: this much of the seen surface is treated as never seen
            s.left_out = self.leave(p) & t["seen"]
            t["seen"] = t["seen"] & ~s.left_out
        px = np.clip(t["px"].astype(int), 0, np.array(eye.view["size"]) - 1)
        s.spot, s.single, s.mirrored, s.bright = (m[px[:, 1], px[:, 0]] & t["seen"] for m in (w["named"] | found, w["named"], w["soft"] > .02, w["glint"]))
        edge = np.clip((t["depth"] - .8) / 1.2, 0, 1)
        # A slanting view beside the outline shows the sky's shine; a slanting face in the middle still tells its tone.
        # A metal mirrors its surroundings there already where other surfaces still show themselves.
        metal = float(p.get("metal", 0))
        s.trust = edge * np.maximum(smooth(.12 + .2 * metal, .45 + .2 * metal, t["facing"]), .5 * (1 - self.polish(p)) * np.clip((t["depth"] - 3) / 5, 0, 1)) * t["seen"] * ~s.bright
        s.sharp = smooth(*STEEP, t["facing"]) * edge * t["seen"] * ~s.bright
        s.value = self.not_paler(eye.bare(p, t), eye.light[self.parts.index(p)], t["seen"] & (s.trust > .5) & ~s.spot)
        if metal > .5 and len(self.eyes) > 1:
            s.sharp = s.sharp * (1 - raster.sample(eye.glare[1][..., None], t["px"][:, 0], t["px"][:, 1])[:, 0])
        if metal:
            s.value = s.value - metal * self.slanting(t, s.value, t["seen"] & ~s.spot & ~s.bright & (t["depth"] > 1.5))
        s.soft, s.fine = (raster.sample(v, t["px"][:, 0], t["px"][:, 1]) if s.mirrored.any() else np.zeros((len(p.p), 1)) for v in (w["soft"][..., None], w["fine"]))
        return s

    @staticmethod
    def not_paler(value, lit, use):
        """Where the model's shadow lies a little beside the picture's, taking it off leaves a pale seam: nothing in the shade comes out
        paler than the pale places of the same part in the light."""
        if use.sum() < 400:
            return value
        share = lit / max(float(np.median(lit[use])), 1e-6)
        clear = use & (share > .8)
        if clear.sum() < .2 * use.sum():
            return value
        tone = value @ LUMA
        over = np.clip(tone - np.percentile(tone[clear], 90), 0, None) * smooth(.9, .7, share)
        return value - over[:, None]

    @staticmethod
    def slanting(t, value, use):
        """What a metal mirrors the more, the more it turns away: its usual tone at each slant against that of its best seen places. Left in,
        the last strip before the unseen side would stand as a streak."""
        facing = t["facing"]
        if use.sum() < 400:
            return 0.
        best = np.percentile(facing[use], 95)
        bins = np.arange(0, 1.05, .05)
        at = np.digitize(facing, bins)
        rows = [(np.median(facing[u]), np.median(value[u], 0), u.sum()) for b in range(len(bins) + 1) if (u := use & (at == b)).sum() > 60]
        f, level, count = np.array([r[0] for r in rows]), np.array([r[1] for r in rows]), np.array([r[2] for r in rows], float)
        top = f > .8 * best
        if len(f) < 4 or not top.any() or top.all():
            return 0.
        level = np.stack([ndimage.gaussian_filter1d(level[:, c], .7, mode="nearest") for c in range(3)], 1)
        level = level - (level[top] * count[top, None]).sum(0) / count[top].sum()
        shade = np.stack([np.interp(facing, f, level[:, c]) for c in range(3)], 1)
        return shade * (aslant(facing, use) * t["seen"])[:, None]

    def broad(self, p, value, sure, part):
        """What is left of the seen values when all that is finer than this part of the usual width is averaged away."""
        width, node, count, where, spread = self.net(p)
        calm, total = patches.mean_at(node, count, value, sure)
        return spread(patches.tone(where, calm, np.minimum(total / np.maximum(np.bincount(node, minlength=count), 1), 1), where, part * width))

    def balance(self, seen_as):
        """Pictures of one object differ in light and exposure. Broad shine and shade that metal mirrors is taken out of each, then all are
        brought to the first one that shows the material: where two see the same place by that, else by the usual tone of the material."""
        groups, offs = {}, {}
        for eye in self.eyes:
            eye.brought = np.zeros((len(self.parts) + 1, 3))        # the last row: no part
        for p, some in zip(self.parts, seen_as):
            groups.setdefault(p.get("like") or p.name, []).append((p, some))
            metal = float(p.get("metal", 0))
            for s in some:
                sure = s.trust * ~s.spot * ~s.mirrored
                if metal and (sure > .3).sum() > 200:
                    usual, shown = self.steady(p, s.value, sure), (s.trust + s.sharp > 0)[:, None]
                    s.value = s.value - metal * (self.broad(p, s.value, sure, 1) - usual) * shown
                    left = (self.broad(p, s.value, sure, .3) - usual) @ LUMA
                    # What still stands out is worn, stained or mirrored: it stays where it is and is not carried on.
                    # At a steep slant nothing tells which of the three it is: there it counts as not seen.
                    stands, steep = (np.abs(left) > .25) & (metal > .5) & shown[:, 0], s.t["facing"] < STEEP[1]
                    s.spot = s.spot | stands & ~steep
                    s.trust, s.sharp = (v * ~(stands & steep & ~s.spot) for v in (s.trust, s.sharp))
        for name, rows in groups.items():
            sure = [[(s.trust * ~s.spot * ~s.mirrored > .3) for s in some] for _, some in rows]
            count = np.sum([[u.sum() / p.per_mm ** 2 for u in us] for (p, _), us in zip(rows, sure)], 0)
            if (count > 0).sum() < 2:
                continue
            lead = int(np.flatnonzero(count > .1 * count.max())[0])
            level = lambda k, use: np.concatenate([some[k].value[u] for (_, some), u in zip(rows, use)])
            for k in range(len(self.eyes)):
                if k == lead or count[k] <= .02 * count.max():
                    continue
                both = [us[k] & us[lead] for us in sure]
                if sum(u.sum() for u in both) < 400 or float(rows[0][0].get("metal", 0)) > .5:       # a metal seen from two sides mirrors two things
                    offs[name, k, lead] = np.median(level(lead, [us[lead] for us in sure]), 0) - np.median(level(k, [us[k] for us in sure]), 0)
                else:
                    offs[name, k, lead] = np.median(level(lead, both) - level(k, both), 0)
        # Exposure belongs to the picture: a material that asks for much more than the others is itself another colour on that side.
        for k in range(1, len(self.eyes)):
            asked = [(v, (np.sum([(some[k].trust > .3).sum() / p.per_mm ** 2 for p, some in groups[n]]))) for (n, i, lead), v in offs.items() if i == k and lead == 0]
            if len(asked) > 1:
                order = np.argsort([v @ LUMA for v, _ in asked])
                size = np.cumsum([asked[i][1] for i in order])
                usual = asked[order[np.searchsorted(size, size[-1] / 2)]][0]
                offs.update({(n, i, lead): usual + np.clip(v - usual, -.35, .35) for (n, i, lead), v in offs.items() if i == k and lead == 0})
        for name, rows in groups.items():
            for k in range(1, len(self.eyes)):
                own = next((v for (n, i, _), v in offs.items() if n == name and i == k), None)
                if own is None and not any(n == name and lead == k for n, _, lead in offs):       # seen in this picture alone: the difference the others have
                    others = [v for (_, i, lead), v in offs.items() if i == k and lead == 0]
                    own = np.median(others, 0) if others else None
                if own is not None:
                    lead = next((i for n, j, i in offs if n == name and j == k), None)
                    for part, some in rows:
                        by = own
                        if lead is not None and float(part.get("metal", 0)) > .5:       # each metal part mirrors something else on that side
                            here, there = (some[i].value[some[i].trust * ~some[i].spot * ~some[i].mirrored > .3] for i in (k, lead))
                            if min(len(here), len(there)) >= 400:
                                by = own + np.clip(np.median(there, 0) - np.median(here, 0) - own, -.35, .35)
                        some[k].value, self.eyes[k].brought[self.parts.index(part)] = some[k].value + by, by
        self.offsets = {f"{name}/{self.eyes[k].name}": np.round(v, 2).tolist() for (name, k, _), v in offs.items()}

    def joined(self, some):
        """Several pictures of one part as one: the one that looks straighter and stands off its outline counts more, without a border between them."""
        if len(some) == 1:
            return some[0]
        weight = np.stack([(s.sharp + .02 * s.trust) * s.t["facing"].clip(0) * (.05 + smooth(0, 12, s.t["depth"])) for s in some]) ** 3
        total = weight.sum(0)
        best = np.where(total > 0, weight.argmax(0), np.argmax([s.trust + 1e-6 * s.t["seen"] for s in some], 0))
        share = np.where(total > 0, weight / np.maximum(total, 1e-300), np.arange(len(some))[:, None] == best)
        out, pick = types.SimpleNamespace(), lambda rows: np.take_along_axis(np.stack(rows), best[None], 0)[0]
        for key in ("value", "soft", "fine"):
            out.__dict__[key] = sum(w[:, None] * getattr(s, key) for w, s in zip(share, some))
        for key in ("spot", "single", "mirrored"):
            out.__dict__[key] = np.any([(w > .1) & getattr(s, key) for w, s in zip(share, some)], 0)
        out.bright, out.left_out = pick([s.bright for s in some]), np.any([s.left_out for s in some], 0)
        out.trust, out.sharp = (np.max([getattr(s, key) for s in some], 0) for key in ("trust", "sharp"))
        out.t = {"facing": pick([s.t["facing"] for s in some]), "seen": np.any([s.t["seen"] for s in some], 0), "depth": np.max([s.t["depth"] for s in some], 0),
                 "colour": sum(w[:, None] * s.t["colour"] for w, s in zip(share, some)), "from": best}
        return out

    def paint(self, haze=None, seed=17, last=True):
        """Tone, rings, detail and handover for every part, group by group. Only the last round continues the detail."""
        for eye in self.eyes:
            if eye.store is not None and hasattr(eye, "shades"):
                continue
            mirror, value = eye.marked(("mirror",)), np.log(np.maximum(eye.picture, DARKEST))
            eye.shades = {"named": eye.keep(eye.marked(("stain", "dent", "ornament", "label"))),
                          "glint": eye.keep(eye.marked(("glint",))),
                          "soft": eye.keep(np.clip(1.6 * ndimage.gaussian_filter(mirror.astype(float), 4), 0, 1)),
                          "fine": eye.keep(value - ndimage.gaussian_filter(value, (3, 3, 0)))}
        groups, seen_as = {}, [[self.taken_by(p, eye, haze[k] if haze else None, found) for k, (eye, found) in enumerate(zip(self.eyes, self.found))] for p in self.parts]
        if len(self.eyes) > 1:
            self.balance(seen_as)
        whole, most = [self.joined(some) for some in seen_as], {}
        shown = [(s.trust > .3).sum() / p.per_mm ** 2 for p, s in zip(self.parts, whole)]
        for p, much in zip(self.parts, shown):
            most[p.get("like")] = max(most.get(p.get("like"), 0), much)
        for p, s, much in zip(self.parts, whole, shown):
            p.lent, p.t, p.left_out, p.shown, metal = None, s.t, s.left_out, much, float(p.get("metal", 0))
            t, spot, single, mirrored, bright, trust, sharp, value = s.t, s.spot, s.single, s.mirrored, s.bright, s.trust, s.sharp, s.value
            width, node, count, where, spread = self.net(p)
            calm, total = patches.mean_at(node, count, value, trust * ~mirrored)
            seen_node = np.minimum(total / np.maximum(np.bincount(node, minlength=count), 1), 1)
            # A rim that peeps out behind something speaks for no part whose kind is shown well elsewhere.
            glimpse = p.get("like") and much < .02 * min(most[p.get("like")], len(p.p) / p.per_mm ** 2)
            if (seen_node > .02).sum() < 3 or glimpse:
                p.hidden = True
                continue
            p.hidden = False
            clean, total = patches.mean_at(node, count, value, trust * ~mirrored * ~spot)
            clean_node = np.minimum(total / np.maximum(np.bincount(node, minlength=count), 1), 1)
            own = patches.tone(where, calm, seen_node, where, width)
            carried = patches.tone(where, clean, clean_node if (clean_node > .02).sum() > 3 else seen_node, where, width)
            near = np.clip(patches.mean_at(node, count, trust[:, None])[0][:, 0] * 2.5, 0, 1)
            near = patches.tone(where, near[:, None], np.ones(count), where, .6 * width)[:, 0]
            level = own * near[:, None] + carried * (1 - near[:, None])
            p.tone = spread(level)
            sure = trust * ~spot * ~mirrored
            if (sure > .3).any():           # far from what is seen only what all sides share counts: a shine or a shadow of the seen side would run round as a band
                steady = self.steady(p, value, sure)
                width = p.piece * (1 - .75 * metal)
                p.away = away_from_seen(p.p, trust > .3, width, self.threads)
                p.tone = steady + (p.tone - steady) * (1 - p.away)[:, None]
            else:
                p.away = np.ones(len(p.p))
            if p.get("pattern") and (sure > .3).any():          # its ground is one colour: a tone that follows the blossoms would tint those laid elsewhere
                p.tone = np.tile(np.median(value[sure > .3], 0), (len(p.p), 1))
            detail = value - p.tone
            if mirrored.any():              # a reflection lends its fine lines only
                detail = detail * (1 - s.soft) + s.fine * s.soft
            p.sharp, p.spot, p.value, p.trust, p.single = sharp, spot | bright | mirrored, value, trust, single
            p.common = self.common(p, spot & ~bright & ~mirrored & ~single & (sharp > .6))
            p.ring = self.rings(p, detail, (sharp > .9) & ~single) if p.round and not p.get("pattern") else np.zeros_like(detail)
            on_ring = np.abs(p.ring).max(1) > .05
            if on_ring.any():               # rings run on by themselves; no piece may carry a stretch of one elsewhere
                p.spot |= cKDTree(p.p[on_ring]).query(p.p, distance_upper_bound=2 / self.cam.scale, workers=self.threads)[0] < np.inf
            p.detail = np.where((sharp > 0)[:, None], detail - p.ring, 0)
            # Width of the handover inside the seen surface, narrow on a mark: nothing continues it, so it should stay whole.
            # A metal's rim mirrors what stands beside it: a narrow handover there would leave a crease.
            hand = min(.16 * p.piece, 8 / self.cam.scale) * np.where(spot, .4, 1 + 1.6 * metal)
            open_, both = np.flatnonzero(sharp < .6), np.hstack([p.p, .5 * p.piece * p.n])      # the far side of a thin wall is far
            p.inward, p.hand, inside = np.where(sharp < .6, 0., 1e3), hand, np.flatnonzero(sharp >= .6)
            if len(open_) and len(inside):
                p.inward[inside] = cKDTree(both[open_]).query(both[inside], distance_upper_bound=1.5 * hand.max(), workers=self.threads)[0]
            groups.setdefault(p.get("like") or p.name, []).append(p)
        for p in self.parts:                # a hidden part gets the material of its kind, if it was told one that shows
            kin = groups.get(p.get("like")) if p.hidden else None
            if kin:
                kin = [o for o in kin if o.shown > .1 * max(k.shown for k in kin)]
                near = min(kin, key=lambda o: np.linalg.norm((o.low + o.high) - (p.low + p.high)))
                p.tone = np.tile(np.median(near.tone[near.sharp > .5] if (near.sharp > .5).any() else near.tone, 0), (len(p.p), 1))
                p.ring = p.detail = np.zeros_like(p.p)
                p.sharp = p.inward = p.trust = np.zeros(len(p.p))
                p.spot, p.hand, p.lent = np.zeros(len(p.p), bool), 1., near.name
                p.common = p.spot
                p.value, p.single, p.away = p.tone, p.spot, np.ones(len(p.p))
        for p in self.parts:
            if p.lent:
                groups[p.get("like")].append(p)
        jobs = []
        for p in self.parts:
            p.made, p.told, p.cut = np.zeros_like(p.p), {}, np.zeros(len(p.p), bool)
        for name, some in groups.items() if last else ():
            if some[0].get("directed"):
                continue
            rows, loud = [], []
            for p in some:
                known = (p.inward > p.hand) & (p.sharp > .6)
                raw = p.place(p.p)
                span = np.array([p.long, .5 * p.long if p.round else 1e9, 1e9, 1e9])
                place = raw / span[:raw.shape[1]]
                if raw.shape[1] < 4:
                    place = np.pad(place, ((0, 0), (0, 4 - raw.shape[1])))
                if not all(o.round for o in some):      # a radius says nothing beside parts that have none
                    place[:, 1:] = 0
                rows.append({"points": p.p, "normals": p.n, "grain": p.grain, "second": p.second, "detail": p.detail, "known": known,
                             "source": known & (~p.spot | p.common) & (p.sharp > .95), "place": place * 2.5})
                flat = lambda v: unwrapped(p, v)
                loud.append(np.sqrt(np.maximum(likeness.blurred(flat((p.detail ** 2).mean(1)), flat(rows[-1]["source"]).astype(float), .3 * p.piece * p.per_mm)[0][p.y, p.x], 0)))
            if any(r["source"].any() for r in rows):
                usual = np.median(np.concatenate([v[r["source"]] for v, r in zip(loud, rows)]))
                for v, r, p in zip(loud, rows, some):       # a mark that stands out would be found again and again
                    r["source"] = r["source"] & ((v < 2 * usual) | p.common.any())
            for k in range(len(some)):          # every part first of its own group, so groups of alike parts run side by side
                # Pieces fit the part that is filled: cut to its smallest neighbour's size they would be thousands, and drift.
                jobs.append((some, k, [rows[k]] + rows[:k] + rows[k + 1:], some[k].piece, 1 / some[k].per_mm, seed + len(jobs),
                             .9 if some[k].common.any() else .3))        # a piece with strong marks is known again at once
        with ProcessPoolExecutor(self.threads) as pool:
            for (some, k, *_), (detail, told) in zip(jobs, pool.map(one, [j[2:] for j in jobs])):
                some[k].made, some[k].told = detail, told
        for name, some in groups.items() if last else ():
            if some[0].get("directed"):
                self.lay(some, seed)
            else:
                self.even(some)
        for p in self.parts:
            if p.hidden and not p.lent:
                continue
            seen = np.clip(p.inward / p.hand, 0, 1) * (p.sharp > .6)
            p.share = (seen * seen * (3 - 2 * seen))[:, None] * np.clip(p.sharp / .9, 0, 1)[:, None]
            p.colour = p.tone + p.ring + p.detail * p.share + p.made * (1 - p.share)
        self.behind()

    def common(self, p, spot):
        """Spots that belong to the material: on a rough surface many lie all over what is seen, like rust or flaked paint. Left out as
        single marks, the unseen side would come out clean. What is much larger than the others stays single, and so does every spot of
        a polished metal, where most are reflections. A `pattern` is declared: all of it goes on."""
        none = np.zeros(len(p.p), bool)
        if p.get("pattern"):
            return spot
        if self.polish(p) > 0 or p.get("directed") or not spot.any():
            return none
        label, count = ndimage.label(unwrapped(p, spot))
        label = label[p.y, p.x]
        size = np.bincount(label, minlength=count + 1).astype(float)
        size[0] = 0
        big = size > (.02 * p.piece * p.per_mm) ** 2
        cell = np.unique(np.floor(p.p[p.sharp > .6] / (.6 * p.piece)).astype(int), axis=0)
        held = np.unique(np.floor(p.p[spot] / (.6 * p.piece)).astype(int), axis=0)
        if big.sum() < 12 or len(held) < .6 * len(cell):
            return none
        return spot & (size[label] < max((.6 * p.piece * p.per_mm) ** 2, 4 * np.median(size[big])))

    @staticmethod
    def even(some):
        """Pieces laid side by side come out rougher than what they are taken from: their marks get the strength of the seen ones."""
        flat = lambda p, v: unwrapped(p, v)[None]
        every, rows = likeness.Seen(), []
        for p in some:
            good = (p.inward > p.hand) & (p.sharp > .9) & (~p.spot | p.common)
            own, made = likeness.Seen(), likeness.Seen()
            if good.any():
                for sums in (own, every):
                    sums.add(flat(p, p.detail @ LUMA), flat(p, good), flat(p, p.t["facing"]))
            if (p.sharp <= 0).any():
                made.add(flat(p, p.made @ LUMA), flat(p, p.sharp <= 0))
            rows.append((p, own.told(), likeness.filled(made.told())))
        for p, own, made in rows:               # what a part shows of itself counts, else what its kind shows
            seen = likeness.filled(own if own["held"].sum() >= 3 else every.told())
            if seen is None or made is None:
                continue
            gain = np.clip(seen["contrast"] / np.maximum(made["contrast"], 1e-6), .25, 1.25)
            p.made = likeness.evened(unwrapped(p, p.made), unwrapped(p, np.ones(len(p.p), bool)), gain)[p.y, p.x]
            p.told = {**p.told, "strength_of_marks": gain.round(2).tolist()}

    def lay(self, some, seed):
        """One flat swatch of the material for alike parts with a direction, brought to the numbers of the seen surface and laid round them."""
        pixel, rows, size = 1 / self.cam.scale, [], np.zeros(2)
        # Flat pieces of the swatch fit the boards that are seen most, whatever the first part of the kind is.
        order = sorted(some, key=lambda p: p.face)
        piece = order[int(np.searchsorted(np.cumsum(share := [p.shown + 1e-9 for p in order]), sum(share) / 2))].face
        cell = likeness.CELL * pixel
        for p in some:
            p.laid = likeness.Laid(p.p, p.n, p.grain, p.round["at"] if p.along_itself() else None)
            good = (p.trust > .3) & ~p.spot & (p.t["facing"] > .28)
            rows.append({"laid": p.laid, "value": p.value, "good": good, "clear": p.t["facing"]})
            size = np.maximum(size, (p.laid.about, p.laid.high[2] - p.laid.low[2]))
        want, want_end = (likeness.measured(rows, pixel, end) for end in (False, True))
        if not want["held"].any():
            return
        if not want_end["held"].any():          # a cut end nobody sees: as strong as the sides, without their direction
            want_end = {**want, "direction": np.ones(len(want["direction"]))}
        drawn = some[0].get("swatch")
        if drawn:
            swatch, told = likeness.from_picture(drawn), {"swatch": Path(drawn).name}
        else:
            steep, stock = 0., []
            for steep in (.55, .4, .28):        # straight on first; at a slant only where that shows too little of the material
                stock = [{"points": p.p, "normals": p.n, "grain": p.grain, "second": p.second, "place": p.place(p.p), "detail": likeness.wear(p.laid, p.value, r["good"], pixel),
                          "source": r["good"] & (p.trust > .4) & (p.t["facing"] > steep)} for p, r in zip(some, rows)]
                if sum(r["source"].sum() / p.per_mm ** 2 for p, r in zip(some, stock)) > 40 * piece ** 2:
                    break
            loud = [likeness.loudness(p.laid, r["detail"], r["source"], .3 * p.piece, pixel) for p, r in zip(some, stock)]
            usual = np.median(np.concatenate([v[r["source"]] for v, r in zip(loud, stock)]))
            for v, r in zip(loud, stock):       # a mark that stands out would be found again and again
                r["source"] = r["source"] & (v < 1.7 * usual)
            swatch, told = likeness.quilt(stock, 1.12 * size, cell, piece, seed=seed)
            told["seen_from_degrees"] = round(float(np.degrees(np.arcsin(steep))))
        swatch, ends = likeness.matched(swatch, want), likeness.matched(swatch, want_end)
        clouds = self.clouds(some, rows, swatch.shape[:2], cell, seed)
        if clouds is not None:
            swatch, told["broad_marks"] = swatch + clouds, round(float((clouds @ LUMA).std()), 3)
        soft = lambda v: np.stack([ndimage.gaussian_filter(v[..., c], .22 * piece / cell, mode="wrap") for c in range(3)], -1)
        broad, broad_end = soft(swatch), soft(ends)
        rng = np.random.default_rng(seed)
        for p in some:
            start = rng.uniform(0, 1, 2) * np.array(swatch.shape[:2]) * cell
            whole, calm = (likeness.laid_round(p.laid, a, b, cell, start) for a, b in ((swatch, ends), (broad, broad_end)))
            p.made = whole - calm * (1 - p.away)[:, None]             # beside the seen surface its own tone holds the broad marks
            p.told = {**told, "directed": p.get("directed"), "seen_numbers": likeness.plain(want)}

    def clouds(self, some, rows, shape, cell, seed):
        """What is broader than the counted marks: a board wider than those has lighter and darker places too, or its unseen side looks
        printed. Their strength and colour are those of the seen tone, held low because some of it is shade."""
        wide = likeness.SCALES[-1] / self.cam.scale
        values = [p.tone[r["good"] & (p.sharp > .8)][::7] for p, r in zip(some, rows) if p.face > 1.5 * wide]
        values = [v - v.mean(0) for v in values if len(v) > 50]
        if not values:
            return None
        values = np.concatenate(values)
        spread = np.linalg.svd(values - values.mean(0), full_matrices=False)
        strong = min(.85 * spread[1][0] / len(values) ** .5, .15)
        rng, noise = np.random.default_rng(seed + 1), 0.
        for share, across, along in ((1., 1.2, 5.), (.6, .5, 2.8)):
            one_wide = ndimage.gaussian_filter(rng.normal(size=shape), (across * wide / cell, along * wide / cell), mode="wrap")
            noise = noise + share * one_wide / one_wide.std()
        return noise[..., None] / noise.std() * strong * spread[2][0] * np.sign(spread[2][0].sum())

    def behind(self):
        """Parts nobody sees take the tone of their kind, and surfaces declared unseen get what the agent asks for."""
        shown = [p for p in self.parts if not p.hidden]
        if not shown:
            raise ValueError("the picture shows none of the parts")
        for p in self.parts:
            if p.lent:
                p.told = {**p.told, "material_from": p.lent}
            elif p.hidden:
                near = min(shown, key=lambda o: np.linalg.norm((o.low + o.high) - (p.low + p.high)))
                p.colour, p.share, p.told = np.tile(np.median(near.colour, 0) - .1, (len(p.p), 1)), np.zeros((len(p.p), 1)), {"pieces": 0, "material_from": near.name}
        for k, u in enumerate(self.look.get("unseen", ())):
            for p in self.parts:
                if not fnmatch.fnmatch(p.name, u.get("part", "*")):
                    continue
                face = unit(np.asarray(u["facing"], float))
                turn = smooth(.55, .8, p.n @ face)
                if "within_mm" in u:
                    turn = turn * (p.p @ face > (p.p @ face).max() - u["within_mm"])
                turn = turn * (1 - p.share[:, 0])           # what the photograph shows stays, whatever is said about it
                if not turn.any():
                    continue
                if u["kind"] == "end_grain":
                    self.cut(p, turn, u.get("tone"))
                    continue
                turn = turn[:, None]
                calm = np.median(p.colour[(turn[:, 0] < .1) & (p.share[:, 0] > .5)], 0) if ((turn[:, 0] < .1) & (p.share[:, 0] > .5)).any() else np.median(p.colour, 0)
                new = calm + u.get("tone", 0.) + .7 * (0 if p.hidden else p.made)
                p.colour = p.colour * (1 - turn) + new * turn
                p.share = p.share * (1 - turn)
        for p in self.parts:                # wood is cut across wherever a face stands across its grain, said or not
            if p.get("directed") == "wood" and not p.cut.any():
                self.cut(p, smooth(.6, .85, np.abs(p.n @ p.grain)) * (1 - p.share[:, 0]))

    def cut(self, p, turn, tone=None):
        """Wood cut across its grain. It is as dark and dirty as the sides next to it and its marks are as strong as theirs."""
        if (turn > .5).sum() < 30:
            return
        index, count = patches.nodes(p.p, p.n, max(1.2 / p.per_mm, .12 * p.piece))
        where, side = patches.mean_at(index, count, p.p, 1e-6 + (turn < .1))
        level, _ = patches.mean_at(index, count, p.colour, 1e-6 + (turn < .1))
        ends, beside = np.unique(index[turn > 0]), np.zeros((count, 3))
        beside[ends] = patches.tone(where, level, (side > 1) + 0., where[ends], .5 * p.piece)
        beside = beside[index]
        whole = np.median(p.colour[turn < .1], 0) if (turn < .1).any() else np.median(p.colour, 0)
        clear = (p.sharp > .9) & ~p.spot if not p.hidden else np.zeros(len(p.p), bool)
        strong = float(np.clip(1.3 * np.std(p.detail[clear] @ LUMA), .10, .28)) if clear.sum() > 200 else .16
        new = .65 * beside + .35 * whole + (-.1 if tone is None else tone) + end_grain(p, turn > 0, strong)[:, None]
        p.colour = p.colour * (1 - turn[:, None]) + new * turn[:, None]
        p.share = p.share * (1 - turn[:, None])
        p.cut = p.cut | (turn > .5)

    # ---------- delivery
    def write(self, out):
        looks, meshes, folders, used = {}, {}, {}, set()
        for p in self.parts:
            base = re.sub(r"[^A-Za-z0-9._ -]+", "_", p.name)[:80].strip(". ") or "part"
            if PureWindowsPath(base).is_reserved():
                base = f"part_{base}"
            leaf, number = base, 1
            while leaf.casefold() in used:
                number += 1
                leaf = f"{base}_{number}"
            used.add(leaf.casefold())
            folders[p.name] = (Path("maps") / leaf).as_posix()
            folder = out / folders[p.name]
            folder.mkdir(parents=True, exist_ok=True)
            w, h = p.size
            full, image = np.zeros((h, w), bool), np.zeros((h, w, 3))
            full[p.y, p.x], image[p.y, p.x] = True, to_srgb(np.exp(p.colour))
            iy, ix = ndimage.distance_transform_edt(~full, return_distances=False, return_indices=True)
            Image.fromarray(np.rint(image[iy, ix] * 255).astype("u1")).save(folder / "color.png")
            rough = np.full((h, w), float(p.get("rough", .7)))
            Image.fromarray(np.rint(np.dstack((np.ones((h, w)), rough, np.full((h, w), float(p.get("metal", 0))))) * 255).astype("u1")).save(folder / "orm.png")
            kind = np.zeros((h, w, 3), "u1")
            share, tone = p.share[:, 0], (p.t["depth"] > .8) & (p.share[:, 0] < .5)
            kind[p.y, p.x] = np.where((share > .5)[:, None], (40, 170, 70), np.where(tone[:, None], (235, 200, 40), (60, 90, 200)))
            if not p.hidden:
                kind[p.y[p.spot], p.x[p.spot]] = (210, 40, 40)
            Image.fromarray(kind).save(folder / "source.png")
            looks[p.name] = {"name": p.name, "maps": str(folder), "metal": 1., "rough": 1., **({"shine": float(p.get("shine"))} if p.get("shine") is not None else {})}
            meshes[p.name] = quads.mesh(p.tri.reshape(-1, 3), np.arange(3 * len(p.tri)).reshape(-1, 3).tolist(), p.uv.tolist())
        done = quads.write(out / "model.glb", meshes, looks, exact_looks=True)
        finish = {}
        for p in self.parts:
            declared = {}
            for key, field in (("roughness", "rough"), ("metallic", "metal")):
                if (value := p.get(field)) is not None:
                    value = float(value)
                    declared[key] = [round(max(0., value - .05), 3), round(min(1., value + .05), 3)]
            if declared:
                finish[p.name] = {"from": "look.json", **declared}
        entries = [eye.view if eye.recipe == self.recipe else {**eye.view, "lighting": eye.recipe} for eye in self.eyes]
        (out / "views.json").write_text(json.dumps({"lighting": self.recipe, "views": entries, "part_finish": finish}, indent=1))
        return {**done, "map_folders": folders}

    def compare(self, out, samples=32, *, proof=None):
        """Each picture beside the model from the same camera under its own light, and what the gloss of the render adds to it."""
        pairs, told = [], []
        proof = proof or out
        views = [{**eye.view, "lighting": eye.recipe} for eye in self.eyes]
        cameras, pictures = photograph.reference_views({"views": views, "lighting": self.recipe}, out)
        photograph.take(out / "model.glb", proof / "seen", samples=samples, threads=self.threads, cameras=cameras)
        for eye, picture, view in zip(self.eyes, pictures, cameras["views"], strict=True):
            taken = proof / "seen" / view["image"]
            pairs.append((picture, taken))
            with Image.open(taken) as image:
                render = np.asarray(image.convert("RGBA")) / 255.
            both = (render[..., 3] > .99) & eye.mask
            gap = np.abs(render[..., :3] * 255 - eye.rgba[..., :3])[both]
            both = ndimage.binary_erosion(both, iterations=2)
            # The model stands in the first picture's exposure: without this the difference to the others grows from round to round.
            level = np.exp(eye.brought[eye.own[::2, ::2]]) if len(self.eyes) > 1 else 1
            more = np.where(both[..., None], to_linear(render[..., :3]) / level - eye.picture, 0)
            weight = ndimage.gaussian_filter(both.astype(float), 7)
            haze = np.stack([ndimage.gaussian_filter(more[..., c], 7) for c in range(3)], -1) / np.maximum(weight, 1e-3)[..., None]
            near = ndimage.distance_transform_edt(weight < .2, return_distances=False, return_indices=True)
            told.append((haze[near[0], near[1]], round(float(gap.mean()), 1)))
        photograph.beside(pairs, proof)
        return [h for h, _ in told], [g for _, g in told]


def unwrapped(p, value):
    """Values of the texels of a part on its flat layout."""
    out = np.zeros((p.size[1], p.size[0], *value.shape[1:]), value.dtype)
    out[p.y, p.x] = value
    return out


def Part_(row):
    p = Part(*row)
    del p.get
    return p


def one(row):
    rows, piece, cell, seed, tired = row
    patches.WORKERS = 1
    # the first part is filled; the others only lend
    for other in rows[1:]:
        other["known"] = np.ones(len(other["points"]), bool)
    made, told = patches.continue_detail(rows, piece, cell, seed=seed, tired=tired)
    return made[0], told


def end_grain(p, here, strong):
    """What a trunk shows where it is cut across: year rings about a heart that lies beside the piece, wide and narrow years in groups,
    pores and fine rays. The rings run through the whole part along its grain, so both ends show the same trunk. `strong` is its contrast."""
    rng = np.random.default_rng([ord(c) for c in p.name])
    f = unwrap.axes_of(None, p.grain)
    q = p.p @ f[:, :2]
    low, high = q[here].min(0), q[here].max(0)
    size = max((high - low).max(), 1e-3)
    short = int((high - low).argmin())              # a board is sawn from beside the heart: its rings cross the short side as flat bows
    heart = (low + high) / 2 + rng.uniform(-.25, .25, 2) * (high - low)
    heart[short] += rng.choice((-1, 1)) * rng.uniform(.45, .7) * size
    q = q - heart
    soft = lambda wide: sum(np.sin(q @ (rng.normal(size=2) * 2 * np.pi / (wide * size)) + rng.uniform(0, 6)) for _ in range(5)) / 5
    away, angle = np.hypot(*q.T) + .025 * size * soft(.6) + .006 * size * soft(.15), np.arctan2(q[:, 1], q[:, 0])
    year = np.clip(size / 16, 1.2, 4.5)             # millimetres a year
    groups = ndimage.gaussian_filter1d(rng.normal(size=600), 2.5)
    groups /= groups.std()
    edge = np.cumsum(np.clip(1 + .35 * groups + .25 * rng.normal(size=600), .35, 2.2)) * year
    ring = np.searchsorted(edge, away).clip(1, 598)
    within = np.clip((away - edge[ring - 1]) / (edge[ring] - edge[ring - 1]), 0, 1)
    late = within ** 2.5 * (1 - smooth(.93, 1., within)) * rng.uniform(.6, 1.2, 600)[ring]      # dark late wood, then a sharp start of the next year
    node, count = patches.nodes(p.p, p.n, max(.35, 1.2 / p.per_mm))
    pore = (rng.random(count) < .10)[node] * (1 - within)
    ray = ndimage.gaussian_filter1d(rng.normal(size=4000), 1.5, mode="wrap")
    ray = ray[((angle + np.pi) / (2 * np.pi) * 3999).astype(int)] * 1.5
    band = np.interp(away, np.r_[0, edge[1:] - np.diff(edge) / 2], groups)
    value = -1.5 * late + .45 * band + .5 * soft(.5) - .8 * pore + .25 * ray
    return strong * (value - value[here].mean()) / max(value[here].std(), 1e-6)


def run(model, views, out, look=None, rounds=3, threads=3, despite_misfit=False):
    out = Path(out)
    empty_folder(out)
    with tempfile.TemporaryDirectory(prefix=".photo-arrays-", dir=out) as scratch:
        store = PhotoStore(Path(scratch))
        try:
            work = Work(model, views, look or {}, threads, store=store, photo_out=out)
            wrong = fit_check.refusal({eye.name: eye.misfits for eye in work.eyes})
            if wrong and not despite_misfit:
                raise ValueError(f"{wrong}. `--despite-misfit` goes on and takes no colour there")
            return run_rounds(work, out, rounds, wrong=wrong)
        finally:
            store.close()


def run_rounds(work, out, rounds, *, wrong=None):
    work.open_sky()
    work.fit_lamp()
    work.found = work.spots()
    haze, off, done = None, [], {}
    for turn in range(max(1, rounds)):      # what the render's own gloss adds is taken from the picture before the next round
        work.paint(haze, last=turn >= rounds - 1)
        done = work.write(out)
        if not rounds:
            break
        if turn == rounds - 1:
            more, gap = work.compare(out, 32)
        else:
            with tempfile.TemporaryDirectory(prefix=".compare-", dir=out) as temp:
                more, gap = work.compare(out, 16, proof=Path(temp))
        off.append(gap)
        haze = more if haze is None else [a + b for a, b in zip(haze, more)]
    parts = {}
    for p in work.parts:
        n = len(p.p)
        parts[p.name] = {"maps": done["map_folders"][p.name], "seen": round(float(p.share.mean()), 2), "tone_only": round(float(((p.t["depth"] > .8) & (p.share[:, 0] < .5)).mean()), 2),
                         "never_seen": bool(p.hidden), "turned": bool(p.round), "texels": n, "texels_per_mm": round(p.per_mm, 2), **p.told}
    notes = [wrong] if wrong else []
    for eye in work.eyes:
        of = f" ({eye.name})" if len(work.eyes) > 1 else ""
        if eye.borders["off"] > .15:
            notes.append(f"{eye.borders['off']:.0%} of the borders lie a little beside the picture's{of}, no colour was taken there: `fit_check.py` names them")
        if eye.fit < .94:
            notes.append(f"the outline of the model covers only {eye.fit:.0%} of the picture's{of}: mend shape or camera first")
        if not eye.lamp["sure"]:
            notes.append(f"the lamp is not held by the picture{of}: give glints or `towards`")
    notes += [f"{name} is hardly seen: its surface is a guess" for name, row in parts.items() if row["seen"] < .08]
    again = repeat_check.check(out / "model.glb", round_axes={p.name: p.round for p in work.parts if p.round})
    notes += again["notes"]
    report = {"ok": True, "file": str(out / "model.glb"), "outline_shared": round(work.fit, 3), "colour_off_255": [g[0] for g in off], "lamp": work.lamp,
              "spots_found": sum(int(ndimage.label(f)[1]) for f in work.found), "parts": parts, "notes": notes, "faults": done["faults"],
              "photo_storage": "memory-mapped" if work.photo_plan.mapped else "memory",
              "photo_sizes": [{"view": eye.name, "original": list(eye.original_size), "used": list(eye.cam.size)} for eye in work.eyes],
              "borders": {eye.name: {**eye.borders, "places": eye.misfits[:12]} for eye in work.eyes},
              "repeats": again["parts"]}
    if rounds:
        report["look_at"] = str(out / "compare.png")
    if len(work.eyes) > 1:
        report["pictures"] = [{"name": eye.name, "outline_shared": round(eye.fit, 3), "colour_off_255": [g[k] for g in off], "lamp": eye.lamp} for k, eye in enumerate(work.eyes)]
        report["brought_to_the_first"] = work.offsets
    (out / "report.json").write_text(json.dumps(report, indent=1))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model")
    parser.add_argument("views")
    parser.add_argument("--out", required=True)
    parser.add_argument("--look")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--despite-misfit", action="store_true", help="go on although the shape is wrong somewhere; no colour is taken there")
    args = parser.parse_args(argv)
    try:
        look = json.loads(Path(args.look).read_text()) if args.look else {}
        for row in look.get("parts", {}).values():
            if row.get("swatch"):
                row["swatch"] = str(Path(args.look).parent / row["swatch"])
        print(json.dumps(run(args.model, args.views, args.out, look, args.rounds, args.threads, args.despite_misfit)))
        return 0
    except (OSError, ValueError, KeyError) as error:
        print(json.dumps({"ok": False, "error": f"{error} is missing" if isinstance(error, KeyError) else str(error)}))
        return 1


if __name__ == "__main__":
    sys.exit(main())
