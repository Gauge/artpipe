"""Cameras and a rough shape from ordinary photos alone: nothing to mark, nothing to draw.

    python photostart.py PHOTO [PHOTO ...] --out FOLDER [--longest MM | --known PHOTO:X,Y:X,Y:MM] [--shape ROUGH.glb]

It cuts the object out of every photo, lets the picture-to-3D model build a rough shape from one photo and another from the opposite
side, finds from where every photo looks at it, looks for the same spots in several photos, solves all cameras together with one lens
and bends the shape until its outline and the spots agree. FOLDER gets job.json, which photosheet.py takes as it is.

`--longest` is the object's greatest length in mm, `--known` a length you know between two pixels of one photo. Without either the
greatest length counts as 100. A photo with transparency is used as its own cutout. `--shape` takes a rough shape you have, Y up, in
any size. With a single photo the lens is assumed and the depth is the picture model's guess. The photos may show the object standing, lying or turned over, but always in the same state, uncropped, with one lens.

Read `said` in the answer: it names photos that did not fit and what to do. start.png shows the found outline on every photo.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import warnings

os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix

from workbench.output_paths import empty_folder
sys.path.insert(0, str(Path(__file__).resolve().parent / "inside"))
from depth_map import eight_bit
from paths import resolve_runtime_home
from workbench.sight import Sight

ROOT = Path(__file__).resolve().parents[3]
LONG = 100.             # the shape's greatest length while its size is unknown
BOX = [("front", 0, 0), ("right", -90, 0), ("back", 180, 0), ("left", 90, 0), ("top", 0, 90), ("bottom", 0, -90)]


# --- what the other tools do ----------------------------------------------------------------------------------------------------

def art(*args):
    import subprocess
    call = subprocess.run([sys.executable, str(ROOT / "art.py"), *args], capture_output=True, text=True, cwd=ROOT)
    lines = [l for l in call.stdout.splitlines() if l.startswith("{")]
    told = json.loads(lines[-1]) if lines else {"ok": False, "error": call.stderr.strip()[-300:]}
    if not told.get("ok"):
        raise ValueError(f"Artpipe could not do a step: {told.get('error')}")
    return told


def made(brief, name, pattern):
    """Run one Artpipe job and give the file it made. A job that ran before is used again."""
    import hashlib
    read = b"".join(Path(ROOT / brief[k]).read_bytes() for k in ("input", "mask") if k in brief)
    key = hashlib.sha256(json.dumps(brief, sort_keys=True).encode() + read).hexdigest()[:10]
    home, store = resolve_runtime_home(ROOT), ROOT / "output" / "photostart"
    note = store / f"{name}-{key}.json"
    if note.exists() and Path(json.loads(note.read_text())["file"]).exists():
        return Path(json.loads(note.read_text())["file"])
    store.mkdir(parents=True, exist_ok=True)
    # A shared saved plan can expand this brief differently in an older checkout.
    run = art("run", json.dumps(brief))
    files = sorted((home / run["manifest"]).parent.rglob(pattern))
    if not files:
        raise ValueError(f"run {run.get('manifest')} holds no {pattern}")
    note.write_text(json.dumps({"file": str(files[0])}))
    return files[0]


def inside(image, name):
    """A copy under the project root, where Artpipe's jobs may read it."""
    import hashlib
    store = ROOT / "output" / "photostart"
    store.mkdir(parents=True, exist_ok=True)
    file = store / f"{name}-{hashlib.sha256(image.tobytes()).hexdigest()[:10]}.png"
    if not file.exists():
        image.save(file)
    return str(file.relative_to(ROOT))


THREADS = 1


def open_photo(path):
    """Read the upright pixels the caller sees in a phone viewer."""
    with Image.open(path) as image:
        return eight_bit(ImageOps.exif_transpose(image))


def photo_size(path):
    """Upright canvas dimensions without decoding the photo."""
    with Image.open(path) as image:
        return image.size[::-1] if image.getexif().get(274) in (5, 6, 7, 8) else image.size


def file_label(name):
    if not isinstance(name, str) or not name or name in (".", "..") or "/" in name or "\\" in name:
        raise ValueError(f"give a photo or sheet name without a directory, got {name!r}")
    return name


def same_sensor(sizes):
    """Different resolutions and portrait/landscape are fine for one uncropped lens."""
    wide = [max(size) for size in sizes]
    ratio = [min(size) / max(size) for size in sizes]
    if max(ratio) - min(ratio) > max(.003, 1 / min(wide)):
        raise ValueError("the photos have different aspect ratios: use uncropped photos or give a calibrated camera for each crop")


def beside(work, rows):
    """[work(*row) for row in rows], up to THREADS at once."""
    if THREADS < 2 or len(rows) < 2:
        return [work(*r) for r in rows]
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(min(THREADS, len(rows))) as pool:
        return list(pool.map(work, *zip(*rows)))


# --- the shape -------------------------------------------------------------------------------------------------------------------

class Shape:
    """Triangles around zero, Z up, and quick pictures of them."""

    def __init__(self, points, faces):
        self.points, self.faces = np.asarray(points, float), np.asarray(faces, int)
        low, high = self.points.min(0), self.points.max(0)
        self.points = (self.points - (low + high) / 2) * LONG / (high - low).max()
        self.spread()

    @classmethod
    def read(cls, file):
        import trimesh
        mesh = trimesh.load(str(file), force="mesh", process=True)
        mesh.merge_vertices(merge_tex=True, merge_norm=True)
        p = np.asarray(mesh.vertices)
        return cls(*solid(np.column_stack((p[:, 0], -p[:, 2], p[:, 1])), np.asarray(mesh.faces)))

    def spread(self, count=12000):
        """Even samples of the surface, tied to their triangles so that they follow when the shape bends."""
        a, b, c = (self.points[self.faces[:, i]] for i in range(3))
        cross = np.cross(b - a, c - a)
        size = np.linalg.norm(cross, axis=1)
        rng = np.random.default_rng(17)
        self.on = rng.choice(len(size), count, p=size / size.sum())
        u, v = np.sqrt(rng.random(count)), rng.random(count)
        self.mix = np.column_stack((1 - u, u * (1 - v), u * v))
        self.way = cross / np.maximum(size, 1e-12)[:, None]

    def dots(self):
        return (self.points[self.faces[self.on]] * self.mix[..., None]).sum(1)

    def normals(self):
        a, b, c = (self.points[self.faces[:, i]] for i in range(3))
        cross = np.cross(b - a, c - a)
        return cross / np.maximum(np.linalg.norm(cross, axis=1), 1e-12)[:, None]

    def near(self, cam, box, times):
        """(nearest triangle per cell or -1) in a part of the photo, `times` cells per pixel."""
        from capabilities.retexture.raster import nearest_faces
        px, depth = cam.project(self.points)
        size = (max(4, int(np.ceil((box[2] - box[0]) * times))), max(4, int(np.ceil((box[3] - box[1]) * times))))
        face = nearest_faces((px - box[:2]) * times, self.faces, depth, size)
        return np.asarray(face[0] if isinstance(face, tuple) else face).reshape(size[1], size[0])

    def places(self, cam, box, times, face):
        """(cells, points of the surface there, normals)"""
        ys, xs = np.nonzero(face >= 0)
        f = face[ys, xs]
        start, way = cam.rays(np.column_stack((xs, ys)) / times + .5 / times + box[:2])
        n, first = self.normals()[f], self.points[self.faces[f, 0]]
        slope = (way * n).sum(1)
        t = ((first - start) * n).sum(1) / np.where(np.abs(slope) < 1e-6, np.nan, slope)
        corners = self.points[self.faces[f]]
        points = np.nan_to_num(start + way * t[:, None])
        return (ys, xs), np.clip(points, corners.min(1), corners.max(1)), n


class Cut:
    """One photo with its object cut out."""

    def __init__(self, name, rgb, alpha, long, hidden=None):
        self.name, self.size, self.long = name, rgb.size, long
        mask = np.asarray(alpha) > 127
        spots, count = ndimage.label(mask)
        if not count:
            raise ValueError(f"no object was found in {name}. Give a cutout with transparency")
        sizes = ndimage.sum_labels(mask, spots, np.arange(1, count + 1))
        mask = np.isin(spots, 1 + np.flatnonzero(sizes > .02 * sizes.max()))
        ys, xs = np.nonzero(mask)
        side = max(np.ptp(ys), np.ptp(xs)) + 1
        edge = np.r_[mask[0], mask[-1], mask[:, 0], mask[:, -1]]
        self.clipped = np.count_nonzero(edge) > max(3, .01 * side)
        pad = int(.15 * side) + 3
        self.box = np.array([max(0, xs.min() - pad), max(0, ys.min() - pad), min(rgb.width, xs.max() + pad), min(rgb.height, ys.max() + pad)])
        x0, y0, x1, y1 = self.box
        self.mask, self.side, self.middle = mask[y0:y1, x0:x1], float(side), np.array([(xs.min() + xs.max() + 1) / 2, (ys.min() + ys.max() + 1) / 2])
        self.hidden = np.zeros_like(self.mask) if hidden is None else (np.asarray(hidden)[y0:y1, x0:x1] >= 128)
        self.rgb = np.asarray(rgb.crop(tuple(int(v) for v in self.box)).convert("RGB"))
        self.times = min(1., 260 / side)
        self.far = ndimage.distance_transform_edt(self.mask).astype(np.float32)        # positive inside, px
        self.far -= ndimage.distance_transform_edt(~self.mask).astype(np.float32)
        import cv2
        rings, _ = cv2.findContours(self.mask.astype("u1"), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        usable = [r[:, 0] for r in rings if len(r) >= max(4, .05 * side)]
        if side < 8 or not usable:
            raise ValueError(f"the object in {name} is too small to register; give a closer, uncropped photo")
        ring = np.concatenate(usable).astype(float)
        ring = ring[~self.hidden[ring[:, 1].astype(int), ring[:, 0].astype(int)]]
        step = max(1, len(ring) // 500)
        slope = np.stack(np.gradient(ndimage.gaussian_filter(self.far, 2.)), -1)[..., ::-1]
        at = ring[::step].astype(int)
        out = -slope[at[:, 1], at[:, 0]]
        self.ring, self.ring_out = ring[::step] + .5 + self.box[:2], out / np.maximum(np.linalg.norm(out, axis=1), 1e-6)[:, None]

    def camera(self, v, lens):
        """yaw, pitch, roll, log of the scale at the shape's middle, and the pixel of that middle from the middle of the photo."""
        size = np.array(self.size) / 2
        flat = Sight(v[0], v[1], v[2], np.exp(v[3]), (0, 0, 0), size)
        at = -flat.right * v[4] / flat.scale + flat.up * v[5] / flat.scale
        return Sight(v[0], v[1], v[2], flat.scale, at, size, self.long / lens / flat.scale, self.size)


def turned(yaw, pitch):
    a, e = np.radians([yaw, pitch])
    back = np.stack([np.sin(a) * np.cos(e), -np.cos(a) * np.cos(e), np.sin(e)], -1)
    right = np.stack([np.cos(a), np.sin(a), 0 * a], -1)
    return right, np.cross(back, right), back


def guesses(shape, cut, lens, keep=10, cells=56):
    """Where a photo may look from, by outline alone: 1500 directions, 48 turns of the picture."""
    k = np.arange(1500) + .5
    pitch, yaw = np.degrees(np.arcsin(1 - 2 * k / 1500)), np.degrees(np.pi * (1 + 5 ** .5) * k) % 360
    right, up, back = turned(yaw, pitch)
    dots = shape.dots()[::3]
    px_mm = cut.side / LONG
    eye = cut.long / lens / px_mm
    flat, told = [], []
    for r, u, b in zip(right, up, back):
        near = 1 / np.maximum(1 - dots @ b / eye, .05)
        xy = np.column_stack((dots @ r * near, -(dots @ u) * near))
        centre = xy.mean(0)
        flat.append(picture_moments(xy - centre, cells))
        told.append(centre)
    ys, xs = np.nonzero(cut.mask)
    step = max(1, len(xs) // 9000)
    own = np.column_stack((xs, ys))[::step] + .5
    own = own - own.mean(0)
    turns = np.arange(0, 360, 7.5)
    asked = []
    for t in np.radians(turns):
        c, s = np.cos(t), np.sin(t)
        asked.append(picture_moments(own @ np.array([[c, s], [-s, c]]), cells)[0])
    a, b = np.array([f[0] for f in flat], np.float32).reshape(len(flat), -1), np.array(asked, np.float32).reshape(len(asked), -1)
    both = a @ b.T
    share = both / (a.sum(1)[:, None] + b.sum(1)[None] - both)
    rows, order = [], np.argsort(-share, axis=None)
    for o in order[:20000]:
        i, j = divmod(int(o), len(turns))
        if all(back[i] @ back[q[0]] < np.cos(np.radians(16)) or abs((turns[j] - turns[q[1]] + 180) % 360 - 180) > 20 for q in rows):
            rows.append((i, j))
            if len(rows) == keep:
                break
    out = []
    for i, j in rows:
        size = np.sqrt(own.var(0).sum()) / flat[i][1]
        v = np.array([yaw[i], pitch[i], turns[j], np.log(size), 0, 0], float)
        for roll in (turns[j], -turns[j]):              # the sense of the turn is settled by trying both
            w = v.copy()
            w[2] = roll
            cam = cut.camera(w, lens)
            px = cam.project(dots)[0]
            w[4:] += own_middle(cut) - px.mean(0)
            out.append((overlap(shape, cut, cut.camera(w, lens), dots), w))
    out.sort(key=lambda r: -r[0])
    return [w for _, w in out[:keep]]


def own_middle(cut):
    ys, xs = np.nonzero(cut.mask)
    return np.array([xs.mean(), ys.mean()]) + .5 + cut.box[:2]


def picture_moments(xy, cells):
    """Dots as a small filled picture of fixed spread. (picture, the spread it had)"""
    spread = np.sqrt((xy ** 2).sum(1).mean())
    at = np.floor(xy / spread * cells / 4.6 + cells / 2).astype(int)
    at = at[((at >= 0) & (at < cells)).all(1)]
    grid = np.zeros((cells, cells), bool)
    grid[at[:, 1], at[:, 0]] = True
    return ndimage.binary_closing(np.pad(grid, 2), iterations=1)[2:-2, 2:-2], spread


def overlap(shape, cut, cam, dots):
    px = np.floor((cam.project(dots)[0] - cut.box[:2]) * cut.times / 4).astype(int)
    h, w = int(cut.mask.shape[0] * cut.times / 4) + 1, int(cut.mask.shape[1] * cut.times / 4) + 1
    grid, good = np.zeros((h, w), bool), ((px >= 0) & (px < (w, h))).all(1)
    grid[px[good, 1], px[good, 0]] = True
    grid = ndimage.binary_closing(np.pad(grid, 2), iterations=1)[2:-2, 2:-2]
    ys, xs = np.mgrid[:h, :w]
    y, x = (np.minimum(((q + .5) * 4 / cut.times).astype(int), n - 1) for q, n in zip((ys, xs), cut.mask.shape))
    own = cut.mask[y, x]
    valid = ~cut.hidden[y, x]
    return (grid & own & valid).sum() / max(1, ((grid | own) & valid).sum() + (~good).sum() / 8)


def rim(shape, cut, cam):
    """Places of the shape that make its outline in the photo: (points, their pixels, overlap with the cutout)"""
    face = shape.near(cam, cut.box, cut.times)
    hit = face >= 0
    ys, xs = np.mgrid[:hit.shape[0], :hit.shape[1]]
    y, x = (np.minimum(((q + .5) / cut.times).astype(int), n - 1) for q, n in zip((ys, xs), cut.mask.shape))
    own = cut.mask[y, x]
    valid = ~cut.hidden[y, x]
    share = (hit & own & valid).sum() / max(1, ((hit | own) & valid).sum())
    edge = hit & ~ndimage.binary_erosion(hit, border_value=1) & valid
    (ys, xs), points, _ = shape.places(cam, cut.box, cut.times, np.where(edge, face, -1))
    return points, cam.project(points)[0] if len(points) else np.zeros((0, 2)), share


def pairs(cut, points, px, reach):
    """Each rim place of the photo with the nearest one of the shape."""
    from scipy.spatial import cKDTree
    if len(px) < 10:
        return np.zeros(0, int), np.zeros(0, int)
    far, at = cKDTree(px).query(cut.ring)
    good = far < reach
    return np.flatnonzero(good), at[good]


def settle(shape, cut, v, lens, first=0, rounds=14):
    """One photo's camera from its outline."""
    best = (-1., v)
    for k in range(first, rounds):
        cam = cut.camera(v, lens)
        points, px, share = rim(shape, cut, cam)
        if share > best[0]:
            best = (share, v)
        mine, its = pairs(cut, points, px, cut.side * max(.04, .2 * .75 ** k))
        if len(mine) < 30:
            break
        q, n, p = cut.ring[mine], cut.ring_out[mine], points[its]

        def off(w):
            d = cut.camera(w, lens).project(p)[0] - q
            return np.concatenate([(d * n).sum(1), .25 * (d * n[:, ::-1] * (1, -1)).sum(1)]) / (.01 * cut.side)
        v = least_squares(off, v, x_scale=(5, 5, 5, .05, 5, 5), loss="soft_l1", max_nfev=8).x
    share = rim(shape, cut, cut.camera(v, lens))[2]
    return max(best, (share, v), key=lambda r: r[0])


# --- the same spots in several photos ---------------------------------------------------------------------------------------------

class Flat:
    """What one photo shows of each side of the shape, turned straight, with the spots SIFT finds there."""

    def __init__(self, shape, sides, cut, share, v, lens):
        import cv2
        self.share, self.v, self.cam, self.spots, self.tone = share, v, cut.camera(v, lens), {}, {}
        face = shape.near(self.cam, cut.box, cut.times)
        depth = np.full(face.shape, np.inf)
        (ys, xs), points, _ = shape.places(self.cam, cut.box, cut.times, face)
        depth[ys, xs] = -((points - self.cam.at) @ self.cam.back)
        finder = cv2.SIFT_create(nfeatures=900, contrastThreshold=.012, edgeThreshold=14)
        for name, (at, points, normal, size) in sides.items():
            px = self.cam.project(points)[0] - cut.box[:2]
            eye = self.cam.at + self.cam.back * self.cam.distance - points
            facing = (eye * normal).sum(1) / np.linalg.norm(eye, axis=1)
            x, y = np.floor(px * cut.times).astype(int).T
            ok = (x >= 0) & (y >= 0) & (x < depth.shape[1]) & (y < depth.shape[0]) & (facing > .2)
            x, y = np.clip(x, 0, depth.shape[1] - 1), np.clip(y, 0, depth.shape[0] - 1)
            ok &= -((points - self.cam.at) @ self.cam.back) < depth[y, x] + .03 * LONG
            full = np.clip(np.floor(px).astype(int), 0, np.array(cut.mask.shape[::-1]) - 1)
            ok &= cut.mask[full[:, 1], full[:, 0]]
            if ok.sum() < .1 * len(ok):
                continue
            tone, full_w = [], np.zeros(size, np.float32)
            full_w[at] = ok
            wide = ndimage.uniform_filter(full_w, 12)[6::12, 6::12]
            for c in range(3):
                plane = np.zeros(size, np.float32)
                plane[at] = ok * np.log(cut.rgb[full[:, 1], full[:, 0], c] + 12.)
                tone.append(ndimage.uniform_filter(plane, 12)[6::12, 6::12] / np.maximum(wide, 1e-3))
            self.tone[name] = (np.stack(tone, -1), wide > .8)
            grey = np.zeros(size, np.float32)
            seen = np.zeros(size, bool)
            lum = cut.rgb.astype(np.float32).mean(-1)
            grey[at] = ndimage.map_coordinates(lum, [px[:, 1] - .5, px[:, 0] - .5], order=1, mode="nearest")
            seen[at] = ok
            log = np.log(grey + 12)
            w = ndimage.gaussian_filter(seen.astype(np.float32), 9)
            slow = ndimage.gaussian_filter(np.where(seen, log, 0), 9) / np.maximum(w, 1e-3)
            rest = np.where(seen, log - slow, 0)
            dev = np.sqrt(ndimage.gaussian_filter(rest ** 2, 14) / np.maximum(ndimage.gaussian_filter(seen.astype(np.float32), 14), 1e-3)) + .03
            image = np.clip(128 + 45 * rest / dev, 0, 255).astype("u1")
            well = ndimage.binary_erosion(seen, iterations=4)
            keys, words = finder.detectAndCompute(image, well.astype("u1") * 255)
            if words is None or len(keys) < 4:
                continue
            words = np.sqrt(words / np.maximum(words.sum(1, keepdims=True), 1e-6))
            place = np.array([k.pt for k in keys])
            index = np.full(size, -1)
            index[at] = np.arange(len(points))
            row = index[np.clip(np.round(place[:, 1]).astype(int), 0, size[0] - 1), np.clip(np.round(place[:, 0]).astype(int), 0, size[1] - 1)]
            good = row >= 0
            self.spots[name] = (place[good], words[good], np.array([(k.angle, k.size) for k in keys])[good], points[row[good]])


def sides_of(shape, times):
    """Straight pictures of the six sides, `times` cells per unit."""
    out = {}
    for name, yaw, pitch in BOX:
        cam = Sight(yaw, pitch, 0, 1, (0, 0, 0), (0, 0), 50 * LONG)
        px = cam.project(shape.points)[0]
        box = np.concatenate([px.min(0) - 2, px.max(0) + 2])
        face = shape.near(cam, box, times)
        at, points, normal = shape.places(cam, box, times, face)
        good = normal @ cam.back > .3
        out[name] = ((at[0][good], at[1][good]), points[good], normal[good], face.shape)
    return out


def same(a, b, times, reach):
    """Spots two photos share: lists of places on the shape as each photo's camera puts them, and how many agree on one small shift."""
    import cv2
    rows = []
    for name in set(a.spots) & set(b.spots):
        pa, wa, ka, xa = a.spots[name]
        pb, wb, kb, xb = b.spots[name]
        like = wa @ wb.T
        gap = np.linalg.norm(pa[:, None] - pb[None], axis=2)
        turn = np.abs((ka[:, None, 0] - kb[None, :, 0] + 180) % 360 - 180)
        like = np.where((gap < reach * times) & (turn < 30) & (np.abs(np.log2(ka[:, None, 1] / kb[None, :, 1])) < .8), like, 0)
        if like.shape[1] < 2 or like.shape[0] < 2:
            continue
        best = like.argmax(1)
        top = like[np.arange(len(like)), best]
        second = np.where(np.linalg.norm(pb[None] - pb[best][:, None], axis=2) > 4, like, 0).max(1)
        back = like.argmax(0)
        good = (top > .82) & (np.arccos(np.clip(top, 0, 1)) < .88 * np.arccos(np.clip(second, 0, 1))) & (back[best] == np.arange(len(best)))
        i, j = np.flatnonzero(good), best[good]
        if len(i) < 4:
            continue
        cv2.setRNGSeed(17)
        move, kept = cv2.estimateAffine2D(pa[i], pb[j], ransacReprojThreshold=.012 * LONG * times, maxIters=3000)
        if move is None or not .7 < np.linalg.det(move[:, :2]) < 1.4:
            continue
        kept = kept[:, 0].astype(bool)
        if kept.sum() >= 5:
            rows += [(xa[p], xb[q], like[p, q]) for p, q in zip(i[kept], j[kept])]
    return rows


class Seen:
    """One photo's object at a working size: fine pattern without the slow light, and the surface behind every cell."""

    def __init__(self, shape, cut, v, lens, side=700):
        import cv2
        self.cam, self.cut, self.times = cut.camera(v, lens), cut, min(1., side / cut.side)
        face = shape.near(self.cam, cut.box, self.times)
        at, points, normal = shape.places(self.cam, cut.box, self.times, face)
        h, w = face.shape
        self.points, self.normal = np.full((h, w, 3), np.nan), np.zeros((h, w, 3))
        self.points[at], self.normal[at] = points, normal
        self.depth = np.full((h, w), np.inf)
        self.depth[at] = -((points - self.cam.at) @ self.cam.back)
        t = 1 / self.times                      # cell x shows the pixels around (x + .5) * t, exactly: a stretch of one cell would turn the cameras
        place, blur = np.array([[t, 0, .5 * t - .5], [0, t, .5 * t - .5]]), max(.45 * t, .01)
        small = lambda q: cv2.warpAffine(cv2.GaussianBlur(q, (0, 0), blur), place, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        lum = np.log(small(cv2.cvtColor(cut.rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)) + 12)
        own = small(cut.mask.astype(np.float32)) > .5
        self.own = ndimage.binary_erosion(own, iterations=2)
        share = ndimage.gaussian_filter(self.own.astype(np.float32), 12) + 1e-3
        rest = np.where(self.own, lum - ndimage.gaussian_filter(np.where(self.own, lum, 0), 12) / share, 0)
        dev = np.sqrt(ndimage.gaussian_filter(rest ** 2, 20) / (ndimage.gaussian_filter(self.own.astype(np.float32), 20) + 1e-3)) + .03
        self.fine = np.clip(128 + 45 * rest / dev, 0, 255).astype(np.float32)

    def cell(self, points):
        return (self.cam.project(points)[0] - self.cut.box[:2]) * self.times - .5


def flowed(a, b, most=120):
    """Places two photos share all over the surface: photo b is laid over the shape as a sees it, and what is left between the two
    pictures is followed cell by cell. [(place by a's camera, place by b's camera, likeness)]"""
    import cv2
    ok = np.isfinite(a.points[..., 0]) & a.own
    points = a.points[ok]
    eye = b.cam.at + b.cam.back * b.cam.distance - points
    facing = (eye * a.normal[ok]).sum(1) / np.linalg.norm(eye, axis=1)
    xy = b.cell(points)
    x, y = np.rint(xy).astype(int).T
    h, w = b.own.shape
    good = (x >= 0) & (y >= 0) & (x < w) & (y < h) & (facing > .25)
    x, y = np.clip(x, 0, w - 1), np.clip(y, 0, h - 1)
    good &= b.own[y, x] & (-((points - b.cam.at) @ b.cam.back) < np.where(np.isfinite(b.depth[y, x]), b.depth[y, x], -np.inf) + .03 * LONG)
    both = np.zeros(ok.shape, bool)
    both[ok] = good
    both = ndimage.binary_opening(both, iterations=3)
    if both.sum() < 2000:
        return []
    there = np.zeros((*ok.shape, 2), np.float32)
    there[ok] = xy
    laid = np.where(both, cv2.remap(b.fine, there[..., 0], there[..., 1], cv2.INTER_LINEAR), 128).astype(np.float32)
    own = np.where(ndimage.binary_dilation(both, iterations=12) & a.own, a.fine, 128).astype(np.float32)
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    one, two = own.astype("u1"), laid.astype("u1")
    out, back = flow.calc(one, two, None), flow.calc(two, one, None)
    ys, xs = np.mgrid[:ok.shape[0], :ok.shape[1]].astype(np.float32)
    to = np.stack([xs + out[..., 0], ys + out[..., 1]], -1)
    look = lambda image, mode=cv2.INTER_LINEAR: cv2.remap(image, to[..., 0], to[..., 1], mode)
    miss = np.linalg.norm(out + look(back), axis=2)
    moved = look(laid)
    mean = lambda q: ndimage.uniform_filter(q, 17)
    ma, mb = mean(own), mean(moved)
    va, vb = mean(own ** 2) - ma ** 2, mean(moved ** 2) - mb ** 2
    like = (mean(own * moved) - ma * mb) / np.sqrt(np.maximum(va * vb, 1))
    deep = ndimage.binary_erosion(both, iterations=6)
    fit = deep & (miss < 1.2) & (np.linalg.norm(out, axis=2) < .06 * max(ok.shape)) & (like > .6) & (np.minimum(va, vb) > 150) & (look(deep.astype(np.float32)) > .99)
    step = max(6, int(np.sqrt(max(fit.sum(), 1) / (2. * most))))
    rows = []
    for cy in range(0, ok.shape[0], step):
        for cx in range(0, ok.shape[1], step):
            part = np.where(fit[cy:cy + step, cx:cx + step], like[cy:cy + step, cx:cx + step], -1)
            if part.max() > 0:
                q = np.unravel_index(part.argmax(), part.shape)
                rows.append((cy + q[0], cx + q[1]))
    if len(rows) < 12:
        return []
    y, x = np.array(rows).T
    mine = np.column_stack((x, y)).astype(float)
    goal = to[y, x]
    its = np.column_stack([ndimage.map_coordinates(there[..., k], [goal[:, 1], goal[:, 0]], order=1) for k in range(2)])
    # one turn between the two cameras has to explain them all; a mirrored lamp wanders otherwise
    lens = lambda s, q: ((q + .5) / s.times + s.cut.box[:2] - np.array(s.cut.size) / 2) / (s.cam.scale * s.cam.distance)
    cv2.setRNGSeed(17)
    _, kept = cv2.findEssentialMat(lens(a, mine), lens(b, its), np.eye(3), method=cv2.RANSAC, prob=.999, threshold=2. / a.times / (a.cam.scale * a.cam.distance))
    if kept is None or kept.sum() < 12:
        return []
    keep = np.flatnonzero(kept[:, 0])
    if len(keep) > most:
        keep = np.random.default_rng(17).permutation(keep)[:most]
    foot = lambda s, q: np.stack([ndimage.map_coordinates(np.nan_to_num(s.points[..., k]), [np.rint(q[:, 1]), np.rint(q[:, 0])], order=0) for k in range(3)], 1)
    pa, pb = foot(a, mine[keep]), foot(b, its[keep])
    for s, q, p in ((a, mine[keep], pa), (b, its[keep], pb)):            # the exact pixel, not the cell's middle
        px = (q + .5) / s.times + s.cut.box[:2]
        start, way = s.cam.rays(px)
        p[:] = start + way * ((p - start) * way).sum(1)[:, None]
    return [(p, q, l) for p, q, l in zip(pa, pb, like[y[keep], x[keep]])]


def onto(shape, cuts, vs, lens, rows, fine=.02):
    """Pull the surface to where the sight lines of two photos meet. The picture model's surface is wavy, and on a wavy surface the same print
    would land in another place from every photo. Gives the share of the surface that was measured this way."""
    from scipy.spatial import cKDTree
    found = []
    for (i, j), some in rows.items():
        cams = [cuts[k].camera(vs[k], lens) for k in (i, j)]
        eyes = [c.at + c.back * c.distance for c in cams]
        a, b = (np.array([q[k] for q in some]) - eyes[k] for k in (0, 1))
        a, b = (q / np.linalg.norm(q, axis=1)[:, None] for q in (a, b))
        c, base = (a * b).sum(1), eyes[1] - eyes[0]
        good = c < np.cos(np.radians(8))
        a, b, c = a[good], b[good], c[good]
        s, t = ((a @ base) - c * (b @ base)) / (1 - c * c), (c * (a @ base) - (b @ base)) / (1 - c * c)
        one, two = eyes[0] + a * s[:, None], eyes[1] + b * t[:, None]
        found.append(((one + two) / 2)[np.linalg.norm(one - two, axis=1) < .006 * LONG])
    found = np.concatenate(found) if found else np.zeros((0, 3))
    if len(found) < 30:
        return 0.
    way, foot = surface_normals(shape, found)
    off = ((found - foot) * way).sum(1)
    good = np.abs(off) < .05 * LONG
    foot, way, off = foot[good], way[good], off[good]
    corner = np.zeros_like(shape.points)
    a, b, c = (shape.points[shape.faces[:, i]] for i in range(3))
    for i in range(3):
        np.add.at(corner, shape.faces[:, i], np.cross(b - a, c - a))
    corner /= np.maximum(np.linalg.norm(corner, axis=1), 1e-12)[:, None]
    far, at = cKDTree(foot).query(shape.points, min(32, len(foot)))
    weight = np.exp(-(far / (fine * LONG)) ** 2) * ((way[at] * corner[:, None]).sum(2) > .6)
    move = np.zeros(len(far))
    for _ in range(4):                          # a wrong match stands alone and is outvoted
        trust = weight / (1 + ((off[at] - move[:, None]) / (.006 * LONG)) ** 2)
        move = (trust * off[at]).sum(1) / (trust.sum(1) + .3)
    shape.points = shape.points + corner * move[:, None]
    return float((weight.sum(1) > 1).mean())


def all_over(shape, cuts, vs, lens, most=120):
    """flowed() for every two photos that see the same side, from both."""
    seen = beside(Seen, [(shape, c, v, lens) for c, v in zip(cuts, vs)])
    asked = [(i, j) for i in range(len(cuts)) for j in range(len(cuts)) if i != j and seen[i].cam.back @ seen[j].cam.back > .1]
    out = {}
    for (i, j), rows in zip(asked, [flowed(seen[i], seen[j], most) for i, j in asked]):
        out.setdefault((min(i, j), max(i, j)), []).extend(rows if i < j else [(q, p, l) for p, q, l in rows])
    return {k: v for k, v in out.items() if v}


def differ(a, b):
    """Share of the surface both photos show that has clearly another colour in one than in the other, one change of light for all allowed."""
    rows = [(a.tone[n][0] - b.tone[n][0])[a.tone[n][1] & b.tone[n][1]] for n in set(a.tone) & set(b.tone)]
    rows = np.concatenate(rows) if rows else np.zeros((0, 3))
    if len(rows) < 20:
        return 0.
    return float((np.abs(rows - np.median(rows, axis=0)).mean(1) > .3).mean())


def agreement(a, b):
    """What speaks for two guesses: shared spots, less those that two photos from a like direction should share, and less places of
    clearly different colour. Two sides of a symmetrical object share a few spots too, but leave most without a partner."""
    alike = np.clip(1.4 * a.cam.back @ b.cam.back - .4, 0, 1)
    count = [0, 0]
    for name in set(a.spots) & set(b.spots) if alike else ():
        for k, (p, q) in enumerate(((a, b), (b, a))):
            both = q.tone[name][1]
            x, y = np.minimum((p.spots[name][0] / 12).astype(int), np.array(both.shape[::-1]) - 1).T
            count[k] += both[y, x].sum()
    return min(40, len(same(a, b, TIMES, .14 * LONG))) - .05 * alike * min(count) - 120 * max(0., differ(a, b) - .2)


def chosen(flats):
    """One guess for each photo so that the photos agree most on what they show. (guess per photo, the count table)"""
    n = len(flats)
    table = {}
    for i in range(n):
        for j in range(i + 1, n):
            table[i, j] = np.array([[agreement(a, b) for b in flats[j]] for a in flats[i]])
    if n == 2:
        score = table[0, 1] + 20 * np.array([f.share for f in flats[0]])[:, None] + 20 * np.array([f.share for f in flats[1]])
        return list(np.unravel_index(score.argmax(), score.shape)), table
    from itertools import product
    best, pick = -np.inf, [0] * n
    for start in product(range(min(4, max(len(f) for f in flats))), repeat=min(n, 2)):
        now = [min(s, len(f) - 1) for s, f in zip(list(start) + [0] * n, flats)]
        for _ in range(6):
            old = list(now)
            for i in range(n):
                gain = [sum(table[min(i, j), max(i, j)][(q, now[j]) if i < j else (now[j], q)] for j in range(n) if j != i) + 20 * f.share for q, f in enumerate(flats[i])]
                now[i] = int(np.argmax(gain))
            if old == now:
                break
        worth = sum(t[now[i], now[j]] for (i, j), t in table.items()) + 20 * sum(f[q].share for f, q in zip(flats, now))
        if worth > best:
            best, pick = worth, now
    return pick, table


def ambiguous(flats, pick, table):
    """Near ties with substantially different directions or rolls need external evidence."""
    result = []
    for i, options in enumerate(flats):
        chosen_cam = options[pick[i]].cam
        score = 20 * np.array([f.share for f in options])
        for j, selected in enumerate(pick):
            if i < j:
                score += table[i, j][:, selected]
            elif i > j:
                score += table[j, i][selected, :]
        close = score >= score[pick[i]] - 2.5
        changed = [min(f.cam.back @ chosen_cam.back, f.cam.right @ chosen_cam.right) < np.cos(np.radians(35)) for f in options]
        result.append(bool(np.any(close & changed)))
    return result


TIMES = 5.


# --- everything together -----------------------------------------------------------------------------------------------------------

class Bend:
    """A soft change of the shape: moves of a 5 x 5 x 5 lattice around it, smooth in between."""

    def __init__(self, shape, n=5):
        low, high = shape.points.min(0), shape.points.max(0)
        pad = .05 * LONG
        self.low, self.step, self.n = low - pad, (high - low + 2 * pad) / (n - 1), n
        grid = np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing="ij"), -1).reshape(-1, 3)
        self.grid = self.low + grid * self.step
        index = np.arange(n ** 3).reshape(n, n, n)
        rows = []
        for axis in range(3):
            a = np.moveaxis(index, axis, 0)
            rows += [np.stack([a[:-2], a[1:-1], a[2:]], -1).reshape(-1, 3)]
        self.runs = np.concatenate(rows)

    def weights(self, points):
        """Sparse-like (rows of 8 lattice numbers, rows of 8 shares)"""
        q = np.clip((points - self.low) / self.step, 0, self.n - 1 - 1e-9)
        base, part = q.astype(int), q - q.astype(int)
        part = part * part * (3 - 2 * part) * .5 + part * .5
        ids, shares = [], []
        for c in np.ndindex(2, 2, 2):
            ids.append(((base[:, 0] + c[0]) * self.n + base[:, 1] + c[1]) * self.n + base[:, 2] + c[2])
            shares.append(np.prod([part[:, k] if c[k] else 1 - part[:, k] for k in range(3)], axis=0))
        return np.stack(ids, 1), np.stack(shares, 1)


def together(shape, cuts, vs, lens, matches, free_lens, rounds=6, fine=5, tie=.01):
    """All cameras, one lens and the bend of the shape from outlines and shared spots."""
    n = len(cuts)
    spots = [(i, j, np.array([r[0] for r in rows]), np.array([r[1] for r in rows])) for (i, j), rows in matches.items() if len(rows)]
    pix = [(i, j, cuts[i].camera(vs[i], lens).project(a)[0], cuts[j].camera(vs[j], lens).project(b)[0]) for i, j, a, b in spots]
    held = [(a + b) / 2 for _, _, a, b in spots]
    for k in range(rounds):
        bend = Bend(shape, fine)
        m = len(bend.grid)
        ring = []
        for i, cut in enumerate(cuts):
            points, px, _ = rim(shape, cut, cut.camera(vs[i], lens))
            mine, its = pairs(cut, points, px, cut.side * max(.025, .08 * .7 ** k))
            ring.append((cut.ring[mine], cut.ring_out[mine], points[its], *bend.weights(points[its]), cut.side))
        # the places of the spots: first the middle of what both cameras say, later where the rays meet
        unknown = np.concatenate([np.array(vs).ravel(), [lens], np.zeros(3 * m)])
        counts = [len(h) for h in held]
        places = np.concatenate(held) if held else np.zeros((0, 3))
        x0 = np.concatenate([unknown, places.ravel()])
        at = len(unknown)
        ids, shares = bend.weights(places) if len(places) else (None, None)
        normal = surface_normals(shape, places) if len(places) else None
        foot = normal[1] if normal else None

        def off(x):
            cams = [cuts[i].camera(x[6 * i:6 * i + 6], x[6 * n]) for i in range(n)]
            moves, spot = x[6 * n + 1:at].reshape(m, 3), x[at:].reshape(-1, 3)
            out = []
            for cam, (q, w, p, a, s, side) in zip(cams, ring):
                d = (cam.project(p + (moves[a] * s[..., None]).sum(1))[0] - q) * w
                out.append(soft(d.sum(1) / (.006 * side)) * (200 / max(len(q), 1)) ** .5)
            start = 0
            for (i, j, a, b), c in zip(pix, counts):
                here = spot[start:start + c]
                for cam, seen, c_ in ((cams[i], a, cuts[i]), (cams[j], b, cuts[j])):
                    out.append(soft((cam.project(here)[0] - seen).ravel() / (.003 * c_.side)))
                start += c
            if len(spot):
                base = foot + (moves[ids] * shares[..., None]).sum(1)
                out.append(soft(((spot - base) * normal[0]).sum(1) / (tie * LONG)))
                out.append(((spot - base)).ravel() / (.3 * LONG))
            r = bend.runs
            out.append(((moves[r[:, 0]] - 2 * moves[r[:, 1]] + moves[r[:, 2]]) / (.006 * LONG * (5 / fine) ** 1.5)).ravel())
            out.append(moves.ravel() / (.08 * LONG))
            out.append([(x[6 * n] - lens_first) / (.35 if free_lens else 1e-4)])
            return np.concatenate([np.ravel(o) for o in out])
        lens_first = LENS_GUESS
        pattern = jac_pattern(off, x0, n, m, ring, pix, counts, ids, bend)
        scale = np.concatenate([np.tile((3, 3, 3, .03, 5, 5), n), [.1], np.full(3 * m, 1.), np.full(len(places) * 3, 1.)])
        low, high = np.full(len(x0), -np.inf), np.full(len(x0), np.inf)
        low[6 * n], high[6 * n] = .15, 2.6
        found = least_squares(off, x0, jac_sparsity=pattern, x_scale=scale, bounds=(low, high), max_nfev=12, method="trf")
        x = found.x
        vs, lens = [x[6 * i:6 * i + 6] for i in range(n)], float(x[6 * n])
        moves = x[6 * n + 1:at].reshape(m, 3)
        a, s = bend.weights(shape.points)
        shape.points = shape.points + (moves[a] * s[..., None]).sum(1)
        start = 0
        for q, c in enumerate(counts):
            held[q] = x[at + 3 * start:at + 3 * (start + c)].reshape(-1, 3)
            start += c
    return vs, lens, pix, held


def soft(r):
    """Large misses count less."""
    return np.sign(r) * np.sqrt(2 * (np.sqrt(1 + r * r) - 1))


def surface_normals(shape, places):
    """(normal, nearest place) on the shape for each place"""
    from scipy.spatial import cKDTree
    dots, way = shape.dots(), shape.normals()[shape.on]
    _, at = cKDTree(dots).query(places)
    n = way[at]
    return n, places - ((places - dots[at]) * n).sum(1)[:, None] * n


def jac_pattern(off, x0, n, m, ring, pix, counts, ids, bend):
    """Which numbers each miss hangs on."""
    rows, cols, line = [], [], 0
    lens, first, at = 6 * n, 6 * n + 1, 6 * n + 1 + 3 * m

    def put(r, c):
        rows.append(np.ravel(r)), cols.append(np.ravel(c))
    for i, (q, _, _, a, _, _) in enumerate(ring):
        r = np.arange(len(q)) + line
        for c in (*range(6 * i, 6 * i + 6), lens):
            put(r, np.full(len(r), c))
        for axis in range(3):
            put(np.repeat(r, 8), first + 3 * a.ravel() + axis)
        line += len(q)
    start = 0
    for (i, j, a, _), c in zip(pix, counts):
        for cam in (i, j):
            r = np.arange(2 * c) + line
            for col in (*range(6 * cam, 6 * cam + 6), lens):
                put(r, np.full(len(r), col))
            for axis in range(3):
                put(r, at + 3 * (start + np.arange(2 * c) // 2) + axis)
            line += 2 * c
        start += c
    if start:
        r = np.arange(start) + line
        for axis in range(3):
            put(r, at + 3 * np.arange(start) + axis)
            put(np.repeat(r, 8), first + 3 * ids.ravel() + axis)
        line += start
        r = np.arange(3 * start) + line
        for axis in range(3):
            put(r, at + np.arange(3 * start))
            put(np.repeat(r, 8), first + 3 * np.repeat(ids, 3, axis=0).ravel() + np.repeat(np.tile(np.arange(3), start), 8))
        line += 3 * start
    runs = bend.runs
    r = np.arange(3 * len(runs)) + line
    for c in range(3):
        put(r, first + 3 * np.repeat(runs[:, c], 3) + np.tile(np.arange(3), len(runs)))
    line += len(r)
    put(np.arange(3 * m) + line, first + np.arange(3 * m))
    line += 3 * m
    put([line], [lens])
    line += 1
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    return coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(line, len(x0))).tocsr()


LENS_GUESS = 2 * np.tan(np.radians(66) / 2)         # a phone's main lens over the longer side of the photo


def posed(shape, cut, lens):
    """The different ways a photo may look at the shape, best outline first: [(overlap, camera numbers)]"""
    def apart(rows, degrees):
        out = []
        for share, v in sorted(rows, key=lambda r: -r[0]):
            r, u, b = turned(v[0], v[1])
            frame = np.array([np.cos(np.radians(v[2])) * r + np.sin(np.radians(v[2])) * u, b])
            if all((frame * f).sum(1).min() < np.cos(np.radians(degrees)) for f, _ in out):
                out.append((frame, (share, v)))
        return [q for _, q in out]
    rows = apart([settle(shape, cut, v, lens, 0, 5) for v in guesses(shape, cut, lens)], 12)
    rows = [r for r in rows if r[0] > rows[0][0] - .15][:5]
    # an outline looks nearly alike from the other side: every guess also turned half round about each axis of the shape
    rows = apart(rows + [settle(shape, cut, centred(shape, cut, half_turn(v, axis), lens), lens, 3, 7) for _, v in rows for axis in range(3)], 12)
    rows = [r for r in rows if r[0] > rows[0][0] - .15][:12]
    rows = apart([max((share, v), settle(shape, cut, v, lens, 6), key=lambda r: r[0]) for share, v in rows], 8)
    return [r for r in rows if r[0] > rows[0][0] - .12]


def half_turn(v, axis):
    """The camera numbers after the shape was turned by 180 degrees about one of its axes."""
    r, u, b = turned(v[0], v[1])
    c, s = np.cos(np.radians(v[2])), np.sin(np.radians(v[2]))
    flip = np.where(np.arange(3) == axis, 1., -1.)
    right, back = (c * r + s * u) * flip, b * flip
    pitch, yaw = np.degrees(np.arcsin(np.clip(back[2], -1, 1))), np.degrees(np.arctan2(back[0], -back[1]))
    r, u, _ = turned(yaw, pitch)
    return np.array([yaw, pitch, np.degrees(np.arctan2(right @ u, right @ r)), *v[3:]], float)


def centred(shape, cut, v, lens):
    """The same look with the middle of the shape's picture on the middle of the cutout."""
    v = v.copy()
    v[4:] += own_middle(cut) - cut.camera(v, lens).project(shape.dots()[::3])[0].mean(0)
    return v


def seen_together(shape, cuts, guess, lens):
    """One guess per photo by what the photos show, and the spots they share: (numbers per photo, {(i, j): spots}, count table)"""
    sides = sides_of(shape, TIMES)
    made_flat = iter(beside(Flat, [(shape, sides, cut, share, v, lens) for cut, rows in zip(cuts, guess) for share, v in rows]))
    flats = [[next(made_flat) for _ in rows] for rows in guess]
    pick, table = chosen(flats)
    best = [f[q] for f, q in zip(flats, pick)]
    n = len(cuts)
    shared = {(i, j): same(best[i], best[j], TIMES, .14 * LONG) for i in range(n) for j in range(i + 1, n)}
    return [b.v for b in best], shared, ambiguous(flats, pick, table)


def again(shape, cuts, vs, lens, reach):
    """The shared spots once more, now that the cameras are nearly right."""
    sides = sides_of(shape, TIMES)
    flats = beside(Flat, [(shape, sides, c, 0, v, lens) for c, v in zip(cuts, vs)])
    return {(i, j): same(flats[i], flats[j], TIMES, reach) for i in range(len(cuts)) for j in range(i + 1, len(cuts))}


def trim(shape, cuts, vs, lens, rounds=12):
    """Pull in what stands out of the object in any photo. A shadow taken for the object in one photo leaves a spur on the shape, and a
    photo from another side shows that nothing is there. Gives the share of the surface that was moved by more than 1 % of the length."""
    from scipy.sparse import csr_matrix
    n, f = len(shape.points), shape.faces
    a, b = np.concatenate([f[:, 0], f[:, 1], f[:, 2], f[:, 1], f[:, 2], f[:, 0]]), np.concatenate([f[:, 1], f[:, 2], f[:, 0], f[:, 0], f[:, 1], f[:, 2]])
    near = csr_matrix((np.ones(len(a)), (a, b)), shape=(n, n))
    near.data[:] = 1
    count = np.maximum(np.asarray(near.sum(1)).ravel(), 1)
    first, points = shape.points.copy(), shape.points.copy()
    views = [(c, c.camera(v, lens), ndimage.gaussian_filter(c.far, 1.)) for c, v in zip(cuts, vs)]
    slopes = [np.gradient(far) for _, _, far in views]
    for _ in range(rounds):
        moved = np.zeros(n, bool)
        for (c, cam, far), (down, right) in zip(views, slopes):
            px = cam.project(points)[0] - c.box[:2] - .5
            at = [px[:, 1], px[:, 0]]
            short = -ndimage.map_coordinates(far, at, order=1, mode="nearest") - .004 * c.side
            visible = ndimage.map_coordinates(c.hidden, at, order=0, mode="nearest") == 0
            out = (short > 0) & (px > 1).all(1) & (px < np.array(far.shape[::-1]) - 2).all(1) & visible
            if not out.any():
                continue
            at = [q[out] for q in at]
            way = np.stack([ndimage.map_coordinates(right, at, order=1), ndimage.map_coordinates(down, at, order=1)], 1)
            way /= np.maximum(np.linalg.norm(way, axis=1), 1e-3)[:, None]
            size = cam.scale * cam.distance / np.maximum(cam.distance - (points[out] - cam.at) @ cam.back, 1e-6)
            step = way * (short[out] / size)[:, None]
            points[out] += step[:, :1] * cam.right - step[:, 1:] * cam.up
            moved |= out
        if not moved.any():
            break
        calm = near @ points / count[:, None]
        points[moved] = .7 * points[moved] + .3 * calm[moved]
    shape.points = points
    return float((np.linalg.norm(points - first, axis=1) > .01 * LONG).mean())


def linked_group(n, shared):
    """(the largest group of photos tied by shared spots, the others)"""
    group = {i: {i} for i in range(n)}
    for (i, j), rows in shared.items():
        if len(rows) >= 8 and group[i] is not group[j]:
            both = group[i] | group[j]
            for k in both:
                group[k] = both
    best = sorted(max(group.values(), key=len))
    return best, [i for i in range(n) if i not in best]


def rigid_fit(shape, cuts, say):
    """Fit a fixed generated body with outlines and matching appearance features."""
    guesses = beside(posed, [(shape, c, LENS_GUESS) for c in cuts])
    vs, linked, doubt = seen_together(shape, cuts, guesses, LENS_GUESS)
    lens = LENS_GUESS
    for reach in (.10, .06, .035):
        links = again(shape, cuts, vs, lens, reach * LONG)
        evidence = [[] for _ in cuts]
        for (i, j), matches in links.items():
            if len(matches) < 5:
                continue
            a, b = [np.array([row[k] for row in matches]) for k in (0, 1)]
            middle = (a + b) / 2
            for k, surface in ((i, a), (j, b)):
                pix = cuts[k].camera(vs[k], lens).project(surface)[0]
                evidence[k].append((middle, pix))
        rings = []
        for cut, view in zip(cuts, vs):
            points, px, _ = rim(shape, cut, cut.camera(view, lens))
            mine, its = pairs(cut, points, px, .1 * cut.side)
            rings.append((points[its], cut.ring[mine], cut.ring_out[mine]))
        if not any(len(r[0]) for r in rings):
            break

        def residual(params):
            out = []
            for i, (cut, (p, observed, normal)) in enumerate(zip(cuts, rings)):
                cam = cut.camera(params[i*6:i*6+6], params[-1])
                delta = ((cam.project(p)[0] - observed) * normal).sum(1)
                out.append(delta / max(1., cut.side * .008))
                for surface, pix in evidence[i]:
                    out.append((cam.project(surface)[0] - pix).ravel() / max(1., cut.side * .012))
            # A single silhouette does not constrain focal length.
            out.append(np.array([(params[-1] - LENS_GUESS) / (.22 if any(evidence) else 1e-4)]))
            return np.concatenate(out)

        start = np.r_[np.asarray(vs).ravel(), lens]
        lo, hi = np.full_like(start, -np.inf), np.full_like(start, np.inf)
        lo[-1], hi[-1] = .22, 2.3
        varied = least_squares(residual, start, bounds=(lo, hi), loss="soft_l1", max_nfev=12,
                               x_scale=np.r_[np.tile([4,4,4,.04,5,5], len(cuts)), .1]).x
        vs, lens = varied[:-1].reshape(-1,6), float(varied[-1])
        linked = links
    linked = {k: v for k, v in linked.items() if len(v) >= 5}
    pix, held = [], []
    for (i, j), rows in linked.items():
        a, b = [np.array([row[k] for row in rows]) for k in (0, 1)]
        pix.append((i, j, cuts[i].camera(vs[i], lens).project(a)[0], cuts[j].camera(vs[j], lens).project(b)[0]))
        held.append((a + b) / 2)
    report = told_of(shape, cuts, vs, lens, linked, pix, held, say, doubt)
    for photo in report["photos"].values():
        photo["seed_fit_supported"] = not photo["provisional"]
        photo["provisional"] = True
    say.append("The fixed-body camera fits need an independent check. All remain provisional.")
    return vs, lens, report


def solved(shape, cuts, say, source=None):
    """(numbers per photo, lens, report). The shape is bent on the way."""
    guess = beside(posed, [(shape, c, LENS_GUESS) for c in cuts])
    if source is not None:                      # the picture model stands the shape up so that its own photo looks at the front
        front = np.array([np.array([1., 0, 0]), turned(0, 25)[2]])
        looks = [(np.stack([c.right, c.back]) * front).sum(1).min() for c in (cuts[source].camera(v, LENS_GUESS) for _, v in guess[source])]
        if max(looks) > .5:
            guess[source] = [g for g, k in zip(guess[source], looks) if k > .5]
    vs, shared, doubt = seen_together(shape, cuts, guess, LENS_GUESS)
    lens, linked, pix, held = LENS_GUESS, {}, [], []
    group, rest = linked_group(len(cuts), shared)
    if rest and len(group) > 1:                 # first the photos that share spots, they mend the shape; then the others on the better shape
        for reach in (None, .06):
            mine = [cuts[i] for i in group]
            some = again(shape, mine, [vs[i] for i in group], lens, reach * LONG) if reach else {(group.index(i), group.index(j)): v for (i, j), v in shared.items() if i in group and j in group}
            moved, lens, *_ = together(shape, mine, [vs[i] for i in group], lens, {k: v for k, v in some.items() if len(v) >= 5}, True, rounds=3)
            for i, v in zip(group, moved):
                vs[i] = v
        sides = sides_of(shape, TIMES)
        known = beside(Flat, [(shape, sides, cuts[i], 0, vs[i], lens) for i in group])
        for i, rows in zip(rest, beside(posed, [(shape, cuts[i], lens) for i in rest])):
            flats = beside(Flat, [(shape, sides, cuts[i], share, v, lens) for share, v in rows])
            vs[i] = max(flats, key=lambda f: 300 * f.share + sum(agreement(f, k) for k in known)).v
    for reach, fine in ((.1, 5), (.06, 5), (.03, 7), (.03, 9)):
        shared = again(shape, cuts, vs, lens, reach * LONG)
        linked = {k: v for k, v in shared.items() if len(v) >= 5}
        vs, lens, pix, held = together(shape, cuts, vs, lens, linked, bool(linked), rounds=3, fine=fine)
    for fine in (5, 7, 9):                      # now that the cameras are nearly right, places all over the surface instead of single spots
        if not (dense := all_over(shape, cuts, vs, lens)):
            break
        linked = {**linked, **dense}
        vs, lens, pix, held = together(shape, cuts, vs, lens, linked, True, rounds=2, fine=fine, tie=.03)
    if (share := trim(shape, cuts, vs, lens)) > .002:
        vs, lens, pix, held = together(shape, cuts, vs, lens, linked, bool(linked), rounds=2, fine=7)
        say.append(f"{share:.0%} of the rough shape stood out of the object in some photo and was pulled in.")
    measured = 0.
    for _ in range(3 if linked else 0):
        measured = max(measured, onto(shape, cuts, vs, lens, all_over(shape, cuts, vs, lens, 500)))
    if measured:
        say.append(f"{measured:.0%} of the surface was measured where two photos see the same pattern. The rest is the picture model's shape, bent to the outlines.")
    return vs, lens, told_of(shape, cuts, vs, lens, linked, pix, held, say, doubt)


def told_of(shape, cuts, vs, lens, linked, pix, held, say, doubt=None):
    """What came out, in words and numbers."""
    off, observed = [[] for _ in cuts], [[] for _ in cuts]
    for ((i, j), _), (_, _, a, b), p in zip(linked.items(), pix, held):
        for cam, seen in ((i, a), (j, b)):
            off[cam] += list(np.linalg.norm(cuts[cam].camera(vs[cam], lens).project(p)[0] - seen, axis=1))
            observed[cam].extend(seen.tolist())
    photos = {}
    cameras = [c.camera(v, lens) for c, v in zip(cuts, vs)]
    centre = (shape.points.min(0) + shape.points.max(0)) / 2
    rays = np.stack([c.at + c.back * c.distance - centre for c in cameras])
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    narrow = bool(np.min(rays @ rays.T) > np.cos(np.radians(5)))
    if narrow:
        say.append("The photos look from nearly the same place. Depth is provisional.")
    if doubt is None:
        doubt = [False for _ in cuts]
    for c, cam, o, seen, tied in zip(cuts, cameras, off, observed, doubt):
        share = rim(shape, c, cam)[2]
        positions = np.asarray(seen).reshape(-1, 2)
        sites = len(np.unique(np.floor(positions / max(3, .04 * c.side)), axis=0))
        weak = len(o) < 10 or sites < 6
        photos[c.name] = {"outline_overlap": round(float(share), 3), "shared_spots": len(o), "spots_off_px": round(float(np.median(o)), 2) if o else None,
                          "yaw": round((cam.yaw + 180) % 360 - 180, 1), "pitch": round(cam.pitch, 1), "roll": round((cam.roll + 180) % 360 - 180, 1),
                          "shared_sites": sites, "orientation_ambiguous": tied,
                          "provisional": bool(tied or c.clipped or share < .88 or weak or narrow)}
        if tied:
            say.append(f"{c.name} has another plausible direction or roll. That orientation remains provisional.")
        if c.clipped:
            say.append(f"{c.name} touches the frame and may be cropped. The clipped border has weaker support.")
        if share < .88:
            say.append(f"The shape does not fit {c.name} well (outline overlap {share:.2f}). Its camera remains provisional.")
        if weak:
            say.append(f"{c.name} has too few spread-out shared marks ({len(o)} readings in {sites} places). Its camera rests mostly on the outline.")
    angle = float(np.degrees(2 * np.arctan(lens / 2)))
    if len(cuts) < 2:
        say.insert(0, f"One photo says nothing about its lens and its depth. The lens is assumed at {angle:.0f}°, the depth and all unseen sides are the picture model's guess.")
    else:
        say.insert(0, f"{len(cuts)} photos through one lens of {angle:.1f}°, found without marks. Shared spots are {np.median(np.concatenate([o for o in off if o] or [[0.]])):.2f} px off.")
    shares, tied = [p["outline_overlap"] for p in photos.values()], sum(p["shared_spots"] >= 10 for p in photos.values())
    return {"photos": photos, "lens_degrees": round(angle, 1), "worth": round(float(np.mean(shares)) + .1 * tied / len(cuts), 4),
            "good": bool(min(shares) > .9 and tied >= .5 * len(cuts)), "links": {f"{cuts[i].name}-{cuts[j].name}": len(v) for (i, j), v in linked.items()}}


def merged(one, two, cuts):
    """Two rough shapes as one closed solid. Both know the same photos, so the second can be moved to where all photos see it alike."""
    from scipy.spatial.transform import Rotation
    a, va, la, report, _ = one
    b, vb, lb, _, _ = two
    dots = b.dots()[::20]
    seen = [c.camera(v, lb).project(dots)[0] for c, v in zip(cuts, vb)]
    cams = [c.camera(v, la) for c, v in zip(cuts, va)]
    axes = lambda cam: np.stack([cam.right, cam.up, cam.back])
    turns = Rotation.from_matrix([axes(x).T @ axes(c.camera(v, lb)) for x, c, v in zip(cams, cuts, vb)])
    first = turns[int(np.argmin([np.median((turns * q.inv()).magnitude()) for q in turns]))]

    def off(x):
        there = np.exp(x[6]) * (Rotation.from_rotvec(x[:3]) * first).apply(dots) + x[3:6]
        return np.concatenate([((cam.project(there)[0] - s) / c.side * 100).ravel() for cam, s, c in zip(cams, seen, cuts)])
    found = least_squares(off, np.zeros(7), x_scale=(.05, .05, .05, 3, 3, 3, .05), loss="soft_l1", max_nfev=60)
    if np.median(np.abs(off(found.x))) > 2.5:
        return None                             # the two do not see the photos alike: one of them is wrong
    x = found.x
    other = np.exp(x[6]) * (Rotation.from_rotvec(x[:3]) * first).apply(b.points) + x[3:6]
    here = Shape(a.points, a.faces)
    here.points, here.faces = solid(np.concatenate([a.points, other]), np.concatenate([a.faces, b.faces + len(a.points)]))
    here.spread()
    vs, lens, say, linked = [v.copy() for v in va], la, [], {}
    for reach, fine in ((.06, 5), (.03, 7), (.03, 9)):
        linked = {k: v for k, v in again(here, cuts, vs, lens, reach * LONG).items() if len(v) >= 5}
        vs, lens, pix, held = together(here, cuts, vs, lens, linked, bool(linked), rounds=2, fine=fine)
        trim(here, cuts, vs, lens)
    vs, lens, pix, held = together(here, cuts, vs, lens, linked, bool(linked), rounds=1, fine=9)
    told = told_of(here, cuts, vs, lens, linked, pix, held, say)
    return here, vs, lens, {**told, "from": report["from"] + two[3]["from"]}, say


def straight(shape, cams):
    """Turn shape and cameras so that the shape's flat sides look along the axes. A shape without such sides stays as it stands."""
    from scipy.optimize import minimize
    from scipy.spatial import cKDTree
    from scipy.spatial.transform import Rotation
    dots, way = shape.dots()[::3], shape.normals()[shape.on][::3]
    near = cKDTree(dots).query(dots, 40)[1]
    way = (way[near] * (np.einsum("ijk,ik->ij", way[near], way) > .5)[..., None]).sum(1)        # steps and dents averaged, edges kept
    way /= np.maximum(np.linalg.norm(way, axis=1), 1e-9)[:, None]

    def square(e):
        turn = Rotation.from_euler("zyx", e, degrees=True).as_matrix()
        return -np.mean(((way @ turn.T) ** 4).sum(1)) + 2e-5 * (e[1] ** 2 + e[2] ** 2)
    first = min(((z, y, x) for z in range(-42, 45, 6) for y in (-12, -6, 0, 6, 12) for x in (-12, -6, 0, 6, 12)), key=square)
    found = minimize(square, first, method="Nelder-Mead", options={"xatol": .02, "fatol": 1e-7, "maxiter": 400}).x
    if square(found) > square((0, 0, 0)) - .02 and square(found) > -.75:
        found = (0, 0, 0)
    turn = Rotation.from_euler("zyx", found, degrees=True).as_matrix()
    points = shape.points @ turn.T
    shift = (points.min(0) + points.max(0)) / 2
    shape.points = points - shift
    return [(turn @ c.back, turn @ c.right, turn @ c.up, turn @ c.at - shift, c) for c in cams]


def camera_of(back, right, up, at, old, times):
    """A Sight from its directions, all lengths `times` as large."""
    pitch = np.degrees(np.arcsin(np.clip(back[2], -1, 1)))
    yaw = np.degrees(np.arctan2(back[0], -back[1]))
    flat = Sight(yaw, pitch, 0, 1, (0, 0, 0), (0, 0))
    roll = np.degrees(np.arctan2(right @ flat.up, right @ flat.right))
    return Sight(yaw, pitch, roll, old.scale / times, at * times, old.pixel, old.distance * times, old.size)


def lids(full, width):
    """Flat covers over every pit narrower than `width` cells, seen from the six sides: one solid array per cover."""
    out = []
    w = max(3, int(width) | 1)
    for axis in range(3):
        for back in (False, True):
            block = np.moveaxis(full, axis, 0)
            block = block[::-1] if back else block
            n = len(block)
            height = np.where(block.any(0), n - block.argmax(0), 0)
            padded = np.pad(height, w)
            level = ndimage.grey_closing(padded, size=(w, w))[w:-w, w:-w]
            spots, count = ndimage.label(level > height + 1)
            for k, where in enumerate(ndimage.find_objects(spots), 1):
                mine = spots[where] == k
                if mine.sum() < 12:
                    continue
                cover = np.zeros(block.shape, bool)
                y, x = np.nonzero(mine)
                y, x = y + where[0].start, x + where[1].start
                z = n - level[y, x]
                for deep in (0, 1):
                    cover[np.minimum(z + deep, n - 1), y, x] = True
                out.append(np.moveaxis(cover[::-1] if back else cover, 0, axis))
    return out


def solid(points, faces, cells=112):
    """A closed skin around triangles that may be torn, doubled or open. Picture models build boxy things as thin shells with whole sides
    missing: those are closed with lids and filled. Slots and handles stay open, and so does a body that is solid already."""
    from skimage.measure import marching_cubes
    low, high = points.min(0), points.max(0)
    step = (high - low).max() / cells
    gap = 6
    size = np.ceil((high - low) / step).astype(int) + 2 * gap + 5
    a, b, c = (points[faces[:, i]] for i in range(3))
    many = np.maximum(1, np.ceil(np.max([np.linalg.norm(b - a, axis=1), np.linalg.norm(c - a, axis=1), np.linalg.norm(c - b, axis=1)], axis=0) / step * 2)).astype(int)
    full = np.zeros(size, bool)
    for n in np.unique(many):
        u, v = (q.ravel() / n for q in np.meshgrid(np.arange(n + 1), np.arange(n + 1)))
        u, v = u[u + v <= 1 + 1e-9], v[u + v <= 1 + 1e-9]
        f = many == n
        dots = (a[f][:, None] * (1 - u - v)[None, :, None] + b[f][:, None] * u[None, :, None] + c[f][:, None] * v[None, :, None]).reshape(-1, 3)
        full[tuple(np.round((dots - low) / step).astype(int).T + gap + 2)] = True
    thick = lambda body: ndimage.distance_transform_edt(body).max()
    near = ndimage.binary_closing(full, iterations=2)
    body = ndimage.binary_fill_holes(near) | full
    most = lids(near, .5 * cells)
    closed_body = ndimage.binary_fill_holes(near | np.any([w for w in most], axis=0)) if most else body
    if thick(closed_body) > 1.6 * thick(body):                  # a shell
        some = most
        for share in (.12, .2, .3, .4, .5):
            some = lids(near, share * cells)
            body = ndimage.binary_fill_holes(near | np.any(some, axis=0)) if some else body
            if thick(body) > .8 * thick(closed_body):
                break
        some, goal = sorted(some, key=np.count_nonzero), .9 * thick(body)
        kept = list(range(len(some)))
        for k in list(range(len(some)))[-24:]:                  # a large lid that the filling does not need covers a real hollow
            less = [some[q] for q in kept if q != k]
            tried = ndimage.binary_fill_holes(near | np.any(less, axis=0)) if less else ndimage.binary_fill_holes(near)
            if thick(tried) >= goal:
                kept, body = [q for q in kept if q != k], tried
    spots, count = ndimage.label(body, np.ones((3, 3, 3)))
    sizes = ndimage.sum_labels(body, spots, np.arange(1, count + 1))
    body = np.isin(spots, 1 + np.flatnonzero(sizes > .02 * sizes.max()))
    verts, tris, *_ = marching_cubes(ndimage.gaussian_filter(body.astype(float), .8), .5)
    import trimesh
    skin = trimesh.Trimesh(low + (verts - gap - 2) * step, tris[:, ::-1], process=False)
    trimesh.smoothing.filter_taubin(skin, iterations=12)           # the steps of the cells, without shrinking
    return np.asarray(skin.vertices), np.asarray(skin.faces)


def without_light(rows, ways, own, area, wide, alike, rounds=8):
    """What colour each place has when every photo's light is taken off. Without this a side in the shade, or one lit by a coloured floor,
    would pass for another material. In each photo the light is one smooth change with the direction a place faces, as the camera sees it
    (`ways`). Photos taken in one room share most of it, so a side that only one photo shows borrows its light from the others.
    `alike` says how strongly."""
    parts, n, m = [], len(rows), 9
    for k, (row, way) in enumerate(zip(rows, ways)):
        seen = np.isfinite(row[:, 0])
        if seen.sum() >= 50:
            x, y, z = way[seen].T
            parts.append((k, seen, np.column_stack([np.ones(len(x)), x, y, z, x * y, y * z, x * z, x * x - y * y, 3 * z * z - 1]),
                          row[seen] - own[seen], area[seen] / area[seen].sum()))
    trust, light = [np.ones(len(p[4])) for p in parts], None
    for r in range(rounds):                                     # the shared light first, then each photo's own change of it
        left = np.zeros((m * (n + 1), m * (n + 1)))
        right = np.zeros((m * (n + 1), 3))
        for (k, _, b, v, w), t in zip(parts, trust):
            g = b * (w * t / max((w * t).sum(), 1e-9))[:, None]
            here, full, side = slice(m * (k + 1), m * (k + 2)), g.T @ b, g.T @ v
            left[:m, :m] += full
            left[here, here] += full
            left[:m, here] += full
            left[here, :m] += full
            right[:m] += side
            right[here] += side
        hold = np.concatenate([[1e-6], np.full(m - 1, .01), np.full(m * n, alike)])
        light = np.linalg.solve(left + np.diag(hold), right)
        far = max(.25, wide * .75 ** r)
        trust = [1 / (1 + (np.abs(v - b @ (light[:m] + light[m * (k + 1):m * (k + 2)])).mean(1) / far) ** 2) for k, _, b, v, _ in parts]
    out = np.full_like(rows, np.nan)
    for k, seen, b, _, _ in parts:
        out[k, seen] = rows[k, seen] - b @ (light[:m] + light[m * (k + 1):m * (k + 2)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                         # a place no photo shows has no middle
        return np.nanquantile(out, .35, axis=0)                 # glare makes brighter, so lean to the darker ones


def kinds(pool, calm, most, least):
    """(number of the material of each place, their colours): a further material only where much surface is clearly another colour."""
    wide = lambda q: np.hstack([q.mean(-1, keepdims=True), 1.5 * (q - q.mean(-1, keepdims=True))])
    pool, own = wide(pool), wide(calm)
    middles = [np.median(pool, axis=0)]
    while len(middles) < most:
        off = np.min([np.linalg.norm(pool - m, axis=1) for m in middles], axis=0)
        if (off > .42).mean() < 2 * least:
            break
        start = pool[off > .42]
        core = start[np.argmax([(np.linalg.norm(start - q, axis=1) < .25).sum() for q in start[:400]])]
        middles.append(core)
        for _ in range(8):
            at = np.argmin([np.linalg.norm(pool - m, axis=1) for m in middles], axis=0)
            middles = [np.median(pool[at == k], axis=0) if (at == k).any() else m for k, m in enumerate(middles)]
    while len(middles) > 1:                                     # two that came out nearly alike are one
        gap = np.linalg.norm(np.array(middles)[:, None] - np.array(middles)[None], axis=2) + 9 * np.eye(len(middles))
        i, j = np.unravel_index(gap.argmin(), gap.shape)
        if gap[i, j] > .38:
            break
        at = np.argmin([np.linalg.norm(pool - m, axis=1) for m in middles], axis=0)
        middles[i] = np.median(pool[(at == i) | (at == j)], axis=0)
        del middles[j]
    label = np.argmin([np.linalg.norm(own - m, axis=1) for m in middles], axis=0)
    return label, [m[0] + m[1:] / 1.5 for m in middles]


def tones(shape, cuts, vs, lens, most=5, least=.012):
    """Which triangles belong to which material, by the colour all photos agree on: (number per triangle, colour per number). Print and
    small marks stay with the material around them."""
    a, b, c = (shape.points[shape.faces[:, i]] for i in range(3))
    middle, n = (a + b + c) / 3, shape.normals()
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    rows, ways = np.full((len(cuts), len(middle), 3), np.nan), []
    for k, (cut, v) in enumerate(zip(cuts, vs)):
        cam = cut.camera(v, lens)
        face = shape.near(cam, cut.box, cut.times)
        far = np.full(face.shape, np.inf)
        at, points, _ = shape.places(cam, cut.box, cut.times, face)
        far[at] = -((points - cam.at) @ cam.back)
        eye = cam.at + cam.back * cam.distance - middle
        px = (cam.project(middle)[0] - cut.box[:2]) * cut.times
        x, y = np.clip(np.floor(px).astype(int), 0, np.array(face.shape[::-1]) - 1).T
        seen = ((eye * n).sum(1) / np.linalg.norm(eye, axis=1) > .3) & (-((middle - cam.at) @ cam.back) < far[y, x] + .015 * LONG)
        small = ndimage.zoom(cut.rgb.astype(np.float32), (face.shape[0] / cut.rgb.shape[0], face.shape[1] / cut.rgb.shape[1], 1), order=1)
        value = np.log(ndimage.median_filter(small, (5, 5, 1))[y, x] + 12)
        rows[k, seen] = value[seen]
        ways.append(np.column_stack([n @ cam.right, n @ cam.up, n @ cam.back]))
    weight = area * np.isfinite(rows[..., 0]).any(0)
    rng = np.random.default_rng(17)
    from scipy.spatial import cKDTree
    beside_it = cKDTree(middle).query(middle, 16)[1]
    label, middles, value = np.zeros(len(middle), int), [np.zeros(3)], np.zeros((len(middle), 3))
    for turn in range(4):                                       # the light by direction first, then what colour is left, then the light again
        value = without_light(rows, ways, np.array(middles)[label], area, *((1.5, 10.) if turn == 0 else (.6, .3)))
        known = np.isfinite(value[:, 0])
        near = cKDTree(middle[known]).query(middle, 24)[1]
        calm = np.median(value[known][near], axis=1)            # print and specks go with what lies around them
        pool = calm[rng.choice(len(calm), 6000, p=weight / weight.sum())]
        label, middles = kinds(pool, calm, most, least)
        for _ in range(12):
            votes = np.stack([(label[beside_it] == k).sum(1) for k in range(len(middles))], 1)
            label = votes.argmax(1)
    import networkx
    import trimesh
    pairs_ = trimesh.Trimesh(shape.points, shape.faces, process=False).face_adjacency
    for _ in range(3):                                          # islands too small to be a part of their own join their surroundings
        graph = networkx.Graph()
        graph.add_nodes_from(range(len(label)))
        graph.add_edges_from(pairs_[label[pairs_[:, 0]] == label[pairs_[:, 1]]])
        for island in networkx.connected_components(graph):
            island = np.fromiter(island, int)
            if area[island].sum() < least * area.sum():
                inside_it = np.zeros(len(label), bool)
                inside_it[island] = True
                rim_ = pairs_[inside_it[pairs_[:, 0]] != inside_it[pairs_[:, 1]]]
                other = np.where(inside_it[rim_[:, 0]], rim_[:, 1], rim_[:, 0])
                if len(other):
                    label[island] = np.bincount(label[other]).argmax()
    _, label = np.unique(label, return_inverse=True)
    known = np.isfinite(value[:, 0])
    main = label == np.bincount(label, area).argmax()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        value = value + np.nanmedian(np.nanmedian(rows[:, main], axis=0) - value[main], axis=0)        # back to how bright the photos are
    colour = [np.exp(np.nanmedian(value[(label == k) & known], axis=0)) - 12 if ((label == k) & known).any() else np.full(3, 128.) for k in range(label.max() + 1)]
    return label, np.clip(colour, 0, 255)


def called(rgb):
    """A plain word for a colour."""
    import colorsys
    h, l, s = colorsys.rgb_to_hls(*(np.asarray(rgb) / 255))
    light = "black" if l < .1 else "dark" if l < .3 else "light" if l > .62 else "mid"
    if s < .16 or l < .1:
        return {"black": "black", "dark": "dark_grey", "light": "light_grey", "mid": "grey"}[light]
    hue = ("red", "orange", "yellow", "green", "teal", "blue", "purple", "pink", "red")[int((h * 360 + 15) // 45 if h * 360 > 50 else 0 if h * 360 < 15 else 1 if h * 360 < 42 else 2)]
    return (light + "_" if light != "mid" else "") + ("brown" if hue == "orange" and l < .45 else hue)


def length_known(text, shape, cams):
    """What the shape's unit is in mm, from a length known between two pixels."""
    try:
        name, a, b, mm = text.rsplit(":", 3)
        a, b, mm = [float(v) for v in a.split(",")], [float(v) for v in b.split(",")], float(mm)
        cam = cams[name]
    except (ValueError, KeyError):
        raise ValueError("write --known as PHOTO:X,Y:X,Y:MM, with one of these photos: " + ", ".join(cams)) from None
    if len(a) != 2 or len(b) != 2 or not np.isfinite([*a, *b, mm]).all() or mm <= 0 or a == b:
        raise ValueError("--known needs two different finite pixel positions and a positive length in mm")
    p = cam.on_faces([a, b], shape.points, shape.faces)
    if np.isnan(p).any():
        raise ValueError("--known: both pixels must lie on the object")
    span = np.linalg.norm(p[0] - p[1])
    if span <= 1e-9:
        raise ValueError("--known: the two pixels resolve to the same point on the shape")
    return mm / span


def run(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("photos", nargs="+")
    parser.add_argument("--out", required=True)
    parser.add_argument("--longest", type=float)
    parser.add_argument("--known")
    parser.add_argument("--shape")
    parser.add_argument("--cutouts", nargs="+", help="one per photo, in the same order")
    parser.add_argument("--hidden", nargs="+", help="one aligned occlusion map per photo")
    parser.add_argument("--rigid", action="store_true", help="fit cameras while holding the seed geometry fixed")
    parser.add_argument("--tries", type=int, default=3, help="from how many photos a rough shape is tried until one fits")
    parser.add_argument("--threads", type=int, default=1, help="how many photos are worked on at once")
    args = parser.parse_args(argv)
    global THREADS
    THREADS = max(1, args.threads)
    print(json.dumps(start(args.photos, args.out, args.longest, args.known, args.shape, args.cutouts, args.tries,
                           hidden=args.hidden, rigid=args.rigid)))


def start(files, out, longest=None, known=None, shape=None, cutouts=None, tries=3, *, hidden=None, rigid=False):
    import cv2
    import trimesh
    cv2.setNumThreads(1)                        # --threads says how much may run at once
    if not files:
        raise ValueError("give at least one photo")
    if len({Path(file).resolve() for file in files}) != len(files):
        raise ValueError("give different photos from different directions; the same file was listed twice")
    if longest is not None and (not np.isfinite(longest) or longest <= 0 or known):
        raise ValueError("give either a positive --longest length in mm or --known")
    if cutouts and len(cutouts) != len(files):
        raise ValueError("give one cutout per photo, in the same order")
    if hidden and len(hidden) != len(files):
        raise ValueError("give one occlusion map per photo, in the same order")
    if rigid and not shape:
        raise ValueError("a rigid camera fit needs an existing rough shape")
    out = Path(out)
    empty_folder(out)
    (out / "cut").mkdir()
    names, cuts, say = [], [], []
    same_sensor([photo_size(f) for f in files])
    for k, f in enumerate(files):
        image = open_photo(f)
        stem = name = Path(f).stem
        number = 2
        while name in names:
            name = f"{stem}_{number}"
            number += 1
        names.append(name)
        if cutouts:
            cut = open_photo(cutouts[k])
        elif image.mode in ("RGBA", "LA") and image.getchannel("A").getextrema()[0] < 128:
            cut = image
        else:
            place, image = inside(image.convert("RGB"), "photo"), None         # a queue may be long: hold no large picture
            cut, image = Image.open(made({"goal": "cutout", "input": place}, "start-cut", "cutout.png")), open_photo(f)
        if cut.size != image.size or ("A" not in cut.getbands() and "transparency" not in cut.info):
            raise ValueError(f"the cutout of {names[-1]} needs transparency and the upright photo's size")
        alpha = cut.convert("RGBA").getchannel("A")
        whole = image.convert("RGB")
        whole.putalpha(alpha)
        whole.save(out / "cut" / f"{names[-1]}.png")
        blocked = open_photo(hidden[k]).convert("L") if hidden and hidden[k] else None
        if blocked is not None:
            if blocked.size != image.size:
                raise ValueError(f"the occlusion map of {names[-1]} needs the upright photo's size")
            blocked.save(out / "cut" / f"{name}.hidden.png")
        cuts.append(Cut(names[-1], image.convert("RGB"), alpha, max(image.size), hidden=blocked))
        del image, cut, whole, alpha
    order = sorted(range(len(cuts)), key=lambda i: -cuts[i].mask.sum())

    def built(i):
        """The rough shape from photo i, with all photos placed around it."""
        if shape:
            source = Path(shape)
        else:
            with Image.open(out / "cut" / f"{names[i]}.png") as image:
                small = image.crop(tuple(int(v) for v in cuts[i].box))
            source = made({"goal": "reconstruct", "input": inside(small, "subject"), "material": "clay", "seed": 17}, "start-shape", "pass-01.glb")
        told, here = [], Shape.read(source)
        if rigid:
            vs, lens, report = rigid_fit(here, cuts, told)
        else:
            vs, lens, report = solved(here, cuts, told, None if shape else i)
        return here, vs, lens, {**report, "from": [names[i]] if not shape else [source.name]}, told
    best = None
    for i in order[:1 if shape else max(1, tries)]:
        now = built(i)
        if best is None or now[3]["worth"] > best[3]["worth"]:
            best = now
        if best[3]["good"]:
            break
    if not shape and best[3]["good"]:           # that shape is a guess on the side its photo does not show: one from the other side closes it
        mine = names.index(best[3]["from"][0])
        back = [c.camera(v, best[2]).back for c, v in zip(cuts, best[1])]
        other = min(range(len(cuts)), key=lambda i: back[i] @ back[mine])
        if back[other] @ back[mine] < .2 and (second := built(other))[3]["good"]:
            both = merged(best, second, cuts)
            if both and both[3]["worth"] > best[3]["worth"] - .02:
                best = both
    here, vs, lens, report, told = best
    say += told
    label, colours = tones(here, cuts, vs, lens)
    turned_cams = straight(here, [c.camera(v, lens) for c, v in zip(cuts, vs)])
    plain = {n: camera_of(*t, 1.) for n, t in zip(names, turned_cams)}
    size = np.ptp(here.points, axis=0)
    if longest:
        times = longest / size.max()
    elif known:
        times = length_known(known, here, plain)
    else:
        times = LONG / size.max()
        say.append("The size is not known: the greatest length counts as 100 mm. Give --longest or --known.")
    cams = {n: camera_of(*t, times) for n, t in zip(names, turned_cams)}
    points = here.points * times
    scene, parts = trimesh.Scene(), {}
    told_points = np.column_stack((points[:, 0], points[:, 2], -points[:, 1])) / 1000
    for k, colour in enumerate(colours):
        word, count = called(colour), 2
        while word in parts:
            word, count = f"{called(colour)}_{count}", count + 1
        parts[word] = {"is": called(colour).replace("_", " ") + " material"}
        piece = trimesh.Trimesh(told_points, here.faces[label == k], process=False)
        piece.remove_unreferenced_vertices()
        piece.visual = trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(baseColorFactor=[*(int(c) for c in colour), 255], metallicFactor=0., roughnessFactor=.6))
        scene.add_geometry(piece, node_name=word, geom_name=word)
    scene.export(out / "rough.glb")
    if len(parts) > 1:
        say.append(f"By colour the surface falls into {len(parts)} parts: {', '.join(parts)}. Rename them or say what they are in job.json.")
    records = [{"name": n, "image": f"cut/{n}.png", **cams[n].told(),
                "unanchored_axes": [], "provisional": report["photos"][n]["provisional"]} for n in names]
    if rigid:
        for row in records:
            row["seed_fit_supported"] = report["photos"][row["name"]]["seed_fit_supported"]
    (out / "views.json").write_text(json.dumps({"views": records}, indent=1) + "\n")
    job = {"views": "views.json", "shape": "rough.glb", "photos": {n: {"cutout": f"cut/{n}.png"} for n in names}, "parts": parts}
    if hidden:
        for name, path in zip(names, hidden):
            if path:
                job["photos"][name]["hidden"] = f"cut/{name}.hidden.png"
    (out / "job.json").write_text(json.dumps(job, indent=1) + "\n")
    board(points, here.faces, cuts, cams).save(out / "start.png")
    report.update(said=say, size_mm=[round(float(v), 2) for v in size * times], scale_known=bool(longest or known))
    (out / "start.json").write_text(json.dumps(report, indent=1) + "\n")
    return {"ok": True, "said": say, "size_mm": report["size_mm"], "lens_degrees": report["lens_degrees"], "photos": report["photos"],
            "files": [str(out / n) for n in ("job.json", "start.png", "rough.glb")], "next": f"photosheet.py {out / 'job.json'} --out SHEET"}


def board(points, faces, cuts, cams, high=420):
    """Each photo with the outline of the found shape in yellow."""
    from capabilities.retexture.raster import nearest_faces
    tiles = []
    for c in cuts:
        times = high / c.mask.shape[0]
        px, depth = cams[c.name].project(points)
        size = (int(c.mask.shape[1] * times), high)
        face = nearest_faces((px - c.box[:2]) * times, faces, depth, size)
        hit = np.asarray(face[0] if isinstance(face, tuple) else face).reshape(size[1], size[0]) >= 0
        image = np.asarray(Image.fromarray(c.rgb).resize(size, Image.LANCZOS)).copy()
        image[ndimage.binary_dilation(hit) & ~ndimage.binary_erosion(hit)] = (255, 220, 0)
        tiles.append(Image.fromarray(image))
    out = Image.new("RGB", (sum(t.width + 8 for t in tiles) - 8, high), (236, 236, 236))
    x = 0
    for t in tiles:
        out.paste(t, (x, 0))
        x += t.width + 8
    return out


def main(argv=None):
    try:
        run(argv)
        return 0
    except (ValueError, OSError) as e:
        print(json.dumps({"ok": False, "error": str(e)}))
        return 1


if __name__ == "__main__":
    sys.exit(main())
