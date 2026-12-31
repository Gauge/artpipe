"""What every figure shares: the common mesh, its named regions, mirror partners and face sliders."""
from functools import cached_property, lru_cache
import json
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

from capabilities.charbase import base as basemesh
from capabilities.charbase import body as bodymod
from capabilities.charbase import dummy, raster

from .view import Camera, draw

POINTS = 13380  # the skin of the hm08 base: one closed surface
LAYOUT = "hm08-13380"
LOOSE = {"eye_l": "helper-l-eye", "eye_r": "helper-r-eye", "teeth_up": "helper-upper-teeth",
         "teeth_low": "helper-lower-teeth", "tongue": "helper-tongue"}
# Points of the 468 point face finder.
OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150,
        136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
LIDS = [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7,
        263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249]
BROWS = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46, 336, 296, 334, 293, 300, 276, 283, 282, 295, 285]
LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
INNER = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191]
FACE_PARTS = ("eyes", "nose", "mouth", "chin", "cheek", "forehead", "head", "ears", "eyebrows")
UNUSED = ("trans-in-out", "head-age", "head-angle", "forehead-nubian", "ears/", "eyebrows/eyebrows-angle")
PLAIN = dict(gender=.5, age=.6)


def inside(line, points):
    """Which points lie within a closed line."""
    a, b = line, np.roll(line, -1, 0)
    x, y = points[:, :1], points[:, 1:]
    rise = np.where(b[:, 1] == a[:, 1], 1., b[:, 1] - a[:, 1])
    hit = ((a[:, 1] > y) != (b[:, 1] > y)) & (x < (b[:, 0] - a[:, 0]) * (y - a[:, 1]) / rise + a[:, 0])
    return hit.sum(1) % 2 == 1


def affine(a, b):
    """Rows m, t with b = a @ m + t, least squares."""
    return np.linalg.lstsq(np.c_[a, np.ones(len(a))], b, rcond=None)[0]


class Common:
    def __init__(self, base):
        self.base = base
        self.quads = base.faces["body"][:, :, 0]
        self.tris = raster.triangles(self.quads)
        self.both = np.concatenate([self.tris, raster.triangles(np.roll(self.quads, 1, 1))])  # programs split either way
        self.rest = base.rest[:POINTS]
        self.weights = bodymod.limit(base.weights)[:POINTS]
        self.head = self.weights[:, base.joint_names.index("head")]
        self.mirror = cKDTree(self.rest).query(self.rest * [-1, 1, 1])[1]
        link = np.array(json.loads((Path(__file__).parent / "facelink.json").read_text()))
        self.mark = self.tris[link[:, 0].astype(int)]  # corners and shares of the skin under each face point
        self.share = np.c_[1 - link[:, 1:].sum(1), link[:, 1:]]
        self.marks = self.spots(self.rest)
        self.trust = np.ones(len(link))
        self.trust[OVAL], self.trust[INNER], self.trust[BROWS], self.trust[LIDS] = .25, .3, .03, 3

    def spots(self, points):
        return (points[self.mark] * self.share[..., None]).sum(1)

    def even(self, points):
        """Both sides alike."""
        return (points + points[self.mirror] * [-1, 1, 1]) / 2

    def even_joints(self, places):
        names, out = self.base.joint_names, places.copy()
        for j, n in enumerate(names):
            if n.endswith("_l"):
                r = names.index(n[:-1] + "r")
                out[j] = (places[j] + places[r] * [-1, 1, 1]) / 2
                out[r] = out[j] * [-1, 1, 1]
            elif not n.endswith("_r"):
                out[j, 0] = 0
        return out

    @cached_property
    def near(self):
        e = dummy.edges(self.quads)
        e = np.r_[e, e[:, ::-1]]
        return sparse.coo_matrix((np.ones(len(e)), e.T), (POINTS, POINTS)).tocsr()

    @cached_property
    def mean(self):
        return sparse.diags(1 / np.asarray(self.near.sum(1)).ravel()) @ self.near

    def loose(self, name):
        """Numbers of a loose piece's points in the base, and its quads counted from 0 (corner, uv)."""
        faces = self.base.faces[LOOSE[name]].copy()
        ids, local = np.unique(faces[:, :, 0], return_inverse=True)
        faces[:, :, 0] = local.reshape(-1, 4)
        return ids, faces

    @cached_property
    def lips(self):
        """Triangles of the visible lips."""
        centre = self.rest[self.tris].mean(1)
        return inside(self.marks[LIPS][:, :2], centre[:, :2]) & (centre[:, 2] > self.marks[LIPS, 2].min() - .12)

    @cached_property
    def regions(self):
        """Name of the part each skin point belongs to, the same for every figure."""
        name, v = np.full(POINTS, "skin", dtype="U12"), self.rest
        for side in "lr":
            ball = self.base.rest[self.loose("eye_" + side)[0]]
            off = np.linalg.norm(v - (ball.max(0) + ball.min(0)) / 2, axis=1)
            name[off < .66 * np.ptp(ball[:, 0])] = "lid_" + side
        plain, large = (self.base.shaped(PLAIN, s)[0][:POINTS] for s in ({}, {"ears/ear-wing-decr-incr": 1.}))
        ear = np.linalg.norm(large - plain, axis=1)
        ear = ear > .05 * ear.max()
        name[ear & (v[:, 0] > 0)], name[ear & (v[:, 0] < 0)] = "ear_l", "ear_r"
        # The pocket behind the lips: reached from its deepest point without crossing anything a look from outside shows.
        seen = np.zeros(POINTS, bool)
        for height, turn in ((.66, 0), (.60, 0), (.72, 0), (.66, 25), (.66, -25)):
            camera = Camera(dict(distance_m=5., height_m=height, picture_size=[1024, 1024], views={
                "0": dict(focal_pixels=16000, axis_column=512., tilt_down_degrees=0, turn=turn)}), 0)
            face = draw([(v * .1, self.tris, None)], camera, (0, 0, 1024, 1024), 1024)[1]
            seen[self.tris[np.unique(face[face >= 0])]] = True
        # Through the slit between the lips a look reaches the throat. That is still the inside.
        seen &= ~(inside(self.marks[LIPS][:, :2], v[:, :2]) & (v[:, 2] < self.marks[INNER, 2].min() - .05))
        deep = np.flatnonzero(inside(self.marks[LIPS][:, :2], v[:, :2]) & (v[:, 2] > .2) & ~seen)
        bag = np.zeros(POINTS, bool)
        bag[deep[v[deep, 2].argmin()]] = True
        while (more := bag | (~seen & (self.near @ bag > 0))).sum() > bag.sum():
            bag = more
        lip = np.zeros(POINTS, bool)
        lip[self.tris[self.lips]] = True
        upper = v[:, 1] >= self.marks[[13, 14], 1].mean()
        name[lip & upper], name[lip & ~upper] = "lip_up", "lip_low"
        name[bag] = "mouth_bag"
        return name

    @cached_property
    def lining(self):
        """1 for the inside of the mouth from behind the lips on: the one connected surface that looks at teeth and tongue."""
        ids = np.concatenate([self.loose(n)[0] for n in ("teeth_up", "teeth_low", "tongue")])
        low, high = self.base.rest[ids].min(0), self.base.rest[ids].max(0)
        edge = .35 * (high - low)
        own = ((self.rest > low - edge) & (self.rest < high + edge)).all(1)
        own &= (raster.normals(self.rest, self.tris) * ((low + high) / 2 - self.rest)).sum(1) > 0
        own &= ~np.isin(self.regions, ("lip_up", "lip_low"))
        inner = self.regions == "mouth_bag"
        while (more := inner | (own & (self.near @ inner > 0))).sum() > inner.sum():
            inner = more
        return inner.astype(float)

    @cached_property
    def sliders(self):
        """(names, moves) of every face slider in each direction, both sides alike."""
        start, _ = self.base.shaped(PLAIN, {})
        names, moves = [], []
        for key, (_, spec) in self.base.categories.items():
            if key.split("/")[0] not in FACE_PARTS or any(word in key for word in UNUSED):
                continue
            for way in (1., -1.) if "opposites" in spec else (1.,):
                move = self.even((self.base.shaped(PLAIN, {key: way})[0] - start)[:POINTS])
                if np.abs(move).max() > 1e-4:
                    names.append(key + "-+"[way > 0])
                    moves.append(move * self.head[:, None])
        return names, np.array(moves, np.float32)


@lru_cache(maxsize=1)
def common():
    return Common(basemesh.load(basemesh.archive()))
