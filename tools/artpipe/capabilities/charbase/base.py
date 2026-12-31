"""CC0 MakeHuman hm08 base: shape targets, game-engine rig and weights.

Positions are glTF metres, +Y up, facing +Z, feet on y=0. The base mesh is in decimetres.
"""
import gzip
import io
import json
import tarfile
from functools import lru_cache

import numpy as np

import model_registry
from paths import runtime_path

PREFIX = "src/mpfb/data/"
SCALE = 0.1
RACES = ("african", "asian", "caucasian")
# MakeHuman macro parts: (value range, low name, high name).
MACRO = {
    "gender": [(0, 1, "female", "male")],
    "age": [(0, .1875, "baby", "child"), (.1875, .5, "child", "young"), (.5, 1, "young", "old")],
    "muscle": [(0, .5, "minmuscle", "averagemuscle"), (.5, 1, "averagemuscle", "maxmuscle")],
    "weight": [(0, .5, "minweight", "averageweight"), (.5, 1, "averageweight", "maxweight")],
    "height": [(0, .5, "minheight", None), (.5, 1, None, "maxheight")],
    "proportions": [(0, .5, "uncommonproportions", None), (.5, 1, None, "idealproportions")],
    "cupsize": [(0, .5, "mincup", "averagecup"), (.5, 1, "averagecup", "maxcup")],
    "firmness": [(0, .5, "minfirmness", "averagefirmness"), (.5, 1, "averagefirmness", "maxfirmness")],
}
MACRO_DEFAULTS = dict(gender=.5, age=.5, muscle=.5, weight=.5, height=.5, proportions=.5,
                      cupsize=.5, firmness=.5, african=1/3, asian=1/3, caucasian=1/3)


def archive():
    """The pinned source archive. Only its CC0 assets are read, its code never runs."""
    return runtime_path(model_registry.resolve("mpfb2")["components"][0]["path"])


class Assets:
    """Read members lazily from the pinned MPFB2 source archive without extracting code."""

    def __init__(self, archive):
        self.archive = archive
        self.files = {}
        with tarfile.open(archive, "r:gz") as tar:
            for member in tar:
                if not member.isfile():
                    continue
                name = member.name.split("/", 1)[1]
                if name.startswith(PREFIX) and not name.startswith(PREFIX + "targets/_images"):
                    rel = name[len(PREFIX):]
                    if rel.endswith((".json", ".obj", ".target.gz", ".gz")) and member.size < 40 << 20:
                        self.files[rel] = tar.extractfile(member).read()

    def text(self, rel):
        data = self.files[rel]
        return (gzip.decompress(data) if rel.endswith(".gz") else data).decode()

    def json(self, rel):
        return json.loads(self.text(rel))

    def has(self, rel):
        return rel in self.files


@lru_cache(maxsize=2)
def load(archive):
    return Base(Assets(archive))


def parse_obj(text):
    v, vt, groups, cur = [], [], {}, None
    for line in io.StringIO(text):
        if line.startswith("v "):
            v.append(line.split()[1:4])
        elif line.startswith("vt "):
            vt.append(line.split()[1:3])
        elif line.startswith("g "):
            cur = line.split()[1]
            groups.setdefault(cur, [])
        elif line.startswith("f "):
            groups[cur].append([[int(x) - 1 for x in p.split("/")[:2]] for p in line.split()[1:]])
    return np.array(v, float), np.array(vt, float), {k: np.array(f) for k, f in groups.items()}


class Base:
    def __init__(self, assets):
        self.assets = assets
        verts, self.uvs, faces = parse_obj(assets.text("3dobjs/base.obj"))
        self.rest = verts
        self.faces = faces  # group -> (F, 4, 2) [vertex, uv]
        self.cubes = {k: np.unique(f[:, :, 0]) for k, f in faces.items() if k.startswith("joint-")}
        self.rig = assets.json("rigs/standard/rig.game_engine.json")
        weights = assets.json("rigs/standard/weights.game_engine.json")["weights"]
        # Parents before children so poses compose in one pass.
        order, pending = [], list(self.rig)
        while pending:
            for name in list(pending):
                parent = self.rig[name]["parent"]
                if not parent or parent in order:
                    order.append(name)
                    pending.remove(name)
        self.joint_names = order
        index = {n: i for i, n in enumerate(self.joint_names)}
        self.weights = np.zeros((len(verts), len(index)), np.float32)
        for bone, rows in weights.items():
            rows = np.asarray(rows).reshape(-1, 2)
            self.weights[rows[:, 0].astype(int), index[bone]] = rows[:, 1]
        self.parents = [index[self.rig[n]["parent"]] if self.rig[n]["parent"] else -1
                        for n in self.joint_names]
        self.categories = {}
        for group, entry in assets.json("targets/target.json").items():
            for cat in entry["categories"]:
                self.categories[f"{group}/{cat['name']}"] = (group, cat)

    # ---- targets -----------------------------------------------------------------------------
    @lru_cache(maxsize=512)
    def target(self, rel):
        """Sparse (indices, deltas) in base units for a target path relative to targets/."""
        text = self.assets.text("targets/" + rel)
        rows = np.array([line.split()[:4] for line in text.splitlines()
                         if line.strip() and not line.startswith("#")], float).reshape(-1, 4)
        return rows[:, 0].astype(int), rows[:, 1:4]

    def macro_weights(self, macro):
        values = {**MACRO_DEFAULTS, **macro}
        races = np.array([values[r] for r in RACES], float)
        races = races / races.sum() if races.sum() > 0 else np.full(3, 1/3)

        def parts(name):
            v = float(np.clip(values[name], 0, 1))
            for lo, hi, low, high in MACRO[name]:
                if lo <= v <= hi:
                    t = (v - lo) / (hi - lo)
                    out = []
                    if low and 1 - t > 0:
                        out.append((low, 1 - t))
                    if high and t > 0:
                        out.append((high, t))
                    return out
            return []

        g, a, m, w = (parts(k) for k in ("gender", "age", "muscle", "weight"))
        found = {}
        for gn, gw in g:
            for an, aw in a:
                for ri, race in enumerate(RACES):
                    found[f"macrodetails/{race}-{gn}-{an}.target.gz"] = gw * aw * races[ri]
                for mn, mw in m:
                    for wn, ww in w:
                        base = f"{gn}-{an}-{mn}-{wn}"
                        k = gw * aw * mw * ww
                        found[f"macrodetails/universal-{base}.target.gz"] = k
                        for hn, hw in parts("height"):
                            found[f"macrodetails/height/{base}-{hn}.target.gz"] = k * hw
                        for pn, pw in parts("proportions"):
                            found[f"macrodetails/proportions/{base}-{pn}.target.gz"] = k * pw
                        for cn, cw in parts("cupsize"):
                            for fn, fw in parts("firmness"):
                                found[f"breast/{base}-{cn}-{fn}.target.gz"] = k * cw * fw
        return {k: v for k, v in found.items() if v > 1e-6 and self.assets.has("targets/" + k)}

    def modifier_weights(self, modifiers):
        """Bipolar category values in [-1, 1]; one value drives both sides of paired targets."""
        found = {}
        for key, value in modifiers.items():
            if key not in self.categories:
                raise ValueError(f"Unknown shape modifier {key}")
            group, cat = self.categories[key]
            value = float(value)
            if not -1 <= value <= 1:
                raise ValueError(f"Shape modifier {key} must be in [-1, 1]")
            names = []
            if "opposites" not in cat:
                if value < 0:
                    raise ValueError(f"Shape modifier {key} accepts only 0..1")
                names = cat["targets"]
            elif value:
                sides = ("left", "right") if cat["has_left_and_right"] else ("unsided",)
                names = [cat["opposites"][f"{'positive' if value > 0 else 'negative'}-{s}"]
                         for s in sides]
            for name in filter(None, names):
                rel = next((f"{g}/{name}.target.gz" for g in (group, "measure")
                            if self.assets.has(f"targets/{g}/{name}.target.gz")), None)
                if rel is None:
                    raise ValueError(f"Missing target file for {key}")
                found[rel] = abs(value)
        return found

    def shaped(self, macro, modifiers):
        verts = self.rest.copy()
        applied = {**self.macro_weights(macro), **self.modifier_weights(modifiers)}
        for rel, w in sorted(applied.items()):
            idx, d = self.target(rel)
            np.add.at(verts, idx, d * w)
        return verts, applied

    # ---- rig ---------------------------------------------------------------------------------
    def joints(self, verts):
        heads, tails = [], []
        for name in self.joint_names:
            row = self.rig[name]
            for spec, out in ((row["head"], heads), (row["tail"], tails)):
                if spec["strategy"] == "CUBE":
                    out.append(verts[self.cubes[spec["cube_name"]]].mean(0))
                elif spec["strategy"] == "MEAN":
                    out.append(verts[spec["vertex_indices"]].mean(0))
                else:
                    out.append(verts[spec["vertex_index"]])
        return np.array(heads), np.array(tails)


def to_metres(verts, ground):
    out = verts * SCALE
    out[..., 1] -= ground * SCALE
    return out


def rotation_between(a, b):
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(a @ b)
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3)
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k / (1 + c)


def pose(verts, heads, parents, weights, local):
    """Linear blend skinning with per-joint local rotations about each joint head.

    local maps joint index -> 3x3 rotation in the posed parent frame (identity rest axes).
    Returns posed vertices, posed joint heads and world rotations.
    """
    n = len(heads)
    rot = [np.eye(3)] * n
    pos = heads.copy()
    for j in range(n):
        p = parents[j]
        r = local.get(j, np.eye(3))
        if p < 0:
            rot[j] = r
            pos[j] = heads[j]
        else:
            rot[j] = rot[p] @ r
            pos[j] = pos[p] + rot[p] @ (heads[j] - heads[p])
    out = np.zeros_like(verts)
    for j in np.flatnonzero(weights.sum(0) > 0):
        w = weights[:, j]
        sel = w > 0
        out[sel] += w[sel, None] * ((verts[sel] - heads[j]) @ rot[j].T + pos[j])
    total = weights.sum(1)
    out[total == 0] = verts[total == 0]
    return out, pos, rot
