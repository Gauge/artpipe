"""Fit the base to outlines from any number of angles, also where clothes hide part of the body.

Each view gives two masks: what is surely body (`seen`) and everything the figure covers (`figure`). Where both
end at the same line the body ends there. Where cloth lies between, the body has to stay inside the figure. With
`room` (metres of cloth and air at each pixel) and `trust` (0 to 1) the cloth also says where the body likely ends.
"""
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage, sparse
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

from . import body as bodymod
from . import dummy as dummymod
from . import build, raster

# Sliders that give a part its form. Lengths and thicknesses are proportions (see build.py).
SLIDERS = ("neck/neck-double-decr-incr", "torso/torso-vshape-decr-incr", "torso/measure-bust-circ-decr-incr",
           "torso/torso-muscle-dorsi-decr-incr", "stomach/stomach-pregnant-decr-incr", "stomach/stomach-tone-decr-incr",
           "hip/hip-waist-down-up", "buttocks/buttocks-volume-decr-incr", "arms/upperarm-shoulder-muscle-decr-incr",
           "arms/lowerarm-muscle-decr-incr", "hands/hand-fingers-diameter-decr-incr", "hands/hand-fingers-length-decr-incr",
           "legs/upperleg-fat-decr-incr")
MACROS = ("gender", "weight", "muscle")
# Pose angles in degrees: (joints, axis, sign on the right side).
POSE = {"arm down": ("upperarm", 2, -1), "arm forward": ("upperarm", 1, -1), "elbow": ("lowerarm", 1, -1),
        "elbow down": ("lowerarm", 2, -1), "leg out": ("thigh", 2, -1), "leg forward": ("thigh", 0, 1),
        "forearm turn": ("lowerarm", 0, 1), "wrist": ("hand", 2, -1), "wrist forward": ("hand", 1, -1),
        "finger curl": ("finger", 2, -1), "foot out": ("foot", 1, -1),
        "head forward": ("neck_01", 0, 1)}
POSE_START = (55., 0, -15., 0, 0, 0, 0, 0, 0, 15., 8., 0)
POSE_LOW = (-5, -30, -80, -30, -10, -15, -90, -40, -30, -5, -10, -15)
POSE_HIGH = (88, 30, 5, 30, 25, 15, 90, 40, 30, 45, 40, 40)
POSE_SPREAD = (30, 8, 25, 8, 8, 6, 20, 12, 10, 10., 10., 10.)
# These wait until arms and trunk are in place: fingers far from their picture would curl to find it.
LATE = ("hands size", "finger curl", "forearm turn", "wrist", "wrist forward", "hands/")
# With marks the first rounds only place the joints: these are free then, thicknesses and outlines wait.
PLACES = (*[f"{s} length" for s in ("neck", "shoulders", "chest", "belly", "hips", "upper arms", "lower arms", "thighs", "lower legs")],
          "arm down", "elbow down", "leg out")
# What wide clothes hide follows its neighbours: the first size stays near the second (share it may differ).
TIES = (("lower legs girth", "thighs girth", .08), ("lower legs girth", "feet width", .08),
        ("upper arms girth", "lower arms girth", .15), ("hips depth", "hips width", .2), ("feet width", "feet length", .08))
# Forearms and hands move only these, never the trunk or the picture: a hand drawn elsewhere must not tilt the body.
ARMS = ("arm ", "elbow", "forearm", "wrist", "finger", "upper arms", "lower arms", "hands")
FINGERS = [f"{f}_0{k}" for f in ("index", "middle", "ring", "pinky") for k in (1, 2, 3)]
JOINTS = {"head": ("head",), "neck": ("neck",), "shoulders": ("clavicle",), "chest": ("spine_03", "spine_02"),
          "belly": ("spine_01",), "hips": ("pelvis",), "upper arms": ("upperarm",), "lower arms": ("lowerarm",),
          "hands": ("hand", "thumb", "index", "middle", "ring", "pinky"), "thighs": ("thigh",),
          "lower legs": ("calf",), "feet": ("foot", "ball")}
WORK = 640
CLEAR = 60  # outline points of a part, all views together, below which it counts as a guess


def turn(axis, degrees):
    a = np.radians(degrees)
    i, j = [(1, 2), (2, 0), (0, 1)][axis]
    r = np.eye(3)
    r[i, i] = r[j, j] = np.cos(a)
    r[j, i] = np.sin(a)
    r[i, j] = -r[j, i]
    return r


def rotate(points, yaw):
    """Camera axes: right, up, towards the camera. Yaw 90 shows the left side facing image left."""
    a = np.radians(yaw)
    return points @ np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]]).T


class Camera:
    """One pinhole camera for all angles: `near` is 1 / distance to the figure's axis (0 is orthographic), `height` in
    metres above the ground. The tilt follows from where the ground stands in a picture whose middle is the optical axis.
    Each view keeps a scale at the ground point on the axis and the place of that point."""

    def __init__(self, near=0.0, height=1.0):
        self.near, self.height = float(near), float(height)

    def tilt(self, scale, below):
        """Radians the camera looks down, when the ground point lies `below` pixels under the picture's middle."""
        if self.near < 1e-6:
            return 0.0
        far, down = np.hypot(1 / self.near, self.height), np.arctan(self.height * self.near)
        off = np.arctan(below / (scale * far))
        for _ in range(4):
            off = np.arctan(below / (scale * far * np.cos(off)))
        return float(down - off)

    def project(self, r, view, middle, slope=False):
        """Pixels of points given in camera axes (right, up, towards). view: scale, column, row of the ground point."""
        s, x, y = view
        if self.near < 1e-6:
            xy = np.stack([x + s * r[:, 0], y - s * r[:, 1]], 1)
            return (xy, np.tile(np.array([[s, 0, 0], [0, -s, 0]]), (len(r), 1, 1))) if slope else xy
        t = self.tilt(s, y - middle)
        c, k, d = np.cos(t), np.sin(t), 1 / self.near
        depth = (d - r[:, 2]) * c - (r[:, 1] - self.height) * k
        up = (r[:, 1] - self.height) * c + (d - r[:, 2]) * k
        first, low = d * c + self.height * k, d * k - self.height * c
        f = s * first
        xy = np.stack([x + f * r[:, 0] / depth, y - f * (up / depth - low / first)], 1)
        if not slope:
            return xy
        toward = np.array([0, -k, -c])
        across = f / depth[:, None] * np.array([1., 0, 0]) - (f * r[:, 0] / depth ** 2)[:, None] * toward
        rise = f / depth[:, None] * np.array([0, c, -k]) - (f * up / depth ** 2)[:, None] * toward
        return xy, np.stack([across, -rise], 1)

    def facing(self, r, normals):
        """How far each surface point turns to the camera: 0 is seen edge-on."""
        if self.near < 1e-6:
            return np.abs(normals[:, 2])
        to = np.array([0, self.height, 1 / self.near]) - r
        return np.abs((normals * to).sum(1) / np.linalg.norm(to, axis=1))


class View:
    """One angle, scaled to the working height, with the outline split into sure lines and mere limits."""

    def __init__(self, yaw, figure, seen=None, room=None, trust=None):
        figure = np.asarray(figure, bool)
        seen = figure if seen is None else np.asarray(seen, bool) & figure
        rows = np.flatnonzero(figure.any(1))
        if not len(rows):
            raise ValueError(f"The picture at {yaw} degrees shows no figure")
        self.yaw, self.shape, self.factor = float(yaw), figure.shape, WORK / figure.shape[0]
        size = (max(1, round(figure.shape[1] * self.factor)), WORK)
        shrink = [np.asarray(Image.fromarray((m * 255).astype(np.uint8)).resize(size, Image.BOX)) > 127
                  for m in (figure, seen)]
        self.figure, self.seen = shrink
        if not self.figure.any():
            raise ValueError(f"The figure at {yaw} degrees is too small after resizing. Crop closer around it.")
        self.line, self.normal = contour(self.figure)
        near = ndimage.distance_transform_edt(~self.seen)
        at = np.clip(self.line.astype(int), 0, [self.figure.shape[1] - 1, self.figure.shape[0] - 1])
        inner = np.clip((self.line - 2.5 * self.normal).astype(int), 0, [self.figure.shape[1] - 1, self.figure.shape[0] - 1])
        # A hem beside bare skin is no skin: what lies behind the line counts, not only what is near.
        self.sure = (near[at[:, 1], at[:, 0]] < 2.5) & (near[inner[:, 1], inner[:, 0]] < 1)
        self.room, self.trust = np.zeros(len(self.line)), np.where(self.sure, 1., 0.)
        for name, given in (("room", room), ("trust", trust)):
            if given is not None:
                small = np.asarray(Image.fromarray(given.astype(np.float32)).resize(size, Image.NEAREST))
                inside = self.line - 3 * self.normal
                at = np.clip(inside.astype(int), 0, [size[0] - 1, size[1] - 1])
                setattr(self, name, np.where(self.sure, getattr(self, name), small[at[:, 1], at[:, 0]]))
        self.tree = cKDTree(self.line)
        self.rows = np.flatnonzero(self.figure.any(1))[[0, -1]] + [0, 1]


def contour(mask):
    """Points on the outline of a mask at sub-pixel places, and their outward directions."""
    soft = ndimage.gaussian_filter(mask.astype(float), 1.2)
    edge = mask & ~ndimage.binary_erosion(mask)
    y, x = np.nonzero(edge)
    gy, gx = np.gradient(soft)
    n = -np.stack([gx[y, x], gy[y, x]], 1)
    length = np.linalg.norm(n, axis=1)
    keep = length > 1e-3
    n = n[keep] / length[keep, None]
    p = np.stack([x[keep] + .5, y[keep] + .5], 1)
    # The mask's border runs half a pixel outside the middle of its last pixels.
    return p + .5 * n, n


def silhouette(xy, quads, shape):
    im = Image.new("1", shape[::-1])
    draw = ImageDraw.Draw(im)
    for q in xy[quads]:
        draw.polygon([tuple(p) for p in q], fill=1)
    return np.asarray(im)


class Fit:
    def __init__(self, base, views, height, macro=None, shape=None, parts=dummymod.DUMMY, soles=0.0, hair=0.0, marks=(),
                 camera=None, find_camera=True, held=None):
        self.base, self.views, self.height = base, views, float(height)
        self.soles, self.hair = float(soles), float(hair)
        self.marks = list(marks)  # (view, joint, eye_l/r or tip_l/r, x, y in the picture, how exact in metres)
        self.smooth = dummymod.smoother(base, parts)
        self.quads, self.ids = self.smooth.local, self.smooth.ids
        self.macro = {"gender": .5, "weight": .5, "muscle": .5, "age": .6, **(macro or {})}
        self.shape = dict(shape or {})
        self.sliders = [s for s in SLIDERS if s in base.categories]
        self.names = [*MACROS, *self.sliders, *build.NAMES, *POSE]
        sections = len(build.NAMES)
        self.value = np.array([self.macro[m] for m in MACROS] + [self.shape.get(s, 0.) for s in self.sliders]
                              + [1.] * sections + [*POSE_START])
        low = [0.] * 3 + [-1 if "opposites" in base.categories[s][1] else 0 for s in self.sliders] + [.4] * sections + [*POSE_LOW]
        high = [1.] * (3 + len(self.sliders)) + [2.5] * sections + [*POSE_HIGH]
        self.low, self.high = np.array(low, float), np.array(high, float)
        # How far a value may usually lie from its start, and the step that measures its effect.
        self.spread = np.array([.35] * 3 + [.5] * len(self.sliders) + [.12] * sections + [*POSE_SPREAD])
        self.step = np.array([.1] * 3 + [.2] * len(self.sliders) + [.05] * sections + [3.] * len(POSE))
        for i, name in enumerate(self.names):  # held: start of a name -> how far such a value may usually go instead
            self.spread[i] = next((v for k, v in (held or {}).items() if name.startswith(k)), self.spread[i])
        self.start = self.value.copy()
        self.free = None
        self.lens = camera or Camera()
        self.find_camera = find_camera and self.lens.near > 0  # clothed drawings: measure it first, body and camera trade off
        self.camera = [self.first_camera(v) for v in views]
        self.first = [c.copy() for c in self.camera]
        self.lift = np.zeros(len(views))  # degrees each view's arms hang lower than the common pose
        self.yaw = np.zeros(len(views))  # degrees a drawing is turned further than it says
        self.arm = None
        weights = bodymod.limit(base.weights)[self.ids]
        owner = weights.argmax(1)
        label = np.array([next((i for i, keys in enumerate(JOINTS.values()) if n.startswith(keys)), -1)
                          for n in base.joint_names])
        self.part = label[owner]
        last = {s: [base.joint_names.index(f"{f}_03_{s}") for f in ("index", "middle", "ring", "pinky")] for s in "lr"}
        self.tips = {s: np.flatnonzero(np.isin(owner, j)) for s, j in last.items()}

    # ---- model -------------------------------------------------------------------------------
    def body(self, value):
        macro = {**self.macro, **dict(zip(MACROS, value))}
        n = len(MACROS)
        shape = {**self.shape, **{s: float(v) for s, v in zip(self.sliders, value[n:]) if s in self.shape or abs(v) > 1e-9}}
        scales = dict(zip(build.NAMES, value[n + len(self.sliders):]))
        return build.proportions(bodymod.Body(self.base, macro, shape, self.height), scales)

    def pose(self, body, value):
        local = {}
        for (name, axis, sign), v in zip(POSE.values(), value[-len(POSE):]):
            if name == "neck_01":  # the neck leans, the head stays upright
                neck, head = body.index[name], body.index["head"]
                local[neck], local[head] = turn(axis, v), turn(axis, -v)
                continue
            for side in "lr":
                down = -1 if name in ("upperarm", "lowerarm", "hand", "finger") and axis == 2 else 1
                angle = v * down * (1 if side == "l" else sign)
                for bone in (FINGERS if name == "finger" else [name]):
                    j = body.index[f"{bone}_{side}"]
                    local[j] = local.get(j, np.eye(3)) @ turn(axis, angle)
        for side in "lr":  # the soles stay flat on the ground whatever the legs do
            thigh, foot = body.index[f"thigh_{side}"], body.index[f"foot_{side}"]
            local[foot] = local[thigh].T @ local[foot]
        return local

    def points(self, value):
        body = self.body(value)
        verts, heads, _ = body.posed(self.pose(body, value))
        out = self.smooth(verts)[self.ids]
        low = out[:, 1].min()
        out[:, 1] -= low
        self.heads, self.last = heads - [0, low, 0], body
        self.spots = {f"eye_{s}": verts[np.unique(self.base.faces[f"helper-{s}-eye"][:, :, 0])].mean(0) - [0, low, 0] for s in "lr"}
        for s in "lr":  # the fingertip farthest from the elbow
            tips = out[self.tips[s]]
            self.spots[f"tip_{s}"] = tips[np.linalg.norm(tips - self.heads[body.index[f"lowerarm_{s}"]], axis=1).argmax()]
        return out if self.free is None else out + self.free

    def mark_points(self):
        return np.array([self.spots[m[1]] if m[1] in self.spots else self.heads[self.last.index[m[1]]] for m in self.marks]).reshape(-1, 3)

    def first_camera(self, view):
        top, bottom = view.rows
        scale = (bottom - top) / (self.height + self.soles + self.hair)
        rows = view.figure[int(top + .1 * (bottom - top)):int(top + .5 * (bottom - top))]
        mids = [(r.nonzero()[0][0] + r.nonzero()[0][-1] + 1) / 2 for r in rows if r.any()]
        view = np.array([scale, float(np.median(mids)), bottom - self.soles * scale])
        # Near things look larger: find scale and ground so that crown and the nearer sole meet the picture's rows.
        ends = np.array([[0, self.height + self.hair, 0], [0, -self.soles, .12]])
        for _ in range(8 if self.lens.near else 0):
            up, down = self.lens.project(ends, view, WORK / 2)[:, 1]
            view[0] *= (bottom - top) / (down - up)
            view[2] += bottom - self.lens.project(ends, view, WORK / 2)[1, 1]
        return view

    def project(self, points, i):
        return self.lens.project(self.seen_from(points, i), self.camera[i], WORK / 2)

    def seen_from(self, points, i):
        """Points in the camera axes of a view, with that drawing's arms."""
        if self.arm is not None and self.lift[i] and len(points) == len(self.arm):  # marks and parts come without
            points = points + np.radians(self.lift[i]) * self.arm
        return rotate(points, self.views[i].yaw + self.yaw[i])

    # ---- outline pairs -----------------------------------------------------------------------
    def pairs(self, points, i, reach):
        """Mesh points on the model's outline with the shift each needs, as (point, direction, pixels, sure)."""
        view = self.views[i]
        xy = self.project(points, i)
        sil = silhouette(xy, self.quads, view.figure.shape)
        line, normal = contour(sil)
        if not len(line):
            raise ValueError("The body lies outside the picture")
        # The mesh point that makes each piece of outline: near it and turned sideways to the camera.
        facing = self.lens.facing(self.seen_from(points, i), rotate(raster.normals(points, self.tris), view.yaw + self.yaw[i]))
        rim = np.flatnonzero(facing < .55)
        dist, near = cKDTree(xy[rim]).query(line)
        ok = dist < .015 * WORK
        line, normal, who = line[ok], normal[ok], rim[near[ok]]
        # Nearest target outline that faces the same way.
        dist, cand = view.tree.query(line, k=12, distance_upper_bound=reach)
        cand = np.where(np.isfinite(dist), cand, 0)
        cost = np.where(np.isfinite(dist), dist, np.inf) + 40 * ((view.normal[cand] * normal[:, None]).sum(2) < .5)
        best = cost.argmin(1)
        pick = cand[np.arange(len(line)), best]
        good = cost[np.arange(len(line)), best] < reach
        n = view.normal[pick]
        px = view.room * self.camera[i][0]
        gap = ((view.line[pick] - line) * n).sum(1) - px[pick]
        # Cloth pulls both ways as far as it is trusted; a body that comes out through it always goes back.
        out = -gap > .6 * px[pick]
        weight = np.where(view.sure[pick], 1., np.where(gap >= 0, view.trust[pick], np.where(out, 1., view.trust[pick])))
        good &= weight > 0
        first = [who[good], n[good], gap[good], view.sure[pick][good], weight[good]]
        # The other way round for what is seen: fingers and forearms that no body point is near to.
        aim = np.flatnonzero(view.trust >= .6)
        want = view.line[aim] - view.normal[aim] * px[aim, None]
        dist, cand = cKDTree(line).query(want, k=12, distance_upper_bound=reach)
        there = np.isfinite(dist)
        cand = np.where(there, cand, 0)
        cost = np.where(there, dist, np.inf) + 40 * ((normal[cand] * view.normal[aim][:, None]).sum(2) < .5)
        best = cost.argmin(1)
        pick, good = cand[np.arange(len(aim)), best], cost[np.arange(len(aim)), best] < reach
        gap = ((want - line[pick]) * view.normal[aim]).sum(1)
        back = [who[pick][good], view.normal[aim][good], gap[good], view.sure[aim][good], view.trust[aim][good]]
        return [np.concatenate(p) for p in zip(first, back)]

    def swing(self, points):
        """How each point moves per radian when both arms go down."""
        out = np.zeros_like(points)
        weights = self.last.weights[self.ids]
        for side, sign in (("l", 1), ("r", -1)):
            top = self.last.index[f"upperarm_{side}"]
            share = sum(weights[:, j] for j in self.chain(top))
            r = points - self.heads[top]
            out += share[:, None] * sign * np.stack([r[:, 1], -r[:, 0], 0 * r[:, 0]], 1)
        return out

    def chain(self, top):
        found = [top]
        for j, p in enumerate(self.last.parents):
            if p in found:
                found.append(j)
        return found

    # ---- solving -----------------------------------------------------------------------------
    def solve(self, rounds=20, tie=20.0):
        """Gauss-Newton over sliders, pose and one camera per view."""
        n = len(self.value)
        self.tris = raster.triangles(self.quads)
        placing = 5 if len(self.marks) > 7 else 0
        rounds += placing
        effect = drift = None
        self.course, best = [], None  # how far off each finished round is; the best one is kept, not the last
        for k in range(rounds):
            points = self.points(self.value)
            spots = self.mark_points()
            if k % 4 == 0:
                effect, drift = [], []
                for j in range(n):
                    d = self.nudge(j)
                    effect.append((self.points(self.value + d) - points) / d[j])
                    drift.append((self.mark_points() - spots) / d[j])
                effect, drift = np.stack(effect, 2), np.stack(drift, 2)
                self.points(self.value)
            if k in (0, placing):
                self.stand(points)
            late = max(k - placing, 0)
            reach = WORK * max(.05, .10 * .85 ** late)
            calm = WORK * max(.010, .05 * .88 ** late)  # far pairs count fully at first, later they are outliers
            self.arm = self.swing(points)
            others = np.array([not name.startswith(ARMS) for name in self.names] + [j != 3 for _ in self.views for j in range(5)] + [True, True])
            others = np.flatnonzero(others)
            wide = n + 5 * len(self.views)  # then the shared camera: 1 / distance, height
            total = np.zeros((wide + 2,) * 2)
            side = np.zeros(len(total))

            def rows(i, at, move, arm):
                """What one unit of every value does to projected points: (points, 2, values)."""
                c, yaw = n + 5 * i, self.views[i].yaw + self.yaw[i]
                r = rotate(at, yaw)
                xy, slope = self.lens.project(r, self.camera[i], WORK / 2, slope=True)
                out = np.zeros((len(at), 2, len(total)))
                turned = rotate(np.moveaxis(move, 1, 2).reshape(-1, 3), yaw).reshape(len(at), n, 3)
                out[:, :, :n] = np.einsum("pab,pnb->pan", slope, turned)
                out[:, :, c] = (xy - self.camera[i][1:]) / self.camera[i][0]
                out[:, 0, c + 1] = out[:, 1, c + 2] = 1
                out[:, :, c + 3] = np.einsum("pab,pb->pa", slope, rotate(arm, yaw)) * np.radians(1)
                spin = np.stack([-r[:, 2], 0 * r[:, 2], r[:, 0]], 1)
                out[:, :, c + 4] = np.einsum("pab,pb->pa", slope, spin) * np.radians(1)
                if self.lens.near:
                    for g, (dn, dh) in enumerate(((1e-3, 0), (0, 1e-2))):
                        other = Camera(self.lens.near + dn, self.lens.height + dh)
                        out[:, :, wide + g] = (other.project(r, self.camera[i], WORK / 2) - xy) / (dn + dh)
                return xy, out

            for i, view in enumerate(self.views):
                who, normal, gap, sure, trust = self.pairs(points, i, reach)
                _, change = rows(i, points[who] + np.radians(self.lift[i]) * self.arm[who], effect[who], self.arm[who])
                row = np.einsum("pa,pan->pn", normal, change)
                far = np.isin(self.part[who], [list(JOINTS).index(p) for p in ("lower arms", "hands")])
                row[np.ix_(far, others)] = 0
                w = 1 / (1 + (gap / calm) ** 2)
                # Head, trunk and legs outside the figure are never outliers, or the body could walk out of the picture.
                at = np.clip(self.project(points[who], i).astype(int), 0, [view.figure.shape[1] - 1, view.figure.shape[0] - 1])
                stay = (gap < 0) & ~far & ~view.figure[at[:, 1], at[:, 0]]
                w = np.where(stay, np.maximum(w, .25), w) * np.where(sure, 1, .7 * trust) * (.02 if k < placing else 1)
                if self.marks and k < rounds // 2:
                    w = w * (self.part[who] != list(JOINTS).index("hands"))
                total += (row * w[:, None]).T @ row
                side += (row * w[:, None]).T @ gap
            for (i, what, x, y, exact), at, move in zip(self.marks, spots, drift):
                xy, change = rows(i, at[None], move[None], np.zeros((1, 3)))
                for axis, goal in enumerate((x, y)):
                    row = change[0, axis]
                    if what.startswith("tip"):
                        row[others] = 0
                    # One mark counts like 200 outline points that are exact to 6 mm.
                    w = 200 * (.006 / exact) ** 2 * (0 if what.startswith("tip") and k < placing else 1)
                    total += w * np.outer(row, row)
                    side += w * row * (goal * self.views[i].factor - xy[0, axis])
            firm = np.array([tie * (.3 if name in build.NAMES else .1 if name in POSE else 1) for name in self.names])
            prior = np.r_[firm * 6 / self.spread ** 2, np.tile([60., .05, .5 if self.lens.near else 3., 6., 40.], len(self.views)),
                          *([200 / .1 ** 2, 200 / .4 ** 2] if self.find_camera and k >= placing else [1e9, 1e9])]
            if k < placing:
                prior[:n][[name not in PLACES for name in self.names]] = 1e7
            if k < rounds // 2:
                prior[:n][[name.startswith(LATE) for name in self.names]] = 1e7
            hold = np.diag(prior)
            pull = np.zeros(len(prior))
            for name, other, spread in TIES:
                a, b = self.names.index(name), self.names.index(other)
                w = 6 * tie / spread ** 2
                hold[[a, b], [a, b]] += w
                hold[[a, b], [b, a]] -= w
                pull[[a, b]] += w * (self.value[b] - self.value[a]) * np.array([1, -1])
            away = np.r_[self.start - self.value, *([f[0] - c[0], 0, f[2] - c[2], -a, -y] for f, c, a, y in
                                                        zip(self.first, self.camera, self.lift, self.yaw)),
                         .2 - self.lens.near, .75 * self.height - self.lens.height]
            if k < placing or not self.find_camera:
                away[-2:] = 0
            delta = np.linalg.solve(total + hold, side + pull + prior * away)
            self.value = np.clip(self.value + np.clip(delta[:n], -.7 * self.spread, .7 * self.spread), self.low, self.high)
            if self.find_camera:
                step = np.clip(delta[-2:], (-.03, -.2), (.03, .2))
                self.lens = Camera(np.clip(self.lens.near + step[0], .02, .6), np.clip(self.lens.height + step[1], -.5, 4))
                self.first = [np.r_[c[0], f[1], c[2]] for c, f in zip(map(self.first_camera, self.views), self.first)]
            for i in range(len(self.views)):
                self.camera[i] = self.camera[i] + delta[n + 5 * i:n + 5 * i + 3]
                self.lift[i] = np.clip(self.lift[i] + delta[n + 5 * i + 3], -8, 8)
                self.yaw[i] = np.clip(self.yaw[i] + delta[n + 5 * i + 4], -15, 15)
            if k >= rounds // 2:  # before that the late values are still held
                self.course.append(self.residual())
                if self.course[-1] == min(self.course):
                    best = self.value.copy(), self.lens, [c.copy() for c in self.camera], self.lift.copy(), self.yaw.copy()
        if best:
            self.value, self.lens, self.camera, self.lift, self.yaw = best
        points = self.points(self.value)
        self.arm = self.swing(points)
        return self

    def residual(self, calm=.02):
        """How far the body is off the outlines and marks, 0 to 1. A line with no partner counts in full."""
        points = self.points(self.value)
        self.arm = self.swing(points)
        off = count = 0.
        for i, view in enumerate(self.views):
            _, _, gap, sure, trust = self.pairs(points, i, .06 * WORK)
            weight = np.where(sure, 1, .7 * trust)
            off += (weight * gap ** 2 / (gap ** 2 + (calm * WORK) ** 2)).sum()
            count += weight.sum()
            sil = silhouette(self.project(points, i), self.quads, view.figure.shape)
            wrong = (sil & ~view.figure).sum() + (view.seen & ~sil).sum()
            off += wrong / (calm * WORK)
            count += wrong / (calm * WORK)
        spots = self.mark_points()
        for (i, what, x, y, exact), at in zip(self.marks, spots):
            gap = np.linalg.norm(np.array([x, y]) * self.views[i].factor - self.project(at[None], i)[0]) / self.camera[i][0]
            weight = 20 * min(1, .006 / exact)
            off += weight * gap ** 2 / (gap ** 2 + .05 ** 2)
            count += weight
        return float(off / max(count, 1))

    def stand(self, points):
        """Move each picture's axis so that head and trunk of the body stand where the figure's do."""
        for i, view in enumerate(self.views):
            sil = silhouette(self.project(points, i), self.quads, view.figure.shape)
            top, bottom = view.rows
            off = []
            for r in range(int(top + .06 * (bottom - top)), int(top + .45 * (bottom - top)), 4):
                if sil[r].any() and view.figure[r].any():
                    off.append(sum(np.flatnonzero(view.figure[r])[[0, -1]] - np.flatnonzero(sil[r])[[0, -1]]) / 2)
            if off:
                self.camera[i][1] += np.median(off)
                self.first[i] = self.camera[i].copy()

    def nudge(self, j):
        d = np.zeros(len(self.value))
        d[j] = self.step[j] if self.value[j] + self.step[j] <= self.high[j] else -self.step[j]
        return d

    def refine(self, rounds=6, stiffness=1.0):
        """Shift the mesh points smoothly onto the outlines; faces, loops and weights stay."""
        n = len(self.ids)
        self.free = np.zeros((n, 3))
        points = self.points(self.value)
        self.against = {k: v for k, v in self.conflicts(points).items() if list(JOINTS)[k[1]] in ("lower arms", "hands", "feet")}
        stiff, area = dummymod.cotangents(points, self.tris)
        bend = (stiff @ sparse.diags(1 / area) @ stiff)
        # Fingers are close together, an outline cannot tell which one it means: hands keep their form.
        hand = (self.part == list(JOINTS).index("hands")).astype(float)
        for _ in range(30):  # with a soft passage over the wrist
            hand = np.maximum(hand + .5 * (self.smooth.lap @ hand), self.part == list(JOINTS).index("hands"))
        firm = 30 * 1000 ** hand
        for k in range(rounds):
            now = points + self.free
            rows, cols, vals, rhs = [], [], [], []
            count = 0
            for i, view in enumerate(self.views):
                who, normal, gap, sure, trust = self.pairs(now, i, .04 * WORK)
                yaw = view.yaw + self.yaw[i]
                _, slope = self.lens.project(self.seen_from(now, i)[who], self.camera[i], WORK / 2, slope=True)
                way = np.einsum("pa,pab->pb", normal, slope) @ rotate(np.eye(3), yaw).T / self.camera[i][0]
                # Cloth and shoes never move single points of hands and feet, only what is seen of them does.
                small = np.isin(self.part[who], [list(JOINTS).index(p) for p in ("hands", "feet")]) & ~sure
                agree = np.array([(i, p) not in self.against for p in self.part[who]]) & ~small
                w = np.sqrt(agree * np.where(sure, 1, np.where(trust > .65, .3 * trust, 0)) / (1 + (gap / (max(.008, .02 * .8 ** k) * WORK)) ** 2))
                goal = gap / self.camera[i][0] + (way * self.free[who]).sum(1)
                at = count + np.arange(len(who))
                for axis in range(3):
                    rows.append(at)
                    cols.append(3 * who + axis)
                    vals.append(way[:, axis] * w)
                rhs.append(goal * w)
                count += len(who)
            a = sparse.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), (count, 3 * n)).tocsr()
            hold = sparse.kron(bend * (stiffness * 2e-4) + sparse.diags(area * firm), sparse.eye(3))
            left = (a.T @ a + hold).tocsc()
            self.free = spsolve(left, a.T @ np.concatenate(rhs)).reshape(-1, 3)
        return self

    def conflicts(self, points, limit=.02):
        """Parts that a drawing shows elsewhere than all the others together: (view, part) -> metres off."""
        found = {}
        for i, view in enumerate(self.views):
            who, _, gap, sure, _ = self.pairs(points, i, .06 * WORK)
            for p in np.unique(self.part[who[sure]]):
                off = np.abs(gap[sure & (self.part[who] == p)]) / self.camera[i][0]
                if len(off) > 8 and np.percentile(off, 75) > limit:
                    found[i, p] = round(float(np.percentile(off, 75)), 3)
        return found

    # ---- report ------------------------------------------------------------------------------
    def report(self):
        points = self.points(self.value)
        names = list(JOINTS)
        lines, cloth = np.zeros(len(names), int), np.zeros(len(names), int)
        views = []
        for i, view in enumerate(self.views):
            sil = silhouette(self.project(points, i), self.quads, view.figure.shape)
            hidden = view.figure & ~view.seen
            # Behind cloth neither filling nor leaving empty is an error.
            both = (sil & view.seen).sum()
            overlap = both / max((view.seen | (sil & ~hidden)).sum(), 1)
            views.append(dict(yaw=view.yaw, overlap=round(float(overlap), 4), arms=round(float(self.lift[i]), 1),
                              turned=round(float(self.yaw[i]), 1), covered=round(float(hidden.sum() / view.figure.sum()), 3)))
            who, _, _, sure, trust = self.pairs(points, i, .02 * WORK)
            for count, use in ((lines, sure), (cloth, ~sure & (trust >= .5))):
                part = self.part[who[use]]
                count += np.bincount(part[part >= 0], minlength=len(names))
        over = [v["overlap"] for v in views]
        return dict(views=views, mean_overlap=round(float(np.mean(over)), 4), worst_overlap=min(over),
                    values={k: round(float(v), 4) for k, v in zip(self.names, self.value)},
                    outline_points={k: int(c) for k, c in zip(names, lines)},
                    basis={k: "seen" if a >= CLEAR else "limited by cloth" if b >= CLEAR else "assumed"
                           for k, a, b in zip(names, lines, cloth)},
                    guessed=[k for k, c in zip(names, lines) if c < CLEAR])
