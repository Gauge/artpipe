"""Posed, clothed people in five styles and simple shapes, both with exact point answers.

The body is the CC0 hm08 mesh skinned with its CC0 default rig weights (MPFB2). A pose turns bones about the body's own
axes; joints, fingertips and face points follow the bone that carries them, so their projections are the answer.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import tarfile

import numpy as np

STYLES = ("cel_anime", "painterly", "flat_vector", "pixel_art", "photoreal")
SIZE = (704, 960)
X, Y, Z = np.eye(3)

# pose -> (yaw, {bone: [(axis, degrees), ...]}). The rest pose is an A-pose; the left side is +x and the front +z.
POSES = {
    "a_pose": (0, {}),
    "t_pose": (0, {"upperarm01.L": [(Z, 42)], "upperarm01.R": [(Z, -42)]}),
    "arms_down": (0, {"upperarm01.L": [(Z, -32)], "upperarm01.R": [(Z, 32)]}),
    "wave": (15, {"upperarm01.L": [(Z, -30)], "upperarm01.R": [(Z, -65)], "lowerarm01.R": [(Z, -60)], "head": [(Z, 8)]}),
    "hands_on_hips": (0, {"upperarm01.L": [(Z, -5)], "lowerarm01.L": [(Z, -88)], "upperarm01.R": [(Z, 5)], "lowerarm01.R": [(Z, 88)]}),
    "arms_up": (-20, {"upperarm01.L": [(Z, 105)], "upperarm01.R": [(Z, -105)], "upperleg01.L": [(Z, 12)], "upperleg01.R": [(Z, -12)]}),
    "walk": (50, {"upperleg01.L": [(X, -28)], "upperleg01.R": [(X, 22)], "lowerleg01.R": [(X, 28)], "upperarm01.L": [(Z, -35), (X, 28)],
                  "upperarm01.R": [(Z, 35), (X, -28)], "lowerarm01.R": [(X, -35)]}),
    "run": (90, {"upperleg01.L": [(X, -65)], "lowerleg01.L": [(X, 70)], "upperleg01.R": [(X, 25)], "lowerleg01.R": [(X, 45)],
                 "upperarm01.L": [(Z, -38), (X, 45)], "lowerarm01.L": [(X, -80)], "upperarm01.R": [(Z, 38), (X, -40)], "lowerarm01.R": [(X, -80)]}),
    "sit": (40, {"upperleg01.L": [(X, -82)], "lowerleg01.L": [(X, 82)], "upperleg01.R": [(X, -82)], "lowerleg01.R": [(X, 82)],
                 "upperarm01.L": [(Z, -35), (X, -25)], "upperarm01.R": [(Z, 35), (X, -25)]}),
    "back": (180, {"upperarm01.L": [(Z, -25)], "upperarm01.R": [(Z, 20)], "upperleg01.L": [(Z, 8)]}),
}
CARRIER = {"shoulder": "upperarm01", "elbow": "lowerarm01", "wrist": "wrist", "hip": "upperleg01", "knee": "lowerleg01",
           "ankle": "foot", "heel": "foot", "big_toe": "toe1-2", "small_toe": "toe5-2"}
CLOTHES = (  # shirt, trousers, shoes, hair, skin
    ((196, 70, 60), (60, 70, 110), (70, 50, 40), (60, 40, 30), (232, 190, 160)),
    ((90, 150, 110), (110, 95, 80), (40, 40, 48), (205, 170, 95), (150, 100, 72)),
    ((235, 225, 205), (75, 85, 90), (150, 70, 45), (40, 38, 45), (205, 150, 115)),
)
BACKS = {"cel_anime": (214, 224, 230), "painterly": (150, 140, 120), "flat_vector": (240, 214, 150), "pixel_art": (176, 200, 220)}


def _turn(axis, degrees):
    a = math.radians(degrees)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(a) * k + (1 - math.cos(a)) * (k @ k)


class Body:
    """Rest mesh, rig and named points."""

    def __init__(self, mesh, archive):
        import mannequin

        self.mesh = mannequin.load(mesh)
        with tarfile.open(archive) as tar:
            def read(name):
                member = next(m for m in tar.getmembers() if m.name.endswith("standard/" + name))
                return json.load(tar.extractfile(member))
            rig, weights = read("rig.default.json"), read("weights.default.json")["weights"]
        self.parent = {}
        cubes = self._cubes(mesh)
        self.head = {}
        for name, row in rig.items():
            self.parent[name] = row["parent"] or None
            cube = (row["head"].get("cube_name") or "")
            self.head[name] = cubes.get(cube)
        self.bones = [b for b in rig if b in weights]
        n = len(self.mesh["verts"])
        self.weights = np.zeros((n, len(self.bones)), np.float32)
        for j, bone in enumerate(self.bones):
            rows = np.array(weights[bone])
            if len(rows):
                self.weights[rows[:, 0].astype(int), j] = rows[:, 1]
        self.weights /= np.maximum(self.weights.sum(1, keepdims=True), 1e-6)

    @staticmethod
    def _cubes(path):
        verts, groups, now = [], {}, None
        for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("v "):
                verts.append([float(v) for v in line.split()[1:4]])
            elif line.startswith("g "):
                now = line.split()[1]
            elif line.startswith("f ") and now and now.startswith("joint-"):
                groups.setdefault(now, set()).update(int(t.split("/")[0]) - 1 for t in line.split()[1:])
        verts = np.array(verts)
        return {k: verts[sorted(v)].mean(0) for k, v in groups.items()}

    def pose(self, turns, head_scale=1.0):
        """{bone: 3x4 matrix} for the given bone turns."""
        out = {}

        def matrix(bone):
            if bone in out:
                return out[bone]
            parent = matrix(self.parent[bone]) if self.parent[bone] else np.eye(4)
            local = np.eye(4)
            r = np.eye(3)
            for axis, degrees in turns.get(bone, ()):
                r = _turn(axis, degrees) @ r
            if bone == "head":
                r = r * head_scale
            pivot = self.head.get(bone)
            if pivot is not None:
                local[:3, :3], local[:3, 3] = r, pivot - r @ pivot
            out[bone] = parent @ local
            return out[bone]
        for bone in self.parent:
            matrix(bone)
        return out

    def points(self, matrices):
        """{name: xyz} of the posed joints, hands and face."""
        j, out = self.mesh["joints"], {}

        def put(name, p, bone):
            out[name] = (matrices[bone] @ np.append(p, 1))[:3]
        for name in ("nose", "l_eye", "r_eye", "l_ear", "r_ear"):
            put(name, j[name], "head")
        for s, side in (("l", "L"), ("r", "R")):
            for joint, bone in CARRIER.items():
                put(f"{s}_{joint}", j[f"{s}_{joint}"], f"{bone}.{side}")
            put(f"{s}_hand_wrist", j[f"{s}_hand"][0], f"wrist.{side}")
            for f, finger in enumerate(("thumb", "index", "middle", "ring", "pinky")):
                for k in range(4):
                    put(f"{s}_{finger}_{k + 1}", j[f"{s}_hand"][1 + 4 * f + k], f"finger{f + 1}-{min(k + 1, 3)}.{side}")
        return out


def _regions(body):
    """Per vertex 0 shirt, 1 trousers, 2 shoes, 3 hair, 4 skin."""
    top = np.array(body.bones)[body.weights.argmax(1)]
    v, eye = body.mesh["verts"], body.mesh["joints"]["l_eye"]
    waist = body.mesh["joints"]["l_hip"][1] + 0.9
    out = np.full(len(v), 4)
    for i, b in enumerate(top):
        if b.startswith(("spine", "clavicle", "shoulder", "breast", "upperarm", "lowerarm")):
            out[i] = 1 if b.startswith("spine") and v[i, 1] < waist else 0
        elif b.startswith(("upperleg", "lowerleg", "pelvis", "root")):
            out[i] = 1
        elif b.startswith(("foot", "toe")):
            out[i] = 2
    heads = np.array([not b.startswith(("spine", "clavicle", "shoulder", "breast", "upper", "lower", "pelvis", "root", "foot", "toe",
                                        "wrist", "finger", "metacarpal", "neck")) for b in top])
    hair = heads & ((v[:, 1] > eye[1] + 0.75) | ((v[:, 2] < eye[2] - 0.95) & (v[:, 1] > eye[1] - 0.9) & (np.abs(v[:, 0]) < 0.85)))
    out[hair] = 3
    return out


def figure(body, pose, style, *, seed=0, head_scale=1.0, backdrop=None):
    """(RGBA uint8, points {name: [x, y, visible]}, mask) of one posed person."""
    import cv2
    import mannequin

    rng = np.random.default_rng(seed)
    yaw, turns = POSES[pose]
    matrices = body.pose(turns, head_scale)
    v, tris = body.mesh["verts"], body.mesh["tris"]
    region = _regions(body)
    stack = np.stack([matrices[b] for b in body.bones])
    mix = np.einsum("vb,bij->vij", body.weights, stack)
    out = np.einsum("vij,vj->vi", mix, np.c_[v, np.ones(len(v))])[:, :3]

    def normals(p):
        n = np.zeros_like(p)
        face = np.cross(p[tris[:, 1]] - p[tris[:, 0]], p[tris[:, 2]] - p[tris[:, 0]])
        for k in range(3):
            np.add.at(n, tris[:, k], face)
        return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    out = out + normals(out) * np.array([0.14, 0.16, 0.12, 0.22, 0.0])[region][:, None]
    out = mannequin._rotate(out, yaw)
    pts = {k: mannequin._rotate(p, yaw) for k, p in body.points(matrices).items()}
    ss, (w, h) = 2, SIZE
    used = np.unique(tris)
    lo, hi = out[used].min(0), out[used].max(0)
    scale = ss * min(0.84 * h / (hi[1] - lo[1]), 0.88 * w / (hi[0] - lo[0]))
    mid = (lo + hi) / 2
    flat = lambda p: np.stack([ss * w / 2 + (p[..., 0] - mid[0]) * scale, ss * h / 2 - (p[..., 1] - mid[1]) * scale], -1)  # noqa: E731
    zbuf, tid = mannequin._raster(flat(out), out[:, 2], tris, ss * w, ss * h)
    mask = tid >= 0
    normal = normals(out)[tris].mean(1)
    light = np.array([-0.45, 0.6, 0.66])
    shade = np.zeros(mask.shape, np.float32)
    shade[mask] = np.clip(normal[tid[mask]] @ light, -0.2, 1)
    soft = cv2.GaussianBlur(shade, (0, 0), 3) / np.maximum(cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 3), 1e-3)
    part = np.full(mask.shape, -1)
    part[mask] = np.array([np.bincount(r).argmax() for r in region[tris]])[tid[mask]]
    colours = np.array(CLOTHES[seed % len(CLOTHES)], np.float32)
    base = np.zeros((*mask.shape, 3), np.float32)
    base[mask] = colours[part[mask]]
    # Face features sit on the skin where the head faces the camera.
    facing = _turn(Y, -yaw) @ (matrices["head"][:3, :3] / head_scale) @ Z
    unit = scale * head_scale
    if facing[2] > 0.15:
        draw = base.copy()
        nose = pts["nose"]
        up = (matrices["head"][:3, :3] / head_scale) @ Y
        for s in "lr":
            e = pts[f"{s}_eye"]
            if _shown(zbuf, flat(e), e[2], 0.75 * head_scale):
                c, r = tuple(int(q) for q in flat(e)), unit
                squeeze = max(0.45, facing[2])
                cv2.ellipse(draw, c, (int(0.17 * r * squeeze), int(0.1 * r)), 0, 0, 360, (250, 250, 250), -1, cv2.LINE_AA)
                cv2.circle(draw, c, max(1, int(0.085 * r)), (45, 35, 35), -1, cv2.LINE_AA)
                b = flat(e + _turn(Y, -yaw) @ up * 0.27 * head_scale)
                cv2.line(draw, tuple(int(q) for q in b - [0.18 * r * squeeze, 0]), tuple(int(q) for q in b + [0.18 * r * squeeze, 0]),
                         tuple(float(q) for q in colours[3]), max(1, int(0.05 * r)), cv2.LINE_AA)
        m = flat(nose - _turn(Y, -yaw) @ up * 0.52 * head_scale)
        cv2.line(draw, tuple(int(q) for q in m - [0.22 * unit * facing[2], 0]), tuple(int(q) for q in m + [0.22 * unit * facing[2], 0]),
                 (150, 60, 60), max(1, int(0.05 * unit)), cv2.LINE_AA)
        near = mask & (part >= 3)
        base = np.where(near[..., None], draw, base)
    rgb = _paint(style, base, shade, soft, mask, part, zbuf, rng, ss, scale)
    alpha = mask.astype(np.float32)
    small = lambda a: cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA)  # noqa: E731
    pm, a = small(rgb * alpha[..., None]), small(alpha)
    rgb = pm / np.maximum(a, 1e-3)[..., None]
    if backdrop is None:
        picture = np.dstack([rgb, a * 255])
    else:
        ground = np.broadcast_to(np.asarray(backdrop, np.float32), (h, w, 3)) if np.ndim(backdrop) == 1 else backdrop.astype(np.float32)
        picture = np.dstack([rgb * a[..., None] + ground * (1 - a[..., None]), np.full((h, w), 255.0)])
    picture = np.rint(picture).clip(0, 255).astype(np.uint8)
    if style == "pixel_art":
        cell = 8
        tiny = cv2.resize(picture, (w // cell, h // cell), interpolation=cv2.INTER_AREA)
        tiny[..., :3] = np.clip((tiny[..., :3].astype(int) + 12) // 24 * 24, 0, 255)
        tiny[..., 3] = np.where(tiny[..., 3] >= 128, 255, 0)
        picture = np.repeat(np.repeat(tiny, cell, 0), cell, 1)
    if style == "photoreal":
        picture[..., :3] = np.clip(picture[..., :3] + rng.normal(0, 4, (h, w, 1)), 0, 255).astype(np.uint8)
    answer = {}
    for name, p in pts.items():
        q = flat(p)
        margin = (1.25 if name.endswith(("hip", "shoulder", "ankle")) else 0.35 if any(f in name for f in ("thumb", "index", "middle", "ring", "pinky"))
                  else 0.8) * (head_scale if name.endswith(("eye", "ear", "nose")) else 1)
        answer[name] = [round(float(q[0]) / ss, 2), round(float(q[1]) / ss, 2), int(_shown(zbuf, q, p[2], margin))]
    return picture, answer, a >= 0.5


def _shown(zbuf, q, z, margin):
    x, y = int(q[0]), int(q[1])
    if not (0 <= y < zbuf.shape[0] and 0 <= x < zbuf.shape[1]):
        return False
    return bool(zbuf[y, x] <= z + margin)


def _paint(style, base, shade, soft, mask, part, zbuf, rng, ss, scale):
    import cv2

    if style in ("cel_anime", "flat_vector", "pixel_art"):
        dark = (soft < 0.38)[..., None] if style != "flat_vector" else np.zeros((*mask.shape, 1), bool)
        rgb = np.where(dark, base * [0.68, 0.66, 0.78], base)
        z = np.where(mask, zbuf, zbuf[mask].min() - 9)
        depth = cv2.morphologyEx(z.astype(np.float32), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0.45
        seams = cv2.morphologyEx((part + 1).astype(np.float32), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
        if style == "flat_vector":
            rgb = np.where((depth & mask)[..., None], base * 0.8, rgb)
        else:
            k = np.ones((2 * ss + 1,) * 2, np.uint8) if style == "cel_anime" else np.ones((5 * ss,) * 2, np.uint8)
            ink = cv2.dilate((depth | seams).astype(np.uint8), k) > 0
            rgb = np.where(ink[..., None], [28, 22, 30], rgb)
        return rgb.astype(np.float32)
    lit = 0.42 + 0.68 * np.clip(soft, 0, 1)
    rgb = base * lit[..., None] * [1.03, 1.0, 0.94]
    h, w = mask.shape
    if style == "painterly":
        grain = cv2.resize(rng.normal(0, 1, (h // 14, w // 5)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        rgb = cv2.bilateralFilter((rgb + 13 * grain[..., None]).clip(0, 255).astype(np.float32), 9, 30, 9)
    else:
        folds = cv2.resize(rng.normal(0, 1, (h // 40, w // 24)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        rgb = rgb * (1 + 0.1 * folds * (part <= 1))[..., None]
    return rgb.astype(np.float32)


# -- shapes ---------------------------------------------------------------------------------------
SHAPES = ("vase", "arrow", "stool", "ellipse", "fork")


def shape(kind, angle, style, *, seed=0, backdrop=None):
    """(RGBA, answer) for a mirror-symmetric shape turned by `angle` degrees from upright.

    The answer holds the axis angle, centroid, extremes and (upright only) the ground contacts."""
    import cv2

    rng = np.random.default_rng(seed)
    w, h, ss = 720, 720, 4
    t = np.linspace(0, 1, 60)
    if kind == "vase":
        r = 60 + 55 * np.sin(np.pi * t ** 0.8) + 18 * (t < 0.12)
        parts = [np.r_[np.c_[r, 440 * t - 220], np.c_[-r[::-1], 440 * t[::-1] - 220]]]
        feet = [0]
    elif kind == "arrow":
        parts = [np.array([[0, -230], [110, -70], [42, -70], [42, 220], [-42, 220], [-42, -70], [-110, -70]], float)]
        feet = [0]
    elif kind == "stool":
        parts = [np.array([[-170, -150], [170, -150], [170, -95], [-170, -95]], float)]
        parts += [np.array([[s * 140 - 16, -96], [s * 140 + 16, -96], [s * 160 + 14, 200], [s * 160 - 14, 200]], float) for s in (-1, 1)]
        feet = [-160, 160]
    elif kind == "ellipse":
        a = np.linspace(0, 2 * np.pi, 200)
        parts, feet = [np.c_[90 * np.cos(a), 210 * np.sin(a)]], [0]
    else:
        parts = [np.array([[-20, -20], [20, -20], [26, 230], [-26, 230]], float), np.array([[-90, -70], [90, -70], [90, -18], [-90, -18]], float)]
        parts += [np.array([[x - 14, -220], [x + 14, -220], [x + 14, -69], [x - 14, -69]], float) for x in (-76, 0, 76)]
        feet = [0]
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    turn = np.array([[c, -s], [s, c]])
    mask = np.zeros((h * ss, w * ss), np.uint8)
    for p in parts:
        q = (p @ turn.T + [w / 2, h / 2]) * ss
        cv2.fillPoly(mask, [np.rint(q - 0.5).astype(np.int32)], 255)
    a = cv2.resize(mask, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    solid = mask > 0
    ys, xs = np.nonzero(solid)
    colour = np.array([(188, 92, 70), (84, 128, 160), (120, 150, 84)][seed % 3], np.float32)
    side = (((np.arange(w) - w / 2) * c + (np.arange(h)[:, None] - h / 2) * s) / 160).astype(np.float32)
    if style == "flat_vector":
        rgb = np.broadcast_to(colour, (h, w, 3)).copy()
    elif style in ("cel_anime", "pixel_art"):
        rgb = np.where((side > 0.25)[..., None], colour * 0.7, colour)
        inner = cv2.erode((a > 0.5).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        rgb = np.where(inner[..., None], rgb, [30, 24, 30])
    else:
        rgb = colour * (0.95 - 0.35 * side)[..., None]
        rgb = rgb + cv2.GaussianBlur(rng.normal(0, 40 if style == "painterly" else 12, (h, w, 1)).astype(np.float32), (0, 0), 3 if style == "painterly" else 1)[..., None]
    if backdrop is None:
        out = np.dstack([rgb, a * 255])
    else:
        out = np.dstack([rgb * a[..., None] + np.asarray(backdrop, np.float32) * (1 - a[..., None]), np.full((h, w), 255.0)])
    out = np.rint(out).clip(0, 255).astype(np.uint8)
    answer = {"axis": (90 + angle) % 180, "centroid": [float(xs.mean() + 0.5) / ss, float(ys.mean() + 0.5) / ss],
              "box": [xs.min() / ss, ys.min() / ss, (xs.max() + 1) / ss, (ys.max() + 1) / ss], "elongated": kind != "stool"}
    if angle == 0:
        answer["contacts"] = [[w / 2 + x, float(answer["box"][3])] for x in feet]
    return out, answer
