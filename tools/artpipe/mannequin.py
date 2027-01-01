"""Orthographic control renders of a neutral A-pose body: depth, normal, clay and keypoints.

The MakeHuman/MPFB2 hm08 base mesh (CC0) is already in an A-pose and carries `joint-*` helper
cubes for every major joint, finger segment and toe. This module loads the body group, rotates it
about the vertical axis per view, rasterises it on the CPU with a z-buffer and draws a
whole-body skeleton (OpenPose body 18, 6 foot points, 2 x 21 hand points and face points)
from the projected joints. Views share one canvas side by side, so one generation can
attend across them.

Conventions: the body faces +Z with its left side on +X. Yaw is a counter-clockwise camera orbit
around +Y, as in `pose_lib`, `design_views` and `multiview`: 0 is the front view, 90 shows the
body's left side (facing image left) and 180 is the back view.
"""

from __future__ import annotations

import colorsys
import json
import math
from pathlib import Path

import numpy as np

# OpenPose COCO-18 order.
BODY = ("nose", "neck", "r_shoulder", "r_elbow", "r_wrist", "l_shoulder", "l_elbow", "l_wrist",
        "r_hip", "r_knee", "r_ankle", "l_hip", "l_knee", "l_ankle", "r_eye", "l_eye", "r_ear", "l_ear")
LIMBS = ((1, 2), (1, 5), (2, 3), (3, 4), (5, 6), (6, 7), (1, 8), (8, 9), (9, 10), (1, 11),
         (11, 12), (12, 13), (1, 0), (0, 14), (14, 16), (0, 15), (15, 17))
LIMB_COLORS = ((255, 0, 0), (255, 85, 0), (255, 170, 0), (255, 255, 0), (170, 255, 0), (85, 255, 0),
               (0, 255, 0), (0, 255, 85), (0, 255, 170), (0, 255, 255), (0, 170, 255), (0, 85, 255),
               (0, 0, 255), (85, 0, 255), (170, 0, 255), (255, 0, 255), (255, 0, 170), (255, 0, 85))
HAND_EDGES = tuple((0 if j % 4 == 0 else j, j + 1) for j in range(20))
FEET = ("l_big_toe", "l_small_toe", "l_heel", "r_big_toe", "r_small_toe", "r_heel")
FACE_POINTS = {"nose", "r_eye", "l_eye", "r_ear", "l_ear"}
VIEWS = {"front": 0.0, "side": 90.0, "back": 180.0}
PASSES = ("depth", "normal", "clay", "pose", "mask")


def load(path: str | Path) -> dict:
    """Body vertices, triangles and named 3D joints from an hm08/MPFB2 base.obj."""
    verts, faces, groups, current = [], [], {}, None
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("v "):
            verts.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("g "):
            current = line.split()[1]
            groups.setdefault(current, [])
        elif line.startswith("f ") and current is not None:
            groups[current].append([int(t.split("/")[0]) - 1 for t in line.split()[1:]])
    verts = np.asarray(verts, np.float64)
    if "body" not in groups:
        raise ValueError(f"{path} has no 'body' group; expected an hm08/MPFB2 base mesh")
    tris = []
    for face in groups["body"]:
        tris += [[face[0], face[i], face[i + 1]] for i in range(1, len(face) - 1)]
    tris = np.asarray(tris, np.int64)
    helper = {g[6:]: verts[sorted({i for f in fs for i in f})].mean(0)
              for g, fs in groups.items() if g.startswith("joint-") and fs}
    used = np.unique(tris)
    return {"verts": verts, "tris": tris, "joints": _keypoints(verts[used], helper)}


def _keypoints(body: np.ndarray, j: dict) -> dict:
    """Named 3D keypoints in mesh space from joint helpers and a few surface extremes."""
    def need(name):
        if name not in j:
            raise ValueError(f"base mesh lacks joint-{name}")
        return j[name]

    head_y = need("head")[1]
    eye_y = need("l-eye")[1]
    head = body[(body[:, 1] > head_y - 0.4) & (body[:, 1] < eye_y + 0.3)]
    nose_band = head[np.abs(head[:, 0]) < 0.08]
    nose = nose_band[nose_band[:, 2].argmax()]
    ear_band = body[(np.abs(body[:, 1] - (eye_y - 0.1)) < 0.35) & (np.abs(body[:, 0]) < 1.2)]
    out = {"nose": nose, "neck": (need("l-shoulder") + need("r-shoulder")) / 2}
    for s in "lr":
        sign = 1 if s == "l" else -1
        side = ear_band[ear_band[:, 0] * sign > 0]
        ear = side[(side[:, 0] * sign).argmax()]
        ankle = need(f"{s}-ankle")
        foot = body[(np.abs(body[:, 0] - ankle[0]) < 0.6) & (body[:, 1] < ankle[1] - 0.2)]
        out.update({
            f"{s}_shoulder": need(f"{s}-shoulder"), f"{s}_elbow": need(f"{s}-elbow"),
            f"{s}_wrist": need(f"{s}-hand"), f"{s}_hip": need(f"{s}-upper-leg"),
            f"{s}_knee": need(f"{s}-knee"), f"{s}_ankle": ankle,
            f"{s}_eye": need(f"{s}-eye"), f"{s}_ear": ear,
            f"{s}_big_toe": need(f"{s}-toe-1-3"), f"{s}_small_toe": need(f"{s}-toe-5-4"),
            f"{s}_heel": foot[foot[:, 2].argmin()],
        })
        out[f"{s}_hand"] = [need(f"{s}-hand")] + [need(f"{s}-finger-{f}-{k}") for f in range(1, 6)
                                                 for k in range(1, 5)]
    return out


def _rotate(points: np.ndarray, yaw: float) -> np.ndarray:
    """Turn the body by -yaw about +Y (a CCW camera orbit), so yaw 90 faces image left."""
    a = math.radians(yaw)
    c, s = math.cos(a), math.sin(a)
    x, y, z = points[..., 0], points[..., 1], points[..., 2]
    return np.stack([c * x - s * z, y, s * x + c * z], -1)


def _raster(verts2: np.ndarray, depth: np.ndarray, tris: np.ndarray, w: int, h: int, *, alpha=None):
    """Z-buffer (larger is nearer) and per-pixel triangle index."""
    zbuf = np.full((h, w), -np.inf)
    tid = np.full((h, w), -1, np.int64)
    p = verts2[tris]  # T x 3 x 2
    z = depth[tris]
    opacity = alpha[tris] if alpha is not None else None
    lo = np.floor(p.min(1)).astype(int)
    hi = np.ceil(p.max(1)).astype(int)
    lo = np.clip(lo, 0, [w - 1, h - 1])
    hi = np.clip(hi, 0, [w - 1, h - 1])
    for t in range(len(tris)):
        x0, y0 = lo[t]
        x1, y1 = hi[t]
        if x1 < x0 or y1 < y0:
            continue
        (ax, ay), (bx, by), (cx, cy) = p[t]
        den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(den) < 1e-12:
            continue
        xs, ys = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        l0 = ((by - cy) * (xs - cx) + (cx - bx) * (ys - cy)) / den
        l1 = ((cy - ay) * (xs - cx) + (ax - cx) * (ys - cy)) / den
        l2 = 1 - l0 - l1
        inside = (l0 >= -1e-6) & (l1 >= -1e-6) & (l2 >= -1e-6)
        if opacity is not None and np.min(opacity[t]) < 128:
            inside &= l0*opacity[t,0] + l1*opacity[t,1] + l2*opacity[t,2] >= 128
        if not inside.any():
            continue
        zz = l0 * z[t, 0] + l1 * z[t, 1] + l2 * z[t, 2]
        sub = zbuf[y0:y1 + 1, x0:x1 + 1]
        win = inside & (zz > sub)
        sub[win] = zz[win]
        tid[y0:y1 + 1, x0:x1 + 1][win] = t
    return zbuf, tid


def _line(img, a, b, color, width):
    import cv2
    cv2.line(img, tuple(int(round(v)) for v in a), tuple(int(round(v)) for v in b), color, width, cv2.LINE_AA)


def _dot(img, a, color, radius):
    import cv2
    cv2.circle(img, tuple(int(round(v)) for v in a), radius, color, -1, cv2.LINE_AA)


def render(mesh: dict, size=(1536, 864), views=("front", "side", "back"), figure_scale=0.86,
           light=(0.35, 0.55, 1.0)) -> dict:
    """Render all passes for each view on one canvas, views side by side in panels.

    Returns {"depth"|"normal"|"clay"|"pose"|"mask": HxWx3 uint8 arrays, "keypoints": [...],
    "panels": [...]} with one keypoint record per view in canvas pixels.
    """
    w, h = int(size[0]), int(size[1])
    yaws = [VIEWS[v] if isinstance(v, str) else float(v) for v in views]
    names = [v if isinstance(v, str) else f"yaw{int(v)}" for v in views]
    n = len(yaws)
    verts, tris, joints = mesh["verts"], mesh["tris"], mesh["joints"]
    used = np.unique(tris)
    top, bottom = verts[used, 1].max(), verts[used, 1].min()
    # One scale for every view so heights match exactly across panels.
    scale = figure_scale * h / (top - bottom)
    panel_w = w / n
    reach = max(np.abs(_rotate(verts[used], y)[:, 0]).max() for y in yaws) * scale
    if 2 * reach > panel_w * 0.98:
        scale *= panel_w * 0.98 / (2 * reach)
    ground = h * (1 + figure_scale) / 2  # feet line
    depth_img = np.zeros((h, w), np.float64)
    normal_img = np.zeros((h, w, 3), np.uint8)
    normal_img[:] = (128, 128, 255)
    clay = np.full((h, w), 255.0)
    mask = np.zeros((h, w), bool)
    pose = np.zeros((h, w, 3), np.uint8)
    records, panels = [], []
    tri_v = verts[tris]
    face_n = np.cross(tri_v[:, 1] - tri_v[:, 0], tri_v[:, 2] - tri_v[:, 0])
    face_n /= np.linalg.norm(face_n, axis=1, keepdims=True) + 1e-12
    lvec = np.asarray(light, float) / np.linalg.norm(light)
    passes = []
    for i, (yaw, name) in enumerate(zip(yaws, names)):
        cx = panel_w * (i + 0.5)
        r = _rotate(verts, yaw)
        p2 = np.stack([cx + r[:, 0] * scale, ground - (r[:, 1] - bottom) * scale], -1)
        zbuf, tid = _raster(p2, r[:, 2], tris, w, h)
        hit = tid >= 0
        passes.append((yaw, zbuf, tid, hit))

        def project(pt, r_=None):
            q = _rotate(np.asarray(pt, float), yaw)
            return (cx + q[0] * scale, ground - (q[1] - bottom) * scale, q[2])

        facing = _rotate(np.array([0.0, 0.0, 1.0]), yaw)[2]  # +1 front, -1 back
        right_vis = _rotate(np.array([-1.0, 0.0, 0.0]), yaw)[2]
        left_vis = -right_vis
        rec = {"view": name, "yaw": yaw, "panel": [round(panel_w * i), 0, round(panel_w * (i + 1)), h]}
        body = []
        for key in BODY:
            x, y, z = project(joints[key])
            visible = True
            if key in ("nose", "r_eye", "l_eye"):
                side = 0.0 if key == "nose" else (right_vis if key[0] == "r" else left_vis)
                visible = facing > -0.2 and (key == "nose" or facing + 0.8 * side > 0.1)
            elif key in ("r_ear", "l_ear"):
                visible = (right_vis if key[0] == "r" else left_vis) > -0.2
            body.append([round(x, 2), round(y, 2), 1.0 if visible else 0.0, round(z, 4)])
        rec["body"] = body
        rec["feet"] = [[round(c, 2) for c in project(joints[k])[:2]] + [1.0] for k in FEET]
        for s in "lr":
            vis = (left_vis if s == "l" else right_vis) > -0.85
            rec[f"{s}_hand"] = [[round(c, 2) for c in project(pt)[:2]] + [1.0 if vis else 0.4]
                                for pt in joints[f"{s}_hand"]]
        records.append(rec)
        panels.append({"view": name, "yaw": yaw, "box": rec["panel"]})
    for yaw, zbuf, tid, hit in passes:
        mask |= hit
        zs = zbuf[hit]  # normalised per view, as depth estimators do
        if zs.size:
            depth_img[hit] = 0.15 + 0.85 * (zs - zs.min()) / max(zs.max() - zs.min(), 1e-9)
        nrm = _rotate(face_n[tid[hit]], yaw)
        normal_img[hit] = np.clip((nrm * [0.5, 0.5, 0.5] + 0.5) * 255, 0, 255).astype(np.uint8)
        # Camera-space normals: red = right, green = up, blue = towards the camera.
        lam = np.clip(nrm @ lvec, 0, 1)
        clay[hit] = 70 + 150 * lam + 20 * np.clip(nrm[:, 2], 0, 1)
    _draw_pose(pose, records, h)
    gray = lambda a: np.repeat(np.clip(a, 0, 255).astype(np.uint8)[..., None], 3, -1)
    return {"depth": gray(depth_img * 255), "normal": normal_img, "clay": gray(clay),
            "pose": pose, "mask": gray(mask * 255.0), "keypoints": records, "panels": panels,
            "scale": scale, "ground": ground}


def _draw_pose(img, records, h):
    width = max(2, round(h / 200))
    radius = max(2, round(h / 220))
    for rec in records:
        pts = rec["body"]
        order = sorted(range(len(LIMBS)), key=lambda k: min(pts[LIMBS[k][0]][3], pts[LIMBS[k][1]][3]))
        for k in order:
            a, b = LIMBS[k]
            if pts[a][2] > 0 and pts[b][2] > 0:
                _line(img, pts[a][:2], pts[b][:2], tuple(int(c * 0.6) for c in LIMB_COLORS[k]), width + 1)
        for k, pt in enumerate(pts):
            if pt[2] > 0:
                _dot(img, pt[:2], LIMB_COLORS[k], radius + 1)
        for s in "lr":
            hand = rec[f"{s}_hand"]
            for e, (a, b) in enumerate(HAND_EDGES):
                rgb = tuple(int(c * 255) for c in colorsys.hsv_to_rgb(e / len(HAND_EDGES), 1, 1))
                if hand[a][2] >= 1 and hand[b][2] >= 1:
                    _line(img, hand[a][:2], hand[b][:2], rgb, max(1, width - 1))
            for pt in hand:
                if pt[2] >= 1:
                    _dot(img, pt[:2], (0, 0, 255), max(1, radius - 1))
        for pt in rec["feet"]:
            _dot(img, pt[:2], (255, 255, 255), max(1, radius - 1))


def save(result: dict, dest: str | Path, prefix="") -> dict:
    from PIL import Image
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    from owned_paths import component, unused
    component(prefix + "keypoints.json")
    unused(dest / f"{prefix}keypoints.json", *(dest / f"{prefix}{name}.png" for name in PASSES))
    files = {}
    for name in PASSES:
        path = dest / f"{prefix}{name}.png"
        Image.fromarray(result[name]).save(path)
        files[name] = path.name
    meta = {"schema": "artpipe.mannequin.v1", "files": files, "panels": result["panels"],
            "keypoints": result["keypoints"], "scale_px_per_unit": round(result["scale"], 4),
            "ground_y": round(result["ground"], 2),
            "conventions": "yaw 0 front, 90 left side facing image left (CCW camera orbit), 180 back; OpenPose COCO-18 body"}
    (dest / f"{prefix}keypoints.json").write_text(json.dumps(meta, indent=1) + "\n")
    return meta


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mesh")
    ap.add_argument("dest")
    ap.add_argument("--size", type=int, nargs=2, default=[1536, 864])
    ap.add_argument("--views", nargs="+", default=["front", "side", "back"])
    ap.add_argument("--figure-scale", type=float, default=0.86)
    ap.add_argument("--prefix", default="")
    a = ap.parse_args()
    views = [v if v in VIEWS else float(v) for v in a.views]
    print(json.dumps(save(render(load(a.mesh), a.size, views, a.figure_scale), a.dest, a.prefix)["files"]))
