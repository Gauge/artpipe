"""peel_body: the grey body of a figure as pictures for peel.py: whole, without arms, and the far arm alone.

  python tools/artpipe/peel_body.py BODY.npz CAMERA.json OUT_DIR [CUT_000.png]

BODY.npz holds points (or dummy, the smooth surface; metres, y up, z to the front, x to the figure's left), faces, weights and joints.
Written for each view of 000, 090, 180, 270:
  body_VIEW.png   the whole body
  trunk_VIEW.png  the body with its arms drawn into the shoulders by the rig weights: closed and smooth where a hand hung before the hip
In front a tail, wings or whatever else grows behind the body is left out, unless the drawing (CUT_000.png, its outline as transparency) shows it there: under a skirt
nobody sees the tail between the legs, so the grey body does not show it either.
  arm_VIEW.png    from the side the far arm alone, as if nothing stood before it
"""
import json
import math
import sys
from pathlib import Path

if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import cv2
import numpy as np
from PIL import Image

VIEWS = ("000", "090", "180", "270")
ARM = ("upperarm", "lowerarm", "hand", "thumb", "index", "middle", "ring", "pinky")
LIMB = ("upperarm", "lowerarm", "thigh", "calf")
HUMAN = (*ARM, *LIMB, "root", "pelvis", "spine", "clavicle", "neck", "head", "foot", "ball")      # the bones of the shared body


def look(cam, a):
    """a function that gives (column, row, depth) of points in metres, by the formula of camera.json"""
    v = cam["views"][str(int(a))]
    missing = [k for k in ("tilt_down_degrees", "focal_pixels", "axis_column") if k not in v]
    if missing:
        raise SystemExit(f"view {a} of the camera lacks {', '.join(missing)}")
    t, r = math.radians(v["tilt_down_degrees"]), math.radians(v.get("turn", float(a)))
    mid = v.get("middle_row", cam.get("middle_row", cam["picture_size"][1] / 2))

    def at(p):
        right, toward = p[:, 0] * math.cos(r) - p[:, 2] * math.sin(r), p[:, 0] * math.sin(r) + p[:, 2] * math.cos(r)
        up, away = p[:, 1] - cam["height_m"], cam["distance_m"] - toward
        depth, lift = away * math.cos(t) - up * math.sin(t), up * math.cos(t) + away * math.sin(t)
        return np.stack([v["axis_column"] + v["focal_pixels"] * right / depth, mid - v["focal_pixels"] * lift / depth, depth], 1)
    return at


def draw(points, faces, at, size, fine=4):
    """the surface in soft grey light on transparency, painted from far to near"""
    tri = np.concatenate([faces[:, [0, 1, 2]], faces[:, [0, 2, 3]]]) if faces.shape[1] == 4 else faces
    p = at(points) * (fine, fine, 1)
    side = np.cross((p[tri[:, 1]] - p[tri[:, 0]]) * (1, 1, 0), (p[tri[:, 2]] - p[tri[:, 0]]) * (1, 1, 0))[:, 2]
    flat = np.cross(points[tri[:, 1]] - points[tri[:, 0]], points[tri[:, 2]] - points[tri[:, 0]])
    normal = np.zeros(points.shape)
    for k in range(3):
        np.add.at(normal, tri[:, k], flat)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True) + 1e-12
    # how far each point's surface turns to the viewer: the change of depth along its normal
    turned = at(points)[:, 2] - at(points + normal * 1e-3)[:, 2]
    light = np.clip(.45 + .5 * np.abs(turned / 1e-3) + .12 * normal[:, 1], 0, 1)[tri].mean(1) * 215
    canvas = np.zeros((size[1] * fine, size[0] * fine, 2), "uint8")
    for i in np.argsort(-p[tri][..., 2].mean(1)):
        if abs(side[i]) > 1e-6:
            cv2.fillConvexPoly(canvas, (p[tri[i], :2] * 16).round().astype("int32"), (float(light[i]), 255), cv2.LINE_8, 4)
    small = cv2.resize(canvas.astype("float32"), tuple(size), interpolation=cv2.INTER_AREA)
    grey = np.where(small[..., 1] > 0, small[..., 0] * 255 / np.maximum(small[..., 1], 1), 0)
    return np.dstack([grey, grey, grey, small[..., 1]]).clip(0, 255).round().astype("uint8")


def behind(points, weights, joints):
    """which points belong to what grows behind the body: a tail or wings on bones of their own, or what stands out farther back than arms and legs"""
    top = np.array([str(j).split("_")[0].lower() for j in joints])[weights.argmax(1)]
    limb = np.isin(top, LIMB)
    if not limb.any():
        return limb
    back = points[limb, 2].min()
    out = np.isin(top, ("pelvis", "spine")) & (points[:, 2] < back - .02)
    for name in set(top) - set(HUMAN):
        mine = top == name
        out |= mine & (points[mine, 2].min() < back)
    return out


def front(points, faces, part, at, size, drawn=None):
    """the picture from the front: a piece of `part` is seen only where the drawing shows it. Between two parts of the body that is a thing of its own there, and not one cloth from side to side."""
    whole = draw(points, faces, at, size)
    if not part.any():
        return whole
    bare = draw(points, faces[~part[faces].any(1)], at, size)
    if drawn is None:
        return bare
    body, pieces = bare[..., 3] > 127, np.abs(whole.astype(int) - bare).max(-1) > 8
    count, label = cv2.connectedComponents(pieces.astype("uint8"), connectivity=8)
    for i in range(1, count):
        one, rows, own = label == i, 0, 0
        if (one & drawn).sum() < .8 * one.sum():
            continue
        for y in np.flatnonzero(one.any(1)):
            here, flesh = np.flatnonzero(one[y]), np.flatnonzero(body[y])
            left, right = flesh[flesh < here[0]], flesh[flesh > here[-1]]
            if len(left) and len(right):
                rows += 1
                own += not drawn[y, left[-1]:here[0] + 1].all() and not drawn[y, here[-1]:right[0] + 1].all()
        if own >= rows / 2:
            bare[one] = whole[one]
    return bare


def without_arms(points, weights, joints, places):
    """every point goes to its shoulder as far as the arm holds it: the surface stays closed"""
    out = points.copy()
    for s in ("l", "r"):
        mine = [i for i, j in enumerate(joints) if j.split("_")[0] in ARM and j.endswith("_" + s)]
        hold = weights[:, mine].sum(1)[:, None]
        out += (places[joints.index("upperarm_" + s)] - out) * hold
    return out


def write(body, camera, out, drawn=None):
    """drawn: where the front drawing shows the figure"""
    d, cam = np.load(body), json.loads(Path(camera).read_text())
    points, faces = np.asarray(d["dummy"] if "dummy" in d.files else d["points"], float), np.asarray(d["faces"])
    joints, weights = [str(j) for j in d["joints"]], np.asarray(d["weights"], float)
    bare, out = without_arms(points, weights, joints, np.asarray(d["joint_places"], float)), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    part = behind(points, weights, joints)
    hold = weights[:, [i for i, j in enumerate(joints) if j.split("_")[0] in ARM]].sum(1)
    for a in VIEWS:
        at, size = look(cam, a), cam["picture_size"]
        picture = (lambda p: front(p, faces, part, at, size, drawn)) if a == "000" else (lambda p: draw(p, faces, at, size))
        Image.fromarray(picture(points)).save(out / f"body_{a}.png")
        Image.fromarray(picture(bare)).save(out / f"trunk_{a}.png")
        if a in ("090", "270"):                                      # 090 shows the figure's left side, the far arm is the right one
            far = (hold > .5) & ((points[:, 0] < 0) if a == "090" else (points[:, 0] > 0))
            Image.fromarray(draw(points, faces[far[faces].all(1)], at, size)).save(out / f"arm_{a}.png")
    return out


if __name__ == "__main__":
    if len(sys.argv) not in (4, 5):
        raise SystemExit(__doc__)
    outline = np.asarray(Image.open(sys.argv[4]).convert("RGBA").getchannel("A")) > 127 if len(sys.argv) == 5 else None
    print(json.dumps({"ok": True, "body": str(write(*sys.argv[1:4], outline))}))
