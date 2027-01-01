"""Find faces and the place of the mouth in any picture: photos, paintings, drawings, anime, animals and creatures.

`find(path)` returns the `artpipe.faces/1` document: canvas pixels, top-left origin, y down, best face first.

1. Points of a drawn face (`face_net`), on the processor. In spite of its name the model also reads photos and paintings.
   It fits human faces only, and says so by low scores on others.
2. Words (`segment`: eye, nose, mouth, beak, face) for what the first finder cannot read: animals, creatures, faces of
   two dots. This one needs the graphics card and waits in the queue like any other step.

A face without a mouth, or with one the finder is unsure of, gets the place where a mouth belongs between nose and chin.
`mouth_by` says which it was."""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from pathlib import Path

SCHEMA = "artpipe.faces/1"
FOLDER = "face-points"
BOXES, POINTS = "anime_face_detect_v1.4_s.onnx", "anime_face_hrnetv2.safetensors"
FILES = {"boxes": f"models/{FOLDER}/{BOXES}", "points": f"models/{FOLDER}/{POINTS}"}
BOX_SCORE = .25         # a box is only a proposal, the points decide
POINT_SCORE = .5        # mean score of the 28 points: human faces 0.59 to 0.96, a dog 0.41
MOUTH_SCORE = .45       # mean score of the four mouth points: mouths 0.8 to 0.97, faces without a visible one 0.33 to 0.36
CLOSER = 768            # side of the enlarged cut round a small head
TILTS = (0, -35, 35)    # turns of the picture tried in order, for heads on one side
WORDS = {"face": "face", "eye": "eye", "nose": "nose", "mouth": "mouth", "beak": "beak", "moustache": "moustache", "head": "head"}


class NoFace(ValueError):
    """No face was found, or the finder it needs is not installed."""


def find(path, *, words=True, near=None, priority=1, reader=None, segmenter=None, closer=True):
    """Faces of one picture. `near` (x, y) in pixels puts the face at that point first. `words=False` stays on the
    processor. `reader` and `segmenter` stand in for the two models (tests)."""
    from PIL import Image

    with Image.open(path) as im:
        size = list(im.size)
    missing = {}
    try:
        faces = [from_points(row) for row in (reader or _read)(path)]
        faces = [f for f in faces if f]
    except FileNotFoundError as exc:
        faces, missing["points"] = [], str(exc)
    if near is not None and not any(holds(f, near) for f in faces):
        others, faces = faces, []           # the caller means a face the first finder did not see
    else:
        others = []
    if not faces and words:
        try:
            masks = (segmenter or _segment)(path, priority)
            faces = from_words(masks, near)
            if not faces and closer:            # a small figure in a wide scene: the same search on its head alone
                faces = _closer(path, masks, near, dict(priority=priority, reader=reader, segmenter=segmenter))
        except (FileNotFoundError, RuntimeError) as exc:
            missing["words"] = str(exc)[:300]
    faces = faces or others
    centre = near or [size[0] / 2, size[1] / 2]
    far = lambda f: math.dist(f["mouth"], centre) / math.hypot(*size)  # noqa: E731
    faces.sort(key=lambda f: (near is not None and not holds(f, near), -f["eyes_apart"] * (1.2 - far(f))))
    return {"schema": SCHEMA, "size": size, "faces": faces, **({"missing": missing} if missing else {})}


def _closer(path, masks, near, how):
    """Search again in an enlarged cut round a small head. Everything found is given back in pixels of the whole picture."""
    import cv2
    import numpy as np
    from PIL import Image

    mask = next((np.asarray(masks[k], bool) for k in ("head", "face") if masks.get(k) is not None and np.any(masks[k])), None)
    if mask is None:
        return []
    n, _, stat, centre = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    order = sorted(range(1, n), key=lambda i: math.dist(centre[i], near) if near is not None else -stat[i, cv2.CC_STAT_AREA])
    with Image.open(path) as im:
        whole = im.convert("RGBA")
    side = round(2 * max(stat[order[0], 2:4]))
    if side < 24 or side > .5 * max(whole.size):    # too few pixels to read anything, or not small at all
        return []
    x, y = (round(float(c) - side / 2) for c in centre[order[0]])
    k = max(1., CLOSER / side)
    cut = whole.crop((x, y, x + side, y + side)).resize((round(side * k),) * 2, Image.Resampling.LANCZOS)
    with tempfile.TemporaryDirectory() as tmp:
        part = Path(tmp) / "closer.png"
        cut.save(part)
        found = find(part, near=None if near is None else [(near[0] - x) * k, (near[1] - y) * k], closer=False, **how)
    k = cut.size[0] / side
    place = lambda p: [round(p[0] / k + x, 1), round(p[1] / k + y, 1)]  # noqa: E731
    out = []
    for face in found["faces"]:
        face = dict(face, box=[*place(face["box"][:2]), *place(face["box"][2:])], **{key: [place(p) for p in face[key]] for key in ("outline", "eyes")},
                    **{key: place(face[key]) for key in ("nose", "chin", "mouth")}, **{key: round(face[key] / k, 1) for key in ("eyes_apart", "width", "open")})
        out.append(face)
    return out


def holds(face, point, slack=0.):
    """Whether a point lies inside the outline of a face, or within `slack` pixels of it."""
    import cv2
    import numpy as np
    return cv2.pointPolygonTest(np.asarray(face["outline"], np.float32).reshape(-1, 1, 2), (float(point[0]), float(point[1])), True) >= -slack


# -- points of a human face -----------------------------------------------------------------------
def from_points(row):
    """A face from the 28 points of `face_net` [[x, y, score]], or None when they do not describe one."""
    import numpy as np

    p = np.asarray(row, np.float64)
    at, score = p[:, :2], p[:, 2]
    if score.mean() < POINT_SCORE:
        return None
    left, right = at[11:17].mean(0), at[17:23].mean(0)      # left and right in the picture
    along = right - left
    apart = float(np.linalg.norm(along))
    chin, nose = at[2], at[23]
    if apart < 4:
        return None
    along = along / apart
    down = np.array([-along[1], along[0]])
    middle = (left + right) / 2
    drop = lambda q: float((q - middle) @ down)  # noqa: E731
    if not 0 < drop(nose) < drop(chin):         # the order eyes, nose, chin
        return None
    # A head turned to one side brings the eyes together; its height does not change.
    unit = max(apart, .5 * drop(chin))
    low = float((chin - nose) @ down)
    mouth, corners = at[24:28].mean(0), at[[24, 26]]
    width = float(np.linalg.norm(corners[1] - corners[0]))
    seen = score[24:28].mean() >= MOUTH_SCORE and .08 * low < (mouth - nose) @ down < .95 * low
    if seen:
        mouth = corners.mean(0)
        tall = float((at[27] - at[25]) @ down)
        slope = math.degrees(math.atan2(*(corners[1] - corners[0])[::-1]))
        tilt = math.degrees(math.atan2(along[1], along[0]))
        angle = tilt + float(np.clip((slope - tilt + 180) % 360 - 180, -12, 12)) * (1 if width > .3 * unit else 0)
    else:
        aside = float((chin - nose) @ along) * float(np.clip((score[2] - .4) / .3, 0, 1))      # a chin under a beard is a guess
        mouth, width, tall = nose + .5 * (low * down + aside * along), .55 * unit, 0.
        angle = math.degrees(math.atan2(along[1], along[0]))
    brow = at[5:11] - .35 * unit * down
    outline = np.concatenate([at[[4, 3, 2, 1, 0]], brow])
    outline = _hull(outline)
    outline = outline.mean(0) + (outline - outline.mean(0)) * 1.06
    return _face("person", "points", outline, [left, right], unit, angle, nose, chin, mouth, max(width, .1 * unit),
                 "points" if seen else "between nose and chin", float(score.mean()), max(0., tall))


def _unit(v):
    import numpy as np
    return v / max(1e-6, float(np.linalg.norm(v)))


def _hull(points):
    import cv2
    import numpy as np
    return cv2.convexHull(np.asarray(points, np.float32)).reshape(-1, 2).astype(np.float64)


def _face(kind, by, outline, eyes, unit, angle, nose, chin, mouth, width, mouth_by, score, tall=0.):
    r = lambda p: [round(float(v), 1) for v in p]  # noqa: E731
    xs, ys = [p[0] for p in outline], [p[1] for p in outline]
    return {"kind": kind, "found_by": by, "score": round(score, 3), "box": r([min(xs), min(ys), max(xs), max(ys)]),
            "outline": [r(p) for p in outline], "eyes": [r(e) for e in eyes], "eyes_apart": round(float(unit), 1), "angle": round(float(angle), 1),
            "nose": r(nose), "chin": r(chin), "mouth": r(mouth), "width": round(float(width), 1), "open": round(tall, 1), "mouth_by": mouth_by}


# -- words, for every other face ------------------------------------------------------------------
def from_words(masks, near=None):
    """Faces (at most one) from boolean masks by name: face, eye, nose, mouth, beak."""
    import cv2
    import numpy as np

    masks = {k: np.asarray(m, bool) for k, m in masks.items() if m is not None and np.any(m)}
    face, eye = masks.get("face"), masks.get("eye")
    if face is None or eye is None:
        return []
    n, label, stat, centre = cv2.connectedComponentsWithStats(face.astype(np.uint8))
    pick = label[int(near[1]), int(near[0])] if near is not None and 0 <= near[0] < face.shape[1] and 0 <= near[1] < face.shape[0] else 0
    pick = pick or 1 + int(stat[1:, cv2.CC_STAT_AREA].argmax())
    face = label == pick
    grown = cv2.dilate(face.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    n, label, stat, centre = cv2.connectedComponentsWithStats((eye & grown).astype(np.uint8))
    spots = sorted(((int(stat[i, 4]), centre[i], stat[i, 2:4]) for i in range(1, n)), key=lambda s: -s[0])
    if not spots:
        return []
    fy, fx = np.nonzero(face)
    wide = float(np.percentile(fx, 98) - np.percentile(fx, 2))
    pair = [s for s in spots[1:] if s[0] > .25 * spots[0][0]][:1]
    if pair:
        left, right = sorted((spots[0][1], pair[0][1]), key=lambda c: c[0])
        along = right - left
        apart = float(np.linalg.norm(along))
        if abs(along[1]) > 1.2 * abs(along[0]):     # one above the other: a side view, not a pair
            pair = []
    if pair:
        eyes, middle, unit = [left, right], (left + right) / 2, apart
    else:                                           # one eye: a cyclops or a head from the side
        eyes, middle = [spots[0][1]], spots[0][1]
        unit, along = max(1.1 * float(spots[0][2][0]), .3 * wide), np.array([1., 0.])
    along = _unit(along)
    down = np.array([-along[1], along[0]])
    unit = float(np.clip(unit, .2 * wide, .8 * wide))
    size = float(spots[0][2][1])
    solid = lambda k: masks.get(k) is not None and (masks[k] & grown).any()  # noqa: E731
    reach = lambda m, q: float(np.percentile((np.argwhere(m)[:, ::-1] - middle) @ down, q))  # noqa: E731
    spot = lambda m: np.argwhere(m)[:, ::-1].mean(0)  # noqa: E731
    nose = masks["nose"] & grown if solid("nose") else None
    if nose is not None and (_same(nose, eye) > .2 or (spot(nose) - middle) @ down <= 0):
        nose = None                                 # a pupil taken for a nose
    lips = masks["mouth"] & grown if solid("mouth") else None
    if lips is not None and (max(_same(lips, m) for m in (eye, nose) if m is not None) > .4 or (spot(lips) - middle) @ down <= 0):
        lips = None
    hair = masks["moustache"] & grown if solid("moustache") else None
    if hair is not None and lips is not None and _same(lips, hair) > .5:
        lips = None                                 # a moustache taken for a mouth: the lips lie below it
    if hair is not None and lips is None and (spot(hair) - middle) @ down > 0:
        nose = hair
    beak = masks["beak"] & grown if solid("beak") else None
    if beak is not None and nose is not None and lips is not None and _same(beak, nose) > .4 and reach(lips, 50) > reach(nose, 95):
        beak = None                                 # a nose taken for a beak: the mouth lies below it
    tilt = math.degrees(math.atan2(along[1], along[0]))
    under = nose if nose is not None else None
    start = middle + down * (reach(under, 97) if under is not None else .55 * size)
    if under is not None:
        start = start + along * float((spot(under) - start) @ along)
    ray = [start + down * s for s in range(1, int(2 * unit))]
    inside = [q for q in ray if 0 <= int(q[1]) < face.shape[0] and 0 <= int(q[0]) < face.shape[1] and face[int(q[1]), int(q[0])]]
    chin = inside[-1] if inside else start + .5 * unit * down
    if float((chin - start) @ down) > 1.1 * unit:   # a body without a neck: the face ends nearer than the feet
        chin = start + 1.1 * unit * down
    room = float((chin - start) @ down)
    by, tall = "words", 0.
    if lips is not None:
        q = (np.argwhere(lips)[:, ::-1] - middle) @ np.stack([along, down], 1)
        lo, hi = np.percentile(q[:, 0], [2, 98])
        width, tall = float(hi - lo), float(np.percentile(q[:, 1], 96) - np.percentile(q[:, 1], 4))
        ends = [np.median(q[np.abs(q[:, 0] - e) < .12 * width + 1, 1]) for e in (lo, hi)]
        mouth = middle + along * (lo + hi) / 2 + down * float(np.median(q[:, 1]))
        angle = tilt + float(np.clip(math.degrees(math.atan2(ends[1] - ends[0], max(width, 1))), -12, 12))
    elif beak is not None and nose is not None and _same(beak, nose) > .4 and _tapers(beak, middle, along, down):
        top, low = reach(beak, 2), reach(beak, 98)
        q = (np.argwhere(beak)[:, ::-1] - middle) @ np.stack([along, down], 1)
        level = top + .55 * (low - top)
        row = q[np.abs(q[:, 1] - level) < .1 * (low - top) + 1, 0]
        mouth, width, by, angle = middle + along * float(np.median(row)) + down * level, max(4., float(np.ptp(row))), "beak", tilt
        chin, start = middle + down * (low + .25 * (low - top)) + along * float(np.median(row)), middle + down * top
    else:
        mouth, width, angle, by = start + down * min(.45 * room, .42 * unit), .5 * unit, tilt, "below the nose" if nose is not None else "below the eyes"
        if nose is hair and hair is not None:
            mouth, by = start + down * min(.25 * room, .16 * unit), "below the moustache"
    if float((chin - mouth) @ down) < .18 * width:
        chin = mouth + .35 * width * down
    contours, _ = cv2.findContours(grown.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    outline = max(contours, key=cv2.contourArea)
    outline = cv2.approxPolyDP(outline, 2, True).reshape(-1, 2)
    found = _face("other", "words", outline, eyes, unit, angle, start, chin, mouth, width, by, .5, tall if tall > .3 * width else 0.)
    return [found]


def _tapers(mask, middle, along, down):
    """Whether a shape narrows towards its lower end, as a beak from the front does and an oval nose does not."""
    import numpy as np
    q = (np.argwhere(mask)[:, ::-1] - middle) @ np.stack([along, down], 1)
    lo, hi = np.percentile(q[:, 1], [2, 98])
    span = lambda a, b: np.ptp(q[(q[:, 1] >= lo + a * (hi - lo)) & (q[:, 1] <= lo + b * (hi - lo)), 0])  # noqa: E731
    return hi - lo > 1.25 * np.ptp(q[:, 0]) and span(.85, 1) < .7 * span(.2, .5)


def _same(a, b):
    """Overlap as a share of the smaller mask."""
    return float((a & b).sum()) / max(1, min(int(a.sum()), int(b.sum())))


def _segment(path, priority):
    import segment
    with tempfile.TemporaryDirectory() as tmp:
        jobs = {"face": (path, {name: [word] for name, word in WORDS.items()})}
        return segment.segment_phrase_map(jobs, lambda _: Path(tmp), priority=priority).get("face", {})


# -- the points model, in a process of its own ----------------------------------------------------
def _read(path):
    """Points of every face the first finder proposes: [28 rows of x, y, score] each."""
    import refpose
    import segment
    import worker_run

    try:
        files = [str(refpose.find(name, FOLDER)) for name in (BOXES, POINTS)]
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"The face finder is not installed; ./art install --component {FOLDER} fetches it") from exc
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "faces.json"
        env = dict(segment._worker_env(), CUDA_VISIBLE_DEVICES="")
        worker_run.run([str(segment.ml_python()), "-I", str(Path(__file__).resolve()), "--worker", str(Path(path).resolve()), str(out), *files], env, "face_find")
        return json.loads(out.read_text())


def _work(path, out, boxes_file, points_file):
    import capacity
    import numpy as np
    from startup_env import load_onnxruntime
    ort = load_onnxruntime()
    from PIL import Image
    import torch
    import face_net

    threads = capacity.threads(4)
    torch.set_num_threads(threads)
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    session = ort.InferenceSession(boxes_file, options, providers=["CPUExecutionProvider"])
    net = face_net.load(points_file)
    with Image.open(path) as im:
        rgba = im.convert("RGBA")
    flat = Image.new("RGBA", rgba.size, (230, 230, 230, 255))
    flat.alpha_composite(rgba)
    rgb = np.array(flat.convert("RGB"))
    found = []
    for tilt in TILTS:
        turned, back = _turn(rgb, tilt)
        for box in propose(session, turned):
            points = read_points(net, torch, turned, box)
            points = read_points(net, torch, turned, _box_of(points)) if points[:, 2].mean() >= POINT_SCORE else points
            points[:, :2] = points[:, :2] @ back[:, :2].T + back[:, 2]
            found.append(points)
        if any(p[:, 2].mean() >= POINT_SCORE for p in found):
            break
    kept = []
    for points in sorted(found, key=lambda p: -p[:, 2].mean()):
        if all(np.linalg.norm(points[:, :2].mean(0) - k[:, :2].mean(0)) > .4 * np.ptp(k[:, 0]) for k in kept):
            kept.append(points)
    Path(out).write_text(json.dumps([np.round(p.astype(float), 3).tolist() for p in kept]))


def _turn(rgb, degrees):
    """The picture turned about its middle, and the matrix that brings its points back."""
    import cv2
    import numpy as np
    if not degrees:
        return rgb, np.eye(2, 3)
    h, w = rgb.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), degrees, .8)
    return cv2.warpAffine(rgb, m, (w, h), borderValue=(230, 230, 230)), cv2.invertAffineTransform(m)


def _box_of(points):
    """The box the points model was trained on, from its own points: brows to chin, with the forehead."""
    import numpy as np
    lo, hi = points[:, :2].min(0), points[:, :2].max(0)
    side = float(max(hi - lo)) * 1.12
    centre = (lo + hi) / 2 - [0, .04 * side]
    return np.r_[centre - side / 2, centre + side / 2]


def propose(session, rgb):
    """Boxes of possible faces, best first."""
    import cv2
    import numpy as np
    h, w = rgb.shape[:2]
    found = []
    for side in (640, 1152):            # the second look is for small heads in large pictures
        if side > 640 and (found or max(h, w) <= 700):
            break
        k = side / max(h, w)
        size = (max(1, round(w * k)), max(1, round(h * k)))
        canvas = np.full((side, side, 3), 114, np.uint8)
        canvas[:size[1], :size[0]] = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
        rows = session.run(None, {session.get_inputs()[0].name: (canvas.transpose(2, 0, 1)[None] / 255).astype(np.float32)})[0][0]
        rows = rows.T if rows.shape[0] < rows.shape[1] else rows
        score = rows[:, 4:].max(1)
        rows, score = rows[score > BOX_SCORE], score[score > BOX_SCORE]
        boxes = np.c_[rows[:, :2] - rows[:, 2:4] / 2, rows[:, 2:4]] / k
        keep = np.array(cv2.dnn.NMSBoxes(boxes.tolist(), score.tolist(), BOX_SCORE, .5)).reshape(-1)
        found += [np.r_[boxes[i, :2], boxes[i, :2] + boxes[i, 2:]] for i in keep[:8]]
    return found


def read_points(net, torch, rgb, box):
    """28 points [x, y, score] of the face in a box, the mean of the picture and its mirror image."""
    import cv2
    import numpy as np
    from face_net import MEAN, PAD, SIDE, STD

    side = float(max(box[2] - box[0], box[3] - box[1])) * PAD
    x0, y0 = (box[0] + box[2] - side) / 2, (box[1] + box[3] - side) / 2
    k = side / SIDE
    crop = cv2.warpAffine(rgb, np.array([[k, 0, x0], [0, k, y0]], np.float32), (SIDE, SIDE), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    x = ((crop / 255. - MEAN) / STD).astype(np.float32).transpose(2, 0, 1)
    with torch.inference_mode():
        maps = net(torch.from_numpy(np.stack([x, x[:, :, ::-1]]).copy())).numpy()
    order = np.arange(28)
    for a, b in ((0, 4), (1, 3), (5, 10), (6, 9), (7, 8), (11, 19), (12, 18), (13, 17), (14, 22), (15, 21), (16, 20), (24, 26)):
        order[[a, b]] = b, a
    mirror = maps[1][order][:, :, ::-1]
    both = (maps[0] + np.concatenate([mirror[:, :, :1], mirror[:, :, :-1]], 2)) / 2
    out = np.zeros((28, 3), np.float32)
    for i, m in enumerate(both):
        y, x = np.unravel_index(m.argmax(), m.shape)
        dx = np.sign(m[y, min(x + 1, 63)] - m[y, max(x - 1, 0)]) * .25
        dy = np.sign(m[min(y + 1, 63), x] - m[max(y - 1, 0), x]) * .25
        out[i] = x0 + (x + dx + .5) * 4 * k, y0 + (y + dy + .5) * 4 * k, np.clip(m[y, x], 0, 1)
    return out


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from startup_env import disable_reporting
    disable_reporting()

    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", required=True, nargs=4)
    _work(*ap.parse_args().worker)
