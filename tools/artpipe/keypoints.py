"""Named points with confidence for people, animals and any other subject (`keypoints`).

`detect(rgba)` returns the `artpipe.keypoints/1` document: canvas pixels, top-left origin, y down. Every subject has a
`kind`, a `box` and `points` ({name: {x, y, confidence, source}}). Sides are the subject's own left and right.

- People: DWPose whole-body points (`refpose`), the repo's one pose model: body, both hands and the face.
- Animals: RTMPose trained on AP-10K (17 points), through the same crop and decode code.
- Any subject with a mask: geometry (`geometry`): centroid, extremes, principal axis, symmetry axis and ground contacts.

Each pose runs twice, once on the mirrored picture. Points that move between the passes lose confidence, because a
model that guesses gives different guesses. `layer_pivots` turns the points into joint pivots for a layer set.
"""

from __future__ import annotations

import json
from pathlib import Path

SCHEMA = "artpipe.keypoints/1"
ENGINES = ("auto", "dwpose", "sam3d_body")
SUBJECTS = ("auto", "person", "animal", "object")
PARTS = ("body", "hands", "face")
SUGGEST_MIN_BODY_CONF = 0.72
SUGGEST_MIN_SIDE_AGREEMENT = 0.90
SUGGEST_MIN_CORE_JOINTS = 14
SUGGEST_CORE_FLOOR = 0.45
ANIMAL_CLASSES = tuple(range(14, 24))       # COCO bird .. giraffe
ANIMAL_POINTS = ("l_eye", "r_eye", "nose", "neck", "tail_root", "l_shoulder", "l_elbow", "l_front_paw", "r_shoulder",
                 "r_elbow", "r_front_paw", "l_hip", "l_knee", "l_back_paw", "r_hip", "r_knee", "r_back_paw")
ANIMAL_MODEL = ("rtmpose-m_ap10k.onnx", "keypoints-ap10k")
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
MIRROR_SCALE = 0.03      # a point that moves this share of the subject's size between passes keeps half its score
UNSURE = 0.6             # below this mean body confidence the other kind of pose is tried on the same box
FLAT_BACKDROP = 24       # a flat backdrop's border stays within this many levels of its median colour
SOFT_SIDE = 128          # longest side of the softened copy tried on an unsure subject the detector did not name
FALLBACK_SCORE = 0.5     # mean body confidence that accepts a pose where the detector named nothing


def _names():
    """Whole-body names in COCO-WholeBody order (133)."""
    import refpose

    names = [None] * 133
    for name, i in refpose.BODY.items():
        names[i] = name
    for side, first in (("l", refpose.L_HAND.start), ("r", refpose.R_HAND.start)):
        names[first] = f"{side}_hand_wrist"
        for f, finger in enumerate(FINGERS):
            for j in range(4):
                names[first + 1 + 4 * f + j] = f"{side}_{finger}_{j + 1}"
    face = [f"jaw_{i}" for i in range(17)] + [f"r_brow_{i}" for i in range(5)] + [f"l_brow_{i}" for i in range(5)]
    face += [f"nose_bridge_{i}" for i in range(4)] + [f"nose_base_{i}" for i in range(5)]
    face += [f"r_eyelid_{i}" for i in range(6)] + [f"l_eyelid_{i}" for i in range(6)]
    face += [f"mouth_outer_{i}" for i in range(12)] + [f"mouth_inner_{i}" for i in range(8)]
    names[23:91] = face
    return names


def _mirror_order(names):
    """For each point, the index of the point that takes its place in a mirrored picture."""
    order = {n: i for i, n in enumerate(names)}
    # Points numbered along a symmetric contour run the other way in a mirrored face.
    runs = {"jaw": list(range(16, -1, -1)), "nose_base": list(range(4, -1, -1)), "nose_bridge": list(range(4)),
            "brow": list(range(4, -1, -1)), "eyelid": [3, 2, 1, 0, 5, 4],
            "mouth_outer": [6, 5, 4, 3, 2, 1, 0, 11, 10, 9, 8, 7], "mouth_inner": [4, 3, 2, 1, 0, 7, 6, 5]}
    out = []
    for name in names:
        side = {"l_": "r_", "r_": "l_"}.get(name[:2])
        body = name[2:] if side else name
        stem, _, last = body.rpartition("_")
        if stem in runs and last.isdigit():
            body = f"{stem}_{runs[stem][int(last)]}"
        out.append(order[(side or "") + body])
    return out


class Estimator:
    """Detector and pose models, loaded on first use. `threads` limits each session."""

    def __init__(self, threads=8):
        self.threads, self._dw, self._animal = threads, None, None

    @property
    def dw(self):
        if self._dw is None:
            import refpose
            self._dw = refpose.DWPose(self.threads)
        return self._dw

    def found(self, rgb):
        """[(kind, box, score)] of people and, with their model installed, animals, best first."""
        rows = self.dw.objects(rgb, (0, *ANIMAL_CLASSES))
        return sorted((("person" if c == 0 else "animal", b, s) for b, s, c in rows), key=lambda r: -r[2])

    @property
    def animals(self):
        """Whether the animal model is installed."""
        import refpose
        try:
            return bool(refpose.find(*ANIMAL_MODEL))
        except FileNotFoundError:
            return False

    def pose(self, kind, rgb, box):
        """(names, points, score) for one box."""
        import refpose
        if kind == "person":
            return (_names(), *self.dw.keypoints(rgb, box))
        if self._animal is None:
            from startup_env import load_onnxruntime
            ort = load_onnxruntime()
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = self.threads
            self._animal = ort.InferenceSession(str(refpose.find(*ANIMAL_MODEL)), sess_options=opts,
                                                providers=["CPUExecutionProvider"])
        return (list(ANIMAL_POINTS), *refpose.decode_points(self._animal, rgb, box, (256, 256)))


def posed(estimator, kind, rgb, box):
    """Points of one box from the picture and its mirror: (names, points, confidence, side_agreement).

    Where both passes agree their mean is used, otherwise the first pass with a lower confidence. `side_agreement` is
    the share of left/right pairs whose sides both passes give the same way."""
    import numpy as np

    box = np.asarray(box, np.float32)
    w = rgb.shape[1]
    names, points, score = estimator.pose(kind, rgb, box)
    flipped = np.array([w - box[2], box[1], w - box[0], box[3]], np.float32)
    _, back, back_score = estimator.pose(kind, np.ascontiguousarray(rgb[:, ::-1]), flipped)
    order = _mirror_order(names)
    back = np.stack([w - back[:, 0], back[:, 1]], 1)[order]
    back_score = back_score[order]
    size = max(1.0, float(max(box[2] - box[0], box[3] - box[1])))
    moved = np.linalg.norm(points - back, axis=1) / size
    conf = np.clip((score + back_score) / 2, 0, 1) / (1 + (moved / MIRROR_SCALE) ** 2)
    close = moved <= MIRROR_SCALE
    points = np.where(close[:, None], (points + back) / 2, points)
    votes = []
    for i, name in enumerate(names[:23]):
        if name.startswith("l_") and "r_" + name[2:] in names[:23]:
            j = names.index("r_" + name[2:])
            same = np.linalg.norm(points[[i, j]] - back[[i, j]], axis=1).sum()
            cross = np.linalg.norm(points[[i, j]] - back[[j, i]], axis=1).sum()
            votes.append(same <= cross)
    return names, points, conf, float(np.mean(votes)) if votes else 1.0


# -- geometry -------------------------------------------------------------------------------------
def symmetry(mask, *, step=2.0):
    """Best mirror axis through the centroid: (angle in degrees, score). 90 is an upright axis, y down.

    The score is the overlap (intersection over union) of the mask with its reflection. Between equally good axes the
    one nearest upright wins."""
    import cv2
    import numpy as np

    ys, xs = np.nonzero(mask)
    side = 160
    scale = (side * 0.46) / max(1.0, float(np.hypot(xs - xs.mean(), ys - ys.mean()).max()))
    move = np.array([[scale, 0, side / 2 - scale * xs.mean()], [0, scale, side / 2 - scale * ys.mean()]], np.float32)
    small = cv2.warpAffine(mask.astype(np.float32), move, (side, side), flags=cv2.INTER_AREA if scale < 1 else 1)

    def score(angle, shift=0.0):
        t = np.deg2rad(angle)
        c, s = np.cos(2 * t), np.sin(2 * t)
        n = shift * 2 * np.array([-np.sin(t), np.cos(t)])
        o = side / 2
        m = np.array([[c, s, o - c * o - s * o + n[0]], [s, -c, o - s * o + c * o + n[1]]], np.float32)
        other = cv2.warpAffine(small, m, (side, side))
        return float(np.minimum(small, other).sum() / max(1e-6, np.maximum(small, other).sum()))
    coarse = [(score(a), a) for a in np.arange(0, 180, step)]
    top = max(coarse)[0]
    # Shapes such as ellipses have several mirror axes: of the near-equal ones take the one nearest upright.
    best = min((row for row in coarse if row[0] >= top - 0.02), key=lambda row: (abs(row[1] - 90) // 15, -row[0]))
    fine = max((score(a), a) for a in np.arange(best[1] - step, best[1] + step + 0.01, 0.25))
    return float(fine[1] % 180), fine[0]


def contacts(mask, *, tolerance=0.02):
    """Ground contacts: the middle of each separate stretch of the outline's underside within `tolerance` of the
    subject's height of its lowest pixel. Returns [(x, y, width)] left to right."""
    import numpy as np
    from scipy import ndimage

    ys, xs = np.nonzero(mask)
    top, low = int(ys.min()), int(ys.max())
    reach = max(1, round(tolerance * (low - top + 1)))
    labels, n = ndimage.label(mask[low - reach:low + 1].any(0))
    out = []
    for i in range(1, n + 1):
        cols = np.nonzero(labels == i)[0]
        band = mask[low - reach:low + 1, cols]
        out.append((float(cols.mean() + 0.5), float(low - reach + np.nonzero(band.any(1))[0].max() + 1), int(len(cols))))
    wide = max(c[2] for c in out)
    return [c for c in out if c[2] >= max(2, 0.08 * wide)]


def geometry(mask):
    """Points and axes of one mask: {"points", "axis", "symmetry", "contacts", "box", "area"}."""
    import numpy as np

    mask = np.asarray(mask, bool)
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    cx, cy = float(xs.mean() + 0.5), float(ys.mean() + 0.5)

    def point(x, y, confidence=1.0):
        return {"x": round(float(x), 1), "y": round(float(y), 1), "confidence": round(float(confidence), 3),
                "source": "mask"}
    points = {"centroid": point(cx, cy), "top": point(np.median(xs[ys == y0]) + 0.5, y0),
              "bottom": point(np.median(xs[ys == y1 - 1]) + 0.5, y1), "left": point(x0, np.median(ys[xs == x0]) + 0.5),
              "right": point(x1, np.median(ys[xs == x1 - 1]) + 0.5)}
    if min(x0, y0) == 0 or y1 == mask.shape[0] or x1 == mask.shape[1]:       # cut by the canvas: not a true extreme
        for name, cut in (("left", x0 == 0), ("top", y0 == 0), ("right", x1 == mask.shape[1]),
                          ("bottom", y1 == mask.shape[0])):
            if cut:
                points[name]["confidence"] = 0.3
    cov = np.cov(np.stack([xs, ys]).astype(np.float64)) if len(xs) > 2 else np.eye(2)
    values, vectors = np.linalg.eigh(cov)
    along = vectors[:, 1]
    ratio = float(np.sqrt(max(values[1], 1e-9) / max(values[0], 1e-9)))
    reach = (np.stack([xs + 0.5 - cx, ys + 0.5 - cy], 1) @ along)
    axis = {"angle": round(float(np.degrees(np.arctan2(along[1], along[0])) % 180), 1), "elongation": round(ratio, 2),
            "from": [round(float(cx + along[0] * reach.min()), 1), round(float(cy + along[1] * reach.min()), 1)],
            "to": [round(float(cx + along[0] * reach.max()), 1), round(float(cy + along[1] * reach.max()), 1)]}
    angle, score = symmetry(mask)
    rows = contacts(mask)
    for i, (x, y, _) in enumerate(rows):
        points[f"contact_{i}"] = point(x, y, 0.3 if y1 == mask.shape[0] else 1.0)
    return {"box": [x0, y0, x1, y1], "area": int(len(xs)), "points": points, "axis": axis,
            "symmetry": {"angle": round(angle, 1), "score": round(score, 3), "through": [round(cx, 1), round(cy, 1)]}}


def silhouette(rgba):
    """(mask, how) from transparency or a flat backdrop, else (None, "none")."""
    import numpy as np
    import design_views

    if (rgba[..., 3] < 250).mean() > 0.01:
        return rgba[..., 3] >= 128, "alpha"
    _, mask, _ = design_views.extract_foreground(rgba)
    mask = np.asarray(mask, bool)
    edge = lambda a: np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])  # noqa: E731
    rim, colours = edge(mask), edge(rgba[..., :3]).astype(float)
    if mask.mean() <= 0.005 or rim.mean() >= 0.3:       # on a busy picture the border counts as foreground
        return None, "none"
    colours = colours[~rim]
    away = np.abs(colours - np.median(colours, axis=0)).max(1)      # sky over ground is a scene, not a backdrop
    return (mask, "backdrop") if np.percentile(away, 90) <= FLAT_BACKDROP else (None, "none")


def _is_scene(mask, subjects):
    """A drawn sky or ground on white paper also stands on a flat backdrop, but its outline is not the figure's."""
    import numpy as np

    if not subjects:
        return False
    away = np.array(mask)
    area = 0
    for s in subjects:
        x0, y0, x1, y1 = s["box"]
        area += (x1 - x0) * (y1 - y0)
        dx, dy = 0.35 * (x1 - x0), 0.35 * (y1 - y0)         # room for a cape, a weapon or a raised hand
        away[max(0, int(y0 - dy)):int(y1 + dy), max(0, int(x0 - dx)):int(x1 + dx)] = False
    # For a tall figure the padding can cover the page even when most ink is outside the figure.
    ink = mask.sum()
    return ink > 2 * area or away.sum() > 0.6 * ink


# -- entry ----------------------------------------------------------------------------------------
def _box_of(mask):
    import numpy as np
    ys, xs = np.nonzero(mask)
    return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)] if len(xs) else None


def _wanted(name, parts):
    group = ("hands" if name.startswith(("l_", "r_")) and name[2:].startswith(("hand_", *(f + "_" for f in FINGERS)))
             else "face" if name[-1].isdigit() else "body")
    return group in parts


def _subject(estimator, kind, rgb, box, score, how, parts, floor):
    names, points, conf, sides = posed(estimator, kind, rgb, box)
    rows = {n: {"x": round(float(p[0]), 1), "y": round(float(p[1]), 1), "confidence": round(float(c), 3),
                "source": "pose"}
            for n, p, c in zip(names, points, conf) if c >= floor and (kind == "animal" or _wanted(n, parts))}
    for name, a, b in (("neck", "l_shoulder", "r_shoulder"), ("pelvis", "l_hip", "r_hip")):
        if name not in rows and a in rows and b in rows and "body" in parts:
            rows[name] = {"x": round((rows[a]["x"] + rows[b]["x"]) / 2, 1), "y": round((rows[a]["y"] + rows[b]["y"]) / 2, 1),
                          "confidence": min(rows[a]["confidence"], rows[b]["confidence"]), "source": "between"}
    body = [float(c) for n, c in zip(names[:23], conf[:23])]
    return {"kind": kind, "box": [round(float(v), 1) for v in box], "score": round(float(score), 3), "found_by": how,
            "body_confidence": round(sum(body[:17]) / len(body[:17]), 3), "side_agreement": round(sides, 3),
            "points": rows}


def _softened(rgb, side=SOFT_SIDE):
    """The picture averaged down to `side` pixels and back up, at the same size."""
    import numpy as np
    from PIL import Image
    im = Image.fromarray(rgb)
    k = side / max(im.size)
    return rgb if k >= 1 else np.array(im.resize([max(1, round(v * k)) for v in im.size], Image.BOX).resize(im.size, Image.BICUBIC))


def _has_gpu_card() -> bool:
    try:
        import os
        import probe
        import setup_settings

        return (os.environ.get("CUDA_VISIBLE_DEVICES", "0").strip() not in ("", "-1")
                and setup_settings.configured_gpu_device() != "cpu"
                and bool(probe.nvidia()))
    except (OSError, RuntimeError, ValueError):
        return False


def suggest_engine(document: dict, *, has_gpu: bool | None = None, has_sam3d: bool | None = None) -> dict:
    """Measured engine suggestion from the picture's DWPose findings (no words inspected).

    Recommends `sam3d_body` when a GPU and weights are present and DWPose measured a missing person,
    multiple overlapping people, low body confidence, uncertain left/right sides, or missing core joints.
    """
    import body_joints

    people = [s for s in document.get("subjects", ()) if s.get("kind") == "person"]
    reasons: list[str] = []
    if not people:
        reasons.append("dwpose_found_no_person")
    else:
        if len(people) >= 2:
            reasons.append(f"multiple_people:{len(people)}")
        min_bc = min(float(s.get("body_confidence", 0.0)) for s in people)
        if min_bc < SUGGEST_MIN_BODY_CONF:
            reasons.append(f"low_body_confidence:{min_bc:.3f}")
        min_sa = min(float(s.get("side_agreement", 1.0)) for s in people)
        if min_sa < SUGGEST_MIN_SIDE_AGREEMENT:
            reasons.append(f"low_side_agreement:{min_sa:.3f}")
        min_core = min(
            sum(1 for n in body_joints.CORE_BODY_NAMES if float((s.get("points") or {}).get(n, {}).get("confidence", 0.0)) >= SUGGEST_CORE_FLOOR)
            for s in people
        )
        if min_core < SUGGEST_MIN_CORE_JOINTS:
            reasons.append(f"missing_core_joints:{min_core}/17")

    if not reasons:
        return {"engine": "dwpose", "reasons": ["dwpose_confident_single_person"]}
    gpu_ok = _has_gpu_card() if has_gpu is None else bool(has_gpu)
    weights_ok = (
        (body_joints.find_sam3d_body_weights() is not None and body_joints.find_comfy_root() is not None)
        if has_sam3d is None else bool(has_sam3d)
    )
    if not gpu_ok or not weights_ok:
        return {
            "engine": "dwpose",
            "reasons": [*reasons, "fallback_dwpose:no_gpu_or_sam3d_weights"],
        }
    return {"engine": "sam3d_body", "reasons": reasons}


def _is_animal_meta(la=None, trow=None, row=None) -> bool:
    """True when structured layer/tree/element metadata marks a part as an animal (never by English name)."""
    if la is not None:
        if getattr(la, "role", None) == "animal":
            return True
        src = getattr(la, "source", None) or {}
        if isinstance(src, dict) and (src.get("role") == "animal" or src.get("kind") == "animal"):
            return True
    if isinstance(trow, dict) and (trow.get("role") == "animal" or trow.get("kind") == "animal"):
        return True
    if isinstance(row, dict) and (row.get("role") == "animal" or row.get("kind") == "animal"):
        return True
    return False


def found_figures_from_layerset(layers, *, source_rgb=None, source_path=None) -> list[dict]:
    """Extract already-found human figure masks (including attached non-shadow children) from a LayerSet.

    Skips animal parts and verifies canvas size / `source_sha256` when `source_rgb` or `source_path` is supplied.
    """
    import hashlib
    import numpy as np

    h, w = layers.height, layers.width
    if source_rgb is not None:
        arr = np.asarray(source_rgb, dtype=np.uint8)
        if arr.shape[:2] != (h, w):
            raise ValueError("Input and layerset must have the same canvas size")
        saved_sha = (layers.source or {}).get("source_sha256")
        if isinstance(saved_sha, str) and saved_sha:
            rgb_sha = hashlib.sha256(np.ascontiguousarray(arr[..., :3]).tobytes()).hexdigest()
            file_sha = hashlib.sha256(Path(source_path).read_bytes()).hexdigest() if (source_path and Path(source_path).is_file()) else None
            if saved_sha not in (rgb_sha, file_sha):
                return []
    by_name = {la.name: la for la in layers.ordered()}
    parts = [p for p in (layers.tree or {}).get("parts") or () if isinstance(p, dict) and p.get("name")]
    tmap = {p["name"]: p for p in parts}

    def _is_animal(name: str) -> bool:
        cur, seen = name, set()
        while isinstance(cur, str) and cur not in seen:
            seen.add(cur)
            if _is_animal_meta(by_name.get(cur), tmap.get(cur)):
                return True
            cur = (tmap.get(cur) or {}).get("parent") or (tmap.get(cur) or {}).get("of")
        return False

    def _is_fig(name: str) -> bool:
        if _is_animal(name):
            return False
        la = by_name.get(name)
        p = tmap.get(name) or {}
        if p.get("role") in ("character", "figure"):
            return True
        if la is not None and la.role == "figure":
            return True
        return False

    def _root_of(name: str) -> str:
        cur, seen = name, {name}
        while cur in tmap and isinstance(tmap[cur].get("parent"), str) and tmap[cur]["parent"] not in seen:
            par = tmap[cur]["parent"]
            if _is_fig(par):
                cur = par
                seen.add(cur)
            else:
                break
        return cur

    # Collect top-level figure roots in stable layer/tree order.
    roots: list[str] = []
    for la in layers.ordered():
        if _is_fig(la.name):
            r = _root_of(la.name)
            if r not in roots:
                roots.append(r)
    for p in parts:
        nm = p["name"]
        if _is_fig(nm):
            r = _root_of(nm)
            if r not in roots:
                roots.append(r)

    out: list[dict] = []
    for root_name in roots:
        # Walk all non-shadow/non-reflection/non-animal descendants of this figure root.
        group = [root_name]
        seen = {root_name}
        frontier = [root_name]
        while frontier:
            cur = frontier.pop(0)
            for p in parts:
                pn = p["name"]
                if pn in seen or p.get("role") in ("shadow", "reflection") or _is_animal(pn):
                    continue
                if p.get("parent") == cur or p.get("of") == cur:
                    seen.add(pn)
                    group.append(pn)
                    frontier.append(pn)
            for la in layers.ordered():
                if la.name in seen or la.role == "shadow" or _is_animal(la.name):
                    continue
                if la.source and la.source.get("figure") == cur:
                    seen.add(la.name)
                    group.append(la.name)
                    frontier.append(la.name)

        mask = np.zeros((h, w), dtype=bool)
        for nm in group:
            la = by_name.get(nm)
            if la is not None and la.visible and la.blend == "normal" and la.role != "shadow":
                mask |= la.alpha > 0
        if not np.any(mask):
            continue
        ys, xs = np.nonzero(mask)
        box = [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]
        r_la = by_name.get(root_name)
        r_id = (r_la.id if r_la is not None else None) or (tmap.get(root_name) or {}).get("id")
        score = float((r_la.source or {}).get("score") or 1.0) if r_la is not None else 1.0
        entry = {"name": root_name, "box": box, "mask": mask, "score": score, "found_by": "layerset"}
        if r_id:
            entry["id"] = str(r_id)
        out.append(entry)
    return out


def found_figures_from_elements(elements_path: Path, size: tuple[int, int]) -> list[dict]:
    """Extract already-found human figure masks (including attached non-shadow children) from elements.json."""
    import numpy as np
    import layer_discover
    import layer_tree

    elements_path = Path(elements_path)
    rows, doc = layer_discover.load_elements(elements_path, size=size)
    tree = None
    if isinstance(doc.get("tree"), str) and doc["tree"]:
        tpath = elements_path.parent / doc["tree"]
        if tpath.is_file():
            tree = layer_tree.load(tpath)
    parts = [p for p in (tree or {}).get("parts") or () if isinstance(p, dict) and p.get("name")]
    tmap = {p["name"]: p for p in parts}
    by_name = {r["name"]: r for r in rows if r.get("name")}

    def _is_animal(name: str) -> bool:
        cur, seen = name, set()
        while isinstance(cur, str) and cur not in seen:
            seen.add(cur)
            if _is_animal_meta(trow=tmap.get(cur), row=by_name.get(cur)):
                return True
            cur = (tmap.get(cur) or {}).get("parent") or (tmap.get(cur) or {}).get("of") or (by_name.get(cur) or {}).get("parent")
        return False

    def _is_fig(name: str) -> bool:
        if _is_animal(name):
            return False
        r = by_name.get(name) or {}
        p = tmap.get(name) or {}
        return r.get("role") in ("figure", "character") or p.get("role") in ("figure", "character")

    def _root_of(name: str) -> str:
        cur, seen = name, {name}
        while True:
            par = (tmap.get(cur) or {}).get("parent") or (by_name.get(cur) or {}).get("parent")
            if isinstance(par, str) and par not in seen and _is_fig(par):
                cur = par
                seen.add(cur)
            else:
                break
        return cur

    roots: list[str] = []
    for r in rows:
        nm = r.get("name")
        if nm and _is_fig(nm):
            rt = _root_of(nm)
            if rt not in roots:
                roots.append(rt)
    for p in parts:
        nm = p["name"]
        if _is_fig(nm):
            rt = _root_of(nm)
            if rt not in roots:
                roots.append(rt)

    w, h = size
    out: list[dict] = []
    for root_name in roots:
        group = [root_name]
        seen = {root_name}
        frontier = [root_name]
        while frontier:
            cur = frontier.pop(0)
            for p in parts:
                pn = p["name"]
                if pn in seen or p.get("role") in ("shadow", "reflection") or _is_animal(pn):
                    continue
                if p.get("parent") == cur or p.get("of") == cur:
                    seen.add(pn)
                    group.append(pn)
                    frontier.append(pn)
            for r in rows:
                rn = r.get("name")
                if not rn or rn in seen or r.get("role") in ("shadow", "reflection") or _is_animal(rn):
                    continue
                tp = tmap.get(rn) or {}
                if r.get("parent") == cur or r.get("figure") == cur or tp.get("parent") == cur or tp.get("of") == cur:
                    seen.add(rn)
                    group.append(rn)
                    frontier.append(rn)
        mask = np.zeros((h, w), dtype=bool)
        for nm in group:
            r = by_name.get(nm)
            if r is not None and r.get("mask") is not None:
                mask |= np.asarray(r["mask"]) > 0.5
        if not np.any(mask):
            continue
        ys, xs = np.nonzero(mask)
        box = [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]
        r0 = by_name.get(root_name) or {}
        r_id = r0.get("id") or (tmap.get(root_name) or {}).get("id")
        score = float(r0.get("score") or 1.0)
        entry = {"name": root_name, "box": box, "mask": mask, "score": score, "found_by": "elements"}
        if r_id:
            entry["id"] = str(r_id)
        out.append(entry)
    return out


def detect(rgba, *, subject="auto", box=None, mask=None, parts=PARTS, min_confidence=0.3, estimator=None,
           engine="auto", priority=1, person_finder=None, pose_runner=None, figures=None):
    """The `artpipe.keypoints/1` document of one picture.

    `engine` selects `"dwpose"` (CPU ONNX), `"sam3d_body"` (SAM 3 masks + SAM 3D Body GPU, one pass per person),
    or `"auto"` (uses the default DWPose engine and reports any measured suggestion separately).
    `box` (x0, y0, x1, y1) or `mask` names one subject. Without them the detector finds people and animals; a figure it
    misses is tried on its silhouette (transparency or a flat backdrop), or on the whole frame without one. The geometry always describes the mask."""
    import numpy as np

    if engine not in ENGINES:
        raise ValueError(f"engine must be one of {ENGINES}")
    if subject not in SUBJECTS or set(parts) - set(PARTS):
        raise ValueError(f"subject must be one of {SUBJECTS} and parts from {PARTS}")
    if engine == "sam3d_body" and subject not in ("auto", "person"):
        raise ValueError("sam3d_body estimates human joints; use dwpose for animals or shape anchors")
    if engine == "sam3d_body" and set(parts) == {"face"}:
        raise ValueError("sam3d_body has no dense face landmarks; use dwpose for parts=[face]")
    rgba = np.asarray(rgba, np.uint8)
    h, w = rgba.shape[:2]
    caller_mask = mask is not None
    if mask is not None:
        mask, how = np.asarray(mask) >= 0.5, "caller"
        if mask.shape != (h, w):
            raise ValueError("mask must have the picture's size")
    else:
        mask, how = silhouette(rgba)
        if box is not None and mask is not None:
            keep = np.zeros_like(mask)
            x0, y0, x1, y1 = (int(round(v)) for v in box)
            keep[max(0, y0):y1, max(0, x0):x1] = True
            mask = mask & keep
    if mask is not None and not mask.any():
        mask, how = None, "none"
    alpha = rgba[..., 3:4].astype(np.float32) / 255
    rgb = np.ascontiguousarray(np.rint(rgba[..., :3] * alpha + 230 * (1 - alpha)).astype(np.uint8))
    subjects = []
    both = False
    engine_used = "none" if subject == "object" else engine
    engine_suggestion = None

    figures_reused = None
    if subject != "object" and engine == "sam3d_body":
        import body_joints
        pf = person_finder
        if pf is None and box is None and not caller_mask and figures:
            pf = lambda _p, _figs=list(figures): list(_figs)  # noqa: E731
            figures_reused = [str(f["name"]) for f in figures if f.get("name")]
        subjects = body_joints.detect_people(
            rgb, box=box, mask=mask if caller_mask else None, parts=tuple(parts),
            priority=priority, person_finder=pf, pose_runner=pose_runner, min_confidence=min_confidence,
        )
        engine_used = "sam3d_body"
    elif subject != "object":
        est = estimator or Estimator()
        both = subject == "auto" and est.animals
        given = box if box is not None else _box_of(mask) if how == "caller" else None
        if given is not None:
            rows = [("person" if subject == "auto" else subject, given, 1.0, "caller")]
            if both:
                rows.append(("animal", given, 1.0, "caller"))
        else:
            rows = [(k, b, s, "detector") for k, b, s in est.found(rgb) if k == subject or both or (subject == "auto" and k == "person")]
        if not rows:
            where, by = (_box_of(mask), "silhouette") if mask is not None else ([0.0, 0.0, float(w), float(h)], "frame")
            tries = ("person", "animal") if both else ("person" if subject == "auto" else subject,)
            rows = [(k, where, 0.0, by) for k in tries]
        subjects = [_subject(est, *row[:1], rgb, *row[1:], parts, min_confidence) for row in rows]
        if rows[0][3] in ("silhouette", "frame") and max(s["body_confidence"] for s in subjects) < UNSURE:
            soft = _softened(rgb)               # hard pixel blocks defeat the pose models; a softened copy often reads
            again = [_subject(est, *row[:1], soft, *row[1:], parts, min_confidence) for row in rows]
            subjects = [max(a, b, key=lambda s: s["body_confidence"]) for a, b in zip(subjects, again)]
        for i, row in enumerate(rows):          # an unsure pose may be the other kind: drawn people pass for animals
            if both and row[3] == "detector" and subjects[i]["body_confidence"] < UNSURE:
                other = _subject(est, "animal" if row[0] == "person" else "person", rgb, *row[1:], parts, min_confidence)
                subjects[i] = max(subjects[i], other, key=lambda s: s["body_confidence"])
        if subject == "auto" and rows and rows[0][3] in ("caller", "silhouette", "frame"):
            best = max(subjects, key=lambda s: s["body_confidence"])
            subjects = [best] if best["body_confidence"] >= FALLBACK_SCORE else []
        subjects = [s for s in subjects if s["body_confidence"] >= min_confidence]      # a box without a pose
        engine_used = "dwpose"
        if engine == "auto" and subject in ("auto", "person"):
            engine_suggestion = suggest_engine({"subjects": subjects})

    if how == "backdrop" and _is_scene(mask, [s for s in subjects if s["found_by"] == "detector"]):
        mask, how = None, "none"
    document = {"schema": SCHEMA, "size": [w, h], "mask": how, "engine": engine_used, "subjects": subjects,
                "geometry": geometry(mask) if mask is not None else None}
    if figures_reused:
        document["figures_reused"] = figures_reused
    if engine_suggestion is not None:
        document["engine_suggestion"] = engine_suggestion
    document["engine_reason"] = ("shape anchors requested" if subject == "object" else
                                 "auto uses the default CPU engine; suggestions require explicit selection"
                                 if engine == "auto" else "caller selected the engine")
    if engine_used == "sam3d_body" and "face" in parts:
        document["face"] = "Dense face landmarks are unavailable in SAM 3D Body; use dwpose for those."
    if subject == "auto" and not both and engine_used != "sam3d_body":
        document["animals"] = "not checked: the animal model is missing; ./art install --component rtmpose-ap10k fetches it"
    return document


# -- pivots ---------------------------------------------------------------------------------------
# Part -> the joint it turns about, for rig part names and coarse ones. `_l`/`_r` parts use the same side's joint.
PIVOT_JOINT = {"arm": "shoulder", "upper_arm": "shoulder", "sleeve": "shoulder", "forearm": "elbow", "hand": "wrist", "leg": "hip",
               "foot": "ankle"}
PIVOT_POINT = {"neck": "neck", "torso": "pelvis", "body": "pelvis"}


def layer_pivots(layers, document, *, min_confidence=0.35):
    """`LayerSet.pivots()` with trusted joints in place of overlap guesses.

    Works both for rig-schema layer names (`arm_l`, `leg_r`, ...) and for ANY arbitrary layer name that
    hangs on a detected person (`sam3d_body` or `dwpose` skeleton): a child layer touching its carrier/parent
    pivots at the trusted skeleton joint nearest the contact zone; a root body layer pivots at the pelvis/neck.

    Returns {name: {x, y, source, parent, confidence}}; `confidence` is None for the layer set's own hints.
    """
    import numpy as np
    from scipy import ndimage
    import layerset

    hints = {name: {**hint, "confidence": None} for name, hint in layers.pivots().items()}
    subjects_all = list(document.get("subjects") or ())
    people = [s for s in subjects_all if s.get("kind") == "person"]
    animals = [s for s in subjects_all if s.get("kind") == "animal"]
    if not people:
        return hints
    eng_source = str(document.get("engine") or "keypoint")
    parts_list = [p for p in (layers.tree or {}).get("parts", ()) if isinstance(p, dict) and p.get("name")]
    tree_rows = {p["name"]: p for p in parts_list}
    by_name = {la.name: la for la in layers.ordered()}
    h, w = layers.height, layers.width
    core_body = {
        "neck", "pelvis", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist",
        "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle",
    }

    def _person_joints(subj):
        pts = dict(subj.get("points") or {})
        if "pelvis" not in pts and "l_hip" in pts and "r_hip" in pts:
            lh, rh = pts["l_hip"], pts["r_hip"]
            pts["pelvis"] = {
                "x": round((float(lh["x"]) + float(rh["x"])) / 2.0, 1),
                "y": round((float(lh["y"]) + float(rh["y"])) / 2.0, 1),
                "confidence": min(float(lh.get("confidence", 0.0)), float(rh.get("confidence", 0.0))),
                "seen": lh.get("seen", True) and rh.get("seen", True),
            }
        return {
            jn: p for jn, p in pts.items()
            if jn in core_body and isinstance(p, dict)
            and p.get("seen") is not False and p.get("in_mask") is not False
            and float(p.get("confidence") or 0.0) >= min_confidence
        }

    def _box_share(box_a, box_b) -> float:
        ax0, ay0, ax1, ay1 = [float(v) for v in box_a]
        bx0, by0, bx1, by1 = [float(v) for v in box_b]
        ix0, iy0, ix1, iy1 = max(ax0, bx0), max(ay0, by0), min(ax1, bx1), min(ay1, by1)
        if ix1 <= ix0 or iy1 <= iy0:
            return 0.0
        return ((ix1 - ix0) * (iy1 - iy0)) / max(1.0, (ax1 - ax0) * (ay1 - ay0))

    def _box_iou(box_a, box_b) -> float:
        ax0, ay0, ax1, ay1 = [float(v) for v in box_a]
        bx0, by0, bx1, by1 = [float(v) for v in box_b]
        ix0, iy0, ix1, iy1 = max(ax0, bx0), max(ay0, by0), min(ax1, bx1), min(ay1, by1)
        if ix1 <= ix0 or iy1 <= iy0:
            return 0.0
        inter = (ix1 - ix0) * (iy1 - iy0)
        union = (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter
        return inter / max(1.0, union)

    person_data = [(s, _person_joints(s)) for s in people]
    ordered_layers = layers.ordered()
    z_idx = {la.name: i for i, la in enumerate(ordered_layers)}

    def _is_animal_name(nm: str) -> bool:
        cur, seen = nm, set()
        while isinstance(cur, str) and cur not in seen:
            seen.add(cur)
            if _is_animal_meta(by_name.get(cur), tree_rows.get(cur)):
                return True
            tr = tree_rows.get(cur) or {}
            cur = tr.get("parent") or tr.get("of")
        return False

    def _is_char_name(nm: str) -> bool:
        if _is_animal_name(nm):
            return False
        la = by_name.get(nm)
        tr = tree_rows.get(nm) or {}
        return (la is not None and la.role == "figure") or tr.get("role") in ("character", "figure")

    def _char_root_of(nm: str) -> str:
        cur, seen = nm, {nm}
        while cur in tree_rows:
            par = tree_rows[cur].get("parent")
            if isinstance(par, str) and par not in seen and _is_char_name(par):
                cur = par
                seen.add(cur)
            else:
                break
        return cur

    # Collect top-level non-animal character roots (including non-raster group roots).
    char_roots: list[str] = []
    for la in ordered_layers:
        if _is_char_name(la.name):
            rt = _char_root_of(la.name)
            if rt not in char_roots:
                char_roots.append(rt)
    for p in parts_list:
        nm = p["name"]
        if _is_char_name(nm):
            rt = _char_root_of(nm)
            if rt not in char_roots:
                char_roots.append(rt)

    # Build union mask, bbox, and ID for each character root from all its non-shadow descendants.
    char_masks: dict[str, np.ndarray] = {}
    char_boxes: dict[str, tuple[float, float, float, float]] = {}
    char_ids: dict[str, str | None] = {}
    char_z_min: dict[str, int] = {}
    for root_name in char_roots:
        group = [root_name]
        seen = {root_name}
        frontier = [root_name]
        while frontier:
            cur = frontier.pop(0)
            for p in parts_list:
                pn = p["name"]
                if pn in seen or p.get("role") in ("shadow", "reflection") or _is_animal_name(pn):
                    continue
                if p.get("parent") == cur or p.get("of") == cur:
                    seen.add(pn)
                    group.append(pn)
                    frontier.append(pn)
            for la in ordered_layers:
                if la.name in seen or la.role == "shadow" or _is_animal_name(la.name):
                    continue
                if la.source and la.source.get("figure") == cur:
                    seen.add(la.name)
                    group.append(la.name)
                    frontier.append(la.name)
        umask = np.zeros((h, w), dtype=bool)
        zs = []
        for nm in group:
            la = by_name.get(nm)
            if la is not None and la.visible and la.blend == "normal" and la.role != "shadow":
                umask |= la.alpha >= 128
                zs.append(z_idx[nm])
        if np.any(umask):
            ys, xs = np.nonzero(umask)
            char_masks[root_name] = umask
            char_boxes[root_name] = (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))
            char_z_min[root_name] = min(zs)
        r_la = by_name.get(root_name)
        char_ids[root_name] = (r_la.id if r_la is not None else None) or (tree_rows.get(root_name) or {}).get("id")

    # One-to-one ownership binding between detected people (`s_idx`) and character roots (`c_name`).
    subj_to_char: dict[int, str] = {}
    char_to_subj: dict[str, int] = {}
    # Pass 1: exact carried figure name or figure ID from reused masks.
    for s_idx, (subj, _) in enumerate(person_data):
        fig_nm = subj.get("figure")
        fig_id = subj.get("figure_id")
        matched_c = None
        if isinstance(fig_nm, str) and fig_nm in char_roots and fig_nm not in char_to_subj:
            matched_c = fig_nm
        elif isinstance(fig_id, str) and fig_id:
            for c_name in char_roots:
                if c_name not in char_to_subj and char_ids.get(c_name) == fig_id:
                    matched_c = c_name
                    break
        if matched_c is not None:
            subj_to_char[s_idx] = matched_c
            char_to_subj[matched_c] = s_idx
    # Pass 2: greedy bipartite match for remaining unlabelled people using joints-in-mask + bbox IoU.
    pairs: list[tuple[float, int, str]] = []
    for s_idx, (subj, jmap) in enumerate(person_data):
        if s_idx in subj_to_char:
            continue
        sbox = [float(v) for v in subj["box"]]
        for c_name in char_roots:
            if c_name in char_to_subj or c_name not in char_boxes:
                continue
            iou = _box_iou(sbox, char_boxes[c_name])
            cmask = char_masks[c_name]
            if jmap:
                hits = sum(
                    1 for p in jmap.values()
                    if 0 <= int(round(p["y"])) < h and 0 <= int(round(p["x"])) < w
                    and cmask[int(round(p["y"])), int(round(p["x"]))]
                )
                j_share = hits / len(jmap)
            else:
                j_share = 0.0
            score = 0.6 * j_share + 0.4 * iou if jmap else iou
            if max(iou, j_share) >= 0.15 and score >= 0.15:
                pairs.append((score, s_idx, c_name))
    pairs.sort(key=lambda t: (-t[0], t[1], t[2]))
    for _score, s_idx, c_name in pairs:
        if s_idx not in subj_to_char and c_name not in char_to_subj:
            subj_to_char[s_idx] = c_name
            char_to_subj[c_name] = s_idx

    def _owner_char(la) -> str | None:
        cur, seen = la.name, set()
        while isinstance(cur, str) and cur not in seen:
            seen.add(cur)
            if _is_char_name(cur):
                return _char_root_of(cur)
            tr = tree_rows.get(cur) or {}
            cur = tr.get("parent") or tr.get("of")
        fig_src = (la.source or {}).get("figure")
        if isinstance(fig_src, str) and fig_src in char_roots:
            return fig_src
        pref_matches = [c for c in char_roots if la.name.startswith(f"{c}_")]
        if len(pref_matches) == 1:
            return pref_matches[0]
        return None

    for layer in ordered_layers:
        part = layerset.schema_part(layer.name) or layer.name
        area = layer.bbox()
        if area is None or layer.name not in hints:
            continue
        # Animals NEVER get human joints.
        if _is_animal_name(layer.name):
            continue
        owner_char = _owner_char(layer)
        # If no character owns this layer and an animal subject fits it at least as well as any person, never give human joints.
        if owner_char is None and animals:
            best_a_ov = max((_box_share(area, a["box"]) for a in animals), default=0.0)
            best_p_ov = max((_box_share(area, p["box"]) for p in people), default=0.0)
            if best_a_ov >= 0.25 and best_a_ov >= best_p_ov:
                continue

        owner_sidx = char_to_subj.get(owner_char) if owner_char is not None else None
        # If this layer belongs to a character that has no matched person, do NOT steal another person's joints!
        if owner_char is not None and owner_sidx is None:
            continue

        x0, y0, x1, y1 = area
        slack = 0.1 * max(x1 - x0, y1 - y0)
        # 1. Exact rig-schema match when the layer follows RIG_PARTS naming (strictly owner-scoped!).
        stem, _, side = part.rpartition("_")
        joint = f"{side}_{PIVOT_JOINT[stem]}" if side in ("l", "r") and stem in PIVOT_JOINT else PIVOT_POINT.get(part)
        if joint:
            if owner_sidx is not None:
                cand_people = [people[owner_sidx]]
            else:
                ranked = sorted(
                    ((_box_share(area, s["box"]), idx, s) for idx, s in enumerate(people)),
                    key=lambda t: (-t[0], t[1]),
                )
                cand_people = [s for ov, _, s in ranked if ov >= 0.2] or people
            rows = []
            for s in cand_people:
                pt = (s.get("points") or {}).get(joint)
                if not isinstance(pt, dict):
                    continue
                if (pt.get("seen") is not False and pt.get("in_mask") is not False
                        and float(pt.get("confidence") or 0.0) >= max(min_confidence, 0.5)
                        and x0 - slack <= pt["x"] <= x1 + slack and y0 - slack <= pt["y"] <= y1 + slack):
                    rows.append((s, pt))
                    if owner_sidx is None and len(cand_people) > 1:
                        break  # prefer best-overlapping person over a higher-confidence joint from another person
            if rows:
                _s, best = max(rows, key=lambda pair: float(pair[1]["confidence"]))
                upd = dict(x=round(float(best["x"]), 1), y=round(float(best["y"]), 1),
                           source="keypoint", confidence=float(best["confidence"]), guess=False)
                if owner_char is not None:
                    upd["figure"] = owner_char
                hints[layer.name].update(upd)
            continue

        # 2. Geometric skeleton match for ANY layer name hanging on a person (zero English-word reliance).
        if layer.role in ("background", "shadow"):
            continue
        la_mask = layer.alpha >= 128
        if not la_mask.any():
            continue

        if owner_sidx is not None:
            best_sidx = owner_sidx
            best_subj, best_joints = person_data[owner_sidx]
            if not best_joints:
                continue
        else:
            # No tree ownership: pick person whose box overlaps this layer most strongly (reported as a guess!).
            best_sidx, best_subj, best_joints, best_ov = None, None, None, 0.0
            for s_idx, (subj, jmap) in enumerate(person_data):
                if not jmap:
                    continue
                share = _box_share(area, subj["box"])
                if share >= 0.35 and share > best_ov:
                    best_sidx, best_ov, best_subj, best_joints = s_idx, share, subj, jmap
            if not best_joints:
                continue
            matched_c = subj_to_char.get(best_sidx)
            if matched_c is not None and matched_c in char_masks:
                if z_idx[layer.name] < char_z_min[matched_c]:
                    continue
                if not np.any(ndimage.binary_dilation(la_mask, iterations=4) & char_masks[matched_c]):
                    continue

        # Check contact with parent layer (or character root).
        trow = tree_rows.get(layer.name) or {}
        parent_name = trow.get("parent")
        parent_la = by_name.get(parent_name) if isinstance(parent_name, str) else None
        contact_xy = None
        if parent_la is not None and parent_la.name != layer.name:
            meet = ndimage.binary_dilation(la_mask, iterations=3) & (parent_la.alpha >= 128)
            if meet.any():
                my, mx = np.nonzero(meet)
                contact_xy = (float(mx.mean()), float(my.mean()))

        pad_j = max(8.0, 0.25 * max(x1 - x0, y1 - y0))
        near_joints = [
            (jn, p) for jn, p in best_joints.items()
            if (x0 - pad_j <= p["x"] <= x1 + pad_j) and (y0 - pad_j <= p["y"] <= y1 + pad_j)
        ]
        if not near_joints:
            continue
        if contact_xy is not None:
            cx, cy = contact_xy
            chosen_name, chosen_pt = min(near_joints, key=lambda kv: (kv[1]["x"] - cx) ** 2 + (kv[1]["y"] - cy) ** 2)
        else:
            # Root/whole layer on person: prefer pelvis, then neck, else highest-confidence joint inside alpha.
            inside = [(jn, p) for jn, p in near_joints
                      if 0 <= int(round(p["y"])) < h and 0 <= int(round(p["x"])) < w
                      and la_mask[int(round(p["y"])), int(round(p["x"]))]]
            pool = inside or near_joints
            pref = next(((jn, p) for jn, p in pool if jn == "pelvis"), None) or \
                   next(((jn, p) for jn, p in pool if jn == "neck"), None)
            chosen_name, chosen_pt = pref if pref is not None else max(pool, key=lambda kv: float(kv[1].get("confidence") or 0.0))

        # A pivot matched ONLY by overlapping boxes (without tree ownership) is explicitly reported as a guess!
        is_box_guess = owner_char is None
        upd = {
            "x": round(float(chosen_pt["x"]), 1),
            "y": round(float(chosen_pt["y"]), 1),
            "source": f"{eng_source}_box_guess" if is_box_guess else eng_source,
            "parent": parent_name if isinstance(parent_name, str) else hints[layer.name].get("parent"),
            "confidence": round(float(chosen_pt.get("confidence") or 0.0), 4),
            "joint": chosen_name,
            "guess": is_box_guess,
        }
        if owner_char is not None:
            upd["figure"] = owner_char
        if is_box_guess:
            upd["reason"] = "matched only by overlapping bounding box, no tree ownership"
        hints[layer.name].update(upd)
    return hints


# -- files ----------------------------------------------------------------------------------------
BONES = (("nose", "neck"), ("neck", "pelvis"), ("l_shoulder", "r_shoulder"), ("l_hip", "r_hip"),
         *((f"{s}_{a}", f"{s}_{b}") for s in "lr" for a, b in (
             ("shoulder", "elbow"), ("elbow", "wrist"), ("hip", "knee"), ("knee", "ankle"), ("ankle", "big_toe"),
             ("ankle", "heel"), ("elbow", "front_paw"), ("knee", "back_paw"),
             *((f"{f}_{i}", f"{f}_{i + 1}") for f in FINGERS for i in (1, 2, 3)))),
         *((f"{s}_hand_wrist", f"{s}_{f}_1") for s in "lr" for f in FINGERS),
         ("neck", "l_hip"), ("neck", "r_hip"), ("neck", "tail_root"))
LEFT, RIGHT, MIDDLE, SHAPE = (230, 60, 40), (30, 110, 240), (20, 170, 90), (180, 60, 200)


def preview(rgba, document):
    """The picture with its points: subject's left red, right blue, middle green, geometry purple; faint = unsure."""
    import numpy as np
    from PIL import Image, ImageDraw

    a = rgba[..., 3:4] / 255.0
    base = np.rint((rgba[..., :3] * a + 255 * (1 - a)) * 0.75 + 64).clip(0, 255).astype(np.uint8)
    image = Image.fromarray(base)
    draw = ImageDraw.Draw(image, "RGBA")
    for sub in document["subjects"]:
        pts, animal = sub["points"], sub["kind"] == "animal"
        size = max(sub["box"][2] - sub["box"][0], sub["box"][3] - sub["box"][1])
        colour = lambda n: LEFT if n.startswith("l_") else RIGHT if n.startswith("r_") else MIDDLE  # noqa: E731
        for p, q in BONES:
            if p in pts and q in pts and not (p == "neck" and q.endswith("hip") and not animal):
                fade = int(60 + 195 * min(pts[p]["confidence"], pts[q]["confidence"]))
                small = any(f in p for f in FINGERS) or "hand_" in p
                draw.line([pts[p]["x"], pts[p]["y"], pts[q]["x"], pts[q]["y"]], fill=(*colour(q), fade),
                          width=max(1, round(size / (500 if small else 180))))
        for name, p in pts.items():
            r = max(1.0, size / (600 if name[-1].isdigit() else 160))
            col = (*colour(name), int(60 + 195 * p["confidence"]))
            if p.get("seen") is False:
                # Covered joint: hollow ring (yellow outer ring when outside the figure's mask).
                draw.ellipse([p["x"] - r * 1.25, p["y"] - r * 1.25, p["x"] + r * 1.25, p["y"] + r * 1.25],
                             outline=col, width=max(2, round(r * 0.5)))
                if p.get("in_mask") is False:
                    draw.ellipse([p["x"] - r * 1.8, p["y"] - r * 1.8, p["x"] + r * 1.8, p["y"] + r * 1.8],
                                 outline=(255, 220, 0, 230), width=max(1, round(r * 0.35)))
            else:
                draw.ellipse([p["x"] - r, p["y"] - r, p["x"] + r, p["y"] + r], fill=col)
    geo = document["geometry"]
    if geo:
        import math
        size = max(geo["box"][2] - geo["box"][0], geo["box"][3] - geo["box"][1])
        r, wide = max(2.0, size / 110), max(1, round(size / 300))
        for name, p in geo["points"].items():
            shape = [p["x"] - r, p["y"] - r, p["x"] + r, p["y"] + r]
            (draw.rectangle if name.startswith("contact") else draw.ellipse)(shape, outline=(*SHAPE, 255), width=wide + 1)
        t = math.radians(geo["symmetry"]["angle"])
        x, y = geo["symmetry"]["through"]
        draw.line([x - math.cos(t) * size * .55, y - math.sin(t) * size * .55, x + math.cos(t) * size * .55,
                   y + math.sin(t) * size * .55], fill=(*SHAPE, int(255 * geo["symmetry"]["score"])), width=wide)
    return image


def run_step(step, dest, resolve, estimator=None, *, pose_runner=None):
    """File wrapper used by the `keypoints` capability."""
    import numpy as np
    from PIL import Image
    import layer_steps

    dest = Path(dest)
    src_path = Path(resolve(step["input"]))
    source = layer_steps.load_source(src_path)
    mask = None
    if step.get("mask"):
        with Image.open(resolve(step["mask"])) as im:
            mask = np.asarray(im.convert("L"), np.float32) / 255
    loaded_layers = None
    figures = None
    if step.get("layerset"):
        import layerset
        loaded_layers = layerset.load(resolve(step["layerset"]))
        figures = found_figures_from_layerset(loaded_layers, source_rgb=source, source_path=src_path) or None
    elif step.get("elements"):
        figures = found_figures_from_elements(resolve(step["elements"]), size=(source.shape[1], source.shape[0])) or None
    document = detect(source, subject=step.get("subject", "auto"), box=step.get("box"), mask=mask,
                      parts=tuple(step.get("parts") or PARTS), min_confidence=step.get("min_confidence", 0.3),
                      estimator=estimator, engine=step.get("engine", "auto"), priority=int(step.get("priority", 1)),
                      pose_runner=pose_runner, figures=figures)
    if loaded_layers is not None:
        document["pivots"] = layer_pivots(loaded_layers, document)
    preview(source, document).save(dest / "preview.png")
    out = dest / "keypoints.json"
    out.write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")
    return out
