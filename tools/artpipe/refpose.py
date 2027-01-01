"""DWPose-L whole-body keypoints (COCO-WholeBody 133) on the CPU, and skeleton proportions fitted to them.

Weights (Apache-2.0, install component dwpose): models/detail/yolox_l.onnx and
models/detail/dw-ll_ucoco_384.onnx from yzd-v/DWPose. The pre- and post-processing follow the
public DWPose ONNX pipeline (YOLOX-L person box, 288x384 affine crop, SimCC argmax decoding).
"""

from __future__ import annotations

import os
from pathlib import Path

# COCO-WholeBody indices for the joints refset compares (subject's anatomical sides).
BODY = {"nose": 0, "l_eye": 1, "r_eye": 2, "l_ear": 3, "r_ear": 4, "l_shoulder": 5, "r_shoulder": 6,
        "l_elbow": 7, "r_elbow": 8, "l_wrist": 9, "r_wrist": 10, "l_hip": 11, "r_hip": 12,
        "l_knee": 13, "r_knee": 14, "l_ankle": 15, "r_ankle": 16, "l_big_toe": 17, "l_small_toe": 18,
        "l_heel": 19, "r_big_toe": 20, "r_small_toe": 21, "r_heel": 22}
L_HAND, R_HAND = range(91, 112), range(112, 133)
CHIN = 23 + 8   # point 8 of the 68-point face contour


def find(name, folder="detail"):
    import paths

    extra = [Path(p) for p in os.environ.get("ARTPIPE_EXTRA_MODELS", "").split(os.pathsep) if p]
    for models_dir in (*extra, paths.runtime_home / "models", paths.code_root / "models"):
        candidate = models_dir / folder / name
        if candidate.is_file():
            return candidate
    if folder != "detail":
        how = ("./art install --component rtmpose-ap10k fetches it" if folder == "keypoints-ap10k"
               else "docs/artpipe/LICENSES.md names its source")
        raise FileNotFoundError(f"models/{folder}/{name} not found; {how}")
    raise FileNotFoundError(f"models/detail/{name} not found; ./art install --component dwpose fetches it "
                            "(training data is research-only: ask before commercial use)")


def lacking():
    """None when the body finder can run, else what is missing and the commands that bring it."""
    from importlib.util import find_spec

    files = []
    for name in ("yolox_l.onnx", "dw-ll_ucoco_384.onnx"):
        try:
            find(name)
        except FileNotFoundError:
            files.append(f"models/detail/{name}")
    packages = [name for name in ("numpy", "cv2", "onnxruntime") if find_spec(name) is None]
    if not files and not packages:
        return None
    commands = (["./art install --component dwpose"] if files else []) + (["./art setup --tools --stage comfy"] if packages else [])
    terms = " (check training data terms before commercial use)" if files else ""
    return ", ".join(files + packages), " and ".join(commands) + terms


def decode_points(session, rgb, box, size):
    """(points, score) of a top-down SimCC pose model on one box; `size` is its input (width, height)."""
    import cv2
    import numpy as np
    mw, mh = size
    center = (box[:2] + box[2:]) / 2
    bw, bh = (box[2:] - box[:2]) * 1.25
    bw, bh = (bw, bw * mh / mw) if bw > bh * mw / mh else (bh * mw / mh, bh)
    s = mw / bw
    warp = np.array([[s, 0, mw / 2 - s * center[0]], [0, s, mh / 2 - s * center[1]]], np.float32)
    crop = cv2.warpAffine(rgb, warp, (mw, mh), flags=cv2.INTER_LINEAR).astype(np.float32)
    crop = (crop - [123.675, 116.28, 103.53]) / [58.395, 57.12, 57.375]
    sx, sy = session.run(None, {session.get_inputs()[0].name: crop.transpose(2, 0, 1)[None].astype(np.float32)})
    x, y = sx[0].argmax(1) / 2.0, sy[0].argmax(1) / 2.0
    score = np.minimum(sx[0].max(1), sy[0].max(1))
    points = (np.stack([x, y], 1) - [mw / 2, mh / 2]) / s + center
    return points, score


class DWPose:
    def __init__(self, threads=8):
        from startup_env import load_onnxruntime
        ort = load_onnxruntime()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        cpu = ["CPUExecutionProvider"]
        self.det = ort.InferenceSession(str(find("yolox_l.onnx")), sess_options=opts, providers=cpu)
        self.pose = ort.InferenceSession(str(find("dw-ll_ucoco_384.onnx")), sess_options=opts, providers=cpu)

    def people(self, rgb):
        """[(box, score)] of the people found."""
        return [(box, score) for box, score, _ in self.objects(rgb, (0,))]

    def objects(self, rgb, classes):
        """[(box, score, class)] for the wanted COCO class indices, overlapping boxes merged."""
        import cv2
        import numpy as np
        h, w = rgb.shape[:2]
        r = min(640 / h, 640 / w)
        canvas = np.full((640, 640, 3), 114, np.uint8)
        canvas[:int(h * r), :int(w * r)] = cv2.resize(rgb, (int(w * r), int(h * r)), interpolation=cv2.INTER_LINEAR)
        out = self.det.run(None, {self.det.get_inputs()[0].name: canvas.transpose(2, 0, 1)[None].astype(np.float32)})[0][0]
        grids, strides = [], []
        for stride in (8, 16, 32):
            n = 640 // stride
            xv, yv = np.meshgrid(np.arange(n), np.arange(n))
            grids.append(np.stack((xv, yv), 2).reshape(-1, 2))
            strides.append(np.full((n * n, 1), stride))
        grids, strides = np.concatenate(grids), np.concatenate(strides)
        xy = (out[:, :2] + grids) * strides
        wh = np.exp(out[:, 2:4]) * strides
        boxes = np.concatenate([xy - wh / 2, xy + wh / 2], 1) / r
        of_class = out[:, 5 + np.asarray(classes)]
        kind = np.asarray(classes)[of_class.argmax(1)]
        scores = out[:, 4] * of_class.max(1)
        keep = scores > 0.3
        boxes, scores, kind = boxes[keep], scores[keep], kind[keep]
        xywh = np.concatenate([boxes[:, :2], boxes[:, 2:] - boxes[:, :2]], 1)
        order = cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), 0.3, 0.45)
        return [(np.clip(boxes[i], 0, [w, h, w, h]), float(scores[i]), int(kind[i]))
                for i in np.array(order).reshape(-1)]

    def keypoints(self, rgb, box):
        return decode_points(self.pose, rgb, box, (288, 384))

    def __call__(self, rgb, min_conf=0.3, fallback_box=None):
        """Largest detected person: {"body": {name: (x, y)}, "l_hand": [...]|None, "r_hand": ..., "people": n}.

        Stylised figures can escape the person detector; `fallback_box` (the silhouette box of a
        figure on a plain background) is used then, and `people` stays 0 to record it."""
        import numpy as np
        found = self.people(rgb)
        if not found and fallback_box is None:
            return {"body": {}, "l_hand": None, "r_hand": None, "chin": None, "people": 0}
        if found:
            box = max(found, key=lambda f: float(np.prod(f[0][2:] - f[0][:2])))[0]
        else:
            box = np.asarray(fallback_box, np.float32)
        pts, conf = self.keypoints(rgb, box)
        body = {n: (float(pts[i][0]), float(pts[i][1])) for n, i in BODY.items() if conf[i] >= min_conf}
        hand = lambda idx: ([(float(pts[i][0]), float(pts[i][1])) for i in idx]
                            if float(np.mean([conf[i] for i in idx])) >= min_conf else None)
        chin = (float(pts[CHIN][0]), float(pts[CHIN][1])) if conf[CHIN] >= min_conf else None
        return {"body": body, "l_hand": hand(L_HAND), "r_hand": hand(R_HAND), "chin": chin,
                "people": len(found), "conf": {n: round(float(conf[i]), 3) for n, i in BODY.items()}}


def fit_proportions(det: dict, top_y: float, ground_y: float) -> dict:
    """refrig proportions from a front A-pose or T-pose detection and the figure's silhouette.

    Lengths are fractions of the standing height (silhouette top to ground). The reference wins
    over realism: only values that can only mean a detector failure are dropped (the default then
    stays in force), so chibi, long-legged or otherwise stylised proportions are kept as drawn.
    """
    import math

    b = det["body"]
    height = ground_y - top_y
    if height <= 0:
        return {}
    dist = lambda a, c: math.hypot(b[a][0] - b[c][0], b[a][1] - b[c][1]) / height
    out = {}
    if det.get("chin"):
        out["heads"] = height / max(det["chin"][1] - top_y, 1e-6)
    for key, (a, c) in {"shoulder_width": ("l_shoulder", "r_shoulder"), "hip_width": ("l_hip", "r_hip")}.items():
        if a in b and c in b:
            out[key] = abs(b[a][0] - b[c][0]) / height
    arms = {"upper_arm": [("l_shoulder", "l_elbow"), ("r_shoulder", "r_elbow")],
            "forearm": [("l_elbow", "l_wrist"), ("r_elbow", "r_wrist")]}
    for key, pairs in arms.items():
        vals = [dist(a, c) for a, c in pairs if a in b and c in b]
        if vals:
            out[key] = max(vals)   # the longer side is the less foreshortened one
    hips = [b[n][1] for n in ("l_hip", "r_hip") if n in b]
    knees = [b[n][1] for n in ("l_knee", "r_knee") if n in b]
    if hips:
        out["hip_height"] = (ground_y - sum(hips) / len(hips)) / height
    if knees:
        out["knee_height"] = (ground_y - sum(knees) / len(knees)) / height
    ranges = {"heads": (1.5, 12.0), "shoulder_width": (0.03, 0.6), "hip_width": (0.02, 0.45),
              "upper_arm": (0.03, 0.45), "forearm": (0.03, 0.45), "hip_height": (0.15, 0.85),
              "knee_height": (0.05, 0.6)}
    return {k: round(v, 4) for k, v in out.items() if ranges[k][0] <= v <= ranges[k][1]}


def fit_image(path, detector: "DWPose | None" = None) -> tuple[dict, dict]:
    """(proportions, detection) for one full-body image on a plain or transparent background."""
    import numpy as np
    from PIL import Image

    import design_views

    with Image.open(path) as im:
        rgba = np.asarray(im.convert("RGBA"), dtype=np.uint8)
    _, mask, _ = design_views.extract_foreground(rgba)
    info = design_views.silhouette_info(mask)
    back = Image.new("RGBA", (rgba.shape[1], rgba.shape[0]), (230, 230, 230, 255))
    back.alpha_composite(Image.fromarray(rgba, "RGBA"))
    rgb = np.ascontiguousarray(np.asarray(back.convert("RGB")))
    det = (detector or DWPose())(rgb, fallback_box=None if info["empty"] else info["bbox"])
    if info["empty"]:
        return {}, det
    return fit_proportions(det, info["bbox"][1], info["bbox"][3]), det
