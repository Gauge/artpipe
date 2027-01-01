"""CPU pose and face evidence for fast diagnostics."""

from functools import lru_cache
from threading import Lock

_FACE_LOCK = Lock()


@lru_cache(maxsize=1)
def _pose_session():
    from hand_check import model_dirs

    for root in model_dirs():
        asset = root / "mocap" / "pose_estimation_mediapipe_2023mar.onnx"
        if asset.is_file():
            try:
                from startup_env import load_onnxruntime
                ort = load_onnxruntime()
            except ImportError:
                return None
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = opts.inter_op_num_threads = 1
            return ort.InferenceSession(str(asset), opts, providers=["CPUExecutionProvider"])
    return None


def poses(img):
    import cv2
    import numpy as np
    from scipy.special import expit
    from refbrief_image import split_figures

    session = _pose_session()
    if session is None:
        return None
    work = img.get("work")
    h, w = work.shape[:2]
    fg, _ = img.get("fg")
    boxes = [(0, 0, w, h)]
    if fg is not None and fg.any():
        fh, fw = fg.shape
        found = split_figures(fg)["figures"]
        if found:
            boxes = [[round(x0 * w / fw), round(y0 * h / fh), round(x1 * w / fw), round(y1 * h / fh)]
                     for x0, y0, x1, y1 in (p["box"] for p in found[:4])]
    people = []
    for x0, y0, x1, y1 in boxes:
        side = max(1.0, 1.12 * max(x1 - x0, y1 - y0))
        left, top = (x1 + x0 - side) / 2, (y1 + y0 - side) / 2
        scale = 256 / side
        transform = np.float32([[scale, 0, -left * scale], [0, scale, -top * scale]])
        model_input = cv2.warpAffine(work, transform, (256, 256), borderValue=(128, 128, 128))
        tensor = np.ascontiguousarray(model_input[None], np.float32) / 255
        raw, certainty = session.run(["Identity", "Identity_1"], {"input_1": tensor})
        if float(certainty.item()) < 0.5:
            continue
        keypoints = raw.reshape(39, 5)[:33]
        xy = keypoints[:, :2] / scale + [left, top]
        visible = expit(keypoints[:, 3])
        in_frame = (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
        # Normalised locations are shared with the optional face model and benchmark generators.
        people.append((xy / [w, h], np.where(in_frame, visible, 0)))
    return people


@lru_cache(maxsize=1)
def _face_detector():
    import cv2
    from fastdiag_onnx import assets

    files = assets("fastdiag-face", "face_detection_yunet_2023mar.onnx")
    if files is None:
        return None
    return cv2.FaceDetectorYN.create(str(files[0]), "", (320, 320))


def faces(img):
    import cv2
    import numpy as np

    detector = _face_detector()
    if detector is None:
        return None
    work = img.get("work")
    h, w = work.shape[:2]
    scale = min(1.0, 640 / max(w, h))
    width, height = max(32, round(w * scale)), max(32, round(h * scale))
    # FaceDetectorYN stores its input dimensions internally. Keep the cached network
    # consistent when callers run diagnostics on multiple threads.
    with _FACE_LOCK:
        detector.setInputSize((width, height))
        bgr = cv2.resize(work[..., ::-1], (width, height), interpolation=cv2.INTER_AREA)
        _, detected = detector.detect(bgr)
    out = []
    for row in detected if detected is not None else ():
        x, y, dw, dh = row[:4]
        coords = np.clip(np.array([x, y, x + dw, y + dh]) / [width, height, width, height], 0, 1)
        box = coords * [img.w, img.h, img.w, img.h]
        out.append([int(v) for v in np.rint(box)])
    return out


def unexplained(img, people):
    import cv2
    import numpy as np

    fg, _ = img.get("fg")
    if fg is None or not people:
        return None
    h, w = fg.shape
    covered = np.zeros(fg.shape, np.uint8)
    torsos = np.zeros(fg.shape, np.uint8)
    links = ((11, 13), (13, 15), (12, 14), (14, 16), (23, 25), (25, 27), (24, 26), (26, 28))
    for xy, visible in people:
        if min(visible[j] for j in (11, 12, 23, 24)) < 0.5:
            continue
        pts = np.rint(np.asarray(xy) * [w, h]).astype(np.int32)
        torso = pts[[11, 12, 24, 23]]
        width = max(4, round(np.linalg.norm(pts[11] - pts[12]) * 0.28))
        cv2.fillConvexPoly(torsos, torso, 1)
        cv2.fillConvexPoly(covered, torso, 1)
        for a, b in links:
            if min(visible[a], visible[b]) >= 0.5:
                cv2.line(covered, pts[a], pts[b], 1, thickness=width * 2)
    if not torsos.any():
        return None
    near = cv2.dilate(torsos, np.ones((7, 7), np.uint8)).astype(bool)
    _, labels, boxes, _ = cv2.connectedComponentsWithStats(np.uint8(fg & (covered == 0)))
    count = 0
    for i, (_, _, bw, bh, area) in enumerate(boxes[1:], start=1):
        if area < 0.002 * fg.size or max(bw, bh) < 2.2 * min(bw, bh):
            continue
        count += bool(np.any(near & (labels == i)))
    return count
