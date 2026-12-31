"""ONNX MediaPipe palm and hand-landmark exports from OpenCV Zoo."""
from functools import lru_cache

from fastdiag_onnx import assets, session


class Detector:
    def __init__(self, palm, hand):
        import numpy as np

        self.palm = palm
        self.hand = hand
        grids = []
        for side, repeat in ((24, 2), (12, 6)):
            xy = (np.arange(side, dtype=np.float32) + 0.5) * (192 / side)
            x, y = np.meshgrid(xy, xy)
            grids.append(np.repeat(np.column_stack((x.ravel(), y.ravel())), repeat, axis=0))
        self.anchors = np.concatenate(grids)

    def detect_padded(self, rgb):
        import cv2
        import numpy as np
        from scipy.special import expit

        h, w = rgb.shape[:2]
        s = 192 / max(h, w)
        offset = np.float32([(192 - s * w) / 2, (192 - s * h) / 2])
        transform = np.array([[s, 0, offset[0]], [0, s, offset[1]]], dtype=np.float32)
        frame = cv2.warpAffine(rgb, transform, (192, 192), flags=cv2.INTER_LINEAR)
        pred, logits = self.palm.run(None, {"input_1": frame[None].astype(np.float32) / 255})
        prob = expit(logits[0, :, 0])
        keep = np.flatnonzero(prob >= 0.5)
        if not keep.size:
            return []
        prediction = pred[0, keep]
        anchors = self.anchors[keep]
        box = np.column_stack((prediction[:, :2] + anchors - prediction[:, 2:4] / 2, prediction[:, 2:4]))
        positive = (box[:, 2] > 1) & (box[:, 3] > 1)
        valid = np.flatnonzero(positive)
        chosen = cv2.dnn.NMSBoxes(box[positive].tolist(), prob[keep][positive].tolist(), 0.5, 0.3)
        hits = []
        for selected in np.asarray(chosen, dtype=int).ravel()[:4]:
            i = valid[selected]
            work = (prediction[i, 4:].reshape(7, 2) + anchors[i] - offset) / s
            hit = self._landmarks(rgb, work)
            if hit is not None:
                hits.append(hit)
        return hits

    def _landmarks(self, rgb, palm):
        import cv2
        import numpy as np

        vector = palm[2] - palm[0]
        length = float(np.linalg.norm(vector))
        if length < 1:
            return None
        up = vector / length
        right = np.array([-up[1], up[0]], dtype=np.float32)
        basis = np.stack((right, -up))
        corners = palm @ basis.T
        lo, hi = corners.min(0), corners.max(0)
        size = hi - lo
        crop_side = max(4.0, 3 * float(max(size)))
        centre = (lo + hi) / 2 - [0, 0.4 * size[1]]
        factor = 224 / crop_side
        affine = np.column_stack((basis * factor, (112 - centre * factor).astype(np.float32)))
        crop = cv2.warpAffine(rgb, affine, (224, 224))
        coords, presence, side, _ = self.hand.run(None, {"input_1": crop[None].astype(np.float32) / 255})
        score = float(presence.item())
        if score < 0.8:
            return None
        points = coords.reshape(21, 3)[:, :2]
        inv = cv2.invertAffineTransform(affine)
        xy = points @ inv[:, :2].T + inv[:, 2]
        return {"keypoints": xy.tolist(), "confidence": score,
                "handedness": "Right" if side.item() >= 0.5 else "Left"}

    def detect(self, rgb):
        import numpy as np

        orig = self.detect_padded(rgb)
        flip = self.detect_padded(np.ascontiguousarray(rgb[:, ::-1]))
        for hit in flip:
            hit["keypoints"] = [[rgb.shape[1] - 1 - x, y] for x, y in hit["keypoints"]]
        return {"orig": orig, "flip": flip, "hires": []}


@lru_cache(maxsize=1)
def load():
    files = assets("fastdiag-hands", "palm_detection_mediapipe_2023feb.onnx",
                    "handpose_estimation_mediapipe_2023feb.onnx")
    if files:
        try:
            return Detector(*(session(path) for path in files))
        except ImportError:
            return None
    return None
