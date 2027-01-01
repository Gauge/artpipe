"""Optional CPU-only PP-OCRv4 ONNX inference for fast diagnostics."""

from functools import lru_cache
from pathlib import Path


_REVISION = "9b098707824ebc488d13371b9cb27c52c9364bcb"


@lru_cache(maxsize=1)
def _sessions():
    from paths import code_root, runtime_home

    name = "ppocr-v4-onnx-" + _REVISION
    for root in (code_root, runtime_home):
        model = root / "models" / name
        files = [model / f"ch_PP-OCRv4_{part}.onnx" for part in ("det", "rec")]
        charset = model / "ch_PP-OCR_keys_v1.txt"
        if all(path.is_file() for path in (*files, charset)):
            try:
                from startup_env import load_onnxruntime
                ort = load_onnxruntime()
            except ImportError:
                return None
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = opts.inter_op_num_threads = 1
            opts.log_severity_level = 3
            sessions = [ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"]) for path in files]
            return (*sessions, [""] + charset.read_text(encoding="utf-8").splitlines() + [" "])
    return None


def read_text(rgb):
    sessions = _sessions()
    if sessions is None:
        return None
    import cv2
    import numpy as np

    det, rec, keys = sessions
    h, w = rgb.shape[:2]
    scale = min(1.0, 640 / max(w, h))
    dh, dw = (max(32, round(side * scale / 32) * 32) for side in (h, w))
    small = cv2.resize(rgb[..., ::-1], (dw, dh), interpolation=cv2.INTER_AREA)
    mean, std = np.float32([0.485, 0.456, 0.406]), np.float32([0.229, 0.224, 0.225])
    x = (small.astype(np.float32) / 255 - mean) / std
    prob = det.run(None, {"x": np.ascontiguousarray(x.transpose(2, 0, 1)[None])})[0][0, 0]
    contours, _ = cv2.findContours(np.uint8(prob > 0.3), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:64]:
        left, top, width, height = cv2.boundingRect(contour)
        if min(width, height) < 3:
            continue
        local = contour - [left, top]
        mask = np.zeros((height, width), np.uint8)
        cv2.drawContours(mask, [local.astype(np.int32)], 0, 1, -1)
        score = float(prob[top:top + height, left:left + width][mask != 0].mean())
        if score >= 0.6:
            pad = 1.5 * width * height / (2 * (width + height))
            box = (max(0, int((top - pad) * h / dh)), max(0, int((left - pad) * w / dw)),
                   min(h, round((top + height + pad) * h / dh)), min(w, round((left + width + pad) * w / dw)))
            candidates.append((score, box))

    tokens = []
    for _, (y0, x0, y1, x1) in sorted(candidates, reverse=True)[:24]:
        if y1 <= y0 or x1 <= x0:
            continue
        width = max(16, min(640, round(48 * (x1 - x0) / (y1 - y0))))
        patch = cv2.resize(rgb[y0:y1, x0:x1, ::-1], (width, 48), interpolation=cv2.INTER_LINEAR)
        x = patch.astype(np.float32) / 127.5 - 1
        pred = rec.run(None, {"x": np.ascontiguousarray(x.transpose(2, 0, 1)[None])})[0][0]
        ids = pred.argmax(axis=-1)
        keep = (ids != 0) & (ids != np.r_[-1, ids[:-1]])
        if keep.any():
            confidence = float(pred[keep, ids[keep]].mean())
            text = "".join(keys[idx] for idx in ids[keep]).strip()
            if confidence >= 0.5 and text:
                tokens.append((y0, x0, text, confidence))
    return [(text, confidence) for _, _, text, confidence in sorted(tokens)]


@lru_cache(maxsize=1)
def _words():
    return frozenset(Path(__file__).with_name("english_words.txt").read_text(encoding="utf-8").split())


def unknown_share(text):
    import re

    tokens = [part.strip(r".,:;!?()[]/\_") for part in (text or "").lower().split()]
    tokens = [part for part in tokens if part]
    if not tokens:
        return None
    words = _words()
    unknown = sum(token not in words and not re.fullmatch(r"[+-]?[0-9][0-9,.]*", token) for token in tokens)
    return round(unknown / len(tokens), 4)
