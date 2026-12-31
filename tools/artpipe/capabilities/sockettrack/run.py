"""Bidirectionally checked, sparse Lucas-Kanade socket tracking."""
import json
import math
import shutil

import cv2
import numpy as np

from animqa_metrics import Frame
from .clip import load, write


def advance(a, b, key, step):
    h, w = a.gray.shape
    center = np.array([key["x"] * w, key["y"] * h], np.float32)
    width = step["window"]
    offsets = np.array([[0, 0], [-1, 0], [1, 0], [0, 1], [0, -1]], np.float32) * (width / 2)
    src = center + offsets
    options = {"winSize": (width, width)}
    dst, ok, _ = cv2.calcOpticalFlowPyrLK(a.gray, b.gray, src, None, **options)
    back, reverse, _ = cv2.calcOpticalFlowPyrLK(b.gray, a.gray, dst, None, **options)
    valid = (ok.ravel() & reverse.ravel()).astype(bool)
    error = np.linalg.norm(src - back, axis=1)
    valid &= np.isfinite(error) & np.isfinite(dst).all(axis=1)
    if not valid[0]:
        return None, {"reason": "flow"}
    report = {"fb_px": float(error[0])}
    valid &= error <= step.get("fb_px", math.inf)
    if not valid[0]:
        return None, dict(report, reason="round_trip")
    x, y = map(float, dst[0])
    if not (0 <= x < w and 0 <= y < h and b.mask[int(y), int(x)]):
        return None, dict(report, reason="outside_foreground")

    # Least-squares local similarity about the tracked center, independent of scale.
    valid[0] = False
    valid &= ((src >= 0) & (src < [w, h])).all(axis=1)
    u, v = offsets[valid].T
    p, q = (dst[valid] - dst[0]).T
    cross, dot = u @ q - v @ p, u @ p + v @ q
    if not (cross or dot):
        return None, dict(report, reason="orientation")
    angle = key.get("angle", 0) + math.degrees(math.atan2(cross, dot))
    return dict(x=x/w, y=y/h, angle=(angle+180) % 360 - 180, visible=True), report


def track(frames, series, marks, step):
    for mark in marks:
        i = mark["frame"]
        if i >= len(series) or series[i] is not None:
            raise ValueError(f"Frame {i} outside clip or already keyed")
        series[i] = dict(x=mark["x"], y=mark["y"], angle=mark.get("angle", 0), visible=True)
    keys = [i for i, p in enumerate(series) if p is not None]
    reports = [{"key": True} for _ in series]

    def propagate(indices, direction):
        for i in indices:
            j = i - direction
            prev = series[j]
            if prev.get("visible", True):
                point, reports[i] = advance(frames[j], frames[i], prev, step)
            else:
                point, reports[i] = None, {"reason": "lost"}
            series[i] = point or dict(x=prev["x"], y=prev["y"], angle=prev.get("angle", 0), visible=False)

    propagate(range(keys[0]-1, -1, -1), -1)
    for start, end in zip(keys, keys[1:] + [len(series)]):
        propagate(range(start+1, end), 1)
    return reports


def run(step, dest, resolve, render):
    doc, cells, png = load(step["input"], resolve)
    frames = [Frame(cell, None, 1) for cell in cells]
    report = {}
    for name, marks in step["anchors"].items():
        series = doc["sockets"].setdefault(name, [None] * len(frames))
        report[name] = track(frames, series, marks, step)
    failures = [{"frame": i, "socket": name, **item}
                for name, items in report.items() for i, item in enumerate(items) if "reason" in item]
    write(dest / "tracking.json", dict(tracks=report, failures=failures))
    if "companions" in doc:
        doc["source_companions"] = doc.pop("companions")
    doc["image"] = "sheet.png"
    shutil.copyfile(png, dest / doc["image"])
    return write(dest / "animmeta.json", doc)


def measure(step, path):
    doc = json.loads(path.read_text(encoding="utf-8"))
    report = json.loads(path.with_name("tracking.json").read_text(encoding="utf-8"))
    complete = all(len(doc["sockets"][k]) == len(doc["frames"]) and all(doc["sockets"][k])
                   for k in step["anchors"])
    return {"complete": complete, "lost": len(report["failures"])}
