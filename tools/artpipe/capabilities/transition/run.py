"""Match ordered exit/entry windows on registered, untrimmed action sheets."""
from itertools import permutations
import json
import math

import cv2
import numpy as np
from PIL import Image

from animqa_metrics import Frame, _slide
from capabilities.sockettrack.clip import load, write

GHOST = .1  # share of the two outlines that only one pose covers


class Action:
    def __init__(self, ref, resolve, step):
        doc, self.cells, _ = load(ref, resolve)
        self.durations = doc["timeline"]["durations_ms"]
        self.frames = [Frame(cell, None, step["alpha"]) for cell in self.cells]
        floor = max(f.bottom for f in self.frames)
        for f in self.frames:
            f.estimate_contact(floor, step["band"])
        starts = [0]
        for t in self.durations:
            starts.append(starts[-1] + t)
        self.starts = starts
        self.events = []
        for event in doc["events"]:
            i = event["frame"]
            if type(i) != int or not 0 <= i < len(self.cells):
                raise ValueError("Event outside action")
            self.events.append((i, event["tag"], event.get("time_ms", starts[i])))

    def velocity(self, i, entry):
        # Incoming velocity at exit, outgoing at entry. Use the adjacent
        # interval at a clip edge where only one difference exists.
        j = min(len(self.frames)-2, max(0, i if entry else i-1))
        if j < 0:
            return (0, 0)
        a, b = self.frames[j:j+2]
        if a.center is None or b.center is None:
            return (0, 0)
        return tuple((y-x)*1000/self.durations[j] for x, y in zip(a.center, b.center))


def loss(a, b):
    union = np.count_nonzero(a | b)
    return 1 - np.count_nonzero(a & b) / union if union else 0.


def candidates(a, b, window):
    diagonal = math.hypot(*a.cells[0].size)
    for i in range(len(a.cells)-1, max(-1, len(a.cells)-window-1), -1):
        for j in range(min(window, len(b.cells))):
            x, y = a.frames[i], b.frames[j]
            if x.area and y.area:
                parts = dict(stance=loss(x.contact, y.contact), silhouette=loss(x.mask, y.mask),
                             velocity=math.dist(a.velocity(i, False), b.velocity(j, True)) / diagonal)
                yield dict(exit=i, entry=j, score=sum(parts.values()), costs=parts)


def doubles(a, b, i, j, added_ms, span):
    result = []
    for u, tag, t in a.events:
        if u > i:
            continue
        for v, other, s in b.events:
            if v < j or tag != other:
                continue
            dt = a.starts[i+1] + added_ms + s - b.starts[j] - t
            adjacent = u == i and v == j
            if (span is None and adjacent) or (span is not None and 0 <= dt <= span):
                result.append(dict(tag=tag, frames=[u, v], gap_ms=dt))
    return result


def slip(x, y):
    # The QA matcher uses screen order when the same number of feet plant.
    a, b = x.contact, y.contact
    if cv2.connectedComponents(a.astype("uint8"))[0] != cv2.connectedComponents(b.astype("uint8"))[0]:
        return None
    return _slide(a, b, None, rendered=True)


def _gray(image):
    # Premultiplied luma plus coverage, so silhouettes drive the flow.
    rgba = np.asarray(image, np.float32)
    luma = rgba[..., :3] @ np.float32([0.299, 0.587, 0.114])
    return np.clip(0.5 * luma + 0.5 * rgba[..., 3], 0, 255).astype(np.uint8)


def _flows(start, end):
    # Flat sprite fills have no texture. Blurring in proportion to the cell
    # gives the solver gradients across whole limbs, so larger moves resolve.
    sigma = max(1.0, min(start.size) / 12)
    a, b = (cv2.GaussianBlur(_gray(im), (0, 0), sigma) for im in (start, end))
    args = (None, 0.5, 5, 21, 10, 7, 1.5, 0)
    return cv2.calcOpticalFlowFarneback(a, b, *args), cv2.calcOpticalFlowFarneback(b, a, *args)


def _morph(start, end, flows, t):
    """Warp both premultiplied poses toward time t along dense flow, then blend."""
    forward, backward = flows
    a, b = (np.asarray(im, np.float32) for im in (start, end))
    h, w = a.shape[:2]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))

    def warp(image, flow, amount):
        return cv2.remap(image, gx - amount * flow[..., 0], gy - amount * flow[..., 1],
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    # A pixel at time t came from x - t*F(a->b) in the start pose and from
    # x - (1-t)*F(b->a) in the end pose.
    mixed = (1 - t) * warp(a, forward, t) + t * warp(b, backward, 1 - t)
    return Image.fromarray(np.clip(mixed + 0.5, 0, 255).astype(np.uint8), "RGBa")


def bridge(a, b, row, sheet, step):
    count = step["count"]
    w, h = a.cells[0].size
    best = min(candidates(a, b, step["window"]), key=lambda p: p["score"], default=None)
    missing = "empty" if best is None else (
        "score" if best["score"] > step.get("score_limit", math.inf) else None)
    result = best or dict(exit=len(a.cells)-1, entry=0, score=None)
    i, j = result["exit"], result["entry"]
    left, right = a.cells[i], b.cells[j]
    y = row*h
    sheet.paste(left, (0, y))
    sheet.paste(right, ((count+1)*w, y))
    hold = step.get("duration_ms", a.durations[i])
    length = 0 if missing else count
    if length:
        start, end = left.convert("RGBa"), right.convert("RGBa")
        flows = _flows(start, end) if step.get("method", "crossfade") == "flow" else None
        for k in range(1, length+1):
            t = k/(length+1)
            tile = (_morph(start, end, flows, t) if flows else Image.blend(start, end, t)).convert("RGBA")
            sheet.paste(tile, (k*w, y))
    result.update(row=row, missing=missing, slip_px=slip(a.frames[i], b.frames[j]),
                  doubles=doubles(a, b, i, j, length*hold, step.get("event_ms")),
                  durations_ms=None if missing else [a.durations[i], *([hold]*length), b.durations[j]])
    return result


def run(step, dest, resolve, render):
    actions = [Action(ref, resolve, step) for ref in step["clips"]]
    w, h = actions[0].cells[0].size
    if any(a.cells[0].size != (w, h) for a in actions):
        raise ValueError("Use the same registered canvas size across actions")
    n = len(actions)
    sheet = Image.new("RGBA", (w*(2+step["count"]), h*n*(n-1)))
    pairs = []
    for row, (i, j) in enumerate(permutations(range(n), 2)):
        data = bridge(actions[i], actions[j], row, sheet, step)
        pairs.append(dict(source=i, target=j, **data))
    sheet.save(dest / "bridges.png")
    return write(dest / "transitions.json", dict(schema="artpipe.transitions.v1", image="bridges.png",
                 cell=[w, h], columns=step["count"]+2, clips=step["clips"], pairs=pairs))


def measure(step, path):
    pairs = json.loads(path.read_text(encoding="utf-8"))["pairs"]
    ordered = [(p["source"], p["target"]) for p in pairs]
    slips = [p["slip_px"] for p in pairs]
    return dict(ordered_pairs=ordered == list(permutations(range(len(step["clips"])), 2)),
                missing=sum(bool(p["missing"]) for p in pairs),
                slip_px=max(slips) if None not in slips else None,
                doubles=sum(len(p["doubles"]) for p in pairs))


def warnings(step, dest):
    pairs = json.loads((dest / "transitions.json").read_text(encoding="utf-8"))["pairs"]
    if not step["count"]:
        return []
    ghosts = [f"{p['source']} to {p['target']} ({p['costs']['silhouette']:.0%})" for p in pairs
              if not p["missing"] and p["costs"]["silhouette"] > GHOST]
    more = "" if step["window"] > 1 else " A larger window lets the clips leave and enter at frames that fit better."
    return [f"The poses differ, so part of the figure is see-through between clips {', '.join(ghosts)}. "
            f"Draw a pose in between, or cut without a bridge.{more}"] if ghosts else []
