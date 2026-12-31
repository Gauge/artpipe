"""Piecewise time alignment and shared-contact translation of two 2D clips."""
from itertools import accumulate
import json
import math

import numpy as np
from PIL import Image

from capabilities.sockettrack.clip import load, write


def timeline(durations, contacts):
    """Merge both frame-start grids within each synchronized interval."""
    start = (0, 0)
    elapsed = 0
    frames = []
    ends = [(c["a"], c["b"]) for c in contacts]
    lengths = tuple(map(len, durations))
    if any(i >= n for end in ends for i, n in zip(end, lengths)):
        raise ValueError("Contact outside source clip")
    for end in [*ends, lengths]:
        spans = [list(accumulate(t[i:j], initial=0)) for t, i, j in zip(durations, start, end)]
        length = max(t[-1] for t in spans)
        changes = {0: {}, length: {}}
        current = list(start)
        for side, span in enumerate(spans):
            for offset, t in enumerate(span[:-1]):
                tick = round(t * length / span[-1])
                changes.setdefault(tick, {})[side] = start[side] + offset
        ticks = sorted(changes)
        for t, until in zip(ticks, ticks[1:]):
            for side, frame in changes[t].items():
                current[side] = frame
            frames.append(dict(a=current[0], b=current[1], start_ms=elapsed+t, duration_ms=until-t))
        elapsed += length
        start = end
    return frames


class Actor:
    def __init__(self, ref, resolve):
        self.doc, self.cells, _ = load(ref, resolve)
        self.size = self.cells[0].size
        self.durations = self.doc["timeline"]["durations_ms"]

    def root(self, i):
        pivot = self.doc["frames"][i].get("pivot") or [0, 0]
        return np.multiply(pivot, self.size)

    def point(self, i, p):
        if isinstance(p, str):
            track = self.doc["sockets"].get(p)
            if not track or not track[i] or not track[i].get("visible", True):
                raise ValueError(f"Missing or invisible socket {p} on frame {i}")
            p = [track[i]["x"], track[i]["y"]]
        return np.multiply(p, self.size)


def align(a, b, contacts, frames):
    # Constraints are in pivot-relative coordinates. A stays registered to its
    # own root while the least-squares B translation follows the contact keys.
    constraints = {}
    for c in contacts:
        i, j = c["a"], c["b"]
        constraints[i, j] = np.array([a.point(i, x) - a.root(i) - b.point(j, y) + b.root(j)
                                      for x, y in c["points"]])
    times, translations = [], []
    for key in frames:
        diff = constraints.get((key["a"], key["b"]))
        if diff is not None:
            times.append(key["start_ms"])
            translations.append(diff.mean(axis=0))
    relative = np.array([np.interp([k["start_ms"] for k in frames], times, axis)
                         for axis in np.array(translations).T]).T
    offsets = []
    for key, delta in zip(frames, relative):
        i, j = key["a"], key["b"]
        pa, pb = a.root(i), b.root(j)
        origins = np.rint([-pa, delta-pb]).astype(int)
        offsets.append(origins)
        actual = origins[1] + pb - origins[0] - pa
        key["relative_root_px"] = actual.tolist()
        if (i, j) in constraints:
            key["gaps_px"] = np.linalg.norm(constraints[i, j] - actual, axis=1).tolist()
    offsets = np.array(offsets)
    offsets -= offsets.min(axis=(0, 1))
    return offsets


def bake(dest, frames, actors, offsets, alpha):
    w, h = map(int, (offsets + [a.size for a in actors]).max(axis=(0, 1)))
    cols = min(len(frames), math.ceil(math.sqrt(len(frames)*h/w)))
    size = (cols*w, math.ceil(len(frames)/cols)*h)
    sheets = [Image.new("RGBA", size) for _ in actors]
    for k, (key, positions) in enumerate(zip(frames, offsets)):
        x, y = k % cols * w, k // cols * h
        key["rect"] = [x, y, w, h]
        masks = []
        for role, actor, origin, sheet in zip("ab", actors, positions, sheets):
            i = key[role]
            key[role+"_root_px"] = (actor.root(i) + origin).tolist()
            tile = Image.new("RGBA", (w, h))
            tile.paste(actor.cells[i], tuple(origin))
            masks.append(np.asarray(tile.getchannel("A")) >= alpha)
            sheet.paste(tile, (x, y))
        key["overlap_px"] = int(np.count_nonzero(masks[0] & masks[1]))
    for name, sheet in zip(("a.png", "b.png"), sheets):
        sheet.save(dest / name)
    Image.alpha_composite(*sheets).save(dest / "preview.png")


def run(step, dest, resolve, render):
    actors = [Actor(step[side], resolve) for side in "ab"]
    contacts = step["contacts"]
    frames = timeline([a.durations for a in actors], contacts)
    offsets = align(*actors, contacts, frames)
    bake(dest, frames, actors, offsets, step["alpha"])
    return write(dest / "pair.json", dict(schema="artpipe.pair.v1", a="a.png", b="b.png",
                 contacts=contacts, keys=frames, duration_ms=sum(f["duration_ms"] for f in frames)))


def measure(step, path):
    doc = json.loads(path.read_text(encoding="utf-8"))
    frames = doc["keys"]
    marked = [(k["a"], k["b"]) for k in frames if "gaps_px" in k]
    expected = [(c["a"], c["b"]) for c in step["contacts"]]
    t = 0
    for k in frames:
        if k["start_ms"] != t or k["duration_ms"] <= 0:
            return {"synchronized": False}
        t += k["duration_ms"]
    return dict(synchronized=marked == expected and t == doc["duration_ms"],
                gap_px=max(g for k in frames for g in k.get("gaps_px", [])),
                overlap_px=max(k["overlap_px"] for k in frames))
