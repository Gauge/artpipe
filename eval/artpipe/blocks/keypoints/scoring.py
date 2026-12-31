"""Measures for `keypoints`. Distances are shares of the subject's longer box side. Limits are in `LIMITS`.

People and animals (against projected joints or hand-marked points):
- `found`: 1 when exactly one subject of the right kind is reported.
- `pck`: share of visible body points within `NEAR` of the answer; a missing point counts as wrong.
- `sides`: share of visible left/right pairs, further apart than `NEAR`, that are not exchanged.
- `hand_err`: median error of visible finger points as a share of that hand's length.
- `confident_wrong`: share of points with confidence >= 0.5 that are more than twice `NEAR` off, hidden ones included.

Shapes (against the drawn outline): `centroid_err`, `extreme_err`, `axis_err` (degrees), `contact_err` (1 when the
number of contacts is wrong).
"""

from __future__ import annotations

import math

LIMITS = {"found": ("==", 1), "pck": (">=", 0.90), "sides": (">=", 0.95), "hand_err": ("<=", 0.25), "confident_wrong": ("<=", 0.05),
          "centroid_err": ("<=", 0.01), "extreme_err": ("<=", 0.01), "axis_err": ("<=", 3.0), "contact_err": ("<=", 0.03)}
NEAR = 0.05
PLANTS = {"extra": "found", "shifted": "pck", "swapped": "sides", "scrambled": "hand_err", "overconfident": "confident_wrong",
          "off_centre": "centroid_err", "loose_box": "extreme_err", "tilted": "axis_err", "floating": "contact_err"}
FINGERS = ("thumb", "index", "middle", "ring", "pinky")


def _finger(name):
    return any(f in name for f in FINGERS)


def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def person(document, answer, kind, size):
    subjects = [s for s in document["subjects"] if s["kind"] == kind]
    out = {"found": int(len(document["subjects"]) == 1 and len(subjects) == 1)}
    got = {n: (p["x"], p["y"], p["confidence"]) for n, p in subjects[0]["points"].items()} if subjects else {}
    body = {n: p for n, p in answer.items() if not _finger(n) and "hand" not in n}
    err = {n: _dist(got[n], p) / size if n in got else 9.0 for n, p in body.items()}
    seen = [n for n, p in body.items() if p[2]]
    out["pck"] = sum(err[n] <= NEAR for n in seen) / max(1, len(seen))
    pairs = [n for n in body if n.startswith("l_") and "r_" + n[2:] in body and n in got and "r_" + n[2:] in got]
    pairs = [(n, "r_" + n[2:]) for n in pairs if body[n][2] and body["r_" + n[2:]][2] and _dist(body[n], body["r_" + n[2:]]) > NEAR * size]
    if pairs:
        out["sides"] = sum(_dist(got[a], body[a]) + _dist(got[b], body[b]) <= _dist(got[a], body[b]) + _dist(got[b], body[a])
                           for a, b in pairs) / len(pairs)
    hands = []
    for s in "lr":
        points = [n for n in answer if n.startswith(s + "_") and _finger(n)]
        shown = [n for n in points if answer[n][2]]
        if len(shown) < 8:
            continue
        reach = max(_dist(answer[f"{s}_hand_wrist"], answer[n]) for n in points)
        hands += [_dist(got[n], answer[n]) / reach if n in got else 9.0 for n in shown]
    if hands:
        out["hand_err"] = sorted(hands)[len(hands) // 2]
    sure = [n for n in body if n in got and got[n][2] >= 0.5]
    out["confident_wrong"] = sum(err[n] > 2 * NEAR for n in sure) / max(1, len(sure))
    return out


def shape(document, answer):
    geo = document["geometry"]
    x0, y0, x1, y1 = answer["box"]
    size = max(x1 - x0, y1 - y0)
    if geo is None:
        return {k: 90.0 for k in ("centroid_err", "extreme_err", "axis_err")}
    p = geo["points"]
    out = {"centroid_err": _dist((p["centroid"]["x"], p["centroid"]["y"]), answer["centroid"]) / size,
           "extreme_err": max(abs(p["left"]["x"] - x0), abs(p["right"]["x"] - x1), abs(p["top"]["y"] - y0), abs(p["bottom"]["y"] - y1)) / size,
           "axis_err": abs((geo["symmetry"]["angle"] - answer["axis"] + 90) % 180 - 90)}
    if "contacts" in answer:
        got = sorted((q["x"], q["y"]) for n, q in p.items() if n.startswith("contact_"))
        want = sorted(answer["contacts"])
        out["contact_err"] = max(_dist(a, b) for a, b in zip(got, want)) / size if len(got) == len(want) else 1.0
    return out


def perfect(answer, kind, size):
    """The document a perfect block would return for an answer."""
    if kind == "object":
        x0, y0, x1, y1 = answer["box"]
        mark = lambda x, y: {"x": x, "y": y, "confidence": 1.0, "source": "mask"}  # noqa: E731
        points = {"centroid": mark(*answer["centroid"]), "left": mark(x0, 0), "right": mark(x1, 0), "top": mark(0, y0), "bottom": mark(0, y1)}
        points.update({f"contact_{i}": mark(*c) for i, c in enumerate(answer.get("contacts", ()))})
        return {"subjects": [], "geometry": {"points": points, "symmetry": {"angle": answer["axis"], "score": 1.0}}}
    points = {n: {"x": p[0], "y": p[1], "confidence": 0.95 if p[2] else 0.4, "source": "pose"} for n, p in answer.items()}
    return {"subjects": [{"kind": kind, "points": points}], "geometry": None}


def plant(name, document, size):
    """One defect in an otherwise perfect document, in place."""
    points = document["subjects"][0]["points"] if document["subjects"] else document["geometry"]["points"]
    if name == "extra":
        document["subjects"].append(document["subjects"][0])
    elif name == "shifted":
        for n in [n for n in points if n.endswith(("knee", "elbow", "ankle", "paw", "eye"))]:
            points[n]["x"] += 1.3 * NEAR * size
    elif name == "swapped":
        for n in [n for n in points if n.startswith("l_")]:
            other = "r_" + n[2:]
            if other in points:
                points[n], points[other] = points[other], points[n]
    elif name == "scrambled":
        for s in "lr":
            names = [n for n in points if n.startswith(s + "_") and _finger(n)]
            for n, m in zip(names, [dict(points[n]) for n in names[8:] + names[:8]]):
                points[n] = m
    elif name == "overconfident":
        for n in [n for n in points if not _finger(n) and "hand" not in n][:3]:
            points[n].update(y=points[n]["y"] + 0.15 * size, confidence=0.95)
    elif name == "off_centre":
        points["centroid"]["x"] += 0.02 * size
    elif name == "loose_box":
        points["left"]["x"] -= 0.02 * size
    elif name == "tilted":
        document["geometry"]["symmetry"]["angle"] += 6
    elif name == "floating":
        points["contact_0"]["y"] -= 0.05 * size
    return document


def checks(values):
    return [{"name": k, "value": round(float(v), 4), "op": LIMITS[k][0], "limit": LIMITS[k][1]} for k, v in values.items()]
