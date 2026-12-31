"""Fit named static head solids before painting, in one upright scene frame."""

import numpy as np
from scipy.spatial.distance import cdist


def targets(points, views):
    """Return scene coordinates from upright ortho views (X right, Y up, Z front)."""
    rows = {key: [] for key in points}
    for name, pairs in views.items():
        axis, sign = {"front": (0, 1), "left": (2, -1), "right": (2, 1)}[name]
        anchors = [k for k in pairs if k.startswith(("ear", "eye"))]
        ids = ["crown", "chin"] + anchors
        v = np.array([pairs[k][1] for k in ids], float)
        height = np.array([points[k][1] for k in ids])
        scale = -(v - v.mean()) @ (height - height.mean()) / np.sum((v - v.mean()) ** 2)
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Check crown, chin and eye heights in each view.")
        du = np.mean([points[k][axis] - scale * sign * pairs[k][0] for k in anchors])
        for k, (u, y) in pairs.items():
            p = np.full(3, np.nan)
            p[1] = height.mean() - (y - v.mean()) * scale
            if name == "front" or k != "crown":
                p[axis] = du + sign * u * scale
            rows[k].append(p)
    result = {}
    for k, entries in rows.items():
        data = np.array(entries)
        result[k] = np.divide(
            np.nansum(data, 0),
            np.isfinite(data).sum(0),
            out=np.array(points[k], float),
            where=np.isfinite(data).any(0),
        )
    return result


class Bend:
    """Follow the moving landmarks in small, smooth Gaussian increments.

    A translated Gaussian has gradient norm at most exp(-1/2)/radius.
    Bound the sum at each step below one, making each displacement a
    contraction and the resulting spatial map injective. Reject unsafe
    fits instead of applying a different correction to individual pieces.
    """

    def __init__(self, points, goals):
        self.height = points["crown"][1] - points["chin"][1]
        self.limit = 0.12 * self.height
        starts = np.array(list(points.values()), float)
        delta = np.array([goals[k] for k in points]) - starts
        self.rejected = [
            k for k, d in zip(points, delta) if np.linalg.norm(d) > self.limit
        ]
        delta[np.linalg.norm(delta, axis=1) > self.limit] = 0
        self.steps = []
        self.before = starts
        self.goals = np.array([goals[k] for k in points])
        self.radius = 0.165 * self.height
        for i in range(8):
            knots = starts + i / 8 * delta
            kernel = self.kernel(knots, knots)
            coef = np.linalg.solve(kernel + np.eye(len(knots)) * 0.012, delta / 8)
            if np.linalg.norm(coef, axis=1).sum() * np.exp(-0.5) >= self.radius:
                raise ValueError("Head corrections conflict. Check nearby landmarks.")
            self.steps.append((knots, coef))

    def kernel(self, p, k):
        return np.exp(-0.5 * cdist(p, k, "sqeuclidean") / self.radius**2)

    def __call__(self, p, *, rigid=False):
        p = np.asarray(p, float)
        if rigid:
            center = (p.min(0) + p.max(0))[None, :] * 0.5
            return p + (self(center) - center)
        q = p.copy()
        for k, c in self.steps:
            for start in range(0, len(q), 16384):
                batch = q[start : start + 16384]
                batch += self.kernel(batch, k) @ c
        if not np.isfinite(q).all() or np.any(
            np.linalg.norm(q - p, axis=1) > self.limit
        ):
            raise ValueError("Head fit would move the surface over 12% of head height.")
        return q


def fit(model, spec):
    """Fit in scene units, before UV layout. Leave all unlisted solids unchanged."""
    from capabilities.retexture.mesh import vertex_normals
    import glbcheck

    points = spec["points"]
    bend = Bend(points, targets(points, spec["views"]))
    doc = model.doc
    if doc.get("skins") or doc.get("animations"):
        raise ValueError("Fit a static assembly before rigging.")
    parts = {p.name: p for p in model.parts}
    if set(spec["solids"]) - parts.keys():
        raise ValueError(f"Choose head solids from {list(parts)}.")
    blob = bytearray(model.blob)
    for name in spec["solids"]:
        part = parts[name]
        prim = doc["meshes"][part.mesh]["primitives"][part.index]
        att = prim["attributes"]
        local = glbcheck._read_accessor_array(
            att["POSITION"], doc["accessors"], doc["bufferViews"], [model.blob]
        )
        if prim.get("targets") or not np.array_equal(local, part.pos):
            raise ValueError(
                "Apply transforms and bake shape keys before fitting the head."
            )
        part.pos = bend(part.pos, rigid=name in spec.get("rigid", []))
        part.normal = vertex_normals(part.pos, part.tris)
        # Append new attributes. Several primitives may share the source buffer.
        att.pop("TANGENT", None)
        for key, values in (("POSITION", part.pos), ("NORMAL", part.normal)):
            blob.extend(bytes(-len(blob) % 4))
            data = np.ascontiguousarray(values, dtype="<f4")
            view = dict(
                buffer=0, byteOffset=len(blob), byteLength=data.nbytes, target=34962
            )
            accessor = dict(
                bufferView=len(doc["bufferViews"]),
                componentType=5126,
                count=len(data),
                type="VEC3",
            )
            if key == "POSITION":
                accessor.update(min=data.min(0).tolist(), max=data.max(0).tolist())
            att[key] = len(doc["accessors"])
            doc["bufferViews"].append(view)
            doc["accessors"].append(accessor)
            blob.extend(data.tobytes())
    model.blob = bytes(blob)
    doc["buffers"][0]["byteLength"] = len(blob)
    after = bend(bend.before)
    return dict(
        skipped=bend.rejected,
        head_height=bend.height,
        residuals={
            key: dict(
                before=float(np.linalg.norm(x - goal)),
                after=float(np.linalg.norm(y - goal)),
            )
            for key, x, y, goal in zip(points, bend.before, after, bend.goals)
        },
    )
