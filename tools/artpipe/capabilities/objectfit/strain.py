"""Compare each garment's original edges with evaluated poses before cutting faces."""
import numpy as np


def edge_stretch(poses, body, limit=.40, floor_mm=4.0, visibility=None):
    rest = poses["rest"]
    failures = {}
    maxima = {}
    hidden = {}
    for name, (points, faces, _) in rest.items():
        if name == body or not len(faces):
            continue
        # Compact undirected edges. Vertex order is fixed between evaluations.
        a = faces.ravel().astype(np.int64)
        b = np.roll(faces, -1, axis=1).ravel()
        edges = np.unique(np.minimum(a, b) * len(points) + np.maximum(a, b))
        i, j = np.divmod(edges, len(points))

        def lengths(p):
            return np.linalg.norm(p[i] - p[j], axis=1)

        base = lengths(points)
        for label, pieces in poses.items():
            if label == "rest":
                continue
            if name not in pieces or len(pieces[name][0]) != len(points):
                failures.setdefault(name, {})[label] = {"error": "Vertex count changed"}
                continue
            delta = lengths(pieces[name][0]) - base
            # Slivers in UV seams must also grow by a visible distance to fail.
            share = delta / np.maximum(base, 1e-8)
            bad = (delta > floor_mm / 1000) & (share > limit)
            if visibility is not None and bad.any():
                # Reuse the twelve views computed for the face cut. A seam
                # edge counts when at least one incident triangle is seen.
                visible = visibility[label][name] != 0
                ids = faces[visible]
                u = ids.ravel().astype(np.int64)
                v = np.roll(ids, -1, axis=1).ravel()
                shown = np.minimum(u, v)*len(points) + np.maximum(u, v)
                rejected = np.flatnonzero(bad)[~np.isin(edges[bad], shown)]
                if len(rejected):
                    hidden.setdefault(name, {})[label] = int(len(rejected))
                    bad[rejected] = False
            k = int(delta.argmax())
            if name not in maxima or delta[k] * 1000 > maxima[name]["growth_mm"]:
                maxima[name] = dict(pose=label, growth_mm=round(float(delta[k]*1000), 3))
            if np.any(bad):
                t = int(np.argmax(np.where(bad, delta, -np.inf)))
                failures.setdefault(name, {})[label] = dict(
                    edges=int(bad.sum()), endpoints=[int(i[t]), int(j[t])],
                    growth_mm=round(float(delta[t]*1000), 3), percent=round(float(100*share[t]), 2))
    return dict(limit_percent=100*limit, floor_mm=floor_mm, failures=failures, maxima=maxima, hidden_edges=hidden)
