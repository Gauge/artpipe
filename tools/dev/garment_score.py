#!/usr/bin/env python3
"""Compare one garment built on the shop dummy with the garment whose shape is known.

garment_score.py GARMENT DUMMY --truth TRUTH [--masks DIR] [--sheet PNG]   (meshes in one frame: metres, +Y up, front at +Z)
Every number is measured, none is weighed into a total: a good outline can hide a coat that is closed in front."""
import argparse
import json
from pathlib import Path

import numpy as np

ANGLES = tuple(range(0, 360, 45))
NEAR = .002                     # a surface less than this in front of another counts as touching, not covering


def load(path):
    """(vertices, triangles) of a whole mesh file in world space, equal points welded: UV seams are no holes."""
    import trimesh
    mesh = trimesh.load(path, force="mesh", process=False)
    points, back = np.unique(np.round(mesh.vertices, 6), axis=0, return_inverse=True)
    tris = back.reshape(-1)[mesh.faces]
    sound = (tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 2] != tris[:, 0])
    return points, tris[sound]


class View:
    """Orthographic camera: yaw 0 sees the +Z front, all figures in one shared frame."""

    def __init__(self, yaw, low, high, size):
        a = np.radians(yaw)
        self.rot = np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]])
        self.center, self.size = (low + high) / 2, size
        span = high - low
        self.scale = .94 * size / max(span[1], np.hypot(span[0], span[2]))

    def depth(self, points, tris):
        """Nearest depth per pixel (larger is nearer) and the triangle seen there, -inf and -1 where empty."""
        n = self.size
        local = (points - self.center) @ self.rot.T
        p = np.stack([local[:, 0] * self.scale + n / 2, n / 2 - local[:, 1] * self.scale], 1)[tris]
        z = local[:, 2][tris]
        zbuf, seen = np.full(n * n, -np.inf), np.full(n * n, -1)
        low = np.clip(np.floor(p.min(1)).astype(int), 0, n)
        size = np.maximum(np.clip(np.ceil(p.max(1)).astype(int) + 1, 0, n) - low, 0)
        area = cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        count = np.where(np.abs(area) > 1e-12, size[:, 0] * size[:, 1], 0)
        edges = np.searchsorted(np.cumsum(count), np.arange(0, count.sum() + 4_000_000, 4_000_000), side="right")
        for start, stop in zip(edges[:-1], edges[1:]):
            stop = min(max(stop, start + 1), len(tris))
            t = np.repeat(np.arange(start, stop), count[start:stop])
            if not len(t):
                continue
            k = np.arange(len(t)) - np.repeat(np.cumsum(count[start:stop]) - count[start:stop], count[start:stop])
            x, y = low[t, 0] + k % size[t, 0], low[t, 1] + k // size[t, 0]
            q = np.stack([x + .5, y + .5], 1)
            weight = [cross(p[t, (i + 2) % 3] - p[t, (i + 1) % 3], q - p[t, (i + 1) % 3]) / area[t] for i in range(3)]
            inside = np.minimum.reduce(weight) >= -1e-6
            deep = sum(w * z[t, i] for i, w in enumerate(weight))[inside]
            at, t = (y * n + x)[inside], t[inside]
            order = np.lexsort((deep, at))
            last = np.r_[at[order][1:] != at[order][:-1], True] if len(order) else np.zeros(0, bool)
            at, deep, t = at[order][last], deep[order][last], t[order][last]
            win = deep > zbuf[at]
            zbuf[at[win]], seen[at[win]] = deep[win], t[win]
        return zbuf.reshape(n, n), seen.reshape(n, n)


def cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def overlap(a, b):
    return float((a & b).sum() / max((a | b).sum(), 1))


def shape(points, tris):
    """Loose pieces, open rims and edges shared by more than two faces."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    edges = np.sort(tris[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), 1)
    graph = coo_matrix((np.ones(len(edges)), edges.T), shape=(len(points),) * 2)
    label = connected_components(graph, directed=False)[1][tris[:, 0]]
    sizes = np.sort(np.bincount(label))[::-1]
    sizes = sizes[sizes > 0]
    unique, uses = np.unique(edges, axis=0, return_counts=True)
    rim = unique[uses == 1]
    ends = np.unique(rim)
    rims = connected_components(coo_matrix((np.ones(len(rim)), np.searchsorted(ends, rim).T), shape=(len(ends),) * 2),
                                directed=False)[0] if len(rim) else 0
    return {"triangles": len(tris), "pieces": len(sizes), "crumbs": int((sizes < .01 * sizes.sum()).sum()),
            "open_rims": int(rims), "crossed_edges": int((uses > 2).sum())}


def topology(points, faces):
    """How a modeller would read the net: four-sided faces, even in size, with loops that run through."""
    count = faces.shape[1]
    sides = np.stack([np.linalg.norm(points[faces[:, k]] - points[faces[:, (k + 1) % count]], axis=1) for k in range(count)], 1)
    edges = np.sort(np.stack([faces, np.roll(faces, -1, 1)], 2).reshape(-1, 2), 1)
    unique, uses = np.unique(edges, axis=0, return_counts=True)
    valence = np.bincount(unique.ravel(), minlength=len(points))
    inner = valence > 0
    inner[unique[uses == 1]] = False
    long = sides.max(1) / np.maximum(sides.min(1), 1e-9)
    out = {"faces": len(faces), "four_sided": float(count == 4), "through_loops": round(float((valence[inner] == 4).mean()), 3),
           "edge_mm": [round(float(np.percentile(sides, v)) * 1000, 1) for v in (5, 50, 95)],
           "stretched_faces": round(float((long > 4).mean()), 4)}
    if count == 4:
        turn = [np.cross(points[faces[:, i]] - points[faces[:, i - 1]], points[faces[:, (i + 1) % 4]] - points[faces[:, i]]) for i in range(4)]
        out["folded_faces"] = round(float((np.min([(turn[i] * turn[i - 1]).sum(1) for i in range(4)], 0) <= 0).mean()), 4)
    return out


def openings(points, faces):
    """The open rims of a single sheet as closed lines of points, longest first."""
    count = faces.shape[1]
    e = np.stack([faces, np.roll(faces, -1, 1)], 2).reshape(-1, 2)
    _, first, uses = np.unique(np.sort(e, 1), axis=0, return_index=True, return_counts=True)
    after, lines = {}, []
    for a, b in e[first[uses == 1]]:
        after.setdefault(int(a), []).append(int(b))
    while after:
        here = next(iter(after))
        line = []
        while here in after:
            line.append(here)
            follow = after[here].pop()
            if not after[here]:
                del after[here]
            here = follow
        line = points[line]
        steps = np.linalg.norm(np.roll(line, -1, 0) - line, axis=1)
        many = np.repeat(np.arange(len(line)), np.maximum((steps / .005).astype(int), 1))
        share = np.concatenate([np.arange(n) / n for n in np.maximum((steps / .005).astype(int), 1)])[:, None]
        lines.append((float(steps.sum()), line[many] * (1 - share) + np.roll(line, -1, 0)[many] * share))
    return sorted(lines, key=lambda x: -x[0])


def compare_openings(sheet, truth, near=.10):
    """Each opening of the known garment with the one built for it: lengths and mean distance both ways; the rest are holes."""
    from scipy.spatial import cKDTree
    mine, rows = openings(*sheet), []
    for length, line in openings(*truth):
        tree = cKDTree(line)
        far = [(tree.query(x)[0].mean() + cKDTree(x).query(line)[0].mean()) / 2 if x is not None else np.inf
               for _, x in mine]
        k = int(np.argmin(far)) if far else -1
        row = {"at": [round(float(v), 2) for v in line.mean(0)], "truth_m": round(length, 2)}
        if k >= 0 and far[k] < near:
            row.update(built_m=round(mine[k][0], 2), apart_mm=round(float(far[k]) * 1000, 1))
            mine[k] = (mine[k][0], None)
        rows.append(row)
    return {"openings": rows, "missing_openings": sum("built_m" not in r for r in rows),
            "unwanted_holes": sum(x is not None for _, x in mine)}


def fold_error(garment, truth, count=30_000):
    """Degrees between the surface directions at matching places: [middle, 90 %]. Folds left out show here."""
    from scipy.spatial import cKDTree
    out = []
    for points, tris in (garment, truth):
        normal = np.cross(points[tris[:, 1]] - points[tris[:, 0]], points[tris[:, 2]] - points[tris[:, 0]])
        area = np.linalg.norm(normal, axis=1)
        rng = np.random.default_rng(len(out))
        t = rng.choice(len(tris), count, p=area / area.sum())
        out.append(((points[tris[t]] * rng.dirichlet((1, 1, 1), count)[:, :, None]).sum(1), normal[t] / area[t, None]))
    (a, m), (b, n) = out
    # Either side of a cloth with thickness may be the nearer one.
    turn = np.degrees(np.arccos(np.clip(np.abs((m[cKDTree(a).query(b)[1]] * n).sum(1)), 0, 1)))
    return [round(float(v), 1) for v in np.percentile(turn, (50, 90))]


def thickness(points, tris, count=20_000, reach=.03):
    """Millimetres from the outer to the inner side, None for a single sheet: [5 %, middle, 95 %]."""
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(0)
    normal = np.cross(points[tris[:, 1]] - points[tris[:, 0]], points[tris[:, 2]] - points[tris[:, 0]])
    area = np.linalg.norm(normal, axis=1)
    t = rng.choice(len(tris), count, p=area / area.sum())
    weight = rng.dirichlet((1, 1, 1), count)
    at, way = (points[tris[t]] * weight[:, :, None]).sum(1), normal[t] / area[t, None]
    dist, near = cKDTree(at).query(at, k=60, distance_upper_bound=reach)
    known = near < count
    turned = known & ((way[np.where(known, near, 0)] * way[:, None]).sum(2) < -.7)
    deep = np.where(turned, np.abs(((at[np.where(known, near, 0)] - at[:, None]) * way[:, None]).sum(2)), np.inf)
    first = np.where(turned.any(1), deep[np.arange(count), np.argmax(turned, 1)], np.inf)
    good = first[np.isfinite(first)]
    return [round(float(v) * 1000, 1) for v in np.percentile(good, (5, 50, 95))] if len(good) > .5 * count else None


def scatter(points, tris, count=60_000, seed=0):
    rng = np.random.default_rng(seed)
    a, b, c = (points[tris[:, i]] for i in range(3))
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    t = rng.choice(len(tris), count, p=area / area.sum())
    u, v = rng.random((2, count, 1))
    flip = u + v > 1
    u, v = np.where(flip, 1 - u, u), np.where(flip, 1 - v, v)
    return a[t] + u * (b[t] - a[t]) + v * (c[t] - a[t])


def inside_share(garment, dummy):
    """Share of the garment's surface that lies inside the dummy."""
    import trimesh
    points = scatter(*garment, count=4000)
    body = trimesh.Trimesh(*dummy, process=False)
    near, _, face = trimesh.proximity.closest_point(body, points)
    return float((((points - near) * body.face_normals[face]).sum(1) < -1e-4).mean())


def score(garment, dummy, truth=None, masks=None, size=512):
    """masks: {angle: (size, size) bool} of the garment as drawn, used for the outline when there is no known shape."""
    everything = np.concatenate([m[0] for m in (dummy, truth or garment)])
    low, high = everything.min(0), everything.max(0)
    report = {"angles": {}, **shape(*garment)}
    lit = wrong = opening = closed = 0
    for yaw in ANGLES:
        view = View(yaw, low, high, size)
        mine, body = view.depth(*garment)[0], view.depth(*dummy)[0]
        row = report["angles"][yaw] = {}
        have, shown = np.isfinite(mine), mine > body + NEAR
        if truth is not None:
            real = view.depth(*truth)[0]
            want, seen = np.isfinite(real), real > body + NEAR
            on_body = np.isfinite(body)
            row["outline"] = round(overlap(have, want), 4)
            row["bare"] = int((seen & on_body & ~shown).sum())             # the dummy shows where cloth belongs
            row["covered"] = int((want & ~seen & on_body & shown).sum())   # cloth over a place the garment leaves open
            lit, wrong = lit + int((seen & on_body).sum()), wrong + row["bare"]
            opening, closed = opening + int((want & ~seen & on_body).sum()), closed + row["covered"]
        elif masks and yaw in masks:
            row["outline"] = round(overlap(shown, masks[yaw]), 4)
    outlines = [r["outline"] for r in report["angles"].values() if "outline" in r]
    if outlines:
        report.update(outline_mean=round(float(np.mean(outlines)), 4), outline_worst=min(outlines))
    report["inside_dummy"] = round(inside_share(garment, dummy), 4)
    if truth is not None:
        from scipy.spatial import cKDTree
        a, b = scatter(*garment), scatter(*truth, seed=1)
        there, back = cKDTree(b).query(a)[0] * 1000, cKDTree(a).query(b)[0] * 1000
        report.update(dummy_showing=round(wrong / max(lit, 1), 4),
                      opening_kept=round(1 - closed / opening, 4) if opening > 50 else None,
                      extra_mm=[round(float(v), 1) for v in (there.mean(), np.percentile(there, 95))],
                      missing_mm=[round(float(v), 1) for v in (back.mean(), np.percentile(back, 95))],
                      truth=shape(*truth))
    return report


def picture(garment, dummy, low, high, yaw, size, colour=(196, 120, 70)):
    """The garment on the grey dummy, plainly lit, with back faces of the cloth darker."""
    view = View(yaw, low, high, size)
    out = np.full((size, size, 3), 245.)
    front = np.full((size, size), -np.inf)
    for (points, tris), tint in ((dummy, (150, 150, 150)), (garment, colour)):
        if not len(tris):
            continue
        z, seen = view.depth(points, tris)
        normal = np.cross(points[tris[:, 1]] - points[tris[:, 0]], points[tris[:, 2]] - points[tris[:, 0]]) @ view.rot.T
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
        light = .35 + .65 * np.abs(normal @ (np.array([.35, .5, .8]) / np.linalg.norm([.35, .5, .8])))
        light = np.where(normal[:, 2] < 0, .55 * light, light)
        win = z > front
        out[win] = np.array(tint, float) * light[seen[win]][:, None] * 1.15
        front[win] = z[win]
    return np.clip(out, 0, 255).astype(np.uint8)


def sheet(rows, dummy, path, size=420):
    """rows: [(label, mesh)], one line of eight angles each, all at one scale."""
    from PIL import Image, ImageDraw
    everything = np.concatenate([dummy[0], *(m[0] for _, m in rows)])
    low, high = everything.min(0), everything.max(0)
    page = Image.new("RGB", (size * len(ANGLES), (size + 18) * len(rows)), "white")
    draw = ImageDraw.Draw(page)
    for y, (label, mesh) in enumerate(rows):
        for x, yaw in enumerate(ANGLES):
            page.paste(Image.fromarray(picture(mesh, dummy, low, high, yaw, size)), (x * size, y * (size + 18) + 18))
            draw.text((x * size + 4, y * (size + 18) + 3), f"{label}  {yaw}", fill="black")
    page.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("garment", type=Path)
    parser.add_argument("dummy", type=Path)
    parser.add_argument("--truth", type=Path)
    parser.add_argument("--sheet", type=Path)
    args = parser.parse_args()
    garment, dummy = load(args.garment), load(args.dummy)
    truth = load(args.truth) if args.truth else None
    print(json.dumps(score(garment, dummy, truth)))
    if args.sheet:
        sheet(([("truth", truth)] if truth else []) + [("built", garment)], dummy, args.sheet)


if __name__ == "__main__":
    main()
