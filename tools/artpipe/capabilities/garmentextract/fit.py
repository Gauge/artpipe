"""Registration, cloth clearance and a measured belt for garment extraction."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
import trimesh

from .finish import graph, pair_rings


def anchor_regions(points):
    y = points[:, 1]
    s = max(np.ptp(y), 1e-6)
    t = (y - y.min()) / s
    x = points[:, 0] - np.median(points[t > .91, 0])
    spread = max(np.max(np.abs(x)), s * .12)
    hand_band = (t > .39) & (t < .58)
    return {
        "head": t > .91,
        "right_hand": hand_band & (x < -.84 * spread),
        "left_hand": hand_band & (x > .84 * spread),
        "right_foot": (t < .075) & (x < 0),
        "left_foot": (t < .075) & (x >= 0),
    }


def register(moving, fixed, supplied=None):
    """Use an explicit pose transform or fit scale, level stance and yaw to five exposed anchors."""
    result = moving.copy()
    source = np.asarray(moving.vertices)
    ref = np.asarray(fixed.vertices)
    reference = {key: ref[mark] for key, mark in anchor_regions(ref).items() if mark.any()}
    transform = np.eye(4)
    if supplied is not None:
        transform = np.asarray(supplied, dtype=float)
    else:
        scale = np.ptp(ref[:, 1]) / max(np.ptp(source[:, 1]), 1e-8)
        transform[:3, :3] *= scale
        transform[1, 3] = ref[:, 1].min() - source[:, 1].min() * scale
        p_head = source[anchor_regions(source)["head"]]
        offset = np.median(reference["head"], axis=0) - np.median(p_head, axis=0) * scale
        transform[[0, 2], 3] = offset[[0, 2]]
    result.apply_transform(transform)
    masks = anchor_regions(result.vertices)
    keys = [k for k in reference if masks[k].any()]
    trees = {key: cKDTree(reference[key]) for key in keys}
    if supplied is None and len(keys) >= 3:
        for _ in range(20):
            p, q = [], []
            for key in keys:
                points = result.vertices[masks[key]]
                distance, near = trees[key].query(points)
                kept = np.flatnonzero(distance <= np.quantile(distance, .70))
                sample = kept[np.linspace(0, len(kept) - 1, 160).astype(int)]
                p.append(points[sample])
                q.append(reference[key][near[sample]])
            p, q = np.vstack(p), np.vstack(q)
            pc, qc = p.mean(0), q.mean(0)
            a, _, b = np.linalg.svd((p-pc).T @ (q-qc))
            rot = a @ b
            yaw = np.clip(np.arctan2(rot[2, 0], rot[2, 2]), -.026, .026)
            cos, sin = np.cos(yaw), np.sin(yaw)
            step = np.eye(4)
            step[:3, :3] = [[cos, 0, sin], [0, 1, 0], [-sin, 0, cos]]
            step[:3, 3] = qc - step[:3, :3] @ pc
            step[1, 3] = 0.
            result.apply_transform(step)
            transform = step @ transform
    distances = {}
    for key in keys:
        points = result.vertices[masks[key]]
        d = np.r_[trees[key].query(points)[0], cKDTree(points).query(reference[key])[0]]
        distances[key] = {"median_mm": round(float(np.median(d)) * 1000, 2),
                          "p90_mm": round(float(np.quantile(d, .9)) * 1000, 2)}
    return result, transform, distances


def signed_surface(surface, points, candidates=16):
    """Local signed distance to the nearest sampled triangle with oriented normals."""
    search = cKDTree(surface.triangles_center)
    faces = surface.triangles
    normals = surface.face_normals
    out = []
    k = min(candidates, len(faces))
    for start in range(0, len(points), 2500):
        p = points[start:start + 2500]
        ids = search.query(p, k=k)[1].reshape(len(p), k)
        near = trimesh.triangles.closest_point(faces[ids].reshape(-1, 3, 3), np.repeat(p, k, axis=0))
        q = p[:, None] - near.reshape(-1, k, 3)
        lengths = np.linalg.norm(q, axis=2)
        i = np.arange(len(p))
        near_face = lengths.argmin(1)
        normal = normals[ids[i, near_face]]
        vector = q[i, near_face]
        distance = np.linalg.norm(vector, axis=1) * np.sign(np.sum(normal * vector, axis=1))
        out.append((distance, normal))
    return tuple(np.concatenate(values) for values in zip(*out))


def press_under(mesh, exterior, *, keep=None, clearance=.004, cap=.04):
    """Move a copy inward where it intersects the known outer face."""
    result = mesh.copy()
    original = np.asarray(mesh.vertices)
    current = original.copy()
    adj = graph(mesh.faces, len(current))
    keep = np.zeros(len(current), bool) if keep is None else np.asarray(keep, dtype=bool)
    for _ in range(6):
        signed, normal = signed_surface(exterior, current)
        agreement = np.sum(normal * mesh.vertex_normals, axis=1)
        active = (signed > -clearance) & (signed < .16) & (agreement > .18) & ~keep
        motion = -normal * np.clip(np.where(active, signed + clearance, 0), 0, .017)[:, None]
        for _ in range(4):
            motion = .56 * motion + .44 * (adj @ motion)
        motion[keep] = 0
        delta = current + motion - original
        delta /= np.maximum(1., np.linalg.norm(delta, axis=1, keepdims=True) / cap)
        current = original + delta
    result.vertices = current
    shift = np.linalg.norm(current - original, axis=1)
    return result, {"moved": int(np.count_nonzero(shift > .0001)), "max_mm": round(float(shift.max()) * 1000, 2)}


def belt(surface, height, width_mm, thickness_mm=4.):
    """Measure a closed leather band directly on the native waist section."""
    width, thickness = width_mm * .001, thickness_mm * .001
    parts = []
    positions = np.arange(128) * (2 * np.pi / 128)
    for y, shift in [(height-width/2, .001), (height+width/2, .001),
                     (height+width/2, -thickness), (height-width/2, -thickness)]:
        section = surface.section(plane_normal=[0, 1, 0], plane_origin=[0, y, 0])
        if section is None or not section.discrete:
            raise ValueError("Cannot measure a closed waist at the selected belt height")
        cut = max(section.discrete, key=lambda p: np.ptp(p[:, 0]) * np.ptp(p[:, 2]))[:, [0, 2]]
        center = cut.mean(0)
        d = cut - center
        theta = np.arctan2(d[:, 1], d[:, 0]) % (2 * np.pi)
        radii = np.linalg.norm(d, axis=1)
        r = gaussian_filter1d(np.interp(positions, theta, radii, period=2*np.pi), 2., mode="wrap") + shift
        parts.append(np.c_[center[0] + r * np.cos(positions), np.full(len(r), y), center[1] + r * np.sin(positions)])
    rings = np.arange(512).reshape(4, 128)
    faces = np.vstack([pair_rings(a, b) for a, b in zip(rings, np.roll(rings, -1, axis=0))])
    result = trimesh.Trimesh(np.vstack(parts), faces, process=False)
    result.fix_normals()
    return result


def buckle(band, z_size=.006):
    """Closed rectangular buckle with a clear opening and its tongue."""
    center = band.bounds.mean(0)
    height = np.ptp(band.vertices[:, 1])
    width = height * 1.65
    rail = height * .135
    z = band.bounds[1, 2]
    pieces = []
    for x, y, dx, dy in [(0, height*.5, width, rail), (0, -height*.5, width, rail),
                         (width*.5, 0, rail, height), (-width*.5, 0, rail, height),
                         (0, 0, width*.73, rail*.67)]:
        box = trimesh.creation.box([dx, dy, z_size])
        box.apply_translation([center[0]+x, center[1]+y, z + z_size*.25])
        pieces.append(box)
    metal = trimesh.util.concatenate(pieces)
    metal.visual.vertex_colors = [152, 131, 84, 255]
    return metal
