"""Audit the maps actually embedded in a meshprep GLB, excluding atlas padding."""
import io

import numpy as np


def covered_samples(uv, size):
    """Pixel centres inside a UV triangle. Use its centroid for subpixel faces."""
    tri = uv * size
    lo = np.maximum(0, np.ceil(tri.min(axis=0) - .5).astype(int))
    hi = np.minimum(size - 1, np.floor(tri.max(axis=0) - .5).astype(int))
    a, b, c = tri
    u, v = b-a, c-a
    det = u[0]*v[1] - u[1]*v[0]
    if abs(det) >= 1e-10:
        x = np.arange(lo[0], hi[0]+1) + .5 - a[0]
        y = np.arange(lo[1], hi[1]+1)[:, None] + .5 - a[1]
        s = (x*v[1] - y*v[0]) / det
        t = (y*u[0] - x*u[1]) / det
        rows, cols = np.nonzero((s >= 0) & (t >= 0) & (s+t <= 1))
        if len(rows):
            return rows + lo[1], cols + lo[0]
    x, y = np.clip(tri.mean(axis=0).astype(int), 0, size-1)
    return np.array([y]), np.array([x])


def interior_samples(uv, size):
    """Pixel centres strictly inside a UV triangle."""
    rows, cols = covered_samples(uv, size)
    delta = uv[1:] - uv[0]
    if abs(np.linalg.det(delta)) <= 1e-14:
        return rows[:0], cols[:0]
    points = np.stack((cols + .5, rows + .5), axis=-1) / size
    st = (points - uv[0]) @ np.linalg.inv(delta)
    use = (st.min(-1) > 1e-7) & (st.sum(-1) < 1 - 1e-7)
    return rows[use], cols[use]


def uv_overlap(uvs, size):
    """Count overlapping strict interior samples, excluding shared triangle edges."""
    counts = np.zeros((size, size), np.uint32)
    bounds = np.array([size, size])
    for uv in uvs:
        counts[interior_samples(uv, bounds)] += 1
    sampled = int(np.count_nonzero(counts))
    overlap = int(np.count_nonzero(counts > 1))
    return {"resolution": size, "interior_texels": sampled, "overlap_texels": overlap,
            "status": "fail" if overlap else "pass" if sampled else "not checked"}


def surface_areas(triangles):
    a, b, c = triangles.astype(np.float64).transpose(1, 0, 2)
    return np.linalg.norm(np.cross(b-a, c-a), axis=1) / 2


def projection_audit(triangles, uvs, blue, ao, misses=None, coverage=None, *, limits=None):
    """Average covered texels per triangle and weight by its surface area."""
    if blue.shape != ao.shape or len(uvs) != len(triangles):
        raise ValueError("Inconsistent projection maps or UV triangles")
    if not np.isfinite(uvs).all() or uvs.min() < -1e-5 or uvs.max() > 1.00001:
        raise ValueError("MESH_UV_RANGE: invalid UV coordinates")
    size = np.array(blue.shape[::-1])
    areas = surface_areas(triangles)
    if not areas.sum():
        raise ValueError("MESH_EMPTY: no surface area to inspect")
    # One needle without UV area is no harm. A visible part of the surface without texture is.
    edge = (uvs[:, 1:] - uvs[:, :1]) * size
    empty = np.abs(edge[:, 0, 0] * edge[:, 1, 1] - edge[:, 0, 1] * edge[:, 1, 0]) < 1e-10
    if areas[empty].sum() > .01 * areas.sum():
        raise ValueError(f"MESH_UV_EMPTY: {areas[empty].sum() / areas.sum():.0%} of the surface has no UV area")
    bad = np.stack((blue < 128, ao == 0, np.zeros_like(blue, bool) if misses is None else misses), axis=-1)
    rates = np.empty((len(areas), 3))
    samples = 0
    for i, uv in enumerate(uvs):
        rows, cols = covered_samples(uv, size)
        if coverage is not None:
            coverage[rows, cols] = True
        samples += len(rows)
        rates[i] = bad[rows, cols].mean(axis=0)
    negative, zero, missed = np.clip(np.average(rates, weights=areas, axis=0), 0, 1)
    # Keep the original validation probe as well, for comparable evidence.
    x, y = np.clip((uvs.mean(axis=1)*size).astype(int), 0, size-1).T
    centroid = np.average(bad[y, x], weights=areas, axis=0)
    codes = []
    for key, value, code in (("max_negative_z_fraction", negative, "PROJECTION_NEGATIVE_Z"),
                             ("max_zero_ao_fraction", zero, "PROJECTION_ZERO_AO"),
                             ("max_miss_fraction", missed if misses is not None else None, "PROJECTION_MISSED")):
        limit = (limits or {}).get(key)
        if limit is not None and value is not None and value > limit:
            codes.append(code)
    return {"ok": not codes, "codes": codes, "triangles": len(areas), "samples": samples,
            "negative_z_fraction": float(negative), "zero_ao_fraction": float(zero),
            **({"miss_fraction": float(missed)} if misses is not None else {}),
            "centroid_negative_z_fraction": float(centroid[0]), "centroid_zero_ao_fraction": float(centroid[1])}


def replace_rejected(coverage, rejected, images, radius):
    """Grow valid samples within coverage and return a mask of unresolved texels."""
    valid = coverage & ~rejected
    rows, cols = np.nonzero(coverage & rejected)
    for _ in range(radius):
        if not len(rows):
            break
        remaining = np.ones(len(rows), bool)
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            y = np.clip(rows + dy, 0, valid.shape[0]-1)
            x = np.clip(cols + dx, 0, valid.shape[1]-1)
            fill = remaining & valid[y, x]
            for image in images:
                image[rows[fill], cols[fill]] = image[y[fill], x[fill]]
            remaining[fill] = False
        valid[rows[~remaining], cols[~remaining]] = True
        rows, cols = rows[remaining], cols[remaining]
    return coverage & ~valid


def audit_fallback(audit, triangles, uvs, unfilled, *, max_fraction=None):
    """Measure remaining default texels by surface area, independent of paint colour."""
    count = int(np.count_nonzero(unfilled))
    fraction = 0.
    affected = 0
    if count:
        size = np.array(unfilled.shape[::-1])
        rates = [unfilled[covered_samples(uv, size)].mean() for uv in uvs]
        fraction = float(np.average(rates, weights=surface_areas(triangles)))
        affected = int(np.count_nonzero(rates))
    audit.update(unfilled_texels=count, fallback_fraction=fraction, fallback_triangles=affected)
    if max_fraction is not None and fraction > max_fraction:
        audit["codes"].append("PROJECTION_FALLBACK")
        audit["ok"] = False


def inspect_projection(path, *, limits=None):
    from PIL import Image
    import glbcheck
    doc, blob, _ = glbcheck._parse_glb_container(path)
    prim = doc["meshes"][0]["primitives"][0]
    mat = doc["materials"][prim["material"]]

    def array(idx):
        return glbcheck._read_accessor_array(idx, doc["accessors"], doc["bufferViews"], [blob])

    def channel(slot, index):
        texture = doc["textures"][mat[slot]["index"]]
        image = doc["images"][texture["source"]]
        view = doc["bufferViews"][image["bufferView"]]
        start = view.get("byteOffset", 0)
        with Image.open(io.BytesIO(blob[start:start+view["byteLength"]])) as im:
            return np.array(im.convert("RGB").getchannel(index))

    indices = array(prim["indices"]).reshape(-1, 3)
    pos = array(prim["attributes"]["POSITION"])[indices]
    uv = array(prim["attributes"]["TEXCOORD_0"])[indices]
    return projection_audit(pos, uv, channel("normalTexture", 2), channel("occlusionTexture", 0), limits=limits)
