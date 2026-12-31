"""Topology of triangle soups after welding glTF attribute seams, in linear space."""
import numpy as np


class QualityError(ValueError):
    def __init__(self, codes, message):
        self.codes = codes
        super().__init__(f"{', '.join(codes)}: {message}" if codes else message)


def dense_decode(path):
    """Read only the packed TRELLIS decode. Never expand its loops into Blender objects."""
    import json
    import struct

    with path.open("rb") as stream:
        magic, version, size, length, kind = struct.unpack("<4sIII4s", stream.read(20))
        if (magic, version, size, kind) != (b"glTF", 2, path.stat().st_size, b"JSON") or length > 16 << 20:
            raise ValueError("Invalid dense mesh header")
        doc = json.loads(stream.read(length))
        length, kind = struct.unpack("<I4s", stream.read(8))
        start = stream.tell()
    mesh, = doc["meshes"]
    prim, = mesh["primitives"]
    if (kind != b"BIN\0" or start + length != size or doc["nodes"] != [{"mesh": 0}]
            or prim.get("mode", 4) != 4 or "targets" in prim):
        raise ValueError("Expected a single untransformed TRELLIS mesh")

    def read(index, component, layout, dtype):
        acc = doc["accessors"][index]
        view = doc["bufferViews"][acc["bufferView"]]
        offset = view.get("byteOffset", 0)
        count = acc["count"] * (3 if layout == "VEC3" else 1)
        if (acc["type"] != layout or acc["componentType"] != component or "sparse" in acc
                or acc.get("byteOffset", 0) or "byteStride" in view or view["buffer"] != 0
                or count <= 0 or count * 4 != view["byteLength"] or offset < 0 or offset + count * 4 > length):
            raise ValueError("Invalid packed TRELLIS mesh buffer")
        return np.memmap(path, dtype, "r", offset=start + offset, shape=(count,)).reshape(-1, 3)

    pos = read(prim["attributes"]["POSITION"], 5126, "VEC3", "<f4")
    faces = read(prim["indices"], 5125, "SCALAR", "<u4")
    if faces.max() >= len(pos):
        raise ValueError("Invalid TRELLIS vertex index")
    # The glTF importer discards unused points and rotates Y up to Z up.
    used = np.zeros(len(pos), bool)
    used[faces] = True
    points = pos[used]
    points[:, [1, 2]] = points[:, [2, 1]]
    points[:, 1] *= -1
    if not np.isfinite(points).all():
        raise ValueError("Non-finite TRELLIS positions")
    if not used.all():
        remap = used.cumsum(dtype=np.int32) - 1
        faces = remap[faces]
    return points, faces


def top_patch(z):
    """Approximate surface share by raw decoder points, before welding or voxel repair."""
    if not len(z):
        return {}
    head = int(np.count_nonzero(z >= z.max() - np.ptp(z) / 5))
    contact = int(np.count_nonzero(z >= .4999))
    # A round crown can have many points in the last two thousandths of the
    # unit cube. Clipping piles them up in the very last tenth of a thousandth.
    band = int(np.count_nonzero(z >= .498))
    share = contact / max(head, 1)
    return {"points": contact, "top_fifth_points": head, "share": round(share, 7),
            "flat": contact >= 32 and share >= .0003 and contact >= .15 * band}


def face_target(job):
    return job.get("faces", 64000 if job.get("resolution") == 1024 else 16000)


def mesh_volume(pos, faces):
    volume = 0.
    for i in range(0, len(faces), 250_000):
        a, b, c = pos[faces[i:i+250_000]].astype(np.float64).transpose(1, 0, 2)
        volume += np.einsum("ij,ij->", a, np.cross(b, c))
    return float(volume / 6)


def volume_warning(volume, reference, area=0., pitch=0.):
    if volume < .8 * reference:
        return (f"MESH_VOLUME: only {volume / reference:.0%} of the 256-cell filling remains. "
                "The mesh may be hollow even with closed edges. Check a cross-section or use resolution 512.")
    # A thin wall of thickness t has two sides, so 2V/A approximates t.
    # Both fills can leak through the same gap and agree on a hollow shell.
    if 2 * volume < 5 * pitch * area:
        return ("MESH_VOLUME: very thin surface for the enclosed volume. "
                "Check a cross-section for a hollow shell if you expected a solid.")


def flake_vertices(pos, faces, pitch):
    """After exterior filling, only discard tiny closed flecks next to the main surface."""
    labels = _component_labels(faces, len(pos))
    main = np.bincount(labels[faces[:, 0]]).argmax()
    other = np.flatnonzero(labels != main)
    if not len(other):
        return [], 0
    primary = labels[faces[:, 0]] == main
    limit = abs(mesh_volume(pos, faces[primary])) * .0001
    # Preserve isolated details, such as a loose earring. Use the repair
    # lattice to look for the nearby wall without building a second BVH.
    grid = np.rint((pos - pos.min(axis=0)) / pitch).astype(np.int32) + 5
    wall = np.zeros(grid.max(axis=0) + 6, bool)
    wall[tuple(grid[labels == main].T)] = True
    small = faces[~primary]
    remove, count = [], 0
    for label in np.unique(labels[other]):
        ids = other[labels[other] == label]
        if np.ptp(pos[ids], axis=0).max() >= 12 * pitch:
            continue
        part = small[labels[small[:, 0]] == label]
        if not len(part) or not 0 < mesh_volume(pos, part) < limit:
            continue
        edges = _edge_counts(part, len(pos))
        if edges["open_edges"] or edges["nonmanifold_edges"] or edges["winding_conflicts"]:
            continue
        if any(wall[x-4:x+5, y-4:y+5, z-4:z+5].any() for x, y, z in grid[ids]):
            remove.extend(ids.tolist())
            count += 1
    return remove, count


def collapsed_islands(pos, faces):
    """Vertices of isolated, zero-volume shells left by quadric collapse."""
    # A tiny shell can collapse to two triangles sharing all three vertices.
    # Never strip faces attached to a surviving component or a large feature.
    degree = np.bincount(faces.ravel(), minlength=len(pos))
    candidates = faces[(degree[faces] == 2).all(axis=1)]
    if not len(candidates):
        return []
    limit = np.ptp(pos, axis=0).max() * (4 / 256)  # four repair voxels
    seen = set()
    remove = []
    for face in candidates:
        a, b, c = map(int, np.roll(face, -face.argmin()))
        if a == b or a == c or b == c:
            continue
        if (a, c, b) in seen and np.ptp(pos[face], axis=0).max() <= limit:
            remove.extend((a, b, c))
        seen.add((a, b, c))
    return remove


def weld_labels(pos):
    # Same six-decimal weld as the original inspector. Sort scalar keys rather
    # than lexicographic rows for the millions of points in a raw decode.
    xyz = np.rint(pos.astype(np.float64) * 1e6)
    xyz -= xyz.min(axis=0)
    if xyz.max() < 2**21:
        x, y, z = xyz.astype(np.uint64).T
        keys = (x << 42) | (y << 21) | z
    else:
        xyz[xyz == 0] = 0.  # signed zero
        keys = np.ascontiguousarray(xyz).view("V24").ravel()
    _, labels = np.unique(keys, return_inverse=True)
    return labels.astype(np.int32).reshape(-1)


def _component_labels(tri, count):
    # Union by minimum label, with pointer jumping. Two edges span each face.
    root = np.arange(count, dtype=np.int32)
    while True:
        before = root.copy()
        for i in range(0, len(tri), 250_000):
            a, b, c = root[tri[i:i+250_000]].T
            m = np.minimum(np.minimum(a, b), c)
            for v in (a, b, c):
                np.minimum.at(root, v, m)
        root = root[root]
        if np.array_equal(before, root):
            break
    return root


def _components(tri, count):
    root = _component_labels(tri, count)
    sizes = np.bincount(root[tri[:, 0]])
    return np.sort(sizes[sizes > 0])[::-1]


def _edge_counts(tri, count):
    # Pack each unordered pair plus its direction into one word. Shared edges
    # should have precisely two opposite incidences, including across UV seams.
    edges = np.empty((3, len(tri)), dtype=np.uint64)
    for i in range(3):
        a, b = tri[:, i-1], tri[:, i]
        edges[i] = np.minimum(a, b)
        edges[i] *= count
        edges[i] += np.maximum(a, b).astype(np.uint64)
        edges[i] <<= 1
        edges[i] |= a > b
    edges = edges.ravel()
    edges.sort()
    reverse = (edges & 1).astype(bool)
    edges >>= 1
    starts = np.flatnonzero(np.r_[True, edges[1:] != edges[:-1]])
    counts = np.diff(starts, append=len(edges))
    pairs = starts[counts == 2]
    return {"open_edges": int(np.count_nonzero(counts == 1)),
            "nonmanifold_edges": int(np.count_nonzero(counts > 2)),
            "max_edge_incidence": int(counts.max(initial=0)),
            "winding_conflicts": int(np.count_nonzero(reverse[pairs] == reverse[pairs+1]))}


def topology_summary(pos, faces):
    if not len(pos):
        return {"components": 0, "largest_face_counts": [], "degenerate_triangles": len(faces),
                "duplicate_triangles": 0, **_edge_counts(np.empty((0, 3), dtype=np.int32), 0)}
    labels = weld_labels(pos)
    count = int(labels.max()) + 1
    tri = labels[faces]
    # Chunk the coordinate gather so peak memory is dominated by index arrays.
    valid = np.empty(len(faces), dtype=bool)
    degenerate = 0
    for i in range(0, len(faces), 250_000):
        at = slice(i, i+250_000)
        a, b, c = tri[at].T
        x, y, z = pos[faces[at]].astype(np.float64).transpose(1, 0, 2)
        cross = np.cross(y-x, z-x)
        valid[at] = (a != b) & (a != c) & (b != c)
        degenerate += int(np.count_nonzero(~valid[at] | (np.einsum("ij,ij->i", cross, cross) <= 1e-24)))
    tri = tri[valid]
    sizes = _components(tri, count)
    # Reversed and cyclically permuted duplicates count too.
    ordered = np.sort(tri, axis=1)
    if count < 2**21:
        a, b, c = ordered.astype(np.uint64).T
        keys = (a << 42) | (b << 21) | c
    else:
        keys = np.ascontiguousarray(ordered).view("V12").ravel()
    duplicates = len(tri) - len(np.unique(keys))
    return {"components": len(sizes), "largest_face_counts": sizes[:8].tolist(),
            "degenerate_triangles": degenerate, "duplicate_triangles": duplicates,
            **_edge_counts(tri, count)}


def quality_codes(topo, triangles, allow_open=False, *, strict=False):
    """Reject widespread damage, keeping the generic inspector usable for cards."""
    codes = []
    if not triangles or topo["degenerate_triangles"] == triangles:
        codes.append("MESH_EMPTY")
    if not allow_open and topo["open_edges"] > (0 if strict else max(8, triangles * .01)):
        codes.append("MESH_TORN")
    if topo["nonmanifold_edges"] > (0 if strict else triangles * .002) or topo["max_edge_incidence"] > 4:
        codes.append("MESH_NONMANIFOLD")
    if topo["duplicate_triangles"] > (0 if strict else triangles * .001):
        codes.append("MESH_OVERLAP")
    if topo["degenerate_triangles"] > (0 if strict else triangles * .002):
        codes.append("MESH_DEGENERATE")
    if topo["winding_conflicts"] > (0 if strict else max(1, triangles * .005)):
        codes.append("MESH_WINDING")
    return codes


def regression_codes(before, after):
    """Guard against a closed but shattered or truncated reduction."""
    codes = []
    old = np.array(before["bbox_size"])
    new = np.array(after["bbox_size"])
    if ((new < old * .8) | (new > old * 1.25)).any():
        codes.append("MESH_BOUNDS")
    if after["topology"]["components"] > max(8, 2 * before["topology"].get("components", 0)):
        codes.append("MESH_FRAGMENTED")
    return codes


def exterior(shell):
    """Six-connected flood from the padded boundary, swept a scan line at a time."""
    outside = np.zeros_like(shell)
    outside[0] = True
    while True:
        old = outside.sum()
        for axis in range(3):
            for step in (1, -1):
                air = np.moveaxis(outside, axis, 0)[::step]
                wall = np.moveaxis(shell, axis, 0)[::step]
                for i in range(1, len(air)):
                    air[i] |= air[i-1] & ~wall[i]
        if old == outside.sum():
            return outside
