"""Finds a base plate or backdrop in a reconstructed mesh that the cutout does not explain."""
import numpy as np

POINTS = 40_000          # surface samples, enough for a 96 px silhouette
CELLS = 48               # raster of a footprint
SIDE = 72                # raster of a silhouette
THICK = 0.05             # a plate is at most this thick, share of the longest side
FLAT = 0.94              # |cos| between a face and the plate, about 20 degrees
WIDE = 0.80              # a plate reaches over this share of the mesh in both of its directions
FILLED = 0.70            # and fills this share of its own box
GAIN = 0.05              # silhouette overlap gained without the plate before it counts as unexplained


def load(path):
    """World-space positions and triangles of a GLB."""
    from pathlib import Path
    import glbcheck
    doc, blob, _ = glbcheck._parse_glb_container(Path(path))
    accessors, views = doc.get("accessors", []), doc.get("bufferViews", [])
    nodes, errors = doc.get("nodes", []), []
    children = {c for node in nodes for c in node.get("children", [])}
    points, faces, base = [], [], 0
    stack = [(i, np.eye(4)) for i in range(len(nodes)) if i not in children]
    while stack:
        index, parent = stack.pop()
        node = nodes[index]
        world = parent @ glbcheck._node_local_matrix(node, index, errors)
        stack.extend((c, world) for c in node.get("children", []))
        if "mesh" not in node:
            continue
        for prim in doc["meshes"][node["mesh"]]["primitives"]:
            def read(index):
                return np.asarray(glbcheck._read_accessor_array(index, accessors, views, [blob or b""]))
            pos = read(prim["attributes"]["POSITION"]).astype(np.float64)
            tri = read(prim["indices"]).reshape(-1) if "indices" in prim else np.arange(len(pos))
            points.append(pos @ world[:3, :3].T + world[:3, 3])
            faces.append(tri.astype(np.int64).reshape(-1, 3) + base)
            base += len(pos)
    if not points:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64)
    return np.concatenate(points), np.concatenate(faces)


def sample(pos, faces, count=POINTS):
    """Evenly spread surface points with their face normals. The same mesh gives the same points."""
    a, b, c = (pos[faces[:, i]] for i in range(3))
    cross = np.cross(b - a, c - a)
    area = np.linalg.norm(cross, axis=1)
    keep = area > 0
    a, b, c, cross, area = a[keep], b[keep], c[keep], cross[keep], area[keep]
    if not len(area):
        return np.zeros((0, 3)), np.zeros((0, 3))
    rng = np.random.default_rng(17)
    pick = np.searchsorted(np.cumsum(area) / area.sum(), (np.arange(count) + 0.5) / count).clip(max=len(area) - 1)
    u, v = rng.random((2, count))
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    points = a[pick] + u[:, None] * (b - a)[pick] + v[:, None] * (c - a)[pick]
    return points, (cross / area[:, None])[pick]


def _frame(normal):
    side = np.cross(normal, np.eye(3)[np.argmin(np.abs(normal))])
    side /= np.linalg.norm(side)
    return side, np.cross(normal, side)


def _directions(normals):
    """The few directions most of the surface faces, both signs counted as one."""
    half = normals[::8]
    half = np.where((half @ [0.03, 1, 0.07] < 0)[:, None], -half, half)
    found = []
    left = np.ones(len(half), bool)
    seeds = np.concatenate([np.eye(3), half[:: max(1, len(half) // 200)]])
    for _ in range(4):
        near = (np.abs(seeds @ half[left].T) > FLAT).sum(axis=1)
        best = seeds[near.argmax()]
        if near.max() < 0.05 * len(half):
            break
        close = np.abs(half @ best) > FLAT
        mean = (half[close] * np.sign(half[close] @ best)[:, None]).mean(axis=0)
        found.append(mean / np.linalg.norm(mean))
        left &= ~close
        if not left.any():
            break
    return found


def _fill(uv, low, high, solid=False):
    from scipy import ndimage
    grid = np.zeros((CELLS, CELLS), bool)
    at = ((uv - low) / np.maximum(high - low, 1e-9) * (CELLS - 1)).round().astype(int).clip(0, CELLS - 1)
    grid[at[:, 0], at[:, 1]] = True
    grid = ndimage.binary_closing(np.pad(grid, 2), iterations=2)[2:-2, 2:-2]
    if not solid:
        return grid
    # Inside of an outline that may have gaps: covered from both sides along its row and its column.
    row, column = (np.logical_or.accumulate(grid, axis) & np.logical_or.accumulate(np.flip(grid, axis), axis)[
        tuple(slice(None, None, -1) if i == axis else slice(None) for i in (0, 1))] for axis in (0, 1))
    return row & column


def plates(points, normals):
    """Large, flat, thin parts: [{normal, offset, thickness, reach, filled, mask}], largest first."""
    if not len(points):
        return []
    size = np.ptp(points, axis=0).max()
    found = []
    for normal in _directions(normals):
        depth = points @ normal
        facing = np.abs(normals @ normal) > FLAT
        if facing.sum() < 0.05 * len(points):
            continue
        order = np.sort(depth[facing])
        count = np.searchsorted(order, order + THICK * size, side="right") - np.arange(len(order))
        start = order[count.argmax()]
        slab = (depth >= start - 1e-9) & (depth <= start + THICK * size)
        flat = slab & facing
        if flat.sum() < 0.05 * len(points):
            continue
        axes = np.stack(_frame(normal), axis=1)
        uv = points @ axes
        # Turn the frame to the plate's own sides, else a square on its corner looks half empty.
        best = None
        for turn in np.radians(np.arange(0, 90, 5)):
            spin = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
            q = uv @ spin
            low, high = np.percentile(q[flat], [0.5, 99.5], axis=0)
            box = float(np.prod(high - low))
            if best is None or box < best[0]:
                best = box, q, low, high
        _, q, low, high = best
        reach = float(((high - low) / np.maximum(np.ptp(q, axis=0), 1e-9)).min())
        filled = float(_fill(q[flat], low, high).mean())
        if reach < WIDE or filled < FILLED or (high - low).min() < 0.3 * size:
            continue
        # The rest must stand out of the plate. A box or a book is flat but has no subject on it.
        rest = ~slab
        if rest.sum() < 0.1 * len(points) or np.ptp(depth) < 3 * THICK * size:
            if np.ptp(depth) < THICK * size:     # nothing but a sheet
                found.append({"normal": normal.round(3).tolist(), "thickness": round(float(np.ptp(depth) / size), 3),
                              "reach": 1.0, "filled": round(filled, 3), "surface": 1.0, "slab": slab, "sheet": True})
            continue
        # Next to a plate there is mostly air. Next to the side of a box there is the rest of the box.
        layers = ((depth > start + THICK * size) & (depth < start + 2 * THICK * size),
                  (depth < start) & (depth > start - THICK * size))
        if max(_fill(q[layer], low, high, solid=True).mean() if layer.any() else 0 for layer in layers) > FILLED:
            continue
        found.append({"normal": normal.round(3).tolist(), "thickness": round(float(np.ptp(depth[flat]) / size), 3),
                      "reach": round(reach, 3), "filled": round(filled, 3),
                      "surface": round(float(slab.mean()), 3), "slab": slab})
    return sorted(found, key=lambda row: -row["surface"])


def _cover(points):
    """Silhouette of projected points, framed and centred to the raster."""
    from scipy import ndimage
    low, high = points.min(axis=0), points.max(axis=0)
    scale = (SIDE - 1) / max((high - low).max(), 1e-9)
    at = ((points - (low + high) / 2) * scale + (SIDE - 1) / 2).round().astype(int).clip(0, SIDE - 1)
    grid = np.zeros((SIDE, SIDE), bool)
    grid[at[:, 1], at[:, 0]] = True
    return ndimage.binary_closing(np.pad(grid, 2), iterations=1)[2:-2, 2:-2]


def frame_mask(mask, side=SIDE):
    """The cutout's silhouette in the same frame."""
    from PIL import Image
    ys, xs = np.nonzero(mask)
    crop = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = crop.shape
    scale = side / max(h, w)
    size = max(1, round(w * scale)), max(1, round(h * scale))
    small = np.asarray(Image.fromarray(crop.astype(np.uint8) * 255).resize(size, Image.Resampling.BOX)) > 100
    out = np.zeros((side, side), bool)
    y, x = (side - small.shape[0]) // 2, (side - small.shape[1]) // 2
    out[y:y + small.shape[0], x:x + small.shape[1]] = small
    return out


def front_outline(pos, faces, mask):
    """Front projection in glTF coordinates. Keep the top fifth in the whole figure's frame."""
    import cv2
    side = 256
    xy = pos[:, :2] * [1, -1]
    xy -= xy.min(axis=0)
    span = xy.max(axis=0)
    scale = (side - 1) / max(span.max(), 1e-9)
    xy = np.rint((xy - span / 2) * scale + (side - 1) / 2).astype(np.int32)
    clay = np.zeros((side, side), np.uint8)
    for triangle in xy[faces]:
        cv2.fillConvexPoly(clay, triangle, 1)
    target = frame_mask(mask, side)
    common, union = (clay != 0) & target, (clay != 0) | target
    rows = np.flatnonzero(union.any(axis=1))
    top = slice(rows[0], rows[0] + max(1, round((rows[-1] - rows[0] + 1) / 5)))
    return {"front_iou": round(float(common.sum() / union.sum()), 4),
            "top_fifth_iou": round(float(common[top].sum() / union[top].sum()), 4)}


def _boxy(mask):
    """Share of its own turned box that the cutout fills. A sheet of paper seen from anywhere fills most of it."""
    import cv2
    ys, xs = np.nonzero(mask)
    (_, (w, h), _) = cv2.minAreaRect(np.stack([xs, ys], axis=1).astype(np.float32))
    return float(mask.sum() / max(1.0, (w + 1) * (h + 1)))


def match(points, target):
    """Best overlap of the mesh's outline with the cutout's over all plausible cameras."""
    best = 0.0, 0, 0
    def look(azimuth, elevation):
        a, e = np.radians([azimuth, elevation])
        right = np.array([np.cos(a), 0, -np.sin(a)])
        down = np.array([np.sin(a) * np.sin(e), -np.cos(e), np.cos(a) * np.sin(e)])
        grid = _cover(np.stack([points @ right, points @ down], axis=1))
        return float((grid & target).sum() / max(1, (grid | target).sum())), azimuth, elevation
    for elevation in (-10, 5, 20, 35, 55):
        for azimuth in range(0, 360, 15):
            best = max(best, look(azimuth, elevation))
    _, azimuth, elevation = best
    for up in (-7, 0, 7):
        for turn in (-7, 0, 7):
            best = max(best, look(azimuth + turn, elevation + up))
    return best


def inspect(path, mask=None):
    """What a mesh report says about a plate. `mask` is the cutout the mesh was made from."""
    points, normals = sample(*load(path))
    found = plates(points, normals)
    if not found:
        return {"found": False}
    plate = found[0]
    slab = plate.pop("slab")
    report = {"found": True, **plate}
    if plate.get("sheet"):
        # A full sheet for a picture whose subject does not fill its box: the paper was built, not the thing.
        report["explained"] = mask is None or not mask.any() or _boxy(mask) > 0.8
        return report
    if mask is not None and mask.any():
        target = frame_mask(mask)
        report["outline_with"] = round(match(points[::3], target)[0], 3)
        report["outline_without"] = round(match(points[~slab][::3], target)[0], 3)
        # The subject's own base is in the cutout, so the outline fits worse without it.
        report["explained"] = report["outline_without"] < report["outline_with"] + GAIN
    return report
