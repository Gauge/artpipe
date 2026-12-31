"""Part motion for `artpipe.parttree/1`: projective matrices, bend point maps and uncovered zones.

One module interprets `motion` for checks, joint paint, previews, `livesplash` and `cutoutrig`:
- `matrix(tree, name, values) -> (3, 3) float64`: projective transform from rest picture pixels to moved
  pixels, including every ancestor's motion (`M_root @ ... @ M_parent @ M_part`).
- `points(tree, name, values, xy) -> float64`: exact point map including non-rigid `bend` deformations.
- `uncovered(layers, tree, step=15.0, free=0.08) -> {name: bool (H, W)}`: pixels in each layer's rest
  coordinates that come into view over all motion ranges (plus 4 px margin and joint rounds).
- `running(tree, layers, play)` and `loop_value(run, phase)`: which parts move by themselves and how fast.
- `facing(tree, name, values=None) -> "front" | "edge" | "back"`: which side of a hinged plane faces the
  camera at `values`.

Value 0 is always the picture as drawn. Values outside a part's declared `range` raise `ValueError`.
"""

from __future__ import annotations

import math


def _is_num(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _xy(value):
    if isinstance(value, dict):
        x, y = value.get("x"), value.get("y")
        if _is_num(x) and _is_num(y):
            return float(x), float(y)
        return None
    if isinstance(value, (list, tuple)) and len(value) == 2 and _is_num(value[0]) and _is_num(value[1]):
        return float(value[0]), float(value[1])
    return None


def _parts_index(tree: dict) -> dict[str, dict]:
    if not isinstance(tree, dict) or not isinstance(tree.get("parts"), list):
        raise ValueError("tree must be a dict with a 'parts' list")
    out: dict[str, dict] = {}
    for row in tree["parts"]:
        if not isinstance(row, dict) or not isinstance(row.get("name"), str):
            continue
        name = row["name"]
        if name in out:
            raise ValueError(f"part name {name!r} is used more than once in the tree")
        out[name] = row
    return out


def _carrier(row: dict) -> str | None:
    mw = row.get("moves_with")
    to = mw.get("to") if isinstance(mw, dict) else mw if isinstance(mw, str) else None
    return to or row.get("parent")


def _chain(parts: dict[str, dict], name: str) -> list[dict]:
    """Return [row_name, parent, ..., root], refusing missing parts and cycles."""
    if name not in parts:
        raise ValueError(f"unknown part {name!r}")
    out: list[dict] = []
    seen: set[str] = set()
    cur: str | None = name
    while cur is not None:
        if cur in seen:
            raise ValueError(f"parent chain has a cycle involving {cur!r}")
        if cur not in parts:
            raise ValueError(f"part {out[-1]['name']!r} has unknown parent {cur!r}")
        seen.add(cur)
        row = parts[cur]
        out.append(row)
        cur = _carrier(row)
    return out


def motion_chain(tree, name, parts=None, groups=None):
    """Part-first effective motion, replacing each shared group's run once.

    A carrier in the group keeps its own turn: the arm bends at the elbow first, then the whole arm turns."""
    parts = _parts_index(tree) if parts is None else parts
    groups = bend_members(tree) if groups is None else groups
    rows = []
    seen = set()
    for row in _chain(parts, name):
        group = groups.get(row["name"])
        if group is None:
            rows.append(row)
            continue
        driver = group["driver"]
        if driver not in seen:
            source = parts[driver]
            rows.append({**source, "motion": {**source["motion"], "kind": "bend", "line": group["zone"]}})
            seen.add(driver)
        if row["name"] != driver and row.get("motion"):
            rows.append(row)
    return rows


def bend_members(tree):
    return {name: group for group in tree.get("bend_groups") or () for name in group["members"]}


LIMB_STEP = 1.6         # a carrier this much wider than what it carries is a body with a part sticking out, not one limb


def widening(group, masks):
    """How much wider the group's fixed side is than its moving side, a limb's width from the joint.

    `masks` gives each member's own pixels. An upper arm is about as wide as its forearm. A head is far
    wider than the ear on it, a trunk than the arm, and such a carrier keeps its form when they move.
    None where one side cannot be measured."""
    import numpy as np

    driver = np.asarray(masks[group["driver"]], dtype=bool)
    rest = [np.asarray(masks[n], dtype=bool) for n in group["members"] if n != group["driver"]]
    if not rest:
        return None
    line, pivot = np.asarray(group["zone"], dtype=float), np.asarray(group["pivot"], dtype=float)
    along = (line[1] - line[0]) / np.linalg.norm(line[1] - line[0])
    across = np.array([-along[1], along[0]])

    def width(mask, at):
        """The unbroken run of `mask` through the limb's middle line, `at` px along it."""
        t = np.arange(-max(mask.shape), max(mask.shape) + 1)
        x, y = np.rint(pivot + at * along + t[:, None] * across).astype(int).T
        inside = (x >= 0) & (y >= 0) & (x < mask.shape[1]) & (y < mask.shape[0])
        on = np.zeros(len(t), bool)
        on[inside] = mask[y[inside], x[inside]]
        hits = np.flatnonzero(on)
        if not len(hits):
            return 0
        mid = hits[np.argmin(np.abs(t[hits]))]
        gaps = np.flatnonzero(~on)
        return int(gaps[gaps > mid].min(initial=len(t)) - gaps[gaps < mid].max(initial=-1) - 1)

    def typical(mask, sign, unit):
        found = [width(mask, sign * f * unit) for f in (.6, .8, 1., 1.2, 1.4)]
        found = [w for w in found if w]
        return float(np.median(found)) if found else 0.

    unit = typical(driver, 1, np.linalg.norm(line[1] - line[0]) / 2)
    moving = typical(driver, 1, unit / 2)
    fixed = typical(np.logical_or.reduce(rest), -1, unit / 2)
    return fixed / moving if fixed and moving else None


def material_batches(layers, groups):
    """Adjacent opaque-normal members can be sampled as a single material texture."""
    batches = []
    complete = {layer.name for layer in layers if layer.blend == "normal" and layer.opacity == 1}
    for layer in layers:
        group = groups.get(layer.name)
        if (batches and group is not None and complete.issuperset(group["members"])
                and groups.get(batches[-1][-1].name) is group):
            batches[-1].append(layer)
        else:
            batches.append([layer])
    return batches


def bend_grid(group, box):
    """Canvas XY, common grid dimensions and triangle indices for a bend."""
    import numpy as np

    line = np.asarray(group["zone"], dtype=float)
    width = float(np.linalg.norm(line[1] - line[0]))
    along = (line[1] - line[0]) / width
    across = np.array([-along[1], along[0]])
    pivot = np.asarray(group["pivot"], dtype=float)
    left, top, right, bottom = box
    corners = np.array([[left, top], [right, top], [right, bottom], [left, bottom]]) - pivot
    long, short = corners @ along, corners @ across
    start, end = (line - pivot) @ along
    steps = np.linspace(start, end, 17)
    s = np.unique(np.r_[long.min() - 2, steps, long.max() + 2])
    if group.get("beyond"):                 # a limb that comes back beside the bend: what turns whole there begins anywhere
        s = np.linspace(s[0], s[-1], min(65, math.ceil(np.ptp(s) / max(3, width / 12)) + 1))
    count = min(65, max(5, math.ceil((np.ptp(short) + 4) / max(3, width / 12)) + 1))
    t = np.linspace(short.min() - 2, short.max() + 2, count)
    vertices = pivot + s[:, None, None] * along + t[None, :, None] * across
    cells = np.arange(len(s) - 1)[:, None] * count + np.arange(count - 1)[None, :]
    elements = np.stack([cells, cells + 1, cells + count + 1,
                         cells, cells + count + 1, cells + count], axis=-1)
    return vertices.reshape(-1, 2), (count, len(s)), elements.ravel()


def bend_boxes(groups, parts):
    """Union of the visible texture rectangles for each material group."""
    extents = {}
    for name, group in groups.items():
        part = parts.get(name)
        if part is None:
            continue
        x, y, w, h = (part[k] for k in ("x", "y", "width", "height"))
        driver = group["driver"]
        if driver not in extents:
            extents[driver] = (x, y, x + w, y + h)
        else:
            a, b, c, d = extents[driver]
            extents[driver] = (min(x, a), min(y, b), max(x + w, c), max(y + h, d))
    return extents


def inverse_mesh(rest, posed, triangles, box):
    """Rasterise a common triangle map into source XY for premultiplied filtering."""
    import numpy as np

    x0, y0, x1, y1 = box
    map_x = np.full((y1 - y0, x1 - x0), -1e3, np.float32)
    map_y = map_x.copy()
    for tri in np.asarray(triangles).reshape(-1, 3):
        p, q = posed[tri], rest[tri]
        u, v = p[1] - p[0], p[2] - p[0]
        a, b = q[1] - q[0], q[2] - q[0]
        det = u[0] * v[1] - u[1] * v[0]
        winding = a[0] * b[1] - a[1] * b[0]
        if abs(det) < 1e-5 or det * winding <= 0:
            continue
        left, top = np.maximum((x0, y0), np.floor(p.min(axis=0)).astype(int))
        right, bottom = np.minimum((x1, y1), np.floor(p.max(axis=0)).astype(int) + 1)
        if left >= right or top >= bottom:
            continue
        dy, dx = np.ogrid[top:bottom, left:right]
        dx, dy = dx - p[0, 0], dy - p[0, 1]
        ufrac = (dx * v[1] - dy * v[0]) / det
        vfrac = (dy * u[0] - dx * u[1]) / det
        inside = (ufrac >= -1e-6) & (vfrac >= -1e-6) & (ufrac + vfrac <= 1 + 1e-6)
        area = np.s_[top-y0:bottom-y0, left-x0:right-x0]
        map_x[area][inside] = (q[0, 0] + ufrac * a[0] + vfrac * b[0])[inside]
        map_y[area][inside] = (q[0, 1] + ufrac * a[1] + vfrac * b[1])[inside]
    return map_x, map_y


def warp_bend(rgba, tree, name, values, group, bounds, box):
    """Sample a shared mesh into premultiplied float RGBA."""
    import cv2
    import numpy as np

    rest, _, triangles = bend_grid(group, bounds)
    posed = points(tree, name, values, rest)
    mapping = inverse_mesh(rest - .5, posed - .5, triangles, box)
    premult = rgba.astype(np.float32) / 255
    premult[..., :3] *= premult[..., 3:4]
    pixels = cv2.remap(premult, *mapping, cv2.INTER_CUBIC)
    np.clip(pixels[..., 3], 0, 1, out=pixels[..., 3])
    np.clip(pixels[..., :3], 0, pixels[..., 3:4], out=pixels[..., :3])
    return pixels


def _normalise_values(values, name: str) -> dict[str, float]:
    if values is None:
        return {}
    if _is_num(values):
        return {name: float(values)}
    if not isinstance(values, dict):
        raise ValueError("values must be a dict of {part_name: number}")
    out = {}
    for k, v in values.items():
        if not _is_num(v):
            raise ValueError(f"motion value for {k!r} must be a finite number, got {v!r}")
        out[str(k)] = float(v)
    return out


def _known(parts: dict[str, dict], vals: dict[str, float]):
    unknown = sorted(set(vals) - set(parts))
    if unknown:
        raise ValueError(f"motion value for unknown part(s) {', '.join(unknown)}")


def _value_for(row: dict, vals: dict[str, float]) -> float:
    name = row["name"]
    motion = row.get("motion")
    if name not in vals:
        return 0.0
    val = vals[name]
    if motion is None:
        if abs(val) <= 1e-12:
            return 0.0
        raise ValueError(f"part {name!r} has no motion and cannot take value {val}")
    rng = motion.get("range")
    if not (isinstance(rng, (list, tuple)) and len(rng) == 2 and _is_num(rng[0]) and _is_num(rng[1])):
        raise ValueError(f"part {name!r} has invalid motion range {rng!r}")
    lo, hi = float(rng[0]), float(rng[1])
    if lo > hi:
        raise ValueError(f"part {name!r} motion range [{lo}, {hi}] has min greater than max")
    if val < lo - 1e-9 or val > hi + 1e-9:
        raise ValueError(f"motion value {val} for {name!r} is outside its range [{lo}, {hi}]")
    return val


def _camera_matrix(tree: dict, pts=None):
    """Return 3x3 pinhole intrinsics K (x right, y down, z forward into the scene)."""
    import numpy as np

    cam = tree.get("camera") if isinstance(tree.get("camera"), dict) else {}
    w, h = tree.get("width"), tree.get("height")
    if _is_num(cam.get("focal_px")) and float(cam["focal_px"]) > 0:
        f = float(cam["focal_px"])
    elif _is_num(w) and _is_num(h) and float(w) > 0 and float(h) > 0:
        f = float(max(w, h))
    else:
        f = 500.0
    pic = tree.get("picture")
    if isinstance(pic, (list, tuple)) and len(pic) == 4 and all(_is_num(v) for v in pic):
        cx, cy = (float(pic[0]) + float(pic[2])) / 2.0, (float(pic[1]) + float(pic[3])) / 2.0
    elif _is_num(w) and _is_num(h) and float(w) > 0 and float(h) > 0:
        cx, cy = float(w) / 2.0, float(h) / 2.0
    elif pts is not None:
        arr = np.asarray(pts, dtype=np.float64)
        cx, cy = float(arr[:, 0].mean()), float(arr[:, 1].mean())
    else:
        cx, cy = 0.0, 0.0
    return np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]], dtype=np.float64)


def _homography(src, dst):
    """Exact 3x3 homography H mapping 4 planar points `src` -> `dst`."""
    import numpy as np

    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    A = np.zeros((8, 8), dtype=np.float64)
    b = np.zeros(8, dtype=np.float64)
    for i in range(4):
        x, y = src[i]
        u, v = dst[i]
        A[2 * i] = [x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y]
        b[2 * i] = u
        A[2 * i + 1] = [0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y]
        b[2 * i + 1] = v
    try:
        h = np.linalg.solve(A, b)
    except np.linalg.LinAlgError as exc:
        raise ValueError("plane corners are degenerate and cannot define a homography") from exc
    H = np.array([[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1.0]], dtype=np.float64)
    if abs(np.linalg.det(H)) <= 1e-12:
        raise ValueError("plane corners are degenerate and cannot define a homography")
    return H


def _plane_geometry(motion: dict):
    """Parse `plane` (4 picture points) and `size` ([side_1_2, side_2_3]) into (pts, L0, L1, H_plane_to_img, orient)."""
    import numpy as np

    plane = motion.get("plane")
    if isinstance(plane, dict):
        raw_pts = plane.get("points")
        size = plane.get("size") if plane.get("size") is not None else motion.get("size")
    elif isinstance(plane, (list, tuple)):
        raw_pts = plane
        size = motion.get("size")
    else:
        raise ValueError("motion plane must be 4 picture points [[x, y], ...]")
    if not isinstance(raw_pts, (list, tuple)) or len(raw_pts) != 4:
        raise ValueError("motion plane must have 4 points")
    pts = [_xy(p) for p in raw_pts]
    if any(p is None for p in pts):
        raise ValueError("motion plane points must be 4 finite [x, y] pairs")
    if not (isinstance(size, (list, tuple)) and len(size) == 2 and all(_is_num(v) and float(v) > 0 for v in size)):
        raise ValueError("motion plane needs 'size' as two positive numbers [side_1_2, side_2_3]")
    L0, L1 = float(size[0]), float(size[1])
    # Check strict convexity and image-space winding sign.
    crosses = []
    for i in range(4):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % 4]
        x2, y2 = pts[(i + 2) % 4]
        c = (x1 - x0) * (y2 - y1) - (y1 - y0) * (x2 - x1)
        if abs(c) <= 1e-6:
            raise ValueError("motion plane corners must form a strictly convex quadrilateral")
        crosses.append(c)
    if not (all(c > 0 for c in crosses) or all(c < 0 for c in crosses)):
        raise ValueError("motion plane corners must form a strictly convex quadrilateral")
    orient = 1.0 if crosses[0] > 0 else -1.0
    local = np.array([[0.0, 0.0], [L0, 0.0], [L0, L1], [0.0, L1]], dtype=np.float64)
    H = _homography(local, np.array(pts, dtype=np.float64))
    return np.array(pts, dtype=np.float64), L0, L1, H, orient


def _rot2d(angle_rad: float, px: float, py: float):
    """3x3 clockwise rotation in y-down image coordinates around (px, py)."""
    import numpy as np

    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([
        [c, -s, px - c * px + s * py],
        [s, c, py - s * px - c * py],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)


def _hinge_frame(tree: dict, row: dict):
    """Recover the 3D hinge frame `(K, r1, r2, n_viewer, t0, L0, L1, H0, center_uv)` in camera coordinates."""
    import numpy as np

    pts, L0, L1, H, _ = _plane_geometry(row["motion"])
    K = _camera_matrix(tree, pts)
    B = np.linalg.inv(K) @ H
    b1, b2, b3 = B[:, 0], B[:, 1], B[:, 2]
    c_raw = 0.5 * L0 * b1 + 0.5 * L1 * b2 + b3
    if c_raw[2] < 0.0:
        B = -B
        b1, b2, b3 = B[:, 0], B[:, 1], B[:, 2]
        c_raw = -c_raw
    c_norm = float(np.linalg.norm(c_raw))
    if c_norm <= 1e-9 or c_raw[2] <= 1e-6 * c_norm:
        raise ValueError("hinge plane does not lie in front of the camera")
    raw_corners = (b3, b3 + L0 * b1, b3 + L0 * b1 + L1 * b2, b3 + L1 * b2)
    if any(p[2] <= 1e-6 * c_norm for p in raw_corners):
        raise ValueError("hinge plane has a corner behind the camera at rest")

    lam = float(np.linalg.norm(b1))
    if lam <= 1e-12:
        raise ValueError("hinge plane first side has zero length")
    r1 = b1 / lam
    t0 = b3 / lam
    b2_perp = b2 - float(np.dot(b2, r1)) * r1
    n2 = float(np.linalg.norm(b2_perp))
    if n2 <= 1e-9 * lam:
        raise ValueError("hinge plane sides are collinear in 3D")
    r2 = b2_perp / n2

    n0 = np.cross(r1, r2)
    n0_len = float(np.linalg.norm(n0))
    if n0_len <= 1e-9:
        raise ValueError("hinge plane has no valid normal")
    n0 = n0 / n0_len

    C0 = t0 + 0.5 * L0 * r1 + 0.5 * L1 * r2
    C0_norm = float(np.linalg.norm(C0))
    dot0 = float(np.dot(n0, C0))
    if abs(dot0) <= 1e-5 * C0_norm:
        raise ValueError("hinge plane is edge-on to the camera at rest")
    n_viewer = -n0 if dot0 > 0.0 else n0

    H0 = K @ np.column_stack([r1, r2, t0])
    if abs(np.linalg.det(H0)) <= 1e-12:
        raise ValueError("hinge plane is singular at rest")
    hc = H0 @ np.array([0.5 * L0, 0.5 * L1, 1.0], dtype=np.float64)
    center_uv = hc[:2] / hc[2]
    return K, r1, r2, n_viewer, t0, L0, L1, H0, center_uv


def _hinge_state(frame, value_deg: float, name: str):
    """Return `(M_3x3, facing_str, min_corner_z_ratio)` for a hinge at `value_deg`."""
    import numpy as np

    K, r1, r2, n_viewer, t0, L0, L1, H0, center_uv = frame
    C0_norm = float(np.linalg.norm(t0 + 0.5 * L0 * r1 + 0.5 * L1 * r2))
    theta = math.radians(value_deg)
    ct, st = math.cos(theta), math.sin(theta)
    r2_t = ct * r2 + st * n_viewer
    n_t = ct * n_viewer - st * r2

    corners = (t0, t0 + L0 * r1, t0 + L0 * r1 + L1 * r2_t, t0 + L1 * r2_t)
    min_z_ratio = min(float(p[2]) for p in corners) / max(C0_norm, 1e-9)
    if min_z_ratio <= 1e-4:
        raise ValueError(f"hinge {name!r} swings behind the camera at {value_deg} degrees")

    C_t = t0 + 0.5 * L0 * r1 + 0.5 * L1 * r2_t
    facing_dot = float(np.dot(n_t, C_t)) / max(float(np.linalg.norm(C_t)), 1e-9)
    if facing_dot < -1e-4:
        side = "front"
    elif facing_dot > 1e-4:
        side = "back"
    else:
        side = "edge"

    H_t = K @ np.column_stack([r1, r2_t, t0])
    M = H_t @ np.linalg.inv(H0)
    wc = float((M @ np.array([center_uv[0], center_uv[1], 1.0], dtype=np.float64))[2])
    if wc <= 1e-9:
        raise ValueError(f"hinge {name!r} projects behind the camera at {value_deg} degrees")
    M = M / wc
    return M, side, min_z_ratio


def check_hinge(tree: dict, row: dict, tag: str, *, faces: bool = True) -> list[str]:
    """Validate a hinge row's 3D geometry across its declared range; returns plain-sentence problems."""
    motion = row.get("motion") or {}
    rng = motion.get("range")
    lo, hi = float(rng[0]), float(rng[1])
    try:
        frame = _hinge_frame(tree, row)
    except ValueError as exc:
        return [f"{tag}: {exc}"]
    steps = max(4, int(math.ceil((hi - lo) / 2.0)))
    samples = sorted({lo, hi, 0.0, *(lo + (hi - lo) * i / steps for i in range(steps + 1))})
    seen_back = False
    for ang in samples:
        try:
            _, side, _ = _hinge_state(frame, ang, row["name"])
        except ValueError:
            return [f"{tag}: hinge range [{lo}, {hi}] swings behind the camera (near {ang:.1f} degrees)"]
        if side == "back":
            seen_back = True
    drawn = row.get("faces")
    if faces and seen_back and not (isinstance(drawn, dict) and drawn.get("back")):
        return [f"{tag}: hinge range [{lo}, {hi}] turns past edge-on (seen from behind) without a back face in faces"]
    return []


def _slide_dir(row: dict):
    motion = row["motion"]
    to = _xy(motion.get("to"))
    if to is None:
        raise ValueError(f"part {row['name']!r}: slide motion needs a finite 'to' point")
    anchor = _xy(row.get("joint"))
    if anchor is None and isinstance(row.get("box"), (list, tuple)) and len(row["box"]) == 4 and all(_is_num(v) for v in row["box"]):
        bx = row["box"]
        anchor = ((float(bx[0]) + float(bx[2])) / 2.0, (float(bx[1]) + float(bx[3])) / 2.0)
    dx, dy = (to[0] - anchor[0], to[1] - anchor[1]) if anchor is not None else to
    dist = math.hypot(dx, dy)
    if dist <= 1e-9:
        raise ValueError(f"part {row['name']!r}: slide motion has zero direction")
    return dx / dist, dy / dist


def _parse_line(row: dict):
    import numpy as np

    raw = row["motion"].get("line")
    if not isinstance(raw, (list, tuple)) or len(raw) < 2:
        raise ValueError(f"part {row['name']!r}: motion needs a 'line' of at least 2 points")
    pts = [_xy(p) for p in raw]
    if any(p is None for p in pts):
        raise ValueError(f"part {row['name']!r}: motion line must hold finite [x, y] points")
    arr = np.array(pts, dtype=np.float64)
    diffs = np.diff(arr, axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    total = float(seg_lens.sum())
    if total <= 1e-9:
        raise ValueError(f"part {row['name']!r}: motion line has zero length")
    return arr, diffs, seg_lens, total


def _local_matrix(tree: dict, row: dict, value: float):
    """3x3 local projective transform for one part row at `value`."""
    import numpy as np

    motion = row.get("motion")
    if motion is None or abs(value) <= 1e-12:
        return np.eye(3, dtype=np.float64)
    kind = motion.get("kind")
    if kind in ("turn", "swing"):
        plane = motion.get("plane")
        theta = math.radians(value)
        if plane is None:
            joint = _xy(row.get("joint"))
            if joint is None:
                raise ValueError(f"part {row['name']!r}: {kind} motion without a plane needs a joint")
            return _rot2d(theta, joint[0], joint[1])
        _, L0, L1, H, orient = _plane_geometry(motion)
        H_inv = np.linalg.inv(H)
        joint = _xy(row.get("joint"))
        if joint is not None:
            loc = H_inv @ np.array([joint[0], joint[1], 1.0], dtype=np.float64)
            if abs(loc[2]) <= 1e-9:
                raise ValueError(f"part {row['name']!r}: joint projects to infinity on motion plane")
            sc, tc = float(loc[0] / loc[2]), float(loc[1] / loc[2])
            pivot_uv = np.array([joint[0], joint[1], 1.0], dtype=np.float64)
        else:
            sc, tc = 0.5 * L0, 0.5 * L1
            hc = H @ np.array([sc, tc, 1.0], dtype=np.float64)
            pivot_uv = hc / hc[2]
        R_loc = _rot2d(orient * theta, sc, tc)
        M = H @ R_loc @ H_inv
        wp = float((M @ pivot_uv)[2])
        if wp <= 1e-9:
            raise ValueError(f"part {row['name']!r}: plane rotation sends pivot behind the camera")
        return M / wp
    if kind == "hinge":
        frame = _hinge_frame(tree, row)
        M, _, _ = _hinge_state(frame, value, row["name"])
        return M
    if kind == "scale_from":
        line, _, _, _ = _parse_line(row)
        direction = line[-1] - line[0]
        length = float(np.linalg.norm(direction))
        if length <= 1e-9:
            raise ValueError("scale_from needs two distinct points")
        normal = np.array([-direction[1], direction[0]]) / length
        scale = value * np.outer(normal, normal)
        M = np.eye(3, dtype=np.float64)
        M[:2, :2] += scale
        M[:2, 2] = -scale @ line[0]
        return M
    if kind == "slide":
        ux, uy = _slide_dir(row)
        return np.array([[1.0, 0.0, value * ux], [0.0, 1.0, value * uy], [0.0, 0.0, 1.0]], dtype=np.float64)
    if kind == "flow":
        arr, diffs, seg_lens, _ = _parse_line(row)
        vec = arr[-1] - arr[0]
        dist = float(np.hypot(vec[0], vec[1]))
        if dist <= 1e-9:
            first = int(np.flatnonzero(seg_lens > 1e-9)[0])
            vec, dist = diffs[first], float(seg_lens[first])
        return np.array([[1.0, 0.0, value * vec[0] / dist], [0.0, 1.0, value * vec[1] / dist], [0.0, 0.0, 1.0]], dtype=np.float64)
    if kind == "bend":
        # Rigid chord approximation for matrix callers; `points()` applies the exact curve.
        arr, _, _, _ = _parse_line(row)
        return _rot2d(math.radians(value) * 0.5, float(arr[0, 0]), float(arr[0, 1]))
    raise ValueError(f"part {row['name']!r}: unknown motion kind {kind!r}")


def alone(tree: dict, names) -> dict:
    """`tree` with only the rows `names`, whose outer carriers are gone: the own motion of a few rows."""
    keep = set(names)
    rows = [{**r, "parent": r.get("parent") if r.get("parent") in keep else None,
             "moves_with": r.get("moves_with") if _carrier(r) in keep else None}
            for r in tree["parts"] if isinstance(r, dict) and r.get("name") in keep]
    result = {**tree, "parts": rows}
    if "bend_groups" in tree:
        result["bend_groups"] = [{**g, "members": [m for m in g["members"] if m in keep]}
                                 for g in tree.get("bend_groups") or () if g["driver"] in keep]
    return result


def _front_range(tree: dict, row: dict) -> tuple[float, float]:
    """The part of a hinge's range in which its front shows, 3 degrees short of edge-on."""
    lo, hi = (float(v) for v in row["motion"]["range"])
    own, name, ends = alone(tree, [row["name"]]), row["name"], []
    for limit in (lo, hi):
        end = 0.0
        for k in range(1, int(math.ceil(abs(limit))) + 1):
            angle = math.copysign(min(abs(limit), float(k)), limit)
            if facing(own, name, {name: angle}) != "front":
                end = math.copysign(max(0.0, abs(end) - 3.0), limit)
                break
            end = angle
        ends.append(end)
    return ends[0], ends[1]


def _carries_other_plane(parts: dict[str, dict], name: str) -> bool:
    motion = parts[name].get("motion") or {}
    if motion.get("kind") not in ("turn", "swing") or motion.get("plane") is None:
        return False
    return any(other != name and (row.get("motion") or {}).get("plane") not in (None, motion["plane"])
               and any(r["name"] == name for r in _chain(parts, other)) for other, row in parts.items())


def _pace(kind: str, lo: float, hi: float) -> float:
    """Seconds of one loop when somebody wants to see a motion and nobody said how fast."""
    return 2.0 if kind == "swing" and hi - lo <= 30.0 else 6.0


def running(tree: dict, layers, play: dict | None = None, *, faces=()) -> tuple[dict, list[dict]]:
    """Which rows move by themselves, and how fast: `({row: {"kind", "range", "seconds"}}, still)`.

    `layers` are the names of the shown layers, `faces` those of the drawn hidden faces. A row runs when its `motion`
    gives `seconds`, the time of one loop (below 0: the other way round), or when `play` names it: a number of
    seconds, true for the tree's or a usual pace, 0 or false for standing still. `play["*"]` speaks for all rows
    not named. `still` tells in words why a movable row rests or moves less than its range.
    """
    parts = _parts_index(tree)
    play = dict(play or {})
    rest = play.pop("*", None)
    effective = {r["name"]: r for n in layers if n in parts
                 for r in motion_chain(tree, n, parts) if r.get("motion")}
    movable = list(effective)
    unknown = sorted(set(play) - set(movable))
    if unknown:
        raise ValueError(f"play names {', '.join(unknown)}, but only these can move: {', '.join(movable) or 'none'}")
    for name, value in [*play.items(), ("*", rest)]:
        if value is not None and not isinstance(value, bool) and not _is_num(value):
            raise ValueError(f"play {name!r} must be a number of seconds, true or false")
    runs, still = {}, []
    layer_set = set(layers)
    paused = {n for n, v in play.items() if v is False or (not isinstance(v, bool) and v == 0)}
    children_of: dict[str, set[str]] = {}
    for n in layer_set:
        if n in parts:
            for r in motion_chain(tree, n, parts):
                if r["name"] != n:
                    children_of.setdefault(r["name"], set()).add(n)
    # What is tied to another part runs after it, so that its loop is that part's.
    for name in sorted(movable, key=lambda n: _ties(effective, n)):
        motion = effective[name]["motion"]
        kind, (lo, hi) = motion.get("kind"), (float(v) for v in motion["range"])
        if motion.get("tied"):
            if name in paused or (name not in layer_set and (desc := children_of.get(name)) and desc <= paused):
                still.append({"name": name, "why": "asked to stand still"})
                continue
            to = motion["tied"]["to"]
            if to in runs:
                runs[name] = {"kind": kind, "range": (lo, hi), "seconds": runs[to]["seconds"],
                              "tied": {"run": runs[to], "values": motion["tied"]["values"]}}
                if motion.get("start"):
                    runs[name]["start"] = float(motion["start"])
            else:
                still.append({"name": name, "why": f"goes with {to}, which stands still"})
            continue
        asked = play.get(name, rest)
        seconds = motion.get("seconds")
        if asked is True:
            seconds = seconds or _pace(kind, lo, hi)
        elif asked is not None:
            seconds = asked
        if not seconds:
            still.append({"name": name, "why": "nobody asked for it" if asked is None else "asked to stand still"})
        elif kind == "flow":
            if lo > 0.0 or hi < 0.0:
                speed = 0.5 * (lo + hi)
            else:
                speed = hi if abs(hi) >= abs(lo) else lo
            if abs(speed) <= 1e-6:
                still.append({"name": name, "why": "flow range has zero speed"})
            else:
                if float(seconds) < 0.0:
                    speed = -speed
                runs[name] = {"kind": "flow", "range": (lo, hi), "seconds": float(seconds), "speed": float(speed)}
        elif _carries_other_plane(parts, name):
            still.append({"name": name, "why": "it carries parts that face another way, which a single view cannot show"})
        else:
            if kind == "hinge" and (parts[name].get("faces") or {}).get("back") not in faces:
                short = _front_range(tree, parts[name])
                if short != (lo, hi):
                    still.append({"name": name, "why": f"moves only from {short[0]:g} to {short[1]:g} degrees, as it has no back"})
                lo, hi = short
            if hi - lo > 1e-6:
                runs[name] = {"kind": kind, "range": (lo, hi), "seconds": float(seconds)}
                if motion.get("start"):
                    runs[name]["start"] = float(motion["start"])
    return runs, still


def _ties(rows: dict[str, dict], name: str) -> int:
    """How many parts stand between this one and the one that drives it."""
    steps = 0
    while (tied := ((rows.get(name) or {}).get("motion") or {}).get("tied")) and steps <= len(rows):
        name, steps = tied["to"], steps + 1
    return steps


def _between(pairs, value: float) -> float:
    import numpy as np

    at = sorted((float(a), float(b)) for a, b in pairs)
    return float(np.interp(value, [a for a, _ in at], [b for _, b in at]))


def tied_values(tree: dict, values: dict | None) -> dict:
    """`values` with those of every part whose motion is `tied` to one of them. A value the caller gave stays."""
    out, rows = dict(values or {}), _parts_index(tree)
    for name in sorted(rows, key=lambda n: _ties(rows, n)):
        tied = (rows[name].get("motion") or {}).get("tied")
        if tied and name not in out and tied["to"] in out:
            out[name] = _between(tied["values"], out[tied["to"]])
    return out


def loop_value(run: dict, phase: float) -> float:
    """The value of a `running` row at `phase` of its loop. It starts at rest, or at the share `start` of its loop, which for a tied row counts back from
    its driver so that it trails. A full turn goes round steadily."""
    if run.get("start"):
        phase += -run["start"] if run.get("tied") else run["start"]
    if run.get("tied"):
        return _between(run["tied"]["values"], loop_value(run["tied"]["run"], phase))
    if run["kind"] == "flow":
        return float(run.get("speed", run["range"][1]))
    lo, hi = run["range"]
    if run["kind"] == "turn" and hi - lo >= 359.5:
        turn = (phase * 360.0) % 360.0
        return max(lo, min(hi, turn if turn <= hi else turn - 360.0))
    mid, amp = 0.5 * (lo + hi), 0.5 * (hi - lo)
    start = math.asin(max(-1.0, min(1.0, -mid / amp)))
    return max(lo, min(hi, mid + amp * math.sin(2.0 * math.pi * phase + start)))


def matrix(tree: dict, name: str, values=None):
    """3x3 float64 projective matrix for `name` at `values`, including every ancestor's motion."""
    import numpy as np

    parts = _parts_index(tree)
    chain = _chain(parts, name)
    vals = _normalise_values(values, name)
    _known(parts, vals)
    M = np.eye(3, dtype=np.float64)
    for row in reversed(chain):
        val = _value_for(row, vals)
        M = M @ _local_matrix(tree, row, val)
    return M


def facing(tree: dict, name: str, values=None) -> str:
    """Return `'front'`, `'edge'` or `'back'` for `name` at `values`."""
    parts = _parts_index(tree)
    chain = _chain(parts, name)
    vals = _normalise_values(values, name)
    _known(parts, vals)
    for row in chain:
        val = _value_for(row, vals)
        motion = row.get("motion")
        if motion and motion.get("kind") == "hinge":
            frame = _hinge_frame(tree, row)
            _, side, _ = _hinge_state(frame, val, row["name"])
            if side != "front":
                return side
    return "front"


def _apply_matrix_pts(M, xy):
    import numpy as np

    pts = np.asarray(xy, dtype=np.float64)
    shape = pts.shape
    flat = pts.reshape(-1, 2)
    hom = np.column_stack([flat, np.ones(len(flat), dtype=np.float64)])
    out = hom @ M.T
    if np.any(out[:, 2] <= 1e-9):
        raise ValueError("motion maps point behind the camera")
    return (out[:, :2] / out[:, 2:3]).reshape(shape)


def line_distance(points, line):
    """The distance of each of `points` ((n, 2) x, y) to the drawn `line`."""
    import numpy as np

    points, line = np.asarray(points, float), np.asarray(line, float)
    out = np.full(len(points), np.inf)
    for a, b in zip(line[:-1], line[1:]):
        along = np.clip((points - a) @ (b - a) / max(float((b - a) @ (b - a)), 1e-9), 0, 1)
        out = np.minimum(out, np.hypot(*(points - a - along[:, None]*(b - a)).T))
    return out


def _along_bend(row, flat):
    """(arc length, segment, share of the segment, point) on the rest line of the bend `row` for each of `flat` ((n, 2) x, y)."""
    import numpy as np

    line, diffs, seg_lens, total = _parse_line(row)
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    # Project each point onto the nearest segment of the rest polyline.
    n_pts = len(flat)
    best_d2 = np.full(n_pts, np.inf, dtype=np.float64)
    best_s = np.zeros(n_pts, dtype=np.float64)
    best_k = np.zeros(n_pts, dtype=np.int64)
    best_u = np.zeros(n_pts, dtype=np.float64)
    best_proj = np.zeros((n_pts, 2), dtype=np.float64)

    for k in range(len(seg_lens)):
        ds = float(seg_lens[k])
        if ds <= 1e-12:
            continue
        v = diffs[k]
        u = np.clip(((flat - line[k]) @ v) / (ds * ds), 0.0, 1.0)
        proj = line[k] + u[:, None] * v[None, :]
        d2 = np.sum((flat - proj) ** 2, axis=1)
        better = d2 < best_d2
        if np.any(better):
            best_d2[better] = d2[better]
            best_s[better] = cum[k] + u[better] * ds
            best_k[better] = k
            best_u[better] = u[better]
            best_proj[better] = proj[better]

    if beyond := row["motion"].get("beyond"):       # grows over half the line, or the cloth inside the elbow would be cut
        nearer = np.clip((np.sqrt(best_d2) - line_distance(flat, beyond) - total/4) / (total / 2), 0, 1)
        came = nearer > 0
        best_s[came] += (total - best_s[came])*nearer[came]
        k = np.clip(np.searchsorted(cum, best_s[came], side="right") - 1, 0, len(seg_lens) - 1)
        u = np.clip((best_s[came] - cum[k]) / np.maximum(seg_lens[k], 1e-12), 0, 1)
        best_k[came], best_u[came], best_proj[came] = k, u, line[k] + u[:, None]*(line[k + 1] - line[k])
    return best_s, best_k, best_u, best_proj


def bend_share(row, xy):
    """How much of the turn of the bend `row` each of `xy` ((n, 2) x, y) takes, from 0 at the start of its line to 1 past its end."""
    import numpy as np

    return _along_bend(row, np.asarray(xy, float))[0] / _parse_line(row)[3]


def _bend_points(row: dict, value: float, xy):
    """Exact arc-length-preserving spine bend along `motion['line']` by `value` degrees total. `motion['beyond']` is the middle of
    the limb past the line where it comes back beside it: what lies nearer to that turns whole."""
    import numpy as np

    pts = np.asarray(xy, dtype=np.float64)
    if abs(value) <= 1e-12:
        return pts.copy()
    shape = pts.shape
    flat = pts.reshape(-1, 2)
    line, diffs, seg_lens, total = _parse_line(row)
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    phi_total = math.radians(value)
    kappa = phi_total / total

    # Integrate bent spine vertices Q[k] with exact circular-arc step per segment.
    Q = np.zeros_like(line)
    Q[0] = line[0]
    for k in range(len(seg_lens)):
        ds = float(seg_lens[k])
        if ds <= 1e-12:
            Q[k + 1] = Q[k]
            continue
        tx, ty = float(diffs[k, 0] / ds), float(diffs[k, 1] / ds)
        pa = kappa * float(cum[k])
        pb = kappa * float(cum[k + 1])
        dp = pb - pa
        if abs(dp) <= 1e-8:
            pm = 0.5 * (pa + pb)
            cm, sm = math.cos(pm), math.sin(pm)
            dx, dy = ds * (cm * tx - sm * ty), ds * (sm * tx + cm * ty)
        else:
            # Integral of R(phi) @ t over [pa, pb] divided by kappa.
            sin_d = math.sin(pb) - math.sin(pa)
            cos_d = math.cos(pb) - math.cos(pa)
            scale = ds / dp
            dx = scale * (sin_d * tx + cos_d * ty)
            dy = scale * (-cos_d * tx + sin_d * ty)
        Q[k + 1] = Q[k] + np.array([dx, dy], dtype=np.float64)

    n_pts = len(flat)
    best_s, best_k, best_u, best_proj = _along_bend(row, flat)

    # Exact bent spine position Q(s) at each point's arc length.
    qs = np.empty((n_pts, 2), dtype=np.float64)
    for k in range(len(seg_lens)):
        sel = best_k == k
        if not np.any(sel):
            continue
        ds = float(seg_lens[k])
        tx, ty = float(diffs[k, 0] / ds), float(diffs[k, 1] / ds)
        pa = kappa * float(cum[k])
        pb = kappa * best_s[sel]
        dp = pb - pa
        sub_ds = best_u[sel] * ds
        small = np.abs(dp) <= 1e-8
        dx = np.empty(int(sel.sum()), dtype=np.float64)
        dy = np.empty(int(sel.sum()), dtype=np.float64)
        if np.any(small):
            pm = 0.5 * (pa + pb[small])
            cm, sm = np.cos(pm), np.sin(pm)
            dx[small] = sub_ds[small] * (cm * tx - sm * ty)
            dy[small] = sub_ds[small] * (sm * tx + cm * ty)
        big = ~small
        if np.any(big):
            sin_d = np.sin(pb[big]) - math.sin(pa)
            cos_d = np.cos(pb[big]) - math.cos(pa)
            scale = sub_ds[big] / dp[big]
            dx[big] = scale * (sin_d * tx + cos_d * ty)
            dy[big] = scale * (-cos_d * tx + sin_d * ty)
        qs[sel, 0] = Q[k, 0] + dx
        qs[sel, 1] = Q[k, 1] + dy

    # Rotate perpendicular offset by local bend angle phi(s).
    phi = kappa * best_s
    cp, sp = np.cos(phi), np.sin(phi)
    off = flat - best_proj
    rx = cp * off[:, 0] - sp * off[:, 1]
    ry = sp * off[:, 0] + cp * off[:, 1]
    out = qs + np.column_stack([rx, ry])
    return out.reshape(shape)


def _flow_points(row: dict, value: float, xy):
    import numpy as np

    pts = np.asarray(xy, dtype=np.float64)
    if abs(value) <= 1e-12:
        return pts.copy()
    shape = pts.shape
    flat = pts.reshape(-1, 2)
    line, diffs, seg_lens, _ = _parse_line(row)
    best_d2 = np.full(len(flat), np.inf, dtype=np.float64)
    best_dir = np.zeros((len(flat), 2), dtype=np.float64)
    for k in range(len(seg_lens)):
        ds = float(seg_lens[k])
        if ds <= 1e-12:
            continue
        v = diffs[k]
        u = np.clip(((flat - line[k]) @ v) / (ds * ds), 0.0, 1.0)
        proj = line[k] + u[:, None] * v[None, :]
        d2 = np.sum((flat - proj) ** 2, axis=1)
        better = d2 < best_d2
        if np.any(better):
            best_d2[better] = d2[better]
            best_dir[better] = v / ds
    return (flat + value * best_dir).reshape(shape)


def points(tree: dict, name: str, values, xy):
    """Map rest pixel coordinates `xy` (shape `(..., 2)`) for `name` at `values`, including `bend` and parents."""
    import numpy as np

    parts = _parts_index(tree)
    chain = motion_chain(tree, name, parts)
    vals = _normalise_values(values, name)
    _known(parts, vals)
    out = np.asarray(xy, dtype=np.float64)
    if out.shape[-1] != 2:
        raise ValueError(f"xy must have last dimension 2, got shape {out.shape}")
    out = out.copy()
    for row in chain:
        val = _value_for(row, vals)
        if abs(val) <= 1e-12 or row.get("motion") is None:
            continue
        kind = row["motion"].get("kind")
        if kind == "bend":
            out = _bend_points(row, val, out)
        elif kind == "flow":
            out = _flow_points(row, val, out)
        else:
            out = _apply_matrix_pts(_local_matrix(tree, row, val), out)
    return out


def _sample_range(lo: float, hi: float, step: float) -> list[float]:
    n = max(1, int(math.ceil((hi - lo) / step)))
    n = min(n, 72)
    pts = [lo + (hi - lo) * i / n for i in range(n + 1)]
    if lo < 0.0 < hi:
        pts.append(0.0)
    return sorted({round(v, 9) for v in pts})


def _warp_mask(mask, M, w: int, h: int):
    import cv2
    import numpy as np

    if abs(float(np.linalg.det(M))) <= 1e-9:
        return np.zeros((h, w), dtype=bool)
    warped = cv2.warpPerspective(mask.astype(np.uint8), M, (w, h), flags=cv2.INTER_NEAREST,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return warped > 0


def _warp_bend_mask(mask, tree: dict, name: str, vals: dict[str, float], w: int, h: int):
    """Forward-splat a bending mask onto the canvas (with 1 px closing so sparse pixels stay solid)."""
    import numpy as np
    from scipy import ndimage

    ys, xs = np.nonzero(mask)
    if not len(xs):
        return np.zeros((h, w), dtype=bool)
    moved = points(tree, name, vals, np.column_stack([xs.astype(np.float64), ys.astype(np.float64)]))
    mx = np.rint(moved[:, 0]).astype(np.int64)
    my = np.rint(moved[:, 1]).astype(np.int64)
    ok = (mx >= 0) & (mx < w) & (my >= 0) & (my < h)
    out = np.zeros((h, w), dtype=bool)
    out[my[ok], mx[ok]] = True
    return ndimage.binary_closing(out, structure=np.ones((3, 3), bool))


def _chain_has_bend(parts: dict[str, dict], name: str) -> bool:
    return any((r.get("motion") or {}).get("kind") == "bend" for r in _chain(parts, name))


def _chain_moves_in(parts: dict[str, dict], name: str, vals: dict[str, float]) -> bool:
    return any(abs(vals.get(r["name"], 0.0)) > 1e-12 for r in _chain(parts, name))


def uncovered(layers, tree: dict, step: float = 15.0, free: float = 0.08) -> dict:
    """Compute `{layer_name: bool (H, W)}` of canvas zones that come into view over all motion ranges.

    Returns a canvas zone per visible layer (not clipped to the layer's rest silhouette); callers cut it with the
    part's continued form. Adds a 4 px safety margin around exposed regions, a full round of radius
    `joint['half'] + 4` on both sides of `turn`/`swing`/`bend` joints, and shifts each static foreground root
    (together with its static descendants as one rigid group) by `free` of the picture's width.
    """
    import cv2
    import numpy as np
    from scipy import ndimage

    if not _is_num(step) or float(step) <= 0:
        raise ValueError("step must be a positive finite number")
    if not _is_num(free) or float(free) < 0:
        raise ValueError("free must be a non-negative finite number")
    step, free = float(step), float(free)

    parts = _parts_index(tree)
    ordered = list(layers.ordered())
    h, w = int(layers.height), int(layers.width)
    visible = [la for la in ordered if la.visible and la.opacity > 0.0]

    # Validate chains for all layers in the tree up front.
    layer_chains = {}
    for la in visible:
        if la.name in parts:
            layer_chains[la.name] = motion_chain(tree, la.name, parts)
        else:
            layer_chains[la.name] = []

    # Work at a reduced working resolution on large canvases (majority vote per cell, with a wider margin in exchange).
    work_limit = 2048  # smaller loses slivers of 1 to 2 px, as between a fringe and a face
    scale = min(1.0, work_limit / float(max(w, h)))
    sw = max(1, int(round(w * scale)))
    sh = max(1, int(round(h * scale)))
    sx, sy = sw / float(w), sh / float(h)
    S = np.diag([sx, sy, 1.0])
    S_inv = np.diag([1.0 / sx, 1.0 / sy, 1.0])

    def _down(mask):
        if scale >= 1.0:
            return mask
        return cv2.resize(mask.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_AREA) > 0

    rest_masks = {la.name: _down(la.alpha >= 128) for la in visible}
    # Rest cover: union of opaque normal-blend layers above each layer.
    cover_rest = {}
    running = np.zeros((sh, sw), dtype=bool)
    for la in reversed(visible):
        cover_rest[la.name] = running.copy()
        if la.blend == "normal":
            running |= rest_masks[la.name]

    # Collect moving parts that exist in any visible layer's chain.
    moving_names = []
    seen_m = set()
    for la in visible:
        for row in layer_chains[la.name]:
            if row.get("motion") is not None and row["name"] not in seen_m:
                seen_m.add(row["name"])
                moving_names.append(row["name"])

    poses: list[dict[str, float]] = []
    for mname in moving_names:
        lo, hi = parts[mname]["motion"]["range"]
        for v in _sample_range(float(lo), float(hi), step):
            if abs(v) > 1e-12:
                poses.append({mname: v})
    for mname in moving_names:
        parent = _carrier(parts[mname])
        if parent in seen_m:
            p_lo, p_hi = parts[parent]["motion"]["range"]
            c_lo, c_hi = parts[mname]["motion"]["range"]
            for pv in {float(p_lo), float(p_hi)}:
                for cv in {float(c_lo), float(c_hi)}:
                    if abs(pv) > 1e-12 and abs(cv) > 1e-12:
                        poses.append({parent: pv, mname: cv})

    raw = {la.name: np.zeros((sh, sw), dtype=bool) for la in visible}
    has_bend = {la.name: any((r.get("motion") or {}).get("kind") == "bend" for r in layer_chains[la.name])
                for la in visible}

    for vals in poses:
        moved_masks = {}
        layer_mats = {}
        for la in visible:
            if any(r["name"] in vals for r in layer_chains[la.name]):
                if has_bend[la.name]:
                    ys, xs = np.nonzero(rest_masks[la.name])
                    if len(xs):
                        moved = points(tree, la.name, vals, np.column_stack([xs / sx, ys / sy]))
                        mx = np.rint(moved[:, 0] * sx).astype(np.int64)
                        my = np.rint(moved[:, 1] * sy).astype(np.int64)
                        ok = (mx >= 0) & (mx < sw) & (my >= 0) & (my < sh)
                        bm = np.zeros((sh, sw), dtype=bool)
                        bm[my[ok], mx[ok]] = True
                        moved_masks[la.name] = ndimage.binary_closing(bm, structure=np.ones((3, 3), bool))
                    else:
                        moved_masks[la.name] = rest_masks[la.name]
                else:
                    M_s = S @ matrix(tree, la.name, vals) @ S_inv
                    layer_mats[la.name] = M_s
                    moved_masks[la.name] = _warp_mask(rest_masks[la.name], M_s, sw, sh)
            else:
                moved_masks[la.name] = rest_masks[la.name]

        cover_v = np.zeros((sh, sw), dtype=bool)
        for la in reversed(visible):
            cr = cover_rest[la.name]
            if cr.any():
                if la.name not in layer_mats and not (has_bend[la.name] and any(
                        r["name"] in vals for r in layer_chains[la.name])):
                    raw[la.name] |= cr & ~cover_v
                elif has_bend[la.name]:
                    ys, xs = np.nonzero(cr)
                    dst = points(tree, la.name, vals, np.column_stack([xs / sx, ys / sy]))
                    mx = np.rint(dst[:, 0] * sx).astype(np.int64)
                    my = np.rint(dst[:, 1] * sy).astype(np.int64)
                    inside = (mx >= 0) & (mx < sw) & (my >= 0) & (my < sh)
                    exposed_idx = np.zeros(len(xs), dtype=bool)
                    exposed_idx[inside] = ~cover_v[my[inside], mx[inside]]
                    raw[la.name][ys[exposed_idx], xs[exposed_idx]] = True
                else:
                    M_s = layer_mats[la.name]
                    covered_rest = cv2.warpPerspective(
                        cover_v.astype(np.uint8), M_s, (sw, sh),
                        flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=1,
                    ) > 0
                    raw[la.name] |= cr & ~covered_rest
            if la.blend == "normal":
                cover_v |= moved_masks[la.name]

    # Free things: only the root of each static foreground hierarchy is free (its static descendants move with it,
    # so parts of one still figure never uncover each other).
    if free > 0.0:
        free_px = max(1.0, free * sw)
        vis_map = {la.name: la for la in visible}

        def _is_fg(name):
            row = parts.get(name)
            la = vis_map.get(name)
            trole = row.get("role") if row else None
            lrole = la.role if la else None
            if trole in ("scene", "shadow", "reflection", "effect") or lrole in ("background", "shadow", "effect"):
                return False
            return True

        static_root = {}
        for la in visible:
            if la.blend != "normal":
                continue
            chain = layer_chains[la.name]
            if any(r.get("motion") is not None for r in chain):
                continue
            if not _is_fg(la.name):
                continue
            # Highest foreground ancestor in the chain (or self if none).
            root = la.name
            for anc in chain[1:]:
                if _is_fg(anc["name"]):
                    root = anc["name"]
            static_root[la.name] = root

        # Combined silhouette & eroded rigid core per static root group.
        group_masks: dict[str, np.ndarray] = {}
        for lname, root in static_root.items():
            if root not in group_masks:
                group_masks[root] = rest_masks[lname].copy()
            else:
                group_masks[root] |= rest_masks[lname]
        group_cores = {
            root: (ndimage.distance_transform_edt(gm) > free_px) if gm.any() else gm
            for root, gm in group_masks.items()
        }

        # For each layer L, every layer above L outside L's own static group uses its group's rigid core (if free)
        # or its full mask (if non-free); layers in L's own static group move rigidly with L and stay covering L.
        for idx, la in enumerate(visible):
            cr = cover_rest[la.name]
            if not cr.any():
                continue
            my_root = static_root.get(la.name)
            above = [u for u in visible[idx + 1:] if u.blend == "normal"]
            if not any(u.name in static_root and static_root[u.name] != my_root for u in above):
                continue
            still_covered = np.zeros((sh, sw), dtype=bool)
            seen_roots = set()
            for u in above:
                uroot = static_root.get(u.name)
                if uroot is not None and uroot != my_root:
                    if uroot not in seen_roots:
                        seen_roots.add(uroot)
                        still_covered |= group_cores[uroot]
                else:
                    still_covered |= rest_masks[u.name]
            raw[la.name] |= cr & ~still_covered

    # Add 4 px safety margin (plus 2 working cells when downsampled, for the majority vote and the rounding of the warp) and upsample back to (h, w).
    margin_work = (4.0 * max(sx, sy)) + (2.0 if scale < 1.0 else 0.0)
    out = {}
    for la in visible:
        m = raw[la.name]
        if m.any():
            grown = ndimage.distance_transform_edt(~m) <= margin_work
            if scale < 1.0:
                out[la.name] = cv2.resize(grown.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
            else:
                out[la.name] = grown
        else:
            out[la.name] = np.zeros((h, w), dtype=bool)

    # At a bend/turn/swing joint, both sides end in a full round of half the limb's width (+ 4 px) about the joint.
    yy, xx = np.ogrid[:h, :w]
    for row in tree.get("parts", ()):
        if not isinstance(row, dict):
            continue
        motion = row.get("motion")
        joint = row.get("joint")
        if not (isinstance(motion, dict) and motion.get("kind") in ("turn", "swing", "bend")
                and isinstance(joint, dict) and _xy(joint) is not None and _is_num(joint.get("half")) and float(joint["half"]) > 0):
            continue
        jx, jy = float(joint["x"]), float(joint["y"])
        rad = float(joint["half"]) + 4.0
        disk = (xx - jx) ** 2 + (yy - jy) ** 2 <= rad * rad
        for target in (row["name"], _carrier(row)):
            if target in out:
                out[target] |= disk

    return out


# -- Shadow projection & shift ------------------------------------------------------------------

def _plane_frame(tree: dict, holder: dict):
    """Recover a 3D plane frame `(K, r1, r2, n_viewer, t0, L0, L1, H0, orient)` from a dict with `plane` and `size`."""
    import numpy as np

    pts, L0, L1, H, orient = _plane_geometry(holder)
    K = _camera_matrix(tree, pts)
    B = np.linalg.inv(K) @ H
    b1, b2, b3 = B[:, 0], B[:, 1], B[:, 2]
    c_raw = 0.5 * L0 * b1 + 0.5 * L1 * b2 + b3
    if c_raw[2] < 0.0:
        B = -B
        b1, b2, b3 = B[:, 0], B[:, 1], B[:, 2]
        c_raw = -c_raw
    c_norm = float(np.linalg.norm(c_raw))
    if c_norm <= 1e-9 or c_raw[2] <= 1e-6 * c_norm:
        raise ValueError("plane does not lie in front of the camera")
    lam = float(np.linalg.norm(b1))
    if lam <= 1e-12:
        raise ValueError("plane first side has zero length")
    r1 = b1 / lam
    t0 = b3 / lam
    b2_perp = b2 - float(np.dot(b2, r1)) * r1
    n2 = float(np.linalg.norm(b2_perp))
    if n2 <= 1e-9 * lam:
        raise ValueError("plane sides are collinear in 3D")
    r2 = b2_perp / n2
    n0 = np.cross(r1, r2)
    n0_len = float(np.linalg.norm(n0))
    if n0_len <= 1e-9:
        raise ValueError("plane has no valid normal")
    n0 = n0 / n0_len
    C0 = t0 + 0.5 * L0 * r1 + 0.5 * L1 * r2
    n_viewer = -n0 if float(np.dot(n0, C0)) > 0.0 else n0
    H0 = K @ np.column_stack([r1, r2, t0])
    return K, r1, r2, n_viewer, t0, L0, L1, H0, orient


def _belongs_to(parts: dict[str, dict], name: str, root: str) -> bool:
    """True when `name` is `root` or reaches `root` through `of` links (e.g. limbs `of` a figure).

    Does not follow downward `parent` links so a moving child (e.g. a door leaf on a static frame, or a hub on a
    static tower) never falsely moves the static parent's own shadow.
    """
    seen: set[str] = set()
    cur: str | None = name
    while cur and cur in parts and cur not in seen:
        if cur == root:
            return True
        seen.add(cur)
        cur = parts[cur].get("of")
    return False


def caster_drivers(tree: dict, shadow_name: str, running_names) -> list[str]:
    """Running row names that move the caster (`of`) of `shadow_name`, in tree order."""
    parts = _parts_index(tree)
    row = parts.get(shadow_name)
    if not row or row.get("role") not in ("shadow", "reflection"):
        return []
    caster = row.get("of")
    if not caster or caster not in parts:
        return []
    run_set = set(running_names)
    # Shadow carried directly by a moving parent already moves with its parent chain.
    if any(r["name"] in run_set for r in _chain(parts, shadow_name)):
        return []
    hit = set()
    # Any moving part in the caster's own carrier chain, or any moving member belonging to the caster.
    for r in _chain(parts, caster):
        if r["name"] in run_set:
            hit.add(r["name"])
    for pname, prow in parts.items():
        if prow.get("role") in ("shadow", "reflection"):
            continue
        if pname in run_set and _belongs_to(parts, pname, caster):
            hit.add(pname)
    return [r["name"] for r in tree.get("parts", ()) if isinstance(r, dict) and r.get("name") in hit]


def _poly_area_2d(pts) -> float:
    x = pts[:, 0]
    y = pts[:, 1]
    return 0.5 * abs(float((x * [y[1], y[2], y[3], y[0]] - y * [x[1], x[2], x[3], x[0]]).sum()))


def _project_3d_pts(K, pts):
    import numpy as np

    arr = np.asarray(pts, dtype=np.float64)
    p = arr @ K.T
    return p[..., :2] / p[..., 2:3]


def _box_center_area(row: dict, fallback_box=None):
    bx = row.get("box") if isinstance(row.get("box"), (list, tuple)) and len(row["box"]) == 4 else fallback_box
    if isinstance(bx, (list, tuple)) and len(bx) == 4 and all(_is_num(v) for v in bx):
        w = max(1.0, float(bx[2]) - float(bx[0]))
        h = max(1.0, float(bx[3]) - float(bx[1]))
        area = float(row["area"]) if _is_num(row.get("area")) and float(row["area"]) > 0 else (w * h)
        return (0.5 * (float(bx[0]) + float(bx[2])), 0.5 * (float(bx[1]) + float(bx[3]))), area, [float(v) for v in bx]
    j = _xy(row.get("joint"))
    if j is not None:
        return j, 1.0, None
    return None, 0.0, None


def _shadow_rays(tree: dict, recv_row: dict, driver: dict):
    """The turning rectangle, the receiving plane and the light as functions of the motion's value, or None.

    `corners(value)` gives the caster's rectangle in space. `cast(corners, unit)` lets the light carry them onto the
    plane. `unit` is the plane's own scale against the caster's: both know only their proportion.
    """
    import numpy as np

    light = tree.get("light")
    if not isinstance(light, dict) or not isinstance(light.get("dir"), (list, tuple)) or len(light["dir"]) != 3:
        return None
    L = np.asarray([float(v) for v in light["dir"]], dtype=np.float64)
    dmot = driver.get("motion") or {}
    kind = dmot.get("kind")
    if float(np.linalg.norm(L)) <= 1e-9 or dmot.get("plane") is None or kind not in ("hinge", "turn", "swing"):
        return None
    d = -L / float(np.linalg.norm(L))  # from the caster towards its shadow
    K, _, _, p_n, p_t0, *_ = _plane_frame(tree, recv_row)
    _, r1, r2, n, t0, L0, L1, H0, orient = _plane_frame(tree, dmot)
    denom, reach = float(np.dot(d, p_n)), float(np.dot(p_t0, p_n))
    if abs(denom) <= 1e-4:
        return None
    sc, tc = 0.5 * L0, 0.5 * L1
    joint = _xy(driver.get("joint"))
    if joint is not None:
        loc = np.linalg.inv(H0) @ np.array([joint[0], joint[1], 1.0], dtype=np.float64)
        if abs(loc[2]) > 1e-9:
            sc, tc = float(loc[0] / loc[2]), float(loc[1] / loc[2])

    def corners(value: float):
        th = math.radians(value)
        if kind == "hinge":
            free = math.cos(th) * r2 + math.sin(th) * n
            return np.array([t0, t0 + L0 * r1, t0 + L0 * r1 + L1 * free, t0 + L1 * free])
        ca, sa = math.cos(orient * th), math.sin(orient * th)
        return np.array([t0 + (sc + ca * (u - sc) - sa * (v - tc)) * r1 + (tc + sa * (u - sc) + ca * (v - tc)) * r2
                         for u, v in ((0.0, 0.0), (L0, 0.0), (L0, L1), (0.0, L1))])

    def cast(quad, unit: float):
        return quad + ((unit * reach - quad @ p_n) / denom)[:, None] * d[None, :]

    return K, corners, cast


def _receiver(parts: dict[str, dict], row: dict) -> dict | None:
    """The row whose `plane` takes the shadow: the shadow's own, or the surface it names in `on`."""
    if row.get("plane") is not None:
        return row
    on = parts.get(row.get("on"))
    return on if on is not None and on.get("plane") is not None else None


def _plane_driver(tree: dict, name: str, running_names) -> str | None:
    """The one running row that turns the caster in space, or None when several move it or it has no plane."""
    drivers = caster_drivers(tree, name, running_names)
    if len(drivers) != 1 or (_parts_index(tree)[drivers[0]].get("motion") or {}).get("plane") is None:
        return None
    return drivers[0]


SHADOW_MATCH = 0.4  # share of the drawn shadow and the reckoned one that must cover each other


def shadow_unit(tree: dict, name: str, running_names, caster, shadow, receiver=None) -> dict | None:
    """Fit a drawn shadow to its caster: the scale between the two planes, and whether light and planes explain it.

    `caster`, `shadow` and `receiver` are alpha pictures of the whole canvas at rest. Returns
    `{"unit", "match", "box"}`, or None where the shadow has no plane, no light or no turning caster.
    A `match` below `SHADOW_MATCH` means that light or planes are wrong: then the shadow must not be projected.
    """
    import cv2
    import numpy as np

    parts = _parts_index(tree)
    row = parts[name]
    recv, driver = _receiver(parts, row), _plane_driver(tree, name, running_names)
    try:
        rays = _shadow_rays(tree, recv, parts[driver]) if recv is not None and driver else None
    except ValueError as exc:
        return {"status": "not checked", "error": f"{name} ({recv['name']}/{driver}): {exc}"}
    if rays is None:
        return None
    K, corners, cast = rays
    caster, shadow = np.asarray(caster, dtype=np.float32), np.asarray(shadow, dtype=np.float32)
    top = float(np.percentile(shadow[shadow > 0], 95)) if (shadow > 0).any() else 0.0
    if top <= 0.0 or not caster.any():
        return {"unit": 1.0, "match": 0.0, "box": None}
    core = shadow >= 0.5 * top
    ys, xs = np.nonzero(core)
    box = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
    h, w = shadow.shape
    k = min(1.0, 320.0 / max(h, w))
    size = (max(1, round(w * k)), max(1, round(h * k)))
    half = np.array([[1.0, 0.0, 0.5], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]])  # pixel (0, 0) has its middle at 0.5
    S = np.diag([size[0] / w, size[1] / h, 1.0])
    small = [cv2.resize(np.asarray(m, dtype=np.float32), size, interpolation=cv2.INTER_AREA)
             for m in (caster / max(float(caster.max()), 1.0), core, np.ones((h, w)) if receiver is None else np.asarray(receiver) > 127)]
    rest = corners(0.0)
    flat = _project_3d_pts(K, rest)

    def match(unit: float) -> float:
        quad = cast(rest, unit)
        if np.any(quad[:, 2] <= 1e-3 * float(np.abs(rest).max())):
            return 0.0
        uv = _project_3d_pts(K, quad)
        if _poly_area_2d(uv) <= 1.0:
            return 0.0
        try:
            M = np.linalg.inv(half) @ S @ _homography(flat, uv) @ np.linalg.inv(S) @ half
        except (ValueError, np.linalg.LinAlgError):
            return 0.0
        got = cv2.warpPerspective(small[0], M, size, flags=cv2.INTER_LINEAR) * small[2]
        want = small[1] * small[2]
        return float(np.minimum(got, want).sum() / max(float(np.maximum(got, want).sum()), 1e-6))

    # One unit for all planes is the plain reading and wins unless another scale explains the shadow clearly better.
    plain = match(1.0)
    best, unit = plain, 1.0
    for f in np.geomspace(0.05, 20.0, 241):
        got = match(float(f))
        if got > best + (0.05 if unit == 1.0 else 0.0):
            best, unit = got, float(f)
    if unit != 1.0:
        for step in (0.012, 0.004, 0.0015):
            for f in (unit * (1 - 2 * step), unit * (1 - step), unit * (1 + step), unit * (1 + 2 * step)):
                got = match(f)
                if got > best:
                    best, unit = got, f
    return {"unit": unit, "match": round(best, 3), "box": box}


def shadow_fits(tree: dict, layers, running_names) -> dict[str, dict]:
    """`shadow_unit` for every shadow layer that light and planes could carry, by the shadow's name."""
    import numpy as np

    parts, by_name, out = _parts_index(tree), {la.name: la for la in layers}, {}
    for la in layers:
        row = parts.get(la.name)
        if (not row or row.get("role") != "shadow" or row.get("shadow_move") == "stay"
                or _receiver(parts, row) is None or tree.get("light") is None):
            continue
        driver = _plane_driver(tree, la.name, running_names)
        if driver is None:
            continue
        thrown = [o for o in layers if o.name in parts and o.visible and parts[o.name].get("role") not in ("shadow", "reflection", "effect")
                  and _belongs_to(parts, o.name, row["of"]) and any(r["name"] == driver for r in _chain(parts, o.name))]
        if not thrown:
            continue
        px = la.rgba
        dark = px[..., 3].astype(np.float32) * (1.0 - px[..., :3].mean(axis=-1) / 255.0)
        on = by_name.get(_receiver(parts, row)["name"]) if _receiver(parts, row) is not row else None
        whole = np.maximum.reduce([o.alpha for o in thrown])
        fit = shadow_unit(tree, la.name, running_names, whole, dark, None if on is None else on.alpha)
        if fit is not None:
            ys, xs = np.nonzero(whole.max(axis=1))[0], np.nonzero(whole.max(axis=0))[0]
            out[la.name] = {**fit, "caster_box": [int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1] if len(ys) else None}
    return out


def _shadow_plane_homography(tree: dict, parts: dict[str, dict], row: dict, recv_row: dict,
                             driver_name: str, vals: dict[str, float], shadow_box, unit: float):
    """The matrix that carries the drawn shadow to its place at `vals`, or None without light or planes.

    Where the caster stands along the light its shadow thins to a line and is gone below one pixel. That state is
    `opacity` 0, never another kind of motion, so a loop does not jump between two ways.
    """
    import numpy as np

    try:
        rays = _shadow_rays(tree, recv_row, parts[driver_name])
    except ValueError as exc:
        return {"matrix": np.eye(3, dtype=np.float64), "opacity": 1.0, "mode": "left",
                "on": recv_row["name"], "why": f"plane error on {recv_row['name']}/{driver_name}: {exc}",
                "error": f"{recv_row['name']}/{driver_name}: {exc}"}
    if rays is None:
        return None
    K, corners, cast = rays
    out = {"matrix": np.eye(3, dtype=np.float64), "opacity": 0.0, "mode": "plane", "on": recv_row["name"]}
    rest, moved = cast(corners(0.0), unit), cast(corners(float(vals.get(driver_name, 0.0))), unit)
    near = 1e-3 * float(np.abs(corners(0.0)).max())
    if np.any(rest[:, 2] <= near):
        return None
    if np.any(moved[:, 2] <= near):
        return {**out, "why": "the shadow runs out of the picture past the viewer"}
    uv_rest, uv_moved = _project_3d_pts(K, rest), _project_3d_pts(K, moved)
    if _poly_area_2d(uv_rest) <= 1.0:
        return None
    long = float(np.linalg.norm(uv_moved - np.roll(uv_moved, 1, axis=0), axis=1).max())
    thick = _poly_area_2d(uv_moved) / max(long, 1e-9)
    if thick <= 0.02:
        return {**out, "why": "caster edge-on to the light"}
    try:
        M = _homography(uv_rest, uv_moved)
    except ValueError:
        return {**out, "why": "caster edge-on to the light"}
    # A homography is known up to its sign: the middle of the shadow lies in front.
    ref, _, bx = _box_center_area({}, shadow_box)
    ref = ref if ref is not None else tuple(uv_rest.mean(axis=0))
    w_ref = float((M @ np.array([ref[0], ref[1], 1.0], dtype=np.float64))[2])
    if abs(w_ref) <= 1e-6:
        return {**out, "why": "caster edge-on to the light"}
    M = M / w_ref
    if bx is not None:
        test = np.array([[bx[0], bx[1], 1.0], [bx[2], bx[1], 1.0], [bx[2], bx[3], 1.0], [bx[0], bx[3], 1.0]])
        if np.any((test @ M.T)[:, 2] <= 0.02):
            return {**out, "why": "the shadow runs out of the picture past the viewer"}
    return {**out, "matrix": M, "opacity": round(min(1.0, thick), 4), "why": None if thick >= 1.0 else "caster edge-on to the light"}


LEVEL = 0.75      # least upward share of a plane's normal in the picture's space: ground seen up to about 40 degrees from above
MID_TURN = 0.2    # a caster whose joint lies within this share of its longer side from its middle is a wheel, a dial or a rotor
LEVEL_EDGE = 0.35  # a leaf whose hinge leans this little against the ground's normal hangs on a level edge, like an awning


def _shadow_stays(tree: dict, parts: dict[str, dict], recv_row: dict | None, driver: str | None, fit: dict | None) -> str | None:
    """Why the shadow of a turning caster must stay as drawn, or None where projecting it is known to help."""
    import numpy as np

    light = tree.get("light")
    if recv_row is None:
        return "no plane is known for what it falls on"
    if not isinstance(light, dict) or light.get("dir") is None:
        return "no single light is known"
    if driver is None:
        return "several parts move its caster, or the caster turns in no known plane"
    if fit is not None and fit.get("error"):
        return f"plane error ({fit['error']})"
    if fit is not None and fit["match"] < SHADOW_MATCH:
        return "light and planes do not explain the drawn shadow"
    motion = parts[driver]["motion"]
    try:
        up = _plane_frame(tree, recv_row)[3]
        side = _plane_frame(tree, motion)[1]
    except ValueError as exc:
        return f"plane error on {recv_row['name']}/{driver}: {exc}"
    if up[1] > -LEVEL:
        return "it does not fall on level ground"
    if motion.get("kind") == "turn":
        shape = (fit or {}).get("caster_box") or parts[driver].get("box")
        joint = _xy(parts[driver].get("joint")) or tuple(np.asarray(motion["plane"], float).mean(axis=0))
        off = 0.0       # an unknown shape counts as a wheel
        if shape:
            wide, high = max(1.0, shape[2] - shape[0]), max(1.0, shape[3] - shape[1])
            off = math.hypot(joint[0] - .5 * (shape[0] + shape[2]), joint[1] - .5 * (shape[1] + shape[3])) / max(wide, high)
        if off <= MID_TURN:
            return "its caster turns about its own middle, like a wheel"
    if motion.get("kind") == "hinge" and abs(float(side @ up)) <= LEVEL_EDGE:
        return "its caster hangs on a level edge, like an awning"
    return None


def shadow_motion(tree: dict, name: str, values=None, *, box=None, fit=None) -> dict:
    """Compute shadow transform and opacity for shadow row `name` when its caster (`of`) moves at `values`.

    Returns `{"matrix": (3, 3) float64, "opacity": float in 0..1, "mode": "rest"|"plane"|"shift"|"left",
    "on": str|None, "why": str|None}`.
    - The shadow of a sliding caster goes along with it.
    - Any other shadow stays as drawn (mode "left", `why` says the reason), unless `_shadow_stays` finds level ground, a
      known light and a caster that suits: then the caster's motion is projected along the light onto that plane.
      Against renders of 39 turned joints, projecting all of them was no better than leaving them still.
      `fit` is the answer of `shadow_unit`: it holds the scale between the planes, and forbids the projection where
      light and planes do not explain the shadow as drawn. Without it all planes count in one unit.
    """
    import numpy as np

    parts = _parts_index(tree)
    if name not in parts:
        raise ValueError(f"unknown part {name!r}")
    vals = _normalise_values(values, name)
    _known(parts, vals)
    row = parts[name]
    eye = np.eye(3, dtype=np.float64)
    caster = row.get("of")
    if row.get("role") not in ("shadow", "reflection") or not caster or caster not in parts:
        return {"matrix": eye, "opacity": 1.0, "mode": "rest", "on": None, "why": None}

    active_vals = {k: v for k, v in vals.items() if abs(v) > 1e-12}
    drivers = caster_drivers(tree, name, active_vals.keys())
    if not drivers:
        if row.get("moved_only"):
            return {"matrix": eye, "opacity": 0.0, "mode": "rest", "on": row.get("on"),
                    "why": "movable shadow (when moved): hidden at rest"}
        return {"matrix": eye, "opacity": 1.0, "mode": "rest", "on": None, "why": None}

    if row.get("rest_only") or row.get("shadow_move") == "rest_only":
        return {"matrix": eye, "opacity": 0.0, "mode": "off", "on": row.get("on"),
                "why": "rest-only shadow from rounds: switched off when the caster moves; use layershadow for a movable shadow"}
    if row.get("shadow_move") == "stay":
        return {"matrix": eye, "opacity": 1.0, "mode": "left", "on": row.get("on"), "why": "left as requested"}
    if row.get("role") == "reflection":
        chain = {r["name"] for r in _chain(parts, caster)}
        if set(drivers) <= chain and all((parts[d].get("motion") or {}).get("kind") == "slide" for d in drivers):
            displacement = matrix(tree, caster, active_vals)[:2, 2]
            displacement[1] *= -1
            eye[:2, 2] = displacement
            return {"matrix": eye, "opacity": 1.0, "mode": "shift", "on": row.get("on"), "why": None}
        return {"matrix": eye, "opacity": 1.0, "mode": "left", "on": row.get("on"), "why": None}

    recv_row = _receiver(parts, row)
    if fit is not None and fit.get("box"):
        box = fit["box"]

    # A cart that slides while its wheels turn takes its shadow along; the wheels change nothing in it.
    slides = {d: active_vals[d] for d in drivers if (parts[d].get("motion") or {}).get("kind") == "slide"}
    # 1) A turning caster: projected along the light onto level ground, else the shadow stays.
    if not slides:
        driver = _plane_driver(tree, name, active_vals.keys())
        why = _shadow_stays(tree, parts, recv_row, driver, fit)
        res = None if why else _shadow_plane_homography(tree, parts, row, recv_row, driver, active_vals, box, fit["unit"] if fit else 1.0)
        if res is not None:
            return {**res, "why": res.get("why") or "projected: level ground, a known light, and the caster suits"}
        return {"matrix": eye, "opacity": 1.0, "mode": "left", "on": recv_row["name"] if recv_row else None,
                "why": f"left as drawn: {why or 'light and planes give no projection'}",
                **({"error": fit["error"]} if fit and fit.get("error") else {})}

    # 2) A sliding caster, whole or as members of a group.
    active_vals = slides
    caster_chain = _chain(parts, caster)
    caster_moves_rigidly = any(r["name"] in active_vals for r in caster_chain)
    dx = dy = 0.0

    if caster_moves_rigidly:
        c_pt, _, _ = _box_center_area(parts[caster])
        if c_pt is None:
            # Group root moving directly: average its members' box centers.
            pts_w = []
            for pname, prow in parts.items():
                if prow.get("role") not in ("shadow", "reflection") and _belongs_to(parts, pname, caster):
                    pt, area, _ = _box_center_area(prow)
                    if pt is not None and area > 0:
                        pts_w.append((pt, area))
            if pts_w:
                tot = sum(a for _, a in pts_w)
                c_pt = (sum(p[0] * a for p, a in pts_w) / tot, sum(p[1] * a for p, a in pts_w) / tot)
        if c_pt is not None:
            moved = points(tree, caster, active_vals, np.array(c_pt, dtype=np.float64))
            dx, dy = float(moved[0] - c_pt[0]), float(moved[1] - c_pt[1])
    else:
        # Area-weighted shift of the members that slide.
        members = [
            prow for pname, prow in parts.items()
            if prow.get("role") not in ("shadow", "reflection") and pname != caster and _belongs_to(parts, pname, caster)
        ]
        tot_area = 0.0
        sum_dx = sum_dy = 0.0
        for prow in members:
            pt, area, _ = _box_center_area(prow)
            if pt is None or area <= 0:
                continue
            tot_area += area
            if any(r["name"] in active_vals for r in _chain(parts, prow["name"])):
                moved = points(tree, prow["name"], active_vals, np.array(pt, dtype=np.float64))
                sum_dx += area * float(moved[0] - pt[0])
                sum_dy += area * float(moved[1] - pt[1])
        if tot_area > 0.0:
            dx = sum_dx / tot_area
            dy = (sum_dy / tot_area) * 0.4  # damp vertical jitter for a ground contact shadow

    # On a known plane the shadow moves in perspective.
    plane_err = None
    if recv_row is not None:
        try:
            _, _, _, _, _, _, _, p_H0, _ = _plane_frame(tree, recv_row)
            sh_c, _, _ = _box_center_area({} if box else row, box)
            if sh_c is not None and math.hypot(dx, dy) > 1e-6:
                H_inv = np.linalg.inv(p_H0)
                q0 = H_inv @ np.array([sh_c[0], sh_c[1], 1.0], dtype=np.float64)
                q1 = H_inv @ np.array([sh_c[0] + dx, sh_c[1] + dy, 1.0], dtype=np.float64)
                if abs(q0[2]) > 1e-9 and abs(q1[2]) > 1e-9:
                    du = float(q1[0] / q1[2] - q0[0] / q0[2])
                    dv = float(q1[1] / q1[2] - q0[1] / q0[2])
                    T_loc = np.array([[1.0, 0.0, du], [0.0, 1.0, dv], [0.0, 0.0, 1.0]], dtype=np.float64)
                    M_p = p_H0 @ T_loc @ H_inv
                    w_c = float((M_p @ np.array([sh_c[0], sh_c[1], 1.0], dtype=np.float64))[2])
                    if w_c > 1e-6:
                        M_p = M_p / w_c
                        return {"matrix": M_p, "opacity": 1.0, "mode": "plane", "on": recv_row["name"],
                                "why": "goes along with its sliding caster on the plane"}
        except ValueError as exc:
            plane_err = f"{recv_row['name']}: {exc}"

    M = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy], [0.0, 0.0, 1.0]], dtype=np.float64)
    why = f"goes along with its sliding caster (plane failed on {plane_err})" if plane_err else "goes along with its sliding caster"
    return {"matrix": M, "opacity": 1.0, "mode": "shift", "on": None, "why": why, **({"error": plane_err} if plane_err else {})}


def squeeze(M, box) -> tuple[float, float]:
    """How many pixels one picture pixel becomes along x and along y in the middle of `box` under `M`."""
    x, y = 0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])
    w = float(M[2][0] * x + M[2][1] * y + M[2][2])
    if abs(w) <= 1e-9:
        return 1.0, 1.0
    X, Y = float(M[0][0] * x + M[0][1] * y + M[0][2]) / w, float(M[1][0] * x + M[1][1] * y + M[1][2]) / w
    return (math.hypot(M[0][0] - X * M[2][0], M[1][0] - Y * M[2][0]) / abs(w),
            math.hypot(M[0][1] - X * M[2][1], M[1][1] - Y * M[2][1]) / abs(w))


# -- Seamless flow preparation & rendering ------------------------------------------------------

def _resample_polyline(pts, step_px: float = 4.0, round_px: float = 0.0):
    """Subdivide a polyline into evenly spaced points with smooth unit tangents and normals.

    `round_px` rounds its corners over that length, or a wide strip would fold at each of them. The ends stay.
    """
    import numpy as np
    from scipy.ndimage import gaussian_filter1d

    diffs = np.diff(pts, axis=0)
    lens = np.hypot(diffs[:, 0], diffs[:, 1])
    total = float(lens.sum())
    n_samples = max(2, int(math.ceil(total / max(1.0, step_px))) + 1)
    cum = np.concatenate([[0.0], np.cumsum(lens)])
    s_grid = np.linspace(0.0, total, n_samples)
    out = np.empty((n_samples, 2), dtype=np.float64)
    for k in range(2):
        out[:, k] = np.interp(s_grid, cum, pts[:, k])
    sigma = min(round_px / max(total / (n_samples - 1), 1e-9), 0.2 * n_samples)
    if len(pts) > 2 and sigma > 0.5:
        more = min(n_samples - 1, int(math.ceil(4 * sigma)))
        long = np.concatenate([2 * out[0] - out[more:0:-1], out, 2 * out[-1] - out[-2:-2 - more:-1]])
        out = gaussian_filter1d(long, sigma, axis=0, mode="nearest")[more:more + n_samples]
        cum = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(out, axis=0).T))])
        total = float(cum[-1])
        s_grid = np.linspace(0.0, total, n_samples)
        out = np.column_stack([np.interp(s_grid, cum, out[:, k]) for k in range(2)])
    # Smooth central-difference unit tangents.
    tang = np.zeros_like(out)
    tang[1:-1] = out[2:] - out[:-2]
    tang[0] = out[1] - out[0]
    tang[-1] = out[-1] - out[-2]
    tnorm = np.maximum(np.hypot(tang[:, 0], tang[:, 1]), 1e-9)
    tang /= tnorm[:, None]
    norm = np.column_stack([-tang[:, 1], tang[:, 0]])
    return out, s_grid, tang, norm, total


def prepare_flow(rgba, row: dict) -> dict:
    """Build a seamlessly repeating strip texture along `row['motion']['line']` inside the layer's outline.

    Measures the join seam before blending. A texture that already repeats runs as it is. Of any other one the broad
    light and colour stay in their place as `base`, and only the finer `detail` runs, its ends cross-faded: else each
    difference between the ends would travel along as a band. `base` + `detail` is the picture. Re-measures the seam.
    """
    import cv2
    import numpy as np
    from scipy import ndimage

    arr = np.asarray(rgba, dtype=np.uint8)
    h, w = arr.shape[:2]
    alpha = arr[..., 3]
    ys = np.flatnonzero(alpha.any(axis=1))
    if not len(ys):
        raise ValueError(f"flow layer {row['name']!r} is empty")
    xs = np.flatnonzero(alpha[ys[0]:ys[-1] + 1].any(axis=0))
    x0, y0, x1, y1 = int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1
    bw, bh = x1 - x0, y1 - y0

    pts, _, _, total = _parse_line(row)
    chord = pts[-1] - pts[0]
    chord_len = float(np.hypot(chord[0], chord[1]))
    straight = False
    if chord_len > 1e-6:
        ux, uy = float(chord[0] / chord_len), float(chord[1] / chord_len)
        vx, vy = -uy, ux
        perp = np.abs((pts[:, 0] - pts[0, 0]) * vx + (pts[:, 1] - pts[0, 1]) * vy)
        straight = (len(pts) == 2) or (float(perp.max()) <= 1.5 and chord_len >= 0.98 * total)
    else:
        ux, uy, vx, vy = 1.0, 0.0, 0.0, 1.0

    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float64)
    ox, oy = float(pts[0, 0]), float(pts[0, 1])
    box_alpha = alpha[y0:y1, x0:x1]
    solid = box_alpha > 16
    if not solid.any():
        solid = box_alpha > 0

    if straight:
        s_box = (xx - ox) * ux + (yy - oy) * uy
        t_box = (xx - ox) * vx + (yy - oy) * vy
        s_min, s_max = float(s_box[solid].min()), float(s_box[solid].max())
        t_min, t_max = float(t_box[solid].min()), float(t_box[solid].max())
        strip_w = max(8, int(round(s_max - s_min)) + 1)
        strip_h = max(4, int(round(t_max - t_min)) + 1)
        sg = np.linspace(s_min, s_max, strip_w, dtype=np.float64)
        tg = np.linspace(t_min, t_max, strip_h, dtype=np.float64)
        ss, tt = np.meshgrid(sg, tg)
        sample_x = (ox + ss * ux + tt * vx).astype(np.float32)
        sample_y = (oy + ss * uy + tt * vy).astype(np.float32)
        curve_samples = None
    else:
        c_pts, c_s, c_tang, c_norm, _ = _resample_polyline(pts, step_px=3.0, round_px=0.5 * float(solid.sum()) / max(total, 1.0))
        flat = np.column_stack([xx.ravel(), yy.ravel()])
        # Project each bbox pixel to its nearest point on the resampled polyline.
        # Compute in chunks so large layers stay light on memory.
        n_pix = len(flat)
        s_flat = np.empty(n_pix, dtype=np.float64)
        t_flat = np.empty(n_pix, dtype=np.float64)
        chunk = 8192
        for start in range(0, n_pix, chunk):
            sub = flat[start:start + chunk]
            dx_m = sub[:, None, 0] - c_pts[None, :, 0]
            dy_m = sub[:, None, 1] - c_pts[None, :, 1]
            idx = np.argmin(dx_m * dx_m + dy_m * dy_m, axis=1)
            rel = sub - c_pts[idx]
            s_flat[start:start + chunk] = c_s[idx] + np.sum(rel * c_tang[idx], axis=1)
            t_flat[start:start + chunk] = np.sum(rel * c_norm[idx], axis=1)
        s_box = s_flat.reshape(bh, bw)
        t_box = t_flat.reshape(bh, bw)
        s_min, s_max = float(s_box[solid].min()), float(s_box[solid].max())
        t_min, t_max = float(t_box[solid].min()), float(t_box[solid].max())
        strip_w = max(8, int(round(s_max - s_min)) + 1)
        strip_h = max(4, int(round(t_max - t_min)) + 1)
        sg = np.linspace(s_min, s_max, strip_w, dtype=np.float64)
        tg = np.linspace(t_min, t_max, strip_h, dtype=np.float64)
        # Map (sg, tg) -> canvas (x, y) by linear interpolation / extrapolation along the curve.
        px_s = np.interp(sg, c_s, c_pts[:, 0])
        py_s = np.interp(sg, c_s, c_pts[:, 1])
        nx_s = np.interp(sg, c_s, c_norm[:, 0])
        ny_s = np.interp(sg, c_s, c_norm[:, 1])
        tx_s = np.interp(sg, c_s, c_tang[:, 0])
        ty_s = np.interp(sg, c_s, c_tang[:, 1])
        # Extrapolate past ends linearly along end tangents if opaque pixels extend beyond line endpoints.
        lo_m = sg < c_s[0]
        if np.any(lo_m):
            ds_lo = sg[lo_m] - c_s[0]
            px_s[lo_m] = c_pts[0, 0] + ds_lo * c_tang[0, 0]
            py_s[lo_m] = c_pts[0, 1] + ds_lo * c_tang[0, 1]
            nx_s[lo_m], ny_s[lo_m] = c_norm[0, 0], c_norm[0, 1]
        hi_m = sg > c_s[-1]
        if np.any(hi_m):
            ds_hi = sg[hi_m] - c_s[-1]
            px_s[hi_m] = c_pts[-1, 0] + ds_hi * c_tang[-1, 0]
            py_s[hi_m] = c_pts[-1, 1] + ds_hi * c_tang[-1, 1]
            nx_s[hi_m], ny_s[hi_m] = c_norm[-1, 0], c_norm[-1, 1]
        nlen = np.maximum(np.hypot(nx_s, ny_s), 1e-9)
        nx_s /= nlen
        ny_s /= nlen
        sample_x = (px_s[None, :] + tg[:, None] * nx_s[None, :]).astype(np.float32)
        sample_y = (py_s[None, :] + tg[:, None] * ny_s[None, :]).astype(np.float32)
        # Keep coarse curve control points for browser mesh rendering.
        step_c = max(1, len(sg) // 24)
        ks = list(range(0, len(sg), step_c))
        if ks[-1] != len(sg) - 1:
            ks.append(len(sg) - 1)
        curve_samples = {
            "s": [round(float(sg[k] - s_min), 3) for k in ks],
            "p": [[round(float(px_s[k]), 3), round(float(py_s[k]), 3)] for k in ks],
            "n": [[round(float(nx_s[k]), 5), round(float(ny_s[k]), 5)] for k in ks],
            "t_min": round(t_min, 3), "t_max": round(t_max, 3),
        }

    # Sample premultiplied RGBA into the rectified strip so semi-transparent edges stay clean.
    f = arr.astype(np.float32)
    a_f = f[..., 3:4] / 255.0
    pm = np.concatenate([f[..., :3] * a_f, f[..., 3:4]], axis=-1)
    sampled = cv2.remap(pm, sample_x, sample_y, interpolation=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    sa = sampled[..., 3]
    valid = sa >= 128.0
    if not valid.any():
        valid = sa > 1.0
    strip_rgb = np.zeros((strip_h, strip_w, 3), dtype=np.float64)
    strip_rgb[valid] = np.clip(sampled[valid, :3] / np.maximum(sa[valid, None] / 255.0, 1e-4), 0.0, 255.0)
    if not valid.all():
        # Vertically reflect each column's valid interior into its tapered exterior so ripples stay textured instead of streaking.
        filled = valid.copy()
        for col in range(strip_w):
            vrows = np.flatnonzero(valid[:, col])
            if len(vrows) >= 2:
                r0, r1 = int(vrows[0]), int(vrows[-1])
                seg = strip_rgb[r0:r1 + 1, col]
                seg_len = len(seg)
                period = max(1, 2 * (seg_len - 1))
                for r in range(strip_h):
                    if not valid[r, col]:
                        d = (r0 - r) if r < r0 else (r - r1)
                        k = d % period
                        if k >= seg_len:
                            k = period - k
                        strip_rgb[r, col] = seg[k] if r < r0 else seg[seg_len - 1 - k]
                        filled[r, col] = True
        if not filled.all():
            _, (iy, ix) = ndimage.distance_transform_edt(~filled, return_indices=True)
            strip_rgb[~filled] = strip_rgb[iy[~filled], ix[~filled]]
    strip_u8 = np.clip(np.rint(strip_rgb), 0, 255).astype(np.uint8)

    # Measure join seam before blending vs typical adjacent-column step.
    edge_diff = np.abs(strip_u8[:, 0].astype(np.float64) - strip_u8[:, -1].astype(np.float64))
    seam_before = {"mean": round(float(edge_diff.mean()), 2), "max": round(float(edge_diff.max()), 2)}
    adj = np.abs(np.diff(strip_u8.astype(np.float64), axis=1))
    adj_cols = adj.mean(axis=(0, 2)) if adj.size else np.zeros(1)
    adj_col_p95 = float(np.percentile(adj_cols, 95))
    adj_max = float(adj.max()) if adj.size else 0.0
    already_seamless = (seam_before["mean"] <= max(3.5, adj_col_p95 * 1.25)) and (seam_before["max"] <= max(14.0, adj_max * 1.25))

    if already_seamless or strip_w < 6:
        base = np.zeros_like(strip_rgb)
        tile = strip_u8.astype(np.float64)
        blended = False
        overlap = 0
    else:
        wide = (strip_h / 8.0, strip_w / 8.0)
        seen = ndimage.gaussian_filter(valid.astype(np.float64), wide, mode="constant")
        base = np.stack([ndimage.gaussian_filter(strip_rgb[..., k] * valid, wide, mode="constant") for k in range(3)], axis=-1)
        base /= np.maximum(seen, 1e-6)[..., None]
        detail = strip_rgb - base
        overlap = max(4, min(strip_w // 3, int(round(strip_w * 0.25)))) if strip_w >= 12 else max(2, strip_w // 3)
        # The piece that joins best: where the pattern comes round to itself, waves meet waves.
        rows = np.unique(np.linspace(0, strip_h - 1, min(strip_h, 32)).astype(int))
        thin = detail[rows].mean(axis=-1)
        head = thin[:, :overlap]
        alike, turn = -2.0, strip_w - overlap
        for way_on in range(max(overlap, strip_w // 2), strip_w - overlap + 1):
            tail = thin[:, way_on:way_on + overlap]
            got = float((head * tail).sum() / max(math.sqrt(float((head ** 2).sum() * (tail ** 2).sum())), 1e-9))
            if got > alike + 1e-6:
                alike, turn = got, way_on
        # Unlike textures at half and half would lose contrast, so their weights keep the power instead of the sum.
        way = 0.5 * np.pi * (np.arange(overlap, dtype=np.float64) + 0.5) / float(overlap)
        out_w, in_w = np.cos(way) ** 2, np.sin(way) ** 2
        level = np.sqrt(out_w ** 2 + in_w ** 2 + 2.0 * max(alike, 0.0) * out_w * in_w)
        O = ((out_w / level)[None, :, None] * detail[:, turn:turn + overlap] + (in_w / level)[None, :, None] * detail[:, :overlap])
        tile = np.concatenate([O, detail[:, overlap:turn]], axis=1)
        blended = True
    tile = np.clip(np.rint(tile), -255, 255).astype(np.int16)

    after_diff = np.abs(tile[:, 0].astype(np.float64) - tile[:, -1])
    seam_after = {"mean": round(float(after_diff.mean()), 2), "max": round(float(after_diff.max()), 2)}
    circ_steps = np.abs(tile.astype(np.float64) - np.roll(tile, 1, axis=1)).mean(axis=(0, 2))
    max_step_after = round(float(circ_steps.max()), 2)

    tile_w = int(tile.shape[1])
    tile_h = int(tile.shape[0])
    # Map bbox coordinates to tile space (s - s_min, t - t_min) scaled to exact pixel indices.
    s_scale = (strip_w - 1) / max(s_max - s_min, 1e-6)
    t_scale = (strip_h - 1) / max(t_max - t_min, 1e-6)
    st_map = np.stack([(s_box - s_min) * s_scale, (t_box - t_min) * t_scale], axis=-1).astype(np.float32)
    still = cv2.remap(base.astype(np.float32), st_map[..., 0], st_map[..., 1], interpolation=cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_REPLICATE)

    return {
        "base": np.clip(np.rint(still), 0, 255).astype(np.uint8),
        "detail": tile,
        "tile_w": tile_w,
        "tile_h": tile_h,
        "s_min": s_min,
        "s_max": s_max,
        "t_min": t_min,
        "t_max": t_max,
        "s_scale": float(s_scale),
        "t_scale": float(t_scale),
        "straight": bool(straight),
        "origin": [ox, oy],
        "u": [ux, uy],
        "v": [vx, vy],
        "angle_rad": float(math.atan2(uy, ux)),
        "bbox": [x0, y0, x1, y1],
        "st_map": st_map,
        "curve": curve_samples,
        "blended": bool(blended),
        "overlap_px": int(overlap),
        "seam_before": seam_before,
        "seam_after": seam_after,
        "max_step_after": max_step_after,
    }


def render_flow(rgba, flow_info: dict, shift_px: float):
    """One frame of a flowing layer: its detail moved on by `shift_px` over its still base, inside its own alpha."""
    import cv2
    import numpy as np

    arr = np.asarray(rgba, dtype=np.uint8)
    out = np.zeros_like(arr)
    x0, y0, x1, y1 = flow_info["bbox"]
    tile = flow_info["detail"].astype(np.float32)
    tile_w = flow_info["tile_w"]
    tile_h = flow_info["tile_h"]
    # Pad one wrapped column on the right so linear interpolation across tile_w -> 0 has zero discontinuity.
    tile_pad = np.concatenate([tile, tile[:, :1, :]], axis=1)
    st = flow_info["st_map"]
    shift_s = float(shift_px) * flow_info["s_scale"]
    map_x = np.mod(st[..., 0] - shift_s, float(tile_w)).astype(np.float32)
    map_y = np.clip(st[..., 1], 0.0, float(tile_h - 1)).astype(np.float32)
    sampled = cv2.remap(tile_pad, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    out[y0:y1, x0:x1, :3] = np.clip(np.rint(flow_info["base"] + sampled), 0, 255)
    out[y0:y1, x0:x1, 3] = arr[y0:y1, x0:x1, 3]
    return out


def carried_fade(tree, name, box, values, fade_over=None, shift=(0, 0)):
    """Rest correction weight from a part's actual displacement and turn."""
    import numpy as np

    if not any(values.values()) and not any(shift):
        return 1.0
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    probe = np.array([[cx, cy], [cx + max(1, (x1 - x0) / 2), cy]])
    if name in _parts_index(tree):
        posed = points(tree, name, values, probe)
    else:
        posed = probe
    dx = float(np.linalg.norm(posed[0] - probe[0] + np.asarray(shift)))
    v = posed[1] - posed[0]
    deg = abs(math.degrees(math.atan2(float(v[1]), float(v[0]))))
    fade_over = fade_over or {}
    px = float(fade_over.get("px", max(1, (x1 - x0) * fade_over.get("width", .03))))
    angle = float(fade_over.get("deg", 3))
    u = min(1., max(dx / max(px, 1e-6), deg / max(angle, 1e-6)))
    return 1 - u * u * (3 - 2 * u)
