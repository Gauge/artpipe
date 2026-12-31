"""Has a draft moved one thing that stays? A draft can keep the whole picture and slide a single thing.

Each staying outline is looked for in the draft with its own pixels. Its way is counted against the way of the rest of the
picture, because the join takes back an even shift of everything."""
from __future__ import annotations

LEAST = 3.0             # px, or the share below where that is more: less joins without a double edge
LEAST_SHARE = 0.002     # of the longer side
REACH = 0.2             # how far a thing is looked for, as a share of the longer side
SURE = 0.6              # correlation at the new place
BETTER = 0.08           # and this much better than at the old one
SIZES = (0.85, 0.92, 1.09, 1.18)     # tried where a thing is not found at its own size
SMALL = 420             # longer side of the first, coarse search


def _look(source, draft, mask, reach, around=(0, 0), grow=1.0):
    """(dx, dy, correlation there, correlation at the old place or None) of the pixels in `mask`, or None where they show nothing.
    `grow`: the size of the thing in the draft. Its way is that of its middle."""
    import cv2
    import numpy as np

    ys, xs = np.nonzero(mask)
    if len(xs) < 48:
        return None
    h, w = mask.shape
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    piece, weight = source[y0:y1, x0:x1], mask[y0:y1, x0:x1].astype(np.float32)
    if float(piece[weight > 0].std(axis=0).max()) < 2.0:
        return None
    if grow != 1:
        size = (max(6, round((x1 - x0) * grow)), max(6, round((y1 - y0) * grow)))
        piece, weight = (cv2.resize(a, size, interpolation=cv2.INTER_AREA if grow < 1 else cv2.INTER_LINEAR) for a in (piece, weight))
        weight = (weight > 0.5).astype(np.float32)
        x0, y0 = round((x0 + x1 - size[0]) / 2), round((y0 + y1 - size[1]) / 2)
        x1, y1 = x0 + size[0], y0 + size[1]
    ax, ay = around
    # The thing may have left the picture in part: the draft goes on beyond its edge as its last row.
    pad = reach + max(abs(ax), abs(ay)) + 1 + max(0, -x0, -y0, x1 - w, y1 - h)
    wide = cv2.copyMakeBorder(draft, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    left, top = x0 + ax - reach + pad, y0 + ay - reach + pad
    field = wide[top:top + (y1 - y0) + 2 * reach, left:left + (x1 - x0) + 2 * reach]
    found = cv2.matchTemplate(field, piece, cv2.TM_CCOEFF_NORMED, mask=cv2.merge([weight] * 3))
    found = np.where(np.isfinite(found) & (np.abs(found) <= 1.001), found, -1.0)
    row, col = np.unravel_index(int(found.argmax()), found.shape)
    old = (reach - ay, reach - ax)
    there = float(found[old]) if 0 <= old[0] < found.shape[0] and 0 <= old[1] < found.shape[1] else None

    def part(before, here, after):
        bend = before - 2 * here + after
        return 0.0 if bend >= -1e-6 else float(np.clip(0.5 * (before - after) / bend, -0.5, 0.5))
    fx = part(*found[row, col - 1:col + 2]) if 0 < col < found.shape[1] - 1 else 0.0
    fy = part(*found[row - 1:row + 2, col]) if 0 < row < found.shape[0] - 1 else 0.0
    return col - reach + ax + fx, row - reach + ay + fy, float(found[row, col]), there


def measure(source, draft, thing, items):
    """[{"name", "dx", "dy", "px", "match", "match_before", "size"}] for each staying thing that can be found, in px of the source.

    `items`: [(name, outline)]. `thing`: what is taken away, whose place shows other pixels in the draft."""
    import cv2
    import numpy as np

    first, second = (np.asarray(rgb, dtype=np.uint8)[..., :3].astype(np.float32) for rgb in (source, draft))
    h, w = first.shape[:2]
    if not items or second.shape != first.shape:
        return []
    rim = max(3, round(0.004 * max(h, w)))
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rim + 1, 2 * rim + 1))
    gone = cv2.dilate(np.asarray(thing, dtype=np.uint8), disk) > 0
    outlines = [(name, np.asarray(m) > 0) for name, m in items]
    scale = min(1.0, SMALL / max(h, w))
    size = (max(8, round(w * scale)), max(8, round(h * scale)))

    def small(array, way=cv2.INTER_AREA):
        return cv2.resize(array, size, interpolation=way) if scale < 1 else array
    first_s, second_s = small(first), small(second)

    def way(mask, reach, grow=1.0):
        coarse = _look(first_s, second_s, small(mask.astype(np.uint8), cv2.INTER_NEAREST) > 0, max(2, round(reach * scale)), grow=grow)
        if coarse is None:
            return None
        near = (round(coarse[0] / scale), round(coarse[1] / scale))
        fine = _look(first, second, mask, max(2, round(1.5 / scale)), near, grow)
        if fine is None:
            return None
        before = fine[3]
        if before is None:
            before = _look(first, second, mask, 1)[3]
        return *fine[:3], before

    everything = np.logical_or.reduce([m for _, m in outlines])
    rest = way(~gone & ~(cv2.dilate(everything.astype(np.uint8), disk) > 0), 8)
    base = rest[:2] if rest is not None and rest[2] >= SURE else (0.0, 0.0)
    rows = []
    for name, outline in outlines:
        # A narrow rim comes along, so that a plain thing still has its edge.
        mask = (cv2.dilate(outline.astype(np.uint8), disk) > 0) & ~gone
        reach, grew = max(12, round(REACH * max(h, w))), 1.0
        found = way(mask, reach)
        if found is None:
            continue
        if max(found[2], found[3]) < SURE:
            for grow in SIZES:
                other = way(mask, reach, grow)
                if other is not None and other[2] > found[2]:
                    found, grew = (*other[:3], found[3]), grow
        dx, dy = float(found[0] - base[0]), float(found[1] - base[1])
        rows.append({"name": str(name), "dx": round(dx, 1), "dy": round(dy, 1), "px": round(float(np.hypot(dx, dy)), 1),
                     "match": round(found[2], 3), "match_before": round(found[3], 3), "size": grew})
    return rows


def moved(rows, longer_side):
    """The rows of things that really stand elsewhere."""
    least = max(LEAST, LEAST_SHARE * longer_side)
    return [row for row in rows if row["px"] >= least and row["match"] >= SURE and row["match"] - row["match_before"] >= BETTER]


def say(row):
    across = f"{abs(row['dx']):g} px {'right' if row['dx'] > 0 else 'left'}" if abs(row["dx"]) >= 0.5 else ""
    down = f"{abs(row['dy']):g} px {'down' if row['dy'] > 0 else 'up'}" if abs(row["dy"]) >= 0.5 else ""
    size = f" and is drawn {'smaller' if row['size'] < 1 else 'larger'}" if row.get("size", 1) != 1 else ""
    return f"{row['name']} moved {' and '.join(part for part in (across, down) if part)}{size}"
