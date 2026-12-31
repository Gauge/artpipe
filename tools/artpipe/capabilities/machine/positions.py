"""Camera position checks on corresponding exposed edges and surface breaks."""

import cv2
import numpy as np
from scipy.spatial import cKDTree


def _edge(mask):
    return mask & ~cv2.erode(mask.astype("uint8"), np.ones((3, 3), "uint8")).astype(bool)


def _breaks(near, faces, normals):
    use = faces >= 0
    values = np.where(use, near, 0.).astype("f")
    surface = normals[faces]
    steep = np.zeros_like(use)
    for axis in (0, 1):
        jump = abs(np.diff(values, axis=axis))
        bend = np.linalg.norm(np.diff(surface, axis=axis), axis=2)
        change = (jump > np.ptp(near[use])*.022) | (bend > .46)
        upper = [slice(None)]*2
        upper[axis] = slice(None, -1)
        steep[tuple(upper)] |= change
    return steep & cv2.erode(use.astype("uint8"), np.ones((5, 5), "uint8")).astype(bool)


def _stations(mask, subject, projection, breaks, height):
    """Compare centres of opposed edges, even when the observed widths disagree."""
    kernel = np.ones((3, 3), "uint8")
    exposed = cv2.dilate(_edge(subject).astype("uint8"), kernel) > 0
    outer = _edge(projection)
    search = max(3, round(.04*height))
    rows = []
    x, y, w, h = cv2.boundingRect(mask.astype("uint8"))
    for horizontal in (w > h, w <= h):
        a, b, c, d = (q.T if horizontal else q for q in (mask, exposed, outer, breaks))
        first, length = (x, w) if horizontal else (y, h)
        lines = []
        for station in range(first, first+length):
            edge = np.flatnonzero(a[station])
            if not len(edge) or edge[-1]-edge[0] < .015*height:
                continue
            matched, kind = [], []
            for side in (edge[0], edge[-1]):
                border = b[station, side]
                shape = c if border else d
                low = max(0, side-search)
                support = shape[max(0, station-1):station+2, low:side+search+1]
                choices = np.nonzero(support)[1]+low
                if not len(choices):
                    break
                matched.append(int(choices[abs(choices-side).argmin()]))
                kind.append("outline" if border else "surface")
            if len(matched) == 2 and matched[1] > matched[0]:
                middle = (edge[0]+edge[-1])*.5
                delta = np.mean(matched)-middle
                lines.append((station, middle, delta, kind))
        if len(lines) < 5:
            continue
        # Adjacent scan lines belong to the same measurement. Use the local median
        # to suppress one-pixel raster steps, including at rounded corners.
        for group in np.array_split(np.arange(len(lines)), min(7, len(lines)//3)):
            values = [lines[i] for i in group]
            pos, mid, _, kind = values[len(values)//2]
            delta = float(np.median([q[2] for q in values]))
            xy = [float(pos), float(mid)]
            uv = [float(pos), float(mid+delta)]
            rows.append(dict(feature="centre", source=xy if horizontal else xy[::-1],
                             proxy=uv if horizontal else uv[::-1], error_px=round(abs(delta), 3), edges=kind))
        if len(rows) >= 3:
            break
    # Oblique supporting lines select the four outermost corners. At a curved
    # end the nearest point of the matching outer contour is the observable edge.
    pts = np.argwhere(mask)[:, ::-1]
    rim = np.argwhere(outer)[:, ::-1]
    if not len(rim):
        return rows
    tree = cKDTree(rim)
    for direction in ([1, 1], [-1, 1], [1, -1], [-1, -1]):
        point = pts[(pts@direction).argmax()]
        if not exposed[point[1], point[0]]:
            continue
        error, nearest = tree.query(point)
        rows.append(dict(feature="corner", source=point.tolist(), proxy=rim[nearest].tolist(),
                         error_px=round(float(error), 3)))
    return rows


def check(subject, masks, result):
    view, near, _, ids, normals = result
    height = float(np.ptp(np.nonzero(subject)[0])+1)
    breaks = _breaks(near, ids, normals)
    details, misses = {}, []
    for key in view["support"]:
        points = _stations(masks[key], subject, ids >= 0, breaks, height)
        if not points:
            misses.append(key)
        details[key] = points
    errors = [(p["error_px"], key) for key, lines in details.items() for p in lines]
    worst, part = max(errors, default=(height, None))
    median = float(np.median([e for e, _ in errors])) if errors else height
    view.update(median_percent=round(median/height*100, 4), maximum_percent=round(worst/height*100, 4),
                worst_part=part, unmeasured=misses, accepted=bool(errors) and not misses and
                median <= .005*height and worst <= .015*height)
    return details
