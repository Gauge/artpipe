"""Look at finished frames: is there a hole at a joint, and do the feet really step?"""
import numpy as np

LIFT = .012          # a stepping foot leaves the ground by this share of the figure's height at least
PIECE = .0008        # a patch under this share of the figure is a crumb, not a piece that came off
TOUCH = .3, .7       # share of its drawn contact with one neighbour that a piece must keep in every frame: a small one
LARGE = .01          # (a lock of hair), and one over this share of the figure
DOWN = .005          # and a foot this close to the ground stands on it


def _moved(alpha, matrix, xs, ys):
    from scipy.ndimage import map_coordinates
    back = np.linalg.inv(matrix) @ np.stack([xs + .5, ys + .5, np.ones_like(xs, float)])
    return map_coordinates(alpha, [back[1] - .5, back[0] - .5], order=1, mode="constant")


def gap(frame, rest, joint, parent, child):
    """Pixels at one joint that the drawn figure covers whether they move with the parent or with the child, but that
    are see-through in the frame. `frame` and `rest` are alpha channels, `parent` and `child` the 3x3 poses."""
    from scipy import ndimage

    h, w = frame.shape
    x, y, _ = parent @ [*joint["at"], 1]
    r = joint["radius"]
    x0, x1, y0, y1 = max(0, int(x - r)), min(w, int(x + r) + 2), max(0, int(y - r)), min(h, int(y + r) + 2)
    if x1 <= x0 or y1 <= y0:
        return 0
    ys, xs = np.mgrid[y0:y1, x0:x1]
    disc = np.hypot(xs + .5 - x, ys + .5 - y) <= r
    both = np.minimum(*(_moved(rest, m, xs.ravel(), ys.ravel()).reshape(xs.shape) for m in (parent, child))) > 200
    must = ndimage.binary_erosion(both, iterations=1) & disc
    # A hole has paint on both sides of it; a shoulder that is merely rounder now has not.
    side = max(3, round(.006 * np.hypot(h, w)))
    solid = np.pad(frame, side + 1, mode="edge")[y0:y1 + 2 * side + 2, x0:x1 + 2 * side + 2] > 127
    near = ndimage.distance_transform_edt(~solid) <= side
    closed = (ndimage.distance_transform_edt(np.pad(near, 1, constant_values=True))[1:-1, 1:-1] > side)[side + 1:-side - 1, side + 1:-side - 1]
    return int((must & closed & (frame[y0:y1, x0:x1] < 128)).sum())


def gaps(frames, rest, joints, timeline):
    """[{"joint", "frame", "pixels"}] for every joint that is open in a frame. A few stray pixels are no gap."""
    floor = max(4, 1e-5 * rest.size)
    rows = []
    for i, (frame, world) in enumerate(zip(frames, timeline)):
        for joint in joints:
            n = gap(frame, rest, joint, world[joint["parent"]], world[joint["bone"]])
            if n > floor:
                rows.append({"joint": joint["bone"], "frame": i, "pixels": n})
    return rows


def breaks(frames, name, paths, drawn=True):
    """The same rows for a limb whose bone line, hip to ankle, runs over see-through pixels in a frame. `drawn` marks
    the points of the line that the picture itself covers: a hole that was drawn is no joint that opened."""
    rows = []
    for i, (frame, path) in enumerate(zip(frames, paths)):
        x, y = np.floor(path).astype(int).T
        inside = drawn & (x >= 0) & (y >= 0) & (x < frame.shape[1]) & (y < frame.shape[0])
        n = int((frame[y[inside], x[inside]] < 128).sum())
        if n > 1:
            rows.append({"joint": name, "frame": i, "pixels": n})
    return rows


def _patches(alpha, least):
    from scipy import ndimage
    label, n = ndimage.label(alpha > 127, structure=np.ones((3, 3)))
    size = np.bincount(label.ravel(), minlength=n + 1)
    return [label == k for k in range(1, n + 1) if size[k] >= least]


def pieces(layers, order, bones, roots):
    """The pieces that could come off: [{"part", "mask", "beside": {part: contact in pixels}}]. The body is none, nor is
    the patch of a limb that holds its own joint (`roots`: {part: (x, y, radius)}): `gaps` and `breaks` watch those.
    A piece hangs on what it touches in the drawing, not on what hangs on it."""
    from scipy import ndimage

    paint = {}
    for name in order:
        base = name.removesuffix("_under")
        a = np.asarray(layers[name].getchannel("A"))
        paint[base] = np.maximum(paint[base], a) if base in paint else a
    least = PIECE * np.any([a > 127 for a in paint.values()], axis=0).sum()

    def above(name):
        while name:
            yield name
            name = (bones.get(name) or {}).get("parent")
    near = {name: ndimage.binary_dilation(a > 127, iterations=2) for name, a in paint.items()}
    out = []
    for name, alpha in paint.items():
        if len(list(above(name))) <= 2:                        # the body itself, on its stage
            continue
        for mask in _patches(alpha, least):
            if name in roots:
                x, y, r = roots[name]
                yy, xx = np.nonzero(mask)
                if np.hypot(xx + .5 - x, yy + .5 - y).min() <= r:
                    continue
            beside = {o: int((mask & near[o]).sum()) for o in paint if o != name and name not in above(o)}
            beside = {o: n for o, n in beside.items() if n >= 4}
            if beside:
                out.append({"part": name, "mask": mask, "beside": beside, "keeps": TOUCH[int(mask.sum() >= LARGE / PIECE * least)]})
    return out, paint


def loose(found, moved, i):
    """Rows {"part", "frame", "contact"} for pieces that have lost their neighbours in this frame. `moved(name, mask)`: the
    mask of a part as posed in the frame."""
    from scipy import ndimage
    rows, seen = [], {}
    for piece in found:
        now, best = moved(piece["part"], piece["mask"]), 0.
        for other, was in piece["beside"].items():
            if other not in seen:
                seen[other] = ndimage.binary_dilation(moved(other, None), iterations=2)
            best = max(best, float((now & seen[other]).sum()) / was)
        if best < piece["keeps"]:
            rows.append({"part": piece["part"], "frame": i, "contact": round(best, 2)})
    return rows


def adrift(frames, rest):
    """The same rows for patches of a finished frame that stand apart from the figure and did not in the drawing."""
    from scipy import ndimage
    least = PIECE * (rest > 127).sum()
    apart = len(_patches(rest, least))
    rows = []
    for i, frame in enumerate(frames):
        joined = ndimage.binary_dilation(frame > 127, iterations=1)          # a hair's breadth is no gap
        n = len(_patches(np.where(joined, 255, 0), least))
        if n > max(1, apart):
            rows.append({"part": "figure", "frame": i, "pieces": n})
    return rows


def outside(layers, figure):
    """[{"layer", "pixels"}] for every layer that at rest paints beyond the figure's own outline: whatever is invented
    under a neighbour has to stay under the drawing. One pixel of soft edge does not count."""
    from scipy import ndimage
    room = ~ndimage.binary_dilation(figure, iterations=1, structure=np.ones((3, 3)))
    found = {name: int((room & (np.asarray(image.getchannel("A")) > 127)).sum()) for name, image in layers.items()}
    return [{"layer": name, "pixels": n} for name, n in found.items() if n > max(4, 1e-5 * figure.size)]


def lowest(alpha):
    """[x, y] of the foot in one rendered leg: its lowest drawn row and the middle of the foot above it."""
    ys, xs = np.nonzero(alpha > 127)
    if not len(ys):
        return None
    low = ys >= ys.max() - .06 * (np.ptp(ys) + 1)
    return [float(xs[low].mean()), float(ys.max() + 1)]


def steps(feet, height):
    """Judge {leg: [[x, y] per frame]}: `ok`, lift per foot as a share of the figure height, and what is wrong."""
    if len(feet) != 2 or any(p is None for path in feet.values() for p in path):
        return {"ok": False, "why": ["a walk needs two visible feet in every frame"]}
    (a, b), names = (np.asarray(p, float) for p in feet.values()), list(feet)
    ground = max(a[:, 1].max(), b[:, 1].max())
    up = np.stack([ground - a[:, 1], ground - b[:, 1]]) / height
    down, why = max(DOWN, 1.5 / height), []                 # half a pixel of rounding is no lift
    for k, name in enumerate(names):
        if not ((up[k] >= LIFT) & (up[1 - k] <= down)).any():
            why.append(f"{name} never leaves the ground while the other foot stands")
    dx = np.stack([a[:, 0] - a[:, 0].mean(), b[:, 0] - b[:, 0].mean()]) / height
    # Scissors: at every moment one foot is the other's mirror image, sideways and in height.
    apart = np.hypot(dx[0] + dx[1], up[0] - up[1]).max()
    if np.abs(dx).max() > .01 and apart < max(DOWN, .25 * np.abs(dx).max()):
        why.append("the legs mirror each other")
    return {"ok": not why, "lift": {n: round(float(u.max()), 4) for n, u in zip(names, up)}, "why": why}
