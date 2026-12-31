"""Bring a removal drawing back to the tone of its source, and say how far an answer leaves the source."""
import cv2
import numpy as np

SIZE = 384          # the drift is broad, so a small canvas shows it
DRIFT = 9.0         # Lab steps of broad difference where the detail is the same: visible side by side
SHARE = .04         # of the staying picture
SEEN = 1.7          # times DRIFT, reached by a tenth of the drifted paint: less than that is not worth touching a drawing for


def _lab(rgb):
    return cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)


def _blur(image, sigma):
    return cv2.GaussianBlur(image, (0, 0), sigma)


def _canvas(shape, limit):
    f = min(1., limit / max(shape))
    return max(1, round(shape[1] * f)), max(1, round(shape[0] * f))


def _small(image, size):
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def _same_detail(a, b, unit):
    """bool: the fine drawing of `a` stands in `b` too, whatever its tone. Quiet paint in both counts as the same."""
    fine_a, fine_b = (x[..., 0] - _blur(x[..., 0], 3 * unit) for x in (a, b))
    aa, bb, ab = (_blur(x, 8 * unit) for x in (fine_a**2, fine_b**2, fine_a * fine_b))
    return (ab > .6 * np.sqrt(aa * bb + 1)) | ((aa < 2) & (bb < 2))


def _beside(off):
    """bool: the removed place with the paint around it that carries its light or shade. What changes there went with the thing."""
    reach = max(.02 * max(off.shape), .35 * np.sqrt(np.count_nonzero(off)))
    return cv2.distanceTransform((~off).astype(np.uint8), cv2.DIST_L2, 5) <= reach


def drift(source, drawing, aside):
    """Broad change of tone where the drawing kept the detail. `aside`: bool, what is removed.

    Returns ({"share", "step", "other"}, bool canvas of the drift, bool canvas of same detail). `other`: share with other detail."""
    size = _canvas(source.shape[:2], 640)
    unit = max(size) / 640
    a, b = (_lab(_small(x, size)) for x in (source, drawing))
    off = _small(aside.astype(np.float32), size) > .05
    far = ~_beside(off)
    broad = np.linalg.norm(_blur(a - b, 8 * unit), axis=2)
    same = _same_detail(a, b, unit)
    moved = far & same & (broad > DRIFT)
    n = max(1, np.count_nonzero(far))
    return {"share": round(np.count_nonzero(moved) / n, 3),
            "step": round(float(np.quantile(broad[moved], .9)), 1) if moved.any() else 0.0,
            "other": round(np.count_nonzero(far & ~same) / n, 3)}, moved, same


def _field(source, drawing, aside):
    """The change of tone, known where both hold the same paint and carried into the rest along the paint of the drawing."""
    from scipy import sparse
    from scipy.sparse.linalg import splu

    size = _canvas(source.shape[:2], SIZE)
    w, h = size
    unit = SIZE / 640
    a, b = (_lab(_small(x, size)) for x in (source, drawing))
    off = _beside(_small(aside.astype(np.float32), size) > .02)
    delta = a - b
    # What differs in detail is another thing, and what differs from its surroundings is a thing that went.
    steady = np.linalg.norm(delta - _blur(delta, 4 * unit), axis=2) < 6
    trust = (~off & _same_detail(a, b, unit) & steady).astype(np.float64)
    if trust.mean() < .1:
        return None
    index = np.arange(h * w).reshape(h, w)
    rows, cols, weights = [], [], []
    for one, two, step in ((index[:, :-1], index[:, 1:], b[:, :-1] - b[:, 1:]), (index[:-1], index[1:], b[:-1] - b[1:])):
        rows.append(one.ravel())
        cols.append(two.ravel())
        weights.append((np.exp(-(step**2).sum(axis=2) / (2 * 4.0**2)) + .003).ravel() * 12)
    rows, cols, weights = map(np.concatenate, (rows, cols, weights))
    link = sparse.coo_matrix((weights, (rows, cols)), shape=(h * w, h * w)).tocsr()
    link = link + link.T
    known = trust.ravel()
    solve = splu((sparse.diags(np.asarray(link.sum(axis=1)).ravel() + known + 1e-6) - link).tocsc())
    return np.stack([solve.solve(known * delta[..., k].ravel()) for k in range(3)], axis=1).reshape(h, w, 3).astype(np.float32)


def _laid_on(field, drawing):
    """Enlarge the field along the edges of the drawing (guided filter, its factors enlarged)."""
    h, w = field.shape[:2]
    guide = _lab(_small(drawing, (w, h)))[..., 0]
    box = lambda x: cv2.blur(x, (7, 7))  # noqa: E731
    mean, var = box(guide), box(guide * guide) - box(guide) ** 2
    full = _lab(drawing)
    size = drawing.shape[1::-1]
    out = full.copy()
    for k in range(3):
        gain = (box(guide * field[..., k]) - mean * box(field[..., k])) / (var + 4)
        base = box(field[..., k]) - gain * mean
        out[..., k] += cv2.resize(box(gain), size, interpolation=cv2.INTER_LINEAR) * full[..., 0] + cv2.resize(box(base), size, interpolation=cv2.INTER_LINEAR)
    return np.rint(cv2.cvtColor(out, cv2.COLOR_LAB2RGB).clip(0, 1) * 255).astype(np.uint8)


def fitted(source, drawing, aside):
    """(drawing in the tone of the source, facts), or (`drawing` itself, facts) where its tone is near enough."""
    before, _, _ = drift(source, drawing, aside)
    if before["share"] < SHARE or before["step"] < SEEN * DRIFT:
        return drawing, {}
    field = _field(source, drawing, aside)
    if field is None:
        return drawing, {"before": before}
    out = _laid_on(field, drawing)
    after, _, _ = drift(source, out, aside)
    if after["share"] > .5 * before["share"]:
        return drawing, {"before": before}
    return out, {"before": before, "after": after, "fitted": True}
