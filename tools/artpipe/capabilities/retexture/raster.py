"""Triangle rasteriser and flat cameras in NumPy: no graphics card and no Blender."""
import numpy as np

CHUNK = 4_000_000


def _repeat(count):
    """Row index and position inside the row for rows of `count` items each."""
    row = np.repeat(np.arange(len(count)), count)
    return row, np.arange(len(row)) - np.repeat(np.cumsum(count) - count, count)


def _blocks(counts):
    """Group adjacent spans within the batch limit, splitting an oversized span."""
    ends = np.cumsum(counts)
    start = 0
    while start < len(counts):
        base = ends[start - 1] if start else 0
        stop = int(np.searchsorted(ends, base + CHUNK, "right"))
        if stop > start:
            yield start, counts[start:stop], 0
            start = stop
            continue
        length = int(counts[start])
        for offset in range(0, length, CHUNK):
            yield start, np.array([min(CHUNK, length - offset)]), offset
        start += 1


def _pixels(tri, size, tolerance=1e-7):
    """Yield (triangle, pixel index, barycentric (n, 3)) of the pixel centres inside 2D triangles, in blocks.
    `tri` is (T, 3, 2) in pixels, x right and y down; `size` is (width, height)."""
    w, h = size
    top = np.clip(np.ceil(tri[..., 1].min(1) - 0.5), 0, h).astype(np.int64)
    rows = np.maximum(np.clip(np.floor(tri[..., 1].max(1) - 0.5) + 1, 0, h).astype(np.int64) - top, 0)
    a, u, v = tri[:, 0], tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    det = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    left, right = tri[..., 0].min(1), tri[..., 0].max(1)
    margin = tolerance * (right - left) * 2
    rows[(np.abs(det) <= 1e-12) | (right + margin < .5) | (left - margin > w - .5)] = 0
    # Bound the scanline arrays independently of the number of covered pixels.
    for first, counts, offset in _blocks(rows):
        part = slice(first, first + len(counts))
        yield from _scanlines(top[part], counts, a[part], u[part], v[part],
                              det[part], w, tolerance, first, offset)


def _scanlines(top, rows, a, u, v, det, w, tolerance, first, offset):
    t, k = _repeat(rows)
    if not len(t):
        return
    y = top[t] + k + offset
    dy, inv = y + 0.5 - a[t, 1], 1 / det[t]
    # The second and third barycentric are linear along a row: value at x = 0 and step per pixel.
    s0, ds = (-a[t, 0] * v[t, 1] - dy * v[t, 0]) * inv, v[t, 1] * inv
    r0, dr = (dy * u[t, 0] + a[t, 0] * u[t, 1]) * inv, -u[t, 1] * inv
    lo, hi = np.zeros(len(t)), np.full(len(t), float(w))
    for base, step in ((s0, ds), (r0, dr), (1 - s0 - r0, -ds - dr)):
        with np.errstate(divide="ignore", invalid="ignore"):
            cut = (-tolerance - base) / step
        lo = np.where(step > 1e-14, np.maximum(lo, cut), lo)
        hi = np.where(step < -1e-14, np.minimum(hi, cut), hi)
        hi = np.where((np.abs(step) <= 1e-14) & (base < -tolerance), -1, hi)
    x0 = np.ceil(np.clip(lo, 0, w) - 0.5).astype(np.int64)
    count = np.maximum(np.floor(np.clip(hi, -1, w) - 0.5).astype(np.int64) + 1 - x0, 0)
    for start, counts, offset in _blocks(count):
        row, k = _repeat(counts)
        row += start
        x = x0[row] + k + offset
        s = (s0[row] + (x + 0.5) * ds[row]).astype(np.float32)
        r = (r0[row] + (x + 0.5) * dr[row]).astype(np.float32)
        yield first + t[row], y[row] * w + x, np.stack((1 - s - r, s, r), -1)


def fill(tri, size, depth=None, *, alpha=None):
    """(triangle index or -1, barycentric, how many triangles cover the pixel), each (H, W, ...).
    With `depth` (T, 3), smaller is nearer and the nearest wins.
    If `alpha` (T, 3) is supplied, test the interpolated 8-bit opacity before depth."""
    n = size[0] * size[1]
    face, bary, hits = np.full(n, -1, np.int64), np.zeros((n, 3), np.float32), np.zeros(n, np.int32)
    near = np.full(n, np.inf)
    for t, px, b in _pixels(np.asarray(tri, np.float64), size):
        if alpha is not None:
            visible = (alpha[t] * b).sum(axis=1) >= 128
            t, px, b = t[visible], px[visible], b[visible]
        hits += np.bincount(px, minlength=n).astype(np.int32)
        if depth is not None:
            z = (depth[t] * b).sum(1)
            np.minimum.at(near, px, z)
            first = z <= near[px]
            t, px, b = t[first], px[first], b[first]
        face[px], bary[px] = t, b
    shape = (size[1], size[0])
    out = face.reshape(shape), bary.reshape(*shape, 3), hits.reshape(shape)
    return out if depth is None else (*out, near.reshape(shape))


class Camera:
    """Camera without perspective. Yaw 0 looks at the front (+Z of the glTF scene), 90 at the model's own left
    side (+X), pitch 90 straight down from above."""

    def __init__(self, yaw, pitch, points, size, margin=0.06):
        a, e = np.radians(yaw), np.radians(pitch)
        self.yaw, self.pitch, self.size = float(yaw), float(pitch), int(size)
        self.back = np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)])     # towards the camera
        self.right = np.array([np.cos(a), 0, -np.sin(a)])
        self.up = np.cross(self.back, self.right)
        flat = np.column_stack((points @ self.right, points @ self.up))
        lo, hi = flat.min(0), flat.max(0)
        self.centre = (lo + hi) / 2
        self.scale = self.size * (1 - 2 * margin) / max(float((hi - lo).max()), 1e-12)      # pixels per unit

    def project(self, p):
        """(x, y in pixels, depth in scene units, smaller is nearer)."""
        x = (p @ self.right - self.centre[0]) * self.scale + self.size / 2
        y = self.size / 2 - (p @ self.up - self.centre[1]) * self.scale
        return x, y, -(p @ self.back)


def sample(img, x, y, wrap=False):
    """Bilinear colour of an (H, W, C) picture at pixel positions."""
    h, w = img.shape[:2]
    x, y = np.asarray(x, np.float64) - 0.5, np.asarray(y, np.float64) - 0.5
    x0, y0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    fx, fy = (x - x0)[..., None].astype(np.float32), (y - y0)[..., None].astype(np.float32)
    ix = (lambda i: i % w) if wrap else (lambda i: np.clip(i, 0, w - 1))
    iy = (lambda i: i % h) if wrap else (lambda i: np.clip(i, 0, h - 1))
    top = img[iy(y0), ix(x0)] * (1 - fx) + img[iy(y0), ix(x0 + 1)] * fx
    low = img[iy(y0 + 1), ix(x0)] * (1 - fx) + img[iy(y0 + 1), ix(x0 + 1)] * fx
    return top * (1 - fy) + low * fy


def nearest_faces(vertices, triangles, depths, size):
    """Depth-only visibility with fill's pixel-centre and tie rules."""
    n = size[0]*size[1]
    winner = np.full(n, -1, np.int64)
    near = np.full(n, np.inf)
    # Skip subpixel triangles only if they span no pixel centre. Retain
    # the rasteriser's barycentric edge tolerance along the x axis.
    x = vertices[:,0]
    a,b,c = (x[idx] for idx in triangles.T)
    left = np.minimum(np.minimum(a,b),c)
    right = np.maximum(np.maximum(a,b),c)
    eps = 2e-7*(right-left)+1e-10
    keep = np.flatnonzero(np.ceil(left-.5-eps) <= np.floor(right-.5+eps))
    for t, px, weights in _pixels(np.asarray(vertices[triangles[keep]],np.float64), size):
        ids = keep[t]
        distance = (depths[triangles[ids]]*weights).sum(axis=1)
        np.minimum.at(near,px,distance)
        first = distance <= near[px]
        winner[px[first]] = ids[first]
    return winner.reshape(size[1],size[0])

def silhouette(triangles, size):
    """A score needs coverage only, without per-face depth or hit counts."""
    mask = np.zeros(size[0]*size[1],bool)
    for _, pixels, _ in _pixels(np.asarray(triangles,np.float64),size,tolerance=1e-6):
        mask[pixels] = True
    return mask.reshape(size[1],size[0])
