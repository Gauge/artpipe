"""Depth data for toon faces: proxy normals, a light threshold map and a hair shade mask.

Coordinates are mesh data coordinates with +Y up and the face looking toward +Z, as in VRM 1.0.
Parts of one rig share these coordinates. Nothing here is a shader.
"""
import numpy as np
from PIL import Image, ImageFilter

from .geometry import read, unit


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def fit_ellipsoid(points):
    """Axis-aligned least-squares ellipsoid, falling back to the bounding box."""
    low, high = points.min(0), points.max(0)
    center, radii = (low + high) / 2, np.maximum((high - low) / 2, 1e-6)
    q = (points - center) / radii
    design = np.column_stack([q**2, q])
    try:
        coef = np.linalg.lstsq(design, np.ones(len(q)), rcond=None)[0]
    except np.linalg.LinAlgError:
        return center, radii
    a, d = coef[:3], coef[3:]
    if np.all(a > 1e-6):
        c = -d / (2 * a)
        g = 1 + np.sum(a * c * c)
        r = np.sqrt(g / a)
        if np.all(np.isfinite(r)) and np.all(np.abs(c) < 2) and np.all(r < 3):
            return center + c * radii, r * radii
    return center, radii


def mesh_points(doc, data, prims):
    pts = [read(doc, data, p["attributes"]["POSITION"]).astype(float) for p in prims]
    return np.concatenate(pts) if pts else np.zeros((0, 3))


class Proxy:
    """Normals and signed offsets from either a fitted ellipsoid or a supplied proxy mesh."""

    def __init__(self, points, mesh=None):
        self.center, self.radii = fit_ellipsoid(points)
        self.mesh = mesh

    def sample(self, p):
        u = (p - self.center) / self.radii
        if self.mesh is None:
            n = unit(u / self.radii, np.tile([0., 0., 1.], (len(p), 1)))
            return n, np.linalg.norm(u, axis=1) - 1
        verts, normals = self.mesh
        nearest = np.empty(len(p), dtype=int)
        for start in range(0, len(p), 2048):
            chunk = p[start:start+2048]
            d = ((chunk[:, None, :] - verts[None, :, :])**2).sum(-1)
            nearest[start:start+2048] = d.argmin(1)
        n = normals[nearest]
        offset = ((p - verts[nearest]) * n).sum(1) / self.radii.mean()
        return n, offset


def proxy_adjust(proxy, points, controls, mask=None):
    """Return adjust(normals) for geometry.smooth with source detail kept on nose and cheeks."""
    target, offset = proxy.sample(points)
    u = (points - proxy.center) / proxy.radii
    front = smoothstep(.2, .6, target[:, 2])
    side = np.abs(u[:, 0])
    nose = smoothstep(.02, .12, offset) * front * (1 - smoothstep(.15, .35, side))
    cheek = (smoothstep(-.1, .3, target[:, 2]) * smoothstep(.3, .55, side)
             * (1 - smoothstep(.1, .35, u[:, 1])))
    keep = np.maximum(controls.get("nose_shadow", 0) * nose, controls.get("cheek_shadow", 0) * cheek)
    if mask is not None:
        keep = np.maximum(keep, mask)
    amount = controls.get("normal_proxy", 0)

    def adjust(normals):
        mixed = unit(target * (1 - keep[:, None]) + normals * keep[:, None], normals)
        return unit(normals * (1 - amount) + mixed * amount, normals)
    return adjust


def sample(image, uv):
    """Nearest texel of a grayscale image at glTF UVs (origin top left)."""
    a = np.asarray(image.convert("L"), dtype=float) / 255
    h, w = a.shape
    x = np.clip((uv[:, 0] % 1) * w, 0, w - 1).astype(int)
    y = np.clip((uv[:, 1] % 1) * h, 0, h - 1).astype(int)
    return a[y, x]


def raster(size, uv, tris, values, front=None):
    """Interpolate per-vertex values over UV triangles. Returns (H, W, C) values and a coverage mask.

    Where UV islands overlap, as with projected UVs, the texel keeps the largest front value.
    """
    out = np.zeros((size, size, values.shape[1]))
    cover = np.zeros((size, size), bool)
    best = np.full((size, size), -np.inf)
    front = np.zeros(len(values)) if front is None else front
    xy = uv * size - .5
    for tri in tris:
        a, b, c = xy[tri]
        lo = np.maximum(np.floor(np.minimum(np.minimum(a, b), c)).astype(int), 0)
        hi = np.minimum(np.ceil(np.maximum(np.maximum(a, b), c)).astype(int), size - 1)
        if (hi < lo).any():
            continue
        gx, gy = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1))
        det = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(det) < 1e-12:
            continue
        w0 = ((b[1] - c[1]) * (gx - c[0]) + (c[0] - b[0]) * (gy - c[1])) / det
        w1 = ((c[1] - a[1]) * (gx - c[0]) + (a[0] - c[0]) * (gy - c[1])) / det
        w2 = 1 - w0 - w1
        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not inside.any():
            continue
        ys, xs = gy[inside], gx[inside]
        w = np.stack([w0[inside], w1[inside], w2[inside]], 1)
        key = w @ front[tri]
        win = key >= best[ys, xs]
        ys, xs, w = ys[win], xs[win], w[win]
        best[ys, xs] = key[win]
        out[ys, xs] = w @ values[tri]
        cover[ys, xs] = True
    return out, cover


def dilate(values, cover, passes=8):
    """Grow island borders outward so bilinear and mip sampling do not pull in empty texels."""
    values, cover = values.copy(), cover.copy()
    for _ in range(passes):
        acc = np.zeros_like(values)
        cnt = np.zeros(cover.shape)
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            acc += np.roll(values * cover[..., None], (dy, dx), (0, 1))
            cnt += np.roll(cover, (dy, dx), (0, 1))
        grow = ~cover & (cnt > 0)
        values[grow] = acc[grow] / cnt[grow, None]
        cover |= grow
    return values


def surface(doc, data, prims, size, normals=True):
    """Rasterise positions (and stored normals) of the primitives into their shared UV0 space."""
    total = np.zeros((size, size, 6))
    covered = np.zeros((size, size), bool)
    for prim in prims:
        attrs = prim["attributes"]
        uv = read(doc, data, attrs["TEXCOORD_0"]).astype(float)
        p = read(doc, data, attrs["POSITION"]).astype(float)
        n = read(doc, data, attrs["NORMAL"]).astype(float) if normals else np.zeros_like(p)
        idx = read(doc, data, prim["indices"]) if "indices" in prim else np.arange(len(p))
        vals, cover = raster(size, uv, idx.reshape(-1, 3), np.hstack([p, n]), p[:, 2])
        take = cover & (~covered | (vals[..., 2] > total[..., 2]))
        total[take] = vals[take]
        covered |= cover
    return total, covered


def threshold(doc, data, prims, size, blur=1.5):
    """R lights from +X, G from -X. A texel is lit while its value exceeds yaw/180 deg from the front."""
    values, cover = surface(doc, data, prims, size)
    n = values[..., 3:]
    yaw = np.arctan2(n[..., 0], n[..., 2])

    def side(a):
        # Front half: lit until the light passes 90 deg beyond the normal. Back half: fade to
        # unlit so a front key never lights the back of the head. Back lights are out of scope.
        return np.where(a <= np.pi / 2, np.clip((a + np.pi / 2) / np.pi, 0, 1),
                        np.clip(1 - (a - np.pi / 2) / (np.pi / 2), 0, 1))
    right, left = side(yaw), side(-yaw)
    rgb = np.stack([right, left, np.zeros_like(right)], -1) * cover[..., None]
    rgb = dilate(rgb, cover)
    im = Image.fromarray(np.round(np.clip(rgb, 0, 1) * 255).astype("uint8"))
    return im.filter(ImageFilter.GaussianBlur(blur)) if blur else im


def caster_triangles(doc, data, prims):
    tris = []
    for prim in prims:
        p = read(doc, data, prim["attributes"]["POSITION"]).astype(float)
        idx = read(doc, data, prim["indices"]) if "indices" in prim else np.arange(len(p))
        tris.append(p[idx.reshape(-1, 3)])
    return np.concatenate(tris) if tris else np.zeros((0, 3, 3))


def hair_shadow(doc, data, prims, casters, size, elevation=60, softness=.004, drop=0., tolerance=.02):
    """1 where casters, lowered by drop metres, block a light above the front at elevation degrees."""
    values, cover = surface(doc, data, prims, size)
    tris = caster_triangles(doc, data, casters) - np.array([0, drop, 0])
    if not len(tris):
        return Image.new("L", (size, size), 0)
    el = np.radians(elevation)
    light = np.array([0, np.sin(el), np.cos(el)])
    up = np.array([0, np.cos(el), -np.sin(el)])
    side = np.array([1., 0, 0])
    pts = values[cover][:, :3]
    flat = np.concatenate([pts, tris.reshape(-1, 3)])
    proj = np.stack([flat @ side, flat @ up], -1)
    lo, hi = proj.min(0), proj.max(0)
    res = 1024
    scale = (res - 1) / max((hi - lo).max(), 1e-6)
    depth = np.full((res, res), -np.inf)
    tri2 = ((np.stack([tris @ side, tris @ up], -1) - lo) * scale)
    tri_depth = tris @ light
    for t, z in zip(tri2, tri_depth):
        a, b, c = t
        lo_i = np.maximum(np.floor(t.min(0)).astype(int), 0)
        hi_i = np.minimum(np.ceil(t.max(0)).astype(int), res - 1)
        gx, gy = np.meshgrid(np.arange(lo_i[0], hi_i[0] + 1), np.arange(lo_i[1], hi_i[1] + 1))
        det = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(det) < 1e-12:
            continue
        w0 = ((b[1] - c[1]) * (gx - c[0]) + (c[0] - b[0]) * (gy - c[1])) / det
        w1 = ((c[1] - a[1]) * (gx - c[0]) + (a[0] - c[0]) * (gy - c[1])) / det
        w2 = 1 - w0 - w1
        inside = (w0 >= -.02) & (w1 >= -.02) & (w2 >= -.02)
        zz = w0 * z[0] + w1 * z[1] + w2 * z[2]
        ys, xs = gy[inside], gx[inside]
        depth[ys, xs] = np.maximum(depth[ys, xs], zz[inside])
    q = (np.stack([pts @ side, pts @ up], -1) - lo) * scale
    own = pts @ light
    radius = softness * scale
    rings = [(0., 0.)] + [(radius * r * np.cos(a), radius * r * np.sin(a))
                          for r in (.5, 1) for a in np.linspace(0, 2 * np.pi, 8, endpoint=False)]
    hits = np.zeros(len(pts))
    for dx, dy in rings:
        x = np.clip(np.round(q[:, 0] + dx).astype(int), 0, res - 1)
        y = np.clip(np.round(q[:, 1] + dy).astype(int), 0, res - 1)
        # Caps can lie on or cut into the skin, so casters up to tolerance behind it still count.
        hits += depth[y, x] > own - tolerance
    # Surfaces facing away from this light are already in shade, so keep the mask off them.
    facing = smoothstep(-.1, .2, unit(values[cover][:, 3:], np.zeros((len(pts), 3))) @ light)
    mask = np.zeros((size, size, 1))
    mask[cover, 0] = hits / len(rings) * facing
    mask = dilate(mask, cover)[..., 0]
    return Image.fromarray(np.round(np.clip(mask, 0, 1) * 255).astype("uint8"), "L")
