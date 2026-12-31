"""Register four cutouts against orthographic depth, without using colour as a mask."""

import cv2 as cv
import numpy as np
from PIL import Image

from capabilities.retexture import raster

SIZE = 1024
VIEWS = ("front", "left", "back", "right")


def camera(angle):
    c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
    return np.array([[c, 0, s], [0, -1, 0], [-s, 0, c]], np.float32)


def nearest(mask):
    _, ids = cv.distanceTransformWithLabels(
        (~mask).astype("uint8"), cv.DIST_L2, 5, labelType=cv.DIST_LABEL_PIXEL
    )
    return ids - 1


def align(path, goal, *, with_support=False):
    with Image.open(path) as source:
        rgba = np.asarray(source.convert("RGBA"))
    mask = rgba[:, :, 3] > 127

    def bounds(m):
        x, y, w, h = cv.boundingRect(m.astype("uint8"))
        if min(w, h) < 4:
            raise ValueError(
                f"{path}: empty or tiny figure or projection. Check the cutout and camera."
            )
        return np.array([x, y]), np.array([w - 1, h - 1])

    if mask.all():
        raise ValueError(
            f"{path}: cut out the figure on a transparent background first"
        )
    offset, span = bounds(mask)
    origin, size = bounds(goal)
    grid = np.indices(goal.shape, dtype="f")[::-1].transpose(1, 2, 0).copy()

    def sample(displacement):
        coords = ((grid + displacement - origin) * span / size + offset).astype("f")
        return cv.remap(rgba, coords, None, cv.INTER_LINEAR)

    def field(m):
        def dist(k):
            return cv.distanceTransform(k.astype("uint8"), cv.DIST_L2, 5)

        return dist(m) - dist(~m)

    flow = np.zeros_like(grid)
    old = field(sample(flow)[:, :, 3] > 127)
    dst = field(goal)
    # Match signed distances to silhouettes from coarse to fine.
    for sigma in (13, 6, 3):

        def blur(x, s=sigma):
            return cv.GaussianBlur(x, (0, 0), s)

        source = blur(old)
        gradient = np.dstack(np.gradient(source)[::-1])
        target = blur(dst)
        for _ in range(3):
            g = cv.remap(gradient, grid + flow, None, cv.INTER_LINEAR)
            delta = (target - cv.remap(source, grid + flow, None, cv.INTER_LINEAR)) / (
                (g * g).sum(2) + 0.22
            )
            flow += blur(g * np.clip(delta, -sigma, sigma)[:, :, None])
            flow = blur(flow, sigma * 0.4)
    # The distance to the outline is ambiguous inside a broad shape such as a cape.
    # Taper the silhouette warp away from its boundary.
    radius = size[1] * 0.023
    # Narrow shapes are well located by their two outlines. Extend that fit
    # across the width of a limb without letting it pull a broad torso.
    width = max(1, round(radius))
    local = cv.dilate(
        dst, cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * width + 1,) * 2)
    )
    broad = np.clip(
        (cv.GaussianBlur(local, (0, 0), radius * 0.5) - radius * 1.85) / radius, 0, 1
    )
    taper = np.exp(-0.5 * (np.maximum(dst, 0) / radius) ** 2)
    limit = np.minimum(1, radius / np.maximum(1, np.linalg.norm(flow, axis=2)))
    flow *= (1 - broad * (1 - taper * limit))[:, :, None]
    aligned = sample(flow)
    inner = field(aligned[:, :, 3] > 127) > 3
    if not inner.any():
        raise ValueError(
            f"{path}: no solid interior after fitting. Supply a larger cutout."
        )
    result = aligned[:, :, :3][inner][nearest(inner)]
    return (result, broad) if with_support else result


def erase_ink(image, depth, owner=None):
    """Replace dark foreground ink at a depth break with nearby interior colour."""
    fg = depth > -1e4
    jump = cv.dilate(depth, np.ones((3, 3), np.uint8)) - cv.erode(
        depth, np.ones((3, 3), np.uint8)
    )
    scale = depth.shape[0] / 1024
    width = max(1, round(2 * scale))
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * width + 1,) * 2)
    edge = cv.dilate((jump > 10 * scale).astype("uint8"), kernel) > 0
    interior = fg & ~edge
    if not interior.any():
        return image
    _, index = cv.distanceTransformWithLabels(
        (~interior).astype("uint8"), cv.DIST_L2, 5, labelType=cv.DIST_LABEL_PIXEL
    )
    near = image[interior][index - 1]
    # Dark areas such as hair and boots are retained if they continue inwards.
    ink = edge & fg & (image.mean(2) + 18 < near.mean(2))
    if owner is not None:
        ink &= owner == owner[interior][index - 1]
    return np.where(ink[..., None], near, image)


def interpolate(values, tri, bary):
    return sum(values[ids] * w[:, None] for ids, w in zip(tri.T, bary.T))


class Surface:
    def __init__(self, part, other=None, *, frame=None):
        pos = part.pos if other is None else np.vstack([part.pos, other.pos])
        if frame is not None:
            pos = frame
        center = (pos.max(0) + pos.min(0)) / 2
        p = pos - center
        span = max(np.ptp(p[:, 1]), np.max(np.linalg.norm(p[:, [0, 2]], axis=1)) * 2)
        if not np.isfinite(span) or span <= 0:
            raise ValueError("The mesh needs a non-empty figure")
        self.points = ((part.pos - center) * (0.90 * SIZE / span)).astype("f")
        self.part = part

    def project(self, angle, size=SIZE, offset=0):
        xyz = (self.points + offset * self.part.normal) @ camera(angle) * (size / SIZE)
        tri = xyz[self.part.tris]
        face, bary, _, near = raster.fill(
            tri[:, :, :2] + size / 2, (size, size), -tri[:, :, 2]
        )
        mask = face >= 0
        depth = np.where(mask, -near, -1e5).astype("f")
        return depth, mask, face, bary

    def texels(self, shape):
        face, bary, hits = raster.fill(
            self.part.uv[self.part.tris] * shape[::-1], shape[::-1]
        )
        mask = face >= 0
        if not mask.any() or (hits > 1).sum() > 0.02 * mask.sum():
            raise ValueError(
                "Empty or overlapping UVs. Unwrap the figure with separate islands first."
            )
        tri = self.part.tris[face[mask]]
        return (
            mask,
            interpolate(self.points, tri, bary[mask]),
            interpolate(self.part.normal, tri, bary[mask]),
        )

    def layer(self, angle, texture, image, z):
        depth, mask, face, bary = self.project(angle, 512)
        mask &= depth > z
        self.draw(texture, image, mask, face, bary)
        z[mask] = depth[mask]

    def draw(self, texture, image, mask, face, bary):
        if self.part.moved:
            corners = self.part.corner_uv[face[mask]]
            uv = np.einsum("ijk,ij->ik", corners, bary[mask])
        else:
            uv = interpolate(self.part.uv, self.part.tris[face[mask]], bary[mask])
        xy = np.minimum(
            (uv[:, ::-1] * texture.shape[:2]).astype(int),
            np.array(texture.shape[:2]) - 1,
        )
        image[mask] = texture[tuple(xy.T)]

    def previews(self, texture, outline, extra=None, *, others=()):
        rows = []
        for start in (0, 22):
            row = []
            for angle in range(start, 360, 45):
                image = np.full((512, 512, 3), 235, np.uint8)
                z = np.full((512, 512), -1e5, "f")
                layers = [(self, texture), *others]
                if extra:
                    layers.append(extra)
                for surface, colour in layers:
                    surface.layer(angle, colour, image, z)
                if outline:
                    mask = z > -1e4
                    hit = np.logical_or.reduce(
                        [surface.project(angle, 512, 2.6)[1] for surface, _ in layers]
                    )
                    image[hit & ~mask] = 25
                    for axis in (0, 1):
                        crease = (
                            mask
                            & np.roll(mask, 1, axis)
                            & (np.abs(z - np.roll(z, 1, axis)) > 6)
                        )
                        image[crease] = (image[crease] * 0.45).astype("uint8")
                row.append(image)
            rows.append(np.hstack(row))
        return np.vstack(rows)
