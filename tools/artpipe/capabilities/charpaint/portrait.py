"""Register close-ups on separately named face solids, in head-camera pixels."""

import cv2 as cv
import numpy as np
from PIL import Image
from scipy.interpolate import RBFInterpolator

from .projection import SIZE, VIEWS, Surface, nearest, interpolate, camera
from .register import register


def bend(image, pairs):
    """Inverse thin-plate spline, evaluated on a four-pixel grid."""
    src, dst = np.asarray(pairs, float).transpose(1, 0, 2)
    if any(np.linalg.matrix_rank(points - points.mean(0)) < 2 for points in (src, dst)):
        raise ValueError("Spread the landmarks over the face, not along one line.")
    if (src >= image.shape[1::-1]).any():
        raise ValueError("A drawing landmark falls outside the close-up.")
    try:
        spline = RBFInterpolator(dst, src)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Use distinct landmarks spread over the face.") from exc
    grid = np.indices((SIZE, SIZE), dtype="f")[::-1].transpose(1, 2, 0)
    small = grid[::4, ::4]
    coords = spline(small.reshape(-1, 2)).reshape(small.shape).astype("f")
    mapping = cv.remap(
        coords, grid / 4, None, cv.INTER_CUBIC, borderMode=cv.BORDER_REPLICATE
    )
    return cv.remap(image, mapping, None, cv.INTER_LINEAR)


def family(image, region, role, main):
    """Borrow only from the same solid, including when replacing collar shadows."""
    rgb = image[:, :, :3].astype("f")
    valid = region & (image[:, :, 3] > 127)
    light = rgb.mean(2)
    if role in ("hair", "beard"):
        # Reject skin and dark garments even when both are close to neutral.
        valid &= np.ptp(rgb, axis=2) < (14 if role == "hair" else 24)
        valid &= light > main.mean() * (0.76 if role == "hair" else 0.53)
        rgb = np.clip(main + (light - main.mean())[:, :, None] * 0.85, 0, 255)
    elif role == "skin":
        valid &= (rgb[:, :, 0] > rgb[:, :, 2] + np.where(light > 195, 5, 13)) & (
            light > 35
        )
        valid &= ~((rgb[:, :, 1] - rgb[:, :, 2] > 55) & (light > 95))
    elif role == "cloth":
        valid &= (np.abs(light - main.mean()) < 46) & (np.ptp(rgb - main, axis=2) < 35)
    if not valid.any():
        return np.broadcast_to(main, (region.sum(), 3))
    distance = cv.distanceTransform((~valid).astype("uint8"), cv.DIST_L2, 3)[region]
    blend = np.clip((distance - 10) / 28, 0, 1)[:, None]
    colour = rgb[valid][nearest(valid)[region]]
    if role == "skin" and (~valid & region).any():
        # Avoid dragging an isolated dark brow or scar over a rejected patch.
        t = valid[region]
        smooth = tone(colour, region)
        colour[~t] = smooth[~t]
    return colour * (1 - blend) + main * blend


def tone(colours, mask):
    """Low frequencies inside just one solid. Never blur the background into it."""
    x, y, w, h = cv.boundingRect(mask.astype("uint8"))
    local = mask[y : y + h, x : x + w]
    values = np.zeros((h, w, 4), "f")
    values[local, :3] = colours
    values[local, 3] = 1
    blurred = cv.GaussianBlur(values, (0, 0), 9, borderType=cv.BORDER_CONSTANT)[local]
    return blurred[:, :3] / blurred[:, 3:]


def fringe(image, skin, strands, depth, width):
    """Feather the value on both sides without exchanging material colours."""
    if not skin.any() or not strands.any():
        return
    # Short strokes follow the dominant local strand direction in the drawing.
    grey = cv.cvtColor(image, cv.COLOR_RGB2GRAY)
    axes = cv.cornerEigenValsAndVecs(grey, 13, 3)[:, :, 4:6]
    grid = np.indices(skin.shape, dtype="f")[::-1].transpose(1, 2, 0)
    noise = np.random.default_rng(0).standard_normal(skin.shape, dtype=np.float32)
    stroke = sum(
        cv.remap(noise, grid + t * axes, None, cv.INTER_LINEAR) for t in range(-5, 6)
    )
    for region, other in ((skin, strands), (strands, skin)):
        dist = cv.distanceTransform((~other).astype("uint8"), cv.DIST_L2, 5)
        edge = region & (dist < width)
        if not edge.any():
            continue
        ids = nearest(other)[edge]
        near = abs(depth[edge] - depth[other][ids]) < 2 * width
        mix = np.clip(1 - dist[edge] / width + 0.11 * stroke[edge], 0, 1) * near
        delta = grey[other][ids] - grey[edge]
        image[edge] += (0.55 * mix * np.clip(delta, -85, 85))[:, None]


def eye(points, visible, iris):
    """The iris faces +Z and is centred in the exposed part of the sphere."""
    y, x = np.where(visible)
    rgb = np.full(points.shape, [242, 237, 219], "f")
    if not len(x):
        return rgb
    radius = max(1.0, min(np.ptp(x) * 0.32, np.ptp(y) * 0.64))
    u, v = (
        points[:, :2] @ np.diag([1, -1])
        + SIZE / 2
        - [(x.min() + x.max()) / 2, (y.min() + y.max()) / 2]
    ).T / radius
    r = np.hypot(u, v)
    rgb[r < 1.08] = [55, 38, 27]
    inner = r < 0.96
    rgb[inner] = iris * np.clip(1.15 - r[inner, None] * 0.34, 0.7, 1.1)
    rgb[np.hypot(u / 0.18, v / 0.86) < 1] = [21, 14, 12]
    rgb[np.hypot(u + 0.31, v + 0.28) < 0.16] = 255
    lid = np.full(SIZE, SIZE)
    np.minimum.at(lid, x, y)
    col = np.clip((points[:, 0] + SIZE / 2).astype(int), 0, SIZE - 1)
    rgb[SIZE / 2 - points[:, 1] < lid[col] + 0.2 * radius] = [43, 27, 21]
    return rgb


class Portrait:
    def __init__(self, step, resolve, parts, hints, dest):
        from .pieces import edges

        roles = step["head_parts"]
        self.roles = roles
        frame = np.vstack(
            [
                p.pos
                for p in parts
                if roles.get(p.name) not in (None, "cloth", "complexion")
            ]
        )
        self.surfaces = [Surface(p, frame=frame) for p in parts]
        self.views = {}

        def members(*kinds):
            return [j for j, p in enumerate(parts) if roles.get(p.name) in kinds]

        self.complexion = None
        for i, name in enumerate(VIEWS):
            a = 90 * i
            depth = np.full((SIZE, SIZE), -1e5, "f")
            owner = np.full(depth.shape, -1, np.int32)
            normal = np.zeros((*depth.shape, 3), "f")
            for j, s in enumerate(self.surfaces):
                z, mask, f, b = s.project(a)
                mask &= z > depth
                p = s.part
                normal[mask] = interpolate(p.normal, p.tris[f[mask]], b[mask])
                owner[mask], depth[mask] = j, z[mask]
            grey = np.clip(130 + (normal @ camera(a)) @ [-40.0, -60.0, 65.0], 60, 245)
            grey[owner < 0] = 235
            Image.fromarray(grey.astype("uint8")).save(dest / f"head-{name}.png")
            if name not in step.get("landmarks", {}):
                continue
            pairs = step["landmarks"][name]
            with Image.open(resolve(step["head_" + name])) as im:
                image = bend(np.asarray(im.convert("RGBA")), pairs)
            guide = edges(owner, depth, normal)
            ink = cv.Canny(cv.GaussianBlur(image[:, :, :3], (5, 5), 1), 35, 85)
            drawn = cv.GaussianBlur(ink.astype("f") / 255, (0, 0), 1.5)
            support = np.ones(depth.shape, "uint8")
            for _, target in pairs:
                cv.circle(support, tuple(np.rint(target).astype(int)), 24, 0, -1)
            image = register(
                image,
                None,
                np.isin(
                    owner,
                    [
                        j
                        for j, p in enumerate(parts)
                        if roles.get(p.name) not in (None, "cloth", "complexion")
                    ],
                ),
                cv.GaussianBlur(support.astype("f"), (0, 0), 8),
                edges=(guide, drawn),
            )
            out = np.zeros_like(normal)
            skin = np.isin(owner, members("skin"))
            strands = np.isin(owner, members("hair", "beard"))
            beard = np.isin(owner, members("beard"))
            shadow = None
            if skin.any() and self.complexion is None:
                sample = family(image, skin, "skin", hints[owner[skin][0]])
                self.complexion = np.median(sample, axis=0)
            broad = np.zeros_like(out)
            for j, p in enumerate(parts):
                role = roles.get(p.name)
                if role and role != "eye" and (owner == j).any():
                    mask = owner == j
                    if role == "complexion":
                        base = (
                            self.complexion if self.complexion is not None else hints[j]
                        )
                        sample = family(image, mask, "skin", base)
                        # A soft cast shadow below the jaw, falling away down the neck.
                        if shadow is None:
                            row = np.arange(SIZE)[:, None]
                            above = np.maximum.accumulate(
                                np.where(skin | beard, row, -SIZE), axis=0
                            )
                            shadow = cv.GaussianBlur(
                                np.exp((above - row) / 75).astype("f"), (0, 0), 12
                            )
                        relief = 0.65 * sample.mean(1) + 0.35 * tone(
                            sample.astype("f"), mask
                        ).mean(1)
                        out[mask] = (
                            base * (1 - 0.32 * shadow[mask, None])
                            + np.clip(relief - np.median(relief), -36, 36)[:, None]
                            * 0.5
                        )
                    else:
                        out[mask] = family(image, mask, role, hints[j])
            # A drawing may put the ear or the neck on the adjacent face
            # surface. Suppress its duplicate contour close to that join.
            secondary = np.isin(owner, members("complexion"))
            if secondary.any() and skin.any():
                gap = cv.distanceTransform((~secondary).astype("uint8"), cv.DIST_L2, 5)
                rim = skin & (gap < 45)
                influence = np.clip((45 - gap[rim]) / 28, 0, 1)[:, None]
                out[rim] += influence * (self.complexion * 0.86 - out[rim])
            fringe(out, skin, strands, depth, SIZE * 0.023)
            for j in members("skin", "hair", "beard", "drawing", "cloth", "complexion"):
                mask = owner == j
                if mask.any():
                    broad[mask] = tone(out[mask], mask)
            self.views[a] = depth, owner, out, broad

    def paint(self, i, tri, bary, normals, main):
        s = self.surfaces[i]
        role = self.roles[s.part.name]
        points = interpolate(s.points, tri, bary)

        if role == "complexion" and self.complexion is not None:
            main = self.complexion
        rgb = np.broadcast_to(main, points.shape).copy()
        weights = np.zeros(len(points), "f")
        accum = np.zeros_like(rgb)
        best = np.zeros_like(weights)
        detail = np.zeros_like(rgb)
        front = np.zeros_like(weights)
        for angle, (depth, owner, image, broad) in self.views.items():
            basis = camera(angle)
            u, v, d = (points @ basis).T
            x, y = [np.clip((a + SIZE / 2).astype(int), 0, SIZE - 1) for a in (u, v)]
            facing = normals @ basis[:, 2]
            valid = (
                (abs(u) < SIZE / 2)
                & (abs(v) < SIZE / 2)
                & (owner[y, x] == i)
                & (np.abs(d - depth[y, x]) < 1.6 / np.maximum(0.2, facing))
            )
            w = np.where(valid, np.clip(facing, 0, 1) ** 5, 0)
            if angle == 0 and role == "skin":
                w += valid * 1.5 * np.clip((facing - 0.08) / 0.5, 0, 1)
            weights += w
            accum += broad[y, x] * w[:, None]
            # Keep fine marks in one camera even when two views share the tone.
            score = w.copy()
            if role == "skin" and angle == 0:
                front = np.where(valid, facing, 0)
                score[front > 0.28] = 3
            use = score > best
            best[use] = score[use]
            detail[use] = image[y[use], x[use]] - broad[y[use], x[use]]
        if role == "skin":
            # Fade the selected residual down to zero at the camera change.
            # Both broad tones still meet there, never both ink lines.
            detail *= np.clip(abs(front - 0.28) / 0.22, 0, 1)[:, None]
        if role == "eye" and 0 in self.views:
            eyes = eye(points, self.views[0][1] == i, main)
            eyes[normals[:, 2] < 0] = [242, 237, 219]
            return eyes, weights
        prior = 0.08 if role == "hair" else 0.018
        rgb = (accum + detail * weights[:, None] + rgb * prior) / (
            weights[:, None] + prior
        )
        return rgb, weights
