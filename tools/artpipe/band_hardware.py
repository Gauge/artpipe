"""Sample metal on the drawing and close paired buckle bars along the carrier."""

import cv2 as cv
import numpy as np
import trimesh
from PIL import Image


def steel(image, region):
    # Exclude the leather between the bars, retain the shadow on the steel.
    samples = image[region]
    neutral = np.ptp(samples, axis=1) <= 0.2 * samples.max(axis=1)
    if neutral.sum() < 6:
        return None
    samples = samples[neutral].reshape(-1, 1, 3)
    lab = cv.cvtColor(samples.astype("float32") / 255, cv.COLOR_RGB2Lab)[:, 0]
    target = np.median(lab, axis=0)
    upper = lab[:, 0] >= np.percentile(lab[:, 0], 75)
    target[0] = (target[0] + lab[upper, 0].mean()) / 2
    return (
        np.rint(cv.cvtColor(target[None, None], cv.COLOR_Lab2RGB)[0, 0] * 255)
        .astype(int)
        .tolist()
    )


def metal_texture(rgb, shade):
    return Image.fromarray(
        np.clip(shade[..., None] * np.asarray(rgb), 0, 255).astype("uint8")
    )


def buckle(bars, colour):
    """Follow the measured bar centres and connect their ends at each side."""
    ends = []
    for mesh, _, _, _ in bars:
        p = mesh.vertices
        _, _, axes = np.linalg.svd(p - p.mean(0), full_matrices=False)
        across = axes[0]
        if ends and (ends[0][1] - ends[0][0]) @ across < 0:
            across = -across
        half = np.ptp(p @ across) * 0.41
        ends.append(p.mean(0) + np.array([[-half], [half]]) * across)
    a, b = ends
    width = np.linalg.norm(a[1] - a[0])
    distance = np.linalg.norm(a.mean(0) - b.mean(0))
    if not 0.6 * width < distance < 3 * width:
        return
    outward = np.cross(a[1] - a[0], b.mean(0) - a.mean(0))
    outward /= max(1.0e-8, np.linalg.norm(outward))
    if outward[2] > 0:
        outward = -outward
    # The pin sits on the middle of the leather. The rails sit beside it.
    for i, (left, right) in enumerate([*zip(a, b), (a.mean(0), b.mean(0))]):
        pin = i == 2
        radius = min(0.0023, width * 0.061)
        shift = outward * (0.006 if pin else 0.003)
        if pin:
            right = left + 0.68 * (right - left)
        link = trimesh.creation.cylinder(
            radius=radius, segment=np.array([left, right]) + shift, sections=16
        )
        light = np.clip(link.vertex_normals @ outward, 0, 1)
        uv = np.column_stack([light, np.full_like(light, 0.5)])
        ramp = np.tile(np.linspace(0.32, 1.26, 32), (8, 1))
        yield link, uv, metal_texture(colour, ramp), True


def field(image, sites, width_px):
    """Sample the leather between the bars and look for continuous metal side rails."""
    a, b = sorted(sites, key=lambda pt: pt[1])
    along = b - a
    across = along[::-1] * [1, -1] / np.linalg.norm(along)
    sample = (
        a
        + np.linspace(0.05, 0.95, 96)[:, None, None] * along
        + np.linspace(-0.5, 0.5, 64)[None, :, None] * width_px * across
    )
    patch = cv.remap(image, np.float32(sample), None, cv.INTER_LINEAR)
    metal = (np.ptp(patch, axis=2) <= 0.18 * patch.max(axis=2)) & (
        patch.mean(2) > patch.mean() + 12
    )
    closed = all(
        edge.mean(0).max() > 0.75 for edge in (metal[18:-18, :9], metal[18:-18, -9:])
    )
    return patch, bool(closed)


def flap(part, bars, patch, camera, sites):
    """Unroll the observed fold into the existing UV strip, without repeating it."""
    from band_surface import project

    mesh, uv, picture, metal = part
    rail = mesh.vertices.reshape(-1, 28, 3)[:, 14:]
    coords = uv.reshape(-1, 28, 2)[:, 14:]
    indices = [
        np.argmin(np.linalg.norm(rail.mean(1) - bar[0].vertices.mean(0), axis=1))
        for bar in bars
    ]
    if sites[1][1] < sites[0][1]:
        indices.reverse()
    if indices[0] == indices[1]:
        return part
    u = coords[indices, 0, 0]
    edge = project(rail[indices[0], [0, -1]], camera, "180")[0]
    if (edge[1, 0] - edge[0, 0]) * (
        coords[indices[0], -1, 1] - coords[indices[0], 0, 1]
    ) > 0:
        patch = patch[:, ::-1]
    tex = np.array(picture)
    pos = (np.linspace(0.0, 1.0, tex.shape[1]) - u[0]) / (u[1] - u[0])
    hit = (pos >= 0) & (pos <= 1)
    if hit.sum() < 3:
        return part
    region = cv.resize(
        patch.transpose(1, 0, 2),
        (int(hit.sum()), len(tex)),
        interpolation=cv.INTER_CUBIC,
    )
    tex[:, hit] = region if u[0] < u[1] else region[:, ::-1]
    return mesh, uv, Image.fromarray(tex), metal


def clasp(bar, patch, camera, descent):
    """Show the irregular underside of a clasp from the measured transverse profile."""
    from band_surface import project

    mesh, uv, image, metal = bar
    xy = project(mesh.vertices, camera, "180")[0]
    direction = descent / np.linalg.norm(descent)
    transverse = direction[::-1] * [1, -1]
    along = (xy - xy.mean(0)) @ direction
    across = (xy - xy.mean(0)) @ transverse
    if np.dot(across, uv[:, 1] - 0.5) > 0:
        patch = patch[:, ::-1]
    if np.dot(along, uv[:, 0] - 0.5) < 0:
        patch = patch[::-1]
    tex = np.array(image)
    side = slice(-10, None) if np.dot(along, uv[:, 0] - 0.5) >= 0 else slice(0, 10)
    row = patch[:10] if side.start else patch[-10:]
    tex[:, side] = row.transpose(1, 0, 2)
    return mesh, uv, Image.fromarray(tex), metal
