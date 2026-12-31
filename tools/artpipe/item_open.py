"""Opposite-view checks for open footwear in upright, +Z forward coordinates."""

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

from capabilities.objectviews.run import MIRROR, mirrored
from capabilities.retexture.raster import fill


def repair_instep(mesh, left, right, n=256):
    """Compare the *near* half of each profile. The far wall hides slits in a silhouette."""
    import trimesh
    from PIL import Image

    masks = []
    for im in (left, right):
        alpha = im.getchannel("A").point(lambda a: 255 if a > 127 else 0)
        if not alpha.getbbox():
            return mesh, dict(reason="empty side drawing")
        masks.append(np.array(alpha.crop(alpha.getbbox())) > 0)
    match = mirrored(*masks)
    report = dict(mirror=match)
    if match < MIRROR:
        return mesh, report
    targets = []
    for mask in (masks[0][:, ::-1], masks[1]):
        outline = np.asarray(Image.fromarray(mask).resize((n, n)))
        targets.append(1 - outline.argmax(0) / n)
    targets = np.array(targets)
    peak = int(np.argmax(gaussian_filter1d(targets.mean(0), n * 0.012)))
    v = (mesh.vertices - mesh.bounds[0]) / mesh.extents
    xy = v[:, [2, 0]] * (n - 1)
    faces, _, _, depth = fill(xy[mesh.faces], (n, n), -v[mesh.faces, 1])
    top = np.where(faces >= 0, -depth, 0)
    actual = np.stack([top[n // 2 :].max(0), top[: n // 2].max(0)])
    errors = gaussian_filter1d(targets - actual, n * 0.012, axis=1)
    zone = (np.arange(n) >= peak) & (targets.min(0) > 0.35)
    faults = (errors > 0.14) & (errors[::-1] < 0.08) & zone
    count = faults.sum(1)
    report.update(missing=count.tolist(), peak=peak)
    if count.min() or count.max() < n * 0.035:
        return mesh, report
    bad = int(count.argmax())
    report["replaced"] = ("090", "270")[bad]
    # Orient the sound half to negative X. Let the cut follow the intact
    # instep ridge where the open slot runs past the original mid-plane.
    if bad:
        top = top[::-1]
    hi = top[: n // 2].max(0)
    ridge = n // 2 - 1 - np.argmax(top[: n // 2][::-1] >= hi - 0.035, axis=0)
    shift = np.where(
        zone & (np.arange(n) < n * 0.85) & (top[n // 2] < hi - 0.12),
        0.5 - ridge / n + 0.025,
        0,
    )
    shift = gaussian_filter1d(maximum_filter1d(shift, int(n * 0.035)), n * 0.015)
    work = mesh.subdivide()
    center = mesh.bounds.mean(0)[0]
    x = (work.vertices[:, 0] - center) / mesh.extents[0] * (1 if not bad else -1)
    z = (work.vertices[:, 2] - mesh.bounds[0, 2]) / mesh.extents[2]
    delta = np.interp(z, np.arange(n) / (n - 1), shift)
    work.vertices[:, 0] = (
        x
        + delta
        * np.clip(
            (work.vertices[:, 1] - mesh.bounds[0, 1]) / mesh.extents[1] * 4 - 1, 0, 1
        )
        * np.clip((x + 0.58) / 0.25, 0, 1)
    ) * mesh.extents[0]
    if bad:
        work.invert()
    pts, tri, _ = trimesh.intersections.slice_faces_plane(
        work.vertices, work.faces, np.array([-1.0, 0, 0]), np.zeros(3)
    )
    half = trimesh.Trimesh(pts, tri)
    other = half.copy()
    other.apply_transform(np.diag([-1, 1, 1, 1]))
    out = trimesh.util.concatenate((half, other))
    out.merge_vertices()
    out.remove_unreferenced_vertices()
    out.vertices[:, 0] += center
    trimesh.smoothing.filter_taubin(out, lamb=0.6, nu=0.42, iterations=16)
    # Round only the join. The tip at the front stays sharp.
    rel = (out.vertices - out.bounds[0]) / out.extents
    near = np.clip(1 - abs(rel[:, 0] - 0.5) / 0.16, 0, 1) * np.clip(
        (0.83 - rel[:, 2]) / 0.16, 0, 1
    )
    adj = trimesh.smoothing.laplacian_calculation(out)
    for _ in range(28):
        out.vertices += 0.58 * near[:, None] * (adj @ out.vertices - out.vertices)
    if not out.is_volume or out.body_count != 1:
        raise ValueError("Reflection failed to form one closed shoe")
    return out, report


def paint_open(mesh, drawings, engraved=False):
    """Project four upright views. Side profiles bound the visible outside at the near lip."""
    from scipy.ndimage import binary_erosion, distance_transform_edt, map_coordinates

    directions = np.array([[0, 0, 1], [1, 0, 0], [0, 0, -1], [-1, 0, 0]])
    rel = (mesh.vertices - mesh.bounds[0]) / mesh.extents
    h = rel[:, 1]
    masks = []
    samples = []
    for i, im in enumerate(drawings):
        pixels = np.asarray(im.crop(im.getbbox()))
        valid = binary_erosion(pixels[:, :, 3] > 127, iterations=2)
        nearest = distance_transform_edt(
            ~valid, return_indices=True, return_distances=False
        )
        u = (rel - 0.5) @ directions[(i + 1) % 4] + 0.5
        pts = np.stack([(1 - h) * (len(pixels) - 1), u * (pixels.shape[1] - 1)])
        # Do not stretch the outline at a grazing angle across the instep.
        if i in (1, 3):
            edge = valid.argmax(0)[pts[1].astype(int)]
            inset = np.clip(1 - abs(rel[:, 0] - 0.5) * 3, 0, 1)
            pts[0] = np.maximum(pts[0], edge + inset * 0.085 * len(pixels))
        elif engraved and i == 0:
            pts[0] = np.maximum(pts[0], (0.31 + 0.48 * (1 - h)) * len(pixels))
        samples.append(
            np.stack(
                [
                    map_coordinates(c, pts, order=1, mode="nearest")
                    for c in pixels[tuple(nearest)][:, :, :3].transpose(2, 0, 1)
                ],
                1,
            )
        )
        masks.append(valid)
    # From the profile trough to the rim the opposite camera sees lining.
    # Find the trough on the high part, excluding toe and empty columns.
    lips = []
    for mask in (masks[1][:, ::-1], masks[3]):
        top = 1 - mask.argmax(0) / len(mask)
        lips.append(np.percentile(top[int(0.10 * len(top)) : int(0.42 * len(top))], 10))
    lip = min(0.87, np.mean(lips))
    radial = (rel - 0.5) @ directions.T
    dot = mesh.vertex_normals @ directions.T
    inside = (dot * radial).sum(1) < -0.12
    from trimesh.smoothing import laplacian_calculation

    adj = laplacian_calculation(mesh)
    for _ in range(9):
        dot = (dot + adj @ dot) * 0.5
    weight = np.maximum(0, dot) ** 3
    weight[:, [1, 3]] += 0.035
    weight[:, [0, 2]] *= np.clip((lip - h[:, None]) / 0.10, 0, 1)
    # Side projections alone preserve the bottom edge where the end-on
    # views also show the underside of a rising toe.
    weight[:, [0, 2]] *= np.clip((h[:, None] - 0.13) / 0.12, 0, 1)
    # Share broad lighting with adjacent sides, leaving high-frequency detail.
    if not engraved:
        side = samples[1] * (rel[:, 0:1]) + samples[3] * (1 - rel[:, 0:1])
        for i in (0, 2):
            diff = samples[i].astype(float) - side
            for _ in range(48):
                diff = adj @ diff
            samples[i] = np.clip(samples[i] - 0.88 * diff, 0, 255)
        weight[:, [0, 2]] *= np.clip((lip - h[:, None]) / 0.30, 0, 1) ** 2
    else:
        # The engraved centre line and transverse toe seam face forward.
        toe = np.clip((rel[:, 2] - 0.40) / 0.12, 0, 1)
        centre = np.clip((0.24 - abs(rel[:, 0] - 0.5)) / 0.11, 0, 1)
        weight[:, 0] += toe * (0.08 + centre * 4)
        weight[:, 1] += np.maximum(0, rel[:, 0] - 0.5)
        weight[:, 3] += np.maximum(0, 0.5 - rel[:, 0])
    outer = (np.array(samples).transpose(1, 0, 2) * weight[:, :, None]).sum(
        1
    ) / weight.sum(1)[:, None]
    inner = []
    for im in drawings[::2]:
        a = np.asarray(im.crop(im.getbbox()))
        y, x = np.indices(a.shape[:2]) / np.array(a.shape[:2])[:, None, None]
        inner.extend(
            a[(a[:, :, 3] > 127) & (y < (1 - lip) * 0.6) & (abs(x - 0.5) < 0.12), :3]
        )
    if len(inner):
        outer[inside & (h > lip * 0.7) & ((dot * radial).sum(1) < -0.18)] = np.median(
            inner, axis=0
        )
    return outer


def finish(surface, source, destination, *, engraved=False, smooth=False):
    """Build raw geometry and a texture from the same four straight drawings."""
    import json
    from pathlib import Path
    import trimesh
    from PIL import Image
    from capabilities.objectviews import run as views

    m = trimesh.load(surface, force="mesh")
    dest = Path(destination)
    dest.mkdir(exist_ok=False)
    step = {
        k: Path(source) / (a + ".png")
        for k, a in zip(views.VIEWS, ("000", "090", "180", "270"))
    }
    drawings = [Image.open(f).convert("RGBA") for f in step.values()]
    views.run(step, dest, str, None)
    m, report = repair_instep(m, drawings[1], drawings[3])
    if smooth:
        v = m.vertices.copy()
        adj = trimesh.smoothing.laplacian_calculation(m)
        amount = (
            0.55
            * np.clip(
                (0.88 - (v[:, 1] - m.bounds[0, 1]) / m.extents[1]) / 0.30, 0.08, 1
            )[:, None]
        )
        for _ in range(21):
            v += amount * (adj @ v - v)
        m.vertices = (v - v.min(0)) / np.ptp(v, axis=0) * m.extents + m.bounds[0]
    m.export(dest / "surface.glb")
    data = json.loads((dest / "views.json").read_text())
    placement = json.loads((Path(source) / "placement.json").read_text())
    data.update(
        placement=placement,
        mirror_side=placement["side"],
        bounds=m.bounds.tolist(),
        frame="Raw units, +Y up, +Z front, +X subject left",
        repair=report,
        smooth=smooth,
        engraved=engraved,
    )
    (dest / "shape.json").write_text(json.dumps(data, indent=2))
    (dest / "mesh.json").write_text(
        json.dumps(
            dict(
                faces=len(m.faces),
                vertices=len(m.vertices),
                watertight=m.is_watertight,
                components=m.body_count,
            )
        )
    )
    if engraved:
        # Extra paint samples only. Keep the fitted surface unchanged.
        m = m.subdivide()
    rgb = paint_open(m, drawings, engraved)
    v = m.vertices
    # One padded triangle per tile keeps highlights from bleeding across seams.
    tiles = int(np.ceil(np.sqrt(len(m.faces))))
    size = tiles * 8
    atlas = np.zeros((size, size, 3), np.uint8)
    uv = np.zeros((len(m.faces), 3, 2))
    j = np.arange(len(m.faces))
    for y in range(8):
        for x in range(8):
            b = np.maximum(0, np.array([5 - x - y, x - 1, y - 1], float))
            atlas[j // tiles * 8 + y, j % tiles * 8 + x] = (b / b.sum()) @ rgb[m.faces]
    for k, (x, y) in enumerate([(1, 1), (4, 1), (1, 4)]):
        uv[:, k] = np.stack(
            [(j % tiles * 8 + x + 0.5) / size, 1 - (j // tiles * 8 + y + 0.5) / size], 1
        )
    idx = m.faces.ravel()
    inv = np.arange(len(idx))
    uv = uv.reshape(-1, 2)
    atlas = Image.fromarray(atlas)
    paint = trimesh.Trimesh(
        v[idx],
        inv.reshape(-1, 3),
        vertex_normals=m.vertex_normals[idx],
        visual=trimesh.visual.TextureVisuals(uv=uv, image=atlas),
        process=False,
    )
    paint.export(dest / "color.glb")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=finish.__doc__)
    for name in ("surface", "source", "destination"):
        parser.add_argument(name)
    parser.add_argument("--engraved", action="store_true")
    parser.add_argument("--smooth", action="store_true")
    finish(**vars(parser.parse_args()))
