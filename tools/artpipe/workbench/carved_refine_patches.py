"""Match calibrated image patches against the candidate surface."""

import cv2
import numpy as np
from PIL import Image
from depth_map import eight_bit
from scipy.spatial import cKDTree

from capabilities.retexture import mesh as mat, raster
from workbench import carved_evidence as evidence, carved_mesh
from workbench.carved_refine_geometry import vertex_normals
from workbench.sheet_render import sun_for

cv2.setNumThreads(1)


def shader_setup(v, recipe, p, t, n, size):
    cam = v.camera
    w, h = cam.size
    scale = min(1.0, size / max(w, h))
    w, h = int(round(w * scale)), int(round(h * scale))
    s = np.array([w, h]) / cam.size
    with Image.open(v.path) as image:
        rgba = cv2.resize(
            np.array(eight_bit(image).convert("RGBA")), (w, h), interpolation=cv2.INTER_AREA
        )
    mask = (rgba[..., 3] > 249).astype("u1")
    if v.mask is not None:
        mask *= cv2.resize(
            (v.mask == 255).astype("u1"), (w, h), interpolation=cv2.INTER_NEAREST
        )
    mask = cv2.erode(mask, np.ones((7, 7), "u1"))
    rgb = np.log(
        np.maximum(mat.to_linear(rgba[..., :3].astype(np.float32) / 255.0), 0.009)
    ).astype("f4")
    grey = (rgb @ [0.2126, 0.7152, 0.0722]).astype("f4")
    pigment = rgb - rgb.mean(axis=2, keepdims=True)
    xy, z = cam.project(p)
    face, bary, _, near = raster.fill((xy * s)[t], (w, h), z[t])
    tangent = n[t[face.clip(0)]]
    surf = mat.unit((tangent * bary[..., None]).sum(2))
    return {
        "view": v,
        "size": (w, h),
        "s": s,
        "grey": grey,
        "rgb": rgb,
        "pigment": pigment,
        "mask": mask,
        "depth": near.astype("f4"),
        "surface": surf,
        "face": face,
        "sun": np.array(sun_for(recipe, v.role))
        @ np.stack((cam.right, cam.up, cam.back)),
    }


def resample(image, px, fill=0.0, nearest=False):
    shape = px.shape[:-1]
    f = px.reshape(-1, 2).astype("f4") - 0.5
    # OpenCV remap needs row and column limits below 32767.
    out = []
    for i in range(0, len(f), 28000):
        q = f[i : i + 28000]
        m = q[:, None, :].copy()
        sample = cv2.remap(
            image,
            m,
            None,
            cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=fill,
        )
        out.append(np.squeeze(sample, axis=1))
    return np.concatenate(out, axis=0).reshape(*shape, *image.shape[2:])


def patches(source, pixels, position, n):
    cam = source["view"].camera
    scale = source["s"]
    pattern = np.array([(x, y) for x in (-3.0, 0.0, 3.0) for y in (-3.0, 0.0, 3.0)])
    x, y = (pattern / scale).T / cam.scale
    along = x[:, None] * cam.right - y[:, None] * cam.up
    viewdot = n @ cam.back
    correction = (n @ along.T) / np.maximum(viewdot[:, None], 0.15)
    xyz = position[:, None, :] + along[None] - correction[..., None] * cam.back
    locations = pixels[:, None, :] + pattern
    source_patch = resample(source["grey"], locations)
    pigment, pigment_power = chromatic_patch(source["pigment"], locations)
    shade = resample(source["rgb"], pixels)
    patch = source_patch - source_patch.mean(1, keepdims=True)
    root = np.linalg.norm(patch, axis=1)
    return xyz, patch, root, shade, pigment, pigment_power


def chromatic_patch(image, locations):
    """Local log-chromaticity variation survives scalar brightness changes."""
    value = resample(image, locations)
    value -= value.mean(axis=-2, keepdims=True)
    return value, np.sqrt(np.sum(value * value, axis=(-2, -1)))


def matching(source, peers, max_offset, step, recipe):
    cam = source["view"].camera
    select = (
        (source["mask"] > 0)
        & np.isfinite(source["depth"])
        & ((source["surface"] @ cam.back) > 0.28)
    )
    stride = int(max(4, min(source["mask"].shape) * 0.016))
    yy, xx = np.nonzero(select[::stride, ::stride])
    yy *= stride
    xx *= stride
    candidates = []
    sky = float(recipe["environment"]["strength"])
    light = float(recipe["sun"]["strength_watts_per_square_metre"]) / np.pi
    d = np.arange(-0.35 * max_offset, max_offset + step * 0.1, step)
    for i in range(0, len(yy), 80):
        y, x = yy[i : i + 80], xx[i : i + 80]
        px = np.column_stack((x, y)) + 0.5
        ray, _ = cam.rays(px / source["s"])
        at = ray - (source["depth"][y, x] + ray @ cam.back)[:, None] * cam.back
        normal = source["surface"][y, x]
        xyz, texture, norm, base, pigment, pigment_power = patches(
            source, px, at, normal
        )
        if not len(xyz):
            continue
        if (norm > 0.033).sum() < 1:
            continue
        xyz = xyz[:, None, :, :] - d[None, :, None, None] * cam.back
        shading = sky + light * np.maximum(normal @ source["sun"], 0.0)
        signature = base - np.log(shading[:, None])
        strengths = []
        targets = []
        for target in peers:
            b = target["view"].camera
            facing = normal @ b.back
            if (facing >= 0.23).sum() == 0:
                continue
            uv, z = b.project(xyz)
            uv *= target["s"]
            middle = uv[:, :, 4]
            middle_z = z[:, :, 4]
            at_target = resample(target["depth"], middle, fill=np.inf, nearest=True)
            usable = (facing >= 0.23)[:, None] & (
                resample(target["mask"], middle, nearest=True) > 0
            )
            usable &= (middle_z - at_target < 1.20 * max_offset) & (
                middle_z - at_target > -0.28 * max_offset
            )
            pattern = resample(target["grey"], uv)
            pattern -= pattern.mean(2, keepdims=True)
            power = np.linalg.norm(pattern, axis=2)
            corr = (texture[:, None, :] * pattern).sum(2) / np.maximum(
                norm[:, None] * power, 1e-7
            )
            colour_patch, colour_power = chromatic_patch(target["pigment"], uv)
            colour_corr = np.sum(pigment[:, None] * colour_patch, axis=(2, 3))
            colour_corr /= np.maximum(pigment_power[:, None] * colour_power, 1e-7)
            probe = resample(target["rgb"], middle) - np.log(
                (sky + light * np.maximum(normal @ target["sun"], 0))[:, None, None]
            )
            # Recorded illumination helps compare colour; texture agreement and uniqueness remain essential.
            err = np.abs(probe - signature[:, None]).mean(2)
            chrom = (
                probe
                - probe.mean(2, keepdims=True)
                - signature[:, None]
                + signature.mean(1)[:, None, None]
            )
            score = corr - 0.16 * np.minimum(err, 0.7) - 0.2 * np.abs(chrom).mean(2)
            score = np.where(
                usable
                & (power > 0.032)
                & (norm > 0.033)[:, None]
                & (pigment_power[:, None] > 0.014)
                & (colour_power > 0.012)
                & (colour_corr > 0.18),
                score,
                -1.0,
            )
            strengths.append(score)
            targets.append((target, middle))
        if not strengths:
            continue
        score = np.stack(strengths)
        num, k = score.shape[:2]
        for row in range(k):
            s = score[:, row]
            n = normal[row]
            # Prefer depth confirmed by another independent target when possible.
            best = np.sort(s, axis=0)
            combined = best[-1] + (0.42 * np.maximum(0, best[-2]) if num > 1 else 0.0)
            idx = combined.argmax()
            outside = np.abs(d - d[idx]) > max(2.1 * step, 0.9)
            best_match = s[:, idx].argmax()
            confidence = combined[idx] - combined[outside].max()
            picked = best[-1, idx]
            second = best[-2, idx] if num > 1 else -1
            if (
                idx in (0, len(d) - 1)
                or picked < 0.69
                or confidence < 0.095
                or (second < 0.56 and picked < 0.88)
            ):
                continue
            dest, pix = targets[best_match]
            a_px = px[row] / source["s"]
            b_px = pix[row, idx] / dest["s"]
            a0, a1 = cam.rays(a_px)
            b0, b1 = dest["view"].camera.rays(b_px)
            point = evidence.intersect(np.stack((a0, b0)), np.stack((a1, b1)))
            pixels = {
                source["view"].name: a_px.tolist(),
                dest["view"].name: b_px.tolist(),
            }
            candidates.append(
                (
                    float(confidence),
                    point,
                    float(d[idx]),
                    n,
                    pixels,
                    source["view"].name,
                )
            )
    return candidates


def propose(points, quads, views, recipe, max_offset, size=420):
    tri = carved_mesh.triangulate(points, quads)
    normal = vertex_normals(points, tri)
    bank = [
        shader_setup(v, recipe, points, tri, normal, size)
        for v in views
        if not v.camera.distance and not v.name.endswith("(low side)")
    ]
    results = []
    step = max(0.27, max_offset / 19)
    for a in bank:
        peers = [
            b
            for b in bank
            if a is not b
            and -0.18 < a["view"].camera.back @ b["view"].camera.back < 0.96
        ]
        part = matching(a, peers, max_offset, step, recipe)
        results.extend(part)
    if not results:
        return []
    xyz = np.array([a[1] for a in results])
    offsets = np.array([a[2] for a in results])
    nrm = np.array([a[3] for a in results])
    tree = cKDTree(xyz)
    retained = []
    spacing = np.ptp(points, axis=0).max() * 0.018
    hull = [v for v in views if v.mask is not None]
    allowed = np.maximum.reduce([v.measure(xyz, 0.65) for v in hull]) < max(0.6, step)
    for i in np.argsort([-a[0] for a in results]):
        if not allowed[i]:
            continue
        neighbors = np.array(tree.query_ball_point(xyz[i], 3.1 * spacing))
        local = neighbors[
            (nrm[neighbors] @ nrm[i] > 0.60)
            & (np.abs(offsets[neighbors] - offsets[i]) < max(0.43 * max_offset, 1.0))
        ]
        if len(local) < 3 or not any(results[j][-1] != results[i][-1] for j in local):
            continue
        if retained and np.linalg.norm(xyz[retained] - xyz[i], axis=1).min() < spacing:
            continue
        retained.append(i)
    return [
        {
            "name": f"patch_{j:04d}",
            "pixels": results[i][4],
            "travel_mm": results[i][2],
            "match_margin": results[i][0],
        }
        for j, i in enumerate(retained)
    ]
