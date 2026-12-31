"""Project drawings onto independently removable solids in a common camera."""

import cv2 as cv
import numpy as np
from PIL import Image
import spatial
from capabilities.retexture import mesh, raster
from capabilities.retexture.run import unwrap
from .projection import SIZE, VIEWS, Surface, align, erase_ink, interpolate, nearest
from .palette import observations, clusters
from .head import project_head
from . import blind
from .register import register


def layouts(model, dest, roles):
    """Reuse existing charts and pack missing charts in a separate shared atlas."""
    pictures = []
    groups = [[], [], []]
    for part in model.parts:
        if part.name in roles:
            groups[1 if roles[part.name] == "hair" else 2].append(part)
        elif part.uv is None:
            groups[0].append(part)
    for group, fresh in enumerate(groups):
        if not fresh:
            continue
        folder = dest if not group else dest / f"charts-{group}"
        folder.mkdir(exist_ok=True)
        size = 2432 if group else 2048
        corners = unwrap(fresh, folder, size)
        for part in fresh:
            part.corner_uv, corners = (
                corners[: len(part.tris)],
                corners[len(part.tris) :],
            )
            part.moved = True
            part.atlas = len(pictures)
        pictures.append(np.zeros((size, size, 3), np.uint8))
    for part in model.parts:
        if part.moved:
            continue
        if not np.all((part.uv >= 0) & (part.uv <= 1)):
            raise ValueError(
                f"{part.name}: supply separate UV islands in the unit square."
            )
        part.atlas = len(pictures)
        image, factor = mesh.picture(model, part.material)
        if image is None:
            image = np.full((1024, 1024, 3), 255, np.uint8)
        if max(image.shape) > 2432:
            raise ValueError(f"{part.name}: use textures up to 2432 pixels per side.")
        picture = image.copy()
        if not np.allclose(factor, 1):
            picture[:, :, :3] = np.rint(
                mesh.to_srgb(mesh.to_linear(image[:, :, :3] / 255) * factor) * 255
            )
        pictures.append(picture)
    return pictures


def edges(owner, depth, normals):
    kernel = np.ones((3, 3), np.uint8)

    def jump(image):
        return cv.dilate(image, kernel) - cv.erode(image, kernel)

    lines = (
        (jump(owner.astype("f")) > 0)
        | (jump(depth) > 10)
        | (np.linalg.norm(jump(normals), axis=2) > 0.55)
    )
    return cv.GaussianBlur(lines.astype("f"), (0, 0), 1.5)


def remove_foreign_ink(image, owner, hints):
    """Drop the contour of an occluder whose fill landed on another solid."""
    palette = np.array(
        [value if value is not None else [-1] * 3 for value in hints], "f"
    )
    expected = palette[owner]
    specified = (owner >= 0) & (expected[:, :, 0] >= 0)
    dark = image.max(2) < 65
    wrong = specified & ~dark & (np.ptp(image - expected, axis=2) > 54)
    # Ignore antialiasing and tiny details. Only suppress lines around a solid patch.
    core = cv.erode(wrong.astype("uint8"), np.ones((5, 5), "uint8"))
    near = cv.dilate(core, np.ones((17, 17), "uint8")) > 0
    erase = near & dark & specified
    image[erase] = expected[erase]


def views_of(step, resolve, surfaces, pictures, textured, hints):
    views, owners = {}, {}
    for i, name in enumerate(VIEWS):
        angle = i * 90
        depth = np.full((SIZE, SIZE), -1e5, "f")
        owner = np.full(depth.shape, -1, np.int32)
        normals = np.zeros((*depth.shape, 3), "f")
        source = np.zeros(normals.shape, np.uint8)
        for j, s in enumerate(surfaces):
            z, mask, face, bary = s.project(angle)
            mask &= z > depth
            part = s.part
            owner[mask] = j
            depth[mask] = z[mask]
            normals[mask] = interpolate(part.normal, part.tris[face[mask]], bary[mask])
            if textured[j]:
                s.draw(pictures[part.atlas][:, :, :3], source, mask, face, bary)
        mask = owner >= 0
        aligned, support = align(resolve(step[name]), mask, with_support=True)
        has_base = mask & np.asarray(textured)[owner]
        fitted = aligned.copy()
        if has_base.any():
            fitted[has_base] = register(aligned, source, has_base, support)[has_base]
        if (mask & ~has_base).any():
            guide = edges(owner, depth, normals)
            drawn = cv.Canny(cv.GaussianBlur(aligned, (5, 5), 1), 35, 85)
            drawn = cv.GaussianBlur(drawn.astype("f") / 255, (0, 0), 1.5)
            fitted_edges = register(aligned, None, mask, support, edges=(guide, drawn))
            fitted[~has_base] = fitted_edges[~has_base]
        if step.get("body") == "flat":
            remove_foreign_ink(fitted, owner, hints)
        views[angle] = depth, erase_ink(fitted, depth, owner)
        owners[angle] = owner
    return views, owners


def piece_colour(draw, weight, main, flat, ink):
    seen = weight > 0
    inferred = main is None
    if inferred:
        main = np.median(draw[weight >= weight.max() * 0.7], axis=0)
        # An unlabelled piece may carry several paints. Remove rare foreign
        # colours only if its directly visible core has one clear hue.
        delta = np.ptp(draw - main, axis=1)
        keep = seen.copy()
        if seen.any() and np.mean(delta[seen] < 42) > 0.85:
            keep &= delta < 75
    else:
        # Compare chroma separately from value so highlights are still possible.
        delta = draw - main
        keep = seen & (np.ptp(delta, axis=1) < 65)
        if np.ptp(main) > 65:
            keep &= np.ptp(draw, axis=1) > np.ptp(main) * 0.4
    result = np.broadcast_to(main, draw.shape).copy()
    if inferred and flat and keep.any():
        # A single solid can include several materials. Learn swatches locally.
        from scipy.spatial import cKDTree

        cv.setRNGSeed(190)
        tones = clusters(draw[keep], 10)
        result[keep] = tones[cKDTree(tones).query(draw[keep])[1]]
        return result, main, keep
    if flat:
        # Keep fine internal ink. A hem shadow is not a stripe on the leg below.
        line = (ink > 20) & (draw.max(1) < 65) & (weight > 0.55)
        shadow = (
            keep
            & (np.ptp(draw - main, axis=1) < 30)
            & (draw.mean(1) < main.mean() - 14)
            & (draw.mean(1) > main.mean() * 0.52)
        )
        keep = line | shadow
    result[keep] = draw[keep]
    return result, main, keep


def sample_piece(step, views, owners, i, pos, normals, original, main, frame_y):
    weight, draw, ink = observations(pos, normals, views, owners=owners, piece=i)
    head = step.get("head", "figure")
    flat = step.get("body") == "flat"
    if step.get("body") == "keep":
        return original.copy(), weight, np.zeros(len(pos), bool), main
    rgb, main, keep = piece_colour(draw, weight, main, flat, ink)
    if head == "keep":
        fixed = pos[:, 1] >= frame_y
        rgb[fixed] = original[fixed]
        keep[fixed] = False
    return rgb, weight, keep, main


def paint(step, model, dest, resolve):
    names = [p.name for p in model.parts]
    colours = step.get("piece_colours", {})
    missing = set(colours) - set(names)
    if missing:
        raise ValueError(f"Unknown piece {sorted(missing)}. Choose from {names}.")
    if len(names) != len(set(names)):
        raise ValueError(
            "Give each solid a unique node name and a single triangle primitive."
        )
    used = [n["mesh"] for n in model.doc["nodes"] if "mesh" in n]
    if len(set(used)) != len(used):
        raise ValueError("Make each instanced mesh a separate solid before painting.")
    report = {}
    if step.get("head_fit"):
        from .head_fit import fit

        report["head_fit"] = fit(model, step["head_fit"])
    frame = np.vstack([p.pos for p in model.parts])
    reference = (
        blind.Reference(resolve(step["reference"]), frame)
        if step.get("reference")
        else None
    )
    surfaces = [Surface(p, frame=frame) for p in model.parts]
    textured = [mesh.picture(model, p.material)[0] is not None for p in model.parts]
    head = step.get("head", "figure")
    if (head == "keep" or step.get("body") == "keep") and not all(textured):
        raise ValueError("To keep existing paint, supply textures on all solids.")
    frame_y = (step.get("head_from", 0) - 0.5) * np.ptp(
        np.concatenate([s.points[:, 1] for s in surfaces])
    )
    roles = step.get("head_parts", {})
    pictures = layouts(model, dest, roles)
    textured = [t and p.name not in roles for t, p in zip(textured, model.parts)]
    hints = [
        np.array(list(bytes.fromhex(colours[name][1:])), "f")
        if name in colours
        else None
        for name in names
    ]
    views, owners = views_of(step, resolve, surfaces, pictures, textured, hints)
    portrait = None
    if roles:
        from .portrait import Portrait

        portrait = Portrait(step, resolve, model.parts, hints, dest)
    pieces = {}
    for atlas, picture in enumerate(pictures):
        indices = [i for i, p in enumerate(model.parts) if p.atlas == atlas]
        shape = picture.shape[:2]
        uv = np.vstack(
            [
                p.corner_uv if p.moved else p.uv[p.tris]
                for p in (model.parts[i] for i in indices)
            ]
        )
        face, bary, hits = raster.fill(uv * shape[::-1], shape[::-1])
        mask = face >= 0
        if (hits > 1).sum() > 0.02 * mask.sum():
            raise ValueError("Use separate UV islands without overlaps.")
        start = 0
        for i in indices:
            s = surfaces[i]
            part = s.part
            region = (face >= start) & (face < start + len(part.tris))
            tri = part.tris[face[region] - start]
            start += len(part.tris)
            if not len(tri):
                raise ValueError(
                    f"{part.name}: no texture pixels. Give this solid larger UV islands."
                )
            pos = interpolate(s.points, tri, bary[region])
            normals = interpolate(part.normal, tri, bary[region])
            if portrait is not None and part.name in roles:
                rgb, weight = portrait.paint(i, tri, bary[region], normals, hints[i])
                picture[region, :3] = np.clip(rgb, 0, 255).astype(np.uint8)
                pieces[part.name] = dict(
                    texels=len(pos),
                    role=roles[part.name],
                    observed_fraction=float((weight > 0).mean()),
                )
                continue
            original = picture[region, :3].astype("f")
            main = hints[i]
            rgb, weight, keep, main = sample_piece(
                step, views, owners, i, pos, normals, original, main, frame_y
            )
            warning = None
            seen = weight > 0
            if not seen.any() and part.name not in colours:
                main = (
                    np.median(original, axis=0)
                    if textured[i]
                    else mesh.to_srgb(mesh.picture(model, part.material)[1]) * 255
                )
                if step.get("body") != "keep" and head != "keep":
                    rgb[:] = main
                    warning = "Completely hidden. Set piece_colours for this node to choose its colour."
            if head in ("figure", "only") and seen.any():
                previous = rgb.copy()
                alpha = project_head(
                    pos, rgb, views, head == "only", owners=owners, piece=i
                )
                valid = seen & (alpha > 0)
                if hints[i] is not None:
                    valid &= (np.ptp(rgb - main, axis=1) < 65) | (rgb.max(1) < 65)
                rgb[~valid] = previous[~valid]
                keep |= valid
            if main is None:
                main = np.median(original, axis=0)
            guided = 0
            if step.get("body") != "keep" and head != "keep":
                guided = blind.fill(
                    pos,
                    normals,
                    rgb,
                    weight,
                    seen if step.get("body") == "flat" else keep,
                    reference,
                    original if textured[i] else None,
                    hints[i] is not None,
                )
            picture[region, :3] = np.clip(rgb, 0, 255).astype(np.uint8)
            pieces[part.name] = dict(
                texels=len(pos),
                guided_texels=guided,
                observed_fraction=float((weight > 0).mean()),
                drawn_fraction=float(keep.mean()),
                fill_rgb=main.astype(int).tolist(),
            )
            if warning:
                pieces[part.name]["warning"] = warning
        picture[:, :, :3] = picture[mask, :3][nearest(mask)]
    if roles:
        for p in model.parts:
            a, b, c = p.pos[p.tris].transpose(1, 0, 2)
            area = np.linalg.norm(np.cross(b - a, c - a), axis=1).sum() / 2
            if area:
                pieces[p.name]["texels_per_unit"] = float(
                    np.sqrt(pieces[p.name]["texels"] / area)
                )
    target = dest / "painted.glb"
    mesh.save(model, target, [dict(picture=p) for p in pictures])
    layers = [(s, pictures[s.part.atlas][:, :, :3]) for s in surfaces]

    preview = surfaces[0].previews(
        layers[0][1], step.get("outline", False), others=layers[1:]
    )
    Image.fromarray(preview).save(dest / "views.png")
    spatial.write_json(dest / "paint.json", dict(pieces=pieces, **report))
    return target
