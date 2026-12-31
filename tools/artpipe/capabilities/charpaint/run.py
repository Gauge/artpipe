"""Give an existing character the colours of its four drawings."""

import numpy as np
from PIL import Image

from capabilities.retexture import mesh
import glb_maps
import spatial
from .register import register
from .head import project_head
from .plan import validate
from .palette import transfer
from .projection import align, erase_ink, nearest, Surface, VIEWS


def texture_of(model, part):
    rgba, factor = mesh.picture(model, part.material)
    if (
        rgba is None
        or part.uv is None
        or part.colour is not None
        or not np.allclose(factor, 1)
    ):
        raise ValueError(
            "Bake colours into one embedded base colour texture with UVs first"
        )
    if not np.all((part.uv >= 0) & (part.uv <= 1)) or max(rgba.shape) > 2048:
        raise ValueError("Use UVs in [0,1] and a texture up to 2048 pixels per side")
    return rgba


def run(step, dest, resolve, render):
    validate(step)
    path = resolve(step["input"])
    # A layered outfit can have as many triangles again as the figure inside.
    model = mesh.load(path, triangle_limit=2 * mesh.MAX_TRIANGLES)
    if not step.get("body_node") and (
        len(model.parts) > 1
        or step.get("head_parts")
        or step.get("head_fit")
        or step.get("piece_colours")
        or step.get("reference")
        or model.parts[0].uv is None
        or mesh.picture(model, model.parts[0].material)[0] is None
    ):
        if not step.get("back"):
            raise ValueError("Two views require one textured solid.")
        from .pieces import paint

        return paint(step, model, dest, resolve)
    extra = None
    if node := step.get("body_node"):
        selected = [p for p in model.parts if p.name == node]
        if len(model.parts) != 2 or len(selected) != 1:
            raise ValueError("Supply two textured solids and name just one body node.")
        part = selected[0]
        other = next(p for p in model.parts if p is not part)
        if part.material == other.material:
            raise ValueError("Give the finished head a separate material first.")
        surface = Surface(part, other)
        extra = (Surface(other, part), texture_of(model, other)[:, :, :3])
    else:
        if len(model.parts) != 1:
            raise ValueError(
                "Use one textured primitive or head=keep with body_node for two solids."
            )
        part = model.parts[0]
        surface = Surface(part)
    rgba = texture_of(model, part)
    body = step.get("body", "shaded")
    head = step.get("head", "figure")
    views = {}
    heads = {}
    for i, name in enumerate(VIEWS):
        if not step.get(name):
            continue
        angle = i * 90
        depth, mask, face, bary = surface.project(angle)
        if extra:
            other_depth = extra[0].project(angle)[0]
            mask &= depth >= other_depth
            depth = np.maximum(depth, other_depth)
        aligned, support = align(resolve(step[name]), depth > -1e4, with_support=True)
        if head in ("figure", "only"):
            heads[angle] = (depth, erase_ink(aligned, depth))
        if body != "keep" and head != "only":
            # Only the body contributes motion evidence. A finished head
            # can occlude it, and still counts towards the full silhouette.
            source = np.zeros((*mask.shape, 3), np.uint8)
            surface.draw(rgba[:, :, :3], source, mask, face, bary)
            fitted = register(aligned, source, mask, support)
            views[angle] = (depth, erase_ink(fitted, depth))
    mask, p, n = surface.texels(rgba.shape[:2])
    base = rgba[:, :, :3][mask].astype("f")
    if body == "keep" or head == "only":
        colours, stats = base.copy(), {}
    else:
        colours, stats = transfer(
            p, n, base, views, body == "flat", garment=head == "off"
        )
    if 180 not in views and head == "off":
        depth, profile = views[90]
        stats["reverse_rgb"] = plain_reverse(p, n, colours, profile[depth > -1e4])
    if head == "keep":
        if extra:
            stats["painted_node"] = step["body_node"]
        else:
            y = surface.points[:, 1]
            keep = p[:, 1] >= y.min() + step["head_from"] * np.ptp(y)
            colours[keep] = base[keep]
            stats["kept_fraction"] = float(keep.mean())
    elif head != "off":
        alpha = project_head(p, colours, heads, head == "only")
        stats["head_fraction"] = float((alpha > 0).mean())
    texture = rgba.copy()
    pad = nearest(mask)
    changed = (colours != base).any(1)[pad]
    texture[:, :, :3][changed] = np.clip(colours, 0, 255).astype("uint8")[pad[changed]]
    target = dest / "painted.glb"
    glb_maps.replace(
        path, {part.material: {"base_color": Image.fromarray(texture)}}, target
    )
    preview = surface.previews(texture[:, :, :3], step.get("outline", False), extra)
    Image.fromarray(preview).save(dest / "views.png")
    spatial.write_json(
        dest / "paint.json", dict(body=body, head=head, texels=len(p), **stats)
    )
    return target


def plain_reverse(points, normals, colours, profile):
    """A shallow relief with no rear drawing gets its edge material on the back."""
    width, height, depth = np.ptp(points, axis=0)
    if depth > 0.35 * min(width, height):
        raise ValueError(
            "Supply all four views for objects thicker than a shallow relief."
        )
    tone = np.median(profile, axis=0)
    colours[normals[:, 2] < 0] = tone
    return tone.astype(int).tolist()
