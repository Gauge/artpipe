"""Keep a drifting cutout's edge still when its backing would show a seam."""
import math


def prepare(stack, layer, below, part, dest):
    """Return the browser's drift settings and any review finding for this layer."""
    import numpy as np
    from PIL import Image
    from scipy import ndimage

    import compose
    import layer_shadow

    x, y, width, height = (part[key] for key in ("x", "y", "width", "height"))
    wanted = round(min(stack.width * .022, width * .18), 2)
    margin = max(20, math.ceil(wanted) + 10)
    left, top = max(0, x - margin), max(0, y - margin)
    right, bottom = min(stack.width, x + width + margin), min(stack.height, y + height + margin)
    crop = np.s_[top:bottom, left:right]
    support = layer.alpha[crop] >= 128
    # Only the strip that horizontal translation can uncover needs an opaque plate.
    swept = 2 * math.ceil(wanted) + 1
    exposed = support & ~ndimage.minimum_filter1d(support, size=swept, axis=1, mode="constant")
    layers = [{"image": other.rgba[crop], "blend": other.blend, "opacity": other.opacity} for other in below]
    if not layers:
        layers.append({"image": np.zeros((*support.shape, 4), np.uint8)})
    plate, _, _ = compose.compose_layers(layers, size=[right - left, bottom - top], background=stack.background)
    opaque = plate.px[..., 3] >= 250 if plate.px.shape[2] == 4 else np.ones(support.shape, bool)
    if np.any(exposed & ~opaque):
        reason = "the backing has a transparent gap"
        trace = None
    else:
        trace, shows = layer_shadow.trace(plate.px[..., :3], support, opaque)
        if not shows:
            return {"pixels": wanted}, None
        reason = "the backing shows a trace along the cutout edge"

    # At half travel, use only texture which stays inside the layer's solid area in both directions.
    pixels = round(wanted / 2, 2)
    travel = math.ceil(pixels) + 1  # one additional pixel for resampling
    solid = layer.alpha[y:y + height, x:x + width] == 255
    inside = ndimage.minimum_filter1d(solid, size=2 * travel + 1, axis=1, mode="constant")
    distance = ndimage.distance_transform_edt(np.pad(inside, 1))[1:-1, 1:-1]
    alpha = np.rint(np.clip((distance - 1) / max(4, min(16, travel)), 0, 1) * 255).astype(np.uint8)
    settings = {"pixels": 0}
    if alpha.any():
        path = f"parts/drift-{part['draw_order']:03d}.png"
        mask = Image.new("RGBA", (width, height))
        mask.putalpha(Image.fromarray(alpha))
        mask.save(dest / path)
        settings = {"pixels": pixels, "mask": path}
    return settings, {"layer": layer.name, "requested_pixels": wanted, "pixels": settings["pixels"],
                      "reason": reason, "outline_trace": trace}
