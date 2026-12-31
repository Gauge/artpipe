"""Stdlib-only validation for the trace vector art plugin (delegating shared rules to vectorise)."""

import optical
import vectorise


def validate(step):
    optical.validate(step)
    if "contours" not in step and str(step.get("input", "")).lower().endswith(".json"):
        raise ValueError("polygon input requires contours")
    if "contours" in step:
        vectorise.validate_contours_config(step["contours"])
    vectorise.validate_preview_sizes(step.get("preview_sizes", [32, 64, 128, 256]))

    fill_color = step.get("fill_color")
    if fill_color is not None:
        if not isinstance(fill_color, str) or not vectorise.HEX_RGB_RE.fullmatch(fill_color):
            raise ValueError("fill_color must be a #RRGGBB hex string")
        if "contours" not in step and step.get("clustering", "color-cluster") != "bw":
            raise ValueError("fill_color is only supported with clustering='bw'")

    if "contours" not in step and step.get("input_mode") == "alpha_mask" and step.get("clustering", "color-cluster") != "bw":
        raise ValueError("input_mode='alpha_mask' requires clustering='bw'")


def outputs(step):
    sizes = step.get("preview_sizes", [32, 64, 128, 256])
    extra = optical.companions(step)
    if "contours" in step:
        extra["contours.json"] = dict(type="contours", deliver=True)
    return extra | {f"previews/scale-{s}.png": {"type": "image", "deliver": False} for s in sizes}


def accept_file(role, path):
    return role == "input" and path.suffix.lower() == ".json"


def needs(step):
    if "contours" in step:
        from capabilities.fracture.plan import needs as manifold_needs
        return {"commands": list(manifold_needs(step)["commands"])}
    return {}
