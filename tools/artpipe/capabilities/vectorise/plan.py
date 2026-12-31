"""Stdlib-only planning and option validation for the vectorise building block."""

import optical
import vectorise


def validate(step):
    optical.validate(step)
    vectorise.validate_options(step)


def outputs(step):
    sizes = step.get("preview_sizes") or [32, 64, 128, 256]
    extra = optical.companions(step)
    if step.get("contours") is not None:
        extra["contours.json"] = {"type": "contours", "deliver": True}
    return extra | {f"previews/scale-{s}.png": {"type": "image", "deliver": False} for s in sizes}


def seconds(step):
    """(low, high) on one processor thread or two. The picture decides, not the count alone: a flat icon takes about a
    second, paintings of 832 x 1216 took 33 to 57 s with 6 colours, 56 to 83 s with 16 and 63 to 139 s without a count."""
    if step.get("mode", "layered") != "layered":
        return 0.1, 45
    return 0.5, 150 if not (step.get("colors") or step.get("palette")) else 90


def accept_file(role, path):
    return role == "input" and path.suffix.lower() == ".json"


def needs(step):
    if step.get("contours") is not None:
        from capabilities.fracture.plan import needs as manifold_needs
        return manifold_needs(step)
    return {}


def cache_bypass(step):
    return "The SVG renderer can be loaded from the runtime tool folder outside the cache key."
