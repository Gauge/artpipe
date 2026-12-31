"""Stdlib-only validation for sampleedit options."""
import re

STEM = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,62}$")


def outputs(step):
    import transients
    return {"exports/" + leaf: {"type": "audio", "deliver": False}
            for leaf in transients.files(step.get("layers"))}


def needs(step):
    return {"commands": ["ffmpeg"]} if "layers" in step else {}


def validate(step):
    if "layers" in step or "components" in step:
        import transients
        transients.validate(step.get("layers"), 1 + len(step.get("components", [])))
        if step["mode"] != "oneshot":
            raise ValueError("use oneshot mode for layers")
    for key in ("prefix", "bed_name"):
        if not STEM.fullmatch(step[key]):
            raise ValueError(f"{key} must match [A-Za-z0-9][A-Za-z0-9_-]{{0,62}}")
    names = step.get("names")
    if names is not None:
        if not names:
            raise ValueError("names must be a nonempty list when supplied")
        seen = set()
        for item in names:
            if not isinstance(item, str) or not STEM.fullmatch(item):
                raise ValueError(f"invalid clip name {item!r}")
            if item in seen:
                raise ValueError(f"duplicate clip name {item!r}")
            seen.add(item)
    if step["mode"] == "ambience" and step.get("min_clips") is not None:
        raise ValueError("min_clips applies only when mode is oneshot or both")
