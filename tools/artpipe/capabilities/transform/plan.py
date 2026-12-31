"""Stdlib validation for the transform block."""
import transform


def validate(step):
    transform.validate_ops(step["ops"])
    for key, n in (("points", 2), ("boxes", 4)):
        v = step.get(key)
        if v is not None and not (isinstance(v, list) and all(
                isinstance(p, list) and len(p) == n and all(transform._num(x) for x in p) for p in v)):
            raise ValueError(f"{key} is a list of {n}-number lists in continuous input coordinates")
    uses_mask = any(op.get("content") == "mask" for op in step["ops"])
    if uses_mask and "mask" not in step:
        raise ValueError("fit content mask needs the mask input")


def accept_file(role, path):
    return path.suffix.lower() == ".xpm"      # small drawings kept as text beside the examples


def outputs(step):
    if "mask" in step:
        return {"mask.png": dict(type="image", deliver=True)}
    return {}


def route():
    return {"required": ["input", "ops"]}


def cache_bypass(step):
    if any(op["op"] == "wrap" and op.get("mode", "periodic") == "periodic" for op in step["ops"]):
        return "Periodic wrapping can use an optional SciPy FFT backend outside the cache key."
