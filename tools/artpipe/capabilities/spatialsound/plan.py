"""Stdlib geometry validation for spatialsound."""
import math


def _vec3(value, name, *, positive=False):
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"{name} must be a 3-number list [x, y, z]")
    out = []
    for item in value:
        if type(item) not in (int, float) or not math.isfinite(item):
            raise ValueError(f"{name} coordinates must be finite numbers")
        if positive and item <= 0:
            raise ValueError(f"{name} dimensions must be positive")
        out.append(float(item))
    return out


def outputs(step):
    leaf = "downmix.wav" if "stems" in step else "ir.wav"
    return {leaf: {"type": "audio", "deliver": True}}


def validate(step):
    if "stems" in step or "directions" in step or "channel_map" in step:
        from spatial_audio import layout, ACN, directions
        if not step.get("stems") or ("channel_map" in step) == ("directions" in step):
            raise ValueError("Supply stems with exactly one of directions or channel_map")
        if (any(k in step for k in ("input", "ir", "source_pos", "listener_pos"))
                or any(step.get(k, v) != v for k, v in (("rt60", .6), ("damping", .4), ("max_order", 3),
                       ("wet", .35), ("predelay_ms", 0), ("room_size", [6, 5, 3])))):
            raise ValueError("Room convolution settings do not apply to spatial stems")
        if "directions" in step:
            rows = directions(step["directions"], step.get("listener_yaw", 0))
        else:
            rows = layout(step["channel_map"])
            if rows == ACN or step.get("listener_yaw"):
                raise ValueError("Use directions for ambisonics or listener yaw")
        if len(rows) != len(step["stems"]):
            raise ValueError("Give one direction or channel per stem")
        return
    room = _vec3(step.get("room_size", [6.0, 5.0, 3.0]), "room_size", positive=True)
    if any(dim < 0.5 or dim > 200.0 for dim in room):
        raise ValueError("room_size dimensions must be within [0.5, 200] metres")
    for key in ("listener_pos", "source_pos"):
        if step.get(key) is not None:
            pos = _vec3(step[key], key)
            for axis, (coord, bound) in enumerate(zip(pos, room)):
                if not 0.0 < coord < bound:
                    raise ValueError(f"{key}[{axis}]={coord} must lie strictly inside room_size[0, {bound})")
