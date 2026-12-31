"""Stdlib-only validation for uikit HUD widget export."""
import math
import re

import optical

VALID_STATES = ("normal", "hover", "pressed", "focus", "disabled")
HEX_COLOR = re.compile(r"^#(?:[0-9a-fA-F]{6}|[0-9a-fA-F]{8})$")


def _check_quad(value, name):
    if (
        not isinstance(value, list)
        or len(value) != 4
        or any(type(v) is not int or v < 0 for v in value)
    ):
        raise ValueError(f"{name} must be four nonnegative integer pixels [left, top, right, bottom]")


def validate(step):
    optical.validate(step)
    _check_quad(step["margins"], "margins")
    if step.get("layout_only") and "max_overflow_ratio" in step:
        raise ValueError("max_overflow_ratio requires label previews")
    _check_quad(step.get("label_padding", [0, 0, 0, 0]), "label_padding")

    states = step.get("states", list(VALID_STATES))
    if not isinstance(states, list) or not states:
        raise ValueError("states must be a nonempty list")
    if any(not isinstance(s, str) or s not in VALID_STATES for s in states):
        raise ValueError(f"states must be drawn from {list(VALID_STATES)}")
    if len(set(states)) != len(states):
        raise ValueError("states must not contain duplicates")

    scales = step.get("scales", [1, 2])
    if not isinstance(scales, list) or not scales:
        raise ValueError("scales must be a nonempty list of positive numbers")
    for s in scales:
        if type(s) not in (int, float) or not math.isfinite(s) or s <= 0 or s > 16:
            raise ValueError("scales entries must be finite numbers in (0, 16]")

    sizes = step.get("sizes")
    if sizes is not None:
        if not isinstance(sizes, list) or not sizes:
            raise ValueError("sizes must be a nonempty list of [width, height] integer pairs")
        for pair in sizes:
            if (
                not isinstance(pair, list)
                or len(pair) != 2
                or any(type(v) is not int or v < 4 or v > 4096 for v in pair)
            ):
                raise ValueError("each size must be [width, height] integers in 4..4096")

    focus_color = step.get("focus_color", "#4DA3FF")
    if not isinstance(focus_color, str) or not HEX_COLOR.fullmatch(focus_color):
        raise ValueError("focus_color must be a #RRGGBB or #RRGGBBAA hex string")


def compute_layout(width, height, margins):
    """Compute portable 9-slice pixel rects and normalized [0, 1] UVs from top-left."""
    if type(width) is not int or type(height) is not int or width <= 0 or height <= 0:
        raise ValueError("image width and height must be positive integers")
    _check_quad(margins, "margins")
    left, top, right, bottom = margins
    center_w = width - left - right
    center_h = height - top - bottom
    if center_w <= 0 or center_h <= 0:
        raise ValueError(
            f"margins {[left, top, right, bottom]} leave no positive center in {width}x{height}"
        )

    xs = ((0, left), (left, center_w), (width - right, right))
    ys = ((0, top), (top, center_h), (height - bottom, bottom))
    names = (
        ("top_left", "top", "top_right"),
        ("left", "center", "right"),
        ("bottom_left", "bottom", "bottom_right"),
    )

    regions = {}
    for row_names, (y, rh) in zip(names, ys):
        for name, (x, rw) in zip(row_names, xs):
            regions[name] = {
                "rect": {"x": x, "y": y, "w": rw, "h": rh},
                "uv": {
                    "u0": x / width,
                    "v0": y / height,
                    "u1": (x + rw) / width,
                    "v1": (y + rh) / height,
                },
            }

    return {
        "origin": "top-left",
        "size": {"w": width, "h": height},
        "margins": {"left": left, "top": top, "right": right, "bottom": bottom},
        "center": {"x": left, "y": top, "w": center_w, "h": center_h},
        "splits": {
            "u": [0.0, left / width, (width - right) / width, 1.0],
            "v": [0.0, top / height, (height - bottom) / height, 1.0],
        },
        "regions": regions,
    }


def needs(step):
    return {"packages": ["PIL", "numpy", "scipy"]} if "optical_sizes" in step else {}


def outputs(step):
    if step["layout_only"]:
        return {**optical.companions(step), "panel.png": {"type": "image", "deliver": True}}
    return optical.companions(step) | {name: {"type": kind, "deliver": True} for name, kind in (
        ("atlas.png", "image"), ("atlas.json", "atlas"), ("states", "directory"), ("preview.png", "image")
    )}
