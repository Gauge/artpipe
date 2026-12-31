"""Stdlib-only planning validation for animmeta."""
import math
from pathlib import Path

import indexed

TAG_ORDERS = ("forward", "reverse", "pingpong", "pingpong_reverse")
NESTED = {
    "frame_map": [("null", "int", {"source?": ("int", "null"), "flip_x?": "bool",
                                   "offset?": "num[2]", "scale?": "num[2]"})],
    "frame_tags": [{"name": "str", "from": "int", "to": "int", "direction?": "str", "loop?": "bool"}],
    "durations_ms": ["int"], "events": [{"frame": "int", "tag": "str", "data?": "any"}],
    "sockets": {"*": [("null", {"x": "num", "y": "num", "angle?": "num", "visible?": "bool"})]},
    "hitboxes": {"*": [("null", {"x": "num", "y": "num", "w": "num", "h": "num",
                                 "kind?": "str", "active?": "bool"})]},
    "root_motion": [("null", "num[4]")],
}


def _num(v):
    return type(v) in (int, float) and math.isfinite(v)


def outputs(step):
    return indexed.outputs(step)


def outputs_from_inputs(step, resolve):
    from capabilities.animmeta import core

    value = step.get("target", step.get("input"))
    if not value or value.startswith("$"):
        return {}
    try:
        path = resolve(value)
        if path is None:
            return {}
        count = core.page_count(Path(path))
    except (OSError, ValueError, RuntimeError):
        return {}  # The normal loader reports invalid or unavailable input.
    return {f"sheet-{index}.png": {"type": "image", "deliver": True} for index in range(1, count)}


def validate(step):
    indexed.validate(step)
    if "durations_ms" in step:
        vals = step["durations_ms"]
        if not vals or any(type(x) is not int or x <= 0 for x in vals):
            raise ValueError("durations_ms must be a nonempty list of positive integers")
    if "frame_tags" in step:
        for i, tag in enumerate(step["frame_tags"]):
            if not isinstance(tag, dict) or not isinstance(tag.get("name"), str) or not tag["name"].strip():
                raise ValueError(f"frame_tags[{i}] needs a nonempty name")
            a, b = tag.get("from"), tag.get("to")
            if type(a) is not int or type(b) is not int or a < 0 or b < a:
                raise ValueError(f"frame_tags[{i}] needs integer 0 <= from <= to")
            if tag.get("direction", "forward") not in TAG_ORDERS:
                raise ValueError(f"frame_tags[{i}].direction must be in {TAG_ORDERS}")
            if "loop" in tag and type(tag["loop"]) is not bool:
                raise ValueError(f"frame_tags[{i}].loop must be boolean")
    if "events" in step:
        for i, ev in enumerate(step["events"]):
            if not isinstance(ev, dict) or type(ev.get("frame")) is not int or ev["frame"] < 0:
                raise ValueError(f"events[{i}] needs nonnegative integer frame")
            if not isinstance(ev.get("tag"), str) or not ev["tag"].strip():
                raise ValueError(f"events[{i}] needs nonempty tag")
    if "root_motion" in step:
        for i, row in enumerate(step["root_motion"]):
            if row is not None and (not isinstance(row, list) or len(row) != 4 or not all(_num(v) for v in row)):
                raise ValueError(f"root_motion[{i}] must be null or [dx,dy,dz,dyaw]")
    if "sockets" in step:
        for name, series in step["sockets"].items():
            if not isinstance(name, str) or not name.strip() or not isinstance(series, list):
                raise ValueError(f"sockets.{name} must be a list")
            for i, item in enumerate(series):
                if item is None:
                    continue
                if not isinstance(item, dict) or not _num(item.get("x")) or not _num(item.get("y")):
                    raise ValueError(f"sockets.{name}[{i}] needs finite x, y")
                if "angle" in item and not _num(item["angle"]):
                    raise ValueError(f"sockets.{name}[{i}].angle must be finite")
                if "visible" in item and type(item["visible"]) is not bool:
                    raise ValueError(f"sockets.{name}[{i}].visible must be boolean")
    if "hitboxes" in step:
        for name, series in step["hitboxes"].items():
            if not isinstance(name, str) or not name.strip() or not isinstance(series, list):
                raise ValueError(f"hitboxes.{name} must be a list")
            for i, item in enumerate(series):
                if item is None:
                    continue
                if (not isinstance(item, dict)
                        or not all(_num(item.get(k)) for k in ("x", "y", "w", "h"))
                        or item["w"] < 0 or item["h"] < 0):
                    raise ValueError(f"hitboxes.{name}[{i}] needs finite x, y, w>=0, h>=0")
                if "active" in item and type(item["active"]) is not bool:
                    raise ValueError(f"hitboxes.{name}[{i}].active must be boolean")
    if "frame_map" in step:
        fmap = step["frame_map"]
        if not fmap:
            raise ValueError("frame_map must be nonempty when provided")
        for i, entry in enumerate(fmap):
            if entry is None:
                continue
            if type(entry) is int:
                if entry < 0:
                    raise ValueError(f"frame_map[{i}] must be nonnegative")
            elif isinstance(entry, dict):
                src = entry.get("source")
                if src is not None and (type(src) is not int or src < 0):
                    raise ValueError(f"frame_map[{i}].source must be null or nonnegative int")
                if "flip_x" in entry and type(entry["flip_x"]) is not bool:
                    raise ValueError(f"frame_map[{i}].flip_x must be boolean")
                if "offset" in entry:
                    off = entry["offset"]
                    if not isinstance(off, list) or len(off) != 2 or not all(_num(v) for v in off):
                        raise ValueError(f"frame_map[{i}].offset must be [dx,dy]")
                if "scale" in entry:
                    sc = entry["scale"]
                    if not isinstance(sc, list) or len(sc) != 2 or not all(_num(v) and v > 0 for v in sc):
                        raise ValueError(f"frame_map[{i}].scale must be positive [sx,sy]")
            else:
                raise ValueError(f"frame_map[{i}] must be int, null or object")
