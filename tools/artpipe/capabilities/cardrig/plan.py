"""Offline contracts for authored card placement and animation."""
import math
import re

import dirsprite
import rigging


def vector(value, size):
    return isinstance(value, list) and len(value) == size and all(
        type(n) in (int, float) and math.isfinite(n) for n in value)


def validate(step):
    if ("template" in step) == ("rig" in step):
        raise ValueError("choose a template or a rig GLB")
    bones = None
    if "template" in step:
        rigging.validate(dict(kind="rig", template=step["template"]))
        bones = {b["name"] for b in step["template"]}
        if not step.get("keys"):
            raise ValueError("template needs keys")
    if "keys" in step:
        if not step["keys"] or "clip" in step:
            raise ValueError("choose nonempty keys or a clip")
        seen = set()
        for k in step["keys"]:
            if (not isinstance(k, list) or len(k) != 5 or not isinstance(k[0], str)
                    or not k[0].strip() or (bones is not None and k[0] not in bones)
                    or type(k[1]) != int or k[1] < 0 or not vector(k[2:], 3)
                    or tuple(k[:2]) in seen):
                raise ValueError("expected unique [bone, frame, x, y, z] keys")
            seen.add(tuple(k[:2]))
        if min(frame for _, frame in seen) != 0 or max(frame for _, frame in seen) == 0:
            raise ValueError("action needs a key at zero and a positive end frame")
    if not step["cards"]:
        raise ValueError("provide at least one card")
    for c in step["cards"]:
        if (not isinstance(c, dict) or not isinstance(c.get("bone"), str) or not c["bone"].strip()
                or (bones is not None and c["bone"] not in bones) or not vector(c.get("center"), 3)
                or not vector(c.get("size"), 2) or min(c["size"]) <= 0):
            raise ValueError("card needs a bone name, center XYZ and positive size pair")
        shared = {"bone", "center", "size"}
        if "image" in c:
            if (set(c) != shared | {"image"} or type(c["image"]) != int
                    or not 0 <= c["image"] < len(step.get("images", []))):
                raise ValueError("image must index images")
        elif (set(c) != shared | {"stroke", "color", "width"} or not isinstance(c["stroke"], list)
              or len(c["stroke"]) < 2 or any(not vector(p, 2) or min(p) < 0 or max(p) > 1 for p in c["stroke"])
              or not isinstance(c["color"], str) or not re.fullmatch("#[0-9a-fA-F]{6}", c["color"])
              or not vector([c["width"]], 1) or not 0 < c["width"] <= 1):
            raise ValueError("stroke needs normalized points, hex color and width in (0,1]")
    dirsprite.validate(render_options(step))


def render_options(step):
    job = dict(kind="dirsprite", directions=1, passes=["albedo", "normal", "depth"],
               **{k: step[k] for k in ("fps", "size", "samples", "angle", "elevation", "seed") if k in step})
    if "clip" in step:
        job["clips"] = [step["clip"]]
    return job


def outputs(step):
    return {k: dict(type=v, deliver=False) for k, v in dirsprite.outputs(render_options(step)).items()
            if k.startswith("clips/")}
