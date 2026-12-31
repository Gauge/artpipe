import math

import indexed

import pixelize


def outputs(step):
    return indexed.outputs(step)


def validate(step):
    indexed.validate(step)
    pixelize.validate({k: step[k] for k in ("palette", "colors", "outline") if k in step})
    if ("normal" in step) != ("facet_angle" in step) or ("normal" in step and "outline" not in step):
        raise ValueError("facet_angle and normal require each other and outline")
    if len(step["pan"]) < 2 or not all(type(x) in (float, int) and math.isfinite(x) for x in step["pan"]):
        raise ValueError("pan needs two or more finite texel offsets")
