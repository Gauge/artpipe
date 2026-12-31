"""Planning, validation, licence reporting and conditional outputs for `textblock`."""

import textblock


def validate(step):
    textblock.validate_step(step)


def needs(step):
    return textblock.step_needs(step)


def weights(step, locks):
    """What the engine that paints over removed letters loads; the readers' and LaMa's weights are in block_needs."""
    if step.get("mode", "find") != "remove" or step.get("fill", textblock.DEFAULT_FILL) in ("cpu", "lama"):
        return []
    from steer import dependencies

    paint = {"kind": "repaint", "engine": step["fill"], "prompt": textblock.REMOVE_PROMPT, "mask": "letters.png"}
    return dependencies([paint], locks)["files"]


def outputs(step):
    return textblock.step_outputs(step)


def licence(step):
    return textblock.licences(step)


def route():
    return {"required": ["input"]}


def cache_bypass(step):
    if step.get("mode") != "remove" or not (step.get("mask") or step.get("mark_boxes")) or step.get("fill") != "cpu":
        return "Text detection or neural fill uses model files outside the cache key."
