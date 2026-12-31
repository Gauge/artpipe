import layer_steps

RIG_FORMATS = ("spine", "dragonbones")


def validate(step):
    formats = step.get("formats")
    allowed = layer_steps.FORMATS + RIG_FORMATS
    if formats is not None and (not isinstance(formats, list) or not formats or any(f not in allowed for f in formats)):
        raise ValueError(f"formats must be a nonempty list of {list(allowed)}")


def outputs(step):
    formats = step.get("formats") or layer_steps.FORMATS
    leaves = layer_steps.export_outputs(formats, step.get("verify"))
    if "png" in formats:
        leaves.update(layer_steps.set_extras())
    if {"psd", "ora"} & set(formats):
        leaves.setdefault("tree.json", {"type": "json", "deliver": True, "optional": True})
        leaves.setdefault("masks", {"type": "directory", "deliver": True, "optional": True})
    if "ora" in formats:
        leaves.setdefault("parts_export", {"type": "directory", "deliver": True, "optional": True})
    if "psd" in formats:
        leaves["live2d.bends.json"] = {"type": "json", "deliver": True, "optional": True}
        leaves.setdefault("parts_export", {"type": "directory", "deliver": True, "optional": True})
    for kind in RIG_FORMATS:
        if kind in formats:
            leaves[kind] = {"type": "directory", "deliver": True}
            leaves["parts_export"] = {"type": "directory", "deliver": True}
    return leaves


def route():
    return {"required": ["layerset"]}
