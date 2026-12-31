"""Validate named glTF variations without loading Blender."""


def unit(x):
    return type(x) in (int, float) and 0 <= x <= 1


def label(x):
    return isinstance(x, str) and bool(x.strip())


def validate(step):
    morphs = step.get("transfer_morphs", [])
    if not isinstance(morphs, list) or not all(map(label, morphs)) or len(set(morphs)) != len(morphs):
        raise ValueError("transfer_morphs needs unique nonempty body shape names")
    names = set()
    for style in step["styles"]:
        if (not isinstance(style, dict) or style.keys() - {"name", "sockets", "morphs", "color"}
                or not label(style.get("name")) or style["name"] in names):
            raise ValueError("Each style needs a unique name and only sockets, morphs or color")
        names.add(style["name"])
        for key, check in (("sockets", label), ("morphs", unit)):
            values = style.get(key, {})
            if not isinstance(values, dict) or not all(label(k) and check(v) for k, v in values.items()):
                raise ValueError(f"Invalid {key} mapping")
        rgb = style.get("color", [0, 0, 0])
        if not isinstance(rgb, list) or len(rgb) != 3 or not all(map(unit, rgb)):
            raise ValueError("color needs three linear RGB values in [0,1]")


def outputs(step):
    return {f"style{i+1}.glb": {"type": "glb", "deliver": True} for i in range(len(step["styles"]))}
