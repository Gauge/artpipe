"""Validate which parts take paint before reading any geometry."""


def validate(step):
    if step.get("front") and not (step.get("back") and step.get("right")):
        if step.get("head") != "off" or step.get("back") or step.get("right"):
            raise ValueError(
                "Supply all four views, or front and left alone for a thin object with head=off."
            )
    validate_colours(step.get("piece_colours", {}))
    validate_portrait(step)
    if step.get("head_fit"):
        validate_fit(step["head_fit"])
        if step.get("head") == "keep":
            raise ValueError("Fit the head before protecting finished paint.")
    node = step.get("body_node")
    level = step.get("head_from")
    if node and (step.get("piece_colours") or step.get("reference")):
        raise ValueError(
            "Use body_node for a finished head or piece_colours and reference for a new assembly."
        )
    if step.get("head") == "keep":
        if bool(node) == (level is not None):
            raise ValueError(
                "To keep the head give either body_node for two solids or head_from for one."
            )
    elif node or level is not None:
        raise ValueError("Use head=keep to protect a finished head.")
    if step.get("body") == "keep" and step.get("head") in ("off", "keep"):
        raise ValueError("Choose a body or head to paint.")


def validate_colours(colours):
    import re

    for name, value in colours.items():
        if (
            not isinstance(name, str)
            or not name.strip()
            or not isinstance(value, str)
            or not re.fullmatch(r"#[0-9a-fA-F]{6}", value)
        ):
            raise ValueError(
                'Give piece_colours by node name, for example {"Shirt":"#eeeeee"}.'
            )


def needs(step):
    """Only missing UVs need Blender. Inspect just the JSON header of a known input."""
    import struct
    from paths import Store, code_root, runtime_home
    from spatial import glb_info

    if step.get("head_parts"):
        return {"group": "blender", "cacheable": False}
    source = step.get("input")
    if not source:
        return {}
    if not str(source).startswith("@"):
        try:
            path = Store(code_root, runtime_home).local(source)
            if not path.is_file():
                return {}
            doc = glb_info(path)
            if all(
                "TEXCOORD_0" in prim["attributes"]
                for m in doc["meshes"]
                for prim in m["primitives"]
            ):
                return {}
        except (ValueError, OSError, KeyError, TypeError, struct.error):
            return {}  # leave malformed files to the mesh reader
    return {"group": "blender", "cacheable": False}


def validate_portrait(step):
    from math import isfinite

    parts = step.get("head_parts", {})
    marks = step.get("landmarks", {})
    views = {k for k in ("front", "left", "back", "right") if step.get("head_" + k)}
    if not (parts or marks or views):
        return
    if not parts or step.get("head") == "keep" or step.get("body") == "keep":
        raise ValueError("Name head_parts for new paint and omit keep.")
    if all(role in ("cloth", "complexion") for role in parts.values()):
        raise ValueError(
            "Include a head part other than cloth or complexion to frame the face."
        )
    if set(parts) - set(step.get("piece_colours", {})):
        raise ValueError("Supply piece_colours for every named head part.")
    for role in parts.values():
        if role not in (
            "skin",
            "hair",
            "beard",
            "cloth",
            "eye",
            "complexion",
            "drawing",
        ):
            raise ValueError(
                "Choose skin, hair, beard, cloth, eye, complexion or drawing for each head part."
            )
    if views != set(marks):
        raise ValueError("Supply landmarks and a head close-up for each selected view.")

    def point(p, limit):
        return (
            isinstance(p, list)
            and len(p) == 2
            and all(
                type(v) in (int, float) and 0 <= v < limit and isfinite(v) for v in p
            )
        )

    for view, pairs in marks.items():
        if (
            not isinstance(pairs, list)
            or not 3 <= len(pairs) <= 64
            or not all(
                isinstance(pair, list)
                and len(pair) == 2
                and point(pair[0], float("inf"))
                and point(pair[1], 1024)
                for pair in pairs
            )
        ):
            raise ValueError(f"{view}: give 3 to 64 pairs of drawing and guide pixels.")
        for side in zip(*pairs):
            if len(set(map(tuple, side))) != len(pairs):
                raise ValueError(f"{view}: use distinct landmarks.")


def validate_fit(spec):
    """Only accept corresponding marks on an upright, clearly framed head."""
    from math import isfinite

    if set(spec) - {"points", "views", "solids", "rigid"}:
        raise ValueError("Use points, views, solids and optional rigid in head_fit.")
    parts = spec.get("solids")
    rigid = spec.get("rigid", [])
    if (
        not parts
        or not all(
            isinstance(group, list)
            and all(isinstance(n, str) and n for n in group)
            and len(group) == len(set(group))
            for group in (parts, rigid)
        )
        or set(rigid) - set(parts)
    ):
        raise ValueError("Name the head solids once and choose rigid eyes from them.")

    def valid(p, n):
        return (
            isinstance(p, list)
            and len(p) == n
            and all(type(x) in (float, int) and isfinite(x) for x in p)
        )

    points = spec.get("points")
    views = spec.get("views")
    if (
        not isinstance(points, dict)
        or len(points) > 64
        or not {"crown", "chin"} <= points.keys()
        or not all(valid(p, 3) for p in points.values())
        or points["crown"][1] <= points["chin"][1]
    ):
        raise ValueError("Supply up to 64 XYZ points including crown above chin.")
    if (
        not isinstance(views, dict)
        or "front" not in views
        or set(views) - {"front", "left", "right"}
    ):
        raise ValueError("Supply a front view and optional left and right profiles.")
    used = set()
    for name, marks in views.items():
        if (
            not isinstance(marks, dict)
            or not {"crown", "chin"} <= marks.keys()
            or set(marks) - points.keys()
            or not all(valid(x, 2) for x in marks.values())
            or marks["crown"][1] >= marks["chin"][1]
            or not all(
                any(key.startswith(prefix) for key in marks)
                for prefix in ("eye", "ear")
            )
        ):
            raise ValueError(
                f"Mark crown, chin, eye and ear in {name} with matching XY pixels."
            )
        used.update(marks)
    if set(points) != used:
        raise ValueError("Each XYZ point needs a matching drawing mark.")
