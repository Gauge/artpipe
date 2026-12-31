ROLES = ("normal", "depth", "orm", "emissive")
NESTED = {"pivot": "num[2]", "max_size": "int[2]"}
CONDITIONS = {"maps": "one per albedo, matching dimensions, RGBA-normalized normals and consistent channels for other roles"}


def check_inputs(step, inputs):
    sizes = [inputs.image(ref)[0] for ref in step["albedo"]]
    for role in ROLES:
        modes = set()
        for index, ref in enumerate(step.get(role, [])):
            size, mode = inputs.image(ref)
            if size and sizes[index] and size != sizes[index]:
                raise ValueError(f"{role}[{index}] dimensions differ from albedo")
            if mode:
                if role == "depth" and mode not in ("I;16", "L"):
                    raise ValueError("depth must be 8 or 16 bit grayscale")
                if role != "normal":
                    modes.add(mode if role == "depth" or mode == "RGBA" else "RGB")
        if len(modes) > 1:
            raise ValueError(f"Use consistent channels for {role}, got {sorted(modes)}")


def validate(step):
    import surface_fields
    surface_fields.check_pack(step, set(step) & {"albedo", *ROLES})
    import atlaspack
    atlaspack.validate({k: step[k] for k in ("max_size", "trim", "trim_alpha", "padding", "extrude", "pivot")})
    for role in ROLES:
        if role in step and len(step[role]) != len(step["albedo"]):
            raise ValueError(f"Supply one {role} per albedo")
    if step.get("pixels_per_unit", 1) <= 0:
        raise ValueError("pixels_per_unit must be positive")
