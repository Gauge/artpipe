"""Planning validation for KTX2 Basis Universal encoding (stdlib only)."""


def outputs(step):
    result = {}
    if step.get("verify_mips"):
        result["decoded"] = {"type": "directory", "deliver": False}
    if "pack" in step:
        result["packed.png"] = {"type": "image", "deliver": False}
    return result


def validate(step):
    import surface_fields
    if "sources" in step and "pack" not in step:
        raise ValueError("sources requires pack")
    surface_fields.check_pack(step, {f"src{i}" for i in range(1 + len(step.get("sources", [])))})
    if step.get("normal_mode") and step.get("color_space") != "linear":
        raise ValueError("normal_mode requires color_space='linear'")
    if step.get("normal_mode") and step.get("premultiply_alpha"):
        raise ValueError("normal_mode cannot be combined with premultiply_alpha")
