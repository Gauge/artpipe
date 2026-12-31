FORMATS = (".obj", ".fbx", ".stl", ".ply", ".usd", ".usda", ".usdc", ".usdz", ".gltf", ".glb")


def accept_file(role, path):
    if path.suffix.lower() not in FORMATS:
        raise ValueError(f"meshimport reads {', '.join(FORMATS)}")
    return True


def input_types(step, field, role):
    return {"model", "glb"}


def validate(step):
    if step["scale"] <= 0 or step.get("height") == 0:
        raise ValueError("scale and height must be above zero")
    if step.get("height") and step["scale"] != 1:
        raise ValueError("Use scale or height, not both")
