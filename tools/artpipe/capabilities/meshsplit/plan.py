def outputs(step):
    if step["by"] != "plane":
        return {}
    return {f"pieces/{i:02}.glb": {"type": "glb", "deliver": True} for i in range(2)}


def validate(step):
    if step["by"] == "plane" and not 0 < step["at"] < 1:
        raise ValueError("at must be between 0 and 1")
