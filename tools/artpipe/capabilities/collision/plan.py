from paths import runtime_path


def validate(step):
    if step["mode"] != "convex" and {"threshold", "max_hulls"} & step.keys():
        raise ValueError("threshold and max_hulls require convex mode")
    if step.get("threshold") == 0:
        raise ValueError("threshold must be positive")


def needs(step):
    if step["mode"] == "convex":
        return {"commands": [str(runtime_path("packages/gapkit/coacd-1.0.14/coacd/lib_coacd.so"))]}
    return {}
