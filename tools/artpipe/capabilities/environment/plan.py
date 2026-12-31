import math

CONDITIONS = {
    "elevation,rotation,samples,ground": "physical sky only (omit input and brackets)",
    "exposures,directions": "brackets only",
    "heading": "input or brackets",
}


def check_inputs(step, inputs):
    if step.keys() & {"input", "brackets"} and step.keys() & {"elevation", "rotation", "samples", "ground"}:
        raise ValueError("Sun controls, samples and ground apply only to physical skies")


def accept_file(role, path):
    if role == "input" and path.suffix.lower() in (".exr", ".hdr"):
        with path.open("rb") as stream:
            if not stream.read(12).startswith((b"v/1\x01", b"#?RADIANCE", b"#?RGBE")):
                raise ValueError("Expected OpenEXR or Radiance header")
        return True
    return False


def validate(step):
    if step["width"] % 4 or step["filter_width"] % 2:
        raise ValueError("Use width divisible by four and even filter_width")
    if step.keys() & {"input", "brackets"}:
        if any(step.get(k, v) != v for k, v in (("elevation", 30), ("rotation", 0), ("samples", 8), ("ground", .3))):
            raise ValueError("Sun controls, samples and ground apply only to physical skies")
    elif "heading" in step:
        raise ValueError("heading requires input or brackets")
    if "brackets" not in step:
        if step.keys() & {"exposures", "directions"}:
            raise ValueError("exposures and directions require brackets")
        return
    if "input" in step:
        raise ValueError("Choose either input or brackets")
    ev = step.get("exposures", [])
    if (len(ev) < 2 or any(type(x) not in (float, int) or not -32 <= x <= 32 for x in ev)
            or len(set(ev)) != len(ev)):
        raise ValueError("Supply two or more distinct exposures in EV between -32 and 32")
    for d in step.get("directions", []):
        if (not isinstance(d, list) or len(d) != 4 or
                not all(type(x) in (int, float) and math.isfinite(x) for x in d)
                or not -90 <= d[1] <= 90 or not 0 < d[3] < 180):
            raise ValueError("Use [yaw, pitch, roll, horizontal FOV] in degrees for each direction")
    count = len(step["directions"]) if "directions" in step else 1
    if not count or len(step["brackets"]) != count * len(ev):
        raise ValueError("Supply one complete exposure stack per direction")


def needs(step):
    return {"packages": ["numpy", "PIL", "cv2"]} if "brackets" in step else {}


def outputs(step):
    files = {"cube.ktx2": {"type": "ktx2", "deliver": True}} if step["ktx2"] else {}
    if "brackets" in step:
        for name in ("ghost.png", "clipped.png"):
            files[name] = {"type": "image", "deliver": True}
    return files
