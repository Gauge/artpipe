"""Plan-time checks for `turn3d`."""
import math

MAX_YAW, MAX_PITCH = 45.0, 30.0
PATH = {"yaw": 20.0, "pitch": 5.0, "camera": 2.0, "seconds": 4.0, "fps": 24}
NESTED = {"path": {f"{k}?": "num" for k in PATH}}
FIELD_HINTS = {"angles": "list e.g. [[15,5]] (yaw, pitch in degrees); omit path"}
CONDITIONS = {"poses": "Give angles or path, not both.",
              "angles": "Yaw plus camera yaw stays within 45 degrees, pitch plus camera pitch within 30."}


def _number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def validate(step):
    angles, path = step.get("angles"), step.get("path")
    if (angles is None) == (path is None):
        raise ValueError("give either angles or path")
    if path is not None:
        if not isinstance(path, dict) or set(path) - set(PATH) or not all(_number(v) for v in path.values()):
            raise ValueError(f"path takes numbers for {sorted(PATH)}")
        p = {**PATH, **path}
        if not 1 <= p["fps"] <= 120 or p["fps"] % 1 or not 2 <= round(p["seconds"] * p["fps"]) <= 1200:
            raise ValueError("path needs a whole fps of 1 to 120 and 2 to 1200 frames")
        angles = [[abs(p["yaw"]) + abs(p["camera"]), abs(p["pitch"]) + 0.4 * abs(p["camera"])]]
    if not isinstance(angles, list) or not angles or not all(
            isinstance(a, list) and 2 <= len(a) <= 4 and all(_number(v) for v in a) for a in angles):
        raise ValueError("angles is a list of [yaw, pitch] or [yaw, pitch, camera_yaw, camera_pitch] in degrees")
    for a in angles:
        yaw, pitch, cam_yaw, cam_pitch = (*a, 0, 0)[:4]
        if abs(yaw + cam_yaw) > MAX_YAW or abs(pitch + cam_pitch) > MAX_PITCH:
            raise ValueError(f"yaw stays within {MAX_YAW:g} and pitch within {MAX_PITCH:g} degrees")
    light = step.get("light")
    if light is not None and (not isinstance(light, list) or len(light) != 3 or not all(_number(v) for v in light) or not any(light)):
        raise ValueError("light is a direction [x, y, z]")
    if not [t for t in str(step.get("turn", "all")).split(",") if t.strip()]:
        raise ValueError("turn is \"all\" or part names")


def outputs(step):
    return {"mesh": None} if not step.get("mesh", True) else {}


def route():
    return {"required": ["bundle", "angles or path"]}


def cache_bypass(step):
    return "Turning a figure reads maps, masks and tree files beside its input manifests."
