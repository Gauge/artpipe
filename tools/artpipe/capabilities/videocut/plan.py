"""Planning validation and local frames.json acceptance for videocut."""
import math
import re

import vid2sheet


CUT_FIELDS = {"clip?": "int", "start?": "num", "end?": ("null", "num"),
              "speed?": "num", "reverse?": "bool"}
NESTED = {"cuts": [CUT_FIELDS]}
FIELD_HINTS = {"end": "num s; greater than start"}


def _num(v):
    return type(v) in (int, float) and math.isfinite(v)


def accept_file(role, path):
    if role == "clips" and path.suffix.lower() == ".json":
        import contract
        vid2sheet.read_sequence(path, image_header=contract._image_header)
        return True
    return False


def outputs(step):
    """Only a clip with a sound track gives sound, and the plan does not open the clips."""
    return {"audio.wav": {"type": "audio", "deliver": True, "optional": True}} if step.get("keep_audio", True) else {}


def validate(step):
    clips = step.get("clips")
    if not isinstance(clips, list) or not clips:
        raise ValueError("clips needs a nonempty list of video, frames.json or PNG directory inputs")
    if not re.fullmatch("#[0-9a-fA-F]{6}", step.get("background") or "#000000"):
        raise ValueError("background needs #rrggbb")
    start = step.get("start", 0)
    end = step.get("end")
    if end is not None and end <= start:
        raise ValueError("end must be greater than start")
    for key in ("width", "height"):
        val = step.get(key)
        if val is not None and val % 2 != 0:
            raise ValueError(f"{key} must be an even integer for YUV420p encoding")
    cuts = step.get("cuts")
    if cuts is not None:
        if not isinstance(cuts, list) or not cuts:
            raise ValueError("cuts must be a nonempty list of segment objects when set")
        allowed = {key.removesuffix("?") for key in CUT_FIELDS}
        for idx, item in enumerate(cuts):
            if not isinstance(item, dict):
                raise ValueError(f"cuts[{idx}] must be an object")
            extra = set(item) - allowed
            if extra:
                raise ValueError(f"cuts[{idx}] has unsupported keys {sorted(extra)}. Use clip (zero-based), start/end (seconds), speed, or reverse.")
            c_idx = item.get("clip", min(idx, len(clips) - 1))
            if type(c_idx) is not int or not 0 <= c_idx < len(clips):
                raise ValueError(f"cuts[{idx}].clip must be an integer in 0..{len(clips) - 1}")
            cs = item.get("start", 0)
            if not _num(cs) or cs < 0:
                raise ValueError(f"cuts[{idx}].start must be >= 0")
            ce = item.get("end")
            if ce is not None and (not _num(ce) or ce <= cs):
                raise ValueError(f"cuts[{idx}].end must exceed start")
            sp = item.get("speed", 1.0)
            if not _num(sp) or not 0.1 <= sp <= 10.0:
                raise ValueError(f"cuts[{idx}].speed must be in 0.1..10.0")
            if "reverse" in item and type(item["reverse"]) is not bool:
                raise ValueError(f"cuts[{idx}].reverse must be boolean")
