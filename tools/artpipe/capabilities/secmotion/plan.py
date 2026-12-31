"""Stdlib-only planning validation for secmotion."""
import math

EASES = ("smooth", "linear", "hold")
CHANNELS = ("angle", "x", "y")


def _num(v):
    return type(v) in (int, float) and math.isfinite(v)


def validate(step):
    cs = step.get("canvas_size", [256, 256])
    if not isinstance(cs, list) or len(cs) != 2 or any(type(v) is not int or not 32 <= v <= 2048 for v in cs):
        raise ValueError("canvas_size must be [width,height] integers in 32..2048")
    if "input" not in step and not step.get("bones"):
        raise ValueError("provide input rig JSON or a nonempty bones list")
    bones = step.get("bones")
    if bones is not None:
        if not bones:
            raise ValueError("bones must be a nonempty list")
        names = set()
        for i, b in enumerate(bones):
            if not isinstance(b, dict) or not isinstance(b.get("name"), str) or not b["name"].strip():
                raise ValueError(f"bones[{i}] needs a nonempty name")
            if b["name"] in names:
                raise ValueError(f"duplicate bone {b['name']}")
            names.add(b["name"])
            if not _num(b.get("length", 20)) or b.get("length", 20) <= 0:
                raise ValueError(f"bones[{i}].length must be positive")
            if b.get("ease", "smooth") not in EASES:
                raise ValueError(f"bones[{i}].ease must be in {EASES}")
        for b in bones:
            if b.get("parent") is not None and b["parent"] not in list(names):
                raise ValueError(f"bone {b['name']} references unknown parent {b['parent']}")
    ik_names = set()
    for i, ch in enumerate(step.get("ik_chains") or []):
        if not isinstance(ch, dict) or not isinstance(ch.get("name"), str) or not ch["name"].strip():
            raise ValueError(f"ik_chains[{i}] needs a nonempty name")
        ik_names.add(ch["name"])
        for req in ("upper", "lower"):
            if not isinstance(ch.get(req), str) or not ch[req].strip():
                raise ValueError(f"ik_chains[{i}] requires {req} bone name")
            if bones is not None and ch[req] not in names:
                raise ValueError(f"ik_chains[{i}].{req} references unknown bone {ch[req]}")
        if ch.get("bend", 1) not in (-1, 1):
            raise ValueError(f"ik_chains[{i}].bend must be -1 or 1")
        if not _num(ch.get("weight", 1.0)) or not 0 <= ch.get("weight", 1.0) <= 1:
            raise ValueError(f"ik_chains[{i}].weight must be in 0..1")
        tkeys = ch.get("target_keys")
        if not isinstance(tkeys, list) or not tkeys:
            raise ValueError(f"ik_chains[{i}].target_keys must be a nonempty list")
    for i, fl in enumerate(step.get("foot_locks") or []):
        if not isinstance(fl, dict) or not isinstance(fl.get("chain"), str) or not fl["chain"].strip():
            raise ValueError(f"foot_locks[{i}] needs chain name")
        if step.get("ik_chains") is not None and fl["chain"] not in ik_names:
            raise ValueError(f"foot_locks[{i}].chain references unknown IK chain {fl['chain']}")
        if not _num(fl.get("ground_y")):
            raise ValueError(f"foot_locks[{i}] needs finite ground_y")
        ranges = fl.get("lock_frames")
        if not isinstance(ranges, list) or not ranges:
            raise ValueError(f"foot_locks[{i}].lock_frames must be a nonempty list of [start,end] pairs")
        for r in ranges:
            if not isinstance(r, list) or len(r) != 2 or any(type(v) is not int or v < 0 for v in r):
                raise ValueError(f"foot_locks[{i}].lock_frames entries must be [start,end] nonnegative ints")
    for i, sp in enumerate(step.get("springs") or []):
        if not isinstance(sp, dict) or not isinstance(sp.get("name"), str) or not sp["name"].strip():
            raise ValueError(f"springs[{i}] needs a nonempty name")
        if type(sp.get("links")) is not int or not 1 <= sp["links"] <= 32:
            raise ValueError(f"springs[{i}].links must be an int in 1..32")
        if not _num(sp.get("link_length")) or sp["link_length"] <= 0:
            raise ValueError(f"springs[{i}].link_length must be positive")
        if bones is not None and sp.get("parent") not in list(names):
            raise ValueError(f"springs[{i}].parent references unknown bone {sp.get('parent')}")
    for i, st in enumerate(step.get("settling") or []):
        if not isinstance(st, dict) or not isinstance(st.get("bone"), str):
            raise ValueError(f"settling[{i}] needs bone name")
        if bones is not None and st["bone"] not in names:
            raise ValueError(f"settling[{i}].bone references unknown bone {st['bone']}")
        if st.get("channel", "angle") not in CHANNELS:
            raise ValueError(f"settling[{i}].channel must be in {CHANNELS}")
        if not _num(st.get("frequency", 3.0)) or st.get("frequency", 3.0) <= 0:
            raise ValueError(f"settling[{i}].frequency must be positive")
        if not _num(st.get("damping_ratio", 0.45)) or st.get("damping_ratio", 0.45) <= 0:
            raise ValueError(f"settling[{i}].damping_ratio must be positive")
