"""Conservative finishing for generated still briefs."""
import hashlib
import math

import job_timing
import model_profiles as profiles
from visual_review import default_mode, validate_mode

CEILING_SECONDS = 120
CEILING_MEANING = ("The ceiling uses the whole brief's upper runtime estimate on this machine, "
                   "including model loads and cold start and excluding queue or lock wait, "
                   "and leaves out the check and clean-up that would exceed it, never the size. Vision review of the delivered still is estimated separately.")
OPTIONS = ("finish", "deliverable_size", "runtime_ceiling_seconds", "vision_mode")
DRAW_GOALS = frozenset((*profiles.DRAW, "sprite"))
GOALS = DRAW_GOALS | {"cutout"}


def step_id(base, suffix):
    size = 62 - len(suffix)
    if len(base) > size:
        digest = hashlib.sha256(base.encode()).hexdigest()[:12]
        base = f"{base[:size - len(digest) - 1]}_{digest}"
    return f"{base}_{suffix}"


def settings(goal, spec):
    if goal not in GOALS:
        return {}
    return {key: spec.pop(key) for key in OPTIONS if key in spec}


def finishes(source):
    """Whether this kind of output gets finishing: one plain picture."""
    return source["kind"] in (*profiles.DRAW, "cutout") and source.get("batch_size", 1) <= 1 and not (
        {"views", "optical_sizes", "image_formats", "ktx2", "tileable"} & source.keys())


def left_out(briefs, steps):
    """{step: what the ceiling took away}, for plan and result. The size a brief asks for is never left out."""
    kinds, found = {step["id"]: step for step in steps}, {}
    for key, brief in (briefs or {}).items():
        source = kinds.get(f"{key}_cutout") if brief.get("goal") == "sprite" else kinds.get(key)
        if (not source or brief.get("goal") not in GOALS or brief.get("finish") is not True or not finishes(source)
                or step_id(key, "touchup") in kinds):
            continue
        gone = "the clean-up" if step_id(key, "review") in kinds else "the check for specks and thin rims and their clean-up"
        found[key] = (f"left out {gone}: this machine may need more than "
                      f"{brief.get('runtime_ceiling_seconds', CEILING_SECONDS)} s for the whole brief. "
                      "Set a higher runtime_ceiling_seconds to have it, or finish:false to do without")
    return found


def append(chain, options, backend):
    first = chain[0]
    source = chain[-1] if len(chain) >= 2 and chain[-1]["kind"] == "cutout" else first
    kind = source["kind"]
    if not finishes(source) or not finishes(first):
        return
    mode = validate_mode(options["vision_mode"]) if "vision_mode" in options else default_mode()
    cutout = kind == "cutout" or source.get("cutout")
    # Finish only when the caller asks. Isolated alpha can be meaningful, even on a sprite.
    finish = options.get("finish")
    ceiling = options.get("runtime_ceiling_seconds", CEILING_SECONDS)
    target = options.get("deliverable_size")
    if "finish" in options and type(finish) is not bool:
        raise ValueError("finish must be true or false")
    if type(ceiling) not in (int, float) or not math.isfinite(ceiling) or ceiling <= 0:
        raise ValueError("runtime_ceiling_seconds must be positive and finite")
    if target is not None and (not isinstance(target, list) or len(target) != 2
                               or any(type(n) is not int or not 1 <= n <= 8192 for n in target)):
        raise ValueError("deliverable_size needs two pixel dimensions in 1..8192")
    if finish is False:
        return
    native = profiles.canvas_size(first) if first["kind"] in profiles.DRAW else ()
    if target is None:
        target = [1920, 1080] if first["kind"] == "background" and not (
            {"size", "width", "height"} & first.keys()) else list(native)
    base = first["id"]
    src_id = source["id"]
    seed = source["seed"]
    review = step_id(base, "review")
    last = step_id(base, "touchup")
    cleanup = {"islands": 2, "alpha_islands": True} if cutout else {"halo": 1}
    additions = [
        {"id": review, "kind": "qacheck", "seed": seed, "media": "image",
         "takes": {"source": f"@{src_id}"}, "finishing_check": "alpha_specks" if cutout else "skin_rim"},
        {"id": last, "kind": "edit", "seed": seed, "input": f"@{src_id}",
         "cleanup": {**cleanup, "review": f"@{review}"}},
    ]
    resize = None
    if tuple(target) != tuple(native):
        resize = {"id": step_id(base, "deliverable"), "kind": "upscale", "seed": seed,
                  "input": f"@{last}", "method": "lanczos", "target": target}
        additions.append(resize)
    from capacity import selections
    from model_registry import load_locks

    costs = selections(chain, load_locks())

    def fits(steps):
        return job_timing.estimate(chain + steps, backend, costs=costs)["seconds"][1] <= ceiling

    if finish is None:
        chain.extend([{**resize, "input": f"@{src_id}"}] if resize else [])
    elif fits(additions):
        chain.extend(additions)
    else:       # only the check and the clean-up can go, never the size
        sized = [{**resize, "input": f"@{src_id}"}] if resize else []
        chain.extend([additions[0], *sized] if fits([additions[0], *sized]) else sized)
    if mode:
        delivery = next(step for step in reversed(chain) if step["kind"] != "qacheck")
        chain.append({"id": step_id(base, "vision"), "kind": "qacheck", "seed": seed, "media": "image",
                      "takes": {"source": f"@{delivery['id']}"}, "vision_mode": mode})


def route():
    return {"default": ["Lanczos resize to deliverable_size (background without a size: 1920x1080)",
                        "a vision model's hint on the delivery, only with vision_mode or a model named for role gate; it decides nothing"],
            "finish": "Set finish:true to review and repair detached alpha specks on a cutout or thin pale skin rims on other pictures.",
            "added_seconds": {name: list(job_timing.CPU_RANGES[kind])
                              for name, kind in (("review", "finishing_review"), ("touchup", "cleanup"), ("resize", "upscale"))},
            "left_out": f"all with finish:false or in a steps job; check and clean-up, but never the size, when the job's upper "
                        f"time estimate exceeds runtime_ceiling_seconds ({CEILING_SECONDS}). The plan says so",
            "options": list(OPTIONS)}
