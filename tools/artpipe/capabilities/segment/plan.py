"""Planning and capability-table validation for the `segment` building block (block 4)."""

import json
import re
from pathlib import Path
import segment


def _is_tracking(step) -> bool:
    if step.get("track"):
        return True
    inp = step.get("input", "")
    return isinstance(inp, str) and bool(inp) and not inp.startswith(("@", "$")) and (segment._runtime_home() / Path(inp)).is_dir()


def missing_model_groups(step):
    """Use the runner's local discovery, then let inventory find any lock-backed repair."""
    parts = segment.normalize_parts(step.get("parts"), step.get("vocabulary"))
    sam2 = step.get("sam2_variant", "large")
    engine = step.get("engine", segment.DEFAULT_ENGINE)
    tracking = _is_tracking(step)
    groups = []
    if not tracking or any(p.get("box") is None for p in parts):
        groups.extend(segment.engine_weights(engine, sam2, step.get("dino_variant", "mm_large")))
    if tracking:
        groups.append(segment.sam2_folder_name(sam2))
    yield from absent(groups, "Supply a source-sized mask, or use engine=sam2 with boxes/points and "
                              "sam2_variant=small. See ./art route segment.")


def absent(groups, fallback):
    """(group, what is wrong, fallback) for every model folder that is not here."""
    for group in dict.fromkeys(groups):
        try:
            if group == "sam3":
                segment.find_sam3_weights()
                segment.find_sam3_code()
            else:
                segment.find_model_dir(group)
        except FileNotFoundError as exc:
            yield group, str(exc), fallback


def validate(step):
    parts_raw = step.get("parts")
    vocab_raw = step.get("vocabulary")
    if parts_raw is None and vocab_raw is None:
        raise ValueError("segment requires 'parts' (mapping of part IDs to prompts/boxes/points) or 'vocabulary' (list)")

    threshold = float(step.get("threshold", segment.DEFAULT_THRESHOLD))
    min_threshold = float(step.get("min_threshold", segment.DEFAULT_MIN_THRESHOLD))
    if min_threshold > threshold:
        raise ValueError(f"min_threshold ({min_threshold}) must not exceed threshold ({threshold})")

    normalized = segment.normalize_parts(parts_raw, vocab_raw)
    engine = step.get("engine", segment.DEFAULT_ENGINE)
    mask_mode = step.get("mask_mode", "hard")
    tracking = _is_tracking(step)
    if step.get("depth") and (tracking or step.get("overlap", "over_under") != "over_under"):
        raise ValueError("segment depth is for over_under on a still image")

    if tracking and any("member" in part for part in normalized):
        raise ValueError(segment.JOINED_STILL)

    support = segment.check_engine_support(
        engine,
        normalized,
        has_vocabulary=vocab_raw is not None,
        tracking=tracking,
        mask_mode=mask_mode,
    )
    if not support["ok"]:
        raise ValueError(json.dumps(support, separators=(",", ":")))


# Locked install groups per engine (install.lock.json). Other engines read weights a caller staged.
WEIGHTS = {"sam3": ("sam3",), "florence2": ("florence-2-large-ft",), "florence2_sam2": ("florence-2-large-ft",)}


def weights(step, locks):
    groups = WEIGHTS.get(step.get("engine", segment.DEFAULT_ENGINE), ())
    return [row for row in locks if row["group"] in groups]


def needs(step):
    device = step.get("device", "auto")
    if device == "cpu":
        return {"group": "cpu"}
    if _is_tracking(step) and device == "auto":
        parts = segment.normalize_parts(step.get("parts"), step.get("vocabulary"))
        if parts and all(p.get("box") is not None for p in parts):
            return {"group": "cpu"}
    return {"group": "cuda"}


def install_options():
    return [{"engine": "florence2"}]


def _part_masks(step):
    extra = {}
    parts_raw = step.get("parts")
    if isinstance(parts_raw, dict):
        used = set()
        for idx, name in enumerate(parts_raw):
            safe = re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(name)).strip("_") or f"part_{idx + 1}"
            fname = f"{safe}.png"
            if fname in used:
                fname = f"{safe}_{idx + 1}.png"
            used.add(fname)
            extra[f"masks/{fname}"] = {"type": "image", "deliver": False}
    return extra


def outputs(step):
    if _is_tracking(step):
        return {"tracks.json": {"type": "json", "deliver": True}}
    return _part_masks(step)


def outputs_from_inputs(step, resolve):
    if step.get("track", False) or not step.get("input") or str(step["input"]).startswith("$"):
        return {}
    path = resolve(step["input"])
    if path is not None and Path(path).is_dir():
        return {**{leaf: None for leaf in _part_masks(step)}, "tracks.json": {"type": "json", "deliver": True}}
    return {}
