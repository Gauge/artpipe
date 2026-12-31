"""Stdlib-only validation for mixpreview timeline, bus gains and ducking."""
import math

BUSES = ("dialogue", "effects", "music")
NESTED = {
    "bus_gains_db": {name + "?": "num" for name in BUSES},
    "ducking": {"enabled?": "bool", "source?": "str", "targets?": ["str"], "threshold_db?": "num",
                "reduction_db?": "num", "attack_ms?": "num", "hold_ms?": "num", "release_ms?": "num"},
    "placements": [{"bus": "str", "clip?": "int", "start_s?": "num", "gain_db?": "num", "pan?": "num",
                    "fade_in_ms?": "num", "fade_out_ms?": "num", "loop?": "bool",
                    "duration_s?": ("num", "null"), "label?": "str"}],
}
CONDITIONS = {"bus": BUSES, "clip": "zero-based index on that bus"}
DUCK_KEYS = {"enabled", "source", "targets", "threshold_db", "reduction_db", "attack_ms", "hold_ms", "release_ms"}
PLACE_KEYS = {"bus", "clip", "start_s", "gain_db", "pan", "fade_in_ms", "fade_out_ms", "loop", "duration_s", "label"}


def _is_num(value):
    return type(value) in (int, float) and math.isfinite(value)


def validate(step):
    counts = {bus: len(step.get(bus) or []) for bus in BUSES}
    if sum(counts.values()) == 0:
        raise ValueError("mixpreview requires at least one clip in dialogue, effects or music")
    if "sequential" in step and type(step["sequential"]) is not bool:
        raise ValueError("sequential must be boolean")

    gains = step["bus_gains_db"]
    extra_g = set(gains) - set(BUSES)
    if extra_g:
        raise ValueError(f"bus_gains_db has unknown buses {sorted(extra_g)}")
    for bus, val in gains.items():
        if not _is_num(val) or not -60.0 <= val <= 24.0:
            raise ValueError(f"bus_gains_db.{bus} must be in [-60, 24]")

    duck = step["ducking"]
    extra_d = set(duck) - DUCK_KEYS
    if extra_d:
        raise ValueError(f"ducking has unsupported keys {sorted(extra_d)}")
    if "enabled" in duck and type(duck["enabled"]) is not bool:
        raise ValueError("ducking.enabled must be boolean")
    if "source" in duck and duck["source"] not in BUSES:
        raise ValueError(f"ducking.source must be one of {list(BUSES)}")
    if "targets" in duck:
        targets = duck["targets"]
        if not isinstance(targets, list) or not targets or any(t not in BUSES for t in targets):
            raise ValueError(f"ducking.targets must be a nonempty list of {list(BUSES)}")
    if "threshold_db" in duck and (not _is_num(duck["threshold_db"]) or not -90.0 <= duck["threshold_db"] <= 0.0):
        raise ValueError("ducking.threshold_db must be in [-90, 0]")
    if "reduction_db" in duck and (not _is_num(duck["reduction_db"]) or not 0.0 <= duck["reduction_db"] <= 48.0):
        raise ValueError("ducking.reduction_db must be in [0, 48]")
    for key, hi in (("attack_ms", 2000.0), ("hold_ms", 5000.0), ("release_ms", 5000.0)):
        if key in duck and (not _is_num(duck[key]) or not 0.0 <= duck[key] <= hi):
            raise ValueError(f"ducking.{key} must be in [0, {hi}]")
    src_bus = duck.get("source", "dialogue")
    tgt_buses = duck.get("targets", ["music"])
    if duck.get("enabled", False) and src_bus in tgt_buses:
        raise ValueError("ducking.targets cannot include ducking.source")

    placements = step.get("placements")
    if placements is not None:
        if not placements:
            raise ValueError("placements must be a nonempty list when supplied")
        for idx, item in enumerate(placements):
            if not isinstance(item, dict):
                raise ValueError(f"placements[{idx}] must be an object")
            extra_p = set(item) - PLACE_KEYS
            if extra_p:
                raise ValueError(f"placements[{idx}] has unsupported keys {sorted(extra_p)}")
            bus = item.get("bus")
            if bus not in BUSES:
                raise ValueError(f"placements[{idx}].bus must be one of {list(BUSES)}")
            clip_idx = item.get("clip", 0)
            if type(clip_idx) is not int or not 0 <= clip_idx < counts[bus]:
                raise ValueError(f"placements[{idx}].clip={clip_idx} out of range for bus {bus} ({counts[bus]} clips)")
            start_s = item.get("start_s", 0.0)
            if not _is_num(start_s) or start_s < 0.0:
                raise ValueError(f"placements[{idx}].start_s must be nonnegative")
            if "gain_db" in item and (not _is_num(item["gain_db"]) or not -60.0 <= item["gain_db"] <= 24.0):
                raise ValueError(f"placements[{idx}].gain_db must be in [-60, 24]")
            if "pan" in item and (not _is_num(item["pan"]) or not -1.0 <= item["pan"] <= 1.0):
                raise ValueError(f"placements[{idx}].pan must be in [-1, 1]")
            for fkey in ("fade_in_ms", "fade_out_ms"):
                if fkey in item and (not _is_num(item[fkey]) or not 0.0 <= item[fkey] <= 10000.0):
                    raise ValueError(f"placements[{idx}].{fkey} must be in [0, 10000]")
            if "loop" in item and type(item["loop"]) is not bool:
                raise ValueError(f"placements[{idx}].loop must be boolean")
            if "duration_s" in item and item["duration_s"] is not None:
                if not _is_num(item["duration_s"]) or item["duration_s"] <= 0.0:
                    raise ValueError(f"placements[{idx}].duration_s must be positive or null")
            if "label" in item and (not isinstance(item["label"], str) or not item["label"].strip()):
                raise ValueError(f"placements[{idx}].label must be nonempty text")
