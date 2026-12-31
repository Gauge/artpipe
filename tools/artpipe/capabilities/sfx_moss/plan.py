"""Keep MOSS duration accounting identical in planning and export."""
import audioloop
import model_profiles as profiles

PROMPT_FACTS = {"moss": profiles.PROMPT_FACTS["moss"]}


def frames(step):
    length = round(step["seconds"] * 48000)
    fade = min(length // 4, round(48 * audioloop.DEFAULTS["crossfade_ms"])) if step["loop"] else 0
    return length, fade


MAX_DIRECT_LOOP_S = round((30 * 48000 - round(48 * audioloop.DEFAULTS["crossfade_ms"])) / 48000, 2)
MAX_AMBIENCELOOP_S = round((30.0 - audioloop.DEFAULTS["crossfade_ms"] / 1000.0) / 2.0, 2)


def validate(step):
    if sum(frames(step)) > 30 * 48000:
        raise ValueError(
            f"MOSS supports 30 seconds including loop overlap; longest direct sfx_moss loop is "
            f"{MAX_DIRECT_LOOP_S:g} s (ambienceloop up to {MAX_AMBIENCELOOP_S:g} s)"
        )
    if step.get("trim_db") is not None and step["loop"]:
        raise ValueError("trim_db is for one-shots. Loops keep their length")
    if step.get("trim_start") and step["loop"]:
        raise ValueError("trim_start is for one-shots. Loops keep their length")
    if step.get("trim_start") and step.get("trim_db") is not None:
        raise ValueError("use either trim_start or trim_db, not both")


def needs(step):
    return {"group": step["device"]}
