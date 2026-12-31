"""Planning, validation and offline Qwen3-TTS Base dependencies for `voicefill`."""

from model_records import lock_rows
from capabilities.cast.plan import CODES


def validate(step):
    lang = step.get("language", "English")
    if lang not in CODES:
        raise ValueError(f"Choose language from {list(CODES)}, got {lang!r}")
    for field in ("find", "replace"):
        val = step.get(field)
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"{field} must be a non-empty word, phrase or sentence")
    transcript = step.get("transcript")
    if transcript is not None and (not isinstance(transcript, str) or not transcript.strip()):
        raise ValueError("transcript must be a non-empty string when provided")
    occ = step.get("occurrence", 1)
    if isinstance(occ, bool) or not isinstance(occ, int) or not (1 <= occ <= 1000):
        raise ValueError("occurrence must be an integer between 1 and 1000")
    dev = step.get("device", "cuda")
    if dev not in ("cuda", "cpu"):
        raise ValueError("device must be 'cuda' or 'cpu'")


def weights(step, locks):
    return lock_rows("workflows/artpipe/cast.lock.json")


def needs(step):
    return {"group": "qwen-" + step.get("device", "cuda")}
