"""Stdlib validation and dependency hooks for transcriptalign."""

from model_records import lock_rows


LANGUAGE_CODES = {
    "english": "en", "en": "en",
    "japanese": "ja", "ja": "ja", "jp": "ja",
    "korean": "ko", "ko": "ko", "kr": "ko",
    "chinese": "zh", "zh": "zh", "mandarin": "zh",
    "spanish": "es", "es": "es",
    "french": "fr", "fr": "fr",
    "german": "de", "de": "de",
    "italian": "it", "it": "it",
    "portuguese": "pt", "pt": "pt",
    "russian": "ru", "ru": "ru",
    "arabic": "ar", "ar": "ar",
    "hindi": "hi", "hi": "hi",
    "dutch": "nl", "nl": "nl",
    "polish": "pl", "pl": "pl",
    "turkish": "tr", "tr": "tr",
    "vietnamese": "vi", "vi": "vi",
    "thai": "th", "th": "th",
    "auto": None,
}


def normalize_language(value):
    if value is None:
        return None
    raw = value.strip().lower()
    if raw in LANGUAGE_CODES:
        return LANGUAGE_CODES[raw]
    prefix = raw.replace("_", "-").split("-", 1)[0]
    if prefix in LANGUAGE_CODES:
        return LANGUAGE_CODES[prefix]
    if len(prefix) == 2 and prefix.isalpha():
        return prefix
    raise ValueError(f"unsupported language {value!r}; pass an ISO-639-1 code or locale")


def outputs(step):
    import speech_fit
    return {"fitted.wav": {"type": "audio", "deliver": True}} if speech_fit.enabled(step) else {}


def validate(step):
    import speech_fit
    speech_fit.validate(step)
    if step.get("engine") == "energy":
        for key in ("max_error_rate", "max_mismatches", "min_matched_ratio"):
            if step.get(key) is not None:
                raise ValueError(f"{key} requires whisper because energy only estimates timing")
    if not step.get("text") and not step.get("cues"):
        raise ValueError("provide text or cues input for transcript alignment")
    if step.get("language") is not None:
        normalize_language(step["language"])


def needs(step):
    import speech_fit
    extra = {"commands": ["ffmpeg"]} if speech_fit.enabled(step) else {}
    if step.get("engine", "whisper") == "whisper":
        return {**extra, "group": "whisper-" + step.get("device", "cpu"), "packages": ["numpy", "scipy"], "cacheable": False}
    return {**extra, "group": "cpu", "packages": ["numpy"], "cacheable": True}


def weights(step, locks):
    """Inventory the local AudioQA package entry points and Whisper weights."""
    if step.get("engine", "whisper") == "energy":
        return []
    return lock_rows("tools/artpipe/capabilities/transcriptalign/audioqa.lock.json")


def route():
    return {"languages": sorted({v for v in LANGUAGE_CODES.values() if v}),
            "engines": ["whisper", "energy"]}
