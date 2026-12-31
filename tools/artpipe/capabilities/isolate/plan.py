"""Select the separator and matching stems before looking at the waveform."""

MUSIC = ("drums", "bass", "other", "voice")
ENGINES = {"speech": ("deepfilternet3", "gtcrn"), "music": ("bsroformer", "htdemucs")}      # the default first


def engine(step):
    return step.get("engine") or ENGINES[step.get("mode", "speech")][0]


def install_options():
    return [{"engine": "gtcrn"}, {"mode": "music"}, {"mode": "music", "engine": "htdemucs"}]


def needs(step):
    return {"packages": ["numpy", "scipy", "torch", "einops", "safetensors"]} if engine(step) == "bsroformer" else {}


def weights(step, locks):
    return [row for row in locks if row["group"] == engine(step)]


def seconds(step):
    """From a few seconds of input to a song of three minutes. On one processor thread 8 to 10 s of music took
    30 to 99 s with bsroformer and 8 to 18 s with htdemucs, and 12 s of speech about 1 s."""
    return {"bsroformer": (30, 1800), "htdemucs": (10, 330)}.get(engine(step), (1, 45))


def outputs(step):
    stems = MUSIC[:-1] if step["mode"] == "music" else ("harmonic", "percussive")
    return {name + ".wav": {"type": "audio", "deliver": True} for name in stems}


def validate(step):
    mode = step.get("mode", "speech")
    if engine(step) not in ENGINES[mode]:
        raise ValueError(f"engine {step['engine']} is not for mode {mode}. Use {' or '.join(ENGINES[mode])}")
    if mode == "music":
        if "reference" in step:
            raise ValueError("Use references for music, in drums, bass, other, voice order")
        if "references" in step and len(step["references"]) != len(MUSIC):
            raise ValueError("Supply four references in drums, bass, other, voice order")
        if "min_sdr_db" in step and "references" not in step:
            raise ValueError("min_sdr_db requires music references")
    else:
        if "references" in step:
            raise ValueError("Use reference for speech")
        if "min_sdr_db" in step and "reference" not in step:
            raise ValueError("min_sdr_db needs a clean voice reference")
