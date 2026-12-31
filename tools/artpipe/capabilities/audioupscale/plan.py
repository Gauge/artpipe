"""Planning, validation and Apache-2.0 licence metadata for `audioupscale`."""

ENGINES = ("novasr",)
RATES = (44100, 48000)

NOVASR_LICENCE = {
    "engine": "novasr",
    "license": "Apache-2.0",
    "commercial_use": "yes",
    "commercial_outputs": "yes",
    "vram_mib": 0,
    "weights": ["models/novasr/NovaSR.safetensors"],
    "source": "https://huggingface.co/drbaph/NovaSR/resolve/10cc928e2126a6ee9564eb86ac736d111fdb3d5e/NovaSR.safetensors",
    "notice": "NovaSR Copyright 2025-2026 Yatharth Sharma (Apache-2.0).",
}


def weights(step, locks):
    return [row for row in locks if row["group"] == "novasr"]


def licence(step):
    return {"upscale": dict(NOVASR_LICENCE)}


def validate(step):
    eng = step.get("engine", "novasr")
    if eng not in ENGINES:
        raise ValueError(f"engine must be one of {ENGINES}, got {eng!r}")
    sr = step.get("sample_rate", 48000)
    if isinstance(sr, bool) or sr not in RATES:
        raise ValueError(f"sample_rate must be 44100 or 48000, got {sr!r}")
    xover = step.get("crossover_hz", 7400.0)
    if isinstance(xover, bool) or not isinstance(xover, (int, float)) or not (2500.0 <= float(xover) <= 8000.0):
        raise ValueError("crossover_hz must be between 2500 and 8000 Hz")
    gain = step.get("high_gain_db", 0.0)
    if isinstance(gain, bool) or not isinstance(gain, (int, float)) or not (-18.0 <= float(gain) <= 12.0):
        raise ValueError("high_gain_db must be between -18 and 12 dB")
    peak = step.get("peak_dbfs", -1.0)
    if isinstance(peak, bool) or not isinstance(peak, (int, float)) or not (-24.0 <= float(peak) <= -0.1):
        raise ValueError("peak_dbfs must be between -24 and -0.1 dBFS")
