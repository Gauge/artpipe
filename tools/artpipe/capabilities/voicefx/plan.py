from sample_audio import number


def validate(step):
    if step["lowpass_hz"] and step["lowpass_hz"] <= step["highpass_hz"]:
        raise ValueError("lowpass_hz must exceed highpass_hz")
    for layer in step["layers"]:
        if (not isinstance(layer, dict) or set(layer) - {"gain", "delay_ms", "ring_hz"}
                or not number(layer.get("gain")) or not number(layer.get("delay_ms"), 0)
                or not number(layer.get("ring_hz", 0), 0)):
            raise ValueError("layer needs gain, nonnegative delay_ms and optional ring_hz")


def outputs(step):
    return {name + ".json": {"type": kind, "deliver": True}
            for name, kind in (("mouth", "mouthcues"), ("cues", "cues")) if name in step}
