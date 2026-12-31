from sample_audio import check_clips, number

NESTED = {"layers": [{"clips": ["int"], "interval_s?": "num[2]", "pan?": "num", "envelope?": ["num[2]"]}]}


def validate(step):
    if not step["layers"] or round(step["seconds"] * step["rate"]) < 1:
        raise ValueError("use at least one layer and one sample frame")
    if "highpass_hz" in step and not number(step["highpass_hz"], 0, 2000):
        raise ValueError("highpass_hz must be between 0 and 2000")
    if "target_lufs" in step and not number(step["target_lufs"], -70, 0):
        raise ValueError("target_lufs must be between -70 and 0")
    for layer in step["layers"]:
        if not isinstance(layer, dict) or set(layer) - {"clips", "interval_s", "pan", "envelope"}:
            raise ValueError("expected layer with clips and optional interval_s, pan, envelope")
        check_clips(layer.get("clips"), len(step["samples"]))
        if not number(layer.get("pan", 0), -1, 1):
            raise ValueError("pan must be between -1 and 1")
        if "interval_s" in layer:
            gap = layer["interval_s"]
            if (not isinstance(gap, list) or len(gap) != 2 or not number(gap[0], 1 / step["rate"])
                    or not number(gap[1], gap[0])):
                raise ValueError("interval_s expects increasing bounds of at least one frame")
        elif len(layer["clips"]) != 1:
            raise ValueError("use a single clip for a looping bed")
        points = layer.get("envelope", [[0, 1]])
        if not isinstance(points, list) or not points:
            raise ValueError("expected gain envelope points")
        previous = -1
        for pair in points:
            if (not isinstance(pair, list) or len(pair) != 2 or not number(pair[0], 0, step["seconds"])
                    or pair[0] <= previous or not number(pair[1], 0)):
                raise ValueError("use increasing [seconds, nonnegative gain] pairs")
            previous = pair[0]


def outputs(step):
    return {f"stems/{i}.wav": {"type": "audio", "deliver": True} for i in range(len(step["layers"]))}
