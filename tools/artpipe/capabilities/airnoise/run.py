"""Wind and room tone made from filtered noise, which the sound models seldom make cleanly."""
import json
import wave

import audioqa
from capabilities.airnoise import noise

LEVEL = {"wind": -26, "room": -48}      # LUFS. A room tone as loud as a wind is heard as a cabin or a fan.


def run(step, dest, resolve, render):
    import numpy as np

    rate = step["rate"]
    frames = round(step["seconds"] * rate)
    target = step.get("target_lufs")        # an unset option is absent from the step
    target = LEVEL[step["sound"]] if target is None else target
    sound = noise.make(step["sound"], frames, rate, step["seed"]) * .05
    sound *= 10 ** ((target - audioqa.measure_loudness(sound, rate)["integrated_lufs"]) / 20)
    peak = float(np.abs(sound).max())
    if peak > .9:
        raise ValueError(f"target_lufs {target} would clip. Use at most {target + 20 * np.log10(.9 / peak):.1f}")
    path = dest / "loop.wav"
    with wave.open(str(path), "wb") as out:
        out.setparams((2, 2, rate, 0, "NONE", ""))
        out.writeframes(np.rint(sound * 32767).astype("<i2").tobytes())
    (dest / "audio.json").write_text(json.dumps(
        {"made": "filtered noise", "sound": step["sound"], "seed": step["seed"], "sample_rate": rate, "target_lufs": target,
         "loop_samples": [0, frames]}, indent=2) + "\n", encoding="utf-8")
    return path
