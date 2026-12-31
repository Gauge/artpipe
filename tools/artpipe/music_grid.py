"""Fixed-tempo music timing shared by adaptive playback and symbolic scores."""

from fractions import Fraction
import math
import wave


RATE = 48000


def number(value, field, low=0, high=math.inf):
    if type(value) not in (int, float) or not low <= value <= high or not math.isfinite(value):
        raise ValueError(f"Invalid {field}: {value!r}")
    return value


class Grid:
    """Round absolute positions once, including when BPM does not divide the sample rate."""

    def __init__(self, step):
        meter = step["meter"]
        if (len(meter) != 2 or any(type(v) != int for v in meter)
                or not 1 <= meter[0] <= 32 or meter[1] not in (1, 2, 4, 8, 16, 32)):
            raise ValueError("meter expects [1..32, power of two from 1..32]")
        self.quarters = Fraction(meter[0] * 4, meter[1])
        self.samples = RATE * 60 / Fraction(str(step["bpm"]))

    def frame(self, quarters):
        return round(quarters * self.samples)

    def bar(self, index):
        return self.frame(index * self.quarters)


def write_pcm(path, samples):
    """Write normalized float audio as WAV. Leave rail detection to the shared gates."""
    import numpy as np
    if not np.isfinite(samples).all():
        raise ValueError("Non-finite audio")
    data = np.rint(samples * 32768).clip(-32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wav:
        wav.setparams((samples.shape[1], 2, RATE, 0, "NONE", ""))
        wav.writeframes(data.tobytes())


def aligned(path, frames, channels):
    with wave.open(str(path), "rb") as wav:
        return (wav.getframerate(), wav.getnframes(), wav.getnchannels()) == (RATE, frames, channels)
