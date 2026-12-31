"""Small common PCM operations for offline sample timelines."""
import math
import wave


def number(value, low=-math.inf, high=math.inf):
    return type(value) in (int, float) and math.isfinite(value) and low <= value <= high


def check_clips(indices, count):
    if (not isinstance(indices, list) or not indices or
            any(type(i) != int or not 0 <= i < count for i in indices)):
        raise ValueError("clips needs a nonempty list of zero-based sample indices")


def sample(path, rate):
    import numpy as np
    from wavcheck import read_wav16
    data, source_rate = read_wav16(path)
    audio = data.astype(np.float32) / 32768
    if source_rate != rate:
        from scipy.signal import resample_poly
        g = math.gcd(rate, source_rate)
        audio = resample_poly(audio, rate // g, source_rate // g, axis=0)
    return audio


def stereo(audio, pan):
    import numpy as np
    angle = (pan + 1) * math.pi / 4
    gains = np.array([math.cos(angle), math.sin(angle)], dtype=np.float32)
    if audio.shape[1] == 2:
        gains = np.minimum(1, gains * math.sqrt(2))
    return audio * gains


def gain_for(*tracks):
    import numpy as np
    peak = max(float(np.abs(track).max()) for track in tracks)
    if not math.isfinite(peak):
        raise ValueError("non-finite audio")
    return min(1, (32766 / 32768) / peak) if peak else 1


def write(path, audio, rate, gain):
    import numpy as np
    pcm = np.rint(audio * (32768 * gain))
    if not np.isfinite(pcm).all() or np.max(np.abs(pcm)) > 32766:
        raise ValueError("invalid PCM level")
    with wave.open(str(path), "wb") as out:
        out.setparams((audio.shape[1], 2, rate, 0, "NONE", ""))
        out.writeframes(pcm.astype("<i2").tobytes())
    return path
