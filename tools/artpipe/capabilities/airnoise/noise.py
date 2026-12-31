"""Room tone and wind made from filtered noise. Every sample repeats exactly after the last one."""


def shaped(frames, rate, power, rng):
    """Stereo noise with this power over frequency, periodic in `frames`"""
    import numpy as np

    freq = np.fft.rfftfreq(frames, 1 / rate)
    size = np.sqrt(power(np.maximum(freq, 1)))
    size[0] = 0
    both = rng.normal(size=(3, len(freq))) + 1j * rng.normal(size=(3, len(freq)))
    sides = np.stack([both[0] * .8 + both[1] * .6, both[0] * .8 + both[2] * .6])      # a common middle keeps mono intact
    out = np.fft.irfft(sides * size, frames, axis=1).T
    return out / np.sqrt(np.mean(out ** 2))


def band(low, high, tilt=0):
    return lambda f: f ** tilt / (1 + (low / f) ** 4) / (1 + (f / high) ** 4)


def gusts(frames, rate, rng):
    """0 to 1, slow and periodic: swells of about 4 to 24 seconds"""
    import numpy as np

    seconds = frames / rate
    t = np.arange(frames) / frames
    curve = sum(rng.normal() / n ** .5 * np.cos(2 * np.pi * (n * t + rng.random())) for n in range(1, max(2, round(seconds / 4)) + 1))
    return (curve - curve.min()) / max(np.ptp(curve), 1e-9)


def make(kind, frames, rate, seed):
    import numpy as np

    rng = np.random.default_rng(seed)
    if kind == "room":
        return shaped(frames, rate, band(150, 1500, -1), rng)
    swell = gusts(frames, rate, rng)[:, None]
    # A gust gets brighter as it gets louder.
    return sum(shaped(frames, rate, band(low, 2 * low), rng) * level * (.25 + .75 * swell) ** rise
               for low, level, rise in ((180, 1, .8), (360, .7, 1.3), (720, .35, 2), (1440, .14, 3)))
