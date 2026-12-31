"""Give a one-shot piece of music its own ending at the asked length.

The music models wind up a varying few seconds before their take ends. Cutting at the asked length therefore
chops a phrase, and asking for the exact length leaves silence. A longer take is shortened (or a shorter one
lengthened) inside instead, by whole bars and where two places sound alike, so that the model's own ending stays.
"""
import re

HOP = 0.02  # seconds per level and feature frame
SILENT_DB = -45.0  # below the loud passages of the piece
DECAY_DB = -18.0  # a last sound that has died away this far may be faded out
FAINT_DB = -32.0  # a decay this quiet is hardly heard, however long it goes on
LOUD_DB = -12.0  # still loud in its last half second: chopped off, not ended
HOLE_S = 0.6
WINDOW_S = 0.8  # what has to sound alike on each side of a join
# Mean squared feature distance around a join, where 1 is two unrelated places of the same piece. In 228 real takes
# neighbouring bars that nobody touched differ by 0.75 (median), and the most alike tenth of them by 0.5.
JOIN_LIMIT = 0.30
BEAT_SLACK = 0.1  # how far off the bar a join may be, in beats
PAUSES = re.compile(r"\b(sparse|sparsely|pauses?|silences?|silent|staccato|stabs?|stop[- ]time|breaks?|minimal\w*|"
                    r"single notes?|hits?|stingers?|bells?|gongs?|chimes?|drops?)\b", re.I)


def levels(samples, rate):
    """Loudness per frame in dB below the loud passages."""
    import numpy as np
    n = max(1, round(HOP * rate))
    k = len(samples) // n
    if not k:
        return np.zeros(0)
    rms = np.sqrt(np.mean(samples[: k * n].astype(np.float64).reshape(k, n, -1) ** 2, axis=(1, 2)))
    loud = np.quantile(rms, 0.95)
    return 20 * np.log10(np.maximum(rms, 1e-9) / max(loud, 1e-9))


def quiet_spans(level, at_least):
    """(start, end) frames of the silences between sounds that last at least that many seconds."""
    import numpy as np
    on = np.flatnonzero(level > SILENT_DB)
    gaps = np.flatnonzero(np.diff(on) - 1 >= at_least / HOP)
    return [(int(on[i]) + 1, int(on[i + 1])) for i in gaps]


def music_end(level):
    """The frame where the piece is over, or None while it still plays at the end of the take."""
    import numpy as np
    on = np.flatnonzero(level > SILENT_DB)
    if not len(on):
        return 0
    end = int(on[-1]) + 1
    for start, stop in quiet_spans(level, 1.5):
        # A few sounds after a long silence are leftovers behind the ending, not music.
        if end - stop < min(3.0 / HOP, 0.15 * start):
            return start
    return None if len(level) - end < 0.1 / HOP else end


def last_note(level, end):
    """The frame from which only the decay of the last sound is left: at most a second of it that is still heard."""
    import numpy as np
    def last(limit):
        on = np.flatnonzero(level[:end] > limit)
        return int(on[-1]) + 1 if len(on) else 0
    return max(last(DECAY_DB), last(FAINT_DB) - round(1.0 / HOP))


def dies_away(level, end):
    """Whether the music gets quiet towards its end. A take that stops while it is still loud has no ending."""
    import numpy as np
    last = level[max(0, end - round(0.5 / HOP)): end]
    return bool(len(last)) and 10 * np.log10(np.mean(10 ** (last / 10))) <= LOUD_DB


def holes(level, prompt=""):
    """Silences inside a piece that neither the request nor the piece itself explains."""
    if PAUSES.search(prompt or ""):
        return []
    end = music_end(level)
    level = level[:end]
    end_frame = len(level)
    # A rest before the last chord belongs to the ending.
    found = [s for s in quiet_spans(level, HOLE_S) if s[1] < end_frame - 4.0 / HOP]
    # Many short rests are the character of the piece. A hole is an exception in it.
    rests = [s for s in quiet_spans(level, 0.2) if s not in found]
    if len(found) > 2 or len(rests) > 3:
        return []
    return found


def _features(samples, rate):
    """Spectrum per frame in 40 bands, each scaled to unit variance over the piece."""
    import numpy as np
    n, size = round(HOP * rate), 4096
    mono = samples.astype(np.float32).mean(axis=1)
    k = len(mono) // n
    pad = np.pad(mono, (size // 2, size))
    window = np.hanning(size).astype(np.float32)
    freq = np.fft.rfftfreq(size, 1 / rate)
    edges = np.geomspace(50, 12000, 41)
    edges = [int(np.searchsorted(freq, f)) for f in edges]
    out = np.empty((k, 40), np.float32)
    for a in range(0, k, 512):
        b = min(k, a + 512)
        frames = np.stack([pad[i * n: i * n + size] for i in range(a, b)]) * window
        power = np.abs(np.fft.rfft(frames, axis=1)) ** 2
        out[a:b] = np.stack([power[:, lo:max(hi, lo + 1)].mean(axis=1) for lo, hi in zip(edges, edges[1:])], axis=1)
    out = np.log10(out + out.max() * 1e-6)
    return (out - out.mean(axis=0)) / (out.std(axis=0) + 1e-3)


def _best_join(feat, lags, first, last, gaps=(), must=False, beat=None, bar=None):
    """The (cost, frame, lag) whose surroundings match best: `frame` continues at `frame + lag`.

    Taking out one of the `gaps` on the way is worth a slightly worse join, or required with `must`.
    With a known tempo only moves by whole bars count, or the accents would fall in the wrong place."""
    import numpy as np
    half = round(WINDOW_S / HOP)
    kernel = np.ones(2 * half + 1) / (2 * half + 1)
    best = None
    for lag in lags:
        if beat and (not round(lag / bar) or abs(lag - round(lag / bar) * bar) > BEAT_SLACK * beat):
            continue
        lo = max(first, half, half - lag)
        hi = min(last, len(feat) - half - 1, len(feat) - half - 1 - lag)
        if hi <= lo:
            continue
        a = feat[lo - half: hi + half + 1]
        b = feat[lo - half + lag: hi + half + 1 + lag]
        cost = np.convolve(np.mean((a - b) ** 2, axis=1) / 2, kernel, "valid")
        at = np.arange(lo, hi + 1)
        inside = np.any([(at <= start) & (at + lag >= stop) for start, stop in gaps], axis=0) if gaps else False
        rated = np.where(inside, cost * 0.75 - 0.01, np.inf if must else cost)
        i = int(np.argmin(rated))
        if rated[i] <= JOIN_LIMIT and (best is None or rated[i] < best[0]):
            best = (float(rated[i]), lo + i, lag, float(cost[i]))
    return best and best[1:]


def _join(samples, rate, at, lag):
    """samples[:at] followed by samples[at + lag:], lined up on the waveform and blended over 40 ms."""
    import numpy as np
    n, slack = round(0.04 * rate), round(0.012 * rate)
    left = samples[at - n // 2: at - n // 2 + n]
    base = at + lag - n // 2
    ref = left.mean(axis=1)
    shifts = [s for s in range(-slack, slack + 1, 4) if 0 <= base + s and base + s + n <= len(samples)]
    if len(left) < n or not shifts:
        return None
    score = [float(ref @ samples[base + s: base + s + n].mean(axis=1)) for s in shifts]
    base += shifts[int(np.argmax(score))]
    t = np.linspace(0, np.pi / 2, n, dtype=np.float32)[:, None]
    blend = left * np.cos(t) ** 2 + samples[base: base + n] * np.sin(t) ** 2
    return np.concatenate([samples[: at - n // 2], blend, samples[base + n:]])


def _fade(samples, rate, seconds):
    import numpy as np
    out = samples.copy()
    n = min(len(out), round(seconds * rate))
    out[len(out) - n:] *= (np.cos(np.linspace(0, np.pi, n, dtype=np.float32)) / 2 + 0.5)[:, None]
    return out


def finish(samples, length, rate, *, bpm=None, beats_per_bar=4, sung=False, prompt=""):
    """Return (samples, report): `length` samples with an ending, or fewer when the music is shorter.

    The report says how the piece ends: `natural`, or `fade` when nothing in it could be joined; and what was
    taken out or repeated. A sung piece is never joined, because that would drop or repeat words.
    """
    import numpy as np
    n = round(HOP * rate)
    slack = min(1.0, 0.1 * length / rate)  # the ending may come this early
    report = {"ending": "natural", "removed": [], "repeated": []}
    if not len(samples) or float(np.max(np.abs(samples))) < 1e-4:
        report["holes"] = [[0.0, round(min(len(samples), length) / rate, 2)]]
        return samples[:length], report
    level = levels(samples, rate)
    if not len(level):
        raise ValueError("Audio render is too short to measure its ending")
    start = int(np.argmax(level > SILENT_DB))
    # A lone sound before an early silence is no beginning.
    start = next((b for a, b in holes(level, prompt) if a - start < 1.0 / HOP), start)
    lead = start * n - round(0.015 * rate)
    if lead > round(0.12 * rate):
        samples = samples[lead:]
        level = levels(samples, rate)

    def join(lags, end, gaps=(), must=False):
        # The first bars and the ending itself stay whole.
        first, last = round(min(2.0, 0.15 * length / rate) / HOP), end - round(min(3.0, 0.2 * length / rate) / HOP)
        nonlocal samples, level
        lags = [lag for lag in lags if lag]
        if sung or not lags:
            return None
        beat = 60.0 / bpm / HOP if bpm else None
        best = _best_join(_features(samples, rate), lags, first, last - max(0, max(lags)), gaps, must,
                          beat, beat and beat * (beats_per_bar or 4))
        if best is None:
            return None
        at, lag, cost = best
        out = _join(samples, rate, at * n, lag * n)
        if out is None:
            return None
        samples, level = out, levels(out, rate)
        return {"at": round(at * HOP, 2), "seconds": round(abs(lag) * HOP, 2), "mismatch": round(cost, 3)}

    want = length // n
    early = round(slack / HOP)
    before = None  # the piece with its hole, in case it gets too short without it
    for _ in range(4):
        end = music_end(level)
        stop = len(level) if end is None else end
        gaps = holes(level, prompt)
        kind = "removed"
        note = end and last_note(level, end)
        ended = end is not None and dies_away(level, end)
        if ended and note > want:
            done = join(range(note - want, end - want + early - 2), end, gaps)
        elif ended and end < want - early - 5:
            kind, short, most = "repeated", want - end, round(0.6 * end)
            done = join(range(note - want, early - short - 2) if short <= most else range(-most, -most // 2), end)
        elif gaps and gaps[0][0] < want:
            size = gaps[0][1] - gaps[0][0]
            most = round((60.0 / bpm * (beats_per_bar or 4) * 4 if bpm else 2.5) / HOP)
            before = before or (samples, level, [*report["removed"]], [*report["repeated"]])
            done = join(range(size, size + most), stop, gaps[:1], must=True)
        else:
            break
        if not done:
            break
        report[kind].append(done)

    end = music_end(level)
    if before and (len(level) if end is None else end) < want - early - 5:
        samples, level, report["removed"], report["repeated"] = before
        end = music_end(level)
    ended = end is not None and dies_away(level, end)
    stop = length if end is None else min(length, end * n)
    if ended and last_note(level, end) * n <= length:
        # Keep the decay, then a click-free stop.
        out = _fade(samples[:stop], rate, 0.03 if end * n <= length else 0.4)
    else:
        bars = 120.0 / bpm * (beats_per_bar or 4) if bpm else 4.0
        report["ending"] = "fade"
        report["fade_seconds"] = round(min(max(bars, 3.0), 6.0, 0.25 * stop / rate), 2)
        out = _fade(samples[:stop], rate, report["fade_seconds"])
    if length - (early + 5) * n <= len(out) < length:  # silence only fills up to a second
        out = np.concatenate([out, np.zeros((length - len(out), samples.shape[1]), out.dtype)])
    final = levels(out, rate)
    report["holes"] = [[round(a * HOP, 2), round((b - a) * HOP, 2)] for a, b in holes(final, prompt)]
    return out, report
