"""Find a repeatable region in a PCM take, preserving its playback clock."""
from __future__ import annotations

import json
import math
from pathlib import Path
import wave

import wavcheck

FIELDS = "input mode bpm beats_per_bar bars seconds start_sample crossfade_ms split stems highpass_hz overlap target_lufs"
REQUIRED = "input"
DEFAULTS = {"mode": "auto", "beats_per_bar": 4, "crossfade_ms": 80, "ambience_highpass_hz": 80}
MAX_LOW_SHARE, HUM_HIGHPASS_HZ = .2, 300      # for highpass_hz "auto": quiet air above this share hums
MODES = ("auto", "music", "ambience")
_HZ = 200  # onset envelope clock, independent of the source sample rate


def validate(job: dict) -> None:
    if not isinstance(job, dict) or not isinstance(job.get("input"), str) or not job["input"].strip():
        raise ValueError("audioloop needs an input WAV")
    extras = set(job) - set(FIELDS.split()) - {"kind", "id", "seed"}
    if extras:
        raise ValueError(f"unsupported keys {sorted(extras)}")
    if type(job.get("split", False)) != bool:
        raise ValueError("split must be boolean")
    if type(job.get("overlap", False)) != bool:
        raise ValueError("overlap must be boolean")
    if "stems" in job and (not job.get("split") or not isinstance(job["stems"], list) or not job["stems"]
                           or not all(isinstance(s, str) and s.strip() for s in job["stems"])):
        raise ValueError("stems requires split=true and a list of audio paths")
    mode = job.get("mode", DEFAULTS["mode"])
    if mode not in MODES:
        raise ValueError(f"choose mode from {MODES}")
    if "highpass_hz" in job:
        hp = job["highpass_hz"]
        if hp != "auto" and (type(hp) not in (float, int) or not 0 <= hp <= 2000):
            raise ValueError('highpass_hz must be in 0..2000 or "auto"')
        if hp == "auto" and job.get("mode") != "ambience":
            raise ValueError('highpass_hz "auto" needs mode ambience')
    if "target_lufs" in job and job["target_lufs"] is not None:
        tl = job["target_lufs"]
        if type(tl) not in (float, int) or isinstance(tl, bool) or not -70 <= tl <= -5:
            raise ValueError("target_lufs must be in -70..-5")
    wavcheck.validate({k: job[k] for k in ("bpm", "beats_per_bar") if k in job})
    for key, low in (("bars", 1), ("start_sample", 0)):
        if key in job and (type(job[key]) is not int or not low <= job[key] < 2**32):
            raise ValueError(f"{key} must be an integer >= {low} within the WAV frame range")
    if "seconds" in job:
        seconds = job["seconds"]
        if type(seconds) not in (float, int) or not 0 < seconds <= 2**32:
            raise ValueError("seconds must be a positive duration")
        if mode == "music" or {"bpm", "bars", "beats_per_bar"} & job.keys():
            raise ValueError("use seconds for ambience or a bar grid for music")
    if mode == "ambience" and {"bpm", "bars", "beats_per_bar"} & job.keys():
        raise ValueError("ambience does not use a bar grid")
    ms = job.get("crossfade_ms", DEFAULTS["crossfade_ms"])
    if type(ms) not in (float, int) or not 0 <= ms <= 5000:
        raise ValueError("crossfade_ms must be in 0..5000")


def render_options(seconds, options, grid=None):
    """Reserve a bar (or a short search window) and a tail on generated takes."""
    if type(seconds) not in (float, int) or not 0.05 <= seconds <= 180:
        raise ValueError("audio clips support 0.05 to 180 seconds")
    if not isinstance(options, dict) or set(options) - {"crossfade_ms", "highpass_hz", "overlap"}:
        raise ValueError("audioloop in a brief accepts an object with optional crossfade_ms, highpass_hz, overlap")
    loop = {"mode": "music", **grid} if grid else {"mode": "ambience", "seconds": seconds}
    loop.update(options)
    validate({"input": "@take", **loop})
    # Generators often wind down well before the end of a short take, so
    # render a full extra loop and let the level-aware search pick the window.
    search = seconds
    tail = min(seconds / 4, loop.get("crossfade_ms", DEFAULTS["crossfade_ms"]) / 1000)
    return min(180, seconds + search + tail), loop


def _onsets(pcm, rate):
    """Positive changes in 5 ms RMS, pooling channel power before downsampling."""
    import numpy as np

    ticks = len(pcm) * _HZ // rate
    if rate < _HZ or ticks < 3:
        return np.zeros(0)
    edges = np.arange(ticks + 1, dtype=np.int64) * rate // _HZ
    power = np.square(pcm[:edges[-1]], dtype=np.float32).mean(axis=1)
    rms = np.sqrt(np.add.reduceat(power, edges[:-1]) / np.diff(edges))
    # Judged over 50 ms: rumble makes the 5 ms frames of a stationary bed ripple.
    slow = np.sqrt(np.convolve(rms ** 2, np.ones(10) / 10, "valid")) if len(rms) > 20 else rms
    if slow.std() < 0.05 * slow.mean():
        return np.zeros(0)
    return np.maximum(0, np.diff(rms, prepend=0))


def _tempo(onsets):
    """Estimate a steady pulse by autocorrelation. Reject weak or isolated events."""
    import numpy as np

    lo, hi = math.ceil(60 * _HZ / 180), min(_HZ, (len(onsets) - 1) // 3)
    if hi < lo:
        return None
    x = np.convolve(onsets, [0.25, 0.5, 0.25], mode="same")
    x -= x.mean()
    size = 1 << (2 * len(x) - 1).bit_length()
    spectrum = np.fft.rfft(x, size)
    corr = np.fft.irfft(abs(spectrum) ** 2, size)[:hi + 2]
    if corr[0] <= 0:
        return None
    corr /= corr[0]
    # Prefer the first strong peak to avoid counting every other beat.
    peaks = np.arange(lo, hi + 1)
    peaks = peaks[(corr[peaks] >= corr[peaks - 1]) & (corr[peaks] > corr[peaks + 1])]
    if not len(peaks) or corr[peaks].max() < 0.20:
        return None
    lag = int(peaks[corr[peaks] >= 0.8 * corr[peaks].max()][0])
    a, b, c = corr[lag - 1:lag + 2]
    period = lag + 0.5 * (a - c) / (a - 2 * b + c)
    bpm = 60 * _HZ / period
    return round(bpm) if abs(bpm - round(bpm)) < 0.15 else round(float(bpm), 4)


def _phase(onsets, bar, rate):
    """Use the most consistently accented position in a measure as its origin."""
    import numpy as np

    if not len(onsets) or not onsets.any():
        return 0
    ticks = bar * _HZ / rate
    phases = np.rint(np.arange(len(onsets)) % ticks).astype(int) % max(1, round(ticks))
    accents = np.bincount(phases, weights=onsets)
    # The strongest RMS rise can already be inside the attack. Keep one
    # envelope tick ahead of it so the transient plays at full level.
    return round(max(0, int(accents.argmax()) - 1) * rate / _HZ)


QUIET_DB = -30  # One-second levels this far below the take's loud level count as dropouts.


class _Level:
    """Rank loop windows by dropouts and by the level step across the join."""

    def __init__(self, pcm, rate):
        import numpy as np

        self.hop = max(1, rate // 100)
        power = np.mean(np.square(pcm.astype(float)), axis=1)
        n = len(power) // self.hop
        blocks = power[:n * self.hop].reshape(n, self.hop).mean(axis=1) if n else np.zeros(1)
        # Average over a second so decays between beats are not dropouts.
        span = min(len(blocks), 100)
        blocks = np.convolve(blocks, np.ones(span) / span, mode="same")
        db = 10 * np.log10(blocks + 1e-24)
        self.db = db - np.percentile(db, 95)
        self.span = span
        self.edge = max(1, round(0.25 * rate / self.hop))

    def audible(self):
        """Sample range without leading or trailing dropouts."""
        import numpy as np

        loud = np.flatnonzero(self.db >= QUIET_DB)
        n = len(self.db)
        if not len(loud):
            return 0, n * self.hop
        # The one-second average reaches QUIET_DB about half a second into a dropout.
        first = int(loud[0]) + self.span // 2 if loud[0] > 0 else 0
        last = int(loud[-1]) + 1 - self.span // 2 if loud[-1] < n - 1 else n
        if last <= first:
            return 0, n * self.hop
        return first * self.hop, min(n * self.hop, last * self.hop)

    def penalty(self, start, length):
        import numpy as np

        a, b = start // self.hop, max(start // self.hop + 1, (start + length) // self.hop)
        window = self.db[a:b]
        if not len(window):
            return 0.0
        edge = max(1, min(self.edge, len(window) // 8))
        quiet = float(np.mean(window < QUIET_DB))

        def level(part):
            return 10 * np.log10(np.mean(10 ** (part / 10)))

        step = abs(level(window[:edge]) - level(window[-edge:]))
        return 4 * quiet + max(0.0, step - 3) / 12


def _find_start(pcm, rate, length, blend, room, bar, phase, level=None, beat=None):
    start = _search(pcm, rate, length, blend, room, bar, phase, level)
    if bar and beat and beat < bar and level is not None and level.penalty(start, length) >= 0.05:
        # No downbeat gives a steady window. Allow any beat before giving up.
        other = _search(pcm, rate, length, blend, room, beat, phase % beat, level)
        if level.penalty(other, length) < level.penalty(start, length):
            return other
    return start


def _search(pcm, rate, length, blend, room, bar, phase, level=None):
    """Rank phase-aligned cuts by continuity in both channels, then refine by samples.

    When given, level adds a penalty for dropouts inside the window and for a
    level step between its head and tail, so a fading take is not looped."""
    import numpy as np

    if room == 0:
        return 0
    if bar and phase <= room:
        count = int((room - phase) / bar) + 1
        indices = np.linspace(0, count - 1, min(count, 128), dtype=int)
        starts = np.rint(phase + indices * bar).astype(int)
    elif bar:
        starts = [0]
    else:
        starts = np.linspace(0, room, min(room + 1, 128), dtype=int)
    radius = max(1, round(rate * 0.003))
    window = min(blend, max(2, rate // 20))
    best, start = math.inf, int(starts[0])
    for anchor in starts:
        if bar and blend and anchor <= radius:
            if level is None or level.penalty(0, length) < 0.05:
                return 0
            best, start = level.penalty(0, length) + 1, 0
            continue
        left, right = max(0, anchor - radius), min(room, anchor + radius) + 1
        # Rank the actual sample transition after blending. A pre-roll blend
        # joins at the in point, a continuation fold at the out point.
        tail_offset = -1 if bar and blend else length - 1
        head_offset = length if blend and not bar else 0
        tail = pcm[left + tail_offset:right + tail_offset].astype(float)
        head = pcm[left + head_offset:right + head_offset]
        jumps = np.max(np.abs(tail - head), axis=1)
        pos = left + int(jumps.argmin())
        cost = jumps.min()
        if window:
            lo, hi = (max(0, pos - window), pos) if bar else (pos, pos + window)
            a = pcm[lo:hi].astype(float)
            b = pcm[lo + length:hi + length].astype(float)
            power = np.mean(a * a + b * b)
            if power:
                # Normalized difference rewards matching level and phase.
                cost = cost / math.sqrt(power) + np.mean((a - b) ** 2) / power
            else:
                cost = math.inf
        if level is not None:
            cost += level.penalty(pos, length)
        if cost < best:
            best, start = cost, int(pos)
    return start


def low_share(pcm, rate):
    """Part of the heard loudness at 60 to 260 Hz, where generated quiet air hums"""
    import numpy as np

    mono = pcm.astype(np.float64)
    mono = mono.mean(1) if mono.ndim == 2 else mono
    power = np.abs(np.fft.rfft(mono)) ** 2
    freq = np.maximum(np.fft.rfftfreq(len(mono), 1 / rate), 1)
    heard = power / (1 + (38 / freq) ** 4) * np.where(freq > 1500, 2.5, 1)      # roughly K-weighted
    return float(heard[(freq >= 60) & (freq < 260)].sum() / max(heard[freq >= 20].sum(), 1e-12))


def _highpass_pcm(pcm, rate: int, cutoff_hz: float):
    """Remove low-frequency rumble via zero-phase 2nd-order Butterworth high-pass in pure numpy."""
    import numpy as np

    if cutoff_hz <= 0 or len(pcm) < 16 or cutoff_hz >= 0.45 * rate:
        return pcm
    orig_dtype = pcm.dtype
    work = pcm.astype(np.float64)
    pad = min(len(work) - 1, max(16, int(round(0.25 * rate))))
    padded = np.pad(work, ((pad, pad), (0, 0)), mode="reflect") if pad > 0 else work
    n_fft = len(padded)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / rate)
    response = np.zeros_like(freqs, dtype=np.float64)
    pos = freqs > 0
    response[pos] = 1.0 / np.sqrt(1.0 + (cutoff_hz / freqs[pos]) ** 4)
    filtered = np.fft.irfft(np.fft.rfft(padded, axis=0) * response[:, None], n=n_fft, axis=0)
    core = filtered[pad : pad + len(work)] if pad > 0 else filtered
    if orig_dtype.kind == "i":
        info = np.iinfo(orig_dtype)
        return np.clip(np.rint(core), info.min, info.max).astype(orig_dtype)
    return core.astype(orig_dtype)


def _fold(pcm, start, length, blend, method):
    """Use complementary cosine weights so even correlated signals cannot clip."""
    import numpy as np

    end = start + length
    out = pcm[start:end].copy()
    if not blend:
        return out
    weight = np.hanning(2 * blend - 1)[:blend, None]
    if method == "tail_fold":
        edge = out[:blend]
        mix = pcm[end:end + blend] * (1 - weight) + edge * weight
    else:
        # Never replace an opening attack with a potentially silent tail.
        # Without pre-roll, approach the first sample over the last few ms.
        edge = out[-blend:]
        target = pcm[start - blend:start] if method == "pre_roll" else out[0]
        mix = edge * (1 - weight) + target * weight
    edge[:] = np.rint(mix) if out.dtype.kind == "i" else mix
    return out


def cut(pcm, rate, job, *, protect_intro=False):
    import numpy as np

    mode = job.get("mode", DEFAULTS["mode"])
    hp_hz = float(job.get("highpass_hz", 0))
    if hp_hz > 0 and not job.get("split", False):
        pcm = _highpass_pcm(pcm, rate, hp_hz)
    bpm = job.get("bpm")
    meter = job.get("beats_per_bar", DEFAULTS["beats_per_bar"])
    bars = job.get("bars")
    explicit = job.get("start_sample")
    available = len(pcm) - (explicit or 0)
    if available < 4:
        raise ValueError("not enough audio at start_sample")
    blend = round(rate * job.get("crossfade_ms", DEFAULTS["crossfade_ms"]) / 1000)
    bar, phase = None, 0
    if mode != "ambience" and "seconds" not in job:
        onset_src = (
            _highpass_pcm(pcm, rate, DEFAULTS["ambience_highpass_hz"])
            if mode == "auto" and not ({"bpm", "bars", "beats_per_bar"} & job.keys()) and rate >= 2000
            else pcm
        )
        onsets = _onsets(onset_src, rate)
        bpm = bpm or _tempo(onsets)
        if not bpm and (mode == "music" or bars or "beats_per_bar" in job):
            raise ValueError("no reliable pulse found, supply bpm or use ambience")
        if bpm:
            bar = rate * 60 * meter / bpm
            if bar > available + 0.5:
                if mode == "music" or {"bpm", "bars", "beats_per_bar"} & job.keys():
                    raise ValueError("take is shorter than one bar")
                bpm, bar = None, None
            else:
                phase = _phase(onsets, bar, rate) if explicit is None else 0
    # Reserve space for both external parts when choosing the seam.
    split = job.get("split", False)
    if split and explicit is None and bar and phase == 0:
        phase = round(bar)
    if bar:
        if bars is None:
            usable = available - phase - int(split)
            if explicit is None:
                lead, end = _Level(pcm, rate).audible()
                if end - max(phase, lead) >= bar:
                    usable = min(usable, end - max(phase, lead) - int(split))
            bars = max(1, math.floor((usable + 0.5) / bar))
        length = round(bar * bars)
    elif "seconds" in job:
        length = round(job["seconds"] * rate)
    else:
        # Allow a short search even on beds without an explicit duration.
        # Leading and trailing dropouts or fade-in/fade-out ramps are not part of the bed.
        s_lead = 0
        if explicit is None:
            lvl0 = _Level(pcm, rate)
            lead, end = lvl0.audible()
            if isinstance(getattr(lvl0, "db", None), np.ndarray) and len(lvl0.db) > 4:
                steady = np.flatnonzero(lvl0.db >= -4.5)
                if len(steady):
                    st_a = (int(steady[0]) + lvl0.span // 3) * lvl0.hop if int(steady[0]) > 0 else 0
                    st_b = (
                        min(len(pcm), (int(steady[-1]) + 1 - lvl0.span // 3) * lvl0.hop)
                        if int(steady[-1]) < len(lvl0.db) - 1
                        else len(pcm)
                    )
                    if st_b - st_a >= max(4, available // 2):
                        s_lead, lead, end = st_a, st_a, st_b
            if end - lead >= max(4, available // 2):
                pcm, available = pcm[:end], end
            else:
                s_lead = 0
        usable_amb = available - s_lead
        length = usable_amb - min(blend, usable_amb // 4) - min(rate // 20, usable_amb // 20)
    if not 4 <= length <= available:
        raise ValueError("requested loop duration does not fit the take")
    blend = min(blend, length // 4)
    level = _Level(pcm[explicit or 0:], rate) if explicit is None else None
    if protect_intro and blend and level is not None and level.penalty(0, length) >= 0.05:
        # The opening window fades or drops out, so search the whole take.
        protect_intro = False
    if protect_intro and blend:
        # Direct music generators know the duration, but may not have a BPM.
        # Pin an attack in the proposed fade instead of searching past it.
        onsets = _onsets(pcm, rate)
        head = onsets[:max(1, math.ceil(blend * _HZ / rate))]
        if len(head) and head.max() > 0.35 * onsets.max():
            explicit = 0
        else:
            protect_intro = False
    before = bar or protect_intro
    room = available - length
    if not before:
        blend = min(blend, room) if room >= 2 else blend
        room = max(0, room - blend)
    if split and explicit is None:
        if len(pcm) - length < 2:
            raise ValueError("split needs audio on both sides of the loop")
        room = min(room, len(pcm) - length - 1)
        if bar and phase > room:
            raise ValueError("no interior downbeat fits, specify start_sample or fewer bars")
        start = max(1, _find_start(pcm, rate, length, blend, room, bar, phase, level, bar and bar / meter))
    else:
        start = explicit if explicit is not None else _find_start(pcm, rate, length, blend, room, bar, phase,
                                                                  level, bar and bar / meter)
    margin = start if before else len(pcm) - start - length
    if margin < 2:
        method = "edge_blend"
        blend = min(blend, round(rate * 0.003))
    else:
        method = "pre_roll" if before else "tail_fold"
        blend = min(blend, margin)
    if blend < 2:
        blend, method = 0, "cut"
    out = _fold(pcm, start, length, blend, method)
    overlapped = False
    if job.get("overlap") and not bar and not split and explicit is None and room >= max(4, length // 4):
        # Pick a staggered second window separated from `start` and overlap it half a cycle out of phase.
        min_gap = max(2, min(room, length // 3))
        candidates = [pos for pos in np.linspace(0, room, min(room + 1, 64), dtype=int) if abs(int(pos) - start) >= min_gap]
        if not candidates:
            candidates = [room if start < room // 2 else 0]
        start2 = min(candidates, key=lambda pos: level.penalty(int(pos), length) if level is not None else 0.0)
        start2 = int(start2)
        if start2 != start:
            margin2 = len(pcm) - start2 - length
            blend2 = min(blend, margin2) if margin2 >= 2 else min(blend, round(rate * 0.003))
            method2 = "tail_fold" if margin2 >= 2 else ("edge_blend" if blend2 >= 2 else "cut")
            if blend2 < 2:
                blend2, method2 = 0, "cut"
            layer2 = _fold(pcm, start2, length, blend2, method2)
            shifted = np.roll(layer2.astype(np.float64), length // 2, axis=0)
            combined = (out.astype(np.float64) + shifted) / math.sqrt(2.0)
            if out.dtype.kind == "i":
                info = np.iinfo(out.dtype)
                out = np.clip(np.rint(combined), info.min, info.max).astype(out.dtype)
            else:
                out = combined.astype(out.dtype)
            overlapped = True
    meta = {"mode": "music" if bpm else "ambience",
            "bpm": bpm, "beats_per_bar": meter if bpm else None, "bars": bars,
            "tempo_source": ("supplied" if "bpm" in job else "autocorrelation") if bpm else None,
            "source_samples": [start, start + length], "crossfade_samples": blend,
            "method": method,
            "loop_samples": [0, length]}
    if hp_hz > 0 or "highpass_hz" in job:
        meta["highpass_hz"] = hp_hz
    if overlapped or "overlap" in job:
        meta["overlap_layers"] = 2 if overlapped else 1
    return out, meta


def audioloop(job: dict, dest: Path, resolve, render) -> Path:
    import numpy as np
    import audioqa

    del render
    validate(job)
    src = Path(resolve(job["input"]))
    path, sidecar = dest / "loop.wav", dest / "audio.json"
    if path.exists() or sidecar.exists():
        raise FileExistsError("audioloop destination already contains audio")
    pcm, rate, bits = wavcheck.read_pcm(src)
    cut_job = job
    if job.get("highpass_hz") == "auto":
        cut_job = {**job, "highpass_hz": HUM_HIGHPASS_HZ if low_share(pcm, rate) > MAX_LOW_SHARE
                   else DEFAULTS["ambience_highpass_hz"]}
    if job.get("mode") == "ambience" and "highpass_hz" not in job and not job.get("split", False):
        cut_job = {**job, "highpass_hz": DEFAULTS["ambience_highpass_hz"]}
    out, meta = cut(pcm, rate, cut_job)
    if (
        meta["mode"] == "ambience"
        and "highpass_hz" not in cut_job
        and not job.get("split", False)
        and "seconds" not in job
        and "start_sample" not in job
    ):
        cut_job = {**job, "highpass_hz": DEFAULTS["ambience_highpass_hz"]}
        out, meta = cut(pcm, rate, cut_job)
    if job.get("split"):
        start, end = meta["source_samples"]
        if not start or end == len(pcm):
            raise ValueError("split needs audio on both sides of the loop. Pin start_sample and bars or seconds")
        meta["parts"] = export_parts(dest, pcm, rate, bits, meta, job.get("stems", []), resolve)
    elif job.get("target_lufs") is not None:
        scale = float(1 << (bits - 1))
        samples = out.astype(np.float64) / scale
        peak = float(np.max(np.abs(samples)))
        if peak > 1e-6:
            measured = audioqa.measure_loudness(samples, rate)["integrated_lufs"]
            if measured is None:
                measured = 20.0 * math.log10(max(float(np.sqrt(np.mean(samples * samples))), 1e-6))
            want_db = float(job["target_lufs"]) - float(measured)
            max_db = -2.0 - 20.0 * math.log10(peak)
            gain_db = min(want_db, max_db)
            scaled = samples * (10.0 ** (gain_db / 20.0)) * scale
            info = np.iinfo(out.dtype)
            out = np.clip(np.rint(scaled), info.min, info.max).astype(out.dtype)
            meta["target_lufs"] = float(job["target_lufs"])
            meta["applied_gain_db"] = round(gain_db, 2)
    qa = wavcheck.analyze_pcm(out, rate, bits=bits, loop=True)
    if qa["silent"]:
        raise ValueError("cannot loop silent audio")
    meta.update({k: qa[k] for k in ("channels", "sample_rate", "bits", "frames", "seconds", "loop", "warnings")})
    write_pcm(path, out, rate, bits)
    sidecar.write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return path


def write_pcm(path, out, rate, bits):
    with wave.open(str(path), "wb") as wav:
        wav.setparams((out.shape[1], bits // 8, rate, len(out), "NONE", ""))
        if bits == 24:
            # read_pcm sign-extends 24-bit samples. Drop only the extension byte.
            packed = out.astype("<i4", copy=False).view("u1").reshape(-1, 4)[:, :3]
            wav.writeframes(packed.tobytes())
        else:
            wav.writeframes(out.astype("<i2", copy=False).tobytes())


def part_files(count):
    return [f"parts/{label}/{part}.wav" for label in ["mix", *range(count)]
            for part in ("intro", "sustain", "release")]


def export_parts(dest, mix, rate, bits, meta, stems, resolve, *, average=False, stem_gain=None):
    """Apply a single edit decision to the mix and each synchronous component."""
    import numpy as np

    start, end = meta["source_samples"]
    scale = 1 << (bits - 1)
    frames = [start, end - start, len(mix) - end]
    summed = np.zeros(mix.shape, dtype=float) if stems else None
    tracks = []

    def emit(label, pcm):
        folder = dest / "parts" / str(label)
        folder.mkdir(parents=True)
        sustain = _fold(pcm, start, end-start, meta["crossfade_samples"], meta["method"])
        for name, data in zip(("intro", "sustain", "release"), (pcm[:start], sustain, pcm[end:])):
            write_pcm(folder / (name + ".wav"), data, rate, bits)
        jump = lambda a, b: float(np.max(np.abs(a.astype(float) - b))) / scale
        tracks.append(dict(track=label, intro_jump=jump(pcm[start-1], sustain[0]),
                           loop_jump=jump(sustain[-1], sustain[0]), release_jump=jump(sustain[-1], pcm[end]),
                           edit_peak_error=jump(pcm[start:end], sustain)))
        return sustain

    loop = emit("mix", mix)
    report = dict(source_samples=[start, end], frames=frames, tracks=tracks, files=part_files(len(stems)))
    for i, ref in enumerate(stems):
        pcm, sr, depth = wavcheck.read_pcm(resolve(ref))
        if (sr, depth, pcm.shape) != (rate, bits, mix.shape):
            raise ValueError("stems must match full mix rate, depth, channels and frame count")
        sustain = emit(i, pcm)
        summed[:start] += pcm[:start]
        summed[start:end] += sustain
        summed[end:] += pcm[end:]
    if stems:
        if stem_gain is not None:
            summed *= float(stem_gain)
        elif average:
            summed /= len(stems)
        summed[:start] -= mix[:start]
        summed[start:end] -= loop
        summed[end:] -= mix[end:]
        rule = f"gain:{stem_gain}" if stem_gain is not None else ("mean" if average else "sum")
        report.update(mix_rule=rule,
                      reconstruction_peak_error=float(np.max(np.abs(summed))) / scale)
    return report
