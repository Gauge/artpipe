import json
import math
import random

import audioqa
from sample_audio import gain_for, sample, stereo, write


def schedule(layer, lengths, rate, frames, rng):
    indices = layer["clips"]
    if "interval_s" not in layer:
        clip = indices[0]
        yield dict(clip=clip, start=0, frames=frames, period=lengths[clip])
        return
    start = 0
    previous = None
    while start < frames:
        fitting = [i for i in indices if start == 0 or start + lengths[i] <= frames]
        choices = [i for i in fitting if i != previous or len(indices) == 1]
        if not choices:
            break
        clip = rng.choice(choices)
        yield dict(clip=clip, start=start, frames=min(lengths[clip], frames - start))
        previous = clip
        start += max(1, round(rng.uniform(*layer["interval_s"]) * rate))


def _taper_oneshot(seg, rate, truncated):
    import numpy as np

    n = len(seg)
    if n < 8:
        return seg
    out = seg.copy()
    fi = min(round(0.004 * rate), n // 4)
    if fi >= 2 and float(np.max(np.abs(out[0]))) > 1e-3:
        w_in = (0.5 * (1.0 - np.cos(np.pi * np.arange(fi, dtype=np.float32) / fi)))[:, None]
        out[:fi] *= w_in
    fo = min(round((0.025 if truncated else 0.012) * rate), n // 4)
    if fo >= 2 and float(np.max(np.abs(out[-1]))) > 1e-4:
        w_out = (0.5 * (1.0 + np.cos(np.pi * (np.arange(fo, dtype=np.float32) + 1.0) / fo)))[:, None]
        out[-fo:] *= w_out
    return out


def _loop_bed(buf, frames, rate, times, gains):
    import numpy as np

    L = len(buf)
    xf = min(round(0.080 * rate), L // 4) if L >= 8 else 0
    if xf >= 2:
        w = (0.5 * (1.0 - np.cos(np.pi * np.arange(xf, dtype=np.float32) / xf)))[:, None]
        unit = buf[: L - xf].copy()
        unit[:xf] = buf[L - xf :] * (1.0 - w) + unit[:xf] * w
    else:
        unit = buf
    U = len(unit)
    xf_loop = min(round(0.080 * rate), frames // 4, U // 2) if (frames >= 8 and U >= 4) else 0
    total = frames + xf_loop
    ext = np.empty((total, 2), np.float32)
    for offset in range(0, total, U):
        part = ext[offset : offset + U]
        part[:] = unit[: len(part)]
    for offset in range(0, total, rate):
        part = ext[offset : offset + rate]
        seconds = np.minimum((np.arange(len(part)) + offset) / rate, frames / rate)
        part *= np.interp(seconds, times, gains)[:, None]
    if xf_loop >= 2:
        w_loop = (0.5 * (1.0 - np.cos(np.pi * np.arange(xf_loop, dtype=np.float32) / xf_loop)))[:, None]
        ext[:xf_loop] = ext[frames : frames + xf_loop] * (1.0 - w_loop) + ext[:xf_loop] * w_loop
    return ext[:frames].copy(), U


def layer_audio(layer, clips, rate, frames, rng, *, highpass_hz=0):
    import numpy as np

    events = list(schedule(layer, list(map(len, clips)), rate, frames, rng))
    times, gains = zip(*layer.get("envelope", [[0, 1]]))
    if events and "period" in events[0]:
        raw_clip = clips[events[0]["clip"]]
        if highpass_hz and 0 < highpass_hz < 0.45 * rate and len(raw_clip) >= 16:
            from scipy.signal import butter, sosfiltfilt
            sos = butter(2, highpass_hz, btype="highpass", fs=rate, output="sos")
            raw_clip = sosfiltfilt(sos, raw_clip, axis=0, padlen=min(9, len(raw_clip) - 1)).astype(np.float32)
        buf = stereo(raw_clip, layer.get("pan", 0))
        audio, period_u = _loop_bed(buf, frames, rate, times, gains)
        repeats = [period_u] if len(buf) < frames else []
        info = dict(**layer, events=events, peak=float(np.abs(audio).max()),
                    shots_per_minute=0,
                    shortest_repeat_s=min(repeats) / rate if repeats else None)
        return audio, info

    audio = np.zeros((frames, 2), np.float32)
    last, repeats = {}, []
    for event in events:
        start, index = event["start"], event["clip"]
        buf = stereo(clips[index], layer.get("pan", 0))
        seg = _taper_oneshot(buf[: event["frames"]], rate, truncated=event["frames"] < len(buf))
        audio[start : start + event["frames"]] += seg
        if index in last:
            repeats.append(start - last[index])
        last[index] = start
    for offset in range(0, frames, rate):
        part = audio[offset : offset + rate]
        seconds = (np.arange(len(part)) + offset) / rate
        part *= np.interp(seconds, times, gains)[:, None]
    info = dict(**layer, events=events, peak=float(np.abs(audio).max()),
                shots_per_minute=len(events) * rate * 60 / frames if "interval_s" in layer else 0,
                shortest_repeat_s=min(repeats) / rate if repeats else None)
    return audio, info


def _normalize_quiet_clip(clip):
    import numpy as np

    peak = float(np.max(np.abs(clip))) if len(clip) else 0.0
    if 1e-4 < peak < 0.1:
        factor = float(min(250.0, 0.7079 / peak))
        return (clip * factor).astype(np.float32), factor, peak
    return clip, 1.0, peak


NEARLY_SILENT = 0.01  # -40 dBFS: a 16-bit clip below it holds little more than its noise


def warnings(step, dest):
    raised = json.loads((dest / "events.json").read_text(encoding="utf-8"))["raised_samples"]
    return [f"samples[{s['index']}] is nearly silent (peak {s['source_peak_dbfs']:.0f} dBFS) and was raised by "
            f"{s['gain_db']:.0f} dB, so its noise is raised too. Listen to it, or supply a louder recording."
            for s in raised if s["source_peak"] < NEARLY_SILENT]


def run(step, dest, resolve, render):
    import numpy as np

    rate = step["rate"]
    frames = round(step["seconds"] * rate)
    hp_hz = float(step.get("highpass_hz", 80))
    target_lufs = float(step.get("target_lufs", -26))
    loaded = [_normalize_quiet_clip(sample(resolve(ref), rate)) for ref in step["samples"]]
    clips = [clip for clip, _, _ in loaded]
    raised_samples = [
        {
            "index": idx,
            "sample": ref,
            "source_peak": round(raw_peak, 6),
            "source_peak_dbfs": round(20.0 * math.log10(raw_peak), 2),
            "gain": round(factor, 4),
            "gain_db": round(20.0 * math.log10(factor), 2),
        }
        for idx, (ref, (_, factor, raw_peak)) in enumerate(zip(step["samples"], loaded))
        if factor > 1.0
    ]
    rng = random.Random(step["seed"])
    mix = np.zeros((frames, 2), np.float32)
    data = dict(rate=rate, seed=step["seed"], frames=frames, highpass_hz=hp_hz,
                target_lufs=target_lufs if target_lufs < 0 else None,
                samples=step["samples"], raised_samples=raised_samples, layers=[])
    stems = []
    for i, layer in enumerate(step["layers"]):
        audio, info = layer_audio(layer, clips, rate, frames, rng, highpass_hz=hp_hz)
        mix += audio
        stems.append(audio)
        data["layers"].append(dict(info, stem=f"stems/{i}.wav"))
    peak_gain = gain_for(mix, *stems)
    gain = peak_gain
    mix_peak = float(np.abs(mix).max())
    if target_lufs < 0 and mix_peak > 1e-6:
        measured = audioqa.measure_loudness(mix, rate)["integrated_lufs"]
        if measured is None:
            measured = 20.0 * math.log10(max(float(np.sqrt(np.mean(mix.astype(np.float64) ** 2))), 1e-6))
        lufs_gain = 10.0 ** ((target_lufs - float(measured)) / 20.0)
        gain = float(min(peak_gain, lufs_gain))
    (dest / "stems").mkdir()
    for record, audio in zip(data["layers"], stems):
        write(dest / record["stem"], audio, rate, gain)
    data.update(gain=gain, gain_db=round(20.0 * math.log10(max(gain, 1e-12)), 2), peak=mix_peak)
    (dest / "events.json").write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    return write(dest / "mix.wav", mix, rate, gain)
