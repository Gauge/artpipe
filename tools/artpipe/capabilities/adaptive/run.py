"""Mix a synchronized timeline one stem at a time."""
import json
import math

import numpy as np

from music_grid import RATE, aligned, write_pcm
from wavcheck import read_wav16
from .plan import timeline


def stereo(path):
    pcm, rate = read_wav16(path)
    channels = pcm.shape[1]
    if rate != RATE:
        from sound import _decode
        data = _decode(["-f", "s16le", "-ar", str(rate), "-ac", str(channels), "-i", "pipe:0"],
                       channels, pcm.tobytes())
    else:
        data = pcm.astype(np.float32) / 32768
    # Quantize once so playback of the delivered layers reproduces the preview.
    data = np.rint(data * 32768).clip(-32768, 32767) / 32768
    return np.repeat(data, 2, axis=1) if channels == 1 else data


def _normalize_stem(layer, target_rms_db):
    rms = math.sqrt(float(np.mean(layer * layer)))
    peak = float(np.max(np.abs(layer)))
    if rms <= 1e-6 or peak <= 1e-6:
        return layer
    gain = min(10 ** (target_rms_db / 20) / rms, 0.89125 / peak)
    scaled = np.rint(layer * gain * 32768).clip(-32768, 32767) / 32768
    return scaled.astype(np.float32)


def run(step, dest, resolve, render):
    table = timeline(step)
    frames = table["frames"]
    pad_mode = step.get("pad_mode", "silence")
    target_rms_db = step.get("target_rms_db")
    stem_gain = step.get("stem_gain")
    weight = float(stem_gain) if stem_gain is not None else 1.0 / len(table["stems"])
    if stem_gain is not None:
        table["stem_gain"] = round(weight, 6)
    mix = np.zeros((frames, 2), dtype=np.float32)
    (dest / "stems").mkdir()
    for i, entry in enumerate(table["stems"]):
        data = stereo(resolve(step["stems"][i]))
        offset = entry["offset_applied"]
        start, skip = max(0, offset), max(0, -offset)
        available = len(data) - skip
        length = min(frames - start, available)
        if length <= 0:
            raise ValueError(f"Stem {i} has no frames in the preview")
        layer = np.zeros_like(mix)
        if pad_mode == "loop" and available < frames - start:
            tail = data[skip:]
            reps = (frames - start + len(tail) - 1) // len(tail)
            layer[start:frames] = np.tile(tail, (reps, 1))[:frames - start]
            active_end = frames
        else:
            layer[start:start + length] = data[skip:skip + length]
            active_end = start + length
        if target_rms_db is not None:
            layer = _normalize_stem(layer, target_rms_db)
        rms = math.sqrt(float(np.mean(layer * layer)))
        entry.update(source_frames_48k=len(data), active_frames=[start, active_end],
                     active_ratio=round((active_end - start) / frames, 4),
                     rms_db=round(20 * math.log10(max(rms, 1e-9)), 2))
        write_pcm(dest / entry["path"], layer)
        mix += layer * weight
    if table["stingers"]:
        (dest / "stingers").mkdir()
    for i, entry in enumerate(table["stingers"]):
        data = stereo(resolve(step["stingers"][i]))
        entry["frames"] = len(data)
        write_pcm(dest / entry["path"], data)
    write_pcm(dest / "preview.wav", mix)
    if "sustain_bars" in step:
        from audioloop import export_parts
        pcm, _ = read_wav16(dest / "preview.wav")
        edit = dict(source_samples=table["source_samples"], method="cut", crossfade_samples=0)
        table["parts"] = export_parts(dest, pcm, RATE, 16, edit, [e["path"] for e in table["stems"]],
                                      lambda p: dest / p, average=True, stem_gain=stem_gain)
    (dest / "layers.json").write_text(json.dumps(table, indent=2) + "\n")
    return dest / "preview.wav"


def measure(step, path):
    import registry
    expected = timeline(registry.normalize(step))
    table = json.loads((path.parent / "layers.json").read_text())
    frames = expected["frames"]
    return {"aligned": (table["frames"] == frames
                        and aligned(path, frames, 2)
                        and all(aligned(path.parent / e["path"], frames, 2) for e in expected["stems"]))}
