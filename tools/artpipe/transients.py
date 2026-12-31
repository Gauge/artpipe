"""Layer attacks on one integer sample clock, keeping every pre-roll and tail."""
import math
from pathlib import Path
import subprocess
import wave

import wavcheck


def validate(layers, count):
    if not isinstance(layers, list) or len(layers) != count or count < 2:
        raise ValueError("supply one layers object per input, at least two")
    bounds = dict(attack_sample=(0, 2**32), offset_ms=(-10000, 10000), gain_db=(-120, 24),
                  pitch_cents=(-2400, 2400), fade_in_ms=(0, 10000), fade_out_ms=(0, 10000))
    for layer in layers:
        if not isinstance(layer, dict) or layer.keys() - bounds.keys():
            raise ValueError(f"layer options are {list(bounds)}")
        for k, v in layer.items():
            if type(v) not in (int, float) or not bounds[k][0] <= v <= bounds[k][1]:
                raise ValueError(f"invalid layer {k}")
        if type(layer.get("attack_sample", 0)) != int:
            raise ValueError("attack_sample must be an integer")


def files(layers):
    if not layers:
        return []
    return ["layers/mix.wav", *(f"layers/{i}.wav" for i in range(len(layers)))]


def render(paths, layers, dest, *, rate=None, ceiling=None):
    import numpy as np

    names = files(layers)
    (dest / "layers").mkdir()
    data, rows = [], []
    for i, (path, layer) in enumerate(zip(paths, layers)):
        pcm, sr = wavcheck.read_wav16(Path(path))
        rate = rate or sr
        env = np.max(np.abs(pcm.astype(float)), axis=1)
        if not env.max():
            raise ValueError(f"silent component {i}")
        onset = layer.get("attack_sample", int(np.argmax(env >= .1 * env.max())))
        if onset >= len(pcm):
            raise ValueError(f"attack_sample outside component {i}")
        pitch_rate = round(sr * 2**(layer.get("pitch_cents", 0) / 1200))
        if pitch_rate != rate:
            proc = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path),
                                   "-af", f"asetrate={pitch_rate},aresample={rate}", "-f", "f32le", "-"],
                                  capture_output=True, check=True)
            x = np.frombuffer(proc.stdout, "<f4").reshape(-1, pcm.shape[1]).astype(float)
        else:
            x = pcm.astype(float) / 32768
        if not len(x):
            raise ValueError("layer too short to resample")
        x *= 10**(layer.get("gain_db", 0) / 20)
        for key, edge in (("fade_in_ms", x), ("fade_out_ms", x[::-1])):
            n = min(len(x), round(rate * layer.get(key, 0) / 1000))
            if n:
                edge[:n] *= np.linspace(0, 1, n)[:, None]
        attack = min(len(x)-1, round(onset * rate / pitch_rate))
        shift = round(layer.get("offset_ms", 0) * rate / 1000) - attack
        rows.append(dict(file=names[i+1], source_attack=onset, estimated="attack_sample" not in layer,
                         start=shift, attack=shift+attack, frames=len(x), source_rate=sr,
                         tail_clipped=bool(np.any(env[-max(1, sr//100):] >= 32767)),
                         end_level=float(np.max(np.abs(x[-1]))), settings=layer))
        data.append(x)

    zero = -min(row["start"] for row in rows)
    for row in rows:
        row["start"] += zero
        row["attack"] += zero
    frames = max(row["start"] + row["frames"] for row in rows)
    mix = np.zeros((frames, max(x.shape[1] for x in data)))
    energy = 0.
    for x, row in zip(data, rows):
        block = mix[row["start"]:row["start"] + len(x)]
        block += x
        energy += float(np.sum(np.broadcast_to(x, block.shape)**2))
    peak = float(np.max(np.abs(mix)))
    if peak == 0:
        raise ValueError("silent mix, check layer envelopes and polarity")
    ratio = float(np.sum(mix**2)) / energy
    requested = 1. if ceiling is None else 10**(ceiling / 20) / peak
    gain = min(requested, .9999 / max(peak, *(np.max(np.abs(x)) for x in data)))

    def write(name, x):
        pcm = np.rint(x * gain * 32768).astype("<i2")
        with wave.open(str(dest / name), "wb") as f:
            f.setparams((pcm.shape[1], 2, rate, 0, "NONE", ""))
            f.writeframes(pcm.tobytes())

    for x, row in zip(data, rows):
        dry = np.zeros_like(mix)
        dry[row["start"]:row["start"] + len(x)] = x
        write(row["file"], dry)
    write(names[0], mix)
    attacks = [row["attack"] for row in rows]
    return dict(file=names[0], tracks=rows, frames=frames, sample_rate=rate, channels=mix.shape[1],
                onset_spread_samples=max(attacks)-min(attacks), summed_peak=peak, common_gain=float(gain),
                interference_db=round(10*math.log10(ratio), 3), cancellation=ratio < .5,
                tail_clipped=any(row["tail_clipped"] for row in rows))
