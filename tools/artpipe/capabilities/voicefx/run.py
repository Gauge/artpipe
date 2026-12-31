import json
import shutil
import wave

from sample_audio import gain_for, number, write
from wavcheck import read_wav16


def process(dry, rate, step):
    import numpy as np

    def modulate(signal, hz):
        if hz >= rate / 2:
            raise ValueError("ring_hz must be below Nyquist")
        if hz:
            return signal * np.cos(2 * np.pi * hz / rate * np.arange(len(signal)))[:, None]
        return signal

    signal = dry
    for kind in ("highpass", "lowpass"):
        hz = step[kind + "_hz"]
        if hz:
            from scipy.signal import butter, sosfiltfilt
            sos = butter(2, hz, btype=kind, fs=rate, output="sos")
            signal = sosfiltfilt(sos, signal, axis=0, padlen=min(9, len(signal)-1))
    if drive := step["drive"]:
        signal = np.tanh(signal * drive) / np.tanh(drive)
    mix = step["wet"] * modulate(signal, step["ring_hz"]) + (1 - step["wet"]) * dry
    for layer in step["layers"]:
        shift = round(layer["delay_ms"] * rate / 1000)
        if shift >= len(mix):
            raise ValueError("layer starts outside take")
        mix[shift:] += layer["gain"] * modulate(dry[:len(dry)-shift], layer.get("ring_hz", 0))
    return mix


def run(step, dest, resolve, render):
    source = resolve(step["input"])
    pcm, rate = read_wav16(source)
    shutil.copyfile(source, dest / "dry.wav")
    for key in ("mouth", "cues"):
        if key not in step:
            continue
        path = resolve(step[key])
        text = path.read_bytes().decode("utf-8-sig")
        data = json.loads(text)
        duration = len(pcm) / rate
        if key == "mouth":
            if abs(data["metadata"]["duration"] - duration) > .010001:
                raise ValueError("mouth duration differs from dry take")
            data = data["mouthCues"]
        if not isinstance(data, list) or not data:
            raise ValueError("expected nonempty timed cues")
        for cue in data:
            if number(cue["start"]) and cue["start"] < 0:
                raise ValueError("cue start must be nonnegative")
            if (not number(cue["start"], 0, duration) or
                    not number(cue["end"], cue["start"], duration + .010001)):
                raise ValueError("cue exceeds take")
        (dest / (key + ".json")).write_bytes(text.encode("utf-8"))
    dry_f = pcm.astype(float) / 32768
    dry_peak = float(abs(dry_f).max()) if len(dry_f) else 0.0
    input_gain = 1.0
    if step["wet"] and 1e-4 < dry_peak < 0.08:
        input_gain = min(0.5 / dry_peak, 100.0)
        dry_f = dry_f * input_gain
    mix = process(dry_f, rate, step)
    gain = gain_for(mix)
    report = dict(sample_rate=rate, frames=len(mix), gain=gain, cue_offset_samples=0)
    if abs(mix).max() * (32768 * gain) <= 0.5:
        report["silent"] = True
    if input_gain != 1.0:
        report["input_gain"] = round(input_gain, 4)
    (dest / "effects.json").write_text(json.dumps(report), encoding="utf-8")
    return write(dest / "voice.wav", mix, rate, gain)


def measure(step, path):
    with wave.open(str(path)) as wet, wave.open(str(path.with_name("dry.wav"))) as dry:
        return {"sync": dry.getparams() == wet.getparams()}
