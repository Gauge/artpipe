"""Procedural musically consistent UI sound kits in pure NumPy."""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
import wave

import wavcheck

SCHEMA = "artpipe.uisound.v1"
DEFAULT_CUES = ("hover", "click", "confirm", "cancel", "error", "toggle")
ALL_CUES = (
    "hover", "click", "confirm", "cancel", "error", "toggle",
    "toggle_on", "toggle_off", "notification", "open", "close",
    "slider", "focus", "select", "back", "unlock",
)
STYLES = ("hybrid", "modal", "fm", "subtractive", "sfxr")
SCALES = {
    "major": (0, 2, 4, 5, 7, 9, 11),
    "minor": (0, 2, 3, 5, 7, 8, 10),
    "pentatonic_major": (0, 2, 4, 7, 9),
    "pentatonic_minor": (0, 3, 5, 7, 10),
    "dorian": (0, 2, 3, 5, 7, 9, 10),
    "lydian": (0, 2, 4, 6, 7, 9, 11),
    "mixolydian": (0, 2, 4, 5, 7, 9, 10),
    "chromatic": (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11),
}

FIELDS = "cues style key scale duration_scale brightness peak_dbfs sample_rate channels"
REQUIRED = ""
DEFAULTS = {
    "cues": list(DEFAULT_CUES),
    "style": "hybrid",
    "key": "C5",
    "scale": "major",
    "duration_scale": 1.0,
    "brightness": 0.5,
    "peak_dbfs": -3.0,
    "sample_rate": 48000,
    "channels": 1,
}

_ALLOWED = set(FIELDS.split()) | {"id", "seed", "kind"}
_NOTE_OFFSETS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_KEY_RE = re.compile(r"^([A-Ga-g])([#b]?)([2-7]?)$")

# Each cue recipe: (scale_degrees, base_duration_s, default_engine, rel_gain_db, gesture)
_CUE_RECIPES = {
    "hover":        ((2,),       0.058, "modal",       -4.0, "soft_tap"),
    "click":        ((0,),       0.052, "sfxr",        -1.0, "click"),
    "select":       ((1,),       0.068, "subtractive", -1.5, "rise_micro"),
    "confirm":      ((2, 4),     0.185, "fm",           0.0, "step_up"),
    "cancel":       ((-1, -3),   0.165, "subtractive", -0.5, "step_down"),
    "back":         ((0, -2),    0.145, "subtractive", -1.0, "step_down"),
    "error":        ((-4, -5),   0.220, "fm",           0.0, "dissonant"),
    "toggle":       ((0, 2),     0.095, "sfxr",        -1.0, "step_up"),
    "toggle_on":    ((0, 3),     0.105, "modal",       -1.0, "step_up"),
    "toggle_off":   ((1, -2),    0.105, "modal",       -1.5, "step_down"),
    "notification": ((0, 2, 4),  0.320, "modal",        0.0, "arp"),
    "unlock":       ((1, 3, 5),  0.340, "fm",           0.0, "arp"),
    "open":         ((-2, 0, 2), 0.175, "subtractive", -1.0, "arp"),
    "close":        ((1, -1, -3), 0.160, "subtractive", -1.5, "arp"),
    "slider":       ((1,),       0.042, "modal",       -3.5, "click"),
    "focus":        ((3,),       0.064, "fm",          -3.0, "soft_tap"),
}


def _is_num(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def parse_key(text: str) -> tuple[str, int, float]:
    if not isinstance(text, str):
        raise ValueError("key must be a note name like C5, D#4 or Eb5")
    m = _KEY_RE.fullmatch(text.strip())
    if not m:
        raise ValueError(f"invalid musical key {text!r}; expected e.g. C5, F#4, Bb4")
    letter, acc, oct_str = m.group(1).upper(), m.group(2), m.group(3)
    octave = int(oct_str) if oct_str else 5
    semi = _NOTE_OFFSETS[letter] + (1 if acc == "#" else -1 if acc == "b" else 0)
    midi = (octave + 1) * 12 + semi
    hz = 440.0 * (2.0 ** ((midi - 69) / 12.0))
    return f"{letter}{acc}{octave}", midi, hz


def cue_list(job: dict) -> list[str]:
    raw = job.get("cues", list(DEFAULT_CUES))
    if not isinstance(raw, list) or not raw:
        raise ValueError("cues must be a non-empty list of cue names")
    seen = set()
    out = []
    for item in raw:
        if not isinstance(item, str) or item not in ALL_CUES:
            raise ValueError(f"unsupported cue {item!r}; choose from {list(ALL_CUES)}")
        if item in seen:
            raise ValueError(f"duplicate cue {item!r}")
        seen.add(item)
        out.append(item)
    return out


def cue_files(job: dict) -> list[str]:
    return [f"cues/{cue}.wav" for cue in cue_list(job)]


def _parse(job: dict) -> dict:
    if not isinstance(job, dict):
        raise ValueError("uisound job must be a JSON object")
    extras = set(job) - _ALLOWED
    if extras:
        raise ValueError(f"unsupported keys {sorted(extras)}")

    seed = job.get("seed", 42)
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("seed must be a nonnegative 63-bit integer")

    cues = cue_list(job)

    style = job.get("style", DEFAULTS["style"])
    if not isinstance(style, str) or style not in STYLES:
        raise ValueError(f"style must be one of {list(STYLES)}")

    key_name, root_midi, root_hz = parse_key(job.get("key", DEFAULTS["key"]))

    scale = job.get("scale", DEFAULTS["scale"])
    if not isinstance(scale, str) or scale not in SCALES:
        raise ValueError(f"scale must be one of {list(SCALES)}")

    duration_scale = job.get("duration_scale", DEFAULTS["duration_scale"])
    if not _is_num(duration_scale) or not 0.5 <= float(duration_scale) <= 2.0:
        raise ValueError("duration_scale must be finite and in [0.5, 2.0]")

    brightness = job.get("brightness", DEFAULTS["brightness"])
    if not _is_num(brightness) or not 0.0 <= float(brightness) <= 1.0:
        raise ValueError("brightness must be finite and in [0.0, 1.0]")

    peak_dbfs = job.get("peak_dbfs", DEFAULTS["peak_dbfs"])
    if not _is_num(peak_dbfs) or not -18.0 <= float(peak_dbfs) <= -1.0:
        raise ValueError("peak_dbfs must be finite and in [-18, -1]")

    sample_rate = job.get("sample_rate", DEFAULTS["sample_rate"])
    if type(sample_rate) is not int or not 8000 <= sample_rate <= 192000:
        raise ValueError("sample_rate must be an integer in 8000..192000")

    channels = job.get("channels", DEFAULTS["channels"])
    if type(channels) is not int or channels not in (1, 2):
        raise ValueError("channels must be 1 or 2")

    return {
        "seed": seed,
        "cues": cues,
        "style": style,
        "key": key_name,
        "root_midi": root_midi,
        "root_hz": root_hz,
        "scale": scale,
        "duration_scale": float(duration_scale),
        "brightness": float(brightness),
        "peak_dbfs": float(peak_dbfs),
        "sample_rate": sample_rate,
        "channels": channels,
    }


def validate(job: dict) -> None:
    """Lightweight preflight parameter validation (stdlib-only)."""
    _parse(job)


def _degree_hz(root_midi: int, intervals: tuple[int, ...], degree: int) -> float:
    octaves, idx = divmod(degree, len(intervals))
    midi = root_midi + octaves * 12 + intervals[idx]
    return 440.0 * (2.0 ** ((midi - 69) / 12.0))


def _env_ad(n: int, sr: int, attack_s: float, decay_tau_s: float):
    import numpy as np

    t = np.arange(n, dtype=np.float64) / sr
    atk = max(4, min(n // 3, int(round(attack_s * sr))))
    env = np.exp(-t / max(0.005, decay_tau_s))
    env[:atk] *= 0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, atk))
    rel = max(8, min(n // 3, int(round(0.008 * sr))))
    env[-rel:] *= 0.5 + 0.5 * np.cos(np.linspace(0.0, math.pi, rel))
    return env


def _synth_modal(n: int, sr: int, freq: float, brightness: float, rng, *, dissonant: bool = False):
    import numpy as np

    t = np.arange(n, dtype=np.float64) / sr
    dur = n / sr
    ratios = (1.0, 1.414, 2.07, 2.83) if dissonant else (1.0, 2.0, 2.98, 4.06, 5.14)
    nyq = 0.45 * sr
    sig = np.zeros(n, dtype=np.float64)
    for idx, r in enumerate(ratios):
        jitter = 1.0 + float(rng.uniform(-0.004, 0.004)) * idx
        f = freq * r * jitter
        if f >= nyq:
            continue
        amp = 1.0 if idx == 0 else (0.14 + 0.38 * brightness) / (idx ** 1.25)
        tau = dur * (0.42 if idx == 0 else 0.28 / (1.0 + 0.7 * idx))
        phase = float(rng.uniform(0.0, 2.0 * math.pi))
        sig += amp * np.sin(2.0 * math.pi * f * t + phase) * np.exp(-t / max(0.004, tau))

    # Add subtle band-limited strike impulse at onset.
    imp_n = min(n, max(16, int(round(sr * 0.007))))
    imp = rng.standard_normal(imp_n)
    imp_t = np.arange(imp_n, dtype=np.float64) / sr
    imp *= np.exp(-imp_t / 0.0018) * (0.06 + 0.10 * brightness)
    sig[:imp_n] += imp
    return sig * _env_ad(n, sr, 0.0015, max(0.02, dur * 0.65))


def _synth_fm(n: int, sr: int, freq: float, brightness: float, rng, *, freq_end: float | None = None, dissonant: bool = False):
    import numpy as np

    t = np.arange(n, dtype=np.float64) / sr
    dur = n / sr
    if freq_end is not None and abs(freq_end - freq) > 1e-3:
        inst_f = freq + (freq_end - freq) * (t / max(dur, 1e-6))
    else:
        inst_f = np.full(n, freq, dtype=np.float64)
    c_phase = 2.0 * math.pi * np.cumsum(inst_f) / sr
    mod_ratio = 1.414 if dissonant else float(rng.choice([2.0, 3.0]))
    m_phase = mod_ratio * c_phase + float(rng.uniform(0.0, 2.0 * math.pi))
    mod_idx = (1.8 if dissonant else 0.6 + 1.6 * brightness) * np.exp(-t / max(0.008, dur * 0.32))
    sig = np.sin(c_phase + mod_idx * np.sin(m_phase))
    if dissonant:
        # Add subtle beating partial a minor second away.
        sig = 0.72 * sig + 0.28 * np.sin(c_phase * (2.0 ** (1.0 / 12.0)))
    return sig * _env_ad(n, sr, 0.0018, max(0.02, dur * 0.48))


def _synth_subtractive(n: int, sr: int, freq: float, brightness: float, rng, *, freq_end: float | None = None, dissonant: bool = False):
    import numpy as np

    t = np.arange(n, dtype=np.float64) / sr
    dur = n / sr
    if freq_end is not None and abs(freq_end - freq) > 1e-3:
        inst_f = freq + (freq_end - freq) * (1.0 - np.exp(-t / max(0.01, dur * 0.35)))
    else:
        inst_f = np.full(n, freq, dtype=np.float64)
    base_phase = 2.0 * math.pi * np.cumsum(inst_f) / sr
    nyq = 0.44 * sr
    max_h = min(10, max(1, int(nyq / max(freq, 40.0))))
    cutoff_start = 1.5 + 6.5 * brightness
    cutoff_end = 1.0 + 1.5 * brightness
    cutoff_h = cutoff_end + (cutoff_start - cutoff_end) * np.exp(-t / max(0.008, dur * 0.30))

    sig = np.zeros(n, dtype=np.float64)
    for h in range(1, max_h + 1):
        # Soft triangle-saw blend attenuated by a time-varying 2-pole lowpass curve.
        base_amp = 1.0 / (h ** (1.1 if dissonant else 1.35))
        filt = 1.0 / np.sqrt(1.0 + (h / cutoff_h) ** 4)
        phase = float(rng.uniform(0.0, 0.25)) * h
        sig += base_amp * filt * np.sin(h * base_phase + phase)
    if dissonant:
        sig += 0.35 * np.sin(base_phase * 1.06)
    return sig * _env_ad(n, sr, 0.002, max(0.02, dur * 0.52))


def _synth_sfxr(n: int, sr: int, freq: float, brightness: float, rng, *, freq_end: float | None = None, dissonant: bool = False, click_noise: bool = False):
    import numpy as np

    t = np.arange(n, dtype=np.float64) / sr
    dur = n / sr
    end_f = freq_end if freq_end is not None else freq * (0.94 if dissonant else 1.04)
    inst_f = np.clip(freq + (end_f - freq) * (t / max(dur, 1e-6)), 40.0, 0.42 * sr)
    phase = 2.0 * math.pi * np.cumsum(inst_f) / sr
    nyq = 0.42 * sr
    max_h = min(9, max(1, int(nyq / max(float(np.max(inst_f)), 40.0))))
    duty = float(rng.uniform(0.28, 0.5)) if not dissonant else 0.22

    # Band-limited pulse wave (exact Fourier series -> crisp retro square with zero DC & zero aliasing).
    sig = np.zeros(n, dtype=np.float64)
    for h in range(1, max_h + 1):
        coeff = (2.0 / (h * math.pi)) * math.sin(h * math.pi * duty)
        rolloff = 1.0 / (1.0 + (h / (2.5 + 5.5 * brightness)) ** 2)
        sig += coeff * rolloff * np.sin(h * phase)

    if click_noise or dissonant:
        # Stepped retro LFSR-style noise burst.
        step = max(2, int(round(sr / (6000.0 if click_noise else 3200.0))))
        held = np.repeat(rng.uniform(-1.0, 1.0, (n + step - 1) // step), step)[:n]
        burst_tau = 0.006 if click_noise else max(0.02, dur * 0.25)
        mix = 0.24 if click_noise else 0.18
        sig += mix * held * np.exp(-t / burst_tau)

    return sig * _env_ad(n, sr, 0.0012, max(0.015, dur * 0.45))


def _render_note(engine: str, n: int, sr: int, freq: float, brightness: float, rng, *, freq_end=None, dissonant=False, click_noise=False):
    if engine == "modal":
        return _synth_modal(n, sr, freq, brightness, rng, dissonant=dissonant)
    if engine == "fm":
        return _synth_fm(n, sr, freq, brightness, rng, freq_end=freq_end, dissonant=dissonant)
    if engine == "subtractive":
        return _synth_subtractive(n, sr, freq, brightness, rng, freq_end=freq_end, dissonant=dissonant)
    return _synth_sfxr(n, sr, freq, brightness, rng, freq_end=freq_end, dissonant=dissonant, click_noise=click_noise)


def _clean_and_normalize(mono, sr: int, channels: int, target_peak_dbfs: float, rng):
    import numpy as np

    n = len(mono)
    # Remove DC and sub-25 Hz content via FFT high-pass.
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    hp = np.ones_like(freqs)
    hp[0] = 0.0
    sub = (freqs > 0.0) & (freqs < 25.0)
    hp[sub] = (freqs[sub] / 25.0) ** 2
    cleaned = np.fft.irfft(np.fft.rfft(mono) * hp, n=n)

    fade_in = max(8, min(n // 8, int(round(sr * 0.0018))))
    fade_out = max(16, min(n // 4, int(round(sr * 0.008))))
    cleaned[:fade_in] *= 0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, fade_in))
    cleaned[-fade_out:] *= 0.5 + 0.5 * np.cos(np.linspace(0.0, math.pi, fade_out))
    cleaned -= float(np.mean(cleaned))

    peak = float(np.max(np.abs(cleaned)))
    if not math.isfinite(peak) or peak < 1e-8:
        raise ValueError("synthesized UI cue is silent")

    ceiling_dbfs = min(target_peak_dbfs, -1.0)
    scale = (10.0 ** (ceiling_dbfs / 20.0)) / peak
    cleaned = cleaned * scale

    if channels == 2:
        # Subtle stereo spread while maintaining L/R correlation > 0.95 for clean mono downmix.
        pan = float(rng.uniform(-0.06, 0.06))
        stereo = np.stack([cleaned * (1.0 - pan), cleaned * (1.0 + pan)], axis=1)
        stereo_peak = float(np.max(np.abs(stereo)))
        limit = 10.0 ** (ceiling_dbfs / 20.0)
        if stereo_peak > limit:
            stereo *= limit / stereo_peak
        samples = stereo
    else:
        samples = cleaned[:, None]

    # Final exact zero-mean and safe int16 quantization (strictly <= -1 dBFS, 0 clips).
    samples -= np.mean(samples, axis=0, keepdims=True)
    max_int = int(math.floor((10.0 ** (-1.0 / 20.0)) * 32767.0)) - 1
    pcm = np.clip(np.rint(samples * 32767.0), -max_int, max_int).astype("<i2")
    return pcm


def _dominant_hz(pcm, sr: int) -> float:
    import numpy as np

    mono = np.mean(pcm.astype(np.float64) / 32768.0, axis=1)
    win = np.hanning(len(mono))
    mag = np.abs(np.fft.rfft(mono * win))
    freqs = np.fft.rfftfreq(len(mono), d=1.0 / sr)
    valid = freqs >= 60.0
    if not np.any(valid):
        return 0.0
    idx = int(np.argmax(mag[valid]))
    return round(float(freqs[valid][idx]), 2)


def _write_wav16(path: Path, pcm, sample_rate: int) -> None:
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(int(pcm.shape[1]))
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm.astype("<i2", copy=False).tobytes())


def uisound(job: dict, dest: Path, resolve, render) -> Path:
    """Step entrypoint: synthesize a musically locked UI sound kit and write uisound.json."""
    del resolve, render
    import numpy as np

    cfg = _parse(job)
    intervals = SCALES[cfg["scale"]]
    sr = cfg["sample_rate"]
    channels = cfg["channels"]
    dur_scale = cfg["duration_scale"]
    brightness = cfg["brightness"]
    base_peak = min(cfg["peak_dbfs"], -1.0)

    cues_dir = Path(dest) / "cues"
    cues_dir.mkdir(parents=True, exist_ok=True)

    master_rng = np.random.default_rng(cfg["seed"])
    # Kit-level micro-character so different seeds create distinct but internally coherent kits.
    kit_bright = max(0.05, min(0.95, brightness + float(master_rng.uniform(-0.08, 0.08))))
    kit_detune = 2.0 ** (float(master_rng.uniform(-8.0, 8.0)) / 1200.0)

    cue_reports = []
    for cue in cfg["cues"]:
        degrees, base_dur, default_engine, rel_gain_db, gesture = _CUE_RECIPES[cue]
        engine = default_engine if cfg["style"] == "hybrid" else cfg["style"]
        # Seed per cue deterministically by name so cue ordering does not alter a cue's timbre.
        cue_seed = (cfg["seed"] * 1315423911 + sum((i + 1) * ord(ch) for i, ch in enumerate(cue)) * 2654435761) % (2**63 - 1)
        rng = np.random.default_rng(cue_seed)

        total_dur = base_dur * dur_scale * float(rng.uniform(0.96, 1.04))
        total_n = max(int(round(sr * 0.025)), int(round(sr * total_dur)))
        buf = np.zeros(total_n, dtype=np.float64)

        notes_hz = [_degree_hz(cfg["root_midi"], intervals, d) * kit_detune for d in degrees]
        dissonant = gesture == "dissonant"
        click_noise = gesture == "click"

        if len(notes_hz) == 1:
            f0 = notes_hz[0]
            f_end = f0 * 1.06 if gesture == "rise_micro" else (f0 * 0.92 if gesture == "click" else None)
            buf += _render_note(
                engine, total_n, sr, f0, kit_bright, rng,
                freq_end=f_end, dissonant=dissonant, click_noise=click_noise,
            )
        elif gesture == "dissonant":
            # Two tight dissonant pulses for clear error feedback.
            pulse_n = max(64, int(round(total_n * 0.44)))
            gap_n = max(16, int(round(total_n * 0.08)))
            for p_idx, hz in enumerate(notes_hz):
                start = min(total_n - 1, p_idx * (pulse_n + gap_n))
                avail = min(pulse_n, total_n - start)
                if avail > 16:
                    buf[start : start + avail] += _render_note(
                        engine, avail, sr, hz, kit_bright, rng, dissonant=True
                    )
        else:
            # Multi-note rising/falling/arpeggio motif with overlapping resonant tails.
            count = len(notes_hz)
            step_n = max(32, int(round(total_n / (count + 0.6))))
            for n_idx, hz in enumerate(notes_hz):
                start = min(total_n - 32, int(round(n_idx * step_n * 0.72)))
                avail = total_n - start
                note_len = avail if n_idx == count - 1 else min(avail, int(round(step_n * 1.35)))
                if note_len < 32:
                    continue
                gain = 0.85 + 0.15 * (n_idx / max(1, count - 1))
                buf[start : start + note_len] += gain * _render_note(
                    engine, note_len, sr, hz, kit_bright, rng
                )

        target_peak = max(-18.0, min(-1.0, base_peak + rel_gain_db))
        pcm = _clean_and_normalize(buf, sr, channels, target_peak, rng)
        report = wavcheck.analyze_pcm(pcm, sr)
        if not report["ok"]:
            raise ValueError(f"UI cue {cue!r} failed wavcheck: {report['warnings']}")

        rel_file = f"cues/{cue}.wav"
        _write_wav16(Path(dest) / rel_file, pcm, sr)
        dc = float(np.mean(pcm.astype(np.float64) / 32768.0))

        cue_reports.append({
            "id": cue,
            "file": rel_file,
            "engine": engine,
            "notes_hz": [round(h, 2) for h in notes_hz],
            "dominant_hz": _dominant_hz(pcm, sr),
            "frames": report["frames"],
            "seconds": report["seconds"],
            "peak_dbfs": report["peak_dbfs"],
            "rms_dbfs": report["rms_dbfs"],
            "dc_offset": round(dc, 6),
            "wavcheck_ok": report["ok"],
        })

    manifest = {
        "schema": SCHEMA,
        "seed": cfg["seed"],
        "style": cfg["style"],
        "key": cfg["key"],
        "root_hz": round(cfg["root_hz"], 2),
        "scale": cfg["scale"],
        "duration_scale": cfg["duration_scale"],
        "brightness": cfg["brightness"],
        "sample_rate": sr,
        "channels": channels,
        "count": len(cue_reports),
        "cues": cue_reports,
    }
    out_path = Path(dest) / "uisound.json"
    out_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return out_path
