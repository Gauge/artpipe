"""CPU audio makers for sound sample recipes: damaged speech, narrowband speech, stems and field takes."""
from __future__ import annotations

import math
from pathlib import Path
import wave

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

from samples_make import spoken


def _write_wav(path: Path, samples: np.ndarray, rate: int) -> Path:
    pcm = np.clip(np.rint(samples * 32767.0), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1 if pcm.ndim == 1 else pcm.shape[1])
        wf.setsampwidth(2)
        wf.setframerate(int(rate))
        wf.writeframes(pcm.tobytes())
    return path


def _scale_case(samples: np.ndarray, options: dict, peak: float = 0.72) -> np.ndarray:
    top = max(float(np.max(np.abs(samples))), 1e-6)
    norm = samples * (peak / top)
    case = options.get("awkward")
    if case == "quiet":
        return np.clip(norm * 0.015, -1.0, 1.0)
    if case == "clipped":
        return np.clip(norm * 4.5, -1.0, 1.0)
    return np.clip(norm, -1.0, 1.0)


def damaged_speech(options: dict, r, out: Path) -> Path:
    """Speech recording planted with 60 Hz mains hum, broadband hiss and impulse clicks."""
    speech, sr = spoken(options.get("text", "Check the signal on channel four."), r)
    rng = np.random.default_rng(r.randrange(2**32))
    pad = int(0.18 * sr)
    y = np.pad(speech, (pad, pad))
    n = len(y)
    t = np.arange(n, dtype=np.float64) / float(sr)

    hum_hz = float(options.get("hum_hz", 60.0))
    hum = (
        0.036 * np.sin(math.tau * hum_hz * t + r.uniform(0, math.tau))
        + 0.018 * np.sin(math.tau * 2.0 * hum_hz * t + r.uniform(0, math.tau))
        + 0.009 * np.sin(math.tau * 3.0 * hum_hz * t)
    )
    hiss = 0.016 * rng.standard_normal(n)
    y = y + hum + hiss

    n_clicks = r.randint(6, 10)
    for pos in np.linspace(int(0.08 * n), int(0.92 * n), n_clicks, dtype=int):
        sign = 1.0 if r.random() < 0.5 else -1.0
        amp = r.uniform(0.55, 0.85) * sign
        y[pos : min(n, pos + 2)] = amp

    return _write_wav(out / "damaged_speech.wav", _scale_case(y, options, peak=0.82), sr)


def muffled_speech(options: dict, r, out: Path) -> Path:
    """Narrowband 8 kHz (or 12 kHz) speech lacking high-frequency air and sibilance."""
    speech, sr = spoken(options.get("text", "Bring a lantern to the north bridge."), r)
    target_sr = int(options.get("rate", 8000))
    cutoff = min(0.43 * target_sr, 0.43 * sr)
    if len(speech) > 32 and cutoff > 400:
        sos = butter(4, cutoff, btype="lowpass", fs=float(sr), output="sos")
        speech = sosfiltfilt(sos, speech, padlen=min(24, len(speech) - 1))
    g = math.gcd(sr, target_sr)
    narrow = resample_poly(speech, target_sr // g, sr // g)
    return _write_wav(out / "muffled_speech.wav", _scale_case(narrow, options, peak=0.70), target_sr)


def mixed_stem(options: dict, r, out: Path) -> Path:
    """Noisy speech with background drone/percussion (`of='speech'`) or 4-part band mix (`of='music'`)."""
    rng = np.random.default_rng(r.randrange(2**32))
    mode = options.get("of", "speech")
    if mode == "speech":
        speech, sr = spoken(options.get("text", "Hold the line until the bell rings."), r)
        pad = int(0.28 * sr)
        y = np.pad(speech, (pad, pad))
        n = len(y)
        t = np.arange(n, dtype=np.float64) / float(sr)
        base_f = r.uniform(130.0, 210.0)
        bg_drone = 0.045 * (
            np.sin(math.tau * base_f * t)
            + 0.6 * np.sin(math.tau * base_f * 1.5 * t)
            + 0.35 * np.sin(math.tau * base_f * 2.0 * t)
        )
        bg_hiss = np.convolve(rng.standard_normal(n), np.ones(12) / 12.0, mode="same") * 0.028
        ticks = np.zeros(n, dtype=np.float64)
        step = int(r.uniform(0.32, 0.48) * sr)
        for p in range(pad // 2, n - sr // 10, step):
            ln = min(int(0.035 * sr), n - p)
            tt = np.arange(ln) / float(sr)
            ticks[p : p + ln] += 0.08 * rng.standard_normal(ln) * np.exp(-tt / 0.008)
        return _write_wav(out / "noisy_speech.wav", _scale_case(y + bg_drone + bg_hiss + ticks, options, peak=0.75), sr)

    # 4-part music mix at 44.1 kHz: drums (kick/snare/hat) + bass + mid chords + voice
    sr = 44100
    bpm = r.uniform(104.0, 132.0)
    beat_s = 60.0 / bpm
    seconds = 4.0 * beat_s * 1.5  # 6 beats (~2.7–3.4 s)
    n = int(round(seconds * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)

    drums = np.zeros(n, dtype=np.float64)
    bass = np.zeros(n, dtype=np.float64)
    chords = np.zeros(n, dtype=np.float64)

    root_hz = r.uniform(55.0, 82.0)  # A1..E2 bass register
    scale_ratios = [1.0, 1.12246, 1.25992, 1.49831, 1.33484, 1.18921]

    n_beats = int(seconds / beat_s)
    for b in range(n_beats):
        p0 = int(round(b * beat_s * sr))
        # Kick on even beats, snare on odd beats
        if b % 2 == 0:
            kl = min(int(0.22 * sr), n - p0)
            kt = np.arange(kl) / float(sr)
            phase = math.tau * (48.0 * kt + 11.0 * (1.0 - np.exp(-kt / 0.025)))
            drums[p0 : p0 + kl] += 0.48 * np.sin(phase) * np.exp(-kt / 0.085)
        else:
            sl = min(int(0.18 * sr), n - p0)
            st = np.arange(sl) / float(sr)
            sn_noise = rng.standard_normal(sl) * np.exp(-st / 0.045)
            sn_body = np.sin(math.tau * 185.0 * st) * np.exp(-st / 0.035)
            drums[p0 : p0 + sl] += 0.34 * (0.7 * sn_noise + 0.5 * sn_body)

        # Crisp high-frequency hi-hat on eighth notes (6–10 kHz energy)
        for sub in (0, 1):
            hp = int(round((b + 0.5 * sub) * beat_s * sr))
            if hp < n - 64:
                hl = min(int(0.05 * sr), n - hp)
                ht = np.arange(hl) / float(sr)
                raw_hat = np.diff(rng.standard_normal(hl + 1))
                drums[hp : hp + hl] += (0.16 if sub == 0 else 0.11) * raw_hat * np.exp(-ht / 0.014)

        # Walking bass note (<160 Hz)
        bl = min(int(0.92 * beat_s * sr), n - p0)
        if bl > 32:
            bt = np.arange(bl) / float(sr)
            bf = root_hz * scale_ratios[b % len(scale_ratios)]
            env = np.minimum(bt / 0.008, 1.0) * np.exp(-bt / (0.55 * beat_s))
            bass[p0 : p0 + bl] += 0.36 * env * (np.sin(math.tau * bf * bt) + 0.45 * np.sin(math.tau * 2 * bf * bt))

    # Mid-register chord progression (260–900 Hz)
    chord_root = root_hz * 4.0
    for mult in (1.0, 1.25992, 1.49831, 2.0):
        chords += 0.075 * np.sin(math.tau * chord_root * mult * t) * (0.8 + 0.2 * np.sin(math.tau * 2.5 * t))

    # Vocal phrase overlaid across the mix
    vox, v_sr = spoken(options.get("text", "Sing out across the harbour."), r)
    g = math.gcd(v_sr, sr)
    vox44 = resample_poly(vox, sr // g, v_sr // g)
    voice = np.zeros(n, dtype=np.float64)
    v_start = min(int(0.12 * sr), n // 6)
    v_len = min(len(vox44), n - v_start)
    if v_len > 0:
        voice[v_start : v_start + v_len] = vox44[:v_len] * 0.42

    mix = drums + bass + chords + voice
    return _write_wav(out / "band_mix.wav", _scale_case(mix, options, peak=0.80), sr)


def field_take(options: dict, r, out: Path) -> Path:
    """Field recording with 4–5 distinct foreground foley hits followed by a steady continuous ambience bed."""
    sr = 44100
    seconds = float(options.get("seconds", 3.4))
    n = int(round(seconds * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    rng = np.random.default_rng(r.randrange(2**32))

    # Steady continuous wind/brook ambience bed (~ -20 dBFS, zero dropouts)
    k = r.randint(8, 28)
    bed = np.convolve(rng.standard_normal(n), np.ones(k) / float(k), mode="same")
    bed /= max(float(np.sqrt(np.mean(bed * bed))), 1e-6)
    bed *= 0.075 * (1.0 + 0.12 * np.sin(math.tau * r.uniform(0.4, 1.1) * t))

    # 4 distinct foreground transient impacts in the first half (0.12..1.65 s), leaving 1.75..3.4 s pure steady bed
    hits = np.zeros(n, dtype=np.float64)
    n_hits = r.randint(4, 5)
    for onset_s in np.linspace(0.14, 1.52, n_hits):
        p = int(round(onset_s * sr))
        hl = min(int(0.24 * sr), n - p)
        if hl <= 16:
            continue
        ht = np.arange(hl) / float(sr)
        f0 = r.uniform(180.0, 620.0)
        transient = (0.45 * rng.standard_normal(hl) * np.exp(-ht / 0.018)
                     + 0.75 * np.sin(math.tau * f0 * ht) * np.exp(-ht / 0.055))
        hits[p : p + hl] += transient * 0.85

    return _write_wav(out / "field_take.wav", _scale_case(bed + hits, options, peak=0.78), sr)
