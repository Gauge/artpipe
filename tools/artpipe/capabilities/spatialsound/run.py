"""Room impulse response synthesis and convolution."""
import json
import math
from pathlib import Path
import subprocess
import wave

import wavcheck

RATE = 48000
SPEED_OF_SOUND = 343.0


def _decode_48k(path, channels=None):
    """Read WAV at 48 kHz float64 (N, ch), using ffmpeg only when resampling is needed."""
    import numpy as np

    try:
        pcm, rate = wavcheck.read_wav16(path)
        if rate == RATE and (channels is None or pcm.shape[1] == channels):
            return pcm.astype(np.float64) / 32768.0
    except ValueError:
        pass
    out_ch = channels or 2
    res = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path),
         "-ar", str(RATE), "-ac", str(out_ch), "-f", "f32le", "pipe:1"],
        check=True, capture_output=True,
    )
    arr = np.frombuffer(res.stdout, "<f4").reshape(-1, out_ch).astype(np.float64)
    if len(arr) < 16:
        raise ValueError(f"decoded audio too short: {path}")
    return arr


def _write_wav16(path, stereo, *, peak_dbfs=-3.0, rate=RATE):
    import numpy as np

    if stereo.ndim != 2 or stereo.shape[1] != 2 or len(stereo) < 16:
        raise ValueError("expected non-empty stereo array (frames, 2)")
    if not np.isfinite(stereo).all():
        raise ValueError("non-finite samples in spatial render")
    peak = float(np.max(np.abs(stereo)))
    if peak < 1e-8:
        raise ValueError("silent spatial output")
    target = 10.0 ** (float(peak_dbfs) / 20.0)
    scaled = stereo * (target / peak)
    pcm = np.clip(np.rint(scaled * 32767.0), -32766, 32766).astype("<i2")
    with wave.open(str(path), "wb") as out:
        out.setnchannels(2)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(pcm.tobytes())
    return pcm


def _fft_convolve(a, b):
    import numpy as np

    out_len = len(a) + len(b) - 1
    n = 1 << (out_len - 1).bit_length()
    return np.fft.irfft(np.fft.rfft(a, n) * np.fft.rfft(b, n), n)[:out_len]


def _one_pole_lowpass(x, cutoff_hz, rate=RATE):
    import numpy as np

    if cutoff_hz >= rate * 0.42:
        return x.copy()
    alpha = math.exp(-2.0 * math.pi * max(80.0, cutoff_hz) / rate)
    k_len = min(len(x) + 1, max(16, int(math.ceil(math.log(1e-6) / math.log(alpha))) + 1))
    h = (1.0 - alpha) * (alpha ** np.arange(k_len, dtype=np.float64))
    return _fft_convolve(x, h)[:len(x)]


def generate_rir(room, listener, source, *, yaw=0.0, rt60=0.6, damping=0.4,
                 max_order=3, seed=42, rate=RATE):
    """Generate deterministic stereo room impulse response via 3D ISM + damped diffuse tail."""
    import numpy as np

    lx, ly, lz = room
    volume = lx * ly * lz
    area = 2.0 * (lx * ly + ly * lz + lx * lz)
    alpha = min(0.95, max(0.02, 0.161 * volume / max(1e-6, area * rt60)))
    refl_gain = math.sqrt(1.0 - alpha)

    ir_len = min(int(rate * 8.0), max(int(rate * 0.25), int(round(rate * rt60 * 1.15))))
    ir_early = np.zeros((ir_len, 2), dtype=np.float64)

    yaw_r = math.radians(yaw)
    cos_y, sin_y = math.cos(yaw_r), math.sin(yaw_r)

    direct_delay_s = None
    direct_energy = 0.0
    for nx in range(-max_order, max_order + 1):
        ix = nx * lx + (source[0] if nx % 2 == 0 else lx - source[0])
        dx = ix - listener[0]
        for ny in range(-max_order, max_order + 1):
            if abs(nx) + abs(ny) > max_order:
                continue
            iy = ny * ly + (source[1] if ny % 2 == 0 else ly - source[1])
            dy = iy - listener[1]
            for nz in range(-max_order, max_order + 1):
                order = abs(nx) + abs(ny) + abs(nz)
                if order > max_order:
                    continue
                iz = nz * lz + (source[2] if nz % 2 == 0 else lz - source[2])
                dz = iz - listener[2]
                dist = math.sqrt(dx * dx + dy * dy + dz * dz)
                delay_s = dist / SPEED_OF_SOUND
                if order == 0:
                    direct_delay_s = delay_s
                gain = (refl_gain ** order) / max(dist, 0.25)

                # Rotate vector into listener frame.
                x_h = dx * cos_y - dy * sin_y
                y_h = dx * sin_y + dy * cos_y
                az = math.degrees(math.atan2(x_h, y_h))
                el = math.degrees(math.atan2(dz, math.hypot(x_h, y_h)))

                pan = max(-1.0, min(1.0, math.sin(math.radians(az)) * math.cos(math.radians(el))))
                th = (pan + 1.0) * (math.pi / 4.0)
                gl, gr = gain * math.cos(th), gain * math.sin(th)
                dl_s, dr_s = delay_s, delay_s

                for ch, d_sec, g_val in ((0, dl_s, gl), (1, dr_s, gr)):
                    pos = d_sec * rate
                    i0 = int(math.floor(pos))
                    frac = pos - i0
                    if 0 <= i0 < ir_len:
                        ir_early[i0, ch] += g_val * (1.0 - frac)
                    if 0 <= i0 + 1 < ir_len:
                        ir_early[i0 + 1, ch] += g_val * frac
                if order == 0:
                    direct_energy = gl * gl + gr * gr

    # Shift IR so direct sound arrives near t = 0.
    shift = int(round((direct_delay_s or 0.0) * rate))
    if 0 < shift < ir_len:
        shifted = np.zeros_like(ir_early)
        shifted[:ir_len - shift] = ir_early[shift:]
        ir_early = shifted

    # Synthesize seeded stereo decorrelated diffuse tail with two-band HF damping.
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    t = np.arange(ir_len, dtype=np.float64) / rate
    t_mix = min(0.08, max(0.015, math.sqrt(volume) / SPEED_OF_SOUND * 2.5))
    fade_in = np.clip((t - t_mix * 0.4) / max(1e-3, t_mix), 0.0, 1.0)
    decay_lo = np.exp(-6.907755 * t / max(0.05, rt60))
    rt60_hi = max(0.03, rt60 * (1.0 - 0.65 * float(damping)))
    decay_hi = np.exp(-6.907755 * t / rt60_hi)

    noise = rng.standard_normal((ir_len, 2))
    tail = np.zeros((ir_len, 2), dtype=np.float64)
    for ch in range(2):
        lo = _one_pole_lowpass(noise[:, ch], 2200.0, rate=rate)
        hi = noise[:, ch] - lo
        tail[:, ch] = fade_in * (lo * decay_lo + hi * decay_hi)

    # Match diffuse tail level cleanly to room energy.
    tail_rms = math.sqrt(float(np.mean(tail * tail))) + 1e-12
    early_energy = float(np.sum(ir_early * ir_early))
    target_tail_energy = max(early_energy * 0.45, direct_energy * 0.35, 1e-6)
    tail_scale = math.sqrt(target_tail_energy / max(1e-12, float(np.sum(tail * tail))))
    if not math.isfinite(tail_scale):
        tail_scale = 0.05 / tail_rms
    ir = ir_early + tail * tail_scale

    # Gentle fade-out on final 15 ms of IR to avoid truncation clicks.
    fade_n = min(ir_len // 6, int(round(rate * 0.015)))
    if fade_n > 1:
        ir[-fade_n:] *= np.linspace(1.0, 0.0, fade_n)[:, None]

    # Measure direct-to-reverberant ratio (first 5 ms vs remainder).
    early_cut = min(ir_len, max(8, int(round(rate * 0.005))))
    e_direct = float(np.sum(ir[:early_cut] ** 2))
    e_reverb = float(np.sum(ir[early_cut:] ** 2))
    drr_db = round(10.0 * math.log10(max(e_direct, 1e-12) / max(e_reverb, 1e-12)), 2)

    return ir, {"sabine_absorption": round(alpha, 4), "mixing_time_ms": round(t_mix * 1000.0, 2),
                "drr_db": drr_db}


def measure_ir_rt60(ir, rate=RATE):
    """Estimate T60 via Schroeder backward integration (T20 extrapolated x3)."""
    import numpy as np

    energy = np.mean(ir * ir, axis=1)
    edc = np.cumsum(energy[::-1])[::-1]
    peak = float(edc[0]) if len(edc) else 0.0
    if peak <= 1e-15:
        return 0.0
    edc_db = 10.0 * np.log10(np.maximum(edc / peak, 1e-12))
    i_m5 = int(np.argmax(edc_db <= -5.0)) if np.any(edc_db <= -5.0) else 0
    i_m25 = int(np.argmax(edc_db <= -25.0)) if np.any(edc_db <= -25.0) else len(edc_db) - 1
    if i_m25 <= i_m5:
        return round(len(ir) / rate, 4)
    return round(3.0 * (i_m25 - i_m5) / rate, 4)


def _audition_impulse(rate=RATE):
    """Short band-limited percussive clap/click so IR-only spatial.wav is pleasant to audition."""
    import numpy as np

    n = int(round(rate * 0.025))
    t = np.arange(n, dtype=np.float64) / rate
    env = np.exp(-t / 0.004)
    sig = env * (0.6 * np.sin(2.0 * math.pi * 650.0 * t) + 0.4 * np.sin(2.0 * math.pi * 1900.0 * t))
    sig[0] += 0.5
    return sig


def run(step, dest, resolve, render):
    del render
    import numpy as np

    dest = Path(dest)
    if "stems" in step:
        import spatial_audio
        return spatial_audio.render(step, dest, resolve)
    wet = float(step.get("wet", 0.35))
    predelay_ms = float(step.get("predelay_ms", 0.0))
    peak_dbfs = float(step.get("peak_dbfs", -3.0))
    seed = int(step.get("seed", 42))

    room = step.get("room_size", [6, 5, 3])
    listener = step.get("listener_pos") or [room[0]/2, room[1]/2, min(1.6, room[2]/2)]
    source = step.get("source_pos") or [room[0]/2, room[1]*.8, listener[2]]
    yaw = step.get("listener_yaw", 0)

    if step.get("ir"):
        ir_path = Path(resolve(step["ir"]))
        ir = _decode_48k(ir_path, channels=2)
        ir_source = "supplied"
        ir_meta = {"sabine_absorption": None, "mixing_time_ms": None, "drr_db": None}
    else:
        ir, ir_meta = generate_rir(
            room, listener, source,
            yaw=yaw,
            rt60=float(step.get("rt60", 0.6)),
            damping=float(step.get("damping", 0.4)),
            max_order=int(step.get("max_order", 3)),
            seed=seed,
        )
        ir_source = "generated"

    ir_rt60 = measure_ir_rt60(ir)
    ir_wav = dest / "ir.wav"
    _write_wav16(ir_wav, ir, peak_dbfs=-3.0)

    # Normalize IR energy for consistent dry/wet convolution loudness.
    ir_energy = math.sqrt(float(np.mean(np.sum(ir * ir, axis=0))))
    ir_conv = ir / max(ir_energy, 1e-6)

    if step.get("input"):
        dry_path = Path(resolve(step["input"]))
        dry_raw = _decode_48k(dry_path, channels=None)
        dry_mono = dry_raw.mean(axis=1)
        input_mode = "take"
    else:
        dry_mono = _audition_impulse()
        dry_raw = np.column_stack((dry_mono, dry_mono))
        input_mode = "ir_audition"
        wet = 1.0

    dry_stereo = dry_raw if dry_raw.shape[1] == 2 else np.column_stack((dry_mono, dry_mono))

    predelay_samp = int(round(predelay_ms * RATE / 1000.0))
    wet_l = _fft_convolve(dry_stereo[:, 0], ir_conv[:, 0])
    wet_r = _fft_convolve(dry_stereo[:, 1], ir_conv[:, 1])
    wet_stereo = np.column_stack((wet_l, wet_r))
    if predelay_samp > 0:
        wet_stereo = np.pad(wet_stereo, ((predelay_samp, 0), (0, 0)))

    total_len = max(len(dry_stereo), len(wet_stereo))
    mix = np.zeros((total_len, 2), dtype=np.float64)
    mix[:len(dry_stereo)] += (1.0 - wet) * dry_stereo
    mix[:len(wet_stereo)] += wet * wet_stereo

    # Trim dead silence beyond the natural tail (keep at least dry_len + 50 ms).
    min_keep = min(total_len, len(dry_stereo) + int(round(RATE * 0.05)))
    peak_mix = float(np.max(np.abs(mix))) + 1e-12
    tail_thresh = peak_mix * (10.0 ** (-72.0 / 20.0))
    active_idx = np.flatnonzero(np.max(np.abs(mix), axis=1) >= tail_thresh)
    if len(active_idx):
        trim_to = min(total_len, max(min_keep, int(active_idx[-1]) + int(round(RATE * 0.04))))
        mix = mix[:trim_to]

    # Gentle 15 ms fade-out at EOF to prevent boundary ticks.
    fade_n = min(len(mix) // 8, int(round(RATE * 0.015)))
    if fade_n > 1:
        mix[-fade_n:] *= np.linspace(1.0, 0.0, fade_n)[:, None]

    out_wav = dest / "spatial.wav"
    pcm = _write_wav16(out_wav, mix, peak_dbfs=peak_dbfs)
    analysis = wavcheck.analyze_pcm(pcm, RATE)

    # Measure final 50 ms RMS dBFS for tail truncation check.
    tail_n = min(len(pcm), int(round(RATE * 0.050)))
    tail_f = pcm[-tail_n:].astype(np.float64) / 32768.0
    tail_rms = math.sqrt(float(np.mean(tail_f * tail_f)))
    tail_dbfs = round(20.0 * math.log10(tail_rms), 2) if tail_rms > 0 else -120.0

    report = {
        "schema": "artpipe.spatialsound.v1",
        "input_mode": input_mode,
        "ir_source": ir_source,
        "axes": "+X right, +Y forward, +Z up",
        "geometry": {
            "room_size": room,
            "listener_pos": listener,
            "source_pos": source,
            "listener_yaw_deg": yaw,
        },
        "reverb": {
            "target_rt60_s": float(step.get("rt60", 0.6)) if ir_source == "generated" else None,
            "measured_ir_rt60_s": ir_rt60,
            "ir_seconds": round(len(ir) / RATE, 4),
            "wet": wet,
            "predelay_ms": predelay_ms,
            **ir_meta,
        },
        "output": {
            "sample_rate": RATE,
            "channels": 2,
            "seconds": analysis["seconds"],
            "peak_dbfs": analysis["peak_dbfs"],
            "rms_dbfs": analysis["rms_dbfs"],
            "tail_dbfs": tail_dbfs,
            "clipped_samples": analysis["clipped_samples"],
            "mono_downmix": analysis["mono_downmix"],
        },
        "stereo_output": analysis["channels"] == 2 and not analysis["silent"] and analysis["clipped_samples"] == 0,
    }
    (dest / "spatial.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return out_wav


def measure(step, path):
    report = json.loads((Path(path).parent / "spatial.json").read_text(encoding="utf-8"))
    mono = report["output"]["mono_downmix"] or {}
    return {
        "stereo_output": bool(report["stereo_output"]),
        "mono_ratio": float(mono.get("mono_to_stereo_ratio", 0.0)),
        "tail_dbfs": float(report["output"]["tail_dbfs"]),
    }
