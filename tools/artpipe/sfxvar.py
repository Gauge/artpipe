"""Seeded SFX variation banks using FFmpeg DSP and NumPy transient/offset shaping."""
from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import wave

import transients
import wavcheck

SCHEMA = "artpipe.sfxvar.v1"
FIELDS = (
    "input count pitch_cents stretch eq_tilt_db transient_mix "
    "start_offset_ms gain_db peak_dbfs sample_rate channels no_repeat weights layers"
)
REQUIRED = "input"
DEFAULTS = {
    "count": 6,
    "pitch_cents": 150.0,
    "stretch": 0.1,
    "eq_tilt_db": 3.0,
    "transient_mix": [0.08, 0.25],
    "start_offset_ms": [0.0, 15.0],
    "gain_db": 1.5,
    "peak_dbfs": -3.0,
    "sample_rate": 48000,
    "channels": "source",
    "no_repeat": 2,
    "weights": "uniform",
}

_ALLOWED = set(FIELDS.split()) | {"id", "seed", "kind"}
_MAX_COUNT = 64


def _is_num(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _parse_range(
    job: dict,
    key: str,
    default,
    *,
    lo_bound: float,
    hi_bound: float,
    symmetric_center: float | None = None,
    scalar_max: float | None = None,
) -> tuple[float, float]:
    raw = job.get(key, default)
    if _is_num(raw):
        val = float(raw)
        if symmetric_center is not None:
            limit = scalar_max if scalar_max is not None else hi_bound - symmetric_center
            if not 0.0 <= val <= limit:
                raise ValueError(f"{key} scalar must be in [0, {limit}]")
            return symmetric_center - val, symmetric_center + val
        limit = scalar_max if scalar_max is not None else hi_bound
        if not lo_bound <= val <= limit:
            raise ValueError(f"{key} scalar must be in [{lo_bound}, {limit}]")
        return lo_bound, val
    if isinstance(raw, list) and len(raw) == 2 and all(_is_num(v) for v in raw):
        lo, hi = float(raw[0]), float(raw[1])
        if not (lo_bound <= lo <= hi <= hi_bound):
            raise ValueError(f"{key} range must satisfy {lo_bound} <= min <= max <= {hi_bound}")
        return lo, hi
    raise ValueError(f"{key} must be a finite number or [min, max] pair")


def source_inputs(job: dict) -> list[str]:
    raw = job.get("input")
    if isinstance(raw, str):
        if not raw.strip():
            raise ValueError("input must be a non-empty WAV path or @step reference")
        return [raw]
    if isinstance(raw, list) and 1 <= len(raw) <= _MAX_COUNT:
        if all(isinstance(item, str) and item.strip() for item in raw):
            return list(raw)
    raise ValueError(f"input must be a WAV path or a list of 1..{_MAX_COUNT} WAV paths")


def variation_files(job: dict) -> list[str]:
    count = job.get("count", DEFAULTS["count"])
    if type(count) is not int or not 1 <= count <= _MAX_COUNT:
        raise ValueError(f"count must be an integer in 1..{_MAX_COUNT}")
    return [f"variations/var_{i:02d}.wav" for i in range(1, count + 1)]


def _parse(job: dict) -> dict:
    if not isinstance(job, dict):
        raise ValueError("sfxvar job must be a JSON object")
    extras = set(job) - _ALLOWED
    if extras:
        raise ValueError(f"unsupported keys {sorted(extras)}")
    if "input" in job:
        sources = source_inputs(job)
    else:
        sources = []

    if "layers" in job:
        transients.validate(job["layers"], len(sources))
    seed = job.get("seed", 42)
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("seed must be a nonnegative 63-bit integer")

    count = job.get("count", DEFAULTS["count"])
    if type(count) is not int or not 1 <= count <= _MAX_COUNT:
        raise ValueError(f"count must be an integer in 1..{_MAX_COUNT}")

    pitch_range = _parse_range(
        job, "pitch_cents", DEFAULTS["pitch_cents"],
        lo_bound=-1200.0, hi_bound=1200.0, symmetric_center=0.0, scalar_max=1200.0,
    )
    stretch_range = _parse_range(
        job, "stretch", DEFAULTS["stretch"],
        lo_bound=0.5, hi_bound=2.0, symmetric_center=1.0, scalar_max=0.5,
    )
    eq_range = _parse_range(
        job, "eq_tilt_db", DEFAULTS["eq_tilt_db"],
        lo_bound=-12.0, hi_bound=12.0, symmetric_center=0.0, scalar_max=12.0,
    )
    transient_range = _parse_range(
        job, "transient_mix", DEFAULTS["transient_mix"],
        lo_bound=0.0, hi_bound=1.0,
    )
    offset_range = _parse_range(
        job, "start_offset_ms", 0 if "layers" in job else DEFAULTS["start_offset_ms"],
        lo_bound=0.0, hi_bound=250.0,
    )
    gain_range = _parse_range(
        job, "gain_db", DEFAULTS["gain_db"],
        lo_bound=-6.0, hi_bound=6.0, symmetric_center=0.0, scalar_max=6.0,
    )

    peak_dbfs = job.get("peak_dbfs", DEFAULTS["peak_dbfs"])
    if not _is_num(peak_dbfs) or not -18.0 <= float(peak_dbfs) <= -1.0:
        raise ValueError("peak_dbfs must be finite and in [-18, -1]")

    sample_rate = job.get("sample_rate", DEFAULTS["sample_rate"])
    if type(sample_rate) is not int or not 8000 <= sample_rate <= 192000:
        raise ValueError("sample_rate must be an integer in 8000..192000")

    channels = job.get("channels", DEFAULTS["channels"])
    if channels != "source" and (type(channels) is not int or channels not in (1, 2)):
        raise ValueError("channels must be 'source', 1, or 2")

    no_repeat = job.get("no_repeat", DEFAULTS["no_repeat"])
    if type(no_repeat) is not int or not 0 <= no_repeat < _MAX_COUNT:
        raise ValueError(f"no_repeat must be an integer in 0..{_MAX_COUNT - 1}")

    raw_weights = job.get("weights", DEFAULTS["weights"])
    if raw_weights == "uniform":
        weights = [1.0] * count
    elif (
        isinstance(raw_weights, list)
        and len(raw_weights) == count
        and all(_is_num(w) and float(w) > 0.0 for w in raw_weights)
    ):
        weights = [float(w) for w in raw_weights]
    else:
        raise ValueError("weights must be 'uniform' or a list of count positive numbers")

    return {
        "sources": sources,
        "seed": seed,
        "count": count,
        "pitch_cents": pitch_range,
        "stretch": stretch_range,
        "eq_tilt_db": eq_range,
        "transient_mix": transient_range,
        "start_offset_ms": offset_range,
        "gain_db": gain_range,
        "peak_dbfs": float(peak_dbfs),
        "sample_rate": sample_rate,
        "channels": channels,
        "no_repeat": no_repeat,
        "weights": weights,
    }


def validate(job: dict) -> None:
    """Lightweight preflight parameter validation (stdlib-only)."""
    _parse(job)


def _stratified(rng, count: int, lo: float, hi: float) -> list[float]:
    if count <= 1 or abs(hi - lo) < 1e-12:
        return [float(rng.uniform(lo, hi)) for _ in range(count)]
    edges = [lo + (hi - lo) * i / count for i in range(count + 1)]
    vals = [float(rng.uniform(edges[i], edges[i + 1])) for i in range(count)]
    order = rng.permutation(count)
    return [vals[int(i)] for i in order]


def _atempo_chain(tempo: float) -> list[str]:
    parts: list[str] = []
    rem = max(0.25, min(4.0, tempo))
    while rem < 0.5:
        parts.append("atempo=0.5")
        rem /= 0.5
    while rem > 2.0:
        parts.append("atempo=2.0")
        rem /= 2.0
    parts.append(f"atempo={rem:.6f}")
    return parts


def _ffmpeg_transform(
    src_path: Path,
    src_rate: int,
    out_rate: int,
    out_channels: int,
    *,
    pitch_cents: float,
    stretch: float,
    eq_tilt_db: float,
    mid_hz: float,
    mid_db: float,
):
    import numpy as np

    pitch_factor = 2.0 ** (pitch_cents / 1200.0)
    pitched_rate = max(1, int(round(src_rate * pitch_factor)))
    actual_pitch = pitched_rate / src_rate
    tempo = 1.0 / (actual_pitch * stretch)
    filters = [
        f"asetrate={pitched_rate}",
        f"aresample={out_rate}",
        *_atempo_chain(tempo),
    ]
    if abs(eq_tilt_db) > 1e-4:
        half = eq_tilt_db * 0.5
        filters.append(f"lowshelf=f=900:g={-half:.4f}:t=s:w=0.65")
        filters.append(f"highshelf=f=1200:g={half:.4f}:t=s:w=0.65")
    if abs(mid_db) > 1e-4:
        filters.append(f"equalizer=f={mid_hz:.2f}:t=q:w=1.4:g={mid_db:.4f}")

    cmd = [
        "ffmpeg", "-nostdin", "-v", "error",
        "-threads", "1",
        "-i", str(src_path),
        "-af", ",".join(filters),
        "-ar", str(out_rate),
        "-ac", str(out_channels),
        "-f", "f32le",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode:
        detail = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg failed ({proc.returncode}) for {src_path.name}: {detail}")
    raw = proc.stdout
    if not raw:
        raise RuntimeError(f"ffmpeg produced empty audio for {src_path.name}")
    return np.frombuffer(raw, dtype="<f4").reshape(-1, out_channels).astype(np.float64)


def _extract_transient_grain(src_samples, src_rate: int, out_rate: int, out_channels: int, rng):
    """Extract and subtly re-shape a short onset grain + band-matched micro-click."""
    import numpy as np

    mono = np.mean(src_samples, axis=1)
    env = np.abs(mono)
    peak_idx = int(np.argmax(env))
    grain_ms = float(rng.uniform(16.0, 34.0))
    grain_len = max(64, int(round(src_rate * grain_ms / 1000.0)))
    start = max(0, peak_idx - grain_len // 5)
    end = min(len(mono), start + grain_len)
    grain = mono[start:end].copy()
    if len(grain) < 32:
        grain = mono[: min(len(mono), max(32, grain_len))].copy()

    # Resample grain with a small seeded pitch offset to avoid comb-filtering.
    micro_pitch = float(rng.uniform(0.84, 1.18))
    target_len = max(32, int(round(len(grain) * (out_rate / src_rate) / micro_pitch)))
    x_old = np.linspace(0.0, 1.0, len(grain), dtype=np.float64)
    x_new = np.linspace(0.0, 1.0, target_len, dtype=np.float64)
    resampled = np.interp(x_new, x_old, grain)

    # Estimate source spectral centroid to tune a subtle percussive tap layer.
    spec = np.abs(np.fft.rfft(resampled))
    freqs = np.fft.rfftfreq(len(resampled), d=1.0 / out_rate)
    spec_sum = float(np.sum(spec))
    centroid = float(np.sum(freqs * spec) / spec_sum) if spec_sum > 1e-12 else 1800.0
    centroid = max(300.0, min(out_rate * 0.35, centroid))

    # Create a band-shaped micro-transient noise + modal tap in FFT domain.
    noise = rng.standard_normal(target_len)
    n_spec = np.fft.rfft(noise)
    bw = max(250.0, centroid * 0.55)
    band = np.exp(-0.5 * ((freqs - centroid) / bw) ** 2)
    band[0] = 0.0
    shaped_noise = np.fft.irfft(n_spec * band, n=target_len)
    t = np.arange(target_len, dtype=np.float64) / out_rate
    tap = np.sin(2.0 * math.pi * centroid * float(rng.uniform(0.85, 1.15)) * t)

    # Fast attack, smooth exponential decay envelope.
    attack_n = max(4, min(target_len // 4, int(round(out_rate * 0.002))))
    env_curve = np.exp(-t / max(0.004, target_len / out_rate * 0.35))
    env_curve[:attack_n] *= np.sin(np.linspace(0.0, math.pi / 2.0, attack_n)) ** 2
    env_curve *= np.sin(np.linspace(math.pi, 0.0, target_len) * 0.5)

    def _unit(arr):
        p = float(np.max(np.abs(arr)))
        return arr / p if p > 1e-12 else arr

    combined = (0.55 * _unit(resampled) + 0.30 * _unit(shaped_noise) + 0.15 * tap) * env_curve
    combined -= float(np.mean(combined))
    peak = float(np.max(np.abs(combined)))
    if peak > 1e-12:
        combined /= peak
    if out_channels == 2:
        # Keep transient strongly mono-compatible (correlation > 0.98).
        pan = float(rng.uniform(-0.08, 0.08))
        return np.stack([combined * (1.0 - pan), combined * (1.0 + pan)], axis=1)
    return combined[:, None]


def _remove_dc_and_fade(samples, sample_rate: int):
    import numpy as np

    n = samples.shape[0]
    if n < 32:
        raise ValueError("variation audio too short after processing")
    # Zero DC bin and attenuate sub-18 Hz rumble via FFT high-pass.
    freqs = np.fft.rfftfreq(n, d=1.0 / sample_rate)
    hp = np.ones_like(freqs)
    hp[0] = 0.0
    sub = (freqs > 0.0) & (freqs < 18.0)
    hp[sub] = (freqs[sub] / 18.0) ** 2
    out = np.empty_like(samples)
    for ch in range(samples.shape[1]):
        out[:, ch] = np.fft.irfft(np.fft.rfft(samples[:, ch]) * hp, n=n)

    fade_in = max(8, min(n // 8, int(round(sample_rate * 0.0025))))
    fade_out = max(16, min(n // 6, int(round(sample_rate * 0.006))))
    out[:fade_in] *= (0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, fade_in)))[:, None]
    out[-fade_out:] *= (0.5 + 0.5 * np.cos(np.linspace(0.0, math.pi, fade_out)))[:, None]
    out -= np.mean(out, axis=0, keepdims=True)
    return out


def _write_wav16(path: Path, pcm, sample_rate: int) -> None:
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(int(pcm.shape[1]))
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm.astype("<i2", copy=False).tobytes())


def sfxvar(job: dict, dest: Path, resolve, render) -> Path:
    """Step entrypoint: render N seeded SFX variations and write variations.json."""
    del render
    import numpy as np

    cfg = _parse(job)
    if not cfg["sources"]:
        raise ValueError("sfxvar requires input WAV path(s)")

    loaded = []
    paths = [Path(resolve(ref)) for ref in cfg["sources"]]
    if "layers" in job:
        mix = transients.render(paths, job["layers"], dest, rate=cfg["sample_rate"])
        paths = [dest / mix["file"]]
    for idx, src_path in enumerate(paths):
        pcm, sr = wavcheck.read_wav16(src_path)
        samples = pcm.astype(np.float64) / 32768.0
        loaded.append({
            "index": idx,
            "path": src_path,
            "file": src_path.name,
            "sample_rate": sr,
            "channels": int(pcm.shape[1]),
            "frames": int(pcm.shape[0]),
            "seconds": round(int(pcm.shape[0]) / sr, 6),
            "samples": samples,
        })

    out_rate = cfg["sample_rate"]
    out_channels = (
        max(item["channels"] for item in loaded)
        if cfg["channels"] == "source"
        else int(cfg["channels"])
    )
    count = cfg["count"]
    master_rng = np.random.default_rng(cfg["seed"])

    # Stratified parameter draws ensure wide de-correlation without collisions.
    pitches = _stratified(master_rng, count, *cfg["pitch_cents"])
    stretches = _stratified(master_rng, count, *cfg["stretch"])
    tilts = _stratified(master_rng, count, *cfg["eq_tilt_db"])
    transient_weights = _stratified(master_rng, count, *cfg["transient_mix"])
    offsets_ms = _stratified(master_rng, count, *cfg["start_offset_ms"])
    gains = _stratified(master_rng, count, *cfg["gain_db"])

    # Distribute sources evenly across variations in a seeded order.
    src_order = [i % len(loaded) for i in range(count)]
    if len(loaded) > 1:
        src_order = [src_order[int(i)] for i in master_rng.permutation(count)]

    var_dir = Path(dest) / "variations"
    var_dir.mkdir(parents=True, exist_ok=True)

    weight_sum = sum(cfg["weights"])
    gain_lo, gain_hi = cfg["gain_db"]
    ceiling_dbfs = min(cfg["peak_dbfs"], -1.0)

    entries = []
    for i in range(count):
        var_seed = int(master_rng.integers(0, 2**63 - 1))
        var_rng = np.random.default_rng(var_seed)
        src = loaded[src_order[i]]
        tilt = tilts[i]
        mid_hz = float(var_rng.uniform(450.0, 3600.0))
        mid_span = max(0.0, min(3.0, abs(cfg["eq_tilt_db"][1] - cfg["eq_tilt_db"][0]) * 0.25))
        mid_db = float(var_rng.uniform(-mid_span, mid_span)) if mid_span > 0.0 else 0.0

        audio = _ffmpeg_transform(
            src["path"],
            src["sample_rate"],
            out_rate,
            out_channels,
            pitch_cents=pitches[i],
            stretch=stretches[i],
            eq_tilt_db=tilt,
            mid_hz=mid_hz,
            mid_db=mid_db,
        )

        # Start offset: trim a bounded slice from the head (clamped so audio stays intact).
        req_offset_ms = offsets_ms[i]
        max_trim = max(0, min(audio.shape[0] // 6, audio.shape[0] - 64))
        trim_samples = min(int(round(req_offset_ms * out_rate / 1000.0)), max_trim)
        if trim_samples > 0:
            audio = audio[trim_samples:]
        actual_offset_ms = round(trim_samples * 1000.0 / out_rate, 3)

        # Layer a seeded onset transient from this or another source.
        t_mix = transient_weights[i]
        if t_mix > 1e-6:
            t_src = loaded[int(var_rng.integers(0, len(loaded)))]
            grain = _extract_transient_grain(
                t_src["samples"], t_src["sample_rate"], out_rate, out_channels, var_rng
            )
            base_peak = float(np.max(np.abs(audio)))
            if base_peak > 1e-8:
                delay_ms = float(var_rng.uniform(0.0, min(12.0, audio.shape[0] * 1000.0 / out_rate * 0.15)))
                delay_n = min(max(0, int(round(delay_ms * out_rate / 1000.0))), max(0, audio.shape[0] - 1))
                avail = min(grain.shape[0], audio.shape[0] - delay_n)
                if avail > 0:
                    audio[delay_n : delay_n + avail] += grain[:avail] * (t_mix * base_peak)

        audio = _remove_dc_and_fade(audio, out_rate)
        peak = float(np.max(np.abs(audio)))
        if not math.isfinite(peak) or peak < 1e-6:
            raise ValueError(f"variation {i + 1} rendered silent or non-finite")

        # Preserve full relative gain spread strictly at or below ceiling_dbfs (<= -1.0 dBFS).
        rel_drop = (gain_hi - gains[i]) if gain_hi > gain_lo else 0.0
        target_peak_dbfs = ceiling_dbfs - rel_drop
        target_linear = 10.0 ** (target_peak_dbfs / 20.0)
        scaled = audio * (target_linear / peak)
        pcm = np.clip(np.rint(scaled * 32767.0), -32766, 32766).astype("<i2")

        report = wavcheck.analyze_pcm(pcm, out_rate)
        if not report["ok"]:
            raise ValueError(f"variation {i + 1} failed wavcheck: {report['warnings']}")

        var_id = f"var_{i + 1:02d}"
        rel_file = f"variations/{var_id}.wav"
        _write_wav16(Path(dest) / rel_file, pcm, out_rate)

        entries.append({
            "id": var_id,
            "file": rel_file,
            "source_index": src["index"],
            "seed": var_seed,
            "weight": round(cfg["weights"][i], 6),
            "probability": round(cfg["weights"][i] / weight_sum, 6),
            "pitch_cents": round(pitches[i], 3),
            "stretch": round(stretches[i], 4),
            "eq_tilt_db": round(tilt, 3),
            "mid_eq_hz": round(mid_hz, 2),
            "mid_eq_db": round(mid_db, 3),
            "transient_mix": round(t_mix, 4),
            "start_offset_ms": actual_offset_ms,
            "gain_db": round(gains[i], 3),
            "frames": report["frames"],
            "seconds": report["seconds"],
            "peak_dbfs": report["peak_dbfs"],
            "rms_dbfs": report["rms_dbfs"],
            "wavcheck_ok": report["ok"],
        })

    no_repeat = min(cfg["no_repeat"], max(0, count - 1))
    manifest = {
        "schema": SCHEMA,
        "seed": cfg["seed"],
        "sources": [
            {k: item[k] for k in ("index", "file", "sample_rate", "channels", "frames", "seconds")}
            for item in loaded
        ],
        "count": count,
        "sample_rate": out_rate,
        "channels": out_channels,
        "playback": {
            "mode": "weighted_random",
            "no_repeat": no_repeat,
            "avoid_last_n": no_repeat,
            "max_consecutive": 1 if no_repeat >= 1 else count,
            "pitch_cents_range": [round(cfg["pitch_cents"][0], 3), round(cfg["pitch_cents"][1], 3)],
            "stretch_range": [round(cfg["stretch"][0], 4), round(cfg["stretch"][1], 4)],
            "gain_db_range": [round(cfg["gain_db"][0], 3), round(cfg["gain_db"][1], 3)],
        },
        "variations": entries,
    }
    if "layers" in job:
        manifest["layers"] = mix
    out_path = Path(dest) / "variations.json"
    out_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return out_path
