"""Read-only PCM, loop and EBU R128 inspection for mono/stereo WAV files."""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
import struct
import subprocess
import wave


FIELDS = "input bpm beats_per_bar loop reference true_peak_dbtp"
REQUIRED = "input"

_ALLOWED = set(FIELDS.split()) | {"id", "seed", "kind"}
_SILENCE_PEAK, _SILENCE_RMS, _LOOP_JUMP_WARN, _SWITCH_JUMP_WARN, _TEMPO_DRIFT_WARN_MS = 1e-4, 1e-5, 0.05, 0.10, 5.0
_LOOP_BAND_WARN_DB, _LOOP_BAND_MIN_SECONDS = 12.0, 4.0
_LOOP_BANDS = (
    ("30-250", 30.0, 250.0),
    ("250-1500", 250.0, 1500.0),
    ("1500-5000", 1500.0, 5000.0),
    ("5000-16000", 5000.0, 16000.0),
)


def _params(job: dict) -> tuple[float | None, int, bool | None, float | None]:
    if not isinstance(job, dict):
        raise ValueError("wavcheck job must be a JSON object")
    extras = set(job) - _ALLOWED
    if extras:
        raise ValueError(f"unsupported keys {sorted(extras)}")
    if "input" in job and (not isinstance(job["input"], str) or not job["input"].strip()):
        raise ValueError("input must be a non-empty path or @step reference")
    if "reference" in job and (not isinstance(job["reference"], str) or not job["reference"].strip()):
        raise ValueError("reference must be a non-empty path or @step reference")
    bpm = None
    if "bpm" in job:
        raw = job["bpm"]
        if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(raw) or not 0 < raw <= 1000:
            raise ValueError("bpm must be finite and in (0, 1000]")
        bpm = float(raw)
    if "reference" in job and bpm is None:
        raise ValueError("reference bar-switch check requires bpm")
    bpb = job["beats_per_bar"] if "beats_per_bar" in job else 4
    if type(bpb) is not int or not 1 <= bpb <= 32:
        raise ValueError("beats_per_bar must be an integer in 1..32")
    loop = job.get("loop")
    if "loop" in job and type(loop) is not bool:
        raise ValueError("loop must be boolean")
    ceiling = None
    if "true_peak_dbtp" in job:
        raw_tp = job["true_peak_dbtp"]
        if isinstance(raw_tp, bool) or not isinstance(raw_tp, (int, float)) or not math.isfinite(raw_tp) or not -60 <= raw_tp <= 0:
            raise ValueError("true_peak_dbtp must be finite and in [-60, 0]")
        ceiling = float(raw_tp)
    return bpm, bpb, loop, ceiling


def validate(job: dict) -> None:
    """Lightweight preflight parameter validation (paths checked by core)."""
    _params(job)


def _dbfs(linear: float) -> float | None:
    return round(20.0 * math.log10(linear), 2) if linear > 0.0 else None


def ffmpeg(src: Path, *args: str) -> str:
    """Run a local audio filter or encoder, keeping FFmpeg logs off CLI stdout."""
    try:
        proc = subprocess.run(
            ["ffmpeg", "-hide_banner", "-nostdin", "-nostats", "-n", "-xerror",
             "-i", str(src.resolve()), "-map", "0:a:0", "-map_metadata", "-1", *args],
            capture_output=True, text=True, errors="replace",
        )
    except FileNotFoundError as exc:
        raise RuntimeError("ffmpeg not found on PATH") from exc
    if proc.returncode:
        raise RuntimeError("ffmpeg failed: " + proc.stderr.strip()[-320:])
    return proc.stderr


def levels(src: Path, rate: int = 48000) -> dict:
    """Measure the actual decoded signal. The R128 gate floor means no reading."""
    # Very low sample rates can make the K-weighting filter unstable.
    filters = "aresample=48000," if rate < 8000 else ""
    log = ffmpeg(src, "-af", filters + "ebur128=peak=true:framelog=verbose", "-f", "null", "-")
    summary = log.rpartition("Summary:")[2]
    loudness = re.search(r"\bI:\s+(\S+) LUFS", summary)
    peak = re.search(r"Peak:\s+(\S+) dBFS", summary)
    if not loudness or not peak:
        raise RuntimeError("ffmpeg returned no EBU R128 summary")
    lufs, dbtp = float(loudness[1]), float(peak[1])
    return {"integrated_lufs": lufs if math.isfinite(lufs) and lufs > -70 else None,
            "true_peak_dbtp": dbtp if math.isfinite(dbtp) else None}


def embedded_loop(src: Path) -> list[int] | None:
    """Read the first forward RIFF smpl loop, skipping PCM and chunk padding."""
    with src.open("rb") as stream:
        stream.seek(12)
        while len(header := stream.read(8)) == 8:
            kind, size = struct.unpack("<4sI", header)
            if kind == b"smpl" and size >= 60:
                data = stream.read(60)
                if len(data) != 60:
                    raise ValueError("truncated WAV smpl chunk")
                fields = struct.unpack("<15I", data)
                if fields[7] and fields[10] == 0:
                    return [fields[11], fields[12] + 1]  # RIFF end is inclusive
                break
            stream.seek(size + (size & 1), 1)
    return None


def check_loop(points: list[int], frames: int) -> None:
    if (not isinstance(points, list) or len(points) != 2
            or not all(type(x) is int for x in points) or not 0 <= points[0] < points[1] <= frames):
        raise ValueError(f"loop_samples needs integer [start, end) within 0..{frames}")


def needs_probe(step):
    """Only skip ffprobe when every WAV header is already readable as PCM."""
    from paths import Store, code_root, runtime_home

    for name in ("input", "reference"):
        if name == "reference" and name not in step:
            continue
        ref = step.get(name)
        if not ref or ref.startswith(("@", "$")):
            return True
        try:
            path = Store(code_root, runtime_home).local(ref)
            if not path.is_file():
                return True
            with wave.open(str(path), "rb") as stream:
                if stream.getsampwidth() not in (2, 3):
                    return True
        except (ValueError, OSError, EOFError, wave.Error):
            return True
    return False


def read_pcm(path: Path, *, multichannel=False) -> tuple[np.ndarray, int, int]:
    """Read 16- or 24-bit PCM. Extra channels require an explicit spatial consumer."""
    import numpy as np
    src = Path(path)
    if not src.is_file():
        raise ValueError(f"wavcheck input must be a file: {src}")
    try:
        with wave.open(str(src), "rb") as wav:
            ch, sw, rate, frames, comp = (wav.getnchannels(), wav.getsampwidth(),
                                          wav.getframerate(), wav.getnframes(), wav.getcomptype())
            if comp != "NONE" or sw not in (2, 3):
                raise ValueError(f"expected uncompressed 16/24-bit PCM WAV, got {comp}/{sw * 8}-bit")
            if not 1 <= ch <= (8 if multichannel else 2) or rate <= 0 or frames <= 0:
                layout = "1..8 channels" if multichannel else "mono/stereo"
                raise ValueError(f"expected {layout} WAV with positive rate and frames, got ch={ch} rate={rate} frames={frames}")
            raw = wav.readframes(frames)
    except (wave.Error, EOFError, OSError) as exc:
        raise ValueError(f"corrupt or unreadable WAV file: {exc}") from exc
    expected = frames * ch * sw
    if len(raw) != expected or src.stat().st_size < 44 + expected:
        raise ValueError(f"truncated WAV PCM data: got {len(raw)} bytes, expected {expected}")
    if sw == 2:
        pcm = np.frombuffer(raw, dtype="<i2")
    else:
        # Sign-extend packed little-endian 24-bit samples without requantizing.
        triplets = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        pcm = triplets[:, 2].view(np.int8).astype(np.int32) << 16
        pcm |= triplets[:, 1].astype(np.int32) << 8
        pcm |= triplets[:, 0]
    return pcm.reshape(frames, ch), rate, sw * 8


def read_wav16(path: Path) -> tuple[np.ndarray, int]:
    pcm, rate, bits = read_pcm(path)
    if bits != 16:
        raise ValueError("expected 16-bit PCM WAV")
    return pcm, rate


def _band_rms(seg: np.ndarray, sample_rate: int) -> dict[str, float]:
    """Parseval-scaled Hann-windowed RMS across channels for each standard frequency band."""
    import numpy as np
    n = int(seg.shape[0])
    if n < 64:
        return {name: 0.0 for name, _, _ in _LOOP_BANDS}
    win = np.hanning(n)[:, None]
    spec = np.fft.rfft(seg * win, axis=0)
    freqs = np.fft.rfftfreq(n, 1.0 / sample_rate)
    pwr = (np.sum(np.abs(spec) ** 2, axis=1) / seg.shape[1]) * (2.0 / (0.375 * (n * n)))
    pwr[0] *= 0.5
    if n % 2 == 0:
        pwr[-1] *= 0.5
    return {
        name: float(np.sqrt(max(0.0, float(np.sum(pwr[(freqs >= f0) & (freqs < f1)])))))
        for name, f0, f1 in _LOOP_BANDS
    }


def _loop_band_balance(
    region: np.ndarray, sample_rate: int, *, silent: bool
) -> tuple[dict[str, float] | None, float | None, bool, str | None]:
    """Compare end-vs-start per-band energy on sustained loops (>= 4 s) to catch mid-loop layer entries."""
    import numpy as np
    loop_len = int(region.shape[0])
    if silent or sample_rate < 8000 or loop_len < round(_LOOP_BAND_MIN_SECONDS * sample_rate):
        return None, None, False, None
    region_rms = float(np.sqrt(np.mean(region * region)))
    if region_rms < _SILENCE_RMS:
        return None, None, False, None
    guard = min(round(0.08 * sample_rate), loop_len // 20)
    span = min(round(4.5 * sample_rate), max(round(0.75 * sample_rate), (loop_len - 2 * guard) // 4))
    if 2 * guard + 2 * span > loop_len:
        return None, None, False, None
    head_bands = _band_rms(region[guard : guard + span], sample_rate)
    tail_bands = _band_rms(region[loop_len - guard - span : loop_len - guard], sample_rate)
    audible = region_rms * (10.0 ** (-22.0 / 20.0))
    floor = region_rms * (10.0 ** (-36.0 / 20.0))
    deltas: dict[str, float] = {}
    for name, _, _ in _LOOP_BANDS:
        if max(head_bands[name], tail_bands[name]) < audible:
            deltas[name] = 0.0
        else:
            deltas[name] = round(
                20.0 * math.log10(max(tail_bands[name], floor) / max(head_bands[name], floor)), 2
            )
    worst_band = max(deltas, key=lambda k: abs(deltas[k]))
    max_abs = round(abs(deltas[worst_band]), 2)
    risk = max_abs >= _LOOP_BAND_WARN_DB
    warn = (
        f"loop end/start band energy differs by {deltas[worst_band]:+.1f} dB in {worst_band} Hz; "
        "loop return may shift timbre"
        if risk else None
    )
    return deltas, max_abs, risk, warn


def analyze_pcm(
    pcm: np.ndarray, sample_rate: int, *, bpm: float | None = None, beats_per_bar: int = 4,
    loop: bool = False, loop_samples: list[int] | None = None, bits: int | str = 16,
    multichannel: bool = False
) -> dict:
    """Inspect PCM samples (frames, channels) without modifying audio."""
    import numpy as np
    if (pcm.ndim != 2 or pcm.shape[0] <= 0 or not 1 <= pcm.shape[1] <= (8 if multichannel else 2)
            or bits not in (16, 24, "float32")
            or pcm.dtype != {16: np.int16, 24: np.int32, "float32": np.float32}[bits]):
        raise ValueError("expected non-empty mono/stereo 16-, 24-bit or float32 PCM")
    if type(sample_rate) is not int or sample_rate <= 0:
        raise ValueError("sample_rate must be a positive integer")
    frames, channels = int(pcm.shape[0]), int(pcm.shape[1])
    scale = 1 if bits == "float32" else 1 << (bits - 1)
    samples = pcm.astype(np.float64) / scale
    peak = float(np.max(np.abs(samples)))
    rms = float(np.sqrt(np.mean(samples * samples)))
    clips = int(np.sum(np.abs(pcm) >= 1)) if bits == "float32" else int(np.sum((pcm == scale - 1) | (pcm == -scale)))
    silent = peak < _SILENCE_PEAK or rms < _SILENCE_RMS
    warnings: list[str] = []
    if silent:
        warnings.append("audio is silent or near-silent")
    if clips > 0:
        warnings.append(f"hard clipping detected ({clips} full-scale sample(s))")

    mono_info = None
    if channels == 2:
        left, right = samples[:, 0], samples[:, 1]
        mono_rms = float(np.sqrt(np.mean((0.5 * (left + right)) ** 2)))
        denom = float(np.linalg.norm(left) * np.linalg.norm(right))
        corr = float(np.dot(left, right) / denom) if denom > 0.0 else 0.0
        ratio = mono_rms / rms if rms > 0.0 else 0.0
        if silent:
            risk = "none"
        elif ratio < 0.5 or corr < -0.25:
            risk = "high"
            warnings.append("high mono downmix phase cancellation risk")
        elif ratio < math.sqrt(0.5) - 1e-4 or corr < 0.0:
            risk = "moderate"
            warnings.append("moderate mono downmix energy loss")
        else:
            risk = "low"
        mono_info = {"correlation": round(corr, 4), "mono_to_stereo_ratio": round(ratio, 4),
                     "level_change_db": _dbfs(ratio), "cancellation_risk": risk}

    loop_info = None
    if loop or loop_samples is not None:
        points = loop_samples if loop_samples is not None else [0, frames]
        check_loop(points, frames)
        start, end = points
        jump = float(np.max(np.abs(samples[end - 1] - samples[start])))
        jump_pcm = None if bits == "float32" else round(jump * scale)
        click_risk = jump >= _LOOP_JUMP_WARN
        if click_risk:
            detail = "" if jump_pcm is None else f" ({jump_pcm} PCM)"
            warnings.append(f"loop boundary jump {jump:.4f}{detail} may click")
        band_deltas, max_band_db, timbre_risk, band_warn = _loop_band_balance(
            samples[start:end], sample_rate, silent=silent
        )
        if band_warn is not None:
            warnings.append(band_warn)
        loop_info = {
            "loop_samples": points,
            "boundary_jump": round(jump, 6),
            "boundary_jump_pcm": jump_pcm,
            "boundary_jump_dbfs": _dbfs(jump),
            "click_risk": click_risk,
            "band_delta_db": band_deltas,
            "max_band_delta_db": max_band_db,
            "timbre_shift_risk": timbre_risk,
        }

    tempo_info = None
    if bpm is not None:
        spb = sample_rate * 60.0 / bpm * beats_per_bar
        exact_bars = frames / spb
        nearest_bars = max(1, round(exact_bars))
        target_frames = round(nearest_bars * spb)
        drift_samples = frames - target_frames
        drift_ms = round(drift_samples * 1000.0 / sample_rate, 3)
        off_grid = abs(drift_ms) > _TEMPO_DRIFT_WARN_MS
        if off_grid:
            warnings.append(f"tempo grid drift {drift_samples:+d} samples ({drift_ms:+.3f} ms) vs {nearest_bars} bar(s)")
        tempo_info = {"bpm": bpm, "beats_per_bar": beats_per_bar, "samples_per_bar": round(spb, 3),
                      "exact_bars": round(exact_bars, 4), "nearest_bars": nearest_bars,
                      "target_frames": target_frames, "drift_samples": drift_samples,
                      "drift_ms": drift_ms, "on_grid": not off_grid}

    return {
        "ok": not warnings, "integrity_ok": True, "channels": channels,
        "bits": bits, "sample_rate": sample_rate, "frames": frames, "seconds": round(frames / sample_rate, 6),
        "peak": round(peak, 6), "peak_dbfs": _dbfs(peak), "rms": round(rms, 6),
        "rms_dbfs": _dbfs(rms), "silent": silent, "hard_clipping": clips > 0,
        "clipped_samples": clips, "mono_downmix": mono_info, "loop": loop_info,
        "tempo_grid": tempo_info, "warnings": warnings,
    }


def pcm_health(pcm, bits):
    """Threshold-free extras from decoded channels, without a float copy."""
    import numpy as np
    scale = 1 if bits == "float32" else 1 << (bits - 1)
    return {"dc_offset": float(np.abs(pcm.mean(axis=0)).max()) / scale,
            "zero_ratio": 1. - np.count_nonzero(pcm.any(axis=1)) / len(pcm),
            "boundary_jump": float(np.abs(pcm[-1].astype(float) - pcm[0]).max()) / scale}


def _read_decoded(src: Path):
    try:
        return read_pcm(src)
    except ValueError as exc:
        if "unknown format" not in str(exc):
            raise
        import audio_timing
        pcm, timing = audio_timing.decode(src)
        if timing["codec"] != "pcm_f32le":
            raise exc
        return pcm, timing["sample_rate"], "float32"


def _inspect_bar_switch(
    pcm, rate: int, bits: int | str, report: dict, ref_src: Path, *,
    bpm: float, beats_per_bar: int, true_peak_dbtp: float | None = None
) -> tuple[dict, list[str]]:
    """Inspect level relation and sample continuity when switching between reference and input at every bar."""
    import numpy as np

    ref_pcm, ref_rate, ref_bits = _read_decoded(ref_src)
    ref_levels = levels(ref_src, ref_rate)
    warnings: list[str] = []
    if ref_rate != rate or ref_pcm.shape != pcm.shape:
        warnings.append(
            f"reference shape/rate mismatch ({ref_pcm.shape}@{ref_rate}Hz vs {pcm.shape}@{rate}Hz)"
        )
        return {
            "compatible": False,
            "reference_sample_rate": ref_rate,
            "reference_frames": int(ref_pcm.shape[0]),
            "reference_channels": int(ref_pcm.shape[1]),
        }, warnings

    ref_tp = ref_levels["true_peak_dbtp"]
    if true_peak_dbtp is not None and ref_tp is not None and ref_tp > true_peak_dbtp:
        warnings.append(f"reference true peak {ref_tp:.2f} dBTP exceeds ceiling {true_peak_dbtp:.2f} dBTP")

    scale_in = 1.0 if bits == "float32" else float(1 << (bits - 1))
    scale_ref = 1.0 if ref_bits == "float32" else float(1 << (ref_bits - 1))
    in_samples = pcm.astype(np.float64) / scale_in
    ref_samples = ref_pcm.astype(np.float64) / scale_ref
    frames = int(pcm.shape[0])
    bars = report["tempo_grid"]["nearest_bars"]
    bounds = [round(b * frames / bars) for b in range(bars + 1)]

    per_bar = []
    max_jump = 0.0
    click_bars = []
    for b in range(bars):
        s0, s1 = bounds[b], bounds[b + 1]
        prev = (s0 - 1) % frames
        ref_rms = float(np.sqrt(np.mean(ref_samples[s0:s1] ** 2))) if s1 > s0 else 0.0
        in_rms = float(np.sqrt(np.mean(in_samples[s0:s1] ** 2))) if s1 > s0 else 0.0
        ref_db = _dbfs(ref_rms)
        in_db = _dbfs(in_rms)
        delta_db = round(in_db - ref_db, 2) if (in_db is not None and ref_db is not None) else None
        jump_to_in = float(np.max(np.abs(ref_samples[prev] - in_samples[s0])))
        jump_to_ref = float(np.max(np.abs(in_samples[prev] - ref_samples[s0])))
        bar_jump = max(jump_to_in, jump_to_ref)
        if bar_jump > max_jump:
            max_jump = bar_jump
        if bar_jump >= _SWITCH_JUMP_WARN:
            click_bars.append(b + 1)
            warnings.append(f"bar {b + 1} switch boundary jump {bar_jump:.4f} may click")
        per_bar.append({
            "bar": b + 1,
            "frame": s0,
            "reference_rms_dbfs": ref_db,
            "input_rms_dbfs": in_db,
            "delta_db": delta_db,
            "jump_to_input": round(jump_to_in, 6),
            "jump_to_reference": round(jump_to_ref, 6),
        })

    in_lufs = report["integrated_lufs"]
    ref_lufs = ref_levels["integrated_lufs"]
    delta_lu = round(in_lufs - ref_lufs, 2) if (in_lufs is not None and ref_lufs is not None) else None
    bar_deltas = [row["delta_db"] for row in per_bar if row["delta_db"] is not None]
    min_bar_delta = min(bar_deltas) if bar_deltas else None
    relation_preserved = bool(
        delta_lu is not None and delta_lu > 0.0
        and min_bar_delta is not None and min_bar_delta >= -0.1
    )
    if not relation_preserved:
        warnings.append(
            f"bar switch loudness relation inverted or flat (delta_lu={delta_lu}, min_bar_delta_db={min_bar_delta})"
        )
    elif delta_lu is not None and delta_lu > 10.0:
        warnings.append(f"bar switch loudness jump {delta_lu:+.2f} LU exceeds 10.0 LU")

    return {
        "compatible": True,
        "bars": bars,
        "reference_lufs": ref_lufs,
        "reference_true_peak_dbtp": ref_tp,
        "input_lufs": in_lufs,
        "loudness_delta_lu": delta_lu,
        "min_bar_delta_db": min_bar_delta,
        "relation_preserved": relation_preserved,
        "max_boundary_jump": round(max_jump, 6),
        "max_boundary_jump_dbfs": _dbfs(max_jump),
        "click_risk": bool(click_bars),
        "click_bars": click_bars,
        "per_bar": per_bar,
    }, warnings


def inspect_wav(
    src: Path, *, bpm=None, beats_per_bar=4, loop: bool | None = None,
    reference: Path | None = None, true_peak_dbtp: float | None = None
) -> dict:
    """Inspect an embedded loop by default, or the full clip if explicitly requested."""
    pcm, rate, bits = _read_decoded(src)
    points = embedded_loop(src) if loop is not False else None
    report = analyze_pcm(pcm, rate, bits=bits, bpm=bpm, beats_per_bar=beats_per_bar,
                         loop=bool(loop), loop_samples=points)
    report.update(pcm_health(pcm, bits))
    report.update(levels(src, rate))
    if true_peak_dbtp is not None:
        report["ceiling_dbtp"] = true_peak_dbtp
        tp = report["true_peak_dbtp"]
        if tp is not None and tp > true_peak_dbtp:
            report["warnings"].append(f"true peak {tp:.2f} dBTP exceeds ceiling {true_peak_dbtp:.2f} dBTP")
    if reference is not None:
        switch_rep, switch_warn = _inspect_bar_switch(
            pcm, rate, bits, report, Path(reference),
            bpm=bpm, beats_per_bar=beats_per_bar, true_peak_dbtp=true_peak_dbtp
        )
        report["bar_switch"] = switch_rep
        report["warnings"].extend(switch_warn)
    report["ok"] = not report["warnings"]
    return report


def wavcheck(job: dict, dest: Path, resolve, render) -> Path:
    """Step entrypoint: inspect WAV asset and write wavcheck.json in dest."""
    del render
    bpm, beats_per_bar, loop, ceiling = _params(job)
    if not job.get("input"):
        raise ValueError("wavcheck requires input WAV path")
    ref_path = Path(resolve(job["reference"])) if "reference" in job else None
    report = inspect_wav(
        Path(resolve(job["input"])), bpm=bpm, beats_per_bar=beats_per_bar,
        loop=loop, reference=ref_path, true_peak_dbtp=ceiling
    )
    out = Path(dest) / "wavcheck.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return out
