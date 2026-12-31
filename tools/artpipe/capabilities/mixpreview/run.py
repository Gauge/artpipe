"""Timeline audio preview mixer with dialogue/effects/music buses, sidechain ducking and peak checks."""
from __future__ import annotations

import json
import math
from pathlib import Path
import wave

import numpy as np

import wavcheck

SCHEMA = "artpipe.mixpreview.v1"
BUSES = ("dialogue", "effects", "music")
DUCK_DEFAULTS = {
    "enabled": False,
    "source": "dialogue",
    "targets": ["music"],
    "threshold_db": -36.0,
    "reduction_db": 6.0,
    "attack_ms": 30.0,
    "hold_ms": 80.0,
    "release_ms": 250.0,
}


def _dbfs(linear: float) -> float | None:
    return round(20.0 * math.log10(linear), 2) if linear > 1e-12 else None


def _lin(db: float) -> float:
    return 10.0 ** (db / 20.0)


def _resample(samples: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr:
        return samples
    try:
        from scipy.signal import resample_poly
        g = math.gcd(src_sr, dst_sr)
        return resample_poly(samples, dst_sr // g, src_sr // g, axis=0).astype(np.float64)
    except Exception:
        n_src = samples.shape[0]
        n_dst = max(1, int(round(n_src * dst_sr / src_sr)))
        x_old = np.linspace(0.0, 1.0, n_src, endpoint=False)
        x_new = np.linspace(0.0, 1.0, n_dst, endpoint=False)
        cols = [np.interp(x_new, x_old, samples[:, c]) for c in range(samples.shape[1])]
        return np.stack(cols, axis=1).astype(np.float64)


def _to_channels(samples: np.ndarray, out_ch: int, pan: float) -> np.ndarray:
    in_ch = samples.shape[1]
    if out_ch == 1:
        return np.mean(samples, axis=1, keepdims=True)
    # Equal-power stereo panning / balance
    theta = (pan + 1.0) * (math.pi / 4.0)
    gl, gr = math.cos(theta), math.sin(theta)
    if in_ch == 1:
        mono = samples[:, 0]
        return np.stack([mono * gl, mono * gr], axis=1)
    # Stereo source: center pan (0.0) preserves unity stereo; panning attenuates opposite side smoothly
    norm = math.sqrt(2.0)
    return np.stack([samples[:, 0] * min(1.0, gl * norm), samples[:, 1] * min(1.0, gr * norm)], axis=1)


def _apply_fades(buf: np.ndarray, sr: int, fade_in_ms: float, fade_out_ms: float) -> np.ndarray:
    n = buf.shape[0]
    fi = min(int(round(sr * fade_in_ms / 1000.0)), n // 2)
    fo = min(int(round(sr * fade_out_ms / 1000.0)), n // 2)
    if fi > 1:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fi)))[:, None]
        buf[:fi] *= ramp
    if fo > 1:
        ramp = 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, fo)))[:, None]
        buf[n - fo :] *= ramp
    return buf


def _compute_ducking_curve(source_bus: np.ndarray, sr: int, cfg: dict) -> tuple[np.ndarray, dict]:
    n = source_bus.shape[0]
    if not cfg["enabled"] or cfg["reduction_db"] <= 0.0 or n == 0:
        return np.zeros(n, dtype=np.float64), {
            "enabled": bool(cfg["enabled"]),
            "source": cfg["source"],
            "targets": list(cfg["targets"]),
            "max_reduction_db": 0.0,
            "mean_active_reduction_db": 0.0,
            "ducked_seconds": 0.0,
        }

    mono = np.mean(source_bus, axis=1)
    hop = max(16, int(round(sr * 0.005)))
    win = max(hop, int(round(sr * 0.010)))
    n_blocks = max(1, int(math.ceil(n / hop)))
    sq = mono * mono
    csum = np.concatenate(([0.0], np.cumsum(sq)))

    starts = np.minimum(np.arange(n_blocks) * hop, max(0, n - 1))
    ends = np.minimum(starts + win, n)
    counts = np.maximum(1, ends - starts)
    rms = np.sqrt(np.maximum((csum[ends] - csum[starts]) / counts, 0.0))
    rms_db = 20.0 * np.log10(np.maximum(rms, 1e-10))

    thresh = float(cfg["threshold_db"])
    max_red = float(cfg["reduction_db"])
    hold_blocks = int(round((float(cfg["hold_ms"]) / 1000.0) * sr / hop))
    dt_ms = hop * 1000.0 / sr
    atk_a = 1.0 - math.exp(-dt_ms / max(0.5, float(cfg["attack_ms"]))) if cfg["attack_ms"] > 0 else 1.0
    rel_a = 1.0 - math.exp(-dt_ms / max(0.5, float(cfg["release_ms"]))) if cfg["release_ms"] > 0 else 1.0

    # Hold gate + exponential attack/release smoother (in dB reduction)
    red_blocks = np.zeros(n_blocks, dtype=np.float64)
    hold_rem = 0
    cur = 0.0
    for i in range(n_blocks):
        if rms_db[i] >= thresh:
            hold_rem = hold_blocks
            target = max_red
        elif hold_rem > 0:
            hold_rem -= 1
            target = max_red
        else:
            target = 0.0
        coeff = atk_a if target > cur else rel_a
        cur += coeff * (target - cur)
        red_blocks[i] = cur

    block_pos = np.minimum(np.arange(n_blocks) * hop, max(0, n - 1))
    sample_pos = np.arange(n, dtype=np.float64)
    curve_db = np.interp(sample_pos, block_pos, red_blocks)

    active_mask = curve_db > 0.25
    ducked_s = float(np.sum(active_mask)) / sr
    max_applied = float(np.max(curve_db)) if n else 0.0
    mean_active = float(np.mean(curve_db[active_mask])) if np.any(active_mask) else 0.0
    return curve_db, {
        "enabled": True,
        "source": cfg["source"],
        "targets": list(cfg["targets"]),
        "threshold_db": round(thresh, 2),
        "target_reduction_db": round(max_red, 2),
        "max_reduction_db": round(max_applied, 2),
        "mean_active_reduction_db": round(mean_active, 2),
        "ducked_seconds": round(ducked_s, 4),
    }


def _apply_limiter(buf: np.ndarray, sr: int, ceiling_dbfs: float) -> tuple[np.ndarray, float]:
    ceiling = _lin(ceiling_dbfs)
    peak_env = np.max(np.abs(buf), axis=1)
    if float(np.max(peak_env)) <= ceiling:
        return buf, 0.0
    # Smooth lookahead-style peak envelope + gain reduction
    hop = max(8, int(round(sr * 0.002)))
    n = buf.shape[0]
    n_blocks = max(1, int(math.ceil(n / hop)))
    pad = n_blocks * hop - n
    padded = np.pad(peak_env, (0, pad)) if pad else peak_env
    blk_peak = np.max(padded.reshape(n_blocks, hop), axis=1)
    # One-block lookahead max
    if n_blocks > 1:
        blk_peak[:-1] = np.maximum(blk_peak[:-1], blk_peak[1:])
    need_gain = np.where(blk_peak > ceiling, ceiling / np.maximum(blk_peak, 1e-12), 1.0)
    # Fast attack, gentle 60ms release on gain
    rel_a = 1.0 - math.exp(-(hop * 1000.0 / sr) / 60.0)
    smooth = np.empty_like(need_gain)
    g = 1.0
    for i, target in enumerate(need_gain):
        if target < g:
            g = target
        else:
            g += rel_a * (target - g)
        smooth[i] = g
    sample_gain = np.interp(np.arange(n, dtype=np.float64), np.arange(n_blocks) * hop, smooth)
    out = buf * sample_gain[:, None]
    # Hard safety catch for any inter-block sample peak above ceiling
    over = np.max(np.abs(out), axis=1)
    over_mask = over > ceiling
    if np.any(over_mask):
        out[over_mask] *= (ceiling / over[over_mask])[:, None]
    min_gain = float(np.min(sample_gain))
    max_red_db = round(-20.0 * math.log10(max(min_gain, 1e-9)), 2)
    return out, max_red_db


def _approx_true_peak_dbfs(samples: np.ndarray) -> float | None:
    """4x oversampled peak estimate using Catmull-Rom cubic interpolation."""
    n = samples.shape[0]
    if n < 4:
        return _dbfs(float(np.max(np.abs(samples))))
    best = float(np.max(np.abs(samples)))
    y0, y1, y2, y3 = samples[:-3], samples[1:-2], samples[2:-1], samples[3:]
    for t in (0.25, 0.5, 0.75):
        t2, t3 = t * t, t * t * t
        interp = 0.5 * (
            (2.0 * y1)
            + (-y0 + y2) * t
            + (2.0 * y0 - 5.0 * y1 + 4.0 * y2 - y3) * t2
            + (-y0 + 3.0 * y1 - 3.0 * y2 + y3) * t3
        )
        cand = float(np.max(np.abs(interp)))
        if cand > best:
            best = cand
    return _dbfs(best)


def _bus_stats(buf: np.ndarray, sr: int) -> dict:
    peak = float(np.max(np.abs(buf))) if buf.size else 0.0
    rms = float(np.sqrt(np.mean(buf * buf))) if buf.size else 0.0
    active = float(np.mean(np.max(np.abs(buf), axis=1) > 1e-4)) * (buf.shape[0] / sr) if buf.size else 0.0
    return {
        "peak_dbfs": _dbfs(peak),
        "rms_dbfs": _dbfs(rms),
        "active_seconds": round(active, 4),
    }


def _is_loop_clip(path: Path, bus: str) -> bool:
    """Detect whether an input clip is loopable (embedded smpl, loop sidecar, or music/ambience bus)."""
    if bus == "music":
        return True
    if wavcheck.embedded_loop(path) is not None:
        return True
    for name, key in (("audio.json", "loop_samples"), ("audiopack.json", "loop_samples")):
        side = path.with_name(name)
        if side.is_file():
            try:
                doc = json.loads(side.read_text(encoding="utf-8-sig"))
                if isinstance(doc, dict) and doc.get(key) is not None:
                    return True
            except Exception:
                pass
    score_side = path.with_name("score.json")
    if score_side.is_file():
        try:
            doc = json.loads(score_side.read_text(encoding="utf-8-sig"))
            if isinstance(doc, dict) and doc.get("loop", True):
                return True
        except Exception:
            pass
    if path.with_name("events.json").is_file():
        return True
    return False


def _normalize_quiet_dialogue(arr: np.ndarray, sr: int) -> tuple[np.ndarray, float]:
    """Bring quiet speech up to normal dialogue loudness (-19 LUFS) before mixing and ducking."""
    if arr.size == 0:
        return arr, 0.0
    peak = float(np.max(np.abs(arr)))
    if peak <= 1e-4:
        return arr, 0.0
    loud_db = None
    try:
        import audioqa
        loud_db = audioqa.measure_loudness(arr, sr)["integrated_lufs"]
    except Exception:
        loud_db = None
    if loud_db is None:
        mono = np.mean(arr, axis=1)
        win = max(16, min(len(mono), int(round(sr * 0.020))))
        n = max(1, len(mono) // win)
        blocks = mono[: n * win].reshape(n, win)
        rms_b = np.sqrt(np.mean(blocks * blocks, axis=1))
        voiced = rms_b[rms_b >= max(peak * 0.1, 1e-4)]
        active_rms = float(np.sqrt(np.mean(voiced * voiced))) if len(voiced) else float(np.sqrt(np.mean(mono * mono)))
        loud_db = 20.0 * math.log10(max(active_rms, 1e-6))
    if loud_db >= -24.0:
        return arr, 0.0
    want_db = -19.0 - float(loud_db)
    max_db = -2.0 - 20.0 * math.log10(peak)
    gain_db = min(want_db, max_db)
    if gain_db <= 0.5:
        return arr, 0.0
    return arr * _lin(gain_db), round(gain_db, 2)


def _tile_loop(src: np.ndarray, want_f: int, sr: int) -> np.ndarray:
    """Repeat a clip to `want_f` frames, crossfading internal joins only if its raw ends jump."""
    n = src.shape[0]
    if want_f <= n:
        return src[:want_f].copy()
    jump = float(np.max(np.abs(src[-1] - src[0]))) if n >= 2 else 0.0
    xf = min(int(round(0.040 * sr)), n // 6) if jump > 0.025 and n >= 24 else 0
    if xf < 2:
        reps = int(math.ceil(want_f / n))
        return np.tile(src, (reps, 1))[:want_f].copy()
    step = n - xf
    out = np.zeros((want_f, src.shape[1]), dtype=np.float64)
    w = (0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, xf))))[:, None]
    pos = 0
    first = min(want_f, n)
    out[:first] = src[:first]
    pos = step
    while pos < want_f:
        ov = min(xf, want_f - pos)
        if ov > 0:
            out[pos : pos + ov] = out[pos : pos + ov] * (1.0 - w[:ov]) + src[:ov] * w[:ov]
        rem_start = pos + ov
        if rem_start < want_f:
            take = min(n - ov, want_f - rem_start)
            out[rem_start : rem_start + take] = src[ov : ov + take]
        pos += step
    return out


def _auto_placements(loaded: dict[str, list[dict]], *, sequential: bool = False) -> list[dict]:
    items = []
    if sequential:
        t = 0.0
        for idx, clip in enumerate(loaded["music"]):
            items.append({"bus": "music", "clip": idx, "start_s": round(t, 4), "label": f"music_{idx + 1:02d}"})
            t += clip["seconds"]
        t = 0.25 if loaded["music"] else 0.0
        for idx, clip in enumerate(loaded["dialogue"]):
            items.append({"bus": "dialogue", "clip": idx, "start_s": round(t, 4), "label": f"dialogue_{idx + 1:02d}"})
            t += clip["seconds"] + 0.25
        t = 0.0
        for idx, clip in enumerate(loaded["effects"]):
            items.append({"bus": "effects", "clip": idx, "start_s": round(t, 4), "label": f"effect_{idx + 1:02d}"})
            t += clip["seconds"] + 0.5
        return items

    # Default: everything sounds together at 0 s; shorter loops repeat until the longest input ends.
    longest_s = max((clip["seconds"] for clips in loaded.values() for clip in clips), default=0.0)
    for bus, prefix in (("music", "music"), ("dialogue", "dialogue"), ("effects", "effect")):
        for idx, clip in enumerate(loaded[bus]):
            entry = {"bus": bus, "clip": idx, "start_s": 0.0, "label": f"{prefix}_{idx + 1:02d}"}
            is_loop = bool(clip.get("is_loop", bus == "music"))
            if is_loop and 0.0 < clip["seconds"] < longest_s:
                entry["loop"] = True
                entry["duration_s"] = longest_s
            items.append(entry)
    return items


def run(step: dict, dest: Path, resolve, render) -> Path:
    del render
    sr = int(step["sample_rate"])
    out_ch = int(step["channels"])

    loaded: dict[str, list[dict]] = {bus: [] for bus in BUSES}
    for bus in BUSES:
        for ref in step.get(bus) or []:
            path = Path(resolve(ref))
            pcm, src_sr = wavcheck.read_wav16(path)
            arr = _resample(pcm.astype(np.float64) / 32768.0, src_sr, sr)
            norm_db = 0.0
            if bus == "dialogue":
                arr, norm_db = _normalize_quiet_dialogue(arr, sr)
            loaded[bus].append({
                "ref": ref,
                "name": path.name,
                "src_sr": src_sr,
                "channels": int(pcm.shape[1]),
                "samples": arr,
                "frames": int(arr.shape[0]),
                "seconds": round(arr.shape[0] / sr, 6),
                "is_loop": _is_loop_clip(path, bus),
                "auto_norm_db": norm_db,
            })

    raw_placements = step.get("placements") or _auto_placements(loaded, sequential=bool(step.get("sequential", False)))
    # First pass: compute total mix length
    max_end_frames = 64
    for item in raw_placements:
        clip = loaded[item["bus"]][item.get("clip", 0)]
        start_f = int(round(float(item.get("start_s", 0.0)) * sr))
        dur_s = item.get("duration_s")
        clip_f = int(round(float(dur_s) * sr)) if dur_s is not None else clip["frames"]
        max_end_frames = max(max_end_frames, start_f + clip_f)

    total_frames = max(64, int(round(float(step["duration_s"]) * sr))) if step.get("duration_s") is not None else max_end_frames

    bus_buffers = {bus: np.zeros((total_frames, out_ch), dtype=np.float64) for bus in BUSES}
    timeline_report = []
    for idx, item in enumerate(raw_placements):
        bus = item["bus"]
        clip_idx = item.get("clip", 0)
        clip = loaded[bus][clip_idx]
        start_s = float(item.get("start_s", 0.0))
        start_f = int(round(start_s * sr))
        if start_f >= total_frames:
            continue
        gain_db = float(item.get("gain_db", 0.0))
        pan = float(item.get("pan", 0.0))
        fade_in_ms = float(item.get("fade_in_ms", 5.0))
        fade_out_ms = float(item.get("fade_out_ms", 10.0))
        loop = bool(item.get("loop", False))
        dur_s = item.get("duration_s")

        avail_f = total_frames - start_f
        if dur_s is not None:
            want_f = min(avail_f, max(1, int(round(float(dur_s) * sr))))
        elif loop:
            want_f = avail_f
        else:
            want_f = min(avail_f, clip["frames"])

        src = clip["samples"]
        if loop and want_f > src.shape[0]:
            seg = _tile_loop(src, want_f, sr)
        else:
            seg = src[:want_f].copy()
            want_f = seg.shape[0]

        seg = _to_channels(seg, out_ch, pan)
        seg = _apply_fades(seg, sr, fade_in_ms, fade_out_ms)
        seg *= _lin(gain_db)
        bus_buffers[bus][start_f : start_f + want_f] += seg

        timeline_report.append({
            "index": idx,
            "label": item.get("label") or f"{bus}_{clip_idx + 1:02d}",
            "bus": bus,
            "clip": clip_idx,
            "source": clip["ref"],
            "start_s": round(start_f / sr, 6),
            "end_s": round((start_f + want_f) / sr, 6),
            "duration_s": round(want_f / sr, 6),
            "gain_db": round(gain_db, 2),
            "pan": round(pan, 3),
            "loop": loop,
        })

    # Apply per-bus gains and record pre-duck stats
    bus_gains = {"dialogue": 0.0, "effects": 0.0, "music": 0.0, **step["bus_gains_db"]}
    bus_reports = {}
    for bus in BUSES:
        bus_buffers[bus] *= _lin(float(bus_gains[bus]))
        bus_reports[bus] = {
            "gain_db": round(float(bus_gains[bus]), 2),
            "clips": len(loaded[bus]),
            "pre_duck": _bus_stats(bus_buffers[bus], sr),
        }

    # Sidechain ducking
    duck_cfg = {**DUCK_DEFAULTS, **step["ducking"]}
    duck_curve_db, duck_report = _compute_ducking_curve(bus_buffers[duck_cfg["source"]], sr, duck_cfg)
    if duck_report["enabled"] and duck_report["max_reduction_db"] > 0.0:
        gain_curve = np.power(10.0, -duck_curve_db / 20.0)[:, None]
        for tgt in duck_cfg["targets"]:
            bus_buffers[tgt] *= gain_curve

    for bus in BUSES:
        bus_reports[bus]["post_duck"] = _bus_stats(bus_buffers[bus], sr)

    # Sum buses and apply master gain
    master = (bus_buffers["dialogue"] + bus_buffers["effects"] + bus_buffers["music"]) * _lin(float(step["master_gain_db"]))
    pre_peak = float(np.max(np.abs(master)))
    pre_overs = int(np.sum(np.abs(master) >= 1.0))

    limiter_red_db = 0.0
    if step["limiter"]:
        master, limiter_red_db = _apply_limiter(master, sr, float(step["ceiling_dbfs"]))

    true_peak_db = _approx_true_peak_dbfs(master)
    pcm = np.clip(np.rint(master * 32767.0), -32768, 32767).astype("<i2")

    out_wav = Path(dest) / "mix.wav"
    with wave.open(str(out_wav), "wb") as wav:
        wav.setnchannels(out_ch)
        wav.setsampwidth(2)
        wav.setframerate(sr)
        wav.writeframes(pcm.tobytes())

    wc = wavcheck.analyze_pcm(pcm, sr)
    peak_dbfs = wc["peak_dbfs"] if wc["peak_dbfs"] is not None else -120.0
    headroom_db = round(-peak_dbfs, 2) if wc["peak_dbfs"] is not None else None

    report = {
        "schema": SCHEMA,
        "sample_rate": sr,
        "channels": out_ch,
        "frames": total_frames,
        "seconds": round(total_frames / sr, 6),
        "master_gain_db": round(float(step["master_gain_db"]), 2),
        "limiter": {
            "enabled": bool(step["limiter"]),
            "ceiling_dbfs": round(float(step["ceiling_dbfs"]), 2),
            "max_reduction_db": limiter_red_db,
        },
        "ducking": duck_report,
        "buses": bus_reports,
        "timeline": timeline_report,
        "master": {
            "pre_limiter_peak_dbfs": _dbfs(pre_peak),
            "pre_limiter_overs": pre_overs,
            "peak_dbfs": wc["peak_dbfs"],
            "true_peak_est_dbfs": true_peak_db,
            "headroom_db": headroom_db,
            "rms_dbfs": wc["rms_dbfs"],
            "clipped_samples": wc["clipped_samples"],
            "silent": wc["silent"],
            "mono_downmix": wc["mono_downmix"],
            "wavcheck_ok": wc["ok"],
            "warnings": wc["warnings"],
        },
    }
    (Path(dest) / "mix.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return out_wav


def measure(step: dict, path: Path) -> dict:
    del step
    report = json.loads((Path(path).parent / "mix.json").read_text(encoding="utf-8"))
    master = report.get("master", {})
    duck = report.get("ducking", {})
    valid = (
        report.get("schema") == SCHEMA
        and bool(report.get("timeline"))
        and master.get("silent") is False
    )
    return {
        "mix_valid": valid,
        "peak_dbfs": master.get("peak_dbfs"),
        "ducking_applied_db": duck.get("max_reduction_db", 0.0),
    }
