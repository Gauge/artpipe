"""Sample editor: onset splitting, noise trimming, attack/tail preservation, and ambience beds."""
from __future__ import annotations

import json
import math
from pathlib import Path
import wave

import numpy as np

import wavcheck

SCHEMA = "artpipe.sampleedit.v1"


def _db(linear: float) -> float:
    return 20.0 * math.log10(max(linear, 1e-10))


def _lin(db: float) -> float:
    return 10.0 ** (db / 20.0)


def _write_wav16(path: Path, pcm: np.ndarray, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as out:
        out.setnchannels(int(pcm.shape[1]))
        out.setsampwidth(2)
        out.setframerate(int(sample_rate))
        out.writeframes(pcm.astype("<i2", copy=False).tobytes())


def _envelope_rms(samples: np.ndarray, sr: int, win_ms: float = 10.0, hop_ms: float = 5.0) -> tuple[np.ndarray, int, int]:
    win = max(8, int(round(sr * win_ms / 1000.0)))
    hop = max(4, int(round(sr * hop_ms / 1000.0)))
    n = len(samples)
    power = samples * samples
    if power.ndim == 2:
        # Average channel energy so phase cancellation in a mono mix cannot hide a hit.
        power = power.mean(axis=1)
    if n <= win:
        rms = float(np.sqrt(np.mean(power))) if n > 0 else 0.0
        return np.array([rms], dtype=np.float64), win, hop
    csum = np.concatenate(([0.0], np.cumsum(power)))
    starts = np.arange(0, n - win + 1, hop)
    means = (csum[starts + win] - csum[starts]) / win
    return np.sqrt(np.maximum(means, 0.0)), win, hop


def _estimate_thresholds(rms: np.ndarray, noise_floor_db: float | None, margin_db: float) -> tuple[float, float, float]:
    rms_db = 20.0 * np.log10(np.maximum(rms, 1e-8))
    if noise_floor_db is not None:
        floor_db = float(noise_floor_db)
        active_db = floor_db
    else:
        floor_db = float(np.clip(np.percentile(rms_db, 15.0), -80.0, -24.0))
        active_db = min(-6.0, floor_db + float(margin_db))
    peak_db = float(np.max(rms_db)) if len(rms_db) else -80.0
    if active_db > peak_db - 3.0 and peak_db > -75.0 and noise_floor_db is None:
        active_db = max(floor_db + 3.0, peak_db - 12.0)
    release_db = max(-85.0, active_db - 6.0)
    return floor_db, active_db, release_db


def _snap_zero_crossing(mono: np.ndarray, index: int, search: int, direction: int) -> int:
    n = len(mono)
    index = max(0, min(n - 1, index))
    if search <= 1 or n < 4:
        return index
    lo = max(0, index - search) if direction <= 0 else index
    hi = min(n - 1, index + search) if direction >= 0 else index
    if hi <= lo:
        return index
    seg = mono[lo : hi + 1]
    cross = np.where((seg[:-1] <= 0.0) != (seg[1:] <= 0.0))[0]
    if len(cross):
        candidates = lo + cross
        best = candidates[int(np.argmin(np.abs(candidates - index)))]
        return int(best)
    return int(lo + int(np.argmin(np.abs(seg))))


def _detect_segments(
    mono: np.ndarray,
    sr: int,
    rms: np.ndarray,
    hop: int,
    active_db: float,
    release_db: float,
    onset_flux_ratio: float,
    min_gap_ms: float,
    min_clip_ms: float,
) -> list[tuple[int, int, int]]:
    """Return list of (onset_sample, core_start_sample, core_end_sample)."""
    n = len(mono)
    rms_db = 20.0 * np.log10(np.maximum(rms, 1e-8))
    gap_frames = max(1, int(round((min_gap_ms / 1000.0) * sr / hop)))
    min_clip_samples = max(16, int(round((min_clip_ms / 1000.0) * sr)))

    # Hysteresis activity regions
    regions: list[tuple[int, int]] = []
    in_region = False
    start_f = 0
    quiet_run = 0
    for i, db in enumerate(rms_db):
        if not in_region:
            if db >= active_db:
                in_region = True
                start_f = i
                quiet_run = 0
        else:
            if db < release_db:
                quiet_run += 1
                if quiet_run >= gap_frames:
                    end_f = max(start_f + 1, i - quiet_run + 1)
                    regions.append((start_f, end_f))
                    in_region = False
                    quiet_run = 0
            else:
                quiet_run = 0
    if in_region:
        end_f = max(start_f + 1, len(rms_db) - quiet_run)
        regions.append((start_f, end_f))

    if not regions:
        above = np.where(rms_db >= release_db)[0]
        if len(above):
            regions = [(int(above[0]), int(above[-1]) + 1)]
        else:
            return [(0, 0, n)]

    # Split internal sharp onsets inside long regions (e.g. rapid hits with overlapping tails)
    min_sep_frames = max(2, int(round((max(min_clip_ms, min_gap_ms * 0.75) / 1000.0) * sr / hop)))
    energy = rms * rms
    floor_e = _lin(release_db) ** 2
    segments: list[tuple[int, int, int]] = []

    for r_start, r_end in regions:
        splits = [r_start]
        last_split = r_start
        for i in range(r_start + min_sep_frames, r_end):
            prev_win = energy[max(r_start, i - 6) : i]
            baseline = max(float(np.median(prev_win)), floor_e)
            ratio = float(energy[i]) / baseline
            if (
                rms_db[i] >= active_db
                and ratio >= onset_flux_ratio
                and (i - last_split) >= min_sep_frames
                and energy[i] > energy[i - 1]
            ):
                splits.append(i)
                last_split = i
        for idx, s_f in enumerate(splits):
            e_f = splits[idx + 1] if idx + 1 < len(splits) else r_end
            onset_s = min(n - 1, s_f * hop)
            end_s = min(n, max(onset_s + 1, e_f * hop + hop))
            if end_s - onset_s >= min_clip_samples:
                segments.append((onset_s, onset_s, end_s))

    if not segments:
        s0, e0 = regions[0][0] * hop, min(n, regions[-1][1] * hop + hop)
        if e0 - s0 >= 16:
            segments.append((s0, s0, e0))
        else:
            segments.append((0, 0, n))
    return segments


def _shape_and_quantize(
    samples: np.ndarray,
    sr: int,
    fade_in_ms: float,
    fade_out_ms: float,
    normalize: bool,
    peak_dbfs: float,
) -> np.ndarray:
    buf = samples.astype(np.float64, copy=True)
    buf -= np.mean(buf, axis=0, keepdims=True)
    n = buf.shape[0]
    fi = min(int(round(sr * fade_in_ms / 1000.0)), max(0, n // 6))
    fo = min(int(round(sr * fade_out_ms / 1000.0)), max(0, n // 4))
    if fi > 1:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fi)))[:, None]
        buf[:fi] *= ramp
    if fo > 1:
        ramp = 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, fo)))[:, None]
        buf[n - fo :] *= ramp
    peak = float(np.max(np.abs(buf)))
    if not math.isfinite(peak) or peak < 1e-6:
        raise ValueError("exported clip is silent or non-finite")
    if normalize:
        target = _lin(peak_dbfs)
        buf *= target / peak
    elif peak > 32766.0 / 32768.0:
        buf *= (32766.0 / 32768.0) / peak
    return np.clip(np.rint(buf * 32767.0), -32766, 32766).astype("<i2")


def _stitch_steady_spans(
    trimmed: np.ndarray,
    spans: list[tuple[int, int]],
    need: int,
    sr: int,
) -> np.ndarray:
    """Assemble `need` frames from hit-free steady spans using equal-power crossfades."""
    chunks = [trimmed[a:b] for a, b in spans if b - a >= 16]
    if not chunks:
        chunks = [trimmed]
    max_len = max(len(c) for c in chunks)
    min_keep = max(16, min(int(round(sr * 0.08)), max_len))
    chunks = [c for c in chunks if len(c) >= min_keep] or [max(chunks, key=len)]
    rms_vals = np.array([float(np.sqrt(np.mean(c * c))) for c in chunks])
    med_rms = float(np.median(rms_vals))
    if med_rms > 0.0:
        steady = [c for c, r in zip(chunks, rms_vals) if r <= med_rms * 2.0]
        if steady:
            chunks = steady
    # Start with the longest steady span, then cycle with varied interior offsets.
    chunks.sort(key=len, reverse=True)
    work = np.empty((need, trimmed.shape[1]), dtype=np.float64)
    first = chunks[0]
    take = min(need, len(first))
    work[:take] = first[:take]
    written = take
    step = 0
    slack_max = max(2, int(round(sr * 0.002)))
    while written < need:
        step += 1
        src = chunks[step % len(chunks)]
        if len(src) > max(64, int(round(sr * 0.35))):
            shift = int((step * 0.27 * len(src))) % max(1, len(src) // 3)
            cand = src[shift:]
            if len(cand) >= max(32, len(src) // 2):
                src = cand
        j_xf = min(max(8, int(round(sr * 0.06))), written // 3, len(src) // 3)
        if j_xf < 4 or len(src) <= j_xf + 4:
            rem = min(need - written, len(src))
            work[written : written + rem] = src[:rem]
            written += rem
            continue
        # Align join start within a 2 ms window to minimize boundary discontinuity.
        slack = min(slack_max, max(0, len(src) - j_xf - 4))
        offset = 0
        if slack > 0:
            anchor = work[written - j_xf]
            diffs = np.max(np.abs(src[: slack + 1] - anchor), axis=1)
            offset = int(np.argmin(diffs))
        piece = src[offset:]
        j_xf = min(j_xf, len(piece) // 2, written // 2)
        if j_xf >= 2:
            phase = np.linspace(0.0, math.pi / 2.0, j_xf)[:, None]
            work[written - j_xf : written] = (
                work[written - j_xf : written] * np.cos(phase) + piece[:j_xf] * np.sin(phase)
            )
            tail = piece[j_xf:]
        else:
            tail = piece
        if len(tail) == 0:
            tail = src
        rem = min(need - written, len(tail))
        work[written : written + rem] = tail[:rem]
        written += rem
    return work


def _build_ambience_bed(
    samples: np.ndarray,
    mono: np.ndarray,
    sr: int,
    rms: np.ndarray,
    hop: int,
    release_db: float,
    attack_pad_ms: float,
    tail_pad_ms: float,
    bed_seconds: float | None,
    crossfade_ms: float,
    normalize: bool,
    peak_dbfs: float,
) -> tuple[np.ndarray, dict]:
    n = samples.shape[0]
    rms_db = 20.0 * np.log10(np.maximum(rms, 1e-12))
    non_zero = rms_db[rms_db > -88.0]
    floor_db = float(np.percentile(non_zero, 15.0)) if len(non_zero) else -80.0
    silence_db = min(release_db, floor_db - 12.0, -75.0)
    audible = np.where(rms_db >= silence_db)[0]
    attack_pad = int(round(sr * attack_pad_ms / 1000.0))
    tail_pad = int(round(sr * tail_pad_ms / 1000.0))
    if len(audible):
        trim_start = max(0, int(audible[0]) * hop - attack_pad)
        trim_end = min(n, int(audible[-1] + 1) * hop + tail_pad)
    else:
        trim_start, trim_end = 0, n
    trimmed = samples[trim_start:trim_end]
    if trimmed.shape[0] < 64:
        trimmed = samples
        trim_start, trim_end = 0, n
    t_len = trimmed.shape[0]

    req_xfade = max(0, int(round(sr * crossfade_ms / 1000.0)))
    if bed_seconds is not None:
        target_n = max(64, int(round(sr * float(bed_seconds))))
    else:
        target_n = max(64, t_len)

    xfade = min(req_xfade, target_n // 4)
    need = target_n + xfade

    # Exclude foreground single hits whenever a quieter non-silent background bed exists.
    hit_cut_db = min(release_db, floor_db + 5.0) if len(non_zero) else release_db
    quiet_frames = (rms_db >= silence_db) & (rms_db < hit_cut_db)
    loud_frames = np.where(rms_db >= hit_cut_db)[0]
    clean_spans: list[tuple[int, int]] = [(0, t_len)]
    if len(loud_frames) and int(np.sum(quiet_frames)) * hop >= max(32, min(int(round(sr * 0.08)), t_len // 5)):
        hit_mask = np.zeros(t_len, dtype=bool)
        pre_pad = max(attack_pad, int(round(sr * 0.025)))
        post_pad = max(tail_pad, int(round(sr * 0.060)))
        for idx in loud_frames:
            h0 = max(0, int(idx) * hop - trim_start - pre_pad)
            h1 = min(t_len, int(idx + 1) * hop - trim_start + post_pad)
            if h1 > h0:
                hit_mask[h0:h1] = True
        # Also catch brief sub-hop transient spikes directly on trimmed samples.
        t_abs = np.max(np.abs(trimmed), axis=1)
        quiet_sample_mask = ~hit_mask
        if np.any(quiet_sample_mask):
            quiet_peak = float(np.percentile(t_abs[quiet_sample_mask], 98.0))
            if quiet_peak > 1e-6:
                spikes = np.where(t_abs > quiet_peak * 2.5)[0]
                if len(spikes) and len(spikes) < t_len // 2:
                    spike_pad = max(16, int(round(sr * 0.020)))
                    for s_idx in spikes[:: max(1, spike_pad // 4)]:
                        hit_mask[max(0, int(s_idx) - spike_pad) : min(t_len, int(s_idx) + spike_pad)] = True
        # Extract contiguous non-hit intervals, dropping tiny slivers trapped between back-to-back hits.
        edges = np.diff((~hit_mask).astype(np.int8), prepend=0, append=0)
        starts = np.where(edges == 1)[0]
        ends = np.where(edges == -1)[0]
        min_span = max(16, min(int(round(sr * 0.05)), t_len // 6))
        candidates = [(int(a), int(b)) for a, b in zip(starts, ends) if int(b - a) >= min_span]
        if candidates:
            clean_spans = candidates

    # Select steadiest contiguous hit-free slice if at least one clean span covers `need`, else stitch clean spans.
    src_start = clean_spans[0][0]
    long_spans = [(a, b) for a, b in clean_spans if (b - a) >= need]
    if long_spans:
        best_span = long_spans[0]
        best_local = 0
        best_var = math.inf
        for a, b in long_spans:
            seg_arr = trimmed[a:b]
            if (b - a) > need + hop and len(audible):
                t_rms, _, t_hop = _envelope_rms(seg_arr, sr, win_ms=50.0, hop_ms=25.0)
                win_f = max(2, int(round(need / t_hop)))
                if len(t_rms) > win_f:
                    for i in range(0, len(t_rms) - win_f + 1):
                        win_seg = t_rms[i : i + win_f]
                        if float(np.mean(win_seg)) <= 1e-7:
                            continue
                        v = float(np.var(win_seg))
                        if v < best_var:
                            best_var = v
                            best_span = (a, b)
                            best_local = min((b - a) - need, i * t_hop)
                    continue
            seg_var = float(np.var(np.mean(seg_arr[:need], axis=1)))
            if seg_var < best_var:
                best_var = seg_var
                best_span = (a, b)
                best_local = 0
        a, b = best_span
        src_start = a + best_local
        slack = min(max(0, b - need - src_start), max(4, int(round(sr * 0.002))))
        if slack > 0:
            idx_range = src_start + np.arange(slack + 1)
            jumps = np.max(np.abs(trimmed[idx_range + target_n] - trimmed[idx_range + target_n - 1]), axis=1)
            src_start += int(np.argmin(jumps))
        work = trimmed[src_start : src_start + need].astype(np.float64, copy=True)
    else:
        src_start = max(clean_spans, key=lambda pair: pair[1] - pair[0])[0]
        slack = max(4, int(round(sr * 0.003)))
        stitched = _stitch_steady_spans(trimmed, clean_spans, need + slack, sr)
        idx_range = np.arange(slack + 1)
        jumps = np.max(np.abs(stitched[idx_range + target_n] - stitched[idx_range + target_n - 1]), axis=1)
        best_s = int(np.argmin(jumps))
        work = stitched[best_s : best_s + need].copy()
        xfade = min(xfade, max(0, work.shape[0] - target_n))

    work -= np.mean(work, axis=0, keepdims=True)
    if xfade > 1 and work.shape[0] >= target_n + xfade:
        phase = np.linspace(0.0, math.pi / 2.0, xfade)[:, None]
        head = work[:xfade]
        tail = work[target_n : target_n + xfade]
        work[:xfade] = tail * np.cos(phase) + head * np.sin(phase)
    bed = work[:target_n]

    peak = float(np.max(np.abs(bed)))
    if not math.isfinite(peak) or peak < 1e-6:
        raise ValueError("exported ambience bed is silent or non-finite")
    if normalize:
        bed *= _lin(peak_dbfs) / peak
    elif peak > 32766.0 / 32768.0:
        bed *= (32766.0 / 32768.0) / peak
    pcm = np.clip(np.rint(bed * 32767.0), -32766, 32766).astype("<i2")
    meta = {
        "trim_start_s": round((trim_start + src_start) / sr, 6),
        "trim_end_s": round(min(n, trim_start + src_start + target_n) / sr, 6),
        "crossfade_samples": int(xfade),
    }
    return pcm, meta


def run(step: dict, dest: Path, resolve, render) -> Path:
    del render
    if "layers" in step:
        import transients
        paths = [resolve(ref) for ref in [step["input"], *step["components"]]]
        folder = dest / "exports"
        folder.mkdir()
        mix = transients.render(paths, step["layers"], folder, ceiling=step["peak_dbfs"] if step["normalize"] else None)
        for item in [mix, *mix["tracks"]]:
            item["file"] = "exports/" + item["file"]
        counts = dict(oneshots=1, ambience=0, total=1, total_clipped_samples=0)
        report = dict(schema=SCHEMA, mode="oneshot", counts=counts, oneshots=[mix], ambience=None)
        path = dest / "sampleedit.json"
        path.write_text(json.dumps(report, indent=2) + "\n")
        return path
    src_path = Path(resolve(step["input"]))
    pcm_in, sr = wavcheck.read_wav16(src_path)
    src_report = wavcheck.analyze_pcm(pcm_in, sr)
    if src_report["silent"]:
        raise ValueError("input audio is silent; cannot split or trim")

    samples = pcm_in.astype(np.float64) / 32768.0
    mono = np.mean(samples, axis=1)
    n_frames = samples.shape[0]
    rms, _, hop = _envelope_rms(samples, sr)
    floor_db, active_db, release_db = _estimate_thresholds(
        rms, step.get("noise_floor_db"), step["threshold_margin_db"]
    )

    mode = step["mode"]
    attack_pad = int(round(sr * step["attack_pad_ms"] / 1000.0))
    tail_pad = int(round(sr * step["tail_pad_ms"] / 1000.0))
    zc_search = max(2, int(round(sr * 0.002)))

    oneshots: list[dict] = []
    if mode in ("oneshot", "both"):
        raw_segments = _detect_segments(
            mono,
            sr,
            rms,
            hop,
            active_db,
            release_db,
            step["onset_flux_ratio"],
            step["min_gap_ms"],
            step["min_clip_ms"],
        )[: step["max_clips"]]

        names = step.get("names") or []
        prefix = step["prefix"]
        used_names: set[str] = set()

        for idx, (onset_s, core_start, core_end) in enumerate(raw_segments):
            prev_limit = raw_segments[idx - 1][2] if idx > 0 else 0
            next_limit = raw_segments[idx + 1][0] if idx + 1 < len(raw_segments) else n_frames

            # Preserve attack transient before onset without invading previous core
            start = max(prev_limit, onset_s - attack_pad)
            start = _snap_zero_crossing(mono, start, zc_search, direction=-1)
            start = max(0, min(onset_s, start))

            # Preserve natural decay tail after core_end without invading next onset
            end = min(next_limit, core_end + tail_pad)
            end = _snap_zero_crossing(mono, end, zc_search, direction=1)
            end = max(core_end, min(n_frames, end))
            if end - start < 16:
                continue

            if idx < len(names):
                stem = names[idx]
            else:
                stem = f"{prefix}_{idx + 1:02d}"
            while stem in used_names:
                stem = f"{stem}_{idx + 1:02d}"
            used_names.add(stem)

            clip_pcm = _shape_and_quantize(
                samples[start:end],
                sr,
                step["fade_in_ms"],
                step["fade_out_ms"],
                step["normalize"],
                step["peak_dbfs"],
            )
            rep = wavcheck.analyze_pcm(clip_pcm, sr)
            rel_file = f"exports/oneshots/{stem}.wav"
            _write_wav16(Path(dest) / rel_file, clip_pcm, sr)
            oneshots.append({
                "id": stem,
                "file": rel_file,
                "start_s": round(start / sr, 6),
                "onset_s": round(onset_s / sr, 6),
                "end_s": round(end / sr, 6),
                "attack_preserved_ms": round((onset_s - start) * 1000.0 / sr, 2),
                "tail_preserved_ms": round((end - core_end) * 1000.0 / sr, 2),
                "frames": rep["frames"],
                "seconds": rep["seconds"],
                "peak_dbfs": rep["peak_dbfs"],
                "rms_dbfs": rep["rms_dbfs"],
                "clipped_samples": rep["clipped_samples"],
                "wavcheck_ok": rep["ok"],
            })
        if not oneshots:
            raise ValueError("no valid one-shot clips could be exported")

    ambience = None
    if mode in ("ambience", "both"):
        bed_pcm, bed_meta = _build_ambience_bed(
            samples,
            mono,
            sr,
            rms,
            hop,
            release_db,
            step["attack_pad_ms"],
            step["tail_pad_ms"],
            step.get("bed_seconds"),
            step["bed_crossfade_ms"],
            step["normalize"],
            step["peak_dbfs"],
        )
        rep = wavcheck.analyze_pcm(bed_pcm, sr, loop=True)
        bed_id = step["bed_name"]
        rel_file = f"exports/beds/{bed_id}.wav"
        _write_wav16(Path(dest) / rel_file, bed_pcm, sr)
        ambience = {
            "id": bed_id,
            "file": rel_file,
            "loop": True,
            **bed_meta,
            "frames": rep["frames"],
            "seconds": rep["seconds"],
            "peak_dbfs": rep["peak_dbfs"],
            "rms_dbfs": rep["rms_dbfs"],
            "clipped_samples": rep["clipped_samples"],
            "loop_boundary_jump": rep["loop"]["boundary_jump"],
            "loop_click_risk": rep["loop"]["click_risk"],
            "wavcheck_ok": rep["ok"],
        }

    total_clips = len(oneshots) + (1 if ambience else 0)
    total_clipped = sum(item["clipped_samples"] for item in oneshots) + (
        ambience["clipped_samples"] if ambience else 0
    )

    manifest = {
        "schema": SCHEMA,
        "mode": mode,
        "source": {
            "sample_rate": sr,
            "channels": int(pcm_in.shape[1]),
            "frames": n_frames,
            "seconds": round(n_frames / sr, 6),
            "peak_dbfs": src_report["peak_dbfs"],
            "rms_dbfs": src_report["rms_dbfs"],
        },
        "analysis": {
            "noise_floor_dbfs": round(floor_db, 2),
            "active_threshold_dbfs": round(active_db, 2),
            "release_threshold_dbfs": round(release_db, 2),
        },
        "counts": {
            "oneshots": len(oneshots),
            "ambience": 1 if ambience else 0,
            "total": total_clips,
            "total_clipped_samples": int(total_clipped),
        },
        "oneshots": oneshots,
        "ambience": ambience,
    }
    out_path = Path(dest) / "sampleedit.json"
    out_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return out_path


def measure(step: dict, path: Path) -> dict:
    del step
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    counts = data.get("counts", {})
    return {
        "exported_nonempty": counts.get("total", 0) > 0,
        "clip_count": counts.get("oneshots", 0),
        "total_clipped_samples": counts.get("total_clipped_samples", 0),
    }
