"""Voice span punch-in repair: transcriptalign span lookup + voice clone + bit-exact splice."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import wave

import numpy as np
from scipy.signal import resample_poly

from capabilities.cast.plan import CODES
from capabilities.transcriptalign import run as ta_run
import capacity
from paths import contained, package_path, runtime_home
from startup_env import REPORTING_OFF
from step_measure import environment


def read_pcm_raw(path: Path) -> tuple[bytes, np.ndarray, int, int, int]:
    """Read uncompressed 16/24/32-bit mono or stereo WAV, returning raw bytes and float32 [-1, 1]."""
    with wave.open(str(path), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        rate = wf.getframerate()
        nframes = wf.getnframes()
        comptype = wf.getcomptype()
        if comptype != "NONE":
            raise ValueError(f"Unsupported compressed WAV format {comptype!r}")
        if channels not in (1, 2):
            raise ValueError(f"voicefill requires mono or stereo WAV, got {channels} channels")
        if sampwidth not in (2, 3, 4):
            raise ValueError(f"voicefill requires 16-, 24- or 32-bit PCM WAV, got {8 * sampwidth}-bit")
        raw = wf.readframes(nframes)

    frame_bytes = channels * sampwidth
    actual_frames = len(raw) // frame_bytes
    raw = raw[: actual_frames * frame_bytes]
    if actual_frames < 16:
        raise ValueError("Recording is too short for voicefill (<16 frames)")

    if sampwidth == 2:
        ints = np.frombuffer(raw, dtype="<i2").reshape(actual_frames, channels)
        f32 = ints.astype(np.float32) / 32768.0
    elif sampwidth == 4:
        ints = np.frombuffer(raw, dtype="<i4").reshape(actual_frames, channels)
        f32 = (ints.astype(np.float64) / 2147483648.0).astype(np.float32)
    else:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(actual_frames * channels, 3)
        u32 = (
            b[:, 0].astype(np.int32)
            | (b[:, 1].astype(np.int32) << 8)
            | (b[:, 2].astype(np.int32) << 16)
        )
        signed = np.where(u32 & 0x800000, u32 - 0x1000000, u32)
        f32 = (signed.reshape(actual_frames, channels).astype(np.float32)) / 8388608.0
    return raw, f32, int(rate), int(channels), int(sampwidth)


def encode_pcm_bytes(samples_f32: np.ndarray, sampwidth: int) -> bytes:
    """Quantize float32 [-1, 1] array (frames, channels) to little-endian PCM bytes."""
    if sampwidth == 2:
        pcm = np.clip(np.rint(samples_f32 * 32768.0), -32768, 32767).astype("<i2")
        return pcm.tobytes()
    if sampwidth == 4:
        pcm = np.clip(np.rint(samples_f32.astype(np.float64) * 2147483648.0), -2147483648, 2147483647).astype("<i4")
        return pcm.tobytes()
    pcm24 = np.clip(np.rint(samples_f32.astype(np.float64) * 8388608.0), -8388608, 8388607).astype(np.int32)
    u24 = np.where(pcm24 < 0, pcm24 + 0x1000000, pcm24).astype(np.uint32).ravel()
    out = np.empty((len(u24), 3), dtype=np.uint8)
    out[:, 0] = (u24 & 0xFF).astype(np.uint8)
    out[:, 1] = ((u24 >> 8) & 0xFF).astype(np.uint8)
    out[:, 2] = ((u24 >> 16) & 0xFF).astype(np.uint8)
    return out.tobytes()


def write_wav16_temp(path: Path, samples_f32: np.ndarray, rate: int) -> Path:
    pcm16 = np.clip(np.rint(samples_f32 * 32767.0), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(pcm16.shape[1])
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(pcm16.tobytes())
    return path


def align_recording(
    wav16_path: Path,
    dest: Path,
    *,
    language: str,
    transcript: str | None = None,
    alignment_path: Path | None = None,
) -> dict:
    """Obtain word/char alignment report via `transcriptalign`."""
    if alignment_path is not None:
        doc = json.loads(alignment_path.read_text(encoding="utf-8-sig"))
        if not isinstance(doc, dict) or not isinstance(doc.get("tokens"), list):
            raise ValueError("alignment input must be a transcriptalign alignment.json object with tokens")
        return doc

    lang_code = CODES[language]
    with wave.open(str(wav16_path), "rb") as wf:
        duration = round(wf.getnframes() / float(wf.getframerate()), 4)

    if transcript:
        align_dir = dest / "_align"
        align_dir.mkdir(parents=True, exist_ok=True)
        out_json = ta_run.run(
            {
                "input": str(wav16_path),
                "text": transcript.strip(),
                "language": lang_code,
                "unit": "auto",
                "engine": "whisper",
                "device": "cpu",
            },
            align_dir,
            Path,
            None,
        )
        return json.loads(Path(out_json).read_text(encoding="utf-8"))

    # Auto-transcribe with transcriptalign's Whisper word-timestamp backend and self-align tokens
    raw_words, hyp_text, det_lang, det_prob, dev_used = ta_run._whisper_transcribe(wav16_path, lang_code, "cpu")
    ref_text = hyp_text.strip()
    if not ref_text:
        raise ValueError("No intelligible speech detected in recording for transcriptalign")
    unit = ta_run.choose_unit(ref_text, "auto")
    ref_tokens = ta_run.tokenize(ref_text, unit)
    hyp_tokens = ta_run.expand_timed_tokens(raw_words, unit, duration)
    aligned, mismatches = ta_run.align_sequences(ref_tokens, hyp_tokens, duration)
    clean_tokens = [{k: v for k, v in t.items() if k not in ("sentence_end", "space_after")} for t in aligned]
    doc = {
        "schema": "artpipe.transcriptalign.v1",
        "engine": "whisper",
        "model": "faster-whisper-large-v3-turbo",
        "device": dev_used,
        "unit": unit,
        "language_requested": lang_code,
        "language_detected": det_lang,
        "language_probability": det_prob,
        "audio_seconds": duration,
        "reference_text": ref_text,
        "transcribed_text": hyp_text,
        "tokens": clean_tokens,
        "mismatches": mismatches,
    }
    (dest / "alignment.json").write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return doc


def _envelope_db(samples_f32: np.ndarray, rate: int) -> np.ndarray:
    """Compute a 10 ms smoothed RMS envelope in dBFS for inter-word valley snapping."""
    mono = np.mean(samples_f32.astype(np.float64), axis=1) if samples_f32.ndim == 2 else samples_f32.astype(np.float64)
    win = max(8, int(round(rate * 0.010)))
    kernel = np.ones(win, dtype=np.float64) / float(win)
    env = np.sqrt(np.convolve(mono * mono, kernel, mode="same") + 1e-12)
    return 20.0 * np.log10(env)


def _valley_in_window(
    env_db: np.ndarray,
    rate: int,
    lo_s: float,
    hi_s: float,
    prefer_s: float,
    *,
    dist_penalty: float = 15.0,
) -> float:
    """Pick the quietest local acoustic dip in [lo_s, hi_s] with a distance prior."""
    n = len(env_db)
    i_lo = max(0, min(n - 1, int(round(lo_s * rate))))
    i_hi = max(i_lo, min(n - 1, int(round(hi_s * rate))))
    if i_hi <= i_lo:
        return i_lo / float(rate)
    idx = np.arange(i_lo, i_hi + 1, dtype=np.float64)
    score = env_db[i_lo : i_hi + 1] + dist_penalty * np.abs(idx / float(rate) - prefer_s)
    best = i_lo + int(np.argmin(score))
    return best / float(rate)


def _voiced_bounds(env_db: np.ndarray, rate: int, t0: float, t1: float) -> tuple[float, float]:
    """Return active speech bounds inside `[t0, t1]`, ignoring leading/trailing silence lumped into a token."""
    n = len(env_db)
    i0 = max(0, min(n - 1, int(round(t0 * rate))))
    i1 = max(i0, min(n - 1, int(round(t1 * rate))))
    if i1 <= i0:
        return t0, t1
    seg = env_db[i0 : i1 + 1]
    peak = float(np.max(seg))
    active = np.flatnonzero(seg >= max(peak - 22.0, -52.0))
    if len(active) >= 2:
        return (i0 + int(active[0])) / float(rate), (i0 + int(active[-1])) / float(rate)
    return t0, t1


def _snap_boundary(
    env_db: np.ndarray,
    rate: int,
    lo_s: float,
    hi_s: float,
    prefer_s: float,
    *,
    local_radius_s: float = 0.025,
    left_radius_s: float | None = None,
    right_radius_s: float | None = None,
    dist_penalty_db_per_s: float = 15.0,
    closure_drop_db: float = 12.0,
    stop_on_onset_after_s: float | None = None,
) -> float:
    """Snap near `prefer_s`, moving further only into a true acoustic closure before any next-word onset."""
    n = len(env_db)
    hi_eff = max(lo_s, hi_s)
    if stop_on_onset_after_s is not None and hi_eff > stop_on_onset_after_s:
        i_start = max(0, min(n - 1, int(round(stop_on_onset_after_s * rate))))
        i_end = max(i_start, min(n - 1, int(round(hi_eff * rate))))
        # Smooth pitch-period ripple (25 ms) so any >= 1.8 dB rise marks the next syllable/word onset.
        sm_w = max(4, int(round(rate * 0.025)))
        seg_sm = np.convolve(env_db[max(0, i_start - sm_w) : min(n, i_end + sm_w + 1)],
                             np.ones(sm_w, dtype=np.float64) / float(sm_w), mode="same")
        off = i_start - max(0, i_start - sm_w)
        min_db = float(seg_sm[off])
        for k in range(1, i_end - i_start + 1):
            val = float(seg_sm[off + k])
            if val < min_db:
                min_db = val
            elif (val >= min_db + 1.8 and val >= -28.0) or (min_db <= -42.0 and val >= min_db + 4.0):
                hi_eff = max(lo_s, (i_start + k - 1) / float(rate))
                break

    l_rad = local_radius_s if left_radius_s is None else left_radius_s
    r_rad = local_radius_s if right_radius_s is None else right_radius_s
    local_lo = max(lo_s, prefer_s - l_rad)
    local_hi = min(hi_eff, prefer_s + r_rad)
    if local_hi < local_lo:
        local_lo = local_hi = min(max(prefer_s, lo_s), hi_eff)
    local_t = _valley_in_window(env_db, rate, local_lo, local_hi, prefer_s, dist_penalty=dist_penalty_db_per_s)
    wide_t = _valley_in_window(env_db, rate, lo_s, hi_eff, prefer_s, dist_penalty=dist_penalty_db_per_s)

    i_loc = max(0, min(n - 1, int(round(local_t * rate))))
    i_wide = max(0, min(n - 1, int(round(wide_t * rate))))
    if float(env_db[i_wide]) <= min(float(env_db[i_loc]) - closure_drop_db, -34.0):
        return wide_t
    return local_t


def locate_target_span(
    alignment: dict,
    find_text: str,
    *,
    occurrence: int = 1,
    total_frames: int,
    rate: int,
    pad_ms: float = 15.0,
    samples_f32: np.ndarray | None = None,
) -> dict:
    """Locate the `occurrence`-th matching token span in `alignment['tokens']` and return frame bounds `[s0, s1)`."""
    tokens = alignment.get("tokens") or []
    if not tokens:
        raise ValueError("transcriptalign returned zero tokens for recording")
    unit = alignment.get("unit") or ta_run.choose_unit(find_text, "auto")
    target_toks = ta_run.tokenize(find_text, unit)
    target_norms = [t["norm"] for t in target_toks if t["norm"]]
    if not target_norms:
        raise ValueError(f"find phrase {find_text!r} contains no alignable words or characters")

    k = len(target_norms)
    target_canon = [ta_run.canonical_norm(x) for x in target_norms]
    matches: list[tuple[int, int]] = []
    for idx in range(0, len(tokens) - k + 1):
        window = tokens[idx : idx + k]
        ref_match = [
            ta_run.canonical_norm(str(t.get("norm") or ta_run.normalize_token(str(t.get("text", "")))))
            for t in window
        ]
        heard_match = [ta_run.canonical_norm(ta_run.normalize_token(str(t.get("heard") or ""))) for t in window]
        if ref_match == target_canon or heard_match == target_canon:
            matches.append((idx, idx + k))

    if not matches:
        heard_preview = " ".join(str(t.get("text") or t.get("heard") or "") for t in tokens)[:180]
        raise ValueError(f"Could not find {find_text!r} in aligned transcript ({heard_preview!r})")
    if occurrence > len(matches):
        raise ValueError(
            f"Requested occurrence {occurrence} of {find_text!r}, but only {len(matches)} match(es) exist"
        )

    i0, i1 = matches[occurrence - 1]
    duration = total_frames / float(rate)
    raw_start = max(0.0, min(duration, float(tokens[i0]["start"])))
    raw_end = max(raw_start, min(duration, float(tokens[i1 - 1]["end"])))

    prev_end = max(0.0, float(tokens[i0 - 1]["end"])) if i0 > 0 else 0.0
    next_start = min(duration, float(tokens[i1]["start"])) if i1 < len(tokens) else duration
    pad_s = max(0.0, float(pad_ms) / 1000.0)
    left_pad = min(pad_s, 0.5 * max(0.0, raw_start - prev_end))
    right_pad = min(pad_s, 0.5 * max(0.0, next_start - raw_end))

    span_start_s = max(prev_end, raw_start - left_pad)
    span_end_s = min(next_start, raw_end + right_pad)

    if samples_f32 is not None and len(samples_f32) == total_frames:
        env_db = _envelope_db(samples_f32, rate)
        first_end = max(raw_start, min(duration, float(tokens[i0]["end"])))
        fv0, fv1 = _voiced_bounds(env_db, rate, raw_start, first_end)
        first_voiced_dur = max(0.06, fv1 - fv0)
        if i0 > 0:
            prev_start = max(0.0, float(tokens[i0 - 1]["start"]))
            pv0, pv1 = _voiced_bounds(env_db, rate, prev_start, prev_end)
            prev_voiced_dur = max(0.04, pv1 - pv0)
            prev_guard = pv0 + 0.60 * prev_voiced_dur
            if raw_start - prev_end <= 0.06:
                lo_s = max(prev_guard, prev_end - 0.04)
                hi_s = min(fv0 + 0.30 * first_voiced_dur, raw_start + 0.08)
                # Without an inter-word silence gap, do not drift locally past raw_start into
                # the target word's opening consonant unless a true >=12 dB closure exists.
                span_start_s = _snap_boundary(
                    env_db,
                    rate,
                    lo_s,
                    max(lo_s, hi_s),
                    raw_start,
                    left_radius_s=0.036,
                    right_radius_s=0.004,
                    dist_penalty_db_per_s=4.0,
                )
                # If Whisper placed raw_start early inside the preceding word's loud vowel
                # (no closure near raw_start) and a true silent stop closure (<= -46 dB) follows
                # while leaving >=160 ms of the target word intact, snap to that first stop closure.
                i_cur = max(0, min(len(env_db) - 1, int(round(span_start_s * rate))))
                far_hi_s = min(first_end - 0.16, raw_start + 0.28)
                if float(env_db[i_cur]) > -26.0 and far_hi_s > hi_s + 0.01:
                    i_a = max(0, min(len(env_db) - 1, int(round(hi_s * rate))))
                    i_b = max(i_a, min(len(env_db) - 1, int(round(far_hi_s * rate))))
                    thresh_db = min(-46.0, float(env_db[i_cur]) - 28.0)
                    deep = np.flatnonzero(env_db[i_a : i_b + 1] <= thresh_db)
                    if len(deep):
                        c0 = i_a + int(deep[0])
                        c1 = min(i_b, c0 + int(round(0.05 * rate)))
                        span_start_s = (c0 + int(np.argmin(env_db[c0 : c1 + 1]))) / float(rate)
            else:
                lo_s = max(prev_guard, min(span_start_s, 0.5 * (prev_end + raw_start)))
                hi_s = min(fv0 + 0.25 * first_voiced_dur, raw_start + 0.06)
                span_start_s = _snap_boundary(env_db, rate, lo_s, max(lo_s, hi_s), span_start_s)
        elif raw_start > 0.03:
            lo_s = max(0.0, raw_start - max(pad_s, 0.08))
            hi_s = min(fv0 + 0.25 * first_voiced_dur, raw_start + 0.06)
            span_start_s = _snap_boundary(env_db, rate, lo_s, max(lo_s, hi_s), span_start_s)

        last_start = max(0.0, float(tokens[i1 - 1]["start"]))
        lv0, lv1 = _voiced_bounds(env_db, rate, last_start, raw_end)
        last_voiced_dur = max(0.06, lv1 - lv0)
        last_guard = lv0 + 0.55 * last_voiced_dur
        if i1 < len(tokens):
            next_end = max(next_start, min(duration, float(tokens[i1]["end"])))
            next_dur = max(0.06, next_end - next_start)
            if next_start - raw_end <= 0.06:
                lo_s = max(last_guard, raw_end - 0.04)
                hi_s = min(next_start + 0.36 * next_dur, next_start + 0.24)
                span_end_s = _snap_boundary(
                    env_db,
                    rate,
                    lo_s,
                    max(lo_s, hi_s),
                    raw_end,
                    stop_on_onset_after_s=raw_end,
                )
            else:
                lo_s = max(last_guard, raw_end - 0.03)
                hi_s = max(lo_s, min(next_start - 0.02, raw_end + 0.22))
                span_end_s = _snap_boundary(
                    env_db,
                    rate,
                    lo_s,
                    hi_s,
                    min(hi_s, raw_end + max(pad_s, 0.04)),
                    stop_on_onset_after_s=raw_end,
                )
        else:
            lo_s = max(last_guard, raw_end - 0.02)
            hi_s = max(lo_s, min(duration, raw_end + 0.22))
            span_end_s = _snap_boundary(env_db, rate, lo_s, hi_s, min(hi_s, raw_end + max(pad_s, 0.04)))
        span_end_s = max(span_start_s + 0.02, span_end_s)
    s0 = max(0, min(total_frames - 1, int(round(span_start_s * rate))))
    s1 = max(s0 + 1, min(total_frames, int(round(span_end_s * rate))))
    matched_words = " ".join(str(t.get("text", "")) for t in tokens[i0:i1]).strip()
    return {
        "token_range": [i0, i1],
        "matched_text": matched_words,
        "matches_found": len(matches),
        "occurrence": occurrence,
        "start_s": round(s0 / float(rate), 4),
        "end_s": round(s1 / float(rate), 4),
        "start_frame": s0,
        "end_frame": s1,
    }


def _active_rms(samples: np.ndarray) -> float:
    """Measure RMS over speech-active 20 ms frames so pauses do not skew level matching."""
    if len(samples) == 0:
        return 0.0
    mono = np.mean(samples.astype(np.float64), axis=1) if samples.ndim == 2 else samples.astype(np.float64)
    peak = float(np.max(np.abs(mono)))
    if peak <= 1e-7:
        return 0.0
    win = max(16, min(len(mono), 480))
    n = max(1, len(mono) // win)
    blocks = mono[: n * win].reshape(n, win)
    rms_blocks = np.sqrt(np.mean(blocks * blocks, axis=1))
    gate = max(peak * 0.08, 1e-5)
    voiced = rms_blocks[rms_blocks >= gate]
    if len(voiced):
        return float(np.sqrt(np.mean(voiced * voiced)))
    return float(np.sqrt(np.mean(mono * mono)))


def trim_tts_silence(wave_1d: np.ndarray, rate: int, *, trim_db: float = -42.0, margin_ms: float = 18.0) -> np.ndarray:
    """Strip dead leading/trailing TTS padding while keeping consonant attacks and natural decay."""
    if len(wave_1d) < 32:
        return wave_1d.astype(np.float32, copy=True)
    peak = float(np.max(np.abs(wave_1d)))
    if peak <= 1e-6:
        raise ValueError("Synthesized replacement speech is silent")
    thresh = peak * (10.0 ** (float(trim_db) / 20.0))
    win = max(8, int(round(rate * 0.008)))
    kernel = np.ones(win, dtype=np.float32) / float(win)
    env = np.sqrt(np.convolve(wave_1d.astype(np.float32) ** 2, kernel, mode="same"))
    active = np.flatnonzero(env >= thresh)
    if not len(active):
        return wave_1d.astype(np.float32, copy=True)
    margin = int(round(rate * float(margin_ms) / 1000.0))
    a = max(0, int(active[0]) - margin)
    b = min(len(wave_1d), int(active[-1]) + 1 + margin)
    return wave_1d[a:b].astype(np.float32, copy=True)


def synthesize_replacement(
    anchor_wav: Path,
    dest: Path,
    *,
    transcript: str,
    replace_text: str,
    language: str,
    device: str,
    seed: int,
) -> tuple[np.ndarray, int, float | None]:
    """Invoke isolated `packages/voice` Qwen3-TTS Base worker to clone speaker and speak `replace_text`."""
    home = contained(runtime_home, "data/artpipe/qwen")
    home.mkdir(parents=True, exist_ok=True)
    tools = Path(__file__).resolve().parents[2]
    packages = [tools, package_path(runtime_home, "voice"), package_path(runtime_home, "audioqa")]
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(map(str, packages)),
        ARTPIPE_HOME=str(runtime_home),
        HOME=str(home),
        NUMBA_CACHE_DIR=str(home / "numba"),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        **REPORTING_OFF,
        TOKENIZERS_PARALLELISM="false",
        CUDA_CACHE_PATH=str(home / "cuda"),
        OMP_NUM_THREADS=str(capacity.threads(8)),
    )
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    log = dest / "voicefill.log"
    payload = {
        "path": str(anchor_wav),
        "transcript": transcript,
        "replace": replace_text,
        "language": language,
        "device": device,
        "seed": int(seed),
    }
    with log.open("w", encoding="utf-8") as stream:
        proc = subprocess.run(
            [sys.executable, "-B", "-m", "capabilities.voicefill.worker", str(dest)],
            env=environment(env),
            input=json.dumps(payload),
            text=True,
            stdout=stream,
            stderr=subprocess.STDOUT,
        )
    if proc.returncode:
        raise RuntimeError(f"See {log}: " + log.read_text(errors="replace")[-650:])
    meta = json.loads((dest / "_worker_result.json").read_text(encoding="utf-8"))
    raw_f32 = np.fromfile(dest / "_worker_wave.f32", dtype="<f4")
    (dest / "_worker_result.json").unlink(missing_ok=True)
    (dest / "_worker_wave.f32").unlink(missing_ok=True)
    return raw_f32, int(meta["sample_rate"]), meta.get("similarity")


def splice_span(
    orig_raw: bytes,
    orig_f32: np.ndarray,
    *,
    rate: int,
    channels: int,
    sampwidth: int,
    s0: int,
    s1: int,
    rep_wave_1d: np.ndarray,
    rep_rate: int,
    fade_ms: float = 15.0,
    trim_db: float = -42.0,
) -> tuple[bytes, np.ndarray, dict]:
    """Resample, trim, level/pan-match, apply short raised-cosine fades inside `[s0, s1)`, and splice raw bytes."""
    if rep_wave_1d.ndim != 1 or len(rep_wave_1d) < 16 or not np.isfinite(rep_wave_1d).all():
        raise ValueError("Invalid replacement waveform")

    trimmed = trim_tts_silence(rep_wave_1d, rep_rate, trim_db=trim_db)
    if rep_rate != rate:
        g = math.gcd(int(rep_rate), int(rate))
        resampled = resample_poly(trimmed, rate // g, rep_rate // g).astype(np.float32)
    else:
        resampled = trimmed.astype(np.float32, copy=True)
    if len(resampled) < 8:
        raise ValueError("Replacement waveform is empty after silence trim")

    orig_span = orig_f32[s0:s1]
    target_rms = _active_rms(orig_span)
    if target_rms < 1e-4:
        target_rms = _active_rms(orig_f32)
    rep_rms = _active_rms(resampled[:, None])
    if rep_rms <= 1e-7:
        raise ValueError("Synthesized replacement speech has zero energy")

    gain = float(np.clip(target_rms / rep_rms, 0.1, 10.0)) if target_rms > 0 else 1.0
    mono_matched = resampled * gain

    if channels == 1:
        rep_ch = mono_matched[:, None]
    else:
        # Match original speaker L/R pan balance inside the replaced span (or full recording if quiet)
        ref_region = orig_span if float(np.max(np.abs(orig_span))) > 1e-3 else orig_f32
        l_rms = float(np.sqrt(np.mean(ref_region[:, 0].astype(np.float64) ** 2)))
        r_rms = float(np.sqrt(np.mean(ref_region[:, 1].astype(np.float64) ** 2)))
        mid_rms = math.sqrt(0.5 * (l_rms * l_rms + r_rms * r_rms))
        if mid_rms > 1e-6:
            pan_l, pan_r = l_rms / mid_rms, r_rms / mid_rms
        else:
            pan_l, pan_r = 1.0, 1.0
        rep_ch = np.stack([mono_matched * pan_l, mono_matched * pan_r], axis=1).astype(np.float32)

    peak = float(np.max(np.abs(rep_ch)))
    if peak > 0.98:
        scale = 0.98 / peak
        rep_ch = rep_ch * scale
        gain *= scale

    fade_req = max(1, int(round(rate * float(fade_ms) / 1000.0)))
    fade_n = min(fade_req, max(1, (s1 - s0) // 2), max(1, len(rep_ch) // 2))

    spliced = rep_ch.copy()
    if fade_n >= 1 and len(spliced) >= 2 * fade_n:
        # Fade replacement smoothly inside [s0, s1) and de-step from outside boundary samples
        # instead of crossfading 15-25 ms of the deleted phrase's consonants back in.
        t = (np.arange(fade_n, dtype=np.float32) + 1.0) / float(fade_n + 1)
        w = (0.5 * (1.0 - np.cos(np.pi * t)))[:, None]
        spliced[:fade_n] = w * spliced[:fade_n]
        spliced[-fade_n:] = (1.0 - w) * spliced[-fade_n:]
        step_n = min(fade_n, max(1, int(round(rate * 0.004))))
        ts = (np.arange(step_n, dtype=np.float32) + 1.0) / float(step_n + 1)
        ws = (0.5 * (1.0 - np.cos(np.pi * ts)))[:, None]
        if s0 > 0:
            spliced[:step_n] += (1.0 - ws) * orig_f32[s0 - 1 : s0]
        if s1 < len(orig_f32):
            spliced[-step_n:] += ws * orig_f32[s1 : s1 + 1]

    frame_bytes = channels * sampwidth
    prefix_bytes = orig_raw[: s0 * frame_bytes]
    suffix_bytes = orig_raw[s1 * frame_bytes :]
    mid_bytes = encode_pcm_bytes(spliced, sampwidth)
    out_raw = prefix_bytes + mid_bytes + suffix_bytes

    new_s1 = s0 + len(spliced)
    total_out_frames = len(out_raw) // frame_bytes
    outside_exact = (
        out_raw[: s0 * frame_bytes] == prefix_bytes
        and out_raw[new_s1 * frame_bytes :] == suffix_bytes
        and total_out_frames == s0 + len(spliced) + (len(orig_f32) - s1)
    )
    if not outside_exact:
        raise RuntimeError("Bit-exact preservation check failed outside replaced span")

    stats = {
        "input_frames": int(len(orig_f32)),
        "output_frames": int(total_out_frames),
        "replaced_input_frames": [int(s0), int(s1)],
        "replaced_output_frames": [int(s0), int(new_s1)],
        "fade_frames": int(fade_n),
        "fade_ms_applied": round(1000.0 * fade_n / float(rate), 3),
        "target_rms_dbfs": round(20.0 * math.log10(max(target_rms, 1e-6)), 2),
        "applied_gain_db": round(20.0 * math.log10(max(gain, 1e-6)), 2),
        "prefix_exact_bytes": len(prefix_bytes),
        "suffix_exact_bytes": len(suffix_bytes),
        "outside_unchanged": True,
    }
    return out_raw, spliced, stats


def run(step: dict, dest: Path, resolve, render) -> Path:
    del render
    dest = Path(dest)
    src_path = Path(resolve(step["input"]))
    orig_raw, orig_f32, rate, channels, sampwidth = read_pcm_raw(src_path)

    # transcriptalign reads PCM16; write a temporary PCM16 view only when input is 24/32-bit
    if sampwidth == 2:
        wav16_for_align = src_path
    else:
        wav16_for_align = write_wav16_temp(dest / "_input_16b.wav", orig_f32, rate)

    align_in = Path(resolve(step["alignment"])) if step.get("alignment") else None
    language = step.get("language", "English")
    alignment = align_recording(
        wav16_for_align,
        dest,
        language=language,
        transcript=step.get("transcript"),
        alignment_path=align_in,
    )
    if wav16_for_align != src_path:
        wav16_for_align.unlink(missing_ok=True)

    span = locate_target_span(
        alignment,
        step["find"],
        occurrence=int(step.get("occurrence", 1)),
        total_frames=len(orig_f32),
        rate=rate,
        pad_ms=float(step.get("pad_ms", 15.0)),
        samples_f32=orig_f32,
    )
    ref_transcript = (
        step.get("transcript")
        or alignment.get("reference_text")
        or alignment.get("transcribed_text")
        or " ".join(str(t.get("text", "")) for t in alignment.get("tokens", []))
    ).strip()

    rep_wave, rep_rate, similarity = synthesize_replacement(
        src_path,
        dest,
        transcript=ref_transcript,
        replace_text=step["replace"].strip(),
        language=language,
        device=step.get("device", "cuda"),
        seed=int(step.get("seed", 42)),
    )

    out_raw, spliced_f32, splice_stats = splice_span(
        orig_raw,
        orig_f32,
        rate=rate,
        channels=channels,
        sampwidth=sampwidth,
        s0=span["start_frame"],
        s1=span["end_frame"],
        rep_wave_1d=rep_wave,
        rep_rate=rep_rate,
        fade_ms=float(step.get("fade_ms", 15.0)),
        trim_db=float(step.get("trim_db", -42.0)),
    )

    write_wav16_temp(dest / "replacement.wav", spliced_f32, rate)

    out_wav = dest / "voice.wav"
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sampwidth)
        wf.setframerate(rate)
        wf.writeframes(out_raw)

    # Re-read written file bytes from disk to guarantee bit-exactness outside span
    with wave.open(str(out_wav), "rb") as check_wf:
        disk_raw = check_wf.readframes(check_wf.getnframes())
    frame_bytes = channels * sampwidth
    s0, s1 = span["start_frame"], span["end_frame"]
    new_s1 = splice_stats["replaced_output_frames"][1]
    verified_exact = (
        disk_raw[: s0 * frame_bytes] == orig_raw[: s0 * frame_bytes]
        and disk_raw[new_s1 * frame_bytes :] == orig_raw[s1 * frame_bytes :]
    )
    if not verified_exact:
        raise RuntimeError("Written voice.wav failed bit-exact verification outside span")

    report = {
        "schema": "artpipe.voicefill.v1",
        "sample_rate": rate,
        "channels": channels,
        "bits": 8 * sampwidth,
        "language": language,
        "device": step.get("device", "cuda"),
        "find": step["find"],
        "replace": step["replace"],
        "transcript": ref_transcript,
        "similarity": similarity,
        "span": span,
        **splice_stats,
        "outside_unchanged": verified_exact,
    }
    (dest / "voicefill.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return out_wav


def measure(step: dict, path: Path) -> dict:
    report = json.loads((Path(path).parent / "voicefill.json").read_text(encoding="utf-8"))
    return {"outside_unchanged": bool(report["outside_unchanged"])}
