"""Multilingual word/character transcript alignment and mismatch detection."""
import contextlib
import json
import math
from pathlib import Path
import re
import sys
import unicodedata

from capabilities.transcriptalign.plan import normalize_language
import capacity
from paths import runtime_home
from render_lock import render_lock
import wavcheck

_WORD_RE = re.compile(r"[^\W_]+(?:'[^\W_]+)*", re.UNICODE)
_SENTENCE_END = re.compile(r"[.!?。！？…]+$")
_ONES = (
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen",
)
_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")
_CARDINAL_WORDS = {w: i for i, w in enumerate(_ONES)} | {"oh": 0} | {
    w: 10 * i for i, w in enumerate(_TENS) if w
}
_ORDINAL_WORDS = {
    "first": "1st", "second": "2nd", "third": "3rd", "fourth": "4th", "fifth": "5th",
    "sixth": "6th", "seventh": "7th", "eighth": "8th", "ninth": "9th", "tenth": "10th",
    "eleventh": "11th", "twelfth": "12th", "thirteenth": "13th", "fourteenth": "14th",
    "fifteenth": "15th", "sixteenth": "16th", "seventeenth": "17th", "eighteenth": "18th",
    "nineteenth": "19th", "twentieth": "20th", "thirtieth": "30th", "fortieth": "40th",
    "fiftieth": "50th", "sixtieth": "60th", "seventieth": "70th", "eightieth": "80th",
    "ninetieth": "90th", "hundredth": "100th", "thousandth": "1000th",
}
_ORD_DIGIT_RE = re.compile(r"0*(\d+)(st|nd|rd|th)$")


def canonical_norm(norm: str) -> str:
    if not norm:
        return norm
    if norm.isascii() and norm.isdigit():
        return str(int(norm))
    m = _ORD_DIGIT_RE.fullmatch(norm)
    if m and m.group(1).isascii():
        return f"{int(m.group(1))}{m.group(2)}"
    if norm in _CARDINAL_WORDS:
        return str(_CARDINAL_WORDS[norm])
    if norm in _ORDINAL_WORDS:
        return _ORDINAL_WORDS[norm]
    if norm == "hundred":
        return "100"
    if norm == "thousand":
        return "1000"
    return norm


def _int_to_words(n: int) -> list[str]:
    if n < 0 or n > 9999:
        return [str(n)]
    if n < 20:
        return [_ONES[n]]
    out: list[str] = []
    if n >= 1000:
        out.extend((_ONES[n // 1000], "thousand"))
        n %= 1000
    if n >= 100:
        out.extend((_ONES[n // 100], "hundred"))
        n %= 100
    if n >= 20:
        out.append(_TENS[n // 10])
        if n % 10:
            out.append(_ONES[n % 10])
    elif n > 0:
        out.append(_ONES[n])
    return out


def _adapt_compound_number_hyp(ref_tokens, hyp_tokens):
    ref_canons = {canonical_norm(t["norm"]) for t in ref_tokens}
    adapted = []
    for h in hyp_tokens:
        hn = h["norm"]
        if hn.isascii() and hn.isdigit():
            val = int(hn)
            if 20 < val <= 9999 and str(val) not in ref_canons:
                words = _int_to_words(val)
                if len(words) >= 2 and any(canonical_norm(w) in ref_canons for w in words):
                    span = max(0.0, h["end"] - h["start"])
                    weights = [max(1, len(w)) for w in words]
                    tot = sum(weights)
                    cur = h["start"]
                    for idx, (w, wt) in enumerate(zip(words, weights)):
                        nxt = h["end"] if idx == len(words) - 1 else round(cur + span * (wt / tot), 4)
                        adapted.append({
                            "text": h["text"] if idx == 0 else w,
                            "norm": w,
                            "start": round(cur, 4),
                            "end": max(round(cur, 4), nxt),
                            "confidence": h["confidence"],
                        })
                        cur = nxt
                    continue
        adapted.append(h)

    # Coalesce consecutive spoken number words in hyp when ref uses the compound digit token.
    compound_targets = {}
    for r in ref_tokens:
        rn = r["norm"]
        if rn.isascii() and rn.isdigit():
            val = int(rn)
            if 20 < val <= 9999:
                words = tuple(canonical_norm(w) for w in _int_to_words(val))
                if len(words) >= 2:
                    compound_targets[words] = str(val)
    if not compound_targets:
        return adapted

    merged = []
    i = 0
    max_k = max(len(k) for k in compound_targets)
    while i < len(adapted):
        matched_k = 0
        matched_val = None
        for k in range(min(max_k, len(adapted) - i), 1, -1):
            seq = tuple(canonical_norm(adapted[i + d]["norm"]) for d in range(k))
            if seq in compound_targets:
                matched_k = k
                matched_val = compound_targets[seq]
                break
        if matched_k:
            chunk = adapted[i : i + matched_k]
            confs = [c["confidence"] for c in chunk if c["confidence"] is not None]
            merged.append({
                "text": " ".join(str(c["text"]) for c in chunk),
                "norm": matched_val,
                "start": chunk[0]["start"],
                "end": chunk[-1]["end"],
                "confidence": round(sum(confs) / len(confs), 4) if confs else None,
            })
            i += matched_k
        else:
            merged.append(adapted[i])
            i += 1
    return merged


def _is_nospace_char(ch):
    code = ord(ch)
    return (
        0x3040 <= code <= 0x30FF   # Hiragana / Katakana
        or 0x3400 <= code <= 0x4DBF  # CJK Ext A
        or 0x4E00 <= code <= 0x9FFF  # CJK Unified
        or 0xF900 <= code <= 0xFAFF  # CJK Compat
        or 0x0E00 <= code <= 0x0E7F  # Thai
    )


def choose_unit(text, requested="auto"):
    if requested in ("word", "char"):
        return requested
    letters = [c for c in text if unicodedata.category(c).startswith(("L", "N"))]
    if not letters:
        return "word"
    nospace = sum(1 for c in letters if _is_nospace_char(c))
    return "char" if (nospace / len(letters)) >= 0.25 else "word"


def normalize_token(text):
    norm = unicodedata.normalize("NFKC", text).casefold()
    # Strip punctuation/symbols while keeping letters, digits, marks and inner apostrophes.
    cleaned = "".join(c for c in norm if unicodedata.category(c)[0] in ("L", "N") or c == "'")
    return cleaned.strip("'")


def tokenize(text, unit):
    """Return list of {text, norm, sentence_end} tokens for word or char alignment."""
    tokens = []
    if unit == "char":
        chars = list(text)
        n_chars = len(chars)
        for i, ch in enumerate(chars):
            if unicodedata.category(ch)[0] in ("L", "N"):
                norm = normalize_token(ch)
                if norm:
                    j = i + 1
                    punct = []
                    saw_space = False
                    while j < n_chars and unicodedata.category(chars[j])[0] not in ("L", "N"):
                        if chars[j].isspace():
                            saw_space = True
                        elif not saw_space:
                            punct.append(chars[j])
                        j += 1
                    trail = "".join(punct)
                    tokens.append({
                        "text": ch,
                        "norm": norm,
                        "sentence_end": bool(_SENTENCE_END.search(trail)),
                        "space_after": bool(saw_space and not _is_nospace_char(ch)),
                    })
        return tokens

    # Word mode: preserve punctuation attachment for cues, split embedded CJK cleanly.
    for chunk in text.split():
        trail_end = bool(_SENTENCE_END.search(chunk))
        sub = []
        for match in _WORD_RE.finditer(chunk):
            raw = match.group(0)
            if any(_is_nospace_char(c) for c in raw):
                for c in raw:
                    norm = normalize_token(c)
                    if norm:
                        sub.append((c, norm))
            else:
                norm = normalize_token(raw)
                if norm:
                    sub.append((raw, norm))
        for idx, (raw, norm) in enumerate(sub):
            tokens.append({
                "text": chunk if len(sub) == 1 else raw,
                "norm": norm,
                "sentence_end": trail_end and idx == len(sub) - 1,
            })
    return tokens


def expand_timed_tokens(raw_words, unit, duration):
    """Convert raw timed words/segments into normalized word or char timed tokens."""
    expanded = []
    for item in raw_words:
        text = str(item.get("word", "")).strip()
        start = max(0.0, min(duration, float(item.get("start", 0.0))))
        end = max(start, min(duration, float(item.get("end", start))))
        prob = item.get("probability")
        conf = round(float(prob), 4) if isinstance(prob, (int, float)) and math.isfinite(prob) else None
        toks = tokenize(text, unit)
        if not toks:
            continue
        span = max(0.0, end - start)
        weights = [max(1, len(t["norm"])) for t in toks]
        total_w = sum(weights)
        cursor = start
        for tok, w in zip(toks, weights):
            seg = span * (w / total_w) if total_w else 0.0
            t_end = min(duration, cursor + seg)
            expanded.append({
                "text": tok["text"],
                "norm": tok["norm"],
                "start": round(cursor, 4),
                "end": round(max(cursor, t_end), 4),
                "confidence": conf,
            })
            cursor = t_end
    return expanded


def align_sequences(ref_tokens, hyp_tokens, duration):
    """Needleman-Wunsch / Levenshtein alignment mapping reference tokens to timed hypothesis tokens."""
    hyp_tokens = _adapt_compound_number_hyp(ref_tokens, hyp_tokens)
    m, n = len(ref_tokens), len(hyp_tokens)
    ref_canon = [canonical_norm(t["norm"]) for t in ref_tokens]
    hyp_canon = [canonical_norm(t["norm"]) for t in hyp_tokens]
    dp = [[0.0] * (n + 1) for _ in range(m + 1)]
    bt = [[0] * (n + 1) for _ in range(m + 1)]  # 0=diag, 1=up(del/missing), 2=left(ins/extra)
    for i in range(1, m + 1):
        dp[i][0] = float(i)
        bt[i][0] = 1
    for j in range(1, n + 1):
        dp[0][j] = float(j)
        bt[0][j] = 2
    for i in range(1, m + 1):
        rc = ref_canon[i - 1]
        row_prev = dp[i - 1]
        row_cur = dp[i]
        bt_cur = bt[i]
        for j in range(1, n + 1):
            # Substitution cost 1.25 (< 2.0) keeps single swaps as substitutions while
            # preferring exact anchor matches over off-by-one substitution runs.
            sub_cost = row_prev[j - 1] + (0.0 if rc == hyp_canon[j - 1] else 1.25)
            del_cost = row_prev[j] + 1.0
            ins_cost = row_cur[j - 1] + 1.0
            best = sub_cost
            op = 0
            if del_cost < best:
                best = del_cost
                op = 1
            if ins_cost < best:
                best = ins_cost
                op = 2
            row_cur[j] = best
            bt_cur[j] = op

    ops = []
    i, j = m, n
    while i > 0 or j > 0:
        op = bt[i][j]
        if op == 0 and i > 0 and j > 0:
            kind = "matched" if ref_canon[i - 1] == hyp_canon[j - 1] else "substituted"
            ops.append((kind, i - 1, j - 1))
            i -= 1
            j -= 1
        elif op == 1 and i > 0:
            ops.append(("missing", i - 1, None))
            i -= 1
        else:
            ops.append(("extra", None, j - 1))
            j -= 1
    ops.reverse()

    aligned = [None] * m
    mismatches = []
    for kind, ri, hj in ops:
        if kind in ("matched", "substituted"):
            r = ref_tokens[ri]
            h = hyp_tokens[hj]
            entry = {
                "index": ri,
                "text": r["text"],
                "norm": r["norm"],
                "start": h["start"],
                "end": h["end"],
                "confidence": h["confidence"],
                "status": kind,
                "heard": h["text"],
                "sentence_end": r["sentence_end"],
                **({"space_after": True} if r.get("space_after") else {}),
            }
            aligned[ri] = entry
            if kind == "substituted":
                mismatches.append({
                    "type": "substituted",
                    "ref_index": ri,
                    "expected": r["text"],
                    "heard": h["text"],
                    "start": h["start"],
                    "end": h["end"],
                })
        elif kind == "missing":
            r = ref_tokens[ri]
            aligned[ri] = {
                "index": ri,
                "text": r["text"],
                "norm": r["norm"],
                "start": None,
                "end": None,
                "confidence": 0.0,
                "status": "missing",
                "heard": None,
                "sentence_end": r["sentence_end"],
                **({"space_after": True} if r.get("space_after") else {}),
            }
        else:
            h = hyp_tokens[hj]
            mismatches.append({
                "type": "extra",
                "ref_index": None,
                "expected": None,
                "heard": h["text"],
                "start": h["start"],
                "end": h["end"],
            })

    # Interpolate timestamps for missing tokens across surrounding anchored tokens.
    idx = 0
    while idx < m:
        if aligned[idx]["start"] is not None:
            idx += 1
            continue
        run_start = idx
        while idx < m and aligned[idx]["start"] is None:
            idx += 1
        run_end = idx
        t0 = aligned[run_start - 1]["end"] if run_start > 0 else 0.0
        t1 = aligned[run_end]["start"] if run_end < m else duration
        if t1 < t0:
            t1 = t0
        span = t1 - t0
        count = run_end - run_start
        for k, pos in enumerate(range(run_start, run_end)):
            s = t0 + span * (k / count)
            e = t0 + span * ((k + 1) / count)
            aligned[pos]["start"] = round(max(0.0, min(duration, s)), 4)
            aligned[pos]["end"] = round(max(aligned[pos]["start"], min(duration, e)), 4)
            mismatches.append({
                "type": "missing",
                "ref_index": pos,
                "expected": aligned[pos]["text"],
                "heard": None,
                "start": aligned[pos]["start"],
                "end": aligned[pos]["end"],
            })

    # Enforce monotonicity across aligned reference tokens.
    cursor = 0.0
    for item in aligned:
        s = max(cursor, min(duration, float(item["start"])))
        e = max(s, min(duration, float(item["end"])))
        item["start"] = round(s, 4)
        item["end"] = round(e, 4)
        cursor = s

    mismatches.sort(key=lambda row: (row["start"] if row["start"] is not None else -1.0,
                                     row["ref_index"] if row["ref_index"] is not None else -1))
    return aligned, mismatches


def _energy_align(wav_path, ref_tokens, duration):
    """Zero-model CPU speech-activity proportional timing estimate."""
    pcm, rate = wavcheck.read_wav16(wav_path)
    return energy_tokens(pcm, rate, ref_tokens, duration)


def energy_tokens(pcm, rate, ref_tokens, duration):
    import numpy as np

    mono = pcm.astype(np.float64).mean(axis=1) / 32768.0
    win = max(1, int(round(rate * 0.010)))
    hop = max(1, int(round(rate * 0.005)))
    n_frames = max(1, (max(0, len(mono) - win) // hop) + 1)
    rms = np.array([math.sqrt(float(np.mean(mono[i * hop:i * hop + win] ** 2)))
                    for i in range(n_frames)], dtype=np.float64)
    thresh = max(10.0 ** (-40.0 / 20.0), float(np.max(np.abs(mono))) * 0.02)
    active = np.flatnonzero(rms >= thresh)
    if len(active):
        t0 = float(active[0] * hop) / rate
        t1 = min(duration, float(active[-1] * hop + win) / rate)
    else:
        t0, t1 = 0.0, duration
    if t1 <= t0:
        t0, t1 = 0.0, duration

    weights = [max(1, len(t["norm"])) for t in ref_tokens]
    total_w = max(1, sum(weights))
    span = t1 - t0
    cursor = t0
    aligned = []
    for idx, (tok, w) in enumerate(zip(ref_tokens, weights)):
        seg = span * (w / total_w)
        e = min(duration, cursor + seg)
        aligned.append({
            "index": idx,
            "text": tok["text"],
            "norm": tok["norm"],
            "start": round(cursor, 4),
            "end": round(max(cursor, e), 4),
            "confidence": None,
            "status": "estimated",
            "heard": None,
            "sentence_end": tok["sentence_end"],
            **({"space_after": True} if tok.get("space_after") else {}),
        })
        cursor = e
    return aligned, [], "", None, None


def _load_mono_16k(wav_path):
    """Load 16-bit PCM WAV and resample to 16 kHz mono float32 without PyAV."""
    import numpy as np
    from scipy.signal import resample_poly

    pcm, rate = wavcheck.read_wav16(wav_path)
    mono = pcm.astype(np.float32).mean(axis=1) / 32768.0
    if rate == 16000:
        return mono
    g = math.gcd(16000, rate)
    return resample_poly(mono, 16000 // g, rate // g).astype(np.float32)


def _whisper_transcribe(wav_path, language, device):
    """Run local faster-whisper-large-v3-turbo (MIT) with word timestamps."""
    pkg_dir = runtime_home / "packages/audioqa"
    model_dir = runtime_home / "models/audioqa/faster-whisper-large-v3-turbo"
    if not model_dir.is_dir() or not (model_dir / "model.bin").is_file():
        raise FileNotFoundError(
            f"Missing faster-whisper-large-v3-turbo weights under {model_dir}"
        )
    if pkg_dir.is_dir() and str(pkg_dir) not in sys.path:
        sys.path.insert(0, str(pkg_dir))
    import ctranslate2
    from faster_whisper import WhisperModel

    audio_16k = _load_mono_16k(wav_path)

    def _run_on(dev, ordinal=0):
        compute_type = "float16" if dev == "cuda" else "int8"
        kwargs = {"device": dev, "compute_type": compute_type, "local_files_only": True}
        if dev == "cuda" and ordinal:
            kwargs["device_index"] = ordinal
        if dev == "cpu":
            kwargs["cpu_threads"] = capacity.threads(8)
        model = WhisperModel(str(model_dir), **kwargs)
        segments, info = model.transcribe(
            audio_16k,
            language=language,
            word_timestamps=True,
            beam_size=5,
            vad_filter=False,
        )
        words = []
        texts = []
        for seg in segments:
            texts.append(seg.text.strip())
            for w in (seg.words or []):
                words.append({"word": w.word, "start": float(w.start),
                              "end": float(w.end), "probability": float(w.probability)})
        det_lang = getattr(info, "language", None)
        det_prob = getattr(info, "language_probability", None)
        return words, " ".join(t for t in texts if t), det_lang, det_prob, dev

    import host_info
    import setup_settings

    dev_str, ordinal = host_info.resolve_runtime_device(
        device,
        cuda_count=ctranslate2.get_cuda_device_count(),
        configured=setup_settings.configured_gpu_device(),
    )
    if dev_str == "cpu":
        return _run_on("cpu")

    with render_lock():
        return _run_on("cuda", ordinal or 0)


def build_cues(aligned, unit, max_words_per_cue, duration):
    """Group aligned tokens into subtitle-compatible cues.json entries."""
    if not aligned:
        return [{"start": 0.0, "end": round(max(0.05, duration), 4), "text": ""}]
    cues = []
    bucket = []

    def flush():
        if not bucket:
            return
        if unit == "char":
            parts = []
            for idx, tok in enumerate(bucket):
                parts.append(tok["text"])
                if idx + 1 < len(bucket) and tok.get("space_after"):
                    parts.append(" ")
            text = "".join(parts).strip()
        else:
            text = " ".join(tok["text"] for tok in bucket).strip()
        start = float(bucket[0]["start"])
        end = float(bucket[-1]["end"])
        if end <= start:
            end = min(duration, start + 0.05) if start + 0.05 <= duration else start + 0.05
        if cues and start < cues[-1]["start"]:
            start = cues[-1]["start"]
            end = max(end, start + 0.05)
        cues.append({
            "start": round(start, 4),
            "end": round(end, 4),
            "text": text,
            "tokens": len(bucket),
        })
        bucket.clear()

    for tok in aligned:
        bucket.append(tok)
        if tok.get("sentence_end"):
            flush()
        elif len(bucket) >= max_words_per_cue:
            if unit != "char" or tok.get("space_after") or _is_nospace_char(tok["text"]) or len(bucket) >= max_words_per_cue + 10:
                flush()
    flush()
    return cues


def _load_reference_text(step, resolve):
    if step.get("text"):
        return step["text"].strip()
    cues_path = Path(resolve(step["cues"]))
    cues = json.loads(cues_path.read_text(encoding="utf-8-sig"))
    if not isinstance(cues, list) or not cues:
        raise ValueError("cues input must be a non-empty JSON array")
    parts = [str(item["text"]).strip() for item in cues if isinstance(item, dict) and str(item.get("text", "")).strip()]
    if not parts:
        raise ValueError("cues input contains no non-empty text")
    return " ".join(parts)


def check_monotonic(tokens, duration):
    if not tokens:
        return False
    prev = -1.0
    for tok in tokens:
        s, e = tok.get("start"), tok.get("end")
        if (not isinstance(s, (int, float)) or not isinstance(e, (int, float))
                or not math.isfinite(s) or not math.isfinite(e)):
            return False
        if s < 0.0 or e < s or e > duration + 0.06 or s < prev:
            return False
        prev = s
    return True


def run(step, dest, resolve, render):
    del render
    dest = Path(dest)
    wav_path = Path(resolve(step["input"]))
    pcm, rate = wavcheck.read_wav16(wav_path)
    duration = round(len(pcm) / rate, 4)
    if not duration:
        raise ValueError("Audio is too short for transcript timing")

    ref_text = _load_reference_text(step, resolve)
    unit = choose_unit(ref_text, step.get("unit", "auto"))
    ref_tokens = tokenize(ref_text, unit)
    if not ref_tokens:
        raise ValueError("reference transcript contains no alignable tokens")

    lang_code = normalize_language(step.get("language"))
    engine = step.get("engine", "whisper")
    device_used = "cpu"
    model_name = "energy-vad"
    model_license = "none"

    if engine == "whisper":
        raw_words, hyp_text, det_lang, det_prob, device_used = _whisper_transcribe(
            wav_path, lang_code, step.get("device", "cpu")
        )
        hyp_tokens = expand_timed_tokens(raw_words, unit, duration)
        aligned, mismatches = align_sequences(ref_tokens, hyp_tokens, duration)
        model_name = "faster-whisper-large-v3-turbo"
        model_license = "MIT"
    else:
        aligned, mismatches, hyp_text, det_lang, det_prob = _energy_align(
            wav_path, ref_tokens, duration
        )

    matched = sum(1 for t in aligned if t["status"] == "matched")
    substituted = sum(1 for t in aligned if t["status"] == "substituted")
    missing = sum(1 for t in aligned if t["status"] == "missing")
    extra = sum(1 for m in mismatches if m["type"] == "extra")
    mismatch_count = substituted + missing + extra
    ref_count = len(ref_tokens)
    error_rate = round(mismatch_count / max(1, ref_count), 4)
    matched_ratio = round(matched / max(1, ref_count), 4)
    import speech_fit
    fit = None
    if speech_fit.enabled(step):
        fit = speech_fit.render(step, resolve, pcm, rate, aligned, dest / "fitted.wav")
        duration = fit["seconds"]
    monotonic = check_monotonic(aligned, duration)

    cues = build_cues(aligned, unit, int(step.get("max_words_per_cue", 8)), duration)
    (dest / "cues.json").write_text(
        json.dumps(cues, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    clean_tokens = [{k: v for k, v in t.items() if k not in ("sentence_end", "space_after")} for t in aligned]
    report = {
        "schema": "artpipe.transcriptalign.v1",
        "engine": engine,
        "model": model_name,
        "license": model_license,
        "device": device_used,
        "unit": unit,
        "language_requested": lang_code,
        "language_detected": det_lang,
        "language_probability": round(float(det_prob), 4) if isinstance(det_prob, (int, float)) else None,
        "audio_seconds": duration,
        "sample_rate": rate,
        "reference_text": ref_text,
        "transcribed_text": hyp_text,
        "summary": {
            "token_count": ref_count,
            "matched_count": matched,
            "substituted_count": substituted,
            "missing_count": missing,
            "extra_count": extra,
            "mismatch_count": mismatch_count,
            "matched_ratio": matched_ratio,
            "error_rate": error_rate,
            "monotonic_timings": monotonic,
            "cue_count": len(cues),
        },
        "tokens": clean_tokens,
        "mismatches": mismatches,
    }
    if engine == "energy":
        report["summary"].update(transcript_verified=False, silent=not pcm.any())
    if fit:
        report.update(fit=fit, audio="fitted.wav")
    out = dest / "alignment.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return out


def measure(step, path):
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    summary = report["summary"]
    return {
        "monotonic_timings": bool(summary["monotonic_timings"]),
        "error_rate": float(summary["error_rate"]),
        "mismatches": int(summary["mismatch_count"]),
        "matched_ratio": float(summary["matched_ratio"]),
    }
