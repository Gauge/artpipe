"""Dialogue bank renderer and QA inspector reusing the existing voice step."""
from collections import Counter
import json
import math
from pathlib import Path
import re
import shutil

from capabilities.dialoguebank import plan as bank_plan
from capabilities.voice import run as voice_run
import audioqa
import subtitles
import wavcheck

_BRACE_TOKEN = re.compile(r"\{([A-Za-z0-9_.-]+)(?::[^{}]+)?\}")
_PRINTF_NAMED = re.compile(r"%\(([A-Za-z0-9_.-]+)\)[#0\- +]*(?:\d+|\*)?(?:\.(?:\d+|\*))?[sdifuxXeEgG]")
_PRINTF_POS = re.compile(r"(?<!%)%(?!%)[#0\- +]*(?:\d+|\*)?(?:\.(?:\d+|\*))?[sdifuxXeEgG]")


def extract_placeholders(text):
    """Extract normalized placeholder keys and detect malformed brace syntax."""
    issues = []
    # Mask escaped doubled braces before checking balance.
    masked = text.replace("{{", "\x00\x00").replace("}}", "\x01\x01")
    depth = 0
    for ch in masked:
        if ch == "{":
            depth += 1
            if depth > 1:
                issues.append({"code": "malformed_placeholder", "detail": "nested brace in text"})
                break
        elif ch == "}":
            depth -= 1
            if depth < 0:
                issues.append({"code": "malformed_placeholder", "detail": "unmatched closing brace"})
                break
    if depth > 0:
        issues.append({"code": "malformed_placeholder", "detail": "unclosed opening brace"})
    if "{}" in masked:
        issues.append({"code": "malformed_placeholder", "detail": "empty brace placeholder {}"})

    tokens = []
    for match in _BRACE_TOKEN.finditer(masked):
        tokens.append(("brace", match.group(0), match.group(1)))
    # Check for any brace span that didn't match valid identifier syntax.
    for raw in re.finditer(r"\{([^{}]*)\}", masked):
        if raw.group(1) and not _BRACE_TOKEN.fullmatch(raw.group(0)):
            issues.append({"code": "malformed_placeholder", "detail": f"invalid placeholder {raw.group(0)}"})
    for match in _PRINTF_NAMED.finditer(text):
        tokens.append(("printf_named", match.group(0), match.group(1)))
    pos_idx = 0
    for match in _PRINTF_POS.finditer(text):
        tokens.append(("printf_pos", match.group(0), f"pos_{pos_idx}"))
        pos_idx += 1
    return tokens, issues


def substitute_placeholders(text, tokens, values):
    """Substitute placeholder tokens for synthesis; flag any unresolved ones."""
    issues = []
    out = text.replace("{{", "{").replace("}}", "}")
    pos_idx = 0
    for kind, raw, key in tokens:
        if kind == "brace":
            if key in values:
                rep = str(values[key])
            else:
                issues.append({"code": "unresolved_placeholder", "key": key,
                               "detail": f"no substitution value supplied for {raw}"})
                rep = key.replace("_", " ").replace(".", " ")
            out = out.replace(raw, rep, 1)
        elif kind == "printf_named":
            if key in values:
                rep = str(values[key])
            else:
                issues.append({"code": "unresolved_placeholder", "key": key,
                               "detail": f"no substitution value supplied for {raw}"})
                rep = key.replace("_", " ")
            out = out.replace(raw, rep, 1)
        elif kind == "printf_pos":
            lookup_keys = (key, str(pos_idx))
            found = next((str(values[k]) for k in lookup_keys if k in values), None)
            if found is not None:
                rep = found
            else:
                issues.append({"code": "unresolved_placeholder", "key": key,
                               "detail": f"no substitution value supplied for positional {raw}"})
                rep = f"value {pos_idx + 1}"
            out = _PRINTF_POS.sub(lambda _: rep, out, count=1)
            pos_idx += 1
    return out, issues


def analyze_line_audio(wav_path, cues, rendered_text, *, silence_threshold_dbfs=-45.0):
    """Measure wavcheck stats, cold start, clipped ending and cue timing alignment."""
    import numpy as np

    pcm, rate = wavcheck.read_wav16(wav_path)
    options = dict(audioqa.DEFAULTS, bpm=None, silence_threshold_dbfs=silence_threshold_dbfs)
    base, _ = audioqa.analyze_technical(pcm, rate, options)
    mono = pcm.astype(np.float64).mean(axis=1) / 32768.0
    total_samples = len(mono)
    total_sec = total_samples / rate

    win = max(1, int(round(rate * 0.010)))  # 10 ms frame
    hop = max(1, int(round(rate * 0.005)))  # 5 ms hop
    n_frames = max(1, (max(0, total_samples - win) // hop) + 1)
    rms_vals = np.empty(n_frames, dtype=np.float64)
    for i in range(n_frames):
        seg = mono[i * hop:i * hop + win]
        rms_vals[i] = math.sqrt(float(np.mean(seg * seg))) if len(seg) else 0.0

    thresh_lin = 10.0 ** (float(silence_threshold_dbfs) / 20.0)
    peak = max(float(np.max(np.abs(mono))), 1e-12)
    eff_thresh = max(thresh_lin, peak * 0.015)
    active = np.flatnonzero(rms_vals >= eff_thresh)

    if len(active):
        onset_ms = round(float(active[0] * hop) * 1000.0 / rate, 2)
        offset_sample = min(total_samples, int(active[-1] * hop + win))
        trailing_ms = round(max(0.0, (total_samples - offset_sample) * 1000.0 / rate), 2)
        active_rms = float(np.sqrt(np.mean(rms_vals[active] ** 2)))
    else:
        onset_ms = round(total_sec * 1000.0, 2)
        trailing_ms = 0.0
        active_rms = 0.0

    # Check initial 10 ms (offset by 2 ms past voice._export's 1.5 ms fade-in).
    start_a = min(total_samples, int(round(rate * 0.002)))
    start_b = min(total_samples, int(round(rate * 0.012)))
    init_seg = mono[start_a:start_b]
    init_rms = math.sqrt(float(np.mean(init_seg * init_seg))) if len(init_seg) else 0.0
    init_db = round(20.0 * math.log10(init_rms), 2) if init_rms > 0 else None

    # Check ending window 10..35 ms before EOF (past voice._export's 10 ms fade-out).
    end_b = max(0, total_samples - int(round(rate * 0.010)))
    end_a = max(0, end_b - int(round(rate * 0.025)))
    end_seg = mono[end_a:end_b]
    end_rms = math.sqrt(float(np.mean(end_seg * end_seg))) if len(end_seg) else 0.0
    end_db = round(20.0 * math.log10(end_rms), 2) if end_rms > 0 else None
    active_db = round(20.0 * math.log10(active_rms), 2) if active_rms > 0 else None

    cold_start_dead_air = onset_ms > 250.0
    cold_start_abrupt = onset_ms < 5.0 and init_db is not None and init_db > -22.0
    clipped_ending = (trailing_ms < 15.0) or (end_db is not None and end_db > -24.0)

    # Validate cues against actual WAV duration.
    cue_issues = []
    cue_drift_ms = 0.0
    if not isinstance(cues, list) or not cues:
        cue_issues.append("missing_cues")
    else:
        prev_start = -1.0
        for idx, cue in enumerate(cues):
            s = cue.get("start")
            e = cue.get("end")
            if (not isinstance(s, (int, float)) or not isinstance(e, (int, float))
                    or not math.isfinite(s) or not math.isfinite(e)):
                cue_issues.append(f"cue_{idx}_non_finite")
                continue
            if s < 0 or e <= s:
                cue_issues.append(f"cue_{idx}_invalid_span")
            if s < prev_start:
                cue_issues.append(f"cue_{idx}_non_monotonic")
            if e > total_sec + 0.05:
                cue_issues.append(f"cue_{idx}_exceeds_audio")
            prev_start = s
        last_end = cues[-1].get("end", 0.0)
        if isinstance(last_end, (int, float)) and math.isfinite(last_end):
            cue_drift_ms = round(abs(float(last_end) - total_sec) * 1000.0, 2)

    return {
        "seconds": round(total_sec, 4),
        "sample_rate": rate,
        "peak_dbfs": base["peak_dbfs"],
        "rms_dbfs": base["rms_dbfs"],
        "active_rms_dbfs": active_db,
        "clipped_samples": base["clipped_samples"],
        "silent": base["silent"],
        "leading_silence_ms": onset_ms,
        "trailing_silence_ms": trailing_ms,
        "initial_rms_dbfs": init_db,
        "ending_rms_dbfs": end_db,
        "cold_start_dead_air": cold_start_dead_air,
        "cold_start_abrupt": cold_start_abrupt,
        "clipped_ending": clipped_ending,
        "cue_count": len(cues) if isinstance(cues, list) else 0,
        "cue_drift_ms": cue_drift_ms,
        "cue_issues": cue_issues,
        "chars_per_second": round(len(rendered_text.strip()) / max(total_sec, 1e-6), 2),
        "audioqa_reused": True,
        "integrated_lufs": base["integrated_lufs"],
        "true_peak_dbtp": base["true_peak_dbtp"],
    }


def _load_bank_inputs(step, resolve):
    doc = None
    global_placeholders = dict(step.get("placeholder_values") or {})
    if step.get("script"):
        src = Path(resolve(step["script"]))
        doc = json.loads(src.read_text(encoding="utf-8-sig"))
    speakers, lines, defaults = bank_plan.bank_inputs(step, doc)
    if doc is not None:
        if isinstance(doc.get("placeholder_values"), dict):
            merged = dict(doc["placeholder_values"])
            merged.update(global_placeholders)
            global_placeholders = merged
    resolved = bank_plan.validate_bank_spec(speakers, lines, defaults)
    return speakers, lines, resolved, global_placeholders


def run(step, dest, resolve, render):
    dest = Path(dest)
    lines_dir = dest / "lines"
    lines_dir.mkdir(parents=True, exist_ok=True)
    speakers, raw_lines, resolved_entries, global_placeholders = _load_bank_inputs(step, resolve)

    # First pass: extract placeholders for every line and check cross-locale parity.
    line_placeholders = []
    by_id = {}
    for raw_line, entry in zip(raw_lines, resolved_entries):
        tokens, syntax_issues = extract_placeholders(raw_line["text"])
        keys = sorted(k for _, _, k in tokens)
        line_placeholders.append((tokens, syntax_issues, keys))
        by_id.setdefault(entry["id"], []).append((entry["locale"], Counter(keys)))

    parity_issues_by_key = {}
    for line_id, locale_counts in by_id.items():
        if len(locale_counts) < 2:
            continue
        base_locale, base_counter = locale_counts[0]
        for loc, counter in locale_counts[1:]:
            if counter != base_counter:
                missing = sorted((base_counter - counter).elements())
                extra = sorted((counter - base_counter).elements())
                parity_issues_by_key[(loc, line_id)] = {
                    "code": "placeholder_mismatch",
                    "base_locale": base_locale,
                    "missing": missing,
                    "extra": extra,
                    "detail": f"placeholders differ from {base_locale}: missing={missing} extra={extra}",
                }

    base_seed = int(step.get("seed", 42))
    silence_thresh = float(step.get("silence_threshold_dbfs", -45.0))
    sub_fmt = step.get("subtitle_format")

    records = []
    bank_cues = []
    timeline_offset = 0.0
    total_placeholder_errors = 0
    total_clipped_endings = 0
    max_cold_start = 0.0
    max_cue_drift = 0.0
    all_cues_valid = True

    work_root = dest / "_voice_tmp"
    work_root.mkdir(parents=True, exist_ok=True)
    try:
        for idx, (raw_line, entry, (tokens, syntax_issues, ph_keys)) in enumerate(
                zip(raw_lines, resolved_entries, line_placeholders)):
            merged_values = dict(global_placeholders)
            if isinstance(raw_line.get("placeholders"), dict):
                merged_values.update(raw_line["placeholders"])
            rendered_text, unresolved = substitute_placeholders(raw_line["text"], tokens, merged_values)
            ph_issues = list(syntax_issues) + list(unresolved)
            parity = parity_issues_by_key.get((entry["locale"], entry["id"]))
            if parity:
                ph_issues.append(parity)
            total_placeholder_errors += len(ph_issues)

            line_seed = int(raw_line.get("seed", base_seed + idx))
            vstep = dict(entry["voice_step"])
            vstep["text"] = rendered_text
            vstep["seed"] = line_seed
            vstep["id"] = f"line_{idx:04d}"

            line_tmp = work_root / f"{idx:04d}"
            line_tmp.mkdir(parents=True, exist_ok=True)
            wav_src = Path(voice_run.run(vstep, line_tmp, resolve, render))
            cues_raw = json.loads((line_tmp / "cues.json").read_text(encoding="utf-8"))

            loc_dir = lines_dir / entry["locale"]
            loc_dir.mkdir(parents=True, exist_ok=True)
            wav_rel = f"lines/{entry['locale']}/{entry['id']}.wav"
            cues_rel = f"lines/{entry['locale']}/{entry['id']}.cues.json"
            wav_out = dest / wav_rel
            cues_out = dest / cues_rel
            shutil.copyfile(wav_src, wav_out)
            cues_out.write_text(json.dumps(cues_raw, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

            sub_rel = None
            if sub_fmt:
                sub_rel = f"lines/{entry['locale']}/{entry['id']}.{sub_fmt}"
                (dest / sub_rel).write_text(subtitles.format_cues(cues_raw, fmt=sub_fmt, line_length=subtitles.LINE_LENGTH),
                                            encoding="utf-8", newline="\n")

            qa = analyze_line_audio(wav_out, cues_raw, rendered_text,
                                    silence_threshold_dbfs=silence_thresh)
            if qa["cue_issues"]:
                all_cues_valid = False
            if qa["clipped_ending"]:
                total_clipped_endings += 1
            max_cold_start = max(max_cold_start, qa["leading_silence_ms"])
            max_cue_drift = max(max_cue_drift, qa["cue_drift_ms"])

            for cue in cues_raw:
                c_start = round(timeline_offset + float(cue["start"]), 4)
                c_end = round(timeline_offset + float(cue["end"]), 4)
                if c_end <= c_start:
                    c_end = round(c_start + 0.05, 4)
                bank_cues.append({
                    "start": c_start,
                    "end": c_end,
                    "text": cue["text"],
                    "line_id": entry["id"],
                    "locale": entry["locale"],
                    "speaker": entry["speaker"],
                    "audio": wav_rel,
                })
            timeline_offset += qa["seconds"] + 0.25

            records.append({
                "id": entry["id"],
                "speaker": entry["speaker"],
                "locale": entry["locale"],
                "engine": vstep["engine"],
                "voice": vstep["voice"],
                "language": vstep["language"],
                "direction": entry["direction"],
                "seed": line_seed,
                "text": raw_line["text"],
                "rendered_text": rendered_text,
                "placeholders": ph_keys,
                "placeholder_issues": ph_issues,
                "audio": wav_rel,
                "cues": cues_rel,
                **({"subtitle": sub_rel} if sub_rel else {}),
                "qa": qa,
            })
    finally:
        shutil.rmtree(work_root, ignore_errors=True)

    (dest / "cues.json").write_text(
        json.dumps(bank_cues, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    summary = {
        "line_count": len(records),
        "locales": sorted({r["locale"] for r in records}),
        "speakers": sorted({r["speaker"] for r in records}),
        "engines": sorted({r["engine"] for r in records}),
        "valid_cues": all_cues_valid and bool(bank_cues),
        "placeholder_errors": total_placeholder_errors,
        "max_cold_start_ms": round(max_cold_start, 2),
        "cold_start_dead_air_count": sum(1 for r in records if r["qa"]["cold_start_dead_air"]),
        "cold_start_abrupt_count": sum(1 for r in records if r["qa"]["cold_start_abrupt"]),
        "clipped_endings": total_clipped_endings,
        "max_cue_drift_ms": round(max_cue_drift, 2),
        "audioqa_reused": any(r["qa"]["audioqa_reused"] for r in records),
    }
    report = {
        "schema": "artpipe.dialoguebank.v1",
        "speakers": speakers,
        "summary": summary,
        "lines": records,
    }
    out = dest / "bank.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return out


def measure(step, path):
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    summary = report["summary"]
    return {
        "valid_cues": bool(summary["valid_cues"]),
        "placeholder_errors": int(summary["placeholder_errors"]),
        "cold_start_ms": float(summary["max_cold_start_ms"]),
        "clipped_endings": int(summary["clipped_endings"]),
        "cue_drift_ms": float(summary["max_cue_drift_ms"]),
    }
