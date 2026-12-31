"""Pitch-preserving speech edits on a shared word and sample timeline."""
import math
import subprocess
import wave

import wavcheck


def enabled(step):
    return "reference" in step or "fit" in step


def validate(step):
    fit = step.get("fit", {})
    if fit.keys() - {"seconds", "min_seconds", "max_seconds", "leading_ms", "trailing_ms", "anchors"}:
        raise ValueError("unknown speech fit option")
    if "seconds" in fit and "reference" in step:
        raise ValueError("choose reference or fit.seconds")
    for key in fit.keys() - {"anchors"}:
        v = fit[key]
        if type(v) not in (int, float) or not math.isfinite(v) or v < 0 or (key.endswith("seconds") and not v):
            raise ValueError(f"invalid fit.{key}")
    if fit.get("min_seconds", 0) > fit.get("max_seconds", math.inf):
        raise ValueError("inverted speech duration bounds")
    anchors = fit.get("anchors", [])
    if not isinstance(anchors, list):
        raise ValueError("anchors must be a list")
    last_word, last_at = -1, -1
    for a in anchors:
        if (not isinstance(a, dict) or a.keys() - {"word", "at", "source"}
                or type(a.get("word")) != int or a["word"] <= last_word
                or type(a.get("at")) not in (int, float) or not last_at < a["at"] < math.inf or a["at"] < 0
                or type(a.get("source", 0)) not in (int, float) or not 0 <= a.get("source", 0) < math.inf):
            raise ValueError("use increasing zero-based word anchors with at and optional source seconds")
        last_word, last_at = a["word"], a["at"]


def _stretch(x, rate, frames):
    import numpy as np

    if len(x) == frames:
        return x, 0
    tempo = len(x) / frames
    if not .5 <= tempo <= 2:
        raise ValueError("anchor interval needs tempo outside 0.5–2. Adjust anchors or duration")
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-f", "f32le", "-ar", str(rate), "-ac", str(x.shape[1]),
           "-i", "-", "-af", f"atempo={tempo}", "-f", "f32le", "-"]
    proc = subprocess.run(cmd, input=x.astype("<f4").tobytes(), capture_output=True, check=True)
    out = np.frombuffer(proc.stdout, "<f4").reshape(-1, x.shape[1])
    if not len(out):
        raise ValueError("speech interval too short to stretch")
    return np.pad(out[:frames], ((0, max(0, frames-len(out))), (0, 0))), len(out) - frames


def render(step, resolve, pcm, rate, tokens, output):
    """Map word onsets, including explicit source corrections, before grouping new cues."""
    import numpy as np

    fit = step.get("fit", {})
    seconds = fit.get("seconds", len(pcm) / rate)
    if "reference" in step:
        ref, sr, _ = wavcheck.read_pcm(resolve(step["reference"]))
        seconds = len(ref) / sr
    target = max(fit.get("min_seconds", 0), min(seconds, fit.get("max_seconds", math.inf)))
    total = round(rate * target)
    begin = round(rate * fit.get("leading_ms", 0) / 1000)
    end = total - round(rate * fit.get("trailing_ms", 0) / 1000)
    if total * pcm.shape[1] * 2 > 2**32 - 44:
        raise ValueError("fit exceeds WAV frame capacity")
    if not 0 <= begin < end <= total:
        raise ValueError("speech does not fit inside the silence bounds")
    cuts = [(0, begin)]
    residuals = []
    estimates = [0]
    corrections = [0]
    for a in fit.get("anchors", []):
        index = a["word"]
        if index >= len(tokens):
            raise ValueError("anchor word outside transcript")
        token = tokens[index]
        src = round(rate * a.get("source", token["start"]))
        dst = round(rate * a["at"])
        if (src, dst) != cuts[0] or index:
            if not cuts[-1][0] < src < len(pcm) or not cuts[-1][1] < dst < end:
                raise ValueError("anchors must increase inside the source and target speech windows")
            cuts.append((src, dst))
        residuals.append(dict(word=index, text=token["text"], source_sample=src, sample=dst,
                              residual_ms=round(1000*(dst/rate-a["at"]), 6)))
        estimate = round(token["start"] * rate)
        if estimate <= estimates[-1] and index:
            raise ValueError("anchors need distinct aligned word starts")
        if estimate == 0:
            corrections[0] = src
        else:
            estimates.append(estimate)
            corrections.append(src)
    cuts.append((len(pcm), end))
    estimates.append(len(pcm))
    corrections.append(len(pcm))
    if not .5 <= len(pcm)/(end-begin) <= 2:
        raise ValueError("speech fit requires tempo outside 0.5–2")
    rendered = np.zeros((total, pcm.shape[1]), dtype=float)
    intervals = []
    for (s, a), (t, b) in zip(cuts, cuts[1:]):
        x, delta = _stretch(pcm[s:t].astype(float) / 32768, rate, b-a)
        # Only taper edited joins. Do not change samples for an identity fit.
        if t-s != b-a:
            n = min(len(x)//2, max(1, round(rate*.002)))
            if n:
                fade = np.linspace(0, 1, n)[:, None]
                x[:n] *= fade
                x[-n:] *= fade[::-1]
        rendered[a:b] = x
        intervals.append(dict(source=[s, t], output=[a, b], tempo=(t-s)/(b-a), stretch_excess_samples=delta))
    src, dst = zip(*cuts)
    for token in tokens:
        for k in ("start", "end"):
            corrected = np.interp(round(token[k]*rate), estimates, corrections)
            token[k] = round(float(np.interp(corrected, src, dst))/rate, 6)
    peak = float(np.max(np.abs(rendered)))
    if not peak:
        raise ValueError("silent fitted speech")
    gain = min(1., .9999 / peak)
    out = np.rint(rendered * gain * 32768).astype("<i2")
    with wave.open(str(output), "wb") as f:
        f.setparams((out.shape[1], 2, rate, 0, "NONE", ""))
        f.writeframes(out.tobytes())
    return dict(source_frames=len(pcm), frames=total, seconds=total/rate, gain=gain,
                requested_seconds=seconds, duration_residual_ms=round(1000*(total/rate-seconds), 6),
                anchors=residuals, intervals=intervals, sample_peak_dbfs=wavcheck._dbfs(peak*gain),
                rms_dbfs=wavcheck._dbfs(math.sqrt(float(np.mean(rendered**2)))*gain))
