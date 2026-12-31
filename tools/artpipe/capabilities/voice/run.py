"""Delegate synthesis to Kokoro or Qwen and optionally fit the result."""
import json
import re

import sound
import speech_fit
import wavcheck


def run(step, dest, resolve, render, *, timeout=None, priority=0):
    replacements = step.get("pronunciations")
    job = step
    if replacements:
        terms = "|".join(re.escape(k) for k in sorted(replacements, key=len, reverse=True))
        spoken = re.sub(r"(?<!\w)(?:" + terms + r")(?!\w)", lambda m: replacements[m[0]], step["text"])
        job = dict(step, text=spoken)
    opts = dict(priority=priority, timeout=timeout) if priority or timeout is not None else {}
    path = sound.sound(job, dest, resolve, render, **opts)
    fitting = speech_fit.enabled(step)
    if not fitting and not replacements:
        return path
    cue_path = dest / "cues.json"
    cues = json.loads(cue_path.read_text())
    if replacements:
        original = sound.split_sentences(step["text"])
        if len(original) != len(cues):
            cues = [dict(start=cues[0]["start"], end=cues[-1]["end"], text=step["text"])]
        else:
            for cue, text in zip(cues, original):
                cue["text"] = text
    if fitting:
        from capabilities.transcriptalign.run import build_cues, choose_unit, energy_tokens, tokenize

        pcm, rate = wavcheck.read_wav16(path)
        unit = choose_unit(step["text"])
        aligned = []
        for cue in cues:
            tokens = tokenize(cue["text"], unit)
            a, b = (round(cue[k]*rate) for k in ("start", "end"))
            if not tokens or b <= a:
                raise ValueError("speech fit needs spoken words")
            local = energy_tokens(pcm[a:b], rate, tokens, (b-a)/rate)[0]
            for t in local:
                t.update(index=len(aligned), start=t["start"] + a/rate, end=t["end"] + a/rate)
                aligned.append(t)
        path.rename(dest / "original.wav")
        fit = speech_fit.render(step, resolve, pcm, rate, aligned, path)
        fit.update(tokens=aligned, timing="energy")
        cues = build_cues(aligned, unit, len(aligned), fit["seconds"])
        info = dest / "audio.json"
        report = json.loads(info.read_text())
        report.update({k: fit[k] for k in ("seconds", "frames", "sample_peak_dbfs", "rms_dbfs")}, fit=fit)
        info.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    cue_path.write_text(json.dumps(cues, indent=2, ensure_ascii=False) + "\n")
    return path
