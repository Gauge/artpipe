"""Offline dialogue, Stable Audio 3 and ACE-Step 1.5. 48 kHz PCM delivery."""
import json
import math
import os
import sys
import re
import subprocess

from startup_env import REPORTING_OFF, disable_reporting
import step_measure
import tempfile
import wave
from pathlib import Path

import acestep
import audioloop
import capacity
import model_profiles as profiles
from model_records import graph_defaults
import music_ending
import music_tempo
import song_words
import wavcheck
from contract import VOICES
from paths import code_root as ROOT, contained, package_path, runtime_home

KOKORO = runtime_home / "models/voice/kokoro"
RATE = 48000


def _graph(job, seconds):
    if acestep.is_ace(job):
        return acestep.graph(job, seconds)
    prompt = job["prompt"].strip()
    if not prompt:
        raise ValueError("Audio needs a descriptive prompt")
    def node(cls, **inputs):
        return {"class_type": cls, "inputs": inputs}
    load = profiles.loader(job, node)
    defaults = graph_defaults("stable_audio")
    return {
        "1": load("checkpoint"),
        "2": load("encoder"),
        "3": node("CLIPTextEncode", clip=["2", 0], text=prompt),
        "4": node("CLIPTextEncode", clip=["2", 0], text=""),
        "5": node("EmptyLatentAudio", seconds=seconds, batch_size=job.get("batch_size", 1)),
        "6": node("KSampler", model=["1", 0], positive=["3", 0], negative=["4", 0],
                  latent_image=["5", 0], steps=int(job.get("steps", defaults["steps"])), cfg=defaults["cfg"],
                  sampler_name=defaults["sampler"], scheduler=defaults["scheduler"], denoise=1.0,
                  seed=int(job.get("seed", 42))),
        "7": node("VAEDecodeAudio", samples=["6", 0], vae=["1", 2]),
        "8": node("SaveAudio", audio=["7", 0], filename_prefix="artpipe/audio"),
    }


# Titles stand before a name, so a capital after them starts no sentence.
_TITLES = frozenset({
    "dr", "mr", "mrs", "ms", "mx", "prof", "st", "mt", "ft", "lt", "capt", "col", "gen", "sgt", "maj",
    "adm", "cmdr", "cpl", "pvt", "rev", "fr", "gov", "sen", "rep", "hon", "pres", "vs",
})
# These shorten a word only before a number: "No. 5", but "No. I won't."
_BEFORE_NUMBER = frozenset({
    "no", "nos", "fig", "figs", "vol", "vols", "ch", "pp", "sec", "approx", "est",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
})
# These can also end a sentence. The next word tells: a small letter or a number goes on.
_EITHER = frozenset({
    "sr", "jr", "etc", "eg", "ie", "cf", "al", "dept", "inc", "ltd", "co", "corp",
    "approx", "est", "mon", "tue", "tues", "wed", "thu", "thur", "thurs", "fri", "sat", "sun", "a.m", "p.m",
})
_LABEL_NOUN_RE = re.compile(
    r"\b(?:Plan|Option|Part|Section|Type|Class|Grade|Group|Item|Point|Step|Phase|Model|Exhibit|Appendix)\s+$"
)


def _is_nonterminal_dot(text: str, dot_start: int, dot_end: int) -> bool:
    if dot_end >= len(text):
        return False
    if dot_start > 0 and text[dot_start - 1].isdigit() and text[dot_end].isdigit():
        return True
    if text[dot_end].isalpha():
        return True
    prev = re.search(r"([A-Za-z][A-Za-z.]*)$", text[:dot_start])
    if not prev:
        return False
    token = prev.group(1)
    low = token.lower().rstrip(".")
    after = text[dot_end:].lstrip()[:1]
    if token == "v":
        return True
    if low in _TITLES:
        # "gen", "rep" or "col" in small letters can be an ordinary last word, "dr. Lee" is still a title.
        return token[0].isupper() or low in {"dr", "mr", "mrs", "ms", "prof", "st", "vs"}
    if low in _BEFORE_NUMBER and after.isdigit():
        return True
    if low in _EITHER:
        return after.islower() or after.isdigit()
    if re.fullmatch(r"(?:[A-Za-z]\.)+[A-Za-z]", token):
        return True
    if len(token) == 1 and token.isupper():
        rest = text[dot_end:].lstrip()
        if rest[:1].isupper() and not _LABEL_NOUN_RE.search(text[:prev.start()]):
            return True
    return False


def split_sentences(text: str) -> list[str]:
    sentences = []
    for line in re.split(r"\n+", text.strip()):
        line = line.strip()
        if not line:
            continue
        start = 0
        for match in re.finditer(r'''([.!?…]+)(["'”’»)“«]*)\s+''', line):
            if match.group(1) == "." and _is_nonterminal_dot(line, match.start(1), match.end(1)):
                continue
            if match.group(2) and line[match.end():match.end() + 1].islower():
                continue  # A quotation can end inside a sentence: “Run!” she shouted.
            seg = line[start:match.end(2)].strip()
            if seg:
                sentences.append(seg)
            start = match.end()
        tail = line[start:].strip()
        if tail:
            sentences.append(tail)
    return sentences


def _split_prosodic_clauses(text: str) -> list[str]:
    s = text.strip()
    groups = []
    start = 0
    for match in re.finditer(r"[,.!?;:…—]+", s):
        punct = match.group(0)
        p_start, p_end = match.start(), match.end()
        if punct in (".", ",", ":") and 0 < p_start and p_end < len(s) and s[p_start - 1].isdigit() and s[p_end].isdigit():
            continue
        if punct == "." and _is_nonterminal_dot(s, p_start, p_end):
            continue
        groups.append(s[start:p_start])
        groups.append(punct)
        start = p_end
    groups.append(s[start:])
    return groups


def _trim_speech_fragment(fragment, rate: int = 24000, db: float = -45.0, lead_ms: float = 45.0, tail_ms: float = 90.0):
    import numpy as np
    if len(fragment) == 0:
        return fragment
    peak = float(np.max(np.abs(fragment)))
    if peak <= 0.0:
        return fragment
    loud = np.flatnonzero(np.abs(fragment) >= peak * (10.0 ** (db / 20.0)))
    if len(loud) == 0:
        return fragment
    lead = round(rate * lead_ms / 1000.0)
    tail = round(rate * tail_ms / 1000.0)
    start = max(0, int(loud[0]) - lead)
    end = min(len(fragment), int(loud[-1]) + 1 + tail)
    out = fragment[start:end].copy()
    fade_in = min(len(out) // 4, round(rate * 0.003)) if start > 0 else 0
    fade_out = min(len(out) // 4, round(rate * 0.015)) if end < len(fragment) else 0
    if fade_in > 0:
        out[:fade_in] *= np.linspace(0.0, 1.0, fade_in, dtype=out.dtype)
    if fade_out > 0:
        out[-fade_out:] *= np.linspace(1.0, 0.0, fade_out, dtype=out.dtype)
    return out


def _phonemes(text, british):
    # Keep sentence punctuation, which eSpeak otherwise omits in IPA mode,
    # while leaving decimals, clock times, thousands commas and abbreviations intact.
    groups = _split_prosodic_clauses(text)
    parts = []
    for idx, phrase in enumerate(groups):
        if idx % 2:
            if parts:
                parts[-1] += phrase
        elif phrase.strip():
            output = subprocess.run(["espeak-ng", "--stdin", "-q", "--ipa", "-v",
                                     "en-gb" if british else "en-us"],
                                    input=phrase + "\n", capture_output=True, text=True, check=True)
            parts.append(" ".join(output.stdout.split()))
    phones = " ".join(parts)
    # eSpeak merges unstressed "I am" -> "aɪɐm" and "I'm" -> "aɪm" without stress
    # or spacing, which Kokoro otherwise pronounces as short-vowel "Em".
    phones = re.sub(r"\baɪɐm\b", "ˈaɪ am" if british else "ˈaɪ æm", phones)
    phones = re.sub(r"\baɪm\b", "ˈaɪm", phones)
    for original, replacement in (("tʃ", "ʧ"), ("dʒ", "ʤ"), ("aɪ", "I"),
                                  ("aʊ", "W"), ("eɪ", "A"), ("ɔɪ", "Y"),
                                  ("əʊ", "Q"), ("oʊ", "O"), ("ɜː", "ɜː" if british else "ɜɹ"),
                                  ("ɚ", "əɹ"), ("g", "ɡ")):
        phones = phones.replace(original, replacement)
    return phones if british else phones.replace("ː", "")


def _dialogue(job, dest):
    disable_reporting()
    import numpy as np
    from startup_env import load_onnxruntime
    ort = load_onnxruntime()
    ort.disable_telemetry_events()
    voice = job.get("voice", "af_heart")
    if voice not in VOICES:
        raise ValueError("Choose a voice from " + ", ".join(VOICES))
    text = job["text"].strip()
    if not re.search(r"[A-Za-z0-9]", text):
        raise ValueError("Kokoro needs English text")
    speed = float(job.get("speed", 1.0))
    if not 0.5 <= speed <= 2.0:
        raise ValueError("Use speed between 0.5 and 2")
    vocab = json.loads((KOKORO / "tokenizer.json").read_text())["model"]["vocab"]
    styles = np.fromfile(KOKORO / (voice + ".bin"), dtype=np.float32).reshape(-1, 256)
    cfg = ort.SessionOptions()
    cfg.intra_op_num_threads = capacity.threads(4)
    session = ort.InferenceSession(str(KOKORO / "model.onnx"), sess_options=cfg,
                                   providers=["CPUExecutionProvider"])
    audio, cues, elapsed = [], [], 0
    gap = round(24000 * 0.14)
    for sentence in split_sentences(text):
        if not sentence.strip():
            continue
        phones = _phonemes(sentence, voice.startswith("b"))
        tokens = [vocab[p] for p in phones if p in vocab]
        if not 0 < len(tokens) <= min(510, len(styles) - 1):
            raise ValueError("Use shorter English sentences, up to 510 phonemes each")
        data = {"input_ids": np.array([[0, *tokens, 0]], dtype=np.int64),
                "style": styles[len(tokens):len(tokens) + 1],
                "speed": np.array([speed], dtype=np.float32)}
        fragment = _trim_speech_fragment(session.run(None, data)[0].ravel(), rate=24000)
        cues.append({"text": sentence, "phonemes": phones,
                     "start": elapsed / 24000, "end": (elapsed + len(fragment)) / 24000})
        audio.extend((fragment, np.zeros(gap, dtype=np.float32)))
        elapsed += len(fragment) + gap
    (dest / "cues.json").write_text(json.dumps(cues, ensure_ascii=False, indent=2) + "\n")
    raw = np.concatenate(audio[:-1]).astype("<f4").tobytes()
    return _decode(["-f", "f32le", "-ar", "24000", "-ac", "1", "-i", "pipe:0"], 1, raw)


def _acting(job, dest, timeout=None, priority=0, *, addons=None):
    if not job["text"].strip():
        raise ValueError("Voice requires a line of dialogue")
    if "speed" in job:
        raise ValueError("For Qwen, describe speaking pace in instruction")
    if not (runtime_home / "models/voice/qwen/model.safetensors").is_file():
        raise FileNotFoundError("Qwen voice weights missing. See docs/artpipe/kinds/speech.md")
    home = contained(runtime_home, "data/artpipe/qwen")
    home.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONPATH=str(package_path(runtime_home, "voice")),
               ARTPIPE_GPU_PRIORITY=str(priority),
               ARTPIPE_HOME=str(runtime_home),
               HOME=str(home), NUMBA_CACHE_DIR=str(home / "numba"),
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", **REPORTING_OFF,
               HF_HUB_DISABLE_PROGRESS_BARS="1", TOKENIZERS_PARALLELISM="false",
               CUDA_CACHE_PATH=str(home / "cuda"),
               ARTPIPE_QWEN_THREADS=str(capacity.threads(8)))
    log = dest / "speech.log"
    with log.open("w") as stream:
        args = [sys.executable, "-B", str(ROOT / "tools/artpipe/qvoice.py"), str(dest)]
        if addons is not None:
            args.append(str(addons))
        worker = subprocess.run(
            args,
            env=step_measure.environment(env), input=json.dumps(job), text=True, stdout=stream,
            stderr=subprocess.STDOUT, timeout=7200 if addons is not None else timeout)
    if worker.returncode:
        raise RuntimeError(f"Speech worker exited {worker.returncode}. Inspect {log}. " +
                           log.read_text(errors="replace")[-650:])
    return _decode(["-i", str(dest / "take.wav")], 1)


def _highpass_detect(samples, sr=RATE, fc=40.0):
    """Zero-phase 4th-order high-pass envelope signal so sub-35 Hz VAE drift does not mask leading silence."""
    import numpy as np
    n = len(samples)
    nfft = 1 << (n - 1).bit_length()
    freqs = np.fft.rfftfreq(nfft, 1.0 / sr)
    with np.errstate(divide="ignore"):
        ratio = np.where(freqs > 0, fc / np.maximum(freqs, 1e-9), 1e9)
    gain = 1.0 / np.sqrt(1.0 + np.minimum(ratio, 1e4) ** 8)
    gain[0] = 0.0
    spec = np.fft.rfft(samples, n=nfft, axis=0)
    return np.fft.irfft(spec * gain[:, None], n=nfft, axis=0)[:n]


def trim_start(samples, lead_ms=8):
    """Cut leading silence of a one-shot while keeping a few ms before the true onset.

    Uses a 40 Hz detection high-pass, so infrasonic VAE drift counts as silence. The limits are fixed: read off the clip
    itself, a quiet creak that begins at once is its noise floor and would go. Real takes are silent below -57 dB of the
    peak; a louder start stays, even if it is only hiss. Never trims the tail."""
    import numpy as np
    if len(samples) < round(RATE * 0.05):
        return samples.copy(), 0
    hp = _highpass_detect(samples, RATE, fc=40.0)
    hp_pk = float(np.max(np.abs(hp)))
    if hp_pk < 1e-6:
        return samples.copy(), 0
    win = max(1, round(0.010 * RATE))
    hop = max(1, round(0.005 * RATE))
    if len(hp) <= win:
        return samples.copy(), 0
    nwin = (len(hp) - win) // hop + 1
    sq = np.max(hp ** 2, axis=1)
    csum = np.concatenate(([0.0], np.cumsum(sq, dtype=np.float64)))
    starts = np.arange(nwin) * hop
    w_rms = np.sqrt(np.maximum(0.0, (csum[starts + win] - csum[starts]) / win))
    w_db = 20.0 * np.log10(np.maximum(w_rms, 1e-12) / hp_pk)

    active_thr, quiet_return_thr = -58.0, -62.0

    onset_hop = None
    i = 0
    while i < nwin:
        if w_db[i] >= -34.0:
            onset_hop = i
            break
        if w_db[i] >= active_thr:
            j, gap, burst_peak = i, 0, float(w_db[i])
            while j < nwin:
                burst_peak = max(burst_peak, float(w_db[j]))
                if w_db[j] >= quiet_return_thr:
                    gap = 0
                else:
                    gap += 1
                    if gap >= 4:
                        break
                j += 1
            burst_end = max(i + 1, j - gap)
            burst_ms = (burst_end - i) * 5.0
            k = burst_end
            while k < nwin and w_db[k] < active_thr:
                k += 1
            dead_after_ms = (k - burst_end) * 5.0
            if burst_peak >= -34.0 or burst_ms >= 95.0 or dead_after_ms < 140.0 or k >= nwin:
                onset_hop = i
                break
            i = max(i + 1, k)
            continue
        i += 1

    if onset_hop is None:
        return samples.copy(), 0

    roll_in_thr = -64.0
    if onset_hop >= 8:
        init_floor = float(np.median(w_db[:min(6, onset_hop // 2)]))
        roll_in_thr = max(roll_in_thr, min(active_thr - 3.0, init_floor + 3.0))
    while onset_hop > 0 and w_db[onset_hop - 1] >= roll_in_thr:
        onset_hop -= 1

    coarse_idx = onset_hop * hop
    lo = max(0, coarse_idx - hop)
    hi = min(len(hp), coarse_idx + win)
    samp_thr = hp_pk * (10.0 ** ((roll_in_thr - 2.0) / 20.0))
    above = np.flatnonzero(np.max(np.abs(hp[lo:hi]), axis=1) >= samp_thr)
    exact_idx = lo + (int(above[0]) if len(above) else (coarse_idx - lo))
    cut_idx = max(0, exact_idx - round(RATE * lead_ms / 1000.0))
    if cut_idx < round(RATE * 0.015):
        return samples.copy(), 0
    out = samples[cut_idx:].copy()
    fade_in = min(len(out) // 4, round(RATE * 0.003))
    if fade_in > 0:
        out[:fade_in] *= np.linspace(0.0, 1.0, fade_in, dtype=out.dtype)[:, None]
    return out, int(cut_idx)


def trim(samples, db, lead_ms=5, tail_ms=40):
    """Drop leading and trailing audio quieter than db relative to the peak.

    Keeps a few ms before the onset and a short tail after the last audible
    sample, with short fades so the cut does not click."""
    import numpy as np
    level = np.max(np.abs(samples), axis=1)
    loud = np.flatnonzero(level >= level.max() * 10 ** (db / 20))
    start = max(0, int(loud[0]) - round(RATE * lead_ms / 1000))
    end = min(len(samples), int(loud[-1]) + 1 + round(RATE * tail_ms / 1000))
    out = samples[start:end].copy()
    fade_in = min(len(out) // 4, round(RATE * 0.002)) if start else 0
    fade_out = min(len(out) // 4, round(RATE * tail_ms / 1000)) if end < len(samples) else 0
    if fade_in:
        out[:fade_in] *= np.linspace(0, 1, fade_in)[:, None]
    if fade_out:
        out[-fade_out:] *= np.linspace(1, 0, fade_out)[:, None]
    return out, [start, end]


def _decode(args, channels, raw=None):
    import numpy as np
    result = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", *args, "-rematrix_maxval", "1.0",
                             "-ar", str(RATE), "-ac", str(channels), "-f", "f32le", "pipe:1"],
                            check=True, capture_output=True, input=raw)
    return np.frombuffer(result.stdout, "<f4").reshape(-1, channels).copy()


def _raw_audibility(samples):
    """Measure a decoded take before fades, pitch changes, looping or gain."""
    import numpy as np

    if len(samples) < 64 or not np.isfinite(samples).all():
        raise ValueError("Empty or non-finite audio render")
    # Small blocks reveal a quiet floor even when a transient sets the peak.
    width = min(round(.05 * RATE), len(samples))
    full = len(samples) // width
    frames = samples[:full * width].reshape(full, width, samples.shape[1])
    power = np.einsum("ijk,ijk->i", frames, frames, dtype=np.float64) / (width * samples.shape[1])
    tail = samples[full * width:]
    if len(tail):
        power = np.append(power, np.mean(np.square(tail, dtype=np.float64)))
    frame_sizes = np.full(len(power), width)
    if len(tail):
        frame_sizes[-1] = len(tail)
    peak = float(np.max(np.abs(samples)))
    overall = float(np.average(power, weights=frame_sizes))
    active = float(frame_sizes[power >= 10 ** (-50 / 10)].sum() / len(samples))

    def dbfs(power):
        return round(10 * math.log10(max(power, 1e-20)), 2)

    facts = {"peak_dbfs": dbfs(peak ** 2), "rms_dbfs": dbfs(overall),
             "active_share_above_minus_50_dbfs": round(active, 4), "silent": peak < 1e-4}
    if facts["silent"]:
        facts["reason"] = "below the sample peak floor"
    if facts["silent"] or overall >= 10 ** (-55 / 10) or peak >= 10 ** (-35 / 20) or active >= .10:
        return facts

    # Look for a low, diffuse floor over much of the take. A faint note or
    # coloured ambience can have the same absolute RMS without this floor.
    floor_power = float(np.quantile(power, .2))
    # Quiet notes or an effect can be well above the recording floor, even
    # if they occupy too little of the take to reach the absolute thresholds.
    if overall > floor_power * 10 ** (12 / 10):
        return facts
    floor = min(floor_power * 10 ** (.3), 10 ** (-59 / 10))
    low = np.flatnonzero((power[:full] <= floor) & (power[:full] > 1e-10))
    if len(low) < full / 3:
        return facts
    sample = low[np.linspace(0, len(low)-1, min(128, len(low)), dtype=int)]
    windows = frames[sample]
    centered = windows - windows.mean(axis=1, keepdims=True)
    spectrum = np.abs(np.fft.rfft(centered * np.hanning(width)[None, :, None], axis=1)) ** 2
    freqs = np.fft.rfftfreq(width, 1 / RATE)
    band = spectrum[:, (freqs >= 60) & (freqs <= 12000)].mean(axis=2)
    mean = band.mean(axis=1)
    flatness = np.exp(np.log(np.maximum(band, 1e-20)).mean(axis=1)) / np.maximum(mean, 1e-20)
    diffuse = (mean > 1e-20) & (flatness >= .12)
    noise_share = float(diffuse.mean() * len(low) * width / len(samples))
    facts["diffuse_floor_share"] = round(noise_share, 4)
    if noise_share >= 1 / 3:
        facts.update(silent=True, reason="mostly faint broadband noise")
    return facts


def _keep_faint(raw):
    """Let a take of faint noise pass where it can be what was asked for, or where refusing it would cost good takes beside it."""
    return {**raw, "silent": False, "nearly_silent": True} if "diffuse_floor_share" in raw else raw


def _silent_render(rejected):
    seeds = ", ".join(str(row["seed"]) for row in rejected if row["seed"] is not None)
    if len(rejected) > 1:
        return ValueError(f"Silent render. All {len(rejected)} takes were silent (seeds {seeds}). Try a different prompt or seed")
    named = f" at seed {seeds}" if seeds else ""
    return ValueError(f"Silent render{named}. Try a different prompt or seed")


def _export(samples, job, dest, length, blend, *, metadata=None, leaf=None, preserve=False, raw_take=None):
    import numpy as np
    if raw_take is None and not preserve:
        raw_take = _raw_audibility(samples)
    if raw_take is not None and raw_take["silent"]:
        raise _silent_render([{"seed": job.get("seed")}])
    if not np.isfinite(samples).all() or len(samples) < 64:
        raise ValueError("Empty or non-finite audio render")
    if len(samples) < length + blend:
        raise ValueError(f"Short render: {len(samples)/RATE:.3f} s, expected {(length+blend)/RATE:.3f} s")
    if blend:
        # Keep the legacy loop switch sample-exact, using the same seam search
        # and fold as a standalone loop with a requested duration.
        samples, loop = _loop_cut(samples, job, length, blend)
    elif not preserve:
        if length < 72:
            raise ValueError("Audio render is too short for the opening fade")
        for start, count in [(True, 72), (False, min(480, length // 4))]:
            fade = np.linspace(0, 1, count)[:, None]
            if start:
                samples[:count] *= fade
            else:
                samples[length-count:length] *= fade[::-1]
    samples = samples[:length]
    peak = float(np.max(np.abs(samples)))
    if peak < 1e-4:
        raise ValueError("Silent render. Try a different prompt or seed")
    trimmed = None
    trimmed_start = None
    if job.get("trim_start") and not blend and not preserve:
        samples, trimmed_start = trim_start(samples)
        length = len(samples)
        peak = float(np.max(np.abs(samples)))
        if peak < 1e-4:
            raise ValueError("Silent render. Try a different prompt or seed")
    elif job.get("trim_db") is not None and not blend and not preserve:
        samples, trimmed = trim(samples, job["trim_db"])
        length = len(samples)
        peak = float(np.max(np.abs(samples)))
        if peak < 1e-4:
            raise ValueError("Silent render. Try a different prompt or seed")
    if preserve:
        if peak >= 1:
            raise ValueError("Source edit contains full-scale audio")
        pcm = np.rint(samples * 32768).astype("<i2")
    else:
        samples *= 10 ** (-3 / 20) / peak
        pcm = np.rint(samples * 32767).astype("<i2")
    path = dest / (leaf or job["kind"] + ".wav")
    with wave.open(str(path), "wb") as out:
        out.setnchannels(pcm.shape[1])
        out.setsampwidth(2)
        out.setframerate(RATE)
        out.writeframes(pcm.tobytes())
    with wave.open(str(path), "rb") as out:
        frames = out.getnframes()
        data = np.frombuffer(out.readframes(frames), "<i2").astype(np.float32) / 32768
    rms = float(np.sqrt(np.mean(data ** 2)))
    peak = float(np.max(np.abs(data)))
    if frames != length or rms < 1e-5 or peak >= 0.9999:
        raise ValueError("Audio failed duration, silence or clipping checks")
    report = {"sample_rate": RATE, "frames": frames, "channels": pcm.shape[1],
              "seconds": frames / RATE, "sample_peak_dbfs": round(20 * math.log10(peak), 2),
              "rms_dbfs": round(20 * math.log10(rms), 2),
              "loop_samples": [0, frames] if blend else None, "crossfade_samples": blend}
    if blend:
        report.update({k: loop[k] for k in ("source_samples", "method", "crossfade_samples")})
    if trimmed:
        report["trimmed_samples"] = trimmed
    if trimmed_start is not None:
        report["trimmed_start_samples"] = trimmed_start
        report["trimmed_start_seconds"] = round(trimmed_start / RATE, 4)
    if not leaf:
        if raw_take is not None:
            report["raw_take"] = raw_take
        report.update(metadata or {})
        (dest / "audio.json").write_text(json.dumps(report, indent=2) + "\n")
    return path


def _ace_metadata(job, length):
    params = acestep.conditions(job, length / RATE)
    eng = profiles.resolved_audio_engine(job)
    return {"engine": eng, "mode": acestep.edit_mode(job), "seed": params["seed"],
            "bpm": params["bpm"], "key": params["keyscale"], "duration": length / RATE,
            "beats_per_bar": int(params["timesignature"]), "language": params["language"]}


def _ensure_nonsilent_tail(samples, length):
    """Ensure a one-shot music render cropped from a longer take does not end in dead air."""
    import numpy as np

    peak = float(np.max(np.abs(samples))) if len(samples) else 0.0
    if peak < 1e-4 or len(samples) <= 64:
        return samples
    win = max(1, round(0.02 * RATE))
    n_blocks = len(samples) // win
    if n_blocks < 8:
        return samples
    blocks = samples[: n_blocks * win].reshape(n_blocks, win, samples.shape[1])
    rms = np.sqrt(np.mean(blocks.astype(np.float64) ** 2, axis=(1, 2)))
    thresh = peak * (10.0 ** (-40.0 / 20.0))
    active = np.flatnonzero(rms >= thresh)
    if len(active) < 4:
        return samples
    act_start = max(0, int(active[0]) * win - round(0.015 * RATE))
    act_end = min(len(samples), (int(active[-1]) + 1) * win + round(0.02 * RATE))

    # Drop leading dead air (>120 ms) when extra pre-trim samples exist.
    if act_start > round(0.12 * RATE) and len(samples) > length:
        shift = min(act_start, len(samples) - length)
        samples = samples[shift:]
        act_end = max(0, act_end - shift)
        act_start = max(0, act_start - shift)

    tail_check = max(1, min(round(0.5 * RATE), length // 4))
    if len(samples) >= length:
        tail_rms = float(np.sqrt(np.mean(samples[length - tail_check : length].astype(np.float64) ** 2)))
        if tail_rms >= thresh:
            out = samples.copy()
            if len(samples) > length + round(0.05 * RATE):
                fade_n = min(round(0.12 * RATE), length // 8)
                if fade_n >= 8:
                    out[length - fade_n : length] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float32)[:, None]
            return out

    # The take wound down early inside `length`: extract the active span and seamlessly continue if needed.
    span = samples[act_start:act_end].copy()
    if len(span) >= length:
        out = span[:length].copy()
        fade_n = min(round(0.12 * RATE), length // 8)
        if fade_n >= 8:
            out[length - fade_n : length] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float32)[:, None]
        return out
    if len(span) >= max(round(0.8 * RATE), round(0.35 * length)):
        xf = min(round(0.12 * RATE), len(span) // 4)
        body_start = min(len(span) // 4, max(0, len(span) - xf * 3))
        body = span[body_start : max(body_start + xf * 2, len(span) - round(0.05 * RATE))]
        if len(body) > xf * 2 >= 8:
            out = span.copy()
            w = np.linspace(0.0, 1.0, xf, dtype=np.float32)[:, None]
            while len(out) < length + xf:
                chunk = body.copy()
                seam = out[-xf:] * (1.0 - w) + chunk[:xf] * w
                out = np.concatenate([out[:-xf], seam, chunk[xf:]], axis=0)
            out = out[:length].copy()
            fade_n = min(round(0.12 * RATE), length // 8)
            if fade_n >= 8:
                out[length - fade_n : length] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float32)[:, None]
            return out
    return samples


KEY_RETRY_SEED_OFFSET = 7919
MAX_KEY_EXTRA_SEEDS = 3
SONG_EXTRA_S = 4.0
TEMPO_TOLERANCE = 0.04
SHORT_LENGTH_TOLERANCE_S = 0.5


def _take_select_mode(job) -> str:
    """`full` judges key, tempo, length and words, `key` only a missed key, `single` draws once."""
    if "take_select" in job:
        return job["take_select"]
    return "full" if acestep.is_ace(job) and acestep.edit_mode(job) == "generate" else "key"


def key_takes(job):
    """How many takes a job may draw. Drums, noise and batches get one."""
    if profiles.audio_mode(job) != "music" or job.get("batch_size", 1) != 1:
        return 1
    if acestep.is_ace(job) and acestep.edit_mode(job) != "generate":
        return 1
    asked = acestep.asked_metas(job)
    if asked.get("non_tonal"):
        return 1
    take_select = _take_select_mode(job)
    if take_select == "single":
        return 1
    if take_select == "full" and acestep.is_ace(job):
        return 1 + MAX_KEY_EXTRA_SEEDS
    return 1 + MAX_KEY_EXTRA_SEEDS if asked["key"] else 1


def _full_take_tempo_status(samples, length: int, blend: int, asked: dict, shape: dict | None = None) -> tuple[bool, float, float | None]:
    """Measure shaped-take tempo against asked BPM (with half/double-time equivalence).
    Returns (in_tempo, relative_error, matched_bpm).
    """
    asked_bpm = asked.get("bpm")
    if not asked_bpm:
        return True, 0.0, None
    window = samples[: min(len(samples), length + blend)]
    if len(window) < round(1.5 * RATE):
        return True, 0.0, None
    if shape is not None and not shape.get("tempo_corrected") and isinstance(shape.get("tempo"), dict):
        est = shape["tempo"]
    else:
        est = music_tempo.estimate_bpm(window, RATE, expected_bpm=asked_bpm, beats_per_bar=asked.get("beats_per_bar"))
    bpm = est.get("pulse_bpm", 0.0)
    if est.get("confidence", 0.0) < 0.08 or bpm <= 0:
        return False, 1.0, None
    best_bpm = min((bpm * k for k in (1.0, 2.0, 0.5)), key=lambda cand: abs(cand - asked_bpm))
    err = abs(best_bpm - asked_bpm) / float(asked_bpm)
    return err <= TEMPO_TOLERANCE, round(err, 4), round(best_bpm, 2)


def _pick_full_take(takes: list[dict]) -> dict:
    """Choose the best take across words, key, length/ending, and tempo."""
    def _rank(t: dict) -> tuple:
        incomplete = len(t.get("missing_lines") or ()) + (1 if t.get("cut_line") else 0)
        return (
            not t["words_ok"],
            incomplete,
            t["score"][0],
            not t["good_length"],
            t["short"],
            t["score"][1],
            t["score"][2],
            t["score"][3],
            not t["in_tempo"],
            t["tempo_err"],
            -(t["words"] or 0),
            t["score"][4],
        )
    return min(takes, key=_rank)


def _take_ending_health(samples, length: int, blend: int = 0) -> dict:
    """Detect dead silence or an abrupt mid-phrase cutoff at `length` using 20 ms RMS envelope measures."""
    import numpy as np

    seg = samples[: min(len(samples), length)]
    peak = float(np.max(np.abs(seg))) if len(seg) else 0.0
    if peak < 1e-4 or len(seg) < round(0.5 * RATE):
        return {"dead_silence": True, "broken_ending": True, "cut_severity": 9.0}
    win = max(1, round(0.02 * RATE))
    nb = len(seg) // win
    if nb < 8:
        return {"dead_silence": False, "broken_ending": False, "cut_severity": 0.0}
    blks = seg[: nb * win].reshape(nb, win, samples.shape[1])
    b_rms = np.sqrt(np.mean(blks.astype(np.float64) ** 2, axis=(1, 2)))
    thresh = peak * (10.0 ** (-40.0 / 20.0))
    silent_ratio = float(np.mean(b_rms < thresh))
    act = np.flatnonzero(b_rms >= thresh)
    if len(act) < 4:
        return {"dead_silence": True, "broken_ending": True, "cut_severity": 9.0}
    lead_ms = int(act[0]) * 20
    dead_tail_ms = (nb - 1 - int(act[-1])) * 20
    max_gap = cur = 0
    for is_quiet in (b_rms[int(act[0]) : int(act[-1]) + 1] < thresh):
        cur = cur + 1 if is_quiet else 0
        if cur > max_gap:
            max_gap = cur
    gap_ms = max_gap * 20
    tail_check = max(1, min(round(0.5 * RATE), len(seg) // 4))
    tail_rms = float(np.sqrt(np.mean(seg[-tail_check:].astype(np.float64) ** 2)))
    dead_silence = bool(
        tail_rms < thresh or dead_tail_ms >= 400 or silent_ratio > 0.15 or gap_ms >= 600 or lead_ms >= 600
    )
    if blend or len(seg) < round(1.5 * RATE):
        return {"dead_silence": dead_silence, "broken_ending": False, "cut_severity": 0.0}

    body_end = max(round(0.6 * RATE), len(seg) - round(1.0 * RATE))
    body_rms = float(np.sqrt(np.mean(seg[round(0.3 * RATE) : body_end].astype(np.float64) ** 2)))
    pre_a = max(0, len(seg) - round(0.75 * RATE))
    pre_b = max(pre_a + 1, len(seg) - round(0.25 * RATE))
    pre_rms = float(np.sqrt(np.mean(seg[pre_a:pre_b].astype(np.float64) ** 2)))
    end_rms = float(np.sqrt(np.mean(seg[-round(0.22 * RATE) :].astype(np.float64) ** 2)))
    if len(samples) >= length + round(0.15 * RATE):
        post_slice = samples[length : min(len(samples), length + round(0.25 * RATE))]
        post_rms = float(np.sqrt(np.mean(post_slice.astype(np.float64) ** 2)))
    else:
        post_rms = end_rms
    last_n = min(len(b_rms) - 1, 15)
    diffs = np.maximum(0.0, np.diff(b_rms[-last_n - 1 :]))
    onset_jump = float(np.max(diffs)) / max(body_rms, 1e-9) if len(diffs) else 0.0
    end_over_body = end_rms / max(body_rms, 1e-9)
    post_over_body = post_rms / max(body_rms, 1e-9)
    surge = end_rms / max(pre_rms, 1e-9)
    broken_ending = bool(
        not dead_silence
        and end_over_body > 0.55
        and post_over_body > 0.45
        and (surge > 1.03 or onset_jump > 0.32)
    )
    cut_severity = round(end_over_body * max(surge, 0.5) + 0.5 * onset_jump, 3)
    return {"dead_silence": dead_silence, "broken_ending": broken_ending, "cut_severity": cut_severity}


def _candidate_take_score(plan: dict, est: dict, health: dict) -> tuple:
    """Rank candidate music takes primarily by key match, breaking ties by absence of dead silence / broken endings."""
    tonal = bool(est.get("tonal")) and est["confidence"] >= 0.15
    conf = float(est["confidence"]) if tonal else 0.0
    sev = round(health["cut_severity"], 2) if health["broken_ending"] else 0.0
    return (plan["rank"], health["dead_silence"], health["broken_ending"], sev, -round(conf, 3))


def _loop_cut(samples, job, length, blend):
    return audioloop.cut(samples, RATE, {"seconds": length / RATE, "crossfade_ms": 1000 * blend / RATE},
                         protect_intro=profiles.audio_mode(job) == "music")


def _delivered_key(samples, job, length, blend):
    """The key of the stretch that gets delivered. Retries, the shift and the report all judge by this."""
    asked = acestep.asked_metas(job)
    if asked.get("non_tonal"):
        return {"key": None, "confidence": 0.0}
    # The seam search can start a loop anywhere in the longer take.
    window = _loop_cut(samples, job, length, blend)[0] if blend else samples[:length]
    found = music_tempo.estimate_key(window, RATE, prefer_spelling=asked["key"])
    if not found.get("tonal") or found["confidence"] < 0.15:
        return {"key": None, "confidence": 0.0}
    return found


def _shape_music_take(samples, job, length, blend):
    """Correct the tempo and the ending, the steps that decide which stretch is delivered, then measure its key."""
    import numpy as np

    asked = acestep.asked_metas(job)
    asked_bpm = asked["bpm"]
    raw_tempo = music_tempo.estimate_bpm(samples, RATE, expected_bpm=asked_bpm, beats_per_bar=asked["beats_per_bar"])
    raw_bpm = raw_tempo["pulse_bpm"]
    tempo_corrected = False
    stretch_ratio = 1.0

    if (asked_bpm is not None and raw_tempo["confidence"] >= 0.25 and raw_bpm > 0
            and abs(raw_bpm - asked_bpm) / asked_bpm > 0.04):
        want_ratio = float(asked_bpm) / float(raw_bpm)
        if 0.60 <= want_ratio <= 1.75:
            min_needed = length + blend + 64
            max_safe_ratio = (len(samples) - 64) / max(1, min_needed)
            use_ratio = want_ratio
            if want_ratio > 1.0 and max_safe_ratio < want_ratio:
                use_ratio = max_safe_ratio if max_safe_ratio >= 1.05 else 1.0
            if abs(use_ratio - 1.0) > 0.02:
                stretched, applied = music_tempo.stretch_to_bpm(samples, RATE, raw_bpm, raw_bpm * use_ratio)
                if len(stretched) >= length + blend and np.isfinite(stretched).all():
                    samples = stretched
                    tempo_corrected = True
                    stretch_ratio = applied

    # Before any repair, which would hide what a better take should replace.
    health, ending = _take_ending_health(samples, length, blend), None
    if not blend and job.get("trim_db") is None and not job.get("trim_start"):
        if job.get("ending", "auto") == "cut":
            samples = _ensure_nonsilent_tail(samples, length)
        else:
            text = " ".join(str(job.get(k, "")) for k in ("prompt", "tags", "style"))
            tempo = raw_tempo["pulse_bpm"] * stretch_ratio if raw_tempo["confidence"] >= 0.25 else None
            if asked_bpm:
                # The pulse is often read at half or double speed, and sometimes wrongly.
                fits = [tempo * k for k in (1, 2, 0.5) if tempo and abs(tempo * k / asked_bpm - 1) < 0.06]
                tempo = fits[0] if fits else asked_bpm
            samples, ending = music_ending.finish(samples, length, RATE, bpm=tempo or None,
                                                  beats_per_bar=asked["beats_per_bar"] or 4,
                                                  sung=bool(asked.get("vocal")), prompt=text)
            short = len(samples) < length
            natural = ending["ending"] == "natural"
            health = {"dead_silence": bool(ending["holes"]) or short,
                      "broken_ending": health["broken_ending"] and not natural,
                      "cut_severity": 0.0 if natural else health["cut_severity"]}

    return samples, {"health": health, "ending": ending, "tempo": raw_tempo, "tempo_corrected": tempo_corrected, "stretch_ratio": stretch_ratio,
                     "key": _delivered_key(samples, job, length, blend)}


def _prepare_music_take(samples, job, length, blend, base_meta=None, *, shape=None,
                        raw_first_key=None, retry_seeds=None, takes_made=1, selected_seed=None):
    """Shape a take unless `shape` shows it already is, apply a <=2-semitone formant-preserving
    pitch shift when its key still misses, and build report metadata.
    """
    import numpy as np

    if not isinstance(samples, np.ndarray):
        return samples, base_meta, None

    eng = profiles.resolved_audio_engine(job)
    asked = acestep.asked_metas(job)
    asked_bpm = asked["bpm"]
    asked_key = asked["key"]
    asked_meter = asked["beats_per_bar"]
    non_tonal = bool(asked.get("non_tonal"))
    has_vocal = bool(asked.get("vocal"))
    orig_seed = int(job.get("seed", 42))
    chosen_seed = orig_seed if selected_seed is None else int(selected_seed)

    if shape is None:
        samples, shape = _shape_music_take(samples, job, length, blend)
    raw_tempo = shape["tempo"]
    raw_bpm = raw_tempo["pulse_bpm"]

    pitch_shift_st = 0
    unshifted_samples = None
    unshifted_key = None
    if non_tonal:
        raw_measured_key = None
    else:
        raw_measured_key = raw_first_key or shape["key"]["key"]
        if asked_key is not None and shape["key"]["key"]:
            plan = music_tempo.key_repair_plan(shape["key"]["key"], True, asked_key)
            shift = int(plan["shift_semitones"])
            if shift != 0:
                shift_span = len(samples) if blend else min(len(samples), length + 4096)
                shifted_head = music_tempo.pitch_shift_semitones(
                    samples[:shift_span], RATE, shift, preserve_formants=has_vocal
                )
                if len(shifted_head) >= min(shift_span, length + blend) and np.isfinite(shifted_head).all():
                    unshifted_samples = samples.copy()
                    unshifted_key = shape["key"]["key"]
                    if shift_span == len(samples) or len(shifted_head) != shift_span:
                        samples = shifted_head
                    else:
                        samples = np.concatenate([shifted_head, samples[shift_span:]], axis=0)
                    pitch_shift_st = shift

    window = samples[: min(len(samples), length + blend)]
    final_tempo = music_tempo.estimate_bpm(window, RATE, expected_bpm=asked_bpm, beats_per_bar=asked_meter)
    has_tempo = final_tempo["confidence"] >= 0.08 and final_tempo["pulse_bpm"] > 0

    warnings = []
    tried_seeds = list(retry_seeds or [])
    last_retry_seed = chosen_seed if chosen_seed != orig_seed else (tried_seeds[-1] if tried_seeds else None)
    if non_tonal:
        has_key = False
        measured_key = None
        key_conf = 0.0
        key_rel = "non_tonal"
        key_action = "none"
        key_corrected = False
    else:
        final_key = _delivered_key(samples, job, length, blend) if pitch_shift_st else shape["key"]
        measured_key = final_key["key"]
        key_conf = final_key["confidence"]
        has_key = measured_key is not None
        if has_key:
            key_rel = music_tempo.key_relation(measured_key, asked_key)
        else:
            key_rel = "miss" if asked_key else "unspecified"
        used_retry = chosen_seed != orig_seed
        if used_retry and pitch_shift_st != 0:
            key_action = "seed_retry+pitch_shift"
        elif used_retry:
            key_action = "seed_retry" if asked_key is None or key_rel in ("exact", "relative") else "seed_retry_uncorrected"
        elif pitch_shift_st != 0:
            key_action = "pitch_shift"
        elif tried_seeds and asked_key is not None and key_rel not in ("exact", "relative"):
            key_action = "uncorrected"
        else:
            key_action = "none"
        missed = not raw_first_key or music_tempo.key_relation(raw_first_key, asked_key) not in ("exact", "relative")
        key_corrected = bool((used_retry and missed or pitch_shift_st != 0) and key_rel in ("exact", "relative"))
        if asked_key is not None and key_rel not in ("exact", "relative"):
            warnings.append(
                f"Requested key {asked_key}, measured {measured_key or 'undetermined'} "
                f"(initial take: {raw_measured_key or 'undetermined'}, takes: {int(takes_made)}, action: {key_action})."
            )

    meta = dict(base_meta or {"engine": eng, "seed": chosen_seed})
    meta["seed"] = chosen_seed
    meta.update(
        engine=eng,
        asked_bpm=asked_bpm,
        measured_bpm=final_tempo["pulse_bpm"] if has_tempo else None,
        raw_measured_bpm=raw_bpm if (raw_tempo["confidence"] >= 0.08 and raw_bpm > 0) else None,
        tempo_confidence=final_tempo["confidence"],
        tempo_corrected=shape["tempo_corrected"],
        tempo_stretch_ratio=shape["stretch_ratio"],
        asked_key=asked_key,
        raw_measured_key=raw_measured_key,
        measured_key=measured_key,
        key_confidence=key_conf,
        key_relation=key_rel,
        non_tonal=non_tonal,
        key_corrected=key_corrected,
        key_action=key_action,
        key_takes_made=int(takes_made),
        key_retry_seeds=tried_seeds,
        key_retry_seed=last_retry_seed,
        key_pitch_shift_semitones=pitch_shift_st,
    )
    seconds = min(len(samples), length) / RATE
    if shape["ending"]:
        meta["ending"] = shape["ending"]
        if len(samples) < length:
            if "duration" in meta:
                meta["duration"] = seconds
            warnings.append(f"The music ends after {seconds:.1f} s of the {length / RATE:g} s asked. "
                            "Try another seed for the full length.")
        for at, lasts in shape["ending"]["holes"]:
            warnings.append(f"Silence of {lasts:.1f} s inside the piece at {at:.1f} s.")
    elif not blend and len(samples) < length - round(0.5 * RATE):
        if "duration" in meta:
            meta["duration"] = seconds
        warnings.append(f"The music ends after {seconds:.1f} s of the {length / RATE:g} s asked. "
                        "Try another seed for the full length.")
    if unshifted_samples is not None:
        meta["unshifted_file"] = "unshifted.wav"
        meta["unshifted_key"] = unshifted_key
    if warnings:
        meta["warnings"] = warnings
    return samples, meta, unshifted_samples


def _pretrim_extra_samples(job, length, blend):
    """Extra pre-trim samples for loop seam search, non-silent one-shot endings, and fast-BPM stretch headroom."""
    is_music = profiles.audio_mode(job) == "music"
    max_extra = max(0, round(180 * RATE) - length)
    if blend:
        extra = min(length, max_extra)
    elif is_music and acestep.is_ace(job):
        dur = length / RATE
        if (acestep.asked_metas(job)["vocal"] and job.get("ending", "auto") == "auto" and dur >= 8.0
                and profiles.resolved_audio_engine(job) in ("acestep_base", "acestep_xl")):
            # A song cannot be shortened inside. The words are paced to the length that was
            # asked for, so more than the usual early finish would cut them off.
            return min(round(SONG_EXTRA_S * RATE), max_extra)
        tail_s = min(max(dur * 0.5, 1.0), 6.0) if dur < 8.0 else max(6.0, dur * 0.35)
        extra = min(round(tail_s * RATE), max_extra)
    else:
        extra = 0
    if is_music:
        asked_bpm = acestep.asked_metas(job)["bpm"]
        if asked_bpm and asked_bpm > 105:
            stretch_need = round(length * min(1.80, asked_bpm / 96.0)) - length + round(2.0 * RATE)
            extra = min(max(extra, stretch_need + blend), max_extra)
        if (not blend and job.get("ending", "auto") == "auto"
                and profiles.resolved_audio_engine(job) in ("acestep_base", "acestep_xl")):
            # The early finish does not grow with the piece, and these two keep the tempo.
            extra = min(extra, round(10.0 * RATE))
    return extra


def _ace_worker(spec, source, work, log):
    python = acestep.worker_python(package_path(runtime_home, "acestep"))
    if not python.is_file():
        raise FileNotFoundError("Missing packages/acestep environment. See docs/artpipe/kinds/audio.md")
    source.astype("<f4").tofile(work / "source.f32")
    env = dict(os.environ, PYTHONPATH="", CUDA_CACHE_PATH=str(ROOT / "data/artpipe/cache/cuda"))
    with log.open("w") as stream:
        # The process waits for the shared lock and can render several layers
        # sequentially on CPU. A single wall deadline can kill a healthy edit.
        result = subprocess.run([str(python), "-B", "-s", str(ROOT / "tools/artpipe/ace_edit.py"), str(work)],
                                env=step_measure.environment(env), input=json.dumps(spec), text=True, stdout=stream,
                                stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"ACE-Step edit failed, see {log}. " + log.read_text(errors="replace")[-650:])
    return json.loads((work / "inference.json").read_text())


def _splice(source, generated, start, end):
    """Blend inside the edit only, keeping every other PCM sample unchanged."""
    import numpy as np
    out = np.zeros_like(generated)
    out[:len(source)] = source
    segment = generated[start:end]
    if _raw_audibility(segment)["silent"]:
        raise ValueError("Silent ACE-Step edit. Try a different prompt or seed")
    peak = np.max(np.abs(segment))
    segment *= 10 ** (-3 / 20) / peak
    fade = np.linspace(0, 1, min(960, len(segment) // 4))[:, None]
    if start == len(source):
        # Continue the last sample through the very start of an extension.
        out[start:start+len(fade)] = source[-1]
    segment[:len(fade)] = (1 - fade) * out[start:start+len(fade)] + fade * segment[:len(fade)]
    segment[-len(fade):] = fade * out[end-len(fade):end] + (1 - fade) * segment[-len(fade):]
    out[start:end] = segment
    return out


def _stem_collapse_warning(name: str, samples) -> str | None:
    """Flag ACE-Step Lego stems that collapse into latent-frame (25/12.5 Hz) buzz or ultrasonic static."""
    import numpy as np

    hop = acestep.HOP
    m = samples.astype(np.float64).mean(axis=1) if samples.ndim == 2 else samples.astype(np.float64)
    m0 = m - m.mean()
    tot = float(np.dot(m0, m0))
    if tot < 1e-9 or len(m0) < hop * 4:
        return None
    pwr = np.abs(np.fft.rfft(m0)) ** 2
    freqs = np.fft.rfftfreq(len(m0), 1.0 / RATE)
    p_sum = float(pwr.sum()) + 1e-18
    hf_share = float(pwr[freqs >= 14000.0].sum()) / p_sum
    pk_bin = int(np.argmax(pwr))
    top1_share = float(pwr[max(0, pk_bin - 2) : min(len(pwr), pk_bin + 3)].sum()) / p_sum
    ac1 = float(np.dot(m0[:-hop], m0[hop:])) / tot
    ac2 = float(np.dot(m0[: -2 * hop], m0[2 * hop :])) / tot
    if hf_share >= 0.45 or (top1_share < 0.75 and max(ac1, ac2) >= 0.72):
        return (
            f"stem_{name}.wav shows latent-rate buzz or high-frequency noise; "
            "mode='stems' requires full music audio rather than dry MIDI or pure-tone inputs."
        )
    return None


def _ace_edit(job, dest, resolve):
    import numpy as np
    path = resolve(job["input"])
    length, start, end = acestep.source_span(job, path)
    pcm, _ = wavcheck.read_wav16(path)
    source = pcm.astype(np.float32) / 32768
    if source.shape[1] == 1:
        source = source.repeat(2, axis=1)
    meta = _ace_metadata(job, length)
    seeds = {name: (meta["seed"] + i) % (2**63) for i, name in enumerate(job.get("stems", []))}
    spec = {"params": acestep.conditions(job, length / RATE), "weights": profiles.files(job),
            "stems": seeds, "span": [start, end], "length": length,
            "instruction": job.get("instruction"),
            "device": job.get("device", "auto"), "threads": capacity.threads(8)}
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        work = Path(tmp)
        meta.update(_ace_worker(spec, source, work, dest / "ace.log"))
        if seeds:
            mix = source.copy()
            meta.update(stems={}, stem_seeds=seeds)
            warnings = []
            for name in seeds:
                leaf = f"stem_{name}.wav"
                samples = np.fromfile(work / f"stem_{name}.f32", "<f4").reshape(-1, 2)
                if warn := _stem_collapse_warning(name, samples):
                    warnings.append(warn)
                raw = _keep_faint(_raw_audibility(samples))
                if raw["silent"]:
                    raise ValueError(f"Silent stem {name}. Try a different prompt or seed")
                if raw.get("nearly_silent"):
                    warnings.append(f"Stem {name} holds only faint noise. Listen to it before use.")
                layer = _export(samples, job, dest, length, 0, leaf=leaf, raw_take=raw)
                mix += wavcheck.read_wav16(layer)[0].astype(np.float32) / 32768
                meta["stems"][name] = leaf
            if warnings:
                meta["warnings"] = warnings
            return _export(mix, job, dest, length, 0, metadata=meta)
        generated = np.fromfile(work / "edit.f32", "<f4").reshape(-1, 2)
        if len(generated) != length:
            raise ValueError("Wrong ACE-Step edit length")
        meta["region_samples"] = [start, end]
        edited = _splice(source, generated, start, end)
        if song_words.asked(job):
            if unchecked := song_words.missing_note(job):
                meta["warnings"] = [*meta.get("warnings", ()), unchecked]
            else:
                try:
                    found = song_words.check_edit(source, edited, start, end, RATE, job)
                except Exception as exc:
                    meta["warnings"] = [*meta.get("warnings", ()),
                                        f"The words of this song were not checked: {type(exc).__name__}: {exc}"]
                else:
                    if found:
                        meta["words"], notes = song_words.report_edit(found, job["mode"])
                        if notes:
                            meta["warnings"] = [*meta.get("warnings", ()), *notes]
        return _export(edited, job, dest, length, 0, metadata=meta, preserve=True)


def sound(job: dict, dest: Path, resolve: callable, render: callable, *, timeout=None, priority=0) -> Path:
    kind = job["kind"]
    if kind == "voice":
        if job.get("loop"):
            raise ValueError("Dialogue does not support loops")
        engine = job.get("engine", "kokoro")
        if engine == "qwen":
            data = _acting(job, dest, timeout, priority)
        elif engine == "kokoro":
            if job.get("language", "English").lower() != "english" or job.get("instruction"):
                raise ValueError("Select engine qwen for non-English dialogue or acting instructions")
            data = _dialogue(job, dest)
        else:
            raise ValueError("Choose kokoro or qwen as the voice engine")
        return _export(data, job, dest, len(data), 0)
    if kind not in profiles.AUDIO:
        raise ValueError("Expected audio, music, sfx or voice")
    ace = acestep.is_ace(job)
    if ace and acestep.edit_mode(job) != "generate":
        return _ace_edit(job, dest, resolve)
    from contract import batch_dirs
    graph, length, blend = audio_graph(job)
    source = render(graph)
    base_meta = _ace_metadata(job, length) if ace else None
    is_music = profiles.audio_mode(job) == "music"
    batch_size = job.get("batch_size", 1)
    orig_seed = int(job.get("seed", 42))
    take_limit = key_takes(job)
    folders = list(batch_dirs(dest, batch_size))
    faint = []
    if is_music and batch_size > 1:
        measured = [_raw_audibility(_decode(["-i", str(source if folder == dest else folder / source.name)], 2)) for folder in folders]
        if all(raw["silent"] for raw in measured):
            raise ValueError(f"Silent render. All {batch_size} takes of the batch at seed {orig_seed} were silent. Try a different prompt or seed")
        faint = [number for number, raw in enumerate(measured, 1) if raw["silent"]]
    for folder in folders:
        take = source if folder == dest else folder / source.name
        data = _decode(["-i", str(take)], 2)
        raw_take = _raw_audibility(data)
        if not is_music or faint:       # faint rain or room tone is a sound effect; a batch keeps its audible songs
            raw_take = _keep_faint(raw_take)
        rejected = [{"seed": orig_seed, **raw_take}] if raw_take["silent"] else []
        if rejected and (take_limit == 1 or render is None):
            raise _silent_render(rejected)
        metadata = base_meta
        unshifted_data = None
        if is_music and data is not None:
            raw_first_key = shape = None
            retry_seeds = []
            lost = unchecked = None
            takes_made = 1
            takes = []
            wanted = song_words.asked(job) if ace else []
            if wanted and (unchecked := song_words.missing_note(job)):
                wanted = []

            def judged(samples, shape, seed, raw):
                """One take as it would be delivered: its key, its ending and, for a song, its words."""
                nonlocal wanted, unchecked
                heard = None
                unheard_lines = ()
                cut_line = None
                if wanted:
                    try:
                        checked = song_words.check(samples[:length], RATE, job)
                        heard = checked["words"]
                        unheard_lines = checked["missing_lines"]
                        cut_line = checked.get("cut_line")
                    except Exception as exc:       # the piece is drawn and paid for, so a failed check only gets told
                        wanted, unchecked = [], f"The words of this song were not checked: {type(exc).__name__}: {exc}"
                        for take in takes:
                            take["words"] = None
                            take.pop("missing_lines", None)
                            take.pop("cut_line", None)
                asked_meta = acestep.asked_metas(job)
                asked_key = None if asked_meta.get("non_tonal") else asked_meta["key"]
                plan = music_tempo.key_repair_plan(shape["key"]["key"], bool(shape["key"]["key"]), asked_key)
                in_tempo, tempo_err, shaped_bpm = _full_take_tempo_status(samples, length, blend, asked_meta, shape=shape)
                short = len(samples) < length - round(SHORT_LENGTH_TOLERANCE_S * RATE)
                # A bed that is cut or looped later is meant to be loud at its end.
                abrupt = shape["health"]["broken_ending"] and job.get("ending") != "cut"
                good_length = not short and not shape["health"]["dead_silence"] and not abrupt
                words_ok = (not wanted or heard is None or (
                    heard >= song_words.MOST * len(wanted) and not unheard_lines and cut_line is None
                ))
                row = {"seed": seed, "samples": samples, "shape": shape, "words": heard, "raw": raw,
                       "engine": profiles.resolved_audio_engine(job), "in_key": not plan["needs_retry"],
                       "in_tempo": in_tempo, "tempo_err": tempo_err, "shaped_bpm": shaped_bpm,
                       "short": short, "good_length": good_length, "words_ok": words_ok,
                       "score": _candidate_take_score(plan, shape["key"], shape["health"])}
                if heard is not None:
                    row["missing_lines"] = unheard_lines
                    row["cut_line"] = cut_line
                takes.append(row)
                if full_select:
                    return row["in_key"] and row["in_tempo"] and row["good_length"] and row["words_ok"]
                return (takes[-1]["in_key"] and not shape["health"]["dead_silence"]
                        and not song_words.lost(takes[-1], takes))

            selected_seed = orig_seed
            full_select = (_take_select_mode(job) == "full") and ace
            if take_limit > 1 and render is not None:
                done = False
                if not rejected:
                    data, shape = _shape_music_take(data, job, length, blend)
                    raw_first_key = shape["key"]["key"]
                    if raw_first_key or full_select:
                        done = judged(data, shape, orig_seed, raw_take)
                    else:
                        done = True
                for attempt in range(1, take_limit):
                    if done:
                        break
                    cand_seed = (orig_seed + attempt * KEY_RETRY_SEED_OFFSET) % (2**63)
                    retry_seeds.append(cand_seed)
                    cand_graph, _, _ = audio_graph(dict(job, seed=cand_seed))
                    try:
                        cand_source = render(cand_graph)
                    except RuntimeError as exc:
                        # Cancelled runs still stop, even if a usable take exists.
                        if " failed in " not in str(exc) or not takes:
                            raise
                        lost = f"Another take failed, so the best one so far was kept: {exc}"
                        break
                    if cand_source is None:
                        break
                    takes_made += 1
                    candidate = _decode(["-i", str(cand_source)], 2)
                    raw = _raw_audibility(candidate)
                    if raw["silent"]:
                        rejected.append({"seed": cand_seed, **raw})
                    else:
                        done = judged(*_shape_music_take(candidate, job, length, blend), cand_seed, raw)
                if takes:
                    best = _pick_full_take(takes) if full_select else song_words.pick(takes)
                    data, shape, selected_seed, raw_take = best["samples"], best["shape"], best["seed"], best["raw"]
                    if ace and selected_seed != orig_seed:
                        metadata = _ace_metadata(dict(job, seed=selected_seed), length)
                elif rejected:
                    raise _silent_render(rejected)
            if wanted and not takes:
                if shape is None:
                    data, shape = _shape_music_take(data, job, length, blend)
                judged(data, shape, orig_seed, raw_take)
            data, metadata, unshifted_data = _prepare_music_take(
                data, job, length, blend, base_meta=metadata, shape=shape,
                raw_first_key=raw_first_key, retry_seeds=retry_seeds,
                takes_made=takes_made, selected_seed=selected_seed,
            )
            told = [note for note in (lost, unchecked) if note]
            if full_select and take_limit == 1 and isinstance(metadata, dict):   # drums, noise or a batch
                metadata["take_select"] = "single"
                metadata["takes_tried"] = 1
            elif full_select and isinstance(metadata, dict):
                chosen_take = next((t for t in takes if t["seed"] == selected_seed), None)
                metadata["take_select"] = "full"
                metadata["takes_tried"] = takes_made
                metadata["takes_summary"] = [
                    {
                        "seed": t["seed"],
                        "key": t["shape"]["key"]["key"],
                        "in_key": t["in_key"],
                        "bpm": t["shaped_bpm"],
                        "in_tempo": t["in_tempo"],
                        "seconds": round(len(t["samples"]) / RATE, 2),
                        "good_length": t["good_length"],
                        "words": t["words"],
                        "words_ok": t["words_ok"],
                    }
                    for t in takes
                ]
                if chosen_take is not None:
                    asked_bpm = metadata.get("asked_bpm")
                    if asked_bpm and not chosen_take["in_tempo"]:
                        mbpm = metadata.get("measured_bpm")
                        mbpm_txt = f"{mbpm:.1f} BPM" if mbpm is not None else "undetermined"
                        told.append(f"Requested tempo {asked_bpm} BPM, measured {mbpm_txt} after {len(takes)} take(s).")
                    health, ending = chosen_take["shape"]["health"], chosen_take["shape"]["ending"]
                    if health["broken_ending"] and job.get("ending") != "cut":
                        told.append("The music was still loud at the requested length, so it fades out there." if ending
                                    else "The music ends abruptly at the requested length.")
                    if health["dead_silence"] and not ending and job.get("trim_db") is None and not job.get("trim_start"):
                        told.append("The music has a long silence inside or at its end.")
            elif job.get("take_select") == "single" and isinstance(metadata, dict):
                metadata["take_select"] = "single"
                metadata["takes_tried"] = 1
            if wanted and takes:
                chosen = next(t for t in takes if t["seed"] == selected_seed)
                metadata["words"], notes = song_words.report(chosen, takes, len(wanted), not metadata.get("asked_key")
                                                             or metadata["key_relation"] in ("exact", "relative"))
                told += notes
            if rejected:
                metadata["rejected_takes"] = rejected
                told.extend(f"Discarded silent take at seed {row['seed']} before normalization." for row in rejected)
            if faint and folder == dest:
                told.append(f"Takes {', '.join(map(str, faint))} of this batch of {batch_size} hold only faint noise. Do not use them.")
            if told:
                metadata["warnings"] = [*metadata.get("warnings", ()), *told]
        elif raw_take.get("nearly_silent"):
            metadata = {**(metadata or {}), "warnings": [
                f"The raw sound is only faint, even noise ({raw_take['rms_dbfs']} dBFS), made louder. Right for room tone or soft rain; "
                "otherwise try a different prompt or seed."]}
        frames = length
        if is_music and isinstance(metadata, dict) and metadata.get("ending"):
            frames = min(length, len(data))  # stated in audio.json
        if unshifted_data is not None:
            _export(unshifted_data, job, folder, frames, blend, leaf="unshifted.wav", raw_take=raw_take)
        path = _export(data, job, folder, frames, blend, metadata=metadata, raw_take=raw_take)
        if folder == dest:
            primary = path
    return primary


def audio_graph(job):
    seconds, length, blend = graph_length(job)
    return _graph(job, seconds), length, blend


def graph_length(job):
    """Include the tail and loop search in both the graph and its memory reservation."""
    duration = float(job.get("seconds", profiles.AUDIO_SECONDS[profiles.audio_mode(job)]))
    if not 0.05 <= duration <= 180:
        raise ValueError("Audio clips support 0.05 to 180 seconds")
    length = round(duration * RATE)
    blend = min(length // 4, round(RATE * audioloop.DEFAULTS["crossfade_ms"] / 1000)) if job.get("loop") else 0
    # ACE has a known 25 Hz latent clock. Round up only to the next complete
    # frame so an integer duration doesn't elicit an extra second of LM tokens.
    # Music renders extra tail samples before trimming so loops have a steady
    # seam window, one-shots do not end in dead air, and fast BPMs can stretch.
    extra = _pretrim_extra_samples(job, length, blend)
    if acestep.is_ace(job):
        seconds = math.ceil((length + max(blend, extra)) / acestep.HOP) * acestep.HOP / RATE
    else:
        margin = max(min(length // 4, RATE // 2) if blend else 0, extra)
        seconds = min(180.0, max(1, math.ceil(((length + margin) / RATE + .12) * 10) / 10))
    return seconds, length, blend
