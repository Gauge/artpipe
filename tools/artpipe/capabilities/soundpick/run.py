"""Choose the ambience take that sounds like its words and has none of the faults a listener rejected."""
import json
from pathlib import Path
import re
import shutil

import audioqa
import wavcheck
from .plan import MOSS_LICENCE

# What a sound model puts into quiet ambiences instead of what was asked. LEVEL holds the mean and spread of each
# group's similarity over 154 takes of night, forest, rain, wind and room, since every wording has a level of its own.
FAULTS = {
    "crackle": ("crackling campfire", "fire burning and popping", "vinyl record crackle"),
    "traffic": ("highway traffic", "engine running", "airplane cabin noise"),
    "water": ("shower running", "waterfall", "tap water running"),
    "voice": ("a person talking", "a person laughing", "a person coughing"),
    "hum": ("electrical hum", "refrigerator humming", "buzzing transformer"),
    "static": ("static noise", "tape hiss", "white noise"),
    "knock": ("footsteps", "clicking and handling objects", "microphone handling noise"),
}
LEVEL = {"crackle": (.1983, .1030), "traffic": (.0098, .0576), "water": (.0926, .0800), "voice": (-.0041, .0564),
         "hum": (.1682, .0748), "static": (.1996, .0816), "knock": (.0602, .0458)}
FIT_SPREAD = .09        # typical spread of the similarity to the scene's own words
BURST_BAND = 6000, 9000     # above crickets, where a crackle shows


def wanted(prompt):
    """The words up to the first negation: the model reads "no speech" as speech."""
    return re.split(r"(?:^|[,.;]?\s+)(?:no|not|without)\b", prompt.strip(), maxsplit=1, flags=re.I)[0]


def bursts(samples, rate):
    """Strongest crackle within 2 seconds: peakiness of 2 ms energy, about 1.2 for steady noise"""
    import numpy as np

    mono = np.asarray(samples, np.float64)
    mono = mono.mean(1) if mono.ndim == 2 else mono
    size, found = max(1, round(.002 * rate)), []
    for start in range(0, max(1, len(mono) - rate), rate):
        part = mono[start:start + 2 * rate]
        freq = np.fft.rfftfreq(len(part), 1 / rate)
        band = np.fft.rfft(part)
        band[(freq < BURST_BAND[0]) | (freq > BURST_BAND[1])] = 0
        wave = np.fft.irfft(band, len(part))
        energy = (wave[:len(wave) // size * size] ** 2).reshape(-1, size).mean(1)
        width = np.ones(min(501, len(energy)))
        around = np.convolve(energy, width, "same") / np.convolve(np.ones(len(energy)), width, "same")
        found.append(np.mean((energy / (around + 1e-15)) ** 2))
    return float(max(found))


def read(path):
    pcm, rate, bits = wavcheck.read_pcm(path)
    return pcm / float(1 << (bits - 1)), rate


def judge(fit, heard, burst, step):
    """One take's row. `heard` maps a fault to its mean similarity, and voice to the highest of any 10 seconds."""
    faults = {name: (value - LEVEL[name][0]) / LEVEL[name][1] for name, value in heard.items() if name not in step["allow"]}
    limits = {name: step["max_voice"] if name == "voice" else step["max_fault"] for name in faults}
    why = [f"sounds like {name}" for name in sorted(faults, key=faults.get, reverse=True) if faults[name] > limits[name]]
    if "crackle" not in step["allow"] and burst > step["max_burst"]:
        why.append("crackles")
    return {"good": not why, "why": why, "score": round(fit / FIT_SPREAD - max(faults.values(), default=0), 2),
            "fit": round(fit, 3), "bursts": round(burst, 2), "faults": {k: round(v, 2) for k, v in faults.items()}}


def judged(names, paths, step):
    import numpy as np

    clips = [read(path) for path in paths]
    query = wanted(step["prompt"])
    fault_words = [text for group in FAULTS.values() for text in group]
    words = ([query] if query else []) + fault_words
    heard, texts, _ = audioqa.clap_embeddings(clips, words, device=step["device"])
    if (len(heard) != len(clips) or texts.ndim != 2 or len(texts) != len(words)
            or not np.isfinite(texts).all() or not texts.any(axis=1).all()):
        raise ValueError("Invalid CLAP embeddings for the requested takes and words")
    rows = []
    offset = 1 if query else 0
    for name, clip, vectors in zip(names, clips, heard):
        if (vectors.ndim != 2 or not len(vectors) or vectors.shape[1] != texts.shape[1]
                or not np.isfinite(vectors).all() or not vectors.any(axis=1).all()):
            raise ValueError(f"Invalid CLAP embeddings for {name}")
        samples, rate = clip
        if len(samples) < max(1, round(.002 * rate)) or not samples.any():
            why = "is silent" if not samples.any() else "is too short for a 2 ms crackle check"
            rows.append({"take": name, "good": False, "why": [why]})
            continue
        near = vectors @ texts.T
        groups = near[:, offset:].reshape(len(near), len(FAULTS), -1).mean(2)
        level = dict(zip(FAULTS, map(float, groups.mean(0))))
        level["voice"] = float(groups[:, list(FAULTS).index("voice")].max())
        fit = float(near[:, 0].mean()) if query else 0.0
        rows.append({"take": name, **judge(fit, level, bursts(*clip), step)})
    return rows


def moss_take(step, index, like, dest):
    """A take of the second engine, cut like the first engine's loops"""
    import audioloop
    from capabilities.sfx_moss import run as moss
    from registry import PLUGINS

    samples, rate = like
    seconds = len(samples) / rate
    options = {name: rule.get("default") for name, rule in PLUGINS["sfx_moss"]["options"].items()}
    raw, loop = dest / f"moss/{index}/take", dest / f"moss/{index}/loop"
    raw.mkdir(parents=True)
    loop.mkdir()
    path = moss.run({**options, "prompt": step["prompt"], "seconds": min(30, seconds + 4), "seed": step["seed"] + index}, raw, None, None)
    return audioloop.audioloop(
        {"input": str(path), "mode": "ambience", "seconds": seconds, "crossfade_ms": 2000, "overlap": True, "highpass_hz": "auto",
         "target_lufs": audioqa.measure_loudness(samples, rate)["integrated_lufs"]}, loop, lambda ref: ref, None)


def run(step, dest, resolve, render):
    paths = [Path(resolve(ref)) for ref in step["takes"]]
    rows = judged(step["takes"], paths, step)
    note = ""
    if step["second_engine"] == "moss" and not any(row["good"] for row in rows):
        for index in range(len(step["takes"])):
            try:
                paths.append(moss_take(step, index, read(paths[0]), dest))
            except (FileNotFoundError, ValueError, RuntimeError) as exc:
                note = f" The second engine did not run: {exc}."
                break
            rows += judged([f"moss/{index}"], paths[-1:], step)
            if rows[-1]["good"]:
                break
    good = [i for i, row in enumerate(rows) if row["good"]]
    best = max(good, key=lambda i: rows[i]["score"]) if good else None
    report = {"words": wanted(step["prompt"]), "chosen": best, "takes": rows}
    if any("crackles" in row["why"] or "sounds like crackle" in row["why"] for row in rows):
        report["hint"] = ('Listen to the rejected takes. Only for wanted sounds such as drops of rain or a popping fire, '
                          'add "crackle" to `allow`. This skips both the burst and crackle checks and can hide damage.')
    (dest / "soundpick.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if best is None:
        heard = "; ".join(f"take {i + 1} {' and '.join(row['why'])}" for i, row in enumerate(rows))
        hint = report.get("hint", "If the sound belongs to the scene, name it in `allow`.")
        raise ValueError(f"No take is good enough: {heard}.{note} The finished steps are kept. For new takes: "
                         "./art recover MANIFEST --again STEP --seed N --save retry1, where STEP renders the takes, then "
                         f"./art run retry1. {hint} For wind and room tone use airnoise.")
    sidecar = paths[best].with_name("audio.json")

    if best >= len(step["takes"]):      # the sound comes from another model than the takes
        facts = json.loads(sidecar.read_text(encoding="utf-8-sig")) if sidecar.is_file() else {}
        (dest / "audio.json").write_text(json.dumps({**facts, "engine": "moss", **MOSS_LICENCE}, indent=2) + "\n", encoding="utf-8")
    elif sidecar.is_file():
        (dest / "audio.json").write_bytes(sidecar.read_bytes().removeprefix(b"\xef\xbb\xbf"))
    return shutil.copyfile(paths[best], dest / "take.wav")
