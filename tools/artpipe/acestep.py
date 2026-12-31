"""ACE-Step 1.5 options and native Base, Turbo and XL graphs. Planning requires only stdlib."""
import math
import os
import wave

import model_profiles as profiles
from model_records import component_filename, components, graph_defaults, shipped
import music_tempo

ENGINES = ("acestep_base", "acestep_xl", "acestep", "acestep_turbo")
EDIT_ENGINES = ("acestep_base", "acestep", "acestep_turbo")
# Licence and memory. What each is good for, its quality and time are in workflows/artpipe/ways/music.json.
ENGINE_CHOICES = {
    "acestep_base": {
        "license": "Apache-2.0 (commercial unconditional)",
        "vram_mib": 10040,
    },
    "acestep_xl": {
        "license": "Apache-2.0 (commercial unconditional)",
        "vram_mib": 13800,  # peak on a 16 GiB card, which ComfyUI fills by offloading; no smaller card was tried
        "ram_mib": 22000,   # peak of the ComfyUI process over eight 30 s pieces: 21931
    },
    "acestep": {
        "license": "Apache-2.0 (commercial unconditional)",
        "vram_mib": 10035,
    },
    "stable_audio": {
        "license": "Stable Audio Community (<$1M/yr revenue limit) + Gemma Terms",
        "vram_mib": 5662,
    },
    "symbolic": {
        "license": "MIT + BSD-2-Clause (commercial unconditional)",
        "vram_mib": 0,
    },
}

FIELDS = "tags style lyrics bpm key beats_per_bar language mode input region stems device instruction take_select"
MODES = ("generate", "repaint", "extend", "stems")
TAKE_SELECTS = ("full", "single")
REPAINT_INSTRUCTION = "Repaint the mask area based on the given conditions:"
STEM_INSTRUCTION = "Generate the {track} track based on the audio context:"
TRACKS = ("woodwinds brass fx synth strings percussion keyboard guitar bass drums "
          "backing_vocals vocals").split()
LANGUAGES = ("ar az bg bn ca cs da de el en es fa fi fr he hi hr ht hu id is it ja ko la lt "
             "ms ne nl no pa pl pt ro ru sa sk sr sv sw ta te th tl tr uk ur vi yue zh unknown").split()
KEYS = {f"{root} {quality}" for root in "C C# Db D D# Eb E F F# Gb G G# Ab A A# Bb B".split()
        for quality in ("major", "minor")}
# The root names ACE-Step writes in its own plans: sharps as ASCII, flats only as U+266D.
# It gives an ASCII "Eb" no probability, and takes asked for that way missed almost every flat key.
MODEL_ROOTS = {1: "C#", 3: "E\u266d", 6: "F#", 8: "A\u266d", 10: "B\u266d"}
DEFAULTS = {"mode": "generate", "seconds": 24, "seed": 42, "bpm": 120, "key": "C major",
            "beats_per_bar": 4, "loop": False, "lyrics": "[Instrumental]",
            "language": "unknown (en when lyrics supplied)", "device": "auto", "take_select": "full",
            "instruction": {"repaint": REPAINT_INSTRUCTION, "extend": REPAINT_INSTRUCTION, "stems": STEM_INSTRUCTION}}
RATE = 48000
HOP = 1920


def alternative(job, total_vram_mib, ram_mib):
    """What plan and doctor say about acestep_xl when a step that it could make uses acestep_base. Nothing switches."""
    import ways
    if (job["kind"] not in ("music", "audio") or profiles.resolved_audio_engine(job) != "acestep_base"
            or edit_mode(job) != "generate"):
        return None
    vram, ram = (ENGINE_CHOICES["acestep_xl"][key] for key in ("vram_mib", "ram_mib"))
    way = next(row for row in ways.table("music") if row.get("set") == {"engine": "acestep_xl"})
    return {"engine": "acestep_xl", "vram_mib": vram, "ram_mib": ram,       # an unknown size counts as too small
            "fits_this_machine": (total_vram_mib or 0) >= vram and (ram_mib or 0) >= ram,
            "good": way["good"], "weak": way["weak"], "time": way["time"]}


def is_ace(job):
    return profiles.resolved_audio_engine(job) in ENGINES


def edit_mode(job):
    mode = job.get("mode", "generate")
    return "generate" if mode == "music" and job.get("kind") in ("audio", "music") else mode


def describe():
    return {"defaults": DEFAULTS.copy(), "engines": list(ENGINES), "modes": list(MODES), "stems": TRACKS,
            "text": "one of prompt, tags or style", "bpm": [10, 300],
            "key": "root + major/minor", "beats_per_bar": [2, 3, 4, 6],
            "language": LANGUAGES, "seconds": [1, 180],
            "edit": "input WAV, region [start,end] seconds for repaint, total seconds for extend, optional instruction (engines acestep_base, acestep, acestep_turbo)",
            "device": ["auto", "cpu", "cuda", "cuda:N"]}


def worker_python(package):
    return package / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def caption(job):
    return next((job[field].strip() for field in ("prompt", "tags", "style")
                 if field in job and isinstance(job[field], str)), "")


def asked_metas(job):
    """Return explicit or inline-prompt requested BPM, key, beats_per_bar and non_tonal flag."""
    lyrics = job.get("lyrics", "") if isinstance(job.get("lyrics"), str) else ""
    parsed = music_tempo.parse_prompt_metas(caption(job), lyrics)
    bpm = job["bpm"] if "bpm" in job else parsed.get("bpm")
    key = job["key"] if "key" in job else (parsed.get("key") if parsed.get("key") in KEYS else None)
    meter = job["beats_per_bar"] if "beats_per_bar" in job else parsed.get("beats_per_bar")
    return {"bpm": bpm, "key": key, "beats_per_bar": meter,
            "non_tonal": bool(parsed.get("non_tonal")), "vocal": bool(parsed.get("vocal"))}


def weights(job, locks):
    """Resolve the four pinned split files for engine='acestep_xl'."""
    if profiles.resolved_audio_engine(job) != "acestep_xl":
        return []
    xl_map = shipped()["acestep_xl"]["graph_components"]
    comp_store = components()
    wanted = {comp_store[cid]["path"] for cid in xl_map.values()}
    rows = [row for row in locks if row["path"] in wanted]
    if len(rows) != len(wanted):
        raise ValueError("Missing locked acestep_xl component pin")
    return rows


def extra_nodes(job):
    nodes = ()
    if profiles.resolved_audio_engine(job) == "acestep_xl":
        nodes = ("UNETLoader", "DualCLIPLoader", "VAELoader")
    elif is_ace(job) and edit_mode(job) == "generate" and profiles.ace_parts(job):
        nodes = ("DualCLIPLoader", "VAELoader")
    if is_ace(job) and edit_mode(job) == "generate" and not model_key(asked_metas(job)["key"] or DEFAULTS["key"]).isascii():
        nodes += ("PrimitiveString", "ComfySwitchNode")
    return nodes


def validate(job):
    kind = job.get("kind", "music")
    eng = profiles.resolved_audio_engine(job)
    if eng not in ENGINES:
        if not job.get("prompt"):
            raise ValueError("Stable Audio needs a prompt")
        allowed_modes = ("sfx", "music") if kind == "audio" else (kind,)
        if "mode" in job and job["mode"] not in allowed_modes:
            raise ValueError(f"mode {job['mode']} requires engine acestep or kind audio")
        if "mode" in job and "model" in job and job["mode"] in ("sfx", "music") and job["model"] != job["mode"]:
            raise ValueError("mode and model disagree")
        extra = sorted((set(FIELDS.split()) - {"mode"}) & job.keys())
        if extra:
            raise ValueError(f"{extra} require engine acestep")
        return
    if kind == "sfx" or job.get("mode") == "sfx":
        raise ValueError("ACE-Step supports music modes only")
    text = [job[k] for k in ("prompt", "tags", "style") if k in job]
    if len(text) != 1 or not isinstance(text[0], str) or not text[0].strip():
        raise ValueError("provide exactly one of prompt, tags or style as nonempty text")
    if not isinstance(job.get("lyrics", ""), str):
        raise ValueError("lyrics must be text")
    migration = ""
    if (eng == "acestep_base" and job.get("prompt") and job.get("mode", "music") == "music"
            and not job.keys() & ({"engine", "model", "variant", *FIELDS.split()} - {"mode", "bpm", "beats_per_bar"})):
        migration = (". Artpipe 1.0 defaults to engine=acestep_base. "
                     "For a pre-1.0 score brief or music job, set engine=stable_audio in the original request.")
    bpm = job.get("bpm", DEFAULTS["bpm"])
    if type(bpm) is not int or not 10 <= bpm <= 300:
        raise ValueError("bpm must be an integer in 10..300" + migration)
    if "key" in job and (not isinstance(job["key"], str) or job["key"] not in KEYS):
        raise ValueError("key must be a note and major/minor, e.g. D minor or F# major")
    meter = job.get("beats_per_bar", 4)
    if type(meter) is not int or meter not in (2, 3, 4, 6):
        raise ValueError("beats_per_bar must be 2, 3, 4 or 6" + migration)
    if "language" in job and job["language"] not in LANGUAGES:
        raise ValueError("unsupported ACE-Step language code, see ./art describe audio")
    if "take_select" in job and job["take_select"] not in TAKE_SELECTS:
        raise ValueError(f"take_select must be one of {list(TAKE_SELECTS)}")
    mode = edit_mode(job)
    if mode not in MODES:
        raise ValueError(f"choose mode from {MODES}")
    if mode != "generate" and "take_select" in job:
        raise ValueError("take_select is only for generate mode")
    if eng == "acestep_xl" and mode != "generate":
        raise ValueError("acestep_xl supports generate mode only; use acestep_base or acestep for source edits")
    if "seconds" in job and not 1 <= job["seconds"] <= 180:
        raise ValueError("ACE-Step seconds must be in 1..180" + migration)
    if mode == "generate":
        if "input" in job or "device" in job or "instruction" in job:
            raise ValueError("input, device and instruction are only for ACE-Step source edits")
    else:
        if not job.get("input"):
            raise ValueError(f"{mode} needs input WAV")
        if job.get("loop"):
            raise ValueError("loop is only for generate, edits keep the source timeline")
        dev_opt = job.get("device", "auto")
        if dev_opt not in ("auto", "cpu", "cuda") and not (
            isinstance(dev_opt, str) and dev_opt.startswith("cuda:") and dev_opt[5:].isdigit()
        ):
            raise ValueError("choose device auto, cpu, cuda or cuda:N")
        if "instruction" in job and (not isinstance(job["instruction"], str) or not job["instruction"].strip()):
            raise ValueError("instruction must be nonempty text")
        if (mode == "extend") != ("seconds" in job):
            raise ValueError("extend needs total seconds, repaint and stems use the input length")
    if mode == "repaint":
        region = job.get("region")
        if (not isinstance(region, list) or len(region) != 2 or
                not all(type(t) in (int, float) and math.isfinite(t) for t in region) or
                not 0 <= region[0] < region[1] <= 180 or
                round(region[1] * RATE) - round(region[0] * RATE) < HOP):
            raise ValueError("repaint needs region [start, end] in seconds, at least 40 ms")
    elif "region" in job:
        raise ValueError("region is only for repaint")
    if mode == "stems":
        tracks = job.get("stems")
        if (not isinstance(tracks, list) or not tracks or any(t not in TRACKS for t in tracks)
                or len(set(tracks)) != len(tracks)):
            raise ValueError(f"stems needs a nonempty list of unique tracks from {TRACKS}")
        if job.get("lyrics", "").strip() and not {"vocals", "backing_vocals"}.intersection(tracks):
            raise ValueError("include a vocal stem to use lyrics")
    elif "stems" in job:
        raise ValueError("use mode stems to request layers")


def source_span(job, path):
    """Reject oversized or incompatible input before decoding or loading weights."""
    try:
        with wave.open(str(path), "rb") as wav:
            length = wav.getnframes()
            if (wav.getsampwidth() != 2 or wav.getnchannels() not in (1, 2) or
                    wav.getframerate() != RATE or not RATE <= length <= 180 * RATE):
                raise ValueError("ACE-Step needs 1..180 seconds of 48 kHz PCM16 mono or stereo WAV")
    except (wave.Error, EOFError) as exc:
        raise ValueError("ACE-Step needs a readable PCM16 WAV") from exc
    mode = edit_mode(job)
    if mode == "extend":
        end = round(job["seconds"] * RATE)
        if end - length < HOP:
            raise ValueError("extend seconds must exceed the input duration by at least 40 ms")
        return end, length, end
    if mode == "repaint":
        start, end = (round(t * RATE) for t in job["region"])
        if end > length:
            raise ValueError("repaint region exceeds the input duration")
        return length, start, end
    return length, 0, length


def model_key(key):
    """Spell a key the way the model writes it, e.g. Eb major or D# major as E\u266d major."""
    pc, mode = music_tempo.parse_key_str(key)
    root = "G#" if (pc, mode) == (8, "minor") else MODEL_ROOTS.get(pc, key.split()[0])
    return f"{root} {mode}"


def _spell_key(graph):
    """Pass a U+266D key around the encoder's fixed key list. Linked values are not checked against it."""
    inputs = graph["2"]["inputs"]
    key = model_key(inputs["keyscale"])
    if key.isascii():
        inputs["keyscale"] = key
    else:
        graph["20"] = {"class_type": "PrimitiveString", "inputs": {"value": key}}
        # The switch output matches any input type, a plain string output does not match a list input.
        graph["21"] = {"class_type": "ComfySwitchNode",
                       "inputs": {"switch": True, "on_false": ["20", 0], "on_true": ["20", 0]}}
        inputs["keyscale"] = ["21", 0]
    return graph


def conditions(job, seconds):
    lyrics = job.get("lyrics", "").strip()
    asked = asked_metas(job)
    has_sung = bool(lyrics) and not all(
        ln.strip().startswith("[") and ln.strip().endswith("]")
        for ln in lyrics.splitlines() if ln.strip()
    )
    bpm = int(round(asked["bpm"])) if asked["bpm"] is not None else DEFAULTS["bpm"]
    keyscale = asked["key"] or DEFAULTS["key"]
    meter = asked["beats_per_bar"] if asked["beats_per_bar"] in (2, 3, 4, 6) else DEFAULTS["beats_per_bar"]
    return dict(tags=caption(job), lyrics=lyrics or DEFAULTS["lyrics"],
                seed=job.get("seed", 42), bpm=bpm,
                duration=seconds, timesignature=str(meter),
                language=job.get("language", "en" if has_sung or lyrics else "unknown"),
                keyscale=keyscale)


def graph(job, seconds):
    return _spell_key(_native_graph(job, seconds))


def _native_graph(job, seconds):
    """Native ComfyUI graph for acestep_base (50-step Base), acestep / acestep_turbo (8-step AIO) and acestep_xl (8-step 4B XL)."""
    def node(cls, **inputs):
        return {"class_type": cls, "inputs": inputs}
    eng = profiles.resolved_audio_engine(job)
    params = conditions(job, seconds)
    if eng == "acestep_xl":
        xl_map = shipped()["acestep_xl"]["graph_components"]
        defaults = graph_defaults("acestep_xl")
        return {
            "1": node("UNETLoader", unet_name=component_filename(xl_map["denoiser"]), weight_dtype="default"),
            "9": node("DualCLIPLoader", clip_name1=component_filename(xl_map["clip_06b"]),
                      clip_name2=component_filename(xl_map["clip_4b"]), type="ace"),
            "10": node("VAELoader", vae_name=component_filename(xl_map["vae"])),
            "2": node("TextEncodeAceStepAudio1.5", clip=["9", 0], **params,
                      generate_audio_codes=True, cfg_scale=2.0, temperature=.85,
                      top_p=.9, top_k=0, min_p=0.0),
            "3": node("ConditioningZeroOut", conditioning=["2", 0]),
            "4": node("ModelSamplingAuraFlow", model=["1", 0], shift=defaults["shift"]),
            "5": node("EmptyAceStep1.5LatentAudio", seconds=seconds, batch_size=job.get("batch_size", 1)),
            "6": node("KSampler", model=["4", 0], positive=["2", 0], negative=["3", 0],
                      latent_image=["5", 0], steps=defaults["steps"], cfg=defaults["cfg"], sampler_name=defaults["sampler"],
                      scheduler=defaults["scheduler"], denoise=1.0, seed=params["seed"]),
            "7": node("VAEDecodeAudio", samples=["6", 0], vae=["10", 0]),
            "8": node("SaveAudio", audio=["7", 0], filename_prefix="artpipe/audio"),
        }
    files = profiles.files(job)
    if eng == "acestep_base":
        defaults = graph_defaults("acestep_base")
        if "checkpoint" in files:
            clip, vae = ["1", 1], ["1", 2]
            loaders = {"1": node("CheckpointLoaderSimple", ckpt_name=files["checkpoint"])}
        else:
            clip, vae = ["1", 0], ["10", 0]
            loaders = {"1": node("DualCLIPLoader", clip_name1=files["encoder"], clip_name2=files["language"], type="ace"),
                       "10": node("VAELoader", vae_name=files["vae"])}
        return {
            **loaders,
            "9": node("CheckpointLoaderSimple", ckpt_name=files["lego"]),
            "2": node("TextEncodeAceStepAudio1.5", clip=clip, **params,
                      generate_audio_codes=True, cfg_scale=2.0, temperature=.85,
                      top_p=.9, top_k=0, min_p=0.0),
            "3": node("ConditioningZeroOut", conditioning=["2", 0]),
            "4": node("ModelSamplingAuraFlow", model=["9", 0], shift=defaults["shift"]),
            "5": node("EmptyAceStep1.5LatentAudio", seconds=seconds, batch_size=job.get("batch_size", 1)),
            "6": node("KSampler", model=["4", 0], positive=["2", 0], negative=["3", 0],
                      latent_image=["5", 0], steps=defaults["steps"], cfg=defaults["cfg"], sampler_name=defaults["sampler"],
                      scheduler=defaults["scheduler"], denoise=1.0, seed=params["seed"]),
            "7": node("VAEDecodeAudio", samples=["6", 0], vae=vae),
            "8": node("SaveAudio", audio=["7", 0], filename_prefix="artpipe/audio"),
        }
    defaults = graph_defaults("acestep")
    return {
        "1": node("CheckpointLoaderSimple", ckpt_name=files["checkpoint"]),
        "2": node("TextEncodeAceStepAudio1.5", clip=["1", 1], **params,
                  generate_audio_codes=True, cfg_scale=2.0, temperature=.85,
                  top_p=.9, top_k=0, min_p=0.0),
        "3": node("ConditioningZeroOut", conditioning=["2", 0]),
        "4": node("ModelSamplingAuraFlow", model=["1", 0], shift=defaults["shift"]),
        "5": node("EmptyAceStep1.5LatentAudio", seconds=seconds, batch_size=job.get("batch_size", 1)),
        "6": node("KSampler", model=["4", 0], positive=["2", 0], negative=["3", 0],
                  latent_image=["5", 0], steps=defaults["steps"], cfg=defaults["cfg"], sampler_name=defaults["sampler"],
                  scheduler=defaults["scheduler"], denoise=1.0, seed=params["seed"]),
        "7": node("VAEDecodeAudio", samples=["6", 0], vae=["1", 2]),
        "8": node("SaveAudio", audio=["7", 0], filename_prefix="artpipe/audio"),
    }
