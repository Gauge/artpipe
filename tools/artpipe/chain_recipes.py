"""Named workflow templates with ordinary step options and `@id` references."""
from pathlib import Path
import json
import re

from paths import code_root, contained

ROOM_TONE_WORDS = re.compile(r"\b(room[\s-]?tone|empty room|interior air|indoor air|hallway air|studio hum)\b", re.I)
WIND_WORDS = re.compile(r"\b(wind|breeze|gusts?|air[\s-]?flow|draft|draught)\b", re.I)
NON_AIRNOISE_BED = re.compile(r"\b(leaves?|trees?|forest|woods|rain|water|stream|river|ocean|waves?|sea|birds?|crickets?|"
                              r"insects?|fire|flames?|traffic|crowd|voices?|city|chimes?|bells?|grass|reeds|drips?|dripping|thunder|storm|"
                              r"machines?|engines?|music|footsteps|instruments?|people|chatter|murmurs?)\b", re.I)
# "No wind" asks for none, and "no birds" does not make a wind bed anything else.
DENIED = re.compile(r"\b(?:no|not|without|never)\b[^,.;!?]*", re.I)


FOLDER = Path("workflows/artpipe/chains")
REVIEW = "Review the delivered media and named hand-offs after running the job. See docs/artpipe/workflows/chains.md."
RECIPES = {p.stem: FOLDER / p.name for p in sorted((code_root / FOLDER).glob("*.json"))}


def read(goal):
    return json.loads(contained(code_root, RECIPES[goal]).read_text(encoding="utf-8"))


# The first edits in a recipe. Only publish keys already present on that step.
FIRST_OVERRIDES = {
    "chain_2d_character": {"picture": ("prompt",), "split": ("body",)},
    "chain_3d_character": {"picture": ("prompt",), "walk": ("library",)},
    "chain_game_pack": {"prop": ("prompt",), "effect": ("prompt", "seconds"),
                        "bed": ("prompt", "seconds"), "score": ("bpm",)},
    "chain_moving_picture": {"picture": ("prompt",), "drift": ("prompt",), "bed": ("prompt", "seconds")},
    "chain_talking_character": {"face": ("prompt",), "voice": ("text",)},
}


def first_overrides(goal):
    fields = FIRST_OVERRIDES.get(goal, {})
    return {step["id"]: {key: step[key] for key in fields[step["id"]] if key in step}
            for step in read(goal)["steps"] if step["id"] in fields}


def route(goal, known):
    import choice

    job = read(goal)
    missing = sorted({s["kind"] for s in job["steps"]} - known)
    brief = {"goal": goal, "seed": job["seed"]}
    pictures = {s["id"]: choice.middle(s["kind"], {"engine": "klein"}, size=False) for s in job["steps"] if choice.generates(s)}
    start = {}
    optional = ["seed", "overrides"]
    if goal == "chain_3d_character":
        brief["overrides"] = {"picture": {"prompt": job["steps"][0]["prompt"]}}
        start = {"start": "Describe an original character in overrides.picture.prompt. The first step generates the mesh input from words. Intake supplied identity references with ./art brief intake."}
    elif goal == "chain_2d_character":
        brief["overrides"] = {"picture": {"prompt": job["steps"][0]["prompt"]}}
        start = {"start": "Change the character's words in overrides.picture.prompt and keep the sentences on view, stride and arms: a walk needs a figure seen from the side, and idle uses the same picture. "
                          "Only when the brief asks for a front view, write instead: Seen from the front, arms held diagonally away from the body, legs apart. The walk then steps in place. "
                          "For a robot set overrides.split.body to robot."}
    elif goal == "chain_moving_picture":
        brief["overrides"] = {s["id"]: {"prompt": s["prompt"]} for s in job["steps"] if "prompt" in s}
        start = {"start": "Set the scene, motion and sound in the picture, drift and bed prompts; calm scene, soft words in bed.prompt (gentle breeze, soft patter, distant rustle, never loud gusts) with bed.seconds at least as long as the film and ambience at -26 LUFS. Use ./art plan BRIEF --save take --brief, then ./art run take.",
                 "delivery": "@movie is the rendered MP4 with an ambience track."}
    elif goal == "chain_repair":
        start = {"input_hint": "Provide the $picture, its matching $mask, and a $recording. For a picture only, plan repaint followed by upscale."}
    elif goal == "chain_video":
        start = {"start": "Name objects, attachments, shadows or reflections in overrides.track.parts. Choose exactly what to remove in overrides.fill.parts when several tracks are present. Describe only the background in overrides.fill.prompt. "
                          "To add a different object after removal, set overrides.replace.prompt and describe the new object and its shadow.",
                 "delivery": "@fill is the removal, @replace is the optional addition, and @export is the final movie."}
    elif goal == "chain_music":
        start = {"start": "Choose one chord per bar first (one 1-bar section named after each chord), give lead, bass and accompaniment named General MIDI programs following those chords in music, write an urgent rhythmic ostinato on the same chords (plus optional drums: true) in tension, keep one common stem_gain (0.2) and cross-referenced audiopack pair gain capped at -1.0 dBTP, and check bar switches across every bar in tense_review.",
                 "delivery": "@calm_master/master.wav and @tense_master/master.wav share one common linear gain (tense at -16 LUFS, both <= -1.0 dBTP, verified at every bar switch); @calm/stems and @tense/stems are the bar-aligned stems."}
    elif goal == "chain_game_pack":
        optional.append("airnoise")
        start = {"start": "For wind or room tone, add airnoise=wind or airnoise=room to the brief. The ambience step becomes a CPU loop. "
                          "Omit overrides for bed and loop1–4, "
                          "and omit overrides.ambience.prompt. Set loop length with overrides.ambience.seconds. For generated ambience, "
                          "omit airnoise and use overrides.bed.prompt. Keep default music unless you supply symbolic instruments and sections.",
                 "delivery": "Bundle sprite, effect, ambience, music and mix with ./art bundle RUN sprite effect ambience music mix."}
    for name, fields in pictures.items():       # a recipe has its own picture size
        brief.setdefault("overrides", {}).setdefault(name, {}).update(fields)
    return {
        "ok": True, "goal": goal,
        "review": REVIEW, "steps": [s["kind"] for s in job["steps"]],
        "description": job["description"], "brief": brief, **start,
        "optional": optional,
        "overrides": {**{s["id"]: s["kind"] for s in job["steps"]},
                      **({"replace": "videofill"} if goal == "chain_video" else {})},
        "recipe": RECIPES[goal].as_posix(), "missing_kinds": missing,
        "guides": ["docs/artpipe/workflows/chains.md"],
    }


def repair_mask_warning(step, resolve):
    """Flag high-contrast detail in the first few pixels of a mask's blend margin."""
    try:
        import numpy as np
        from PIL import Image, ImageFilter
    except ImportError:
        return "Mask rim not checked. Install Pillow and NumPy for this check."

    try:
        with Image.open(resolve(step["mask"])) as src:
            mask = src.convert("L").point(lambda value: 255 if value >= 128 else 0)
        bounds = mask.getbbox()
        if not bounds:
            return
        with Image.open(resolve(step["input"])) as src:
            if src.size != mask.size:
                return
            left, top, right, bottom = bounds
            crop = (max(0, left - 4), max(0, top - 4), min(src.width, right + 4), min(src.height, bottom + 4))
            image = src.crop(crop).convert("RGB")
        mask = mask.crop(crop)
    except (OSError, ValueError):
        return

    rim = min(3, step.get("feather") or 3)
    if max(image.size) > 1600:
        shrink = 1600 / max(image.size)
        size = tuple(max(1, round(n * shrink)) for n in image.size)
        image = image.resize(size, Image.Resampling.LANCZOS)
        mask = mask.resize(size, Image.Resampling.NEAREST)
        rim = max(1, round(rim * shrink))
    background = image.filter(ImageFilter.MedianFilter(9))
    contrast = (np.abs(np.asarray(image, dtype=np.int16) - np.asarray(background, dtype=np.int16)).max(axis=2) >= 48)
    selected = contrast & (np.asarray(mask) == 255)
    margin = np.asarray(mask.filter(ImageFilter.MinFilter(2 * rim + 1))) == 0
    exposed = int(np.count_nonzero(selected & margin))
    if exposed >= 5 and exposed >= 0.1 * np.count_nonzero(selected):
        return "Picture repair: high-contrast detail reaches the mask rim. Check that the mask includes the damage and a few pixels for the soft blend."


def _video_edits(steps, overrides):
    stages = {step["id"]: step for step in steps}
    track = stages["track"]
    fill = stages["fill"]
    parts = track.get("parts")
    if isinstance(parts, dict) and parts:
        parts = dict(parts)
        parts.setdefault("shadow", "the full contact and cast shadow next to the moving subject")
        track["parts"] = parts
    fill_options = overrides.get("fill", {})
    use_tracks = fill["mask_input"] == "@track/tracks.json"
    explicit = {"part", "parts"} & fill_options.keys()
    if explicit == {"part"} or (not explicit and not use_tracks):
        fill.pop("parts", None)
    elif not explicit and any(name not in (parts or ()) for name in fill["parts"]):
        names = [name for name in parts or () if name != "shadow"]
        if len(names) == 1:
            fill["parts"] = [names[0], "shadow"]
        else:
            if not names:
                raise ValueError("Name a subject in overrides.track.parts, or select an explicit removal mask")
            example = json.dumps({"overrides": {"fill": {"parts": [names[0], "shadow"]}}})
            raise ValueError(f"Choose which of {json.dumps(names)} to remove in overrides.fill.parts. Example: {example}")
    if "replace" not in overrides:
        return
    options = overrides["replace"]
    if not isinstance(options, dict) or options.keys() & {"id", "kind", "input"}:
        raise ValueError("replace needs an options object whose input comes from fill")
    if not isinstance(options.get("prompt"), str) or not options["prompt"].strip():
        raise ValueError("replace needs a prompt describing the new object")
    if options.get("reuse_background") or options.get("engine") == "cpu":
        raise ValueError("replace generates a new object. Use engine=auto and reuse_background=false in this step")
    placement = {}
    if not {"part", "parts"} & options.keys() and options.get("mask_input", "@track/tracks.json") == "@track/tracks.json":
        names = _video_part_names(fill) if use_tracks else (parts or ())
        subjects = [name for name in names if name != "shadow"]
        if len(subjects) > 1:
            example = json.dumps({"overrides": {"replace": {"part": subjects[0], "prompt": options["prompt"]}}})
            raise ValueError(f"Choose which of {json.dumps(subjects)} to replace in overrides.replace.part. Example: {example}")
        if not subjects:
            raise ValueError("replace needs a tracked subject or its own placement mask")
        placement["part"] = subjects[0]
    replacement = {"id": "replace", "kind": "videofill", "input": "@fill/frames.json",
                   "mask_input": "@track/tracks.json", "grow": 12, "reuse_background": False,
                   **placement, **options}
    steps.insert(steps.index(fill) + 1, replacement)
    if "input" not in overrides.get("large", {}):
        stages["large"]["input"] = "@replace/frames.json"


def _video_part_names(step):
    return step.get("parts") or ([step["part"]] if step.get("part") else [])


def video_selection_notes(steps):
    stages = {step["id"]: step for step in steps}
    track, fill = stages.get("track", {}), stages.get("fill", {})
    if fill.get("mask_input") != "@track/tracks.json":
        return []
    selected = _video_part_names(fill)
    kept = [name for name in track.get("parts", {}) if name not in selected]
    notes = [f"fill: Removes tracked parts {json.dumps(selected)}."]
    if kept:
        notes.append(f"fill: Tracks {json.dumps(kept)} are followed but stay in the clip. "
                     "Choose another selection with overrides.fill.parts.")
    return notes


def game_pack_airnoise_notes(steps):
    """Warn when chain_game_pack asks the sound model for wind or room tone instead of airnoise."""
    stages = {step["id"]: step for step in steps}
    ambience = stages.get("ambience", {})
    if ambience.get("kind") == "airnoise":
        return []
    prompts = [str(stages.get(sid, {}).get("prompt", "")).strip() for sid in ("bed", "ambience")]
    prompts = [p for p in (DENIED.sub(" ", p) for p in prompts) if p.strip() and not NON_AIRNOISE_BED.search(p)]
    if any(ROOM_TONE_WORDS.search(p) for p in prompts):
        return ['bed: Room tone should use airnoise="room" on the chain_game_pack brief instead of the sound model '
                '(omit bed/loop1-4 and ambience.prompt overrides).']
    if any(WIND_WORDS.search(p) for p in prompts):
        return ['bed: Wind ambience should use airnoise="wind" on the chain_game_pack brief instead of the sound model '
                '(omit bed/loop1-4 and ambience.prompt overrides).']
    return []


def expand(brief, known):
    import choice

    goal = brief["goal"]
    allowed = {"goal", "seed", "overrides"}
    if goal == "chain_game_pack":
        allowed.add("airnoise")
    if extra := brief.keys() - allowed:
        raise ValueError(f"Unexpected {goal} fields: {sorted(extra)}. Use overrides keyed by step ID.")
    job = read(goal)
    if "airnoise" in brief:
        sound = brief["airnoise"]
        if sound not in ("wind", "room"):
            raise ValueError("airnoise must be wind or room")
        replaced = {"bed", "loop1", "loop2", "loop3", "loop4"}
        overrides = brief.get("overrides", {})
        if isinstance(overrides, dict):
            if conflict := replaced & overrides.keys():
                raise ValueError(f"airnoise replaces {sorted(conflict)}. Remove those overrides or omit airnoise.")
            options = overrides.get("ambience", {})
            if isinstance(options, dict) and options.keys() & {"sound", "prompt"}:
                raise ValueError("airnoise sets the ambience sound and takes no prompt. Remove the conflicting override.")
        job["steps"] = [dict(id="ambience", kind="airnoise", sound=sound) if s["id"] == "ambience" else s
                        for s in job["steps"] if s["id"] not in replaced]
    if missing := sorted({s["kind"] for s in job["steps"]} - known):
        raise ValueError(f"{goal} needs capabilities from the integration branch: {', '.join(missing)}")
    overrides = brief.get("overrides", {})
    ids = {s["id"] for s in job["steps"]}
    if goal == "chain_video":
        ids.add("replace")
    if not isinstance(overrides, dict) or overrides.keys() - ids:
        raise ValueError(f"Use {goal} overrides keyed by step ID ({', '.join(sorted(ids))})")
    for index, step in enumerate(job["steps"]):
        options = overrides.get(step["id"], {})
        if not isinstance(options, dict) or options.keys() & {"id", "kind"}:
            raise ValueError(f"{step['id']} overrides need an object without id or kind")
        # The recipe file is a job that names its model. A brief leaves that choice to the caller.
        if choice.generates(step) and not choice.named(options):
            step = {key: value for key, value in step.items() if key not in choice.NAMES}
        step.update(options)
        job["steps"][index] = step
    if goal == "chain_video":
        _video_edits(job["steps"], overrides)
    elif goal == "chain_moving_picture" and "seconds" not in overrides.get("ambience", {}):
        stages = {step["id"]: step for step in job["steps"]}
        drift, movie = stages["drift"], stages["movie"]
        fps = movie.get("fps") if movie.get("fps") is not None else drift.get("fps")
        frames = drift.get("frames")
        if (movie.get("input") in ("@drift", "@drift/frames.json", "@drift/frames")
                and movie.get("audio") == "@ambience" and type(frames) is int and frames > 1
                and type(fps) in (int, float) and fps > 0):
            stages["ambience"]["seconds"] = (frames - int(bool(drift.get("loop")))) / fps
    job["seed"] = brief.get("seed", job["seed"])
    return job
