"""Making a picture is a process the calling agent thinks through. This module informs, the agent decides.

It says what a finished step used, what to look at, which next steps this picture and its model allow and the ranges other people
use for them. It never recommends a step and never picks a strength. `PATH` is the guide every way into making pictures names first.

The stages are goals: `second_pass`, `enlarge` and `detail` expand into ordinary steps on any earlier picture. Model, LoRAs, words and
settings come from its record (own_model), so the caller names only what changes, and has to name how strong (`needed`).

What the agent saw is free text: the field `saw` of a step or brief, or `./art saw RUN/STEP TEXT`. It is kept in `looks.jsonl` in the
folder of the run whose picture was looked at. A picture without such a line is called a draft that nobody has looked at.
"""
from datetime import datetime, timezone
from functools import cache
import json
import re
import shlex

from paths import code_root

PATH = "docs/artpipe/workflows/how-a-picture-is-made.md"
LIMIT = 1500                # characters of the block in an answer
LOOKS = "looks.jsonl"
SAID = 2000                 # characters of one remark
PUBLIC = code_root / "workflows/artpipe/tuning/public_workflows.json"
EYES = "This needs eyes. If you cannot see pictures, stop: ask your user, or an agent that can see, to look and decide."
CONSTRUCTION = "For things with parts: count them, trace what holds what, and check which edges pass in front."
LOOK_AT = {
    "draft": "Full frame, then 100 % crops. Count parts, trace what holds what and passes in front. Check faces, hands and text.",
    "second_pass": "Same scene? At 100 %: faces, hands, doubled lines. Recheck counts, what holds what and what is in front.",
    "enlarge": "At 100 %: tile joins and invented detail. Count parts and recheck their joins and overlaps.",
    "detail": "At 100 %: repair and rim. Trace what holds what, which edge is in front and whether the part fits.",
    "finish": "At delivery size: rims, shadows, grain and skin colour. Recheck counts, joins and overlaps.",
}
# goal: what it changes, the settings the caller has to name, those that follow the picture and can be named
STAGES = {
    "second_pass": {
        "changes": "generates a larger version of the whole picture: finer everywhere, small faults mend or change",
        "name": ("scale", "denoise"), "may": ("steps", "cfg", "sampler", "prompt", "engine"),
        "wrong": "denoise too high: other faces, hands or things. Too low: only larger, still soft.",
    },
    "detail": {
        "changes": "generates one named part again at full resolution (face, hand, eyes, sign), the rest keeps its pixels",
        "name": ("part", "denoise"), "may": ("steps", "cfg", "prompt", "mask", "box", "instances", "outline_only", "hand_repair", "engine"),
        "wrong": "a face that no longer fits the head: lower denoise. Still broken fingers: higher denoise, hand_repair: true, or words for the hand alone. "
                 "Several faces or hands: each gets its own crop left to right; set instances to pick one, some, or give each its own words. "
                 "outline_only: true first shows which number is whom.",
    },
    "enlarge": {
        "changes": "larger file generated tile by tile: fine texture, same picture",
        "name": ("scale", "denoise"), "may": ("steps", "tile_size", "overlap", "prompt", "engine"),
        "wrong": "small extra faces or things in the tiles: lower denoise, or a prompt that names only material and light.",
    },
    "finish": {
        "changes": "sharpness, grain, colour on the processor; no new detail",
        "name": (), "may": ("sharpen", "grain", "exposure", "contrast", "saturation", "warmth"),
        "wrong": "bright rims: less sharpen. Do it last: a later generation pass can replace those changes.",
    },
}
GOALS = ("second_pass", "detail", "enlarge")
MODES = {"second_pass": "img2img", "enlarge": "img2img", "detail": "inpaint"}
DIRECTIONS = {
    "scale": "higher gives the model more room for detail, costs time with its square, and far above the model's own size doubles things",
    "denoise": "higher changes more: detail first, then faces and hands, then the composition; lower keeps more and mends less",
    "steps": "every step runs whatever the denoise; more settles lines until nothing changes any more, and only costs time after that",
    "cfg": "higher follows the words harder and burns colour and contrast; lower is softer and freer",
    "sampler": "ancestral and sde ones add fresh noise at each step, so texture differs with the step count; the others settle",
    "prompt": "left out, the picture's own words are used; for one part or for tiles words about that part alone work better",
    "part": "a word for what to generate again, as it is seen in the picture. Its outline is the area, so its shape stays",
    "box": "[x0, y0, x1, y1] in pixels instead of part: everything in it is generated again, so a shape can change",
    "mask": "a picture of the same size instead of part, white where the model should generate again",
    "instances": "when part finds several faces or hands (1..N left to right): omit to repair each in turn, give 1 or [1, 2], or {1: words, 2: words}",
    "outline_only": "true only searches and gives a numbered sheet (outline-preview.png, no denoise needed). "
                    "The second call leaves out part and passes mask \"@RUN:STEP/target.png\" with instances "
                    "(for example {\"2\": \"words\"}); it does not search again. Do this first when several people are in the picture",
    "hand_repair": "re-runs a hand selection across seeds with a hand pose guide and stops at the first passing hand",
    "tile_size": "smaller tiles give more texture and more invented things; larger ones keep the whole in view",
    "overlap": "more hides the joints and costs time",
}
OTHERS = {
    "edit (add, replace, remove)": "keep_unchanged: true pastes only what changed and keeps the other pixels; shadows or reflections can remain after removal: ./art route edit",
    "repaint (extend, textures, faults)": "extends a picture past its edges (flat colours can soften and the pixel grid can break), or regenerates a marked place; if a joint is wrong, include both ends and keep sound parts outside: ./art route repaint",
    "guide picture": "give edit a rough input picture with the right contacts and overlap; check what the edit kept: ./art route edit",
    "new draft": "compare another model or view, or another seed; more words about a joint helped twice and hurt three times in a small trial of six pairs, so look at the result: ./art route image",
    "textblock": "puts exact lettering in: ./art route textblock",
}
TILES = {"tile_size": 1024, "overlap": 128}

# Words for a picture that are no goal of their own
WISHES = ("picture", "photo", "photograph", "drawing", "art", "artwork", "painting")
PICTURE_GOALS = {
    "image": "any picture from words", "illustration": "a drawn or painted scene", "portrait": "head and shoulders",
    "character": "one whole figure", "background": "a place without a main figure", "icon": "a small sign",
    "prop": "one thing", "texture": "a surface", "sprite": "one thing or figure on transparency",
}


def guided(goal, kind):
    """Whether this goal makes a picture or works on one, so that its answer names the guide first."""
    import model_profiles as profiles

    return goal in GOALS or kind in (*profiles.DRAW, *profiles.REPAIR, "pose", "repaint", "edit", "upscale", "finish")


def opened(goal, info):
    """The answer of route or describe for a stage: its example without a model or number to copy, and the fields that belong to it."""
    if goal in PICTURE_GOALS:
        return {**info, "construction": CONSTRUCTION}
    if goal not in STAGES:
        return info
    facts = STAGES[goal]
    info = {**info, "brief": {"goal": goal, "input": "@RUN:STEP", **dict.fromkeys(facts["name"] or facts["may"], "?")}}
    if goal in GOALS:
        optional = {key: DIRECTIONS.get(key, "names another model than the picture's own"
                    if key == "engine" else "instead of part") for key in facts["may"]}
        if goal in ("second_pass", "detail") and "cfg" in optional:
            optional["cfg"] += " (zimage refuses cfg other than 1 and negative)"
        settings = {key: DIRECTIONS[key] for key in facts["name"]}
        if goal == "detail" and "denoise" in settings:
            settings["denoise"] += " (not required with outline_only: true)"
        info.update(required=["input", *facts["name"]], optional=optional,
                    settings=settings, public_workflows=ranges(goal, None))
        if goal in ("second_pass", "detail"):
            info["engine_limits"] = {"zimage": "refuses cfg other than 1 and negative"}
    return info


def route(wish):
    """The answer for a wish such as `photo`: the guide, the goals and the stages. No model and no number."""
    return {"ok": True, "goal": wish, "read_first": PATH,
            "what": "A picture is made in stages with a look after each. Nothing is chosen for you and no step follows by itself.",
            "eyes": EYES, "drafts": PICTURE_GOALS, "construction": CONSTRUCTION,
            "models": "./art route image lists the models for a style with the ranges of liked pictures",
            "then": {goal: f"{row['changes']} (./art route {goal})" for goal, row in STAGES.items()}, "or": OTHERS,
            "after_each_run": "./art status RUN says what was used, what to look at and what is possible next; ./art next RUN/STEP says it in full"}


# The step kinds of a picture

def stage(step):
    """What this step is in the making of a picture, or None when it makes no plain picture."""
    import choice
    import model_profiles as profiles

    kind = step.get("kind")
    if choice.generates(step):
        return None if {"views", "optical_sizes", "tileable"} & step.keys() or kind in ("skybox", "texture") else "draft"
    if kind == "finish":
        return "finish"
    if kind == "upscale":
        return "enlarge"
    if "recolor" in step:
        return None
    if kind == "repaint" or kind in profiles.REPAIR:
        if kind == "repaint" and step.get("outline_only"):
            return None
        if kind != "repaint" and profiles.repair_mode(step) == "img2img" and not step.get("mask"):
            return "enlarge" if "tile_size" in step else "second_pass"
        return "detail"
    return "detail" if kind == "edit" and not {"transform", "repose", "canvas", "cleanup"} & step.keys() else None


def ends(steps):
    """The steps whose picture no other step of the job uses, when the job makes only pictures; checks do not count."""
    used = {value[1:].partition("/")[0] for step in steps if step["kind"] != "qacheck" for value in step.values()
            if isinstance(value, str) and value.startswith("@")}
    last = [step for step in steps if step["id"] not in used and step["kind"] != "qacheck"]
    return last if last and all(stage(_origin(step, steps)) for step in last) else []


def _origin(step, steps):
    """The step that drew the picture, before a clean-up or a mere resize of the same job."""
    known = {item["id"]: item for item in steps}
    while step["kind"] == "edit" and "cleanup" in step or step["kind"] == "upscale" and step.get("method") == "lanczos":
        source = step.get("input", "")
        if not source.startswith("@") or (before := known.get(source[1:].partition("/")[0])) is None:
            break
        step = before
    return step


# Ranges

def _families(name):
    """The survey rows of a model: its own file, then the families it belongs to, narrow to wide."""
    import choice
    import model_profiles as profiles

    family = profiles.metadata(name)["family"]
    doc = (profiles.load_civitai_defaults().get("families") or {})
    own = choice.entry(name, family)
    holds = [row for row in doc.values() if any(item is own for item in (row.get("checkpoints") or {}).values())]
    wide = [row for row in doc.values() if name in (row.get("artpipe_models") or ())]
    if not holds and not wide:
        wide = [row for row in doc.values() if family in (row.get("artpipe_models") or ())]
    if family == "sdxl":
        wide.append(doc.get("sdxl_ecosystem"))
    found = []
    for row in (own, *holds, *wide):
        if row and not any(row is have for have in found):
            found.append(row)
    return found


def liked(goal, name):
    """{setting: (low, middle, high)} of the later passes of liked pictures of this model, with their number, or {}.
    The 10th to the 90th percentile, as for the first pass. The survey does not tell which of them worked in tiles, so enlarge has none."""
    import choice

    key = {"detail": "detail_pass_distributions"}.get(goal, "second_pass_distributions")
    for row in _families(name) if goal not in ("finish", "enlarge") else ():
        spread = row.get(key) or {}
        found = {field: (spread[field]["p10"], spread[field].get("p50"), spread[field]["p90"]) for field in ("denoise", "steps", "cfg")
                 if (spread.get(field) or {}).get("p10") is not None}
        if found:
            pairs = choice._pairs({"distributions": spread}, klein=True)
            return {**found, "n": max(spread[field]["n"] for field in found), "of": row.get("label"),
                    "sampler": ", ".join(" ".join(pair[:2]) for pair in pairs[:choice.LISTED])}
    return {}


@cache
def public():
    return json.loads(PUBLIC.read_text(encoding="utf-8"))


def ranges(goal, name):
    """{setting: text} of what others use, each with its source. A setting nobody recorded says "no data"."""
    import choice

    found, ours = liked(goal, name) if name else {}, public()["stages"].get(goal, {})
    texts = {}
    for key in dict.fromkeys(("scale", "denoise", "steps", "cfg")):
        parts = []
        if key in found:
            parts.append(f"{choice._range(found[key])} (liked)")
        if key in ours:
            low, middle, high, count = ours[key]
            parts.append(f"{choice._range((low, middle, high))} ({count} workflows)")
        if parts:
            texts[key] = "; ".join(parts)
    return texts


def _short(goal, name):
    """The settings that decide, in few characters. Without a model only the public workflows count."""
    import choice

    found, ours, texts = liked(goal, name) if name else {}, public()["stages"].get(goal, {}), {}
    for key in ("scale", "denoise", "steps"):
        if key in found:
            low, _, high = found[key]
            texts[key] = f"{choice._range((low, None, high))} liked"
        elif key in ours:
            low, _, high, _ = ours[key]
            texts[key] = f"{choice._range((low, None, high))} workflows"
    return texts


# Which steps this picture allows

def refused(goal, name):
    """Why the picture's own model cannot do this stage, or None."""
    import model_profiles as profiles
    import repair_families

    return None if goal not in MODES else repair_families.cannot(profiles.metadata(name)["family"], MODES[goal])


def stage_order(model):
    return sorted(STAGES, key=lambda goal: bool(model and not whole(goal, model) and refused(goal, model)))


def whole(goal, name):
    """Whether this model generates a part again, from words and what surrounds it, and takes no denoise for it."""
    import model_profiles as profiles

    return goal == "detail" and bool(name) and profiles.metadata(name)["family"] in ("klein", "qwenedit")


def _model(step):
    import model_profiles as profiles

    try:
        name = profiles.model_id(step)
        profiles.metadata(name)
        return name
    except (ValueError, KeyError):
        return None


def _size(step, row, kind):
    """The size of a picture whose own seconds stand for the whole of it, or None: a part or a finish says nothing about that."""
    import model_profiles as profiles

    if kind == "draft":
        return profiles.canvas_size(step)
    made = ((row or {}).get("result") or {}).get("size")
    return made if kind == "second_pass" and isinstance(made, (list, tuple)) and len(made) == 2 else None


def _seconds(value):
    return f"{value:.0f} s" if value >= 10 else f"{max(1, round(value))} s"


def times(took, size):
    """{stage: time here}, scaled from the seconds this picture itself took on the card, or {} when they are unknown."""
    if not took or not size:
        return {"finish": "seconds"}
    area = size[0] * size[1] / 1e6
    return {"second_pass": f"about {_seconds(took * 2.4)} at 1.5 x with the same steps", "detail": f"about {_seconds(took / area * 1.05 + 4)}",
            "enlarge": f"about {_seconds(took * 5)} at 2 x with the same steps", "finish": "seconds"}


def used(step, row=None):
    """What made this picture, in one line, from the step and the numbers of its run."""
    import model_profiles as profiles

    if step["kind"] == "edit" and step.get("rejoin") and not step.get("redraw"):
        pick = step.get("pick")
        return "rejoined saved draft" if pick is None else f"rejoined saved draft {pick}"
    parts = [_model(step) or step.get("engine") or step["kind"]]
    for key in ("steps", "guidance", "cfg", "denoise"):
        if isinstance(step.get(key), (int, float)):
            parts.append(f"{key} {step[key]:g}")
    if step["kind"] == "repaint" and isinstance(step.get("strength"), (int, float)):
        parts.append(f"denoise {step['strength']:g}")
    if step.get("sampler"):
        parts.append(f"{step['sampler']} {step.get('scheduler', '')}".strip())
    if step["kind"] in (*profiles.DRAW, "pose"):
        parts.append("x".join(map(str, profiles.canvas_size(step))))
    if step.get("scale"):
        parts.append(f"{step['scale']:g} x")
    if loras := len(step.get("loras") or ()) or int(bool(step.get("lora"))):
        parts.append(f"{loras} LoRA{'s' * (loras > 1)}")
    if step["kind"] == "finish":
        parts += [f"{key} {step[key]:g}" for key in STAGES["finish"]["may"] if step.get(key)]
    return ", ".join([*parts, f"seed {step['seed']}"] if "seed" in step else parts)


def _took(step, row):
    """The seconds this picture needs on the card here: the middle of earlier runs, else what its own run took."""
    import paths
    import steer
    import step_measure

    before = step_measure.typical(paths.runtime_home, step, steer.backend) or {}
    return before.get("warm") if before.get("alike") and before.get("warm") else sum(
        graph.get("seconds") or 0 for graph in (row or {}).get("graphs", ())) or before.get("warm")


def _maker(step, steps, find):
    """The model behind a picture: of its own step, else the one on record for what it worked on."""
    if name := _model(step) if step["kind"] != "finish" and step["kind"] != "upscale" else None:
        return name
    import own_model

    recipe, _ = own_model._of_step(step["id"], {item["id"]: item for item in steps}, find or (lambda source: (None, None)))
    return _model({"kind": "image", **{key: recipe[key] for key in ("engine", "model", "variant") if key in recipe}}) if recipe else None


def _next(goal, name, time):
    row = {"changes": STAGES[goal]["changes"]}
    if name and (why := refused(goal, name)):
        row["model"] = f"not {name}, name another"
    if goal == "finish":
        row["ranges"] = "no data"
    elif whole(goal, name):
        row["model"] = f"{name} generates the selected part from the prompt and surrounding picture"
    else:
        row.update(_short(goal, None if "model" in row else name))
    if goal in time:
        row["time"] = time[goal]
    return row


def _removal_retry(row):
    if retry := ((row or {}).get("result") or {}).get("retry_removal"):
        return {"stage": retry["message"], "next": {"new_draft": {
            "use": "the original picture, target outline and stays",
            "fields": retry["fields"],
            **({"command": retry["command"]} if retry.get("command") else {}),
            **({"licence": retry["licence"]} if retry.get("licence") else {}),
            **({"change": "Use a new seed and describe the person in prompt by where they are and what they touch."
                } if retry.get("different_words") else {}),
        }}}
    return None


def block(steps, *, run=None, rows=None, looks=(), find=None):
    """What an answer says about the pictures of a job, at most LIMIT characters, or None when it makes none.
    `rows` are the finished steps of the run. Without them the picture is only planned."""
    last = ends(steps)
    if not last:
        return None
    made = [(step, _origin(step, steps)) for step in last]
    first = made[0][1]
    kind, seen = stage(first), {row["step"]: row["saw"] for row in looks}
    ids = [step["id"] for step, _ in made]
    unseen = [name for name in ids if name not in seen]
    name = _maker(first, steps, find)
    row = (rows or {}).get(first["id"])
    if retry := _removal_retry(row):
        return retry
    size = _size(first, row, kind)
    what = "draft" if kind == "draft" else "after edit" if first["kind"] == "edit" else f"after {kind}"
    state = f"{what}, not looked at yet" if unseen else f"{what}, looked at"
    if unseen and len(unseen) < len(ids):
        state += f": {', '.join(unseen[:4])}"
    at = run or "RUN"
    lines = list(dict.fromkeys(used(origin) if len(made) == 1 else re.sub(r", seed \d+$", "", used(origin)) for _, origin in made))
    info = {"stage": state, "used": lines[0] if len(lines) == 1 else lines[:4]}
    if seen and not unseen:
        info["saw"] = seen[ids[-1]][:120]
    info["look_at"] = LOOK_AT[kind]
    time = times(_took(first, row), size)
    info["next"] = {goal: _next(goal, name, time) for goal in stage_order(name)}
    if len({_model(origin) for _, origin in made}) > 1:
        info["next_for"] = f"{ids[0]} ({name}); the others: ./art next {at}/STEP"
    info["also"] = "new draft, edit, repaint, textblock, stop"
    info["input"] = f"@{at}:{ids[0]}" + (f" to {ids[-1]}" if len(ids) > 1 else "")
    info["more"] = f"./art next {at}/{ids[0]}"
    info["say"] = f"./art saw {at}/{ids[0]} 'what you see, why you go on or stop'"
    info["eyes"] = EYES
    info["guide"] = PATH
    for key in (None, "guide", "also", "saw"):      # the longest facts first keep the limit
        info.pop(key, None)
        if len(json.dumps(info, ensure_ascii=False)) <= LIMIT:
            return info
    if isinstance(info["used"], list):
        info["used"] = f"{len(lines)} different settings, see more"
    if 1 < len(unseen) < len(ids) and len(json.dumps(info, ensure_ascii=False)) > LIMIT:
        info["stage"] = f"{what}, not looked at yet: {unseen[0]} and {len(unseen) - 1} more"
    for row in info["next"].values():
        if len(json.dumps(info, ensure_ascii=False)) > LIMIT:
            row.pop("changes")
    return info


def of_run(record, find=None):
    """The block of a finished run."""
    return block(record.steps, run=record.folder.name, rows=record.done, looks=read(record.folder), find=find)


def _whole_detail(model, source):
    """Controls for a detail pass that uses a whole-crop edit."""
    settings = {
        "element": DIRECTIONS["part"],
        "box": DIRECTIONS["box"].replace("instead of part", "instead of element"),
        "mask": DIRECTIONS["mask"].replace("instead of part", "instead of element"),
        "prompt": DIRECTIONS["prompt"],
        "steps": "number of sampling steps",
        "loras": "adapters and their weights for this model",
        "seed": "another seed generates another take",
    }
    return {
        "changes": STAGES["detail"]["changes"],
        "model": f"{model} generates the selected part from the prompt and the surrounding picture",
        "goes_wrong": "If the part no longer fits the whole, describe it more precisely or try a different seed. "
                      "Use a box or mask with room around the part if its shape needs to change.",
        "settings": settings,
        "what_others_use": {"ranges": {key: value for key, value in ranges("detail", None).items() if key in settings},
                            "source": public()["source"] + " Ranges are the 25th to the 75th percentile."},
        "brief": {"goal": "detail", "input": source, "element": "?", "saw": "?"},
        "taken_from_the_picture": "model, LoRAs, words, steps",
    }


def full(record, name=None, find=None):
    """Everything about the next steps for one picture: ./art next RUN/STEP."""
    known = {step["id"]: step for step in record.steps}
    last = [step["id"] for step in ends(record.steps)] or [key for key, step in known.items() if stage(step)]
    name = name or (last[0] if last else None)
    if name not in known or name not in record.done:
        raise ValueError(f"{record.folder.name} has no finished picture {name or ''}. ./art status {record.folder.name} --outputs lists its results")
    step = known[name]
    origin = _origin(step, record.steps)
    if not stage(origin):
        raise ValueError(f"{name} ({step['kind']}) is no picture made with a picture model. ./art describe {step['kind']} says what it is for")
    picture = record.output_path(name)
    if not picture.is_file():
        raise ValueError(f"Expected a picture file for {name}: {picture}")
    remarks = [row for row in read(record.folder) if row["step"] == name]
    if retry := _removal_retry(record.done[name]):
        return {"ok": True, "picture": str(picture), "input": f"@{record.folder.name}:{name}",
                **({"looks": remarks} if remarks else {}), **retry}
    model, kind = _maker(origin, record.steps, find), stage(origin)
    size = _size(origin, record.done.get(origin["id"]), kind)
    time, source = times(_took(origin, record.done.get(origin["id"])), size), f"@{record.folder.name}:{name}"
    options = {}
    for goal in stage_order(model):
        facts = STAGES[goal]
        why = refused(goal, model) if model else None
        if whole(goal, model):
            options[goal] = _whole_detail(model, source)
            if goal in time:
                options[goal]["time_here"] = time[goal]
            continue
        names = facts["name"]
        row = {"changes": facts["changes"], "goes_wrong": facts["wrong"]}
        if why:
            row["model"] = f"{model} {why}. Name another engine or model; it changes the look. ./art plan lists them"
        found = liked(goal, model) if model and not why else {}
        row["ranges"] = ranges(goal, model if found else None) or "no data"
        if goal != "finish":
            row["liked_from"] = (f"{found['n']} later passes of {found['of']}, 10th to 90th percentile" + (
                f"; {found['sampler']}" if found.get("sampler") else "")) if found else (
                "no data: the survey does not say which later passes worked in tiles" if goal == "enlarge" else f"no data for {model or 'an unknown model'}")
            row["settings"] = {key: DIRECTIONS[key] for key in (*facts["name"], *facts["may"]) if key in DIRECTIONS}
        else:
            row["settings"] = "./art describe finish --full"
            row["note"] = public()["finish"]
        row["brief"] = {"goal": goal, "input": source, **dict.fromkeys(names or ("sharpen",), "?"), "saw": "?"}
        row["taken_from_the_picture"] = "nothing needed" if goal == "finish" else "model, LoRAs, words, steps, cfg, sampler"
        if goal in time:
            row["time_here"] = time[goal]
        options[goal] = row
    return {"ok": True, "picture": record.store.openable(picture), "input": source,
            "stage": f"{'draft' if kind == 'draft' else 'after ' + kind}, " + ("looked at" if remarks else "not looked at yet"),
            "used": used(origin), "words": origin.get("prompt"), **({"looks": remarks} if remarks else {}), "look_at": LOOK_AT[kind],
            "next": options, "or": {**OTHERS, "stop": "the picture meets the wish"},
            "public_workflows": public()["source"] + " Ranges are the 25th to the 75th percentile.",
            "say": f"./art saw {record.folder.name}/{name} 'what you see and why you go on or stop', or the field saw in the next brief",
            "eyes": EYES, "guide": PATH}


def accepted_command(record, names):
    run = record.folder.name
    if set(names) <= set(record.bundle_ids()):
        return shlex.join(["./art", "bundle", run, *names])
    return shlex.join(["./art", "status", run, "--outputs"])


def review_reply(record, name=None, find=None, *, selected=None):
    detail = full(record, name, find)
    _, step = place(detail.get("input", ""))
    step = step or name or next((row["id"] for row in ends(record.steps)), None)
    target = f"{record.folder.name}/{step}"
    command = ["./art", "next", target]
    options = detail["next"]
    result = {key: detail[key] for key in ("ok", "picture", "input", "stage", "used", "look_at", "eyes") if key in detail}
    if selected:
        if selected not in options:
            raise ValueError(f"No stage {selected} for this picture. Choose from {shlex.join(command)}")
        return {**result, "options": {selected: options[selected]},
                "next": (f"./art describe {selected}" if selected in STAGES
                         else options[selected].get("command") or "./art route edit")}
    result["options"] = {goal: STAGES[goal]["changes"] if goal in STAGES else "try another removal draft"
                         for goal in options}
    result["details"] = shlex.join([*command, "--full"])
    result["one_stage"] = shlex.join([*command, "--stage", "STAGE"])
    looks = detail.get("looks", [])
    if not looks and "new_draft" in options:
        return {**result, "next": shlex.join([*command, "--stage", "new_draft"])}
    if not looks:
        return {**result, "action": "review_picture",
                "record": shlex.join(["./art", "saw", target, "OBSERVATION", "--decision", "DECISION"]),
                "message": "Open picture and record what you see. Replace OBSERVATION with your observation and DECISION with accept, continue, or stop."}
    latest = looks[-1]
    result["observation"] = latest["saw"][:160]
    if decision := latest.get("decision"):
        result["decision"] = decision
    if decision == "stop":
        return result
    if decision == "accept":
        return {**result, "next": accepted_command(record, [step])}
    first = next(iter(options))
    return {**result, "next": shlex.join([*command, "--stage", first]),
            "message": "Inspect a stage's settings and choose the change that addresses your observation."}


# The stages as goals

def chain(goal, settings, base, seed):
    """The steps of a stage on an earlier picture."""
    from finishing import step_id

    settings = dict(settings)
    source = settings.pop("input", None)
    if not isinstance(source, str) or not source:
        raise ValueError(f"{goal} needs input: the picture to work on, for example @RUN:asset or a file")
    if "denoise" not in settings and goal != "detail":
        raise ValueError(f"{goal} needs denoise. ./art next RUN/STEP shows what others use")
    if goal == "detail":
        part = settings.pop("part", None)
        if part is not None:
            settings["element"] = part
        if "denoise" in settings:
            settings["strength"] = settings.pop("denoise")      # repaint's word for it
        return [{"id": base, "kind": "repaint", "seed": seed, "input": source, "method": "paint", **settings}]
    scale = settings.pop("scale", None)
    if type(scale) not in (int, float) or not 1 <= scale <= 8:
        raise ValueError(f"{goal} needs scale, 1 to 8: how much larger the picture gets")
    larger = settings.pop("upscale", {})
    if not isinstance(larger, dict) or {"id", "kind", "seed", "input", "scale", "target"} & larger.keys():
        raise ValueError(f"{goal}.upscale takes settings of upscale such as method, without input and scale")
    steps = []
    if scale > 1:
        steps.append({"id": step_id(base, "larger"), "kind": "upscale", "seed": seed, "input": source, "scale": scale, **larger})
        source = "@" + steps[0]["id"]
    if goal == "enlarge":
        settings = {**TILES, **settings}
    return [*steps, {"id": base, "kind": "img2img", "seed": seed, "input": source, **settings}]


def unfilled(doc):
    """The job without the `?` of an example, so that an answer can be sent back half filled. Only for fields where `?` is no text."""
    import choice

    open_fields = {*choice.NAMES, *choice.SETTINGS, "saw", *(key for row in STAGES.values() for key in (*row["name"], *row["may"]))} - {"prompt"}
    if isinstance(doc, dict):
        return {key: unfilled(value) for key, value in doc.items() if not (value == "?" and key in open_fields)}
    return [unfilled(value) for value in doc] if isinstance(doc, list) else doc


def needed(doc, find=None):
    """The answer for a stage whose strength nobody named: the open fields with the ranges for the picture's model, or None."""
    top_goal = doc.get("goal") if isinstance(doc, dict) and "assets" in doc and isinstance(doc.get("goal"), str) else None
    for raw in doc.get("assets") or [doc] if isinstance(doc, dict) else ():
        if not isinstance(raw, dict):
            continue
        brief = {**({"goal": top_goal} if top_goal else {}), **raw}
        goal = brief.get("goal")
        if goal not in GOALS or not isinstance(brief.get("input"), str):
            continue
        if goal == "detail" and brief.get("outline_only") is True and {"part", "mask", "element"} & brief.keys():
            continue
        named = {"part"} if goal == "detail" and {"mask", "box", "element"} & brief.keys() else set()
        recipe = find(brief["input"])[0] if find else None
        asked = {key: brief[key] for key in ("engine", "model", "variant") if brief.get(key)}
        source = asked or {key: recipe[key] for key in ("engine", "model", "variant") if key in (recipe or {})}
        name = _model({"kind": "image", **source}) if source else None
        if whole(goal, name):
            named.add("denoise")
        left = [key for key in STAGES[goal]["name"] if key not in brief and key not in named]
        if not left:
            continue
        found = ranges(goal, name if name and not refused(goal, name) else None)
        return {"ok": False, "code": "choose_settings", "goal": goal, "error": f"{goal}: still to set: {', '.join(left)}. No job was made. "
                "Values outside the ranges run too.", "set": {**brief, **dict.fromkeys(left, "?")}, "ranges": found,
                "model": name or "unknown: name engine or model", "settings": {key: DIRECTIONS[key] for key in left if key in DIRECTIONS},
                "guide": PATH, "retryable": False}
    return None


# What the agent saw

def _checked(text):
    if not isinstance(text, str) or not text.strip() or len(text) > SAID:
        raise ValueError(f"saw is what you see in the picture and why you go on or stop: 1 to {SAID} characters")
    return text.strip()


def take(doc):
    """Steps without `saw`, which stands in the job as {step: text}: it is a remark, not a setting."""
    if not isinstance(doc, dict) or not isinstance(doc.get("steps"), list):
        return doc
    found = {step.get("id"): step["saw"] for step in doc["steps"] if isinstance(step, dict) and "saw" in step}
    if not found:
        return doc
    before = doc.get("saw") if isinstance(doc.get("saw"), dict) else {}
    return {**doc, "steps": [{key: value for key, value in step.items() if key != "saw"} if isinstance(step, dict) else step
                             for step in doc["steps"]], "saw": {**before, **{key: _checked(text) for key, text in found.items()}}}


def validate(saw):
    if not isinstance(saw, dict) or not all(isinstance(key, str) for key in saw):
        raise ValueError("saw maps a step to what you saw, or is a text in a brief or step")
    for text in saw.values():
        _checked(text)


def read(folder):
    path = folder / LOOKS
    if not path.is_file():
        return []
    rows = []
    for line in path.read_bytes().splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue        # a line cut off by a crash
        if isinstance(row, dict) and isinstance(row.get("step"), str) and isinstance(row.get("saw"), str):
            rows.append(row)
    return rows


def write(folder, step, text, **facts):
    row = {"step": step, "saw": _checked(text), "at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), **facts}
    with (folder / LOOKS).open("a+b") as stream:
        prefix = b""
        if stream.tell():
            stream.seek(-1, 2)
            if stream.read(1) != b"\n":
                prefix = b"\n"
        stream.write(prefix + (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8"))
    return row


def carry(doc, run, open_run):
    """Write what a new job says about earlier pictures into the runs that made them."""
    import artifacts

    steps = {step["id"]: step for step in doc["steps"]}
    for name, text in (doc.get("saw") or {}).items():
        step, passed = steps.get(name), set()
        while step and step["id"] not in passed:
            passed.add(step["id"])
            source = step.get("input")
            if not isinstance(source, str) or not source.startswith("@"):
                break
            if pair := artifacts.external(source):
                try:
                    write(open_run(pair[0]).folder, pair[1], text, went_on_in=run)
                except (OSError, ValueError, KeyError):
                    pass        # the run holds the text in its own job too
                break
            step = steps.get(source[1:].partition("/")[0])


def place(text):
    """(run, step or None) from a run reference or an output path."""
    value = text.strip().replace("\\", "/")
    if match := re.search(r"(?:^|/)output/artpipe/([^/]+)(?:/([^/]+))?", value):
        run, step = match.groups()
        return run, step if step != "manifest.json" else None
    run, _, step = re.sub(r"^@", "", value).replace(":", "/", 1).partition("/")
    return run, step.partition("/")[0] or None


def say(record, name, text, decision=None):
    """./art saw: keep a remark on a picture of this run."""
    last = [step["id"] for step in ends(record.steps)]
    names = [name] if name else last
    if not names or any(item not in record.done for item in names):
        raise ValueError(f"Name a finished step of {record.folder.name}: {', '.join(record.done)}")
    for item in names:
        write(record.folder, item, text, **({"decision": decision} if decision else {}))
    known = {step["id"]: step for step in record.steps}
    first = names[0]
    out = {"ok": True, "run": record.folder.name, "looked_at": names}
    if decision:
        out["decision"] = decision
    if decision == "stop":
        return out
    if decision == "accept":
        return {**out, "next": accepted_command(record, names)}
    if stage(_origin(known[first], record.steps)) and record.output_path(first).is_file():
        out["next"] = shlex.join(["./art", "next", f"{record.folder.name}/{first}"])
    return out
