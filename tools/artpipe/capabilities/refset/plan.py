"""Validation, outputs and preflight for refset."""

# The edit engine of each turned standing view with turn_method=direct_edit.
TURN_ENGINES = {45: "klein", 90: "klein", 270: "klein", 315: "klein", 135: "klein", 180: "qwenedit", 225: "klein"}
SHEET_VIEWS = ("body_side", "body_side_right", "body_back")


def turn_engine(step, yaw):
    return step.get("engine") or ("klein" if step.get("canon_side") and 90 < yaw < 270 else TURN_ENGINES[yaw])


def _context(step, resolve=None):
    from pathlib import Path

    import refset

    resolve = resolve or Path
    spec = refset.load_spec(resolve(step["spec"])) if step.get("spec") else refset.load_spec()
    if step.get("standing_pose"):   # e.g. relaxed: turned views of an arms-down front keep its pose
        spec["defaults"]["pose"] = {"skeleton": step["standing_pose"]}
    if step.get("style_file"):
        style = refset.load_style(resolve(step["style_file"]))
    elif step.get("style"):
        style = refset.load_style(step["style"])
    elif step.get("brief"):   # the brief's style roles and text stand in for a style file
        style = refset.load_style({"schema": refset.STYLE_SCHEMA, "name": "brief", "engine": step.get("engine") or "klein",
                                   "facts": "the art style, rendering and lighting named in the character brief"})
    else:
        raise ValueError("refset needs style, style_file or brief")
    if step.get("engine"):
        style = {**style, "engine": step["engine"]}
    images = refset.expand(spec, items=step.get("items") or (), layers=step.get("layers") or (),
                           materials=step.get("materials") or ())
    chosen = refset.select(images, step.get("images"))
    return spec, style, chosen


# Sampler settings a brief front's image edit may take; the edit's own contract checks the values.
FRONT_SETTINGS = {"variant", "distill", "steps", "cfg"}


def validate(step):
    import refrig

    for key in ("images", "items", "layers", "materials"):
        value = step.get(key)
        if value is not None and (not value or not all(isinstance(v, str) and v.strip() for v in value)):
            raise ValueError(f"{key} must be a nonempty list of strings")
    if step.get("proportions") is not None:
        refrig.proportions(step["proportions"])
    if step.get("standing_pose") is not None and step["standing_pose"] not in refrig.POSES:
        raise ValueError(f"standing_pose must be one of {sorted(refrig.POSES)}")
    settings = step.get("front_settings")
    if settings is not None and (not isinstance(settings, dict) or not settings.keys() <= FRONT_SETTINGS):
        raise ValueError(f"front_settings takes only {sorted(FRONT_SETTINGS)}")
    if not step.get("style_file"):
        _context(step)


def needs(step):
    from capabilities.cutout import plan as cutout_plan

    packages = ["PIL", "numpy", "cv2", "onnxruntime"]
    if step.get("matte", True):
        matte = {"engine": step.get("cutout_engine") or "birefnet"}
        packages.extend(cutout_plan.needs(matte).get("packages", []))
    return {"packages": list(dict.fromkeys(packages))}


def drawn_with(step):
    """(edit engines, LoRA files) of this run. While an earlier step still has to make the style, spec or brief: both engines."""
    from pathlib import Path

    from paths import code_root

    import refset

    try:
        spec, style, chosen = _context(step, lambda path: Path(code_root) / path)
    except (OSError, ValueError):
        return {"klein", "qwenedit"}, set()
    engines, files, own = set(), set(), {style["engine"]}
    pose, method = spec["defaults"]["pose"], step.get("front_method", "generate")
    for image in chosen:
        name, yaw = image["name"], int(image["camera"]["yaw"]) % 360
        given = {"body_front": "canon_body", "head_front": "canon_head"}.get(name)
        if given and step.get(given):
            continue
        if step.get("turnaround_sheet") and name in SHEET_VIEWS and style.get("sheet_lora") and image.get("pose", pose) == pose:
            engines |= own
            files.add(style["sheet_lora"]["file"])
        if name == "body_front" and method != "generate":
            if method == "arms_edit":
                engine = step.get("engine") or "klein"
                engines.add(engine)
                if step.get("hand_pass", True):
                    engines.add(step.get("hand_engine") or engine)
        elif (step.get("turn_method") == "direct_edit" and image["group"] == "body" and yaw in TURN_ENGINES
              and image["camera"]["framing"] == "full_body" and image.get("pose", pose) == pose):
            engines.add(turn_engine(step, yaw))
        else:
            engines |= own
            files.update(lora["file"] for lora in style.get("loras", ()))
            if step.get("view_lora") and yaw and refset.view_lora_prompt(style, image):
                files.add(style["view_lora"]["file"])
    return engines, files


def weights(step, locks):
    from capabilities.cutout import plan as cutout_plan
    import model_profiles

    engines, loras = drawn_with(step)
    names = sorted(engines)
    matte = {"engine": step.get("cutout_engine") or "birefnet"}
    extra = cutout_plan.weights(matte, locks) if step.get("matte", True) else []
    if step.get("matte", True) and cutout_plan.uses_profile(matte):
        names.append("cutout")
    index = {row["path"]: row for row in locks}
    paths = [f"comfyui/models/loras/{file}" for file in sorted(loras)]
    return (model_profiles.weight_rows({name: model_profiles.metadata(name) for name in names}, locks) + extra
            + [index.get(path, {"path": path, "group": "lora", "source": "local"}) for path in paths])


def outputs(step):
    out = {"refset.json": {"type": "json", "deliver": True}}
    if step.get("style_file") or step.get("spec"):
        return out
    _, _, chosen = _context(step)
    for image in chosen:
        out[f"{image['name']}.png"] = {"type": "image", "deliver": True}
    if step.get("sheet", True):
        out["sheet.png"] = {"type": "image", "deliver": True}
        out["palette.png"] = {"type": "image", "deliver": True}
    return out


def preflight(step):
    from pathlib import Path

    import refset
    import visual

    spec, style, chosen = _context(step)
    first = chosen[0]
    refs = [(step["input"], "the character reference")]
    if step.get("control", True):
        refs.append(("control.png", "a pose skeleton"))
    job = refset.job(first, spec, style, refs=refs, seed=step.get("seed", 42),
                     description=step.get("description") or "")
    return visual.visual(job, None, Path, lambda graph: graph)


def plan_facts(step, told):
    """Notes and the words about the character for the plan. `told` belongs to one plan: each picture is read once, and
    all pictures together get PLAN_SECONDS."""
    import time

    from paths import Store, code_root, runtime_home
    import refset

    source = step.get("input")
    if (step.get("description") or "").strip() or step.get("brief") or not isinstance(source, str):
        return [], None
    if source.startswith("@"):      # an earlier step makes the picture, so only the endpoint can be checked
        path = None
    else:
        try:
            path = Store(code_root, runtime_home).local(source)
        except (OSError, ValueError):
            return [], None
        if not path.is_file():
            return [], None
    if path not in told:
        # An endpoint that did not answer for one picture is not asked again for the next.
        silent = next((row for row in told.values() if row.get("unreachable")), None)
        spent, before = sum(row["seconds"] for row in told.values()), time.monotonic()
        row = refset.reader() if path is None else silent or refset.read_description(
            path, plan=True, wait=refset.PLAN_SECONDS - spent)
        told[path] = {**row, "seconds": time.monotonic() - before}
    row = told[path]
    if row.get("text"):
        return [], {"Character": row["text"],
                    "from": f"read from the picture by {row['by']}; your own description replaces it"}
    if row.get("later"):
        why = row.get("why") or "an earlier step makes the picture"
        return [], {"Character": "one sentence that the run reads from the picture",
                    "from": f"the picture goes to {row['later']} during the run; your own description avoids that ({why})"}
    return [f"{step['id']}: {refset.unread_note(row)}"], None
