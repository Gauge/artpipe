"""A repair runs on the model that made the picture, when that is known and the caller keeps that model.

The recipe comes from the step that made the picture (same job or an earlier run), else from the settings inside the file.
What the recipe holds is written into the step, so a plan shows it and a saved job keeps it. Only fields the caller left
open are filled, and the denoise stays the step's own. `repair_families` says what each family can do.
"""
from pathlib import Path
import re

import model_profiles as profiles
import repair_families

NAMES = ("engine", "model", "variant", "look", "checkpoint")
ASKS_AN_EDIT = ("mend", "surface", "reshape")    # methods that need a model which follows instructions
# Steps that change a picture and leave its look: the recipe is that of their input.
KEEPS = ("cutout", "upscale", "finish", "webimage", "pixelize", "inpaint", "outpaint", "repair", "repaint", "edit", "img2img")
UNKNOWN = "the picture carries no settings and no run on record made it"


def uses_picture_model(step):
    return (
        step.get("kind") in repair_families.KINDS
        or (step.get("kind") == "edit" and step.get("keep_unchanged")
            and not step.get("rejoin") and not step.get("outline_only"))
    )


def _whole_edit(step):
    return (step.get("kind") == "edit" and not step.get("keep_unchanged")
            and not ({"mask", "box", "element", "recolor", "transform", "repose", "canvas", "cleanup",
                      "hand_repair"} & step.keys()))


def work_of(step, resolve=Path, *, named=False):
    """(work, note). The work is what this step does to its picture ("inpaint", "fill", "outpaint", "img2img"), or None when its
    model is fixed by its method or the work needs no model. The note says why it paints, where that needs one."""
    import repaint

    if _whole_edit(step):
        return (None, None) if named else ("edit", None)
    if not uses_picture_model(step) or "recolor" in step:
        return None, None
    if step["kind"] == "edit":
        return "edit", None
    if step.get("method") == "fill":
        if step.get("pad") or profiles.repair_mode(step) == "outpaint":
            return "outpaint", None
        if step["kind"] == "repaint" or profiles.repair_mode(step) == "inpaint":
            return "fill", None
        return None, None
    if step.get("method") not in (None, "paint"):
        return None, None
    if step["kind"] == "repaint":
        return ("outpaint" if step.get("pad") else "inpaint"), None
    mode = profiles.repair_mode(step)
    return (mode, None) if mode in repair_families.WORKS else (None, None)


def needs(step):
    """What the step brings beside its picture that a family may not take."""
    import hand_repair

    guided = any(step.get(key) for key in ("control", "controlnet", "control_type")) or (
        hand_repair.wanted(step) and float(hand_repair.options(step)["control_strength"]) > 0)
    return tuple(name for name, there in (("control", guided), ("references", step.get("references"))) if there)


# The recipe of a picture

def _made_by(step, run=None):
    """The fields that made the picture of a generating step: model, LoRAs, sampling and words."""
    import looklock

    keys = ("model", "variant", "checkpoint", "use_tuned_profile", "guidance", *repair_families.FULL)
    found = {key: step[key] for key in keys if step.get(key) is not None}
    found["engine"] = profiles.metadata(profiles.model_id(step))["family"]
    if loras := looklock.adapters(step):
        found["loras"] = [{**item, "file": f"@{run}:{item['file'][1:]}"} if run and item["file"].startswith("@") else dict(item)
                          for item in loras]
    if step["kind"] != "edit":      # an edit's words are an order, not the picture
        found.update({key: step[key] for key in ("prompt", "style") if step.get(key)})
    return found


def _of_step(name, steps, find, run=None):
    """(recipe, why not) for the output of a step, through the steps that only work on the picture."""
    import remove_shared
    import steer

    seen = set()
    while name in steps and name not in seen:
        seen.add(name)
        step = steps[name]
        kind, drawn = step["kind"], step["kind"] in (*profiles.DRAW, "pose", "skybox")
        redrawn = (kind == "img2img" and "recolor" not in step
                   or kind == "edit" and not (step.get("rejoin") or step.get("outline_only") or remove_shared.named(step))
                   and steer.backend(step) != "cpu")
        if drawn and "recolor" not in step or redrawn:
            if "look" in step:
                return None, "its look file holds the settings; name that look or a model"
            if isinstance(step.get("engine"), str) and step["engine"].startswith("graph:"):
                return None, f"a graph of your own made it ({step['engine']})"
            made = _made_by(step, run)
            if kind == "img2img" and "tile_size" in step and isinstance(source := step.get("input"), str):
                # Words for tiles name material and light; the picture's own words stand where it was drawn.
                before, _ = (find(source) if not source.startswith("@") or ":" in source.partition("/")[0]
                             else _of_step(source[1:].partition("/")[0], steps, find, run))
                made.update({key: before[key] for key in ("prompt", "style") if before and key in before})
            return made, None
        if kind not in KEEPS or not isinstance(source := step.get("input"), str):
            return None, f"step {name} ({kind}) made it, which has no picture model"
        if not source.startswith("@") or ":" in source.partition("/")[0]:
            return find(source)
        name = source[1:].partition("/")[0]
    return None, UNKNOWN


def _records():
    """{weight file: model ID} of every image model known here."""
    import model_records

    found = {}
    for name in (*profiles.BASE, *model_records.profile_names()):
        try:
            record = profiles.metadata(name)
        except ValueError:
            continue
        for slot in ("checkpoint", "denoiser"):
            file = (record.get("files") or {}).get(slot)
            if file and record["family"] in repair_families.ROWS and (file not in found or name == record["family"]):
                found[file] = name
    return found


def _of_file(path):
    """(recipe, why not) from the settings a picture file carries: ComfyUI's graph, A1111's text or EXIF."""
    import civitai_survey
    import paths
    import source_recipe

    try:
        item = source_recipe.read(path)
        info = civitai_survey.parse_image_record(item) if item else {}
        recipe = source_recipe.from_image(path, online=False) if item else None
    except (OSError, ValueError, ImportError):
        return None, "its settings cannot be read"
    if not recipe:
        return None, UNKNOWN
    files = _records()
    wanted = str(info.get("model_name") or "").replace("\\", "/")
    by_name = {file.rsplit("/", 1)[-1].lower(): file for file in files}
    leaf = wanted.rsplit("/", 1)[-1].lower()
    used = next((fact["file"] for fact in recipe["facts"]["used"] if fact["kind"] == "checkpoint"), None)
    file = next((f for f in (used, wanted, by_name.get(leaf), by_name.get(leaf + ".safetensors")) if f in files), None)
    if not file:
        return None, f"{wanted or 'an unnamed checkpoint'} made it, which is not a model here (./art models)"
    name, notes = files[file], []
    found = {"engine": profiles.metadata(name)["family"], **({} if name == profiles.metadata(name)["family"] else {"model": name})}
    found.update({key: recipe[key] for key in (*repair_families.CORE, "cfg", "clip_skip", "negative", "vae") if recipe.get(key)})
    if not info.get("sampler"):
        found.pop("sampler", None), found.pop("scheduler", None)      # the reader's own stand-in
    takes = repair_families.ROWS[found["engine"]]["inpaint"]["takes"]
    if "guidance" in takes:
        apart = civitai_survey.split_guidance(info)
        found.update(guidance=apart["guidance"], cfg=apart["cfg"] or 1.0)
        if not found["guidance"]:
            del found["guidance"]
    if "shift" in takes and info.get("shift"):
        found["shift"] = info["shift"]
    loras = []
    listed = {Path(item["file"]).name.lower(): item["file"] for item in recipe["loras"]}
    absent = {str(item.get("name") or "") for item in recipe["facts"]["missing"] if item["kind"] == "lora" and "not used with" not in item["why"]}
    for lora in info.get("loras") or ():
        own = str(lora["name"]).replace("\\", "/")
        own += "" if own.endswith(".safetensors") else ".safetensors"
        try:
            here = paths.loader_path(paths.runtime_home, profiles.relative_file("lora", own)).is_file()
        except ValueError:
            here = False
        file = own if here else listed.get(own.rsplit("/", 1)[-1].lower()) if lora["name"] not in absent else None
        if file and not any(item["file"] == file for item in loras):
            loras.append({"file": file, "weight": 1.0 if lora.get("weight") is None else lora["weight"]})
    loras += [dict(item) for item in recipe["loras"] if item["file"] in
              {fact["file"] for fact in recipe["facts"]["used"] if fact["kind"] == "lora"} - {item["file"] for item in loras}]
    if len(loras) < len(info.get("loras") or ()):
        left = [str(item["name"]) for item in info["loras"] if not any(
            Path(have["file"]).stem.lower() == Path(str(item["name"])).name.lower().removesuffix(".safetensors") for have in loras)]
        if left:
            notes.append(f"without LoRA {', '.join(left)}, which is not installed")
    if loras:
        found["loras"] = loras
    graph = ((item["meta"].get("comfy") or {}) if isinstance(item["meta"].get("comfy"), dict) else {}).get("prompt") or {}
    if not any(isinstance(node, dict) and node.get("class_type") == "LoadImage" for node in graph.values()):
        found["prompt"] = re.sub(r"\s*<(?:lora|lyco):[^>]*>", "", recipe["prompt"]).strip(" ,")
    return {**found, "notes": notes}, None


class Finder:
    """Recipes of the pictures a job works on."""

    def __init__(self, bindings, local):
        self.bindings, self.local = bindings, local

    def resolve(self, name):
        """The file behind a reference, for the look at a mask."""
        return self.bindings.bind(name) or self.local(name)

    def __call__(self, source):
        """(recipe, why not) for a file or an @RUN:STEP output."""
        import artifacts

        if source.startswith("$"):
            return None, f"{source} is not filled in yet"
        try:
            if pair := artifacts.external(source):
                run, name = pair
                path = self.bindings.bind(source)
            else:
                path = self.local(source)
                run, name = self._run_of(path)
        except (OSError, ValueError):
            return None, UNKNOWN        # validation says what is wrong with the reference
        if run:
            recipe, why = self._of_run(run, name)
            if recipe:
                return self._with_file(recipe, path), None
            if not path or not path.is_file():
                return None, why
        return _of_file(path) if path and path.is_file() else (None, UNKNOWN)

    def _of_run(self, run, name):
        try:
            record = self.bindings.run(run)
            if name in record.carried:
                record = self.bindings.origin(name, record.carried[name])
            return _of_step(name, {step["id"]: step for step in record.steps}, self, record.folder.name)
        except (OSError, ValueError, KeyError, StopIteration):
            return None, UNKNOWN

    @staticmethod
    def _run_of(path):
        """(run, step) of a file inside a run folder."""
        import artifacts

        parts = Path(path).parts
        for index in range(len(parts) - 3, 0, -1):
            if parts[index - 1] == "artpipe" and artifacts.RUN_ID.fullmatch(parts[index]) and (
                    Path(*parts[:index + 1]) / "manifest.json").is_file():
                return parts[index], parts[index + 1]
        return None, None

    @staticmethod
    def _with_file(recipe, path):
        """Settings that the step left to the defaults of its day, read from its file."""
        if path and path.is_file() and path.suffix.lower() == ".png":
            made, _ = _of_file(path)
            if made and made["engine"] == recipe["engine"]:
                return {**{key: made[key] for key in (*repair_families.CORE, "cfg") if key in made}, **recipe}
        return recipe


# The step

def _repair_path(step, family, name, work, fields):
    checkpoint = step.get("checkpoint") or name
    for key, value in repair_families.fields(family, checkpoint, work, bool(step.keys() & {"lora", "loras"})).items():
        if key in fields:
            if key == "method" and work == "fill" and step.get("method") == "fill":
                step["method"] = value
            else:
                step.setdefault(key, value)


def _fill(step, work, recipe):
    """Write the recipe into the open fields of the step and return the plan's line."""
    import contract

    fields = set(contract.FIELDS[step["kind"]].split())
    family = recipe["engine"]
    way, taken = repair_families.ROWS[family][work], []
    name = recipe.get("variant") or recipe.get("model") or family
    for key in (*NAMES, "use_tuned_profile"):
        if key in recipe and key in fields:
            step.setdefault(key, recipe[key])
    if recipe.get("loras") and not step.keys() & {"lora", "loras"}:
        step["loras"] = recipe["loras"]
        taken.append(f"{len(recipe['loras'])} LoRA{'s' * (len(recipe['loras']) > 1)}")
    _repair_path(step, family, name, work, fields)
    left = []
    refuses = ("cfg", "negative") if profiles.is_distilled(step) else ()
    for key in (*repair_families.FULL, "guidance"):
        if key in recipe and key not in step and key not in refuses:
            if key in way["takes"] and key in fields:
                step[key] = recipe[key]
                taken.append(key)
            elif not (family == "zimage" and key == "cfg" and recipe[key] == 1):
                left.append(key)
    if work != "edit" and _keep_words(step, recipe):
        taken.append("prompt")
    line = f"Runs on {name}, the model that made the picture" + (f", with its {', '.join(taken)}" if taken else "")
    if left:
        line += f". Not used by this kind of step: {', '.join(left)}"
    return "; ".join((line, *recipe.get("notes", ()))) + ". Name an engine to use another."


def paint_hidden(step, recipe):
    """(step, line, why not): a masked fill with the model, LoRAs, sampling and words that made the picture.

    For a tool that cut a piece out of a picture and so has no file whose settings the plan could read."""
    family = recipe["engine"]
    if why := repair_families.cannot(family, "fill", needs(step)):
        return None, None, f"{recipe.get('model') or family} made it and {why}"
    own = {key: value for key, value in step.items() if key not in (*NAMES, "steps", "prompt")}
    own["kind"] = "inpaint"
    line = _fill(own, "fill", recipe)
    own["prompt"] = ", ".join(part.strip(" ,") for part in (own.get("prompt"), step.get("prompt")) if part)
    return own, line, None


def _keep_words(step, recipe):
    if step.get("prompt") or not recipe.get("prompt"):
        return False
    import contract

    step["prompt"] = recipe["prompt"]
    if recipe.get("style") and "style" in contract.FIELDS[step["kind"]].split():
        step.setdefault("style", recipe["style"])
    return True


def _selection(step, recipe):
    """Return the named model and whether it identifies the source weights."""
    source = profiles.model_id({"kind": "image", **recipe})
    named = step.get("variant") or step.get("model") or step.get("engine")
    if not step.get("variant") and not step.get("model") and named in (None, recipe["engine"]):
        named = source
    if named != source:
        return named, False
    if step.get("checkpoint"):
        checkpoint = recipe.get("checkpoint") or profiles.metadata(source)["files"].get("checkpoint")
        return named, step["checkpoint"] == checkpoint
    return named, True


def _profile_line(name, checkpoint, family):
    """Return the Civitai line (`civitai_family`) for a checkpoint or profile without a hardcoded list."""
    for candidate in (checkpoint, name):
        if candidate and (priors := profiles.community_priors_for(candidate, family=family)):
            if line := priors.get("civitai_family"):
                return line
    return None


def _compatible_swap_loras(loras, family, target_model, src_line, dst_line):
    """Filter source LoRAs for tensor fit on `target_model`; return `(kept, dropped_notes)`."""
    import civitai

    kept, dropped = [], []
    klein_size_change = family == "klein" and bool(src_line) and bool(dst_line) and ("9b" in src_line.lower()) != ("9b" in dst_line.lower())
    dst_sub = "klein_9b" if "9b" in (dst_line or target_model).lower() else "klein_4b"
    for item in loras:
        res = civitai.check_lora_compatibility(
            item["file"], family, target_model=target_model,
            explicit_base=item.get("family") or item.get("base_model"),
            home=profiles.runtime_home,
        )
        if not res["compatible"]:
            dropped.append(res["errors"][0])
        elif klein_size_change and res.get("sub_arch") != dst_sub:
            dropped.append(f"{item['file']} (tensors for {src_line} do not fit {target_model})")
        else:
            kept.append(item)
    return kept, dropped


def _swap_settings(step, effective, recipe, name, family, work, fields):
    """Apply checkpoint/model swap rules: same family keeps fitting LoRAs, clip_skip and negative unless overridden."""
    _repair_path(step, family, name, work, fields)
    words = work != "edit" and _keep_words(step, recipe)
    same_family = family == recipe["engine"]
    src_name = profiles.model_id({"kind": "image", **recipe})
    src_line = _profile_line(src_name, recipe.get("checkpoint"), recipe["engine"]) if same_family else None
    dst_line = _profile_line(name, step.get("checkpoint"), family) if same_family else None
    kept, kept_keys, dropped_loras = [], set(), []
    if same_family:
        way = repair_families.ROWS[family][work]
        refuses = ("cfg", "negative") if profiles.is_distilled(step) else ()
        if recipe.get("loras") and "loras" not in effective and "lora" not in effective:
            fit_loras, dropped_loras = _compatible_swap_loras(recipe["loras"], family, name, src_line, dst_line)
            if fit_loras:
                step["loras"] = fit_loras
                kept.append(f"{len(fit_loras)} LoRA{'s' * (len(fit_loras) > 1)}")
                kept_keys.add("loras")
        for key in ("clip_skip", "negative"):
            if key in recipe and key not in effective and key not in refuses and key in way["takes"] and key in fields:
                step[key] = recipe[key]
                kept.append(key)
                kept_keys.add(key)
    if words:
        kept.append("prompt")
    lost = ["checkpoint", *(key for key in (*repair_families.FULL, "guidance", "loras", "use_tuned_profile")
                             if key in recipe and key not in effective and key not in kept_keys
                             and (key != "loras" or "lora" not in effective))]
    target = f"{name} with checkpoint {step['checkpoint']}" if step.get("checkpoint") else name
    if same_family:
        kept_text = f" Kept: {', '.join(kept)}." if kept else ""
        line_note = (f" Note: kept settings were made for line {src_line}, while {target} is line {dst_line}."
                     if (kept_keys and src_line and dst_line and src_line != dst_line) else "")
        drop_note = f" Left out incompatible LoRA(s): {'; '.join(dropped_loras)}." if dropped_loras else ""
        line = (f"Changing from {src_name} to {target} (same family {family}).{kept_text}{line_note}{drop_note} "
                f"Source settings that do not transfer: {', '.join(lost)}.")
    else:
        line = (f"Changing from {src_name} ({recipe['engine']}) to {target} ({family}). "
                f"Left out {', '.join(lost)} because they belong to {recipe['engine']}."
                + (" The picture's prompt is kept." if words else ""))
    return line, lost


def apply(steps, find, defaults=lambda kind: {}):
    """Fill source recipes and report open or changed model choices."""
    import remove_shared

    known, lines, open_steps, changes = {}, {}, [], {}
    for step in steps:
        if not isinstance(step, dict) or not isinstance(step.get("id"), str) or not isinstance(step.get("kind"), str):
            continue
        known[step["id"]] = step
        effective = {**defaults(step["kind"]), **step}
        named = any(effective.get(key) for key in NAMES)
        if effective.get("look") or str(effective.get("engine", "")).startswith("graph:"):
            continue
        try:
            work, note = work_of(effective, find.resolve, named=named)
        except (OSError, ValueError, TypeError):
            continue            # validation says what is wrong
        if not work or not isinstance(source := step.get("input"), str):
            continue
        import edit_drafts

        if remove_shared.named(effective):
            continue                # the caller says which models draw the drafts
        if source.startswith("@") and ":" not in source.partition("/")[0]:
            try:
                recipe, why = _of_step(source[1:].partition("/")[0], known, find)
            except (KeyError, ValueError):
                continue
        else:
            recipe, why = find(source)
        whole_edit = _whole_edit(effective)
        is_removal = remove_shared.wanted(effective) and not effective.get("rejoin") and not effective.get("outline_only")
        drafted = is_removal or edit_drafts.draws(effective)
        drafts = remove_shared.removal_drafts
        src_model = (recipe.get("variant") or recipe.get("model") or recipe["engine"]) if recipe else None
        if not named and drafted:
            if src_model in drafts.ONLY_NAMED:
                why = f"{src_model} made the picture and is used only when named"
            elif recipe and (src_model not in remove_shared.supported_edit_models()
                             or repair_families.cannot(recipe["engine"], work, needs(effective))):
                why = f"{src_model} made the picture and does not fit this draft edit"
            if not recipe or why:
                step["edit_model"] = drafts.DEFAULT
                lines[step["id"]] = f"Runs on {drafts.DEFAULT}: {why or UNKNOWN}. Name edit_model or drafts to compare another model."
                continue
            if recipe.get("variant"):
                # Drafts read model before engine. Preserve the profile behind the variant.
                step["model"] = src_model
        if (whole_edit or (work == "fill" and effective.get("method") == "fill")) and recipe is None:
            if whole_edit:
                lines[step["id"]] = f"Runs on klein: {why or UNKNOWN}."
            continue    # Unknown source on an explicit fill or whole-picture edit falls back to Klein.
        if recipe and named:
            name, same = _selection(effective, recipe)
            if not same:
                try:
                    family = profiles.metadata(name)["family"]
                except (ValueError, KeyError):
                    continue    # validation reports an unknown model
                if repair_families.cannot(family, work, needs(step)):
                    continue    # validation reports an unsupported combination
                if not any(effective.get(key) for key in ("engine", "model", "variant")):
                    step["engine"] = family
                    if name != family:
                        step["model"] = name
                import contract

                line, lost = _swap_settings(step, effective, recipe, name, family, work,
                                            set(contract.FIELDS[step["kind"]].split()))
                lines[step["id"]] = line
                changes[step["id"]] = lost
                continue
            if (drafted and not (effective.get("model") or effective.get("variant"))
                    and (src_model not in remove_shared.supported_edit_models() or src_model in drafts.ONLY_NAMED)):
                # The caller named the family only. Its usual model draws where the picture's own variant cannot.
                lines[step["id"]] = f"Runs on {effective.get('engine') or 'klein'}: {src_model} made the picture and does not fit this draft edit."
                continue
        if recipe:
            cannot = repair_families.cannot(recipe["engine"], work, needs(step))
            if cannot and whole_edit:
                src = recipe.get("model") or recipe["engine"]
                lines[step["id"]] = (f"Runs on klein: {src} made the picture and cannot follow whole-picture edit instructions. "
                                     f"To keep {src}, use a mask with {src} or repaint.")
                continue
            if cannot:
                recipe, why = None, f"{recipe.get('model') or recipe['engine']} made it and {cannot}"
        if recipe:
            lines[step["id"]] = _fill(step, work, recipe) + (f" {note}" if note else "")
        elif not named:
            open_steps.append((step, work, why))
    return lines, open_steps, changes
