"""The layering building blocks as file-in, file-out steps, and the `layerise` chain over them.

Each step reads and writes plain files, so a caller can run any one alone, swap in its own masks, order or
fill, or reuse a step in another workflow. The capabilities `layerfind`, `layeredge`, `layerorder`,
`layershadow`, `layerfill`, `layerclean` and `layerexport` call these functions; `layerise` runs them in
one process and keeps every intermediate file.

Files:
- `elements.json` (`artpipe.layerelements/1`, `layer_discover.save_elements`): element rows with soft masks.
- `layerset.json` (`artpipe.layerset/1`, `LayerSet.save`): the full-canvas PNG stack with completed masks.
- Each step adds a small report JSON next to its output.

Licence facts for every engine are in `LICENCES`; plan and describe report them so the caller decides.
"""

from __future__ import annotations

import json
from pathlib import Path

import layer_signs
import pixel_layers

LICENCES = {
    "find": {"sam3": {"license": "SAM License", "commercial_use": "conditional", "commercial_outputs": "conditional",
                      "notes": "Pinned mirror; see LICENSES.md (no trade-control or military use)."}},
    "edge": {"feynobg": {"license": "Apache-2.0", "commercial_use": "yes", "commercial_outputs": "yes"},
             "birefnet_matting": {"license": "MIT", "commercial_use": "yes", "commercial_outputs": "yes"},
             "birefnet_dynamic": {"license": "MIT", "commercial_use": "yes", "commercial_outputs": "yes"},
             "pixelmatte": {"license": "Apache-2.0", "commercial_use": "yes", "commercial_outputs": "yes"},
             "birefnet": {"license": "MIT", "commercial_use": "yes", "commercial_outputs": "yes"},
             "vitmatte_base": {"license": "Apache-2.0", "commercial_use": "yes", "commercial_outputs": "yes",
                               "notes": "hustvl/vitmatte-base-distinctions-646; trimap from the segment mask band."},
             "outline_cpu": {"license": "builtin", "commercial_use": "yes", "commercial_outputs": "yes"},
             "hard": {"license": "builtin", "commercial_use": "yes", "commercial_outputs": "yes"},
             "none": {"license": "n/a"}},
    "order": {"depth_anything_v2_small": {"license": "Apache-2.0", "commercial_use": "yes",
                                          "commercial_outputs": "yes"},
              "segment": {"license": "n/a"}},
}


DRAWN = {"shared": "FLUX.2 Klein (shared fill)", "klein": "FLUX.2 Klein", "cpu": "the simple CPU fill"}


def _write(path, doc):
    import layer_saves

    return layer_saves.save_json(doc, path, indent=1, trailing_newline=True)


def load_source(path):
    import numpy as np
    from PIL import Image, ImageOps

    from depth_map import eight_bit

    with Image.open(path) as im:
        return np.asarray(eight_bit(ImageOps.exif_transpose(im)).convert("RGBA"))


def fill_engine(step, key):
    """The fill engine a layerfill (`engine`) or layerise (`fill`) step runs, a recipe's engine first."""
    import layer_fill_model
    engine = requested_fill(step, key)
    chosen = layer_fill_model.engine_for(engine, step.get("recipe"))
    if chosen not in layer_fill_model.engines():
        raise ValueError(f"recipe.engine must be one of {list(layer_fill_model.engines())}")
    return chosen


def named_engine(step, key):
    """The engine the caller chose; None for `auto` (the shipped edit model)."""
    return None if step.get(key) in (None, "auto") else step[key]


def fill_licence(engine, recipe=None):
    import layer_fill_model
    facts = layer_fill_model.licence(engine)
    import source_recipe
    if (recipe or {}).get("engine") in ("source", "shared") and recipe.get("profile"):
        import model_records
        terms = str(model_records.metadata(recipe["profile"]).get("license") or "unknown")
        free = "no" if "non-commercial" in terms.lower() else "yes" if terms != "unknown" else "unknown"
        return {"license": terms, "commercial_use": free, "commercial_outputs": free, "weights": [recipe["checkpoint"]],
                "recipe": {"model": recipe["checkpoint"], "profile": recipe["profile"], "loras": [x["file"] for x in recipe.get("loras") or []]}}
    if source_recipe.is_stock(recipe):
        return {**layer_fill_model.licence("sdxl"), "weights": ["sdxl base"], "recipe": {"model": recipe["checkpoint"], "loras": []}}
    if (recipe or {}).get("model") or (recipe or {}).get("checkpoint") or (recipe or {}).get("loras"):
        facts["recipe"] = {"model": recipe.get("model") or recipe.get("checkpoint"), "loras": [x["file"] for x in layer_fill_model.recipe_loras(recipe)],
                           "notes": "Recipe weights carry their own licences; check them before shipping."}
    return facts


def retry_licences(engine, recipe=None, check="look", retry=None):
    """Licence facts of other engines (empty: layer_fill_check is notes-only and never retries to another engine)."""
    return {}


def drawn_licence(name):
    """Licence facts of a model by the name a report gives it (`used`)."""
    import layer_fill_model
    import source_recipe
    if name in ("klein", "shared"):
        return {"engine": name, **fill_licence("shared", source_recipe.plain())}
    return {"engine": name, **layer_fill_model.licence(name)}


def clean_settings(step):
    """Hard and outline mattes skip soft cleanup unless requested."""
    hard = step.get("matte") in ("hard", "outline_cpu")
    return {
        "leftovers": (not hard) if step.get("leftovers") is None else bool(step["leftovers"]),
        "unmix": (not hard) if step.get("unmix") is None else bool(step["unmix"]),
        "specks": (not hard) if step.get("specks") is None else bool(step["specks"]),
        "fringe": False if step.get("fringe") is None else bool(step["fringe"]),
        "min_island": 16 if step.get("min_island") is None else int(step["min_island"]),
        "bleed": (0 if hard else 2) if step.get("bleed") is None else int(step["bleed"]),
    }


def _fill_label(engine, recipe):
    import source_recipe
    if engine in ("source", "shared") and source_recipe.is_stock(recipe):
        return source_recipe.drawn_by(recipe)
    if engine == "shared" and (recipe or {}).get("family") in ("sdxl", "flux") and recipe.get("checkpoint") and not recipe.get("stand_in"):
        return "source"
    if engine == "shared":
        return "klein"
    return engine


def shared_fill_spec(edit_model=None):
    """Single source of truth for shared `layerfill` edit models: engine, broker/lock groups, profile, and licence."""
    import layer_fill_shared
    import model_records

    m = str(edit_model or layer_fill_shared.DEFAULT_EDIT_MODEL).strip().lower()
    if m not in layer_fill_shared.SUPPORTED_EDIT_MODELS:
        raise ValueError(
            f"unsupported edit_model {edit_model!r}; expected one of {layer_fill_shared.SUPPORTED_EDIT_MODELS}"
        )
    table = {
        "klein": ("klein-4b", "klein", "FLUX.2 Klein", "comfy/klein", "edit", "klein", None),
        "klein-4b": ("klein-4b", "klein", "FLUX.2 Klein", "comfy/klein", "edit", "klein", None),
        "klein-base-4b": ("klein-base-4b", "klein-base-4b", "FLUX.2 Klein Base 4B", "comfy/klein", "klein-base-4b", "klein-base-4b", None),
        "klein-4b-bf16-denoiser": (
            "klein-4b-bf16-denoiser", "klein-4b-bf16-denoiser", "FLUX.2 Klein BF16",
            "comfy/klein", "edit", "klein-4b-bf16-denoiser", None,
        ),
        "klein-9b": ("klein-9b", "klein-9b", "FLUX.2 Klein 9B", "comfy/klein", "flux2-klein-9b", "klein-9b", None),
        "klein-9b-fp8-denoiser": (
            "klein-9b-fp8-denoiser", "klein-9b-fp8-denoiser", "FLUX.2 Klein 9B FP8",
            "comfy/klein", "flux2-klein-9b", "klein-9b-fp8-denoiser", None,
        ),
        "flux3-klein": (
            "flux3-klein", "flux3-klein", "FLUX.3 Klein", "comfy/klein", "flux3-klein",
            None, "comfyui/models/diffusion_models/flux3-image-klein-bf16.safetensors",
        ),
        "qwenedit": ("qwenedit", "qwenedit", "Qwen-Image-Edit", "comfy/qwenedit", "qwenedit", "qwenedit", None),
        "qwenedit-lightning8": (
            "qwenedit-lightning8", "qwenedit-lightning8", "Qwen-Image-Edit Lightning 8",
            "comfy/qwenedit", "qwenedit", "qwenedit-lightning8", None,
        ),
    }
    norm_model, eng_name, label, broker_group, lock_group, profile, model_file = table[m]
    if norm_model == "klein-4b":
        lic = {**drawn_licence("klein"), "edit_model": norm_model}
    elif norm_model == "flux3-klein":
        lic = {
            "engine": eng_name,
            "edit_model": norm_model,
            "license": "FLUX Kommunity License v1.0",
            "commercial_use": "conditional",
            "commercial_outputs": "conditional",
            "weights": ["flux3-image-klein-bf16.safetensors"],
        }
    else:
        meta = model_records.metadata(profile)
        terms = str(meta.get("license") or "unknown")
        low = terms.lower()
        free = "no" if "non-commercial" in low else ("yes" if terms != "unknown" else "unknown")
        lic = {
            "engine": eng_name,
            "edit_model": norm_model,
            "license": terms,
            "commercial_use": free,
            "commercial_outputs": free,
            "weights": [profile],
        }
    return {
        "edit_model": norm_model,
        "engine": eng_name,
        "label": label,
        "broker_group": broker_group,
        "lock_group": lock_group,
        "profile": profile,
        "file": model_file,
        "licence": lic,
    }


def _read_proposals_doc(step):
    """Load `step['proposals']` JSON if it already exists on disk at plan time (including `@RUN:step/file`); else None."""
    from paths import code_root, runtime_home

    ref = step.get("proposals")
    if not isinstance(ref, str) or not ref:
        return None
    if ref.startswith("@"):
        head, _, tail = ref[1:].partition("/")
        if ":" not in head:
            return None
        run_id, _, step_id = head.partition(":")
        if not run_id or not step_id:
            return None
        base = runtime_home / "output/artpipe" / run_id / step_id
        p = (base / tail) if tail else (base / "fill.json")
    else:
        p = Path(ref)
        if not p.is_absolute():
            p = code_root / p
    if p.is_dir():
        p = p / "fill.json"
    if not p.is_file():
        return None
    try:
        doc = json.loads(p.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) else None


def fill_replay(step):
    return bool(step.get("proposals") and (step.get("choose") is not None or step.get("choices") is not None))


def is_readonly_fill_replay(step):
    """True when a replay needs no more model work (finished report on disk, or same-job pick with 0 remaining)."""
    if not fill_replay(step):
        return False
    if getattr(step, "remaining", None) == 0:
        return True
    doc = _read_proposals_doc(step)
    if doc is None:
        return False
    seq = doc.get("sequence")
    return not (isinstance(seq, dict) and seq.get("current") and seq.get("remaining"))


def fill_generator(step):
    """Use plan-only continuation settings, without changing the step the runner receives."""
    if getattr(step, "generator", None) is not None:
        return step.generator
    if fill_replay(step):
        return {"kind": "layerfill", "edit_model": _effective_edit_model(step), "seed": step.get("seed", 17)}
    return step


def replay_licence(step):
    """Licence block for a read-only `proposals` + `choose` replay."""
    doc = _read_proposals_doc(step)
    if isinstance(doc, dict) and isinstance(drawn := doc.get("licences"), dict):       # several models drew: the taken draft counts
        picks = step.get("choices") or {None: step.get("choose")}
        by_id = {c.get("id"): c.get("engine") for c in doc.get("candidates") or () if isinstance(c, dict)}
        rows = [drawn[eng] for cid in picks.values() if (eng := by_id.get(cid)) in drawn]
        if rows:
            return dict(max(rows, key=lambda row: row.get("commercial_outputs") != "yes"))
    if isinstance(doc, dict) and isinstance(doc.get("licence"), dict):
        return dict(doc["licence"])
    gen = getattr(step, "generator", None)
    if isinstance(gen, dict) and gen.get("edit_model"):
        return dict(shared_fill_spec(gen["edit_model"])["licence"])
    return {
        "engine": "saved_proposal",
        "license": "n/a",
        "commercial_use": "yes",
        "commercial_outputs": "yes",
        "weights": [],
    }


def _uses_shared_fill(step, key):
    """True when the step uses the shared editor, including a single lift that completes named covers."""
    if step.get("kind") == "layerfill" and fill_replay(step):
        return True
    if step.get("kind") == "layerise" and step.get("behind") and step.get("mask") and step.get("over"):
        return True
    if named_engine(step, key) not in (None, "source", "shared"):
        return False
    return step.get("kind") == "layerfill" or step.get("edit_model") is not None


def _effective_edit_model(step):
    """Edit model for shared `layerfill` (step field, else saved proposals' edit_model, else default)."""
    if step.get("edit_model") is not None:
        return step["edit_model"]
    doc = _read_proposals_doc(step)
    if isinstance(doc, dict) and doc.get("edit_model"):
        return doc["edit_model"]
    return None


def fill_plan(step):
    """Single source of truth for `layerfill` plan needs, licence, missing-model step, and plan notes."""
    import layer_fill_model
    import registry

    filled = step if step.get("kind") == "layerfill" else {**step, "kind": "layerfill"}
    if isinstance(step, registry.CPUFill):
        return {
            "needs": {},
            "licence": {"engine": "cpu", **fill_licence("cpu", None)},
            "notes": ["The set has one layer, so no other layer hides any of its pixels and there is nothing to generate."],
            "missing_step": None,
        }
    if is_readonly_fill_replay(step):
        return {
            "needs": {},
            "licence": replay_licence(step),
            "notes": ["Applies the chosen saved candidate from proposals without re-running the fill model."],
            "missing_step": None,
        }
    if fill_replay(step):
        gen = fill_generator(step)
        spec = shared_fill_spec(_effective_edit_model(gen))
        if isinstance(step, registry.FillResume):
            note = (f"The fill model is decided on resume, so the plan reserves for {spec['engine']}."
                    if step.pending_model else
                    f"The fill resume reserves for {spec['engine']} using the earlier step's model requirements.")
            notes = [note]
        elif _read_proposals_doc(step) is None:
            notes = [f"The fill model is decided on resume, so the plan reserves for {spec['engine']}."]
        else:
            notes = [
                fill_plan_summary(gen, "engine"),
                "Only the completed layers show which pixels are fully hidden and need generating, so the model is "
                "required in advance. Use engine=cpu for a fill without model generation.",
            ]
        return {
            "needs": {"group": spec["broker_group"]},
            "licence": dict(spec["licence"]),
            "notes": notes,
            "missing_step": gen,
        }
    if named_engine(filled, "engine") == "cpu":
        return {
            "needs": {"group": "cpu"},
            "licence": {"engine": "cpu", **fill_licence("cpu", None)},
            "notes": [],
            "missing_step": None,
        }
    if _uses_shared_fill(filled, "engine"):
        import removal_drafts

        spec = shared_fill_spec(removal_drafts.models(filled, _effective_edit_model(filled))[0])
        notes = removal_drafts.notes(filled, _effective_edit_model(filled))
        if filled.get("engine") == "source":
            notes.append(layer_fill_model.SOURCE_ALIAS_NOTE)
        notes.extend([
            fill_plan_summary(filled, "engine"),
            "Only the completed layers show which pixels are fully hidden and need generating, so the model is "
            "required in advance. Use engine=cpu for a fill without model generation.",
        ])
        return {
            "needs": {"group": spec["broker_group"]},
            "licence": dict(spec["licence"]),
            "notes": notes,
            "missing_step": filled,
        }
    resolved = planned(filled, "engine")
    eng = fill_engine(resolved, "engine")
    label = _fill_label(eng, resolved.get("recipe"))
    lic = {"engine": label, **fill_licence(eng, resolved.get("recipe"))}
    others = retry_licences(eng, resolved.get("recipe"), filled.get("check", "look"), filled.get("retry"))
    if others:
        lic["retries"] = others
    return {
        "needs": layer_fill_model.needs(eng, resolved),
        "licence": lic,
        "notes": [
            fill_plan_summary(filled, "engine"),
            "Only the completed layers show which pixels are fully hidden and need generating, so the model is "
            "required in advance. Use engine=cpu for a fill without model generation.",
        ],
        "missing_step": filled,
    }


def fill_plan_summary(step, key):
    """Model and settings of the fill, with the fields a caller can change."""
    step = fill_generator(step)
    if _uses_shared_fill(step, key):
        import removal_drafts

        spec = shared_fill_spec(removal_drafts.models(step, _effective_edit_model(step))[0])
        fields = {"seed": step.get("seed", 17), "edit_model": spec["edit_model"],
                  "unattended": bool(step.get("unattended", False))}
        values = ", ".join(f"{field}={json.dumps(value)}" for field, value in fields.items())
        return f"Fill uses {spec['label']} ({key}={step.get(key, 'auto')}, edit_model={spec['edit_model']}). Settings: {values}."
    resolved = planned(step, key)
    engine = _fill_label(fill_engine(resolved, key), resolved.get("recipe"))
    name = DRAWN.get(engine, engine)
    if engine == "source":
        name = (resolved.get("recipe") or {}).get("checkpoint") or "the picture's own model"
    fields = {"seed": step.get("seed", 17)}
    if key == "fill" and in_rounds(step):
        fields.update(look=step.get("look", True), depth=takes_depth(step))
    elif key == "fill":
        fields.update(matte=step.get("matte", "feynobg"), depth=step.get("depth", True),
                      shadows=step.get("shadows", "layer"), **clean_settings(step))
    else:
        fields.update(check=step.get("check", "look"), leftovers=step.get("leftovers", True))
    values = ", ".join(f"{field}={json.dumps(value)}" for field, value in fields.items())
    return f"Fill uses {name} ({key}={step.get(key, 'auto')}). Settings: {values}."


def requested_fill(step, key):
    """Check fields that resource and licence selection read before validation."""
    import layer_fill_model

    raw = named_engine(step, key)
    if raw == "klein" and step.get("kind") == "layerise" and in_rounds(step):
        raw = "shared"
    if raw is not None:
        if msg := layer_fill_model.removed_message(raw):
            raise ValueError(msg)
    engine = layer_fill_model.normalize_engine(raw) if raw is not None else layer_fill_model.DEFAULT_ENGINE
    if engine not in layer_fill_model.engines():
        raise ValueError(f"{key} must be one of ['auto', 'source', {', '.join(map(repr, layer_fill_model.engines()))}]")
    if step.get("recipe") is not None and not isinstance(step["recipe"], dict):
        raise ValueError("recipe must be an object, for example {\"size\": [512, 512]}")
    return engine


def check_drafts(step):
    """The asks of a layerfill, held against the layers it names."""
    import removal_drafts

    wanted = step.get("layers") or ([step["layer"]] if step.get("layer") else ())
    return removal_drafts.check(step, removals=wanted)


def check_fill(step, key):
    """Plan-time check of a step's fill engine, edit_model, and recipe."""
    import layer_fill_model
    import removal_drafts
    engine = requested_fill(step, key)
    raw = named_engine(step, key)
    eff = "shared" if raw == "klein" and step.get("kind") == "layerise" and in_rounds(step) else raw
    allowed = "'auto', 'source' or 'klein'" if step.get("kind") == "layerise" and in_rounds(step) else "'auto' or 'source'"
    if step.get("redraw") is not None:
        if step.get("choose") is not None or step.get("choices") is not None:
            raise ValueError("redraw draws first. Look at its sheet and choose in the next step, with that step in `proposals`.")
        if eff not in (None, "source", "shared"):
            raise ValueError(f"redraw applies only when {key} is {allowed}")
        removal_drafts.check(step)
        return
    if fill_replay(step):
        if eff not in (None, "source", "shared"):
            raise ValueError(
                f"Saved fill proposals cannot be resumed with {key}={raw!r}; "
                f"omit {key} (or use 'auto') and optionally set edit_model."
            )
        check_drafts(step)
        return
    if named_drafts := [k for k in removal_drafts.FIELDS if step.get(k) is not None]:
        if eff not in (None, "source", "shared"):
            raise ValueError(f"{', '.join(named_drafts)} appl{'y' if len(named_drafts) > 1 else 'ies'} only when {key} is {allowed}")
        check_drafts(step)
    problem = layer_fill_model.check_recipe(step.get("recipe"), engine)
    if problem:
        raise ValueError(problem)
    chosen = layer_fill_model.engine_for(engine, step.get("recipe"))
    retry = step.get("retry")
    if retry is not None and (not isinstance(retry, list) or any(r not in layer_fill_model.RETRY for r in retry)):
        raise ValueError(f"retry must be a list from {list(layer_fill_model.RETRY)}")
    if layer_fill_model.registered().get(chosen, {}).get("requires_recipe") and not step.get("recipe") \
            and chosen not in ("source", "shared"):         # its recipe is read from the picture when the step runs
        raise ValueError(f"fill engine {chosen} needs a recipe")


def planned(step, key):
    """The step with the recipe its picture's settings will give, when the file is already there to read."""
    from paths import code_root
    import source_recipe
    requested_fill(step, key)
    path = step.get("settings") or step.get("input")
    if named_engine(step, key) not in (None, "source", "shared") or step.get("recipe"):
        return step
    if not isinstance(path, str) or not (code_root / path).is_file():
        return {**step, "recipe": source_recipe.plain()}
    try:
        recipe, _ = own_recipe(step, key, code_root / path, lambda p: code_root / p, online=False)
    except FileNotFoundError:                               # `not_here` tells it and stops the run
        recipe = source_recipe.plain()
    return {**step, "recipe": recipe} if recipe else step


WEIGHTS = {"klein": "edit", "shared": "edit"}      # lock groups


def not_here(step, key):
    """(lock group, what is wrong, what else can be done) for each model the chosen fill cannot run without. `run` stops
    on it before any work; nothing else is chosen instead."""
    import model_profiles
    from paths import code_root, loader_path, runtime_home

    if is_readonly_fill_replay(step):
        return
    step = fill_generator(step)
    chosen = named_engine(step, key)
    path = step.get("settings") or step.get("input")
    if chosen == "source" and not step.get("recipe") and isinstance(path, str) and (code_root / path).is_file():
        try:
            own_recipe(step, key, code_root / path, lambda p: code_root / p, online=False)
        except FileNotFoundError as exc:
            yield "own model", str(exc), "Name another way."
            return
    if _uses_shared_fill(step, key):
        import removal_drafts

        for name in removal_drafts.models(step, _effective_edit_model(step)):
            spec = shared_fill_spec(name)
            if spec["profile"] is not None:
                here = model_profiles.installed(spec["profile"])
            else:
                here = loader_path(runtime_home, spec["file"]).is_file()
            if not here:
                yield spec["lock_group"], f"{spec['label']} generates the hidden areas here and is not installed", "Name another way."
        return
    step = planned(step, key)
    engine, recipe = fill_engine(step, key), step.get("recipe") or {}
    fam = str(recipe.get("family") or "klein").lower()
    if engine == "shared" and fam == "klein":
        if not model_profiles.installed("klein"):
            yield WEIGHTS["klein"], "FLUX.2 Klein generates the hidden areas here and is not installed", "Name another way."
    elif engine == "shared" and fam == "sdxl" and not recipe.get("checkpoint"):
        if not model_profiles.installed("sdxl"):
            yield "sdxl", "SDXL generates the hidden areas here and is not installed", "Name another way."


def weights(step, key, locks):
    """Pinned files of the model that paints here. Install and doctor name and check them also when they are on disk."""
    import model_profiles
    import removal_drafts

    if is_readonly_fill_replay(step):
        return []
    step = fill_generator(step)
    if _uses_shared_fill(step, key):
        return removal_drafts.weights(removal_drafts.models(step, _effective_edit_model(step)), locks)
    if named_engine(step, key) == "source":        # the picture's own model is read from the picture
        return []
    step = planned(step, key)
    recipe = step.get("recipe") or {}
    family = str(recipe.get("family") or "klein").lower()
    if fill_engine(step, key) != "shared" or family not in ("klein", "sdxl") or family == "sdxl" and recipe.get("checkpoint"):
        return []
    return model_profiles.weight_rows({family: model_profiles.load(family)}, locks)


def _own(step, key, picture, resolve, *, layers=None):
    """`own_recipe` inside a run: a model of the picture that is not here stops the step before any work."""
    import ways
    try:
        return own_recipe(step, key, picture, resolve, layers=layers)
    except FileNotFoundError as exc:
        return ways.stop(step, str(exc))


def _drawn(step, *args, **kwargs):
    """`fill` inside a run: an engine that fails stops the step, no other way takes its place."""
    import layer_fill_model
    import ways
    try:
        return fill(*args, **kwargs)
    except layer_fill_model.EngineFailed as exc:
        return ways.stop(step, str(exc))


def fill_needs(step, key):
    import layer_fill_model
    if step.get("kind") == "layerfill" or key == "engine":
        return fill_plan(step)["needs"]
    if step.get("kind") == "layerise" and (step.get("edit_model") or _uses_shared_fill(step, key)):
        if step.get("drafts") and step.get("over"):
            import removal_drafts

            groups = [shared_fill_spec(model)["broker_group"] for model in removal_drafts.models(step)]
            return {"group": "comfy/qwenedit" if "comfy/qwenedit" in groups else groups[0]}
        return {"group": shared_fill_spec(step.get("edit_model"))["broker_group"]}
    step = planned(step, key)
    return layer_fill_model.needs(fill_engine(step, key), step)


def licences(step):
    """Licence facts of the engines a step (or a layerise step) will use."""
    kind = step["kind"]
    facts = {}
    if kind in ("layerfind", "layerise"):
        facts["find"] = {"engine": "sam3", **LICENCES["find"]["sam3"]}
    if kind == "layeredge" or (kind == "layerise" and not in_rounds(step) and step.get("matte", "feynobg") != "none"):
        eng = step.get("engine" if kind == "layeredge" else "matte", "feynobg")
        facts["edge"] = {"engine": eng, **LICENCES["edge"].get(eng, {})}
    if (kind == "layerise" and (not in_rounds(step) or takes_depth(step))) or (kind == "layerorder" and step.get("depth")):
        facts["order"] = {"engine": "depth_anything_v2_small", **LICENCES["order"]["depth_anything_v2_small"]}
    if kind == "layerfill":
        facts["fill"] = fill_plan(step)["licence"]
        return facts
    if kind == "layerise":
        key = "fill"
        if _uses_shared_fill(step, key):
            spec = shared_fill_spec(_effective_edit_model(step))
            facts["fill"] = dict(spec["licence"])
            if step.get("drafts") or step.get("cover_takes"):
                import removal_drafts

                models = removal_drafts.models(step, spec["edit_model"]) if not step.get("cover_takes") or step.get("drafts") else []
                models.extend(take["edit_model"] for take in step.get("cover_takes") or ())
                entries = [shared_fill_spec(model)["licence"] for model in dict.fromkeys(models)]
                if entries:
                    order = {"yes": 0, "conditional": 1, "unknown": 2, "no": 3}
                    facts["fill"] = dict(max(entries, key=lambda row: order.get(row.get("commercial_outputs"), 2)))
                facts["fill"]["drafts"] = removal_drafts.licences(dict.fromkeys(models))
            return facts
        step = planned(step, key)
        eng = fill_engine(step, key)
        label = _fill_label(eng, step.get("recipe"))
        facts["fill"] = {"engine": label, **fill_licence(eng, step.get("recipe"))}
        others = retry_licences(eng, step.get("recipe"), step.get("check", "look"), step.get("retry"))
        if others:
            facts["fill"]["retries"] = others
    return facts


# -- steps on objects -----------------------------------------------------------------------------
def find(source_path, workdir, *, profile="coarse", elements=None, shadows=True, engine="sam3", priority=1,
         fallback="auto", vision=False, instances=False, prompt=None, tiles=False):
    """Discover element rows in one image (`layer_discover.discover`), with the out-of-vocabulary fallback."""
    import layer_discover

    found = layer_discover.discover([source_path], profile=profile, elements=elements, shadows=shadows,
                                    out_root=Path(workdir), engine=engine, priority=priority, fallback=fallback,
                                    vision=vision, instances=instances, prompts=[prompt] if prompt else None,
                                    tiles=tiles)[0]
    from layer_fields import strata

    rows = found["elements"]
    names = {r["key"]: r["name"] for r in rows if (r.get("key") and sum(p.get("key") == r["key"] for p in rows) == 1)}
    pairs = [(names[r["over"]], names[r["under"]]) for r in found.get("segment", {}).get("overlaps", ())
             if r.get("cue") in ("visible_boundary", "overlap_appearance") and r["over"] in names and r["under"] in names]
    rows = strata(rows, pairs)
    return rows, {"engine": engine, "profile": profile, "elements": len(rows), "names": [r["name"] for r in rows],
                  "sources": {r["name"]: r.get("source", "vocabulary") for r in rows}, **found.get("discovery", {})}


def split(source_path, within, parts, workdir, *, element=None, engine="sam3", priority=1):
    """Named sub-parts of already found elements (`part_split.split_parts`). Returns the found rows followed by
    the part rows, and a report with the parts not found (`missing`) and pieces dropped outside their parent."""
    from PIL import Image, ImageOps

    import layer_discover
    import part_split

    with Image.open(source_path) as image:
        size = ImageOps.exif_transpose(image).size
    rows, _ = layer_discover.load_elements(within, size=size)
    parts_rows, report = part_split.split_parts(source_path, rows, parts, element=element, out_dir=Path(workdir),
                                                engine=engine, priority=priority)
    out = rows + [dict(r, role_source="default") for r in parts_rows]
    return out, {"engine": engine, "mode": "part_split", "elements": len(out), "names": [r["name"] for r in out],
                 "sources": {r["name"]: r.get("source", "vocabulary") for r in out},
                 "parts": [r["name"] for r in parts_rows], "missing": report["missing"],
                 "outside": report["outside"], "joined": report.get("joined", []), "crops": report["elements"]}


def stands_on(thing, rows):
    """Name of the element row that `thing` (bool mask) stands on, or None: the element meets its base and not its top. A
    hand that touches the scales on a counter does not carry them; a sword before a bush has the bush all round it."""
    import numpy as np

    ys, xs = np.nonzero(thing)
    slab, gap = max(2, round(0.15 * (np.ptp(ys) + 1))), max(3, round(0.006 * max(thing.shape)))

    def meets(mask, cols, edge, step):
        """Share of the columns `cols` with `mask` just past the outermost pixel of the thing (`edge`), towards `step`."""
        return np.mean([mask[max(0, min(e + step, e + step * gap)):max(e + step, e + step * gap) + 1, c].any() for c, e in zip(cols, edge)])

    low, high = np.unique(xs[ys > ys.max() - slab]), np.unique(xs[ys < ys.min() + slab])
    bottom, top = [ys[xs == c].max() for c in low], [ys[xs == c].min() for c in high]
    for r in rows:
        if r["role"] != "element":
            continue
        mask = (r["mask"] > 0.5) & ~thing
        if meets(mask, low, bottom, 1) >= 0.6 and meets(mask, high, top, -1) <= 0.2:
            return r["name"]
    return None


def carried_requests(elements):
    """Read named links to a figure from layerise's extra element requests."""
    from layer_discover import _layer_name
    from paths import valid_layer_name

    requests = {}
    for item in elements or ():
        if not isinstance(item, dict) or "carried_by" not in item:
            continue
        name, figure = item.get("name"), item["carried_by"]
        if (not all(valid_layer_name(n) for n in (name, figure))
                or _layer_name(name, "") != name
                or name == figure or name in requests or item.get("role", "element") != "element"):
            raise ValueError("A carried element needs a unique name, role element and a different carried_by figure name")
        requests[name] = figure
    return requests


def follow_figure(requested, rows):
    """A robot or cat-eared person was once called animal. Requests that still say so mean the figure."""
    figures = {r["name"] for r in rows if r["role"] == "figure"}
    old = "animal" not in figures and "figure" in figures
    return {name: "figure" if old and figure == "animal" else figure for name, figure in requested.items()}


def _claim_carried(rows, figure, part):
    """Give an explicitly named part one owner before ordering and fill."""
    import numpy as np
    import part_own

    name = figure["name"]
    mask = part["mask"] > 0.5
    for row in rows:
        if row is part:
            continue
        owner = row.get("figure")
        if (row.get("carried_mask") or (row["role"] == "figure" and row is not figure)
                or (row["role"] == "part" and (owner != name
                    or part_own.part_kind(row) in ("hand", "face", "head", "hair")))):
            mask &= row["mask"] <= 0.5
    if not mask.any() or not ((figure["mask"] > 0.5) & ~mask).any():
        return False
    for row in rows[:]:
        if (row is part or row["role"] not in ("element", "figure", "part")
                or not any(row.get(key) is not None and row[key][mask].any() for key in ("mask", "alpha"))):
            continue
        for key in ("mask", "alpha"):
            if row.get(key) is not None and row[key][mask].any():
                row[key] = np.where(mask, 0, row[key])
        remaining = row["mask"] > 0.5 / 255
        if remaining.any():
            row["box"] = part_own._box(remaining)
        else:
            rows[:] = [r for r in rows if r is not row]
    part.pop("alpha", None)
    part.update(mask=mask.astype(np.float32), box=part_own._box(mask), role="part", kind="part",
                figure=name, carried_mask=True)
    return True


def carried(source_path, source, rows, workdir, *, finder=None, pose=None, requested=None):
    """Separate confirmed named parts and include automatic finds in the figure's silhouette."""
    import numpy as np
    from layer_discover import SAME_IOU, _iou
    import part_held
    import part_own
    import part_people

    report, rgb = {"things": [], "findings": []}, np.ascontiguousarray(source[..., :3])
    requested = requested or {}
    named_masks = {}
    figures = [r for r in rows if r["role"] == "figure"]
    for name, carrier in requested.items():
        candidates = [r for r in rows if r["name"] == name or r.get("was") == name]
        owners = [r for r in figures if r["name"] == carrier]
        if len(candidates) == len(owners) == 1:
            row, fig = candidates[0], owners[0]
            target, whole = row["mask"] > 0.5, fig["mask"] > 0.5
            named_find = row["role"] == "element" and row.get("source") == "caller"
            if named_find:
                named_masks.setdefault(carrier, []).append(target)
            # The mask for the named fabric can end short of the hand or its pole.
            box = part_own._box(whole)
            reach = max(3, round(0.05 * max(box[2] - box[0], box[3] - box[1]))) if box else 3
            import layer_own
            if (named_find and (row.get("score") or 0) >= part_held.FOUND
                    and target.sum() <= 1.5 * whole.sum() and (target & layer_own.grow(whole, reach)).any()):
                if _claim_carried(rows, fig, row):
                    report["things"].append({"name": name, "figure": carrier, "score": row["score"], "box": row["box"]})
                    continue
        report["findings"].append(f"{name}: no confirmed mask for a part carried by {carrier}. The requested item stays as found.")

    pose = pose or part_people.Pose()
    owned = [r["mask"] > 0.5 for r in rows if r.get("carried_mask")]
    for fig in figures:
        parts = [r for r in rows if r["role"] == "part" and r.get("figure") == fig["name"] and not r.get("carried_mask")]
        whole = fig["mask"] > 0.5
        if not parts or (all(part_own.part_kind(p) for p in parts) and not part_held.arm_rows(parts, {})):
            continue
        points = pose.points(rgb, whole)
        if not part_held.arm_rows(parts, points):
            continue
        taken = np.any([whole & False, *owned, *(o["mask"] > 0.5 for o in figures if o is not fig)], axis=0)
        limbs = [{"name": p["name"], "part": p.get("part"), "mask": (p["mask"] > 0.5) & whole} for p in parts]
        body = {"name": f"{fig['name']}_{part_own.BODY}", "mask": whole & ~np.any([p["mask"] for p in limbs], axis=0)}
        look = finder or part_held.finder(Path(workdir) / fig["name"])
        try:
            found = look(source_path, whole)
        except FileNotFoundError as exc:
            report["findings"].append(f"{fig['name']}: the finder for held and worn items is unavailable ({exc}). "
                                      "Some items may stay in the scene.")
            continue
        if named := named_masks.get(fig["name"]):
            # Compare whole detections before masking so a second cut does not keep the first one's fringe.
            found = {phrase: [(score, mask) for score, mask in hits
                             if phrase == part_held.HAND or not any(_iou(mask, m) >= SAME_IOU for m in named)]
                     for phrase, hits in found.items()}
        things, doubts = part_held.pick(rgb, found, [body, *limbs], points, others=taken)
        report["findings"] += doubts
        for t in things:
            mask, names = t["mask"], {r["name"] for r in rows}
            if not t["worn"] and (base := stands_on(mask, rows)):
                report["findings"].append(f"held: {t['by'][0]} touches a thing that stands on {base}; it stays in the scene")
                continue
            for r in [r for r in rows if r["role"] in ("element", "part")]:
                both = (r["mask"] > 0.5) & mask
                if r["role"] == "element" and both.sum() > 0.5 * (r["mask"] > 0.5).sum():
                    rows[:] = [o for o in rows if o is not r]                   # the same thing under another name
                elif both.any():
                    r["mask"] = np.where(mask, 0, r["mask"]).astype(np.float32)
            fig["mask"] = np.maximum(fig["mask"], mask.astype(np.float32))
            fig["box"] = part_own._box(fig["mask"] > 0.5)
            word = "worn" if t["worn"] else "held"
            if not t["worn"]:
                name = next(n for n in (word, *(f"{word}_{k}" for k in range(2, 99))) if n not in names)
                rows.append({"key": name, "kind": "part", "name": name, "role": "part", "mask": mask.astype(np.float32),
                             "score": t["score"], "figure": fig["name"], "part": None, "side": None, "rank": 44,
                             "box": part_own._box(mask), "segment_layer": None, "source": "part_held",
                             "stratum": "front", "parent": fig["name"],
                             "held_by": [p["name"] for p in parts if p["name"] in t["by"]]})
            report["things"].append({"name": word, "figure": fig["name"], "score": round(t["score"], 3),
                                     "held_by": t["by"], "box": part_own._box(mask)})
    if pose.missing:
        report["pose_missing"] = pose.missing
    return report


def under_hands(layers):
    """A held thing lies on the arm and under the fingers that close round it."""
    by_name = {layer.name: layer for layer in layers.layers}
    tree = {r["name"]: r for r in (layers.tree or {}).get("parts", ())}
    for la in layers.layers:
        hands = [by_name[n].z for n in tree.get(la.name, {}).get("held_by", ())
                 if n in by_name and by_name[n].group == la.group]
        if hands:
            la.z = min(hands) - 0.5
    return layers


def edge(source, rows, workdir, *, engine="feynobg", priority=1):
    """Refine figure and element edges with a matting engine (`layer_matte.refine`); rows change in place."""
    import layer_matte

    if engine == "none":
        return rows, {"engine": "none"}
    # These mattes allocate visible coverage among layers. A standalone cutout cleaner
    # cannot decide which layer should receive any alpha it takes away.
    report = layer_matte.refine([(source, rows)], engine=engine, workdir=Path(workdir), priority=priority, clean_haze=False)
    return rows, {"engine": engine, "report": report[0] if isinstance(report, list) and report else report}


def order(source, rows, *, profile="coarse", depth=True, name="layers", depth_map=None, source_path=None,
          priority=1, cue=None, strata=False, tree=None, infer_order=False, pixel_art=None):
    """Order the elements and partition the visible pixels (`layer_build.assemble`)."""
    import layer_build
    import layer_depth

    if depth and depth_map is None:
        depth_map = layer_depth.estimate([source_path], priority=priority)[0]
    layers, report = layer_build.assemble(source, rows, profile=profile, name=name, depth=depth_map if depth else None,
                                          cue=cue, strata=strata, tree=tree, infer_order=infer_order, pixel_art=pixel_art)
    if depth_map is not None:
        layers.depth = depth_map
    report["depth"] = "depth_anything_v2_small" if (depth or depth_map is not None) else "segment"
    return layers, report


def shadow(layers, source, rows, *, mode="layer"):
    import layer_fields
    import layer_shadow

    casts = [r for r in rows if r["role"] == "shadow"]
    if layers.tree is not None:
        casts = layer_shadow.on_receivers(layers, casts)
    layers, report = layer_shadow.split(layers, source, casts, mode=mode)
    if mode == "layer" and report and layers.tree is not None:
        layer_shadow.attach_tree(layers, report)
    else:
        layer_fields.shadow_fields(layers, report)
    return layers, report


def own_recipe(step, key, picture, resolve, online=True, *, layers=None):
    """(recipe, facts). By default every fill is drawn by the shipped edit model (`source_recipe.plain`): it sees the whole
    picture and drew better backgrounds than the pictures' own models. Engine `source` asks for the picture's own model
    read from its settings, from the carried `layers.source['recipe']`, or from the `settings` file that carries them.
    A picture without settings, or with a model no graph here can run, gets the shipped model, and the facts say so.
    Settings that name a model which only is not installed raise FileNotFoundError: what is installed never picks the method."""
    import source_recipe

    chosen = named_engine(step, key)
    if step.get("recipe") or chosen not in (None, "source", "shared"):
        return step.get("recipe"), None
    if chosen in (None, "shared"):
        return source_recipe.plain(), None
    carried = None
    if layers is not None and not step.get("settings"):
        carried = (layers.source or {}).get("recipe") or ((layers.tree or {}).get("recipe"))
    if isinstance(carried, dict) and "engine" in carried and "family" in carried:
        recipe = carried
    else:
        source = resolve(step["settings"]) if step.get("settings") else picture
        if source is None:
            return source_recipe.plain(), {"found": False}
        try:
            recipe = source_recipe.from_image(source, online=online)
        except (OSError, ValueError) as exc:
            return source_recipe.plain(), {"found": False, "error": str(exc)[:200]}
    if recipe is None:
        return source_recipe.plain(), {"found": False}
    facts = {"found": True, "engine": recipe["engine"], "family": recipe["family"], **(recipe.get("facts") or {})}
    lost = next((m for m in facts.get("missing", []) if m["kind"] == "checkpoint" and m["why"] != source_recipe.SHIPPED_BUILD), None)
    if lost and lost["why"] == source_recipe.UNNAMED:      # another model of its family is not the picture's own
        facts["engine"] = None
        return source_recipe.plain(), facts
    if lost and recipe["family"]:
        raise FileNotFoundError(f"The picture's own model, {lost.get('name') or lost.get('version') or 'unnamed'}, is not here ({lost['why']})")
    return (recipe if recipe["engine"] else source_recipe.plain()), facts


def drawn_with(settings, model):
    """Add which engine drew how many layers, and why the picture's own model drew none, to the settings facts."""
    if not settings or not model:
        return settings
    used = {}
    for row in model.values():
        used[row.get("used")] = used.get(row.get("used"), 0) + 1
    settings = {**settings, "layers": used}
    first = [t for row in model.values() for t in row.get("tried", []) if t.get("engine") == "source"]
    if first and "source" not in used:
        settings["own_model_not_used"] = next((t["error"] for t in first if t.get("error")),
                                              "every fill was rejected: " + ", ".join(sorted({w for t in first for w in t["why"]})))
    return settings


def failed_fills(model):
    """[{layers, why, plate}] of the fills whose every try was rejected; they keep the simple CPU fill."""
    groups = {}
    for name, row in (model or {}).items():
        why = [w for w in row.get("why", []) if w != "ok"]
        if why and row.get("used") in (None, "cpu"):
            error = next((t["error"] for t in reversed(row.get("tried", [])) if t.get("error")), None)
            plate = any("cause" in t for t in row.get("tried", []))
            groups.setdefault((plate, tuple(why), error), []).append(name)
    return [{"layers": sorted(names), "why": list(why), "plate": plate, **({"error": error} if error else {})}
            for (plate, why, error), names in groups.items()]


def fill_warnings(engine, settings, failed, model=None, recipe=None, outline=None):
    """What a caller must know about a fill, in plain sentences. `settings` is None when the job named the engine."""
    import layer_fill_check
    import source_recipe

    out = []
    if source_recipe.is_stock(recipe):
        engine = DRAWN[source_recipe.drawn_by(recipe)]
    by = {}                                             # which model drew what, not which was planned
    for name, row in (model or {}).items():
        by.setdefault(DRAWN.get(row.get("used"), row.get("used")), []).append(name)
    if any(k not in (None, DRAWN["cpu"], "source") for k in by):
        engine = "; ".join(f"{k} ({', '.join(sorted(v))})" for k, v in sorted(by.items(), key=str)
                           if k not in (None, DRAWN["cpu"], "source"))
    if (outline or 0) > layer_fill_check.OUTLINE:
        out.append(f"The removed subject's outline still shows along {outline:.0%} of its edge in the backdrop.")
    if settings is not None:
        missing = [f"{m.get('kind', 'part')} {m.get('name')} ({m.get('why', 'not found')})" for m in settings.get("missing", [])]
        if not settings.get("found"):
            why = f" ({settings['error']})" if settings.get("error") else ""
            out.append(f"No generation settings found{why}: filled with {engine}, not the picture's own model.")
        elif not settings.get("engine"):
            out.append(f"The picture's own model is not usable here: filled with {engine}. Missing: "
                       + (", ".join(missing) or "a supported model family") + ".")
        else:
            if settings.get("own_model_not_used"):
                out.append(f"The picture's own model generated nothing: {settings['own_model_not_used']}. Filled with {engine}.")
            elif any(k not in (None, DRAWN["cpu"], "source") for k in by) and not source_recipe.is_stock(recipe):
                out.append(f"Some layers were not generated by the picture's own model but by {engine}.")
            if missing:
                out.append("Filled without these parts of the picture's setup: " + ", ".join(missing) + ".")
    behind = sorted(name for name, row in (model or {}).items() if row.get("behind") == "cpu")
    if behind:
        out.append("Simple CPU fill kept where other scene layers hide " + ", ".join(behind)
                   + "; it shows only when those layers are moved.")
    for row in failed:
        what = "FAILED backdrop fill" if row["plate"] else "FAILED fill"
        out.append(f"{what}, simple CPU fill kept: {', '.join(row['layers'])} ({', '.join(row['why'])}{': ' + row['error'] if row.get('error') else ''}).")
    if any(t.get("facts", {}).get("look_error") for row in (model or {}).values() for t in row.get("tried", [])):
        out.append("The look for people and animals did not run; look at the backdrop yourself.")
    return out


def renamed_warnings(report):
    return [f"Two layers were both named {row['was']}. One is now {row['name']}; check which is which."
            for row in report.get("renamed", [])]


def warnings(dest):
    """The warnings a layerfill or layerise step wrote, for the run's result."""
    path = Path(dest) / ("fill.json" if (Path(dest) / "fill.json").is_file() else "report.json")
    return json.loads(path.read_text(encoding="utf-8")).get("warnings", []) if path.is_file() else []


def fill_reach(layers, reach=None):
    import layer_fill
    return round(max(layers.width, layers.height) * layer_fill.REACH) if reach is None else reach


def guessed(layers, solid, moved):
    """Where subject layers were given shape under something in front of them: [{"layer", "under", "boxes"}]."""
    import layer_leftover

    rows = []
    for name, own in solid.items():
        la = layers.get(name)
        new = (la.alpha > 127) & (own == 0)
        if moved:
            new &= ~moved["mask"]
        above = {o.name: o.alpha > 127 for o in layers.layers if o.z > la.z and o.blend == "normal" and o.name not in solid}
        new &= sum(above.values(), new & False)
        boxes = layer_leftover.places(new)
        if boxes:
            rows.append({"layer": name, "under": sorted(n for n, m in above.items() if (m & new).any()), "boxes": boxes})
    return rows


def place_warnings(report):
    """The places of a fill a caller should look at; boxes are x, y, width, height in px."""
    say = lambda boxes: "; ".join(", ".join(map(str, b)) for b in boxes)  # noqa: E731
    out = [f"The shape of {row['layer']} under {', '.join(row['under'])} is a guess at {say(row['boxes'])} (x, y, width, "
           "height); it shows when that layer is moved." for row in report.get("guessed", [])]
    out += [f"The hidden part of {row['layer']} at {say(row['boxes'])} (x, y, width, height) could not be guessed; it is "
            "left open and shows when what is in front is moved." for row in report.get("left_open", [])]
    out += [f"Whether {row['under']} stands before or behind {row['layer']} is unclear at {say(row['boxes'])} (x, y, width, "
            "height); no hidden shape was guessed there." for row in report.get("unclear", [])]
    veil = (report.get("leftovers") or {}).get("see_through")
    if veil:
        out.append(f"The subject's layers are see-through at {say(veil)} (x, y, width, height): glow or hair, or a piece "
                   "of something it touches. Look there.")
    return out


def assert_rest_exact(layers, source, *, step_name="step", limit=1):
    """Compare the layer stack at rest against `source`; more than `limit`/255 raises with the place and saves nothing."""
    import layer_cleanup

    rest = layer_cleanup.rest_error(layers, source)
    if not rest.get("ok", True) or int(rest.get("max", 0)) > limit:
        raise ValueError(
            f"{step_name}: picture at rest differs by {rest['max']} of 255 at {rest['over']} pixels "
            f"in {rest['at']}; nothing saved."
        )
    return rest


def _snapshot_painted(layers):
    """Keep pre-existing painted (`made > 0`) pixels per layer so later steps take them over untouched."""
    import copy
    import numpy as np

    snap = {}
    for la in layers.layers:
        if la.made is not None and bool((la.made > 0).any()):
            snap[la.name] = (la.rgba.copy(), la.made.copy(), copy.deepcopy(la.ways))
    return snap


def _restore_painted(layers, snap, *, allow_overwrite_mask=None):
    """Restore previously painted pixels except where `allow_overwrite_mask` explicitly replaces that place."""
    import copy
    import numpy as np
    import layer_cleanup

    for name, (old_rgba, old_made, old_ways) in (snap or {}).items():
        if name not in layers.names():
            continue
        la = layers.get(name)
        keep = (old_made > 0) & (old_rgba[..., 3] > 0)
        if allow_overwrite_mask is not None:
            keep = keep & ~allow_overwrite_mask
        if not np.any(keep):
            continue
        if not np.array_equal(la.rgba[keep], old_rgba[keep]):
            layer_cleanup.writable(la).rgba[keep] = old_rgba[keep]
        cur_made = la.made.astype(np.int32) if la.made is not None else np.zeros(old_made.shape, np.int32)
        base_ways = list(la.ways)
        used_old = np.unique(old_made[keep])
        remap = {}
        for wid in used_old:
            wdict = old_ways[int(wid) - 1] if 0 < int(wid) <= len(old_ways) else {"way": "painted"}
            if wdict in base_ways:
                remap[int(wid)] = base_ways.index(wdict) + 1
            elif len(base_ways) < 255:
                base_ways.append(copy.deepcopy(wdict))
                remap[int(wid)] = len(base_ways)
            else:
                remap[int(wid)] = len(base_ways)
        for wid, new_id in remap.items():
            cur_made[keep & (old_made == wid)] = new_id
        la.made = np.clip(cur_made, 0, 255).astype(np.uint8)
        la.ways = base_ways
        la.completed = la.made > 0


def _layer_outline_and_children(layers, fg_name, *, exclude_neighbours=()):
    """Exact outline from the layer set for `fg_name` union attached non-shadow children, plus foreground neighbours."""
    import numpy as np

    h, w = layers.height, layers.width
    by_name = {la.name: la for la in layers.layers}
    ordered = layers.ordered()
    z_pos = {la.name: i for i, la in enumerate(ordered)}
    parts = list((layers.tree or {}).get("parts") or ())

    # Walk attached non-shadow descendants in the tree (e.g. claws, hats, shoes, doors hanging on the thing).
    attached: list[str] = []
    frontier = [fg_name]
    seen = {fg_name}
    while frontier:
        cur = frontier.pop(0)
        for p in parts:
            if not isinstance(p, dict):
                continue
            pn = p.get("name")
            if not pn or pn in seen or p.get("role") in ("shadow", "reflection"):
                continue
            if p.get("parent") == cur or p.get("of") == cur:
                seen.add(pn)
                if pn in by_name and by_name[pn].role != "shadow":
                    attached.append(pn)
                frontier.append(pn)

    outline = np.zeros((h, w), dtype=bool)
    for nm in (fg_name, *attached):
        la = by_name.get(nm)
        if la is not None:
            outline |= la.alpha > 0

    fg_z = z_pos.get(fg_name, -1)
    skip_nbr = set(seen) | set(exclude_neighbours or ())
    neighbours = np.zeros((h, w), dtype=bool)
    for la in ordered:
        if la.name in skip_nbr or not la.visible or la.blend != "normal" or la.role in ("shadow", "background"):
            continue
        if z_pos[la.name] > fg_z:
            neighbours |= la.alpha > 0

    return outline, attached, (neighbours if np.any(neighbours) else None)


def _audit_candidate_notes(source_rgb, plate_path, outline_mask, raw_cand: dict, *, child_masks=()) -> dict:
    """Advisory candidate summary: never mark `passed: true` when a piece of the thing remains or cannot be measured."""
    import numpy as np
    from PIL import Image
    from scipy import ndimage
    import removal_drafts

    summary = {k: raw_cand.get(k) for k in ("id", "mode", "seed", "engine", "prompt", "own_words", "drawn_at") if k in raw_cand}
    notes = list(raw_cand.get("notes") or ())
    src = np.asarray(source_rgb, dtype=np.float32)[..., :3]
    mask = np.asarray(outline_mask, dtype=bool)
    measurable = False
    piece_left = False

    if plate_path is not None and Path(plate_path).is_file() and np.any(mask):
        with Image.open(plate_path) as im:
            plate = np.asarray(im.convert("RGB"), dtype=np.float32)
        if plate.shape[:2] != src.shape[:2]:
            plate = np.asarray(
                Image.fromarray(plate.astype(np.uint8)).resize((src.shape[1], src.shape[0]), Image.Resampling.LANCZOS),
                dtype=np.float32,
            )
        ring = ndimage.binary_dilation(mask, iterations=12) & ~mask
        if np.any(ring):
            ring_med = np.median(src[ring], axis=0)
            fg_dist = np.linalg.norm(src - ring_med[None, None, :], axis=2)
            # Measurable only when the thing's colours actually separate from its surrounding ring.
            measurable = float(np.median(fg_dist[mask])) >= 18.0 or float(np.percentile(fg_dist[mask], 85)) >= 28.0
            cand_diff = np.linalg.norm(plate - src, axis=2)

            def _patch_left(pm) -> bool:
                if int(pm.sum()) < 16:
                    return False
                sub_fg = fg_dist[pm]
                distinct = sub_fg >= 22.0
                if int(distinct.sum()) < 16:
                    return False
                sub_cd = cand_diff[pm][distinct]
                return float(np.mean(sub_cd <= 14.0)) >= 0.55

            # 1. Check every attached child mask directly (e.g. claws, boots, hat hanging on the thing).
            for cm in child_masks:
                if _patch_left(np.asarray(cm, dtype=bool)):
                    piece_left = True
                    break
            # 2. Scan overlapping 16x16 tiles inside the thing's outline to catch any small leftover piece.
            if not piece_left:
                ys, xs = np.nonzero(mask)
                y0, y1 = int(ys.min()), int(ys.max()) + 1
                x0, x1 = int(xs.min()), int(xs.max()) + 1
                tile, stride = 16, 8
                for ty in range(y0, y1, stride):
                    for tx in range(x0, x1, stride):
                        sub_m = mask[ty:min(y1, ty + tile), tx:min(x1, tx + tile)]
                        if int(sub_m.sum()) < 16:
                            continue
                        sub_fg = fg_dist[ty:min(y1, ty + tile), tx:min(x1, tx + tile)][sub_m]
                        distinct = sub_fg >= 22.0
                        if int(distinct.sum()) < 16:
                            continue
                        sub_cd = cand_diff[ty:min(y1, ty + tile), tx:min(x1, tx + tile)][sub_m][distinct]
                        if float(np.mean(sub_cd <= 14.0)) >= 0.60:
                            piece_left = True
                            break
                    if piece_left:
                        break

    if piece_left and "piece_may_remain" not in notes:
        notes.append("piece_may_remain")
    summary["notes"] = [*notes, *removal_drafts.size_notes([raw_cand])]
    if notes:
        summary["passed"] = False
    elif measurable and raw_cand.get("passed") is True:
        summary["passed"] = True
    # When not safely measurable, omit `passed` altogether rather than falsely claiming passed=True.
    return summary


def _lift_search(dest, warnings_out):
    """Search the emptied picture for the scene's words (`layer_discover.look_for`)."""
    import layer_discover
    from PIL import Image

    folder = Path(dest) / "look"

    def search(picture, words):
        if not words:
            return []
        here = folder / "after"
        here.mkdir(parents=True, exist_ok=True)
        pic_path = here / "picture.png"
        Image.fromarray(picture).save(pic_path)
        asked = [{"word": w, "source": "caller", "role": None} for w in words]
        try:
            found = layer_discover.look_for(pic_path, asked, here)
        except Exception as exc:  # noqa: BLE001 - missing model/card degrades to colour+depth ownership
            warnings_out.append(f"The finder did not search the emptied picture ({type(exc).__name__}: {str(exc)[:160]}); new pixels were assigned by colour and depth only.")
            return []
        return [f for f in found if f["word"] in words and float(f.get("score") or 0.0) >= 0.30]

    return search


def _lift_depth(dest, layers, warnings_out):
    """Depth map of the emptied picture on CPU (`layer_depth.estimate`), falling back to `layers.depth`."""
    from PIL import Image

    def measure(picture):
        try:
            import layer_depth
            folder = Path(dest) / "look"
            folder.mkdir(parents=True, exist_ok=True)
            dfile = folder / "after_depth.png"
            Image.fromarray(picture).save(dfile)
            return layer_depth.estimate([dfile], device="cpu")[0]
        except Exception as exc:  # noqa: BLE001 - fall back to existing layerset depth if model unavailable
            warnings_out.append(f"The depth of the emptied picture was not measured ({type(exc).__name__}: {str(exc)[:160]}); the depth of the picture before was used.")
            return layers.depth_float()

    return measure


def _open_covers(layers, lifted_names):
    """Remaining covers after a lift: places another layer still hides stay open and are named here."""
    import numpy as np
    from scipy import ndimage

    ordered = [la for la in layers.ordered() if la.visible and la.blend == "normal"]
    by_name = {la.name: la for la in ordered}
    z_pos = {la.name: i for i, la in enumerate(ordered)}
    pairs = []
    seen = set()
    # First check declared occlusion orders in the tree.
    for o in (layers.tree or {}).get("orders") or ():
        if not isinstance(o, dict):
            continue
        f_name, b_name = o.get("front"), o.get("behind")
        if not f_name or not b_name or f_name in lifted_names:
            continue
        if f_name in by_name and b_name in by_name and z_pos[f_name] > z_pos[b_name]:
            if (f_name, b_name) not in seen:
                seen.add((f_name, b_name))
                pairs.append((by_name[f_name], by_name[b_name]))
    # Also check any non-lifted foreground layer bordering an unpainted area of a behind layer.
    for i, back_la in enumerate(ordered):
        for front_la in ordered[i + 1:]:
            if front_la.name in lifted_names or (front_la.name, back_la.name) in seen:
                continue
            pairs.append((front_la, back_la))
            seen.add((front_la.name, back_la.name))

    out = []
    for front_la, back_la in pairs:
        f_solid = front_la.alpha >= 128
        if not np.any(f_solid):
            continue
        b_seen = back_la.alpha > 0
        if not np.any(b_seen):
            continue
        # Only count pixels of `front_la` that touch/overlap `back_la`'s box and are still transparent in `back_la`.
        bbox = back_la.bbox()
        if bbox is None:
            continue
        x0, y0, x1, y1 = bbox
        pad = 4
        sy0, sy1 = max(0, y0 - pad), min(layers.height, y1 + pad)
        sx0, sx1 = max(0, x0 - pad), min(layers.width, x1 + pad)
        f_sub = f_solid[sy0:sy1, sx0:sx1]
        if not np.any(f_sub):
            continue
        b_sub = b_seen[sy0:sy1, sx0:sx1]
        touches = np.any(ndimage.binary_dilation(b_sub, iterations=2) & f_sub)
        if not touches:
            continue
        uncovered = f_sub & ~b_sub
        if int(uncovered.sum()) < 40:
            continue
        ys, xs = np.nonzero(uncovered)
        at = [int(xs.min()) + sx0, int(ys.min()) + sy0, int(xs.max()) + sx0 + 1, int(ys.max()) + sy0 + 1]
        out.append({
            "layer": back_la.name,
            "covered_by": front_la.name,
            "at": at,
            "say": f"what {front_la.name} still covers of {back_la.name} stays open",
        })
    return out


def _other_step_paint_mask(la, fg_name):
    """bool (H, W): accepted painted pixels on `la` put there by any step other than a fill_behind for `fg_name`."""
    import numpy as np

    if la.made is None or not np.any(la.made > 0):
        return np.zeros(la.rgba.shape[:2], dtype=bool)
    own_wids = {
        i + 1 for i, w in enumerate(la.ways or ())
        if isinstance(w, dict) and w.get("way") == "fill_behind" and w.get("for") == fg_name
    }
    if not own_wids:
        return la.made > 0
    return (la.made > 0) & ~np.isin(la.made, list(own_wids))


def _picture_pixels_sha256(picture):
    import hashlib

    return hashlib.sha256(picture.tobytes()).hexdigest()


def _core_outline_sha256(layers, fg_name, attached=None):
    """SHA-256 of the core silhouette (`alpha >= 128`, fallback `alpha > 0`) of `fg_name` and its attached children."""
    import hashlib
    import numpy as np

    if attached is None:
        _, attached, _ = _layer_outline_and_children(layers, fg_name)
    by_name = {x.name: x for x in layers.layers}
    core_mask = np.zeros((layers.height, layers.width), dtype=bool)
    for nm in (fg_name, *attached):
        x = by_name.get(nm)
        if x is not None:
            m = x.alpha >= 128
            core_mask |= m if np.any(m) else (x.alpha > 0)
    return hashlib.sha256(np.ascontiguousarray(core_mask, dtype=np.uint8).tobytes()).hexdigest()


def _proposal_binding(layers, source, fg_name):
    """Bind saved fill proposals to the picture, layer ID, outline, and already-accepted paint behind `fg_name`."""
    import hashlib
    import numpy as np

    src_rgb = np.ascontiguousarray(np.asarray(source, dtype=np.uint8)[..., :3])
    pic_sha = hashlib.sha256(src_rgb.tobytes()).hexdigest()
    fg_mask, attached, _ = _layer_outline_and_children(layers, fg_name)
    la = layers.get(fg_name)
    outline_sha = _core_outline_sha256(layers, fg_name, attached)

    # Hash accepted paint on behind layers inside fg_mask that came from OTHER steps (not re-picks of fg_name).
    ordered = layers.ordered()
    fg_idx = next(i for i, x in enumerate(ordered) if x.name == fg_name)
    skip = {fg_name, *attached}
    paint_hash = hashlib.sha256()
    for bg in ordered[:fg_idx]:
        if bg.name in skip or not bg.visible or bg.blend != "normal":
            continue
        other_m = _other_step_paint_mask(bg, fg_name) & fg_mask
        if not np.any(other_m):
            continue
        ys, xs = np.nonzero(other_m)
        paint_hash.update(f"{bg.name}:{bg.id}:".encode("utf-8"))
        paint_hash.update(np.ascontiguousarray(ys, dtype=np.int32).tobytes())
        paint_hash.update(np.ascontiguousarray(xs, dtype=np.int32).tobytes())
        paint_hash.update(np.ascontiguousarray(bg.rgba[other_m], dtype=np.uint8).tobytes())
        wids = np.unique(bg.made[other_m])
        ways_desc = [bg.ways[int(k) - 1] if 0 < int(k) <= len(bg.ways) else {} for k in wids]
        paint_hash.update(json.dumps(ways_desc, sort_keys=True).encode("utf-8"))

    return {
        "picture_sha256": pic_sha,
        "picture_pixels_sha256": _picture_pixels_sha256(source),
        "size": [int(layers.width), int(layers.height)],
        "layer_id": la.id,
        "child_ids": {cn: layers.get(cn).id for cn in attached if cn in layers.names()},
        "outline_sha256": outline_sha,
        "behind_paint_sha256": paint_hash.hexdigest(),
    }


def _check_proposal_binding(layers, source, fg_name, expected):
    """Verify saved proposal binding against current layers/source; raise one plain sentence if anything changed."""
    if not isinstance(expected, dict):
        return
    cur = _proposal_binding(layers, source, fg_name)
    if any(expected.get(key) and cur[key] != expected[key]
           for key in ("size", "picture_sha256", "picture_pixels_sha256")):
        raise ValueError(f"Cannot apply saved candidate for {fg_name!r}: the picture changed since the proposals were made.")
    if expected.get("layer_id") is not None and cur["layer_id"] != expected["layer_id"]:
        raise ValueError(
            f"Cannot apply saved candidate for {fg_name!r}: layer ID changed from {expected['layer_id']!r} "
            f"to {cur['layer_id']!r} since the proposals were made."
        )
    if expected.get("child_ids") is not None and cur["child_ids"] != expected["child_ids"]:
        raise ValueError(f"Cannot apply saved candidate for {fg_name!r}: attached child IDs changed since the proposals were made.")
    if expected.get("outline_sha256"):
        allowed = {h for h in (expected.get("outline_sha256"), expected.get("accepted_outline_sha256")) if h}
        rec = ((layers.source or {}).get("accepted_outlines") or {}).get(fg_name)
        if isinstance(rec, dict) and rec.get("original") in allowed and rec.get("accepted"):
            allowed.add(rec["accepted"])
        if cur["outline_sha256"] not in allowed:
            raise ValueError(f"Cannot apply saved candidate for {fg_name!r}: the outline of {fg_name!r} changed since the proposals were made.")
    if expected.get("behind_paint_sha256") and cur["behind_paint_sha256"] != expected["behind_paint_sha256"]:
        raise ValueError(f"Cannot apply saved candidate for {fg_name!r}: accepted paint behind {fg_name!r} changed since the proposals were made.")


def _candidate_way(candidates, chosen_id, default_engine, default_seed):
    """Resolve the exact single-edit (engine, seed) for `chosen_id` from a candidate list."""
    cid = str(chosen_id or "")
    base = cid[:-len("_tight_join")] if cid.endswith("_tight_join") else cid
    match = None
    for c in candidates or ():
        if not isinstance(c, dict):
            continue
        cur = str(c.get("id") or "")
        if cur == cid:
            match = c
            break
        if match is None and cur == base:
            match = c
    if match is None:
        return str(default_engine), int(default_seed)
    eng = match.get("engine") or default_engine
    sd = match["seed"] if match.get("seed") is not None else default_seed
    return str(eng), int(sd)


def _apply_lift_to_layerset(layers, source, fg_name, plate_rgb, *, candidate_id, engine, seed,
                            dest=None, search=None, depth=None, cut=None, look=True, warnings_out=None,
                            picture_before=None, already_lifted=(), cut_with=None):
    """Apply one lifted candidate via `layer_rounds.lift` (matte edge solve + `layer_build.owners`).

    Replaces the old background-broadcast rule: every newly uncovered pixel goes ONLY to the layer it belongs
    to (or a newly revealed layer), soft-edge pixels are unmixed onto the lifted thing so the layer beneath
    takes the clean emptied colour, and anything another layer still covers stays open and is reported.
    When `already_lifted` names things lifted earlier in a sequence, they no longer block `near`, and
    `picture_before` is the emptied picture without them so `layer_rounds.lift` lifts the full updated outline.
    Preserves all existing layer IDs, tree metadata, roles, words, depth, recipe, and earlier paint.
    """
    import copy
    from functools import reduce
    import numpy as np
    from PIL import Image
    import layer_cleanup
    import layer_paint
    import layer_rounds
    import source_recipe

    h, w = layers.height, layers.width
    warn = warnings_out if warnings_out is not None else []
    done_lifted = set(already_lifted or ())
    fg_mask_any, attached, _ = _layer_outline_and_children(layers, fg_name, exclude_neighbours=done_lifted)
    if not np.any(fg_mask_any):
        return {"updated_layers": [], "added_layers": [], "shades": [], "open": []}
    pre_outline_sha = _core_outline_sha256(layers, fg_name, attached)

    ordered = layers.ordered()
    fg_idx = next(i for i, la in enumerate(ordered) if la.name == fg_name)
    lifted_names = {fg_name, *attached}
    all_lifted = lifted_names | done_lifted
    behind_layers = [la for la in ordered[:fg_idx] if la.name not in all_lifted and la.visible and la.blend == "normal"]
    inside_layers = [la for la in ordered if la.name in lifted_names and la.visible and la.blend == "normal"]
    front_layers = [la for la in ordered[fg_idx + 1:] if la.name not in all_lifted and la.visible and la.blend == "normal"]
    if not behind_layers or not inside_layers:
        return {"updated_layers": [], "added_layers": [], "shades": [], "open": []}

    src_rgb = np.ascontiguousarray(np.asarray(picture_before if picture_before is not None else source, dtype=np.uint8)[..., :3])
    plate = np.ascontiguousarray(np.asarray(plate_rgb, dtype=np.uint8)[..., :3])
    if plate.shape[:2] != (h, w):
        plate = np.asarray(Image.fromarray(plate).resize((w, h), Image.Resampling.LANCZOS), dtype=np.uint8)
    near = ~np.any([la.alpha > 0 for la in front_layers], axis=0) if front_layers else np.ones((h, w), dtype=bool)

    tree = copy.deepcopy(layers.tree) if layers.tree is not None else {
        "schema": "artpipe.parttree/1", "width": w, "height": h, "parts": [], "orders": [],
    }
    tmap = {p["name"]: p for p in tree.get("parts") or () if isinstance(p, dict) and p.get("name")}
    for rid in [*(tree.get("reserved_ids") or ()), *(p.get("id") for p in tree.get("parts") or () if isinstance(p, dict))]:
        if rid:
            layers.reserve_id(rid)

    inside = []
    for la in inside_layers:
        p = tmap.get(la.name, {})
        m = la.alpha >= 128
        if not np.any(m):
            m = la.alpha > 0
        inside.append({
            "name": la.name,
            "mask": m,
            "role": p.get("role") or ("scene" if la.role == "background" else "object"),
            "word": p.get("word") or source_recipe.layer_word(la.name) or la.name.replace("_", " "),
            "parent": p.get("parent"),
            "depth": p.get("depth") or [0.0, 1.0],
            "score": (la.source or {}).get("score", 1.0),
        })

    # Disjoint visible-among-rest partition so `layer_build.owners` matches finds against what actually shows in `after`.
    vis_owner = np.full((h, w), -1, dtype=np.int32)
    for k, la in enumerate(behind_layers):
        vis_owner[la.alpha > 0] = k
    for k, la in enumerate(behind_layers):
        vis_owner[la.alpha >= 128] = k
    rest = []
    for k, la in enumerate(behind_layers):
        rmask = vis_owner == k
        if not np.any(rmask):
            continue
        p = tmap.get(la.name, {})
        word = p.get("word") or source_recipe.layer_word(la.name) or la.name.replace("_", " ")
        rest.append({
            "name": la.name,
            "mask": rmask,
            "role": p.get("role") or ("scene" if la.role == "background" else "object"),
            "word": word,
            "parent": p.get("parent"),
            "depth": p.get("depth") or [0.0, 1.0],
            "score": (la.source or {}).get("score", 1.0),
        })
    if not rest:
        return {"updated_layers": [], "added_layers": [], "shades": [], "open": []}

    whole_core = reduce(np.logical_or, [r["mask"] for r in inside])
    whole_any = reduce(np.logical_or, [la.alpha > 0 for la in inside_layers])
    place = layer_paint.grown(whole_core, layer_paint.MARGIN) | whole_any
    stay_masks = [r["mask"] for r in rest if r.get("role") != "scene"]
    hair = layer_paint.strands(src_rgb, plate, place, stay_masks)
    diff = np.abs(plate.astype(np.int16) - src_rgb.astype(np.int16)).max(axis=2)
    hole = (whole_any | ((place | hair) & (diff > 6))) & near

    surface = all(r.get("role") == "scene" for r in inside)
    search_fn = search
    depth_fn = depth
    if len(rest) >= 2:
        if search_fn is None and dest is not None and look and not surface:
            search_fn = _lift_search(dest, warn)
        if depth_fn is None and dest is not None:
            depth_fn = _lift_depth(dest, layers, warn)
    elif depth_fn is None and layers.depth is not None:
        dmap = layers.depth_float()
        depth_fn = lambda _img, _d=dmap: _d  # noqa: E731

    contact = None
    if cut_with is not None:
        parent_name, half = cut_with
        contact = layer_rounds.divided_contact(whole_core, layers.get(parent_name).alpha >= 128, half)
    prior_painted = _snapshot_painted(layers)
    lifted_res = layer_rounds.lift(
        src_rgb, plate, inside, rest,
        hole=hole, near=near, surface=surface, soft_mask=whole_any, tree=tree,
        cut=cut, search=search_fn, depth=depth_fn, cut_edge=contact, pixel_art=pixel_layers.handed(source[..., :3]),
        used_names=set(layers.names()) | set(tmap.keys()),
    )

    after = lifted_res["after"]
    eff_hole = lifted_res["hole"]
    way = {"way": "fill_behind", "engine": str(engine), "candidate": str(candidate_id), "for": fg_name, "seed": int(seed)}

    # 1. Update lifted layer(s) with unmixed foreground colour & soft alpha from `layer_matte.against`.
    rims = {}
    for item in lifted_res["lifted"]:
        la = layers.get(item["name"])
        layer_cleanup.writable(la)
        if front_layers:
            la.rgba[near] = item["rgba"][near]
        else:
            la.rgba[...] = item["rgba"]
        if item.get("matte_rim") is not None:
            rim_m = item["matte_rim"] & near if front_layers else item["matte_rim"]
            if rim_m.any():
                rims[item["name"]] = rim_m

    # 2. Distribute `eff_hole` ONLY to each pixel's owner in `lifted_res["rest"]`, keeping paint from other steps.
    rest_by_name = {r["name"]: r for r in lifted_res["rest"]}
    updated, added = [], []
    other_paint_by_layer = {la.name: _other_step_paint_mask(la, fg_name) for la in behind_layers}
    index_of = {la.name: k for k, la in enumerate(behind_layers)}
    shows = whole_core & ~eff_hole & near               # gaps of the lifted thing
    for name, r in rest_by_name.items():                # seen pixels that change hands: the finder ended their thing before them
        moved = r["moved"] = r["mask"] & ~eff_hole & near & ((vis_owner >= 0) | shows) & (vis_owner != index_of.get(name, -2))   # -1 is nobody's, -2 a new thing
        for k in np.unique(vis_owner[moved & (vis_owner >= 0)]):
            giver = behind_layers[int(k)]
            layer_cleanup.writable(giver)
            giver.rgba[moved & (vis_owner == k) & ~other_paint_by_layer[giver.name]] = 0
    for la in behind_layers:
        r = rest_by_name.get(la.name)
        other_m = other_paint_by_layer[la.name]
        r_made = ((r["made"] & eff_hole) if r is not None else np.zeros((h, w), dtype=bool)) & ~other_m
        layer_cleanup.writable(la)
        had_prior = (la.made > 0) if la.made is not None else np.zeros((h, w), dtype=bool)
        clear_mask = eff_hole & ~r_made & ~had_prior & ~other_m & (la.alpha > 0)
        if np.any(clear_mask):
            la.rgba[clear_mask] = 0
        if r is not None and np.any(r["moved"] & ~other_m):
            mv = r["moved"] & ~other_m
            la.rgba[mv, :3] = src_rgb[mv]
            la.rgba[mv, 3] = 255
            updated.append(la.name)
        if np.any(r_made):
            la.rgba[r_made, :3] = after[r_made]
            la.rgba[r_made, 3] = 255
            if la.made is None:
                la.made = np.zeros((h, w), dtype=np.uint8)
            if way in la.ways:
                wid = la.ways.index(way) + 1
            elif len(la.ways) < 65535:
                la.ways.append(dict(way))
                wid = len(la.ways)
            else:
                wid = len(la.ways)
            if wid > 255 and la.made.dtype != np.uint16:
                la.made = la.made.astype(np.uint16)
            la.made[r_made] = wid
            la.completed = la.made > 0
            if la.name not in updated:
                updated.append(la.name)

    # 3. Add any newly revealed layer(s) that came into view behind `fg_name`, right below `fg_name`.
    new_layers_added = []
    for r in lifted_res["rest"]:
        if r["name"] in layers.names():
            continue
        r_made = r["made"] & eff_hole
        if not np.any(r_made | r["moved"]):
            continue
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        rgba[r_made, :3] = after[r_made]
        rgba[r["moved"], :3] = src_rgb[r["moved"]]
        rgba[r_made | r["moved"], 3] = 255
        made_arr = np.zeros((h, w), dtype=np.uint8)
        made_arr[r_made] = 1
        new_id = layers.next_id()
        role = "background" if r.get("role") == "scene" else "element"
        layers.add(
            r["name"], rgba, id=new_id, z=0.0, role=role, blend="normal",
            made=made_arr, ways=[dict(way)],
            source={"step": "layerfill", "score": round(float(r.get("score") or 0), 4)},
        )
        new_la = layers.get(r["name"])
        new_la.completed = made_arr > 0
        new_layers_added.append(new_la)
        tree.setdefault("parts", []).append({
            "name": r["name"],
            "id": new_id,
            "parent": None,
            "role": r.get("role") or "object",
            "word": r.get("word") or r["name"].replace("_", " "),
            "say": f"came into view behind {fg_name}",
            "depth": r.get("depth") or [0.0, 1.0],
            "over": [],
        })
        added.append(r["name"])
        updated.append(r["name"])

    # 4. Add any shade layers returned by `lift` right below `fg_name`.
    shade_names = []
    shade_layers_added = []
    for sh in lifted_res["shades"]:
        if sh["name"] in layers.names():
            continue
        new_id = layers.next_id()
        role = "shadow" if sh["blend"] == "multiply" else "effect"
        layers.add(sh["name"], sh["rgba"], id=new_id, z=0.0, role=role, blend=sh["blend"],
                   source={"step": "layerfill", "of": sh["of"]})
        shade_layers_added.append(layers.get(sh["name"]))
        part = dict(sh["part"], id=new_id)
        tree.setdefault("parts", []).append(part)
        shade_names.append(sh["name"])

    # Keep exact relative z-order of all existing layers, placing newly revealed & shade layers directly below `fg_name`.
    if new_layers_added or shade_layers_added:
        before_fg = [la for la in ordered[:fg_idx]]
        from_fg = [la for la in ordered[fg_idx:]]
        reordered = before_fg + new_layers_added + shade_layers_added + from_fg
        for zi, la in enumerate(reordered):
            la.z = float(zi)

    # Restore any earlier painted pixels outside this lift's hole, plus ALL paint from other steps on behind layers.
    # Always run `restore_exact` AFTER restoring prior paint (never overwrite after `restore_exact`, which only
    # adjusts visible/soft-edge pixels and already leaves hidden painted pixels untouched).
    for nm, snap_row in prior_painted.items():
        if nm in other_paint_by_layer:
            _restore_painted(layers, {nm: snap_row}, allow_overwrite_mask=eff_hole & ~other_paint_by_layer[nm])
        else:
            _restore_painted(layers, {nm: snap_row}, allow_overwrite_mask=eff_hole)
    tree["reserved_ids"] = list(layers.source.get("reserved_ids") or ())
    layers.tree = tree

    protected = reduce(np.logical_or, rims.values()) if rims else None
    layer_cleanup.restore_exact(layers, source, 1, where=None if protected is None else ~protected)
    for la in layers.layers:
        if la.made is not None and not la.made.flags.writeable:
            la.made = la.made.copy()
    layer_rounds._only_hidden(layers)
    if rims:
        layer_cleanup.settle_matte_rims(layers, source, rims)
    layer_cleanup.underlap_paint(layers, names=lifted_names | set(updated))
    post_outline_sha = _core_outline_sha256(layers, fg_name, attached)
    prev_rec = ((layers.source or {}).get("accepted_outlines") or {}).get(fg_name)
    orig_outline_sha = (prev_rec.get("original") if isinstance(prev_rec, dict) else None) or pre_outline_sha
    layers.source.setdefault("accepted_outlines", {})[fg_name] = {
        "original": orig_outline_sha,
        "accepted": post_outline_sha,
    }

    if dest is not None:
        pdir = Path(dest) / "behind_plates"
        pdir.mkdir(parents=True, exist_ok=True)
        rel = f"behind_plates/{fg_name}.png"
        Image.fromarray(after).save(Path(dest) / rel)
        layers.source.setdefault("behind_plates", {})[fg_name] = rel

    open_notes = _open_covers(layers, all_lifted)
    for name, flt in lifted_res["faults"]:
        open_notes.append({"layer": name, **{k: v for k, v in flt.items() if k != "places"}})
        part = next((p for p in (layers.tree or {}).get("parts", ()) if p["name"] == name), None)
        if flt.get("places") and part is not None:           # with the set, so that do=gaps can open them later
            part["open"] = [*(o for o in part.get("open") or () if o.get("check") != flt["check"]), flt]
    if not surface:                                     # this step has one drawing and lifts no shade, so what the thing throws is named
        stays = reduce(np.logical_or, stay_masks, np.zeros((h, w), bool))
        shadow, _, darker = layer_paint.shade_of(src_rgb, plate, whole_core, stays)
        dark = np.logical_or(*layer_paint.thrown([shadow], whole_core, stay_masks, [darker])) & near & ~place
        patches = layer_paint._patches(dark)
        sizes = np.bincount(patches[dark], minlength=1)
        if sizes.max() >= max(40, 0.02 * whole_core.sum()):     # less beside a large thing is a line that moved
            y, x = np.nonzero(patches == np.argmax(sizes))
            open_notes.append({"layer": fg_name, "check": "shade", "at": [int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1], "tried": 0, "hint": True,
                               "say": f"it is darker here beside {fg_name} than in the drawing without it: what may be its shade stays on the ground; `layershadow` makes a layer of it"})
    return {
        "updated_layers": updated,
        "added_layers": added,
        "shades": shade_names,
        "open": open_notes,
        "after": after,
    }


def _pick_fill_target(layers, explicit_layer=None):
    """Choose the foreground layer to paint behind: explicit `layer`, else largest covering non-scene layer."""
    import numpy as np

    if explicit_layer:
        if explicit_layer not in layers.names():
            raise ValueError(f"layerfill: unknown layer {explicit_layer!r}")
        return explicit_layer
    ordered = layers.ordered()
    best_name, best_area = None, 0
    for idx, la in enumerate(ordered):
        if idx == 0 or not la.visible or la.blend != "normal" or la.role in ("background", "shadow"):
            continue
        area = int((la.alpha >= 128).sum())
        if area > best_area:
            best_area, best_name = area, la.name
    return best_name


def _layer_words(layers, name):
    """Read `say`/`word` for `name` and the surfaces behind it from `layers.tree` so nobody is asked twice."""
    trows = {p["name"]: p for p in (layers.tree or {}).get("parts", ()) if isinstance(p, dict) and p.get("name")}
    fg_row = trows.get(name) or {}
    thing_words = fg_row.get("say") or fg_row.get("word") or name.replace("_", " ")
    ordered = layers.ordered()
    fg_idx = next((i for i, la in enumerate(ordered) if la.name == name), len(ordered))
    behind_words = []
    for la in ordered[:fg_idx]:
        if la.visible and la.blend == "normal" and la.role == "background":
            r = trows.get(la.name) or {}
            w = r.get("word") or r.get("say") or la.name.replace("_", " ")
            if w and w not in behind_words:
                behind_words.append(w)
    return str(thing_words), (", ".join(behind_words[:4]) if behind_words else None)


def _save_candidate_plate(cand, res, out_path: Path):
    """Extract and save one candidate's RGB plate for fast re-selection with `choose`."""
    import numpy as np
    from PIL import Image
    import layer_fill_shared

    img = cand.get("image")
    if img is None:
        try:
            picked = layer_fill_shared.pick_candidate(res, cand["id"])
            img = picked.get("image")
        except Exception:
            img = None
    if img is None and cand.get("patch") is not None:
        img = np.asarray(cand["patch"], dtype=np.uint8)
    if img is None:
        return None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(img, dtype=np.uint8)[..., :3]).save(out_path)
    return out_path


def fill(layers, source, *, method="auto", extent="hull", engine="cpu", seed=17, runner=None, recipe=None,
         reach=None, check="look", retry=None, leftovers=True, depth=None, in_place=False):
    """CPU fill of every hidden pixel, preserving any already-painted places (`made > 0`) and keeping rest exact."""
    import layer_cleanup
    import layer_fill
    import layer_fill_model
    import layer_leftover
    import layer_fill_check
    import numpy as np
    from layer_fill import subject_layers

    if not in_place:
        layers = layers.copy()
    else:
        for la in layers.layers:
            layer_cleanup.writable(la)
    prior_painted = _snapshot_painted(layers)
    before_ok = layer_cleanup.rest_error(layers, source)["ok"]
    before_rgba = {la.name: la.rgba.copy() for la in layers.layers} if before_ok else None
    subject = subject_layers(layers)
    if leftovers:
        layer_leftover.give_back(layers, subject)
    has_scene, cover = bool(layer_fill.scene_layers(layers)), layer_fill.subject_cover(layers)
    solid = {n: layers.get(n).alpha.copy() for n in subject}
    cut = {la.name: la.alpha.copy() for la in layers.layers}
    beside, hides, unclear = (), None, None             # all three before the subject takes its glow and shadow along
    if depth is not None:
        hides, unclear = layer_fill.hiders(layers, subject, depth)
        depth = None
    else:
        beside = layer_fill.around(layers, subject)
    rims = layer_leftover.borrow(layers, subject) if leftovers else []
    moved = layer_leftover.take(layers, subject, rims) if leftovers else None
    layers, report = layer_fill.fill_layers(layers, method=method, extent=extent, threshold=0.5,
                                            reach=fill_reach(layers, reach), subject=subject, beside=beside, solid=solid,
                                            hides=hides, in_place=True)
    del beside, hides
    engine = layer_fill_model.engine_for(engine, recipe)
    report = {"cpu": report, "engine": engine}
    if recipe:
        report["recipe"] = recipe
    if engine != "cpu":
        job = layer_fill_model.guarded([{"layers": layers, "source": source, "shown": cover}], engine=engine, seed=seed,
                                       runner=runner, recipe=recipe, check=check,
                                       retry=layer_fill_model.RETRY if retry is None else retry)[0]
        report["model"] = job["report"]
    for state in rims:
        cut[state["name"]][state["ring"]] = 255         # what `borrow` and `take` lent is no guess
    layer_leftover.drop_guesses(layers, subject, cut, [n for n in cut if n not in subject])
    if moved:
        report["leftovers"] = layer_leftover.soften(layers, moved)
        for name in subject:
            cut[name][moved["mask"] & (cut[name] == 0)] = 1
    left = layer_leftover.drop_guesses(layers, subject, cut, subject)
    if left:
        report["left_open"] = left
    if rims:
        report["rims"] = layer_leftover.repay(layers, rims)
    report["guessed"] = guessed(layers, solid, moved)
    if unclear is not None:
        report["unclear"] = layer_fill.doubtful(layers, solid, unclear, fill_reach(layers, reach))
    if cover.any() and has_scene:
        report["outline"] = layer_fill_check.outline(layer_fill.scene_view(layers, layer_fill.scene_layers(layers)), cover)
    _restore_painted(layers, prior_painted)
    if before_ok and layer_cleanup.rest_error(layers, source)["max"] > 1:
        # At pixels with accepted paint, use the original stack if the new composite drifts.
        # The exactness solver can otherwise repaint a partially covered, already painted layer.
        protected = np.zeros(source.shape[:2], dtype=bool)
        for old_rgba, old_made, _ in prior_painted.values():
            protected |= (old_made > 0) & (old_rgba[..., 3] > 0)
        layer_cleanup.restore_exact(layers, source, where=~protected)
        if layer_cleanup.rest_error(layers, source)["max"] > 1 and before_rgba is not None:
            comp = layers.composite().astype(np.int16)
            src_arr = np.asarray(source, dtype=np.int16)
            if src_arr.shape[2] == 3:
                src_arr = np.dstack([src_arr, np.full(src_arr.shape[:2], 255, np.int16)])
            a_c, a_s = comp[..., 3:4] / 255.0, src_arr[..., 3:4] / 255.0
            over_b = np.abs(np.rint(comp[..., :3] * a_c) - np.rint(src_arr[..., :3] * a_s)).max(axis=2)
            over_w = np.abs(np.rint(comp[..., :3] * a_c + 255 * (1 - a_c)) - np.rint(src_arr[..., :3] * a_s + 255 * (1 - a_s))).max(axis=2)
            drifted = np.maximum(over_b, over_w) > 1
            if np.any(drifted):
                for la in layers.layers:
                    if la.name in before_rgba:
                        la.rgba[drifted] = before_rgba[la.name][drifted]
                        if la.made is not None:
                            la.made[drifted] = 0
                        if la.completed is not None:
                            la.completed[drifted] = False
                _restore_painted(layers, prior_painted)
    layer_cleanup.mark_hidden(layers)
    return layers, report


def clean(layers, source, *, unmix=True, specks=True, fringe=False, min_island=16, bleed=2, pixel_art=None):
    """Edge unmixing, speck moves and colour bleed, exact visible pixels, then opacity of hard-cut edges (`layer_cleanup`)."""
    import layer_cleanup
    import layer_fill

    pixel_art = pixel_layers.handed(source[..., :3], pixel_art)
    if pixel_art:
        unmix = fringe = False
    layers, report = layer_cleanup.clean(layers, source, unmix=unmix, fringe=fringe, specks=specks,
                                         min_island=min_island, bleed_radius=bleed,
                                         subject=layer_fill.subject_layers(layers))
    report["restored_pixels"] = layer_cleanup.restore_exact(layers, source)
    if unmix:
        report["plate_edges"] = layer_cleanup.recover_plate_edges(layers, source, pixel_art=pixel_art)
    layer_cleanup.mark_hidden(layers)
    return layers, report


FORMATS = ("png", "psd", "ora", "parts")


def check_formats(formats):
    if formats is not None and (not isinstance(formats, list) or any(f not in FORMATS for f in formats)):
        raise ValueError(f"formats must be a list of {list(FORMATS)}")


def layerise_formats(formats):
    """Keep the PNG stack and add the requested exports. None uses all defaults."""
    return FORMATS if formats is None else ("png", *(f for f in formats if f != "png"))


def set_extras():
    """What `LayerSet.save` writes beside the pictures when the set carries it."""
    return {"tree.json": {"type": "json", "deliver": True, "optional": True},
            "depth.png": {"type": "image", "deliver": True, "optional": True},
            "depth": {"type": "directory", "deliver": True, "optional": True},
            "behind_plates": {"type": "directory", "deliver": True, "optional": True}}


def export_outputs(formats, verify=False):
    """Output leaves `layerexport` writes for these formats (plan-time declaration)."""
    leaves = {"export.json": {"type": "json", "deliver": True}}
    if "png" in formats:
        leaves.update({"layerset.json": {"type": "layerset", "deliver": True},
                       "layers": {"type": "directory", "deliver": True},
                       "masks": {"type": "directory", "deliver": True},
                       "composite.png": {"type": "image", "deliver": True}})
    if "psd" in formats:
        leaves["layers.psd"] = {"type": "psd", "deliver": True}
    if "ora" in formats:
        leaves["layers.ora"] = {"type": "ora", "deliver": True}
    if "parts" in formats:
        leaves["parts_export"] = {"type": "directory", "deliver": True}
    if verify and {"psd", "ora"} & set(formats):
        leaves["import.json"] = {"type": "json", "deliver": True}
    return leaves


# -- file wrappers used by the capabilities -------------------------------------------------------
def run_find(step, dest, resolve):
    import numpy as np
    import layer_discover

    src_path = resolve(step["input"])
    source = load_source(src_path)
    if step.get("within"):
        rows, report = split(src_path, resolve(step["within"]), step["parts"], dest / "part_split",
                             element=step.get("element"), engine=step.get("engine", "sam3"))
    else:
        rows, report = find(src_path, dest / "segment", profile=step.get("profile", "coarse"),
                            elements=step.get("elements"), shadows=step.get("shadows", True),
                            engine=step.get("engine", "sam3"), fallback=step.get("fallback", "auto"),
                            vision=step.get("vision", False), instances=step.get("instances", True),
                            prompt=step.get("source_prompt") or None, tiles=step.get("tiles", False))
    layer_discover.save_elements(rows, dest, size=source.shape[1::-1], source=Path(src_path).name,
                                 extra={"profile": step.get("profile", "coarse")})
    _write(dest / "find.json", {**report, **layer_discover.role_report(rows)})
    _preview(source, rows, dest / "preview.png")
    return dest / "elements.json"


def _preview(source, rows, path):
    """Label overlay: each element's mask (> 0.5) tinted over the dimmed source, in discovery order."""
    import numpy as np
    from PIL import Image

    out = source[..., :3].astype(np.float64) * 0.45 + 140
    rng = np.random.default_rng(3)
    for r in rows:
        colour = rng.integers(40, 255, 3)
        m = r["mask"] > 0.5
        out[m] = out[m] * 0.4 + colour * 0.6
    Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).save(path)


def _read_depth_by_format(path: Path):
    """Decode a depth raster strictly from its file format / sample dtype, never from its max value."""
    import numpy as np
    from PIL import Image

    with Image.open(path) as im:
        mode = im.mode
        arr = np.asarray(im)
    if mode in ("I;16", "I;16B", "I;16L", "I") or arr.dtype == np.uint16 or (np.issubdtype(arr.dtype, np.integer) and arr.dtype.itemsize >= 2):
        return arr.astype(np.float32) / 65535.0
    if mode == "L" or arr.dtype == np.uint8:
        return arr.astype(np.float32) / 255.0
    return arr.astype(np.float32)


def run_order(step, dest, resolve):
    import hashlib
    import layer_cleanup
    import layer_discover
    import layer_order
    import layer_tree
    import layerset
    import source_recipe

    src_path = Path(resolve(step["input"]))
    elements_path = Path(resolve(step["elements"]))
    source = load_source(src_path)
    rows, doc = layer_discover.load_elements(elements_path, size=source.shape[1::-1])
    tree = None
    if isinstance(doc.get("tree"), str) and doc["tree"]:
        tpath = elements_path.parent / doc["tree"]
        if tpath.is_file():
            tree = layer_tree.load(tpath)

    # Bind depth and recipe strictly to the source picture's content hash.
    # Unknown origin (no hash and missing source file) is treated as unverified and never attached.
    cur_sha = hashlib.sha256(src_path.read_bytes()).hexdigest() if src_path.is_file() else None
    want_sha = doc.get("source_sha256") or (tree.get("source_sha256") if isinstance(tree, dict) else None)
    if want_sha is None and isinstance(doc.get("source"), str) and doc["source"]:
        sp = elements_path.parent / doc["source"]
        if sp.is_file():
            want_sha = hashlib.sha256(sp.read_bytes()).hexdigest()
    has_sidecar = bool(
        (isinstance(doc.get("depth"), str) and doc["depth"])
        or doc.get("recipe") is not None
        or (isinstance(tree, dict) and tree.get("recipe") is not None)
    )
    origin_verified = bool(cur_sha and want_sha and cur_sha == want_sha)
    source_changed = bool(cur_sha and want_sha and cur_sha != want_sha)
    origin_unknown = bool(has_sidecar and want_sha is None)

    depth_map = None
    if origin_verified and isinstance(doc.get("depth"), str) and doc["depth"]:
        dpath = elements_path.parent / doc["depth"]
        if dpath.is_file():
            depth_map = _read_depth_by_format(dpath)
    layers, report = order(source, rows, profile=step.get("profile", doc.get("profile", "coarse")),
                           depth=step.get("depth", False), name=src_path.stem, source_path=src_path,
                           depth_map=depth_map,
                           cue=None if step.get("cue", "both") == "none" else step.get("cue", "both"),
                           strata=step.get("strata", True), tree=tree, infer_order=True, pixel_art=step.get("pixel_art"))
    if source_changed or origin_unknown:
        note = (
            "Input picture content differs from elements source; discarded stale depth and recipe and read anew from input."
            if source_changed
            else "Elements file has no verifiable source origin hash; ignored unverified depth and recipe sidecars and read anew from input."
        )
        layers.source.setdefault("notes", []).append(note)
        report.setdefault("notes", []).append(note)
        if layers.tree is not None:
            layers.tree.pop("recipe", None)
            layers.tree.setdefault("notes", []).append(note)
        recipe = None
    else:
        recipe = doc.get("recipe") or (tree.get("recipe") if isinstance(tree, dict) else None)
        if isinstance(tree, dict) and tree.get("recipe") is not None and (tree.get("source_sha256") or cur_sha) != cur_sha:
            note = "The tree beside the elements belongs to another picture; ignored its recipe."
            layers.source.setdefault("notes", []).append(note)
            report.setdefault("notes", []).append(note)
            if layers.tree is not None:
                layers.tree.pop("recipe", None)
            recipe = doc.get("recipe")
    if recipe is None and src_path.is_file():
        try:
            recipe = source_recipe.from_image(src_path, online=False)
        except (OSError, ValueError):
            recipe = None
    if recipe is not None:
        layers.source["recipe"] = recipe
        if layers.tree is not None and "recipe" not in layers.tree:
            layers.tree["recipe"] = recipe
    if cur_sha is not None:
        layers.source["source_sha256"] = cur_sha
    bad_ids = layers.id_problems()
    if bad_ids:
        raise ValueError(f"layerorder: refusing to save invalid IDs: {'; '.join(bad_ids)}")
    whole_cells(layers, source, dest, step.get("pixel_art"))
    assert_rest_exact(layers, source, step_name="layerorder")
    path = layers.save(dest)
    saved_rest = assert_rest_exact(layerset.load(path), source, step_name="layerorder")
    report["rest"] = saved_rest
    unsure = list((layers.tree or {}).get("unsure_orders") or ())
    if not unsure and isinstance(layers.tree, dict):
        unsure = [
            {"number": i, "a": min(q["about"][:2]), "b": max(q["about"][:2]), "front": q.get("took") or q["about"][0],
             "behind": q["about"][1] if (q.get("took") or q["about"][0]) == q["about"][0] else q["about"][0],
             "took": q.get("took") or q["about"][0], "at": q["at"], "why": "order"}
            for i, q in enumerate((layers.tree.get("questions") or ()), 1)
            if isinstance(q, dict) and q.get("why") == "order" and len(q.get("about") or ()) >= 2 and q.get("at")
        ]
    if unsure:
        order_q = layer_order.render_unsure_sheet(source, layers.ordered(), unsure, Path(dest))
        if order_q is not None:
            report["order_questions"] = order_q
    _write(dest / "order.json", report)
    return path


def _save_candidates_for_target(res, dest, fg_name, source_rgb, fg_mask, child_masks=()):
    """Save choice sheet + candidate plates for `fg_name` into `dest` and return (sheet_rel, cand_files, cand_summaries)."""
    import shutil
    import numpy as np
    from PIL import Image

    sheet_src = res.get("sheet")
    sheet_rel = None
    if isinstance(sheet_src, (str, Path)) and Path(sheet_src).is_file():
        sheet_dst = dest / "choice_sheet.png"
        if Path(sheet_src).resolve() != sheet_dst.resolve():
            shutil.copy2(sheet_src, sheet_dst)
        sheet_rel = sheet_dst.name
    elif sheet_src is not None and hasattr(sheet_src, "__array_interface__"):
        sheet_dst = dest / "choice_sheet.png"
        Image.fromarray(np.asarray(sheet_src, dtype=np.uint8)).save(sheet_dst)
        sheet_rel = sheet_dst.name

    cand_files = {}
    cand_summaries = []
    for c in (res.get("candidates") or ()):
        cid = str(c.get("id") or "")
        if not cid:
            continue
        c_rel = f"candidates/{fg_name}/{cid}.png"
        saved = _save_candidate_plate(c, res, dest / c_rel)
        if saved is not None:
            cand_files[cid] = c_rel
        cand_summaries.append(_audit_candidate_notes(source_rgb, saved, fg_mask, c, child_masks=child_masks))
    return sheet_rel, cand_files, cand_summaries


def _copy_saved_candidates(prop_dir: Path, dest: Path, saved_map: dict) -> dict:
    """Copy saved candidate plates referenced by `saved_map` into `dest` so the new report stays self-contained."""
    import shutil

    copied = {}
    for k_cid, k_rel in (saved_map or {}).items():
        if not isinstance(k_rel, str):
            continue
        src_plate = prop_dir / k_rel
        if src_plate.is_file():
            dst_plate = dest / k_rel
            dst_plate.parent.mkdir(parents=True, exist_ok=True)
            if src_plate.resolve() != dst_plate.resolve():
                shutil.copy2(src_plate, dst_plate)
            copied[str(k_cid)] = k_rel
    return copied


def _failed_of(res, dest, layer):
    """What the report keeps of the asks whose model failed, by layer. `stage` holds the pictures they are drawn on."""
    rows = res.get("failed_drafts")
    if not rows:
        return {}
    stage = Path(res["_stage_dir"])
    where = stage.relative_to(dest).as_posix() if stage.is_relative_to(dest) else str(stage)
    return {"failed_drafts": {layer: [{**row, "stage": where} for row in rows]}}


def _failed_kept(doc, folder):
    """The same of an earlier report in `folder`, for one that is written elsewhere."""
    kept = {layer: [{**row, "stage": str(folder / row["stage"])} for row in rows] for layer, rows in (doc.get("failed_drafts") or {}).items()}
    return {"failed_drafts": kept} if kept else {}


def whole_cells(layers, source, dest, pixel_art=None, names=None, **held):
    """`pixel_layers.settle`, with a sheet of the border places it asks about."""
    got = pixel_layers.settle(layers, source, names, pixel_art=pixel_art, **held)
    if (got or {}).get("asked"):
        got["openings_sheets"] = openings_sheets(source, layers, dest, only=set(got["asked"]))
    return got


def _fill_saved(layers, source, dest, pixel_art=None):
    """Where the set of a fill is written, once it shows the picture and keeps what stays on a person (`layer_signs.Guard`)."""
    import layerset

    whole_cells(layers, source, dest, pixel_art)
    assert_rest_exact(layers, source, step_name="layerfill")
    layer_signs.guard().compare(layers)
    path = layers.save(dest)
    assert_rest_exact(layerset.load(path), source, step_name="layerfill")
    return path


def _fill_lifts(step, layers, resolve):
    """The layers that the drafts of a fill are to be without: those it names, those of its saved proposals, or the one it picks."""
    import removal_drafts

    if step.get("engine") not in (None, "auto", "source", "shared") and not (step.get("proposals") and (step.get("redraw") or step.get("choose") or step.get("choices"))):
        return ()                                   # it continues colours under all covers and lifts none
    choose = step.get("choose") if step.get("choose") is not None else step.get("choices")
    names = [step.get("layer"), *(step.get("layers") or ()), *(choose if isinstance(choose, dict) else ())]
    if step.get("proposals"):
        path = Path(resolve(step["proposals"]))
        doc = json.loads((path / "fill.json" if path.is_dir() else path).read_text(encoding="utf-8-sig"))
        going = doc.get("sequence") or {}
        if step.get("redraw"):
            names = [removal_drafts.failed_layer(doc)]
        elif going.get("current"):
            names = [going["current"], *(going.get("remaining") or ())]
        elif not any(names):
            names = [doc.get("layer")]
    names = [n for n in dict.fromkeys(names) if n]
    return names or [n for n in (_pick_fill_target(layers, None),) if n]


def _fill_again(step, dest, resolve, layers, source, render):
    """Draw the asks of a saved report again whose model failed, and put them beside its drafts to choose from."""
    import shutil
    import numpy as np
    from PIL import Image
    import layer_fill_flat_pixel
    import layer_fill_model
    import layer_fill_shared
    import layerset
    import removal_drafts

    path = Path(resolve(step["proposals"]))
    path = path / "fill.json" if path.is_dir() else path
    doc, folder = json.loads(path.read_text(encoding="utf-8-sig")), path.parent
    layer = removal_drafts.failed_layer(doc)
    rows = removal_drafts.failed({**step, "kind": "layerfill", "proposals": str(path)})
    if layer not in layers.names():
        raise ValueError(f"layerfill: unknown layer {layer!r}")
    stage = folder / rows[0]["stage"]
    words, _ = _layer_words(layers, layer)
    runner = {"runner": layer_fill_model.render_runner(dest / "fill_behind_stage", render)} if render is not None else {}
    res = layer_fill_shared.rejoin_behind(
        {"_stage_dir": str(stage), "candidates": [], "failed_drafts": rows}, redraw=step["redraw"], thing_name=words,
        stage=dest / "fill_behind_stage", **runner)
    with Image.open(stage / "source.png") as im:
        picture = np.asarray(im.convert("RGB"), dtype=np.uint8)
    outline, children, _ = _layer_outline_and_children(layers, layer)
    _, files, told = _save_candidates_for_target(res, dest, layer, picture, outline, [layers.get(n).alpha > 0 for n in children if n in layers.names()])
    saved = {name: _copy_saved_candidates(folder, dest, rows) for name, rows in (doc.get("candidate_files") or {}).items()}
    saved[layer] = {**saved.get(layer, {}), **files}
    candidates = [*(doc.get("candidates") or ()), *told]
    shown = []
    for c in candidates:
        with Image.open(dest / saved[layer][c["id"]]) as im:
            shown.append({**c, "image": np.asarray(im.convert("RGB"), dtype=np.uint8)})
    removal_drafts.on_sheet(layer_fill_flat_pixel.build_choice_sheet(picture, outline, shown, dest / "choice_sheet.png"), candidates)
    if now := (doc.get("sequence") or {}).get("current_picture"):
        (dest / now).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(folder / now, dest / now)
    doc = {**doc, "status": "choose", "sheet": "choice_sheet.png", "candidates": candidates, "candidate_files": saved,
           "warnings": removal_drafts.failed_notes(res.get("failed_drafts"))}
    doc.pop("failed_drafts")
    path = layers.save(dest)
    assert_rest_exact(layerset.load(path), source, step_name="layerfill")
    _write(dest / "fill.json", {**doc, **_failed_of(res, dest, layer)})
    return path


@layer_signs.entry
def run_fill(step, dest, resolve, render=None):
    import shutil
    import numpy as np
    from PIL import Image
    import layer_fill_model
    import layer_fill_shared
    import layerset

    dest = Path(dest)
    layers = layerset.load(resolve(step["layerset"]))
    layer_signs.hold(layers, _fill_lifts(step, layers, resolve))
    picture = resolve(step["input"]) if step.get("input") else None
    source = load_source(picture) if picture else layers.composite()
    choose = step.get("choose") if step.get("choose") is not None else step.get("choices")
    proposals_ref = step.get("proposals")
    raw_engine = step.get("engine")
    is_replay = (proposals_ref is not None) and (choose is not None)
    if step.get("redraw"):
        check_fill({**step, "kind": "layerfill"}, "engine")
        return _fill_again(step, dest, resolve, layers, source, render)

    # Explicit non-shared engines (cpu or registered fill engines) route through `_drawn`
    # so plan.py and run_fill agree on engine, model availability, settings, and licence.
    if not is_replay and raw_engine not in (None, "auto", "source", "shared"):
        check_fill({**step, "kind": "layerfill"}, "engine")
        chosen_eng = fill_engine(step, "engine")
        recipe = step.get("recipe")
        if recipe is None and (step.get("settings") or picture is not None) and chosen_eng != "cpu":
            recipe, _ = _own(step, "engine", picture, resolve, layers=layers)
        fb_runner = layer_fill_model.render_runner(dest / "fill_stage", render) if (render is not None and chosen_eng != "cpu") else None
        layers, report = _drawn(step, layers, source, method=step.get("method", "auto"), extent=step.get("extent", "hull"),
                              engine=chosen_eng, seed=step.get("seed", 17), runner=fb_runner, recipe=recipe,
                              reach=step.get("reach"), check=step.get("check", "look"), retry=step.get("retry"),
                              leftovers=step.get("leftovers", True), depth=layers.depth_float(), in_place=True)
        report["engine"] = chosen_eng
        report["licence"] = {"engine": chosen_eng, **fill_licence(chosen_eng, recipe)}
        report["failed"] = list(report.get("failed") or ())
        report["warnings"] = place_warnings(report)
        path = _fill_saved(layers, source, dest, step.get("pixel_art"))
        _write(dest / "fill.json", report)
        return path

    import removal_drafts

    seed = int(step.get("seed", 17))
    asks = removal_drafts.asks(step)
    spec = shared_fill_spec(asks[0]["edit_model"])
    edit_model = spec["edit_model"]
    drawn_with = lambda rows: {  # noqa: E731 - each model with its terms, where a call names more than one
        "drafts": rows, "licences": removal_drafts.licences(dict.fromkeys(a["edit_model"] for a in rows))}
    extra_facts = drawn_with(asks) if len({a["edit_model"] for a in asks}) > 1 or any("prompt" in a for a in asks) else {}
    cutouts = []
    cut = cutter(render, dest / "look", cutouts) if step.get("look", True) else None      # what shows a gap in the lifted thing
    multi_names = step.get("layers")
    if isinstance(multi_names, list) and len(multi_names) == 1 and not step.get("layer"):
        step = {**step, "layer": multi_names[0]}
        multi_names = None

    # 1. Apply agent's choice from saved proposals without re-running earlier GPU edits (single or stopped sequence).
    if proposals_ref is not None and choose is not None:
        check_fill({**step, "kind": "layerfill"}, "engine")
        prop_path = Path(resolve(proposals_ref))
        if prop_path.is_dir():
            prop_path = prop_path / "fill.json"
        prop_doc = json.loads(prop_path.read_text(encoding="utf-8-sig"))
        prop_dir = prop_path.parent
        seq_state = prop_doc.get("sequence") if isinstance(prop_doc.get("sequence"), dict) else None

        # 1a. Resuming a stopped multi-layer sequence: apply current target's saved candidate, then continue remaining.
        if seq_state is not None and seq_state.get("current"):
            original_sha = seq_state.get("original_picture_sha256")
            if original_sha and _picture_pixels_sha256(source) != original_sha:
                raise ValueError("Cannot resume the saved fill sequence: the original picture changed.")
            cur_tgt = str(seq_state["current"])
            ordered_targets = list(seq_state.get("ordered_targets") or [])
            done_targets = list(seq_state.get("done") or [])
            remaining_targets = list(seq_state.get("remaining") or [])
            cur_pic_rel = seq_state.get("current_picture")
            cur_pic_path = (prop_dir / cur_pic_rel) if isinstance(cur_pic_rel, str) else None
            if cur_pic_path is not None and cur_pic_path.is_file():
                with Image.open(cur_pic_path) as im:
                    cur_pic = np.asarray(im.convert("RGB"), dtype=np.uint8)
            elif done_targets:
                raise ValueError("Cannot resume the saved fill sequence: the emptied picture is missing.")
            else:
                cur_pic = np.ascontiguousarray(source[..., :3], dtype=np.uint8)

            cid = choose.get(cur_tgt) if isinstance(choose, dict) else str(choose)
            if not cid:
                raise ValueError(f"layerfill sequence resume: missing choice for current layer {cur_tgt!r}")
            if cur_tgt not in layers.names():
                raise ValueError(f"layerfill choose: unknown layer {cur_tgt!r}")
            bindings_in = prop_doc.get("binding") if isinstance(prop_doc.get("binding"), dict) else {}
            if cur_tgt in bindings_in:
                _check_proposal_binding(layers, cur_pic, cur_tgt, bindings_in[cur_tgt])
            saved_map = (prop_doc.get("candidate_files") or {}).get(cur_tgt) or {}
            rel = saved_map.get(str(cid))
            if not isinstance(rel, str):
                raise ValueError(f"layerfill choose: candidate {cid!r} not found for {cur_tgt!r} in {prop_path}"
                                 + removal_drafts.not_drawn(cid, (prop_doc.get("failed_drafts") or {}).get(cur_tgt)))
            cpath = prop_dir / rel
            if not cpath.is_file():
                raise ValueError(f"layerfill choose: saved plate missing at {cpath}")
            with Image.open(cpath) as im:
                plate = np.asarray(im.convert("RGB"), dtype=np.uint8)
            cand_engine, cand_seed = _candidate_way(
                prop_doc.get("candidates"), cid,
                prop_doc.get("engine") or edit_model,
                prop_doc.get("seed") if prop_doc.get("seed") is not None else seed,
            )

            warn_list = []
            applied = dict(prop_doc.get("applied") or {})
            chosen_all = dict(prop_doc.get("chosen") or {})
            all_cand_files = {
                target: _copy_saved_candidates(prop_dir, dest, candidates)
                for target, candidates in (prop_doc.get("candidate_files") or {}).items()
            }
            all_bindings = dict(bindings_in)

            info = _apply_lift_to_layerset(
                layers, source, cur_tgt, plate, candidate_id=str(cid),
                engine=cand_engine, seed=cand_seed, dest=dest,
                look=bool(step.get("look", True)), cut=cut, warnings_out=warn_list,
                picture_before=cur_pic, already_lifted=done_targets,
            )
            applied[cur_tgt] = {
                "chosen": str(cid),
                "seed": cand_seed,
                "updated_layers": info["updated_layers"],
                **({"added_layers": info["added_layers"]} if info["added_layers"] else {}),
                **({"shades": info["shades"]} if info["shades"] else {}),
            }
            chosen_all[cur_tgt] = str(cid)
            done_targets.append(cur_tgt)
            cur_pic = info.get("after", plate)
            open_notes = list(info["open"])
            seq_steps = list(prop_doc.get("steps") or ())
            if seq_steps and seq_steps[-1].get("layer") == cur_tgt:
                seq_steps[-1] = {**seq_steps[-1], "status": "ok", "chosen": str(cid)}

            # Continue through remaining targets if any.
            resume_asks = asks if any(step.get(k) for k in removal_drafts.FIELDS) else removal_drafts.asks(
                {"drafts": prop_doc.get("drafts"), "edit_model": prop_doc.get("edit_model")})
            resume_spec = shared_fill_spec(resume_asks[0]["edit_model"])
            resume_edit_model = resume_spec["edit_model"]
            continued = bool(remaining_targets)
            carried_recipe = step.get("recipe") or (layers.source or {}).get("recipe") or ((layers.tree or {}).get("recipe"))
            stage_dir = dest / "fill_behind_stage"
            stage_dir.mkdir(parents=True, exist_ok=True)
            fb_runner = layer_fill_model.render_runner(stage_dir, render) if render is not None else None
            seq_dir = dest / "sequence"
            seq_dir.mkdir(parents=True, exist_ok=True)

            status = "ok"
            next_sheet = None
            next_cands = prop_doc.get("candidates")
            cur_pending = None
            failed_now = _failed_kept(prop_doc, prop_dir)
            while remaining_targets:
                nxt = remaining_targets.pop(0)
                if nxt not in layers.names():
                    raise ValueError(f"layerfill: unknown layer {nxt!r}")
                omask, children, nbrs = _layer_outline_and_children(layers, nxt, exclude_neighbours=done_targets)
                twords, bwords = _layer_words(layers, nxt)
                nxt_choose = choose.get(nxt) if isinstance(choose, dict) else None
                item = {"name": twords, "mask": omask, "behind": bwords}
                if children:
                    item["belongs"] = children
                if nbrs is not None:
                    item["neighbours"] = nbrs
                if nxt_choose is not None:
                    item["choose"] = nxt_choose
                seq_kw = {
                    "recipe": carried_recipe,
                    "seeds": (seed, seed + 1),
                    "edit_model": resume_edit_model,
                    "drafts": removal_drafts.of(resume_asks, nxt, ordered_targets),
                    "unattended": bool(step.get("unattended", False)),
                    "stage": stage_dir / f"seq_{len(done_targets) + 1:02d}_{nxt}",
                }
                if fb_runner is not None:
                    seq_kw["runner"] = fb_runner
                sres = layer_fill_shared.fill_sequence(cur_pic, [item], **seq_kw)
                child_masks = [layers.get(cn).alpha > 0 for cn in children if cn in layers.names()]
                s_step = (sres.get("steps") or [sres])[-1]
                sheet_rel, cfiles, csumm = _save_candidates_for_target(s_step, dest, nxt, cur_pic, omask, child_masks)
                if cfiles:
                    all_cand_files[nxt] = cfiles
                all_bindings[nxt] = _proposal_binding(layers, cur_pic, nxt)
                seq_steps.append({
                    "step": len(done_targets) + 1, "layer": nxt, "name": twords,
                    "status": sres.get("status"), "proposal": s_step.get("proposal"), "style_mode": s_step.get("style_mode"),
                })
                if sres.get("status") in layer_fill_shared.DRAWN and sres.get("image") is not None:
                    nxt_cid = str(s_step.get("chosen") or nxt_choose or s_step.get("proposal") or "sequence")
                    nxt_eng, nxt_seed = _candidate_way(
                        s_step.get("candidates") or sres.get("candidates"), nxt_cid, resume_edit_model, seed,
                    )
                    info_n = _apply_lift_to_layerset(
                        layers, source, nxt, sres["image"], candidate_id=nxt_cid,
                        engine=nxt_eng, seed=nxt_seed, dest=dest,
                        look=bool(step.get("look", True)), cut=cut, warnings_out=warn_list,
                        picture_before=cur_pic, already_lifted=done_targets,
                    )
                    applied[nxt] = {
                        "chosen": nxt_cid,
                        "updated_layers": info_n["updated_layers"],
                        **({"added_layers": info_n["added_layers"]} if info_n["added_layers"] else {}),
                        **({"shades": info_n["shades"]} if info_n["shades"] else {}),
                    }
                    chosen_all[nxt] = nxt_cid
                    done_targets.append(nxt)
                    cur_pic = info_n.get("after", sres["image"])
                    open_notes = list(info_n["open"])
                    next_sheet = sheet_rel or next_sheet
                    next_cands = csumm or next_cands
                    continue
                status = sres.get("status") or "choose"
                cur_pending = nxt
                failed_now = _failed_of(s_step, dest, nxt)
                warn_list.extend(removal_drafts.failed_notes(s_step.get("failed_drafts")))
                next_sheet = sheet_rel
                next_cands = csumm
                break

            cur_pic_file = seq_dir / f"cur_{len(done_targets):02d}.png"
            Image.fromarray(cur_pic).save(cur_pic_file)
            report = {
                "engine": resume_spec["engine"] if continued else prop_doc.get("engine") or resume_spec["engine"],
                "edit_model": resume_edit_model if continued else prop_doc.get("edit_model") or resume_edit_model,
                "layer": cur_pending or cur_tgt,
                "layers": ordered_targets,
                "licence": dict(resume_spec["licence"]) if continued else prop_doc.get("licence") or dict(resume_spec["licence"]),
                **(drawn_with(resume_asks) if prop_doc.get("licences") or extra_facts else {}),
                "failed": [],
                "warnings": warn_list,
                "status": status,
                "sheet": next_sheet,
                "chosen": chosen_all,
                "applied": applied,
                "open": open_notes,
                "steps": seq_steps,
                "candidates": next_cands,
                "candidate_files": all_cand_files,
                "binding": all_bindings,
                "sequence": {
                    "ordered_targets": ordered_targets,
                    "done": done_targets,
                    "current": cur_pending,
                    "remaining": remaining_targets,
                    "current_picture": str(cur_pic_file.relative_to(dest)),
                    "original_picture_sha256": _picture_pixels_sha256(source if picture else layers.composite()),
                },
                "style_mode": prop_doc.get("style_mode"),
                **failed_now,
            }
            path = _fill_saved(layers, source, dest, step.get("pixel_art"))
            if cutouts:
                report["cutouts"] = cutouts
            _write(dest / "fill.json", report)
            return path

        default_tgt = step.get("layer") or prop_doc.get("layer") or _pick_fill_target(layers, None)
        choices = choose if isinstance(choose, dict) else {default_tgt: str(choose)}
        bindings_in = prop_doc.get("binding") if isinstance(prop_doc.get("binding"), dict) else {}
        cand_meta_by_id = {
            str(c.get("id")): c for c in (prop_doc.get("candidates") or ()) if isinstance(c, dict) and c.get("id")
        }
        applied = {}
        open_notes = []
        warn_list = []
        copied_files = {}
        bindings_out = dict(bindings_in)
        for tgt, cid in choices.items():
            if not tgt or tgt not in layers.names():
                raise ValueError(f"layerfill choose: unknown layer {tgt!r}")
            if tgt in bindings_in:
                _check_proposal_binding(layers, source, tgt, bindings_in[tgt])
            saved_map = (prop_doc.get("candidate_files") or {}).get(tgt) or prop_doc.get("candidate_files") or {}
            rel = saved_map.get(str(cid))
            if not isinstance(rel, str):
                raise ValueError(f"layerfill choose: candidate {cid!r} not found in {prop_path}"
                                 + removal_drafts.not_drawn(cid, (prop_doc.get("failed_drafts") or {}).get(tgt)))
            cpath = prop_dir / rel
            if not cpath.is_file():
                raise ValueError(f"layerfill choose: saved plate missing at {cpath}")
            with Image.open(cpath) as im:
                plate = np.asarray(im.convert("RGB"), dtype=np.uint8)
            cand_engine, cand_seed = _candidate_way(
                prop_doc.get("candidates"), cid,
                prop_doc.get("engine") or edit_model,
                prop_doc.get("seed") if prop_doc.get("seed") is not None else seed,
            )
            info = _apply_lift_to_layerset(
                layers, source, tgt, plate, candidate_id=str(cid),
                engine=cand_engine, seed=cand_seed, dest=dest,
                look=bool(step.get("look", True)), cut=cut, warnings_out=warn_list,
            )
            if isinstance(bindings_in.get(tgt), dict):
                bindings_out[tgt] = {**bindings_in[tgt], "accepted_outline_sha256": _core_outline_sha256(layers, tgt)}
            applied[tgt] = {
                "chosen": str(cid),
                "seed": cand_seed,
                "updated_layers": info["updated_layers"],
                **({"added_layers": info["added_layers"]} if info["added_layers"] else {}),
                **({"shades": info["shades"]} if info["shades"] else {}),
            }
            open_notes.extend(info["open"])
            tgt_copied = _copy_saved_candidates(prop_dir, dest, saved_map)
            if tgt_copied:
                copied_files[tgt] = tgt_copied
        replay_spec = shared_fill_spec(step.get("edit_model") or prop_doc.get("edit_model"))
        report = {
            "engine": prop_doc.get("engine") or replay_spec["engine"],
            "edit_model": prop_doc.get("edit_model") or replay_spec["edit_model"],
            "layer": default_tgt,
            "licence": prop_doc.get("licence") or dict(replay_spec["licence"]),
            **{k: prop_doc[k] for k in ("drafts", "licences") if prop_doc.get(k)},
            "failed": [],
            "warnings": warn_list,
            "status": "ok",
            "chosen": choices,
            "applied": applied,
            "open": open_notes,
            "candidates": prop_doc.get("candidates"),
            "candidate_files": copied_files or prop_doc.get("candidate_files"),
            "binding": bindings_out,
            "style_mode": prop_doc.get("style_mode"),
            **_failed_kept(prop_doc, prop_dir),
        }
        path = _fill_saved(layers, source, dest, step.get("pixel_art"))
        if cutouts:
            report["cutouts"] = cutouts
        _write(dest / "fill.json", report)
        return path

    carried_recipe = step.get("recipe")
    if carried_recipe is None and (step.get("settings") or raw_engine == "source") and (step.get("settings") or picture is not None):
        carried_recipe, _ = _own(step, "engine", picture, resolve, layers=layers)
    if carried_recipe is None:
        carried_recipe = (layers.source or {}).get("recipe") or ((layers.tree or {}).get("recipe"))
    stage_dir = dest / "fill_behind_stage"
    stage_dir.mkdir(parents=True, exist_ok=True)
    fb_runner = layer_fill_model.render_runner(stage_dir, render) if render is not None else None

    def _copy_sheet(sheet_src):
        if isinstance(sheet_src, (str, Path)) and Path(sheet_src).is_file():
            sheet_dst = dest / "choice_sheet.png"
            shutil.copy2(sheet_src, sheet_dst)
            return sheet_dst.name
        if sheet_src is not None and hasattr(sheet_src, "__array_interface__"):
            sheet_dst = dest / "choice_sheet.png"
            Image.fromarray(np.asarray(sheet_src, dtype=np.uint8)).save(sheet_dst)
            return sheet_dst.name
        return None

    # 2. Multi-layer peel front-to-back via layer_fill_shared.fill_sequence (resumable when stopped for choice).
    if isinstance(multi_names, list) and len(multi_names) >= 2:
        from scipy import ndimage

        for nm in multi_names:
            if nm not in layers.names():
                raise ValueError(f"layerfill: unknown layer {nm!r}")
        z_order = {la.name: i for i, la in enumerate(layers.ordered())}
        ordered_targets = sorted(dict.fromkeys(multi_names), key=lambda n: -z_order[n])
        init_outlines = {}
        init_children = {}
        for nm in ordered_targets:
            omask, children, _ = _layer_outline_and_children(layers, nm)
            init_outlines[nm] = omask
            init_children[nm] = children

        # If any target touches/overlaps another target, lift step-by-step so `layer_rounds.lift` searches
        # the emptied picture to complete the next thing's outline and already-lifted covers stop blocking it.
        targets_overlap = any(
            bool(np.any(ndimage.binary_dilation(init_outlines[a], iterations=2) & init_outlines[b]))
            for i, a in enumerate(ordered_targets) for b in ordered_targets[i + 1:]
        )

        seq_dir = dest / "sequence"
        seq_dir.mkdir(parents=True, exist_ok=True)
        cur_pic = np.ascontiguousarray(source[..., :3], dtype=np.uint8)
        done_targets = []
        applied = {}
        chosen_all = {}
        open_notes = []
        warn_list = []
        all_cand_files = {}
        all_bindings = {}
        seq_steps = []
        sheet_rel = None
        last_cands = []
        cur_pending, failed_now = None, {}
        remaining_targets = []
        final_status = "ok"

        if targets_overlap:
            for idx_nm, nm in enumerate(ordered_targets):
                omask, children, nbrs = _layer_outline_and_children(layers, nm, exclude_neighbours=done_targets)
                twords, bwords = _layer_words(layers, nm)
                item = {"name": twords, "mask": omask, "behind": bwords}
                if children:
                    item["belongs"] = children
                if nbrs is not None:
                    item["neighbours"] = nbrs
                if isinstance(choose, dict) and nm in choose:
                    item["choose"] = choose[nm]
                seq_kw = {
                    "recipe": carried_recipe,
                    "seeds": (seed, seed + 1),
                    "edit_model": edit_model,
                    "drafts": removal_drafts.of(asks, nm, ordered_targets),
                    "unattended": bool(step.get("unattended", False)),
                    "stage": stage_dir / f"seq_{idx_nm + 1:02d}_{nm}",
                }
                if fb_runner is not None:
                    seq_kw["runner"] = fb_runner
                sres = layer_fill_shared.fill_sequence(cur_pic, [item], **seq_kw)
                s_step = (sres.get("steps") or [sres])[-1]
                child_masks = [layers.get(cn).alpha > 0 for cn in children if cn in layers.names()]
                seq_steps.append({
                    "step": idx_nm + 1, "layer": nm, "name": s_step.get("name") or twords,
                    **{k: s_step.get(k) for k in ("status", "proposal", "style_mode") if k in s_step},
                })
                if sres.get("status") in layer_fill_shared.DRAWN and sres.get("image") is not None:
                    cid_used = str(s_step.get("chosen") or (choose.get(nm) if isinstance(choose, dict) else None)
                                   or s_step.get("proposal") or "sequence")
                    step_eng, step_seed = _candidate_way(
                        s_step.get("candidates") or sres.get("candidates"), cid_used, edit_model, seed,
                    )
                    info = _apply_lift_to_layerset(
                        layers, source, nm, sres["image"], candidate_id=cid_used,
                        engine=step_eng, seed=step_seed, dest=dest,
                        look=bool(step.get("look", True)), cut=cut, warnings_out=warn_list,
                        picture_before=cur_pic, already_lifted=done_targets,
                    )
                    applied[nm] = {
                        "chosen": cid_used,
                        "updated_layers": info["updated_layers"],
                        **({"added_layers": info["added_layers"]} if info["added_layers"] else {}),
                    }
                    chosen_all[nm] = cid_used
                    done_targets.append(nm)
                    cur_pic = info.get("after", sres["image"])
                    open_notes = list(info["open"])
                    sheet_rel = _copy_sheet(sres.get("sheet")) or sheet_rel
                else:
                    final_status = sres.get("status") or "choose"
                    cur_pending = nm
                    failed_now = _failed_of(s_step, dest, nm)
                    warn_list.extend(removal_drafts.failed_notes(s_step.get("failed_drafts")))
                    s_rel, cfiles, csumm = _save_candidates_for_target(
                        {**s_step, "sheet": s_step.get("sheet") or sres.get("sheet"), "candidates": s_step.get("candidates") or sres.get("candidates")},
                        dest, nm, cur_pic, omask, child_masks,
                    )
                    sheet_rel = s_rel or sheet_rel
                    if cfiles:
                        all_cand_files[nm] = cfiles
                    all_bindings[nm] = _proposal_binding(layers, cur_pic, nm)
                    last_cands = csumm
                    remaining_targets.extend(ordered_targets[idx_nm + 1:])
                    break
        else:
            things = []
            for idx_nm, nm in enumerate(ordered_targets):
                omask, children, nbrs = _layer_outline_and_children(layers, nm, exclude_neighbours=ordered_targets[:idx_nm])
                twords, bwords = _layer_words(layers, nm)
                item = {"name": twords, "mask": omask, "behind": bwords}
                if children:
                    item["belongs"] = children
                if nbrs is not None:
                    item["neighbours"] = nbrs
                if isinstance(choose, dict) and nm in choose:
                    item["choose"] = choose[nm]
                item["drafts"] = removal_drafts.of(asks, nm, ordered_targets)
                things.append(item)
            seq_kw = {
                "recipe": carried_recipe,
                "seeds": (seed, seed + 1),
                "edit_model": edit_model,
                "unattended": bool(step.get("unattended", False)),
                "stage": stage_dir,
            }
            if fb_runner is not None:
                seq_kw["runner"] = fb_runner
            res = layer_fill_shared.fill_sequence(source[..., :3], things, **seq_kw)
            final_status = res.get("status")
            step_rows = list(res.get("steps") or ())
            sheet_rel = _copy_sheet(res.get("sheet"))
            for idx_nm, nm in enumerate(ordered_targets):
                if idx_nm >= len(step_rows):
                    remaining_targets.append(nm)
                    continue
                s_step = step_rows[idx_nm] if isinstance(step_rows[idx_nm], dict) else {}
                st_val = s_step.get("status")
                seq_steps.append({
                    "step": idx_nm + 1, "layer": nm, "name": s_step.get("name") or nm,
                    **{k: s_step.get(k) for k in ("status", "proposal", "style_mode") if k in s_step},
                })
                child_masks = [layers.get(cn).alpha > 0 for cn in init_children[nm] if cn in layers.names()]
                if st_val in layer_fill_shared.DRAWN and (s_step.get("image") is not None or res.get("image") is not None):
                    plate_img = s_step.get("image") if s_step.get("image") is not None else res["image"]
                    cid_used = str(s_step.get("chosen") or (choose.get(nm) if isinstance(choose, dict) else None)
                                   or s_step.get("proposal") or "sequence")
                    step_eng, step_seed = _candidate_way(
                        s_step.get("candidates") or res.get("candidates"), cid_used, edit_model, seed,
                    )
                    info = _apply_lift_to_layerset(
                        layers, source, nm, plate_img, candidate_id=cid_used,
                        engine=step_eng, seed=step_seed, dest=dest,
                        look=bool(step.get("look", True)), cut=cut, warnings_out=warn_list,
                        picture_before=cur_pic, already_lifted=done_targets,
                    )
                    applied[nm] = {
                        "chosen": cid_used,
                        "updated_layers": info["updated_layers"],
                        **({"added_layers": info["added_layers"]} if info["added_layers"] else {}),
                    }
                    chosen_all[nm] = cid_used
                    done_targets.append(nm)
                    cur_pic = info.get("after", plate_img)
                    open_notes = list(info["open"])
                else:
                    cur_pending = nm
                    failed_now = _failed_of(s_step, dest, nm)
                    warn_list.extend(removal_drafts.failed_notes(s_step.get("failed_drafts")))
                    s_rel, cfiles, csumm = _save_candidates_for_target(
                        {**s_step, "sheet": s_step.get("sheet") or res.get("sheet"), "candidates": s_step.get("candidates") or res.get("candidates")},
                        dest, nm, cur_pic, init_outlines[nm], child_masks,
                    )
                    sheet_rel = s_rel or sheet_rel
                    if cfiles:
                        all_cand_files[nm] = cfiles
                    all_bindings[nm] = _proposal_binding(layers, cur_pic, nm)
                    last_cands = csumm
                    remaining_targets.extend(ordered_targets[idx_nm + 1:])
                    break

        cur_pic_file = seq_dir / f"cur_{len(done_targets):02d}.png"
        Image.fromarray(cur_pic).save(cur_pic_file)
        report = {
            "engine": spec["engine"],
            "edit_model": edit_model,
            "layer": cur_pending or ordered_targets[0],
            **failed_now,
            "layers": ordered_targets,
            "licence": dict(spec["licence"]),
            **extra_facts,
            "failed": [],
            "warnings": warn_list,
            "status": final_status,
            "sheet": sheet_rel,
            "steps": seq_steps,
            **({"chosen": chosen_all} if chosen_all else {}),
            **({"applied": applied} if applied else {}),
            **({"open": open_notes} if open_notes else {}),
            **({"candidates": last_cands} if last_cands else {}),
            **({"candidate_files": all_cand_files} if all_cand_files else {}),
            **({"binding": all_bindings} if all_bindings else {}),
            "sequence": {
                "ordered_targets": ordered_targets,
                "done": done_targets,
                "current": cur_pending,
                "remaining": remaining_targets,
                "current_picture": str(cur_pic_file.relative_to(dest)),
                "original_picture_sha256": _picture_pixels_sha256(source if picture else layers.composite()),
            },
        }
        path = _fill_saved(layers, source, dest, step.get("pixel_art"))
        if cutouts:
            report["cutouts"] = cutouts
        _write(dest / "fill.json", report)
        return path

    # 3. Single foreground thing via layer_fill_shared.fill_behind (no automatic CPU smear!).
    fg_name = _pick_fill_target(layers, step.get("layer"))
    report = {
        "engine": spec["engine"],
        "edit_model": edit_model,
        "layer": fg_name,
        "licence": dict(spec["licence"]),
        **extra_facts,
        "failed": [],
        "warnings": [],
    }
    if not step.get("layer") and fg_name is not None:
        report["warnings"].append(
            f"No layer was named. Selected {fg_name!r}, the largest eligible foreground layer, to paint behind. "
            "Set layer to name the thing you want."
        )
    if fg_name is None:
        report["status"] = "ok"
        path = _fill_saved(layers, source, dest, step.get("pixel_art"))
        if cutouts:
            report["cutouts"] = cutouts
        _write(dest / "fill.json", report)
        return path

    fg_mask, child_names, neighbours_mask = _layer_outline_and_children(layers, fg_name)
    thing_words, behind_words = _layer_words(layers, fg_name)
    choose_for_fg = choose.get(fg_name) if isinstance(choose, dict) else choose
    fb_kwargs = {
        "behind": behind_words,
        "recipe": carried_recipe,
        "seeds": (seed, seed + 1),
        "edit_model": edit_model,
        "drafts": removal_drafts.of(asks, fg_name, [fg_name]),
        "choose": choose_for_fg,
        "unattended": bool(step.get("unattended", False)),
        "stage": stage_dir,
    }
    if child_names:
        fb_kwargs["belongs"] = child_names
    if neighbours_mask is not None:
        fb_kwargs["neighbours"] = neighbours_mask
    if fb_runner is not None:
        fb_kwargs["runner"] = fb_runner
    res = layer_fill_shared.fill_behind(source[..., :3], fg_mask, thing_words, **fb_kwargs)

    # Save choice sheet & candidate plates so the agent can inspect and pick (or re-pick!) with zero extra GPU work.
    sheet_rel = _copy_sheet(res.get("sheet"))
    cand_files = {}
    cand_summaries = []
    child_masks = [layers.get(cn).alpha > 0 for cn in child_names if cn in layers.names()]
    for c in (res.get("candidates") or ()):
        cid = str(c.get("id") or "")
        if not cid:
            continue
        c_rel = f"candidates/{fg_name}/{cid}.png"
        saved = _save_candidate_plate(c, res, dest / c_rel)
        if saved is not None:
            cand_files[cid] = c_rel
        cand_summaries.append(_audit_candidate_notes(source[..., :3], saved, fg_mask, c, child_masks=child_masks))

    binding_for_fg = _proposal_binding(layers, source, fg_name)
    report.update({
        "status": res.get("status"),
        "style_mode": res.get("style_mode"),
        "proposal": res.get("proposal"),
        "sheet": sheet_rel,
        "candidates": cand_summaries,
        "candidate_files": {fg_name: cand_files},
        "binding": {fg_name: binding_for_fg},
        **({"belongs": child_names} if child_names else {}),
        **_failed_of(res, dest, fg_name),
    })
    report["warnings"].extend(removal_drafts.failed_notes(res.get("failed_drafts")))
    if res.get("status") in layer_fill_shared.DRAWN and res.get("image") is not None:
        chosen_id = res.get("chosen") or choose_for_fg or res.get("proposal") or "chosen"
        cand_eng, cand_seed = _candidate_way(res.get("candidates"), chosen_id, edit_model, seed)
        info = _apply_lift_to_layerset(
            layers, source, fg_name, res["image"], candidate_id=str(chosen_id),
            engine=cand_eng, seed=cand_seed, dest=dest,
            look=bool(step.get("look", True)), cut=cut, warnings_out=report["warnings"],
        )
        report["chosen"] = {fg_name: str(chosen_id)}
        report["applied"] = {
            fg_name: {
                "chosen": str(chosen_id),
                "updated_layers": info["updated_layers"],
                **({"added_layers": info["added_layers"]} if info["added_layers"] else {}),
                **({"shades": info["shades"]} if info["shades"] else {}),
            }
        }
        report["open"] = info["open"]
    path = _fill_saved(layers, source, dest, step.get("pixel_art"))
    if cutouts:
        report["cutouts"] = cutouts
    _write(dest / "fill.json", report)
    return path


def run_clean(step, dest, resolve):
    import layerset

    layers = layerset.load(resolve(step["layerset"]))
    source = load_source(resolve(step["input"]))
    if source.shape[:2] != (layers.height, layers.width):
        raise ValueError("Input and layerset must have the same canvas size")
    layers, report = clean(layers, source, unmix=step.get("unmix", True), specks=step.get("specks", True),
                           fringe=step.get("fringe", False), min_island=step.get("min_island", 16),
                           bleed=step.get("bleed", 2), pixel_art=step.get("pixel_art"))
    whole_cells(layers, source, dest, step.get("pixel_art"))
    assert_rest_exact(layers, source, step_name="layerclean")
    path = layers.save(dest)
    _write(dest / "cleanup.json", report)
    return path


OLD_CHAIN = ("coarse", "rig")       # these profiles divide a figure into parts, by the chain before the rounds
ROUND_FILLS = (None, "auto", "source", "klein", "cpu")   # what paints in rounds; the other engines belong to the figure profiles
LOOKS = 4               # pictures the finder may search for one round of the budget
ROUND_PASSES, ROUND_SECONDS = 24, 1800  # drawings for one round of the budget: four for each of three large things and two for each of six groups of small ones (the picture's own model doubles them); seconds for one picture


def takes_depth(step, source=None):
    """Whether the rounds measure depth: unless the caller says `depth: false`, and not on pixel art, where it means nothing. Before the
    picture is there (`source` None) only what the caller says counts."""
    import layer_fill_flat_pixel

    if step.get("depth") is False or step.get("pixel_art"):
        return False
    return source is None or step.get("pixel_art") is False or layer_fill_flat_pixel.detect_fill_style(source[..., :3])["style_mode"] != "pixel_art"


def in_rounds(step):
    """Whether a layerise step goes in rounds. Only a figure profile leaves them; a fill never changes the way by itself."""
    return step.get("profile") not in OLD_CHAIN


class _Eyes:
    """The finder's answers of a run, kept per picture and word: people for the checks, and only requested staying words for owners.

    One model load answers all that is known to be asked: `search` takes the watch words of its picture along, as the next round begins
    with it, and `ahead` asks for several pictures at once. Every question is a search of its own, so none changes another's finds."""

    WATCH = ("person", "animal")

    def __init__(self, folder, words=(), most=99, *, watch=WATCH, saves=None):
        self.folder, self.seen, self.most = Path(folder), {}, most
        self.watch = tuple(watch)
        self.saves = saves
        self.words = list(dict.fromkeys([*words, *self.watch]))
        self.staying = []

    def __call__(self, picture):
        if not self.watch:
            return []
        return [(f["word"], f["score"], f["mask"]) for f in self._finds(picture, self.watch) if f["word"] in self.watch]

    def expect(self, words):
        """The words a round will search for once its things are lifted."""
        self.staying = sorted({w for w in words if w})

    def ahead(self, *pictures, last=False):
        """The next pictures to be looked at. The round's `last` drawing may stay as it is and be searched for owners too."""
        if self.watch:
            self._ask([(p, self.watch) for p in pictures] + ([(pictures[-1], self.staying)] if last else []))

    def hands(self, pictures):
        """What the finder sees of hands, arms and sleeves in each picture, in one load: [(word, score, bool mask)]."""
        import layer_hands

        return [[(f["word"], f["score"], f["mask"] > .5) for w in layer_hands.WORDS for f in (kept or {}).get(w, ())]
                for kept in self._ask([(p, layer_hands.WORDS) for p in pictures])]

    def find(self, pictures, words):
        """The finds of `words` in each picture, in one load."""
        return [[f for w in words for f in (kept or {}).get(w, ())] for kept in self._ask([(p, words) for p in pictures])]

    def search(self, picture, words):
        wanted = list(dict.fromkeys(w for w in words if w))
        if not wanted:
            return []
        self._ask([(picture, wanted), (picture, self.watch)])
        return [f for f in self._finds(picture, wanted) if f["word"] in wanted and f["score"] >= 0.5]

    def observations(self, asks):
        """Keep complete finder answers, including empty answers and the emitted labels."""
        import layer_discover
        import layer_saves

        if self.saves is None:
            return layer_discover.look_for_all(asks)
        return self.saves.measure_many(
            "sam3",
            [([layer_saves.content(file), words], here, (file,)) for file, words, here in asks],
            lambda pending: layer_discover.look_for_all([asks[n] for n in pending]),
        )

    def things(self, pictures, words, leave=()):
        """What the finder sees in each of `pictures`, by `words` and its own list of things, without the words `leave`. Asked in one load and
        not kept: these are drawings to choose from, most of which nobody meets again."""
        import layer_discover
        import layer_saves

        ask = [w for w in dict.fromkeys([*words, *layer_discover.THINGS]) if w not in leave]
        asks, self.rounds = [], getattr(self, "rounds", 0) + 1
        for n, picture in enumerate(pictures):
            here = self.folder / f"drawings_{self.rounds:02d}" / f"{n}"
            here.mkdir(parents=True, exist_ok=True)
            layer_saves.save_image(picture, here / "picture.png")
            asks.append((here / "picture.png", [{"word": w, "source": "caller", "role": None} for w in ask], here))
        return [[f for f in finds if f["score"] >= 0.5] for finds in self.observations(asks)]

    def _finds(self, picture, words=None):
        ask_words = list(dict.fromkeys(words)) if words is not None else list(self.words)
        if not ask_words:
            return []
        kept = self._ask([(picture, ask_words)])[0]
        return [f for w in ask_words for f in (kept or {}).get(w, ())]

    def _ask(self, asks):
        """Look for what is not known yet of (picture, words), all in one load. Returns the kept {word: finds} of each picture, or None
        for a picture past the most."""
        import hashlib
        from PIL import Image

        kept, new = [], []
        for picture, words in asks:
            pic_key = (picture.shape, hashlib.sha256(picture.tobytes()).digest())
            fresh_pic = pic_key not in self.seen
            if fresh_pic:
                if not words or len(self.seen) >= self.most:
                    kept.append(None)
                    continue
                self.seen[pic_key] = (len(self.seen), {}, self.folder / f"{len(self.seen):03d}_0" / "picture.png")
            index, cache, file = self.seen[pic_key]
            kept.append(cache)
            missing = [w for w in dict.fromkeys(words) if w not in cache]
            if missing:
                here = self.folder / f"{index:03d}_{len(cache)}"
                here.mkdir(parents=True, exist_ok=True)
                if fresh_pic or not file.is_file():     # one file, so the finder reads the picture once
                    import layer_saves

                    layer_saves.save_image(picture, file)
                new.append((cache, missing, here, file))
                cache.update({w: [] for w in missing})
        if new:
            try:
                found = self.observations([(file, [{"word": w, "source": "caller", "role": None} for w in missing], here)
                                                     for _, missing, here, file in new])
            except BaseException:
                for cache, missing, *_ in new:          # not answered, so not known
                    for w in missing:
                        cache.pop(w, None)
                raise
            for (cache, missing, *_), finds in zip(new, found):
                for w in missing:
                    cache[w] = [f for f in finds if f.get("word") == w]
        return kept


def proposal(path):
    """(rows, tree) of a finished `layerfind`, from its `tree.json` (or its folder) with the masks beside it."""
    import layer_discover
    import layer_tree
    import numpy as np

    folder = Path(path) if Path(path).is_dir() else Path(path).parent
    if not (folder / "elements.json").is_file() and (folder / "layerset.json").is_file():
        raise ValueError("tree needs a layerfind proposal. To continue a layerise run, use its resume checkpoint. "
                         "Run ./art next RUN/STEP for the ready order.")
    tree = layer_tree.load(folder / "tree.json")
    parts = {p["name"]: p for p in tree["parts"]}
    masks, _ = layer_discover.load_elements(folder / "elements.json")
    rows = []
    for m in masks:
        p = parts.get(m["name"], {})
        rows.append({**m, "mask": np.asarray(m["mask"]) > 0.5, "word": p.get("word") or m.get("word"), "role": p.get("role") or m["role"],
                     "parent": p.get("parent"), "of": p.get("of"), "depth": p.get("depth") or [0, 1]})
    return rows, tree


def read_before(tree_path, path, tree):
    """(depth map or None, recipe or None, sha256 of the picture): what a proposal read from this very picture. Both are left
    out where the proposal was made from another one."""
    import hashlib
    import source_recipe

    sha, depth, recipe = hashlib.sha256(Path(path).read_bytes()).hexdigest(), None, None
    if tree_path is not None:
        folder = Path(tree_path) if Path(tree_path).is_dir() else Path(tree_path).parent
        doc = json.loads((folder / "elements.json").read_text(encoding="utf-8-sig"))
        if doc.get("source_sha256") == sha:
            recipe = doc.get("recipe")
            if isinstance(doc.get("depth"), str) and (folder / doc["depth"]).is_file():
                depth = _read_depth_by_format(folder / doc["depth"])
    if tree.get("source_sha256") not in (None, sha):
        tree.pop("recipe", None)
    if recipe is None:
        try:
            recipe = tree.get("recipe") or source_recipe.from_image(path, online=False)
        except (OSError, ValueError):
            pass
    return depth, recipe, sha


def carry(elements, rows, tree):
    """Hang each named thing on the one its `carried_by` names. Returns a sentence for each that could not be."""
    import numpy as np
    from layer_paint import grown, word_of
    from layer_rounds import _person

    notes, parts = [], {p["name"]: p for p in tree["parts"]}
    for name, carrier in carried_requests(elements).items():
        said = next(str(e.get("say") or e.get("prompt") or name) for e in elements if isinstance(e, dict) and e.get("name") == name)
        things = [r for r in rows if r["name"] == name or r.get("word") == said.lower()]
        targets = {r["name"] for r in things}
        others = [r for r in rows if r["name"] not in targets and r.get("role") not in ("scene", "shadow", "reflection")]
        for thing in things:
            near = grown(np.asarray(thing["mask"]) > 0.5, 0.02)
            touch = lambda r: int(((np.asarray(r["mask"]) > 0.5) & near).sum())  # noqa: E731
            able = [r for r in others if r["name"] == carrier or word_of(r["name"]) == carrier or carrier == "figure" and _person(r)]
            best = max(able, key=touch, default=None)
            if best is not None and (touch(best) or best["name"] == carrier):
                thing["parent"] = best["name"]
                parts.setdefault(thing["name"], {})["parent"] = best["name"]
            else:
                notes.append(f"{thing['name']} hangs on nothing here: no {carrier} was found beside it.")
    return notes


def open_faults(tree):
    """What is still wrong, one plain sentence each; the same open point across several layers is named once."""
    grouped = {}
    for p in tree["parts"]:
        for o in p.get("open") or ():
            key = (o.get("check"), tuple(o.get("at") or ()), o["say"], int(o.get("tried") or 0))
            grouped.setdefault(key, []).append(p["name"])
    out = []
    for (_check, at, say, tries), names in grouped.items():
        where = f" at {', '.join(map(str, at))} (left, top, right, bottom)" if at else ""
        tried = f" after {tries} tries" if tries else ""
        who = ", ".join(dict.fromkeys(names))
        out.append(f"{who}: {say}{where}{tried}.")
    return out


def numbers_sign(name, items):
    """The short sign of a sheet: it changes with the numbered places `items` of `name`."""
    import hashlib
    import json

    return hashlib.blake2b(json.dumps([name, items], separators=(",", ":")).encode("utf-8"), digest_size=4).hexdigest()


def places_sheet_id(tree, layer_name):
    """Short deterministic generation ID for the active numbered places on `layer_name`, or None if there are none."""
    import base64
    import binascii
    import hashlib
    import zlib

    part = next((p for p in (tree or {}).get("parts", ()) if isinstance(p, dict) and p.get("name") == layer_name), None)
    if not part:
        return None
    items = []
    for o in part.get("open") or ():
        if o.get("check") != "may_open":
            continue
        for p in o.get("places") or ():
            if isinstance(p, dict) and p.get("id"):
                raw_mask = str(p.get("mask") or "")
                try:
                    mask_bytes = zlib.decompress(base64.b64decode(raw_mask, validate=True))
                except (binascii.Error, zlib.error, ValueError):
                    mask_bytes = raw_mask.encode("utf-8")
                mask_sig = hashlib.blake2b(mask_bytes, digest_size=8).hexdigest()
                items.append((str(p["id"]), tuple(p.get("at") or ()), int(p.get("pixels") or 0), mask_sig))
    if not items:
        return None
    items.sort(key=lambda r: (int(r[0][1:]) if r[0].startswith("P") and r[0][1:].isdigit() else 0, r[0]))
    return numbers_sign(layer_name, items)


_OPENING_MIN_H = 200
_OPENING_MIN_SHARED_W = 600
_OPENING_MAX_PANEL_W = 900
_OPENING_MAX_PANEL_H = 700
_OPENING_MAX_ZOOM = 6
_OPENING_PAGE_MAX_H = 3200


def _opening_crop_layout(group, img_w, img_h):
    """Compute crop box `(bx0, by0, bx1, by1)` and `(panel_w, panel_h, scale)` for a list of offers,
    or None if a multi-place group cannot satisfy the readability guarantees:
    - Single place: `panel_h >= 200`.
    - Shared multi-place crop: `panel_h >= 200` and (`panel_w >= 600` or every place `>= 200 px` high),
      never shrinking small places below 200% zoom."""
    import math

    ux0 = min(int(o["box"][0]) for o in group)
    uy0 = min(int(o["box"][1]) for o in group)
    ux1 = max(int(o["box"][2]) for o in group)
    uy1 = max(int(o["box"][3]) for o in group)
    uw, uh = max(1, ux1 - ux0), max(1, uy1 - uy0)
    pad = max(16, min(32, int(round(0.25 * max(uw, uh)))))
    bx0, by0 = max(0, ux0 - pad), max(0, uy0 - pad)
    bx1, by1 = min(img_w, ux1 + pad), min(img_h, uy1 + pad)
    cw, ch = max(1, bx1 - bx0), max(1, by1 - by0)

    def _expand_axis(lo, hi, target, limit):
        if hi - lo >= target or limit <= hi - lo:
            return lo, hi
        target = min(target, limit)
        need = target - (hi - lo)
        add_l = need // 2
        add_r = need - add_l
        nlo = max(0, lo - add_l)
        nhi = min(limit, hi + add_r)
        if nhi - nlo < target:
            nlo = max(0, nhi - target)
            nhi = min(limit, nlo + target)
        return nlo, nhi

    if len(group) == 1:
        max_z = min(_OPENING_MAX_PANEL_W // cw, _OPENING_MAX_PANEL_H // ch)
        if max_z >= 2:
            need_z = max(2, math.ceil(_OPENING_MIN_H / ch))
            zoom = min(max_z, _OPENING_MAX_ZOOM, need_z)
            if ch * zoom < _OPENING_MIN_H:
                by0, by1 = _expand_axis(by0, by1, math.ceil(_OPENING_MIN_H / zoom), img_h)
                ch = max(1, by1 - by0)
                if ch * zoom < _OPENING_MIN_H:
                    zoom = max(zoom, math.ceil(_OPENING_MIN_H / ch))
            return (bx0, by0, bx1, by1), cw * zoom, ch * zoom, float(zoom)
        scale = min(2.0, _OPENING_MAX_PANEL_W / cw, _OPENING_MAX_PANEL_H / ch)
        if ch * scale < _OPENING_MIN_H:
            by0, by1 = _expand_axis(by0, by1, math.ceil(_OPENING_MIN_H / max(scale, 1e-6)), img_h)
            ch = max(1, by1 - by0)
            scale = max(scale, _OPENING_MIN_H / ch)
        pw = max(1, int(round(cw * scale)))
        ph = max(_OPENING_MIN_H, int(round(ch * scale)))
        return (bx0, by0, bx1, by1), pw, ph, float(scale)

    min_oh = min(max(1, int(o["box"][3]) - int(o["box"][1])) for o in group)
    max_z = min(_OPENING_MAX_PANEL_W // cw, _OPENING_MAX_PANEL_H // ch)
    if max_z >= 2:
        need_z = max(2, math.ceil(_OPENING_MIN_H / ch), math.ceil(_OPENING_MIN_SHARED_W / cw))
        zoom = min(max_z, _OPENING_MAX_ZOOM, need_z)
        if ch * zoom < _OPENING_MIN_H:
            by0, by1 = _expand_axis(by0, by1, math.ceil(_OPENING_MIN_H / zoom), img_h)
            ch = max(1, by1 - by0)
        if cw * zoom < _OPENING_MIN_SHARED_W and min_oh * zoom < _OPENING_MIN_H:
            bx0, bx1 = _expand_axis(bx0, bx1, math.ceil(_OPENING_MIN_SHARED_W / zoom), img_w)
            cw = max(1, bx1 - bx0)
        pw, ph = cw * zoom, ch * zoom
        if ph >= _OPENING_MIN_H and pw <= _OPENING_MAX_PANEL_W and ph <= _OPENING_MAX_PANEL_H:
            if pw >= _OPENING_MIN_SHARED_W or min_oh * zoom >= _OPENING_MIN_H:
                return (bx0, by0, bx1, by1), pw, ph, float(zoom)
        return None
    scale = min(2.0, _OPENING_MAX_PANEL_W / cw, _OPENING_MAX_PANEL_H / ch)
    if min_oh * scale >= _OPENING_MIN_H:
        pw = max(1, int(round(cw * scale)))
        ph = max(_OPENING_MIN_H, int(round(ch * scale)))
        return (bx0, by0, bx1, by1), pw, ph, float(scale)
    return None


def _group_openings_crops(offers, img_w, img_h):
    """Group nearby places on the same part into shared crops while preserving every individual P number."""
    near_gap = max(48, int(round(0.06 * max(img_w, img_h))))

    def _box_gap(a, b):
        dx = max(0, max(a[0] - b[2], b[0] - a[2]))
        dy = max(0, max(a[1] - b[3], b[1] - a[3]))
        return max(dx, dy)

    def _union(items):
        return (
            min(o["box"][0] for o in items),
            min(o["box"][1] for o in items),
            max(o["box"][2] for o in items),
            max(o["box"][3] for o in items),
        )

    def _pid_num(o):
        s = str(o.get("id") or "")
        return int(s[1:]) if s.startswith("P") and s[1:].isdigit() else 0

    groups = []
    for offer in offers:
        best_i, best_d, best_lay = None, near_gap + 1, None
        for gi, g in enumerate(groups):
            d = _box_gap(_union(g), offer["box"])
            if d <= near_gap and d < best_d:
                lay = _opening_crop_layout([*g, offer], img_w, img_h)
                if lay is not None:
                    best_i, best_d, best_lay = gi, d, lay
        if best_i is not None:
            groups[best_i].append(offer)
        else:
            groups.append([offer])

    merged = True
    while merged and len(groups) > 1:
        merged = False
        for i in range(len(groups)):
            ui = _union(groups[i])
            for j in range(i + 1, len(groups)):
                if _box_gap(ui, _union(groups[j])) <= near_gap:
                    if _opening_crop_layout(groups[i] + groups[j], img_w, img_h) is not None:
                        groups[i].extend(groups[j])
                        groups.pop(j)
                        merged = True
                        break
            if merged:
                break

    groups.sort(key=lambda g: min(_pid_num(o) for o in g))
    out = []
    for g in groups:
        g.sort(key=_pid_num)
        lay = _opening_crop_layout(g, img_w, img_h)
        out.append((g, lay))
    return out


def _behind_rgb_for_sheet(source, layers, name):
    """Picture behind `name`: kept emptied plate if available, else composite of visible layers below `name`."""
    import numpy as np
    import layer_work

    h, w = source.shape[:2]
    kept = layer_work._kept_plate(layers, name)
    if kept is not None and kept.shape[:2] == (h, w):
        return kept[..., :3]
    ordered = layers.ordered()
    names = [la.name for la in ordered]
    if name in names:
        idx = names.index(name)
        if idx > 0:
            below = layer_work.flat(layers, lambda q: names.index(q.name) < idx)
            if (below[..., 3] < 255).any():
                a = below[..., 3:4].astype(np.float32) / 255.0
                return np.rint(below[..., :3] * a + 32.0 * (1.0 - a)).astype(np.uint8)
            return below[..., :3]
    return np.full((h, w, 3), 32, dtype=np.uint8)


def render_openings_sheet(source_rgb, behind_rgb, offers, out_path, *, sheet_id=None, has_cutout=None):
    """Render all numbered opening places at >= 200 px high (source beside picture behind),
    grouping nearby places into shared crops (>= 600 px wide or >= 200 px per place) with every P number
    drawn at its own place. Places where a cutout holds the thing solid (`cutout_solid=True`) are drawn
    after a divider line of their own. Paginates when needed so no place is ever left out. Returns written Paths."""
    import numpy as np
    from PIL import Image, ImageDraw
    from scipy import ndimage as ndi
    from cutout import _OFFER_COLOURS
    import layer_rounds

    src = Image.fromarray(np.asarray(source_rgb, dtype=np.uint8)[..., :3])
    beh = Image.fromarray(np.asarray(behind_rgb, dtype=np.uint8)[..., :3])
    img_w, img_h = src.size

    overview = src.copy()
    overview.thumbnail((520, 380))
    ov_draw = ImageDraw.Draw(overview)
    sx, sy = overview.width / img_w, overview.height / img_h
    colour_of = {}
    for idx, offer in enumerate(offers):
        pid = str(offer.get("id") or f"P{idx + 1}")
        pnum = int(pid[1:]) if pid.startswith("P") and pid[1:].isdigit() else (idx + 1)
        col = _OFFER_COLOURS[(pnum - 1) % len(_OFFER_COLOURS)]
        colour_of[pid] = col
        ox0, oy0, ox1, oy1 = offer["box"]
        rx0, ry0 = int(ox0 * sx), int(oy0 * sy)
        rx1, ry1 = max(rx0 + 1, int(ox1 * sx)), max(ry0 + 1, int(oy1 * sy))
        ov_draw.rectangle((rx0, ry0, rx1, ry1), outline=col)
        ov_draw.text((rx0, max(0, ry0 - 12)), pid, fill=col, stroke_width=1, stroke_fill="#111111")

    def _build_cards(sub_offers):
        if not sub_offers:
            return []
        grouped = _group_openings_crops(sub_offers, img_w, img_h)
        out_cards = []
        for group, ((bx0, by0, bx1, by1), pw, ph, scale) in grouped:
            resample = Image.Resampling.NEAREST if scale >= 1.0 else Image.Resampling.LANCZOS
            left_im = src.crop((bx0, by0, bx1, by1)).resize((pw, ph), resample)
            right_im = beh.crop((bx0, by0, bx1, by1)).resize((pw, ph), resample)
            ldraw = ImageDraw.Draw(left_im)
            cw, ch = max(1, bx1 - bx0), max(1, by1 - by0)
            fx, fy = pw / cw, ph / ch

            placed_labels = []
            for offer in group:
                pid = str(offer["id"])
                col = colour_of[pid]
                ox0, oy0, ox1, oy1 = offer["box"]
                lm = np.asarray(offer["local_mask"], dtype=bool)
                crop_m = np.zeros((ch, cw), dtype=bool)
                ix0, iy0 = max(ox0, bx0), max(oy0, by0)
                ix1, iy1 = min(ox1, bx1), min(oy1, by1)
                if ix1 > ix0 and iy1 > iy0:
                    crop_m[iy0 - by0:iy1 - by0, ix0 - bx0:ix1 - bx0] = lm[iy0 - oy0:iy1 - oy0, ix0 - ox0:ix1 - ox0]
                m_im = Image.fromarray(crop_m.astype(np.uint8) * 255).resize((pw, ph), Image.Resampling.NEAREST)
                m_arr = np.asarray(m_im) > 127
                rim = (ndi.binary_dilation(m_arr, iterations=2 if scale >= 2 else 1) & ~m_arr)
                left_im.paste(col, (0, 0, pw, ph), Image.fromarray(rim.astype(np.uint8) * 255))

                px0, py0 = int(round((ox0 - bx0) * fx)), int(round((oy0 - by0) * fy))
                px1, py1 = int(round((ox1 - bx0) * fx)), int(round((oy1 - by0) * fy))
                tw = 6 * len(pid) + 6
                th = 13
                cx = (px0 + px1) // 2
                candidates = [
                    (max(1, min(pw - tw - 1, cx - tw // 2)), max(1, py0 - th - 2)),
                    (max(1, min(pw - tw - 1, cx - tw // 2)), min(ph - th - 1, py1 + 2)),
                    (min(pw - tw - 1, px1 + 3), max(1, min(ph - th - 1, (py0 + py1 - th) // 2))),
                    (max(1, px0 - tw - 3), max(1, min(ph - th - 1, (py0 + py1 - th) // 2))),
                ]
                chosen = candidates[0]
                for shift in (0, -14, 14, -28, 28):
                    hit = None
                    for lx, ly in candidates:
                        nly = max(1, min(ph - th - 1, ly + shift))
                        rect = (lx, nly, lx + tw, nly + th)
                        if not any(not (rect[2] < r[0] or rect[0] > r[2] or rect[3] < r[1] or rect[1] > r[3]) for r in placed_labels):
                            hit = rect
                            break
                    if hit is not None:
                        chosen = (hit[0], hit[1])
                        break
                lrect = (chosen[0], chosen[1], chosen[0] + tw, chosen[1] + th)
                placed_labels.append(lrect)
                if abs((lrect[1] + lrect[3]) // 2 - (py0 + py1) // 2) > max(th, (py1 - py0) // 2 + 6):
                    ldraw.line(((lrect[0] + lrect[2]) // 2, (lrect[1] + lrect[3]) // 2, cx, (py0 + py1) // 2), fill=col, width=1)
                ldraw.rectangle(lrect, fill="#111111", outline=col)
                ldraw.text((lrect[0] + 3, lrect[1] + 1), pid, fill="#ffffff")

            if len(group) == 1:
                o = group[0]
                head = f"{o['id']} ({o['pixels']} px)"
            else:
                ids_str = ", ".join(o["id"] for o in group[:8]) + (f" ... (+{len(group) - 8})" if len(group) > 8 else "")
                head = f"{ids_str} ({len(group)} places, {group[0]['pixels']}..{group[-1]['pixels']} px)"
            zoom_pct = int(round(scale * 100))
            title = f"{head} | source (left) / picture behind (right) at {zoom_pct}%"
            hdr_h = 24
            gap = 6
            card_w = max(2 * pw + gap, min(len(title) * 6 + 16, 2 * pw + gap + 120))
            card = Image.new("RGB", (card_w, ph + hdr_h), "#262626")
            card.paste(left_im, (0, hdr_h))
            card.paste(right_im, (pw + gap, hdr_h))
            cdraw = ImageDraw.Draw(card)
            cdraw.rectangle((0, 0, card_w, hdr_h - 1), fill="#1b1b1b")
            cdraw.text((6, 5), title, fill="#f5f5f5")
            out_cards.append(card)
        return out_cards

    def _pack_rows(cards):
        out_rows = []
        cur_row, cur_w = [], 0
        for card in cards:
            if cur_row and cur_w + 8 + card.width > 1860:
                out_rows.append(cur_row)
                cur_row, cur_w = [card], card.width
            else:
                cur_row.append(card)
                cur_w = card.width if len(cur_row) == 1 else (cur_w + 8 + card.width)
        if cur_row:
            out_rows.append(cur_row)
        return out_rows

    open_offers = [o for o in offers if not o.get("cutout_solid")]
    solid_offers = [o for o in offers if o.get("cutout_solid")]
    open_rows = _pack_rows(_build_cards(open_offers))
    solid_rows = _pack_rows(_build_cards(solid_offers))

    first_solid = str(solid_offers[0]["id"]) if solid_offers else None
    divider_text = layer_rounds.CUTOUT_SOLID_LINE.format(first=first_solid) if first_solid else None
    all_rows = list(open_rows)
    if solid_rows:
        div_w = max(
            [760, overview.width]
            + [sum(c.width for c in r) + 8 * (len(r) - 1) for r in (*open_rows, *solid_rows)]
        )
        div_card = Image.new("RGB", (div_w, 34), "#2b2418")
        ddraw = ImageDraw.Draw(div_card)
        ddraw.line((0, 2, div_w, 2), fill="#f2b84b", width=2)
        ddraw.text((8, 12), divider_text, fill="#ffe39a")
        all_rows.append([div_card])
        all_rows.extend(solid_rows)

    pages = []
    cur_rows = []
    banner_h = 44
    cur_h = overview.height + banner_h + 12
    idx_r = 0
    while idx_r < len(all_rows):
        row = all_rows[idx_r]
        rh = max(c.height for c in row) + 8
        # Keep the divider attached to the first row of the cutout-solid group.
        pair_h = rh + (max(c.height for c in all_rows[idx_r + 1]) + 8 if (solid_rows and len(row) == 1 and row[0].height == 34 and idx_r + 1 < len(all_rows)) else 0)
        if cur_rows and cur_h + pair_h > _OPENING_PAGE_MAX_H:
            pages.append(cur_rows)
            cur_rows = [row]
            cur_h = banner_h + 12 + rh
        else:
            cur_rows.append(row)
            cur_h += rh
        idx_r += 1
    if cur_rows:
        pages.append(cur_rows)

    if first_solid and open_offers:
        rate_line = f"Before {first_solid}: about one in seven is the thing itself (mostly pale or evenly coloured stretches), so look before answering."
    elif first_solid:
        rate_line = divider_text
    elif has_cutout is False:
        rate_line = "About half of these places are the thing itself (no cutout ran here), mostly pale or evenly coloured stretches, so look before answering ALL."
    else:
        rate_line = "About one in seven of these places is the thing itself (mostly pale or evenly coloured stretches), so look before answering ALL."

    said = [f"{layer_rounds._id_range(some)}: {text}" for kind, text in (
        ("border cells", "border cells in one colour. Drawn on purpose (outline, highlight, glow): keep. Only a soft step: drop."),
        ("pale part", "between lines of the thing, unlike the ground. Metal, teeth, a stripe: keep. An opening: drop."))
        if (some := [{"id": str(o["id"])} for o in offers if o.get("kind") == kind])]
    if some := [{"id": str(o["id"])} for o in offers if o.get("painted")]:
        said.append(f"{layer_rounds._id_range(some)}: painted by a model, under a cover that is off here.")
    if said:
        rate_line = " ".join([*(() if all(o.get("kind") in ("border cells", "pale part") for o in offers) else (rate_line,)), *said])
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    written = []
    total_pages = len(pages)
    page_paths = [path if pi == 0 else path.with_name(f"{path.stem}_p{pi + 1}{path.suffix}") for pi in range(total_pages)]
    for pi, (prows, ppath) in enumerate(zip(pages, page_paths)):
        has_ov = pi == 0
        lines = [
            f"Sheet {sheet_id or '-'} | Page {pi + 1} of {total_pages} | {len(offers)} places | source (left) beside picture behind (right)",
            rate_line,
        ]
        if has_ov and total_pages > 1:
            more = ", ".join(p.name for p in page_paths[1:])
            lines.append(f"More pages: {more}")
        bh = 18 * len(lines) + 8
        row_ws = [sum(c.width for c in r) + 8 * (len(r) - 1) for r in prows]
        w_out = max([overview.width if has_ov else 0, 720, *row_ws])
        h_out = (overview.height + 6 if has_ov else 0) + bh + 8 + sum(max(c.height for c in r) + 8 for r in prows)
        sheet = Image.new("RGB", (w_out, h_out), "#1b1b1b")
        y = 0
        if has_ov:
            sheet.paste(overview, (0, 0))
            y = overview.height + 6
        sdraw = ImageDraw.Draw(sheet)
        for li, line in enumerate(lines):
            sdraw.text((6, y + 4 + 18 * li), line, fill="#f2d675" if li < 2 else "#9ad0ff")
        y += bh + 8
        for r in prows:
            x = 0
            for c in r:
                sheet.paste(c, (x, y))
                x += c.width + 8
            y += max(c.height for c in r) + 8
        sheet.save(ppath)
        written.append(ppath)
    return written


def open_places(source, layers, dest):
    """(layers, {layer: {place: pixels}}): each numbered place that mostly shows the ground beside it, shaded or not, is opened there.
    What a cutout holds solid, and a place no cutout looked at, waits for the caller. A place keeps what in it is no ground, such as a twig."""
    import copy
    import numpy as np
    from scipy import ndimage
    import layer_matte
    import layer_work

    opened = {}
    for name in [p["name"] for p in (layers.tree or {}).get("parts", ()) if p.get("name") in layers.names()]:
        if not (waiting := [o for o in (layer_work.row(layers.tree, name) or {}).get("open") or () if o.get("check") == "may_open" and o.get("has_cutout")]):
            continue
        behind, own, fits = _behind_rgb_for_sheet(source, layers, name), layers.get(name).rgba, {}
        a_f = own[..., 3:4].astype(np.float32) / 255.0
        shown = np.clip(np.rint(own[..., :3] * a_f + behind * (1 - a_f)), 0, 255).astype(np.uint8)
        for p in waiting[0]["places"]:
            if p.get("cutout_solid") or p.get("cells") or p.get("ask_only") or not p.get("mask"):
                continue
            (x0, y0, x1, y1), here = layer_matte.gap_local_mask(p, source.shape[:2])
            at = np.s_[y0:y1, x0:x1]
            solid = here & (own[at][..., 3] >= 128)
            if not solid.any():
                continue
            ground = np.zeros(here.shape, bool)
            ground[here] = layer_matte.is_ground(shown[at][here], behind[at][here])
            if 2 * (ground & solid).sum() <= solid.sum():
                continue
            full, place = np.zeros((2, *source.shape[:2]), bool)
            full[at], place[at] = ground, here
            rim = ndimage.binary_dilation(place, iterations=5) & ~ndimage.binary_dilation(place) & (own[..., 3] > 250)
            if 2 * layer_matte.is_ground(shown[rim], behind[rim]).sum() <= rim.sum():     # an opening has an edge; a light stretch of a curtain has none
                fits[p["id"]] = full
        if not fits:
            continue
        before = layers
        layers = layers.copy()
        layers.tree = copy.deepcopy(layers.tree)
        for p in next(o for o in layer_work.row(layers.tree, name)["open"] if o.get("check") == "may_open")["places"]:
            if p["id"] in fits:
                p.update(layer_matte.whole_place(fits[p["id"]]))
        try:
            layers, told = layer_work.run(layers, source, "gaps", name, places={k: "drop" for k in fits}, dest=dest)
        except layer_work.Refused:
            layers = before
            continue
        opened[name] = {k: int(m.sum()) for k, m in fits.items()}
    return layers, opened


def openings_sheets(source, layers, dest, *, only=None):
    """{layer: file} of the sheets that show every numbered place (`layer_rounds.may_open`) at >= 200 px high, source beside picture behind."""
    import numpy as np
    import layer_matte

    out = {}
    for part in (layers.tree or {}).get("parts", ()):
        name = part.get("name")
        if name not in layers.names() or (only is not None and name not in only):
            continue
        offers = []
        has_cutout = None
        for o in part.get("open") or ():
            if o.get("check") != "may_open":
                continue
            if "has_cutout" in o:
                has_cutout = bool(o["has_cutout"])
            for p in o.get("places") or ():
                if p.get("id") and p.get("mask"):
                    box, local = layer_matte.gap_local_mask(p, source.shape[:2])
                    offers.append({
                        "id": p["id"], "box": list(box), "pixels": p["pixels"],
                        "kind": {"rim": "border cells", "light": "pale part"}.get(p.get("cells"), "may be an opening"), "local_mask": local,
                        "cutout_solid": bool(p.get("cutout_solid")), "painted": bool(p.get("painted")),
                    })
        if offers:
            offers.sort(key=lambda r: int(r["id"][1:]) if str(r["id"]).startswith("P") and str(r["id"])[1:].isdigit() else 0)
            rel = f"openings/{name}.png"
            sid = places_sheet_id(layers.tree, name)
            behind = _behind_rgb_for_sheet(source, layers, name)
            shows = source
            if pale := [r["box"] for r in offers if r["kind"] == "pale part" or r["painted"]]:      # it may lie under what stands in front: the thing without that
                import layer_work

                order = [la.name for la in layers.ordered()]
                alone = layer_work.flat(layers, lambda q: order.index(q.name) <= order.index(name))
                shows = np.asarray(source)[..., :3].copy()
                for x0, y0, x1, y1 in pale:
                    at = np.s_[max(0, y0 - 40):y1 + 40, max(0, x0 - 40):x1 + 40]
                    shows[at] = np.where(alone[at][..., 3:] == 255, alone[at][..., :3], shows[at])
            written = render_openings_sheet(shows, behind, offers, Path(dest) / rel, sheet_id=sid, has_cutout=has_cutout)
            page_rels = [p.relative_to(Path(dest)).as_posix() for p in written]
            part["openings_sheet"] = {"file": rel, "sheet_id": sid, **({"pages": page_rels} if len(page_rels) > 1 else {})}
            out[name] = rel
        elif "openings_sheet" in part:
            part.pop("openings_sheet", None)
    return out


def cutter(render, workdir, facts, *, saves=None):
    """`cut(crops)` for `layer_rounds.run`: the coverage a cutout model gives each crop, or None without a card."""
    if render is None:
        return None

    def cut(crops):
        import numpy as np
        from PIL import Image
        import layer_discover
        folder = workdir / f"cut-{len(facts) + 1}"
        folder.mkdir(parents=True, exist_ok=True)
        files = [folder / f"{i}.png" for i in range(len(crops))]
        import layer_saves

        for file, crop in zip(files, crops):
            layer_saves.save_image(np.ascontiguousarray(crop), file)
        try:
            def extract():
                return layer_discover._salient(files, folder / "masks")

            if saves is None:
                out = extract()
            else:
                import layer_saves

                out = saves.measure("cut", [layer_discover.SALIENT_ENGINE, *map(layer_saves.content, files)],
                                    extract, folder=folder / "masks")
            facts.append({"crops": len(crops), "engine": layer_discover.SALIENT_ENGINE})
        except Exception as exc:  # noqa: BLE001 - the gaps stay closed and are named
            facts.append({"crops": len(crops), "error": f"{type(exc).__name__}: {str(exc)[:200]}"})
            return None
        return out
    return cut


def own_model(step, picture, resolve, runner, *, layers=None):
    """(recipe, facts): the picture's own checkpoint, LoRAs, sampler, cfg and prompt for a light pass over what an edit emptied
    (`layer_fill_shared.fill_behind`), one more drawing to choose from. (None, facts) where the picture names no model, the shipped edit model drew it, or its model is not here; with
    `fill: source` a model that is not here stops the step."""
    import layer_fill_shared
    import source_recipe

    chosen = named_engine(step, "fill")
    if chosen not in (None, "source") or runner is None:
        return None, None
    try:
        recipe, facts = own_recipe({**step, "fill": "source", "recipe": None}, "fill", picture, resolve, online=chosen == "source", layers=layers)
    except FileNotFoundError as exc:
        if chosen == "source":
            import ways
            return ways.stop(step, str(exc)), None
        return None, {"found": True, "used": False, "why": str(exc)}
    if not facts or not facts.get("found") or not recipe or recipe.get("engine") != "source" or recipe["family"] in source_recipe.EDITS:
        return None, facts and {**facts, "used": False}
    if recipe.get("stand_in") and chosen is None:
        return None, {**facts, "used": False, "why": "the exact model is not here, only a relative of it; fill source uses that one"}
    if recipe["family"] == "anime" and chosen is None:  # its terms allow no commercial use, so only the caller may choose it
        return None, {**facts, "used": False, "why": "its own model allows non-commercial use only; fill source uses it"}
    if not layer_fill_shared._is_own_diffusion_recipe(recipe):
        return None, {**facts, "used": False, "why": f"the shared fill has no light pass for a {recipe['family']} model"}
    return recipe, {**facts, "used": True}


ROUND_SETTINGS = ("rounds", "seed", "fill", "edit_model", "look", "picks", "again", "pixel_art", "depth", "formats", "verify", "settings", "openings", "shadow_layers", "only", "review_rounds", "whole_held", "parts")


def change_mask_paths(changes):
    """The explicit mask files that use the normal input resolver."""
    for change in changes if isinstance(changes, list) else ():
        if not isinstance(change, dict):
            continue
        into = change.get("into")
        specs = [change, *(p for p in into if isinstance(p, dict))] if isinstance(into, list) else [change]
        for spec in specs:
            if isinstance(spec.get("mask"), str):
                yield spec, "mask"
        if isinstance(masks := change.get("masks"), list):
            for i, mask in enumerate(masks):
                if isinstance(mask, str):
                    yield masks, i


def apply_round_changes(tree, rows, changes, resolve, *, find=False):
    """`find`: a piece without a mask is no fault, as it will be looked for (`layer_added`)."""
    import copy
    import layer_tree
    import numpy as np

    layer_tree.check_changes(changes, allow_paths=True)
    from PIL import Image

    changes = copy.deepcopy(changes)
    for spec, key in change_mask_paths(changes):
        name = spec[key]
        path = resolve(name)
        if path is None:
            raise ValueError(f"Cannot read changes mask {name!r} yet")
        try:
            with Image.open(path) as mask:
                spec[key] = np.asarray(mask.convert("L"), dtype=np.float32) / 255
        except (OSError, TypeError) as exc:
            raise ValueError(f"Cannot read changes mask {name!r}") from exc
        if not (spec[key] > .5).any():
            raise ValueError(f"Changes mask {name!r} has no white foreground pixels")
    changed, rows, notes = layer_tree.apply(tree, rows, changes)
    if find:
        return changed, rows, notes
    old = {part["name"] for part in tree["parts"]}
    rasters = {row["name"] for row in rows if row.get("mask") is not None and bool(np.any(row["mask"] > .5))}
    split_pieces = {
        piece if isinstance(piece, str) else piece.get("name")
        for c in changes if isinstance(c, dict) and c.get("split")
        for piece in (c.get("into") or ()) if isinstance(piece, (str, dict))
    }
    for part in changed["parts"]:
        if part["name"] not in old and (part.get("find") or part["name"] in split_pieces) and part["name"] not in rasters:
            raise ValueError(f"changes has no mask for {part['name']!r}. Give a grayscale mask file the size of the picture.")
    return changed, rows, notes


def require_pick_sheets(step):
    import layer_answers

    if step.get("resume"):
        for pick in step.get("picks") or ():
            if layer_answers.drawing(pick) and pick.get("sheet") is None:
                example = {k: pick[k] for k in ("round", "thing", "take")}
                example["sheet"] = "1f3a90c2"
                raise ValueError(f"A resumed drawing pick needs the sign printed on its sheet, for example {json.dumps(example)}.")


def inherit_round_settings(step, saved):
    """A checkpoint owns the proposal and retains options and answers the caller leaves out."""
    import layer_answers

    out = {**{k: saved[k] for k in ROUND_SETTINGS if saved.get(k) is not None and k != "rounds"}, **step}
    for key, value in layer_answers.merged(step, saved).items():
        out.pop(key, None)
        if value:
            out[key] = value
    return out


def marked(mark):
    """What speaks against a drawing, in words."""
    return f"made up {mark['word']}" if "word" in mark else f"lost {mark['lost']} px"


def drafts_sheet(before, things, folder, dest, number, marks=None):
    """One sheet for each thing that waits for a choice: the place before and in each drawing, at up to 200 %, with its name. A box shows what
    speaks against it: a thing that the source shows nowhere, or one that is gone; `marks`: as `layer_stops.shade_marks`, places of shade of which the picture of before asks, by number, whose they are. Returns {thing: file}."""
    from PIL import Image, ImageDraw
    import layer_stops

    h, w = before.shape[:2]
    out = {}
    for t in things:
        asked = {m: r for m, r in (marks or {}).items() if r["thing"] == t["id"]}       # a mark or a question beside the place is shown too
        at = [t["at"], *(r["at"] for r in asked.values()), *(m["at"] for d in t["drawings"] for m in d.get("marks") or ())]
        x0, y0, x1, y1 = *(min(b[k] for b in at) for k in (0, 1)), *(max(b[k] for b in at) for k in (2, 3))
        pad = round(.15 * max(x1 - x0, y1 - y0)) + 16
        box = (max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad))
        size = box[2] - box[0], box[3] - box[1]
        zoom = min(2.0, max(1.0, 1100 / size[0]))
        cells = [("before" + (f" (sheet {t['sheet']})" if t.get("sheet") else "") + (", blue: whose shade?" if asked else ""), Image.fromarray(before), ())]
        for d in t["drawings"]:
            with Image.open(dest / d["file"]) as im:
                cells.append((d["drawing"], im.convert("RGB"), d.get("marks") or ()))
        cols = min(3, len(cells))
        cw, ch = round(size[0] * zoom), round(size[1] * zoom) + 26
        sheet = Image.new("RGB", (cols * (cw + 8), -(-len(cells) // cols) * (ch + 8)), "white")
        pen = ImageDraw.Draw(sheet)
        for k, (name, im, strange) in enumerate(cells):
            x, y = k % cols * (cw + 8), k // cols * (ch + 8)
            sheet.paste(im.crop(box).resize((cw, ch - 26), Image.Resampling.LANCZOS), (x, y + 26))
            pen.text((x + 4, y + 4), ": ".join((name, *([", ".join(map(marked, strange))] if strange else []))), fill="black", font_size=18)
            if asked and not k:
                layer_stops.mark_shade(sheet, asked, (h, w), box, zoom, (x, y + 26), (cw, ch - 26))
            for m in strange:
                a, b, c, d = (round((v - o) * zoom) for v, o in zip(m["at"], (*box[:2], *box[:2])))
                pen.rectangle((x + max(0, a), y + 26 + max(0, b), x + min(cw - 1, c), y + min(ch - 1, 26 + d)), outline="magenta", width=2)
        import layer_saves

        file = folder / f"{number:02d}_{t['id']}.png"
        layer_saves.save_image(sheet, file)
        out[t["id"]] = file.relative_to(dest).as_posix()
    return out


def lifted_sheet(layers, folder, dest, number):
    """What the round before lifted, each thing alone at 200 % on a colour that the picture does not hold. Returns the file, or None."""
    import numpy as np
    from PIL import Image, ImageDraw
    import layer_own

    cells = []
    for name, rgba in layers:
        x0, y0, x1, y1 = layer_own.box(rgba[..., 3] > 0)
        if x1 > x0:
            cells.append((name, rgba[y0:y1, x0:x1]))
    if not cells:
        return None
    inks = np.concatenate([c[c[..., 3] > 200][::7, :3] for _, c in cells]).astype(np.int32)
    ground = max(((255, 0, 255), (0, 255, 0), (0, 255, 255)), key=lambda g: np.percentile(np.abs(inks - g).sum(axis=1), 1) if len(inks) else 0)
    placed, x, y, row, wide = [], 0, 0, 0, 2400
    for name, c in cells:
        im = Image.fromarray(c).resize((c.shape[1] * 2, c.shape[0] * 2), Image.Resampling.LANCZOS)
        if x and x + im.width > wide:
            x, y, row = 0, y + row + 8, 0
        placed.append((name, im, x, y))
        x, row = x + im.width + 8, max(row, im.height + 24)
    sheet = Image.new("RGB", (max(p[2] + p[1].width for p in placed), y + row), "white")
    pen = ImageDraw.Draw(sheet)
    for name, im, x, y in placed:
        sheet.paste(ground, (x, y + 24, x + im.width, y + 24 + im.height))
        sheet.paste(im, (x, y + 24), im)
        pen.text((x + 4, y + 3), name, fill="black", font_size=18)
    import layer_saves

    file = folder / f"{number:02d}_lifted.png"
    layer_saves.save_image(sheet, file)
    return file.relative_to(dest).as_posix()


def moved_sheets(layers, tree, lifted, folder, dest, number):
    """What the round before lifted, moved aside by a tenth of the width over what stays, at 200 % where it stood: specks on the ground and
    scraps on the thing show there. Each thing goes with all that is its, and each part of it once more alone. Returns {layer: file}."""
    import numpy as np
    from PIL import Image
    import layer_move

    stack, out = layer_move.Stack(layers, tree=tree), {}
    row = stack.rows
    patch = {n for n in stack.names if row[n].get("seen_of")}
    whose = {n: (row[row[n]["seen_of"]] if n in patch else row[n]) for n in stack.names}
    whose = {n: r.get("of") or r["name"] if r.get("role") in ("shadow", "reflection") else r["name"] for n, r in whose.items()}
    mine = {thing: [n for n in stack.names if thing in stack.chain(whose[n])] for thing in lifted}
    left = {t for f in tree.get("rounds") or () if f["round"] <= number for t in f.get("lifted") or ()} | set(lifted)
    still = [n for n in stack.names if not left & set(stack.chain(whose[n]))]      # all that has not left the picture yet, also what stands before a lifted thing
    for thing, all_ in mine.items():
        solid = [n for n in all_ if n not in patch and whose[n] == n]
        for name in ([thing] if solid else []) + [n for n in solid if n != thing and len(solid) > 1 and n not in out]:
            goes = all_ if name == thing else [n for n in all_ if whose[n] == name]
            body = [n for n in goes if n in solid]
            middle = min(stack.box[n][0] for n in body) + max(stack.box[n][2] for n in body)
            aside = {stack.top(n): (round(stack.w / 10) * (1 if middle < stack.w else -1), 0) for n in body}
            crop = layer_move.around(stack, body, [("", {}, {}), ("", {}, aside)], margin=0, least=0)
            seen = stack.stack({}, crop, shift=aside, names=goes, base=stack.stack({}, crop, names=still))
            paint = Image.fromarray(np.rint((seen[..., :3] + 1 - seen[..., 3:]).clip(0, 1) * 255).astype(np.uint8))
            import layer_saves

            file = folder / f"{number:02d}_{name}_moved.png"
            layer_saves.save_image(paint.resize((2 * paint.width, 2 * paint.height), Image.Resampling.LANCZOS), file)
            out[name] = file.relative_to(dest).as_posix()
    return out


def people_apart(step, layers, tree, report, notes, steps, dest, resolve, runner=None):
    """The persons that have left come apart where the picture shows it (`layer_people`), with a sheet for each and what to answer."""
    import layer_people

    older = Path(resolve(step["resume"])).parent.parent / "people" if step.get("resume") else None
    try:
        got = layer_people.take_apart(layers, tree, layer_people.finder(steps / "people", older), dest / "people", step.get("parts"),
                                      layer_people.drafter(steps / "people", runner, older, step.get("seed", 17)))
    except ValueError:                                  # an answer that does not fit the sheet
        raise
    except Exception as exc:  # noqa: BLE001 - the finished rounds stay good without it
        notes.append(f"The people were not taken apart ({type(exc).__name__}: {str(exc)[:200]}), so each is one layer.")
        return
    for name, of in got.items():
        for key in ("sheet", "drawings", "turned"):
            if of.get(key):
                of[key] = of[key].relative_to(dest).as_posix()
        if of.get("why"):
            notes.append(f"{name}: {of['why']}.")
        elif not of.get("sheet"):
            notes.append(f"{name} turns. Look at {of['turned']}, the worst place first.")
        else:
            notes.append(f"{name} stands in {1 + len(of['made'])} parts. Look at {of['sheet']}" + (f", at {of['drawings']}, where another drawing is taken with {{\"take\": 2, \"sheet\": the sign above it}}," if of.get("drawings") else "") + (f" and at {of['turned']}, the worst place first" if of.get("turned") else "")
                         + f". To change it resume the last round with `parts`, such as {{\"{name}\": \"whole\"}} or {{\"{name}\": {{\"{of['parts'][0]['part']}\": \"stay\"}}}}.")
    notes += layer_people.may_part(layers, tree, got)
    if got:
        report["people"] = got


def things_move(layers, tree, report, notes, dest, mended=None):
    """The parts of things that have left move as the caller said in `elements` (`layer_things`), with a sheet for each at both ends."""
    import layer_things

    if mended:
        layer_things.hang_anew(mended, tree)
    got = layer_things.move(layers, tree, dest / "moving")
    for name, of in got.items():
        if of.get("turned"):
            of["turned"] = of["turned"].relative_to(dest).as_posix()
            notes.append(f"{name} moves. Look at {of['turned']}, both ends, the worst place first." + (f" {of['why']}." if of.get("why") else ""))
        elif of.get("why"):
            notes.append(f"{name}: {of['why']}.")
    if got:
        report["moving"] = got


def not_looked_at(tree):
    """{round: things whose drawing was taken without the caller's choice}."""
    out = {}
    for f in tree.get("rounds") or ():
        ids = f.get("unseen")
        if ids is None:                                 # a round saved before this was kept
            ids = [t.get("group") or t["thing"] for t in f.get("tries") or () if t.get("taken")] if any(o.get("check") == "unseen" for o in f.get("open") or ()) else []
        if ids:
            out[f["round"]] = ids
    return out


def offers_to_files(tree, folder, dest):
    """The splits and joins on offer carry numbered pictures. The tree is JSON, so these go into files and it keeps their paths."""
    from PIL import Image

    import layer_saves

    for offer in tree.get("offers") or ():
        if hasattr(offer.get("label"), "shape"):
            file = folder / f"{offer['id']}.png"
            layer_saves.save_image(offer["label"], file)
            offer["label"] = file.relative_to(dest).as_posix()


def order_told(step, tree, steps, report, rows=()):
    """Say before anything is painted who was taken to lie in front of whom, what covers a named thing unnamed, what stays on a
    person, and what each round takes: in the run's log, in steps/order.txt and in the report."""
    import sys
    import layer_order

    lines, assumed = layer_order.words(tree)
    first, todo = layer_signs.words(rows, tree), report.get("plan") or {}
    import layer_saves

    if first:                                           # the report has them as open points of their layers
        layer_saves.save_text("\n".join(first) + "\n", steps / "before.txt")
        if sys.stderr is not None:
            print(json.dumps({"step": step.get("id"), "before": first}, ensure_ascii=False), file=sys.stderr, flush=True)
    if todo.get("rounds") and sys.stderr is not None:
        print(json.dumps({"step": step.get("id"), "rounds": todo["rounds"], "edits": todo.get("edits"), "seconds": todo.get("seconds")}, ensure_ascii=False), file=sys.stderr, flush=True)
    if not lines:
        return []
    report["order"] = {"taken": lines, "assumed": assumed}
    text = layer_order.to_check(assumed)
    layer_saves.save_text("\n".join([*lines, *([text] if text else [])]) + "\n", steps / "order.txt")
    if sys.stderr is not None:
        print(json.dumps({"step": step.get("id"), "order": lines, **({"assumed": text} if text else {})}, ensure_ascii=False), file=sys.stderr, flush=True)
    return [text] if text else []


def run_rounds(step, dest, resolve, render=None):
    """Take the picture apart from front to back (`layer_rounds`), or paint single layers of a finished set again (`redo`)."""
    import copy
    import json as _json
    import shlex
    import sys
    import time
    import layer_answers
    import layer_depth
    import layer_discover
    import layer_fill_model
    import layer_leftovers
    import layer_order
    import layer_own
    import layer_people
    import layer_rounds
    import layer_stops
    import layer_things
    import seam_option
    import layer_saves
    import layer_torn
    import layerset
    import numpy as np
    import ways
    from PIL import Image
    from capabilities.layerexport.run import export as export_all

    import layer_added

    require_pick_sheets(step)
    steps, notes, caller_step = dest / "steps", [], dict(step)
    saves = layer_saves.Saves(steps / "rounds", resolve(step["resume"])) if step.get("resume") else None
    ledger, had = {"said": [], "drawn": {}, "marks": {}, "asked": []}, {}
    if saves:
        ledger.update({k: v for k, v in layer_answers.beside(saves.origin, notes=notes).items() if k in ledger})
        saves.start["settings"] = had = layer_answers.settings(saves.origin, saves.start["settings"])
        if step.get("whose"):
            step = layer_stops.with_owners(step, saves.origin, had)
        step = inherit_round_settings(step, had)
    budget = step.get("rounds") or layer_rounds.ROUNDS
    if saves:
        saves.ensure_whole_start()
        saves.start["settings"] = had                   # also where a damaged round sent it back to the one before
        budget = saves.start["settings"].get("rounds") or saves.state(keep=True)["budget"]
        layer_answers.refuse_late(step, had, saves.start["round"], step["resume"], ledger["drawn"])
        if reseed := layer_answers.reseeded(step, had):
            notes.append(layer_answers.told_reseeded(ledger["drawn"], reseed, saves.start["round"], cpu=named_engine(step, "fill") == "cpu"))
            print(json.dumps({"step": step.get("id"), "drawn_anew": notes[-1]}, ensure_ascii=False), file=sys.stderr, flush=True)
        elif (others := layer_answers.changed(step, had)) and ledger["drawn"]:
            notes.append(layer_answers.told_anew(ledger["drawn"], others, saves.start["round"]))
            print(json.dumps({"step": step.get("id"), "drawn_anew": notes[-1]}, ensure_ascii=False), file=sys.stderr, flush=True)
    step = layer_answers.spoken(step)
    runner = layer_fill_model.render_runner(steps / "paint", render, 2 * ROUND_PASSES * budget, ROUND_SECONDS) if render and named_engine(step, "fill") != "cpu" else None
    report = {"schema": "artpipe.layerise/2", "licences": licences(step)}
    formats = layerise_formats(step.get("formats"))
    from_picture, mend_joints = False, None
    added, asks, now_there, signed, here, stops_at, asked_again = None, [], {}, step, None, False, False
    if step.get("redo"):
        prior_ref = resolve(step["layerset"])
        prior_dir = prior_ref.parent if prior_ref.is_file() else prior_ref
        layers = layerset.load(prior_ref)
        if layers.tree is None:
            raise ValueError("This layer set has no tree.json beside it, so its layers cannot be painted again one by one.")
        verified_source = _load_verified_source(prior_dir, layers.source or {})
        source = verified_source if verified_source is not None else np.asarray(layers.composite())
        layer_signs.settle_set(layers)
        eyes = _Eyes(steps / "look") if step.get("look", True) else None
        recipe, report["settings"] = own_model(step, None, resolve, runner, layers=layers)
        if report["settings"] and not report["settings"]["used"] and report["settings"].get("why"):
            notes.append(f"The picture's own model did not paint: {report['settings']['why']}. The edit model did.")
        layers, tree = layer_rounds.redo(layers, layers.tree, step["redo"], runner=runner, seed=step.get("seed"), look=eyes, recipe=recipe, in_place=True,
                                         kept=layer_saves.Saves(steps / "rounds").choice(1), seam=seam_option.resolved(step, resolve),
                                         edit_model=step.get("edit_model"))
        report["redo"] = [a["name"] for a in step["redo"]]
    elif step.get("layerset") and step.get("shadow_layers") and not step.get("input"):
        steps.mkdir(parents=True, exist_ok=True)
        prior_ref = resolve(step["layerset"])
        prior_dir = prior_ref.parent if prior_ref.is_file() else prior_ref
        layers = layerset.load(prior_ref)
        if layers.tree is None:
            raise ValueError("This layer set has no tree.json beside it, so its shadows cannot be attached by thing name.")
        verified_source = _load_verified_source(prior_dir, layers.source or {})
        source = verified_source if verified_source is not None else np.asarray(layers.composite())
        tree = layers.tree
    else:
        from_picture = True
        path = resolve(step["input"])
        source = load_source(path)
        steps.mkdir(parents=True, exist_ok=True)
        saves = saves or layer_saves.Saves(steps / "rounds")
        effective = {k: step[k] for k in ("fill", "edit_model", "settings", "pixel_art", "depth", "seam",
                                         "profile", "source_prompt", "whole_held") if k in step}
        effective["look"] = step.get("look", True)
        effective["has_runner"] = bool(runner)
        if step.get("settings"):
            effective["settings"] = Path(resolve(step["settings"])).resolve()
        if "seam" in effective:
            resolved_seam = seam_option.resolved(step, resolve)
            if seam_option.is_file(resolved_seam):
                effective["seam"] = Path(resolved_seam).resolve()
            elif isinstance(resolved_seam, dict):
                effective["seam"] = {k: Path(v).resolve() if seam_option.is_file(v) else v for k, v in resolved_seam.items()}
            else:
                effective["seam"] = resolved_seam
        saves.bind_findings(path, seed=step.get("seed", 17), settings=effective, engine=layer_discover.SALIENT_ENGINE)
        saves.reuse_rounds, begun_at = True, saves.start["round"] if saves.start else 0
        mend_joints = step.get("elements") if step.get("resume") and layer_things.mended(step.get("elements")) else None
        add_elements = [] if mend_joints else (step.get("elements") or [])
        # What is added or answered here changes the round resumed from: it is saved anew, and only what follows from that file can be taken over later.
        if adopted := [] if (add_elements or any(step.get(k) for k in ("changes", "give_to"))) else saves.advance(step):
            report["kept_rounds"] = adopted
            old_questions = saves.origin.parent.parent.parent / "questions"
            for number in adopted:
                name = f"whose-{number - 1:02d}"
                if (old_questions / name).is_dir():
                    layer_saves._link_tree(old_questions / name, dest / "questions" / name)
        if saves.fallback_note:
            notes.append(saves.fallback_note)
        if saves.origin is not None:
            import re as _re

            kept_upto = int(saves.start["round"])
            old_log = saves.origin.parent.parent / "rounds.txt"
            prior_lines = []
            if old_log.is_file():
                for line in old_log.read_text(encoding="utf-8").splitlines():
                    m = _re.match(r"round\s+(\d+)\b", line)
                    if m is None or int(m.group(1)) <= kept_upto:
                        prior_lines.append(line)
            if adopted:
                seen_nums = {int(m.group(1)) for line in prior_lines if (m := _re.match(r"round\s+(\d+)\b", line))}
                st_ad = saves.state(keep=True)
                tot_r = len((st_ad.get("todo") or {}).get("rounds") or ())
                by_num = {int(f["round"]): f for f in (st_ad.get("tree") or {}).get("rounds") or ()}
                for n in adopted:
                    if n not in seen_nums and n in by_num:
                        prior_lines.append(f"round {n} of {tot_r}: {', '.join(by_num[n].get('lifted') or ())}")
                del st_ad
            if prior_lines:
                layer_saves.save_text("\n".join(prior_lines) + "\n", steps / "rounds.txt")
        runner = saves.runner(runner) if runner else None
        spent = {"rounds": 0, "edits": 0, "finder": 0, "depth": 0, "depth_seconds": 0.0}
        use_depth, lacks = takes_depth(step, source), []

        def measured(picture):
            """The depth map, or None where it says nothing: it only helps, so its lack never stops a run."""
            if lacks:
                return None
            begun, file = time.monotonic(), steps / "depth.png"
            layer_saves.save_image(picture, file)

            def estimated():
                out = layer_depth.estimate([file], device="cpu")[0]
                spent["depth"] += 1                         # a kept map costs nothing
                return out

            try:
                found = saves.measure("depth", layer_saves.content(file), estimated)
            except Exception as exc:                        # no weights, or the model broke off
                lacks.append(exc)
                if not isinstance(exc, FileNotFoundError):
                    saves.reuse_rounds = False
                alone = "outlines alone say who lies in front"
                notes.append(ways.left_out(step, f"The depth map ({exc})", alone, layer_depth.INSTALL) if isinstance(exc, FileNotFoundError) else
                             f"{step.get('id', step['kind'])}: The depth map was not made ({type(exc).__name__}: {exc}), so {alone}.")
                return None
            spent.update(depth_seconds=round(spent["depth_seconds"] + time.monotonic() - begun, 1))
            return found if layer_depth.has_steps(found) else None

        opaque = source.shape[2] == 3 or bool((source[..., 3] == 255).all())
        deep, begun_plan = None, None
        adds, added, standing, waited = [add_elements, step.get("changes") or []] if saves.start else [[], []], None, (), False
        if saves.start:                                 # what was found and planned stands in the round
            was = saves.start["settings"]
            begun = saves.state(keep=True)
            waited = bool(begun["tree"].get("waiting"))
            ledger["said"] = [s for s in ledger["said"] if s["round"] != saves.start["round"] or not s.get("offered")]
            if spoke := {k: v for k, v in (("elements", add_elements), ("changes", step.get("changes")), ("give_to", step.get("give_to"))) if v}:
                if moves := spoke.get("give_to"):       # with the places, as the numbers are others where the round is done anew
                    where = {p["piece"]: p["box"] for p in (begun["tree"].get("leftovers") or {}).get("pieces") or () if "piece" in p}
                    where.update({n: layer_own.box(mask) for n, (_, _, mask) in (begun.get("loss_pieces") or {}).items()})
                    spoke["give_to"] = [{**m, **({"at": [int(v) for v in where[m["piece"]]]} if where.get(m["piece"]) else {})} for m in ([moves] if isinstance(moves, dict) else moves)]
                ledger["said"].append({"round": saves.start["round"], **spoke})
            if mend_joints:
                layer_things.hang_anew(mend_joints, begun["tree"])
                saves.hold(begun)
                saves.save(saves.start["round"], begun, saves.start["settings"])
            if any(adds):
                layer_added.refuse(begun, resolve(step["resume"]), *adds)
                if not np.array_equal(begun["source"], source):         # before any model looks at it
                    raise ValueError(f"{step['resume']} was saved from another picture than {step['input']}. Give the picture of that run as input")
                layer_saves.save_image(begun["now"], steps / "emptied.png")
                was_there = {p["name"] for p in begun["tree"].get("parts") or ()}
                begun, added = layer_added.into(
                    begun, saves.start["round"], *adds, depth=measured if use_depth and opaque else None,
                    look=lambda _, words: _Eyes(steps / "look", saves=saves).observations(
                        [(steps / "emptied.png", words, steps / "added")])[0],
                    apply=lambda tree_, rows_, changes: apply_round_changes(tree_, rows_, changes, resolve, find=True))
                saves.hold(begun)
                gone = was_there - {p["name"] for p in begun["tree"].get("parts") or ()}
                for key in ("picks", "again"):          # an answer about what you dropped or joined has nothing to be about
                    if step.get(key):
                        step[key] = [p for p in step[key] if p["thing"] not in gone]
                budget, report["added"] = begun["budget"], added
                told_ = added.get("changes") or ()
                notes += [f"{t}." for t in told_] if len(told_) <= 3 else [f"{len(told_)} things were changed by what you said: added.changes in report.json."]
                if added["things"]:
                    layer_added.sheet(begun["now"], begun["source"], begun["left"], added["things"], dest / "questions" / "added.png")
                    added["sheet"] = "questions/added.png"
            rows, tree, begun_plan = [dict(r) for r in begun["rows"]], copy.deepcopy(begun["tree"]), begun["todo"]
            step = layer_answers.drop_missing(step, caller_step, {p["name"] for p in tree.get("parts") or ()} | {r["name"] for r in rows}, notes=notes)
            report["resumed"] = {"round": saves.start["round"], "settings": was}
            if saves.later:
                notes.append(f"Earlier saved rounds later than round {saves.start['round']} were kept untouched in steps/rounds ({', '.join(saves.later)}).")
            standing = begun["left"] if added else ()
            del begun
        elif step.get("tree"):
            rows, tree = proposal(resolve(step["tree"]))
        else:
            deep = measured(source[..., :3]) if use_depth and opaque else None
            rows, tree = layer_discover.propose(path, words=step.get("elements"), prompt=step.get("source_prompt"), workdir=steps,
                                                 depth=deep if deep is not None else np.full(source.shape[:2], .5, dtype=np.float32),
                                                 only=step.get("only", False))
        if step.get("changes") and not saves.start:
            tree, rows, report["changes"] = apply_round_changes(tree, rows, step["changes"], resolve)
        if not saves.start and rows and (step.get("tree") and not tree.get("signs") or step.get("changes") and layer_signs.left_on(rows, tree)):
            layer_signs.settle_rows(path, rows, tree, steps)        # what the caller changed is asked of the picture again
        if not saves.start:
            notes += carry(step.get("elements"), rows, tree)
            notes += layer_things.hang(step.get("elements"), rows, tree)
            tree, rows, whole = layer_people.kept_whole(tree, rows, step.get("changes"))
            notes += whole
        if not rows:
            notes.append("Nothing was found in this picture. Only the picture itself was exported.")
        if not saves.start or added:
            seen, shown = (standing, Image.open(steps / "emptied.png").convert("RGB")) if added else (rows, source)
            tree = layer_order.ask_open(seen, tree)
            if added:
                saves.hold({**saves.state(keep=True), "tree": tree})
            if sheet := layer_order.render_unsure_sheet(np.asarray(shown), seen, tree.get("unsure_orders") or (), dest / "questions"):
                report["order_questions"] = {**sheet, "sheet": f"questions/{sheet['sheet']}", "json": f"questions/{sheet['json']}"}
        words = [r["word"] for r in (*rows, *standing) if r.get("word") and r.get("role") not in layer_rounds.LYING]
        eyes = _Eyes(steps / "look", words, LOOKS * budget, saves=saves) if step.get("look", True) else None
        report["plan"] = begun_plan or layer_rounds.plan(rows, tree, budget)
        if order_told(step, tree, steps, report, rows):
            unsure = len(report["order"]["assumed"])
            notes.append(f"Who lies in front was only assumed for {unsure} {'pair' if unsure == 1 else 'pairs'}: order.assumed in report.json. To correct one: changes [{{\"front\": [NEARER, FARTHER]}}].")
        stops_at = bool(step.get("review_rounds") and runner)
        if stops_at:
            begun_now = saves.state(keep=True)["left"] if saves.start else rows
            first = (saves.start["round"] if saves.start else 0) + 1
            chosen = {p["thing"] for p in step.get("picks") or () if p["round"] == first and layer_answers.drawing(p)}
            report["stops"] = layer_rounds.stops(report["plan"], begun_now, tree, first - 1, chosen)
            print(json.dumps({"step": step.get("id"), "stops": layer_stops.to_come(report["stops"])}, ensure_ascii=False), file=sys.stderr, flush=True)

        this, share = {"edits": 0}, 2 * ROUND_PASSES

        def told(text):
            this["edits"] = 0                           # it is called as a round begins
            layer_saves.append_text(text + "\n", steps / "rounds.txt")

        report["cutouts"] = []
        recipe, report["settings"] = own_model(step, path, resolve, runner)
        if report["settings"] and not report["settings"]["used"] and report["settings"].get("why"):
            notes.append(f"The picture's own model did not paint: {report['settings']['why']}. The edit model did.")

        def drawn(asked, seed):
            reports, dirs = {}, {}
            send, uncached = [], 0
            for one in asked:
                if saves.cached(one, seed) is not None:
                    send.append(one)
                elif this["edits"] + uncached >= share: # what a round draws too much would be missing in all later ones
                    reports[one["id"]] = {"id": one["id"], "state": "error", "limit": True, "error": f"this round has had its {share} drawings"}
                else:
                    send.append(one)
                    uncached += 1
            if send:
                before = saves.reused
                told_, made = runner(send, seed)
                reports.update(told_)
                dirs.update(made)
                ran = sum(1 for one in send if not told_.get(one["id"], {}).get("limit")) - (saves.reused - before)
                if ran > 0:
                    this["edits"] += ran
                    spent["edits"] += ran
            return reports, dirs

        picks = {}
        for p in step.get("picks") or ():
            _, thing, itself = layer_answers.about(p)
            picks.setdefault(p["round"], {})[(thing, "itself") if itself else thing] = p["take"]

        shades = {p["round"]: {} for p in step.get("picks") or () if p.get("shade")}
        for p in step.get("picks") or ():
            if told_of := p.get("shade"):
                shades[p["round"]][p["thing"]] = [(None, told_of)] if isinstance(told_of, str) else [
                    (layer_stops.whole_mask(ledger["marks"][s["mark"]], source.shape[:2]) if s.get("mark") in ledger["marks"] else s.get("at"), s["of"])
                    for s in told_of if not s.get("mark") or s["mark"] in ledger["marks"]]

        signs = {}
        for p in step.get("picks") or ():
            if layer_answers.drawing(p) and p.get("sheet"):
                signs.setdefault(p["round"], {})[p["thing"]] = p["sheet"]
        again = {}
        for p in step.get("again") or ():
            again.setdefault(p["round"], {})[p["thing"]] = p

        layer_answers.keep(steps / "rounds", step, **ledger)
        saved_settings = {"fill": "auto", "look": True, "seed": 17, **{k: step[k] for k in ROUND_SETTINGS if k in step}, "rounds": budget}
        saved_settings["places"] = not saves.start or bool(saves.start["settings"].get("places"))      # else the drawings kept before fit no more
        if step.get("settings"):
            saved_settings["settings"] = str(resolve(step["settings"]))
        if step.get("shadow_layers"):
            saved_settings["shadow_layers"] = {name: str(resolve(ref)) for name, ref in step["shadow_layers"].items()}

        review_standing = None

        def reviewed(picture, rows_, review_tree, number, went=()):
            nonlocal review_standing
            if went:                                    # what nobody owned left with `went`: whose is it?
                asked = layer_leftovers.sheets(picture, rows_, review_tree, dest / "questions" / f"whose-{number:02d}")
                review_tree["leftovers"] = asked
                report.setdefault("whose", []).append({"left_with": list(went), "checkpoint": f"steps/rounds/{number:02d}.json", "leftovers": asked})
                return
            review_standing = {r["name"] for r in rows_}
            review_tree["leftovers"] = layer_leftovers.sheets(picture, rows_, review_tree, dest / "questions" / "rest")
            now_there.update(rows=rows_, picture=picture)
            layer_saves.save_image(picture, steps / "round-review.png")
            report["review_round"] = {"round": number, "checkpoint": f"steps/rounds/{number:02d}.json",
                                      "picture": "steps/round-review.png", "leftovers": review_tree["leftovers"]}
            casts = [q for q in review_tree.get("cast_questions", ()) if q["round"] == number]
            if casts:
                from PIL import ImageDraw

                sheet = Image.fromarray(picture)
                draw = ImageDraw.Draw(sheet)
                for question in casts:
                    draw.rectangle(question["at"], outline="cyan", width=2)
                file = "questions/rest/cast.png"
                layer_saves.save_image(sheet, dest / file)
                report["review_round"]["cast_questions"] = {"picture": file, "questions": casts}

        looks, now_there = steps / "rounds" / "looks", {"rows": rows, "picture": source, "settled": set()}

        def offered(number, record, picture, waiting_tree):
            """The drawings of a round that waits for the caller, with what to answer."""
            things = record["waiting"]
            layer_saves.save_image(picture, steps / "round-review.png")
            file = f"steps/rounds/{record['last']:02d}.json"
            marks = layer_stops.shade_marks(things, record["asked_shade"], record["casts"], record["rows"], record["root"])
            ledger["marks"].update({row["id"]: {"at": row["at"], "mask": row["mask"]} for row in marks.values()})
            waiting_tree["marks"] = {mark: {k: row[k] for k in ("id", "thing", "at")} for mark, row in marks.items()}
            sheets = drafts_sheet(picture, things, looks, dest, number, marks)
            whole = layer_stops.stop_sheet(picture, things, marks, dest, (looks / f"{number:02d}_stop.png").relative_to(dest).as_posix(),
                                           f"Round {number}: * the tool's proposal, ! something speaks against it, blue: whose shade is it?")
            waiting_tree["leftovers"] = layer_leftovers.sheets(picture, record["rows"], waiting_tree, dest / "questions" / "rest")
            now_there.update(rows=record["rows"], picture=picture, settled={n for t in things for n in (t["id"], *t["things"])} | set(record["stands"]) - set(record["later"]))
            report["review_round"] = {"round": number, "checkpoint": file, "sheet": whole, "picture": "steps/round-review.png", "sheets": sheets, "things": things, "later": record["later"],
                                      "leftovers": waiting_tree["leftovers"]}
            asks.extend(layer_stops.shade_questions(marks, whole))
            for t in things:
                if t.get("stale") and t["id"] not in again.get(number, ()):     # where new drawings were asked for, nobody wonders at them
                    notes.append(f"Round {number}: {t['stale']} for {t['id']} was named on other drawings than these, so nothing was taken. "
                                 f"Look at {sheets[t['id']]} and answer with \"sheet\": \"{t['sheet']}\".")
                shown = ", ".join(f"{d['drawing']} {', '.join(dict.fromkeys(map(marked, d['marks'])))}" for d in t["drawings"] if d.get("marks"))
                if t["all_made_up"]:
                    notes.append(f"Round {number} stopped: every drawing without {t['name']} shows something that the picture shows nowhere ({shown}). "
                                 f"Look at {sheets[t['id']]} and say in `again` what really lies there: bare wall, floor, the bench that goes on.")
                elif not t["drawings"]:
                    notes.append(f"Round {number}: no drawing without {t['name']} came about ({t.get('why')}). Give `again` with other words or another seed.")

        def came(picture, bare, left_, tree_, paint, number):
            """What came into view in round `number` and has no name, on a sheet with the lines to name it."""
            scene = [r.get("word") for r in left_ if r.get("role") == "scene"]
            asked_ = [w for w in (*(r.get("word") for r in left_ if r.get("role") != "scene"), *layer_added.KINDS) if w]
            found = layer_added.came_up(eyes.things([picture], asked_, scene)[0], bare, left_, tree_, paint)
            if not found:
                return None
            file = looks / f"{number:02d}_new.png"
            layer_added.numbered(picture, found, file)
            return {"sheet": file.relative_to(dest).as_posix(), "checkpoint": f"steps/rounds/{number:02d}.json", "things": found}

        came = came if eyes else None
        start_num = saves.start["round"] if saves.start else 0
        stop_after = {s["round"] for s in layer_answers.waits_for(ledger["said"], start_num)}
        if step.get("give_to") and any(s["round"] == start_num and any(s.get(k) for k in ("elements", "changes")) and not s.get("offered") for s in ledger["said"]):
            stop_after.add(start_num)
        with layer_saves.measuring(saves):
            layers, tree = layer_rounds.run(source, rows, tree, runner=drawn if runner else None, budget=budget, seed=step.get("seed", 17), look=eyes, recipe=recipe,
                                            cut=cutter(render if runner else None, steps, report["cutouts"], saves=saves),
                                            search=eyes.search if eyes else None, depth=measured if use_depth else None,
                                            told=told, saves=saves, picks=picks, pixel_art=step.get("pixel_art"), settings=saved_settings,
                                            review_rounds=step.get("review_rounds", False), give_to=step.get("give_to"), review=reviewed,
                                            offer=offered, again=again, shades=shades, signs=signs, things_in=eyes.things if eyes and runner else None,
                                            seam=seam_option.resolved(step, resolve), whole_held=step.get("whole_held") is not False,
                                            edit_model=step.get("edit_model"), added=[t["name"] for t in added["things"]] if added else None, came=came,
                                            stop_after=stop_after)
        ledger["drawn"] = {**ledger["drawn"], **(tree.get("stands") or {})}
        signed = {**step, **{k: saved_settings[k] for k in ("picks", "again") if saved_settings.get(k)}}
        if stopped := report.get("review_round"):       # all that was said, with what is still to say: ready to send back
            here, wait = dest / stopped["checkpoint"], tree.get("waiting") or {}
            said = [] if wait else [s for s in ledger["said"] if s["round"] == int(here.stem) and s["round"] in stop_after]
            stopped["answer"] = layer_answers.answer(signed, str(here.resolve()), wait.get("round"), wait.get("things") or (), said, (stopped.get("leftovers") or {}).get("pieces") or (), standing=review_standing)
            offered_keys = ("give_to",) if stopped["answer"]["take"].get("give_to") else ("elements", "changes")
            for s in said:
                if any(s.get(k) for k in offered_keys):
                    s["offered"] = True
            asked_again = any(s.get("offered") for s in said)
            if said:
                extra = " Your elements/changes wait for the next step after give_to." if stopped["answer"]["take"].get("give_to") and any(s.get(k) for s in said for k in ("elements", "changes")) else ""
                notes.append(f"Round {here.stem.lstrip('0') or 0} is done anew, so what you had said of its saved picture is asked again: it stands in review_round.answer.take. Look whether the numbers and outlines still fit, then send it back.{extra}")
            _write(steps / "answer.json", layer_answers.whole_step(step, stopped["answer"]["take"]))
            stopped["send"] = f"./art plan {shlex.quote(str((steps / 'answer.json').resolve()))} --save NAME"
        layer_answers.keep(steps / "rounds", signed, **ledger)
        if step.get("parts"):                           # these are applied after the rounds, and hold for the next resume like every other answer
            saves.answered(parts=step["parts"])
        if tree.get("parts"):
            given, recipe_, sha = read_before(None if saves.start else resolve(step["tree"]) if step.get("tree") else None, path, tree)
            deep = given if given is not None else deep if deep is not None else measured(source[..., :3]) if use_depth and opaque else None
            if deep is not None and deep.shape == source.shape[:2]:
                layers.depth = deep
            tree["source_sha256"] = layers.source["source_sha256"] = sha
            if recipe_ is not None:
                tree["recipe"] = layers.source["recipe"] = recipe_
        met = {(f["round"], n) for f in tree.get("rounds") or ()
               for n in (*f["lifted"], *(t["group"] for t in f.get("tries") or () if t.get("group")))}
        waits = tree.get("waiting") or {}
        met |= {(waits.get("round"), n) for n in (*(t["id"] for t in waits.get("things") or ()), *(n for t in waits.get("things") or () for n in t["things"]), *(waits.get("later") or ()))}
        if waits:                                       # the round's other choices are kept for when it goes on
            met |= {(waits["round"], n) for n in (picks.get(waits["round"]) or {})}
        known = {p["name"] for p in tree.get("parts") or ()}
        reached = waits["round"] if waits else (tree["next_round"] - 1 if tree.get("next_round") else max((f["round"] for f in tree.get("rounds") or ()), default=0))
        notes += [f"No round {r} lifted {thing!r}, so the choice for it changed nothing." for r, of in picks.items() for n, take in of.items()
                  for thing in [n if isinstance(n, str) else n[0]]
                  if (r, thing) not in met and not (take in (layer_torn.APART, layer_torn.JOINED) and thing in known)
                  and (r <= reached or (thing not in known and not thing.startswith("small_things_")))]
        if blind := not_looked_at(tree):
            report["not_looked_at"] = blind
            notes.insert(0, "Nobody looked at " + "; ".join(f"round {r} ({', '.join(ids)})" for r, ids in blind.items())
                         + ". What is wrong there went into every later round. Set review_rounds and resume the round before.")
        report["rounds"] = tree.get("rounds")
        came_up = [(f["round"], f["new"]) for f in tree.get("rounds") or () if f.get("new") and f["round"] > begun_at]
        for number, new in came_up:
            notes.append(f"Round {number} laid bare what no name covers: " + ", ".join(f"{t['number']} {t['word']}" for t in new["things"]) + f". See {new['sheet']}. To lift one, resume "
                         f"{(dest / new['checkpoint']).resolve()} with its `add` line in elements. Until then it stays in the ground.")
        if added:
            here = str((dest / f"steps/rounds/{added['round']:02d}.json").resolve())
            if added["things"]:
                notes.append("New in the rounds: " + ", ".join(f"{t['name']} ({'round ' + str(t['round']) if t['round'] else 'stays with what carries it'})" for t in added["things"])
                             + f". Look at {added['sheet']}.")
            if step.get("review_rounds") and added["things"]:       # nothing was drawn: the sheet comes first
                report["review_round"].update(added=added.get("sheet"))
                report["review_round"]["answer"]["again"] = {**report["review_round"]["answer"]["take"], "resume": str(resolve(step["resume"])), **{k: v for k, v in zip(("elements", "changes"), adds) if v}}
                notes.append(f"Nothing was drawn yet. If the outlines are right, resume {here} without elements and changes. Otherwise give them again in other words to the checkpoint you resumed now."
                             + (" Drafts that waited for your choice are drawn anew where they must now be told of it, so look at their sheets again." if waited else ""))
        if report.get("review_round"):
            if came_up:
                report["review_round"]["new"] = came_up[-1][1]
            report["review_round"]["next_round"] = tree.get("next_round")
            if tree.get("give_to"):
                report["give_to"] = tree["give_to"]
            if waits:
                last = [f for f in tree.get("rounds") or () if f["round"] == waits["round"] - 1]
                if last:
                    moved = moved_sheets(layers, tree, last[0]["lifted"], looks, dest, last[0]["round"])
                    file = lifted_sheet([(n, layers.get(n).rgba) for n in moved if n in layers.names()], looks, dest, last[0]["round"])
                    report["review_round"].update({k: v for k, v in (("lifted", file), ("moved", moved)) if v})
                goes_back = f" ({layer_answers.cost(ledger['drawn'], int(Path(report['review_round']['checkpoint']).stem) - 1)})" if last else ""
                notes.append(f"Look at {report['review_round']['sheet']}. steps/answer.json takes the drawings marked * as they are: change `take` where another is better, or say in `again` what really lies there. Then: {report['review_round']['send']}."
                             + (f" If the layers on `lifted`, the things and the ground on `moved` or the picture are not clean, send review_round.answer.back instead{goes_back}." if last else ""))
            elif tree.get("next_round") and (not added or report["review_round"].get("leftovers", {}).get("pieces")):
                notes.append("Look at the round's picture and numbered paint sheet before resuming its checkpoint. Use give_to to place a numbered piece.")
        spent.update(rounds=len(tree.get("rounds") or ()), finder=len(eyes.seen) if eyes else 0)
        report["spent"] = {**spent, "budget": {"rounds": budget, "edits": ROUND_PASSES * (1 + bool(recipe)) * budget, "finder": LOOKS * budget if eyes else 0, "depth": budget + 1 if use_depth else 0}}
        report["words"] = tree.get("words")
        if runner is None and named_engine(step, "fill") != "cpu":
            notes.append(ways.left_out(step, "the edit model", "hidden areas are only hinted at"))
    if step.get("shadow_layers"):
        resolved_shadows = {thing: resolve(ref) for thing, ref in step["shadow_layers"].items()}
        layers, tree = layer_rounds.attach_shadows(layers, tree, resolved_shadows, in_place=True)
        steps.mkdir(parents=True, exist_ok=True)
        _write(steps / "shadow_layers.json", {thing: str(ref) for thing, ref in resolved_shadows.items()})
        report["shadow_layers"] = sorted(resolved_shadows)
    layers.tree = tree
    if step.get("openings") != "ask" and not step.get("layerset"):
        layers, opened = open_places(source, layers, dest)
        tree = layers.tree
        if opened:
            report["opened"] = opened
            notes.append("Opened, because the ground beside shows there: " + ", ".join(f"{n} {' '.join(p)}" for n, p in opened.items())
                         + ". Look at them. Where one is the thing itself, resume the last round with openings ask, and open the others with do=gaps.")
    sheets = openings_sheets(source, layers, dest)
    if not step.get("redo"):
        things_move(layers, tree, report, notes, dest)
    if step.get("input") and step.get("look", True) and not step.get("redo"):
        people_apart(step, layers, tree, report, notes, steps, dest, resolve, runner)
    elif step.get("parts"):
        notes.append(f"look is off, so what `parts` says of {', '.join(step['parts'])} changed nothing. It takes effect with \"look\": true.")
    offers_to_files(tree, steps / "offers", dest)
    left = open_faults(tree)
    report["open"] = left
    if from_picture:
        stopped, ahead = report.get("review_round") or {}, bool(tree.get("waiting") or tree.get("next_round"))
        here = (dest / stopped["checkpoint"]) if stopped else steps / "rounds" / f"{len(tree.get('rounds') or ()):02d}.json"
        if ahead or not stopped:                        # what has left is in its order already
            standing_, asked_ = now_there["rows"], {n for q in tree.get("questions") or () for n in q.get("about") or ()}
            order_sheet = (report.get("order_questions") or {}).get("sheet")
            if ahead and saves.start and not order_sheet and asked_ & {r["name"] for r in standing_}:
                there = {r["name"] for r in standing_}
                still = [u for u in tree.get("unsure_orders") or () if {n for some in u.get("names") or ([u["a"], u["b"]],) for n in some} <= there]
                if sheet := layer_order.render_unsure_sheet(now_there["picture"], standing_, still, dest / "questions"):
                    order_sheet = f"questions/{sheet['sheet']}"
                    report["order_questions"] = {**sheet, "sheet": order_sheet, "json": f"questions/{sheet['json']}"}
            asks += layer_stops.order_questions(tree, [r["name"] for r in standing_], order_sheet, None if stopped else str((steps / "rounds/00.json").resolve()))
        if ahead:
            asks += layer_stops.piece_questions(stopped.get("leftovers"))
        if gone := layer_stops.unfound(tree):
            layer_stops.missing_sheet(now_there["picture"], now_there["rows"], gone, dest / "questions/missing.png")
            asks += layer_stops.missing_questions(gone, step["input"], "questions/missing.png", None if stopped else str(here.resolve()))
        report["questions"], report["more_questions"], ledger["asked"] = layer_stops.ranked(asks, ledger["asked"], source.shape[0] * source.shape[1])
        coming = layer_rounds.stops(report["plan"], now_there["rows"], tree, int(here.stem), now_there["settled"]) if stops_at and ahead else []
        if stopped and stops_at:
            stopped["to_come"], stopped["still"] = coming, layer_stops.to_come(coming)
        report = {"state": layer_stops.state(tree, report["plan"], drew=bool(runner), added=[t["name"] for t in added["things"]] if added and step.get("review_rounds") and not tree.get("waiting") else (),
                                             again=int(here.stem) if asked_again else None), **report}
        layer_answers.keep(steps / "rounds", signed, **ledger)
        said_first = [report["state"], *layer_stops.in_words(report["questions"], report["more_questions"]), *([stopped["still"]] if stopped.get("still") and ahead else [])]
        notes = [*said_first, *notes, *([f"{len(left)} open points stand under `open` in report.json, the first: {left[0]}"] if left else [])]
    else:
        report["questions"], notes = tree.get("questions", []), notes + left
    report["warnings"] = notes
    if rim_layers := [la.name for la in layers.ordered() if la.name.endswith("_rim_rest")]:
        report["rim_rest_layers"] = rim_layers
        report["warnings"].append(
            f"Rest-only rim layers ({', '.join(rim_layers)}): these hold edge pixels or thin scraps only so the stack "
            "matches the original picture at rest. Hide each one when its layer moves; if a real part landed in one, "
            "inspect it at 200% and include that part in its layer's outline or name it in elements."
        )
    if sheets:
        report["openings_sheets"] = sheets
        report["warnings"].append("The places that may be openings are numbered (source beside picture behind, at least 200 px high) on " + ", ".join(sheets.values()) + ".")
    try:
        import layer_check
        found = layer_check.look(source, layers, tree, details=True)
        report["checks"] = {"findings": found["findings"], "not_measured": len(found["not_measured"])}
        if found["findings"]:
            report["warnings"].append(f"The layer checks name {len(found['findings'])} places to look at (`checks` in report.json, each with what would mend it).")
    except Exception as exc:  # noqa: BLE001 - a check never stops the split
        report["checks"] = {"error": f"{type(exc).__name__}: {str(exc)[:200]}"}
        report["warnings"].append("The layer checks could not run, so nothing beyond the paint was checked.")
    if from_picture:
        src_rel, src_sha = _save_exact_source(dest, source)
        layers.source["source_image"] = src_rel
        layers.source["source_image_sha256"] = src_sha
    report["export"] = export_all(layers, dest, formats=formats, verify=step.get("verify", False))
    import layer_cleanup
    rest = layer_cleanup.rest_error(layers, source)
    report["recomposite_max"], report["rest"] = rest["max"], rest
    if step.get("shadow_layers") and not rest["ok"]:
        report["warnings"].append("Attaching shadow_layers changed the resting picture; check that moved_only shadows stay hidden at rest.")
    _write(dest / "report.json", _json.loads(_json.dumps(report, default=lambda v: v.item() if hasattr(v, "item") else str(v))))
    if from_picture and (why := layer_stops.cancelled(tree)):       # all is written, but a run that drew nothing is no finished one
        import broker_runner

        raise (broker_runner.Cancelled if layer_stops.was_cancelled(tree) else RuntimeError)(
            f"Nothing was drawn: {why}. What was found and answered is kept. Resume {here.resolve()} to draw it")
    return dest / "layerset.json"


def _lift_mask(path, shape):
    """Read a grayscale or RGBA alpha mask onto `shape` (H, W) as bool."""
    import numpy as np
    from PIL import Image, ImageOps
    from depth_map import eight_bit

    with Image.open(path) as im:
        aligned = eight_bit(ImageOps.exif_transpose(im))
        if "A" in aligned.getbands() or "transparency" in aligned.info:
            alpha = aligned.convert("RGBA").getchannel("A")
            if alpha.getextrema()[0] < 255:
                arr = np.asarray(alpha, dtype=np.uint8)
            else:
                arr = np.asarray(aligned.convert("L"), dtype=np.uint8)
        else:
            arr = np.asarray(aligned.convert("L"), dtype=np.uint8)
    if arr.shape != shape:
        raise ValueError(f"mask ({arr.shape[1]}x{arr.shape[0]}) must match input size ({shape[1]}x{shape[0]}).")
    return arr >= 128


def check_lift_pair(src_path, behind_path, mask_path, name, *, layerset_path=None):
    """Validate a `(input, behind, mask[, layerset])` lift pair before queueing or loading any model.

    Refuses in one plain sentence what can be read directly:
    - mismatched canvas size (`behind`, `mask`, or `layerset`)
    - empty `mask`
    - `mask` covering the whole picture
    - `behind` equal to `input` inside `mask`
    - reserved (`background`) or already-taken layer name in `layerset`
    - `layerset` background not equal to `input`

    Returns `(source, behind_rgba, outline, prior_ls, notes)` where `notes` are non-fatal checks
    needing an eye: large change far from `mask`, `mask` covering little of what changed (naming
    the change box), or `behind` see-through inside `mask`.
    """
    import numpy as np
    from scipy import ndimage
    import layerset

    clean_name = str(name or "").strip()
    if not clean_name or clean_name == "background":
        raise ValueError("Layer name 'background' is reserved; choose another non-empty name.")

    source = load_source(src_path)
    behind_rgba = load_source(behind_path)
    h, w = source.shape[:2]
    if behind_rgba.shape[:2] != (h, w):
        raise ValueError(f"behind ({behind_rgba.shape[1]}x{behind_rgba.shape[0]}) must match input size ({w}x{h}).")
    outline = _lift_mask(mask_path, (h, w))
    if not outline.any():
        raise ValueError("mask is empty: there are no foreground pixels to lift.")
    if outline.all():
        raise ValueError("mask covers the whole picture: nothing is left as ground behind the lifted layer.")
    if np.array_equal(source[..., :3][outline], behind_rgba[..., :3][outline]) and np.array_equal(
        source[..., 3][outline], behind_rgba[..., 3][outline]
    ):
        raise ValueError("behind equals input inside the mask, so nothing was removed there.")

    prior_ls = None
    if layerset_path is not None:
        ls_ref = Path(layerset_path)
        if ls_ref.is_dir():
            ls_ref = ls_ref / "layerset.json"
        prior_ls = layerset.load(ls_ref)
        if (prior_ls.width, prior_ls.height) != (w, h):
            raise ValueError(f"layerset ({prior_ls.width}x{prior_ls.height}) must match input size ({w}x{h}).")
        existing = set(prior_ls.names())
        if isinstance(prior_ls.tree, dict):
            existing.update(p["name"] for p in (prior_ls.tree.get("parts") or ()) if isinstance(p, dict) and p.get("name"))
        if clean_name in existing:
            raise ValueError(f"Layer name {clean_name!r} is already taken in the layer set; choose a different layer name.")
        ordered = prior_ls.ordered()
        bg_idx = next((i for i, la in enumerate(ordered) if la.role == "background"), 0 if ordered else None)
        if bg_idx is not None and bg_idx > 0:
            below = ", ".join(la.name for la in ordered[:bg_idx])
            raise ValueError(
                f"Cannot chain onto layerset: layer(s) ({below}) lie below background '{ordered[bg_idx].name}'. "
                "The background must be the bottom layer of the set."
            )
        prior_bg = ordered[0] if ordered else None
        if prior_bg is None or not np.array_equal(prior_bg.rgba, source):
            raise ValueError("The layerset's background must equal input; pass the previous lift's layerset whose background is this lift's input picture.")

    notes = []
    changed = np.abs(source[..., :3].astype(np.int16) - behind_rgba[..., :3].astype(np.int16)).max(axis=2) > 12
    far_margin = max(16, round(0.03 * max(h, w)))
    far_changed = changed & ~ndimage.binary_dilation(outline, iterations=far_margin)
    far_px = int(far_changed.sum())
    if far_px >= max(256, int(0.001 * h * w)):
        fy, fx = np.nonzero(far_changed)
        fbox = [int(fx.min()), int(fy.min()), int(fx.max()) + 1, int(fy.max()) + 1]
        notes.append(f"behind also changes a large area far from the mask ({far_px} px at {fbox}); inspect the pair to confirm nothing extra changed.")
    chg_total = int(changed.sum())
    if chg_total >= 64:
        covered = int((changed & ndimage.binary_dilation(outline, iterations=4)).sum())
        if covered / float(chg_total) < 0.35:
            cy, cx = np.nonzero(changed)
            cbox = [int(cx.min()), int(cy.min()), int(cx.max()) + 1, int(cy.max()) + 1]
            pct = round(100.0 * covered / float(chg_total))
            notes.append(f"mask covers only {pct} % of what changed between input and behind; the change lies at {cbox}.")
    if behind_rgba.shape[2] == 4 and (behind_rgba[..., 3][outline] < 255).any():
        tr_px = int((behind_rgba[..., 3][outline] < 255).sum())
        notes.append(f"behind is see-through inside the mask ({tr_px} transparent pixels); check whether transparent background pixels are intended.")

    return source, behind_rgba, outline, prior_ls, notes


def _save_exact_source(folder, rgba):
    """Save the verified RGBA source picture inside `folder` so chained lifts survive folder moves."""
    import hashlib
    from PIL import Image

    out = Path(folder) / "source.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgba).save(out)
    return "source.png", hashlib.sha256(out.read_bytes()).hexdigest()


def _load_verified_source(prior_dir, prior_source):
    """Load and SHA-256-verify `source_image` stored inside `prior_dir`, or return None if absent."""
    import hashlib

    rel = prior_source.get("source_image")
    if not rel:
        return None
    base = Path(prior_dir).resolve()
    cand = (base / str(rel)).resolve()
    if not cand.is_relative_to(base) or not cand.is_file():
        raise ValueError(f"Recorded source image {rel!r} is missing from layerset folder {prior_dir}.")
    want_sha = prior_source.get("source_image_sha256")
    if not want_sha or hashlib.sha256(cand.read_bytes()).hexdigest() != want_sha:
        raise ValueError(f"Recorded source image {rel!r} failed digest verification in {prior_dir}.")
    return load_source(cand)


def run_lift_pair(step, dest, resolve, render=None):
    """Lift one removed thing from (picture before, accepted picture after, outline mask[, prior layerset])
    via `layer_rounds.lift` and `layer_rounds.finish_stack`.

    When `layerset` is given, its background must match `input`: the worn-item guard is opened from the prior
    set, the prior layers go into `finish_stack` together with the new layer (staying byte-for-byte unchanged
    above the new layer and new background), and rest is checked once against the original picture.
    """
    import copy
    import json as _json
    import shutil
    import numpy as np
    from PIL import Image
    import layer_fill_flat_pixel
    import layer_cover_choices
    import layer_held
    import layer_paint
    import layer_rounds
    import layer_signs
    from capabilities.layerexport.run import export as export_all

    @layer_signs.entry
    def _run():
        out_dest = Path(dest)
        out_dest.mkdir(parents=True, exist_ok=True)
        steps = out_dest / "steps"
        steps.mkdir(parents=True, exist_ok=True)

        src_path = resolve(step["input"])
        behind_path = resolve(step["behind"])
        mask_path = resolve(step["mask"])
        prior_ref = resolve(step["layerset"]) if step.get("layerset") else None
        name = str(step.get("layer") or "lifted").strip()

        source, behind_rgba, outline, prior_ls, pair_notes = check_lift_pair(
            src_path, behind_path, mask_path, name, layerset_path=prior_ref,
        )
        verified_prior_source = None
        if prior_ls is not None:
            prior_dir_pre = Path(prior_ref).parent if Path(prior_ref).is_file() else Path(prior_ref)
            verified_prior_source = _load_verified_source(prior_dir_pre, prior_ls.source or {})
        import layer_garment

        facts = layer_garment.removal_facts(mask_path, outline.shape)
        covers, over_notes = layer_garment.lies_over(step.get("over"), facts, name)
        pick = layer_cover_choices.picked(step)
        from capabilities.layerise.plan import draws_covers, licence

        if isinstance(pick, dict) and covers and all(mask is not None for _, mask in covers):
            layer_cover_choices.require_places(pick, layer_cover_choices.source_places(covers, facts["outline"]))
        pair_notes = [*pair_notes, *over_notes]
        if prior_ls is not None:
            layer_signs.hold(prior_ls, look=False)
            layer_signs.guard().ask(outline)

        h, w = source.shape[:2]
        now = np.ascontiguousarray(source[..., :3])
        after_in = np.ascontiguousarray(behind_rgba[..., :3])
        is_pixel = bool(step["pixel_art"]) if step.get("pixel_art") is not None else (
            layer_fill_flat_pixel.detect_fill_style(now)["style_mode"] == "pixel_art"
        )
        went_too, left, stays, pieces = None, None, [], []
        if facts is not None:                           # the join mask holds all that the drawing changed: shade, redrawn skin and cloth beside the garment
            went_too = outline
            outline, left, pieces, told_ = layer_garment.garment_pieces(now, after_in, facts, step.get("pieces"), out_dest)
            pair_notes = [*pair_notes, *told_]
            stays = [{"name": f"stays_{k}", "mask": r["mask"] & ~outline, "role": "object"} for k, r in enumerate(facts["stays"], 1) if r["mask"] is not None]
        elif step.get("pieces"):
            raise ValueError("pieces answers the numbered sheet of a removal, and beside this mask lies none.")
        cast = None if is_pixel else (layer_paint.thrown_on_things(now, [after_in], [outline], [0], []) & ~outline)

        report = {
            "mode": "lift_pair",
            "layer": name,
            "input": str(src_path),
            "behind": str(behind_path),
            "mask": str(mask_path),
            **({"layerset": str(prior_ref)} if prior_ref is not None else {}),
            "cutouts": [],
            **({"pieces": pieces, "sheet": "questions/pieces.png"} if facts is not None else {}),
        }
        lifted_res = layer_rounds.lift(
            now,
            after_in,
            [{"name": name, "mask": outline, "role": "object"}],
            [*stays, {"name": "background", "mask": np.ones((h, w), dtype=bool), "role": "scene"}],
            went=cast,
            **({"accepted": went_too, "known_shades": {name: left}} if went_too is not None else {}),
            cut=cutter(render, steps, report["cutouts"]) if not is_pixel else None,
            pixel_art=step.get("pixel_art"),
        )

        if facts is not None and not is_pixel:
            for item in (i for i in lifted_res["lifted"] if i["name"] == name):
                layer_garment.without_flecks(item, now, after_in, outline, np.any([np.zeros((h, w), bool), *(m for _, m in covers if m is not None)], axis=0))
        told, spent = {}, {"tries": [], "ways": [], "edits": 0}
        if covers and draws_covers(step):
            import layer_fill_model
            import layer_hands
            import removal_drafts

            eyes = _Eyes(steps / "look", watch=())
            blank = [w for w, m in covers if m is None]
            seen_ = {w: [f["mask"] > .5 for f in found if f["word"] == w and f["score"] >= .5] for w in blank for found in eyes.find([now], blank)} if blank else {}
            covers = [(w, m if m is not None else np.any(seen_[w], axis=0) if seen_.get(w) else None) for w, m in covers]
            pair_notes = [*pair_notes, *(f"No outline of {w!r} was found, so it is taken to lie where the drawing shows more of {name} than the picture." for w, m in covers if m is None)]
            choice = steps / "choice"
            choice_path = choice / "cover-places.png"

            def kept(thing, take, picture):
                choice.mkdir(parents=True, exist_ok=True)
                Image.fromarray(picture).save(choice / f"{thing}-{take}.png")
                return f"steps/choice/{thing}-{take}.png"
            mine = [i for i in lifted_res["lifted"] if i["name"] == name]
            told = layer_held.complete(
                now, mine, layer_hands.seen_hands(eyes.hands([now])[0], (h, w))[0], np.zeros((h, w), bool), spent, layer_fill_model.render_runner(steps / "paint", render), eyes.find,
                seed=step.get("seed", 17), number=1, words={name: (facts or {}).get("word") or name.replace("_", " ")}, kept=kept, pixel_art=is_pixel,
                picks={(name, "itself"): pick}, covers={name: covers},
                again="run this step again", edit_model=step.get("edit_model"),
                drafts=removal_drafts.of(removal_drafts.asks(step), name, [name]) if step.get("drafts") else (),
                cover_takes=[{**take, "image": resolve(take["image"])} for take in step.get("cover_takes") or ()],
                choice_path=choice_path)
            report["held"] = {"covers": [w for w, _ in covers], "edits": spent["edits"], "tries": spent["tries"]}
            if choice_path.is_file():
                report["held"].update(sheet="steps/choice/cover-places.png", places=spent["cover_choices"][name])
            report["licences"] = licence({**step, "pixel_art": is_pixel})

        after_rgb = np.ascontiguousarray(lifted_res["after"], dtype=np.uint8)
        hole = np.asarray(lifted_res["hole"], dtype=bool)
        bg_alpha = np.where(hole, behind_rgba[..., 3], source[..., 3]) if behind_rgba.shape[2] == 4 else source[..., 3]
        bg_rgba = np.dstack([after_rgb, bg_alpha])

        faults_by_name = {}
        for fname, flt in [*lifted_res["faults"], *told.items()]:
            faults_by_name.setdefault(fname, []).append(flt)

        # Front-to-back stack for `layer_rounds.finish_stack`: lifted element -> rest-only shadows -> new background.
        stack = []
        parts = [{"name": "background", "role": "scene", "parent": None, "box": [0, 0, w, h]}]
        for item in lifted_res["lifted"]:
            fg_rgba = np.ascontiguousarray(item["rgba"], dtype=np.uint8)
            stack.append({
                "name": item["name"],
                "rgba": fg_rgba,
                "role": "element",
                "blend": "normal",
                "row": {"name": item["name"], "role": "object"},
                "matte_rim": np.asarray(item["matte_rim"], dtype=bool) if item.get("matte_rim") is not None and np.any(item["matte_rim"]) else None,
                "layer_source": {"step": "layerise", "mode": "lift_pair"},
                **({"made": item["made"].astype(np.uint8), "ways": spent["ways"]} if item["name"] in told and item.get("made") is not None else {}),
            })
            fy, fx = np.nonzero(fg_rgba[..., 3] > 0)
            box = [int(fx.min()), int(fy.min()), int(fx.max()) + 1, int(fy.max()) + 1] if len(fy) else [0, 0, 0, 0]
            part = {"name": item["name"], "role": "object", "parent": None, "box": box}
            if faults_by_name.get(item["name"]):
                part["open"] = faults_by_name[item["name"]]
            parts.append(part)
        for sh in lifted_res["shades"]:
            sh_rgba = np.ascontiguousarray(sh["rgba"], dtype=np.uint8)
            stack.append({
                "name": sh["name"],
                "rgba": sh_rgba,
                "role": "shadow",
                "blend": sh.get("blend", "multiply"),
                "of": name,
                "rest_only": True,
                "row": {"name": sh["name"], "role": "shadow", "of": name},
                "extra": {"of": name, "rest_only": True},
            })
            part = dict(sh.get("part") or {"name": sh["name"], "role": "shadow", "of": name, "parent": None})
            part.setdefault("rest_only", True)
            parts.append(part)

        prior_bg = None
        prior_dir = None
        prior_source = {}
        behind_plates = {}
        orig_input = None if prior_ls is not None else str(src_path)
        pdir = out_dest / "behind_plates"
        pdir.mkdir(parents=True, exist_ok=True)
        plate_rel = f"behind_plates/{name}.png"
        Image.fromarray(after_rgb).save(out_dest / plate_rel)

        if prior_ls is not None:
            prior_ordered = prior_ls.ordered()
            prior_bg = prior_ordered[0] if prior_ordered else None
            prior_dir = Path(prior_ref).parent if Path(prior_ref).is_file() else Path(prior_ref)
            prior_source = copy.deepcopy(prior_ls.source or {})
            orig_input = prior_source.get("original_input")
            for pname, prel in (prior_source.get("behind_plates") or {}).items():
                src_plate = prior_dir / prel
                if src_plate.is_file():
                    dst_plate = out_dest / prel
                    dst_plate.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(src_plate, dst_plate)
                    behind_plates[pname] = prel
        behind_plates[name] = plate_rel
        bg_name = prior_bg.name if prior_bg is not None else "background"
        parts[0]["name"] = bg_name

        # Carry accumulated background paint provenance (`made`, `completed`, `ways`) forward across chained lifts.
        bg_ways = list(prior_bg.ways or ()) if prior_bg is not None else []
        if prior_bg is not None and prior_bg.made is not None and prior_bg.made.any():
            bg_made_i32 = prior_bg.made.astype(np.int32).copy()
        else:
            bg_made_i32 = np.zeros((h, w), dtype=np.int32)
        if hole.any():
            new_way_id = len(bg_ways) + 1
            bg_made_i32[hole] = new_way_id
            bg_ways.append({"way": "edit_remove", "for": name})
        if bg_made_i32.any():
            bg_made = bg_made_i32.astype(np.uint8 if int(bg_made_i32.max()) <= 255 else np.uint16)
        else:
            bg_made = None
        bg_completed = hole.copy()
        if prior_bg is not None and prior_bg.completed is not None:
            bg_completed |= prior_bg.completed

        stack.append({
            "name": bg_name,
            "rgba": bg_rgba,
            "role": "background",
            "blend": "normal",
            "made": bg_made,
            "completed": bg_completed,
            "ways": bg_ways or None,
            "row": {"name": bg_name, "role": "scene"},
            "layer_source": {"step": "layerise", "mode": "lift_pair"},
        })

        tree = {
            "schema": "artpipe.parttree/1",
            "width": w,
            "height": h,
            "parts": parts,
            "orders": [],
        }
        canvas_profile = prior_ls.profile if prior_ls is not None else "scene"
        canvas_space = prior_ls.space if prior_ls is not None else "srgb"
        canvas_bg = prior_ls.background if prior_ls is not None else "transparent"
        canvas_depth = prior_ls.depth.copy() if (prior_ls is not None and prior_ls.depth is not None) else None
        source_meta = {
            **prior_source,
            "input": str(src_path),
            **({"original_input": str(orig_input)} if orig_input else {}),
            "behind": str(behind_path),
            "mask": str(mask_path),
            "behind_plates": behind_plates,
        }
        prov = [*(prior_ls.provenance or ()), {"step": "layerise", "mode": "lift_pair", "layer": name}] if prior_ls is not None else [{"step": "layerise", "mode": "lift_pair", "layer": name}]
        layers, tree = layer_rounds.finish_stack(
            source,
            stack,
            tree,
            profile=canvas_profile,
            space=canvas_space,
            background=canvas_bg,
            depth=canvas_depth,
            source_meta=source_meta,
            provenance=prov,
            prior_set=prior_ls,
            return_rest=False,
            pixel_art=pixel_layers.measured(source[..., :3], step.get("pixel_art")) or False,
            cover_paint=spent.get("cover_paint", ()),
        )

        orig_path = Path(orig_input) if orig_input else None
        if prior_ls is None:
            exact_target = source
        elif verified_prior_source is not None and prior_dir is not None:
            exact_target = verified_prior_source
        elif orig_path is not None and orig_path.is_file():
            exact_target = load_source(orig_path)
        else:
            exact_target = prior_ls.composite()

        # Exactness check once at the end before saving/exporting: error > 1 is a step fault, never a warning.
        rest = assert_rest_exact(layers, exact_target, step_name=f"layerise ({name})")
        if prior_ls is None:
            src_rel, src_sha = _save_exact_source(out_dest, exact_target)
            layers.source["source_image"] = src_rel
            layers.source["source_image_sha256"] = src_sha
        elif verified_prior_source is not None and prior_dir is not None:
            rel_src = prior_source["source_image"]
            dst_src = (out_dest / rel_src).resolve()
            if dst_src.is_relative_to(out_dest.resolve()):
                dst_src.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2((prior_dir / rel_src).resolve(), dst_src)
        report["recomposite_max"], report["rest"] = rest["max"], rest
        left = open_faults(tree)
        report["open"] = left
        report["warnings"] = list(dict.fromkeys([*pair_notes, *left]))
        if sheets := openings_sheets(source, layers, out_dest, only={name}):
            report["openings_sheets"] = sheets
            report["warnings"].append(
                "The places that may be openings are numbered (source beside picture behind, at least 200 px high) on "
                + ", ".join(sheets.values()) + "."
            )
        formats = layerise_formats(step.get("formats"))
        report["export"] = export_all(layers, out_dest, formats=formats, verify=step.get("verify", False))
        _write(out_dest / "report.json", _json.loads(_json.dumps(report, default=lambda v: v.item() if hasattr(v, "item") else str(v))))
        return out_dest / "layerset.json"

    return _run()


def run_layerise(step, dest, resolve, render=None):
    """The whole split in one process. Without a figure `profile` it goes in rounds (`run_rounds`); the profiles run the chain
    that divides a figure into parts. Every step's output is kept under steps/ for reuse with @id/name."""
    if step.get("behind") and step.get("mask"):
        return run_lift_pair(step, dest, resolve, render)
    if in_rounds(step):
        return run_rounds(step, dest, resolve, render)
    import layer_cleanup
    import layer_depth
    import layer_discover
    import layer_fill_model
    import registry
    import ways

    src_path = resolve(step["input"])
    steps = dest / "steps"
    recipe, settings = _own(step, "fill", src_path, resolve)     # first: it may stop the step
    step = {**step, "recipe": recipe}
    engine = fill_engine(step, "fill")
    profile = step.get("profile") or "coarse"
    report = {"schema": "artpipe.layerise/1", "profile": profile, "licences": licences(step)}
    elements = step.get("elements")
    requested = carried_requests(elements)
    if requested:
        elements = [{k: v for k, v in item.items() if k != "carried_by"} if isinstance(item, dict) else item
                    for item in elements]
    rows, report["find"] = find(src_path, steps / "find" / "segment", profile=profile,
                                elements=elements, shadows=step.get("shadows", "layer") != "none",
                                fallback="off")      # layerise stays as accepted; the fallback is layerfind's
    source = load_source(src_path)
    try:
        report["carried"] = carried(src_path, source, rows, steps / "find" / "held", requested=follow_figure(requested, rows))
    except FileNotFoundError as exc:
        report["carried"] = {"things": [], "findings": [ways.left_out(
            step, f"a finder of held and worn things ({exc})", "what the figure holds or wears may stay in the scene")]}
    layer_discover.save_elements(rows, steps / "find", size=source.shape[1::-1], source=Path(src_path).name,
                                 extra={"profile": profile})
    rows, report["edge"] = edge(source, rows, steps / "edge" / "matte", engine=step.get("matte", "feynobg"))
    depth = layer_depth.estimate([src_path])[0]
    layers, report["order"] = order(source, rows, profile=profile, depth=True, depth_map=depth,
                                    name=Path(src_path).stem, source_path=src_path)
    under_hands(layers).save(steps / "order")
    report["order"]["order"] = [la.name for la in layers.ordered()]
    shadows = step.get("shadows", "layer")
    if shadows != "none":
        layers, report["shadows"] = shadow(layers, source, rows, mode=shadows)
        layers.save(steps / "shadow")
    had_rows = bool(rows)
    del rows  # drop full-res element masks and refined cutouts before waiting on ComfyUI fill
    if settings:
        report["settings"] = settings
    cfg = clean_settings(step)
    runner = layer_fill_model.render_runner(steps / "fill", render) if engine != "cpu" else None
    layers, report["fill"] = _drawn(step, layers, source, method=step.get("fill_method", "auto"),
                                  extent=step.get("extent", "hull"), engine=engine, seed=step.get("seed", 17),
                                  runner=runner, recipe=step.get("recipe"),
                                  leftovers=cfg["leftovers"], depth=depth, in_place=True)
    del depth
    if settings:
        report["settings"] = drawn_with(settings, report["fill"].get("model"))
    report["failed"] = failed_fills(report["fill"].get("model"))
    report["warnings"] = fill_warnings(engine, report.get("settings"), report["failed"], report["fill"].get("model"),
                                       step.get("recipe"), report["fill"].get("outline")) + place_warnings(report["fill"])
    if step.get("fill") == "source":
        report["warnings"].insert(0, layer_fill_model.SOURCE_ALIAS_NOTE)
    report["warnings"] += renamed_warnings(report["order"]) + report["carried"]["findings"]
    if step.get("depth") is False:
        report["warnings"].append("depth: false is no longer a choice. Layers always take depth into account, and it was used here too.")
    edge_rep = report["edge"].get("report") if isinstance(report.get("edge"), dict) else None
    if isinstance(edge_rep, dict) and edge_rep.get("warnings"):
        report["warnings"] += list(edge_rep["warnings"])
    if not had_rows:
        report["warnings"].append("No elements were found. Only the background was exported.")
    layers.save(steps / "fill")
    layers, report["cleanup"] = clean(layers, source, unmix=cfg["unmix"], specks=cfg["specks"],
                                      fringe=cfg["fringe"], min_island=cfg["min_island"], bleed=cfg["bleed"])
    report["detached_regions"] = [
        {"layer": layer.name, "regions": regions}
        for layer in layers.ordered()
        if layer.role == "element" and layer.visible and layer.blend == "normal"
        if (regions := layer_cleanup.detached_regions(layer.alpha))
    ]
    formats = layerise_formats(step.get("formats"))
    report["export"] = registry.run_module("layerexport").export(layers, dest, formats=formats, verify=step.get("verify", False))
    import numpy as np
    comp = layers.composite().astype(np.float64)
    a = source[..., 3:4] / 255.0
    report["recomposite_max"] = int(np.ceil(np.abs(comp[..., :3] * comp[..., 3:4] / 255.0
                                                   - source[..., :3] * a).max()))
    _write(dest / "report.json", report)
    return dest / "layerset.json"


def lasting_numbers(dest, whose, offers):
    """(every number ever given, those of them that stand for two places) of `whose`, the same things of the same picture. Each of the
    `offers`, with `at`, `kind` and `mask` (`layer_matte.place_mask`), gets its `id`: the number that most of its pixels had on every
    earlier sheet that shows it, or one never given before. So an answer holds for as long as the picture does, and only for the paint it
    was given for. Only sheets made at the same time can give one number twice. Such a number is not used again."""
    from itertools import combinations

    import numpy as np
    import layer_matte

    known = {}
    for said in group_sheets(dest, whose, whole=True):
        for place in said.get("places") or ():
            if place not in (places := known.setdefault(place["id"], [])):
                places.append(place)
    paint = {}

    def pixels(place):
        if id(place) not in paint:
            paint[id(place)] = layer_matte.gap_local_mask(place, place["at"][:1:-1])[1]
        return paint[id(place)]

    def like(a, b):
        """The share of the pixels of both that both have"""
        if any(a.get(key) != b.get(key) for key in ("kind", "member")) or not (a.get("mask") and b.get("mask")):
            return 0                                    # a sheet without the pixels of its places says nothing about them
        x0, y0 = (max(a["at"][k], b["at"][k]) for k in (0, 1))
        x1, y1 = (min(a["at"][k], b["at"][k]) for k in (2, 3))
        if x1 <= x0 or y1 <= y0:
            return 0
        one, other = pixels(a), pixels(b)
        both = int(np.logical_and(*(got[y0-p["at"][1]:y1-p["at"][1], x0-p["at"][0]:x1-p["at"][0]] for p, got in ((a, one), (b, other)))).sum())
        return both / max(1, int(one.sum()) + int(other.sum()) - both)

    twice = {number for number, places in known.items() if any(not like(*two) for two in combinations([p for p in places if p.get("mask")], 2))}
    pairs = sorted(((min(like(offer, place) for place in places), -int(number[1:]), k) for k, offer in enumerate(offers)
                    for number, places in known.items() if number not in twice), reverse=True)
    used, named = set(), set()
    for much, number, k in pairs:
        if much >= .5 and number not in used and k not in named:
            offers[k]["id"] = f"P{-number}"
            used.add(number)
            named.add(k)
    fresh = max([int(number[1:]) for number in known], default=0)
    for k, offer in enumerate(offers):
        if k not in named:
            fresh += 1
            offer["id"] = f"P{fresh}"
    return known.keys() | {offer["id"] for offer in offers}, twice


def sheet_note(whose, sheet, offers):
    """What `places/sheet.json` says, so that later sheets give the same places the same numbers."""
    return {"group": whose, "sheet": sheet, "places": [{"id": offer["id"], "at": [int(v) for v in offer["at"]],
                                                       **{key: offer[key] for key in ("kind", "member", "mask") if key in offer}} for offer in offers]}


def group_sheets(dest, whose, *, whole=False):
    """The signs of the sheets that other steps have made for the front group `whose`, the same members of the same picture. `whole`
    gives all that the sheets say, this step's own too."""
    signs, sheets = set(), []
    for file in dest.parent.parent.glob("*/*/places/sheet.json"):
        try:
            said = json.loads(file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(said, dict) and said.get("group") == whose:
            sheets.append(said)
            if file.parent.parent != dest:
                signs.add(said.get("sheet"))
    return sheets if whole else signs


def run_front_group(step, dest, resolve):
    import hashlib
    import numpy as np
    from PIL import Image, ImageOps
    from scipy import ndimage
    import joint_under
    import layerset
    from capabilities.layeredge.run import _map
    from capabilities.layerorder.plan import validate

    validate(step)
    source, plate = (load_source(resolve(step[k])) for k in ("input", "behind"))
    behind = layerset.load(resolve(step["layerset"]))
    members = []
    for row in step["front_group"]:
        with Image.open(resolve(row["image"])) as file:
            image = ImageOps.exif_transpose(file)
            if "A" not in image.getbands() and "transparency" not in image.info:
                raise ValueError(f"Front member {row['name']!r} needs explicit alpha.")
            rgba = np.asarray(image.convert("RGBA")).copy()
        if rgba.shape != source.shape:
            raise ValueError(f"Front member {row['name']!r} must share P0's canvas.")
        members.append({**row, "rgba": rgba, "opened": opened_gaps(Path(resolve(row["image"])), rgba.shape[:2])})
    figure = whole_figure(step["figure"], resolve, source.shape[:2]) if step.get("figure") else None
    reserved = behind.names() | {row["name"] for row in (behind.tree or {}).get("parts", ())}
    grounded = np.zeros(source.shape[:2], bool)
    gone = np.zeros(source.shape[:2], bool)                     # what leaves with the group though no member holds it
    for x0, y0, x1, y1 in step.get("goes_too") or ():
        if x1 > gone.shape[1] or y1 > gone.shape[0]:
            raise ValueError(f"The box {[x0, y0, x1, y1]} in goes_too reaches out of the picture.")
        gone[y0:y1, x0:x1] = True
    whose = numbers_sign("front_group", [hashlib.blake2b(source.tobytes(), digest_size=8).hexdigest(), sorted(row["name"] for row in members)])
    # Cloth that the picture shows stays the picture's, whatever box is given. The draft counts for it only where a limb lay.
    pixels = pixel_layers.measured(source[..., :3], step.get("pixel_art")) is not None      # there a colour is what it is
    seen_body, armhole, sewn = (np.zeros_like(gone) for _ in range(3))
    limbs, drawn_body, fits = np.logical_or.reduce([m["rgba"][..., 3] > 0 for m in members]), np.zeros_like(gone), {}
    _, seen_behind, bodies = joint_under.all_true_behind(source, plate, behind, members, limbs, figure=figure)
    for name in bodies:
        drawn_body |= behind.get(name).alpha >= 128
        seen_body |= seen_behind.get(name).alpha >= 128
    bending = [row["name"] for row in members if row.get("round_root") and row.get("bend") is not False]
    off = {row["name"]: ndimage.distance_transform_edt(row["rgba"][..., 3] == 0) for row in members if row["name"] in bending} if len(bending) > 1 else {}
    for row in members:
        if row.get("round_root") and row.get("bend") is not False and (joint := joint_under.turning_point(row["rgba"][..., 3] >= 128, row["pivot"], seen_body & ~limbs)):
            (x0, y0), (x1, y1) = joint_under.bend_line(row["rgba"][..., 3] >= 128, joint["start"], joint["way"])
            yy, xx = np.ogrid[:gone.shape[0], :gone.shape[1]]
            row["joint"] = joint
            fits[row["name"]] = joint_under.shoulder_off(seen_body & ~drawn_body & ~limbs, joint, x1 - x0, y1 - y0)
            zone = ((xx - x1)*joint["way"][0] + (yy - y1)*joint["way"][1] <= 0) & (np.hypot(xx - x0, yy - y0) <= 3*np.hypot(x1 - x0, y1 - y0))
            if beyond := joint_under.back_beside(row["rgba"][..., 3] >= 128, [[x0, y0], [x1, y1]])[1]:
                # A hand that comes back beside the shoulder is not sewn on there.
                near = np.min([np.hypot(xx - x, yy - y) for x, y in beyond], axis=0)
                zone &= near + np.hypot(x1 - x0, y1 - y0)/4 >= np.hypot(xx - x0, yy - y0)
            for other in off.keys() - {row["name"]}:            # the armhole of one arm says nothing about the other arm
                zone &= off[row["name"]] <= off[other]
            sewn |= zone
            # Only the outline tells body and arm apart where the arm already bends.
            armhole |= zone if figure is not None else zone & ((xx - x0)*joint["way"][0] + (yy - y0)*joint["way"][1] <= 0)
    if figure is not None and not pixels:
        for row in members:
            others = np.logical_or.reduce([np.zeros_like(gone), *[m["rgba"][..., 3] > 0 for m in members if m is not row]])
            if row.get("round_root") and row.get("bend") is not False:
                row["rgba"] = joint_under.between_fingers(row["rgba"], source, plate, figure & ~others, armhole)
    limbs = np.logical_or.reduce([m["rgba"][..., 3] > 0 for m in members])
    seen_body &= ~limbs
    spared = int((gone & seen_body).sum())
    # Where the draft drew the body wider than the picture shows it, the ground is what the picture shows, and stays as well.
    settled = seen_body | drawn_body & ~limbs
    gone &= ~settled
    boxed = gone.copy()
    level = (lambda source, plate, taken: plate) if pixels else joint_under.levelled
    shade = [] if pixels or figure is None else joint_under.shade_on_body(source, level(source, plate, limbs), limbs, seen_body & drawn_body, ~sewn)
    softly = joint_under.joined_softly(source, level(source, plate, limbs), np.logical_or.reduce(shade), limbs, drawn_body) if shade else None
    review = review_front_paint(source, plate, members, step.get("places") or {}, reserved=reserved, grounded=grounded, gone=gone,
                                number=lambda offers: (*lasting_numbers(dest, whose, offers), whose), shapes=(apart := {}), level=level, kept=settled, shade=shade,
                                cut=[joint_under.lines_cut(source, softly, place, limbs, drawn_body) for place in shade])
    show_front_review(source, plate, members, review, dest, shapes=apart, level=level)
    for row in members:
        row.pop("opened", None)
    clean = np.logical_or.reduce([np.zeros_like(gone), *[mask for row in review if row["kind"] == SHADE and row.get("answer") == "draft" for mask in [apart[row["id"]]]]])
    settled &= ~clean
    seen_body &= ~clean
    from_draft = {}
    if step.get("front_review") and (asides := [words for row in members if row.get("round_root") and row.get("bend") is not False and (words := joint_words(row["name"], row["pivot"], row.get("joint")))]):
        from_draft["warnings"] = asides
    if bodies:
        bare = np.logical_or.reduce([np.zeros_like(gone), *[la.alpha >= 128 for la in seen_behind.layers if la.role != "background" and la.visible]])
        if lost := joint_under.seen_on_ground(source, plate, seen_body, limbs, ~bare & ~gone):
            from_draft["seen_on_ground"] = lost
        if figure is not None:
            notes, where = joint_under.outline_notes(source, plate, figure, seen_body, limbs, drawn_body)
            if notes:
                from_draft["figure_notes"] = notes
                show_outline(source, where, dest / "places" / "figure.png")
                from_draft["warnings"] = [*from_draft.get("warnings", ()), *outline_words(notes)]
    if figure is not None:
        left = {}
        for row in members:                                     # what lies over the limb, as a cover does, is not the limb
            shown = (row["rgba"][..., 3] >= 128) & (np.abs(row["rgba"][..., :3].astype(np.int16) - source[..., :3]).max(axis=2) <= 8)
            if row.get("round_root") and (rim := joint_under.still_drawn(source, plate, shown, ~(figure | limbs))).any():
                left[row["name"]] = rim
        if left:
            boxes = {name: (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1) for name, rim in left.items() for ys, xs in [np.nonzero(rim)]}
            show_beside(source, plate, np.logical_or.reduce(list(left.values())), boxes.values(), dest / "places" / "still_there.png")
            from_draft["still_in_draft"] = {name: list(box) for name, box in boxes.items()}
            from_draft["warnings"] = [*(f"{name}: the picture without it still shows it at {list(box)}, a sleeve, a stump or a hand (red in places/still_there.png, the draft beside it). Do not go on "
                                        "with this one. Take another draft, or ask again with the other model or in other words." for name, box in boxes.items()), *from_draft.get("warnings", ())]
    if fits:
        from_draft["draft_shoulder_off_px"] = {name: off for name, (off, _) in fits.items()}
        if wrong := {name: joint for name, (off, joint) in fits.items() if off > 2*joint["radius"]}:
            around = [(x - half, y - half, x + half, y + half) for joint in wrong.values() for x, y, half in [(*(int(v) for v in joint["middle"]), max(60, round(3*joint["radius"])))]]
            show_beside(source, plate, seen_body & ~drawn_body & ~limbs, around, dest / "places" / "shoulder.png")
            from_draft["warnings"] = [*from_draft.get("warnings", ()), *(f"{name}: the picture without it lays the shoulder {fits[name][0]} px beside where your picture shows it "
                                      "(red in places/shoulder.png). Ask for a new one, and describe the shoulder as it stands."
                                      for name in wrong)]
    if gone.any():                                              # the caller's word, so no question, but the result says how much
        held_now = np.logical_or.reduce([m["rgba"][..., 3] > 0 for m in members])
        from_draft["goes_too_from_draft_px"] = int((gone & ~held_now & (np.abs(source.astype(np.int16) - plate).max(axis=2) > 1)).sum())
    if spared:
        from_draft["goes_too_kept_px"] = spared
        from_draft["warnings"] = [*from_draft.get("warnings", ()), f"goes_too: {spared} px of the boxes show the body, and they stay as your picture shows them."]
    if review:
        _write(dest / "places" / "sheet.json", sheet_note(whose, review[0]["sheet"], review))
        for row in review:
            row.pop("mask")
            row.pop("cut", None)
    if step.get("front_review"):
        show_clothes(source, plate, members, behind, dest / "places" / "clothes.png")
        _write(dest / "order.json", {"status": "review", "review": review, "unasked": [], **from_draft})
        return behind.save(dest)
    if open_numbers := [row["id"] for row in review if "answer" not in row]:
        _write(dest / "order.json", {"status": "answer needed", "review": review, "unasked": []})
        old = "These answers are for an older sheet. " if review[0].get("older_sheet") else ""
        asked = "".join(f" {row['id']}: {row['why']}." for row in review if "answer" not in row and "why" in row)
        raise ValueError(f"{old}Answer places {', '.join(open_numbers)} from {dest / 'places' / 'group.png'} (sheet {review[0]['sheet']}) in `places`.{asked}")
    gone &= ~settled
    named = np.logical_or.reduce([m["rgba"][..., 3] > 0 for m in members])
    shape, share = boxed, None
    if boxed.any():                                             # its edge runs where the two agree, and fades where they agree nowhere
        shape, share = joint_under.cut_to_agreement(source, plate, boxed, named)
        gone &= ~boxed | shape | named
    if not pixels:
        wanted = level(source, plate, named | gone).copy()
        wanted = joint_under.joined_softly(source, wanted, clean, named, drawn_body)
        if boxed.any():
            soft = shape & (share < 1)
            wanted[soft, :3] = np.rint(share[soft, None] * wanted[soft, :3] + (1 - share[soft, None]) * source[soft, :3])
        plate, behind = joint_under.paint_behind(plate, behind, wanted, ndimage.binary_dilation(named, iterations=max(3, round(max(named.shape) / 300)) + 1) | gone)
        for row in members:
            if row.get("parent") in behind.names():
                taken = np.logical_or.reduce([np.zeros_like(named), *[m["rgba"][..., 3] > 0 for m in members if m is not row]])
                row["rgba"] = joint_under.with_line(row["rgba"], source, plate, (behind.get(row["parent"]).alpha >= 128) | seen_body, ~taken)
        named = np.logical_or.reduce([named, *[m["rgba"][..., 3] > 0 for m in members]])
    plate, behind, trued = joint_under.all_true_behind(source, plate, behind, members, named | gone, armhole, figure)
    for row in members:
        if row.get("root_under") in behind.names() and row.get("parent") in behind.names():
            behind = joint_under.kept_in_front(plate, behind, row["root_under"], row["parent"], row["rgba"], source)
    held = {row["name"]: row["rgba"][..., 3] > 0 for row in members}      # as they came, before a round end takes from one of them
    rounded, turns = {}, {}
    standing, stiff, asides = {}, [], []
    assembled = []
    by_name = {row["name"]: row for row in members}
    for row in members:
        for key in ("pivot", "elbow"):
            if (point := row.get(key)) and not (0 <= point[0] < behind.width and 0 <= point[1] < behind.height):
                raise ValueError(f"{row['name']}: {key} is outside the picture.")
        name = row["name"]
        if row.get("round_root") or row.get("root_under"):
            cover = row.get("root_under") or row["parent"]
            if cover not in behind.names():
                raise ValueError(f"Round root for {row['name']!r} needs {cover!r} on P1.")
            cover_layer = behind.get(cover)
            if not cover_layer.visible or cover_layer.blend != "normal" or not cover_layer.bbox():
                raise ValueError(f"Round root for {row['name']!r} needs visible cover paint on P1.")
            row["named"] = held[row["name"]]
            children = [held[m["name"]] for m in members if m.get("parent") == row["name"]]
            whole = row["rgba"]
            cover_mask = cover_layer.alpha >= 128
            if cover != row["parent"] and row["parent"] in behind.names():
                cover_mask |= behind.get(row["parent"]).alpha >= 128
            joint = row.pop("joint", None) or joint_under.turning_point(whole[..., 3] >= 128, row["pivot"], cover_mask)
            if row.get("bend") is None and (words := joint_words(name, row["pivot"], joint)):
                asides.append(words)
            line = None
            if joint and row.get("bend") is not False:
                line = row.get("bend") or joint_under.bend_line(whole[..., 3] >= 128, joint["start"], joint["way"])
            if line:                            # nothing moves above the line, so the limb keeps all of its paint and the body needs none of it
                yy, xx = np.ogrid[:gone.shape[0], :gone.shape[1]]
                resting = sewn & ((xx - line[0][0])*joint["way"][0] + (yy - line[0][1])*joint["way"][1] <= 0)
                piece = joint_under.seam_beneath(row["rgba"], source, plate, cover_mask, sewn, armhole if figure is not None else resting,
                                                 firm=np.logical_or.reduce([behind.get(owner).alpha == 255 for owner in {cover, row["parent"]} & behind.names()]))
                if figure is not None and not pixels:
                    beyond = joint_under.back_beside(whole[..., 3] >= 128, line)[1]
                    led = joint_under.led_beneath(row["rgba"], plate, cover_mask, line, beyond)
                    fresh = (led[..., 3] > 0) & (piece[..., 3] == 0)
                    piece[fresh] = led[fresh]
                middle, half = [int(round(v)) for v in joint["middle"]], joint["radius"]
            elif joint:
                row["rgba"], piece = joint_under.part_at_joint(whole, source, cover_mask & ~held[name], joint,
                                                               held=np.logical_or.reduce(children) if children else None)
                middle, half = [int(round(v)) for v in joint["middle"]], joint["radius"]
            else:
                middle, room = joint_under.limb_centre(whole, row["pivot"])
                if row.get("round_root") == "whole":
                    row["rgba"], piece, half = joint_under.whole_root(whole, middle, cover_layer.alpha >= 128)
                else:
                    row["rgba"], half = joint_under.round_front_root(
                        whole, middle, cover_layer.alpha >= 128,
                        held=np.logical_or.reduce(children) if children else None, most=room)
                    piece = joint_under.standing_root(
                        whole, row["rgba"], middle, half, source=source, plate=plate,
                        taken=np.logical_or.reduce(list(held.values())))
                    strip, under = joint_under.shoulder_strip(row["rgba"][..., 3] > 0, middle, half, cover_layer.alpha >= 128)
                    if strip.any():
                        piece = np.zeros_like(whole) if piece is None else piece
                        piece[strip | under] = whole[strip | under]
                        row["rgba"][strip] = 0
            row["pivot"] = middle               # a round end closes a turn only about its own middle
            if row.get("bend") is None:
                row["bend"] = joint and joint_under.bend_line(whole[..., 3] >= 128, joint["start"], joint["way"])
                if not row["bend"]:
                    stiff.append(name)
            if row["bend"]:
                row["beyond"] = joint_under.back_beside(whole[..., 3] >= 128, row["bend"])[1]
            rounded[row["name"]] = half
            turns[row["name"]] = middle
            still = f"{row['name']}_root"
            if piece is not None and piece[..., 3].any():       # well inside the body nothing has to stay
                if still in reserved | set(by_name):
                    raise ValueError(f"{still!r} is the name of the shoulder paint that stays. Rename that member.")
                others = [paint for other, paint in held.items() if other != row["name"]]
                redrawn = (np.abs(source[..., :3].astype(np.int16) - plate[..., :3]).max(axis=2) > 1) & (row["rgba"][..., 3] < 128)
                redrawn &= ~ndimage.binary_dilation(row["rgba"][..., 3] >= 128, iterations=3)
                redrawn &= ~np.logical_or.reduce([np.zeros_like(redrawn), *others])
                if joint and not line:
                    row["rgba"], piece = joint_under.seen_at_rest(
                        row["rgba"], piece, source, plate, cover_mask, joint, redrawn=gone,
                        free=~np.logical_or.reduce([np.zeros_like(gone), *others]))
                if not line:
                    piece = joint_under.closed_to_body(piece, source, cover_mask & ~named, redrawn)
                if figure is not None or not line:
                    piece[(whole[..., 3] == 0) & ~cover_mask] = 0       # ground is no paint of the body
            if piece is not None and piece[..., 3].any():
                standing[row["name"]] = still
                assembled.append(dict(name=still, parent=row["parent"], piece_of=row["parent"], rgba=piece,
                                      **({"root_under": row["root_under"]} if row.get("root_under") else {})))
        if elbow := row.get("elbow"):
            forearm = None
            if row.get("forearm"):
                forearm = _map(resolve(row["forearm"])) >= 128
                if forearm.shape != source.shape[:2]:
                    raise ValueError("The forearm mask must share the picture's canvas.")
            upper, lower = joint_under.divide_front_arm(row["rgba"], row["pivot"], elbow, forearm=forearm)
            row["rgba"] = upper
            assembled.extend((row, dict(name=f"{row['name']}_forearm", parent=row["name"],
                                        pivot=elbow, rgba=lower, elbow_child=True)))
        else:
            assembled.append(row)
    path, report = save_front_group(source, plate, behind, assembled, dest, review=review, pixel_art=step.get("pixel_art"), grounded=grounded)
    report["round_root_px"] = rounded
    report["turns_at"] = turns
    report["root_stays"] = standing
    report.update({**from_draft, **({"warnings": [*report.get("warnings", ()), *from_draft["warnings"]]} if from_draft.get("warnings") else {})})
    if trued:
        report["body_side"] = trued
    for name in trued:
        drawn_all = behind.get(name).alpha >= 128
        if spots := joint_under.closed_spots(drawn_all, np.zeros_like(gone), max(source.shape[:2])*.1):
            report.setdefault("body_holes", {})[name] = spots       # mostly the ground beside an arm, sometimes cloth that the finder left out
    if asides:
        report["warnings"] = [*report.get("warnings", ()), *asides]
    if stiff:
        report["warnings"] = [*report.get("warnings", ()), f"{', '.join(stiff)}: no line to bend along could be measured, so the whole of it turns stiffly about its joint."]
    _write(dest / "order.json", report)
    return path


def joint_words(name, pivot, joint):
    """What to say of the `joint` that `joint_under.turning_point` found for `pivot`: None when it lies close by"""
    at = [round(v) for v in pivot]
    if joint is None:
        return (f"{name}: no joint was found near its pivot {at}, within the width of the limb there. It would turn stiffly about that place. "
                "Set `pivot` to the middle of the shoulder, or give the line in `bend`.")
    if joint["off"] > joint["width"]:
        return (f"{name}: the joint was found at {[round(float(v)) for v in joint['middle']]}, {round(joint['off'])} px from its pivot {at}, and the limb is only {round(joint['width'])} px wide there. "
                "Look whether that is the shoulder, else set `pivot` anew.")
    return None


def whole_figure(path, resolve, shape):
    """bool `shape`: the whole figure from the cutout `path`"""
    import numpy as np
    from PIL import Image

    try:
        with Image.open(resolve(path)) as file:
            if "A" not in file.getbands() or file.size != shape[::-1]:
                raise ValueError("figure needs the whole figure cut out of the picture, with its alpha, on the picture's canvas.")
            figure = np.asarray(file.convert("RGBA"))[..., 3] >= 128
    except FileNotFoundError:
        raise ValueError(f"figure: there is no file {path}.") from None
    if not figure.any():
        raise ValueError(f"figure: {path} is empty, nothing in it is opaque. Cut the whole figure out again, or leave figure out.")
    return figure


def outline_words(notes):
    """Sentences for the notes of `joint_under.outline_notes`"""
    says = {"left out": "are closed in by its outline but left out of it, so they go to the ground. If they are cloth, name what is missing there when you cut it out",
            "apart": "stand apart from the body and the arm, and no part takes them. A second figure or a thing does not belong in it",
            "added": "are body only because it says so, the picture without the arm shows ground there. If they are another figure or a thing, cut them off"}
    out = []
    for what, words in says.items():
        if rows := [row for row in notes if row["what"] == what]:
            more = f" and {len(rows) - 3} more" if len(rows) > 3 else ""
            out.append(f"figure: {', '.join(f'{row['px']} px at {row['at']}' for row in rows[:3])}{more} {words}. See places/figure.png.")
    return out


def show_outline(source, where, path):
    """The picture with what the outline of the figure leaves out in red and what it takes in in blue (`where`, 1 and 2)"""
    import numpy as np
    from PIL import Image

    shown = source[..., :3].copy()
    for tint, colour in ((1, (127, 0, 0)), (2, (0, 0, 127))):
        shown[where == tint] = shown[where == tint] // 2 + np.array(colour, np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(shown).save(path)


def show_beside(source, plate, red, boxes, path):
    """Picture and draft at 200 % side by side around each of `boxes` [x0, y0, x1, y1], with `red` (bool) tinted in the picture"""
    import numpy as np
    from PIL import Image

    rows, tinted = [], source[..., :3].copy()
    tinted[red] = tinted[red] // 2 + np.array((127, 0, 0), np.uint8)
    for x0, y0, x1, y1 in boxes:
        cut = np.s_[max(0, y0 - 20):y1 + 20, max(0, x0 - 20):x1 + 20]
        rows.append(np.hstack([tinted[cut], np.full((tinted[cut].shape[0], 4, 3), 255, np.uint8), plate[cut][..., :3]]))
    wide = max(row.shape[1] for row in rows)
    sheet = Image.fromarray(np.vstack([np.pad(row, ((0, 4), (0, wide - row.shape[1]), (0, 0)), constant_values=255) for row in rows]))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.resize((2*sheet.width, 2*sheet.height), Image.Resampling.NEAREST).save(path)


def opened_gaps(image, shape):
    """bool `shape`, or None: what the caller opened in the cutout `image` by its numbers, as the arm step wrote it beside it."""
    import numpy as np
    from PIL import Image

    for folder in (image.parent, image.parent.parent):
        if (file := folder / "places" / "opened.png").is_file():
            with Image.open(file) as opened:
                if opened.size == (shape[1], shape[0]):
                    return np.asarray(opened.convert("L")) >= 128
    return None


def front_places(places):
    """({ID: answer}, sheet or None) of the `places` of a front group, {"sheet": "1a2b3c4d", "ALL": "drop", "P1": "arm"}: keep and
    drop as everywhere, draft for the picture without the group, or the name of the member it goes with. "ALL": "draft" keeps detached pieces."""
    from cutout import answer_once, expand_place_key, normalize_places, split_places_sheet

    if not isinstance(places or {}, dict):
        raise ValueError("places maps each numbered place to keep, drop or a front member's name.")
    answers, sheet = split_places_sheet(places or {})
    out, ranks = {}, {}
    for key, said in answers.items():
        named = expand_place_key(key)
        try:
            (answer, *_) = normalize_places({key: said}).values()
        except ValueError:
            if not isinstance(said, str) or not said.strip() or named == [("ALL", 0)] and said != "draft":
                raise
            answer = said
        for number, rank in named:
            answer_once(out, ranks, number, rank, answer)
    return out, sheet


def review_front_paint(source, plate, members, answers, *, reserved=(), grounded=None, gone=None, number=None, shapes=None, level=None, kept=None, shade=(), cut=()):
    """Prepare shared numbered observations and apply explicit front group answers. Missing paint that is dropped is marked in
    `grounded` (bool array): it stays with what lies there behind the group. Nothing is asked in `gone` (bool array), and what is answered
    with draft is marked there. `number(offers)` gives them their lasting numbers and returns (every number given so far, those that stand
    for two places, the sign of the sheet). `shapes` takes {number: bool} of the places that `draft` can answer. `level` gives the plate in
    the tone of the picture (`joint_under.levelled`). In `kept` (bool array), the body the picture shows, nothing that is only drawn differently is asked,
    but for the places `shade` ([bool array]), `joint_under.shade_on_body`. Where `cut` ([bool array], one to each) marks a line of the clothes
    that the draft breaks, ALL does not answer the place."""
    import numpy as np
    import joint_under
    from scipy import ndimage
    import layer_matte
    from cutout_opinion import detached
    from layer_fill_shared import also_gone

    changed = np.abs(source.astype(np.int16) - plate).max(axis=2) > 1
    answered = np.zeros(changed.shape, bool)
    by_name = {row["name"]: row for row in members}
    for row in members:
        holes = layer_matte.own_holes(row["rgba"][..., 3] >= 128, source, plate) & changed
        if (opened := row.get("opened")) is not None:           # the caller has answered there, so nothing closes and nothing is asked
            clear = row["rgba"][..., 3] < 128
            ids, _ = ndimage.label(clear & ndimage.binary_fill_holes(~clear), np.ones((3, 3)))
            free = opened & clear | np.isin(ids, np.setdiff1d(ids[opened], 0))
            holes &= ~free
            answered |= free & (row["rgba"][..., 3] == 0)
        if holes.any():
            fit_front_answer(row, source, plate, holes)
    named = np.logical_or.reduce([r["rgba"][..., 3] > 0 for r in members])
    answered &= ~named
    if grounded is not None:
        # Close to a member the picture holds its line and shade there. That goes when it moves, and the draft shows.
        near = answered & (ndimage.distance_transform_edt(~named) <= max(6, round(max(named.shape) / 150)))
        grounded |= answered & changed & ~near
        if gone is not None:
            gone |= near & changed
    open_ground = ~(named | answered) if gone is None else ~(named | answered | gone)
    if gone is None:
        gone = np.zeros_like(named)
    offers = [(dict(at=p["box"], pixels=p["pixels"], kind="missing paint"), None)
              for p in also_gone(source, plate, named | answered if gone is None else named | answered | gone)]
    for row in members:
        for piece in detached(row["rgba"][..., 3]):
            offers.append((dict(at=piece["box"], pixels=piece["pixels"], kind=piece["kind"], member=row["name"]),
                           piece["mask"]))
    asked = np.zeros_like(named)
    for offer, _ in offers:
        x0, y0, x1, y1 = offer["at"]
        asked[y0:y1, x0:x1] = True
    for place in joint_under.drawn_apart(source, (level or joint_under.levelled)(source, plate, named), named, open_ground if kept is None else open_ground & ~kept):
        if (place & asked).sum() < .8*place.sum():              # there the place that is missing already takes an answer
            ys, xs = np.nonzero(place)
            offers.append((dict(at=[int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1], pixels=int(place.sum()), kind=APART), place))
    for k, place in enumerate(shade):
        ys, xs = np.nonzero(place)
        offer = dict(at=[int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1], pixels=int(place.sum()), kind=SHADE)
        if k < len(cut) and cut[k].any():
            ids, _ = ndimage.label(ndimage.binary_dilation(cut[k], iterations=4))
            y, x = ndimage.find_objects((ids == 1 + int(np.argmax(np.bincount(ids[cut[k]])[1:]))).astype(np.int8))[0]
            box = [x.start, y.start, x.stop, y.stop]
            offer.update(why=f"a line, a seam or a pattern of the clothes may break at {box}, red in places/group.png, so ALL does not answer it. Compare places/draft.png: draft where it goes on, else keep", line_at=box, cut=cut[k])
        offers.append((offer, place))
    if number:
        for offer, mask in offers:
            offer["mask"] = layer_matte.place_mask(changed & ~named if mask is None else mask, offer["at"])
    known, twice, sheet = (number or _first_numbers)([offer for offer, _ in offers])
    if shapes is not None:
        for offer, mask in offers:
            if offer["kind"] in (APART, SHADE):
                shapes[offer["id"]] = mask
            elif mask is None:                                  # what is missing there may be shade that the thing cast
                x0, y0, x1, y1 = offer["at"]
                shapes[offer["id"]] = shape = np.zeros_like(named)
                shape[y0:y1, x0:x1] = (changed & ~named)[y0:y1, x0:x1]
    answers, given = front_places(answers)
    ids = [offer["id"] for offer, _ in offers]
    for offer, _ in offers:
        offer["sheet"] = sheet
    if given and given != sheet:
        if not offers:
            raise ValueError("These answers are for an older sheet. The group has no numbered places left, so leave `places` out.")
        offers[0][0]["older_sheet"] = given
        answers = {}
    if clash := sorted(answers.keys() & twice):
        raise ValueError(f"{', '.join(clash)} stood for two places on sheets that were made at the same time. The places are now "
                         f"{', '.join(ids)} (sheet {sheet}).")
    # A place that is settled, as by a box in goes_too, needs no answer any more, and the one it had harms nothing.
    if unknown := sorted(answers.keys() - {"ALL"} - known):
        raise ValueError(f"There is no place {', '.join(unknown)}. " + (f"There are {', '.join(ids)} (sheet {sheet})." if ids else "Leave `places` out."))
    rest = answers.get("ALL")
    answers = {offer["id"]: answers.get(offer["id"], None if "why" in offer else "keep" if rest == "draft" and mask is not None and offer["kind"] not in (APART, SHADE) else rest)
               for offer, mask in offers}
    assigned = {}
    for offer, mask in offers:
        number = offer["id"]
        action = answers.get(number)
        if action is None:
            continue
        if offer["kind"] in (APART, SHADE) or action == "draft":
            if action not in ("draft", "drop", "keep") or mask is not None and offer["kind"] not in (APART, SHADE):
                raise ValueError(f"Answer {number}, {offer['kind']}, with " + ("draft or keep." if offer["kind"] == SHADE else "draft or drop." if offer["kind"] == APART else "keep or drop."))
            if action == "draft":
                x0, y0, x1, y1 = offer["at"]
                gone[y0:y1, x0:x1] |= (changed & ~named if mask is None else mask)[y0:y1, x0:x1]
        elif mask is not None:
            if action not in ("keep", "drop"):
                raise ValueError(f"Answer detached piece {number} with keep or drop.")
            if action == "drop":
                by_name[offer["member"]]["rgba"][mask] = 0
        else:
            if action not in ("keep", "drop") and action not in by_name:
                raise ValueError(f"Answer missing paint {number} with keep, drop, draft or a front member's name.")
            x0, y0, x1, y1 = offer["at"]
            at = np.s_[y0:y1, x0:x1]
            take = np.zeros_like(named)
            take[at] = changed[at] & ~named[at]
            if action == "drop":
                offer["answer"] = action
                if grounded is not None:
                    grounded |= take
                continue
            other = [claimed for who, claimed in assigned.items() if who != action]
            if other and (take & np.logical_or.reduce(other)).any():
                raise ValueError(f"Overlapping missing paint at {number} needs the same answer.")
            assigned.setdefault(action, np.zeros_like(named))
            assigned[action] |= take
        offer["answer"] = action
    for name, mask in assigned.items():
        if not mask.any():
            continue
        if name == "keep":
            name = "retained_paint"
            occupied = set(reserved) | by_name.keys()
            serial = 2
            while name in occupied:
                name = f"retained_paint_{serial}"
                serial += 1
            row = dict(name=name, rgba=np.zeros_like(source))
            members.insert(0, row)      # it stands on the body, beneath what moves over it
        else:
            row = by_name[name]
        fit_front_answer(row, source, plate, mask)
    return [offer for offer, _ in offers]


APART = "drawn differently"
SHADE = "shade on the clothes"            # of what moves, or its rim: only the caller lets the draft win there


def _first_numbers(offers):
    for number, offer in enumerate(offers, 1):
        offer["id"] = f"P{number}"
    ids = [(o["id"], o["kind"], o.get("member"), [int(v) for v in o["at"]], int(o["pixels"])) for o in offers]
    return {o["id"] for o in offers}, set(), numbers_sign("front_group", ids)


def fit_front_answer(row, source, plate, added):
    """Fit the edge of accepted source paint, with its interior held opaque."""
    import numpy as np
    from scipy import ndimage
    import layer_cleanup
    import layer_matte

    rgba = row["rgba"]
    h, w = added.shape
    y, x = np.nonzero(added)
    area = np.s_[max(0, y.min()-5):min(h, y.max()+6), max(0, x.min()-5):min(w, x.max()+6)]
    rgba, source, plate, added = (a[area] for a in (rgba, source, plate, added))
    old = rgba[..., 3].astype(np.float32) / 255
    mask = (old >= .5) | added
    band = 2
    rim = ndimage.binary_dilation(added, iterations=band) & mask
    guide = layer_matte.make_trimap(mask, band)
    guide[~mask] = 0
    # Accepted paint and the existing member anchor the solution. Give
    # only the newly exposed edges room to feather against P1.
    core = ndimage.binary_erosion(mask, iterations=1)
    guide[core] = 255
    fit = layer_matte.cpu_alpha(source, guide, mask, plate=plate)
    alpha = np.where(rim, np.maximum(old, fit), old)
    alpha[added & core] = 1
    corrected, _ = layer_cleanup.recover_foreground(source, alpha, plate=plate)
    rgba[rim] = corrected[rim]


def show_clothes(source, plate, members, behind, path):
    """What the arms lay on, member by member at 200 %: the picture, and the one without the group. The numbers at the rim are pixels
    of the picture, so that a box can be read off."""
    import numpy as np
    from PIL import Image, ImageDraw
    from scipy import ndimage

    near, tiles = max(12, round(max(source.shape) / 40)), []
    for row in members:
        if row.get("parent") not in behind.names():
            continue
        lay = ndimage.binary_dilation(row["rgba"][..., 3] >= 128, iterations=2) & (behind.get(row["parent"]).alpha >= 128)
        if not lay.any():
            continue
        ys, xs = np.nonzero(lay)
        x0, y0 = max(0, xs.min() - near), max(0, ys.min() - near)
        x1, y1 = min(lay.shape[1], xs.max() + near + 1), min(lay.shape[0], ys.max() + near + 1)
        w, h = 2 * int(x1 - x0), 2 * int(y1 - y0)
        tile = Image.new("RGB", (2 * (w + 40), h + 40), "#222222")
        draw = ImageDraw.Draw(tile)
        for k, (label, picture) in enumerate((("the picture", source), ("without the group", plate))):
            left = 40 + k * (w + 40)
            draw.text((left, 2), f"{row['name']}: {label}", fill="white")
            tile.paste(Image.fromarray(picture[y0:y1, x0:x1]).convert("RGB").resize((w, h), Image.Resampling.NEAREST), (left, 40))
            for x in range(int(-(-x0 // 50) * 50), int(x1), 50):
                draw.line((left + 2 * (x - x0), 32, left + 2 * (x - x0), 40), fill="white")
                draw.text((left + 2 * (x - x0) - 8, 19), str(x), fill="white")
            for y in range(int(-(-y0 // 50) * 50), int(y1), 50):
                draw.line((left - 8, 40 + 2 * (y - y0), left, 40 + 2 * (y - y0)), fill="white")
                draw.text((left - 36, 34 + 2 * (y - y0)), str(y), fill="white")
        tiles.append(tile)
    if tiles:
        sheet = Image.new("RGB", (sum(t.width for t in tiles), max(t.height for t in tiles)), "#222222")
        x = 0
        for tile in tiles:
            sheet.paste(tile, (x, 0))
            x += tile.width
        path.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(path)


def show_apart(source, plate, members, shapes, path, *, level=None):
    """What `drop` and `draft` give at the places `shapes` ({number: bool}), each at 200 % without the members."""
    import numpy as np
    from PIL import Image, ImageDraw
    from scipy import ndimage
    import joint_under

    held = np.logical_or.reduce([row["rgba"][..., 3] > 0 for row in members])
    bare = (level or joint_under.levelled)(source, plate, held)[..., :3]
    held = ndimage.binary_dilation(held, iterations=2)          # without the rim of the members
    near, tiles = max(16, round(max(held.shape) / 30)), []
    for number, shape in shapes.items():
        ys, xs = np.nonzero(shape)
        x0, y0, x1, y1 = max(0, xs.min() - near), max(0, ys.min() - near), min(held.shape[1], xs.max() + near + 1), min(held.shape[0], ys.max() + near + 1)
        at, size = np.s_[y0:y1, x0:x1], (2 * int(x1 - x0), 2 * int(y1 - y0))
        tile = Image.new("RGB", (max(3 * (size[0] + 6), 330), size[1] + 22), "#222222")
        for k, (label, from_plate) in enumerate((("the picture", None), ("drop: it stays", held), ("draft", held | shape))):
            view = source[at][..., :3] if from_plate is None else np.where(from_plate[at][..., None], bare[at], source[at][..., :3])
            tile.paste(Image.fromarray(view).resize(size, Image.Resampling.NEAREST), (k * (size[0] + 6), 22))
            ImageDraw.Draw(tile).text((k * (size[0] + 6) + 4, 4), f"{number} {label}", fill="white")
        tiles.append(tile)
    sheet = Image.new("RGB", (max(t.width for t in tiles), sum(t.height + 6 for t in tiles)), "#222222")
    y = 0
    for tile in tiles:
        sheet.paste(tile, (0, y))
        y += tile.height + 6
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


def show_front_review(source, plate, members, review, dest, *, shapes=None, level=None):
    """front-group.png shows where the numbered places are, places/group.png each of them at 200 % beside the group alone, and
    places/draft.png what `drop` and `draft` give at the places `shapes`. Red in group.png is a line of the clothes that `draft` may break."""
    import numpy as np
    from PIL import Image, ImageDraw
    from cutout import render_pocket_offers_sheet

    dest.mkdir(parents=True, exist_ok=True)
    group, seams = np.zeros_like(source), source.copy()
    for row in members:
        seen = row["rgba"][..., 3] > 0
        group[seen] = row["rgba"][seen]
    changed = np.abs(source.astype(np.int16) - plate).max(axis=2) > 1
    offers = []
    for place in review:
        x0, y0, x1, y1 = place["at"]
        mask = np.zeros_like(changed)
        mask[y0:y1, x0:x1] = changed[y0:y1, x0:x1]
        if place["kind"] in (APART, SHADE) and place["id"] in (shapes or {}):
            mask = shapes[place["id"]]
        offers.append({**place, "box": place["at"], "mask": mask})
        if "why" in place:                                      # the detail shows the line, not the middle of a long place
            seams[place["cut"], :3] = (255, 0, 0)
            offers[-1].update(box=place["line_at"], kind=f"{SHADE}, a line may break (red), not in ALL")
    (dest / "places").mkdir(parents=True, exist_ok=True)
    render_pocket_offers_sheet(seams, group, offers, dest / "places" / "group.png", sheet_id=review[0]["sheet"] if review else None)
    if not review:
        with Image.open(dest / "places" / "group.png") as file:
            empty = file.convert("RGB")
        ImageDraw.Draw(empty).text((4, 4), "No numbered places", fill="white", stroke_width=2, stroke_fill="black")
        empty.save(dest / "places" / "group.png")
    if shapes:
        show_apart(source, plate, members, shapes, dest / "places" / "draft.png", level=level)

    preview = Image.fromarray(source).convert("RGB")
    draw = ImageDraw.Draw(preview)
    for question in review:
        x0, y0, x1, y1 = question["at"]
        colour = "cyan" if question["kind"] == "detached piece" else "red" if "why" in question else "magenta"
        draw.rectangle((x0, y0, x1-1, y1-1), outline=colour, width=2)
        draw.text((x0+2, y0+2), question["id"], fill="white", stroke_width=2, stroke_fill="black")
    preview.save(dest / "front-group.png")


def save_front_group(source, plate, behind, members, dest, *, review=None, pixel_art=None, grounded=None):
    """Assemble and verify an accepted removal, whichever command supplied it."""
    import numpy as np
    from PIL import Image, ImageDraw
    import joint_under
    import layer_build
    import layerset

    questions = None if review is None else [r for r in review if r["kind"] == "missing paint"]
    out, report = layer_build.put_front(source, plate, behind, members, questions=questions, grounded=grounded)
    if cells := whole_cells(out, source, dest, pixel_art, names=set(report["front"]), held=behind.names()):
        report["pixel_cells"] = {k: v for k, v in cells.items() if k != "changed"}
        on = {}
        for patch in out.rest_patches():
            if (name := out.rest_patch_carrier(patch)) in report["front"]:
                on.setdefault(name, []).append(patch)
        report["corrections"] = {name: dict(layer=rows[0].name, pixels=int(sum((la.alpha > 0).sum() for la in rows)),
                                            **({"also": [la.name for la in rows[1:]]} if len(rows) > 1 else {})) for name, rows in on.items()}
    assert_rest_exact(out, source, step_name="front group", limit=0)
    path = out.save(dest)
    saved = layerset.load(path)
    report["rest"] = assert_rest_exact(saved, source, step_name="front group", limit=0)
    front_names = set(report["front"])
    front_names.update(layer.name for layer in saved.layers if saved.rest_patch_carrier(layer) in report["front"])
    front_names.update(report.get("ground_rest", ()))
    for name in front_names:
        saved.get(name).visible = False
    report["behind"] = assert_rest_exact(saved, plate, step_name="front group with members hidden", limit=0)
    for name in front_names:
        saved.get(name).visible = True

    preview = Image.fromarray(plate).convert("RGB")
    draw = ImageDraw.Draw(preview)
    shown = report["unasked"][:24]
    report["unasked_shown"] = len(shown)
    for question in shown:
        x0, y0, x1, y1 = question.get("at") or question["box"]
        draw.rectangle((x0, y0, x1-1, y1-1), outline="magenta", width=2)
        draw.text((x0+2, y0+2), question.get("id") or str(question["number"]), fill="white", stroke_width=2, stroke_fill="black")
    if len(shown) < len(report["unasked"]):
        more = len(report["unasked"]) - len(shown)
        draw.text((4, 4), f"{more} smaller places are listed in the report.",
                  fill="white", stroke_width=2, stroke_fill="black")
    if review is None:
        preview.save(dest / "front-group.png")
    else:
        report["review"] = review
        report["unasked_shown"] = len(questions)
    if posing := [m for m in members if m.get("pivot") and not m.get("elbow_child")]:
        from layer_move import Stack

        pose_dir = dest / "front-poses"
        pose_dir.mkdir(exist_ok=True)
        stack = Stack(saved)
        for row in posing:
            name = row["name"]
            names = stack.carried(name)
            alone = {n for n in names if not saved.rest_patch_carrier(saved.get(n))}
            box = joint_under._joint_crop_box(saved, saved.tree, name, carried=alone - {name})
            x0,y0,x1,y1 = box
            cut = np.s_[y0:y1,x0:x1]
            solo = Image.new("RGBA", (x1-x0,y1-y0), "magenta")
            art = joint_under.render_pose(saved, saved.tree, {}, names=alone, box=box)
            solo.alpha_composite(Image.fromarray(art))
            views = [("P0", Image.fromarray(source[cut])), ("P1 — group gone", Image.fromarray(plate[cut])),
                     ("alone", solo), *((f"{angle:+} degrees", Image.fromarray(
                         joint_under.render_pose(saved, saved.tree, {name: angle}, box=box))) for angle in (-15, 15, -40, 40))]
            w,h = (2*(x1-x0),2*(y1-y0))
            board = Image.new("RGB", (3*w, 2*(h+24)), "#222222")
            captions = ImageDraw.Draw(board)
            for j,(label,image) in enumerate(views):
                x,y = j%3*w,j//3*(h+24)
                captions.text((x+5,y+4),f"{name} {label}",fill="white")
                board.paste(image.convert("RGB").resize((w,h),Image.Resampling.NEAREST),(x,y+24))
            board.save(pose_dir / f"{name}.png")
            for angle, side in ((-15, "minus15"), (15, "plus15")):          # the whole picture, as a turn shows it
                Image.fromarray(joint_under.render_pose(saved, saved.tree, {name: angle})).save(pose_dir / f"{name}_{side}.png")
    return path, report
