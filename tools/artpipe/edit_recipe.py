"""The measured recipe for a masked edit (the edit block: docs/dev/blocks/edit.md).

One copy of the recipe. The edit block bench renders with these wordings and this context, `./art describe edit`
reports the defaults, and `visual.visual()` applies them to an `edit` step. A caller overrides either per step:
`crop_context` for the context (`null` draws the whole canvas), `prompt` for the whole wording and
`prompt_recipe.style` for the wording alone. `contract` validates and lists outputs on `apply(step)`, so planning
sees the same step the renderer draws.
The engine the recipe belongs to is never copied here: `measured_engine` reads, on every call, the engine an `edit`
step resolves to when it names none, so a moved family default moves the recipe with it. `model_profiles` loads
lazily, so importing this module still needs only the standard library: planning and `./art describe` need no
renderer.
"""
from contextlib import contextmanager
from contextvars import ContextVar

CROP_CONTEXT = 0.25  # fraction of the region's larger side drawn as context around it
INSTRUCTIONS = ("recolour", "background", "material")
STYLES = ("strict", "keep", "plain")
DEFAULT_STYLE = "strict"

# Each wording over the slots an instruction names: {source} the colour being replaced, {colour} the colour asked for.
# {plain} is that instruction's plain wording, so every sentence is written once. For `material`, {source} is the thing
# that gets the new surface: "change it to bone" makes the model draw bones and drips on it, "a surface that looks like
# bone" keeps the thing whole.
TEMPLATES = {
    "recolour": {
        "plain": "Change the {source} parts of the image to {colour}.",
        "keep": "{plain} Keep everything else exactly the same.",
        "strict": ("{plain} Recolour every {source} area completely and evenly, so no {source} is left. "
                   "Keep everything else exactly the same."),
    },
    "background": {
        "plain": "Replace the background with a flat solid {colour} colour.",
        "keep": "{plain} Keep the subject in the foreground exactly the same.",
        "strict": ("Replace the entire background with one perfectly flat solid {colour} colour: a uniform fill with "
                   "no texture, no gradient, no brush strokes and no shadows. "
                   "Keep the subject in the foreground exactly the same."),
    },
    "material": {
        "plain": ("Repaint the {source}: all of its parts, large and small, get the same {colour} surface that looks "
                  "like {material}."),
        "keep": "{plain} Keep everything else exactly the same.",
        "strict": ("{plain} Keep the exact shape, every part, all edges, the lighting and the background as they are. "
                   "Add nothing."),
    },
}
SLOTS = ("source", "colour", "material")
SLOT_DEFAULTS = {"material": {"source": "main object"}}  # what an instruction uses for a slot the caller leaves out

RECIPE_KEYS = ("instruction", *SLOTS, "style")
REGIONS = ("mask", "box", "element")  # a step option naming a region: `repaint.wanted` crops on these
ANOTHER_CANVAS = ("width", "height", "size", "cutout", "tileable")  # the step asks for another canvas
CROP_BLOCKED = ("regions", "pose", "keypoints", "tile_size")  # `repaint.validate_crop_options` rejects these with a crop
CPU_EDITS = ("recolor", "transform", "repose", "canvas", "cleanup", "hand_repair")
UNMASKED_WARNING = (
    "Running edit without a mask generates the whole picture anew (about 1 % right on the first try, vs 90 % with a mask). "
    "For adding, replacing or removing a thing set keep_unchanged: true to paste only the detected change "
    "and leave the rest exact (a shadow or reflection can remain after removal), or supply mask (segment makes one) or protect. The kind repaint also takes a box or element."
)


_JOINED = ContextVar("edit_recipe_joined", default=False)


@contextmanager
def joined():
    """The drafts of another step: that step takes what it needs of them, so the advice to use a mask is not for them."""
    token = _JOINED.set(True)
    try:
        yield
    finally:
        _JOINED.reset(token)


def unmasked_warning(job):
    """Warn when a generative `edit` step has neither mask, protect, nor keep_unchanged, without blocking it."""
    if job.get("kind") != "edit" or _JOINED.get():
        return None
    if set(CPU_EDITS) & job.keys():
        return None
    if job.get("mask") or job.get("protect") or job.get("keep_unchanged"):
        return None
    return UNMASKED_WARNING

def crop_default(job=None):
    """The crop default as data: the value `apply` fills, the step shape it fills it on, the null that turns it off
    and how a step overrides it. `masked()` decides from this same `when`, so `./art describe edit` cannot report a
    condition the recipe lacks. The engine is the one `job` resolves to when it names none; without a job it is the
    engine of an `edit` step that names none (the family default)."""
    step = job if job is not None and job.get("kind") == "edit" else {"kind": "edit"}
    return {
        "value": CROP_CONTEXT,
        "when": {"kind": "edit", "engine": measured_engine(step), "region_one_of": list(REGIONS), "batch_size": 1,
                 "keys_absent": {"crop blocked": list(CROP_BLOCKED), "another canvas": list(ANOTHER_CANVAS),
                                 "cpu edit": list(CPU_EDITS), "whole picture": ["keep_unchanged"]}},
        "null": "no crop",
        "override": "a crop_context on the step wins",
    }


def prompt(instruction, style=DEFAULT_STYLE, **slots):
    """The wording for one instruction: `style` names strict, keep or plain, and the slots fill it."""
    if style not in STYLES:
        raise ValueError(f"style is one of {', '.join(STYLES)}")
    if instruction not in TEMPLATES:
        raise ValueError(f"instruction is one of {', '.join(INSTRUCTIONS)}")
    slots = {**SLOT_DEFAULTS.get(instruction, {}), **slots}
    try:
        words = {"plain": TEMPLATES[instruction]["plain"].format(**slots), **slots}
        return TEMPLATES[instruction][style].format(**words)
    except KeyError as exc:
        raise ValueError(f"the {style} wording of {instruction} needs {exc.args[0].strip('{')}") from None


def wording(recipe):
    """The prompt a `prompt_recipe` names, at its own style or the default."""
    return prompt(recipe.get("instruction"), recipe.get("style", DEFAULT_STYLE),
                  **{key: recipe[key] for key in SLOTS if key in recipe})


def measured_engine(job):
    """The engine the recipe was measured on: the engine the step resolves to when it names none, which is the first
    engine of its family (`model_profiles.default_engine`, read per call). `None` when the step is a CPU edit."""
    import model_profiles as profiles  # lazy: this module imports only the standard library on its own
    return profiles.default_engine(job)


def masked(job):
    """True when the step is a masked edit of the measured engine: an instruction edit on a region, cropped legally,
    with no CPU edit and no other canvas asked for. A caller's own `crop_context` is never touched."""
    if job.get("kind") != "edit":
        return False
    when = crop_default(job)["when"]
    if job.get("engine", when["engine"]) != when["engine"]:
        return False
    if not any(job.get(key) for key in when["region_one_of"]):
        return False
    given = job.keys() - (set() if job.get("keep_unchanged") else {"keep_unchanged"})
    if set().union(*when["keys_absent"].values()) & given:
        return False
    return job.get("batch_size", 1) == when["batch_size"]


def validate(job):
    """Check the step's `prompt_recipe`: an instruction, its slots and a wording name."""
    recipe = job.get("prompt_recipe")
    if recipe is None:
        return
    if not isinstance(recipe, dict) or set(recipe) - set(RECIPE_KEYS):
        raise ValueError(f"prompt_recipe takes {', '.join(RECIPE_KEYS)}")
    if "instruction" not in recipe:
        raise ValueError(f"prompt_recipe needs an instruction: {', '.join(INSTRUCTIONS)}")
    for key in SLOTS:
        if key in recipe and (not isinstance(recipe[key], str) or not recipe[key].strip()):
            raise ValueError(f"prompt_recipe {key} is a {'material' if key == 'material' else 'colour'} name")
    wording(recipe)


def apply(job):
    """The step with the recipe defaults filled: the wording its `prompt_recipe` names and the measured context for a
    masked edit. A `prompt` or `crop_context` on the step wins, `"crop_context": null` turns the crop off, and no other
    default changes (`keep_source` included)."""
    out = dict(job)
    if job.get("kind") == "edit" and "crop_context" in job and job["crop_context"] is None:
        del out["crop_context"]
        return _with_wording(out)
    if "crop_context" not in out and masked(job):
        out["crop_context"] = CROP_CONTEXT
    return _with_wording(out)


def _with_wording(out):
    recipe = out.get("prompt_recipe")
    if recipe and not out.get("prompt"):
        out["prompt"] = wording(recipe)
    return out
