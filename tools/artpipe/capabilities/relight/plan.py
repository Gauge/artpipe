"""Plan-time checks for `relight`."""
import relight

LIGHT = {"direction?": "num[3]", "position?": "num[3]", "colour?": ("str", "num[3]"), "intensity?": "num", "radius?": "num",
         "specular?": "num", "shininess?": "num", "shadow?": ("bool", "num"), "softness?": "num", "bands?": "int", "layers?": ["str"]}
EMIT = {"mask?": "str", "layer?": "str", "colour?": ("str", "num[3]"), "intensity?": "num", "glow?": "num",
        "glow_strength?": "num", "light?": "num", "light_radius?": "num"}
UNLIT = {"mask?": "str", "layer?": "str", "area?": "str", "intensity?": "num"}
NESTED = {"lights": [LIGHT], "emissive": [EMIT], "unlit": [UNLIT]}
CONDITIONS = {
    "lights": "Each light has direction (toward the light) or position ([x, y] in canvas pixels, z toward the viewer).",
    "emissive": "Each entry has a mask file, a layer name, or both; without colour it emits the picture's own colours.",
    "unlit": "Each entry has a mask file, a layer name or area distance (the far end of a scene, such as sky).",
    "maps": "albedo, normal and depth apply to an image or layerset input; a flat-lit folder brings its own.",
}


DRAW_MIB = 7700      # peak on a card with 8 GB, three drawings of 1024 x 1024
COMPUTE_MIB = 1500


class FlatLitInput(dict):
    """The validated input already includes depth maps. Re-evaluate when reading the job again."""


def classify(step, prior, resolve):
    source = step["input"]
    if any(s["kind"] == "light_split" and source in ("@" + s["id"], "@" + s["id"] + "/flatlit.json") for s in prior):
        return FlatLitInput(step)
    if not isinstance(source, str) or source.startswith(("@", "$")):
        return step
    resolved = resolve(source)
    if not resolved.exists():
        return step
    if relight.input_kind(resolved)[0] == "flatlit":
        return FlatLitInput(step)
    return step


def needs_depth(step):
    return not isinstance(step, FlatLitInput) and not step.get("depth") and step.get("shape", "auto") in ("auto", "depth")


def plan_notes(step):
    notes = []
    if needs_depth(step) and step.get("shape", "auto") == "auto":
        notes.append("Auto estimates depth only for an opaque picture, so it requires the depth model in advance. "
                     "Set shape=bevel for a cutout or shape=flat for a flat surface to skip depth estimation.")
    if draws(step):
        eng = step.get("edit_engine") or "klein"
        samp = {k: step[k] for k in ("steps", "sampler", "scheduler", "cfg") if step.get(k) is not None}
        notes.append(f"Redraw runs on edit_engine={eng}" + (f" with {samp}" if samp else " (override with edit_engine, steps, sampler, scheduler, cfg)") + ".")
    return notes


def draws(step):
    return step.get("engine", "computed") == "redraw"


def vram_mib(step):
    if draws(step):
        return DRAW_MIB
    return COMPUTE_MIB if needs_depth(step) else 0


def seconds(step):
    """(low, high) of the whole step. The drawing took 62 to 70 s with an estimated depth on a card with 8 GB, loads
    included, and 26 s of it are the drawing itself."""
    return (45, 90) if draws(step) else (4, 45)


def licence(step):
    if not draws(step):
        return {}
    from relight_redraw import LICENCE
    return {"redraw": {"engine": step.get("edit_engine") or "klein", **LICENCE}}


def needs(step):
    return {"group": f"comfy/{step.get('edit_engine') or 'klein'}", "nodes": ["LoadImage", "SaveImage", "VAEDecode"]} if draws(step) else {}


def weights(step, locks):
    import model_profiles
    eng = step.get("edit_engine") or "klein"
    return model_profiles.weight_rows({eng: model_profiles.load(eng)}, locks) if draws(step) else []


def preflight(step):
    """The graph of the drawing."""
    if not draws(step):
        return None
    import visual

    eng = step.get("edit_engine") or "klein"
    samp = {k: step[k] for k in ("steps", "sampler", "scheduler", "cfg") if step.get(k) is not None}
    return visual.visual({"kind": "edit", "engine": eng, "input": "given.png", "references": ["guide.png"], "_guide": True,
                          "prompt": "light", "seed": step.get("seed", 17), "width": 1024, "height": 1024, **samp}, None, lambda p: p, lambda g: g)


def outputs(step):
    return {"computed.png": {"type": "image", "deliver": True}} if draws(step) else {}


def validate(step):
    relight.validate(step.get("lights") or [], step.get("ambient"), step.get("emissive"), step.get("unlit"))
    for key in ("no_cast", "no_catch"):
        names = step.get(key)
        if names is not None and not (isinstance(names, list) and all(isinstance(n, str) and n for n in names)):
            raise ValueError(f"{key} is a list of layer names")
    if step.get("shape", "auto") not in relight.SHAPES:
        raise ValueError(f"shape must be one of {relight.SHAPES}")


def inputs(step):
    """Mask files of emissive and unlit areas are inputs too."""
    for option in ("emissive", "unlit"):
        rows = step.get(option)
        for row in rows if isinstance(rows, list) else ():
            if isinstance(row, dict) and isinstance(row.get("mask"), str):
                yield row, "mask", f"{option}_masks"


def route():
    return {"required": ["input", "lights"]}
