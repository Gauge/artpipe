"""What an edit takes on the card and in main memory by the size of its result and the number of its references.

An edit model works on the result and on every reference at once, so the reference counts like more picture. `load` adds both up in
megapixels. The readings are cold peaks of whole runs on the queue, the highest one at each load. An estimate never falls when the
load grows. Past the last reading it grows by GROWTH_MIB per megapixel and says that nobody measured that size.

Main memory does not follow the size: at every size read the server held 9.8 GB for the 4B models and 26 GB for klein-9b, which is
their weights. So its figure stays the one from the weights."""

MEGAPIXEL = 1024 * 1024
OWN_REFERENCE = 1.0     # megapixels at which a reference of another shape is encoded (visual.py)
GROWTH_MIB = 500        # per megapixel of load: what the working memory of klein-9b grew by from 2 to 8, 1.0 to 3.8 GB

CARD_GIB = 16   # nobody read a smaller card
# model: ((load, MiB of GPU memory), ...) from a 16 GiB card. There ComfyUI moves weights out to make room, so the peak hardly grows.
# On a free 24 GiB card it keeps the weights instead: at load 2.0 qwenedit took 23342 MiB and klein-9b 22890. That is what they fill, not
# what they need, so the rows stay. After one run the doctor uses the reading of the card at hand.
PEAKS = {
    "klein": ((2.5, 11622), (4.5, 11728)),
    "klein-base-4b": ((2.6, 12098), (8.0, 12544)),
    "klein-9b": ((10.0, 13775),),
    "qwenedit": ((2.0, 13342),),
    "flux3-klein": ((2.0, 19364),),     # from a 24 GiB card, which keeps everything loaded
}
# the denoiser file by which a graph names its model
FILES = {
    "flux-2-klein-4b-fp8.safetensors": "klein",
    "flux-2-klein-base-4b-fp8.safetensors": "klein-base-4b",
    "flux-2-klein-9b.safetensors": "klein-9b",
    "qwen_image_edit_2511_int8_convrot.safetensors": "qwenedit",
    "flux3-image-klein-bf16.safetensors": "flux3-klein",
}


def shape(step):
    """(width, height, references on the grid of the result, other references) of a whole-picture edit, or None for other work."""
    import model_profiles as profiles
    import visual
    from contract import generates_skeleton
    from paths import code_root, contained

    if step.get("kind") != "edit" or step.keys() & {"recolor", "transform", "repose", "canvas", "cleanup", "crop_context"}:
        return None
    source, given = None, step.get("input")
    if given and not str(given).startswith("@"):
        try:
            source = visual.edit_source_size(contained(code_root, str(given)), planning=True)
        except (ImportError, OSError, ValueError):
            source = None       # a host without the image library plans too
    try:
        width, height = profiles.canvas_size(step, profiles.capped_canvas(source) if source else profiles.UNKNOWN_EDIT)
    except (TypeError, ValueError):
        return None
    return width, height, bool(given) + bool(generates_skeleton(step)), len(step.get("references") or ())


def graph_shape(graph):
    """(model, `shape`) of a graph that looks at references, or None. Several passes over the same reference count it once."""
    def source(node, field):
        link = (node or {}).get("inputs", {}).get(field)
        return graph.get(link[0]) if isinstance(link, list) else None

    model = next((FILES[n["inputs"]["unet_name"]] for n in graph.values() if n["inputs"].get("unet_name") in FILES), None)
    sizes = [(n["inputs"].get("width"), n["inputs"].get("height")) for n in graph.values()
             if n.get("class_type", "").startswith("Empty") and "Latent" in n.get("class_type", "")]
    sizes = [size for size in sizes if all(type(side) is int for side in size)]
    latents = {n["inputs"]["latent"][0] for n in graph.values()
               if n.get("class_type") == "ReferenceLatent" and isinstance(n["inputs"].get("latent"), list)}
    if not model or not sizes or not latents:
        return None
    size = max(sizes, key=lambda side: side[0] * side[1])
    same = sum((scale := source(graph.get(key), "pixels")) is not None
               and (scale["inputs"].get("width"), scale["inputs"].get("height")) == size for key in latents)
    return model, (*size, same, len(latents) - same)


def load(width, height, same, other):
    """Megapixels the model holds at once: the result, the references on its grid, and the others at a size of their own."""
    return width * height / MEGAPIXEL * (1 + same) + OWN_REFERENCE * other


def _at(rows, amount):
    """(MiB, whether a reading covers it): the highest reading up to the first one that is at least as large."""
    most = 0
    for at, mib in rows:
        most = max(most, mib)
        if amount <= at * 1.05:
            return most, True
    return most + round(GROWTH_MIB * (amount - rows[-1][0])), False


def need(model, size, total_mib=None):
    """{vram_mib, measured, note, fits} for an edit of this `shape` on this card, or None for a model or card without any reading."""
    rows = PEAKS.get(model)
    if not rows or total_mib and round(total_mib / 1024) < CARD_GIB:
        return None
    width, height, same, other = size
    vram, measured = _at(rows, load(*size))
    result = {"vram_mib": vram, "measured": measured}
    if not measured:
        what = f"{width}x{height}" + (f" with {same + other} pictures to look at" if same + other > 1 else "")
        result["note"] = f"no measurement for {what}: {vram} MiB of GPU memory are an estimate from smaller runs"
        if total_mib and vram > total_mib:
            for percent in range(99, 9, -1):        # the largest size of the same shape that stays within the card
                w, h = (max(64, round(side * percent / 1600) * 16) for side in (width, height))
                if _at(rows, load(w, h, same, other))[0] <= total_mib:
                    result["fits"] = w, h
                    result["note"] += f". {w}x{h} fits this card"
                    break
    return result


def of(step, model, total_mib=None):
    """`need` for a step of a job, or None when this is no whole-picture edit of a model with readings."""
    size = shape(step)
    return need(model, size, total_mib) if size else None


def supplied(step, total_mib=None):
    """`need` for a step that brings its own graph."""
    import json
    from paths import code_root, contained

    try:
        found = graph_shape(json.loads(contained(code_root, str(step["graph"])).read_text(encoding="utf-8")))
    except (KeyError, OSError, ValueError, AttributeError, TypeError):
        return None
    return need(*found, total_mib) if found else None
