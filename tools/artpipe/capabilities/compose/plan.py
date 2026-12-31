"""Stdlib planning and input-binding hooks for the compose building block."""

from pathlib import Path

import compose


def _is_ora_input(step):
    """Unpack needs OpenRaster after any slot or reference is resolved."""
    source = step.get("input")
    if not isinstance(source, (str, Path)):
        return False
    source = str(source)
    return source.startswith(("$", "@")) or Path(source).suffix.lower() == ".ora"


def inputs(step):
    """Yield path locations inside layers[] so @step chaining and $slot bindings resolve."""
    layers = step.get("layers")
    if not isinstance(layers, list):
        return
    for idx, entry in enumerate(layers):
        if isinstance(entry, str):
            yield layers, idx, "images"
        elif isinstance(entry, dict):
            for key in ("image", "input"):
                if key in entry and isinstance(entry[key], str):
                    yield entry, key, "images"
            for key in ("mask", "protect"):
                if key in entry and isinstance(entry[key], str):
                    yield entry, key, "masks"


def validate(step):
    has_input = "input" in step and step["input"] is not None
    has_layers = step.get("layers") is not None
    if not has_input and not has_layers:
        raise ValueError("compose requires layers (or input pointing to .ora / layout.json)")
    if step.get("unpack") and (not has_input or not _is_ora_input(step)):
        raise ValueError("unpack requires input pointing to an .ora file")

    bits_opt = step.get("bits", "auto")
    bits = "auto" if bits_opt == "auto" else int(bits_opt)
    compose.validate_options(
        size=step.get("size"),
        space=step.get("space", "srgb"),
        alpha=step.get("alpha", "straight"),
        output_alpha=step.get("output_alpha", "straight"),
        background=step.get("background", "transparent"),
        bits=bits,
        keep_base_alpha=step.get("keep_base_alpha", False),
    )

    if has_layers:
        layers = step["layers"]
        if not isinstance(layers, list) or not layers:
            raise ValueError("layers must be a nonempty list")
        n_imgs = len(step.get("images", []) or [])
        n_masks = len(step.get("masks", []) or [])
        for i, raw in enumerate(layers):
            if isinstance(raw, dict):
                # Resolve integer index checks against images[] / masks[] before normalizing.
                img_ref = raw.get("image", raw.get("input"))
                if type(img_ref) is int:
                    if not (0 <= img_ref < n_imgs):
                        raise ValueError(f"layers[{i}].image index {img_ref} out of range for images (len {n_imgs})")
                elif not isinstance(img_ref, str):
                    raise ValueError(f"layers[{i}].image must be a path string or integer index into images")
                for mkey in ("mask", "protect"):
                    if mkey in raw and raw[mkey] is not None:
                        if type(raw[mkey]) is int:
                            if not (0 <= raw[mkey] < n_masks):
                                raise ValueError(f"layers[{i}].{mkey} index {raw[mkey]} out of range for masks (len {n_masks})")
                        elif not isinstance(raw[mkey], str):
                            raise ValueError(f"layers[{i}].{mkey} must be a path string or integer index into masks")
            elif not isinstance(raw, str):
                raise ValueError(f"layers[{i}] must be a path string or layer object")
        compose.validate_layers(layers)


def input_types(step, field, role):
    if field == "input" and role == "input" and step.get("unpack"):
        return {"ora"}


def outputs(step):
    extra = {}
    if step.get("resplit"):
        extra["contributions"] = {"type": "directory", "deliver": True}
    if step.get("unpack") and _is_ora_input(step):
        extra["layers"] = {"type": "directory", "deliver": True}
        extra["roundtrip.json"] = {"type": "metadata", "deliver": True}
    return extra


def route():
    return {"required": ["layers"]}


def cache_bypass(step):
    return "Composition can read files beside a layout, and its OpenRaster output uses the step name."
