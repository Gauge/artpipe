"""Source-sized selection, deterministic recoloring and change evidence."""

import json
import re


import model_profiles as profiles

EVIDENCE = {"changes.png": "image", "outside-diff.png": "image", "changes.json": "json"}


def selected(job):
    is_img2img = job["kind"] in profiles.REPAIR and profiles.repair_mode(job) == "img2img"
    return (job["kind"] == "edit" or is_img2img) and bool({"mask", "protect", "recolor"} & job.keys())


def validate(job):
    if selected(job) and job.get("cutout"):
        raise ValueError("mask preserves source alpha. Use a separate cutout step")
    if "recolor" not in job:
        return
    allowed = {"kind", "id", "seed", "input", "mask", "protect", "recolor"}
    if job["kind"] == "repair":
        allowed.add("mode")
    if job["kind"] == "edit" and job.get("engine") == "klein":
        allowed.add("engine")  # Fixed by the identity brief.
    if unknown := job.keys() - allowed:
        raise ValueError(f"CPU recolor replaces prompt and generation settings. Remove {sorted(unknown)}")
    entries = job["recolor"]
    if not isinstance(entries, list) or not entries:
        raise ValueError("recolor needs a nonempty list of named masks")
    names = set()
    for item in entries:
        if (not isinstance(item, dict) or not {"mask", "name"} <= item.keys() or
                item.keys() - {"mask", "name", "color", "palette", "preserve_luminance", "match", "shift"}):
            raise ValueError("recolor needs name, mask, color, palette, match or shift and optional preserve_luminance")
        name = item["name"]
        if not isinstance(name, str) or not name.strip() or name in names:
            raise ValueError("use distinct nonempty recolor names")
        names.add(name)
        if "shift" in item:
            d = item["shift"]
            if (item.keys() & {"color", "palette", "match", "preserve_luminance"} or not isinstance(d, list)
                    or len(d) != 3 or not all(type(v) in (int, float) and abs(v) <= 200 for v in d)):
                raise ValueError("shift is [dL, da, db], a CIELAB offset added to the selected pixels, alone")
            continue
        if "match" in item:
            ref = item["match"]
            if ("color" in item or "palette" in item or item.get("preserve_luminance") or not isinstance(ref, dict)
                    or ref.keys() != {"image", "mask"}):
                raise ValueError("match is {image, mask}: an element in another image whose colours to copy")
            continue
        if ("color" in item) == ("palette" in item):
            raise ValueError("supply one of color, palette or match")
        colors = [item["color"]] if "color" in item else item["palette"]
        if not isinstance(colors, list) or not 1 <= len(colors) <= 256 or not all(
                isinstance(c, str) and re.fullmatch("#[0-9a-fA-F]{6}", c) for c in colors):
            raise ValueError("expected 1 to 256 #rrggbb colors")
        if type(item.get("preserve_luminance", False)) is not bool:
            raise ValueError("preserve_luminance must be boolean")


def selection(job, resolve, size):
    from PIL import Image, ImageChops, ImageOps

    mask = None
    for key in ("mask", "protect"):
        if key not in job:
            continue
        with Image.open(resolve(job[key])) as image:
            values = ImageOps.exif_transpose(image).convert("L")
        if values.size != size or key == "mask" and not values.getbbox():
            raise ValueError(f"{key} must match the input, white marks the selected pixels")
        if key == "protect":
            values = ImageOps.invert(values)
        mask = ImageChops.multiply(mask, values) if mask is not None else values
    return mask


def _match(pixels, ref, resolve):
    """Copy the reference element's per-channel CIELAB mean and spread onto the selected pixels."""
    import numpy as np
    from PIL import Image
    import recolour as rc

    with Image.open(resolve(ref["image"])) as im, Image.open(resolve(ref["mask"])) as m:
        image, keep = np.asarray(im.convert("RGB")), np.asarray(m.convert("L"))
    if keep.shape != image.shape[:2] or not keep.any():
        raise ValueError("match mask must match its image and select the element")
    return rc.match_reference(pixels, image[keep > 127], space="lab", keep_shading=False)


def _shift(pixels, d):
    """Add one CIELAB (D65) offset, so the selection keeps its shading and only its colour moves."""
    import recolour as rc

    return rc.shift_colours(pixels, shift=d, space="lab")


def _colors(pixels, item):
    import recolour as rc

    palette = [item["color"]] if "color" in item else item["palette"]
    return rc.map_colours(
        pixels,
        palette,
        keep_shading=bool(item.get("preserve_luminance", False)),
        legacy_srgb_compat=True,
    )


def finish(folder, source, fresh, mask, leaf, names=()):
    """changes.png is a straight layer over source RGB. Reapply source alpha last."""
    import compose

    return compose.finish_masked_edit(folder, source, fresh, mask, leaf, names)


def keeps_source(job):
    """True when an `edit` result is returned at the input's size with the input's alpha (the `keep_source` option,
    default on). Naming a size (`width`, `height`, `size`), `cutout` or `tileable` asks for another canvas."""
    return (job["kind"] == "edit" and bool(job.get("input")) and job.get("keep_source", True)
            and not {"width", "height", "size", "cutout", "tileable"} & job.keys())


def keep_source(result, source):
    """Rewrite `result` (an engine's image) at the size of `source` with `source`'s alpha.

    The engines work on a canvas of 16-pixel multiples and return RGB, so an input of another size comes back a few
    pixels off and an RGBA cutout loses its alpha. Lanczos resamples the result to the input's size, and the input's
    alpha is put back (colour hidden under alpha 0 is the engine's, never read). Returns what changed."""
    from PIL import Image

    with Image.open(source) as image:
        src = image.convert("RGBA")
    with Image.open(result) as image:
        out = image.convert("RGB")
    changed = {}
    if out.size != src.size:
        changed["resized"] = [list(out.size), list(src.size)]
        out = out.resize(src.size, Image.LANCZOS)
    alpha = src.getchannel("A")
    if alpha.getextrema() != (255, 255):
        out.putalpha(alpha)
        changed["alpha"] = "restored"
    if changed:
        out.save(result)
    return changed


def recolor(job, dest, resolve):
    from PIL import Image, ImageChops, ImageOps

    with Image.open(resolve(job["input"])) as image:
        source = ImageOps.exif_transpose(image).convert("RGBA")
    clip = selection(job, resolve, source.size)
    delta = paint(source, [(item, selection(item, resolve, source.size)) for item in job["recolor"]], resolve)
    mask = delta.getchannel("A")
    if clip is not None:
        mask = ImageChops.multiply(mask, clip)
    leaf = "edited.png" if job["kind"] == "edit" else "retouched.png"
    return finish(dest, source, delta, mask, leaf, [item["name"] for item in job["recolor"]])


def paint(source, entries, resolve=None):
    """The recolour layer: each (item, coverage) in order, later over earlier. Gray coverage blends."""
    import recolour as rc

    return rc.paint_layers(source, entries, resolve=resolve)
