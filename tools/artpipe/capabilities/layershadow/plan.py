from pathlib import Path

_IMAGE_SUFFIXES = frozenset({
    ".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp", ".exr", ".hdr", ".gif", ".avif", ".tga",
})


def is_neighbour_path(value):
    """Whether a neighbours entry names an image path/@ref/$slot rather than a part name in elements."""
    return isinstance(value, str) and bool(value.strip()) and (
        value.startswith(("@", "$")) or "/" in value or "\\" in value
        or Path(value).suffix.lower() in _IMAGE_SUFFIXES
    )


def inputs(step):
    """Yield image path locations inside neighbours (single path or list of paths) so @refs and $slots resolve."""
    nb = step.get("neighbours")
    if isinstance(nb, str):
        if is_neighbour_path(nb):
            yield step, "neighbours", "exclude_mask"
    elif isinstance(nb, list):
        for idx, item in enumerate(nb):
            if is_neighbour_path(item):
                yield nb, idx, "exclude_mask"


def outputs(step):
    """Conditional diagnostic/intermediate images are optional so runs never fail when they are not written."""
    return {
        # measure_only joins nothing, so there is no draft
        "matched_draft.png": None if step.get("measure_only") else {"type": "image", "deliver": True, "optional": True},
        "join_weight.png": {"type": "image", "deliver": False, "optional": True},
        "plain_matte.png": {"type": "image", "deliver": False, "optional": True},
        "touching_outline.png": {"type": "image", "deliver": False, "optional": True},
    }


def needs_sam(step):
    if step.get("engine") == "quarter_sam3":
        return not step.get("dense_precipitation")
    if step.get("engine") == "joined_edit" and step.get("exclude_words"):
        return True
    return (step.get("effect", "shadow") == "shadow" and step.get("engine", "auto") in ("auto", "sam3")
            and not step.get("proposal"))


def needs_plain_cutout(step):
    return step.get("engine") == "joined_edit" and bool(step.get("plain_plate")) and not step.get("plain_matte")


def may_draw(step):
    """Whether the step's settings let SDXL draw the ground under the removed shadow. `auto` keeps off the card when the
    caller chose a finder that does."""
    ground = step.get("ground", "auto")
    if step.get("effect", "shadow") != "shadow" or step.get("clean_plate") or ground == "rebuild":
        return False
    if ground == "redraw":
        return True
    return step.get("engine", "auto") not in ("cpu", "support")


def left_out(step):
    """Why the drawing of the ground is left out although the settings allow it, or None."""
    import repaint

    unet = repaint.INPAINT_UNET["sdxl"]
    if step.get("ground") == "redraw" or not may_draw(step) or repaint._installed_unet(unet):
        return None
    import ways

    return ways.left_out({"kind": "layershadow", **step}, "The SDXL inpainting model", "the ground under a shadow is not generated again where its "
                         "outline still shows; ground=rebuild chooses this", f"put {unet} into models/diffusion_models, "
                         "source in docs/artpipe/LICENSES.md")


def plan_notes(step):
    return [note] if (note := left_out(step)) else []


def draws(step):
    """Whether SDXL may draw in this run."""
    return may_draw(step) and left_out(step) is None


DRAW_MIB = 7500      # measured: 7010 to 7115 MiB while SDXL draws, 7476 at the most at the end of a drawing


def vram_mib(step):
    """The finder, plain-ground cutout, and drawing follow each other, so the largest one counts."""
    from segment import SAM3_VRAM_MIB

    need = DRAW_MIB if draws(step) else SAM3_VRAM_MIB if needs_sam(step) else 0
    if needs_plain_cutout(step):
        import cutout
        need = max(need, cutout.vram_need("pixelmatte", "feynobg"))
    return need


def ram_mib(step):
    from segment import SAM3_RAM_MIB

    return SAM3_RAM_MIB if needs_sam(step) else 8192


def seconds(step):
    """(low, high) of the whole step on a card with 8 GB, loads included. Finder and measuring took 60 to 75 s, one drawing
    20 to 81 s more, and a drawing with an object in it is made twice. `auto` may find that none is needed."""
    low, high = (60, 75) if needs_sam(step) else (1, 45)
    if needs_plain_cutout(step):
        low, high = low + 10, high + 95
    if draws(step):
        low, high = low + (20 if step.get("ground") == "redraw" else 0), high + 2 * 81
    return low, high


def option_error(name, value):
    if name == "engine" and value in ("whole_edit", "white_edit"):
        return (f"layershadow engine={value} was removed. Use engine=joined_edit with plain_plate for a "
                "movable shadow or engine=difference with an aligned clean_plate for in-place separation.")
    return None


def require_plain_plate(step):
    roles = step.get("effects") or [step.get("effect", "shadow")]
    if "shadow" in roles and not step.get("plain_plate"):
        raise ValueError("joined_edit needs plain_plate for a movable shadow. "
                         "Use engine=difference with an aligned clean_plate for in-place separation.")


def validate(step):
    if step.get("engine") == "quarter_sam3" and step.get("effect") != "falling":
        raise ValueError("quarter_sam3 requires effect=falling")
    quarters = [step.get(f"quarter_{pos}") for pos in ("tl", "tr", "bl", "br")]
    if any(quarters) and (not all(quarters) or step.get("effect") != "falling"):
        raise ValueError("quarter masks require all four enlarged SAM masks and effect=falling")
    if step.get("engine") == "repose_still":
        if not all(step.get(k) for k in ("clean_plate", "caster_matte")):
            raise ValueError("repose_still requires clean_plate (the generated still) and caster_matte")
        shift = step.get("moved_shift")
        if shift is not None and (not isinstance(shift, list) or len(shift) != 2):
            raise ValueError("moved_shift must be [dx, dy]")
        return
    rc = step.get("removed_caster")
    if isinstance(rc, list) and (not rc or any(not isinstance(n, str) or not n.strip() for n in rc)):
        raise ValueError("removed_caster must be a part name or non-empty list of part names")
    nb = step.get("neighbours")
    if nb is not None:
        items = [nb] if isinstance(nb, str) else nb
        if not isinstance(items, list) or not items or any(not isinstance(n, str) or not n.strip() for n in items):
            raise ValueError("neighbours must be an image path, a part name, or a non-empty list of them")
        if any(not is_neighbour_path(n) for n in items) and not step.get("elements"):
            raise ValueError("neighbours naming parts requires elements")
    if step.get("engine") == "joined_edit":
        if (step.get("effects") or [step.get("effect")]) == ["reflection"] and step.get("reflection_scope") == "scene":
            return
        if not all(step.get(k) for k in ("clean_plate", "elements", "removed_caster")):
            raise ValueError("joined_edit requires clean_plate, elements and removed_caster")
        valid_roles = ("shadow", "reflection", "glow")
        req_roles = step.get("effects")
        if req_roles is not None:
            if not isinstance(req_roles, list) or not req_roles or any(r not in valid_roles for r in req_roles):
                raise ValueError("effects must be a non-empty list of shadow, reflection or glow for joined_edit")
        elif step.get("effect", "shadow") not in valid_roles:
            raise ValueError("joined_edit builds a new shadow, reflection or glow stack; clean.png is the empty ground")
        if step.get("layerset") or step.get("mode") == "remove":
            raise ValueError("joined_edit builds a new shadow, reflection or glow stack; clean.png is the empty ground")
        if not step.get("caster_matte"):
            raise ValueError("joined_edit needs caster_matte")
        require_plain_plate(step)
        if step.get("exclude_boxes") is not None:
            boxes = step["exclude_boxes"]
            if not isinstance(boxes, list) or any(not isinstance(b, list) or len(b) != 4 for b in boxes):
                raise ValueError("exclude_boxes must be a list of [x0, y0, x1, y1]")
        if step.get("exclude_words") is not None:
            words = step["exclude_words"]
            if not isinstance(words, list) or any(not isinstance(w, str) or not w.strip() for w in words):
                raise ValueError("exclude_words must be a list of non-empty strings")
        if step.get("picture") is not None:
            pic = step["picture"]
            if not isinstance(pic, list) or len(pic) != 4 or pic[2] <= pic[0] or pic[3] <= pic[1]:
                raise ValueError("picture must be [x0, y0, x1, y1] with x1 > x0 and y1 > y0")
        if step.get("extend_pad") is not None:
            pad = step["extend_pad"]
            if not isinstance(pad, list) or len(pad) != 4 or any(int(v) < 0 for v in pad):
                raise ValueError("extend_pad must be [left, top, right, bottom] non-negative pixels")
        if step.get("extend_shadow_px") is not None and int(step["extend_shadow_px"]) < 0:
            raise ValueError("extend_shadow_px must be non-negative")
        return
    if step.get("effect") == "glow":
        raise ValueError("glow needs joined_edit and a whole removal draft")
    if step.get("effect") == "reflection" and not step.get("clean_plate"):
        raise ValueError("reflection requires an aligned clean_plate")
    if step.get("ground") == "redraw" and step.get("clean_plate"):
        raise ValueError("clean_plate already gives the ground: leave ground=redraw out")
    if not step.get("clean_plate") and step.get("engine") == "difference":
        raise ValueError("difference requires an aligned clean_plate")
    if step.get("removed_caster") is not None:
        if step.get("effect", "shadow") != "reflection" and (
            step.get("effect", "shadow") != "shadow" or step.get("engine") != "difference"
        ):
            raise ValueError("removed_caster requires reflection or shadow separation with engine=difference")
        if not step.get("elements") and not step.get("layerset"):
            raise ValueError("removed_caster requires a caster mask in elements or a layerset")


def licence(step):
    from layer_steps import LICENCES

    rows = {}
    if needs_sam(step):
        rows["shadow"] = {"engine": "sam3", **LICENCES["find"]["sam3"]}
    if draws(step):
        from layer_fill_model import LICENCE

        rows["ground"] = {"engine": "sdxl", "fallback": "rebuild", **LICENCE["sdxl"]}
    return rows


def weights(step, locks):
    """With ground=auto the drawing is optional and `plan_notes` says when it is left out."""
    import model_profiles

    found = [row for row in locks if row["group"] == "sam3"] if needs_sam(step) else []
    if step.get("ground") == "redraw":
        found += model_profiles.weight_rows({"sdxl": model_profiles.load("sdxl")}, locks)
    return found


def needs(step):
    found = {"cacheable": False, "group": "cuda"} if (needs_sam(step) or needs_plain_cutout(step)) else {}
    return {**found, "group": "comfy/sdxl"} if draws(step) else found


def route():
    return {"required": ["input"]}
