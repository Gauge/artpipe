"""Standalone cast-shadow detector and separator."""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

import layer_shadow
import layer_shadow_plate
from layer_cleanup import rest_error
import layer_steps
import layerset
from capabilities.layershadow.plan import draws, is_neighbour_path, left_out


def _elements(path, size):
    import layer_discover

    return layer_discover.load_elements(path, size=size)[0]


def _merge_caster_elements(elements, removed_caster, shape):
    """Resolve one part name or a list of part names in `elements` into one combined caster.
    Returns `(primary_name, actor_bool, contact, caster_names, merged_elements)`."""
    names = [removed_caster] if isinstance(removed_caster, str) else list(dict.fromkeys(removed_caster))
    primary = names[0]
    hints = {key: (mask, contact) for key, mask, contact in layer_shadow.caster_hints(elements, shape)}
    missing = [n for n in names if n not in hints]
    if missing:
        avail = ", ".join(hints) or "none"
        raise ValueError(f"removed_caster {missing[0]!r} needs a visible caster mask (available: {avail})")
    if len(names) == 1:
        actor, contact = hints[primary]
        return primary, actor, contact, set(names), elements
    actor = np.logical_or.reduce([hints[n][0] for n in names])
    ys, xs = np.nonzero(actor)
    contact = ([float(np.median(xs[ys >= np.quantile(ys, 0.9)])), int(ys.max() + 1)]
               if ys.size else hints[primary][1])
    name_set = set(names)
    selected = [row for row in elements if row.get("name") in name_set and row.get("mask") is not None]
    combined_mask = np.maximum.reduce([row["mask"] for row in selected]) if selected else actor.astype(np.float32)
    merged_row = {**(selected[0] if selected else {"role": "element"}),
                  "name": primary, "mask": combined_mask, "contact": contact, "parts": names}
    merged_elements = [merged_row, *(row for row in elements if row.get("name") not in name_set)]
    return primary, actor, contact, name_set, merged_elements


def _resolve_neighbours(nb_spec, elements, resolve, canvas_shape, picture):
    """Combine one or more neighbour image paths and/or part names in `elements` into one canvas-sized mask."""
    if not nb_spec:
        return None
    items = [nb_spec] if isinstance(nb_spec, str) else list(nb_spec)
    by_name = {row["name"]: row for row in elements if row.get("name") and row.get("mask") is not None}
    masks = []
    for item in items:
        if is_neighbour_path(item):
            masks.append(_pad_mask_into(_support_mask(resolve(item)), canvas_shape, picture))
        else:
            row = by_name.get(item)
            if row is None:
                avail = ", ".join(by_name) or "none"
                raise ValueError(f"neighbour {item!r} not found in elements (available: {avail})")
            masks.append(np.asarray(row["mask"], dtype=np.float32))
    return np.maximum.reduce(masks) if masks else None


def _find(engine, source_path, source, elements, direction, proposal_path, dest):
    """(shadow supports, finder, masks of things that must not change)."""
    if proposal_path is not None:
        with Image.open(proposal_path) as image:
            proposal = np.asarray(ImageOps.exif_transpose(image).convert("L")) / 255
        return layer_shadow.model_support(source, [proposal], elements, direction=direction,
                                          method="model"), "proposal", [], []
    if engine not in ("auto", "sam3"):
        return layer_shadow.detect(source, elements, direction=direction), "cpu", [], []
    proposals, things, direct = layer_shadow.sam_scene([source_path], dest / "sam3")[0]
    return layer_shadow.model_support(source, proposals, elements, direction=direction), "sam3", things, direct


# The model must see ground only: a prompt that names a shadow or the object brings the shadow back.
GROUND = ("Empty evenly lit ground, the same surface as around it, same material, colours and drawing style. "
          "No shadow, nothing on it.")
NOT_GROUND = "shadow, stain, object, text"


def _drawer(step, dest, render, drawn):
    """Drawing function for `layer_shadow.split`: SDXL inpainting of the area. A failure keeps the rebuilt ground."""
    tries = []

    def redraw(picture, area):
        import repaint

        work = dest / ("ground" if not tries else f"ground_{len(tries) + 1}")
        seed = int(step.get("seed", 17)) + len(tries)
        tries.append(seed)
        work.mkdir(parents=True, exist_ok=True)
        Image.fromarray(picture).save(work / "start.png")
        Image.fromarray(area.astype(np.uint8) * 255).save(work / "area.png")
        job = {"id": work.name, "kind": "repaint", "engine": "sdxl", "input": str(work / "start.png"),
               "mask": str(work / "area.png"), "prompt": GROUND, "negative": NOT_GROUND, "seed": seed}
        try:
            path = repaint.run_repaint(job, work, lambda p: Path(p), render)
            with Image.open(path) as image:
                result = np.asarray(image.convert("RGB"))
        except (OSError, RuntimeError, TimeoutError, ValueError) as error:
            drawn["failed"] = f"{type(error).__name__}: {error}"[:200]
            return None
        return result
    return redraw


def _export_supports(supports, dest, shape):
    union = np.zeros(shape, dtype=np.uint8)
    directory = dest / "supports"
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, support in enumerate(supports):
        alpha = np.rint(layer_shadow.shadow_mask(support, shape) * 255).astype(np.uint8)
        np.maximum(union, alpha, out=union)
        file = f"supports/{i:03d}.png"
        Image.fromarray(alpha).save(dest / file)
        meta = {key: support[key] for key in ("cast_id", "mirror_line", "mirror_scale", "mirror_likeness", "receiver_fill") if key in support}
        opened = support.get("receiver_open")
        if opened is not None and opened.any():
            meta["open_pixels"] = int(np.count_nonzero(opened))
            meta["open_image"] = f"supports/{i:03d}.open.png"
            Image.fromarray(opened.astype(np.uint8) * 255).save(dest / meta["open_image"])
        rows.append({"name": support["name"], "caster": support.get("caster"), "image": file,
                     "role": support["role"], "receiver": support.get("receiver"),
                     "mask_kind": support.get("mask_kind", "support"), **meta})
    (directory / "index.json").write_text(json.dumps({
        "schema": "artpipe.shadow_supports/1", "width": shape[1], "height": shape[0],
        "supports": [{**row, **{key: Path(row[key]).name for key in ("image", "open_image") if key in row}} for row in rows],
    }, indent=1) + "\n", encoding="utf-8")
    Image.fromarray(union).save(dest / "shadow_support.png")
    return rows


def _support_mask(path):
    if path is None:
        return None
    with Image.open(path) as image:
        return np.asarray(ImageOps.exif_transpose(image).convert("L")) / 255


def _plate_drive(source, edited, elements, supports, role, proposal, direction, removed_caster=None):
    if role == "shadow":
        found, clean, evidence = layer_shadow_plate.shadows(source, edited, elements, proposal=proposal,
                                                            direction=direction, removed_caster=removed_caster)
        return found, clean, evidence, []
    if role == "reflection":
        shape = source.shape[:2]
        casters = layer_shadow.caster_hints(elements, shape)
        if supports:
            hint = np.maximum.reduce([layer_shadow.shadow_mask(row, shape) for row in supports])
            proposal = hint if proposal is None else np.maximum(hint, proposal)
        found, plate, offers = layer_shadow_plate.reflections(source, edited, elements, proposal=proposal,
                                                      removed_caster=removed_caster)
        if found:
            for row in found:
                matching = [r for r in supports if r.get("caster") == row["caster"]]
                if len(matching) == 1 and matching[0].get("receiver") is not None:
                    row["receiver"] = matching[0]["receiver"]
            return found, plate, {}, offers
        if proposal is not None and (not casters or supports and removed_caster is None):
            matched, _ = layer_shadow_plate.match(source, edited, proposal < .5)
            plate[..., :3] = np.rint(matched).astype(np.uint8)
            return supports or [{"name": "reflection", "role": role, "mask": proposal}], plate, {}, offers
        return [], plate, {}, offers
    local = None
    if not supports:
        local, support = layer_shadow_plate.falling(source, proposal=proposal)
        supports = [{"name": "falling_particles", "role": role, "mask": support.astype(np.float32),
                     "source": "support" if proposal is not None else "bright_particles"}] if support.any() else []
    if edited is None:
        combined = np.logical_or.reduce([layer_shadow.shadow_mask(row, source.shape[:2]) > 0 for row in supports]) if supports else None
        edited = local if local is not None else layer_shadow_plate.falling(source, proposal=combined)[0]
        if combined is not None and combined.mean() > .5:
            return supports, edited, {"issue": "particle_proposal_covers_most_of_the_picture"}, []
    return supports, edited, {}, []


def run(step, dest, resolve, render):
    dest = Path(dest)
    source_path = resolve(step["input"])
    source = layer_steps.load_source(source_path)
    h, w = source.shape[:2]
    if step.get("engine") == "repose_still":
        return _repose_still(step, dest, resolve, source)
    if step.get("engine") == "joined_edit":
        return _joined_edit(step, dest, resolve, source, source_path=source_path, render=render)
    quarter_sam = step.get("engine") == "quarter_sam3"
    if step.get("effect") == "falling" and (step.get("dense_precipitation") or step.get("quarter_tl") or quarter_sam):
        from layer_whole_edit import find_particles, particles

        dense = step.get("dense_precipitation", False)
        counts = []
        if quarter_sam and not dense:
            quarters, counts = find_particles(source_path, dest / "quarters", step.get("particle_phrases") or ["falling leaf", "falling petal"])
        else:
            quarters = [] if dense else [_support_mask(resolve(step[f"quarter_{pos}"])) for pos in ("tl", "tr", "bl", "br")]
            quarters = [np.rint(mask * 255).astype(np.uint8) for mask in quarters]
        layers, facts = particles(source, quarters, dense=dense)
        path = _save_special(layers, dest)
        Image.fromarray(layers.get("ground").rgba).save(dest / "clean.png")
        (dest / "shadows.json").write_text(json.dumps({
            **facts, "effect": "falling", "rest": rest_error(layers, source), "instances_by_quarter": counts,
        }) + "\n", encoding="utf-8")
        return path
    if step.get("layerset"):
        layers = layerset.load(resolve(step["layerset"]))
    else:
        layers = layerset.LayerSet(w, h)
        layers.add("background", source.copy(), role="background")
    if (layers.width, layers.height) != (w, h):
        raise ValueError("layerset and input must match the canvas")

    elements = _elements(resolve(step["elements"]), source.shape[1::-1]) if step.get("elements") else []
    engine = step.get("engine", "auto")
    effect = step.get("effect", "shadow")
    role = "effect" if effect == "falling" else effect
    supports = [{**r, "caster": r.get("caster") or r.get("of")} for r in elements if r["role"] == role]
    clean_plate = layer_steps.load_source(resolve(step["clean_plate"])) if step.get("clean_plate") else None
    proposal_path = resolve(step["proposal"]) if step.get("proposal") else None
    direction = layer_shadow.light_direction(step.get("light_direction"))
    finder = "support"
    stays = 0
    things = [r["mask"] for r in elements if r["role"] in ("figure", "part", "object", "element", "character")]
    objects = list(things)
    evidence, offers = {}, []
    if supports:
        casters = layer_shadow.caster_hints(elements, (h, w))
        for row in supports:
            if row.get("caster") is None and casters:
                row["caster"] = layer_shadow.associate(layer_shadow.shadow_mask(row, (h, w)) > 0, casters, direction)
    if role != "shadow" or engine == "difference":
        supplied = bool(supports or proposal_path is not None)
        if not elements:
            vis = layers.visible_masks()
            elements = [{"name": l.name, "id": l.extra.get("id"), "role": l.role, "mask": vis[l.name]}
                        for l in layers.layers if l.visible]
        rc = step.get("removed_caster")
        if isinstance(rc, list):
            rc, _, _, _, elements = _merge_caster_elements(elements, rc, (h, w))
        supports, clean_plate, evidence, offers = _plate_drive(source, clean_plate, elements, supports, role,
                                                       _support_mask(proposal_path), direction, rc)
        if role == "shadow" or role == "reflection" and not supplied:
            finder = "difference"
        elif role == "effect" and not supplied:
            finder = "particles"
    elif not supports and engine == "support" and proposal_path is not None:
        proposal = _support_mask(proposal_path)
        if proposal.shape != (h, w):
            raise ValueError("the proposal must match the picture canvas")
        mask = proposal >= .5
        casters = layer_shadow.caster_hints(elements, (h, w))
        caster = layer_shadow.associate(mask, casters, direction) if mask.any() and casters else None
        supports = [{"name": "cast_shadow", "role": "shadow", "mask": proposal, "caster": caster}] if mask.any() else []
    elif not supports and engine != "support":
        if not elements:
            vis = layers.visible_masks()
            elements = [{"name": l.name, "role": l.role, "mask": vis[l.name]} for l in layers.layers
                        if l.visible and l.blend == "normal"]
        supports, finder, found, direct = _find(engine, source_path, source, elements, direction, proposal_path, dest)
        objects += found
        things += [layer_shadow.snug(source, thing) for thing in found]
        if finder == "sam3":
            supports, kept, stays = layer_shadow.complete(source, supports, things)
            things += kept
    alone = 0
    if step.get("shadows", "own") == "own" and finder in ("sam3", "cpu") and objects:
        supports, alone = layer_shadow.own_shadows(supports, objects, direct)

    mode = step.get("mode", "layer")
    initial = {l.name for l in layers.layers}
    unresolved = []
    ground = {"way": "clean_plate" if clean_plate is not None else "rebuild"}
    redraw = _drawer(step, dest, render, ground) if render is not None and draws(step) else None
    redraw_from = None if step.get("ground") == "redraw" else layer_shadow.REDRAW_FROM
    if role == "shadow":
        if step.get("layerset") and (engine == "difference" or layers.tree is not None):
            supports = layer_shadow.on_receivers(layers, supports)
        layers, report = layer_shadow.split(layers, source, supports, mode=mode, clean_plate=clean_plate,
                                           unresolved=unresolved, things=things, redraw=redraw, redraw_from=redraw_from)
    else:
        report, unresolved = layer_shadow_plate.split_normal(layers, source, clean_plate, supports, mode=mode)
    if role == "reflection" and step.get("removed_caster"):
        origin = {**step.get("clean_plate_origin", {}), "way": "caster_reflection_removal",
                  "plate": str(step["clean_plate"])}
        evidence["hidden_offers"] = layer_shadow_plate.handoff_hidden(layers, offers, report, dest, origin)
    if mode == "layer" and report:
        layer_shadow.attach_tree(layers, report, role=role, movement=step.get("shadow_move", "auto"))
    if any(row.get("redrawn") for row in report):
        ground["way"] = "redraw"
    if layers.tree is None:
        layer_shadow.attach_tree(layers, [])
    if mode == "layer":
        layer_steps.assert_rest_exact(layers, source, step_name="layershadow")
    path = layers.save(dest)
    _index_hidden(dest, evidence.get("hidden_offers", []))
    saved = json.loads(path.read_text(encoding="utf-8"))
    files = {r["name"]: r["image"] for r in saved["layers"]}
    for row in report:
        if row["name"] in files:
            row["image"] = files[row["name"]]
    rest = rest_error(layers, source) if mode == "layer" else None
    layers.layers = [layer for layer in layers.layers if layer.name in initial]
    clean = layers.composite() if report else source
    Image.fromarray(clean).save(dest / "clean.png")
    if report and role == "shadow":
        edges = layer_shadow.edges_left(source, clean, supports, things)
        unlike = layer_shadow.grounds_unlike(source, clean, supports, things)
        by_name = {r["name"]: r for r in supports}
        for row in report:
            key = row.get("support_name", row["name"])
            mask = layer_shadow.shadow_mask(by_name[key], (h, w)) > 0
            row["lost_detail"] = layer_shadow.lost_detail(source, clean, mask)
            row["edge_left"], row["edge_shows"] = edges.get(key, (None, False))
            row["unlike"] = unlike.get(key, {})
    apart = role == "shadow" and finder not in ("support", "difference") and bool(report) and layer_shadow.none_touches(supports, objects, (h, w))
    support_files = _export_supports(supports, dest, (h, w))
    if report:
        status = "shadows" if role == "shadow" else "effects"
        notices = []
    elif supports:
        status = "unresolved_support"
        notices = [
            "empty shadow: candidate shadow support was too faint or could not be separated from its receiver"
            if role == "shadow" else f"empty {role}: candidate {role} support could not be separated from its receiver"
        ]
    else:
        status = "no_cast_shadow" if role == "shadow" else "no_effect"
        notices = [
            "empty shadow: no cast shadow was found; pass proposal with a shadow mask if one is visible"
            if role == "shadow" else f"empty {role}: no {role} was found; pass proposal or revise clean_plate"
        ]
    (dest / "shadows.json").write_text(json.dumps({
        "status": status, "effect": effect, "mode": mode, "engine": engine, "finder": finder, "evidence": evidence,
        "ground": ground, "apart": apart, "stays": stays, "left_alone": alone,
        "growth_limited": any(row.get("growth_limited") for row in supports),
        "blend_space": layers.space, "candidates": len(supports), "supports": support_files,
        "shadow_support": "shadow_support.png", "shadows": report, "clean": "clean.png",
        "recomposite_max": rest["max"] if rest is not None else None, "rest": rest,
        "unresolved": len(unresolved), "unresolved_supports": unresolved, "notices": notices,
    }, indent=1) + "\n", encoding="utf-8")
    return path


def _repose_still(step, dest, resolve, source):
    """Single-still repose option ('put it there, the picture is made new'): keeps the generated
    still and records an advisory placement note when the thing did not arrive at moved_shift."""
    from layer_join_effect import check_moved_still

    still = layer_steps.load_source(resolve(step["clean_plate"]))
    matte = _support_mask(resolve(step["caster_matte"]))
    shift = step.get("moved_shift")
    placement = check_moved_still(source, still, matte, shift) if shift is not None else None
    notices = [placement["note"]] if placement and placement.get("note") else []
    layers = layerset.LayerSet(still.shape[1], still.shape[0])
    layers.add("repose_still", still, role="background",
               source={"way": "repose_still", "plate": step["clean_plate"], **step.get("clean_plate_origin", {})})
    path = _save_special(layers, dest)
    Image.fromarray(still).save(dest / "clean.png")
    facts = {
        "status": "reposed",
        "engine": "repose_still",
        "effect": step.get("effect", "shadow"),
        "placement": placement,
        "issues": [],
        "notices": notices,
    }
    (dest / "shadows.json").write_text(json.dumps(facts, indent=1) + "\n", encoding="utf-8")
    return path


def _pad_mask_into(mask, canvas_shape, picture):
    """Place an original-picture-sized 2D mask into the `picture = [x0, y0, x1, y1]` window of an extended canvas."""
    if mask is None or picture is None:
        return mask
    h, w = canvas_shape
    if mask.shape == (h, w):
        return mask
    x0, y0, x1, y1 = (int(v) for v in picture)
    if mask.shape == (y1 - y0, x1 - x0):
        out = np.zeros((h, w), dtype=mask.dtype)
        out[y0:y1, x0:x1] = mask
        return out
    return mask


def _exclude_words_mask(source_path, words, shape, dest):
    """Segment caller-named excluded regions via SAM 3 and return their boolean union mask."""
    import os
    import segment

    h, w = shape
    vocab = [{"id": f"excl_{i}", "phrases": [phrase.strip()], "expand_phrases": False}
             for i, phrase in enumerate(words) if str(phrase).strip()]
    if not vocab:
        return np.zeros((h, w), dtype=bool)
    out_dir = dest / "exclude_sam3"
    out_dir.mkdir(parents=True, exist_ok=True)
    docs = segment.segment_batch(
        [{"image": str(source_path), "out": str(out_dir), "vocabulary": vocab}],
        engine="sam3", device="cuda", mask_mode="soft", overlap="allow", clip_foreground="none",
        priority=int(os.environ.get("ARTPIPE_GPU_PRIORITY", segment.DEFAULT_PRIORITY)),
    )
    mask = np.zeros((h, w), dtype=bool)
    for part in (docs[0].get("parts") or []):
        mfile = part.get("mask")
        if mfile:
            mp = out_dir / mfile
            if mp.is_file():
                with Image.open(mp) as im:
                    arr = np.asarray(im.convert("L"))
                if arr.shape != (h, w):
                    arr = np.asarray(Image.fromarray(arr).resize((w, h), Image.Resampling.BILINEAR))
                mask |= arr >= 128
    return mask


def _joined_edit(step, dest, resolve, source, *, source_path=None, render=None):
    from capabilities.layershadow.plan import require_plain_plate
    from layer_join_effect import keep_scene_reflection, separate_joined

    require_plain_plate(step)

    role = step.get("effect", "shadow")
    roles = step.get("effects") or [role]
    if roles == ["reflection"] and step.get("reflection_scope") == "scene":
        layers, facts = keep_scene_reflection(source)
    else:
        layers, facts = _joined_caster(step, dest, resolve, source, role, separate_joined,
                                       source_path=source_path, render=render, roles=roles)
    path = _save_special(layers, dest)
    Image.fromarray(layers.get("ground").rgba).save(dest / "clean.png")
    (dest / "shadows.json").write_text(json.dumps({**facts, "effect": role, "effects_requested": roles}, indent=1) + "\n", encoding="utf-8")
    return path


def _save_special(layers, dest):
    """Publish the standard layer and support outputs for a specialised split."""
    if layers.tree is None:
        layer_shadow.attach_tree(layers, [])
    supports = [{"name": layer.name, "role": layer.role, "mask": layer.alpha / 255,
                 "mask_kind": "opacity"} for layer in layers.layers if layer.role in ("shadow", "effect")]
    path = layers.save(dest)
    _export_supports(supports, dest, (layers.height, layers.width))
    _index_hidden(dest, [])
    return path


def _index_hidden(dest, offers):
    directory = dest / "hidden_offers"
    directory.mkdir(exist_ok=True)
    (directory / "index.json").write_text(json.dumps({"offers": offers}, indent=1) + "\n", encoding="utf-8")


def _joined_caster(step, dest, resolve, source, role, separate, *, source_path=None, render=None, roles=None):
    picture = [int(v) for v in step["picture"]] if step.get("picture") is not None else None
    extend_pad = [int(v) for v in step["extend_pad"]] if step.get("extend_pad") is not None else None
    edited = layer_steps.load_source(resolve(step["clean_plate"]))

    # If the agent sets extend_pad on an un-widened input with extend_prompt, widen via the tool's own repaint pad
    if extend_pad is not None and any(extend_pad):
        matte_raw = _support_mask(resolve(step["caster_matte"])) if step.get("caster_matte") else None
        l_pad, t_pad, r_pad, b_pad = extend_pad
        if matte_raw is not None and source.shape[:2] == (matte_raw.shape[0] + t_pad + b_pad, matte_raw.shape[1] + l_pad + r_pad):
            if picture is None:
                picture = [l_pad, t_pad, l_pad + matte_raw.shape[1], t_pad + matte_raw.shape[0]]
        elif step.get("extend_prompt") and render is not None and source_path is not None:
            import repaint

            ext_dir = dest / "extended_source"
            ext_dir.mkdir(parents=True, exist_ok=True)
            orig_h, orig_w = source.shape[:2]
            ext_job = {
                "id": "extend_source", "kind": "repaint", "input": str(source_path),
                "pad": extend_pad, "prompt": step["extend_prompt"], "seed": int(step.get("seed", 17)),
            }
            if step.get("extend_engine"):
                ext_job["engine"] = step["extend_engine"]
            ext_src_p = repaint.run_repaint(ext_job, ext_dir, lambda p: Path(p), render)
            source_path = ext_src_p
            source = layer_steps.load_source(ext_src_p)
            if picture is None:
                picture = [l_pad, t_pad, l_pad + orig_w, t_pad + orig_h]
            if edited.shape[:2] == (orig_h, orig_w):
                ext_clean_dir = dest / "extended_clean"
                ext_clean_dir.mkdir(parents=True, exist_ok=True)
                ext_c_job = {**ext_job, "id": "extend_clean", "input": str(resolve(step["clean_plate"]))}
                ext_c_p = repaint.run_repaint(ext_c_job, ext_clean_dir, lambda p: Path(p), render)
                edited = layer_steps.load_source(ext_c_p)

    canvas_h, canvas_w = source.shape[:2]
    el_size = (picture[2] - picture[0], picture[3] - picture[1]) if picture is not None else (canvas_w, canvas_h)
    try:
        elements = _elements(resolve(step["elements"]), (canvas_w, canvas_h))
    except ValueError:
        elements = _elements(resolve(step["elements"]), el_size)
    if picture is not None:
        ox, oy = picture[0], picture[1]
        for row in elements:
            if row.get("mask") is not None and row["mask"].shape != (canvas_h, canvas_w):
                row["mask"] = _pad_mask_into(row["mask"], (canvas_h, canvas_w), picture)
                if row.get("contact") is not None:
                    row["contact"] = [row["contact"][0] + ox, row["contact"][1] + oy]

    name, actor, contact, caster_names, _ = _merge_caster_elements(
        elements, step["removed_caster"], (canvas_h, canvas_w)
    )
    proposal = _pad_mask_into(_support_mask(resolve(step["proposal"])), (canvas_h, canvas_w), picture) if step.get("proposal") else None
    draft_images = {}
    matte = _pad_mask_into(_support_mask(resolve(step["caster_matte"])), (canvas_h, canvas_w), picture)
    shape_options = {
        "caster_matte": matte,
        "caster_parts": [(row["name"], row["mask"] >= .5, row.get("parent") == name or row.get("name") in caster_names)
                         for row in elements if row.get("name") != name
                         and row.get("role") in ("figure", "element", "object", "character", "item", "part")
                         and row.get("mask") is not None],
        "crosses_receiver_edge": step.get("crosses_receiver_edge", False),
        "draft_images": draft_images,
    }
    if roles:
        shape_options["roles"] = roles
    if step.get("goes_too"):
        shape_options["goes_too"] = _pad_mask_into(_support_mask(resolve(step["goes_too"])), (canvas_h, canvas_w), picture)
    if step.get("neighbours"):
        shape_options["neighbours"] = _resolve_neighbours(
            step["neighbours"], elements, resolve, (canvas_h, canvas_w), picture
        )
    if step.get("measure_only"):
        shape_options["measure_only"] = True
    if step.get("join_weight"):
        shape_options["join_weight"] = _pad_mask_into(_support_mask(resolve(step["join_weight"])), (canvas_h, canvas_w), picture)
    if step.get("plain_plate"):
        shape_options["plain_plate"] = layer_steps.load_source(resolve(step["plain_plate"]))
    if step.get("plain_matte"):
        shape_options["plain_matte"] = _pad_mask_into(_support_mask(resolve(step["plain_matte"])), (canvas_h, canvas_w), picture)
    if step.get("extend_shadow_px"):
        shape_options["extend_shadow_px"] = int(step["extend_shadow_px"])
    if picture is not None:
        shape_options["picture"] = picture
    # Combine exclude_mask, exclude_boxes, and exclude_words into one canvas-sized boolean mask
    excl = np.zeros((canvas_h, canvas_w), dtype=bool)
    if step.get("exclude_mask"):
        em = _pad_mask_into(_support_mask(resolve(step["exclude_mask"])), (canvas_h, canvas_w), picture)
        excl |= em >= 0.5
    if step.get("exclude_boxes"):
        ox, oy = (picture[0], picture[1]) if picture is not None else (0, 0)
        for bx0, by0, bx1, by1 in step["exclude_boxes"]:
            x0 = max(0, min(canvas_w, int(round(bx0)) + ox))
            y0 = max(0, min(canvas_h, int(round(by0)) + oy))
            x1 = max(0, min(canvas_w, int(round(bx1)) + ox))
            y1 = max(0, min(canvas_h, int(round(by1)) + oy))
            if x1 > x0 and y1 > y0:
                excl[y0:y1, x0:x1] = True
    if step.get("exclude_words") and source_path is not None:
        excl |= _exclude_words_mask(source_path, step["exclude_words"], (canvas_h, canvas_w), dest)
    if excl.any():
        shape_options["exclude_mask"] = excl
    layers, facts = separate(source, edited, actor, name=name, proposal=proposal, role=role, contact=contact,
                             direction=step.get("light_direction"), reflection_scope=step.get("reflection_scope", "object"),
                             **shape_options)
    if "matched" in draft_images:
        draft_images["matched"].save(dest / "matched_draft.png")
        facts["matched_draft"] = "matched_draft.png"
    if "weight" in draft_images:
        draft_images["weight"].save(dest / "join_weight.png")
        facts["join_weight"] = "join_weight.png"
    if "plain_matte" in draft_images:
        draft_images["plain_matte"].save(dest / "plain_matte.png")
        facts["plain_matte"] = "plain_matte.png"
    if "touching_outline" in draft_images:
        draft_images["touching_outline"].save(dest / "touching_outline.png")
        facts["touching_outline"] = "touching_outline.png"
        origin = picture[:2] if picture is not None else [0, 0]
        facts["touching_retry"] = {
            "exclude_boxes_origin_on_outline": origin,
            "instruction": (
                "Open touching_outline.png. Pink marks the combined rejected region. "
                "Mark only the other shadow or object with exclude_boxes, as [x0, y0, x1, y1] in picture pixels "
                "relative to the origin shown here, or use exclude_mask for a precise edge. "
                "Run the same step again with that exclusion."
            ),
        }
    layers.get("ground").source.update({"way": "joined_edit", "plate": step["clean_plate"],
                                        **step.get("clean_plate_origin", {})})
    return layers, facts


UNLIKE = {"tone": "its colour", "grain": "the contrast of its grain", "colour": "the colours within its grain"}


def warnings(step, dest):
    """Casts that can still be seen in the clean picture after everything `split` tried."""
    report = json.loads((dest / "shadows.json").read_text(encoding="utf-8"))
    if step.get("engine") in ("joined_edit", "repose_still", "quarter_sam3") or step.get("dense_precipitation") or step.get("quarter_tl"):
        faults = [f"Not done: {', '.join(report['issues'])}."] if report["issues"] else []
        retry = report.get("touching_retry")
        return [*faults, *report.get("notices", []), *([retry["instruction"]] if retry else [])]
    if report.get("effect", "shadow") != "shadow":
        if not report["shadows"]:
            if report.get("evidence", {}).get("issue") == "particle_proposal_covers_most_of_the_picture":
                return ["The particle proposal covers most of the canvas. Supply a tighter proposal or an aligned clean plate."]
            return ["No layer was separated. Supply a proposal for the effect or revise its clean plate."]
        if report["unresolved"] or any(row.get("occluded_pixels") or row.get("open_pixels") for row in report["shadows"]):
            return ["Some effect pixels could not be separated from their receivers. See shadows.json."]
        return []
    if not report["shadows"]:
        return ["No cast shadow was taken out: clean.png is the picture unchanged. " + (
            "The shadow it found is too faint to measure." if report["supports"] else
            "None was found. Pass proposal, a mask of the shadow, if there is one.")]
    seen = [row["name"] for row in report["shadows"] if row.get("edge_shows")]
    missing = left_out(step)
    poor = _poor(report, dest) if report["mode"] == "layer" else []
    seen = [name for name in seen if name not in poor]
    found = [f"The outline of {', '.join(seen)} still shows on the ground in clean.png (edge_left in shadows.json)."] if seen else []
    other = {row["name"]: row["unlike"] for row in report["shadows"] if row.get("unlike") and row["name"] not in poor}
    if other:
        what = [UNLIKE[k] for k in UNLIKE if any(k in row for row in other.values())]
        found.append(f"The new ground under {', '.join(other)} does not look like the lit ground beside it in clean.png: it "
                     f"differs in {' and '.join(what)} (unlike in shadows.json). Look at it before use. Pass a painted "
                     "clean_plate, or keep the shadow in the picture.")
    lost = [row["name"] for row in report["shadows"] if row.get("lost_detail")]
    if lost:
        found.append(f"Strong detail disappeared inside {', '.join(lost)} in clean.png. Check for erased objects "
                     "or markings before use. Pass a tighter proposal or a clean_plate.")
    if report.get("apart"):
        found.append("No shadow taken out touches an object SAM 3 found, so the object's own shadow may still be there. "
                     "Pass proposal, a mask of that shadow.")
    if report.get("left_alone"):
        found.append("Shade that does not belong to an object was left in the picture. Set shadows=all to take it out too.")
    if report.get("growth_limited"):
        found.append("The estimated extension was larger than the detected shadow and could erase objects. "
                     "It was left in the picture. Pass a proposal if it belongs to the shadow.")
    elif report.get("stays", 0) >= layer_shadow.LEFT:
        found.append("Another dark area near the shadow lost the same share of light and was not taken out. If it is shadow, "
                     "pass proposal, a mask of all of it.")
    if failed := report.get("ground", {}).get("failed"):
        found.append(f"The ground was not redrawn, so it is the rebuilt one: {failed}")
    if any(row.get("drew_object") for row in report["shadows"]):
        found.append("SDXL drew an object on the ground twice, so the ground is the rebuilt one. Another seed may work.")
    if missing:
        found.append(missing)
    if poor:
        found.append(f"The ground under {', '.join(poor)} does not match the ground beside it in clean.png. The shadow is too "
                     "dark or its outline is off. Pass a painted clean_plate, or keep the shadow in the picture.")
    return found


def _poor(report, dest):
    """Names of the casts whose ground differs from the ground beside it."""
    with Image.open(dest / "clean.png") as image:
        clean = np.asarray(image.convert("RGB"))
    masks = {}
    for row in report["shadows"]:
        if row.get("rebuilt"):
            continue        # its ground is made of the ground beside it
        with Image.open(dest / row["image"]) as image:
            masks[row["name"]] = np.asarray(image.convert("RGBA"))[..., 3] > 0
    poor = layer_shadow.poor_ground(clean, masks)
    poor += [name for name, mask in masks.items() if name not in poor and layer_shadow.still_black(clean, mask)]
    return poor
