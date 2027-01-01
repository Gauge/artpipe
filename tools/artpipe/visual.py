import json
import math
from pathlib import Path

import depth_map
import edit_recipe
import hand_repair
import looklock
import model_profiles as profiles
from model_records import graph_defaults
import pixel_edits
import pose_edits
import pose_lib
import seam_option
import regions
import repaint
import repair_families
# Seam measures and the periodic fix live in the transform block (wrap).
from transform import has_seam as _has_seam, make_tileable as _transform_make_tileable, seam_metrics  # noqa: F401


SHEET_SIDE = 16384  # the largest position ImageCrop takes
SHEET_PIXELS = 1 << 26


class Graph:
    def __init__(self):
        self.data = {}

    def __call__(self, op, **kw):
        key = str(len(self.data) + 1)
        self.data[key] = {"class_type": op, "inputs": kw}
        return [key, 0]

    def load(self, p):
        return self("LoadImage", image=str(p))

    def load_all(self, images, folder, name="frames"):
        """Load many pictures of one size from a few sheets, cut apart in the graph. Returns one edge per picture.

        Every LoadImage node makes the server look at its whole input folder, several times. With a frame per node that took
        minutes on a slow disk and nobody else got an answer meanwhile. A picture that repeats is loaded once."""
        from PIL import Image  # planning works without packages

        images = [image.convert("RGB") for image in images] if len({i.size for i in images}) == 1 else list(images)
        width, height = images[0].size
        across, down = SHEET_SIDE // width, SHEET_SIDE // height
        whole = len(images) < 3 or across * down < 2 or len({i.size for i in images}) > 1
        room = 1 if whole else min(across * down, max(2, SHEET_PIXELS // (width * height)))
        edges = []
        for start in range(0, len(images), room):
            part = images[start:start + room]
            path = Path(folder) / f"{name}-{start:04d}.png"
            if len(part) == 1:
                part[0].save(path, compress_level=1)
                edges.append(self.load(path))
                continue
            columns = min(across, math.ceil(math.sqrt(len(part) * height / width)))
            columns = max(columns, math.ceil(len(part) / down))
            sheet = Image.new("RGB", (columns * width, math.ceil(len(part) / columns) * height))
            spots = [(i % columns * width, i // columns * height) for i in range(len(part))]
            for image, spot in zip(part, spots):
                sheet.paste(image, spot)
            sheet.save(path, compress_level=1)
            loaded = self.load(path)
            edges += [self("ImageCrop", image=loaded, width=width, height=height, x=x, y=y) for x, y in spots]
        return edges

    def save(self, x):
        self("SaveImage", images=x, filename_prefix="artpipe/render")
        return self.data

    def save_float(self, x):
        """Values as they are, past 0..1 too, in a 32-bit float EXR."""
        self("SaveImageAdvanced", images=x, filename_prefix="artpipe/render",
             **{"format": "exr", "format.bit_depth": "32-bit float", "format.input_color_space": "linear"})
        return self.data

    def weights(self, engine, j):
        load = profiles.loader(j, self)
        if engine == "qwenedit":
            model = load("denoiser")
            if j.get("distill", True):
                model = load("distill", model=model)
            clip, vae = load("encoder"), load("vae")
        elif engine not in repair_families.NATIVE and engine != "klein":
            raise ValueError(f"engine must be qwenedit, klein, {', '.join(repair_families.NATIVE)}")
        elif "checkpoint" in profiles.BASE[engine]:
            model = load("checkpoint")
            clip, vae = [model[0], 1], [model[0], 2]
        else:
            model, clip, vae = load("denoiser"), load("encoder"), load("vae")
        for adapter in looklock.adapters(j):
            if "clip_weight" in adapter:
                loaded = self(
                    "LoraLoader",
                    model=model,
                    clip=clip,
                    lora_name=adapter["file"],
                    strength_model=adapter["weight"],
                    strength_clip=adapter["clip_weight"],
                )
                model, clip = loaded, [loaded[0], 1]
            else:
                model = self(
                    "LoraLoaderModelOnly",
                    model=model,
                    lora_name=adapter["file"],
                    strength_model=adapter["weight"],
                )
        if "vae" in j:
            vae = self("VAELoader", vae_name=str(Path(j["vae"])))
        psamp = profiles.profile_sampling(j)
        if "prediction" in j or "prediction" in psamp:
            pred_val = j.get("prediction", psamp.get("prediction"))
            model = self(
                "ModelSamplingDiscrete",
                model=model,
                sampling=pred_val,
                zsnr=bool(j.get("zsnr", psamp.get("zsnr", False))),
            )
        eff_cs = j.get("clip_skip", psamp.get("clip_skip", graph_defaults("sd15")["clip_skip"] if engine == "sd15" else None))
        if eff_cs and int(eff_cs) > 1:
            clip = self("CLIPSetLastLayer", clip=clip, stop_at_clip_layer=-int(eff_cs))
        return model, clip, vae


def size(j, default):
    return profiles.canvas_size(j, default)


def conditioned(g, j, engine, model, clip, pos):
    """(model, positive, negative) of a family with a `picture` row, with its shift and guidance, for pictures and repairs."""
    row = repair_families.PICTURES[engine]
    values = {**graph_defaults(engine), **profiles.profile_sampling(j), **j}
    if "shift" in row:
        model = g(row["shift"], model=model, shift=float(values["shift"]))
    neg = (g("ConditioningZeroOut", conditioning=pos) if row.get("zero_negative") and not j.get("negative")
           else g("CLIPTextEncode", clip=clip, text=j.get("negative") or ""))
    if "guidance" in row["takes"]:
        pos, neg = (g("FluxGuidance", conditioning=words, guidance=float(values["guidance"])) for words in (pos, neg))
    return model, pos, neg


def sampling(g, j, model, pos, neg, latent, engine, denoise=1.0):
    defaults = graph_defaults(engine if engine in repair_families.NATIVE else "anime")
    psamp = profiles.profile_sampling(j)
    return g(
        "KSampler",
        model=model,
        positive=pos,
        negative=neg,
        latent_image=latent,
        steps=j.get("steps", psamp.get("steps", defaults["steps"])),
        cfg=j.get("cfg", psamp.get("cfg", defaults["cfg"])),
        sampler_name=j.get("sampler", psamp.get("sampler", defaults["sampler"])),
        scheduler=j.get("scheduler", psamp.get("scheduler", defaults["scheduler"])),
        denoise=denoise,
        seed=j["seed"],
    )


def at_size(g, image, w, h):
    return g("ImageScale", image=image, width=w, height=h, upscale_method="lanczos", crop="disabled")


def same_shape(size, w, h, step=16):
    """True when w x h is the picture `size` scaled evenly, with each side rounded to `step`."""
    iw, ih = size
    return max((w - step / 2) / iw, (h - step / 2) / ih) <= min((w + step / 2) / iw, (h + step / 2) / ih)


def edit_source_size(path, *, planning=False):
    """Read dimensions without loading pixels; a future input may be unavailable at preflight."""
    if planning and not Path(path).is_file():
        return None
    from PIL import Image

    try:
        with Image.open(path) as image:
            return image.size
    except OSError:
        if not planning:
            raise
        return None


def on_result_grid(path, w, h, *, planning=False):
    """Whether the picture at `path` has the shape of the result. For a future one, preflight checks the nodes needed
    to encode it at the result size."""
    dimensions = edit_source_size(path, planning=planning)
    return dimensions is None or same_shape(dimensions, w, h)


def grid_refs(j, refs, w, h, *, drawn=False, planning=False):
    """The places in `refs` whose reference latent needs the grid of the result.

    The edit models put what they take from a reference at the same latent position, so one on another grid comes back
    stretched by the difference. That matters for the picture the step gives back: the `input`, or the first reference of
    a step marked `_in_place`. An `input` marked `_in_place` false gives only its look. It also matters for a guide drawn
    over the result: the skeleton, which is last when `drawn`, and the last reference of a step marked `_guide`. A picture
    of another shape is no map of the result and stays as it is."""
    places = set()
    if refs and j.get("_in_place", j.get("input")):
        places.add(0)
    if j.get("_guide") and j.get("references"):
        places.add(len(refs) - 1 - int(bool(drawn)))
    kept = {i for i in places if on_result_grid(refs[i], w, h, planning=planning)}
    if drawn and refs:
        kept.add(len(refs) - 1)
    return kept


def qwen_edit(g, j, model, clip, vae, refs, w, h, grid=()):
    """Qwen-Image-Edit-2511 on up to three images, output at w x h. Those at the places in `grid` are encoded at that size.

    The profile's Lightning LoRA runs 4 steps (or 8 steps on qwenedit-lightning8) at CFG 1.
    distill=false drops the speed LoRA and samples the base model (40 steps, true CFG 4) unless overridden."""
    if not 1 <= len(refs) <= 3:
        raise ValueError("qwenedit takes one to three images: input, references and any pose skeleton")
    distilled = profiles.is_distilled(j)
    psamp = profiles.profile_sampling(j)
    defaults = graph_defaults("qwenedit")
    default_steps = psamp.get("steps", defaults["steps"]) if distilled else defaults["base_steps"]
    default_cfg = psamp.get("cfg", defaults["cfg"]) if distilled else defaults["base_cfg"]
    model = g("ModelSamplingAuraFlow", model=model, shift=float(j.get("shift", defaults["shift"])))
    model = g("CFGNorm", model=model, strength=1.0)
    images = [at_size(g, g.load(ref), w, h) if i in grid else g("FluxKontextImageScale", image=g.load(ref))
              for i, ref in enumerate(refs)]
    latents = []
    if grid:
        # The scale node above cuts to a listed shape and the text node rounds to its own size. So these pictures skip
        # both, and the others get from ordinary nodes what the text node would do to them.
        latents = [g("VAEEncode", vae=vae, pixels=image if i in grid else
                     g("ImageScaleToTotalPixels", image=image, upscale_method="area", megapixels=1.0, resolution_steps=8))
                   for i, image in enumerate(images)]
    images = {f"image{i}": image for i, image in enumerate(images, 1)}

    def encode(text):
        cond = g("TextEncodeQwenImageEditPlus", clip=clip, prompt=text, **({} if grid else {"vae": vae}), **images)
        for latent in latents:
            cond = g("ReferenceLatent", conditioning=cond, latent=latent)
        return g("FluxKontextMultiReferenceLatentMethod", conditioning=cond,
                 reference_latents_method="index_timestep_zero")

    neg_text = "" if distilled else j.get("negative", "")
    latent = g("EmptySD3LatentImage", width=w, height=h, batch_size=j.get("batch_size", 1))
    return g("KSampler", model=model, positive=encode(_prompt(j)), negative=encode(neg_text), latent_image=latent,
             steps=j.get("steps", default_steps), cfg=1.0 if distilled else float(j.get("cfg", default_cfg)),
             sampler_name=j.get("sampler", "euler"), scheduler=j.get("scheduler", "simple"),
             denoise=float(j.get("denoise", 1.0)), seed=j["seed"])


def matte(g, img, j=None):
    import cutout

    return cutout.comfy_matte(g, img, j, resolution=(j or {}).get("resolution", 1024))


def keeps_look(j):
    """An edit with a look gets one more sentence, unless the caller switched added words off."""
    return bool(j.get("look")) and j.get("kind") == "edit" and j.get("added_words") is not False


def _prompt(j):
    text = j.get("prompt", "") + (" " + looklock.KEEP if keeps_look(j) else "") + (" " + j["style"] if j.get("style") else "")
    return text + (" Palette: " + ", ".join(j["palette"]) if j.get("palette") else "")


def depth_image(g, img, j, *, multiview=False, sky_clip=False, normalization="min_max"):
    """Use the same near-white DA3 graph for individual images and batches. `raw` gives the distances themselves."""
    model = profiles.loader(j, g)("depth")
    mode = ({"mode": "multiview", "mode.ref_view_strategy": "middle", "mode.pose_method": "cam_dec"}
            if multiview else {"mode": "mono"})
    geometry = g("DA3Inference", da3_model=model, image=img, resolution=j.get("resolution", 700),
                 resize_method="upper_bound_resize", **mode)
    return g("DA3Render", da3_geometry=geometry, output="depth",
             **{"output.normalization": normalization, "output.apply_sky_clip": sky_clip})


def _upscale(g, j, dest, resolve, render):
    """The upscale step: a CPU engine (lanczos, bicubic, nearest) runs in upscale.py; esrgan runs the learned
    model on colour that never shows hidden pixels, then resamples colour to the asked size and alpha by Lanczos."""
    import upscale
    from PIL import Image, ImageOps

    path = resolve(j["input"])
    concrete = dest is not None or not str(path).startswith("@")
    rgba = None
    if concrete and upscale.is_auto(j):
        with Image.open(path) as im:
            rgba = _np_rgba(depth_map.eight_bit(ImageOps.exif_transpose(im)))
    engine, why = upscale.resolve_engine(j, rgba)
    if engine in upscale.CPU_ENGINES:
        return upscale.run_cpu(j, dest, resolve, engine, why) if dest is not None else None
    anchored = j.get("anchor", upscale.DEFAULT_ANCHOR)
    w, h, alpha, model_in = 64, 64, None, path
    if concrete:
        with Image.open(path) as original:
            w, h = upscale.display_size(original)
            if dest is not None and ("A" in original.getbands() or "transparency" in original.info):
                rgba = depth_map.eight_bit(ImageOps.exif_transpose(original)).convert("RGBA")
                alpha = rgba.getchannel("A")
                model_in = dest / "model_input.png"
                Image.fromarray(upscale.bleed(_np_rgba(rgba))).save(model_in)
    img = g.load(model_in)
    size = tuple(j["target"]) if "target" in j else (round(w * j.get("scale", 2)), round(h * j.get("scale", 2)))
    factor = max(size[0] / w, size[1] / h) if "target" in j else j.get("scale", 2)
    n_pass, got = upscale.passes(j, factor, (w, h))
    model = profiles.loader(j, g)("upscaler")
    for _ in range(n_pass):
        img = g("ImageUpscaleWithModel", upscale_model=model, image=img)
    if "tile_size" in j:
        return render(g.save(img))
    if size != (w * got, h * got):
        img = g("ImageScale", image=img, width=size[0], height=size[1],
                upscale_method="lanczos", crop="disabled")
    raw = render(g.save(img))
    if dest is None:
        return raw
    with Image.open(path) as original:
        rgba = depth_map.eight_bit(ImageOps.exif_transpose(original)).convert("RGBA")
        with Image.open(raw) as image:
            notes = []
            if image.size != tuple(size):
                notes.append(f"The upscaler returned size {image.size}, resampled to {tuple(size)}.")
            from acceptance import _blank_image
            if reason := _blank_image(image):
                notes.append(f"The upscaler returned an image that was {reason} before source correction.")
            up = upscale.finish_model(image, alpha, size, rgba if anchored else None,
                                       rgba if alpha is not None else None, rgba if upscale.is_auto(j) else None)
    up.save(dest / "upscaled.png")
    upscale.write_record(dest, j, "esrgan", (w, h), up.size, alpha is not None, reason=why, anchor=bool(anchored),
                         variant=upscale.variant_of(j), passes=n_pass, **({"note": " ".join(notes)} if notes else {}))
    return dest / "upscaled.png"


def _np_rgba(im):
    import numpy as np
    return np.asarray(im.convert("RGBA"))


def _edit_mask(path, size):
    return repaint.edit_mask_from_path(path, size)


def _join_edit_drafts(j, dest, resolve, render, seam, whole_selection, drafts, *, prompts=None):
    from PIL import Image
    import whole_edit
    import numpy as np

    (
        source, prot_im, tmask, tmeta, hints, nb_alpha, go_mask, go_boxes,
        nb_names, go_names, region_notes, all_outlines, used_outlines, source_digest,
    ) = whole_selection
    op = tmeta.get("op", "edit")
    draft_entries = []
    edited_by_folder = {}
    for folder, drawn_path in drafts.items():
        target = folder / "pass-01.png"
        with Image.open(drawn_path) as edited_im:
            edited_rgba = edited_im.convert("RGBA")
        raw_path = folder / "raw_edit.png"
        edited_rgba.save(raw_path)
        edited_by_folder[folder] = (target, edited_rgba)
        draft_entries.append((folder, raw_path))
    import draft_join
    import remove_shared

    # ONE batched SAM 3 search across all drafts of this case for the new thing and draft goes_too effects
    is_pix_src = draft_join._detect_pixel_art(np.asarray(source)[..., :3], pixel_art=j.get("pixel_art"))
    draft_el = j.get("new_element") or (j.get("element") if op == "add" else None)
    draft_found = whole_edit.resolve_draft_outlines(
        draft_entries,
        source.size,
        draft_element=draft_el,
        box=j.get("box"),
        points=j.get("points") if op == "add" else None,
        negative_points=j.get("negative_points") if op == "add" else None,
        box_mode=j.get("box_mode"),
        box_choice=j.get("box_choice"),
        goes_too=j.get("goes_too"),
        saved_region_names=remove_shared._saved_outline_names(
            remove_shared._load_saved_outlines(j.get("outlines_from"), resolve=resolve)[0],
        ),
        op=op,
        spatial_hints=hints,
        pixel_art=is_pix_src,
        priority=getattr(render, "priority", 3),
        resolve=resolve,
    )
    primary_answer = None
    for (folder, _), (dmask, dmeta, draft_go) in zip(draft_entries, draft_found):
        target, edited_rgba = edited_by_folder[folder]
        eff_go_mask = go_mask
        if draft_go is not None:
            if nb_alpha is not None:
                draft_go = draft_go & (nb_alpha < 0.5)
            eff_go_mask = draft_go if eff_go_mask is None else (eff_go_mask | draft_go)
        source_go = go_mask if go_mask is not None else np.zeros((source.height, source.width), dtype=bool)
        Image.fromarray(source_go.astype(np.uint8) * 255, "L").save(folder / "source_goes_too_mask.png")
        if tmask is not None:
            Image.fromarray(tmask.astype(np.uint8) * 255, "L").save(folder / "target_mask.png")
        if folder != dest and (outline_file := tmeta.get("outline_mask")):
            (folder / outline_file).write_bytes((dest / outline_file).read_bytes())
        if dmask is not None:
            Image.fromarray(dmask.astype(np.uint8) * 255, "L").save(folder / "draft_mask.png")
        if nb_alpha is not None:
            Image.fromarray(np.clip(np.rint(nb_alpha * 255.0), 0, 255).astype(np.uint8), "L").save(folder / "neighbours_mask.png")
        if eff_go_mask is not None:
            Image.fromarray(eff_go_mask.astype(np.uint8) * 255, "L").save(folder / "goes_too_mask.png")
        if prot_im is not None:
            prot_im.save(folder / "protect_mask.png")
        out_im, soft_m, report = whole_edit.join_edit(
            source,
            edited_rgba,
            protect=prot_im,
            neighbours=nb_alpha,
            goes_too=eff_go_mask,
            goes_too_boxes=go_boxes,
            source_goes_too=source_go,
            target_mask=tmask,
            draft_mask=dmask,
            draft_meta=dmeta,
            draft_base_dir=folder,
            target_label=tmeta.get("label"),
            new_thing_missing=bool(dmeta is not None and dmeta.get("found") is False),
            new_thing_label=(dmeta.get("label") if isinstance(dmeta, dict) else draft_el),
            op=op,
            spatial_hints=hints,
            pixel_art=j.get("pixel_art"),
            seam=seam,
            search_box=j.get("box"),
            return_draft_mask=True,
        )
        found_dmask = report.pop("_draft_mask", None)
        if found_dmask is not None and dmask is None:
            Image.fromarray(found_dmask.astype(np.uint8) * 255, "L").save(folder / "draft_mask.png")
        join_removed = report.pop("_removed_mask", None)
        removed_file = None
        if op == "remove":
            if join_removed is not None:
                Image.fromarray(np.asarray(join_removed, dtype=np.uint8), "L").save(folder / "removed.png")
                removed_file = "removed.png"
            else:
                removed_file = remove_shared._write_removed_mask(
                    folder, target_mask=tmask, goes_too_mask=eff_go_mask,
                    stays_mask=(nb_alpha >= 0.5) if nb_alpha is not None else None,
                )
        tight_im = report.pop("_tight_image", None)
        tight_rem = report.pop("_tight_removed_mask", None)
        if tight_im is not None:
            tight_im.save(folder / "tight_join.png")
            if op == "remove" and tight_rem is not None:
                Image.fromarray(np.asarray(tight_rem, dtype=np.uint8), "L").save(folder / "tight_join-removed.png")
        conn_im = report.pop("_connected_image", None)
        conn_rem = report.pop("_connected_removed_mask", None)
        if conn_im is not None:
            conn_im.save(folder / "connected_join.png")
            if op == "remove" and conn_rem is not None:
                Image.fromarray(np.asarray(conn_rem, dtype=np.uint8), "L").save(folder / "connected_join-removed.png")
        conn_ov = report.pop("_connected_extra_overlay", None)
        if conn_ov is not None:
            conn_ov.save(folder / "connected_extra_overlay.png")
        sheet_im = report.pop("_sheet_image", None)
        if sheet_im is not None:
            sheet_im.save(folder / "sheet.png")
        report["target"] = dict(tmeta)
        if removed_file:
            report["removed_mask"] = removed_file
        report["source_digest"] = source_digest
        if all_outlines:
            report["outlines"] = (
                all_outlines if folder == dest
                else remove_shared.carry_outlines(all_outlines, dest, folder)[0]
            )
        report["used_outlines"] = used_outlines
        whole_edit.persist_taken_changes(report, folder)
        if dmeta is not None:
            report["draft_target"] = dmeta
        if nb_names:
            report["neighbours_used"] = nb_names
        if go_names:
            report["goes_too_used"] = go_names
        if go_boxes:
            report["goes_too_boxes"] = go_boxes
        if region_notes:
            report["warnings"] = list(dict.fromkeys([*region_notes, *(report.get("warnings") or ())]))
        if tmask is None and op in ("remove", "replace"):
            msg = "The old thing was not marked, so its removal was not checked; give a box or element."
            report["old_thing_check"] = {"checked": False, "status": "not checked", "warning": msg}
            report["warnings"].append(msg)
        # Optional light pass with the picture's own model (…_own) through the same shared function as removal.
        if op in ("replace", "add") and j.get("own_model") is not False:
            import layer_fill_shared as lfs

            own_recipe = lfs.resolve_own_recipe(resolve(j["input"]), j.get("own_model"))
            if own_recipe is not None:
                hole_own = np.asarray(soft_m, dtype=np.uint8) >= 64
                if nb_alpha is not None:
                    hole_own = hole_own & (nb_alpha < 0.996)
                if hole_own.any():
                    own_rgb, own_info = lfs.run_own_light_pass(
                        np.asarray(out_im.convert("RGB"), dtype=np.uint8),
                        hole_own,
                        recipe=own_recipe,
                        prompt=(prompts or {}).get(folder) or j.get("prompt") or j.get("new_element") or "",
                        seed=int(j.get("seed", 17)),
                        stage=folder / "own_pass",
                        sid=f"{j['id']}_own",
                        priority=getattr(render, "priority", 3),
                    )
                    if own_rgb is not None:
                        own_joined, _, own_rep = whole_edit.join_edit(
                            source,
                            Image.fromarray(own_rgb, "RGB").convert("RGBA"),
                            protect=prot_im,
                            neighbours=nb_alpha,
                            goes_too=eff_go_mask,
                            goes_too_boxes=go_boxes,
                            target_mask=tmask,
                            draft_mask=dmask,
                            target_label=tmeta.get("label"),
                            op=op,
                            spatial_hints=hints,
                            pixel_art=j.get("pixel_art"),
                            seam=seam,
                            emit_tight=False,
                            emit_connected=False,
                        )
                        own_path = folder / f"{target.stem}_own.png"
                        own_joined.save(own_path)
                        own_info["path"] = own_path.name
                        own_info["fits"] = bool(own_rep.get("fits", True))
                    elif own_info.get("skipped"):
                        report["warnings"].append(
                            f"Left out the pass with the picture's own model ({own_info.get('checkpoint')}): {own_info.get('reason')}."
                        )
                    report["own_model_pass"] = own_info
            else:
                report["own_model_pass"] = {"used": False, "reason": "picture model not known"}
        soft_m.save(folder / "mask.png")
        (folder / "changes.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        out_im.save(target)
        if folder == dest:
            primary_answer = report.get("needs_answer")
    if primary_answer:
        raise whole_edit.NeedsEditAnswer(primary_answer)


def visual(j, dest, resolve, render):
    """With dest=None, build only the graph. Future media are checked again before POST."""
    kind = j["kind"]
    j = looklock.resolved(j, resolve)
    seam = seam_option.resolved(j, resolve) if kind == "edit" and dest is not None else "auto"      # before a drawing is paid for
    if kind == "edit":
        j = edit_recipe.apply(j)  # the measured masked recipe: context and prompt wording, per step overridable
    g = Graph()
    if (kind == "upscale" or (kind in profiles.REPAIR and profiles.repair_mode(j) in ("inpaint", "img2img"))) and "tile_size" in j and dest is not None:
        from refine import refine
        return refine(j, dest, resolve, render)
    if kind == "tile":
        if dest is None and j.get("redraw"):
            import tile_redraw
            return visual(tile_redraw.preview(j), None, resolve, render)
        return tile(j, dest, resolve, render=render)
    if (kind == "edit" or kind in profiles.REPAIR) and hand_repair.wanted(j):
        if dest is None:
            j = hand_repair.preview_step(j)
        else:
            return hand_repair.run(j, dest, resolve, render, visual, "edited.png" if kind == "edit" else "retouched.png")
    if kind in profiles.REPAIR and (recipe := repaint.repair_recipe(j)) is not None:
        if dest is None:
            return render(repaint.preflight_graph(recipe))
        return repaint.run_repair_recipe(recipe, dest, resolve, render)
    if dest is not None and (kind == "edit" or kind in profiles.REPAIR) and repaint.wanted(j):
        return repaint.run_cropped(j, dest, resolve, render, visual, "edited.png" if kind == "edit" else "retouched.png")
    if kind in (*profiles.DRAW, "pose") and ("views" in j or "base" in j):
        import design_views
        return design_views.run_views(j, dest, resolve, render)
    if "recolor" in j:
        return pixel_edits.recolor(j, dest, resolve)
    if "transform" in j:
        import element_transform
        return element_transform.run(j, dest, resolve)
    if kind == "edit" and pose_edits.which(j):
        return pose_edits.run(j, dest, resolve)
    if kind == "upscale":
        return _upscale(g, j, dest, resolve, render)
    if kind in ("cutout", "depth"):
        path = resolve(j["input"])
        img = g.load(path) if kind == "cutout" or not depth_map.small(j) else None
        if kind == "cutout":
            img = matte(g, img, {**j, "engine": "birefnet"})     # the one engine with a ComfyUI graph
        else:
            sky = None
            if "mask" in j and dest is not None:
                from PIL import Image

                with Image.open(resolve(j["mask"])) as mask, Image.open(path) as source:
                    sky = mask.convert("L")
                    if sky.size != source.size or sky.getbbox() is None:
                        raise ValueError("sky mask must match the input, white marks sky")
            clip = j.get("sky_clip", False) and "mask" not in j
            if depth_map.chosen(j):
                def distances():
                    exact = depth_image(g, img, j, sky_clip=clip, normalization="raw")
                    return render(g.save_float(exact))
                if dest is None:       # planning only looks at the graph
                    return None if depth_map.small(j) else distances()
                return depth_map.run(j, dest, path, sky, distances)
            img = depth_image(g, img, j, sky_clip=clip)
        raw = render(g.save(img))
        if kind == "cutout" and dest is not None and isinstance(raw, Path) and not j.get("_raw_cutout"):
            cleared = _keep_drawn_parts(raw, restore=False, haze=j.get("clean_haze", True))
            (dest / "haze.json").write_text(json.dumps({"haze_cleared_px": cleared}))
        if kind == "depth" and sky is not None:
            # DA3 Base has no sky head. In min_max depth, black is far.
            with Image.open(raw) as image:
                depth = image.convert("RGB")
            depth.paste((0, 0, 0), (0, 0, *depth.size), sky)
            depth.save(dest / "depth.png")
            return dest / "depth.png"
        return raw
    import edit_drafts

    if not j.get("prompt", "").strip() and not edit_drafts.draws(j):
        import remove_shared

        if not remove_shared.wanted(j):
            raise ValueError("prompt required")
    if kind == "edit" and j.get("keep_unchanged"):
        import remove_shared

        if remove_shared.wanted(j):
            if dest is None and not remove_shared.draws(j):
                return render(g.data)
            if dest is not None:
                from PIL import Image

                input_path = resolve(j["input"])
                with Image.open(input_path) as original:
                    source = original.convert("RGBA")
                protect = None
                if j.get("protect"):
                    with Image.open(resolve(j["protect"])) as marked:
                        protect = marked.convert("L")
                    if protect.size != source.size:
                        raise ValueError("Protect must match the source picture's size.")
                return remove_shared.run(j, dest, source, input_path, None, None, protect,
                                         priority=getattr(render, "priority", 3), resolve=resolve)
    if kind == "pose":
        return pose(j, dest, resolve, render)
    if kind in profiles.REPAIR:
        if dest is None:
            return render(repair_graph(j, Path(".")))
        return repair(j, dest, resolve, render)
    if dest is None and edit_drafts.draws(j):
        return render(g.data)
    engine = j.get("engine", profiles.default_engine(j))
    if kind == "edit" and not edit_drafts.draws(j) and engine not in ("klein", "qwenedit"):
        raise ValueError("edit uses klein or qwenedit. Use repair (mode=img2img) for anime or sdxl.")
    if engine == "qwenedit" and (j.get("regions") or j.get("tileable")):
        raise ValueError("qwenedit does not take regions or tileable")
    default = profiles.default_canvas_size({**j, "engine": engine})
    mask = None
    whole_selection = None
    input_path = resolve(j["input"]) if kind == "edit" and j.get("input") else None
    if input_path is not None and (dimensions := edit_source_size(input_path, planning=dest is None)):
        default = profiles.capped_canvas(dimensions)
    if kind == "edit" and dest is not None:
        from PIL import Image

        if not j.get("input"):
            raise ValueError("edit needs an input")
        with Image.open(input_path) as original:
            if pixel_edits.selected(j) and not j.get("keep_unchanged"):
                mask = repaint.soften(pixel_edits.selection(j, resolve, original.size), j.get("feather", 0))
                source = original.convert("RGBA")
            elif j.get("keep_unchanged"):
                source = original.convert("RGBA")
        if j.get("keep_unchanged"):
            import remove_shared
            import whole_edit

            prot_im = None
            if j.get("protect"):
                with Image.open(resolve(j["protect"])) as pim:
                    prot_im = pim.convert("L")
                if prot_im.size != source.size:
                    raise ValueError("Protect must match the source picture's size.")
            hints = list(j.get("spatial_hints") or ())
            if remove_shared.wanted(j):
                return remove_shared.run(j, dest, source, resolve(j["input"]), None, None, prot_im,
                                         priority=getattr(render, "priority", 3), resolve=resolve)
            import hashlib
            import layer_fill_shared as lfs
            import numpy as np

            op = j.get("operation", "edit")
            pre_tinfo = (
                {"source": "none", "op": "add", "label": j.get("new_element") or j.get("element") or "added thing"}
                if op == "add" else None
            )
            src_hash = hashlib.sha256(f"{source.width}x{source.height}:".encode())
            src_hash.update(source.tobytes())
            source_digest = src_hash.hexdigest()
            tmask, tmeta, stays_spec, goes_spec, _, _, _, prep_notes = remove_shared.resolve_outlines(
                j, resolve(j["input"]), source.size, dest,
                resolve=resolve, priority=getattr(render, "priority", 3),
                pre_target=None, pre_target_info=pre_tinfo, source_digest=source_digest,
            )
            all_outlines = tmeta.pop("_all_outlines", []) if isinstance(tmeta, dict) else []
            used_outlines = (
                tmeta.pop("_used_outlines", {"target": None, "stays": [], "goes_too": []})
                if isinstance(tmeta, dict)
                else {"target": None, "stays": [], "goes_too": []}
            )
            if isinstance(tmeta, dict):
                tmeta.setdefault("op", op)
            else:
                tmeta = {"source": "none", "op": op}
            hw = (source.size[1], source.size[0])
            _, nb_alpha, nb_names, _, nb_notes = lfs._resolve_region_specs(
                stays_spec, hw, role="stays", return_items=True,
            )
            go_mask, _, go_names, _, go_boxes, go_notes = lfs._resolve_region_specs(
                goes_spec, hw, role="goes_too", return_items=True, return_boxes=True,
            )
            prot_bool = (np.asarray(prot_im, dtype=np.uint8) >= 128) if prot_im is not None else None
            go_mask, nb_alpha, _, _, ov_note = lfs.resolve_stay_go_overlap(
                go_mask, nb_alpha, protect=prot_bool,
            )
            if ov_note:
                prep_notes.append(ov_note)
            clauses = []
            if nb_names:
                clauses.append(f"Keep {', '.join(nb_names)} exactly as it is.")
            if go_names:
                clauses.append(f"Include {', '.join(go_names)} with the edit.")
            if clauses:
                j = {**j, "prompt": f"{j.get('prompt', '').rstrip()} {' '.join(clauses)}".strip()}
            whole_selection = (
                source, prot_im, tmask, tmeta, hints, nb_alpha, go_mask, go_boxes,
                nb_names, go_names, list(dict.fromkeys([*prep_notes, *nb_notes, *go_notes])),
                all_outlines, used_outlines, source_digest,
            )
            if edit_drafts.draws(j):
                drawn, failed = edit_drafts.draw(
                    j, source, dest, resolve, getattr(render, "priority", 3),
                )
                _join_edit_drafts(j, dest, resolve, render, seam, whole_selection,
                                  {folder: path for folder, (_, path) in drawn.items()},
                                  prompts={folder: row["prompt"] for folder, (row, _) in drawn.items()})
                return edit_drafts.publish(source, dest, drawn, failed)
    w, h = size(j, default)
    model, clip, vae = g.weights(engine, j)
    if j.get("tileable"):
        if engine in ("klein", "zimage"):
            model = g("SeamlessTiling", model=model, tile_x=True, tile_y=True)
        vae = g("SeamlessTilingVAE", vae=vae, tile_x=True, tile_y=True)
    pos = g("CLIPTextEncode", clip=clip, text=_prompt(j)) if engine != "qwenedit" else None
    if engine == "qwenedit":
        from contract import generates_skeleton
        refs = [resolve(ref) for ref in ([j["input"]] if j.get("input") else []) + j.get("references", [])]
        if drawn := generates_skeleton(j):
            refs.append(skeleton(j, w, h, dest) if dest is not None else "control.png")
        samples = qwen_edit(g, j, model, clip, vae, refs, w, h,
                            grid_refs(j, refs, w, h, drawn=drawn, planning=dest is None))
    elif engine == "klein":
        distilled = profiles.is_distilled(j)
        psamp = profiles.profile_sampling(j)
        neg = (
            g("CLIPTextEncode", clip=clip, text=j.get("negative", ""))
            if not distilled
            else g("ConditioningZeroOut", conditioning=pos)
        )
        from contract import generates_skeleton
        refs = [resolve(ref) for ref in ([j["input"]] if j.get("input") else []) + j.get("references", [])]
        if drawn := generates_skeleton(j):
            refs.append(skeleton(j, w, h, dest) if dest is not None else "control.png")

        def encode(ref, grid=False):
            refimg = g.load(ref)
            refimg = at_size(g, refimg, w, h) if grid else g(
                "ImageScaleToTotalPixels",
                image=refimg,
                upscale_method="lanczos",
                megapixels=1.0,
                resolution_steps=16,
            )
            return g("VAEEncode", pixels=refimg, vae=vae)

        def attach(cond, latents):
            for latent in latents:
                cond = g("ReferenceLatent", conditioning=cond, latent=latent)
            return cond

        grid = grid_refs(j, refs, w, h, drawn=drawn, planning=dest is None)
        latents = [encode(ref, i in grid) for i, ref in enumerate(refs)]
        base = attach(pos, latents)
        neg = attach(neg, latents)
        pos = base
        for region in j.get("regions", []):
            # Keep the global image indices stable, including the pose.
            detail = base
            if "prompt" in region:
                detail = attach(g("CLIPTextEncode", clip=clip, text=region["prompt"]), latents)
            is_control = bool(region.get("control")) and not region.get("reference")
            ref = resolve(region["control"] if is_control else region["reference"])
            # A control is a map of the whole result, a reference shows a thing in a picture of its own.
            local = attach(detail, [encode(ref, is_control and on_result_grid(ref, w, h, planning=dest is None))])
            pos = regions.combine(g, pos, local, regions.mask(g, region, resolve),
                                  region.get("weight", region.get("strength", 1.0)))
        if "shift" in j:
            model = g("ModelSamplingAuraFlow", model=model, shift=float(j["shift"]))
        denoise = float(j.get("denoise", 1.0))
        defaults = graph_defaults("klein")
        req_steps = j.get("steps", psamp.get("steps", defaults["steps" if distilled else "base_steps"]))
        req_cfg = defaults["cfg"] if distilled else float(j.get("cfg", psamp.get("cfg", defaults["base_cfg"])))
        req_sched = j.get("scheduler", psamp.get("scheduler", defaults["scheduler"]))
        if denoise < 1.0 and j.get("input"):
            src_img = g(
                "ImageScale",
                image=g.load(resolve(j["input"])),
                width=w,
                height=h,
                upscale_method="lanczos",
                crop="disabled",
            )
            latent = g("VAEEncode", pixels=src_img, vae=vae)
            if req_sched != "flux2":
                sig = g("BasicScheduler", model=model, scheduler=req_sched, steps=req_steps, denoise=denoise)
            else:
                total_steps = max(req_steps, int(round(req_steps / max(0.05, denoise))))
                full_sig = g("Flux2Scheduler", steps=total_steps, width=w, height=h)
                split_sig = g("SplitSigmasDenoise", sigmas=full_sig, denoise=denoise)
                sig = [split_sig[0], 1]
        else:
            latent = g("EmptyFlux2LatentImage", width=w, height=h, batch_size=j.get("batch_size", 1))
            if req_sched != "flux2":
                sig = g("BasicScheduler", model=model, scheduler=req_sched, steps=req_steps, denoise=1.0)
            else:
                sig = g("Flux2Scheduler", steps=req_steps, width=w, height=h)
        guide = g("CFGGuider", model=model, positive=pos, negative=neg, cfg=req_cfg)
        sampler = g("KSamplerSelect", sampler_name=j.get("sampler", psamp.get("sampler", "euler")))
        noise = g("RandomNoise", noise_seed=j["seed"])
        samples = g(
            "SamplerCustomAdvanced",
            noise=noise,
            guider=guide,
            sampler=sampler,
            sigmas=sig,
            latent_image=latent,
        )
    elif engine == "zimage":
        defaults = graph_defaults("zimage")
        psamp = profiles.profile_sampling(j)
        model = g("ModelSamplingAuraFlow", model=model, shift=float(j.get("shift", psamp.get("shift", defaults["shift"]))))
        neg = (g("CLIPTextEncode", clip=clip, text=j["negative"]) if j.get("negative")
               else g("ConditioningZeroOut", conditioning=pos))
        latent = g("EmptySD3LatentImage", width=w, height=h, batch_size=j.get("batch_size", 1))
        samples = sampling(g, j, model, pos, neg, latent, engine)
    elif engine in repair_families.PICTURES:
        if j.get("input") or j.get("references"):
            raise ValueError("Use engine klein for reference images.")
        model, pos, neg = conditioned(g, j, engine, model, clip, pos)
        latent = g(repair_families.PICTURES[engine]["latent"], width=w, height=h, batch_size=j.get("batch_size", 1))
        samples = sampling(g, j, model, pos, neg, latent, engine)
    else:
        if j.get("input") or j.get("references"):
            raise ValueError("Use engine klein for reference images.")
        pos = regions.areas(g, j, clip, pos)
        neg = g("CLIPTextEncode", clip=clip, text=j.get("negative", ""))
        model, pos, neg = regions.guided(g, j, resolve, model, clip, pos, neg)
        latent = g("EmptyLatentImage", width=w, height=h, batch_size=j.get("batch_size", 1))
        samples = sampling(g, j, model, pos, neg, latent, engine)
    img = g("VAEDecode", samples=samples, vae=vae)
    if j.get("cutout") and j.get("cutout_engine", "birefnet") == "birefnet":
        img = matte(g, img)
    raw = render(g.save(img))
    if mask is None:
        if dest is not None and isinstance(raw, Path) and not j.get("keep_unchanged") and pixel_edits.keeps_source(j):
            from contract import batch_dirs

            for folder in batch_dirs(dest, j.get("batch_size", 1)):
                pixel_edits.keep_source(raw if folder == dest else folder / raw.name, resolve(j["input"]))
        if dest is not None and isinstance(raw, Path) and whole_selection is not None:
            from contract import batch_dirs

            drafts = {folder: folder / raw.name for folder in batch_dirs(dest, j.get("batch_size", 1))}
            _join_edit_drafts(j, dest, resolve, render, seam, whole_selection, drafts)
        if j.get("tileable") and j["tileable"] != "raw" and dest is not None:
            from contract import batch_dirs

            for folder in batch_dirs(dest, j.get("batch_size", 1)):
                target = raw if folder == dest else folder / raw.name
                _verify_or_repair_tile(target)
        if j.get("cutout") and dest is not None and isinstance(raw, Path):
            from contract import batch_dirs

            c_eng = j.get("cutout_engine", "birefnet")
            if c_eng != "birefnet":
                import cutout as cutout_mod
                items = [{"input": str(raw if folder == dest else folder / raw.name),
                          "out_rgba": str(raw if folder == dest else folder / raw.name),
                          "clean_haze": j.get("clean_haze", True)}
                         for folder in batch_dirs(dest, j.get("batch_size", 1))]
                cutout_mod.extract_batch(items, engine=c_eng)
                cleared = 0
            else:
                cleared = sum(_keep_drawn_parts(raw if folder == dest else folder / raw.name,
                                                restore=j.get("restore_drawn", False), haze=j.get("clean_haze", True))
                              for folder in batch_dirs(dest, j.get("batch_size", 1)))
            (dest / "haze.json").write_text(json.dumps({"haze_cleared_px": cleared}))
        if dest is not None and "optical_sizes" in j:
            from PIL import Image
            from contract import batch_dirs
            import optical

            for folder in batch_dirs(dest, j.get("batch_size", 1)):
                with Image.open(folder / raw.name) as icon:
                    optical.export(j, icon.convert("RGBA"), folder, resolve)
        if "ktx2" in j or "image_formats" in j:
            import webformats
            webformats.emit_image_companions(j, raw, color_space="srgb")
        return raw
    # Klein synthesizes the full canvas. Keep protected pixels and source alpha
    # exactly through the unified repaint masked paste.
    return repaint.finish_masked_selection(
        dest, source, raw, mask, "edited.png", batch_size=j.get("batch_size", 1)
    )


def skeleton_points(j, w, h):
    """The 18 joints of the step's pose in pixels of a w x h canvas, None for a hidden one."""
    points, scale = j.get("keypoints"), j.get("figure_scale", 0.86)
    if points is None:
        pose_name = j.get("pose", "stand_apy")
        points = pose_lib.project(pose_name, j["yaw"]) if "yaw" in j else pose_lib.POSES[pose_name]
        points, scale = pose_lib.on_canvas(points, w, h, scale), 1.0
    if len(points) != 18:
        raise ValueError("Use COCO18 normalized [x,y,confidence] points")
    return [(round((0.5 + (x - 0.5) * scale) * w), round((0.5 + (y - 0.5) * scale) * h)) if c > 0 else None
            for x, y, c in points]


def skeleton(j, w, h, dest):
    import colorsys

    import cv2
    import numpy as np
    from PIL import Image

    pts = skeleton_points(j, w, h)
    # Each limb is its own color. Include elbow and knee segments, eyes and ears.
    links = (
        (1, 2),
        (1, 5),
        (2, 3),
        (3, 4),
        (5, 6),
        (6, 7),
        (1, 8),
        (8, 9),
        (9, 10),
        (1, 11),
        (11, 12),
        (12, 13),
        (1, 0),
        (0, 14),
        (14, 16),
        (0, 15),
        (15, 17),
    )
    canvas = np.zeros((h, w, 3), np.uint8)
    rad = max(3, round(min(w, h) / 158))
    colors = [
        tuple(round(n * 255) for n in colorsys.hsv_to_rgb(i / 18, 1, 1))
        for i in range(18)
    ]
    for (a, b), rgb in zip(links, colors):
        if not pts[a] or not pts[b]:
            continue
        x, y = pts[a]
        u, v = pts[b]
        angle = math.degrees(math.atan2(v - y, u - x))
        cv2.ellipse(
            canvas,
            ((x + u) // 2, (y + v) // 2),
            (round(math.hypot(x - u, y - v) / 2), rad),
            angle,
            0,
            360,
            tuple(round(n * 0.6) for n in rgb),
            -1,
        )
    for pt, rgb in zip(pts, colors):
        if pt:
            cv2.circle(canvas, pt, rad, rgb, -1)
    path = dest / "control.png"
    Image.fromarray(canvas).save(path)
    return path


POSE_AREA = 1024 * 1024  # SDXL's training area. Far below it a figure falls apart into loose parts.


def pose_canvas(w, h):
    """The size SDXL draws a w x h figure at: small pictures are drawn at the training area and shrunk."""
    return tuple(repaint.work_size(w, h, POSE_AREA)) if w * h < 0.8 * POSE_AREA else (w, h)


def pose_words(j):
    """The named pose in words, or None when no pose words apply or the caller switched added words off."""
    words = pose_lib.WORDS.get(j.get("pose"))
    silent = not words or j.get("yaw") or j.get("added_words") is False
    return None if silent else f"A figure {words}:"


def pose_prompt(j):
    """The prompt with the named pose in words."""
    words = pose_words(j)
    return f"{words} {_prompt(j)}" if words else _prompt(j)


def added_words(j):
    """What Artpipe adds to this step's prompt, as the plan shows it, or None. `added_words: false` leaves it out."""
    if not isinstance(j.get("prompt"), str):
        return None
    if j["kind"] == "repaint" or j["kind"] in profiles.REPAIR:
        full = repaint.worded(j)
        return full if full != j["prompt"] else None
    if j["kind"] == "pose":
        return pose_words(j)
    return looklock.KEEP if keeps_look(j) else None


def pose(j, dest, resolve, render):
    g = Graph()
    want = size(j, (832, 1216))
    w, h = pose_canvas(*want)
    model, clip, vae = g.weights("sdxl", j)
    pos = g("CLIPTextEncode", clip=clip, text=pose_prompt(j))
    neg = g("CLIPTextEncode", clip=clip, text=j.get("negative", ""))
    cond, inverse = pos, neg
    if profiles.global_control(j):
        guide = resolve(j["control"]) if "control" in j else (
            skeleton(j, w, h, dest) if dest is not None else "control.png"
        )
        cond, inverse = regions.control(g, j, guide, pos, neg)
    model, cond, inverse = regions.guided(g, j, resolve, model, clip, cond, inverse)
    stage = j.get("reference_stage", "refine")
    initial_model = model
    if j.get("reference"):
        identity = regions.reference(g, model, j, resolve)
        if stage in ("initial", "both"):
            initial_model = identity
    latent = g("EmptyLatentImage", width=w, height=h, batch_size=j.get("batch_size", 1))
    samples = sampling(g, j, initial_model, cond, inverse, latent, "sdxl")
    if j.get("reference") and stage in ("refine", "both"):
        samples = sampling(
            g,
            dict(j, seed=j["seed"] + 1000),
            identity,
            pos,
            neg,
            samples,
            "sdxl",
            j.get("denoise", 0.36),
        )
    src = g("VAEDecode", samples=samples, vae=vae)
    if (w, h) != want:
        src = g("ImageScale", image=src, width=want[0], height=want[1], upscale_method="lanczos", crop="disabled")
    graph = g.save(matte(g, src) if j.get("cutout") else src)
    from contract import generates_skeleton

    if dest is None or j.get("batch_size", 1) > 1 or not generates_skeleton(j):
        raw = render(graph)
    else:
        import pose_check

        raw = pose_check.draw(j, skeleton_points(j, *want), dest, render, graph)
    if j.get("cutout") and dest is not None and isinstance(raw, Path):
        from contract import batch_dirs

        haze = j.get("clean_haze", True)
        cleared = sum(_keep_drawn_parts(raw if folder == dest else folder / raw.name, restore=False, haze=haze)
                      for folder in batch_dirs(dest, j.get("batch_size", 1)))
        for other in (*dest.glob("pass-*.png"), *dest.glob("try-*.png")):      # the tries of the pose check
            if other != raw:
                _keep_drawn_parts(other, restore=False, haze=haze)
        (dest / "haze.json").write_text(json.dumps({"haze_cleared_px": cleared}))
    return raw


def _outpaint_masks(size, pad, overlap, feather):
    return repaint.outpaint_masks(size, pad, overlap, feather)


def _extend_edges(image, pad):
    return repaint.extend_edges(image, pad)


def repair(j, dest, resolve, render):
    return repaint.run_legacy_repair(j, dest, resolve, render)


def work_size(j, mode, size):
    return repaint.repair_work_size(j, mode, size)


def repair_graph(j, dest, scale=1):
    return repaint.repair_graph(j, dest, scale)


def _keep_drawn_parts(path, *, restore=True, haze=True):
    """Write back what the matte dropped from a picture drawn on a plain backdrop, and clear alpha haze.

    Gives the number of pixels cleared.
    """
    import numpy as np
    from PIL import Image
    import cutout

    with Image.open(path) as image:
        if "A" not in image.getbands():
            return 0
        rgba = _np_rgba(image)
    whole = cutout.restore_drawn(rgba) if restore else None
    base = rgba if whole is None else whole
    cleaned = cutout.clean_rgba_haze(base) if haze else base
    if whole is not None or not np.array_equal(cleaned, rgba):
        Image.fromarray(cleaned).save(path)
    return cutout.haze_cleared(base[..., 3], cleaned[..., 3])


def _verify_or_repair_tile(path):
    from PIL import Image

    with Image.open(path) as image:
        metrics = seam_metrics(image)
        if not _has_seam(metrics):
            return metrics
        alpha = image.getchannel("A") if "A" in image.getbands() else None
        how = {}
        repaired = Image.fromarray(seamless(image, report=how))
        if alpha is not None:
            repaired.putalpha(alpha)
    repaired.save(path)
    with Image.open(path) as image:
        after = seam_metrics(image)
        if _has_seam(after):
            raise ValueError("Generated tileable image still has visible tiling seams")
        method = how.get("method", "periodic")
        record = {"repaired": True, "method": method, "before": metrics, "after": after,
                  "warning": f"Generated tileable image had a visible seam and was repaired via {method}."}
        (Path(path).parent / "tile_repair.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        return {**after, "repaired": True, "repair_method": method}


def _cut_things(a, limit=10):
    """Whether opposite edges show different things and not only a different light."""
    import numpy as np
    from scipy import ndimage

    for off in (a[0] - a[-1], a[:, 0] - a[:, -1]):
        fine = off - ndimage.gaussian_filter1d(off, max(2, len(off) / 32), axis=0, mode="nearest")
        if np.sqrt(np.mean(fine ** 2)) > limit:
            return True
    return False


def _make_tileable(image, *, report=None):
    """Periodic RGB correction without creating a new doubled edge band."""
    import numpy as np

    source = np.asarray(image.convert("RGB"))
    cand = _transform_make_tileable(image)
    doubled = (
        (np.array_equal(cand[0], cand[-1]) and not np.array_equal(source[0], source[-1]))
        or (np.array_equal(cand[:, 0], cand[:, -1]) and not np.array_equal(source[:, 0], source[:, -1]))
    )
    if doubled and not _cut_things(source.astype(np.float32)):
        # Soft corrections use the border cut when the FFT would lock a new flat band.
        if isinstance(report, dict):
            report["method"] = "blend_borders"
        return np.rint(_blend_borders(source.astype(np.float32)).clip(0, 255)).astype("uint8")
    return cand


def seamless(image, drift=12, *, report=None):
    """Periodic RGB array. The smooth correction keeps every detail, but where opposite edges show different
    things, such as a joint and a brick, it tints the whole picture or smears them. Then the borders are cut anew."""
    import numpy as np
    from PIL import Image
    import flat_pixel

    source = image.convert("RGB")
    method, fixed = "blend_borders", None
    rgb = np.asarray(source)
    cut = _cut_things(rgb.astype(np.float32))
    pixel = flat_pixel.analyze_style(rgb)["kind"] == "pixel_art"
    if (pixel or not cut) and not _has_seam(seam_metrics(source)):
        # A periodic tile already has a natural wrap step; do not lock its opposite edges together.
        method, fixed = "periodic", np.asarray(source).copy()
    elif pixel:
        method = "hard_cut"
        fixed = _blend_borders(rgb.astype(np.float32), broad=False, hard=True).astype(np.uint8)
    elif not cut:
        how = {}
        cand = _make_tileable(source, report=how)
        grid = [np.asarray(x.resize((6, 6), Image.Resampling.BOX), dtype=float) for x in (source, Image.fromarray(cand))]
        if np.abs(grid[1] - grid[0]).max() <= drift:
            method, fixed = how.get("method", "periodic"), cand
    if isinstance(report, dict):
        report["method"] = method
    return fixed if fixed is not None else np.rint(_blend_borders(np.asarray(source, dtype=np.float32)).clip(0, 255)).astype("uint8")


def _cut_line(cost, closed=False):
    """The cheapest line through `cost`, one column for each row, moving at most one column a row."""
    import numpy as np

    def walk(first=None):
        total = cost.astype(np.float64).copy()
        if first is not None:
            total[0, np.arange(cost.shape[1]) != first] = np.inf
        for y in range(1, len(total)):
            above = np.pad(total[y - 1], 1, constant_values=np.inf)
            total[y] += np.minimum(np.minimum(above[:-2], above[1:-1]), above[2:])
        line = np.empty(len(total), int)
        line[-1] = total[-1].argmin() if first is None else first
        for y in range(len(total) - 2, -1, -1):
            low = max(line[y + 1] - 1, 0)
            line[y] = low + total[y, low:line[y + 1] + 2].argmin()
        return line
    line = walk()
    # Where the picture already repeats, the line has to meet itself at its two ends.
    return walk(int(line[0])) if closed else line


def _blend_borders(a, broad=True, *, hard=False):
    """Cover the borders with a copy shifted by half, cut along the line where the two differ least.

    A wide fade shows both at once, as ghosts of stones between the stones. Only the broad colour (`broad`) fades."""
    import numpy as np
    from scipy import ndimage

    for axis in (1, 0):  # the copy has its own seam in the middle, where the original covers it
        a = a if axis else a.swapaxes(0, 1)
        n = a.shape[1]
        copy = np.roll(a, n // 2, 1)
        differ = ndimage.gaussian_filter(np.square(a - copy).sum(-1), 1.0, mode="nearest")
        near, far = max(1, n // 32), max(3, n * 3 // 16)
        x = np.arange(n)[None]
        left = near + _cut_line(differ[:, near:far], closed=not axis)
        right = n - 1 - near - _cut_line(differ[:, ::-1][:, near:far], closed=not axis)
        soft = max(1.0, n / 512)
        keep = np.clip(np.minimum(x - left[:, None], right[:, None] - x) / (2 * soft) + .5, 0, 1)[..., None]
        if hard:
            keep = (keep >= 0.5).astype(np.float32)
        fine, over = a, copy
        out = 0
        if broad:
            wide = (0, n / 24, 0) if len(a) < 8 else (n / 24, n / 24, 0)
            low = ndimage.gaussian_filter(a, wide, mode="nearest")
            low_copy = np.roll(low, n // 2, 1)
            edge = np.clip(np.minimum(x, n - 1 - x) / (n * .25), 0, 1)
            fade = (edge * edge * (3 - 2 * edge))[..., None]
            fine, over, out = a - low, copy - low_copy, low * fade + low_copy * (1 - fade)
        a = out + fine * keep + over * (1 - keep)
        a = a if axis else a.swapaxes(0, 1)
    return a


def _tile_cutout(rgba):
    """Repeat a picture with holes, such as a grate or leaves. A shape that stays clear of the border is kept."""
    import numpy as np
    from tile_period import crop_repeat
    from upscale import bleed

    solid = np.asarray(bleed(rgba))[..., :3]  # colours hidden under clear pixels must not reach the result
    cropped = crop_repeat(np.dstack((solid, rgba[..., 3])))
    if cropped is not None:
        return cropped
    a = np.dstack((solid, rgba[..., 3])).astype(np.float32)
    a[..., :3] *= a[..., 3:] / 255
    if _has_seam(seam_metrics(a, channels="all")) or _cut_things(a):
        a = _blend_borders(a, broad=False)
    a[..., :3] = np.where(a[..., 3:] > 0, a[..., :3] * 255 / np.maximum(a[..., 3:], 1e-6), solid)
    return np.rint(a.clip(0, 255)).astype("uint8")


def tile(j, dest, resolve, *, preserve_size=False, render=None):
    import json
    import numpy as np
    from PIL import Image

    if "field" in j:
        import surface_fields
        path = resolve(j["input"]) if "input" in j else None
        size = j.get("size")
        if size is None:
            with Image.open(path) as source:
                size = source.size
        field, pixels = surface_fields.generate(j["field"], size, j["seed"], path)
        (dest / "field.json").write_text(json.dumps(surface_fields.derivatives(field), indent=2))
        out = dest / "albedo.png"
        im = Image.fromarray(pixels)
        im.save(out)
        im.thumbnail((512, 512))
        Image.fromarray(np.tile(np.asarray(im.convert("RGB")), (2, 2, 1))).save(dest / "repeat-check.png")
        if "ktx2" in j or "image_formats" in j:
            import webformats
            webformats.emit_image_companions(j, out, color_space="linear" if pixels.ndim == 2 else "srgb")
        return out

    notes = []
    with Image.open(resolve(j["input"])) as raw:
        source = depth_map.eight_bit(raw)
        rgba = np.asarray(source.convert("RGBA"))
        if not preserve_size and rgba[..., 3].min() < 255:
            pixels = _tile_cutout(rgba)
            if j.get("redraw"):
                notes.append("A picture with holes is not redrawn. Its border was cut.")
        else:
            pixels = None
            if not preserve_size:
                from tile_period import crop_repeat

                pixels = crop_repeat(rgba[..., :3])
            if pixels is None and j.get("redraw"):
                import tile_redraw
                pixels, notes = tile_redraw.run(j, rgba[..., :3], dest, resolve, render)
            if pixels is None:
                repair = {}
                pixels = seamless(source, report=repair)
                if repair.get("method") == "hard_cut":
                    seam = seam_metrics(pixels, channels="all")
                    if _has_seam(seam):
                        notes.append(
                            f"A seam is still visible in albedo.png with its exact palette "
                            f"(mean wrap step {255 * seam['h_seam']:.2f}/255 across columns and "
                            f"{255 * seam['v_seam']:.2f}/255 across rows). Inspect repeat-check.png. "
                            "No pixel-tile command redraws the cross in the middle of the shifted tile "
                            "while preserving these exact colours."
                        )
                if not notes and _cut_things(np.asarray(source.convert("RGB"), dtype=np.float32)):
                    notes.append("Things at the border differ from side to side, so it was cut where that shows least. "
                                 "Some of them may look chopped. redraw=true uses a model on a card to generate whole ones there.")
    if notes:
        (dest / "notes.json").write_text(json.dumps(notes))
    Image.fromarray(pixels).save(dest / "albedo.png")
    small = Image.fromarray(pixels)
    small.thumbnail((512, 512))
    Image.fromarray(np.tile(np.asarray(small), (2, 2, 1))).save(
        dest / "repeat-check.png"
    )
    out = dest / "albedo.png"
    if "ktx2" in j or "image_formats" in j:
        import webformats
        webformats.emit_image_companions(j, out, color_space="srgb")
    return out
