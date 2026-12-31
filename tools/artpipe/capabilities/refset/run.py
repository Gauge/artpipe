"""Generate a reference set: canonical front first, then every selected image from it."""
import json
import shutil
import zlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

import refrig
import refset
import step_cache
import visual
from .plan import SHEET_VIEWS, TURN_ENGINES, _context, turn_engine

VIEW_INPUTS = {45: "input_three_quarter", 90: "input_side", 180: "input_back"}
def _make_sheets(step, spec, style, dest, scratch, resolve, render, n, description, detector):
    """n turnaround sheets from body_front, split and assigned: {view name: [figure records]}."""
    import refpose
    detector = detector or refpose.DWPose()
    out = {name: [] for name in SHEET_VIEWS}
    (dest / "sheets").mkdir(exist_ok=True)
    for k in range(n):
        seed = _seed(step["seed"] + step.get("seed_offset", 0) + k, "turnaround_sheet")
        job = refset.sheet_job(spec, style, ref=str(dest / "body_front.png"), seed=seed, description=description)
        work = scratch / f"sheet-{k}"
        work.mkdir(exist_ok=True)
        raw_path = visual.visual(job, work, resolve, render)
        leaf = f"sheets/{k}.png"
        Image.open(raw_path).convert("RGBA").save(dest / leaf)
        with Image.open(dest / leaf) as im:
            figs = refset.split_figures(np.asarray(im.convert("RGBA"), dtype=np.uint8), expected=3)
        if not figs:
            continue
        side = figs[1]
        det = detector(np.ascontiguousarray(side[..., :3]),
                       fallback_box=[0, 0, side.shape[1], side.shape[0]])
        body = det["body"]
        ears = [body[n][0] for n in ("l_ear", "r_ear") if n in body]
        if "nose" in body and ears:
            facing_left = body["nose"][0] < sum(ears) / len(ears)
            out["body_side" if facing_left else "body_side_right"].append(
                {"rgba": side, "seed": seed, "job": job, "sheet": leaf})
        out["body_back"].append({"rgba": figs[2], "seed": seed, "job": job, "sheet": leaf})
    return out


ARMS_PROMPT = ("Change only the masked area of image 1. Move both arms into the pose of the skeleton in image 2: "
               "arms straight and angled down and away from the body, palms facing the thighs. Each hand is open "
               "and relaxed with five separate fingers, slightly spread. The arms keep exactly what image 1 shows "
               "on them, the same bare skin, sleeves or gloves, and nothing is added to them. Where the arms and "
               "hands used to be, continue the clothing, hair and body exactly as they are drawn around the mask. "
               "Keep the rendering, lighting, colours and everything outside the mask identical.")
# The style facts stay out of this prompt: the edit keeps the input's rendering, and fabric words
# in them ("lace, ruffle") made every seed dress the bare arms in sleeves.


def _brief_pose(image, spec, brief):
    """The front's skeleton takes the arm angles of the brief's pose role (its other facts stay)."""
    import refbrief_job
    facts = refbrief_job.arm_facts(brief[0])
    pose = refset.pose_of(image, spec)
    if not facts or not isinstance(pose, dict) or "skeleton" not in pose:
        return image
    base = pose.get("facts") or refrig.POSES[pose["skeleton"]]
    return {**image, "pose": {**pose, "facts": {**base, **facts}}}


def _arms_setup(step, spec, image, size, record, dest, resolve):
    """Plant the approved front on the shared canvas, detect its arms, and write the edit mask."""
    import refpose
    with Image.open(resolve(step["input"])) as im:
        rgba = np.asarray(im.convert("RGBA"), dtype=np.uint8)
    placed, _, final, _ = refset.place_full_body(rgba, size, spec)
    placed_path = dest / "control" / "arms_input.png"
    Image.fromarray(np.asarray(placed, dtype=np.uint8), "RGBA").convert("RGB").save(placed_path)
    rgb = np.ascontiguousarray(np.asarray(Image.open(placed_path).convert("RGB")))
    det = refpose.DWPose()(rgb, fallback_box=final["bbox"])
    mask, rec, old_only = refset.arms_edit_plan(det, record, size, final.get("height_px") or size[1] * 0.86, rgb=rgb)
    colour = rec.pop("arm_colour", None)
    mask_path = dest / "control" / "arms_mask.png"
    Image.fromarray((mask * 255).astype(np.uint8)).save(mask_path)
    return {"input": str(placed_path), "mask": str(mask_path), "skeleton": str(dest / "control" / "body_front.png"),
            "record": rec, "height": final.get("height_px") or size[1] * 0.86, "old_only": old_only,
            "colour": colour}


TURN_VIEWS = {45: "a view turned 45 degrees from the front, showing more of the character's left side, the face "
                  "turned toward image left",
              90: "a left side profile view at exactly 90 degrees, the face pointing toward image left",
              135: "a view from behind and to the character's left, turned 135 degrees from the front",
              180: "a back view, seen directly from behind",
              225: "a view from behind and to the character's right, turned 225 degrees from the front",
              270: "a right side profile view at exactly 90 degrees, the face pointing toward image right",
              315: "a view turned 45 degrees from the front, showing more of the character's right side, the face "
                   "turned toward image right"}
TURN_PROMPT = ("Image 1 shows the character in a front view, facing the camera. Rotate the camera {deg} degrees around "
               "the character so the result is {view}. Keep exactly the same character, outfit and rendering style: "
               "same face, hair, accessories, colours and proportions, with one-sided details on the same side of "
               "the body, and hair and other hanging parts the same length as in image 1. Same standing pose, "
               "same figure size and feet position on the canvas, full body from head to feet, plain white "
               "background, same soft studio lighting.")
# Engines per view for turn_method direct_edit, from 3-seed comparisons of single edits of the front:
# Klein gets 45 and 90 degree angles right (5 of 6 within 15 degrees) but splits the skirt on backs;
# Qwen-Image-Edit gives the cleanest backs (2 of 3) but over-rotates at 45 and 90.
# At 135/225 Qwen turned all the way to a straight back (3 of 3), so Klein makes those and the
# front_on_back check guards their backs.
# With an accepted side view (canon_side), back-facing turns are Klein edits of the front with the side
# as image 2. Edits of the front alone drew the twin tails down to the hem on the back (Qwen 6 of 6,
# with or without the side), while Klein with the side ended them where the front and side do (3 of 3).
TURN_SIDE_PROMPT = ("Image 1 shows the character in a front view, facing the camera. Image 2 shows the same character "
                    "from the side. Rotate the camera {deg} degrees around the character so the result is {view}. "
                    "Keep exactly the same character, outfit and rendering style: same hair, accessories, colours and "
                    "proportions. The hair is the same length as in images 1 and 2: each hanging part ends at the "
                    "same height as in those images. Same standing pose, same figure size and feet position on the "
                    "canvas, full body from head to feet, plain white background, same soft studio lighting.")

HAND_PROMPT = ("Change only the masked area of the image. Redraw the hand as an open, relaxed hand with five "
               "separate slender fingers and a thumb, fingers together and gently curved, palm turned toward the "
               "body, matching the arm it belongs to. Keep the arm, the rendering, lighting, colours and the "
               "background identical.")


HAND_REF_PROMPT = ("Change only the masked area of image 1. Redraw the hand so it matches the hand in image 2, the "
                   "character's design: the same hand shape, finger spread and palm direction, five separate "
                   "fingers, and the same colours, so a bare hand stays bare skin. Keep the arm, the rendering, "
                   "lighting and the background of image 1 identical.")


def _hand_pass(image, record, height_px, seed, work, resolve, render, engine="klein", refs=None):
    """Close-up masked edit of each hand at 1024 px via unified `repaint.repaint_hand_patches`."""
    import repaint

    return repaint.repaint_hand_patches(
        image,
        refset.hand_patches(record, height_px),
        seed,
        work,
        resolve,
        render,
        engine=engine,
        refs=refs,
        hand_prompt=HAND_PROMPT,
        hand_ref_prompt=HAND_REF_PROMPT,
    )


def _keep_record(step, spec, size, record, dest, resolve):
    import refpose
    with Image.open(resolve(step["input"])) as im:
        rgba = np.asarray(im.convert("RGBA"), dtype=np.uint8)
    placed, _, final, _ = refset.place_full_body(rgba, size, spec)
    rgb = np.ascontiguousarray(np.asarray(Image.fromarray(np.asarray(placed, dtype=np.uint8), "RGBA").convert("RGB")))
    return refset.input_record(refpose.DWPose()(rgb, fallback_box=final["bbox"]), record)


def _seed(base, name):
    return int(base) + zlib.crc32(name.encode()) % 100000


def _save_rgba(arr, path):
    Image.fromarray(np.asarray(arr, dtype=np.uint8), "RGBA").save(path)


def _head_crop(body_png: Path, record: dict, size, out: Path) -> Path:
    with Image.open(body_png) as im:
        img = im.convert("RGB")
    box = refset.head_box(record, img.size)
    crop = img.crop(box)
    side = max(crop.size)
    square = Image.new("RGB", (side, side), img.getpixel((2, 2)))
    square.paste(crop, ((side - crop.width) // 2, (side - crop.height) // 2))
    square.resize(tuple(size), Image.Resampling.LANCZOS).save(out)
    return out


BRIEF_CROPS = {"face": "a close-up of the character's face, for the face only",
               "expression": "a close-up for the facial expression only; do not copy its drawing style, colours or hair",
               "style": "a detail of the art style reference, for its rendering only"}


def _brief_refs(step, brief, resolve):
    """Role-labelled images for a front made from the brief: the input (the pose and outfit source),
    the brief's other sources, then any requested close-up crops (brief_crops)."""
    import refbrief_job

    doc, home = brief
    images = refbrief_job.sources(doc, home, "front")
    given = str(resolve(step["input"]))
    first = next((im for im in images if Path(im["path"]).resolve() == Path(given).resolve()), None)
    ordered = ([first] if first else []) + [im for im in images if im is not first]
    roles = refbrief_job.image_roles(ordered)
    refs = [(im["path"], role) for im, role in zip(ordered, roles)]
    if first is None:
        refs.insert(0, (given, "the character reference for its pose and outfit layout"))
    crops = refbrief_job.crops(doc, home)
    for key in step.get("brief_crops") or ():
        if key not in crops:
            raise ValueError(f"brief_crops: the brief has no {key} crop (has {', '.join(sorted(crops))})")
        refs.append((crops[key], BRIEF_CROPS[key.split(":")[0]]))
    return refs


def _brief_job(step, brief, image, spec, style, refs, seed, size, description):
    """One generation job for body_front from the brief: role-labelled images and targets as text.
    brief_images false: text and targets only (no image inputs, no skeleton).
    front_settings (variant, distill, steps, cfg) go onto the image edit unchanged."""
    import refbrief_job

    facts = spec["facts"]
    images = step.get("brief_images", True)
    roles = [role for _, role in refs] if images else []
    text = refbrief_job.front_prompt(
        brief[0], roles, view_words=facts["views"]["0"], framing=facts["framing"]["full_body"],
        background=facts["background"][image.get("background", spec["defaults"]["background"])],
        skeleton=bool(images and refs and "skeleton" in refs[-1][1]), extra=description,
        hex_codes=step.get("brief_hex", True),
        # The view's own expression (neutral for body_front); the brief's expression role is for expression images.
        expression=facts["expressions"][image.get("expression", spec["defaults"]["expression"])])
    job = {"engine": style["engine"], "prompt": text, "seed": int(seed), "size": list(size)}
    if not images:
        return {"kind": "character", **job}
    if style["engine"] == "qwenedit" and len(refs) > 3:
        raise ValueError(f"qwenedit takes at most three images; the brief gives {len(refs)} (drop brief_crops or control)")
    job.update(kind="edit", input=refs[0][0], _in_place=False, **(step.get("front_settings") or {}))
    if len(refs) > 1:
        job["references"] = [path for path, _ in refs[1:]]
    return job


def run(step, dest, resolve, render):
    spec, style, chosen = _context(step, resolve)
    brief = None
    import refbrief_job
    if step.get("brief"):
        brief = refbrief_job.load(resolve(step["brief"]))
    fitted, detector = {}, None
    if step.get("proportions_from", "input") == "input":
        import refpose
        detector = refpose.DWPose()
        fitted, _ = refpose.fit_image(resolve(step.get("canon_body") or step["input"]), detector)

    def make_props(fit):
        return refrig.proportions({**style.get("proportions", {}), **fit, **(step.get("proportions") or {})})

    props = make_props(fitted)
    fits = {"input" if not step.get("canon_body") else "canon_body": fitted}
    description, told = step.get("description") or "", {"by": "caller"}
    if not description.strip() and brief is None:
        told = refset.read_description(resolve(step["input"]))
        description = told.get("text", "")
    use_control = step.get("control", True)
    matte = step.get("matte", True)
    background = tuple(spec["defaults"]["background_rgb"])
    (dest / "control").mkdir(exist_ok=True)
    scratch = dest / "_raw"
    scratch.mkdir(exist_ok=True)
    records, front_scale, front_record, sheets = [], None, None, None
    canon = {"body_front": step.get("canon_body"), "head_front": step.get("canon_head")}
    n_cand = int(step.get("candidates", 1))
    for image in chosen:
        name, cam = image["name"], image["camera"]
        framing = cam["framing"]
        size = refset.size_of(image, spec)
        if brief is not None and name == "body_front" and not canon.get(name):
            image = _brief_pose(image, spec, brief)
        ctl, kp = refset.control(image, spec, props)
        if ctl is not None:
            Image.fromarray(ctl).save(dest / "control" / f"{name}.png")
        from_brief = (brief is not None and name == "body_front" and not canon.get(name)
                      and step.get("front_method", "generate") == "generate")
        if from_brief:
            refs = _brief_refs(step, brief, resolve)
        elif name == "body_front":
            refs = [(step["input"], "the character reference")]
        elif name == "head_front":
            crop = _head_crop(dest / "body_front.png", front_record, size, dest / "control" / "head_source.png")
            refs = [(str(crop), "a close-up of the character's head"),
                    (step["input"], "the original character reference, for face and hair details only")]
        else:
            source = refset.SOURCE[framing]
            refs = [(str(dest / f"{source}.png"), "the character reference")]
        view_key = VIEW_INPUTS.get(int(cam["yaw"]) % 360)
        if (step.get("input_views", True) and framing in ("full_body", "head") and view_key and step.get(view_key)
                and image.get("pose", spec["defaults"]["pose"]) == spec["defaults"]["pose"]):
            refs.append((step[view_key], "the same character seen from this angle, for details only; "
                                         "keep the art style of image 1"))
        if use_control and ctl is not None and not (from_brief and not step.get("brief_images", True)):
            refs.append((str(dest / "control" / f"{name}.png"), "a pose skeleton"))
        arms = None
        keep = name == "body_front" and step.get("front_method") == "keep" and not canon.get(name)
        # Standing views of a kept arms-down front: the arms hang at the sides as the input has them,
        # so the arm joints, hands and arm colour are not measured against the rig.
        sides = (step.get("front_method") == "keep" and image["group"] == "body" and framing == "full_body"
                 and image.get("pose", spec["defaults"]["pose"]) == spec["defaults"]["pose"])
        if keep:   # the input is the front as it is; its own joints are the requested pose
            kp = _keep_record(step, spec, size, kp, dest, resolve)
        if name == "body_front" and step.get("front_method") == "arms_edit" and not canon.get(name):
            arms = _arms_setup(step, spec, image, size, kp, dest, resolve)
            kp = arms["record"]
        entry = {"name": name, "file": f"{name}.png", "group": image["group"], "purpose": image["purpose"],
                 "camera": {**cam, "projection": "orthographic", "size": list(size)},
                 "pose": image.get("pose", spec["defaults"]["pose"]),
                 "expression": image.get("expression", spec["defaults"]["expression"]) if framing in ("head", "full_body") else None,
                 "outfit": image.get("outfit", spec["defaults"]["outfit"]),
                 "consistency": image.get("consistency"), "background_rgb": list(background),
                 # A kept front shows the hands only as the input does, often hidden in the clothing.
                 "visible": [v for v in image.get("visible", []) if not (sides and "hand" in v)],
                 "references": [{"role": role, "path": str(p)} for p, role in refs],
                 "keypoints": kp and {k: kp[k] for k in ("body", "foot", "l_hand", "r_hand", "guides") if k in kp},
                 "control": f"control/{name}.png" if ctl is not None else None}
        if sides:
            entry["arms_at_sides"] = True
        if image.get("subject"):
            entry["subject"] = image["subject"]
        if image.get("vrm_preset"):
            entry["vrm_preset"] = image["vrm_preset"]
        given = canon.get(name) or (step["input"] if keep else None)
        cands = []
        from_sheet = []
        if step.get("turnaround_sheet") and name in SHEET_VIEWS and not given and style.get("sheet_lora") \
                and image.get("pose", spec["defaults"]["pose"]) == spec["defaults"]["pose"]:
            if sheets is None:
                sheets = _make_sheets(step, spec, style, dest, scratch, resolve, render, n_cand, description,
                                      detector)
            from_sheet = sheets.get(name, [])
        plan = from_sheet + [None] * max(0, (1 if given else n_cand) - len(from_sheet))
        cutout_eng = step.get("cutout_engine") or "birefnet"
        edit_sampling = {k: step[k] for k in ("steps", "sampler", "scheduler", "cfg") if step.get(k) is not None}
        for k, sheet_fig in enumerate(plan):
            seed = _seed(step["seed"] + step.get("seed_offset", 0) + k, name)
            if sheet_fig is not None:
                raw, seed, job = sheet_fig["rgba"], sheet_fig["seed"], sheet_fig["job"]
                job = {**job, "sheet": sheet_fig["sheet"]}
            elif given:
                kept_path = given
                if keep and matte:   # a kept input gets the same matte as generated images
                    cut = scratch / f"{name}-{k}-cut"
                    cut.mkdir(exist_ok=True)
                    kept_path = visual.visual({"kind": "cutout", "engine": cutout_eng, "input": str(resolve(given))}, cut, resolve, render)
                with Image.open(resolve(kept_path)) as im:
                    raw = np.asarray(im.convert("RGBA"), dtype=np.uint8)
                job = {"prompt": "(accepted canonical image supplied as input)", "loras": []}
                if keep:
                    job["method"] = "keep"
            elif (step.get("turn_method") == "direct_edit" and image["group"] == "body" and framing == "full_body"
                  and int(cam["yaw"]) % 360 in TURN_ENGINES
                  and image.get("pose", spec["defaults"]["pose"]) == spec["defaults"]["pose"]):
                # One edit of the accepted front per view (back turns add the accepted side, if given).
                yaw = int(cam["yaw"]) % 360
                edit_eng = turn_engine(step, yaw)
                job = {"kind": "edit", "engine": edit_eng, "seed": seed, "input": str(dest / "body_front.png"),
                       "size": list(size), "prompt": TURN_PROMPT.format(deg=min(yaw, 360 - yaw), view=TURN_VIEWS[yaw]), **edit_sampling}
                if step.get("canon_side") and 90 < yaw < 270:
                    job.update(references=[str(resolve(step["canon_side"]))],
                               prompt=TURN_SIDE_PROMPT.format(deg=min(yaw, 360 - yaw), view=TURN_VIEWS[yaw]))
                work = scratch / f"{name}-{k}"
                work.mkdir(exist_ok=True)
                edited = visual.visual(job, work, resolve, render)
                if matte:
                    cut = scratch / f"{name}-{k}-cut"
                    cut.mkdir(exist_ok=True)
                    edited = visual.visual({"kind": "cutout", "engine": cutout_eng, "input": str(edited)}, cut, resolve, render)
                with Image.open(edited) as im:
                    raw = np.asarray(im.convert("RGBA"), dtype=np.uint8)
                job["method"] = "direct_edit"
            elif arms is not None:
                # Re-pose only the arms of the approved front via unified `repaint.run_arms_repaint`.
                import repaint

                arms_eng = step.get("engine") or "klein"
                arms_prompt = ARMS_PROMPT + (f" The character: {description}" if description else "")
                job = {"kind": "edit", "engine": arms_eng, "seed": seed, "input": arms["input"],
                       "references": [arms["skeleton"]], "mask": arms["mask"], "size": list(size), "feather": 4,
                       "prompt": arms_prompt, **edit_sampling}
                work = scratch / f"{name}-{k}"
                edited = repaint.run_arms_repaint(
                    arms, size, seed, arms_prompt, work, resolve, render, engine=arms_eng, feather=4,
                    **({"sampling": edit_sampling} if edit_sampling else {}),
                )
                with Image.open(edited) as im:
                    left = refset.leftover_arms(np.asarray(im.convert("RGB")), arms["old_only"], arms["colour"],
                                                arms["height"])
                job["arms_leftover"] = None if left is None else round(left, 3)
                if step.get("hand_pass", True):
                    hand_refs = (refbrief_job.hand_crops(brief[0], brief[1], dest / "control")
                                 if brief is not None and step.get("brief_hands", False) else None)
                    edited = _hand_pass(edited, arms["record"], arms["height"], seed, work, resolve, render,
                                        step.get("hand_engine") or arms_eng, hand_refs)
                    job["hand_references"] = {k: str(v) for k, v in (hand_refs or {}).items()}
                if matte:
                    cut = scratch / f"{name}-{k}-cut"
                    cut.mkdir(exist_ok=True)
                    edited = visual.visual({"kind": "cutout", "engine": cutout_eng, "input": str(edited)}, cut, resolve, render)
                with Image.open(edited) as im:
                    raw = np.asarray(im.convert("RGBA"), dtype=np.uint8)
                job["method"] = "arms_edit"
            elif from_brief:
                job = _brief_job(step, brief, image, spec, style, refs, seed, size, description)
                for key, value in edit_sampling.items():
                    job.setdefault(key, value)
                if matte:
                    job.update(cutout=True, cutout_engine=cutout_eng)
                work = scratch / f"{name}-{k}"
                work.mkdir(exist_ok=True)
                raw_path = visual.visual(job, work, resolve, render)
                with Image.open(raw_path) as im:
                    raw = np.asarray(im.convert("RGBA"), dtype=np.uint8)
                job["method"] = "brief" if step.get("brief_images", True) else "brief_text"
            else:
                if (style["engine"] == "klein" and framing == "full_body" and int(cam["yaw"]) % 360 == 180
                        and refs[0][0] == str(dest / "body_front.png")):
                    turned = dest / "control" / "body_front_mirrored.png"
                    with Image.open(refs[0][0]) as im:
                        ImageOps.mirror(im).save(turned)
                    refs[0] = (str(turned), "the character reference, mirrored so that a one-sided detail already lies on the "
                                            "side of the picture where the back view shows it")
                    if k == 0:      # the first candidate becomes the picture
                        entry["references"][0] = {"role": refs[0][1], "path": refs[0][0]}
                job = refset.job(image, spec, style, refs=refs, seed=seed, description=description,
                                 use_view_lora=step.get("view_lora", False) and int(cam["yaw"]) % 360 != 0,
                                 convert=name in ("body_front", "head_front"))
                job.update(edit_sampling)
                if matte and framing != "swatch":
                    job.update(cutout=True, cutout_engine=cutout_eng)
                work = scratch / f"{name}-{k}"
                work.mkdir(exist_ok=True)
                raw_path = visual.visual(job, work, resolve, render)
                with Image.open(raw_path) as im:
                    raw = np.asarray(im.convert("RGBA"), dtype=np.uint8)
            cand = {"seed": None if given else seed, "prompt": job["prompt"], "loras": job.get("loras", [])}
            if from_brief:   # enough to rebuild the candidate exactly
                cand.update(engine=job["engine"], kind=job["kind"],
                            images=([job["input"]] if job.get("input") else []) + job.get("references", []))
            if job.get("method"):
                cand["method"] = job["method"]
            if job.get("arms_leftover") is not None:
                cand["arms_leftover"] = job["arms_leftover"]
            if job.get("sheet"):
                cand["method"] = "turnaround_sheet"
                cand["sheet"] = job["sheet"]
            if framing == "full_body":
                rom = image["group"] == "rom"
                out, raw_info, final_info, used = refset.place_full_body(
                    raw, size, spec, scale=front_scale if rom else None)
                if given and not keep:   # an accepted front is already on the shared canvas: keep its pixels
                    out = raw if tuple(raw.shape[1::-1]) == tuple(size) else out
                cand["placement"] = {"raw_height_px": raw_info.get("height_px"), "scale": round(used, 5),
                                     "bbox": final_info["bbox"], "axis_x": round(final_info["axis_x"], 2),
                                     "ground_y": final_info["ground_y"], "touches_edge": raw_info.get("touches_edge")}
                img = Image.fromarray(np.asarray(out, dtype=np.uint8), "RGBA")
            else:
                img = Image.fromarray(raw, "RGBA")
                if img.size != tuple(size):
                    img = img.resize(tuple(size), Image.Resampling.LANCZOS)
            if not given or keep:
                img, alpha = refset.on_background(img, background)
                if alpha is not None:
                    leaf = f"masks/{name}.png" if k == 0 else f"candidates/{name}/{k}.mask.png"
                    (dest / leaf).parent.mkdir(parents=True, exist_ok=True)
                    alpha.save(dest / leaf)
                    cand["mask"] = leaf
            if len(plan) > 1 and not given:
                folder = dest / "candidates" / name
                folder.mkdir(parents=True, exist_ok=True)
                cand["file"] = f"candidates/{name}/{k}.png"
                img.save(dest / cand["file"])
            if k == 0:
                img.save(dest / entry["file"])
                if name == "body_front":
                    front_scale = (cand.get("placement") or {}).get("scale")
                    if detector is not None and not given:
                        fitted, _ = refpose.fit_image(dest / entry["file"], detector)
                        fits["body_front"] = fitted
                        props = make_props(fitted)
                    _, front_record = refset.control(image, spec, props)
            cands.append(cand)
        entry.update({k: v for k, v in cands[0].items() if k != "file"})
        if given:
            entry["canonical_input"] = str(given)
            if name == "body_front" and step.get("canon_scale"):
                front_scale = step["canon_scale"]
        if len(plan) > 1 and not given:
            entry["candidates"] = cands
        entry["sha256"] = step_cache.sha(dest / entry["file"])
        records.append(entry)
    shutil.rmtree(scratch, ignore_errors=True)
    doc = {"schema": "artpipe.refset.result.v1", "style": style, "proportions": props, "fitted": fits,
           "conventions": spec["conventions"], "consistency": spec["consistency"],
           "guides": refrig.guide_heights(props), "description": description, "description_from": told, "images": records}
    if detector is not None and (cheeks := _cheeks(step, dest, records, resolve, detector)):
        doc["cheek_colour"] = cheeks
    if step.get("sheet", True):
        body = [r for r in records if r["group"] == "body"]
        if body:
            size = body[0]["camera"]["size"]
            refset.guide_sheet([(r["name"], dest / r["file"]) for r in body], doc["guides"], size, spec,
                               dest / "sheet.png")
            doc["sheet"] = "sheet.png"
        with Image.open(dest / records[0]["file"]) as im:
            rows = refset.palette(np.asarray(im.convert("RGBA"), dtype=np.uint8))
        refset.palette_image(rows, dest / "palette.png")
        doc["palette"] = rows
    path = dest / "refset.json"
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return path


def warnings(step, dest):
    """A picture that nobody described, and a face that came back much lighter or darker than in the input."""
    doc = json.loads((dest / "refset.json").read_text(encoding="utf-8"))
    skin, told = doc.get("cheek_colour", {}), doc.get("description_from", {})
    given, notes = skin.get("input"), []
    if "description_from" in doc and "by" not in told:
        notes.append(refset.unread_note(told))
    advice = "Look at it, name the skin colour in description and draw it again"
    if told.get("text"):
        advice = f"{told['by']} had read \"{told['text']}\". If that is wrong, put your own words in description"
    for name, lab in skin.items():
        if name != "input" and given and not -refset.SKIN_DARKER <= lab[0] - given[0] <= refset.SKIN_LIGHTER:
            notes.append(f"{name}: the face is much {'lighter' if lab[0] > given[0] else 'darker'} than in the input (lightness "
                         f"{lab[0]:.0f} instead of {given[0]:.0f} of 100). {advice}")
    return notes


def _cheeks(step, dest, records, resolve, detector):
    """Cheek colour of the input and of each new figure or head that shows its face."""
    pictures = {"input": Path(resolve(step["input"]))}
    for row in records:
        cam = row["camera"]
        if cam["framing"] in ("full_body", "head") and int(cam["yaw"]) % 360 in (0, 45, 90, 270, 315) and not row.get("canonical_input"):
            pictures[row["name"]] = dest / row["file"]
    found = {}
    for name, path in pictures.items():
        with Image.open(path) as im:
            flat = Image.new("RGBA", im.size, (200, 200, 200, 255))
            flat.alpha_composite(im.convert("RGBA"))
        flat = flat.convert("RGB")
        if lab := refset.cheek_colour(flat, detector(np.ascontiguousarray(np.asarray(flat)))):
            found[name] = lab
        elif name == "input":
            break
    return found


def measure(step, path):
    doc = json.loads(path.read_text(encoding="utf-8"))
    return {"images": len(doc["images"])}
