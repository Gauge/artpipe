"""VACE inpainting and outpainting with registered masks and source compositing."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageChops, ImageFilter

from capabilities.guidedvideo import run as guided
import depth_map
import vid2sheet
import video
import video_clip

# A rectangle over more of the source picture than this leaves too little of the scene to continue from.
WIDEST_RECTANGLE = 0.75


def masks_for(path, paths, part, parts=None, *, optional_shadow=False):
    if path is None:
        return [None] * len(paths)
    if parts is not None and (path.is_dir() or path.suffix.lower() != ".json"):
        raise ValueError("parts requires segment tracks.json")
    if path.is_dir():
        masks = vid2sheet.png_sequence(path)
    elif path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        rows = data.get("frames")
        if not isinstance(rows, list) or not rows or not all(isinstance(row, dict) for row in rows):
            raise ValueError("Expected segment tracks.json with a frame list")
        names = parts or ([part] if part else list(rows[0]) if len(rows[0]) == 1 else [])
        if not names or any(name not in row or not isinstance(row[name], dict)
                            or not isinstance(row[name].get("mask"), str) for row in rows for name in names
                            if not (optional_shadow and name == "shadow" and name not in row)):
            raise ValueError("Select the tracked objects with part or parts")
        root = path.parent.resolve()
        masks = [tuple((root / row[name]["mask"]).resolve() if name in row else None for name in names) for row in rows]
        if any(p is not None and (not p.is_relative_to(root) or p.suffix.lower() != ".png")
               for group in masks for p in group):
            raise ValueError("Track masks must be PNGs inside the segment output")
    else:
        masks = [path] * len(paths)
    if len(masks) != len(paths):
        raise ValueError(f"Expected one mask per frame ({len(paths)}), got {len(masks)}")
    return masks


def attached_shadow(source, caster, proposal):
    """Use a separate cast track, or find its support beside the tracked subject."""
    import cv2
    import layer_shadow
    import numpy as np

    body = np.asarray(caster) >= 128
    if not body.any():
        return caster, "unresolved"
    if proposal is not None:
        raw = np.asarray(proposal) >= 128
        shade = raw & ~body
        reach = max(5, min(caster.size) // 10)
        near = cv2.dilate(body.astype(np.uint8), np.ones((reach, reach), np.uint8)) > 0
        if shade.sum() >= max(12, raw.sum() // 10) and (shade & near).any():
            return proposal, "tracked"
    rgb = np.asarray(source.convert("RGB"))
    elements = [{"name": "subject", "role": "object", "mask": body}]
    shadows = [row for row in layer_shadow.detect(rgb, elements) if row["caster"] == "subject"]
    if not shadows:
        return caster, "unresolved"
    shadows, _, _ = layer_shadow.complete(rgb, shadows, [body])
    support = np.maximum.reduce([row["mask"] for row in shadows])
    return Image.fromarray((support > 0).astype(np.uint8) * 255), "measured"


def grow_mask(inner, grow, rectangle):
    bounds = inner.getbbox()
    if rectangle and bounds:
        x0, y0, x1, y1 = bounds
        mask = Image.new("L", inner.size)
        mask.paste(255, (max(0, x0 - grow), max(0, y0 - grow),
                         min(inner.width, x1 + grow), min(inner.height, y1 + grow)))
        return mask
    if grow and bounds:
        import cv2
        import numpy as np

        return Image.fromarray(cv2.dilate(np.asarray(inner), np.ones((grow * 2 + 1, grow * 2 + 1), np.uint8)))
    return inner


def wide_frames(masks, native, pad):
    """Frames whose mask covers more than WIDEST_RECTANGLE of the source picture. Padding does not count."""
    left, top = pad[:2]
    crop = (left, top, left + native[0], top + native[1])
    limit = WIDEST_RECTANGLE * native[0] * native[1]
    return [i for i, mask in enumerate(masks) if sum(mask.crop(crop).histogram()[128:]) > limit]


def pad_mask(inner, canvas, pad):
    mask = Image.new("L", canvas, 255)
    mask.paste(inner, tuple(pad[:2]))
    return mask


def load_pair(path, mask_path, native, canvas, pad, grow, cores=None, *, rectangle=False,
              shadow_index=None, shadow_checks=None, shadow_masks=None):
    with Image.open(path) as image:
        if image.size != native:
            raise ValueError("Video fill needs equal-size frames")
        source = depth_map.eight_bit(image).convert("RGBA")
    inner = Image.new("L", native)
    shadow = None
    files = mask_path if isinstance(mask_path, tuple) else (mask_path,)
    for i, mask_file in enumerate(files):
        if mask_file is None:
            continue
        with Image.open(mask_file) as image:
            if image.size != native:
                raise ValueError("Each mask must match the unpadded source size")
            alpha = image.convert("RGBA").getchannel("A")
            channel = depth_map.eight_bit(image).convert("L") if alpha.getextrema() == (255, 255) else alpha
            if i == shadow_index:
                shadow = channel
            else:
                inner = ImageChops.lighter(inner, channel)
    if shadow_index is not None:
        shade, finding = attached_shadow(source, inner, shadow)
        if shadow_masks is not None:
            import numpy as np

            support = np.zeros((canvas[1], canvas[0]), bool)
            x, y = pad[:2]
            support[y:y + native[1], x:x + native[0]] = (np.asarray(shade) >= 128) & (np.asarray(inner) < 128)
            shadow_masks.append(support)
        inner = ImageChops.lighter(inner, shade)
        shadow_checks.append(finding)
    if cores is not None:
        core = Image.new("L", canvas)
        core.paste(inner, tuple(pad[:2]))
        cores.append(core)
    output = Image.new("RGBA", canvas)
    output.paste(source, tuple(pad[:2]))
    return output, pad_mask(grow_mask(inner, grow, rectangle), canvas, pad)


def render_fill(step, scratch, frames, masks, render, seed):
    # The graph consumes one lossless animation. Last-frame padding satisfies Wan's 4n+1 rule.
    size = frames[0].size
    padded = max(5, 1 + 4 * ((len(frames) + 2) // 4))
    extra = padded - len(frames)
    # The graph uses a fixed integer APNG frame duration. The delivery rate is stored separately.
    opts = dict(kind="guidedvideo", engine="vace", width=size[0], height=size[1], frames=padded, fps=24, loop=False,
                prompt=step["prompt"], steps=step["steps"], seed=seed)
    graph = guided.graph(opts, scratch, frames + [frames[-1]] * extra, masks + [masks[-1]] * extra)
    decoded = scratch / f"decoded-{seed}"
    video._frames(render(graph), decoded, opts)
    return decoded


def clean_plate(pairs, size):
    """Recover stable pixels exposed in at least three frames of a fixed shot."""
    import numpy as np

    shape = (size[1], size[0])
    low = np.full((*shape, 4), 255, dtype=np.uint8)
    high = np.zeros((*shape, 4), dtype=np.uint8)
    sums = np.zeros((*shape, 4), dtype=np.uint16)
    count = np.zeros(shape, dtype=np.uint8)
    wanted = np.zeros(shape, dtype=bool)
    for source, mask in pairs:
        pixels = np.asarray(source)
        active = np.asarray(mask) > 0
        seen = (~active)[..., None]
        np.minimum(low, pixels, out=low, where=seen)
        np.maximum(high, pixels, out=high, where=seen)
        np.add(sums, pixels, out=sums, where=seen)
        count += ~active
        wanted |= active
    if not wanted.any():
        raise ValueError("No editable regions in the supplied masks or padding")
    known = (count >= 3) & (np.max(high.astype(np.int16) - low, axis=2) <= 8)
    divisor = np.maximum(count, 1)[..., None]
    mean = ((sums + divisor // 2) // divisor).astype(np.uint8)
    return Image.fromarray(mean), Image.fromarray(known.astype(np.uint8) * 255), bool((wanted & ~known).any())


def camera_plate(sources):
    import numpy as np
    from capabilities.videofill import match

    film = np.stack([np.asarray(source.convert("RGB")) for source, _ in sources])
    edit = np.stack([np.asarray(mask) for _, mask in sources])
    if edit.any() and match.moving_background(film, edit):
        guide, left = match.lend(film, edit)
        borrowed = (edit > 0) & (left == 0)
        return guide, left, borrowed
    return None


def run(step, dest, resolve, render):
    import numpy as np
    from capabilities.videofill import fixed_background, match

    clip = resolve(step["input"])
    try_still = step.get("engine") == "still"
    with TemporaryDirectory(dir=dest) as folder:
        scratch = Path(folder)
        paths, fps, loop = video_clip.read(clip, scratch, step.get("fps"), 49)
        parts = step.get("parts") or []
        rectangle = bool(step.get("reuse_background")) and len(parts) > 1
        shadow_index = parts.index("shadow") if rectangle and "shadow" in parts else None
        mask_paths = masks_for(resolve(step["mask_input"]) if "mask_input" in step else None, paths,
                               step.get("part"), step.get("parts"), optional_shadow=shadow_index is not None)
        with Image.open(paths[0]) as image:
            native = image.size
        left, top, right, bottom = step["pad"]
        size = native[0] + left + right, native[1] + top + bottom
        if min(native) < 8 or max(size) > 1024:
            raise ValueError("Use source sides at least 8 px and an output canvas at most 1024 px per side")

        cores = [] if step.get("reuse_background") and "mask_input" in step else None
        shadow_checks, shadow_masks = [], []

        def pairs():
            for path, mask_path in zip(paths, mask_paths, strict=True):
                yield load_pair(path, mask_path, native, size, step["pad"], step["grow"], cores, rectangle=rectangle,
                                shadow_index=shadow_index, shadow_checks=shadow_checks, shadow_masks=shadow_masks)

        sources = list(pairs()) if step.get("reuse_background") else None
        full_frame_rectangles = wide_frames((mask for _, mask in sources), native, step["pad"]) if rectangle else []
        if full_frame_rectangles:
            # Keep visible scene context in every frame instead of switching mask shapes mid-shot.
            crop = (left, top, left + native[0], top + native[1])
            sources = [(source, pad_mask(grow_mask(core.crop(crop), step["grow"], False), size, step["pad"]))
                       for (source, _), core in zip(sources, cores, strict=True)]
        camera = camera_plate(sources) if sources and step.get("follow_camera", True) and "mask_input" in step else None
        fixed, reason, use_legacy = None, None, False
        film = None
        rectangle_remaining = None
        unverified = []
        fixed_removal = sources is not None and "mask_input" in step and not any(step["pad"])
        if fixed_removal and camera is None:
            opaque = all(source.getextrema()[3] == (255, 255) for source, _ in sources)
            film = np.stack([np.asarray(source.convert("RGB") if opaque else source) for source, _ in sources])
            edit = np.stack([np.asarray(mask) for _, mask in sources])
            fixed, reason = fixed_background.recover(film, edit, grow_shadow=step.get("grow_shadow", False),
                                                     keep_floor=try_still)
            if reason in ("no consistent exposure reference", "the edit has too few agreeing clean views"):
                use_legacy = fixed_background.stable_legacy_views(film, edit)
            if rectangle and not full_frame_rectangles and fixed is not None and fixed.donor[1].any():
                # With little or no grow a thin attachment can leave a dark edge. Keep a small margin
                # within the original rectangle while testing whether its corners can stay as filmed.
                margin = max(step["grow"], round(.025 * min(size)))
                outline = [ImageChops.darker(mask, grow_mask(core, margin, False))
                           for (_, mask), core in zip(sources, cores, strict=True)]
                edit_outline = np.stack([np.asarray(mask) for mask in outline])
                if not np.array_equal(edit, edit_outline):
                    recovered = fixed_background.outline_recovery(
                        film, edit_outline, fixed, grow_shadow=step.get("grow_shadow", False), keep_floor=try_still)
                    if recovered is not None:
                        rectangle_remaining = int(np.count_nonzero(fixed.donor[1]))
                        unverified = fixed_background.unverified_outline(fixed, recovered)
                        sources = [(source, mask) for (source, _), mask in zip(sources, outline, strict=True)]
                        fixed = recovered
            del edit
            if not try_still:
                film = None
        reference = match.removal_reference((np.asarray(source.convert("RGB")) for source, _ in sources),
                                           (np.asarray(core) for core in cores),
                                           (np.asarray(mask) for _, mask in sources)) if cores else None
        still_facts, still_fill = None, None
        if try_still:
            if film is not None and fixed is not None and fixed.donor[1].any():
                from capabilities.videofill import still_background

                tracked = np.stack([np.asarray(core) > 0 for core in cores]) if step.get("grow_shadow") else None
                still_fill, fixed, still_facts = still_background.complete(
                    film, fixed, step, scratch / "still", render, reference, tracked=tracked)
            else:
                why = ("the camera moved" if camera is not None else
                       reason or "the recorded floor already covers the edit")
                still_facts = {"reason": why}
            film = None
        if fixed is not None and any(fixed.growth):
            sources = [(source, Image.fromarray(mask)) for (source, _), mask in zip(sources, fixed.masks, strict=True)]
        donor = fixed.donor if fixed is not None else camera
        report, best = {"method": "reused_background", "from_other_frames": 1.0}, None
        plate, known, needs_vace = None, None, True
        if donor is not None:
            best, remaining, _ = donor
            needs_vace = bool(remaining.any())
            if camera is not None:
                report["method"] = "camera_background"
        elif sources and (not fixed_removal or use_legacy):
            plate, known, needs_vace = clean_plate(sources, size)
        if still_fill is not None:
            best, needs_vace = still_fill, False
            report["method"] = "klein_still"
        if needs_vace:
            if step.get("engine") == "cpu":
                detail = reason or "some masked pixels have no reliable view"
                raise ValueError(f"CPU background reuse is incomplete: {detail}. Use engine=auto to finish with VACE.")
            try:
                report, best = paint(step, scratch, sources or list(pairs()), size, plate, known, render,
                                     donor=donor, reference=reference)
            except (FileNotFoundError, ValueError) as error:
                if not (still_facts or {}).get("tracked_border", {}).get("visible_frames"):
                    raise
                refused = {**still_facts, "used": False}
                failure = {"method": "vace_failed", "still": refused, "fallback_error": str(error)}
                (dest / "fill.json").write_text(json.dumps(failure, indent=1) + "\n", encoding="utf-8")
                raise ValueError(f"Still fill refused: {refused['reason']}. VACE could not finish: {error}. "
                                 "Check ./art doctor --job JOB and use ./art install videofill if VACE is missing.") from error
            if (step.get("fail_on_dark_patch")
                    and "unexpected_dark_patch" in report.get("model_limit", ())
                    and report.get("method") != "smooth_background_fallback"):
                (dest / "fill.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
                raise ValueError(
                    "VACE left an unexpected dark patch in the filled plate and no smooth fallback passed "
                    "(see fill.json). Try another seed, a wider mask, or engine=still."
                )
        if try_still:
            report["still"] = {**still_facts, "used": still_fill is not None}
        if camera is not None:
            report["background"] = "camera_registered"
        elif fixed is not None:
            copied = int(fixed.donor[2].sum()) - fixed.interpolated
            report.update(background="fixed_shot", remaining_pixels=int((remaining > 0).sum()),
                          from_other_frames=round(copied / int(np.count_nonzero(fixed.masks)), 5),
                          shadow_growth_pixels=fixed.growth, interpolated_pixels=fixed.interpolated)
        elif reason is not None:
            report["fixed_background_skipped"] = reason
            if use_legacy and report["from_other_frames"] > 0:
                report["background"] = "legacy_consensus"
        if rectangle:
            use_outline = full_frame_rectangles or rectangle_remaining is not None
            report["mask_shape"] = "tracked_contour" if use_outline else "tracked_rectangle"
            report["edit_bounds"] = [mask.getbbox() for _, mask in sources]
        if rectangle_remaining is not None:
            report["rectangle_remaining_pixels"] = rectangle_remaining
        if unverified:
            report["unverified_outline"] = unverified
        if full_frame_rectangles:
            # Frames where the rectangle covers more than this share of the source picture.
            report.update(full_frame_rectangles=full_frame_rectangles, full_frame_share=WIDEST_RECTANGLE)
        if shadow_checks:
            report["shadow_coverage"] = shadow_checks
        frames = dest / "frames"
        frames.mkdir()
        joined, edit = [], []
        for i, (source, mask) in enumerate(sources or pairs()):
            proposal = plate if best is None else Image.fromarray(best[i]).convert("RGBA")
            result = Image.composite(proposal, source, mask)
            result.save(frames / f"{i:04d}.png", compress_level=2)
            if "mask_input" in step:
                joined.append(np.asarray(result.convert("RGB")))
                edit.append(np.asarray(mask))
        if edit:
            joined, edit = np.stack(joined), np.stack(edit)
            report["tracked_border"] = match.tracked_border(joined, edit)
            if sources:
                original = np.stack([np.asarray(source.convert("RGB")) for source, _ in sources])
                flashes = report["local_flashes"] = match.local_flashes(original, joined, edit)
                if fixed is not None:
                    flashes["alerts"] = [row for row in flashes["frames"] if row["levels"] >= match.FLASH]
                if camera is None:
                    line_input = original
                    line_mask = edit
                else:
                    line_input, line_mask, _ = camera
                report["line_breaks"] = match.line_breaks(line_input, joined, line_mask)
                if shadow_masks and camera is None and not match.moving_background(line_input, edit):
                    shadow = report["retained_shadow"] = match.retained_shadow(line_input, joined, edit, shadow_masks)
                    if needs_vace and shadow["visible_frames"]:
                        report["model_limit"].append("possible_shadow_ghost")
                if needs_vace and not report["line_breaks"]["ok"]:
                    report["model_limit"].append("possible_straight_edge_gap")
                    if report["line_breaks"]["persistent"]:
                        report["model_limit"].append("broken_background_structure")
            if reference is not None:
                report["retained"] = match.retained_foreground(reference, joined)
                if needs_vace and not report["retained"]["ok"]:
                    report["model_limit"].append("retained_foreground")
    (dest / "fill.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return video_clip.write(dest, len(paths), fps, size, loop, clip)


def paint(step, scratch, sources, size, plate, known, render, *, donor=None, reference=None):
    """Let VACE paint the edit and join it to the film. When something comes from nowhere in the painted part, another seed gets
    a try and the calmer take stays."""
    import numpy as np
    from capabilities.videofill import match

    total = sum(int(np.count_nonzero(np.asarray(mask))) for _, mask in sources)
    if not total:
        raise ValueError("No editable regions in the supplied masks or padding")
    if donor is None:
        film = np.stack([np.asarray(source.convert("RGB")) for source, _ in sources])
        edit = np.stack([np.asarray(mask) for _, mask in sources])
    else:
        film, edit, borrowed = donor
        film = film[..., :3]
    if plate is not None:
        # Reused background counts as film. Only the rest is painted, and its border to the reused part is matched and checked.
        # Lone reused pixels inside the painted part would only leave specks there.
        known = known.filter(ImageFilter.MinFilter(5)).filter(ImageFilter.MaxFilter(5))
        clean, reused = np.asarray(plate.convert("RGB")), np.asarray(known) > 0
        share = np.where(reused, edit, 0)[..., None] / np.float32(255)
        film = np.round(film * (1 - share) + clean * share).astype(np.uint8)
        edit = np.where(reused, np.uint8(0), edit)
    hint, open_ = match.lend(film, edit) if step.get("follow_camera", True) and "mask_input" not in step else (film, edit)
    # Match the canvas aspect to within one Wan grid cell. Resize back before compositing.
    factor = step["work_side"] / max(size)
    model_size = tuple(max(32, 32 * round(n * factor / 32)) for n in size)
    guides = [Image.fromarray(f).resize(model_size, Image.Resampling.LANCZOS) for f in hint]
    masks = [Image.fromarray(m).resize(model_size, Image.Resampling.BOX) for m in open_]
    best, takes = None, []
    share = edit[..., None] / np.float32(255)

    def composite(drawn):
        return np.stack([np.round(f * (1 - s) + d * s).astype(np.uint8) for f, d, s in zip(film, drawn, share)])

    def quality(take):
        retained = take.get("retained", {})
        lines = take.get("lines", {})
        failures = sum((take["dark"]["found"], take["newcomer"]["found"],
                        not retained.get("ok", True), lines.get("persistent", False)))
        return (failures, take["dark"]["max_share"], retained.get("max_share", 0), len(lines.get("long_gap_frames", [])),
                take["newcomer"]["distance"], take["border"]["share"])

    for seed in range(step["seed"], step["seed"] + 1 + step.get("retries", 0)):
        decoded = render_fill(step, scratch, guides, masks, render, seed)
        drawn = np.empty_like(film)
        for i in range(len(film)):
            with Image.open(decoded / f"{i:04d}.png") as image:
                drawn[i] = np.asarray(image.convert("RGB").resize(size, Image.Resampling.LANCZOS))
        dark = match.dark_patch(film, drawn, edit) if step.get("reuse_background") else {"found": False, "max_share": 0}
        drawn = np.stack(list(match.matched(film, drawn, edit)))
        joined = composite(drawn)
        take = {"seed": seed, "border": match.border_step(joined, edit),
                "newcomer": match.newcomers(joined, edit), "dark": dark}
        if reference is not None:
            take["retained"] = match.retained_foreground(reference, joined)
            take["lines"] = match.line_breaks(film, joined, edit)
        takes.append(take)
        score = quality(take)
        if best is None or score < quality(best[0]):
            best = take, drawn
        if score[0] == 0:
            break
    lent = 1 - float((open_ > 0).sum()) / total
    take, drawn = best
    border, newcomer, dark = take["border"], take["newcomer"], take["dark"]
    method, model_limit = "vace", []
    if dark["found"]:
        model_limit.append("unexpected_dark_patch")
        fallback = match.smooth_background(film, edit)
        if fallback is not None:
            candidate = composite(fallback)
            candidate_border = match.border_step(candidate, edit)
            candidate_newcomer = match.newcomers(candidate, edit)
            if not candidate_border["visible"] and not candidate_newcomer["found"]:
                method, drawn = "smooth_background_fallback", fallback
                border, newcomer = candidate_border, candidate_newcomer
    if newcomer["found"]:
        model_limit.append("temporal_inconsistency")
    if plate is not None:
        drawn = np.where(reused[..., None], clean, drawn)
    if donor is not None:
        drawn = np.where(borrowed[..., None], film, drawn)
        if donor[0].shape[-1] == 4:
            alpha = np.where(borrowed, donor[0][..., 3], np.uint8(255))
            drawn = np.concatenate((drawn, alpha[..., None]), axis=-1)
    return {"method": method, "model_limit": model_limit, "seed": take["seed"],
            "from_other_frames": round(lent, 5), "border": {**border, "ok": not border["visible"]},
            "newcomer": {**newcomer, "ok": not newcomer["found"]}, "takes": takes}, drawn


def warnings(step, dest):
    """What the checks still see in the take that was kept."""
    report, said = json.loads((dest / "fill.json").read_text(encoding="utf-8")), []
    still = report.get("still")
    if still and not still["used"] and report["method"] not in ("reused_background", "camera_background"):
        fallback = "Used the video fill."
        if error := report.get("fallback_error"):
            fallback = f"The VACE fallback could not finish: {error}."
        said.append(f"The still fill was skipped or refused: {still['reason']}. {fallback}")
    full_frame = report.get("full_frame_rectangles", [])
    if full_frame:
        said.append(f"A wide mask would repaint nearly the whole image in {len(full_frame)} of {len(report['edit_bounds'])} frames. "
                    "Used the combined tracked outline throughout to keep the visible background. Check the tracks and painted detail.")
    if unverified := report.get("unverified_outline"):
        first = unverified[0]
        x, y, w, h = first["box"]
        said.append(f"The tracked outline left pixels as filmed without a clear floor view, first at frame {first['frame']} "
                    f"in box ({x}, {y}, {w}, {h}) in x, y, width, height. Check for an attachment or supply a wider mask.")
    unchecked = report.get("shadow_coverage", []).count("unresolved")
    if unchecked:
        said.append(f"The cast shadow could not be located in {unchecked} frames. Review the mask for any shadow left outside it.")
    shadow = report.get("retained_shadow", {})
    if shadow.get("visible_frames"):
        first = shadow["visible_frames"][0]
        x, y, w, h = shadow["frames"][first]["at"]
        said.append(f"A dark trace may remain where the cast shadow was, first at frame {first} "
                    f"in the box ({x}, {y}, {w}, {h}) in x, y, width, height. See fill.json for other frames.")
    if alerts := report.get("local_flashes", {}).get("alerts"):
        first = alerts[0]
        x, y, w, h = first["box"]
        said.append(f"A brief flash appears at frame {first['frame']} in the box ({x}, {y}, {w}, {h}) "
                    f"in x, y, width, height. It changes by {first['levels']} luma levels. See fill.json for other frames.")
    border, tracked = report.get("border", {}), report.get("tracked_border", {})
    if tracked.get("visible_frames"):
        said.append(f"The painted border still shows (first frame {tracked['visible_frames'][0]}, "
                    f"{len(tracked['visible_frames'])} flagged). See fill.json for each frame.")
    elif border and not border["ok"]:
        said.append(f"The border of the painted part shows: a step of {border['step']} levels on "
                    f"{border['share']:.0%} of it. Another seed can help.")
    lines = report.get("line_breaks", {})
    if lines.get("visible_frames"):
        frame = lines["visible_frames"][0]
        first = lines["frames"][frame]
        if "broken_background_structure" in report.get("model_limit", []):
            said.append(f"VACE did not reconstruct the background structure. Long edge gaps appear in "
                        f"{len(lines['long_gap_frames'])} frames. Check this draft for leftover or newly painted objects.")
        else:
            said.append(f"A straight background edge appears broken inside the fill (first frame {frame}, "
                        f"{first['pixels']} px near {first['at']}). See fill.json for the affected frames.")
    retained = report.get("retained", {})
    if retained.get("visible_frames"):
        frames = retained["visible_frames"]
        said.append(f"The tracked object may still be visible after removal (first frame {frames[0]}, "
                    f"{len(frames)} flagged). Review the draft before using it.")
    if "unexpected_dark_patch" in report.get("model_limit", []):
        if report["method"] == "smooth_background_fallback":
            said.append("VACE made a dark hole on a light surface. A smooth fill from the surrounding background was used; check its texture.")
        else:
            said.append("VACE left an unexpected dark patch. No smooth fallback passed the checks, so the model result is a draft.")
    row = report.get("newcomer")
    if row and not row["ok"]:
        said.append(f"Something appears, vanishes or smears in the painted part, worst at {row['at']} in frame {row['frame']}, "
                    f"in each of {len(report['takes'])} takes. Try another seed, more retries or a narrower pad.")
    return said
