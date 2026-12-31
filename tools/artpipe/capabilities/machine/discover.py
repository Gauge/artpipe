"""One path from a front picture to numbered visible parts, independent of machine type."""

import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

from checks.figure import foreground
from . import look, mark, refine


def _segment(source, folder, parts, subject):
    import segment

    if not parts:
        return {}
    folder.mkdir(exist_ok=True)
    masks, history = {}, []
    target = np.zeros_like(subject)
    for p in parts:
        x, y, u, v = p["box"]
        target[y:v, x:u] = subject[y:v, x:u]
    for engine in ("sam3", "sam2"):
        missing = target & (mark.ownership(parts, masks, subject) == 0)
        retry = missing.sum() > .03*target.sum()
        pending = []
        for p in parts:
            x, y, u, v = p["box"]
            if p["id"] not in masks or (retry and missing[y:v, x:u].sum() > .03*target[y:v, x:u].sum()):
                pending.append(p)
        if not pending:
            break
        run = folder/engine
        run.mkdir(exist_ok=True)
        entries = [dict(image=str(source), out=str(run), parts=look.prompts(pending))]
        try:
            segment.segment_batch(entries, engine=engine, sam2_variant="small", clip_foreground="alpha",
                                  overlap="allow", priority=int(os.environ.get("ARTPIPE_GPU_PRIORITY", 1)))
        except (FileNotFoundError, RuntimeError) as exc:
            if engine != "sam3" or "cancel" in str(exc).lower():
                raise
            history.append(dict(engine=engine, unavailable=type(exc).__name__, action="use small box model"))
            continue
        matched = mark.read_masks(pending, run/"masks", subject)
        history.append(dict(engine=engine, requested=[p["id"] for p in pending], matched=list(matched)))
        for key, value in matched.items():
            if key in masks:
                masks[key] |= value & missing
            else:
                masks[key] = value
    (folder/"sources.json").write_text(json.dumps(history, indent=2)+"\n")
    return masks


def find(source, dest, seed=17, cutout=None):
    dest = Path(dest)
    evidence = dest/"evidence"
    evidence.mkdir(exist_ok=True, parents=True)
    with Image.open(source) as im:
        rgba = np.array(im.convert("RGBA"))
    if cutout:
        with Image.open(cutout) as im:
            if im.size != (rgba.shape[1], rgba.shape[0]):
                raise ValueError("different front and cutout sizes, check ./art inspect IMAGE")
            mask = np.asarray(im.getchannel("A") if "A" in im.getbands() else im.convert("L")) >= 128
        background = "provided"
    else:
        mask, background = foreground(rgba)
    if background is None or not mask.any():
        raise ValueError("no reliable foreground, supply a transparent front from ./art route cutout")
    image = Image.fromarray(rgba[:, :, :3])
    # Save a clean white viewing ground separately from the exact foreground.
    rgba[:, :, 3] = mask.astype("uint8")*255
    Image.fromarray(rgba).save(dest/"front.png")
    Image.fromarray(rgba[:, :, 3]).save(dest/"subject.png")
    if background == "transparent":
        image.paste((238, 238, 238), mask=Image.fromarray((~mask).astype("uint8")*255))
    found = look.vote(look.ask(image, evidence, seed), image.size)
    masks = _segment(dest/"front.png", evidence/"first", found, mask)
    unseen = mask & (mark.ownership(found, masks, mask) == 0)
    more = look.revisit(image, unseen, found, evidence, seed)
    masks.update(_segment(dest/"front.png", evidence/"again", more, mask))
    return mark.review(image, mask, found+more, masks, dest)


def read(source, dest, seed=17, cutout=None, size_mm=None, proxy=None):
    """Keep provenance beside the corrected masks so a caller can review every inference."""
    from . import projection

    dest = Path(dest)
    evidence = dest/"evidence"
    evidence.mkdir(exist_ok=True, parents=True)
    raw = evidence/"initial"
    initial = find(source, raw, seed, cutout)
    with Image.open(raw/"front.png") as im:
        proposals = look.query_large(im.convert("RGB"), initial, evidence, seed)
    surfaces = projected = None
    if proxy:
        from . import camera, positions

        with Image.open(raw/"subject.png") as im:
            subject = np.asarray(im) >= 128
        region, support = camera.large_region(subject, initial["parts"], raw)
        projected = camera.fit(proxy, subject, size_mm, region)
        projected[0]["support"] = support
        areas = {p["id"]: np.array(Image.open(raw/p["mask"])) > 127 for p in initial["parts"]
                 if p["id"] in support}
        landmarks = positions.check(subject, areas, projected)
        (dest/"positions.json").write_text(json.dumps(landmarks, indent=2)+"\n")
        (dest/"camera.json").write_text(json.dumps(projected[0], indent=2)+"\n")
        Image.fromarray(region.astype("uint8")*255).save(evidence/"camera-region.png")
        surfaces = projection.deproject(projected)
    revised = refine.process(raw, dest, proposals, surfaces[0] if surfaces is not None else None)
    revised["initial_coverage"] = initial["coverage"]
    revised["rejected"] = initial["missing"]
    if size_mm:
        from . import fit, relations

        reading, notes = fit.read(dest, size_mm, proxy, surfaces)
        replies = relations.ask(dest, revised, seed)
        try:
            report = relations.supported(reading, revised, replies)
        except ValueError as exc:
            report = dict(changes=[], faults=[str(exc)])
        if projected is not None:
            view = projected[0]
            fits = projection.refit(reading, dest, projected)
            revised["camera"] = {k: view[k] for k in ("accepted", "median_percent", "maximum_percent",
                                                       "worst_part", "overlap", "large_overlap")}
            revised["review_shapes"] = [k for k, v in fits.items() if not v.get("accepted")]
            if not view["accepted"]:
                report["faults"].append("camera landmarks failed, inspect positions.json and registration.png")
            if revised["review_shapes"]:
                revised["review"] = "Inspect the red outlines in fitted.png against the source with ./art inspect IMAGE"
        report["faults"].extend(notes)
        if not revised["coverage_pass"]:
            report["faults"].append("less than 97% of the foreground assigned, check unassigned.png")
        revised["motion"] = report
        (dest/"reading.json").write_text(json.dumps(reading, indent=2)+"\n")
    (dest/"parts.json").write_text(json.dumps(revised, indent=2)+"\n")
    return revised
