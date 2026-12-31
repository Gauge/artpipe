"""One piece of work on one layer of a finished set (`layer_work`)."""
import json
import shutil
from pathlib import Path

import layer_steps
import layer_work
import layerset


def _grey(path):
    import numpy as np
    from PIL import Image

    with Image.open(path) as im:
        a = np.asarray(im if im.mode.startswith("I") else im.convert("L"))
    return (a / (65535 if a.dtype != np.uint8 else 255)).astype(np.float32)


def run(step, dest, resolve, render):
    from capabilities.layerwork.plan import draws, region_inputs, whole_plate
    import layer_fill_model
    import layer_splitter
    import removal_drafts
    import seam_option

    dest = Path(dest)
    layers, picture = layerset.load(resolve(step["layerset"])), layer_steps.load_source(resolve(step["input"]))
    if whole_plate(step):
        return _put_whole(step, dest, resolve, layers, picture)
    if step.get("cover_preview"):
        import layer_order

        name = step["layer"]
        preview = layer_work.join(layers, name, step["along"]) if step.get("along") else layers
        info, _, _ = layer_work.whole_cover_info(preview, name, step.get("covers"), step.get("leave_covers"))
        sheet = layer_order.render_covers_sheet(picture, preview, name, info, dest)
        (dest / "work.json").write_text(json.dumps({"covers": info, "covers_sheet": sheet.name}, indent=1) + "\n",
                                       encoding="utf-8")
        (dest / "look.txt").write_text("Cover preview only. Use leave_covers to keep layers on.\n", encoding="utf-8")
        (dest / "look.png").hardlink_to(sheet)
        return layers.save(dest)
    engine = draws(step)
    if step["do"] == "whole":
        from copy import deepcopy

        step = deepcopy(step)
        for spec, key, _ in region_inputs(step):
            spec[key] = str(resolve(spec[key]))
    if engine == "ming" and not (ok := layer_splitter.installed())[0]:
        raise RuntimeError(ok[1])
    given = {key: layerset.load(resolve(step[key])) for key in ("before", "piece") if step.get(key)}
    given.update({key: _grey(resolve(step[key])) for key in ("mask", "depth") if step.get(key)})
    given.update({key: layer_steps.load_source(resolve(step[key]))[..., :3] for key in ("peeled", "behind")
                  if step.get(key)})
    if step["do"] == "eyewear":
        given.update(eyewear=step.get("eyewear"), eyewear_mode=step.get("eyewear_mode"))
        if step.get("lens_mask"):
            given["lens_mask"] = _grey(resolve(step["lens_mask"]))
    seam = seam_option.resolved(step, resolve)
    if step.get("from_candidates"):
        given["from_candidates"] = resolve(step["from_candidates"])
    work_dest = dest if step["do"] == "under" else (dest / "work")
    emptied = resolve(step["emptied"]) if step.get("emptied") else None
    try:
        out, report = layer_work.run(
            layers, picture, step["do"], step["layer"],
            along=step.get("along") or (), say=step.get("say"), into=step.get("into"), seed=step.get("seed", 17),
            finder=step.get("finder"),
            covers=step.get("covers"), leave_covers=step.get("leave_covers"), behind_say=step.get("behind_say"), belongs=step.get("belongs"),
            neighbours=step.get("neighbours"), include=step.get("include"), exclude=step.get("exclude"),
            openings=step.get("openings"), give_to=step.get("give_to"),
            pick=step.get("pick"), emptied=emptied, redraw=step.get("redraw"),
            parent=step.get("parent"), parent_along=step.get("parent_along") or (), cover=step.get("cover"),
            about=step.get("about"), range_deg=step.get("range"),
            joint_kind=step.get("joint_kind"), cover_say=step.get("cover_say"),
            behind_parts=step.get("behind_parts"), opening_say=step.get("opening_say"),
            shadow=step.get("shadow"), cutout_second_look=step.get("cutout_second_look", True),
            way=step.get("way"), compare=bool(step.get("compare")),
            goes_too=step.get("goes_too"), stands_on=step.get("stands_on"), show_target=step.get("show_target") or "both",
            matte=step.get("matte") or "vitmatte_base", places=step.get("places"), pixel_art=step.get("pixel_art"),
            seam=seam, drafts=removal_drafts.asks(step) if any(step.get(k) for k in removal_drafts.FIELDS) else None,
            stop_at=step.get("stop_at"), regions=resolve(step["regions"]) if step.get("regions") else None,
            found=resolve(step["outline"]) if step.get("outline") else None,
            render=render, dest=work_dest,
            runner=layer_fill_model.render_runner(dest / "work", render) if render and (engine or step["do"] == "under") else None,
            source_path=resolve(step["input"]), **given,
        )
    finally:
        for name in ("candidates.png", "covers_sheet.png", "seam_200.png", "learned_matte.png"):
            sheet = dest / "work" / ("hidden" if step["do"] == "hidden" else "whole") / name
            if not sheet.is_file() and name == "candidates.png" and emptied and step["do"] == "whole":
                sheet = (emptied if emptied.is_dir() else emptied.parent) / name       # drawn by an earlier step
            if sheet.is_file():
                shutil.copyfile(sheet, dest / name)
    base = given["before"] if step["do"] == "back" else layers
    layer_steps.assert_rest_exact(out, picture, step_name=f"layerwork({step['do']})", limit=1)
    asked = {*((report.get("pixel_cells") or {}).get("asked") or ()), *([step["layer"]] if report.get("asked_parts") or report.get("asked_openings") else [])}
    sheets = {}
    if report.get("answered") is not None or asked:
        sheets = layer_steps.openings_sheets(picture, out, dest, only={step["layer"], *asked})
        if asked := {n: sheets[n] for n in sorted(asked) if n in sheets}:
            report["asked_sheets"] = asked
    if report.get("answered") is not None:
        if sheet_rel := sheets.get(step["layer"]):
            sid = layer_steps.places_sheet_id(out.tree, step["layer"])
            report["answered"]["openings_sheet"] = sheet_rel
            report["answered"]["sheet_id"] = sid
        else:
            report["answered"].pop("openings_sheet", None)
            report["answered"].pop("sheet_id", None)
    out.save(dest)
    layer_work.look(base, out, report, picture, dest)
    report["words"] = layer_work.words(base, out, report)
    (dest / "look.txt").write_text(report["words"] + "\n", encoding="utf-8")
    (dest / "work.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return dest / "layerset.json"


def _put_whole(step, dest, resolve, original, source):
    """Restore the covers over the set the caller already found on P1."""
    import numpy as np
    import layer_cleanup
    from capabilities.layerwork.plan import whole_cover_names

    plate = layer_steps.load_source(resolve(step["behind"]))
    behind = layerset.load(resolve(step["piece"]))
    target = step["layer"]
    if target not in behind.names():
        raise ValueError(f"Find {target!r} on the accepted picture before putting its covers back.")
    if source.shape != plate.shape or source.shape[:2] != (original.height, original.width):
        raise ValueError("The original set, its picture, and the accepted picture must share a canvas.")
    names = whole_cover_names(step["covers"]) - set(step.get("leave_covers") or ())
    available = {la.name for la in original.layers if la.visible and la.blend == "normal" and la.opacity
                 and not original.rest_patch_carrier(la) and la.bbox()}
    if unavailable := names - (available - {target}):
        raise ValueError(f"Cannot restore these covers as visible paint: {', '.join(sorted(unavailable))}.")
    tree = {row["name"]: row for row in (original.tree or {}).get("parts", ())}
    known = {row["name"] for row in (behind.tree or {}).get("parts", ())} | behind.names() | names
    members, notes = [], []
    for cover in original.ordered():
        if cover.name not in names:
            continue
        row = tree.get(cover.name, {})
        parent = row.get("parent")
        if parent and parent not in known:
            notes.append(f"{cover.name}: original parent {parent!r} is absent from the accepted set.")
            parent = None
        alpha = cover.alpha.astype(np.float32) * (cover.opacity / 255)
        rgba = cover.rgba.copy()
        if step.get("pixel_art"):
            alpha = alpha >= 0.5
        elif (plate[..., 3] == 255).all():
            # Only the rim is mixed with the next picture. Keep the cover's
            # own solid paint, including paint previously hidden by another cover.
            rim = (alpha > 0) & (alpha < 1)
            if rim.any():
                rgb, _ = layer_cleanup.recover_foreground(source, alpha, plate=plate)
                rgba[rim, :3] = rgb[rim, :3]
        rgba[..., 3] = np.rint(alpha * 255).astype(np.uint8)
        joint = row.get("joint") or {}
        pivot = [joint["x"], joint["y"]] if {"x", "y"} <= joint.keys() else None
        members.append(dict(name=cover.name, rgba=rgba, parent=parent, pivot=pivot))
    if not members:
        raise ValueError("Name at least one cover to restore over the accepted picture.")
    path, report = layer_steps.save_front_group(source, plate, behind, members, dest)
    report.update(do="whole", layer=target, notes=notes)
    (dest / "work.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    said = f"{target} was found on the accepted picture. Restored {', '.join(report['front'])} in front."
    (dest / "look.txt").write_text(" ".join([said, *notes]) + "\n", encoding="utf-8")
    shutil.copyfile(dest / "front-group.png", dest / "look.png")
    return path
