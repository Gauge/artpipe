"""Run the registered garment tools on private inputs, from the skin outward."""

from .cache import cached, signature
import re
import shutil
from pathlib import Path

import cv2
import numpy as np
from .review import reviews, outline_overlap, regional_overlap

from code_key import code_key
from paths import code_root
from capabilities.objectfit import run as fit
from capabilities.objectfit.blender import pinned, version as blender_version
from capabilities.objectfit.character import staged, fit_kind
from capabilities.objectfit.sits import trims
from .measure import ANGLES, classify, select, read, save
from .plan import CHARACTER_STAGES, validate

SUPPORT_POSES = ["rest", "walk", "long_step", "arms_forward", "arms_up", "squat"]
POSES = ["rest", "walk", "long_step", "arms_up", "squat", "fist", "blink", "mouth_open"]


def openings(fitdir, key, sidecar):
    sidecar.unlink(missing_ok=True)
    if (fitdir / "wrap-openings.npz").exists():
        with np.load(fitdir / "wrap-openings.npz") as data:
            if key in data:
                np.savez(sidecar, **{key: data[key]})


def supported(rows, faults):
    # Hair may appear below clothing in the removal list. The fitter sorts
    # explicitly named supports ahead of it, regardless of inventory order.
    alive = {r["id"] for r in rows if r["id"] not in faults}
    upper = next((r["id"] for r in rows if r["id"] in alive and r.get("coverage") == "upper"), None)
    kept = []
    for original in reversed(rows):
        if original["id"] in faults:
            continue
        row = original.copy()
        for field in ("over", "with"):
            if field == "over" and row.get("form") == "hair":
                if row.get(field) not in alive:
                    row.pop(field, None)
                    if upper:
                        row[field] = upper
                continue
            if field in row and row[field] not in {r["id"] for r in kept}:
                row.pop(field)
                target = (
                    next((r for r in reversed(kept) if r.get("form") == "band"), None)
                    if field == "with"
                    else (kept[-1] if kept else None)
                )
                if target:
                    row[field] = target["id"]
        if row.get("trim"):
            row["trim"] = {
                k
                if k not in faults
                else next((r["id"] for r in reversed(kept) if r.get("form") == "wrap"), "body"): v
                for k, v in trims(row["trim"]).items()
            }
        kept.append(row)
    return list(reversed(kept))


def record(faults, key, reason):
    if reason and reason not in faults.get(key,""):
        faults[key] = (faults.get(key,"")+" "+reason).strip()


def fit_group(root, rows, work, poses, faults, surfaces=None, *, accepted_proof=None):
    # An attempt may omit an unsupported part. A later fit must still
    # see the full inventory, including a piece whose binding was repaired.
    inventory = root / "2-layers/inventory.json"
    previous = inventory.read_bytes() if inventory.exists() else None
    try:
        return _fit_attempts(root,rows,work,poses,faults,surfaces,inventory,accepted_proof)
    finally:
        if previous is None:
            inventory.unlink(missing_ok=True)
        else:
            inventory.write_bytes(previous)


def _fit_attempts(root, rows, work, poses, faults, surfaces, inventory, accepted_proof=None):
    group = "stack" if work.name == "stack" else "supports"
    while active := supported(rows, faults):
        save(inventory, dict(layers=active))
        work.mkdir(parents=True, exist_ok=True)
        error = ""
        if not (work / "done").exists():
            try:
                fit.run(
                    dict(inventory=str(inventory), accepted_proof=accepted_proof, stack=True, front_coverage=0.0, required_poses=poses, check_exposure=group=="stack", supports_only=group=="supports"),
                    work,
                    Path,
                    None,
                    return_review=True,
                    surfaces=surfaces,
                )
            except Exception as exc:
                error = str(exc) or type(exc).__name__
            else:
                if all((work / f).is_file() for f in ("fitted.glb","proof/turn_315.png","fit.json")):
                    (work / "done").touch()
        report = read(work / "fit.json") if (work / "fit.json").exists() else {}
        before = len(faults)
        for key, result in report.get("objects", {}).items():
            if result.get("status") == "stop":
                record(faults, key, result["reason"])
        if (work / "done").exists():
            for name, reasons in report.get("failures", {}).items():
                for reason in reasons:
                    if group=="supports":
                        record(faults,group,f"{name} — {reason}")
                    else:
                        record(faults,name,reason)
            if report.get("reason") and not report.get("failures"):
                record(faults,group,report["reason"])
            return work
        log = work / "blender.log"
        if log.exists():
            error = next(
                (
                    line
                    for line in reversed(log.read_text(errors="replace").splitlines())
                    if "Error: " in line and "script failed" not in line
                ),
                error,
            )
        for row in active:
            if re.search(r"(?<![a-z0-9_-])" + re.escape(row["id"]) + r"(?=[ .:])", error):
                faults[row["id"]] = error
                break
        if len(faults) == before:
            raise ValueError(error or "Assembly produced no review.")
        work = work / "retry"
    raise ValueError("No supported layers remain.")


def supplemental_bands(rows, objects, drawings, faults):
    # A supplied rear course may belong to a larger piece's drawing. Keep
    # the parent inventory intact and register the course against that view.
    for parent in list(rows):
        folder = objects / parent["id"] / "_fitting"
        for line in sorted(folder.glob("*/line.json")):
            key = line.parent.name
            try:
                if not re.fullmatch("[a-z0-9_-]{1,48}",key) or any(r["id"]==key for r in rows):
                    raise ValueError("Invalid or duplicate fitting id")
                spec = read(line)
                if not isinstance(spec,dict):
                    raise ValueError("Expected a fitting description")
                if spec.get("form") != "band":
                    continue
                angle = spec.get("view", "180")
                if angle not in ANGLES:
                    raise ValueError("No calibrated fitting view")
                (objects/key).mkdir(exist_ok=True)
                (drawings/key).mkdir(exist_ok=True)
                shutil.copyfile(line.with_name("object.glb"),objects/key/"object.glb")
                save(drawings/key/"line.json", dict(spec,fitting=False))
                picture = f"object_{angle}.png"
                shutil.copyfile(drawings/parent["id"]/picture,drawings/key/picture)
                over = next(r["id"] for r in rows if r.get("coverage")=="upper")
                rows.insert(rows.index(parent)+1,dict(id=key,kind="hard",form="band",over=over,
                                                      fitted=True,trunk=False,tone=False))
            except (OSError, ValueError, StopIteration) as exc:
                why = str(exc) or "No upper garment for the rear band."
                record(faults,parent["id"],f"Fitting {key} omitted. {why}")
                record(faults,f"{parent['id']}/{key}",why)


def run(step, dest, resolve, render):
    import beard_wrap
    import band_build
    import item_draw
    import layer_marks
    from capabilities.objectfit import hair_texture, hair_trace, hair_volume

    validate(step)
    cv2.setNumThreads(1)
    folder = Path(resolve(step["character"])).parent
    from owned_paths import destination, managed_work
    work = destination(code_root, step["work"])
    if not work.is_relative_to((code_root / "output").resolve()):
        raise ValueError("Invalid work folder")
    source = [folder / p for p in ("character.json", *CHARACTER_STAGES)]
    source.extend(sorted((folder / "6-objects").glob("*/_shape")))
    source.extend(sorted((folder / "6-objects").glob("*/_fitting")))
    accepted = folder/"6-objects"/"_accepted-proof"
    if (accepted/"owners").is_dir():
        source.append(accepted)
    else:
        accepted = None
    blender = blender_version()
    makers = [module.__file__ for module in (fit, beard_wrap, hair_volume, hair_texture, hair_trace, band_build, item_draw, layer_marks)]
    drawings = Path(resolve(step["drawings"])) if step.get("drawings") else None
    if drawings is not None and not drawings.is_dir():
        raise ValueError("Use a replacement 2-layers directory for drawings and rerun.")
    labels = Path(resolve(step["labels"])) if step.get("labels") else None
    if labels is not None and not labels.is_dir():
        raise ValueError("Supply the registered dressed labels folder and rerun.")
    import band_back, band_measure, band_route
    makers.extend(m.__file__ for m in (band_back,band_measure,band_route))
    cache = work / signature([code_key(__file__, *makers), blender, bool(drawings), bool(labels)],
                             source + [p for p in (drawings,labels) if p])
    with managed_work(work, cache.name, "dress", [folder, drawings, labels, *source]):
        return _assemble(cache, dest, work, source, folder, blender, drawings, labels, accepted)


def _assemble(cache, dest, work, source, folder, blender, drawings, labels, accepted):
    out = dest / "objects"
    if (cache / "complete").exists():
        shutil.copytree(cache / "result", out, dirs_exist_ok=True)
        shutil.copyfile(out / "step.json", dest / "report.json")
        return dest / "report.json"
    root = cache / "input"
    out.mkdir(exist_ok=True)
    objects = root / "6-objects"
    state = cache / "assembly.json"
    if resumable(cache) or (state.is_file() and (root/"2-layers").is_dir() and not (cache/"stack/done").exists()):
        prepared = read(state)
    else:
        prepared = prepare(root,cache,source,folder,work,blender,drawings,labels)
        pending = state.with_suffix(".tmp")
        save(pending,prepared)
        pending.replace(state)
    rows, available, faults, scores, warnings, ring_checks, paint_counts, fitting_faults = prepared
    assembled = cache / "stack"
    from .restart import recover_pictures
    if not (assembled/"done").exists():
        try:
            recover_pictures(assembled)
        except (OSError, KeyError, ValueError, EOFError) as exc:
            warnings["recovery"] = f"Preview recovery failed ({exc}). Rebuilding the stack."
    try:
        assembled = fit_group(root, available, assembled, POSES, faults, work / "surfaces", accepted_proof=accepted)
    except Exception as exc:
        record(faults, "stack", str(exc))
    for key, why in fitting_faults.items():
        record(faults,key,why)
    for row in rows:
        k = row["id"]
        path = assembled / "objects" / k / "object.glb"
        if not path.exists():
            path = objects / k / "object.glb"
        if path.exists():
            (out / k).mkdir(exist_ok=True)
            shutil.copyfile(path, out / k / "object.glb")
        else:
            faults.setdefault(k, "No fitted object was exported.")
    if (assembled / "fitted.glb").exists():
        shutil.copyfile(assembled / "fitted.glb", out / "dressed.glb")
        from .finish_skin import finish
        try:
            finish(assembled, out/"dressed_fine.glb", root/"4-model"/"model.npz")
        except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
            record(faults, "fine_skin", str(exc))
        if (assembled / "proof").exists():
            shutil.copytree(assembled / "proof", out, dirs_exist_ok=True)
            warnings["missing_previews"] = reviews(root, out, POSES)
    if not list(out.glob("*/object.glb")):
        raise ValueError("No piece could be fitted.")
    warnings.update(
        {k: "Raw shape overlap is below 0.50." for k, v in scores.items() if max(v.values()) < 0.5}
    )
    for key, checks in ring_checks.items():
        failed = [side for side, pair in checks.items() if pair.get("after",{}).get("over_limit", 0)]
        for side,pair in checks.items():
            if "over_limit" not in pair.get("after",{}):
                warnings[f"{key}/{side}"] = "Leg radii not measured."
        if failed:
            record(faults, key, "The 6 mm per cm change of radius check failed on " + ", ".join(failed) + ".")
    from .paint_check import grey_body
    uncovered = grey_body(root,out,[r["id"] for r in rows if r.get("form") not in {"hair","beard"} and r.get("kind") != "close_hair"])
    report = dict(
        grey_body=uncovered,
        blender=blender, leg_rings=ring_checks, status="retry" if faults else "review", open=faults, without={}, paint_counts=paint_counts, overlap=scores, warnings=warnings
    )
    if blender != pinned():
        warnings["blender"] = f"Fitted with Blender {blender}. The fit is tested with {pinned()}, and another version gives another result."
    owners = {}
    if (assembled / "fit.json").is_file():
        diagnostics = read(assembled / "fit.json")
        for key in ("visibility","front_artwork","hem_width","waist","drawings_disagree","profile_depth_review","needs_review"):
            if key in diagnostics:
                report[key] = diagnostics[key]
        report["edge_stretch"] = diagnostics.get("stack", {}).get("edge_stretch", {})
        owners = {part: key for key, result in diagnostics.get("objects", {}).items()
                  for part in result.get("pieces", [])}
        poses = {}
        for piece, failures in report["edge_stretch"].get("failures", {}).items():
            poses.setdefault(owners.get(piece, piece), set()).update(failures)
        for layer, labels in poses.items():
            record(faults, layer, "Visible edges stretch beyond the pose limit in " + ", ".join(sorted(labels)) + ".")
            report["status"] = "retry"
        for key, result in diagnostics.get("objects",{}).items():
            for part, check in result.get("rail_checks", {}).items():
                report.setdefault("rail_checks", {})[part] = check
                if not check["passes"]:
                    warnings[part+"/rail"] = (f"Nearest strip point at station {check['station']} "
                                              f"is {check['max_mm']} mm from the rail.")
            if result.get("skipped"):
                warnings[key+"/views"] = result["skipped"]
        report["tone_retry"] = diagnostics.get("tone_retry", [])
        report["tone"] = diagnostics.get("tone", {})
        report["paint_rebuild"] = diagnostics.get("paint_rebuild", {})
        report["mounts"] = {
            k: v["surface_mount"] for k, v in diagnostics.get("objects", {}).items() if "surface_mount" in v
        }
        for k, mount in report["mounts"].items():
            for view in mount.get("review_views", []):
                warnings[f"{k}/{view}"] = (
                    f"The fitting centre is off by {mount['centre_error_px'][view]} pixels."
                )
        exposure = diagnostics.get("stack", {}).get("exposure", {})
        report["exposure"] = exposure
        for pair, angles in exposure.get("poses", {}).get("rest", {}).items():
            low, high = pair.split(" / ",1)
            key = owners.get(high,high)
            bad = [a for a,v in angles.items() if v.get("passes") is False]
            if bad:
                message = f'{low} shows through {high} above the rest limit at {", ".join(bad)}.'
                warnings[key+"/exposure/"+low] = message
    support_review = root / "panel-review.json"
    if support_review.is_file():
        previous = read(support_review)
        for field in ("drawings_disagree", "profile_depth_review"):
            merged = report.setdefault(field, [])
            for row in previous.get(field, []):
                if row not in merged:
                    merged.append(row)
        report["needs_review"] = bool(report.get("needs_review") or previous.get("needs_review"))
    report["rear_clearance"] = {
        p.name.split(".")[0]: read(p) for p in (out/"owners").glob("*.clearance.json")
    }
    for pose, checks in report["rear_clearance"].items():
        for check in checks:
            if check.get("passes") is False:
                record(faults,check["outer"],f"Rear clearance below 4 mm in {pose}.")
                report["status"] = "retry"
    from capabilities.objectfit.cheeks import check
    report["face_lab"] = check(root,out)
    for region,reading in report["face_lab"].items():
        if isinstance(reading,dict) and reading.get("passes") is False:
            warnings["face/"+region] = "Visible skin differs from the drawing by more than 4 L or 3 a/b units."
    report["outline_iou"] = outline_overlap(root, out)
    report["regions"] = regional_overlap(root,out)
    from .paint_check import paint_check
    cloth = [row["id"] for row in rows if row.get("kind")=="cloth"]
    report["paint_check"] = paint_check(root,out,owners,cloth)
    save(out / "step.json", report)
    save(dest / "report.json", report)
    if (assembled / "done").exists() and all((out / r["id"] / "object.glb").exists() for r in rows):
        shutil.copytree(out, cache / "result", dirs_exist_ok=True)
        (cache / "complete").touch()
    return dest / "report.json"


def resumable(cache):
    # The cache key includes staged sources, tool versions and the driver.
    return (cache/"assembly.json").is_file() and all(
        (cache/"stack"/path).is_file() for path in ("done","fitted.glb","fit.json","proof/turn_315.png")
    )


def prepare(root, cache, source, folder, work, blender, replacements=None, registered=None):
    import beard_wrap
    import band_build
    import item_draw
    import layer_marks
    from capabilities.objectfit import hair_texture, hair_trace, hair_volume

    # Never promote generated band drawings into supplied inputs on retry.
    from owned_paths import check_tree, spare
    check_tree(root)
    if root.exists():
        root.rename(spare(root.with_name(root.name + "-before")))
    root.mkdir(exist_ok=True, parents=True)
    for p in source:
        target = root / p.relative_to(folder)
        if p.is_dir():
            shutil.copytree(p, target, dirs_exist_ok=True)
        else:
            shutil.copyfile(p, target)
    drawings = root / "2-layers"
    objects = root / "6-objects"
    person = read(root / "character.json")
    rows = person.get("layers") or read(drawings / "step.json")["layers"]
    faults, scores, warnings = {}, {}, {}
    if replacements is not None:
        from .restart import stage_drawings
        stage_drawings(replacements, drawings, {r["id"] for r in rows if re.fullmatch("[a-z0-9_-]{1,48}",r["id"])})
    labels = drawings / "_work/00-dressed/labels"
    if registered is not None:
        shutil.copytree(registered, labels, dirs_exist_ok=True)
    for row in rows:
        key = row["id"]
        if not re.fullmatch("[a-z0-9_-]{1,48}", key):
            raise ValueError("Invalid layer id")
        form = row.get("form")
        if form in ("hair", "band"):
            for angle in ANGLES:
                path = labels / angle / (key + ".png")
                fallback = drawings / key / f"removed_{angle}.png"
                if not path.exists() and fallback.exists():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(fallback, path)
        if form=="band" and row.get("courses"):
            continue
        if form == "hair" and sum((labels / angle / (key+".png")).exists() or
                                  (drawings/key/f"object_{angle}.png").exists() for angle in ANGLES) >= 2:
            row["hair_guides"] = "auto"
            continue
        if form == "hair" and not (drawings/key/"line.json").is_file():
            try:
                issues = layer_marks.fill(root, [row], labels, cache / "marks")
            except Exception as exc:
                record(faults, key, str(exc))
                continue
            if issues:
                record(faults, key, " ".join(issues))
                continue
            shutil.copytree(cache / "marks" / key, drawings / key, dirs_exist_ok=True)
        needed = "outline_000.png" if form in ("hair", "beard") else "object_000.png"
        if not (drawings / key / needed).is_file():
            try:
                result = item_draw.draw(root, key)
                if result.get("open"):
                    warnings[key] = " ".join(result["open"])
                if not result["ok"]:
                    record(faults, key, result["why"])
            except Exception as exc:
                record(faults, key, str(exc))
    from .courses import arrange, build_courses, translate_supports
    translate_supports(rows)
    classify(root, [r for r in rows if r["id"] not in faults])
    arrange(rows,labels,lambda key,why: record(faults,key,why))
    bands = []
    for row in reversed(rows):
        key = row["id"]
        form = row.get("form")
        if key in faults:
            continue
        try:
            if form=="grown_panel":
                if fit_kind(row)!="wrap":
                    record(faults,key,"This fitter lacks open panels. Install the matching panel fitter and rerun.")
                continue
            if form=="band" and row.get("courses"):
                continue
            if form == "band":
                bands.insert(0, (key, "transverse" if row["trunk"] else "crossed"))
            elif row["kind"] == "close_hair":
                cached(
                    work,
                    [code_key(beard_wrap.__file__, hair_volume.__file__, hair_texture.__file__, hair_trace.__file__), row],
                    [root / "5-rig", root / "4-model", root / "1-sheet", labels, drawings / key],
                    [objects / key / "object.glb"],
                    lambda: beard_wrap.make(root, key),
                )
            elif form in ("shoulder_band", "wrap") or fit_kind(row) == "shoulders":
                continue
            elif form not in ("hair", "close"):
                scores[key] = select(root, row, warnings.setdefault(key+"/donors", {}))
        except Exception as exc:
            record(faults, key, str(exc))
    save(root / "scores.json", scores)
    panels = any(r.get("shoulder_panels") for r in rows)
    wraps = [
        r
        for r in rows
        if r["id"] not in faults and (r.get("form") in {"wrap","grown_panel"} or fit_kind(r) == "shoulders" or (panels and r.get("neck_band")))
    ]
    supports = []
    paint_counts, ring_checks = {}, {}
    if wraps:
        try:
            inputs = [root / "1-sheet", root / "4-model", root / "5-rig", labels]
            for row in wraps:
                inputs.extend([drawings / row["id"], objects / row["id"] / "_shape"])
                inputs.extend(drawings / row[k] for k in ("belt_from", "gather_to", "hem_from", "visible_hem_from") if k in row)
                if row.get("section_from"):
                    inputs.append(labels)
            fitdir = fit_group(
                root,
                wraps,
                work / "supports" / signature([code_key(fit.__file__), blender, supported(wraps, faults), SUPPORT_POSES], inputs),
                SUPPORT_POSES,
                faults,
                work / "surfaces",
            )
            diagnostics = read(fitdir / "fit.json")
            save(root / "panel-review.json", {key: diagnostics.get(key) for key in (
                "drawings_disagree", "profile_depth_review", "needs_review"
            ) if key in diagnostics})
            for key, result in diagnostics.get("objects", {}).items():
                info = result.get("wrap", result.get("shoulders", {}))
                if fallback := info.get("loose_fallback"):
                    warnings[key+"/shape"] = f"Using the body wrap after a loose edge reached {fallback['peak_edge_mm']} mm."
                if rings := info.get("leg_rings"):
                    ring_checks[key] = rings
                counts = info.get("texture", {}).get("paint_counts")
                if counts:
                    paint_counts[key] = counts
                    if counts["unpainted"]:
                        warnings[key] = f'{counts["unpainted"]} occupied texels lack a pattern donor.'
            for row in reversed(wraps):
                if row.get("neck_band"):
                    continue
                key = row["id"]
                src = fitdir / "objects" / key / "object.glb"
                if not src.exists():
                    continue
                path = objects / key / "object.glb"
                path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, path)
                sidecar = path.with_name("wrap-openings.npz")
                openings(fitdir, key, sidecar)
                row["fitted"] = True
                supports.append(path)
        except Exception as exc:
            record(faults, "supports", str(exc))
    if bands:
        try:
            targets = [
                objects / key / name for key, _ in bands for name in ("object.glb", "strip.png", "line.json")
            ]
            marks = [path for key, _ in bands for path in (drawings / key, objects / key / "_fitting")]
            cached(
                work,
                [code_key(band_build.__file__), bands, [path.parent.name for path in supports]],
                [root / "1-sheet", root / "4-model", root / "5-rig", root / "2-layers/step.json", labels, *supports, *marks],
                targets,
                lambda: band_build.build(root, objects, bands, supports),
            )
            for key, _ in bands:
                for name in ("line.json", "strip.png"):
                    shutil.copyfile(objects / key / name, drawings / key / name)
        except Exception as exc:
            for key, _ in bands:
                if not (objects / key / "object.glb").exists():
                    record(faults, key, str(exc))
    available = []
    fitting_faults = {}
    for row in rows:
        if row.get("form")=="band" and row.get("courses"):
            try:
                build_courses(root,row,supports)
            except Exception as exc:
                record(faults,row["id"],str(exc))
                if row.get("label_source"):
                    record(fitting_faults,row["label_source"],str(exc))
    supplemental_bands(rows,objects,drawings,fitting_faults)
    for row in rows:
        key = row["id"]
        if key in faults:
            continue
        try:
            test = drawings / "candidate.json"
            save(test, dict(layers=[row]))
            staged(test, root)
            available.append(row)
        except Exception as exc:
            record(faults, key, str(exc))
    return rows, available, faults, scores, warnings, ring_checks, paint_counts, fitting_faults
