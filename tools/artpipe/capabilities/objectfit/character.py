"""Use the staged files of the shared six-step character runner."""
import json
from pathlib import Path
import re


from glbcheck import _parse_glb_container
from .sits import sits, trims

ANGLES = ("000", "090", "180", "270")
KINDS = {"cloth", "hard", "hair", "beard", "close_hair", "long_hair", "close", "wrap", "shoulders", "band", "rigid", "foot", "hand", "forearm", "ring"}


def read(path):
    return json.loads(path.read_text())


def copy_outline(source, destination, size, label):
    from PIL import Image
    with Image.open(source) as image:
        if image.mode not in ("L", "1", "RGBA") or tuple(image.size) != tuple(size):
            raise ValueError(f"{label}: expected a calibrated alpha or single-channel outline PNG")
        alpha = image.getchannel("A") if image.mode == "RGBA" else image.convert("L")
        alpha.save(destination)


def fit_kind(row):
    kind = sits(row.get("fit_kind", row.get("kind", "cloth")))
    if row.get("form") == "close":
        return "close_hair" if kind in {"hair", "beard", "close_hair"} else "close"
    if row.get("form") == "hair":
        return "long_hair"
    if row.get("form") == "band":
        return "band"
    if row.get("form") in {"wrap","stand_collar","grown_panel"}:
        return "wrap"
    if row.get("form") == "shoulder_band":
        return "shoulders"
    return kind


SURFACE_FORMS = {"close_hair", "close", "band", "long_hair"}


def skin_matches(source, rig):
    """A saved fitting is reusable only with the same named bind transforms."""
    import numpy as np
    def bindings(path):
        doc, blob, _ = _parse_glb_container(path)
        owned = {node["skin"] for node in doc.get("nodes",[]) if "mesh" in node and "skin" in node}
        result = []
        for index in owned:
            skin = doc["skins"][index]
            names = [doc["nodes"][joint].get("name") for joint in skin["joints"]]
            if not names or None in names or len(set(names)) != len(names):
                continue
            if "inverseBindMatrices" in skin:
                accessor = doc["accessors"][skin["inverseBindMatrices"]]
                if (accessor.get("type") != "MAT4" or accessor.get("componentType") != 5126
                        or accessor.get("count",0)<len(names) or "sparse" in accessor
                        or "bufferView" not in accessor):
                    continue
                view = doc["bufferViews"][accessor["bufferView"]]
                offset = view.get("byteOffset",0)+accessor.get("byteOffset",0)
                stride = view.get("byteStride",64)
                end = offset+stride*(len(names)-1)+64
                if (view["buffer"] != 0 or stride < 64 or blob is None
                        or end > min(len(blob),view.get("byteOffset",0)+view["byteLength"])):
                    continue
                values = np.ndarray((len(names),16),dtype="<f4",buffer=blob,offset=offset,strides=(stride,4))
            else:
                values = np.tile(np.eye(4).reshape(16),(len(names),1))
            result.append(dict(zip(names,values)))
        return result

    expected, found = bindings(rig), bindings(source)
    return bool(found) and all(any(
        set(candidate)==set(approved)
        and all(np.allclose(candidate[key],approved[key],atol=1.e-6,rtol=0.) for key in candidate)
        for approved in expected) for candidate in found)


def clip_poses(path, required):

    if not required or not path.is_file():
        return {}
    clip = read(path).get("clip", {})
    if not clip.get("name"):
        return {}
    stations = {re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_"): seconds
                for label, seconds in clip.get("at", {}).items()}
    return {name: {"clip": clip["name"], "frame": round(stations[name]*24)}
            for name in required if name != "rest" and name in stations}


def grown_settings(options, kind, marks_folder, name):
    if kind != "wrap" or not isinstance(options, dict) or options.keys() - {
        "coverage", "binding", "bone", "hem_m", "front_open", "rear_occluders"
    }:
        raise ValueError(f"{name}: use grown_panel options and put edge_ANGLE.png beside the layer drawings")
    marks_folder = marks_folder.resolve()
    if options.get("coverage") not in {"sleeveless_trunk", "front_panel"}:
        raise ValueError(f"{name}: set grown_panel.coverage to sleeveless_trunk or front_panel")
    binding = options.get("binding", "soft")
    if binding not in {"soft", "stiff"} or binding == "stiff" and not isinstance(options.get("bone"), str):
        raise ValueError(f"{name}: choose soft binding or supply the stiff binding bone")
    if not isinstance(options.get("front_open", False), bool):
        raise ValueError(f"{name}: set grown_panel.front_open to true or false")
    if "hem_m" in options:
        from capabilities.garmentextract.marks import number

        number(options["hem_m"], 0, 10, f"{name}.grown_panel.hem_m")
    if "rear_occluders" in options:
        filename = options["rear_occluders"]
        if not isinstance(filename, str) or Path(filename).is_absolute():
            raise ValueError(f"{name}: use a rear occluder PNG relative to the layer drawings")
        rear = (marks_folder / filename).resolve()
        if rear.suffix.lower() != ".png" or not rear.is_relative_to(marks_folder):
            raise ValueError(f"{name}: keep the rear occluder PNG inside the layer drawings")
        options = dict(options, rear_occluders=rear)
    return dict(options, own_edges={
        path.stem.removeprefix("edge_"): path for path in marks_folder.glob("edge_[0-9][0-9][0-9].png")})


def staged(inventory, dest, shapes=()):
    import numpy as np
    from PIL import Image
    inventory = Path(inventory).resolve()
    root = inventory.parent.parent
    rig = root/"5-rig/rig.glb"
    if not rig.is_file():
        raise ValueError("Waiting for 5-rig/rig.glb")
    report = read(inventory)
    rows = report.get("layers")
    excluded = {f"{int(angle):03d}" for angle in report.get("exclude_outline", [])}
    if not isinstance(rows,list) or not rows:
        raise ValueError("Wait for the completed layer inventory in 2-layers/step.json")
    count = sum(fit_kind(row) not in SURFACE_FORMS and row.get("form") not in {"shoulder_band","stand_collar","grown_panel"}
                and not row.get("object_source") for row in rows)
    if shapes and len(shapes) != count:
        raise ValueError("Supply one generated shape per object-only layer in outermost-first order")
    generated = iter(shapes)
    model_camera = root/"4-model/camera.json"
    camera = read(model_camera if model_camera.is_file() else root/"1-sheet/camera.json")
    if "image_size" not in camera:
        camera["image_size"]=camera.get("picture_size")
    camera["views"]={f"{int(angle):03d}":value for angle,value in camera["views"].items()}
    labelled_rigid = {key for row in rows if fit_kind(row) in {"hard","rigid"}
                      for key in (row.get("id",""),) if re.fullmatch(r"[a-z0-9_-]{1,48}",key)
                      and any((root/"2-layers"/key).glob("seen_*.png"))}
    sheet_camera = (read(root/"1-sheet/camera.json")
                    if labelled_rigid or any(row.get("register_rigid") or row.get("body_press_mm") for row in rows) else None)
    if sheet_camera is not None:
        sheet_camera["image_size"] = sheet_camera.get("image_size",sheet_camera.get("picture_size"))
        sheet_camera["views"] = {f"{int(angle):03d}":value for angle,value in sheet_camera["views"].items()}
        if sheet_camera["image_size"]!=camera["image_size"]:
            raise ValueError("Rigid registration needs the sheet and fitting camera to share the drawing canvas")
    destination = dest/"staged-marks"
    destination.mkdir(exist_ok=True)
    objects, parts = [], {}
    for index,row in enumerate(rows):
        key=row.get("id","")
        if not re.fullmatch(r"[a-z0-9_-]{1,48}",key) or key in parts:
            raise ValueError("Use one distinct lowercase ID for each staged object")
        kind=fit_kind(row)
        shoulder_band = row.get("form")=="shoulder_band"
        stand_collar = row.get("form")=="stand_collar"
        grown_panel = row.get("form") == "grown_panel"
        measured_surface = kind in SURFACE_FORMS or shoulder_band or stand_collar or grown_panel
        if kind not in KINDS:
            raise ValueError(f"Unknown fit_kind for {key}")
        kind="rigid" if kind=="hard" else kind
        object_folder = root/"6-objects"/key
        directory = object_folder/"_shape"
        reference = directory/"reference.glb"
        explicit_source = row.get("object_source")
        if measured_surface:
            source = None
        elif explicit_source:
            if not isinstance(explicit_source, str):
                raise ValueError(f"{key}: object_source must name a GLB file")
            relative = Path(explicit_source)
            if relative.is_absolute() or ".." in relative.parts or relative.suffix.lower()!=".glb":
                raise ValueError(f"{key}: object_source must be a GLB path relative to the object's folder")
            source = object_folder/relative
            if not source.is_file():
                raise ValueError(f"{key}: waiting for the selected object source {relative}")
        elif shapes:
            source = next(generated)
        else:
            preferred = ("surface.glb","color.glb") if kind == "wrap" else ("color.glb","surface.glb")
            source=next((file for name in preferred
                         if (file:=directory/name).is_file()),None)
        if source is None and not measured_surface and kind != "wrap" and not (kind == "shoulders" and row.get("fitted")):
            raise ValueError(f"Waiting for the object-only shape of {key}")
        layer={"name":key,"kind":kind,"layer":len(rows)-index-1}
        if shoulder_band:
            layer["shoulder_band"] = True
        if stand_collar:
            layer["stand_collar"] = True
        if grown_panel:
            layer["grown_panel"] = grown_settings(
                row.get("grown_panel", {}), kind, root / "2-layers" / key, key
            )
            layer["thickness_mm"] = row.get("thickness_mm", 3.)
        if row.get("with"):
            layer["with"] = row["with"]
        for key_name in ("trunk","hands","over","trim","neck_band","surface_mount","tone","seat_on","upright","recess_underlay","shoulder_profile_paths","crossed","register_rigid","shoulder_binding",
                         "rigid_outline_mm","body_press_mm","fixed_rigid_scale"):
            if key_name in row:
                layer[key_name] = trims(row[key_name]) if key_name == "trim" else row[key_name]
        if "register_rigid" not in layer and key in labelled_rigid:
            layer["register_rigid"] = True
        if layer.get("body_press_mm") is not None:
            layer["register_rigid"] = True
        if layer.get("register_rigid"):
            layer["registration_camera"] = sheet_camera
        layer["paint_sources"] = []
        layer["sheet_pictures"] = {angle:root/"1-sheet"/f"view_{angle}.png" for angle in ANGLES}
        layer["material_marks"] = {
            path.stem.removeprefix("material_"): path for path in
            (root/"2-layers"/key).glob("material_*_*.png")
            if re.fullmatch(r"material_[a-z_]+_[0-9]{3}",path.stem)
        }
        hair_angles = ()
        generated_outlines = {}
        if kind == "close_hair":
            folder = root / "2-layers" / key
            layer["colour"] = folder / "sample.png"
            if not layer["colour"].is_file():
                layer["colour"] = folder / "colour.png"
            layer["drawings"] = {angle:path for angle in ANGLES
                                 if (path:=root/"1-sheet"/f"view_{angle}.png").is_file()}
            path = object_folder/"object.glb"
            if row.get("fitted", path.is_file()):
                if not path.is_file():
                    raise ValueError(f"{key}: waiting for the bound close hair")
                if skin_matches(path, rig):
                    layer["prefit"] = path
                else:
                    reason = "the existing close-hair joint names or inverse bind matrices differ from 5-rig/rig.glb"
                    if row.get("fitted") is True:
                        raise ValueError(f"{key}: {reason}")
                    layer["prefit_rejected"] = reason
        elif kind == "long_hair":
            folder = root / "2-layers" / key
            guides = folder/"line.json"
            mode = row.get("hair_guides", "authored" if guides.is_file() else "auto")
            if mode == "auto":
                from .hair_trace import cached_guides

                trace_dir = destination / (key+"-trace")
                layer["line"], generated_outlines, layer["trace_report"] = cached_guides(
                    root,key,camera,trace_dir)
                audit = {}
                for path in trace_dir.glob("audit_*.png"):
                    name,angle = path.stem.removeprefix("audit_").rsplit("_",1)
                    with Image.open(path) as image:
                        audit.setdefault(angle,{})[name] = np.array(image)>=128
                layer["hair_audit"] = audit
                layer["scalp_labels"] = {}
                for path in trace_dir.glob("scalp_*.png"):
                    angle = path.stem.removeprefix("scalp_")
                    with Image.open(path) as image:
                        layer["scalp_labels"][angle] = np.array(image)>=128
                layer["ear_labels"] = {}
                for path in trace_dir.glob("ear_*.png"):
                    with Image.open(path) as image:
                        layer["ear_labels"][path.stem.removeprefix("ear_")] = np.array(image)>=128
            elif mode == "authored" and guides.is_file():
                from .hair_trace import load_labels

                layer["line"] = read(guides)
                try:
                    labels,_,_ = load_labels(root,key,camera["image_size"],angles=tuple(camera["views"]))
                except ValueError:
                    labels = {}
                if len(labels)>=2:
                    layer["scalp_labels"] = labels
            else:
                raise ValueError(f"{key}: hair_guides needs auto or an existing authored line.json")
            if layer.get("scalp_labels") and (model := root/"4-model"/"model.npz").is_file():
                from .hair_surface import anatomical_ears

                layer["ear_vertices"] = anatomical_ears(model)
                layer["bald_pictures"] = {angle:path for angle in layer["scalp_labels"]
                                          if (path:=root/"3-base"/f"cut_{angle}.png").is_file()}
            omit = row.get("omit_locks", [])
            if not isinstance(omit, list) or any(not isinstance(name, str) for name in omit):
                raise ValueError(f"{key}: omit_locks must list the names of measured locks")
            for name in omit:
                if layer["line"] is not None:
                    layer["line"].get("locks", {}).pop(name, None)
            layer["cap_swatch"] = folder / "cap.png"
            layer["lock_swatch"] = folder / "lock.png"
            layer["lock_pictures"] = {angle:path for angle in camera["views"]
                                      if (path:=folder/f"object_{angle}.png").is_file()}
            layer["sheet_pictures"] = {angle:path for angle in camera["views"]
                                       if (path:=root/"1-sheet"/f"view_{angle}.png").is_file()}
            if not layer["cap_swatch"].is_file():
                layer["cap_swatch"] = folder/"object_000.png"
            if not layer["lock_swatch"].is_file():
                layer["lock_swatch"] = layer["cap_swatch"]
            hair_angles = tuple(generated_outlines) if generated_outlines else tuple(
                angle for angle in camera["views"] if (folder/f"outline_{angle}.png").is_file())
            layer["cap_pictures"] = {angle:path for angle in camera["views"]
                                     if (path:=folder/f"cap_{angle}.png").is_file()}
            if not layer["cap_pictures"] and not generated_outlines:
                layer["cap_pictures"] = {angle:folder/f"outline_{angle}.png"
                                          for angle in hair_angles}
        elif kind == "close":
            folder = root / "2-layers" / key
            layer["pictures"] = {}
            if (file := folder / "cuff.json").is_file():
                layer["cuffs"] = read(file)
                if {"back","palm"} <= layer["cuffs"].keys():
                    layer["straight"] = folder
            layer["thickness_mm"] = row.get("thickness_mm", 2.)
        elif kind == "band":
            folder = root / "2-layers" / key
            layer["band"] = read(folder / "line.json")
            layer["prefit"] = root/"6-objects"/key/"object.glb"
            if not layer["prefit"].is_file():
                raise ValueError(f"Waiting for the placed band {key}/object.glb")
            if layer["band"].get("fitting", True):
                layer["buckle"] = [folder / "fitting_000.png", folder / "fitting_090.png"]
        elif source is not None:
            layer["shape"] = source
        if kind in {"wrap","shoulders"}:
            if row.get("fitted"):
                baked_object = root/"6-objects"/key/"object.glb"
                openings = baked_object.with_name("wrap-openings.npz")
                if not baked_object.is_file():
                    raise ValueError(f"{key}: waiting for the bound object")
                layer["prefit"] = baked_object
                if openings.is_file():
                    layer["openings"] = openings
                elif kind == "wrap" or row.get("trim"):
                    raise ValueError(f"{key}: waiting for the bound object's opening coordinates")
            if kind == "shoulders":
                layer["pictures"] = {}
            if row.get("coverage") not in (None, "upper", "lower"):
                raise ValueError(f"{key}: wrap coverage must be upper or lower")
            if "coverage" in row:
                layer["coverage"] = row["coverage"]
                layer["pictures"] = {}
            if (file := directory / "painted.glb").is_file():
                layer["paint"] = file
            # Preserve the legacy wrap option when reading an older inventory.
            hem_mode = row.get("hem_mode", row.get("skirt"))
            if hem_mode is not None:
                layer["skirt"] = hem_mode
            if (file := root/"2-layers"/key/"cuff.json").is_file():
                layer["cuffs"] = read(file)
        if reference.is_file() and not measured_surface:
            layer["reference"]=reference
        meta = source.with_name("shape.json") if explicit_source and source is not None else directory/"shape.json"
        placement = read(meta) if meta.is_file() and (not shapes or explicit_source) else {}
        if (placement.get("finish") or {}).get("kind") in {"card_solid", "raw"}:
            layer["card_solid"] = True
            layer["tone"] = False
        mirror = row.get("mirror_side", placement.get("mirror_side"))
        if mirror is None and shapes and not explicit_source and kind in {"foot","hand","forearm"}:
            mirror = "left"
        if mirror is not None:
            if mirror not in {"left","right"}:
                raise ValueError(f"{key}: mirror_side must be left or right")
            layer["mirror_side"] = mirror
            turn = row.get("turn_degrees", placement.get("turn_degrees"))
            if turn is not None:
                layer["turn_degrees"] = turn
        mask_files, unknown_files = {}, {}
        angles = tuple(dict.fromkeys((*ANGLES,*hair_angles))) if kind == "long_hair" else ANGLES
        if layer.get("register_rigid") or grown_panel:
            available = (angle for angle in camera["views"]
                         if (root / "2-layers" / key / f"object_{angle}.png").is_file())
            angles = tuple(dict.fromkeys((*angles, *available)))
        occluded = row.get("occluded_views", [])
        if not isinstance(occluded, list) or any(angle not in camera["views"] for angle in occluded):
            raise ValueError(f"{key}: occluded_views must list calibrated view angles")
        if occluded:
            layer["occluded_views"] = occluded
        for angle in (("000","180") if row.get("views")=="two" else angles):
            picture=root/"2-layers"/key/f"object_{angle}.png"
            if (angle in excluded and not shoulder_band) or angle in occluded:
                if picture.is_file():
                    if kind in {"shoulders","wrap"} and "pictures" in layer:
                        layer["pictures"][angle] = picture
                    layer["paint_sources"].append(picture)
                continue
            if row.get("visible_marks"):
                if angle in row["visible_marks"]:
                    mask=f"{key}-{angle}.png"
                    copy_outline(picture.with_name(f"mount_{angle}.png"),destination/mask,camera["image_size"],key)
                    mask_files[angle]=mask
                    layer["paint_sources"].append(picture)
                continue
            if kind in {"close_hair", "long_hair"}:
                outline = generated_outlines.get(angle) if generated_outlines else picture.with_name(f"outline_{angle}.png")
                if outline is not None and outline.is_file():
                    mask = f"{key}-{angle}.png"
                    copy_outline(outline, destination/mask, camera["image_size"], f"{key} {angle}")
                    mask_files[angle] = mask
                    continue
                if kind == "long_hair":
                    if generated_outlines or layer.get("scalp_labels"):
                        continue
                    raise ValueError(f"{key} {angle}: waiting for the registered hair label")
                if not picture.is_file():
                    continue
            if kind in {"close", "band"} and not picture.is_file():
                layer.setdefault("skipped", {})[angle] = "No registered picture."
                continue
            with Image.open(picture) as image:
                if image.mode!="RGBA" or tuple(image.size)!=tuple(camera["image_size"]):
                    raise ValueError(f"{key} {angle}: expected the calibrated RGBA object PNG")
                mask=f"{key}-{angle}.png"
                image.getchannel("A").save(destination/mask)
            mask_files[angle] = mask
            if kind=="wrap" or layer.get("register_rigid"):
                visible = "mask" if kind=="wrap" else "seen"
                for stem, marks_for_view in ((visible, mask_files), ("unknown", unknown_files)):
                    outline = picture.with_name(f"{stem}_{angle}.png")
                    if stem=="unknown" and not outline.is_file():
                        outline = picture.with_name(f"covered_{angle}.png")
                    if outline.is_file():
                        label = f"{key}-{stem}-{angle}.png"
                        copy_outline(outline, destination/label, camera["image_size"], f"{key} {angle}")
                        marks_for_view[angle] = label
                from .own_mask import own_outline
                path = destination/mask_files[angle]
                with Image.open(path) as im:
                    visible_mask = np.asarray(im)>127
                isolated = own_outline(picture,angle,visible_mask)
                if not np.array_equal(visible_mask,isolated):
                    Image.fromarray(isolated.astype("uint8")*255).save(path)
                if angle in unknown_files:
                    with Image.open(destination / unknown_files[angle]) as hidden:
                        if (np.asarray(hidden) > 127).sum() > .65 * isolated.sum():
                            layer.setdefault("skipped", {})[angle] = "More than 65% hidden. Paint only."
                            mask_files.pop(angle)
                            unknown_files.pop(angle)
            if "pictures" in layer:
                layer["pictures"][angle] = picture
            layer["paint_sources"].append(picture)
        if kind == "shoulders" and row.get("shoulder_panels") and not row.get("fitted"):
            layer["shoulder_panels"] = True
            for angle in ("000", "180"):
                native = root/"2-layers"/key/"_large"/f"{angle}.png"
                if native.is_file():
                    layer["pictures"][angle] = native
            for angle in ("045", "135", "225", "315"):
                sheet = root/"1-sheet"/f"view_{angle}.png"
                if sheet.is_file() and angle in camera["views"]:
                    layer["pictures"][angle] = sheet
        if kind == "wrap" and "pictures" in layer:
            folder = root/"2-layers"/key
            material_masks = {}
            for tag,path in layer["material_marks"].items():
                material,angle = tag.rsplit("_",1)
                material_masks.setdefault(angle,{})[material] = path
            if material_masks:
                layer["material_masks"] = material_masks
            if layer.get("coverage")=="upper":
                for angle in ("045","135","225","315"):
                    sheet = root/"1-sheet"/f"view_{angle}.png"
                    if angle in camera["views"] and sheet.is_file():
                        layer["sheet_pictures"][angle] = sheet
                for angle in ("045","315"):
                    picture = folder/f"object_{angle}.png"
                    if picture.is_file() and angle in camera["views"]:
                        layer["pictures"][angle] = picture
        if kind == "close_hair":
            layer["paint_sources"] = [layer["colour"]]
        if kind == "long_hair":
            layer["paint_sources"] = [layer["cap_swatch"],layer["lock_swatch"]]
        parts[key]={"masks":mask_files,"unknown":unknown_files}
        objects.append(layer)
    # A boot or belt can supply an outline before the object is fitted.
    for row in rows:
        for field in ("belt_from","hem_from","gather_to","section_from","visible_hem_from"):
            key=row.get(field)
            if not key or key in parts:
                continue
            if not re.fullmatch(r"[a-z0-9_-]{1,48}",key):
                raise ValueError(f"Invalid companion for {field}")
            masks={}
            registered = list((root/"2-layers"/key).glob("mask_???.png"))
            for angle in ANGLES:
                if field == "belt_from" and angle != "000" and (root/"2-layers"/key/"mask_000.png").is_file():
                    continue
                if field == "section_from" and angle in ("090", "270") and key.startswith("dressed-"):
                    # The isolated side drawing contains only the near leg.
                    picture = root/"2-layers"/key[8:]/f"object_{angle}.png"
                    if picture.is_file():
                        masks[angle] = f"{key}-{angle}.png"
                        copy_outline(picture, destination/masks[angle], camera["image_size"], key)
                        continue
                if field == "section_from" and key.startswith("dressed-"):
                    label = root/"2-layers/_work/00-dressed/labels"/angle/(key[8:]+".png")
                    if label.is_file():
                        masks[angle] = f"{key}-{angle}.png"
                        copy_outline(label, destination/masks[angle], camera["image_size"], key)
                    continue
                outline = root/"2-layers"/key/f"mask_{angle}.png"
                if outline.is_file():
                    masks[angle] = f"{key}-{angle}.png"
                    copy_outline(outline, destination/masks[angle], camera["image_size"], key)
                    continue
                if registered and field == "belt_from":
                    continue
                path=root/"2-layers"/key/f"object_{angle}.png"
                if path.is_file():
                    with Image.open(path) as image:
                        masks[angle]=f"{key}-{angle}.png"
                        image.getchannel("A").save(destination/masks[angle])
            for obj in objects:
                if obj["name"] == row["id"]:
                    for missing in sorted(set(ANGLES)-masks.keys()):
                        obj.setdefault("skipped", {})[field+"/"+missing] = "Companion mark unavailable or excluded."
            if masks:
                parts[key]={"masks":masks,"unknown":{}}
    body_keep = {}
    for angle in camera["views"]:
        path = root/"2-layers"/f"body_keep_{angle}.png"
        if path.is_file():
            label = f"body-keep-{angle}.png"
            copy_outline(path,destination/label,camera["image_size"],f"body keep {angle}")
            body_keep[angle] = label
    marks=destination/"marks.json"
    marks.write_text(json.dumps({"camera":camera,"pieces":parts,"body_keep":body_keep})+"\n")
    return rig, marks, list(reversed(objects)), root/"5-rig"/"poses.json"
