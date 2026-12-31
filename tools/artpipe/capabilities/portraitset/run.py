"""Apply independent expression edits, optional incremental base reuse, sheet assembly and face consistency."""
import json
import shutil

from PIL import Image, ImageChops, ImageStat

import design_views
import model_profiles
import model_registry
import step_cache
import visual
from .plan import finds_face, parse_expressions


def locked_style(step, source, path):
    # Consume looklock's portable record. No implicit reads of paths in the record.
    record = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(record, dict) or record.get("schema") != "artpipe.look.v1":
        raise ValueError("Expected a looklock v1 record")
    digest = record.pop("look_hash", None)
    if digest != step_cache.digest(record):
        raise ValueError("Look hash drift")
    if record["model"] != step["model"] or record["loras"] or len(record["references"]) != 1:
        raise ValueError("Use the same model, one portrait reference and no adapters")
    if record["seed_policy"] == "fixed" and record["seed"] != step["seed"]:
        raise ValueError("Use the fixed look seed")
    profile = model_profiles.metadata(step["model"])
    rows = model_profiles.weight_rows({step["model"]: profile}, model_registry.load_locks())
    pins = {row["path"]: row["sha256"] for row in rows}
    pins[record["references"][0]] = step_cache.sha(source)
    if pins != record["sha256"]:
        raise ValueError("Look model or portrait digest changed")
    palette = record["palette"]
    return record["style"] + (" Palette: " + ", ".join(palette) if palette else "")


def region(step, key, size, resolve):
    if key in step:
        return visual._edit_mask(resolve(step[key]), size)
    x, y, w, h = step[key + "_box"]
    if x + w > size[0] or y + h > size[1]:
        raise ValueError(f"{key}_box extends past the portrait")
    mask = Image.new("L", size)
    mask.paste(255, (x, y, x + w, y + h))
    return mask


def lids(eyes):
    """The eye mask widened to the lids, with a soft edge.

    A mask of the eyes covers the eyeball or only the iris. Pasted that tightly, the outline of the open lid stays
    around the closed one. Lids reach about a third of the distance between the eyes to each side, a fifth up and
    down. An area that is no pair of spots, such as a box over both eyes, is used as it is."""
    import numpy as np
    from scipy import ndimage

    a = np.asarray(eyes)
    labels, count = ndimage.label(a >= 128)
    if not count:
        return eyes
    sizes = np.bincount(labels.ravel())[1:]
    spots = [i + 1 for i in np.argsort(sizes)[::-1][:2] if sizes[i] >= 0.2 * sizes.max()]
    boxes = [ndimage.find_objects(labels)[i - 1] for i in spots]
    wide = max(b[1].stop - b[1].start for b in boxes)
    middles = [((b[1].start + b[1].stop) / 2, (b[0].start + b[0].stop) / 2) for b in boxes]
    if len(spots) == 2:
        apart = float(np.hypot(middles[0][0] - middles[1][0], middles[0][1] - middles[1][1]))
        if wide > 0.8 * apart:
            return eyes
    else:
        box = boxes[0]
        if wide > 2.6 * (box[0].stop - box[0].start) or sizes.max() >= 0.98 * wide * (box[0].stop - box[0].start):
            return eyes     # both eyes in one area, or a drawn box
        apart = 1.9 * wide
    y, x = np.mgrid[:a.shape[0], :a.shape[1]]
    out = a.astype(np.float32)
    for cx, cy in middles:
        reach = np.hypot((x - cx) / (0.36 * apart), (y - cy) / (0.23 * apart))
        out = np.maximum(out, 255 * np.clip((1 - reach) / 0.25, 0, 1))
    return Image.fromarray(np.rint(out).astype(np.uint8))


def find_regions(path, size, *, find=None):
    """Boxes [x, y, width, height] of the face and of the eyes, and how they were found."""
    import face_find

    found = (find or face_find.find)(path)
    if not found["faces"]:
        why = "".join(f" {text}" for text in found.get("missing", {}).values())
        raise face_find.NoFace("No face was found in the portrait. Give face_box [x,y,width,height] in pixels." + why)
    face = found["faces"][0]
    unit = face["eyes_apart"]

    def box(points, side, above, below):
        xs, ys = [p[0] for p in points], [p[1] for p in points]
        x0, y0 = max(0, round(min(xs) - side * unit)), max(0, round(min(ys) - above * unit))
        x1, y1 = min(size[0], round(max(xs) + side * unit)), min(size[1], round(max(ys) + below * unit))
        return [x0, y0, x1 - x0, y1 - y0]

    # Room for raised brows above and a dropped jaw below.
    whole = box(face["outline"], .12, .2, .3)
    eyes = box(face["eyes"], .42, .34, .3)
    x0, y0 = max(whole[0], eyes[0]), max(whole[1], eyes[1])
    x1, y1 = min(whole[0] + whole[2], eyes[0] + eyes[2]), min(whole[1] + whole[3], eyes[1] + eyes[3])
    return {"face_box": whole, "eyes_box": [x0, y0, x1 - x0, y1 - y0], "found_by": face["found_by"], "face": face["kind"]}


def drift(source, image, outside):
    delta = ImageChops.difference(source.convert("RGB"), image.convert("RGB"))
    stats = ImageStat.Stat(delta, outside)
    return {"changed": any(high for _, high in stats.extrema), "mae": sum(stats.mean) / 3}


def run(step, dest, resolve, render, *, embed_fn=None):
    path = resolve(step["input"])
    with Image.open(path) as image:
        source = image.convert("RGBA")
    found = None
    if finds_face(step):
        found = find_regions(path, source.size)
        given = {"face", "face_box"} & set(step)
        step = {**({} if given else {"face_box": found["face_box"]}),
                **({} if {"eyes", "eyes_box"} & set(step) else {"eyes_box": found["eyes_box"]}), **step}
    face = region(step, "face", source.size, resolve)
    outside = face.point(lambda v: 0 if v else 255)
    if not outside.getbbox():
        raise ValueError("Face must leave protected pixels for drift measurement")
    alpha = source.getchannel("A")
    parsed = parse_expressions(step["expressions"], step["seed"])
    edits = [(row["file"], row["name"], row["prompt"], face, row["seed"]) for row in parsed]
    if "blink" in step:
        eyes = region(step, "eyes", source.size, resolve)
        spill = sum(ImageChops.subtract(eyes, face).histogram()[1:]) / max(1, sum(eyes.histogram()[1:]))
        if spill > (.1 if "eyes" in step else 0):  # a segmented lash may reach past the face edge: it is clipped
            raise ValueError(f"Eyes must fit within face coverage: {spill:.0%} of the eyes lie outside it")
        eyes = ImageChops.darker(eyes, face)
        if "eyes" in step:
            eyes = ImageChops.darker(lids(eyes), face)
        eyes = ImageChops.multiply(eyes, alpha.point(lambda a: 255 if a == 255 else 0))
        if not eyes.getbbox():
            raise ValueError("Blink needs opaque eye pixels")
        edits.append(("closed.png", "blink", step["blink"], eyes, step["seed"]))

    base_dir = None
    base_edits: dict[tuple[str, str], dict] = {}
    if "base" in step:
        base_json = resolve(step["base"])
        base_dir = base_json.parent
        base_doc = json.loads(base_json.read_text(encoding="utf-8-sig"))
        if not isinstance(base_doc, dict) or not isinstance(base_doc.get("edits"), list):
            raise ValueError("base must be a portraitset set.json file")
        if tuple(base_doc.get("size", ())) != source.size:
            raise ValueError("base portrait dimensions differ from input")
        for prev in base_doc["edits"]:
            if isinstance(prev, dict) and "image" in prev and "prompt" in prev:
                base_edits[(prev["image"], prev["prompt"])] = prev

    style = locked_style(step, path, resolve(step["look"])) if "look" in step else ""
    if base_dir is not None and (base_dir / "base.png").is_file():
        with Image.open(base_dir / "base.png") as prev_base:
            same_base = prev_base.convert("RGBA").tobytes() == source.tobytes()
        if same_base:
            shutil.copyfile(base_dir / "base.png", dest / "base.png")
        else:
            source.save(dest / "base.png")
    else:
        source.save(dest / "base.png")

    scratch = dest / "_raw"
    scratch.mkdir(exist_ok=True)
    report = {"base": "base.png", "seed": step["seed"], "size": list(source.size), "edits": []}
    if found:
        report["found"] = found
    sheet_items = [("base", dest / "base.png")]

    for file_name, label, prompt, mask, edit_seed in edits:
        prev_row = base_edits.get((file_name, prompt))
        can_reuse = (
            prev_row is not None
            and base_dir is not None
            and (base_dir / file_name).is_file()
            and (file_name != "closed.png" or (base_dir / "blink.png").is_file())
        )
        if can_reuse:
            shutil.copyfile(base_dir / file_name, dest / file_name)
            if file_name == "closed.png":
                shutil.copyfile(base_dir / "blink.png", dest / "blink.png")
            with Image.open(dest / file_name) as copied:
                final_im = copied.convert("RGBA")
            entry = {
                "image": file_name,
                "name": label,
                "prompt": prompt,
                "raw_outside": prev_row.get("raw_outside", {"changed": False, "mae": 0.0}),
                **({"layer": "blink.png"} if file_name == "closed.png" else {}),
                "protected": not drift(source, final_im, outside)["changed"] and final_im.getchannel("A").tobytes() == alpha.tobytes(),
                "inherited": True,
                "sha256": step_cache.sha(dest / file_name),
            }
            report["edits"].append(entry)
            sheet_items.append((label, dest / file_name))
            continue

        import repaint

        job = dict(kind="edit", input=step["input"], model=step["model"], prompt=prompt,
                   style=style, seed=edit_seed, steps=step["steps"])
        raw = visual.visual(job, scratch, resolve, render)
        blink_dest = (dest / "blink.png") if file_name == "closed.png" else None
        final, raw_outside, protected = repaint.portraitset_paste(
            source,
            raw,
            mask,
            alpha=alpha,
            outside=outside,
            dest_file=dest / file_name,
            blink_dest=blink_dest,
            drift_fn=drift,
        )
        entry = {"image": file_name, "name": label, "prompt": prompt, "raw_outside": raw_outside}
        if blink_dest is not None:
            entry["layer"] = "blink.png"
        entry["protected"] = protected
        entry["inherited"] = False
        entry["sha256"] = step_cache.sha(dest / file_name)
        report["edits"].append(entry)
        sheet_items.append((label, dest / file_name))

    shutil.rmtree(scratch, ignore_errors=True)

    if step.get("sheet"):
        import compose
        compose.assemble_sheet(sheet_items, dest / "sheet.png")
        report["sheet"] = "sheet.png"

    if step.get("consistency"):
        import numpy as np

        fx0, fy0, fx1, fy1 = face.getbbox()
        fbox = [fx0, fy0, fx1 - fx0, fy1 - fy0]
        base_rgba = np.asarray(source, dtype=np.uint8)
        _, base_fg, _ = design_views.extract_foreground(base_rgba)
        base_info = design_views.silhouette_info(base_fg)
        cons_entries = []
        for row in report["edits"]:
            with Image.open(dest / row["image"]) as eim:
                ergba = np.asarray(eim.convert("RGBA"), dtype=np.uint8)
            cons_entries.append({
                "name": row["name"],
                "rgba": ergba,
                "normalized": True,
                "allow_edge_contact": True,
                "yaw": 0.0,
                "raw_info": base_info,
                "final_info": base_info,
            })
        thresholds = {}
        if step.get("min_similarity") is not None:
            thresholds["min_face_similarity"] = float(step["min_similarity"])
        cons = design_views.evaluate_consistency(
            cons_entries,
            reference_rgba=base_rgba,
            reference_name="base.png",
            face_box=fbox,
            enable_embeddings=True,
            thresholds=thresholds,
            embed_fn=embed_fn,
        )
        report["consistency"] = cons
        for row in report["edits"]:
            vstat = cons["views"].get(row["name"], {})
            row["face_similarity"] = vstat.get("face_similarity")
            row["palette_match"] = vstat.get("palette_match")
            row["drifted"] = vstat.get("drifted", False)

    result = dest / "set.json"
    result.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return result


def measure(step, path):
    doc = json.loads(path.read_text(encoding="utf-8"))
    edits = doc["edits"]
    out = {
        "protected": all(row["protected"] for row in edits),
        "outside_mae": max(row["raw_outside"]["mae"] for row in edits),
    }
    if "consistency" in doc:
        sims = [v["face_similarity"] for v in doc["consistency"].get("views", {}).values()
                if v.get("face_similarity") is not None]
        if sims:
            out["similarity"] = min(sims)
    return out
