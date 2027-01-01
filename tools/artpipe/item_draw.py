"""Draw one peeled layer. Run from the checkout as item_draw.py ROOT ID."""
import hashlib
import json
import os
import re
from pathlib import Path
import shlex
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
import sys

import cv2 as cv
import numpy as np

import item_crossings
import item_mend
import item_ground
import item_isolate
import item_detail
import item_finish
import item_materials
import item_occlusion
from occlusion_fill import complete_occlusion
import item_opened
import item_order
import item_outline
import item_register
import item_whole
import layer_paint
import item_wrap_marks
import item_review
import item_restore
import item_profile
import item_tone
from paths import cli_command, resolve_runtime_home

ROOT = Path(__file__).resolve().parents[2]
ANGLES = ("000", "090", "180", "270")
METAL = re.compile(r"\b(metal|steel|silver|iron|chrome|tin|pewter|aluminium|mail|chainmail)\b", re.I)
SIDE = dict(zip(ANGLES, ("front", "left profile facing left", "rear from behind",
                         "right profile facing right")))


def stage_folder(key):
    """Where the inputs of one drawing lie, so that a finished drawing is found again."""
    from owned_paths import check_tree, component, destination
    folder = destination(ROOT, Path("input/item-draw") / component(key))
    check_tree(folder)
    return folder


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")


def save(path, pixels):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv.imwrite(str(path), pixels):
        raise OSError(f"Cannot write {path}")


def crop(image):
    x, y, w, h = cv.boundingRect((image[:, :, 3] >= 128).astype('uint8'))
    if min(w, h) < 2:
        raise ValueError("Missing or empty reference")
    return image[y:y+h, x:x+w], (x, y, w, h)


def square(image, span, size=1024):
    cut, _ = crop(image)
    scale = span / max(cut.shape[:2])
    cut = cv.resize(cut, None, fx=scale, fy=scale, interpolation=cv.INTER_CUBIC)
    h, w = cut.shape[:2]
    out = np.zeros((size, size, 4), np.uint8)
    x, y = (size-w)//2, (size-h)//2
    out[y:y+h, x:x+w] = cut
    return out


def member(image, angle):
    """Take the own left in elevation and the nearest complete member in profile."""
    if angle in ("000", "180"):
        mid = image.shape[1] // 2
        if angle == "000":
            image[:, :mid] = 0
        else:
            image[:, mid:] = 0
    else:
        count, labels, stats, _ = cv.connectedComponentsWithStats(image[:, :, 3])
        if count > 2:
            # Feet can be staggered. Prefer the member that stands lower.
            large = 1 + np.flatnonzero(stats[1:, 4] > .45 * stats[1:, 4].max())
            near = max(large, key=lambda i: stats[i, 1] + stats[i, 3])
            image[labels != near] = 0


def part_mask(folder, row, angle, part):
    """A layer's own labels describe what remains AFTER it came off."""
    previous = row.get("_before")
    if previous:
        path = folder.parent / previous / "labels" / angle / (part + ".png")
        if path.exists():
            return path
    return folder / "labels" / angle / (part + ".png")


def reference(folder, angle, row):
    path = folder / f"seen_{angle}.png"
    image = cv.imread(str(path), -1) if path.exists() else None
    if image is None or image.ndim != 3 or image.shape[2] != 4:
        raise ValueError(f"{angle} needs the exposed cut-out")
    removed = folder / f"removed_{angle}.png"
    if removed.exists():
        image[cv.imread(str(removed), 0) < 128, 3] = 0
    if row.get("with"):
        mask = part_mask(folder, row, angle, row["id"])
        if not mask.exists():
            raise ValueError(f"{angle} needs a separate mask for the attached item")
        image[cv.imread(str(mask), 0) < 128] = 0
    if row.get("form") == "band" and angle == "000":
        # Peel may lift two belts together. Prefer the long horizontal run.
        _, marks, stats, _ = cv.connectedComponentsWithStats(image[:, :, 3])
        if len(stats) > 1:
            largest = 1 + int(stats[1:, cv.CC_STAT_WIDTH].argmax())
            if stats[largest, 2] > 3 * stats[largest, 3]:
                image[marks != largest] = 0
    if row.get("pair"):
        member(image, angle)
    # Peel can take skin together with a sleeve. Use its exposed-state
    # labels, never skin colours, to exclude the hand and forearm.
    if row.get("kind") == "cloth":
        for part in ("hand", "forearm"):
            label = part_mask(folder, row, angle, part)
            if label.exists():
                skin = cv.imread(str(label), 0) > 127
                visible = image[:, :, 3] >= 128
                if (skin & visible).sum() > .002 * visible.sum():
                    image[skin, 3] = 0
    mask = (image[:, :, 3] >= 128).astype('uint8')
    _, _, w, h = cv.boundingRect(mask)
    if not w:
        raise ValueError(f"{angle} has no visible pixels")
    # Bridge interruptions like belts, leaving the gap between legs clear.
    filled = cv.morphologyEx(mask, cv.MORPH_CLOSE,
                             np.ones((max(1, h//6 | 1), 3), np.uint8))
    path = folder / f"covered_{angle}.png"
    if path.exists() and row.get("form") != "band":
        cover = cv.imread(str(path), 0) > 127
        hull = np.zeros_like(mask)
        cv.fillConvexPoly(hull, cv.convexHull(cv.findNonZero(mask)), 1)
        filled[cover & (hull > 0)] = 1
    if row.get("form") in ("band", "close", "hair"):
        filled = mask
    image[(filled > 0) & (mask == 0)] = [*np.median(image[mask > 0, :3], axis=0), 255]
    return image


def shoe_edges(images):
    """Find the end of vertical knit above a shoe from the change in grain."""
    if set(images) != set(ANGLES):
        return images
    pieces = {}
    for angle, frame in images.items():
        patch = crop(frame)[0]
        h = len(patch)
        if h < 64:
            return images
        mask = cv.erode(patch[:, :, 3], np.ones((9, 9), np.uint8)) > 127
        light = cv.GaussianBlur(patch[:, :, :3].mean(2), (1, 15), 3)
        dx, dy = (abs(cv.Sobel(light, -1, i, 1-i)) for i in (1, 0))
        def profile(field):
            sums = (field*mask).sum(1)
            return cv.blur(sums, (1, max(3, h//25))).ravel()
        ribbed = profile(dx) > 3*profile(dy)
        begin = np.flatnonzero(ribbed[:h//6])
        if not len(begin):
            return images
        end = np.flatnonzero(~ribbed & (np.arange(h) > max(begin[0], h*.08)))
        if not len(end) or end[0] < h*.08 or end[0] > h*.55:
            return images
        cut = int(end[0])
        lower = patch[cut:].copy()
        # Follow the seam on each column up to the quarter. A sock occupies
        # the centre of the opening, between two leather edges.
        area = np.flatnonzero(mask[cut])
        if not len(area):
            return images
        length = max(1, h//6)
        energy = cv.GaussianBlur(dy, (0, 0), h*.009)
        peak = np.argmax(energy[cut:cut+length, area], axis=0)
        edge = cv.medianBlur(peak.astype(np.uint8), max(3, h//32*2+1)).ravel()
        t = np.linspace(-1, 1, len(edge))
        poly = np.polyfit(t, edge, 2)
        edge = np.clip(np.polyval(poly, t), 0, length)
        edge = np.minimum(edge, (1-abs(t))*length*2)
        lower[:, area, :] = np.where(np.arange(len(lower))[:, None, None] < edge[None, :, None],
                                     0, lower[:, area, :])
        # A rounded opening must not leave projecting tips at either side.
        radius = max(2, round(h*.022))
        disk = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2*radius+1,)*2)
        upper = np.pad((lower[:, :, 3] > 127).astype("uint8"), radius)
        clean = cv.morphologyEx(upper, cv.MORPH_OPEN, disk)[radius:-radius, radius:-radius]
        lower[:length][clean[:length] == 0] = 0
        pieces[angle] = crop(lower)[0]
    # The front defines the remaining height. The left and right profiles
    # see the same sole length, regardless of how far the sock came up.
    height = len(pieces["000"])
    depth = np.mean([pieces[k].shape[1] for k in item_profile.SIDES])
    scale = max(1, 652/height)
    size = max(1024, 32*int(np.ceil((max(depth, height, pieces["000"].shape[1])*scale+96)/32)))
    result = {}
    for k, image in pieces.items():
        width = depth if k in item_profile.SIDES else pieces["000"].shape[1]
        cut = cv.resize(image, (round(width*scale), round(height*scale)), interpolation=cv.INTER_CUBIC)
        result[k] = square(cut, max(cut.shape[:2]), size)
    return result


FOOT_FEATURES = {"toe": ("round", "pointed", "square"), "sole": ("thin", "thick", "tread"),
                 "heel": ("none", "low", "high"), "opening": ("below", "at", "above")}


def footwear(row):
    return row.get("form") == "limb" and bool(row.get("_encloses_foot"))


def observed_features(data):
    observed = {}
    for k, allowed in FOOT_FEATURES.items():
        values = data.get(k, [])
        if isinstance(values, str):
            values = values.split(",")
        if isinstance(values, list):
            tokens = [v.strip().lower() for v in values if isinstance(v, str)]
            words = [word for word in allowed if word in tokens]
            if len(words) == 1 or (k == "sole" and len(words) == 2 and "tread" in words):
                observed[k] = " ".join(words)
    return observed


def fastening(folder, row, work):
    """Read the fastening once per front crop. Keep audit evidence outside publication."""
    import vlm_client
    key = row["id"]
    label = item_profile.mask_at(item_profile.labels(folder, "000")/f"{key}.png")
    photo = item_profile.sheet(folder, "000")
    if photo is None or label is None or not label.any():
        return None
    x, y, w, h = cv.boundingRect(label.astype("uint8"))
    margin = max(4, round(.12*max(w, h)))
    pic = photo[max(0, y-margin):y+h+margin, max(0, x-margin):x+w+margin]
    scale = 960/max(pic.shape[:2])
    pic = cv.resize(pic, None, fx=scale, fy=scale, interpolation=cv.INTER_CUBIC)
    question = (f"Look only at {row['name']} in this front view. What fastener can you see on the item? "
                "Inspect the visible area closely, including narrow crossed cords, eyelets and the opening. "
                "Ignore anything on other clothing. Choose one of laces, buckle, zip, buttons, none. "
                'Answer JSON only {"fastener":"...", "evidence":"one short visible detail"}.')
    if footwear(row):
        choices = ". ".join(f"{key}: {', '.join(options)}" for key, options in FOOT_FEATURES.items())
        question += (" In that same JSON include the visible footwear features. " + choices +
                     ". Opening means relative to the ankle bone. Ignore socks. Omit each unobservable field.")
    digest = hashlib.sha256(pic.tobytes()+question.encode()).hexdigest()
    record = work/"fastener.json"
    data = json.loads(record.read_text()) if record.exists() else {}
    if data.get("input") != digest:
        if not vlm_client.configured("vision"):
            return None
        target = work/"fastener.png"
        save(target, pic)
        with vlm_client.use_role("vision", within=180):
            data = vlm_client.ask_json(question, [target], max_tokens=1000, seed=0)
        if not isinstance(data, dict) or data.get("fastener") not in ("laces", "buckle", "zip", "buttons", "none"):
            return None
        write(record, dict(data, input=digest))
    if footwear(row):
        row["_features"] = observed_features(data)
    return data["fastener"]


def near_shoe(source):
    """Separate touching profiles at their narrowest bridge, keeping the lower foot."""
    depth = cv.distanceTransform((source[:, :, 3] > 127).astype('uint8'), cv.DIST_L2, 5)
    for radius in range(2, int(depth.max()*.66)):
        _, lab, stats, _ = cv.connectedComponentsWithStats((depth >= radius).astype('uint8'))
        large = 1 + np.flatnonzero(stats[1:, 4] > stats[1:, 4].max()*.15)
        if len(large) < 2:
            continue
        near = max(large, key=lambda j: sum(stats[j, [1, 3]]))
        other = next(j for j in large if j != near)
        if stats[other, 1] >= stats[near, 1]:
            continue

        def distance(index):
            return cv.distanceTransform((lab != index).astype('uint8'), cv.DIST_L2, 5)

        source[distance(near) > distance(other)] = 0
        return


def orient_foot(image, angle):
    """A heel rises higher than the toe at the same distance from either end."""
    if angle not in item_profile.SIDES:
        return image
    a = crop(image)[0]
    mask = a[:, :, 3] >= 128
    top = np.where(mask.any(0), mask.argmax(0), len(mask))
    span = max(1, len(top)//5)
    left = np.median(top[span//2:span])
    right = np.median(top[-span:-(span//2 or 1)])
    if (angle == "090" and left < right) or (angle == "270" and left > right):
        return image[:, ::-1].copy()
    return image


def collar(image, angle):
    """Depth of opening below the tongue as a fraction of total shoe height."""
    a = crop(image)[0]
    h, w = a.shape[:2]
    mask = a[:, :, 3] > 127
    if angle in item_profile.SIDES:
        if angle == "090":
            mask = mask[:, ::-1]
        return float(np.median(mask.argmax(0)[w//10:round(.31*w)]))/h
    if angle == "000":
        return float(np.argmax(mask.sum(1) > .65*w))/h
    smooth = cv.GaussianBlur(cv.cvtColor(a, cv.COLOR_BGRA2GRAY), (0, 0), .01*h)
    slope = np.gradient(np.median(smooth[:, int(.4*w):int(.6*w)], axis=1))
    lo = int(.08*h)
    return (lo+int(slope[lo:int(.55*h)].argmax()))/h


def register_heel(images):
    """Correct a foreshortened heel when the rear camera looks into the shoe."""
    rear = crop(images["180"])[0]
    h, w = rear.shape[:2]
    depth = collar(rear, "180")
    target = np.mean([collar(images[k], k) for k in item_profile.SIDES])
    if .08 < depth-target < .2 and target > .06:
        # Only compress the apparent inner opening. Keep the entire heel
        # counter intact and remeasure the rim on the final straight set.
        split = round(h*depth)
        opening = max(1, round((h-split)*target/(1-target)))
        images["180"] = np.vstack([cv.resize(rear[:split], (w, opening), interpolation=cv.INTER_AREA),
                                   rear[split:]])


def check_uppers(images):
    heights = {k: 1-collar(a, k) for k, a in images.items()}
    sides = np.mean([heights[k] for k in item_profile.SIDES])
    for k, height in heights.items():
        if abs(height-sides) > .08:
            raise ValueError(f"{k} shoe upper reaches {height:.1%} of height, profiles {sides:.1%}")
    return heights


def loose_lace(a):
    """A loose tip below the eyelets is a narrow pair of parallel strokes."""
    h, w = a.shape[:2]
    gray = cv.convertScaleAbs(cv.cvtColor(a, cv.COLOR_BGRA2GRAY), alpha=4)
    lines = cv.createLineSegmentDetector().detect(gray)[0]
    if lines is None:
        return
    candidates = [(x, y, u, v) for x, y, u, v in lines.reshape(-1, 4)
                  if .05*h < abs(v-y) < .17*h and abs(u-x) < abs(v-y)*.3 and
                  .28*w < x < .72*w and min(y, v) > .4*h and max(y, v) < .75*h]
    if len(candidates) < 2:
        return
    x, y, u, v = max(candidates, key=lambda t: abs(t[3]-t[1]))
    if sum(abs(x+u-t[0]-t[2]) < .06*h and abs(y+v-t[1]-t[3]) < .1*h
           for t in candidates) < 2:
        return
    for r in range(round(min(y, v)-.01*h), round(max(y, v)+.014*h)):
        col = round(x+(u-x)*(r-y)/(v-y))
        left, right = col-round(.02*h), col+round(.024*h)
        if 0 <= left < right < w and a[r, left:right+1, 3].min() == 255:
            a[r, left:right+1] = np.linspace(a[r, left].astype(float), a[r, right].astype(float),
                                             right-left+1)


def footwear_words(row):
    parts = []
    for feature, value in row.get("_features", {}).items():
        if feature == "opening":
            parts.append(f"opening {value} the ankle bone")
        elif feature == "heel" and value == "none":
            parts.append("no heel")
        else:
            parts.append(f"{value} {feature}")
    return "Footwear as drawn" + (", " + ", ".join(parts) if parts else "") + "."


def laced_views(folder, work, row, character):
    material = row["material"]
    guide = dict(row, name=f"a single lace-up foot covering in {material}", note="")
    guide.pop("_fastener", None)
    selected, samples = {}, {}
    for k in ("000", "090", "270", "180"):
        label = item_profile.mask_at(item_profile.labels(folder, k)/f"{row['id']}.png")
        sheet = item_profile.sheet(folder, k)
        if label is None or sheet is None or not label.any():
            source = reference(folder, k, row)
        else:
            source = np.dstack([sheet, label.astype('uint8')*255])
            member(source, k)
            if k in item_profile.SIDES:
                near_shoe(source)
        samples[k] = source
        save(work/"laced"/f"source_{k}.png", source)
        words = footwear_words(row) + " Empty opening, no foot, socks or trousers. "
        if k == "180":
            words += "Direct rear view from behind. Centre the heel. Symmetrical straight rear elevation."
        else:
            words += "Visible tongue, eyelets and threaded laces crossing over the tongue as on the drawing. "
            if k == "000":
                words += "Toe straight at the viewer, sole horizontal. Show the laces from above the toe."
            else:
                words += "Strict side view with laces and eyelets visible on the near side, sole horizontal."
        options = []
        for attempt in range(2):
            result = edit(work, guide, character, k, source, attempt, words)
            try:
                options.append(orient_foot(cutout(result), k))
            except ValueError:
                continue
        if not options:
            raise ValueError(f"{k} missing shoe drawing")
        if k == "000":
            guide["_front"] = options[0]
            selected[k] = options[0]
        else:
            target = (np.mean([collar(selected[s], s) for s in item_profile.SIDES])
                      if k == "180" else collar(selected["000"], "000"))
            selected[k] = min(options, key=lambda a: abs(collar(a, k)-target))
    register_heel(selected)
    cuts = {k: crop(a)[0] for k, a in selected.items()}
    for k in item_profile.SIDES:
        loose_lace(cuts[k])
    item_tone.matte_uppers(cuts, samples)
    height = 668
    depth = round(height*np.mean([cuts[k].shape[1]/len(cuts[k]) for k in item_profile.SIDES]))
    width = round(height*cuts["000"].shape[1]/len(cuts["000"]))
    size = max(1472, 32*((max(depth, width)+95)//32))
    frames = {}
    for k, patch in cuts.items():
        span = depth if k in item_profile.SIDES else width
        resized = cv.resize(patch, (span, height), interpolation=cv.INTER_CUBIC)
        frames[k] = square(resized, max(span, height), size)
    return frames


def placed_reference(folder, k, row, refs):
    """Keep the pair in sheet pose, independent of the single upright member."""
    try:
        return reference(folder, k, dict(row, pair=False))
    except ValueError:
        other = f"{(360 - int(k)) % 360:03d}"
        if other in refs and other != k:
            return refs[other][:, ::-1]
        # A hidden view has no measured placement. Carry the opposite
        # member's box only as evidence and flag it for the fitter.
        return refs["000"][:, ::-1]


def source_recipe_of(work, character, angle):
    """(recipe, why not) of the picture that this view was cut from."""
    import own_model

    paths = [work.parents[2]/"1-sheet"/f"view_{angle}.png"] if len(work.parents) > 2 else []
    if character.get("source"):
        paths.append(Path(character["source"]))
    known = character.setdefault("_recipes", {})
    why = own_model.UNKNOWN
    for path in paths:
        if not path.is_file():
            continue
        if str(path) not in known:
            known[str(path)] = own_model._of_file(path)
        recipe, reason = known[str(path)]
        if recipe:
            return recipe, None
        why = reason if why == own_model.UNKNOWN else why
    return None, why


def drawing_step(work, row, character, angle, step):
    """The step with the source picture's own model, or Klein and a line that says why."""
    import own_model

    said = character.setdefault("_models", [])
    recipe, why = source_recipe_of(work, character, angle)
    line = None
    if recipe and recipe["engine"] == "klein":
        # Klein drew the picture: the same build, adapters and steps go on.
        step.update({key: recipe[key] for key in ("model", "variant", "checkpoint", "loras", "steps") if recipe.get(key)})
        return step
    if recipe and "mask" in step:
        words = f"{row['name']}, {row.get('material', '')}, {row.get('colour', '')}".strip(" ,")
        own, line, why = own_model.paint_hidden({**{k: v for k, v in step.items() if k not in ("width", "height", "keep_source", "crop_context", "references")},
                                                 "prompt": words}, recipe)
        if own is not None:
            line = f"View {angle}: hidden paint. {line.removesuffix(' Name an engine to use another.')}"
            step = own
    elif recipe:
        why = f"{recipe.get('model') or recipe['engine']} made it and cannot draw a whole piece from a reference picture"
    line = line or f"View {angle}: hidden parts are drawn by Klein, not by the picture's own model: {why}."
    if line not in said:
        said.append(line)
    return step


def finished_drawing(result, name="draw"):
    """The picture that a recorded run delivered, or None."""
    try:
        receipt = json.loads(result.read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(receipt, dict) or not receipt.get("ok"):
        return None
    files = receipt.get("results")
    path = files.get(name) if isinstance(files, dict) else None
    if not isinstance(path, str):
        return None
    path = resolve_runtime_home(ROOT) / path
    return cv.imread(str(path), cv.IMREAD_COLOR) if path.is_file() else None


def run_drawing(job, stage, log, name="draw"):
    """Run one drawing job through the queue, or take the picture it made before."""
    result = log / "result.json"
    if (image := finished_drawing(result, name)) is not None:
        return image
    write(log / "job.json", job)
    write(stage / "job.json", job)
    cmd = shlex.split(os.getenv("PEEL_THROUGH", "")) + cli_command(
        "run", "--priority", os.getenv("PEEL_PRIORITY", "2"), stage / "job.json", root=ROOT)
    with (log / "run.log").open("a") as err:
        call = lambda: subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=err, encoding="utf-8")
        run = call()
        # A full memory says nothing about the drawing: finished steps are kept, so the same command goes on.
        if run.returncode and "ended from outside" in run.stdout:
            run = call()
    if not run.returncode:
        result.write_text(run.stdout)
        if (image := finished_drawing(result, name)) is not None:
            return image
        result.unlink()
    (log / "failure.txt").write_text(run.stdout)
    return None


def edit(work, row, character, angle, source, attempt, instruction):
    seed = (int(character["seed"]) + int(angle) + 4001 * attempt +
            (28496 if row.get("form") == "limb" else 32500)) % 2147483647
    prompt = (f"Redraw just {row['name']} as a sharp detailed {character.get('style','illustration')}. "
              f"{row.get('material','')}, {row.get('colour','')}. {row.get('note','')} "
              f"Exact orthographic {SIDE[angle]} view. {instruction} "
              "Complete single item centered on pure white with clear white margins. "
              "No person, text, supports or cast shadow.")
    span = 1008 if row.get("_missing") is not None else 842
    rgba = square(source, span)
    alpha = rgba[:, :, 3:] / 255.
    white = (rgba[:, :, :3]*alpha + (1-alpha)*255).astype('uint8')
    mask = None
    hole = row.get("_missing")
    if hole is not None:
        prompt = f"Fill only the masked gap in this {SIDE[angle]} view. {instruction} Preserve exact colour, texture scale and outlines."
    guide = row.get("_front")
    front = None
    extra = b""
    if hole is not None:
        mask = square(np.dstack([hole.astype("uint8")*255]*3+[source[:, :, 3]]), span)[:, :, 0]
        extra = mask.tobytes()
    if guide is not None:
        ref = square(guide, 842)
        alpha = ref[:, :, 3:]/255.
        front = (ref[:, :, :3]*alpha + (1-alpha)*255).astype('uint8')
        extra += front.tobytes()
        if hole is None and "_unseen_from" not in row:
            prompt += (" Image one determines the exact view, silhouette and visible features. "
                       "Image two is the finished front, only for matching materials and ink width. "
                       "Never copy front details to the back. No added seams, tabs, laces or ornaments.")
    style = row.get("_style")
    if style is not None:
        ref = square(style,842)
        alpha = ref[...,3:]/255.
        style = (ref[...,:3]*alpha+255*(1-alpha)).astype("uint8")
        extra += style.tobytes()
        prompt += (" The last reference is the actual sheet artwork for this piece. Match its "
                   "colour, rendering, shading and width and density of lines. Use it for style only.")
    if footwear(row) and row.get("_fastener") != "laces" and "Footwear as drawn" not in instruction:
        prompt += " " + footwear_words(row)
    if row.get("_fastener") and row["_fastener"] != "none":
        prompt += f" Fastening as on the front view: {row['_fastener']}."
    plan = drawing_step(work,row,character,angle,dict(id="draw",kind="edit",engine="klein",seed=seed,prompt=prompt,
                                                      width=1024,height=1024,steps=4,keep_source=False,
                                                      **({"mask":None} if hole is not None else {})))
    # The stock job keeps its old name, so that finished drawings are found again.
    stock = plan["kind"]=="edit" and plan["steps"]==4 and not plan.keys()&{"model","variant","checkpoint","loras"}
    key = hashlib.sha256(extra + white.tobytes() + (prompt + str(seed)).encode() +
                         (b"" if stock else json.dumps(plan,sort_keys=True).encode())).hexdigest()[:20]
    stage = stage_folder(key)
    log = work / f"{attempt}-{angle}-{key}"
    result = log / "result.json"
    if (image := finished_drawing(result)) is not None:
        return image
    save(stage / "input.png", white)
    job = dict(name=f"draw-{key}", steps=[dict(plan, input=str(stage / "input.png"))])
    if hole is not None:
        save(stage / "mask.png", mask)
        job["steps"][0].update(mask=str(stage / "mask.png"), **({"crop_context":None} if plan["kind"]=="edit" else {}))
    references = []
    for name,ref in (("front",front),("sheet-style",style)):
        if ref is not None and plan["kind"]=="edit":
            save(stage/f"{name}.png",ref)
            references.append(str(stage/f"{name}.png"))
    if references:
        job["steps"][0].update(references=references,crop_context=None)
    image = run_drawing(job, stage, log)
    if image is None:
        raise ValueError(f"{angle} drawing failed or is missing, see {log}")
    return image


def instruction(row):
    if row.get("form") == "limb":
        return ("Only one piece from the pair, shaft vertical and cuff open. "
                "Sole level, toe straight at viewer in front and invisible from behind. "
                "Show only the near piece in profile." if footwear(row)
                else "One upright piece only. Forearm axis vertical, open at both ends.")
    return ("Finish missing cloth and seams within this exact silhouette. Preserve width, length, "
            "pose and all exposed details. Empty cuffs and neck, remove hands and other layers.")


def cutout(bgr):
    # Remove only the white field connected to the border. Keep ivory cloth.
    free = (bgr.min(2) >= 242).astype('uint8')
    padded = np.pad(free, 1, constant_values=1)
    cv.floodFill(padded, None, (0, 0), 2)
    mask = (padded[1:-1, 1:-1] != 2).astype('uint8')
    count, labels, stats, _ = cv.connectedComponentsWithStats(mask)
    if count < 2:
        raise ValueError("No item on the white field")
    area = stats[1:, cv.CC_STAT_AREA]
    keep = np.r_[False, area >= max(50, .015 * area.max())]
    image = np.dstack([bgr, 255 * keep[labels].astype('uint8')])
    return crop(image)[0]


def edge_error(image, target):
    """90th percentile of row edge drift, in fractions of the sheet item's height."""
    a, b = crop(image)[0], crop(target)[0]
    h, w = b.shape[:2]
    width = max(1, round(a.shape[1] * h / a.shape[0]))
    mask = cv.resize(a[:, :, 3], (width, h)) >= 128
    ref = b[:, :, 3] >= 128
    both = mask.any(1) & ref.any(1)
    if not both.any():
        return 1.
    errors = []
    for step in (1, -1):
        dist = mask[both, ::step].argmax(1) - ref[both, ::step].argmax(1)
        errors.extend(abs(dist - (width - w)/2))
    return round(float(np.percentile(errors, 90)/h), 4)


def fit_rows(image, target):
    """Keep the painted interior, register uninterrupted rows to a known outline."""
    target = crop(target)[0]
    h, w = target.shape[:2]
    image = cv.resize(crop(image)[0], (w, h), interpolation=cv.INTER_CUBIC)
    # A cuff ends abruptly, often on different rows in the edit and the
    # sheet. Interpolate the *displacements* across such jumps instead of
    # stretching the hem out to meet the last few pixels of the cuff.
    def edges(frame):
        mask = frame[:, :, 3] >= 128
        return mask.argmax(1), w - 1 - mask[:, ::-1].argmax(1)

    lo, hi = edges(image)
    left, right = edges(target)
    y, x = np.indices((h, w), dtype=np.float32)
    shifts = []
    for src, dest in ((lo, left), (hi, right)):
        shift = dest - src
        valid = (abs(shift) <= .08*h) & (hi-lo > .25*w) & (right-left > .25*w)
        if not valid.any():
            return image
        offset = np.interp(np.arange(h), np.flatnonzero(valid), shift[valid])
        shifts.append(cv.GaussianBlur(offset[:, None], (1, 0), max(1., .018*h))[:, 0])
    t = np.clip((x - left[:, None]) / np.maximum(1, right-left)[:, None], 0, 1)
    u = x - (1-t) * shifts[0][:, None] - t * shifts[1][:, None]
    return cv.remap(image, u.astype(np.float32), y, cv.INTER_LINEAR)


def place(image, source):
    """Return sheet coordinates. The straight member stays in its own frame."""
    out = np.zeros_like(source)
    _, (x, y, w, h) = crop(source)
    patch = cv.resize(crop(image)[0], (w, h), interpolation=cv.INTER_AREA)
    out[y:y+h, x:x+w] = patch
    return out


def keep_visible(folder, angle, reference_image, frame, placed):
    """Keep real sheet pixels. Only a peeling gap needs the generated material."""
    path = folder / f"seen_{angle}.png"
    if not path.exists():
        return
    seen = cv.imread(str(path), -1)
    if seen.dtype == np.uint16:
        seen = (seen//257).astype("uint8")
    # Also excludes filtered hand and forearm labels and attached items.
    visible = (seen[:, :, 3] >= 230) & (reference_image[:, :, 3] >= 230)
    covered = folder / f"covered_{angle}.png"
    if covered.exists():
        visible &= cv.imread(str(covered), 0) < 128
    visible &= placed[:, :, 3] >= 230
    if not visible.any():
        return
    placed[visible, :3] = seen[visible, :3]
    _, (x, y, w, h) = crop(reference_image)
    region = np.s_[y:y+h, x:x+w]
    large, (_, _, width, height) = crop(frame)
    weight = cv.resize(visible[region].astype("float32"), (width, height))
    source = cv.resize(placed[region][:, :, :3], (width, height), interpolation=cv.INTER_CUBIC)
    alpha = weight[:, :, None]
    large[:, :, :3] = np.rint(alpha*source + (1-alpha)*large[:, :, :3])


def cuff_starts(images):
    """Detect one anomalous narrow projection above an otherwise level cuff."""
    starts = {}
    for k, image in images.items():
        coverage = (image[:, :, 3] >= 128).sum(1)
        wide = np.flatnonzero(coverage > .55*np.median(coverage[:len(coverage)//3]))
        if len(wide):
            starts[k] = int(wide[0])
    if len(starts) != 4:
        return {}
    odd = [k for k in starts if starts[k] > .065*len(images[k])]
    if len(odd) != 1:
        return {}
    k = odd[0]
    height = starts[k]
    mask = images[k][:, :, 3] >= 128
    # Do not clip a strap, an oblique opening or a continuous slanted rim.
    if height > .15*len(mask) or mask[:height].mean() > .35*mask[height:height+12].mean():
        return {}
    return {k: height}


def evaluate(work, raw, refs, row, angles):
    from capabilities.objectviews.run import mirrored, MIRROR
    limb = row.get("form") == "limb"
    images = {k: crop(raw[k])[0] for k in angles}
    trimmed = cuff_starts(images) if limb else {}
    for k, start in trimmed.items():
        images[k] = crop(images[k][start:])[0]
    # Orthographic views share one physical height. Use the widest span to
    # choose the common pixels per unit after height registration.
    height = 880 / max(1, *(v.shape[1]/v.shape[0] for v in images.values()))
    paths, originals, faults, errors, before = {}, {}, [], {}, {}
    for angle, image in images.items():
        span = round(height * max(image.shape[:2]) / image.shape[0])
        target = refs[angle]
        ref = crop(target)[0]
        if not limb:
            ref = fit_rows(ref, image)
        image = item_tone.anchor(image, ref, limb)
        frame = square(image, span)
        if limb and angle in ("180", "270"):
            other = "000" if angle == "180" else "090"
            mirror = crop(images[other])[0][:, ::-1]
            if edge_error(image, mirror) < .12:
                frame = square(fit_rows(image, mirror), round(height * max(mirror.shape[:2])/mirror.shape[0]))
        elif not limb:
            before[angle] = errors[angle] = edge_error(frame, target)
            if .03 < errors[angle] <= .08 and row.get("views", "four") == "four":
                # Small edits often flare a hem. Register only small changes
                # to a known silhouette, without forcing a bad take to fit.
                ref = crop(target)[0]
                shape = (max(1, round(height*ref.shape[1]/ref.shape[0])), round(height))
                if max(shape) <= 960:
                    guide = cv.resize(ref, shape, interpolation=cv.INTER_NEAREST)
                    frame = square(fit_rows(image, guide), max(shape))
                    errors[angle] = edge_error(frame, target)
            if errors[angle] > .03:
                faults.append(f"View {angle} misses the sheet outline by {errors[angle]:.1%} of height.")
        images[angle] = frame
        paths[angle] = work / f"{angle}.png"
        originals[angle] = work / f"source_{angle}.png"
        save(paths[angle], frame)
        save(originals[angle], target)
    if limb:
        for a, b in (("000", "180"), ("090", "270")):
            fit = mirrored(*(crop(images[k])[0][:, :, 3] >= 128 for k in (a, b)))
            if fit < MIRROR:
                faults.append(f"View {b} mirrors only {fit:.1%} of {a}.")
    if len(angles) == 4:
        report = item_review.review([paths[k] for k in ANGLES], [originals[k] for k in ANGLES],
                                    symmetric=row.get("symmetric", False))
        faults.extend(report["faults"])
        report["shared_edges"], unmatched = item_tone.compare(
            {k: crop(v)[0] for k, v in images.items()}, {k: crop(v)[0] for k, v in refs.items()})
        faults.extend(unmatched)
    else:
        report = {}
        for k in angles:
            v = item_review.measure(paths[k])
            if max(v['width'], v['height']) < 640 or v['detail'] < .24 or v['flat'] > .75:
                faults.append(f"View {k} has insufficient native detail.")
    report.update(ok=not faults, faults=faults, outline=errors, before_fit=before, cuff_trim_px=trimmed)
    write(work / "review.json", report)
    return report, images


def retry_views(faults, angles):
    bad = set()
    for text in faults:
        if "rear" in text:
            bad.add("180")
        else:
            bad.update([next((k for k in angles if k in text), "000")])
    return bad


def bib_edge(front):
    """Continue the top seam of a bib between two narrow raised straps."""
    region, (_, _, w, h) = crop(front)
    mask = region[:, :, 3] > 127
    broad = np.flatnonzero(mask.sum(1) >= .38*w)
    if not len(broad) or not .025*h < broad[0] < .4*h:
        return
    band = max(2, round(h*.015))
    y = broad[0]
    raised = np.flatnonzero(mask[y-band])
    if len(raised) < 2 or np.ptp(raised) < .25*w:
        return
    cols = np.flatnonzero(mask[y+band] & ~mask[y-band])
    cols = cols[(cols > raised[0]) & (cols < raised[-1])]
    if len(cols) < 2:
        return
    edge = mask[:, cols].argmax(0)
    line = np.rint(np.polyval(np.polyfit(cols, np.clip(edge, y-band/2, y+band/2), 1), cols)).astype(int)
    for x, top, target in zip(cols, edge, line):
        if abs(top-target) <= band:
            first = region[top, x].copy()
            region[y-band:target, x] = 0
            region[target:max(target+1, top), x] = first


def lining_grain(facing, mask):
    """Retain fine fabric or hide grain but discard highlights and raised pocket seams."""
    v = facing[:, :, :3].astype("float32")
    level = np.median(v[mask], axis=0)
    light = v.mean(2)
    grain = light-cv.GaussianBlur(light, (0, 0), 1.4)
    # Draw on a clean patch selected by distance from large gradients.
    clean = mask & (np.abs(grain) < max(3., np.std(grain[mask])))
    dist = cv.distanceTransform(np.pad(clean.astype("uint8"), 1), cv.DIST_L2, 5)[1:-1, 1:-1]
    radius = int(dist.max()*.65)
    y, x = np.unravel_index(dist.argmax(), dist.shape)
    donor = grain[y-radius:y+radius, x-radius:x+radius] if radius >= 3 else grain[clean]
    if not donor.size:
        donor = grain[mask]
    scale = max(.5, np.std(donor))
    seam = cv.dilate((~clean).astype("uint8"), np.ones((3, 3), np.uint8)) > 0
    # Retain actual fibres where seen. Elsewhere borrow samples from the
    # clean patch, with no repetition of a whole rectangle of grain.
    grain[seam] = np.random.default_rng(0).choice(donor.ravel(), int(seam.sum()))
    grain = np.clip(grain, -3*scale, 3*scale)*min(2, 2/scale)
    return np.clip(level*.77+grain[:, :, None], 0, 255).astype("uint8")


def inside_front(front, rear, straps=None):
    """Finish the front panel's lining behind the ties of an open back."""
    shape = crop(front)[0][:, ::-1]
    out = rear.copy()
    patch, (x, y, w, h) = crop(out)
    facing = cv.resize(shape, (w, h), interpolation=cv.INTER_NEAREST)
    # Hide pockets, patterns and hardware on the lining. Keep only the
    # broadest continuous panel, so shoulder straps do not get duplicated.
    mask = facing[:, :, 3] >= 128
    rows = np.flatnonzero(mask.sum(1) > w*.38)
    if not len(rows):
        return out
    mask[:rows[0]] = False
    # A front gap between the legs is not a slit in the inner lining.
    lower = mask[len(mask)//2:]
    lower |= np.maximum.accumulate(lower, 1) & np.maximum.accumulate(lower[:, ::-1], 1)[:, ::-1]
    fill = mask & (patch[:, :, 3] < 128)
    # The back label sometimes includes the trousers between the two
    # edges of the bib. Keep only its straps and outer ties in the lining.
    lower_inner = cv.erode(lower.astype("uint8"), np.ones((1, max(3, w//8)), np.uint8))
    fill[-len(lower):] |= lower_inner > 0
    # Grey cloth seen between the crossed straps is outside a warmer front panel.
    warm = np.median(facing[mask, 2].astype(float)-facing[mask, 1])
    if straps is not None and straps.any():
        keep = straps[y:y+h, x:x+w]
        fill |= mask & ~keep & (np.arange(h)[:, None] <= np.where(keep)[0].max())
    elif warm > 8:
        cloth = patch[:, :, 2].astype(float)-patch[:, :, 1] < .35*warm
        fill |= mask & cloth & (np.arange(h)[:, None] < h//2)
    # Below the ties the outermost slivers belong to the background.
    # Follow the mirrored front right to the edge of the plain skirt.
    skirt = np.arange(h)[:, None] > h*.56
    fill |= skirt & mask
    patch[skirt & ~mask] = 0
    patch[fill, :3] = lining_grain(facing, mask)[fill]
    patch[fill, 3] = 255
    return out


def check_completion(frames, row, sources=None):
    """Reject holes in individual pieces, not spaces between paired members."""
    front = []
    for k in sorted(frames):
        mask = frames[k][..., 3] >= 128
        area_painted = mask.sum()
        if not area_painted:
            raise ValueError(f"{k} has no complete outline")
        _, _, stats, _ = cv.connectedComponentsWithStats((~mask).astype("uint8"))
        x, y, w, h = cv.boundingRect(mask.astype("uint8"))
        openings = []
        for left, top, width, height, area in stats[1:]:
            if (not left or not top or left+width == mask.shape[1] or
                    top+height == mask.shape[0] or area <= .01*area_painted):
                continue
            lo, hi = (top-y)/h, (top+height-y)/h
            if row.get("_rear_lining") and hi < .55:
                continue  # ties cross above the back of the bib
            openings.append((lo, hi))
        if k == "000":
            front = openings
        elif "000" in frames and any(not any(b >= lo and a <= hi for a, b in front) for lo, hi in openings):
            raise ValueError(f"{k} has a hole larger than 1% without a front opening")
        if k == "180" and row.get("pair") and row.get("_low_foot_opening"):
            # The back needs an upper, rather than two isolated heel cups.
            _, _, pieces, _ = cv.connectedComponentsWithStats(mask.astype("uint8"))
            for px, py, pw, ph, area in pieces[1:]:
                if area < .1*area_painted or min(ph, pw) < 4:
                    continue
                upper = mask[py:py+ph//2, px+pw//3:px+2*pw//3]
                if upper.mean() < .2:
                    raise ValueError(f"{k} shoe upper missing above the heel")
        if sources is not None and k in sources and sources[k][2] is not None:
            _, seen, cover = sources[k]
            lost = item_restore.gaps(seen, cover) & ~mask
            if lost.sum() > .01*area_painted:
                raise ValueError(f"{k} leaves {lost.sum()} covered pixels empty")
        if item_profile.legs(row) and item_restore.waistband_gaps(frames[k]).any():
            raise ValueError(f"{k} waistband contains a gap or a white backdrop block")
        if item_profile.legs(row) and k in item_profile.SIDES:
            strip = mask[y:y+h, x:x+w]
            spans = strip.sum(1)
            reference = np.median(spans)
            if np.count_nonzero(spans[h//6:3*h//4] < .45*reference) > .08*h:
                raise ValueError(f"{k} leg is interrupted under the covering garment")
        if k == "180" and row.get("_rear_lining"):
            if mask[y+h//2:y+h, x:x+w].mean() < .45:
                raise ValueError(f"{k} is missing the inside of the front panel")


def validate_candidate(out, frames, row, sources=None):
    """Say in plain words what is wrong with a drawing. It is delivered with these words."""
    issues = []
    try:
        check_completion(frames, row, sources)
    except ValueError as exc:
        issues.append(str(exc))
    profile = item_profile.widths(out, row, frames)
    for angle, check in profile["views"].items():
        if check["status"] == "fault":
            issues.append(f"{angle} {check['reason']}")
    if issues:
        write(out/"_work"/"candidate-review.json", dict(ok=False, open=issues, profile=profile))
        row["_faults"] = issues
    return [f"Delivered with a fault. {issue.rstrip('.')}." for issue in issues]


def restore_views(folder, out, row, character):
    collar = item_restore.neckband(folder, row)
    sources = None if collar else item_restore.inputs(folder, row)
    attached = row.get("kind") == "hard" and row.get("with")
    if sources is None and not attached and collar is None:
        return None

    attempts = {}

    def paint(angle, local, missing, instruction, attempt=0):
        attempts[angle] = attempt + 1
        h, w = missing.shape
        image = np.dstack([local, np.full((h, w), 255, np.uint8)])
        guide = dict(row, _missing=missing)
        if "_guide" in row:
            guide["_front"] = row["_guide"]
        elif angle != "000" and angle in row.get("_crossings", {}):
            rgb, visible, _ = sources["000"]
            guide["_front"] = np.dstack([rgb, visible.astype("uint8")*255])
        result = edit(out/"_work", guide, character, angle, image, attempt, instruction)
        _, (x, y, width, height) = crop(square(image, 1008))
        return cv.resize(result[y:y+height, x:x+width], (w, h), interpolation=cv.INTER_AREA)

    if collar is not None:
        frames, notes = collar, []
        sources = {k: (v[:, :, :3], v[:, :, 3] > 127, None) for k, v in frames.items()}
        nape = item_profile.mask_at(item_profile.labels(folder, "180")/f"{row['id']}.png")
        if nape is None or not nape.any():
            notes.append("The hidden nape continues the measured rear ends of the side rims.")
    elif attached:
        result = item_profile.attachment(folder, row, paint)
        if result is None:
            return None
        frames, notes = result
        sources = {k: (v[:, :, :3], v[:, :, 3] > 127, None) for k, v in frames.items()}
    else:
        frames, notes = item_restore.restore(sources, row, paint)
    if row.get("_rear_lining"):
        bib_edge(frames["000"])
        directory = item_profile.labels(folder,"180")
        restraints = [mark for part in row.get("take_off",{}).get("parts",()) if part!=row["id"]
                      and (mark:=item_profile.mask_at(directory/f"{part}.png")) is not None]
        straps = np.logical_or.reduce(restraints) if restraints else None
        frames["180"] = inside_front(frames["000"], frames["180"], straps)
        notes.append("Reverse lining belongs to the front. Fit only ties on the back.")
    notes += validate_candidate(out, frames, row, sources)
    spans = [max(crop(v)[0].shape[:2]) for v in frames.values()]
    scale = min(1800/max(spans), max(900/max(spans), 652/min(spans)))
    size = max(1024, 32*int(np.ceil((max(spans)*scale+96)/32)))
    for k, image in frames.items():
        save(out/f"object_{k}.png", image)
        save(out/"_large"/f"{k}.png", item_restore.enlarge(image, scale, size, k in row.get("_generated", [])))
    reference_files = []
    for k in ANGLES:
        path = out/"_work"/f"source_{k}.png"
        save(path, np.dstack([sources[k][0], sources[k][1].astype("uint8")*255]))
        reference_files.append(path)
    report = item_review.review([out/"_large"/f"{k}.png" for k in ANGLES], reference_files,
                                symmetric=row.get("symmetric", False), sheet_scale=scale)
    write(out/"_work"/"restoration.json", dict(source="seen", changes=notes, review=report,
          scale=scale, inside_xywh=row.get("_inside", {}), attempts=attempts, scores=row.get("_scores", {})))
    return notes + report["faults"], max(attempts.values(), default=1)


def finish_footwear(folder, out, row, images, originals, notes, chosen):
    from capabilities.objectviews.run import mirrored, MIRROR
    work = out/"_work"
    if row.get("_low_foot_opening") or row.get("_fastener") == "laces":
        write(work/"uppers.json", check_uppers(images))
    paths = [work/"footwear"/f"{k}.png" for k in ANGLES]
    for path, angle in zip(paths, ANGLES):
        save(path, images[angle])
    report = item_review.review(paths, originals)
    for a, b in (("000", "180"), ("090", "270")):
        fit = mirrored(*(crop(images[k])[0][:, :, 3] >= 128 for k in (a, b)))
        if fit < MIRROR:
            report["faults"].append(f"View {b} mirrors only {fit:.1%} of {a}.")
    report["ok"] = not report["faults"]
    write(work/"footwear/review.json", report)
    row["placed"] = "outline only"
    for k in ANGLES:
        placed = cv.imread(str(folder / f"seen_{k}.png"), -1)
        if placed is None or placed.ndim != 3 or placed.shape[2] != 4:
            raise ValueError(f"{k} missing exposed footwear placement")
        save(out/f"object_{k}.png", placed)
        save(out/f"_straight/{k}.png", images[k])
    return notes + report["faults"], chosen


def settle_orders(folder, row, frames, report, measured):
    """Find who is in front at every crossing, then read what is seen from that."""
    sheets = {a:path for a in ANGLES if (path:=item_profile.sheet_path(folder,a)).is_file()}
    depth = item_crossings.Depth(folder,sheets)
    rows,splits = {},{}
    for angle,item in measured.items():
        rows[angle],splits[angle] = item_occlusion.crossings(folder,row,angle,item["sheet_state"],lambda a=angle: depth.view(a))
        if item["sheet_state"].get("shared"):
            report[angle]["shared_pieces"] = item["sheet_state"]["shared"]
    item_crossings.join_views(rows)
    for angle,item in measured.items():
        chart = depth.view(angle) if row.get("_near") else None
        if chart is not None:
            item["sheet_state"]["depth"] = chart
            sheet,labels = item["sheet_state"],item_profile.labels(folder,angle)
            covers = (item_isolate.mask(labels,name,sheet["visible"].shape) for name in row["_near"])
            sheet["behind"] = item_isolate.far_side(chart,sheet["visible"],[m for m in covers if m is not None])
        if not rows[angle]:
            continue
        sheet = item["sheet_state"]
        counts = item_crossings.apply(sheet,rows[angle])
        report[angle]["orders"] = item_crossings.public(rows[angle])
        report[angle].update({k:v for k,v in counts.items() if v})
        if depth.fault:
            report[angle]["depth_unavailable"] = depth.fault
        if item["source_state"]=="dressed sheet" and angle in frames:
            item["visible"] = sheet["visible"].copy()
            frames[angle] = item_detail.layer_image(item["rgb"],item["visible"])
        item["sheet_visible"] = (item["sheet_visible"]&sheet["visible"])|(sheet["visible"]&sheet["labelled"]&~item["sheet_visible"]
                                                                       if counts["returned_pixels"] else False)
    return splits


def observed_cut(rgb, visible, source):
    """Registered observed pixels with the source's own straight alpha."""
    cut = item_detail.layer_image(rgb, visible)
    plate = cv.imread(str(source), cv.IMREAD_UNCHANGED) if source.is_file() else None
    if plate is not None and plate.shape == cut.shape:
        alpha = plate[...,3]
        if alpha.dtype == np.uint16:
            alpha = (alpha.astype(np.uint32)+128)//257
        cut[...,3] = np.where(visible, alpha, 0)
        cut[cut[...,3] == 0] = 0
    return cut


def isolated_frames(folder, out, row):
    """Stage registered evidence without promoting donor pictures to drawings."""
    angles = ("000",) if item_profile.front_fitting(row) else {"two":("000","180")}.get(row.get("views"),ANGLES)
    frames,report,measured = item_isolate.analyse(folder,row,angles)
    if not report:
        return None
    evidence = out/"_work"/"isolation.json"
    previous = json.loads(evidence.read_text()) if evidence.is_file() else {}
    if not frames:
        write(evidence,report)
        why = ". ".join(f"{k} {r['reason']}" for k,r in report.items())
        raise ValueError(f"No usable labelled view. {why}")
    donors = {}
    usable = [k for k in frames if not report[k].get("evidence_only")]
    splits = settle_orders(folder,row,frames,report,measured)
    places = item_isolate.whole_places(row,measured)
    for angle in angles:
        item = measured.get(angle)
        if item is not None:
            work = out/"_work"
            sheet_path = item_profile.sheet_path(folder, angle)
            observed_path = (sheet_path if item["source_state"] == "dressed sheet" else
                             folder.parent/item["source_state"]/f"without_{angle}.png")
            observed = observed_cut(item["rgb"], item["visible"], observed_path)
            if angle in frames:
                frames[angle] = observed
            save(work/f"observed_{angle}.png", observed)
            save(work/f"style_{angle}.png", observed_cut(item["sheet_rgb"], item["sheet_visible"], sheet_path))
            if item["figure"] is not None:
                save(work/f"figure_{angle}.png",item["figure"].astype("uint8")*255)
            sheet = item["sheet_state"]
            save(work/f"hidden_{angle}.png",item_isolate.drawing_gap(sheet,row).astype("uint8")*255
                 if sheet["visible"].any() else np.zeros(sheet["visible"].shape,np.uint8))
            spans = sheet.get("spans",np.zeros_like(sheet["visible"]))
            save(work/f"spans_{angle}.png",(spans&item_isolate.drawing_gap(sheet,row)).astype("uint8")*255 if spans.any() else spans.astype("uint8"))
            place,sources,sure = places[angle]
            save(work/f"place_{angle}.png",place.astype("uint8")*255)
            if place.any():
                report[angle]["covered"] = dict(pixels=int(place.sum()),outline_from=sources,sure=sure)
            covered = sheet["covered"] & ~sheet["opening"]
            save(work/f"occluders_{angle}.png",covered.astype("uint8")*255)
            data = report[angle]
            crossing = item_occlusion.stack(folder, row, angle, sheet, splits.get(angle))
            if crossing is not None:
                record, images, drawing = crossing
                path = Path("occlusion") / angle / "stack.json"
                for name, image in images.items():
                    save(out / path.with_name(name), image)
                if drawing:
                    assets = Path("_work/ordinary") / angle
                    data["ordinary_completion"] = str(assets)
                    for name, image in drawing.items():
                        save(out / assets / name, image)
                write(out / path, record)
                data["occlusion"] = dict(status=record["status"], record=str(path),
                                         generated_pixels=record.get("generated_pixels", 0))
                if "backing" in record:
                    data["occlusion"]["backing"] = record["backing"]["status"]
            if previous.get(angle,{}).get("drawing") in {"evidence only","absent","unchecked","placement refused"}:
                data["prior_crop_only"] = True
            data["compact_marks"] = sorted(item["compact"])
            for name,mark in item["compact"].items():
                save(work/f"compact_{angle}_{name}.png",mark.astype("uint8")*255)
            if item["compact"]:
                save(work/f"rim_rivals_{angle}.png",item["rim_rivals"].astype("uint8")*255)
                save(work/f"rim_protected_{angle}.png",sheet["explicit"].astype("uint8")*255)
            save(work/f"upper_edge_{angle}.png",item_detail.edge(item["upper"]).astype("uint8")*255)
            save(work/f"foreign_{angle}.png",
                 (item["foreign"]&item["own"]&~item["visible"]).astype("uint8")*255)
        if angle in frames or not usable:
            continue
        peel = row.get("take_off",{})
        if peel.get("only_area") and angle not in peel.get("area",{}):
            report[angle]["reason"] = "The released peel supplies no ownership area for this view"
            continue
        ordered = sorted(usable,key=lambda k:(min((int(k)-int(angle))%360,(int(angle)-int(k))%360),
                                               -report[k]["visible_fraction"]))
        donors[angle] = ordered[:2]
        report[angle]["donors"] = donors[angle]
        report[angle]["placement"] = "unmeasured"
    write(evidence.with_name("isolation-evidence.json"),report)
    return frames,donors,report


def upright(frame, angle, row):
    """Select the paired member and align its centreline without repainting."""
    selected = frame.copy()
    if row.get("pair"):
        member(selected,angle)
        if not np.any(selected[:,:,3]):
            selected = frame.copy()
    if row.get("form") != "limb":
        return selected
    cut,_ = crop(selected)
    y,x = np.where(cut[:,:,3]>=128)
    if len(y)<12 or np.ptp(y)<.65*np.ptp(x):
        return cut
    center = np.array([x.mean(),y.mean()])
    core = (y>=np.quantile(y,.15))&(y<=np.quantile(y,.85))
    slope = np.sum((x[core]-x[core].mean())*(y[core]-y[core].mean()))
    slope /= max(1.,float(np.sum((y[core]-y[core].mean())**2)))
    degrees = -np.degrees(np.arctan(np.clip(slope,-1.1,1.1)))
    diagonal = int(np.ceil(np.linalg.norm(cut.shape[:2])))+4
    transform = cv.getRotationMatrix2D(tuple(center),degrees,1.)
    transform[:,2] += diagonal/2.-center
    return cv.warpAffine(cut,transform,(diagonal,diagonal),flags=cv.INTER_LINEAR)


def fill_runner(work, row, character, angle):
    """Runs the drawings of the shared fill as the jobs of this view: a whole picture and a close one, no second seed."""
    def run(steps, seed):
        steps = [drawing_step(work,row,character,angle,dict(step)) for step in steps if not step["id"].endswith("_2")]
        key = hashlib.sha256(b"".join(Path(step["input"]).read_bytes() for step in steps)
                             +json.dumps([{k:v for k,v in step.items() if k!="input"} for step in steps],sort_keys=True).encode()).hexdigest()[:20]
        stage,log = stage_folder(key),work/f"behind-{angle}-{key}"
        for step in steps:
            kept = stage/Path(step["input"]).name
            kept.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy(step["input"],kept)
            step["input"] = str(kept)
        run_drawing(dict(name=f"draw-{key}",steps=steps),stage,log,name=steps[-1]["id"])
        reports,folders = {},{}
        for step in steps:
            if (image := finished_drawing(log/"result.json",step["id"])) is not None:
                reports[step["id"]],folders[step["id"]] = {"state":"ok"},log/step["id"]
                save(log/step["id"]/"pass-01.png",image)
        return reports,folders
    return run


def complete_gap(work, row, character, angle, observed, hidden, *, state=None, attempt=0):
    """The hidden cloth from the shared fill: every whole thing that covers it leaves the view's own picture, with its measured shadow.

    Of what is seen only the shade of those things changes."""
    seen = observed[...,3]>0
    hidden = hidden&~seen
    if not hidden.any():
        return observed.copy(),{}
    if not seen.any():
        raise ValueError("No observed pixels border the masked drawing")
    out,over,picture = Path(work).parent,[],None
    if state in (None,"dressed sheet"):
        picture,marks = item_profile.sheet(out,angle),item_profile.labels(out,angle)
    else:
        picture,marks = cv.imread(str(out.parent/state/f"without_{angle}.png"),cv.IMREAD_COLOR),out.parent/state/"labels"/angle
    if picture is None or picture.shape[:2]!=seen.shape:
        picture = np.full((*seen.shape,3),200,np.uint8)     # the piece alone on even ground
    else:
        over = item_opened.covers(character.get("layers",[]),row["id"],marks,hidden)
    solid = observed[...,3]>=128
    picture = np.where(solid[...,None],observed[...,:3],picture)[...,::-1].copy()
    things = []
    for r in over:
        mask = (item_opened.limb_mark(marks,seen.shape) if r.get("limb") else item_opened.marked(r,marks,seen.shape))&~solid
        name = (r["name"] if r.get("limb") else item_opened.word(r)).removeprefix("the ")
        things.append(dict(id=r["id"],name=name,mask=mask,behind=row["name"]))
    left = hidden&~np.any([t["mask"] for t in things] or [np.zeros_like(seen)],axis=0)
    if things:
        things[0]["mask"] |= left       # a rim that no mark names goes with the largest
    else:
        things = [dict(id="cover",name=f"thing that covers {row['name']}",mask=left,behind=row["name"])]
    log = Path(work)/f"behind-{angle}"
    def kept(thing,drawing,image):
        path = log/f"{thing}-{drawing}.png"
        save(path,np.asarray(image)[...,2::-1])
        return str(path.relative_to(out))
    seed = (int(character["seed"])+int(angle)+4001*attempt+32500)%2147483647
    image,found = layer_paint.hidden(picture,things,runner=fill_runner(work,row,character,angle),seed=seed,kept=kept)
    drawn = [t for t in found["tries"] if t.get("taken")]
    if not drawn:
        raise ValueError(f"{angle} drawing failed or is missing: {'; '.join(str(t.get('error')) for t in found['tries'])}")
    result = observed.copy()
    shade = found["went"]&solid
    result[hidden|shade,:3] = image[hidden|shade][:,::-1]
    result[hidden,3] = 255
    return result,dict(taken={t["thing"]:t["drawing"] for t in drawn},offered=[t["file"] for t in found["tries"] if t.get("file")],
                       goes_too="its shadow",shade_pixels=int(shade.sum()),notes=[n for t in drawn for n in t["notes"]]+[o["say"] for o in found["open"]])


def complete_masked_view(work, row, character, angle, observed, hidden, skin=(), *, state=None):
    """The hidden place drawn, and what was measured on it. Only skin where cloth goes on, or no drawing at all, asks for a second one."""
    hidden = item_mend.attached(hidden,observed[...,3]>0)
    fault = None
    for attempt in range(2):
        try:
            completed,checks = complete_gap(work,row,character,angle,observed,hidden,state=state,attempt=attempt)
            try:
                checks.update(item_finish.fill_check(completed,observed,hidden,skin))
            except item_finish.SkinShown:
                raise
            except ValueError as exc:
                checks["notes"] = [*checks.get("notes",[]),str(exc)]
            return completed,dict(checks,earlier_fault=fault,look=item_opened.UNSEEN)
        except (ValueError,OSError,RuntimeError,cv.error) as exc:
            if attempt:
                raise ValueError(f"Both masked drawings failed. {fault}; {exc}") from exc
            fault = str(exc)


def draw_hidden(work, row, character, angle, guides, observed, styles):
    first,*others = guides
    source = upright(observed[first],first,row)
    prompt = (f"The first source shows the {SIDE[first]} view. Draw the same object in the requested "
              f"{SIDE[angle]} view, preserving its material, construction, and scale. "
              "Keep openings empty, and omit limbs, nearby layers, and features hidden in the requested view.")
    if row.get("pair"):
        prompt += " Show one matching member only. Keep the source piece height and proportions, with no extension towards an adjoining joint."
    if row.get("form")=="limb":
        prompt += " " + instruction(row)
    style_angle = next((a for a in dict.fromkeys([angle,"000",*guides,*styles]) if a in styles),None)
    style = styles[style_angle] if style_angle is not None else source
    args = dict(row,_unseen_from=first,_style=style)
    if others:
        args["_front"] = upright(observed[others[0]],others[0],row)
        prompt += f" The other source shows the {SIDE[others[0]]} view."
    faults = []
    reference = [upright(observed[a],a,row) for a in guides]
    for attempt in range(3):
        request = prompt
        if faults:
            request += f" Correct the preceding error: {faults[-1]}. Keep the same physical parts."
        try:
            paint = cutout(edit(work,args,character,angle,source,attempt,request))
            inside = cv.erode((paint[...,3]>127).astype("uint8"),np.ones((5,5),np.uint8))>0
            pixels = paint[inside,:3]
            if len(pixels)<100 or np.max(pixels.std(0))<1.8:
                raise ValueError("Drawing has no usable surface detail")
            style_result = item_finish.style_check(paint,style)
            try:
                parts = item_finish.construction_check(work,row,angle,paint,reference,retry=attempt,views=guides)
            except item_finish.ReviewUnavailable as exc:
                parts = {"passes":None,"reason":str(exc)}
            return paint,dict(style_result,style_view=style_angle,part_check=parts,earlier_faults=faults)
        except (ValueError,OSError,RuntimeError,cv.error) as exc:
            faults.append(str(exc))
    raise ValueError("Three redraws failed. "+"; ".join(faults))


def archive_missing_views(out, finished, study, report, prior):
    """Keep earlier generated takes outside the current drawing paths."""
    if not prior:
        return
    for angle in ANGLES:
        names = []
        depth = report.get(angle, {}).get("occlusion")
        if not depth:
            names.append(f"occlusion/{angle}/stack.json")
        if not depth or depth["status"] != "complete":
            names.extend(f"occlusion/{angle}/{file}" for file in item_occlusion.ASSETS)
        if angle not in finished:
            names.append(f"object_{angle}.png")
        if angle not in study:
            names.extend((f"_large/{angle}.png",f"_straight/{angle}.png"))
        for name in names:
            before = out/name
            if (name not in prior["outputs"] or not before.is_file() or
                    hashlib.sha256(before.read_bytes()).hexdigest()!=prior["outputs"][name]):
                continue
            archive = out/"_work/earlier-drawings"/prior["input"]/name
            archive.parent.mkdir(parents=True,exist_ok=True)
            before.replace(archive)



def read_layer_view(path):
    image = cv.imread(str(path),-1) if path.is_file() else None
    return image if image is not None and image.ndim==3 and image.shape[2]==4 else None


def redraw_whole(work,row,character,angle,guide,style):
    rule = ("Redraw the ENTIRE piece, including areas hidden in the reference. "
            "Preserve this cut, original colours and construction, with a continuous silhouette. "
            "Use only this material for all of its surfaces. Leave real openings empty. "
            "Remove foreign garments, skin, cast shadows, contact lines, and duplicated details.")
    if item_profile.legs(row):
        rule += " Keep uninterrupted cloth down to the hem of each leg."
    faults = []
    for attempt in range(3):
        request = rule + (" Correct the prior defect: "+faults[-1] if faults else "")
        try:
            raw = edit(work,dict(row,_style=style),character,angle,guide,attempt,request)
            paint = cutout(raw)
            alpha = paint[...,3]>=128
            inside = item_detail.distance(~alpha)>3.
            count,_,stats,_ = cv.connectedComponentsWithStats(alpha.astype(np.uint8))
            if (inside.sum()<256 or np.max(paint[inside,:3].std(0))<1.5 or
                    (count>2 and not row.get("pair") and not row.get("take_off",{}).get("parts") and
                     stats[1:,cv.CC_STAT_AREA].max()<.88*alpha.sum())):
                raise ValueError("Whole drawing is torn or has no usable surface detail")
            if edge_error(paint,guide)>.30:
                raise ValueError("Whole drawing departed from the measured silhouette")
            x,y,w,h = crop(guide)[1]
            scale = min(h/paint.shape[0],1.15*w/paint.shape[1])
            offset = (x+(w-paint.shape[1]*scale)*.5,y+(h-paint.shape[0]*scale)*.5)
            matrix = np.float32([[scale,0,offset[0]],[0,scale,offset[1]]])
            image = cv.warpAffine(paint,matrix,(guide.shape[1],guide.shape[0]),flags=cv.INTER_LINEAR)
            seen = guide[...,3]>=128
            common = seen & (image[...,3]>=128)
            review_coverage = common.sum()/max(1,seen.sum())
            if review_coverage<.60:
                raise ValueError("Whole drawing covers less than 60 percent of the observed surface")
            candidate = item_detail.layer_image(image[...,:3],common)
            reference = item_detail.layer_image(guide[...,:3],common)
            try:
                checked = item_finish.construction_check(work,row,angle,candidate,[reference],retry=attempt,views=[angle])
            except item_finish.ReviewUnavailable as exc:
                checked = {"passes":None,"reason":str(exc)}
            return image,dict(seed_attempt=attempt+1,construction=checked,earlier_faults=faults,
                              review_coverage=round(review_coverage,4))
        except (ValueError,OSError,RuntimeError,cv.error) as exc:
            faults.append(str(exc))
    raise ValueError("Three whole drawings failed. "+"; ".join(faults))


def registered_takes(out,angle):
    for path in sorted((out/"_takes"/angle).glob("*.png")):
        take = read_layer_view(path)
        if take is not None:
            yield str(path.relative_to(out)),take


def place_registered(work,row,character,angle,image,target,unknown,style,skin,*,support=None,preserve=None):
    """Fit the artwork to the wrap mask, redrawing beyond the scale limit."""
    original = image
    redrawn = False
    has_support = support is not None and bool(support.any())
    effective = (target | support) if has_support else target
    faults,ranked = [],[]
    takes = [("current drawing",image),*registered_takes(work.parent,angle)]
    for name,take in takes:
        try:
            score = (item_register.take_score(take,target,unknown,support=support)
                     if has_support else item_register.take_score(take,target,unknown))
            ranked.append((score,name,take))
        except ValueError as exc:
            faults.append(f"{name}: {exc}")
    ordered = sorted(ranked,key=lambda candidate:(candidate[0],candidate[1]!="current drawing",candidate[1]))
    for score,name,take in ordered:
        try:
            if name=="current drawing" and (has_support or preserve is not None):
                image = item_register.fit(take,target,unknown,support=support,preserve=preserve)
            else:
                image = item_register.fit(take,target,unknown)
        except ValueError as exc:
            faults.append(f"{name}: {exc}")
        else:
            scale = item_register.scale_needed(take,effective if name=="current drawing" and has_support else target)
            selection = {"source":name,"outline_overlap":round(1.-score[0],4),
                         "reason":"Best measured silhouette among takes that can be fitted."}
            break
    else:
        guide = item_register.redraw_guide(image,target,style)
        words = ("Draw a complete garment inside the first image's measured outline. "
                 "Keep its pose, width, length, openings and cuff and hem positions. "
                 "Continue the same cloth and construction, with no outline from other layers.")
        for take in range(3):
            try:
                render = edit(work,dict(row,_style=style),character,angle,guide,take+4,words)
                candidate = item_register.place_new(cutout(render),target)
                scale = item_register.scale_needed(candidate,target)
                image = item_register.fit(candidate,target,unknown)
                redrawn = True
                selection = {"source":"generated take","take":take+1,
                             "reason":"First replacement that fits the registered silhouette and scale limit."}
                break
            except (ValueError,OSError,RuntimeError,cv.error) as exc:
                faults.append(f"Draw {take+1}: {exc}")
        else:
            check = (item_register.audit(original,target,unknown,style,skin,support=support)
                     if has_support else item_register.audit(original,target,unknown,style,skin))
            check.update(status="fail",reason="The drawing and three replacements missed the registered outline",
                         redraw_faults=faults)
            return original,check
    if selection["source"]=="current drawing" and (has_support or preserve is not None):
        # A kept cut gets its one rim step after the tone step, where the
        # colour check can follow it.
        if preserve is None:
            image = item_register.clean_rim(image,protect=support)
    else:
        image = item_register.clean_rim(image)
    check = {"applied_scale":scale.round(4).tolist(),"redrawn":redrawn,"selection":selection}
    if faults:
        check["redraw_faults"] = faults
    return image,check


class EvidenceOnly(ValueError):
    """Retain local evidence even if no angle cleared the drawing minimum."""
    def __init__(self, report):
        super().__init__("No usable finished drawing. Placed evidence was saved.")
        self.views, self.files = item_occlusion.exports(report)

    def answer(self, key):
        return dict(ok=False, why=f"{key}: {self}", occlusion=self.views, files=self.files)


def level_shade(image, panel):
    """The light steps every finished cloth drawing goes through."""
    step = None
    if panel:
        image,step = item_detail.level_panel(image)
    return item_detail.soften_shadows(image),step


def shaded_reference(cut, image, panel):
    """Give the local cut the light steps of the drawing it is compared with.

    The steps read the shade around a pixel, so paint outside the cut comes
    from the drawing. Inside the cut only its own paint is used: a wrong
    pixel in the drawing can never enter its own reference."""
    whole = image.copy()
    whole[cut[...,3]>0] = cut[cut[...,3]>0]
    result = cut.copy()
    result[...,:3] = level_shade(whole,panel)[0][...,:3]
    result[cut[...,3]==0] = 0
    return result


def open_part(work, angle, outline, image):
    """What of the outline the picture does not show, without the real openings."""
    hidden = item_profile.mask_at(work/f"hidden_{angle}.png")
    region = outline[...,3]>=128 if outline.shape==image.shape else np.zeros(image.shape[:2],bool)
    if hidden is not None and hidden.shape==region.shape:
        region = region|hidden
    return region&(image[...,3]==0)


def continued_instead(data, image, region, why, *, observed=None, allow_profile=False):
    """Keep the observed cut, completing a gap only when the visible banks support it."""
    missing = region & (image[...,3] == 0)
    region = item_mend.attached(missing, image[...,3] > 0)
    unsupported = int((missing & ~region).sum())
    if unsupported:
        data.setdefault("faults", []).append(f"A hidden area of {unsupported} pixels has no supporting edge and remains open.")
    source = image if observed is None else observed
    visible = source[...,3] >= 128
    data.update(drawing="crop", detail_source="sheet", drawing_reason=str(why))
    if not region.any():
        return image
    result = complete_occlusion(source[...,2::-1].copy(), visible, region) if allow_profile else None
    data["drawing"] = "continued"
    share = region.sum()/max(1,(region|visible).sum())
    if result is None or result["status"] != "complete" or not np.array_equal(result["generated"], region):
        # A hole is filled and the doubt is said. The agent that sees a hole can only guess what it was.
        out = item_mend.fill(image, region)
        left = int((region & (out[...,3] < 128)).sum())
        data["unproven_pixels"] = data.get("unproven_pixels", 0)+int(region.sum())-left
        if left:
            data.setdefault("faults", []).append(f"A hidden area of {left} pixels remains open.")
        if left < region.sum():
            data.setdefault("faults", []).append(f"{max(1,round(100*share))} % of it is only continued from the paint beside it, not drawn. "
                                                 "Nothing in the picture shows what is really there")
        return out
    out = image.copy()
    out[region] = result["rgba"][region][:, [2, 1, 0, 3]]
    data.setdefault("faults", []).append(f"{max(1,round(100*share))} % of it is only continued from the paint beside it, not drawn")
    return out


def edge_ring(style):
    """How far two drawings of one piece differ at the edge: a fiftieth of its size, and one pixel at least."""
    size = max(1,round(.01*np.sqrt((style[...,3]>=128).sum())))
    return np.ones((2*size+1,2*size+1),np.uint8)


def covered_faults(image, style):
    """Patches a whole drawing invents under other pieces that are not the material seen beside them."""
    hidden = (image[...,3]>=128)&(style[...,3]==0)
    # The one or two pixels a new outline differs by are no covered part.
    hidden = cv.morphologyEx(hidden.astype(np.uint8),cv.MORPH_OPEN,edge_ring(style))
    count,groups,_,_ = cv.connectedComponentsWithStats(hidden)
    wrong,words = np.zeros(hidden.shape,bool),[]
    for index in range(1,count):
        patch = groups==index
        try:
            item_finish.fill_check(image,style,patch,lines=False)
        except ValueError as exc:
            wrong |= patch
            words.append(str(exc))
    odd = item_mend.foreign(image,style,(image[...,3]>=128)&(style[...,3]==0)) & ~wrong
    if odd.any():
        wrong |= odd
        words.append(f"{int(odd.sum())} covered pixels carry paint that the piece has nowhere else")
    return wrong,words


def mend_covered(work, row, character, angle, data, image, style, outline):
    """Draw the wrong patches again under the same check, and take away what lies outside the measured outline."""
    wrong,words = covered_faults(image,style)
    if not wrong.any():
        data["covered_check"] = {"status":"pass"}
        return image
    # The new outline of a wrong patch belongs to it.
    region = cv.dilate(wrong.astype(np.uint8),edge_ring(style))>0
    region &= (image[...,3]>0)&(style[...,3]==0)
    kept = image.copy()
    kept[region] = 0
    if outline.shape==image.shape:
        region &= outline[...,3]>=128
    record = {"status":"pass","first_faults":words,"wrong_pixels":int(wrong.sum()),"drawn_again_pixels":int(region.sum())}
    if not record["drawn_again_pixels"]:
        record.update(status="removed", reason="Wrong paint lay outside the measured outline and was removed")
    else:
        try:
            made,_ = complete_masked_view(work,row,character,angle,kept,region,data.get("skin_colours",()),state=data.get("source_state"))
            left,_ = covered_faults(made,style)
            if left.any():
                raise ValueError("The patch drawn again is not the material beside it")
            if (made[..., 3][region] < 128).any():
                raise ValueError("The patch drawn again leaves covered pixels open")
        except (ValueError,OSError,RuntimeError,cv.error) as exc:
            record.update(status="fail",reason=str(exc))
            fallback = {}
            made = continued_instead(fallback, kept, region, exc, observed=style, allow_profile=True)
            data.setdefault("faults", []).extend(fallback.get("faults", ()))
        kept = made
    data["covered_check"] = record
    return kept


def gap_instead(work, row, character, angle, data, image, outline, why):
    """No whole drawing is usable. Keep what is seen and let the model draw the hidden part alone."""
    region = open_part(work,angle,outline,image)
    if not region.any():
        return continued_instead(data,image,region,why)
    try:
        made,checks = complete_masked_view(work,row,character,angle,image,region,data.get("skin_colours",()),state=data.get("source_state"))
    except (ValueError,OSError,RuntimeError,cv.error) as exc:
        return continued_instead(data,image,region,f"{why}; {exc}")
    data.update(drawing="masked edit",detail_source="sheet",redraw_check=checks,drawing_reason=str(why))
    return made


def cloth_moves(work, row, character, angle, target, unknown, skin, style, patch, reference, known):
    """The ways to mend one placed cloth view, the picture's own paint first."""
    def source(image):
        if reference is not None:
            cut,expected = reference
            kept = ((cut[...,3]==255)|patch)&~skin
            image[kept,:3] = expected[kept,:3]
            image[kept,3] = 255
        if known is not None:
            truth,seen = known
            image[seen,:3] = truth[seen,:3]
            image[seen,3] = 255
        return image

    def outline(image):
        return source(item_mend.outline(image,target,unknown=unknown,support=patch,
                                        source=reference[1] if reference is not None else known[0] if known is not None else style))

    def rim(image):
        protect = np.zeros_like(target)
        for part in (patch,known[1] if known is not None else None):
            if part is not None:
                protect |= part
        return item_register.clean_rim(image,protect=protect)

    def again(image):
        guide = item_register.redraw_guide(image,target,style)
        text = ("Draw a complete garment inside the first image's measured outline. "
                "Keep its pose, width, length, openings and cuff and hem positions.")
        new = item_register.place_new(cutout(edit(work,dict(row,_style=style),character,angle,guide,7,text)),target)
        return source(item_register.clean_rim(item_register.fit(new,target,unknown)))

    moves = [("put the visible pixels back from the picture and the hidden ones from their record",("paint","seen"),source)
             ] if reference is not None or known is not None else []
    moves += [("cut it to the measured outline and filled what was open",("edge","skin","paint","seen","other"),outline),
              ("gave it the colour of the picture",("tone",),lambda image: item_register.sheet_tone(image,style,adjust=True)[0]),
              ("continued the inner paint to the edge",("rim",),rim),
              ("drew it again with another seed",None,again)]
    return moves


def picked(row, angle, names):
    """The draft of a view that its caller took after a look: `take` of the row, as {"090":"close"}."""
    name = (row.get("take") or {}).get(str(angle))
    return name if name in names else None


def offered(out, row, angle, data, seen, drafts):
    """All drafts of a view on one sheet at 1:1. What nobody looked at says so."""
    path = out/"_work"/f"drafts_{angle}.png"
    item_whole.sheet(path,seen,drafts)
    names = [name for name,*_ in drafts]
    taken = picked(row,angle,names)
    data["drafts"] = dict(sheet=str(path.relative_to(out)),names=names,look="taken by the caller" if taken else item_opened.UNSEEN)
    return taken


def from_state(out, row, character, angle, data, style, frame):
    """The seen piece joined with the picture in which nothing lies on it, or None where there is no such picture."""
    state = data.get("source_state","dressed sheet")
    if state=="dressed sheet" or style is None or frame is None or frame.shape!=style.shape:
        return None
    take = cv.imread(str(out.parent/state/f"without_{angle}.png"),cv.IMREAD_COLOR)
    front = item_profile.mask_at(out/"_work"/f"occluders_{angle}.png")
    figure = item_profile.mask_at(out/"_work"/f"figure_{angle}.png")
    seen,shape = style[...,3]>=128,frame[...,3]>=128
    if take is None or take.shape[:2]!=seen.shape or front is None or not (seen&shape).any():
        return None
    sheet = item_profile.sheet(out,angle)
    if sheet is None:
        return None
    one = item_profile.unit(figure) if figure is not None else 1.
    ways = item_whole.joins(sheet,seen,take,shape,front,one)
    for _,image,said in ways:
        # A hem or a shadow that the thing in front left in the peeled picture is no part of the cloth.
        said["ledge"] = item_whole.ledge(image,front,one,made=(image[...,3]>=128)&~seen)[0]
        said["notes"] = item_whole.notes(said)
    data["_ways"] = [(name,image,said["notes"]) for name,image,said in ways]
    taken = offered(out,row,angle,data,style,data["_ways"])
    name,image,said = next((way for way in ways if way[0]==taken),ways[0])
    data["state_join"] = dict(said,state=state,way=name)
    return image


def from_opened(out, row, character, angle, data, image, style):
    """The piece whole where only its form was known, from a picture with the clothes over it drawn back, or None."""
    work = out/"_work"
    place,front = (item_profile.mask_at(work/f"{name}_{angle}.png") for name in ("place","occluders"))
    if (row.get("form") in {"hair","beard"} or row.get("kind")=="hair" or place is None or front is None or style is None
            or not place.shape==front.shape==image.shape[:2]==style.shape[:2]):
        return None
    # What the peeled picture already gave counts as known: only the rest is asked for.
    seen = image[...,3]>=128
    left = place&~seen
    say = item_opened.told(row,angle)
    if not item_opened.guessed(data.get("covered"),int(seen.sum()),int(left.sum())):
        if not say:
            return None
        # A peeled picture shows a tucked garment only down to its tuck. Its caller knows how it goes on.
        figure = item_profile.mask_at(work/f"figure_{angle}.png")
        one = item_profile.unit(figure) if figure is not None else 1.
        left = (cv.dilate(seen.astype(np.uint8),item_profile.square(15,one))>0)&front&~seen
    state = data.get("source_state","dressed sheet")
    picture = item_profile.sheet_path(out,angle) if state=="dressed sheet" else out.parent/state/f"without_{angle}.png"
    marks = item_profile.labels(out,angle) if state=="dressed sheet" else out.parent/state/"labels"/angle
    over = item_opened.covers(character.get("layers",[]),row["id"],marks,left)
    sheet,base = item_profile.sheet(out,angle),cv.imread(str(picture),cv.IMREAD_COLOR)
    if not over or sheet is None or base is None or base.shape[:2]!=seen.shape:
        return None
    said = data["opened"] = {"drawn_back":[r["id"] for r in over]}
    lies = np.any([item_opened.marked(r,marks,seen.shape) for r in over if not r.get("limb")] or [left],axis=0)
    where = "behind" if over[0].get("limb") else item_opened.side(seen,lies)
    if where=="below":
        # A garment that hangs lower hangs behind an arm that crosses it there.
        over = [r for r in over if not r.get("limb")]
        over += [item_opened.ARM]*item_opened.crossed(lies,item_opened.limb_mark(marks,seen.shape))
    plan = item_opened.steps(row,over,"input.png",(int(character["seed"])+int(angle)+61300)%2147483647,where,say=say)
    for step in plan:
        if step["kind"]=="edit":
            drawing_step(work,row,character,angle,step)
    home = resolve_runtime_home(ROOT)
    def one_take(k):
        """One drawing and its marks: they need each other, the takes do not, so each waits in the queue alone."""
        steps = [step for step in plan if step["id"].endswith(str(k))]
        key = hashlib.sha256(base.tobytes()+json.dumps(steps,sort_keys=True).encode()).hexdigest()[:20]
        stage,log = stage_folder(key),work/f"opened-{angle}-{key}"
        save(stage/"input.png",base)
        for step in steps:
            if step["input"]=="input.png":
                step["input"] = str(stage/"input.png")
        run_drawing(dict(name=f"draw-{key}",steps=steps),stage,log,name=f"draw{k}")
        files = item_opened.results(log)
        if files is None:
            return None,None,np.zeros_like(seen),np.zeros_like(seen)
        lying = {r["id"]:m for r in over if (m:=item_opened.read(home,files,f"mark{k}",r["id"])) is not None and m.shape==seen.shape}
        return (cv.imread(str(home/files[f"draw{k}"]),cv.IMREAD_COLOR),item_opened.read(home,files,f"mark{k}",row["id"]),
                *(np.any([m for name,m in lying.items() if name in names] or [np.zeros_like(seen)],axis=0)
                  for names in (set(lying),set(item_opened.moved(over)))))
    with ThreadPoolExecutor(item_opened.TRIES) as pool:
        takes = list(pool.map(one_take,range(item_opened.TRIES)))
    if all(take[0] is None for take in takes):
        said["refused"] = f"No picture was made, see {work}/opened-{angle}-*"
        return None
    figure = item_profile.mask_at(work/f"figure_{angle}.png")
    known = np.where(seen[...,None],image[...,:3],sheet)
    drafts,said["tries"],said["taken"] = item_opened.best(known,seen,(front|left)&~seen,takes,item_profile.unit(figure) if figure is not None else None,where=="below")
    before = data.get("_ways") or [("before",image,[])]
    taken = offered(out,row,angle,data,style,[*before,*drafts]) if drafts else None
    name = taken or (f"opened{said['taken']}" if said["taken"] is not None else None)
    new = next((image for draft,image,_ in drafts if draft==name),None)
    if new is None:
        if taken is None:
            said["note"] = "Every picture of it has a note, so the view stays as it was. Look at the sheet and take one."
        return None
    made,had = (new[...,3]>=128)&(style[...,3]<128),int((seen&(style[...,3]<128)).sum())
    save(work/f"place_{angle}.png",made.astype(np.uint8)*255)
    sources = {**({"state":had} if had else {}),"opened":max(0,int(made.sum())-had)}
    data["covered"].update(pixels=int(made.sum()),outline_from=sources,
                           sure=round(sum(item_outline.SURE[k]*v for k,v in sources.items())/max(1,sum(sources.values())),3))
    data.update(drawing="joined",detail_source="sheet",drawing_reason="What is seen, joined with a picture in which what lay on it is drawn back.")
    return new


TUCK = .03          # an end that nothing but its form carries on goes so far under its cover, by the width of the piece


def short_ends(work, angle, data, image):
    """Where no picture shows how far an end goes on, it goes on a little: a tuck and no guess of a whole tail."""
    path = work/f"place_{angle}.png"
    place = item_profile.mask_at(path)
    if place is None or place.shape!=image.shape[:2] or not (data.get("covered") or {}).get("outline_from",{}).get("form"):
        return
    solid = image[...,3]>=128
    left = place&~solid
    if not left.any() or not solid.any():
        return
    wide = 2*cv.distanceTransform(solid.astype(np.uint8),cv.DIST_L2,5).max()
    far = cv.distanceTransform((~solid).astype(np.uint8),cv.DIST_L2,5)>max(3,TUCK*wide)
    cut = left&far&~item_outline.between(solid,left)
    if cut.any():
        save(path,(place&~cut).astype(np.uint8)*255)
        data["covered"]["not_continued_pixels"] = int(cut.sum())


def finish_covered(work, row, character, angle, data, image, style):
    """No covered place stays open: the model draws what is still missing, or the paint beside it runs on."""
    place = item_profile.mask_at(work/f"place_{angle}.png")
    if place is None or place.shape!=image.shape[:2]:
        return image
    figure = item_profile.mask_at(work/f"figure_{angle}.png")
    one = item_profile.unit(figure) if figure is not None else 1.
    return item_mend.closed_join(_finish_covered(work,row,character,angle,data,image,style,place,one),place,one)


def _finish_covered(work, row, character, angle, data, image, style, place, one):
    def cleaned(image):
        """A strap or a shade of another thing goes, thin or wide, and the cloth runs on over it."""
        odd = item_mend.foreign(image,style,place,one) if style is not None and style.shape==image.shape else np.zeros_like(place)
        if not odd.any():
            return image
        odd = place & (cv.dilate(odd.astype(np.uint8),item_profile.square(5,one))>0) & (style[...,3]<128)
        data.setdefault("covered",{})["foreign_pixels"] = data.get("covered",{}).get("foreign_pixels",0)+int(odd.sum())
        image = image.copy()
        image[odd] = 0
        return item_mend.fill(image,odd)
    image = cleaned(image)
    # A hair between seen and made cloth is no opening of the garment.
    either = (image[...,3]>=128)|place
    slit = (cv.morphologyEx(either.astype(np.uint8),cv.MORPH_CLOSE,item_profile.square(9,one))>0)&~either
    place |= slit&(cv.dilate(place.astype(np.uint8),item_profile.square(9,one))>0)
    left = place & (image[...,3]<128)
    if left.any():
        # The rim of the seen cloth carries the light and the edge of what lies on it: it feeds nothing.
        rim = (cv.dilate(left.astype(np.uint8),item_profile.square(7,one))>0)&(image[...,3]>0)&~left
        if (image[...,3]>=128).sum()>2*rim.sum():
            image = image.copy()
            image[rim] = 0
            left,place = left|rim,place|rim
    solid = image[...,3]>=128
    if not left.any() or not solid.any():
        return image
    size = int(left.sum())
    how = "continued from the paint beside it"
    # A sliver has nothing to draw in it.
    if cv.distanceTransform(left.astype(np.uint8),cv.DIST_L2,5).max()*2>.02*np.sqrt(solid.sum()) and size>.01*solid.sum():
        try:
            image,checks = complete_masked_view(work,row,character,angle,image,left,data.get("skin_colours",()),state=data.get("source_state"))
            image = cleaned(image)
            data.setdefault("covered",{})["drawn"] = checks
            how = "drawn by the model"
        except (ValueError,OSError,RuntimeError,cv.error) as exc:
            data.setdefault("covered",{})["refused"] = str(exc)
    open_ = place & (image[...,3]<128)
    if open_.any():
        image = item_mend.fill(image,open_)
        # Nothing borders it: it takes the middle paint of the piece, and that is said.
        rest = place & (image[...,3]<128)
        if rest.any():
            image[rest,:3] = np.median(image[solid,:3],axis=0)
            image[rest,3] = 255
    data.setdefault("covered",{}).update(made_pixels=size,made=how)
    front = item_profile.mask_at(work/f"occluders_{angle}.png")
    if front is not None and front.shape==place.shape and style is not None and style.shape==image.shape:
        data["covered"]["ledge"] = item_whole.ledge(image,front,one,made=(image[...,3]>=128)&(style[...,3]<128))[0]
        if data["covered"]["ledge"]>1:
            data.setdefault("faults",[]).append("an edge in the made part follows the outline of what lay there")
    return image


def save_isolated(out, row, character, isolated):
    observed,donors,report = isolated
    work = out/"_work"
    cache = work / "draw.json"
    previous_draw = json.loads(cache.read_text()) if cache.is_file() else {}
    own_results = work/"own_results.json"       # also of a run that broke off before its record
    drawn_here = json.loads(own_results.read_text()) if own_results.is_file() else {}
    styles = {a: image for a in report
              if report[a].get("sheet_pixels",1 if "status" not in report[a] else 0)
              if (image:=read_layer_view(work/f"style_{a}.png")) is not None
              and np.count_nonzero(image[...,3]>=128)>=64}
    finished,study,notes = {},{},[]
    whole_views = set()
    patches = {}
    patch_sources = {}
    truths = {}         # what the picture shows of each cloth view, after its light steps
    dest = "_straight" if row.get("form")=="limb" else "_large"
    band_sources = {}
    if row.get("form")=="band":
        for angle in ("000","180"):
            source = read_layer_view(out/f"own_{angle}.png")
            evidence = report.get(angle,{})
            placed = observed.get(angle)
            if (source is None and placed is not None and evidence.get("source_state")!="dressed sheet"
                    and evidence.get("visible_fraction",0.)>=.90):
                source = placed
            band_sources[angle] = source if source is not None else styles.get(angle)
        if row.get("_horizontal_band") and band_sources["180"] is not None:
            band_sources["180"] = item_detail.band_end_spots(band_sources["180"])
    alone = [a for a in report if not (out/f"own_{a}.png").is_file()]
    with ThreadPoolExecutor(4) as pool:         # each view asks for its own pictures: they wait in the queue together
        joins = dict(zip(alone,pool.map(lambda a: from_state(out,row,character,a,report[a],styles.get(a),observed.get(a)),alone)))
    for angle,data in report.items():
        depth = data.get("occlusion", {})
        generated = completed = extra_fill = None
        if depth.get("status") == "uncertain":
            notes.append(f"View {angle} has uncertain crossing evidence in {depth['record']}.")
        elif depth.get("backing") == "uncertain":
            notes.append(f"View {angle} has only observed backing in {depth['record']}.")
        notes.extend(item_crossings.words(angle,data.get("orders",[])))
        for piece in data.get("shared_pieces",[]):
            notes.append(f"View {angle} holds a separate piece at {piece['xywh']} that is also named {piece['peer']}. Look which of the two it belongs to.")
        if data.get("unnamed_pieces"):
            notes.append(f"View {angle} shows paint like this layer that no name covers, at {data['unnamed_pieces']}. Look whether it belongs to it.")
        own = read_layer_view(out/f"own_{angle}.png")
        repaint = False
        frame = observed.get(angle)
        style = styles.get(angle)
        joined = joins.get(angle) if own is None else None
        if joined is not None:
            finished[angle] = joined
            study[angle] = upright(joined,angle,row)
            whole_views.add(angle)
            data.update(drawing="joined",detail_source="sheet",
                        drawing_reason="What is seen, joined with the peeled picture of the same view.")
            continue
        peeled_take = False
        takes = list(registered_takes(out,angle))
        if own is None and takes and frame is not None and row.get("_isolate_marks"):
            domain = frame[...,3]>=128
            target,unknown,labels = item_wrap_marks.evidence(out,row,angle,domain)
            if labels and target.any():
                ranked = []
                for name,take in takes:
                    try:
                        score = item_register.take_score(take,target,unknown)
                    except ValueError as exc:
                        data.setdefault("take_refusals",{})[name] = str(exc)
                    else:
                        ranked.append((score,name,take))
                if ranked:
                    _,name,own = min(ranked,key=lambda candidate:candidate[:2])
                    data["whole_take"] = name
        if (own is None and frame is not None and data.get("source_state") not in (None,"dressed sheet")
                and not data.get("occluded_pixels") and data.get("visible_fraction",0.)>=.98
                and data.get("hidden_pixels",0)<=max(1,.001*data.get("visible_pixels",0))):
            own = frame
            peeled_take = True
        elif (own is None and row.get("form")=="band" and angle in band_sources and frame is not None
              and data.get("source_state")!="dressed sheet" and not data.get("occluded_pixels")
              and data.get("visible_fraction",0.)>=.98):
            own = band_sources[angle]
        baseline = work/f"supplied_outline_{angle}.png"
        # What this step drew itself, in whichever way, is never a supplied outline
        # on the next run: its own fault would come back as the measure.
        # A replaced drawing still gets measured.
        placed = out / f"object_{angle}.png"
        inferred = (not baseline.exists() and placed.is_file()
                    and hashlib.sha256(placed.read_bytes()).hexdigest() in (
                        previous_draw.get("outputs",{}).get(placed.name),drawn_here.get(placed.name)))
        filed = None if inferred or data.get("prior_crop_only") else read_layer_view(placed)
        reference_mask = item_profile.mask_at(baseline)
        if reference_mask is None and filed is not None:
            reference_mask = filed[...,3]>=128
            save(baseline,reference_mask.astype("uint8")*255)
        if reference_mask is not None and filed is not None and reference_mask.shape==filed.shape[:2]:
            filed = item_detail.layer_image(filed[...,:3],reference_mask)
        reference = next((image for image in (frame,style,filed,own) if image is not None),None)
        if own is not None and reference is not None and not item_detail.usable_whole(
                own,reference.shape[:2],row.get("pair") or row.get("take_off",{}).get("parts")):
            data["own_refused"] = "Supplied drawing is torn, empty or outside the sheet camera"
            own = None
        outline = filed if filed is not None else own if own is not None else frame
        if outline is None:
            continue
        if data.get("evidence_only") and own is None and filed is None:
            data["drawing"] = "evidence only"
            finished[angle] = style if style is not None else outline
            continue
        figure = item_profile.mask_at(work/f"figure_{angle}.png")
        profile = None
        profile_info = {}
        if (row.get("_horizontal_band") and angle in item_profile.SIDES and
                all(a is not None for a in band_sources.values())):
            try:
                px_per_m = item_profile.view_scale(out,angle)
                blend = int(np.ceil(.04*px_per_m)) if px_per_m is not None else 24
                profile = item_detail.band_profile(band_sources["000"],band_sources["180"],outline,figure,angle,
                                                   observed=style if style is not None else frame,
                                                   blend_pixels=blend)
            except ValueError as exc:
                data["strip_unavailable"] = str(exc)
            else:
                used_blend = min(blend,int(np.count_nonzero((profile[...,3]>=128).any(0))))
                profile_info = {"blend_pixels":used_blend}
                if px_per_m is not None:
                    profile_info["blend_mm"] = round(1000*used_blend/px_per_m,2)
                    if used_blend<blend:
                        profile_info["blend_limit"] = "The registered profile is shorter than 40 mm"
                # A split or tiny prior profile is only placement evidence.
                prior = outline[...,3]>=128
                proposed = profile[...,3]>=128
                if (prior & proposed).sum() < .90*proposed.sum():
                    outline = profile
        occluders = item_profile.mask_at(work/f"occluders_{angle}.png")
        seen = style[...,3]>=128 if style is not None and outline.shape==style.shape else np.zeros(outline.shape[:2],bool)
        coverage = item_detail.sheet_coverage(seen,outline[...,3]>=128,occluders)
        data.update(coverage)
        eligible = coverage["sheet_eligible"]
        masks = {name: mark for name in data.get("compact_marks",())
                 if (mark:=item_profile.mask_at(work/f"compact_{angle}_{name}.png")) is not None}
        compact = (item_detail.compact_occlusion(seen,outline[...,3]>=128,masks,coverage)
                   if row.get("kind")=="cloth" and row.get("form","object")=="object" else None)
        try:
            if profile is not None and not eligible:
                image = profile
                data.update(drawing="continued",detail_source="front and back band ends",**profile_info)
            elif compact is not None and style is not None:
                name,region = compact
                retained = style.copy()
                rivals = item_profile.mask_at(work/f"rim_rivals_{angle}.png")
                if angle in item_profile.SIDES and rivals is not None and rivals.any():
                    raw = item_profile.sheet(out,angle)
                    protected = item_profile.mask_at(work/f"rim_protected_{angle}.png")
                    if raw is not None and protected is not None:
                        removed = item_detail.foreign_side_rim(raw,outline[...,3]>=128,rivals,protected,region)
                        if removed.any():
                            seen &= ~removed
                            region &= ~removed
                            retained[removed] = 0
                            data["foreign_rim_pixels"] = int(removed.sum())
                data.update(compact_occluder=name,compact_margin_px=12,compact_edit_pixels=int(region.sum()))
                context = item_detail.layer_image(style[...,:3],seen&~region)
                try:
                    image,checks = complete_masked_view(work,row,character,angle,context,region,data.get("skin_colours",()),
                                                          state=data.get("source_state"))
                    known = retained[...,3] > 0
                    image[known] = retained[known]
                    data.update(drawing="masked edit",detail_source="sheet",redraw_check=checks)
                except (ValueError,OSError,RuntimeError,cv.error) as exc:
                    image = continued_instead(data, retained, region, exc, allow_profile=not depth)
            elif eligible:
                image = style
                hidden = item_profile.mask_at(work/f"hidden_{angle}.png")
                # Keep reviewed drawings and takes independent of an inferred
                # patch. Only fill the dressed sheet in its own camera.
                ordinary = data.get("ordinary_completion")
                if (ordinary or depth.get("status") == "complete") and (own is None or peeled_take):
                    stack = out / ordinary if ordinary else (out / depth["record"]).parent
                    generated = item_profile.mask_at(stack / item_occlusion.GENERATED)
                    completed = read_layer_view(stack / "object.png")
                    if generated is None or completed is None:
                        raise ValueError("Missing local crossing assets")
                    image = completed.copy()
                if own is not None and hidden is not None:
                    own_silhouette = own[...,3]>=128
                    if occluders is not None:
                        hidden |= occluders & ~(style[...,3]>=128)
                    hidden &= own_silhouette
                if generated is not None and hidden is not None:
                    hidden &= ~generated
                if hidden is not None and hidden.any():
                    extra_fill = hidden.copy()
                    size = int(hidden.sum())
                    if size > max(150,.01*((style[...,3]>=128).sum()+size)):
                        try:
                            image, checks = complete_masked_view(work,row,character,angle,image,hidden,data.get("skin_colours",()),
                                                                 state=data.get("source_state"))
                            data.update(drawing="masked edit",redraw_check=checks)
                        except (ValueError,OSError,RuntimeError,cv.error) as exc:
                            image = continued_instead(data, image, hidden, exc, observed=style,
                                                      allow_profile=not depth)
                    else:
                        image = continued_instead(data, image, hidden, "Small gap checked against the sheet",
                                                  observed=style, allow_profile=not depth)
                elif generated is not None:
                    data.update(drawing="continued", drawing_reason="Completed under a local foreground")
                else:
                    data["drawing"] = "crop"
                data["detail_source"] = "sheet"
            else:
                repaint = own is None
                from_sheet = False
                if own is None:
                    guide = frame if frame is not None else style if style is not None else outline
                    try:
                        image,checked = redraw_whole(work,row,character,angle,guide,
                                                    style if style is not None else guide)
                        data["whole_redraw"] = checked
                    except (ValueError,OSError,RuntimeError,cv.error) as exc:
                        image = gap_instead(work,row,character,angle,data,style if style is not None else guide,outline,exc)
                        from_sheet = True
                else:
                    image = own
                if style is not None and not from_sheet:
                    fitting = None
                    checked = None
                    if angle=="000" and row.get("form")!="band":
                        fitting,checked = item_detail.match_neck_fitting(image,style)
                    if checked is None:
                        zone = item_detail.registration_zone(outline,row,angle)
                        image,checked = item_detail.refine_registration(image,style,zone)
                    data["registration"] = checked
                    image,tone = item_detail.uniform_tone(image,style)
                    if tone is not None:
                        data["tone"] = tone
                    if fitting is not None:
                        image[fitting] = style[fitting]
                        data["fitting_pixels"] = int(fitting.sum())
                    if checked["status"]=="failed":
                        draft = f"_work/registration-refused/{angle}.png"
                        save(out/draft,item_detail.smooth_alpha(image))
                        data["refused_drawing"] = draft
                        image = gap_instead(work,row,character,angle,data,style,outline,
                                            "the drawing sits more than 6 px beside the picture")
                        from_sheet = True
                    elif repaint and row.get("form")!="band":
                        image = mend_covered(work,row,character,angle,data,image,style,outline)
                if not from_sheet:
                    data.update(drawing="own",detail_source="own drawing")
                if peeled_take and own is not None:
                    data["whole_take"] = "preceding peel state"
                    data["drawing_reason"] = "The preceding peel exposes the complete layer in the same camera."
                if angle=="000" and row.get("form")=="band" and style is not None and not from_sheet:
                    fitting = front_fitting(out,row,style)
                    if fitting is not None:
                        keep = fitting[...,3]>=128
                        image[keep] = fitting[keep]
                        data["fitting_pixels"] = int(keep.sum())
            if style is not None and style.shape==image.shape and (repaint or data.get("detail_source")=="front and back band ends"):
                # What the picture shows of the piece is the truth for these pixels.
                image,seen_check,_ = item_mend.mend(image,lambda i,s=style: item_mend.check_detail(i,s),
                    [("put the visible details back from the picture",("seen",),lambda i,s=style: item_mend.put_back(i,s))])
                data["seen_check"] = seen_check
                data.setdefault("faults",[]).extend(item_mend.words(seen_check))
            if row.get("form")=="band":
                if row.get("_horizontal_band") and angle=="180":
                    image = item_detail.band_end_spots(image)
                if generated is None or extra_fill is not None:
                    image = item_detail.band_alpha(image)
            elif generated is None or extra_fill is not None:
                image = item_detail.smooth_alpha(image)
            if generated is not None:
                if extra_fill is not None:
                    keep = completed[...,3] > 0
                    near_extra = cv.dilate(extra_fill.astype(np.uint8),np.ones((5,5),np.uint8)) > 0
                    image[(completed[...,3]==0) & ~extra_fill & ~near_extra] = 0
                    image[keep] = completed[keep]
                else:
                    image[generated] = completed[generated]
                    partial = (completed[...,3] > 0) & (completed[...,3] < 255)
                    image[partial] = completed[partial]
            if row.get("kind")=="cloth":
                panel = angle in item_profile.SIDES and item_profile.legs(row)
                if generated is not None:
                    completed = truths[angle] = shaded_reference(completed,image,panel)
                elif data.get("detail_source")=="sheet" and style is not None and style.shape==image.shape:
                    truths[angle] = shaded_reference(style,image,panel)
                image,step = level_shade(image,panel)
                if step is not None:
                    data["levelled_panel"] = step
                former = item_profile.mask_at(work/f"upper_edge_{angle}.png")
                if former is not None:
                    if data.get("detail_source")=="own drawing":
                        image = item_detail.level_contact_shade(image,former)
                    lines = item_detail.contact_lines(image,former)
                    moved = item_detail.registered_edge(former,data.get("registration",{}))
                    shifted = item_detail.contact_lines(image,moved) if moved is not None else []
                    data["former_edge_lines"] = lines+shifted
                    if moved is not None:
                        data["registered_former_edge_lines"] = shifted
                    if lines or shifted:
                        notes.append(f"View {angle} has a dark trace along a former layer edge.")
            finished[angle] = image
            study[angle] = upright(image,angle,row)
            if generated is not None:
                if depth.get("status") == "complete":
                    depth["applied"] = True
                else:
                    data["ordinary_applied"] = True
                patches[angle] = generated
                patch_sources[angle] = completed
        except (ValueError,OSError,RuntimeError,cv.error) as exc:
            retained = style if style is not None else frame
            if retained is not None:
                finished[angle] = retained
            data.update(drawing="evidence only" if retained is not None else "absent",drawing_reason=str(exc))
            notes.append(f"View {angle} could not deliver a usable drawing. {exc}")
    for angle,guides in donors.items():
        if angle in study:
            continue
        try:
            paint,checks = draw_hidden(work,row,character,angle,guides,observed,styles)
            review = checks["part_check"]
            study[angle] = item_detail.smooth_alpha(paint)
            report[angle].update(drawing="redrawn",detail_source="own drawing",redraw_check=checks)
            if review["passes"] is not True:      # a hint: the view is used either way
                notes.append(f"View {angle} was never seen and is generated. Compare its parts with the observed views. {review['reason']}")
        except (ValueError,OSError,RuntimeError,cv.error) as exc:
            report[angle].update(drawing="absent",drawing_reason=str(exc))
            notes.append(f"View {angle} is absent. {exc}")
    registered_cloth = row.get("_isolate_marks") and row.get("kind")=="cloth" and row.get("form","object")=="object"
    if registered_cloth:
        measured = {}
        cloth = {}
        honorable_patches = {}
        patch_conflicts = {}
        for angle in tuple(study):
            image = finished.get(angle)
            if image is None or angle in whole_views:
                continue
            raw_target,unknown,labels = item_wrap_marks.evidence(out,row,angle,image[...,3]>=128)
            if not labels or not raw_target.any():
                continue
            skin = item_wrap_marks.dressed_skin(out,angle,raw_target.shape)
            patch = patches.get(angle)
            fit_kwargs = {}
            if patch is not None:
                skin_conflict = patch & skin
                if skin_conflict.any():
                    # Declared generated support conflicts with exposed skin.
                    # Fall back to the ordinary observed crop without shrinking
                    # the declared occlusion mask, and report explicit uncertainty.
                    patch_conflicts[angle] = int(skin_conflict.sum())
                    fallback = styles.get(angle)
                    if fallback is not None and fallback.shape==image.shape:
                        image = fallback.copy()
                    else:
                        image = image.copy()
                        image[patch] = 0
                    target = item_register.smooth_mask(raw_target)&~skin
                else:
                    completed_cut = patch_sources[angle]
                    translucent = (completed_cut[...,3]>0)&(completed_cut[...,3]<128)
                    observed_confirmed = raw_target & (completed_cut[...,3]>=128) & ~skin
                    target = (item_register.smooth_mask(raw_target) | observed_confirmed) & ~skin & ~translucent
                    unknown |= patch & ~target & ~skin
                    preserve = completed_cut.copy()
                    preserve[skin] = 0
                    honorable_patches[angle] = (patch,preserve)
                    fit_kwargs = {"support":patch,"preserve":preserve}
            else:
                target = item_register.smooth_mask(raw_target)&~skin
                if angle in truths:
                    preserve = truths[angle].copy()
                    preserve[skin] = 0
                    fit_kwargs = {"preserve":preserve}
            if not target.any():
                continue
            placed,check = place_registered(work,row,character,angle,image,target,unknown,styles.get(angle),skin,**fit_kwargs)
            row.setdefault("_registered_wrap",{})[angle] = (target,unknown)
            finished[angle] = placed
            measured[angle] = target,unknown,skin,check
            if check.get("status")!="fail":
                cloth[angle] = placed
        for angle,other in (("090","270"),("270","090")):
            if angle not in report or angle in whole_views or angle in cloth or other not in cloth or row.get("symmetric") is False:
                continue
            if angle not in measured:
                empty = np.zeros(cloth[other].shape[:2],bool)
                target,unknown,labels = item_wrap_marks.evidence(out,row,angle,empty)
                if not labels:
                    continue
                skin = item_wrap_marks.dressed_skin(out,angle,target.shape)
                target = item_register.smooth_mask(target)&~skin
                if not target.any():
                    continue
                measured[angle] = target,unknown,skin,{"status":"fail"}
            target,unknown,_,check = measured[angle]
            try:
                mirror,overlap = item_register.opposite_profile(cloth[other],measured[other][0],target)
                placed = item_register.clean_rim(item_register.fit(mirror,target,unknown))
            except ValueError as exc:
                check["mirror_refused"] = str(exc)
            else:
                check.pop("status",None)
                check["selection"] = {"source":"opposite profile","view":other,"mask_overlap":round(overlap,4),
                                      "reason":"Local takes failed and the independent side masks agree."}
                finished[angle] = cloth[angle] = placed
                row.setdefault("_registered_wrap",{})[angle] = (target,unknown)
                report[angle].pop("draft",None)
                report[angle].update(drawing="own",detail_source="opposite profile",placement="registered mask")
        refused_cuts = {}
        for angle,(target,unknown,skin,check) in tuple(measured.items()):
            if check.get("status")!="fail":
                continue
            # No drawing fits. The picture itself does: take its cut and finish that.
            patch,preserve = honorable_patches.get(angle,(None,None))
            shown = preserve if preserve is not None else truths.get(angle)
            refused = finished.get(angle)
            if refused is None:
                continue
            def fitted(image,refused=refused,check=check,args=(target,unknown,styles.get(angle),skin),patch=patch):
                return check if image is refused else item_register.audit(image,*args,**({"support":patch} if patch is not None else {}))
            def cut(image,shown=shown,target=target,unknown=unknown,patch=patch,style=styles.get(angle)):
                return item_mend.outline(image if shown is None else shown,target,unknown=unknown,support=patch,
                                         source=shown if shown is not None else style)
            refused_cuts[angle] = shown if shown is not None else refused
            placed,mended,tried = item_mend.mend(refused,fitted,[("cut the picture's own piece to the measured outline",None,cut)])
            if placed is refused:
                placed,mended = cut(refused),dict(mended)
            mended = {k:v for k,v in mended.items() if k in ("repairs","first_faults")}
            measured[angle] = target,unknown,skin,dict(mended,selection={"source":"current drawing","reason":"No whole drawing fitted."})
            finished[angle] = cloth[angle] = placed
        fields,references,known = {},{},{}
        item_register.balance_material(cloth,styles,fields=fields)
        for angle,image in cloth.items():
            skin = measured[angle][2]
            current = (measured[angle][3].get("selection") or {}).get("source")=="current drawing"
            trim = truth = None
            if current and angle in truths:
                truth = item_register.tone_matched(truths[angle],fields.get(angle))
                trim = item_mend.own_trim(truths[angle])&(image[...,3]>=128)&~skin
                if angle in patches:
                    trim &= ~patches[angle]
                inside = (item_detail.distance(image[...,3]<128)>item_register.RIM_INSET)&(truths[angle][...,3]==255)&~skin
                known[angle] = truth,trim|inside
            if angle in honorable_patches and current:
                patch,preserve = honorable_patches[angle]
                protect = patch | ((preserve[...,3]>0)&(preserve[...,3]<255))
                if trim is not None:
                    protect = protect|trim
                cut = item_register.tone_matched(preserve,fields.get(angle))
                expected = image.copy()
                kept = (preserve[...,3]==255)|patch
                expected[kept,:3] = cut[kept,:3]
                if item_register.rim_check(image,trim)["status"]!="pass":
                    image[:] = item_register.clean_rim(image,protect=protect)
                    expected = item_register.clean_rim(expected,protect=protect)
                references[angle] = cut,expected
            else:
                if trim is not None:
                    image[trim,:3] = truth[trim,:3]
                image[:] = item_register.clean_rim(image,protect=trim)
        tones = item_register.balance_material(cloth,styles,adjust=False)
        for angle,(target,unknown,skin,placed_check) in measured.items():
            placed = finished.get(angle)
            if placed is None:
                report[angle]["placement_audit"] = placed_check
                continue
            patch = patches.get(angle)
            audit_kwargs = {"support":patch} if patch is not None else {}
            if angle in references:
                audit_kwargs["reference"] = references[angle]
            trim = known[angle][1] if angle in known else None

            def measure(image):
                tone = (tones if image is placed else item_register.balance_material({**cloth,angle:image},styles,adjust=False)).get(angle)
                found = {**placed_check,**item_register.audit(image,target,unknown,styles.get(angle),skin,tone,
                                                              known=trim,**audit_kwargs)}
                if angle in known:
                    found["seen"] = item_mend.seen_audit(image,*known[angle])
                    if found["seen"]["status"]=="fail":
                        found["status"] = "fail"
                return found

            earlier = list(placed_check.get("repairs",[]))
            moves = cloth_moves(work,row,character,angle,target,unknown,skin,styles.get(angle),patch,
                                references.get(angle),known.get(angle))
            image,check,tried = item_mend.mend(placed,measure,moves,item_mend.TRIES-len(earlier))
            if not check.get("redrawn"):
                # The outline check is content once a gap is closed, not with what closed it.
                shown = styles.get(angle)
                base = refused_cuts.get(angle,placed)
                made = (image[...,3]>=128)&(base[...,3]<128)&~unknown
                for proven in (patch,shown[...,3]>=128 if shown is not None and shown.shape==image.shape else None):
                    if proven is not None:
                        made &= ~proven
                made = cv.morphologyEx(made.astype(np.uint8),cv.MORPH_OPEN,np.ones((5,5),np.uint8))>0
                if made.any() and not any(t.get("kept") and t["did"].startswith("drew it again") for t in tried):
                    check["unproven_pixels"] = int(made.sum())
                    report[angle].setdefault("faults",[]).append(
                        f"{int(made.sum())} pixels inside its measured outline are only continued from the paint beside them")
            if tried:
                check["repairs"] = earlier+tried
                placed = finished[angle] = image
                if angle in cloth:
                    cloth[angle] = image
            colour = (check.get("generated_support") or {}).get("colour")
            if colour is not None:
                # The limit is measured after this shared tone step.
                field = fields.get(angle)
                colour["tone_shift_lab"] = (np.abs(field[placed[...,3]>=128]).max(axis=0).round(2).tolist()
                                            if field is not None else [0.,0.,0.])
            if patch is not None:
                # A single interruption stays private. Its record must not
                # claim a public patch, so the outcome goes to the view.
                depth = report[angle]["occlusion"]
                public = depth.get("status")=="complete"
                def settle(used,status,reason=None):
                    outcome = dict(applied=used,fit_status=status)
                    if reason is not None:
                        outcome["fit_reason"] = reason
                    if public:
                        depth.update(outcome)
                    else:
                        report[angle].update({f"ordinary_{k}":v for k,v in outcome.items()})
                sel_source = (check.get("selection") or {}).get("source")
                gen_audit = check.get("generated_support") or {}
                if check["status"]=="fail":
                    settle(False,"uncertain",gen_audit.get("reason") or check.get("reason") or "Registered placement was refused")
                elif angle in patch_conflicts:
                    reason = gen_audit.get("reason") or f"Declared generated support overlaps {patch_conflicts[angle]} exposed skin pixels"
                    settle(False,"uncertain",reason)
                    notes.append(f"View {angle} fitting could not honor declared generated support: {reason}.")
                elif sel_source!="current drawing" or check.get("redrawn"):
                    reason = f"Fitting used {sel_source or 'replacement'} instead of the patched sheet drawing"
                    settle(False,"uncertain",reason)
                    check["generated_support"] = dict(gen_audit,status="uncertain",reason=reason)
                    check["status"] = "uncertain"
                    notes.append(f"View {angle} fitting could not honor declared generated support: {reason}.")
                elif gen_audit.get("status")=="pass":
                    settle(True,"verified")
            report[angle]["placement_audit"] = check
            if check["status"]=="fail":
                report[angle].setdefault("faults",[]).extend(item_mend.words(check))
                check["next"] = shlex.join(["python","tools/artpipe/item_draw.py",str(out.parents[1]),row["id"]])
            if report[angle].get("drawing") in (None,"absent","unchecked"):
                report[angle]["drawing"] = "crop"
            study[angle] = upright(placed,angle,row)
    for angle in tuple(study):
        spans = item_profile.mask_at(work/f"spans_{angle}.png")
        image = finished.get(angle)
        # A whole drawing has its own outline. Only the picture's cut can be left open.
        if (spans is None or image is None or spans.shape!=image.shape[:2] or not spans.any()
                or report[angle].get("detail_source")!="sheet"):
            continue
        fallback = {}
        image = continued_instead(fallback, image, spans, "Checked the covered span",
                                  observed=styles.get(angle))
        check = item_mend.check_spans(image, spans)
        report[angle]["span_check"] = check
        finished[angle] = image
        study[angle] = upright(image, angle, row)
        if fallback.get("faults"):
            report[angle].setdefault("faults", []).extend(fallback["faults"])
    for angle in tuple(study):
        image,style = finished.get(angle),styles.get(angle)
        if image is None or style is None or image.shape!=style.shape:
            continue
        image,check,tried = item_mend.mend(image,lambda i,s=style: item_mend.check_unpainted(i,s),
            [("continued the paint beside it over the white that the model left",("canvas",),lambda i,s=style: item_mend.paint_over(i,s))])
        if tried:
            report[angle]["canvas_check"] = check
            report[angle].setdefault("faults",[]).extend(item_mend.words(check))
            finished[angle] = image
            study[angle] = upright(image,angle,row)
    def ended(angle):
        """One view with its covered places closed. The views do not need each other and wait in the queue together."""
        image,style,data = finished[angle],styles.get(angle),report[angle]
        opened = from_opened(out,row,character,angle,data,image,style)
        if opened is None:
            short_ends(work,angle,data,image)
        return opened,finish_covered(work,row,character,angle,data,image if opened is None else opened,style)
    with ThreadPoolExecutor(4) as pool:
        ends = dict(zip(tuple(finished),pool.map(ended,tuple(finished))))
    for angle,image in tuple(finished.items()):
        opened,full = ends[angle]
        if opened is not None:
            whole_views.add(angle)
        if full is not image:
            finished[angle] = full
            study[angle] = upright(full,angle,row)
        if (covered:=report[angle].get("covered")) and covered.get("sure",1.)<.5:
            notes.append(f"View {angle}: {covered['pixels']} covered pixels have an outline only from the form of the piece (sure {covered['sure']}). "
                         "Compare it with the other views.")
        if (report[angle].get("covered") or {}).get("not_continued_pixels"):
            notes.append(f"View {angle}: an end of it goes on under what covers it and no picture shows how far. It ends in a short tuck.")
    if any(item_opened.told(row,angle) for angle in finished):
        figures = {a:f for a in finished if (f:=item_profile.mask_at(work/f"figure_{a}.png")) is not None}
        ends,same = item_opened.lengths({a:finished[a][...,3]>=128 for a in figures},figures)
        for angle in ends:
            report[angle]["lowest_edge"] = ends[angle]
        if not same:
            notes.append("It does not end at one height in every view: "+", ".join(f"{a} at {v:.0%}" for a,v in ends.items())+" of the figure.")
    if not study:
        # A small piece of evidence is still all there is to see of this layer.
        for angle,image in finished.items():
            count = int((image[...,3]>=128).sum())
            if count:
                study[angle] = upright(image,angle,row)
                report[angle].setdefault("faults",[]).append(f"only {count} pixels of it can be seen and the rest is not drawn")
                report[angle]["drawing"] = "crop"
    for angle,data in report.items():
        data.pop("_ways",None)
        if (data.get("drafts") or {}).get("look")==item_opened.UNSEEN:
            notes.append(f"View {angle}: not looked at. Look at {data['drafts']['sheet']} and name one of {', '.join(data['drafts']['names'])} "
                         f"in `take` of its row, as {{\"{angle}\":\"{data['drafts']['names'][0]}\"}}.")
        if data.get("faults"):
            notes.append(f"View {angle} is delivered with a fault. In it "+", and ".join(data["faults"])+".")
        else:
            data.pop("faults",None)
    write(work/"isolation.json",report)
    archive_missing_views(out,finished,study,report,previous_draw)
    for angle,image in finished.items():
        save(out/f"object_{angle}.png",image)
        drawn_here[f"object_{angle}.png"] = hashlib.sha256((out/f"object_{angle}.png").read_bytes()).hexdigest()
    write(own_results,drawn_here)
    if not study:
        raise EvidenceOnly(report)
    span = max(max(crop(image)[0].shape[:2]) for image in study.values())
    for angle,image in study.items():
        extent = max(crop(image)[0].shape[:2])
        save(out/dest/f"{angle}.png",square(image,max(610.,830*extent/span)))
    return notes,finished,study


def views(folder, out, row, character):
    if row.get("_isolate_marks"):
        isolated = isolated_frames(folder,out,row)
        if isolated is not None:
            notes,_,_ = save_isolated(out,row,character,isolated)
            return notes,1
    if item_profile.front_fitting(row):
        front = reference(folder,"000",row)
        save(out/"object_000.png",front)
        save(out/"_large/000.png",square(front,830))
        return [],1
    restored = restore_views(folder, out, row, character)
    if restored is not None:
        return restored
    angles = {"two": ("000", "180")}.get(
        row.get("views"), ("000", "180", "090", "270"))
    work = out / "_work"
    refs, raw, notes = {}, {}, []
    for k in angles:
        try:
            refs[k] = reference(folder, k, row)
        except ValueError:
            if k == "000":
                raise
            base = "090" if k == "270" else "000"
            refs[k] = refs[base][:, ::-1]
            notes.append(f"View {k} has no exposed area and uses {base} as reference.")
    rear_lining = row.get("_rear_lining")
    if rear_lining and "180" in angles:
        refs["180"] = inside_front(refs["000"], refs["180"])
        notes.append("The reverse shows the lining behind the ties. Leave the back open when fitting.")
    if footwear(row) and row.get("_fastener") == "laces" and set(angles) == set(ANGLES):
        images = laced_views(folder, work, row, character)
        originals = [work/"laced"/f"source_{k}.png" for k in ANGLES]
        return finish_footwear(folder, out, row, images, originals, notes, 2)
    best = None
    pending = set(angles)
    for attempt in range(4):
        if row.get("symmetric") and "090" in pending and "270" in angles:
            pending.add("270")
        for k in angles:
            if k not in pending:
                continue
            if k == "270" and row.get("symmetric"):
                if "090" in raw:
                    raw[k] = raw["090"][:, ::-1]
                continue
            source, words = refs[k], instruction(row)
            if k == "180" and rear_lining:
                words += f" Crossed straps over the plain inner face of the {row.get('material', '')} panel. No back panel or pockets."
            if attempt:
                words += " Match the reference contour exactly. Finish fine texture and tidy seams."
            if k != "000" and "000" not in raw:
                continue
            guide = dict(row, _front=raw["000"]) if k != "000" else row
            words += " Keep the same fine line thickness. Only features visible on the source."
            result = edit(work, guide, character, k, source, attempt, words)
            try:
                raw[k] = item_tone.match(cutout(result), crop(refs[k])[0])
            except ValueError as exc:
                if attempt == 3 and best is None:
                    raise ValueError(f"{k} has no usable drawing") from exc
                write(work / f"empty-{attempt}-{k}.json", dict(fault=str(exc)))
        if len(raw) < len(angles):
            pending = set(angles) - raw.keys()
            continue
        report, images = evaluate(work / f"round-{attempt+1}", raw, refs, row, angles)
        score = (len(report["faults"]), sum(report["outline"].values()))
        if best is None or score < best[0]:
            best = score, report, images, raw.copy(), attempt + 1
        if report["ok"]:
            break
        raw = best[3].copy()
        pending = retry_views(best[1]["faults"], angles)
    _, report, images, _, chosen = best
    dest = "_straight" if row.get("form") == "limb" else "_large"
    if footwear(row) and row.get("_low_foot_opening") and set(images) == set(ANGLES):
        clean = shoe_edges(images)
        if clean is images:
            notes.append("No separate ribbed layer could be measured above the opening.")
        images = clean
        originals = [work / f"round-{chosen}" / f"source_{k}.png" for k in ANGLES]
        return finish_footwear(folder, out, row, images, originals, notes, chosen)
    placements = {}
    for k in ANGLES:
        if k in images and not row.get("pair"):
            placed = place(images[k], refs[k])
            if dest == "_large":
                keep_visible(folder, k, refs[k], images[k], placed)
        else:
            placed = placed_reference(folder, k, row, refs)
        placements[k] = placed
    notes += validate_candidate(out, placements, row)
    for k, placed in placements.items():
        save(out / f"object_{k}.png", placed)
    for k, frame in images.items():
        save(out / dest / f"{k}.png", frame)
    return notes + report["faults"], chosen


def swatch(image):
    """Find the broadest visible patch without sampling the ground."""
    m = (image[:, :, 3] >= 128).astype('uint8')
    dist = cv.distanceTransform(np.pad(m, 1), cv.DIST_L2, 5)[1:-1, 1:-1]
    y, x = np.unravel_index(dist.argmax(), m.shape)
    r = int(.65 * dist[y, x])
    return image[y-r:y+r+1, x-r:x+r+1, :3]


def hardware(image):
    """Isolate neutral metal if an edit kept coloured leather through a fitting."""
    bgr = image[:, :, :3]
    visible = (image[:, :, 3] > 127) & (bgr.min(2) < 242)
    chroma = np.ptp(bgr, axis=2) / np.maximum(bgr.max(2), 1)
    metal = visible & (chroma < .19) & (bgr.max(2) > 40)
    if metal.sum() < .05 * visible.sum() or (visible & (chroma > .32)).sum() < .15 * visible.sum():
        return image
    r = max(1, round(min(visible.shape)*.012))
    disk = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2*r+1, 2*r+1))
    mask = cv.morphologyEx(metal.astype('uint8'), cv.MORPH_OPEN, disk)
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, disk)
    count, labels, stats, _ = cv.connectedComponentsWithStats(mask)
    candidates = [i for i in range(1, count) if stats[i, 4] >= .08*metal.sum()]
    if not candidates:
        return image
    keep = np.isin(labels, candidates).astype('uint8')
    if cv.boundingRect(keep)[3] < image.shape[0]*.55:
        return image
    near = cv.dilate(keep, disk, iterations=2) > 0
    rim = near & (image[:, :, 3] > 127) & ((chroma < .24) | (bgr.max(2) < 55))
    rim = cv.morphologyEx(rim.astype('uint8'), cv.MORPH_OPEN, np.ones((3, 3), np.uint8))
    item = image.copy()
    item[:, :, 3] = 255 * ((keep > 0) | rim).astype('uint8')
    return crop(item)[0]


def edge_guide(front):
    """Estimate a round fitting's edge from the median visible rim width."""
    mask = (front[:, :, 3] >= 128).astype("uint8")
    h = len(mask)
    runs = []
    for row in mask[h//3:2*h//3]:
        ends = np.flatnonzero(np.diff(np.r_[0, row, 0]))
        if len(ends) >= 4:
            runs.extend((ends[1]-ends[0], ends[-1]-ends[-2]))
    depth = int(np.clip(np.median(runs) if runs else .09*h, .04*h, .22*h))
    # Colour the rounded edge with actual light and dark samples from the rim.
    u = np.linspace(-1, 1, depth)
    light = 1 - np.abs(u+.2)/1.2
    ramp = np.percentile(front[mask > 0, :3], 5+90*light, axis=0)
    guide = np.full((h, depth, 4), 255, np.uint8)
    guide[:, :, :3] = ramp
    return guide


def front_fitting(out,row,sheet):
    if sheet is None or row.get("fitting") is False:
        return None
    directory = item_profile.labels(out,"000")
    explicit = None
    for name in ("buckle","ring","fitting",row["id"]+"_buckle"):
        mark = item_profile.mask_at(directory/f"{name}.png")
        if mark is not None:
            explicit = mark if explicit is None else explicit|mark
    try:
        widths = (sheet[...,3]>=128).sum(0)
        if not widths.any():
            return None
        measured = item_detail.measured_fitting(sheet,explicit,float(np.median(widths[widths>0])))
        established = read_layer_view(out/"fitting_000.png")
        if measured is not None and established is not None:
            from item_band import holes
            if holes(crop(measured)[0]) < holes(crop(established)[0]):
                return None
        return measured
    except ValueError:
        return None


def band(out, row, character, refs):
    import item_band

    front = refs["000"]
    if not item_band.write_strip(out, row, out):
        try:
            tile, _ = item_band.strip(front)
        except ValueError:
            sample,_ = item_detail.leather_sample(front)
            scale = 128./len(sample)
            patch = cv.resize(sample,(round(sample.shape[1]*scale),128),interpolation=cv.INTER_LINEAR)
            tile = item_detail.repeat_grain(patch,2048)
        save(out / "strip.png", cv.copyMakeBorder(cv.cvtColor(tile, cv.COLOR_BGR2BGRA),
             4, 4, 4, 4, cv.BORDER_CONSTANT))
    if row.get("fitting") is False:
        return [], 1
    observed = front_fitting(out,row,read_layer_view(out/"_work/style_000.png"))
    if observed is None:
        if (out/"fitting_000.png").is_file():
            return ["Kept the established front fitting."],1
        return ["No whole fitting could be measured on the dressed front."],1
    frame = crop(observed)[0]
    save(out/"fitting_000.png",square(frame,830))
    save(out/"fitting_090.png",square(edge_guide(frame),830))
    return [],1


def stubble(sheet, label, material):
    """Keep the labelled upper lip even when short whiskers show skin."""
    from item_beard import components
    mask = components(label, .03)
    x, y, w, h = cv.boundingRect(mask.astype("uint8"))
    r = max(2, round(.12*h))
    rect = np.s_[max(0, y-r):y+h+r, max(0, x-r):x+w+r]
    keep = mask[rect]
    pixels = sheet[rect].astype(float)
    luma = pixels.mean(2)
    ring = cv.dilate(keep.astype("uint8"), np.ones((r, r), np.uint8)).astype(bool) & ~keep
    warmth = pixels[:, :, 2]-pixels[:, :, 0]
    skin = ring & (warmth > 15)
    # Only whiskers distinctly cooler than adjacent skin determine colour.
    limit = np.median(warmth[skin])*.42 if skin.any() else 20
    silver = any(word in material for word in ("grey", "gray", "silver", "white"))
    if silver:
        limit = min(limit, 13)
    hair = keep & (warmth < limit)
    if not hair.any():
        hair = keep & (warmth <= np.percentile(warmth[keep], 10))
    colour = np.median((pixels-luma[..., None])[hair], axis=0)
    if silver:
        colour = np.clip(colour, -2, 2)
    # Bleed strand lightness into skin gaps, retaining darker moustache
    # detail without sampling the colour of the lips.
    field = cv.GaussianBlur(hair.astype(float), (0, 0), r*.5)
    local = cv.GaussianBlur(luma*hair, (0, 0), r*.5)/np.maximum(field, .001)
    local[field < .005] = np.median(luma[hair])
    fine = luma-cv.GaussianBlur(luma, (0, 0), 1.5)
    light = np.where(hair, luma, local + np.clip(fine, -40, 40))
    if silver:
        # Match the lit whiskers of each cheek without making skin the
        # reference, and preserve the shadow along the upper lip.
        light += np.percentile(luma[hair], 70)-np.median(light[keep])
    output = np.zeros((*label.shape, 4), np.uint8)
    output[rect][keep, :3] = np.clip(light[keep, None]+colour, 0, 255)
    output[rect][keep, 3] = 255
    return output


def registered_hair(folder, row, angle, fallback):
    """Keep the original temple colour. Close facial hair cannot extend
    past the registered jaw, even if the peeled skin changed shape.
    """
    label = item_profile.mask_at(item_profile.labels(folder, angle)/f"{row['id']}.png")
    sheet = item_profile.sheet(folder, angle)
    if label is None or sheet is None or not label.any():
        return fallback
    if sheet.shape[:2] != label.shape or fallback.shape[:2] != label.shape:
        raise ValueError(f"{angle} hair does not share the sheet camera")
    if row["form"] == "close":
        return stubble(sheet, label, row.get("material", "").lower())
    label = item_profile.hair_edge(sheet, label)
    # On grey hair the pink fringe in a soft label is skin. Preserve
    # strand luminance, taking chroma only from the neutral strands.
    if any(word in row.get("material", "").lower() for word in ("grey", "gray", "silver")):
        region = sheet[label]
        neutral = np.ptp(region, axis=1) <= 18
        if neutral.mean() > .25:
            grey = cv.cvtColor(region[:, None], cv.COLOR_BGR2GRAY).astype(float)
            offset = np.median((region-grey)[neutral], axis=0)
            region[~neutral] = np.clip(grey[~neutral]+offset, 0, 255)
            sheet[label] = region
    # Keep completed locks behind the head, but never colour the
    # labelled grey fringe with the dominant colour of the crown.
    out = fallback.copy()
    distance = cv.distanceTransform((~label).astype("uint8"), cv.DIST_L2, 5)
    if (distance[out[:, :, 3] > 127] > max(3, .004*len(out))).sum() > .02*label.sum():
        out[:] = 0
    out[~label & (distance <= max(3, .004*len(out)))] = 0
    out[label, :3] = sheet[label]
    out[label, 3] = 255
    return out


def unify_stubble(refs):
    """One lead tone, shared by both profiles and the front."""
    front = refs["000"]
    target = np.median(front[front[:, :, 3] > 127, :3], axis=0)
    for k in ("090", "270"):
        image = refs[k]
        keep = image[:, :, 3] > 127
        if keep.any():
            delta = target-np.median(image[keep, :3], axis=0)
            image[keep, :3] = np.clip(image[keep, :3]+delta, 0, 255)


def surface(folder, out, row, character):
    if row.get("_isolate_marks"):
        isolated = isolated_frames(folder,out,row)
        if isolated is not None:
            notes,frames,study = save_isolated(out,row,character,isolated)
            form = row["form"]
            chosen = 1
            if row.get("kind")=="hair":
                if form=="close":
                    for angle,image in frames.items():
                        if angle!="180":
                            save(out/f"outline_{angle}.png",image)
                    save(out/"sample.png",swatch(next(iter(study.values()))))
                return notes,chosen
            if form=="band":
                if "000" in frames:
                    extra,chosen = band(out,row,character,frames)
                    notes += extra
                else:
                    import item_band
                    tile,_ = item_band.strip(study.get("000",next(iter(study.values()))))
                    save(out/"strip.png",tile)
                    notes.append("No measured front view for the rigid fitting.")
            elif form=="close":
                save(out/"sample.png",swatch(next(iter(study.values()))))
                if row.get("_hand_cover"):
                    for angle,name in (("090","back"),("270","palm")):
                        if angle in study:
                            frame = square(upright(study[angle],angle,dict(row,pair=True)),824)
                            save(out/f"{name}.png",frame)
                            frame[:,:,:3] = 255
                            save(out/f"outline_{name}.png",frame)
            return notes,chosen
    refs, notes = {}, []
    for k in ANGLES:
        try:
            refs[k] = reference(folder, k, dict(row, pair=False))
        except ValueError:
            notes.append(f"View {k} has no exposed sample.")
    if "000" not in refs:
        raise ValueError("000 needs a visible sample")
    form = row["form"]
    for k in ANGLES:
        if k not in refs and (form != "close" or row["kind"] != "hair" or k != "180"):
            refs[k] = placed_reference(folder, k, row, refs)
    if row["kind"] == "hair":
        from item_beard import main_piece
        for k, image in refs.items():
            if form != "close" or k != "180":
                refs[k] = registered_hair(folder, row, k, image)
            if form == "hair":
                refs[k] = main_piece(refs[k], item_profile.mask_at(item_profile.labels(folder, k)/f"{row['id']}.png"))
        if form == "close":
            unify_stubble(refs)
    for k, image in refs.items():
        if form == "close" and row["kind"] == "hair":
            if k != "180":
                save(out / f"outline_{k}.png", image)
        else:
            save(out / f"object_{k}.png", image)
    if form == "band":
        findings, chosen = band(out, row, character, refs)
        return notes + findings, chosen
    elif form == "close":
        save(out / "sample.png", swatch(refs["000"]))
        if row.get("_hand_cover") and row["kind"] != "hair":
            for k, face in (("090", "back"), ("270", "palm")):
                src = refs.get(k, refs["000"])
                img = edit(out / "_work", row, character, k, src, 0,
                           f"Single left hand covering, {face} facing viewer, wrist opening at top, fingers down.")
                frame = square(item_tone.match(cutout(img), crop(src)[0]), 824)
                save(out / f"{face}.png", frame)
                frame[:, :, :3] = 255
                save(out / f"outline_{face}.png", frame)
    # Hair cap, locks, band lines and placement are measured next by layer_marks.
    return notes, 1


def beard(folder, out, row, character):
    from item_beard import extract, main_piece, pale_edge, repair, texture

    pieces = {}
    notes = []
    for k in ("000", "090", "270"):
        path = folder / f"seen_{k}.png"
        if not path.exists():
            raise ValueError(f"{k} needs the visible cheek and chin")
        before = row["_before"]
        state = (folder.parent / before / f"without_{k}.png" if before != "_work/00-dressed"
                 else folder.parents[1] / "1-sheet" / f"view_{k}.png")
        sheet = cv.imread(str(state)) if state.exists() else None
        try:
            pieces[k] = extract(cv.imread(str(path), -1), sheet)
        except ValueError as exc:
            raise ValueError(f"{k} {exc}") from exc
        # A sideburn runs into the hair, whose label often takes it.
        named = [m for p in (row["id"], *row.get("_hair", ())) if (m := item_profile.mask_at(item_profile.labels(folder, k)/f"{p}.png")) is not None]
        pieces[k] = main_piece(pale_edge(pieces[k]), np.any(named, axis=0) if named else None)
    repair(pieces)
    span = max(max(crop(v)[0].shape[:2]) for v in pieces.values())
    for k, piece in pieces.items():
        # Preserve the sheet alpha and colour. Only fine strand contrast
        # from the enlargement may enter the interior of the beard.
        size = round(860*max(crop(piece)[0].shape[:2])/span)
        guide = square(piece, size)
        words = ("Just the facial hair, short individual strands in their original direction. "
                 "White empty opening between moustache and chin. Preserve the exact cheek "
                 "outline and under-chin curve. No face, lips, neck, skin or clothes.")
        drawn = edit(out / "_work", dict(row, note=""), character, k, guide, 0, words)
        guide, used = texture(guide, drawn)
        if not used:
            notes.append(f"View {k} edit left the outline. Kept the sheet strands.")
        save(out / "_large" / f"{k}.png", guide)
        save(out / f"object_{k}.png", piece)
        outline = piece.copy()
        outline[:, :, :3] = 255
        save(out / f"outline_{k}.png", outline)
    save(out / "sample.png", swatch(pieces["000"]))
    return notes, 1


def draw(root, key):
    if not key or Path(key).name != key or key in (".", ".."):
        raise ValueError("Invalid layer id")
    character = json.loads((root / "character.json").read_text())
    rows = {r["id"]: r for r in character["layers"]}
    row = rows[key]
    form = row.get("form", "object")
    if form not in ("object", "limb", "hair", "close", "band", "beard"):
        raise ValueError(f"Unknown form {form}")
    out = root / "2-layers" / key
    for directory in sorted((root/"2-layers").glob("*/labels/*"))+sorted((root/"2-layers/_work").glob("*/labels/*")):
        item_profile.settle_marks(directory, rows)
    source = row.get("with") or key
    if source not in rows or Path(source).name != source or source in (".", ".."):
        raise ValueError("Invalid parent layer")
    folder = out.parent / source
    order = [name for name in rows if not rows[name].get("with")]
    if source not in order:
        raise ValueError("Attached items need a directly peeled parent")
    index = order.index(source)
    before = order[index - 1] if index else "_work/00-dressed"
    if index and (Path(before).name != before or before in ("", ".", "..")):
        raise ValueError("Invalid previous layer")
    wanted = before
    # The innermost things are never taken off: the last picture that was made shows them best.
    before = next((name for name in reversed(order[:index]) if (out.parent/name/"labels").is_dir()),
                  before if index and (out.parent/before).is_dir() else "_work/00-dressed")
    outer = list(dict.fromkeys(part for name in order[:index]
                               for part in (name,*rows[name].get("take_off",{}).get("parts",{})) if part!=key))
    row = dict(row,_before=before,**({"_before_missing":wanted} if wanted!=before else {}),_layers=list(rows),_near=outer,
               _bands=[name for name,r in rows.items() if r.get("form")=="band"],
               _attached=[name for name,r in rows.items() if r.get("with")==key],
               _palette={name:r["colour"] for name,r in rows.items() if r.get("colour")})
    row["_earlier_states"] = {name:order[i-1] if i else "_work/00-dressed" for i,name in enumerate(order)}
    row["_foot_competitors"] = [name for name,spec in rows.items() if name!=key and spec.get("form")=="limb"]
    row.update(item_profile.construction(folder,row))
    row["_arm_layers"] = []
    row["_covered_by_foot"] = False
    for name,peer in rows.items():
        if name==key or peer.get("form") not in ("limb","close","band"):
            continue
        traits = item_profile.construction(folder.parent/name,dict(peer,_foot_competitors=row["_foot_competitors"]))
        if traits["_arm_cover"]:
            row["_arm_layers"].append(name)
        if traits["_hand_cover"]:
            row.setdefault("_hand_layers",[]).append(name)
        supported = key in peer["over"] if isinstance(peer.get("over"),list) else name in order[index+1:]
        if supported and traits["_encloses_foot"]:
            row["_covered_by_foot"] = True
    owner = {f"{part}.png" for part in (key,*row.get("take_off",{}).get("parts",{}))}
    row["_isolate_marks"] = any(path.name in owner for k in ANGLES for path in item_isolate.paths(folder,row,k))
    if row["_isolate_marks"]:
        row["_part_owners"] = item_order.part_owners(rows)
    mark_materials = (row.get("kind") == "hard" or form in ("limb", "band"))
    wrap = row.get("kind") == "cloth" or form == "band"
    if item_profile.legs(row) or row.get("_rear_lining") or footwear(row):
        row["_complete"] = 9 if row.get("_rear_lining") else 7 if row.get("_low_foot_opening") else 6
    if form == "object" and row.get("kind") == "cloth":
        row["_panel_version"] = 6 if item_profile.neck_band(row) else 3
        row["_outer"] = [name for name in order[:index] if rows[name].get("form", "object") == "object"]
    if item_profile.legs(row):
        row.setdefault("under", order[index+1:])
        row["_waist"] = 1
    if footwear(row):
        row["_footwear"] = 7
    ask = form in ("object", "limb", "band") and not row["_isolate_marks"]
    if ask:
        try:
            value = fastening(folder, row, out/"_work")
            if value:
                row["_fastener"] = value
        except (RuntimeError, ValueError, OSError):
            pass
    material_check = material_note = None
    if row.get("material") and not row["_isolate_marks"]:
        try:
            evidence = item_materials.observe(folder, row, out/"_work")
            material_check = item_materials.assessment(row, evidence)
            if material_check is None:
                material_note = "answer outside the material list"
        except TimeoutError:
            material_note = "vision request timed out"
        except (RuntimeError, ValueError, OSError) as exc:
            material_note = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
    record = out / "_work" / "draw.json"
    state = hashlib.sha256(json.dumps(["sheet-65" if mark_materials else "sheet-65-surface", row, character["seed"], character.get("style")],
                                      sort_keys=True).encode())
    if row["_isolate_marks"]:
        state.update(b"single-detail-source-49")
        for k in ANGLES:
            own = out/f"own_{k}.png"
            if own.is_file():
                state.update(own.read_bytes())
            for take in sorted((out/"_takes"/k).glob("*.png")):
                state.update(take.name.encode()+take.read_bytes())
            for path in item_isolate.paths(folder,row,k):
                state.update(str(path.relative_to(folder.parent)).encode()+path.read_bytes())
            sheet = item_profile.sheet_path(folder,k)
            if sheet.is_file():
                state.update(str(sheet.relative_to(root)).encode()+sheet.read_bytes())
            prior = folder.parent/before/f"without_{k}.png"
            if prior.is_file():
                state.update(prior.read_bytes())
            for name,path in row["_earlier_states"].items():
                mark = folder.parent/path/"labels"/k/f"{name}.png"
                if mark.is_file():
                    state.update(str(mark.relative_to(folder.parent)).encode()+mark.read_bytes())
    for kind in ("seen", "removed", "covered", "without"):
        for k in ANGLES:
            path = folder / f"{kind}_{k}.png"
            if path.exists():
                state.update(path.name.encode() + path.read_bytes())
    for k in ANGLES:
        if row.get("_panel_version") == 6:
            hair = item_profile.labels(folder,k)/"hair.png"
            if hair.exists():
                state.update(hair.read_bytes())
        for part in (key, "hand", "forearm"):
            label = part_mask(folder, row, k, part)
            if label.exists():
                state.update(label.read_bytes())
    if form == "object":
        for k in ANGLES:
            view = root/"1-sheet"/f"view_{k}.png"
            if view.exists():
                state.update(view.read_bytes())
            if row.get("_rear_lining") and k == "180":
                for part in row.get("take_off",{}).get("parts",()):
                    restraint = item_profile.labels(folder,k)/f"{part}.png"
                    if restraint.is_file():
                        state.update(restraint.read_bytes())
            for outer in row.get("_outer", ()):
                path = item_restore.overhang(folder, outer, k)
                if path.exists():
                    state.update(path.read_bytes())
            for label in item_restore.label_files(folder, row, k):
                state.update(str(label.relative_to(folder.parent)).encode() + label.read_bytes())
    if row.get("kind") == "hair" and form in ("hair", "close"):
        state.update(b"registered-hair-4")
        for k in ANGLES:
            label = item_profile.labels(folder, k)/f"{key}.png"
            if label.is_file():
                state.update(label.read_bytes())
                sheet = item_profile.sheet(folder, k)
                if sheet is not None:
                    state.update(sheet.tobytes())
    if form == "beard":
        state.update(b"main-piece-2")
        row["_hair"] = [name for name in rows if name != key and rows[name].get("kind") == "hair"]
        for k in ("000", "090", "270"):
            for name in (key, *row["_hair"]):
                label = item_profile.labels(folder, k)/f"{name}.png"
                if label.is_file():
                    state.update(label.read_bytes())
            path = (folder.parent / before / f"without_{k}.png" if index else
                    root / "1-sheet" / f"view_{k}.png")
            if path.exists():
                state.update(path.read_bytes())
    if form == "band":
        state.update(b"sheet-strip-9")
        for k in ANGLES:
            sheet = root/"1-sheet"/f"view_{k}.png"
            if sheet.exists():
                state.update(sheet.read_bytes())
            directory = item_profile.labels(folder, k)
            for label in sorted(directory.glob("*.png")):
                state.update(label.name.encode()+label.read_bytes())
    marks = hashlib.sha256(json.dumps(["wrap-3", list(rows)]).encode())
    state.update(json.dumps(["material-4", material_check, material_note], sort_keys=True).encode())
    if wrap:
        for angle in ANGLES:
            for path in item_wrap_marks.inputs(out, row, angle):
                marks.update(str(path.relative_to(out.parent)).encode() + path.read_bytes())
        if row["_isolate_marks"] and row["kind"]=="cloth" and form=="object":
            state.update(marks.digest())
    if record.exists():
        prev = json.loads(record.read_text())
        reusable = prev["input"]==state.hexdigest() and not prev["result"].get("draft_views")
        if reusable and wrap:
            # A change in the fitting labels alone needs no new drawing.
            old = prev.get("wrap_files", [])
            files = {p: digest for p, digest in prev["outputs"].items() if p not in old}
            if (prev.get("wrap") != marks.hexdigest() or any(
                    not (out / p).is_file() for p in old)) and all(
                    (out/p).is_file() and hashlib.sha256((out/p).read_bytes()).hexdigest() == digest
                    for p, digest in files.items()):
                names = item_wrap_marks.write(out, dict(row, _layers=list(rows)))
                files.update({p: hashlib.sha256((out/p).read_bytes()).hexdigest() for p in names})
                prev.update(wrap=marks.hexdigest(), wrap_files=names, outputs=files)
                prev["result"]["files"] = sorted(files)
                write(record, prev)
                return prev["result"]
        if reusable and all(
                (out / p).is_file() and hashlib.sha256((out / p).read_bytes()).hexdigest() == digest
                for p, digest in prev["outputs"].items()):
            return prev["result"]
    function = {"object": views, "limb": views, "beard": beard}.get(form, surface)
    notes, chosen = function(folder, out, row, character)
    notes.extend(character.get("_models", ()))
    if row.get("kind") != "hair" and not row["_isolate_marks"]:
        notes.extend(item_ground.clear_files(
            out, lambda k: item_profile.sheet(folder, k), lambda k: item_profile.mask_at(item_profile.labels(folder, k)/f"{row['id']}.png"),
            bool(METAL.search(row.get("material") or ""))))
    if ask and not row.get("_fastener") and (footwear(row) or (item_profile.labels(folder,"000")/f"{key}.png").exists()):
        notes.append("No front fastener answer available. Used the measured drawing alone.")
    for k in ANGLES:
        if form == "beard" and k == "180":
            continue
        # A view can be well drawn but rest on an unsupported removal.
        seen, after = folder / f"seen_{k}.png", folder / f"without_{k}.png"
        if seen.exists() and after.exists():
            cut = cv.imread(str(seen), -1)
            removed = cv.imread(str(after))
            if cut is None or removed is None or cut.shape[:2] != removed.shape[:2]:
                raise ValueError(f"{k} removal and cut-out must share the sheet camera")
            mask = cut[:, :, 3] >= 128
            if mask.any() and (cv.absdiff(cut[:, :, :3], removed).max(2)[mask] > 16).mean() < .25:
                notes.append(f"View {k} has little change under the removal mask.")
    if (folder/"seen_000.png").exists() or (out/"object_000.png").exists():
        checked = item_review.sheet_review(out, row, folder, folder.parent/before)
        write(out/"_work"/"sheet-review.json", checked)
        notes.extend("Sheet " + fault for fault in checked["faults"])
        for angle, info in checked["widths"].items():
            if info["status"] == "not measured" and item_profile.labels(out, angle).is_dir():
                notes.append(f"View {angle} width not measured. {info['reason']}.")
    files = {str(f.relative_to(out)): hashlib.sha256(f.read_bytes()).hexdigest()
             for pat in ("object_*.png", "_straight/???.png", "_large/???.png", "strip.png",
                         "fitting_*.png", "back.png", "palm.png", "outline_*.png", "sample.png")
             for f in out.glob(pat)}
    if item_profile.front_fitting(row):
        for angle in ANGLES[1:]:
            for file in (f"object_{angle}.png",f"_large/{angle}.png",f"_straight/{angle}.png"):
                files.pop(file,None)
    if mark_materials and (out/"object_000.png").exists():
        for name in item_materials.write_marks(out, row):
            files[name] = hashlib.sha256((out/name).read_bytes()).hexdigest()
    names = item_wrap_marks.write(out, dict(row, _layers=list(rows))) if wrap else []
    for name in names:
        files[name] = hashlib.sha256((out/name).read_bytes()).hexdigest()
    if form == "beard":
        files = {p: digest for p, digest in files.items() if not p.endswith("180.png")}
    result = dict(ok=True, files=sorted(files), open=notes)
    if material_note:
        notes.append(f"Material check unavailable for {key} because of {material_note}.")
    if material_check is not None:
        result["material_check"] = material_check
        if material_check["disagreement"]:
            notes.append(f"Material disagreement. Kept {row['material']}, front suggests {material_check['observed']}.")
    if row.get("placed"):
        result["placed"] = row["placed"]
    if row.get("_faults"):
        result["faults"] = {"all":row["_faults"]}
    audit = out/"_work"/"isolation.json"
    if row["_isolate_marks"] and audit.is_file():
        result["view_evidence"] = json.loads(audit.read_text())
        result["orders"] = {a:v["orders"] for a,v in result["view_evidence"].items() if v.get("orders")}
        crossings, assets = item_occlusion.exports(result["view_evidence"])
        if crossings:
            result["occlusion"] = crossings
            for file in assets:
                files[file] = hashlib.sha256((out/file).read_bytes()).hexdigest()
        result["finished_views"] = [k for k,v in result["view_evidence"].items()
                                    if v.get("drawing") in {"crop","continued","masked edit","redrawn","own","joined"}]
        wrong = {k:v["faults"] for k,v in result["view_evidence"].items() if v.get("faults")}
        if wrong:
            result["faults"] = wrong
        result["draft_views"] = {k:v["draft"] for k,v in result["view_evidence"].items() if v.get("draft")}
        for file in result["draft_views"].values():
            files[file] = hashlib.sha256((out/file).read_bytes()).hexdigest()
        for angle,view in result["view_evidence"].items():
            if view.get("drawing") in {"absent","evidence only","texture refused","placement refused"}:
                files.pop(f"_large/{angle}.png",None)
                files.pop(f"_straight/{angle}.png",None)
            unplaced = view.get("status")=="unseen" and view.get("placement")!="registered mask"
            if unplaced or view.get("drawing")=="absent":
                files.pop(f"object_{angle}.png",None)
        result["files"] = sorted(files)
    write(record, dict(input=state.hexdigest(), outputs=files, round=chosen, result=result,
                       wrap=marks.hexdigest(), wrap_files=names))
    return result


if __name__ == "__main__":
    import argparse
    from contextlib import nullcontext

    import item_stage
    from render_lock import file_lock

    cv.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("id")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--peel-root",type=Path,help="Stage registered inputs from a released peel")
    mode.add_argument("--paint-to",type=Path,help="Finish approved isolated drawings for paint in a separate root")
    parser.add_argument("--collar-shadow",action="store_true",
                        help="With --paint-to, soften only the registered collar shadow")
    args = parser.parse_args()
    from owned_paths import check_tree, component, unlinked
    component(args.id)
    unlinked(args.root)
    check_tree(args.root / "2-layers")
    if args.collar_shadow and args.paint_to is None:
        parser.error("--collar-shadow requires --paint-to")
    try:
        if args.paint_to is not None:
            import item_albedo

            print(json.dumps(item_albedo.prepare(args.root,args.id,args.paint_to,collar_shadow=args.collar_shadow)))
            sys.exit(0)
        lock = (file_lock(args.root/"2-layers/_work/released-input.lock",track=False)
                if args.peel_root is not None else nullcontext())
        with lock:
            staging = item_stage.stage(args.root,args.peel_root) if args.peel_root is not None else None
            result = draw(args.root,args.id)
        if staging is not None:
            result["staging"] = {"source":staging["source"],"staged":staging["staged"]}
        print(json.dumps(result))
    except EvidenceOnly as exc:
        print(json.dumps(exc.answer(args.id)))
        sys.exit(1)
    except (ValueError, OSError, KeyError, cv.error) as exc:
        print(json.dumps(dict(ok=False, why=f"{args.id}: {exc}")))
        sys.exit(1)
