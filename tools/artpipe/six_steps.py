"""The six steps of a character folder: names, required files and one pass, retry or stop per step.

A folder holds character.json and 1-sheet, 2-layers, 3-base, 4-model, 5-rig, 6-objects. Each step writes only its own
folder and its step.json; this module alone gathers them into character.json. docs/artpipe/SIX-STEPS.md is the guide.
"""
from datetime import datetime, timezone
from pathlib import Path
import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import threading
import time

STEPS = ("1-sheet", "2-layers", "3-base", "4-model", "5-rig", "6-objects")
ANGLES = ("000", "090", "180", "270")
TURN = ("000", "045", "090", "135", "180", "225", "270", "315")
SIZE = (832, 1216)
TRIES = 3                 # after this many failed tries a step stops and asks a person
MOVED, LENS = 25, .03     # pixels and share: so far step 4 may correct the camera of any view
APART, UNEVEN = 6, 20     # pixels: middle rows of the sheet's sides from each other; the room above the crown at a side from that at the front
HIGH = 25                 # more room than this above the crown at the front is only noted: a hat, high hair or a wrong lens
FAR, WIDE = 45, .06       # and so far when the outline of that view then fits like the others
STILL = 2                 # pixels: a repaired picture whose outline moved no more leaves the later steps valid
OVERLAP, AIM = .90, .94             # of the model's outline and the drawn one, in every view alike. AIM is what every view should reach: below it the view is named for a look
BARE = 2                  # times the head's width: skin that hangs together with the head and is wider shows bare shoulders
CROWN = .02               # metres; the crown of one figure lies at one height in all views
STRIDE = .28      # feet from heel to toe in a side view, as a share of the height: level feet measure up to .25, even under a cloak
KINDS = ("cloth", "hard", "hair")
# A body of its own; a limb goes through it; skin-tight, built from the body's surface; a strip laid round the figure;
# hair as a cap on the head with locks on it.
FORMS = ("object", "limb", "close", "band", "hair", "beard")
LAID = {"arm_left", "arm_right", "waist", "wrist", "thigh", "knee", "ankle", "back"}      # openings of cloth that lies on trunk or limbs; what opens at the neck without one of these hangs from there
VIEWS = ("four", "two", "flat")      # all sides; front and back; front of a flat thing
POSES = ("rest", "arms_up", "squat", "walk", "fist", "mouth_open", "blink")
FINGERS = [f"{f}{j}" for f, js in (("Thumb", ("Metacarpal", "Proximal", "Distal")),
                                 *((n, ("Proximal", "Intermediate", "Distal")) for n in ("Index", "Middle", "Ring", "Little"))) for j in js]
BONES = ["hips", "spine", "chest", "neck", "head", "jaw", "leftEye", "rightEye"] + [
    s + b for s in ("left", "right") for b in ("Shoulder", "UpperArm", "LowerArm", "Hand", "UpperLeg", "LowerLeg", "Foot", "Toes", *FINGERS)]
SHAPES = ("blinkLeft", "blinkRight", "browUp", "browDown", "aa", "ih", "ou", "ee", "oh")
VIEW = ("focal_pixels", "axis_column", "middle_row", "turn", "tilt_down_degrees")
PIECES = ("skin", "eye_l", "eye_r", "teeth_up", "teeth_low", "tongue")      # only the skin must be one closed surface
NAME = re.compile(r"[a-z][a-z0-9_]*")


def made():
    """The steps that this release makes: with 3D held a character ends with its layers and its plain figure."""
    import held
    return STEPS if held.on() else STEPS[:held.STEPS]


class Fault(ValueError):
    """What is wrong, and whether trying again can mend it."""

    def __init__(self, reason, verdict="retry", need="make"):
        super().__init__(reason)
        self.verdict, self.need = verdict, need      # need: make the step, stamp files that lie there, or look at pictures


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise Fault(f"{Path(path).parent.name}/{Path(path).name} is missing") from None
    except ValueError as e:
        raise Fault(f"{Path(path).parent.name}/{Path(path).name} is not valid JSON: {e}") from None
    if not isinstance(value, dict):
        raise Fault(f"{Path(path).name} must hold one JSON object")
    return value


def write(path, value):
    path = Path(path)
    from owned_paths import atomic_text
    atomic_text(path, json.dumps(value, indent=1, ensure_ascii=False) + "\n")


def files(folder):
    """Every delivered file of one step. Notes, trials and older versions belong in folders whose name starts with _."""
    return {p.relative_to(folder).as_posix(): digest(p) for p in sorted(folder.rglob("*"))
            if p.is_file() and p.name not in ("step.json", "review.json", "cost.jsonl", "look.jpg") and not p.name.endswith(".part")
            and not any(part.startswith("_") for part in p.relative_to(folder).parts)}


def stamp(root, step, tries=None, **own):
    """Write step.json: call it last, when every file of the step lies in its place."""
    folder, old = Path(root) / step, {}
    if (folder / "step.json").exists():
        old = read(folder / "step.json")
    before = Path(root) / STEPS[STEPS.index(step) - 1] if step != STEPS[0] else None
    source = files(before) if before else {}
    tries = tries or (old.get("tries", 0) + 1 if old.get("from", {}) == source else 1)      # new input, new count
    if step == "2-layers" and any(row.get("neckline") == "auto" for row in own.get("layers", [])):
        from neckline import measured_row
        try:
            own["layers"] = [measured_row(folder, row) if row.get("neckline") == "auto" else row for row in own["layers"]]
        except (KeyError, OSError, ValueError) as exc:
            raise Fault(f"Cannot measure neckline: {exc}") from exc
    if step == STEPS[-1]:
        own.setdefault("seen", seen(Path(root)))
    write(folder / "step.json", {**own, "schema": "artpipe.six/1", "step": step, "made": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                 "tries": tries, "from": source, "files": files(folder)})
    own = read(folder / "step.json")
    if step == "4-model" and (folder / "render_000.png").exists():
        try:
            own["model_misses"] = misses(Path(root), folder)
        except Fault:                                                # a picture is missing: the check says so
            own.pop("model_misses", None)
    if any(k in own for k in ("drawings_disagree", "model_misses")):      # one place for the owner to see it: rows of views, place, difference (a number or null), unit, limit, what (words)
        write(folder / "step.json", {**own, "needs_review": bool(own.get("drawings_disagree") or own.get("model_misses"))})


def picture(path, alpha=False):
    from PIL import Image
    where = "/".join(path.parts[-3 if path.parent.parent.name in STEPS else -2:])
    try:
        with Image.open(path) as im:
            im.load()
            if im.size != SIZE:
                raise Fault(f"{where} is {im.width}x{im.height}, not {SIZE[0]}x{SIZE[1]}")
            if not alpha:
                return im.convert("RGB")
            if im.mode != "RGBA":
                raise Fault(f"{where} needs a transparent background (RGBA)")
            covered = sum(im.getchannel("A").histogram()[128:])
    except FileNotFoundError:
        raise Fault(f"{where} is missing") from None
    except OSError as e:
        raise Fault(f"{where} cannot be read: {e}") from None
    if not 0 < covered < SIZE[0] * SIZE[1] * .9:
        raise Fault(f"{where} is empty or has no transparent background")
    return im.getchannel("A")


def camera(folder):
    data = read(folder / "camera.json")
    missing = [k for k in ("distance_m", "height_m", "views") if k not in data]
    views = data.get("views") if isinstance(data.get("views"), dict) else {}
    missing += [f"views.{int(a)}.{k}" for a in ANGLES for k in VIEW if k not in views.get(str(int(a)), {})]
    if missing:
        raise Fault(f"{folder.name}/camera.json lacks {', '.join(missing)}")
    return data


def project(data, angle, points):
    """Columns and rows of points (metres) in the picture of one angle; the one camera of all steps."""
    import numpy as np
    v, p = data["views"][str(int(angle))], np.asarray(points, float)
    a, tilt, far, high = np.radians(v["turn"]), np.radians(v["tilt_down_degrees"]), data["distance_m"], data["height_m"]
    right, toward, up = p[..., 0] * np.cos(a) - p[..., 2] * np.sin(a), p[..., 0] * np.sin(a) + p[..., 2] * np.cos(a), p[..., 1] - high
    depth, lift = (far - toward) * np.cos(tilt) - up * np.sin(tilt), up * np.cos(tilt) + (far - toward) * np.sin(tilt)
    return v["axis_column"] + v["focal_pixels"] * right / depth, v["middle_row"] - v["focal_pixels"] * lift / depth


def height(data, angle, row):
    """Metres above the ground of a row, on the figure's upright axis: project() turned round."""
    import math
    v = data["views"][str(int(angle))]
    q, tilt = (v["middle_row"] - row) / v["focal_pixels"], math.radians(v["tilt_down_degrees"])
    return data["height_m"] + data["distance_m"] * (q * math.cos(tilt) - math.sin(tilt)) / (math.cos(tilt) + q * math.sin(tilt))


def model(path):
    import glbcheck
    where = "/".join(path.parts[-2:])
    if not path.is_file():
        raise Fault(f"{where} is missing")
    try:
        doc, data, _ = glbcheck._parse_glb_container(path)
    except ValueError as e:
        raise Fault(f"{where} cannot be read: {e}") from None
    return doc, lambda i: glbcheck._read_accessor_array(i, doc["accessors"], doc["bufferViews"], [data])


def surface(path):
    """The mesh named skin (or the only one) of a file: joined points and triangles."""
    import numpy as np
    doc, get = model(path)
    names = [m.get("name") for m in doc.get("meshes", [])]
    if len(names) != 1 and (names.count("skin") != 1 or set(names) - set(PIECES)):
        raise Fault(f"{path.name} must hold one mesh, or skin with {', '.join(PIECES[1:])}; it holds {len(names)}")
    skin = doc["meshes"][names.index("skin") if "skin" in names else 0]
    points, faces, n = [], [], 0
    for p in skin["primitives"]:
        if "indices" not in p or p.get("mode", 4) != 4:
            raise Fault(f"{path.name} must use indexed triangles")
        q = np.asarray(get(p["attributes"]["POSITION"]), float)
        faces.append(np.asarray(get(p["indices"])).reshape(-1, 3).astype(int) + n)
        points.append(q)
        n += len(q)
    points = np.concatenate(points)
    _, same = np.unique(np.round(points, 6), axis=0, return_inverse=True)
    return skin, points, same.reshape(-1)[np.concatenate(faces)]


def closed(path):
    import numpy as np
    _, points, faces = surface(path)
    faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])]
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), 1)
    _, count = np.unique(edges, axis=0, return_counts=True)
    if (count != 2).any():
        raise Fault(f"{path.name} is not closed: {int((count == 1).sum())} open edges, {int((count > 2).sum())} edges with more than two faces")
    if abs(points[:, 1].min()) > .02:
        raise Fault(f"{path.name} stands at {points[:, 1].min():.3f} m, the soles belong at 0")
    return len(points)


def bones(doc, where):
    if not doc.get("skins"):
        raise Fault(f"{where} has no bones")
    return {doc["nodes"][j].get("name") for s in doc["skins"] for j in s["joints"]}


def layers(root):
    rows = read(root / "2-layers/step.json").get("layers")
    if not isinstance(rows, list) or not rows:
        raise Fault("2-layers/step.json lists no layers")
    seen = []
    for i, r in enumerate(rows, 1):
        missing = [k for k in ("id", "name", "kind", "material", "colour", "under", "seed") if not isinstance(r, dict) or k not in r]
        if missing:
            raise Fault(f"layer {i} lacks {', '.join(missing)}")
        if not NAME.fullmatch(str(r["id"])) or r["id"] in seen:
            raise Fault(f"layer {i}: id must be new, small letters, digits and _")
        if r["kind"] not in KINDS:
            raise Fault(f"layer {r['id']}: kind must be one of {', '.join(KINDS)}")
        if r.get("form") == "beard" and r["kind"] != "hair":
            raise Fault(f"layer {r['id']}: the form beard belongs to kind hair")
        if r.get("form", "object") not in FORMS:
            raise Fault(f"layer {r['id']}: form must be one of {', '.join(FORMS)}")
        if r.get("views", "four") not in VIEWS:
            raise Fault(f"layer {r['id']}: views must be one of {', '.join(VIEWS)}")
        if not isinstance(r.get("hangs", False), bool):
            raise Fault(f"layer {r['id']}: hangs must be true or false")
        if not re.fullmatch(r"#[0-9a-f]{6}", str(r["colour"])):
            raise Fault(f"layer {r['id']}: colour must look like #c49546")
        seen.append(r["id"])
    for i, r in enumerate(rows):
        if "undrawn" in r and (not isinstance(r["undrawn"], str) or not r["undrawn"].strip()):
            raise Fault(f"layer {r['id']}: undrawn must say why there is no drawing")
        if "with" in r and (r["with"] not in seen or r["with"] == r["id"]):
            raise Fault(f"layer {r['id']}: with must name the layer it comes off with")
        later = seen[i + 1:] + ["base"]
        if not isinstance(r["under"], list) or not r["under"] or set(r["under"]) - set(later):
            raise Fault(f"layer {r['id']}: under must name layers taken off later, or base")
    return seen


def crowns(folder, data):
    """{view: metres} of the crown. Where head_A.png shows the bare head, it lies there and not on a hat, shell, bun or horn above it."""
    import numpy as np
    masks = {a: picture(folder / f"head_{a}.png", alpha=True) for a in ANGLES if (folder / f"head_{a}.png").exists()}
    if not masks:
        tops = {a: picture(folder / f"cut_{a}.png", alpha=True) for a in ANGLES + TURN if (folder / f"cut_{a}.png").exists() and str(int(a)) in data["views"]}
        return {a: height(data, a, m.point(lambda x: 255 if x > 127 else 0).getbbox()[1]) for a, m in tops.items()}
    if "000" not in masks or len(masks) < 2:
        raise Fault("1-sheet: the crown needs head_000.png and the head of one more view")
    from capabilities.refsheet import even_camera
    heads, cuts = [{str(int(a)): np.asarray(m) > 127 for a, m in found.items()} for found in (masks, {a: picture(folder / f"cut_{a}.png", alpha=True) for a in ANGLES})]
    for a in masks:
        head, body = heads[str(int(a))], cuts[str(int(a))]
        if (head & ~body).sum() > .05 * head.sum():
            raise Fault(f"1-sheet/head_{a}.png lies outside the figure in cut_{a}.png")
    return {f"{int(a):03d}": h for a, h in even_camera.crowns(data, cuts, heads).items()}


def check_sheet(root, folder):
    data = camera(folder)
    if not (folder / "sheet.png").is_file():
        raise Fault("1-sheet/sheet.png is missing")
    for a in ANGLES + tuple(a for a in TURN if (folder / f"view_{a}.png").exists() and a not in ANGLES):
        picture(folder / f"view_{a}.png")
        picture(folder / f"cut_{a}.png", alpha=True)
    found = crowns(folder, data)
    if max(found.values()) - min(found.values()) > CROWN:      # else a right model stands too high or too low in one view
        say = "" if (folder / "head_000.png").exists() else ". When a hat, bun, horn or shell rises above the head, run crown.py first: it marks the bare head"
        raise Fault("1-sheet/camera.json puts the crown at different heights: " + ", ".join(f"{a} {h:.3f} m" for a, h in found.items())
                    + f". They may differ by {CROWN} m; correct middle_row of the views{say}")


def stride(mask):
    """Whether the feet of a side view stand one before the other. In front both stand side by side, so from the side one hides the other;
    a stride makes the depth of the legs wrong in every later step. Wide feet alone may be a long coat, ground between the legs alone a tail."""
    import numpy as np
    from scipy.ndimage import label
    parts, n = label(mask)
    body = parts == 1 + np.argmax(np.bincount(parts.ravel())[1:])
    rows = np.flatnonzero(body.any(1))
    top, tall = rows[0], len(rows)
    feet = np.ptp(np.flatnonzero(body[top + int(.93 * tall):].any(0))) / tall
    legs = body[top + int(.6 * tall):top + int(.93 * tall)]
    parted = np.mean([np.ptp(np.flatnonzero(r)) + 1 - r.sum() > .004 * tall for r in legs if r.any()])
    return bool(feet > STRIDE and parted > .15)


def strides(folder):
    import numpy as np
    return [a for a in ("090", "270") if stride(np.asarray(picture(folder / f"cut_{a}.png", alpha=True)) > 127)]


def straight(folder):
    """What is known of a limb piece drawn in its own straight position: where it opens, its wall, its place and turn."""
    where = f"{folder.parent.name}/{folder.name}"
    missing = [n for n in (*(f"{a}.png" for a in ANGLES), "placement.json") if not (folder / n).is_file()]
    if missing:
        raise Fault(f"{where} lacks {', '.join(missing)}: a piece on a limb is drawn in its own straight position")
    place = read(folder / "placement.json")
    ends = place.get("openings")
    if not isinstance(ends, list) or not ends or set(ends) - {"top", "bottom"}:
        raise Fault(f"{where}/placement.json: openings must name top, bottom or both")
    for a in ANGLES:
        view = place.get("views", {}).get(a, {})
        if not number(view.get("turn_back_clockwise_deg")) or not view.get("placed_rects_xywh"):
            raise Fault(f"{where}/placement.json: view {a} lacks turn_back_clockwise_deg or placed_rects_xywh")
    if not number(place.get("wall_mm", 3)) or not .5 <= place.get("wall_mm", 3) <= 30:
        raise Fault(f"{where}/placement.json: wall_mm must lie between 0.5 and 30")
    return place


def number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and abs(value) < 1e6


def drawing(path):
    """A cut-out of any size. Returns the box of what is drawn and how much of the box it covers."""
    from PIL import Image
    where = "/".join(path.parts[-3:])
    try:
        with Image.open(path) as im:
            im.load()
            if im.mode != "RGBA":
                raise Fault(f"{where} needs a transparent background (RGBA)")
            mask = im.getchannel("A").point(lambda v: 255 if v > 127 else 0)
    except FileNotFoundError:
        raise Fault(f"{where} is missing") from None
    except OSError as e:
        raise Fault(f"{where} cannot be read: {e}") from None
    box = mask.getbbox()
    if not box:
        raise Fault(f"{where} is empty")
    return box, mask.crop(box).histogram()[255] / ((box[2] - box[0]) * (box[3] - box[1]))


def hidden(folder):
    """{view: why}: sides that nobody can see on the figure, named in line.json under hidden. No picture is asked for them."""
    if not (folder / "line.json").is_file():
        return {}
    where, line = f"2-layers/{folder.name}/line.json", read(folder / "line.json")
    out = line.get("hidden", {})
    if not isinstance(out, dict) or set(out) - set(ANGLES) or not all(isinstance(why, str) and why.strip() for why in out.values()):
        raise Fault(f"{where}: hidden must give the reason for each view, such as {{\"180\": \"the cape covers it\"}}")
    if set(out) == set(ANGLES):
        raise Fault(f"{where}: hidden names all four views; at least one must be drawn")
    views = line.get("views")
    if seen := [a for a in out if isinstance(views, dict) and views.get(a)]:
        raise Fault(f"{where}: hidden names {', '.join(seen)}, but views shows the piece there")
    return out


def unseen(root):
    """{layer: {view: why}} of the pictures that are left out with a reason."""
    if not (root / "2-layers/step.json").exists():
        return {}
    found = {}
    for r in read(root / "2-layers/step.json").get("layers") or []:
        own = root / "2-layers" / r["id"]
        gaps = {a: why for a, why in hidden(own).items() if not (own / f"object_{a}.png").exists()}
        if gaps and not r.get("undrawn") and r.get("form") != "close":
            found[r["id"]] = gaps
    return found


def close(folder, hair):
    """Skin-tight things: what they cover and how they look. They are built from the surface of the body."""
    from PIL import Image
    if hair:
        for a in ("000", "090", "270"):
            picture(folder / f"outline_{a}.png", alpha=True)
    else:
        for name in ("outline_back", "outline_palm", "back", "palm"):
            drawing(folder / f"{name}.png")
    try:
        with Image.open(folder / "sample.png") as im:
            im.load()
    except OSError:
        raise Fault(f"2-layers/{folder.name}/sample.png, the colour sample, is missing or cannot be read") from None


def placed(points):
    return isinstance(points, list) and all(
        isinstance(p, list) and len(p) == 2 and all(map(number, p)) and 0 <= p[0] <= SIZE[0] and 0 <= p[1] <= SIZE[1] for p in points)


def band(folder):
    """Belts and straps: a flat strip, its buckle and the line it runs along on the figure."""
    where = f"2-layers/{folder.name}"
    box, cover = drawing(folder / "strip.png")
    if box[2] - box[0] < 3 * (box[3] - box[1]) or cover < .8:
        raise Fault(f"{where}/strip.png must show the strip flat and level in its full length, its height being the width of the strip")
    line = read(folder / "line.json")
    if (metal := line.get("fitting")) is not False:      # a cord has no buckle: "fitting": false
        boxes = [drawing(folder / f"fitting_{a}.png")[0] for a in ("000", "090")]
        sizes = [metal.get(k) if isinstance(metal, dict) else None for k in ("width_mm", "depth_mm", "height_mm")]
        if not all(number(v) and 0 < v <= 500 for v in sizes) or not placed(metal.get("at")) or not metal["at"]:
            raise Fault(f"{where}/line.json: fitting needs width_mm, height_mm, depth_mm and at, its middle [column, row] in the front picture for each place it sits")
        for name, side, box in zip(("width_mm", "depth_mm"), sizes, boxes):      # each drawing has its own scale, but keeps its proportions
            drawn = (box[2] - box[0]) / (box[3] - box[1])
            if not 1 / 1.2 <= side / sizes[2] / drawn <= 1.2:
                raise Fault(f"{where}/line.json: {name} to height_mm is {side / sizes[2]:.2f}, but the drawing shows {drawn:.2f}")
    if not number(line.get("strip_width_mm")) or not 1 <= line["strip_width_mm"] <= 500:
        raise Fault(f"{where}/line.json: strip_width_mm must lie between 1 and 500")
    views = line.get("views") if isinstance(line.get("views"), dict) else {}
    for a in ANGLES:
        if not placed(views.get(a)) or len(views[a]) == 1:
            raise Fault(f"{where}/line.json: views.{a} must list points [column, row] in the {SIZE[0]}x{SIZE[1]} picture, or nothing when the strip is hidden there")
    if not any(views[a] for a in ANGLES):
        raise Fault(f"{where}/line.json shows the strip in no view")


def hair(folder):
    """Hair on the head: what the cap covers and which way it is combed, and the course of each lock."""
    where = f"2-layers/{folder.name}"
    for a in ANGLES:
        picture(folder / f"outline_{a}.png", alpha=True)
    for name in ("cap", "lock"):
        drawing(folder / f"{name}.png")
    line = read(folder / "line.json")
    part = line.get("part")
    if line.get("combing") not in ("tie", "part"):
        raise Fault(f"{where}/line.json: combing must be tie (back to where it is tied) or part (to both sides of a part)")
    if line["combing"] == "part" and not (isinstance(part, dict) and part and not set(part) - set(ANGLES) and all(placed(p) and len(p) > 1 for p in part.values())):
        raise Fault(f"{where}/line.json: part needs the line of the part, points [column, row] in each view that shows it")
    if not isinstance(line.get("locks"), dict):
        raise Fault(f"{where}/line.json: locks must name each lock, or be empty for a bare cap")
    for name, row in line["locks"].items():
        views = row.get("views") if isinstance(row, dict) else None
        if not isinstance(views, dict) or set(views) - set(ANGLES) or not {"000", "180"} & set(views) or not {"090", "270"} & set(views):
            raise Fault(f"{where}/line.json: lock {name} needs a view from the front or back and one from a side")
        for a, points in views.items():
            seen = [p for p in points if p is not None] if isinstance(points, list) else []
            whole = len(seen) > 1 and all(isinstance(p, list) and len(p) == 3 for p in seen)
            if not whole or not placed([p[:2] for p in seen]) or not all(number(p[2]) and 0 < p[2] <= SIZE[0] for p in seen):
                raise Fault(f"{where}/line.json: lock {name}, view {a}, needs at least two points [column, row, width] from root to tip, null where hidden")
        if len({len(points) for points in views.values()}) > 1 or any(all(p is None for p in station) for station in zip(*views.values())):
            raise Fault(f"{where}/line.json: lock {name} needs the same numbered points in every view, each seen in at least one")


def neckline(folder, name):
    """Only head, neck and hands of the undressed figure are skin, all else is the grey dummy."""
    import numpy as np
    from scipy import ndimage as nd
    heads, wide = [0], {}
    for a in ANGLES:
        rgb = np.asarray(picture(folder / f"{name}_{a}.png")).astype(int)
        marks, _ = nd.label(nd.binary_opening(rgb[..., 0] - rgb[..., 2] > 25, iterations=2))
        size = np.bincount(marks.ravel())
        large = [i for i in range(1, len(size)) if size[i] >= .0008 * marks.size]
        if not large:
            continue
        head = marks == min(large, key=lambda i: np.nonzero(marks == i)[0].min())
        rows = np.array([np.ptp(np.flatnonzero(r)) + 1 for r in head if r.any()])
        wide[a], so_far = rows.max(), np.maximum.accumulate(rows)
        if a in ("000", "180"):      # down to the neck, the first place that is clearly narrower
            neck = np.flatnonzero(rows < .8 * so_far)
            heads.append(so_far[neck[0]] if len(neck) else 0)
    for a, w in wide.items():
        if max(heads) and w > BARE * max(heads):
            raise Fault(f"{folder.name}/{name}_{a}.png shows bare skin below the neck: it is {w / max(heads):.1f} times as wide as the head. "
                        "Everything below the neck but the hands must be the grey dummy. Throw this picture away")


def front_fitting(row):
    return row.get("form","object")=="object" and (
        row.get("flat") is True or row.get("views") in {"flat","front","one"} or
        row.get("_front_plate"))


def check_layers(root, folder):
    layers(root)
    for r in read(root / "2-layers/step.json")["layers"]:
        own, form = folder / r["id"], r.get("form", "object")
        covered = {} if r.get("undrawn") else hidden(own)
        for a in ANGLES:
            if not r.get("with"):      # what comes off together with another layer needs no figure of its own
                picture(own / f"without_{a}.png")
            if r.get("undrawn") or (a != "000" and front_fitting(r)):      # step 6 names undrawn pieces
                continue
            if a in covered and not (own / f"object_{a}.png").exists():
                continue
            if a != "180" and form == "beard" or form not in ("close", "beard") or form == "close" and r["kind"] != "hair":      # the back of a beard is hidden: nobody shall invent it
                picture(own / f"object_{a}.png", alpha=True)
        if r.get("undrawn"):
            continue
        if form == "limb":
            straight(own / "_straight")
        elif form == "close":
            close(own, r["kind"] == "hair")
        elif form == "beard":
            close(own, True)
            for a in ("000", "090", "270"):
                drawing(own / f"_large/{a}.png")
        elif form == "band":
            band(own)
        elif form == "hair":
            hair(own)
    rows = read(root / "2-layers/step.json")["layers"]
    if alone := [r["id"] for r in rows if not r.get("with")]:
        neckline(folder / alone[-1], "without")
    if bad := [f"without {r['id']}, {'; '.join(map(str, r['refused']))}" for r in rows if r.get("refused")]:
        raise Fault("2-layers has stages that are refused. " + ". ".join(bad) + ". Nothing is built from them or from what comes after them. Take these off again")


def check_base(root, folder):
    if camera(folder) != camera(root / "1-sheet"):
        raise Fault("3-base/camera.json differs from 1-sheet/camera.json: the base must keep the sheet's camera")
    if read(folder / "step.json").get("trunk") != read(root / "character.json")["trunk"]:
        raise Fault(f"3-base/step.json: trunk must be {read(root / 'character.json')['trunk']}, as in character.json")
    for a in ANGLES:
        picture(folder / f"base_{a}.png")
        picture(folder / f"cut_{a}.png", alpha=True)
    neckline(folder, "base")


def last_camera(root):
    """Folder of the camera that holds from step 5 on: step 4 may have corrected the sheet's for a side or back drawing."""
    return root / ("4-model" if (root / "4-model/camera.json").exists() else "1-sheet")


def check_correction(root, folder, out):
    """views is the camera garments are placed through. Where the bare drawings strayed from it, their own cameras stand under base_views."""
    old, new = camera(root / "3-base"), camera(folder)
    where, plain = "4-model/camera.json", lambda data: {k: v for k, v in data.items() if k not in ("views", "base_views")}
    if plain(new) != plain(old) or new["views"].keys() != old["views"].keys():
        raise Fault(f"{where} may differ from 3-base/camera.json only in its views")
    if "base_views" in new:
        check_sheet_camera(root, folder, old, new)
        new, where = {**new, "views": new["base_views"]}, f"{where} base_views"
        if not {str(int(a)) for a in ANGLES} <= new["views"].keys() <= old["views"].keys():
            raise Fault(f"{where} must hold 0, 90, 180 and 270")
    top, low = (height(old, 0, row) for row in _ends(root / "3-base/cut_000.png"))
    for a, v in new["views"].items():
        was, drawn = old["views"][a], f"{int(a):03d}" in ANGLES
        if other := [k for k in v.keys() | was.keys() if v.get(k) != was.get(k) and k not in ("focal_pixels", "axis_column", "middle_row")]:
            raise Fault(f"{where} view {a} changes {', '.join(sorted(other))}; only focal_pixels, axis_column and middle_row may be corrected")
        if f"{int(a):03d}" in out and v != was:
            raise Fault(f"{where} corrects view {a}, which step.json leaves out: keep its camera from 3-base")
        lens = abs(v["focal_pixels"] / was["focal_pixels"] - 1)
        moves = [abs(n - o) for h in (top, low) for n, o in zip(project(new, a, (0, h, 0)), project(old, a, (0, h, 0)))]
        far, wide = (FAR, WIDE) if drawn else (MOVED, LENS)      # a diagonal has no base drawing that could prove more
        if not (lens <= wide + 1e-6 and all(m <= far + 1e-6 for m in moves)):
            raise Fault(f"{where} view {a} moves the figure by {max(moves):.1f} pixels and its lens by {lens:.1%}; at most {far} pixels and {wide:.0%} are allowed. "
                        + ("Leave that view out of the fit and name it in left_out" if drawn else "Keep its camera from 3-base"))


def check_sheet_camera(root, folder, old, new):
    """The camera of the dressed sheet: one lens and one tilt for all its sides, and the model's crown equally far below the drawn top."""
    where, views = "4-model/camera.json", new["views"]
    for a, v in views.items():
        was = old["views"][a]
        if other := [k for k in v.keys() | was.keys() if v.get(k) != was.get(k) and k not in VIEW[:3] + ("tilt_down_degrees",)]:
            raise Fault(f"{where} view {a} changes {', '.join(sorted(other))}, which the sheet decides")
        if differ := [k for k in ("focal_pixels", "tilt_down_degrees") if not abs(v[k] - views["0"][k]) <= 1e-6]:
            raise Fault(f"{where} view {a} has another {' and '.join(differ)} than view 0: all sides of the sheet share one lens")
    middle = [v["middle_row"] for v in views.values()]
    if not max(middle) - min(middle) <= APART:
        raise Fault(f"{where}: the middle rows lie {max(middle) - min(middle):.1f} pixels apart, at most {APART} are allowed")
    aside = {a: v["axis_column"] - old["views"][a]["axis_column"] for a, v in views.items()}
    if any(m != 0 for a, m in aside.items() if a not in ("90", "270")) or not abs(aside["90"] - aside["270"]) <= 1e-6:
        raise Fault(f"{where}: axis_column may only move at 90 and 270, both by the same amount")
    room = crown_room(root, folder)
    for a, gap in room.items():
        if not gap >= 0:
            raise Fault(f"{where}: at {a} the model's crown stands {-gap:.1f} pixels above the top of the drawn figure")
        if not abs(gap - room["000"]) <= UNEVEN:
            raise Fault(f"{where}: the model's crown lies {gap:.1f} pixels below the top of the drawn figure at {a} and {room['000']:.1f} at 000, at most {UNEVEN} pixels of difference are allowed")


def crown_room(root, folder):
    """{angle: pixels from the top of the dressed figure down to the model's crown}. A hat or high hair makes them large, but alike on all sides."""
    data, points = camera(folder), surface(folder / "model.glb")[1]
    crown = points[points[:, 1].argmax()]
    return {a: float(project(data, a, crown)[1]) - _ends(root / f"1-sheet/cut_{a}.png")[0] for a in ANGLES}


def model_renders(root, a):
    """The model of step 4 as made, through the camera of the bare drawing, and as the sheet's camera sees it. Poses may be older than that camera."""
    from PIL import Image
    im = picture(root / f"4-model/render_{a}.png", alpha=True)
    data = read(root / "4-model/camera.json") if (root / "4-model/camera.json").exists() else {}
    if "base_views" not in data:
        return [im]
    was, now = data["base_views"][str(int(a))], data["views"][str(int(a))]
    k = was["focal_pixels"] / now["focal_pixels"]
    return [im, im.transform(im.size, Image.Transform.AFFINE, (k, 0, was["axis_column"] - k * now["axis_column"], 0, k, was["middle_row"] - k * now["middle_row"]))]


def seen(root):
    """What step 6 is made from besides step 5: the camera and the drawings of the objects."""
    camera_, drawn = root / "4-model/camera.json", root / "2-layers"
    out = {"4-model/camera.json": digest(camera_)} if camera_.exists() else {}
    return {**out, **{f"2-layers/{n}": h for n, h in (files(drawn) if drawn.is_dir() else {}).items() if "/" in n and not Path(n).name.startswith("without_")}}


def left_out(folder):
    """The views step 4 did not use, because no camera made their drawing fit. The front and one side must stay: the face is seen from nowhere else, the depth from no other view."""
    out = read(folder / "step.json").get("left_out") or []
    if not isinstance(out, list) or any(a not in ANGLES for a in out):
        raise Fault("4-model/step.json: left_out must list views such as \"180\"")
    if "000" in out or {"090", "270"} <= set(out):
        raise Fault(f"step 4 left out {', '.join(sorted(out))}: without the front or without any side there is no model. Draw these views again")
    return out


def _ends(path):
    box = picture(path, alpha=True).point(lambda v: 255 if v > 127 else 0).getbbox()
    return box[1], box[3] - 1


def outlines(root, folder):
    """{view: overlap of the model's outline and the drawn one} of the views step 4 used"""
    from PIL import ImageChops
    out, got = left_out(folder), {}
    for a in (a for a in ANGLES if a not in out):
        side = folder / f"side_{a}.png"      # the side drawing with the depth the clothes leave for chest and belly
        one, two = [picture(p, alpha=True).point(lambda v: 255 if v > 127 else 0).convert("1")
                    for p in (side if a in ("090", "270") and side.is_file() else root / f"3-base/cut_{a}.png", folder / f"render_{a}.png")]
        both, any_ = [f(one, two).histogram()[255] for f in (ImageChops.logical_and, ImageChops.logical_or)]
        got[a] = both / any_
    return got


def misses(root, folder):
    """the views whose outline lies between OVERLAP and AIM. No drawing contradicts another here, the model follows this one less closely than it should. The form is that of drawings_disagree"""
    return [{"views": [a], "place": "outline of the whole body", "difference": round(v, 3), "unit": "share that model and drawing have in common", "limit": AIM,
             "what": "the model follows this drawing less closely than it should"} for a, v in outlines(root, folder).items() if v < AIM]


def check_model(root, folder):
    closed(folder / "model.glb")
    if not read(folder / "step.json").get("layout"):
        raise Fault("4-model/step.json: layout must name the shared mesh layout")
    if (folder / "camera.json").exists():
        check_correction(root, folder, left_out(folder))
    if low := [f"{a} {v:.3f} (needs {OVERLAP})" for a, v in outlines(root, folder).items() if v < OVERLAP]:
        raise Fault("the model's outline misses the base drawings at " + ", ".join(low))


def poses(root, folder):
    """Every pose picture is there and upright. Where the pose keeps the body still, the plain body has to look like step 4."""
    import numpy as np
    alike = lambda a, b: (a & b).sum() / max(1, (a | b).sum())
    for a in ("000", "090"):
        bodies = [np.asarray(im) > 127 for im in model_renders(root, a)]
        middle = np.nonzero(bodies[0])[0].mean()
        for p in POSES:
            shown = np.asarray(picture(folder / f"pose_{p}_{a}.png")).astype(int)
            shown = np.abs(shown - shown[2, 2]).sum(2) > 30
            if not shown.any():
                raise Fault(f"{folder.name}/pose_{p}_{a}.png shows nothing")
            right, turned = (max(alike(x, body) for body in bodies) for x in (shown, shown[::-1]))
            low = np.nonzero(shown)[0].mean() > middle - 40      # a squatting figure sinks
            if p == "arms_up" and a == "090":      # clothed and with raised arms the outline from the side is the same both ways up; the other poses tell it for this camera
                continue
            if not low if p == "squat" else turned > right + .03:
                raise Fault(f"{folder.name}/pose_{p}_{a}.png stands on its head")
            if folder.name == STEPS[4] and p in ("rest", "fist", "mouth_open", "blink") and right < .85:
                raise Fault(f"{folder.name}/pose_{p}_{a}.png does not show the body of 4-model: outline {right:.2f}, at least .85")


def check_rig(root, folder):
    import numpy as np
    skin, points, faces = surface(folder / "rig.glb")
    _, base, basefaces = surface(root / "4-model/model.glb")
    if len(faces) != len(basefaces) or np.abs(np.ptp(points, 0) - np.ptp(base, 0)).max() > .002:
        raise Fault("rig.glb is not the mesh of 4-model/model.glb")
    have = bones(model(folder / "rig.glb")[0], "rig.glb")
    missing = [b for b in BONES if b not in have]
    if missing:
        raise Fault(f"rig.glb lacks {len(missing)} bones: {', '.join(missing[:6])}")
    shapes = skin.get("extras", {}).get("targetNames", [])
    missing = [s for s in SHAPES if s not in shapes]
    if missing:
        raise Fault(f"rig.glb lacks the face shapes {', '.join(missing)}")
    poses(root, folder)


def belted(row, rows):
    """whether a band that lies over this thing holds it at the waist. The list is outermost first; the marks say what a band lies over, and it opens at the waist only when they show it as a ring round the trunk"""
    for band in rows:
        if band["id"] == row["id"]:
            return False
        if band.get("form") == "band" and "waist" in (band.get("openings") or ()) and row["id"] in (band.get("over") or ()):
            return True
    return False


def way(row, rows=()):
    """How step 6 gets this thing: "shape" from its drawings by a 3D job, "wrap" grown from the body and painted from the drawings, or "figure", built on it. rows: the whole list, outermost first."""
    if row.get("form", "object") not in ("object", "limb"):
        return "figure"
    if row.get("form") == "limb" or row.get("kind") != "cloth" or row.get("with"):
        return "shape"
    if "hangs" in row:
        free = row["hangs"]
    elif row.get("openings"):
        free = "neck" in row["openings"] and not LAID & set(row["openings"]) and not ("hem" in row["openings"] and belted(row, rows))
    else:
        from capabilities.wardrobe import old_lists
        free = old_lists.hangs(row)
    return "shape" if free else "wrap"


def absent(root):
    """{layer: why}: every layer of 2-layers that has no finished object. A beard once stayed away and nobody was told."""
    if not (root / "2-layers/step.json").exists():
        return {}
    folder, out = root / "6-objects", {}
    known = read(folder / "step.json").get("without") if (folder / "step.json").exists() else None
    known = known if isinstance(known, dict) else {}
    failed = read(folder / "step.json").get("open") if (folder / "step.json").exists() else None
    failed = failed if isinstance(failed, dict) else {}
    rows = read(root / "2-layers/step.json").get("layers") or []
    for r in rows:
        own, form = folder / r["id"], r.get("form", "object")
        if (own / "object.glb").is_file():
            continue
        out[r["id"]] = (f"left out on purpose: {known[r['id']]}" if isinstance(known.get(r["id"]), str) and known[r["id"]].strip()
                        else f"it did not come out: {failed[r['id']].strip().rstrip('.')}" if isinstance(failed.get(r["id"]), str) and failed[r["id"]].strip()
                        else f"no drawing of it alone, {r['undrawn']}. Draw it, put it into 2-layers/_new/{r['id']} and take it over with --take 2-layers, or leave it out on purpose" if r.get("undrawn")
                        else "its raw shape is there, it is not fitted to the figure yet" if (own / "_shape/surface.glb").is_file()
                        else "no object yet, its raw shape starts by itself" if way(r, rows) == "shape"
                        else "no object yet. It is a wrap: the fitting grows it from the body, without a 3D shape job" if way(r, rows) == "wrap"
                        else f"no object yet, and nothing makes the form {form} by itself")
    return out


def check_objects(root, folder):
    rig = bones(model(root / "5-rig/rig.glb")[0], "5-rig/rig.glb")
    missing = absent(root)
    if silent := [name for name, why in missing.items() if not why.startswith("left out on purpose")]:
        raise Fault(f"6-objects has no object.glb for {'; '.join(f'{n} ({missing[n]})' if missing[n].startswith('it did not') else n for n in silent)}. Make them, or give the reason for each in step.json under without")
    for name in (n for n in layers(root) if n not in missing):
        extra = bones(model(folder / name / "object.glb")[0], f"{name}/object.glb") - rig
        if extra:
            raise Fault(f"{name}/object.glb uses bones the rig does not have: {', '.join(sorted(map(str, extra))[:4])}")
    model(folder / "dressed.glb")
    for a in TURN:
        picture(folder / f"turn_{a}.png")
    poses(root, folder)
    torn = (read(folder / "step.json").get("edge_stretch") or {}).get("failures") or {}      # measured by the fitting; the files stay to be looked at
    if torn := {name: where for name, where in torn.items() if where and name not in missing}:
        most = lambda v: f"{v['growth_mm']:.0f} mm" if "growth_mm" in v else v.get("error", "not measured")
        raise Fault("in 6-objects the poses pull things apart: " + "; ".join(f"{name} in {', '.join(f'{p} ({most(v)})' for p, v in where.items())}" for name, where in torn.items())
                    + ". Look at its pose pictures, then fit these again")


CHECKS = dict(zip(STEPS, (check_sheet, check_layers, check_base, check_model, check_rig, check_objects)))


def brief(root):
    c = read(root / "character.json")
    missing = [k for k in ("schema", "id", "words", "style", "age", "trunk", "seed") if k not in c]
    if missing:
        raise Fault(f"character.json lacks {', '.join(missing)}", "stop")
    if c["schema"] != "artpipe.character/1":
        raise Fault("character.json: schema must be artpipe.character/1", "stop")
    if isinstance(c["age"], bool) or not isinstance(c["age"], int) or c["age"] < 18:
        raise Fault("character.json: age must be a number from 18 up; a figure of unclear age is not used", "stop")
    if c["trunk"] not in ("own", "block"):
        raise Fault("character.json: trunk must be own or block", "stop")
    return c


def changed(step, then, now):
    """Which files are gone, other or new since the step was recorded, and what to do about it."""
    found = [(what, [n for n in names if yes(n)]) for what, names, yes in (
        ("missing", then, lambda n: n not in now), ("changed", then, lambda n: n in now and now[n] != then[n]), ("new", now, lambda n: n not in then))]
    say = "; ".join(f"{what}: {', '.join(f'{step}/{n}' for n in sorted(names)[:4])}" + (f" and {len(names) - 4} more" if len(names) > 4 else "") for what, names in found if names)
    return f"Files of {step} are not the ones that were recorded ({say}). Put the old files back. A repair goes into {step}/_new and is taken over with --take {step}"


def passed(folder, own):
    review = read(folder / "review.json") if (folder / "review.json").exists() else {}
    return review.get("verdict") == "pass" and review.get("files") == own["files"]


def outdated(root):
    """Files beside step 5 that changed since step 6 was made from them."""
    step = root / STEPS[-1] / "step.json"
    old = read(step).get("seen") if step.exists() else None
    now = seen(root) if old is not None else {}
    return sorted(n for n in {**(old or {}), **now} if old.get(n) != now.get(n))


def check(root, step):
    """One step's verdict: {"step", "verdict": pass|retry|stop, "reason"}. It never writes."""
    root, folder, tries = Path(root), Path(root) / step, 0
    try:
        brief(root)
        if not folder.is_dir():
            raise Fault(f"{step} has not been made yet")
        if not (folder / "step.json").exists():
            if files(folder):
                raise Fault(f"{step} holds files but no step.json: somebody is still working there, or the stamp is missing", need="stamp")
            raise Fault(f"{step} has not been made yet")
        own = read(folder / "step.json")
        tries = own.get("tries", 1)
        if step != STEPS[0] and own.get("from") != files(root / STEPS[STEPS.index(step) - 1]):
            raise Fault(f"{STEPS[STEPS.index(step) - 1]} changed after {step} was made")
        if step == STEPS[-1] and (new := outdated(root)):
            raise Fault(f"{', '.join(new[:3])}{' and more' if len(new) > 3 else ''} changed after {step} was made")
        if own.get("files") != files(folder):
            raise Fault(changed(step, own.get("files") or {}, files(folder)), need="stamp")
        CHECKS[step](root, folder)
        apart = strides(folder) if step == STEPS[0] else []
        apart = f"The legs stand in a stride in side view {' and '.join(apart)}, not side by side as in front" if apart else ""
        if apart and not passed(folder, own):      # who has seen it and passed the sheet all the same is not asked again
            raise Fault(f"{apart}. Draw that view again with both feet level, one hiding the other")
        if not (folder / "review.json").exists():
            raise Fault(f"{step} is made, but nobody has looked at its pictures yet", need="look")
        review = read(folder / "review.json")
        if review.get("files") != own["files"]:
            raise Fault(f"{step}: the review was made on other files; look at the pictures again", need="look")
        if review.get("verdict") not in ("pass", "retry", "stop") or not review.get("by") or not review.get("reason"):
            raise Fault(f"{step}/review.json needs verdict, by and reason", need="look")
        if review["verdict"] != "pass":
            raise Fault(review["reason"], review["verdict"])
    except Fault as e:
        spent = e.verdict == "retry" and tries >= TRIES
        spent = spent and e.need == "make"
        return {"step": step, "verdict": "stop" if spent else e.verdict, "need": "person" if spent or e.verdict == "stop" else e.need,
                "reason": f"{e}" + (f" (after {tries} tries)" if spent else "")}
    return {"step": step, "verdict": "pass", "reason": review["reason"] + (f" (Still open: {apart}.)" if apart else "")}


def outline_moved(old, new):
    """How many pixels the outline of a picture moved at its worst place; None when it cannot be told."""
    import numpy as np
    from PIL import Image
    from scipy.ndimage import distance_transform_edt as far
    masks = []
    for path in (old, new):
        if not path.is_file():
            return None
        with Image.open(path) as im:
            if im.mode != "RGBA":
                return None
            masks.append(np.asarray(im.getchannel("A")) > 127)
    a, b = masks
    if a.shape != b.shape or not a.any() or not b.any():
        return None
    return float(max(far(~b)[a & ~b].max(initial=0), far(~a)[b & ~a].max(initial=0)))      # how far what only one has lies from the other


def take(root, step, why):
    """Take the repair in STEP/_new over: the old version is kept whole, the step waits for eyes again, and later steps stay valid
    when only colours changed, not an outline. Returns one sentence."""
    root = Path(root)
    folder, new = root / step, root / step / "_new"
    if not why.strip():
        raise Fault("Say in one sentence what was repaired and why")
    given = files(new) if new.is_dir() else {}
    if not given:
        raise Fault(f"{step}/_new holds no files")
    own, before = read(folder / "step.json"), files(folder)
    if own.get("files") != before:
        raise Fault(changed(step, own.get("files") or {}, before))
    names = sorted(n for n, value in given.items() if before.get(n) != value)
    if not names:
        raise Fault(f"{step}/_new holds the same files as {step}")
    moved, unknown = 0.0, []
    for name in names:
        path = Path(name)
        head, _, angle = path.stem.partition("_")
        if path.name in ("sheet.png", "check.json"):
            continue      # made from the others
        if step == "4-model" and path.name == "camera.json" and "model.glb" not in names:
            continue      # the rig is made from the body alone; step 6 sees by itself that the camera is another
        if step == "2-layers" and head != "without":
            continue      # drawings of a thing alone: only its shape in step 6 is made from them
        if head in ("base", "view", "head") and angle in TURN:      # the same figure on a ground: its cut-out tells the outline
            path = path.with_name(f"cut_{angle}.png")
        # the picture before against the picture after; one that was not replaced is the same
        px = outline_moved(folder / path, new / path if (new / path).is_file() else folder / path) if path.suffix == ".png" else None
        if px is None:
            unknown.append(name)
        else:
            moved = max(moved, px)
    n = 1
    while (folder / f"_old-{n}").exists():
        n += 1
    aside = folder / f"_old-{n}"
    aside.mkdir()
    for name in [*before, *(f for f in ("step.json", "review.json") if (folder / f).exists())]:
        (aside / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(folder / name, aside / name)
    for name in names:
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(new / name, folder / name)
    for thing in {Path(n).parts[0] for n in names if step == "2-layers" and Path(n).name.startswith("object_")}:
        for extra in ("_large", "_straight"):      # the same thing drawn large or straight, which step 6 reads: it comes with its drawing or goes with the old one
            if (folder / thing / extra).is_dir():
                (folder / thing / extra).replace(aside / thing / extra)
            if (new / thing / extra).is_dir():
                shutil.copytree(new / thing / extra, folder / thing / extra)
    new.replace(aside / "_new")
    now = files(folder)
    row = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "files": names, "why": why, "outline_moved_px": None if unknown else round(moved, 1), "old": aside.name}
    told = read(aside / "_new/step.json") if (aside / "_new/step.json").exists() else {}      # a newly made version brings its own fields
    kept = {k: v for k, v in {**own, **told}.items() if k not in ("schema", "step", "made", "tries", "from", "files", "repairs", "taken")}
    drawn = {Path(name).parts[0] for name in names}
    if step == "2-layers":      # the missing drawing has come; the check says when it is still not whole
        again = {Path(name).parts[0] for name in names if Path(name).name.startswith("without_")} if not told.get("layers") else ()
        kept["layers"] = [{k: v for k, v in r.items() if not (k == "undrawn" and r["id"] in drawn or k == "refused" and r["id"] in again)} for r in kept.get("layers", [])]
        if isinstance(kept.get("open"), dict):
            kept["open"] = {n: {k: v for k, v in x.items() if k != "undrawn"} if n in drawn and isinstance(x, dict) else x for n, x in kept["open"].items()}
    stamp(root, step, tries=own.get("tries", 1), **{**kept, "repairs": [*own.get("repairs", []), why], "taken": [*own.get("taken", []), row]})
    write(folder / "step.json", {**read(folder / "step.json"), "from": own.get("from", {})})      # it is no newer than its own input
    say = f"{step} has {len(names)} new file{'s' if len(names) > 1 else ''}, the old version is in {step}/{aside.name}."
    later = [s for s in STEPS[STEPS.index(step) + 1:] if (root / s / "step.json").exists()]
    if not later:
        return say
    after = root / later[0]
    valid = later[0] == STEPS[STEPS.index(step) + 1] and read(after / "step.json").get("from") == before
    if valid and not unknown and moved <= STILL:
        held = read(after / "step.json")
        write(after / "step.json", {**held, "from": now, "input_changed": [*held.get("input_changed", []), {"step": step, **{k: row[k] for k in ("at", "files", "why", "outline_moved_px")}}]})
        if (after / "_run.json").exists() and read(after / "_run.json").get("from") == before:
            write(after / "_run.json", {**read(after / "_run.json"), "from": now})
        old = later.pop() if later[-1] == STEPS[-1] and outdated(root) else ""
        stay = f" The outline moved {moved:.1f} pixels at most, so {', '.join(later)} stay{'s' if len(later) == 1 else ''} valid." if later else ""
        return f"{say}{stay}" + (f" {old} is older than these files and has to be made again." if old else "")
    if unknown:
        cause = f"{', '.join(unknown[:3])}{' and more' if len(unknown) > 3 else ''} cannot be compared by outline"
    else:
        cause = f"The outline moved {moved:.1f} pixels" if moved > STILL else f"{later[0]} was older than its input before"
    return f"{say} {cause}, so {', '.join(later)} {'is' if len(later) == 1 else 'are'} older than what they are made from."


def review(root, step, verdict, by, reason):
    """Record what somebody saw in the pictures. It holds only for exactly these files."""
    write(Path(root) / step / "review.json", {"verdict": verdict, "by": by, "reason": reason, "files": files(Path(root) / step)})


def spend(root, step, **row):
    """Add one line to the step's costs. Failed and thrown away tries count too."""
    folder = Path(root) / step
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "cost.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def spent(folder):
    path = folder / "cost.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()] if path.exists() else []


def cost(folder):
    """The step's sum: None means that nobody recorded it."""
    rows = list({r.get("run", f"line {i}"): r for i, r in enumerate(spent(folder))}.values())      # a run read twice counts once
    if not rows:
        return None
    most = lambda key: max((r[key] for r in rows if r.get(key) is not None), default=None)
    return {"made": sum(r.get("made", 0) for r in rows), "card_seconds": round(sum(r.get("card_seconds", 0) for r in rows), 1),
            "processor_seconds": round(sum((r.get("processor_seconds") or 0) + (r.get("own_seconds") or 0) for r in rows), 1), "card_peak_mib": most("card_peak_mib"),
            "memory_peak_mib": most("memory_peak_mib"), "cards": sorted({c for r in rows for c in r.get("cards", [])})}


def spend_run(root, step, manifest, ended=False):
    """Take the cost of a finished Artpipe run. Its seconds start when the card is given, so waiting in the queue is not in them."""
    data = json.loads(Path(manifest).read_text(encoding="utf-8"))
    if not ended and data.get("state") in ("running", "queued", "waiting"):      # a run that was killed says so for ever; who asked its status knows better
        raise SystemExit(f"{manifest} is still {data['state']}; record it when it has ended")
    graphs = [g for s in data["steps"] for g in s.get("graphs", []) if g.get("seconds") is not None]
    primary = lambda s: s.get("outputs", {}).get("primary", {}).get("type")
    solid = [s for s in data["steps"] if primary(s) == "glb"]
    # A shape that a later step paints or opens is still one shape.
    onward = {name[1:].split("/")[0] for s in solid for name in s.get("inputs", {}) if name.startswith("@")}
    pictures = sum(g.get("batch_size", 1) for s in data["steps"] if s not in solid for g in s.get("graphs", []) if g.get("seconds") is not None)
    own = [s for s in data["steps"] if not s.get("graphs") and s.get("seconds")]      # work outside ComfyUI: clock seconds only
    spend(root, step, run=data["id"], made=pictures + sum(s.get("id") not in onward for s in solid), card_seconds=round(sum(g["seconds"] for g in graphs), 1),
          processor_seconds=None, own_seconds=round(sum(s["seconds"] for s in own), 1), memory_peak_mib=None,
          card_peak_mib=max((g["peak_vram_mib"] for g in graphs if g.get("peak_vram_mib")), default=None),
          cards=sorted({re.sub(r"^cuda:\d+ | : .*$", "", g["device"]) for g in graphs if str(g.get("device", "")).startswith("cuda")}))


def on_card(pid):
    """MiB and card names that a process and its children hold now; nothing without nvidia-smi."""
    ask = lambda *q: subprocess.run(["nvidia-smi", *q, "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout.splitlines()
    try:
        parents = {int(d.name): int((d / "stat").read_text().rsplit(")", 1)[1].split()[1]) for d in Path("/proc").iterdir() if d.name.isdigit()}
    except (OSError, ValueError, IndexError):
        return 0, []
    mine = {pid}
    while more := {c for c, p in parents.items() if p in mine} - mine:
        mine |= more
    try:
        rows = [[v.strip() for v in line.split(",")] for line in ask("--query-compute-apps=pid,used_memory,gpu_name")]
        rows = [r for r in rows if len(r) == 3 and int(r[0]) in mine and r[1].isdigit()]
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return 0, []
    return sum(int(r[1]) for r in rows), sorted({r[2] for r in rows})


def measure(root, step, made, command):
    """Run one own command and record what it took. Card seconds are the seconds it held card memory."""
    try:
        import resource
    except ImportError:
        resource = None

    before = resource.getrusage(resource.RUSAGE_CHILDREN) if resource else None

    child, seen, over = subprocess.Popen(command), {"seconds": 0., "mib": 0, "cards": set()}, threading.Event()

    def watch():
        last = time.monotonic()
        while not over.wait(1):
            mib, cards = on_card(child.pid)
            now = time.monotonic()
            if mib:
                seen["seconds"] += now - last
                seen["mib"] = max(seen["mib"], mib)
                seen["cards"].update(cards)
            last = now

    thread = threading.Thread(target=watch, daemon=True)
    thread.start()
    code = child.wait()
    over.set()
    thread.join()
    processor_seconds = memory_peak_mib = None
    if resource is not None:
        after = resource.getrusage(resource.RUSAGE_CHILDREN)
        processor_seconds = round(after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime, 1)
        memory_peak_mib = round(after.ru_maxrss / (2**20 if sys.platform == "darwin" else 1024))
    spend(root, step, made=made, command=Path(command[0]).name, exit=code, card_seconds=round(seen["seconds"], 1),
          processor_seconds=processor_seconds, memory_peak_mib=memory_peak_mib,
          card_peak_mib=seen["mib"] or None, cards=sorted(seen["cards"]))
    return code


def gather(root):
    """Check in order up to the first step that does not pass, and write all that is known into character.json."""
    root, rows = Path(root), []
    for step in made():
        rows.append(check(root, step))
        if rows[-1]["verdict"] != "pass":
            break
    if (root / "character.json").exists():
        c = read(root / "character.json")
        c["steps"] = {r["step"]: {**(read(root / r["step"] / "step.json") if (root / r["step"] / "step.json").exists() else {}),
                                  "cost": cost(root / r["step"]), "check": {k: r[k] for k in ("verdict", "reason")}} for r in rows}
        write(root / "character.json", c)
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description="Check a character folder step by step.")
    p.add_argument("folder", type=Path)
    p.add_argument("step", nargs="?", choices=STEPS, help="check one step only and write nothing")
    p.add_argument("--stamp", metavar="JSON", help="write step.json with these own fields, after the step's files are in place")
    p.add_argument("--review", nargs=3, metavar=("VERDICT", "BY", "REASON"), help="record what was seen in the pictures")
    p.add_argument("--run", action="append", default=[], metavar="MANIFEST", help="add the cost of a finished Artpipe run, good or thrown away")
    p.add_argument("--measure", type=int, metavar="COUNT", help="run the command after -- and record its cost; COUNT is how many pictures or shapes it makes")
    argv = list(sys.argv[1:] if argv is None else argv)
    command = argv[argv.index("--") + 1:] if "--" in argv else []
    a = p.parse_args(argv[:argv.index("--")] if "--" in argv else argv)
    if (a.stamp or a.review or a.run or a.measure is not None) and not a.step:
        p.error("name the step too")
    if (a.measure is None) != (not command):
        p.error("--measure COUNT needs a command after --")
    if a.measure is not None:
        return measure(a.folder, a.step, a.measure, command)
    for manifest in a.run:
        spend_run(a.folder, a.step, manifest)
    if a.stamp:
        stamp(a.folder, a.step, **json.loads(a.stamp))
    if a.review:
        if a.review[0] not in ("pass", "retry", "stop"):
            p.error("VERDICT is pass, retry or stop")
        review(a.folder, a.step, *a.review)
    rows = [check(a.folder, a.step)] if a.step else gather(a.folder)
    for r in rows:
        print(f"{r['step']}: {r['verdict']}. {r['reason']}")
    if a.step in (None, "2-layers", "6-objects"):
        for name, why in absent(a.folder).items():
            print(f"  {name}: {why}")
    if a.step in (None, "2-layers"):
        for name, gaps in unseen(a.folder).items():
            for view, why in gaps.items():
                print(f"  {name}: no picture of {view}, hidden on the figure: {why}. Its colour comes from the material beside it")
    return 0 if rows[-1]["verdict"] == "pass" else 1


if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()
    sys.exit(main())
