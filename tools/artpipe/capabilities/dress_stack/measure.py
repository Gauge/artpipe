"""Read geometry decisions from the staged sheet; do not change the reviewed row."""

import json
import re
from six_steps import way
from capabilities.objectfit.sits import sits

import numpy as np
import trimesh
from PIL import Image

from capabilities.objectfit.character import staged
from capabilities.garmentextract.marks import file_marks, load_mesh
from capabilities.objectfit.core import placed_from_marks, place_pair, drawing_scores


ANGLES = ("000", "090", "180", "270")


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def beard_fullness(root, key):
    outside = {}
    for a in ("000", "090", "270"):
        base = root / "3-base" / f"cut_{a}.png"
        outline = root / "2-layers" / key / f"outline_{a}.png"
        if base.exists() and outline.exists():
            beard = np.asarray(Image.open(outline).convert("RGBA"))[:, :, 3] > 127
            skin = np.asarray(Image.open(base).convert("RGBA"))[:, :, 3] > 127
            if beard.any():
                outside[a] = round(float(np.mean(~skin[beard])), 4)
    return outside


def lock_direction(folder):
    path = folder / "line.json"
    line = read(path)
    for lock in line.get("locks", {}).values():
        views = lock["views"]
        lock["hang_on_back"] = any(views.get("180", [])) and not any(views.get("000", []))
        if lock["hang_on_back"]:
            lock["height_view"] = "180"
        elif any(views.get("000", [])) and any(views.get("090", []) + views.get("270", [])):
            lock.update(style="loose", height_view="000")
    save(path, line)
    return {k: v["hang_on_back"] for k, v in line.get("locks", {}).items()}


def footprint(mask, projected):
    """Position and span as fractions of the standing body height."""
    y, x = np.nonzero(mask)
    height = max(1, np.ptp(projected[:, 1]))
    offset = abs(x - np.median(projected[:, 0]))
    return [(np.median(y)-projected[:, 1].min())/height, np.ptp(x)/height,
            np.ptp(y)/height, np.median(offset)/height]


def anatomical_span(mask, landmarks):
    """Compare registered edges with this rig's head, shoulder, elbow and wrist lines."""
    required = {"head", "neck_01", "upperarm_l", "upperarm_r", "hand_l", "hand_r", "lowerarm_l", "lowerarm_r"}
    if not required <= landmarks.keys():
        return {}
    y, x = np.where(mask)
    left, right = sorted(landmarks["upperarm_"+side][0] for side in "lr")
    neck_x, neck_y = landmarks["neck_01"]
    shoulder = np.mean([landmarks["upperarm_"+side][1] for side in "lr"])
    head = landmarks["head"][1]
    elbow = np.mean([landmarks["lowerarm_"+side][1] for side in "lr"])
    wrist = any(x.min() <= px <= x.max() and y.min() <= py <= y.max()
                for joint, (px, py) in landmarks.items()
                if joint.startswith(("hand_", "index_", "middle_", "thumb_", "pinky_")))
    # Profiles collapse the shoulder span and cannot distinguish a ring from a cape.
    result = {"hands": bool(wrist and y.min() > elbow)}
    if right-left > abs(neck_y-head) and x.min() < neck_x < x.max():
        result["neck"] = bool(head < y.min() <= neck_y <= y.max() < shoulder
                              and left < x.min() and x.max() < right)
        result["shoulders"] = bool(y.min() <= shoulder <= y.max() < elbow
                                   and x.min() <= left and right <= x.max())
    return result


def classify(root, rows):
    from band_surface import project

    cam = read(root / "4-model/camera.json")
    with np.load(root / "4-model/model.npz") as body:
        xyz = body["points"][body["piece"] == 0]
        names = list(body["joints"])
        places = body["joint_places"]
        hip = body["joint_places"][list(body["joints"]).index("pelvis")]
    hip_y = project(hip[None], cam, "0")[0][0, 1]
    projections = {a: project(xyz, cam, str(int(a)))[0].round().astype(int) for a in ANGLES}
    joints = {a: dict(zip(names, project(places, cam, str(int(a)))[0])) for a in ANGLES}
    measured = {}
    waists = []
    band_ids = {r["id"] for r in rows if r.get("form") == "band"}
    for row in rows:
        key = row["id"]
        folder = root / "2-layers" / key
        hits, bottom, ease, spans = {}, {}, {}, {}
        # Use the registered visible patch for small torso fittings.
        if row["kind"] == "hard" and not row.get("pair") and (not row.get("with") or row["with"] in band_ids):
            patches = {}
            for a in ANGLES:
                path = root / "2-layers/_work/00-dressed/labels" / a / (key + ".png")
                if not path.exists():
                    path = folder / f"removed_{a}.png"
                if path.is_file():
                    mask = np.asarray(Image.open(path).convert("L")) > 127
                    if mask.sum() >= 16:
                        patches[a] = mask
            sizes = [footprint(mask, projections[a]) for a, mask in patches.items()]
            if sizes and all(max(width, length) < .14 and offset < .25
                             for _, width, length, offset in sizes):
                row["surface_mount"] = True
                row["visible_marks"] = list(patches)
                for a, mask in patches.items():
                    Image.fromarray(mask).save(folder / f"mount_{a}.png")
        for a, xy in projections.items():
            p = folder / f"object_{a}.png"
            if not p.exists():
                continue
            mask = np.asarray(Image.open(p).convert("RGBA"))[:, :, 3] > 127
            if not mask.any():
                continue
            spans[a] = anatomical_span(mask, joints[a])
            x, y = xy.T
            ok = (x >= 0) & (x < mask.shape[1]) & (y >= 0) & (y < mask.shape[0])
            h = xyz[ok][mask[y[ok], x[ok]], 1]
            if len(h):
                hits[a] = round(float(np.mean(h >= hip[1])), 3)
            base = root / "3-base" / f"cut_{a}.png"
            if base.is_file():
                skin = np.asarray(Image.open(base).convert("RGBA"))[:, :, 3] > 127
                span = mask.sum(axis=1)
                body = skin.sum(axis=1)
                valid = (span > 0.5 * span.max()) & (body > 0) & (np.arange(len(body)) > hip_y)
                if valid.any():
                    ease[a] = round(float(np.median(span[valid] / body[valid])), 3)
            bottom[a] = int(np.where(mask)[0].max())
            if row.get("form") == "band" and row.get("role") not in ("strap","straps") and "cross" not in row.get("role", row.get("name", "")):
                waists.append(float(np.argmax(mask.sum(1))))
        measured[key] = dict(above_hips=hits, bottom=bottom, spans=spans, width_ratio_below_hip=ease)
    waist = min(hip_y, float(np.median(waists))) if waists else hip_y
    upper = lower = None
    for row in reversed(rows):
        key = row["id"]
        name = row.get("role") or re.split(r"\b(?:with|over|under|and|from|that)\b",
                        (key.replace("_", " ") + " " + row.get("name", "")).lower())[0]
        route = way(dict(row, name=name, id=name) if row.get("role") and not row.get("openings") else row, rows)
        form = row.get("form")
        rec = measured[key]
        votes = rec["above_hips"]
        high = np.median(list(votes.values())) if votes else 1
        spans = list(rec["spans"].values())
        def supported(region):
            votes = [v[region] for v in spans if region in v]
            return bool(votes and sum(votes) > len(votes)/2)

        seat = sits(row.get("fit_kind", row.get("kind")))
        if form == "limb":
            row.update(kind="hard", fit_kind="forearm" if high > 0.5 else "foot")
        elif form == "close":
            row["hands"] = seat == "hand" or supported("hands")
        elif form == "beard":
            rec["outside_head"] = beard_fullness(root, key)
            row["full"] = sum(value > .05 for value in rec["outside_head"].values()) >= 2
            row.update(kind="close_hair", form="close", fitted=True)
        elif form == "band":
            row.update(fitted=True, trunk=name not in ("strap","straps") and "cross" not in name)
        elif form == "hair":
            if row.get("hair_guides") != "auto" and (root / "2-layers" / key / "line.json").is_file():
                rec["back_locks"] = lock_direction(root / "2-layers" / key)
        elif route == "shape" and (row.get("neck_band") or supported("neck")):
            row.update(neck_band=True,form="close",hands=False)
        elif route == "shape" and (seat == "shoulders" or
                (row["kind"] == "cloth" and supported("shoulders") and not row.get("pair"))):
            row.update(form="shoulder_band", fit_kind="shoulders", shoulder_panels=True, over=upper)
            rec["profile_shift_source"] = "unshifted calibrated camera"
        elif route == "wrap" or form == "wrap":
            coverage = "upper" if high > 0.5 else "lower"
            row.update(form="wrap", coverage=coverage)
            if coverage == "upper":
                upper = key
                if (np.median(list(rec["bottom"].values())) if rec["bottom"] else 0) > waist:
                    row.update(hem_mode="none", smooth_chest=True)
                    if lower:
                        row["trim"] = {lower: "hem"}
            else:
                lower = key
                row["loose"] = bool(np.median(list(rec["width_ratio_below_hip"].values()) or [1]) > 1.1)
    belt = next((r["id"] for r in rows if r.get("trunk")), None)
    shaft = next((r["id"] for r in rows if r.get("fit_kind") == "foot"), None)
    for row in rows:
        # A wrap, band or strand is painted during construction. Calibrate
        # only imported raw shapes, never already painted objects.
        row["tone"] = not row.get("fitted") and row.get("kind") == "hard"
        if row.get("loose"):
            if shaft:
                row["gather_to"] = shaft
            labels = root / "2-layers/_work/00-dressed/labels"
            registered = (labels / "000" / (row["id"] + ".png")).is_file()
            row["section_from"] = "dressed-" + row["id"] if registered else row["id"]
            measured[row["id"]]["section_source"] = "dressed labels" if registered else "registered garment masks"
            if upper:
                row["visible_hem_from"] = upper
        if row.get("coverage")=="upper" and "hem_mode" not in row and lower:
            # A lower layer removed before this shirt covers its hem.
            if next(i for i,r in enumerate(rows) if r["id"]==lower)<rows.index(row):
                row["belt_from"] = lower
        if "hem_mode" in row and belt:
            row.update(belt_from=belt, hem_from=row["id"])
        if row.get("fit_kind") == "foot" and lower:
            row["trim"] = {lower: "shaft", "body": "shaft"}
        if row.get("fit_kind") == "forearm" and upper:
            row["trim"] = {upper: "wrist"}
        if row.get("form") == "hair" and upper:
            row["over"] = next((r["id"] for r in rows if r.get("fit_kind") == "shoulders"), upper)
    save(
        root / "measures.json",
        dict(
            source="model skin projected through 4-model cameras into object alpha",
            waist=waist,
            hits=measured,
            rows=rows,
        ),
    )


def select(root, row, skipped=None):
    skipped = {} if skipped is None else skipped
    key = row["id"]
    folder = root / "6-objects" / key
    candidates = sorted((folder / "_shape").glob("**/color.glb")) or sorted(
        (folder / "_shape").glob("**/surface.glb")
    )
    if not candidates:
        raise ValueError("No raw shape is available.")
    trial = root / "2-layers" / "candidate.json"
    row["object_source"] = str(candidates[0].relative_to(folder))
    save(trial, dict(layers=[row]))
    _, marks, items, _ = staged(trial, root)
    doc = file_marks(marks)
    cam, mark = doc["camera"], doc["pieces"][key]
    from capabilities.objectfit.front_match import choose, colour_distance

    scores, ways = {}, []
    for path in candidates:
        try:
            mesh = load_mesh(path)
        except (ValueError, OSError) as exc:
            skipped[str(path.relative_to(folder))] = str(exc)
            continue
        side = items[0].get("mirror_side")
        if row.get("surface_mount"):
            if mesh.extents[2] > 0.50 * mesh.extents[0]:
                skipped[str(path.relative_to(folder))] = "Depth exceeds half the width."
                continue
        for i in range(8 if not side and row["kind"] == "hard" and not row.get("surface_mount") else 1):
            turn = trimesh.transformations.rotation_matrix(i % 4 * np.pi / 2, [0, 1, 0])
            if i >= 4:
                turn[:, 0] *= -1
            source = mesh.copy().apply_transform(turn)
            if side:
                placed, _ = place_pair(source, cam, mark, side, items[0].get("turn_degrees", 0), uniform=True)
            else:
                placed, _ = placed_from_marks(source, cam, mark, uniform=True)
            visible = drawing_scores(placed, cam, mark)
            overlaps = [v["iou"] for a, v in visible.items() if mark["masks"][a].any()]
            if not overlaps:
                skipped[f"{path.relative_to(folder)}/{i}"] = "No visible registered marks."
                continue
            score = float(np.mean(overlaps))
            ways.append((path, i, source, placed))
            scores[f"{path.relative_to(folder)} turn {i % 4 * 90} mirror {i >= 4}"] = score
    if not scores:
        raise ValueError("No readable raw donor was found.")
    path, i, source, _ = ways[choose(
        list(scores.values()), lambda n: colour_distance(ways[n][3], cam, root/"2-layers"/key), [w[1] >= 4 for w in ways])]
    if i:
        path = folder / "oriented.glb"
        source.export(path)
    row["object_source"] = str(path.relative_to(folder))
    return scores
