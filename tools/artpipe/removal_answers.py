"""Which answer of a removal comes first, which neighbours the drawings lost, and the pictures of the questions."""
import re

import cv2
import numpy as np

import removal_tone

WIDE = 3.0          # per cent of the picture changed beside the removed place: a draft base like that is not offered first
OTHER = "another one of the kind"
LOST = .15          # per cent of the picture with other detail that is worth another answer


def leaves(source, image, aside):
    """{"changed", "lost"}: per cent of the picture that `image` changes beside the removed place, and what of it has other detail."""
    size = removal_tone._canvas(source.shape[:2], 640)
    unit = max(size) / 640
    a, b = (removal_tone._lab(removal_tone._small(x, size)) for x in (source, image))
    off = removal_tone._small(aside.astype(np.float32), size) > .05
    off = cv2.dilate(off.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    changed = (np.linalg.norm(a - b, axis=2) > 12) & ~off
    lost = changed & ~removal_tone._same_detail(a, b, unit)
    return {"changed": round(100 * float(changed.mean()), 2), "lost": round(100 * float(lost.mean()), 2)}


def _stands(row):
    """Whether the thing itself, or a named part of it, still stands. An outline that shows, or a neighbour that stayed, is another matter."""
    import layer_fill_shared

    if row.get("base") == "draft":
        return ((row.get("base_details") or {}).get("raw_target") or {}).get("gone") is False
    return any(n in ("thing_stayed", "leftover_piece") or n.startswith(("No clear change", "what lies in the box"))
               for n in layer_fill_shared.still_there(row))


def first(candidates, proposed):
    """(id of the answer to offer first, why another one than `proposed`). Every row has its `leaves` and `without`.

    `without`: the neighbours that are gone in this answer. The usual choice stands unless it takes much more of the picture than
    another answer that removes the thing as well."""
    import layer_fill_shared

    rows = {row["id"]: row for row in candidates}
    chosen = rows.get(proposed)
    if chosen is None:
        return proposed, None
    own, missed = chosen["leaves"], len(chosen["without"])
    remains = lambda row: ((row.get("findings") or {}).get("thing_gone") or {}).get("remaining_share", 0)  # noqa: E731
    as_good = [row for row in candidates if row is not chosen and not layer_fill_shared._hole_colour(row) and (_stands(chosen) or not _stands(row))]
    # What is lost counts first. Of equal answers another join of the same drawing comes before another drawing.
    order = lambda row: (len(row["without"]), round(row["leaves"]["lost"], 1), row.get("raw_draft") != chosen.get("raw_draft"),  # noqa: E731
                         round(row["leaves"]["changed"], 1) if own["changed"] > WIDE else 0,
                         row.get("join_variant") == "tight", bool((row.get("tone_drift") or {}).get("fitted")))
    if own["changed"] > WIDE:
        better = [row for row in as_good if row["leaves"]["changed"] <= .5 * own["changed"]]
    elif chosen.get("base") != "draft":
        better = [row for row in as_good if row.get("base") != "draft" and remains(row) <= remains(chosen) + .03
                  and (len(row["without"]) < missed and row["leaves"]["lost"] <= own["lost"] + .05
                       or own["lost"] > LOST and row["leaves"]["lost"] <= .6 * own["lost"] and len(row["without"]) <= missed)]
    elif (chosen.get("tone_drift") or {}).get("fitted") and own["lost"] > LOST:   # its tone could be fitted, its detail not
        better = [row for row in as_good if row["leaves"]["lost"] <= .5 * own["lost"] and len(row["without"]) <= missed]
    else:
        better = []
    if not better and (chosen.get("tone_drift") or {}).get("fitted"):   # a drawing that kept the tone by itself comes before a fitted one
        better = [row for row in as_good if not (row.get("tone_drift") or {}).get("fitted") and row.get("base") == chosen.get("base")
                  and row.get("join_variant") == chosen.get("join_variant") and len(row["without"]) <= missed
                  and row["leaves"]["lost"] <= own["lost"] + .05 and row["leaves"]["changed"] <= own["changed"] + .3]
    if not better:
        return proposed, None
    best = min(better, key=order)
    told = lambda row: (f"changes {row['leaves']['changed']:g} % of the picture beside the removed place"  # noqa: E731
                        + (f" and is without {', '.join(row['without'])}" if row["without"] else "")
                        + (", and its tone had to be fitted" if (row.get("tone_drift") or {}).get("fitted") else ""))
    return best["id"], f"{proposed} is not offered first: it {told(chosen)}. {best['id']} {told(best)}."


def _box(mask):
    ys, xs = np.nonzero(mask)
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def _share(a, b):
    """The part of the smaller box that lies in the other."""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    small = min((x[2] - x[0]) * (x[3] - x[1]) for x in (a, b))
    return max(0, w) * max(0, h) / max(1, small)


def neighbours(outlines, folder, removed, shape, label=None):
    """[(name, number, mask)] of the outlines that the same search found beside the thing, none twice and none that holds it."""
    from pathlib import Path

    import layer_fill_shared

    found = []
    for row in outlines:
        if row.get("role") in ("target", "overlap", "goes_too") or not row.get("mask"):
            continue
        path = Path(row["mask"])
        path = path if path.is_absolute() else Path(folder) / path
        if not path.is_file():
            continue
        mask = layer_fill_shared._as_mask_bool(path, shape)
        size = int(mask.sum())
        shared = int((mask & removed).sum())
        if size < 64 or shared > .5 * size or shared > .5 * removed.sum():
            continue
        if any((mask & other).sum() > .7 * min(size, other.sum()) for _, _, other in found):
            continue
        name = re.sub(r" #\d+$", "", str(row.get("name") or row.get("label") or "a thing"))
        found.append((OTHER if label and name.casefold() == str(label).casefold() else name, row.get("number"), mask))
    return found


def lost(source, candidates, near, removed, pixel_art=False):
    """({drawing: picture}, [{"name", "number", "box", "mask", "drawings", "every"}]): what stood beside the thing and is gone in the drawings themselves,
    whatever a join has put back since."""
    import removal_base
    import seam_cut

    drawings, seen = {}, []
    for row in candidates:
        if row.get("base") == "draft":
            drawings[row["raw_draft"]] = row
    for raw, row in drawings.items():
        plate, available = removal_base._load_plate(source, row, pixel_art)
        far = available & (cv2.distanceTransform((~removed).astype(np.uint8), cv2.DIST_L2, 5) > max(13, .03 * max(removed.shape)))
        plate, _ = removal_base._tone(source, plate, far & seam_cut.tone_pairs(source, plate, far))
        gone = [(name, number, mask, _box(mask)) for name, number, mask in near
                if removal_base._lost_outline(source, plate, mask & ~removed, available)
                and _mostly_gone(source, plate, mask & ~removed & available)]
        gone += [(place.get("name") or "a thing", None, None, list(place["box"])) for place in (row.get("base_details") or {}).get("places") or ()
                 if place["kind"] == "missing"]
        for name, number, mask, box in gone:
            old = next((one for one in seen if _share(one["box"], box) >= .6), None)
            if old is None:
                seen.append({"name": name, "number": number, "box": box, "mask": mask, "drawings": [raw]})
            elif raw not in old["drawings"]:
                old["drawings"].append(raw)
    for one in seen:
        one["every"] = len(one["drawings"]) == len(drawings)
    size = lambda one: (one["box"][2] - one["box"][0]) * (one["box"][3] - one["box"][1])  # noqa: E731
    plates = {raw: removal_base._load_plate(source, row, pixel_art)[0] for raw, row in drawings.items()}
    return plates, sorted((one for one in seen if size(one) >= .0002 * removed.size), key=lambda one: (not one["every"], -size(one)))


def gone_here(source, image, drawing, one):
    """Whether the neighbour `one`, gone in `drawing`, is gone in this answer too."""
    x0, y0, x1, y1 = one["box"]
    win = np.s_[y0:y1, x0:x1]
    far = lambda picture: np.abs(source[win].astype(np.int16) - picture[win]).max(axis=2) > 28  # noqa: E731
    was = far(drawing)
    if one["mask"] is not None:
        was &= one["mask"][win]
    return bool(was.any() and far(image)[was].mean() >= .5)


def _mostly_gone(source, plate, mask):
    """A leaf that shifted a little has changed paint too; one that is gone has other paint over most of it."""
    if not mask.any():
        return False
    return float((np.abs(source.astype(np.int16) - plate).max(axis=2) > 28)[mask].mean()) >= .4


def where(box, target):
    """Where `box` lies as seen from `target`, in words."""
    x, y = ((box[0] + box[2] - target[0] - target[2]) / 2, (box[1] + box[3] - target[1] - target[3]) / 2)
    side = [("above" if y < 0 else "below") if abs(y) > .4 * abs(x) else "", ("left of" if x < 0 else "right of") if abs(x) > .4 * abs(y) else ""]
    return " and ".join(word for word in side if word) or "beside"


def question(source, drawing, answer, box, path):
    """Save source | drawing | first answer round `box`, twice its size or 420 pixels high."""
    from PIL import Image, ImageDraw

    h, w = source.shape[:2]
    pad = max(24, round(.35 * max(box[2] - box[0], box[3] - box[1])))
    x0, y0, x1, y1 = max(0, box[0] - pad), max(0, box[1] - pad), min(w, box[2] + pad), min(h, box[3] + pad)
    scale = min(2.0, 420 / max(y1 - y0, .75 * (x1 - x0)))
    size = (max(1, round((x1 - x0) * scale)), max(1, round((y1 - y0) * scale)))
    sheet = Image.new("RGB", (3 * size[0] + 12, size[1] + 18), "#252930")
    draw = ImageDraw.Draw(sheet)
    for k, (word, image) in enumerate((("source", source), ("drawing", drawing), ("first answer", answer))):
        x = k * (size[0] + 6)
        sheet.paste(Image.fromarray(image[y0:y1, x0:x1]).resize(size, Image.Resampling.LANCZOS), (x, 18))
        draw.text((x + 3, 3), word, fill="white")
        draw.rectangle((x + (box[0] - x0) * scale, 18 + (box[1] - y0) * scale, x + (box[2] - x0) * scale, 18 + (box[3] - y0) * scale), outline="#40ecff")
    path.parent.mkdir(exist_ok=True)
    sheet.save(path)
    return sheet


def keep_words(gone, target):
    """The sentence for a fresh drawing that names what has to stay."""
    named = [one for one in gone if one["name"] not in ("a thing", "a source thing")]
    said = [f"the other one {where(one['box'], target)} it" if one["name"] == OTHER else f"the {re.sub(r' #\d+$', '', one['name'])} {where(one['box'], target)} it" for one in named]
    if len(named) < len(gone):
        said.append("everything that stands " + " and ".join(dict.fromkeys(where(one["box"], target) + " it" for one in gone if one not in named)))
    said = list(dict.fromkeys(said))
    return f"Keep {', '.join(said[:4])} exactly in place, and complete the part of each that was hidden behind it." if said else ""
