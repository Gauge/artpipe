"""Where to look first on a finished cutout: the edge is solved once more, and the places where that differs come first.

It never changes the cutout. The caller answers a place by its number."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from cutout_places import MASKS, MATTE, NUMBERS, SETTLED  # noqa: F401  (named here too)

KIND = "look here first"
MOST = 12           # places on the first page
SPOT = 112, 80      # width and height of a crop in source pixels
OPEN = 10           # pixels left open on both sides of the cut for the second solution
NEAR = 14           # a saved second cutout counts only this close to the cut, it may hold other things
APART = .4 * 255    # a smaller difference of alpha is a matter of taste
AROUND = 17         # side of the window in which a difference counts as one spot
REACH = 5           # a weaker difference this close to a strong one belongs to it
SMALL = 128         # below this many pixels a side the whole picture enlarged is page enough
NO_CARD = "solving the edge once more needs a graphics card"
WHO = {"edge": "the edge solved again", "second": "the second cutout"}


def solve_again(source, alpha, *, device="auto", work_dir=None):
    """The alpha ViTMatte finds when the source alone decides over a band on both sides of the cut."""
    from cutout_opinion import ROOM, _around
    import layer_matte

    if device == "cpu":
        raise RuntimeError(NO_CARD)

    guide = layer_matte.make_trimap(alpha / 255, OPEN)
    again = guide.copy()
    if not (guide == 128).any():
        return again
    rect = _around(guide == 128, ROOM)
    with TemporaryDirectory(prefix="cutout-look-", dir=work_dir) as work:
        src, tri, mask = (Path(work) / name for name in ("source.png", "trimap.png", "mask.png"))
        Image.fromarray(np.ascontiguousarray(source[rect][..., :3])).save(src)
        Image.fromarray(guide[rect]).save(tri)
        layer_matte.vitmatte([{"input": str(src), "trimap": str(tri), "out_mask": str(mask)}], device=device, card_only=True)
        if not mask.is_file():
            raise RuntimeError(NO_CARD)
        with Image.open(mask) as im:
            again[rect] = np.asarray(im.convert("L"))
    return np.minimum(again, source[..., 3]) if source.shape[-1] == 4 else again


def places(alpha, mattes, settled=None):
    """(up to twelve places where the other mattes differ most from the cutout, the strongest first, the matte that `other` takes there).

    `mattes` maps "edge" and "second" to an alpha. A place is every run of strong difference that its crop shows for
    the most part, each in its whole length, so no two places share a pixel. `settled` marks what keep has answered."""
    import cv2
    from cutout_questions import _box, _near

    h, w = alpha.shape
    wide, high = min(SPOT[0], w), min(SPOT[1], h)
    half = AROUND // 2
    solid, hard = alpha >= 128, not ((alpha > 0) & (alpha < 255)).any()
    apart = {name: matte.astype(np.int16) - alpha for name, matte in mattes.items()}
    if "second" in apart:
        apart["second"][~(_near(solid, NEAR) & _near(~solid, NEAR))] = 0
    total = np.zeros((h, w), np.float32)
    for change in apart.values():
        if settled is not None and settled.any():
            change[_near(settled, 3)] = 0
        spots = ndi.uniform_filter(ndi.binary_opening(np.abs(change) > APART, np.ones((2, 2))).astype(np.float32), AROUND, mode="constant")
        if spots.max() > 0:
            total += spots / spots.max()
    # Every run of strong difference with the weaker pixels next to it. Where two mattes disagree, the larger difference counts.
    kept, lost = (np.maximum.reduce([sign * change for change in apart.values()]) for sign in (-1, 1))
    runs, left = {}, np.zeros((h, w), bool)
    for sign, change, own in ((-1, kept, kept >= lost), (1, lost, lost > kept)):
        strong = own & (change > APART)
        if strong.any():
            away, labels = cv2.distanceTransformWithLabels((~strong).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_CCOMP)
            labels[~own | (away > REACH) | (change <= 0)] = 0
            runs[sign] = labels, strong, np.bincount(labels[strong]), ndi.find_objects(labels)
            left |= strong
    found, take = [], mattes["edge"].copy()
    while len(found) < MOST and total.max() > 1e-6:
        y, x = np.unravel_index(int(total.argmax()), total.shape)
        x0, top = (int(np.clip(at - size // 2, 0, room - size)) for at, size, room in ((x, wide, w), (y, high, h)))
        crop = np.s_[top:top + high, x0:x0 + wide]
        spot = np.s_[max(0, y - half):y + half + 1, max(0, x - half):x + half + 1]
        # One question for each place, so the stronger direction at the spot decides.
        sign = max(runs, key=lambda one: np.count_nonzero(runs[one][1][spot] & left[spot]))
        labels, strong, sizes, boxes = runs[sign]
        inside = np.bincount(labels[crop][strong[crop] & left[crop]], minlength=len(sizes))
        here = np.bincount(labels[spot][strong[spot] & left[spot]], minlength=len(sizes))
        # The runs at the spot, and what the crop shows of the others for the most part.
        chosen = np.flatnonzero((here > 0) | (inside > 0) & (2 * inside >= sizes))
        total[top + 4:top + high - 4, x0 + 4:x0 + wide - 4] = 0
        total[y, x] = 0
        if not len(chosen):
            continue
        mask = np.zeros_like(solid)
        for one in chosen:
            part = boxes[one - 1]
            run = labels[part] == one
            mask[part] |= run
            best = max(apart, key=lambda name: np.count_nonzero(sign * apart[name][part][run] > APART))
            take[part][run] = mattes[best][part][run]
        box = _box(mask)
        # What stands in this place asks no second time where it runs on past the crop.
        around = np.s_[max(0, box[1] - half):box[3] + half, max(0, box[0] - half):box[2] + half]
        left &= ~mask
        total[around][cv2.dilate(left[around].astype(np.uint8), np.ones((AROUND, AROUND), np.uint8)) == 0] = 0
        name = max(apart, key=lambda one: np.count_nonzero(sign * apart[one][mask] > APART))
        # A place that fits into a crop is shown whole.
        if box[2] - box[0] <= wide:
            x0 = min(max(x0, box[2] - wide), box[0])
        if box[3] - box[1] <= high:
            top = min(max(top, box[3] - high), box[1])
        crop = [x0, top, x0 + wide, top + high]
        found.append({"kind": KIND, "mask": mask, "pixels": int(mask.sum()), "box": box, "by": name, "kept": sign < 0, "crop": crop,
                      "hard": hard, "reason": reason(name, sign < 0, _long(box, crop), hard)})
    return found, take


def _long(box, crop):
    """The length of a place that is larger than its crop, or None."""
    return max((box[i + 2] - box[i] for i in (0, 1) if box[i + 2] - box[i] > crop[i + 2] - crop[i]), default=None)


def reason(name, kept, long, hard=False):
    line = (f"Kept here, but {WHO[name]} leaves it out. Ground: answer drop. "
            + ('Only a pale rim outside the outline: {"despill":"rims"} with this box.' if hard else "Ground between hair: answer other.") if kept else
            f"Left out here, but {WHO[name]} keeps it. If it belongs to the thing, answer other.")
    return line + (f" The place is {long} px long and this crop shows its worst part. An answer goes for all of it." if long else "")


def _whole(row, mask):
    from cutout_questions import _box

    return {**row, "mask": mask, "box": _box(mask), "pixels": int(np.count_nonzero(mask))}


def _shared(one, two):
    """How many pixels two places have in common."""
    (x0, y0, x1, y1), (a0, b0, a1, b1) = one["box"], two["box"]
    if max(x0, a0) >= min(x1, a1) or max(y0, b0) >= min(y1, b1):
        return 0
    both = np.s_[max(y0, b0):min(y1, b1), max(x0, a0):min(x1, a1)]
    return int(np.count_nonzero(one["mask"][both] & two["mask"][both]))


def share(offers, looks, take, second=None):
    """(the places of the sheet, those of the first page) without a pixel that two of them ask about.

    Where both ask about the same place it stands on both with one mask. Where the first page asks more than once within
    a place of the sheet, each of those is a place of its own, and what is left between them stays one too."""
    from cutout_opinion import TAKEN

    def grow(look, mask):
        if second is not None:
            new = mask & ~look["mask"]
            take[new] = second[new]
        look = _whole(look, look["mask"] | mask)
        return {**look, "reason": reason(look["by"], look["kept"], _long(look["box"], look["crop"]), look.get("hard"))}

    sheet, looks = [], dict(enumerate(looks))
    for offer in offers:
        whole, left = offer["kind"] in ("detached piece", TAKEN), offer["mask"]
        met = {i: shared for i, look in looks.items() if (shared := _shared(offer, look))}
        same = [i for i in sorted(met, key=met.get, reverse=True) if 2 * met[i] >= min(offer["pixels"], looks[i]["pixels"]) and "sheet" not in looks[i]
                and (looks[i]["kept"] or offer["kind"] != "possible opening")]
        if whole:
            for i in met.keys() - same[:1]:
                rest = looks[i]["mask"] & ~offer["mask"]
                looks[i] = _whole(looks[i], rest) if rest.any() else None
            if same:
                looks[same[0]], left = grow(looks[same[0]], offer["mask"]), None
            looks, same = {i: look for i, look in looks.items() if look}, same[:1]
        else:
            for i in met:
                left = left & ~looks[i]["mask"]
            if len(same) == 1 or same and np.count_nonzero(ndi.binary_opening(left, np.ones((3, 3)))) < 6:
                looks[same[0]], left = grow(looks[same[0]], left), None       # one place, or only a seam is left beside several
        for i in same:
            looks[i]["sheet"] = offer["kind"]
            sheet.append((i, offer))
        if left is not None and left.any():
            sheet.append((None, offer if left is offer["mask"] else _whole(offer, left)))
    # A later place may have taken a part of one that stands on both, or all of it.
    return [offer if i is None else {**looks[i], "kind": offer["kind"], "reason": offer["reason"]}
            for i, offer in sheet if i is None or i in looks], list(looks.values())


def joined(offers, looks):
    """The saved places of both pages for an answer, each once. One that stands on both knows what the sheet asked there."""
    from cutout_opinion import TAKEN

    on_sheet, on_page = {row["id"]: row for row in offers}, {row["id"]: row for row in looks}
    rows = []
    for oid, row in {**on_sheet, **on_page}.items():
        if oid in on_sheet and oid in on_page:
            offer = on_sheet[oid]
            mask = offer["mask"] | row["mask"]
            row = _whole({**row, "sheet": offer["kind"]}, mask)
            if offer["kind"] in ("detached piece", TAKEN):
                row["kind"] = offer["kind"]
        rows.append(row)
    return rows


def known(cutout_path, shape):
    """The numbers that earlier steps gave out: {"last": the highest one, "places": those open now, "stood": where each one stood}."""
    from cutout import _load_saved_offers

    rows = joined(_load_saved_offers(cutout_path, shape), saved(cutout_path, shape, None)[0])
    return {"last": max([_doc(cutout_path).get("last_number", 0), *(int(row["id"][1:]) for row in rows)]), "places": rows,
            "stood": _stood(Path(cutout_path).parent, shape)}


def _stood(folder, shape):
    if (folder / NUMBERS).is_file():
        with Image.open(folder / NUMBERS) as im:
            if im.size == shape[::-1]:
                return np.array(im).astype(np.uint16)
    return np.zeros(shape, np.uint16)


def remember(dest, rows, stood):
    """Keep where each number stood last, so that a place that comes back has the number it had."""
    for row in rows:
        stood[row["mask"]] = int(row["id"][1:])
    if stood.any():
        Image.fromarray(stood).save(dest / NUMBERS)


def number(places, known):
    """(the places with a number each, the highest number ever given). A place that had one before keeps it."""
    last, given, pairs = known["last"], {}, []
    stood = known.get("stood")
    sizes = np.bincount(stood.ravel()) if stood is not None else []
    for i, new in enumerate(places):
        found = {}
        if stood is not None:
            x0, y0, x1, y1 = new["box"]
            here = np.bincount(stood[y0:y1, x0:x1][new["mask"][y0:y1, x0:x1]])
            found = {f"P{one}": (int(here[one]), int(sizes[one])) for one in np.flatnonzero(here) if one}
        found.update({old["id"]: (shared, old["pixels"]) for old in known["places"] if (shared := _shared(new, old))})
        pairs += [(shared / (new["pixels"] + size - shared), -i, oid) for oid, (shared, size) in found.items()
                  if 2 * shared >= min(new["pixels"], size)]
    for _, i, oid in sorted(pairs, reverse=True):
        if -i not in given and oid not in given.values():
            given[-i] = oid
    rows = []
    for i, place in enumerate(places):
        if i not in given:
            last += 1
            given[i] = f"P{last}"
        rows.append({**place, "id": given[i], "number": int(given[i][1:])})
    return rows, last


def write(dest, rows, take):
    """Save the numbered places beside the cutout and return what cutout.json says of them."""
    if rows:
        labels = np.zeros(take.shape, np.uint16 if max(row["number"] for row in rows) > 255 else np.uint8)
        for row in rows:
            labels[row["mask"]] = row["number"]
        Image.fromarray(labels).save(dest / MASKS)
        Image.fromarray(take).save(dest / MATTE)
    keys = ("id", "number", "kind", "box", "crop", "pixels", "by", "kept", "reason")
    return [{key: row[key] for key in keys} | ({"hard": True} if row.get("hard") else {}) for row in rows]


def _doc(cutout_path):
    try:
        return json.loads((Path(cutout_path).parent / "cutout.json").read_text())
    except (FileNotFoundError, ValueError):
        return {}


def saved(cutout_path, shape, second):
    """(open places of the first page of an earlier step, each with the matte that `other` takes, a mask of what keep settled)."""
    folder, doc = Path(cutout_path).parent, _doc(cutout_path)
    settled = np.zeros(shape, bool)
    if Path(cutout_path).name.startswith("cutout-") and Path(cutout_path).name != doc.get("offers_for"):
        return [], settled
    if (folder / SETTLED).is_file():
        with Image.open(folder / SETTLED) as im:
            if im.size == shape[::-1]:
                settled = np.asarray(im.convert("L")) >= 128
    for x0, y0, x1, y1 in doc.get("looked_at", []):         # the boxes of an earlier version
        settled[y0:y1, x0:x1] = True
    rows = doc.get("look_first", [])
    if not rows or not all((folder / name).is_file() for name in (MASKS, MATTE)):
        return [], settled
    with Image.open(folder / MASKS) as masks, Image.open(folder / MATTE) as matte:
        labels, take = np.asarray(masks), np.asarray(matte.convert("L"))
    if labels.shape != shape:
        return [], settled
    # An earlier version counted the masks from 1 and saved the edge alone.
    return [{"number": int(row["id"][1:]), **row, "mask": labels == row.get("number", i),
             "matte": second if row["by"] == "second" and "number" not in row and second is not None else take}
            for i, row in enumerate(rows, 1)], settled
