"""The whole garment from a picture in which the clothes over it are drawn back a little.

Where nothing shows how a garment goes on, its form is a guess. Here the whole view is drawn again with the
clothes that lie on it shorter or open, never taken off: everybody stays dressed. The garment's own seen
pixels say which of the pictures comes first. All of them are offered."""
import json
from pathlib import Path

import cv2 as cv
import numpy as np

import item_profile
import item_whole

WORTH = .02         # an open place of so much of what is known of a piece is worth a picture
LIES = .1           # a garment that covers less than this of the place is not what hides it
OUTLINE, PAINT = .9, .6     # a picture whose piece agrees less with what is seen may show another garment
ACROSS = .3          # so much of an arm between the two sides of a cover hangs in front of it
LENGTH = .04         # one garment ends at one height all around, but for so much of the figure
SLIT, HOLE = 15, .02  # a slit so many thousandths of the figure wide, or a hole of so much of a mark, is a flaw of the mark
FREED = .5          # what lay on it touches at most so much of the outline it touched before
TRIES = 3
UNSEEN = "not looked at"
LIMBS = ("arm", "forearm", "hand", "finger")


def guessed(covered, known, left):
    """Whether what is still open of a covered place is more than a picture of the same view already told.

    A mirrored or carried-on outline is less sure than a picture drawn for it."""
    sources = (covered or {}).get("outline_from", {})
    return left >= WORTH*max(1, known) and sum(sources.get(k, 0) for k in ("form", "between", "opposite")) >= WORTH*max(1, known)


def marked(row, folder, shape):
    """Everything that the marks of one view name as this garment."""
    names = {row["id"], *(row.get("take_off") or {}).get("parts", {}), *row.get("parts", ())}
    parts = [m for name in names if (m := item_profile.mask_at(Path(folder)/f"{name}.png")) is not None and m.shape == shape]
    return np.any(parts or [np.zeros(shape, bool)], axis=0)


ARM = {"id": "arm", "name": "the arm", "limb": True, "take_off": {"parts": {"arm": "forearm and hand"}}}


def limb_mark(folder, shape):
    limbs = [m for name in LIMBS if (m := item_profile.mask_at(Path(folder)/f"{name}.png")) is not None and m.shape == shape]
    return np.any(limbs or [np.zeros(shape, bool)], axis=0)


def crossed(cover, limb):
    """Whether an arm hangs in front of a cover, as from the side, and not free beside it, as from the front."""
    if not cover.any() or not limb.any():
        return False
    between = np.maximum.accumulate(cover, 1) & np.maximum.accumulate(cover[:, ::-1], 1)[:, ::-1]
    return bool((limb & between).sum() >= ACROSS*limb.sum())


def covers(rows, own, folder, place):
    """What lies over a place, a garment or an arm, by the marks in this view: what covers most first."""
    found = []
    size = int((limb_mark(folder, place.shape) & place).sum())
    if size >= LIES*place.sum():
        found.append((size, ARM))
    for row in rows:
        if row["id"] == own or row.get("kind") == "hair" or row.get("form") in ("hair", "beard"):
            continue
        size = int((marked(row, folder, place.shape) & place).sum())
        if size >= LIES*place.sum():
            found.append((size, row))
    return [row for _, row in sorted(found, key=lambda pair: -pair[0])]


def word(row):
    """The short words that find a garment in a picture."""
    parts = (row.get("take_off") or {}).get("parts") or {}
    return parts.get(row["id"]) or next(iter(parts.values()), row["name"])


def side(seen, cover):
    """Where the thing that covers a piece comes from: above, below or beside, by where the two lie on the figure."""
    if not cover.any() or not seen.any():
        return "beside"
    rows, others = np.flatnonzero(seen.any(1)), np.flatnonzero(cover.any(1))
    down = np.nonzero(cover)[0].mean()-np.nonzero(seen)[0].mean()
    if abs(down) <= .25*(max(rows[-1], others[-1])-min(rows[0], others[0])):
        return "beside"
    return "below" if down > 0 else "above"


def whole_mark(mark, one=1.):
    """A mark without the slits and holes that folds and shade leave in it. An arm in front of it stays out."""
    if mark is None:
        return None
    closed = cv.morphologyEx(mark.astype(np.uint8), cv.MORPH_CLOSE, item_profile.square(SLIT, one))
    count, holes, stats, _ = cv.connectedComponentsWithStats((closed == 0).astype(np.uint8), connectivity=4)
    small = stats[:, cv.CC_STAT_AREA] < HOLE*mark.sum()
    small[0] = False
    return (closed > 0) | small[holes]


def several(name):
    """Whether a name is spoken of as many: trousers are, a dress is."""
    last = name.split(" of ")[0].split(" with ")[0].strip().lower()
    return last.endswith("s") and not last.endswith("ss")


def told(row, angle):
    """What the caller says of a garment when nothing lies on it: for every view under "all", for one under its angle."""
    said = row.get("seen_whole") or {}
    said = {"all": said} if isinstance(said, str) else said
    return " ".join(text.strip().rstrip(".")+"." for key in ("all", str(angle)) if (text := str(said.get(key) or "")).strip())


def lengths(views, figures):
    """The lowest edge of one garment in each view as a share of the height of the figure, and whether they agree."""
    ends = {}
    for angle, solid in views.items():
        rows, body = np.flatnonzero(solid.any(1)), np.flatnonzero(figures[angle].any(1))
        if len(rows) and len(body):
            ends[angle] = round(float((rows[-1]-body[0]+1)/(body[-1]-body[0]+1)), 3)
    return ends, not ends or max(ends.values())-min(ends.values()) <= LENGTH


def words(row, over, where="above", take=0, say=""):
    """What the picture shows, said as it looks and not as something to do: a wish to change little changes nothing.

    The takes say it in two ways, because one model hears one of them and not the other."""
    name = row["name"]
    if over[0].get("limb"):
        return (f"The same person in the same place and the same view, but the arm is bent behind the back now and cannot be seen below the sleeve. "
                f"Where the forearm and the hand were, {name} can be seen whole, running on without a break to its real edge. "
                f"No hand, no arm, no skin and no shadow of them there. {say}{' ' if say else ''}The person stays fully dressed. Same face, clothes, colours, light and style.")
    arm = any(r.get("limb") for r in over)
    over = [r for r in over if not r.get("limb")]
    lie = " and ".join(r["name"] for r in over)
    many = len(over) > 1 or several(lie)
    if where == "above":
        state = (f"but {lie} {'are' if many else 'is'} much shorter now, rolled up in a neat cuff that ends far above {name}. "
                 f"Below the cuff, {name} can be seen whole, up to the topmost edge.")
        if take == 2:
            # Else what is worn beneath, a sock or a lining, is drawn over the edge that is asked for.
            state += (f" The upper edge of {name} closes all the way around, at the back as high as at the front. "
                      "What is worn beneath goes down into it and hides nothing of it.")
        if take % 2:
            return (f"Roll {lie} up, far above {name}. Now {name} can be seen fully, from the lowest to the topmost edge, nothing covers it. {say}{' ' if say else ''}"
                    f"The person stays fully dressed, {lie} {'stay' if many else 'stays'} on. Same place, pose, face, clothes, colours, light and style.")
    elif where == "below":
        state = (f"but {name} now {'hang' if row.get('pair') or several(name) else 'hangs'} loose on the outside over {lie}. "
                 "All of it can be seen, closed all the way down to its lowest edge and hem.")
        if arm:
            state += (f" The arm is bent behind the back now and cannot be seen below the sleeve. Where the forearm and the hand were, "
                      f"{name} can be seen whole. No hand, no skin and no shadow of them there.")
    else:
        state = (f"but {lie} {'are' if many else 'is'} wide open now and pushed far back to the sides. "
                 f"Between, {name} can be seen whole, from side to side.")
    return (f"The same person in the same place, {state} Nothing lies on {name}. {say}{' ' if say else ''}The person stays fully dressed, "
            f"{lie} {'stay' if many else 'stays'} on. Same pose, face, clothes, colours, light and style.")


def moved(over):
    """What the words draw back: the arm alone where one lies in front, else the garments. The rest stays where it is."""
    return [r["id"] for r in over if bool(r.get("limb")) == bool(over[0].get("limb"))]


def steps(row, over, picture, seed, where="above", tries=TRIES, say=""):
    """The drawings and, for each, the marks of the garment and of what was drawn back."""
    out = []
    for k in range(tries):
        out.append(dict(id=f"draw{k}", kind="edit", engine="klein", seed=(seed+4001*k) % 2147483647, prompt=words(row, over, where, k, say),
                        keep_source=False, input=str(picture)))
        out.append(dict(id=f"mark{k}", kind="segment", engine="sam3", input=f"@draw{k}", overlap="allow", clip_foreground="none",
                        parts={r["id"]: word(r) for r in (row, *over)}))
    return out


def touched(piece, other, one=1.):
    """How many pixels of the outline of a piece lie against something else."""
    piece = piece.astype(np.uint8)
    rim = (piece > 0) & (cv.erode(piece, np.ones((3, 3), np.uint8)) == 0)
    return int((rim & (cv.dilate(np.asarray(other).astype(np.uint8), item_profile.square(7, one)) > 0)).sum())


def goes_on(seen, front, shape, stay, one=1.):
    """How far a garment runs on past the edges at which something in front cut it off: 1 all along, 0 nowhere."""
    ring = (cv.dilate(seen.astype(np.uint8), item_profile.square(15, one)) > 0) & ~seen & front & ~stay
    return round(float((ring & shape).sum()/max(1, ring.sum())), 3)


def best(sheet, seen, front, takes, one=None, loose=False):
    """(the joined garment of every take as (name, picture, notes), what was found of each, the first of them or None).

    takes: (picture, mark of the garment in it, marks of what lay on it, marks of what was to be drawn back).
    What was to stay, as a sleeve beside an apron, may still touch the garment and says nothing against a picture.
    loose: the garment was to hang over what hid it, so the two still touch and only its running on counts.
    A take with a note is offered like any other. When nobody looks, only one without a note is taken by itself."""
    ranked, said = [], []
    unit = one or item_profile.unit(seen | front)
    before = touched(seen, front, unit)
    for index, (picture, shape, lying, back) in enumerate(takes):
        shape = whole_mark(shape, unit)
        if picture is None or shape is None or picture.shape[:2] != seen.shape or shape.shape != seen.shape:
            said.append("no picture of this size")
            continue
        shape = shape & ~lying
        if not (shape & seen).any():
            said.append("the garment is not where it was")
            continue
        left = round(touched(shape, back, unit)/max(1, before), 3)
        on = goes_on(seen, front, shape, lying & ~back, unit)
        image, facts = item_whole.whole(sheet, seen, picture, shape, front, one=one)
        grown = int(((image[..., 3] >= 128) & ~seen).sum())
        doubts = [text for holds, text in (
            (on < FREED or left > FREED and not loose, f"what lay on it still lies there ({left:.0%}), or it does not run on ({on:.0%})"),
            (facts["outline"] < OUTLINE, f"its outline is another one ({facts['outline']})"),
            (facts["colour"] < PAINT, f"its colour is another one ({facts['colour']})"),
            (not grown, "nothing hidden was made")) if holds]
        said.append(dict(score=facts["score"], outline=facts["outline"], colour=facts["colour"], made_pixels=grown, still_covered=left, goes_on=on,
                         notes=doubts))
        # Fine shading differs in every drawing of smooth cloth. It ranks the pictures.
        ranked.append((bool(doubts), -facts["score"], index, image, doubts+item_whole.notes(facts)))
    ranked.sort(key=lambda entry: entry[:3])
    return [(f"opened{index}", image, notes) for _, _, index, image, notes in ranked], said, None if not ranked or ranked[0][0] else ranked[0][2]


def read(root, results, step, name):
    """A mark that a finished marking step left, as true and false."""
    folder = Path(root)/results[step]
    folder = folder if folder.is_dir() else folder.parent
    path = next(iter(sorted(folder.rglob(f"{name}.png"))), None)
    return item_profile.mask_at(path) if path is not None else None


def results(log):
    path = Path(log)/"result.json"
    try:
        receipt = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return receipt.get("results") if receipt.get("ok") else None
