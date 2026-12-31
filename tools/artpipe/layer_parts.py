"""One thing taken apart: found alone and enlarged, so that a knob or a hub is large enough to be seen."""
from pathlib import Path

import cv2 as cv
import numpy as np

import layer_own
from layer_discover import AT_ONCE, BODY, PARTS

SIDE = 1008          # the segmenter's own size: a canvas is brought to it
TILE = .55           # of the thing's box, so that two tiles share a tenth
REF_SIDE = 1024.0    # longer canvas side (px) where SMALLEST keeps its 24-px value
SMALLEST = 24        # px at REF_SIDE a part must have (scales with canvas area)


def _smallest(shape):
    return max(6, round(SMALLEST * (max(shape) / REF_SIDE) ** 2))
WHOLE = .9           # of the thing: that is the thing itself
HOLDS = .8           # least share of a find that lies on the thing
ALONE = .3           # the same on grey, where nothing else can be meant: the finder fills the gaps of a lattice
ONE = .85            # overlap from which two finds are one part: a sail and its cloth share .75
SURE = .5            # least vote for a part no caller asked for
ASKED = .3           # least vote for a part the caller asked for
NEAR = .012             # of a canvas: a find that ends this close to its edge was cut by it
AGREE = .8           # least share of a detached patch, and of the part itself, that a second canvas must hold too
LOOSE = .3           # of a part's largest piece: a smaller detached patch needs another witness, a larger one is seen as well as the rest
WIDE = .6            # least likeness in width of the two ends beside a cover, for them to run on into each other
LONG = 2.            # times as long as wide, from which a piece has a direction
ALONG = .94          # cosine (20 degrees) up to which two directions are one
TWICE = .5, .8       # of the wide find, and of the narrow one: the narrow lies in the wide one and fills it, one part seen twice
SCRAP = .1            # of a part's outline: with less of it left a part is none, where at least two others hold as much each
SAME = .75            # overlap from which a find a tile cut off is the same part, as far as the tile shows it
JOINED = .7          # largest step in colour between a piece and the rest of its part, of the one to what lies outside
SOFT = 6             # the same where nothing lies outside, in Lab
FAINT = .15          # the same for the best find of a caller's word that would else go without; it is marked `faint`


def canvases(rgb, mask, *, context=False):
    """(name, box in the picture, picture) of a thing alone on grey (or in surrounding RGB when `context=True`)."""
    x0, y0, x1, y1 = layer_own.box(mask)
    if context:
        pad = max(64, int(.45 * max(x1 - x0, y1 - y0)))
        x0, y0, x1, y1 = max(0, x0 - pad), max(0, y0 - pad), min(mask.shape[1], x1 + pad), min(mask.shape[0], y1 + pad)
        yield "alone", (x0, y0, x1, y1), rgb
        return
    pad = int(.12*max(x1-x0, y1-y0))+8
    x0, y0, x1, y1 = max(0, x0-pad), max(0, y0-pad), min(mask.shape[1], x1+pad), min(mask.shape[0], y1+pad)
    alone = np.where(mask[..., None], rgb, 128).astype(np.uint8)
    width, height = x1-x0, y1-y0
    yield "alone", (x0, y0, x1, y1), alone
    for k in range(4):
        left, top = x0+int((k % 2)*(1-TILE)*width), y0+int((k//2)*(1-TILE)*height)
        yield f"tile{k}", (left, top, min(x1, left+int(np.ceil(TILE*width))), min(y1, top+int(np.ceil(TILE*height)))), rgb


def look_for(rgb, things, workdir, *, priority=1, segment=None):
    """Finds of parts for each of `things` ({"mask", "words", "whole", "figure"}), in one model load: a list per thing of
    `word`, `source`, `score`, `canvas`, `mask` (0..1, in the picture's own pixels) and `cut` by a tile's edge.

    Each word of the caller's is also asked as part of `whole`: a bare "cap" found nothing, "cap of the windmill" did."""
    from PIL import Image
    from layer_discover import once

    if segment is None:
        from segment import segment_batch as segment
    batch, where = [], []
    for n, thing in enumerate(things):
        norm = lambda s: " ".join(str(s).lower().split())
        words_raw, whole = thing["words"], thing.get("whole")
        seen_w, words = set(), []
        for w in words_raw:
            nw = norm(w)
            if nw and nw not in seen_w:
                seen_w.add(nw)
                words.append(nw)
        whole_n = norm(whole) if whole else ""
        asked = [(w, w, "caller") for w in words]
        asked += [(f"{w} of the {whole_n}", w, "caller") for w in words if whole_n and whole_n not in w and f"{w} of the {whole_n}" not in seen_w]
        if not thing.get("only"):
            asked += [(w, w, "vocabulary") for w in (BODY if thing.get("figure") else PARTS) if w not in seen_w]
        for name, at, picture in canvases(rgb, thing["mask"], context=bool(thing.get("context"))):
            if thing.get("only") and name != "alone":
                break
            part = Image.fromarray(picture[at[1]:at[3], at[0]:at[2]])
            scale = SIDE/max(part.size)
            path = Path(workdir)/f"{n}-{name}.png"
            part.resize((max(1, round(part.width*scale)), max(1, round(part.height*scale))), Image.LANCZOS).save(path)
            for k in range(0, len(asked), 8):
                batch.append({"image": str(path), "out": str(Path(workdir)/f"{n}-{name}"/f"{k:03d}"),
                              "parts": {f"w{k+i:03d}": once(w) for i, (w, _, _) in enumerate(asked[k:k+8])}})
                where.append((n, asked, name, at))
    found = [[] for _ in things]
    for step, (n, asked, name, at), doc in zip(batch, where, segment(
            batch, engine="sam3", mask_mode="soft", overlap="allow", clip_foreground="none", instances=True, priority=priority) if batch else ()):
        for part in doc["parts"]:
            _, word, source = asked[int(part["name"][1:])]
            for row in (part.get("instances") or [part]) if part.get("found") else ():
                with Image.open(Path(step["out"])/row["mask"]) as im:
                    found[n].append(on_picture(np.asarray(im.convert("L"), np.float32)/255, at, things[n]["mask"], word=word, source=source,
                                               score=float(row.get("score") or row.get("confidence") or 0), canvas=name))
    return found


def on_picture(soft, at, thing, **more):
    """A find of a canvas laid back on the picture, and whether the canvas cut it off inside the thing."""
    x0, y0, x1, y1 = at
    part = cv.resize(soft, (x1-x0, y1-y0), interpolation=cv.INTER_AREA)
    rows, columns = layer_own.nonzero_window(part)
    win = np.s_[y0+rows.start:y0+rows.stop, x0+columns.start:x0+columns.stop]
    out = layer_own.place(part[rows, columns], thing.shape, win)
    return dict(more, mask=out, at=tuple(at), cut=_cut(layer_own.above(out), thing, at))


def _cuts(hard, thing, at):
    """Sides (left, top, right, bottom as 0 to 3) at which a canvas ends inside the thing just where the find does, or a hair before it."""
    x0, y0, x1, y1 = at
    v, h = (max(2, int(np.ceil(NEAR*side))) for side in (y1-y0, x1-x0))
    edges = (
        (np.s_[y0:y1, x0:min(x1, x0+h)], np.s_[y0:y1, max(0, x0-3):x0], 1),
        (np.s_[y0:min(y1, y0+v), x0:x1], np.s_[max(0, y0-3):y0, x0:x1], 0),
        (np.s_[y0:y1, max(x0, x1-h):x1], np.s_[y0:y1, x1:x1+3], 1),
        (np.s_[max(y0, y1-v):y1, x0:x1], np.s_[y1:y1+3, x0:x1], 0),
    )
    return {k for k, (line, beyond, across) in enumerate(edges)
            if np.count_nonzero((hard[line] & thing[line]).any(axis=across) & thing[beyond].any(axis=across)) > 2}


def _cut(hard, thing, at):
    return bool(_cuts(hard, thing, at))


def stitched(finds, thing):
    """The finds, and beside them those a border between two canvases cut in two: one word, alike where the canvases overlap."""
    out = list(finds)
    for side in (0, 1):                     # beside each other first, then the rows of two one below the other
        cut = [(f, _cuts(f["mask"] > .5, thing, f["at"])) for f in out if f["cut"] and f.get("at")]
        for one, a in cut:
            for two, b in cut:
                if one["word"] != two["word"] or side+2 not in a or side not in b:
                    continue
                p, q = one["at"], two["at"]
                if not p[side] < q[side] < p[side+2] < q[side+2] or p[1-side] != q[1-side] or p[3-side] != q[3-side]:
                    continue
                win = np.s_[max(p[1], q[1]):min(p[3], q[3]), max(p[0], q[0]):min(p[2], q[2])]
                x, y = one["mask"][win] > .5, two["mask"][win] > .5
                if np.count_nonzero(x & y) < max(8, AGREE*np.count_nonzero(x | y)):
                    continue
                mask = layer_own.lean(np.maximum(one["mask"], two["mask"]))
                mask[win] = (one["mask"][win]+two["mask"][win])/2
                at = (min(p[0], q[0]), min(p[1], q[1]), max(p[2], q[2]), max(p[3], q[3]))
                out.append(dict(one, mask=mask, at=at, score=min(one["score"], two["score"]), canvas=f"{one['canvas']}+{two['canvas']}",
                                cut=_cut(mask > .5, thing, at)))
    return out


def choose(finds, thing, lab=None):
    """Parts from finds: what several canvases or words see alike is one part. Returns parts and what was dropped, with why."""
    size, use, told, cut = int(thing.sum()), [], [], []
    floor_px = _smallest(thing.shape)
    for f in finds:
        hard = layer_own.above(f["mask"])
        area, held = int(hard.sum()), int((hard & thing).sum())
        why = ("cut by a tile" if f["cut"] else "too small" if held < (SMALLEST if f["source"] == "caller" else floor_px) else "not on the thing" if held < (ALONE if f["canvas"] == "alone" else HOLDS)*area
               else "the thing itself" if held > WHOLE*size
               else "no sure outline" if (f["mask"] > .8).sum() < layer_own.SURE*(f["mask"] > .2).sum() else None)
        if why:
            if f["cut"] and f["score"] >= SURE and f.get("at"):
                cut.append(dict(f, hard=layer_own.lean(hard & thing), box=layer_own.box(hard)))
            told.append(dict(word=f["word"], why=why, source=f["source"], box=layer_own.box(hard) if area else None))
            continue
        hard = layer_own.lean(hard & thing)
        at = layer_own.box(hard)
        if _scattered(hard, at, held):
            told.append(dict(word=f["word"], why="scattered patches", source=f["source"], box=at))
            continue
        use.append(dict(f, hard=hard, area=held, box=at, **_closed(hard, at)))
    groups = []
    for f in sorted(use, key=lambda f: -f["score"]):
        best = max(groups, key=lambda g: iou(f, g[0]), default=None)
        if best is not None and iou(f, best[0]) >= ONE:
            best.append(f)
        else:
            groups.append([f])
    parts, spare = [], {}
    for g in groups:
        canvas = {}
        for f in g:
            canvas[f["canvas"]] = max(canvas.get(f["canvas"], 0), f["score"])
        vote = 1-np.prod([1-min(.95, v) for v in canvas.values()])
        # Of finds alike the finest canvas has the best edge.
        best = max(g, key=lambda f: (f["canvas"] not in ("alone", "picture"), f["score"]))
        known = next((f for f in g if f["canvas"] == "picture"), None)
        if known is not None and lab is not None and crisp(lab, known) >= crisp(lab, best):
            best = known                    # asked again it came out no better
        if lab is not None and (len(g) > 1 or any(f["word"] in {k["word"] for k in g} for f in cut)):
            best = agreed(lab, best, g, cut)
        spoken = [f for f in g if f["source"] != "unnamed"]         # a thing nobody named takes the name of a part that is the same
        said = max((f for f in spoken if f["source"] == "caller"), key=lambda f: f["score"],
                   default=next((f for f in spoken if f["canvas"] == "picture"), (spoken or g)[0]))
        part = dict(word=said["word"], source=said["source"], words={f["word"]: f["score"] for f in reversed(spoken)}, score=float(vote),
                    mask=best["hard"], soft=best["mask"], area=best["area"], box=best["box"], role=None, called=None,
                    twice=twice(best, use))
        # What the picture's own search held as a thing stays one: asked again inside something larger it may not get lost.
        if any(f["canvas"] == "picture" for f in g) or vote >= (ASKED if said["source"] == "caller" else SURE):
            parts.append(part)
        elif said["source"] == "caller" and vote >= FAINT and vote > spare.get(said["word"], part)["score"]-1e-9:
            spare[said["word"]] = part
        else:
            told.append(dict(word=said["word"], why="too unsure", source=said["source"], box=part["box"], value=round(float(vote), 2)))
    heard = {w for p in parts for w in p["words"]}
    parts += [dict(p, faint=True) for w, p in spare.items() if not any(f" {h}".endswith(f" {w}") for h in heard)]
    lies = layer_own.inside(parts)
    keep = []
    for i, p in enumerate(parts):           # a word for several parts, like the four sails, is none
        held = [j for j in range(len(parts)) if j != i and lies[j, i] >= HOLDS and parts[j]["area"] < ONE*p["area"]]
        filled = np.any([parts[j]["mask"] & p["mask"] for j in held], axis=0).sum() if len(held) > 1 else 0
        if filled >= WHOLE*p["area"]:
            told.append(dict(word=p["word"], why="a group", score=p["score"], source=p["source"], mask=p["mask"], box=p["box"]))
        else:
            keep.append(p)
    for p in keep:                          # what a part lies on: the smallest larger one that holds it
        on = [o for o in keep if o is not p and o["area"] > p["area"] and np.count_nonzero(o["mask"] & p["mask"]) >= HOLDS*p["area"]]
        p["on"] = min(on, key=lambda o: o["area"], default=None)
    return keep, told


def _scattered(mask, at, area):
    """Reject sparse sprays without a substantial component, even with a confident word."""
    x0, y0, x1, y1 = at
    if area >= .2 * (x1 - x0) * (y1 - y0):
        return False
    count, _, stats, _ = cv.connectedComponentsWithStats(mask[y0:y1, x0:x1].astype(np.uint8), connectivity=8)
    return count >= 5 and int(stats[1:, cv.CC_STAT_AREA].max()) < .25 * area


def agreed(lab, best, group, witnesses=()):
    """`best` with the pieces other finds of the same part have more, or without those they lack, where the picture says so:
    a piece belongs to it when the step in colour to the rest of the part is smaller than the one to what lies outside.
    So a sail one canvas saw cut off at the roof gets its inner arm back. Where colour does not settle it the canvases vote,
    `witnesses` too: finds a tile cut off, for what lies within the tile."""
    others = sorted((f for f in group if f is not best and f["score"] >= SURE), key=lambda f: -f["score"])[:4]
    seen_by = [*group, *(f for f in witnesses if _same_within(f, best))]
    others += [f for f in seen_by if f is not best and f["score"] >= ASKED and not any(f is o for o in others)][:4] if len(seen_by) > 2 else []
    hard = best["hard"]
    for other in others:
        x0, y0, x1, y1 = (f(a, b) for f, a, b in zip((min, min, max, max), best["box"], other["box"]))
        win = np.s_[max(0, y0-4):y1+4, max(0, x0-4):x1+4]
        a, b, seen = hard[win], other["hard"][win], lab[win]
        if other["cut"]:                    # it says nothing about what lies beyond its tile
            beyond = np.ones(hard.shape, bool)
            beyond[other["at"][1]:other["at"][3], other["at"][0]:other["at"][2]] = False
            b = b | a & beyond[win]
        thick = cv.morphologyEx((a ^ b).astype(np.uint8), cv.MORPH_OPEN, np.ones((3, 3), np.uint8))
        # A line that stands out from what both hold, like a spoke, is none of the rim by which any two outlines differ.
        fine = (a ^ b) & (thick == 0) & ~layer_own.grow(a & b, 2)
        for piece, line in (*((p, False) for p in layer_own.apart(thick > 0, SMALLEST)), *((p, True) for p in layer_own.apart(fine, SMALLEST))):
            if piece[a].any() and piece[b].any():
                continue
            zone = layer_own.window(piece, piece.shape, 5)
            it, one, two = piece[zone], a[zone], b[zone]
            rest, out = one & two & ~it, ~(one | two)
            inner, outer = _step(seen[zone], it, rest), _step(seen[zone], it, out)
            if inner is None and line and rest.any():           # it meets the rest only with its end
                inner = float(np.linalg.norm(np.median(seen[zone][it], 0)-np.median(seen[zone][rest], 0)))
            if inner is None:
                continue
            mine = inner < JOINED*outer if outer is not None else inner < SOFT
            if outer is not None and (max(inner, outer) < 1.5*SOFT or JOINED*outer <= inner <= outer/JOINED):
                whole = np.zeros(hard.shape, bool)
                whole[win] = piece
                mine = _vote(whole, seen_by) > 0
            if mine != bool(piece[a].any()):
                if hard is best["hard"]:
                    hard = hard.copy()
                region = hard[win]
                grown = layer_own.grow(piece, 3 if line else 1) & (b if mine else a) & ~(a & b)
                region[grown] = mine
                a = region
    if hard is best["hard"]:
        return best
    return dict(best, hard=hard, mask=layer_own.lean(np.where(hard, np.maximum(best["mask"], .51), np.minimum(best["mask"], .49)), np.float32),
                area=int(np.count_nonzero(hard)), box=layer_own.box(hard))


def _same_within(find, best):
    """Whether a find a tile cut off is this part as far as the tile shows it."""
    x0, y0, x1, y1 = find["at"]
    a, b = find["hard"][y0:y1, x0:x1], best["hard"][y0:y1, x0:x1]
    return np.count_nonzero(a & b) >= max(SMALLEST, SAME*np.count_nonzero(a | b))


def _vote(piece, finds):
    """Scores of the finds that hold a piece less those of the ones that saw it and do not."""
    size, total = np.count_nonzero(piece), 0.
    for f in finds:
        x0, y0, x1, y1 = f.get("at") or (0, 0, *piece.shape[::-1])
        if np.count_nonzero(piece[y0:y1, x0:x1]) >= WHOLE*size:
            total += f["score"] if np.count_nonzero(piece & f["hard"]) >= .5*size else -f["score"]
    return total


def _step(seen, a, b):
    """Difference of colour between the bands of two neighbours along their common border, or None where they hardly meet."""
    near_a, near_b = layer_own.grow(b, 4) & a, layer_own.grow(a, 4) & b
    if np.count_nonzero(near_a) < 8 or np.count_nonzero(near_b) < 8:
        return None
    return float(np.linalg.norm(np.median(seen[near_a], 0)-np.median(seen[near_b], 0)))


def crisp(lab, find):
    """How well an outline follows an edge of the picture: mean step in colour across it, two pixels to either side."""
    x0, y0, x1, y1 = find["box"]
    win = np.s_[max(0, y0-4):y1+4, max(0, x0-4):x1+4]
    mask, seen = find["hard"][win], lab[win]
    total = count = 0
    for axis in (0, 1):
        a, b = (mask[1:], mask[:-1]) if axis == 0 else (mask[:, 1:], mask[:, :-1])
        at = np.argwhere(a != b)
        if not len(at):
            continue
        one, two = at.copy(), at.copy()
        one[:, axis] = np.minimum(one[:, axis]+3, mask.shape[axis]-1)
        two[:, axis] = np.maximum(two[:, axis]-2, 0)
        total += float(np.minimum(np.linalg.norm(seen[tuple(one.T)]-seen[tuple(two.T)], axis=1), 30).sum())
        count += len(at)
    return total/max(1, count)


def twice(best, finds):
    """Where a find of another canvas shows the same part. What the picture's own search settled needs no second look."""
    if best["canvas"] == "picture":
        return best["hard"]
    out = np.zeros_like(best["hard"])
    for f in finds:
        if f["canvas"] != best["canvas"] and np.count_nonzero(f["hard"] & best["hard"]) >= AGREE*max(f["area"], best["area"]):
            out |= f["hard"]
    return out


def _closed(hard, at):
    """The outline without its holes: a lattice seen through is the same part as the one seen solid."""
    x0, y0, x1, y1 = at
    solid = np.zeros((y1-y0, x1-x0), np.uint8)
    edges, _ = cv.findContours(hard[y0:y1, x0:x1].astype(np.uint8), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)
    cv.drawContours(solid, edges, -1, 1, cv.FILLED)
    return dict(solid=solid > 0, filled=int(solid.sum()))


def iou(a, b):
    """Overlap of the closed outlines of two finds."""
    x0, y0, x1, y1 = max(a["box"][0], b["box"][0]), max(a["box"][1], b["box"][1]), min(a["box"][2], b["box"][2]), min(a["box"][3], b["box"][3])
    if x1 <= x0 or y1 <= y0 or min(a["filled"], b["filled"]) < ONE*max(a["filled"], b["filled"]):
        return 0.
    one, two = (f["solid"][y0-f["box"][1]:y1-f["box"][1], x0-f["box"][0]:x1-f["box"][0]] for f in (a, b))
    both = np.count_nonzero(one & two)
    return both/(a["filled"]+b["filled"]-both)


def search(rgb, rows, wanted, workdir=None, *, priority=1):
    """{thing: finds of its parts} for `wanted` ({thing: words}), `AT_ONCE` things a job so that others get in between."""
    import tempfile

    out, names = {}, list(wanted)
    for k in range(0, len(names), AT_ONCE):
        some = names[k:k+AT_ONCE]
        by_name = {r["name"]: r for r in rows}
        things = [{"mask": group(rows, n), "words": _said(wanted[n]), "whole": by_name[n]["word"],
                   "figure": by_name[n].get("role") == "character"} for n in some]
        with tempfile.TemporaryDirectory(prefix="layerparts-", dir=workdir) as tmp:
            out.update(zip(some, look_for(rgb, things, tmp, priority=priority)))
    return out


def pooled(rgb, finds, masks):
    """{thing: finds} where a tile's find that lies on another of the things counts there as well, as a canvas of its own."""
    boxes = {n: layer_own.box(m) for n, m in masks.items() if m.any()}
    finds = {n: stitched(f, masks[n]) if n in boxes else f for n, f in finds.items()}
    out = {n: list(f) for n, f in finds.items()}
    for name, some in finds.items():
        if name not in boxes:
            continue
        for f in some:
            if f["canvas"] == "alone":
                continue
            hard = f["mask"] > .5
            if not hard.any():
                continue
            area, at = np.count_nonzero(hard), layer_own.box(hard)
            for other, to in boxes.items():
                if other == name or at[2] <= to[0] or at[0] >= to[2] or at[3] <= to[1] or at[1] >= to[3]:
                    continue
                win = np.s_[at[1]:at[3], at[0]:at[2]]
                if np.count_nonzero(hard[win] & masks[other][win]) >= HOLDS*area and not _cut(hard, masks[other], f["at"]):
                    out[other].append(dict(f, source="vocabulary", cut=False, canvas=f"{name}:{f['canvas']}"))
    return out


def _said(words):
    return [w["say"] if isinstance(w, dict) else w for w in words]


def group(rows, name):
    """The mask of a thing with all it carries."""
    out = np.zeros_like(rows[0]["mask"])
    for r in [r for r in rows if r["name"] == name]+carried(rows, name):
        x0, y0, x1, y1 = r.get("box") or layer_own.box(r["mask"])
        out[y0:y1, x0:x1] |= r["mask"][y0:y1, x0:x1]
    return out


def take_apart(rgb, rows, name, words, depth, finds, *, reserved=()):
    """`rows` with the thing `name` as its parts. What no part holds stays the thing's own; every pixel keeps one owner.

    What the thing already carried (`parent`) comes along as further finds, so that nothing is held twice. New rows carry
    `of`, the thing, and `parent`, the part they lie on. A word may be {"say", "role"}: role `effect` names what is seen
    through, like a pane. Returns the rows and what was dropped."""
    specs = {" ".join(str(w["say"]).lower().split()): w for w in words if isinstance(w, dict)}
    thing = next(r for r in rows if r["name"] == name)
    held, mask = carried(rows, name), group(rows, name)
    known = [dict(word=r["word"], source=r["source"], score=float(r.get("score") or .9), canvas="picture", cut=False,
                  mask=layer_own.lean(np.maximum(r["soft"]*r["mask"], r["mask"]*.51), np.float32)) for r in held]
    parts, told = choose([*finds, *known], mask, layer_own.to_lab(rgb))
    if not parts:
        return rows, told
    body = dict(thing, mask=mask, soft=mask.astype(np.float32), area=int(mask.sum()), box=layer_own.box(mask))
    owner = layer_own.partition(rgb, [body, *parts], depth)
    owner[~mask] = -1
    around = np.full(mask.shape, -1, np.int32)          # what lies before a part need not belong to the thing
    for k, r in enumerate(rows):
        if r is not thing and not any(r is h for h in held) and r.get("role") not in ("scene", "shadow", "reflection"):
            around[r["mask"] & ~mask] = len(parts)+1+k
    told += loose(parts, owner, around, depth)
    for k, part in enumerate(parts, 1):     # others hold it but for a scrap: its outline is their container, no part of its own
        mine, others = owner == k, np.bincount(owner[part["mask"] & (owner > 0)], minlength=len(parts)+1)
        others[k] = 0
        if 0 < np.count_nonzero(mine) < SCRAP*part["area"] and np.count_nonzero(others >= SCRAP*part["area"]) > 1:
            owner[mine] = 0
    seen_twice(parts, owner)
    one_part(rgb, parts, owner, around, depth)
    claim_remainder(owner, parts, depth, rgb=rgb)
    out, taken = [], ({r["name"] for r in rows}-{h["name"] for h in held}) | set(reserved)
    for k, part in enumerate(parts, 1):
        outline, part["mask"] = part["mask"], layer_own.lean(owner == k)
        if not part["mask"].any():
            told.append(dict(word=part["word"], why="others hold all of it", score=part["score"], source=part["source"], mask=outline, box=layer_own.box(outline)))
            continue
        word = part["word"].removeprefix(f"{thing['word']} ")
        base = layer_own.named(f"{name}_{word}")
        part["name"] = next(n for n in (base, *(f"{base}_{i}" for i in range(2, 999))) if n not in taken)
        taken.add(part["name"])
        out.append(part)
    for part in out:
        on = part.pop("on")
        part.pop("twice")
        while on is not None and "name" not in on:      # its carrier kept no pixel
            on = on["on"]
        spec = specs.get(" ".join(str(part["word"]).lower().split()), {})
        part.update(of=name, parent=on["name"] if on else name, whole=part["mask"],
                    role=spec.get("role") or "object", role_source="caller" if spec.get("role") else "default",
                    **measured(part["mask"], depth))
        part.update({k: spec[k] for k in ("part", "stratum") if spec.get(k) is not None})
        if spec.get("parent") in taken and spec["parent"] != part["name"]:
            part["parent"] = spec["parent"]
        if part.pop("faint", False):
            part["open"] = [{"check": "part", "at": [int(v) for v in part["box"]], "tried": 1,
                             "say": f"found faintly ({part['score']:.2f}) and only for the word {part['word']}: look at its outline"}]
        for other in part.pop("asks", ()):
            if "name" in other:
                part.setdefault("open", []).append({"check": "part", "at": [int(v) for v in other["box"]], "tried": 1,
                                                    "say": f"{other['name']} is like it and only nearer things lie between: one part or two?"})
    rest = layer_own.lean(owner == 0)
    if rest.any():
        base = f"{name}_rest"
        rest_name = next(n for n in (base, *(f"{base}_{i}" for i in range(2, 999))) if n not in taken)
        out.insert(0, dict(thing, name=rest_name, parent=name, rest_of=name, mask=rest, whole=rest,
                           soft=layer_own.lean(np.where(rest, thing["soft"], 0), np.float32),
                           words={}, **measured(rest, depth)))
    return [r for r in rows if r is not thing and not any(r is h for h in held)] + out, told


def _between(owner, around, depth, a, b, mine, count, *, far_a=None, box_a=None, need_ends=True):
    """`layer_own.bridge` for two pieces, within a window that holds both. Also returns that window. The thing itself (0)
    and its parts up to `count` cover only where they stand clearly nearer: to join, planks between two hinges are no
    cover, nor a face between brows; to keep a patch of one find, any part that lies between is reason enough."""
    ba = box_a if box_a is not None else layer_own.mask_box(a)
    bb = layer_own.mask_box(b)
    if ba is None or bb is None:
        return (1., 0., None, np.s_[0:0, 0:0])
    x0, y0, x1, y1 = min(ba[0], bb[0]), min(ba[1], bb[1]), max(ba[2], bb[2]), max(ba[3], bb[3])
    win = np.s_[max(0, y0-8):y1+8, max(0, x0-8):x1+8]
    seen = np.where(owner[win] >= 0, owner[win], around[win])
    near = depth[win]
    cache = {}
    def deep_of(k):
        val = cache.get(k)
        if val is None:
            val = float(np.median(near[seen == k])) - (.04 if k <= count else 0)
            cache[k] = val
        return val
    aw = a[win]
    return (*layer_own.bridge(aw, b[win], seen, near, deep_of, mine,
                              far_a=far_a[win] if far_a is not None else None, need_ends=need_ends), win)


def loose(parts, owner, around, depth):
    """Put unsupported patches back in the figure’s rest. Returns what was taken."""
    told = []
    for k, part in enumerate(parts, 1):
        pieces = sorted(layer_own.apart(owner == k), key=lambda m: -np.count_nonzero(m))
        if len(pieces) < 2:
            continue
        whole = pieces[0].copy()
        waiting = pieces[1:]
        big_n = np.count_nonzero(pieces[0])
        while True:                                     # a patch may hang on another that is held
            far_whole, whole_box = None, None
            kept = []
            for p in waiting:
                pn = np.count_nonzero(p)
                if pn >= LOOSE * big_n or np.count_nonzero(p & part["twice"]) >= AGREE * pn:
                    kept.append(p)
                    continue
                if far_whole is None:
                    far_whole = layer_own.from_mask(whole)
                    whole_box = layer_own.mask_box(whole)
                if _between(owner, around, depth, whole, p, {k}, 0, far_a=far_whole, box_a=whole_box, need_ends=False)[0] >= layer_own.COVERED:
                    kept.append(p)
            if not kept:
                break
            for p in kept:
                whole |= p
            waiting = [p for p in waiting if not any(p is q for q in kept)]
        for p in waiting:
            owner[p] = 0
            told.append(dict(word=part["word"], why="a loose patch one canvas saw", source=part["source"], box=layer_own.box(p),
                             value=round(np.count_nonzero(p)/np.count_nonzero(pieces[0]), 2)))
    return told


def claim_remainder(owner, parts, depth=None, *, rgb=None, orders=()):
    """Assign only a continuous thin edge with local paint and front-side evidence."""
    from layer_leftovers import claim_edges
    return claim_edges(owner, parts, depth, rgb, orders)


def seen_twice(parts, owner):
    """One part found narrow and wide is one part. Where a part of the same word lies in another, fills most of it and leaves it
    but an edge along itself, that edge goes, in place, to the part that lies there."""
    size = np.bincount(owner[owner > 0], minlength=len(parts)+1)
    for k, wide in enumerate(parts, 1):
        if not size[k]:
            continue
        inside = np.bincount(owner[wide["mask"] & (owner > 0)], minlength=len(parts)+1)
        inside[k] = 0
        j = int(inside.argmax())
        if inside[j] < max(TWICE[0]*np.count_nonzero(wide["mask"]), TWICE[1]*size[j]) or size[k] >= size[j] or not set(wide["words"]) & set(parts[j-1]["words"]):
            continue
        win = layer_own.window(wide["mask"] | (owner == k) | (owner == j), owner.shape, 2)
        mine, other = owner[win] == k, owner[win] == j
        thick = layer_own.from_mask(~np.pad(other, 1)).max()
        if layer_own.from_mask(other)[mine].max() <= max(2.5, .5*thick):
            owner[win][mine] = j
            size[j], size[k] = size[j]+size[k], 0


def one_part(rgb, parts, owner, around, depth):
    """Join, in place, parts that are the two sides of one part behind a nearer bar: like in colour and depth, nothing but
    nearer things between them, and running on into each other (`runs`).

    Two that only look alike, like two legs behind one bag, stay two; the row then asks whether they are one."""
    lab, done = layer_own.to_lab(rgb), set()
    while True:
        best = None
        for i in range(1, len(parts)+1):
            for j in range(i+1, len(parts)+1):
                one, two = parts[i-1], parts[j-1]
                if (i, j) in done:
                    continue
                same_word = bool(set(one["words"]) & set(two["words"]))
                done.add((i, j))
                a, b = owner == i, owner == j
                if not a.any() or not b.any():
                    continue
                if not same_word and min(axis(a)[1], axis(b)[1]) < LONG:
                    continue
                share, length, ends, win = _between(owner, around, depth, a, b, {i, j}, len(parts))
                if ends is None or length < 1.5 or share < layer_own.COVERED or length > max(_long(a), _long(b)):
                    continue
                colour, step = layer_own.alike(lab[win], depth[win], *ends)
                if colour > layer_own.JOIN_COLOUR or step > layer_own.JOIN_DEPTH:
                    continue
                fits = runs(a, b, ends)
                if fits and _hub(parts, owner, {i, j}, a, b, win, ends, length):
                    fits = None
                if fits:
                    if best is None or colour < best[0]:
                        best = colour, i, j
                elif fits is False and same_word:
                    one.setdefault("asks", []).append(two)
        if best is None:
            break
        _, i, j = best
        if (parts[j-1]["source"] == "caller", parts[j-1]["area"]) > (parts[i-1]["source"] == "caller", parts[i-1]["area"]):
            i, j = j, i
        one, two = parts[i-1], parts[j-1]
        owner[owner == j] = i
        one.update(words={**two["words"], **one["words"]}, soft=layer_own.lean(np.maximum(one["soft"], two["soft"])), area=one["area"]+two["area"],
                   joined=[*one.get("joined", ()), two["box"]], score=max(one["score"], two["score"]))
        for p in parts:                                 # what lay on the one now lies on both
            if p["on"] is two:
                p["on"] = one if p is not one else two["on"]
        done = {d for d in done if i not in d and j not in d}


def _long(mask):
    x0, y0, x1, y1 = layer_own.box(mask)
    return max(x1-x0, y1-y0)


def axis(mask):
    """Direction (unit x, y) in which a piece is longest, and how many times longer than across."""
    at = np.argwhere(mask)[:, ::-1].astype(float)
    if len(at) < 3:
        return np.array([1., 0.]), 1.
    values, ways = np.linalg.eigh(np.cov(at.T))
    return ways[:, 1], float(np.sqrt(max(values[1], 1e-9)/max(values[0], .08)))


def runs(a, b, ends):
    """Whether two pieces run on into each other: the ends face each other over their width, and a long piece points at the
    other. False when a long one lies across the way, like legs side by side; None when the ends do not even face."""
    pa, pb = (np.argwhere(m)[:, ::-1] for m in ends)
    way = pb.mean(0)-pa.mean(0)
    if not way.any():
        return None
    way = way/np.hypot(*way)
    across = np.array([-way[1], way[0]])
    (a0, a1), (b0, b1) = (np.percentile(p @ across, (2, 98)) for p in (pa, pb))
    if min(a1, b1)-max(a0, b0) < WIDE*max(a1-a0, b1-b0, 1):
        return None
    turns = [abs(float(way @ d)) for d, ratio in map(axis, (a, b)) if ratio >= LONG]
    return not turns or min(turns) >= ALONG or (False if max(turns) < .5 else None)


def _hub(parts, owner, pair, a, b, win, ends, length):
    """Whether more long parts of the word meet at the same cover from other sides: spokes at a hub, sails at a cap. Those end there."""
    words = set(parts[min(pair)-1]["words"])
    middle = (np.argwhere(ends[0]).mean(0)+np.argwhere(ends[1]).mean(0))[::-1]/2+(win[1].start, win[0].start)
    way = np.argwhere(b).mean(0)[::-1]-np.argwhere(a).mean(0)[::-1]
    way = way/max(np.hypot(*way), 1e-9)
    for k, other in enumerate(parts, 1):
        if k in pair or not words & set(other["words"]):
            continue
        mask = owner == k
        if not mask.any():
            continue
        line, ratio = axis(mask)
        at = np.argwhere(mask)[:, ::-1]-middle
        near = np.hypot(*at.T).min()
        # What lies on the middle itself is the cover, like a post of the same word as its rails.
        if ratio >= LONG and abs(float(line @ way)) < ALONG and .25*length+1 < near <= 1.5*length+4:
            return True
    return False


def carried(rows, name):
    """Rows that lie in or on the thing `name`, those the caller says belong to it, and what lies on those."""
    thing = next(r for r in rows if r["name"] == name)
    near = layer_own.grow(thing["mask"], 3)
    held = thing.get("holds")
    if held is None:
        held = holds(thing, rows)
    out = [r for r in rows if r["name"] in held and not r.get("parent") and not r.get("of") and (r["mask"] & near).any()]
    names = {name, *(r["name"] for r in out)}
    while more := [r for r in rows if r.get("parent") in names and r["name"] not in names]:
        out += more
        names |= {r["name"] for r in more}
    return out


def holds(thing, rows):
    """Names of the things the caller says are `of` this one."""
    return [r["name"] for r in rows if r is not thing and r.get("role") not in ("shadow", "reflection") and r.get("part_of") in (thing["word"], thing["name"])]


def measured(mask, depth):
    values = depth[mask]
    return dict(area=int(mask.sum()), box=layer_own.box(mask), depth=[round(float(np.percentile(values, q)), 3) for q in (10, 90)])
