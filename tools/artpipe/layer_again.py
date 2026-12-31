"""A second look at a picture, where it is asked for: what is worth one, splits and joins on offer, and its quarters enlarged."""
from pathlib import Path

import numpy as np
from scipy import ndimage

import layer_own
import layer_parts

SEEN = .5            # least score of a thing found only in an enlarged quarter
NEW = .5             # largest share of it that may lie on things already known
FULL = .7            # share of a thing that several finds of its own word in one quarter must fill to be what it is made of
SMALL = .12          # of the picture's longer side: a thing no longer than this was seen with few pixels
EVEN = .25           # least size of a piece, of the largest one, for the two to be perhaps two things
LIES = .02           # largest step of depth to the ground of what lies on it: a pot before a wall has more
MOST = 12            # things named for a second look, and offers made
JOIN_MOST = 6        # most likely join offers shown in the preview and offer list
SIDE = 1008          # the segmenter's own size


def quarters(width, height, share=layer_parts.TILE):
    """Four boxes that overlap in the middle."""
    wide, high = int(np.ceil(share*width)), int(np.ceil(share*height))
    return {f"quarter{k}": (left, top, left+wide, top+high)
            for k, (left, top) in enumerate((x, y) for y in (0, height-high) for x in (0, width-wide))}


def look(picture, words, workdir=None, *, priority=1, segment=None):
    """Finds of `words` ([{"word", "source", "role"}]) in the picture's quarters, each with `cut` where the quarter ends in it."""
    import tempfile

    from PIL import Image
    from layer_discover import once

    if segment is None:
        from segment import segment_batch as segment
    everywhere = np.ones(picture.size[::-1], bool)
    words = [w for w in words if w["role"] not in ("scene", "shadow", "reflection")]
    out, batch, where = [], [], []
    with tempfile.TemporaryDirectory(prefix="layeragain-", dir=workdir) as tmp:
        for name, at in quarters(*picture.size).items():
            part = picture.crop(at)
            scale = SIDE/max(part.size)
            path = Path(tmp)/f"{name}.png"
            part.resize((max(1, round(part.width*scale)), max(1, round(part.height*scale))), Image.LANCZOS).save(path)
            for k in range(0, len(words), 8):
                batch.append({"image": str(path), "out": str(Path(tmp)/name/f"{k:03d}"),
                              "parts": {f"w{k+i:03d}": once(w["word"]) for i, w in enumerate(words[k:k+8])}})
                where.append((name, at))
        if not batch:                   # only surfaces were asked for
            return []
        docs = segment(batch, engine="sam3", mask_mode="soft", overlap="allow", clip_foreground="none", instances=True, priority=priority)
        for step, (name, at), doc in zip(batch, where, docs):
            for part in doc["parts"]:
                for row in (part.get("instances") or [part]) if part.get("found") else ():
                    with Image.open(Path(step["out"])/row["mask"]) as im:
                        soft = np.asarray(im.convert("L"), np.float32)/255
                    score = row.get("score")
                    if score is None and row is part:
                        score = part.get("confidence")
                    out.append(layer_parts.on_picture(soft, at, everywhere, **words[int(part["name"][1:])],
                                                      score=float(score or 0), canvas=name))
    return out


def shown(find):
    """The find with the size of what the segmenter saw it in: a quarter enlarged shows smaller things than the picture."""
    x0, y0, x1, y1 = find.get("at") or (0, 0, *find["mask"].shape[::-1])
    return dict(find, shown=(x1-x0)*(y1-y0))


def fresh(finds, rows, lost=()):
    """Those finds of the quarters that are whole, sure, and lie on no thing already known: a piece of one is asked for as its part.
    A word of the caller's that names nothing yet (`lost`) need only be as sure as a part they ask for."""
    held = np.zeros(rows[0]["mask"].shape, bool)
    for r in rows:
        if r.get("role") not in ("scene", "shadow", "reflection") and r.get("source") != "unnamed":
            held |= r["mask"]
    out = []
    for f in layer_parts.stitched(finds, np.ones(held.shape, bool)):
        if f["cut"] or f["score"] < (layer_parts.ASKED if f["word"] in lost else SEEN):
            continue
        mask = f["mask"] > .5
        size = np.count_nonzero(mask)
        if size >= layer_own.smallest(shown(f), mask.shape) and np.count_nonzero(mask & held) < NEW*size:
            out.append({k: v for k, v in shown(f).items() if k not in ("cut", "at", "canvas")})
    return out


def seams(finds, rows):
    """Things of `rows` that one quarter shows whole and as two or more of the same word: [(name, piece masks)]."""
    out = []
    for r in rows:
        if r.get("role") in ("scene", "shadow", "reflection") or r.get("source") == "unnamed":
            continue
        for canvas in dict.fromkeys(f["canvas"] for f in finds):
            pieces, held = [], np.zeros(r["mask"].shape, bool)
            for f in sorted((f for f in finds if f["canvas"] == canvas and f["word"] == r["word"] and not f["cut"] and f["score"] >= SEEN), key=lambda f: -f["score"]):
                mask = layer_own.above(f["mask"])
                size = np.count_nonzero(mask)
                if layer_own.smallest(shown(f), mask.shape) <= size < FULL*r["area"] and np.count_nonzero(mask & r["mask"]) >= layer_own.INSIDE*size \
                        and np.count_nonzero(mask & held) <= .1*size:
                    pieces.append(mask)
                    held |= mask
            if len(pieces) > 1 and np.count_nonzero(held & r["mask"]) >= FULL*r["area"]:
                out.append((r["name"], pieces))
                break
    return out


def strewn(rows, depth, size, count):
    """Give small loose things of one word back, in place, to the ground they lie on, where there are at least `count` no longer than
    `size` of the picture's longer side: pebbles are ground. What the caller named stays. Returns [{"word", "on", "label"}] with the
    things numbered in `label`, for an offer to make one layer of them."""
    from layer_parts import measured

    held, groups, small = {r.get("parent") for r in rows}, {}, {}
    grounds = [r for r in rows if r.get("role") == "scene"]
    for r in rows if count else ():
        x0, y0, x1, y1 = r["box"]
        if r.get("role") not in ("scene", "character", "shadow", "reflection") and r["source"] not in ("caller", "unnamed") and not r.get("parent") \
                and r["name"] not in held and max(x1-x0, y1-y0) <= size*max(r["mask"].shape):
            small.setdefault(r["word"], []).append(r)
    for word, some in small.items():
        if len(some) < count:
            continue
        alike = np.zeros(some[0]["mask"].shape, bool)
        for r in some:
            x0, y0, x1, y1 = r["box"]
            alike[y0:y1, x0:x1] |= r["mask"][y0:y1, x0:x1]
        for r in some:                      # stones that touch each other lie on the ground all the same
            x0, y0, x1, y1 = r["box"]
            h_m, w_m = alike.shape
            win = np.s_[max(0, y0 - 3):min(h_m, y1 + 3), max(0, x0 - 3):min(w_m, x1 + 3)]
            ring = layer_own.grow(r["mask"][win], 2) & ~alike[win]
            on = next((g for g in grounds if ring.any() and np.count_nonzero(g["mask"][win] & ring) >= .5*np.count_nonzero(ring)), None)
            if on and abs(layer_own.step_at(depth, on["mask"], r["mask"])) <= LIES:
                groups.setdefault((on["name"], word), (on, []))[1].append(r)
    out, gone = [], set()
    for (name, word), (on, some) in groups.items():
        if len(some) < count:
            continue
        label = np.zeros(on["mask"].shape, np.uint8)
        for n, r in enumerate(some, 1):
            label[r["mask"]] = min(n, 255)
        mask = on["mask"] | (label > 0)
        on.update(mask=mask, whole=on["whole"] | mask, soft=np.maximum(on["soft"], label > 0), **measured(mask, depth))
        gone |= {r["name"] for r in some}
        out.append({"word": word, "on": name, "label": label, "pieces": [r["box"] for r in some]})
    rows[:] = [r for r in rows if r["name"] not in gone]
    return out


def offers(rows, doubts, seen=(), loose=()):
    """Splits (S1 ...), joins (J1 ...) and groups (G1 ...) nobody made: a thing the enlarged quarters showed as several (`seen`), one
    that lies in pieces of like size, two like things with only nearer things between them, and the small things left with their
    ground (`strewn`). The caller decides (`taken`)."""
    out, by_name = [], {r["name"]: r for r in rows}
    seen = [(n, p, "several of its kind in the enlarged picture") for n, p in seen if n in by_name]
    for r in rows:
        if r.get("role") == "scene" or r.get("source") == "unnamed" or r.get("of") or r.get("stratum_of") or r["name"] in {n for n, *_ in seen}:
            continue
        parts = sorted(layer_own.apart(r["mask"], layer_own.REGION*r["mask"].size), key=np.count_nonzero, reverse=True)
        parts = [p for p in parts if np.count_nonzero(p) >= EVEN*np.count_nonzero(parts[0])]
        if len(parts) > 1:
            seen.append((r["name"], parts, "lies in pieces with something before them"))
    for name, parts, why in sorted(seen, key=lambda s: -by_name[s[0]]["area"])[:MOST]:
        label = np.zeros(by_name[name]["mask"].shape, np.uint8)
        for n, p in enumerate(parts[:255], 1):
            label[p & by_name[name]["mask"]] = n
        out.append({"id": f"S{len(out)+1}", "kind": "split", "about": [name], "why": why, "at": by_name[name]["box"],
                    "pieces": [layer_own.box(p) for p in parts], "label": label})
    pairs = [d for d in doubts if all(n in by_name for n in d["about"])]
    def _join_key(d):
        val = d.get("value")
        colour_d = float(val[0]) if isinstance(val, (list, tuple)) and val else 0.0
        return (colour_d, -min(by_name[n]["area"] for n in d["about"]))
    for n, d in enumerate(sorted(pairs, key=_join_key)[:JOIN_MOST], 1):
        about = d["about"]
        boxes = [by_name[k]["box"] for k in about]
        out.append({"id": f"J{n}", "kind": "join", "about": about, "why": "alike, with only nearer things between them",
                    "at": [*(min(b[i] for b in boxes) for i in (0, 1)), *(max(b[i] for b in boxes) for i in (2, 3))]})
    for n, g in enumerate((g for g in loose if g["on"] in by_name), 1):
        out.append({"id": f"G{n}", "kind": "group", "about": [g["on"]], "word": g["word"], "count": len(g["pieces"]), "why": f"{len(g['pieces'])} small things of the word "
                    f"{g['word']} were left with {g['on']}; taken they are one layer, named in elements a layer each", "at": layer_own.box(g["label"] > 0),
                    "pieces": g["pieces"], "label": g["label"]})
    return out


def worth_a_look(rows, offered):
    """Things a caller may name in `apart` for a look at them alone and enlarged, with the reasons, the largest first."""
    out, split = [], {o["about"][0] for o in offered if o["kind"] == "split"}
    for r in sorted(rows, key=lambda r: -r["area"]):
        if r.get("role") == "scene" or r.get("source") == "unnamed" or r.get("of"):
            continue
        (x0, y0, x1, y1), (height, width) = r["box"], r["mask"].shape
        why = [text for text, holds in (("perhaps two things in one outline", r["name"] in split), ("cut by the edge", min(x0, y0) <= 1 or x1 >= width-1 or y1 >= height-1),
                                        ("small", max(x1-x0, y1-y0) <= SMALL*max(width, height))) if holds]
        if why:
            out.append({"name": r["name"], "why": why})
    return sorted(out, key=lambda o: "perhaps two things in one outline" not in o["why"])[:MOST]


def taken(rows, tree, depth, take):
    """Do what the offers `take` (their ids) say, in place, on the rows and tree of an earlier proposal, and drop offers about things that are gone."""
    from layer_parts import measured

    known = {o["id"]: o for o in tree.get("offers") or ()}
    if wrong := [t for t in take or () if t not in known]:
        raise ValueError(f"No offer {', '.join(map(str, wrong))} here; there are: {', '.join(known) or 'none'}")
    parts, within = {p["name"]: p for p in tree["parts"]}, tree.setdefault("within", {})
    for offer in dict.fromkeys(take or ()):
        about = known[offer]["about"]
        mine = [next((r for r in rows if r["name"] == n), None) for n in about]
        if None in mine:
            raise ValueError(f"{offer} is about {' and '.join(about)}, which another offer already changed")
        if known[offer]["kind"] == "join":
            mine.sort(key=lambda r: (r["source"] != "caller", -r["area"]))
            one, two = mine
            mask = one["mask"] | two["mask"]
            new = [dict(one, mask=mask, whole=mask, soft=np.maximum(one["soft"], two["soft"]), words={**two["words"], **one["words"]}, **measured(mask, depth))]
        elif known[offer]["kind"] == "group":
            row, word, loose = mine[0], known[offer]["word"], mine[0]["mask"] & (known[offer]["label"] > 0)
            if not loose.any():
                raise ValueError(f"{offer} has no pixels left on {row['name']}")
            base = layer_own.named(f"{layer_own.named(word)}_group")
            name = next(n for n in (base, *(f"{base}_{k}" for k in range(2, 999))) if n not in parts)
            parts[name] = {"name": name, "parent": None, "role": "object"}
            new = [dict(row, name=n, mask=m, whole=m, soft=np.where(m, row["soft"], 0).astype(np.float32), **measured(m, depth), **more) for n, m, more in (
                (row["name"], row["mask"] & ~loose, {}), (name, loose, {"word": word, "words": {word: row["score"]}, "role": "object", "source": "vocabulary", "parent": None}))
                if m.any()]
        else:
            row, label = mine[0], known[offer]["label"]
            _, at = ndimage.distance_transform_edt(label == 0, return_indices=True)
            names = (n for k in range(1, 9999) if (n := f"{row['name']}_{k}") not in parts)
            new = [dict(row, name=next(names), mask=m, whole=m, soft=np.where(layer_own.grow(m, 2), row["soft"], 0).astype(np.float32), **measured(m, depth))
                   for k in range(1, int(label.max())+1) if (m := row["mask"] & (label[tuple(at)] == k)).any()]
        old = {r["name"] for r in mine}
        rows[:] = [n for r in rows for n in (new if r is mine[0] else [] if r["name"] in old else [r])]
        for r in new:                       # links of the old rows go to the piece that holds most of what is linked
            parts[r["name"]] = dict(parts.get(r["name"]) or parts[mine[0]["name"]], name=r["name"])
            within.update({r["name"]: within[mine[0]["name"]]} if mine[0]["name"] in within else {})
        for r in rows:
            for key in ("parent", "of"):
                if r.get(key) in old:
                    near = layer_own.grow(r["mask"], 3)
                    r[key] = max(new, key=lambda n: np.count_nonzero(n["mask"] & near))["name"]
                    r[key] = None if r[key] == r["name"] else r[key]
        for name in old-{r["name"] for r in new}:
            parts.pop(name), within.pop(name, None)
        for p in parts.values():
            for key in ("parent", "of", "on"):
                if p.get(key) not in (None, *parts):
                    p[key] = new[0]["name"]
    tree["parts"] = list(parts.values())
    changed = {n for t in take or () for n in known[t]["about"]}
    tree["offers"] = [o for o in known.values() if not changed & set(o["about"])]


def whole_shadows(rgb, lying, solid):
    """Grow each shadow, in place, over the ground that lost the same light (`layer_shadow.complete`), on the thing it lies on."""
    import layer_shadow

    shadows = [r for r in lying if r["role"] == "shadow"]
    if not shadows:
        return
    ground = {max(range(len(solid)), key=lambda k: np.count_nonzero(solid[k]["mask"] & r["mask"])) for r in shadows}
    things = [layer_own.lean(r["mask"], np.float32) for k, r in enumerate(solid) if k not in ground]
    grown, _, _ = layer_shadow.complete(rgb, [{"name": r["name"], "mask": r["mask"].astype(np.float32)} for r in shadows], things)
    by_name = {g["name"]: g for g in grown}
    for r in shadows:
        g = by_name[r["name"]]
        if g.get("added"):
            r["mask"] = g["mask"] > .5
            r.update(soft=np.maximum(r["soft"]*r["mask"], r["mask"]), whole=r["mask"], area=int(r["mask"].sum()), box=layer_own.box(r["mask"]))
