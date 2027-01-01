"""Split a static GLB into named parts: pictures from all sides vote, the border settles on seams, and you accept it.

    python separate.py propose order.json
    python separate.py cut order.json

Order: {"model": "kettle.glb", "parts": ["spout", "handle", "lid", "body"], "out": "kettle_parts"}
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys

os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")      # huge pages cost minutes when the memory is nearly full

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import cKDTree

from workbench import ballots, membrane, parts3d
from workbench.output_paths import unused
from workbench.regroup import regroup
from workbench.settle import settle

REST, UNSURE = "rest", "unsure"
SIDE = 1008               # picture side, the input size of the segmenter
VIEWS = parts3d.VIEWS[:8] + [(22, 48), (202, 48), (0, 89), (0, -89)]
MIN_VIEWS = 2
STIFF = .006              # a border may shorten itself by moving this share of the model's size against the pictures
WIDE = .005               # a rounded fold is looked for over this share of the model's size
FOOT = .012               # width of the strip beside a border that may be the foot of the other part
STANDS = .0008            # height over the larger part's own surface from which it is
DOUBT = .18               # lead of the first name over the second below which a place is unsure
ALIKE = .15               # as far apart as this share of the model's size counts a step from black to white
LENT = .2                 # weight of a vote taken over from the nearest surface that was seen
PIECE = .85               # a separate closed piece takes one name when that name has this share of what is seen of it
SPECK = .0015             # share of the surface under which a loose bit of a name joins its surroundings
KEYS = {"version", "model", "parts", "out", "rest", "nodes", "views", "changes", "unsure", "pieces", "engine", "border", "doubt",
        "closer", "answers", "loose"}


def slug(text):
    out = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_") if isinstance(text, str) else ""
    if not out:
        raise ValueError(f"{text!r} is no usable part name")
    return out


def words(value, field):
    """Normalize one name or phrase, or a list of them."""
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list) or any(not isinstance(s, str) or not s.strip() for s in value):
        raise ValueError(f'"{field}" needs a name or a list of names')
    return value


def point_marks(value, views):
    if not isinstance(value, list):
        raise ValueError('part points need a list of [view, x, y] coordinates')
    marks = {}
    for point in value:
        if (not isinstance(point, list) or len(point) != 3 or type(point[0]) is not int
                or not 0 <= point[0] < len(views)
                or any(type(p) not in (int, float) or not 0 <= p < SIDE for p in point[1:])):
            raise ValueError(f'part points need [view, x, y] with pixels in the {SIDE} pixel proposal views')
        marks.setdefault(point[0], []).append(point[1:])
    return marks


def read_order(path):
    path = Path(path).resolve()
    order = json.loads(path.read_text())
    if not isinstance(order, dict) or "model" not in order:
        raise ValueError('the order needs "model"')
    if set(order) - KEYS:
        raise ValueError(f"unknown fields {sorted(set(order) - KEYS)}. The order takes {sorted(KEYS)}")
    requested = order.get("parts", [])
    if isinstance(requested, (str, dict)):
        requested = [requested]
    if not isinstance(requested, list):
        raise ValueError('"parts" needs a name or a list of parts')
    views = order.get("views", VIEWS)
    if (not isinstance(views, list) or not views or any(
            not isinstance(v, (list, tuple)) or len(v) != 2
            or any(type(x) not in (int, float) or not np.isfinite(x) for x in v)
            or not -90 <= v[1] <= 90 for v in views)):
        raise ValueError('views takes finite [yaw, pitch] pairs with pitch between -90 and 90')
    names, points = {}, {}
    for index, row in enumerate(requested, 1):
        row = {"name": row} if isinstance(row, str) else row
        if (not isinstance(row, dict) or set(row) - {"name", "words", "points"}
                or ("name" not in row and not row.get("points"))):
            raise ValueError('a part needs a name or point prompts, with optional search words')
        supplied = row.get("name", f"part_{index}")
        name = slug(supplied)
        if name in names or name in (REST, UNSURE):
            raise ValueError(f"part name {name!r} is used twice or reserved")
        marks = point_marks(row.get("points", []), views)
        names[name] = words(row.get("words", [] if marks else supplied.replace("_", " ")), "words")
        if marks:
            points[name] = marks
        elif not names[name]:
            raise ValueError(f"give at least one phrase or point for {name!r}")
    if order.get("loose", "whole") not in ("whole", "cut"):
        raise ValueError('"loose" is "whole" (a loose piece takes one name) or "cut" (names may share a piece)')
    order["parts"] = names
    order["points"] = points
    order["rest"] = slug(order.get("rest", REST))
    if order["rest"] in names or order["rest"] == UNSURE:
        raise ValueError(f"rest name {order['rest']!r} is used twice or reserved")
    if "nodes" in order:
        order["nodes"] = words(order["nodes"], "nodes")
    order["model"] = str((path.parent / order["model"]).resolve())
    order["out"] = str((path.parent / order.get("out", Path(order["model"]).stem + "_parts")).resolve())
    return order


# -- what the pictures say ------------------------------------------------------------------------------------------------

def masks(pictures, names, folder, engine="sam3", segmenter=None, points=None):
    """For each picture {name: (probability, confidence)} of the words found in it. What was asked once is kept in `folder`, so
    other words for one part cost only those words."""
    import segment
    saved = folder / "found.json"
    kept = json.loads(saved.read_text()) if saved.is_file() else {}
    marks = [f"{engine} {hashlib.sha256(p.tobytes()).hexdigest()}" for p in pictures]
    requests, batches, indices = [], [], []
    turn = 1 + len(list(folder.glob("ask_*")))
    for i, image in enumerate(pictures):
        at = (points or {}).get(i, {})
        prompts = {name: {**({"phrases": phrases} if phrases else {}),
                          **({"points": at[name]} if name in at else {}), "singular": name in at}
                   for name, phrases in names.items() if phrases or name in at}
        asked = {n: json.dumps(prompt, sort_keys=True) if n in at else " | ".join(names[n])
                 for n, prompt in prompts.items()}
        requests.append(asked)
        new = [n for n, key in asked.items() if key not in kept.get(marks[i], {})]
        if new:
            place = folder / f"ask_{turn}" / f"view_{i:02}"
            place.mkdir(parents=True, exist_ok=True)
            Image.fromarray(image).save(place / "view.png")
            batches.append({"image": str(place / "view.png"), "out": str(place),
                            "parts": {n: prompts[n] for n in new}})
            indices.append(i)
    if batches:
        how = dict(engine=engine, mask_mode="soft", overlap="allow", clip_foreground="alpha")
        for i, entry, doc in zip(indices, batches, (segmenter or segment.segment_batch)(batches, **how), strict=True):
            asked = requests[i]
            row = kept.setdefault(marks[i], {})
            row.update({asked[n]: None for n in entry["parts"]})
            row.update({asked[p["name"]]: [str((Path(entry["out"]) / p["mask"]).relative_to(folder)),
                                           float(p["confidence"] if p.get("confidence") is not None else .5)]
                        for p in doc["parts"] if p.get("found") and p.get("mask")})
        parts3d.write_json(saved, kept)
    return read_masks(folder, [{n: kept[mark][key] for n, key in asked.items() if kept[mark][key]}
                              for mark, asked in zip(marks, requests, strict=True)])


def read_masks(folder, found):
    out = []
    for row in found:
        out.append({})
        for name, (leaf, sure) in row.items():
            with Image.open(folder / leaf) as im:
                out[-1][name] = np.asarray(im.convert("L"), np.float32) / 255, sure
    return out


def lend(whole, share, seen, colour):
    """What no picture shows, such as the inner wall of a hollow part, takes the votes of the nearest surface of its colour
    that was seen, at a small part of their weight."""
    blank = seen <= 0
    if not blank.any() or blank.all():
        return share, seen
    place = np.column_stack((whole.centre, colour * ALIKE * whole.size))
    near = np.flatnonzero(~blank)[cKDTree(place[~blank]).query(place[blank])[1]]
    share, seen = share.copy(), seen.copy()
    share[blank], seen[blank] = share[near], LENT * seen[near]
    return share, seen


def face_colour(eye):
    surface, count = eye.surface, len(eye.order)
    mix = np.array([[.6, .2, .2], [.2, .6, .2], [.2, .2, .6]], np.float32)
    total = sum(surface.samples(np.arange(count), np.tile(m, (count, 1)))[0] for m in mix) / 3
    out = np.zeros((len(eye.whole), 3))
    used = eye.order >= 0
    out[eye.order[used]] = total[used]
    return out


def border(whole, colour):
    """What a border costs along each pair of neighbours: little in a fold, at a colour edge or a change of material."""
    a, b = whole.pairs.T
    angle = whole.crease()
    fold = np.where(angle < 0, np.exp(angle / 22), np.exp(-angle / 70))
    fold = np.minimum(fold, np.exp(-whole.wide_crease(WIDE * whole.size) / 22))
    paint = np.exp(-np.abs(colour[a] - colour[b]).max(1) / .12)
    other = np.where(whole.material[a] != whole.material[b], .25, 1)
    return whole.edge_length[whole.seam] * (.04 + .96 * fold * paint) * other


def bits(whole, label):
    """Connected bits of one label."""
    return parts3d.groups(len(whole), whole.pairs, label[whole.pairs[:, 0]] == label[whole.pairs[:, 1]])


def infer_hidden(whole, label, hidden, rest, unsure=None):
    """Give unseen triangles the nearest confirmed visible name, or the remainder."""
    named = ~hidden & (label != rest)
    if unsure is not None:
        named &= label != unsure
    if hidden.any() and named.any():
        nearest = cKDTree(whole.centre[named]).query(whole.centre[hidden])[1]
        label[hidden] = label[named][nearest]
    else:
        label[hidden] = rest


def name_all(whole, share, seen, colour, stiff=STIFF, loose="whole"):
    """(label per triangle with the rest as last one, lead of that label, what was never seen, the settled votes)."""
    count, (share, lent) = share.shape[1], lend(whole, share, seen, colour)
    sight = np.minimum(seen / .6, 1)
    weight = border(whole, colour)
    share = ballots.spread(whole, share, lent, *ballots.links(whole, colour, weight, seen))
    share = ballots.single(whole, share, seen) if loose == "whole" else share
    cost = np.column_stack((1 - share, np.full(len(whole), 1 - ballots.REST))) * (whole.area * np.maximum(np.minimum(lent / .6, 1), .3))[:, None]
    weight = weight * stiff * whole.size
    label = settle(cost, whole.pairs, weight)
    # A piece that hangs together with nothing else is mostly one part, also where it runs on inside another one.
    shells = whole.shell.max() + 1
    lot = np.zeros((shells, count + 1))
    np.add.at(lot, (whole.shell, label), whole.area * sight)
    best, all_seen = lot.argmax(1), lot.sum(1)
    one = (loose == "whole") & (lot.max(1) >= PIECE * all_seen) & (all_seen > 0) & (shells > 1)
    label = np.where(one[whole.shell], best[whole.shell], label)
    # Specks join the neighbour they share the longest border with.
    for _ in range(3):
        bit = bits(whole, label)
        area = np.bincount(bit, whole.area)
        a, b = whole.pairs.T
        cross = bit[a] != bit[b]
        if not cross.any():
            break
        small = area < SPECK * whole.area.sum()
        border_to = {}
        for i, j, length in zip(bit[a[cross]], bit[b[cross]], whole.edge_length[whole.seam[cross]]):
            for me, you in ((i, j), (j, i)):
                if small[me] and not small[you]:
                    border_to.setdefault(me, {}).setdefault(you, 0.)
                    border_to[me][you] += length
        if not border_to:
            break
        sample = np.zeros(bit.max() + 1, int)
        sample[bit] = label
        joined = sample.copy()
        for me, row in border_to.items():
            joined[me] = sample[max(row, key=row.get)]
        label = joined[bit]
    hidden = seen <= 0
    infer_hidden(whole, label, hidden, count)
    everything = np.column_stack((share, np.full(len(whole), ballots.REST)))
    mine = everything[np.arange(len(whole)), label]
    everything[np.arange(len(whole)), label] = -1
    lead = mine - everything.max(1)
    amount = whole.area * sight                      # a whole piece is as sure as all that is seen of it together
    mean = np.bincount(whole.shell, lead * amount, shells) / np.maximum(np.bincount(whole.shell, amount, shells), 1e-30)
    lead = np.where((one & (mean > 0))[whole.shell], np.maximum(mean[whole.shell], lead), lead)
    return label, np.where(hidden, 0, lead), hidden, share


def patches(whole, label, lead, seen, doubt=DOUBT, *, hidden=None):
    """Cut the labelled surface into numbered patches: one for each connected bit, and one for each place in doubt."""
    weight = whole.area * (np.minimum(seen / .6, 1) + 1e-6)     # a crevice nobody saw into follows the surface beside it
    smooth = lead * weight
    a, b = whole.pairs.T
    for _ in range(12):                     # doubt counts for a place, not for single triangles
        same = label[a] == label[b]
        smooth = smooth + .5 * (np.bincount(a[same], smooth[b[same]], len(whole)) + np.bincount(b[same], smooth[a[same]], len(whole)))
        weight = weight + .5 * (np.bincount(a[same], weight[b[same]], len(whole)) + np.bincount(b[same], weight[a[same]], len(whole)))
        peak = weight.max()
        smooth, weight = smooth / peak, weight / peak
    unsure = smooth / np.maximum(weight, 1e-30) < doubt
    patch = parts3d.groups(len(whole), whole.pairs, (label[a] == label[b]) & (unsure[a] == unsure[b]))
    area = np.bincount(patch, whole.area)
    flag = np.zeros(len(area), bool)
    flag[patch] = unsure
    tiny = flag & (area < 3 * SPECK * whole.area.sum())
    unsure &= ~tiny[patch]
    if hidden is not None:
        unsure |= hidden
    patch = parts3d.groups(len(whole), whole.pairs, (label[a] == label[b]) & (unsure[a] == unsure[b]))
    order = np.argsort(-np.bincount(patch, whole.area), kind="stable")
    rank = np.empty(len(order), int)
    rank[order] = np.arange(len(order))
    return rank[patch], unsure


# -- pictures of the result -----------------------------------------------------------------------------------------------

def font(size):
    try:
        return ImageFont.load_default(size)
    except TypeError:
        return ImageFont.load_default()


def legend(width, names, paint, height=34):
    bar = Image.new("RGB", (width, height), "white")
    draw, x = ImageDraw.Draw(bar), 8
    for name, colour in zip(names, paint):
        draw.rectangle((x, 9, x + 16, 25), fill=tuple(int(255 * c) for c in colour), outline="black")
        draw.text((x + 22, 8), name, fill="black", font=font(15))
        x += 34 + int(draw.textlength(name, font=font(15)))
    return np.asarray(bar)


def painted(image, own, label, paint, numbers=None):
    """The picture with the parts in flat colours, dark lines between them, and patch numbers."""
    hit = own >= 0
    out = parts3d.on_paper(image).astype(float)
    tone = out[hit].mean(1, keepdims=True) / 255
    out[hit] = paint[label[own[hit]]] * 255 * (.45 + .6 * tone)
    who = np.where(hit, label[own], -1)
    line = np.zeros(hit.shape, bool)
    line[:, 1:] |= who[:, 1:] != who[:, :-1]
    line[1:] |= who[1:] != who[:-1]
    out[line] = 20
    picture = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
    if numbers is not None:
        draw = ImageDraw.Draw(picture)
        at = np.where(hit, numbers[own], -1)
        for n in np.unique(at[hit]):
            ys, xs = np.nonzero(at == n)
            if len(xs) > 60:
                middle = np.argmin((xs - np.median(xs)) ** 2 + (ys - np.median(ys)) ** 2)
                draw.text((xs[middle], ys[middle]), str(n), fill="black", stroke_width=2, stroke_fill="white", anchor="mm",
                          font=font(max(12, out.shape[0] // 32)))
    return np.asarray(picture)


def apart(eye, label, count, views):
    """Looks at the parts pulled apart: shows what lies where they touch."""
    rest = eye.surface.position
    moved = rest + pull(eye.whole, label, count)[label[eye.order]][:, None].astype(np.float32)
    eye.surface.position = moved
    try:
        return [eye.look(cam) for cam in parts3d.cameras(moved, SIDE, views)]
    finally:
        eye.surface.position = rest


def sheet(looks, label, names, patch, pulled, chosen=(0, 2, 4, 6, 8, 10, 12, 15)):
    """The model, its patches with their numbers, and the same with the parts pulled apart, from above and from below."""
    paint = parts3d.colours(len(names))
    paint[-1] = (1, .1, .1)
    paint[-2] = (.72, .72, .72)
    chosen = [i for i in chosen if i < len(looks)]
    top = np.hstack([parts3d.on_paper(looks[i][0]) for i in chosen])
    low = np.hstack([painted(looks[i][0], looks[i][1], label, paint, patch) for i in chosen])
    pulled = np.hstack([painted(look[0], look[1], label, paint, patch) for look in pulled])
    pulled = np.asarray(Image.fromarray(pulled).resize((top.shape[1], round(pulled.shape[0] * top.shape[1] / pulled.shape[1]))))
    both = Image.fromarray(np.vstack((top, low, pulled)))
    both = both.resize((520 * len(chosen), round(both.height * 520 * len(chosen) / both.width)), Image.Resampling.LANCZOS)
    return Image.fromarray(np.vstack((legend(both.width, names, paint), np.asarray(both))))


# -- the two commands -----------------------------------------------------------------------------------------------------

def selection(order):
    """Inputs to mask selection and numbering, excluding later decisions."""
    nodes = order.get("nodes")
    return {"parts": order["parts"], "rest": order["rest"], "nodes": sorted(set(nodes)) if nodes is not None else None,
            "views": [list(v) for v in order.get("views", VIEWS)], "engine": order.get("engine", "sam3"),
            "border": order.get("border", STIFF), "doubt": order.get("doubt", DOUBT), "closer": order.get("closer", 2),
            **({"points": {n: {str(i): p for i, p in marks.items()} for n, marks in order["points"].items()}}
               if order.get("points") else {}),
            **({"loose": "cut"} if order.get("loose") == "cut" else {})}


def view_support(polls, views, label, picks):
    """Count distinct base views showing enough of a final part inside a selected mask."""
    supporting = [set() for _ in picks]
    for one, (yaw, pitch) in zip(polls, views):
        direction = (round(yaw % 360, 6) if abs(pitch) < 90 else 0, round(pitch, 6))
        for k, pick in enumerate(picks):
            visible = label[one.face] == k
            found = [i for i in pick if one.sure[i] > 0]
            if not found or not visible.any():
                continue
            pixels = one.pixels[visible]
            covered = pixels @ one.cover[visible][:, found]
            if covered.max() >= max(12, .2 * pixels.sum()):
                supporting[k].add(direction)
    return [len(sides) for sides in supporting]


def save_views(out, views, looks, *, overview):
    folder = out / "views"
    folder.mkdir(exist_ok=True)
    pictures, index = [], []
    for i, ((yaw, pitch), look) in enumerate(zip(views, looks, strict=True)):
        file = f"views/{i:02}.png"
        Image.fromarray(look[0]).save(out / file)
        if overview:
            image = Image.fromarray(parts3d.on_paper(look[0])).resize((320, 320), Image.Resampling.LANCZOS)
            ImageDraw.Draw(image).text((8, 8), str(i), fill="black", font=font(20))
            pictures.append(image)
        index.append({"view": i, "yaw": yaw, "pitch": pitch, "file": file})
    parts3d.write_json(out / "views.json", {"side": SIDE, "views": index})
    if not pictures:
        return
    contact = Image.new("RGB", (320 * min(4, len(pictures)), 320 * ((len(pictures) + 3) // 4)), "white")
    for i, image in enumerate(pictures):
        contact.paste(image, (320 * (i % 4), 320 * (i // 4)))
    contact.save(out / "proposal.png")


def propose(order, *, segmenter=None):
    out = Path(order["out"])
    unused(*(out / name for name in ("proposal.npz", "proposal.json", "proposal.png", "questions.png", "views", "views.json")))
    out.mkdir(parents=True, exist_ok=True)
    whole = parts3d.Whole(order["model"], order.get("nodes"))
    whole.check_opaque()
    eye = parts3d.Eye(whole)
    shown = np.flatnonzero(eye.order >= 0)
    views = [tuple(v) for v in order.get("views", VIEWS)]
    looks = [eye.look(cam, shown) for cam in parts3d.cameras(whole.points, SIDE, views)]
    save_views(out, views, looks, overview=not order["parts"])
    if not order["parts"]:
        report = {"inspect_only": True, "views": len(views), "sheet": "proposal.png", "view_index": "views.json",
                  "next": "Inspect proposal.png. Propose again with part names or points in the numbered views."}
        parts3d.write_json(out / "proposal.json", report)
        return report
    names, colour = list(order["parts"]), face_colour(eye)
    tried = {n: ballots.wordings(n, w) for n, w in order["parts"].items() if w}
    keys = {f"{n}__{i}": [w] for n in names for i, w in enumerate(tried.get(n, ()))}
    points = {}
    for name, marks in order.get("points", {}).items():
        key = f"{name}__point"
        keys[key] = []
        for i, here in marks.items():
            if any(looks[i][1][int(y), int(x)] < 0 for x, y in here):
                raise ValueError(f"{name!r} has a point outside the model in view {i}; see views.json")
            points.setdefault(i, {})[key] = here
    owners = [names.index(key.rsplit("__", 1)[0]) for key in keys]

    def ask(looks, folder, keys_now, marks=None):
        found = masks([look[0] for look in looks], keys_now, out / folder, order.get("engine", "sam3"), segmenter, marks)
        return [ballots.ballot(whole, look, row, list(keys)) for look, row in zip(looks, found)]

    def settled():
        share, seen = ballots.tally(len(whole), polls, picks, asked)
        share = ballots.entire(whole, polls, picks, ballots.leftover(share, steady))
        label, lead, hidden, calm = name_all(whole, share, seen, colour, order.get("border", STIFF), order.get("loose", "whole"))
        patch, unsure = patches(whole, label, lead, seen, order.get("doubt", DOUBT), hidden=hidden)
        return calm, seen, label, hidden, patch, unsure

    polls = ask(looks, "views", keys, points)
    asked = [{k for k, (key, w) in enumerate(keys.items()) if w or key in points.get(i, {})} for i in range(len(polls))]
    picks, steady, table = ballots.choose(whole.area, polls, owners, len(names))
    for i, (key, w) in enumerate(keys.items()):
        if not w and i not in picks[owners[i]]:
            picks[owners[i]] = np.r_[picks[owners[i]], i]
    share, seen, label, hidden, patch, unsure = settled()
    def unresolved():
        return round(float(whole.area[unsure & ~hidden].sum() / whole.area.sum()), 4)

    steps = [unresolved()]
    used = {key: w for k, (key, w) in enumerate(keys.items()) if w and any(k in pick for pick in picks)}
    for turn in range(int(order.get("closer", 2))):
        aims = ballots.closer(whole, eye, patch, unsure & ~hidden) if used and steps[-1] > SPECK else []
        if not aims:
            break
        near = [eye.look(parts3d.cameras(box, SIDE, [view], radius)[0], shown) for view, box, radius in aims]
        unused(out / f"closer_{turn + 1}")
        polls += ask(near, f"closer_{turn + 1}", used)
        asked.extend({k for k, key in enumerate(keys) if key in used} for _ in near)
        share, seen, label, hidden, patch, unsure = settled()
        steps.append(unresolved())
    shown_label = np.where(unsure & ~hidden, len(names) + 1, label)
    every = [*names, order["rest"], UNSURE]
    pulled = apart(eye, shown_label, len(every), [(yaw, pitch) for pitch in (25, -35) for yaw in (30, 120, 210, 300)])
    sheet(looks, shown_label, every, patch, pulled).save(out / "proposal.png")
    np.savez_compressed(out / "proposal.npz", label=label, unsure=unsure, patch=patch, share=share.astype(np.float32),
                        seen=seen.astype(np.float32), hidden=hidden)
    total = whole.area.sum()
    rows = []
    patch_area = np.bincount(patch, whole.area)
    starts = np.r_[0, np.cumsum(np.bincount(patch))]
    by_patch = np.argsort(patch, kind="stable")
    for n in np.flatnonzero(patch_area >= SPECK * total):
        mine = by_patch[starts[n]:starts[n + 1]]
        area = patch_area[n]
        mean = np.average(share[mine], axis=0, weights=np.maximum(whole.area[mine], 1e-12))
        best = np.argsort(-mean)[:2]
        rows.append({"patch": int(n), "part": every[label[mine][0]], "unsure": bool(unsure[mine][0]),
                     "share_of_surface": round(float(area / total), 4),
                     "votes": {names[k]: round(float(mean[k]), 2) for k in best},
                     "middle_mm": np.round(np.average(whole.centre[mine], axis=0, weights=whole.area[mine] + 1e-12), 1).tolist()})
    support = view_support(polls, views, label, picks)
    report = {
        "model": order["model"], "model_sha256": parts3d.file_hash(order["model"]), "names": names,
        "selection": selection(order), "triangles": len(whole), "parts": {}, "patches": rows,
        "not_found": [n for n, count in zip(names, support) if count < MIN_VIEWS],
        "found_in_views": dict(zip(names, support)), "minimum_views": MIN_VIEWS, "views": len(views),
        "wordings": {n: [{"words": w[0], "used": i in picks[k], "worth": round(float(table[i]), 2)}
                         for i, w in enumerate(keys.values()) if w and owners[i] == k] for k, n in enumerate(names)},
        "unsure_share_by_round": steps,
        "unsure_share": unresolved(),
        "never_seen_share": round(float(whole.area[seen <= 0].sum() / total), 4),
        "sheet": "proposal.png", "view_index": "views.json",
    }
    for k, name in enumerate(every):
        mine = shown_label == k
        if mine.any():
            report["parts"][name] = {"share_of_surface": round(float(whole.area[mine].sum() / total), 4),
                                     "pieces": int(len(np.unique(patch[mine])))}
    report["questions"] = ballots.questions(whole, patch, unsure & ~hidden, label, share, colour, [*names, order["rest"]], SPECK * total, seen)
    if report["questions"]:
        ballots.ask_sheet(whole, eye, patch, report["questions"], font).save(out / "questions.png")
    todo = []
    if report["not_found"]:
        todo.append(f"Not enough views supported {', '.join(report['not_found'])}. Inspect proposal.png and add points in different views.")
    if report["questions"]:
        todo.append('Look at questions.png and answer in the order: "answers": {"1": "%s"}. Every name is allowed.'
                     % report["questions"][0]["choices"][0])
    todo.append('Look at proposal.png for patches with a wrong name. Correct one with "changes": [{"patch": 7, "part": "lid"}] in the '
                 "order. Then run: separate.py cut ORDER")
    report["next"] = " ".join(todo)
    parts3d.write_json(out / "proposal.json", report)
    return report


def decided(order, folder, whole):
    """(label, names, patches, those that were named by hand) after the answers and corrections of the order."""
    kept = folder / "proposal.npz"
    if not kept.is_file():
        raise ValueError("no proposal yet: run separate.py propose with this order first")
    said = json.loads((folder / "proposal.json").read_text())
    if said["model_sha256"] != parts3d.file_hash(order["model"]):
        raise ValueError("the model changed after the proposal: run separate.py propose again")
    if said.get("selection") != selection(order) or said["names"] != list(order["parts"]):
        raise ValueError("the proposal is older or its selection changed: run separate.py propose again")
    with np.load(kept) as data:
        label, patch, unsure = data["label"], data["patch"], data["unsure"]
        hidden = data["hidden"] if "hidden" in data else np.zeros_like(unsure)
    names = [*order["parts"], order["rest"], UNSURE]
    if (any(array.shape != (len(whole),) for array in (label, patch, unsure, hidden))
            or label.dtype.kind not in "iu" or patch.dtype.kind not in "iu" or unsure.dtype.kind != "b"
            or hidden.dtype.kind != "b"
            or (label < 0).any() or (label >= len(names) - 1).any()
            or (patch < 0).any() or (patch >= len(whole)).any()):
        raise ValueError("the saved proposal has invalid triangle labels: run separate.py propose again")
    if order.get("unsure", "separate") not in ("separate", "best"):
        raise ValueError('"unsure" is "separate" (a group of its own) or "best" (the likelier name)')
    rest, undecided = names.index(order["rest"]), names.index(UNSURE)
    if order.get("unsure", "separate") == "separate":
        label[unsure & ~hidden] = undecided
    weak = [k for k, name in enumerate(names) if name in said.get("not_found", ())]
    if weak:
        label[np.isin(label, weak) & ~hidden] = undecided
        infer_hidden(whole, label, hidden, rest, undecided)
    given = set()
    asked = {str(q["question"]): q["patches"] for q in said.get("questions", [])}
    answers, changes = order.get("answers", {}), order.get("changes", [])
    if not isinstance(answers, dict) or set(answers) - set(asked):
        raise ValueError(f'"answers" takes the numbers of the questions in proposal.json, {sorted(asked)}')
    if not isinstance(changes, list):
        raise ValueError('"changes" needs a list of patch corrections')
    present = set(np.unique(patch))
    for row in [{"patch": p, "part": part} for n, part in answers.items() for p in asked[n]] + changes:
        if (not isinstance(row, dict) or set(row) != {"patch", "part"}
                or type(row["patch"]) is not int or row["patch"] not in present):
            raise ValueError(f'a change is {{"patch": number from proposal.png, "part": name}}, not {row}')
        name = slug(row["part"])
        if name not in names:
            names.append(name)
        given.add(row["patch"])
        label[patch == row["patch"]] = names.index(name)
    return label, names, patch, given


def join_specks(whole, label, patch, chosen):
    """Specks too small for the proposal's list take the name around them, unless a correction named them."""
    from scipy.sparse import coo_matrix

    bit = bits(whole, label)
    area = np.bincount(bit, whole.area)
    small = area < SPECK * area.sum()
    small[bit[np.isin(patch, list(chosen))]] = False
    if not small.any():
        return label
    a, b = whole.pairs.T
    cross = bit[a] != bit[b]
    length = whole.edge_length[whole.seam[cross]]
    left, right = np.r_[a[cross], b[cross]], np.r_[b[cross], a[cross]]
    touched = small[bit[left]]
    totals = coo_matrix((np.tile(length, 2)[touched], (bit[left[touched]], label[right[touched]])),
                        shape=(len(area), int(label.max()) + 1))
    totals.sum_duplicates()
    if not totals.nnz:
        return label
    # The first entry for each region has the largest border and the lowest label on a tie.
    order = np.lexsort((totals.col, -totals.data, totals.row))
    winners = order[np.r_[True, np.diff(totals.row[order]) != 0]]
    joined = np.empty(len(area), label.dtype)
    joined[bit] = label
    joined[totals.row[winners]] = totals.col[winners]
    return joined[bit]


def trim_lips(whole, label, most=STANDS):
    """The foot of a part that stands on a larger one often still carries the larger one's name. What rises above the
    surface that the larger one has beyond the border goes to the part. Returns (labels, share of the surface moved)."""
    label, start = label.copy(), label
    size = np.bincount(label, whole.area)
    before = bits(whole, start)
    old = np.bincount(before, whole.area)
    a, b = whole.pairs.T
    for host in np.argsort(-size, kind="stable"):
        mine = np.flatnonzero(label == host)
        if not len(mine):
            continue
        faces = whole.faces[mine]
        users = {}
        crosses = (label[a] == host) != (label[b] == host)
        across = np.where(label[a[crosses]] == host, label[b[crosses]], label[a[crosses]])
        for edge, k in zip(map(tuple, whole.edges[whole.seam[crosses]].tolist()), across):
            users.setdefault(edge, k)
        for loop in membrane.rims(faces):
            beside = [users.get(tuple(sorted(e))) for e in zip(loop.tolist(), np.roll(loop, -1).tolist())]
            beside = [k for k in beside if k is not None]
            if len(beside) * 2 < len(loop):
                continue
            guest = max(set(beside), key=beside.count)
            around = np.linalg.norm(np.roll(whole.points[loop], -1, 0) - whole.points[loop], axis=1)
            band = min(FOOT * whole.size, .25 * around.sum() / np.pi)
            if size[guest] >= size[host] or around.sum() / np.pi < 4 * np.median(around):
                continue
            zone, height = membrane.lip(whole.points, faces, loop, band, float(np.median(around)))
            up = zone[height > most * whole.size]
            if not len(up):
                continue
            # only what hangs on the rim, and never more than a foot
            touched = np.isin(faces, loop).any(1)
            group = parts3d.groups(len(whole), whole.pairs, np.isin(whole.pairs, mine[up]).all(1))
            good = np.isin(group[mine[up]], np.unique(group[mine[up]][touched[up]]))
            chosen = mine[up[good]]
            if whole.area[chosen].sum() < .5 * around.sum() * band:
                label[chosen] = guest
        # What the trimming cut off from the rest of the larger part goes along.
        after = bits(whole, label)
        mine = np.flatnonzero(label == host)
        area = np.bincount(after, whole.area)
        crumb = mine[(area[after[mine]] < SPECK * whole.area.sum()) & (old[before[mine]] > 2 * area[after[mine]])]
        for n in np.unique(after[crumb]):
            inside = after == n
            touch = np.concatenate((label[b[inside[a] & ~inside[b]]], label[a[inside[b] & ~inside[a]]]))
            if len(touch):
                label[inside] = np.bincount(touch).argmax()
    return label, float(whole.area[label != start].sum() / whole.area.sum())


def pull(whole, label, count, far=.28):
    """A way for each part to leave the largest one: from the border they share towards its own middle."""
    middle = np.array([np.average(whole.centre[label == k], axis=0, weights=whole.area[label == k] + 1e-12)
                       if (label == k).any() else whole.centre.mean(0) for k in range(count)])
    size = np.bincount(label, whole.area, count)
    base, a, b = int(size.argmax()), *whole.pairs.T
    out = np.zeros((count, 3))
    for k in range(count):
        if k == base or not size[k]:
            continue
        seam = whole.seam[((label[a] == k) != (label[b] == k))]
        way = middle[k] - (whole.points[whole.edges[seam]].mean((0, 1)) if len(seam) else middle[base])
        if np.linalg.norm(way) < .02 * whole.size:
            way = middle[k] - middle[base]
        out[k] = way / max(np.linalg.norm(way), 1e-9) * far * whole.size
    return out


def result_sheet(eye, label, names, path, removed=None, side=720):
    """Front and back: the whole, the parts pulled apart, and one part taken off."""
    whole = eye.whole
    turn = parts3d.broad_side(whole.points)
    views = ((turn, 18), (turn + 180, 18))
    size = np.bincount(label, whole.area, len(names))
    real = [k for k in range(len(names)) if size[k] and names[k] != UNSURE and k != size.argmax()]
    removed = names.index(removed) if removed else max(real, key=lambda k: size[k], default=None)
    pulled = apart(eye, label, len(names), views)
    rows = []
    for view, far in zip(views, pulled):
        cam, = parts3d.cameras(whole.points, side, [view])
        row = [parts3d.on_paper(eye.look(cam)[0])]
        small = Image.fromarray(parts3d.on_paper(far[0])).resize((side, side), Image.Resampling.LANCZOS)
        row.append(np.asarray(small))
        if removed is not None:
            row.append(parts3d.on_paper(eye.look(cam, np.flatnonzero(label[eye.order] != removed))[0]))
        rows.append(np.hstack(row))
    Image.fromarray(np.vstack(rows)).save(path)
    return names[removed] if removed is not None else None


def same_look(before, after, side=504, views=parts3d.VIEWS[::2]):
    """Largest and mean difference of the two models in the same pictures, in 8-bit steps."""
    a, b = parts3d.Eye(before), parts3d.Eye(after)
    b.gain = a.gain
    worst, total, changed, count = 0, 0., 0, 0
    # A little off the straight views: there, a pixel can lie exactly on an edge and belong to either side.
    for cam in parts3d.cameras(before.points, side, [(yaw + 1.7, min(pitch + 1.3, 89)) for yaw, pitch in views]):
        one, two = (np.asarray(e.look(cam)[0], int) for e in (a, b))
        step = np.abs(one - two).max(2)
        on = (one[..., 3] > 0) | (two[..., 3] > 0)
        worst, total = max(worst, int(step.max())), total + float(step[on].sum())
        changed, count = changed + int((step[on] > 2).sum()), count + int(on.sum())
    return {"views": len(views), "largest_step_of_255": worst, "mean_step_of_255": round(total / count, 5),
            "changed_pixels_share": round(changed / count, 6)}


def records(whole):
    """Every triangle with all its stored corner values, in an order that does not depend on the nodes."""
    rows = []
    for *_, batch in whole.batches:
        keys = sorted(batch.attrs)
        data = np.column_stack([batch.points.reshape(len(batch.points), -1),
                                *(batch.attrs[k].reshape(len(batch.points), -1) for k in keys)])
        rows.extend(hashlib.blake2b(r.tobytes(), digest_size=12).digest() for r in np.ascontiguousarray(data))
    return sorted(rows)


def clean_border(whole, label, patches, chosen, unsure_label, hidden=False):
    protected = (label == unsure_label) | np.isin(patches, list(chosen)) | hidden
    joined = join_specks(whole, label, patches, chosen | set(patches[protected]))
    trimmed, _ = trim_lips(whole, joined)
    trimmed[protected] = label[protected]
    moved = whole.area[trimmed != joined].sum() / whole.area.sum()
    return trimmed, moved


def cut_parts(order):
    out = Path(order["out"])
    unused(*(out / name for name in ("parts.glb", "parts.png", "parts.json", "source_named.glb", "verify.json",
                                     "source_triangles.npz", "inferred_triangles.npz", "pieces")))
    whole = parts3d.Whole(order["model"], order.get("nodes"))
    whole.check_opaque()
    label, names, patch, given = decided(order, out, whole)
    said = json.loads((out / "proposal.json").read_text())
    with np.load(out / "proposal.npz") as data:
        hidden = data["hidden"] if "hidden" in data else np.zeros(len(whole), dtype=bool)
    label, moved = clean_border(whole, label, patch, given, names.index(UNSURE), hidden)
    scene, nodes, rows = regroup(whole, label, names)
    scene.write(out / "parts.glb")
    after = parts3d.Whole(out / "parts.glb", [n for row in nodes.values() for n in row])
    before_rows, after_rows = records(whole), records(after)
    shown = result_sheet(parts3d.Eye(whole), label, names, out / "parts.png") if order.get("nodes") is None else None
    before = Path(order["model"])
    stored = [whole.scene.nodes[n].get("name") for n in whole.names]
    if not all(stored) or len(set(stored)) < len(stored):       # the verifier tells meshes apart by name
        named = parts3d.EditScene(before)
        for n in whole.names:
            whole.names[n] = named.nodes[n]["name"] = f"{whole.names[n]}.{n}" if stored.count(stored[list(whole.names).index(n)]) > 1 else whole.names[n]
        before = out / "source_named.glb"
        named.write(before)
    sources = sorted({whole.names[n] for n in whole.node.tolist()})
    parts3d.write_json(out / "verify.json", {"version": 1, "before": str(before), "after": "parts.glb",
                                             "parts": [{"id": "split", "before": sources, "after": sum(nodes.values(), [])}]
                                             + [{"id": n, "before": [n], "after": [n]} for i, n in whole.names.items()
                                                if i not in set(whole.node.tolist())], "regions": []})
    np.savez_compressed(out / "source_triangles.npz", **rows)
    np.savez_compressed(out / "inferred_triangles.npz", **{n: row[hidden[row]] for n, row in rows.items()})
    report = {"model": order["model"], "result": "parts.glb", "sheet": "parts.png", "removed_in_sheet": shown,
              "parts": {n: {"nodes": nodes[n], "triangles": len(rows[n]),
                            "inferred_triangles": int(hidden[rows[n]].sum()),
                            "open_edges": int((parts3d.Whole(out / "parts.glb", nodes[n]).edge_count == 1).sum())} for n in nodes},
              "not_found": [name for name in order["parts"] if name not in nodes or name in said.get("not_found", ())],
              "found_in_views": said.get("found_in_views", {}), "minimum_views": said.get("minimum_views", MIN_VIEWS),
              "inferred_source_triangles": "inferred_triangles.npz",
              "unsure_triangles": len(rows.get(UNSURE, ())),
              "every_triangle_unchanged": before_rows == after_rows, "put_back_together": same_look(whole, after) if order.get("nodes") is None else None,
              "feet_moved_share": round(moved, 5), "verify_order": "verify.json",
              "next": "Parts are open where they were joined. complete.py closes them and fills the place beneath."}
    if order.get("pieces"):
        (out / "pieces").mkdir(exist_ok=True)
        for name, leaves in nodes.items():
            alone = parts3d.EditScene(out / "parts.glb")
            for i in [i for i in alone.active() if "mesh" in alone.nodes[i] and alone.nodes[i].get("name") not in leaves]:
                alone.remove_mesh(i)
            alone.write(out / "pieces" / f"{name}.glb")
        report["pieces"] = [f"pieces/{n}.glb" for n in nodes]
    parts3d.write_json(out / "parts.json", report)
    return report


def run(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("propose", "cut"))
    parser.add_argument("order", type=Path)
    args = parser.parse_args(argv)
    order = read_order(args.order)
    if args.action == "cut":
        return cut_parts(order)
    if order["parts"]:
        import gpu_cards
        gpu_cards.bind()            # the finder takes its turn in the queue of the chosen card
    return propose(order)


def main(argv=None):
    try:
        answer = {"ok": True, **run(argv)}
    except (ValueError, OSError, KeyError, RuntimeError) as error:
        answer = {"ok": False, "error": str(error) or type(error).__name__}
    print(json.dumps(answer))
    return 0 if answer["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
