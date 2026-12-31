"""A finder that keeps Ming's outlines and uses the source for every visible pixel."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

import layer_discover
import layer_leftovers
import layer_order
from layer_own import box, named, select_piece
from paths import contained

SCHEMA = "artpipe.ming-outlines/1"
TAKES = ("A", "B")


def parts(elements):
    from layer_tree import ROLES

    rows = []
    for item in elements or ():
        if not isinstance(item, (str, dict)):
            raise ValueError("Each Ming part needs a name or an object with name and say")
        data = {"name": named(item), "say": item} if isinstance(item, str) else item
        name = data.get("name") or named(data.get("say") or "")
        if not isinstance(name, str) or name != named(name) or name.startswith("_"):
            raise ValueError(f"Use a plain layer name for {name!r}")
        if data.get("role") and data["role"] not in ROLES:
            raise ValueError(f"Unknown layer role {data['role']!r}")
        row = {k: data[k] for k in ("parent", "of", "side", "part", "stratum", "stratum_of", "moves_with") if k in data}
        rows.append({**row, "name": name, "say": data.get("say") or name.replace("_", " "),
                     "role": data.get("role") or "object", **({"found": "group"} if data.get("group") else {})})
    by_name = {r["name"]: r for r in rows}
    if not rows or len(by_name) != len(rows):
        raise ValueError("Ming needs distinct parts listed front to back in elements")
    for row in rows:
        seen, parent = {row["name"]}, row.get("parent")
        while parent:
            if parent in seen or parent not in by_name:
                raise ValueError(f"Invalid parent {parent!r} for {row['name']}")
            seen.add(parent)
            parent = by_name[parent].get("parent")
    if not any(r.get("found") != "group" for r in rows):
        raise ValueError("Ming needs at least one part with pixels")
    return rows


BACKING = ("background", "backdrop", "scene")
ADDED = ("Ming gives its last entry the whole canvas, so `{}` was added behind your entries. If one of them is the background, "
         "give it role scene and it takes that place.")
JOINED = ("`{}` showed nothing of its own in either draft while everything behind your entries did, so it is the background. "
          "If it is a thing, Ming did not find it.")
ALONE = .1                  # of an entry's own outline shows in front: less is an entry that lies behind all others


def with_background(rows):
    """(rows, the name of the background that was added, or None). Ming spreads whatever stands last over the whole canvas, so the
    background stands last: the one the caller marks, else an added one, which `_same_background` may join to an entry afterwards."""
    leaf = [r for r in rows if r.get("found") != "group"]
    if leaf[-1]["role"] == "scene":
        return rows, None
    if marked := [r for r in leaf if r["role"] == "scene" or r["name"] in BACKING]:
        return [*(r for r in rows if r is not marked[-1]), {**marked[-1], "role": "scene"}], None
    taken = {r["name"] for r in rows}
    name = next(n for n in (*BACKING, "ming_background") if n not in taken)
    return [*rows, {"name": name, "say": "everything behind the named things, the plain surroundings", "role": "scene"}], name


def _same_background(takes, scope):
    """The caller's lowest entry that shows nothing of its own in both takes while the added last one does, or None: a background
    in other words. Things show in front, however small they are."""
    count = len(takes["A"])

    def shows(tag, i):
        mask = np.asarray(takes[tag][i], bool) & scope
        front = mask & ~np.any([np.asarray(m, bool) for k, m in enumerate(takes[tag][:-1]) if k < i], axis=0) if i else mask
        return front.sum() > ALONE * mask.sum()
    if not all(shows(tag, count - 1) for tag in TAKES):
        return None
    return next((i for i in reversed(range(count - 1)) if not any(shows(tag, i) for tag in TAKES)), None)


def _partition(masks, scope):
    owner = np.full(scope.shape, -1, np.int32)
    for i, mask in enumerate(masks):
        owner[scope & mask & (owner < 0)] = i
    return owner


def _remainder(owner, source, scope, ground):
    """Close same-paint contacts. Leave ambiguous components with the named remainder."""
    free = (owner < 0) & scope
    if not free.any():
        return
    for at, _, piece in layer_leftovers._components(free):
        near = layer_leftovers._window(owner, at, fill=-1)
        rgb = layer_leftovers._window(source[..., :3], at)
        rim = (cv2.dilate(piece.astype(np.uint8), layer_leftovers.CROSS) > 0) & ~piece
        paint = np.median(rgb[piece], axis=0)
        found = []
        for label in np.unique(near[rim & (near >= 0) & (near != ground)]):
            edge = rim & (near == label)
            delta = np.max(np.abs(paint - np.median(rgb[edge], axis=0)))
            if delta <= layer_leftovers.PAINT:
                found.append((delta, int(label)))
        found.sort()
        if found and (len(found) == 1 or found[0][0] < found[1][0]):
            x, y, x1, y1 = at
            owner[y:y1, x:x1][piece[1:-1, 1:-1]] = found[0][1]


def _rename(members, mapping):
    names = {r["name"] for r in members}
    if set(mapping) - names or any(not v or v != named(v) for v in mapping.values()):
        raise ValueError("rename must map existing part names to plain new names")
    if len({mapping.get(n, n) for n in names}) != len(names):
        raise ValueError("Two parts would have the same name; a swap must list both names")
    sides = {p["name"]: p.get("side") for p in members}
    for row in members:
        name = row["name"]
        if name in mapping and mapping[name] in sides:
            row["side"] = sides[mapping[name]]
        for key in ("name", "parent", "of", "stratum_of", "moves_with", "rest_of"):
            if isinstance(row.get(key), str):
                row[key] = mapping.get(row[key], row[key])
        if isinstance(row.get("moves_with"), dict) and row["moves_with"].get("to") in mapping:
            row["moves_with"]["to"] = mapping[row["moves_with"]["to"]]


def _regions(owner, alternatives, selected, names, rest):
    """Number connected disagreements separately for each pair of rival owners."""
    labels = np.zeros(owner.shape, np.int32)
    pieces = []

    def add(mask, reason, about=()):
        if not mask.any():
            return
        # Individual pieces share one contact sheet; isolated tiny flecks use a single entry.
        flecks = []
        for (x, y, x1, y1), area, piece in layer_leftovers._components(mask):
            if area < 4:
                flecks.append((x, y, x1, y1, piece))
                continue
            take = piece[1:-1, 1:-1]
            labels[y:y1, x:x1][take] = len(pieces) + 1
            pieces.append({"id": len(pieces) + 1, "reason": reason, "about": list(about),
                           "at": [x, y, x1, y1], "pixels": int(area)})
        if flecks:
            number = len(pieces) + 1
            for x, y, x1, y1, piece in flecks:
                labels[y:y1, x:x1][piece[1:-1, 1:-1]] = number
            pieces.append({"id": number, "reason": f"{reason} flecks", "about": list(about),
                           "at": box(labels == number), "pixels": sum(int(p.sum()) for *_, p in flecks)})

    a, b = alternatives
    changed = (a != b) & (owner != rest)
    for i, j in np.unique(np.stack((a[changed], b[changed]), axis=1), axis=0):
        add(changed & (a == i) & (b == j), "takes differ", [names[k] for k in (i, j) if k >= 0])
    for i in range(len(selected)):
        for j in range(i + 1, len(selected)):
            add(selected[i] & selected[j] & ((owner == i) | (owner == j)) & (labels == 0),
                "overlap", (names[i], names[j]))
    add((owner == rest) & (labels == 0), "rest")
    return labels, pieces


def _sheet(source, owner, names, labels, pieces, dest, *, width=250):
    """A source overview with region numbers and a magenta view of each part."""
    cards = [(name, i, False) for i, name in enumerate(names)]
    cards.extend((f"{p['id']}. {p['reason']}", p["id"], True) for p in pieces)
    image = Image.fromarray(source).convert("RGB")
    image.thumbnail((1000, 660))
    pen = ImageDraw.Draw(image)
    for p in sorted(pieces, key=lambda p: -p["pixels"])[:40]:
        x, y, x1, y1 = p["at"]
        scale = image.width / source.shape[1]
        pen.text(((x + x1) * scale / 2, (y + y1) * scale / 2), str(p["id"]),
                 fill="yellow", stroke_width=2, stroke_fill="black")
    pages = []
    for start in range(0, len(cards), 48):
        path = dest if start == 0 else dest.parent / "questions" / f"{dest.stem}-{1 + start // 48}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        _page(source, image, owner, labels, cards[start:start + 48], path, width)
        pages.append(path.relative_to(dest.parent).as_posix())
    return pages


def _page(source, image, owner, labels, cards, dest, width):
    count = (len(cards) + 3) // 4
    sheet = Image.new("RGB", (4 * width, image.height + count * 152), "#202020")
    sheet.paste(image, (0, 0))
    pen = ImageDraw.Draw(sheet)
    for i, (name, label, question) in enumerate(cards):
        mask = (labels if question else owner) == label
        px, py = (i % 4) * width, image.height + i // 4 * 152
        pen.text((px + 6, py + 4), name, fill="white")
        if mask.any():
            x, y, x1, y1 = box(mask)
            pad = 8 if question else 0
            at = np.s_[max(0, y - pad):y1 + pad, max(0, x - pad):x1 + pad]
            tile = source[at].copy()
            if question:
                region = mask[at].astype(np.uint8)
                border = region.astype(bool) & ~(cv2.erode(region, layer_leftovers.CROSS) > 0)
                tile[border] = (255, 220, 30, 255)
            else:
                tile[..., 3][~mask[at]] = 0
            small = Image.fromarray(tile)
            small.thumbnail((width - 12, 124), Image.Resampling.NEAREST)
            plate = Image.new("RGBA", small.size, "magenta")
            plate.alpha_composite(small)
            sheet.paste(plate.convert("RGB"), (px + 6, py + 22))
            if not question:
                cy, cx = np.unravel_index(np.asarray(small)[..., 3].argmax(), (small.height, small.width))
                pen.text((px + 6 + int(cx), py + 22 + int(cy)), name, fill="yellow",
                         stroke_width=2, stroke_fill="black")
    sheet.save(dest)


def run(step, dest, picture, *, previous=None, archive=None, subject=None, runner=None):
    from layer_splitter import outline_takes
    from layer_steps import load_source

    source = load_source(picture)
    h, w = source.shape[:2]
    sha = hashlib.sha256(Path(picture).read_bytes()).hexdigest()
    scope = source[..., 3] > 0
    shown = scope.copy()
    members = parts(step["elements"]) if step.get("elements") else None
    if previous or archive:
        where = Path(previous).with_name("takes.json") if previous else Path(archive)
        if not where.is_file():
            raise ValueError("engine=ming revises only a Ming proposal, and there is no takes.json beside this one; answer it without engine=ming")
        state = json.loads(where.read_text(encoding="utf-8"))
        if state.get("schema") != SCHEMA or state.get("source_sha256") != sha:
            raise ValueError("Ming takes must use this exact source picture")
        added, joined = state.get("added"), state.get("joined")
        if members is not None and members != state.get("specs"):
            raise ValueError("Saved takes have different names, order, or prompts")
        with np.load(contained(where.parent, state["rasters"]), allow_pickle=False) as data:
            takes = {tag: data[tag] for tag in TAKES}
            scope, edits = data["scope"], data["edits"].copy()
            labels = data["pieces"]
        members = state["members"]
        specs = state["specs"]
        count, picks = state["count"], dict(state["pick"])
    else:
        specs = [dict(r) for r in members]
        (members, added), joined = with_background(members), None
        members = [dict(r) for r in members]
        leaf = [r for r in members if r.get("found") != "group"]
        count, picks = len(leaf), {}
        model_source = source
        if subject:
            with Image.open(subject) as image:
                if image.size != (w, h):
                    raise ValueError("subject must match the source canvas")
                alpha = np.asarray(image.convert("L"))
                scope &= alpha >= 128
                model_source = source.copy()
                model_source[..., 3] = np.minimum(source[..., 3], alpha)
        takes = outline_takes(model_source, [{**r, "description": r["say"]} for r in leaf], dest, runner=runner)
        if added and np.any(scope) and (same := _same_background(takes, scope)) is not None:
            joined, mine = leaf[same]["name"], leaf[-1]["name"]
            takes = {tag: [m for i, m in enumerate(masks) if i != same] for tag, masks in takes.items()}
            row = {**leaf[same], "role": "scene"}       # the caller's name, in the place of the added entry
            members = [row if r["name"] == mine else r for r in members if r["name"] != joined]
            leaf, added, count = [r for r in members if r.get("found") != "group"], None, count - 1
        if (added or joined) and not scope.all():                   # a cutout has no background of its own inside its outline
            takes = {tag: np.concatenate([np.asarray(m, bool)[:-1], np.zeros((1, h, w), bool)]) for tag, m in takes.items()}
        edits = np.full((h, w), -1, np.int32)
        labels = np.zeros((h, w), np.int32)
    leaf = [r for r in members if r.get("found") != "group"]
    rest = count
    if len(leaf) == count:
        groups = [r["name"] for r in members if r.get("found") == "group" and not r.get("parent")]
        parent = groups[0] if len(groups) == 1 and all(r.get("parent") for r in leaf if r["role"] != "scene") else None
        name = (parent or "subject")[:34] + "_rest"
        if any(r["name"] == name for r in members):
            raise ValueError(f"{name} is reserved for unplaced pixels")
        row = {"name": name, "say": "unplaced source paint", "role": "object"}
        if parent:
            row.update(parent=parent, rest_of=parent)
        leaf.append(row)
        members.append(row)
    names_before = [p["name"] for p in leaf]
    edits = np.asarray(edits, np.int32)
    if (scope.shape != (h, w) or labels.shape != (h, w) or edits.shape != (h, w)
            or any(np.asarray(takes[tag]).shape != (count, h, w) for tag in TAKES)
            or np.any((edits < -1) | (edits >= len(leaf)))):
        raise ValueError("Saved Ming take masks do not match their source or part list")
    scope = scope.astype(bool) & shown
    _rename(members, step.get("rename") or {})
    added, joined = ((step.get("rename") or {}).get(n, n) for n in (added, joined))
    names = [p["name"] for p in leaf]
    for name, take in (step.get("pick") or {}).items():
        if name not in names_before[:count] or take not in TAKES:
            raise ValueError(f"pick needs an original part and take A or B: {name!r}")
        picks[str(names_before.index(name))] = take
    ground = next((i for i, p in enumerate(leaf[:count]) if p["role"] == "scene"), None)
    scoped_ground = ground if np.any(shown & ~scope) else None
    inside = [scope if i != scoped_ground else np.zeros_like(scope) for i in range(count)]
    selected = [np.asarray(takes[picks.get(str(i), "A")][i], bool) & inside[i] for i in range(count)]
    order = list(reversed(layer_order.stack_order(list(reversed(names[:count])), {"parts": members}, group_things=False)))
    ids = [names.index(n) for n in order]
    owner = np.asarray(ids + [-1], np.int32)[_partition([selected[i] for i in ids], scope)]
    _remainder(owner, source, scope, ground)
    if ground is not None:
        owner[shown & ~scope] = ground
    owner[shown & (owner < 0)] = rest
    owner[shown & (edits >= 0)] = edits[shown & (edits >= 0)]
    used = np.zeros((h, w), bool)
    for move in step.get("give_to") or ():
        number = move.get("piece")
        place = labels == number if type(number) is int else shown
        if not place.any():
            raise ValueError(f"No place numbered {number!r} in that proposal")
        modifiers = ("mask", "point", "points", "box", "boxes")
        selection = {k: v for k, v in move.items() if k != "piece"} if any(move.get(k) is not None for k in modifiers) else move
        sel = select_piece(source, owner, names, selection, pieces={number: place}) & shown & place
        if not sel.any():
            raise ValueError("give_to selects no visible pixels")
        if (sel & used).any():
            raise ValueError("give_to selects pixels already assigned by this answer")
        if "name" in move:
            name = move["name"]
            if name != named(name) or any(p["name"] == name for p in members):
                raise ValueError(f"Use a new plain part name: {name!r}")
            row = {"name": name, "say": name.replace("_", " "), "role": "object"}
            if (parent := move.get("parent")) is not None:
                if not any(p["name"] == parent for p in members):
                    raise ValueError(f"Invalid parent {parent!r} for {name}")
                row["parent"] = parent
            names.append(name)
            leaf.append(row)
            members.append(row)
        target = names.index(move.get("to") or move["name"])
        if np.all(owner[sel] == target):
            raise ValueError(f"give_to selection already belongs to {names[target]!r}")
        used |= sel
        owner[sel] = edits[sel] = target

    alternatives = [_partition([mask & valid for mask, valid in zip(np.asarray(takes[tag], bool), inside)], scope)
                    for tag in TAKES]
    visible_claims = [m & (edits < 0) & (owner != rest) for m in selected]
    # An explicit move resolves that spot even when the two original drafts still disagree.
    labels, questions = _regions(owner, [np.where(edits >= 0, -1, a) for a in alternatives],
                                 visible_claims, names, rest)
    for i, p in enumerate(members, 1):
        p["id"] = f"L{i}"
    rows = []
    front_to_back = list(range(rest + 1))
    for i in range(rest + 1, len(leaf)):
        carrier = names.index(leaf[i]["parent"]) if leaf[i].get("parent") in names else ground
        at = front_to_back.index(carrier if carrier in front_to_back else rest)
        front_to_back.insert(at, i)
    for rank, i in enumerate(front_to_back):
        part = leaf[i]
        mask = owner == i
        if mask.any():
            rows.append({**part, "mask": mask, "box": box(mask), "area": int(mask.sum()),
                         "order": len(leaf) - rank, "source": "ming_outline"})
    within = {p["name"]: {"parent": p["parent"]} for p in members
              if any(g.get("found") == "group" and g["name"] == p.get("parent") for g in members)}
    looked = "answered" if previous else "not looked at"
    empty = {added, joined} - {r["name"] for r in rows}
    tree = {"schema": "artpipe.parttree/1", "width": w, "height": h, "parts": [p for p in members if p["name"] not in empty], "within": within,
            "round": [r["name"] for r in rows], "questions": questions, "source_sha256": sha, "review": looked}
    extra = {"tree": "tree.json", "source_sha256": sha, "review": looked}
    sheets = {tag: _sheet(source, alternative, names[:count], labels, [], dest / f"take-{tag}.png")
              for tag, alternative in zip(TAKES, alternatives)}
    sheets["review"] = _sheet(source, owner, names, labels, questions, dest / "preview.png")
    np.savez_compressed(dest / "takes.npz", **{tag: np.asarray(takes[tag], bool) for tag in TAKES},
                        scope=scope, edits=edits, pieces=labels)
    state = {"schema": SCHEMA, "source_sha256": sha, "specs": specs, "members": members, "count": count,
             "rasters": "takes.npz", "pick": picks, "added": added, "joined": joined}
    report = {"engine": "ming", "review": looked, "questions": questions, "rest_px": int((owner == rest).sum()),
              "names": names, "sheets": sheets,
              "not_found": {tag: [name for name, mask in zip(names, takes[tag]) if not np.any(mask) and name not in empty] for tag in TAKES}}
    if added or joined:
        report["notes"] = [ADDED.format(added) if added else JOINED.format(joined)]
    for file, doc in (("tree.json", tree), ("takes.json", state), ("find.json", report)):
        (dest / file).write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    from capabilities.layerfind.run import LEGACY

    masks = [{**r, "role": LEGACY.get(r["role"], "element")} for r in rows]
    return layer_discover.save_elements(masks, dest, size=(w, h), source=Path(picture).name, extra=extra)
