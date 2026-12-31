"""Resolve caller-named cutout corrections with the layer finder's crop search."""

from cutout import expand_place_key, normalize_places

MASKS, MATTE, SETTLED = "look-masks.png", "look-matte.png", "looked-at.png"     # here, for a plan reads them on a Python without numpy
NUMBERS = "place-numbers.png"   # where each number of this picture stood last

PLACE_ACTIONS = ("keep", "drop", "other", "despill")
OPEN = 3        # the edge model decides this many pixels inside the border of a drop area


def place_action(entry):
    return next(a for a in PLACE_ACTIONS if a in entry)


def place_prompt(entry):
    return entry.get("element", True) if "despill" in entry else entry[place_action(entry)]


def is_numbered(entry):
    def is_id(key):
        try:
            return bool(expand_place_key(key))
        except ValueError:
            return False

    return isinstance(entry, dict) and bool(entry) and all(is_id(key) for key in entry)


def ordering(value):
    """IDs in caller order, including numbered answers interleaved with named entries."""
    rows = value if isinstance(value, list) else [
        entry for key, val in (value or {}).items()
        for entry in (val if key == "named" else [{key: val}])
    ]
    named = 0
    order = []
    for row in rows:
        if is_numbered(row):
            order.extend(normalize_places(row).items())
        else:
            named += 1
            order.append((f"N{named}", None))
    return order


def unique_order(order):
    """Use the last answer to each ID, in that answer's original position."""
    last = {oid: i for i, (oid, _) in enumerate(order)}
    return [row for i, row in enumerate(order) if i == last[row[0]]]


def _crossing_sides(edges):
    def turn(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    for i, (a, b) in enumerate(edges):
        for j, (c, d) in enumerate(edges[i + 2:], i + 2):
            if i == 0 and j == len(edges) - 1:
                continue  # First and last sides are adjacent.
            if any(max(a[k], b[k]) < min(c[k], d[k]) or max(c[k], d[k]) < min(a[k], b[k])
                   for k in (0, 1)):
                continue
            if turn(a, b, c) * turn(a, b, d) <= 0 and turn(c, d, a) * turn(c, d, b) <= 0:
                return True
    return False


def answers(value):
    """Return numbered answers and caller places, accepting either or both."""
    if isinstance(value, list):
        numbered, named = {}, []
        for row in value:
            if is_numbered(row):
                numbered.update(normalize_places(row))
            else:
                named.append(row)
    elif isinstance(value, dict):
        numbered = {k: v for k, v in value.items() if k != "named"}
        named = value.get("named", [])
    else:
        return normalize_places(value), []
    if not isinstance(named, list):
        raise ValueError("places.named must be a list of named places")
    if named:
        from segment import _valid_box, _valid_points

        for entry in named:
            if not isinstance(entry, dict) or set(entry) - {*PLACE_ACTIONS, "element", "box", "points", "box_mode", "line", "width", "area"}:
                raise ValueError("A place takes keep, drop, other or despill with an optional box and points.")
            acts = set(entry) & set(PLACE_ACTIONS)
            if len(acts) != 1:
                raise ValueError("A named place needs exactly one of keep, drop, other or despill.")
            if "area" in entry:
                if (not acts <= {"keep", "drop"} or entry[place_action(entry)] is not True
                        or set(entry) - {*acts, "area"}):
                    raise ValueError("A places area needs keep:true or drop:true and area only.")
                vertices = _valid_points(entry["area"], "area")
                if vertices[-1] == vertices[0]:
                    vertices = vertices[:-1]
                edges = list(zip(vertices, vertices[1:] + vertices[:1]))
                if _crossing_sides(edges):
                    raise ValueError("A places area cannot have crossing sides.")
                if len(vertices) < 3 or abs(sum(x*y1 - x1*y for (x, y), (x1, y1) in edges)) < 1:
                    raise ValueError("A places area needs at least three vertices enclosing a region.")
                continue
            if "line" in entry or "width" in entry:
                if (not acts <= {"keep", "drop"} or entry[place_action(entry)] is not True
                        or set(entry) - {*acts, "line", "width"}):
                    raise ValueError("A places line needs keep:true or drop:true, line and width only.")
                if len(_valid_points(entry.get("line"), "line")) < 2:
                    raise ValueError("A places line needs at least two [x, y] points.")
                if type(entry.get("width")) is not int or entry["width"] < 1:
                    raise ValueError("A places line width must be a positive integer in source pixels.")
                continue
            if "despill" in entry and not (isinstance(entry["despill"], bool) or entry["despill"] in ("strands", "rims")):
                raise ValueError("A place's despill must be true, false, 'strands' or 'rims'.")
            if "element" in entry and ("despill" not in entry or not isinstance(entry["element"], str)
                                       or not entry["element"].strip()):
                raise ValueError("Use element with a colour-only despill place to name what to find.")
            phrase = place_prompt(entry)
            if phrase is not True and (not isinstance(phrase, str) or not phrase.strip()):
                raise ValueError("Name the place in words, or use true with points")
            if entry.get("box_mode", "outline") not in ("outline", "box"):
                raise ValueError("A places box_mode must be 'outline' or 'box'.")
            if entry.get("box_mode") == "box" and ("box" not in entry or "points" in entry):
                raise ValueError("A place with box_mode='box' needs a box without points.")
            if phrase is True and not (entry.get("points") or box_place(entry)):
                raise ValueError("A place without words needs points or a literal box")
            if "box" in entry:
                _valid_box(entry["box"])
            if "points" in entry:
                _valid_points(entry["points"])
    return normalize_places(numbered), named


def validate_bounds(named, size):
    width, height = size
    for entry in named:
        x0, y0, x1, y1 = entry.get("box", (0, 0, width, height))
        if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
            raise ValueError(f"A places box lies outside the {width} × {height} picture.")
        if any(not (0 <= x < width and 0 <= y < height) for x, y in entry.get("points", [])):
            raise ValueError(f"A places point lies outside the {width} × {height} picture.")
        if any(not (0 <= x < width and 0 <= y < height) for x, y in entry.get("line", [])):
            raise ValueError(f"A places line point lies outside the {width} × {height} picture.")
        if any(not (0 <= x < width and 0 <= y < height) for x, y in entry.get("area", [])):
            raise ValueError(f"A places area vertex lies outside the {width} × {height} picture.")
        if any(not (x0 <= x < x1 and y0 <= y < y1) for x, y in entry.get("points", [])):
            raise ValueError("A places point lies outside its box.")


def box_place(entry):
    if mode := entry.get("box_mode"):
        return mode == "box"
    return (entry.get("other") is True or ("despill" in entry and "element" not in entry)) and (
        "box" in entry and not entry.get("points"))


def wand_place(entry):
    """A pointed drop without words takes the ground at its points by colour."""
    return entry.get("drop") is True and bool(entry.get("points")) and not entry.get("box_mode")


def wand_region(source, info, alpha, second=False):
    """Point the wand of this place at the cutout as it is now, and write into `info` what it found. None opens nothing.
    With a `second` matte the answer is checked against that one afterwards."""
    import numpy as np
    import cutout_wand

    (rect, patch), info["wand"] = cutout_wand.pick(source, alpha, info["points"], info.get("box"), second)
    for key in ("reason", "outline", "found_pixels", "opened"):
        info.pop(key, None)
    info["found"] = bool(patch.any())
    if not info["found"]:
        info["reason"] = cutout_wand.refused(info["wand"]) or "nothing is left to open there"
        return None
    ys, xs = patch.nonzero()
    kept = alpha > cutout_wand.CLEAR
    gone = int(np.count_nonzero(patch & kept[rect]))
    top, left = rect[0].start, rect[1].start
    info.update(outline=[int(xs.min()) + left, int(ys.min()) + top, int(xs.max()) + left + 1, int(ys.max()) + top + 1],
                found_pixels=len(xs),
                opened={"pixels": gone, "percent": round(100 * gone / max(1, int(np.count_nonzero(kept))), 1)})
    region = np.zeros(alpha.shape, bool)
    region[rect] = patch
    return region


def line_mask(entry, size):
    from PIL import Image, ImageDraw
    import numpy as np

    w, h = size
    width = min(entry["width"], 2 * max(w, h) + 1)
    points = [(min(w - 1, round(x)), min(h - 1, round(y))) for x, y in entry["line"]]
    if width % 2 == 0:
        # Even strokes sit between pixel centres so their caps and sides share the same width.
        mask = np.zeros((h, w), bool)
        radius = width / 2
        for (x0, y0), (x1, y1) in zip(points, points[1:]):
            left, right = max(0, min(x0, x1)-width//2), min(w, max(x0, x1)+width//2+1)
            top, bottom = max(0, min(y0, y1)-width//2), min(h, max(y0, y1)+width//2+1)
            y, x = np.ogrid[top:bottom, left:right]
            x, y = x - x0 - .5, y - y0 - .5
            dx, dy = x1 - x0, y1 - y0
            t = np.clip((x * dx + y * dy) / max(1, dx*dx + dy*dy), 0, 1)
            mask[top:bottom, left:right] |= (x - t*dx)**2 + (y - t*dy)**2 <= radius**2
        return mask
    image = Image.new("1", size)
    pen = ImageDraw.Draw(image)
    pen.line(points, fill=1, width=width)
    for x, y in points:
        left, top = x - width // 2, y - width // 2
        pen.ellipse((left, top, left + width - 1, top + width - 1), fill=1)
    return np.asarray(image)


def find(source, named, *, out_dir, device):
    return find_many([(source, named)], out_dir=out_dir, device=device)[0]


def find_many(pictures, *, out_dir, device):
    """Return one canvas mask and finding record for each place in each picture.

    A wand has no mask yet: it looks at the cutout when its turn comes."""
    from pathlib import Path
    import numpy as np
    from PIL import Image, ImageDraw
    from part_split import split_many

    root = Path(out_dir)
    jobs, index, results = [], [], []
    for picture, (source, named) in enumerate(pictures):
        file = root / f"source-{picture}.png"
        h, w = source.shape[:2]
        found = []
        results.append(found)
        for i, entry in enumerate(named):
            words = place_prompt(entry)
            x0, y0, x1, y1 = entry.get("box", [0, 0, w, h])
            x0, y0 = int(x0), int(y0)
            x1, y1 = min(w, int(np.ceil(x1))), min(h, int(np.ceil(y1)))
            info = {"id": f"N{i + 1}", **entry, "found": False, "changed_pixels": 0}
            found.append((info, None))
            if "line" in entry or "area" in entry:
                if "line" in entry:
                    region = line_mask(entry, (w, h))
                else:
                    polygon = Image.new("1", (w, h))
                    ImageDraw.Draw(polygon).polygon([tuple(p) for p in entry["area"]], fill=1)
                    region = np.asarray(polygon)
                ys, xs = region.nonzero()
                info.update(found=True, outline=[int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1],
                            found_pixels=len(xs))
                found[i] = info, region
                continue
            if x0 >= x1 or y0 >= y1 or any(not (x0 <= x < x1 and y0 <= y < y1) for x, y in entry.get("points", [])):
                info["reason"] = "box or points are outside the requested part of the picture"
                continue
            if wand_place(entry):
                continue
            region = np.zeros((h, w), dtype=bool)
            region[y0:y1, x0:x1] = True
            if box_place(entry):
                info.update(found=True, outline=[x0, y0, x1, y1], found_pixels=int(region.sum()))
                found[i] = info, region
                continue
            if not file.exists():
                Image.fromarray(source).save(file)
            jobs.append({"image": file, "elements": [{"name": "area", "mask": region}],
                         "parts": {"place": words if words is not True else "pointed place"},
                         "hints": {"place": {"points": entry.get("points"), "point_only": words is True}},
                         "margin": 0.25, "raw": True})
            index.append((found, i))
    matches = split_many(jobs, out_root=root / "finder", device=device) if jobs else []
    for (found, i), (rows, _) in zip(index, matches):
        info, _ = found[i]
        if not rows:
            info["reason"] = "SAM 3 found no outline for this place"
            continue
        row = rows[0]
        mask = row["mask"] >= 0.5
        ys, xs = np.nonzero(mask)
        info.update(found=True, outline=[int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1],
                    found_pixels=int(mask.sum()), confidence=row["score"])
        found[i] = info, mask
    return results


def asks_rims(despill, named):
    """Whether rims works in this step, on the whole cutout or in places."""
    return despill == "rims" or any(entry.get("despill") == "rims" for entry in named)


def uses_models(step):
    from cutout import resolve_engine

    looks = bool(step.get("rim_walk")) and step.get("device") != "cpu"      # the first page solves the edge once more, on a card
    if resolve_engine(step) != "alpha":
        return False, looks
    numbered, named = answers(step.get("places"))
    rims = asks_rims(step.get("despill"), named)
    searches = any("line" not in entry and "area" not in entry and not box_place(entry) and not wand_place(entry)
                   for entry in named)
    if step.get("hard_alpha"):
        return searches, looks
    refits = rims or any("keep" in entry or "drop" in entry for entry in named)
    refits |= "keep" in numbered.values() and bool(named)     # a place that an earlier answer moved comes back with its edge
    if not refits and "drop" in numbered.values():
        offers = saved_offer_index(step.get("input"))
        refits = offers is None or any(
            o["kind"] != "detached piece" and numbered.get(o["id"], numbered.get("ALL")) == "drop"
            for o in offers
        )
    return searches, refits or looks


def drop_line_example(entry):
    import json

    if "drop" not in entry or "box" not in entry or entry.get("found"):
        return None
    x0, y0, x1, y1 = entry["box"]
    x, y = int((x0 + x1) / 2), int((y0 + y1) / 2)
    if x1 - x0 >= y1 - y0:
        line = [[int((3*x0 + x1)/4), y], [int((x0 + 3*x1)/4), y]]
    else:
        line = [[x, int((3*y0 + y1)/4)], [x, int((y0 + 3*y1)/4)]]
    return json.dumps({"drop": True, "line": line, "width": 1})


def saved_offer_index(value):
    """Use a known sheet at planning. Same-job references may not have one yet."""
    import json
    from pathlib import Path
    from PIL import Image

    if not isinstance(value, (str, Path)) or str(value).startswith("@"):
        return None
    path = Path(value)
    if not path.is_file() or not path.with_name("offers-masks.png").is_file():
        return None
    try:
        doc = json.loads(path.with_name("cutout.json").read_text())
        if path.name.startswith("cutout-") and path.name != doc.get("offers_for"):
            return None
        with Image.open(path) as source, Image.open(path.with_name("offers-masks.png")) as mask:
            if source.size != mask.size:
                return None
        offers = [*(doc.get("offers") or []), *doc.get("look_first", [])]
        if offers and all(o.get("id") and o.get("kind") for o in offers):
            return offers
    except (AttributeError, OSError, TypeError, ValueError):
        return None
    return None
