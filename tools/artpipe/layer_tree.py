"""Semantic part tree `artpipe.parttree/1`: meaning, carriers, motions, orders, questions and changes.

`tree.json` sits beside `layerset.json`. A layer and its row share one name; a group or divided thing has a row
without raster. Every new field is optional so old trees from `part_split` load unchanged.

Public API:
- `load(path)` / `save(tree, dest)`: read and write `artpipe.parttree/1` JSON.
- `problems(tree, layers=None)`: plain-sentence structural, semantic, motion and cross-layer checks.
- `apply(tree, rows, changes) -> (tree, rows, told)`: apply caller edits (`add`, `join`, `split`, `drop`, `set`,
  `front`), one verb per entry, refusing the whole list without changing anything on any bad entry.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from pathlib import Path
from paths import valid_layer_name as _valid_name

SCHEMA = "artpipe.parttree/1"
ROLES = ("character", "clothing", "item", "object", "scene", "shadow", "reflection", "effect")
BINDINGS = ("soft", "stiff")
SIDES = ("l", "r")
STRATA = ("front", "back", "none")
MOTION_KINDS = ("turn", "swing", "hinge", "slide", "bend", "flow", "scale_from")
CHANGE_VERBS = ("add", "join", "split", "drop", "set", "front")

# Maps tree `role` to `layerset.ROLES` (`(standalone_role, child_role)`).
ROLE_MAP = {
    "character": ("figure", "part"),
    "clothing": ("element", "part"),
    "item": ("element", "part"),
    "object": ("element", "part"),
    "scene": ("background", "background"),
    "shadow": ("shadow", "shadow"),
    "reflection": ("effect", "effect"),
    "effect": ("effect", "effect"),
}


def layer_role(role: str | None, *, has_parent: bool = False) -> str:
    """Map a tree row's `role` to the corresponding `layerset.ROLES` value."""
    pair = ROLE_MAP.get(role or "object")
    if pair is None:
        raise ValueError(f"tree role {role!r} must be one of {ROLES}")
    return pair[1] if has_parent else pair[0]


def _is_num(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _xy(value):
    """Parse [x, y] or {'x': x, 'y': y} into (float, float), or return None if invalid."""
    if isinstance(value, dict):
        x, y = value.get("x"), value.get("y")
        if _is_num(x) and _is_num(y):
            return float(x), float(y)
        return None
    if isinstance(value, (list, tuple)) and len(value) == 2 and _is_num(value[0]) and _is_num(value[1]):
        return float(value[0]), float(value[1])
    return None


def _is_rect(value) -> bool:
    """True for half-open rectangle [x0, y0, x1, y1] with x0 < x1 and y0 < y1."""
    if not (isinstance(value, (list, tuple)) and len(value) == 4 and all(_is_num(v) for v in value)):
        return False
    return float(value[0]) < float(value[2]) and float(value[1]) < float(value[3])


def _quad_convex(pts) -> bool:
    """True when four 2D points form a strictly convex, non-degenerate quadrilateral (either winding)."""
    signs = []
    for i in range(4):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % 4]
        x2, y2 = pts[(i + 2) % 4]
        cross = (x1 - x0) * (y2 - y1) - (y1 - y0) * (x2 - x1)
        if abs(cross) <= 1e-6:
            return False
        signs.append(cross > 0)
    return len(set(signs)) == 1


def row_map(tree: dict) -> dict[str, dict]:
    """Return {name: row} for the rows in `tree['parts']`."""
    return {r["name"]: r for r in (tree.get("parts") or ()) if isinstance(r, dict) and isinstance(r.get("name"), str)}


def file_digest(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path) -> dict:
    """Read `tree.json` (`artpipe.parttree/1`). Accepts a file path or a folder containing `tree.json`."""
    path = Path(path)
    if path.is_dir():
        path = path / "tree.json"
    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{path} is not valid UTF-8 text") from exc
    try:
        doc = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path} is not valid JSON: {exc.msg} at line {exc.lineno}") from exc
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        raise ValueError(f"{path} is not {SCHEMA}")
    if not isinstance(doc.get("parts"), list) and isinstance(doc.get("rows"), list):
        doc["parts"] = doc.pop("rows")
    if not isinstance(doc.get("parts"), list):
        raise ValueError(f"{path} must hold a 'parts' list")
    return doc


def save(tree: dict, dest) -> Path:
    """Write `tree` as `tree.json` inside `dest` (or directly to `dest` when it ends in `.json`)."""
    if not isinstance(tree, dict) or not isinstance(tree.get("parts"), list):
        raise ValueError("tree must be a dict with a 'parts' list")
    dest = Path(dest)
    path = dest if dest.suffix.lower() == ".json" else dest / "tree.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = {"schema": SCHEMA, **tree}
    if doc["schema"] != SCHEMA:
        raise ValueError(f"tree schema must be {SCHEMA!r}, got {doc['schema']!r}")
    import layer_saves

    return layer_saves.save_json(doc, path, indent=1, trailing_newline=True)


def _check_plane(motion: dict, tag: str) -> list[str]:
    """Validate `plane` (4 picture points) and `size` ([side_1_2, side_2_3]) on `motion` (or nested in `plane`)."""
    out = []
    plane = motion.get("plane")
    if isinstance(plane, dict):
        raw_pts = plane.get("points")
        size = plane.get("size") if plane.get("size") is not None else motion.get("size")
    elif isinstance(plane, (list, tuple)):
        raw_pts = plane
        size = motion.get("size")
    else:
        return [f"{tag}: motion plane must be 4 picture points [[x, y], ...]"]

    if not isinstance(raw_pts, (list, tuple)) or len(raw_pts) != 4:
        out.append(f"{tag}: motion plane must have 4 corners in order round the rectangle")
    else:
        pts = [_xy(p) for p in raw_pts]
        if any(p is None for p in pts):
            out.append(f"{tag}: motion plane corners must be 4 finite [x, y] pairs")
        elif not _quad_convex(pts):
            out.append(f"{tag}: motion plane corners must form a strictly convex quadrilateral")
    if not (isinstance(size, (list, tuple)) and len(size) == 2 and all(_is_num(v) and float(v) > 0 for v in size)):
        out.append(f"{tag}: motion plane needs 'size' as two positive numbers [side_1_2, side_2_3]")
    return out


def _check_line(line, tag: str) -> list[str]:
    if not isinstance(line, (list, tuple)) or len(line) < 2:
        return [f"{tag}: motion line must hold at least 2 points"]
    pts = [_xy(p) for p in line]
    if any(p is None for p in pts):
        return [f"{tag}: motion line points must be finite [x, y] pairs"]
    total = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:]))
    if total <= 1e-6:
        return [f"{tag}: motion line has zero length"]
    return []


def _check_tied(row: dict, tree: dict, tag: str) -> list[str]:
    """`tied`: {"to": another moving part, "values": [[its value, this part's value], ...]}, for what follows it."""
    motion, tied = row["motion"], row["motion"]["tied"]
    rows = {r["name"]: r for r in tree.get("parts") or () if isinstance(r, dict) and isinstance(r.get("name"), str)}
    pairs = tied.get("values") if isinstance(tied, dict) else None
    if not (isinstance(pairs, (list, tuple)) and len(pairs) >= 2
            and all(isinstance(p, (list, tuple)) and len(p) == 2 and all(_is_num(v) for v in p) for p in pairs)):
        return [f"{tag}: motion tied needs 'to' and 'values' as pairs [value of that part, value of this one]"]
    name, seen = row["name"], []
    while name not in seen:
        seen.append(name)
        link = ((rows.get(name) or {}).get("motion") or {}).get("tied")
        if not link:
            break
        name = link.get("to") if isinstance(link, dict) else None
    else:
        return [f"{tag}: motion tied goes round in a circle: {' -> '.join(seen)}"]
    driver = (rows.get(tied.get("to")) or {}).get("motion")
    if not isinstance(driver, dict) or driver.get("kind") == "flow" or motion.get("kind") == "flow":
        return [f"{tag}: motion tied needs 'to' to name another part that moves, and neither may be a flow"]
    out = []
    if len({float(p[0]) for p in pairs}) < len(pairs):
        out.append(f"{tag}: motion tied has two values for one place")
    if [0.0, 0.0] not in [[float(v) for v in p] for p in pairs]:
        out.append(f"{tag}: motion tied needs the pair [0, 0], the picture as it is")
    rng = motion.get("range")
    if isinstance(rng, (list, tuple)) and len(rng) == 2 and all(_is_num(v) for v in rng) and any(not rng[0] <= p[1] <= rng[1] for p in pairs):
        out.append(f"{tag}: motion tied leaves the range {list(rng)}")
    if motion.get("seconds") is not None:
        out.append(f"{tag}: motion tied has the pace of {tied['to']!r}; leave seconds out")
    return out


def _check_motion(row: dict, tree: dict, tag: str, *, faces: bool = True) -> list[str]:
    motion = row.get("motion")
    if motion is None:
        return []
    if not isinstance(motion, dict):
        return [f"{tag}: motion must be a dict"]
    out = []
    kind = motion.get("kind")
    if kind not in MOTION_KINDS:
        return [f"{tag}: motion kind {kind!r} must be one of {MOTION_KINDS}"]
    rng = motion.get("range")
    if not (isinstance(rng, (list, tuple)) and len(rng) == 2 and _is_num(rng[0]) and _is_num(rng[1])):
        out.append(f"{tag}: motion range must be two finite numbers [min, max]")
        lo = hi = None
    else:
        lo, hi = float(rng[0]), float(rng[1])
        if lo > hi:
            out.append(f"{tag}: motion range [{lo}, {hi}] has min greater than max")
        elif kind != "flow" and not (lo <= 0.0 <= hi):
            out.append(f"{tag}: motion range [{lo}, {hi}] must include 0 (rest)")
    blend = motion.get("blend")
    if blend is not None and (not _is_num(blend) or float(blend) < 0):
        out.append(f"{tag}: motion blend must be a non-negative number")
    seconds = motion.get("seconds")
    if seconds is not None and (not _is_num(seconds) or float(seconds) == 0):
        out.append(f"{tag}: motion seconds must be a number other than 0, the time of one loop")
    start = motion.get("start")
    if start is not None and (not _is_num(start) or not 0.0 <= float(start) < 1.0):
        out.append(f"{tag}: motion start must be a number from 0 to below 1, the share of its loop at which the part sets out")
    if motion.get("tied") is not None:
        out += _check_tied(row, tree, tag)
    plane = motion.get("plane")
    if plane is not None:
        out += _check_plane(motion, tag)
    if kind in ("turn", "swing"):
        if plane is None and _xy(row.get("joint")) is None:
            out.append(f"{tag}: {kind} motion without a plane needs a valid joint")
    elif kind == "hinge":
        if plane is None:
            out.append(f"{tag}: hinge motion requires a plane")
        elif not out and lo is not None and hi is not None:
            import layer_motion
            out += layer_motion.check_hinge(tree, row, tag, faces=faces)
    elif kind == "slide":
        to = _xy(motion.get("to"))
        if to is None:
            out.append(f"{tag}: slide motion requires a finite 'to' point [x, y]")
        else:
            anchor = _xy(row.get("joint"))
            if anchor is None and _is_rect(row.get("box")):
                bx = row["box"]
                anchor = ((float(bx[0]) + float(bx[2])) / 2.0, (float(bx[1]) + float(bx[3])) / 2.0)
            dx, dy = (to[0] - anchor[0], to[1] - anchor[1]) if anchor is not None else to
            if math.hypot(dx, dy) <= 1e-6:
                out.append(f"{tag}: slide motion has zero direction from anchor to 'to'")
    elif kind == "scale_from":
        line = motion.get("line")
        if not isinstance(line, (list, tuple)) or len(line) != 2:
            out.append(f"{tag}: scale_from line must have two distinct points")
        else:
            out += _check_line(line, tag)
        if lo is not None and lo < -1:
            out.append(f"{tag}: scale_from range may not invert the part below -1")
    elif kind in ("bend", "flow"):
        out += _check_line(motion.get("line"), tag)
    return out


def _cycles(links: dict[str, str | None], label: str) -> list[str]:
    """Detect every distinct directed cycle in {node: next_node}."""
    state = {}  # 0 = visiting, 1 = done
    found = []
    seen_cycles = set()
    for start in links:
        if state.get(start) == 1:
            continue
        path = []
        pos = {}
        cur = start
        while cur is not None and cur in links and state.get(cur) != 1:
            if cur in pos:
                cycle = path[pos[cur]:]
                canon = min(tuple(cycle[i:] + cycle[:i]) for i in range(len(cycle)))
                if canon not in seen_cycles:
                    seen_cycles.add(canon)
                    found.append(f"{label} chain has a cycle: {' -> '.join([*cycle, cycle[0]])}")
                break
            pos[cur] = len(path)
            path.append(cur)
            state[cur] = 0
            cur = links[cur]
        for node in path:
            state[node] = 1
    return found


def _layer_info(layers):
    """Extract (canvas_size_or_None, [(name, visible_or_None)]) from a LayerSet or sequence of layers."""
    if layers is None:
        return None, None
    if hasattr(layers, "layers") and hasattr(layers, "width") and hasattr(layers, "height"):
        return (int(layers.width), int(layers.height)), [(la.name, bool(la.visible)) for la in layers.layers]
    items = []
    for item in layers:
        if isinstance(item, str):
            items.append((item, None))
        elif isinstance(item, dict):
            items.append((item.get("name"), item.get("visible")))
        else:
            items.append((getattr(item, "name", None), getattr(item, "visible", None)))
    return None, items


def _sticking_out(tree, layers):
    """Bend groups whose carrier is a body the driver sticks out of. Needs the pixels, so only with a LayerSet."""
    import layer_motion

    if not hasattr(layers, "get") or not hasattr(layers, "layers"):
        return []
    # What was painted under a neighbour says nothing about how wide the thing is.
    own = {la.name: (la.alpha > 127) & (la.made == 0 if la.made is not None else ~la.completed if la.completed is not None
                                        else True) for la in layers.layers
           if any(la.name in g["members"] for g in tree["bend_groups"])}
    out = []
    for i, group in enumerate(tree["bend_groups"]):
        if len(group["members"]) < 2 or not own.keys() >= set(group["members"]):
            continue
        wider = layer_motion.widening(group, own)
        if wider and wider > layer_motion.LIMB_STEP:
            rest = ", ".join(n for n in group["members"] if n != group["driver"])
            out.append(f"bend_groups[{i}]: {rest} is {wider:.1f} times as wide as {group['driver']!r} at the joint, "
                       f"so {group['driver']!r} sticks out of it. Keep only the driver as member: a carrier never bends "
                       "with what sticks out of it")
    return out


def _check_bend_groups(tree, rows, parents):
    groups = tree.get("bend_groups")
    if groups is None:
        return []
    if not isinstance(groups, list):
        return ["tree bend_groups must be a list"]
    out, used = [], set()
    for i, group in enumerate(groups):
        tag = f"bend_groups[{i}]"
        if not isinstance(group, dict) or set(group) != {"driver", "members", "pivot", "zone"}:
            out.append(f"{tag}: expected driver, members, pivot and zone")
            continue
        driver, members = group["driver"], group["members"]
        if not isinstance(driver, str) or driver not in rows:
            out.append(f"{tag}: driver must name a part")
            continue
        motion = rows[driver].get("motion")
        if not isinstance(motion, dict) or motion.get("kind") not in ("turn", "swing", "bend") or motion.get("plane"):
            out.append(f"{tag}: driver needs an in-plane turn or bend")
        if (not isinstance(members, list) or not all(isinstance(n, str) and n in rows for n in members)
                or driver not in members or len(set(members)) != len(members)):
            out.append(f"{tag}: members must name distinct parts including the driver")
            continue
        if used.intersection(members):
            out.append(f"{tag}: a part belongs to more than one bend group")
        used.update(members)
        chain = {driver}
        parent = parents.get(driver)
        while parent in members and parent not in chain:
            chain.add(parent)
            parent = parents.get(parent)
        if chain != set(members):
            out.append(f"{tag}: members must form a continuous chain from the driver")
        materials = {str(rows[n]["material"]).casefold().strip() for n in members if rows[n].get("material")}
        for name in members:
            row = rows[name]
            rigid = row.get("binding") == "stiff" or row.get("stiffness") in ("stiff", "hard", "rigid")
            if rigid or len(materials) > 1:
                out.append(f"{tag}: {name!r} mixes a rigid cover or another material with the bend")
            own = row.get("motion")
            if name != driver and own and not (isinstance(own, dict) and own.get("kind") in ("turn", "swing", "slide")
                                               and not own.get("plane")):
                out.append(f"{tag}: member {name!r} may turn, swing or slide in the picture beside the bend, nothing else")
        pivot, zone = _xy(group["pivot"]), group["zone"]
        if pivot is None or not isinstance(zone, (list, tuple)) or len(zone) != 2 or not all(_xy(p) for p in zone):
            out.append(f"{tag}: give a finite pivot and two zone endpoints in canvas pixels")
            continue
        a, b = map(_xy, zone)
        dx, dy = b[0] - a[0], b[1] - a[1]
        length = math.hypot(dx, dy)
        cross = abs(dx * (pivot[1] - a[1]) - dy * (pivot[0] - a[0]))
        dot = dx * (pivot[0] - a[0]) + dy * (pivot[1] - a[1])
        if length < 1 or cross > .01 * length or not (0 <= dot <= length ** 2):
            out.append(f"{tag}: the pivot must lie on a zone at least one pixel long")
    return out


def problems(tree: dict, layers=None) -> list[str]:
    """Return a list of plain-sentence problems with `tree` (and against `layers` when given). Empty means valid.

    A hinge that passes edge-on needs its back face only once there are layers: the caller sets the range before
    the back is drawn.
    """
    if not isinstance(tree, dict):
        return ["tree must be a JSON object"]
    out: list[str] = []
    if tree.get("schema") != SCHEMA:
        out.append(f"tree schema must be {SCHEMA!r}, got {tree.get('schema')!r}")
    for dim in ("width", "height"):
        if dim in tree and tree[dim] is not None:
            if not _is_int(tree[dim]) or tree[dim] < 1:
                out.append(f"tree {dim} must be a positive integer")
    canvas, layer_rows = _layer_info(layers)
    if canvas is not None and _is_int(tree.get("width")) and _is_int(tree.get("height")):
        if (tree["width"], tree["height"]) != canvas:
            out.append(f"tree canvas {tree['width']}x{tree['height']} does not match layerset canvas {canvas[0]}x{canvas[1]}")
    cam = tree.get("camera")
    if cam is not None:
        if not isinstance(cam, dict):
            out.append("tree camera must be a dict")
        else:
            if not _is_num(cam.get("focal_px")) or float(cam["focal_px"]) <= 0:
                out.append("tree camera focal_px must be a positive finite number")
            if cam.get("by") is not None and (not isinstance(cam["by"], str) or not cam["by"].strip()):
                out.append("tree camera 'by' must be non-empty text")
            extra_cam = sorted(set(cam) - {"focal_px", "by"})
            if extra_cam:
                out.append(f"tree camera has unknown field(s) {', '.join(extra_cam)}")
    pic = tree.get("picture")
    if pic is not None and not _is_rect(pic):
        out.append("tree picture must be [x0, y0, x1, y1] with x0 < x1 and y0 < y1")
    light = tree.get("light")
    if light is not None:
        if not isinstance(light, dict):
            out.append("tree light must be a dict")
        else:
            ldir = light.get("dir")
            if not (isinstance(ldir, (list, tuple)) and len(ldir) == 3 and all(_is_num(v) for v in ldir)):
                out.append("tree light.dir must be three finite numbers [dx, dy, dz]")
            elif math.sqrt(sum(float(v) ** 2 for v in ldir)) <= 1e-9:
                out.append("tree light.dir must have non-zero length")
            if light.get("by") is not None and (not isinstance(light["by"], str) or not light["by"].strip()):
                out.append("tree light 'by' must be non-empty text")
            extra_light = sorted(set(light) - {"dir", "by"})
            if extra_light:
                out.append(f"tree light has unknown field(s) {', '.join(extra_light)}")

    parts = tree.get("parts")
    if not isinstance(parts, list):
        out.append("tree must hold a 'parts' list")
        return out

    names: list[str] = []
    valid_rows: list[dict] = []
    for idx, row in enumerate(parts):
        if not isinstance(row, dict):
            out.append(f"part at index {idx} must be a dict")
            continue
        name = row.get("name")
        if not _valid_name(name):
            out.append(f"part at index {idx}: name {name!r} must be 1-63 of A-Z a-z 0-9 _ . -, start alphanumeric and be a legal file name")
            continue
        names.append(name)
        valid_rows.append(row)

    seen_names: set[str] = set()
    dup_names: list[str] = []
    for n in names:
        if n in seen_names and n not in dup_names:
            dup_names.append(n)
        seen_names.add(n)
    for n in dup_names:
        out.append(f"part name {n!r} is used more than once in the tree")

    name_set = set(names)
    spelled: dict[str, str] = {}
    for n in names:
        other = spelled.setdefault(n.lower(), n)
        if other != n:
            out.append(f"part names {other!r} and {n!r} differ only in case and would share a file on some disks")
    parent_links: dict[str, str | None] = {}
    carrier_links: dict[str, str | None] = {}
    of_links: dict[str, str | None] = {}
    face_owners: dict[str, str] = {}

    for row in valid_rows:
        name = row["name"]
        tag = f"part {name!r}"
        if row.get("role") is not None and row["role"] not in ROLES:
            out.append(f"{tag}: role {row['role']!r} must be one of {ROLES}")
        if "made_of" in row and not (isinstance(row["made_of"], str) and row["made_of"].strip()):
            out.append(f"{tag}: made_of must be a short description of the figure's material")
        if row.get("side") is not None and row["side"] not in SIDES:
            out.append(f"{tag}: side {row['side']!r} must be 'l' or 'r'")
        if row.get("binding") is not None and row["binding"] not in BINDINGS:
            out.append(f"{tag}: binding {row['binding']!r} must be one of {BINDINGS}")
        if row.get("stratum") is not None and row["stratum"] not in STRATA:
            out.append(f"{tag}: stratum {row['stratum']!r} must be 'front', 'back' or 'none'")
        if row.get("box") is not None and not _is_rect(row["box"]):
            out.append(f"{tag}: box must be [x0, y0, x1, y1] with x0 < x1 and y0 < y1")
        stratum_of = row.get("stratum_of")
        if stratum_of is not None:
            if not _valid_name(stratum_of):
                out.append(f"{tag}: stratum_of {stratum_of!r} is not a valid part name")
            elif stratum_of == name:
                out.append(f"{tag}: stratum_of cannot name itself")
            elif row.get("stratum") in ("front", "back"):
                # Trees of `part_split` have no row for the divided thing, so an unknown `stratum_of` is no fault.
                proper = f"{stratum_of}_{row['stratum']}"
                if proper != name and proper in name_set:
                    out.append(f"{tag}: is the {row['stratum']} of {stratum_of!r}, but another part is called {proper!r}")
        of = row.get("of")
        if of is not None:
            if not _valid_name(of):
                out.append(f"{tag}: 'of' {of!r} is not a valid part name")
            elif of == name:
                out.append(f"{tag}: 'of' cannot name itself")
            elif of not in name_set:
                out.append(f"{tag}: 'of' {of!r} does not exist in the tree")
            else:
                of_links[name] = of
        on = row.get("on")
        if on is not None:
            if not _valid_name(on):
                out.append(f"{tag}: 'on' {on!r} is not a valid part name")
            elif on == name:
                out.append(f"{tag}: 'on' cannot name itself")
            elif on not in name_set:
                out.append(f"{tag}: 'on' {on!r} does not exist in the tree")
        if "shadow_move" in row and (row.get("role") != "shadow" or row["shadow_move"] not in ("auto", "stay", "rest_only")):
            out.append(f"{tag}: shadow_move must be auto, stay or rest_only on a shadow")
        if "rest_only" in row and (row.get("role") != "shadow" or not isinstance(row["rest_only"], bool)):
            out.append(f"{tag}: rest_only must be a boolean on a shadow")
        if "moved_only" in row and (row.get("role") != "shadow" or not isinstance(row["moved_only"], bool)):
            out.append(f"{tag}: moved_only must be a boolean on a shadow")
        if row.get("rest_only") and row.get("moved_only"):
            out.append(f"{tag}: shadow cannot be both rest_only and moved_only")
        if row.get("plane") is not None:
            out += _check_plane(row, tag)
        parent = row.get("parent")
        if parent is not None:
            if not isinstance(parent, str):
                out.append(f"{tag}: parent must be a part name or null")
            elif parent == name:
                out.append(f"{tag}: cannot be its own parent")
            elif parent not in name_set:
                out.append(f"{tag}: parent {parent!r} does not exist in the tree")
            else:
                parent_links[name] = parent
        else:
            parent_links.setdefault(name, None)
        mw = row.get("moves_with")
        if mw is not None:
            if isinstance(mw, str):
                mw_to = mw
            elif isinstance(mw, dict):
                mw_to = mw.get("to")
                extra_mw = sorted(set(mw) - {"to", "why"})
                if extra_mw:
                    out.append(f"{tag}: moves_with has unknown keys {extra_mw}")
                if mw.get("why") is not None and (not isinstance(mw["why"], str) or not mw["why"].strip()):
                    out.append(f"{tag}: moves_with.why must be non-empty text")
            else:
                mw_to = None
                out.append(f"{tag}: moves_with must be a part name or dict with 'to'")
            if isinstance(mw, (str, dict)):
                if not isinstance(mw_to, str) or not mw_to:
                    out.append(f"{tag}: moves_with.to must be a part name")
                elif mw_to == name:
                    out.append(f"{tag}: moves_with cannot name itself")
                elif mw_to not in name_set:
                    out.append(f"{tag}: moves_with target {mw_to!r} does not exist in the tree")
                else:
                    carrier_links[name] = mw_to
        if name not in carrier_links:
            carrier_links[name] = parent_links.get(name)
        over = row.get("over")
        if over is not None:
            if not isinstance(over, list) or not all(isinstance(v, str) for v in over):
                out.append(f"{tag}: 'over' must be a list of part names")
            else:
                for other in over:
                    if other == name:
                        out.append(f"{tag}: 'over' cannot list itself")
                    elif other not in name_set:
                        out.append(f"{tag}: 'over' names unknown part {other!r}")
        depth = row.get("depth")
        if depth is not None:
            if not (isinstance(depth, (list, tuple)) and len(depth) == 2 and _is_num(depth[0]) and _is_num(depth[1])):
                out.append(f"{tag}: depth must be two numbers [far, near] in 0..1")
            else:
                far, near = float(depth[0]), float(depth[1])
                if not (0.0 <= far <= near <= 1.0):
                    out.append(f"{tag}: depth [{far}, {near}] must satisfy 0 <= far <= near <= 1")
        joint = row.get("joint")
        if joint is not None:
            if not isinstance(joint, dict) or _xy(joint) is None:
                out.append(f"{tag}: joint must be a dict with finite x and y")
            else:
                if joint.get("half") is not None and (not _is_num(joint["half"]) or float(joint["half"]) < 0):
                    out.append(f"{tag}: joint half width must be a non-negative number")
                if joint.get("sure") is not None and (not _is_num(joint["sure"]) or not (0.0 <= float(joint["sure"]) <= 1.0)):
                    out.append(f"{tag}: joint sure must be in 0..1")
                if joint.get("by") is not None and (not isinstance(joint["by"], str) or not joint["by"].strip()):
                    out.append(f"{tag}: joint 'by' must be non-empty text")
        twins = row.get("twins")
        if twins is not None:
            if not isinstance(twins, dict):
                out.append(f"{tag}: twins must be a dict with 'names' and 'step'")
            else:
                tnames = twins.get("names")
                step = twins.get("step")
                if not isinstance(tnames, list) or not tnames or not all(isinstance(t, str) for t in tnames):
                    out.append(f"{tag}: twins.names must be a non-empty list of part names")
                else:
                    for t in tnames:
                        if t not in name_set:
                            out.append(f"{tag}: twins names unknown part {t!r}")
                if not _is_num(step) or abs(float(step)) <= 1e-9:
                    out.append(f"{tag}: twins.step must be a non-zero number in degrees")
        faces = row.get("faces")
        if faces is not None:
            if not isinstance(faces, dict):
                out.append(f"{tag}: faces must be a dict")
            else:
                extra_keys = sorted(set(faces) - {"back", "edge", "thick"})
                if extra_keys:
                    out.append(f"{tag}: faces has unknown keys {extra_keys}")
                for fkey in ("back", "edge"):
                    fname = faces.get(fkey)
                    if fname is None:
                        continue
                    if not _valid_name(fname):
                        out.append(f"{tag}: faces.{fkey} {fname!r} is not a valid layer name")
                    elif fname == name:
                        out.append(f"{tag}: faces.{fkey} cannot share the part's own name")
                    elif fname in face_owners and face_owners[fname] != name:
                        out.append(f"face layer {fname!r} is claimed by both {face_owners[fname]!r} and {name!r}")
                    else:
                        face_owners[fname] = name
                if faces.get("back") and faces.get("edge") and faces["back"] == faces["edge"]:
                    out.append(f"{tag}: faces.back and faces.edge cannot use the same layer name")
                if faces.get("thick") is not None and (not _is_num(faces["thick"]) or float(faces["thick"]) < 0):
                    out.append(f"{tag}: faces.thick must be a non-negative number")
        open_items = row.get("open")
        if open_items is not None:
            if not isinstance(open_items, list):
                out.append(f"{tag}: 'open' must be a list of findings")
            else:
                for fi, item in enumerate(open_items):
                    if not isinstance(item, dict):
                        out.append(f"{tag}: open[{fi}] must be a dict")
                        continue
                    if not isinstance(item.get("check"), str) or not item["check"].strip():
                        out.append(f"{tag}: open[{fi}] needs a non-empty 'check' name")
                    if not isinstance(item.get("say"), str) or not item["say"].strip():
                        out.append(f"{tag}: open[{fi}] needs a non-empty 'say' description")
                    if item.get("at") is not None and not _is_rect(item["at"]):
                        out.append(f"{tag}: open[{fi}].at must be [x0, y0, x1, y1] with x0 < x1 and y0 < y1")
                    if item.get("tried") is not None and (not _is_int(item["tried"]) or item["tried"] < 0):
                        out.append(f"{tag}: open[{fi}].tried must be a non-negative integer")
        clip = row.get("clip_to")
        if clip is not None:
            if not _valid_name(clip) or clip == name or clip not in name_set:
                out.append(f"{tag}: clip_to must name another part in the tree")
            elif layer_rows is not None and not any(lname == clip for lname, _ in layer_rows):
                out.append(f"{tag}: clip_to {clip!r} has no layer raster")
        out += _check_motion(row, tree, tag, faces=layers is not None)

    out += _cycles(parent_links, "parent")
    if carrier_links != parent_links:
        out += _cycles(carrier_links, "moves_with")
    bent = _check_bend_groups(tree, {p["name"]: p for p in valid_rows}, parent_links)
    out += bent
    if tree.get("bend_groups") and not bent:
        out += _sticking_out(tree, layers)
    out += _cycles(of_links, "'of'")

    orders = tree.get("orders")
    if orders is not None:
        if not isinstance(orders, list):
            out.append("tree orders must be a list")
        else:
            for oi, entry in enumerate(orders):
                if not isinstance(entry, dict):
                    out.append(f"orders[{oi}] must be a dict")
                    continue
                front, behind = entry.get("front"), entry.get("behind")
                if not isinstance(front, str) or front not in name_set:
                    out.append(f"orders[{oi}]: front part {front!r} does not exist in the tree")
                if not isinstance(behind, str) or behind not in name_set:
                    out.append(f"orders[{oi}]: behind part {behind!r} does not exist in the tree")
                if isinstance(front, str) and front == behind:
                    out.append(f"orders[{oi}]: front and behind cannot both be {front!r}")
                if entry.get("at") is not None and not _is_rect(entry["at"]):
                    out.append(f"orders[{oi}].at must be [x0, y0, x1, y1] with x0 < x1 and y0 < y1")
                if entry.get("sure") is not None and (not _is_num(entry["sure"]) or not (0.0 <= float(entry["sure"]) <= 1.0)):
                    out.append(f"orders[{oi}]: 'sure' must be in 0..1")

    questions = tree.get("questions")
    if questions is not None:
        if not isinstance(questions, list):
            out.append("tree questions must be a list")
        else:
            for qi, q in enumerate(questions):
                if not isinstance(q, dict):
                    out.append(f"questions[{qi}] must be a dict")
                    continue
                if not isinstance(q.get("ask"), str) or not q["ask"].strip():
                    out.append(f"questions[{qi}] needs a non-empty 'ask'")
                if q.get("at") is not None and not _is_rect(q["at"]):
                    out.append(f"questions[{qi}].at must be [x0, y0, x1, y1] with x0 < x1 and y0 < y1")

    if layer_rows is not None:
        seen_layers: dict[str, int] = {}
        layer_vis: dict[str, bool | None] = {}
        for lname, vis in layer_rows:
            if not isinstance(lname, str):
                out.append(f"layer name {lname!r} is not a string")
                continue
            seen_layers[lname] = seen_layers.get(lname, 0) + 1
            layer_vis[lname] = vis
        for lname, count in seen_layers.items():
            if count > 1:
                out.append(f"layer name {lname!r} is used more than once")
        for fname, owner in face_owners.items():
            if fname not in layer_vis:
                out.append(f"part {owner!r} references missing face layer {fname!r}")
            elif layer_vis[fname] is True:
                out.append(f"face layer {fname!r} of part {owner!r} must have visible=False")
        for lname, vis in layer_vis.items():
            if lname in face_owners:
                continue
            if lname not in name_set:
                if vis is False:
                    out.append(f"hidden layer {lname!r} does not belong to any part's faces and has no row in the tree")
                else:
                    out.append(f"layer {lname!r} has no row in the tree")
    return out


def _mask_box(mask):
    import numpy as np

    ys = np.flatnonzero(mask.any(axis=1))
    if not len(ys):
        return None
    xs = np.flatnonzero(mask[ys[0]:ys[-1] + 1].any(axis=0))
    return [int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1]


def _copy_rows(rows):
    import numpy as np

    if rows is None:
        return []
    out = []
    for r in rows:
        item = dict(r)
        for key in ("mask", "alpha"):
            if item.get(key) is not None:
                item[key] = np.array(item[key], copy=True)
        out.append(item)
    return out


def _rename_refs(tree: dict, mapping: dict[str, str], told: list[str] | None = None, *, report_carriers: bool = False):
    """Update references in `tree` according to `mapping` ({old_name: new_name}), dropping self-references."""
    for p in tree.get("parts", ()):
        name = p["name"]
        for key in ("parent", "of", "on", "stratum_of", "piece_of"):
            if p.get(key) in mapping:
                old = p[key]
                nxt = mapping[old]
                new_val = None if nxt == name else nxt
                p[key] = new_val
                if report_carriers and key == "parent" and told is not None and new_val != old:
                    told.append(f"carrier of {name!r} passed from {old!r} to {new_val!r}")
        mw = p.get("moves_with")
        if isinstance(mw, str) and mw in mapping:
            nxt = mapping[mw]
            p["moves_with"] = None if nxt == name else nxt
        elif isinstance(mw, dict) and mw.get("to") in mapping:
            nxt = mapping[mw["to"]]
            p["moves_with"] = None if nxt == name else {**mw, "to": nxt}
        if isinstance(p.get("over"), list):
            p["over"] = list(dict.fromkeys(mapping.get(o, o) for o in p["over"] if mapping.get(o, o) != name))
        if isinstance(p.get("twins"), dict) and isinstance(p["twins"].get("names"), list):
            p["twins"]["names"] = list(dict.fromkeys(mapping.get(t, t) for t in p["twins"]["names"]))
    if isinstance(tree.get("orders"), list):
        kept = []
        for entry in tree["orders"]:
            front = mapping.get(entry.get("front"), entry.get("front"))
            behind = mapping.get(entry.get("behind"), entry.get("behind"))
            if front != behind:
                kept.append({**entry, "front": front, "behind": behind})
        tree["orders"] = kept


BETWEEN = ("order", "one or two", "frame")      # `why` of a question that only stands between two things


def _rename_lists(tree: dict, mapping: dict[str, str | None]):
    """The references outside `_rename_refs`: `moves`, `held_by`, `questions` and `pivots`. None drops the name."""
    joins = any(new is not None for new in mapping.values())

    def names(value):
        if isinstance(value, list):
            return list(dict.fromkeys(n for n in (mapping.get(v, v) if isinstance(v, str) else v for v in value) if n is not None))
        return mapping.get(value, value) if isinstance(value, str) else value

    for p in tree.get("parts", ()):
        for key in ("moves", "held_by"):
            if p.get(key) is not None:
                p[key] = names(p[key])
                if isinstance(p[key], list):
                    p[key] = [n for n in p[key] if n != p["name"]]
    for p in tree.get("parts", ()):
        tied = (p.get("motion") or {}).get("tied")
        if isinstance(tied, dict) and tied.get("to") in mapping:
            to = mapping[tied["to"]]
            motion = {k: v for k, v in p["motion"].items() if k != "tied"}
            p["motion"] = motion if to in (None, p["name"]) else {**motion, "tied": {**tied, "to": to}}
    if isinstance(tree.get("bend_groups"), list):
        tree["bend_groups"] = [{**group, "driver": names(group["driver"]), "members": names(group["members"])}
                               for group in tree["bend_groups"] if names(group["driver"])]
    if isinstance(tree.get("questions"), list):
        kept = []
        for q in tree["questions"]:
            about = q.get("about") if isinstance(q, dict) else None
            if about is None:
                kept.append(q)
            # Two things that are one now, or of which one is gone, ask nothing of each other. What asks something else is still open.
            elif names(about) and (len(names(about)) > 1 or len(about) < 2 or not (q["why"] in BETWEEN if q.get("why") else joins)):
                kept.append({**q, "about": names(about)})
        tree["questions"] = kept
    if isinstance(tree.get("pivots"), dict):
        pivots = {}
        for key, value in tree["pivots"].items():
            new = mapping.get(key, key)
            if new is None or (new != key and new in tree["pivots"]):
                continue
            if isinstance(value, dict) and value.get("parent") in mapping:
                value = {**value, "parent": mapping[value["parent"]]}
            pivots[new] = value
        tree["pivots"] = pivots


def _only(change: dict, allowed, tag: str):
    unknown = sorted(str(k) for k in set(change) - set(allowed))
    if unknown:
        raise ValueError(f"{tag}: unknown field(s) {', '.join(unknown)}; known are {', '.join(sorted(allowed))}")


def _normalise_mask(mask, shape):
    import numpy as np

    try:
        arr = np.asarray(mask, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise ValueError("mask must be a grayscale image or a rectangular array of numbers") from exc
    if arr.ndim != 2 or not arr.size or not np.isfinite(arr).all():
        raise ValueError("mask must be a non-empty 2D array of finite numbers")
    if arr.max() > 1.0:
        arr = arr / 255.0
    arr = np.clip(arr, 0.0, 1.0)
    if shape is not None and arr.shape != shape:
        raise ValueError(f"mask shape {arr.shape} does not match canvas {shape}")
    if not (arr > .5).any():
        raise ValueError("mask has no white foreground pixels. To take a thing out of the plan, use drop")
    return arr


_PART_FIELDS = ("say", "role", "of", "on", "parent", "moves_with", "side", "over", "stratum", "stratum_of", "depth", "joint", "material", "made_of", "shadow_move",
                "binding", "twins", "faces", "motion", "plane", "size", "open", "box", "area", "moves", "held_by", "clip_to", "piece_of")


_TREE_FIELDS = ("camera", "light", "picture", "questions", "orders", "bend_groups")


def _change_verb(change: dict, idx: int) -> str:
    if not isinstance(change, dict):
        raise ValueError(f"change[{idx}] must be an object with one verb")
    verbs = [v for v in CHANGE_VERBS if v in change]
    if len(verbs) != 1:
        raise ValueError(f"change[{idx}] must name exactly one verb from {CHANGE_VERBS}, got {verbs}")
    return verbs[0]


def _split_specs(change, tag):
    into = change.get("into")
    if not isinstance(into, (list, tuple)) or len(into) < 2:
        raise ValueError(f"{tag}: 'into' must list at least two pieces")
    specs = []
    for piece in into:
        if isinstance(piece, str):
            specs.append({"name": piece})
        elif isinstance(piece, dict):
            _only(piece, ("name", "words", "points", "mask", *_PART_FIELDS), tag)
            specs.append(dict(piece))
        else:
            raise ValueError(f"{tag}: each piece in 'into' must be a name or object")
    names = [s.get("name") for s in specs]
    if any(not _valid_name(n) for n in names) or len(set(names)) != len(names):
        raise ValueError(f"{tag}: piece names must be valid and unique")
    for plural, key in (("points", "points"), ("boxes", "box"), ("masks", "mask")):
        if (vals := change.get(plural)) is None:
            continue
        if not isinstance(vals, (list, tuple)) or len(vals) != len(specs):
            raise ValueError(f"{tag}: '{plural}' length must match 'into' ({len(specs)})")
        for spec, value in zip(specs, vals):
            if plural == "points":
                if _xy(value) is None:
                    raise ValueError(f"{tag}: invalid point {value!r}")
                value = [list(_xy(value))]
            spec.setdefault(key, value)
    return specs


def _change_outline(spec, tag, *, allow_paths):
    if spec.get("box") is not None and not _is_rect(spec["box"]):
        raise ValueError(f"{tag}: box must be [x0, y0, x1, y1] with x0 < x1 and y0 < y1")
    if (pts := spec.get("points")) is not None and (not isinstance(pts, (list, tuple)) or not pts or any(_xy(p) is None for p in pts)):
        raise ValueError(f"{tag}: points must be a non-empty list of [x, y] pairs")
    if (mask := spec.get("mask")) is not None and not (allow_paths and isinstance(mask, str) and mask.strip()):
        try:
            _normalise_mask(mask, None)
        except ValueError as exc:
            raise ValueError(f"{tag}: {exc}") from exc


def check_changes(changes, *, allow_paths=False):
    """Check the syntax even when the proposal's tree will be found later."""
    if changes is not None and not isinstance(changes, (list, tuple)):
        raise ValueError("changes must be a list of objects with one verb each")
    for idx, change in enumerate(changes or ()):
        verb = _change_verb(change, idx)
        tag = f"change[{idx}] {verb}"
        value = change[verb]
        if verb == "add":
            _only(change, ("add", "words", "points", "mask", "number", *_PART_FIELDS), tag)
            if not _valid_name(value):
                raise ValueError(f"{tag}: give a valid new part name")
            if change.get("number") is not None and (not _is_int(change["number"]) or change["number"] < 1):
                raise ValueError(f"{tag}: 'number' must be a positive integer")
            _change_outline(change, tag, allow_paths=allow_paths)
        elif verb in ("join", "drop", "front"):
            keys = {"join": ("name", *_PART_FIELDS), "drop": (), "front": ("at", "sure")}[verb]
            _only(change, (verb, *keys), tag)
            names = [value] if verb == "drop" and isinstance(value, str) else value
            minimum = 1 if verb == "drop" else 2
            if (not isinstance(names, (list, tuple)) or len(names) < minimum or (verb == "front" and len(names) != 2)
                    or any(not _valid_name(n) for n in names) or len(set(names)) != len(names)):
                raise ValueError(f"{tag}: give {'two' if verb == 'front' else f'at least {minimum}'} distinct part names")
            if verb == "join" and change.get("name") is not None and not _valid_name(change["name"]):
                raise ValueError(f"{tag}: give a valid joined name")
            if verb == "front":
                if change.get("at") is not None and not _is_rect(change["at"]):
                    raise ValueError(f"{tag}: 'at' must be [x0, y0, x1, y1] with x0 < x1 and y0 < y1")
                sure = change.get("sure", 1.0)
                if not _is_num(sure) or not 0 <= sure <= 1:
                    raise ValueError(f"{tag}: 'sure' must be in 0..1")
        elif verb == "split":
            _only(change, ("split", "into", "points", "boxes", "masks"), tag)
            if not _valid_name(value):
                raise ValueError(f"{tag}: give the name of the part to split")
            for piece in _split_specs(change, tag):
                _change_outline(piece, tag, allow_paths=allow_paths)
        elif verb == "set":
            fields = {k: v for k, v in change.items() if k != verb}
            _only(fields, _TREE_FIELDS if value is None else ("name", "find", "mask", *_PART_FIELDS), tag)
            if value is not None:
                _change_outline({"mask": fields.get("mask")}, tag, allow_paths=allow_paths)
            if not fields or (value is not None and not _valid_name(value)):
                raise ValueError(f"{tag}: give the part name (or null for the tree) and fields to set")


def _hear(tree: dict, change: dict, verb: str) -> None:
    """The caller's own `say` is what a painter is told to take away, not only the short name: `word` of the part."""
    if verb == "split":
        said = {s["name"]: s.get("say") for s in _split_specs(change, "split")}
    else:
        said = {change.get("name") or (change[verb][0] if verb == "join" else change[verb]): change.get("say")} if verb in ("add", "join", "set") else {}
    for part in tree["parts"]:
        say = said.get(part["name"])
        if isinstance(say, str) and 0 < len(say.split()) <= 14:
            part["word"] = re.sub(r"^(the|an?) ", "", say.strip().rstrip("."), flags=re.IGNORECASE)


def apply(tree: dict, rows, changes) -> tuple[dict, list[dict], list[str]]:
    """Apply caller `changes` (`add`, `join`, `split`, `drop`, `set`, `front`), one verb per entry.

    Format (LAYERS-FORMAT.md):
      {"add": "lamp", "say": "street lamp", "box": [40, 60, 90, 400]}
      {"join": ["rock_1", "rock_2"], "name": "rock"}
      {"split": "trees", "into": ["oak", "birch"], "points": [[210, 90], [400, 120]]}
      {"drop": "scrap_3"}
      {"set": "door", "parent": "house"}
      {"front": ["oak", "house"], "at": [180, 60, 260, 200]}
      {"set": null, "camera": {"focal_px": 900, "by": "caller"}}

    A list with any invalid entry raises `ValueError` and leaves inputs unchanged. Children of a dropped part pass
    to that part's carrier; children of joined parts pass to the joined part; both are reported in `told`.
    """
    import numpy as np
    from scipy import ndimage

    if not isinstance(tree, dict) or not isinstance(tree.get("parts"), list):
        raise ValueError("tree must be a dict with a 'parts' list")
    if changes is not None and not isinstance(changes, (list, tuple)):
        raise ValueError("changes must be a list of edit dicts")

    new_tree = copy.deepcopy(tree)
    new_tree.setdefault("schema", SCHEMA)
    new_rows = _copy_rows(rows)
    told: list[str] = []
    canvas_shape = (int(new_tree["height"]), int(new_tree["width"])) if (
        _is_int(new_tree.get("height")) and _is_int(new_tree.get("width"))) else (
        new_rows[0]["mask"].shape if new_rows and new_rows[0].get("mask") is not None else None)

    asked_orders: list[tuple] = []
    for idx, change in enumerate(changes or ()):
        if not isinstance(change, dict):
            raise ValueError(f"change[{idx}] must be a dict")
        verb = _change_verb(change, idx)
        parts_by_name = {p["name"]: p for p in new_tree["parts"]}
        rows_by_name = {r["name"]: r for r in new_rows}

        if verb == "add":
            name = change["add"]
            _only(change, ("add", "words", "points", "mask", "number", *_PART_FIELDS), f"change[{idx}] add")
            if not _valid_name(name):
                raise ValueError(f"change[{idx}] add: invalid part name {name!r}")
            if change.get("number") is not None and (not _is_int(change["number"]) or change["number"] < 1):
                raise ValueError(f"change[{idx}] add: 'number' must be a positive integer")
            if name in parts_by_name or name in rows_by_name:
                raise ValueError(f"change[{idx}] add: part name {name!r} is already used")
            if change.get("box") is not None and not _is_rect(change["box"]):
                raise ValueError(f"change[{idx}] add: box must be [x0, y0, x1, y1] with x0 < x1 and y0 < y1")
            if change.get("points") is not None:
                pts = change["points"]
                if not isinstance(pts, (list, tuple)) or not pts or any(_xy(p) is None for p in pts):
                    raise ValueError(f"change[{idx}] add: points must be a non-empty list of [x, y] pairs")
            part = {"name": name, "role": change.get("role", "object"), "parent": change.get("parent")}
            for field in _PART_FIELDS:
                if field in change and field != "name":
                    part[field] = copy.deepcopy(change[field])
            if change.get("mask") is not None:
                m = _normalise_mask(change["mask"], canvas_shape)
                hard = m > 0.5
                box = _mask_box(hard)
                area = int(hard.sum())
                part["box"], part["area"] = box, area
                new_rows.append({"name": name, "role": part.get("role", "object"),
                                 "parent": part.get("parent"),
                                 "mask": m, "box": box, "area": area, "source": "caller"})
                new_tree["parts"].append(part)
                told.append(f"added {name!r} with caller mask ({area} px)")
            else:
                spec = {k: copy.deepcopy(change[k]) for k in ("words", "box", "points") if change.get(k) is not None}
                if spec:
                    part["find"] = spec
                    told.append(f"added {name!r}; needs mask from {', '.join(sorted(spec))}")
                else:
                    told.append(f"added {name!r}")
                new_tree["parts"].append(part)

        elif verb == "join":
            names = change["join"]
            _only(change, ("join", "name", *_PART_FIELDS), f"change[{idx}] join")
            if not isinstance(names, (list, tuple)) or len(names) < 2 or not all(isinstance(n, str) for n in names):
                raise ValueError(f"change[{idx}] join: must list at least two part names")
            names = list(names)
            if len(set(names)) != len(names):
                raise ValueError(f"change[{idx}] join: duplicate name in {names!r}")
            missing = [n for n in names if n not in parts_by_name]
            if missing:
                raise ValueError(f"change[{idx}] join: unknown part(s) {missing}")
            target = change.get("name") or names[0]
            if not _valid_name(target):
                raise ValueError(f"change[{idx}] join: invalid target name {target!r}")
            if target not in names and (target in parts_by_name or target in rows_by_name):
                raise ValueError(f"change[{idx}] join: target name {target!r} is already used")
            first = copy.deepcopy(parts_by_name[names[0]])
            first["name"] = target
            if target not in names:
                first.pop("word", None)                 # it named one piece
            if first.get("parent") in names:
                # If the joined pieces included their own parent, take the outside carrier of that parent.
                carrier = parts_by_name[first["parent"]].get("parent")
                while carrier in names:
                    carrier = parts_by_name[carrier].get("parent")
                first["parent"] = carrier
            depths = [parts_by_name[n]["depth"] for n in names if isinstance(parts_by_name[n].get("depth"), (list, tuple)) and len(parts_by_name[n]["depth"]) == 2]
            if depths:
                first["depth"] = [min(d[0] for d in depths), max(d[1] for d in depths)]
            overs = [o for n in names for o in (parts_by_name[n].get("over") or ()) if o not in names and o != target]
            if overs or "over" in first:
                first["over"] = list(dict.fromkeys(overs))
            for field in _PART_FIELDS:
                if field in change:
                    first[field] = copy.deepcopy(change[field])
            drop_set = set(names)
            insert_at = next(i for i, p in enumerate(new_tree["parts"]) if p["name"] == names[0])
            new_tree["parts"] = [p for p in new_tree["parts"] if p["name"] not in drop_set]
            new_tree["parts"].insert(min(insert_at, len(new_tree["parts"])), first)
            _rename_refs(new_tree, {n: target for n in names if n != target}, told, report_carriers=True)
            _rename_lists(new_tree, {n: target for n in names if n != target})

            matched_rows = [rows_by_name[n] for n in names if n in rows_by_name]
            if matched_rows:
                combined = dict(matched_rows[0], name=target)
                if first.get("role") is not None:
                    combined["role"] = first["role"]
                if "parent" in first:
                    combined["parent"] = first.get("parent")
                if "side" in first:
                    combined["side"] = first.get("side")
                masks = [r["mask"] for r in matched_rows if r.get("mask") is not None]
                if masks:
                    m = np.maximum.reduce(masks).astype(np.float32)
                    combined["mask"] = m
                    combined["box"] = _mask_box(m > 0.5)
                    combined["area"] = int((m > 0.5).sum())
                    first["box"], first["area"] = combined["box"], combined["area"]
                row_idx = next(i for i, r in enumerate(new_rows) if r["name"] in drop_set)
                new_rows = [r for r in new_rows if r["name"] not in drop_set]
                new_rows.insert(min(row_idx, len(new_rows)), combined)
            told.append(f"joined {', '.join(names)} into {target!r}")

        elif verb == "split":
            name = change["split"]
            _only(change, ("split", "into", "points", "boxes", "masks"), f"change[{idx}] split")
            if not isinstance(name, str) or name not in parts_by_name:
                raise ValueError(f"change[{idx}] split: unknown part {name!r}")
            base_part = parts_by_name[name]
            base_row = rows_by_name.get(name)
            specs = _split_specs(change, f"change[{idx}] split")
            new_names = [s.get("name") for s in specs]
            keep_group = any(s.get("stratum_of") == name or s.get("of") == name for s in specs)
            collisions = [n for n in new_names if n in parts_by_name and (n != name or keep_group)]
            if collisions:
                raise ValueError(f"change[{idx}] split: piece name(s) {collisions} are already used")

            comp_masks = None
            if all(s.get("mask") is None for s in specs) and base_row is not None and base_row.get("mask") is not None:
                hard = base_row["mask"] > 0.5
                labels, count = ndimage.label(hard, structure=np.ones((3, 3), bool))
                if count == len(specs):
                    centres = ndimage.center_of_mass(hard, labels, range(1, count + 1))
                    order = [k for _, k in sorted(zip([c[1] for c in centres], range(1, count + 1)))]
                    comp_masks = [np.where(labels == k, base_row["mask"], 0.0).astype(np.float32) for k in order]

            created_parts = []
            created_rows = []
            needs_find = []
            for pi, s in enumerate(specs):
                pname = s["name"]
                part = {k: copy.deepcopy(v) for k, v in base_part.items() if k not in ("name", "word", "box", "area", "stratum", "stratum_of", "faces")}
                part["name"] = pname
                for field in _PART_FIELDS:
                    if field in s and field != "name":
                        part[field] = copy.deepcopy(s[field])
                raw_mask = s.get("mask") if s.get("mask") is not None else (comp_masks[pi] if comp_masks is not None else None)
                if raw_mask is not None:
                    m = _normalise_mask(raw_mask, canvas_shape)
                    box = _mask_box(m > 0.5)
                    area = int((m > 0.5).sum())
                    part["box"], part["area"] = box, area
                    created_rows.append({"name": pname, "role": part.get("role", "object"),
                                         "parent": part.get("parent"),
                                         "mask": m, "box": box, "area": area, "source": "caller"})
                else:
                    find_spec = {k: copy.deepcopy(s[k]) for k in ("words", "box", "points") if s.get(k) is not None}
                    if find_spec:
                        part["find"] = find_spec
                    needs_find.append(pname)
                created_parts.append(part)

            part_pos = next(i for i, p in enumerate(new_tree["parts"]) if p["name"] == name)
            if keep_group:
                new_tree["parts"] = new_tree["parts"][:part_pos + 1] + created_parts + new_tree["parts"][part_pos + 1:]
            else:
                new_tree["parts"] = new_tree["parts"][:part_pos] + created_parts + new_tree["parts"][part_pos + 1:]
                if name not in new_names:
                    carrier = base_part.get("parent")
                    for p in new_tree["parts"]:
                        if p.get("parent") == name:
                            p["parent"] = None if carrier == p["name"] else carrier
                            told.append(f"carrier of {p['name']!r} passed from {name!r} to {p['parent']!r}")
                        for key in ("of", "on", "stratum_of", "piece_of"):
                            if p.get(key) == name:
                                p[key] = None
                        mw = p.get("moves_with")
                        if mw == name:
                            p["moves_with"] = None if carrier == p["name"] else carrier
                        elif isinstance(mw, dict) and mw.get("to") == name:
                            p["moves_with"] = None if carrier == p["name"] else ({**mw, "to": carrier} if carrier else None)
                        if isinstance(p.get("over"), list):
                            p["over"] = [o for o in p["over"] if o != name]
                        if isinstance(p.get("twins"), dict) and isinstance(p["twins"].get("names"), list):
                            p["twins"]["names"] = [t for t in p["twins"]["names"] if t != name]
                    if isinstance(new_tree.get("orders"), list):
                        new_tree["orders"] = [e for e in new_tree["orders"] if e.get("front") != name and e.get("behind") != name]
                    _rename_lists(new_tree, {name: None})
            if base_row is not None:
                row_pos = next(i for i, r in enumerate(new_rows) if r["name"] == name)
                new_rows = new_rows[:row_pos] + created_rows + new_rows[row_pos + 1:]
            else:
                new_rows.extend(created_rows)
            if needs_find:
                told.append(f"split {name!r} into {', '.join(new_names)}; needs masks for {', '.join(needs_find)}")
            else:
                told.append(f"split {name!r} into {', '.join(new_names)}")

        elif verb == "drop":
            raw = change["drop"]
            _only(change, ("drop",), f"change[{idx}] drop")
            names = list(raw) if isinstance(raw, (list, tuple)) else [raw]
            if not names or not all(isinstance(n, str) for n in names):
                raise ValueError(f"change[{idx}] drop: give a part name or list of part names")
            missing = [n for n in names if n not in parts_by_name]
            if missing:
                raise ValueError(f"change[{idx}] drop: unknown part(s) {missing}")
            drop_set = set(names)
            attached = [p["name"] for p in new_tree["parts"] if p["name"] not in drop_set
                        and p.get("role") in ("shadow", "reflection") and (p.get("of") in drop_set or p.get("on") in drop_set)]
            names += attached
            drop_set.update(attached)
            # Find surviving carrier for each dropped part: walk parent chain until outside drop_set.
            replacement: dict[str, str | None] = {}
            for dn in names:
                cur = parts_by_name[dn].get("parent")
                seen_walk = {dn}
                while cur in drop_set and cur not in seen_walk:
                    seen_walk.add(cur)
                    cur = parts_by_name[cur].get("parent")
                replacement[dn] = None if cur in seen_walk else cur
            new_tree["parts"] = [p for p in new_tree["parts"] if p["name"] not in drop_set]
            new_rows = [r for r in new_rows if r["name"] not in drop_set]
            for p in new_tree["parts"]:
                if p.get("parent") in drop_set:
                    old = p["parent"]
                    nxt = replacement[old]
                    p["parent"] = None if nxt == p["name"] else nxt
                    told.append(f"carrier of {p['name']!r} passed from {old!r} to {p['parent']!r}")
                for key in ("of", "on", "stratum_of", "piece_of"):
                    if p.get(key) in drop_set:
                        p[key] = None
                mw = p.get("moves_with")
                if isinstance(mw, str) and mw in drop_set:
                    nxt = replacement[mw]
                    p["moves_with"] = None if nxt == p["name"] else nxt
                elif isinstance(mw, dict) and mw.get("to") in drop_set:
                    nxt = replacement[mw["to"]]
                    p["moves_with"] = None if nxt == p["name"] else ({**mw, "to": nxt} if nxt else None)
                if isinstance(p.get("over"), list):
                    p["over"] = [o for o in p["over"] if o not in drop_set]
                if isinstance(p.get("twins"), dict) and isinstance(p["twins"].get("names"), list):
                    p["twins"]["names"] = [t for t in p["twins"]["names"] if t not in drop_set]
            if isinstance(new_tree.get("orders"), list):
                new_tree["orders"] = [e for e in new_tree["orders"] if e.get("front") not in drop_set and e.get("behind") not in drop_set]
            _rename_lists(new_tree, {n: None for n in names})
            for r in new_rows:
                if r.get("parent") in drop_set:
                    old = r["parent"]
                    nxt = replacement[old]
                    r["parent"] = None if nxt == r["name"] else nxt
            told.append(f"dropped {', '.join(names)}")

        elif verb == "set":
            name = change["set"]
            fields = {k: v for k, v in change.items() if k != "set"}
            if not fields:
                raise ValueError(f"change[{idx}] set: no fields given")
            _only(fields, _TREE_FIELDS if name is None else ("name", "find", "mask", *_PART_FIELDS), f"change[{idx}] set")
            if name is None:
                for k, v in fields.items():
                    new_tree[k] = copy.deepcopy(v)
                told.append(f"set {', '.join(sorted(fields))} on tree")
            else:
                if not isinstance(name, str) or name not in parts_by_name:
                    raise ValueError(f"change[{idx}] set: unknown part {name!r}")
                part = parts_by_name[name]
                new_name = fields.pop("name", None)
                if new_name is not None and new_name != name:
                    if not _valid_name(new_name):
                        raise ValueError(f"change[{idx}] set: invalid new name {new_name!r}")
                    if new_name in parts_by_name or new_name in rows_by_name:
                        raise ValueError(f"change[{idx}] set: part name {new_name!r} is already used")
                    part["name"] = new_name
                    if name in rows_by_name:
                        rows_by_name[name]["name"] = new_name
                    _rename_refs(new_tree, {name: new_name})
                    _rename_lists(new_tree, {name: new_name})
                mask = fields.pop("mask", None)
                for k, v in fields.items():
                    part[k] = copy.deepcopy(v)
                target_row = rows_by_name.get(new_name or name) or rows_by_name.get(name)
                if mask is not None:                    # a better outline
                    if target_row is None:
                        raise ValueError(f"change[{idx}] set: {name!r} has no outline of its own to replace")
                    m = _normalise_mask(mask, canvas_shape)
                    target_row.update(mask=m, box=_mask_box(m > 0.5), area=int((m > 0.5).sum()))
                    part.update(box=target_row["box"], area=target_row["area"])
                if target_row is not None:
                    if "role" in fields and fields["role"] in ROLE_MAP:
                        target_row["role"] = fields["role"]
                    for sync_key in ("side", "parent"):
                        if sync_key in fields:
                            target_row[sync_key] = part.get(sync_key)
                keys = sorted([*(["name"] if new_name is not None else []), *(["mask"] if mask is not None else []), *fields])
                told.append(f"set {', '.join(keys)} on {name!r}")

        elif verb == "front":
            pair = change["front"]
            _only(change, ("front", "at", "sure"), f"change[{idx}] front")
            if not (isinstance(pair, (list, tuple)) and len(pair) == 2 and all(isinstance(n, str) for n in pair)):
                raise ValueError(f"change[{idx}] front: must be [front_name, behind_name]")
            front, behind = pair[0], pair[1]
            if front not in parts_by_name or behind not in parts_by_name:
                raise ValueError(f"change[{idx}] front: both {front!r} and {behind!r} must exist in the tree")
            if front == behind:
                raise ValueError(f"change[{idx}] front: front and behind cannot both be {front!r}")
            at = change.get("at")
            if at is not None and not _is_rect(at):
                raise ValueError(f"change[{idx}] front: 'at' must be [x0, y0, x1, y1] with x0 < x1 and y0 < y1")
            for other_front, other_behind, other_at in asked_orders:
                if (other_front, other_behind) == (behind, front) and (at is None or other_at is None or (
                        at[0] < other_at[2] and other_at[0] < at[2] and at[1] < other_at[3] and other_at[1] < at[3])):
                    raise ValueError(f"change[{idx}] front: {front!r} before {behind!r} contradicts an earlier entry of this list at the same place")
            asked_orders.append((front, behind, at))
            sure = change.get("sure", 1.0)
            if not _is_num(sure) or not (0.0 <= sure <= 1.0):
                raise ValueError(f"change[{idx}] front: 'sure' must be in 0..1")
            orders = list(new_tree.get("orders") or ())
            orders = [e for e in orders if not (
                (e.get("front") == behind and e.get("behind") == front and (e.get("by") != "caller" or at is None or e.get("at") == list(at)))
                or (e.get("front") == front and e.get("behind") == behind and (at is None or e.get("at") == list(at))))]
            if isinstance(parts_by_name[behind].get("over"), list):
                parts_by_name[behind]["over"] = [o for o in parts_by_name[behind]["over"] if o != front]
            entry = {"front": front, "behind": behind, "by": "caller", "sure": sure}
            if at is not None:
                entry["at"] = list(at)
            orders.append(entry)
            new_tree["orders"] = orders
            from layer_order import _boxes_overlap

            def answered(names, place):
                return set(names) == {front, behind} and (at is None or _boxes_overlap(place, at))

            if new_tree.get("unsure_orders"):
                new_tree["unsure_orders"] = [u for u in new_tree["unsure_orders"]
                                             if not answered((u["a"], u["b"]), u.get("at"))]
            if new_tree.get("questions"):
                new_tree["questions"] = [q for q in new_tree["questions"]
                                          if q.get("why") != "order" or not answered(q.get("about", ()), q.get("at"))]
            told.append(f"ordered {front!r} in front of {behind!r}")
        _hear(new_tree, change, verb)

    before_problems = set(problems(tree))
    new_problems = [p for p in problems(new_tree) if p not in before_problems]
    if new_problems:
        raise ValueError(f"changes produce an invalid tree: {new_problems[0]}")
    if asked_orders:                                    # orders holding at the same place (or everywhere) cannot go round
        from layer_order import _cycle

        caller = [{**o, "by": "caller", "sure": "sure"} for o in new_tree["orders"] if o.get("by") == "caller"]
        everywhere = [o for o in caller if not o.get("at")]
        if ring := _cycle([{"name": n} for n in dict.fromkeys(o["behind"] for o in everywhere)], everywhere):
            raise ValueError("changes: these orders go in a circle, so no stack fits them: " + ", ".join(f"{o['front']} before {o['behind']}" for o in ring)
                             + ". Take one back, or say with `at` at which place each holds")
        placed = [o for o in caller if o.get("at")]
        xs = sorted({o["at"][0] for o in placed})
        ys = sorted({o["at"][1] for o in placed})
        for x in xs:
            for y in ys:
                here = [o for o in placed if o["at"][0] <= x < o["at"][2] and o["at"][1] <= y < o["at"][3]]
                if ring := _cycle([{"name": n} for n in dict.fromkeys(o["behind"] for o in here)], here):
                    raise ValueError("changes: these orders go in a circle at the same place, so no stack fits them: "
                                     + ", ".join(f"{o['front']} before {o['behind']}" for o in ring)
                                     + ". Take one back, or give each a separate `at` place")
    # Rounds and proposal previews consume the raster rows as well as the tree.
    motion_links = {part["name"]: part.get("moves_with") for part in new_tree["parts"]}
    for row in new_rows:
        link = motion_links.get(row["name"])
        if link is not None:
            row["moves_with"] = copy.deepcopy(link)
        else:
            row.pop("moves_with", None)
    return new_tree, new_rows, told
