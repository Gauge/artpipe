"""Read and check a form: one JSON file that lists the parts of a model with their kind, sizes, place, material and joint.

    python form.py FORM.json            check the form and say what is wrong, by part and field
    python form.py --kinds [KIND]       list the kinds of shape with their fields

Millimetres, Z up, the front looks towards -Y. Every size says where it comes from, in the part's own table `from`:
{"radius": "front", "length": "given", "*": "assumed"}. A source is a view of the sheet, `given`, `assumed` or `part:NAME`.
A shape taken from a view, such as {"view": "front"}, is its own source.
"""
import argparse
import difflib
import json
import os
import math
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from startup_env import disable_reporting
    disable_reporting()

SCHEMA = "artpipe.form/1"
AXES = {"x": (1., 0., 0.), "y": (0., 1., 0.), "z": (0., 0., 1.), "-x": (-1., 0., 0.), "-y": (0., -1., 0.), "-z": (0., 0., -1.)}


class FormError(ValueError):
    """A fault with its place in the form: part, field, what is wrong, what is allowed."""

    def __init__(self, part, field, what, allowed=None):
        self.row = {"part": part, "field": field, "what": what, **({"allowed": allowed} if allowed else {})}
        super().__init__(f"{part}.{field}: {what}" + (f". Allowed: {allowed}" if allowed else ""))


def number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def vector(v, n):
    return isinstance(v, (list, tuple)) and len(v) == n and all(number(c) for c in v)


def table(v, wide, least=2):
    return isinstance(v, list) and len(v) >= least and all(isinstance(r, list) and len(r) in wide and all(number(c) for c in r) for r in v)


def pixels(v):
    return isinstance(v, list) and v and all(vector(p, 2) for p in v)


def outline(v):
    if not isinstance(v, dict):
        return False
    if "view" in v:
        one = [k for k in ("at_px", "hole_px", "points_px", "within_px") if k in v]
        return isinstance(v["view"], str) and len(one) <= 1 and all(pixels(v[k]) or vector(v[k], 2) for k in one) and (
            all(k not in v or pixels(v[k]) and len(v[k]) >= 3 for k in ("points_px", "within_px"))) and v.get("fit", "oval") in ("oval", "circle", "smooth")
    if "points" in v:
        return table(v["points"], (2,), 3)
    if "circle" in v:
        return number(v["circle"]) and v["circle"] > 0
    if "corners" in v:
        return number(v["corners"]) and v["corners"] >= 3 and number(v.get("radius")) and v["radius"] > 0
    return vector(v.get("rect"), 2) and min(v["rect"]) > 0 and 0 <= v.get("round", 0) <= min(v["rect"]) / 2


OUTLINE = ('{"view": NAME} for the part\'s own outline there, with "at_px": [x, y] for the patch around that pixel, "hole_px": [x, y] for the '
           'opening around it, "within_px": [[x, y], ...] for all of the object that lies inside a rough polygon, or "points_px": [[x, y], ...], and "fit": "oval" or "circle" for the round shape nearest to it, "smooth" for a soft curve through the points; or {"points": [[u, v], ...]}, {"circle": radius}, '
           '{"rect": [width, height], "round": r}, {"corners": n, "radius": r, "turn": degrees}')
TYPES = {
    "size": (lambda v: number(v) and v > 0, "a number above 0 in mm"),
    "count": (lambda v: isinstance(v, int) and not isinstance(v, bool) and v > 0, "a whole number above 0"),
    "zero": (lambda v: number(v) and v >= 0, "a number from 0 up in mm"),
    "edges": (lambda v: number(v) and v >= 0 or vector(v, 2) and min(v) >= 0, "a number from 0 up in mm for all edges or [low, high] for the edges at the two ends of its axis"),
    "number": (number, "a number"),
    "point": (lambda v: vector(v, 3), "[x, y, z] in mm"),
    "axis": (lambda v: v in AXES if isinstance(v, str) else vector(v, 3) and any(v), 'x, y, z, -x, -y, -z or a direction [x, y, z]'),
    "box": (lambda v: vector(v, 3) and min(v) > 0, "[width, depth, height] above 0 in mm"),
    "span": (lambda v: vector(v, 2) and v[0] < v[1], "[from, to] in mm along the axis, from below to"),
    "profile": (lambda v: isinstance(v, dict) and isinstance(v.get("view"), str) and v.get("side", "both") in ("low", "high", "both")
                and ("span" not in v or vector(v["span"], 2)) or table(v, (2,)) and all(r[0] >= 0 for r in v),
                '[[radius, height], ...] from one end to the other or {"view": NAME}, with "span": [from, to] to read the whole object\'s outline '
                'between these heights and "side": "low" or "high" where only one side is free'),
    "outline": (outline, OUTLINE),
    "stations": (lambda v: isinstance(v, dict) and isinstance(v.get("views"), list) and v["views"] and all(isinstance(n, str) for n in v["views"])
                 or table(v, (5, 6, 7, 9)),
                 '{"views": [NAMES], "count": 40} to measure them or [[height, middle_u, middle_v, half_u, half_v, squareness 2 to 12, turn, half_u and half_v of the far sides], ...]'),
    "path": (lambda v: table(v, (3,)) or isinstance(v, dict) and isinstance(v.get("view"), str) and vector(v.get("plane"), 3)
             and ("points_px" not in v or pixels(v["points_px"]) and len(v["points_px"]) >= 2)
             and ("edges_px" not in v or "points_px" not in v and isinstance(v["edges_px"], list) and len(v["edges_px"]) >= 2
                  and all(pixels(e) and len(e) == 2 for e in v["edges_px"])),
             '[[x, y, z], ...] or {"view": NAME, "plane": [x, y, z], "points_px": [[x, y], ...]}; without points_px the middle line of the part there; "edges_px": [[[x, y], [x, y]], ...] instead gives the two edges across from each other and needs no radius'),
    "radii": (lambda v: number(v) and v > 0 or isinstance(v, list) and v and all(number(r) and r > 0 for r in v)
              or isinstance(v, dict) and isinstance(v.get("view"), str), 'one radius in mm, one for each point of the path or {"view": NAME}'),
    "faces": (lambda v: isinstance(v, dict) and isinstance(v.get("views"), list) and v["views"] and all(isinstance(n, str) for n in v["views"]),
              '{"views": [NAMES]} of views that look along the plate, such as top and left'),
    "views": (lambda v: isinstance(v, list) and v and all(isinstance(n, str) for n in v), "a list of view names"),
    "file": (lambda v: isinstance(v, str) and bool(v) and not Path(v).is_absolute() and ".." not in Path(v).parts, "a file below the form's folder"),
    "flag": (lambda v: isinstance(v, bool), "true or false"),
    "open": (lambda v: v in ("no", "low", "high", "both"), "no, low, high or both"),
    "engine": (lambda v: v in ("python", "cad", "blender"), "python, cad or blender"),
    "sizes": (lambda v: isinstance(v, dict), "names with their values"),
    "name": (lambda v: isinstance(v, str), "the name of another part"),
    "shift": (lambda v: vector(v, 3), "[x, y, z] in mm"),
    "spin": (lambda v: isinstance(v, dict) and set(v) <= {"around", "at", "degrees"} and number(v.get("degrees")) and TYPES["axis"][0](v.get("around")) and vector(v.get("at", [0, 0, 0]), 3),
             '{"around": "z", "at": [x, y, z], "degrees": n}'),
}
# kind: (what it is for, fields that must be there, more fields)
KINDS = {
    "turned": ("a round part around an axis: post, knob, bowl, ring, screw head",
               {"profile": "profile"}, {"at": "point", "axis": "axis", "ring": "flag", "wall": "size", "floor": "zero", "open": "open", "round": "zero"}),
    "plate": ("a part cut from an outline: sheet, blade, bracket, forged or cast flat body",
              {"outline": "outline"}, {"axis": "axis", "at": "point", "span": "span", "faces": "faces", "round": "edges"}),
    "box": ("a block, board or bar", {"size": "box", "at": "point"}, {"axis": "axis", "turn": "number", "round": "edges"}),
    "tube": ("a wire, rod, strap or pipe led along a path", {"path": "path"}, {"radius": "radii", "wall": "size", "flat": "radii", "squareness": "size"}),
    "sections": ("a long body whose cross section changes: handle, shaft, leg, hull",
                 {"stations": "stations"}, {"axis": "axis", "outline": "outline", "reach": "span", "round": "zero"}),
    "carved": ("an irregular solid cut from its outlines in many views", {}, {"views": "views", "step": "size", "smooth": "zero", "evidence": "file"}),
    "thread": ("a screw thread around an axis", {"radius": "size", "pitch": "size", "depth": "size", "span": "span"},
               {"at": "point", "axis": "axis", "starts": "count", "left": "flag", "phase": "number", "crest": "size", "root": "size"}),
    "copy": ("another part once more, mirrored, moved or turned", {"of": "name"}, {"move": "shift", "spin": "spin"}),
    "script": ("a shape of your own from a script", {"file": "file"}, {"engine": "engine", "sizes": "sizes"}),
}
PART = {"name", "kind", "material", "from", "seen", "cut", "add", "keep", "trim", "repeat", "mirror", "joint", "note", "flex", "sharp"}
SELF_SOURCED = {"profile", "outline", "stations", "path", "radius", "faces"}            # with a view inside they name their own source
PLAIN = {"of", "squareness", "axis", "ring", "open", "starts", "left", "file", "engine", "views", "step", "smooth", "evidence"}      # no sizes
KINDS_OF_SURFACE = ("paint", "plastic", "rubber", "metal", "leather", "wood", "stone", "tiles", "glass", "own")       # as in inside/surfaces.py
TOP = {"schema", "name", "sheet", "parts", "materials", "note", "finish"}


def near(word, choices):
    found = difflib.get_close_matches(str(word), list(choices), 1)
    return f", did you mean {found[0]}" if found else ""


def axis_of(value, default=(0., 0., 1.)):
    v = AXES[value] if isinstance(value, str) else (default if value is None else value)
    long = math.sqrt(sum(c * c for c in v))
    return tuple(c / long for c in v)


def views_in(value):
    """Every view a shape names."""
    if isinstance(value, dict):
        named = [value["view"]] if isinstance(value.get("view"), str) else []
        return named + [n for n in value.get("views", ()) if isinstance(n, str)]
    return []


def check_shape(row, where, part, faults, views):
    """One shape: a part's own body or an entry of cut, add or keep."""
    kind = row.get("kind")
    if kind not in KINDS:
        faults.append(FormError(part, f"{where}kind", f"there is no kind {kind!r}{near(kind, KINDS)}", ", ".join(KINDS)))
        return
    _, must, more = KINDS[kind]
    for field in must:
        if field not in row:
            faults.append(FormError(part, where + field, f"a {kind} needs it", TYPES[must[field]][1]))
    fields = {**must, **more}
    outer = PART if not where else {"kind", "from", "repeat", "mirror", "note", "cut", "keep"}
    for more in ("cut", "keep") if where else ():
        rows = row.get(more, [])
        if not isinstance(rows, list) or not all(isinstance(r, dict) and "kind" in r for r in rows):
            faults.append(FormError(part, where + more, "cannot use it", "a list of shapes, each with its kind"))
            continue
        for n, inner in enumerate(rows):
            check_shape(inner, f"{where}{more}[{n}].", part, faults, views)
            check_copies(inner, f"{where}{more}[{n}].", part, faults)
    for field, value in row.items():
        if field in outer:
            continue
        if field not in fields:
            faults.append(FormError(part, where + field, f"a {kind} has no such field{near(field, [*fields, *outer])}", ", ".join([*fields, *sorted(outer - {'name', 'kind'})])))
            continue
        good, allowed = TYPES[fields[field]]
        if not good(value):
            faults.append(FormError(part, where + field, f"cannot use {json.dumps(value)[:80]}", allowed))
            continue
        for name in views_in(value) + (list(value) if fields[field] == "views" else []):
            if views is not None and name not in views:
                faults.append(FormError(part, where + field, f"the sheet has no view {name!r}{near(name, views)}", ", ".join(views)))
        measured = field in SELF_SOURCED and isinstance(value, dict) and views_in(value)
        if field not in PLAIN and not measured:
            check_source(row, field, where, part, faults, views)
    if kind == "plate" and "span" not in row and "faces" not in row:
        faults.append(FormError(part, where + "span", "a plate needs its thickness", 'span: [from, to] along the axis, or faces: {"views": [...]} to measure it'))


def check_source(row, field, where, part, faults, views):
    table_ = row.get("from", {})
    source = table_.get(field, table_.get("*")) if isinstance(table_, dict) else None
    allowed = "given, assumed, part:NAME or a view" + (f": {', '.join(views)}" if views else "")
    if source is None:
        faults.append(FormError(part, f"{where}from.{field}", "the size does not say where it comes from", allowed))
    elif source not in ("given", "assumed") and not str(source).startswith("part:") and views is not None and source not in views:
        faults.append(FormError(part, f"{where}from.{field}", f"there is no source {source!r}{near(source, ['given', 'assumed', *views])}", allowed))


def check_copies(row, where, part, faults):
    rep = row.get("repeat")
    if rep is not None:
        good = isinstance(rep, dict) and isinstance(rep.get("count"), int) and rep["count"] > 1 and (
            "around" not in rep and vector(rep.get("step"), 3) or "around" in rep and "step" not in rep and TYPES["axis"][0](rep["around"]) and vector(rep.get("at", [0, 0, 0]), 3) and number(rep.get("sweep", 360)))
        if not good or set(rep) - {"count", "step", "around", "at", "sweep"}:
            faults.append(FormError(part, where + "repeat", f"cannot use {json.dumps(rep)[:80]}",
                                    '{"count": n, "step": [x, y, z]} or {"count": n, "around": axis, "at": [x, y, z], "sweep": degrees}'))
    mir = row.get("mirror")
    if mir is not None and not (isinstance(mir, dict) and mir.get("across") in ("x", "y", "z") and number(mir.get("at", 0)) and not set(mir) - {"across", "at", "only"}):
        faults.append(FormError(part, where + "mirror", f"cannot use {json.dumps(mir)[:80]}", '{"across": "x", "at": 0}, with "only": true for the mirrored one alone'))


def check(form, views=None):
    """Every fault of a form as a list of FormError. `views` are the names in its sheet."""
    faults = []
    if not isinstance(form, dict):
        return [FormError("form", "file", "the form is not a JSON object")]
    for key in form:
        if key not in TOP:
            faults.append(FormError("form", key, f"there is no such field{near(key, TOP)}", ", ".join(sorted(TOP))))
    if form.get("schema") != SCHEMA:
        faults.append(FormError("form", "schema", f"found {form.get('schema')!r}", SCHEMA))
    parts = form.get("parts")
    if not isinstance(parts, list) or not parts or not all(isinstance(p, dict) for p in parts):
        return [*faults, FormError("form", "parts", "the form lists no parts", '[{"name": ..., "kind": ...}, ...]')]
    names = [p.get("name") for p in parts]
    for i, part in enumerate(parts):
        name = part.get("name")
        if not isinstance(name, str) or not name or not name.replace("_", "").isalnum():
            faults.append(FormError(f"part {i + 1}", "name", f"cannot use {name!r}", "letters, digits and _"))
            name = f"part {i + 1}"
        elif names.count(name) > 1 and names.index(name) != i:
            faults.append(FormError(name, "name", "two parts have this name", "a name of its own for each part"))
        check_shape(part, "", name, faults, views)
        check_copies(part, "", name, faults)
        materials = form.get("materials", {})
        if part.get("material") not in materials:
            faults.append(FormError(name, "material", f"found {part.get('material')!r}", f"a name from materials: {', '.join(materials) or 'none is listed yet'}"))
        seen = part.get("seen", {})
        if not isinstance(seen, dict) or not all(pixels(v) for v in seen.values()):
            faults.append(FormError(name, "seen", "cannot use it", '{"front": [[x, y], ...]}: pixels where the part shows'))
        elif views is not None:
            for v in set(seen) - set(views):
                faults.append(FormError(name, "seen", f"the sheet has no view {v!r}{near(v, views)}", ", ".join(views)))
        for field in ("cut", "add", "keep"):
            rows = part.get(field, [])
            if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
                faults.append(FormError(name, field, "cannot use it", "a list of shapes, each with its kind"))
                continue
            for n, row in enumerate(rows):
                where = f"{field}[{n}]."
                if "part" in row:
                    if row["part"] not in names or row["part"] == name:
                        faults.append(FormError(name, where + "part", f"there is no other part {row['part']!r}{near(row['part'], names)}", ", ".join(m for m in names if m != name)))
                    if field != "cut" or set(row) - {"part", "clearance", "along", "note"}:
                        faults.append(FormError(name, where[:-1], "a part can only be cut away", '{"part": NAME, "clearance": mm, "along": [x, y, z] to clear its way out}'))
                    if not TYPES["zero"][0](row.get("clearance", 0)) or "along" in row and not vector(row["along"], 3):
                        faults.append(FormError(name, where + "clearance", "cannot use it", "clearance from 0 up in mm, along [x, y, z] in mm"))
                    continue
                check_shape(row, where, name, faults, views)
                check_copies(row, where, name, faults)
        trim = part.get("trim")
        if trim is not None and not (trim == "all" or TYPES["views"][0](trim)):
            faults.append(FormError(name, "trim", f"cannot use {trim!r}", 'a list of view names or "all"'))
        elif views is not None and isinstance(trim, list):
            for v in set(trim) - set(views):
                faults.append(FormError(name, "trim", f"the sheet has no view {v!r}{near(v, views)}", ", ".join(views)))
        joint = part.get("joint")
        if len(parts) > 1 and i and joint is None:
            faults.append(FormError(name, "joint", "the part does not say what holds it", '{"with": PART, "how": "fits in", "remove": [x, y, z]}'))
        if joint is not None:
            hows = ("fits in", "fits around", "rests on", "screwed", "turns on", "slides in", "fixed")
            if not isinstance(joint, dict) or joint.get("with") not in names or joint.get("with") == name or joint.get("how") not in hows:
                faults.append(FormError(name, "joint", f"cannot use {json.dumps(joint)[:80]}", f"with: another part, how: {', '.join(hows)}"))
            elif "remove" in joint and not vector(joint["remove"], 3) or "after" in joint and not (isinstance(joint["after"], list) and set(joint["after"]) <= set(names)):
                faults.append(FormError(name, "joint.remove", "cannot use it", "remove: [x, y, z] in mm, the way out; after: [parts that come off first]"))
            elif "then" in joint and not (joint["how"] == "screwed" and "remove" in joint and vector(joint["then"], 3)):
                faults.append(FormError(name, "joint.then", "cannot use it", "for a screwed part that turns in its place while the other part slides: remove is its way along the thread, then [x, y, z] its way out once the other part is gone"))
    for name, row in form.get("materials", {}).items() if isinstance(form.get("materials", {}), dict) else ():
        if not isinstance(row, dict) or not isinstance(row.get("kind", ""), str) or not str(row.get("color", "#808080")).startswith("#"):
            faults.append(FormError("materials", name, "cannot use it", '{"kind": "metal", "color": "#777e80", "rough": 0.5}'))
        elif row.get("kind", "plastic") not in KINDS_OF_SURFACE:
            faults.append(FormError("materials", name, f"there is no kind {row['kind']!r}{near(row['kind'], KINDS_OF_SURFACE)}", ", ".join(KINDS_OF_SURFACE)))
    return faults


def read(path, sheet=None):
    """(form, folder, sheet file). `sheet` counts instead of the one named in the form. Raises the first fault, with all others in `faults`."""
    path = Path(path)
    try:
        form = json.loads(path.read_text())
    except json.JSONDecodeError as e:
        raise FormError("form", f"line {e.lineno}", f"the JSON breaks here: {e.msg}") from e
    if sheet is not None:
        sheet = Path(sheet)
        if isinstance(form, dict):
            form["sheet"] = os.path.relpath(sheet, path.parent)
    elif isinstance(form, dict) and isinstance(form.get("sheet"), str):
        sheet = path.parent / form["sheet"]
    views = None
    if sheet is not None and sheet.is_file():
        doc = json.loads(sheet.read_text())
        views = [v["name"] for v in doc["views"] if v.get("reference", True)] + [d["name"] for d in doc.get("details", ())]
    faults = check(form, views)
    if sheet is None or not sheet.is_file():
        faults.insert(0, FormError("form", "sheet", f"no file {form.get('sheet')!r}" if isinstance(form, dict) else "missing", "the path of sheet_views.json seen from the form, or --sheet"))
    if faults:
        first = faults[0]
        first.faults = [f.row for f in faults]
        raise first
    return form, path.parent, sheet


def written(form):
    """The form as text, one line for each part and each of its shapes."""
    def part(row):
        text = json.dumps({k: v for k, v in row.items() if k not in ("add", "cut", "keep")})[:-1]
        for field in ("add", "keep", "cut"):
            if field in row:
                text += f',\n   "{field}": [' + ",\n     ".join(json.dumps(x) for x in row[field]) + "]"
        return text + "}"
    return json.dumps({k: v for k, v in form.items() if k != "parts"})[:-1] + ',\n "parts": [\n  ' + ",\n  ".join(part(p) for p in form["parts"]) + "\n ]}\n"


def told(error):
    """The short answer for faults: the first six, with their number."""
    rows = getattr(error, "faults", None) or [error.row]
    return {"ok": False, "error": str(error), "wrong_fields": len(rows), "first": rows[:6], "next": "Correct these fields in the form, then run the same command again."}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("form", type=Path, nargs="?")
    parser.add_argument("--kinds", nargs="?", const="")
    args = parser.parse_args(argv)
    if args.kinds is not None:
        chosen = {args.kinds: KINDS[args.kinds]} if args.kinds in KINDS else KINDS
        out = {k: {"for": what, "must": {f: TYPES[t][1] for f, t in must.items()} if len(chosen) == 1 else list(must),
                   "may": {f: TYPES[t][1] for f, t in more.items()} if len(chosen) == 1 else list(more)} for k, (what, must, more) in chosen.items()}
        print(json.dumps(out, indent=1))
        return 0
    if args.form is None:
        parser.error("give a form or --kinds")
    try:
        form, _, _ = read(args.form)
    except FormError as e:
        print(json.dumps(told(e)))
        return 1
    except OSError as e:
        print(json.dumps({"ok": False, "error": str(e)}))
        return 1
    print(json.dumps({"ok": True, "parts": [p["name"] for p in form["parts"]]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
