"""JSON and subtitle files that a caller hands to a step.

plan and doctor refuse only what is certain without the code that reads the file: text that is no JSON, a record of
another kind, a named file that is missing. Every other doubt is a note. The run decides, and when a step fails there, its
error says what looks wrong in the caller's file. Nothing here draws, decodes, writes or calls a reader.
Results named with @ come from a step, which answers for them.
"""
import difflib
import json
import math
from pathlib import Path

import shapes

LIMIT = 8 << 20         # planning leaves a larger file to the run
NAME = ("str", "null")
FILE = ("str", "null")
XY = {"x": "num", "y": "num"}
CANVAS = {"width": "int", "height": "int"}
ROW = {"name": "str", "mask?": FILE, "alpha?": FILE, "parent?": NAME}
SEG_ROW = {"name": "str", "found?": "bool", "mask?": FILE}
TREE_ROW = {"name": "str", "parent?": NAME, "joint?": ("null", XY)}
MAPS = ("albedo", "shading", "highlight", "normal", "mask")
RECT = {"x": "num", "y": "num", "w": "num", "h": "num"}
KEYS = [{"frame": "num", "x?": "num", "y?": "num", "angle?": "num"}]
TIMED = {"start": "num", "end": "num"}
EVENTS = [{"frame": "int", "tag": "str"}]
TAGS = [{"name": "str", "from": "int", "to": "int"}]
MARKS = {"frameTags?": TAGS, "events?": EVENTS, "sockets?": {"*": [("null", XY)]}, "hitboxes?": {"*": [("null", RECT)]},
         "root_motion?": ("null", [("null", "num[4]")]), "directions?": ["any"]}
PIVOT = ("null", "num[2]")
# Animation metadata by its schema. An atlas carries none.
SHEETS = {
    "artpipe.flipbook.v1": {"image": "str", "atlas_size": "int[2]", "uvs": ["num[4]", 1], "pivot?": "num[2]", "pivots?": ["num[2]"],
                            "name?": "str", "timeline?": {"durations_ms": ["num", 1]}, "events?": EVENTS, "pages?": [{"size": "int[2]"}],
                            "page_indices?": ["int"], "source_sizes?": ["num[2]"], "source_offsets?": ["num[2]"]},
    "artpipe.dirsprite.v1": {"atlas?": "str", "durations_ms?": ["int"], "events?": EVENTS, "frameTags?": TAGS,
                             "root_motion?": [("null", "num[4]")], "directions?": [{"index?": "int", "angle?": "num"}],
                             "clips?": [{"count?": "int", "durations_ms?": ["int"], "root_motion?": ["any"], "events?": EVENTS,
                                         "directions?": [{"index?": "int", "offset?": "int", "sockets?": "any"}]}]},
    "artpipe.animexport.v1": {"image": "str", "size": "int[2]", "frames": [{"rect": "num[4]", "pivot?": "num[2]"}, 1], "frameTags?": ("null", TAGS),
                              "clips?": [{"name": "str", "vector?": ["num", 2], "keys": [{"frame": "int", "duration_ms": "num", "events?": [("str", {"tag": "str"})],
                                                                   "root_motion?": "num[4]", "sockets?": {"*": "any"}}]}],
                              **{k: v for k, v in MARKS.items() if k != "frameTags?"}},
    "artpipe.animmeta.v1": {"image": "str", "size": "int[2]", "timeline": {"durations_ms": ["int", 1]}, **MARKS,
                            "frames": [{"rect": "num[4]", "pivot?": PIVOT, "source_size?": "num[2]", "offset?": "num[2]"}, 1]},
    "artpipe.25d.v1": {"pages": [{"image": "str", "size": "int[2]"}, 1], "pivot?": PIVOT,
                       "frames": [{"page": "int", "rect": "num[4]", "pivot?": PIVOT, "source_size?": "num[2]", "offset?": "num[2]"}, 1],
                       "clips?": [{"name": "str", "keys": [{"frame": "int"}]}]},
    None: {"frames": [{"frame": RECT, "pivot?": XY, "duration?": "num", "sourceSize?": {"w": "num", "h": "num"}, "sourceOffset?": XY}, 1],
           "meta": {"image": "str", "size": {"w": "int", "h": "int"}, "padding?": "int"},
           **{k: v for k, v in MARKS.items() if k != "root_motion?"}},
}
RECORD = ("null", {}, ["none"])                                 # an empty list stands for no record
HISTORY = ("null", ["any"], {})
SHAPES = {
    "elements": {"schema": "str", **CANVAS, "elements": [ROW]},
    "segment": {"schema": "str", "size": "int[2]", "parts": [SEG_ROW]},
    "tree": {"parts": [TREE_ROW]},
    "part_tree": {"schema": "str", **CANVAS, "figure": "str",
                  "parts": [{**TREE_ROW, "parent": NAME, "joint": ("null", XY), "box": "num[4]", "area": "num"}, 1]},
    "layerset": {"schema": "str", "canvas": CANVAS,
                 "layers": [{"name": "str", "image": "str", "z": "num", "completed?": FILE, "group?": ["str"], "opacity?": "num",
                             "source?": RECORD, "provenance?": HISTORY}, 1],
                 "profile?": "str", "source?": RECORD, "provenance?": HISTORY},
    "flatlit": {"schema": "str", "canvas": CANVAS, "files": {"source": "str"},
                "layers": [{"name": "str", "group": ["str"], "files": {name: "str" for name in MAPS}}, 1]},
    "relit": {"schema": "str", "canvas": CANVAS, "light": "any",
              "layers": [{"name": "str", "files": {name: "str" for name in ("albedo", "shading", "highlight", "normal", "depth", "residual")}}, 1]},
    "take": {"metadata": {"duration": "num"}, "mouthCues": [TIMED, 1]},
    "timed": [TIMED, 1],
    "times": ({"metadata?": {"duration?": "num"}, "mouthCues": [TIMED, 1]}, [TIMED, 1]),
    "structured": {"cues": [TIMED, 1]},
    "words": [{"text?": "any"}, 1],
    "cues": [{**TIMED, "text": "str"}, 1],
    "alignment": {"tokens": [{"text?": "any", "start?": ("num", "null", "text"), "end?": ("num", "null", "text")}]},
    "cloth": {"vertices": ["num[3]", 3], "triangles": ["int[3]", 1]},
    "guides": [[[("num", "bool", "text"), 3], 2], 1],         # NumPy turns numbers in text into numbers
    "geometry": {"*": {}},
    "secmotion": {"count?": "int", "fps?": "num", "loop?": "any", "warmup_cycles?": "int", "substeps?": "int",
                  "canvas_size?": "num[2]",
                  "bones?": [{"name": "str", "parent?": NAME, "angle?": "num", "length?": "num", "keys?": ("null", KEYS)}],
                  "ik_chains?": ("null", [{"name": "str", "upper": "str", "lower": "str", "target_keys": [{"frame": "num", **XY}, 1]}]),
                  "foot_locks?": ("null", [{"chain": "str", "ground_y": "num", "lock_frames": ["int[2]", 1]}]),
                  "springs?": ("null", [{"name": "str", "links": "int", "parent": "str"}]),
                  "settling?": ("null", [{"bone": "str", "channel?": "str"}])},
    "views": {"schema": "str", "camera": {"type": "str"}, "size": "int[2]", "durations_ms": ["num", 1]},
    "layout": {"layers": [("str", {"image?": ("str", "int"), "input?": "str", "name?": NAME}), 1], "size?": ("null", "int[2]")},
    "portraits": {"size": "int[2]", "edits": ["any"]},
    "look": {"schema": "str", "model": "str", "style": "text", "palette": ["str"], "references": ["str"], "sha256": {"*": "str"},
             "loras": ["any"], "seed_policy": "str", "look_hash": "str"},
    "review": {"takes": {"*": {"input": ("text", "num", "bool", "null")}}},
    "script": {"speakers?": ("null", {"*": {}}), "lines": [{"text": "str"}, 1], "placeholder_values?": {"*": "any"}},
    "dataset": {"splits": {"train": {"index": "str"}}},
    "refset": {"schema": "str", "images": [{"name": "str", "consistency?": NAME, "camera": {"framing": "str"}}, 1], "consistency": {},
               "facts": {}, "defaults": {}},
    "style": {"schema": "str", "name": "str", "engine": "str", "facts": "str", "loras?": [{"file": "str", "weight": "num"}],
              "proportions?": ("null", {})},
    "brief": {"schema": "str", "references?": {"*": {"views?": ("null", {})}}, "roles?": [{}]},
    "marks": {**{field: ("null", shape) for field, shape in MARKS.items()}, "root_motion?": MARKS["root_motion?"]},
    "pixel atlas": {"frames": [{"frame": RECT, "rotated": "any", "trimmed": "any"}, 1], "meta": {"columns": "int"}},
}


def need(condition, text):
    if not condition:
        raise ValueError(text)


def load(path, name):
    try:
        text = Path(path).read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{name} is not UTF-8 text (byte {exc.start})") from exc
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        what = "is empty" if not text.strip() else f"is not valid JSON: {exc.msg} at line {exc.lineno}, column {exc.colno}"
        raise ValueError(f"{name} {what}") from exc
    except RecursionError as exc:
        raise ValueError(f"{name} is nested too deeply for JSON") from exc


def _tree(doc, step):
    names = {row["name"] for row in doc["parts"]}
    for i, row in enumerate(doc["parts"]):
        need(row.get("parent") is None or row["parent"] in names, f"parts[{i}].parent names {row.get('parent')!r}, expected null or one of "
             f"{', '.join(map(str, names))}")


def _times(doc, step):
    at = next((key for key in ("mouthCues", "cues") if isinstance(doc, dict) and key in doc), "")
    rows = doc[at] if at else doc
    for i, row in enumerate(rows):
        need(row["start"] >= 0, f"{at}[{i}].start must not be negative, found {row['start']}")
        need(row["start"] < row["end"] or step["kind"] == "voicefx" and row["start"] == row["end"],
             f"{at}[{i}] must end after it starts, found start {row['start']} and end {row['end']}")
        need(step["kind"] != "faceanim" or isinstance(row.get("value", row.get("text")), str), f"{at}[{i}] needs value (a mouth shape) or text")


def _faces(doc, step):
    count = len(doc["vertices"])
    for i, row in enumerate(doc["triangles"]):
        need(all(0 <= v < count for v in row), f"triangles[{i}] is {row}, expected vertex numbers from 0 to {count - 1}")


def _canvas(doc, path):
    import contract
    size = doc["canvas"]["width"], doc["canvas"]["height"]
    for name in dict.fromkeys(row["files"][field] for row in doc["layers"] for field in MAPS if field in row["files"]):
        found = contract._image_header(path.parent / name)
        need(found in (None, size), f"canvas is {size[0]} x {size[1]}, but {name} is {found and found[0]} x {found and found[1]}")


def _rig(doc, step):
    from capabilities.secmotion import plan
    need(doc.get("bones") or step.get("bones"), "bones must be a list of at least 1")
    doc = {k: v for k, v in doc.items() if v is not None and k not in ("loop", "canvas_size")}
    plan.validate({**doc, **{k: v for k, v in step.items() if v is not None and k != "input"}})


def _sheet(doc, step):
    """Atlas, flipbook, dirsprite, animexport, animmeta or 25d metadata: the shape its schema has, and frames that exist."""
    schema = doc.get("schema") if doc.get("schema") in SHEETS else None
    if schema is None and "frames" not in doc and ("atlas" in doc or "directions" in doc):
        need(step["kind"] == "tpjson", "the file needs schema artpipe.dirsprite.v1")
        schema = "artpipe.dirsprite.v1"
    shapes.check(doc, SHEETS[schema], "", extra=True)
    if step["kind"] == "animmeta" and schema is None:
        for i, row in enumerate(doc["frames"]):
            need("duration" in row, f"frames[{i}] needs duration in milliseconds, found {shapes.found(row)}")
    if schema in ("artpipe.animexport.v1", "artpipe.25d.v1"):
        count = len(doc["frames"])
        for i, clip in enumerate(doc.get("clips", ())):
            for j, key in enumerate(clip["keys"]):
                need(0 <= key["frame"] < count, f"clips[{i}].keys[{j}].frame is {key['frame']}, expected 0 to {count - 1}")


def _script(doc, step):
    from capabilities.dialoguebank import plan
    plan.validate_bank_spec(*plan.bank_inputs(step, doc))


# (kind, input): the only schema its reader takes (None: several, or none asked), the shape of the usual file, a further rule.
LAYERS = ("keypoints", "layerclean", "layerexport", "layerfill", "layershadow", "layerwork", "light_split", "livesplash")
FILES = {
    **{key: (("artpipe.layerelements", "artpipe.segment"), "elements", None) for key in (
        ("turn3d", "parts"), ("cutoutrig", "part_elements"), ("partsplit", "elements"), ("layeredge", "elements"),
        ("layerorder", "elements"), ("layerfind", "within"), ("layershadow", "elements"))},
    **{(kind, "layerset"): ("artpipe.layerset", "layerset", None) for kind in LAYERS},
    ("cutoutrig", "part_tree"): (None, "part_tree", _tree),
    ("turn3d", "bundle"): ("artpipe.flatlit", "flatlit", None), ("relight", "input"): (("artpipe.flatlit", "artpipe.layerset"), "lit", None),
    ("faceanim", "cues"): (None, "times", _times), ("voicefx", "cues"): (None, "timed", _times), ("voicefx", "mouth"): (None, "take", _times),
    ("accessibility", "captions"): (None, "cues", _times), ("lipsync", "cues"): (None, "cues", None), ("subtitles", "input"): (None, "captions", _times),
    ("transcriptalign", "cues"): (None, "words", None), ("voicefill", "alignment"): (None, "alignment", None),
    ("clothbake", "mesh"): (None, "cloth", _faces), ("haircards", "input"): (None, "guides", None), ("meshparts", "geometry"): (None, "geometry", None),
    ("secmotion", "input"): (None, "secmotion", _rig), ("pixelanim", "views"): ("artpipe.dirsprite", "views", None),
    ("pixelanim", "atlas"): (None, "pixel atlas", None), ("animmeta", "metadata"): (None, "marks", None),
    **{key: (None, None, _sheet) for key in (
        ("animmeta", "input"), ("animmeta", "target"), ("animexport", "input"), ("tpjson", "input"), ("pairedanim", "a"), ("pairedanim", "b"),
        ("transition", "clips"), ("sockettrack", "input"))},
    ("compose", "input"): (None, "layout", None), ("layers", "input"): (None, "layout", None), ("portraitset", "base"): (None, "portraits", None),
    ("portraitset", "look"): ("artpipe.look", "look", None), ("lookreview", "look"): ("artpipe.look", "look", None),
    ("lookreview", "qa"): (None, "review", None), ("edit", "review"): (None, "review", None),
    ("dialoguebank", "script"): (None, "script", _script), ("loratrain", "dataset"): (None, "dataset", None),
    ("refset", "spec"): ("artpipe.refset", "refset", None), ("refset", "style_file"): ("artpipe.refstyle", "style", None),
    ("refset", "brief"): ("artpipe.character_brief", "brief", None),
}


def own(step, local):
    """(input, name, path) of the caller's own files of a step, as far as its paths can be read."""
    import contract
    import registry
    try:
        for owner, field, role in (registry.inputs(step) if step["kind"] in registry.PLUGINS else ((o, f, f) for o, f in contract.paths(step))):
            name = owner[field]
            if isinstance(name, str) and name.strip() and not name.startswith(("@", "$")):
                path = Path(local(name))
                if path.is_dir() and (path / "flatlit.json").is_file():
                    name, path = f"{name}/flatlit.json", path / "flatlit.json"
                if path.is_file():
                    yield role, name, path
    except Exception:           # the step's own check names a path that is none
        return


def _named(step, role, doc):
    """(place, file) that the reader opens beside the document in any case."""
    kind, schema = step["kind"], str(doc.get("schema"))
    if (kind, role) == ("loratrain", "dataset"):
        yield "splits.train.index", doc["splits"]["train"]["index"]
    elif (FILES[kind, role][1]) == "elements":
        if schema.startswith("artpipe.segment"):
            yield from ((f"parts[{i}].mask", row["mask"]) for i, row in enumerate(doc["parts"])
                        if row.get("found") and row.get("mask"))
        else:
            yield from ((f"elements[{i}].{f}", row[f]) for i, row in enumerate(doc["elements"])
                        for f in ("mask", "alpha") if row.get(f))
    elif schema.startswith("artpipe.layerset"):
        yield from ((f"layers[{i}].{f}", row[f]) for i, row in enumerate(doc["layers"]) for f in ("image", "completed") if row.get(f))
    elif schema.startswith("artpipe.flatlit"):
        if kind == "turn3d":
            yield "files.source", doc["files"]["source"]
        # turn3d reads its maps by name, relight opens every file of every layer
        yield from ((f"layers[{i}].files.{f}", leaf) for i, row in enumerate(doc["layers"]) for f, leaf in row["files"].items()
                    if leaf and (kind == "relight" or f in MAPS))
    elif FILES[kind, role][2] is _sheet and kind != "tpjson" and "image" not in step:
        image = doc["meta"].get("image") if "meta" in doc else doc.get("image")
        if isinstance(image, str):
            yield "image", image


def refuse(step, local):
    """Raise ValueError for a file of the caller that no reader can use."""
    for role, name, path in own(step, local):
        if path.suffix.lower() != ".json" or path.stat().st_size > LIMIT:
            continue
        label = f"{role} file {name}"
        doc, (wanted, *_) = load(path, label), FILES.get((step["kind"], role), (None,))
        if not isinstance(doc, dict) or (step["kind"], role) not in FILES:
            continue
        kinds, schema = (wanted,) if isinstance(wanted, str) else wanted, doc.get("schema")
        if kinds and isinstance(schema, str) and schema.startswith("artpipe.") and not schema.startswith(
                tuple(kind + mark for kind in kinds for mark in ("/", ".v"))):
            raise ValueError(f"{label} is another kind of record: schema must be {' or '.join(kinds)}, found {schema}")
        try:
            files = [(at, leaf) for at, leaf in _named(step, role, doc) if isinstance(leaf, str)]
        except (KeyError, TypeError, AttributeError, IndexError):
            continue            # a doubt, no certainty
        for at, leaf in files:
            need((path.parent / leaf).is_file(), f"{label}: {at} names {leaf}, which does not lie beside the file")


def _doubt(step, role, path):
    if path.suffix.lower() == ".bvh":
        heads = [line.split()[0].upper() for line in path.read_text(encoding="utf-8", errors="replace").splitlines() if line.strip()]
        need(heads and heads[0] == "HIERARCHY" and "MOTION" in heads, "a BVH file starts with HIERARCHY and has a MOTION part")
    if path.suffix.lower() in (".srt", ".vtt"):
        text = path.read_text(encoding="utf-8-sig")
        need(path.suffix.lower() == ".srt" or text.startswith("WEBVTT"), "a VTT file starts with WEBVTT")
        need("-->" in text or text.startswith("WEBVTT"), "no cue line such as 00:00:01,000 --> 00:00:02,000")
    if path.suffix.lower() != ".json" or (step["kind"], role) not in FILES:
        return
    _, shape, rule = FILES[step["kind"], role]
    doc = load(path, "the file")
    if shape == "captions":
        shape = "structured" if isinstance(doc, dict) and (step.get("structured") or step.get("format") == "ttml") else "cues"
    elif shape == "elements" and str(doc.get("schema")).startswith("artpipe.segment"):
        shape = "segment"
    elif shape == "lit":
        shape = "relit" if str(doc.get("schema")).startswith("artpipe.flatlit") else "layerset"
    elif shape == "layout" and step["kind"] == "compose" and step.get("layers") is not None:
        return                  # the step's own layers replace those of the file
    if shape:
        shapes.check(doc, SHAPES[shape], "", extra=True)
    if rule:
        rule(doc, step)
    if shape in ("flatlit", "relit"):
        _canvas(doc, path)
    if (step["kind"], role) == ("turn3d", "parts") and (tree := path.with_name("tree.json")).is_file():
        shapes.check(load(tree, "tree.json beside it"), SHAPES["tree"], "tree.json beside it", extra=True)


def absent(path, said=None):
    """The error for a file that is not there, with the files beside it that the caller may have meant."""
    path, said = Path(path), Path(said or path)
    if not path.parent.is_dir():
        return FileNotFoundError(f"missing {said.as_posix()}. The folder {said.parent.as_posix()} does not exist")
    beside = sorted(p.name for p in path.parent.iterdir() if p.is_file() and p.suffix.lower() == path.suffix.lower())
    def alike(name):
        a, b = path.stem.lower(), Path(name).stem.lower()
        return 1 if a.startswith(b) or b.startswith(a) else difflib.SequenceMatcher(None, a, b).ratio()

    near = sorted((name for name in beside if alike(name) >= .6), key=alike, reverse=True)[:3]
    if not near:
        return FileNotFoundError(f"missing {said.as_posix()}")
    problem = FileNotFoundError(f"missing {said.as_posix()}. The same folder holds {', '.join(near)}. "
                                "Ask before substituting another file.")
    problem.valid = [(said.parent / name).as_posix() for name in near]
    return problem


def doubts(step, local, limit=math.inf):
    """What looks wrong in the caller's files of a step, one sentence each."""
    for role, name, path in own(step, local):
        try:
            if path.stat().st_size <= limit:
                _doubt(step, role, path)
        except UnicodeDecodeError as exc:
            yield f"{role} file {name} is not UTF-8 text (byte {exc.start})"
        except KeyError as exc:
            yield f"{role} file {name} needs {exc}"
        except ValueError as exc:
            yield f"{role} file {name}: {exc}"
        except (TypeError, AttributeError, IndexError, OSError):
            continue            # nothing to say about it


def notes(steps, local):
    """For plan and doctor."""
    return [f"{step['id']}: this probably fails in the run: {text}" for step in steps for text in doubts(step, local, LIMIT)]


def explain(step, local, error):
    """The words of an error, led by what looks wrong in the caller's files of this step."""
    said = [text for text in doubts(step, local) if text not in str(error)]
    if "UTF-8 BOM" in str(error):       # some readers take the mark, so it is no doubt before
        said += [f"{role} file {name} starts with a byte order mark; save it as UTF-8 without BOM"
                 for role, name, path in own(step, local) if path.read_bytes().startswith(b"\xef\xbb\xbf")]
    return f"{'. '.join(said)} (the step says: {error})" if said else str(error)
