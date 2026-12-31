"""The engine-neutral 25d.json contract. Schema inspection and validation need only stdlib."""
import math
import re
import struct
import zlib
from pathlib import Path

VERSION = "artpipe.25d.v1"


def obj(required, **optional):
    return {"type": "object", "required": list(required), "properties": {**required, **optional},
            "additionalProperties": False}


def array(items, minimum=0, length=None):
    result = {"type": "array", "items": items, "minItems": minimum}
    if length:
        result.update(minItems=length, maxItems=length)
    return result


def choices(*items):
    return {"enum": list(items)}


def mapping(item):
    return {"type": "object", "additionalProperties": item, "propertyNames": {"pattern": "^[a-z][a-z0-9_-]*$"}}


TEXT = {"type": "string", "minLength": 1}
SHA = {"type": "string", "pattern": "^[0-9a-f]{64}$"}
INDEX = {"type": "integer", "minimum": 0}
POSITIVE = {"type": "integer", "minimum": 1}
NUMBER = {"type": "number"}
BOOL = {"type": "boolean"}
SIZE = array(POSITIVE, length=2)
PIVOT = array({"type": "number", "minimum": 0, "maximum": 1}, length=2)
FILE = {"type": "string", "pattern": r"^(?!.*(?:^|/)\.{1,2}(?:/|$))(?!/)(?!.*//)[^:\\\x00-\x1f]+(?<!/)$"}
MAP = obj({"path": FILE, "color_space": choices("srgb", "linear")},
          space=choices("view", "tangent", "world"), y=choices("up", "down"),
          encoding=choices("linear", "inverse", "relative"), near=choices(0, 1))
PAGE = obj({"image": FILE, "size": SIZE, "alpha": choices("opaque", "straight", "premultiplied"),
            "maps": mapping(MAP)}, role=choices("color", "albedo"))
FRAME = obj({"page": INDEX, "rect": array(INDEX, length=4)}, pivot=PIVOT, source_size=SIZE,
            offset=array(INDEX, length=2), rotated=BOOL)
DIRECTION = obj({"id": TEXT, "vector": array(NUMBER, length=3)})
KEY = obj({"frame": INDEX, "duration_ms": POSITIVE}, events=array(TEXT), root_motion=array(NUMBER, length=4))
CLIP = obj({"name": TEXT, "direction": {**TEXT, "type": ["string", "null"]},
            "loop": BOOL, "keys": array(KEY, 1)}, mirror_x=BOOL)
SOCKET = {**obj({"x": NUMBER, "y": NUMBER}, angle=NUMBER, visible=BOOL), "type": ["object", "null"]}
COMMERCIAL = choices("yes", "no", "conditional", "unknown")
MODEL = obj({"id": TEXT, "source": TEXT, "license": TEXT, "sha256": SHA,
             "commercial_use": COMMERCIAL}, parents=array(TEXT), path=FILE, bytes=POSITIVE,
            verification=choices("verified", "observed"), commercial_outputs=COMMERCIAL, license_source=TEXT)
PROVENANCE = obj({"kind": TEXT, "seed": {**INDEX, "maximum": 2**63 - 1}, "code_sha256": SHA,
                  "inputs": array(obj({"role": TEXT, "sha256": SHA})), "models": array(MODEL)})
SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    **obj({"schema": choices(VERSION), "pages": array(PAGE, 1), "frames": array(FRAME, 1),
           "directions": array(DIRECTION), "clips": array(CLIP), "pivot": {**PIVOT, "type": ["array", "null"]},
           "pixels_per_unit": {"type": ["number", "null"], "exclusiveMinimum": 0}, "provenance": PROVENANCE},
          fps={"type": "number", "exclusiveMinimum": 0},
          sockets={"type": "object", "additionalProperties": array(SOCKET)},
          palette=array({"type": "string", "pattern": "^#[0-9a-fA-F]{6}$"}),
          attachments=mapping(FILE), billboard=choices("fixed", "vertical", "full"),
          sort=NUMBER, shadow=choices("off", "cast", "receive", "both"),
          alpha_cutoff={"type": "number", "minimum": 0, "maximum": 1}, blend=TEXT),
}


def _shape(value, spec, path):
    """Evaluate the small subset of JSON Schema used above. Never coerce strings or booleans."""
    if "enum" in spec:
        if not any(type(value) is type(v) and value == v for v in spec["enum"]):
            raise ValueError(f"{path} must be one of {spec['enum']}")
        return
    allowed = spec["type"]
    if isinstance(allowed, str):
        allowed = [allowed]
    kind = {str: "string", bool: "boolean", float: "number", int: "integer", type(None): "null",
            list: "array", dict: "object"}.get(type(value))
    if kind not in allowed and not (kind == "integer" and "number" in allowed):
        raise ValueError(f"{path} must be {spec['type']}")
    if kind == "object":
        for key in spec.get("required", []):
            if key not in value:
                raise ValueError(f"{path} missing {key}")
        for key, item in value.items():
            child = spec.get("properties", {}).get(key, spec["additionalProperties"])
            if not child or not re.fullmatch(spec.get("propertyNames", {}).get("pattern", ".+"), key):
                raise ValueError(f"Unexpected {path}.{key}")
            _shape(item, child, f"{path}.{key}")
    elif kind == "array":
        if not spec["minItems"] <= len(value) <= spec.get("maxItems", len(value)):
            raise ValueError(f"Invalid length for {path}")
        for i, item in enumerate(value):
            _shape(item, spec["items"], f"{path}[{i}]")
    elif kind == "string":
        if (not value.strip() or ("pattern" in spec and not re.fullmatch(spec["pattern"], value))):
            raise ValueError(f"Invalid {path}")
    elif kind in ("number", "integer"):
        if (not math.isfinite(value) or not spec.get("minimum", -math.inf) <= value <= spec.get("maximum", math.inf)
                or value <= spec.get("exclusiveMinimum", -math.inf)):
            raise ValueError(f"Invalid {path}")


def _png(stream, name, size):
    header = stream.read(33)
    if (len(header) != 33 or not header.startswith(b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR")
            or zlib.crc32(header[12:29]) != int.from_bytes(header[29:33], "big")
            or list(struct.unpack_from(">II", header, 16)) != size):
        raise ValueError(f"Expected a registered {size} PNG at {name}")
    # Verify the package offline without loading Pillow or expanding untrusted pixel buffers.
    pixels = False
    while True:
        chunk = stream.read(8)
        if len(chunk) != 8:
            break
        length, tag = struct.unpack(">I4s", chunk)
        crc = zlib.crc32(tag)
        remaining = length
        while remaining:
            block = stream.read(min(remaining, 1 << 20))
            if not block:
                raise ValueError(f"Truncated PNG at {name}")
            crc = zlib.crc32(block, crc)
            remaining -= len(block)
        if stream.read(4) != struct.pack(">I", crc):
            break
        if tag == b"IDAT" and length:
            pixels = True
        if tag == b"IEND":
            if pixels and not length and not stream.read(1):
                return
            break
    raise ValueError(f"Corrupt PNG at {name}")


def _file(folder, name, size=None):
    if folder is None:
        return
    path = Path(folder) / name
    if path.resolve() != path or not path.is_file() or not path.stat().st_size:
        raise ValueError(f"Missing or unsafe asset file {name}")
    if size is not None:
        with path.open("rb") as source:
            _png(source, name, size)


def validate_chain(components):
    """Parents are component IDs within the snapshot, independent of the live registry."""
    index, done, pending = {}, set(), set()
    for component in components:
        name = component["id"]
        if name in index:
            raise ValueError(f"Duplicate model component {name}")
        index[name] = component

    def visit(name):
        if name in done:
            return
        if name in pending:
            raise ValueError(f"Model license cycle at {name}")
        if name not in index:
            raise ValueError(f"Unknown model parent {name}")
        pending.add(name)
        for parent in index[name].get("parents", ()):
            visit(parent)
        pending.remove(name)
        done.add(name)

    for name in index:
        visit(name)


def validate(record, folder=None):
    """Validate the record, optionally checking its on-disk package. Return all referenced paths."""
    _shape(record, SCHEMA, "25d")
    validate_chain(record["provenance"]["models"])
    folder = Path(folder).resolve() if folder is not None else None
    files = set(record.get("attachments", {}).values())
    for path in files:
        _file(folder, path)
    pages = record["pages"]
    for page in pages:
        _file(folder, page["image"], page["size"])
        files.add(page["image"])
        for role, data in page["maps"].items():
            if role == "depth" and not {"encoding", "near"} <= data.keys():
                raise ValueError("Depth requires encoding and near")
            if role == "normal" and not {"space", "y"} <= data.keys():
                raise ValueError("Normal requires space and y")
            if role in ("normal", "depth", "alpha", "orm", "ao") and data["color_space"] != "linear":
                raise ValueError(f"{role} must use linear data")
            _file(folder, data["path"], page["size"])
            files.add(data["path"])
    for i, frame in enumerate(record["frames"]):
        if frame["page"] >= len(pages):
            raise ValueError(f"Unknown page in frame {i}")
        width, height = pages[frame["page"]]["size"]
        x, y, w, h = frame["rect"]
        if not w or not h or x+w > width or y+h > height:
            raise ValueError(f"Invalid rect in frame {i}")
        if frame.get("rotated"):
            w, h = h, w
        sw, sh = frame.get("source_size", (w, h))
        ox, oy = frame.get("offset", (0, 0))
        if ox+w > sw or oy+h > sh:
            raise ValueError(f"Trimmed frame {i} exceeds source_size")
    if any(len(track) != len(record["frames"]) for track in record.get("sockets", {}).values()):
        raise ValueError("Expected one socket sample per frame")
    directions = {None}
    for row in record["directions"]:
        if row["id"] in directions or not math.isclose(math.hypot(*row["vector"]), 1, abs_tol=1e-5):
            raise ValueError("Directions need unique IDs and unit vectors")
        directions.add(row["id"])
    seen = set()
    for clip in record["clips"]:
        pair = clip["name"], clip["direction"]
        if pair in seen or pair[1] not in directions:
            raise ValueError(f"Duplicate clip or unknown direction {pair}")
        seen.add(pair)
        if any(key["frame"] >= len(record["frames"]) for key in clip["keys"]):
            raise ValueError(f"Unknown frame in {pair}")
    return files
