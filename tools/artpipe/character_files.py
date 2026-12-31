"""Versioned character handoffs. Paths are relative to the supplied project root.

read(path, root=...) lifts legacy records without writing or inventing evidence.
check(doc, path, root=..., views=..., body=...) returns actionable sentences.
write(path, doc, ...) checks and publishes a new manifest without replacing one.
Yaw is in degrees, with 0 front, 90 anatomical left and 270 anatomical right.
View measurements are pixels except scale (pixels/metre) and elevation (degrees).
Layers have one state before removal and one after each garment, in outer-to-inner
order. The seen and rebuilt masks align with each piece; an unknown mask is separate.
The body pins file digests, calibrated cameras, joints and both public model files.
Clothes pin a body version, then give each garment a mesh, sewn names and texture files.
"""
import hashlib
import json
import math
from pathlib import Path
import re
import tempfile

from paths import contained, publish_new

KINDS = {"views", "layers", "body", "clothes"}
VERSION = re.compile(r"v[1-9][0-9]*")
VIEW_NAME = re.compile(r"view_([0-9]{3})(?:\.[^.]+)?")
PUBLIC_BLOCK_ARRAYS = {"points", "faces", "weights", "joints", "joint_places", "parents", "block_from", "part", "parts"}


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _load(path):
    try:
        with path.open(encoding="utf-8") as stream:
            result = json.load(stream)
        if not isinstance(result, dict):
            raise ValueError("the document is not an object")
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot read {path} as a JSON object, so supply a readable manifest.") from exc
    return result


def _side(angle):
    angle %= 360
    return "front" if angle == 0 else "back" if angle == 180 else "left" if angle < 180 else "right"


def _relative(path, root):
    return path.absolute().relative_to(root).as_posix()


def _legacy_views(path, root, old):
    camera_file = path.with_name("camera.json")
    cameras = _load(camera_file).get("views", {}) if camera_file.is_file() else {}
    views = []
    for row in old["views"]:
        angle = row["angle"]
        file = path.parent / row["file"]
        camera = cameras.get(str(angle), {})
        mirrored = old.get("mirrored", {}).get(str(angle))
        item = {**row, "file": _relative(file, root), "side": _side(angle),
                "size": row.get("size", old.get("size")), "ground": row.get("ground"),
                "axis": row.get("axis_column"), "scale": row.get("scale", camera.get("pixels_per_metre_at_ground")),
                "height": None, "digest": row.get("digest"), "exclude": row.get("exclude", []),
                "mended": [repair["what"] for repair in old.get("repairs", []) if angle in repair.get("angles", [])],
                "invented": []}
        if row.get("box"):
            _, top, _, bottom = row["box"]
            item["height"] = bottom - top
            if item["ground"] is None:
                item["ground"] = bottom
        if mirrored is True or row.get("copy_of") is not None:
            part = row.get("copy_part") or "*"
            part = "*" if part == "whole" or mirrored is True else part
            item["exclude"] = list(dict.fromkeys([*item["exclude"], part]))
            item["invented"].append("Copied from the other side")
        if isinstance(mirrored, str):
            item["exclude_mask"] = _relative(path.parent / mirrored, root)
            item["invented"].append("Mirrored where marked in the exclusion mask")
        views.append(item)
    return {"figure": old["figure"], "views": views, "legacy_notes": {
        key: value for key, value in old.items() if key not in ("figure", "views")}}


def _joints(arrays):
    return [{"name": str(name), "position": xyz.tolist(), "parent": int(parent) if parent >= 0 else None}
            for name, xyz, parent in zip(arrays["joints"], arrays["joint_places"], arrays["parents"], strict=True)]


def _legacy_body(path, root, old):
    import numpy as np

    version = path.parent
    npz = version / "body.npz"
    camera = version / "camera.json"
    camera_data = _load(camera) if camera.is_file() else {}
    joints = []
    dummy = None
    if npz.is_file():
        with np.load(npz, allow_pickle=False) as arrays:
            joints = _joints(arrays)
            if "block_from" in arrays:
                dummy = "block"
            elif "dummy" in arrays:
                dummy = "full"
    figure = version.parents[1]
    takeoff = figure / "takeoff/takeoff.json"
    layers = _legacy_layers(takeoff, root, _load(takeoff)) if takeoff.is_file() else None
    states = {(row["angle"], garment): file for row in layers["views"]
              for garment, file in zip(layers["garments"], row["states"][1:]) if file} if layers else {}
    evidence = []
    for name, recorded in old.get("inputs", {}).items():
        match = VIEW_NAME.fullmatch(Path(name).name)
        if not match:
            raise ValueError("a legacy fit input has no recorded angle")
        angle = int(match[1])
        dressed = _relative(figure / name, root)
        row = {"angle": angle, "after": None, "file": dressed, "digest": recorded}
        if not (root / dressed).is_file() or not digest(root / dressed).startswith(recorded):
            # A legacy worker sometimes saved a take-off digest under the dressed filename.
            # Only recover its identity when the recorded bytes match one state at that angle.
            matching = [(garment, file) for (yaw, garment), file in states.items()
                        if yaw == angle and (root / file).is_file() and digest(root / file).startswith(recorded)]
            if len(matching) == 1:
                row["after"], row["file"] = matching[0]
        evidence.append(row)
    return {"figure": old.get("figure"), "version": old.get("version", version.name),
            "cameras": [{"angle": float(angle), **camera}
                        for angle, camera in camera_data.get("views", {}).items()],
            "camera_setup": {key: value for key, value in camera_data.items() if key != "views"},
            "joints": joints, "fitted_views": evidence,
            "dummy": dummy, "npz": _relative(npz, root), "glb": _relative(version / "body.glb", root),
            "assumed": {key: old[key] for key in ("parts_known_from", "assumed_room_mm", "estimated") if key in old}}


def _legacy_layers(path, root, old):
    def local(name):
        return _relative(path.parent / name, root)

    if path.name == "takeoff.json":
        layouts = (
            (["jacket", "belt", "trousers"], "without_jacket", "without_jacket_belt", "trousers"),
            (["shawl", "apron", "dress"], "without_shawl", "without_shawl_apron", "skirt"),
        )
        figure = path.parent.parent.name
        garments, first, second, cut = next(layout for layout in layouts
                                            if (path.parent / layout[-1]).is_dir())
        angles = old["angles"]
        views = [{"angle": float(angle), "states": [_relative(path.parent.parent / f"view_{angle}.png", root), local(f"{first}_{angle}.png"),
                                                    local(f"{second}_{angle}.png"), None],
                  "pieces": {garments[-1]: {"picture": local(f"{cut}/{angle}.png"),
                                           "rebuilt": local(f"unseen/{angle}.png")}}} for angle in angles]
        return {"figure": figure, "garments": garments, "views": views, "legacy_notes": old}
    # The B handoffs contain per-angle files copied from an old absolute export path.
    # Rebase only these known fields to the adjacent copies. Unknown is not rebuilt.
    def piece(row):
        result = {}
        for dest, source in (("picture", "final"), ("seen", "map"), ("unknown", "unknown_mask")):
            if row.get(source):
                result[dest] = local(Path(row[source]).name)
        return result

    names = {row["garment"]: row for row in old["garments"] if row.get("taken_off_in", 0) and row.get("final")}
    ordered = sorted(names, key=lambda key: names[key]["taken_off_in"])
    identity, _, angle = path.parent.name.partition("-")
    return {"figure": identity, "garments": ordered, "views": [{"angle": float(angle or 0), "states": [],
            "pieces": {name: piece(row) for name, row in names.items()}}], "legacy_notes": old}


def _legacy_clothes(path, root, old):
    name = old.get("npz")
    mesh = path.parent / (name if isinstance(name, str) and name.endswith(".npz") else path.stem + ".npz")
    return {"figure": old.get("figure"), "body_version": old.get("body"), "garments": [{
        "name": old["garment"], "mesh": _relative(mesh, root),
        "parts": list(old.get("parts", ())), "textures": old.get("textures", {})}], "legacy_notes": old}


def read(path, *, root=None):
    """Load canonical JSON or lift the four known legacy layouts for inspection."""
    path = Path(path).absolute()
    old = _load(path)
    if "schema" in old:
        return old
    if path.name == "views.json":
        kind, adapt, default = "views", _legacy_views, path.parent
    elif path.name in ("takeoff.json", "garments.json"):
        kind, adapt = "layers", _legacy_layers
        default = path.parents[1] if path.name == "takeoff.json" else path.parent
    elif path.name == "params.json":
        kind, adapt, default = "body", _legacy_body, path.parents[2]
    elif "garment" in old:
        kind, adapt, default = "clothes", _legacy_clothes, path.parent
    else:
        raise ValueError(f"{path} has no recognized character file layout, so supply a versioned manifest.")
    try:
        return {"schema": f"artpipe.character_{kind}/1", **adapt(path, Path(root or default).resolve(), old), "_legacy": True}
    except (KeyError, ValueError, TypeError, OSError, AttributeError, StopIteration) as exc:
        raise ValueError(f"{path} has an incomplete legacy {kind} record, so repair its fields or provide a versioned manifest.") from exc


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _camera_key(row):
    angle, elevation = row.get("angle"), row.get("elevation", 0)
    return (angle % 360, elevation) if _number(angle) and _number(elevation) else None


def _vector(value, length):
    return isinstance(value, list) and len(value) == length and all(_number(n) for n in value)


def _names(value):
    return (isinstance(value, list) and all(isinstance(n, str) and n.strip() for n in value)
            and len(set(value)) == len(value))


class _Check:
    def __init__(self, path, root, doc, evidence_root=None):
        self.path = path
        self.root = Path(root).resolve()
        self.doc = doc
        self.evidence_root = Path(evidence_root or root).resolve()
        self.errors = []

    def problem(self, description, action):
        self.errors.append(f"In {self.path}, {description}, so {action}.")

    def rows(self, value, what):
        if isinstance(value, list) and value and all(isinstance(row, dict) for row in value):
            return value
        self.problem(f"{what} must be a nonempty list of objects", f"record each {what} entry")
        return []

    def file(self, name, what, root=None):
        root = root or self.root
        if isinstance(name, str) and name and not Path(name).is_absolute():
            try:
                target = contained(root, name)
                if target.is_file():
                    return target
            except (ValueError, OSError):
                pass
        self.problem(f"{what} {name!r} is missing or outside the project", f"supply its file under {root}")
        return None

    def image(self, name, what, expected=None):
        from PIL import Image

        if target := self.file(name, what):
            try:
                with Image.open(target) as picture:
                    size = list(picture.size)
                if expected is not None and size != expected:
                    self.problem(f"{what} {name!r} has size {size} instead of {expected}", "supply the matching image")
                return target, size
            except (OSError, ValueError):
                self.problem(f"{what} {name!r} cannot be read as an image", "replace it with a readable image")
        return None, None

    def angles(self, rows):
        keys = set()
        for row in rows:
            angle, elevation = row.get("angle"), row.get("elevation", 0)
            if not _number(angle) or not _number(elevation) or abs(elevation) > 90:
                self.problem("a view angle or elevation is invalid", "record yaw in degrees and elevation from -90 to 90")
            elif (key := (angle % 360, elevation)) in keys:
                self.problem(f"yaw {angle} and elevation {elevation} occur twice", "give each camera view its own angles")
            else:
                keys.add(key)

    def views(self):
        rows = self.rows(self.doc.get("views"), "views")
        self.angles(rows)
        for row in rows:
            angle, name = row.get("angle"), row.get("file")
            target, _ = self.image(name, "view picture", row.get("size"))
            if _number(angle):
                source = VIEW_NAME.fullmatch(Path(name).name) if isinstance(name, str) else None
                recorded = row.get("source_angle", int(source[1]) if source else angle)
                if row.get("side") != _side(angle) or not _number(recorded) or recorded % 360 != angle % 360:
                    self.problem(f"view {name!r} does not match yaw {angle} or its anatomical side",
                                 "restore the correct left and right picture labels from the camera record")
            size = row.get("size")
            if not _vector(size, 2) or not all(type(n) is int and n > 0 for n in size):
                self.problem(f"view {name!r} has no valid image size", "record its width and height in pixels")
            else:
                for key, limit, minimum in (("height", size[1], 1), ("ground", size[1], 0), ("axis", size[0], 0)):
                    value = row.get(key)
                    if not _number(value) or not minimum <= value <= limit:
                        self.problem(f"view {name!r} has no valid {key}", f"record {key} in image pixels")
            if not _number(row.get("scale")) or row["scale"] <= 0:
                self.problem(f"view {name!r} has no valid scale", "record its calibrated pixels per metre")
            if not isinstance(row.get("digest"), str) or not re.fullmatch("[0-9a-f]{64}", row["digest"]):
                self.problem(f"view {name!r} has no full SHA-256 digest", "record the digest of the approved picture")
            elif target and digest(target) != row["digest"]:
                self.problem(f"view {name!r} has the wrong digest", "restore the approved picture or approve and record the replacement")
            for key in ("exclude", "mended", "invented"):
                if not _names(row.get(key)):
                    self.problem(f"view {name!r} has an invalid {key} list", "record the affected parts or use an empty list")
            if "exclude_mask" in row:
                self.image(row["exclude_mask"], "measurement exclusion mask", size)

    def layers(self):
        garments = self.doc.get("garments")
        if not _names(garments) or not garments:
            self.problem("garment order is missing or ambiguous", "list each garment once from outside to inside")
            garments = []
        rows = self.rows(self.doc.get("views"), "layer views")
        self.angles(rows)
        for row in rows:
            angle = row.get("angle")
            states = row.get("states")
            if not isinstance(states, list) or len(states) != len(garments) + 1:
                self.problem(f"yaw {angle} has incomplete removal states", "supply the starting picture and one state per removal")
            elif states:
                _, size = self.image(states[0], f"starting state at yaw {angle}")
                for name, garment in zip(states[1:], garments):
                    self.image(name, f"state after removing {garment} at yaw {angle}", size)
            pieces = row.get("pieces")
            for garment in garments:
                piece = pieces.get(garment, {}) if isinstance(pieces, dict) else {}
                piece = piece if isinstance(piece, dict) else {}
                _, size = self.image(piece.get("picture"), f"{garment} piece at yaw {angle}")
                self.image(piece.get("seen"), f"{garment} seen mask at yaw {angle}", size)
                self.image(piece.get("rebuilt"), f"{garment} rebuilt mask at yaw {angle}", size)

    def body(self, views, layers):
        row = self.doc
        if not isinstance(row.get("version"), str) or not VERSION.fullmatch(row["version"]):
            self.problem("the body version is invalid", "name an immutable body version such as v1")
        mode = row.get("dummy")
        if mode not in ("block", "full"):
            self.problem("the dummy type is unrecorded", "declare block or full after reviewing the approved dummy")
        if not isinstance(row.get("assumed"), dict):
            self.problem("body assumptions are missing", "record what was assumed by part")
        joints = self.rows(row.get("joints"), "joints")
        if joints and (not _names([j.get("name") for j in joints]) or any(
                not _vector(j.get("position"), 3) or (j.get("parent") is not None and
                (type(j["parent"]) is not int or not 0 <= j["parent"] < i)) for i, j in enumerate(joints))):
            self.problem("the skeleton has invalid joints or parent indices", "record unique joints and put parents before children")
        cameras = self.rows(row.get("cameras"), "body cameras")
        self.angles(cameras)
        for camera in cameras:
            if not any(_number(value) and value > 0 for value in
                       (camera.get("focal_pixels"), camera.get("pixels_per_metre_at_ground"))):
                self.problem(f"yaw {camera.get('angle')} has no camera calibration",
                             "record its focal length in pixels or its ground scale in pixels per metre")
        camera_angles = {(c["angle"] % 360, c.get("elevation", 0)) for c in cameras
                         if _number(c.get("angle")) and _number(c.get("elevation", 0))}
        fitted = self.rows(row.get("fitted_views"), "fitted pictures")
        if views is None and not row.get("_legacy"):
            self.problem("the approved views were not supplied for the body check", "pass the current views manifest")
        if views is not None and views.get("figure") != row.get("figure"):
            self.problem("the body and approved views name different figures", "select the matching views")
        if layers is not None and layers.get("figure") != row.get("figure"):
            self.problem("the body and layers name different figures", "select the matching layers")
        current = {(_camera_key(v), None): v.get("file") for v in (views or {}).get("views", [])}
        current.update({(_camera_key(v), name): path for v in (layers or {}).get("views", [])
                        for name, path in zip(layers.get("garments", []), v.get("states", [])[1:]) if path})
        declared = set()
        for source in fitted:
            name, recorded, after = source.get("file"), source.get("digest"), source.get("after")
            camera = _camera_key(source)
            if camera is None or "after" not in source or (after is not None and not isinstance(after, str)):
                self.problem(f"fit picture {name!r} has no valid angle or state", "record its camera and the removed garment or null")
                continue
            key = camera, after
            if key in declared:
                self.problem(f"fit picture {name!r} repeats a fitted camera and state", "record each camera and state once")
            declared.add(key)
            if (views is not None or after is not None) and current.get(key) != name:
                self.problem(f"fit picture {name!r} is not the approved picture at yaw {camera[0]} after {after or 'no removal'}",
                             "select the matching view or take-off state and refit")
            target = self.file(name, "fitted view", self.evidence_root)
            size = r"[0-9a-f]{16}(?:[0-9a-f]{48})?" if row.get("_legacy") else r"[0-9a-f]{64}"
            if not isinstance(recorded, str) or not re.fullmatch(size, recorded):
                self.problem(f"fitted view {name!r} has an invalid digest", "record its full SHA-256 at fit time")
            elif target and not digest(target).startswith(recorded):
                self.problem(f"the body was fitted to an older copy of {name!r}", "refit to the current approved picture")
        for camera, _ in [key for key in current if key[1] is None and key[0] is not None]:
            if camera not in camera_angles:
                self.problem(f"yaw {camera[0]} has no fitted camera at elevation {camera[1]}",
                             "record the camera or refit this view")
            if not any(used == camera for used, _ in declared):
                self.problem(f"{current[camera, None]!r} is absent from the fit evidence",
                             "refit with the approved view or state and record its digest")
        npz = self.file(row.get("npz"), "published body array")
        glb = self.file(row.get("glb"), "published body model")
        if mode == "block" and npz and glb:
            self.block(npz, glb)

    def block(self, npz, glb):
        import numpy as np
        from scipy.spatial import cKDTree
        from glbcheck import _parse_glb_container, _read_accessor_array

        try:
            with np.load(npz, allow_pickle=False) as arrays:
                extra = set(arrays.files) - PUBLIC_BLOCK_ARRAYS
                if "block_from" in arrays and arrays["block_from"].shape != ():
                    extra.add("block_from")
                points = arrays["points"]
                if "part" in arrays and (arrays["part"].shape != (len(points),) or arrays["part"].dtype.kind not in "iu"):
                    extra.add("part")
                if "parts" in arrays and (arrays["parts"].ndim != 1 or arrays["parts"].dtype.kind not in "US"):
                    extra.add("parts")
                if extra:
                    self.problem(f"{npz.name} publishes extra block arrays ({', '.join(sorted(extra))})",
                                 "export only the approved block and keep fitted points private")
                    return
            data, buffer, _ = _parse_glb_container(glb)
            meshes = data["meshes"]
            if len(meshes) != 1 or any("targets" in p for mesh in meshes for p in mesh["primitives"]):
                self.problem(f"{glb.name} contains extra meshes or shape targets for the block",
                             "export only the approved block mesh")
                return
            for primitive in meshes[0]["primitives"]:
                vertices = _read_accessor_array(primitive["attributes"]["POSITION"], data["accessors"],
                                                data["bufferViews"], [buffer])
                if vertices is None or not len(vertices) or np.max(cKDTree(points).query(vertices)[0]) > 1e-5:
                    self.problem(f"{glb.name} contains vertices outside the published block points",
                                 "export the GLB directly from the approved block array")
                    return
        except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError):
            self.problem(f"{npz.name} and {glb.name} cannot prove which block points were published",
                         "supply readable block arrays and a matching GLB")

    def clothes(self, body):
        version = self.doc.get("body_version")
        if not isinstance(version, str) or not VERSION.fullmatch(version):
            self.problem("the garment body version is missing or invalid", "record the body version used for fitting")
        if body is None and not self.doc.get("_legacy"):
            self.problem("the approved body was not supplied for the clothes check", "pass the current body manifest")
        if body is not None and (body.get("version") != version or body.get("figure") != self.doc.get("figure")):
            self.problem(f"the garments were made for {self.doc.get('figure')!r} {version} instead of "
                         f"{body.get('figure')!r} {body.get('version')}", "refit the garments to the approved body")
        garments = self.rows(self.doc.get("garments"), "garments")
        if garments and not _names([row.get("name") for row in garments]):
            self.problem("garment names are missing or repeated", "give each garment its own name")
        for row in garments:
            name = row.get("name")
            self.file(row.get("mesh"), f"{name} garment mesh")
            if not _names(row.get("parts")):
                self.problem(f"{name!r} has invalid sewn part names", "list each sewn part once or give an empty list")
            maps = row.get("textures")
            if not isinstance(maps, dict) or not maps:
                self.problem(f"{name!r} has no texture files recorded", "record the matching garment textures")
                continue
            for role, file in maps.items():
                self.image(file, f"{name} {role} texture")


def check(doc, path, *, root=None, views=None, layers=None, body=None, evidence_root=None):
    """Check structure, local files and upstream evidence; return zero or more sentences."""
    path = Path(path).absolute()
    if root is None:
        root = (path.parents[2] if path.name == "params.json" else
                path.parents[1] if path.name == "takeoff.json" else path.parent)
    checker = _Check(path, root, doc, evidence_root)
    schema = doc.get("schema") if isinstance(doc, dict) else None
    kind = next((name for name in KINDS if schema == f"artpipe.character_{name}/1"), None)
    if kind is None:
        checker.problem("the character manifest schema is unknown", "use a version 1 views, layers, body or clothes schema")
        return checker.errors
    if not _names([doc.get("figure")]):
        checker.problem("the figure name is missing", "record the figure name consistently across the manifests")
    if kind == "body":
        checker.body(views, layers)
    elif kind == "clothes":
        checker.clothes(body)
    else:
        getattr(checker, kind)()
    return checker.errors


def write(path, doc, *, root=None, views=None, layers=None, body=None, evidence_root=None):
    """Validate and publish a new canonical manifest; legacy lifts must be completed first."""
    path = Path(path)
    if doc.get("_legacy"):
        raise ValueError(f"{path} is a legacy import, so complete and verify the missing evidence before publishing it.")
    failures = check(doc, path, root=root, views=views, layers=layers, body=body, evidence_root=evidence_root)
    if failures:
        raise ValueError("\n".join(failures))
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        staged = Path(folder) / path.name
        staged.write_text(json.dumps(doc, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        publish_new(staged, path)
    return path
