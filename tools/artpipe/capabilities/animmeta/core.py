"""Shared engine-agnostic sheet and animation metadata loader, projector and emitters."""
import copy
import json
import math
import shutil
from pathlib import Path

import asset25d
import flipbook

SCHEMA = "artpipe.animmeta.v1"
DIRSPRITE = "artpipe.dirsprite.v1"
ANIMEXPORT = "artpipe.animexport.v1"
TAG_ORDERS = ("forward", "reverse", "pingpong", "pingpong_reverse")


def _num(v):
    return type(v) in (int, float) and math.isfinite(v)


def _wrap_deg(angle):
    a = (float(angle) + 180.0) % 360.0 - 180.0
    return 180.0 if a == -180.0 else round(a, 6)


def write_json(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_json(path: Path) -> dict:
    def _reject(token):
        raise ValueError(f"non-finite JSON constant: {token}")

    data = json.loads(path.read_text(encoding="utf-8-sig"), parse_constant=_reject)
    if not isinstance(data, dict):
        raise ValueError(f"expected JSON object in {path.name}")
    return data


def _atlas_path(path, doc, resolve=None):
    parent = path.parent.resolve()
    name = doc.get("atlas", "atlas.json")
    if not isinstance(name, str) or not name:
        raise ValueError("dirsprite requires a sibling atlas.json")
    if name.endswith(".png"):
        return _resolve_sibling(path, name, resolve)
    atlas = parent / name
    if not atlas.resolve().is_relative_to(parent) or not atlas.is_file():
        raise ValueError("dirsprite requires a sibling atlas.json")
    return atlas


def sheet_pages(doc):
    if doc.get("schema") in (SCHEMA, ANIMEXPORT, flipbook.SCHEMA):
        return doc.get("pages", [])
    if "frames" in doc and isinstance(doc.get("meta"), dict):
        return [{"image": name, "size": [w, h]} for name, w, h in flipbook._parse_pages(doc["meta"]) or []]
    return []


def page_count(path):
    """Count pages from metadata alone, following any dirsprite atlas links."""
    seen = set()
    while (resolved := path.resolve()) not in seen:
        seen.add(resolved)
        doc = read_json(path)
        if doc.get("schema") != DIRSPRITE:
            pages = sheet_pages(doc)
            return len(pages) if isinstance(pages, list) and pages else 1
        path = _atlas_path(path, doc)
    raise ValueError("dirsprite atlas links form a cycle")


def _resolve_sibling(base_json: Path, filename: str, resolve) -> Path:
    name = flipbook._check_image_name(filename)
    parent = base_json.parent.resolve()
    candidate = Path(resolve(parent / name)) if resolve else (parent / name)
    resolved = candidate.resolve()
    if not resolved.is_relative_to(parent) or resolved.parent != parent:
        raise ValueError(f"sibling path escapes source directory: {name}")
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    return resolved


def _resolve_image(json_path: Path, image_name: str, resolve, explicit_image=None) -> tuple[Path, tuple[int, int]]:
    if explicit_image is not None:
        img_path = Path(resolve(explicit_image)) if resolve else Path(explicit_image)
        if not img_path.is_file():
            raise FileNotFoundError(img_path)
    else:
        img_path = _resolve_sibling(json_path, image_name, resolve)
    from PIL import Image

    with Image.open(img_path) as im:
        if im.format != "PNG":
            raise ValueError(f"sheet image must be PNG, got {im.format}")
        size = im.size
        im.verify()
    return img_path, size


def _timeline(durations: list[int], fps_hint=None) -> dict:
    starts, ends, cursor = [], [], 0
    for d in durations:
        if type(d) is not int or d <= 0:
            raise ValueError(f"invalid frame duration {d!r}")
        starts.append(cursor)
        cursor += d
        ends.append(cursor)
    fps = float(fps_hint) if fps_hint and _num(fps_hint) and fps_hint > 0 else len(durations) * 1000.0 / cursor
    return {
        "unit": "ms",
        "count": len(durations),
        "fps": round(fps, 6),
        "duration_ms": cursor,
        "duration_s": round(cursor / 1000.0, 6),
        "uniform": len(set(durations)) == 1,
        "durations_ms": list(durations),
        "starts_ms": starts,
        "ends_ms": ends,
    }


def _norm_socket(item, fw, fh, coord_space):
    if item is None:
        return None
    x, y = float(item["x"]), float(item["y"])
    if coord_space == "pixels":
        x = x / fw if fw else 0.0
        y = y / fh if fh else 0.0
    return {
        "x": round(x, 6),
        "y": round(y, 6),
        "angle": round(float(item.get("angle", 0.0)), 6),
        "visible": bool(item.get("visible", True)),
    }


def _norm_hitbox(item, fw, fh, coord_space):
    if item is None:
        return None
    x, y, w, h = float(item["x"]), float(item["y"]), float(item["w"]), float(item["h"])
    if coord_space == "pixels":
        x = x / fw if fw else 0.0
        y = y / fh if fh else 0.0
        w = w / fw if fw else 0.0
        h = h / fh if fh else 0.0
    out = {
        "x": round(x, 6),
        "y": round(y, 6),
        "w": round(w, 6),
        "h": round(h, 6),
        "active": bool(item.get("active", True)),
    }
    if "kind" in item and isinstance(item["kind"], str) and item["kind"].strip():
        out["kind"] = item["kind"].strip()
    return out


def _fit_series(series, count, name):
    if len(series) != count:
        raise ValueError(f"{name} length {len(series)} does not match frame count {count}")
    return list(series)


def _normalize_events(raw_events, starts, count):
    out = []
    for ev in raw_events or []:
        if not isinstance(ev, dict):
            continue
        frame = ev.get("frame")
        tag = ev.get("tag")
        if type(frame) is not int or not 0 <= frame < count or not isinstance(tag, str) or not tag.strip():
            raise ValueError(f"invalid event {ev!r} for {count} frames")
        item = {"frame": frame, "tag": tag.strip(), "time_ms": int(ev["time_ms"]) if type(ev.get("time_ms")) is int else starts[frame]}
        if "data" in ev and ev["data"] is not None:
            item["data"] = copy.deepcopy(ev["data"])
        out.append(item)
    out.sort(key=lambda e: (e["frame"], e["time_ms"], e["tag"]))
    return out


def _normalize_tags(raw_tags, count, default_loop=True):
    out = []
    for tag in raw_tags or []:
        if not isinstance(tag, dict):
            continue
        a, b = tag.get("from"), tag.get("to")
        name = tag.get("name")
        if (not isinstance(name, str) or not name.strip()
                or type(a) is not int or type(b) is not int or not 0 <= a <= b < count):
            raise ValueError(f"invalid frame tag {tag!r} for {count} frames")
        order = tag.get("direction", "forward")
        if order not in TAG_ORDERS:
            raise ValueError(f"unsupported frame tag direction {order!r}")
        out.append({
            "name": name.strip(),
            "from": a,
            "to": b,
            "direction": order,
            "loop": bool(tag.get("loop", default_loop)),
        })
    return out


def _normalize_root_motion(raw_rm, count):
    if raw_rm is None:
        return [None] * count
    series = _fit_series(raw_rm, count, "root_motion")
    out = []
    for i, row in enumerate(series):
        if row is None:
            out.append(None)
        elif isinstance(row, list) and len(row) == 4 and all(_num(v) for v in row):
            out.append([round(float(v), 6) for v in row])
        else:
            raise ValueError(f"root_motion[{i}] must be null or [dx,dy,dz,dyaw]")
    return out


def load_sheet(json_path: Path, resolve=None, explicit_image=None) -> dict:
    """Load atlas, flipbook, dirsprite, animexport, or animmeta into canonical form."""
    doc = read_json(json_path)
    data = _decode_sheet(doc, json_path, resolve, explicit_image)
    pages = data.get("pages")
    if pages and "page_paths" not in data:
        if pages[0]["size"] != data["size"] or pages[0]["image"] != doc.get("meta", doc)["image"]:
            raise ValueError("First page must match the primary sheet")
        paths = [data["image_path"]]
        for page in pages[1:]:
            path, size = _resolve_image(json_path, page["image"], resolve)
            if list(size) != page["size"]:
                raise ValueError(f"Wrong page size for {path.name}")
            paths.append(path)
        data["page_paths"] = paths
    for frame in data["frames"]:
        index = frame.get("page", 0)
        if type(index) is not int or not 0 <= index < (len(pages) if pages else 1):
            raise ValueError("Invalid page index")
    return data


def copy_pages(data, dest, image_name):
    """Make a portable sibling set with stable names, independent of input paths."""
    pages = []
    for i, path in enumerate(data.get("page_paths", [data["image_path"]])):
        leaf = image_name if not i else f"{Path(image_name).stem}-{i}.png"
        shutil.copyfile(path, dest / leaf)
        if data.get("pages"):
            pages.append({"image": leaf, "size": data["pages"][i]["size"]})
    return pages


def _decode_sheet(doc, json_path, resolve, explicit_image):
    schema = doc.get("schema")

    if schema == SCHEMA:
        img_path, actual_size = _resolve_image(json_path, doc["image"], resolve, explicit_image)
        if list(actual_size) != list(doc["size"]):
            raise ValueError(f"sheet PNG size {list(actual_size)} != declared {doc['size']}")
        data = copy.deepcopy(doc)
        data.pop("page_paths", None)  # Only paths resolved from sibling page names are trusted.
        data["image_path"] = img_path
        data["source_schema"] = schema
        data["durations_ms"] = list(data["timeline"]["durations_ms"])
        return data

    if schema == DIRSPRITE:
        atlas_path = _atlas_path(json_path, doc, resolve)
        base = load_sheet(atlas_path, resolve=resolve, explicit_image=explicit_image)
        count = len(base["frames"])
        durations = list(doc.get("durations_ms", base["durations_ms"]))
        if len(durations) != count:
            raise ValueError("dirsprite durations_ms count mismatch")
        events = list(doc.get("events", base["events"]))
        tags = list(doc.get("frameTags", base["frameTags"]))
        rm = list(doc.get("root_motion", base["root_motion"]))
        sockets = copy.deepcopy(base["sockets"])
        hitboxes = copy.deepcopy(base["hitboxes"])
        directions = []
        for view in doc.get("directions", []):
            idx = view.get("index", len(directions))
            angle = float(view.get("angle", 0.0))
            rad = math.radians(angle)
            directions.append({
                "id": f"{idx:02d}",
                "index": idx,
                "angle": angle,
                "source": view.get("source", idx),
                "mirror_x": bool(view.get("mirror_x", False)),
                "vector": [round(math.sin(rad), 6), 0.0, round(math.cos(rad), 6)],
            })
        # Extract per-direction socket projections from dirsprite clips if present.
        for clip in doc.get("clips", []):
            n = clip.get("count", 0)
            for take in clip.get("directions", []):
                off = take.get("offset", 0)
                if "durations_ms" in clip and len(clip["durations_ms"]) == n:
                    durations[off:off + n] = list(clip["durations_ms"])
                if "root_motion" in clip and len(clip["root_motion"]) == n:
                    rm[off:off + n] = list(clip["root_motion"])
                for sname, svals in take.get("sockets", {}).items():
                    series = sockets.setdefault(sname, [None] * count)
                    for i, pt in enumerate(svals):
                        if off + i < count and pt is not None:
                            fw, fh = base["frames"][off + i]["source_size"]
                            if isinstance(pt, list) and len(pt) >= 2:
                                series[off + i] = _norm_socket({"x": pt[0], "y": pt[1]}, fw, fh, "pixels" if max(abs(pt[0]), abs(pt[1])) > 1.5 else "normalized")
                            elif isinstance(pt, dict):
                                series[off + i] = _norm_socket(pt, fw, fh, "normalized")
        tl = _timeline(durations, base["timeline"]["fps"])
        base.update(
            source_schema="artpipe.dirsprite.v1",
            durations_ms=durations,
            timeline=tl,
            frameTags=_normalize_tags(tags, count, base["loop"]),
            events=_normalize_events(events, tl["starts_ms"], count),
            root_motion=_normalize_root_motion(rm, count),
            sockets=sockets,
            hitboxes=hitboxes,
            directions=directions,
            dirsprite_clips=copy.deepcopy(doc.get("clips", [])),
            passes=copy.deepcopy(doc.get("passes", {})),
            normal_space=doc.get("normal_space", "view"),
        )
        return base

    if schema == ANIMEXPORT:
        img_path, actual_size = _resolve_image(json_path, doc["image"], resolve, explicit_image)
        size = list(doc["size"])
        if list(actual_size) != size:
            raise ValueError(f"animexport PNG size {list(actual_size)} != declared {size}")
        raw_frames = doc["frames"]
        count = len(raw_frames)
        durations = list(doc["durations_ms"]) if isinstance(doc.get("durations_ms"), list) and len(doc["durations_ms"]) == count else [None] * count
        events = list(doc.get("events", []))
        seen_events = {(e.get("frame"), e.get("tag")) for e in events if isinstance(e, dict)}
        rm = list(doc["root_motion"]) if isinstance(doc.get("root_motion"), list) and len(doc["root_motion"]) == count else [None] * count
        sockets = copy.deepcopy(doc.get("sockets", {}))
        hitboxes = copy.deepcopy(doc.get("hitboxes", {}))
        tags = []
        directions = {}
        for clip in doc.get("clips", []):
            c_indices = []
            for key in clip.get("keys", []):
                fi = key["frame"]
                c_indices.append(fi)
                if durations[fi] is None:
                    durations[fi] = int(key["duration_ms"])
                for ev in key.get("events", []):
                    item = {"frame": fi, "tag": ev["tag"] if isinstance(ev, dict) else str(ev)}
                    if isinstance(ev, dict) and "data" in ev:
                        item["data"] = ev["data"]
                    sig = (item["frame"], item["tag"])
                    if sig not in seen_events:
                        events.append(item)
                        seen_events.add(sig)
                if "root_motion" in key and rm[fi] is None:
                    rm[fi] = list(key["root_motion"])
                for sname, pt in key.get("sockets", {}).items():
                    sockets.setdefault(sname, [None] * count)[fi] = copy.deepcopy(pt)
                for hname, box in key.get("hitboxes", {}).items():
                    hitboxes.setdefault(hname, [None] * count)[fi] = copy.deepcopy(box)
            if c_indices:
                tags.append({
                    "name": clip.get("name", "clip"),
                    "from": min(c_indices),
                    "to": max(c_indices),
                    "direction": "forward",
                    "loop": bool(clip.get("loop", True)),
                })
            if clip.get("direction") is not None:
                did = str(clip["direction"])
                if did not in directions:
                    ang = clip.get("angle")
                    vec = clip.get("vector", [0.0, 1.0])
                    if ang is None:
                        ang = round(math.degrees(math.atan2(vec[0], -vec[1])) % 360.0, 6)
                    rad = math.radians(ang)
                    directions[did] = {
                        "id": did,
                        "index": len(directions),
                        "angle": float(ang),
                        "mirror_x": bool(clip.get("source_mirror_x", False)),
                        "vector": [round(math.sin(rad), 6), 0.0, round(math.cos(rad), 6)],
                    }
        durations = [d if d is not None else 42 for d in durations]
        tl = _timeline(durations, doc.get("fps"))
        frames = []
        for i, fr in enumerate(raw_frames):
            x, y, w, h = fr["rect"]
            px, py = fr.get("pivot", [0.5, 0.5])
            frames.append({
                "filename": fr.get("filename", f"{i:04d}.png"),
                "page": fr.get("page", 0),
                "rect": [int(x), int(y), int(w), int(h)],
                "pivot": [float(px), float(py)],
                "source_size": fr.get("source_size", [w, h]),
                "offset": fr.get("offset", [0, 0]),
                "rotated": fr.get("rotated", False),
                "trimmed": fr.get("trimmed", False),
            })
        raw_tags = doc.get("frameTags") or tags
        return {
            "schema": SCHEMA,
            "source_schema": schema,
            "pages": sheet_pages(doc),
            "name": doc.get("name", json_path.parent.name),
            "image": img_path.name,
            "image_path": img_path,
            "size": size,
            "origin": doc.get("origin", "top-left"),
            "alpha": doc.get("alpha", "straight"),
            "blend": doc.get("blend", "normal"),
            "loop": all(c.get("loop", True) for c in doc.get("clips", [{"loop": True}])),
            "padding": 0,
            "pixels_per_unit": doc.get("pixels_per_unit"),
            "frames": frames,
            "durations_ms": durations,
            "timeline": tl,
            "frameTags": _normalize_tags(raw_tags, count, True),
            "events": _normalize_events(events, tl["starts_ms"], count),
            "sockets": sockets,
            "hitboxes": hitboxes,
            "root_motion": _normalize_root_motion(rm, count),
            "directions": list(directions.values()),
            "clips": copy.deepcopy(doc.get("clips", [])),
        }

    if schema == flipbook.SCHEMA:
        img_path, actual_size = _resolve_image(json_path, doc["image"], resolve, explicit_image)
        w, h = doc["atlas_size"]
        if actual_size != (w, h):
            raise ValueError(f"flipbook PNG size {actual_size} != declared {(w, h)}")
        count = len(doc["uvs"])
        durations = list(doc["timeline"]["durations_ms"])
        _, frames = flipbook.decode_sheet(doc)
        tl = _timeline(durations, doc["timeline"].get("fps"))
        events = list(doc.get("events", []))
        seen_events = {(e.get("frame"), e.get("tag")) for e in events if isinstance(e, dict)}
        for i, note in enumerate(doc.get("annotations", [])):
            if isinstance(note, dict):
                for ev in note.get("events", []):
                    item = {"frame": i, "tag": ev["tag"] if isinstance(ev, dict) else str(ev)}
                    if isinstance(ev, dict) and "data" in ev:
                        item["data"] = ev["data"]
                    sig = (item["frame"], item["tag"])
                    if sig not in seen_events:
                        events.append(item)
                        seen_events.add(sig)
        return {
            "schema": SCHEMA,
            "source_schema": schema,
            "pages": sheet_pages(doc),
            "name": doc.get("name", json_path.parent.name),
            "image": img_path.name,
            "image_path": img_path,
            "size": [w, h],
            "origin": "top-left",
            "alpha": doc.get("alpha", "straight"),
            "blend": doc.get("blend", "normal"),
            "loop": bool(doc.get("loop", True)),
            "padding": int(doc.get("padding", 0)),
            "pixels_per_unit": doc.get("pixels_per_unit"),
            "frames": frames,
            "durations_ms": durations,
            "timeline": tl,
            "frameTags": _normalize_tags(doc.get("frameTags", []), count, bool(doc.get("loop", True))),
            "events": _normalize_events(events, tl["starts_ms"], count),
            "sockets": copy.deepcopy(doc.get("sockets", {})),
            "hitboxes": copy.deepcopy(doc.get("hitboxes", {})),
            "root_motion": _normalize_root_motion(doc.get("root_motion"), count),
            "directions": copy.deepcopy(doc.get("directions", [])),
        }

    # Standard Artpipe atlas.json
    if "frames" in doc and "meta" in doc:
        meta = doc["meta"]
        pages = sheet_pages(doc)
        img_path, actual_size = _resolve_image(json_path, meta["image"], resolve, explicit_image)
        w, h = int(meta["size"]["w"]), int(meta["size"]["h"])
        if actual_size != (w, h):
            raise ValueError(f"atlas PNG size {actual_size} != meta.size {(w, h)}")
        frames, durations = [], []
        for i, entry in enumerate(doc["frames"]):
            rect = entry["frame"]
            ss = entry.get("sourceSize", {"w": rect["w"], "h": rect["h"]})
            so = entry.get("sourceOffset", {"x": 0, "y": 0})
            piv = entry.get("pivot", {"x": 0.5, "y": 0.5})
            frames.append({
                "page": entry.get("page", 0),
                "filename": entry.get("filename", f"{i:04d}.png"),
                "rect": [int(rect["x"]), int(rect["y"]), int(rect["w"]), int(rect["h"])],
                "pivot": [float(piv["x"]), float(piv["y"])],
                "source_size": [int(ss["w"]), int(ss["h"])],
                "offset": [int(so["x"]), int(so["y"])],
                "rotated": bool(entry.get("rotated", False)),
                "trimmed": bool(entry.get("trimmed", False)),
            })
            durations.append(int(entry["duration"]))
        count = len(frames)
        tl = _timeline(durations, meta.get("fps"))
        return {
            "schema": SCHEMA,
            "source_schema": "artpipe.atlas.v1",
            "pages": pages,
            "name": meta.get("name", json_path.parent.name),
            "image": img_path.name,
            "image_path": img_path,
            "size": [w, h],
            "origin": meta.get("origin", "top-left"),
            "alpha": meta.get("alpha", "straight"),
            "blend": meta.get("blend", "normal"),
            "loop": bool(meta.get("loop", True)),
            "padding": int(meta.get("padding", 0)),
            "pixels_per_unit": meta.get("pixels_per_unit"),
            "frames": frames,
            "durations_ms": durations,
            "timeline": tl,
            "frameTags": _normalize_tags(meta.get("frameTags", []), count, bool(meta.get("loop", True))),
            "events": _normalize_events(meta.get("events", []), tl["starts_ms"], count),
            "sockets": copy.deepcopy(meta.get("sockets", {})),
            "hitboxes": copy.deepcopy(meta.get("hitboxes", {})),
            "root_motion": _normalize_root_motion(meta.get("root_motion"), count),
            "directions": copy.deepcopy(meta.get("directions", [])),
        }

    raise ValueError(f"unsupported animation metadata JSON in {json_path.name}")


def _map_entry(entry, default_idx, src_count):
    if entry is None:
        return {"source": None, "flip_x": False, "offset": [0.0, 0.0], "scale": [1.0, 1.0]}
    if type(entry) is int:
        if entry >= src_count:
            raise ValueError(f"frame_map source {entry} out of range 0..{src_count - 1}")
        return {"source": entry, "flip_x": False, "offset": [0.0, 0.0], "scale": [1.0, 1.0]}
    src = entry.get("source", default_idx)
    if src is not None and (type(src) is not int or not 0 <= src < src_count):
        raise ValueError(f"frame_map source {src} out of range 0..{src_count - 1}")
    return {
        "source": src,
        "flip_x": bool(entry.get("flip_x", False)),
        "offset": list(entry.get("offset", [0.0, 0.0])),
        "scale": list(entry.get("scale", [1.0, 1.0])),
    }


def _transform_socket(pt, spec):
    if pt is None:
        return None
    sx, sy = spec["scale"]
    ox, oy = spec["offset"]
    if not spec["flip_x"] and (sx, sy, ox, oy) == (1, 1, 0, 0):
        return copy.deepcopy(pt)
    x = pt["x"] * sx + ox
    y = pt["y"] * sy + oy
    angle = float(pt.get("angle", 0.0))
    if spec["flip_x"]:
        x = 1.0 - x
        angle = _wrap_deg(180.0 - angle)
    return {"x": round(x, 6), "y": round(y, 6), "angle": round(angle, 6), "visible": bool(pt.get("visible", True))}


def _transform_hitbox(box, spec):
    if box is None:
        return None
    sx, sy = spec["scale"]
    ox, oy = spec["offset"]
    x = box["x"] * sx + ox
    y = box["y"] * sy + oy
    w = box["w"] * sx
    h = box["h"] * sy
    if spec["flip_x"]:
        x = 1.0 - x - w
    out = {"x": round(x, 6), "y": round(y, 6), "w": round(w, 6), "h": round(h, 6), "active": bool(box.get("active", True))}
    if "kind" in box:
        out["kind"] = box["kind"]
    return out


def _transform_rm(delta, spec):
    if delta is None:
        return None
    dx, dy, dz, dyaw = delta
    if spec["flip_x"]:
        dx, dyaw = -dx, -dyaw
    return [round(float(dx), 6), round(float(dy), 6), round(float(dz), 6), round(float(dyaw), 6)]


def project_metadata(source: dict, target: dict, *, frame_map=None, keep_target_durations=False) -> tuple[dict, list[dict]]:
    """Transfer all metadata from source onto edited target sheet."""
    src_n = len(source["frames"])
    tgt_n = len(target["frames"])
    by_name = {f["filename"]: i for i, f in enumerate(source["frames"])}

    resolved_map = []
    if frame_map is not None:
        if len(frame_map) != tgt_n:
            raise ValueError(f"frame_map length {len(frame_map)} != target frame count {tgt_n}")
        for i, entry in enumerate(frame_map):
            resolved_map.append(_map_entry(entry, i if i < src_n else None, src_n))
    else:
        name_hits = sum(1 for f in target["frames"] if f["filename"] in by_name)
        use_names = name_hits > 0 and len(by_name) == src_n
        for i, tf in enumerate(target["frames"]):
            src_i = by_name.get(tf["filename"]) if use_names else (i if i < src_n else None)
            resolved_map.append(_map_entry(src_i, src_i, src_n))

    durations = []
    for i, spec in enumerate(resolved_map):
        if keep_target_durations or spec["source"] is None:
            durations.append(int(target["durations_ms"][i]))
        else:
            durations.append(int(source["durations_ms"][spec["source"]]))
    tl = _timeline(durations, target["timeline"]["fps"] if keep_target_durations else source["timeline"]["fps"])

    # Project tags onto target indices.
    src_to_tgt = {}
    for ti, spec in enumerate(resolved_map):
        if spec["source"] is not None:
            src_to_tgt.setdefault(spec["source"], []).append(ti)

    tags = []
    for tag in source["frameTags"]:
        hits = []
        for si in range(tag["from"], tag["to"] + 1):
            hits.extend(src_to_tgt.get(si, []))
        if hits:
            tags.append({
                "name": tag["name"],
                "from": min(hits),
                "to": max(hits),
                "direction": tag.get("direction", "forward"),
                "loop": bool(tag.get("loop", target["loop"])),
            })

    events = []
    for ev in source["events"]:
        for ti in src_to_tgt.get(ev["frame"], []):
            item = {"frame": ti, "tag": ev["tag"], "time_ms": tl["starts_ms"][ti]}
            if "data" in ev:
                item["data"] = copy.deepcopy(ev["data"])
            events.append(item)
    events.sort(key=lambda e: (e["frame"], e["time_ms"], e["tag"]))

    sockets = {}
    for sname, series in source["sockets"].items():
        sockets[sname] = [
            _transform_socket(series[spec["source"]], spec) if spec["source"] is not None and spec["source"] < len(series) else None
            for spec in resolved_map
        ]

    hitboxes = {}
    for hname, series in source["hitboxes"].items():
        hitboxes[hname] = [
            _transform_hitbox(series[spec["source"]], spec) if spec["source"] is not None and spec["source"] < len(series) else None
            for spec in resolved_map
        ]

    rm = [
        _transform_rm(source["root_motion"][spec["source"]], spec)
        if spec["source"] is not None and spec["source"] < len(source["root_motion"])
        else None
        for spec in resolved_map
    ]

    result = copy.deepcopy(target)
    scales = set()
    for frame, spec in zip(result["frames"], resolved_map):
        if spec["source"] is None:
            continue
        original = source["frames"][spec["source"]]
        px, py = original["pivot"]
        mapped = _transform_socket({"x": px, "y": py}, spec)
        frame["pivot"] = [mapped["x"], mapped["y"]]
        scales.update(round(new / old * scale, 9) for old, new, scale in
                      zip(original["source_size"], frame["source_size"], spec["scale"]))
    # Trimming leaves source_size unchanged. A uniform resize changes pixel density.
    # A nonuniform edit has no single scale, so retain the authored density.
    if source.get("pixels_per_unit"):
        result["pixels_per_unit"] = source["pixels_per_unit"] * (scales.pop() if len(scales) == 1 else 1)
    result.update(
        durations_ms=durations,
        timeline=tl,
        frameTags=tags,
        events=events,
        sockets=sockets,
        hitboxes=hitboxes,
        root_motion=rm,
        directions=copy.deepcopy(source.get("directions", target.get("directions", []))),
    )
    return result, resolved_map


def apply_overrides(data: dict, step: dict) -> dict:
    """Apply explicit metadata overrides in normalized coordinates."""
    out = copy.deepcopy(data)
    count = len(out["frames"])
    coord_space = step.get("coord_space", "normalized")

    if "name" in step and step["name"]:
        out["name"] = step["name"].strip()
    if "pixels_per_unit" in step and step["pixels_per_unit"] is not None:
        out["pixels_per_unit"] = float(step["pixels_per_unit"])
    if "durations_ms" in step:
        durations = _fit_series(step["durations_ms"], count, "durations_ms")
        out["durations_ms"] = durations
        out["timeline"] = _timeline(durations)
    starts = out["timeline"]["starts_ms"]
    if "frame_tags" in step:
        out["frameTags"] = _normalize_tags(step["frame_tags"], count, out["loop"])
    if "events" in step:
        out["events"] = _normalize_events(step["events"], starts, count)
    if "root_motion" in step:
        out["root_motion"] = _normalize_root_motion(step["root_motion"], count)
    if "sockets" in step:
        sockets = dict(out.get("sockets", {}))
        for sname, series in step["sockets"].items():
            pts = _fit_series(series, count, f"sockets.{sname}")
            sockets[sname] = [
                _norm_socket(pt, out["frames"][i]["source_size"][0], out["frames"][i]["source_size"][1], coord_space)
                for i, pt in enumerate(pts)
            ]
        out["sockets"] = sockets
    if "hitboxes" in step:
        hitboxes = dict(out.get("hitboxes", {}))
        for hname, series in step["hitboxes"].items():
            boxes = _fit_series(series, count, f"hitboxes.{hname}")
            hitboxes[hname] = [
                _norm_hitbox(box, out["frames"][i]["source_size"][0], out["frames"][i]["source_size"][1], coord_space)
                for i, box in enumerate(boxes)
            ]
        out["hitboxes"] = hitboxes
    return out


def emit_atlas(data: dict, image_name="sheet.png") -> dict:
    """Emit standard Artpipe atlas.json carrying round-trippable metadata."""
    frames = []
    for i, fr in enumerate(data["frames"]):
        x, y, w, h = fr["rect"]
        sw, sh = fr.get("source_size", [w, h])
        ox, oy = fr.get("offset", [0, 0])
        px, py = fr.get("pivot", [0.5, 0.5])
        frames.append({
            "filename": fr.get("filename", f"{i:04d}.png"),
            "page": fr.get("page", 0),
            "frame": {"x": x, "y": y, "w": w, "h": h},
            "duration": int(data["durations_ms"][i]),
            "pivot": {"x": px, "y": py},
            "sourceSize": {"w": sw, "h": sh},
            "sourceOffset": {"x": ox, "y": oy},
            "rotated": bool(fr.get("rotated", False)),
            "trimmed": bool(fr.get("trimmed", False)),
        })
    meta = {
        "name": data["name"],
        "image": image_name,
        "format": "RGBA8888",
        "size": {"w": data["size"][0], "h": data["size"][1]},
        "origin": "top-left",
        "alpha": data["alpha"],
        "blend": data["blend"],
        "padding": data["padding"],
        "fps": data["timeline"]["fps"],
        "loop": data["loop"],
        "durationUnit": "ms",
        "frameTags": data["frameTags"],
        "events": data["events"],
        "sockets": data["sockets"],
        "hitboxes": data["hitboxes"],
        "root_motion": data["root_motion"],
    }
    if data.get("pages"):
        meta["pages"] = [{"page": i, "image": p["image"], "size": dict(zip("wh", p["size"]))}
                         for i, p in enumerate(data["pages"])]
    elif any(f["trimmed"] or f["rotated"] for f in frames):
        meta["pages"] = [{"page": 0, "image": image_name, "size": meta["size"]}]
    if data.get("directions"):
        meta["directions"] = data["directions"]
    if data.get("pixels_per_unit") is not None:
        meta["pixels_per_unit"] = data["pixels_per_unit"]
    return {"frames": frames, "meta": meta}


def emit_flipbook(atlas_doc: dict, data: dict) -> dict:
    """Emit standard artpipe.flipbook.v1 plus preserved metadata fields."""
    fb = flipbook.convert(atlas_doc, origin="top-left", name=data["name"])
    count = len(data["frames"])
    by_frame = [[] for _ in range(count)]
    for ev in data["events"]:
        by_frame[ev["frame"]].append(ev)
    annotations = []
    for i in range(count):
        note = {}
        if by_frame[i]:
            note["events"] = by_frame[i]
        if data["root_motion"][i] is not None:
            note["root_motion"] = data["root_motion"][i]
        annotations.append(note)
    fb["frameTags"] = copy.deepcopy(data["frameTags"])
    fb["events"] = copy.deepcopy(data["events"])
    fb["annotations"] = annotations
    fb["sockets"] = copy.deepcopy(data["sockets"])
    fb["hitboxes"] = copy.deepcopy(data["hitboxes"])
    fb["root_motion"] = copy.deepcopy(data["root_motion"])
    if data.get("directions"):
        fb["directions"] = copy.deepcopy(data["directions"])
    if data.get("pixels_per_unit") is not None:
        fb["pixels_per_unit"] = data["pixels_per_unit"]
    return fb


def _tag_indices(tag: dict) -> list[int]:
    indices = list(range(tag["from"], tag["to"] + 1))
    order = tag.get("direction", "forward")
    if order in ("reverse", "pingpong_reverse"):
        indices.reverse()
    if order.startswith("pingpong") and len(indices) > 2:
        indices += indices[-2:0:-1]
    return indices


def emit_animexport(data: dict, image_name="sheet.png") -> dict:
    """Emit engine-agnostic artpipe.animexport.v1 (engines=[])."""
    count = len(data["frames"])
    events_by_frame = [[] for _ in range(count)]
    for ev in data["events"]:
        events_by_frame[ev["frame"]].append(ev)
    tags = data["frameTags"] or [{"name": data["name"], "from": 0, "to": count - 1, "direction": "forward", "loop": data["loop"]}]
    clips = []
    for tag in tags:
        indices = _tag_indices(tag)
        keys, cursor = [], 0
        for fi in indices:
            dur = int(data["durations_ms"][fi])
            key = {"frame": fi, "time_ms": cursor, "duration_ms": dur}
            if events_by_frame[fi]:
                key["events"] = copy.deepcopy(events_by_frame[fi])
            if data["root_motion"][fi] is not None:
                key["root_motion"] = list(data["root_motion"][fi])
            frame_sockets = {k: v[fi] for k, v in data["sockets"].items() if fi < len(v) and v[fi] is not None}
            if frame_sockets:
                key["sockets"] = frame_sockets
            frame_hitboxes = {k: v[fi] for k, v in data["hitboxes"].items() if fi < len(v) and v[fi] is not None}
            if frame_hitboxes:
                key["hitboxes"] = frame_hitboxes
            keys.append(key)
            cursor += dur
        clips.append({
            "name": tag["name"],
            "state": tag["name"],
            "label": tag["name"],
            "direction": None,
            "vector": [0, 0],
            "from": min(indices),
            "to": max(indices),
            "loop": bool(tag.get("loop", data["loop"])),
            "duration_ms": cursor,
            "keys": keys,
        })
    return {
        "schema": "artpipe.animexport.v1",
        "name": data["name"],
        "engines": [],
        "image": image_name,
        "size": list(data["size"]),
        "origin": "top-left",
        "fps": data["timeline"]["fps"],
        "pixels_per_unit": data["pixels_per_unit"] if data.get("pixels_per_unit") is not None else 100,
        "alpha": data["alpha"],
        "blend": data["blend"],
        "frameTags": copy.deepcopy(data["frameTags"]),
        "durations_ms": list(data["durations_ms"]),
        "events": copy.deepcopy(data["events"]),
        "sockets": copy.deepcopy(data["sockets"]),
        "hitboxes": copy.deepcopy(data["hitboxes"]),
        "root_motion": copy.deepcopy(data["root_motion"]),
        "frames": copy.deepcopy(data["frames"]),
        "pages": copy.deepcopy(data.get("pages", [])),
        "clips": clips,
        "files": [p["image"] for p in data.get("pages", [])] or [image_name],
    }


def build_asset25d(data: dict, provenance: dict, *, image_name="sheet.png", attachments=None) -> dict:
    """Build a schema-valid artpipe.25d.v1 record for any animation sheet."""
    count = len(data["frames"])
    events_by_frame = [[] for _ in range(count)]
    for ev in data["events"]:
        events_by_frame[ev["frame"]].append(ev["tag"])
    frames = []
    for f in data["frames"]:
        item = {"page": f.get("page", 0), "rect": list(f["rect"]), "pivot": list(f["pivot"])}
        if f.get("trimmed"):
            item["source_size"] = list(f["source_size"])
            item["offset"] = list(f["offset"])
        if f.get("rotated"):
            item["rotated"] = True
        frames.append(item)
    directions = []
    seen_dirs = set()
    for d in data.get("directions", []):
        did = str(d["id"])
        if did in seen_dirs:
            continue
        vec = d.get("vector")
        if not vec or len(vec) != 3:
            ang = math.radians(float(d.get("angle", 0.0)))
            vec = [math.sin(ang), 0.0, math.cos(ang)]
        norm = math.hypot(*vec) or 1.0
        directions.append({"id": did, "vector": [round(v / norm, 6) for v in vec]})
        seen_dirs.add(did)

    tags = data["frameTags"] or [{"name": data["name"], "from": 0, "to": count - 1, "direction": "forward", "loop": data["loop"]}]
    clips, seen_clips = [], set()
    for idx, tag in enumerate(tags):
        cname = tag["name"]
        if (cname, None) in seen_clips:
            cname = f"{cname}_{idx}"
        seen_clips.add((cname, None))
        keys = []
        for fi in _tag_indices(tag):
            key = {"frame": fi, "duration_ms": int(data["durations_ms"][fi])}
            if events_by_frame[fi]:
                key["events"] = list(events_by_frame[fi])
            if data["root_motion"][fi] is not None:
                key["root_motion"] = list(data["root_motion"][fi])
            keys.append(key)
        clips.append({"name": cname, "direction": None, "loop": bool(tag.get("loop", data["loop"])), "keys": keys})

    record = {
        "schema": asset25d.VERSION,
        "pages": [dict(page, alpha=data["alpha"], maps={}) for page in
                  (data.get("pages") or [{"image": image_name, "size": list(data["size"])}])],
        "frames": frames,
        "directions": directions,
        "clips": clips,
        "pivot": list(data["frames"][0]["pivot"]) if data["frames"] else None,
        "pixels_per_unit": data.get("pixels_per_unit"),
        "sockets": data["sockets"],
        "fps": data["timeline"]["fps"],
        "provenance": provenance,
        "blend": data["blend"],
    }
    if attachments:
        record["attachments"] = dict(attachments)
    return record
