"""Build portable 2.5D animation assets from a verified sheet and timeline."""

import json
import math
import shutil
import unicodedata
from itertools import groupby
from pathlib import Path

import flipbook


FIELDS = "input image name clips frame_names pixels_per_unit texturepacker"
REQUIRED = "input"
HAND_OVER = "Hand over animexport.json together with the sheet.png beside it, not another step's atlas.png. ./art bundle takes both."
CHOICES = {}
DEFAULTS = {"name": "Animation", "pixels_per_unit": 100}
DETAILS = {
    "input": "atlas.json, flipbook.json or dirsprite.json",
    "image": "optional PNG path or @sheet for a detached flipbook",
    "name": "1-48 characters, letter then letters, digits, combining marks or underscores",
    "clips": "override with [{name,from,to,loop?}], zero-based inclusive. For directions add direction and vector [x,y]",
    "frame_names": "optional list of unique frame names, one per frame",
    "pixels_per_unit": "positive pixels per world unit (metre)",
    "texturepacker": "optional 'hash', 'array' or 'both' to emit animexport.tp.json beside animexport.json",
}


def _number(n):
    return type(n) in (int, float) and math.isfinite(n)


def _text(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be nonempty text")
    return value


def _vector(v):
    if not isinstance(v, list) or len(v) != 2 or not all(map(_number, v)):
        raise ValueError("vector must be a finite [x,y] pair")
    return v


def _range(row, count=None):
    start, end = row.get("from"), row.get("to")
    if (type(start) is not int or type(end) is not int or not 0 <= start <= end
            or count is not None and end >= count):
        raise ValueError("expected inclusive frame range 0 <= from <= to within sheet")
    return range(start, end + 1)


def validate(job):
    if not isinstance(job, dict) or set(job) - set(FIELDS.split()) - {"id", "kind", "seed"}:
        raise ValueError("unsupported animexport settings")
    _text(job.get("input"), "input")
    if "image" in job:
        _text(job["image"], "image")
    opts = {**DEFAULTS, **job}
    name = _text(opts["name"], "name")
    if len(name) > 48 or not name[0].isalpha() or not all(map(_name_char, name[1:])):
        raise ValueError("name must be an identifier of at most 48 characters")
    if not _number(opts["pixels_per_unit"]) or opts["pixels_per_unit"] <= 0:
        raise ValueError("pixels_per_unit must be positive")
    if "texturepacker" in job:
        import webformats
        webformats.validate_delivery_options(job)
    if "frame_names" in job:
        names = job["frame_names"]
        if not isinstance(names, list) or not names or any(not isinstance(v, str) or not v.strip() for v in names):
            raise ValueError("frame_names must be a nonempty list of strings")
        if len(set(v.strip() for v in names)) != len(names):
            raise ValueError("frame_names must be unique")
    if "clips" in opts:
        if not isinstance(opts["clips"], list) or not opts["clips"]:
            raise ValueError(DETAILS["clips"])
        for row in opts["clips"]:
            if not isinstance(row, dict) or set(row) - {"name", "from", "to", "direction", "vector", "loop"}:
                raise ValueError(DETAILS["clips"])
            _text(row.get("name"), "clip name")
            _range(row)
            if "direction" in row or "vector" in row:
                _text(row.get("direction"), "direction")
                _vector(row.get("vector"))
            if "loop" in row and type(row["loop"]) is not bool:
                raise ValueError("clip loop must be boolean")


def _index_rows(rows, label):
    if not isinstance(rows, list) or not rows or any(not isinstance(d, dict) for d in rows):
        raise ValueError(f"expected {label} objects")
    return rows


def _dirsprite(info, doc):
    """Join artpipe.dirsprite.v1 camera angles, clip-local samples and atlas offsets."""
    count = len(doc["uvs"])
    motion = info.get("root_motion", doc.get("root_motion", [None] * count))
    times = info.get("durations_ms", doc["timeline"]["durations_ms"])
    events = info.get("events", doc.get("events", []))
    directions = _index_rows(info.get("directions"), "directions")
    if (not isinstance(events, list)
            or any(not isinstance(a, list) or len(a) != count for a in (motion, times))):
        raise ValueError("invalid dirsprite events, durations or motion samples")
    clips = []
    for clip in _index_rows(info.get("clips"), "clips"):
        n = clip.get("count")
        if type(n) is not int or not 0 < n <= count:
            raise ValueError("invalid dirsprite clip count")
        offsets = {}
        for take in _index_rows(clip.get("directions"), "clip directions"):
            index, offset = take.get("index"), take.get("offset")
            if (type(index) is not int or index in offsets or type(offset) is not int
                    or not 0 <= offset <= count - n):
                raise ValueError("invalid dirsprite direction index or offset")
            offsets[index] = offset
            for key, target in (("durations_ms", times), ("root_motion", motion)):
                if key in clip:
                    if not isinstance(clip[key], list) or len(clip[key]) != n:
                        raise ValueError(f"expected {n} {key} samples per clip")
                    target[offset:offset+n] = clip[key]
            for event in clip.get("events", []):
                frame = event.get("frame") if isinstance(event, dict) else None
                if type(frame) is not int or not 0 <= frame < n:
                    raise ValueError("dirsprite event outside clip")
                item = {**event, "frame": offset + frame}
                if item not in events:  # atlas and manifest normally include the expanded events
                    events.append(item)
        for view in directions:
            d, angle = view.get("index"), view.get("angle")
            source = view.get("source", d)
            mirror = view.get("mirror_x", False)
            if (type(d) is not int or d < 0 or not _number(angle) or type(mirror) is not bool
                    or type(source) is not int or source not in offsets):
                raise ValueError("invalid dirsprite view or missing source direction")
            radians = math.radians(angle)
            start = offsets[source]
            clips.append({"name": clip.get("name"), "direction": f"{d:02d}", "angle": angle,
                          "vector": [round(math.sin(radians), 10), round(-math.cos(radians), 10)],
                          "from": start, "to": start + n - 1, "loop": clip.get("loop", doc["loop"]),
                          "mirror_x": mirror})
    if isinstance(info.get("camera"), dict):    # an orthographic camera has one scale for the whole sheet
        doc["camera"] = info["camera"]
    doc.update(clips=clips, events=events, root_motion=motion,
               frameTags=info.get("frameTags", doc.get("frameTags", [])))
    doc["timeline"]["durations_ms"] = times


def _needs_reconstruction(doc):
    return (len(doc.get("pages") or []) > 1 or any(doc.get("page_indices") or [])
            or any(doc.get("rotated") or []) or any(doc.get("trimmed") or [])
            or "source_offsets" in doc or "source_sizes" in doc)


def _reconstruct_sheet(doc, path, resolve, image):
    """Decode packed frames and lay their full source canvases out without trimming."""
    import webformats
    from PIL import Image

    _, decoded = flipbook.decode_sheet(doc)
    frames = list(webformats.reconstruct_atlas_frames(path, doc, resolve, image))
    if not frames or len(frames) != len(decoded):
        raise ValueError("atlas frame count does not match its pages")
    sizes = [tuple(frame["source_size"]) for frame in decoded]
    if any(len(size) != 2 or any(type(n) is not int or n < 1 for n in size) for size in sizes):
        raise ValueError("expected positive source_size")
    if any(frame.size != size for frame, size in zip(frames, sizes)):
        raise ValueError("reconstructed frame size does not match source_size")
    cell_w = max(size[0] for size in sizes)
    cell_h = max(size[1] for size in sizes)
    columns = math.ceil(math.sqrt(len(frames)))
    rows = math.ceil(len(frames) / columns)
    sheet_w, sheet_h = columns * cell_w, rows * cell_h
    if max(sheet_w, sheet_h) > 16384:
        raise ValueError("reconstructed sheet exceeds 16384 pixels, split the clips")
    sheet = Image.new("RGBA", (sheet_w, sheet_h))
    uvs = []
    for index, (frame, size) in enumerate(zip(frames, sizes)):
        x, y = (index % columns) * cell_w, (index // columns) * cell_h
        sheet.paste(frame, (x, y))
        sw, sh = size
        uvs.append([x / sheet_w, y / sheet_h, (x + sw) / sheet_w, (y + sh) / sheet_h])
    result = dict(doc)
    result.update(atlas_size=[sheet_w, sheet_h], image="sheet.png", origin="top-left",
                  frame_size=[cell_w, cell_h], uvs=uvs,
                  pivots=[frame["pivot"] for frame in decoded])
    for key in ("pages", "page_indices", "rotated", "trimmed", "source_sizes",
                "source_offsets", "rotation"):
        result.pop(key, None)
    return result, sheet


def _load(job, resolve):
    path = Path(resolve(job["input"]))
    if path.suffix.lower() != ".json":
        raise ValueError("expected sheet metadata JSON")
    doc = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(doc, dict):
        raise ValueError("expected a sheet metadata object")
    if doc.get("schema") == "artpipe.dirsprite.v1":
        info = doc
        if info.get("atlas") != "atlas.json":
            raise ValueError("dirsprite requires a sibling atlas.json")
        atlas = Path(resolve(path.with_name("atlas.json"))).resolve()
        if atlas.parent != path.resolve().parent:
            raise ValueError("dirsprite atlas escapes source directory")
        doc = flipbook.convert(json.loads(atlas.read_text(encoding="utf-8-sig")), name=job["name"])
        _dirsprite(info, doc)
    elif doc.get("schema") != flipbook.SCHEMA:
        doc = flipbook.convert(doc, name=job["name"])
    if _needs_reconstruction(doc):
        image = Path(resolve(job["image"])) if "image" in job else None
        return _reconstruct_sheet(doc, path, resolve, image)
    size = doc.get("atlas_size")
    if not isinstance(size, list) or len(size) != 2 or any(type(n) is not int or n < 1 for n in size):
        raise ValueError("expected positive atlas_size")
    image = (Path(resolve(job["image"])) if "image" in job
             else flipbook.resolve_image(path, doc.get("image"), resolve))
    flipbook.verify_png(image, tuple(size))
    return doc, image


def _frames(doc):
    """Recover exact pixel rectangles, including gutters and nonuniform pivots."""
    width, height = doc["atlas_size"]
    uvs = doc.get("uvs")
    timeline = doc.get("timeline")
    if (not isinstance(uvs, list) or not uvs or not isinstance(timeline, dict)
            or timeline.get("count") != len(uvs) or timeline.get("unit", "ms") != "ms"
            or doc.get("origin") not in flipbook.ORIGINS or type(doc.get("loop")) is not bool):
        raise ValueError("invalid flipbook timeline, origin or loop")
    n = len(uvs)
    pivots = doc.get("pivots", [doc.get("pivot")] * n)
    durations = timeline.get("durations_ms")
    notes = doc.get("annotations", [{}] * n)
    motion = doc.get("root_motion", [None] * n)
    if any(not isinstance(a, list) or len(a) != n for a in (pivots, durations, notes, motion)):
        raise ValueError("expected one duration, pivot, annotation and root_motion entry per frame")
    frames = []
    for i, (uv, pivot, ms, note, delta) in enumerate(zip(uvs, pivots, durations, notes, motion)):
        if (not isinstance(uv, list) or len(uv) != 4 or not all(map(_number, uv))
                or type(ms) is not int or ms <= 0 or not isinstance(note, dict)):
            raise ValueError(f"frame {i}: invalid UV, duration or annotation")
        left, top, right, bottom = uv
        px, py = _vector(pivot)
        if doc["origin"] == "bottom-left":
            top, bottom, py = 1 - bottom, 1 - top, 1 - py
        bounds = left * width, top * height, right * width, bottom * height
        x, y, x2, y2 = map(round, bounds)
        if (not (0 <= x < x2 <= width and 0 <= y < y2 <= height and 0 <= px <= 1 and 0 <= py <= 1)
                or any(abs(b - round(b)) > 1e-5 for b in bounds)):
            raise ValueError(f"frame {i}: invalid pixel bounds or pivot")
        frame = {"rect": [x, y, x2 - x, y2 - y], "pivot": [px, py], "duration_ms": ms}
        for key in ("events", "tags"):
            if key in note:
                if not isinstance(note[key], list):
                    raise ValueError(f"frame {i}: expected {key} array")
                frame[key] = list(note[key])
        delta = note.get("root_motion", delta)
        if delta is not None:
            if not isinstance(delta, list) or len(delta) != 4 or not all(map(_number, delta)):
                raise ValueError(f"frame {i}: expected root_motion [dx,dy,dz,dyaw]")
            frame["root_motion"] = delta
        frames.append(frame)
    for event in doc.get("events", []):
        at = event.get("frame") if isinstance(event, dict) else None
        if type(at) is not int or not 0 <= at < n:
            raise ValueError("event requires a frame index within the sheet")
        frames[at].setdefault("events", []).append(event)
    return frames


def _ranges(job, doc, count):
    """Yield (clip, direction, frame indices) in source order."""
    if "clips" in job or "clips" in doc:
        for row in _index_rows(job.get("clips", doc.get("clips")), "clips"):
            yield row, row, _range(row, count)
        return
    # Aseprite's 'direction' in a frame tag specifies time order, not facing.
    for direction in _index_rows(doc.get("directions", [{"from": 0, "to": count - 1}]), "directions"):
        span = _range(direction, count)
        tags = direction.get("frameTags", doc.get("frameTags"))
        if not tags:
            tags = [{"name": doc.get("name", job["name"]), "from": 0, "to": len(span) - 1}]
        for tag in _index_rows(tags, "frameTags"):
            order = tag.get("direction", "forward")
            if order not in ("forward", "reverse", "pingpong", "pingpong_reverse"):
                raise ValueError(f"unsupported tag playback order {order}")
            indices = [span[i] for i in _range(tag, len(span))]
            if order in ("reverse", "pingpong_reverse"):
                indices.reverse()
            if order.startswith("pingpong"):
                indices += indices[-2:0:-1]
            yield tag, {"direction": direction.get("name"), "vector": direction.get("vector")}, indices


def _name_char(char):
    return char.isalnum() or char == "_" or unicodedata.category(char).startswith("M")


def _identifier(label):
    pieces = ["".join(run) if allowed else "_" for allowed, run in groupby(label, _name_char)]
    value = "".join(pieces).strip("_")
    if not value or value in ("Start", "End", "RESET"):
        raise ValueError(f"choose a portable, nonreserved clip or direction name for {label!r}")
    return value


def _clips(job, doc, frames):
    """Build one state per action and one animation per movement vector."""
    clips, states, names, points = [], {}, set(), set()
    for row, facing, indices in _ranges(job, doc, len(frames)):
        label = _text(row.get("name"), "clip name")
        state = _identifier(label)
        direction = facing.get("direction")
        vector = [0, 0]
        name = state
        if direction is not None:
            name += "_" + _identifier(_text(direction, "direction"))
            vector = _vector(facing.get("vector"))
        point = (state, *vector)
        if (name.casefold() in names or point in points
                or states.setdefault(state.casefold(), label) != label):
            raise ValueError(f"duplicate animation name or blend position for {name}")
        names.add(name.casefold())
        points.add(point)
        loop = row.get("loop", doc["loop"])
        if type(loop) is not bool:
            raise ValueError("loop must be boolean")
        keys, time = [], 0
        for i in indices:
            frame = frames[i]
            key = {"frame": i, "time_ms": time, "duration_ms": frame["duration_ms"]}
            key.update({k: frame[k] for k in ("events", "tags", "root_motion") if k in frame})
            keys.append(key)
            time += frame["duration_ms"]
        clips.append({"name": name, "state": state, "label": label, "direction": direction,
                      "vector": vector, "loop": loop, "duration_ms": time, "keys": keys})
        if "angle" in facing:
            clips[-1].update(angle=facing["angle"], source_mirror_x=facing.get("mirror_x", False))
    if not clips:
        raise ValueError("empty animation list")
    return clips


def _mirror(package):
    """Bake mirrored color regions once so standalone SpriteFrames and flipbooks also work."""
    frames = package["frames"]
    w, h = package["size"]
    copied = {}
    dx, dy = (w, 0) if w <= h else (0, h)
    for clip in package["clips"]:
        if not clip.get("source_mirror_x"):
            continue
        for key in clip["keys"]:
            source = key["frame"]
            if source not in copied:
                copied[source] = len(frames)
                x, y, width, height = frames[source]["rect"]
                px, py = frames[source]["pivot"]
                frames.append({"rect": [dx + w - x - width, dy + y, width, height],
                               "pivot": [1 - px, py]})
                if isinstance(package.get("frame_names"), list) and source < len(package["frame_names"]):
                    orig_name = package["frame_names"][source]
                    suffix = Path(orig_name).suffix
                    stem = orig_name[:-len(suffix)] if suffix else orig_name
                    used = set(package["frame_names"])
                    mname = f"{stem}_mirror{suffix}"
                    idx = 1
                    while mname in used:
                        mname = f"{stem}_mirror_{idx:02d}{suffix}"
                        idx += 1
                    package["frame_names"].append(mname)
                for track in package.get("sockets", {}).values():
                    pt = track[source]
                    if pt is not None:
                        pt = dict(pt, x=1-pt["x"], angle=180 - pt.get("angle", 0) % 360)
                    track.append(pt)
            key["frame"] = copied[source]
    if copied:
        if max(w + dx, h + dy) > 16384:
            raise ValueError("mirrored sheet exceeds 16384 pixels, split the clips")
        package["size"] = [w + dx, h + dy]
        return dx, dy


def _package(job, doc):
    """Build the portable timeline and the optional mirrored sheet offset."""
    import sprites

    frames = _frames(doc)
    clips = _clips(job, doc, frames)
    raw_names = doc.get("frame_names") if isinstance(doc.get("frame_names"), list) and len(doc["frame_names"]) == len(frames) else [None] * len(frames)
    names = sprites.unique_frame_names(raw_names, explicit=job.get("frame_names"), fallback=job["name"])
    package = {"schema": "artpipe.animexport.v1", "name": job["name"],
               "image": "sheet.png", "size": doc["atlas_size"], "origin": "top-left",
               "pixels_per_unit": job["pixels_per_unit"], "alpha": doc.get("alpha", "straight"),
               "blend": doc.get("blend", "normal"), "frameTags": doc.get("frameTags", []),
               "frame_names": names,
               "frames": [{k: f[k] for k in ("rect", "pivot")} for f in frames],
               "clips": clips}
    if "frame_names" in job:
        package["use_frame_names_for_texturepacker"] = True
    package["fps"] = doc["timeline"].get("fps", len(frames)*1000/sum(f["duration_ms"] for f in frames))
    sockets = doc.get("sockets", {})
    if sockets:
        if not isinstance(sockets, dict):
            raise ValueError("Expected socket tracks")
        from capabilities.animmeta import plan
        plan.validate({"sockets": sockets})
        if any(len(track) != len(frames) for track in sockets.values()):
            raise ValueError("Expected one socket sample per frame")
        package["sockets"] = {name: list(track) for name, track in sockets.items()}
    mirror = _mirror(package)
    # Use the exported frame indices, including any reflected copies. Keys
    # preserve playback order for reverse and ping-pong ranges.
    for clip in clips:
        indices = [key["frame"] for key in clip["keys"]]
        clip.update({"from": min(indices), "to": max(indices)})
        for key in clip["keys"]:
            i = key["frame"]
            points = {name: track[i] for name, track in package.get("sockets", {}).items() if track[i] is not None}
            if points:
                key["sockets"] = points
    return package, mirror


def animexport(job, dest, resolve, render):
    validate(job)
    doc, image = _load({**DEFAULTS, **job}, resolve)
    density = job.get("pixels_per_unit", doc.get("pixels_per_unit", (doc.get("camera") or {}).get("pixels_per_unit")))
    job = {**DEFAULTS, **job}
    if density is not None:
        if not _number(density) or density <= 0:
            raise ValueError("pixels_per_unit must be positive")
        job["pixels_per_unit"] = density
    package, mirror = _package(job, doc)
    package["files"] = [package["image"]]
    files = {"animexport.json": json.dumps(package, ensure_ascii=False, allow_nan=False, indent=2) + "\n"}
    with (dest / package["image"]).open("xb") as target:
        if mirror:
            from PIL import Image

            sheet = Image.new("RGBA", package["size"])
            if isinstance(image, Path):
                with Image.open(image) as original:
                    rgba = original.convert("RGBA")
            else:
                rgba = image.convert("RGBA")
            sheet.paste(rgba)
            sheet.paste(rgba.transpose(Image.Transpose.FLIP_LEFT_RIGHT), mirror)
            sheet.save(target, format="PNG")
        elif isinstance(image, Path):
            with image.open("rb") as source:
                shutil.copyfileobj(source, target)
        else:
            image.save(target, format="PNG")
    for leaf, text in files.items():
        with (dest / leaf).open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
    if "texturepacker" in job:
        import webformats
        webformats.write_texturepacker(
            package,
            dest,
            primary_name="animexport.tp.json",
            array_name="animexport.tp-array.json",
            layout=job["texturepacker"],
            clip_name=job["name"],
            source_dir=dest,
        )
    return dest / "animexport.json"
