"""Plan directional GLB clips without a renderer, then pack registered Cycles passes."""
import json
import math
import re

import surface_camera
import pixelize
import vid2sheet


PASSES = ("color", "albedo", "normal", "tangent", "depth", "ao", "orm", "emissive", "id", "shadow")
CLIP_FIELDS = "fps stride start end frames root_motion root loop events"
FIELDS = ("input directions poses require_animation angle mirror camera elevation distance ortho_scale clips sockets " + CLIP_FIELDS +
          " size padding pivot samples denoise passes normal_space toon outline pixelize columns preview"
          " texturepacker ktx2 image_formats" + surface_camera.FIELDS)
DEFAULTS = dict(directions=8, require_animation=False, stride=1, angle=0, mirror=False, camera="orthographic", elevation=12,
                fps=12, start=0, root_motion="keep", size=256, padding=2,
                samples=16, denoise=True, passes=["color"], normal_space="camera",
                toon=False, preview=True)
MOTION = ("keep", "in-place", "lock-z", "lock-xyz")
PIXEL = "size sampler palette colors alpha_threshold defringe outline"
OPTIONS = {"camera": ["orthographic", "perspective"], "passes": PASSES,
           "normal_space": ["camera", "world", "tangent"], "root_motion": MOTION,
           "poses": "pose name to joint XYZ offsets in degrees", "clips": ["name", "keys", *CLIP_FIELDS.split()], "events": ["frame", "tag"],
           "pixelize": PIXEL.split(), "outline": "#rrggbb", "pivot": "normalized [x,y], the ground under the model by default"}


def _num(n):
    return type(n) in (float, int) and math.isfinite(n)


def _text(s):
    return isinstance(s, str) and s.strip()


def _clip(job, item):
    if isinstance(item, str):
        item = {"name": item}
    if not isinstance(item, dict) or set(item) - set(OPTIONS["clips"]):
        raise ValueError(f"clips need names or objects with {OPTIONS['clips']}")
    if not _text(item.get("name")):
        raise ValueError("expected clip name")
    if "keys" in item:
        keys = item["keys"]
        if set(item) - {"name", "keys", "loop", "events", "fps"}:
            raise ValueError("A keyed clip takes name, keys, loop, events and fps")
        if not isinstance(keys, list) or not keys or any(
                not _text(key) or key not in job.get("poses", {}) for key in keys):
            raise ValueError("Expected a nonempty list of known pose keys")
        item = {**item, "frames": len(keys), "start": 0, "stride": 1}
        del item["keys"]
    clip = {key: job[key] for key in CLIP_FIELDS.split() if key in job}
    if "end" in item or "frames" in item:
        clip.pop("end", None)
        clip.pop("frames", None)
    clip.update(item)
    fps = clip.get("fps", 12)
    if not _num(fps) or not 0 < fps <= 1000:
        raise ValueError("fps must be in (0,1000]")
    stride = clip.get("stride", 1)
    if type(stride) is not int or stride < 1:
        raise ValueError("stride must be a positive integer")
    start = clip.get("start", 0)
    if type(start) is not int or start < 0:
        raise ValueError("start must be a nonnegative frame")
    if "end" in clip and "frames" in clip:
        raise ValueError("use end or frames")
    if "frames" in clip:
        if type(clip["frames"]) is not int or clip["frames"] <= 0:
            raise ValueError("frames must be a positive integer")
        clip["end"] = start + (clip.pop("frames") - 1) * stride
    if "end" in clip and (type(clip["end"]) is not int or clip["end"] < start):
        raise ValueError("end must be an inclusive frame >= start")
    if "root" in clip and not _text(clip["root"]):
        raise ValueError("root must name a bone or object")
    if clip.get("root_motion", "keep") not in MOTION:
        raise ValueError(f"root_motion must be one of {MOTION}")
    if "loop" in clip and type(clip["loop"]) is not bool:
        raise ValueError("loop must be boolean")
    events = clip.get("events", [])
    if not isinstance(events, list):
        raise ValueError("events must be a list")
    for e in events:
        if (not isinstance(e, dict) or set(e) != {"frame", "tag"} or not _text(e["tag"])
                or type(e["frame"]) is not int or e["frame"] < 0
                or ("end" in clip and e["frame"] * stride > clip["end"] - start)):
            raise ValueError("events need a zero-based output frame and tag within the clip")
    return clip


def dimensions(j):
    size = j.get("size", DEFAULTS["size"])
    return [size, size] if type(size) is int else size


def views(j):
    n = j.get("directions", DEFAULTS["directions"])
    return n // 2 + 1 if j.get("mirror") else n * (2 if "eye_separation" in j else 1)


def validate(j):
    surface_camera.validate(j)
    cfg = {**DEFAULTS, **j}
    for key in ("directions", "samples", "columns"):
        if key in cfg and (type(cfg[key]) is not int or cfg[key] < 1):
            raise ValueError(f"{key} must be a positive integer")
    if "poses" in j:
        if not isinstance(j["poses"], dict) or not j["poses"] or not j.get("clips"):
            raise ValueError("Expected named poses and keyed clips")
        for name, joints in j["poses"].items():
            if not _text(name) or not isinstance(joints, dict):
                raise ValueError("Expected named poses with joint offsets")
            for joint, angles in joints.items():
                if not _text(joint) or not isinstance(angles, list) or len(angles) != 3 or not all(map(_num, angles)):
                    raise ValueError("Expected joint XYZ offsets in degrees")
    for key in ("require_animation", "mirror", "toon", "denoise", "preview"):
        if type(cfg[key]) is not bool:
            raise ValueError(f"{key} must be boolean")
    for key in ("camera", "normal_space"):
        if cfg[key] not in OPTIONS[key]:
            raise ValueError(f"choose {key} from {OPTIONS[key]}")
    for key in ("distance", "ortho_scale"):
        if key in cfg and (not _num(cfg[key]) or cfg[key] <= 0):
            raise ValueError(f"{key} must be positive")
    if "ortho_scale" in cfg and cfg["camera"] != "orthographic":
        raise ValueError("ortho_scale requires orthographic camera")
    if not _num(cfg["angle"]) or not _num(cfg["elevation"]) or not -90 <= cfg["elevation"] <= 90:
        raise ValueError("use a numeric angle and elevation in -90..90 degrees")
    size = dimensions(cfg)
    if not isinstance(size, list) or len(size) != 2 or any(type(n) is not int or not 4 <= n <= 16384 for n in size):
        raise ValueError("size must be an integer or [width,height] in 4..16384")
    pad = cfg["padding"]
    if type(pad) is not int or pad < 0 or 2 * pad >= min(size):
        raise ValueError("padding must leave space for the sprite")
    if "pivot" in j:
        p = j["pivot"]
        if not isinstance(p, list) or len(p) != 2 or not all(_num(v) and 0 <= v <= 1 for v in p):
            raise ValueError("pivot must be a normalized pair")
    passes = cfg["passes"]
    if (not isinstance(passes, list) or any(p not in PASSES for p in passes)
            or len(set(passes)) != len(passes)):
        raise ValueError(f"passes must be a list of unique names from {PASSES}")
    if "outline" in j and (not isinstance(j["outline"], str) or not re.fullmatch("#[0-9a-fA-F]{6}", j["outline"])):
        raise ValueError("outline must be a #rrggbb color")
    if "pixelize" in j:
        pixel = j["pixelize"]
        if (not isinstance(pixel, dict) or set(pixel) - set(PIXEL.split())
                or pixel.get("size", 64) is None or isinstance(pixel.get("palette"), str)):
            raise ValueError(f"pixelize takes {PIXEL} with inline palette only")
        pixelize.validate(pixel)
    sockets = j.get("sockets", [])
    if not isinstance(sockets, list) or not all(map(_text, sockets)) or len(set(sockets)) != len(sockets):
        raise ValueError("sockets must be a list of unique bone names")
    _clip(j, "default")
    clips = j.get("clips", ["default"])
    if not isinstance(clips, list) or not clips:
        raise ValueError("clips must be a nonempty list")
    if "poses" in j and not any(isinstance(clip, dict) and "keys" in clip for clip in clips):
        raise ValueError("poses requires at least one keyed clip")
    specs = [_clip(j, c) for c in clips]
    if len({clip["name"] for clip in specs}) != len(clips):
        raise ValueError("choose unique clip names")
    cells = sum((clip.get("end", 0) - clip.get("start", 0)) // clip.get("stride", 1) + 1
                if "end" in clip else 1 for clip in specs) * views(j)
    if (size[0]+2*pad) * (size[1]+2*pad) * cells > 16384**2:
        raise ValueError("sheet is too large, split directions or clips")
    if {"texturepacker", "ktx2", "image_formats"} & j.keys():
        import webformats
        webformats.validate_delivery_options(j)


def select_clips(job, glb):
    tracks = glb.get("animations", [])
    if not isinstance(tracks, list) or any(not isinstance(a, dict) for a in tracks):
        raise ValueError("Expected a GLB animations array")
    names = [a.get("name") or f"Anim_{i}" for i, a in enumerate(tracks)]
    if not names:
        if job.get("require_animation"):
            raise ValueError("Expected animation tracks in the GLB")
        if "clips" in job:
            raise ValueError("clips require an animated GLB")
        return [_clip(job, "static")]
    clips = [_clip(job, c) for c in job.get("clips", [names[0]])]
    for clip in clips:
        if names.count(clip["name"]) != 1:
            raise ValueError(f"missing or ambiguous clip {clip['name']!r}, available names {names}")
    return clips


def sample_ranges(job, dest=None):
    """Report source sampling separately from atlas playback, which ignores stride."""
    items = job.get("clips", ["first clip"])
    requested = [_clip({**DEFAULTS, **job}, item) for item in items]
    clips = requested if dest is None else json.loads((dest / "dirsprite.json").read_text(encoding="utf-8"))["clips"]
    notes = []
    for item, request, clip in zip(items, requested, clips, strict=True):
        first, fps, stride = clip["start"], clip["fps"], clip["stride"]
        count = clip.get("count")
        if count is None and "end" in clip:
            count = (clip["end"] - first) // stride + 1
        if count is None:
            if not first and stride == 1:
                continue
            span = f"from frame {first} ({first / fps:.3f} s) to clip end"
        else:
            last = first + (count - 1) * stride
            span = f"frames {first}..{last} ({first / fps:.3f}..{last / fps:.3f} s)"
        if "source_seconds" in clip:
            if not clip["source_seconds"] and not first:
                continue
            span += f" of {clip['source_seconds']:.3f} s"
        note = f"{clip['name']} at {fps:g} fps, stride {stride}, {span}."
        keyed = isinstance(item, dict) and "keys" in item
        if first or stride != 1 or ("end" in request and not keyed):
            note += " For the whole clip omit start, end, frames and stride on the step and clip."
        else:
            note += " Whole clip."
        notes.append(note)
    return notes


def outputs(j):
    files = {"": "image", "atlas.png": "image", "atlas.json": "atlas", "dirsprite.json": "dirsprite"}
    if j.get("preview", True):
        files["preview.webp"] = "image"
    if "texturepacker" in j:
        files["atlas.tp.json"] = "texturepacker"
        if j["texturepacker"] == "both":
            files["atlas.tp-array.json"] = "texturepacker"
    if "ktx2" in j:
        files["atlas.ktx2"] = "ktx2"
    for fmt in j.get("image_formats", ()):
        files[f"atlas.{fmt}"] = "image"
    extras = sorted(set(j.get("passes", [])) - {"color"})
    files.update({p + ".png": "image" for p in extras})
    for c in range(len(j.get("clips", [None]))):
        for d in range(views(j)):
            base = f"clips/{c:02d}/{d:02d}/"
            for sub in (["", "pixel/"] if "pixelize" in j else [""]):
                files[base + sub + "frames"] = "directory"
                files[base + sub + "frames/0000.png"] = "image"
                files[base + sub + "frames.json"] = "sequence"
            files.update({base + p: "directory" for p in extras})
    return files


def _write(path, doc):
    path.write_text(json.dumps(doc, allow_nan=False, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _style(image, job):
    import numpy as np
    from PIL import Image, ImageColor, ImageFilter

    if job["toon"]:
        rgb = np.array(image, dtype=np.float32)
        light = rgb[:, :, :3].max(axis=2, keepdims=True)
        bands = np.rint(light / 51) * 51
        rgb[:, :, :3] *= bands / np.maximum(1, light)
        image = Image.fromarray(rgb.round().astype(np.uint8))
    if "outline" in job:
        solid = image.getchannel("A").point(lambda a: 255 if a >= 128 else 0)
        inside = solid.filter(ImageFilter.MinFilter(3))
        border = np.asarray(solid) > np.asarray(inside)
        rgba = np.array(image)
        rgba[border, :3] = ImageColor.getrgb(job["outline"])
        image = Image.fromarray(rgba)
    return image


def _finish(path, job, rotation, camera):
    """Write the passes of one frame. False when nothing is in view, such as flat cards seen edge on."""
    import numpy as np
    from PIL import Image
    from dirsprite_passes import decode

    raw = path.with_suffix(".exr")
    passes = decode(job, raw, rotation, camera)
    if camera.get("radial"):
        surface_camera.distort(passes, camera)
    color = _style(Image.fromarray(passes.pop("color")), job)
    color.save(path)
    if "pixelize" in job:
        params = {"size": 64, **job["pixelize"]}
        solid = np.asarray(color)[:, :, 3].max() >= params.get("alpha_threshold", 128)
        source = np.asarray(color) if solid else np.full((*color.size[::-1], 4), 255, "uint8")
        pixels, _ = pixelize.pixelize_array(source, seed=job["seed"], **params)
        if not solid:  # nothing left after hard edges, so keep a blank frame of the same size
            pixels = np.zeros_like(pixels)
        pixel_path = path.parents[1] / "pixel/frames" / path.name
        pixel_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(pixels).save(pixel_path)
    for name, data in passes.items():
        target = path.parents[1] / name / path.name
        target.parent.mkdir(exist_ok=True)
        output = Image.fromarray(data)
        if name not in ("depth", "shadow"):
            output.putalpha(color.getchannel("A"))
        output.save(target)
    raw.unlink()
    return bool(color.getbbox())


def _pass_sheets(dest, passes, paths, atlas):
    """Use the actual atlas rectangles and gutters, retaining depth at 16 bits."""
    from PIL import Image
    import numpy as np

    meta = atlas["meta"]
    pad = meta["padding"]
    for name in passes:
        if name == "color":
            continue
        sheet = Image.new("I;16" if name == "depth" else "RGBA", (meta["size"]["w"], meta["size"]["h"]))
        for path, entry in zip(paths, atlas["frames"]):
            rect = entry["frame"]
            with Image.open(path.parents[1] / name / path.name) as frame:
                data = np.asarray(frame)
                if pad:
                    data = np.pad(data, [(pad, pad), (pad, pad)] + [(0, 0)] * (data.ndim - 2), mode="edge")
                sheet.paste(Image.fromarray(data), (rect["x"] - pad, rect["y"] - pad))
        sheet.save(dest / (name + ".png"))


def prepare(job, source, glb):
    import capacity
    opts = {**DEFAULTS, "seed": 42, **job, "input": str(source), "threads": capacity.threads(12)}
    opts["size"] = dimensions(opts)
    opts["passes"] = list(dict.fromkeys(["color", *opts["passes"]]))
    opts["clips"] = select_clips(opts, glb)
    return opts


def render(job, dest, source, glb, run_blender):
    if job.get("poses"):
        import glb_animation
        doc = glb_animation.skin(source)
        target = dest / "animated.glb"
        glb_animation.animate(source, doc, target, glb_animation.posed(job, doc))
        source, glb = target, doc
    opts = prepare(job, source, glb)
    _write(dest / "bake.json", opts)
    run_blender(dest, "dirsprite_scene.py")
    return package(opts, dest)


def package(opts, dest):
    """Convert the registered Cycles renders to frame sequences and matching sheets."""
    from PIL import Image
    from sprites import _pack, durations_ms

    info = json.loads((dest / "dirsprite.json").read_text(encoding="utf-8"))
    w, h = opts["size"]
    pivot = opts.get("pivot", info.pop("ground", [.5, (h - opts["padding"]) / h]))
    paths, timings, tags, events, empty = [], [], [], [], []
    for c, clip in enumerate(info["clips"]):
        count = clip["count"]
        durations = durations_ms(count, clip["fps"])
        projections = clip.pop("sockets", {})
        clip.update(durations_ms=durations, directions=[])
        for d in range(views(opts)):
            directory = f"clips/{c:02d}/{d:02d}"
            folder = dest / directory
            start = len(paths)
            take = {"index": d, "offset": start, "folder": directory}
            if projections:
                take["sockets"] = projections[str(d)]
            clip["directions"].append(take)
            tags.append({"name": f"{clip['name']}/{d:02d}", "from": start,
                         "to": start + count - 1, "direction": "forward"})
            events.extend({**e, "frame": start + e["frame"]} for e in clip["events"])
            timings.extend(durations)
            for i in range(count):
                path = folder / "frames" / f"{i:04d}.png"
                if not _finish(path, opts, info["directions"][d]["camera_to_world"], info["camera"]):
                    empty.append(len(paths))
                paths.append(path)
            for sequence in [folder, *([folder / "pixel"] if "pixelize" in opts else [])]:
                with Image.open(sequence / "frames/0000.png") as first:
                    size = first.size
                _write(sequence / "frames.json", {
                    "schema": vid2sheet.SCHEMA, "size": size, "anchor": [round(n*v) for n, v in zip(size, pivot)],
                    "fps": clip["fps"], "loop": clip["loop"], "blend": "normal", "count": count,
                    "durations_ms": durations, "events": clip["events"], "clip": clip["name"], "direction": d,
                })
    if len(empty) == len(paths):
        raise ValueError("Every sprite is empty. Inspect camera and action")
    if empty:
        info["empty_frames"] = empty
    if "silhouette" in opts:
        surface_camera.compare(info, paths[0], opts["silhouette"])
    sheet = {k: v for k, v in opts.items() if k != "texturepacker"}
    sheet.update(fps=info["clips"][0]["fps"], pivot=pivot, durations_ms=timings)
    primary = _pack(sheet, dest, paths, loop=all(c["loop"] for c in info["clips"]))
    atlas = json.loads((dest / "atlas.json").read_text())
    atlas["meta"].update(frameTags=tags, events=events)
    _write(dest / "atlas.json", atlas)
    if "texturepacker" in opts:
        import webformats
        webformats.write_texturepacker(
            atlas,
            dest,
            primary_name="atlas.tp.json",
            array_name="atlas.tp-array.json",
            layout=opts["texturepacker"],
            clip_name=opts.get("id"),
        )
    _pass_sheets(dest, opts["passes"], paths, atlas)
    info.update(schema="artpipe.dirsprite.v1", size=[w, h], pivot=pivot, padding=opts["padding"],
                atlas="atlas.json", passes={k: "atlas.png" if k == "color" else k + ".png" for k in opts["passes"]},
                normal_space=opts["normal_space"], seed=opts["seed"], frameTags=tags, events=events,
                durations_ms=timings)
    if "pixelize" in opts:
        info["pixelize"] = {"size": 64, **opts["pixelize"], "sequence": "pixel/frames.json"}
    _write(dest / "dirsprite.json", info)
    return primary
