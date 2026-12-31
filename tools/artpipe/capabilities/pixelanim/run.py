"""Reduce one registered dirsprite bake, retaining its sampled camera and time axes."""
import json
import math

import numpy as np
from PIL import Image

import pixelize


def creases(normal, visible, angle):
    # Compare unit normals, independent of a rigid change of view. Ink only
    # one side of each break so a single step stays one texel wide.
    n = normal.astype(float) / 127.5 - 1
    n /= np.maximum(1e-8, np.linalg.norm(n, axis=-1, keepdims=True))
    edges = np.zeros_like(visible)
    for axis in (0, 1):
        other = np.roll(n, 1, axis)
        mask = visible & np.roll(visible, 1, axis)
        mask.swapaxes(axis, 0)[0] = False
        edges |= mask & ((n * other).sum(-1) < math.cos(math.radians(angle)) - 1e-8)
    return edges


def flash(a, b, c):
    union = (a[..., 3] | b[..., 3] | c[..., 3]) > 0
    changed = (a == c).all(-1) & (a != b).any(-1)
    return float(changed.sum() / max(1, union.sum()))


def pan_test(frames, offsets):
    # Whole-texel translations cancel upon registration. The remaining
    # bilinear phase acts on premultiplied RGBA (binary alpha, zero hidden RGB).
    snapped = [round(x) for x in offsets]
    def peak(path):
        largest = 0.
        for frame in frames:
            a = np.pad(frame.astype(float), ((0, 0), (1, 1), (0, 0)))
            previous = None
            for x, whole in zip(path, snapped):
                delta = x - whole
                current = a + abs(delta) * (np.roll(a, -1 if delta > 0 else 1, 1) - a)
                if previous is not None:
                    count = np.count_nonzero(previous[..., 3] + current[..., 3])
                    error = np.max(abs(previous - current), -1).sum() / (255 * max(1, count))
                    largest = max(largest, float(error))
                previous = current
        return largest
    return dict(offsets=offsets, snapped=snapped, bilinear_error=peak(offsets), snapped_error=peak(snapped))


def timeline(info, frames):
    directions, clips = [], []
    tilt = math.radians(info["camera"]["elevation"])
    worst = 0.
    for d in info["directions"]:
        yaw = math.radians(d["angle"])
        directions.append(dict(id=str(d["index"]), vector=[
            math.sin(yaw)*math.cos(tilt), math.sin(tilt), math.cos(yaw)*math.cos(tilt)]))
    for clip in info["clips"]:
        orbit = []
        for d in info["directions"]:
            start = clip["directions"][d["source"]]["offset"]
            keys = []
            for i, duration in enumerate(clip["durations_ms"]):
                key = dict(frame=start+i, duration_ms=duration)
                tags = [e["tag"] for e in clip["events"] if e["frame"] == i]
                if tags:
                    key["events"] = tags
                if "root_motion" in clip:
                    x, y, z, yaw = clip["root_motion"][i]
                    key["root_motion"] = [x, z, -y, yaw]
                keys.append(key)
            clips.append(dict(name=clip["name"], direction=str(d["index"]), keys=keys,
                              loop=clip["loop"], mirror_x=d["mirror_x"]))
            take = frames[start:start+len(keys)]
            orbit.append([a[:, ::-1] for a in take] if d["mirror_x"] else take)
        if len(orbit) >= 3:
            for pose in zip(*orbit):
                for i in range(len(pose)):
                    worst = max(worst, flash(pose[i-2], pose[i-1], pose[i]))
    return directions, clips, worst


def run(step, dest, resolve, render):
    info = json.loads(resolve(step["views"]).read_text(encoding="utf-8-sig"))
    atlas = json.loads(resolve(step["atlas"]).read_text(encoding="utf-8-sig"))
    if info["schema"] != "artpipe.dirsprite.v1" or info["camera"]["type"] != "orthographic":
        raise ValueError("Use orthographic dirsprite views for a shared texel scale")
    sheet = Image.open(resolve(step["input"])).convert("RGBA")
    normal = Image.open(resolve(step["normal"])).convert("RGBA") if "normal" in step else None
    if normal and (normal.size != sheet.size or info["normal_space"] == "tangent"):
        raise ValueError("Expected a registered camera or world normal atlas")
    frames, edges = [], []
    grid = pixelize.resolve_target_grid(np.empty((*info["size"][::-1], 0)), step["size"])
    w, h = grid["w"], grid["h"]
    for entry in atlas["frames"]:
        r = entry["frame"]
        x, y = r["x"], r["y"]
        box = (x, y, x+r["w"], y+r["h"])
        if ([r["w"], r["h"]] != info["size"] or min(x, y) < 0 or
                box[2] > sheet.width or box[3] > sheet.height or entry["rotated"] or entry["trimmed"]):
            raise ValueError("Expected untrimmed registered dirsprite rectangles")
        frame = pixelize.downscale_grid(np.asarray(sheet.crop(box)), grid, alpha_threshold=step["alpha_threshold"])
        frames.append(frame)
        if normal:
            n = normal.crop(box).resize((w, h), Image.Resampling.BOX)
            edges.append(creases(np.asarray(n)[..., :3], frame[..., 3] > 0, step["facet_angle"]))
    if len(frames) != len(info["durations_ms"]):
        raise ValueError("Atlas frame count differs from dirsprite")
    import recolour as rc

    if "palette" in step:
        pal = rc.palette_to_rgb(step["palette"])
    else:
        samples = np.concatenate([a[a[..., 3] > 0, :3] for a in frames])
        pal = rc.fit_palette(samples, step.get("colors", 16), step["seed"])
    colors = [pixelize._rgb_to_hex(c) for c in pal]
    outline = step.get("outline")
    if outline and outline.lower() not in colors:
        colors.append(outline.lower())
    cols = atlas["meta"]["columns"]
    page = Image.new("RGBA", (cols*w, math.ceil(len(frames)/cols)*h))
    rects, preview = [], []
    for i, frame in enumerate(frames):
        a = rc.lock_palette(frame, pal, require_opaque_only=True) if frame[..., 3].any() else np.zeros_like(frame)
        if outline:
            a = pixelize.add_outline(a, outline)
            if normal:
                a[edges[i], :3] = pixelize._hex_to_rgb(outline)
        frames[i] = a
        x, y = (i % cols)*w, (i // cols)*h
        preview.append(Image.fromarray(a))
        page.paste(preview[-1], (x, y))
        rects.append(dict(page=0, rect=[x, y, w, h]))
    page.save(dest / "pixels.png")
    preview[0].save(dest / "preview.webp", save_all=True, append_images=preview[1:],
                    duration=info["durations_ms"], lossless=True, loop=0)
    directions, clips, shimmer = timeline(info, frames)
    pivot = [math.floor(v*n + .5)/n for v, n in zip(info["pivot"], (w, h))]
    if "indexed" in step:
        import indexed
        tags = [dict(name=clip["name"], direction="forward", view=clip["direction"], mirror_x=clip["mirror_x"],
                     loop=clip["loop"], **{"from": clip["keys"][0]["frame"], "to": clip["keys"][-1]["frame"]})
                for clip in clips]
        indexed.export(step, dest, preview, [dict(duration_ms=t, pivot=pivot) for t in info["durations_ms"]],
                       palette=colors, tags=tags)
    data = dict(shimmer=shimmer, orbit_sampled=len(directions) >= 3, pan=pan_test(frames, step["pan"]),
                directions=directions, clips=clips, frames=rects, pivot=pivot, palette=colors,
                pixels_per_unit=w/info["camera"]["ortho_scale"], size=page.size)
    (dest / "motion.json").write_text(json.dumps(data, allow_nan=False))
    return dest / "pixels.png"


def measure(step, path):
    data = json.loads(path.with_name("motion.json").read_text())
    return {"shimmer": data["shimmer"]} if data["orbit_sampled"] else {}


def asset(step, path, provenance):
    data = json.loads(path.with_name("motion.json").read_text())
    return dict(schema="artpipe.25d.v1", provenance=provenance, attachments={"motion": "motion.json"},
                pages=[dict(image=path.name, size=data["size"], alpha="straight", maps={})],
                **{k: data[k] for k in ("directions", "clips", "frames", "pivot", "palette", "pixels_per_unit")})
