"""Resolve recorded sheet and sequence timing only when the viewer opens."""

import gallery
from paths import contained
from review_index import uid


def animation(home, item, paths):
    path = contained(home, item["path"])
    folder = path.parent

    def image(file):
        key = uid(file.relative_to(home).as_posix())
        if key not in paths:
            raise ValueError("Sheet unavailable")
        return key

    def metadata(name):
        return gallery._read_json(contained(folder, name)) or {}

    if item.get("sequence"):
        frames = sorted(f for f in folder.iterdir()
                        if f.suffix.lower() in gallery.IMAGE_EXTS and not f.is_symlink())
        anim = gallery._build_frames_anim(frames, contained(folder.parent, "frames.json"), item.get("fps") or 12)
        return dict(frame_w=anim["frame_w"], frame_h=anim["frame_h"],
                    frames=[dict(src=image(f), ms=d) for f, d in zip(anim["frame_paths"], anim["durations_ms"])])

    if path.name == "flipbook.json":
        data = metadata(path.name)
        timeline = data.get("timeline", {})
        durations = timeline.get("durations_ms", [])
        default = 1000 / (timeline.get("fps") or data.get("fps") or 12)
        pages = data.get("pages") or [dict(image=data["image"], size=data["atlas_size"])]
        inputs = [home / name for name in item.get("inputs", [])]
        frames = []
        for i, uv in enumerate(data["uvs"]):
            page = pages[data["page_indices"][i] if data.get("page_indices") else 0]
            name = page["image"]
            candidates = [folder / name] + [f.parent / name for f in inputs]
            src = next(image(f) for f in candidates if f.is_relative_to(home)
                       and uid(f.relative_to(home).as_posix()) in paths)
            w, h = page["size"]
            x, y, right, bottom = uv
            if data.get("origin") == "bottom-left":
                y, bottom = 1 - bottom, 1 - y
            ox, oy = data["source_offsets"][i] if data.get("source_offsets") else [0, 0]
            frames.append(dict(src=src, x=round(x*w), y=round(y*h), w=round((right-x)*w),
                               h=round((bottom-y)*h), ox=ox, oy=oy,
                               ms=durations[i] if i < len(durations) else default))
        sizes = data.get("source_sizes") or [data["frame_size"]]
        return dict(frame_w=max(s[0] for s in sizes), frame_h=max(s[1] for s in sizes), frames=frames)

    atlas = contained(folder, "atlas.json")
    if atlas.is_file():
        data = metadata("atlas.json")
        meta = data.get("meta", {})
        pages = meta.get("pages") or [{"image": meta.get("image", path.name)}]
        sheet = contained(folder, pages[0]["image"])
        anim = gallery._build_atlas_anim(atlas, sheet)
        if anim:
            for row, frame in zip(data["frames"], anim["frames"]):
                frame["src"] = image(folder / pages[row.get("page", 0)]["image"])
                if not row.get("duration") and meta.get("fps"):
                    frame["ms"] = 1000 / meta["fps"]
            del anim["atlas_path"]
            return anim

    data = metadata("animexport.json" if path.name == "sheet.png" else "25d.json")
    pages = data.get("pages") or [{"image": path.name}]
    frames = []
    width = height = 0
    for clip in data["clips"]:
        for key in clip["keys"]:
            row = data["frames"][key["frame"]]
            x, y, w, h = row["rect"]
            ox, oy = row.get("offset", [0, 0])
            sw, sh = row.get("source_size", [w, h])
            width, height = max(width, sw), max(height, sh)
            frames.append(dict(src=image(folder / pages[row.get("page", 0)]["image"]),
                               x=x, y=y, w=w, h=h, ox=ox, oy=oy, rot=row.get("rotated"),
                               ms=key["duration_ms"]))
    return dict(frame_w=width, frame_h=height, frames=frames)
