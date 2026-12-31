"""Non-destructive decal compositing with per-map registration checks."""
import json
import math

import numpy as np
from PIL import Image

import asset25d
from .plan import STATES


def _read(path):
    with Image.open(path) as image:
        if image.mode not in ("L", "LA", "P", "RGB", "RGBA"):
            raise ValueError("Use 8-bit maps or decals")
        return image.convert("RGBA")


def _stamp(maps, dirty, decals, part, stamp):
    x, y, width, height = part
    u, v, du, dv = stamp["uv"]
    left, top = math.floor(u*width), math.floor(v*height)
    right, bottom = math.ceil((u+du)*width), math.ceil((v+dv)*height)
    area = np.s_[y+top:y+bottom, x+left:x+right]
    visible = maps["albedo"][area][..., 3] > 0
    targets = stamp["paint"] if "paint" in stamp else dict.fromkeys(maps, stamp["erase"])
    for role, index in targets.items():
        size = (right-left, bottom-top)
        patch = np.asarray(decals[index].resize(size, Image.Resampling.NEAREST))
        target = maps[role][area]
        weight = patch[..., 3].astype(np.float32) / 255
        hit = visible & (weight > 0)
        dirty[role][area] |= hit
        if "erase" in stamp:
            target[..., 3][hit] = np.rint(target[..., 3][hit] * (1-weight[hit]))
        else:
            alpha = weight[hit, None]
            rgb = target[..., :3][hit] * (1-alpha) + patch[..., :3][hit] * alpha
            if role == "normal":
                normal = rgb / 127.5 - 1
                length = np.linalg.norm(normal, axis=1, keepdims=True)
                if np.any(length == 0):
                    raise ValueError("Decal produced a zero normal")
                rgb = 127.5 * (normal / length + 1)
            target[..., :3][hit] = np.rint(rgb)


def _facing(step, dest, resolve, decals, index):
    roles = step["roles"]
    maps = {role: np.array(_read(resolve(step["images"][index*len(roles) + i])))
            for i, role in enumerate(roles)}
    h, w = maps["albedo"].shape[:2]
    if any(a.shape[:2] != (h, w) for a in maps.values()):
        raise ValueError(f"Facing {index} requires registered maps")
    part = step["parts"][index] if "parts" in step else [0, 0, w, h]
    if part[0]+part[2] > w or part[1]+part[3] > h:
        raise ValueError(f"Part outside facing {index}")
    pivot = step["pivots"][index] if "pivots" in step else None
    original = {role: a.copy() for role, a in maps.items()}
    dirty = {role: np.zeros((h, w), bool) for role in maps}
    for state in STATES:
        for stamp in step["stamps"]:
            if stamp["state"] == state:
                _stamp(maps, dirty, decals, part, stamp)
        folder = f"{state}/{index}"
        (dest / folder).mkdir(parents=True)
        mask = folder + "/mask.png"
        Image.fromarray(np.logical_or.reduce(list(dirty.values()))).save(dest / mask)
        files, changed, outside = {}, {}, {}
        for role, pixels in maps.items():
            files[role] = folder + "/" + role + ".png"
            path = dest / files[role]
            Image.fromarray(pixels).save(path)
            with Image.open(path) as saved:
                diff = (np.asarray(saved) != original[role]).any(axis=2)
            changed[role] = int(diff.sum())
            outside[role] = int((diff & ~dirty[role]).sum())
        yield dict(state=state, facing=index, size=[w, h], pivot=pivot, part=part,
                   files=files, mask=mask, changed=changed, outside=outside)


def run(step, dest, resolve, render):
    decals = [_read(resolve(path)) for path in step["decals"]]
    rows = []
    for i in range(len(step["images"]) // len(step["roles"])):
        rows.extend(_facing(step, dest, resolve, decals, i))
    path = dest / "damage.json"
    path.write_text(json.dumps(dict(sets=rows, stamps=step["stamps"]), indent=2))
    return path


def measure(step, path):
    rows = json.loads(path.read_text())["sets"]
    registered = len(rows) == len(STATES) * (len(step["images"]) // len(step.get("roles", ["albedo"])))
    untouched = True
    for n, row in enumerate(rows):
        face, state = divmod(n, len(STATES))
        pivot = step["pivots"][face] if "pivots" in step else None
        registered &= (row["facing"] == face and row["state"] == STATES[state] and
                       row["size"] == rows[n-state]["size"] and row["pivot"] == pivot)
        untouched &= not any(row["outside"].values())
    return dict(untouched=untouched, registered=registered)


def asset(step, path, provenance):
    pages, frames = [], []
    for row in json.loads(path.read_text())["sets"]:
        maps = {role: dict(path=name, color_space="srgb" if role == "emissive" else "linear")
                for role, name in row["files"].items() if role != "albedo"}
        maps["damage"] = dict(path=row["mask"], color_space="linear")
        if "normal" in maps:
            maps["normal"].update(space="tangent", y=step["normal_y"])
        pages.append(dict(image=row["files"]["albedo"], role="albedo", alpha="straight",
                          size=row["size"], maps=maps))
        frame = dict(page=len(frames), rect=[0, 0, *row["size"]])
        if row["pivot"] is not None:
            frame["pivot"] = row["pivot"]
        frames.append(frame)
    return dict(schema=asset25d.VERSION, pages=pages, frames=frames, pivot=None, pixels_per_unit=None,
                directions=[], clips=[], provenance=provenance, attachments={"damage": path.name})
