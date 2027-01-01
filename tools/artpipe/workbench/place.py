"""Put parts that were generated one by one back into the whole: size and place come from their masks in the pictures.

    python place.py VIEWS.json PARTS.json

PARTS.json is {"NAME": {"mesh": "x.glb", "masks": {"000": "a.png", "090": "b.png"}}}. A mask is white (or opaque) where
the part is, in the size of its orthographic picture. Give camera size as a square side or [width, height] in pixels.
Use at least two pictures a quarter turn apart that show the part whole.
Prints the `place` list for ./art make scene3d (models in the same order) and how well each part then fits its masks.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import numpy as np

from workbench.match import SLIT, RegisteredCamera, outline_error, render
from workbench.posed import Model
from workbench.sight import to_glb


class PlacementCamera(RegisteredCamera):
    def __init__(self, entry):
        self.name = entry["name"]
        size = entry.get("size")
        if type(size) is int:
            size = (size, size)
        if (not isinstance(size, (list, tuple)) or len(size) != 2
                or any(type(side) is not int or side < 1 for side in size)):
            raise ValueError(f"{self.name}: give the orthographic picture size as a positive side or [width, height]")
        super().__init__(entry, tuple(size))
        if self.sight.distance is not None:
            raise ValueError(f"{self.name}: register an orthographic picture for mask placement")
        self.axes = to_glb([self.sight.right, self.sight.up]) * 1000
        self.anchor = self.axes @ to_glb(self.sight.at)

    def mask_ends(self, marked):
        ys, xs = np.nonzero(marked)
        pixels = np.array([[xs.min(), xs.max() + 1], [ys.max() + 1, ys.min()]])
        edges = (pixels - self.sight.pixel[:, None]) * np.array([[1], [-1]]) / self.scale
        return zip(self.axes, edges + self.anchor[:, None])


def mask(path, size):
    from PIL import Image
    width, height = (size, size) if np.isscalar(size) else size
    with Image.open(path) as im:
        if im.size != (width, height):
            raise ValueError(f"{path} is {im.size[0]} x {im.size[1]}, its picture {width} x {height}")
        if "A" in im.getbands() or "transparency" in im.info:
            out = np.asarray(im.convert("RGBA").getchannel("A")) >= 128
        elif im.mode.startswith("I;16") or (im.format == "PNG" and im.mode == "I"):
            out = np.asarray(im) >= 32768
        else:
            out = np.asarray(im.convert("L")) >= 128
    if not out.any():
        raise ValueError(f"{path} is empty")
    return out


def fit(points, masks, cams):
    """(scale, move): each side of each mask says where the part must end in that picture."""
    left, right = [], []
    for name, m in masks.items():
        for axis, ends in cams[name].mask_ends(m):
            reach = points @ axis
            for own, world in zip((reach.min(), reach.max()), ends):
                left.append([own, *axis])
                right.append(world)
    left, right = np.array(left), np.array(right)
    if np.linalg.matrix_rank(left, tol=1e-6 * np.abs(left).max()) < 4:
        raise ValueError("the masks do not tell the place: give pictures a quarter turn apart")
    weight, got = np.ones(len(right)), np.zeros(4)
    for _ in range(30):         # a side hidden behind another part is outvoted by the others
        got = np.linalg.lstsq(left * weight[:, None], right * weight, rcond=None)[0]
        weight = 1 / np.sqrt(np.maximum(np.abs(left @ got - right), 1e-5))
    if got[0] <= 0:
        raise ValueError("the masks contradict each other")
    return float(got[0]), got[1:]


def place(views, parts, folder):
    registered = {view["name"]: view for view in views["views"]}
    cams, out, rows = {}, [], {}
    for i, (name, part) in enumerate(parts.items()):
        entries = part.get("masks", {})
        if not isinstance(entries, dict):
            raise ValueError(f"{name}: masks must map registered view names to image paths")
        if missing := entries.keys() - registered.keys():
            raise ValueError(f"{name}: register the mask views: {', '.join(sorted(missing))}")
        if len(entries) < 2:
            raise ValueError(f"{name}: give masks from two registered views a quarter turn apart")
        for view in entries.keys() - cams.keys():
            cams[view] = PlacementCamera(registered[view])
        model = Model(Path(folder) / part["mesh"])
        points, start, faces = [], 0, []
        for v, f in model.parts.values():
            points.append(v)
            faces.append(f + start)
            start += len(v)
        points, faces = np.concatenate(points), np.concatenate(faces)
        masks = {v: mask(Path(folder) / p, cams[v].size) for v, p in entries.items()}
        try:
            scale, move = fit(points, masks, cams)
        except ValueError as e:
            raise ValueError(f"{name}: {e}") from None
        low, high = points.min(0), points.max(0)
        middle = scale * (low + high) / 2 + move
        out.append({"model": i, "name": name, "scale": round(scale, 6), "at": [round(float(middle[0]), 6), round(float(scale * low[1] + move[1]), 6), round(float(middle[2]), 6)]})
        errors = {}
        for v, m in masks.items():
            far = outline_error(m, render(points * scale + move, faces, cams[v])[0], round(SLIT * views["height"] * cams[v].scale / 100))
            errors[v] = round(100 * float(far[0].max()) / cams[v].scale / views["height"], 2) if far else 100.
        rows[name] = errors
    return {"place": out, "off_pct": rows}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("views")
    parser.add_argument("parts")
    args = parser.parse_args(argv)
    try:
        out = place(json.loads(Path(args.views).read_text()), json.loads(Path(args.parts).read_text()), Path(args.parts).parent)
    except (ValueError, OSError, KeyError) as e:
        print(json.dumps({"ok": False, "error": str(e)}))
        return 1
    print(json.dumps({"ok": True, **out}, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
