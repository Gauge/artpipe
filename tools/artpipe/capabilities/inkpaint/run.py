"""Register two cels, assign enclosed faces and leave ambiguous fills editable."""
import json

import numpy as np
from PIL import Image
from scipy import ndimage

import asset25d
import recolour
import sprites


def _regions(path, paper, config=None, dest=None):
    return recolour.extract_closed_regions(path, paper, config, dest)


def _colors(labels, paint):
    return recolour._dominant_key_colors(labels, paint)


def _assign(target, warped, colors, minimum, align=None):
    assign = recolour._assign_turned_regions if align == "bounds" else recolour._assign_bipartite_regions
    return assign(target, warped, colors, minimum)


def _register(step, resolve, target, bounds):
    if "key_ink" not in step:
        return np.zeros_like(target), {}, None, bounds
    _, key, key_bounds = _regions(resolve(step["key_ink"]), step["paper"], step.get("extract"))
    with Image.open(resolve(step["key_paint"])) as image:
        if image.size != key.shape[::-1]:
            raise ValueError("key_paint and key_ink must be registered")
        colors = _colors(key, np.asarray(image.convert("RGBA")))
    warp = Image.new("I", target.shape[::-1])
    source = Image.fromarray(key.astype(np.int32))
    if step["align"] == "canvas":
        key_bounds, bounds = (0, 0, *source.size), (0, 0, *warp.size)
    x, y, right, bottom = bounds
    warp.paste(source.crop(key_bounds).resize((right-x, bottom-y), Image.Resampling.NEAREST), (x, y))
    return np.asarray(warp), colors, key_bounds, bounds


def _fill(target, lines, faces):
    """The paint layer. Paint runs under soft ink and into thin gaps between ink pixels, else a pale rim shows along every
    line. Paint and open paper spread at the same pace and neither crosses the dark core of a line."""
    alpha = lines[..., 3]
    known = np.array([-1] + [f["id"] if f["rgba"] else -1 for f in faces])[target]  # a face, -1 for paper or an empty part
    whole = (target > 0) & (ndimage.minimum_filter(target, 3) == ndimage.maximum_filter(target, 3))
    thin = np.ones(len(faces) + 1, bool)
    thin[np.unique(target[whole])] = False  # a block of 3 by 3 pixels makes it a part of the drawing
    thin[np.setdiff1d(target, target[ndimage.binary_dilation(alpha > 0)])] = False
    thin[0] = False
    gaps = thin[target]  # whatever the key has there: it may lie outside the line now
    known[gaps | (alpha > 0)] = 0
    if (known > 0).any():
        for reach in (1.5,) * 6 + (np.inf,):  # last the core itself, from its nearer side
            far, (y, x) = ndimage.distance_transform_edt(known == 0, return_indices=True)
            take = (known == 0) & (far < reach) & ((alpha < 128) | (reach > 2))
            known[take] = known[y[take], x[take]]
    colours = {f["id"]: (f["key"], f["rgba"]) for f in faces if f["rgba"]}
    for face in faces:
        if thin[face["id"]]:
            face["gap"] = True
    pairs, count = np.unique(np.stack([target[gaps], known[gaps]]), axis=1, return_counts=True)
    for i, other in pairs[:, np.argsort(count, kind="stable")].T.tolist():  # what most of its pixels touch comes last
        if other > 0:
            faces[i - 1].update(key=colours[other][0], rgba=colours[other][1])
            faces[i - 1].pop("hole_reason", None)
        else:
            faces[i - 1].update(key=None, rgba=None, hole_reason="A thin gap at the edge of a line. It counts as open paper.")
    fill = np.array([[0]*4] + [f["rgba"] or [0]*4 for f in faces], np.uint8)[np.maximum(known, 0)]
    fill[gaps] = np.array([[0]*4] + [f["rgba"] or [0]*4 for f in faces], np.uint8)[target[gaps]]
    fill[alpha == 255] = 0
    return fill


def run(step, dest, resolve, render):
    lines, target, bounds = _regions(resolve(step["input"]), step["paper"], step.get("extract"), dest)
    warp, colors, key_bounds, bounds = _register(step, resolve, target, bounds)
    faces = _assign(target, warp, colors, step.get("min_overlap", 0), step.get("align"))
    fill = _fill(target, lines, faces)
    empty = np.array([False] + [not f["rgba"] and not f.get("gap") for f in faces])
    holes = empty[target]
    Image.fromarray(holes).save(dest / "holes.png")
    Image.fromarray(target).save(dest / "ids.png")
    Image.fromarray(lines).save(dest / "ink.png")
    Image.fromarray(fill).save(dest / "fill.png")
    layers = ["fill.png"] + (["tone.png"] if "extract" in step else []) + ["ink.png"]
    sprites.sprites({"kind": "layers", "layers": layers}, dest, dest.joinpath, render)
    (dest / "fill.png").unlink()  # The ORA holds even a completely empty paint layer.
    data = dict(size=list(target.shape[::-1]), key_bounds=key_bounds, bounds=bounds, regions=faces)
    if "extract" in step:
        with Image.open(dest / "corrections.png") as repairs:
            data.update(correction_pixels=int(np.count_nonzero(repairs)),
                        unresolved=[f["id"] for f in faces if not f["rgba"] and not f.get("gap")],
                        key_colors=colors, ink_pixels=int(np.count_nonzero(lines[..., 3])))
    (dest / "paint.json").write_text(json.dumps(data, indent=2))
    return dest / "composite.png"


def warnings(step, dest):
    """Closed parts that got no paint although a painted key was given."""
    faces = json.loads((dest / "paint.json").read_text())["regions"]
    parts = [f for f in faces if not f.get("gap")]
    empty, area = [f for f in parts if not f["rgba"]], sum(f["pixels"] for f in parts)
    share = 100 * sum(f["pixels"] for f in empty) / max(area, 1)
    if "key_ink" not in step or not empty:
        return []
    return [f"{len(empty)} of {len(parts)} closed parts ({share:.0f}% of the area) stay empty, white in holes.png. "
            "paint.json names the reason for each."]


def measure(step, path):
    with Image.open(path) as result, Image.open(path.parent / "ink.png") as ink:
        lines = np.asarray(ink)
        painted = np.asarray(result.convert("RGBA"))
        same = (painted == lines).all(axis=2) | (lines[..., 3] == 0)
        same |= (lines[..., 3] < 255) & (painted[..., 3] > lines[..., 3])  # soft ink over paint
        unchanged = bool(same.all())
    faces = json.loads((path.parent / "paint.json").read_text())["regions"]
    return {"ink_preserved": unchanged, "holes": sum(r["rgba"] is None and not r.get("gap") for r in faces)}


def asset(step, path, provenance):
    size = json.loads((path.parent / "paint.json").read_text())["size"]
    maps = {name: dict(path=name + ".png", color_space="linear") for name in ("ids", "holes")}
    return dict(schema=asset25d.VERSION, pages=[dict(image=path.name, alpha="straight", size=size, maps=maps)],
                frames=[dict(page=0, rect=[0, 0, *size])], directions=[], clips=[], pixels_per_unit=None,
                pivot=None, provenance=provenance, attachments={"paint": "paint.json", "layers": "layers.ora"})
