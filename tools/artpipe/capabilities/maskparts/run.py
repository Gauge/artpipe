"""Track selected parts with SAM 2.1 video memory and complete local joint overlaps."""
import json
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw

import visual
import segment
import soft_matte
from vid2sheet import png_sequence


def track(frames, boxes, segmenter="small"):
    from .plan import weights

    locks = weights({"parts": {}, "segmenter": segmenter}, [])
    yield from segment.track_frames_in_process(
        frames,
        boxes,
        segmenter=segmenter,
        device="cpu",
        verify_locks=locks,
    )


def tidy(mask):
    """A tracked mask without dust. Where the tracker is unsure it dots pixels in and out; a pixel follows the
    majority around it, and crumbs far smaller than the part go."""
    from scipy import ndimage

    hard = np.asarray(mask) > 127
    if not hard.any():
        return mask
    share = ndimage.uniform_filter(hard.astype(np.float32), 5, mode="nearest")
    # Lines one or two pixels wide have no majority. They stay where they are not part of a dotted patch.
    lone = hard & (share < .3)
    calm = np.where((share > .3) & (share < .7), hard, share > .5) | lone
    labels, count = ndimage.label(calm, np.ones((3, 3)))
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    if count > 1:
        calm = (sizes >= max(4, sizes.max() * .002))[labels]
    return Image.fromarray(calm.astype("uint8") * 255) if calm.any() else mask


TORN = .055          # share of a mask that small gaps take: 0.002 to 0.036 in seven whole masks, 0.073 to 0.152 in four torn ones
ONE_PIECE = .8       # share of the largest piece; hair without the face it surrounds had 0.70


def torn(mask):
    """Whether a mask is in rags: many small gaps, or several large pieces."""
    from scipy import ndimage

    hard = np.asarray(mask.crop(mask.getbbox())) > 127
    reach = max(2, round(.02 * max(hard.shape)))
    room = np.pad(hard, reach + 1)
    near = ndimage.distance_transform_edt(~room) <= reach
    closed = ndimage.distance_transform_edt(near) > reach
    labels, _ = ndimage.label(hard, np.ones((3, 3)))
    largest = np.bincount(labels.ravel())[1:].max()
    return closed.sum() > hard.sum() * (1 + TORN) or largest < hard.sum() * ONE_PIECE


def poor_boxes(parts, masks):
    """Notes on parts whose mask is in rags or leaves much of its box empty: the box holds several things or half of one."""
    notes = []
    for (name, part), mask in zip(parts.items(), masks, strict=True):
        found, (x, y, right, bottom) = mask.getbbox(), part["box"]
        if not found:
            continue
        both = max(0, min(right, found[2]) - max(x, found[0])) * max(0, min(bottom, found[3]) - max(y, found[1]))
        either = (right - x) * (bottom - y) + (found[2] - found[0]) * (found[3] - found[1]) - both
        if both < either * .5:
            notes.append(f"{name}: the mask covers {list(found)}, not the box {part['box']}. "
                         "Draw the box closely around one whole thing.")
        elif torn(mask):
            notes.append(f"{name}: the mask is torn. The box {part['box']} cuts through a larger thing or holds several. Draw it "
                         "closely around one whole thing (a glove, the whole figure), or find the part by name with segment.")
    return notes


def overlap(distance, joint, radius, delta):
    """Only grow into the translated joint window, preserving the entire visible part."""
    region = Image.new("L", distance.shape[::-1])
    x, y, right, bottom = joint
    dx, dy = delta
    ImageDraw.Draw(region).rectangle((x + dx, y + dy, right + dx - 1, bottom + dy - 1), fill=255)
    ring = Image.fromarray(((distance > 0) & (distance <= radius)).astype("uint8") * 255)
    return ImageChops.darker(region, ring)


def fill(step, part, frame, ring, work, render):
    import repaint

    return repaint.fill_joint_ring(step, part["prompt"], frame, ring, work, render)


def run(step, dest, resolve, render):
    with tempfile.TemporaryDirectory(dir=dest) as scratch:
        return _run(step, dest, resolve, render, Path(scratch))


def _run(step, dest, resolve, render, scratch):
    source = resolve(step["input"])
    paths = png_sequence(source) if source.is_dir() else [source]
    frames = []
    for path in paths:
        with Image.open(path) as image:
            frames.append(image.convert("RGBA"))
    if len({f.size for f in frames}) != 1:
        raise ValueError("Provide equal-size frames")
    w, h = frames[0].size
    boxes = [p["box"] for p in step["parts"].values()]
    if any(b[2] > w or b[3] > h for b in boxes):
        raise ValueError("Part box outside first frame")
    for folder in ("layers", "masks"):
        (dest / folder).mkdir()
    tracks = {"size": [w, h], "frames": []}
    mattes = {}
    if soft_matte.enabled(step):
        mattes = {name: soft_matte.Matte(step, paths, (w, h), resolve, scratch, name)
                  for name in step["parts"]}
    origins, notes = {}, []
    for i, (frame, masks) in enumerate(zip(frames, track(frames, boxes, step["segmenter"]), strict=True)):
        entries = {}
        if i == 0:
            notes = poor_boxes(step["parts"], masks)
        for (name, part), mask in zip(step["parts"].items(), masks, strict=True):
            leaf = f"{name}-{i:04}.png"
            layer, mask = frame.copy(), tidy(mask)
            if mattes:
                layer = mattes[name].apply(i, frame, mask)
                mask = layer.getchannel("A")
            visible = ImageChops.multiply(mask, frame.getchannel("A"))
            bounds = visible.getbbox()
            if not bounds:
                raise ValueError(f"Lost {name} at frame {i}")
            area = 0
            if "joint" in part:
                from scipy.ndimage import distance_transform_edt

                origin = origins.setdefault(name, bounds)
                delta = [bounds[k] - origin[k] for k in (0, 1)]
                distance = distance_transform_edt(np.asarray(mask) == 0)
                ring = overlap(distance, part["joint"], part["margin"], delta)
                area = ring.histogram()[255]
                if area:
                    import repaint

                    painted = fill(step, part, frame, ring, dest / ("paint-" + leaf[:-4]), render)
                    layer = repaint.paste_layer(layer, painted, ring, preserve_alpha=False)
                    visible = ImageChops.lighter(visible, ring)
            layer.putalpha(visible)
            if mattes:
                soft_matte.preview(dest, layer, i, name + "-")
            layer.save(dest / "layers" / leaf)
            visible.save(dest / "masks" / leaf)
            entries[name] = {"layer": "layers/" + leaf, "mask": "masks/" + leaf,
                             "visible_bounds": bounds, "filled_pixels": area}
        tracks["frames"].append(entries)
    if notes:
        tracks["warnings"] = notes
    target = dest / "tracks.json"
    if mattes:
        soft_matte.report(dest, mattes)
    target.write_text(json.dumps(tracks, indent=2))
    return target


def warnings(step, dest):
    return json.loads((dest / "tracks.json").read_text()).get("warnings", [])
