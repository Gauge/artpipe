"""Registered, overlapping model passes with a single source-to-target transform."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory


def validate(job):
    if not ({"tile_size", "target", "overlap", "context", "protect"} & job.keys()):
        return
    if job.get("mode") == "img2img" or job.get("kind") == "img2img":
        if not ({"tile_size", "target", "overlap", "context"} & job.keys()):
            return      # protect also works without tiles
        if lost := sorted({"input_tint", "recolor", "control", "crop_context", "hand_repair"} & job.keys()):
            raise ValueError(f"tile_size does not go with {', '.join(lost)}")
    edge = job.get("tile_size")
    whole_picture = job.get("kind") == "upscale" and not ({"tile_size", "overlap", "context", "protect"} & job.keys())
    if whole_picture:
        edge = 64       # an exact target needs no tiles
    if type(edge) != int or edge < 64:
        raise ValueError("Registered refinement needs tile_size >= 64")
    for key in ("overlap", "context"):
        v = job.get(key, 0)
        if type(v) != int or v < 0 or (key == "overlap" and v * 2 > edge):
            raise ValueError("Use nonnegative context and overlap <= half tile_size")
    if "target" in job:
        size = job["target"]
        if ("scale" in job or not isinstance(size, list) or len(size) != 2 or
                any(type(n) != int or n < 1 for n in size)):
            raise ValueError("Use target [width,height] in positive pixels or scale")
    if job.get("batch_size", 1) != 1:
        raise ValueError("Tiled refinement accepts a single take")


def spans(length, edge, overlap, context, region=None):
    # Keep a small edit in a single tile instead of synthesising competing
    # versions of one object on opposite sides of a grid line.
    if region and region[1] - region[0] <= edge:
        start = max(0, min((sum(region)-edge)//2, length-edge))
        end = min(length, start+edge)
        yield start, end, max(0, start-context), min(length, end+context)
        return
    # Work on an integer sampling grid. Share the exact same rounded boundary
    # on both sides of every span, even for non-integral target ratios.
    start = 0
    while True:
        end = min(length, start + edge)
        yield start, end, max(0, start-context), min(length, end+context)
        if end == length:
            break
        start = end - overlap


def ramp(start, end, length, scale, overlap, single):
    import numpy as np
    a, b = round(start*scale), round(end*scale)
    n = b-a
    weight = np.ones(n, np.float32)
    if single or not overlap:
        return weight
    left = min(n, round((start+overlap)*scale)-a) if start else 0
    right = b-round((end-overlap)*scale) if end < length else 0
    if left:
        weight[:left] *= (np.arange(left) + .5) / left
    if right:
        weight[-right:] *= (np.arange(right)[::-1] + .5) / right
    return weight


def _model_source(original):
    """The image a learned upscaler sees: colour under alpha 0 grown in from the nearest visible colour, so
    hidden colour never reaches the edge. The alpha stays the source's."""
    from PIL import Image
    import numpy as np
    import upscale
    rgba = np.asarray(original)
    if rgba[..., 3].min() == 255:
        return original
    grown = Image.fromarray(upscale.bleed(rgba)).convert("RGBA")
    grown.putalpha(original.getchannel("A"))
    return grown


def refine(job, dest, resolve, render):
    from PIL import Image, ImageChops, ImageOps
    import numpy as np
    from repaint import extend_edges
    from visual import Graph, profiles, repair_graph, work_size, _edit_mask

    paint = job["kind"] in profiles.REPAIR
    with Image.open(resolve(job["input"])) as im:
        original = (im if paint else ImageOps.exif_transpose(im)).convert("RGBA")
    source_size = original.size
    factor = job.get("scale", 1 if paint else 2)
    size = tuple(job.get("target", [round(n * factor) for n in source_size]))
    if min(size) < 1:
        raise ValueError("Empty refinement target")
    mask = _edit_mask(resolve(job["mask"]), source_size) if paint and job.get("mask") else Image.new("L", source_size, 255)
    if "protect" in job:
        with Image.open(resolve(job["protect"])) as protect:
            if protect.size != source_size:
                raise ValueError("protect must match source size")
            mask = ImageChops.multiply(mask, ImageOps.invert(protect.convert("L")))
    base = original.resize(size, Image.Resampling.LANCZOS)
    mask = mask.resize(size, Image.Resampling.BILINEAR)
    if "grain_patches" in job:
        from grain import Matcher
        grain = Matcher(job, base)
    source = base if paint else _model_source(original)
    sx, sy = (a / b for a, b in zip(size, source.size))
    edge, overlap, context = (job.get(k, 0) for k in ("tile_size", "overlap", "context"))
    width, height = size
    weight = np.zeros((height, width), np.float32)
    rgb = np.zeros((height, width, 3), np.float32)
    coverage = np.zeros((height, width), np.uint8)
    seams = np.zeros_like(coverage)
    records = []
    region = mask.getbbox() if paint else None
    rows = list(spans(source.height, edge, overlap, context, region and region[1::2]))
    cols = list(spans(source.width, edge, overlap, context, region and region[::2]))
    for y, bottom, top, ymax in rows:
        for x, right, left, xmax in cols:
            a, b, c, d = round(x*sx), round(y*sy), round(right*sx), round(bottom*sy)
            if a == c or b == d or not mask.crop((a, b, c, d)).getbbox():
                continue
            box = left, top, xmax, ymax
            tile = source.crop(box).convert("RGB")
            local = dict(job, seed=(job["seed"] + len(records)) % (2**63))
            with TemporaryDirectory(dir=dest) as tmp:
                folder = Path(tmp)
                if paint:
                    pad = (0, 0, -tile.width % 16, -tile.height % 16)
                    padded = extend_edges(tile, pad)
                    # Small crops are sampled near the model's training area.
                    work = work_size(local, "inpaint", padded.size)
                    padded.resize(work, Image.Resampling.LANCZOS).save(folder / "source.png")
                    ImageOps.expand(mask.crop(box), pad).resize(work, Image.Resampling.BILINEAR).save(folder / "mask.png")
                    graph = repair_graph(local, folder, work[0] / padded.width)
                else:
                    tile.save(folder / "source.png")
                    g = Graph()
                    up = profiles.loader(job, g)("upscaler")
                    graph = g.save(g("ImageUpscaleWithModel", upscale_model=up,
                                     image=g.load(folder / "source.png")))
                raw = render(graph)
            with Image.open(raw) as im:
                if paint:
                    if im.size != padded.size:
                        im = im.resize(padded.size, Image.Resampling.LANCZOS)
                    patch = im.crop((a-left, b-top, c-left, d-top)).convert("RGB")
                else:
                    # Sample using global output pixel centres, including at
                    # fractional scales. Context absorbs the resampling halo.
                    rx, ry = im.width / tile.width, im.height / tile.height
                    rect = (max(0, (a/sx-left)*rx), max(0, (b/sy-top)*ry),
                            min(im.width, (c/sx-left)*rx), min(im.height, (d/sy-top)*ry))
                    patch = im.convert("RGB").resize((c-a, d-b), Image.Resampling.LANCZOS, rect)
            wx = ramp(x, right, source.width, sx, overlap, len(cols) == 1)
            wy = ramp(y, bottom, source.height, sy, overlap, len(rows) == 1)
            part = np.s_[b:d, a:c]
            fresh = np.asarray(patch, dtype=np.float32)
            prior = rgb[part]
            total = weight[part]
            joint = total > 0
            delta = np.abs(prior[joint] - fresh[joint]).max(axis=1)
            seams[part][joint] = np.maximum(seams[part][joint], np.rint(delta))
            w = wy[:, None] * wx
            total += w
            prior += (fresh - prior) * (w / total)[:, :, None]
            coverage[part] += 1
            records.append(dict(source=box, target=[a,b,c,d], seed=local["seed"], file=raw.name))
    if np.any((np.asarray(mask) > 0) & (coverage == 0)):
        raise ValueError("Missing tile coverage")
    Image.fromarray(coverage).save(dest / "coverage.png")
    Image.fromarray(seams).save(dest / "seams.png")
    info = dict(source=source_size, grid=source.size, target=size, tiles=records,
                overlap_pixels=int((coverage > 1).sum()), max_disagreement=int(seams.max()))
    (dest / "tiles.json").write_text(json.dumps(info, indent=2))
    np.rint(rgb, out=rgb)
    fresh = Image.fromarray(rgb.astype(np.uint8))
    fresh.putalpha(base.getchannel("A"))
    result = dest / ("retouched.png" if paint else "upscaled.png")
    composite = Image.composite(fresh, base, mask)
    if not paint:
        import upscale
        if job.get("anchor", upscale.DEFAULT_ANCHOR):
            anchored = upscale.anchor(composite.convert("RGB"), original)
            anchored.putalpha(composite.getchannel("A"))
            composite = anchored
        upscale.write_record(dest, job, "esrgan", original.size, size, bool(original.getchannel("A").getextrema()[0] < 255),
                             tiles=len(records), anchor=bool(job.get("anchor", upscale.DEFAULT_ANCHOR)), variant=upscale.variant_of(job))
    if "grain_patches" in job:
        composite = grain.apply(composite, mask)
        grain.write(dest)
    composite.save(result)
    return result
