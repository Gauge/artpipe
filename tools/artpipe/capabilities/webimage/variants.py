"""Geometry and decoded delivery checks for stills and short animations."""
from io import BytesIO
from itertools import accumulate

from PIL import Image, ImageChops, ImageCms, ImageOps, ImageStat

import depth_map
import webformats
from vid2sheet import png_sequence
from .plan import animation_name


def fit(image, row):
    w, h = row["size"]
    x, y, sw, sh = row.get("rect", [0, 0, *image.size])
    boxes = row.get("protect", [])
    for l, t, width, height in [[x, y, sw, sh], *boxes]:
        if l+width > image.width or t+height > image.height:
            raise ValueError("Source rectangle or protected box outside image")
    pad = row.get("fit") == "pad"
    scale = (min if pad else max)(w/sw, h/sh)

    def axis(i, origin, extent, span):
        limit = origin + extent - span
        centre = (origin + limit) / 2
        if boxes:
            lo = max(b[i]+b[i+2] for b in boxes) - span
            hi = min(b[i] for b in boxes)
            centre = min(hi, max(lo, centre)) if lo <= hi else (lo+hi)/2
        return max(origin, min(limit, centre))

    if not pad:
        cw, ch = min(sw, w/scale), min(sh, h/scale)
        x, y = axis(0, x, sw, cw), axis(1, y, sh, ch)
        sw, sh = cw, ch
    clipped = [i for i, (l, t, bw, bh) in enumerate(boxes)
               if l < x-1e-6 or t < y-1e-6 or l+bw > x+sw+1e-6 or t+bh > y+sh+1e-6]
    size = (max(1, round(sw*scale)), max(1, round(sh*scale)))
    # Isolate the source rect so the resampling kernel cannot sample neighbouring art.
    rx, ry, rw, rh = row.get("rect", [0, 0, *image.size])
    crop = image.crop((rx, ry, rx+rw, ry+rh))
    part = crop.resize(size, Image.Resampling.LANCZOS,
                       (x-rx, y-ry, min(rw, x-rx+sw), min(rh, y-ry+sh)))
    canvas = Image.new("RGBA", (w, h), row.get("matte", (0, 0, 0, 0)))
    offset = ((w-size[0])//2, (h-size[1])//2)
    canvas.alpha_composite(part, offset)
    return canvas, dict(source=[x, y, sw, sh], clipped=clipped, scale=scale, offset=offset, size=[w, h])


def derivatives(step, src, dest):
    with Image.open(src) as source:
        image = depth_map.eight_bit(ImageOps.exif_transpose(source)).convert("RGBA")
        icc = source.info.get("icc_profile")
    (dest / "derivatives").mkdir()
    files, encoded = {}, {}
    for row in step["derivatives"]:
        name, fmt = row["name"], row.get("format", "png")
        canvas, facts = fit(image, row)
        files[name] = f"derivatives/{name}.{fmt}"
        if fmt == "jpeg":
            canvas = canvas.convert("RGB")
        facts["alpha"] = webformats.transparent(canvas)
        options = {"icc_profile": icc} if icc else {}
        if fmt == "webp":
            options.update(lossless=step["lossless"], method=step["method"], exact=True)
        cap = row.get("max_bytes")
        lossy = fmt == "jpeg" or fmt == "webp" and not step["lossless"]
        low, high = 1, step["quality"] if lossy else 1
        best = None
        quality = high
        while low <= high:
            buf = BytesIO()
            canvas.save(buf, format=fmt, quality=quality, **options)
            data = buf.getvalue()
            fits = cap is None or len(data) <= cap
            if best is None or fits or len(data) < len(best):
                best = data
                facts.update(quality=quality if lossy else None, bytes=len(data), within_budget=fits)
            if fits:
                low = quality + 1
            else:
                high = quality - 1
            quality = (high+low)//2
        (dest / files[name]).write_bytes(best)
        encoded[name] = facts
    return dict(files=files, encoded=encoded)


def animation(step, src, dest):
    a = step["animation"]
    fmt = a["format"]
    paths = png_sequence(src)
    times = a["durations_ms"]
    if len(times) == 1:
        times = times * len(paths)
    if len(paths) < 2 or len(times) != len(paths):
        raise ValueError("Supply two or more PNGs and matching durations")
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    frames = []
    for path in paths:
        with Image.open(path) as im:
            frame = depth_map.eight_bit(im).convert("RGBA")
        if frames and frame.size != frames[0].size:
            raise ValueError("Expected registered PNGs")
        frame.info.clear()
        if a["alpha"] == "opaque":
            frame = Image.alpha_composite(Image.new("RGBA", frame.size, a["matte"]), frame)
        if fmt == "gif" and any(frame.getchannel("A").histogram()[1:255]):
            raise ValueError("GIF requires binary alpha or an opaque matte")
        frames.append(frame)
    extra = dict(icc_profile=profile) if fmt != "gif" else dict(disposal=2, optimize=False)
    if fmt == "webp":
        extra.update(lossless=step["lossless"], quality=step["quality"], method=step["method"])
    path = dest / animation_name(fmt)
    frames[0].save(path, format="PNG" if fmt == "apng" else fmt, save_all=True,
                   append_images=frames[1:], duration=times, loop=a.get("loop", 0), **extra)
    elapsed = index = error = end = 0
    decoded = []
    ends = list(accumulate(times))
    with Image.open(path) as im:
        for i in range(im.n_frames):
            im.seek(i)
            current = im.convert("RGBA")
            if not i:
                first = current
            duration = round(im.info.get("duration", 0))
            decoded.append(duration)
            end += duration
            while index < len(ends) and elapsed < end:
                diff = ImageChops.difference(current.getchannel("A"), frames[index].getchannel("A"))
                error = max(error, diff.getextrema()[1])
                elapsed = min(ends[index], end)
                index += elapsed == ends[index]
    if end != ends[-1] or error or not set(accumulate(decoded)) <= set(ends):
        raise ValueError(f"Decoded timing or alpha mismatch: {decoded}, alpha error {error}")
    seam = ImageStat.Stat(ImageChops.difference(first, current)).mean
    return dict(files={fmt: path.name}, animation=dict(**a, decoded_ms=decoded,
                bytes=path.stat().st_size, endpoint_mae=seam, alpha_max_error=error, depth=8))
