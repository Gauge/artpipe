"""Local sprite sheets, cutout rigs, particle simulations and OpenRaster layers."""

import io
import json
import math
from pathlib import Path

import atlaspack
import vid2sheet


def _json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def _int(value, label, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")
    return value


def _size(job, default):
    w, h = job.get("size", default)
    return _int(w, "width"), _int(h, "height")


def _read(path):
    import depth_map
    from PIL import Image, ImageOps
    with Image.open(path) as img:
        return depth_map.eight_bit(ImageOps.exif_transpose(img)).convert("RGBA")


def _pixel_exact_choice(images, requested, *, resampling):
    """Resolve true/false/auto via flat_pixel.measure_pixel_exact and record why."""
    if requested is not None and type(requested) is not bool:
        raise ValueError("pixel_exact must be true, false, or null")
    styles = reasons = None
    if requested is None:
        import flat_pixel
        results = [flat_pixel.measure_pixel_exact(image) for image in images]
        styles = [st.get("kind") for _, _, st in results]
        reasons = [why for _, why, _ in results]
        exact = bool(results) and all(ok for ok, _, _ in results)
        if not results:
            reason = "no source images"
        elif exact:
            reason = reasons[0] if len(reasons) == 1 else f"all {len(reasons)} inputs qualified ({reasons[0]})"
        else:
            reason = next(why for ok, why, _ in results if not ok)
    else:
        exact = requested
        reason = f"explicit pixel_exact={str(requested).lower()}"
    return exact, {
        "requested": requested,
        "auto": requested is None,
        "auto_selected": exact and requested is None,
        "enabled": exact,
        "resampling": "nearest" if exact else resampling,
        "reason": reason,
        "input_styles": styles,
        "input_reasons": reasons,
    }


def _pixel_exact_assets(images):
    """Visible source palette and a transparent canvas colour from that palette."""
    import numpy as np
    chunks = []
    background = None
    for image in images:
        rgba = np.asarray(image.convert("RGBA"), dtype=np.uint8)
        visible = rgba[..., 3] > 0
        pixels = rgba[..., :3][visible]
        if len(pixels):
            if background is None:
                background = tuple(int(v) for v in pixels[0])
            chunks.append(pixels)
    if not chunks:
        return [], (0, 0, 0)
    merged = np.concatenate(chunks, axis=0)
    uniq = np.unique(merged, axis=0)
    return [tuple(int(v) for v in row) for row in uniq], background


def _normalize_transparent_bg(image, background=(0, 0, 0)):
    """Replace hidden RGB under fully transparent pixels without touching alpha or visible RGB."""
    import numpy as np
    from PIL import Image
    rgba = np.asarray(image.convert("RGBA"), dtype=np.uint8).copy()
    rgba[rgba[..., 3] == 0, :3] = background
    return Image.fromarray(rgba, "RGBA")


def _exact_canvas(size, background):
    from PIL import Image
    return Image.new("RGBA", size, (*background, 0))


def _atlas(job, dest, resolve):
    if "frames" in job:
        if not isinstance(job["frames"], list):
            raise ValueError("frames must be a list of PNG paths")
        paths = [resolve(path) for path in job["frames"]]
    else:
        source = resolve(job["input"])
        if source.is_dir():
            paths = vid2sheet.png_sequence(source)
            job = {**vid2sheet.directory_playback(source, len(paths)), **job}
        else:
            defaults, paths = vid2sheet.read_sequence(source)
            job = {**defaults, **job}
            paths = [resolve(p) for p in paths]
    if not paths:
        raise ValueError("no frames to pack")
    return _pack(job, dest, paths, blend=job.get("blend", "normal"))


def durations_ms(n, fps):
    return [round((i + 1) * 1000 / fps) - round(i * 1000 / fps) for i in range(n)]


def unique_frame_names(names, *, explicit=None, fallback="frame"):
    """Return one unique nonempty frame name per frame: caller's names if given, else name_00 ... on collisions."""
    count = len(names)
    if explicit is not None:
        if (not isinstance(explicit, list) or len(explicit) != count
                or any(not isinstance(item, str) or not item.strip() for item in explicit)):
            raise ValueError(f"frame_names must be a list of {count} nonempty names")
        cleaned = [item.strip() for item in explicit]
        if len(set(cleaned)) != count:
            raise ValueError("frame_names must be unique")
        return cleaned
    width = max(2, len(str(max(0, count - 1))))
    cleaned = [item if isinstance(item, str) and item.strip() else f"{fallback}_{i:04d}.png"
               for i, item in enumerate(names)]
    if len(set(cleaned)) == count:
        return cleaned
    counts = {}
    for item in cleaned:
        counts[item] = counts.get(item, 0) + 1
    used = {item for item, total in counts.items() if total == 1}
    seen = {}
    out = []
    for item in cleaned:
        if counts[item] == 1:
            out.append(item)
            continue
        suffix = Path(item).suffix
        stem = item[:-len(suffix)] if suffix else item
        k = seen.get(item, 0)
        while True:
            cand = f"{stem}_{k:0{width}d}{suffix}"
            k += 1
            if cand not in used:
                used.add(cand)
                seen[item] = k
                out.append(cand)
                break
    return out


def _pack(job, dest, paths, loop=True, blend="normal", pixel_exact_report=None, background=None):
    """Keep frame bounds. Extrude edges into the gutter, never into the UV rect."""
    import numpy as np
    from PIL import Image
    exact = bool(pixel_exact_report and pixel_exact_report.get("enabled"))
    native_frames = "texturepacker" in job
    bg_rgba = (*background, 0) if (exact and background is not None) else (0, 0, 0, 0)
    fps = float(job.get("fps", 24))
    if not math.isfinite(fps) or not (0 < fps <= 1000):
        raise ValueError("fps must be positive and no more than 1000")
    n = len(paths)
    pad = _int(job.get("padding", 2), "padding", 0)
    sizes = []
    for path in paths:
        with Image.open(path) as img:
            sizes.append(img.size[::-1] if img.getexif().get(274) in (5, 6, 7, 8) else img.size)
    w = max(s[0] for s in sizes)
    h = max(s[1] for s in sizes)
    cols = _int(job.get("columns", math.ceil(math.sqrt(n * h / w))), "columns")
    cols = min(n, cols)
    rows = math.ceil(n / cols)
    cw, ch = w + 2 * pad, h + 2 * pad
    width, height = cols * cw, rows * ch
    if width * height > 16384**2:
        raise ValueError(f"sheet {width}x{height} is too large, split the animation into clips")
    sheet = Image.new("RGBA", (width, height), bg_rgba)
    px, py = map(float, job.get("pivot", [0.5, 0.5]))
    if not (0 <= px <= 1 and 0 <= py <= 1):
        raise ValueError("sheet pivot must be normalized [0..1, 0..1], from the top left")
    frames, thumbs = [], []
    durations = job.get("durations_ms")
    if durations is None:
        durations = durations_ms(n, fps)
    if len(durations) != n:
        raise ValueError("supply one duration in ms per frame")
    raw_names = [path.relative_to(dest).as_posix() if job.get("kind") == "dirsprite" else path.name for path in paths]
    frame_names = unique_frame_names(raw_names, explicit=job.get("frame_names"))
    for i, path in enumerate(paths):
        src = _read(path)
        dx, dy = round((w - src.width) * px), round((h - src.height) * py)
        cell = Image.new("RGBA", (w, h), bg_rgba)
        cell.paste(src, (dx, dy))
        x, y = (i % cols) * cw, (i // cols) * ch
        if native_frames:
            tile_source, tile_x, tile_y = src, x + dx, y + dy
        else:
            tile_source, tile_x, tile_y = cell, x, y
        tile = np.pad(np.asarray(tile_source), ((pad, pad), (pad, pad), (0, 0)), mode="edge")
        sheet.paste(Image.fromarray(tile), (tile_x, tile_y))
        frames.append(
            {
                "filename": frame_names[i],
                "frame": {"x": tile_x + pad, "y": tile_y + pad, "w": tile_source.width, "h": tile_source.height},
                "duration": _int(durations[i], "frame duration"),
                "pivot": {"x": px, "y": py},
                "sourceSize": {"w": tile_source.width, "h": tile_source.height},
                "sourceOffset": {"x": 0, "y": 0},
                "rotated": False,
                "trimmed": False,
            }
        )
        if job.get("preview", True):
            cell.thumbnail((384, 384), Image.Resampling.NEAREST if exact else Image.Resampling.LANCZOS)
            thumbs.append(cell)
    sheet.save(dest / "atlas.png")
    repeat = job.get("loop", loop)
    meta = {
        "image": "atlas.png",
        "format": "RGBA8888",
        "size": {"w": width, "h": height},
        "origin": "top-left",
        "alpha": "straight",
        "blend": blend,
        "padding": pad,
        "fps": fps,
        "loop": repeat,
        "columns": cols,
        "rows": rows,
        "durationUnit": "ms",
    }
    meta.update({k: job[k] for k in ("pixels_per_unit", "sockets") if k in job})
    if pixel_exact_report is not None:
        meta["pixel_exact"] = exact
        meta["pixel_exact_auto"] = bool(pixel_exact_report.get("auto_selected"))
        meta["pixel_exact_report"] = pixel_exact_report
    atlas_doc = {"frames": frames, "meta": meta}
    _json(dest / "atlas.json", atlas_doc)
    if thumbs:
        thumbs[0].save(
            dest / "preview.webp",
            save_all=True,
            append_images=thumbs[1:],
            duration=durations,
            loop=0 if repeat else 1,
            lossless=True,
            method=2,
        )
    if "texturepacker" in job or "ktx2" in job or "image_formats" in job:
        import webformats
        webformats.validate_delivery_options(job)
        if "texturepacker" in job:
            webformats.write_texturepacker(
                atlas_doc,
                dest,
                primary_name="atlas.tp.json",
                array_name="atlas.tp-array.json",
                layout=job["texturepacker"],
                clip_name=job.get("id"),
            )
        webformats.emit_image_companions(job, dest / "atlas.png", color_space="srgb")
    return dest / "atlas.png"


def _animated(job, dest, draw, *, loop=True, blend="normal", pixel_exact_report=None, background=None):
    count = _int(job.get("count", 24), "count")
    folder = dest / "frames"
    folder.mkdir()
    files = []
    for i in range(count):
        frame = draw(i, count)
        path = folder / f"{i:04d}.png"
        frame.save(path)
        files.append(path)
    return _pack(job, dest, files, loop, blend, pixel_exact_report=pixel_exact_report, background=background)


def _value(keys, frame, n, channel, default, loop, ease):
    pts = [(k["frame"], float(k[channel])) for k in keys if channel in k]
    if not pts:
        return default
    if len(pts) == 1:
        return pts[0][1]
    if loop:
        pts = [(pts[-1][0] - n, pts[-1][1]), *pts, (n + pts[0][0], pts[0][1])]
    if frame <= pts[0][0]:
        return pts[0][1]
    for (a, av), (b, bv) in zip(pts, pts[1:]):
        if frame == b:
            return bv
        if frame < b:
            f = (frame - a) / (b - a)
            if ease == "smooth":
                f = f * f * (3 - 2 * f)
            if ease == "hold":
                return av
            return av + (bv - av) * f
    return pts[-1][1]


def _translate(x, y):
    import numpy as np
    return np.array([[1.0, 0, x], [0, 1.0, y], [0, 0, 1.0]])


def _animate(job, dest, resolve):
    import numpy as np
    from PIL import Image
    size = _size(job, [512, 512])
    count = _int(job.get("count", 24), "count")
    loop = job.get("loop", True)
    parts = {}
    for part in job["parts"]:
        name = part["name"]
        if name in parts:
            raise ValueError(f"duplicate part {name}")
        image = _read(resolve(part["input"]))
        if "crop" in part:
            image = image.crop(tuple(part["crop"]))
        keys = sorted(part.get("keys", []), key=lambda k: k["frame"])
        indexes = [_int(k["frame"], "key frame", 0) for k in keys]
        if len(set(indexes)) != len(keys) or any(i >= count for i in indexes):
            raise ValueError(f"{name} requires unique keyframes in 0..{count - 1}")
        if part.get("ease", "smooth") not in ("smooth", "linear", "hold"):
            raise ValueError("ease must be smooth, linear or hold")
        parts[name] = part, image, keys
    if not parts:
        raise ValueError("provide at least one sprite part")
    source_images = [entry[1] for entry in parts.values()]
    exact, pixel_exact_report = _pixel_exact_choice(
        source_images, job.get("pixel_exact"), resampling="bicubic"
    )
    _, background = _pixel_exact_assets(source_images) if exact else ([], (0, 0, 0))
    if exact:
        parts = {
            name: (part, _normalize_transparent_bg(img, background), keys)
            for name, (part, img, keys) in parts.items()
        }

    def draw(i, n):
        world = {}

        def pose(name, chain=()):
            if name in chain:
                raise ValueError("cycle in cutout hierarchy")
            if name in world:
                return world[name]
            if name not in parts:
                raise ValueError(f"unknown parent {name}")
            part, _, keys = parts[name]
            parent = part.get("parent")
            base = pose(parent, (*chain, name)) if parent else np.eye(3)

            def prop(channel, default):
                return _value(
                    keys, i, n, channel, part.get(channel, default), loop, part.get("ease", "smooth")
                )

            x, y = part.get("at", [0, 0])
            angle = math.radians(prop("angle", 0))
            sx, sy = prop("sx", 1), prop("sy", 1)
            c, s = math.cos(angle), math.sin(angle)
            mat = np.array([[c * sx, -s * sy, 0], [s * sx, c * sy, 0], [0, 0, 1]])
            world[name] = base @ _translate(x + prop("x", 0), y + prop("y", 0)) @ mat
            return world[name]

        canvas = _exact_canvas(size, background) if exact else Image.new("RGBA", size)
        for name, (part, img, keys) in parts.items():
            px, py = part.get("pivot", [img.width / 2, img.height / 2])
            matrix = pose(name) @ _translate(-px, -py)
            opacity = _value(
                keys, i, n, "opacity", part.get("opacity", 1), loop, part.get("ease", "smooth")
            )
            if not 0 <= opacity <= 1:
                raise ValueError("opacity must be in 0..1")
            if not opacity or abs(np.linalg.det(matrix)) < 1e-8:
                continue
            w, h = img.size
            corners = matrix @ np.array([[0, w, 0, w], [0, 0, h, h], [1, 1, 1, 1]])
            x, y = np.maximum(0, np.floor(corners.min(axis=1)[:2]).astype(int) - 1)
            right, bottom = np.minimum(size, np.ceil(corners.max(axis=1)[:2]).astype(int) + 1)
            if right <= x or bottom <= y:
                continue
            inverse = np.linalg.inv(matrix) @ _translate(x, y)
            resampling = Image.Resampling.NEAREST if exact else Image.Resampling.BICUBIC
            layer = img.transform(
                (int(right - x), int(bottom - y)),
                Image.Transform.AFFINE,
                tuple(inverse[:2].ravel()),
                resampling,
            )
            if opacity < 1:
                layer.putalpha(layer.getchannel("A").point(lambda a: round(a * opacity)))
            canvas.alpha_composite(layer, (int(x), int(y)))
        if exact:
            canvas = _normalize_transparent_bg(canvas, background)
        return canvas

    return _animated(job, dest, draw, pixel_exact_report=pixel_exact_report,
                     background=background if exact else None)


PARTICLE_EFFECTS = ("motes", "embers", "burst", "frost")
NEUTRAL_PALETTE = ("#666666", "#bfbfbf", "#ffffff")
PARTICLE_DEFAULTS = {
    "effect": "motes",
    "size": [256, 256],
    "count": 24,
    "amount": 32,
    "fps": 24,
    "padding": 2,
    "pivot": [0.5, 0.5],
    "loop": True,
    "preview": True,
    "intensity": 1.0,
    "radius": 1.0,
    "seed": 42,
    "palette": list(NEUTRAL_PALETTE),
}
PARTICLE_FACTS = {
    "palette": (
        "When neither palette nor color is supplied, every effect uses the neutral "
        "grey-to-white ramp ['#666666', '#bfbfbf', '#ffffff'] meant for tinting."
    ),
    "blend": "additive-src-alpha (emitted radiance encoded as straight RGBA for every effect).",
    "effects": {
        "motes": "cyclic staggered lifetimes (t = i / count); drifting glowing particles with occasional cross spikes",
        "embers": "cyclic staggered lifetimes (t = i / count); rising stretched trails with a fast-cycle subset",
        "burst": "one-shot radial shock front (t = i / max(count - 1, 1)) with center flash, drag and gravity; loop defaults to false",
        "frost": "cyclic staggered lifetimes (t = i / count); falling rotating particles with 3-ray crystal glints",
    },
}


def resolve_palette(job):
    """Resolve explicit palette or tint color, else one neutral grey-to-white ramp."""
    if "palette" in job and "color" in job:
        raise ValueError("use color #rrggbb or palette exclusively")
    if "palette" in job:
        return list(job["palette"])
    if "color" in job:
        from PIL import ImageColor
        rgb = ImageColor.getrgb(job["color"])
        dark = bytes(round(c * 0.4) for c in rgb).hex()
        light = bytes(round(c + 0.6 * (255 - c)) for c in rgb).hex()
        return ["#" + dark, job["color"], "#" + light]
    return list(NEUTRAL_PALETTE)


def _particles(job, dest):
    """Analytic drag, gravity and advection. Sample whole lifetimes, never duplicate frame zero."""
    import numpy as np
    from PIL import Image, ImageColor
    if "effect" in job and "preset" in job:
        raise ValueError("use effect or deprecated preset exclusively")
    effect = job.get("effect", job.get("preset", PARTICLE_DEFAULTS["effect"]))
    if effect not in PARTICLE_EFFECTS:
        raise ValueError("unknown effect, choose " + ", ".join(PARTICLE_EFFECTS))
    w, h = _size(job, PARTICLE_DEFAULTS["size"])
    scale = min(w, h)
    palette = [
        np.array(ImageColor.getrgb(c), dtype=np.float32) / 255
        for c in resolve_palette(job)
    ]
    halo, color, core = palette
    burst = effect == "burst"
    amount = _int(job.get("amount", PARTICLE_DEFAULTS["amount"]), "amount")
    rng = np.random.default_rng(job.get("seed", PARTICLE_DEFAULTS["seed"]))
    samples = rng.uniform(size=(amount, 8))
    gain = float(job.get("intensity", PARTICLE_DEFAULTS["intensity"]))
    radius_scale = float(job.get("radius", PARTICLE_DEFAULTS["radius"]))
    if gain <= 0 or radius_scale <= 0:
        raise ValueError("intensity and radius must be positive")
    yy = np.minimum(np.arange(h), np.arange(h)[::-1])[:, None]
    xx = np.minimum(np.arange(w), np.arange(w)[::-1])[None, :]
    edge = np.clip(np.minimum(yy, xx) / (scale * 0.056), 0, 1).astype(np.float32)
    if burst:  # a flash wider than its cell ends round, not in the square of the cell
        out = np.hypot((np.arange(h)[:, None] + 0.5) / h * 2 - 1, (np.arange(w)[None, :] + 0.5) / w * 2 - 1)
        soft = np.clip((1 - out) / 0.25, 0, 1)
        edge = edge * (soft * soft * (3 - 2 * soft)).astype(np.float32)

    def draw(i, n):
        t = i / max(n - 1, 1) if burst else i / n
        rgb = np.zeros((h, w, 3), dtype=np.float32)

        def glow(x, y, radius, energy, angle=0.0, stretch=1.0, spike=0.0, tint=None):
            if energy < 0.001:
                return
            r = max(0.44, radius * radius_scale * scale)
            cx, cy = x * w, y * h
            margin = max(10, stretch * 4) * r
            x0, x1 = max(0, int(cx - margin)), min(w, int(cx + margin) + 1)
            y0, y1 = max(0, int(cy - margin)), min(h, int(cy + margin) + 1)
            if x0 >= x1 or y0 >= y1:
                return
            u = (np.arange(x0, x1, dtype=np.float32)[None, :] + 0.5 - cx) / r
            v = (np.arange(y0, y1, dtype=np.float32)[:, None] + 0.5 - cy) / r
            c, s = math.cos(angle), math.sin(angle)
            a, b = (u * c + v * s) / stretch, v * c - u * s
            d = a * a + b * b
            light = np.exp(-d * 1.75)[..., None] * core * 2.4
            light += np.exp(-d * 0.32)[..., None] * (tint if tint is not None else color) * 0.88
            light += np.exp(-(u * u + v * v) * 0.035)[..., None] * halo * 0.17
            if spike:
                rays = np.exp(-0.35 * np.abs(a) - 4 * np.abs(b)) + np.exp(
                    -0.50 * np.abs(b) - 4 * np.abs(a)
                )
                light += rays[..., None] * spike * core
            rgb[y0:y1, x0:x1] += light * energy

        if burst:
            # Shock front, a bright leading rim followed by soft scattered light.
            yy, xx = np.ogrid[0:h, 0:w]
            d = np.hypot((xx + 0.5 - w * 0.5) / scale, (yy + 0.5 - h * 0.5) / scale)
            wave = 0.4 * (1 - math.exp(-5 * t))
            front = np.exp(-(((d - wave) / (0.004 + 0.017 * t)) ** 2))
            scatter = np.exp(-(((d - wave) / 0.026) ** 2))
            rgb += (front[..., None] * color * 0.68 + scatter[..., None] * halo * 0.28) * math.exp(
                -6 * t
            )
            glow(0.5, 0.5, 0.042, 2.1 * math.exp(-11 * t), spike=2.2)
        for a, b, c, d, e, f, g, j in samples:
            phase = math.tau * a
            size = 0.002 + (0.003 + 0.006 * f) * g
            if burst:
                life = 0.46 + 0.51 * b
                age = t / life
                if age >= 1:
                    continue
                speed = 0.54 + 0.78 * c
                displacement = speed * (-math.expm1(-2.9 * t)) / 2.9
                vx, vy = math.cos(phase), math.sin(phase)
                x = 0.5 + vx * displacement * scale / w
                y = 0.5 + (vy * displacement + 0.103 * t * t) * scale / h
                strength = (1 - age) ** 1.7 * (0.38 + 1.2 * e)
                angle = math.atan2(
                    speed * math.exp(-2.9 * t) * vy + 0.206 * t, speed * math.exp(-2.9 * t) * vx
                )
                glow(x, y, size * 0.94, strength, angle, 1 + (3 + 5 * d) * math.exp(-6 * t), 0.42 * j)
            else:
                age = (a + t * (1 + (effect == "embers" and e > 0.6))) % 1
                rise = 1 - age
                shimmer = math.sin(math.tau * (t * (1 + int(d * 3)) + f))
                fade = math.sin(math.pi * age) ** 1.4
                energy = fade * (0.18 + 0.86 * c) * (0.80 + 0.2 * shimmer)
                drift = 0.047 * math.sin(age * math.tau + math.tau * c)
                if effect == "motes":
                    y = 0.17 + 0.68 * b + (0.38 + 0.17 * j) * (0.5 - age)
                    x = 0.08 + 0.84 * d + drift + 0.035 * math.cos(t * math.tau + phase)
                    glow(x, y, size, energy, angle=0.4 * shimmer, spike=(1.5 if e > 0.7 else 0.2))
                elif effect == "embers":
                    y = 0.98 - 0.90 * age
                    x = 0.48 + (b - 0.5) * (0.38 + 0.44 * age) + drift + 0.10 * age
                    glow(x, y, size * 0.68, energy * 1.55, -1.4 + 0.32 * shimmer, 1.6 + 2.7 * d)
                else:
                    x = 0.10 + 0.80 * b + drift + 0.044 * math.cos(age * 6 + phase)
                    y = 0.03 + 0.94 * age
                    glow(x, y, size * 0.76, energy, phase + math.pi * rise, 1.0 + 0.45 * e, 0.55)
                    if c > 0.69:
                        for ray in range(3):
                            glow(
                                x,
                                y,
                                size * 0.25,
                                energy * 0.6,
                                phase + math.pi * rise + ray * math.pi / 3,
                                9.0,
                            )
        # Encode emitted radiance as straight RGBA. On black, RGB*alpha recovers the glow.
        tone = -np.expm1(-rgb * gain)
        alpha = tone.max(axis=2, keepdims=True)
        rgba = np.concatenate([tone / np.maximum(alpha, 1e-6), alpha], axis=2)
        rgba[:, :, 3] *= edge
        pixels = np.rint(rgba * 255).astype(np.uint8)
        pixels[pixels[:, :, 3] == 0] = 0
        return Image.fromarray(pixels)

    return _animated(job, dest, draw, loop=not burst, blend="additive-src-alpha")


def _png(img):
    data = io.BytesIO()
    img.save(data, format="PNG")
    return data.getvalue()


def _layers(job, dest, resolve):
    import compose
    return compose.run_legacy_layers(job, dest, resolve)


def warnings(job, dest):
    """Report an automatic pixel-art choice in the step answer as well as atlas.json."""
    if job.get("kind") != "animate":
        return []
    path = Path(dest) / "atlas.json"
    if not path.is_file():
        return []
    report = json.loads(path.read_text(encoding="utf-8")).get("meta", {}).get("pixel_exact_report", {})
    if report.get("auto_selected"):
        why = report.get("reason") or "measured pixel grid and small palette"
        return [f"Pixel-art exact mode was chosen automatically ({why}); nearest resampling kept whole source pixels and preserved opacity."]
    return []


def sprites(job: dict, dest: Path, resolve: callable, render: callable) -> Path:
    kind = job["kind"]
    if kind == "video":
        from video import video
        return video(job, dest, resolve, render)
    if kind == "interpolate":
        from interpolate import interpolate
        return interpolate(job, dest, resolve, render)
    if kind == "multiview":
        from multiview import multiview
        return multiview(job, dest, resolve, render)
    if kind == "vid2sheet":
        return vid2sheet.vid2sheet(job, dest, resolve, render)
    if kind == "atlas":
        return _atlas(job, dest, resolve)
    if kind == "atlaspack":
        return atlaspack.atlaspack(job, dest, resolve, render)
    if kind == "animate":
        return _animate(job, dest, resolve)
    if kind == "particles":
        return _particles(job, dest)
    if kind == "layers":
        return _layers(job, dest, resolve)
    raise ValueError(f"unknown sprite job {kind}")
