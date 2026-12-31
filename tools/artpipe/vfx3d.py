"""Headless Blender effects, loop compositing and matching atlas passes."""
import json
import math
import re

import capacity

DEFAULT_FRAMES = 8
EFFECTS = ("smoke", "fire", "explosion", "magic_ring", "sparks")
NEUTRAL_PALETTE = ("#666666", "#bfbfbf", "#ffffff")
BLENDS = ("normal", "additive-src-alpha", "additive", "premultiplied", "multiply", "screen")
DEFAULTS = {
    "effect": "smoke",
    "frames": DEFAULT_FRAMES,
    "resolution": 64,
    "sim_resolution": 32,
    "camera": "front",
    "fps": 12,
    "padding": 2,
    "pivot": [0.5, 0.5],
    "loop": False,
    "preview": True,
    "seed": 42,
    "samples": 16,
    "density": 0.8,
    "blur": 0.0,
    "glow": 0.0,
    "blend": "normal",
    "motion_vectors": False,
    "palette": list(NEUTRAL_PALETTE),
}
APPLIES_TO = {
    "sim_resolution": ["smoke", "fire", "explosion"],
    "density": ["smoke", "fire", "explosion"],
}
FACTS = {
    "palette": (
        "When neither palette nor color is supplied, every effect uses the neutral "
        "grey-to-white ramp ['#666666', '#bfbfbf', '#ffffff'] meant for tinting."
    ),
    "render": (
        "Headless Blender Cycles CPU, max_bounces=0, Standard view transform, fixed "
        "orthographic camera for all frames (ortho_scale 4.8 below 48px else 4.5). Every effect "
        "but magic_ring is measured first and framed so the clip fills the picture."
    ),
    "effects": {
        "smoke": (
            "Mantaflow gas (SMOKE inflow, 3 rising emitters at z=-0.95, warmup=5, span=14, "
            "dissolve_speed=24, beta=2.0); volume ramp driven by scaled density."
        ),
        "fire": (
            "Mantaflow gas (BOTH smoke+fuel inflow, 3 rising emitters at z=-0.95, fuel=1.0, "
            "burning_rate=1.15, warmup=5, span=14, dissolve_speed=9, beta=2.0); volume combines "
            "Flame and scaled density (pass a low density such as 0.015 for low-smoke flame)."
        ),
        "explosion": (
            "Mantaflow gas (BOTH smoke+fuel geometry burst, 7 radial emitters, fuel=1.2, "
            "burning_rate=0.6, warmup=0, span=12, dissolve_speed=24, beta=1.0) plus 32 "
            "Geometry Nodes radial cinders."
        ),
        "magic_ring": (
            "Geometry Nodes only (no Mantaflow bake): 2 counter-rotating broken arc rings "
            "(144 segments each) and 52 orbiting motes, on a tilted plane for the front camera and "
            "flat, as a full circle, for the top camera."
        ),
        "sparks": "Geometry Nodes only (no Mantaflow bake): 64 gravity-arcing streaks.",
    },
}


def warnings(job):
    """Fire, blasts and sparks in the neutral grey are easily taken for smoke."""
    if "palette" in job or "color" in job or job.get("effect", job.get("preset")) not in ("fire", "explosion", "sparks"):
        return []
    return ["No colours were given, so the effect is grey, to be tinted later. For a finished look add "
            "\"palette\": three colours from dark to bright, such as embers, flame and core."]


def validate(job):
    """Supplement the common sheet, palette, effect and seed checks in contract."""
    if job.get("camera", "front") not in ("front", "top"):
        raise ValueError("camera must be front or top")
    if "blend" in job and job["blend"] not in BLENDS:
        raise ValueError(f"choose blend from {list(BLENDS)}")
    if type(job.get("motion_vectors", False)) is not bool:
        raise ValueError("motion_vectors must be boolean")
    for field, low, high in (
        ("frames", 2, 256),
        ("resolution", 32, 2048),
        ("sim_resolution", 16, 128),
        ("samples", 1, 256),
    ):
        if field in job and (type(job[field]) is not int or not low <= job[field] <= high):
            raise ValueError(f"{field} must be an integer in {low}..{high}")
    for field, low, high in (("density", 0.0, 10.0), ("blur", 0.0, 16.0), ("glow", 0.0, 10.0)):
        if field in job:
            value = job[field]
            if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
                raise ValueError(f"{field} must be a number in {low}..{high}")
    if "color" in job:
        if "palette" in job or not isinstance(job["color"], str) or not re.fullmatch(r"#[a-fA-F0-9]{6}", job["color"]):
            raise ValueError("use color #rrggbb or palette exclusively")
    n = job.get("frames", DEFAULT_FRAMES)
    cols = min(n, job.get("columns", math.ceil(math.sqrt(n))))
    tile = job.get("resolution", 64) + 2 * job.get("padding", 2)
    if cols * math.ceil(n / cols) * tile**2 > 16384**2:
        raise ValueError("sheet is too large, split the animation into clips")


def _finish(paths, opts):
    """Overlap the extra tail with the head, keeping exactly n distinct samples."""
    from PIL import Image, ImageFilter

    n, size, overlap = opts["frames"], opts["resolution"], opts["overlap"]
    if len(paths) != n + overlap:
        raise ValueError("Missing VFX frames. See blender.log")

    def read(path):
        with Image.open(path) as im:
            if im.mode != "RGBA" or im.size != (size, size) or not im.getchannel("A").getbbox():
                raise ValueError(f"Empty or invalid VFX frame {path.name}")
            # Composite before converting back to straight alpha for the atlas.
            return im.convert("RGBa")

    glow_strength = float(opts.get("glow", DEFAULTS["glow"]))
    blur_radius = float(opts.get("blur", DEFAULTS["blur"]))
    for i, path in enumerate(paths[:n]):
        image = read(path)
        if i < overlap:
            tail = paths[n + i]
            image = Image.blend(read(tail), image, (i + 1) / (overlap + 1))
            tail.unlink()
        if blur_radius > 0:
            image = image.filter(ImageFilter.GaussianBlur(blur_radius))
        image = image.convert("RGBA")
        if glow_strength > 0:
            glow = Image.new("RGBA", image.size, opts["palette"][1])
            halo = image.getchannel("A").filter(ImageFilter.GaussianBlur(size * .023))
            glow.putalpha(halo.point(lambda a: min(175, round(a * glow_strength))))
            image = Image.alpha_composite(glow, image)
            image.paste((0, 0, 0, 0), mask=image.getchannel("A").point(lambda a: 0 if a else 255))
        bounds = image.getchannel("A").getbbox()
        if not bounds or 0 in bounds[:2] or size in bounds[2:]:
            raise ValueError(f"Empty or clipped VFX frame {path.name}")
        image.save(path)
    return paths[:n]


def _flow(a, b):
    """Coarse-to-fine Lucas-Kanade forward flow in pixels (right, down)."""
    import numpy as np
    from PIL import Image

    def resize(plane, size):
        return np.asarray(Image.fromarray(plane).resize((size, size), Image.Resampling.BILINEAR))

    def smooth(plane):
        # Separable 5x5 window.
        for _ in range(2):
            padded = np.pad(plane, ((2, 2), (0, 0)))
            plane = sum(padded[i:i + len(plane)] for i in range(5)).T / 5
        return plane

    def warp(target, x, y):
        last = len(target) - 1
        x, y = x.clip(0, last), y.clip(0, last)
        ix, iy = x.astype(np.int32), y.astype(np.int32)
        nx, ny = np.minimum(ix + 1, last), np.minimum(iy + 1, last)
        fx, fy = x % 1, y % 1
        row0 = target[iy, ix] * (1 - fx) + target[iy, nx] * fx
        row1 = target[ny, ix] * (1 - fx) + target[ny, nx] * fx
        return row0 * (1 - fy) + row1 * fy

    levels = [min(len(a), 256)]
    while levels[-1] > 24:
        levels.append(levels[-1] // 2)
    u = v = np.zeros((levels[-1], levels[-1]), dtype=np.float32)
    for size in reversed(levels):
        src, target = resize(a, size), resize(b, size)
        u, v = (resize(f, size) * (size / len(f)) for f in (u, v))
        y, x = np.indices(src.shape, dtype=np.float32)
        for _ in range(3):
            warped = warp(target, x + u, y + v)
            dy, dx = np.gradient((src + warped) * .5)
            delta = src - warped
            xx, yy, xy, xt, yt = map(smooth, (dx*dx, dy*dy, dx*dy, dx*delta, dy*delta))
            # Regularize textureless regions and limit corrections to one pixel per iteration.
            xx += .0005
            yy += .0005
            det = xx * yy - xy * xy
            u = u + ((yy * xt - xy * yt) / det).clip(-1, 1)
            v = v + ((xx * yt - xy * xt) / det).clip(-1, 1)
    return np.stack([resize(f, len(a)) * (len(a) / len(f)) for f in (u, v)], axis=-1)


def _vectors(dest, paths):
    """Match the packed color atlas exactly, including empty cells and gutters."""
    import numpy as np
    from PIL import Image
    from spatial import write_json

    def signal(path):
        with Image.open(path) as frame:
            alpha = np.asarray(frame.getchannel("A"), dtype=np.float32) / 255
            return alpha * (.5 + np.asarray(frame.convert("L"), dtype=np.float32) / 510)

    atlas = json.loads((dest / "atlas.json").read_text())
    meta = atlas["meta"]
    sheet = Image.new("RGB", (meta["size"]["w"], meta["size"]["h"]), (128, 128, 0))
    src = signal(paths[0])
    unit = len(src) / (4 * 127)
    for i, entry in enumerate(atlas["frames"]):
        if i == len(paths) - 1 and not meta["loop"]:
            break
        target = signal(paths[(i + 1) % len(paths)])
        flow = _flow(src, target)
        if not np.isfinite(flow).all():
            raise ValueError(f"Non-finite flow at frame {i}")
        flow[src == 0] = 0
        tile = np.zeros((*src.shape, 3), dtype=np.uint8)
        tile[..., :2] = (np.rint(flow / unit).clip(-127, 127) + 128).astype(np.uint8)
        rect = entry["frame"]
        sheet.paste(Image.fromarray(tile), (rect["x"], rect["y"]))
        src = target
    sheet.save(dest / "motion_vectors.png")
    meta["motion_vectors"] = {"image": "motion_vectors.png", "method": "optical-flow",
                              "direction": "forward", "axes": ["right", "down"], "channels": "RG",
                              "zero": 128, "pixels_per_unit": unit}
    write_json(dest / "atlas.json", atlas)


def vfx3d(job, dest, resolve, render):
    from spatial import run_blender, write_json
    from sprites import _pack, resolve_palette

    if "effect" in job and "preset" in job:
        raise ValueError("use effect or deprecated preset exclusively")
    effect = job.get("effect", job.get("preset", DEFAULTS["effect"]))
    if effect not in EFFECTS:
        raise ValueError("unknown effect, choose " + ", ".join(EFFECTS))
    opts = {
        **DEFAULTS,
        **{k: v for k, v in job.items() if k != "preset"},
        "effect": effect,
        "palette": resolve_palette(job),
    }
    opts["overlap"] = max(1, opts["frames"] // 4) if opts["loop"] else 0
    opts["threads"] = capacity.threads(8)
    write_json(dest / "vfx3d.json", opts)
    run_blender(dest, "vfx3d_scene.py")

    paths = _finish(sorted((dest / "frames").glob("*.png")), opts)
    sheet = _pack(opts, dest, paths, blend=opts["blend"])
    if opts["motion_vectors"]:
        _vectors(dest, paths)
    return sheet
