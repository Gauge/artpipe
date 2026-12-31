"""Registered, straight-alpha lighting textures for a sprite or a PNG sequence."""

import json
import math
from pathlib import Path

import depth_map
from mask_distance import precise_distance
import normalmap
import vid2sheet


MAPS = ("albedo", "normal", "height", "ao", "roughness", "emissive", "rim")
METHODS = ("bevel", "luminance", "depth", "photometric")
DEFAULTS = {
    "method": "depth", "bevel": None, "blur": 0, "strength": 4, "kernel": "scharr",
    "convention": "opengl", "invert": False, "quantize": 0, "stability": 0,
    "ao_radius": 4, "ao_strength": 2, "roughness": 0.5, "roughness_luma": 0,
    "emissive_threshold": 1, "rim_width": 2, "preview": False,
}
ROUND = 4  # bevel strength at which a disc becomes a half ball
CHOICES = {}
DEPTH = {"engine": "da2_small", "model": "depth", "resolution": 700, "multiview": False}
ENGINES = {"da2_small": None, "da3": "depth", "da3_mono": "depth-mono"}      # the profile each one loads in ComfyUI
DA3_ONLY = ("model", "resolution", "multiview")
LIMITATIONS = "On 8 of 12 new sprites its slopes were less than 20 degrees off, not on all. Look at each one before you use it."
BATCH = 64_000_000  # pixels whose depth is held in memory at once
FIT_FILES = {"fit.json": "json", "residual.png": "image", "poor.png": "image"}
FIELDS = "input lights tolerance max_poor_fraction " + " ".join(DEFAULTS | DEPTH)
REQUIRED = "input"


def method(job):
    """The caller's method. Without one the depth model, or bevel when the step names a bevel width."""
    return job.get("method", "bevel" if "bevel" in job else DEFAULTS["method"])


def engine(job):
    """The depth model of a step, or None for the other methods. Settings that only Depth Anything 3 has select it."""
    if method(job) != "depth":
        return None
    if "engine" in job:
        return job["engine"]
    if job.get("model") == ENGINES["da3_mono"]:
        return "da3_mono"
    return "da3" if any(field in job for field in DA3_ONLY) else DEPTH["engine"]


def model(job):
    """The model profile that ComfyUI loads for a step, or None."""
    return job.get("model") or ENGINES.get(engine(job))


def validate(job):
    """Planning and description work without the image stack installed."""
    cfg = DEFAULTS | job | {"method": method(job)}
    if cfg["method"] not in METHODS:
        raise ValueError(f"choose method from {METHODS}")
    if cfg["method"] == "depth":
        chosen = engine(job)
        if chosen not in ENGINES:
            raise ValueError(f"depth engine must be one of {', '.join(ENGINES)}")
        if chosen == "da2_small" and (extra := [field for field in DA3_ONLY if field in job]):
            raise ValueError(f"{', '.join(extra)} belongs to engine da3 or da3_mono, not da2_small")
        if chosen == "da3_mono" and model(job) != ENGINES[chosen]:
            raise ValueError("engine da3_mono has its own model. Leave model out or use engine da3")
        res = job.get("resolution", DEPTH["resolution"])
        if type(res) is not int or not 140 <= res <= 2520 or res % 14:
            raise ValueError("depth resolution must be a multiple of 14 in 140..2520")
        if type(job.get("multiview", False)) is not bool:
            raise ValueError("multiview must be boolean")
    elif DEPTH.keys() & job.keys():
        raise ValueError("engine, model, resolution and multiview require method depth")
    if "bevel" in job and cfg["method"] != "bevel":
        raise ValueError("bevel width requires method bevel")
    if isinstance(job.get("input"), list) and cfg["method"] != "photometric":
        raise ValueError("An ordered image list requires method photometric")
    if cfg["method"] == "photometric":
        for key in ("tolerance", "max_poor_fraction"):
            if key in job and (type(job[key]) not in (int, float) or not 0 <= job[key] <= 1):
                raise ValueError(f"{key} must be in 0..1")
        lights = job.get("lights")
        if (not isinstance(lights, list) or len(lights) < 3 or any(
                not isinstance(v, list) or len(v) != 3 or
                not all(type(n) in (int, float) and math.isfinite(n) for n in v) or not any(v)
                for v in lights)):
            raise ValueError("photometric needs at least three nonzero [x,y,z] light directions")
        if {"stability", "kernel", "strength", "blur"} & job.keys():
            raise ValueError("photometric solves normals directly without stability, kernel, strength or blur")
        if isinstance(job.get("input"), list) and len(job["input"]) != len(lights):
            raise ValueError("Supply one image per light")
    elif {"lights", "tolerance", "max_poor_fraction"} & job.keys():
        raise ValueError("lights require method photometric")
    normalmap.validate({k: cfg[k] for k in ("strength", "kernel", "convention", "invert", "quantize")})
    for k, low, high in (
        ("blur", 0, 128), ("ao_radius", 0, 128), ("ao_strength", 0, 128),
        ("rim_width", 0, 65536), ("stability", 0, 1),
        ("roughness", 0, 1), ("roughness_luma", -1, 1), ("emissive_threshold", 0, 1),
    ):
        if type(cfg[k]) not in (float, int) or not low <= cfg[k] <= high:
            raise ValueError(f"{k} must be in {low}..{high}")
    if cfg["bevel"] is not None and (type(cfg["bevel"]) not in (float, int) or not 0 < cfg["bevel"] <= 65536):
        raise ValueError("bevel must be in (0, 65536] or null")
    if cfg["stability"] == 1:
        raise ValueError("stability must be less than 1")
    if type(cfg["preview"]) is not bool:
        raise ValueError("preview must be boolean")


def _sources(source, resolve):
    if source.is_dir():
        paths = vid2sheet.png_sequence(source)
        timing = vid2sheet.directory_playback(source, len(paths))
    elif source.suffix.lower() == ".json":
        timing, paths = vid2sheet.read_sequence(source)
    else:
        return [source], None
    if not paths:
        raise ValueError("expected PNG frames")
    # Record each frame's digest as well as the input directory or manifest.
    return [resolve(p) for p in paths], timing


def _depths(paths, size, cfg, dest, render):
    """Depth 0..1 for each picture, white near. A PNG would round it to 256 levels, and a sprite seldom spans half of them:
    the slopes would turn into terraces. So one picture is saved unrounded. Multiview is packed into one render per batch, and
    ComfyUI's grid works in 8 bits, so its steps are smoothed instead."""
    import numpy as np
    from PIL import Image

    if cfg.get("engine") == "da2_small":
        import layer_depth

        count = max(1, BATCH // (size[0] * size[1]))
        for start in range(0, len(paths), count):      # the model is loaded once for each batch
            for value in layer_depth.estimate(paths[start:start + count], clip=False):
                if value.shape != size[::-1]:
                    raise ValueError("depth did not preserve sprite dimensions")
                yield depth_map.spread(value.astype(np.float64)).astype(np.float32)
        return
    import visual

    depth = {"kind": "depth", "engine": "da3", "model": cfg["model"], "resolution": cfg["resolution"]}
    if not cfg["multiview"]:
        for path in paths:
            g = visual.Graph()
            value = depth_map.read_raw(render(g.save_float(visual.depth_image(g, g.load(path), depth))))
            if value.shape != size[::-1]:
                raise ValueError("depth did not preserve sprite dimensions")
            yield np.clip(value, 0, 1).astype(np.float32)
        return

    if not 2 <= len(paths) <= 24 or min(size) < 32 or max(size) > 2048:
        raise ValueError("multiview needs 2..24 registered views with dimensions in 32..2048")
    g = visual.Graph()
    batch = g("BatchImagesNode", **{f"images.image{i}": g.load(p) for i, p in enumerate(paths)})
    maps = visual.depth_image(g, batch, depth, multiview=True)
    cols = math.ceil(math.sqrt(len(paths)))
    w, h = size
    grid = g("ImageGrid", images=maps, columns=cols, cell_width=w, cell_height=h, padding=0)
    with Image.open(render(g.save(grid))) as image:
        if image.size != (w * cols, h * math.ceil(len(paths) / cols)):
            raise ValueError("unexpected multiview depth grid size")
        for i in range(len(paths)):
            x, y = (i % cols) * w, (i // cols) * h
            cell = image.crop((x, y, x + w, y + h))
            yield depth_map.unstep(np.asarray(cell.convert("L"), dtype=np.float32) / 255)


def _blur(height, alpha, sigma):
    """Normalized convolution avoids sampling hidden RGB at cutout edges."""
    import cv2
    import numpy as np

    def smooth(field):
        return cv2.GaussianBlur(field, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE)

    weight = smooth(alpha)
    return np.divide(smooth(height * alpha), weight, out=np.zeros_like(height), where=weight > 1e-7)


def _stabilize(height, guide, alpha, previous, amount):
    """Backward DIS flow in sprite coordinates, with an occlusion gate."""
    import cv2
    import numpy as np

    old, last, coverage = previous
    h, w = height.shape
    # Small sprites lack room for reliable flow patches. Use registered texels.
    if min(h, w) >= 32 and not np.array_equal(guide, last):
        flow = cv2.DISOpticalFlow_create(cv2.DISOpticalFlow_PRESET_FAST).calc(guide, last, None)
        y, x = np.indices((h, w), dtype=np.float32)
        xy = flow + np.dstack((x, y))
        old = cv2.remap(old * coverage, xy, None, cv2.INTER_LINEAR)
        coverage = cv2.remap(coverage, xy, None, cv2.INTER_LINEAR)
        old /= np.maximum(coverage, 1e-7)
    # Discard newly revealed texels and reduce lag at large depth discontinuities.
    weight = amount * np.minimum(coverage, alpha) * np.clip(1 - 4 * np.abs(old - height), 0, 1)
    return height + weight * (old - height)


def _integrate(normals, visible):
    """Least-squares height from measured slopes with free boundary values."""
    import cv2
    import numpy as np

    # Build the discrete Poisson RHS from differences across adjacent texels.
    slope = normals[..., :2] / np.maximum(normals[..., 2:], 0.05)
    dx = -0.5 * (slope[:, 1:, 0] + slope[:, :-1, 0])
    dy = 0.5 * (slope[1:, :, 1] + slope[:-1, :, 1])
    dx *= visible[:, 1:] & visible[:, :-1]
    dy *= visible[1:] & visible[:-1]
    rhs = np.zeros_like(visible, dtype=np.float32)
    rhs[:, :-1] -= dx
    rhs[:, 1:] += dx
    rhs[:-1] -= dy
    rhs[1:] += dy
    # OpenCV's cosine transform requires even dimensions. DC is arbitrary.
    h, w = rhs.shape
    freq = cv2.dct(np.pad(rhs, ((0, h % 2), (0, w % 2))))
    y, x = [2 - 2 * np.cos(np.pi * np.arange(n) / n) for n in freq.shape]
    scale = y[:, None] + x
    scale[0, 0] = 1
    z = cv2.idct(freq / scale.astype(np.float32))[:h, :w]
    if visible.any():
        z -= z[visible].min()
        z /= max(z[visible].max(), 1e-5)
    return z


def light_matrix(lights):
    import numpy as np
    directions = np.asarray(lights, dtype=np.float64)
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    if np.linalg.cond(directions) > 1e4:
        raise ValueError("light directions must span three dimensions")
    return directions, np.linalg.pinv(directions).T.astype(np.float32)


def _photometric(paths, lights):
    """Solve I = L (albedo * normal) on registered, equal-power diffuse views."""
    import numpy as np
    from PIL import Image

    if len(paths) != len(lights):
        raise ValueError("supply one light direction per registered PNG")
    _, weights = light_matrix(lights)
    # Accumulate the three RGB slope vectors rather than keeping the stack in RAM.
    for i, path in enumerate(paths):
        with Image.open(path) as image:
            rgba = np.asarray(image.convert("RGBA"))
        if i == 0:
            alpha = rgba[..., 3]
            vectors = np.zeros((*alpha.shape, 3, 3), dtype=np.float32)
        elif not np.array_equal(alpha, rgba[..., 3]):
            raise ValueError("photometric views must have identical alpha")
        rgb = rgba[..., :3].astype(np.float32) / 255
        linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
        vectors += linear[..., None, :] * weights[i, :, None]
    n = normalmap.luminance(vectors)
    n[(alpha == 0) | (n[..., 2] <= 1e-6)] = (0, 0, 1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    albedo = np.clip(np.linalg.norm(vectors, axis=-2), 0, 1)
    srgb = np.where(albedo <= 0.0031308, 12.92 * albedo, 1.055 * albedo ** (1 / 2.4) - 0.055)
    return np.dstack((np.rint(srgb * 255).astype(np.uint8), alpha)), n, _integrate(n, alpha > 0)


def _frame(rgba, cfg, depth, previous, normals=None):
    import numpy as np

    alpha = rgba[..., 3].astype(np.float32) / 255
    visible = alpha > 0
    luma = normalmap.luminance(rgba[..., :3].astype(np.float32) / 255)
    # Padding defines a silhouette even for art touching the canvas boundary.
    distance = precise_distance(~np.pad(visible, 1))[1:-1, 1:-1]
    distance = np.maximum(distance - 0.5, 0)
    relief = cfg.get("strength", 0)
    if cfg["method"] == "bevel":
        if cfg["bevel"] is None:  # one soft body, as deep as each part is wide
            body = normalmap.rounded(np.pad(visible.astype(np.float32), 1))[1:-1, 1:-1]
            top = max(float(body.max()), 1.0)
            height = body / top
        else:
            top = cfg["bevel"]
            t = np.minimum(distance / top, 1)
            height = np.sqrt(t * (2 - t))  # circular profile, tangent to the flat top
        relief *= top / ROUND  # in widths, not pixels: a sprite drawn twice as large keeps its slopes
    else:
        height = depth if depth is not None else luma
    if cfg.get("blur"):
        height = _blur(height, alpha, cfg["blur"])
    if cfg["invert"]:
        height = 1 - height
    height = np.where(visible, height, 0)
    state = None
    if cfg.get("stability"):
        guide = np.rint(alpha * (64 + 191 * luma)).astype(np.uint8)
        if previous is not None:
            height = _stabilize(height, guide, alpha, previous, cfg["stability"])
        state = (height, guide, alpha)

    if normals is not None:
        if cfg["invert"]:
            normals[..., :2] *= -1
        if cfg["convention"] == "directx":
            normals[..., 1] *= -1
    else:
        if cfg["method"] == "bevel":
            # The body ends at its outline, also where that is the edge of the canvas.
            ground = 1.0 if cfg["invert"] else 0.0
            slopes = np.pad(np.where(visible, height, ground), 1, constant_values=ground)
        else:
            # Continue the surface one texel outside the mask for the 3x3 kernel.
            slopes = np.pad(np.where(visible, height, _blur(height, alpha, 0.7)), 1, mode="edge")
        normals = normalmap.height_to_normals(slopes, relief, cfg["convention"],
                                              cfg["kernel"], tileable=False)[1:-1, 1:-1]
    normals[~visible] = (0, 0, 1)
    normals = normalmap.quantize_normals(normals, cfg["quantize"])
    ao = np.ones_like(height)
    if cfg["ao_radius"] and cfg["ao_strength"]:
        valley = np.maximum(_blur(height, alpha, cfg["ao_radius"]) - height, 0)
        ao -= cfg["ao_strength"] * valley
    roughness = cfg["roughness"] + cfg["roughness_luma"] * (0.5 - luma)
    threshold = cfg["emissive_threshold"]
    emissive = (luma - threshold) / (1 - threshold) if threshold < 1 else np.zeros_like(height)
    rim = 1 - distance / cfg["rim_width"] if cfg["rim_width"] else np.zeros_like(height)
    maps = {"albedo": rgba, "normal": np.dstack((normalmap.encode_normals(normals), rgba[..., 3]))}
    for name, field in (("height", height), ("ao", ao), ("roughness", roughness),
                        ("emissive", emissive), ("rim", rim)):
        grey = np.rint(np.clip(field, 0, 1) * 255).astype(np.uint8)
        grey[~visible] = 0
        maps[name] = np.dstack((grey, grey, grey, rgba[..., 3]))
    return maps, state


def _linear(rgb):
    import numpy as np
    srgb = rgb.astype(np.float32) / 255
    return np.where(srgb <= .04045, srgb / 12.92, ((srgb + .055) / 1.055) ** 2.4)


def _pixels(path):
    import numpy as np
    from PIL import Image
    with Image.open(path) as image:
        return np.asarray(image.convert("RGBA"))


def _residual(paths, lights, albedo, normal, tolerance):
    import numpy as np
    visible = albedo[..., 3] > 0
    if not visible.any():
        raise ValueError("no visible pixels")
    rgb = _linear(albedo[..., :3])
    n = normal[..., :3].astype(np.float32) / 127.5 - 1
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    directions = np.asarray(lights, dtype=np.float64)
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    error = np.zeros(visible.shape, dtype=np.float32)
    signal = np.zeros_like(visible)
    per_light = []
    for path, light in zip(paths, directions):
        actual = _linear(_pixels(path)[..., :3])
        signal |= np.any(actual > 0, axis=-1)
        predicted = rgb * np.maximum(0, n @ light.astype(np.float32))[..., None]
        mse = np.mean((actual - predicted) ** 2, axis=-1)
        error += mse
        per_light.append(float(np.sqrt(mse[visible].mean())))
    error[~visible] = 0
    rms = np.sqrt(error / len(paths))
    poor = visible & ((rms > tolerance) | ~signal)
    return rms, poor, dict(schema="artpipe.litsprite.fit.v1", tolerance=tolerance,
        visible=int(visible.sum()), no_signal=int((visible & ~signal).sum()),
        poor_fraction=float(poor[visible].mean()), rms=float(np.sqrt(np.mean(rms[visible] ** 2))),
        rms_by_light=per_light, condition=float(np.linalg.cond(directions)))


FAINT = 0.12  # mean sideways tilt of the normals below which lamps on opposite sides look alike


def warnings(dest):
    """Frames without an outline to round, and frames whose relief is too weak to show the side of a lamp."""
    import numpy as np

    info = json.loads((Path(dest) / "litsprite.json").read_text(encoding="utf-8"))
    faint = whole = 0
    for frame in info["frames"]:
        normal = _pixels(Path(dest) / frame["maps"]["normal"]).astype(np.float32)
        seen = normal[..., 3] > 127
        whole += bool(seen.all())
        faint += bool(seen.any() and np.abs(normal[..., 0] / 127.5 - 1)[seen].mean() < FAINT)
    notes = []
    if whole == len(info["frames"]) and info["settings"]["method"] == "bevel":
        notes.append("The picture has no transparent background, so its whole rectangle was rounded like a cushion and "
                     "not the subject in it. Cut the subject out first (cutout), or use method depth.")
    if not faint:
        return notes
    which = f"{faint} of {len(info['frames'])} frames are" if len(info["frames"]) > 1 else "The sprite is"
    return notes + [f"{which} nearly flat: a lamp on the left and one on the right look almost the same. "
            "Raise strength, or use method bevel without a bevel width for a round body."]


def litsprite(job, dest, resolve, render):
    import numpy as np
    from PIL import Image

    validate(job)
    cfg = {k: list(job.get(k, v)) if isinstance(v, list) else job.get(k, v) for k, v in DEFAULTS.items()}
    cfg["method"] = method(job)
    if cfg["method"] == "depth":
        cfg["engine"] = engine(job)
        if cfg["engine"] != "da2_small":
            cfg.update({k: job.get(k, DEPTH[k]) for k in DA3_ONLY}, model=model(job))
    if cfg["method"] != "bevel":
        del cfg["bevel"]
    if isinstance(job["input"], list):
        paths, timing = [resolve(ref) for ref in job["input"]], {}
    else:
        paths, timing = _sources(resolve(job["input"]), resolve)
    size = None
    for path in paths:
        with Image.open(path) as image:
            if min(image.size) < 3 or (size and image.size != size):
                raise ValueError("expected registered frames of equal size, at least 3x3")
            size = image.size
    if cfg["method"] == "depth" and "strength" not in job:
        cfg["strength"] = 0.4 * size[0]  # depth spans 0..1, but slopes are measured per pixel
        if "blur" not in job:
            cfg["blur"] = size[0] / 320  # smooth the grain of the depth model without changing hand-tuned relief
    dest = Path(dest)
    dest.mkdir(exist_ok=True, parents=True)
    if timing is not None:
        for name in MAPS:
            (dest / name).mkdir()
    depths = _depths(paths, size, cfg, dest, render) if cfg["method"] == "depth" else None
    photometric = cfg["method"] == "photometric"
    if photometric:
        for field in ("stability", "kernel", "strength", "blur"):
            del cfg[field]
        cfg["lights"] = job["lights"]
    frames, previous = [], None
    for i, path in enumerate(paths[:1] if photometric else paths):
        if photometric:
            rgba, normals, depth = _photometric(paths, cfg["lights"])
            source = [p.name for p in paths]
        else:
            with Image.open(path) as image:
                rgba = np.asarray(image.convert("RGBA"))
            normals, depth, source = None, next(depths) if depths else None, path.name
        maps, previous = _frame(rgba, cfg, depth, previous, normals)
        files = {}
        for name, pixels in maps.items():
            files[name] = f"{name}/{i:04d}.png" if timing is not None else f"{name}.png"
            Image.fromarray(pixels).save(dest / files[name])
        frames.append({"source": source, "maps": files})
    info = {"schema": "artpipe.litsprite.v1", "size": size, "count": len(frames),
            "space": "tangent", "alpha": "straight", "height": "white is high",
            "physical_pbr": False, "settings": cfg, "frames": frames}
    if photometric:
        import spatial
        normal = maps["normal"].copy()
        if cfg["convention"] == "directx":
            normal[..., 1] = 255 - normal[..., 1]
        if cfg["invert"]:
            normal[..., :2] = 255 - normal[..., :2]
        rms, poor, fit = _residual(paths, cfg["lights"], maps["albedo"], normal, job.get("tolerance", .05))
        Image.fromarray(np.rint(rms * 255).astype(np.uint8)).save(dest / "residual.png")
        Image.fromarray(poor.astype(np.uint8) * 255).save(dest / "poor.png")
        spatial.write_json(dest / "fit.json", fit)
        info["fit"] = "fit.json"
        if fit["poor_fraction"] > job.get("max_poor_fraction", 1):
            raise ValueError("Photometric fit exceeds max_poor_fraction, see fit.json")
    if timing and not photometric:
        info["playback"] = timing
        for role in MAPS:
            (dest / role / "playback.json").write_text(json.dumps(timing, allow_nan=False))
    if cfg["preview"]:
        import capacity
        import spatial
        info.update(preview_threads=capacity.threads(8), previews=["light-left.png", "light-right.png"])
    path = dest / "litsprite.json"
    path.write_text(json.dumps(info, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if cfg["preview"]:
        spatial.run_blender(dest, "litsprite_scene.py")
        if not all((dest / leaf).is_file() for leaf in info["previews"]):
            raise RuntimeError("missing Blender lighting previews, see blender.log")
    return path
