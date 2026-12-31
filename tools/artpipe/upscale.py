"""Upscale block: engine choice, the CPU engines and alpha-safe model input.

`method` (the step option) is one of `ENGINES`; these are the block's engines. `esrgan` is a learned upscaler (ComfyUI, run from visual.py and refine.py);
`lanczos`, `bicubic` and `nearest` are the deterministic CPU engines run here. `auto` resolves through
`resolve_engine`: a picture made of whole pixels (a sprite) takes `nearest`; any other picture that gets larger takes
the learned model of its `style` (`STYLE_VARIANT`, else `DEFAULT_VARIANT`); a picture that gets smaller takes
`DEFAULT_ENGINE`. Only the picture decides: without a card, the weights or ComfyUI the step stops and names the other
ways (`ways.py`). The table comes from the bench (`docs/dev/blocks/upscale.md`). Planning helpers use only the standard library; numpy, PIL and cv2 load lazily.
"""
import json

from depth_map import eight_bit
from transform import display_size

ENGINES = ("auto", "esrgan", "lanczos", "bicubic", "nearest")
CPU_ENGINES = ("lanczos", "bicubic", "nearest")
STYLES = ("photoreal", "semi_real", "painterly", "cel_anime", "flat_vector", "line_art", "pixel_art", "toon_3d")
DEFAULT_ENGINE = "lanczos"  # shrinking, uneven sprites and pictures too large for one pass
DEFAULT_ANCHOR = True  # method esrgan: pull the output's low frequencies back to the input (bench: fixes colour shift and drift)
# The learned model `auto` runs, by style, from the bench (output/blocks/upscale/REPORT.md): the best one whose weights
# allow commercial use (docs/artpipe/LICENSES.md). Sprites are detected from the image, not from the style.
DEFAULT_VARIANT = "hfa2k-plksr"
STYLE_VARIANT = {"line_art": "upscale"}
# Learned upscalers by model profile (`variant`): the scale of one model pass. The default profile is `upscale`.
# Every other profile is a measured candidate (bench study); the caller picks one with `variant`.
NATIVE_SCALE = {"upscale": 4, "hfa2k-plksr": 4, "animesharp-rcan": 2}
PIXEL_MAX_COLOURS = 64  # opaque colours of a sprite at most, with binary alpha
NAMED_PIXEL_MAX_COLOURS = 256  # the same when the caller says style pixel_art
MAX_MODEL_PIXELS = 72_000_000  # what a model pass may draw for auto (a 2048 x 2048 source at 4x); more costs minutes and memory
RESAMPLE = {"lanczos": "LANCZOS", "bicubic": "BICUBIC", "nearest": "NEAREST"}


def validate(step):
    """Standard-library checks of the block's own options."""
    engine = step.get("method", "auto")
    if engine not in ENGINES:
        raise ValueError(f"method must be one of {list(ENGINES)}")
    if "anchor" in step and type(step["anchor"]) is not bool:
        raise ValueError("anchor must be true or false")
    if "anchor" in step and engine in CPU_ENGINES:
        raise ValueError(f"anchor applies to method esrgan, not {engine}")
    if "variant" in step:
        if not isinstance(step["variant"], str) or step["variant"] not in NATIVE_SCALE:
            raise ValueError(f"variant must be one of {sorted(NATIVE_SCALE)}")
        if engine in CPU_ENGINES:
            raise ValueError(f"variant applies to method esrgan, not {engine}")
        if "tile_size" in step and NATIVE_SCALE[step["variant"]] != 4:
            raise ValueError("tile_size supports 4x models only")
    if "style" in step and step["style"] not in STYLES:
        raise ValueError(f"style must be one of {list(STYLES)}")
    if "scale" in step:
        s = step["scale"]
        if type(s) not in (int, float) or not 0 < s <= 16:
            raise ValueError("scale must be a number above 0 and at most 16")
    if engine == "nearest" and "target" not in step and step.get("scale", 2) != int(step.get("scale", 2)):
        raise ValueError("method nearest needs a whole-number scale (or a target)")
    if engine in CPU_ENGINES and ({"tile_size", "overlap", "context", "protect"} & step.keys()):
        raise ValueError(f"tile_size, overlap, context and protect apply to method esrgan, not {engine}")


def is_auto(step):
    """True when the engine is the block's choice: no method, model or tiling was named."""
    return step.get("method", "auto") == "auto" and "variant" not in step and "tile_size" not in step


class CPUAuto(dict):
    """Validated automatic step whose possible outcomes are all CPU resamplers.

    Keep the job JSON unchanged. Recompute this fact on validation, leaving the
    nearest/Lanczos choice to the renderer once the actual pixels exist.
    """


def classify_auto(step, prior, local):
    if not is_auto(step) or not step.get("input", "").startswith("@"):
        return step
    source = _upstream_size(step["input"], prior, local)
    if source and (not enlarges(source, step) or too_large(source, step)):
        return CPUAuto(step)
    return step


def too_large(size, step):
    return size[0] * size[1] * NATIVE_SCALE[variant_of(step)] ** 2 > MAX_MODEL_PIXELS


def cpu_engine(step):
    """True when the step runs on the CPU (so it takes no GPU lease). For `auto` that is a shrink; a sprite
    is only known once the picture is read (`choose_way`, `resolve_engine`)."""
    if is_auto(step):
        return isinstance(step, CPUAuto) or ("target" not in step and step.get("scale", 2) <= 1)
    return step.get("method", "auto") in CPU_ENGINES


def variant_of(step):
    """The model profile a learned step runs: the caller's `variant`, the choice for the style, or the base profile."""
    if step.get("variant"):
        return step["variant"]
    return STYLE_VARIANT.get(step.get("style"), DEFAULT_VARIANT) if is_auto(step) else "upscale"


def _read_local_image(path, local, *, with_rgba=False):
    if not isinstance(path, str) or path.startswith(("@", "$")):
        return None, None
    try:
        from PIL import Image, ImageOps
        import numpy as np
    except ImportError:
        return None, None
    resolved = local(path)
    if not resolved.is_file():
        return None, None
    try:
        with Image.open(resolved) as im:
            size = display_size(im)
            rgba = np.asarray(eight_bit(ImageOps.exif_transpose(im)).convert("RGBA")) if with_rgba else None
            return size, rgba
    except (OSError, ValueError) as exc:
        raise ValueError(f"Unreadable input image {path!r}: {exc}") from exc


def choose_way(step, local):
    """Name the engine of an `auto` step whose picture can be read now and needs no model: a sprite, or a target that
    is not larger. So the plan asks for no card. Every other step is left as the caller wrote it."""
    if not is_auto(step) or "anchor" in step:
        return
    _, rgba = _read_local_image(step.get("input"), local, with_rgba=True)
    if rgba is None:
        return
    engine, reason = resolve_engine(step, rgba)
    if engine == "nearest" or reason in ("not larger", "too large"):
        step["method"] = engine


def _upstream_size(ref, steps_by_id, local, seen=()):
    if not isinstance(ref, str) or ref.startswith("$"):
        return None
    if not ref.startswith("@"):
        return _read_local_image(ref, local)[0]
    step_id = ref[1:]  # A named companion can have a different canvas.
    if step_id in seen or step_id not in steps_by_id:
        return None
    seen = (*seen, step_id)
    s = steps_by_id[step_id]
    import model_profiles as profiles
    k = s["kind"]
    if k in (*profiles.DRAW, "pose"):
        return profiles.canvas_size(s, (832, 1216) if k == "pose" else None)
    if k in ("repaint", *profiles.REPAIR):
        base = _upstream_size(s.get("input"), steps_by_id, local, seen)
        if base and isinstance(s.get("pad"), list) and len(s["pad"]) == 4 and (k == "repaint" or profiles.repair_mode(s) == "outpaint"):
            l, t, r, b = s["pad"]
            return (base[0] + l + r, base[1] + t + b)
        return base
    if k == "edit":
        if {"transform", "repose", "canvas", "cleanup"} & s.keys() or s.get("keep_source") is False:
            return None
        if type(s.get("width")) is int and type(s.get("height")) is int:
            return (s["width"], s["height"])
        sz = s.get("size")
        if type(sz) is int:
            return (sz, sz)
        if isinstance(sz, (list, tuple)) and len(sz) == 2 and all(type(v) is int for v in sz):
            return (sz[0], sz[1])
        return _upstream_size(s.get("input"), steps_by_id, local, seen)
    if k in ("cutout", "tile", "recolour", "relight"):
        return _upstream_size(s.get("input"), steps_by_id, local, seen)
    if k == "upscale":
        base = _upstream_size(s.get("input"), steps_by_id, local, seen)
        return _sizes(base, s) if base else None
    return None


def planned_method(raw_step, steps_by_id, local):
    """Describe the method an `auto` upscale step takes from static or readable input facts."""
    path = raw_step.get("input")
    source, rgba = _read_local_image(path, local, with_rgba=True)
    if rgba is not None:
        engine, reason = resolve_engine(raw_step, rgba)
    else:
        source = _upstream_size(path, steps_by_id, local)
        if source is not None and is_auto(raw_step):
            if not enlarges(source, raw_step):
                engine, reason = DEFAULT_ENGINE, "not larger"
            elif too_large(source, raw_step):
                engine, reason = DEFAULT_ENGINE, "too large"
            else:
                engine, reason = resolve_engine(raw_step, None)
        else:
            engine, reason = resolve_engine(raw_step, None)
    out = {"method": engine, "reason": reason}
    if engine == "esrgan":
        out["variant"] = variant_of(raw_step)
    if source is not None:
        out["source_size"] = [int(source[0]), int(source[1])]
        target = _sizes(source, raw_step)
        out["target_size"] = [int(target[0]), int(target[1])]
    if rgba is None and is_auto(raw_step):
        whole = "target" in raw_step or raw_step.get("scale", 2) == int(raw_step.get("scale", 2))
        if whole or engine == "esrgan":
            out["if_pixel_art"] = "nearest" if whole else DEFAULT_ENGINE
    if note := note_for(reason, raw_step):
        out["note"] = note
    return out


def passes(step, factor, size=None):
    """Model passes needed to reach `factor`, and the scale they give (the rest is a Lanczos resize). For `auto` with
    the source `size`, a further pass is left out when it would draw more than `MAX_MODEL_PIXELS`."""
    native = NATIVE_SCALE[variant_of(step)]
    most = MAX_MODEL_PIXELS / (size[0] * size[1]) if size and is_auto(step) else float("inf")
    n = 1
    while native ** n < factor and n < 3 and native ** (2 * n + 2) <= most:
        n += 1
    return n, native ** n


def _sizes(size, step):
    w, h = size
    if "target" in step:
        return tuple(step["target"])
    f = step.get("scale", 2)
    return max(1, round(w * f)), max(1, round(h * f))


def enlarges(size, step):
    """True when the result is wider or higher than the source."""
    want = _sizes(size, step)
    return want[0] > size[0] or want[1] > size[1]


def facts(rgba):
    """Measured image facts for the engine choice: the number of opaque colours and of alpha levels."""
    import numpy as np
    a = np.asarray(rgba)
    rgb = a[..., :3].astype(np.uint32)
    packed = rgb[..., 0] << 16 | rgb[..., 1] << 8 | rgb[..., 2]
    if a.shape[-1] == 4:
        packed = packed[a[..., 3] > 0]
    return {"colours": int(len(np.unique(packed))), "alpha_levels": int(len(np.unique(a[..., 3]))) if a.shape[-1] == 4 else 1}


def on_grid(rgba):
    """True when the picture is a smaller one repeated in whole blocks of at least 2 x 2: enlarged pixel art."""
    import numpy as np
    a = np.asarray(rgba)
    across = np.flatnonzero((a[:, 1:] != a[:, :-1]).any((0, 2))) + 1
    down = np.flatnonzero((a[1:] != a[:-1]).any((1, 2))) + 1
    return bool(len(across) and len(down) and np.gcd.reduce(np.concatenate((across, down))) > 1)


def is_sprite(rgba, step=None):
    """Pixel art whose own pixels must stay: verified whole-block grid (pitch >= 2), or explicit `style="pixel_art"`
    with bounded palette and binary alpha (never colour count alone, which misclassifies flat-vector art)."""
    if on_grid(rgba):
        return True
    if (step or {}).get("style") != "pixel_art":
        return False
    f = facts(rgba)
    return f["colours"] <= NAMED_PIXEL_MAX_COLOURS and f["alpha_levels"] <= 2


def resolve_engine(step, rgba=None):
    """-> (engine, reason). `rgba` is the source as a uint8 array; without it `auto` answers for a picture that is no
    sprite and gets larger."""
    if not is_auto(step):
        engine = step.get("method", "auto")
        return (engine, "requested") if engine != "auto" else ("esrgan", "tile_size" if "tile_size" in step else "variant")
    whole = "target" in step or step.get("scale", 2) == int(step.get("scale", 2))
    if rgba is not None:
        h, w = rgba.shape[:2]
        sprite = is_sprite(rgba, step)
        if sprite and whole:
            return "nearest", "pixel art keeps its pixels"
        if not enlarges((w, h), step):
            return DEFAULT_ENGINE, "not larger"
        if sprite:
            return DEFAULT_ENGINE, "uneven sprite"
    elif "target" not in step and step.get("scale", 2) <= 1:
        return DEFAULT_ENGINE, "not larger"
    if rgba is not None and too_large((w, h), step):
        return DEFAULT_ENGINE, "too large"
    return "esrgan", f"style {step['style']}" if "style" in step else "default"


def resample(img, size, engine):
    """PIL image -> PIL RGBA at `size`. Colour is resampled premultiplied, so hidden colour under alpha 0
    never reaches the output; nearest copies whole pixels."""
    from PIL import Image
    img = img.convert("RGBA")
    if engine == "nearest":
        return img.resize(size, Image.Resampling.NEAREST)
    filt = getattr(Image.Resampling, RESAMPLE[engine])
    pre = img.convert("RGBa").resize(size, filt)
    return pre.convert("RGBA")


def bleed(rgba):
    """uint8 RGBA -> uint8 RGB for a model: colour under alpha 0 is replaced by the nearest visible colour,
    so a learned upscaler never draws what was hidden into the edge."""
    import numpy as np
    import cv2
    a = np.asarray(rgba)
    rgb = np.ascontiguousarray(a[..., :3])
    visible = a[..., 3] > 0
    if visible.all() or not visible.any():
        return rgb
    _, labels = cv2.distanceTransformWithLabels((~visible).astype(np.uint8), cv2.DIST_L2, 3,
                                                labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(~visible)
    # label k marks the k-th zero pixel of the source mask in row-major order.
    zy, zx = np.nonzero(visible)
    table = np.zeros(int(labels.max()) + 1, np.int64)
    table[labels[visible]] = np.arange(len(zy))
    src = table[labels[ys, xs]]
    out = rgb.copy()
    out[ys, xs] = rgb[zy[src], zx[src]]
    return out


def anchor(model_rgb, source):
    """Back-projection: add the Lanczos-upscaled difference between the source and the model output shrunk back
    to the source size, weighted by source alpha. The model keeps its detail; colour and structure at the source's
    own scale return to the source (a learned upscaler shifts colour and moves structure at low frequency)."""
    import numpy as np
    import cv2
    from PIL import Image
    rgba = np.asarray(source.convert("RGBA"), np.float32)
    out = np.asarray(model_rgb.convert("RGB"), np.float32)
    down = np.asarray(model_rgb.convert("RGB").resize(source.size, Image.Resampling.BOX), np.float32)
    residual = (rgba[..., :3] - down) * (rgba[..., 3:] / 255.0)
    up = cv2.resize(residual, (out.shape[1], out.shape[0]), interpolation=cv2.INTER_CUBIC)
    return Image.fromarray(np.clip(np.rint(out + up), 0, 255).astype(np.uint8))


def limit(model_rgb, source):
    """The model's colour (PIL RGB) held to the range the 3 x 3 pixels of `source` around each place span. Edges stay
    crisp, but texture the source does not have (ruled lines in a plain wash) and darkened lines do not get through."""
    import numpy as np
    import cv2
    from PIL import Image
    near, size = np.ones((3, 3), np.uint8), model_rgb.size
    src = bleed(np.asarray(source.convert("RGBA")))
    low, high = (cv2.resize(f(src, near), size, interpolation=cv2.INTER_LINEAR) for f in (cv2.erode, cv2.dilate))
    return Image.fromarray(np.clip(np.asarray(model_rgb.convert("RGB")), low, high))


def clean_edge(model_rgb, cutout):
    """The model's colour (PIL RGB) with the edge of `cutout` (the source, RGBA) from the smooth enlargement. A model
    sharpens the traces of an old background in half-transparent pixels to a pale or dark rim."""
    from PIL import Image, ImageChops, ImageFilter
    alpha = cutout.getchannel("A")
    if alpha.getextrema()[0] == 255:
        return model_rgb
    least = alpha.filter(ImageFilter.MinFilter(3))
    changes = ImageChops.subtract(alpha.filter(ImageFilter.MaxFilter(3)), least)
    inside = ImageChops.darker(least.point(lambda v: 255 * (v > 0)), changes.point(lambda v: 255 * (v <= 8)))
    return Image.composite(model_rgb, resample(cutout, model_rgb.size, "lanczos").convert("RGB"),
                           inside.resize(model_rgb.size, Image.Resampling.BILINEAR))


def finish_model(model_rgb, alpha, size, source=None, cutout=None, within=None):
    """Model output (PIL RGB) and the source alpha (PIL L) -> RGBA (RGB without alpha) at `size`: colour resized
    by Lanczos when the model's own scale differs, anchored to `source` and held `within` the colours of a picture (PIL) when given, the edge of `cutout` (the
    source with its alpha) kept smooth, alpha resampled by Lanczos from the source."""
    from PIL import Image
    out = model_rgb.convert("RGB")
    if out.size != tuple(size):
        out = out.resize(tuple(size), Image.Resampling.LANCZOS)
    if source is not None:
        out = anchor(out, source)
    if within is not None:
        out = limit(out, within)
    if cutout is not None:
        out = clean_edge(out, cutout)
    if alpha is not None:
        out.putalpha(alpha.resize(tuple(size), Image.Resampling.LANCZOS))
    return out


def run_cpu(step, dest, resolve, engine, reason=None):
    """Run a CPU engine on step['input']; writes upscaled.png and upscale.json into dest."""
    from PIL import Image, ImageOps
    with Image.open(resolve(step["input"])) as im:
        src = eight_bit(ImageOps.exif_transpose(im)).convert("RGBA")
        had_alpha = "A" in im.getbands() or "transparency" in im.info
    size = _sizes(src.size, step)
    out = resample(src, size, engine)
    if not had_alpha:
        out = out.convert("RGB")
    path = dest / "upscaled.png"
    out.save(path)
    write_record(dest, step, engine, src.size, size, had_alpha, **({"reason": reason} if reason else {}),
                 **({"note": note} if (note := note_for(reason, step)) else {}))
    return path


def note_for(reason, step):
    """The fact the caller should know about an `auto` step that did not run the learned model, else None."""
    smooth = "Enlarged smoothly with Lanczos, without new detail: "
    return {"too large": smooth + "the picture is too large for one model pass. Name tile_size to run the model tile by tile.",
            "uneven sprite": "This is pixel art and the scale is not a whole number, so its pixels are blended. Use a whole scale to "
                             "keep them."}.get(reason)


def warnings(dest):
    """What the caller should know about the finished enlargement."""
    path = dest / "upscale.json"
    note = json.loads(path.read_text(encoding="utf-8")).get("note") if path.is_file() else None
    return [note] if note else []


def write_record(dest, step, engine, source, size, had_alpha, **extra):
    record = {"engine": engine, "requested": step.get("method", "auto"), "source": list(source),
              "size": list(size), "scale": [size[0] / source[0], size[1] / source[1]], "alpha": had_alpha, **extra}
    (dest / "upscale.json").write_text(json.dumps(record, indent=2) + "\n")
