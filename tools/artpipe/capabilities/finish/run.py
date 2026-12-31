"""Sharpening, grain and colour on the processor. Every strength is the caller's; none named leaves the pixels as they are."""
import json

import numpy as np
from PIL import Image

LUMA = np.array([.2126, .7152, .0722], np.float32)
STRENGTHS = ("exposure", "warmth", "contrast", "saturation", "sharpen", "grain")
WARMTH = .15      # how far warmth 1 moves red and blue


def grey(rgb):
    return rgb @ LUMA


def finish(rgb, step, seed=0, *, alpha=None):
    """`rgb` as floats 0..1, changed in the fixed order. Only the named strengths act."""
    from scipy.ndimage import gaussian_filter

    rgb = np.asarray(rgb, np.float32)
    on = {name: float(step.get(name) or 0) for name in STRENGTHS}
    if on["exposure"]:
        linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4) * 2 ** on["exposure"]
        linear = np.clip(linear, 0, 1)
        rgb = np.where(linear <= .0031308, linear * 12.92, 1.055 * linear ** (1 / 2.4) - .055)
    if on["warmth"]:
        before = grey(rgb)
        rgb = rgb * np.array([1 + WARMTH * on["warmth"], 1, 1 - WARMTH * on["warmth"]], np.float32)
        rgb = np.clip(rgb + (before - grey(rgb))[..., None], 0, 1)
    if (amount := on["contrast"]) > 0:
        rgb = rgb + amount * (rgb * rgb * (3 - 2 * rgb) - rgb)
    elif amount < 0:
        rgb = .5 + (rgb - .5) * (1 + amount)
    if on["saturation"]:
        light = grey(rgb)[..., None]
        rgb = np.clip(light + (rgb - light) * (1 + on["saturation"]), 0, 1)
    if on["sharpen"]:
        light = grey(rgb)
        radius = step.get("sharpen_radius") or 1
        if alpha is None:
            soft = gaussian_filter(light, radius)
        else:
            weight = gaussian_filter(alpha, radius)
            soft = np.divide(gaussian_filter(light * alpha, radius), weight, out=light.copy(), where=weight > 0)
        rgb = np.clip(rgb + (on["sharpen"] * (light - soft))[..., None], 0, 1)
    if on["grain"]:
        shape = rgb.shape if step.get("grain_colour") else rgb.shape[:2]
        noise = np.random.default_rng(seed).standard_normal(shape, dtype=np.float32)
        size = step.get("grain_size") or 1
        if size > 1:
            spread = (size / 2, size / 2, 0)[:len(shape)]
            noise = gaussian_filter(noise, spread, mode="wrap")
            deviation = noise.std()
            if deviation:
                noise /= deviation
            else:
                noise.fill(0)
        light = grey(rgb)
        weight = on["grain"] * (.3 + .7 * 4 * light * (1 - light))
        rgb = np.clip(rgb + (noise if noise.ndim == 3 else noise[..., None]) * weight[..., None], 0, 1)
    return rgb


def ends(pixels):
    """Shares of pixels at pure black and pure white."""
    return {"black": round(float((pixels.max(-1) == 0).mean()), 5), "white": round(float((pixels.min(-1) == 255).mean()), 5)}


def run(step, dest, resolve, render):
    del render
    with Image.open(resolve(step["input"])) as source:
        profile = source.info.get("icc_profile")
        image = source.convert("RGBA" if "A" in source.getbands() or "transparency" in source.info else "RGB")
    pixels = np.asarray(image)
    applied = {name: step[name] for name in STRENGTHS if step.get(name)}
    result = pixels.copy()
    if applied:
        alpha = None
        if "sharpen" in applied and image.mode == "RGBA" and pixels[..., 3].min() < 255:
            alpha = pixels[..., 3] / np.float32(255)
        adjusted = finish(pixels[..., :3] / np.float32(255), step, step.get("seed", 0), alpha=alpha)
        result[..., :3] = np.rint(adjusted * 255).astype(np.uint8)
    for name, needs in (("sharpen_radius", "sharpen"), ("grain_size", "grain"), ("grain_colour", "grain")):
        if needs in applied and step.get(name) is not None:
            applied[name] = step[name]
    path = dest / "finished.png"
    Image.fromarray(result).save(path, **({"icc_profile": profile} if profile else {}))
    with Image.open(path) as saved:
        kept = np.asarray(saved.convert(image.mode))
    report = {"alpha_kept": kept.shape == pixels.shape and np.array_equal(kept[..., 3:], pixels[..., 3:]), "applied": applied, "size": list(image.size),
              "mean_change": round(float(np.abs(result[..., :3].astype(np.int16) - pixels[..., :3]).mean()), 3),
              "before": ends(pixels[..., :3]), "after": ends(result[..., :3])}
    (dest / "finish.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return path


def measure(step, path):
    return {"alpha_kept": json.loads(path.with_name("finish.json").read_text(encoding="utf-8"))["alpha_kept"]}
