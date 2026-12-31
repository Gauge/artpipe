"""Calibrated equal-exposure surface stack with an optional excluded comparison."""
import math


def validate(step):
    if not {"views", "parallel", "lights", "holdout"} & step.keys():
        return
    lights = step.get("lights", [])
    count = len(lights)
    if not step.get("input") or count < 3 or len(step.get("views", [])) != count - 1:
        raise ValueError("Provide input plus views and one light per exposure (at least three)")
    if not all(isinstance(d, list) and len(d) == 3 and
               all(type(v) in (int, float) and math.isfinite(v) for v in d) and any(d) for d in lights):
        raise ValueError("Expected nonzero lights [x,y,z]")
    if "parallel" in step and len(step["parallel"]) != count:
        raise ValueError("Supply one parallel exposure per diffuse exposure")
    if "holdout" in step and (count < 4 or not 0 <= step["holdout"] < count):
        raise ValueError("holdout requires four or more views and a valid zero-based index")
    if {"crossed", "glare", "field"} & step.keys() or step.get("mode", "pbr") != "pbr":
        raise ValueError("Use diffuse exposures without glare replacement or procedural layers")


def outputs(step):
    if "lights" not in step:
        return {}
    names = ["confidence", "known"]
    if step["kind"] == "phototile":
        names.append("normal")
    if "parallel" in step:
        names.append("specular")
    if "holdout" in step:
        names += ["relit", "residual"]
    return {n + ".png": {"type": "image", "deliver": True} for n in names}


def solve(step, dest, resolve, transform):
    import numpy as np
    from PIL import Image
    import litsprite
    import normalmap

    paths = [step["input"], *step["views"]]
    train = [i for i in range(len(paths)) if i != step.get("holdout")]
    directions, weights = litsprite.light_matrix([step["lights"][i] for i in train])
    with Image.open(resolve(paths[0])) as first:
        size = first.size

    def load(path):
        with Image.open(resolve(path)) as image:
            if image.size != size:
                raise ValueError("All lighting exposures must be registered at one size")
            if ("A" in image.getbands() or "transparency" in image.info) and image.convert("RGBA").getchannel("A").getextrema()[0] < 255:
                raise ValueError("Use opaque exposures for calibrated lighting")
            rgb = transform(np.array(image.convert("RGB")))
        return litsprite._linear(rgb)

    def srgb(linear):
        a = linear.clip(0, 1)
        return np.rint(255 * np.where(a <= .0031308, a * 12.92, 1.055*a**(1/2.4)-.055)).astype("uint8")

    vectors = 0.
    known = True
    peak = 0.
    for index, i in enumerate(train):
        rgb = load(paths[i])
        # Clipped or completely unlit observations have no invertible response.
        known &= (rgb.max(-1) < 1) & (rgb.max(-1) > 0)
        vectors += rgb[..., None, :] * weights[index, :, None]
        if "parallel" in step:
            pair = load(step["parallel"][i])
            peak = np.maximum(peak, pair - rgb)
            known &= pair.max(-1) < 1
    n = normalmap.luminance(vectors)
    known &= n[..., 2] > 1e-6
    n[~known] = (0, 0, 1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    diffuse = (vectors * n[..., None]).sum(-2).clip(0, 1)
    diffuse[~known] = 0
    error = 0.
    for direction, i in zip(directions, train):
        predicted = diffuse * np.maximum(0, n @ direction)[..., None]
        error += ((predicted - load(paths[i]))**2).mean(-1)
    rms = np.sqrt(error / len(train))
    confidence = known * (1 - rms / np.maximum(diffuse.mean(-1), 1e-6)).clip(0, 1)
    Image.fromarray(np.rint(255 * confidence).astype("uint8")).save(dest / "confidence.png")
    Image.fromarray(known.astype("uint8") * 255).save(dest / "known.png")
    report = dict(training=train, known_fraction=float(known.mean()), normal_y="up",
                  confidence="1 - linear RGB RMSE / mean diffuse, zero outside known",
                  unknown="Black diffuse, flat normal and zero confidence. Consult known.png.")
    if "parallel" in step:
        peak[~known] = 0
        Image.fromarray(np.rint(255 * peak).astype("uint8")).save(dest / "specular.png")
        report["specular"] = "Peak linear parallel minus crossed response per channel over training lights"
    if "holdout" in step:
        i = step["holdout"]
        direction = np.array(step["lights"][i], float)
        predicted = diffuse * np.maximum(0, n @ (direction / np.linalg.norm(direction)))[..., None]
        residual = abs(predicted - load(paths[i]))
        residual[~known] = 0
        Image.fromarray(srgb(predicted)).save(dest / "relit.png")
        Image.fromarray(srgb(residual)).save(dest / "residual.png")
        report.update(holdout=i, linear_mae=float(residual[known].mean()) if known.any() else None)
    height = litsprite._integrate(n, known)
    height[~known] = 0
    if step.get("normal_convention") == "directx":
        n[..., 1] *= -1
        report["normal_y"] = "down"
    return srgb(diffuse), normalmap.encode_normals(n), height, report
