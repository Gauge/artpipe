"""The light split and the flat-lit export as one file-to-file step."""

import json
import flatlit
import layer_steps
import layerset
import light_split
import ways
from capabilities.light_split import plan


def model_split(source, stack, maps, seed):
    """Albedo, shading and normals of the whole picture from Marigold (`light_models.maps`), moved onto the layers."""
    facts = light_split.marigold_facts()
    return light_split.split(source, stack, seed=seed, engine="marigold", albedo=maps["albedo"], shading=maps["shading"],
                             normal_map=maps["normals"], normal_facts=facts, flat_shading="split", light_fit="shading")


def run(step, dest, resolve, render):
    import light_models

    stack = layerset.load(resolve(step["layerset"])) if "layerset" in step else None
    source = stack.composite() if stack is not None else layer_steps.load_source(resolve(step["input"]))
    engine, why = step.get("engine", "auto"), "named in the step"
    if engine == "auto":
        engine, why = plan.pick(stack is None and bool(light_split.backdrop_like(source[..., 3] > 0)))
    if engine == "marigold":
        path = resolve(step["input"]) if stack is None else dest / "whole.png"
        if stack is not None:
            from PIL import Image
            Image.fromarray(source).save(path)
        try:
            split = model_split(source, stack, light_models.maps([path])[0], step["seed"])
        except (OSError, RuntimeError, TimeoutError) as error:
            ways.stop(step, f"Marigold did not run ({type(error).__name__}: {error})")
        finally:
            if stack is not None:
                path.unlink()
    else:
        split = light_split.split(source, stack, seed=step["seed"])
    split.report["chosen"] = {"engine": engine, "why": why}
    return flatlit.write(dest, source, split, stack)


def warnings(step, dest):
    """Layers with hardly any shading or highlight: right for flat art, but there is no light to take out or reuse."""
    import numpy as np
    from PIL import Image

    flat, doc = [], json.loads((dest / "flatlit.json").read_text())
    for row in doc["layers"]:
        if row["role"] == "background":
            continue
        with Image.open(dest / row["files"]["shading"]) as shading, Image.open(dest / row["files"]["mask"]) as mask:
            solid = np.asarray(mask.convert("L")) > 127
            seen = np.asarray(shading.convert("L"))[solid]
        with Image.open(dest / row["files"]["highlight"]) as highlight:
            bright = np.asarray(highlight.convert("RGB")).max(-1)[solid]
        if not len(seen) or ((seen < 230) | (bright > 25)).mean() < 0.05:
            flat.append(row["name"])
    if not flat:
        return []
    fact = f"Hardly any light was found in {', '.join(flat)}: the shading and highlight maps are almost empty. "
    if doc["engine"].get("chosen", {}).get("engine") == "cpu" or step.get("engine") == "cpu":
        return [fact + "Without the model a picture that fills its canvas counts as one flat backdrop. Use engine marigold, or "
                "cut the subject out first (cutout)."]
    return [fact + "That is right for a flat drawing."]
