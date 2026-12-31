"""Planning for `region_variant`: checks, engine needs, licence facts and output names."""
import region_variant


def validate(step):
    import repaint
    region_variant.check(step)
    repaint.check_repaint_capabilities(region_variant.render_step(step, step.get("seed", 17))[0])


def added_words(step):
    if extra := region_variant.recipe_prompt(step):
        return {"added": extra, "after": "prompt", "off": "omit recipe.prompt"}
    words = region_variant.added_words(step)
    return {"added": words, "after": "prompt", "off": "keep_words=false"} if words else None


def needs(step):
    engine = region_variant.ENGINES[step.get("engine", region_variant.DEFAULT_ENGINE)]["engine"]
    packages = ["PIL", "numpy", "scipy", "cv2"]
    if step.get("part") is not None or step.get("cut") == "object":
        packages += ["torch", "safetensors"]
    return {"group": "comfy/" + engine, "packages": packages, "nodes": ["LoadImage", "SaveImage", "VAEDecode"]}


def _paint_selection(step):
    sub, _ = region_variant.render_step(step, step.get("seed", 17))
    region = next(k for k in ("mask", "box", "part") if step.get(k) is not None)
    sub["element" if region == "part" else region] = step[region]
    return sub


def preflight(step):
    import repaint

    return repaint.preflight_graph(_paint_selection(step))


def weights(step, locks):
    from steer import dependencies

    return dependencies([_paint_selection(step)], locks)["files"]


def outputs(step):
    names = [f"{k + 1:02d}.{leaf}.png" for k in range(int(step.get("count", 1))) for leaf in ("part", "composite")]
    return {n: {"type": "image", "deliver": True} for n in names}


def route():
    return {"required": ["input", "prompt"], "one_of": ["mask", "box", "part"]}
