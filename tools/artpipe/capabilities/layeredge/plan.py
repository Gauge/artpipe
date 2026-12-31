"""Input and model facts for standalone edge refinement."""
import layer_steps
import layer_matte


def _resolved_engine(step):
    if step.get("pixel_art"):
        return "hard"
    asked = step.get("engine", layer_matte.DEFAULT_ENGINE)
    if asked == "auto" and step.get("inside_outline") and step.get("plate"):
        return "feynobg"
    return layer_matte.select_engine(asked, has_plate=bool(step.get("plate")))


def lifted(step):
    """does the thing leave the plate through the shared lift, with the cutout model for its edge"""
    return bool(step.get("inside_outline") and step.get("plate")) and _resolved_engine(step) == "feynobg"


def validate(step):
    import math

    for key in ("shoulder", "elbow"):
        if step.get(key) is not None and (len(step[key]) != 2 or
                any(type(v) not in (int, float) or not math.isfinite(v) for v in step[key])):
            raise ValueError(f"{key} needs pixel coordinates [x,y]")
    if step.get("elbow") is not None and step.get("shoulder") is None:
        raise ValueError("Mark the elbow on the shoulder sheet by giving both points.")
    eng = step.get("engine")
    if step.get("pixel_art") and eng not in (None, "auto", "hard"):
        raise ValueError("Use engine hard for whole pixel-art cells.")
    if eng in layer_matte.REMOVED_ENGINES:
        raise ValueError(layer_matte.REMOVED_ENGINES[eng])
    if bool(step.get("elements")) == bool(step.get("mask")):
        raise ValueError("layeredge needs one of mask or elements")
    el = step.get("element")
    if el is not None:
        if not step.get("elements"):
            raise ValueError("element requires elements")
        if isinstance(el, list) and (not el or any(not isinstance(n, str) or not n.strip() for n in el)):
            raise ValueError("element must be a part name or non-empty list of part names")
    if step.get("trimap") and _resolved_engine(step) in ("hard", "given", "none"):
        raise ValueError("trimap requires a matting engine")
    if step.get("inside_outline") and (step.get("trimap") or _resolved_engine(step) in ("given", "none")):
        raise ValueError("inside_outline builds its own trimap. Use a matting engine or hard.")
    if step.get("limb") and not (step.get("inside_outline") and step.get("plate")):
        raise ValueError("limb is for an arm or leg lifted off the picture without it. Set inside_outline and a plate.")
    if (places := step.get("places")) is not None:
        from cutout import normalize_places, split_places_sheet

        if not lifted(step):
            raise ValueError("places answers the openings of a thing lifted off its plate. Set inside_outline and a plate, with engine auto or feynobg.")
        normalize_places(split_places_sheet(places)[0])
    if step.get("engine") == "plate_cpu" and not step.get("plate"):
        raise ValueError("plate_cpu requires an aligned plate")
    rgb = step.get("foreground_rgb")
    if rgb is not None:
        if not isinstance(rgb, list) or len(rgb) != 3 or any(type(c) is not int or not 0 <= c <= 255 for c in rgb):
            raise ValueError("foreground_rgb needs three sRGB byte values")
        if step.get("engine") != "trimap_cpu" or not step.get("plate"):
            raise ValueError("foreground_rgb requires trimap_cpu and a plate")


def vram_mib(step):
    engine = _resolved_engine(step)
    if engine in (*layer_matte.CPU_ENGINES, "none"):
        return 0
    if engine == "pixelmatte":
        from cutout import vram_need

        return vram_need(engine)
    if engine in layer_matte.VITMATTE_MODELS:
        return layer_matte.VITMATTE_VRAM_MIB
    return 4000


def ram_mib(step):
    engine = _resolved_engine(step)
    if engine == "pixelmatte":
        return layer_matte.PIXELMATTE_RAM_MIB
    if engine in ("hard", "given", "none"):
        return 2048
    return 4096


def needs(step):
    return {"group": "cuda"} if vram_mib(step) else {}


def licence(step):
    engine = _resolved_engine(step)
    if engine in layer_matte.CPU_ENGINES:
        return {"edge": {"engine": engine, "license": "builtin"}}
    return layer_steps.licences({**step, "engine": engine})


def outputs(step):
    out = {}
    if step.get("shoulder"):
        out["outline-preview.png"] = {"type": "image", "deliver": True}
    if step["engine"] != "none":
        out["foreground"] = {"type": "directory", "deliver": True}
        if step.get("mask") or step.get("element") is not None:
            out["cutout.png"] = {"type": "image", "deliver": True}
    if lifted(step):
        out["places"] = {"type": "directory", "deliver": True, "optional": True}
    if step.get("elements") and step.get("element") is None:
        out.update({"tree.json": {"type": "json", "deliver": True, "optional": True},
                    "depth.png": {"type": "image", "deliver": True, "optional": True}})
    return out


def cache_bypass(step):
    if step.get("elements"):
        return "Edge refinement reads masks and metadata beside elements.json."


def route():
    return {"required": ["input"], "example": {"input": "$picture", "mask": "$mask"}}
