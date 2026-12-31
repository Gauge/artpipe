"""Validate and build local image guidance without touching server state."""

import math

import model_profiles as profiles


def validate(job):
    regions = job["regions"]
    if not isinstance(regions, list):
        raise ValueError("regions must be a list")
    engine = job.get("engine", profiles.default_engine(job))
    if engine == "zimage":
        raise ValueError("Z-Image does not support regions. Use SDXL or Klein for masked guidance.")
    for region in regions:
        if not isinstance(region, dict):
            raise ValueError("expected region object")
        if "prompt" in region and (not isinstance(region["prompt"], str) or not region["prompt"].strip()):
            raise ValueError("region prompt must be nonempty text")
        if "box" in region:
            if any(isinstance(r, dict) and "mask" in r for r in regions):
                raise ValueError("use full-canvas masks or text boxes in a step, not both")
            if (engine == "klein" or job["kind"] == "pose" or "prompt" not in region or
                    set(region) - {"box", "prompt", "strength"}):
                raise ValueError("region box needs anime or SDXL, prompt and optional strength")
            box = region["box"]
            if not isinstance(box, list) or len(box) != 4 or any(type(v) != int or v < 0 or v % 16 for v in box):
                raise ValueError("region box needs [x,y,width,height] in multiples of 16 pixels")
            x, y, w, h = box
            width, height = profiles.canvas_size(job)
            if min(w, h) < 64 or x + w > width or y + h > height:
                raise ValueError("region must fit the canvas and be at least 64x64")
            _strength(region, "strength")
            continue
        if engine == "anime" or "mask" not in region or not {"control", "reference"} & region.keys():
            raise ValueError("supply a mask and a reference or control on SDXL or Klein")
        allowed = {"mask", "prompt"}
        if "reference" in region:
            allowed.update(("reference", "weight"))
            if engine == "sdxl":
                allowed.update(("role", "reference_fit"))
            if region.get("role", "subject") not in ("subject", "appearance"):
                raise ValueError("region role must be subject or appearance")
            if region.get("reference_fit", "center") not in ("center", "pad"):
                raise ValueError("region reference_fit must be center or pad")
            _strength(region, "weight", 3 if engine == "sdxl" else 10)
        if "control" in region:
            allowed.update(("control", "strength"))
            _strength(region, "strength")
            if engine == "sdxl":
                allowed.update(("controlnet", "control_type"))
                profiles.controlnet(region)
            elif "reference" in region:
                raise ValueError("use separate Klein regions for each reference or control")
        if unknown := region.keys() - allowed:
            raise ValueError(f"unsupported {engine} region fields {sorted(unknown)}")


def _strength(region, key, maximum=10):
    n = region.get(key, 1)
    if type(n) not in (int, float) or not math.isfinite(n) or not 0 < n <= maximum:
        raise ValueError(f"region {key} must be in (0,{maximum}]")


def mask(g, region, resolve):
    return g("ImageToMask", image=g.load(resolve(region["mask"])), channel="red")


def combine(g, base, extra, coverage, strength=1.0):
    # Full-canvas predictions avoid changing the geometry or attention mask's
    # coordinate space. Comfy normalizes overlapping weights per latent pixel.
    local = g("ConditioningSetMask", conditioning=extra, mask=coverage,
              strength=strength, set_cond_area="default")
    return g("ConditioningCombine", conditioning_1=base, conditioning_2=local)


def reference(g, model, options, resolve, coverage=None):
    ref = g.load(resolve(options["reference"]))
    if options.get("reference_fit") == "pad":
        ref = g("PrepImageForClipVision", image=ref, interpolation="LANCZOS",
                crop_position="pad", sharpening=0.0)
    adapter = g("IPAdapterUnifiedLoader", model=model, preset="PLUS (high strength)")
    return g("IPAdapter", model=adapter, ipadapter=[adapter[0], 1], image=ref,
             weight=options.get("weight", 0.55), start_at=0.0, end_at=1.0,
             weight_type="style transfer" if options.get("role") == "appearance" else "standard",
             **({"attn_mask": coverage} if coverage else {}))


def control(g, options, image, pos, neg):
    profile = profiles.controlnet(options)
    cn = g("ControlNetLoader", control_net_name=profile["files"]["controlnet"])
    if profile["family"] == "xinsir-union":
        modes = {"pose": "openpose", "depth": "depth", "canny": "canny/lineart/anime_lineart/mlsd"}
        cn = g("SetUnionControlNetType", control_net=cn, type=modes[options.get("control_type", "pose")])
    pair = g("ControlNetApplyAdvanced", control_net=cn, image=g.load(image), positive=pos,
             negative=neg, strength=options.get("strength", 1.0), start_percent=0.0, end_percent=0.90)
    return pair, [pair[0], 1]


def areas(g, job, clip, pos):
    for region in job.get("regions", []):
        if "box" in region:
            x, y, width, height = region["box"]
            detail = g("CLIPTextEncode", clip=clip, text=region["prompt"])
            area = g("ConditioningSetArea", conditioning=detail, x=x, y=y, width=width,
                     height=height, strength=region.get("strength", 1.0))
            pos = g("ConditioningCombine", conditioning_1=pos, conditioning_2=area)
    return pos


def guided(g, job, resolve, model, clip, pos, neg):
    """Branch from the same base each time so one control never feeds another."""
    base_pos, base_neg = pos, neg
    for region in job.get("regions", []):
        if "mask" not in region:
            continue
        coverage = mask(g, region, resolve)
        if "reference" in region:
            model = reference(g, model, region, resolve, coverage)
        if "control" in region or "prompt" in region:
            detail = g("CLIPTextEncode", clip=clip, text=region["prompt"]) if "prompt" in region else base_pos
            if "control" in region:
                detail, inverse = control(g, region, resolve(region["control"]), detail, base_neg)
                neg = combine(g, neg, inverse, coverage)
            pos = combine(g, pos, detail, coverage)
    return model, pos, neg
