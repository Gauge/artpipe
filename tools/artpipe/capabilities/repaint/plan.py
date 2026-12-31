"""Planning, validation and preflight graph builder for Building Block 6 (`repaint`)."""

import extend_layer
import grain
import looklock
import recolour
import repaint

DEFAULTS = {"method": "Plan asks when the method is open. A native engine or paint-only option can imply paint."}
CONDITIONS = {
    "selection": "Supply exactly one of mask, box, element or pad.",
    "openings": repaint.OPENINGS_NOTE,
    "box": "[x0, y0, x1, y1] in source pixels with 0 <= x0 < x1 and 0 <= y0 < y1.",
    "pad": "[left, top, right, bottom] nonnegative pixels with at least one positive side.",
    "loop": "Needs pad. The pads of a looped axis become one painted gap; with zero pads, set overlap.",
    "alpha": "Needs pad. extend continues the layer's silhouette; sides it does not reach stay transparent.",
    "capabilities": "Unsupported engine + option combinations fail before execution; see workflows/artpipe/engines.json.",
}


def _finder(step):
    """What a search without painting runs on: SAM 3 for a named part, the processor for a mask."""
    return "cuda" if step.get("element") is not None else "cpu"


def uses_profile(step):
    return not step.get("outline_only")


def vram_mib(step):
    if step.get("outline_only"):
        import segment
        return segment.SAM3_VRAM_MIB if step.get("element") is not None else 0
    import registry
    return registry.PLUGINS["repaint"]["resources"]["vram_mib"]


def primary(step):
    return "outline-preview.png" if step.get("outline_only") else "retouched.png"


def validate(step):
    selectors = [k for k in ("mask", "box", "element", "pad") if step.get(k) is not None]
    if len(selectors) != 1:
        raise ValueError(
            f"repaint requires exactly one selection from mask, box, element or pad; got {selectors or 'none'}"
        )
    if step.get("box") is not None and not repaint._valid_box(step["box"]):
        raise ValueError("box must be [x0, y0, x1, y1] integers with 0 <= x0 < x1 and 0 <= y0 < y1")
    if step.get("fault_box") is not None and not repaint._valid_box(step["fault_box"]):
        raise ValueError("fault_box must be [x0, y0, x1, y1] integers with 0 <= x0 < x1 and 0 <= y0 < y1")
    if step.get("pad") is not None and (step.get("fault_box") is not None or step.get("fault_mask") is not None):
        raise ValueError("fault_box and fault_mask apply to masked/boxed repaint, not pad extend")
    extend_layer.validate(step)
    if step.get("pad") is not None and not extend_layer.wanted(step) and not repaint._valid_pad(step["pad"]):
        raise ValueError("pad must be [left, top, right, bottom] nonnegative integers with at least one positive side")
    if step.get("element") is not None and (not isinstance(step["element"], str) or not step["element"].strip()):
        raise ValueError("element must be a nonempty part or subject name")
    if step.get("distill") is not None and repaint.resolve_engine(step) != "qwenedit":
        raise ValueError("distill is a true/false option of engine qwenedit")

    if step.get("loras") is not None:
        # The same stack rules as a look lock: ordered {file, weight[, clip_weight]}, not mixed with lora.
        looklock.validate_options({k: step[k] for k in ("loras", "lora", "lora_weight", "lora_clip_weight")
                                   if step.get(k) is not None})

    if step.get("vae") is not None:
        import model_profiles
        model_profiles.relative_file("vae", step["vae"])
    if step.get("checkpoint") is not None:
        import model_profiles
        model_profiles.relative_file("checkpoint", step["checkpoint"])
    if why := repaint.repair_families.refused(repaint.resolve_engine(step), step):
        raise ValueError(why)
    repaint.check_repaint_capabilities(step)
    repaint.validate_zimage({**step, "engine": repaint.resolve_engine(step)})

    if not step.get("pad"):
        crop_view = {
            **step,
            "kind": "repaint",
            "crop_context": 0.5 if step.get("context") is None else step["context"],
        }
        repaint.validate_crop_options(crop_view)
    else:
        if step.get("ramp") is not None:
            raise ValueError("ramp applies to masked/boxed/element repaint; use feather with pad")

    if step.get("intended_colours") is not None:
        recolour.parse_palette(step["intended_colours"], max_colors=256, label="intended_colours")
    if step.get("grain_patches") is not None:
        grain.validate(step)
    if step.get("outline_only"):
        if step.get("element") is None and step.get("mask") is None:
            raise ValueError("outline_only searches for an element (part) or numbers a mask")
        if step.get("instances") is not None:
            raise ValueError("outline_only finds the numbers; give instances in the next call, with its target.png as mask")
    if step.get("instances") is not None:
        if step.get("element") is None and step.get("mask") is None:
            raise ValueError("instances requires element or mask")
        repaint.validate_instances(step["instances"])
    if "hand_repair" in step and step["hand_repair"] is not False:
        import hand_repair
        engine = repaint.resolve_engine(step)
        hand_repair.validate({"kind": "repaint", **step, "engine": engine})
        if step.get("latent_mask") and engine in repaint.EMULATED_ENGINES:
            raise ValueError(f"hand_repair on {engine} draws with its pose guide as an edit; leave latent_mask out")
    if step.get("paste_limits") is not None:
        allowed = set(repaint.PASTE_MEASURES) | set(repaint.EXTEND_LIMITS)
        pl = step["paste_limits"]
        if not isinstance(pl, dict) or not pl or (set(pl) - allowed) or not all(
            repaint._number(v) and float(v) >= 0 for v in pl.values()
        ):
            raise ValueError(f"paste_limits expects nonnegative numbers keyed from {sorted(allowed)}")


def needs(step):
    eng = repaint.resolve_engine(step)
    pkgs = ["PIL", "numpy", "scipy", "cv2"]
    if step.get("element") is not None:
        pkgs.extend(["torch", "safetensors"])
    if step.get("outline_only"):
        return {"group": _finder(step), "packages": pkgs, "nodes": []}
    nodes = ["LoadImage", "SaveImage", "VAEDecode"]
    if eng in repaint.NATIVE_INPAINT_ENGINES and eng != "zimage":
        nodes.extend(["CLIPTextEncode", "VAEEncode", "ImageToMask", "VAEEncodeForInpaint", "SetLatentNoiseMask"])
        if eng in repaint.repair_families.PICTURES:
            import steer
            nodes.extend(steer.NODES[eng].split())
    elif eng == "zimage":
        nodes.extend([
            "CLIPTextEncode",
            "VAEEncode",
            "ImageToMask",
            "SetLatentNoiseMask",
            "ModelPatchLoader",
            "ZImageFunControlnet",
        ])
    elif eng == "klein":
        nodes.extend([
            "CLIPTextEncode",
            "ConditioningZeroOut",
            "ImageScale",
            "ImageScaleToTotalPixels",
            "VAEEncode",
            "KSamplerSelect",
        ])
    return {"group": "comfy/" + eng, "packages": pkgs, "nodes": nodes}


def outputs(step):
    if step.get("outline_only"):
        return {
            "retouched.png": None,
            "mask.png": None,
            "outline-preview.png": {"type": "image", "deliver": True},
            "target.png": {"type": "image", "deliver": False},
            "instances.json": {"type": "json", "deliver": False},
        }
    if step.get("pad") is not None or step.get("hand_repair") or step.get("instances") is not None:
        return {}
    return {
        "before.png": {"type": "image", "deliver": True},
        "compare-200.png": {"type": "image", "deliver": False},
    }


def preflight(step):
    return None if step.get("outline_only") else repaint.preflight_graph(step)
