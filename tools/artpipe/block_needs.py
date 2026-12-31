"""What building blocks load at run time, so plan, doctor and install name it before the run.

One table, because several blocks share SAM 3, the small depth model or the vector tools. Each entry
lists model groups of the locks and commands; blocks that declare their own weights are not here.
"""
from paths import runtime_path

DEPTH = "depth-v2-small"
MATTE = ("FeyNobg", "nobg", "pymatting", "numba", "llvmlite")
OCR = {"ppocr_v5": ("ppocr-v5", "fastdiag-ocr"), "ppocr": ("fastdiag-ocr",), "florence2": ("florence-2-large-ft",),
       "qwen3_vl": ("qwen3-vl-4b-instruct", "fastdiag-ocr")}
CUTOUT = {"feynobg": ("FeyNobg", "nobg"), "birefnet": ("cutout",), "birefnet_matting": ("birefnet_matting",),
          "birefnet_dynamic": ("birefnet_dynamic",), "pixelmatte": ("pixelmatte",)}   # edge engines that cutout runs
MATTES = ("vitmatte_base",)                        # layeredge's own engines with a public source
DINO = "comfyui/models/clip_vision/dino_v3_vit_l.safetensors"      # tells whether two views show one subject
SUBJECT = ("foreground", "subject", "figure")      # an `element` that repaint cuts out instead of asking SAM 3
RESVG = "packages/resvg-py-0.5.0/resvg_py/resvg_py.abi3.so"


def groups(step):
    """Lock groups this step cannot run without."""
    kind, found = step["kind"], []
    if kind == "layerise":
        from capabilities.layerise.plan import _completes, _lift_pair, _pair_is_pixel_art, _shadow_only, draws_covers

        if _shadow_only(step):
            return found
        if _lift_pair(step):
            completes = _completes(step) and draws_covers(step)
            if completes:
                found.append("sam3")
            if not _pair_is_pixel_art(step):
                found.extend(CUTOUT["feynobg"])
                if completes:
                    found.append("vitmatte_base")
            return found
    if kind in ("layerfind", "layerise") or kind == "partsplit" and (step.get("parts") or step.get("body")):
        found.append("sam3")
    if kind == "refset":         # the body's proportions are read from the picture, and again from the drawn front
        found.append("dwpose")
    if step.get("hand_repair"):  # checks each drawing
        found.append("hand_landmarker")
    if kind == "retexture" and step.get("part"):
        found.append("sam3")
    if kind == "repaint" and (element := step.get("element")) and not step.get("mask"):
        found.append("cutout" if str(element).strip().lower() in SUBJECT else "sam3")
    if kind == "edit" and step.get("keep_unchanged") and step.get("element") and not step.get("box"):
        import remove_shared

        if not remove_shared.wanted(step) or remove_shared.needs_finder(step):
            found.append("sam3")
    if step.get("body_side") and "sam3" not in found:       # measures the body in each draft
        found.append("sam3")
    crops = step.get("reference_crops")
    if isinstance(crops, list) and any(isinstance(crop, dict) and crop.get("element") for crop in crops):
        found.append("sam3")
    if kind == "region_variant" and step.get("cut") == "object" or kind == "dircheck" and step.get("masks") == "sam3":
        found.append("sam3")
    import layer_steps
    if kind == "layerise" and not layer_steps.in_rounds(step):      # rounds solve an edge against the picture without the thing
        matte = step.get("matte", "feynobg")
        found.extend(MATTE if matte == "feynobg" else CUTOUT.get(matte, ()))
    if kind == "layeredge":      # it brings its own trimap, so pixelmatte needs no first matte
        from capabilities.layeredge.plan import _resolved_engine
        engine = _resolved_engine(step)
        found.extend((engine,) if engine in MATTES else CUTOUT.get(engine, ()))
    if kind == "light_split":
        from capabilities.light_split.plan import chosen
        if chosen(step) == "marigold":      # named, or auto on a picture that fills its canvas
            found.append("marigold")
    import depth_map
    if kind == "relight":
        from capabilities.relight.plan import needs_depth
        if needs_depth(step):
            found.append(DEPTH)
    import litsprite
    if (kind == "depth" and depth_map.small(step)
            or kind == "litsprite" and litsprite.engine(step) == "da2_small"
            or kind == "layerise"
            or kind in ("layerorder", "partsplit") and step.get("depth")
            or kind == "turn3d" and not step.get("depth")):
        found.append(DEPTH)
    if kind == "textblock":
        import textblock
        remove = step.get("mode") == "remove"
        if not (remove and (step.get("mask") or step.get("mark_boxes"))):      # these name the place, so nothing reads
            found.extend(OCR.get(step.get("engine") or textblock.DEFAULT_ENGINE, ()))
        if remove and (step.get("fill") or textblock.DEFAULT_FILL) == "lama":
            found.append("lama-onnx")
    return found


def paths(step):
    """Single locked files this step cannot run without, where the rest of their group is not used."""
    return [DINO] if step.get("consistency") or step["kind"] == "dircheck" and step.get("identity_check") else []


def missing(step):
    """(model, what is wrong, what to do instead) for weights that are only wanted while absent. Without a lock no install
    brings them and the run stops first."""
    kind = step["kind"]
    if kind == "dircheck" and step.get("masks") not in (None, "inventory", "sam3"):
        import segment
        from capabilities.segment.plan import absent

        wanted = segment.engine_weights(step["masks"], "small" if step["masks"] == "vlmsam" else "large", "mm_large")
        yield from absent(wanted, "Use masks=sam3, or masks=inventory with masks you supply.")


def commands(step):
    """Programs and libraries this step cannot run without."""
    if step["kind"] not in ("vectorise", "trace"):
        return []
    return [str(runtime_path(RESVG)), *([] if step.get("contours") is not None else ["vtracer"])]
