import model_profiles as profiles
import registry
import video


weights = video.weights
# The 5B model was trained at 1280 x 704, the others at 832 x 480 as well.
SIZES = {"full": (1280, 704), "small": (832, 480)}
SIZES_480P = {"full": (832, 480), "small": (640, 352)}
CONDITIONS = {"grain_correlation": "Requires grain_patches. 0 draws fresh noise (default), 1 holds the field."}
PROMPT_FACTS = {k: profiles.PROMPT_FACTS[k] for k in video.ENGINES}


def needs(step):
    nodes = registry.PLUGINS[step["kind"]]["needs"]["nodes"]
    extra = {"packages": ["PIL", "numpy", "cv2"]} if "grain_patches" in step else {}
    if step["engine"] != "ti2v":
        group = "a14b" if step["engine"] == "a14b" else "vace"
        return {**extra, "group": "comfy/" + group, "nodes": nodes + video.extra_nodes(step)}
    return {**extra, "nodes": nodes + ["VAEEncode", "SetLatentNoiseMask"]}


def outputs(step):
    return {"grain.json": {"type": "json", "deliver": False}} if "grain_patches" in step else {}


FIELD_HINTS = {
    "frames": "4n+1 frames in 5..16381 (>=9 with loop or two key images)",
    "width": "int px, multiple of 32; set height too",
    "height": "int px, multiple of 32; set width too",
}


def settle(step):
    """Fill in what depends on other options: the picture size, and how much of the guide is noise at the start."""
    width, height = (SIZES if step["engine"] == "ti2v" else SIZES_480P)[step["size"]]
    step = {"width": width, "height": height, **step}
    if step["engine"] == "ti2v" and "denoise" not in step:
        # Only the first and last key are held. A track or reference guides through what the noise leaves of it,
        # but a clip that starts from its still key instead of full noise hardly moves.
        step["denoise"] = 0.8 if {"track", "reference"} & step.keys() else 1.0
    return step


def validate(step):
    import grain
    if ("width" in step) != ("height" in step):
        raise ValueError("Set width and height together, or neither and choose size")
    given = step
    step = settle(step)
    video.validate(step)
    grain.validate(step, (step["width"], step["height"]))
    if step["engine"] in video.VACE_MODELS and "denoise" in given:
        raise ValueError("Use strength for VACE")
    if step["engine"] == "ti2v" and "strength" in step:
        raise ValueError("Use denoise for TI2V")
    if step.get("engine", "ti2v") == "ti2v" and "mask" in step:
        raise ValueError("TI2V does not support spatial mask (produces coloured static); use videofill with mask_input, or set engine to 'vace' or 'vace14'")
    if step["engine"] == "a14b":
        if {"denoise", "strength", "track"} & step.keys():
            raise ValueError("A14B supports key images and compositing masks only")
        if "reference" in step and "first" in step:
            raise ValueError("Choose first or reference for the A14B opening image")
    if not {"first", "last", "track", "reference"} & step.keys():
        raise ValueError("Provide first, last, reference or track")
    if "reference" in step and "track" in step:
        raise ValueError("Choose one guide, reference or track")
    if step["loop"] and "last" in step:
        raise ValueError("Loop uses the first image as the closing key, omit last")
    if step["frames"] == 5 and (step["loop"] or {"first", "last"} <= step.keys()):
        raise ValueError("Two locked latent frames need at least 9 frames for motion")
