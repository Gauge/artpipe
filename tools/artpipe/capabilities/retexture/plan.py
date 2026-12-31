"""Plan-time checks for `retexture`."""
import re

VIEWS = {"front": (0, 0), "left": (90, 0), "back": (180, 0), "right": (270, 0), "top": (0, 90), "bottom": (0, -90)}
TILE = 512          # preview.png is three by two of these, in the order of VIEWS
SELECT = ("box", "part", "mask")
STRIPE_WORDS = re.compile(r"\b(stripes?|striped|pin-?stripes?|bands?|banded|chevrons?)\b", re.I)
DENIED = re.compile(r"\b(?:no|not|without|never|remove|instead of)\b[^,.;!?]*", re.I)       # "no stripes" asks for none
CONDITIONS = {
    "repair": "One of box, part or mask makes it a repair of that area. Without them the whole model is painted.",
    "box": "[x0, y0, x1, y1] in pixels of preview.png, inside one of its six views.",
    "prompt": "Leave it out to get preview.png only; the GLB then stays as it is.",
}


def box_view(box):
    """(view name, box as fractions of that view)."""
    if (not isinstance(box, list) or len(box) != 4
            or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in box)):
        raise ValueError("box is [x0, y0, x1, y1] in pixels of preview.png")
    x0, y0, x1, y1 = box
    if not (0 <= x0 < x1 <= 3 * TILE and 0 <= y0 < y1 <= 2 * TILE):
        raise ValueError(f"box must lie in the {3 * TILE} x {2 * TILE} preview.png with x0 < x1 and y0 < y1")
    col, row = int((x0 + x1) / 2 // TILE), int((y0 + y1) / 2 // TILE)
    local = [(x0 - col * TILE) / TILE, (y0 - row * TILE) / TILE, (x1 - col * TILE) / TILE, (y1 - row * TILE) / TILE]
    if min(local) < -0.02 or max(local) > 1.02:
        raise ValueError("box covers more than one view of preview.png: draw it inside one view")
    return list(VIEWS)[row * 3 + col], [min(1.0, max(0.0, v)) for v in local]


def validate(step):
    chosen = [k for k in SELECT if step.get(k) is not None]
    inside = step.get("inside_material")
    if inside is not None and (chosen or not step.get("prompt") or not isinstance(inside, str) or not inside.strip()):
        raise ValueError("inside_material needs a named GLB material and a whole-model prompt without box, part or mask")
    if len(chosen) > 1:
        raise ValueError(f"give one of box, part or mask, not {' and '.join(chosen)}")
    if chosen and not step.get("prompt"):
        raise ValueError("a repair needs a prompt that says what the area should show")
    if step.get("box") is not None:
        box_view(step["box"])
    if step.get("part") is not None and (not isinstance(step["part"], str) or not step["part"].strip()):
        raise ValueError("part must be a non-empty part description")
    if step.get("mask") is not None and (not isinstance(step["mask"], str) or not step["mask"].strip()):
        raise ValueError("mask must be a non-empty path")
    if chosen and any(step.get(k) is not None for k in ("size", "metallic", "roughness")):
        raise ValueError("size, metallic and roughness belong to a new texture; a repair keeps those of the model")


def needs(step):
    if not step.get("prompt"):
        return {"group": "cpu", "nodes": []}
    packages = ["PIL", "numpy", "scipy", "cv2"] + (["torch", "safetensors"] if step.get("part") else [])
    return {"group": "comfy/klein", "packages": packages}


def weights(step, locks):
    """Klein draws the views. Without a prompt the step only shows the model."""
    import model_profiles

    return model_profiles.weight_rows({"klein": model_profiles.load("klein")}, locks) if step.get("prompt") else []


def preflight(step):
    """The graph of one drawn view."""
    if not step.get("prompt"):
        return None
    import visual
    return visual.visual({"kind": "edit", "engine": "klein", "input": "view.png", "prompt": step["prompt"],
                          "seed": step.get("seed", 17), "width": 1024, "height": 1024}, None, lambda p: p, lambda g: g)


def route():
    return {"required": ["input"], "optional": ["prompt", "inside_material", *SELECT]}


def plan_notes(step):
    """Warn when a whole-model retexture prompt asks for stripes or painted bands."""
    prompt = step.get("prompt")
    if not prompt or any(step.get(k) is not None for k in SELECT):
        return []
    if STRIPE_WORDS.search(DENIED.sub(" ", prompt)):
        return [
            f"{step.get('id', 'retexture')}: Stripes or painted bands asked for in words often break between views "
            "or spill onto neighbouring parts (measured broken in 2 of 3 models). Place stripes by position with a "
            "mask or box repair instead."
        ]
    return []
