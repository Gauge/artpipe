"""Region variants: redraw one region of a picture or layer N times from a text, each registered to the original.

`run_variants(step, dest, resolve, render)` is the runtime of the `region_variant` capability. Every engine goes
through `repaint.run_repaint`, which crops, renders and pastes with the pixels outside the region byte-identical.
This module adds what a swap part needs:
- `grow`: the region is widened by that many pixels first, for a new object larger than the old one. A region found by
  name grows by `NAMED_GROW` on its own, or the old object's outline stays behind.
- Registration: an instruction-edit engine redraws the whole crop and can shift or tint it. `register` measures
  that on the ring outside the region and undoes it before the paste. Inpaint engines keep the ring in the latent,
  so for them it only measures.
- A transparent part per variant, on the full canvas. `cut="region"`: part over source is the composite.
  `cut="object"`: the new object's own outline, found by name, for use over a clean plate.
- `boundary`: how much of the region's edge the new content reaches, and how much of it goes on outside the region
  in the raw render. Content that reaches the edge was probably cut off; rerun with a larger `grow`.

Engines: `klein` and `qwenedit` take an instruction; `klein_inpaint`, `sdxl`, `anime` and `zimage` take a
description. `recipe` is the picture's own generation recipe (`layer_fill_model.RECIPE_KEYS`).
"""

from __future__ import annotations

import json
from pathlib import Path

SCHEMA = "artpipe.regionvariants/1"
ENGINES = {
    "klein": {"engine": "klein", "latent_mask": False, "context": 0.5},
    "klein_inpaint": {"engine": "klein"},
    "qwenedit": {"engine": "qwenedit"},
    "sdxl": {"engine": "sdxl"},
    "anime": {"engine": "anime"},
    "zimage": {"engine": "zimage"},
}
EDIT_ENGINES = ("klein", "qwenedit")
DEFAULT_ENGINE = "klein"
CUTS = ("region", "object")
MAX_COUNT = 16
RECIPE_FIELDS = ("model", "negative", "cfg", "steps", "sampler", "scheduler", "loras")
KEEP = "Keep everything else exactly the same."
NAMED_GROW = 0.0066    # share of the longer side, 8 px of 1216. SAM 3's area ends inside a thing's drawn outline: in 12 of 15
                       # parts the strongest line lay outside, up to 4 px in the median and 9 px at the 80 % mark
CHANGED_DE = 12.0      # CIELAB distance above which a pixel counts as redrawn, not as codec noise
MAX_SHIFT = 0.06       # share of the crop's long side; a larger fitted shift is a failed fit
MIN_RING = 400         # ring pixels needed to fit
MIN_TEXTURE = 2.0      # grey-level spread of the ring's gradient below which there is nothing to align to


# -- registration ----------------------------------------------------------------------------------
def _grey(rgb):
    import cv2
    import numpy as np
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)


def _warp(img, m, flags=None):
    import cv2
    h, w = img.shape[:2]
    return cv2.warpAffine(img, m, (w, h), flags=(cv2.INTER_CUBIC if flags is None else flags) | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REFLECT)


def register(raw, source, region, *, apply=True):
    """Fit `raw` (HxWx3 uint8) to `source` on the pixels outside `region` (bool). Returns (image, facts).

    Translation first, then affine if it lowers the ring error by a tenth, then a per-channel offset. The fit is
    kept only when it lowers the error. facts: `shift_px` (how far the raw render sat from the source),
    `residual_px` (what is left after the fit), `ring_before`, `ring_after` (mean absolute grey error), `method`.
    """
    import cv2
    import numpy as np

    h, w = source.shape[:2]
    ring = ~region
    facts = {"method": "none", "shift_px": None, "residual_px": None}
    gs, gr = _grey(source), _grey(raw)
    err = lambda g: float(np.abs(g - gs)[ring].mean())  # noqa: E731
    if ring.sum() < MIN_RING:
        return raw, {**facts, "reason": "too few pixels outside the region"}
    facts["ring_before"] = facts["ring_after"] = round(err(gr), 3)
    grad = np.hypot(cv2.Sobel(gs, cv2.CV_32F, 1, 0), cv2.Sobel(gs, cv2.CV_32F, 0, 1))
    if float(grad[ring].std()) < MIN_TEXTURE:
        return raw, {**facts, "reason": "the surroundings are flat"}
    mask = ring.astype(np.uint8) * 255
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 120, 1e-6)

    def fit(moving, model, start):
        try:
            _, m = cv2.findTransformECC(gs, moving, start.copy(), model, crit, mask, 5)
        except cv2.error:
            return None
        return m if _reach(m, w, h) <= MAX_SHIFT * max(w, h) else None

    eye = np.eye(2, 3, dtype=np.float32)
    best, best_err, method = eye, err(gr), "none"
    moved = fit(gr, cv2.MOTION_TRANSLATION, eye)
    if moved is not None:
        facts["shift_px"] = round(_reach(moved, w, h), 3)
        if err(_warp(gr, moved)) < best_err:
            best, best_err, method = moved, err(_warp(gr, moved)), "translation"
    affine = fit(gr, cv2.MOTION_AFFINE, best)
    if affine is not None and err(_warp(gr, affine)) < 0.9 * best_err:
        best, best_err, method = affine, err(_warp(gr, affine)), "affine"
        facts["shift_px"] = round(_reach(affine, w, h), 3)
    if not apply:
        return raw, {**facts, "method": "measured", "residual_px": facts["shift_px"]}
    out = raw if method == "none" else _warp(raw, best)
    offset = np.median(source[ring].astype(np.float32) - out[ring].astype(np.float32), axis=0)
    tinted = np.clip(np.rint(out.astype(np.float32) + offset), 0, 255).astype(np.uint8)
    if err(_grey(tinted)) < err(_grey(out)):
        out = tinted
        facts["colour_offset"] = [round(float(v), 1) for v in offset]
    done = _grey(out)
    left = fit(done, cv2.MOTION_TRANSLATION, eye)
    # On a faint ring the fit can wander: a shift counts as left over only when undoing it would help.
    helps = left is not None and err(_warp(done, left)) < 0.98 * err(done)
    facts.update(method=method, residual_px=round(_reach(left, w, h), 3) if helps else 0.0, ring_after=round(err(done), 3))
    return out, facts


def _reach(m, w, h):
    """Largest corner displacement of a 2x3 warp on a w x h image."""
    import numpy as np
    c = np.array([[0, 0, 1], [w, 0, 1], [0, h, 1], [w, h, 1]], np.float64)
    return float(np.linalg.norm(c @ np.asarray(m, np.float64).T - c[:, :2], axis=1).max())


# -- cutting and measuring --------------------------------------------------------------------------
def cut_region(source, composite, alpha):
    """RGBA part whose alpha is the paste mask `alpha` (uint8) and which gives `composite` over `source`."""
    import numpy as np

    a = alpha.astype(np.float32)[..., None] / 255.0
    src, comp = source[..., :3].astype(np.float32), composite[..., :3].astype(np.float32)
    rgb = np.where(a > 0, src + (comp - src) / np.maximum(a, 1 / 255), 0)
    return np.dstack([np.clip(np.rint(rgb), 0, 255).astype(np.uint8), alpha])


def cut_object(composite, matte, alpha, plate=None):
    """RGBA part cut to the object's own soft `matte` (0..1) inside the paste mask. With `plate`, partly
    transparent pixels lose the plate's colour."""
    import numpy as np

    a = np.minimum(matte, alpha.astype(np.float32) / 255.0)[..., None]
    rgb = composite[..., :3].astype(np.float32)
    if plate is not None:
        solved = (rgb - (1 - a) * plate[..., :3].astype(np.float32)) / np.maximum(a, 0.1)
        rgb = np.where((a > 0.1) & (a < 0.98), np.clip(solved, 0, 255), rgb)
    return np.dstack([np.rint(rgb), np.rint(a * 255)]).astype(np.uint8)


def over(part, base):
    """Part over an opaque base, 8-bit RGB."""
    import numpy as np

    a = part[..., 3:4].astype(np.float32) / 255.0
    return np.clip(np.rint(part[..., :3] * a + base[..., :3].astype(np.float32) * (1 - a)), 0, 255).astype(np.uint8)


def difference(a, b):
    """Per-pixel CIELAB distance of two uint8 RGB images."""
    import cv2
    import numpy as np

    la, lb = (cv2.cvtColor(x[..., :3].astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB) for x in (a, b))
    return np.linalg.norm(la - lb, axis=2)


def boundary(source, fresh, region, *, band=3):
    """Where the redraw reaches the region's edge. `fresh` is the unpasted render on the canvas, equal to the
    source where nothing was rendered. The canvas border is not an edge.

    `touch`: share of the edge where the new content is there just inside. `spill`: share of the edge where it also
    goes on just outside in the raw render, which means it was cut. `sides` lists the sides with contact."""
    import numpy as np
    from scipy import ndimage

    # A 3 px median drops single noisy pixels and keeps an outline.
    changed = ndimage.median_filter(difference(source, fresh), 3) > CHANGED_DE
    edge = region & ~ndimage.binary_erosion(region, border_value=1)
    if not edge.any():
        return {"touch": 0.0, "spill": 0.0, "sides": []}
    size = 2 * band + 1
    inner = ndimage.maximum_filter(changed & region, size)
    outer = ndimage.maximum_filter(changed & ~ndimage.binary_dilation(region), size)
    hit = edge & inner
    ys, xs = np.nonzero(region)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    hy, hx = np.nonzero(hit)
    fx, fy = (hx - x0) / max(1, x1 - x0) - 0.5, (hy - y0) / max(1, y1 - y0) - 0.5
    share = max(1, int(edge.sum()))
    side = {"left": (fx < 0) & (abs(fx) >= abs(fy)), "right": (fx > 0) & (abs(fx) >= abs(fy)),
            "top": (fy < 0) & (abs(fy) > abs(fx)), "bottom": (fy > 0) & (abs(fy) > abs(fx))}
    return {"touch": round(float(hit.sum()) / share, 4), "spill": round(float((hit & outer).sum()) / share, 4),
            "sides": [k for k, v in side.items() if v.sum() / share > 0.01]}


# -- planning ----------------------------------------------------------------------------------------
def check(step):
    """Raise ValueError when a step cannot run."""
    import repaint

    regions = [k for k in ("mask", "box", "part") if step.get(k) is not None]
    if len(regions) != 1:
        raise ValueError(f"give exactly one region: mask, box or part; got {regions or 'none'}")
    if step.get("mask") is not None and (not isinstance(step["mask"], str) or not step["mask"].strip()):
        raise ValueError("mask must be a non-empty path")
    if step.get("box") is not None and not repaint._valid_box(step["box"]):
        raise ValueError("box must be [x0, y0, x1, y1] integers with 0 <= x0 < x1 and 0 <= y0 < y1")
    if step.get("part") is not None and not repaint._valid_element(step["part"]):
        raise ValueError("part must be a non-empty part prompt string or segment spec object")
    if step.get("object") is not None and (not isinstance(step["object"], str) or not step["object"].strip()):
        raise ValueError("object must be a non-empty name")
    if step.get("engine", DEFAULT_ENGINE) not in ENGINES:
        raise ValueError(f"engine must be one of {list(ENGINES)}")
    if step.get("cut", "region") not in CUTS:
        raise ValueError(f"cut must be one of {list(CUTS)}")
    if step.get("cut") == "object" and not (step.get("object") or step.get("part")):
        raise ValueError("cut=object needs `object`, the name of the new thing to cut out")
    if not 1 <= int(step.get("count", 1)) <= MAX_COUNT:
        raise ValueError(f"count must be 1 to {MAX_COUNT}")
    if int(step.get("grow") or 0) < 0:
        raise ValueError("grow must be 0 or more pixels")
    recipe = step.get("recipe")
    if recipe is not None:
        import layer_fill_model
        unknown = sorted(set(recipe) - set(layer_fill_model.RECIPE_KEYS)) if isinstance(recipe, dict) else ["not an object"]
        if unknown:
            raise ValueError(f"recipe: unknown keys {unknown}; allowed: {list(layer_fill_model.RECIPE_KEYS)}")


def added_words(step):
    """The words added after the caller's own instruction, or None."""
    return KEEP if step.get("engine", DEFAULT_ENGINE) in EDIT_ENGINES and step.get("keep_words", True) else None


def recipe_prompt(step):
    text = (step.get("recipe") or {}).get("prompt")
    if step.get("engine", DEFAULT_ENGINE) not in EDIT_ENGINES and isinstance(text, str):
        return text.strip()


def render_step(step, seed):
    """(repaint step for one seed, recipe facts). A recipe's settings apply only to its own engine family."""
    name = step.get("engine", DEFAULT_ENGINE)
    base = dict(ENGINES[name])
    recipe = step.get("recipe") or {}
    same = recipe.get("engine", base["engine"]) == base["engine"]
    text, used = step["prompt"].strip(), []
    if added_words(step):
        text = f"{text.rstrip('.')}. {KEEP}"
    elif extra := recipe_prompt(step):
        text, used = f"{text.rstrip('.')}, {extra}", ["prompt"]
    out = {"kind": "repaint", "id": step.get("id", "variant"), **base, "input": step["input"], "prompt": text,
           "seed": int(seed)}
    if same:
        import layer_fill_model
        fields = RECIPE_FIELDS if name not in ("klein", "klein_inpaint", "qwenedit", "zimage") else ("loras",)
        for key in fields:
            if recipe.get(key):
                out[key] = layer_fill_model.recipe_loras(recipe) if key == "loras" else recipe[key]
                used.append(key)
    if step.get("negative"):
        out["negative"] = step["negative"]
    for key in ("context", "feather", "strength", "references", "work_pixels"):
        if step.get(key) is not None:
            out[key] = step[key]
    ignored = sorted(k for k in recipe if recipe[k] and k not in used and k not in ("engine", "seed"))
    return out, {"used": used, "ignored": ignored}


# -- running -----------------------------------------------------------------------------------------
def _registering(render, folder, region, facts, apply):
    """`render`, with an edit engine's raw crop registered to the crop it was given."""
    import numpy as np
    from PIL import Image

    def run(graph):
        raw = Path(render(graph))
        with Image.open(folder / "crop/input.png") as im:
            given = np.asarray(im.convert("RGB"))
        with Image.open(folder / "crop/mask.png") as im:       # an inpaint engine rewrites it at its own size
            inside = np.asarray(im.convert("L").resize(given.shape[1::-1], Image.Resampling.BILINEAR)) > 0
        with Image.open(raw) as im:
            facts["model_size"] = list(im.size)
            if not apply:       # the inpaint crop may carry padding to a multiple of 16
                pad = (given.shape[1] + -given.shape[1] % 16, given.shape[0] + -given.shape[0] % 16)
                img = im.convert("RGB").resize(pad, Image.Resampling.LANCZOS).crop((0, 0, *given.shape[1::-1]))
            else:
                img = im.convert("RGB").resize(given.shape[1::-1], Image.Resampling.LANCZOS)
        out, facts["registration"] = register(np.asarray(img), given, inside, apply=apply)
        path = folder / "crop/registered.png"
        Image.fromarray(out).save(path)
        return path if apply else raw
    return run


def _rgb(path):
    import numpy as np
    from PIL import Image
    with Image.open(path) as im:
        return np.asarray(im.convert("RGBA"))


def growth(step, size):
    """Pixels the region is widened by: the caller's `grow`, else enough for the outline of a thing found by name."""
    if step.get("grow") is not None:
        return int(step["grow"])
    return max(4, round(NAMED_GROW * max(size))) if step.get("part") is not None else 0


def region_masks(step, resolve, size, dest, predictor=None):
    """(region before growing, region after growing) as bool arrays."""
    import numpy as np
    from scipy import ndimage
    import repaint

    job = {k: step[k] for k in ("input", "mask", "box") if step.get(k) is not None}
    if step.get("part") is not None:
        job.update(element=step["part"], element_grow=0)
    core = np.asarray(repaint.resolve_selection(job, resolve, size, dest=dest, predictor=predictor)) > 127
    if not core.any():
        raise ValueError("the region is empty")
    grow = growth(step, size)
    region = ndimage.distance_transform_edt(~core) <= grow if grow else core
    if step.get("protect") is not None:
        from PIL import Image
        with Image.open(resolve(step["protect"])) as im:
            keep = np.asarray(im.convert("L")) > 127
        if keep.shape != region.shape:
            raise ValueError("protect must match the input's size")
        region = region & ~keep
        if not region.any():
            raise ValueError("protect covers the whole region")
    return core, region


def run_variants(step, dest, resolve, render, *, predictor=None):
    """Write `variants.json`, `region.png` and per variant `NN.part.png` and `NN.composite.png`."""
    import numpy as np
    from PIL import Image
    import repaint

    check(step)
    dest = Path(dest)
    name = step.get("engine", DEFAULT_ENGINE)
    picture = _rgb(resolve(step["input"]))
    plate = _rgb(resolve(step["plate"])) if step.get("plate") else None
    if plate is not None and plate.shape != picture.shape:
        raise ValueError("plate must match the input's size")
    source_path = resolve(step["input"])
    transparent = bool(picture[..., 3].min() < 255)
    if transparent and plate is not None:           # a layer over what lies behind it is an ordinary picture
        picture = np.dstack([over(picture, plate), np.full(picture.shape[:2], 255, np.uint8)])
        source_path = dest / "picture.png"
        Image.fromarray(picture).save(source_path)
    h, w = picture.shape[:2]
    core, region = region_masks(step, resolve, (w, h), dest, predictor)
    region_file = dest / "region.png"
    Image.fromarray(region.astype(np.uint8) * 255).save(region_file)
    ys, xs = np.nonzero(core)
    pivot = step.get("pivot") or [round(float(xs.min() + xs.max() + 1) / 2, 2), round(float(ys.min() + ys.max() + 1) / 2, 2)]
    find = lambda p: Path(p) if str(p) in (str(source_path), str(region_file)) else resolve(p)  # noqa: E731

    rows, recipe_facts, licence = [], None, None
    for k in range(int(step.get("count", 1))):
        seed = int(step.get("seed", 17)) + k
        sub, recipe_facts = render_step({**step, "input": str(source_path)}, seed)
        sub["mask"] = str(region_file)
        folder = dest / "work" / f"{k + 1:02d}"
        folder.mkdir(parents=True, exist_ok=True)
        facts = {}
        out = repaint.run_repaint(sub, folder, find, _registering(render, folder, region, facts, name in EDIT_ENGINES))
        composite = _rgb(out)
        with Image.open(folder / "mask.png") as im:
            alpha = np.asarray(im.convert("L")).copy()
        paste = json.loads((folder / "paste.json").read_text(encoding="utf-8"))
        inputs = json.loads((folder / "inputs.json").read_text(encoding="utf-8"))
        licence = {"engine": inputs.get("engine"), "license": inputs.get("license"),
                   "commercial_use": inputs.get("commercial_use")}
        fresh = picture[..., :3].copy()
        x0, y0, x1, y1 = paste["box"]
        fresh[y0:y1, x0:x1] = _rgb(folder / "crop/registered.png")[..., :3]

        if transparent and plate is None:           # the layer keeps its own alpha
            part = composite.copy()
            part[..., 3] = np.rint(composite[..., 3] * (alpha / 255.0)).astype(np.uint8)
        else:
            part = cut_region(picture, composite, alpha)
        stem = f"{k + 1:02d}"
        Image.fromarray(composite).save(dest / f"{stem}.composite.png")
        cut = step.get("cut", "region")
        if cut == "object":
            import segment
            matte_path = segment.segment_element_mask(dest / f"{stem}.composite.png",
                                                      {"prompt": step.get("object") or step["part"], "name": "object"},
                                                      folder / "object", predictor=predictor)
            with Image.open(matte_path) as im:
                matte = np.asarray(im.convert("L"), np.float32) / 255.0
            part = cut_object(composite, matte, alpha, plate)
        Image.fromarray(part).save(dest / f"{stem}.part.png")

        delta = difference(picture, composite)
        outside = alpha == 0
        moved = int((composite[outside] != picture[outside]).any(axis=1).sum())
        recomposed = None
        if cut == "region" and not (transparent and plate is None):
            recomposed = int(np.abs(over(part, picture).astype(int) - composite[..., :3].astype(int)).max())
        ys, xs = np.nonzero(part[..., 3])
        rows.append({
            "variant": k + 1, "seed": seed, "part": f"{stem}.part.png", "composite": f"{stem}.composite.png",
            "box": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1] if len(xs) else None,
            "pivot": pivot, "blend": "normal",
            "checks": {"outside_changed": moved, "recomposite_max": recomposed,
                       "changed_share": round(float((delta[region] > CHANGED_DE).mean()), 4),
                       "boundary": boundary(picture[..., :3], fresh, region),
                       "registration": facts.get("registration"),
                       "seam_band": (paste.get("paste_check") or {}).get("seam_band")},
        })
    doc = {"schema": SCHEMA, "width": w, "height": h, "origin": "top-left, y down, boxes half-open",
           "engine": name, "licence": licence, "prompt": step["prompt"], "prompt_sent": sub["prompt"], "cut": step.get("cut", "region"),
           "grow": growth(step, (w, h)), "region": "region.png", "recipe": recipe_facts, "variants": rows}
    path = dest / "variants.json"
    path.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    return path


def measure(path):
    """The structural checks over every variant."""
    rows = [r["checks"] for r in json.loads(Path(path).read_text(encoding="utf-8"))["variants"]]
    return {"outside_unchanged": all(r["outside_changed"] == 0 for r in rows),
            "part_recomposes": all((r["recomposite_max"] or 0) <= 1 for r in rows)}
