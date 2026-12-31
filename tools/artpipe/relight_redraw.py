"""The redrawn form of `relight`: the picture model draws the new light, led by the source and the computed result.

`words` says the caller's lights in plain sentences, `drift` measures what changed besides the light, `finish` brings
the drawing back to the source's size and fine detail."""
from __future__ import annotations

import math

MODEL_PIXELS = 1_250_000      # the edit model draws at most this many; above it the source's fine detail is laid back on
SAME, LOST, MOVED = 0.75, 0.12, 0.004      # drift limits: detail agreement, share of lost detail, shift (of the diagonal)
BURNT = 0.05                  # share of the picture that turned white and was not nearly white before
WRONG_SIDE = 0.8              # the lit side got this much darker than the other one
LICENCE = {"license": "Apache-2.0", "commercial_use": "yes", "commercial_outputs": "yes",
           "source": "https://huggingface.co/black-forest-labs/FLUX.2-klein-4B"}
KEEP = ("Keep every person, face, expression, object, pattern, drawn line and the framing exactly as they are, in the same "
        "style and medium. Do not add or remove anything. The lamp itself is outside the picture and not visible. "
        "Only light and shadow change.")
CLEAR = ("Clear air and normal exposure: no glare, no haze, no glowing patch, nothing burnt to white. Every object in the light stays "
         "clearly visible with its own colour.")      # without it a lamp or a jar near the light vanished in a white blob
GUIDE = "The second picture shows roughly where the light falls."


def colour_word(rgb):
    """A plain name of a linear light colour."""
    import colorsys
    import light_split as ls

    top = max(max(rgb), 1e-6)
    h, s, _ = colorsys.rgb_to_hsv(*[float(v) for v in ls.encode([v / top for v in rgb])])
    if s < 0.12:
        return "white"
    names = ((15, "red"), (45, "orange"), (70, "yellow"), (165, "green"), (200, "cyan"), (260, "blue"), (300, "violet"),
             (345, "pink"), (361, "red"))
    name = next(n for limit, n in names if h * 360 < limit)
    return ("pale " if s < 0.35 else "") + name


def side(light, size):
    """(where the light comes from, where shadows fall) in words."""
    w, h = size
    if light.get("position") is not None:
        px, py, z = light["position"]
        x, y = (px - w / 2) / (w / 2), (h / 2 - py) / (h / 2)
        z = z / (math.hypot(w, h) / 2)
    else:
        x, y, z = light.get("direction", [0, 0, 1])
    n = math.sqrt(x * x + y * y + z * z) or 1.0
    x, y, z = x / n, y / n, z / n
    across = "left" if x < -0.3 else "right" if x > 0.3 else ""
    height = "above" if y > 0.6 else "below" if y < -0.3 else ""
    other = {"left": "right", "right": "left"}.get(across, "")
    if z < -0.3:
        place = "behind the subject" + (f", from {height}" if height else "") + (f", on the {across}" if across else "")
    elif across:
        place = f"the {across} side" + (f" and {height}" if height else "")
    else:
        place = height or "the front, beside the viewer"
    return place, other, z < -0.3


def words(lights, ambient, size):
    """The instruction for the picture model."""
    import relight

    seen = [dict(li) for li in lights if float(li.get("intensity", 1.0)) > 0]
    seen.sort(key=lambda li: -float(li.get("intensity", 1.0)))
    base = [float(ambient)] * 3 if relight._num(ambient) else [float(v) for v in relight.parse_colour(ambient or 0.0)]
    level = max(base)
    dark = "deep" if level < 0.12 else "soft" if level < 0.45 else "light"
    tint = colour_word(base) if level > 0.02 else "white"
    shade = f"{dark} {'neutral' if tint == 'white' else tint} shadow"
    said = []
    for k, li in enumerate(seen[:3]):
        place, other, behind = side(li, size)
        power = float(li.get("intensity", 1.0))
        name = f"{'strong' if power > 1.5 else 'soft' if power >= 0.6 else 'weak'} {colour_word(relight.parse_colour(li.get('colour', [1, 1, 1])))} light"
        start = "Relight this picture with one " if not k else "Add a second, " if k == 1 else "Add a third, "
        text = f"{start}{name} from {place}."
        if behind:
            text += f" It draws a bright rim along the edges, and everything that faces the viewer lies in {shade}."
        elif other:
            text += (f" Surfaces that face {'left' if other == 'right' else 'right'} are bright, surfaces that face {other} "
                     f"fall into {shade}, and cast shadows fall to the {other}.")
        else:
            text += f" What faces away from it falls into {shade}."
        said.append(text)
    if not said:
        said = [f"Relight this picture: no lamp, everything lies in even {shade}."]
    return " ".join([*said, "The old light and its shadows are gone.", GUIDE, KEEP, CLEAR])


def _tone(rgb8):
    import numpy as np
    import light_split as ls

    return ls.encode(ls.luminance(ls.to_linear(rgb8))).astype(np.float32)


def _detail(tone, radius):
    """Detail without light: the local mean and contrast taken out."""
    import cv2
    import numpy as np

    d = tone - cv2.GaussianBlur(tone, (0, 0), radius)
    return d / np.sqrt(cv2.GaussianBlur(d * d, (0, 0), radius) + 4e-4)


def drift(source, drawn, solid=None):
    """What changed besides the light: `same_detail` (median agreement of the source's detail, 1 = the same), `lost` (share
    of it that is no longer there), `moved_px` (largest shift)."""
    import cv2
    import numpy as np

    h, w = source.shape[:2]
    solid = np.ones((h, w), bool) if solid is None else solid
    a, b = _tone(source), _tone(drawn)
    r = math.hypot(h, w) / 181
    da, db = _detail(a, r), _detail(b, r)

    def mean(x):
        return cv2.GaussianBlur(x, (0, 0), r)
    ma, mb = mean(da), mean(db)
    same = (mean(da * db) - ma * mb) / np.sqrt(np.maximum((mean(da * da) - ma ** 2) * (mean(db * db) - mb ** 2), 0) + 1e-4)
    has = solid & (np.sqrt(mean((a - mean(a)) ** 2)) > 0.02)
    out = {"same_detail": 1.0, "lost": 0.0, "moved_px": 0.0}
    if has.any():
        out["same_detail"] = round(float(np.median(same[has])), 3)
        out["lost"] = round(float((same[has] < 0.4).mean()), 3)
        s = min(1.0, 512 / max(h, w))
        small = [cv2.resize(x * solid, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) for x in (da, db)]
        try:
            _, move = cv2.findTransformECC(*small, np.eye(2, 3, dtype=np.float32), cv2.MOTION_AFFINE, (3, 60, 1e-5), None, 5)
            corner = np.array([[0, 0, 1], [small[0].shape[1], 0, 1], [0, small[0].shape[0], 1], [*small[0].shape[::-1], 1]], float)
            out["moved_px"] = round(float(np.abs(corner @ move.T - corner[:, :2]).max() / s), 1)
        except cv2.error:
            out["moved_px"] = None
    return out


def burnt(source, drawn, solid=None):
    """Share of the picture that glare turned white: whatever stood there is gone."""
    import numpy as np

    solid = np.ones(source.shape[:2], bool) if solid is None else solid
    white = (drawn.min(-1) >= 245) & (source.min(-1) < 215)
    return round(float(white[solid].mean()), 3) if solid.any() else 0.0


def sides(source, drawn, solid=None):
    """How much light the left and the right third got, as factors of the source."""
    import numpy as np
    import light_split as ls

    w = source.shape[1]
    solid = np.ones(source.shape[:2], bool) if solid is None else solid
    gain = np.log((ls.luminance(ls.to_linear(drawn)) + 0.01) / (ls.luminance(ls.to_linear(source)) + 0.01))
    parts = [gain[:, x][solid[:, x]] for x in (np.s_[:w // 3], np.s_[-(w // 3):])]
    return [round(float(np.exp(np.median(p))), 3) if p.size else None for p in parts]


def finish(source, drawn, size_drawn):
    """The drawing (H, W, 3) at the source's size; a larger source gives its fine detail back."""
    import cv2
    import numpy as np

    h, w = source.shape[:2]
    if size_drawn[0] * size_drawn[1] >= 0.8 * w * h:
        return drawn
    soft = cv2.resize(cv2.resize(source, size_drawn, interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_CUBIC)
    fine = (source.astype(np.float32) + 8) / (soft.astype(np.float32) + 8)
    return np.uint8(np.clip((drawn.astype(np.float32) + 8) * np.clip(fine, 0.5, 2) - 8, 0, 255) + 0.5)


def run(step, dest, render):
    """Redraw `dest/relit.png` (kept as computed.png) and return the facts for relight.json."""
    import numpy as np
    from PIL import Image
    import visual

    dest = dest.resolve()
    work = dest / "redraw"
    work.mkdir(parents=True, exist_ok=True)
    (dest / "relit.png").replace(dest / "computed.png")
    with Image.open(work / "source.png") as im:
        given = np.asarray(im.convert("RGBA"))
    with Image.open(dest / "computed.png") as im:
        computed = np.asarray(im.convert("RGBA"))
    alpha, solid = given[..., 3], given[..., 3] > 127

    def on_grey(rgba):
        a = rgba[..., 3:] / 255.0
        return np.uint8(rgba[..., :3] * a + 128 * (1 - a) + 0.5)
    h, w = alpha.shape
    for name, rgba in (("given", given), ("guide", computed)):
        Image.fromarray(on_grey(rgba)).save(work / f"{name}.png")
    r = min(1.0, math.sqrt(MODEL_PIXELS / (w * h)))
    size = (max(64, round(w * r / 16) * 16), max(64, round(h * r / 16) * 16))
    prompt = words(step.get("lights") or [], step.get("ambient") or 0.0, (w, h))
    edit_engine = step.get("edit_engine") or "klein"
    sampling = {k: step[k] for k in ("steps", "sampler", "scheduler", "cfg") if step.get(k) is not None}
    raw = visual.visual({"kind": "edit", "engine": edit_engine, "id": "redraw", "seed": int(step.get("seed", 17)), "prompt": prompt,
                         "input": str(work / "given.png"), "references": [str(work / "guide.png")], "_guide": True,
                         "width": size[0], "height": size[1], **sampling}, work, lambda p: p, render)
    with Image.open(raw) as im:
        drawn = np.asarray(im.convert("RGB").resize((w, h), Image.Resampling.LANCZOS))
    source = on_grey(given)
    drawn = finish(source, drawn, size)
    Image.fromarray(np.dstack([drawn, alpha])).save(dest / "relit.png")
    return {"engine": edit_engine, "seed": int(step.get("seed", 17)), "prompt": prompt, "drawn_at": list(size), **sampling,
            **drift(source, drawn, solid), "burnt": burnt(source, drawn, solid), "light_left_right": sides(source, drawn, solid), "licence": LICENCE["license"]}


def warnings(facts, lights, size):
    """Short facts on a drawing that changed more than the light, or lit the wrong side."""
    notes = []
    moved = facts["moved_px"]
    if facts["same_detail"] < SAME or facts["lost"] > LOST or moved is None or moved > MOVED * math.hypot(*size):
        notes.append(f"The model changed more than the light: {facts['lost']:.0%} of the source's detail is gone"
                     + (f", things moved by up to {moved:g} px" if moved else "")
                     + ". Compare relit.png with the input; computed.png has the source's own shapes. Another seed may help.")
    if facts.get("burnt", 0) > BURNT:
        notes.append(f"Glare turned {facts['burnt']:.0%} of the picture white, and things there may be gone. Try another seed, a lower "
                     "light intensity, or engine computed.")
    left, right = facts["light_left_right"]
    main = max(lights, key=lambda li: float(li.get("intensity", 1.0)), default=None)
    if main and left and right:
        _, other, behind = side(main, size)
        lit, dim = (left, right) if other == "right" else (right, left)
        if other and not behind and lit < WRONG_SIDE * dim:
            notes.append(f"The light seems to come from the {other}, not from where it was asked. Look at relit.png or try another seed.")
    return notes
