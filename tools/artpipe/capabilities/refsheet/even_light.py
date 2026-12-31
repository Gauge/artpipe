"""Even light for a given front. Only light and colour cast come from a drawing; lines, face, hair and seams stay those of the given picture."""

import cv2
import numpy as np
from PIL import Image
from .light import dark_eyes, measure, spots, told
from .measure import bounds
from .things import GREY, _record_error, colour

SHADING_MODES = ("realistic", "stylized")
BURNT = 93.0                    # lightness above which a highlight holds no colour any more


def out_of_order(shading_mode, checks):
    """The checks that count for shading_mode ('realistic' or 'stylized'). In stylized figures shadows are meant, as long as both eyes can be read."""
    mode = (shading_mode or "realistic").strip().lower()
    if mode not in SHADING_MODES:
        raise ValueError(f"shading_mode must be one of {SHADING_MODES}, got {shading_mode!r}")
    real = mode == "realistic"
    return {n: q for n, q in checks.items() if q["value"] > q["limit"] and (real or n == "eyes in shadow")}


def job(front, seed, *, edit_engine="klein", sampling=None):
    return {"steps": [dict(
        id="view", kind="edit", engine=edit_engine or "klein", input=str(front), keep_source=False, seed=seed,
        **(sampling or {}),
        prompt="Change only the light in this picture. Flat, even, neutral white studio light from the front, without coloured light and without hard shadows, both eyes clearly lit and readable. "
        "The very same person with the same face, hair, clothes, pose, size and place in the picture, on the same plain light grey ground.",
    )]}


def lab(rgb):
    return cv2.cvtColor(np.asarray(rgb, "float32") / 255, cv2.COLOR_RGB2LAB)


def smooth(values, mask, sigma):
    """values smoothed with what lies in the mask only"""
    weight = cv2.GaussianBlur(mask.astype("float32"), (0, 0), sigma)
    return cv2.GaussianBlur(values * mask[..., None].astype("float32"), (0, 0), sigma) / np.maximum(weight, 1e-3)[..., None]




def onto(given, drawn, figure, *, status=None):
    """(drawing, its outline) shifted and scaled onto the given figure. An edit moves the figure by some pixels, and light laid on beside its place would be a new shadow."""
    rgba = np.asarray(given)
    mask = rgba[..., 3] > 127
    a, b = bounds(given), Image.fromarray((figure * 255).astype("uint8")).getbbox()
    if not b:
        return drawn, figure
    sx, sy = (b[2] - b[0]) / (a[2] - a[0]), (b[3] - b[1]) / (a[3] - a[1])
    turn = np.array([[sx, 0, b[0] - sx * a[0]], [0, sy, b[1] - sy * a[1]]], "float32")

    def lines(rgb, where):
        light = lab(rgb)[..., 0]
        fine = light - cv2.GaussianBlur(light, (0, 0), 12)
        return (fine / (np.sqrt(cv2.GaussianBlur(fine**2, (0, 0), 12)) + 2) * where).astype("float32")
    try:
        _, turn = cv2.findTransformECC(lines(rgba[..., :3], mask), lines(np.asarray(drawn), figure), turn, cv2.MOTION_AFFINE, (3, 80, 1e-5), (mask * 255).astype("uint8"), 5)
    except cv2.error as exc:
        _record_error("even_light.onto_ecc", exc, status)
    how = dict(flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    size = given.size
    return Image.fromarray(cv2.warpAffine(np.asarray(drawn), turn, size, **how)), cv2.warpAffine(figure.astype("float32"), turn, size, **how) > 0.5


def lay_on(cut, drawn, places, figure=None):
    """The given figure (RGBA) with the light of the drawing. Burnt highlights stay as they are; what lies round them may become darker."""
    rgba = np.asarray(cut)
    mask, tall = rgba[..., 3] > 127, np.subtract(*bounds(cut)[3::-2])
    old, new = lab(rgba[..., :3]), lab(np.asarray(drawn.convert("RGB").resize(cut.size)))
    burnt = mask & (old[..., 0] > BURNT)
    both = mask & ~burnt & (figure if figure is not None else mask)      # at the rim one of them may show ground
    change = smooth(new - old, both, 0.02 * tall)
    fine, near = smooth(new - old, both, 0.004 * tall), np.zeros(mask.shape, "float32")
    for name in ("eye_left", "eye_right"):
        if name in places:
            x, y, r, b = places[name]
            near[y:b, x:r] = 1
    near = cv2.GaussianBlur(near, (0, 0), max(1.0, 0.004 * tall))[..., None]
    face = np.zeros(mask.shape, "float32")
    cheeks = [places[n] for n in ("cheek_left", "cheek_right", "eye_left", "eye_right") if n in places]
    if cheeks:                              # shadows on a face are small: there the light is laid on finer than on a coat
        grow = round(0.02 * tall)
        x, y, r, b = min(c[0] for c in cheeks) - grow, min(c[1] for c in cheeks) - grow, max(c[2] for c in cheeks) + grow, max(c[3] for c in cheeks) + 2 * grow
        face[max(0, y) : b, max(0, x) : r] = 1
        face = cv2.GaussianBlur(face, (0, 0), 0.008 * tall)
    change = change * (1 - face[..., None]) + smooth(new - old, both, 0.008 * tall) * face[..., None]
    change = change * (1 - near) + fine * near
    keep = cv2.GaussianBlur(burnt.astype("float32"), (0, 0), 1.5)[..., None]
    out = old + change * (1 - np.clip(keep, 0, 1))
    out[..., 0] = np.clip(out[..., 0], 0, 100)
    rgb = (cv2.cvtColor(out.astype("float32"), cv2.COLOR_LAB2RGB) * 255).round().clip(0, 255).astype("uint8")
    rgb[burnt] = rgba[..., :3][burnt]
    return Image.fromarray(np.dstack([rgb, rgba[..., 3]]))


def main_tone(rgba, box):
    """(tone, where): the commonest tone in a box of the figure, away from its rim, and the pixels that have it."""
    pic = np.asarray(rgba)
    x, y, r, b = (max(0, v) for v in box)
    there = cv2.erode((pic[..., 3] > 200).astype("uint8"), np.ones((3, 3), np.uint8)) > 0
    part = np.zeros(there.shape, bool)
    part[y:b, x:r] = there[y:b, x:r]
    if part.sum() < 40:
        return None, part
    tone = lab(pic[..., :3])
    cv2.setRNGSeed(1)
    _, label, mid = cv2.kmeans(tone[part], 3, None, (3, 30, 0.1), 3, cv2.KMEANS_PP_CENTERS)
    most = mid[np.bincount(label[:, 0], minlength=3).argmax()]
    return most, part & (np.linalg.norm(tone - most, axis=-1) < 14)


def lead_back(new, given, boxes, moved):
    """The drawing with neutral dark cloth in its given tone again: even white light turns black trousers blue. Coloured cloth keeps the light of the drawing.
    boxes: the things in the given picture, moved: the same in the drawing"""
    out = np.asarray(new).copy()
    done = np.zeros(out.shape[:2], "float32")
    # The largest first, and each pixel once: the commonest tone in the box of a strap is that of the trousers.
    for name, box in sorted(boxes.items(), key=lambda q: (q[1][0] - q[1][2]) * (q[1][3] - q[1][1])):
        (was, _), (now, where) = main_tone(given, box), main_tone(new, moved[name])
        if was is None or now is None or was[0] > 45 or np.hypot(*was[1:]) > 5 or now[2] - was[2] > -1.5:      # only what has turned blue
            continue
        tone = lab(out[..., :3])
        soft = cv2.GaussianBlur(where.astype("float32"), (0, 0), 2) * (out[..., 3] > 0)
        # The step goes for the cloth's own tone: brown straps in the same box lie too far from it.
        like = np.clip(1.6 - np.linalg.norm(tone[..., 1:] - now[1:], axis=-1) / 8, 0, 1) * np.clip(soft * 3, 0, 1) * (1 - done)
        done = np.maximum(done, like)
        tone[..., 1:] -= (now - was)[1:] * like[..., None]
        out[..., :3] = (cv2.cvtColor(tone, cv2.COLOR_LAB2RGB) * 255).round().clip(0, 255).astype("uint8")
    return Image.fromarray(out)


def recoloured(given, new, boxes):
    """Why a thing would have another colour, or None. Light changes how bright a cloth is and draws its colour a little aside, it does not turn red into blue."""
    for name, box in boxes.items():
        (was, _), (now, _) = main_tone(given, box), main_tone(new, box)
        if was is None or now is None:
            continue
        rgb = [(cv2.cvtColor(t.reshape(1, 1, 3), cv2.COLOR_LAB2RGB) * 255)[0, 0] for t in (was, now)]
        if np.hypot(*(now - was)[1:]) > 12 + 0.25 * np.hypot(*was[1:]):
            return f"the {name} would change from {colour(rgb[0])} to {colour(rgb[1])}"
    return None


def other_person(given, new, drawn, mask_of_drawn, boxes):
    """Why the evened picture is not the given person any more, or None. given, new: RGBA; boxes: {name: place} of hair and clothes."""
    mask = np.asarray(given)[..., 3] > 127
    both, either = (mask & mask_of_drawn).sum(), (mask | mask_of_drawn).sum()
    if both < 0.95 * either:
        return "the figure in the drawing with even light has another outline"
    left, top, right, sole = bounds(given)
    head = 0.13 * (sole - top)
    middle, half = (left + right) // 2, round(0.6 * head)
    face = slice(top, top + round(1.05 * head)), slice(max(0, middle - half), middle + half)
    grey = [lab(np.asarray(p.convert("RGB")))[..., 0][face].astype("float32") for p in (given, new, drawn.convert("RGB").resize(given.size))]
    lines = [g - cv2.GaussianBlur(g, (0, 0), max(2.0, 0.04 * head)) for g in grey]
    window = cv2.createHanningWindow(lines[0].shape[::-1], cv2.CV_32F)
    for which, text in ((1, "evened picture"), (2, "drawing with even light")):
        (dx, dy), _ = cv2.phaseCorrelate(lines[0], lines[which], window)
        if np.hypot(dx, dy) > max(0.01 * head, 1.0) * (1 if which == 1 else 2):      # the drawing only lends its light: a little more is no harm there
            return f"eyes, nose and mouth lie elsewhere in the {text}"
    return recoloured(given, new, boxes)


def framed(boxes, view, given):
    """Boxes of the registered view in the frame of the given picture."""
    a, b = bounds(view), bounds(given)
    k = (b[3] - b[1]) / (a[3] - a[1])
    return {name: [round(b[i % 2] + (v - a[i % 2]) * k) for i, v in enumerate(box)] for name, box in boxes.items()}


def try_once(given, front, take, draw, cutting, seed, shading_mode, places, boxes, same_things, *, edit_engine="klein", sampling=None):
    """One drawing with even light. returns (given with that light or None, the drawing itself or None, why not)"""
    take.mkdir(exist_ok=True)
    try:
        with Image.open(draw(take, job(front, seed, edit_engine=edit_engine, sampling=sampling))) as image:
            drawn = image.convert("RGB").resize(given.size)
        drawn.save(take / "drawn.png")
        with Image.open(draw(take / "cut", cutting(take / "drawn.png"))) as whole:
            alpha = whole.convert("RGBA").getchannel("A").resize(given.size)
    except ValueError:
        return None, None, "the drawing with even light failed"
    there, figure = onto(given, drawn, np.asarray(alpha) > 127)
    lit = lay_on(given, there, places, figure)
    lit.save(take / "evened.png")
    if why := other_person(given, lit, there, figure, boxes):
        return None, None, why
    dark = dark_eyes(on_flat(lit), lit)
    if dark is None:                        # no answer is no proof of good light
        return None, None, "nobody could tell whether the eyes can be read"
    if not (left := out_of_order(shading_mode, measure(lit.convert("RGB"), places, dark))):
        return lit, None, None
    why = f"with its light evened it still has {' and '.join(left)}"
    same = Image.fromarray(np.dstack([np.asarray(there), figure.astype("uint8") * 255]))
    if turned := recoloured(given, same, boxes):
        return None, None, turned
    # The drawing goes on in its own frame: it is not resampled.
    own = Image.merge("RGBA", (*drawn.split(), alpha))
    own = lead_back(own, given, boxes, framed(boxes, given, own))
    own.save(take / "front_cut.png")
    flat = on_flat(own)
    if (dark := dark_eyes(flat, own)) is None:
        return None, None, "nobody could tell whether the eyes can be read"
    if still := out_of_order(shading_mode, measure(flat, spots(flat, own) or framed(places, given, own), dark)):
        return None, None, f"the drawing too has {' and '.join(still)}"
    if other := same_things(own):
        return None, None, other
    return None, own, why


def even(given, front, take, draw, cutting, seeds, shading_mode, places, boxes, same_things, ours, *, edit_engine="klein", sampling=None):
    """What becomes of a front in hard light. given: RGBA of the front in its own frame, front: the file of it on grey, places: eyes and cheeks in it, ours: Artpipe made it from words.
    returns (the new front as RGBA or None, a proposal as RGBA or None, one sentence for the answer or None)"""
    bad = out_of_order(shading_mode, measure(given.convert("RGB"), places, dark_eyes(on_flat(given), given)))
    if not bad:
        return None, None, None
    why = ""
    for n, seed in enumerate(seeds):
        lit, drawn, why = try_once(given, front, take.with_name(f"{take.name}-{n}"), draw, cutting, seed, shading_mode, places, boxes, same_things, edit_engine=edit_engine, sampling=sampling)
        if drawn and ours:
            return drawn, None, "The first front had hard light. It was drawn once more in even light and all views follow that drawing; front_first.png is the first one. Look at both side by side."
        if lit:
            return lit, None, "The front had hard light. Its light was evened and all views follow the evened picture; front_first.png is the one before. Look at both side by side."
        if drawn:
            return None, drawn, f"{told(bad)} The given front stays. front_proposal.png is the same figure drawn in even light: use it as front if you like it better."
    return None, None, f"{told(bad)} It stays as it is after {len(seeds)} tries, because {why}."


def on_flat(figure):
    """The figure on the light grey ground of the sheet."""
    flat = Image.new("RGB", figure.size, (GREY, GREY, GREY))
    flat.paste(figure, mask=figure.getchannel("A"))
    return flat
