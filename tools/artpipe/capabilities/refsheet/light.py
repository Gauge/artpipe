"""The light on the face of a front. Every other view and all colours of the figure take it over, so a hard one is named before they are drawn."""

import cv2
import numpy as np
import vlm_client
from .measure import bounds
from .things import _record_error

PLACES = ("eye_left", "eye_right", "cheek_left", "cheek_right")
CAST = 34                                   # strength of the skin's colour. Lightness left against right told nothing: accepted fronts reach 20, a refused one 18


def head_of(view, cut):
    """(the head, large enough for the picture model, its left, top and size in the view)"""
    left, top, right, sole = bounds(cut)
    tall, middle = sole - top, (left + right) // 2
    x, y, size = max(0, middle - round(0.09 * tall)), max(0, top - 5), round(0.18 * tall)
    return view.crop((x, y, x + size, y + size)).resize((768, 768)), x, y, size




def dark_eyes(view, cut, *, errors=None):
    """How many eyes lie in shadow, or None (recording a not-checked status) without a good answer.
    Asked, not measured: an eye is some 20 pixels wide, and the brightness in a box round it changes by more than any limit when the box moves by two."""
    if not vlm_client.configured():
        _record_error("light.dark_eyes", "vision model not configured", errors)
        return None
    try:
        with vlm_client.use_role("vision", within=180):
            reply = vlm_client.ask_json(
                'This is the head of one person seen from the front. Judge only the light on each eye. "clear": iris and white can be told apart. "dark": the eye lies in shadow, iris and white run together. '
                '"covered": hair, mask, helmet or glasses hide it. A strand of hair over part of an eye does not matter if the rest is clear. '
                'JSON {"eye_left":"clear|dark|covered","eye_right":"clear|dark|covered"}', [head_of(view, cut)[0]], max_tokens=100, temperature=0, timeout=90)
    except (TimeoutError, vlm_client.RequestFailed) as exc:
        _record_error("light.dark_eyes", exc, errors)
        return None
    eyes = [reply.get("eye_" + side) for side in ("left", "right")] if isinstance(reply, dict) else []
    return eyes.count("dark") if eyes and all(e in ("clear", "dark", "covered") for e in eyes) else None


def spots(view, cut, *, errors=None):
    """{place: box in pixels} of eyes and cheeks as the picture shows them, or {} (recording not-checked) without a good answer."""
    if not vlm_client.configured():
        _record_error("light.spots", "vision model not configured", errors)
        return {}
    head, x, y, size = head_of(view, cut)
    try:
        with vlm_client.use_role("vision", within=180):
            reply = vlm_client.ask_json(
                "This is the head of one person seen from the front. Give a box in thousandths of the picture as [left, top, right, bottom] round the eye on the left of the picture, "
                "the eye on the right of the picture, and the bare skin of the cheek below each. Use null for one that hair, mask or helmet covers. "
                'JSON {"eye_left":[1,2,3,4],"eye_right":[1,2,3,4],"cheek_left":[1,2,3,4],"cheek_right":[1,2,3,4]}.', [head], max_tokens=300, temperature=0, timeout=90)
    except (TimeoutError, vlm_client.RequestFailed) as exc:
        _record_error("light.spots", exc, errors)
        return {}
    found = {}
    for name in PLACES:
        box = reply.get(name) if isinstance(reply, dict) else None
        if isinstance(box, list) and len(box) == 4 and all(isinstance(v, (int, float)) and 0 <= v <= 1000 for v in box) and box[2] - box[0] > 20 and box[3] - box[1] > 10:
            found[name] = [round(o + v * size / 1000) for o, v in zip((x, y, x, y), box)]
    return found


def measure(view, places, dark=None):
    """{name: value, limit} of what can be measured there. dark: how many eyes lie in shadow, None if nobody could tell"""
    tone = cv2.cvtColor(np.asarray(view.convert("RGB")).astype("float32") / 255, cv2.COLOR_RGB2LAB)
    at = {n: np.median(tone[y:b, x:r].reshape(-1, 3), 0) for n, (x, y, r, b) in places.items() if r > x and b > y}
    checks, cheeks = {}, [at[n] for n in ("cheek_left", "cheek_right") if n in at]
    if dark is not None:
        checks["eyes in shadow"] = dict(value=dark, limit=0)
    if cheeks:
        checks["coloured light on the face"] = dict(value=round(float(np.hypot(*np.mean(cheeks, 0)[1:])), 1), limit=CAST)
    return checks


def told(checks):
    """One plain sentence for a front in hard light, or None."""
    words = {"eyes in shadow": "the eyes lie in deep shadow", "coloured light on the face": "the light on the face is strongly coloured"}
    bad = [text for name, text in words.items() if name in checks and checks[name]["value"] > checks[name]["limit"]]
    return f"The front has hard light: {', '.join(bad)}. All other views take this over. A front in even, neutral light gives a better sheet." if bad else None
