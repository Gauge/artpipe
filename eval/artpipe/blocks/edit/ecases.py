"""Known-answer inputs for the edit bench: an input image, one instruction, and the region the instruction names.

An instruction names a region in words that a person would use (a colour, or "the background"). The bench finds that
region on the pixels (a hue band inside the subject, or the area outside the cutout alpha), so the region is exact and
every pixel outside it is expected to stay as it was. Two instruction kinds:

- `recolour`: "Change the <colour> to <colour>". Region = the pixels of the most common nameable hue in the subject.
- `background`: "Replace the background with a flat solid <colour>". Region = outside the subject's cutout alpha.

The ideal answer is made by the production CPU edit (`pixel_edits.recolor`) on the exact region: a deterministic
baseline and the clean control for check validation. A generative engine may legitimately differ from it; similarity
to it is an advisory fact, never a gate.
"""
from __future__ import annotations

import hashlib
import os
import sys
import tempfile
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
if str(ROOT / "tools" / "artpipe") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools" / "artpipe"))

import edit_recipe  # noqa: E402  (the production recipe: the wordings below are its, never a second copy)

MAX_SIDE = int(os.environ.get("EDIT_MAX_SIDE", 1280))  # inputs larger than this are shrunk; the shipset's own sizes are kept
STANDARD_STYLES = ("photoreal", "semi_real", "painterly", "cel_anime", "flat_vector", "line_art", "toon_3d", "pixel_art")
PER_GROUP = 2          # cases per (style, subject)
ALPHA_PER_GROUP = 1    # of those, the ones that also run as RGBA cutouts (character and object only)
RING = 6               # px: band around the named region where a change is allowed
MIN_REGION = 0.02      # the named region covers at least this share of the image
MIN_ALPHA_REGION = 0.03

# Named hues: [lo, hi) degrees on the hue wheel, and the centre a "hit" is measured around.
HUES = (("red", 345, 15, 0), ("orange", 15, 40, 28), ("yellow", 40, 70, 55), ("green", 70, 160, 120),
        ("cyan", 160, 205, 185), ("blue", 205, 255, 225), ("purple", 255, 300, 280), ("pink", 300, 345, 325))
HUE_CENTRE = {n: c for n, _, _, c in HUES}
HIT_HALF = 35          # degrees either side of the target hue that count as "that colour"
MIN_SAT, MIN_VAL = 0.30, 0.20
HIT_SAT, HIT_VAL = 0.22, 0.10


def hue_deg(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2HSV_FULL)[..., 0].astype(np.float32) * (360.0 / 255.0)


def hsv(rgb: np.ndarray):
    h = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2HSV_FULL).astype(np.float32)
    return h[..., 0] * (360.0 / 255.0), h[..., 1] / 255.0, h[..., 2] / 255.0


def hue_dist(h: np.ndarray, centre: float) -> np.ndarray:
    d = np.abs(h - centre) % 360.0
    return np.minimum(d, 360.0 - d)


def hue_band(name: str) -> tuple[float, float]:
    for n, lo, hi, _ in HUES:
        if n == name:
            return lo, hi
    raise KeyError(name)


def in_band(h: np.ndarray, name: str) -> np.ndarray:
    lo, hi = hue_band(name)
    return ((h >= lo) | (h < hi)) if lo > hi else ((h >= lo) & (h < hi))


def hex_of(name: str) -> str:
    """A vivid sRGB colour at the named hue."""
    r, g, b = cv2.cvtColor(np.array([[[round(HUE_CENTRE[name] * 255.0 / 360.0), 200, 225]]], np.uint8),
                           cv2.COLOR_HSV2RGB_FULL)[0, 0]
    return "#%02x%02x%02x" % (int(r), int(g), int(b))


def load_rgba(path) -> np.ndarray:
    with Image.open(path) as im:
        return np.array(im.convert("RGBA"))


def _shrink(rgba: np.ndarray) -> np.ndarray:
    h, w = rgba.shape[:2]
    f = min(1.0, MAX_SIDE / max(h, w))
    if f < 1.0:
        rgba = cv2.resize(rgba, (max(8, round(w * f)), max(8, round(h * f))), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(rgba)


def _disc(r: int):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def dilate(mask: np.ndarray, r: int) -> np.ndarray:
    return cv2.dilate(mask.astype(np.uint8), _disc(r)).astype(bool)


def erode(mask: np.ndarray, r: int) -> np.ndarray:
    return cv2.erode(mask.astype(np.uint8), _disc(r)).astype(bool)


def _pick_other(exclude: set, seed: str, near: str | None = None) -> str:
    """A target colour at least 80 degrees away from every colour in `exclude`, chosen by a hash of `seed`."""
    ok = [n for n, _, _, c in HUES if all(hue_dist(np.float32(c), HUE_CENTRE[e]) >= 80 for e in exclude)]
    ok = ok or [n for n, _, _, _ in HUES if n not in exclude]
    ok.sort(key=lambda n: hashlib.sha1(f"{seed}:{n}".encode()).hexdigest())
    return ok[0]


@lru_cache(maxsize=64)
def load(image: str, cutout: str | None, kind: str) -> dict:
    """-> {"src": RGBA, "alpha": subject alpha (float 0..1, all ones without a cutout)}.

    `photo` keeps the original backdrop and an opaque image; `alpha` is the cutout with hidden colour zero."""
    rgba = load_rgba(image)
    cut = np.full(rgba.shape[:2], 255, np.uint8)
    if cutout:
        cut = load_rgba(cutout)[..., 3]
        if cut.shape != rgba.shape[:2]:
            cut = cv2.resize(cut, (rgba.shape[1], rgba.shape[0]), interpolation=cv2.INTER_AREA)
    rgba[..., 3] = cut
    rgba = _shrink(rgba)  # colour and cutout alpha shrink together
    alpha = rgba[..., 3].astype(np.float32) / 255.0
    if kind == "alpha":
        rgba[..., :3][rgba[..., 3] == 0] = 0
    else:
        rgba[..., 3] = 255
    return {"src": np.ascontiguousarray(rgba), "alpha": alpha}


def regions(src: np.ndarray, subject_alpha: np.ndarray, target: np.ndarray, has_cutout: bool, backdrop_is_target: bool) -> dict:
    """The areas the checks read, as bool masks at the image size.

    target: the region the instruction names. near: target plus a ring where change is allowed.
    subject_out: subject pixels that must stay (outside near). backdrop_out: backdrop pixels that must stay."""
    h, w = target.shape
    r = RING
    near = dilate(target, r)
    sub = subject_alpha >= 0.98
    back = subject_alpha <= 0.02
    out = {"target": target, "near": near}
    if has_cutout:
        out["subject_out"] = erode(sub, 2) & ~near
        out["backdrop_out"] = (erode(back, 2) & ~near) if not backdrop_is_target else np.zeros_like(near)
    else:
        out["subject_out"] = ~near
        out["backdrop_out"] = np.zeros_like(near)
    out["outside"] = ~near
    return out


def _hue_target(src: np.ndarray, area: np.ndarray, seed: str):
    """The most common nameable hue in `area` and its pixel mask, or None."""
    h, s, v = hsv(src[..., :3])
    chroma = (s >= MIN_SAT) & (v >= MIN_VAL) & area
    n_area = max(1, int(area.sum()))
    best = None
    for name, *_ in HUES:
        m = chroma & in_band(h, name)
        share = m.sum() / n_area
        if best is None or share > best[0]:
            best = (share, name, m)
    if best is None or best[0] < 0.05:
        return None
    share, name, m = best
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, _disc(1)).astype(bool) & area
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    keep = np.zeros_like(m)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= max(30, 0.0004 * m.size):
            keep |= lab == i
    if keep.sum() < MIN_REGION * keep.size:
        return None
    present = {nm for nm, *_ in HUES if (chroma & in_band(h, nm)).sum() / n_area >= 0.03}
    return name, keep, present


def wordings(instr: str, **slots) -> dict:
    """The three prompt wordings of one instruction, from the production recipe (`tools/artpipe/edit_recipe.py`)."""
    return {style: edit_recipe.prompt(instr, style, **slots) for style in edit_recipe.STYLES}


def prepare(case: dict, kind: str, instr: str) -> dict | None:
    """The instruction on this input, or None when the input has no usable region for it.

    -> {"src", "instr", "prompt", "colour", "source_colour", "regions", "has_cutout"}"""
    cutout = case.get("cutout")
    if kind == "alpha" and not cutout:
        return None
    base = load(case["image"], cutout if (cutout or kind == "alpha") else None, kind)
    src, alpha = base["src"], base["alpha"]
    has_cutout = bool(cutout)
    seed = case["id"]
    if instr == "recolour":
        area = alpha >= 0.9 if has_cutout else np.ones(src.shape[:2], bool)
        found = _hue_target(src, area, seed)
        if not found:
            return None
        source, mask, present = found
        colour = _pick_other(present | {source}, seed)
        words = wordings("recolour", source=source, colour=colour)
        reg = regions(src, alpha, mask, has_cutout, backdrop_is_target=False)
        return {"src": src, "instr": instr, "prompt": words["keep"], "plain": words["plain"], "strict": words["strict"], "colour": colour, "source_colour": source,
                "regions": reg, "has_cutout": has_cutout, "alpha": alpha}
    if instr == "background":
        if not has_cutout or kind != "photo":
            return None
        back = alpha <= 0.02
        if back.mean() < MIN_ALPHA_REGION:
            return None
        found = _hue_target(src, alpha >= 0.9, seed)
        present = found[2] | {found[0]} if found else set()
        colour = _pick_other(present, seed)
        words = wordings("background", colour=colour)
        reg = regions(src, alpha, back, True, backdrop_is_target=True)
        reg["target"] = erode(back, 2)
        return {"src": src, "instr": instr, "prompt": words["keep"], "plain": words["plain"], "strict": words["strict"], "colour": colour, "source_colour": None,
                "regions": reg, "has_cutout": True, "alpha": alpha}
    raise KeyError(instr)


def input_path(root: Path, arr: np.ndarray) -> Path:
    """The input as a PNG named by its pixels (RGB when opaque, so a model step sees a plain image)."""
    opaque = bool((arr[..., 3] == 255).all())
    data = arr[..., :3] if opaque else arr
    key = hashlib.sha256(data.tobytes() + str(data.shape).encode()).hexdigest()[:20]
    path = root / f"{key}.png"
    if not path.is_file():
        root.mkdir(parents=True, exist_ok=True)
        Image.fromarray(data).save(path)
    return path


def mask_path(root: Path, mask: np.ndarray) -> Path:
    arr = (np.asarray(mask) * 255).astype(np.uint8) if np.asarray(mask).dtype == bool else np.asarray(mask, np.uint8)
    key = hashlib.sha256(arr.tobytes() + str(arr.shape).encode()).hexdigest()[:20]
    path = root / f"m_{key}.png"
    if not path.is_file():
        root.mkdir(parents=True, exist_ok=True)
        Image.fromarray(arr, "L").save(path)
    return path


def ideal(prep: dict, root: Path) -> np.ndarray:
    """The deterministic baseline: the production CPU edit (`pixel_edits.recolor`) on the exact region."""
    import pixel_edits
    src = prep["src"]
    inp = input_path(root, src)
    if prep["instr"] == "recolour":
        entry = {"name": "region", "mask": str(mask_path(root, prep["regions"]["target"])),
                 "color": hex_of(prep["colour"]), "preserve_luminance": True}
    else:
        cover = np.clip(1.0 - prep["alpha"], 0, 1)
        entry = {"name": "region", "mask": str(mask_path(root, (cover * 255).round().astype(np.uint8))),
                 "color": hex_of(prep["colour"])}
    job = {"kind": "edit", "id": "ideal", "seed": 17, "input": str(inp), "recolor": [entry]}
    pixel_edits.validate(job)
    with tempfile.TemporaryDirectory() as tmp:
        out = pixel_edits.recolor(job, Path(tmp), lambda p: p)
        return np.array(Image.open(out).convert("RGBA"))


def select(cases: list[dict]) -> list[dict]:
    """The bench inputs: `case`, `kind` (photo or alpha), `style`, `subject`, `instrs` for each."""
    groups: dict[tuple, list[dict]] = {}
    for c in cases:
        if c["set"] in ("chars", "objects", "scenes") and c["style"] in STANDARD_STYLES:
            groups.setdefault((c["style"], c["subject"]), []).append(c)
    out = []
    for (style, subject), rows in sorted(groups.items()):
        rows = sorted(rows, key=lambda c: c["id"])
        picked = 0
        for c in rows:
            if picked >= PER_GROUP:
                break
            for instr in ("recolour", "background"):
                if instr == "background" and not c.get("cutout"):
                    continue
                prep = prepare(c, "photo", instr)
                if prep is None:
                    continue
                out.append({"case": c["id"], "kind": "photo", "instr": instr, "style": style, "subject": subject})
            if picked < ALPHA_PER_GROUP and c.get("cutout") and subject in ("character", "object") \
                    and prepare(c, "alpha", "recolour") is not None:
                out.append({"case": c["id"], "kind": "alpha", "instr": "recolour", "style": style, "subject": subject})
            picked += 1
    return out
