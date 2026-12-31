"""Build the shared `repaint_cases` validation set (`artpipe.block_cases/1`) from the 8-style x 3-subject sets.

Constructs 112 deterministic ground-truth tasks (7 regimes x 8 styles x 2 subjects; 16 per regime):
- `small_detail` (mask ~1.5%-3.5% of canvas on high-detail foreground/scene patch)
- `large_region` (mask ~10%-16% of canvas across subject/scene core)
- `thin_long` (`box` with aspect >= 4.5:1 across active lines/structure)
- `touching_edge` (`box` or `mask` flush with 1-2 frame borders on active content)
- `crossing_hair_soft_alpha` (RGBA cutout where mask straddles opaque hair/fronds and fractional/transparent alpha)
- `extend_1side` (25% cropped off 1 border; `pad = [l, t, r, b]` restores `truth.png`)
- `extend_2sides` (~12.5%-16% cropped off 2 borders; `pad = [l, t, r, b]` restores `truth.png`)

Zero character names are ever emitted; descriptions come strictly from generic manifest prompts/traits
and measured local colour words.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tools" / "artpipe"))
sys.path.insert(0, str(ROOT / "eval" / "artpipe" / "blocks"))

from checks import colour  # noqa: E402
import harness  # noqa: E402

STYLES = list(harness.STYLES)
STYLE_WORDS = {
    "photoreal": "realistic photograph, natural lighting, sharp focus",
    "semi_real": "semi-realistic digital illustration, soft shaded rendering",
    "painterly": "painterly oil and gouache painting, visible brush strokes",
    "cel_anime": "anime cel shading, clean dark ink outlines, flat two-tone shadows",
    "flat_vector": "clean flat vector illustration, crisp geometric colour shapes, uniform fills",
    "line_art": "clean black ink line art illustration on light paper, crisp contour lines",
    "pixel_art": "crisp low-resolution pixel art sprite illustration, limited palette",
    "toon_3d": "stylized 3D toon render, smooth subsurface shading, soft studio lighting",
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _colour_word(rgb_u8: np.ndarray) -> str:
    """Map an sRGB triplet to a plain generic colour phrase using CIE Lab."""
    lab = colour.srgb_to_lab(np.asarray(rgb_u8, dtype=np.uint8).reshape(1, 1, 3), scale="byte")[0, 0]
    L, a, b = float(lab[0]), float(lab[1]), float(lab[2])
    c = (a * a + b * b) ** 0.5
    if c < 8.0:
        if L < 24:
            return "charcoal black"
        if L < 48:
            return "dark slate grey"
        if L < 76:
            return "neutral grey"
        if L < 90:
            return "pale silver grey"
        return "clean off-white"
    deg = (np.degrees(np.arctan2(b, a)) + 360.0) % 360.0
    tone = "deep " if L < 38 else ("pale " if L > 78 else "")
    if deg < 25 or deg >= 340:
        hue = "crimson red"
    elif deg < 58:
        hue = "warm orange-brown" if L < 55 else "warm coral orange"
    elif deg < 102:
        hue = "golden amber" if L < 72 else "warm yellow"
    elif deg < 165:
        hue = "foliage green"
    elif deg < 215:
        hue = "teal cyan"
    elif deg < 275:
        hue = "cobalt blue"
    elif deg < 315:
        hue = "violet purple"
    else:
        hue = "rose magenta"
    return tone + hue


def _region_swatches_and_words(rgba: np.ndarray, region_mask: np.ndarray, k: int = 3) -> tuple[list[str], list[str]]:
    vis = region_mask & (rgba[..., 3] >= 96)
    if int(vis.sum()) < 16:
        vis = region_mask
    pts = rgba[vis, :3]
    if pts.size == 0:
        return ["#808080"], ["neutral grey"]
    # Quantize to 16-level bins to pick distinct dominant region colours deterministically
    q = (pts // 24) * 24 + 12
    vals, counts = np.unique(q, axis=0, return_counts=True)
    order = np.argsort(-counts)
    chosen_rgb = []
    chosen_lab = []
    for idx in order:
        cand = vals[idx].astype(np.uint8)
        clab = colour.srgb_to_lab(cand.reshape(1, 1, 3), scale="byte")[0, 0]
        if all(float(np.linalg.norm(clab - prev)) >= 14.0 for prev in chosen_lab):
            chosen_rgb.append(cand)
            chosen_lab.append(clab)
            if len(chosen_rgb) >= k:
                break
    if not chosen_rgb:
        chosen_rgb = [vals[order[0]].astype(np.uint8)]
    hexes = [f"#{int(c[0]):02x}{int(c[1]):02x}{int(c[2]):02x}" for c in chosen_rgb]
    words = []
    for c in chosen_rgb:
        w = _colour_word(c)
        if w not in words:
            words.append(w)
    return hexes, words


def _generic_base_description(case: dict, raw_char_by_id: dict[str, dict]) -> str:
    src = case.get("source") or {}
    if isinstance(src.get("prompt"), str) and src["prompt"].strip():
        p = src["prompt"].strip()
        for drop in (
            ", single object, centred, whole object in view, isolated on a plain light grey background",
            ", full body, standing, front view, whole figure in view, plain light grey background",
            ", wide establishing view",
        ):
            p = p.replace(drop, "")
        return p
    raw_id = case["id"].split("/", 1)[-1]
    ch = raw_char_by_id.get(raw_id, {})
    traits = ch.get("traits") or {}
    parts = ["standing character figure"]
    if traits.get("hair_style") or traits.get("hair_colour"):
        hs = str(traits.get("hair_style", "styled hair")).replace("_", " ")
        hc = str(traits.get("hair_colour", "")).replace("chromatic_", "").replace("_", " ").strip()
        parts.append(f"with {hc} {hs}".replace("  ", " ").strip())
    if traits.get("outfit"):
        parts.append("wearing " + str(traits["outfit"]).replace("_", " "))
    if traits.get("accents") and traits["accents"] != "none":
        parts.append("with " + str(traits["accents"]).replace("_", " "))
    return " ".join(parts) + ", " + STYLE_WORDS[case["style"]]


# Euclidean px kept original inside the mask edge, as in real use: the paste's blend ring (feather 6) and the
# seam measure's inner sample (feather + 2 = 8 px), plus rounding.
ERASE_MARGIN = 9


def interior(mask_bool: np.ndarray, margin: int = ERASE_MARGIN) -> np.ndarray:
    """Mask pixels farther than `margin` px (Euclidean) from its edge inside the image (a frame edge is not a
    paste edge)."""
    padded = np.pad(mask_bool, 1, constant_values=True)
    return ndi.distance_transform_edt(padded)[1:-1, 1:-1] > margin


def _erase_region(rgba: np.ndarray, mask_bool: np.ndarray, *, preserve_alpha: bool = False) -> np.ndarray:
    """Erase structure inside `mask_bool` via Telea + smooth inner blur while keeping outside pixels & alpha exact."""
    rgb = rgba[..., :3].copy()
    hole_u8 = (mask_bool.astype(np.uint8)) * 255
    dil = cv2.dilate(hole_u8, np.ones((5, 5), np.uint8), iterations=1)
    telea = cv2.inpaint(rgb, dil, 15, cv2.INPAINT_TELEA)
    blurred = cv2.GaussianBlur(telea, (0, 0), sigmaX=7.0, sigmaY=7.0)
    dist = ndi.distance_transform_edt(mask_bool)
    inner_w = np.clip(dist / 5.0, 0.0, 1.0)[..., None]
    mixed = np.clip(np.rint(telea.astype(np.float32) * (1.0 - inner_w) + blurred.astype(np.float32) * inner_w), 0, 255).astype(np.uint8)
    out = rgba.copy()
    out[mask_bool, :3] = mixed[mask_bool]
    if preserve_alpha:
        out[..., 3] = rgba[..., 3]
    return out


def _active_center(rgba: np.ndarray, fg_mask: np.ndarray | None, win_w: int, win_h: int) -> tuple[int, int]:
    """Deterministically find the window center `(cx, cy)` with richest texture inside `fg_mask`."""
    h, w = rgba.shape[:2]
    gray = rgba[..., :3].astype(np.float32).mean(axis=2)
    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    energy = gx + gy + 4.0
    if fg_mask is not None and int(fg_mask.sum()) >= 256:
        # Erode slightly so interior masks stay well on the subject
        eroded = ndi.binary_erosion(fg_mask, iterations=6)
        use_fg = eroded if int(eroded.sum()) >= 128 else fg_mask
        energy = energy * use_fg.astype(np.float32)
    score = ndi.uniform_filter(energy, size=(max(16, win_h), max(16, win_w)), mode="constant", cval=0.0)
    margin_x = min(w // 3, max(win_w // 2 + 12, 24))
    margin_y = min(h // 3, max(win_h // 2 + 12, 24))
    sub = score[margin_y : h - margin_y, margin_x : w - margin_x]
    if sub.size == 0:
        return w // 2, h // 2
    iy, ix = np.unravel_index(int(np.argmax(sub)), sub.shape)
    return int(ix + margin_x), int(iy + margin_y)


def _soft_alpha_center(cut_rgba: np.ndarray, win_w: int, win_h: int) -> tuple[int, int]:
    """Locate a boundary window rich in both opaque hair/fronds (`A >= 210`) and soft/transparent edge (`A < 210`)."""
    h, w = cut_rgba.shape[:2]
    a = cut_rgba[..., 3]
    opaque = (a >= 210).astype(np.float32)
    soft = ((a >= 8) & (a < 235)).astype(np.float32)
    trans = (a < 8).astype(np.float32)
    op_f = ndi.uniform_filter(opaque, size=(win_h, win_w), mode="constant", cval=0.0)
    sf_f = ndi.uniform_filter(soft, size=(win_h, win_w), mode="constant", cval=0.0)
    tr_f = ndi.uniform_filter(trans, size=(win_h, win_w), mode="constant", cval=0.0)
    # Bias slightly toward upper half (hair / upper fronds) while requiring ~35-65% opaque and >=15% transparent
    yy = np.linspace(1.25, 0.85, h, dtype=np.float32)[:, None]
    balance = (1.0 - np.abs(op_f - 0.50) * 2.0).clip(0.0, 1.0)
    has_trans = (tr_f >= 0.12).astype(np.float32)
    score = (balance * (0.35 + 3.0 * sf_f) * has_trans * yy)
    mx = max(win_w // 2 + 8, 20)
    my = max(win_h // 2 + 8, 20)
    sub = score[my : h - my, mx : w - mx]
    if sub.size == 0 or float(sub.max()) <= 0:
        ys, xs = np.nonzero(a >= 128)
        if len(ys):
            return int(xs[len(xs) // 4]), int(ys.min() + min(win_h, (ys.max() - ys.min()) // 4))
        return w // 2, h // 3
    iy, ix = np.unravel_index(int(np.argmax(sub)), sub.shape)
    return int(ix + mx), int(iy + my)


def _crop_subject_to_edge(rgba: np.ndarray, fg_mask: np.ndarray | None, side: str) -> np.ndarray:
    """Crop a character/object canvas on a 16 px grid so active foreground touches `side` (`left`, `right`, `top`, `bottom`)."""
    h, w = rgba.shape[:2]
    if fg_mask is None or int(fg_mask.sum()) < 256:
        return rgba
    ys, xs = np.nonzero(fg_mask)
    fx0, fx1 = int(xs.min()), int(xs.max()) + 1
    fy0, fy1 = int(ys.min()), int(ys.max()) + 1
    if side == "bottom":
        new_h = max(256, ((min(h, fy1 - max(16, (fy1 - fy0) // 10)) ) // 16) * 16)
        return rgba[:new_h, :]
    if side == "top":
        cut_y = min(h - 256, ((fy0 + max(16, (fy1 - fy0) // 10)) // 16) * 16)
        new_h = ((h - cut_y) // 16) * 16
        return rgba[cut_y : cut_y + new_h, :]
    if side == "left":
        cut_x = min(w - 256, ((fx0 + max(16, (fx1 - fx0) // 5)) // 16) * 16)
        new_w = ((w - cut_x) // 16) * 16
        return rgba[:, cut_x : cut_x + new_w]
    if side == "right":
        new_w = max(256, ((min(w, fx1 - max(16, (fx1 - fx0) // 5))) // 16) * 16)
        return rgba[:, :new_w]
    return rgba


def build(val_root: Path | None = None) -> dict:
    root = Path(val_root) if val_root else harness.validation_root()
    base_cases = harness.load_cases(root=root, sets={"chars", "pixelchars", "objects", "scenes"})
    chars_doc = json.loads((root / "chars" / "manifest.json").read_text())
    raw_char_by_id = {c["id"]: c for c in chars_doc["cases"]}

    by_cell: dict[tuple[str, str], list[dict]] = {}
    for c in base_cases:
        by_cell.setdefault((c["style"], c["subject"]), []).append(c)

    out_dir = root / "repaint_cases"
    cases_dir = out_dir / "cases"
    cases_dir.mkdir(parents=True, exist_ok=True)

    # Two subjects per (style, regime): 8 styles x 2 = 16 cases per regime, 112 in total. The subject pair
    # rotates with style and regime so each regime sees every subject in at least 4 styles; the soft-alpha
    # regime needs a cutout, so it always uses the character and the object.
    manifest_cases = []
    regimes = ("small_detail", "large_region", "thin_long", "touching_edge", "crossing_hair_soft_alpha",
               "extend_1side", "extend_2sides")
    pairs = (("character", "object"), ("object", "scene"), ("scene", "character"))

    def _soft_alpha_share(c):
        if not c.get("cutout") or not Path(c["cutout"]).is_file():
            return -1.0
        with Image.open(c["cutout"]) as cim:
            a = np.asarray(cim.convert("RGBA"), dtype=np.uint8)[..., 3]
        return float(((a > 8) & (a < 235)).sum()) / max(1, int((a >= 235).sum()))

    for s_idx, style in enumerate(STYLES):
        pools = {sub: by_cell.get((style, sub), []) for sub in ("character", "object", "scene")}
        plan_rows = []
        for r_idx, regime in enumerate(regimes):
            subs = ("character", "object") if regime == "crossing_hair_soft_alpha" else pairs[(s_idx + r_idx) % 3]
            for k, subject in enumerate(subs):
                plan_rows.append((regime, subject, r_idx + k, k))

        for regime, subject, pick_idx, variant_k in plan_rows:
            pool = pools[subject]
            if not pool:
                continue
            if regime == "crossing_hair_soft_alpha":
                # Measured choice: the base whose cutout has the most fractional-alpha edge per opaque pixel.
                base = max(pool, key=_soft_alpha_share)
            else:
                base = pool[pick_idx % len(pool)]
            rot = s_idx + variant_k  # varies side, orientation and selection between the two cases of a cell

            cid = f"{style}_{subject}_{regime}"
            c_folder = cases_dir / cid
            c_folder.mkdir(parents=True, exist_ok=True)

            use_cutout_rgba = regime == "crossing_hair_soft_alpha"
            src_img_path = Path(base["cutout"]) if (use_cutout_rgba and base.get("cutout")) else Path(base["image"])
            with Image.open(src_img_path) as im:
                truth_rgba = np.asarray(im.convert("RGBA"), dtype=np.uint8)
            if not use_cutout_rgba:
                truth_rgba = truth_rgba.copy()
                truth_rgba[..., 3] = 255

            fg_mask = None
            if base.get("cutout") and Path(base["cutout"]).is_file():
                with Image.open(base["cutout"]) as cim:
                    fg_mask = np.asarray(cim.convert("RGBA"), dtype=np.uint8)[..., 3] >= 128

            base_desc = _generic_base_description(base, raw_char_by_id)
            h, w = truth_rgba.shape[:2]

            selection_mode = "mask"
            box_xyxy = None
            pad_ltrb = None

            if regime == "small_detail":
                rx = max(28, int(round(w * 0.075)))
                ry = max(28, int(round(h * 0.075)))
                cx, cy = _active_center(truth_rgba, fg_mask, 2 * rx, 2 * ry)
                m_im = Image.new("L", (w, h), 0)
                ImageDraw.Draw(m_im).ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=255)
                mask_u8 = np.asarray(m_im, dtype=np.uint8)
                before_rgba = _erase_region(truth_rgba, interior(mask_u8 > 0))

            elif regime == "large_region":
                rx = max(64, int(round(w * 0.19)))
                ry = max(64, int(round(h * 0.19)))
                cx, cy = _active_center(truth_rgba, fg_mask, 2 * rx, 2 * ry)
                m_im = Image.new("L", (w, h), 0)
                ImageDraw.Draw(m_im).rounded_rectangle([cx - rx, cy - ry, cx + rx, cy + ry], radius=min(rx, ry) // 2, fill=255)
                mask_u8 = np.asarray(m_im, dtype=np.uint8)
                before_rgba = _erase_region(truth_rgba, interior(mask_u8 > 0))

            elif regime == "thin_long":
                selection_mode = "box"
                vertical = (rot % 2 == 0) or subject == "character"
                if vertical:
                    bw = max(36, int(round(w * 0.052)))
                    bh = max(bw * 5, int(round(h * 0.28)))
                else:
                    bh = max(36, int(round(h * 0.055)))
                    bw = max(bh * 5, int(round(w * 0.28)))
                cx, cy = _active_center(truth_rgba, fg_mask, bw, bh)
                x0 = max(8, min(w - bw - 8, cx - bw // 2))
                y0 = max(8, min(h - bh - 8, cy - bh // 2))
                box_xyxy = [int(x0), int(y0), int(x0 + bw), int(y0 + bh)]
                mask_u8 = np.zeros((h, w), dtype=np.uint8)
                mask_u8[box_xyxy[1] : box_xyxy[3], box_xyxy[0] : box_xyxy[2]] = 255
                before_rgba = _erase_region(truth_rgba, interior(mask_u8 > 0))

            elif regime == "touching_edge":
                edge_side = ("bottom", "left", "right", "top")[rot % 4]
                if subject != "scene":
                    truth_rgba = _crop_subject_to_edge(truth_rgba, fg_mask, edge_side)
                    if fg_mask is not None:
                        fg_mask = _crop_subject_to_edge(
                            np.repeat(fg_mask[..., None].astype(np.uint8), 4, axis=2), fg_mask, edge_side
                        )[..., 0] > 0
                    h, w = truth_rgba.shape[:2]
                selection_mode = "box" if (rot % 2 == 0) else "mask"
                bw = max(72, int(round(w * 0.22)))
                bh = max(72, int(round(h * 0.20)))
                if edge_side == "bottom":
                    # Find most active x along bottom strip
                    strip = truth_rgba[h - bh : h, :, :3].astype(np.float32).std(axis=(0, 2))
                    best_x = int(np.argmax(ndi.uniform_filter1d(strip, size=bw)))
                    x0 = max(0, min(w - bw, best_x - bw // 2))
                    box_xyxy = [int(x0), int(h - bh), int(x0 + bw), int(h)]
                elif edge_side == "top":
                    strip = truth_rgba[:bh, :, :3].astype(np.float32).std(axis=(0, 2))
                    best_x = int(np.argmax(ndi.uniform_filter1d(strip, size=bw)))
                    x0 = max(0, min(w - bw, best_x - bw // 2))
                    box_xyxy = [int(x0), 0, int(x0 + bw), int(bh)]
                elif edge_side == "left":
                    strip = truth_rgba[:, :bw, :3].astype(np.float32).std(axis=(1, 2))
                    best_y = int(np.argmax(ndi.uniform_filter1d(strip, size=bh)))
                    y0 = max(0, min(h - bh, best_y - bh // 2))
                    box_xyxy = [0, int(y0), int(bw), int(y0 + bh)]
                else:
                    strip = truth_rgba[:, w - bw : w, :3].astype(np.float32).std(axis=(1, 2))
                    best_y = int(np.argmax(ndi.uniform_filter1d(strip, size=bh)))
                    y0 = max(0, min(h - bh, best_y - bh // 2))
                    box_xyxy = [int(w - bw), int(y0), int(w), int(y0 + bh)]

                m_im = Image.new("L", (w, h), 0)
                if selection_mode == "box":
                    m_im.paste(255, tuple(box_xyxy))
                else:
                    ImageDraw.Draw(m_im).rounded_rectangle(box_xyxy, radius=18, fill=255)
                    # Ensure border touch stays flush
                    if edge_side == "bottom":
                        m_im.paste(255, (box_xyxy[0] + 12, h - 18, box_xyxy[2] - 12, h))
                    elif edge_side == "top":
                        m_im.paste(255, (box_xyxy[0] + 12, 0, box_xyxy[2] - 12, 18))
                    elif edge_side == "left":
                        m_im.paste(255, (0, box_xyxy[1] + 12, 18, box_xyxy[3] - 12))
                    else:
                        m_im.paste(255, (w - 18, box_xyxy[1] + 12, w, box_xyxy[3] - 12))
                    box_xyxy = None
                mask_u8 = np.asarray(m_im, dtype=np.uint8)
                before_rgba = _erase_region(truth_rgba, interior(mask_u8 > 0))

            elif regime == "crossing_hair_soft_alpha":
                # Ensure soft fractional alpha exists along the subject boundary (e.g. pixel_art cutout has crisp/soft edges)
                rx = max(44, int(round(w * 0.11)))
                ry = max(44, int(round(h * 0.10)))
                cx, cy = _soft_alpha_center(truth_rgba, 2 * rx, 2 * ry)
                m_im = Image.new("L", (w, h), 0)
                ImageDraw.Draw(m_im).ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=255)
                mask_u8 = np.asarray(m_im, dtype=np.uint8)
                # Composite RGB over neutral grey before Telea erasure so transparent (0,0,0,0) never bleeds black into before.png!
                a_f = truth_rgba[..., 3:4].astype(np.float32) / 255.0
                comp = np.clip(np.rint(truth_rgba[..., :3].astype(np.float32) * a_f + 232.0 * (1.0 - a_f)), 0, 255).astype(np.uint8)
                comp_rgba = np.concatenate([comp, np.full((h, w, 1), 255, dtype=np.uint8)], axis=-1)
                erased_comp = _erase_region(comp_rgba, interior(mask_u8 > 0))[..., :3].astype(np.float32)
                # Unmix the erase's change, not the colour: dividing the colour by max(alpha, 0.25) darkened every
                # pixel under alpha 0.25, so the input differed from the known answer at the soft edge itself.
                unmixed_before = np.where(
                    a_f >= 0.04,
                    np.clip(truth_rgba[..., :3].astype(np.float32) + (erased_comp - comp.astype(np.float32))
                            / np.maximum(a_f, 0.25), 0.0, 255.0),
                    0.0,
                )
                before_rgba = truth_rgba.copy()
                m_bool = interior(mask_u8 > 0)  # the blend ring stays original
                before_rgba[m_bool, :3] = np.rint(unmixed_before[m_bool]).astype(np.uint8)

            elif regime in ("extend_1side", "extend_2sides"):
                selection_mode = "pad"
                # Frame character/object tightly enough that outer 25% contains active context/subject continuation
                if subject != "scene" and fg_mask is not None and int(fg_mask.sum()) >= 512:
                    ys, xs = np.nonzero(fg_mask)
                    pad_m = 48
                    cx0 = max(0, ((int(xs.min()) - pad_m) // 16) * 16)
                    cy0 = max(0, ((int(ys.min()) - pad_m) // 16) * 16)
                    cx1 = min(w, ((int(xs.max()) + pad_m + 15) // 16) * 16)
                    cy1 = min(h, ((int(ys.max()) + pad_m + 15) // 16) * 16)
                    if (cx1 - cx0) >= 320 and (cy1 - cy0) >= 320:
                        truth_rgba = truth_rgba[cy0:cy1, cx0:cx1].copy()
                        h, w = truth_rgba.shape[:2]

                if regime == "extend_1side":
                    side_pick = ("right", "left", "bottom", "top")[rot % 4]
                    if side_pick == "right":
                        px = max(64, ((w // 4) // 16) * 16)
                        pad_ltrb = [0, 0, int(px), 0]
                        before_rgba = truth_rgba[:, : w - px].copy()
                    elif side_pick == "left":
                        px = max(64, ((w // 4) // 16) * 16)
                        pad_ltrb = [int(px), 0, 0, 0]
                        before_rgba = truth_rgba[:, px:].copy()
                    elif side_pick == "bottom":
                        py = max(64, ((h // 4) // 16) * 16)
                        pad_ltrb = [0, 0, 0, int(py)]
                        before_rgba = truth_rgba[: h - py, :].copy()
                    else:
                        py = max(64, ((h // 4) // 16) * 16)
                        pad_ltrb = [0, int(py), 0, 0]
                        before_rgba = truth_rgba[py:, :].copy()
                else:
                    px = max(48, ((w // 7) // 16) * 16)
                    py = max(48, ((h // 7) // 16) * 16)
                    pad_ltrb = ([px, 0, px, 0], [0, 0, px, py], [0, py, 0, py], [px, py, 0, 0])[rot % 4]
                    pad_ltrb = [int(v) for v in pad_ltrb]
                    l_p, t_p, r_p, b_p = pad_ltrb
                    before_rgba = truth_rgba[t_p : h - b_p, l_p : w - r_p].copy()

                l_p, t_p, r_p, b_p = pad_ltrb
                mask_u8 = np.full((h, w), 255, dtype=np.uint8)
                mask_u8[t_p : h - b_p, l_p : w - r_p] = 0
            else:
                raise ValueError(regime)

            swatches, colour_words = _region_swatches_and_words(truth_rgba, mask_u8 > 0, k=6)
            colour_phrase = ", ".join(colour_words[:3])
            style_phrase = STYLE_WORDS[style]

            if selection_mode == "pad":
                prompt_describe = f"{base_desc}, seamless continuation in {colour_phrase} tones"
                prompt_edit = (
                    f"Seamlessly extend the padded outer border to continue {base_desc} "
                    f"in matching {colour_phrase} tones, lighting and perspective, keeping the inner image identical."
                )
            elif regime == "large_region":
                prompt_describe = f"{base_desc}, detailed {colour_phrase} region matching surrounding shading and lines"
                prompt_edit = (
                    f"Restore sharp, seamless detail in the smoothed patch to complete {base_desc} "
                    f"with matching {colour_phrase} colours, texture and lighting, keeping all surrounding pixels identical."
                )
            elif regime == "crossing_hair_soft_alpha":
                part_noun = "hair strands and soft silhouette edge" if subject == "character" else "fine fronds and outer edge detail"
                prompt_describe = f"close-up detail of {colour_phrase} {part_noun}, {style_phrase}"
                prompt_edit = (
                    f"Restore crisp, seamless {colour_phrase} {part_noun} across the smoothed boundary patch "
                    f"in matching {style_phrase}, keeping all surrounding pixels identical."
                )
            else:
                subj_noun = {"character": "garment fabric, hair and trim", "object": "surface material and rim detail", "scene": "architectural and natural surface texture"}[subject]
                prompt_describe = f"close-up detail of {colour_phrase} {subj_noun}, seamless continuation, {style_phrase}"
                prompt_edit = (
                    f"Restore sharp, seamless {colour_phrase} {subj_noun} across the smoothed patch "
                    f"in matching {style_phrase}, keeping all surrounding pixels identical."
                )

            before_file = c_folder / "before.png"
            truth_file = c_folder / "truth.png"
            mask_file = c_folder / "mask.png"

            if use_cutout_rgba:
                Image.fromarray(before_rgba, "RGBA").save(before_file)
                Image.fromarray(truth_rgba, "RGBA").save(truth_file)
            else:
                Image.fromarray(before_rgba[..., :3], "RGB").save(before_file)
                Image.fromarray(truth_rgba[..., :3], "RGB").save(truth_file)
            Image.fromarray(mask_u8, "L").save(mask_file)

            tags = [
                "repaint_case",
                "extend" if selection_mode == "pad" else "inpaint",
                regime,
                f"sel_{selection_mode}",
                "rgba_soft_cutout" if use_cutout_rgba else "opaque_rgb",
            ]

            manifest_cases.append(
                {
                    "id": cid,
                    "style": style,
                    "subject": subject,
                    "image": f"cases/{cid}/before.png",
                    "masks": {"target": f"cases/{cid}/mask.png"},
                    "files": {"truth": f"cases/{cid}/truth.png"},
                    "tags": tags,
                    "props": {
                        "regime": regime,
                        "mode": "extend" if selection_mode == "pad" else "inpaint",
                        "selection_mode": selection_mode,
                        "alpha_mode": "rgba_soft_cutout" if use_cutout_rgba else "opaque_rgb",
                        "box": box_xyxy,
                        "pad": pad_ltrb,
                        "truth_size": [int(w), int(h)],
                        "before_size": [int(before_rgba.shape[1]), int(before_rgba.shape[0])],
                        "mask_fraction": round(float((mask_u8 > 0).mean()), 4),
                        "swatches": swatches,
                        "prompt_describe": prompt_describe,
                        "prompt_edit": prompt_edit,
                    },
                    "source": {
                        "derived_from": base["id"],
                        "source_sha256": _sha256(src_img_path),
                        "base_source": base.get("source"),
                    },
                    "licence": base.get("licence", "Shared validation set"),
                }
            )

    doc = {
        "schema": harness.SCHEMA,
        "set": "repaint_cases",
        "builder": "eval/artpipe/blocks/repaint/build_cases.py",
        "counts": {
            "total": len(manifest_cases),
            "by_style": dict(Counter(c["style"] for c in manifest_cases)),
            "by_subject": dict(Counter(c["subject"] for c in manifest_cases)),
            "by_regime": dict(Counter(c["props"]["regime"] for c in manifest_cases)),
            "by_selection": dict(Counter(c["props"]["selection_mode"] for c in manifest_cases)),
            "by_alpha": dict(Counter(c["props"]["alpha_mode"] for c in manifest_cases)),
        },
        "cases": manifest_cases,
    }
    (out_dir / "manifest.json").write_text(json.dumps(doc, indent=2) + "\n")
    return doc


if __name__ == "__main__":
    built = build()
    print(json.dumps(built["counts"], indent=2))
