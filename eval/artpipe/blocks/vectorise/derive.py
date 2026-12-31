"""Derived known-answer cases for the vectorise bench, built once and frozen.

Each derived case starts from an image in another validation set (generated characters, objects and
scenes, recolour line-art keys, procedural pixel sprites) and becomes a label map: a small set of exact
colours plus transparency. The label map is smoothed at 5x, so every boundary is a curve rather than a
pixel staircase. The input given to the block is the 5x drawing box-filtered to 1x (anti-aliased
colour and alpha edges, like any rendered flat artwork). The truth is the 5x drawing sampled at each
pixel centre. A perfect vectoriser rasterised at 1x with centre sampling reproduces the truth.

Regimes written here: flat_characters, generated_cel_flat, lineart_pages, pixel_sprites and
hard_soft_hair. Inputs that are not ours keep their source licence and stay local.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

SS = 5  # supersampling factor; index SS // 2 is the exact pixel centre


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _load_rgba(path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGBA"), dtype=np.uint8).copy()


def _resize_rgba(rgba: np.ndarray, max_side: int) -> np.ndarray:
    h, w = rgba.shape[:2]
    s = max_side / max(h, w)
    if s >= 1.0:
        return rgba
    tw, th = max(1, round(w * s)), max(1, round(h * s))
    a = rgba[..., 3:4].astype(np.float32) / 255.0
    pm = np.concatenate([rgba[..., :3].astype(np.float32) * a, a * 255.0], axis=-1)
    small = cv2.resize(pm, (tw, th), interpolation=cv2.INTER_AREA)
    al = small[..., 3:4] / 255.0
    rgb = np.where(al > 1e-4, small[..., :3] / np.maximum(al, 1e-4), 0.0)
    return np.clip(np.rint(np.concatenate([rgb, small[..., 3:4]], axis=-1)), 0, 255).astype(np.uint8)


def _absorb_small(idx: np.ndarray, min_px: int) -> np.ndarray:
    """Give every 4-connected component smaller than min_px the most common neighbouring label."""
    out = idx.copy()
    for _ in range(3):
        changed = False
        for lab in np.unique(out):
            comp, n = ndimage.label(out == lab)
            if n == 0:
                continue
            sizes = np.bincount(comp.ravel())
            for cid in np.nonzero(sizes < min_px)[0]:
                if cid == 0:
                    continue
                m = comp == cid
                ring = ndimage.binary_dilation(m) & ~m
                if not ring.any():
                    continue
                vals, counts = np.unique(out[ring], return_counts=True)
                out[m] = vals[np.argmax(counts)]
                changed = True
        if not changed:
            break
    return out


MIN_TRUTH_DE = 0.03  # Oklab distance below which two flat colours are not a fair separate answer


def _merge_close(pal: np.ndarray, pixels: np.ndarray) -> np.ndarray:
    """Drop the less-used of any two swatches closer than MIN_TRUTH_DE (about one just-noticeable difference).

    Closer swatches are not reliably separable by eye, and an anti-aliased blend of two other colours can sit
    nearer to either one, so asking the block to keep them apart would test luck rather than tracing.
    """
    from checks import colour

    pal = [np.asarray(p) for p in pal]
    pixels = pixels[:: max(1, len(pixels) // 50000)]
    while len(pal) > 1:
        lab = colour.srgb_to_oklab(np.asarray(pal, float), scale="byte")
        d = np.linalg.norm(lab[:, None] - lab[None], axis=-1) + np.eye(len(pal)) * 9
        i, j = np.unravel_index(int(d.argmin()), d.shape)
        if d[i, j] >= MIN_TRUTH_DE:
            break
        near = ((pixels.astype(np.int32)[:, None, :] - np.asarray(pal)[None]) ** 2).sum(-1).argmin(-1)
        drop = i if (near == i).sum() < (near == j).sum() else j
        pal.pop(int(drop))
    return np.asarray(pal, np.int32)


def label_map(rgba: np.ndarray, k: int, *, min_px: int = 20, seed: int = 0):
    """Flatten an image to k Oklab k-means colours plus transparency (-1). Returns (idx, palette)."""
    import recolour

    h, w = rgba.shape[:2]
    opaque = bool(rgba[..., 3].min() >= 250)
    fg = np.ones((h, w), bool) if opaque else rgba[..., 3] >= 128
    rgb = cv2.bilateralFilter(rgba[..., :3].copy(), d=7, sigmaColor=30, sigmaSpace=5)
    pal = recolour.fit_palette(rgb[fg], k, space="oklab", seed=seed).astype(np.int32)
    pal = _merge_close(pal, rgb[fg])
    d = ((rgb.astype(np.int32)[..., None, :] - pal[None, None]) ** 2).sum(-1)
    idx = np.where(fg, d.argmin(-1), -1)
    idx = _absorb_small(idx, min_px)
    used = [int(v) for v in np.unique(idx) if v >= 0]
    remap = np.full(len(pal) + 1, -1)
    for new, old in enumerate(used):
        remap[old] = new
    idx = np.where(idx >= 0, remap[idx], -1)
    return idx, pal[used]


def smooth_hi(idx: np.ndarray, sigma: float = 0.6) -> np.ndarray:
    """5x label map with curved boundaries: per-label bilinear upsample, Gaussian blur, argmax."""
    h, w = idx.shape
    labs = np.unique(idx)
    best = np.full((h * SS, w * SS), -1.0, np.float32)
    out = np.zeros((h * SS, w * SS), np.int32)
    for lab in labs:
        up = cv2.resize((idx == lab).astype(np.float32), (w * SS, h * SS), interpolation=cv2.INTER_LINEAR)
        up = cv2.GaussianBlur(up, (0, 0), sigma * SS)
        better = up > best
        best[better] = up[better]
        out[better] = lab
    return out


def plurality(hi: np.ndarray, ss: int = SS, alpha: np.ndarray | None = None) -> np.ndarray:
    """Per-pixel label covering the largest share of each ss x ss block (-1 counts as a label; it loses ties).

    alpha (0..1, same shape as hi) weights soft high-resolution edges: a subpixel counts alpha for its label
    and 1 - alpha for transparency, so foreground versus transparent is exactly box-filtered alpha >= 0.5.
    """
    H, W = hi.shape
    h, w = H // ss, W // ss
    hi = hi[: h * ss, : w * ss]
    a = np.ones(hi.shape, np.float32) if alpha is None else alpha[: h * ss, : w * ss].astype(np.float32)
    labs = [int(v) for v in np.unique(hi) if v >= 0] + [-1]  # transparent last: it loses ties
    counts = []
    for lab in labs:
        wgt = (1.0 - a) + np.where(hi == -1, a, 0.0) if lab == -1 else np.where(hi == lab, a, 0.0)
        counts.append(wgt.reshape(h, ss, w, ss).sum((1, 3)))
    C = np.stack(counts)
    order = np.argsort(-C, axis=0, kind="stable")
    labs_a = np.asarray(labs)
    best, second = labs_a[order[0]], labs_a[order[1]] if len(labs) > 1 else labs_a[order[0]]
    out = best.copy()
    # A region drawn mostly by pixels no label covers half of (a 1 px line between pixel centres) is not
    # in the 1x image as its own colour; its no-majority pixels take their runner-up label instead.
    weak = np.take_along_axis(C, order[:1], 0)[0] < 0.5 * ss * ss
    for lab in np.unique(best):
        if lab < 0:
            continue
        cl, n = ndimage.label(best == lab)
        if n == 0:
            continue
        sizes = np.bincount(cl.ravel(), minlength=n + 1)
        weak_n = np.bincount(cl[weak], minlength=n + 1)
        bad = np.nonzero((weak_n * 2 > sizes) & (np.arange(n + 1) > 0))[0]
        if len(bad):
            sel = np.isin(cl, bad) & weak
            out[sel] = second[sel]
    return out


def render_pair(hi: np.ndarray, pal: np.ndarray, *, background=None):
    """Box-filter a 5x label map to an anti-aliased 1x RGBA input; the truth is the area-plurality label."""
    H, W = hi.shape
    h, w = H // SS, W // SS
    fg = hi >= 0
    rgb = np.zeros((H, W, 3), np.float32)
    rgb[fg] = pal[hi[fg]]
    a = fg.astype(np.float32)
    if background is not None:
        rgb[~fg] = background
        a[:] = 1.0
    pm = rgb * a[..., None]
    pm = pm.reshape(h, SS, w, SS, 3).mean((1, 3))
    al = a.reshape(h, SS, w, SS).mean((1, 3))
    col = np.where(al[..., None] > 1e-6, pm / np.maximum(al[..., None], 1e-6), 0)
    img = np.concatenate([np.clip(np.rint(col), 0, 255), np.clip(np.rint(al * 255), 0, 255)[..., None]], -1).astype(np.uint8)
    img[img[..., 3] == 0, :3] = 0
    t_idx = plurality(hi)
    truth = np.zeros((h, w, 4), np.uint8)
    truth[t_idx >= 0, :3] = pal[t_idx[t_idx >= 0]]
    truth[t_idx >= 0, 3] = 255
    return img, truth, t_idx


def ink_from_boundaries(hi: np.ndarray, width_px: float) -> np.ndarray:
    """Ink strokes of width_px (native pixels) along every label boundary of a 5x label map."""
    edge = np.zeros_like(hi, bool)
    edge[:, 1:] |= hi[:, 1:] != hi[:, :-1]
    edge[1:, :] |= hi[1:, :] != hi[:-1, :]
    dist = ndimage.distance_transform_edt(~edge)
    return dist <= width_px * SS / 2.0


def page_pair(ink_hi: np.ndarray, *, ink=(22, 22, 28), paper=(250, 248, 242), uneven=0.0, transparent=False, seed=0):
    """Ink-on-paper page (or transparent ink) from a 5x ink mask; truth is ink covering at least half a pixel."""
    H, W = ink_hi.shape
    h, w = H // SS, W // SS
    cov = ink_hi.astype(np.float32).reshape(h, SS, w, SS).mean((1, 3))
    truth_ink = cov >= 0.5
    if transparent:
        img = np.zeros((h, w, 4), np.uint8)
        img[..., :3] = ink
        img[..., 3] = np.clip(np.rint(cov * 255), 0, 255).astype(np.uint8)
        img[img[..., 3] == 0, :3] = 0
    else:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        light = 1.0 - uneven * (0.55 * xx / max(1, w - 1) + 0.45 * yy / max(1, h - 1))
        pap = np.asarray(paper, np.float32)[None, None] * light[..., None]
        if uneven:
            pap = pap + np.random.default_rng(seed).normal(0, 2.0, pap.shape)
        col = pap * (1 - cov[..., None]) + np.asarray(ink, np.float32)[None, None] * cov[..., None]
        img = np.concatenate([np.clip(np.rint(col), 0, 255), np.full((h, w, 1), 255.0)], -1).astype(np.uint8)
    truth = np.zeros((h, w, 4), np.uint8)
    truth[truth_ink] = (*ink, 255)
    return img, truth


def sprite_from_labels(idx: np.ndarray, pal: np.ndarray, native: int, scale: int):
    """Pixel sprite: label map reduced to `native` px on the long side by area vote, nearest-upscaled."""
    h, w = idx.shape
    s = native / max(h, w)
    tw, th = max(4, round(w * s)), max(4, round(h * s))
    labs = np.unique(idx)
    votes = np.stack([cv2.resize((idx == lab).astype(np.float32), (tw, th), interpolation=cv2.INTER_AREA) for lab in labs])
    small = labs[votes.argmax(0)]
    small = _absorb_small(small, 2)
    big = np.repeat(np.repeat(small, scale, 0), scale, 1)
    img = np.zeros(big.shape + (4,), np.uint8)
    img[big >= 0, :3] = pal[big[big >= 0]]
    img[big >= 0, 3] = 255
    return img


def _hex(rgb) -> str:
    return "#%02x%02x%02x" % tuple(int(v) for v in rgb[:3])


def _palette_of(truth: np.ndarray) -> list[str]:
    fg = truth[..., 3] >= 128
    cols = np.unique(truth[fg, :3].reshape(-1, 3), axis=0)
    return [_hex(c) for c in cols]


def build_derived(root: Path, dest: Path) -> list[dict]:
    """Write derived cases under dest/derived/ and return their manifest rows."""
    import sys
    here = Path(__file__).resolve().parent
    if str(here.parent) not in sys.path:
        sys.path.insert(0, str(here.parent))
    import harness   # blocks/ is on the path just above; `blocks` itself is not a package

    out_dir = dest / "derived"
    out_dir.mkdir(parents=True, exist_ok=True)
    all_cases = harness.load_cases(root)
    by_set: dict[str, list[dict]] = {}
    for c in all_cases:
        by_set.setdefault(c["set"], []).append(c)
    rows: list[dict] = []

    def save(cid, img, truth, *, regime, style, subject, src, mode, extra=None, tags=()):
        ip, tp = out_dir / f"{cid}.png", out_dir / f"{cid}_truth.png"
        Image.fromarray(img, "RGBA").save(ip)
        Image.fromarray(truth, "RGBA").save(tp)
        alpha = img[..., 3]
        alpha_kind = "none" if alpha.min() == 255 else ("binary" if np.isin(alpha, (0, 255)).all() else "soft")
        rows.append({
            "id": cid, "style": style, "subject": subject,
            "image": f"derived/{cid}.png", "files": {"truth": f"derived/{cid}_truth.png"},
            "licence": src.get("licence") or "see source set",
            "source": {"kind": "derived", "from": src["id"], "sha256": _sha(src.get("cutout") or src["image"]),
                       "recipe": "eval/artpipe/blocks/vectorise/derive.py"},
            "tags": ["derived", "truth", *tags],
            "props": {"category": regime, "mode": mode, "size": [int(img.shape[1]), int(img.shape[0])],
                      "alpha": alpha_kind, "truth_palette": _palette_of(truth), **(extra or {})},
        })

    chars = sorted(by_set.get("chars", []), key=lambda c: c["id"])
    objects = sorted(by_set.get("objects", []), key=lambda c: c["id"])
    scenes = sorted(by_set.get("scenes", []), key=lambda c: c["id"])

    # flat_characters: every shared character, flattened to 4..12 colours, alpha silhouette kept.
    ks = (4, 6, 8, 12, 6, 10)
    for i, c in enumerate(chars):
        src = _resize_rgba(_load_rgba(c.get("cutout") or c["image"]), 200 if i % 5 else 360)
        idx, pal = label_map(src, ks[i % len(ks)], seed=i)
        img, truth, _ = render_pair(smooth_hi(idx), pal)
        name = c["id"].split("/", 1)[1]
        save(f"flatchar_{i:02d}_{name}"[:60], img, truth, regime="flat_characters", style=c["style"], subject="character",
             src=c, mode="layered", extra={"colors": len(pal)}, tags=("soft_edge_aa",))

    # generated_cel_flat: generated objects (alpha cutouts) and opaque scenes, 5..12 colours.
    ks = (5, 7, 9, 12)
    for i, c in enumerate(objects + scenes):
        scene = c["subject"] == "scene"
        src = _resize_rgba(_load_rgba(c["image"] if scene else (c.get("cutout") or c["image"])), 256 if i % 4 else 480)
        idx, pal = label_map(src, ks[i % len(ks)], seed=i)
        img, truth, _ = render_pair(smooth_hi(idx), pal)
        name = c["id"].split("/", 1)[1]
        save(f"celflat_{i:02d}_{name}"[:60], img, truth, regime="generated_cel_flat", style=c["style"], subject=c["subject"],
             src=c, mode="layered", extra={"colors": len(pal)}, tags=("opaque",) if scene else ())

    # lineart_pages: (a) recolour line-art keys with smoothed strokes; (b) region boundaries of characters.
    papers = [dict(paper=(250, 248, 242)), dict(paper=(244, 236, 214), ink=(40, 30, 24)),
              dict(paper=(252, 252, 252), uneven=0.22), dict(transparent=True, ink=(16, 18, 30))]
    keys, seen_ink = [], set()
    for c in sorted(by_set.get("lineart_keys", []), key=lambda c: c["id"]):
        src = _load_rgba(c["image"])
        luma = src[..., :3].astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
        digest = hashlib.sha1(np.packbits(luma < 128).tobytes()).hexdigest()
        share = float((luma < 128).mean())
        if digest not in seen_ink and 0.005 <= share <= 0.5:  # skip blank or all-ink keys  # several keys share one drawing with different fills
            seen_ink.add(digest)
            keys.append((c, luma))
    for i, (c, luma) in enumerate(keys[:16]):
        ink_idx = np.where(luma < 128, 0, -1)
        hi = smooth_hi(ink_idx, sigma=0.45) == 0
        p = papers[i % len(papers)]
        img, truth = page_pair(hi, seed=i, **p)
        name = c["id"].split("/", 1)[1]
        save(f"page_{i:02d}_{name}"[:60], img, truth, regime="lineart_pages", style=c["style"], subject=c["subject"],
             src=c, mode="lineart", extra={"paper": list(p.get("paper", (255, 255, 255))) if not p.get("transparent") else None,
                                           "uneven": p.get("uneven", 0.0)},
             tags=("uneven_paper",) if p.get("uneven") else ("transparent_ink",) if p.get("transparent") else ())
    picked = []
    seen_styles = set()
    for c in chars:
        if c["style"] not in seen_styles:
            seen_styles.add(c["style"])
            picked.append(c)
    seen_styles = set()
    for c in objects:
        if c["style"] not in seen_styles:
            seen_styles.add(c["style"])
            picked.append(c)
    n_keys = min(16, len(keys))
    for i, c in enumerate(picked[: max(8, 24 - n_keys)]):
        src = _resize_rgba(_load_rgba(c.get("cutout") or c["image"]), 240)
        idx, _pal = label_map(src, 6, seed=100 + i)
        hi = smooth_hi(idx)
        ink = ink_from_boundaries(hi, (1.2, 1.8, 2.5, 3.2)[i % 4])
        p = papers[(i + 1) % len(papers)]
        img, truth = page_pair(ink, seed=100 + i, **p)
        name = c["id"].split("/", 1)[1]
        save(f"page_{n_keys + i:02d}_{name}"[:60], img, truth, regime="lineart_pages", style=c["style"],
             subject="character" if c["set"] == "chars" else c["subject"],
             src=c, mode="lineart", extra={"paper": list(p.get("paper", (255, 255, 255))) if not p.get("transparent") else None,
                                           "uneven": p.get("uneven", 0.0), "stroke_px": (1.2, 1.8, 2.5, 3.2)[i % 4]},
             tags=("uneven_paper",) if p.get("uneven") else ("transparent_ink",) if p.get("transparent") else ())

    # pixel_sprites: (a) procedural sprites with exact truth at their grid; (b) characters and objects
    # reduced to 24..48 px sprites, shown at 1x, 3x or 6x.
    pix = sorted(by_set.get("pixelgen", []) + by_set.get("pixel", []), key=lambda c: c["id"])
    pix = [c for c in pix if not c["props"].get("blurred")]
    step = max(1, len(pix) // 12)
    for i, c in enumerate(pix[::step][:12]):
        if c["props"].get("blurred"):
            continue
        img = _load_rgba(c["image"])  # crisp nearest-neighbour grid: the image is its own truth
        img[img[..., 3] < 128] = 0
        img[img[..., 3] >= 128, 3] = 255
        name = c["id"].split("/", 1)[1]
        save(f"sprite_{i:02d}_{name}"[:60], img, img.copy(), regime="pixel_sprites", style="pixel_art", subject=c["subject"],
             src=c, mode="layered", extra={"colors": len(_palette_of(img)), "pixel_cell": c["props"].get("grid", 1)})
    srcs = chars[::3][:8] + objects[::2][:8]
    for i, c in enumerate(srcs):
        src = _resize_rgba(_load_rgba(c.get("cutout") or c["image"]), 192)
        idx, pal = label_map(src, (4, 6, 8, 5)[i % 4], seed=200 + i)
        native, scale = (24, 32, 40, 48)[i % 4], (1, 3, 6, 4)[i % 4]
        img = sprite_from_labels(idx, pal, native, scale)
        name = c["id"].split("/", 1)[1]
        save(f"sprite_{12 + i:02d}_{name}"[:60], img, img.copy(), regime="pixel_sprites", style=c["style"],
             subject="character" if c["set"] == "chars" else c["subject"], src=c, mode="layered",
             extra={"colors": len(_palette_of(img)), "pixel_cell": scale, "native_px": native})

    # hard_soft_hair: real soft-alpha cutouts; truth is the alpha >= 128 silhouette at 1x.
    soft = []
    for c in sorted(by_set.get("cutout_edge", []) + chars, key=lambda c: c["id"]):
        if not c.get("cutout") or c.get("subject") not in ("character", None):
            continue
        soft.append(c)
    count = 0
    for c in soft:
        if count >= 16:
            break
        src = _resize_rgba(_load_rgba(c["cutout"]), 256)
        a = src[..., 3]
        share = float(((a > 8) & (a < 247)).sum()) / max(1, int((a > 8).sum()))
        if share < 0.02:
            continue
        truth = np.zeros_like(src)
        truth[a >= 128] = (0, 0, 0, 255)
        name = c["id"].replace("/", "_")
        save(f"soft_{count:02d}_{name}"[:60], src, truth, regime="hard_soft_hair", style=c["style"], subject="character",
             src=c, mode="silhouette", extra={"soft_alpha_share": round(share, 4)}, tags=("soft_alpha", "hard_case"))
        count += 1
    return rows
