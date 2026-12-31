"""Build local known-answer layered composite case sets for the `segment` block bench (block 4).

Writes `data/artpipe/validation/segment_composites/manifest.json` (schema `artpipe.block_cases/1`),
keeping all generated/composited PNGs local and out of Git with recorded provenance and licences.

Covers two complementary non-circular ground-truth sources across all 8 styles x 3 subjects:
1. Real multi-layer cutout composites (`real_comp_*`, 16 cases = 8 styles x 2): composites real
   verified cutouts from `chars/`/`pixelchars/` and `objects/` onto style-matched `scenes/` with
   exact alpha-over occlusion math, exact visible & amodal part masks, and exact z-layer order.
2. Style-rendered layered component assemblies (72 cases across all 8 styles x 3 subjects + soft
   translucent edge fixtures):
   - Objects (`lamp_*`, `guitar_*`, `teaset_samecolour_*`: 24 cases across 8 styles)
   - Scenes (`village_*`, `harbour_*`, `fortress_samecolour_*`: 24 cases across 8 styles)
   - Characters (`traveller_*`, `formal_samecolour_*`: 16 cases across 8 styles)
   - Translucent soft-alpha & pixel-grid edge fixtures (`soft_*`: 8 cases across 8 styles)

Every case stores exact per-part visible masks (`masks/<part>.png`), exact raw amodal layer masks,
exact pairwise `(under, over)` occlusion relationships, exact part area shares (including small
parts `< 0.5%` of image area, thin parts, occluded parts, same-colour neighbours, outline-only
line art, and pixel art), and absent distractor prompts for false-part & confidence calibration checks.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy import ndimage

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "eval/artpipe/blocks"))
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import harness  # noqa: E402

STYLES = (
    "photoreal",
    "semi_real",
    "painterly",
    "cel_anime",
    "flat_vector",
    "line_art",
    "pixel_art",
    "toon_3d",
)

PROCEDURAL_LICENCE = "CC0-1.0 (project procedural layered known-answer fixture, eval/artpipe/blocks/segment/build_cases.py)"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _save_rgba(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(arr, dtype=np.uint8), "RGBA").save(path)


def _save_rgb(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(arr, dtype=np.uint8), "RGB").save(path)


def _save_l(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(arr, dtype=np.uint8), "L").save(path)


def _alpha_over(dst_rgba: np.ndarray, src_rgba: np.ndarray) -> np.ndarray:
    """Exact straight-alpha Porter-Duff source-over composite in float32."""
    dst = dst_rgba.astype(np.float32)
    src = src_rgba.astype(np.float32)
    sa = src[..., 3:4] / 255.0
    da = dst[..., 3:4] / 255.0
    out_a = sa + da * (1.0 - sa)
    safe_a = np.where(out_a > 1e-6, out_a, 1.0)
    out_rgb = (src[..., :3] * sa + dst[..., :3] * da * (1.0 - sa)) / safe_a
    out_rgb = np.where(out_a > 1e-6, out_rgb, 0.0)
    out = np.concatenate([np.rint(np.clip(out_rgb, 0, 255)), np.rint(np.clip(out_a * 255.0, 0, 255))], axis=-1)
    return out.astype(np.uint8)


def _style_render_layer(
    mask_u8: np.ndarray,
    base_rgb: tuple[int, int, int],
    style: str,
    seed: int,
    *,
    outline_rgb: tuple[int, int, int] = (22, 22, 28),
    paper_rgb: tuple[int, int, int] = (248, 246, 240),
    backdrop: bool = False,
) -> np.ndarray:
    """Render one isolated RGBA part layer in the target visual `style` while keeping its alpha exact.

    `backdrop=True` (full-frame sky, ground, water) keeps the style's texture, grid and outline but drops
    the lit-object shading (cel shadow wedge, pixel-art lower band, vector highlight wedge, 3-D specular
    blob). On a frame-wide region that shading paints a hard-edged shape of its own, which a viewer and
    the model both read as a separate object: in the first bench, SAM 3 found an absent "mountain"
    99.97% inside the cel shadow wedge of a sky, and every missed sky row in pixel art lay inside the band.
    """
    rng = np.random.default_rng(seed)
    h, w = mask_u8.shape
    a = mask_u8.copy()

    if style == "pixel_art":
        # Snap mask and shading to a 4x4 pixel-art grid so sprites have authentic crisp pixel steps.
        grid = 4
        small = Image.fromarray(a, "L").resize((max(1, w // grid), max(1, h // grid)), Image.Resampling.NEAREST)
        a = np.asarray(small.resize((w, h), Image.Resampling.NEAREST), dtype=np.uint8)
        a = np.where(a >= 128, 255, 0).astype(np.uint8)

    active = a > 0
    if not active.any():
        return np.zeros((h, w, 4), dtype=np.uint8)

    ys, xs = np.nonzero(active)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    yy = np.clip((np.arange(h, dtype=np.float32)[:, None] - y0) / max(1.0, float(y1 - y0)), 0.0, 1.0)
    xx = np.clip((np.arange(w, dtype=np.float32)[None, :] - x0) / max(1.0, float(x1 - x0)), 0.0, 1.0)
    base = np.array(base_rgb, dtype=np.float32)[None, None, :]

    dist_in = ndimage.distance_transform_edt(a >= 128).astype(np.float32)
    max_d = max(1.0, float(dist_in.max()))
    dome = np.clip(dist_in / min(24.0, max_d), 0.0, 1.0)

    if style == "line_art":
        # Outline-only black ink on paper: interior is paper colour so colour cues are completely absent!
        rgb = np.broadcast_to(np.array(paper_rgb, dtype=np.float32), (h, w, 3)).copy()
        ink = (a >= 128) & (dist_in <= 2.4)
        # Subtle cross-hatch strokes near lower-right edge for authentic ink illustration.
        hatch = (a >= 128) & ((np.arange(h)[:, None] + np.arange(w)[None, :]) % 9 == 0) & (xx + yy > 1.35)
        # Open white sky above horizon (with one small cloud outline) vs dense inked ground/water below horizon.
        is_top_sky = y0 == 0 and (x1 - x0) >= int(0.95 * w) and y1 < int(0.85 * h)
        if is_top_sky:
            hatch = np.zeros_like(ink)
            cx_c, cy_c = int(0.74 * w), 48
            cloud = (a >= 128) & (np.abs(((np.arange(w)[None, :] - cx_c) ** 2) / 1024.0 + ((np.arange(h)[:, None] - cy_c) ** 2) / 144.0 - 1.0) < 0.22)
            ink = ink | cloud
        is_bot_plane = y1 == h and (x1 - x0) >= int(0.95 * w) and y0 > int(0.15 * h)
        if is_bot_plane:
            horizon = (a >= 128) & (np.arange(h)[:, None] < y0 + 4)
            wave = (np.sin(np.arange(w, dtype=np.float32)[None, :] / 9.0) * 1.6).round().astype(np.int32)
            bot_lines = (a >= 128) & (((np.arange(h)[:, None] + wave) % 6 == 0) | ((np.arange(h)[:, None] % 12 == 3) & ((np.arange(w)[None, :] // 10) % 2 == 0)))
            ink = ink | horizon | bot_lines
        rgb[ink | hatch] = np.array(outline_rgb, dtype=np.float32)
        a_out = np.where(a >= 128, 255, 0).astype(np.uint8)
        return np.concatenate([rgb.round().astype(np.uint8), a_out[..., None]], axis=-1)

    if backdrop and style in ("flat_vector", "cel_anime", "pixel_art", "toon_3d"):
        # Flat style colour with a soft vertical falloff (lighter toward the horizon) and the style's edge.
        rgb = np.clip(base * (1.04 - 0.08 * yy[..., None]), 0, 255) * np.ones((1, w, 1), np.float32)
        if style == "pixel_art":
            grid = 4
            yq = ((np.arange(h) // grid) * grid)[:, None].astype(np.float32)
            yq = np.clip((yq - y0) / max(1.0, float(y1 - y0)), 0.0, 1.0)
            rgb = np.clip(base * (1.04 - 0.08 * yq[..., None]), 0, 255) * np.ones((1, w, 1), np.float32)
        return np.concatenate([np.rint(rgb).astype(np.uint8), a[..., None]], axis=-1)

    if style == "flat_vector":
        rgb = np.broadcast_to(base, (h, w, 3)).copy()
        # Subtle flat graphic highlight band + crisp 1.5-px vector seam so same-colour overlapping shapes remain distinct vectors.
        hi = (xx * 0.6 + yy * 0.4) < 0.28
        rgb[hi] = np.clip(base * 1.08 + 10.0, 0, 255)
        seam = (a >= 128) & (dist_in <= 1.6)
        rgb[seam] = np.clip(base * 0.72, 0, 255)
    elif style == "cel_anime":
        shade = np.where((xx * 0.45 + yy * 0.55) > 0.62, 0.78, 1.04).astype(np.float32)[..., None]
        rgb = np.clip(base * shade, 0, 255)
        rim = (a >= 128) & (dist_in <= 2.0)
        rgb[rim] = np.array(outline_rgb, dtype=np.float32)
    elif style == "pixel_art":
        grid = 4
        gy = (np.arange(h) // grid)[:, None]
        gx = (np.arange(w) // grid)[None, :]
        bayer = ((gx + gy) % 2 == 0)
        yy_q = ((np.arange(h) // grid) * grid + grid // 2)[:, None].astype(np.float32)
        yy_q = np.clip((yy_q - y0) / max(1.0, float(y1 - y0)), 0.0, 1.0)
        shade = np.where(yy_q > 0.65, 0.76, np.where((yy_q > 0.52) & bayer, 0.76, 1.05)).astype(np.float32)[..., None]
        rgb = np.clip(base * shade, 0, 255)
        if (h % grid) == 0 and (w % grid) == 0:
            cells = (a >= 128).reshape(h // grid, grid, w // grid, grid).any(axis=(1, 3))
            rim_cells = cells & (~ndimage.binary_erosion(cells, iterations=1))
            rim = np.repeat(np.repeat(rim_cells, grid, axis=0), grid, axis=1) & (a >= 128)
        else:
            rim = (a >= 128) & (~ndimage.binary_erosion(a >= 128, iterations=2))
        rgb[rim] = np.clip(base * 0.35, 0, 255)
    elif style == "toon_3d":
        light = (1.0 - 0.38 * xx - 0.42 * yy) * (0.72 + 0.36 * dome)
        spec = np.exp(-(((xx - 0.30) ** 2 + (yy - 0.26) ** 2) / 0.025)) * 55.0
        rgb = np.clip(base * light[..., None] + spec[..., None], 0, 255)
    elif style == "painterly":
        coarse = rng.normal(0.0, 14.0, size=(max(4, h // 10), max(4, w // 10), 3)).astype(np.float32)
        strokes = np.asarray(
            Image.fromarray(np.clip(coarse + 128, 0, 255).astype(np.uint8), "RGB").resize((w, h), Image.Resampling.BILINEAR),
            dtype=np.float32,
        ) - 128.0
        light = 0.78 + 0.42 * (1.0 - 0.5 * yy - 0.3 * xx) * (0.8 + 0.2 * dome)
        rgb = np.clip(base * light[..., None] + strokes * 1.15, 0, 255)
    elif style == "semi_real":
        light = (0.74 + 0.46 * (1.0 - 0.45 * yy - 0.35 * xx)) * (0.75 + 0.30 * dome)
        fine = rng.normal(0.0, 3.5, size=(h, w, 3)).astype(np.float32)
        rgb = np.clip(base * light[..., None] + fine, 0, 255)
    else:  # photoreal
        tex_low = rng.normal(0.0, 8.0, size=(max(8, h // 6), max(8, w // 6), 1)).astype(np.float32)
        tex = np.asarray(
            Image.fromarray(np.clip(tex_low[..., 0] + 128, 0, 255).astype(np.uint8), "L").resize((w, h), Image.Resampling.BICUBIC),
            dtype=np.float32,
        )[..., None] - 128.0
        grain = rng.normal(0.0, 4.5, size=(h, w, 3)).astype(np.float32)
        light = (0.68 + 0.52 * (1.0 - 0.48 * yy - 0.32 * xx)) * (0.70 + 0.35 * dome)
        spec = np.exp(-(((xx - 0.28) ** 2 + (yy - 0.24) ** 2) / 0.04)) * (0.0 if backdrop else 32.0)
        rgb = np.clip(base * light[..., None] + tex * 0.8 + grain + spec[..., None], 0, 255)

    return np.concatenate([np.rint(rgb).astype(np.uint8), a[..., None]], axis=-1)


def _draw_mask(size: tuple[int, int], draw_fn, *, aa: bool = True) -> np.ndarray:
    w, h = size
    ss = 4 if aa else 1
    canvas = Image.new("L", (w * ss, h * ss), 0)
    d = ImageDraw.Draw(canvas)
    draw_fn(d, ss)
    if ss > 1:
        canvas = canvas.resize((w, h), Image.Resampling.BILINEAR)
        return np.asarray(canvas, dtype=np.uint8)
    arr = np.asarray(canvas, dtype=np.uint8)
    if (h % 4) == 0 and (w % 4) == 0 and arr.any():
        cells = arr.reshape(h // 4, 4, w // 4, 4).mean(axis=(1, 3)) >= 96.0
        if cells.any():
            return (np.repeat(np.repeat(cells, 4, axis=0), 4, axis=1).astype(np.uint8) * 255)
    return arr


def _assemble_layered_case(
    cdir: Path,
    case_id: str,
    style: str,
    subject: str,
    canvas_rgba: np.ndarray,
    layers: list[dict],
    *,
    absent_prompts: list[str],
    extra_tags: list[str] = (),
    transparent_canvas: bool = False,
    soft_truth: bool = False,
    source_meta: dict | None = None,
    licence: str = PROCEDURAL_LICENCE,
) -> dict:
    """Composite `layers` (`[{id, prompt, phrases, rgba, ...}]`) in back-to-front order and compute exact truth."""
    comp = canvas_rgba.copy()
    h, w = comp.shape[:2]
    n = len(layers)
    raw_alphas = [lay["rgba"][..., 3].astype(np.float32) / 255.0 for lay in layers]

    for lay in layers:
        # Subtle contact shadow underneath upper layers in shaded styles so same-colour neighbours have physical cues.
        if style in ("photoreal", "semi_real", "painterly", "toon_3d") and not lay.get("is_backdrop"):
            sh_a = ndimage.gaussian_filter(lay["rgba"][..., 3].astype(np.float32), sigma=2.5) * 0.28
            shadow = np.zeros((h, w, 4), dtype=np.uint8)
            shadow[..., 3] = np.rint(np.clip(sh_a, 0, 255)).astype(np.uint8)
            comp = _alpha_over(comp, shadow)
        comp = _alpha_over(comp, lay["rgba"])

    if transparent_canvas:
        _save_rgba(cdir / "image.png", comp)
        img_mode = "RGBA"
        u_a = set(map(int, np.unique(comp[..., 3])))
        alpha_kind = "none" if u_a == {255} else ("binary" if u_a <= {0, 255} else "soft")
    else:
        _save_rgb(cdir / "image.png", comp[..., :3])
        img_mode = "RGB"
        alpha_kind = "none"

    # Compute exact visible probability per layer after upper-layer alpha occlusion!
    vis_probs = []
    occluder_above = np.zeros((h, w), dtype=np.float32)
    for idx in range(n - 1, -1, -1):
        vis_i = raw_alphas[idx] * (1.0 - occluder_above)
        vis_probs.append(vis_i)
        occluder_above = occluder_above + raw_alphas[idx] * (1.0 - occluder_above)
    vis_probs.reverse()

    masks_rel: dict[str, str] = {}
    files_rel: dict[str, str] = {}
    parts_truth: list[dict] = []
    truth_pairs: list[list[str]] = []

    for idx, (lay, raw_p, vis_p) in enumerate(zip(layers, raw_alphas, vis_probs)):
        pid = lay["id"]
        if soft_truth:
            vis_u8 = np.rint(np.clip(vis_p, 0.0, 1.0) * 255.0).astype(np.uint8)
            amodal_u8 = np.rint(np.clip(raw_p, 0.0, 1.0) * 255.0).astype(np.uint8)
        else:
            vis_u8 = ((vis_p >= 0.5) * 255).astype(np.uint8)
            amodal_u8 = ((raw_p >= 0.5) * 255).astype(np.uint8)
        rel_vis = f"cases/{case_id}/masks/{pid}.png"
        rel_amo = f"cases/{case_id}/amodal/{pid}.png"
        _save_l(cdir / f"masks/{pid}.png", vis_u8)
        _save_l(cdir / f"amodal/{pid}.png", amodal_u8)
        masks_rel[pid] = rel_vis
        files_rel[f"amodal_{pid}"] = rel_amo

        vis_b = vis_u8 >= 128 if not soft_truth else vis_u8 >= 16
        amo_b = amodal_u8 >= 128 if not soft_truth else amodal_u8 >= 16
        ys, xs = np.nonzero(vis_b)
        if not len(xs):
            continue
        vbox = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
        # Interior positive point at peak distance transform of visible mask (guaranteed strictly inside the visible part!).
        dist = ndimage.distance_transform_edt(vis_b)
        py, px = np.unravel_index(int(dist.argmax()), dist.shape)
        # Exterior negative point outside amodal mask near bounding box.
        outside = ~ndimage.binary_dilation(amo_b, iterations=4)
        if outside.any():
            oy, ox = np.nonzero(outside)
            d2 = (oy - py) ** 2 + (ox - px) ** 2
            neg_idx = int(d2.argmin())
            neg_pt = [int(ox[neg_idx]), int(oy[neg_idx])]
        else:
            neg_pt = [0, 0]

        vis_px = int((vis_u8 >= 128).sum())
        amo_px = max(1, int((amodal_u8 >= 128).sum()))
        occ_ratio = round(1.0 - min(1.0, vis_px / float(amo_px)), 4)
        share = round(vis_px / float(h * w), 6)

        # Thinness: ratio of 1-px contour perimeter to area (high on staffs, cords, poles, ties).
        er = ndimage.binary_erosion(vis_b, iterations=1)
        perim = int((vis_b & ~er).sum())
        thin_ratio = round(perim / float(max(1, vis_px)), 4)

        parts_truth.append({
            "id": pid,
            "prompt": lay["prompt"],
            "phrases": lay.get("phrases", [lay["prompt"]]),
            "layer": idx,
            "box": vbox,
            "point": [int(px), int(py)],
            "negative_point": neg_pt,
            "area_px": vis_px,
            "area_share": share,
            "occluded_fraction": occ_ratio,
            "thin_ratio": thin_ratio,
            "tags": list(lay.get("tags", ())),
        })

    # Ground-truth layer-order pairs: any pair (i < j) where j actually occluded pixels of i (or sits inside i).
    for i in range(n):
        for j in range(i + 1, n):
            pi, pj = layers[i]["id"], layers[j]["id"]
            if not any(p["id"] == pi for p in parts_truth) or not any(p["id"] == pj for p in parts_truth):
                continue
            ov_px = int(((raw_alphas[i] >= 0.5) & (raw_alphas[j] >= 0.5)).sum())
            if ov_px >= 12:
                truth_pairs.append([pi, pj])  # pi is UNDER pj

    truth_doc = {
        "case_id": case_id,
        "style": style,
        "subject": subject,
        "size": [w, h],
        "soft_truth": soft_truth,
        "parts": parts_truth,
        "layer_pairs": truth_pairs,
        "absent_prompts": absent_prompts,
    }
    truth_json_path = cdir / "truth.json"
    truth_json_path.write_text(json.dumps(truth_doc, indent=2) + "\n")
    files_rel["truth_meta"] = f"cases/{case_id}/truth.json"

    all_tags = sorted(set(["known_layers", *extra_tags, *(t for p in parts_truth for t in p["tags"])]))
    return {
        "id": case_id,
        "style": style,
        "subject": subject,
        "image": f"cases/{case_id}/image.png",
        "masks": masks_rel,
        "files": files_rel,
        "props": {
            "size": [w, h],
            "mode": img_mode,
            "bit_depth": 8,
            "palette": False,
            "alpha": alpha_kind,
            "format": "PNG",
            "parts_count": len(parts_truth),
            "layer_pairs_count": len(truth_pairs),
            "soft_truth": soft_truth,
        },
        "tags": all_tags,
        "source": source_meta or {"kind": "procedural", "builder": "eval/artpipe/blocks/segment/build_cases.py", "sha256": _sha(cdir / "image.png")},
        "licence": licence,
    }


def _place_cutout(cutout_path: Path, canvas_size: tuple[int, int], target_box: tuple[int, int, int, int], *, pixel_grid: bool = False) -> np.ndarray:
    """Trim a cutout RGBA to its alpha bbox and place it cleanly with premultiplied hard-matte alpha inside `target_box`."""
    w, h = canvas_size
    with Image.open(cutout_path) as im:
        rgba = im.convert("RGBA")
    arr_src = np.asarray(rgba, dtype=np.uint8)
    # Include fine ink/frond strokes (alpha >= 64) before downsampling in premultiplied space so thin line-art fronds are preserved.
    keep_src = arr_src[..., 3] >= 64
    ys, xs = np.nonzero(keep_src)
    if len(xs):
        arr_src = arr_src[int(ys.min()):int(ys.max()) + 1, int(xs.min()):int(xs.max()) + 1]
    sh, sw = arr_src.shape[:2]
    tw = max(8, target_box[2] - target_box[0])
    th = max(8, target_box[3] - target_box[1])
    fit = min(tw / max(1, sw), th / max(1, sh))
    nw, nh = max(8, int(round(sw * fit))), max(8, int(round(sh * fit)))
    if pixel_grid or "pixel" in cutout_path.as_posix():
        nw = max(8, (nw // 4) * 4)
        nh = max(8, (nh // 4) * 4)
        scaled = np.array(Image.fromarray(arr_src, "RGBA").resize((nw, nh), Image.Resampling.NEAREST), dtype=np.uint8)
        hard_a = scaled[..., 3] >= 96
    else:
        af = (arr_src[..., 3:4].astype(np.float32) / 255.0)
        premult = np.concatenate([arr_src[..., :3].astype(np.float32) * af, arr_src[..., 3:4].astype(np.float32)], axis=-1)
        pm_resized = np.stack([
            np.asarray(Image.fromarray(np.clip(premult[..., c], 0, 255).astype(np.uint8), "L").resize((nw, nh), Image.Resampling.BILINEAR), dtype=np.float32)
            for c in range(4)
        ], axis=-1)
        a_res = np.clip(pm_resized[..., 3:4] / 255.0, 0.0, 1.0)
        rgb_unpm = np.where(a_res > 0.05, np.clip(pm_resized[..., :3] / np.maximum(a_res, 0.05), 0, 255), 0.0)
        # Close <= 2-px interior BiRefNet matting pinholes and enforce crisp 0/255 hard alpha so painted pixels match truth 100%.
        hard_a = ndimage.binary_closing(pm_resized[..., 3] >= 80.0, iterations=2)
        # Fill interior backgroundrgb inside closed pinholes from nearest neighbour so closed holes have natural local foliage/cloth colour.
        valid_px = pm_resized[..., 3] >= 48.0
        if (hard_a & ~valid_px).any() and valid_px.any():
            _, idx_nn = ndimage.distance_transform_edt(~valid_px, return_indices=True)
            rgb_unpm = rgb_unpm[idx_nn[0], idx_nn[1]]
        scaled = np.concatenate([np.rint(rgb_unpm).astype(np.uint8), (hard_a.astype(np.uint8) * 255)[..., None]], axis=-1)

    scaled[..., 3] = np.where(hard_a, 255, 0).astype(np.uint8)
    out = np.zeros((h, w, 4), dtype=np.uint8)
    ox = target_box[0] + (tw - nw) // 2
    oy = target_box[3] - nh
    if pixel_grid or "pixel" in cutout_path.as_posix():
        ox = (ox // 4) * 4
        oy = (oy // 4) * 4
    out[oy:oy + nh, ox:ox + nw] = scaled[: min(nh, h - oy), : min(nw, w - ox)]
    return out


def _build_real_cutout_composites(val_root: Path, set_dir: Path) -> list[dict]:
    """16 real cutout-on-scene composites across all 8 styles (2 per style)."""
    all_cases = harness.load_cases(val_root, sets={"chars", "pixelchars", "objects", "scenes"})
    chars_by_style: dict[str, list[dict]] = {}
    objs_by_style: dict[str, list[dict]] = {}
    scenes_by_style: dict[str, list[dict]] = {}
    for c in all_cases:
        if c["set"] in ("chars", "pixelchars") and c.get("cutout") and Path(c["cutout"]).is_file():
            chars_by_style.setdefault(c["style"], []).append(c)
        elif c["set"] == "objects" and c.get("cutout") and Path(c["cutout"]).is_file():
            objs_by_style.setdefault(c["style"], []).append(c)
        elif c["set"] == "scenes" and c.get("image") and Path(c["image"]).is_file():
            scenes_by_style.setdefault(c["style"], []).append(c)

    out_cases = []
    size = (512, 512)
    for s_idx, style in enumerate(STYLES):
        sc_list = scenes_by_style.get(style, [])
        ch_list = chars_by_style.get(style, [])
        ob_list = objs_by_style.get(style, [])
        if not (sc_list and ch_list and ob_list):
            continue
        for variant_idx in range(2):
            sc = sc_list[variant_idx % len(sc_list)]
            ch = ch_list[variant_idx % len(ch_list)]
            ob = ob_list[variant_idx % len(ob_list)]
            is_lantern = "lantern" in ob["id"]
            obj_name = "lantern" if is_lantern else "potted_plant"
            obj_prompt = "hanging lantern" if is_lantern else "potted fern plant"

            resample = Image.Resampling.NEAREST if style == "pixel_art" else Image.Resampling.LANCZOS
            with Image.open(sc["image"]) as sim:
                bg_rgba = np.asarray(sim.convert("RGBA").resize(size, resample), dtype=np.uint8)

            # Place character on center-left, object overlapping front-right of character!
            char_layer = _place_cutout(Path(ch["cutout"]), size, (72, 76, 336, 488))
            obj_layer = _place_cutout(Path(ob["cutout"]), size, (218, 224, 434, 492))

            # Small foreground badge/star (< 0.45% of 512x512 = < 1,180 px; radius ~15 px -> ~700 px = 0.27%!).
            star_mask = _draw_mask(
                size,
                lambda d, ss: d.polygon(
                    [
                        (
                            (258 + (16 if k % 2 == 0 else 7) * math.cos(math.radians(-90 + k * 36))) * ss,
                            (268 + (16 if k % 2 == 0 else 7) * math.sin(math.radians(-90 + k * 36))) * ss,
                        )
                        for k in range(10)
                    ],
                    fill=255,
                ),
                aa=(style != "pixel_art"),
            )
            star_rgba = _style_render_layer(star_mask, (242, 198, 44), style, seed=900 + s_idx * 10 + variant_idx)

            cid = f"real_comp_{style}_{variant_idx + 1}"
            cdir = set_dir / "cases" / cid
            layers = [
                {
                    "id": "person",
                    "prompt": "standing character figure",
                    "phrases": ["person", "character", "human figure"],
                    "rgba": char_layer,
                    "tags": ["occluded_part"],
                },
                {
                    "id": obj_name,
                    "prompt": obj_prompt,
                    "phrases": [obj_prompt, "brass lantern" if is_lantern else "potted plant", "fern" if not is_lantern else "lantern"],
                    "rgba": obj_layer,
                    "tags": ["occluded_part"] if not is_lantern else ["occluded_part"],
                },
                {
                    "id": "gold_star",
                    "prompt": "small yellow star emblem",
                    "phrases": ["yellow star", "gold star", "small star"],
                    "rgba": star_rgba,
                    "tags": ["small_part"],
                },
            ]
            lic = f"Composite of local validation cases: {sc['id']} ({sc.get('licence')}); {ch['id']} ({ch.get('licence')}); {ob['id']} ({ob.get('licence')})"
            out_cases.append(
                _assemble_layered_case(
                    cdir,
                    cid,
                    style,
                    "scene",
                    bg_rgba,
                    layers,
                    absent_prompts=["submarine", "grand piano"],
                    extra_tags=["real_cutout_composite", "small_part", "occluded_part"],
                    source_meta={
                        "kind": "composite",
                        "inputs": [sc["id"], ch["id"], ob["id"]],
                        "sha256": "pending",
                    },
                    licence=lic,
                )
            )
            out_cases[-1]["source"]["sha256"] = _sha(cdir / "image.png")
    return out_cases


def _build_object_composites(set_dir: Path) -> list[dict]:
    """24 multi-part object cases (3 object archetypes x 8 styles)."""
    out = []
    size = (384, 384)
    w, h = size
    for s_idx, style in enumerate(STYLES):
        aa = style != "pixel_art"
        bg_col = (248, 246, 240, 255) if style == "line_art" else (232, 234, 238, 255)
        transparent = (s_idx % 2 == 1) and style != "line_art"
        canvas = np.zeros((h, w, 4), dtype=np.uint8) if transparent else np.full((h, w, 4), bg_col, dtype=np.uint8)

        # 1. Table Lamp: base + thin vertical stand + overlapping lampshade + small (<0.3%) red switch button
        m_base = _draw_mask(size, lambda d, ss: d.ellipse((128 * ss, 304 * ss, 256 * ss, 352 * ss), fill=255), aa=aa)
        m_stand = _draw_mask(size, lambda d, ss: d.rectangle((187 * ss, 138 * ss, 197 * ss, 322 * ss), fill=255), aa=aa)
        m_shade = _draw_mask(
            size,
            lambda d, ss: d.polygon([(134 * ss, 62 * ss), (250 * ss, 62 * ss), (288 * ss, 168 * ss), (96 * ss, 168 * ss)], fill=255),
            aa=aa,
        )
        m_btn = _draw_mask(size, lambda d, ss: d.ellipse((212 * ss, 318 * ss, 230 * ss, 336 * ss), fill=255), aa=aa)

        cid1 = f"obj_lamp_{style}"
        out.append(
            _assemble_layered_case(
                set_dir / "cases" / cid1,
                cid1,
                style,
                "object",
                canvas,
                [
                    {
                        "id": "lamp_base",
                        "prompt": "round lamp base",
                        "phrases": ["lamp base", "round base", "bottom base"],
                        "rgba": _style_render_layer(m_base, (72, 86, 108), style, 100 + s_idx),
                        "tags": ["occluded_part"],
                    },
                    {
                        "id": "lamp_stand",
                        "prompt": "thin vertical lamp pole",
                        "phrases": ["lamp pole", "lamp stem", "vertical rod", "thin stand"],
                        "rgba": _style_render_layer(m_stand, (186, 154, 72), style, 120 + s_idx),
                        "tags": ["thin_part", "occluded_part"],
                    },
                    {
                        "id": "lampshade",
                        "prompt": "lampshade",
                        "phrases": ["lampshade", "lamp shade", "top shade"],
                        "rgba": _style_render_layer(m_shade, (226, 174, 84), style, 140 + s_idx),
                        "tags": [],
                    },
                    {
                        "id": "power_button",
                        "prompt": "small red button",
                        "phrases": ["small red button", "red switch", "round button"],
                        "rgba": _style_render_layer(m_btn, (216, 48, 48), style, 160 + s_idx),
                        "tags": ["small_part"],
                    },
                ],
                absent_prompts=["keyboard", "coffee mug"],
                extra_tags=["small_part", "thin_part", "occluded_part", *(["outline_only"] if style == "line_art" else [])],
                transparent_canvas=transparent,
            )
        )

        # 2. Acoustic Guitar: wooden body + dark sound hole + thin neck + small bridge
        def _draw_body(d, ss):
            d.ellipse((116 * ss, 168 * ss, 268 * ss, 264 * ss), fill=255)
            d.ellipse((98 * ss, 232 * ss, 286 * ss, 356 * ss), fill=255)

        m_gbody = _draw_mask(size, _draw_body, aa=aa)
        m_ghole = _draw_mask(size, lambda d, ss: d.ellipse((168 * ss, 212 * ss, 216 * ss, 260 * ss), fill=255), aa=aa)
        m_gneck = _draw_mask(size, lambda d, ss: d.rectangle((181 * ss, 28 * ss, 203 * ss, 226 * ss), fill=255), aa=aa)
        m_gbridge = _draw_mask(size, lambda d, ss: d.rectangle((164 * ss, 296 * ss, 220 * ss, 309 * ss), fill=255), aa=aa)

        cid2 = f"obj_guitar_{style}"
        out.append(
            _assemble_layered_case(
                set_dir / "cases" / cid2,
                cid2,
                style,
                "object",
                canvas,
                [
                    {
                        "id": "guitar_body",
                        "prompt": "wooden guitar body",
                        "phrases": ["guitar body", "wooden body"],
                        "rgba": _style_render_layer(m_gbody, (186, 112, 54), style, 200 + s_idx),
                        "tags": ["occluded_part"],
                    },
                    {
                        "id": "sound_hole",
                        "prompt": "dark circular hole",
                        "phrases": ["dark circle", "sound hole", "round hole"],
                        "rgba": _style_render_layer(m_ghole, (32, 26, 24), style, 220 + s_idx),
                        "tags": [],
                    },
                    {
                        "id": "guitar_neck",
                        "prompt": "long guitar neck",
                        "phrases": ["guitar neck", "fretboard", "long neck"],
                        "rgba": _style_render_layer(m_gneck, (76, 52, 38), style, 240 + s_idx),
                        "tags": ["thin_part"],
                    },
                    {
                        "id": "guitar_bridge",
                        "prompt": "small dark bridge bar",
                        "phrases": ["guitar bridge", "horizontal bar", "bridge"],
                        "rgba": _style_render_layer(m_gbridge, (52, 38, 32), style, 260 + s_idx),
                        "tags": ["small_part"],
                    },
                ],
                absent_prompts=["drumstick", "helmet"],
                extra_tags=["small_part", "thin_part", "occluded_part", *(["outline_only"] if style == "line_art" else [])],
                transparent_canvas=transparent,
            )
        )

        # 3. Same-colour neighbour Tea Set: porcelain saucer + SAME-COLOUR porcelain cup + thin silver spoon
        same_rgb = (214, 224, 232)
        m_saucer = _draw_mask(size, lambda d, ss: d.ellipse((68 * ss, 236 * ss, 316 * ss, 328 * ss), fill=255), aa=aa)
        def _draw_cup(d, ss):
            d.polygon([(124 * ss, 136 * ss), (252 * ss, 136 * ss), (232 * ss, 268 * ss), (144 * ss, 268 * ss)], fill=255)
            d.arc((228 * ss, 154 * ss, 286 * ss, 232 * ss), start=-80, end=85, fill=255, width=max(1, 12 * ss))
        m_cup = _draw_mask(size, _draw_cup, aa=aa)
        m_spoon = _draw_mask(
            size,
            lambda d, ss: (
                d.line([(84 * ss, 294 * ss), (288 * ss, 282 * ss)], fill=255, width=max(1, 7 * ss)),
                d.ellipse((270 * ss, 270 * ss, 308 * ss, 294 * ss), fill=255),
            ),
            aa=aa,
        )

        cid3 = f"obj_teaset_samecolour_{style}"
        out.append(
            _assemble_layered_case(
                set_dir / "cases" / cid3,
                cid3,
                style,
                "object",
                np.full((h, w, 4), (78, 66, 58, 255) if style != "line_art" else bg_col, dtype=np.uint8),
                [
                    {
                        "id": "saucer",
                        "prompt": "oval saucer plate",
                        "phrases": ["saucer", "plate", "bottom dish"],
                        "rgba": _style_render_layer(m_saucer, same_rgb, style, 300 + s_idx),
                        "tags": ["same_colour_neighbour", "occluded_part"],
                    },
                    {
                        "id": "teacup",
                        "prompt": "teacup",
                        "phrases": ["teacup", "cup", "mug"],
                        "rgba": _style_render_layer(m_cup, same_rgb, style, 320 + s_idx),
                        "tags": ["same_colour_neighbour"],
                    },
                    {
                        "id": "spoon",
                        "prompt": "thin metal spoon",
                        "phrases": ["spoon", "silver spoon"],
                        "rgba": _style_render_layer(m_spoon, (186, 192, 202), style, 340 + s_idx),
                        "tags": ["thin_part"],
                    },
                ],
                absent_prompts=["fork", "teapot"],
                extra_tags=["same_colour_neighbour", "thin_part", "occluded_part", *(["outline_only"] if style == "line_art" else [])],
                transparent_canvas=False,
            )
        )
    return out


def _build_scene_composites(set_dir: Path) -> list[dict]:
    """24 multi-region scene cases (3 scene archetypes x 8 styles)."""
    out = []
    size = (448, 336)
    w, h = size
    for s_idx, style in enumerate(STYLES):
        aa = style != "pixel_art"
        canvas = np.full((h, w, 4), (248, 246, 240, 255), dtype=np.uint8)

        # 1. Village Scene: sky + small sun (<0.4%) + ground + building + small window (<0.45%) + occluding tree
        m_sky = _draw_mask(size, lambda d, ss: d.rectangle((0, 0, w * ss, 224 * ss), fill=255), aa=False)
        m_sun = _draw_mask(size, lambda d, ss: d.ellipse((64 * ss, 34 * ss, 88 * ss, 58 * ss), fill=255), aa=aa)
        m_ground = _draw_mask(size, lambda d, ss: d.rectangle((0, 212 * ss, w * ss, h * ss), fill=255), aa=False)
        def _draw_house(d, ss):
            d.rectangle((146 * ss, 134 * ss, 304 * ss, 252 * ss), fill=255)
            d.polygon([(132 * ss, 136 * ss), (225 * ss, 74 * ss), (318 * ss, 136 * ss)], fill=255)
        m_house = _draw_mask(size, _draw_house, aa=aa)
        m_win = _draw_mask(size, lambda d, ss: d.rectangle((184 * ss, 158 * ss, 206 * ss, 182 * ss), fill=255), aa=aa)
        def _draw_tree(d, ss):
            d.rectangle((298 * ss, 174 * ss, 322 * ss, 268 * ss), fill=255)
            d.ellipse((256 * ss, 92 * ss, 368 * ss, 198 * ss), fill=255)
        m_tree = _draw_mask(size, _draw_tree, aa=aa)

        cid1 = f"scene_village_{style}"
        out.append(
            _assemble_layered_case(
                set_dir / "cases" / cid1,
                cid1,
                style,
                "scene",
                canvas,
                [
                    {"id": "sky", "prompt": "sky", "phrases": ["sky", "upper background"], "rgba": _style_render_layer(m_sky, (132, 186, 236), style, 400 + s_idx, backdrop=True), "is_backdrop": True, "tags": ["occluded_part"]},
                    {"id": "sun", "prompt": "bright sun circle", "phrases": ["sun", "yellow sun", "circle in sky"], "rgba": _style_render_layer(m_sun, (252, 224, 82), style, 410 + s_idx), "tags": ["small_part"]},
                    {"id": "ground", "prompt": "grass ground", "phrases": ["ground", "grass", "lawn", "lower ground", "lower background"], "rgba": _style_render_layer(m_ground, (96, 156, 78), style, 420 + s_idx, backdrop=True), "is_backdrop": True, "tags": ["occluded_part"]},
                    {"id": "building", "prompt": "house building", "phrases": ["house", "building", "cottage"], "rgba": _style_render_layer(m_house, (214, 178, 142), style, 430 + s_idx), "tags": ["occluded_part"]},
                    {"id": "window", "prompt": "small square window", "phrases": ["window", "house window"], "rgba": _style_render_layer(m_win, (64, 118, 168), style, 440 + s_idx), "tags": ["small_part"]},
                    {"id": "tree", "prompt": "tree", "phrases": ["tree", "green tree"], "rgba": _style_render_layer(m_tree, (58, 128, 62), style, 450 + s_idx), "tags": []},
                ],
                absent_prompts=["airplane", "automobile"],
                extra_tags=["small_part", "occluded_part", *(["outline_only"] if style == "line_art" else [])],
            )
        )

        # 2. Harbour Bridge Scene: sky + water + arched bridge + thin streetlamp pole
        m_wsky = _draw_mask(size, lambda d, ss: d.rectangle((0, 0, w * ss, 198 * ss), fill=255), aa=False)
        m_water = _draw_mask(size, lambda d, ss: d.rectangle((0, 192 * ss, w * ss, h * ss), fill=255), aa=False)
        def _draw_bridge(d, ss):
            d.rectangle((0, 168 * ss, w * ss, 232 * ss), fill=255)
            for bx in range(20, w - 16, 44):
                d.rectangle((bx * ss, 156 * ss, (bx + 12) * ss, 170 * ss), fill=255)
            d.ellipse((110 * ss, 196 * ss, 338 * ss, 286 * ss), fill=0)
        m_bridge = _draw_mask(size, _draw_bridge, aa=aa)
        def _draw_post(d, ss):
            d.rectangle((102 * ss, 66 * ss, 110 * ss, 198 * ss), fill=255)
            d.rectangle((96 * ss, 192 * ss, 116 * ss, 200 * ss), fill=255)
            d.ellipse((94 * ss, 52 * ss, 118 * ss, 72 * ss), fill=255)
        m_post = _draw_mask(size, _draw_post, aa=aa)

        cid2 = f"scene_harbour_{style}"
        out.append(
            _assemble_layered_case(
                set_dir / "cases" / cid2,
                cid2,
                style,
                "scene",
                canvas,
                [
                    {"id": "sky", "prompt": "sky", "phrases": ["sky", "upper background"], "rgba": _style_render_layer(m_wsky, (158, 196, 232), style, 500 + s_idx, backdrop=True), "is_backdrop": True, "tags": ["occluded_part"]},
                    {"id": "water", "prompt": "river water", "phrases": ["water", "river", "sea", "lower water", "lower background"], "rgba": _style_render_layer(m_water, (52, 116, 168), style, 510 + s_idx, backdrop=True), "is_backdrop": True, "tags": ["occluded_part"]},
                    {"id": "bridge", "prompt": "arched bridge", "phrases": ["bridge", "stone bridge"], "rgba": _style_render_layer(m_bridge, (152, 142, 132), style, 520 + s_idx), "tags": []},
                    {"id": "lamp_post", "prompt": "thin streetlamp pole", "phrases": ["streetlamp", "lamp post", "thin pole"], "rgba": _style_render_layer(m_post, (44, 48, 54), style, 530 + s_idx), "tags": ["thin_part"]},
                ],
                absent_prompts=["train", "mountain"],
                extra_tags=["thin_part", "occluded_part", *(["outline_only"] if style == "line_art" else [])],
            )
        )

        # 3. Same-colour Fortress Scene: sky + ground + battlemented stone wall + SAME-COLOUR stone watchtower + small red flag
        stone_rgb = (156, 152, 146)
        m_fsky = _draw_mask(size, lambda d, ss: d.rectangle((0, 0, w * ss, 236 * ss), fill=255), aa=False)
        m_fground = _draw_mask(size, lambda d, ss: d.rectangle((0, 230 * ss, w * ss, h * ss), fill=255), aa=False)
        def _draw_wall(d, ss):
            d.rectangle((36 * ss, 156 * ss, 412 * ss, 252 * ss), fill=255)
            for mx in range(42, 402, 32):
                d.rectangle((mx * ss, 142 * ss, (mx + 18) * ss, 158 * ss), fill=255)
        m_wall = _draw_mask(size, _draw_wall, aa=aa)
        def _draw_tower(d, ss):
            d.rectangle((184 * ss, 86 * ss, 264 * ss, 268 * ss), fill=255)
            d.polygon([(174 * ss, 88 * ss), (224 * ss, 44 * ss), (274 * ss, 88 * ss)], fill=255)
        m_tower = _draw_mask(size, _draw_tower, aa=aa)
        m_flag = _draw_mask(
            size,
            lambda d, ss: (
                d.rectangle((222 * ss, 18 * ss, 226 * ss, 46 * ss), fill=255),
                d.polygon([(226 * ss, 18 * ss), (254 * ss, 26 * ss), (226 * ss, 34 * ss)], fill=255),
            ),
            aa=aa,
        )

        cid3 = f"scene_fortress_samecolour_{style}"
        out.append(
            _assemble_layered_case(
                set_dir / "cases" / cid3,
                cid3,
                style,
                "scene",
                canvas,
                [
                    {"id": "sky", "prompt": "sky", "phrases": ["sky", "upper background"], "rgba": _style_render_layer(m_fsky, (144, 182, 224), style, 600 + s_idx, backdrop=True), "is_backdrop": True, "tags": ["occluded_part"]},
                    {"id": "ground", "prompt": "ground", "phrases": ["ground", "earth", "grass", "lower ground", "lower background"], "rgba": _style_render_layer(m_fground, (112, 138, 82), style, 610 + s_idx, backdrop=True), "is_backdrop": True, "tags": ["occluded_part"]},
                    {"id": "stone_wall", "prompt": "horizontal wall", "phrases": ["stone wall", "fortress wall", "wall"], "rgba": _style_render_layer(m_wall, stone_rgb, style, 620 + s_idx), "tags": ["same_colour_neighbour", "occluded_part"]},
                    {"id": "watchtower", "prompt": "central tower", "phrases": ["tower", "watchtower", "castle tower"], "rgba": _style_render_layer(m_tower, stone_rgb, style, 630 + s_idx), "tags": ["same_colour_neighbour"]},
                    {"id": "red_flag", "prompt": "small red flag", "phrases": ["red flag", "small flag", "pennant"], "rgba": _style_render_layer(m_flag, (214, 42, 46), style, 640 + s_idx), "tags": ["small_part", "thin_part"]},
                ],
                absent_prompts=["sailboat", "tractor"],
                extra_tags=["same_colour_neighbour", "small_part", "thin_part", "occluded_part", *(["outline_only"] if style == "line_art" else [])],
            )
        )
    return out


def _build_character_composites(set_dir: Path) -> list[dict]:
    """16 exact layered generic character cases (2 generic archetypes x 8 styles)."""
    out = []
    size = (384, 480)
    w, h = size
    for s_idx, style in enumerate(STYLES):
        aa = style != "pixel_art"
        bg_col = (248, 246, 240, 255) if style == "line_art" else (236, 238, 242, 255)
        transparent = (s_idx % 2 == 0) and style != "line_art"
        canvas = np.zeros((h, w, 4), dtype=np.uint8) if transparent else np.full((h, w, 4), bg_col, dtype=np.uint8)

        # 1. Traveller character: hair + head + trousers + tunic + boots + belt + small buckle (<0.25%) + thin staff + hat
        m_hair = _draw_mask(size, lambda d, ss: d.ellipse((142 * ss, 56 * ss, 242 * ss, 152 * ss), fill=255), aa=aa)
        m_body = _draw_mask(size, lambda d, ss: d.ellipse((158 * ss, 68 * ss, 226 * ss, 138 * ss), fill=255), aa=aa)
        m_legs = _draw_mask(
            size,
            lambda d, ss: (
                d.rectangle((158 * ss, 304 * ss, 186 * ss, 396 * ss), fill=255),
                d.rectangle((198 * ss, 304 * ss, 226 * ss, 396 * ss), fill=255),
            ),
            aa=aa,
        )
        m_tunic = _draw_mask(
            size,
            lambda d, ss: d.polygon([(138 * ss, 142 * ss), (246 * ss, 142 * ss), (258 * ss, 314 * ss), (126 * ss, 314 * ss)], fill=255),
            aa=aa,
        )
        m_boots = _draw_mask(
            size,
            lambda d, ss: (
                d.rectangle((152 * ss, 386 * ss, 188 * ss, 452 * ss), fill=255),
                d.rectangle((196 * ss, 386 * ss, 232 * ss, 452 * ss), fill=255),
            ),
            aa=aa,
        )
        m_belt = _draw_mask(size, lambda d, ss: d.rectangle((134 * ss, 228 * ss, 250 * ss, 246 * ss), fill=255), aa=aa)
        m_buckle = _draw_mask(size, lambda d, ss: d.rectangle((182 * ss, 225 * ss, 202 * ss, 249 * ss), fill=255), aa=aa)
        m_hat = _draw_mask(
            size,
            lambda d, ss: (
                d.ellipse((118 * ss, 62 * ss, 266 * ss, 86 * ss), fill=255),
                d.polygon([(148 * ss, 70 * ss), (192 * ss, 18 * ss), (236 * ss, 70 * ss)], fill=255),
            ),
            aa=aa,
        )
        m_staff = _draw_mask(
            size,
            lambda d, ss: d.line([(286 * ss, 44 * ss), (262 * ss, 452 * ss)], fill=255, width=max(1, 9 * ss)),
            aa=aa,
        )

        cid1 = f"char_traveller_{style}"
        out.append(
            _assemble_layered_case(
                set_dir / "cases" / cid1,
                cid1,
                style,
                "character",
                canvas,
                [
                    {"id": "hair", "prompt": "hair", "phrases": ["hair", "long hair"] if style == "line_art" else ["hair", "brown hair"], "rgba": _style_render_layer(m_hair, (112, 72, 46), style, 700 + s_idx), "tags": ["occluded_part"]},
                    {"id": "head", "prompt": "head and face", "phrases": ["face", "head"], "rgba": _style_render_layer(m_body, (232, 192, 162), style, 710 + s_idx), "tags": ["occluded_part"]},
                    {"id": "trousers", "prompt": "trousers", "phrases": ["trousers", "pants", "legs"], "rgba": _style_render_layer(m_legs, (124, 114, 98), style, 715 + s_idx), "tags": ["occluded_part"]},
                    {"id": "tunic", "prompt": "tunic coat", "phrases": ["tunic", "coat", "shirt"] if style == "line_art" else ["tunic", "coat", "shirt", "green tunic"], "rgba": _style_render_layer(m_tunic, (64, 126, 84), style, 720 + s_idx), "tags": ["occluded_part"]},
                    {"id": "boots", "prompt": "dark boots", "phrases": ["boots", "shoes"], "rgba": _style_render_layer(m_boots, (68, 48, 38), style, 730 + s_idx), "tags": []},
                    {"id": "belt", "prompt": "waist belt", "phrases": ["belt", "leather belt"], "rgba": _style_render_layer(m_belt, (86, 56, 36), style, 740 + s_idx), "tags": ["thin_part", "occluded_part"]},
                    {"id": "buckle", "prompt": "small gold belt buckle", "phrases": ["belt buckle", "gold buckle", "small square buckle"], "rgba": _style_render_layer(m_buckle, (238, 196, 58), style, 750 + s_idx), "tags": ["small_part"]},
                    {"id": "hat", "prompt": "pointed hat", "phrases": ["hat", "wide hat"], "rgba": _style_render_layer(m_hat, (74, 88, 128), style, 760 + s_idx), "tags": []},
                    {"id": "staff", "prompt": "long wooden walking staff", "phrases": ["walking staff", "wooden staff", "long pole"], "rgba": _style_render_layer(m_staff, (146, 102, 58), style, 770 + s_idx), "tags": ["thin_part"]},
                ],
                absent_prompts=["wings", "backpack"],
                extra_tags=["small_part", "thin_part", "occluded_part", *(["outline_only"] if style == "line_art" else [])],
                transparent_canvas=transparent,
            )
        )

        # 2. Same-colour Suit Character: dark-slate trousers + SAME-COLOUR dark-slate jacket + thin red tie + small brooch
        suit_rgb = (56, 68, 88)
        m_head = _draw_mask(size, lambda d, ss: d.ellipse((158 * ss, 62 * ss, 226 * ss, 136 * ss), fill=255), aa=aa)
        m_shorthair = _draw_mask(
            size,
            lambda d, ss: d.pieslice((152 * ss, 48 * ss, 232 * ss, 116 * ss), start=170, end=10, fill=255),
            aa=aa,
        )
        m_trousers = _draw_mask(
            size,
            lambda d, ss: (
                d.rectangle((148 * ss, 252 * ss, 188 * ss, 438 * ss), fill=255),
                d.rectangle((196 * ss, 252 * ss, 236 * ss, 438 * ss), fill=255),
            ),
            aa=aa,
        )
        m_jacket = _draw_mask(
            size,
            lambda d, ss: d.polygon([(128 * ss, 138 * ss), (256 * ss, 138 * ss), (248 * ss, 286 * ss), (136 * ss, 286 * ss)], fill=255),
            aa=aa,
        )
        m_tie = _draw_mask(
            size,
            lambda d, ss: d.polygon([(187 * ss, 140 * ss), (197 * ss, 140 * ss), (201 * ss, 236 * ss), (192 * ss, 250 * ss), (183 * ss, 236 * ss)], fill=255),
            aa=aa,
        )
        m_pin = _draw_mask(size, lambda d, ss: d.ellipse((214 * ss, 166 * ss, 228 * ss, 180 * ss), fill=255), aa=aa)

        cid2 = f"char_suit_samecolour_{style}"
        out.append(
            _assemble_layered_case(
                set_dir / "cases" / cid2,
                cid2,
                style,
                "character",
                canvas,
                [
                    {"id": "head", "prompt": "head and face", "phrases": ["face", "head"], "rgba": _style_render_layer(m_head, (226, 186, 158), style, 800 + s_idx), "tags": ["occluded_part"]},
                    {"id": "hair", "prompt": "short dark hair", "phrases": ["hair", "short hair"], "rgba": _style_render_layer(m_shorthair, (38, 34, 36), style, 810 + s_idx), "tags": []},
                    {"id": "trousers", "prompt": "trousers", "phrases": ["trousers", "pants", "legs"], "rgba": _style_render_layer(m_trousers, suit_rgb, style, 820 + s_idx), "tags": ["same_colour_neighbour", "occluded_part"]},
                    {"id": "jacket", "prompt": "suit jacket", "phrases": ["jacket", "blazer", "coat", "shirt"], "rgba": _style_render_layer(m_jacket, suit_rgb, style, 830 + s_idx), "tags": ["same_colour_neighbour", "occluded_part"]},
                    {"id": "necktie", "prompt": "red necktie", "phrases": ["necktie", "red tie", "tie"], "rgba": _style_render_layer(m_tie, (198, 42, 48), style, 840 + s_idx), "tags": ["thin_part"]},
                    {"id": "lapel_pin", "prompt": "small gold pin", "phrases": ["gold pin", "small circle brooch", "button"], "rgba": _style_render_layer(m_pin, (244, 204, 66), style, 850 + s_idx), "tags": ["small_part"]},
                ],
                absent_prompts=["umbrella", "sword"],
                extra_tags=["same_colour_neighbour", "small_part", "thin_part", "occluded_part", *(["outline_only"] if style == "line_art" else [])],
                transparent_canvas=transparent,
            )
        )
    return out


def _build_soft_edge_composites(set_dir: Path) -> list[dict]:
    """8 soft-alpha translucent & feathered edge cases across all 8 styles for `mask_mode='soft'`."""
    out = []
    size = (320, 320)
    w, h = size
    for s_idx, style in enumerate(STYLES):
        m_orb_hard = _draw_mask(size, lambda d, ss: d.ellipse((84 * ss, 84 * ss, 236 * ss, 236 * ss), fill=255), aa=True)
        m_orb_soft = np.asarray(Image.fromarray(m_orb_hard, "L").filter(ImageFilter.GaussianBlur(radius=5.0)), dtype=np.uint8)
        m_core = _draw_mask(size, lambda d, ss: d.ellipse((134 * ss, 134 * ss, 186 * ss, 186 * ss), fill=255), aa=True)
        m_core_soft = np.asarray(Image.fromarray(m_core, "L").filter(ImageFilter.GaussianBlur(radius=2.0)), dtype=np.uint8)

        orb_rgba = _style_render_layer(m_orb_soft, (88, 178, 236), "semi_real" if style == "line_art" else style, 950 + s_idx)
        orb_rgba[..., 3] = m_orb_soft
        core_rgba = _style_render_layer(m_core_soft, (248, 212, 78), "semi_real" if style == "line_art" else style, 970 + s_idx)
        core_rgba[..., 3] = m_core_soft

        cid = f"soft_orb_{style}"
        out.append(
            _assemble_layered_case(
                set_dir / "cases" / cid,
                cid,
                style,
                "object",
                np.zeros((h, w, 4), dtype=np.uint8),
                [
                    {"id": "outer_orb", "prompt": "blue glowing circle", "phrases": ["blue circle", "round orb"], "rgba": orb_rgba, "tags": ["soft_edge", "occluded_part"]},
                    {"id": "inner_core", "prompt": "yellow center circle", "phrases": ["yellow circle", "bright center"], "rgba": core_rgba, "tags": ["soft_edge"]},
                ],
                absent_prompts=["triangle"],
                extra_tags=["soft_edge", "occluded_part"],
                transparent_canvas=True,
                soft_truth=True,
            )
        )
    return out


def build_all(val_root: Path | None = None) -> Path:
    root = Path(val_root) if val_root else harness.validation_root()
    set_dir = root / "segment_composites"
    set_dir.mkdir(parents=True, exist_ok=True)

    cases = []
    cases.extend(_build_real_cutout_composites(root, set_dir))
    cases.extend(_build_object_composites(set_dir))
    cases.extend(_build_scene_composites(set_dir))
    cases.extend(_build_character_composites(set_dir))
    cases.extend(_build_soft_edge_composites(set_dir))

    manifest = {
        "schema": harness.SCHEMA,
        "set": "segment_composites",
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "builder": "eval/artpipe/blocks/segment/build_cases.py",
        "cases": cases,
    }
    out_path = set_dir / "manifest.json"
    out_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return out_path


if __name__ == "__main__":
    p = build_all()
    doc = json.loads(p.read_text())
    print(json.dumps({"ok": True, "manifest": str(p), "cases": len(doc["cases"])}))
