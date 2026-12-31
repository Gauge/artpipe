"""Model settings tuning signals and fine-detail/hair texture measurements.

Provides three machine-readable tuning diagnostics for `./art models --tasks` and the dev sweep bench (`tools/dev/art-dev sweep`):
  1. `convergence`: pixel & perceptual Lab ΔE between `1x` and `2x` steps on identical pinned seeds
     (large delta flags under-stepped distillation or scheduler settings).
  2. `seed_spread`: pass-rate variance and score spread across >=4 pinned seeds per setting.
  3. `canary`: single-image render check on the model's published example prompt to catch a broken
     setup (wrong VAE latent grid/chroma explosion, broken scheduler noise/blur, or fp8/bf16 NaN collapse).

Also measures hair and fine-pattern texture fidelity (`measure_hair_texture`) against a character
brief's `style:hair` reference crop so blotchy or over-fried speed-LoRA outputs are caught on pixels.

Top-level imports stay strictly stdlib-only.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import statistics


from model_records import shipped

PUBLISHED_CANARIES = {r["id"]: r["prompt"]["canary"] for r in shipped().values()
                      if "canary" in r.get("prompt", {})}


def _rgb_to_lab(rgb_u8):
    import numpy as np

    arr = rgb_u8.astype(np.float32) / 255.0
    lin = np.where(arr <= 0.04045, arr / 12.92, ((arr + 0.055) / 1.055) ** 2.4)
    x = lin[..., 0] * 0.4124564 + lin[..., 1] * 0.3575761 + lin[..., 2] * 0.1804375
    y = lin[..., 0] * 0.2126729 + lin[..., 1] * 0.7151522 + lin[..., 2] * 0.0721750
    z = lin[..., 0] * 0.0193339 + lin[..., 1] * 0.1191920 + lin[..., 2] * 0.9503041
    xr, yr, zr = x / 0.95047, y / 1.00000, z / 1.08883
    eps, kappa = 216.0 / 24389.0, 24389.0 / 27.0
    fx = np.where(xr > eps, np.cbrt(xr), (kappa * xr + 16.0) / 116.0)
    fy = np.where(yr > eps, np.cbrt(yr), (kappa * yr + 16.0) / 116.0)
    fz = np.where(zr > eps, np.cbrt(zr), (kappa * zr + 16.0) / 116.0)
    return np.stack([116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)], axis=-1)


def _hex_to_lab(hex_str: str):
    import numpy as np

    h = hex_str.lstrip("#")
    rgb = np.array([[[int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)]]], dtype=np.uint8)
    return _rgb_to_lab(rgb)[0, 0]


def _foreground_mask(rgba):
    import numpy as np

    if rgba.shape[-1] == 4 and (rgba[..., 3] < 250).sum() > rgba.shape[0] * rgba.shape[1] * 0.05:
        return rgba[..., 3] >= 128
    rgb = rgba[..., :3]
    corners = np.concatenate([
        rgb[:8, :8].reshape(-1, 3),
        rgb[:8, -8:].reshape(-1, 3),
        rgb[-8:, :8].reshape(-1, 3),
        rgb[-8:, -8:].reshape(-1, 3),
    ], axis=0)
    bg = np.median(corners, axis=0)
    return np.abs(rgb.astype(np.float32) - bg).max(axis=-1) > 14.0


def _resolve_brief_hair_targets(brief_dir: str | Path) -> tuple[Path | None, str | None]:
    bpath = Path(brief_dir)
    bjson = bpath / "brief.json" if bpath.is_dir() else bpath
    broot = bjson.parent
    if not bjson.is_file():
        return None, None
    doc = json.loads(bjson.read_text(encoding="utf-8"))
    hair_hex = (((doc.get("merged") or {}).get("palette") or {}).get("hair") or {}).get("hex")
    crop_path = None
    for tval in (doc.get("targets") or {}).values():
        files = (tval or {}).get("files") or {}
        if "style:hair" in files:
            cand = broot / files["style:hair"]
            if cand.is_file():
                crop_path = cand
                break
    return crop_path, hair_hex


def _hair_region_stats(rgb_u8, mask_bool, fg_bool=None) -> dict | None:
    """Compute fine-strand energy, blotch flatness share, directional strand coherence, and sharpness."""
    import cv2
    import numpy as np
    import refbrief_image as ri

    m_u8 = mask_bool.astype(np.uint8)
    # Close interior mottling/highlight holes inside hair locks before eroding outer silhouette edges.
    closed = cv2.morphologyEx(m_u8, cv2.MORPH_CLOSE, np.ones((13, 13), np.uint8)) > 0
    if fg_bool is not None:
        closed = closed & fg_bool
    eroded = cv2.erode(closed.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    if eroded.sum() < 120:
        eroded = closed
    if eroded.sum() < 50:
        return None

    lab = _rgb_to_lab(rgb_u8)
    luma = lab[..., 0].astype(np.float32)

    g_fine = cv2.GaussianBlur(luma, (0, 0), 0.85) - cv2.GaussianBlur(luma, (0, 0), 2.4)
    g_blotch = cv2.GaussianBlur(luma, (0, 0), 2.6) - cv2.GaussianBlur(luma, (0, 0), 8.5)
    fine_std = float(np.std(g_fine[eroded]))
    blotch_std = float(np.std(g_blotch[eroded]))
    fine_to_blotch = fine_std / max(0.30, blotch_std)

    # Local 7x7 fine-detail variance: blotchy/posterized hair has large dead-flat clumps (local_fine_std < 0.35)
    local_sq = cv2.GaussianBlur(g_fine * g_fine, (7, 7), 1.5)
    local_fine_std = np.sqrt(np.maximum(0.0, local_sq))
    flat_blotch_share = float((local_fine_std[eroded] < 0.35).mean())

    # Structure-tensor directional strand coherence over 9x9 neighbourhoods
    gx = cv2.Sobel(luma, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(luma, cv2.CV_32F, 0, 1, ksize=3)
    jxx = cv2.GaussianBlur(gx * gx, (9, 9), 2.0)
    jyy = cv2.GaussianBlur(gy * gy, (9, 9), 2.0)
    jxy = cv2.GaussianBlur(gx * gy, (9, 9), 2.0)
    trace = jxx + jyy
    coherence_map = np.hypot(jxx - jyy, 2.0 * jxy) / (trace + 1e-3)
    active = eroded & (trace > float(np.percentile(trace[eroded], 35)))
    coherence = float(np.mean(coherence_map[active if active.sum() >= 30 else eroded]))

    ys, xs = np.where(eroded)
    crop_rgb = rgb_u8[int(ys.min()):int(ys.max()) + 1, int(xs.min()):int(xs.max()) + 1]
    crop_m = eroded[int(ys.min()):int(ys.max()) + 1, int(xs.min()):int(xs.max()) + 1]
    s_res = ri.sharpness(crop_rgb, crop_m)
    sharp = float(s_res.get("ratio") or 0.0) if isinstance(s_res, dict) else 0.0

    return {
        "pixels": int(eroded.sum()),
        "fine_std": round(fine_std, 4),
        "blotch_std": round(blotch_std, 4),
        "fine_to_blotch": round(fine_to_blotch, 4),
        "flat_blotch_share": round(flat_blotch_share, 4),
        "strand_coherence": round(coherence, 4),
        "sharpness": round(sharp, 4),
    }


def measure_hair_texture(
    candidate_path: str | Path,
    *,
    style_hair_path: str | Path | None = None,
    brief_dir: str | Path | None = None,
    hair_hex: str | None = None,
) -> dict:
    """Compare candidate hair-mask strand/blotch texture statistics with the brief's style_hair crop."""
    import numpy as np
    from PIL import Image

    if brief_dir and (style_hair_path is None or hair_hex is None):
        b_crop, b_hex = _resolve_brief_hair_targets(brief_dir)
        style_hair_path = style_hair_path or b_crop
        hair_hex = hair_hex or b_hex

    with Image.open(candidate_path) as im:
        rgba = np.asarray(im.convert("RGBA"), dtype=np.uint8)
    fg = _foreground_mask(rgba)
    rgb = rgba[..., :3]
    lab = _rgb_to_lab(rgb)

    if hair_hex:
        target_lab = _hex_to_lab(hair_hex)
        de = np.linalg.norm(lab - target_lab, axis=-1)
        hair_mask = fg & (de <= 24.0)
    else:
        # Upper-half non-skin high-area foreground fallback for generic characters
        h = fg.shape[0]
        top_band = np.zeros_like(fg)
        top_band[:int(0.65 * h), :] = True
        chroma = np.hypot(lab[..., 1], lab[..., 2])
        # Provisional light-skin fallback when brief lacks palette.hair; dark/non-human skin needs brief hair_hex or SAM 3 mask.
        skin_like = (lab[..., 0] > 50) & (lab[..., 1] > 3) & (lab[..., 2] > 3) & (chroma < 35)
        hair_mask = fg & top_band & ~skin_like

    cand_stats = _hair_region_stats(rgb, hair_mask, fg_bool=fg)
    if cand_stats is None:
        return {"ok": False, "score": 0.0, "fails": ["hair_mask_empty"], "metrics": {}}

    ref_stats = None
    if style_hair_path and Path(style_hair_path).is_file():
        with Image.open(style_hair_path) as rim:
            # Match vertical pixel density if style_hair was extracted from a high-res 5000px illustration
            scale = min(1.0, max(256.0, rgba.shape[0] * 0.30) / max(1, max(rim.size)))
            if scale < 0.85:
                rim_s = rim.convert("RGBA").resize(
                    (max(64, int(round(rim.width * scale))), max(64, int(round(rim.height * scale)))),
                    Image.Resampling.LANCZOS,
                )
            else:
                rim_s = rim.convert("RGBA")
            r_rgba = np.asarray(rim_s, dtype=np.uint8)
        r_fg = _foreground_mask(r_rgba)
        r_rgb = r_rgba[..., :3]
        if hair_hex:
            r_de = np.linalg.norm(_rgb_to_lab(r_rgb) - _hex_to_lab(hair_hex), axis=-1)
            r_mask = r_fg & (r_de <= 26.0)
        else:
            r_mask = r_fg
        ref_stats = _hair_region_stats(r_rgb, r_mask if r_mask.sum() >= 80 else r_fg, fg_bool=r_fg)

    fails = []
    metrics = {"candidate": cand_stats}
    if ref_stats:
        metrics["style_hair_ref"] = ref_stats
        fine_ratio = cand_stats["fine_std"] / max(0.15, ref_stats["fine_std"])
        ftb_ratio = cand_stats["fine_to_blotch"] / max(0.10, ref_stats["fine_to_blotch"])
        sharp_ratio = cand_stats["sharpness"] / max(0.05, ref_stats["sharpness"])
        coh_ratio = cand_stats["strand_coherence"] / max(0.10, ref_stats["strand_coherence"])
        blotch_excess = cand_stats["flat_blotch_share"] - ref_stats["flat_blotch_share"]
        metrics.update(
            fine_std_ratio_vs_ref=round(fine_ratio, 3),
            fine_to_blotch_ratio_vs_ref=round(ftb_ratio, 3),
            sharpness_ratio_vs_ref=round(sharp_ratio, 3),
            coherence_ratio_vs_ref=round(coh_ratio, 3),
            flat_blotch_excess=round(blotch_excess, 3),
        )
        if fine_ratio < 0.52 or sharp_ratio < 0.58 or blotch_excess > 0.30:
            fails.append("blotchy_or_blurred_hair")
        if fine_ratio > 2.15 or sharp_ratio > 1.85:
            fails.append("over_sharpened_or_noisy_hair")
        if coh_ratio < 0.68:
            fails.append("incoherent_mottled_hair")
        score = (
            100.0
            - 28.0 * abs(math.log(max(0.25, min(4.0, fine_ratio))))
            - 20.0 * abs(math.log(max(0.25, min(4.0, sharp_ratio))))
            - 25.0 * max(0.0, blotch_excess)
            - 25.0 * max(0.0, 0.90 - coh_ratio)
            - 25.0 * len(fails)
        )
    else:
        if cand_stats["fine_to_blotch"] < 0.42 or cand_stats["sharpness"] < 0.13:
            fails.append("blotchy_or_blurred_hair")
        if cand_stats["sharpness"] > 0.46:
            fails.append("over_sharpened_or_noisy_hair")
        if cand_stats["strand_coherence"] < 0.34:
            fails.append("incoherent_mottled_hair")
        score = 85.0 + 15.0 * min(cand_stats["fine_to_blotch"], 1.2) - 25.0 * len(fails)

    return {
        "ok": not fails,
        "score": round(score, 2),
        "fails": fails,
        "metrics": metrics,
    }


def verify_canary_pixels(image_path: str | Path) -> dict:
    """Check a model setup canary render for wrong-VAE grid/chroma explosion, scheduler noise/blur, or NaN collapse."""
    import cv2
    import numpy as np
    from PIL import Image
    import refbrief_image as ri

    with Image.open(image_path) as im:
        rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)

    luma = (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]).astype(np.float32)
    p01, p99 = float(np.percentile(luma, 1)), float(np.percentile(luma, 99))
    dyn_range = p99 - p01
    mean_luma = float(luma.mean())

    lab = _rgb_to_lab(rgb)
    chroma = np.hypot(lab[..., 1], lab[..., 2])
    p98_chroma = float(np.percentile(chroma, 98))
    chroma_jump_x = np.abs(np.diff(chroma, axis=1)).mean() if chroma.shape[1] > 1 else 0.0
    chroma_jump_y = np.abs(np.diff(chroma, axis=0)).mean() if chroma.shape[0] > 1 else 0.0
    hf_chroma = float(chroma_jump_x + chroma_jump_y) / 2.0

    # Wrong-VAE / latent-grid detector: 8x8 VAE block boundary jump vs interior pixel jump
    dx = np.abs(luma[:, 1:] - luma[:, :-1])
    dy = np.abs(luma[1:, :] - luma[:-1, :])
    grid8_cols = [c for c in range(7, dx.shape[1], 8)]
    non8_cols = [c for c in range(dx.shape[1]) if c % 8 != 7]
    grid8_ratio = float(dx[:, grid8_cols].mean() / max(0.25, dx[:, non8_cols].mean())) if grid8_cols and non8_cols else 1.0

    # Alternating 2px checkerboard sign-flip ratio (catches mismatched VAE / NaN-clamped stripe patterns)
    sx = np.diff(luma, axis=1)
    flip_rate = float(((sx[:, 1:] * sx[:, :-1]) < -16.0).mean()) if sx.shape[1] > 2 else 0.0

    lap_var = float(cv2.Laplacian(luma, cv2.CV_32F).var())
    s_res = ri.sharpness(rgb)
    sharp = float(s_res.get("ratio") or 0.0) if isinstance(s_res, dict) else 0.0

    gx = cv2.Sobel(luma, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(luma, cv2.CV_32F, 0, 1, ksize=3)
    jxx = cv2.GaussianBlur(gx * gx, (9, 9), 2.0)
    jyy = cv2.GaussianBlur(gy * gy, (9, 9), 2.0)
    jxy = cv2.GaussianBlur(gx * gy, (9, 9), 2.0)
    coh = float(np.mean(np.hypot(jxx - jyy, 2.0 * jxy) / (jxx + jyy + 1e-3)))

    fails = []
    if dyn_range < 45.0 or mean_luma < 10.0 or mean_luma > 245.0:
        fails.append("precision_collapse_or_blank")
    if grid8_ratio > 1.55 or flip_rate > 0.28 or (p98_chroma > 102.0 and hf_chroma > 12.0):
        fails.append("wrong_vae_artifact")
    if (sharp > 0.45 and coh < 0.28) or lap_var < 20.0:
        fails.append("broken_scheduler_or_steps")

    return {
        "ok": not fails,
        "fails": fails,
        "metrics": {
            "mean_luma": round(mean_luma, 2),
            "dynamic_range": round(dyn_range, 2),
            "p98_chroma": round(p98_chroma, 2),
            "hf_chroma": round(hf_chroma, 3),
            "vae_grid8_ratio": round(grid8_ratio, 3),
            "checkerboard_flip_rate": round(flip_rate, 4),
            "laplacian_var": round(lap_var, 2),
            "sharpness": round(sharp, 4),
            "structure_coherence": round(coh, 4),
        },
    }


def compute_convergence(pairs: list[tuple[dict, dict]], *, hair_hex: str | None = None) -> dict:
    """Measure pixel & perceptual Lab ΔE between 1x-step and 2x-step renders on identical seeds."""
    import numpy as np
    from PIL import Image

    if not pairs:
        return {"pairs": 0, "mean_lab_de": None, "verdict": "unmeasured"}

    lab_means = []
    lab_p95s = []
    rgb_l1s = []
    hair_deltas = []

    for row_1x, row_2x in pairs:
        p1, p2 = Path(row_1x["image"]), Path(row_2x["image"])
        if not p1.is_file() or not p2.is_file():
            continue
        with Image.open(p1) as im1, Image.open(p2) as im2:
            a1 = np.asarray(im1.convert("RGBA"), dtype=np.uint8)
            a2 = np.asarray(im2.convert("RGBA").resize((a1.shape[1], a1.shape[0]), Image.Resampling.LANCZOS), dtype=np.uint8)
        fg = _foreground_mask(a1) | _foreground_mask(a2)
        if fg.sum() < 100:
            fg = np.ones(a1.shape[:2], dtype=bool)
        lab1, lab2 = _rgb_to_lab(a1[..., :3]), _rgb_to_lab(a2[..., :3])
        de = np.linalg.norm(lab1[fg] - lab2[fg], axis=-1)
        lab_means.append(float(de.mean()))
        lab_p95s.append(float(np.percentile(de, 95)))
        rgb_l1s.append(float(np.abs(a1[..., :3].astype(np.float32) - a2[..., :3].astype(np.float32))[fg].mean()))
        if hair_hex:
            h1 = _hair_region_stats(a1[..., :3], fg & (np.linalg.norm(lab1 - _hex_to_lab(hair_hex), axis=-1) <= 24.0))
            h2 = _hair_region_stats(a2[..., :3], fg & (np.linalg.norm(lab2 - _hex_to_lab(hair_hex), axis=-1) <= 24.0))
            if h1 and h2:
                hair_deltas.append(round(h2["fine_to_blotch"] - h1["fine_to_blotch"], 4))

    if not lab_means:
        return {"pairs": 0, "mean_lab_de": None, "verdict": "unmeasured"}

    mean_de = round(statistics.mean(lab_means), 3)
    p95_de = round(statistics.mean(lab_p95s), 3)
    l1 = round(statistics.mean(rgb_l1s), 3)
    if mean_de > 4.5:
        verdict = "too_few_steps"
    elif mean_de <= 2.5:
        verdict = "converged"
    else:
        verdict = "moderate_step_sensitivity"

    out = {
        "pairs": len(lab_means),
        "mean_lab_de": mean_de,
        "p95_lab_de": p95_de,
        "mean_rgb_l1": l1,
        "converged": mean_de <= 3.0,
        "under_converged": mean_de > 4.5,
        "verdict": verdict,
    }
    if hair_deltas:
        out["hair_fine_to_blotch_gain_2x"] = round(statistics.mean(hair_deltas), 4)
    return out


def compute_seed_spread(rows: list[dict]) -> dict:
    """Summarize pass-rate stability and check-score spread across >=4 pinned seeds."""
    ordered = sorted(rows, key=lambda r: int(r.get("seed", 0)))
    if not ordered:
        return {"seeds": [], "pass_rate": None, "score_std": None}
    seeds = [int(r.get("seed", 0)) for r in ordered]
    gate_vec = [bool(r.get("gate_ok")) for r in ordered]
    acc_vec = [bool(r.get("accepted", r.get("gate_ok"))) for r in ordered]
    scores = [float(r.get("check_score", 0.0)) for r in ordered if isinstance(r.get("check_score"), (int, float))]
    pr = round(sum(acc_vec) / len(acc_vec), 3)
    gpr = round(sum(gate_vec) / len(gate_vec), 3)
    s_std = round(statistics.pstdev(scores), 3) if len(scores) >= 2 else 0.0
    s_min = round(min(scores), 2) if scores else None
    s_max = round(max(scores), 2) if scores else None
    return {
        "seeds": seeds,
        "pass_rate": pr,
        "gate_pass_rate": gpr,
        "per_seed_gate": gate_vec,
        "score_min": s_min,
        "score_max": s_max,
        "score_range": round((s_max - s_min), 2) if s_min is not None and s_max is not None else None,
        "score_std": s_std,
        "unstable": (0.0 < gpr < 0.75) or s_std > 10.0,
    }
