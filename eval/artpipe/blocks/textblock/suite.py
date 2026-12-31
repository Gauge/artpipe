"""Block bench suite for `textblock` (find and remove text in any picture).

Evaluates `find` and `remove` on `textblock_cases` (65 exact known-answer cases across 5 styles:
`cel_anime`, `painterly`, `flat_vector`, `pixel_art`, `photoreal`; 6 scripts; 3 sizes; 4 colour/opacity
regimes; straight, rotated, curved_arc, curved_wave and multi_region geometries; 3 outline widths;
all 5 measurable coarse kinds plus ambiguous floating text; 10 clean no-text pictures; and 10 pictures
with text-like non-text patterns).

Deciding checks (each backed by exact controls and >= 10 planted defects):
- `find`: `region_recall`, `false_regions`, `letter_mask_iou`, `text_similarity`, `kind_accuracy`.
- `remove`: `outside_changed`, `hidden_de`, `residual_text`, `text_layer_recomposite_de`.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import sys

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
if str(ROOT / "tools" / "artpipe") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools" / "artpipe"))

from checks import colour  # noqa: E402
import paths as art_paths  # noqa: E402
import textblock  # noqa: E402

BLOCK = "textblock"
SET = "textblock_cases"
CODE = (
    "tools/artpipe/textblock.py",
    "tools/artpipe/capabilities/textblock/plan.py",
    "tools/artpipe/capabilities/textblock/run.py",
)

RULE = {
    "kind": "model",
    "single": 0.70,
    "within": 0.95,
    "group_min": 0.75,
    "catch": 0.90,
    "false_fail": 0.10,
}

PARALLEL = ("cpu", "cpu_fill", "ppocr")
SEEDS = (17, 29, 41, 53)
PLANTS_PER_CHECK = 12
RENDER_VERSION = 1

LIMITS = {
    "region_recall": (">=", 0.85),
    "false_regions": ("<=", 0),
    "letter_mask_iou": (">=", 0.65),
    "text_similarity": (">=", 0.78),
    "kind_accuracy": (">=", 1),
    "outside_changed": ("<=", 0),
    "hidden_de": ("<=", 9.0),
    "residual_text": ("<=", 0),
    "text_layer_recomposite_de": ("<=", 3.5),
}

VARIABLES = [
    {
        "name": "style",
        "values": ["cel_anime", "painterly", "flat_vector", "pixel_art", "photoreal"],
        "why": "Crisp cel ink, painterly brushwork, flat vector plates, nearest-grid pixel blocks and continuous photo textures challenge tight letter masking and hidden background fills differently.",
    },
    {
        "name": "use_mode",
        "values": ["find", "remove"],
        "why": "Exercises both text discovery/masking/classification and clean removal + transparent text layer extraction.",
    },
    {
        "name": "script",
        "values": ["latin", "cjk", "japanese_kana", "korean", "cyrillic", "arabic", "none"],
        "why": "Verifies multi-script detection and tight letter masking across Latin, CJK, Kana, Hangul, Cyrillic and RTL shaped Arabic, plus abstention on out-of-charset recognition and empty scenes.",
    },
    {
        "name": "size_band",
        "values": ["small", "medium", "large", "none"],
        "why": "Small corner watermarks and subtitles test resolution sensitivity while large display titles test wide unclipping and interior counter preservation.",
    },
    {
        "name": "colour_contrast",
        "values": ["dark_on_light", "light_on_dark", "chromatic_accent", "low_contrast_translucent", "none"],
        "why": "Covers dark ink, light lettering, saturated chromatic wordmarks, and semi-transparent watermarks where background texture bleeds through.",
    },
    {
        "name": "geometry",
        "values": ["straight", "rotated", "curved_arc", "curved_wave", "multi_region", "none"],
        "why": "Rotated signboards and curved arc/wave banners fail axis-aligned box crops and bloat rectangular masks unless unclipped and unwarped along the text baseline.",
    },
    {
        "name": "outline",
        "values": ["none", "thin_stroke", "thick_stroke"],
        "why": "Outlined letters carry two contrasting foreground colours (fill + stroke); missing the stroke leaves dark halos after removal.",
    },
    {
        "name": "coarse_kind",
        "values": ["caption", "sign", "speech_bubble", "watermark", "logo", "unclassified", "no_text"],
        "why": "Verifies each measurable coarse kind and confirms abstention (null) when mid-canvas floating text has no disambiguating cue.",
    },
    {
        "name": "negative_regime",
        "values": ["none", "clean_picture", "text_like_pattern"],
        "why": "Ensures zero false text detections on untouched artwork and on 10 deliberate text-like geometric patterns (bricks, fences, lattices, stripes, traces, staff lines).",
    },
]

PLANT_SPECS = (
    ("plant_missed_region", "region_recall", "find", True),
    ("plant_false_region", "false_regions", "find", False),
    ("plant_bloated_box_mask", "letter_mask_iou", "find", True),
    ("plant_garbled_text", "text_similarity", "find", True),
    ("plant_wrong_kind", "kind_accuracy", "find", True),
    ("plant_outside_leak", "outside_changed", "remove", True),
    ("plant_leftover_ink", "hidden_de", "remove", True),
    ("plant_ghost_text", "residual_text", "remove", True),
    ("plant_bad_text_layer", "text_layer_recomposite_de", "remove", True),
)


def _active_engines() -> tuple[str, ...]:
    raw = os.environ.get("TEXTBLOCK_BENCH_ENGINES", "").strip()
    if raw:
        return tuple(e.strip() for e in raw.split(",") if e.strip())
    return ("ppocr", "cpu", "sdxl")


def _max_seed_rank() -> int:
    return max(1, min(len(SEEDS), int(os.environ.get("TEXTBLOCK_SEEDS") or len(SEEDS)))) - 1


def _case_vars(case: dict, use_mode: str) -> dict:
    p = case.get("props") or {}
    return {
        "style": case.get("style"),
        "use_mode": use_mode,
        "script": p.get("script", "none"),
        "size_band": p.get("size_band", "none"),
        "colour_contrast": p.get("colour_contrast", "none"),
        "geometry": p.get("geometry", "none"),
        "outline": p.get("outline", "none"),
        "coarse_kind": p.get("coarse_kind", "no_text"),
        "negative_regime": p.get("negative_regime", "none"),
    }


def items(cases, ctx):
    active = set(_active_engines())
    our_cases = [c for c in cases if c.get("set") == SET]
    if not our_cases:
        return

    pos_cases = [c for c in our_cases if (c.get("props") or {}).get("has_text")]
    neg_cases = [c for c in our_cases if not (c.get("props") or {}).get("has_text")]
    readable_pos = [
        c for c in pos_cases if any(r.get("ppocr_readable") for r in (c.get("props") or {}).get("regions", []))
    ]

    # 1. Exact answer-key controls (clean pool for check validation)
    if "cpu" in active:
        for c in our_cases:
            yield {
                "case": c["id"],
                "variant": "control_find",
                "engine": "cpu",
                "expect": "pass",
                "role": "control",
                "vars": _case_vars(c, "find"),
                "params": {"mode": "control_find"},
            }
            yield {
                "case": c["id"],
                "variant": "control_remove",
                "engine": "cpu",
                "expect": "pass",
                "role": "control",
                "vars": _case_vars(c, "remove"),
                "params": {"mode": "control_remove"},
            }

        # 2. Planted defects across all 9 deciding checks
        opaque_readable_pos = [
            c for c in readable_pos if (c.get("props") or {}).get("colour_contrast") != "low_contrast_translucent"
        ]
        for plant_name, target_check, use_mode, needs_pos in PLANT_SPECS:
            if plant_name in ("plant_garbled_text", "plant_ghost_text"):
                pool = opaque_readable_pos or readable_pos
            elif needs_pos:
                pool = pos_cases
            else:
                # Mix negative pattern/clean cases and positive cases for false_regions plants
                pool = neg_cases[:8] + pos_cases[:4]
            stride = max(1, len(pool) // PLANTS_PER_CHECK)
            chosen = pool[::stride][:PLANTS_PER_CHECK]
            for c in chosen:
                yield {
                    "case": c["id"],
                    "variant": plant_name,
                    "engine": "cpu",
                    "expect": "fail",
                    "targets": target_check,
                    "vars": _case_vars(c, use_mode),
                    "params": {"mode": "plant", "plant": plant_name, "use_mode": use_mode},
                }

    # 3. `find` engines
    for ocr_eng in ("ppocr", "florence2", "qwen3_vl"):
        if ocr_eng in active:
            for c in our_cases:
                yield {
                    "case": c["id"],
                    "variant": f"find_{ocr_eng}",
                    "engine": ocr_eng,
                    "expect": "pass",
                    "vars": _case_vars(c, "find"),
                    "params": {"mode": "find", "ocr_engine": ocr_eng},
                }

    # 4. `remove` pure-CPU fallback engine (`ppocr` + `layer_fill` only; pass `--engine cpu_fill` or env var)
    if "cpu_fill" in active:
        for c in our_cases:
            yield {
                "case": c["id"],
                "variant": "remove_cpu",
                "engine": "cpu_fill",
                "expect": "pass",
                "vars": _case_vars(c, "remove"),
                "params": {"mode": "remove", "fill": "cpu"},
            }

    # 5. `remove` generative SDXL engine (`ppocr` + flat-CPU / nonflat-SDXL `repaint`, adaptive 4 seeds)
    if "sdxl" in active:
        max_r = _max_seed_rank()
        for c in our_cases:
            has_nonflat = bool((c.get("props") or {}).get("any_nonflat"))
            n_seeds = (max_r + 1) if has_nonflat else 1
            for rank in range(n_seeds):
                row = {
                    "case": c["id"],
                    "variant": "remove_sdxl",
                    "engine": "sdxl",
                    "seed": SEEDS[rank],
                    "expect": "pass",
                    "vars": _case_vars(c, "remove"),
                    "params": {"mode": "remove", "fill": "sdxl", "seed_rank": rank},
                }
                if rank > 0:
                    row["retry"] = rank
                yield row


# ---------------------------------------------------------------------------
# Scoring helpers (exact final-output measurement)
# ---------------------------------------------------------------------------


def _load_truth(case: dict) -> dict:
    with Image.open(case["image"]) as im:
        src_rgba = np.asarray(im.convert("RGBA"), dtype=np.uint8)
    with Image.open(case["files"]["truth_clean"]) as cim:
        clean_rgba = np.asarray(cim.convert("RGBA"), dtype=np.uint8)
    with Image.open(case["masks"]["truth"]) as mim:
        mask_u8 = np.asarray(mim.convert("L"), dtype=np.uint8)
    with Image.open(case["files"]["truth_text_layer"]) as tim:
        tlayer_rgba = np.asarray(tim.convert("RGBA"), dtype=np.uint8)
    meta = json.loads(Path(case["files"]["truth_meta"]).read_text(encoding="utf-8"))
    return {
        "source": src_rgba,
        "truth_clean": clean_rgba,
        "truth_mask": mask_u8,
        "truth_text_layer": tlayer_rgba,
        "meta": meta,
    }


def _norm_str(s: str | None) -> str:
    if not s:
        return ""
    return re.sub(r"[\s\-_.,:;!?'\"`~]+", "", s).upper()


def _edit_sim(a: str | None, b: str | None) -> float:
    na, nb = _norm_str(a), _norm_str(b)
    if not na and not nb:
        return 1.0
    if not na or not nb:
        return 0.0
    prev = list(range(len(nb) + 1))
    for i, ca in enumerate(na, 1):
        cur = [i]
        for j, cb in enumerate(nb, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return round(1.0 - prev[-1] / float(max(len(na), len(nb), 1)), 4)


def _box_iou(a: list[int], b: list[int]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = float((ix1 - ix0) * (iy1 - iy0))
    ua = float(max(1, (a[2] - a[0]) * (a[3] - a[1])) + max(1, (b[2] - b[0]) * (b[3] - b[1])) - inter)
    return inter / max(1.0, ua)


def _chk(name: str, value: float | int) -> dict:
    op, lim = LIMITS[name]
    return {"name": name, "value": round(float(value), 4) if isinstance(value, float) else int(value), "op": op, "limit": lim}


def score_find(truth: dict, found: dict, *, ocr_engine: str = "ppocr") -> list[dict]:
    meta = truth["meta"]
    t_mask = truth["truth_mask"]
    p_mask = found["mask"]
    p_regions = found["regions"]
    checks = []

    # 1. False regions (applies to every find item, positive and negative)
    t_dil = ndi.binary_dilation(t_mask > 12, iterations=5) if bool((t_mask > 12).any()) else np.zeros_like(t_mask, dtype=bool)
    false_cnt = 0
    for pr in p_regions:
        pm = pr["mask"] >= 80
        if not pm.any():
            pm = pr["mask"] > 0
        overlap = (float((pm & t_dil).sum()) / float(pm.sum())) if pm.any() else 0.0
        if overlap < 0.05:
            false_cnt += 1
    checks.append(_chk("false_regions", false_cnt))

    if not meta["has_text"]:
        return checks

    # 2. Region recall
    t_regions = meta["regions"]
    t_peak = int(t_mask.max())
    t_cut = min(112, max(24, int(0.45 * t_peak)))
    t_bin = t_mask >= t_cut
    p_bin = p_mask >= 88

    hits = 0
    for tr in t_regions:
        x0, y0, x1, y1 = tr["box"]
        tr_letters = t_bin[y0:y1, x0:x1]
        cov = float((p_bin[y0:y1, x0:x1] & tr_letters).sum()) / float(max(1, int(tr_letters.sum())))
        b_match = any(_box_iou(tr["box"], pr["box"]) >= 0.25 for pr in p_regions)
        if cov >= 0.35 or b_match:
            hits += 1
    recall = hits / float(max(1, len(t_regions)))
    checks.append(_chk("region_recall", recall))

    # 3. Tight letter pixel mask IoU (counters open, outlines included)
    p_cut = min(88, t_cut)
    p_bin_iou = p_mask >= p_cut
    union = int((p_bin_iou | t_bin).sum())
    iou = float((p_bin_iou & t_bin).sum()) / float(max(1, union))
    checks.append(_chk("letter_mask_iou", iou))

    # 4. Readable string similarity (on scripts supported by the active OCR engine)
    def _engine_reads(tr_row: dict) -> bool:
        if ocr_engine == "qwen3_vl":
            return True
        if ocr_engine == "florence2":
            return tr_row.get("script") == "latin"
        return bool(tr_row.get("ppocr_readable"))

    readable_trs = [tr for tr in t_regions if _engine_reads(tr)]
    if readable_trs:
        sims = []
        for tr in readable_trs:
            # Join any predicted regions overlapping this truth region horizontally
            matching = [
                pr for pr in p_regions
                if _box_iou(tr["box"], pr["box"]) >= 0.10
                or (
                    max(tr["box"][0], pr["box"][0]) < min(tr["box"][2], pr["box"][2])
                    and max(tr["box"][1], pr["box"][1]) < min(tr["box"][3], pr["box"][3])
                )
            ]
            matching.sort(key=lambda r: r["box"][0])
            joined_pred = "".join((r.get("text") or "") for r in matching)
            sims.append(_edit_sim(joined_pred, tr["text"]))
        checks.append(_chk("text_similarity", float(np.mean(sims))))

    # 5. Coarse kind accuracy (both measurable kinds and ambiguous abstention where expected_kind is None)
    kind_scores = []
    for tr in t_regions:
        exp_k = tr.get("kind")
        overlapping = [pr for pr in p_regions if _box_iou(tr["box"], pr["box"]) >= 0.08]
        if not overlapping:
            # Also match by horizontal+vertical overlap when one wide banner split into two word boxes
            tx0, ty0, tx1, ty1 = tr["box"]
            overlapping = [
                pr for pr in p_regions
                if max(tx0, pr["box"][0]) < min(tx1, pr["box"][2]) and max(ty0, pr["box"][1]) < min(ty1, pr["box"][3])
            ]
        if not overlapping:
            kind_scores.append(0)
        else:
            kind_scores.append(1 if all(pr.get("kind") == exp_k for pr in overlapping) else 0)
    if kind_scores:
        checks.append(_chk("kind_accuracy", int(all(s == 1 for s in kind_scores))))

    return checks


def score_remove(truth: dict, removed: dict) -> list[dict]:
    meta = truth["meta"]
    src = truth["source"]
    t_clean = truth["truth_clean"]
    t_mask = truth["truth_mask"]
    clean = removed["clean"]
    tlayer = removed["text_layer"]
    rem_mask = removed["mask"] > 0

    checks = []

    # 1. Byte-identical outside mask and exact alpha preservation
    outside = ~rem_mask
    rgb_diff = np.abs(clean[..., :3].astype(np.int16) - src[..., :3].astype(np.int16)).max(axis=-1)
    out_changed = int((rgb_diff[outside] > 0).sum()) if outside.any() else 0
    alpha_changed = int((clean[..., 3] != src[..., 3]).sum())
    checks.append(_chk("outside_changed", out_changed + alpha_changed))

    # 2. Transparent text layer recomposite fidelity over clean picture (+ penalty if non-transparent outside mask)
    tl_a = tlayer[..., 3:4].astype(np.float32) / 255.0
    recomp = np.clip(
        np.rint(tlayer[..., :3].astype(np.float32) * tl_a + clean[..., :3].astype(np.float32) * (1.0 - tl_a)),
        0,
        255,
    ).astype(np.uint8)
    de_recomp = colour.delta_e(
        colour.srgb_to_lab(recomp, scale="byte"),
        colour.srgb_to_lab(src[..., :3], scale="byte"),
    )
    active_support = rem_mask | (t_mask > 0)
    if active_support.any():
        p95_recomp = float(np.percentile(de_recomp[active_support], 95))
    else:
        p95_recomp = float(de_recomp.max())
    leak_layer_px = int((tlayer[..., 3][outside] > 0).sum()) if outside.any() else 0
    if leak_layer_px > 0:
        p95_recomp += 10.0 + 0.05 * leak_layer_px
    checks.append(_chk("text_layer_recomposite_de", p95_recomp))

    if not meta["has_text"]:
        return checks

    # 3. Hidden background recovery ΔE over true letter pixels
    t_peak = int(t_mask.max())
    t_cut = min(128, max(24, int(0.50 * t_peak)))
    t_letters = t_mask >= t_cut
    if t_letters.any():
        lab_c = colour.srgb_to_lab(clean[..., :3][t_letters], scale="byte")
        lab_t = colour.srgb_to_lab(t_clean[..., :3][t_letters], scale="byte")
        hid_de = float(colour.delta_e(lab_c, lab_t).mean())
    else:
        hid_de = 0.0
    checks.append(_chk("hidden_de", hid_de))

    # 4. Zero residual readable/detected text on clean picture inside original text boxes
    after_find = textblock.find_text(clean[..., :3], engine="ppocr", min_confidence=0.55)
    residual = 0
    for pr in after_find["regions"]:
        if any(_box_iou(pr["box"], tr["box"]) >= 0.12 for tr in meta["regions"]):
            residual += 1
        elif ((pr["mask"] >= 80) & ndi.binary_dilation(t_letters, iterations=3)).sum() >= 16:
            residual += 1
    checks.append(_chk("residual_text", residual))

    return checks


# ---------------------------------------------------------------------------
# Controls & Planted Defects
# ---------------------------------------------------------------------------


def _control_find_output(truth: dict) -> dict:
    meta = truth["meta"]
    t_mask = truth["truth_mask"]
    h, w = t_mask.shape
    regions = []
    for idx, tr in enumerate(meta["regions"]):
        x0, y0, x1, y1 = tr["box"]
        rm = np.zeros((h, w), dtype=np.uint8)
        rm[y0:y1, x0:x1] = t_mask[y0:y1, x0:x1]
        regions.append(
            {
                "id": f"text_{idx:03d}",
                "text": tr["text"] if tr.get("ppocr_readable") else None,
                "readable": bool(tr.get("ppocr_readable")),
                "confidence": 0.99,
                "text_confidence": 0.99 if tr.get("ppocr_readable") else None,
                "box": list(tr["box"]),
                "kind": tr.get("kind"),
                "mask": rm,
            }
        )
    return {"count": len(regions), "has_text": bool(regions), "mask": t_mask.copy(), "regions": regions}


def _control_remove_output(truth: dict) -> dict:
    t_mask = truth["truth_mask"]
    rem_u8 = (ndi.binary_dilation(t_mask >= 16, iterations=1).astype(np.uint8) * 255) if (t_mask >= 16).any() else np.zeros_like(t_mask)
    clean = truth["source"].copy()
    clean[rem_u8 > 0, :3] = truth["truth_clean"][rem_u8 > 0, :3]
    tlayer = textblock._extract_transparent_text_layer(truth["source"], clean, t_mask, rem_u8 > 0)
    return {"clean": clean, "text_layer": tlayer, "mask": rem_u8}


def _run_plant(truth: dict, plant_name: str) -> list[dict]:
    h, w = truth["truth_mask"].shape

    if plant_name == "plant_missed_region":
        ctrl = _control_find_output(truth)
        ctrl["regions"] = []
        ctrl["mask"] = np.zeros((h, w), dtype=np.uint8)
        return score_find(truth, ctrl)

    if plant_name == "plant_false_region":
        ctrl = _control_find_output(truth)
        fm = np.zeros((h, w), dtype=np.uint8)
        # Pick a corner patch disjoint from truth_mask
        for y0, x0 in ((8, 8), (8, max(8, w - 72)), (max(8, h - 40), 8)):
            patch_t = truth["truth_mask"][y0 : y0 + 24, x0 : x0 + 56]
            if int((patch_t > 0).sum()) == 0:
                fm[y0 : y0 + 24, x0 : x0 + 56] = 255
                box = [x0, y0, x0 + 56, y0 + 24]
                break
        else:
            fm[0:12, 0:24] = 255
            box = [0, 0, 24, 12]
        ctrl["regions"].append({"id": "false_0", "text": "FAKE", "confidence": 0.9, "box": box, "kind": None, "mask": fm})
        ctrl["mask"] = np.maximum(ctrl["mask"], fm)
        return score_find(truth, ctrl)

    if plant_name == "plant_bloated_box_mask":
        ctrl = _control_find_output(truth)
        bloated = np.zeros((h, w), dtype=np.uint8)
        for r in ctrl["regions"]:
            x0, y0, x1, y1 = r["box"]
            pad_y = max(10, (y1 - y0) // 2)
            pad_x = max(14, (x1 - x0) // 4)
            bloated[max(0, y0 - pad_y) : min(h, y1 + pad_y), max(0, x0 - pad_x) : min(w, x1 + pad_x)] = 255
            r["mask"] = bloated.copy()
        ctrl["mask"] = bloated
        return score_find(truth, ctrl)

    if plant_name == "plant_garbled_text":
        ctrl = _control_find_output(truth)
        for r in ctrl["regions"]:
            r["text"] = "ZZZZ9999"
        return score_find(truth, ctrl)

    if plant_name == "plant_wrong_kind":
        ctrl = _control_find_output(truth)
        for r in ctrl["regions"]:
            r["kind"] = "watermark" if r.get("kind") != "watermark" else "speech_bubble"
        return score_find(truth, ctrl)

    if plant_name == "plant_outside_leak":
        ctrl = _control_remove_output(truth)
        outside_yx = np.argwhere(ctrl["mask"] == 0)
        if len(outside_yx) >= 16:
            for y, x in outside_yx[:16]:
                ctrl["clean"][y, x, 0] = np.uint8((int(ctrl["clean"][y, x, 0]) + 12) % 256)
        return score_remove(truth, ctrl)

    if plant_name == "plant_leftover_ink":
        ctrl = _control_remove_output(truth)
        # Replace clean fill under letters with an opposing contrast colour (simulating unremoved/inverted ink smear)
        m = truth["truth_mask"] >= 24
        ctrl["clean"][m, :3] = np.where(truth["truth_clean"][m, :3] > 128, 12, 244).astype(np.uint8)
        return score_remove(truth, ctrl)

    if plant_name == "plant_ghost_text":
        ctrl = _control_remove_output(truth)
        # Leave 90% of the source text unremoved in clean.png so OCR still reads the unremoved ghost text
        m = ctrl["mask"] > 0
        ctrl["clean"][m, :3] = np.clip(
            np.rint(0.90 * truth["source"][m, :3].astype(np.float32) + 0.10 * ctrl["clean"][m, :3].astype(np.float32)),
            0,
            255,
        ).astype(np.uint8)
        return score_remove(truth, ctrl)

    if plant_name == "plant_bad_text_layer":
        ctrl = _control_remove_output(truth)
        # Zero out the extracted transparent text layer so recompositing misses the letters
        ctrl["text_layer"][...] = 0
        return score_remove(truth, ctrl)

    raise ValueError(f"Unknown plant {plant_name!r}")


# ---------------------------------------------------------------------------
# Runner (`run` and batched lease-grouped `run_group`)
# ---------------------------------------------------------------------------


def _render_store_dir() -> Path:
    dev = os.environ.get("ARTPIPE_DEV_ROOT")
    if dev and Path(dev).is_dir():
        return Path(dev) / "tmp/textblock/renders"
    return Path(art_paths.runtime_home) / "output/blocks/textblock/renders"


def _sdxl_cache_key(image_path: str, seed: int) -> str:
    img_sha = hashlib.sha256(Path(image_path).read_bytes()).hexdigest()[:20]
    code_sha = hashlib.sha256(Path(ROOT / "tools/artpipe/textblock.py").read_bytes()).hexdigest()[:12]
    return f"v{RENDER_VERSION}_{code_sha}_{img_sha}_s{seed}"


def run(item, ctx):
    case = ctx["cases"][item["case"]]
    truth = _load_truth(case)
    params = item.get("params") or {}
    mode = params.get("mode")

    if mode == "control_find":
        return {"checks": score_find(truth, _control_find_output(truth))}
    if mode == "control_remove":
        return {"checks": score_remove(truth, _control_remove_output(truth))}
    if mode == "plant":
        return {"checks": _run_plant(truth, params["plant"])}
    if mode == "find":
        eng = params.get("ocr_engine", "ppocr")
        found = textblock.find_text(truth["source"], engine=eng, device="cpu")
        return {"checks": score_find(truth, found, ocr_engine=eng), "count": found["count"]}
    if mode == "remove":
        rem = textblock.remove_text(
            truth["source"],
            engine="ppocr",
            fill=params.get("fill", "cpu"),
            seed=int(item.get("seed") or 17),
        )
        return {
            "checks": score_remove(truth, rem),
            "fill_used": rem["fill_used"],
            "removed_pixels": rem["removed_pixels"],
        }
    raise ValueError(f"Unknown item mode {mode!r}")


def run_group(engine, group_items, ctx):
    if engine in ("cpu", "cpu_fill", "ppocr"):
        for it in group_items:
            yield it, run(it, ctx)
        return

    if engine in ("florence2", "qwen3_vl"):
        for it in group_items:
            case = ctx["cases"][it["case"]]
            truth = _load_truth(case)
            found = textblock.find_text(truth["source"], engine=engine, device="cuda")
            yield it, {"checks": score_find(truth, found, ocr_engine=engine), "count": found["count"]}
        return

    if engine == "sdxl":
        import broker_runner
        import harness

        store = _render_store_dir() / "sdxl"
        store.mkdir(parents=True, exist_ok=True)

        # Group by case so adaptive retry seeds skip immediately once an earlier seed passed!
        by_case: dict[str, list[dict]] = {}
        for it in group_items:
            by_case.setdefault(it["case"], []).append(it)
        for cid in by_case:
            by_case[cid].sort(key=lambda x: int((x.get("params") or {}).get("seed_rank", 0)))

        # First evaluate cached results and cases that need zero ComfyUI calls (no-text & flat-background cases)
        passed_cases: set[str] = set()
        results: dict[str, dict] = {}
        pending_ranks: dict[int, list[dict]] = {}

        for cid, c_items in by_case.items():
            case = ctx["cases"][cid]
            has_nonflat = bool((case.get("props") or {}).get("any_nonflat"))
            for it in c_items:
                rank = int((it.get("params") or {}).get("seed_rank", 0))
                seed = int(it.get("seed") or 17)
                ckey = _sdxl_cache_key(case["image"], seed)
                cslot = store / ckey
                if (cslot / "clean.png").is_file() and (cslot / "meta.json").is_file():
                    if cid in passed_cases:
                        results[it["uid"]] = {"skip": "earlier seed passed"}
                        continue
                    truth = _load_truth(case)
                    rem = {
                        "clean": np.asarray(Image.open(cslot / "clean.png").convert("RGBA"), dtype=np.uint8),
                        "text_layer": np.asarray(Image.open(cslot / "text_layer.png").convert("RGBA"), dtype=np.uint8),
                        "mask": np.asarray(Image.open(cslot / "mask.png").convert("L"), dtype=np.uint8),
                        **json.loads((cslot / "meta.json").read_text(encoding="utf-8")),
                    }
                    chks = score_remove(truth, rem)
                    scored = [harness.score(c) for c in chks]
                    if all(c["pass"] for c in scored):
                        passed_cases.add(cid)
                    results[it["uid"]] = {
                        "checks": chks,
                        "fill_used": rem.get("fill_used"),
                        "removed_pixels": rem.get("removed_pixels"),
                    }
                elif not has_nonflat:
                    # Locally flat or empty cases inspect pixels on CPU and need zero ComfyUI calls
                    truth = _load_truth(case)
                    rem = textblock.remove_text(truth["source"], engine="ppocr", fill="sdxl", seed=seed)
                    if "repaint_" not in rem["fill_used"]:
                        chks = score_remove(truth, rem)
                        scored = [harness.score(c) for c in chks]
                        if all(c["pass"] for c in scored):
                            passed_cases.add(cid)
                        results[it["uid"]] = {
                            "checks": chks,
                            "fill_used": rem["fill_used"],
                            "removed_pixels": rem["removed_pixels"],
                        }
                    else:
                        pending_ranks.setdefault(rank, []).append(it)
                else:
                    pending_ranks.setdefault(rank, []).append(it)

        # If any items actually need ComfyUI SDXL, take ONE outer priority-1 GPU lease with ARTPIPE_BROKER_HELD=1
        if any(pending_ranks.values()):
            import time

            job_spec = {
                "model": "textblock:sdxl",
                "task": "bench:textblock:sdxl",
                "resources": {"estimated": True},
            }
            prev_held = os.environ.get("ARTPIPE_BROKER_HELD")
            with broker_runner.gpu(job_spec, 1, textblock._free_comfy_idle) as (_lease, _hb, _cancelled, lease_res):
                t_lease = time.monotonic()
                textblock._free_comfy_idle()
                os.environ["ARTPIPE_BROKER_HELD"] = "1"
                try:
                    for rank in sorted(pending_ranks):
                        for it in pending_ranks[rank]:
                            cid = it["case"]
                            if cid in passed_cases:
                                results[it["uid"]] = {"skip": "earlier seed passed"}
                                continue
                            if (time.monotonic() - t_lease) > 40 * 60:
                                raise TimeoutError("SDXL bench lease reached 40-minute ceiling; re-run to resume from local render cache")
                            case = ctx["cases"][cid]
                            seed = int(it.get("seed") or 17)
                            truth = _load_truth(case)
                            rem = textblock.remove_text(truth["source"], engine="ppocr", fill="sdxl", seed=seed)
                            ckey = _sdxl_cache_key(case["image"], seed)
                            cslot = store / ckey
                            cslot.mkdir(parents=True, exist_ok=True)
                            Image.fromarray(rem["clean"], "RGBA").save(cslot / "clean.png")
                            Image.fromarray(rem["text_layer"], "RGBA").save(cslot / "text_layer.png")
                            Image.fromarray(rem["mask"], "L").save(cslot / "mask.png")
                            (cslot / "meta.json").write_text(
                                json.dumps({"fill_used": rem["fill_used"], "removed_pixels": rem["removed_pixels"]}),
                                encoding="utf-8",
                            )
                            chks = score_remove(truth, rem)
                            scored = [harness.score(c) for c in chks]
                            if all(c["pass"] for c in scored):
                                passed_cases.add(cid)
                            results[it["uid"]] = {
                                "checks": chks,
                                "fill_used": rem["fill_used"],
                                "removed_pixels": rem["removed_pixels"],
                            }
                    lease_res["ok"] = True
                finally:
                    if prev_held is None:
                        os.environ.pop("ARTPIPE_BROKER_HELD", None)
                    else:
                        os.environ["ARTPIPE_BROKER_HELD"] = prev_held

        for it in group_items:
            yield it, results[it["uid"]]
        return

    for it in group_items:
        yield it, run(it, ctx)
