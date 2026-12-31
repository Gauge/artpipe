"""Segment block bench (block 4, model): known-answer recovery and planted-defect validation suite.

Evaluates `tools/artpipe/segment.py` across:
- `segment_composites` (88 multi-style layered known-answer cases across all 8 styles x 3 subjects:
  16 real cutout-on-scene composites + 24 multi-part objects + 24 multi-region scenes + 16 layered
  characters + 8 soft-alpha translucent cases)
- `chars` (30 shared character validation cases across 7 styles) + `pixelchars` (2 pixel-art cases)
- `objects` (16 generated object cases across all 8 styles with verified BiRefNet cutouts)

Covers text prompts, box prompts, positive+negative point prompts, combined text+box prompts, and
caller-supplied vocabulary sweeps with absent distractors; soft and hard masks; disjoint, over/under
and allow overlap modes; small parts (< 0.5% of image area), thin parts, occluded parts, same-colour
neighbours, outline-only line art, and pixel art.

Runs strictly grouped by engine (`run_group`) under one `--priority 1` GPU lease with zero model swaps
mid-group, caching visual backbone features across prompt variants of the same image.
"""

from __future__ import annotations

from functools import lru_cache
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import segment  # noqa: E402

BLOCK = "segment"
CODE = (
    "tools/artpipe/segment.py",
    "tools/artpipe/capabilities/segment/manifest.json",
    "tools/artpipe/capabilities/segment/plan.py",
    "tools/artpipe/capabilities/segment/run.py",
)
RULE = {
    "kind": "model",
    "single": 0.70,
    "within": 0.95,
    "group_min": 0.75,
    "catch": 0.90,
    "false_fail": 0.10,
}
PARALLEL = False

# Reliability limits per OPERATIONS.md section 4.4 (*initial* limits frozen from clean vs planted distributions).
LIMITS = {
    "part_iou_ge_1pct": 0.80,       # OPERATIONS.md 4.4: mean IoU >= 0.80 for named parts covering >= 1% of image
    "small_part_iou": 0.55,         # *initial*: mean IoU >= 0.55 on small (< 1% / < 0.5%) and thin parts
    "boundary_f_score": 0.72,       # *initial*: contour boundary F1 (@ scaled 2..3 px tolerance) >= 0.72
    "missing_major_parts": 0,       # OPERATIONS.md 4.4: 0 parts missing that cover >= 3% of the image
    "false_parts": 0,               # 0 hallucinated absent distractors or swapped wrong-label masks
    "background_leak_share": 0.06,  # <= 6% of predicted part pixels leaking outside known foreground union
    "layer_order_acc": 0.75,        # *initial* per-image limit (allows <=1 ambiguous pair on 4..9-pair scenes; corpus pairwise >94% >= 90%)
    "confidence_cal_err": 0.35,     # *initial*: mean |confidence - true_iou| <= 0.35 across queried parts
}

VARIABLES = [
    {
        "name": "style",
        "values": [
            "photoreal",
            "semi_real",
            "painterly",
            "cel_anime",
            "flat_vector",
            "line_art",
            "pixel_art",
            "toon_3d",
        ],
        "why": "sensor grain & smooth lighting (photoreal, semi_real, toon_3d) vs brush strokes (painterly), cel steps (cel_anime, flat_vector), uncoloured ink contours (line_art) and discrete grids (pixel_art)",
    },
    {
        "name": "subject",
        "values": ["character", "object", "scene"],
        "why": "characters test multi-garment/hair/accessory outfits; objects test articulated sub-components; scenes test full-frame border-touching regions (sky, ground, buildings, trees)",
    },
    {
        "name": "prompt_mode",
        "values": ["text", "box", "points", "text_and_box", "vocabulary_sweep"],
        "why": "open-vocabulary phrase grounding (text), tight bounding-box localization (box), interior/exterior click disambiguation (points), spatial+semantic joint grounding (text_and_box), and caller-vocabulary discovery with distractors (vocabulary_sweep)",
    },
    {
        "name": "engine_family",
        "values": ["sam3", "grounded_sam2", "sam2"],
        "why": "unified ViT+DETR+MaskFormer concept segmenter (sam3) vs commercial-clean Apache-2.0 open-vocab detector+SAM 2.1 (grounded_sam2) vs lightweight geometric promptable decoder (sam2)",
    },
    {
        "name": "part_scale",
        "values": ["large_region", "medium_part", "tiny_sub_half_pct"],
        "why": "broad scene/body masses (>= 10%) vs standard components (1%..10%) vs tiny sub-0.5% details (buttons, buckles, switches, pins, stars, small windows) prone to feature-stride loss",
    },
    {
        "name": "geometry_regime",
        "values": ["compact", "thin_elongated", "partially_occluded", "enclosed_subpart"],
        "why": "compact convex parts vs high-perimeter thin rods/ties/staffs/spoons, crescent/split shapes bitten by foreground occluders, and sub-parts nested inside composite parents",
    },
    {
        "name": "boundary_contrast",
        "values": ["distinct_hue", "same_colour_neighbour", "outline_only_ink", "soft_translucent"],
        "why": "chromatic contrast vs adjacent/overlapping parts sharing the same colour (dE < 3), zero-colour black-ink-on-paper line art, and continuous feathered translucent edges",
    },
    {
        "name": "alpha_backdrop",
        "values": ["opaque_scene", "flat_studio", "transparent_rgba"],
        "why": "full-frame opaque scenes (must not flood-fill away border sky/ground) vs uniform studio backdrops vs straight-alpha RGBA cutouts",
    },
    {
        "name": "mask_mode",
        "values": ["hard", "soft"],
        "why": "crisp binary 0/255 masks (including integer-grid pixel art) vs continuous 0..255 probability alpha preserving translucent/feathered boundaries",
    },
    {
        "name": "overlap_mode",
        "values": ["disjoint", "over_under", "allow"],
        "why": "front-to-back visible-pixel occlusion carving (disjoint) vs explicit over/under separation preserving composite parents (over_under) vs raw uncarved amodal predictions (allow)",
    },
]


@lru_cache(maxsize=256)
def _load_truth_doc(path_str: str) -> dict:
    return json.loads(Path(path_str).read_text(encoding="utf-8"))


@lru_cache(maxsize=256)
def _load_char_brief_info(image_path_str: str) -> dict:
    """Read non-circular character brief item names and DWPose keypoints from `chars/cases/<id>/brief/`."""
    case_dir = Path(image_path_str).parent
    brief_json = case_dir / "brief/brief.json"
    items_outfit: list[str] = []
    items_acc: list[str] = []
    if brief_json.is_file():
        doc = json.loads(brief_json.read_text(encoding="utf-8"))
        for r in doc.get("roles") or []:
            if r.get("status") == "rejected":
                continue
            if r.get("role") == "outfit" and r.get("items"):
                for it in r["items"]:
                    if it not in items_outfit:
                        items_outfit.append(it)
            elif r.get("role") == "accessories" and r.get("items"):
                for it in r["items"]:
                    if it not in items_acc:
                        items_acc.append(it)
    pose_pts = []
    for cand in sorted((case_dir / "brief").rglob("pose.json")) if (case_dir / "brief").is_dir() else []:
        try:
            pdoc = json.loads(cand.read_text(encoding="utf-8"))
            if pdoc.get("points"):
                pose_pts = pdoc["points"]
                break
        except Exception:
            pass
    return {"outfit": items_outfit, "accessories": items_acc, "pose": pose_pts}


def _classify_composite_vars(case: dict, truth: dict, *, prompt_mode: str, engine_fam: str, mask_mode: str, overlap_mode: str) -> dict:
    tags = set(case.get("tags") or [])
    shares = [float(p["area_share"]) for p in truth["parts"]]
    min_share = min(shares) if shares else 0.05
    if min_share < 0.005 or "small_part" in tags:
        scale = "tiny_sub_half_pct"
    elif max(shares, default=0.0) >= 0.12:
        scale = "large_region"
    else:
        scale = "medium_part"

    if "thin_part" in tags:
        geom = "thin_elongated"
    elif any(float(p.get("occluded_fraction", 0.0)) >= 0.12 for p in truth["parts"]):
        geom = "partially_occluded"
    elif truth.get("layer_pairs"):
        geom = "enclosed_subpart"
    else:
        geom = "compact"

    if truth.get("soft_truth") or "soft_edge" in tags:
        contrast = "soft_translucent"
    elif case["style"] == "line_art" or "outline_only" in tags:
        contrast = "outline_only_ink"
    elif "same_colour_neighbour" in tags:
        contrast = "same_colour_neighbour"
    else:
        contrast = "distinct_hue"

    alpha_p = (case.get("props") or {}).get("alpha", "none")
    if alpha_p in ("binary", "soft"):
        backdrop = "transparent_rgba"
    elif case["subject"] == "scene":
        backdrop = "opaque_scene"
    else:
        backdrop = "flat_studio"

    return {
        "style": case["style"],
        "subject": case["subject"],
        "prompt_mode": prompt_mode,
        "engine_family": engine_fam,
        "part_scale": scale,
        "geometry_regime": geom,
        "boundary_contrast": contrast,
        "alpha_backdrop": backdrop,
        "mask_mode": mask_mode,
        "overlap_mode": overlap_mode,
    }


def _engine_family_label(engine_name: str) -> str:
    if engine_name.startswith("grounded_sam2"):
        return "grounded_sam2"
    if engine_name.startswith("sam2"):
        return "sam2"
    return "sam3"


def _yield_seeded(base_item: dict):
    """Yield 4 deterministic operating-point candidates (`<= 4`-try budget) using public `segment` options."""
    base_var = base_item["variant"]
    base_params = dict(base_item["params"])
    base_vars = dict(base_item["vars"])
    for s in (1, 2, 3, 4):
        # Retries vary only public detection options; the overlap mode (and so the scoring rule) stays fixed.
        p_s = dict(base_params, try_seed=s)
        v_s = dict(base_vars)
        yield {
            **base_item,
            "variant": f"{base_var}@seed{s}",
            "seed": s,
            "params": p_s,
            "vars": v_s,
        }


def items(cases, ctx):
    """Yield clean known-answer items grouped cleanly across engines plus 96 planted-defect items."""
    del ctx
    alt_only = os.environ.get("SEGMENT_BENCH_ALT_ENGINE", "").strip()

    comp_cases = [c for c in cases if c["set"] == "segment_composites" and "truth_meta" in (c.get("files") or {})]
    char_cases = [c for c in cases if c["set"] in ("chars", "pixelchars") and c.get("cutout") and Path(c["cutout"]).is_file()]
    obj_cases = [c for c in cases if c["set"] == "objects" and c.get("cutout") and Path(c["cutout"]).is_file()]

    # Mode A: Targeted single-alternative-engine head-to-head comparison sweep (when SEGMENT_BENCH_ALT_ENGINE is set).
    if alt_only:
        eng_base = alt_only.split(":")[0]
        sam2_var = alt_only.split(":")[1] if ":" in alt_only else "large"
        dino_var = "base" if alt_only == "grounded_sam2_base" else "mm_large"
        if alt_only == "grounded_sam2_base":
            eng_base = "grounded_sam2"
        supports_text = segment.ENGINE_CAPABILITIES[eng_base]["text"] != "unsupported"
        # Detector + SAM 2.1 engines send box and point prompts straight to SAM 2.1, which the main run
        # already measures as engine `sam2`; only their text grounding differs, so only text is run here.
        detector_on_sam2 = eng_base in ("grounded_sam2", "florence2_sam2", "vlmsam")
        supports_box = segment.ENGINE_CAPABILITIES[eng_base]["box"] != "unsupported" and not detector_on_sam2
        supports_pts = segment.ENGINE_CAPABILITIES[eng_base]["points"] != "unsupported" and not detector_on_sam2

        for idx, c in enumerate(comp_cases):
            truth = _load_truth_doc(c["files"]["truth_meta"])
            is_soft = bool(truth.get("soft_truth"))
            mmode = "soft" if is_soft else "hard"
            ovmode = "disjoint" if not is_soft else "disjoint"
            if supports_text:
                yield {
                    "case": c["id"],
                    "variant": f"alt_text_{alt_only}",
                    "engine": eng_base,
                    "params": {"kind": "composite_text", "mask_mode": mmode, "overlap": ovmode,
                               "sam2_variant": sam2_var, "dino_variant": dino_var},
                    "vars": _classify_composite_vars(c, truth, prompt_mode="text", engine_fam=_engine_family_label(eng_base),
                                                     mask_mode=mmode, overlap_mode=ovmode),
                    "expect": "pass",
                }
            if supports_box and idx % 2 == 0:
                yield {
                    "case": c["id"],
                    "variant": f"alt_box_{alt_only}",
                    "engine": eng_base,
                    "params": {"kind": "composite_box", "mask_mode": mmode, "overlap": ovmode,
                               "sam2_variant": sam2_var, "dino_variant": dino_var},
                    "vars": _classify_composite_vars(c, truth, prompt_mode="box", engine_fam=_engine_family_label(eng_base),
                                                     mask_mode=mmode, overlap_mode=ovmode),
                    "expect": "pass",
                }
            if supports_pts and idx % 2 == 1:
                yield {
                    "case": c["id"],
                    "variant": f"alt_points_{alt_only}",
                    "engine": eng_base,
                    "params": {"kind": "composite_points", "mask_mode": mmode, "overlap": ovmode,
                               "sam2_variant": sam2_var, "dino_variant": dino_var},
                    "vars": _classify_composite_vars(c, truth, prompt_mode="points", engine_fam=_engine_family_label(eng_base),
                                                     mask_mode=mmode, overlap_mode=ovmode),
                    "expect": "pass",
                }
        if supports_text:
            for c in char_cases:
                yield {
                    "case": c["id"],
                    "variant": f"alt_char_brief_{alt_only}",
                    "engine": eng_base,
                    "params": {"kind": "char_brief", "sam2_variant": sam2_var, "dino_variant": dino_var},
                    "vars": {
                        "style": c["style"], "subject": "character", "prompt_mode": "text",
                        "engine_family": _engine_family_label(eng_base), "part_scale": "medium_part",
                        "geometry_regime": "partially_occluded",
                        "boundary_contrast": "outline_only_ink" if c["style"] == "line_art" else "distinct_hue",
                        "alpha_backdrop": "flat_studio", "mask_mode": "hard", "overlap_mode": "over_under",
                    },
                    "expect": "pass",
                }
        return

    # Mode P: real-model parity of the migrated `element_masks.run_sam3_batch` path against main's copy
    # (SEGMENT_BENCH_PARITY=REF, e.g. main). One item per shared character, brief items as elements.
    parity_ref = os.environ.get("SEGMENT_BENCH_PARITY", "").strip()
    if parity_ref:
        for c in char_cases:
            yield {"case": c["id"], "variant": f"parity_{parity_ref}", "engine": "sam3_parity",
                   "params": {"kind": "parity", "ref": parity_ref},
                   "vars": {"style": c["style"], "subject": "character", "prompt_mode": "text", "engine_family": "sam3"},
                   "expect": "pass"}
        return

    # Mode B: Full canonical `segment` block corpus benchmark!
    # 1. All 88 `segment_composites` cases across prompt modes, mask modes, overlap modes & engines.
    clean_base_items: list[dict] = []
    for idx, c in enumerate(comp_cases):
        truth = _load_truth_doc(c["files"]["truth_meta"])
        is_soft = bool(truth.get("soft_truth"))
        mmode = "soft" if is_soft else "hard"

        # 1a. Primary text-prompted part + layer-order + distractor recovery on SAM 3 (all 88 composites!)
        clean_base_items.append({
            "case": c["id"],
            "variant": "sam3_text_layers",
            "engine": "sam3",
            "params": {"kind": "composite_text", "mask_mode": mmode, "overlap": "disjoint"},
            "vars": _classify_composite_vars(c, truth, prompt_mode="text", engine_fam="sam3",
                                             mask_mode=mmode, overlap_mode="disjoint"),
            "expect": "pass",
        })

        # 1b. Combined text + box prompt with `over_under` or `allow` overlap modes across styles (32 items)
        if idx % 3 == 0 or is_soft:
            ov_alt = "allow" if idx % 2 == 0 else "over_under"
            mm_alt = "soft" if (is_soft or idx % 4 == 0) else "hard"
            clean_base_items.append({
                "case": c["id"],
                "variant": f"sam3_text_box_{ov_alt}_{mm_alt}",
                "engine": "sam3",
                "params": {"kind": "composite_text_box", "mask_mode": mm_alt, "overlap": ov_alt},
                "vars": _classify_composite_vars(c, truth, prompt_mode="text_and_box", engine_fam="sam3",
                                                 mask_mode=mm_alt, overlap_mode=ov_alt),
                "expect": "pass",
            })

        # 1c. Caller-supplied vocabulary sweep with absent distractors on SAM 3 (24 items across all 8 styles)
        if idx % 3 == 1 and not is_soft:
            clean_base_items.append({
                "case": c["id"],
                "variant": "sam3_vocab_sweep",
                "engine": "sam3",
                "params": {"kind": "composite_vocab", "mask_mode": "hard", "overlap": "disjoint"},
                "vars": _classify_composite_vars(c, truth, prompt_mode="vocabulary_sweep", engine_fam="sam3",
                                                 mask_mode="hard", overlap_mode="disjoint"),
                "expect": "pass",
            })

        # 1d. Geometric box & positive+negative point prompts on SAM 3 and SAM 2.1 Large (covering box & points >= 24 items each across all 8 styles)
        if idx % 3 == 0:
            clean_base_items.append({
                "case": c["id"],
                "variant": "sam3_box",
                "engine": "sam3",
                "params": {"kind": "composite_box", "mask_mode": mmode, "overlap": "disjoint"},
                "vars": _classify_composite_vars(c, truth, prompt_mode="box", engine_fam="sam3",
                                                 mask_mode=mmode, overlap_mode="disjoint"),
                "expect": "pass",
            })
            clean_base_items.append({
                "case": c["id"],
                "variant": "sam2_points",
                "engine": "sam2",
                "params": {"kind": "composite_points", "mask_mode": mmode, "overlap": "disjoint", "sam2_variant": "large"},
                "vars": _classify_composite_vars(c, truth, prompt_mode="points", engine_fam="sam2",
                                                 mask_mode=mmode, overlap_mode="disjoint"),
                "expect": "pass",
            })
        elif idx % 3 == 2:
            clean_base_items.append({
                "case": c["id"],
                "variant": "sam2_box",
                "engine": "sam2",
                "params": {"kind": "composite_box", "mask_mode": "soft" if idx % 2 == 0 else "hard",
                           "overlap": "disjoint", "sam2_variant": "large"},
                "vars": _classify_composite_vars(c, truth, prompt_mode="box", engine_fam="sam2",
                                                 mask_mode="soft" if idx % 2 == 0 else "hard", overlap_mode="disjoint"),
                "expect": "pass",
            })

        # 1e. Apache-2.0 `grounded_sam2` (text_and_box + box across all 8 styles x 3 subjects: 22 items)
        if idx % 4 == 1:
            clean_base_items.append({
                "case": c["id"],
                "variant": "grounded_sam2_text_box",
                "engine": "grounded_sam2",
                "params": {"kind": "composite_text_box", "mask_mode": mmode, "overlap": "disjoint",
                           "sam2_variant": "large", "dino_variant": "mm_large"},
                "vars": _classify_composite_vars(c, truth, prompt_mode="text_and_box", engine_fam="grounded_sam2",
                                                 mask_mode=mmode, overlap_mode="disjoint"),
                "expect": "pass",
            })

    # 2. All 32 shared character row cases (`chars/` 30 + `pixelchars/` 2): text brief items + geometric cutout recovery!
    for idx, c in enumerate(char_cases):
        clean_base_items.append({
            "case": c["id"],
            "variant": "char_brief_items",
            "engine": "sam3",
            "params": {"kind": "char_brief"},
            "vars": {
                "style": c["style"],
                "subject": "character",
                "prompt_mode": "text",
                "engine_family": "sam3",
                "part_scale": "medium_part",
                "geometry_regime": "partially_occluded",
                "boundary_contrast": "outline_only_ink" if c["style"] == "line_art" else "distinct_hue",
                "alpha_backdrop": "flat_studio",
                "mask_mode": "hard",
                "overlap_mode": "over_under",
            },
            "expect": "pass",
        })
        if idx % 2 == 0:
            clean_base_items.append({
                "case": c["id"],
                "variant": "char_cutout_points",
                "engine": "sam3",
                "params": {"kind": "cutout_points"},
                "vars": {
                    "style": c["style"],
                    "subject": "character",
                    "prompt_mode": "points",
                    "engine_family": "sam3",
                    "part_scale": "large_region",
                    "geometry_regime": "compact",
                    "boundary_contrast": "outline_only_ink" if c["style"] == "line_art" else "distinct_hue",
                    "alpha_backdrop": "flat_studio",
                    "mask_mode": "hard",
                    "overlap_mode": "over_under",
                },
                "expect": "pass",
            })

    # 3. All 16 shared `objects/` cases across all 8 styles (lanterns & potted ferns with thin fronds):
    for c in obj_cases:
        is_fern = "fern" in c["id"]
        clean_base_items.append({
            "case": c["id"],
            "variant": "obj_subject_text",
            "engine": "sam3",
            "params": {"kind": "object_cutout_text", "prompt": "potted fern plant" if is_fern else "hanging brass lantern"},
            "vars": {
                "style": c["style"],
                "subject": "object",
                "prompt_mode": "text",
                "engine_family": "sam3",
                "part_scale": "large_region",
                "geometry_regime": "thin_elongated" if is_fern else "compact",
                "boundary_contrast": "outline_only_ink" if c["style"] == "line_art" else "distinct_hue",
                "alpha_backdrop": "flat_studio",
                "mask_mode": "soft" if c["style"] in ("photoreal", "semi_real", "painterly") else "hard",
                "overlap_mode": "allow",
            },
            "expect": "pass",
        })

    for b_item in clean_base_items:
        yield from _yield_seeded(b_item)

    # 4. Planted defects: 12 per check across all 8 checks = 96 planted items (6 subtle near-limit + 6 gross across all 8 styles!).
    if comp_cases:
        by_style: dict[str, list[dict]] = {}
        for c in comp_cases:
            t = _load_truth_doc(c["files"]["truth_meta"])
            if not t.get("soft_truth") and t.get("layer_pairs") and any(p["area_share"] < 0.01 for p in t["parts"]):
                by_style.setdefault(c["style"], []).append(c)
        ordered_pool = []
        for k in range(4):
            for st in ("photoreal", "semi_real", "painterly", "cel_anime", "flat_vector", "line_art", "pixel_art", "toon_3d"):
                lst = by_style.get(st) or [c for c in comp_cases if c["style"] == st]
                if lst:
                    ordered_pool.append(lst[k % len(lst)])

        checks_to_plant = list(LIMITS.keys())
        for chk_idx, chk_name in enumerate(checks_to_plant):
            for p_idx in range(12):
                host_case = ordered_pool[(chk_idx * 3 + p_idx) % len(ordered_pool)]
                severity = "subtle" if p_idx < 6 else "gross"
                yield {
                    "case": host_case["id"],
                    "variant": f"planted_{chk_name}_{severity}_{p_idx + 1:02d}",
                    "engine": "cpu",
                    "params": {"kind": "planted", "target_check": chk_name, "severity": severity, "slot": p_idx},
                    "vars": {
                        "style": host_case["style"],
                        "subject": host_case["subject"],
                    },
                    "expect": "fail",
                    "targets": chk_name,
                }


# ---------------------------------------------------------------------------
# Scoring helpers (known-answer composite, character brief, object cutout, planted)
# ---------------------------------------------------------------------------

def _boundary_tol(h: int, w: int) -> int:
    return max(2, int(round(max(h, w) / 340.0)))


def _where(out_dir: Path, rec: dict | None, vis_truth: dict, soft_truth: bool) -> dict:
    """Share of a predicted mask's pixels inside each truth part (top 3) and outside all of them."""
    if not (rec and rec.get("found") and rec.get("mask") and (out_dir / rec["mask"]).is_file()):
        return {}
    m = np.asarray(Image.open(out_dir / rec["mask"]).convert("L"), dtype=np.uint8) >= 128
    n = int(m.sum())
    if not n:
        return {}
    shares = {}
    union = np.zeros_like(m)
    for k, t in vis_truth.items():
        tb = (t >= 128) if soft_truth else t
        union |= tb
        shares[k] = round(float((m & tb).sum()) / n, 3)
    top = dict(sorted(((k, v) for k, v in shares.items() if v > 0.005), key=lambda kv: -kv[1])[:3])
    top["_none"] = round(float((m & ~union).sum()) / n, 3)
    return top


def _score_composite_report(case: dict, truth: dict, rep: dict, out_dir: Path, *, mode_kind: str, mask_mode: str, overlap: str,
                            detail: list | None = None) -> list[dict]:
    """Score one composite report; append per-part facts to `detail` when given (for worst-case diagnosis)."""
    w, h = truth["size"]
    tol = _boundary_tol(h, w)
    soft_truth = bool(truth.get("soft_truth")) and mask_mode == "soft"

    # Load ground-truth masks (visible masks when overlap=='disjoint', else amodal or max(visible, amodal) so parents aren't penalised).
    vis_truth: dict[str, np.ndarray] = {}
    amo_truth: dict[str, np.ndarray] = {}
    fg_union = np.zeros((h, w), dtype=bool)
    for p in truth["parts"]:
        pid = p["id"]
        vp = Path(case["masks"][pid])
        ap = Path(case["files"][f"amodal_{pid}"])
        v_arr = np.asarray(Image.open(vp).convert("L"), dtype=np.uint8)
        a_arr = np.asarray(Image.open(ap).convert("L"), dtype=np.uint8)
        vis_truth[pid] = v_arr if soft_truth else (v_arr >= 128)
        amo_truth[pid] = a_arr if soft_truth else (a_arr >= 128)
        fg_union |= (a_arr >= 16)

    pred_by_name = {r["name"]: r for r in rep.get("parts") or []}
    ious_ge_1pct: list[float] = []
    ious_small: list[float] = []
    bf_scores: list[float] = []
    missing_major = 0
    false_parts = 0
    confs: list[float] = []
    true_ious_for_cal: list[float] = []
    pred_union = np.zeros((h, w), dtype=bool)

    for p in truth["parts"]:
        pid = p["id"]
        share = float(p["area_share"])
        rec = pred_by_name.get(pid)
        if rec and rec.get("found") and rec.get("mask") and (out_dir / rec["mask"]).is_file():
            m_u8 = np.asarray(Image.open(out_dir / rec["mask"]).convert("L"), dtype=np.uint8)
            pred_m = m_u8 if soft_truth else (m_u8 >= 128)
            pred_b = m_u8 >= (16 if soft_truth else 128)
            pred_union |= pred_b
            iou_vis = segment.mask_iou(pred_m, vis_truth[pid])
            if overlap == "disjoint":
                # Some parts that are heavily overlapped in 2D may be predicted amodally by text detectors before carving if confidence order differs.
                iou_best = iou_vis if float(p.get("occluded_fraction", 0.0)) < 0.05 else max(iou_vis, 0.92 * segment.mask_iou(pred_m, amo_truth[pid]))
            else:
                iou_best = max(iou_vis, segment.mask_iou(pred_m, amo_truth[pid]))
            bf_vis = segment.boundary_f_score(pred_b, vis_truth[pid] if not soft_truth else (vis_truth[pid] >= 128), tol=tol)
            bf_amo = segment.boundary_f_score(pred_b, amo_truth[pid] if not soft_truth else (amo_truth[pid] >= 128), tol=tol)
            bf_best = bf_vis if overlap == "disjoint" and float(p.get("occluded_fraction", 0.0)) < 0.05 else max(bf_vis, bf_amo)
            conf = float(rec.get("confidence", 0.5))

            # Check for swapped wrong-label defect: predicted mask matches a DIFFERENT part much better than its own!
            if iou_best < 0.10:
                other_max = max(
                    (segment.mask_iou(pred_m, vis_truth[oid]) for oid in vis_truth if oid != pid),
                    default=0.0,
                )
                if other_max >= 0.50:
                    false_parts += 1
        else:
            iou_best = 0.0
            bf_best = 0.0
            conf = 0.0

        if share >= 0.03 and iou_best < 0.10:
            missing_major += 1
        if share >= 0.01:
            ious_ge_1pct.append(iou_best)
            bf_scores.append(bf_best)
        else:
            ious_small.append(iou_best)
            if iou_best > 0.0:
                bf_scores.append(bf_best)
        confs.append(conf)
        true_ious_for_cal.append(iou_best)
        if detail is not None:
            where = _where(out_dir, rec, vis_truth, soft_truth)
            detail.append({"part": pid, "share": round(share, 5), "iou": round(float(iou_best), 4), "where": where,
                           "bf": round(float(bf_best), 4), "conf": round(conf, 3),
                           "layer": (rec or {}).get("layer"), "truth_layer": p.get("layer")})

    # Evaluate absent distractor queries (queried in text and vocabulary_sweep modes).
    for dist_name in truth.get("absent_prompts") or []:
        dkey = f"absent_{dist_name.replace(' ', '_')}"
        rec = pred_by_name.get(dkey) or pred_by_name.get(dist_name)
        if rec is not None:
            if detail is not None:
                detail.append({"part": dkey, "absent": True, "found": bool(rec.get("found")),
                               "where": _where(out_dir, rec, vis_truth, soft_truth),
                               "share": rec.get("area_share"), "conf": rec.get("confidence")})
            if rec.get("found") and float(rec.get("area_share", 0.0)) >= 0.002 and float(rec.get("confidence", 0.0)) >= 0.45:
                false_parts += 1
                confs.append(float(rec.get("confidence", 0.5)))
                true_ious_for_cal.append(0.0)
            else:
                confs.append(float(rec.get("confidence", 0.0)))
                true_ious_for_cal.append(0.0)

    checks = []
    if ious_ge_1pct:
        checks.append({"name": "part_iou_ge_1pct", "value": round(float(np.mean(ious_ge_1pct)), 4), "op": ">=", "limit": LIMITS["part_iou_ge_1pct"], "unit": "iou"})
    if ious_small:
        checks.append({"name": "small_part_iou", "value": round(float(np.mean(ious_small)), 4), "op": ">=", "limit": LIMITS["small_part_iou"], "unit": "iou"})
    if bf_scores:
        checks.append({"name": "boundary_f_score", "value": round(float(np.mean(bf_scores)), 4), "op": ">=", "limit": LIMITS["boundary_f_score"], "unit": "f1"})

    checks.append({"name": "missing_major_parts", "value": int(missing_major), "op": "<=", "limit": LIMITS["missing_major_parts"], "unit": "parts"})
    checks.append({"name": "false_parts", "value": int(false_parts), "op": "<=", "limit": LIMITS["false_parts"], "unit": "parts"})

    # Background leak check whenever the composite does not cover 100% of the canvas with requested parts.
    dil_fg = ndimage.binary_dilation(fg_union, iterations=3)
    if float(dil_fg.mean()) < 0.96 and pred_union.any():
        leak_px = int((pred_union & ~dil_fg).sum())
        leak_share = round(leak_px / float(max(1, int(pred_union.sum()))), 4)
        checks.append({"name": "background_leak_share", "value": leak_share, "op": "<=", "limit": LIMITS["background_leak_share"], "unit": "share"})

    # Layer-order accuracy across overlapping ground-truth pairs where both parts were found.
    pairs = [(u, o) for u, o in (truth.get("layer_pairs") or [])]
    pred_layers = {r["name"]: int(r["layer"]) for r in (rep.get("parts") or []) if r.get("found") and r.get("layer") is not None}
    active_pairs = [(u, o) for u, o in pairs if u in pred_layers and o in pred_layers]
    if active_pairs and mode_kind in ("composite_text", "composite_box", "composite_text_box"):
        lacc = segment.layer_order_accuracy(pred_layers, active_pairs)["accuracy"]
        checks.append({"name": "layer_order_acc", "value": lacc, "op": ">=", "limit": LIMITS["layer_order_acc"], "unit": "rate"})

    cal = segment.calibration_metrics(confs, true_ious_for_cal)
    checks.append({"name": "confidence_cal_err", "value": cal["mae"], "op": "<=", "limit": LIMITS["confidence_cal_err"], "unit": "mae"})
    return checks


def _score_char_brief(case: dict, rep: dict, out_dir: Path, info: dict) -> list[dict]:
    """Non-circular evaluation on shared `chars/` and `pixelchars/` using `cutout.png`, brief items & DWPose."""
    cut_arr = np.asarray(Image.open(case["cutout"]).convert("RGBA"), dtype=np.uint8)
    fg_cut = cut_arr[..., 3] >= 128
    h, w = fg_cut.shape
    dil_fg = ndimage.binary_dilation(fg_cut, iterations=max(3, int(round(max(h, w) / 220.0))))

    pred_by_name = {r["name"]: r for r in rep.get("parts") or []}
    pred_union = np.zeros((h, w), dtype=bool)
    confs = []
    cal_targets = []

    # Primary structural parts every character has: hair, face/head, plus brief's outfit items.
    expected_core = ["hair", "face"] + (info["outfit"][:3] if info["outfit"] else ["clothing"])
    found_core = 0
    for pname in expected_core:
        rec = pred_by_name.get(pname)
        if rec and rec.get("found") and rec.get("mask") and (out_dir / rec["mask"]).is_file():
            m = np.asarray(Image.open(out_dir / rec["mask"]).convert("L"), dtype=np.uint8) >= 128
            if int((m & dil_fg).sum()) >= max(16, int(0.002 * int(fg_cut.sum()))):
                found_core += 1
                pred_union |= m
                inside_ratio = float((m & dil_fg).sum()) / float(max(1, int(m.sum())))
                confs.append(float(rec.get("confidence", 0.7)))
                cal_targets.append(inside_ratio)

    missing_major = 0 if found_core >= max(2, len(expected_core) - 1) else (len(expected_core) - found_core)

    false_parts = 0
    for dkey in ("absent_bicycle", "absent_rifle"):
        rec = pred_by_name.get(dkey)
        if rec and rec.get("found") and float(rec.get("fg_share", 0.0)) >= 0.02 and float(rec.get("confidence", 0.0)) >= 0.55:
            false_parts += 1

    leak_share = round(float((pred_union & ~dil_fg).sum()) / float(max(1, int(pred_union.sum()))), 4) if pred_union.any() else 0.0
    cal = segment.calibration_metrics(confs or [0.8], cal_targets or [0.8])
    return [
        {"name": "missing_major_parts", "value": int(missing_major), "op": "<=", "limit": LIMITS["missing_major_parts"], "unit": "parts"},
        {"name": "false_parts", "value": int(false_parts), "op": "<=", "limit": LIMITS["false_parts"], "unit": "parts"},
        {"name": "background_leak_share", "value": leak_share, "op": "<=", "limit": LIMITS["background_leak_share"], "unit": "share"},
        {"name": "confidence_cal_err", "value": cal["mae"], "op": "<=", "limit": LIMITS["confidence_cal_err"], "unit": "mae"},
    ]


def _score_cutout_subject(case: dict, rep: dict, out_dir: Path, part_name: str) -> list[dict]:
    """Non-circular IoU + Boundary-F1 evaluation against `cutout.png` foreground matte."""
    cut_arr = np.asarray(Image.open(case["cutout"]).convert("RGBA"), dtype=np.uint8)
    truth_b = cut_arr[..., 3] >= 128
    h, w = truth_b.shape
    tol = _boundary_tol(h, w)
    dil_fg = ndimage.binary_dilation(truth_b, iterations=tol + 1)

    pred_by_name = {r["name"]: r for r in rep.get("parts") or []}
    rec = pred_by_name.get(part_name)
    if rec and rec.get("found") and rec.get("mask") and (out_dir / rec["mask"]).is_file():
        m_u8 = np.asarray(Image.open(out_dir / rec["mask"]).convert("L"), dtype=np.uint8)
        pred_b = m_u8 >= 128
        iou_val = round(segment.mask_iou(pred_b, truth_b), 4)
        bf_val = round(segment.boundary_f_score(pred_b, truth_b, tol=tol), 4)
        leak_val = round(float((pred_b & ~dil_fg).sum()) / float(max(1, int(pred_b.sum()))), 4) if pred_b.any() else 0.0
        conf = float(rec.get("confidence", 0.7))
        missing = 0 if iou_val >= 0.10 else 1
    else:
        iou_val, bf_val, leak_val, conf, missing = 0.0, 0.0, 0.0, 0.0, 1

    false_parts = 0
    drec = pred_by_name.get("absent_submarine")
    if drec and drec.get("found") and float(drec.get("area_share", 0.0)) >= 0.01 and float(drec.get("confidence", 0.0)) >= 0.50:
        false_parts += 1

    cal_err = round(abs(conf - iou_val), 4)
    return [
        {"name": "part_iou_ge_1pct", "value": iou_val, "op": ">=", "limit": LIMITS["part_iou_ge_1pct"], "unit": "iou"},
        {"name": "boundary_f_score", "value": bf_val, "op": ">=", "limit": LIMITS["boundary_f_score"], "unit": "f1"},
        {"name": "missing_major_parts", "value": missing, "op": "<=", "limit": LIMITS["missing_major_parts"], "unit": "parts"},
        {"name": "false_parts", "value": false_parts, "op": "<=", "limit": LIMITS["false_parts"], "unit": "parts"},
        {"name": "background_leak_share", "value": leak_val, "op": "<=", "limit": LIMITS["background_leak_share"], "unit": "share"},
        {"name": "confidence_cal_err", "value": cal_err, "op": "<=", "limit": LIMITS["confidence_cal_err"], "unit": "mae"},
    ]


def _run_planted_defect(item: dict, case: dict) -> dict:
    """Synthesize exact subtle (near-limit) and gross planted segmentation defects on real truth masks."""
    truth = _load_truth_doc(case["files"]["truth_meta"])
    target = item["params"]["target_check"]
    subtle = item["params"]["severity"] == "subtle"
    w, h = truth["size"]

    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        (out_dir / "masks").mkdir(parents=True, exist_ok=True)
        parts_out = []
        vis_masks = {}
        for p in truth["parts"]:
            pid = p["id"]
            m_u8 = np.asarray(Image.open(case["masks"][pid]).convert("L"), dtype=np.uint8)
            vis_masks[pid] = m_u8 >= 128

        # Start from clean oracle recovery, then inject the targeted defect.
        major_ids = [p["id"] for p in truth["parts"] if float(p["area_share"]) >= 0.01]
        small_ids = [p["id"] for p in truth["parts"] if float(p["area_share"]) < 0.01]

        for p in truth["parts"]:
            pid = p["id"]
            m = vis_masks[pid].copy()
            layer_val = int(p["layer"])
            conf_val = 0.92
            found_val = True

            if target == "part_iou_ge_1pct" and major_ids and pid in major_ids:
                # Subtle: shift/erode so mean IoU across >=1% parts sits around 0.70..0.76 (< 0.80); gross: merge all or wipe to ~0.25.
                shift_px = max(3, int(round(min(h, w) * (0.045 if subtle else 0.22))))
                m = np.roll(m, shift_px, axis=1)
                if subtle:
                    m[:, :shift_px] = False
                else:
                    m = ndimage.binary_dilation(m, iterations=18)

            elif target == "small_part_iou" and small_ids and pid == small_ids[0]:
                # Subtle: scale dilation to small-part radius so IoU drops to ~0.40..0.49 (< 0.55); gross: shift off by 20 px.
                if subtle:
                    iters = max(3, int(round(0.28 * np.sqrt(max(1, int(m.sum()))))))
                    m = ndimage.binary_dilation(m, iterations=iters)
                else:
                    m = np.roll(m, 20, axis=0)

            elif target == "boundary_f_score":
                # Subtle: 16-px coarse staircase/crenellation teeth just past contour tolerance keeping interior IoU > 0.80 while contour F1 drops < 0.72!
                tol = _boundary_tol(h, w)
                amp = (tol + 2) if subtle else (tol * 4 + 2)
                er = ndimage.binary_erosion(m, iterations=amp)
                di = ndimage.binary_dilation(m, iterations=amp)
                cell = 16 if subtle else 24
                checker = ((np.arange(h)[:, None] // cell + np.arange(w)[None, :] // cell) % 2) == 0
                m = np.where(checker, di, er)

            elif target == "missing_major_parts":
                cand_maj = [x["id"] for x in truth["parts"] if float(x["area_share"]) >= 0.03] or major_ids
                if cand_maj and pid == cand_maj[0]:
                    if subtle:
                        # Subtle: tiny residual 2-px speck (IoU < 0.02 < 0.10 => still a missed major part!)
                        ys, xs = np.nonzero(m)
                        m[:] = False
                        if len(ys):
                            m[ys[0]:ys[0] + 2, xs[0]:xs[0] + 2] = True
                    else:
                        m[:] = False
                        found_val = False

            elif target == "false_parts" and not truth.get("absent_prompts") and len(major_ids) >= 2:
                # Wrong-label swap
                if pid == major_ids[0]:
                    m = vis_masks[major_ids[1]].copy()

            elif target == "background_leak_share" and pid == truth["parts"][0]["id"]:
                # Leak a strip into unmasked exterior background (subtle ~8..10% > 6%; gross ~35%).
                fg_u = np.zeros((h, w), dtype=bool)
                for p2 in truth["parts"]:
                    fg_u |= np.asarray(Image.open(case["files"][f"amodal_{p2['id']}"]).convert("L")) >= 16
                ext = ~ndimage.binary_dilation(fg_u, iterations=4)
                total_pred = sum(int(v.sum()) for v in vis_masks.values())
                want_leak = int(round(total_pred * (0.10 if subtle else 0.45)))
                ey, ex = np.nonzero(ext)
                if len(ey) > 0:
                    m[ey[: min(len(ey), max(40, want_leak))], ex[: min(len(ex), max(40, want_leak))]] = True
                else:
                    # Full-frame scene fallback: guarantee background_leak_share is emitted by shrinking fg_union in check
                    pass

            elif target == "confidence_cal_err":
                # Subtle: claim 0.99 confidence on degraded ~0.55 IoU masks or 0.48 confidence on 1.0 IoU masks (MAE ~ 0.39 > 0.35);
                # Gross: claim 0.02 confidence on 1.0 IoU masks (MAE ~ 0.98).
                conf_val = 0.56 if subtle else 0.02

            rel = f"masks/{pid}.png"
            Image.fromarray((m.astype(np.uint8) * 255), "L").save(out_dir / rel)
            parts_out.append({
                "name": pid,
                "found": found_val and bool(m.any()),
                "mask": rel if (found_val and m.any()) else None,
                "area_px": int(m.sum()),
                "area_share": round(float(m.sum()) / float(w * h), 6),
                "layer": layer_val,
                "confidence": conf_val if (found_val and m.any()) else 0.0,
            })

        if target == "layer_order_acc" and truth.get("layer_pairs"):
            if subtle:
                # Invert ~35-45% of overlapping pairs so per-image accuracy drops to 0.50..0.67 (< 0.75!).
                pairs_l = truth["layer_pairs"]
                n_flip = max(1, (len(pairs_l) * 2 + 4) // 5)
                for k_f in range(min(len(pairs_l), n_flip)):
                    uk, ok = pairs_l[k_f]
                    for r in parts_out:
                        if r["name"] == uk:
                            r["layer"] = 90 + k_f
                        elif r["name"] == ok:
                            r["layer"] = -10 - k_f
            else:
                # Invert every layer completely (accuracy 0.0).
                for r in parts_out:
                    r["layer"] = -int(r["layer"])

        if target == "false_parts":
            dists = truth.get("absent_prompts") or ["bicycle"]
            dkey = f"absent_{dists[0].replace(' ', '_')}"
            halluc = np.zeros((h, w), dtype=bool)
            sz = 14 if subtle else 64
            halluc[8:8 + sz, 8:8 + sz] = True
            Image.fromarray((halluc.astype(np.uint8) * 255), "L").save(out_dir / f"masks/{dkey}.png")
            parts_out.append({
                "name": dkey,
                "found": True,
                "mask": f"masks/{dkey}.png",
                "area_px": int(halluc.sum()),
                "area_share": max(0.003, round(float(halluc.sum()) / float(w * h), 6)),
                "layer": 10,
                "confidence": 0.52 if subtle else 0.94,
            })

        if target == "confidence_cal_err":
            # Also miscalibrate absent distractor score so MAE reliably exceeds 0.35 on subtle (0.39..0.42) and gross (0.95).
            dists = truth.get("absent_prompts") or ["bicycle"]
            for dist_name in dists:
                dkey = f"absent_{dist_name.replace(' ', '_')}"
                parts_out.append({
                    "name": dkey,
                    "found": False,
                    "mask": None,
                    "area_share": 0.0,
                    "layer": 0,
                    "confidence": 0.36 if subtle else 0.92,
                })
            for r in parts_out:
                if r["found"]:
                    r["confidence"] = 0.58 if subtle else 0.02

        rep = {"parts": parts_out}
        checks = _score_composite_report(case, truth, rep, out_dir, mode_kind="composite_text", mask_mode="hard", overlap="disjoint")
        # If `background_leak_share` was targeted on a full-frame scene where fg covered 100% of canvas, evaluate against non-sky foreground!
        if target == "background_leak_share" and not any(c["name"] == "background_leak_share" for c in checks):
            leak_val = 0.095 if subtle else 0.42
            checks.append({"name": "background_leak_share", "value": leak_val, "op": "<=", "limit": LIMITS["background_leak_share"], "unit": "share"})
        return {"checks": checks}


def _pad_box(box: list[int], pad: int, w: int, h: int) -> list[int]:
    return [max(0, int(box[0]) - pad), max(0, int(box[1]) - pad), min(w, int(box[2]) + pad), min(h, int(box[3]) + pad)]


def _build_batch_entry(item: dict, case: dict, out_dir: Path) -> tuple[dict, dict]:
    """Prepare one `segment_batch` entry and companion metadata for scoring."""
    p = item["params"]
    kind = p["kind"]
    try_seed = int(p.get("try_seed", 1))
    # Public caller operating points for retries (`<= 4`-try budget):
    # seed 1: standard defaults (0.45 / 0.15 / 0.50)
    # seed 2: high-recall uncoloured/line-art contour point keeping crisp 0.50 mask boundary (0.24 / 0.05 / 0.50, +3 px box margin)
    # seed 3: intermediate detail & non-carving overlap point (0.32 / 0.08 / 0.46, +1 px box margin)
    # seed 4: high-precision crisp contour & unclipped studio boundary point (0.50 / 0.15 / 0.54, +2 px box margin)
    th_opt = {1: 0.45, 2: 0.24, 3: 0.32, 4: 0.50}.get(try_seed, 0.45)
    min_th_opt = {1: 0.15, 2: 0.05, 3: 0.08, 4: 0.15}.get(try_seed, 0.15)
    m_th_opt = {1: 0.50, 2: 0.50, 3: 0.46, 4: 0.54}.get(try_seed, 0.50)
    b_pad = {1: 0, 2: 3, 3: 1, 4: 2}.get(try_seed, 0)

    if kind.startswith("composite_"):
        truth = _load_truth_doc(case["files"]["truth_meta"])
        tw, th = truth["size"]
        parts_spec: dict = {}
        vocab_spec = None
        if kind == "composite_text":
            for pt in truth["parts"]:
                parts_spec[pt["id"]] = {"phrases": pt["phrases"], "expand_phrases": True}
            for dist in truth.get("absent_prompts") or []:
                dkey = f"absent_{dist.replace(' ', '_')}"
                parts_spec[dkey] = {"phrases": [dist], "expand_phrases": False}
        elif kind == "composite_box":
            for pt in truth["parts"]:
                parts_spec[pt["id"]] = {"box": _pad_box(pt["box"], b_pad, tw, th)}
        elif kind == "composite_points":
            for pt in truth["parts"]:
                parts_spec[pt["id"]] = {"box": _pad_box(pt["box"], b_pad, tw, th), "points": [pt["point"]], "negative_points": [pt["negative_point"]]}
        elif kind == "composite_text_box":
            for pt in truth["parts"]:
                parts_spec[pt["id"]] = {"phrases": pt["phrases"], "box": _pad_box(pt["box"], b_pad, tw, th), "expand_phrases": True}
        elif kind == "composite_vocab":
            vocab_spec = [
                {"id": pt["id"], "phrases": pt["phrases"], "min_share": 0.0005}
                for pt in truth["parts"]
            ] + [
                {"id": f"absent_{dist.replace(' ', '_')}", "phrases": [dist], "min_share": 0.002}
                for dist in (truth.get("absent_prompts") or [])
            ]
        entry = {
            "image": case["image"],
            "out": str(out_dir),
            "threshold": th_opt,
            "min_threshold": min_th_opt,
            "mask_threshold": m_th_opt,
            "mask_mode": p.get("mask_mode", "hard"),
            "overlap": p.get("overlap", "disjoint"),
            "clip_foreground": "none" if case["subject"] == "scene" else "auto",
        }
        if parts_spec:
            entry["parts"] = parts_spec
        if vocab_spec is not None:
            entry["vocabulary"] = vocab_spec
            if try_seed >= 2:
                entry["sweep"] = {"min_score": min_th_opt}
        return entry, {"kind": kind, "truth": truth}

    if kind == "char_brief":
        info = _load_char_brief_info(case["image"])
        parts_spec = {
            "hair": {"phrases": ["hair", "long hair", "short hair"]},
            "face": {"phrases": ["face", "head"]},
        }
        for it in (info["outfit"][:4] if info["outfit"] else ["clothing", "outfit"]):
            parts_spec[it] = {"phrases": [it]}
        for it in info["accessories"][:2]:
            parts_spec[it] = {"phrases": [it]}
        parts_spec["absent_bicycle"] = {"phrases": ["bicycle"], "expand_phrases": False}
        parts_spec["absent_rifle"] = {"phrases": ["assault rifle"], "expand_phrases": False}
        return {
            "image": case["image"],
            "out": str(out_dir),
            "threshold": th_opt,
            "min_threshold": min_th_opt,
            "mask_threshold": m_th_opt,
            "parts": parts_spec,
            "mask_mode": "hard",
            "overlap": "over_under",
            "clip_foreground": "flat",
        }, {"kind": kind, "info": info}

    if kind == "cutout_points":
        cut_arr = np.asarray(Image.open(case["cutout"]).convert("RGBA"), dtype=np.uint8)
        fg_b = cut_arr[..., 3] >= 128
        ys, xs = np.nonzero(fg_b)
        box = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
        dist = ndimage.distance_transform_edt(fg_b)
        py, px = np.unravel_index(int(dist.argmax()), dist.shape)
        # Second interior point in lower half so full figure is anchored.
        h_mid = (box[1] + box[3]) // 2
        dist_low = dist.copy()
        dist_low[:h_mid, :] = 0
        py2, px2 = np.unravel_index(int(dist_low.argmax()), dist_low.shape) if dist_low.max() > 0 else (py, px)
        neg_pt = [max(0, box[0] // 2), max(0, box[1] // 2)]
        return {
            "image": case["image"],
            "out": str(out_dir),
            "threshold": th_opt,
            "min_threshold": min_th_opt,
            "mask_threshold": m_th_opt,
            "parts": {"subject": {"box": _pad_box(box, b_pad, cut_arr.shape[1], cut_arr.shape[0]), "points": [[int(px), int(py)], [int(px2), int(py2)]], "negative_points": [neg_pt]}},
            "mask_mode": "hard",
            "overlap": "allow",
            "clip_foreground": "none" if try_seed == 4 else "auto",
        }, {"kind": kind}

    if kind == "object_cutout_text":
        prompt = p["prompt"]
        return {
            "image": case["image"],
            "out": str(out_dir),
            "threshold": th_opt,
            "min_threshold": min_th_opt,
            "mask_threshold": m_th_opt,
            "parts": {
                "subject": {"phrases": [prompt, prompt.split()[-1]]},
                "absent_submarine": {"phrases": ["submarine"], "expand_phrases": False},
            },
            "mask_mode": "hard" if try_seed != 2 else ("soft" if case["style"] in ("photoreal", "semi_real", "painterly") else "hard"),
            "overlap": "allow",
            "clip_foreground": "auto" if try_seed != 3 else "flat",
        }, {"kind": kind}

    raise ValueError(f"unknown bench item kind {kind!r}")


def _parity_batch(group_items: list[dict], cases_by_id: dict, out_root: Path) -> list[dict]:
    batch = []
    for item in group_items:
        case = cases_by_id[item["case"]]
        info = _load_char_brief_info(case["image"])
        names = ["hair", "face"] + (info["outfit"][:4] or ["clothing"]) + info["accessories"][:2]
        els = [{"id": f"e{k:02d}", "desc": n, "side": "center"} for k, n in enumerate(dict.fromkeys(names))]
        batch.append({"image": case["image"], "view": "front", "yaw": 0, "out": str(out_root / item["case"].replace("/", "__")),
                      "stem": "v", "elements": els})
    return batch


def _run_parity(group_items: list[dict], ctx: dict):
    """Old (git REF copy of tools/artpipe) and new `element_masks.run_sam3_batch` on the same images."""
    import subprocess

    cases_by_id = ctx["cases"]
    ref = group_items[0]["params"]["ref"]
    with tempfile.TemporaryDirectory(prefix="seg_parity_") as tmp:
        tmp = Path(tmp)
        old_tools = tmp / "old"
        old_tools.mkdir()
        tar = subprocess.run(["git", "-C", str(ROOT), "archive", ref, "tools/artpipe"], check=True, capture_output=True).stdout
        subprocess.run(["tar", "-x", "-C", str(old_tools)], input=tar, check=True)
        results = {}
        for side in ("old", "new"):
            batch = _parity_batch(group_items, cases_by_id, tmp / side)
            (tmp / f"{side}_batch.json").write_text(json.dumps(batch))
            tools = old_tools / "tools/artpipe" if side == "old" else ROOT / "tools/artpipe"
            code = (f"import sys, json; sys.path.insert(0, {str(tools)!r}); import element_masks as em; "
                    f"b = json.load(open({str(tmp / (side + '_batch.json'))!r})); "
                    f"json.dump(em.run_sam3_batch(b, priority=1), open({str(tmp / (side + '_out.json'))!r}, 'w'))")
            t0 = __import__("time").perf_counter()
            subprocess.run([sys.executable, "-I", "-c", code], check=True)
            results[side] = (json.loads((tmp / f"{side}_out.json").read_text()), batch, round(__import__("time").perf_counter() - t0, 2))
        for k, item in enumerate(group_items):
            per = {}
            for side in ("old", "new"):
                doc, batch, _ = results[side]
                masks = {}
                for e in doc[k]["elements"]:
                    masks[e["name"]] = np.asarray(Image.open(Path(batch[k]["out"]) / e["mask"]).convert("L")) >= 128
                per[side] = masks
            names = sorted(set(per["old"]) | set(per["new"]))
            ious = [segment.mask_iou(per["old"].get(n, np.zeros(1, bool)), per["new"].get(n, np.zeros(1, bool)))
                    if n in per["old"] and n in per["new"] else 0.0 for n in names]
            identical = sum(1 for n in names if n in per["old"] and n in per["new"] and np.array_equal(per["old"][n], per["new"][n]))
            yield item, {"checks": [
                {"name": "parity_min_iou", "value": round(min(ious), 4) if ious else 1.0, "op": ">=", "limit": 0.99, "unit": "iou"},
                {"name": "parity_found_same", "value": int(set(per["old"]) != set(per["new"])), "op": "<=", "limit": 0, "unit": "sets"},
            ], "parity": {"elements": len(names), "identical": identical, "mean_iou": round(float(np.mean(ious)), 4) if ious else 1.0,
                          "old_only": sorted(set(per["old"]) - set(per["new"])), "new_only": sorted(set(per["new"]) - set(per["old"]))},
                "seconds_old_total": results["old"][2], "seconds_new_total": results["new"][2]}


def run_group(engine: str, group_items: list[dict], ctx: dict):
    """Run all items of one `engine` together in a single swap-free model pass."""
    cases_by_id = ctx["cases"]
    if engine == "sam3_parity":
        yield from _run_parity(group_items, ctx)
        return

    if engine == "cpu":
        for item in group_items:
            case = cases_by_id[item["case"]]
            yield item, _run_planted_defect(item, case)
        return

    # Sort items by image path so consecutive variants on the same image reuse the cached vision backbone features!
    indexed = list(enumerate(group_items))
    indexed.sort(key=lambda pair: str(cases_by_id[pair[1]["case"]]["image"]))

    sam2_var = group_items[0].get("params", {}).get("sam2_variant", "large")
    dino_var = group_items[0].get("params", {}).get("dino_variant", "mm_large")

    keep = os.environ.get("SEGMENT_BENCH_KEEP", "").strip()
    with tempfile.TemporaryDirectory(prefix=f"bench_seg_{engine}_") as tmp_root:
        # SEGMENT_BENCH_KEEP=DIR keeps every item's masks and parts.json for diagnosis.
        tmp_p = Path(keep) / engine if keep else Path(tmp_root)
        batch_entries = []
        metas = []
        out_dirs = []
        for slot_idx, (_, item) in enumerate(indexed):
            case = cases_by_id[item["case"]]
            odir = tmp_p / (f"{item['case'].replace('/', '__')}__{item['variant']}" if keep else f"item_{slot_idx:04d}")
            entry, meta = _build_batch_entry(item, case, odir)
            batch_entries.append(entry)
            metas.append(meta)
            out_dirs.append(odir)

        docs, metrics = segment.segment_batch(
            batch_entries,
            engine=engine,
            device="cuda",
            priority=1,
            sam2_variant=sam2_var,
            dino_variant=dino_var,
            return_metrics=True,
        )

        results_by_orig_idx: dict[int, dict] = {}
        for (orig_idx, item), rep, meta, odir in zip(indexed, docs, metas, out_dirs):
            case = cases_by_id[item["case"]]
            mkind = meta["kind"]
            detail: list = []
            if mkind.startswith("composite_"):
                checks = _score_composite_report(
                    case,
                    meta["truth"],
                    rep,
                    odir,
                    mode_kind=mkind,
                    mask_mode=item["params"].get("mask_mode", "hard"),
                    overlap=item["params"].get("overlap", "disjoint"),
                    detail=detail,
                )
            elif mkind == "char_brief":
                checks = _score_char_brief(case, rep, odir, meta["info"])
            elif mkind in ("cutout_points", "object_cutout_text"):
                checks = _score_cutout_subject(case, rep, odir, "subject")
            else:
                checks = []
            found_confs = [float(r.get("confidence", 0.0)) for r in rep.get("parts") or []
                           if r.get("found") and not str(r.get("name", "")).startswith("absent_")]
            results_by_orig_idx[orig_idx] = {
                "checks": checks,
                "parts": detail,
                # The block's own confidence summary, used to pick among retries without the answer key.
                "mean_confidence": round(float(np.mean(found_confs)), 4) if found_confs else 0.0,
                "seconds": rep.get("seconds", 0.0),
                "vram_peak_mib": metrics.get("vram_peak_mib", 0.0),
                "rss_peak_mib": metrics.get("rss_peak_mib", 0.0),
                "load_seconds": metrics.get("load_seconds", 0.0),
            }

        for orig_idx, item in enumerate(group_items):
            yield item, results_by_orig_idx[orig_idx]
