"""Block bench suite for Building Block 6 (`repaint`, including `extend`).

Known answers (`data/artpipe/validation/repaint_cases`, built by `build_cases.py`): 112 cases, 8 styles x 7 regimes
x 2 subjects (subject pairs rotate). Inpaint cases erase the mask of an intact image and ask for it back; extend
cases crop a band off one or two sides and ask for it back. The intact image is the answer.

- Model items: one render per (engine, case, seed). Seeds 17, 29, 41, 53 are adaptive: a later seed renders only
  if every earlier seed of that case failed (`retry`). Renders live in a store keyed by render inputs, so a check
  change re-scores without re-rendering. Each engine group runs in leased Artpipe runs of at most
  `MAX_JOBS_PER_RUN` jobs at `--priority 1`, one broker lease per run, no model swaps inside a run.
- Controls (`role: control`, CPU): the known answer pasted through the block's own paste mask. Clean pool for
  check validation (false fails).
- Plants (CPU): 12 per check, each a known-bad edit of a control that only that check should catch:
  outside_changed, seam (step at the mask edge), backdrop_patch_share, detached_island_px, foreign_share,
  detail_surge, extend_seam, grey_fill_share, tile_repeat_score, restoration_cosine (wrong content).
- Paste checks reference the known answer (not the erased input), so they measure what the paste did against
  what should be there; the deciding `seam` is the exception: it measures the output's continuity across the
  mask edge against the input's outside band (`seam_band(..., ref_outer=True)`), and the old known-answer seam
  is kept as advisory `seam_known`. restoration_cosine is DINOv3 ViT-L crop cosine to the answer (CPU, cached).
- Studies (`REPAINT_STUDY`): measured choice of step defaults (strength, match_edge, extend prefill).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
if str(ROOT / "tools" / "artpipe") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools" / "artpipe"))

import dircheck  # noqa: E402
import paths as art_paths  # noqa: E402
import repaint  # noqa: E402

BLOCK = "repaint"
PARALLEL = {"cpu"}  # model groups run serially, one broker lease at a time
MAX_JOBS_PER_RUN = 60  # at <= 45 s per job a run stays inside one 45-minute lease (rule: <= 100 jobs)
SEEDS = (17, 29, 41, 53)
PLANTS_PER_CHECK = 12
# Bump when a change alters rendered pixels (graph, crop, scale or paste). Scoring changes re-score stored renders.
RENDER_VERSION = 1
SCORER_DEVICE = "cpu"
BENCH_ENGINES = ("sdxl", "klein", "anime", "zimage")

CODE = (
    "tools/artpipe/repaint.py",
    "tools/artpipe/capabilities/repaint/plan.py",
    "tools/artpipe/capabilities/repaint/run.py",
    "workflows/artpipe/engines.json",
)

RULE = {
    "kind": "model",
    "single": 0.70,
    "within": 0.95,
    "group_min": 0.75,
    "catch": 0.90,
    "false_fail": 0.10,
    "advisory_unvalidated": True,  # a check that misses catch/false-fail in this run is reported, not deciding
}

# Checks that missed the validation bar on the CPU bench (controls + plants), so they may not decide in model-only
# runs either. restoration_cosine (DINOv3 crop cosine to the known answer) misses wrong content in thin masks,
# where the sliver is a small share of the crop (thin-long plants 0.86-0.90; controls >= 0.996). See REPORT.md.
# restoration_cosine (DINOv3, context and tight crops) catches 11/12 wrong-content plants against known-answer
# controls, but on model outputs it overlaps the plants (plants 0.22-0.90, SDXL redraws median 0.84): an erased
# region has no single right content, so it reports restore similarity and does not decide. seam_known is the
# old seam against the known answer, kept for comparison.
ADVISORY = ("restoration_cosine", "seam_known")

# Initial limits from OPERATIONS.md §4.6 (calibrated after baseline measurements).
# Initial limits (OPERATIONS.md 4.6 and repaint.PASTE_LIMITS); calibrated on the bench, see REPORT.md.
CALIBRATED_LIMITS = {
    "seam": 3.5,  # 4.0 caught 21/24 plants incl. +/-16-level tone steps; 3.5 catches 22/24 with 1/80 controls
    "backdrop_patch_share": 0.025,
    "detached_island_px": 900,
    "foreign_share": 0.055,
    "detail_surge": 1.80,
    "extend_seam": 1.35,
    "grey_fill_share": 0.12,
    "tile_repeat_score": 0.55,
    "restoration_cosine": 0.85,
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
        "why": "Smooth gradients, visible brushwork, crisp cel/ink lines, flat vector fills and pixel grids fail differently on boundary seams, detail surge and colour drift.",
    },
    {
        "name": "subject",
        "values": ["character", "object", "scene"],
        "why": "Characters test silhouette/hair continuity, isolated objects test backdrop holes and floating islands, and full-bleed scenes test continuous perspective/texture extension.",
    },
    {
        "name": "regime",
        "values": [
            "small_detail",
            "large_region",
            "thin_long",
            "touching_edge",
            "crossing_hair_soft_alpha",
            "extend_1side",
            "extend_2sides",
        ],
        "why": "Covers high-zoom small patches, large structural holes, high-aspect slivers, border-clamped context windows, soft-alpha hair/frond cutouts, and 1- or 2-side outpaint.",
    },
    {
        "name": "selection_mode",
        "values": ["mask", "box", "pad"],
        "why": "Exercises organic grayscale masks, pixel bounding boxes and canvas-extension pad margins.",
    },
    {
        "name": "alpha_mode",
        "values": ["opaque_rgb", "rgba_soft_cutout"],
        "why": "Verifies both opaque RGB canvases and straight-RGBA cutouts with fractional alpha edges (preventing black-matte VAE bleed and preserving exact source alpha).",
    },
    {
        "name": "engine",
        "values": ["sdxl", "klein", "anime", "zimage"],
        "why": "Compares native latent inpaint/extend (sdxl, anime, zimage Fun ControlNet) against emulated crop-edit-paste and reflect-padded canvas edit (klein).",
    },
    {
        "name": "seed",
        "values": list(SEEDS),
        "why": "Single-seed rate is the bar's first number; adaptive retries measure whether failures are seed noise (fixed by retrying) or systematic (no seed fixes them).",
    },
    {
        "name": "strength / amount",
        "values": ["default", 1.0, 0.75],
        "why": "Study `inpaint_defaults`: the native inpaint graph switches node (VAEEncodeForInpaint vs SetLatentNoiseMask) at amount 0.8; targets redraws that come back darker or flat (restoration, seam).",
    },
    {
        "name": "match_edge",
        "values": [0, 8],
        "why": "Study `inpaint_defaults`: colour matching at the mask edge targets seam steps where the redraw drifts in tone.",
    },
    {
        "name": "extend prefill",
        "values": ["default", "reflect", "edge"],
        "why": "Study `extend_prefill`: what fills the new band before denoising targets grey fill and seams at the join.",
    },
    {
        "name": "feather / overlap",
        "values": ["block default (paste.json)", "planted seam"],
        "why": "The paste band is where seams appear; scoring reads the geometry the step used so outside_changed and the seam band measure the real paste support.",
    },
    {
        "name": "mask size and shape",
        "values": ["small blob", "large region", "thin and long", "touching an edge", "crossing soft alpha"],
        "why": "Context crop and work-area scaling change with mask size and aspect; edges clamp the crop; soft alpha tests exact alpha preservation.",
    },
    {
        "name": "extend sides",
        "values": ["1 side (each of 4 rotated)", "2 sides (opposite or adjacent)"],
        "why": "Adjacent sides create a corner the model must invent; opposite sides test symmetric padding and aspect change.",
    },
    {
        "name": "support_mode",
        "values": ["native_inpaint", "native_extend", "emulated_inpaint", "emulated_extend"],
        "why": "Separates native masked latent denoising from emulated full-crop reference editing across inpaint and extend.",
    },
]

PLANT_TYPES = (
    ("plant_outside_leak", "outside_changed", "inpaint"),
    ("plant_seam", "seam", "inpaint"),
    ("plant_seam_subtle", "seam", "inpaint"),
    ("plant_backdrop_patch", "backdrop_patch_share", "inpaint"),
    ("plant_detached_island", "detached_island_px", "inpaint"),
    ("plant_foreign_colour", "foreign_share", "inpaint"),
    ("plant_detail_surge", "detail_surge", "inpaint"),
    ("plant_extend_seam", "extend_seam", "extend"),
    ("plant_grey_fill", "grey_fill_share", "extend"),
    ("plant_repeated_tile", "tile_repeat_score", "extend"),
    ("plant_wrong_content", "restoration_cosine", "both"),
)


def _support_mode(engine: str, mode: str) -> str:
    native = engine in repaint.NATIVE_EXTEND_ENGINES if mode == "extend" else engine in repaint.NATIVE_INPAINT_ENGINES
    return f"{'native' if native else 'emulated'}_{mode}"


def _case_supported(engine: str, mode: str) -> bool:
    """zimage has no extend (engines.json: U, use sdxl); planning rejects it, which a unit test covers."""
    return not (mode == "extend" and engine not in repaint.NATIVE_EXTEND_ENGINES + repaint.EMULATED_ENGINES)


def _deep_fg(truth_rgba: np.ndarray, core: np.ndarray) -> np.ndarray:
    """Known-answer subject pixels under `core`, at least 4 px from any backdrop-coloured or transparent pixel."""
    from scipy import ndimage as ndi

    vis = _composite_for_dino(truth_rgba)[..., :3].astype(np.int16)
    border = np.concatenate([vis[:4].reshape(-1, 3), vis[-4:].reshape(-1, 3), vis[:, :4].reshape(-1, 3),
                             vis[:, -4:].reshape(-1, 3)])
    bg = np.median(border, axis=0)
    fg = (np.abs(vis - bg).max(axis=-1) > 24) & (truth_rgba[..., 3] >= 250)
    return ndi.binary_erosion(fg, iterations=4) & core


def _case_facts(case: dict) -> dict:
    """Visible share of the mask (alpha) and deep subject pixels under its core, cached per case file digest."""
    import hashlib

    key = hashlib.sha256((_file_digest(case["files"]["truth"]) + _file_digest(case["masks"]["target"])).encode()).hexdigest()[:20]
    cache = art_paths.runtime_home / "output/blocks/repaint/case_facts" / f"{key}.json"
    if cache.is_file():
        return json.loads(cache.read_text())
    from scipy import ndimage as ndi

    _, truth, mask = _load_case_arrays(case)
    m = mask > 127
    core = ndi.binary_erosion(m, iterations=12)
    out = {"visible_share": round(float((truth[..., 3][m] >= 128).mean()) if m.any() else 0.0, 4),
           "deep_fg_px": int(_deep_fg(truth, core).sum())}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out))
    return out


def _max_rank() -> int:
    """REPAINT_SEEDS=1 renders only the first seed (a baseline before limits are calibrated); default 4."""
    import os

    return max(1, min(len(SEEDS), int(os.environ.get("REPAINT_SEEDS") or len(SEEDS)))) - 1


# Parameter studies (REPAINT_STUDY=name): first seed only, every 4th inpaint case (or every extend case for
# extend studies), so a default is chosen from measurement. Each entry: (mode, {step overrides}).
STUDIES = {
    "inpaint_defaults": [("inpaint", {"strength": 1.0}), ("inpaint", {"strength": 0.75}),
                         ("inpaint", {"match_edge": 8})],
    "extend_prefill": [("extend", {"prefill": "reflect"}), ("extend", {"prefill": "edge"})],
    # Plain SDXL checkpoints are not inpainting models: denoise the encoded pixels under the mask instead
    # (VAEEncodeForInpaint at strength 1.0 gave 20-70 dE seams), with and without a differential-diffusion ramp.
    "inpaint_latent": [("inpaint", {"inpaint_latent": "noise_mask", "strength": 1.0}),
                       ("inpaint", {"differential": 16, "strength": 1.0}),
                       ("inpaint", {"differential": 32, "strength": 1.0})],
    # Emulated edit engines redraw the whole crop (Klein seed 1: median seam 25 dE, 3/112) and keep a reflected
    # band as a mirror (tile_repeat 29/32): colour matching at the edge, a wider feather, and grey prefill.
    "emulated_fix": [("inpaint", {"match_edge": 8}), ("inpaint", {"match_edge": 8, "feather": 24}),
                     ("extend", {"prefill": "grey"})],
    # Wider ramps (32 px beat 16 px: 10/20 vs 5/20 at seed 1).
    # Real inpainting paths on SDXL vs the differential default (explicit components; differential off).
    "sdxl_inpaint_methods": [
        ("inpaint", {}), ("extend", {}),  # block defaults: the same renders the full bench reuses
        ("inpaint", {"differential": 0, "strength": 1.0, "inpaint_model": "sdxl-inpaint-01/diffusion_pytorch_model.fp16.safetensors"}),
        ("inpaint", {"differential": 0, "strength": 1.0, "inpaint_controlnet": "xinsir-union-promax"}),
        ("extend", {"inpaint_model": "sdxl-inpaint-01/diffusion_pytorch_model.fp16.safetensors", "strength": 1.0}),
        ("extend", {"inpaint_controlnet": "xinsir-union-promax", "strength": 1.0}),
    ],
    # Klein in its own latent under a noise mask instead of the crop edit (crop edit: median seam 25 dE).
    "klein_latent": [("inpaint", {"latent_mask": True, "differential": 32}),
                     ("extend", {"latent_mask": True, "differential": 32}),
                     ("extend", {"latent_mask": True, "differential": 32, "prefill": "reflect"})],
    "sdxl_promax": [("inpaint", {"differential": 0, "strength": 1.0, "inpaint_controlnet": "xinsir-union-promax"}),
                    ("extend", {"inpaint_controlnet": "xinsir-union-promax", "strength": 1.0})],
    # ProMax alone left hard-mask seams (inpaint 9/20 vs differential 13/20); combine it with the ramp.
    "sdxl_promax_diff": [("inpaint", {"differential": 32, "strength": 1.0, "inpaint_controlnet": "xinsir-union-promax"})],
    # Inpainting UNet with a soft (differential) mask instead of its hard one: its seam failures were mask-edge steps.
    "sdxl_unet_diff": [("inpaint", {"differential": 32, "strength": 1.0,
                                    "inpaint_model": "sdxl-inpaint-01/diffusion_pytorch_model.fp16.safetensors"})],
    # Klein copied its reference latent (grey or mirrored prefill, backdrop patches): masked latent without it.
    # Klein extend without the reference followed the prefill (grey stayed grey): same with a reflected prefill.
    "klein_noref_reflect": [("extend", {"latent_mask": True, "differential": 32, "source_reference": False,
                                        "prefill": "reflect"})],
    "klein_noref": [("inpaint", {"latent_mask": True, "differential": 32, "source_reference": False}),
                    ("extend", {"latent_mask": True, "differential": 32, "source_reference": False})],
    "differential_width": [("inpaint", {"differential": 48, "strength": 1.0}),
                           ("inpaint", {"differential": 64, "strength": 1.0}),
                           ("inpaint", {"differential": 32, "strength": 1.0})],
}


def _study_items(rp_cases: list[dict], name: str):
    for eng in BENCH_ENGINES:
        for mode, over in STUDIES[name]:
            pool = [c for c in rp_cases if c["props"]["mode"] == mode]
            if mode == "inpaint":
                pool = pool[::4]
            elif name in ("emulated_fix", "sdxl_inpaint_methods", "klein_latent", "sdxl_promax", "klein_noref", "klein_noref_reflect"):
                pool = pool[::2]
            for c in pool:
                if not _case_supported(eng, mode):
                    continue
                tag = ",".join(f"{k}={v}" for k, v in sorted(over.items()))
                yield {"case": c["id"], "variant": f"{eng}_{c['props']['regime']}@{tag}", "engine": eng,
                       "seed": SEEDS[0], "expect": "pass",
                       "params": {"mode": mode, "regime": c["props"]["regime"], "overrides": over,
                                  "render_version": RENDER_VERSION},
                       "vars": {"style": c["style"], "subject": c["subject"], "regime": c["props"]["regime"],
                                "engine": eng, "study": tag}}


def items(cases: list[dict], ctx: dict):
    import os

    del ctx
    rp_cases = [c for c in cases if c.get("set") == "repaint_cases"]
    if not rp_cases:
        return
    if os.environ.get("REPAINT_STUDY"):
        yield from _study_items(rp_cases, os.environ["REPAINT_STUDY"])
        return

    # 1. Model items: every case at the first seed; later seeds are retries (`retry` = rank) that run only
    #    while every earlier seed of that case failed, so the within-4-seeds rate costs only the failures.
    for eng in BENCH_ENGINES:
        for c in rp_cases:
            props = c["props"]
            mode = props["mode"]
            if not _case_supported(eng, mode):
                continue
            sup = _support_mode(eng, mode)
            for rank, seed in enumerate(SEEDS[: _max_rank() + 1]):
                item = {
                    "case": c["id"],
                    "variant": f"{eng}_{props['regime']}",
                    "engine": eng,
                    "seed": seed,
                    "expect": "pass",
                    "params": {"mode": mode, "selection_mode": props["selection_mode"], "regime": props["regime"],
                               "render_version": RENDER_VERSION},
                    "vars": {
                        "style": c["style"],
                        "subject": c["subject"],
                        "regime": props["regime"],
                        "selection_mode": props["selection_mode"],
                        "alpha_mode": props["alpha_mode"],
                        "engine": eng,
                        "support_mode": sup,
                    },
                }
                if rank:
                    item["retry"] = rank
                yield item

    # 2. Controls: the known answer pasted through the block's own paste mask (a perfect redraw). Every
    #    paste check must pass these; they are the clean set for check validation (catch >= 90%, false <= 10%).
    for c in rp_cases:
        yield {"case": c["id"], "variant": "control_truth", "engine": "cpu", "expect": "pass", "role": "control",
               "params": {"control": "truth"}, "vars": {}}

    # 3. CPU planted known-bad defects (12 per check), spread over styles and subjects. A plant must be
    #    visible to count: inside-mask plants use cases whose mask is mostly visible (alpha), and backdrop
    #    patches need enough deep subject pixels of the known answer under the mask to land on.
    inpaint_pool = [c for c in rp_cases if c["props"]["mode"] == "inpaint"]
    extend_pool = [c for c in rp_cases if c["props"]["mode"] == "extend"]
    facts = {c["id"]: _case_facts(c) for c in inpaint_pool}
    visible_pool = [c for c in inpaint_pool if facts[c["id"]]["visible_share"] >= 0.5]
    patch_pool = [c for c in visible_pool if facts[c["id"]]["deep_fg_px"] >= 600]
    island_pool = [c for c in inpaint_pool if c["subject"] in ("character", "object")]
    for plant_name, target_check, domain in PLANT_TYPES:
        if plant_name == "plant_backdrop_patch":
            pool = patch_pool
        elif plant_name == "plant_detached_island":
            pool = island_pool
        elif domain == "inpaint" or (domain == "both" and plant_name != "plant_wrong_content"):
            pool = visible_pool
        elif plant_name == "plant_wrong_content":
            pool = visible_pool + extend_pool
        else:
            pool = extend_pool
        if not pool:
            continue
        offset = sum(map(ord, plant_name)) % len(pool)  # deterministic (str hash is salted per process)
        stride = max(1, len(pool) // PLANTS_PER_CHECK)
        picked = []
        for k in range(len(pool)):
            cand = pool[(offset + k * stride) % len(pool)]
            if cand not in picked:
                picked.append(cand)
            if len(picked) == PLANTS_PER_CHECK:
                break
        for idx, c in enumerate(picked):
            yield {
                "case": c["id"],
                "variant": f"{plant_name}_{idx:02d}",
                "engine": "cpu",
                "expect": "fail",
                "targets": target_check,
                "params": {"plant": plant_name, "plant_index": idx},
                "vars": {},
            }


def _composite_for_dino(rgba: np.ndarray) -> np.ndarray:
    """Composite straight RGBA over neutral grey (232,232,232) -> RGBA opaque for DINOv3 perceptual comparison."""
    if rgba[..., 3].min() == 255:
        return rgba
    a = rgba[..., 3:4].astype(np.float32) / 255.0
    rgb = np.clip(np.rint(rgba[..., :3].astype(np.float32) * a + 232.0 * (1.0 - a)), 0, 255).astype(np.uint8)
    return np.concatenate([rgb, np.full(rgba.shape[:2] + (1,), 255, dtype=np.uint8)], axis=-1)


def _eval_crops(after_rgba: np.ndarray, truth_rgba: np.ndarray, mask_u8: np.ndarray, props: dict) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return 1 or 2 tight restored-region RGBA crop pairs `(after_crop, truth_crop)` for DINOv3 similarity."""
    aft_vis = _composite_for_dino(after_rgba)
    tru_vis = _composite_for_dino(truth_rgba)
    h, w = truth_rgba.shape[:2]

    if props["mode"] == "extend":
        l_p, t_p, r_p, b_p = props["pad"]
        ctx = max(64, max(props["pad"]))  # the band plus as much source context (thin flat bands were unstable)
        pairs = []
        if l_p > 0:
            x1 = min(w, l_p + ctx)
            pairs.append((aft_vis[:, :x1], tru_vis[:, :x1]))
        if r_p > 0:
            x0 = max(0, w - r_p - ctx)
            pairs.append((aft_vis[:, x0:], tru_vis[:, x0:]))
        if t_p > 0:
            y1 = min(h, t_p + ctx)
            pairs.append((aft_vis[:y1, :], tru_vis[:y1, :]))
        if b_p > 0:
            y0 = max(0, h - b_p - ctx)
            pairs.append((aft_vis[y0:, :], tru_vis[y0:, :]))
        return pairs or [(aft_vis, tru_vis)]

    # The mask's box with 25% context (at least 96 px): DINOv3 judges the redraw in its surroundings. Greying
    # the context out (the first version) made thin and flat masks near-uniform crops whose embeddings are
    # unstable: the known answer itself scored 0.65 there.
    m_im = Image.fromarray(mask_u8, "L")
    x0, y0, x1, y1 = repaint.box(m_im, context=0.25, minimum=96)
    # Plus a tight crop (5% context, at least 48 px): in thin masks the context crop is mostly unchanged
    # pixels and missed wrong content. The score is the lower cosine of the two.
    tx0, ty0, tx1, ty1 = repaint.box(m_im, context=0.05, minimum=48)
    return [(aft_vis[y0:y1, x0:x1], tru_vis[y0:y1, x0:x1]), (aft_vis[ty0:ty1, tx0:tx1], tru_vis[ty0:ty1, tx0:tx1])]


def _batch_dinov3_cosines(crop_lists: list[list[tuple[np.ndarray, np.ndarray]]]) -> list[float]:
    if not crop_lists:
        return []
    weights = dircheck.find_dinov3_weights(art_paths.runtime_home) or dircheck.find_dinov3_weights()
    if weights is None:
        raise FileNotFoundError("Missing models/clip_vision/dino_v3_vit_l.safetensors")
    flat_imgs = []
    counts = []
    for plist in crop_lists:
        counts.append(len(plist))
        for aft_crop, tru_crop in plist:
            flat_imgs.append(aft_crop)
            flat_imgs.append(tru_crop)
    # CPU by explicit choice: the scorer must not compete with ComfyUI for VRAM or depend on what is free.
    # Embeddings are cached on disk by crop bytes (truth crops repeat for every engine, seed and plant).
    import hashlib

    cache_dir = art_paths.runtime_home / "output/blocks/repaint/dino_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    keys = [hashlib.sha256(np.ascontiguousarray(im).tobytes() + str(im.shape).encode()).hexdigest()[:24]
            for im in flat_imgs]
    embs = [None] * len(flat_imgs)
    todo = []
    for i, k in enumerate(keys):
        f = cache_dir / f"{k}.npy"
        if f.is_file():
            embs[i] = np.load(f)
        else:
            todo.append(i)
    uniq = list(dict.fromkeys(keys[i] for i in todo))
    first = {keys[i]: i for i in reversed(todo)}
    imgs = [flat_imgs[first[k]] for k in uniq]
    for j in range(0, len(imgs), 48):  # batches of 48 keep memory flat
        out, _ = dircheck._compute_dinov3_embeddings(imgs[j : j + 48], weights, device_pref=SCORER_DEVICE)
        for k, e in zip(uniq[j : j + 48], out):
            np.save(cache_dir / f"{k}.npy", e)
    for i in todo:
        embs[i] = np.load(cache_dir / f"{keys[i]}.npy")
    embs = np.stack(embs)
    out = []
    cursor = 0
    for cnt in counts:
        sims = []
        for _ in range(cnt):
            e_a = embs[cursor]
            e_t = embs[cursor + 1]
            sims.append(float(np.dot(e_a, e_t)))
            cursor += 2
        out.append(min(sims) if sims else 0.0)
    return out


def _score_output(
    after_rgba: np.ndarray,
    before_rgba: np.ndarray,
    truth_rgba: np.ndarray,
    hard_mask_u8: np.ndarray,
    paste_mask_u8: np.ndarray,
    props: dict,
    dino_cos: float,
    ref_rgba: np.ndarray | None = None,
    geometry: dict | None = None,
) -> list[dict]:
    """`geometry` is the step's paste.json (overlap, feather); plants use overlap 0 and the default feather."""
    lim = CALIBRATED_LIMITS
    mode = props["mode"]
    checks = []
    geometry = geometry or {}

    if mode == "extend":
        pad = tuple(props["pad"])
        margins_pos = [n for n in pad if n > 0]
        feather_px = int(geometry.get("feather", min(24, min(margins_pos)) if margins_pos else 0))
        ec = repaint.extend_check(
            after_rgba,
            before_rgba,
            pad,
            overlap=int(geometry.get("overlap", 0)),
            feather=feather_px,
            limits={k: lim[k] for k in repaint.EXTEND_LIMITS if k in lim},
        )
        checks.append({"name": "outside_changed", "value": int(ec["outside_changed"]), "op": "==", "limit": 0, "unit": "px"})
        checks.append({"name": "extend_seam", "value": round(float(ec["extend_seam_ratio"]), 4), "op": "<=",
                       "limit": lim["extend_seam"], "unit": "ratio"})
        checks.append(
            {
                "name": "grey_fill_share",
                "value": round(float(ec["grey_fill_share"]), 4),
                "op": "<=",
                "limit": lim["grey_fill_share"],
                "unit": "share",
            }
        )
        checks.append(
            {
                "name": "tile_repeat_score",
                "value": round(float(ec["tile_repeat_score"]), 4),
                "op": "<=",
                "limit": lim["tile_repeat_score"],
                "unit": "ncc",
            }
        )
    else:
        # Before-referenced paste checks compare with the known answer: the erased input is an artificial
        # blur inside the mask, unlike any real repaint input, and made seam and backdrop checks fail the
        # known answer itself. Outside-mask and alpha identity are measured against the real input.
        pc = repaint.paste_check(
            after_rgba,
            ref_rgba if ref_rgba is not None else truth_rgba,
            paste_mask_u8,
            feather=int(geometry.get("feather", 6)),
            limits={k: lim[k] for k in repaint.PASTE_LIMITS if k in lim},
            intended_colours=props.get("swatches"),
            check_outside=True,
        )
        outside = paste_mask_u8 == 0
        diff = np.abs(after_rgba.astype(np.int16) - before_rgba.astype(np.int16))
        out_violations = int((diff[..., :3].max(axis=-1)[outside] > 0).sum()) + (1 if int(diff[..., 3].max()) > 0 else 0)
        checks.append({"name": "outside_changed", "value": out_violations, "op": "==", "limit": 0, "unit": "px"})
        # Seam: the colour step the output has across the paste boundary, minus any step the input already had
        # there (an outline on the boundary): the block's own paste_check definition, which needs no known answer.
        # The input's blend ring is original (the corpus erases only inside the mask eroded by ERASE_MARGIN).
        # seam_known (the step relative to the known answer) is kept for comparison and does not decide.
        pc_in = repaint.paste_check(after_rgba, before_rgba, paste_mask_u8, feather=int(geometry.get("feather", 6)),
                                    check_outside=False, seam_ref_outer=True)
        checks.append({"name": "seam", "value": round(float(pc_in["seam_band"]), 3), "op": "<=", "limit": lim["seam"],
                       "unit": "dE"})
        checks.append({"name": "seam_known", "value": round(float(pc["seam_band"]), 3), "op": "<=",
                       "limit": lim["seam"], "unit": "dE"})
        checks.append(
            {
                "name": "backdrop_patch_share",
                "value": round(float(pc["backdrop_patch_share"]), 4),
                "op": "<=",
                "limit": lim["backdrop_patch_share"],
                "unit": "share",
            }
        )
        checks.append(
            {
                "name": "detached_island_px",
                "value": int(pc["detached_island_px"]),
                "op": "<=",
                "limit": lim["detached_island_px"],
                "unit": "px",
            }
        )
        checks.append(
            {
                "name": "foreign_share",
                "value": round(float(pc["foreign_share"]), 4),
                "op": "<=",
                "limit": lim["foreign_share"],
                "unit": "share",
            }
        )
        checks.append(
            {
                "name": "detail_surge",
                "value": round(float(pc["detail_surge"]), 4),
                "op": "<=",
                "limit": lim["detail_surge"],
                "unit": "ratio",
            }
        )

    checks.append(
        {
            "name": "restoration_cosine",
            "value": round(float(dino_cos), 4),
            "op": ">=",
            "limit": lim["restoration_cosine"],
            "unit": "cos",
        }
    )
    return checks


def _synthesize_plant(
    plant_name: str,
    plant_idx: int,
    before_rgba: np.ndarray,
    truth_rgba: np.ndarray,
    hard_mask_u8: np.ndarray,
    props: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(planted_after_rgba, eval_before_rgba, paste_mask_u8)` for a CPU-only known-bad defect."""
    from scipy import ndimage as ndi

    mode = props["mode"]
    h, w = truth_rgba.shape[:2]
    if mode == "extend":
        pad = tuple(props["pad"])
        margins_pos = [n for n in pad if n > 0]
        feather_px = min(24, min(margins_pos)) if margins_pos else 0
        _, blend_im = repaint.outpaint_masks((before_rgba.shape[1], before_rgba.shape[0]), pad, 0, feather_px)
        paste_u8 = np.asarray(blend_im, dtype=np.uint8)
    else:
        paste_u8 = np.asarray(repaint.soften(Image.fromarray(hard_mask_u8, "L"), 6), dtype=np.uint8)

    # Start from ideal ground-truth restoration pasted cleanly through paste_u8
    if mode == "extend":
        pad = tuple(props["pad"])
        core_im = repaint.extend_edges(Image.fromarray(before_rgba, "RGBA"), pad)
        clean_after = np.asarray(
            repaint.paste_layer(core_im, Image.fromarray(truth_rgba, "RGBA"), Image.fromarray(paste_u8, "L"), preserve_alpha=False),
            dtype=np.uint8,
        ).copy()
        core_zero = paste_u8 == 0
        clean_after[core_zero] = np.asarray(core_im, dtype=np.uint8)[core_zero]
    else:
        clean_after = np.asarray(
            repaint.paste_layer(
                Image.fromarray(before_rgba, "RGBA"),
                Image.fromarray(truth_rgba, "RGBA"),
                Image.fromarray(paste_u8, "L"),
                preserve_alpha=True,
            ),
            dtype=np.uint8,
        ).copy()

    if plant_name == "control_truth":
        return clean_after, before_rgba, paste_u8

    aft = clean_after.copy()
    alpha_f = (paste_u8.astype(np.float32) / 255.0)[..., None]

    if plant_name == "plant_outside_leak":
        outside_ys, outside_xs = np.nonzero(paste_u8 == 0)
        if props["alpha_mode"] == "rgba_soft_cutout" and (plant_idx % 3 == 0):
            # Subtle alpha channel corruption
            aft[h // 2, w // 2, 3] = np.uint8((int(aft[h // 2, w // 2, 3]) + 17) % 256)
        elif len(outside_ys) > 0:
            k = (plant_idx * 997) % len(outside_ys)
            y0, x0 = int(outside_ys[k]), int(outside_xs[k])
            aft[max(0, y0 - 4) : min(h, y0 + 5), max(0, x0 - 4) : min(w, x0 + 5), :3] ^= 32
        return aft, before_rgba, paste_u8

    if plant_name == "plant_seam_subtle":
        # A tone mismatch near the visibility threshold: the redraw is 16 levels lighter or darker than the
        # surroundings, blended through the block's own feathered paste mask (what a drifting redraw looks like).
        delta = 16.0 if plant_idx % 2 == 0 else -16.0
        shifted = np.clip(truth_rgba[..., :3].astype(np.float32) + delta, 0, 255)
        aft[..., :3] = np.clip(np.rint(aft[..., :3].astype(np.float32) * (1.0 - alpha_f) + shifted * alpha_f),
                               0, 255).astype(np.uint8)
        return aft, before_rgba, paste_u8

    if plant_name == "plant_seam":
        # Hard unfeathered brightness/colour jump right up to the mask edge
        # Shift away from the surrounding ring so the plant always makes a visible step (a shift towards the
        # ring's colour can cancel the content difference and plant nothing).
        m_bool = paste_u8 > 0
        ring = ndi.binary_dilation(m_bool, iterations=8) & ~m_bool
        band = m_bool & ~ndi.binary_erosion(m_bool, iterations=14)
        mean_in = float(aft[band, :3].mean()) if band.any() else 128.0
        mean_out = float(aft[ring, :3].mean()) if ring.any() else 128.0
        delta = 75 if (mean_in >= mean_out and mean_in < 200) or mean_in < 55 else -75
        aft[m_bool, :3] = np.clip(aft[m_bool, :3].astype(np.int16) + delta, 0, 255).astype(np.uint8)
        if props["alpha_mode"] == "rgba_soft_cutout":
            # Ensure opaque pixels inside mask carry the seam
            op_in = m_bool & (aft[..., 3] >= 128)
            if op_in.any():
                aft[op_in, :3] = np.clip(truth_rgba[op_in, :3].astype(np.int16) + delta, 0, 255).astype(np.uint8)
        return aft, before_rgba, paste_u8

    if plant_name == "plant_backdrop_patch":
        # Paint the backdrop colour over deep subject pixels of the known answer under the mask core:
        # the redraw dropped part of the subject and left backdrop showing through.
        core = ndi.binary_erosion(paste_u8 > 210, iterations=8)
        target = _deep_fg(truth_rgba, core)
        vis = _composite_for_dino(truth_rgba)[..., :3]
        border_px = np.concatenate([vis[0], vis[-1], vis[:, 0], vis[:, -1]], axis=0)
        bg_col = np.median(border_px, axis=0).astype(np.uint8)
        aft[target, :3] = bg_col
        return aft, before_rgba, paste_u8

    if plant_name == "plant_detached_island":
        # Construct a clean flat-backdrop exterior window with foreground on the left and a mask in the empty backdrop
        # on the right containing a 38x38 (1444 px > 900 px) disconnected floating foreground island.
        syn_before = before_rgba.copy()
        if props["alpha_mode"] == "rgba_soft_cutout":
            bg_fill = np.array([0, 0, 0, 0], dtype=np.uint8)
        else:
            bpx = np.concatenate([before_rgba[0, :, :3], before_rgba[-1, :, :3]], axis=0)
            med = np.median(bpx, axis=0).astype(np.uint8)
            # Ensure clean flat studio border so floating island sits on unambiguous backdrop
            syn_before[:, :, :3] = med
            syn_before[h // 5 : 4 * h // 5, w // 8 : 3 * w // 8, :3] = truth_rgba[h // 5 : 4 * h // 5, w // 8 : 3 * w // 8, :3]
            bg_fill = np.array([med[0], med[1], med[2], 255], dtype=np.uint8)

        # Place mask in pure backdrop region to the right of the subject
        mx0, my0 = int(w * 0.56), int(h * 0.36)
        mx1, my1 = min(w - 16, mx0 + 112), min(h - 16, my0 + 112)
        syn_before[my0 - 12 : my1 + 12, mx0 - 12 : mx1 + 12] = bg_fill
        m_im = Image.new("L", (w, h), 0)
        m_im.paste(255, (mx0, my0, mx1, my1))
        syn_paste = np.asarray(repaint.soften(m_im, 6), dtype=np.uint8)
        syn_after = syn_before.copy()
        # Paint 40x40 = 1600 px floating island with contrasting foreground colour inside the mask
        fg_col = np.array([210, 45, 65], dtype=np.uint8) if bg_fill[:3].mean() > 110 else np.array([240, 220, 80], dtype=np.uint8)
        ix0, iy0 = mx0 + 34, my0 + 34
        syn_after[iy0 : iy0 + 40, ix0 : ix0 + 40, :3] = fg_col
        if props["alpha_mode"] == "rgba_soft_cutout":
            # Keep exact alpha of syn_before where syn_before has opaque island slot, so alpha_max == 0
            syn_before[iy0 : iy0 + 40, ix0 : ix0 + 40, 3] = 255
            syn_before[iy0 : iy0 + 40, ix0 : ix0 + 40, :3] = 232
            syn_after[iy0 : iy0 + 40, ix0 : ix0 + 40, 3] = 255
        return syn_after, syn_before, syn_paste

    if plant_name == "plant_foreign_colour":
        # Pick a saturated hue far from all image & swatch colours, feathered smoothly
        candidates_rgb = [
            np.array([250, 15, 195], dtype=np.uint8),
            np.array([15, 245, 90], dtype=np.uint8),
            np.array([25, 235, 250], dtype=np.uint8),
            np.array([250, 235, 10], dtype=np.uint8),
        ]
        from checks import colour

        vis_b = _composite_for_dino(before_rgba)[..., :3]
        sub_lab = colour.srgb_to_lab(vis_b[::8, ::8], scale="byte").reshape(-1, 3)
        best_c = candidates_rgb[0]
        best_d = -1.0
        for cand in candidates_rgb:
            clab = colour.srgb_to_lab(cand.reshape(1, 1, 3), scale="byte")[0, 0]
            d = float(np.percentile(np.linalg.norm(sub_lab - clab, axis=1), 10))
            if d > best_d:
                best_d = d
                best_c = cand
        hot = np.broadcast_to(best_c, (h, w, 3)).astype(np.float32)
        aft[..., :3] = np.clip(np.rint(aft[..., :3].astype(np.float32) * (1.0 - alpha_f) + hot * alpha_f), 0, 255).astype(np.uint8)
        return aft, before_rgba, paste_u8

    if plant_name == "plant_detail_surge":
        rng = np.random.default_rng(1000 + plant_idx)
        yy, xx = np.mgrid[0:h, 0:w]
        checker = (((xx // 2 + yy // 2) % 2) * 2 - 1) * 75
        jitter = rng.integers(-45, 46, size=(h, w, 3))
        noisy = np.clip(aft[..., :3].astype(np.int16) + checker[..., None] + jitter, 0, 255).astype(np.float32)
        aft[..., :3] = np.clip(np.rint(aft[..., :3].astype(np.float32) * (1.0 - alpha_f) + noisy * alpha_f), 0, 255).astype(np.uint8)
        return aft, before_rgba, paste_u8

    if plant_name == "plant_extend_seam":
        # Hard unfeathered brightness step across the extend pad boundary
        ext_mask = hard_mask_u8 > 0
        mean_l = float(aft[ext_mask, :3].mean()) if ext_mask.any() else 128.0
        delta = -65 if mean_l > 128.0 else 65
        aft[ext_mask, :3] = np.clip(aft[ext_mask, :3].astype(np.int16) + delta, 0, 255).astype(np.uint8)
        return aft, before_rgba, paste_u8

    if plant_name == "plant_grey_fill":
        # Un-denoised neutral mid-grey (128,128,128) slab across the outer 80% of the padded band
        pad = tuple(props["pad"])
        l_p, t_p, r_p, b_p = pad
        if l_p > 0:
            aft[:, : max(16, int(l_p * 0.85)), :3] = 128
        if r_p > 0:
            aft[:, w - max(16, int(r_p * 0.85)) :, :3] = 128
        if t_p > 0:
            aft[: max(16, int(t_p * 0.85)), :, :3] = 128
        if b_p > 0:
            aft[h - max(16, int(b_p * 0.85)) :, :, :3] = 128
        return aft, before_rgba, paste_u8

    if plant_name == "plant_repeated_tile":
        # Raw verbatim mirror-reflection / periodic copy of adjacent source strip into padded band
        pad = tuple(props["pad"])
        refl = np.asarray(repaint.pad_prefill(Image.fromarray(before_rgba, "RGBA"), pad, prefill="reflect"), dtype=np.uint8)
        ext_only = paste_u8 >= 250
        aft[ext_only, :3] = refl[ext_only, :3]
        return aft, before_rgba, paste_u8

    if plant_name == "plant_wrong_content":
        # Smoothly feathered but semantically/structurally wrong pattern inside target window
        yy, xx = np.mgrid[0:h, 0:w]
        stripes = np.stack(
            [
                (128 + 95 * np.sin(xx / 4.5 + yy / 6.0)).astype(np.uint8),
                (128 + 95 * np.cos(yy / 4.0 - xx / 7.0)).astype(np.uint8),
                (128 + 90 * np.sin((xx - yy) / 5.0)).astype(np.uint8),
            ],
            axis=-1,
        ).astype(np.float32)
        aft[..., :3] = np.clip(np.rint(aft[..., :3].astype(np.float32) * (1.0 - alpha_f) + stripes * alpha_f), 0, 255).astype(np.uint8)
        return aft, before_rgba, paste_u8

    raise ValueError(f"Unknown plant type {plant_name!r}")


def _load_case_arrays(case: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with Image.open(case["image"]) as bim:
        before_rgba = np.asarray(bim.convert("RGBA"), dtype=np.uint8)
    with Image.open(case["files"]["truth"]) as tim:
        truth_rgba = np.asarray(tim.convert("RGBA"), dtype=np.uint8)
    with Image.open(case["masks"]["target"]) as mim:
        mask_u8 = np.asarray(mim.convert("L"), dtype=np.uint8)
    return before_rgba, truth_rgba, mask_u8


def _run_cpu_group(items_list: list[dict], cases_by_id: dict[str, dict]):
    prepared = []
    dino_pairs = []
    cache_arrays: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    for item in items_list:
        t0 = time.perf_counter()
        c = cases_by_id[item["case"]]
        if c["id"] not in cache_arrays:
            cache_arrays[c["id"]] = _load_case_arrays(c)
        before_rgba, truth_rgba, mask_u8 = cache_arrays[c["id"]]
        props = c["props"]
        params = item["params"]
        aft_rgba, eval_before, paste_u8 = _synthesize_plant(
            params.get("plant") or "control_" + params["control"],
            int(params.get("plant_index", 0)),
            before_rgba,
            truth_rgba,
            mask_u8,
            props,
        )
        dino_pairs.append(_eval_crops(aft_rgba, truth_rgba, mask_u8, props))
        prepared.append((item, aft_rgba, eval_before, truth_rgba, mask_u8, paste_u8, props, time.perf_counter() - t0))

    cosines = _batch_dinov3_cosines(dino_pairs)
    for (item, aft_rgba, eval_before, truth_rgba, mask_u8, paste_u8, props, prep_s), cos_v in zip(prepared, cosines):
        t1 = time.perf_counter()
        ref = eval_before if item["params"].get("plant") == "plant_detached_island" else None
        checks = _score_output(aft_rgba, eval_before, truth_rgba, mask_u8, paste_u8, props, cos_v, ref)
        yield item, {"checks": checks, "legacy": _legacy_measures(aft_rgba, ref if ref is not None else truth_rgba, paste_u8, props),
                     "seconds": round(prep_s + (time.perf_counter() - t1), 4)}


def _stage_for_checkout(path_str: str, stage_root: Path) -> str:
    """Return a `code_root`-relative path accepted by `paths.Store.local` (copying when `runtime_home != code_root`)."""
    import shutil

    src = Path(path_str).resolve()
    croot = art_paths.code_root.resolve()
    if src.is_relative_to(croot):
        return src.relative_to(croot).as_posix()
    rel = src.relative_to(art_paths.runtime_home.resolve()) if src.is_relative_to(art_paths.runtime_home.resolve()) else Path(src.name)
    dst = stage_root / rel
    if not dst.is_file() or dst.stat().st_size != src.stat().st_size:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
    return dst.relative_to(croot).as_posix()


def _build_artpipe_step(step_id: str, engine: str, case: dict, seed: int, stage_root: Path | None,
                        overrides: dict | None = None) -> dict:
    props = case["props"]
    stage = (lambda pth: pth) if stage_root is None else (lambda pth: _stage_for_checkout(pth, stage_root))
    prompt = props["prompt_edit"] if engine in repaint.EMULATED_ENGINES else props["prompt_describe"]
    step = {
        "id": step_id,
        "kind": "repaint",
        "engine": engine,
        "input": stage(case["image"]),
        "prompt": prompt,
        "seed": int(seed),
    }
    sel = props["selection_mode"]
    if sel == "pad":
        step["pad"] = list(props["pad"])
        margins_pos = [n for n in props["pad"] if n > 0]
        step["feather"] = min(24, min(margins_pos)) if margins_pos else 16
        step["overlap"] = 8
    elif sel == "box":
        step["box"] = list(props["box"])
        step["context"] = 0.5
        step["feather"] = 6
    else:
        step["mask"] = stage(case["masks"]["target"])
        step["context"] = 0.5
        step["feather"] = 6
    if props.get("swatches"):
        step["intended_colours"] = list(props["swatches"])
    step.update(overrides or {})
    return step


def _legacy_measures(after_rgba, before_rgba, paste_u8, props) -> dict | None:
    """Main-branch paste_check values on the same pixels, for the calibration comparison only."""
    if props["mode"] == "extend":
        return None
    import legacy_paste

    r = legacy_paste.paste_check(after_rgba, before_rgba, paste_u8, feather=6)
    return {k: r[k] for k in ("seam_mean", "seam_arc", "boundary_grad_p90", "backdrop_patch_px",
                              "backdrop_patch_share", "detached_island_px", "foreign_share", "detail_surge")}


def _file_digest(path: str) -> str:
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def render_root() -> Path:
    return art_paths.runtime_home / "output/blocks/repaint/renders"


def _render_key(engine: str, case: dict, seed: int, overrides: dict | None = None) -> str:
    """Stable render identity: the step without file paths, the input file digests and RENDER_VERSION."""
    import hashlib

    step = _build_artpipe_step("x", engine, case, seed, None, overrides)
    step.update(repaint.block_defaults(step, engine))  # a changed block default is a new render
    for k in ("input", "mask"):
        if k in step:
            step[k] = _file_digest(case["image"] if k == "input" else case["masks"]["target"])
    # RGBA inputs re-render after the alpha unmix changed (version 2); opaque renders stay valid.
    version = [RENDER_VERSION, 2] if case["props"].get("alpha_mode", "opaque_rgb") != "opaque_rgb" else RENDER_VERSION
    blob = json.dumps([version, engine, step], sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:20]


LEASE_MINUTES = 45  # a run of this engine group must fit one lease; runs are sized below MAX_JOBS_PER_RUN


def _run_leased(art_main, doc: dict):
    import leased_run
    return leased_run.run(art_main, doc)



def _render_wave(engine: str, wave: list[tuple[dict, dict, Path]], log) -> dict[str, str]:
    """Render (item, case, store_dir) triples in Artpipe runs of at most MAX_JOBS_PER_RUN jobs at priority 1.
    Returns {uid: error} for failed renders; successful renders are copied into their store_dir."""
    import shutil
    import main as art_main

    errors = {}
    # One folder per bench process: concurrent benches (other engines or studies) must not wipe each other.
    stage_root = art_paths.code_root / f"data/artpipe/tmp/bench_repaint/{os.getpid()}"
    try:
        n_runs = -(-len(wave) // MAX_JOBS_PER_RUN)
        size = -(-len(wave) // max(1, n_runs))  # even runs of at most MAX_JOBS_PER_RUN jobs
        for offset in range(0, len(wave), size):
            chunk = wave[offset : offset + size]
            steps, by_sid = [], {}
            for idx, (item, case, store) in enumerate(chunk):
                sid = f"rp_{engine}_{offset + idx:03d}"
                steps.append(_build_artpipe_step(sid, engine, case, int(item["seed"]), stage_root,
                                                 item["params"].get("overrides")))
                by_sid[sid] = (item, store)
            t0 = time.perf_counter()
            res = _run_leased(art_main, {"seed": SEEDS[0], "steps": steps})
            manifest_rel = res.get("manifest")
            if not manifest_rel:
                for item, _ in by_sid.values():
                    errors[item["uid"]] = str(res.get("error") or res)[:500]
                continue
            manifest_path = art_paths.runtime_home / manifest_rel
            if not manifest_path.is_file():
                manifest_path = art_paths.code_root / manifest_rel
            doc = json.loads(manifest_path.read_text())
            reports = {st["id"]: st for st in doc.get("steps", [])}
            ok = 0
            for sid, (item, store) in by_sid.items():
                rep = reports.get(sid) or {}
                src = manifest_path.parent / sid
                if rep.get("state") != "ok" or not (src / "retouched.png").is_file():
                    errors[item["uid"]] = str(rep.get("error") or doc.get("error") or f"state={rep.get('state')}")[:500]
                    continue
                store.mkdir(parents=True, exist_ok=True)
                for name in ("retouched.png", "mask.png", "paste.json", "inputs.json", "crop.json"):
                    if (src / name).is_file():
                        shutil.copyfile(src / name, store / name)
                (store / "run.json").write_text(json.dumps(
                    {"manifest": str(manifest_rel), "step": sid, "seconds": rep.get("seconds"), "engine": engine,
                     "seed": item["seed"], "case": item["case"], "render_version": RENDER_VERSION}) + "\n")
                ok += 1
            # Each run ends with a decision line: rendered share and wall time.
            log({"engine": engine, "run": str(manifest_rel), "jobs": len(chunk), "ok": ok,
                 "seconds": round(time.perf_counter() - t0, 1)})
    finally:
        shutil.rmtree(stage_root, ignore_errors=True)
    return errors


def _score_renders(entries: list[tuple[dict, dict, Path]], cases_by_id: dict) -> dict[str, dict]:
    """Score stored renders (CPU checks plus one batched DINOv3 pass). Returns {uid: result}."""
    prepared, crops = [], []
    arrays: dict[str, tuple] = {}
    for item, case, store in entries:
        if case["id"] not in arrays:
            arrays[case["id"]] = _load_case_arrays(case)
        before_rgba, truth_rgba, hard_mask_u8 = arrays[case["id"]]
        with Image.open(store / "retouched.png") as im:
            after_rgba = np.asarray(im.convert("RGBA"), dtype=np.uint8)
        with Image.open(store / "mask.png") as im:
            paste_u8 = np.asarray(im.convert("L"), dtype=np.uint8)
        props = case["props"]
        if after_rgba.shape != truth_rgba.shape:
            prepared.append((item, None, f"output size {after_rgba.shape} != truth {truth_rgba.shape}"))
            continue
        crops.append(_eval_crops(after_rgba, truth_rgba, hard_mask_u8, props))
        prepared.append((item, (after_rgba, before_rgba, truth_rgba, hard_mask_u8, paste_u8, props, store), None))
    cosines = iter(_batch_dinov3_cosines(crops))
    out = {}
    for item, data, err in prepared:
        if err:
            out[item["uid"]] = {"checks": [], "error": err}
            continue
        after_rgba, before_rgba, truth_rgba, hard_mask_u8, paste_u8, props, store = data
        run = json.loads((store / "run.json").read_text())
        paste = json.loads((store / "paste.json").read_text()) if (store / "paste.json").is_file() else {}
        checks = _score_output(after_rgba, before_rgba, truth_rgba, hard_mask_u8, paste_u8, props, next(cosines),
                               geometry=paste)
        out[item["uid"]] = {"checks": checks, "seconds": run.get("seconds"), "output": str(store / "retouched.png"),
                            "legacy": _legacy_measures(after_rgba, truth_rgba, paste_u8, props),
                            "model_size": paste.get("model_size"), "render": store.name}
    return out


def run_group(engine: str, items_list: list[dict], ctx: dict):
    cases_by_id = ctx["cases"]
    if engine == "cpu":
        yield from _run_cpu_group(items_list, cases_by_id)
        return

    log_path = render_root() / "runs.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(row):
        with open(log_path, "a") as f:
            f.write(json.dumps({"at": time.strftime("%Y-%m-%dT%H:%M:%S"), **row}) + "\n")
        print(json.dumps({"bench_repaint_run": row}), file=sys.stderr, flush=True)

    # Ranks in order: a case's retry seed renders only if every earlier seed failed. Earlier seeds that the
    # harness had cached are re-scored here from the render store (scoring is CPU plus one DINOv3 batch).
    by_input: dict[tuple, dict[int, dict]] = {}  # (case, variant): one input; its seeds are its ranks
    for it in items_list:
        by_input.setdefault((it["case"], it["variant"]), {})[int(it.get("retry") or 0)] = it
    passed: dict[tuple, bool] = {}
    for rank, seed in enumerate(SEEDS):
        wave_items = []
        for key, ranks in by_input.items():
            if passed.get(key):
                if rank in ranks:
                    yield ranks[rank], {"checks": [], "skip": "an earlier seed passed"}
                continue
            case = cases_by_id[key[0]]
            any_item = next(iter(ranks.values()))
            overrides = any_item["params"].get("overrides")
            if rank not in ranks:
                # This rank was cached by the harness: recover its pass state from the store for later ranks.
                if any(r > rank for r in ranks):
                    store = render_root() / engine / _render_key(engine, case, seed, overrides)
                    if (store / "retouched.png").is_file():
                        stub = {"uid": f"{key[0]}::stub::s{seed}", "case": key[0], "seed": seed}
                        res = _score_renders([(stub, case, store)], cases_by_id)[stub["uid"]]
                        passed[key] = bool(res["checks"]) and all(_check_pass(c) for c in res["checks"] if c["name"] not in ADVISORY)
                continue
            store = render_root() / engine / _render_key(engine, case, seed, overrides)
            wave_items.append((ranks[rank], case, store))
        todo = [w for w in wave_items if not (w[2] / "retouched.png").is_file()]
        errors = _render_wave(engine, todo, log) if todo else {}
        scorable = [w for w in wave_items if w[0]["uid"] not in errors]
        scored = _score_renders(scorable, cases_by_id) if scorable else {}
        for item, _, _ in wave_items:
            res = {"checks": [], "error": errors[item["uid"]]} if item["uid"] in errors else scored[item["uid"]]
            passed[(item["case"], item["variant"])] = bool(res.get("checks")) and all(_check_pass(c) for c in res["checks"] if c["name"] not in ADVISORY)
            yield item, res
        if wave_items:
            n_pass = sum(passed.get((w[0]["case"], w[0]["variant"]), False) for w in wave_items)
            log({"engine": engine, "rank": rank, "seed": seed, "decision": f"{n_pass}/{len(wave_items)} passed"})


_OPS = {"<=": lambda v, lim: v <= lim, ">=": lambda v, lim: v >= lim, "==": lambda v, lim: v == lim}


def _check_pass(c: dict) -> bool:
    """Same rule as the harness score(): value against limit by op."""
    return c.get("value") is not None and _OPS[c.get("op", "<=")](c["value"], c["limit"])
