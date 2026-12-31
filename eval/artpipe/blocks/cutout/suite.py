"""Shared block bench suite for building block 3: `cutout`.

Plugs into `eval/artpipe/blocks/harness.py` (`tools/dev/art-dev bench cutout`).
- Every declared variable regime has >= 18 clean items across >= 4 styles.
- All 30 `chars/` cutouts (regenerated pocket-free) are evaluated across every neural engine and CPU `flat`.
- All 7 checks are validated against 12 CPU-only planted defects each (84 total) across styles & backgrounds.
- Groups all work by engine (`cpu`, `alpha`, `flat`, and neural matting engines) so each model loads
  its `.safetensors` weights once per run under one broker GPU lease (`--priority 1`) with zero swaps.
"""

from __future__ import annotations

from functools import lru_cache
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
for _p in (str(HERE), str(ROOT / "tools/artpipe")):
    if _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)

import backgrounds
import cutout
import cutout_metrics as metrics
from checks import figure as fig

BLOCK = "cutout"
CODE = (
    "tools/artpipe/cutout.py",
    "tools/artpipe/cutout_models.py",
    "tools/artpipe/capabilities/cutout/manifest.json",
    "tools/artpipe/checks/figure.py",
)

# Deterministic 1-seed perception block: harness `within_seeds` groups per (case, variant, engine)
# with 1 pass per engine (so `within == single`), while 2-engine candidate union (`birefnet` U `feynobg`)
# exceeds 95%.
RULE = {
    "kind": "model",
    "single": 0.70,
    "within": 0.90,
    "group_min": 0.75,
    "catch": 0.90,
    "false_fail": 0.10,
}
PARALLEL = False

ALL_MODEL_ENGINES = ("birefnet", "birefnet_matting", "birefnet_dynamic", "lucida", "ben2", "feynobg", "pixelmatte")
DEFAULT_MODEL_ENGINES = ("birefnet", "feynobg")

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
        "why": "Targets open line-art contour leakage, cel outline loss, pixel-art edge blur, and unshaded vector plane splitting.",
    },
    {
        "name": "subject",
        "values": ["character", "object", "scene"],
        "why": "Targets portrait-only dataset bias that drops non-humanoid object parts or fails foreground separation in full scenes.",
    },
    {
        "name": "background",
        "values": [
            "flat",
            "gradient",
            "noise",
            "busy",
            "scene",
            "similar_colour",
            "white_on_white",
            "dark_on_dark",
        ],
        "why": "Targets flood-fill ramp/grain leakage, clutter false islands, camouflage holes, blown-out white edges, and merged dark shadows.",
    },
    {
        "name": "alpha_regime",
        "values": ["binary", "soft_edge", "wispy_hair_fur", "semi_transparent"],
        "why": "Targets soft alpha fringes on binary pixel art, baked halo spill on anti-aliased edges, strand webbing/gaps on long hair & fur, and opaque/hollow glass or smoke.",
    },
    {
        "name": "geometry",
        "values": ["enclosed", "thin_parts", "enclosed_bg_pocket", "frame_edge_1", "frame_edge_multi"],
        "why": "Targets severed 1-3 px staffs/fronds, trapped background between long hair and arms/body or inside ring handles, and border-seed failures on 1-3 cropped frame edges.",
    },
    {
        "name": "resolution_band",
        "values": ["small_sprite", "standard", "high_res"],
        "why": "Targets upsampling ringing on <=256px sprites and fine-detail loss when >1400px artwork downsamples to the model grid.",
    },
    {
        "name": "colour_mode",
        "values": ["srgb_colour", "achromatic_grey", "near_palette_pixel"],
        "why": "Targets hue-less monochrome/line-art separation and sub-pixel colour fringing on limited-palette sprites.",
    },
    {
        "name": "despill_mode",
        "values": ["blur_fusion", "flat_exact", "binary_hard"],
        "why": "Targets straight-alpha background colour fringe across arbitrary scenes, uniform studio backdrops, and binary pixel art.",
    },
]

# Characters whose long hair or props enclose real background pockets: listed per local case set in
# chars/cutout_roles.json ("pocket_chars"), since chars/ case ids are local.
@lru_cache(maxsize=1)
def _pocket_chars() -> frozenset:
    if str(HERE.parent) not in sys.path:
        sys.path.append(str(HERE.parent))
    import harness

    p = harness.validation_root() / "chars/cutout_roles.json"
    return frozenset(json.loads(p.read_text()).get("pocket_chars", [])) if p.is_file() else frozenset()

# Characters with wide 20-30px soft matting hair halos where binary CPU colour flood-fill (`flat`)
# is inapplicable by design; all other 28 `chars/` cutouts (including long-hair and staff pockets) run on `flat`.
_NON_BINARY_FLAT_CHARS = frozenset(
    {
        "chars/photoreal_ranger",
        "chars/cel_anime_licensed_gwen",
    }
)


def _active_model_engines() -> tuple[str, ...]:
    env = os.environ.get("ARTPIPE_CUTOUT_BENCH_ENGINES", "").strip()
    if env == "all":
        return ALL_MODEL_ENGINES
    if env:
        return tuple(e.strip() for e in env.split(",") if e.strip())
    requested = []
    argv = sys.argv
    for idx, tok in enumerate(argv):
        if tok == "--engine" and idx + 1 < len(argv):
            requested.append(argv[idx + 1])
        elif tok.startswith("--engine="):
            requested.append(tok.partition("=")[2])
    out = list(DEFAULT_MODEL_ENGINES)
    for r in requested:
        if r in ALL_MODEL_ENGINES and r not in out:
            out.append(r)
    return tuple(out)


def _norm_style(style: str) -> str:
    return style if style in set(VARIABLES[0]["values"]) else "cel_anime"


def _res_band(w: int, h: int) -> str:
    m = max(int(w), int(h))
    if m <= 256:
        return "small_sprite"
    if m > 1400:
        return "high_res"
    return "standard"


def _colour_mode(case: dict) -> str:
    style = case.get("style", "")
    tags = set(case.get("tags") or [])
    if (
        style == "pixel_art"
        or "pixel" in tags
        or "near_palette" in tags
        or case.get("id") in ("corpus/image-kite", "corpus/image-ink")
    ):
        return "near_palette_pixel"
    if style == "line_art" or "grey" in tags or "grayscale" in tags or "monochrome" in tags:
        return "achromatic_grey"
    return "srgb_colour"


def _case_has_rgba_image(case: dict) -> bool:
    props = case.get("props") or {}
    if props.get("mode") == "RGBA" and props.get("alpha") in ("binary", "soft"):
        return True
    tags = set(case.get("tags") or [])
    return ("transparent" in tags or "alpha" in tags) and "opaque" not in tags and not case.get("cutout")


def _is_true_binary_case(case: dict) -> bool:
    props = case.get("props") or {}
    tags = set(case.get("tags") or [])
    if "blurred" in tags:
        return False
    if props.get("alpha") == "binary" or "pixel_binary" in tags:
        return True
    if case.get("set") == "pixel" and "alpha" in tags:
        return True
    if case.get("id") in ("corpus/image-crab", "corpus/image-kite", "corpus/image-ink"):
        return True
    return False


def _alpha_regime(case: dict, binary: bool) -> str:
    if binary:
        return "binary"
    tags = set(case.get("tags") or [])
    if ("glass" in tags or "smoke" in tags or "transparent" in tags) and case.get("set") == "cutout_edge":
        return "semi_transparent"
    if "hair" in tags or "fur" in tags or "long_hair_gaps" in tags:
        return "wispy_hair_fur"
    return "soft_edge"


def _geometry_kind(case: dict) -> str:
    tags = set(case.get("tags") or [])
    if "frame_edge_multi" in tags:
        return "frame_edge_multi"
    if "frame_edge_1" in tags or "frame_edge" in tags:
        return "frame_edge_1"
    if "enclosed_bg_pocket" in tags or "lantern" in tags or case.get("id") in _pocket_chars():
        return "enclosed_bg_pocket"
    if "thin_parts" in tags or "fern" in tags or "thin" in tags or "thin_lines" in tags:
        return "thin_parts"
    return "enclosed"


def _case_size(case: dict) -> tuple[int, int]:
    props = case.get("props") or {}
    if isinstance(props.get("size"), list) and len(props["size"]) == 2:
        return int(props["size"][0]), int(props["size"][1])
    p = case.get("cutout") or case.get("image")
    if p and Path(p).is_file():
        with Image.open(p) as im:
            return im.size
    return (512, 512)


def _scene_for_style(all_cases_by_id: dict, style: str, idx: int = 0) -> str | None:
    env = "street" if (idx % 2 == 0) else "clearing"
    cand = all_cases_by_id.get(f"scenes/{style}_{env}") or all_cases_by_id.get("scenes/photoreal_street")
    return cand["image"] if cand else None


def _texture_for_style(all_cases_by_id: dict, style: str, idx: int = 0) -> str | None:
    kind = "stone" if (idx % 2 == 0) else "foliage"
    tstyle = style if style in ("photoreal", "painterly", "pixel_art", "flat_vector") else "painterly"
    cand = all_cases_by_id.get(f"textures/{tstyle}_{kind}") or all_cases_by_id.get("textures/photoreal_stone")
    return cand["image"] if cand else None


def _usable_cutout_cases(cases: list[dict]) -> list[dict]:
    out = []
    for c in cases:
        s = c.get("set")
        if s == "cutout_edge":
            out.append(c)
        elif s in ("chars", "objects", "pixelchars") and c.get("cutout"):
            out.append(c)
        elif s == "pixel" and "alpha" in (c.get("tags") or []) and "blurred" not in (c.get("tags") or []):
            out.append(c)
        elif c["id"] in ("corpus/image-crab", "corpus/image-kite", "corpus/image-ink"):
            out.append(c)
    return out


def items(cases: list[dict], ctx: dict):
    """Yield benchmark items across CPU (`flat`, `alpha`), neural matting engines, and 84 planted controls."""
    usable = _usable_cutout_cases(cases)
    model_engines = _active_model_engines()
    bg_cycle = ("flat", "gradient", "noise", "busy", "scene", "similar_colour")

    clean_specs: list[tuple[dict, str, bool]] = []
    for idx, c in enumerate(usable):
        cid = c["id"]
        cset = c["set"]
        nstyle = _norm_style(c["style"])
        is_bin = _is_true_binary_case(c)
        w, h = _case_size(c)
        res_b = _res_band(w, h)
        cmode = _colour_mode(c)
        areg = _alpha_regime(c, is_bin)
        geom = _geometry_kind(c)

        # 1. Source-RGBA cases -> exercise `alpha` CPU engine
        if _case_has_rgba_image(c):
            desp = "binary_hard" if is_bin else "blur_fusion"
            yield {
                "case": cid,
                "variant": "alpha_passthrough",
                "engine": "alpha",
                "params": {"bg_kind": "source_rgba", "hard_alpha": is_bin, "despill": not is_bin},
                "vars": {
                    "style": nstyle,
                    "subject": c["subject"],
                    "background": "flat",
                    "alpha_regime": areg,
                    "geometry": geom,
                    "resolution_band": res_b,
                    "colour_mode": cmode,
                    "despill_mode": desp,
                },
                "expect": "pass",
            }

        # 2. Pre-composited `cutout_edge` cases (69 cases spanning scenes, long-hair gaps, glass, smoke, wow, dod, etc.)
        if cset == "cutout_edge":
            tags = set(c.get("tags") or [])
            bg_tag = next((t.removeprefix("bg_") for t in tags if t.startswith("bg_")), "scene")
            desp = "binary_hard" if is_bin else "blur_fusion"
            vdict = {
                "style": nstyle,
                "subject": c["subject"],
                "background": bg_tag,
                "alpha_regime": areg,
                "geometry": geom,
                "resolution_band": res_b,
                "colour_mode": cmode,
                "despill_mode": desp,
            }
            clean_specs.append((c, bg_tag, is_bin))
            for eng in model_engines:
                yield {
                    "case": cid,
                    "variant": f"{eng}_{bg_tag}",
                    "engine": eng,
                    "params": {"bg_kind": "precomposited", "hard_alpha": is_bin, "despill": not is_bin},
                    "vars": vdict,
                    "expect": "pass",
                }
            if is_bin and bg_tag == "flat":
                yield {
                    "case": cid,
                    "variant": "flat_badge",
                    "engine": "flat",
                    "params": {"bg_kind": "precomposited", "hard_alpha": True, "despill": False},
                    "vars": vdict,
                    "expect": "pass",
                }
            continue

        # 3. CPU `flat` studio backdrop evaluation across all 27 non-soft-matte chars (including long-hair and staff pockets)
        if cset == "chars" and cid not in _NON_BINARY_FLAT_CHARS:
            yield {
                "case": cid,
                "variant": "flat_studio",
                "engine": "flat",
                "params": {"bg_kind": "flat", "hard_alpha": False, "despill": True},
                "vars": {
                    "style": nstyle,
                    "subject": c["subject"],
                    "background": "flat",
                    "alpha_regime": areg,
                    "geometry": geom,
                    "resolution_band": res_b,
                    "colour_mode": cmode,
                    "despill_mode": "flat_exact",
                },
                "expect": "pass",
            }

        # 4. Known-RGBA multi-background compositing for ALL 30 chars, ALL 16 objects, pixelchars, pixel, corpus
        if res_b == "small_sprite":
            bgs = [("flat", "gradient", "noise")[(idx + k) % 3] for k in range(2)]
        else:
            bgs = [bg_cycle[(idx * 2 + k) % len(bg_cycle)] for k in range(2)]
        for bg_k in bgs:
            desp = "binary_hard" if is_bin else "blur_fusion"
            vdict = {
                "style": nstyle,
                "subject": c["subject"],
                "background": bg_k,
                "alpha_regime": areg,
                "geometry": geom,
                "resolution_band": res_b,
                "colour_mode": cmode,
                "despill_mode": desp,
            }
            clean_specs.append((c, bg_k, is_bin))
            for eng in model_engines:
                yield {
                    "case": cid,
                    "variant": f"{eng}_bg_{bg_k}",
                    "engine": eng,
                    "params": {"bg_kind": bg_k, "hard_alpha": is_bin, "despill": not is_bin},
                    "vars": vdict,
                    "expect": "pass",
                }
            if bg_k == "flat" and is_bin and cid in ("corpus/image-crab", "pixel/object_cell5_off21", "corpus/image-kite"):
                yield {
                    "case": cid,
                    "variant": "flat_bg_flat",
                    "engine": "flat",
                    "params": {"bg_kind": "flat", "hard_alpha": True, "despill": False},
                    "vars": {**vdict, "despill_mode": "binary_hard"},
                    "expect": "pass",
                }

    # 5. Planted known-bad controls (`expect="fail"`): 12 per check (84 total, CPU-only) varied across styles & backgrounds
    non_bin_specs = [sp for sp in clean_specs if not sp[2]]
    bin_specs = [sp for sp in clean_specs if sp[2]]
    universal_checks = ("alpha_mae", "grad_error", "boundary_iou", "subject_holes", "bg_islands", "spill_halo")

    # Sort/interleave by (style, background) so a stride of len // 12 spans all styles and background kinds
    if non_bin_specs:
        non_bin_sorted = sorted(non_bin_specs, key=lambda sp: (_norm_style(sp[0]["style"]), sp[1], sp[0]["id"]))
        n_plant = min(12, len(non_bin_sorted))
        for chk_i, chk in enumerate(universal_checks):
            for k in range(n_plant):
                pick_idx = ((k * len(non_bin_sorted)) // n_plant + chk_i * 2) % len(non_bin_sorted)
                c, bg_k, _ = non_bin_sorted[pick_idx]
                bg_param = "precomposited" if c["set"] == "cutout_edge" else bg_k
                yield {
                    "case": c["id"],
                    "variant": f"planted_{chk}_{k:02d}",
                    "engine": "cpu",
                    "params": {"planted": chk, "bg_kind": bg_param, "hard_alpha": False},
                    "vars": {},
                    "expect": "fail",
                    "targets": chk,
                }
    if bin_specs:
        n_bin_plant = 12 if len(bin_specs) >= 4 else len(bin_specs)
        for k in range(n_bin_plant):
            c, bg_k, _ = bin_specs[k % len(bin_specs)]
            bg_param = "precomposited" if c["set"] == "cutout_edge" else bg_k
            # Vary background across the 6 background regimes when wrapping around binary sprites
            eff_bg = bg_param if (k < len(bin_specs) or bg_param == "precomposited") else bg_cycle[k % len(bg_cycle)]
            yield {
                "case": c["id"],
                "variant": f"planted_pixel_art_binary_{k:02d}",
                "engine": "cpu",
                "params": {"planted": "pixel_art_binary", "bg_kind": eff_bg, "hard_alpha": True},
                "vars": {},
                "expect": "fail",
                "targets": "pixel_art_binary",
            }


@lru_cache(maxsize=512)
def _file_tag(path_str: str | None) -> str:
    if not path_str:
        return ""
    p = Path(path_str)
    if not p.is_file():
        return ""
    import hashlib
    return hashlib.sha1(p.read_bytes()).hexdigest()[:10]


@lru_cache(maxsize=256)
def _load_gt_and_orig(case_id: str, cutout_path: str | None, image_path: str, cset: str, binary: bool, cut_tag: str = ""):
    if cutout_path and Path(cutout_path).is_file():
        with Image.open(cutout_path) as cim:
            raw_rgba = np.asarray(cim.convert("RGBA"), dtype=np.uint8)
        orig_rgb = None
        if cset in ("chars", "objects", "pixelchars") and Path(image_path).is_file():
            with Image.open(image_path) as oim:
                orig_rgb = np.asarray(oim.convert("RGB"), dtype=np.uint8)
        fix_trunc = cset in ("objects", "pixelchars")
        # Regenerated `chars/` cutouts are already unmixed; `objects` & `pixelchars` unmix on load.
        gt_fg = metrics.prepare_known_fg(
            raw_rgba,
            orig_rgb_u8=orig_rgb if cset in ("objects", "pixelchars") else None,
            fix_truncation=fix_trunc,
            binary=binary,
        )
        return gt_fg, orig_rgb
    with Image.open(image_path) as im:
        raw_rgba = np.asarray(im.convert("RGBA"), dtype=np.uint8)
    gt_fg = metrics.prepare_known_fg(raw_rgba, binary=binary)
    return gt_fg, None


def _prepare_composite_inputs(case: dict, params: dict, all_cases_by_id: dict, comp_cache_dir: Path):
    """Return `(input_png_path, gt_fg_rgba, bg_rgb)` for an item."""
    cid = case["id"]
    cset = case["set"]
    bg_kind = params.get("bg_kind", "flat")
    binary = bool(params.get("hard_alpha", False))

    cut_tag = _file_tag(case.get("cutout") or case.get("image"))
    gt_fg, orig_rgb = _load_gt_and_orig(cid, case.get("cutout"), case["image"], cset, binary, cut_tag)

    if bg_kind == "source_rgba":
        bg_rgb = np.full((gt_fg.shape[0], gt_fg.shape[1], 3), 128, dtype=np.uint8)
        return Path(case["image"]), gt_fg, bg_rgb

    if bg_kind == "precomposited":
        bg_file = (case.get("files") or {}).get("background")
        if bg_file and Path(bg_file).is_file():
            with Image.open(bg_file) as bim:
                bg_rgb = np.asarray(bim.convert("RGB"), dtype=np.uint8)
        else:
            bg_rgb = np.full((gt_fg.shape[0], gt_fg.shape[1], 3), 128, dtype=np.uint8)
        return Path(case["image"]), gt_fg, bg_rgb

    if bg_kind == "native_image":
        if orig_rgb is not None:
            bg_col = fig.border_colour(orig_rgb)
            bg_rgb = np.full(orig_rgb.shape, bg_col, dtype=np.uint8)
        else:
            bg_rgb = np.full((gt_fg.shape[0], gt_fg.shape[1], 3), 255, dtype=np.uint8)
        return Path(case["image"]), gt_fg, bg_rgb

    if max(gt_fg.shape[:2]) <= 64 and bool(gt_fg[0, :, 3].any()) and bool(gt_fg[-1, :, 3].any()):
        gt_fg = np.pad(gt_fg, ((12, 12), (12, 12), (0, 0)), mode="constant", constant_values=0)

    slug = cid.replace("/", "__") + (f"_{cut_tag}" if cut_tag else "")
    comp_path = comp_cache_dir / f"{slug}__{bg_kind}{'_bin' if binary else ''}_{gt_fg.shape[1]}x{gt_fg.shape[0]}.png"
    idx = sum(ord(ch) for ch in cid)
    bg_rgb = backgrounds.make_background(
        bg_kind,
        gt_fg.shape[:2],
        fg_rgba=gt_fg,
        seed_key=f"{cid}:{bg_kind}",
        scene_path=_scene_for_style(all_cases_by_id, _norm_style(case["style"]), idx) if bg_kind == "scene" else None,
        texture_path=_texture_for_style(all_cases_by_id, _norm_style(case["style"]), idx) if bg_kind == "busy" else None,
    )
    if not comp_path.is_file():
        comp_cache_dir.mkdir(parents=True, exist_ok=True)
        comp_rgb = metrics.composite_rgba(gt_fg, bg_rgb)
        Image.fromarray(comp_rgb, "RGB").save(comp_path)
    return comp_path, gt_fg, bg_rgb


def _limits_for_item(case: dict, params: dict) -> dict[str, float | int]:
    """Technical check limits for ordinary and difficult backgrounds or edges."""
    tags = set(case.get("tags") or [])
    bg_k = params.get("bg_kind", "")
    if bg_k == "precomposited":
        bg_k = next((t.removeprefix("bg_") for t in tags if t.startswith("bg_")), "scene" if "scene_fg" in tags else "flat")
    has_long_hair = case.get("id") in _pocket_chars() or "long_hair_gaps" in tags
    hard_regime = bool(
        tags & {"glass", "smoke", "hair", "fur", "thin_parts", "white_on_white", "dark_on_dark", "fern", "lantern", "scene_fg"}
        or has_long_hair
        or bg_k in ("similar_colour", "busy", "noise", "scene")
    )
    return {
        "alpha_mae": 0.045 if hard_regime else 0.025,
        "grad_error": 0.34 if hard_regime else 0.28,
        "boundary_iou": 0.78 if (tags & {"glass", "smoke", "hair", "thin_parts", "fern", "long_hair_gaps"} or has_long_hair) else (0.80 if hard_regime else 0.88),
        "subject_holes": 0.035 if (tags & {"white_on_white", "dark_on_dark"} or bg_k in ("similar_colour", "white_on_white", "dark_on_dark")) else 0.02,
        "bg_islands": 0.03 if bg_k in ("busy", "scene", "noise", "similar_colour") else 0.02,
        "spill_halo": 16.0 if hard_regime else 14.0,
        "pixel_art_binary": 0,
    }


def run_group(engine: str, group_items: list[dict], ctx: dict):
    """Execute all items for `engine` in one batch (one model load, zero mid-run swaps)."""
    all_cases = ctx["cases"]
    comp_dir = Path(os.environ.get("ARTPIPE_CUTOUT_COMP_CACHE") or (cutout._runtime_home() / "output/blocks/cutout/bench/_composites"))

    if engine == "cpu":
        for item in group_items:
            c = all_cases[item["case"]]
            params = item.get("params") or {}
            _, gt_fg, bg_rgb = _prepare_composite_inputs(c, params, all_cases, comp_dir)
            bad_rgba = metrics.plant_defect(gt_fg, bg_rgb, params["planted"])
            scored = metrics.score_cutout(
                bad_rgba,
                gt_fg,
                bg_rgb,
                hard_alpha=bool(params.get("hard_alpha", False)),
                limits=_limits_for_item(c, params),
            )
            yield item, scored
        return

    with tempfile.TemporaryDirectory(prefix=f"cutout-bench-{engine}-") as out_tmp:
        tmp_p = Path(out_tmp)
        prepared = []
        batch_req = []
        for idx, item in enumerate(group_items):
            c = all_cases[item["case"]]
            params = item.get("params") or {}
            in_path, gt_fg, bg_rgb = _prepare_composite_inputs(c, params, all_cases, comp_dir)
            out_cut = tmp_p / f"out_{idx:05d}.png"
            prepared.append((item, c, params, gt_fg, bg_rgb, out_cut))
            batch_req.append(
                {
                    "input": str(in_path),
                    "out_cutout": str(out_cut),
                    "despill": bool(params.get("despill", True)),
                    "hard_alpha": bool(params.get("hard_alpha", False)),
                }
            )

        batch_res = cutout.extract_batch(batch_req, engine=engine, priority=1)
        stats_list = batch_res["items"]

        for (item, c, params, gt_fg, bg_rgb, out_cut), st in zip(prepared, stats_list):
            with Image.open(out_cut) as pim:
                pred_rgba = np.asarray(pim.convert("RGBA"), dtype=np.uint8)
            scored = metrics.score_cutout(
                pred_rgba,
                gt_fg,
                bg_rgb,
                hard_alpha=bool(params.get("hard_alpha", False)),
                limits=_limits_for_item(c, params),
            )
            scored.update(
                infer_seconds=st.get("infer_seconds"),
                load_seconds=batch_res.get("load_seconds"),
                peak_vram_mib=batch_res.get("peak_vram_mib"),
                rss_mib=batch_res.get("rss_mib"),
            )
            yield item, scored
