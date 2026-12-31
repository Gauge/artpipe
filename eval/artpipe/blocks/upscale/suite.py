"""Block bench suite for Building Block 7 (`upscale`).

Known answers: shipset images shrunk by 2 and 4 (pixel-art sprites by their own grid); the original is the
answer. Two kinds of deciding check:
- consistency with the input and deterministic properties (size, colour, drift, sharpness, seams, alpha, palette);
- the known-answer track (`halo_excess`, `fidelity_loss`): halos the original does not have (overshoot beyond
  the original's own local range) and fidelity no worse than Lanczos (PSNR and a VGG feature distance).
How much a learned engine gains over Lanczos on the known answer (`truth_psnr_gain`, `truth_vgg_ratio`) is
reported per style and decides the engine choice in `report.py`; it is not a pass check itself.

- Default run: the engine the block would choose per input (`upscale.resolve_engine`, with the case's style),
  CPU controls and CPU plants. `UPSCALE_STUDY=1` adds every applicable candidate engine for choosing defaults.
- Controls (`role: control`): the baseline engine's own output (lanczos, nearest for sprites). Clean pool for
  check validation.
- Plants (CPU): 24 per check, each a known-bad edit of a control that only that check should catch.
- Deterministic engines run once (seed-free). The learned engine is deterministic too; its rows are single runs.
- Renders live in a store keyed by `_render_key`; a scoring change re-scores without re-rendering.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
for _p in (str(HERE), str(ROOT / "tools/artpipe")):
    if _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)

import paths as art_paths  # noqa: E402
import ucases  # noqa: E402
import umetrics as M  # noqa: E402
import uplants  # noqa: E402
import upscale  # noqa: E402

BLOCK = "upscale"
CODE = ("tools/artpipe/upscale.py", "tools/artpipe/visual.py", "tools/artpipe/refine.py")
RULE = {"kind": "model", "single": 0.70, "within": 0.95, "group_min": 0.75, "catch": 0.90, "false_fail": 0.10,
        "advisory_unvalidated": True}
CPU_ENGINES = ("cpu", "lanczos", "bicubic", "nearest")
PARALLEL = set(CPU_ENGINES)  # model groups run serially, one broker lease at a time
RENDER_VERSION = 1
MAX_JOBS_PER_RUN = 60
PLANTS_PER_CHECK = 24
# Tiled model passes (`tile_size`): the recommended setting, and a tight one that the study keeps as a known risk.
# Learned engines beyond the default model: model profiles (`variant`), anchored like production.
ENGINE_VARIANT = {"hfa2k": "hfa2k-plksr", "animesharp": "animesharp-rcan", "hfa2k_tiled": "hfa2k-plksr"}
VARIANT_ENGINE = {"upscale": "esrgan_anchor", "hfa2k-plksr": "hfa2k", "animesharp-rcan": "animesharp"}
TILES = {"esrgan_tiled": {"tile_size": 128, "overlap": 48, "context": 32},
         "esrgan_tiled_raw": {"tile_size": 128, "overlap": 48, "context": 32},
         "hfa2k_tiled": {"tile_size": 128, "overlap": 48, "context": 32},
         "esrgan_tiled_tight": {"tile_size": 96, "overlap": 16, "context": 8}}
# Learned-engine variants: the raw model output, or anchored back to the input's low frequencies.
ENGINE_ANCHOR = {"esrgan": False, "esrgan_anchor": True, "esrgan_tiled": upscale.DEFAULT_ANCHOR,
                 "esrgan_tiled_raw": False, "esrgan_tiled_tight": upscale.DEFAULT_ANCHOR,
                 "hfa2k": upscale.DEFAULT_ANCHOR, "animesharp": upscale.DEFAULT_ANCHOR,
                 "hfa2k_tiled": upscale.DEFAULT_ANCHOR}
LEARNED = ("esrgan", "esrgan_anchor", "esrgan_tiled", "esrgan_tiled_raw", "esrgan_tiled_tight", "hfa2k", "hfa2k_tiled",
           "animesharp")
# Good learned outputs as controls: closer to the original than Lanczos, and the check list they are held to.
LEARNED_CONTROLS = ("esrgan_anchor", "hfa2k", "animesharp")
LEARNED_CONTROL_TRIPLES_PER_STYLE = 8
LEARNED_CONTROL_CHECKS = ("size_exact", "colour_shift", "content_drift", "sharpness_ratio", "halo_excess", "blockiness",
                          "flat_noise", "alpha_error", "alpha_shift")
BENIGN_CHECKS = ("halo_excess", "fidelity_loss")
# Reported, never deciding: similarity to the original may legitimately differ for generated detail, and the
# gain over Lanczos is what the engine choice reads. `ring_src` is the old blind ring measure, kept as a fact.
ADVISORY = ("psnr_truth", "ssim_truth", "wrap_step", "ring_src", "truth_psnr_gain", "truth_vgg_ratio", "vgg_truth")

# Limits: what a person would reject, set against the controls and plants by calibrate.py. Never loosened to pass.
LIMITS = {
    "size_exact": ("<=", 0, "px"),
    "sharpness_ratio": (">=", 0.97, "x lanczos"),
    "halo_excess": ("<=", 0.030, "share"),
    "fidelity_loss": ("<=", 1.0, "x limit"),  # max(PSNR lost / 1 dB, VGG distance gained / 0.08) against Lanczos
    "blockiness": ("<=", 0.10, "share"),
    "tile_seam": ("<=", 2.0, "levels"),
    "colour_shift": ("<=", 3.0, "levels"),
    "content_drift": ("<=", 8.0, "levels"),
    "flat_noise": ("<=", 1.5, "levels"),
    "alpha_error": ("<=", 1.5, "levels"),
    "alpha_shift": ("<=", 1.0, "px"),
    "hidden_leak": ("<=", 2.0, "dE76"),
    "edge_smear": ("<=", 0.001, "share"),
    "palette_new_share": ("<=", 0.001, "share"),
}

VARIABLES = [
    {"name": "style", "values": list(ucases.STANDARD_STYLES) + ["synthetic"],
     "why": "Targets flat vector and line art (texture invented on flats, ringing at hard edges), photo and painterly (lost detail), pixel art (smeared cells)."},
    {"name": "subject", "values": ["character", "object", "scene", "texture"],
     "why": "Targets characters and objects cut out on alpha, wide scenes (tile seams) and periodic textures."},
    {"name": "kind", "values": ["photo", "alpha", "sprite"],
     "why": "Targets opaque images, cutouts whose edge colour must not leak, and native pixel-art sprites that must keep their palette and cells."},
    {"name": "scale", "values": ["2", "4", "grid"],
     "why": "Targets the model's own 4x pass followed by a Lanczos resize at 2x, and whole-number sprite grids."},
    {"name": "alpha", "values": ["none", "soft", "binary"],
     "why": "Targets alpha moved, blurred or dropped, and hidden colour reaching the edge."},
    {"name": "hidden_rgb", "values": ["zero", "kept", "-"],
     "why": "Targets dark fringes (colour hidden as black) and backdrop bleed (colour hidden as the old backdrop)."},
    {"name": "engine", "values": ["lanczos", "bicubic", "nearest", "esrgan", "esrgan_anchor", "hfa2k", "animesharp", "esrgan_tiled", "esrgan_tiled_raw", "esrgan_tiled_tight", "hfa2k_tiled"],
     "why": "Targets blur (baseline), ringing, invented texture and tile seams (learned, tiled)."},
    {"name": "tiling", "values": ["direct", "tiled"],
     "why": "Targets seams where tiled model passes meet."},
    {"name": "periodic", "values": ["yes", "no"],
     "why": "Targets seamless tiles whose wrap edge must stay seamless."},
]

CHECKS_BY_KIND = {
    "photo": ("size_exact", "colour_shift", "content_drift", "sharpness_ratio", "halo_excess", "fidelity_loss",
              "blockiness", "tile_seam", "flat_noise"),
    "alpha": ("size_exact", "colour_shift", "content_drift", "sharpness_ratio", "halo_excess", "fidelity_loss",
              "blockiness", "tile_seam", "flat_noise", "alpha_error", "alpha_shift", "hidden_leak"),
    "sprite": ("size_exact", "colour_shift", "content_drift", "alpha_error", "alpha_shift", "edge_smear",
               "palette_new_share"),
}


def _perceptual() -> bool:
    """The known-answer fidelity check needs torch and the VGG19 weights; a bench without them must fail, not skip."""
    import uperc
    if not uperc.available(art_paths.runtime_home):
        raise RuntimeError("upscale bench needs torch and models/vgg19-tv-in1k (run it through the project launcher)")
    return True


def _study() -> bool:
    return os.environ.get("UPSCALE_STUDY") == "1"


def _hiddens(spec):
    return ucases.HIDDEN if spec["kind"] == "alpha" else ("-",)


def _prepared(spec: dict, case: dict, scale: int, hidden: str) -> dict:
    kind = spec["kind"]
    native = (case.get("files") or {}).get("truth")
    origin = tuple(case["props"].get("grid_origin") or (0, 0))
    return ucases.prepare(case["image"], case.get("cutout"), kind, scale, hidden if hidden != "-" else "zero", native, origin)


def baseline_engine(spec) -> str:
    return "nearest" if spec["kind"] == "sprite" else "lanczos"


def default_engine(spec: dict, lr: np.ndarray, scale: int) -> str:
    """The engine the block picks for this input, through the production resolver."""
    step = {"scale": scale}
    if spec["kind"] != "sprite":
        step["style"] = spec["style"]
    engine, _ = upscale.resolve_engine(step, lr)
    return VARIANT_ENGINE[upscale.variant_of(step)] if engine == "esrgan" else engine


def candidate_engines(spec: dict) -> list[str]:
    if spec["kind"] == "sprite":
        return ["nearest", "lanczos", "bicubic", "esrgan", "esrgan_anchor"]
    out = ["lanczos", "bicubic", "esrgan", "esrgan_anchor", "hfa2k", "animesharp"]
    if spec["style"] in ("pixel_art",):
        out.append("nearest")
    return out


def _vars(spec, scale, hidden, engine, tiling="direct"):
    alpha = "none"
    if spec["kind"] == "alpha":
        alpha = "soft"
    elif spec["kind"] == "sprite":
        alpha = "binary"
    return {"style": spec["style"], "subject": spec["subject"], "kind": spec["kind"],
            "scale": "grid" if spec["kind"] == "sprite" else str(scale), "alpha": alpha, "hidden_rgb": hidden,
            "engine": engine, "tiling": tiling, "periodic": "yes" if spec.get("periodic") else "no"}


def _plant_pairs(triples: list, check: str, n: int) -> list[tuple]:
    """Deterministic, style-spread choice of n (spec, scale, hidden) triples that a check can apply to."""
    need = uplants.NEEDS.get(check)
    skip = {"alpha": ("photo",), "alpha_zero": ("photo", "sprite"), "sprite": ("photo", "alpha"),
            "photo": ("sprite",), "opaque": ("alpha", "sprite"), "flat": ("sprite",)}.get(need, ())
    pool = [t for t in triples if t[0]["kind"] not in skip and (need != "alpha_zero" or t[2] == "zero")]
    pool.sort(key=lambda t: hashlib.sha1(f"{check}:{t[0]['case']}:{t[0]['kind']}:{t[1]}:{t[2]}".encode()).hexdigest())
    by_style: dict = {}
    for t in pool:  # one pass per style first, so every style group sees plants
        by_style.setdefault(t[0]["style"], []).append(t)
    chosen, cycle = [], 0
    while len(chosen) < n and pool:
        for style in sorted(by_style):
            rows = by_style[style]
            if len(chosen) < n:
                chosen.append(rows[cycle % len(rows)])
        cycle += 1
    return chosen


def items(cases: list[dict], ctx: dict):
    by_id = ctx["cases"]
    specs = ucases.select([c for c in cases])
    triples = []
    for spec in specs:
        case = by_id[spec["case"]]
        for scale in spec["scales"]:
            for hidden in _hiddens(spec):
                triples.append((spec, scale, hidden))
    for spec, scale, hidden in triples:
        case = by_id[spec["case"]]
        tag = f"{spec['kind']}_x{scale}" + (f"_h{hidden}" if hidden != "-" else "")
        base = {"case": spec["case"], "params": {"kind": spec["kind"], "scale": scale, "hidden": hidden,
                                                 "style": spec["style"], "periodic": spec.get("periodic", False)}}
        yield {**base, "variant": f"control_{tag}", "engine": "cpu", "role": "control",
               "vars": _vars(spec, scale, hidden, baseline_engine(spec))}
        if spec["kind"] == "photo":
            # Seam-free reference for tile_seam: a different clean engine, measured at tile lines of a typical tiling.
            yield {**base, "variant": f"control_seam_{tag}", "engine": "cpu", "role": "control",
                   "vars": _vars(spec, scale, hidden, "bicubic"),
                   "params": {**base["params"], "seam_control": True, "t": 128}}
        if spec["kind"] != "sprite":
            # Benign variants of the baseline (bicubic, faint noise): clean for the known-answer checks.
            for kind_name in ("bicubic", "noise"):
                yield {**base, "variant": f"control_benign_{kind_name}_{tag}", "engine": "cpu", "role": "control",
                       "vars": _vars(spec, scale, hidden, "bicubic" if kind_name == "bicubic" else "lanczos"),
                       "params": {**base["params"], "benign": kind_name}}
        prep = _prepared(spec, case, scale, hidden)
        engines = candidate_engines(spec) if _study() else [default_engine(spec, prep["lr"], scale)]
        for eng in engines:
            yield {**base, "variant": f"{eng}_{tag}", "engine": eng, "vars": _vars(spec, scale, hidden, eng)}
        chosen = default_engine(spec, prep["lr"], scale)
        tiled = {"esrgan_anchor": "esrgan_tiled", "hfa2k": "hfa2k_tiled"}.get(chosen)  # the model the default runs
        if (tiled or _study()) and spec["kind"] != "sprite" and max(prep["lr"].shape[:2]) > 128 \
                and spec["subject"] in ("scene", "object"):
            for name, tile in TILES.items():
                if name == tiled or _study():
                    yield {**base, "variant": f"{name}_{tag}", "engine": name,
                           "vars": _vars(spec, scale, hidden, name, "tiled"), "params": {**base["params"], **tile}}
    # Good learned outputs (closer to the original than Lanczos) must not be flagged by the halo check.
    by_style: dict = {}
    for t in sorted((t for t in triples if t[0]["kind"] != "sprite"),
                    key=lambda t: hashlib.sha1(f"learned:{t[0]['case']}:{t[1]}:{t[2]}".encode()).hexdigest()):
        by_style.setdefault(t[0]["style"], []).append(t)
    n = 0
    for style in sorted(by_style):
        for spec, scale, hidden in by_style[style][:LEARNED_CONTROL_TRIPLES_PER_STYLE]:
            eng = LEARNED_CONTROLS[n % len(LEARNED_CONTROLS)]
            n += 1
            case = by_id[spec["case"]]
            tag = f"{spec['kind']}_x{scale}" + (f"_h{hidden}" if hidden != "-" else "")
            yield {"case": spec["case"], "variant": f"lcontrol_{eng}_{tag}", "engine": eng, "role": "control",
                   "vars": _vars(spec, scale, hidden, eng),
                   "params": {"kind": spec["kind"], "scale": scale, "hidden": hidden, "style": spec["style"],
                              "periodic": spec.get("periodic", False), "learned_control": True}}
    for check, plist in uplants.PLANTS.items():
        chosen = _plant_pairs(triples, check, PLANTS_PER_CHECK)
        for i, (spec, scale, hidden) in enumerate(chosen):
            name, params = plist[i % len(plist)]
            tag = f"{spec['kind']}_x{scale}" + (f"_h{hidden}" if hidden != "-" else "")
            yield {"case": spec["case"], "variant": f"plant_{check}_{i:02d}_{tag}", "engine": "cpu", "expect": "fail",
                   "targets": check, "vars": _vars(spec, scale, hidden, baseline_engine(spec)),
                   "params": {"kind": spec["kind"], "scale": scale, "hidden": hidden, "style": spec["style"],
                              "periodic": spec.get("periodic", False), "plant": check, "name": name, "args": params,
                              "index": i}}


# ---------------------------------------------------------------- scoring

def _limit(name):
    op, lim, unit = LIMITS[name]
    return op, lim, unit


def _check(name, value):
    op, lim, unit = _limit(name)
    return {"name": name, "value": None if value is None else round(float(value), 5), "op": op, "limit": lim,
            "unit": unit}


def expected_hw(lr, scale):
    return lr.shape[0] * scale, lr.shape[1] * scale


def _vgg(a, b):
    import uperc
    return uperc.distance(a, b, art_paths.runtime_home)


def _fact(name, value, unit=""):
    return {"name": name, "value": None if value is None else round(float(value), 5), "op": ">=", "limit": 0.0,
            "unit": unit}


def score(out: np.ndarray, prep: dict, kind: str, scale: int, periodic: bool, ref_engine: str,
          lines=((), ()), other=None) -> list[dict]:
    lr, truth = prep["lr"], prep["truth"]
    checks = []
    H, W = expected_hw(lr, scale)
    size_err = M.size_error(out, (H, W))
    checks.append(_check("size_exact", size_err))
    if size_err:
        return checks  # no further measure is meaningful at a wrong size
    ref = M.lanczos_ref(lr, scale) if kind != "sprite" else np.repeat(np.repeat(lr, scale, 0), scale, 1)
    wanted = CHECKS_BY_KIND[kind]
    vals = {}
    fid = None
    vals["colour_shift"] = M.colour_shift(out, lr, scale)
    vals["content_drift"] = M.content_drift(out, lr, scale)
    if kind != "sprite":
        vals["sharpness_ratio"] = M.sharpness_ratio(out, ref)
        ring_src = M.overshoot_share(out, lr, scale) - M.overshoot_share(ref, lr, scale)
        if truth.shape == out.shape:
            vals["halo_excess"] = M.halo_excess(out, truth)
            if _perceptual():
                fid = M.fidelity(out, truth, ref, _vgg)
                vals["fidelity_loss"] = fid["loss"]
        vals["blockiness"] = M.blockiness(out, ref, scale)
        vals["tile_seam"] = M.tile_seam(out, ref, lines)
        vals["flat_noise"] = M.flat_noise(out, lr, scale)
    translucent = bool((lr[..., 3] < 255).any())
    if kind in ("alpha", "sprite") and translucent:
        ref_alpha = (np.repeat(np.repeat(lr[..., 3], scale, 0), scale, 1) if ref_engine == "nearest" or kind == "sprite"
                     else M.lanczos_ref(lr, scale)[..., 3])
        vals["alpha_error"] = M.alpha_error(out, ref_alpha)
        vals["alpha_shift"] = M.alpha_shift(out, ref_alpha)
    if kind == "alpha" and other is not None:
        vals["hidden_leak"] = M.hidden_leak(out, other)
    if kind == "sprite":
        vals["palette_new_share"], vals["edge_smear"] = M.cell_stats(out, lr, scale)
    for name in wanted:
        if name in vals and vals[name] is not None:
            checks.append(_check(name, vals[name]))
    # Advisory facts: the old blind ring measure, similarity to the original and the gain over Lanczos.
    if kind != "sprite":
        checks.append(_fact("ring_src", ring_src, "share"))
        if fid is not None:
            checks.append(_fact("truth_psnr_gain", fid["psnr_gain"], "dB"))
            checks.append(_fact("truth_vgg_ratio", fid["vgg_ratio"], "x lanczos"))
            checks.append(_fact("vgg_truth", fid["vgg_truth"], ""))
    if truth.shape == out.shape:
        checks.append({"name": "psnr_truth", "value": round(M.psnr(out, truth), 3), "op": ">=", "limit": 0.0, "unit": "dB"})
        checks.append({"name": "ssim_truth", "value": round(M.ssim(out, truth), 4), "op": ">=", "limit": 0.0, "unit": ""})
    if periodic:
        checks.append({"name": "wrap_step", "value": round(M.wrap_step(out, ref), 3), "op": "<=", "limit": 1e9, "unit": "levels"})
    return checks


def _cpu_output(prep: dict, engine: str, scale: int) -> np.ndarray:
    """The production CPU engine on the input."""
    img = Image.fromarray(prep["lr"], "RGBA")
    size = (img.width * scale, img.height * scale)
    return np.asarray(upscale.resample(img, size, engine))


def _run_cpu(items_list, cases_by_id):
    for item in items_list:
        t0 = time.perf_counter()
        p = item["params"]
        case = cases_by_id[item["case"]]
        spec = {"case": item["case"], "kind": p["kind"], "style": p["style"]}
        prep = _prepared(spec, case, p["scale"], p["hidden"])
        scale = prep["scale"]
        engine = item["engine"] if item["engine"] in upscale.CPU_ENGINES else baseline_engine(spec)
        if p.get("seam_control"):
            out = _cpu_output(prep, "bicubic", scale)
            t = min(p["t"], min(out.shape[:2]) // 2)
            lines = (list(range(t, out.shape[1], t)), list(range(t, out.shape[0], t)))
            ref = M.lanczos_ref(prep["lr"], scale)
            yield item, {"checks": [_check("tile_seam", M.tile_seam(out, ref, lines))],
                         "seconds": round(time.perf_counter() - t0, 4)}
            continue
        prep_other = _prepared(spec, case, p["scale"], "kept") if p["kind"] == "alpha" and p["hidden"] == "zero" else None
        other = None
        if "plant" in p:
            clean = _cpu_output(prep, baseline_engine(spec), scale)
            seed = int(hashlib.sha1(item["uid"].encode()).hexdigest()[:8], 16)
            extra = {"lr_other": prep_other["lr"]} if prep_other else None
            out, meta = uplants.apply(p["plant"], p["name"], p["args"], clean, prep["lr"], scale, seed, extra)
            ref_engine = baseline_engine(spec)
            lines = meta.get("lines", ((), ()))
            other = meta.get("other")
        elif p.get("benign"):
            out = _cpu_output(prep, "bicubic" if p["benign"] == "bicubic" else "lanczos", scale)
            if p["benign"] == "noise":
                rng = np.random.default_rng(int(hashlib.sha1(item["uid"].encode()).hexdigest()[:8], 16))
                out = out.copy()
                out[..., :3] = np.clip(np.rint(out[..., :3] + rng.normal(0, 1.0, out.shape[:2])[..., None]), 0, 255)
            ref_engine = "lanczos"
            lines = ((), ())
        else:
            out = _cpu_output(prep, engine, scale)
            ref_engine = engine
            lines = ((), ())
            other = _cpu_output(prep_other, engine, scale) if prep_other else None
        checks = score(out, prep, p["kind"], scale, bool(p.get("periodic")), ref_engine, lines, other)
        if p.get("benign"):
            checks = [c for c in checks if c["name"] in BENIGN_CHECKS]
        if "plant" in p and not any(c["name"] == p["plant"] for c in checks):
            # The targeted check does not apply here (no flat area, no translucent pixels): the plant says nothing.
            yield item, {"checks": checks, "skipped": True, "seconds": round(time.perf_counter() - t0, 4)}
            continue
        yield item, {"checks": checks, "seconds": round(time.perf_counter() - t0, 4)}


# ---------------------------------------------------------------- learned engine

def render_root() -> Path:
    return art_paths.runtime_home / "output/blocks/upscale/renders"


def _render_key(item: dict, lr_path: Path) -> str:
    p = item["params"]
    blob = json.dumps([RENDER_VERSION, item["engine"], p["scale"], p.get("tile_size"), p.get("overlap"),
                       p.get("context"), ENGINE_ANCHOR[item["engine"]], hashlib.sha256(lr_path.read_bytes()).hexdigest()], sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:20]


def _stage(path: Path, stage_root: Path) -> str:
    import shutil
    croot = art_paths.code_root.resolve()
    src = path.resolve()
    if src.is_relative_to(croot):
        return src.relative_to(croot).as_posix()
    dst = stage_root / src.name
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.is_file():
        shutil.copyfile(src, dst)
    return dst.relative_to(croot).as_posix()


def _step(sid, item, lr_path, stage_root):
    p = item["params"]
    step = {"id": sid, "kind": "upscale", "method": "esrgan", "anchor": ENGINE_ANCHOR[item["engine"]],
            "input": _stage(lr_path, stage_root), "scale": p["scale"]}
    if item["engine"] in ENGINE_VARIANT:
        step["variant"] = ENGINE_VARIANT[item["engine"]]
    if item["engine"] in TILES:
        step.update(tile_size=p["tile_size"], overlap=p["overlap"], context=p["context"], seed=17)
    return step


def _run_leased(art_main, doc):
    import leased_run
    return leased_run.run(art_main, doc)



def _render(todo: list[tuple[dict, Path, Path]], log) -> dict[str, str]:
    """(item, lr_path, store) -> {uid: error}. Runs of at most MAX_JOBS_PER_RUN steps under one lease each."""
    import shutil
    import main as art_main
    errors = {}
    stage_root = art_paths.code_root / f"data/artpipe/tmp/bench_upscale/{os.getpid()}"
    try:
        n_runs = -(-len(todo) // MAX_JOBS_PER_RUN)
        size = -(-len(todo) // max(1, n_runs))
        for offset in range(0, len(todo), size):
            chunk = todo[offset:offset + size]
            steps, by_sid = [], {}
            for idx, (item, lr_path, store) in enumerate(chunk):
                sid = f"up_{offset + idx:03d}"
                steps.append(_step(sid, item, lr_path, stage_root))
                by_sid[sid] = (item, store)
            t0 = time.perf_counter()
            res = _run_leased(art_main, {"seed": 17, "steps": steps})
            rel = res.get("manifest")
            if not rel:
                for item, _ in by_sid.values():
                    errors[item["uid"]] = str(res.get("error") or res)[:500]
                continue
            path = art_paths.runtime_home / rel
            if not path.is_file():
                path = art_paths.code_root / rel
            doc = json.loads(path.read_text())
            reports = {st["id"]: st for st in doc.get("steps", [])}
            ok = 0
            for sid, (item, store) in by_sid.items():
                rep = reports.get(sid) or {}
                src = path.parent / sid
                pngs = [src / "upscaled.png"] if (src / "upscaled.png").is_file() else sorted(src.glob("*.png"))
                pngs = [f for f in pngs if f.name != "model_input.png" and f.name not in ("coverage.png", "seams.png")]
                if rep.get("state") != "ok" or not pngs:
                    errors[item["uid"]] = str(rep.get("error") or doc.get("error") or f"state={rep.get('state')}")[:500]
                    continue
                store.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(pngs[0], store / "upscaled.png")
                for name in ("upscale.json", "tiles.json"):
                    if (src / name).is_file():
                        shutil.copyfile(src / name, store / name)
                (store / "run.json").write_text(json.dumps({"manifest": str(rel), "step": sid, "seconds": rep.get("seconds"),
                                                            "engine": item["engine"], "render_version": RENDER_VERSION}) + "\n")
                ok += 1
            log({"run": str(rel), "jobs": len(chunk), "ok": ok, "seconds": round(time.perf_counter() - t0, 1)})
    finally:
        shutil.rmtree(stage_root, ignore_errors=True)
    return errors


def run_group(engine: str, items_list: list[dict], ctx: dict):
    cases_by_id = ctx["cases"]
    if engine in CPU_ENGINES:
        yield from _run_cpu(items_list, cases_by_id)
        return
    log_path = render_root() / "runs.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(row):
        with open(log_path, "a") as f:
            f.write(json.dumps({"at": time.strftime("%Y-%m-%dT%H:%M:%S"), **row}) + "\n")
        print(json.dumps({"bench_upscale_run": row}), file=sys.stderr, flush=True)

    input_root = art_paths.runtime_home / "output/blocks/upscale/inputs"

    def entry(item, p, case, hidden):
        spec = {"case": item["case"], "kind": p["kind"], "style": p["style"]}
        prep = _prepared(spec, case, p["scale"], hidden)
        translucent = bool((prep["lr"][..., 3] < 255).any())
        lr_path = ucases.input_path(input_root, prep["lr"], translucent)
        twin = {**item, "params": {**p, "hidden": hidden}}
        return item, prep, render_root() / item["engine"] / _render_key(twin, lr_path), lr_path

    wave, partner = [], {}
    for item in items_list:
        p = item["params"]
        case = cases_by_id[item["case"]]
        wave.append(entry(item, p, case, p["hidden"]))
        if p["kind"] == "alpha" and p["hidden"] == "zero":  # the same cutout with its hidden colour changed
            partner[item["uid"]] = entry(item, p, case, "kept")
    seen, todo = set(), []
    for it, _, st, lp in [*wave, *partner.values()]:
        if st not in seen and not (st / "upscaled.png").is_file():
            seen.add(st)
            todo.append((it, lp, st))
    errors = _render(todo, log) if todo else {}
    for item, prep, store, _ in wave:
        twin = partner.get(item["uid"])
        failed = errors.get(item["uid"]) or (errors.get(twin[0]["uid"]) if twin else None)
        if failed:
            yield item, {"checks": [], "error": failed}
            continue
        p = item["params"]
        with Image.open(store / "upscaled.png") as im:
            out = np.asarray(im.convert("RGBA"))
        lines = ((), ())
        if (store / "tiles.json").is_file():
            lines = M.seam_lines(json.loads((store / "tiles.json").read_text())["tiles"], out.shape[1], out.shape[0])
        other = None
        if twin:
            with Image.open(twin[2] / "upscaled.png") as im:
                other = np.asarray(im.convert("RGBA"))
        checks = score(out, prep, p["kind"], prep["scale"], bool(p.get("periodic")), "lanczos", lines, other)
        if p.get("learned_control"):
            facts = {c["name"]: c["value"] for c in checks}
            if facts.get("truth_psnr_gain") is None or facts["truth_psnr_gain"] < 0 or facts["truth_vgg_ratio"] > 1.0:
                yield item, {"checks": [], "skip": True, "seconds": 0}  # not a good output: says nothing
                continue
            checks = [c for c in checks if c["name"] in LEARNED_CONTROL_CHECKS]
        run = json.loads((store / "run.json").read_text())
        yield item, {"checks": checks, "seconds": run.get("seconds"), "output": str(store / "upscaled.png"),
                     "render": store.name}
