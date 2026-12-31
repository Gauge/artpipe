"""Block bench suite for Building Block 8 (`edit`): change an image by instruction, keep everything not named.

Known answers (shipset, `ecases.py`): every input gets instructions whose region is exact: `recolour` ("change the
<colour> parts to <colour>", the region is that hue band in the subject) and `background` ("replace the background
with a flat solid <colour>", the region is outside the cutout alpha). The ideal answer is the production CPU edit
(`pixel_edits.recolor`) on the exact region; a generative engine may legitimately differ from it, so similarity to
it is advisory. What decides:

- preservation outside the named region (size, alpha, changed areas, colour, structure, palette, sharpness, line
  weight, noise, blocks), measured on the output against its own input;
- the instruction itself, by measure: `recolour_hit` (the region now has the named hue), `backdrop_hit` and
  `backdrop_flat` (the background is the named colour and flat).

- Engines: `klein`, `qwenedit`, `klein9b` (instruction edits, one render per input and seed), `klein_masked` and
  `qwenedit_masked` (the same with the region's mask: the paste keeps the outside byte-identical). Seeds 17, 29, 41, 53 are adaptive: a later seed
  renders only when every earlier seed failed (`retry`). Renders live in a store keyed by their inputs, so a scoring
  change re-scores without re-rendering. GPU rows run in leased Artpipe runs at `--priority 1`.
- Controls (`role: control`, CPU): the ideal edit and two benign variants (grain, lossy re-encode). The clean pool
  for check validation.
- Plants (CPU): 24 per check, each a known-bad edit of the ideal that only that check should catch.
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

import ecases  # noqa: E402
import eplants  # noqa: E402
import escore  # noqa: E402
import paths as art_paths  # noqa: E402

BLOCK = "edit"
CODE = ("tools/artpipe/visual.py", "tools/artpipe/pixel_edits.py", "tools/artpipe/repaint.py",
        "tools/artpipe/compose.py", "workflows/artpipe/engines.json")
RULE = {"kind": "model", "single": 0.70, "within": 0.95, "group_min": 0.75, "catch": 0.90, "false_fail": 0.10,
        "advisory_unvalidated": True}
PARALLEL = {"cpu"}  # model groups run serially, one broker lease at a time
SEEDS = tuple(int(x) for x in os.environ.get("EDIT_SEEDS", "17,29,41,53").split(","))  # fewer seeds only for a slow engine; the report says so
PLANTS_PER_CHECK = 24
MAX_JOBS_PER_RUN = 80
# Bump when a change alters the pixels a render returns (production code, staging, options). Scoring re-scores.
RENDER_VERSION = 2
MODEL_ENGINES = {"klein": {"engine": "klein"}, "qwenedit": {"engine": "qwenedit"},
                 "klein_masked": {"engine": "klein", "masked": True},
                 # A second masked pass over the first pass's result (same mask, same prompt): the recipe a caller can chain with `@id`.
                 "klein_masked2": {"engine": "klein", "masked": True, "passes": 2, "options": {"crop_context": 0.5}},
                 "qwenedit_masked": {"engine": "qwenedit", "masked": True},
                 # FLUX.2 klein 9B weights are non-commercial (flux-non-commercial-license): measured, never a default.
                 "klein9b": {"engine": "klein", "variant": "klein-9b"},
                 "klein9b_masked": {"engine": "klein", "variant": "klein-9b", "masked": True}}
# The masked recipe: the region is cut out with a quarter of its size as context and drawn at the work size, then pasted back
# (`crop_context`), which a small region needs; the prompt spells out "flat" and "every part" (EDIT_PROMPT=strict).
MASKED_OPTIONS = {"crop_context": 0.25}
ENGINE_OPTIONS = json.loads(os.environ.get("EDIT_OPTIONS", "{}"))  # extra step options for a study run; null removes a recipe option
PROMPT_STYLE = os.environ.get("EDIT_PROMPT", "strict")  # strict: spells out "flat" and "every part"; keep: names what to preserve; plain: the instruction alone
ONLY = [x for x in os.environ.get("EDIT_ONLY", "").split(",") if x]  # study runs: only cases whose id contains one of these

# Reported, never deciding: a generative engine may differ from the ideal edit, and by project decision similarity to a
# reference the output may legitimately differ from never gates.
ADVISORY = ("psnr_ideal", "ssim_ideal", "aligned_margin", "aligned_outside")

VARIABLES = [
    {"name": "style", "values": list(ecases.STANDARD_STYLES),
     "why": "Flat fills, painted gradients, ink lines and pixel grids break different preservation checks (palette, line weight, noise, sharpness)."},
    {"name": "subject", "values": ["character", "object", "scene"],
     "why": "Characters and objects on a backdrop test background preservation; full-bleed scenes have none and test region selection by colour."},
    {"name": "instr", "values": ["recolour", "background"],
     "why": "A named attribute (colour of one element) and a named region (the background) are the two instructions with an exact region."},
    {"name": "kind", "values": ["photo", "alpha"],
     "why": "An opaque input and an RGBA cutout: the cutout's alpha and hidden colour must come back unchanged."},
    {"name": "engine", "values": ["klein", "qwenedit", "klein_masked", "qwenedit_masked", "klein9b", "klein9b_masked", "cpu"],
     "why": "Instruction engines regenerate the canvas; the masked path pastes only the region; the CPU edit is the deterministic baseline."},
    {"name": "seed", "values": list(SEEDS),
     "why": "The first seed is the single-seed rate; later seeds measure whether a failure is noise or systematic."},
    {"name": "region_share", "values": ["small", "medium", "large"],
     "why": "A thin or tiny named region is easy to miss; a large one risks spilling onto what must stay."},
    {"name": "size_mod16", "values": ["yes", "no"],
     "why": "The engines work on multiples of 16: an input that is not one must still come back at its own size."},
    {"name": "input_mp", "values": ["under_0.8", "0.8_to_1.3"],
     "why": "The edit graph encodes the input as a reference at 1 MP; an input far from that size may come back misregistered."},
    {"name": "prompt", "values": ["keep", "plain"],
     "why": "Whether the prompt names what to preserve changes how much of the canvas an engine redraws."},
]


# ---------------------------------------------------------------- items

_PREPS: dict = {}


def prep_for(spec: dict, case: dict) -> dict:
    key = (spec["case"], spec["kind"], spec["instr"])
    if key not in _PREPS:
        if len(_PREPS) > 6:
            _PREPS.clear()
        _PREPS[key] = ecases.prepare(case, spec["kind"], spec["instr"])
    return _PREPS[key]


def _share(prep) -> str:
    share = float(prep["regions"]["target"].mean())
    return "small" if share < 0.06 else ("medium" if share < 0.25 else "large")


def _vars(spec, prep, engine):
    h, w = prep["src"].shape[:2]
    return {"style": spec["style"], "subject": spec["subject"], "instr": spec["instr"], "kind": spec["kind"],
            "engine": engine, "region_share": _share(prep), "size_mod16": "yes" if h % 16 == 0 and w % 16 == 0 else "no",
            "prompt": PROMPT_STYLE, "input_mp": "under_0.8" if h * w < 800_000 else "0.8_to_1.3"}


def _tag(spec):
    return f"{spec['instr']}_{spec['kind']}"


def _plant_inputs(entries: list, check: str, n: int) -> list:
    """Deterministic, style-spread choice of n inputs a check applies to."""
    pool = [e for e in entries if check in e[2]]
    pool.sort(key=lambda e: hashlib.sha1(f"{check}:{e[0]['case']}:{_tag(e[0])}".encode()).hexdigest())
    by_style: dict = {}
    for e in pool:
        by_style.setdefault(e[0]["style"], []).append(e)
    chosen, cycle = [], 0
    while len(chosen) < n and pool:
        for style in sorted(by_style):
            if len(chosen) < n:
                chosen.append(by_style[style][cycle % len(by_style[style])])
        cycle += 1
    return chosen


def items(cases: list[dict], ctx: dict):
    by_id = ctx["cases"]
    specs = ecases.select(cases)
    if ONLY:
        specs = [s for s in specs if any(o in s["case"] for o in ONLY)]
    entries = []
    for spec in specs:
        prep = prep_for(spec, by_id[spec["case"]])
        entries.append((spec, prep, escore.applicable(prep, spec["kind"])))
    for spec, prep, _ in entries:
        base = {"case": spec["case"], "params": {k: spec[k] for k in ("kind", "instr", "style", "subject")}}
        tag = _tag(spec)
        for name in ("ideal",) + eplants.BENIGN:
            yield {**base, "variant": f"control_{name}_{tag}", "engine": "cpu", "role": "control",
                   "vars": _vars(spec, prep, "cpu"), "params": {**base["params"], "control": name}}
        for eng, opt in MODEL_ENGINES.items():
            for rank, seed in enumerate(SEEDS):
                row = {**base, "variant": f"{eng}_{tag}@seed{seed}", "engine": eng, "seed": seed,
                       "vars": _vars(spec, prep, eng), "params": {**base["params"], "rank": rank}}
                if rank:
                    row["retry"] = rank
                yield row
    for check in eplants.PLANTS:
        for i, (spec, prep, _) in enumerate(_plant_inputs(entries, check, PLANTS_PER_CHECK)):
            name, args = eplants.PLANTS[check][i % len(eplants.PLANTS[check])]
            yield {"case": spec["case"], "variant": f"plant_{check}_{i:02d}_{_tag(spec)}", "engine": "cpu",
                   "expect": "fail", "targets": check, "vars": _vars(spec, prep, "cpu"),
                   "params": {**{k: spec[k] for k in ("kind", "instr", "style", "subject")}, "plant": check,
                              "name": name, "args": args, "index": i}}


# ---------------------------------------------------------------- CPU group: controls and plants

def _ideal_cache() -> dict:
    return _IDEALS


_IDEALS: dict = {}


def ideal_for(spec: dict, prep: dict, root: Path) -> np.ndarray:
    key = (spec["case"], spec["kind"], spec["instr"])
    if key not in _IDEALS:
        if len(_IDEALS) > 6:
            _IDEALS.clear()
        _IDEALS[key] = ecases.ideal(prep, root)
    return _IDEALS[key]


def input_root() -> Path:
    return art_paths.runtime_home / "output/blocks/edit/inputs"


def _rng(uid: str):
    return np.random.default_rng(int(hashlib.sha1(uid.encode()).hexdigest()[:8], 16))


def _run_cpu(items_list, cases_by_id):
    for item in items_list:
        t0 = time.perf_counter()
        p = item["params"]
        spec = {"case": item["case"], **{k: p[k] for k in ("kind", "instr", "style", "subject")}}
        case = cases_by_id[item["case"]]
        prep = prep_for(spec, case)
        ideal = ideal_for(spec, prep, input_root())
        rng = _rng(item["uid"])
        if "plant" in p:
            out, effective = eplants.apply(p["plant"], p["name"], p["args"], ideal, prep, rng,
                                           lambda alt: ecases.ideal(alt, input_root()))
            checks = escore.score(prep, spec["kind"], out, ideal, spec["style"], spec["subject"])
            hit = any(c["name"] == p["plant"] and c["value"] is not None for c in checks)
            if not effective or not hit:
                # The plant changed nothing it targets here (flat area, monochrome image): it says nothing.
                yield item, {"checks": checks, "skipped": True, "seconds": round(time.perf_counter() - t0, 4)}
                continue
        else:
            name = p["control"]
            out = ideal if name == "ideal" else eplants.benign(name, ideal, rng)
            checks = escore.score(prep, spec["kind"], out, ideal, spec["style"], spec["subject"])
        yield item, {"checks": checks, "seconds": round(time.perf_counter() - t0, 4)}


# ---------------------------------------------------------------- model group: the production edit step

def render_root() -> Path:
    return art_paths.runtime_home / "output/blocks/edit/renders"


def _prompt(prep) -> str:
    return prep.get(PROMPT_STYLE) or prep["prompt"] if PROMPT_STYLE in ("plain", "strict") else prep["prompt"]


def _options(engine: str, step: bool = False) -> dict:
    """Step options for an engine: the masked recipe, then the engine's own, then EDIT_OPTIONS (null drops one).
    On the step a null `crop_context` stays null, because production fills a missing one (`edit_recipe.apply`);
    the render key leaves it out, so a render made before that default keeps its key."""
    opt = MODEL_ENGINES[engine]
    merged = {**(MASKED_OPTIONS if opt.get("masked") else {}), **opt.get("options", {}), **ENGINE_OPTIONS}
    return {k: v for k, v in merged.items() if v is not None or (step and k == "crop_context")}


def _render_key(engine: str, seed: int, prep: dict, in_path: Path, mask_path: Path | None) -> str:
    blob = json.dumps([RENDER_VERSION, engine, seed, _prompt(prep), _options(engine),
                       hashlib.sha256(in_path.read_bytes()).hexdigest(),
                       hashlib.sha256(mask_path.read_bytes()).hexdigest() if mask_path else None], sort_keys=True)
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


def _step(sid, engine, seed, prep, in_path, mask_path, stage_root, chain=None):
    step = {"id": sid, "kind": "edit", "engine": MODEL_ENGINES[engine]["engine"], "seed": seed,
            **({"variant": MODEL_ENGINES[engine]["variant"]} if "variant" in MODEL_ENGINES[engine] else {}),
            "input": f"@{chain}" if chain else _stage(in_path, stage_root), "prompt": _prompt(prep), **_options(engine, step=True)}
    if mask_path is not None:
        step["mask"] = _stage(mask_path, stage_root)
    return step


def _run_leased(art_main, doc):
    import leased_run
    return leased_run.run(art_main, doc)



def _render(engine, todo, log) -> dict[str, str]:
    """todo: [(uid, seed, prep, in_path, mask_path, store)] -> {uid: error}. Runs of at most MAX_JOBS_PER_RUN jobs."""
    import shutil
    import main as art_main
    errors = {}
    stage_root = art_paths.code_root / f"data/artpipe/tmp/bench_edit/{os.getpid()}"
    try:
        n_runs = -(-len(todo) // MAX_JOBS_PER_RUN)
        size = -(-len(todo) // max(1, n_runs))
        for offset in range(0, len(todo), size):
            chunk = todo[offset:offset + size]
            steps, by_sid = [], {}
            for idx, (uid, seed, prep, in_path, mask_path, store) in enumerate(chunk):
                sid = f"ed_{offset + idx:03d}"
                if MODEL_ENGINES[engine].get("passes", 1) == 2:
                    steps.append(_step(sid + "a", engine, seed, prep, in_path, mask_path, stage_root))
                    steps.append(_step(sid, engine, seed + 1000, prep, in_path, mask_path, stage_root, chain=sid + "a"))
                else:
                    steps.append(_step(sid, engine, seed, prep, in_path, mask_path, stage_root))
                by_sid[sid] = (uid, store)
            t0 = time.perf_counter()
            res = _run_leased(art_main, {"seed": 17, "steps": steps})
            rel = res.get("manifest")
            if not rel:
                for uid, _ in by_sid.values():
                    errors[uid] = str(res.get("error") or res)[:500]
                continue
            path = art_paths.runtime_home / rel
            if not path.is_file():
                path = art_paths.code_root / rel
            doc = json.loads(path.read_text())
            reports = {st["id"]: st for st in doc.get("steps", [])}
            ok = 0
            for sid, (uid, store) in by_sid.items():
                rep = reports.get(sid) or {}
                src = path.parent / sid
                pngs = [src / "edited.png"] if (src / "edited.png").is_file() else sorted(src.glob("pass-01.png")) or sorted(src.glob("*.png"))
                if rep.get("state") != "ok" or not pngs:
                    errors[uid] = str(rep.get("error") or doc.get("error") or f"state={rep.get('state')}")[:500]
                    continue
                store.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(pngs[0], store / "out.png")
                (store / "run.json").write_text(json.dumps({"manifest": str(rel), "step": sid, "seconds": rep.get("seconds"),
                                                            "engine": engine, "render_version": RENDER_VERSION,
                                                            "file": pngs[0].name}) + "\n")
                ok += 1
            log({"run": str(rel), "engine": engine, "jobs": len(chunk), "ok": ok, "seconds": round(time.perf_counter() - t0, 1)})
    finally:
        shutil.rmtree(stage_root, ignore_errors=True)
    return errors


def _load_out(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGBA"))


def run_group(engine: str, items_list: list[dict], ctx: dict):
    cases_by_id = ctx["cases"]
    if engine == "cpu":
        yield from _run_cpu(items_list, cases_by_id)
        return
    log_path = render_root() / "runs.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(row):
        with open(log_path, "a") as f:
            f.write(json.dumps({"at": time.strftime("%Y-%m-%dT%H:%M:%S"), **row}) + "\n")
        print(json.dumps({"bench_edit_run": row}), file=sys.stderr, flush=True)

    opt = MODEL_ENGINES[engine]
    rows: dict = {}
    for item in items_list:
        p = item["params"]
        rows.setdefault((item["case"], item["variant"].split("@seed")[0]), []).append(item)
    pending = {k: sorted(v, key=lambda i: i["params"]["rank"]) for k, v in rows.items()}
    done: dict = {}
    for rank in range(len(SEEDS)):
        todo, wave = [], []
        for key, seq in pending.items():
            item = next((i for i in seq if i["params"]["rank"] == rank), None)
            if item is None:
                continue
            if any(done.get(i["uid"]) for i in seq if i["params"]["rank"] < rank):
                wave.append((item, None))  # an earlier seed passed: this one is not needed
                continue
            p = item["params"]
            spec = {"case": item["case"], **{k: p[k] for k in ("kind", "instr", "style", "subject")}}
            prep = prep_for(spec, cases_by_id[item["case"]])
            in_path = ecases.input_path(input_root(), prep["src"])
            mask_path = ecases.mask_path(input_root(), prep["regions"]["near"]) if opt.get("masked") else None
            store = render_root() / engine / _render_key(engine, item["seed"], prep, in_path, mask_path)
            wave.append((item, (spec, prep, store)))
            if not (store / "out.png").is_file():
                todo.append((item["uid"], item["seed"], prep, in_path, mask_path, store))
        errors = _render(engine, todo, log) if todo else {}
        for item, info in wave:
            if info is None:
                done[item["uid"]] = None
                yield item, {"checks": [], "skip": True, "seconds": 0}
                continue
            spec, prep, store = info
            if errors.get(item["uid"]) or not (store / "out.png").is_file():
                done[item["uid"]] = False
                yield item, {"checks": [], "error": errors.get(item["uid"]) or "no render"}
                continue
            out = _load_out(store / "out.png")
            ideal = ideal_for(spec, prep, input_root())
            checks = escore.score(prep, spec["kind"], out, ideal, spec["style"], spec["subject"])
            passed = bool(checks) and all(_passes(c) for c in checks
                                          if c["name"] not in ADVISORY)
            done[item["uid"]] = passed
            run = json.loads((store / "run.json").read_text())
            yield item, {"checks": checks, "seconds": run.get("seconds"), "output": str(store / "out.png"),
                         "render": store.name}


def _passes(c) -> bool:
    v, lim = c.get("value"), c.get("limit")
    return v is not None and {"<=": v <= lim, ">=": v >= lim}[c["op"]] if v is not None else False
