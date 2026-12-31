"""Block bench suite for Building Block 9 (`generate`): a new image from a text brief (plus a style phrase).

What it measures: how often `./art` returns a usable image for a generic brief, per style group, for each recipe (engine plus
options). The briefs (`gbriefs.py`) are split into a tuning set, on which recipes are chosen, and a held-out set with other subject
nouns, scored once with the frozen recipe (`--cases tag=tune` or `tag=held`; give each its own `--out`).

What decides (`gmetrics.py`, pixels only): file size, not blank, sharp, no added grain, a plain light background and a framed,
single subject where the brief asks for one, the named colour, and the style's own pixels (pixel grid and palette, ink on paper,
flat regions). `gembed.py` adds two learned readings on SigLIP embeddings (`prompt_match`, `style_match`); they decide only if their
planted defects pass the bars in the same run. The reviewer tools are read afterwards, as advisory facts (`report.py`).

Seeds 17, 29, 41, 53 are adaptive: a later seed renders only when every earlier seed failed (`retry`). Controls and plants
(`engine` `zplants`, CPU) are made from the stored renders of the run's split, so a first run renders and a rerun adds them.
GPU rows run in leased Artpipe runs at `--priority 1`.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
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

import gbriefs  # noqa: E402
import gmetrics  # noqa: E402
import gplants  # noqa: E402
import paths as art_paths  # noqa: E402

BLOCK = "generate"
CODE = ("tools/artpipe/visual.py", "tools/artpipe/model_profiles.py", "workflows/artpipe/engines.json")
# GEN_ADVISORY freezes the advisory set: a held-out or reference run names the checks the tuning run demoted (its summary's
# `decision.advisory`) and the run does not demote more on its own plants, so what decides is fixed before held-out scores are read.
FROZEN = tuple(x for x in os.environ.get("GEN_ADVISORY", "").split(",") if x)
RULE = {"kind": "model", "single": 0.70, "within": 0.95, "group_min": 0.75, "catch": 0.90, "false_fail": 0.10,
        "advisory_unvalidated": True}
RULE["advisory_unvalidated"] = not FROZEN  # RULE above stays a literal (test_blocks_harness reads it without importing)
PARALLEL = {"zplants"}  # pixel plants only; model groups and the SigLIP group run serially
SEEDS = tuple(int(x) for x in os.environ.get("GEN_SEEDS", "17,29,41,53").split(","))
PLANTS_PER_CHECK = int(os.environ.get("GEN_PLANTS", "24"))
RENDER_VERSION = 1
NEG = "blurry, low quality, text, watermark, cropped, deformed, extra limbs"

# Recipes: engine plus the options a caller can set. `class` is the licence class of the weights (docs/artpipe/LICENSES.md);
# only commercial-class recipes can be a default. `chunk` bounds one leased run so a lease stays under about ten minutes.
RECIPES = {
    "klein": {"engine": "klein", "class": "commercial", "chunk": 40},
    "klein_exp": {"engine": "klein", "class": "commercial", "chunk": 40, "wording": "explicit"},
    # Round 2: wording chosen on tuning briefs (`gbriefs.PACKS["final"]`), and a retry recipe whose later seeds also change the
    # wording (plain, explicit, tuned, tuned), so a brief that fails for its wording is not asked the same way four times.
    "klein_tuned": {"engine": "klein", "class": "commercial", "chunk": 40, "wording": "tuned"},
    # The retry recipe on top of the tuned wording: the first seed is the single-seed default, later seeds change the wording again.
    "klein_tretry": {"engine": "klein", "class": "commercial", "chunk": 40, "wording": ["tuned", "tuned+explicit", "explicit", "plain"]},
    "klein_t1": {"engine": "klein", "class": "commercial", "chunk": 40, "wording": "tuned:t1"},  # candidate packs, tuning briefs only
    "klein_t2": {"engine": "klein", "class": "commercial", "chunk": 40, "wording": "tuned:t2"},
    "klein_retry": {"engine": "klein", "class": "commercial", "chunk": 40, "wording": ["plain", "explicit", "tuned", "tuned"]},
    "klein_base": {"engine": "klein", "variant": "klein-base-4b", "class": "commercial", "chunk": 12},
    # The reference arm: the same engine with `references` (one passing render of a tuning brief), on the reference briefs only.
    "klein_ref": {"engine": "klein", "class": "commercial", "chunk": 40, "arm": "ref"},
    "sdxl": {"engine": "sdxl", "class": "commercial", "chunk": 30},
    "sdxl_neg": {"engine": "sdxl", "class": "commercial", "chunk": 30, "options": {"negative": NEG}},
    "zimage": {"engine": "zimage", "class": "commercial", "chunk": 40},
    "zimage_tuned": {"engine": "zimage", "class": "commercial", "chunk": 40, "wording": "tuned"},
    # zimage on the gap-cluster briefs only (lettering, painterly portraits, dark fantasy, ink, sheets, mecha): the blind spots, where a win is plausible
    "zimage_gap": {"engine": "zimage", "class": "commercial", "chunk": 40, "clusters": list(gbriefs.CLUSTER_NOUNS)},
    # A finish step on a render: the CPU `pixelize` snap to a grid (grid = pixel size in output pixels), then a nearest-neighbour upscale.
    "klein_px8": {"base": "klein", "class": "commercial", "styles": ["pixel_art"], "finish": {"grid": 8, "colors": 24}},
    "klein_px16": {"base": "klein", "class": "commercial", "styles": ["pixel_art"], "finish": {"grid": 16, "colors": 24}},
    "sdxl_px8": {"base": "sdxl", "class": "commercial", "styles": ["pixel_art"], "finish": {"grid": 8, "colors": 24}},
    # Non-commercial weights: measured as facts for a caller who opts in, never a default.
    "klein9b": {"engine": "klein", "variant": "klein-9b", "class": "non_commercial", "chunk": 24},
    # An anime checkpoint: benched on the style groups it is made for (a photo or a pixel sprite is not its job), one fifth of the cost.
    "anime": {"engine": "anime", "class": "non_commercial", "chunk": 24,
              "styles": ["cel_anime", "chibi_cute", "comic_manga", "semi_real", "line_art"]},
    # The routing question of the gap corpus: a cyborg or mecha brief in a non-anime style sent to the anime checkpoint instead of `klein`.
    "anime_mecha": {"engine": "anime", "class": "non_commercial", "chunk": 24, "clusters": ["mecha_cyborg"]},
}
ENGINE_OPTIONS = json.loads(os.environ.get("GEN_OPTIONS", "{}"))  # extra step options for a study run

# Advisory by design: a role or phrase noun (gardener, two chefs cooking together), which zero-shot SigLIP ranks poorly even on clean renders (`gembed.prompt_name`).
# The other learned readings decide only when their plants pass the bars (`advisory_unvalidated`).
ADVISORY = ("prompt_match_role",) + FROZEN

VARIABLES = [
    {"name": "style", "values": list(gbriefs.STYLES),
     "why": "Each style group asks for different pixels: a grid and small palette, ink on paper, flat fills, photographic texture."},
    {"name": "subject", "values": list(gbriefs.SUBJECTS),
     "why": "A figure, an object, several figures, an effect and a full-bleed scene fail differently (cropping, a busy backdrop, a duplicated or missing subject)."},
    {"name": "cluster", "values": list(gbriefs.CLUSTER_NOUNS) + ["none"],
     "why": "Gap clusters of liked public images the grid would not reach (painterly portraits, dark fantasy, East Asian ink, game sheets, mecha, lettering)."},
    {"name": "split", "values": ["tune", "held", "held1"],
     "why": "Recipes are chosen on tune briefs; held briefs use other nouns and are scored once, so the gap measures overfitting. held1 is round 1's held set, kept for the same-briefs comparison."},
    {"name": "engine", "values": list(RECIPES), "why": "Engine, variant and options a caller can set; commercial and non-commercial weights are separate classes."},
    {"name": "seed", "values": list(SEEDS), "why": "The first seed is the single-seed rate; later seeds measure whether a failure is noise or systematic."},
    {"name": "colour", "values": list(gbriefs.COLOURS) + ["none"], "why": "The named hue is measured on the subject; some hues sit next to skin and wood tones."},
    {"name": "canvas", "values": ["832x1216", "1024x1024", "1216x832"], "why": "Portrait, square and landscape canvases of about one megapixel, each a multiple of 16."},
    {"name": "wording", "values": ["plain", "explicit", "tuned", "retry"], "why": "Whether the prompt also says the subject is single and uncropped (explicit), carries the clauses tuning chose (tuned), or changes wording on each retry seed (retry)."},
]


# ---------------------------------------------------------------- items

def _style_model_id() -> str:
    """Digest of the fitted style model, so a refit re-scores every row (the model is not in the code hash)."""
    path = art_paths.runtime_home / "output/blocks/generate/style_model.json"
    return hashlib.sha1(path.read_bytes()).hexdigest()[:12] if path.is_file() else "none"


def briefs_by_case(cases):
    return {c["id"]: c["brief"] for c in cases if c.get("brief")}


def _vars(brief, engine, rank=None):  # noqa: D103
    return {"style": brief["style"], "subject": brief["subject"], "split": brief["split"], "engine": engine,
            "cluster": brief.get("cluster") or "none",
            "colour": brief["colour"] or "none", "canvas": "x".join(map(str, brief["size"])),
            "wording": _wording_name(engine)}


DEFAULT_ENGINES = ("klein", "klein_exp", "klein_tuned", "klein_retry", "klein_tretry", "klein_px8", "klein_px16", "klein_ref")


def _wording_name(engine: str) -> str:
    w = RECIPES[base_of(engine)].get("wording", "plain") if engine in RECIPES else "plain"
    return "retry" if isinstance(w, (list, tuple)) else w.partition(":")[0]


def items(cases, ctx):
    # Other recipes (zimage, sdxl, the non-commercial and pilot recipes) run only when named in GEN_ENGINES.
    chosen = {s.strip() for s in os.environ.get("GEN_ENGINES", ",".join(DEFAULT_ENGINES)).split(",") if s.strip()}
    store = RenderStore()
    model = _style_model_id()
    layer = os.environ.get("GEN_LAYER")  # `base` limits a study run to the base layer of briefs (see `gbriefs.briefs`)
    styles = [x for x in os.environ.get("GEN_STYLES", "").split(",") if x]  # a study run on some style groups only
    for case in cases:
        brief = case.get("brief")
        if not brief or (layer and brief.get("layer", "base") != layer) or (styles and brief["style"] not in styles):
            continue
        for engine in RECIPES:
            if engine not in chosen or ("styles" in RECIPES[engine] and brief["style"] not in RECIPES[engine]["styles"]):
                continue
            if "clusters" in RECIPES[engine] and brief.get("cluster") not in RECIPES[engine]["clusters"]:
                continue
            if (RECIPES[engine].get("arm") == "ref") != ("ref_of" in brief):
                continue  # reference briefs run only on the reference arm, and it runs only on them
            for rank, seed in enumerate(SEEDS):
                row = {"case": case["id"], "variant": f"{engine}@seed{seed}", "engine": engine, "seed": seed,
                       "vars": _vars(brief, engine), "params": {"rank": rank, "brief": brief["id"], "style_model": model}}
                if rank:
                    row["retry"] = rank
                yield row
    # controls and plants: made from stored renders of the cases in this run (CPU)
    if os.environ.get("GEN_NO_PLANTS"):  # a render-only pass: the scoring pass adds controls and plants
        return
    pool = store.sources([c["brief"] for c in cases if c.get("brief")])
    for row in gplants.items(pool, PLANTS_PER_CHECK):
        yield row


# ---------------------------------------------------------------- render store and rendering

def render_root() -> Path:
    return art_paths.runtime_home / "output/blocks/generate/renders"


def base_of(engine: str) -> str:
    return RECIPES[engine].get("base", engine)


def _options(engine: str) -> dict:
    engine = base_of(engine)
    return {**RECIPES[engine].get("options", {}), **ENGINE_OPTIONS}


def wording_at(engine: str, rank: int) -> str:
    w = RECIPES[base_of(engine)].get("wording", "plain")
    return w[min(rank, len(w) - 1)] if isinstance(w, (list, tuple)) else w


def prompt_for(engine: str, brief: dict, rank: int = 0) -> str:
    text, w = brief["prompt"], wording_at(engine, rank)
    if w == "explicit":
        text += gbriefs.explicit(brief)
    elif w == "tuned+explicit":
        text += gbriefs.tuned(brief) + gbriefs.explicit(brief)
    elif w.startswith("tuned"):
        text += gbriefs.tuned(brief, w.partition(":")[2] or "final")
    return text


def style_for(engine: str, brief: dict, rank: int = 0) -> str:
    w = wording_at(engine, rank)
    return gbriefs.tuned_style(brief, w.partition(":")[2] or "final") if w.startswith("tuned") else brief["style_text"]


def render_key(engine: str, seed: int, brief: dict) -> str:
    """Content hash of what is rendered (engine, options, final prompt and style phrase, size, seed): two recipes that send the same
    request to the same engine share a render, whatever their names."""
    rank = SEEDS.index(seed) if seed in SEEDS else 0
    text, style = prompt_for(engine, brief, rank), style_for(engine, brief, rank)
    changed = (text, style) != (brief["prompt"], brief["style_text"])
    spec = {k: RECIPES[base_of(engine)].get(k) for k in ("engine", "variant")}
    spec["wording"] = ({"explicit": "explicit", "tuned+explicit": "tuned+explicit"}.get(wording_at(engine, rank), "tuned")) if changed else None
    parts = [RENDER_VERSION, spec, _options(engine), text, style, brief["size"], seed]
    if RECIPES[engine].get("finish"):
        parts.append(RECIPES[engine]["finish"])  # a derived recipe keys on its finish; a plain one keeps its earlier key
    if RECIPES[engine].get("arm"):
        parts.append(RECIPES[engine]["arm"])
    if brief.get("ref_path"):
        parts.append(hashlib.sha1(Path(brief["ref_path"]).read_bytes()).hexdigest()[:12])
    blob = json.dumps(parts, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:20]


def _adopt(engine: str, key: str, own: Path) -> None:
    """Link a finished render of the same request made under another recipe (same engine, variant and options) into this recipe's folder."""
    mine = {k: RECIPES[base_of(engine)].get(k) for k in ("engine", "variant")} | {"o": _options(engine)}
    for other in RECIPES:
        if other == engine or RECIPES[other].get("finish") or RECIPES[other].get("arm") or RECIPES[engine].get("finish") or RECIPES[engine].get("arm"):
            continue
        if {k: RECIPES[base_of(other)].get(k) for k in ("engine", "variant")} | {"o": _options(other)} != mine:
            continue
        src = render_root() / other / key
        if (src / "out.png").is_file():
            own.mkdir(parents=True, exist_ok=True)
            for f in ("out.png", "run.json"):
                if (src / f).is_file() and not (own / f).exists():
                    os.link(src / f, own / f)
            return


class RenderStore:
    """Finished renders: `renders/<engine>/<key>/out.png` and `run.json`. Sources for controls and plants come from here."""

    def path(self, engine, seed, brief, adopt=True) -> Path:
        if "ref_of" in brief and "ref_path" not in brief:
            brief = {**brief, "ref_path": reference_for(brief, self)}
        key = render_key(engine, seed, brief)
        own = render_root() / engine / key
        if adopt and not (own / "out.png").is_file():
            _adopt(engine, key, own)
        return own

    def sources(self, briefs: list[dict]) -> list[dict]:
        out = []
        for b in briefs:
            ref = reference_for(b, self) if "ref_of" in b else None
            if "ref_of" in b and ref is None:
                continue
            for engine in RECIPES:
                if (RECIPES[engine].get("arm") == "ref") != ("ref_of" in b):
                    continue
                for seed in SEEDS:
                    p = self.path(engine, seed, b, adopt=False)
                    if (p / "out.png").is_file():
                        out.append({"brief": b, "engine": engine, "seed": seed, "path": str(p / "out.png"),
                                    "key": p.name, **({"ref": ref} if ref else {})})
        return out


def _stage(path) -> str:
    """Copy a reference into the project's tmp folder and name it relative to the code root, as the edit bench stages its inputs."""
    root = art_paths.code_root.resolve()
    dst = root / "data/artpipe/tmp/bench_generate" / f"{hashlib.sha1(Path(path).read_bytes()).hexdigest()[:16]}.png"
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.is_file():
        shutil.copyfile(path, dst)
    return dst.relative_to(root).as_posix()


_REFS: dict = {}


def reference_for(brief: dict, store=None):
    """The first passing render (by every pixel check) of the tuning brief a reference brief draws again, from the klein recipe.
    None when no render passes: that reference brief is skipped (its row counts nowhere)."""
    if brief["id"] in _REFS:
        return _REFS[brief["id"]]
    store = store or RenderStore()
    src = gbriefs.by_id()[brief["ref_of"]]
    for seed in SEEDS:
        p = store.path("klein", seed, src) / "out.png"
        if p.is_file() and all(c["pass"] for c in gmetrics.score(load_rgb(p), src)):
            _REFS[brief["id"]] = str(p)
            return str(p)
    return None


def _step(sid, engine, seed, brief):
    rank = SEEDS.index(seed) if seed in SEEDS else 0
    rec = RECIPES[base_of(engine)]
    step = {"id": sid, "kind": "image", "engine": rec["engine"], "seed": seed, "size": brief["size"],
            "prompt": prompt_for(engine, brief, rank), "style": style_for(engine, brief, rank)}
    if "variant" in rec:
        step["variant"] = rec["variant"]
    if brief.get("ref_path"):
        step["references"] = [_stage(brief["ref_path"])]
    step.update(_options(engine))
    return step


def _run_leased(art_main, doc):
    import leased_run
    return leased_run.run(art_main, doc)


def _render(engine, todo, log) -> dict[str, str]:
    """todo: [(uid, seed, brief, store_dir)] -> {uid: error}. Runs of at most the recipe's `chunk` jobs."""
    import main as art_main
    errors = {}
    chunk = RECIPES[base_of(engine)].get("chunk", 24)
    n_runs = -(-len(todo) // chunk)
    size = -(-len(todo) // max(1, n_runs))
    for offset in range(0, len(todo), size):
        part = todo[offset:offset + size]
        steps, by_sid = [], {}
        for idx, (uid, seed, brief, store) in enumerate(part):
            sid = f"gn_{offset + idx:03d}"
            steps.append(_step(sid, engine, seed, brief))
            by_sid[sid] = (uid, store)
        t0 = time.perf_counter()
        try:
            res = _run_leased(art_main, {"seed": 17, "steps": steps})
        except Exception as exc:  # a failed run is recorded on its rows and the group goes on
            for uid, _ in by_sid.values():
                errors[uid] = f"{type(exc).__name__}: {exc}"[:500]
            continue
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
            pngs = sorted((path.parent / sid).glob("pass-01.png"))
            if rep.get("state") != "ok" or not pngs:
                errors[uid] = str(rep.get("error") or doc.get("error") or f"state={rep.get('state')}")[:500]
                continue
            store.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(pngs[0], store / "out.png")
            (store / "run.json").write_text(json.dumps({"manifest": str(rel), "step": sid, "seconds": rep.get("seconds"),
                                                        "engine": engine, "render_version": RENDER_VERSION,
                                                        "run_seconds": round(time.perf_counter() - t0, 1),
                                                        "run_jobs": len(part)}) + "\n")
            ok += 1
        log({"run": str(rel), "engine": engine, "jobs": len(part), "ok": ok, "seconds": round(time.perf_counter() - t0, 1)})
    return errors


class embed_lease:
    """Hold the GPU lease while SigLIP runs (`GEN_EMBED_CPU=1` runs it on the CPU instead, no lease)."""

    def __enter__(self):
        self.cm = None
        if not os.environ.get("GEN_EMBED_CPU"):
            import broker_runner
            self.cm = broker_runner.gpu({"model": "generate:siglip", "task": "bench:generate:embed", "resources": {"estimated": True}}, 1, None)
            self.cm.__enter__()
        return self

    def __exit__(self, *exc):
        if self.cm is not None:
            return self.cm.__exit__(*exc)


def finish(engine: str, src: Path, dest: Path) -> float:
    """Apply a derived recipe's finish to a base render (CPU). Returns the seconds it took."""
    t0 = time.perf_counter()
    spec = RECIPES[engine]["finish"]
    import pixelize
    rgb = load_rgb(src)
    h, w = rgb.shape[:2]
    k = spec["grid"]
    rgba = np.dstack([rgb, np.full(rgb.shape[:2], 255, np.uint8)])
    snapped, _ = pixelize.pixelize_array(rgba, size=[w // k, h // k], colors=spec["colors"])
    big = pixelize.upscale_nearest(snapped, k)
    dest.mkdir(parents=True, exist_ok=True)
    Image.fromarray(big[..., :3]).save(dest / "out.png")
    return time.perf_counter() - t0


def load_rgb(path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def score_image(path, brief, extra=None) -> list[dict]:
    checks = gmetrics.score(load_rgb(path), brief)
    for c in extra or []:  # a reading from outside gmetrics may leave `pass` to the harness; the adaptive seeds need it now
        if "pass" not in c:
            c = {**c, "pass": {"<=": c["value"] <= c["limit"], ">=": c["value"] >= c["limit"]}[c["op"]]}
        checks.append(c)
    return checks


def run_group(engine, items_list, ctx):
    if engine == "zplants":
        yield from gplants.run(items_list, ctx, score_image, RenderStore())
        return
    if engine == "zlearned":
        with embed_lease():
            yield from gplants.run(items_list, ctx, score_image, RenderStore())
        return
    log_path = render_root() / "runs.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(row):
        with open(log_path, "a") as f:
            f.write(json.dumps({"at": time.strftime("%Y-%m-%dT%H:%M:%S"), **row}) + "\n")
        print(json.dumps({"bench_generate_run": row}), file=sys.stderr, flush=True)

    store_api = RenderStore()
    rows: dict = {}
    for item in items_list:
        rows.setdefault(item["case"], []).append(item)
    pending = {k: sorted(v, key=lambda i: i["params"]["rank"]) for k, v in rows.items()}
    briefs = {c: ctx["cases"][c]["brief"] for c in pending}
    skipped_refs = set()
    for c, b in list(briefs.items()):
        if "ref_of" in b:
            ref = reference_for(b, store_api)
            if ref is None:
                skipped_refs.add(c)
            else:
                briefs[c] = {**b, "ref_path": ref}
    done: dict = {}
    for rank in range(len(SEEDS)):
        todo, wave = [], []
        for case, seq in pending.items():
            item = next((i for i in seq if i["params"]["rank"] == rank), None)
            if item is None:
                continue
            if case in skipped_refs:
                wave.append((item, None))  # no passing reference render exists: counts nowhere
                continue
            if any(done.get(i["uid"]) for i in seq if i["params"]["rank"] < rank):
                wave.append((item, None))  # an earlier seed passed: this one is not needed
                continue
            store = store_api.path(engine, item["seed"], briefs[case])
            wave.append((item, store))
            bstore = store_api.path(base_of(engine), item["seed"], briefs[case])
            if not (store / "out.png").is_file() and not (bstore / "out.png").is_file():
                todo.append((item["uid"], item["seed"], briefs[case], bstore))
        errors = _render(base_of(engine), todo, log) if todo else {}
        if "finish" in RECIPES[engine]:
            for item, store in wave:
                bstore = store_api.path(base_of(engine), item["seed"], briefs[item["case"]]) if store is not None else None
                if store is not None and not (store / "out.png").is_file() and (bstore / "out.png").is_file():
                    secs = finish(engine, bstore / "out.png", store)
                    base_run = json.loads((bstore / "run.json").read_text())
                    (store / "run.json").write_text(json.dumps({**base_run, "seconds": round((base_run.get("seconds") or 0) + secs, 3),
                                                                "finish_seconds": round(secs, 3), "base": base_of(engine)}) + "\n")
        ready = [(item, store) for item, store in wave if store is not None and not errors.get(item["uid"]) and (store / "out.png").is_file()]
        extras = _learned(ready, briefs)
        for item, store in wave:
            if store is None:
                done[item["uid"]] = None
                yield item, {"checks": [], "skip": True, "seconds": 0}
                continue
            if errors.get(item["uid"]) or not (store / "out.png").is_file():
                done[item["uid"]] = False
                yield item, {"checks": [], "error": errors.get(item["uid"]) or "no render"}
                continue
            checks = score_image(store / "out.png", briefs[item["case"]], extras.get(item["uid"]))
            done[item["uid"]] = bool(checks) and all(c["pass"] for c in checks if c["name"] not in ADVISORY)
            run = json.loads((store / "run.json").read_text())
            yield item, {"checks": checks, "seconds": run.get("seconds"), "output": str(store / "out.png"), "render": store.name}


def _learned(ready, briefs) -> dict:
    """SigLIP checks for the renders of one wave, by item uid (nothing when GEN_NO_EMBED is set)."""
    if not ready or os.environ.get("GEN_NO_EMBED"):
        return {}
    import gembed
    with embed_lease():
        got = gembed.extra_checks([str(s / "out.png") for _, s in ready], [briefs[i["case"]] for i, _ in ready],
                                  [s.name for _, s in ready])
        refs = [k for k, (i, _) in enumerate(ready) if briefs[i["case"]].get("ref_path")]
        if refs:
            cand = gembed.raw_embeddings([str(ready[k][1] / "out.png") for k in refs])
            ref = gembed.raw_embeddings([briefs[ready[k][0]["case"]]["ref_path"] for k in refs])
            for k, c, r in zip(refs, cand, ref):
                got[k].append(gembed.ref_check(c, r))
    return {item["uid"]: c for (item, _), c in zip(ready, got)}
