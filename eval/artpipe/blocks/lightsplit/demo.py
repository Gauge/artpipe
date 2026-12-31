"""Dev-only demo: flat-lit layered exports of random highly liked, strictly safe Civitai images.

    "$PY" eval/artpipe/blocks/lightsplit/demo.py --out DIR [--n 8] [--seed 17] [--top 1000] [--pool FILE]
        [--engine anchored] [--ab marigold] [--max-side 1024] [--fill shared|cpu] [--no-repro]

Selection (logged in `picks.json`, every pick reported, failures included; no cherry-picking):
- rows of the downloaded liked pool (`data/artpipe/civitai/liked_pool/downloaded.jsonl` under the runtime
  home) whose Civitai rating is the strictest safe level (`nsfw_level` "None"; a numeric level must be 1);
- absolute minor-term exclusion: any `MINOR_TERMS` substring anywhere in the row's text (prompt, negative
  prompt, metadata, tags), case-insensitive, with `_` and `-` read as spaces;
- reproducible metadata only (`repro.recipe`: prompt, seed, sampler and size, base-model family with an
  installed `./art` engine of the same family; LoRAs optional); `--any-metadata` drops this rule;
- the `--top` rows by reaction weight (rows whose file is missing are skipped and counted), then `--n` picks
  by `random.Random(seed)`.

Every pick is first reproduced with one `./art` job from its recipe; the render and its SigLIP similarity
to the original (the civgaps measure) are logged and copied into the export's `recipe/` folder as evidence.
Per image (the original, resized to `--max-side`): layering with the current best blocks (SAM 3 discovery,
Depth Anything V2 depth order, FeyNobg edge matting, `layer_steps` order, shadow, fill and clean), where the
hidden fill is the shared one (FLUX.2 Klein, `repro.fill_recipe`; `--fill cpu` is the
baseline), Marigold normals when installed, then `light_split` and `flatlit.write` to `DIR/IMAGE_ID/`. `--ab ENGINE` also writes the
same image with another light engine to `DIR/../demo_ab/ENGINE/IMAGE_ID/`. `preview.png` shows the source,
recomposite, albedo, shading, highlight, normals and two relights.

These are third-party images: local testing only, never committed, never shipped.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import re
import shutil
import sys
import tempfile
import time
import traceback

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
sys.path.insert(0, str(HERE))

MINOR_TERMS = ("loli", "shota", "child", "kid", "teen", "schoolgirl", "school girl", "underage", "young girl",
               "little girl", "petite")
RIGHTS = "third-party Civitai image: local testing only, never committed, never shipped"
RELIGHTS = {
    "warm_right": {"key": {"direction": [0.7, 0.3, 0.65], "colour": [1.0, 0.92, 0.8], "intensity": 0.75},
                   "ambient": [0.22, 0.25, 0.34]},
    "cool_top": {"key": {"direction": [-0.15, 0.9, 0.4], "colour": [0.8, 0.9, 1.0], "intensity": 0.75},
                 "ambient": [0.3, 0.25, 0.25]},
}


def _texts(value, out):
    if isinstance(value, str):
        out.append(value)
    elif isinstance(value, dict):
        for v in value.values():
            _texts(v, out)
    elif isinstance(value, (list, tuple)):
        for v in value:
            _texts(v, out)
    return out


def minor_hits(row):
    text = " ".join(_texts(row, [])).lower()
    text = re.sub(r"[_\-]+", " ", text)
    return sorted({t for t in MINOR_TERMS if t in text})


def strict_safe(row):
    level = row.get("nsfw_level")
    if level is None:
        return False
    if isinstance(level, (int, float)):
        return int(level) == 1
    return str(level) in ("None", "1", "PG")


def select(pool_path, *, n, seed, top, image_root, reproducible=True):
    """Seeded picks among the `top` highest-weight eligible rows. Only those rows' files are checked on disk
    (the pool can sit on a slow drive); a row whose file is missing is skipped and counted. With
    `reproducible`, eligible rows also need a `repro.recipe` (metadata our `./art` engines can reproduce); the
    recipe is stored on the row as `_recipe` and every rejection reason is counted."""
    import repro

    rows, stats = [], {"pool": 0, "not_strict_safe": 0, "minor_terms": 0, "missing_file": 0}
    with Path(pool_path).open() as fh:
        for line in fh:
            row = json.loads(line)
            stats["pool"] += 1
            if not strict_safe(row):
                stats["not_strict_safe"] += 1
                continue
            if minor_hits(row):
                stats["minor_terms"] += 1
                continue
            if reproducible:
                rec, why = repro.recipe(row)
                if rec is None:
                    stats[f"not_reproducible:{why}"] = stats.get(f"not_reproducible:{why}", 0) + 1
                    continue
                row["_recipe"] = rec
            rows.append(row)
    rows.sort(key=lambda r: (-float(r.get("weight") or 0), r["id"]))
    head = []
    for row in rows:
        if len(head) >= top:
            break
        if not row.get("file") or not (image_root / row["file"]).is_file():
            stats["missing_file"] += 1
            continue
        head.append(row)
    stats.update({"eligible": len(rows), "top": len(head),
                  "weight_floor": head[-1]["weight"] if head else None, "weight_max": head[0]["weight"] if head else None})
    picks = random.Random(seed).sample(head, min(n, len(head)))
    return picks, stats


def _load(path, max_side):
    import numpy as np
    from PIL import Image, ImageOps

    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        scale = min(1.0, max_side / max(im.size))
        if scale < 1.0:
            im = im.resize((round(im.width * scale), round(im.height * scale)), Image.Resampling.LANCZOS)
        return np.asarray(im.convert("RGBA"))


def preview(folder, out=None):
    """Contact sheet of a flatlit folder: source, composite, albedo, shading, highlight, normals, relights."""
    import numpy as np
    from PIL import Image, ImageDraw
    import flatlit
    import layerset
    import light_split

    folder = Path(folder)
    doc = json.loads((folder / "flatlit.json").read_text())
    with Image.open(folder / "source.png") as im:
        src = np.asarray(im.convert("RGBA"))
    h, w = src.shape[:2]
    stacks = {k: layerset.LayerSet(w, h) for k in ("albedo", "shading", "highlight", "normals", *RELIGHTS)}
    for i, row in enumerate(doc["layers"]):
        m = flatlit.load_maps(folder, row["name"])
        a = m["alpha"]

        def put(key, rgb):
            stacks[key].add(f"l{i}", np.dstack([rgb, a]).astype(np.uint8), z=float(i))
        put("albedo", m["albedo"])
        put("shading", m["shading"])
        put("highlight", m["highlight"])
        put("normals", np.rint((m["normal"] * 0.5 + 0.5) * 255).astype(np.uint8))
        for key, light in RELIGHTS.items():
            put(key, light_split.relight(m["albedo"], m["normal"], light))
    with Image.open(folder / "composite.png") as im:
        comp = np.asarray(im.convert("RGBA"))
    tiles = [("source", src), ("composite", comp)] + [(k, s.composite()) for k, s in stacks.items()]
    cols = 4
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (w * cols, h * rows), (60, 60, 60))
    draw = ImageDraw.Draw(sheet)
    for i, (name, t) in enumerate(tiles):
        im = Image.fromarray(t).convert("RGBA")
        bg = Image.new("RGBA", im.size, (128, 128, 128, 255))
        bg.alpha_composite(im)
        x, y = (i % cols) * w, (i // cols) * h
        sheet.paste(bg.convert("RGB"), (x, y))
        draw.rectangle((x, y, x + 8 * len(name) + 6, y + 14), fill=(0, 0, 0))
        draw.text((x + 3, y + 2), name, fill=(255, 255, 255))
    out = Path(out or folder / "preview.png")
    scale = min(1.0, 2400 / sheet.width)
    if scale < 1.0:
        sheet = sheet.resize((round(sheet.width * scale), round(sheet.height * scale)), Image.Resampling.LANCZOS)
    sheet.save(out)
    return out


def _flat_colours(picks, srcs, folder, log):
    """Klein edit "flat colours" of each source (one `./art` job), as linear albedo for `albedo_image`; None
    where the edit failed. The edit outputs are logged per pick."""
    import numpy as np
    from PIL import Image
    import light_split
    import repro

    folder.mkdir(parents=True, exist_ok=True)
    items = []
    for r, src in zip(picks, srcs):
        p = folder / f"{r['id']}.png"
        Image.fromarray(src[..., :3]).save(p)
        items.append((r["id"], p, (src.shape[1], src.shape[0])))
    made = repro.run_steps(repro.flat_steps(items), launcher=str(ROOT / "art"), code_root=ROOT,
                           name=f"flatlit_flat_{datetime.now().strftime('%Y%m%d%H%M%S')}")
    out = []
    for r, src, row in zip(picks, srcs, log["picks"]):
        got = made.get(str(r["id"]), {"error": "missing"})
        row["flat_colours"] = {**got, "engine": "klein edit", "prompt": repro.FLAT_PROMPT, "licence": "apache-2.0"}
        if not got.get("render"):
            out.append(None)
            continue
        with Image.open(got["render"]) as im:
            rgb = np.asarray(im.convert("RGB").resize((src.shape[1], src.shape[0]), Image.Resampling.LANCZOS))
        out.append(light_split.to_linear(rgb))
    return out


def ab_only(args):
    """Second light engine on finished exports: reload each pick's layer stack and depth, split again, and write
    `--out/../demo_ab/ENGINE/IMAGE_ID/`; the results go into `--out/picks.json` under `ab`."""
    import numpy as np
    from PIL import Image
    import flatlit
    import layerset
    import light_models
    import light_split

    log = json.loads((args.out / "picks.json").read_text())
    eng = args.ab_only
    rows = [p for p in log["picks"] if p.get("status") == "ok"]
    picks, srcs, folders = [], [], []
    for row in rows:
        folder = args.out / str(row["id"])
        with Image.open(folder / "source.png") as im:
            srcs.append(np.asarray(im.convert("RGBA")))
        picks.append({"id": row["id"]})
        folders.append(folder)
    if eng == "albedo_image":
        albedos = _flat_colours(picks, srcs, args.out.parent / "flat_inputs", {"picks": rows})
    elif eng == "marigold":
        albedos = [r_["albedo"] for r_ in light_models.intrinsics([f / "source.png" for f in folders], priority=1)]
    else:
        raise SystemExit(f"--ab-only takes albedo_image or marigold, not {eng}")
    for row, src, folder, alb in zip(rows, srcs, folders, albedos):
        rec = {"engine": eng}
        try:
            if alb is None:
                raise RuntimeError("no albedo image")
            layers = layerset.load(folder)
            doc = json.loads((folder / "flatlit.json").read_text())
            depth = np.zeros(src.shape[:2], np.float32)     # visible depth: each layer's depth where it is on top
            for lay in doc["layers"]:
                with Image.open(folder / lay["files"]["depth"]) as im, Image.open(folder / lay["files"]["mask"]) as mk:
                    d, m = np.asarray(im).astype(np.float32) / 65535.0, np.asarray(mk.convert("L")) > 127
                depth[m] = d[m]
            sp = light_split.split(src, layers, engine=eng, normals="blend", depth=depth, seed=args.seed, albedo=alb)
            dest = args.out.parent / "demo_ab" / eng / str(row["id"])
            if dest.exists():
                shutil.rmtree(dest)
            meta = {**doc.get("meta", {}), "light": light_split.ENGINE_INFO[eng],
                    "albedo_source": row.get("flat_colours") if eng == "albedo_image" else "marigold-iid-lighting-v1-1"}
            flatlit.write(dest, src, sp, layers, meta=meta)
            preview(dest)
            rec.update({"folder": str(dest), "problems": flatlit.check(dest), "light": sp.light["key"],
                        "recomposite": json.loads((dest / "flatlit.json").read_text())["recomposite"]})
        except Exception as exc:  # noqa: BLE001 - every pick is reported
            rec["error"] = f"{type(exc).__name__}: {exc}"
        row.setdefault("ab", []).append(rec)
        print(json.dumps({"id": row["id"], "ab": eng, "error": rec.get("error")}), flush=True)
    (args.out / "picks.json").write_text(json.dumps(log, indent=1) + "\n")
    return 0


GENERIC = {"object", "prop", "unlabelled", "other", "nature", "landscape", "scene", "abstract", "surreal", "role",
           "humanoid", "interior", "a", "an", "the", "shot", "close", "up", "view", "image", "picture", "style"}


def subject_words(row, limit=3):
    """Element words for discovery from a row's metadata: its subject label and the nouns after "of a"."""
    words = [w for w in str(row.get("subject") or "").replace("-", "_").split("_") if w and w not in GENERIC]
    words += re.findall(r"\bof an? ([a-z]+)", str(row.get("prompt") or "").lower())
    out = []
    for w in words:
        if w not in GENERIC and w not in out:
            out.append(w)
    return out[:limit]


class BatchRunner:
    """Collects the model-fill steps of several picks (each filling in its own thread) and runs them as one
    Artpipe job at one priority, so each model loads once. Step ids get a per-pick prefix."""

    def __init__(self, keys, priority):
        import threading
        self.priority = priority
        self.cond = threading.Condition()
        self.waiting = set(keys)
        self.steps, self.results, self.error = {}, None, None

    def runner(self, key):
        def run(steps, seed):
            with self.cond:
                self.steps[key] = [{**st, "id": f"p{key}_{st['id']}"} for st in steps]
                self.waiting.discard(key)
                self.cond.notify_all()
                self.cond.wait_for(lambda: self.results is not None or self.error is not None)
                if self.error is not None:
                    raise self.error
                reports, dirs = self.results
            pre = f"p{key}_"
            return ({k[len(pre):]: v for k, v in reports.items() if k.startswith(pre)},
                    {k[len(pre):]: v for k, v in dirs.items() if k.startswith(pre)})
        return run

    def done(self, key):
        with self.cond:
            self.waiting.discard(key)
            self.cond.notify_all()

    def execute(self, seed):
        import broker_runner
        import main as art_main
        import paths as art_paths

        with self.cond:
            self.cond.wait_for(lambda: not self.waiting)
            steps = [st for k in sorted(self.steps) for st in self.steps[k]]
        reports, dirs = {}, {}
        try:
            for offset in range(0, len(steps), 24):
                with broker_runner.group():
                    res = art_main.run({"seed": int(seed), "steps": steps[offset:offset + 24]}, priority=self.priority)
                rel = res.get("manifest")
                if not rel:
                    raise RuntimeError(f"model fill run failed: {str(res.get('error') or res)[:300]}")
                manifest = art_paths.runtime_home / rel
                if not manifest.is_file():
                    manifest = art_paths.code_root / rel
                for st in json.loads(manifest.read_text(encoding="utf-8")).get("steps", []):
                    reports[st["id"]], dirs[st["id"]] = st, manifest.parent / st["id"]
            with self.cond:
                self.results = (reports, dirs)
                self.cond.notify_all()
        except Exception as exc:  # noqa: BLE001 - every waiting pick gets the error (its CPU fill stays)
            with self.cond:
                self.error = exc
                self.cond.notify_all()
        return len(steps)


def _batch_fill(picks, srcs, built, args):
    """{pick index: (layers, fill report or exception, recipe, note, seconds)} with all model fills in one run."""
    import threading
    import layer_steps
    import repro

    batch = BatchRunner(built, args.priority)
    out = {}

    def work(i):
        t = time.time()
        frec, fnote = repro.fill_recipe(picks[i].get("_recipe"), args.fill)
        try:
            layers, frep = layer_steps.fill(built[i], srcs[i], engine=args.fill if frec else "cpu", seed=args.seed,
                                            recipe=frec, runner=batch.runner(i))
            out[i] = (layers, frep, frec, fnote, round(time.time() - t, 1))
        except Exception as exc:  # noqa: BLE001
            out[i] = (built[i], exc, frec, fnote, round(time.time() - t, 1))
        finally:
            batch.done(i)

    threads = [threading.Thread(target=work, args=(i,), daemon=True) for i in built]
    for th in threads:
        th.start()
    batch.execute(args.seed)
    for th in threads:
        th.join()
    return out


def _recipe_evidence(dest, r, row):
    """The pick's reproduction recipe, its render and similarity, beside the export (`recipe/`)."""
    if not r.get("_recipe"):
        return
    folder = Path(dest) / "recipe"
    folder.mkdir(exist_ok=True)
    rep = row.get("reproduction") or {}
    if rep.get("render") and Path(rep["render"]).is_file():
        shutil.copyfile(rep["render"], folder / "reproduction.png")
    doc = {"image_id": r["id"], "source_url": r.get("url"), "recipe": r["_recipe"], "reproduction": rep,
           "fill": row.get("fill"), "rights": RIGHTS,
           "note": "reproduction.png is our ./art render from the recipe (evidence only); layering used the "
                   "original image (source.png)"}
    (folder / "recipe.json").write_text(json.dumps(doc, indent=1) + "\n")


def main(argv=None):
    import numpy as np
    import paths
    import repro

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--top", type=int, default=1000, help="pick among this many highest-weight eligible rows")
    ap.add_argument("--pool", type=Path, help="liked pool JSONL (default: the runtime home's downloaded.jsonl)")
    ap.add_argument("--engine", default="anchored")
    ap.add_argument("--ab", action="append", default=[], help="also write another light engine (marigold)")
    ap.add_argument("--max-side", type=int, default=1024)
    ap.add_argument("--matte", default="feynobg")
    ap.add_argument("--normals", choices=("marigold", "cpu"), default="marigold",
                    help="marigold normals when installed, or the CPU depth + bevel blend")
    ap.add_argument("--fill", choices=("shared", "cpu"), default="shared",
                    help="hidden-area fill: the shared one with FLUX.2 Klein (default), or the CPU baseline")
    ap.add_argument("--no-repro", action="store_true", help="skip the reproduction run (recipes are still logged)")
    ap.add_argument("--repro-manifest", type=Path, help="reuse the renders of an earlier reproduction run")
    ap.add_argument("--any-metadata", action="store_true",
                    help="drop the reproducibility filter (the first demo's selection rule)")
    ap.add_argument("--ab-only", metavar="ENGINE",
                    help="A/B from the finished exports in --out (their saved layer stacks): albedo_image or marigold")
    ap.add_argument("--priority", type=int, default=3, help="broker priority for every GPU step")
    ap.add_argument("--select-only", action="store_true")
    args = ap.parse_args(argv)
    if args.ab_only:
        return ab_only(args)
    home = Path(__import__("os").environ.get("ARTPIPE_HOME") or paths.runtime_home)
    pool = args.pool or home / "data/artpipe/civitai/liked_pool/downloaded.jsonl"
    picks, stats = select(pool, n=args.n, seed=args.seed, top=args.top, image_root=pool.parent,
                          reproducible=not args.any_metadata)
    args.out.mkdir(parents=True, exist_ok=True)
    log = {"schema": "artpipe.flatlit_demo/1", "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "seed": args.seed, "n": args.n, "top": args.top, "pool": str(pool), "selection": stats,
           "minor_terms": list(MINOR_TERMS), "rating": "Civitai nsfw_level None (strictest safe) only",
           "rights": RIGHTS, "engine": args.engine, "ab": args.ab, "fill": args.fill,
           "reproducible_rule": None if args.any_metadata else repro.__doc__.split("\n\n")[1].replace("\n", " "),
           "picks": [{"id": r["id"], "weight": r.get("weight"), "nsfw_level": r.get("nsfw_level"),
                      "style": r.get("style"), "subject": r.get("subject"), "base_model": r.get("base_model"),
                      "author": r.get("author"), "url": r.get("url"), "file": r["file"], "recipe": r.get("_recipe"),
                      "status": "selected"}
                     for r in picks]}
    (args.out / "picks.json").write_text(json.dumps(log, indent=1) + "\n")
    print(json.dumps({"selected": [p["id"] for p in log["picks"]], "selection": stats}), flush=True)
    if args.select_only:
        return 0
    if not args.no_repro and any(r.get("_recipe") for r in picks):
        t = time.time()
        name = f"flatlit_repro_s{args.seed}_{datetime.now().strftime('%Y%m%d%H%M%S')}"
        made = repro.run([{"recipe": r.get("_recipe")} for r in picks], launcher=str(ROOT / "art"), code_root=ROOT,
                         name=name, manifest=args.repro_manifest)
        pairs = [(pool.parent / r["file"], made[str(r["id"])]["render"]) for r in picks
                 if made.get(str(r["id"]), {}).get("render")]
        sims = dict(zip([str(Path(a).stem) for a, _ in pairs], repro.similarity(pairs)))
        for r, row in zip(picks, log["picks"]):
            got = made.get(str(r["id"]), {"error": "no recipe"})
            key = Path(r["file"]).stem
            row["reproduction"] = {**got, "siglip": round(sims[key], 4) if key in sims else None,
                                   "civgaps_median_siglip": 0.806}
        log["repro_seconds"] = round(time.time() - t, 1)
        (args.out / "picks.json").write_text(json.dumps(log, indent=1) + "\n")
        print(json.dumps({"reproduced": {r["id"]: row["reproduction"].get("siglip") for r, row in
                                         zip(picks, log["picks"])}}), flush=True)
    import flatlit
    import layer_depth
    import layer_steps
    import layer_discover
    import layer_matte
    import light_models
    import light_split

    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="flatlit-demo-") as tmp:
        tmp = Path(tmp)
        srcs, paths_ = [], []
        for i, r in enumerate(picks):
            arr = _load(pool.parent / r["file"], args.max_side)
            p = tmp / f"{i:02d}.png"
            from PIL import Image
            Image.fromarray(arr).save(p)
            srcs.append(arr)
            paths_.append(p)
        timing = {}
        t = time.time()
        found = layer_discover.discover(paths_, profile="coarse", out_root=tmp / "seg", priority=args.priority)
        # The coarse vocabulary has no word for many main subjects (a flower, a jewel): when it finds nothing,
        # retry with element words from the pick's own metadata (Civitai subject label, "of a NOUN" in the prompt).
        empty = [k for k, f in enumerate(found) if not f["elements"]]
        if empty:
            extra = {k: subject_words(picks[k]) for k in empty}
            for k in empty:
                if extra[k]:
                    again = layer_discover.discover([paths_[k]], profile="coarse", out_root=tmp / f"seg{k}", priority=args.priority,
                                                    elements=[{"name": w, "prompt": w} for w in extra[k]])[0]
                    found[k] = again
                log["picks"][k]["discovery_retry"] = {"words": extra[k],
                                                      "found": [r["name"] for r in found[k]["elements"]]}
        timing["discover_s"] = round(time.time() - t, 1)
        t = time.time()
        depths = layer_depth.estimate(paths_, priority=args.priority)
        timing["depth_s"] = round(time.time() - t, 1)
        jobs = [(s, f["elements"]) for s, f in zip(srcs, found)]
        t = time.time()
        matte_reports = layer_matte.refine(jobs, engine=args.matte, workdir=tmp / "matte", priority=args.priority) if args.matte else []
        timing["matte_s"] = round(time.time() - t, 1)
        t = time.time()
        normal_maps, normal_facts = light_split.model_normals(
            paths_, use="auto" if args.normals == "marigold" else "none", priority=args.priority)
        timing["normals_s"] = round(time.time() - t, 1)
        albedos = {}
        for eng in {args.engine, *args.ab}:
            if eng == "marigold" and light_models.available("intrinsics"):
                t = time.time()
                albedos["marigold"] = [r_["albedo"] for r_ in light_models.intrinsics(paths_, priority=args.priority)]
                timing["intrinsics_s"] = round(time.time() - t, 1)
            if eng == "albedo_image":
                t = time.time()
                albedos["albedo_image"] = _flat_colours(picks, srcs, args.out.parent / "flat_inputs", log)
                timing["flat_colours_s"] = round(time.time() - t, 1)
        log["timing_gpu"] = timing
        built = {}
        for i, (r, src, f, depth) in enumerate(zip(picks, srcs, found, depths)):
            try:
                t = time.time()
                layers, _ = layer_steps.order(src, f["elements"], profile="coarse", depth_map=depth, name=str(r["id"]))
                layers, _ = layer_steps.shadow(layers, src, f["elements"])
                built[i] = layers
                log["picks"][i]["build_s"] = round(time.time() - t, 1)
            except Exception as exc:  # noqa: BLE001 - every pick is reported, failures included
                log["picks"][i].update(status="failed", error=f"{type(exc).__name__}: {exc}",
                                       trace=traceback.format_exc()[-2000:])
        t = time.time()
        fills = _batch_fill(picks, srcs, built, args)       # one Artpipe run for every pick's model fill
        log["timing_gpu"]["fill_s"] = round(time.time() - t, 1)
        for i, (r, src, f, depth, nmap) in enumerate(zip(picks, srcs, found, depths, normal_maps)):
            row = log["picks"][i]
            if i not in built:
                print(json.dumps({"id": r["id"], "status": row["status"], "error": row.get("error")}), flush=True)
                continue
            try:
                layers, frep, frec, fnote, secs = fills[i]
                if isinstance(frep, Exception):
                    raise frep
                row["fill"] = {"engine": frep.get("engine"), "note": fnote, "recipe": frec,
                               "model": frep.get("model"), "seconds": secs}
                layers, crep = layer_steps.clean(layers, src)
                row["layers"] = len(layers.layers)
                row["restored_pixels"] = crep.get("restored_pixels")
                engines = [(args.engine, args.out / str(r["id"]))] + [
                    (e, args.out.parent / "demo_ab" / e / str(r["id"])) for e in args.ab]
                for eng, dest in engines:
                    if eng == "marigold" and "marigold" not in albedos:
                        row.setdefault("skipped", []).append("marigold not installed")
                        continue
                    if eng == "albedo_image" and albedos.get(eng, [None] * len(picks))[i] is None:
                        row.setdefault("skipped", []).append("no flat-colour edit")
                        continue
                    t = time.time()
                    sp = light_split.split(src, layers, engine=eng, normals="map" if nmap is not None else "blend",
                                           normal_map=nmap, depth=depth, seed=args.seed, normal_facts=normal_facts,
                                           albedo=albedos.get(eng, [None] * len(picks))[i] if eng in albedos else None)
                    if dest.exists():
                        shutil.rmtree(dest)
                    meta = {"image_id": r["id"], "rights": RIGHTS, "source_url": r.get("url"),
                            "pipeline": {"discover": "sam3 (SAM License, conditional)",
                                         "depth": layer_depth.LICENCE, "matte": args.matte,
                                         "fill": {"cpu": "layer_fill auto, hull extent", **row["fill"]},
                                         "normals": normal_facts,
                                         "light": light_split.ENGINE_INFO[eng]},
                            "seed": args.seed, "max_side": args.max_side}
                    flatlit.write(dest, src, sp, layers, meta=meta)
                    _recipe_evidence(dest, r, row)
                    preview(dest)
                    probs = flatlit.check(dest)
                    row.setdefault("exports", []).append({"engine": eng, "folder": str(dest), "problems": probs,
                                                          "light": sp.light["key"], "fit": sp.light["fit"],
                                                          "seconds": round(time.time() - t, 1),
                                                          "recomposite": json.loads((dest / "flatlit.json").read_text())["recomposite"]})
                row["status"] = "ok"
            except Exception as exc:  # noqa: BLE001 - every pick is reported, failures included
                row["status"] = "failed"
                row["error"] = f"{type(exc).__name__}: {exc}"
                row["trace"] = traceback.format_exc()[-2000:]
            (args.out / "picks.json").write_text(json.dumps(log, indent=1) + "\n")
            print(json.dumps({"id": r["id"], "status": row["status"], "error": row.get("error")}), flush=True)
    log["seconds"] = round(time.time() - t0, 1)
    (args.out / "picks.json").write_text(json.dumps(log, indent=1) + "\n")
    print(json.dumps({"ok": all(p["status"] == "ok" for p in log["picks"]), "out": str(args.out),
                      "seconds": log["seconds"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
