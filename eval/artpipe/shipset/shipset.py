"""Shippable known-answer test set: the cases `./art tune` and the block benches can use on any machine.

    python eval/artpipe/shipset/shipset.py inventory [--data ROOT] [--out FILE]
        classify every case of the dev validation root as shippable or dev-only, tracing rights through
        provenance links (a derived or composited case inherits the most restrictive input)
    python eval/artpipe/shipset/shipset.py fill-job OUT.json
        Artpipe job for the gap-filling generated rows (fill_recipe.json), steps grouped by model
    python eval/artpipe/shipset/shipset.py fill-cutouts RUN_MANIFEST
        cut out the fill rows that need it in one batched model lease
    python eval/artpipe/shipset/shipset.py freeze --fill RUN_MANIFEST [--data ROOT]
        write store/ blobs and manifest.json from every shippable source case plus the fill run
    python eval/artpipe/shipset/shipset.py fetch [--dev] [--user-confirmed] [--accept-new-hash]
        download the collected (CC0 / CC BY) sources listed in collected.json by URL, checked by sha256
    python eval/artpipe/shipset/shipset.py materialise [--out ROOT] [--force]
        decode the store and fetched files into one folder per set, then rebuild the CPU sets
    python eval/artpipe/shipset/shipset.py verify
        check stored blob hashes, decoded pixel hashes and rebuilt-set digests
    python eval/artpipe/shipset/shipset.py tune-cases [--per-cell N]
        reference cases in the form `./art tune` scores against (prompt, render size, reference image)

Source images that are ours (generated with a model whose licence lets us redistribute outputs, with the
recipe recorded) ship in Git under store/. Third-party images (CC0, CC BY) are fetched from their origin by
hash and never committed. Procedural and CPU-derived sets are rebuilt by their builders from the shipped
sources. Every case carries `rights`, `source` (recipe or attribution), pixel `sha256`, known answers and
regime tags in the `artpipe.block_cases/1` schema.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "tools/artpipe"))
    from startup_env import disable_reporting
    disable_reporting()

BLOCKS = ROOT / "eval/artpipe/blocks"
sys.path.insert(0, str(BLOCKS))
import harness  # noqa: E402

SCHEMA = harness.SCHEMA
SHIP_VERSION = 1
MANIFEST = HERE / "manifest.json"
STORE = HERE / "store"
FILL = json.loads((HERE / "fill_recipe.json").read_text())
COLLECTED = HERE / "collected.json"
STYLE_TEXT = json.loads((ROOT / FILL["style_source"]).read_text())["styles"]
CANONICAL_STYLES = harness.STYLES
SUBJECTS = harness.SUBJECTS
# Sets whose cases are source images (stored); everything else is rebuilt by a builder or left dev-only.
SOURCE_SETS = ("objects", "scenes", "textures", "pixelchars", "chars")
# CPU builders that rebuild sets from the shipped sources: (module path, callable, sets written).
# The corpus set registers the pinned CC0/procedural image corpus (`./art corpus build --download` makes it).
REBUILD = (
    ("eval/artpipe/blocks/corpus/synth.py", "build", ("synth", "pixel", "tiles")),
    ("eval/artpipe/blocks/corpus/derive.py", "build", ("derived",)),
    ("eval/artpipe/blocks/recolour/build_cases.py", "build_all", ("lineart_keys", "recolour_stress")),
    ("eval/artpipe/blocks/corpus/build.py", "register_corpus", ("corpus",)),
    ("eval/artpipe/blocks/cutout/build_cases.py", "build", ("cutout_edge",)),
)
NO_ROOT_ARG = {"register_corpus"}
WEBP_QUALITY = 85   # measured: 6.9 MB vs 8.5 MB at q90 for the 58 dev source images
LOSSLESS_MAX_COLOURS = 256   # measured: images with this few colours compress better losslessly and keep exact edges


def now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha_pixels(img):
    """Hash of decoded pixels (mode, size, bytes): stable across PNG encoders, unlike the file hash."""
    h = hashlib.sha256(f"{img.mode}:{img.size[0]}x{img.size[1]}:".encode())
    h.update(img.tobytes())
    return h.hexdigest()


def runtime_home():
    sys.path.insert(0, str(ROOT / "tools/artpipe"))
    import paths
    return Path(paths.resolve_runtime_home())


# ---------------------------------------------------------------- rights

# Ordered licence-text rules: first match decides. Verdicts: clear (no conditions), attribution (ship with the
# recorded credit), generated (ours; needs a recipe), conditional (ours; use conditions travel with it), or a
# dev-only reason. Matching is on licence families, never on what an image shows.
LICENCE_RULES = (
    (r"civitai", "dev_only", "civitai"),
    (r"\bofficial\b|©|\(c\)|all rights reserved", "dev_only", "third_party_copyright"),
    (r"\bNC\b|non-?commercial", "dev_only", "non_commercial"),
    (r"\bBY-SA\b|share-?alike", "dev_only", "share_alike"),
    (r"composite of local validation cases", "trace", "composite"),
    (r"^derived on the cpu", "trace", "derived"),
    (r"\bCC0\b|public domain", "clear", "cc0"),
    (r"\bCC BY\b(?![- ]?(NC|SA|ND))", "attribution", "cc_by"),
    (r"SIL-OFL", "clear", "ofl_font_render"),
    (r"^project\b|procedural|artpipe internal", "clear", "project_procedural"),
    (r"open rail", "generated", "openrail_m_outputs"),
    (r"apache-2\.0|apache 2\.0", "generated", "apache_2_outputs"),
)
REF_KEYS = ("from", "fg", "bg", "base", "derived_from", "inputs")


def licence_verdict(text):
    t = str(text or "")
    for pattern, verdict, family in LICENCE_RULES:
        if re.search(pattern, t, re.I):
            return verdict, family
    return "dev_only", "unclear_licence"


def refs(case, known_sets):
    """Upstream `set/id` keys named by a case's provenance fields."""
    src = case.get("source")
    out = []
    if not isinstance(src, dict):
        return out
    vals = []
    for k in REF_KEYS:
        v = src.get(k)
        vals += v if isinstance(v, list) else [v]
    for v in vals:
        if not isinstance(v, str) or "/" not in v:
            continue
        parts = v.split("/")
        if parts[0] not in known_sets:
            continue
        cid = parts[2] if len(parts) > 2 and parts[1] == "cases" else parts[1]
        out.append(f"{parts[0]}/{cid}")
    return out


def _own_rights(case, set_name, set_local):
    """Rights of one case before its upstream inputs are considered."""
    src = case.get("source") if isinstance(case.get("source"), dict) else {"kind": str(case.get("source"))}
    lic = case.get("licence") or case.get("license") or src.get("licence") or ""
    if case.get("is_trial_character"):
        return "dev_only", "trial_character", lic
    if set_local or case.get("local_only"):
        return "dev_only", "local_only", lic
    if "civitai" in json.dumps(src).lower():
        return "dev_only", "civitai", lic
    verdict, family = licence_verdict(lic)
    return verdict, family, lic


def classify(root=None):
    """{set/id: record} for every case under the dev validation root (both manifest schemas)."""
    root = Path(root or harness.validation_root())
    docs = {}
    for m in sorted(root.glob("*/manifest.json")):
        docs[m.parent.name] = json.loads(m.read_text())
    known = set(docs)
    recs = {}
    for name, doc in docs.items():
        set_local = bool(doc.get("local_only"))
        for c in doc.get("cases", []):
            key = f"{name}/{c['id']}"
            verdict, family, lic = _own_rights(c, name, set_local)
            recs[key] = {"key": key, "set": name, "id": c["id"], "style": c.get("style"),
                         "subject": c.get("subject") or ("character" if name == "chars" else None),
                         "own": verdict, "family": family, "licence": lic, "refs": refs(c, known), "case": c}
    memo = {}

    def resolve(key, stack=()):
        if key in memo:
            return memo[key]
        r = recs.get(key)
        if r is None:
            return ("dev_only", [f"missing_input:{key}"])
        if key in stack:
            return ("dev_only", ["provenance_cycle"])
        reasons = []
        if r["own"] == "dev_only":
            reasons.append(r["family"])
        if r["own"] == "trace" and not r["refs"]:
            reasons.append("derived_without_inputs")
        for up in r["refs"]:
            v, why = resolve(up, stack + (key,))
            if v == "dev_only":
                reasons.append(f"input:{up}")
        out = ("dev_only", reasons) if reasons else ("shippable", [])
        memo[key] = out
        return out

    for key, r in recs.items():
        verdict, reasons = resolve(key)
        r["class"] = verdict
        r["reasons"] = reasons
        if verdict == "shippable" and r["own"] == "generated" and not r["refs"] and not _recipe(r["case"], root):
            r["class"], r["reasons"] = "dev_only", ["generated_without_recipe"]
        r["basis"] = "derived_from_shippable" if (r["own"] == "trace" or r["refs"]) else r["family"]
    return recs


def inventory(root=None):
    recs = classify(root)
    sets = {}
    for r in recs.values():
        s = sets.setdefault(r["set"], {"cases": 0, "shippable": 0, "dev_only": 0, "reasons": {}})
        s["cases"] += 1
        s[r["class"]] += 1
        for why in r["reasons"]:
            why = why.split(":")[0]
            s["reasons"][why] = s["reasons"].get(why, 0) + 1
    rows = [{k: r[k] for k in ("key", "set", "style", "subject", "class", "basis", "reasons", "licence")} for r in
            sorted(recs.values(), key=lambda r: r["key"])]
    return {"schema": "artpipe.shipset_inventory/1", "created_at": now(), "root": str(root or harness.validation_root()),
            "totals": {"cases": len(rows), "shippable": sum(r["class"] == "shippable" for r in rows),
                       "dev_only": sum(r["class"] == "dev_only" for r in rows)},
            "sets": sets, "cases": rows}


# ---------------------------------------------------------------- recipes

def _run_step(run_manifest, step_id, home):
    p = Path(run_manifest)
    p = p if p.is_absolute() else home / p
    if not p.is_file():
        return None, None
    doc = json.loads(p.read_text())
    job_step = next((s for s in doc.get("job", {}).get("steps", []) if s.get("id") == step_id), None)
    ran = next((s for s in doc.get("steps", []) if s.get("id") == step_id), None)
    return job_step, ran


def _models_of(ran):
    prov = (ran or {}).get("provenance") or {}
    return [{"id": m.get("id"), "sha256": m.get("sha256")} for m in prov.get("models", []) if m.get("id")]


def _recipe(case, root, home=None):
    """Recipe that regenerates a generated case: engine, model files, seed, prompt, size, run and step."""
    src = case.get("source") if isinstance(case.get("source"), dict) else {}
    if src.get("kind") != "generated":
        return None
    home = home or runtime_home()
    if src.get("prompt") and src.get("seed") is not None:
        job_step, ran = _run_step(f"output/artpipe/{src['run']}/manifest.json", src.get("step"), home) \
            if src.get("run") else (None, None)
        return {"engine": src.get("engine"), "seed": src["seed"], "prompt": src["prompt"],
                "size": (job_step or {}).get("size") or (case.get("props") or {}).get("size"),
                "kind": (job_step or {}).get("kind", "image"), "run": src.get("run"), "step": src.get("step"),
                "models": _models_of(ran)}
    if src.get("run_manifest") and src.get("seed") is not None:
        step_id = f"{case['id']}_s{src['seed']}"
        job_step, ran = _run_step(src["run_manifest"], step_id, home)
        if not job_step or not job_step.get("prompt"):
            return None
        keep = {k: v for k, v in job_step.items() if k not in ("id", "prompt", "seed", "kind")}
        return {"engine": src.get("engine"), "model": src.get("model"), "seed": src["seed"],
                "prompt": job_step["prompt"], "kind": job_step.get("kind"), "options": keep,
                "run": Path(src["run_manifest"]).parent.name, "step": step_id, "models": _models_of(ran)}
    return None


# ---------------------------------------------------------------- fill job

def fill_rows():
    for subject, spec in FILL["subjects"].items():
        for style in CANONICAL_STYLES:
            for it in spec["items"]:
                cid = f"{style}_{it['item']}"
                noun = it["item"]
                yield {"id": cid, "subject": subject, "style": style, "set": spec.get("set_by_style", {}).get(style, spec["set"]),
                       "item": noun, "engine": it["engine"], "seed": it["seed"], "size": spec["size"],
                       "cutout": spec["cutout"], "regime": it["regime"], "why": it["why"],
                       "prompt": spec["prompt"].format(subject=it["subject"], style=STYLE_TEXT[style]),
                       "prompt_tags": spec["tags"].format(noun=noun) + ", " + FILL["style_tags"][style],
                       "step": f"fill_{subject}_{cid}"}


def fill_job(out):
    rows = list(fill_rows())
    steps = []
    for engine in sorted({r["engine"] for r in rows}):     # one model group at a time, no swaps mid-group
        for r in rows:
            if r["engine"] == engine:
                steps.append({"kind": "image", "id": r["step"], "seed": r["seed"], "prompt": r["prompt"],
                              "size": r["size"], "engine": engine})
    # Cutouts run afterwards as one batched lease (`fill-cutouts`), not as one queued step each.
    Path(out).write_text(json.dumps({"steps": steps}, indent=1) + "\n")
    return {"ok": True, "steps": len(steps), "images": len(rows), "job": str(out)}


def fill_cutouts(run_manifests, engine="birefnet"):
    """Cut out every fill row that needs it in one broker lease (no despill: colour stays the image's)."""
    sys.path.insert(0, str(ROOT / "tools/artpipe"))
    import cutout
    items, rows = [], []
    for rm in run_manifests:
        run_dir = Path(rm).parent
        for r in fill_rows():
            img = run_dir / r["step"] / "pass-01.png"
            dest = run_dir / (r["step"] + "_cut")
            if r["cutout"] and img.is_file() and not (dest / "cutout.png").is_file():
                dest.mkdir(exist_ok=True)
                items.append({"input": str(img), "out_cutout": str(dest / "cutout.png"), "out_mask": str(dest / "mask.png"),
                              "out_json": str(dest / "cutout.json"), "despill": False})
                rows.append(r["id"])
    res = cutout.extract_batch(items, engine=engine, priority=1) if items else {"items": []}
    return {"ok": True, "cut": len(items), "engine": engine,
            "load_seconds": res.get("load_seconds"), "peak_vram_mib": res.get("peak_vram_mib")}


# ---------------------------------------------------------------- store encoding

def _encode(src_path, dest_stem):
    """Write one stored blob. Few-colour images stay lossless PNG; others WebP (alpha always lossless)."""
    from PIL import Image
    import numpy as np
    with Image.open(src_path) as im:
        im.load()
        img = im.convert("RGBA") if ("A" in im.getbands() or "transparency" in im.info) else im.convert("RGB")
    arr = np.asarray(img)
    flat = arr.reshape(-1, arr.shape[-1])
    colours = len(np.unique(flat[:: max(1, len(flat) // 400000)], axis=0))
    dest_stem.parent.mkdir(parents=True, exist_ok=True)
    if colours <= LOSSLESS_MAX_COLOURS:
        dest = dest_stem.parent / (dest_stem.name + ".png")
        img.save(dest, format="PNG", optimize=True)
        fmt = "png"
    else:
        dest = dest_stem.parent / (dest_stem.name + ".webp")
        kw = {"quality": WEBP_QUALITY, "method": 6}
        if img.mode == "RGBA":
            kw.update(alpha_quality=100)
        img.save(dest, format="WEBP", **kw)
        fmt = "webp"
    with Image.open(dest) as back:
        back.load()
        decoded = back.convert(img.mode)
    if img.mode == "RGBA":
        a0 = np.asarray(img)[..., 3]
        a1 = np.asarray(decoded)[..., 3]
        if not np.array_equal(a0, a1):
            raise RuntimeError(f"alpha not lossless in {dest}")
    return {"path": str(dest.relative_to(HERE)), "format": fmt, "bytes": dest.stat().st_size,
            "blob_sha256": sha_file(dest), "sha256": sha_pixels(decoded), "mode": img.mode,
            "size": list(img.size), "source_sha256": sha_file(src_path), "colours_sampled": int(colours)}


def _encode_cutout(cut_path, img_path, image_blob, dest_stem):
    """A cutout whose colour equals its image under the alpha is stored as its alpha alone (lossless PNG) and
    rebuilt from the decoded image; a cutout with changed edge colour (despill) is stored whole."""
    from PIL import Image
    import numpy as np
    with Image.open(cut_path) as c, Image.open(img_path) as i:
        cut = np.asarray(c.convert("RGBA"))
        img = np.asarray(i.convert("RGB"))
    if cut.shape[:2] == img.shape[:2]:
        m = cut[..., 3] > 0
        if not m.any() or int(np.abs(cut[..., :3][m].astype(int) - img[m].astype(int)).max()) == 0:
            dest = dest_stem.parent / (dest_stem.name + ".alpha.png")
            dest.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(cut[..., 3], "L").save(dest, optimize=True)
            rgba = _rebuild_cutout(HERE / image_blob["path"], dest)
            return {"path": str(dest.relative_to(HERE)), "format": "png", "alpha_only": True, "bytes": dest.stat().st_size,
                    "blob_sha256": sha_file(dest), "sha256": sha_pixels(rgba), "mode": "RGBA",
                    "size": [int(cut.shape[1]), int(cut.shape[0])], "source_sha256": sha_file(cut_path)}
    return _encode(cut_path, dest_stem)


def _rebuild_cutout(image_file, alpha_file):
    from PIL import Image
    with Image.open(image_file) as im, Image.open(alpha_file) as a:
        rgba = im.convert("RGBA")
        rgba.putalpha(a.convert("L"))
    return rgba


# ---------------------------------------------------------------- freeze

def _source_case(rec, root, home):
    """Shippable source case from the dev root -> ship case record (without store paths)."""
    c, name = rec["case"], rec["set"]
    folder = root / name
    if name == "chars":
        image_rel, cutout_rel = c["clean_image"], c.get("cutout_image")
    else:
        image_rel, cutout_rel = c["image"], c.get("cutout")
    case = {"id": c["id"], "set": name, "style": c.get("style"), "subject": rec["subject"],
            "image": image_rel, "props": c.get("props") or {}, "tags": list(c.get("tags") or []),
            "licence": rec["licence"]}
    if cutout_rel:
        case["cutout"] = cutout_rel
    src = c.get("source") if isinstance(c.get("source"), dict) else {}
    rights = {"class": "shippable", "basis": rec["basis"]}
    if rec["own"] in ("generated", "conditional"):
        recipe = _recipe(c, root, home)
        case["source"] = {"kind": "generated", "recipe": recipe, "dev_case": rec["key"]}
        rights["model_licence"] = rec["licence"]
        if rec["family"] == "openrail_m_outputs":
            rights["conditions"] = ["CreativeML Open RAIL++-M use restrictions (Attachment A) apply to the outputs"]
        case["known"] = {"prompt": recipe["prompt"]}
    else:
        case["source"] = {"kind": src.get("kind"), "dev_case": rec["key"],
                          **{k: src[k] for k in ("author", "source_url") if k in src}}
    if cutout_rel:
        case.setdefault("known", {})["cutout_alpha"] = "cutout"
        cut_src = src.get("cutout") or {"model": "BiRefNet (MIT)" if name != "chars" else "see dev manifest"}
        case["source"]["cutout"] = cut_src
    case["rights"] = rights
    return case, folder / image_rel, (folder / cutout_rel) if cutout_rel else None


def _fill_cases(run_manifests):
    """Fill rows found in finished runs -> (case, image path, cutout path)."""
    steps = {}
    for rm in run_manifests:
        rm = Path(rm)
        doc = json.loads(rm.read_text())
        for s in doc.get("steps", []):
            if s.get("state") == "ok":
                steps[s["id"]] = (rm.parent, s)
    out = []
    for r in fill_rows():
        if r["step"] not in steps:
            continue
        run_dir, ran = steps[r["step"]]
        img = run_dir / r["step"] / ((ran.get("outputs") or {}).get("primary", {}).get("path") or "pass-01.png")
        if not img.is_file():
            continue
        cut = run_dir / (r["step"] + "_cut") / "cutout.png"
        cut = cut if r["cutout"] and cut.is_file() else None
        lic = FILL["engines"][r["engine"]]["licence"]
        case = {"id": r["id"], "set": r["set"], "style": r["style"], "subject": r["subject"],
                "image": f"cases/{r['id']}/{'clean' if r['set'] == 'chars' else 'image'}.png",
                "props": {}, "tags": ["generated", "fill", r["item"], r["regime"]], "regimes": [r["regime"]],
                "licence": lic,
                "source": {"kind": "generated", "recipe": {
                    "engine": r["engine"], "model": FILL["engines"][r["engine"]]["model"], "seed": r["seed"],
                    "prompt": r["prompt"], "size": r["size"], "kind": "image", "run": run_dir.name, "step": r["step"],
                    "models": _models_of(ran), "recipe_file": "eval/artpipe/shipset/fill_recipe.json"},
                    "why": r["why"]},
                "known": {"prompt": r["prompt"], "prompt_tags": r["prompt_tags"], "subject_count": 1},
                "rights": {"class": "shippable", "basis": "apache_2_outputs", "model_licence": lic}}
        if cut is not None:
            case["cutout"] = f"cases/{r['id']}/cutout.png"
            case["known"]["cutout_alpha"] = "cutout"
            meta = cut.with_name("cutout.json")
            case["source"]["cutout"] = {"kind": "cutout", "engine": "birefnet", "model": "BiRefNet (MIT)", "despill": False,
                                        "batch": "shipset.py fill-cutouts",
                                        **({"facts": json.loads(meta.read_text())} if meta.is_file() else {})}
        out.append((case, img, cut))
    return out


def _props(path):
    from PIL import Image
    import numpy as np
    with Image.open(path) as im:
        im.load()
        mode, size = im.mode, list(im.size)
        alpha = "none"
        if "A" in im.getbands():
            vals = np.unique(np.asarray(im.getchannel("A")))
            alpha = "binary" if set(map(int, vals)) <= {0, 255} else "soft"
    return {"size": size, "mode": mode, "bit_depth": 8, "palette": False, "alpha": alpha, "format": "PNG"}


def freeze(fill_runs=(), root=None):
    """Store every shippable source case (dev root + fill runs) and write manifest.json."""
    root = Path(root or harness.validation_root())
    home = runtime_home()
    recs = classify(root)
    items = []
    for rec in sorted(recs.values(), key=lambda r: r["key"]):
        if rec["class"] != "shippable" or rec["set"] not in SOURCE_SETS:
            continue
        if rec["family"] in ("cc0", "cc_by") and rec["set"] == "chars":
            continue      # third-party: listed in collected.json and fetched by hash, never stored
        items.append(_source_case(rec, root, home))
    fill = _fill_cases(fill_runs)
    taken = {(c["set"], c["id"]) for c, _i, _c in fill}
    for it in items:   # same id as a fill row: keep both, the earlier source case gets an "_a" suffix (ids and paths stay unique)
        case = it[0]
        if (case["set"], case["id"]) in taken:
            old_id, case["id"] = case["id"], case["id"] + "_a"
            for k in ("image", "cutout"):
                if case.get(k):
                    case[k] = case[k].replace(f"/{old_id}/", f"/{case['id']}/")
    items += fill
    if STORE.exists():
        shutil.rmtree(STORE)
    cases = []
    for case, img, cut in items:
        stem = STORE / case["set"] / case["id"]
        case["store"] = {"image": _encode(img, stem.with_name(case["id"] + ".image"))}
        if cut is not None and Path(cut).is_file():
            case["store"]["cutout"] = _encode_cutout(cut, img, case["store"]["image"], stem.with_name(case["id"] + ".cutout"))
        else:
            case.pop("cutout", None)
        case["sha256"] = {k: v["sha256"] for k, v in case["store"].items()}
        w, h = case["store"]["image"]["size"]
        case["props"] = {**case.get("props", {}), "size": [w, h]}
        cases.append(case)
    cases += _collected_cases(root)
    total = sum(v["bytes"] for c in cases for v in c.get("store", {}).values())
    total += sum((HERE / c["source"]["cutout_alpha"]).stat().st_size for c in cases
                 if c["source"].get("cutout_alpha") and (HERE / c["source"]["cutout_alpha"]).is_file())
    doc = {"schema": SCHEMA, "set": "shipset", "created_at": now(), "builder": "eval/artpipe/shipset/shipset.py",
           "ship": {"version": SHIP_VERSION, "store_bytes": total, "cutout_roles": cutout_roles(root, cases), "dev_root_inventory": inventory(root)["totals"],
                    "policy": {"stored": "ours only: generated with a model whose licence lets outputs be redistributed, recipe recorded",
                               "fetched": "third-party CC0 / CC BY images, by URL and sha256 from the origin (collected.json)",
                               "rebuilt": [m for m, _, _ in REBUILD],
                               "encoding": f"WebP q{WEBP_QUALITY} (alpha lossless) unless <= {LOSSLESS_MAX_COLOURS} colours (PNG)"}},
           "cases": cases}
    MANIFEST.write_text(json.dumps(doc, indent=1) + "\n")
    by = {}
    for c in cases:
        by.setdefault(f"{c['style']}/{c['subject']}", 0)
        by[f"{c['style']}/{c['subject']}"] += 1
    return {"ok": True, "cases": len(cases), "store_mb": round(total / 2 ** 20, 2), "cells": by}


# ---------------------------------------------------------------- collected (fetched by hash)

def _collected_cases(root=None):
    """Collected cases (fetched, never stored). A dev cutout of the same pixels gives the stored alpha mask."""
    from PIL import Image
    if not COLLECTED.is_file():
        return []
    out = []
    for c in json.loads(COLLECTED.read_text())["cases"]:
        alpha, dev = c["source"].get("cutout_alpha"), c["source"].get("dev_case")
        if alpha and dev and root is not None:
            dset, did = dev.split("/", 1)
            cut = Path(root) / dset / "cases" / did / "cutout.png"
            if cut.is_file():
                (HERE / alpha).parent.mkdir(parents=True, exist_ok=True)
                with Image.open(cut) as im:
                    im.getchannel("A").save(HERE / alpha, optimize=True)
        case = {k: c[k] for k in ("id", "set", "style", "subject", "tags", "licence") if k in c}
        case["image"] = f"cases/{c['id']}/{'clean' if c['set'] == 'chars' else 'image'}.png"
        case["source"] = {"kind": "collected", **c["source"]}
        case["rights"] = {"class": "shippable", "basis": c["rights_basis"], "attribution": c.get("attribution"),
                          "fetch_only": True}
        case["known"] = {"prompt": c["prompt"], "prompt_tags": c.get("prompt_tags")}
        case["props"] = {}
        out.append(case)
    return out


def _fetch_cache():
    return runtime_home() / "data/artpipe/shipset_fetch"


def fetch(dev=False, accept_new_hash=False, user_confirmed=False):
    """Download each collected source into its own new folder; verify sha256 before use."""
    home = runtime_home()
    if not dev and os.environ.get("ARTPIPE_DEV_DOWNLOADS") != "1":
        sys.path.insert(0, str(ROOT / "tools/artpipe"))
        import setup_settings
        dl = setup_settings.get("downloads", home=home)
        if dl is True:
            dl = "yes"
        elif dl is False:
            dl = "no"
        elif isinstance(dl, str):
            dl = dl.strip().lower()
        if dl not in ("yes", "no", "ask_each_time"):
            return {"ok": False, "error": "ask your user: run ./art setup (downloads not configured)"}
        if dl == "no":
            return {"ok": False, "error": "downloads=no in data/artpipe/setup.json; ask your user: run ./art setup"}
        if dl == "ask_each_time" and not user_confirmed:
            return {"ok": False, "error": "downloads=ask_each_time in data/artpipe/setup.json: ask your user and pass --user-confirmed"}
    cache_dir = _fetch_cache()
    cache_dir.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(cache_dir).free < 256 * 1024 * 1024:
        return {"ok": False, "error": f"insufficient free disk space under {cache_dir}"}
    doc = json.loads(COLLECTED.read_text())
    got, changed = [], []
    for c in doc["cases"]:
        s = c["source"]
        folder = _fetch_cache() / c["id"]
        dest = folder / s["file"]
        if dest.is_file() and sha_file(dest) == s["sha256"]:
            got.append(c["id"])
            continue
        if folder.exists():
            shutil.rmtree(folder)
        folder.mkdir(parents=True)
        req = urllib.request.Request(s["url"], headers={"User-Agent": "artpipe-shipset/1"})
        part = dest.with_suffix(dest.suffix + ".partial")
        with urllib.request.urlopen(req, timeout=120) as r, open(part, "wb") as f:
            shutil.copyfileobj(r, f)
        digest = sha_file(part)
        if digest != s["sha256"]:
            if not accept_new_hash:
                part.unlink()
                changed.append({"id": c["id"], "expected": s["sha256"], "got": digest})
                continue
            s["sha256"] = digest
            changed.append({"id": c["id"], "accepted": digest})
        part.rename(dest)
        got.append(c["id"])
    if accept_new_hash and changed:
        COLLECTED.write_text(json.dumps(doc, indent=1) + "\n")
    return {"ok": not [x for x in changed if "expected" in x], "fetched": got, "hash_changes": changed,
            "cache": str(_fetch_cache())}


def _prepare_collected(c, src_file):
    """Crop and resize a fetched source by its recorded recipe."""
    from PIL import Image
    with Image.open(src_file) as im:
        im.load()
        img = im.convert("RGB")
    prep = c["source"].get("prepare") or {}
    if prep.get("crop"):
        img = img.crop(tuple(prep["crop"]))
    if prep.get("resize"):
        img = img.resize(tuple(prep["resize"]), Image.Resampling.LANCZOS)
    if prep.get("pad"):
        left, top, right, bottom = prep["pad"]
        canvas = Image.new("RGB", (img.width + left + right, img.height + top + bottom), tuple(prep.get("pad_rgb", (255,) * 3)))
        canvas.paste(img, (left, top))
        img = canvas
    long_side = prep.get("max_side")
    if long_side and max(img.size) > long_side:
        s = long_side / max(img.size)
        img = img.resize((max(1, round(img.width * s)), max(1, round(img.height * s))), Image.Resampling.LANCZOS)
    return img


# ---------------------------------------------------------------- materialise

def ensure_materialised(out=None):
    out = Path(out or harness.ship_root())
    stamp = out / ".shipset.json"
    want = sha_file(MANIFEST) if MANIFEST.is_file() else None
    if stamp.is_file() and json.loads(stamp.read_text()).get("manifest_sha256") == want:
        return {"ok": True, "root": str(out), "fresh": False}
    return materialise(out)


def materialise(out=None, force=False):
    from PIL import Image
    out = Path(out or harness.ship_root())
    doc = json.loads(MANIFEST.read_text())
    if out.exists() and force:
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    by_set, missing = {}, []
    for c in doc["cases"]:
        folder = out / c["set"]
        case = {k: v for k, v in c.items() if k not in ("store", "set")}
        if c["source"].get("kind") == "collected":
            src = _fetch_cache() / c["id"] / c["source"]["file"]
            if not src.is_file() or sha_file(src) != c["source"]["sha256"]:
                missing.append(c["id"])
                continue
            img = _prepare_collected(c, src)
            dest = folder / case["image"]
            dest.parent.mkdir(parents=True, exist_ok=True)
            img.save(dest)
            case["sha256"] = {"image": sha_pixels(img)}
            if c["source"].get("cutout_alpha"):
                with Image.open(HERE / c["source"]["cutout_alpha"]) as a:
                    a.load()
                    rgba = img.convert("RGBA")
                    rgba.putalpha(a.convert("L"))
                case["cutout"] = f"cases/{c['id']}/cutout.png"
                rgba.save(folder / case["cutout"])
            case["props"] = _props(dest)
        else:
            for role, blob in c["store"].items():
                if blob.get("alpha_only"):
                    img = _rebuild_cutout(HERE / c["store"]["image"]["path"], HERE / blob["path"])
                else:
                    with Image.open(HERE / blob["path"]) as im:
                        im.load()
                        img = im.convert(blob["mode"])
                if sha_pixels(img) != blob["sha256"]:
                    raise RuntimeError(f"decoded pixels differ for {c['set']}/{c['id']} {role}")
                dest = folder / case[role]
                dest.parent.mkdir(parents=True, exist_ok=True)
                img.save(dest)
            case["props"] = _props(folder / case["image"])
            if case.get("cutout"):
                case["cutout_props"] = _props(folder / case["cutout"])
        by_set.setdefault(c["set"], []).append(case)
    for name, cases in by_set.items():
        (out / name).mkdir(parents=True, exist_ok=True)
        (out / name / "manifest.json").write_text(json.dumps(
            {"schema": SCHEMA, "set": name, "created_at": now(), "builder": "eval/artpipe/shipset/shipset.py",
             "shipset": True, "cases": cases}, indent=1) + "\n")
    (out / "chars").mkdir(parents=True, exist_ok=True)
    (out / "chars/cutout_roles.json").write_text(json.dumps(doc["ship"].get("cutout_roles", {}), indent=1) + "\n")
    rebuilt = rebuild(out)
    stamp = {"manifest_sha256": sha_file(MANIFEST), "created_at": now(), "missing_collected": missing,
             "rebuilt": rebuilt}
    (out / ".shipset.json").write_text(json.dumps(stamp, indent=1) + "\n")
    return {"ok": all(r["ok"] for r in rebuilt.values()), "root": str(out), "sets": {k: len(v) for k, v in by_set.items()},
            "missing_collected": missing, "rebuilt": {k: v.get("cases") for k, v in rebuilt.items()}}


def cutout_roles(root, cases):
    """Role table the cutout_edge builder reads (which character feeds which edge regime), limited to shippable
    characters: dev rows naming a dev-only character are dropped, and fill characters whose recipe states the
    long-hair regime add rows of their own. Backgrounds cycle so the rows span background kinds."""
    ship_chars = {c["id"] for c in cases if c["set"] == "chars"}
    dev = Path(root) / "chars/manifest.json"
    dev_chars = {c["id"] for c in json.loads(dev.read_text()).get("cases", [])} if dev.is_file() else set()
    banned = dev_chars - ship_chars

    def mentions(row):
        vals = [row] if isinstance(row, str) else [v for v in row if isinstance(v, str)]
        names = set()
        for v in vals:
            parts = v.split("/")
            names.add(parts[2] if len(parts) > 2 and parts[1] == "cases" else parts[-1])
        return names

    roles = {"note": "Shippable-set roles for chars/ cases (eval/artpipe/shipset/shipset.py cutout_roles)."}
    src = Path(root) / "chars/cutout_roles.json"
    for k, v in (json.loads(src.read_text()) if src.is_file() else {}).items():
        if isinstance(v, list):
            roles[k] = [r for r in v if not (mentions(r) & banned)]
    bgs = (("scene", "scenes/cases/{style}_street/image.png"), ("gradient", None), ("noise", None),
           ("busy", "textures/cases/flat_vector_foliage/image.png"), ("flat", None))
    longhair = [c for c in cases if c["set"] == "chars" and "long_hair_gaps" in (c.get("regimes") or [])]
    for i, c in enumerate(sorted(longhair, key=lambda c: c["id"])):
        kind, aux = bgs[i % len(bgs)]
        roles.setdefault("longhair_gap", []).append(
            [f"longhair_gap_{c['id']}", c["style"], c["id"], kind, aux.format(style=c["style"]) if aux else None, False, 600 + i])
    return roles


def rebuild(out):
    """Run each CPU builder against the ship root in a fresh interpreter (ARTPIPE_VALIDATION points there)."""
    res = {}
    env = {**os.environ, "ARTPIPE_VALIDATION": str(out)}
    for mod, fn, sets in REBUILD:
        code = (f"import sys,json; sys.path[:0]=[{str(ROOT / 'tools/artpipe')!r},{str(BLOCKS)!r},"
                f"{str((ROOT / mod).parent)!r}]\n"
                f"import importlib.util as u; s=u.spec_from_file_location('m',{str(ROOT / mod)!r}); m=u.module_from_spec(s);"
                f" s.loader.exec_module(m)\nfrom pathlib import Path; m.{fn}("
                f"{'' if fn in NO_ROOT_ARG else 'Path(' + repr(str(out)) + ')'})")
        p = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
        n = 0
        for s in sets:
            mf = out / s / "manifest.json"
            if mf.is_file():
                n += len(json.loads(mf.read_text()).get("cases", []))
        res[mod] = {"ok": p.returncode == 0, "sets": list(sets), "cases": n,
                    **({"error": p.stderr.strip().splitlines()[-3:]} if p.returncode else {})}
    return res


# ---------------------------------------------------------------- verify

def verify(out=None):
    doc = json.loads(MANIFEST.read_text())
    bad = []
    for c in doc["cases"]:
        for role, blob in (c.get("store") or {}).items():
            p = HERE / blob["path"]
            if not p.is_file() or sha_file(p) != blob["blob_sha256"]:
                bad.append(f"{c['set']}/{c['id']}:{role}:blob")
    out = Path(out or harness.ship_root())
    mat = []
    for c in doc["cases"]:
        f = out / c["set"] / c["image"]
        if not f.is_file():
            continue
        from PIL import Image
        with Image.open(f) as im:
            im.load()
            want = (c.get("sha256") or {}).get("image")
            if want and sha_pixels(im.convert((c.get("store") or {}).get("image", {}).get("mode", im.mode))) != want:
                mat.append(f"{c['set']}/{c['id']}")
    return {"ok": not bad and not mat, "cases": len(doc["cases"]), "blob_mismatch": bad, "materialised_mismatch": mat}


# ---------------------------------------------------------------- tune cases

RENDER_SIZE = {"object": (1024, 1024), "character": (832, 1216), "scene": (1280, 768)}


def tune_cases(root=None, per_cell=1, exclude=(), styles=CANONICAL_STYLES, subjects=SUBJECTS):
    """Reference cases for `./art tune`: per style x subject, up to `per_cell` cases with a prompt.

    Order inside a cell is the manifest's (dev-root cases first, then fill, then collected); `exclude` drops
    case ids (`set/id`) so a run can avoid inputs another run already used."""
    root = Path(root or harness.ship_root())
    cases = harness.load_cases(root)
    out = []
    for style in styles:
        for subject in subjects:
            pool = [c for c in cases if c["style"] == style and c["subject"] == subject
                    and (c.get("known") or {}).get("prompt") and c["id"] not in exclude and c["set"] in SOURCE_SETS]
            for c in pool[:per_cell]:
                w, h = RENDER_SIZE[subject]
                prompt = c["known"]["prompt"]
                tags = c["known"].get("prompt_tags") or (prompt + ", " + FILL["style_tags"].get(style, ""))
                out.append({"id": c["id"], "style": style, "subject": subject, "image": c["image"],
                            "sha256": ((c.get("sha256") or {}).get("image") or sha_file(c["image"]))[:16],
                            "width": w, "height": h, "prompt_sentences": prompt, "prompt_tags": tags})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="shipset", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("inventory")
    p.add_argument("--data")
    p.add_argument("--out")
    p = sub.add_parser("fill-job")
    p.add_argument("out")
    p = sub.add_parser("fill-cutouts")
    p.add_argument("runs", nargs="+")
    p = sub.add_parser("freeze")
    p.add_argument("--fill", action="append", default=[])
    p.add_argument("--data")
    p = sub.add_parser("fetch")
    p.add_argument("--dev", action="store_true")
    p.add_argument("--user-confirmed", action="store_true")
    p.add_argument("--accept-new-hash", action="store_true")
    p = sub.add_parser("materialise")
    p.add_argument("--out")
    p.add_argument("--force", action="store_true")
    p = sub.add_parser("verify")
    p.add_argument("--out")
    p = sub.add_parser("tune-cases")
    p.add_argument("--per-cell", type=int, default=1)
    a = ap.parse_args(argv)
    if a.cmd == "inventory":
        inv = inventory(Path(a.data) if a.data else None)
        if a.out:
            Path(a.out).write_text(json.dumps(inv, indent=1) + "\n")
            return {"ok": True, "totals": inv["totals"], "sets": {k: {kk: vv for kk, vv in v.items() if kk != "reasons"}
                                                                   for k, v in inv["sets"].items()}, "out": a.out}
        return inv
    if a.cmd == "fill-job":
        return fill_job(a.out)
    if a.cmd == "fill-cutouts":
        return fill_cutouts(a.runs)
    if a.cmd == "freeze":
        return freeze(a.fill, Path(a.data) if a.data else None)
    if a.cmd == "fetch":
        return fetch(a.dev, a.accept_new_hash, a.user_confirmed)
    if a.cmd == "materialise":
        return materialise(a.out, a.force)
    if a.cmd == "verify":
        return verify(a.out)
    if a.cmd == "tune-cases":
        return {"ok": True, "cases": tune_cases(per_cell=a.per_cell)}


if __name__ == "__main__":
    r = main()
    print(json.dumps(r, indent=1))
    sys.exit(0 if r.get("ok", True) else 1)
