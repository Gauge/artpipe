"""Grow the shared block bench set (data/artpipe/validation/<set>/manifest.json, schema artpipe.block_cases/1).

    python eval/artpipe/blocks/corpus/build.py job OUT.json          # Artpipe job for the generated rows
    python eval/artpipe/blocks/corpus/build.py collect RUN_MANIFEST   # copy a finished run into the sets
    python eval/artpipe/blocks/corpus/build.py synth                  # procedural known-answer cases (CPU)
    python eval/artpipe/blocks/corpus/build.py corpus                 # register the existing image corpus
    python eval/artpipe/blocks/corpus/build.py derive                 # per-style regime cases (derive.py)

Generated rows come from recipe.json (generic subjects x the 8 style descriptions, pinned seeds).
Procedural cases are drawn on the CPU with exact known properties (grid, periodicity, alpha type,
thin lines, sizes, bit depth, palette). Images stay local; manifests record source and licence.
"""

import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import harness  # noqa: E402

RECIPE = json.loads((HERE / "recipe.json").read_text())
SCHEMA = harness.SCHEMA
KLEIN = "Generated with FLUX.2 klein 4B (apache-2.0 weights; outputs usable commercially)"
PROJECT = "project (procedural, drawn by eval/artpipe/blocks/corpus/build.py)"


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def generated_rows():
    for subject, spec in RECIPE["subjects"].items():
        for style in spec.get("styles", RECIPE["styles"]):
            for k, (item, text) in enumerate(spec["items"].items()):
                yield {"id": f"{style}_{item}", "subject": subject, "style": style, "item": item, "size": spec["size"],
                       "cutout": spec["cutout"], "seed": RECIPE["seed"] + k,
                       "prompt": spec["prompt"].format(subject=text, style=RECIPE["styles"][style])}


def job(out):
    steps = []
    for row in generated_rows():
        sid = f"{row['subject']}_{row['id']}"
        steps.append({"kind": "image", "id": sid, "seed": row["seed"], "prompt": row["prompt"],
                      "size": row["size"], "engine": RECIPE["engine"]})
    for row in generated_rows():
        if row["cutout"]:
            sid = f"{row['subject']}_{row['id']}"
            steps.append({"kind": "cutout", "id": sid + "_cut", "seed": row["seed"], "input": "@" + sid})
    Path(out).write_text(json.dumps({"steps": steps}, indent=1) + "\n")
    print(json.dumps({"ok": True, "steps": len(steps), "job": str(out)}))


def _write_set(root, name, cases, extra=None):
    folder = root / name
    folder.mkdir(parents=True, exist_ok=True)
    doc = {"schema": SCHEMA, "set": name, "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "builder": "eval/artpipe/blocks/corpus/build.py", **(extra or {}), "cases": cases}
    (folder / "manifest.json").write_text(json.dumps(doc, indent=1) + "\n")
    return folder / "manifest.json"


def _props(path):
    from PIL import Image
    import transform
    r = transform.load(path)
    f = r.facts()
    alpha = "none"
    if r.has_alpha or r.mode == "P" and r.transparency is not None:
        a = (transform._expand_palette(r) if r.mode == "P" else r).px[..., -1]
        vals = set(map(int, __import__("numpy").unique(a)))
        alpha = "binary" if vals <= {0, r.maxv} else "soft"
    with Image.open(path) as im:
        fmt = im.format
    return {"size": f["size"], "mode": f["mode"], "bit_depth": f["bits"], "palette": f["palette"], "alpha": alpha,
            "format": fmt}


def collect(run_manifest):
    """Copy a finished generation run into objects/, scenes/, textures/ and pixelchars/ sets."""
    run_manifest = Path(run_manifest)
    run = json.loads(run_manifest.read_text())
    run_dir = run_manifest.parent
    root = harness.validation_root()
    sets = {"object": "objects", "scene": "scenes", "texture": "textures", "character": "pixelchars"}
    found = {}
    for row in generated_rows():
        sid = f"{row['subject']}_{row['id']}"
        set_name = sets[row["subject"]]
        image = next(iter(sorted((run_dir / sid).glob("*.png"))), None)
        if image is None:
            print(f"missing {sid}", file=sys.stderr)
            continue
        case_dir = root / set_name / "cases" / row["id"]
        case_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(image, case_dir / "image.png")
        case = {"id": row["id"], "style": row["style"], "subject": row["subject"], "image": f"cases/{row['id']}/image.png",
                "props": _props(case_dir / "image.png"), "tags": ["generated", row["item"]],
                "source": {"kind": "generated", "engine": RECIPE["engine"], "seed": row["seed"], "prompt": row["prompt"],
                           "run": run.get("id"), "step": sid, "sha256": _sha(case_dir / "image.png")},
                "licence": KLEIN}
        if row["cutout"]:
            cut = next(iter(sorted((run_dir / (sid + "_cut")).glob("*.png"))), None)
            if cut is not None:
                shutil.copyfile(cut, case_dir / "cutout.png")
                case["cutout"] = f"cases/{row['id']}/cutout.png"
                case["cutout_props"] = _props(case_dir / "cutout.png")
                case["source"]["cutout"] = {"kind": "cutout", "model": "BiRefNet (MIT)", "step": sid + "_cut"}
        found.setdefault(set_name, []).append(case)
    for name, cases in found.items():
        _write_set(root, name, cases, {"recipe": "eval/artpipe/blocks/corpus/recipe.json"})
    print(json.dumps({"ok": True, "sets": {k: len(v) for k, v in found.items()}, "root": str(root)}))


def register_corpus():
    """The existing image corpus (eval/artpipe/corpus/image.json) as a block set, with its licences."""
    sys.path.insert(0, str(harness.ROOT / "tools/artpipe"))
    import paths
    spec = json.loads((harness.ROOT / "eval/artpipe/corpus/image.json").read_text())
    src_root = paths.runtime_home / "data/artpipe/corpus"
    root = harness.validation_root()
    styles = {"photo": "photoreal", "pixel": "pixel_art", "line": "line_art", "illustration": "flat_vector",
              "gradient": "synthetic", "texture": "synthetic", "edge": "synthetic"}
    subjects = {"photo": "scene", "pixel": "object", "illustration": "object"}
    cases = []
    for c in spec["cases"]:
        path = src_root / c["path"]
        if not path.is_file():
            print(f"missing corpus file {path}", file=sys.stderr)
            continue
        case_dir = root / "corpus" / "cases" / c["id"]
        case_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, case_dir / "image.png")
        cases.append({"id": c["id"], "style": styles.get(c["stratum"], "synthetic"),
                      "subject": subjects.get(c["stratum"], "scene" if "opaque" in c["tags"] else "object"),
                      "image": f"cases/{c['id']}/image.png", "props": _props(case_dir / "image.png"),
                      "tags": c["tags"], "source": {"kind": "corpus", "corpus_id": c["id"], "source": c["source"],
                                                     "sha256": _sha(case_dir / "image.png")},
                      "licence": c["license"]})
    _write_set(root, "corpus", cases, {"from": "eval/artpipe/corpus/image.json"})
    print(json.dumps({"ok": True, "corpus": len(cases)}))


if __name__ == "__main__":
    sys.path.insert(0, str(harness.ROOT / "tools/artpipe"))
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "job":
        job(sys.argv[2])
    elif cmd == "collect":
        collect(sys.argv[2])
    elif cmd == "synth":
        import synth
        synth.build(harness.validation_root())
    elif cmd == "corpus":
        register_corpus()
    elif cmd == "derive":
        import derive
        derive.build(harness.validation_root())
    else:
        sys.exit(__doc__)
