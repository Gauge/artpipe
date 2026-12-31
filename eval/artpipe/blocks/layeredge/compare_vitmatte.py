"""Compare two ViTMatte checkpoints with identical, fixed evaluation crops."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from compare_alpha import cases, metric, suite

MAX_SIDE = 384


def prepare(args):
    import numpy as np
    from PIL import Image
    from layer_matte import band_radius, crop_box, make_trimap

    args.work.mkdir(parents=True, exist_ok=True)
    index = args.work / "crops.json"
    items = json.loads(index.read_text()) if index.exists() else []
    seen = {}
    for item in items:
        row = item["facts"]
        if row["grow"] != args.grow:
            raise ValueError("Use a separate work directory for a different mask variant")
        seen[row["set"], row["case"], row["target"]] = item
    for case in cases(args.manifest):
        set_name = case["set"]
        cid = case["id"]
        tags = case.get("vars", {})
        element = case.get("props", {}).get("element_id", cid)
        truth, source, refs = suite._load({"cases": {cid: case}}, cid)
        radius = band_radius(*source.shape[:2])
        for row in suite.input_rows(truth, refs, grow=args.grow):
            name = row["name"]
            if (refs[name]["visible"] > 0).sum() < 24:
                continue
            previous = seen.get((set_name, cid, name))
            if previous is not None:
                previous["facts"]["element"] = element
                continue
            guide = make_trimap(row["mask"], radius)
            x0, y0, x1, y1 = crop_box(guide, radius)
            crop = np.s_[y0:y1, x0:x1]
            item_id = f"{len(items):04d}"
            image = Image.fromarray(source[crop][..., :3])
            small_guide = Image.fromarray(guide[crop])
            if max(image.size) > MAX_SIDE:
                scale = MAX_SIDE / max(image.size)
                size = tuple(max(1, round(dim * scale)) for dim in image.size)
                image = image.resize(size, Image.Resampling.BILINEAR)
                small_guide = small_guide.resize(size, Image.Resampling.NEAREST)
            image.save(args.work / f"{item_id}.rgb.png")
            small_guide.save(args.work / f"{item_id}.trimap.png")
            Image.fromarray(guide[crop]).save(args.work / f"{item_id}.native.png")
            facts = {"case": cid, "set": case["set"], "style": case["style"], "target": name,
                     "element": element,
                     "edge": tags.get("edge_type", tags.get("edge")), "grow": args.grow,
                     "holdout": case.get("holdout", case["set"] in ("layer_real", "layer_artist", "layeredge_faults"))}
            items.append({"id": item_id, "facts": facts, "case": case,
                          "crop": [int(x0), int(y0), int(x1), int(y1)]})
    index.write_text(json.dumps(items, indent=1) + "\n")
    print(json.dumps({"crops": len(items), "max_side": MAX_SIDE, "grow": args.grow}))


def infer(args):
    import os
    import torch
    from PIL import Image
    import layer_matte

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    items = []
    for item in json.loads((args.work / "crops.json").read_text()):
        stem = args.work / item["id"]
        out = stem.with_suffix(f".{args.label}.png")
        image = stem.with_suffix(".rgb.png")
        if out.exists():
            try:
                with Image.open(out) as im, Image.open(image) as rgb:
                    valid = im.size == rgb.size
                    im.verify()
                if valid:
                    continue
            except OSError:
                pass
        items.append({"input": str(image), "trimap": str(stem.with_suffix(".trimap.png")), "out_mask": str(out)})
    job = args.work / f"job-{args.label}.json"
    job.write_text(json.dumps({"items": items, "model": str(args.model), "priority": 1, "device": args.device}))
    if items:
        layer_matte._worker(job)
    print(json.dumps({"label": args.label, "new_crops": len(items), "device": args.device}))


def score(args):
    import numpy as np
    from PIL import Image
    from layer_cleanup import recover_foreground
    from layer_matte import constrain

    rows = []
    loaded = None
    last_id = None
    for item in json.loads((args.work / "crops.json").read_text()):
        cid = item["case"]["id"]
        if cid != last_id:
            loaded = suite._load({"cases": {cid: item["case"]}}, cid)
            last_id = cid
        _, source, refs = loaded
        name = item["facts"]["target"]
        ref = refs[name]
        stem = args.work / item["id"]
        with Image.open(stem.with_suffix(".native.png")) as im:
            guide = np.asarray(im)
        x0, y0, x1, y1 = item["crop"]
        for label in args.labels:
            with Image.open(stem.with_suffix(f".{label}.png")) as im:
                raw = np.asarray(im.resize((x1 - x0, y1 - y0), Image.Resampling.BILINEAR), np.float32) / 255
            alpha = np.zeros(source.shape[:2], np.float32)
            alpha[y0:y1, x0:x1] = constrain(raw, guide)
            rgba, _ = recover_foreground(source, alpha)
            rows.append(metric(source, {**item["facts"], "condition": label}, name, ref,
                               rgba[..., 3] / 255.0, rgba[..., :3]))
    args.out.write_text(json.dumps(rows, indent=1) + "\n")
    print(json.dumps({"measurements": len(rows), "out": str(args.out)}))


def label(value):
    if re.fullmatch(r"[a-zA-Z0-9_-]+", value) is None:
        raise argparse.ArgumentTypeError("Model labels need letters, digits, underscores or hyphens")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    prep = modes.add_parser("prepare")
    prep.add_argument("--manifest", type=Path, action="append", required=True)
    prep.add_argument("--grow", type=int, choices=(0, 2), default=2)
    run = modes.add_parser("infer")
    run.add_argument("--model", type=Path, required=True)
    run.add_argument("--label", type=label, required=True)
    run.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    run.add_argument("--threads", type=int, default=4)
    evaluate = modes.add_parser("score")
    evaluate.add_argument("--labels", type=label, nargs="+", required=True)
    evaluate.add_argument("--out", type=Path, required=True)
    for subparser in (prep, run, evaluate):
        subparser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    {"prepare": prepare, "infer": infer, "score": score}[args.mode](args)


if __name__ == "__main__":
    main()
