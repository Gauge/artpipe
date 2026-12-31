"""Capture SAM 3 once, then score union and caster recovery on an explicit partition."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

from layer_shadow import LUMA, caster_hints, detect, model_support, sam_proposals
from visibility import from_case, gate


def propose(manifest, output):
    from broker_runner import gpu
    from segment import SAM3_VRAM_MIB

    rows = json.loads(manifest.read_text())["cases"]
    images = [manifest.parent / row["image"] for row in rows]
    output.mkdir(parents=True, exist_ok=False)
    job = {"model": "sam3", "task": "layershadow:projected-keys", "transient": True,
           "resources": {"vram_mib": SAM3_VRAM_MIB, "source": "segment_engine_budget", "hard_limit": True}}

    def free():
        cmd = ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"]
        return int(subprocess.check_output(cmd, text=True).splitlines()[0])

    with gpu(job, 1, free):
        before = time.monotonic()
        prior = os.environ.get("ARTPIPE_BROKER_HELD")
        os.environ["ARTPIPE_BROKER_HELD"] = "1"
        try:
            proposals = sam_proposals(images, output / "segment")
        finally:
            if prior is None:
                os.environ.pop("ARTPIPE_BROKER_HELD", None)
            else:
                os.environ["ARTPIPE_BROKER_HELD"] = prior
        elapsed = time.monotonic() - before
    for row, masks in zip(rows, proposals, strict=True):
        np.savez_compressed(output / f"{row['id']}.npz", *[np.rint(mask * 255).astype(np.uint8) for mask in masks])
    (output / "batch.json").write_text(json.dumps({"cases": len(rows), "lease_seconds": elapsed}) + "\n")
    print(f"SAM 3 ran on {len(rows)} cases under one lease in {elapsed:.1f}s.", flush=True)


def _validated_model_union(source, support, casters):
    """Apply the established boundary photometry without changing the model's union geometry."""
    field = ndimage.gaussian_filter(source[..., :3].astype(np.float32) / 255, (1, 1, 0))
    valid = np.ones(support.shape, dtype=bool)
    for _, caster, _ in casters:
        valid &= ~caster
    labels, _ = ndimage.label(support)
    keep = np.zeros_like(support)
    for i, box in enumerate(ndimage.find_objects(labels), 1):
        if box is None:
            continue
        window = tuple(slice(max(0, s.start - 3), min(n, s.stop + 3))
                       for s, n in zip(box, support.shape, strict=True))
        local = labels[window] == i
        inside = local & ~ndimage.binary_erosion(local, iterations=2)
        outside = ndimage.binary_dilation(local, iterations=3) & valid[window] & ~support[window]
        if not inside.any() or not outside.any():
            continue
        near = ndimage.distance_transform_edt(~outside, return_distances=False, return_indices=True)
        patch = field[window]
        losses = 1 - patch[inside] / np.maximum(patch[tuple(near[:, inside])], .04)
        fit = np.median(losses, axis=0)
        consistent = (losses @ LUMA > .05) & (np.max(np.abs(losses - fit), axis=-1) < .22)
        if fit @ LUMA >= .07 and fit.min() >= -.12 and consistent.mean() >= .35:
            keep[window] |= local
    return keep


def score(manifest, proposals, partition, output, methods, *, direction_hints=False):
    rows = json.loads(manifest.read_text())["cases"]
    with output.open("w") as log:
        for row in rows:
            if partition is not None and row.get("partition") != partition:
                continue
            layers, source, measurements, masks = from_case(manifest.parent, row)
            vis = layers.visible_masks()
            hints = [{"name": l.name, "role": l.role, "mask": vis[l.name]}
                     for l in layers.layers if l.role in ("figure", "element")]
            prompts = []
            if any(method != "cpu" for method in methods):
                with np.load(proposals / f"{row['id']}.npz", allow_pickle=False) as data:
                    prompts = [data[name].astype(np.float32) / 255 for name in data.files]
            configurations = [("image", (), None), ("hinted", hints, None)]
            if direction_hints and (direction := row.get("vars", {}).get("light_direction")):
                configurations.append(("hinted_light", hints, direction))
            for kind, elements, direction in configurations:
                baseline = detect(source, elements, direction=direction)
                for method in methods:
                    candidate = baseline if method == "cpu" else model_support(
                        source, prompts, elements, direction=direction)
                    if method == "sam_filtered" and candidate:
                        support = np.logical_or.reduce([r["mask"] >= .5 for r in candidate])
                        filtered = _validated_model_union(source, support, caster_hints(elements, source.shape[:2]))
                        candidate = model_support(source, [filtered], elements, direction=direction)
                    fallback = method != "cpu" and not candidate
                    if fallback:
                        candidate = baseline
                    stats = gate(masks, [m["required"] for m in measurements],
                                 [part["mask"] >= .5 for part in candidate],
                                 key_owners=[m["caster"] for m in measurements] if elements else None,
                                 proposal_owners=[part.get("caster") for part in candidate] if elements else None)
                    print(json.dumps({
                        "case": row["id"], "style": row["style"], "partition": row.get("partition"),
                        "inputs": kind, "method": method, "proposals": len(prompts), "fallback": fallback,
                        "visibility": measurements, **stats,
                    }), file=log, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    take = sub.add_parser("propose")
    take.add_argument("manifest", type=Path)
    take.add_argument("output", type=Path)
    grade = sub.add_parser("score")
    grade.add_argument("manifest", type=Path)
    grade.add_argument("proposals", type=Path)
    grade.add_argument("output", type=Path)
    grade.add_argument("--partition", choices=("development", "holdout"))
    grade.add_argument("--direction-hints", action="store_true")
    grade.add_argument("--methods", nargs="+", default=["cpu", "sam_union", "sam_filtered"],
                       choices=("cpu", "sam_union", "sam_filtered"))
    args = cli.parse_args()
    if args.command == "propose":
        propose(args.manifest, args.output)
    else:
        score(args.manifest, args.proposals, args.partition, args.output, args.methods,
              direction_hints=args.direction_hints)
