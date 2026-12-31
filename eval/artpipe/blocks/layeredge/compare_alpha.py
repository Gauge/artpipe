"""Compare alpha on fixed keys using matched mask and plate conditions."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import suite

CONDITIONS = ("mask_only", "screened_plate", "clean_plate", "blurred_plate", "shifted_plate")
BLUR_SIGMA = 1.5
RGB_SHIFT = (6, -5, 4)


def cases(manifests):
    for path in manifests:
        doc = json.loads(path.read_text())
        for case in doc["cases"]:
            case["set"] = doc["set"]
            case["image"] = str(path.parent / case["image"])
            case["files"]["layerset"] = str(path.parent / case["files"]["layerset"])
            yield case


def metric(source, row, name, ref, alpha, rgb):
    """Score production RGB and include the exact-RGB alpha comparison."""
    metrics = suite.score(source, {name: ref}, {name: alpha}, {name: rgb})
    facts = metrics["per_target"][name]
    return {**row, **facts, "pass": (facts["halo_de"] is not None
                                    and metrics["halo_de"] <= suite.LIMITS["halo_de"][1]
                                    and metrics["boundary_f_min"] >= suite.LIMITS["boundary_f_min"][1])}


def measure_case(case):
    import numpy as np
    from scipy import ndimage
    from layer_matte import band_radius, constrain, cpu_alpha, crop_box, make_trimap, plate_alpha
    from layer_cleanup import recover_foreground

    cid = case["id"]
    truth, source, refs = suite._load({"cases": {cid: case}}, cid)
    radius = band_radius(*source.shape[:2])
    tag = case.get("vars", {})
    edge = tag.get("edge_type", tag.get("edge"))
    for grow in (0, 2):
        for row in suite.input_rows(truth, refs, grow):
            name = row["name"]
            ref = refs[name]
            base = {"case": cid, "set": case["set"], "style": case["style"], "target": name,
                    "element": case.get("props", {}).get("element_id", cid),
                    "edge": edge, "grow": grow, "holdout": case.get("holdout", case["set"] in
                    ("layer_real", "layer_artist", "layeredge_faults"))}
            mask = row["mask"]
            guide = make_trimap(mask, radius)
            x0, y0, x1, y1 = crop_box(guide, radius)
            crop = np.s_[y0:y1, x0:x1]
            clean = np.rint(ref["behind"]).astype(np.uint8)
            plates = {"mask_only": None, "screened_plate": clean, "clean_plate": clean,
                      "blurred_plate": np.rint(ndimage.gaussian_filter(clean.astype(np.float32),
                                                                      (BLUR_SIGMA, BLUR_SIGMA, 0))).astype(np.uint8),
                      "shifted_plate": np.clip(clean.astype(np.int16) + RGB_SHIFT, 0, 255).astype(np.uint8)}
            for condition in CONDITIONS:
                b = plates[condition]
                subplate = None if b is None else b[crop]
                if condition in ("mask_only", "screened_plate"):
                    a = cpu_alpha(source[crop], guide[crop], mask[crop], plate=subplate)
                else:
                    a = plate_alpha(source[crop], subplate, guide[crop], mask[crop])
                alpha = np.zeros(mask.shape, np.float32)
                alpha[crop] = constrain(a, guide[crop])
                rgba, _ = recover_foreground(source, alpha, plate=b)
                alpha = rgba[..., 3] / 255.0
                changes = None if b is None else float(np.abs(b[crop].astype(np.float32) - clean[crop]).mean())
                yield metric(source, {**base, "condition": condition, "plate_mae_rgb_bytes": changes},
                             name, ref, alpha, rgba[..., :3])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    done = set()
    if args.out.exists():
        for line in args.out.read_text().splitlines():
            doc = json.loads(line)
            done.add((doc["set"], doc["case"]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pending = [c for c in cases(args.manifest) if (c["set"], c["id"]) not in done]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool, args.out.open("a") as stream:
        for doc in pool.map(measure, pending):
            stream.write(json.dumps(doc) + "\n")
            stream.flush()
            print(doc["case"], flush=True)


def measure(case):
    return {"set": case["set"], "case": case["id"], "rows": list(measure_case(case))}


if __name__ == "__main__":
    main()
