"""CPU cutout rim comparison over a fixed matte or an optional removal plate.

The production cutout stays untouched. Pass a JSON array of cases (id, source,
cutout, optional draft) and an output folder. Cases with "native_cells": true
use a binary native-pixel trial instead of multilevel foreground estimation.
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tools" / "artpipe"))

import cutout
from draft_join import join
from layer_cleanup import recover_foreground


from cutout_colour import native_cells as cell_candidate, strands as multilevel


def plate_fit(source, alpha, foreground, draft):
    """Use a joined plate as a backing and solve coverage only within the old soft band."""
    scope = ndi.binary_dilation(alpha > 0, iterations=8)
    joined, _, _, facts = join(Image.fromarray(source), Image.fromarray(draft), exclude=scope)
    plate = np.asarray(joined.convert("RGB"))
    backing = plate.astype(np.float32) / 255
    local = ndi.uniform_filter(backing, size=(7, 7, 1))
    variance = ndi.uniform_filter(backing**2, size=(7, 7, 1)) - local**2
    smooth = np.maximum(variance, 0).max(axis=2) <= (6 / 255)**2
    direction = foreground[..., :3].astype(np.float32) / 255 - backing
    observed = source.astype(np.float32) / 255 - backing
    length = np.linalg.norm(direction, axis=2)
    projected = np.sum(observed * direction, axis=2) / np.maximum(length**2, 1e-6)
    error = np.linalg.norm(observed - projected[..., None] * direction, axis=2)
    soft = (alpha > 0) & (alpha < 255)
    backed = soft & smooth
    valid = backed & (length > .12) & (error < .04)
    valid &= (projected >= 0) & (projected <= 1)
    coverage = np.where(valid, projected, alpha / 255)
    solved, _ = recover_foreground(source, coverage, plate=plate)
    cut = np.dstack((source, alpha))
    cut[alpha == 0, :3] = 0
    cut[soft, :3] = foreground[soft, :3]
    cut[backed] = solved[backed]
    return cut, plate, {**facts, "soft_pixels_with_smooth_plate": int(backed.sum())}


def read(path, mode):
    with Image.open(path) as im:
        return np.asarray(im.convert(mode))


def run(case, output):
    source = read(case["source"], "RGB")
    saved = read(case["cutout"], "RGBA")
    alpha = saved[..., 3]
    if source.shape[:2] != alpha.shape:
        raise ValueError(f"{case['id']}: source and alpha must share the canvas.")
    folder = output / case["id"]
    folder.mkdir(parents=True, exist_ok=True)
    off = np.dstack((source, alpha))
    off[alpha == 0] = 0
    on = np.dstack((cutout.unmix_foreground(source, alpha.astype(np.float32) / 255), alpha))
    candidate = cell_candidate(source, alpha) if case.get("native_cells") else multilevel(source, alpha)
    outputs = {"source": source, "saved": saved, "off": off, "on": on, "multi": candidate}
    if draft := case.get("draft"):
        fit, plate, facts = plate_fit(source, alpha, candidate, read(draft, "RGB"))
        outputs.update({"plate-fit": fit, "plate": plate})
        (folder / "plate-facts.json").write_text(json.dumps(facts, indent=2, default=str))
    for name, pixels in outputs.items():
        Image.fromarray(pixels).save(folder / f"{name}.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    for case in json.loads(args.cases.read_text()):
        run(case, args.output)


if __name__ == "__main__":
    main()
