"""Build independent exact-key cases for real-picture fault types seen in edge review."""

import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "layers"), str(HERE.parents[3] / "tools/artpipe")]

import numpy as np
from layer_scenes import compose_case, write_case

SET = "layeredge_faults"
SIZE = (224, 176)
KINDS = ("purple_spill", "green_fur", "opaque_building", "smoke", "additive_glow")


def make_case(kind):
    """Compose the known foreground over a spatially varying backdrop."""
    w, h = SIZE
    y, x = np.mgrid[:h, :w]
    plate = np.empty((h, w, 4), np.uint8)
    background = (136, 58, 160) if kind in ("purple_spill", "opaque_building", "additive_glow") else (85, 160, 57)
    for channel, value in enumerate(background):
        plate[..., channel] = np.clip(value + 20 * np.sin(y / 37 + channel) + 10 * np.cos(x / 19), 0, 255)
    plate[..., 3] = 255

    hair = 3 * np.sin(y * 0.7) + 2 * np.cos(y * 1.8)
    rx = 49 + (hair if kind == "green_fur" else 0)
    ellipse = 1 - np.hypot((x - 106) / rx, (y - 88) / 57)
    alpha = np.clip(0.5 + ellipse * (35 if kind == "green_fur" else 23), 0, 1)
    colour = np.empty_like(plate)
    colour[..., :3] = (193, 111, 72)
    if kind == "green_fur":
        colour[..., :3] = (47, 34, 28)
    if kind == "opaque_building":
        body = (x >= 66) & (x < 154) & (y >= 70) & (y < 147)
        roof = (y >= 34 + np.abs(x - 110) * 0.68) & (y < 70)
        alpha = body | roof
        colour[..., :3] = (192, 153, 102)
        windows = ((x - 76) % 19 < 7) & ((y - 82) % 22 < 11) & body
        colour[windows, :3] = (37, 48, 69)
    if kind == "smoke":
        alpha = np.clip(0.73 * np.maximum(0, ellipse + 0.31) ** 2
                        * (0.75 + 0.25 * np.sin(x / 8 - y / 13)), 0, 0.9)
        colour[..., :3] = (215, 226, 236)
    if kind == "additive_glow":
        alpha = np.clip(0.5 + (1 - np.hypot((x - 106) / 24, (y - 88) / 28)) * 24, 0, 1)
        colour[..., :3] = (231, 177, 61)
    colour[..., 3] = np.rint(255 * alpha).astype(np.uint8)
    layers = [dict(name="background", role="background", rgba=plate)]
    if kind == "additive_glow":
        glow = np.empty_like(plate)
        glow[..., :3] = (154, 78, 22)
        glow[..., 3] = np.rint(145 * np.maximum(ellipse, 0) ** 2).astype(np.uint8)
        layers.append(dict(name="glow", role="effect", blend="add", rgba=glow))
    layers.append(dict(name="subject", role="element", rgba=colour))
    styles = dict(purple_spill="painterly", green_fur="photoreal", opaque_building="flat_vector",
                  smoke="painterly", additive_glow="cel_anime")
    return compose_case(layers, SIZE, case_id=f"edge_fault_{kind}", subject="element", style=styles[kind],
                        background="patterned", edge=kind, seed=91721, vars={"heldout": True})


def build(root):
    directory = root / SET
    cases = [write_case(make_case(kind), directory) for kind in KINDS]
    for case in cases:
        case["source"]["recipe"]["builder"] = "eval/artpipe/blocks/layeredge/build_faults.py"
    path = directory / "manifest.json"
    path.write_text(json.dumps({"schema": "artpipe.block_cases/1", "set": SET, "blocks": ["layeredge"],
                                "cases": cases}, indent=2) + "\n")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    print(build(parser.parse_args().root))
