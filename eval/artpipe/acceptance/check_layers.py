"""Check registered back-to-front PNGs and coverage after moving one layer."""
import argparse
import json

import numpy as np
from PIL import Image


def measure(source, layers, shift, layer_index=-1):
    if not layers or any(layer.size != source.size for layer in layers):
        raise ValueError("Every layer must match the source canvas")
    if not 0 < abs(shift) < source.width:
        raise ValueError("Shift must be nonzero and smaller than the canvas width")
    width = source.width
    if not -len(layers) <= layer_index < len(layers):
        raise ValueError("Layer index is outside the stack")
    layer_index %= len(layers)
    moving = layers[layer_index]
    lower = Image.new("RGBA", source.size)
    for layer in layers[:layer_index]:
        lower.alpha_composite(layer)
    rest = lower.copy()
    for layer in layers[layer_index:]:
        rest.alpha_composite(layer)
    delta = np.abs(np.asarray(rest.convert("RGBa"), dtype=np.int16) -
                   np.asarray(source.convert("RGBa"), dtype=np.int16))
    above = Image.new("RGBA", source.size)
    for layer in layers[layer_index + 1:]:
        above.alpha_composite(layer)
    alpha = moving.getchannel("A")
    moved = Image.new("L", source.size)
    moved.paste(alpha, (shift, 0))
    revealed = (np.asarray(alpha) == 255) & (np.asarray(moved) == 0) & (np.asarray(above.getchannel("A")) < 255)
    # Exclude the viewport strip lost to the pan.
    revealed[:, :max(shift, 0)] = False
    revealed[:, min(width, width + shift):] = False
    missing = revealed & (np.asarray(lower.getchannel("A")) < 255)
    return {"alignment_mismatched_pixels": int((delta.max(axis=2) > 1).sum()),
            "alignment_max_channel_error": int(delta.max()),
            "revealed_pixels": int(revealed.sum()), "unfilled_revealed_pixels": int(missing.sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("layers", nargs="+")
    parser.add_argument("--shift", type=int, required=True, help="signed layer move in pixels")
    parser.add_argument("--layer", type=int, default=-1, help="zero-based index (default: nearest layer)")
    args = parser.parse_args()

    def load(path):
        with Image.open(path) as image:
            return image.convert("RGBA")

    result = measure(load(args.source), [load(path) for path in args.layers], args.shift, args.layer)
    print(json.dumps(result))
    return int(bool(result["alignment_mismatched_pixels"] or result["unfilled_revealed_pixels"]
                    or not result["revealed_pixels"]))


if __name__ == "__main__":
    raise SystemExit(main())
