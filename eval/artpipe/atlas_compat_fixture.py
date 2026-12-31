"""Real atlaspack fixtures shared by the atlas compatibility regressions."""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import atlaspack


def make_packed_atlas(root, name="packed"):
    """Return a two-page trimmed/rotated atlas and its original RGBA frames."""
    source = root / f"{name}-source"
    source.mkdir()
    boxes = [(10, 8, 58, 34), (4, 16, 56, 40), (12, 6, 36, 58), (8, 10, 56, 56)]
    originals = []
    for index, (x0, y0, x1, y1) in enumerate(boxes):
        image = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
        yy, xx = np.mgrid[0:y1-y0, 0:x1-x0]
        pixels = np.zeros((y1-y0, x1-x0, 4), dtype=np.uint8)
        pixels[..., 0] = (xx * 13 + yy * 7 + index * 17) % 256
        pixels[..., 1] = (xx * 3 + yy * 19 + index * 29) % 256
        pixels[..., 2] = (xx * 11 + yy * 5 + index * 37) % 256
        pixels[..., 3] = 255
        image.paste(Image.fromarray(pixels), (x0, y0))
        image.save(source / f"{index:04d}.png")
        originals.append(image)
    packed = root / f"{name}-packed"
    packed.mkdir()
    path = atlaspack.atlaspack(
        {
            "frames": [str(source / f"{index:04d}.png") for index in range(4)],
            "trim": True,
            "allow_rotation": True,
            "max_size": [64, 128],
            "power_of_two": True,
            "extrude": 1,
            "padding": 2,
            "preview": False,
        },
        packed,
        Path,
        None,
    )
    doc = json.loads(path.read_text(encoding="utf-8"))
    if len(doc["meta"]["pages"]) < 2 or not any(row["rotated"] for row in doc["frames"]):
        raise AssertionError("fixture must contain multiple pages and a rotated frame")
    if not all(row["trimmed"] for row in doc["frames"]):
        raise AssertionError("fixture must contain trimmed frames")
    return path, originals
