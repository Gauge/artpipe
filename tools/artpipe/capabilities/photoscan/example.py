"""Print a measured, calibrated four-camera test job on an original textured plane."""
import json
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
from PIL import Image


def plane(dest):
    job = json.loads(Path(__file__).with_name("manifest.json").read_text())["example"]
    rng = np.random.default_rng(17)
    rgb = rng.integers(0, 256, (96, 152, 3), dtype="uint8")
    paths = []
    # x offsets of -0.15, 0, +0.15 and +0.075 m, 80 pixels per metre.
    for i, offset in enumerate((0, 12, 24, 18)):
        path = dest / f"view{i}.png"
        Image.fromarray(rgb[:, offset:offset+128]).save(path)
        paths.append(str(path))
    return dict(job, goal="photoscan", seed=17, views=paths[:-1], holdout=paths[-1])


if __name__ == "__main__":
    base = Path("data/artpipe/tmp")
    base.mkdir(parents=True, exist_ok=True)
    print(json.dumps(plane(Path(mkdtemp(dir=base)))))
