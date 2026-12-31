"""Print a runnable job with a measured synthetic plane."""
import json
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
from PIL import Image

base = Path("data/artpipe/tmp")
base.mkdir(parents=True, exist_ok=True)
folder = base / Path(mkdtemp(dir=base)).name  # caller-relative, as mkdtemp returns absolute paths
rgb = np.random.default_rng(17).integers(0, 256, (96, 168, 3), dtype="uint8")
Image.fromarray(rgb[:, :-8]).save(folder / "left.png")
Image.fromarray(rgb[:, 8:]).save(folder / "right.png")
settings = json.loads(Path(__file__).with_name("manifest.json").read_text())["example"]
settings.update(left=str(folder / "left.png"), right=str(folder / "right.png"))
print(json.dumps(dict(goal="stereorelief", seed=17, **settings), separators=(",", ":")))
