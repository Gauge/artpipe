"""Print a runnable job with an original measured test card."""
import json
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
from PIL import Image

base = Path("data/artpipe/tmp")
base.mkdir(parents=True, exist_ok=True)
path = base / Path(mkdtemp(dir=base)).name / "sample.png"  # caller-relative, as mkdtemp returns absolute paths
rgb = np.random.default_rng(17).integers(64, 180, (96, 128, 3), dtype="uint8")
rgb[:4, :4] = [130, 125, 110]
rgb[42:46, 38:48] = 255
Image.fromarray(rgb).save(path)
settings = json.loads(Path(__file__).with_name("manifest.json").read_text())["example"]
print(json.dumps(dict(goal="phototile", seed=17, **{**settings, "input": str(path)}), separators=(",", ":")))
