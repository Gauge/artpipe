"""Print a runnable job with a colour ramp and a depth ramp."""
import json
from pathlib import Path
from tempfile import mkdtemp

from PIL import Image

base = Path("data/artpipe/tmp")
base.mkdir(parents=True, exist_ok=True)
folder = base / Path(mkdtemp(dir=base)).name  # caller-relative, as mkdtemp returns absolute paths
ramp = Image.frombytes("L", (256, 32), bytes(range(256))*32)
ramp.save(folder / "depth.png")
Image.merge("RGB", (ramp, ramp.transpose(Image.Transpose.FLIP_LEFT_RIGHT), ramp)).save(folder / "colour.png")
settings = json.loads(Path(__file__).with_name("manifest.json").read_text())["example"]
settings.update(input=str(folder / "colour.png"), maps=[str(folder / "depth.png")], exposure=1)
print(json.dumps(dict(goal="colordeliver", seed=17, **settings), separators=(",", ":")))
