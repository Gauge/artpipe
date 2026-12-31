"""Preview of one scene: peek.py WORKDIR [style]"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

import look

w = Path(sys.argv[1])
style = sys.argv[2] if len(sys.argv) > 2 else "photo"
g = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
r = np.load(w / "raw/preview.npz")
c = look.tone(r["rgb"], **g)
a = np.ones(c.shape[:2], np.float32)
if style == "flat":
    z = r["z"].copy()
    c = look.flat(c, r["alb"].astype(np.float32), a, z, r["nor"].astype(np.float32), c.shape[1], 1, width=1.2)
if style == "painted":
    rel, ang = look.strokes(a.shape, 5, 9, 1.8)
    c = look.paint(c, a, rel, ang, 5, 2.3, .016)
Image.fromarray((c * 255 + .5).astype(np.uint8)).save(w / f"preview_{style}.png")
