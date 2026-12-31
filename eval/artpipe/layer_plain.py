"""A small exact split picture for tests: ground, a wheel of four arms behind a post, a door ajar, a two-part arm and a ball."""
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import layerset  # noqa: E402

W, H = 420, 300


def tex(seed, base, amp=.05):
    r = np.random.default_rng(seed)
    n = ndimage.gaussian_filter(r.normal(size=(H, W, 1)), (3, 3, 0))
    n = n / n.std() * amp + r.normal(size=(H, W, 1)) * .012
    return np.clip(np.array(base) / 255 + n, 0, 1)


def soft(sdf):
    return np.clip(.5 - sdf, 0, 1)


def capsule(a, b, r):
    y, x = np.mgrid[0:H, 0:W] + .5
    p = np.stack([x, y], -1) - a
    d = np.array(b, float) - a
    t = np.clip((p @ d) / (d @ d), 0, 1)
    return soft(np.linalg.norm(p - t[..., None] * d, axis=-1) - r)


def poly(pts):
    from PIL import Image, ImageDraw

    im = Image.new("L", (W * 4, H * 4))
    ImageDraw.Draw(im).polygon([(x * 4, y * 4) for x, y in pts], fill=255)
    return np.asarray(im.resize((W, H), Image.Resampling.BOX)) / 255


def make():
    y, x = np.mgrid[0:H, 0:W] + .5
    c = (130, 120)
    L = [("wall", np.ones((H, W)), tex(1, (150, 170, 190)), "scene", None),
         ("ground", soft(230 - y), tex(2, (110, 130, 70)), "scene", None)]
    for i in range(4):
        a = np.radians(20 + 90 * i)
        d = np.array([np.cos(a), np.sin(a)])
        L.append((f"arm_{i + 1}", capsule(np.add(c, d * 8), np.add(c, d * 85), 9), tex(3 + i, (190, 140, 80)), "object", "hub"))
    L += [("hub", soft(np.hypot(x - c[0], y - c[1]) - 16), tex(9, (90, 60, 50)), "object", None),
          ("post", soft(np.maximum(np.abs(x - 165) - 9, 60 - y)), tex(10, (70, 90, 60)), "object", None),
          ("room", poly([(250, 80), (330, 80), (330, 240), (250, 240)]), tex(11, (60, 40, 50)), "scene", None),
          ("leaf", poly([(330, 80), (330, 240), (280, 262), (280, 62)]), tex(12, (200, 90, 70)), "object", None),
          ("upper", capsule((365, 90), (365, 150), 13), tex(13, (60, 110, 160)), "clothing", None),
          ("lower", capsule((365, 150), (365, 205), 13), tex(13, (60, 110, 160)), "clothing", "upper"),
          ("ball", soft(np.hypot(x - 215, y - 235) - 22), tex(15, (220, 200, 80)), "object", None)]
    order = ["wall", "ground", "room", "arm_1", "arm_2", "arm_3", "arm_4", "hub", "post", "leaf", "lower", "upper", "ball"]
    L.sort(key=lambda r: order.index(r[0]))
    ls = layerset.LayerSet(W, H, profile="scene")
    rows = []
    for z, (n, a, t, role, parent) in enumerate(L):
        a8 = np.rint(a * 255).astype(np.uint8)
        ls.add(n, np.dstack([np.rint(t * 255).astype(np.uint8), a8]) * (a8 > 0)[..., None], z=z, role="background" if role == "scene" else "element")
        r = {"name": n, "say": n.replace("_", " "), "role": role, "parent": parent, "of": None}
        if n == "hub":
            r.update(joint={"x": c[0], "y": c[1], "half": 0}, motion={"kind": "turn", "range": [-180, 180]})
        if n.startswith("arm"):
            r.update(joint={"x": c[0], "y": c[1], "half": 0}, motion={"kind": "turn", "range": [-180, 180]},
                     twins={"names": [f"arm_{i}" for i in range(1, 5)], "step": 90})
        if n == "leaf":
            r.update(joint={"x": 330, "y": 160, "half": 0}, motion={"kind": "hinge", "range": [-25, 8], "size": [160, 85],
                                                                   "plane": [[330, 80], [330, 240], [280, 262], [280, 62]]})
        if n == "lower":
            r.update(joint={"x": 365, "y": 150, "half": 13}, motion={"kind": "turn", "range": [-70, 70]})
        rows.append(r)
    hidden = ls.hidden_masks()
    for i, l in enumerate(ls.ordered()):
        l.completed = hidden[l.name] & (l.alpha > 0)
        l.depth = np.full((H, W), 9000 + 4000 * i, np.uint16)
    ls.tree = {"schema": "artpipe.parttree/1", "camera": {"focal_px": 420, "by": "caller"}, "width": W, "height": H, "parts": rows, "orders": []}
    return ls, ls.tree
