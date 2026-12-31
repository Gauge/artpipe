"""Cases for the extend bench (`extend_layers`): layers cropped at the frame, with the part cut off known.

Sources are the generated, shippable-licence cases of `objects`, `scenes`, `textures`, `chars` and `pixelchars`;
trial characters and collected pictures are never used. Per style:
- `subject_side`: an object cutout cut by the right edge; `subject_foot`: a character cutout cut by the bottom edge;
- `strip_side`: the lower part of a scene under a wavy top edge, cut on both sides (a transparent layer that
  runs off the frame); `strip_loop_x` loops the same kind of strip;
- `scene_loop_x`: an opaque scene; `strip_loop_y`: a side strip with a wavy edge, looped vertically;
- `texture_loop_xy` where the style has a texture.
Looped scenes lose the bare paper at the ends that must meet (line art is often drawn with a margin).

    "$PY" eval/artpipe/blocks/extend/build_cases.py
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[3] / "tools/artpipe")]

import harness  # noqa: E402
sys.path.insert(0, str(HERE))
import suite  # noqa: E402

SET = "extend_layers"
SIDE = 768


def load(path, side=SIDE):
    with Image.open(path) as im:
        im = im.convert("RGBA")
        s = side / max(im.size)
        if s < 1:
            im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
        return np.asarray(im).copy()


def generated(case):
    return ("trial" not in json.dumps(case.get("known_bad") or "") and (case.get("source") or {}).get("kind") == "generated"
            and not case.get("is_trial_character") and not case.get("local_only"))


def wavy(n, base, amp, rng):
    """A smooth curve that is not periodic over n, as a height per position."""
    x = np.arange(n) / n
    return base + amp * sum(np.sin(2 * np.pi * (f * x + rng.random())) / (i + 1.5) for i, f in enumerate((0.7, 1.9, 4.3)))


def cut_edge(rgba, axis, rng):
    """Remove the top (axis 1: edge height varies along x) or the left side, with an antialiased wavy edge."""
    h, w = rgba.shape[:2]
    n, depth = (w, h) if axis == 1 else (h, w)
    edge = wavy(n, 0.42 * depth, 0.07 * depth, rng)
    across = np.arange(depth)[:, None] - edge[None]
    alpha = np.clip(across + 0.5, 0, 1)
    out = rgba.copy()
    out[..., 3] = np.rint((alpha if axis == 1 else alpha.T) * 255).astype(np.uint8)
    return out


def trimmed(rgba, axis):
    """The picture without the bare paper at both ends of `axis`: source pixels stay, so no fill can close that gap."""
    detail = suite._line_detail(rgba, axis)
    drawn = np.nonzero(detail >= suite.BARE * np.nanmedian(detail))[0]
    if drawn[0] <= 2 and drawn[-1] >= len(detail) - 3:
        return rgba
    return np.take(rgba, np.arange(drawn[0], drawn[-1] + 1), axis)


def prompt_of(case):
    text = (case.get("source") or {}).get("prompt") or f"{case['style'].replace('_', ' ')} {case['subject']}"
    for tail in (", isolated on", ", plain light", ", single object"):
        text = text.split(tail)[0]
    return text


def build(root=None):
    root = Path(root) if root else harness.validation_root()
    pool = [c for c in harness.load_cases(root=root, sets={"objects", "scenes", "textures", "chars", "pixelchars"})
            if generated(c)]
    dest = root / SET
    if dest.exists():
        shutil.rmtree(dest)           # this builder's own output, rebuilt from the sources
    rows = []

    def add(kind, case, truth, before, step, offset):
        cid = f"{case['style']}_{kind}"
        folder = dest / "cases" / cid
        folder.mkdir(parents=True)
        Image.fromarray(before).save(folder / "layer.png")
        files = {}
        if truth is not None:
            Image.fromarray(truth).save(folder / "truth.png")
            files["truth"] = f"cases/{cid}/truth.png"
        rows.append({"id": cid, "style": case["style"], "subject": case["subject"] if case["subject"] != "texture" else "scene",
                     "image": f"cases/{cid}/layer.png", "files": files,
                     "props": {"kind": kind, "step": step, "offset": offset, "prompt": prompt_of(case),
                               "alpha": "layer" if (before[..., 3] < 255).any() else "opaque"},
                     "source": {"kind": "derived", "derived_from": case["id"], "recipe": case.get("source")},
                     "licence": case.get("licence")})

    for si, style in enumerate(harness.STYLES):
        rng = np.random.default_rng(900 + si)
        mine = {sub: [c for c in pool if c["style"] == style and (c.get("subject") or "character") == sub]
                for sub in ("object", "character", "scene", "texture")}
        for c in mine["character"]:
            c["subject"] = "character"
        if mine["object"]:
            c = mine["object"][0]
            full = load(c["cutout"])
            xs = np.nonzero(full[..., 3].max(0) > 128)[0]
            cut = int(xs[0] + 0.62 * (xs[-1] - xs[0]))
            pad = min(192, full.shape[1] - cut)
            add("subject_side", c, full[:, :cut + pad], full[:, :cut], {"alpha": "extend", "pad": [0, 0, pad, 0]}, [0, 0])
        if mine["character"]:
            c = mine["character"][0]
            full = load(c["cutout"], 1024)
            ys = np.nonzero(full[..., 3].max(1) > 128)[0]
            cut = int(ys[0] + 0.68 * (ys[-1] - ys[0]))
            pad = min(224, full.shape[0] - cut)
            add("subject_foot", c, full[:cut + pad], full[:cut], {"alpha": "extend", "pad": [0, 0, 0, pad]}, [0, 0])
        scenes = mine["scene"]
        if scenes:
            a, b = load(scenes[0]["image"]), load(scenes[-1]["image"])
            strip = cut_edge(a, 1, rng)
            m = 128
            add("strip_side", scenes[0], strip, strip[:, m:-m], {"alpha": "extend", "pad": [m, 0, m, 0]}, [m, 0])
            add("strip_loop_x", scenes[-1], None, cut_edge(trimmed(b, 1), 1, rng), {"loop": "x", "pad": [96, 0, 96, 0]}, [96, 0])
            add("scene_loop_x", scenes[0], None, trimmed(a, 1), {"loop": "x", "pad": [96, 0, 96, 0]}, [96, 0])
            col = trimmed(b[:, : max(256, b.shape[1] // 2)], 0)
            add("strip_loop_y", scenes[-1], None, cut_edge(col, 0, rng), {"loop": "y", "pad": [0, 64, 0, 64]}, [0, 64])
        if mine["texture"]:
            t = load(mine["texture"][0]["image"], 512)
            add("texture_loop_xy", mine["texture"][0], None, t, {"loop": "xy", "pad": [0, 0, 0, 0], "overlap": 64}, [0, 0])
    doc = {"schema": harness.SCHEMA, "set": SET, "blocks": ["extend"], "builder": "eval/artpipe/blocks/extend/build_cases.py",
           "cases": rows}
    (dest / "manifest.json").write_text(json.dumps(doc, indent=1) + "\n")
    return doc


if __name__ == "__main__":
    out = build()
    print(json.dumps({"cases": len(out["cases"]), "ids": [r["id"] for r in out["cases"]]}))
