"""Build the `layer_real` answer-key set: real generated art composed into exact layer stacks.

Each case puts one original character cutout and one object cutout (from the `chars/` and `objects/`
validation sets) over a style-matched scene (`scenes/`), with a Multiply cast shadow under the figure.
The object stands in front of the figure in odd variants and behind it in even ones, so both the figure
and the scene have hidden pixels whose truth is known. Cutouts keep their soft matte edges.

Only generated originals are used: `corpus_*` (trial characters and third-party fan art) and `licensed_*`
inputs are excluded, as are local_only cases. Licences are carried from the inputs.

    "$PY" eval/artpipe/blocks/layers/build_real.py [--root DIR] [--source DIR]
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(ROOT / "tools/artpipe"))
if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import numpy as np
from PIL import Image
from scipy import ndimage

import layer_scenes  # noqa: E402
import layerset  # noqa: E402

SET = "layer_real"
SIZE = (512, 512)
# Styles without their own scenes and objects borrow a neighbour's.
BORROW = {"chibi": "cel_anime"}


def usable(case) -> bool:
    cid = case["id"].split("/", 1)[-1]
    return not ("corpus" in cid or "licensed" in cid or case.get("local_only") or case.get("is_trial_character")
                or "local_only" in case.get("tags", []))


def place(path, box, *, nearest=False):
    """Trim a cutout to its alpha, fit it into `box` (x0, y0, x1, y1) standing on the bottom edge, keep soft alpha."""
    w, h = SIZE
    with Image.open(path) as im:
        src = np.asarray(im.convert("RGBA"))
    ys, xs = np.nonzero(src[..., 3] >= 8)
    src = src[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    sh, sw = src.shape[:2]
    bw, bh = box[2] - box[0], box[3] - box[1]
    fit = min(bw / sw, bh / sh)
    nw, nh = max(8, round(sw * fit)), max(8, round(sh * fit))
    if nearest:
        out = np.asarray(Image.fromarray(src, "RGBA").resize((nw, nh), Image.Resampling.NEAREST)).copy()
        out[..., 3] = np.where(out[..., 3] >= 128, 255, 0)
    else:
        # Premultiplied resize so edge colour never picks up the transparent pixels' colour.
        a = src[..., 3:4] / 255.0
        pm = np.concatenate([src[..., :3] * a, src[..., 3:4].astype(np.float64)], -1)
        res = np.stack([np.asarray(Image.fromarray(np.clip(pm[..., c], 0, 255).astype(np.float32), "F")
                                   .resize((nw, nh), Image.Resampling.LANCZOS)) for c in range(4)], -1)
        alpha = np.clip(res[..., 3], 0, 255)
        alpha[alpha < 4] = 0
        rgb = np.where(alpha[..., None] > 0, res[..., :3] / np.maximum(alpha[..., None] / 255.0, 1e-6), 0)
        out = np.concatenate([np.clip(np.rint(rgb), 0, 255), np.rint(alpha)[..., None]], -1).astype(np.uint8)
    canvas = np.zeros((h, w, 4), np.uint8)
    ox, oy = box[0] + (bw - nw) // 2, box[3] - nh
    canvas[oy:oy + nh, ox:ox + nw] = out
    # Matting specks in the cutout are not part of the answer key.
    labels, n = ndimage.label(canvas[..., 3] > 0, structure=np.ones((3, 3), bool))
    if n > 1:
        sizes = np.bincount(labels.ravel())
        canvas[(sizes[labels] < 16) & (labels > 0)] = 0
    return layerset.bleed_colour(canvas, 2)


def cast_shadow(figure, *, nearest=False):
    """Soft Multiply ellipse at the figure's feet."""
    w, h = SIZE
    ys, xs = np.nonzero(figure[..., 3] >= 128)
    cx, base, half = (xs.min() + xs.max()) / 2, ys.max(), (xs.max() - xs.min()) * 0.55
    yy, xx = np.mgrid[0:h, 0:w]
    d = ((xx - cx) / max(half, 8)) ** 2 + ((yy - base) / max(half * 0.18, 4)) ** 2
    alpha = np.clip(1.0 - d, 0, 1) ** 0.8 * 150
    if nearest:
        alpha = np.where(alpha >= 60, 150, 0)
    out = np.zeros((h, w, 4), np.uint8)
    out[..., :3] = (70, 60, 80)
    out[..., 3] = np.rint(alpha).astype(np.uint8)
    return out


def plan_cases(source_root: Path):
    import harness

    cases = [c for c in harness.load_cases(source_root, sets={"chars", "objects", "scenes"}) if usable(c)]
    pick = {s: {} for s in ("chars", "objects", "scenes")}
    for c in cases:
        f = c.get("image") if c["set"] == "scenes" else c.get("cutout")
        if f and Path(f).is_file():
            pick[c["set"]].setdefault(c["style"], []).append(c)
    out = []
    for style in sorted(pick["chars"]):
        base = BORROW.get(style, style)
        scenes, objects = pick["scenes"].get(base), pick["objects"].get(base)
        if not (scenes and objects):
            continue
        for v, ch in enumerate(sorted(pick["chars"][style], key=lambda c: c["id"])[:2]):
            out.append({"style": style, "variant": v + 1, "char": ch, "scene": scenes[v % len(scenes)],
                        "object": objects[v % len(objects)], "front": v % 2 == 0})
    return out


def build_case(row):
    style = row["style"]
    nearest = style == "pixel_art"
    with Image.open(row["scene"]["image"]) as im:
        bg = np.asarray(im.convert("RGBA").resize(SIZE, Image.Resampling.NEAREST if nearest else Image.Resampling.LANCZOS))
    bg = bg.copy()
    bg[..., 3] = 255
    figure = place(row["char"]["cutout"], (70, 40, 330, 450), nearest=nearest)
    obj_name = "lantern" if "lantern" in row["object"]["id"] else "plant"
    if row["front"]:
        obj = place(row["object"]["cutout"], (170, 270, 340, 480), nearest=nearest)
    else:
        obj = place(row["object"]["cutout"], (20, 130, 220, 430), nearest=nearest)
    shadow = cast_shadow(figure, nearest=nearest)
    layers = [{"name": "background", "rgba": bg, "role": "background"}]
    if not row["front"]:
        layers.append({"name": obj_name, "rgba": obj, "role": "element"})
    layers += [{"name": "cast_shadow", "rgba": shadow, "role": "shadow", "blend": "multiply"},
               {"name": "figure", "rgba": figure, "role": "figure"}]
    if row["front"]:
        layers.append({"name": obj_name, "rgba": obj, "role": "element"})
    cid = f"real_{style}_{row['variant']}"
    case = layer_scenes.compose_case(layers, SIZE, case_id=cid, subject="scene", style=style, background="scene",
                                     edge="matte", seed=row["variant"], profile="coarse",
                                     vars={"object": "front" if row["front"] else "behind"})
    return case


def build(root: Path, source_root: Path) -> Path:
    set_dir = root / SET
    if (set_dir / "cases").exists():
        shutil.rmtree(set_dir / "cases")
    set_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for plan in plan_cases(source_root):
        case = build_case(plan)
        man = layer_scenes.write_case(case, set_dir)
        inputs = [plan[k]["id"] for k in ("scene", "char", "object")]
        man.update({
            "style": plan["style"], "tags": ["real_cutout_composite", f"object_{case.vars['object']}"],
            "source": {"kind": "composite", "inputs": inputs, "builder": "eval/artpipe/blocks/layers/build_real.py"},
            "licence": "Composite of local validation cases: " + "; ".join(
                f"{plan[k]['id']} ({plan[k].get('licence')})" for k in ("scene", "char", "object")),
        })
        rows.append(man)
    doc = {"schema": "artpipe.block_cases/1", "set": SET, "blocks": ["layers", "layerfill", "layerise", "layerfind", "layeredge", "layershadow", "layerorder"],
           "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "builder": "eval/artpipe/blocks/layers/build_real.py", "cases": rows}
    path = set_dir / "manifest.json"
    path.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    return path


def main(argv=None):
    import harness

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, help="validation root to write to (default: the harness's)")
    ap.add_argument("--source", type=Path, help="validation root holding chars/, objects/ and scenes/")
    args = ap.parse_args(argv)
    root = args.root or harness.validation_root()
    source = args.source or root
    path = build(root, source)
    print(json.dumps({"ok": True, "manifest": str(path), "cases": len(json.loads(path.read_text())["cases"])}))


if __name__ == "__main__":
    main()
