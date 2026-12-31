"""Build the `layer_oov` answer-key set: subjects outside the discovery vocabulary over real scenes.

Each case puts one original generated subject cutout whose kind the layerfind vocabulary has no word for
(a sunflower, a teapot, a snail, a guitar) over a style-matched scene from `scenes/`. The answer key is
two layers, the complete scene and the subject, so a decomposer that finds nothing returns one background
layer and fails. Subjects come from Artpipe `prop` runs (FLUX.2 klein 4B, Apache-2.0 weights).

A subject's KIND is `element` (default), `animal` (a figure that is not a person: its parts must not get human
names; tag `animal`) or `held` (a prop drawn in front of a style-matched figure from `chars/`, as a sword in a hand;
the answer key then has the figure too) or `wrap` (a band textured from the cutout circles a style-matched figure:
its far arc behind the figure, its near arc in front; the key keeps the arcs as two layers `NAME_back` and
`NAME_front` with `extra.stratum_of` NAME, the strata of one element).

    "$PY" eval/artpipe/blocks/layers/build_oov.py --subject NAME=STYLE=CUTOUT.png[=KIND[=RUN]] [...] --run RUN_ID
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import build_real  # noqa: E402
import layer_scenes  # noqa: E402

SET = "layer_oov"
BOX = (96, 70, 416, 492)      # the subject is the picture's main thing
HELD_BOX = (230, 150, 360, 470)   # a prop in front of the figure's side, as if held
KINDS = ("element", "animal", "held", "wrap")
FIG_BOX = (70, 40, 330, 450)    # the figure for held and wrap subjects


def _chars(source_root):
    """One character cutout per style from `chars/` (first by id)."""
    import harness

    out = {}
    for c in sorted(harness.load_cases(source_root, sets={"chars"}), key=lambda c: c["id"]):
        if build_real.usable(c) and c.get("cutout") and Path(c["cutout"]).is_file():
            out.setdefault(c["style"], c)
    return out
LICENCE = "Generated with FLUX.2 klein 4B (apache-2.0 weights; outputs usable commercially)"


def wrap_band(cutout, fig_alpha, thick=22.0):
    """(back, front) RGBA arcs of an elliptical band around the figure's middle, textured from the cutout.

    The ellipse is centred on the figure at 55% of its height, 1.5x its width at that row and a fifth as tall;
    the arc above the centre line is the far side (behind), the one below it the near side (in front)."""
    w, h = build_real.SIZE
    ys, xs = np.nonzero(fig_alpha > 127)
    cy = ys.min() + 0.55 * (ys.max() - ys.min())
    row = xs[np.abs(ys - round(cy)) <= 2]
    cx, half = (row.min() + row.max()) / 2.0, max(30.0, (row.max() - row.min()) / 2.0)
    rx, ry = 1.5 * half, 0.4 * half
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    nx, ny = (xx - cx) / rx, (yy - cy) / ry
    r = np.sqrt(nx ** 2 + ny ** 2) + 1e-9
    grad = np.sqrt((nx / rx) ** 2 + (ny / ry) ** 2) / r
    dist = (r - 1.0) / np.maximum(grad, 1e-9)                  # signed px from the centre line
    alpha = np.clip(thick / 2.0 - np.abs(dist) + 0.5, 0, 1)
    with Image.open(cutout) as im:
        src = np.asarray(im.convert("RGBA")).astype(np.float64)
    ys2, xs2 = np.nonzero(src[..., 3] >= 128)
    src = src[ys2.min():ys2.max() + 1, xs2.min():xs2.max() + 1]
    solid = src[..., 3] >= 128
    src[~solid, :3] = src[solid, :3].mean(0)                   # no transparent holes in the texture
    u = (np.arctan2(ny, nx) / (2 * np.pi)) % 1.0               # along the band, wrapped twice over the texture
    v = np.clip(dist / thick + 0.5, 0, 1)                      # across the band
    ty = np.clip((v * (src.shape[0] - 1)).astype(int), 0, src.shape[0] - 1)
    tx = np.clip(((u * 2 % 1.0) * (src.shape[1] - 1)).astype(int), 0, src.shape[1] - 1)
    rgb = src[ty, tx, :3]
    shade = 0.75 + 0.25 * np.cos(np.clip(dist / (thick / 2.0), -1, 1) * np.pi / 2)   # a round body
    rgb = np.clip(rgb * shade[..., None], 0, 255)
    out = []
    for keep in (yy < cy, yy >= cy):
        rgba = np.zeros((h, w, 4), np.uint8)
        a = np.where(keep, alpha, 0.0)
        rgba[..., :3] = np.where(a[..., None] > 0, np.rint(rgb), 0).astype(np.uint8)
        rgba[..., 3] = np.rint(a * 255).astype(np.uint8)
        out.append(rgba)
    return out[0], out[1]


def build(root: Path, source_root: Path, subjects, run_id) -> Path:
    set_dir = root / SET
    missing = [str(p) for _, style, cutout, _, _ in subjects
               for p in (source_root / "scenes" / "cases" / f"{style}_clearing" / "image.png", Path(cutout))
               if not p.is_file()]
    if missing:   # check every input before clearing the old cases
        raise SystemExit(f"missing inputs: {missing}")
    if (set_dir / "cases").exists():
        shutil.rmtree(set_dir / "cases")
    set_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    chars = _chars(source_root)
    for name, style, cutout, kind, run in subjects:
        scene = source_root / "scenes" / "cases" / f"{style}_clearing" / "image.png"
        with Image.open(scene) as im:
            bg = np.asarray(im.convert("RGBA").resize(build_real.SIZE, Image.Resampling.LANCZOS)).copy()
        bg[..., 3] = 255
        layers = [{"name": "background", "rgba": bg, "role": "background"}]
        inputs = [f"scenes/{style}_clearing", f"{run or run_id}:{cutout.parent.name}"]
        if kind in ("held", "wrap"):
            char = chars[style]
            fig = build_real.place(char["cutout"], FIG_BOX)
            inputs.insert(1, f"chars/{Path(char['id']).name}")
        if kind == "held":
            layers.append({"name": "figure", "rgba": fig, "role": "figure"})
            layers.append({"name": name, "rgba": build_real.place(cutout, HELD_BOX), "role": "element"})
        elif kind == "wrap":
            back, front = wrap_band(cutout, fig[..., 3])
            layers.append({"name": f"{name}_back", "rgba": back, "role": "element",
                           "extra": {"stratum_of": name}})
            layers.append({"name": "figure", "rgba": fig, "role": "figure"})
            layers.append({"name": f"{name}_front", "rgba": front, "role": "element",
                           "extra": {"stratum_of": name}})
        else:
            layers.append({"name": name, "rgba": build_real.place(cutout, BOX),
                           "role": "figure" if kind == "animal" else "element"})
        case = layer_scenes.compose_case(layers, build_real.SIZE, case_id=f"oov_{name}", subject="scene", style=style,
                                         background="scene", edge="matte", seed=0, profile="coarse",
                                         vars={"object": name})
        man = layer_scenes.write_case(case, set_dir)
        tags = ["real_cutout_composite", "out_of_vocabulary", f"object_{name}"] + ([kind] if kind != "element" else [])
        man.update({"style": style, "tags": tags,
                    "source": {"kind": "composite", "inputs": inputs,
                               "builder": "eval/artpipe/blocks/layers/build_oov.py"},
                    "licence": f"Composite of scenes/{style}_clearing and a generated subject ({LICENCE})"})
        rows.append(man)
    doc = {"schema": "artpipe.block_cases/1", "set": SET, "blocks": ["layers", "layerfill", "layerise", "layerfind", "layeredge", "layershadow", "layerorder"],
           "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "builder": "eval/artpipe/blocks/layers/build_oov.py", "cases": rows}
    path = set_dir / "manifest.json"
    path.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    return path


def main(argv=None):
    import harness

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, help="validation root to write to (default: the harness's)")
    ap.add_argument("--source", type=Path, help="validation root holding scenes/ (default: --root)")
    ap.add_argument("--subject", action="append", required=True, help="NAME=STYLE=CUTOUT.png[=KIND[=RUN]]")
    ap.add_argument("--run", required=True, help="Artpipe run that generated the subjects (provenance)")
    args = ap.parse_args(argv)
    root = args.root or harness.validation_root()
    subjects = []
    for spec in args.subject:
        n, st, p, *rest = spec.split("=")
        kind = rest[0] if rest else "element"
        if kind not in KINDS:
            ap.error(f"KIND must be one of {KINDS}")
        subjects.append((n, st, Path(p), kind, rest[1] if len(rest) > 1 else None))
    path = build(root, args.source or root, subjects, args.run)
    print(json.dumps({"ok": True, "manifest": str(path), "cases": len(json.loads(path.read_text())["cases"])}))


if __name__ == "__main__":
    main()
