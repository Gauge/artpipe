"""Write a layering examples folder for people to look at: per image the source, every layer on transparency,
the same layer with its completed (filled) pixels tinted, the recomposite, the PSD and the trimmed parts.

    "$PY" eval/artpipe/blocks/layerise/examples.py --out DIR [--profile coarse|rig] [--matte ENGINE]
        [--fill cpu,shared] IMAGE...

Images wider or taller than `--max-side` are resized first. `index.md` lists every layer with its role and
completed pixel count, and the recomposite error per image. With `--fill` (a comma list of
`layer_fill_model.ENGINES`) each engine refines the same CPU-filled stack: the first engine's result is the
example, and `fill_ab/` holds, per layer with redrawn pixels, the engines side by side left to right, each
over a grey checkerboard, the hidden pixels unmarked (`fill_ab/LAYER.png`) and tinted (`LAYER_tinted.png`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

TINT = (255, 0, 200)


def tinted(layer):
    import numpy as np

    out = layer.rgba.copy()
    if layer.completed is not None and layer.completed.any():
        m = layer.completed
        out[m, :3] = np.rint(out[m, :3] * 0.45 + np.array(TINT) * 0.55).astype(np.uint8)
    return out


def _checker(h, w, cell=16):
    import numpy as np

    yy, xx = np.mgrid[0:h, 0:w]
    v = np.where(((yy // cell) + (xx // cell)) % 2 == 0, 200, 150).astype(np.float64)
    return np.dstack([v, v, v])


def side_by_side(images, gap=8):
    """RGBA images of one size, flattened on a checkerboard and laid out left to right."""
    import numpy as np

    h, w = images[0].shape[:2]
    out = np.full((h, len(images) * w + gap * (len(images) - 1), 3), 255, np.uint8)
    bg = _checker(h, w)
    for i, im in enumerate(images):
        a = im[..., 3:4] / 255.0
        out[:, i * (w + gap):i * (w + gap) + w] = np.rint(im[..., :3] * a + bg * (1 - a)).astype(np.uint8)
    return out


def write_fill_ab(d, engines, stacks, reports):
    """Per layer that any engine redrew: the engines' versions side by side (plain and tinted)."""
    from PIL import Image

    (d / "fill_ab").mkdir(exist_ok=True)
    rows = []
    names = sorted({n for r in reports for n in r}, key=lambda n: [la.name for la in stacks[0].ordered()].index(n))
    for name in names:
        layers = [st.get(name) for st in stacks]
        Image.fromarray(side_by_side([la.rgba for la in layers])).save(d / "fill_ab" / f"{name}.png")
        Image.fromarray(side_by_side([tinted(la) for la in layers])).save(d / "fill_ab" / f"{name}_tinted.png")
        rows.append({"layer": name, **{e: r.get(name) for e, r in zip(engines, reports)}})
    return rows


def write_example(dest, name, src, layers, report):
    import numpy as np
    from PIL import Image

    d = Path(dest) / name
    if d.exists():
        shutil.rmtree(d)
    (d / "layers").mkdir(parents=True)
    (d / "completed").mkdir()
    Image.fromarray(src).save(d / "source.png")
    comp = layers.composite()
    Image.fromarray(comp).save(d / "recomposite.png")
    rows = []
    for i, layer in enumerate(layers.ordered()):
        stem = f"{i:02d}_{layer.name}"
        Image.fromarray(layer.rgba, "RGBA").save(d / "layers" / f"{stem}.png")
        Image.fromarray(tinted(layer), "RGBA").save(d / "completed" / f"{stem}.png")
        rows.append((stem, layer.role, layer.blend, int(layer.completed.sum()) if layer.completed is not None else 0))
    layers.export_psd(d / "layers.psd")
    layers.export_parts(d / "parts_export")
    s = src.astype(int)
    a = s[..., 3:4] / 255.0 if s.shape[2] == 4 else 1.0
    err = int(np.abs(comp[..., :3] * (comp[..., 3:4] / 255.0) - s[..., :3] * a).max())
    return {"name": name, "layers": rows, "recomposite_max": err, "restored_pixels": report.get("restored_pixels"),
            "fill": [r.get("method") for r in report.get("fill", {}).get("layers", [])]}


def main(argv=None):
    import numpy as np
    from PIL import Image
    import layer_build
    import layer_depth
    import layer_discover

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--profile", default="coarse")
    ap.add_argument("--max-side", type=int, default=1024)
    ap.add_argument("--title", default="Layering examples")
    ap.add_argument("--matte", help="matting engine for element edges (layer_matte.ENGINES)")
    ap.add_argument("--fill", default="cpu", help="comma list of fill engines (layer_fill_model.ENGINES)")
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("images", nargs="+", type=Path)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="layer-examples-") as tmp:
        paths, names = [], []
        for i, img in enumerate(args.images):
            with Image.open(img) as im:
                im = im.convert("RGBA")
                scale = min(1.0, args.max_side / max(im.size))
                if scale < 1.0:
                    im = im.resize((round(im.width * scale), round(im.height * scale)), Image.Resampling.LANCZOS)
                p = Path(tmp) / f"{i:02d}.png"
                im.save(p)
            paths.append(p)
            names.append(f"{i + 1:02d}_{img.parent.name if img.name in ('image.png', 'source.png', 'clean.png') else img.stem}")
        found = layer_discover.discover(paths, profile=args.profile, out_root=Path(tmp) / "seg", priority=1)
        depths = layer_depth.estimate(paths, priority=1)
        if args.matte:
            import layer_matte
            jobs = [(np.asarray(Image.open(p).convert("RGBA")), f["elements"]) for p, f in zip(paths, found)]
            layer_matte.refine(jobs, engine=args.matte, workdir=Path(tmp) / "matte", priority=1)
        import layer_fill_model
        engines = args.fill.split(",")
        built = []
        for p, name, f, depth in zip(paths, names, found, depths):
            src = np.asarray(Image.open(p).convert("RGBA"))
            layers, report = layer_build.build(src, f["elements"], profile=args.profile, depth=depth, name=name)
            built.append((name, src, layers, report))
        # Each engine refines its own copy of every CPU-filled stack, in one batched run per engine.
        refined = {}
        for engine in engines:
            jobs = [{"layers": layers.copy(), "source": src} for _, src, layers, _ in built]
            refined[engine] = layer_fill_model.refine(jobs, engine=engine, seed=args.seed)
        summary = []
        for k, (name, src, layers, report) in enumerate(built):
            first = refined[engines[0]][k]
            s_ = write_example(args.out, name, src, first["layers"], report)
            s_["fill_engine"] = engines[0]
            if len(engines) > 1:
                s_["fill_ab"] = write_fill_ab(args.out / name, engines, [refined[e][k]["layers"] for e in engines],
                                              [refined[e][k]["report"] for e in engines])
                s_["fill_ab_order"] = engines
            summary.append(s_)
    lines = [f"# {args.title}", "", "Per image: `source.png`, `layers/` (each layer on transparency, back to front),",
             "`completed/` (the same layers with filled hidden pixels tinted magenta), `recomposite.png`,",
             "`layers.psd` and `parts_export/` (trimmed parts with `parts.json`).", ""]
    for s in summary:
        lines += [f"## {s['name']}", "", f"Recomposite max error {s['recomposite_max']} (0-255); "
                  f"pixels restored to the source colour: {s['restored_pixels']}.", "",
                  "| Layer | Role | Blend | Completed px |", "|---|---|---|---|"]
        lines += [f"| {a} | {b} | {c} | {d} |" for a, b, c, d in s["layers"]] + [""]
        if s.get("fill_ab"):
            lines += [f"Fill A/B in `fill_ab/`, left to right: {', '.join(s['fill_ab_order'])}. Pixels each engine "
                      "redrew (fully hidden only):", "", "| Layer | " + " | ".join(s["fill_ab_order"]) + " |",
                      "|---|" + "---|" * len(s["fill_ab_order"])]
            for r in s["fill_ab"]:
                lines.append(f"| {r['layer']} | " + " | ".join(
                    str((r.get(e) or {}).get("pixels", (r.get(e) or {}).get("error", "-"))) for e in s["fill_ab_order"]) + " |")
            lines.append("")
    (args.out / "index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"ok": True, "out": str(args.out), "images": len(summary)}))


if __name__ == "__main__":
    main()
