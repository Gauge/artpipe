"""Flat-lit layered export (`artpipe.flatlit/1`): write, read and check one folder per image.

`write(dest, source, split, layers=None, meta=None)` takes a `light_split.Split` (and the LayerSet it came
from) and writes:

- `source.png`, and `composite.png`: the recomposite of the baked flat-lit stack below (each layer's
  albedo x shading + highlight in stored sRGB values, composited with its alpha once);
- `layerset.json` with `layers/` and `masks/` (the lit layer stack, `LayerSet.save`), and `parts.json` with
  `parts/` (`LayerSet.export_parts`);
- per layer NAME, full canvas, straight alpha: `NAME.albedo.png`, `NAME.shading.png` (Multiply),
  `NAME.highlight.png` (Add), `NAME.normal.png` (OpenGL tangent space, linear data, RGB = n * 0.5 + 0.5),
  `NAME.depth.png` (16-bit grey, larger = nearer, linear data, 0 outside the mask), `NAME.mask.png`
  (alpha coverage) and `NAME.residual.png` (shading minus the fitted light model's shading, signed, stored
  as 128 + 127 * value; not part of the stack);
- `shadows/NAME.png`: cast shadows as Multiply layers, each with its caster in `flatlit.json`;
- `layers.psd` (`psd_layout`): "baked" (default) gives per layer a folder holding one visible Normal leaf
  NAME = albedo x shading + highlight (stored sRGB, clamped, alpha applied once) and the three passes as
  hidden leaves; "passes" shows albedo (Normal), shading (Multiply) and highlight (Linear Dodge) live.
  Paint tools and rigs blend live passes in pass-through folders against the backdrop at half-transparent
  pixels, and Inochi Creator draws Linear Dodge as Screen, so only the baked leaf matches `composite.png`
  everywhere. Shadows are visible Multiply layers at their place in the stack in both;
- `flatlit.json`: schema, canvas, conventions, the layer list in draw order with these files, the shadows,
  the estimated key light and ambient, the engine and its licence facts, and the recomposite error.

`check(folder)` reloads a folder and returns problems (missing files, sizes, recomposite error over the
limits). Relighting a layer: `albedo x shading(normal, depth, light) + highlight`
(`light_split.relight`); the source look is `albedo x shading + highlight`.
"""

from __future__ import annotations

import json
from pathlib import Path

from paths import entry_name

SCHEMA = "artpipe.flatlit/1"
PSD_LAYOUTS = ("baked", "passes")
MAPS = ("albedo", "shading", "highlight", "normal", "depth", "mask", "residual")
RECOMPOSITE_LIMITS = {"mean": 1.0, "p99_interior": 3.0}   # 0..255, against the source
CONVENTIONS = {
    "canvas": "top-left origin, y down, pixels",
    "colour": "sRGB, straight alpha, 8 bits unless noted",
    "blend_space": "stored sRGB values (as PSD tools and 2D rigs blend): albedo x shading + highlight",
    "albedo": "flat colour with lighting removed; hidden pixels filled; the layer's colour where it is most lit",
    "shading": "Multiply factor in stored sRGB values; srgb_to_linear(shading) is the linear shading factor "
               "(Multiply is near gamma invariant); diffuse shading and ambient occlusion of the source",
    "highlight": "Add in stored sRGB values (speculars, rim light, glow)",
    "normal": "tangent space, OpenGL convention: x right, y up, z toward the viewer; RGB = n * 0.5 + 0.5; linear data",
    "depth": "16-bit grey, 0..65535 = 0..1 relative depth, larger = nearer; linear data; 0 outside the mask",
    "mask": "alpha coverage, 8-bit grey",
    "residual": "signed shading residual (shading minus the light model's shading, stored values), "
                "encoded 128 + 127 * value per channel; not part of the stack",
    "shadows": "Multiply layers in stored sRGB values with straight alpha",
    "light": "view space: x right, y up, z toward the viewer; Lambert plus ambient in linear light",
}


def _png(arr, path, mode=None):
    from PIL import Image

    Image.fromarray(arr, mode).save(path, compress_level=6) if mode else Image.fromarray(arr).save(path, compress_level=6)


def _rgba(rgb, alpha):
    import numpy as np

    out = np.zeros(rgb.shape[:2] + (4,), np.uint8)
    out[..., :3] = rgb
    out[..., 3] = alpha
    return out


def stack(split, name="flatlit", layout="baked"):
    """The flat-lit LayerSet: per layer a folder (its group path, then NAME) with NAME.albedo (Normal),
    NAME.shading (Multiply) and NAME.highlight (Add); shadows as Multiply layers at their z. layout "baked"
    hides the three passes and adds a visible Normal leaf NAME (albedo x shading + highlight) above them."""
    import layerset
    import light_split

    if layout not in PSD_LAYOUTS:
        raise ValueError(f"psd layout must be one of {PSD_LAYOUTS}")
    baked = layout == "baked"
    out = layerset.LayerSet(split.width, split.height, source={"name": name, "kind": "flatlit"})
    rows = [("layer", ls.z, ls) for ls in split.layers] + [("shadow", sh["z"], sh) for sh in split.shadows]
    rows.sort(key=lambda r: r[1])
    z = 0.0
    for kind, _, item in rows:
        if kind == "shadow":
            out.add(item["name"], item["rgba"], blend="multiply", role="shadow", z=z,
                    opacity=item.get("opacity", 1.0), source={"step": "light_split", "caster": item.get("caster")})
            z += 1.0
            continue
        group = tuple(item.group) + (item.name,)
        for suffix, rgb, blend in (("albedo", item.albedo, "normal"), ("shading", item.shading, "multiply"),
                                   ("highlight", item.highlight, "add")):
            out.add(f"{item.name}.{suffix}", _rgba(rgb, item.alpha), group=group, blend=blend, z=z,
                    visible=not baked, role=item.role if suffix == "albedo" and not baked else "effect",
                    source={"step": "light_split"})
            z += 1.0
        if baked:
            lit = light_split.recompose(item.albedo, item.shading, item.highlight)
            out.add(item.name, _rgba(lit, item.alpha), group=group, blend="normal", z=z, role=item.role,
                    source={"step": "light_split", "baked": "albedo x shading + highlight"})
            z += 1.0
    return out


def recomposite_error(composite, source, layers_alpha=None):
    """Mean, p99, max and interior p99 of |composite - source| (premultiplied, 0..255).
    Interior = pixels where every layer's alpha is 0 or 255."""
    import numpy as np

    c = composite.astype(np.float64)
    s = np.asarray(source).astype(np.float64)
    ca = c[..., 3:4] / 255.0 if c.shape[2] == 4 else 1.0
    sa = s[..., 3:4] / 255.0 if s.shape[2] == 4 else 1.0
    err = np.abs(c[..., :3] * ca - s[..., :3] * sa).max(-1)
    interior = np.ones(err.shape, bool)
    for a in layers_alpha or []:
        interior &= (a == 0) | (a == 255)
    ie = err[interior] if interior.any() else err.ravel()
    return {"mean": round(float(err.mean()), 4), "p99": round(float(np.percentile(err, 99)), 3),
            "max": round(float(err.max()), 3), "p99_interior": round(float(np.percentile(ie, 99)), 3),
            "interior_share": round(float(interior.mean()), 4)}


def write(dest, source, split, layers=None, meta=None, *, psd=True, psd_layout="baked"):
    import numpy as np
    import layerset as layerset_mod

    for layer in split.layers:
        entry_name(layer.name, "flatlit layer")
    for shadow in split.shadows:
        entry_name(shadow["name"], "flatlit shadow")
    for name in (getattr(split, "extras", None) or {}).get("glow_masks", {}):
        entry_name(name, "flatlit glow")
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    src = np.asarray(source)
    _png(src, dest / "source.png")
    if layers is not None:
        layers.save(dest, composite=False)
        layers.export_parts(dest)
    flat = stack(split, layout=psd_layout)
    comp = (flat if psd_layout == "baked" else stack(split)).composite()
    _png(comp, dest / "composite.png", "RGBA")
    if psd:
        flat.export_psd(dest / "layers.psd")
    (dest / "shadows").mkdir(exist_ok=True)
    rows = []
    for i, ls in enumerate(split.layers):
        files = {m: f"{ls.name}.{m}.png" for m in MAPS}
        _png(_rgba(ls.albedo, ls.alpha), dest / files["albedo"], "RGBA")
        _png(_rgba(ls.shading, ls.alpha), dest / files["shading"], "RGBA")
        _png(_rgba(ls.highlight, ls.alpha), dest / files["highlight"], "RGBA")
        nrm = np.clip(np.rint((ls.normal * 0.5 + 0.5) * 255), 0, 255).astype(np.uint8)
        _png(_rgba(nrm, ls.alpha), dest / files["normal"], "RGBA")
        dep = np.clip(np.rint(np.asarray(ls.depth) * 65535), 0, 65535).astype(np.uint16)
        from PIL import Image

        Image.fromarray(dep).save(dest / files["depth"])
        _png(ls.alpha, dest / files["mask"], "L")
        res = np.clip(np.rint(128 + 127 * np.asarray(ls.residual)), 0, 255).astype(np.uint8)
        _png(_rgba(res, ls.alpha), dest / files["residual"], "RGBA")
        m = ls.alpha > 0
        rows.append({"name": ls.name, "draw_order": i, "z": ls.z, "group": list(ls.group), "role": ls.role,
                     "files": files, "blend": {"albedo": "normal", "shading": "multiply", "highlight": "add"},
                     "pixels": int(m.sum()),
                     "highlight_pixels": int((ls.highlight.max(-1) > 2).sum()),
                     "materials": ls.stats.get("groups", []),
                     "residual_mean_abs": ls.stats.get("residual_mean_abs"),
                     "norm_gain": ls.stats.get("norm_gain")})
    for name, glow in (getattr(split, "extras", None) or {}).get("glow_masks", {}).items():
        (dest / "glow").mkdir(exist_ok=True)
        _png(np.clip(np.rint(np.asarray(glow, dtype=np.float64) * 255), 0, 255).astype(np.uint8), dest / f"glow/{name}.png", "L")
    shadow_rows = []
    for sh in split.shadows:
        rel = f"shadows/{sh['name']}.png"
        _png(sh["rgba"], dest / rel, "RGBA")
        shadow_rows.append({"name": sh["name"], "file": rel, "blend": "multiply", "caster": sh.get("caster"),
                            "z": sh["z"], "opacity": sh.get("opacity", 1.0)})
    err = recomposite_error(comp, src, [ls.alpha for ls in split.layers])
    doc = {"schema": SCHEMA, "canvas": {"width": split.width, "height": split.height},
           "conventions": CONVENTIONS, "draw_order": "back to front",
           "files": {"source": "source.png", "composite": "composite.png", "psd": "layers.psd" if psd else None,
                     "layerset": "layerset.json" if layers is not None else None,
                     "parts": "parts.json" if layers is not None else None},
           "psd_layout": psd_layout if psd else None, "layers": rows, "shadows": shadow_rows, "light": split.light,
           "engine": split.report, "recomposite": err, "meta": meta or {},
           "relight": "albedo x shading(normal, depth, light) + highlight; source look = albedo x shading + highlight"}
    path = dest / "flatlit.json"
    path.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    return path


def load_maps(folder, name):
    """Read one layer's maps from a flatlit folder: dict of arrays (albedo/shading/highlight RGB uint8,
    alpha uint8, normal float unit, depth float 0..1, residual float signed)."""
    import numpy as np
    from PIL import Image

    folder = Path(folder)
    doc = json.loads((folder / "flatlit.json").read_text(encoding="utf-8-sig"))
    row = next(r for r in doc["layers"] if r["name"] == name)
    out = {}
    for m, rel in row["files"].items():
        with Image.open(folder / rel) as im:
            arr = np.asarray(im)
        if m in ("albedo", "shading", "highlight"):
            out[m] = arr[..., :3]
            out["alpha"] = arr[..., 3]
        elif m == "normal":
            n = arr[..., :3].astype(np.float64) / 255.0 * 2 - 1
            out[m] = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
        elif m == "depth":
            out[m] = arr.astype(np.float64) / 65535.0
        elif m == "residual":
            out[m] = (arr[..., :3].astype(np.float64) - 128) / 127.0
        else:
            out[m] = arr
    return out


def check(folder):
    """Problems with a flatlit folder (empty list when it is complete and recomposites within limits)."""
    import numpy as np
    from PIL import Image

    folder = Path(folder)
    problems = []
    path = folder / "flatlit.json"
    if not path.is_file():
        return ["flatlit.json missing"]
    doc = json.loads(path.read_text(encoding="utf-8-sig"))
    if doc.get("schema") != SCHEMA:
        problems.append(f"schema is {doc.get('schema')!r}")
    w, h = doc["canvas"]["width"], doc["canvas"]["height"]
    for rel in ("source.png", "composite.png"):
        if not (folder / rel).is_file():
            problems.append(f"{rel} missing")
    for rel in (doc["files"].get("psd"), doc["files"].get("layerset"), doc["files"].get("parts")):
        if rel and not (folder / rel).is_file():
            problems.append(f"{rel} missing")
    for row in doc["layers"]:
        for m in MAPS:
            rel = row["files"].get(m)
            if not rel or not (folder / rel).is_file():
                problems.append(f"{row['name']}: {m} missing")
                continue
            with Image.open(folder / rel) as im:
                if im.size != (w, h):
                    problems.append(f"{rel}: size {im.size} != {(w, h)}")
                if m == "depth" and im.mode not in ("I;16", "I;16B", "I"):
                    problems.append(f"{rel}: depth mode {im.mode} is not 16-bit")
    for row in doc["shadows"]:
        if not (folder / row["file"]).is_file():
            problems.append(f"{row['file']} missing")
    if not problems:
        with Image.open(folder / "source.png") as im:
            src = np.asarray(im.convert("RGBA"))
        with Image.open(folder / "composite.png") as im:
            comp = np.asarray(im.convert("RGBA"))
        alphas = []
        for row in doc["layers"]:
            with Image.open(folder / row["files"]["mask"]) as im:
                alphas.append(np.asarray(im))
        err = recomposite_error(comp, src, alphas)
        for key, limit in RECOMPOSITE_LIMITS.items():
            if err[key] > limit:
                problems.append(f"recomposite {key} {err[key]} > {limit}")
    return problems
