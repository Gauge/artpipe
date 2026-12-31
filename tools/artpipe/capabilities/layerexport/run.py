"""Runtime for `layerexport`: PNG stack, PSD, ORA (with sibling `tree.json` and `masks/`), trimmed parts and import verify."""

from __future__ import annotations

import json
from pathlib import Path

FORMATS = ("png", "psd", "ora", "parts")


def _write_json(path: Path, doc: dict):
    path.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")


def _write_masks(layers, dest: Path):
    """Write `masks/` (visible, completed and made masks) beside PSD/ORA exports."""
    import numpy as np
    from PIL import Image

    (dest / "masks").mkdir(parents=True, exist_ok=True)
    vis = layers.visible_masks()
    for i, layer in enumerate(layers.ordered()):
        stem = f"{i:03d}_{layer.name}"
        Image.fromarray(np.rint(vis[layer.name] * 255).astype(np.uint8), "L").save(dest / f"masks/{stem}.visible.png")
        comp = layer.completed if layer.completed is not None else (layer.made > 0 if layer.made is not None else None)
        if comp is not None:
            Image.fromarray(comp.astype(np.uint8) * 255, "L").save(dest / f"masks/{stem}.completed.png")
        if layer.made is not None:
            Image.fromarray(layer.made).save(dest / f"masks/{stem}.made.png")        # 8 or 16 bits, as the set holds it


def _live2d_baked(layers) -> list[dict]:
    """Report anything that had to be noted or baked for Live2D PSD import rules."""
    import layerset

    notes = []
    if layers.space != "srgb":
        notes.append({"rule": "space", "detail": f"canvas space is {layers.space!r}; Live2D expects 8-bit sRGB"})
    for layer in layers.ordered():
        if layer.blend not in layerset.RIG_BLENDS:
            notes.append({"layer": layer.name, "rule": "blend",
                          "detail": f"{layer.blend} is not normal, multiply or add; Live2D imports it as normal"})
    return notes


def export(layers, dest, *, formats=FORMATS, pad: int = 2, verify: bool = False, pivots=None) -> dict:
    """Write requested formats plus sibling `tree.json` and `masks/` beside PSD/ORA when the stack carries them."""
    import layerset

    dest = Path(dest)
    if isinstance(pivots, dict) and isinstance(pivots.get("subjects"), list) and "pivots" not in pivots:
        import keypoints

        mapped = keypoints.layer_pivots(layers, pivots)
        matched = {k: v for k, v in mapped.items() if v.get("confidence") is not None}
        given, skipped = layerset.supplied_pivots({"pivots": matched})
    else:
        given, skipped = layerset.supplied_pivots(pivots) if pivots is not None else ({}, [])
    dest.mkdir(parents=True, exist_ok=True)
    files, left_out = {}, {}
    if "png" in formats:
        files["layerset"] = layers.save(dest).name
    rest_layers = layers.one_rest_layer() if "psd" in formats and "ora" in formats else None
    if "psd" in formats:
        files["psd"] = layers.export_psd(dest / "layers.psd", rest_layers=rest_layers).name
    if "ora" in formats:
        import tempfile

        target = dest / "layers.ora"
        with tempfile.TemporaryDirectory(dir=dest) as folder:
            Path(layers.export_ora(folder, rest_layers=rest_layers)).replace(target)
        files["ora"] = target.name
    if "parts" in formats:
        layers.export_parts(dest / "parts_export", pad=pad, pivots=given)
        files["parts"] = "parts_export/parts.json"
    rigs = {"spine", "dragonbones"} & set(formats)
    sidecar = "psd" in formats and bool((layers.tree or {}).get("bend_groups"))
    if rigs or sidecar:
        from capabilities.layerexport import rig

        parts_path = dest / "parts_export/parts.json"
        if "parts" not in formats:
            layers.export_parts(parts_path.parent, pad=pad, pivots=given)
        paths, left_out = rig.write(layers.tree, dest, parts_path, formats)
        files.update(paths)
        files["parts"] = "parts_export/parts.json"

    has_rich = layers.tree is not None or any(la.made is not None for la in layers.layers)
    if {"psd", "ora"} & files.keys():
        if layers.tree is not None and not (dest / "tree.json").is_file():
            import layer_tree

            layer_tree.save(layers.tree, dest)
        if layers.tree is not None:
            files["tree"] = "tree.json"
        if has_rich:
            if "png" not in formats:
                _write_masks(layers, dest)
            files["masks"] = "masks"

    doc = {"schema": "artpipe.layerexport/1", "files": files, "layers": len(layers.layers),
           "lint": layers.lint(), "validate": layers.validate()}
    if pieces := (layers.source or {}).get("unassigned"):
        doc["unassigned_pieces"] = pieces       # a PSD has no other place for them
    if rigs:
        doc["left_out"] = left_out
    if "psd" in files or "ora" in files:
        baked = []
        if "psd" in files:
            baked.extend(_live2d_baked(layers))
        if "ora" in files:
            baked.extend(layerset.ora_baked(layers))
        if baked or has_rich:
            doc["baked"] = baked
    import layer_fields

    states = {name: got["checks"] for name, got in layer_fields.inventory(layers).items() if got.get("checks")}
    if states:
        doc["builder_checks"] = states
    field_notes = layer_fields.export_notes(layers, formats)
    if field_notes:
        doc["fields_in_sidecar_only"] = field_notes
        if "png" not in formats and "parts" not in files:
            files["parts"] = str(layers.export_parts(dest / "parts_export", pad=pad, pivots=given).relative_to(dest))
    if pivots is not None:
        names = layers.names()
        doc["pivots"] = {"used": sorted(set(given) & names), "unknown": sorted(set(given) - names),
                         "skipped": sorted(map(str, skipped))}
    if verify and {"psd", "ora"} & files.keys():
        import layer_import

        checks = {}
        for key in ("psd", "ora"):
            if key in files:
                checks[key] = layer_import.verify(dest / files[key], layers, workdir=dest / "import_check")
        doc["import"] = checks
        _write_json(dest / "import.json", checks)
    _write_json(dest / "export.json", doc)
    return doc


def run(step, dest, resolve, render):
    import layerset

    layers = layerset.load(resolve(step["layerset"]))
    pivots = json.loads(Path(resolve(step["pivots"])).read_text(encoding="utf-8-sig")) if step.get("pivots") else None
    export(layers, dest, formats=step.get("formats") or FORMATS, pad=step.get("pad", 2),
           verify=step.get("verify", False), pivots=pivots)
    return dest / "export.json"
