"""Runtime execution for the CPU compose building block."""

import json
from pathlib import Path
import shutil

import compose


def _bind_indexed_refs(layers, images, masks):
    bound = []
    for entry in layers:
        if isinstance(entry, str):
            bound.append({"image": entry})
            continue
        row = dict(entry)
        img_ref = row.get("image", row.pop("input", None))
        if type(img_ref) is int:
            img_ref = images[img_ref]
        row["image"] = img_ref
        for mkey in ("mask", "protect"):
            if mkey in row and type(row[mkey]) is int:
                row[mkey] = masks[row[mkey]]
        bound.append(row)
    return bound


def run(step, dest, resolve, render):
    del render
    dest = Path(dest)
    bits_opt = step.get("bits", "auto")
    bits = "auto" if bits_opt == "auto" else int(bits_opt)
    exif = step.get("exif", "apply")

    images = step.get("images") or []
    masks = step.get("masks") or []

    layers = step.get("layers")
    local_resolve = resolve

    src = Path(resolve(step["input"])) if step.get("input") is not None else None
    if step.get("unpack") and (src is None or src.suffix.lower() != ".ora"):
        raise ValueError("unpack requires input pointing to an .ora file")
    if src is not None:
        if src.suffix.lower() == ".ora":
            if step.get("unpack") and layers is None and not step.get("resplit"):
                compose.unpack_ora(src, dest)
                shutil.copyfile(src, dest / "layers.ora")
                return dest / "composite.png"
            # Unpack to a scratch subfolder or dest/layers if unpack=True, then re-compose/re-split with any overrides.
            unpack_dir = dest if step.get("unpack") else (dest / "_ora_src")
            unpack_dir.mkdir(parents=True, exist_ok=True)
            compose.unpack_ora(src, unpack_dir)
            doc = json.loads((unpack_dir / "layout.json").read_text(encoding="utf-8"))
            if layers is None:
                layers = [
                    {k: v for k, v in row.items() if k in compose.LAYER_KEYS}
                    for row in doc["layers"]
                ]

                def _ora_resolve(p):
                    pp = Path(p)
                    if not pp.is_absolute() and (unpack_dir / pp).exists():
                        return unpack_dir / pp
                    return resolve(p)

                local_resolve = _ora_resolve
            size = step.get("size") or doc.get("size")
            space = step.get("space") if "space" in step else doc.get("space", "srgb")
            alpha = step.get("alpha") if "alpha" in step else doc.get("alpha", "straight")
            background = step.get("background") if "background" in step and step["background"] != "transparent" else doc.get("background", "transparent")
        elif src.suffix.lower() == ".json":
            doc = json.loads(src.read_text(encoding="utf-8-sig"))
            if layers is None:
                layers = [
                    {k: v for k, v in row.items() if k in compose.LAYER_KEYS}
                    for row in doc["layers"]
                ]

                def _json_resolve(p):
                    pp = Path(p)
                    if not pp.is_absolute():
                        cand = (src.parent / pp).resolve()
                        if not cand.is_relative_to(src.parent.resolve()):
                            raise ValueError("layer path outside layout folder")
                        if cand.exists():
                            return cand
                    return resolve(p)

                local_resolve = _json_resolve
            size = step.get("size") or doc.get("size")
            space = step.get("space", doc.get("space", "srgb"))
            alpha = step.get("alpha", doc.get("alpha", "straight"))
            background = step.get("background") if step.get("background", "transparent") != "transparent" else doc.get("background", "transparent")
        else:
            raise ValueError("compose input expects an .ora archive or layout.json")
    else:
        size = step.get("size")
        space = step.get("space", "srgb")
        alpha = step.get("alpha", "straight")
        background = step.get("background", "transparent")

    bound_layers = _bind_indexed_refs(layers, images, masks)
    base_ref = resolve(step["base"]) if "base" in step and step["base"] is not None else None
    prot_ref = resolve(step["protect"]) if "protect" in step and step["protect"] is not None else None

    comp_path, _, _ = compose.write_composition(
        dest,
        bound_layers,
        name=step.get("id", "Artwork"),
        size=size,
        base=base_ref,
        background=background,
        protect=prot_ref,
        space=space,
        alpha=alpha,
        output_alpha=step.get("output_alpha", "straight"),
        bits=bits,
        keep_base_alpha=step.get("keep_base_alpha", False),
        keep_palette=step.get("keep_palette", False),
        write_ora=True,
        resplit=step.get("resplit", False),
        resolve=local_resolve,
        exif=exif,
    )
    if (dest / "_ora_src").exists():
        shutil.rmtree(dest / "_ora_src", ignore_errors=True)
    return comp_path


def measure(step, path):
    del step
    doc = json.loads((Path(path).parent / "layout.json").read_text(encoding="utf-8"))
    return {
        "protected_unchanged": int(doc.get("protected_changed", 0)) == 0,
    }
