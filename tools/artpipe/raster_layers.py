"""OpenRaster groups, SVG blend operations and reversible layer-local masks.

Kept as the OpenRaster (.ora) public interface over tools/artpipe/compose.py.
"""

from pathlib import Path

from PIL import Image

import compose as _compose
import transform as _transform

OPS = dict(_compose.ORA_OPS)
EXT = _compose.EXT


def masked(raw, mask):
    """Apply an 8-bit L mask to an RGBA PIL Image's alpha channel."""
    if raw.size != mask.size:
        raise ValueError("Layer mask must match its raster")
    r = _compose._raster_to_rgba(_transform.from_pil(raw, exif="ignore"), 8)
    m = _transform.from_pil(mask.convert("L"), exif="ignore")
    return _transform.to_pil(_compose.masked_raster(r, m))


def compose(canvas, img, x, y, mode, opacity):
    """Composite PIL RGBA `img` onto PIL RGBA `canvas` in place at (x, y) using W3C blend `mode`."""
    if not 0 <= opacity <= 1:
        raise ValueError("Layer opacity must be in 0..1")
    blend = _compose.canonical_blend(mode)
    out_r, _, _ = _compose.compose_layers(
        [{"image": img, "x": int(x), "y": int(y), "blend": blend, "opacity": float(opacity)}],
        size=canvas.size,
        base=canvas,
        space="srgb",
        alpha="straight",
        exif="ignore",
    )
    updated = _transform.to_pil(out_r)
    canvas.paste(updated, (0, 0))
    return canvas


def unpack(source, dest):
    """Unpack an OpenRaster .ora file into dest/{layers/, layout.json, composite.png, roundtrip.json}."""
    return _compose.unpack_ora(Path(source), Path(dest))


def pack(job, layers, paths, get, size, dest):
    """Pack layer specs into dest/layers.ora (and write composite.png and layout.json)."""
    dest = Path(dest)
    specs = []
    for row, path in zip(layers, paths):
        spec = {
            "image": Path(path),
            "name": row.get("name", Path(path).stem),
            "opacity": row.get("opacity", 1.0),
            "visible": row.get("visible", True),
            "blend": row.get("blend", "normal"),
        }
        if "at" in row:
            spec["at"] = row["at"]
        else:
            spec["x"] = row.get("x", 0)
            spec["y"] = row.get("y", 0)
        if "z" in row:
            spec["z"] = row["z"]
        if "groups" in row:
            spec["groups"] = row["groups"]
        elif "group" in row:
            spec["group"] = row["group"]
        if "group_ids" in row:
            spec["group_ids"] = row["group_ids"]
        if "mask" in row and row["mask"] is not None:
            spec["mask"] = get(row["mask"]) if isinstance(row["mask"], (str, Path)) else row["mask"]
        if "protect" in row and row["protect"] is not None:
            spec["protect"] = get(row["protect"]) if isinstance(row["protect"], (str, Path)) else row["protect"]
        if "alpha" in row and row["alpha"] is not None:
            spec["alpha"] = row["alpha"]
        specs.append(spec)

    _, ora_path, _ = _compose.write_composition(
        dest,
        specs,
        name=job.get("id", "Artwork"),
        size=list(size),
        space=job.get("space", "srgb"),
        alpha=job.get("alpha", "straight"),
        background=job.get("background", "transparent"),
        write_ora=True,
    )
    return ora_path
