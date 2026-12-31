"""CPU pixel-art grid snap, Oklab palette lock, defringe, and integer preview upscale."""

import json
import re
from pathlib import Path

import depth_map
import pixel_lines
import uneven_grid
from transform_grid import (  # noqa: F401  (grid snap lives in the transform block)
    DEFAULT_AUTO_SIZE, _cell_bounds, _defringe_rgb, _detect_axis_period, _sample_cell_color, detect_grid,
    downscale_grid, reading_note, resolve_target_grid, upscale_nearest)

FIELDS = "input size sampler palette colors alpha_threshold defringe outline upscale indexed"
REQUIRED = "input"

SAMPLERS = ("mode", "median")
PALETTE_EXTS = frozenset({".hex", ".txt", ".gpl", ".json", ".png"})
DEFAULT_COLORS = 16
BACKDROP_NEAR, BACKDROP_SHARE = 0.05, 0.8   # plain backdrop: Oklab distance from the border's tone, share of the border
_HEX_RE = re.compile(r"^#[0-9a-fA-F]{6}$")
_HEX_LOOSE_RE = re.compile(r"^#?([0-9a-fA-F]{6})$")
_ALLOWED_KEYS = frozenset(FIELDS.split()) | {"id", "kind", "seed"}


def _is_int(value):
    return type(value) is int


def _parse_hex(value, label="color"):
    if not isinstance(value, str) or not _HEX_RE.fullmatch(value):
        raise ValueError(f"{label} must be a #rrggbb hex string")
    return value.lower()


def _hex_to_rgb(text):
    return (int(text[1:3], 16), int(text[3:5], 16), int(text[5:7], 16))


def _rgb_to_hex(rgb):
    return f"#{int(rgb[0]):02x}{int(rgb[1]):02x}{int(rgb[2]):02x}"


def _parse(job):
    if not isinstance(job, dict):
        raise ValueError("pixelize job must be a mapping")
    extras = sorted(set(job) - _ALLOWED_KEYS)
    if extras:
        raise ValueError(f"unsupported pixelize keys: {extras}")

    seed = job.get("seed", 42)
    if not _is_int(seed) or not 0 <= seed < 2**63:
        raise ValueError("seed must be a nonnegative 63-bit integer")

    size = job.get("size")
    if size is not None:
        if _is_int(size):
            if not 1 <= size <= 2048:
                raise ValueError("size must be an integer in 1..2048 or [width, height]")
        elif (
            isinstance(size, list)
            and len(size) == 2
            and all(_is_int(v) and 1 <= v <= 2048 for v in size)
        ):
            size = (size[0], size[1])
        else:
            raise ValueError("size must be an integer in 1..2048 or [width, height]")

    sampler = job.get("sampler", "mode")
    if not isinstance(sampler, str) or sampler not in SAMPLERS:
        raise ValueError(f"sampler must be one of {list(SAMPLERS)}")

    has_palette = "palette" in job and job["palette"] is not None
    has_colors = "colors" in job
    if has_palette and has_colors:
        raise ValueError("use palette or colors, not both")

    palette_list = None
    palette_path = None
    if has_palette:
        raw_pal = job["palette"]
        if isinstance(raw_pal, list):
            if not raw_pal or len(raw_pal) > 1024:
                raise ValueError("palette list must contain 1..1024 #rrggbb colors")
            palette_list = list(dict.fromkeys(_parse_hex(c, "palette entry") for c in raw_pal))
        elif isinstance(raw_pal, str) and raw_pal.strip():
            palette_path = raw_pal
        else:
            raise ValueError("palette must be a nonempty list of #rrggbb colors or a file path")

    colors = job.get("colors", DEFAULT_COLORS) if not has_palette else None
    if not has_palette and (not _is_int(colors) or not 1 <= colors <= 256):
        raise ValueError("colors must be an integer in 1..256")

    alpha_threshold = job.get("alpha_threshold", 128)
    if not _is_int(alpha_threshold) or not 1 <= alpha_threshold <= 255:
        raise ValueError("alpha_threshold must be an integer in 1..255")

    defringe = job.get("defringe", True)
    if type(defringe) is not bool:
        raise ValueError("defringe must be a boolean")

    outline = job.get("outline")
    if outline is not None:
        outline = _parse_hex(outline, "outline")

    upscale = job.get("upscale", 1)
    if not _is_int(upscale) or not 1 <= upscale <= 32:
        raise ValueError("upscale must be an integer in 1..32")

    return {
        "seed": seed,
        "size": size,
        "sampler": sampler,
        "palette_list": palette_list,
        "palette_path": palette_path,
        "colors": colors,
        "alpha_threshold": alpha_threshold,
        "defringe": defringe,
        "outline": outline,
        "upscale": upscale,
    }


def validate(job):
    """Lightweight preflight parameter check; paths/references are checked by core."""
    import indexed
    indexed.validate(job)
    _parse(job)


def load_palette_file(path):
    """Load deduplicated #rrggbb palette colors from .hex, .txt, .gpl, .json, or .png."""
    p = Path(path)
    ext = p.suffix.lower()
    if ext not in PALETTE_EXTS:
        raise ValueError(f"unsupported palette file format {ext!r}; use {sorted(PALETTE_EXTS)}")

    colors = []
    if ext == ".png":
        import numpy as np
        from PIL import Image

        with Image.open(p) as img:
            rgba = np.asarray(depth_map.eight_bit(img).convert("RGBA"), dtype=np.uint8)
        flat = rgba.reshape(-1, 4)
        opaque = flat[flat[:, 3] >= 128][:, :3]
        if opaque.size == 0:
            opaque = flat[:, :3]
        seen = set()
        for r, g, b in opaque.tolist():
            key = (r, g, b)
            if key not in seen:
                seen.add(key)
                colors.append(_rgb_to_hex(key))
    elif ext == ".json":
        doc = json.loads(p.read_text(encoding="utf-8-sig"))
        if isinstance(doc, dict):
            entries = doc.get("palette", doc.get("colors"))
        else:
            entries = doc
        if not isinstance(entries, list):
            raise ValueError("JSON palette must be a list or an object with 'palette'/'colors'")
        for item in entries:
            colors.append(_parse_hex(item, "palette entry"))
    elif ext == ".gpl":
        for raw_line in p.read_text(encoding="utf-8-sig").splitlines():
            line = raw_line.strip()
            if (
                not line
                or line.startswith("#")
                or line == "GIMP Palette"
                or line.startswith(("Name:", "Columns:"))
            ):
                continue
            parts = line.split()
            if len(parts) < 3:
                continue
            try:
                r, g, b = int(parts[0]), int(parts[1]), int(parts[2])
            except ValueError:
                continue
            if not (0 <= r <= 255 and 0 <= g <= 255 and 0 <= b <= 255):
                raise ValueError(f"invalid RGB channel in GPL palette: {line!r}")
            colors.append(_rgb_to_hex((r, g, b)))
    else:
        for raw_line in p.read_text(encoding="utf-8-sig").splitlines():
            line = raw_line.strip()
            if not line or line.startswith((";", "//")):
                continue
            match = _HEX_LOOSE_RE.fullmatch(line)
            if match:
                colors.append("#" + match.group(1).lower())
            elif line.startswith("#"):
                continue
            else:
                raise ValueError(f"invalid palette line: {line!r}")

    deduped = list(dict.fromkeys(colors))
    if not deduped:
        raise ValueError(f"palette file contains no valid colors: {p.name}")
    if len(deduped) > 1024:
        raise ValueError("palette file exceeds 1024 unique colors")
    return deduped


def srgb_to_oklab(rgb):
    """Convert uint8 or float [0, 255] sRGB (..., 3) to Oklab (..., 3) float64."""
    from checks import colour

    return colour.srgb_to_oklab(rgb, scale="byte")


def oklab_to_srgb(lab):
    """Convert Oklab (..., 3) float64 to 8-bit sRGB uint8 (..., 3)."""
    from checks import colour

    return colour.oklab_to_srgb(lab)


def kmeans_oklab_palette(rgb_pixels, k, seed=42, max_iter=50):
    """Compute a deterministic k-color sRGB uint8 palette via weighted k-means++ in Oklab; small bright things keep a colour."""
    import recolour as rc

    return rc.fit_palette(rgb_pixels, k, seed=seed, max_iter=max_iter, space="oklab", accents=True)


def quantize_oklab(rgba, palette_rgb):
    """Map every opaque pixel (alpha == 255) to its nearest palette_rgb entry in Oklab."""
    import recolour as rc

    return rc.lock_palette(rgba, palette_rgb, dither="none", space="oklab", require_opaque_only=True)


def add_outline(rgba, outline_hex, backdrop=None):
    """Add a 1px 4-connected exterior outline in outline_hex around opaque pixels, or around what is not `backdrop`."""
    import numpy as np

    out = rgba.copy()
    opaque = out[:, :, 3] == 255 if backdrop is None else ~backdrop
    adj = np.zeros_like(opaque)
    adj[1:, :] |= opaque[:-1, :]
    adj[:-1, :] |= opaque[1:, :]
    adj[:, 1:] |= opaque[:, :-1]
    adj[:, :-1] |= opaque[:, 1:]
    border = (~opaque) & adj
    if np.any(border):
        r, g, b = _hex_to_rgb(outline_hex)
        out[border, 0] = r
        out[border, 1] = g
        out[border, 2] = b
        out[border, 3] = 255
    return out


def plain_backdrop(rgba):
    """Pixels of the plain backdrop around the subject of an opaque picture, or None when it has none.

    The backdrop is what the picture's border shows for the most part, followed inwards. A cast shadow on it is the
    same colour, only darker, and counts as backdrop too."""
    import numpy as np
    from scipy import ndimage
    from checks import colour

    rgb = colour.srgb_to_linear(rgba[..., :3], scale="byte")
    lab = srgb_to_oklab(rgba[..., :3])
    edge = np.zeros(rgba.shape[:2], bool)
    edge[[0, -1]] = edge[:, [0, -1]] = True
    tone = np.median(lab[edge], axis=0)
    if (np.linalg.norm(lab[edge] - tone, axis=-1) <= BACKDROP_NEAR).mean() < BACKDROP_SHARE:
        return None
    near = np.linalg.norm(lab - tone, axis=-1) <= BACKDROP_NEAR
    base = np.maximum(np.median(rgb[edge & near], axis=0), 1e-4)
    shade = (rgb @ base) / (base @ base)
    shadow = (shade >= .08) & (shade < 1) & (np.abs(rgb - shade[..., None] * base).max(-1) <= np.maximum(.12 * shade, .02) * base.max())
    found = ndimage.binary_propagation(edge & near, mask=near | shadow)
    return found if 0 < (~found).sum() and found.mean() >= .05 else None


def pixelize_array(
    rgba,
    *,
    size=None,
    sampler="mode",
    palette=None,
    colors=DEFAULT_COLORS,
    alpha_threshold=128,
    defringe=True,
    outline=None,
    seed=42,
):
    """Run the full pixel-art pipeline on an (H, W, 4) uint8 RGBA array."""
    import numpy as np

    arr = np.asarray(rgba, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 4 or min(arr.shape[:2]) < 1:
        raise ValueError("expected non-empty (H, W, 4) uint8 RGBA array")

    grid = resolve_target_grid(arr, size)
    if size is None:
        grid = uneven_grid.read(arr, grid if grid["detected"] else None) or grid
    snapped = downscale_grid(
        arr,
        grid,
        sampler=sampler,
        alpha_threshold=alpha_threshold,
        defringe=defringe,
    )

    opaque = snapped[:, :, 3] == 255
    if not np.any(opaque):
        raise ValueError("no opaque pixels remain after alpha binarization")

    if "x_edges" in grid:
        snapped = uneven_grid.keep_lines(arr, grid, snapped)

    line, source_lines = None, []
    if not grid["detected"] and min(grid["cell_w"], grid["cell_h"]) >= pixel_lines.LEAST_CELL:
        seen, seen_grid = pixel_lines.reduced(arr, grid)
        source_lines = pixel_lines.drawn_outline(seen, alpha_threshold)
        if source_lines and sampler == "mode":
            snapped, line, source_lines = pixel_lines.snap(seen, seen_grid, snapped, source_lines, alpha_threshold)

    if palette is not None:
        pal_hex = list(dict.fromkeys(_parse_hex(c, "palette entry") for c in palette))
        pal_rgb = np.array([_hex_to_rgb(c) for c in pal_hex], dtype=np.uint8)
    else:
        pal_rgb = kmeans_oklab_palette(snapped[opaque][:, :3], colors, seed=seed)
        pal_hex = [_rgb_to_hex(c) for c in pal_rgb]

    quantized = quantize_oklab(snapped, pal_rgb)
    if line is not None:
        quantized = pixel_lines.settle(quantized, snapped, line)
    outline_pixels = 0
    outline_clipped = False
    if outline is not None:
        outline = _parse_hex(outline, "outline")
        backdrop = plain_backdrop(snapped) if opaque.all() else None
        outline_opaque = quantized[:, :, 3] == 255 if backdrop is None else ~backdrop
        outline_clipped = bool(
            outline_opaque[0, :].any() or outline_opaque[-1, :].any()
            or outline_opaque[:, 0].any() or outline_opaque[:, -1].any()
        )
        before = quantized
        quantized = add_outline(quantized, outline, backdrop)
        outline_pixels = int((before != quantized).any(-1).sum())

    # Guarantee zero RGB under transparent pixels.
    quantized[quantized[:, :, 3] == 0] = 0

    opaque_after = quantized[:, :, 3] == 255
    used_packed = np.unique(
        (quantized[opaque_after, 0].astype(np.int32) << 16)
        | (quantized[opaque_after, 1].astype(np.int32) << 8)
        | quantized[opaque_after, 2].astype(np.int32)
    )
    colors_used = [
        _rgb_to_hex(((int(k) >> 16) & 255, (int(k) >> 8) & 255, int(k) & 255))
        for k in used_packed
    ]
    return quantized, {
        "grid": grid,
        "palette": pal_hex,
        "colors_used": colors_used,
        "source_outline": ", ".join(_rgb_to_hex(oklab_to_srgb(tone)) for tone in source_lines) or None,
        "outline": outline,
        "outline_pixels": outline_pixels,
        "outline_clipped": outline_clipped,
    }


def warnings(dest):
    """What the step could not do as asked."""
    facts = json.loads((Path(dest) / "pixelize.json").read_text(encoding="utf-8"))
    clipped = facts.get("outline_clipped", False)
    grid, notes = facts["grid"], []
    if grid.get("detected"):
        notes.append(reading_note(grid, "pixel.png", "`size` in cells"))
    clip = "The outline is clipped at the picture border; add transparent padding before pixelize."
    if facts["outline"] and not facts["outline_pixels"]:
        notes.append("No outline was drawn. The picture is opaque and has no plain backdrop, so the subject's edge is "
                     "unknown. Cut the subject out first, for example with cutout." + (f" {clip}" if clipped else ""))
        return notes
    if facts["outline"] and facts.get("source_outline"):
        several = facts["source_outline"].count(",") + 1
        has = "a drawn outline" if several == 1 else f"drawn outlines in {several} colours"
        notes.append(f"The picture already has {has} ({facts['source_outline']}), so `outline` put a second line "
                     f"around it. Leave `outline` out to keep the drawn {'one' if several == 1 else 'ones'} alone.")
    if facts["outline"] and clipped:
        notes.append(clip)
    return notes


def pixelize(job, dest, resolve, render):
    """Snap an RGBA image to a pixel grid, lock its palette in Oklab, and write pixel.png."""
    import numpy as np
    from PIL import Image, ImageOps

    del render
    cfg = _parse(job)
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)

    src_path = resolve(job["input"])
    with Image.open(src_path) as img:
        source_mode = img.mode
        rgba_img = depth_map.eight_bit(ImageOps.exif_transpose(img)).convert("RGBA")
        src_w, src_h = rgba_img.size
        rgba = np.asarray(rgba_img, dtype=np.uint8)

    palette_list = cfg["palette_list"]
    palette_source = "list" if palette_list is not None else "auto"
    if cfg["palette_path"] is not None:
        pal_file = resolve(cfg["palette_path"])
        palette_list = load_palette_file(pal_file)
        palette_source = pal_file.name

    result, info = pixelize_array(
        rgba,
        size=cfg["size"],
        sampler=cfg["sampler"],
        palette=palette_list,
        colors=cfg["colors"],
        alpha_threshold=cfg["alpha_threshold"],
        defringe=cfg["defringe"],
        outline=cfg["outline"],
        seed=cfg["seed"],
    )

    if "indexed" in job:
        import indexed
        indexed.export(job, dest, [Image.fromarray(result)], [{}], palette=info["palette"])

    out_path = dest / "pixel.png"
    Image.fromarray(result, mode="RGBA").save(out_path, format="PNG")

    preview_name = None
    preview_size = None
    if cfg["upscale"] > 1:
        up = upscale_nearest(result, cfg["upscale"])
        preview_name = "preview.png"
        preview_size = {"w": int(up.shape[1]), "h": int(up.shape[0])}
        Image.fromarray(up, mode="RGBA").save(dest / preview_name, format="PNG")

    out_h, out_w = result.shape[:2]
    meta = {
        "image": out_path.name,
        "size": {"w": int(out_w), "h": int(out_h)},
        "source_size": {"w": int(src_w), "h": int(src_h)},
        "source_mode": source_mode,
        "grid": info["grid"],
        "sampler": cfg["sampler"],
        "palette_source": palette_source,
        "palette": info["palette"],
        "colors_used": info["colors_used"],
        "alpha_threshold": cfg["alpha_threshold"],
        "defringe": cfg["defringe"],
        "source_outline": info["source_outline"],
        "outline": info["outline"],
        "outline_pixels": info["outline_pixels"],
        "outline_clipped": info["outline_clipped"],
        "upscale": cfg["upscale"],
        "preview": preview_name,
        "preview_size": preview_size,
        "seed": cfg["seed"],
    }
    (dest / "pixelize.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    return out_path
