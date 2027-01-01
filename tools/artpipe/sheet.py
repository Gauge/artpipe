"""Labeled review sheets: rows of images under column labels, with captions.

A layout is a small JSON object. Rows hold cells; a cell is an image reference or an
object with `image`, `caption`, `overlay`, `empty` and `border` (#RRGGBB, drawn thick
around the cell). Cells without an image draw as empty and say so. Nothing stands in for a
missing image. `coordinates: true` labels columns A, B, C ... and rows 1, 2, 3 ... so a cell
can be named like a spreadsheet cell ("D14").
"""

from datetime import datetime, timezone
import json
from owned_paths import new_text, recorded_files, unlinked, unused
from pathlib import Path
import re
import shutil

from PIL import Image, ImageChops, ImageDraw, ImageFilter

import depth_map
import glyphs

IMAGES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
LIMITS = {"rows": 160, "columns": 16, "pixels": 400_000_000}
TOP = {"title", "subtitle", "columns", "rows", "run", "base", "cell_height", "max_cell_width",
       "min_cell_width", "label_width", "cell_background", "background", "empty", "show_size", "preview", "flatten",
       "coordinates"}
ROW = {"label", "cells", "best", "from", "pick", "take"}
CELL = {"image", "caption", "overlay", "overlay_color", "difference", "empty", "flatten", "border"}
INSET = 4
INK, MUTED, LINE, BASE = (24, 26, 30), (92, 98, 108), (176, 182, 192), (222, 225, 230)
COORD, BORDER_W = (30, 90, 170), 8


def _color(value, name):
    if not isinstance(value, str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", value):
        raise ValueError(f"Expected {name} as #RRGGBB")
    return tuple(int(value[i:i + 2], 16) for i in (1, 3, 5))


def _int(layout, key, default, low, high):
    value = layout.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise ValueError(f"Expected {key} as an integer from {low} to {high}")
    return value


def _unknown(obj, allowed, where):
    extra = sorted(set(obj) - allowed)
    if extra:
        raise ValueError(f"Unknown {where} fields {extra}; allowed {sorted(allowed)}")


def _text(value, where):
    if value is not None and not isinstance(value, str):
        raise ValueError(f"Expected {where} as text")
    return value or ""


def font(size):
    return glyphs.font(size)


def wrap(draw, text, face, width):
    """Wrap on spaces, breaking words that cannot fit. Never drops text."""
    lines = []
    for part in str(text).split("\n"):
        line = ""
        for word in part.split(" "):
            while draw.textlength(word, font=face) > width and len(units := glyphs.clusters(word)) > 1:
                cut = len(units) - 1
                while cut > 1 and draw.textlength("".join(units[:cut]), font=face) > width:
                    cut -= 1
                cut = len("".join(units[:cut]))
                if line:
                    lines.append(line)
                    line = ""
                lines.append(word[:cut])
                word = word[cut:]
            trial = f"{line} {word}" if line else word
            if line and draw.textlength(trial, font=face) > width:
                lines.append(line)
                line = word
            else:
                line = trial
        lines.append(line)
    return lines


def column_name(index):
    """Spreadsheet column letters: 0 -> A, 25 -> Z, 26 -> AA."""
    name, index = "", index + 1
    while index:
        index, rest = divmod(index - 1, 26)
        name = chr(65 + rest) + name
    return name


def date_stamp(now=None):
    return (now or datetime.now(timezone.utc)).strftime("%Y%m%d-%H%M%S")


ROOTS = None


def within(base, name):
    """Resolve a layout path. Relative names are under base. Set ROOTS to fence absolute paths."""
    path = Path(name)
    path = (path if path.is_absolute() else Path(base) / path).resolve()
    if ROOTS is not None and not any(path.is_relative_to(Path(r).resolve()) for r in ROOTS):
        raise ValueError(f"Path is outside the allowed folders: {name}")
    return path


def layout_rows(layout, base, present, stack=()):
    """Expand `from` rows: import one row from another layout, or an empty row if none exists."""
    columns = layout.get("columns", [])
    rows = []
    for index, row in enumerate(layout.get("rows", [])):
        if not isinstance(row, dict):
            raise ValueError(f"Expected rows[{index}] as an object")
        _unknown(row, ROW, f"rows[{index}]")
        if "from" not in row:
            rows.append(row)
            continue
        if "cells" in row:
            raise ValueError(f"rows[{index}] takes either from or cells")
        source = within(base, row["from"])
        if source.is_dir() and (source / "registry.json").is_file():
            source = (source / "registry.json").resolve()
        label = _text(row.get("label"), f"rows[{index}].label")
        if source in stack:
            raise ValueError(f"Layout {source} includes itself")
        picked = None
        if source.is_file():
            other = json.loads(source.read_text(encoding="utf-8-sig"))
            if not isinstance(other, dict):
                raise ValueError(f"Expected {source} to hold a layout object")
            if other.get("schema") == "artpipe.set_registry.v1":
                import set_registry
                other = set_registry.to_sheet_layout(other, source.parent)
            sub_base = within(base, other["base"]) if other.get("base") else base
            sub = layout_rows(other, sub_base, present, (*stack, source))
            picked = _pick(sub, row.get("pick"), lambda ref: present(ref, sub_base, other.get("run")))
            sub_columns = other.get("columns", [])
            sub_run = other.get("run")
        if picked is None:
            rows.append({"label": label, "cells": [{"empty": "not built yet"}] * max(1, len(columns))})
            continue
        cells = []
        picked_cells = picked.get("cells", [])
        take = row.get("take", range(len(picked_cells)))
        if not isinstance(take, (list, range)) or not all(isinstance(i, int) and not isinstance(i, bool) and 0 <= i < len(picked_cells) for i in take):
            raise ValueError(f"Expected rows[{index}].take as column numbers within the picked row")
        for column in take:
            cell = picked_cells[column]
            cell = {"image": cell} if isinstance(cell, str) else dict(cell or {})
            name = sub_columns[column] if column < len(sub_columns) else ""
            if name and (sub_columns != columns or row.get("take")) and cell.get("image"):
                cell["caption"] = f"{name}: {cell.get('caption', '')}".rstrip(": ")
            if sub_run and "image" in cell and isinstance(cell["image"], str) and cell["image"].startswith("@") and ":" not in cell["image"].split("/")[0]:
                cell["image"] = f"@{sub_run}:{cell['image'][1:]}"
            if "image" in cell and isinstance(cell["image"], str) and not cell["image"].startswith("@"):
                cell["image"] = str(within(sub_base, cell["image"]))
            if isinstance(cell.get("overlay"), str) and not cell["overlay"].startswith("@"):
                cell["overlay"] = str(within(sub_base, cell["overlay"]))
            cells.append(cell)
        inner = _text(picked.get("label"), "label")
        rows.append({"label": f"{label}\n{inner}".strip(), "cells": cells})
    return rows


def _pick(rows, pick, here):
    filled = [r for r in rows if any(_has_image(c, here) for c in r.get("cells", []))]
    if isinstance(pick, int) and not isinstance(pick, bool):
        return rows[pick] if -len(rows) <= pick < len(rows) else None
    if pick is not None and pick != "best":
        raise ValueError("Expected pick as a row index or best")
    flagged = [r for r in filled if r.get("best")]
    return (flagged or filled or [None])[0]


def _has_image(cell, here):
    ref = cell.get("image") if isinstance(cell, dict) else cell
    return bool(ref) and here(ref)


def normalize(layout, base, present):
    """Return validated layout fields with every row expanded and every cell an object."""
    if not isinstance(layout, dict):
        raise ValueError("Expected a layout object")
    _unknown(layout, TOP, "layout")
    columns = layout.get("columns", [])
    if not isinstance(columns, list) or not all(isinstance(c, str) for c in columns) or len(columns) > LIMITS["columns"]:
        raise ValueError(f"Expected columns as up to {LIMITS['columns']} labels")
    rows = layout_rows(layout, base, present)
    if not rows or len(rows) > LIMITS["rows"]:
        raise ValueError(f"Expected 1 to {LIMITS['rows']} rows")
    width = max([len(columns), *[len(r.get("cells", [])) for r in rows]])
    if not 1 <= width <= LIMITS["columns"]:
        raise ValueError(f"Expected 1 to {LIMITS['columns']} columns")
    table = []
    for r, row in enumerate(rows):
        cells = row.get("cells", [])
        if not isinstance(cells, list):
            raise ValueError(f"Expected rows[{r}].cells as a list")
        out = []
        for c in range(width):
            cell = cells[c] if c < len(cells) else None
            if cell is None or cell == "":
                cell = {}
            elif isinstance(cell, str):
                cell = {"image": cell}
            elif not isinstance(cell, dict):
                raise ValueError(f"Expected rows[{r}].cells[{c}] as a path, a reference or an object")
            _unknown(cell, CELL, f"rows[{r}].cells[{c}]")
            for key in ("image", "caption", "overlay", "difference", "empty"):
                _text(cell.get(key), f"rows[{r}].cells[{c}].{key}")
            if "border" in cell:
                _color(cell["border"], f"rows[{r}].cells[{c}].border")
            out.append(dict(cell))
        table.append({"label": _text(row.get("label"), f"rows[{r}].label"), "cells": out})
    return columns + [""] * (width - len(columns)), table


def load(ref, base, resolve, run, check=False):
    """Open a cell image. Return (image, path text) or (None, reason)."""
    if not ref:
        return None, ""
    if ref.startswith("@"):
        if ":" not in ref.partition("/")[0]:
            if not run:
                return None, f"{ref} needs a run: set run in the layout"
            ref = f"@{run}:{ref[1:]}"
        if resolve is None:
            return None, f"{ref} cannot be resolved here"
        try:
            path = Path(resolve(ref))
        except (ValueError, KeyError, FileNotFoundError, OSError):
            return None, f"{ref} is not a completed output"
    else:
        path = within(base, ref)
    if path.suffix.lower() not in IMAGES:
        raise ValueError(f"Expected an image file, got {path.name}")
    if not path.is_file():
        return None, f"missing file {path.name}"
    if check:
        return True, str(path)
    with Image.open(path) as opened:
        opened.load()
        image = depth_map.eight_bit(opened).convert("RGBA")
    return image, str(path)


def silhouette(image):
    """Foreground mask from alpha, or from distance to the border colour for opaque images."""
    alpha = image.getchannel("A")
    if alpha.getextrema()[0] < 250:
        return alpha.point(lambda v: 255 if v > 40 else 0)
    rgb = image.convert("RGB")
    w, h = rgb.size
    corners = [rgb.getpixel(p) for p in ((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1))]
    ref = tuple(sorted(c[i] for c in corners)[1] for i in range(3))
    diff = ImageChops.difference(rgb, Image.new("RGB", rgb.size, ref)).convert("L")
    return diff.point(lambda v: 255 if v > 24 else 0)


def flatten(image, tolerance=18):
    """Clear a uniform border-connected background so every cell shows the cell background.

    Returns (image, changed). An image whose border is not mostly one colour is left alone.
    """
    import numpy as np
    from checks.colour import by_rows
    from checks.figure import _border_flood, grow

    rgb = np.asarray(image.convert("RGB"))
    edge = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
    ref = np.median(edge, axis=0)
    if image.getchannel("A").getextrema()[0] < 250 or (np.abs(edge - ref).max(axis=1) <= tolerance).mean() < 0.9:
        return image, False
    ground = _border_flood(by_rows(lambda band: np.abs(band - ref).max(axis=-1) <= tolerance, rgb))
    out = np.array(image.getchannel("A"))
    out[grow(ground, 1)] = 140
    out[ground] = 0
    result = image.copy()
    result.putalpha(Image.fromarray(out))
    return result, True


def outline(mask, width):
    grow = mask.filter(ImageFilter.MaxFilter(width * 2 + 1))
    return ImageChops.subtract(grow, mask)


def dashed(draw, box, color, step=14):
    x0, y0, x1, y1 = box
    for x in range(x0, x1, step * 2):
        draw.line([(x, y0), (min(x + step, x1), y0)], fill=color, width=3)
        draw.line([(x, y1), (min(x + step, x1), y1)], fill=color, width=3)
    for y in range(y0, y1, step * 2):
        draw.line([(x0, y), (x0, min(y + step, y1))], fill=color, width=3)
        draw.line([(x1, y), (x1, min(y + step, y1))], fill=color, width=3)


def build(layout, out, base, resolve=None, strict=False, now=None, roots=None):
    """Write the sheet. `out` is a .png path or a folder (stamped file, latest.png, latest.jpg).

    `roots` limits every layout, image and output path to those folders.
    """
    global ROOTS
    ROOTS = roots
    try:
        return _build(layout, out, base, resolve, strict, now)
    finally:
        ROOTS = None


def _build(layout, out, base, resolve, strict, now):
    base = Path(base)
    run = layout.get("run") if isinstance(layout, dict) else None
    if run is not None and not isinstance(run, str):
        raise ValueError("Expected run as a run ID")
    if isinstance(layout, dict) and layout.get("base"):
        base = within(base, layout["base"])

    def present(ref, where, owner=None):
        return load(ref, where, resolve, owner or run, check=True)[0]

    columns, rows = normalize(layout, base, present)
    cell_h = _int(layout, "cell_height", 768, 64, 2048)
    max_w = _int(layout, "max_cell_width", 1280, 128, 4096)
    min_w = min(_int(layout, "min_cell_width", 384, 64, 2048), max_w)
    label_w = _int(layout, "label_width", 340, 120, 800)
    cell_bg = _color(layout.get("cell_background", "#ffffff"), "cell_background")
    page = _color(layout.get("background", "#dee1e6"), "background")
    show_size = layout.get("show_size", True)
    coords = layout.get("coordinates", False)
    if not all(isinstance(x, bool) for x in (show_size, layout.get("flatten", False), coords)):
        raise ValueError("Expected show_size, flatten and coordinates as true or false")
    preview = _int(layout, "preview", 2048, 256, 2048)
    default_empty = _text(layout.get("empty"), "empty") or "empty"
    ncols, nrows = len(columns), len(rows)

    inputs = set()
    cells, missing, warnings = [], [], []
    for r, row in enumerate(rows):
        line = []
        for c, cell in enumerate(row["cells"]):
            image, note = load(cell.get("image", ""), base, resolve, run)
            if image is not None:
                inputs.add(Path(note).resolve())
            cleared = False
            if image is not None and cell.get("flatten", layout.get("flatten", False)):
                image, cleared = flatten(image)
            over = diff = None
            reason = ""
            if image is not None and cell.get("difference"):
                diff, why = load(cell["difference"], base, resolve, run)
                if diff is not None:
                    inputs.add(Path(why).resolve())
                if diff is None:
                    image, reason = None, "needs its comparison image"
            if image is not None and cell.get("overlay"):
                over, why = load(cell["overlay"], base, resolve, run)
                if over is not None:
                    inputs.add(Path(why).resolve())
                if over is None:
                    image, reason = None, "needs its comparison image"
                elif abs(over.width / over.height - image.width / image.height) > 0.02:
                    warnings.append(f"rows[{r}].cells[{c}] overlay aspect differs from its image")
            if image is None and cell.get("image"):
                missing.append(f"rows[{r}].cells[{c}]: {reason or note}")
            line.append({"image": image, "path": note if image is not None else "", "over": over, "diff": diff, "spec": cell, "cleared": cleared,
                         "reason": cell.get("empty") or ("" if not cell.get("image") else reason or "not built yet")})
        cells.append(line)
    if strict and missing:
        raise ValueError("Missing cell images: " + "; ".join(missing))

    probe = ImageDraw.Draw(Image.new("RGB", (8, 8)))
    f_title, f_head, f_row, f_cap, f_empty = font(56), font(40), font(34), font(26), font(30)
    # Column widths follow the figures, never stretch them.
    widths = []
    for c in range(ncols):
        want = [min(max_w, 2 * INSET + round(cells[r][c]["image"].width * min(1, (cell_h - 2 * INSET) / cells[r][c]["image"].height)))
                for r in range(nrows) if cells[r][c]["image"] is not None]
        widths.append(max([min_w, *want]))
    pad, gap = 28, 14
    title = _text(layout.get("title"), "title")
    subtitle = _text(layout.get("subtitle"), "subtitle")
    top = pad + (72 if title else 0) + (44 if subtitle else 0)
    head_h = 0
    heads = [wrap(probe, columns[c], f_head, widths[c]) for c in range(ncols)] if any(columns) else []
    if coords:
        heads = [[column_name(c)] + (heads[c] if heads else []) for c in range(ncols)]
    if heads:
        head_h = max(len(h) for h in heads) * 48 + 16
    captions, cap_h = [], []
    for r in range(nrows):
        line = []
        for c in range(ncols):
            item = cells[r][c]
            text = item["spec"].get("caption", "")
            if show_size and item["image"] is not None:
                text = (text + "\n" if text else "") + f"{item['image'].width}x{item['image'].height} px"
            line.append(wrap(probe, text, f_cap, widths[c] - 8) if text else [])
        captions.append(line)
        cap_h.append(max([len(x) for x in line] + [0]) * 32 + (14 if any(line) else 0))
    drawn = [title, subtitle, *columns, *(row["label"] for row in rows), *(
        text for line in cells for item in line
        for text in (item["spec"].get("caption"), item["image"] is None and (item["reason"] or default_empty)))]
    warnings += glyphs.warning(f_row, drawn)
    fonts = glyphs.used(f_row, drawn)
    row_labels = [wrap(probe, rows[r]["label"], f_row, label_w - 20) if rows[r]["label"] else [] for r in range(nrows)]
    if coords:
        row_labels = [[str(r + 1)] + row_labels[r] for r in range(nrows)]
    row_h = [max(cell_h + cap_h[r], len(row_labels[r]) * 42 + 16) for r in range(nrows)]
    width = pad + label_w + sum(widths) + gap * ncols + pad
    height = top + head_h + sum(row_h) + gap * nrows + pad
    if width * height > LIMITS["pixels"]:
        raise ValueError(f"Sheet of {width}x{height} px is too large")
    sheet = Image.new("RGB", (width, height), page)
    draw = ImageDraw.Draw(sheet)
    y = pad
    if title:
        draw.text((pad, y), title, fill=INK, font=f_title)
        y += 72
    if subtitle:
        draw.text((pad, y), subtitle, fill=MUTED, font=f_row)
    y = top
    x_cols = [pad + label_w + gap + sum(widths[:c]) + gap * c for c in range(ncols)]
    for c, lines in enumerate(heads):
        for n, text in enumerate(lines):
            face = font(46) if coords and n == 0 else f_head
            draw.text((x_cols[c] + widths[c] // 2, y + n * 48), text, fill=COORD if coords and n == 0 else INK, font=face, anchor="ma")
    y += head_h
    report = []
    for r in range(nrows):
        for n, text in enumerate(row_labels[r]):
            first = coords and n == 0
            draw.text((pad, y + 8 + n * 42), text, fill=COORD if first else INK, font=font(40) if first else f_row)
        for c in range(ncols):
            item, x = cells[r][c], x_cols[c]
            box = (x, y, x + widths[c] - 1, y + cell_h - 1)
            draw.rectangle(box, fill=cell_bg, outline=LINE, width=2)
            image = item["image"]
            entry = {"row": r, "column": c, "image": item["path"], "empty": image is None, "box": list(box)}
            if image is None:
                dashed(draw, (x + 8, y + 8, x + widths[c] - 9, y + cell_h - 9), LINE)
                reason = item["reason"] or default_empty
                for n, text in enumerate(wrap(draw, reason, f_empty, widths[c] - 40)):
                    draw.text((x + widths[c] // 2, y + cell_h // 2 - 20 + n * 38), text, fill=MUTED, font=f_empty, anchor="ma")
                entry["reason"] = reason
            else:
                scale = min(1, (widths[c] - 2 * INSET) / image.width, (cell_h - 2 * INSET) / image.height)
                size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
                shown = image if size == image.size else image.resize(size, Image.LANCZOS)
                ox, oy = x + (widths[c] - size[0]) // 2, y + (cell_h - size[1]) // 2
                tile = Image.new("RGBA", size, (*cell_bg, 255))
                tile.alpha_composite(shown)
                if item["diff"] is not None:
                    other = Image.new("RGBA", size, (*cell_bg, 255))
                    other.alpha_composite(item["diff"].resize(size, Image.LANCZOS))
                    gap_map = ImageChops.difference(tile.convert("RGB"), other.convert("RGB"))
                    tile = ImageChops.invert(gap_map.point(lambda v: min(255, v * 3))).convert("RGBA")
                    entry["difference"] = True
                if item["over"] is not None:
                    ring = outline(silhouette(item["over"].resize(size, Image.LANCZOS)), 2)
                    paint = _color(item["spec"].get("overlay_color", "#e0245e"), "overlay_color")
                    tile.paste(Image.new("RGBA", size, (*paint, 255)), mask=ring)
                    entry["overlay"] = True
                sheet.paste(tile.convert("RGB"), (ox, oy))
                entry.update(size=list(image.size), shown=list(size), scaled=size != image.size, flattened=item["cleared"])
            if item["spec"].get("border"):
                paint = _color(item["spec"]["border"], "border")
                draw.rectangle(box, outline=paint, width=BORDER_W)
                entry["border"] = item["spec"]["border"]
            if coords:
                entry["cell"] = f"{column_name(c)}{r + 1}"
            for n, text in enumerate(captions[r][c]):
                draw.text((x + 4, y + cell_h + 10 + n * 32), text, fill=MUTED, font=f_cap)
            report.append(entry)
        y += row_h[r] + gap

    try:
        unlinked(Path(base) / out)
        out = within(base, out)
    except ValueError as exc:
        raise ValueError(f"{exc}. Use --out output/review/sheets and copy the finished sheet from there.") from exc
    stamp = date_stamp(now)
    if out.suffix.lower() == ".png":
        png = out
        folder = out.parent
        mirror = None
    else:
        folder, png = out, out / f"{stamp}.png"
        mirror = out
    jpg, meta = png.with_suffix(".jpg"), png.with_suffix(".json")
    unused(png, jpg, meta)
    finish = recorded_files(mirror, "sheet", ("latest.png", "latest.jpg"), inputs) if mirror is not None else None
    folder.mkdir(parents=True, exist_ok=True)
    with png.open("xb") as stream:
        sheet.save(stream, "PNG")
    thumb = sheet.copy()
    thumb.thumbnail((preview, preview), Image.LANCZOS)
    with jpg.open("xb") as stream:
        thumb.save(stream, "JPEG", quality=88)
    new_text(meta, json.dumps({"size": [width, height], "heads": [pad, top, width - pad, top + head_h],
                                "labels": [pad, pad + label_w], "cells": report, "missing": missing, "warnings": warnings, "fonts": fonts,
                                "layout": layout}, indent=1, ensure_ascii=False) + "\n")
    if finish:
        shutil.copyfile(png, mirror / "latest.png")
        shutil.copyfile(jpg, mirror / "latest.jpg")
        finish()
    empty = sum(e["empty"] for e in report)
    return {"ok": True, "png": str(png), "jpg": str(jpg), "report": str(meta), "size": [width, height],
            "heads": [pad, top, width - pad, top + head_h], "labels": [pad, pad + label_w],
            "preview": list(thumb.size), "cells": len(report), "empty": empty, "missing": missing, "warnings": warnings, "fonts": fonts}
