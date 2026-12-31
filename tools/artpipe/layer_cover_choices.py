"""Number covered places, compare their cloth witnesses, and show every draft at 200%."""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

import seam_cut


def picked(step):
    rows = step.get("picks") or ()
    if not rows:
        return None
    row = rows[0]
    return row["places"] if row.get("places") is not None else row.get("take")


def require_places(pick, rows):
    if not isinstance(pick, dict):
        return
    ids = {row["id"] for row in rows}
    if pick.keys() != ids:
        unknown = ", ".join(sorted(pick.keys() - ids))
        missing = ", ".join(sorted(ids - pick.keys()))
        raise ValueError(f"picks.places must answer every place on the cover sheet. Unknown: {unknown or 'none'}. Missing: {missing or 'none'}.")


def require_drawings(pick, ids):
    choices = set(pick.values()) if isinstance(pick, dict) else {pick} if pick else set()
    if unknown := choices - set(ids) - {"seen"}:
        raise ValueError(f"picks names an unavailable drawing: {', '.join(sorted(unknown))}")


def source_places(covers, body):
    from layer_held import MARGIN, on_top

    reach = 3 * max(2, round(max(body.shape) * MARGIN))
    return places([(word, on_top(mask, body, reach)) for word, mask in covers])


def places(covers, fallback=None):
    """Nearby parts of the same cover share a place, ordered by position in source pixels."""
    masks = [mask for _, mask in covers if mask is not None and mask.any()]
    if fallback is not None and fallback.any():
        masks.append(fallback)
    if not masks:
        return []
    whole = np.logical_or.reduce(masks)
    labels, count = ndimage.label(ndimage.binary_dilation(whole, iterations=3), np.ones((3, 3)))
    rows = []
    for number in range(1, count + 1):
        mask = whole & (labels == number)
        if mask.sum() < 24:
            continue
        y, x = np.nonzero(mask)
        rows.append({"mask": mask, "at": [int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1],
                     "covers": [word for word, part in covers if part is not None and (part & mask).any()]})
    rows.sort(key=lambda row: (row["at"][1], row["at"][0]))
    return [{**row, "id": f"P{number}"} for number, row in enumerate(rows, 1)]


def _edges(picture):
    gray = cv2.GaussianBlur(cv2.cvtColor(picture, cv2.COLOR_RGB2GRAY).astype(np.float32), (3, 3), 0)
    return np.hypot(cv2.Sobel(gray, -1, 1, 0), cv2.Sobel(gray, -1, 0, 1))


def check(source, seen, all_covers, mask, takes, covers, *, pixel_art=False):
    """Compare the registered draft with the source cloth adjacent to this cover."""
    import layer_held

    ring_width = max(8, min(40, round(np.sqrt(mask.sum()) / 3)))
    ring = seen & ~ndimage.binary_dilation(all_covers, iterations=2)
    ring &= ndimage.binary_dilation(mask, iterations=ring_width)
    edges = _edges(source)
    rows = []
    for take in takes:
        shape = take["shape"]
        if shape is None:
            rows.append({"id": take["id"], "mark": "No outline found", "overlap": 0, "texture": None})
            continue
        support = ring & shape
        overlap = float(support.sum() / max(1, ring.sum()))
        evidence = support.sum() >= 24
        texture = None
        if evidence:
            matched = seam_cut.median_tone(source, take["drawn"], mask, support, pixel_art=pixel_art)
            colour = np.abs(source.astype(np.int16) - matched).max(axis=2)
            folds = np.abs(edges - _edges(matched))
            texture = float(np.median(colour[support]) + np.quantile(folds[support], .75) / 10)
        left = layer_held.still_over([(word, cover & mask) for word, cover in covers if cover is not None], take["finds"])
        if left:
            mark = "Cover still here"
        elif ring.sum() < 24:
            mark = "Too little neighboring cloth"
        elif overlap < .80 or evidence and texture > (31 if pixel_art else 25):
            mark = "Neighboring cloth moved"
        elif not evidence:
            mark = "Too little neighboring cloth"
        else:
            mark = None
        rows.append({"id": take["id"], "mark": mark, "overlap": round(overlap, 3),
                     "texture": round(texture, 2) if texture is not None else None})
    return sorted(rows, key=lambda row: (bool(row["mark"]), -row["overlap"], row["texture"] if row["texture"] is not None else 255))


def sheet(path, source, places, takes):
    """Write source and each drawn version of each place at two image pixels per source pixel."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pages = []
    font = ImageFont.load_default(size=18)
    gap, heading, columns = 14, 49, 3
    h, w = source.shape[:2]
    for row in places:
        x0, y0, x1, y1 = row["at"]
        border = max(16, min(42, round(np.sqrt(row["mask"].sum()) / 4)))
        box = (max(0, x0 - border), max(0, y0 - border), min(w, x1 + border), min(h, y1 + border))
        width, height = 2 * (box[2] - box[0]), 2 * (box[3] - box[1])
        by_id = {take["id"]: take for take in takes}
        shown = [("Source", source, "")]
        for rank, candidate in enumerate(row["drafts"]):
            take = by_id[candidate["id"]]
            note = candidate["mark"] or ("Best fit" if rank == 0 else "")
            if take["id"] == row["take"]:
                note = f"{note} · Selected" if note else "Selected"
            shown.append((take["id"] + " · " + take["way"]["engine"], take["drawn"], note))
        cell_width = max(230, width, *(round(font.getlength(s)) for label, _, note in shown for s in (label, note)))
        ncols = min(columns, len(shown))
        nrows = -(-len(shown) // ncols)
        page = Image.new("RGB", (ncols * (cell_width + gap) + gap, nrows * (height + heading + gap) + heading), "#252529")
        pen = ImageDraw.Draw(page)
        pen.text((gap, 9), f'{row["id"]} · {", ".join(dict.fromkeys(row["covers"])) or "covered cloth"} · 200%',
                 font=font, fill="white")
        for index, (label, image, mark) in enumerate(shown):
            x = gap + index % ncols * (cell_width + gap)
            y = heading + index // ncols * (height + heading + gap)
            pen.text((x, y), label, font=font, fill="white")
            if mark:
                pen.text((x, y + 21), mark, font=font, fill="#ffc882")
            page.paste(Image.fromarray(image).crop(box).resize((width, height), Image.Resampling.NEAREST), (x, y + heading))
        pages.append(page)
    if pages:
        out = Image.new("RGB", (max(page.width for page in pages), sum(page.height for page in pages)), "#252529")
        offset = 0
        for page in pages:
            out.paste(page, (0, offset))
            offset += page.height
        out.save(path)
