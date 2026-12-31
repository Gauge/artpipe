"""Display the finished alpha edge on the source and on three grounds."""
from PIL import Image, ImageDraw, ImageFont, PngImagePlugin
import numpy as np
from scipy import ndimage as ndi

WALK = 6            # pages of the whole outline, after the one that shows where to look first
PAGES = ("rim-walk.png", *(f"rim-walk-{i}.png" for i in range(2, WALK + 2)))
WHOLE = "whole-on-colour.png"
ROWS_PER_PAGE = 8
GROUNDS = (("Pale", "#ECE8DC"), ("Dark", "#1E1E1E"), ("Magenta", "#FF00FF"))
LINES = np.uint8([(255, 0, 255), (0, 255, 255), (0, 255, 0), (255, 255, 0), (255, 40, 0), (40, 80, 255)])


TRACE = .001     # a colour on a smaller share of the picture does not count
CLOSE = 20       # Lab distance below which a colour is hard to tell from one that is there


def unlike(source, trace=0):
    """The strong colour that is least like anything in an RGB picture, or any colour if the picture has them all.

    Colours that cover no more than the share `trace` do not count."""
    import cutout_wand

    red, green, blue = (source[..., i].astype(np.int32) >> 3 for i in range(3))
    counts = np.bincount((red << 10 | green << 5 | blue).ravel(), minlength=1 << 15)
    seen = np.flatnonzero(counts > trace * counts.sum())
    if not len(seen):
        seen = counts.argmax(keepdims=True)
    seen = np.stack((seen >> 10, seen >> 5 & 31, seen & 31), axis=-1) * 8 + 4
    seen = cutout_wand.lab_of(seen[None].astype(np.uint8)).reshape(-1, 1, 3)

    def farthest(colours):
        room = np.linalg.norm(seen - cutout_wand.lab_of(colours[None]), axis=2).min(axis=0)
        return colours[room.argmax()], room.max()

    strong, room = farthest(LINES)
    steps = np.arange(0, 256, 51, dtype=np.uint8)
    return strong if room >= CLOSE else farthest(np.stack(np.meshgrid(steps, steps, steps), axis=-1).reshape(-1, 3))[0]


def cut_line(source, inside, zoom=2):
    """An enlarged RGB crop of the source with the cut drawn on it, just outside the pixels that are kept.

    Dark tones beside the cut are lifted, so that a dark thing can be told from dark ground. The line is one
    pixel of the enlarged picture wide, in the colour least like anything in the crop. In a slit of one pixel it
    runs along one side only, so that the ground in the slit still shows."""
    edge = inside & ~ndi.binary_erosion(inside, border_value=1)
    beside = ndi.binary_dilation(edge, iterations=16) if edge.any() else np.ones_like(inside)
    tone = source.max(axis=2) / 255
    dark = np.percentile(tone[beside], 25).clip(1 / 255, .99)
    lift = np.clip(np.log(.42) / np.log(dark), .3, 1)               # brings the darker part beside the cut to a mid tone
    lifted = np.rint(source * (np.maximum(tone, 1 / 255) ** (lift - 1))[..., None]).clip(0, 255).astype(np.uint8)
    large = lifted.repeat(zoom, 0).repeat(zoom, 1)
    kept = np.pad(inside, 1)
    left, right, above, below = kept[1:-1, :-2], kept[1:-1, 2:], kept[:-2, 1:-1], kept[2:, 1:-1]
    upright, level = left & right, above & below                    # slits of one pixel
    line = np.zeros(large.shape[:2], bool)
    for side, here in ((np.s_[:, ::zoom], left), (np.s_[:, zoom-1::zoom], right & ~upright)):
        line[side] |= here.repeat(zoom, 0)
    for side, here in ((np.s_[::zoom], above & ~(level & upright)), (np.s_[zoom-1::zoom], below & ~level)):
        line[side] |= here.repeat(zoom, 1)
    large[line & ~inside.repeat(zoom, 0).repeat(zoom, 1)] = unlike(lifted)
    return large


def _stroke_cues(source, inside):
    """Locate narrow source marks in a short exterior band for crop selection."""
    near = ndi.binary_dilation(inside, iterations=8) & ~inside
    yy, xx = np.nonzero(near & (source[..., 3] > 0))
    grey = np.asarray(Image.fromarray(source).convert("L"), dtype=np.int16)
    grey = np.pad(grey, 8, mode="edge")
    matte = np.pad(inside, 8)
    y, x = yy + 8, xx + 8
    center = grey[y, x]
    cues = np.zeros(len(x), bool)
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        # A line contrasts with both sides and continues in the direction of the matte.
        left, right = grey[y - 2*dx, x + 2*dy], grey[y + 2*dx, x - 2*dy]
        sides = ((left - center > 10) & (right - center > 10)
                 | (center - left > 10) & (center - right > 10))
        for sign in (-1, 1):
            ahead_y, ahead_x = y + sign*dy, x + sign*dx
            cues |= sides & (np.abs(grey[ahead_y, ahead_x] - center) <= 12) & matte[y + sign*6*dy, x + sign*6*dx]
    marks = np.zeros_like(inside)
    marks[yy, xx] = cues
    return marks


def rim_boxes(source, alpha):
    """Return the first six pages of boxes and the number of unshown crops."""
    h, w = alpha.shape
    inside = alpha >= 128
    edge = inside & ~ndi.binary_erosion(inside, border_value=1)
    soft = (alpha > 8) & (alpha < 247)
    if not (edge | soft).any():
        return [], 0
    strokes = _stroke_cues(source, inside)
    cw, ch = min(144, w), min(96, h)
    crop_w, crop_h = min(w, cw + 32), min(h, ch + 32)
    candidates = {}
    for y in np.linspace(0, h - ch, (h + ch - 1) // ch, dtype=int):
        for x in np.linspace(0, w - cw, (w + cw - 1) // cw, dtype=int):
            ys, xs = slice(y, y + ch), slice(x, x + cw)
            length = np.count_nonzero(edge[ys, xs])
            band = np.count_nonzero(soft[ys, xs])
            if length or band:
                score = length + np.sqrt(length * band) + np.sqrt(band)
                left = int(np.clip(x - 16, 0, w - crop_w))
                top = int(np.clip(y - 16, 0, h - crop_h))
                box = (left, top, left + crop_w, top + crop_h)
                old_score, old_strokes, _ = candidates.get(box, (0, 0, box))
                candidates[box] = (old_score + score, old_strokes + np.count_nonzero(strokes[ys, xs]), box)

    remaining = sorted(candidates.values(), key=lambda c: c[0], reverse=True)
    boxes = []
    for _ in range(WALK):
        first, remaining = remaining[:6], remaining[6:]
        stroke_first = sorted((c for c in remaining if c[1]), key=lambda c: c[1], reverse=True)[:2]
        page = [*first, *stroke_first]
        remaining = [c for c in remaining if c not in stroke_first]
        while len(page) < ROWS_PER_PAGE and remaining:
            page.append(remaining.pop(0))
        boxes.extend(c[2] for c in page)
    return boxes, len(remaining)


def _lines(pen, text, font, room):
    """The text in as many lines as it needs to stay within `room` pixels."""
    lines = [""]
    for word in text.split():
        longer = f"{lines[-1]} {word}".strip()
        if lines[-1] and pen.textlength(longer, font=font) > room:
            lines.append(word)
        else:
            lines[-1] = longer
    return lines


def _panels(source, published, ground, box, zoom):
    """Source, the cut drawn on it, and the cutout on its ground, all enlarged."""
    size = box[2] - box[0], box[3] - box[1]
    crop = published.crop(box)
    shown, cut = Image.new("RGBA", size, "#777777"), Image.new("RGBA", size, ground)
    shown.alpha_composite(source.crop(box))
    cut.alpha_composite(crop)
    line = Image.fromarray(cut_line(np.asarray(shown.convert("RGB")), np.asarray(crop.getchannel("A")) >= 128, zoom))
    return [panel.convert("RGB").resize(line.size, Image.Resampling.NEAREST) for panel in (shown, line, cut)]


def whole_enlarged(source, published, ground):
    """A small picture as a whole: the source, the cut on it and the cutout."""
    zoom, gap = max(3, 480 // max(source.size)), 6
    wide, high = (zoom * side for side in source.size)
    sheet = Image.new("RGB", (max(3 * (wide + gap) + gap, 480), 1), "#292929")
    font, text = ImageFont.load_default(15), f"The whole picture, {100 * zoom}%. Left the source, middle the cut drawn on it, right the cutout."
    lines = _lines(ImageDraw.Draw(sheet), text, font, sheet.width - 2 * gap)
    head = 20 * len(lines) + 8
    sheet = Image.new("RGB", (sheet.width, head + high + gap), "#292929")
    ImageDraw.Draw(sheet).text((gap, 4), "\n".join(lines), fill="white", font=font)
    for j, panel in enumerate(_panels(source, published, ground, (0, 0, *source.size), zoom)):
        sheet.paste(panel, (gap + j * (wide + gap), head))
    return sheet


def look_first(source, published, ground, places):
    """One page with every place at 300%: the source, the cut on it with a frame round the place, and the cutout."""
    font, large = ImageFont.load_default(15), ImageFont.load_default(22)
    zoom, gap, columns = 3, 6, min(2, len(places))
    wide, high = (zoom * (places[0]["crop"][i + 2] - places[0]["crop"][i]) for i in (0, 1))
    room = max(3 * (wide + gap), 640)
    pen = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    title = _lines(pen, "Look here first, 300%. Left the source, middle the cut drawn on it, right the cutout. "
                   "Answer a place by its number. Its line names one difference, so look at the whole crop.", font, columns * room)
    reasons = [_lines(pen, place["reason"], font, room) for place in places]
    top, head = 20 * len(title) + 10, 32 + 18 * max(map(len, reasons))
    card = room + 2 * gap, high + head + gap
    sheet = Image.new("RGB", (columns * card[0], (len(places) + columns - 1) // columns * card[1] + top), "#292929")
    pen = ImageDraw.Draw(sheet)
    pen.text((gap, 4), "\n".join(title), fill="white", font=font)
    for i, place in enumerate(places):
        x, y = i % columns * card[0] + gap, i // columns * card[1] + top
        box = place["crop"]
        pen.text((x, y), place["id"], fill="#FFE14D", font=large)
        pen.text((x + 66, y + 5), f"box {place['box']}", fill="white", font=font)
        pen.text((x, y + 27), "\n".join(reasons[i]), fill="white", font=font)
        panels = _panels(source, published, ground, box, zoom)
        frame = [min(max(zoom * (at - box[j % 2]) + (-4 if j < 2 else 3), 0), (wide, high)[j % 2] - 1) for j, at in enumerate(place["box"])]
        ImageDraw.Draw(panels[1]).rectangle(frame, outline="white", width=2)
        for j, panel in enumerate(panels):
            sheet.paste(panel, (x + j * (wide + gap), y + head))
    return sheet


def render(source, published, dest, places=(), *, enlarged=False):
    """Write the review pages. With `places` the first one shows where to look first, with `enlarged` the whole picture.
    The outline follows."""
    source = source.convert("RGBA")
    published = published.convert("RGBA")
    small = source.convert("RGB")
    small.thumbnail((256, 256))
    ground = tuple(int(v) for v in unlike(np.asarray(small), TRACE))
    whole = Image.new("RGBA", published.size, ground)
    whole.alpha_composite(published)
    whole.convert("RGB").save(dest / WHOLE)
    boxes, omitted = rim_boxes(np.asarray(source), np.asarray(published.getchannel("A")))
    pages = PAGES
    if places:
        look_first(source, published, ground, places).save(dest / PAGES[0])
        pages = PAGES[1:]
    elif enlarged and boxes:
        whole_enlarged(source, published, ground).save(dest / PAGES[0])
        pages = PAGES[1:]
    for page, filename in enumerate(pages):
        start = page * ROWS_PER_PAGE
        rows = boxes[start:start + ROWS_PER_PAGE]
        if not rows:
            (dest / filename).unlink(missing_ok=True)
            continue
        w, h = rows[0][2] - rows[0][0], rows[0][3] - rows[0][1]
        dx, dy = 2*w + 6, 2*h + 31
        sheet = Image.new("RGB", (5*dx, dy*len(rows)), "#292929")
        pen = ImageDraw.Draw(sheet)
        for i, box in enumerate(rows):
            y = i*dy
            pen.text((3, y + 2), f"200%  box: {list(box)}", fill="white")
            for j, (label, colour) in enumerate((("Source", "#777777"), ("Source, dark tones lifted, with the cut", "#777777"),
                                                 *GROUNDS)):
                x = j*dx
                crop = published.crop(box)
                panel = Image.new("RGBA", (w, h), colour)
                panel.alpha_composite(source.crop(box) if j < 2 else crop)
                if j == 1:
                    panel = Image.fromarray(cut_line(np.asarray(panel.convert("RGB")), np.asarray(crop.getchannel("A")) >= 128))
                else:
                    panel = panel.resize((2*w, 2*h), Image.Resampling.NEAREST)
                sheet.paste(panel, (x, y + 28))
                pen.text((x + 3, y + 15), label, fill="white")
        metadata = PngImagePlugin.PngInfo()
        if page == 0 and omitted:
            metadata.add_text("rim_crops_omitted", str(omitted))
        sheet.save(dest / filename, pnginfo=metadata)


def review_note(dest, places=(), *, enlarged=False):
    pages = [name for name in PAGES if (dest / name).is_file()]
    where = ""
    if places:
        numbers = [row["number"] for row in places] if all("number" in row for row in places) else [int(row["id"][1:]) for row in places]
        ids = (f"P{numbers[0]} to P{numbers[-1]}" if len(numbers) > 2 and numbers == list(range(numbers[0], numbers[-1] + 1))
               else ", ".join(f"P{one}" for one in numbers))
        where = (f"Look at {pages.pop(0)} first: {ids}, where the edge is most doubtful, at 300% beside the source. "
                 "The line under a number says what differs and what to answer in places. Keep settles one that is right. "
                 "Much there can be right, and a pale outline all round is not found this way. ")
    if enlarged:
        where = f"Look at {pages.pop(0)} first, the whole picture enlarged beside its source. "
    if not pages:
        return where.strip()
    with Image.open(dest / pages[0]) as first:
        omitted = first.info.get("rim_crops_omitted")
    files = pages[0] if len(pages) == 1 else f"{pages[0]} through {pages[-1]}"
    note = where + (f"Review the source and three grounds at 200% in {files}. Boxes use source pixels. The second panel draws the cut "
            "on the source: what lies between the subject's own edge and the line is ground that was kept, or subject "
            f"that is lost where the line runs inside it. Then look at {WHOLE}, the whole cutout on a colour the picture does not have: "
            "ground left in holes and flecks beyond the edge show there.")
    if omitted:
        note += f" The page limit left out {omitted} outline crops."
    return note
