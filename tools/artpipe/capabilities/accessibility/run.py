"""Engine-independent text review with a recorded system face. Other fonts fill in for characters it lacks."""
import hashlib
import json
import math
from pathlib import Path
import unicodedata

import numpy as np
import regex
from PIL import Image, ImageColor, ImageDraw, features

import glyphs
import subtitles

# Machado, Oliveira & Fernandes (2009), linear RGB, severity 1.0.
MATRICES = {
    "protan": [[.152286, 1.052583, -.204868], [.114503, .786281, .099216], [-.003882, -.048116, 1.051998]],
    "deutan": [[.367322, .860646, -.227968], [.280085, .672501, .047413], [-.011820, .042940, .968881]],
    "tritan": [[1.255528, -.076749, -.178779], [-.078411, .930809, .147602], [.004733, .691367, .303900]],
}


from checks import colour


def linear(rgb):
    return colour.srgb_to_linear(rgb, scale="byte")


def contrast(fg, bg):
    luminance = colour.relative_luminance([fg, bg], scale="byte")
    return float((max(luminance) + .05) / (min(luminance) + .05))


def simulate(image, matrix):
    c = np.clip(linear(image) @ np.asarray(matrix).T, 0, 1)
    return Image.fromarray(np.rint(colour.linear_to_srgb_unit(c) * 255).astype("uint8"))


def face(pattern, size):
    """The requested font, which borrows from others what it lacks, and a record of it."""
    if not features.check("raqm"):
        raise ValueError("Pillow with RAQM is needed for bidirectional shaping")
    if not glyphs.match(pattern):
        raise ValueError(f"Fontconfig finds no font for {pattern!r}")
    font = glyphs.font(size, pattern=pattern)
    filename, index, _ = glyphs.match(pattern)[0]
    with Path(filename).open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return font, dict(request=pattern, resolved=font.getname(), index=index, sha256=digest)


def clusters(text):
    return regex.findall(r"\X", text)


def expanded(text, percent):
    """Longer text, as a translation may need: the text again from its start, after a space as between words."""
    units = clusters(text)
    n = math.ceil(len(units) * percent / 100)
    # Chinese and Japanese have no spaces. The space comes on top of the asked length.
    ends = [units[0][0], units[-1][0]] if units else []
    gap = "" if any(c.isspace() or unicodedata.east_asian_width(c) in ("W", "F") for c in ends) else " "
    return text + "".join((gap if i % len(units) == 0 else "") + units[i % len(units)] for i in range(n))


def wrap_lines(text, fits):
    """Greedy wrapping. Leave unbreakable words intact to report overflow."""
    lines = []
    for paragraph in text.split("\n"):
        line = word = ""
        for unit in clusters(paragraph):
            if word and (unit.isspace() or word[-1].isspace() or
                         unicodedata.east_asian_width(unit[0]) in ("W", "F") or
                         unicodedata.east_asian_width(word[-1]) in ("W", "F")):
                if unit[0] not in "。、，！？）」』】" and word[-1] not in "（「『【":
                    if line and not fits((line + word).rstrip()):
                        lines.append(line.rstrip())
                        line = ""
                    line += word if line else word.lstrip()
                    word = ""
            word += unit
        if line and not fits((line + word).rstrip()):
            lines.append(line.rstrip())
            line = ""
        lines.append((line + word).rstrip())
    return lines


def layout(text, step, font, flow):
    w, h = step["width"], step["height"]
    tile = Image.new("RGB", (w, h), step["background"])
    draw = ImageDraw.Draw(tile)
    anchor = "ra" if flow == "rtl" else "la"
    x = w if flow == "rtl" else 0
    advance = sum(font.getmetrics())

    def fits(line):
        return font.getlength(line, direction=flow) <= w

    lines = wrap_lines(text, fits) if step["wrap"] else text.split("\n")
    bounds = []
    overflow = False
    for i, line in enumerate(lines):
        origin = x, i * advance
        box = draw.textbbox(origin, line, font=font, anchor=anchor, direction=flow)
        bounds.append(box)
        # A letter may reach a pixel past its own origin. What counts is whether the ink has room.
        overflow |= box[2] - box[0] > w or box[1] < 0 or box[3] > h or not fits(line)
        draw.text(origin, line, font=font, fill=step["foreground"], anchor=anchor, direction=flow)
    return dict(lines=lines, boxes=bounds, overflow=overflow), tile


def names(characters):
    return [f"U+{ord(c):04X}" for c in sorted(characters)]


def verdict(step, labels, rows, ratio):
    """Labels that do not fit, and text too faint to read, in words."""
    notes = []
    for key, how in (("base", ""), ("expanded", f" at {step['expand_pct']:g}% longer text")):
        cut = [i for i, row in enumerate(rows) if row.get(key, {}).get("overflow")]
        if cut:
            some = ", ".join(f'"{labels[i]}"' for i in cut[:4]) + (" and more" if len(cut) > 4 else "")
            boxes = [box for i in cut for box in rows[i][key]["boxes"]]
            wide, high = max(b[2] - b[0] for b in boxes), max(b[3] for b in boxes)
            notes.append(f"{len(cut)} of {len(labels)} labels do not fit {step['width']} x {step['height']} px{how}: {some}. "
                         f"The largest needs {math.ceil(wide)} x {math.ceil(high)} px.")
    # WCAG 2.2 AA: 4.5 for text, 3 from 24 px on.
    least = 3 if step["size"] >= 24 else 4.5
    if ratio < least:
        notes.append(f"The contrast of {step['foreground']} on {step['background']} is {ratio:.1f}. "
                     f"Text of {step['size']} px needs at least {least} (WCAG AA).")
    return notes


def warnings(step, dest):
    return json.loads((dest / "accessibility.json").read_text(encoding="utf-8"))["warnings"]


def run(step, dest, resolve, render):
    font, info = face(step["font"], step["size"])
    cues = []
    if "captions" in step:
        cues = json.loads(resolve(step["captions"]).read_text(encoding="utf-8-sig"))
        subtitles.format_cues(cues)
    timing = [dict(start=c["start"], end=c["end"], cps=len(clusters(c["text"])) / (c["end"] - c["start"]))
              for c in cues]
    labels = step["labels"] + [c["text"] for c in cues]
    variants = 2 if step["expand_pct"] else 1
    w, h = step["width"], step["height"]
    sheet = Image.new("RGB", (4*w + 3, h*len(labels)*variants + len(labels)*variants - 1), "#808080")
    rows, missing = [], set()
    for i, text in enumerate(labels):
        flow = glyphs.direction(text) if step["direction"] == "auto" else step["direction"]
        absent = {c for c in text if ord(c) not in font.codes and
                  not regex.match(r"[\p{Cc}\p{Cf}\p{Variation_Selector}]", c)}
        missing.update(absent)
        row = dict(direction=flow, missing=names(absent), not_drawn=names(font.missing(text)), other_fonts=font.others(text))
        for j, key in enumerate(("base", "expanded")[:variants]):
            sample = expanded(text, step["expand_pct"]) if j else text
            row[key], tile = layout(sample, step, font, flow)
            y = (i*variants + j)*(h+1)
            sheet.paste(tile, (0, y))
            for col, matrix in enumerate(MATRICES.values(), 1):
                sheet.paste(simulate(tile, matrix), (col*(w+1), y))
        rows.append(row)
    sheet.save(dest / "preview.png")
    notes = glyphs.warning(font, labels)
    if borrowed := missing.difference(*(font.missing(text) for text in labels)):
        others = ", ".join(sorted({name for row in rows for name in row["other_fonts"]}))
        some = ", ".join(f"{c} U+{ord(c):04X}" for c in sorted(borrowed)[:8]) + (" and more" if len(borrowed) > 8 else "")
        notes.append(f"{' '.join(info['resolved'])} lacks {len(borrowed)} of the characters ({some}). The preview takes them "
                     f"from {others}. The target renderer needs such a font too.")
    metrics = dict(missing=len(missing), not_drawn=len({c for text in labels for c in font.missing(text)}), cps=max((r["cps"] for r in timing), default=None),
                   contrast=contrast(ImageColor.getrgb(step["foreground"]), ImageColor.getrgb(step["background"])),
                   overflow=sum(r["base"]["overflow"] or r.get("expanded", {}).get("overflow", False) for r in rows))
    notes += verdict(step, labels, rows, metrics["contrast"])
    report = dict(font=info, columns=["normal", *MATRICES], labels=rows, cues=timing, metrics=metrics, warnings=notes)
    path = dest / "accessibility.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return path


def measure(step, path):
    return json.loads(path.read_text(encoding="utf-8"))["metrics"]
