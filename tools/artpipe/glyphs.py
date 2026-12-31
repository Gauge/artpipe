"""One font for every block that draws text. It takes another font for the characters it lacks.

`font()` returns an ordinary Pillow font, so `draw.text`, `textbbox` and `textlength` work as before. Text the first
font covers looks exactly as it did. Other characters come from fonts in packages/fonts or on this machine, and what no
font has is drawn as its code, [U+1234], never as an empty box. `warning()` names those characters for the caller.
"""
from functools import lru_cache
import io
from itertools import groupby
import mmap
import os
from pathlib import Path
import struct
import subprocess
import unicodedata

from PIL import Image, ImageChops, ImageFont, features

from paths import runtime_home

FOLDERS = ("C:/Windows/Fonts", "/System/Library/Fonts", "/Library/Fonts", "~/Library/Fonts", "/usr/share/fonts",
           "/usr/local/share/fonts", "~/.local/share/fonts")
COLOURED = {b"COLR", b"CBDT", b"sbix", b"SVG "}                     # Pillow draws these empty as plain text
SHAPED = range(0x0600, 0x1000)                                      # Arabic to Tibetan: a letter's shape depends on its neighbours


def _cmap(data, index):
    """Character codes of one face, with the standard library only. Workers do not all have fontTools."""
    start = struct.unpack_from(">I", data, 12 + 4*index)[0] if data[:4] == b"ttcf" else 0
    tables = {bytes(data[at:at+4]): struct.unpack_from(">I", data, at+8)[0]
              for at in range(start+12, start+12 + 16*struct.unpack_from(">H", data, start+4)[0], 16)}
    if COLOURED & tables.keys() or b"cmap" not in tables:
        return frozenset()
    base, codes = tables[b"cmap"], set()
    for i in range(struct.unpack_from(">H", data, base+2)[0]):
        platform, encoding, offset = struct.unpack_from(">HHI", data, base+4 + 8*i)
        if not (platform == 0 and encoding != 5 or platform == 3 and encoding in (1, 10)):
            continue
        at = base + offset
        kind = struct.unpack_from(">H", data, at)[0]
        if kind == 12:
            for first, last, glyph in struct.iter_unpack(">III", data[at+16:at+16 + 12*struct.unpack_from(">I", data, at+12)[0]]):
                codes.update(range(first + (glyph == 0), last+1))
        elif kind == 4:
            n = struct.unpack_from(">H", data, at+6)[0] // 2
            ends, starts, deltas, places = (struct.unpack_from(f">{n}H", data, at+p) for p in (14, 16+2*n, 16+4*n, 16+6*n))
            for k, (first, last, delta, place) in enumerate(zip(starts, ends, deltas, places)):
                for code in range(first, min(last, 0xFFFE)+1):
                    glyph = code
                    if place:
                        glyph = struct.unpack_from(">H", data, at+16 + 6*n + 2*k + place + 2*(code-first))[0]
                        if not glyph:
                            continue
                    if (glyph + delta) & 0xFFFF:
                        codes.add(code)
    return frozenset(codes)


@lru_cache(maxsize=None)
def coverage(path, index=0):
    """What a font file can draw. A file that cannot be read covers nothing."""
    try:
        with open(path, "rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
            return _cmap(data, index)
    except (OSError, ValueError, struct.error):
        return frozenset()


@lru_cache(maxsize=None)
def match(pattern, every=False):
    """Fonts of this machine for a Fontconfig pattern, best first, as (path, face, variations)."""
    try:
        text = subprocess.run(["fc-match", *(["-s"] if every else []), "-f", "%{file}\\n%{index}\\n%{fontvariations}\\n",
                               "--", pattern], capture_output=True, text=True, check=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return ()
    rows = text.splitlines()
    # Fontconfig packs the named instance of a variable font in the high bits of the face number.
    return tuple((rows[i], int(rows[i+1]) & 65535, rows[i+2]) for i in range(0, len(rows) - 2, 3))


@lru_cache(maxsize=None)
def _others(language):
    """Fonts to try after the first one: our own, then this machine's in its own order for the language."""
    own = sorted((Path(runtime_home) / "packages/fonts").glob("*.[to]t[fc]"))
    found = [(str(p), 0, "") for p in own]
    system = match(f"sans-serif:lang={language}" if language else "sans-serif", True)
    if not system:
        files = {p for folder in FOLDERS for p in Path(folder).expanduser().rglob("*") if p.suffix.lower() in (".ttf", ".otf", ".ttc")}
        system = [(str(p), 0, "") for p in sorted(files, key=lambda p: ("regular" not in p.name.lower(), p.name))]
    return tuple(dict.fromkeys([*found, *system]))


@lru_cache(maxsize=None)
def _emoji():
    rows = [r for r in (*match("Noto Emoji", True), *_others("")) if "emoji" in Path(r[0]).name.lower()]
    return tuple(dict.fromkeys(rows))


def _ignorable(c):
    """Characters without a shape of their own: controls, joiners and variation selectors."""
    return unicodedata.category(c) in ("Cc", "Cf") or 0xFE00 <= ord(c) <= 0xFE0F or 0xE0100 <= ord(c) <= 0xE01EF


def clusters(text):
    """Characters with the marks, joiners and modifiers that belong to them."""
    out = []
    for c in text:
        flag = 0x1F1E6 <= ord(c) <= 0x1F1FF
        if out and (unicodedata.category(c)[0] == "M" or _ignorable(c) and c not in "\n\r\t" or out[-1].endswith("\u200d")
                    or 0x1F3FB <= ord(c) <= 0x1F3FF or flag and len(out[-1]) == 1 and 0x1F1E6 <= ord(out[-1]) <= 0x1F1FF):
            out[-1] += c
        else:
            out.append(c)
    return out


def _is_emoji(cluster):
    return "\ufe0f" in cluster or 0x1F000 <= ord(cluster[0]) <= 0x1FAFF


def language(text):
    """Chinese, Japanese and Korean share codes but not shapes. Kana and Hangul settle it, otherwise it stays open."""
    if any(0x3040 <= ord(c) <= 0x30FF for c in text):
        return "ja"
    if any(0xAC00 <= ord(c) <= 0xD7A3 or 0x1100 <= ord(c) <= 0x11FF for c in text):
        return "ko"
    return "zh-cn" if any(0x3400 <= ord(c) <= 0x9FFF for c in text) else ""


def direction(text):
    for c in text:
        kind = unicodedata.bidirectional(c)
        if kind in ("L", "R", "AL"):
            return "ltr" if kind == "L" else "rtl"
    return "ltr"


def _levels(units, base):
    """The Unicode bidirectional rules for plain text without explicit marks, one level per cluster."""
    kinds, strong = [], "R" if base else "L"
    for unit in units:
        kind = unicodedata.bidirectional(unit[0])
        if kind in ("L", "R", "AL"):
            strong = "L" if kind == "L" else "R"
            kinds.append(strong)
        elif kind in ("EN", "AN"):
            kinds.append("N" if strong == "R" else "L")              # a number inside right-to-left text
        else:
            kinds.append("")
    for i, kind in enumerate(kinds):
        # A separator inside a number, such as the point in 1.5, belongs to it.
        if not kind and units[i] in ".,:/" and 0 < i < len(units)-1 and kinds[i-1] == kinds[i+1] == "N":
            kinds[i] = "N"
    levels, edge = [], "R" if base else "L"
    for i, kind in enumerate(kinds):
        if not kind:
            sides = [next((k for k in side if k), edge) for side in (reversed(kinds[:i]), kinds[i+1:])]
            sides = ["R" if s == "N" else s for s in sides]
            kind = sides[0] if sides[0] == sides[1] else edge
        levels.append({"L": 2*base, "R": 1, "N": 2}[kind])
    return levels


def _variation(face, wanted):
    """Regular weight, or what Fontconfig chose. Some variable fonts start as hairlines."""
    try:
        axes = face.get_variation_axes()
    except (OSError, NotImplementedError):
        return
    chosen = dict(part.split("=") for part in wanted.split(",") if "=" in part)
    values = []
    for axis in axes:
        weight = axis["name"] in (b"Weight", "Weight")
        value = float(chosen.get("wght", 400)) if weight else axis["default"]
        values.append(min(axis["maximum"], max(axis["minimum"], value)))
    face.set_variation_by_axes(values)


class Font(ImageFont.FreeTypeFont):
    def __init__(self, source, size, index=0, variations="", *, fallback=True, lang=None, engine=None):
        super().__init__(source, size, index, layout_engine=engine)
        _variation(self, variations)
        if isinstance(source, io.BytesIO):
            self.font_bytes = source.getvalue()
            self.codes = _cmap(self.font_bytes, index)
        else:
            self.codes = coverage(str(source), index)
        self.fallback, self.lang = fallback, lang

    @lru_cache(maxsize=256)
    def _face(self, row):
        if row is None:
            if self.layout_engine == ImageFont.Layout.RAQM:
                return self
            return ImageFont.truetype(io.BytesIO(self.font_bytes), self.size, layout_engine=ImageFont.Layout.RAQM)
        face = ImageFont.truetype(row[0], self.size, index=row[1])
        _variation(face, row[2])
        return face

    @lru_cache(maxsize=4096)
    def _find(self, cluster, lang):
        """The font for one cluster: None for this one, False if there is none."""
        need = {ord(c) for c in cluster if not _ignorable(c)}
        emoji = _is_emoji(cluster)
        if need <= self.codes and not (emoji and self.fallback and _emoji()):
            return None
        if self.fallback:
            for row in (*(_emoji() if emoji else ()), *_others(lang)):
                if need <= coverage(row[0], row[1]):
                    return row
        return None if need <= self.codes else False

    def _units(self, text, lang):
        """Clusters, but a word of joining letters stays whole when one font has all of it."""
        for joined, group in groupby(clusters(text), lambda u: ord(u[0]) in SHAPED and unicodedata.category(u[0])[0] == "L"):
            group = list(group)
            whole = "".join(group)
            yield from [whole] if joined and self._find(whole, lang) is not False else group

    @lru_cache(maxsize=1024)
    def runs(self, text):
        """Neighbouring clusters with the same font, as (font row, clusters). A missing one becomes its code."""
        lang, out = self.lang or language(text), []
        for cluster in self._units(text, lang):
            row = self._find(cluster, lang)
            if row is False:
                row, cluster = None, "".join(f"[U+{ord(c):04X}]" for c in cluster if not _ignorable(c))
            elif row and _is_emoji(cluster):                         # one colour has no skin tones, only a gap for them
                cluster = cluster[0] + "".join(c for c in cluster[1:] if not 0x1F3FB <= ord(c) <= 0x1F3FF)
            elif cluster.isspace() and out and self._holds(out[-1][0], cluster):
                row = out[-1][0]                                     # a space does not end a run
            if out and out[-1][0] == row:
                out[-1][1].append(cluster)
            else:
                out.append((row, [cluster]))
        return out

    def _holds(self, row, cluster):
        return {ord(c) for c in cluster} <= (self.codes if row is None else coverage(row[0], row[1]))

    def missing(self, text):
        """Characters of the text that no font here has."""
        lang = self.lang or language(text)
        return sorted({c for unit in clusters(text) if self._find(unit, lang) is False for c in unit
                       if not _ignorable(c)})

    def others(self, text):
        """Font files that fill in for this one."""
        return sorted({Path(row[0]).name for row, _ in self.runs(text) if row})

    def _parts(self, text, flow):
        """Pieces in drawing order from the left, as (font, text, direction). Each piece is shaped as a whole."""
        runs = self.runs(text)
        if len(runs) == 1 or not features.check("raqm"):
            return [(self._face(row) if row else self, "".join(units), flow) for row, units in runs]
        units = [(row, unit) for row, group in runs for unit in group]
        levels = _levels([unit for _, unit in units], (flow or direction(text)) == "rtl")
        pieces = []
        for (row, unit), level in zip(units, levels):
            if pieces and pieces[-1][0] == row and pieces[-1][2] == level:
                pieces[-1][1] += unit
            else:
                pieces.append([row, unit, level])
        for level in range(max(levels), 0, -1):                      # turn every stretch at this level or above round
            i = 0
            while i < len(pieces):
                j = i
                while j < len(pieces) and pieces[j][2] >= level:
                    j += 1
                pieces[i:j] = pieces[i:j][::-1]
                i = max(j, i+1)
        return [(self._face(row), part, "rtl" if level % 2 else "ltr") for row, part, level in pieces]

    def _plain(self, text):
        """True when this font can draw the text alone, exactly as Pillow would."""
        return not isinstance(text, str) or not text or all(row is None for row, _ in self.runs(text)) and not self.missing(text)

    def _length(self, face, text, flow, *rest):
        return ImageFont.FreeTypeFont.getlength(face, text, "", flow, *rest)

    def getlength(self, text, mode="", direction=None, features=None, language=None):
        if self._plain(text) or direction == "ttb":
            return super().getlength(text, mode, direction, features, language)
        return sum(self._length(face, part, flow, features, language) for face, part, flow in self._parts(text, direction))

    def _placed(self, text, flow, features, language, stroke, anchor):
        """Every piece with its start on a shared baseline, moved so that the anchor is at 0, 0."""
        x, placed, boxes = 0, [], []
        for face, part, way in self._parts(text, flow):
            box = ImageFont.FreeTypeFont.getbbox(face, part, "", way, features, language, stroke, "ls")
            placed.append((face, part, way, x))
            boxes.append((box[0]+x, box[1], box[2]+x, box[3]))
            x += self._length(face, part, way, features, language)
        bounds = [f(b[i] for b in boxes) for i, f in enumerate((min, min, max, max))]
        ascent, descent = self.getmetrics()
        anchor = anchor or "la"
        dx = {"l": 0, "m": -x/2, "r": -x}[anchor[0]]
        dy = {"a": ascent, "s": 0, "d": -descent, "t": -bounds[1], "b": -bounds[3], "m": (ascent-descent)/2}[anchor[1]]
        return placed, dx, dy, [bounds[0]+dx, bounds[1]+dy, bounds[2]+dx, bounds[3]+dy]

    def getbbox(self, text, mode="", direction=None, features=None, language=None, stroke_width=0, anchor=None):
        if self._plain(text) or direction == "ttb":
            return super().getbbox(text, mode, direction, features, language, stroke_width, anchor)
        return tuple(self._placed(text, direction, features, language, stroke_width, anchor)[3])

    def getmask2(self, text, mode="", direction=None, features=None, language=None, stroke_width=0, anchor=None, ink=0,
                 start=None, *args, **kwargs):
        if self._plain(text) or direction == "ttb":
            return super().getmask2(text, mode, direction, features, language, stroke_width, anchor, ink, start, *args, **kwargs)
        placed, dx, dy, _ = self._placed(text, direction, features, language, stroke_width, anchor)
        fx, fy = start or (0, 0)
        tiles = []
        for face, part, way, x in placed:
            at = x + dx + fx, dy + fy
            whole = int(at[0] // 1), int(at[1] // 1)
            core, offset = ImageFont.FreeTypeFont.getmask2(
                face, part, mode, way, features, language, stroke_width, "ls", ink,
                (at[0]-whole[0], at[1]-whole[1]), *args, **kwargs)
            if core.size[0] and core.size[1]:
                tiles.append((Image.Image()._new(core), whole[0]+offset[0], whole[1]+offset[1]))
        if not tiles:
            return Image.core.new("RGBA" if mode == "RGBA" else "L", (0, 0)), (0, 0)
        left, top = min(t[1] for t in tiles), min(t[2] for t in tiles)
        size = max(t[1]+t[0].width for t in tiles) - left, max(t[2]+t[0].height for t in tiles) - top
        whole = Image.new(tiles[0][0].mode, size)
        for tile, x, y in tiles:
            if tile.mode == "RGBA":
                whole.alpha_composite(tile, (x-left, y-top))
            else:                                                    # letters of two fonts may touch
                box = (x-left, y-top, x-left+tile.width, y-top+tile.height)
                whole.paste(ImageChops.lighter(tile, whole.crop(box)), box)
        return whole.im, (left, top)


def font(size, *paths, pattern=None, fallback=True, lang=None):
    """The first of these files that exists, a Fontconfig pattern, or Pillow's own font."""
    rows = [(p, 0, "") for p in paths if os.path.isfile(p)] or (match(pattern)[:1] if pattern else ())
    for path, index, variations in rows:
        try:
            return Font(path, size, index, variations, fallback=fallback, lang=lang)
        except OSError:
            continue
    own = ImageFont.load_default(size)
    return Font(io.BytesIO(own.path.getvalue()), size, fallback=fallback, lang=lang, engine=own.layout_engine)


def used(face, texts):
    """Names of the fonts that draw these texts, the chosen one first. Which ones fill in depends on the machine."""
    return [" ".join(face.getname()), *sorted({name for text in texts if text for name in face.others(text)})]


def unshaped(text):
    """Why the letters of this text cannot be put in order and joined here, or None."""
    if features.check("raqm"):
        return None
    if any(unicodedata.bidirectional(c) in ("R", "AL") or ord(c) in SHAPED for c in text):
        return "Pillow has no RAQM here, so Arabic and similar scripts are neither joined nor drawn right to left"


def warning(face, texts):
    """One finding for all texts, or an empty list. For a block's list of warnings."""
    missing = sorted({c for text in texts if text for c in face.missing(text)})
    out = []
    if missing:
        names = ", ".join(f"{c} U+{ord(c):04X}" for c in missing[:16]) + (f" and {len(missing)-16} more" if len(missing) > 16 else "")
        where = "font on this machine or in packages/fonts" if face.fallback else "glyph in the chosen font"
        out.append(f"Text is incomplete: no {where} for {names}. The picture shows their codes instead.")
    out.extend(dict.fromkeys(filter(None, map(unshaped, filter(None, texts)))))
    return out
