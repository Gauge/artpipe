"""Generate one texture. Keep native em metrics and derive integer BMFont metrics."""
import itertools
import json
import math
import subprocess
from tempfile import TemporaryDirectory
from pathlib import Path
import unicodedata

from .plan import needs

KERNED = 256


def rect(glyph, height):
    bounds = glyph.get("atlasBounds")
    if not bounds:
        return 0, 0, 0, 0
    # Native quads stop at the outer pixel centers. BMFont needs pixel edges.
    x = math.floor(bounds["left"])
    y = height - math.ceil(bounds["top"])
    return x, y, math.ceil(bounds["right"]) - x, height - math.floor(bounds["bottom"]) - y


def bmfont(data, bitmap):
    atlas, metrics = data["atlas"], data["metrics"]
    size, width, height = atlas["size"], atlas["width"], atlas["height"]
    base = round(metrics["ascender"] * size)
    line = round(metrics["lineHeight"] * size)
    glyphs = data["glyphs"]
    channels = "alphaChnl=0 redChnl=4 greenChnl=4 blueChnl=4" if bitmap else (
        f"alphaChnl={0 if atlas['type'] == 'mtsdf' else 4} redChnl=0 greenChnl=0 blueChnl=0")
    lines = [f'info face="atlas" size={size} bold=0 italic=0 charset="" unicode=1 stretchH=100 '
             'smooth=1 aa=1 padding=0,0,0,0 spacing=0,0 outline=0',
             f"common lineHeight={line} base={base} scaleW={width} scaleH={height} pages=1 packed=0 {channels}",
             'page id=0 file="atlas.png"', f"chars count={len(glyphs)}"]
    if not bitmap:
        lines.insert(3, f"distanceField fieldType={atlas['type']} distanceRange={atlas['distanceRange']}")
    for glyph in glyphs:
        x, y, w, h = rect(glyph, height)
        plane = glyph.get("planeBounds")
        dx = round(plane["left"] * size - 0.5) if plane else 0
        dy = round(base - plane["top"] * size - 0.5) if plane else 0
        advance = round(glyph["advance"] * size)
        lines.append(f"char id={glyph['unicode']} x={x} y={y} width={w} height={h} xoffset={dx} "
                     f"yoffset={dy} xadvance={advance} page=0 chnl={8 if bitmap else 15}")
    pairs = data.get("kerning", [])
    lines.append(f"kernings count={len(pairs)}")
    for pair in pairs:
        lines.append(f"kerning first={pair['unicode1']} second={pair['unicode2']} "
                     f"amount={round(pair['advance'] * size)}")
    return "\n".join(lines) + "\n"


def kerning(font, characters, pairs):
    """Pair spacing in em. The generator reads only the old kern table. Most fonts keep theirs in GPOS."""
    from PIL import ImageFont, features

    if pairs or not features.check("raqm"):
        return pairs
    size = 1000
    face = ImageFont.truetype(str(font), size, layout_engine=ImageFont.Layout.RAQM)
    # Wide East Asian characters stand on a grid. The cap bounds the time to a few seconds.
    plain = [c for c in characters if not c.isspace() and unicodedata.combining(c) == 0
             and unicodedata.east_asian_width(c) not in ("W", "F")][:KERNED]
    found = []
    for a, b in itertools.product(plain, repeat=2):
        # Only the kern feature may differ, so that a ligature is no pair spacing.
        on, off = (face.getlength(a + b, features=["-liga", "-clig", "-calt", kern]) for kern in ("kern", "-kern"))
        if abs(on - off) >= 1:
            found.append({"unicode1": ord(a), "unicode2": ord(b), "advance": round((on - off) / size, 4)})
    return found


def run(step, dest, resolve, render):
    from PIL import Image

    if "artwork" in step:
        from .artwork import render as artwork
        return artwork(step, dest, resolve)
    font = resolve(step["input"])
    image, layout = dest / "atlas.png", dest / "atlas.json"
    bitmap = step["mode"] == "bitmap"
    with TemporaryDirectory(dir=dest) as temp:
        chars = Path(temp) / "charset.txt"
        # Numeric codepoints avoid invoking the generator's include syntax.
        chars.write_text(" ".join(map(str, sorted(set(map(ord, step["charset"]))))), encoding="ascii")
        args = needs(step)["commands"] + [
            "-font", str(font), "-charset", str(chars), "-size", str(step["size"]),
            "-type", "softmask" if bitmap else step["mode"], "-seed", str(step["seed"]),
            "-imageout", str(image), "-json", str(layout), "-yorigin", "bottom"]
        if not bitmap:
            args.extend(["-pxrange", str(step.get("pxrange", 4))])
        result = subprocess.run(args, capture_output=True, text=True)
    if result.returncode:
        raise ValueError("msdf-atlas-gen failed: " + result.stderr[-1000:])
    data = json.loads(layout.read_text(encoding="utf-8"))
    missing = set(map(ord, step["charset"])) - {g["unicode"] for g in data["glyphs"]}
    if missing:
        raise ValueError("Font lacks " + ", ".join(f"U+{n:04X}" for n in sorted(missing)[:16]))
    data["kerning"] = kerning(font, sorted(set(step["charset"])), data.get("kerning", []))
    layout.write_text(json.dumps(data, indent=2), encoding="utf-8")
    if bitmap:
        with Image.open(image) as mask:
            rgba = Image.new("RGBA", mask.size, "white")
            rgba.putalpha(mask.convert("L"))
        rgba.save(image)
    (dest / "atlas.fnt").write_text(bmfont(data, bitmap), encoding="utf-8")
    return image


def measure(step, path):
    from PIL import Image

    data = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    with Image.open(path) as image:
        width, height = image.size
        if "artwork" in step:
            return {"glyphs": data["text"] == step["charset"] and data["size"] == [width, height]
                    and bool(image.getbbox()) and all(g["glyph"] > 0 for g in data["glyphs"])}
    valid = (width == data["atlas"]["width"] and height == data["atlas"]["height"]
             and sorted(g["unicode"] for g in data["glyphs"]) == sorted(set(map(ord, step["charset"]))))
    for glyph in data["glyphs"]:
        x, y, w, h = rect(glyph, height)
        valid &= 0 <= x <= x+w <= width and 0 <= y <= y+h <= height
    return {"glyphs": valid}
