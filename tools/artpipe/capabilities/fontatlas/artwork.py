"""Shape one unidirectional line with explicit font coverage and no system fallback."""
from io import BytesIO
import json
import math
import re
import subprocess

from PIL import Image


def command(args):
    result = subprocess.run(args, capture_output=True, timeout=30)
    if result.returncode:
        raise ValueError(result.stderr.decode(errors="replace")[-500:])
    return result.stdout


def runs(text, fonts, options, direction, size):
    import regex

    def shape(index, string):
        return json.loads(command(["hb-shape", str(fonts[index]), "--text=" + string, *options,
                                   f"--font-size={64*size}", "-O", "json", "--no-glyph-names", "--show-extents"]))

    def choose(string):
        for index in range(len(fonts)):
            glyphs = shape(index, string)
            if glyphs and all(g["g"] for g in glyphs):
                return index

    # Keep words intact for joining and ligatures. Only split mixed-coverage
    # words at grapheme boundaries. Never silently substitute .notdef.
    pieces = []
    def assign(start, string):
        index = choose(string)
        if index is None:
            clusters = list(regex.finditer(r"\X", string))
            if len(clusters) <= 1:
                raise ValueError(f"Missing glyph at cluster {start}: {string!r}")
            for match in clusters:
                assign(start+match.start(), match.group())
        elif pieces and pieces[-1][0] == index:
            pieces[-1][2] += string
        else:
            pieces.append([index, start, string])

    if len(fonts) == 1:
        pieces.append([0, 0, text])
    else:
        for match in re.finditer(r"\s+|\S+", text):
            assign(match.start(), match.group())
    if direction == "rtl":
        pieces.reverse()
    for index, start, string in pieces:
        glyphs = shape(index, string)
        for g in glyphs:
            if not g["g"]:
                raise ValueError(f"Missing glyph at cluster {start+g['cl']}")
        yield index, start, string, glyphs


def render(step, dest, resolve):
    spec = step["artwork"]
    direction = spec.get("direction", "ltr")
    size = step["size"]
    fonts = [resolve(step["input"]), *map(resolve, step.get("fallback", []))]
    options = ["--direction=" + direction, "--features=" + ",".join(spec.get("features", []))]
    if "language" in spec:
        options.append("--language=" + spec["language"])
    x = y = 0
    left = top = right = bottom = 0
    placed, records = [], []
    for index, start, string, glyphs in runs(step["charset"], fonts, options, direction, size):
        bounds = []
        for g in glyphs:
            gx, gy = x+g["dx"]/64, y-g["dy"]/64
            records.append(dict(font=index, glyph=g["g"], cluster=start+g["cl"], origin=[gx, gy],
                                advance=[g["ax"]/64, -g["ay"]/64]))
            if g.get("w") and g.get("h"):
                x0, y0 = gx+g["xb"]/64, gy-g["yb"]/64
                bounds.extend([(x0, y0), (x0+g["w"]/64, y0-g["h"]/64)])
            x += g["ax"]/64
            y -= g["ay"]/64
        if not bounds:
            continue
        xs, ys = zip(*bounds)
        a, b = math.floor(min(xs))-2, math.floor(min(ys))-2
        left, top = min(left, a), min(top, b)
        right, bottom = max(right, math.ceil(max(xs))+2), max(bottom, math.ceil(max(ys))+2)
        if (right-left)*(bottom-top) > 32000000:
            raise ValueError("artwork exceeds 32 megapixels")
        png = command(["hb-view", str(fonts[index]), "--text=" + string, *options, f"--font-size={size}",
                       "--ink", "--draw", "--margin=2", "--background=none", "-O", "png",
                       "--foreground=" + spec.get("color", "#000000")[1:]])
        with Image.open(BytesIO(png)) as im:
            right, bottom = max(right, a+im.width), max(bottom, b+im.height)
            if (right-left)*(bottom-top) > 32000000:
                raise ValueError("artwork exceeds 32 megapixels")
            placed.append((a, b, im.convert("RGBA")))
    if not placed:
        raise ValueError("no visible outlines in artwork")
    canvas = Image.new("RGBA", (right-left, bottom-top))
    for a, b, image in placed:
        canvas.alpha_composite(image, (a-left, b-top))
    for item in records:
        item["origin"][0] -= left
        item["origin"][1] -= top
    canvas.save(dest / "atlas.png")
    data = dict(text=step["charset"], fonts=[p.name for p in fonts], direction=direction,
                settings=spec, pixels_per_em=size, size=canvas.size, baseline=[-left, -top],
                advance=[x, y], glyphs=records)
    (dest / "atlas.json").write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return dest / "atlas.png"
