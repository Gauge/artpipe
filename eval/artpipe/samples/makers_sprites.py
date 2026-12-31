"""Makers of small drawn sprite inputs, all on the CPU."""
from PIL import Image, ImageDraw

K = 4  # drawn this much larger, then reduced


def doll(options, r, out):
    """One layer of a paper doll on a 256 px canvas, clear around it. The parts of all draws fit each other.
    Head: 128,72. Neck: 128,104. `part` is body, shirt, or hat; a shirt is grey, ready for a tint."""
    part = options.get("part", "body")
    image = Image.new("RGBA", (256 * K, 256 * K), (0, 0, 0, 0))
    d, line = ImageDraw.Draw(image), (38, 30, 36, 255)

    def ink(shape, where, fill, **more):
        getattr(d, shape)([tuple(v * K for v in p) for p in where], fill=fill, outline=line, width=3 * K, **more)

    def limb(points, fill, width):
        for w, colour in ((width + 6, line), (width, fill)):
            d.line([tuple(v * K for v in p) for p in points], fill=colour, width=w * K, joint="curve")
            for x, y in points:
                d.ellipse([(x - w / 2) * K, (y - w / 2) * K, (x + w / 2) * K, (y + w / 2) * K], fill=colour)

    if part == "body":
        skin = r.choice([(244, 206, 172), (214, 160, 118), (150, 100, 70), (104, 70, 52)])
        hair, cloth = tuple(r.randint(30, 190) for _ in range(3)), tuple(r.randint(40, 150) for _ in range(3))
        for side in (-1, 1):
            limb([(128 + 15 * side, 172), (128 + 19 * side, 226)], cloth, 20)
            ink("ellipse", [(128 + 23 * side - 17, 222), (128 + 23 * side + 17, 242)], (70, 52, 44))
            limb([(128 + 27 * side, 120), (128 + 46 * side, 146), (128 + 50 * side, 172)], skin, 14)
        ink("rounded_rectangle", [(102, 104), (154, 184)], cloth, radius=16 * K)
        ink("ellipse", [(92, 34), (164, 108)], hair)
        ink("ellipse", [(98, 42), (158, 108)], skin)
        ink("chord", [(96, 34), (160, 82)], hair, start=180, end=360)
        for x in (114, 142):
            d.ellipse([(x - 4) * K, 72 * K, (x + 4) * K, 82 * K], fill=line)
        d.arc([116 * K, 80 * K, 140 * K, 96 * K], 20, 160, fill=line, width=3 * K)
    elif part == "shirt":
        for side in (-1, 1):
            limb([(128 + 27 * side, 120), (128 + 43 * side, 142)], (190, 190, 190), 20)
        ink("rounded_rectangle", [(98, 104), (158, 178)], (225, 225, 225), radius=14 * K)
        d.line([(128 * K, 108 * K), (128 * K, 174 * K)], fill=(120, 120, 120), width=2 * K)
        for y in (122, 140, 158):
            d.ellipse([125 * K, (y - 3) * K, 131 * K, (y + 3) * K], fill=(90, 90, 90))
    else:
        a, b = (tuple(r.randint(50, 235) for _ in range(3)) for _ in range(2))
        style = r.choice(["wizard", "top", "cap"])
        if style == "cap":
            ink("chord", [(92, 20), (164, 92)], a, start=180, end=360)
            ink("rounded_rectangle", [(88, 50), (182, 62)], b, radius=5 * K)
        else:
            ink("polygon", [(100, 54), (r.randint(104, 150), 4), (156, 54)] if style == "wizard" else
                [(104, 54), (100, 8), (156, 8), (152, 54)], a)
            ink("rounded_rectangle", [(103, 42), (153, 54)], b, radius=2 * K)
            ink("ellipse", [(78, 48), (178, 64)], a)
    path = out / f"{part}.png"
    image.resize((256, 256), Image.Resampling.LANCZOS).save(path)
    return path


doll.repeats = True  # a doll has few looks. What is new in a sample is its palettes and sockets
