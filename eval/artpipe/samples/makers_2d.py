"""Makers for the 2D blocks: marks of wear and breaks, a flaw and the patch to repair it, and an inked drawing with flat colours."""
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

import samples_inputs


def wear(options, r, out):
    """Marks as large as the picture named by `on` and in its own colours. `part`: `worn` (grime in the corners, scratches),
    `cracks`, or `bite` (what to erase). Cracks start where the bite of the same picture is."""
    with Image.open(options["on"]) as image:
        base = image.convert("RGBA")
    rgba, part = np.asarray(base).astype(np.float32), options.get("part", "worn")
    rgb, solid, (h, w) = rgba[..., :3], rgba[..., 3] > 128, rgba.shape[:2]
    size, place = math.sqrt(max(solid.sum(), 1)), samples_inputs.rng(samples_inputs.digest(options["on"]), "break")
    ys, xs = np.nonzero(solid)
    middle = (xs.mean(), ys.mean()) if len(xs) else (w / 2, h / 2)

    def rim(angle):  # the outermost solid point in this direction
        spots = [(middle[0] + math.cos(angle) * d, middle[1] + math.sin(angle) * d) for d in range(int(math.hypot(w, h)))]
        return next(((x, y) for x, y in reversed(spots) if 0 <= x < w and 0 <= y < h and solid[int(y), int(x)]), middle)

    first = place.uniform(-2.7, -.45)
    breaks = [(rim(first), .2 * size), (rim(first + place.choice((-1, 1)) * place.uniform(1.6, 2.6)), .11 * size)]
    marks, light = Image.new("L", (w, h), 0), Image.new("L", (w, h), 0)
    pen = ImageDraw.Draw(marks)
    if part == "bite":
        for (x, y), reach in breaks:
            ring = [(x + math.cos(a) * reach * k, y + math.sin(a) * reach * k) for a, k in ((i * math.tau / 13, r.uniform(.65, 1.15)) for i in range(13))]
            pen.polygon(ring, 255)
        colour, alpha = np.zeros_like(rgb), np.asarray(marks, np.float32)
    elif part == "cracks":
        def crack(x, y, angle, length, width):
            while length > 0 and width > .4:
                step = r.uniform(.03, .07) * size
                nx, ny = x + math.cos(angle) * step, y + math.sin(angle) * step
                pen.line((x, y, nx, ny), 255, max(1, round(width)))
                ImageDraw.Draw(light).line((x + 1, y + 1, nx + 1, ny + 1), 150, max(1, round(width)))
                if r.random() < .35:
                    crack(nx, ny, angle + r.choice((-1, 1)) * r.uniform(.5, 1.1), length * .5, width * .6)
                x, y, length, width, angle = nx, ny, length - step, width * .9, angle + r.uniform(-.45, .45)

        for (x, y), reach in breaks:
            inward = math.atan2(middle[1] - y, middle[0] - x)
            for turn in (-.6, 0, .6):
                crack(x, y, inward + turn + r.uniform(-.2, .2), reach * 3.2, max(1.5, size * .014))
        dark, pale = np.asarray(marks, np.float32), np.asarray(light, np.float32)
        colour = np.where((dark >= pale)[..., None], rgb * .18, rgb * 1.1 + 40)
        alpha = np.maximum(dark, pale)
    else:
        noise = np.random.default_rng(r.randrange(2 ** 32))
        cloud = sum(k * np.asarray(Image.fromarray(noise.random((n, n)).astype(np.float32)).resize((w, h), Image.Resampling.BICUBIC)) for n, k in ((5, .6), (17, .4)))
        inside = np.asarray(Image.fromarray((solid * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(size * .07)), np.float32) / 255
        low = np.linspace(0, .3, h)[:, None]
        grime = np.clip((cloud + .8 * (1 - inside) + low - .54) * 2.4, 0, 1) * .8
        for _ in range(r.randint(9, 16)):
            x, y, angle, long = r.uniform(0, w), r.uniform(0, h), r.uniform(-.9, .3), r.uniform(.05, .22) * size
            pen.line((x, y, x + math.cos(angle) * long, y + math.sin(angle) * long), 255, max(1, round(size * .006)))
        for _ in range(r.randint(8, 13)):  # chips along the outline
            (x, y), reach = rim(r.uniform(-math.pi, math.pi)), r.uniform(.012, .035) * size
            pen.polygon([(x + math.cos(a) * reach * k, y + math.sin(a) * reach * k) for a, k in ((i * math.tau / 7, r.uniform(.6, 1.5)) for i in range(7))], 255)
        scratch = np.asarray(marks, np.float32) / 255
        colour = np.where((scratch > 0)[..., None], rgb * .7 + 85, rgb * .35 + np.array([40, 30, 20], np.float32))
        alpha = np.maximum(grime, scratch * .75) * 255
    image = np.dstack([colour, alpha * (rgba[..., 3] > 0)]).clip(0, 255).astype(np.uint8)
    Image.fromarray(image).save(out / f"{part}.png")
    return out / f"{part}.png"


def patch(options, r, out):
    """A selection: one white blob, a sixth to a third of the picture wide, in the middle of black.
    With `on` it lies over the flaw that `flaw` puts into the same picture."""
    if "on" in options:
        r = samples_inputs.rng(samples_inputs.digest(options["on"]), "flaw")
        with Image.open(options["on"]) as image:
            w, h = image.size
    else:
        w, h = options.get("size", [1024, 1024])
    image = Image.new("L", (w, h), 0)
    size, phase = r.uniform(.08, .16) * min(w, h), r.uniform(0, math.tau)
    cx, cy = r.uniform(.4, .6) * w, r.uniform(.4, .6) * h
    ImageDraw.Draw(image).polygon([
        (cx + size * (1 + .2 * math.sin(3 * a + phase)) * math.cos(a), cy + size * (1 + .2 * math.sin(3 * a + phase)) * math.sin(a))
        for a in (i * math.tau / 90 for i in range(90))], 255)
    image.save(out / "patch.png")
    return out / "patch.png"


def middle(options, r, out):
    """A selection over the thing in the middle of the picture named by `on`: a soft-cornered field, `share` of its width and height."""
    with Image.open(options["on"]) as image:
        w, h = image.size
    wide, high = options.get("share", [.6, .66])
    box = (w * (.5 - wide / 2), h * (.5 - high / 2), w * (.5 + wide / 2), h * (.5 + high / 2))
    image = Image.new("L", (w, h), 0)
    ImageDraw.Draw(image).rounded_rectangle(box, .2 * min(w * wide, h * high), fill=255)
    image.save(out / "middle.png")
    return out / "middle.png"


def flaw(options, r, out):
    """The picture named by `on` with a real fault in its patch: a torn hole that shows a wrong piece of the picture, with scratches across it."""
    with Image.open(options["on"]) as image:
        base = image.convert("RGB")
    with Image.open(patch(options, r, out)) as image:
        inside = image.filter(ImageFilter.MinFilter(9))
    left, top, right, bottom = inside.getbbox()
    w, h = right - left, bottom - top
    pen, hole = ImageDraw.Draw(marks := Image.new("L", base.size, 0)), Image.new("L", base.size, 0)
    ring = [(left + w * (.5 + math.cos(a) * q), top + h * (.5 + math.sin(a) * q)) for a, q in ((i * math.tau / 26, r.uniform(.2, .36)) for i in range(26))]
    ImageDraw.Draw(hole).polygon(ring, 255)
    for _ in range(r.randint(5, 8)):
        x, y, a = left + w * r.uniform(.25, .75), top + h * r.uniform(.25, .75), r.uniform(0, math.pi)
        pen.line([(x - math.cos(a) * w * .5, y - math.sin(a) * h * .5), (x + math.cos(a) * w * .5, y + math.sin(a) * h * .5)], 255, max(2, w // 60))
    wrong = base.transpose(Image.Transpose.ROTATE_180).effect_spread(max(4, w // 12))
    wrong = Image.blend(wrong, Image.new("RGB", base.size, samples_inputs.colour(r, "dye")), .35)
    for shape, look in ((hole, wrong), (marks, Image.new("RGB", base.size, "#E8E4DA"))):
        base.paste(look, mask=Image.composite(shape, Image.new("L", base.size, 0), inside))
    base.save(out / "flaw.png")
    return out / "flaw.png"


def inked(options, r, out):
    """A comic figure of closed shapes: even black outlines, one flat colour in each shape, clear ground."""
    w, h = options.get("size", [512, 512])
    k, line = 3, max(4, round(min(w, h) * .012))
    image = Image.new("RGBA", (w * k, h * k), (0, 0, 0, 0))
    d = ImageDraw.Draw(image)

    def part(x, y, rx, ry, tone):
        wave, phase = r.uniform(0, .12), r.uniform(0, math.tau)
        ring = [((x + rx * (1 + wave * math.sin(3 * a + phase)) * math.cos(a)) * w * k,
                 (y + ry * (1 + wave * math.sin(3 * a + phase)) * math.sin(a)) * h * k)
                for a in (i * math.tau / 120 for i in range(120))]
        d.polygon(ring, tone)
        d.line(ring + ring[:2], (12, 10, 14, 255), line * k, joint="curve")

    fur, shirt, legs = (samples_inputs.colour(r, f) for f in (r.choice(["wood", "sand", "stone"]), "cloth", r.choice(["water", "leaf"])))
    for side in (-1, 1):
        part(.5 + side * r.uniform(.12, .16), .84, .07, .1, legs)
        part(.5 + side * r.uniform(.22, .28), .55, .08, r.uniform(.12, .17), shirt)
    part(.5, .62, r.uniform(.16, .22), .22, shirt)
    part(.5, .66, .09, .11, samples_inputs.colour(r, "sand"))
    for side in (-1, 1):
        part(.5 + side * r.uniform(.12, .17), .14, .05, .08, fur)
    part(.5, .27, r.uniform(.16, .21), .17, fur)
    for side in (-1, 1):
        part(.5 + side * .07, .25, .035, .045, samples_inputs.colour(r, "ui_light"))
    part(.5, .35, r.uniform(.04, .09), .025, samples_inputs.colour(r, "brick"))
    image.resize((w, h), Image.Resampling.LANCZOS).save(out / "inked.png")
    return out / "inked.png"
