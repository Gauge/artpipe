"""CPU artwork for samples that need a prepared layer stack."""
import numpy as np
from PIL import Image, ImageDraw


def splash_layers(options, rng, out):
    """An original coastal lookout with independently movable paper-cut forms."""
    from layerset import LayerSet

    width, height = 896, 504
    size = width, height
    sky_top = rng.choice(((25, 41, 67), (36, 43, 72), (31, 51, 73)))
    sky_low = rng.choice(((237, 151, 108), (240, 167, 111), (210, 148, 129)))
    gradient = np.linspace(sky_top, sky_low, height).astype(np.uint8)
    sky = Image.fromarray(np.broadcast_to(gradient[:, None, :], (height, width, 3)).copy()).convert("RGBA")
    pen = ImageDraw.Draw(sky)
    sun = rng.randint(130, 213)
    pen.ellipse((sun - 46, 141, sun + 46, 233), fill="#ffcf96")
    pen.polygon([(0, 266), (76, 241), (128, 250), (230, 211), (350, 259),
                 (469, 217), (540, 266), (668, 232), (896, 260), (896, 504), (0, 504)], fill="#556784")
    pen.rectangle((0, 278, 896, 504), fill="#496b7e")
    for _ in range(45):
        y, x = rng.randrange(281, 471), rng.randrange(width)
        pen.line((x, y, x + rng.randrange(14, 70), y), fill=rng.choice(("#6e8b92", "#3b5e74", "#a19694")), width=2)
    pen.polygon([(350, 504), (441, 459), (528, 437), (620, 409),
                 (738, 398), (896, 414), (896, 504)], fill="#25394d")
    pen.line([(526, 441), (620, 415), (738, 405), (896, 419)], fill="#57707a", width=4)
    pole = rng.randrange(592, 638)
    pen.line((pole, 201, pole, 421), fill="#222f43", width=6)
    pen.ellipse((pole - 6, 195, pole + 6, 207), fill="#f0b774")
    pen.line((756, 421, 756, 337), fill="#222f43", width=7)
    pen.rounded_rectangle((737, 337, 775, 379), 7, fill="#222f43")
    pen.rectangle((743, 331, 769, 339), fill="#222f43")

    cloud = Image.new("RGBA", size)
    pen = ImageDraw.Draw(cloud)
    x = rng.randint(254, 330)
    pen.rounded_rectangle((x, 99, x + 206, 127), 14, fill="#9b9aad")
    pen.ellipse((x + 37, 70, x + 115, 121), fill="#9b9aad")
    pen.ellipse((x + 78, 82, x + 174, 128), fill="#a69eae")
    pen.rounded_rectangle((x + 51, 110, x + 194, 125), 6, fill="#bab1bb")

    banner = Image.new("RGBA", size)
    pen = ImageDraw.Draw(banner)
    tip = pole + rng.randint(113, 147)
    pen.polygon([(pole + 2, 211), (tip - 36, 190), (tip, 197), (tip - 20, 220),
                 (tip, 240), (tip - 44, 233), (pole + 2, 249)],
                fill=rng.choice(("#d56152", "#df834e", "#68afa9")))
    pen.line([(pole + 6, 219), (tip - 36, 197), (tip - 7, 203)], fill="#f7c18d", width=3)

    keeper = Image.new("RGBA", size)
    pen = ImageDraw.Draw(keeper)
    pen.polygon([(pole - 64, 320), (pole - 37, 307), (pole - 19, 325), (pole - 5, 383),
                 (pole - 18, 407), (pole - 75, 407), (pole - 68, 361)], fill="#17283c")
    pen.line([(pole - 39, 328), (pole - 21, 349), (pole + 1, 335)], fill="#deb078", width=10)
    pen.ellipse((pole - 60, 277, pole - 26, 320), fill="#a57263")
    pen.ellipse((pole - 72, 283, pole - 17, 299), fill="#243748")
    pen.polygon([(pole - 62, 284), (pole - 59, 269), (pole - 33, 267), (pole - 27, 287)], fill="#394f61")
    pen.line([(pole - 61, 404), (pole - 67, 424)], fill="#162638", width=11)
    pen.line([(pole - 27, 404), (pole - 16, 423)], fill="#162638", width=11)

    lantern = Image.new("RGBA", size)
    pen = ImageDraw.Draw(lantern)
    pen.rounded_rectangle((742, 343, 770, 371), 5, fill="#cd8b42")
    pen.ellipse((747, 346, 764, 367), fill="#ffc46e")
    stack = LayerSet(*size, profile="scene")
    stack.add("shoreline", np.asarray(sky), role="background")
    for name, art in (("cloud", cloud), ("banner", banner), ("keeper", keeper), ("lantern", lantern)):
        stack.add(name, np.asarray(art))
    return stack.save(out, composite=False, masks=False)
