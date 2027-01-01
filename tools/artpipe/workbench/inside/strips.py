"""One texture for many parts: named strips, painted as colour and height, saved as colour, gloss and normal maps.

    import quads as q, strips
    s = strips.Strips(1024, {"wood": (1000, 200), "rope": (500, 60)}, runs=["wood", "rope"])
    s.fill("wood", "#7a5230", rough=.7, cloud=.3, grain=.5)
    s.marks("wood", lambda d, w, h: d.line([(0, h / 2), (w, h / 2)], fill=255, width=3), height=-2)      # a cut seam
    s.fill("rope", "#8a7450", rough=.9)
    s.save("maps")
    q.write("model.glb", {"post": q.turned([(0, 0), (5, 0), (5, 60), (0, 60)], 24, strip=s["wood"], repeat=2)}, {"*": {"maps": "maps"}})

Alike parts take the same strip and so share its pixels. Paint only what is too small to change the outline.
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt, gaussian_filter

GAP = 4         # pixels kept free round every strip and filled with its edge


def rgb(text):
    return np.array([int(text[i:i + 2], 16) for i in (1, 3, 5)], np.float32) / 255


class Strips:
    def __init__(self, size, sizes, runs=(), seed=17):
        """`sizes` {name: (wide, high)} in pixels. Strips named in `runs` go on without a seam from right to left."""
        unknown = set(runs) - set(sizes)
        if unknown:
            raise ValueError(f"no strip is called {', '.join(sorted(unknown))}")
        self.size, self.runs, self.box, self.rng = size, set(runs), {}, np.random.default_rng(seed)
        x = y = shelf = 0
        for name, (wide, high) in sorted(sizes.items(), key=lambda s: -s[1][1]):
            w, h = wide + 2 * GAP, high + 2 * GAP
            if x + w > size:
                x, y, shelf = 0, y + shelf, 0
            if w > size or y + h > size:
                raise ValueError(f"{name} does not fit: take a larger texture or smaller strips")
            self.box[name], x, shelf = (x + GAP, y + GAP, x + GAP + wide, y + GAP + high), x + w, max(shelf, h)
        self.color, self.height = np.full((size, size, 3), .5, np.float32), np.zeros((size, size), np.float32)
        self.rough, self.metal, self.dark = np.full((size, size), .6, np.float32), np.zeros((size, size), np.float32), np.zeros((size, size), np.float32)

    def __getitem__(self, name):
        """The strip as shares of the texture, for `strip=` of a mesh."""
        return tuple(v / self.size for v in self.box[name])

    def part(self, name):
        x0, y0, x1, y1 = self.box[name]
        return (slice(y0, y1), slice(x0, x1)), y1 - y0, x1 - x0

    def clouds(self, high, wide, down, right, layers=4):
        """Soft noise from 0 to 1 that goes on from right to left. `down` and `right` are the size of a cloud in pixels."""
        out, weight, total = np.zeros((high, wide), np.float32), 1., 0.
        for i in range(layers):
            rows, cols = max(2, int(high / down * 2 ** i) + 2), max(3, int(wide / right * 2 ** i))
            grid, y, x = self.rng.random((rows, cols)), np.linspace(0, rows - 1, high), np.arange(wide) / wide * cols
            a, b = np.minimum(y.astype(int), rows - 2), x.astype(int) % cols
            fy, fx = (y - a)[:, None], (x - x.astype(int))[None]
            fy, fx, c = fy * fy * (3 - 2 * fy), fx * fx * (3 - 2 * fx), (b + 1) % cols
            out += weight * ((grid[a][:, b] * (1 - fx) + grid[a][:, c] * fx) * (1 - fy) + (grid[a + 1][:, b] * (1 - fx) + grid[a + 1][:, c] * fx) * fy)
            weight, total = weight / 2, total + weight
        return out / total

    def fill(self, name, color, rough=.6, metal=0., cloud=.2, grain=0.):
        """The ground of a strip. `cloud` is how much its brightness wanders, `grain` how strong fibres run to the right."""
        at, high, wide = self.part(name)
        soft = self.clouds(high, wide, max(8, high / 3), max(8, wide / 6))
        self.color[at] = rgb(color) * (1 + cloud * (2 * soft - 1))[..., None]
        self.rough[at], self.metal[at] = rough + .15 * cloud * (2 * soft - 1), metal
        if grain:
            line = np.abs((self.clouds(high, wide, 8, wide / 2) * 7) % 1 - .5) * 2
            self.color[at] *= (1 - grain * .5 * (1 - line))[..., None]
            self.height[at] += grain * line

    def marks(self, name, paint, height=2., color=None, rough=None, metal=None, soft=3.):
        """`paint(draw, wide, high)` marks places in white with a Pillow ImageDraw. They rise by `height` pixels, or sink if it is
        negative, over an edge `soft` pixels wide, and may have a colour of their own."""
        at, high, wide = self.part(name)
        image = Image.new("L", (wide, high))
        paint(ImageDraw.Draw(image), wide, high)
        mask = np.asarray(image, np.float32) / 255
        rise = np.clip(distance_transform_edt(mask > .5) / max(soft, 1e-6), 0, 1) * mask
        self.height[at] += height * rise
        self.dark[at] = np.maximum(self.dark[at], np.clip(2 * gaussian_filter(mask, 4), 0, 1) * (1 - mask) * .5 if height > 0 else mask * .8)
        if color:
            self.color[at] = self.color[at] * (1 - mask[..., None]) + rgb(color) * mask[..., None]
        for field, value in ((self.rough, rough), (self.metal, metal)):
            if value is not None:
                field[at] = field[at] * (1 - mask) + value * mask

    def save(self, folder, dark=.7):
        """color.png, orm.png and normal.png. `dark` is how far hollows are darkened."""
        folder, size = Path(folder), self.size
        folder.mkdir(parents=True, exist_ok=True)
        color, orm, normal = np.full((size, size, 3), .5, np.float32), np.zeros((size, size, 3), np.float32), np.full((size, size, 3), (.5, .5, 1), np.float32)
        for name, (x0, y0, x1, y1) in self.box.items():
            at, _, _ = self.part(name)
            side = "wrap" if name in self.runs else "edge"
            wider = lambda a, n: np.pad(np.pad(a, ((n, n), (0, 0)) + ((0, 0),) * (a.ndim - 2), "edge"), ((0, 0), (n, n)) + ((0, 0),) * (a.ndim - 2), side)
            h, k = wider(self.height[at], 2 * GAP), 2 * GAP - GAP
            hollow = np.clip((gaussian_filter(h, 5) - h) * .2, 0, 1)
            ink = np.clip(np.maximum(wider(self.dark[at], 2 * GAP), hollow), 0, 1) * dark
            down, right = np.gradient(h)
            slope = np.stack([-right, down, np.ones_like(h)], -1)           # glTF: green looks up in the picture
            slope /= np.linalg.norm(slope, axis=-1, keepdims=True)
            cut, put = (slice(k, -k), slice(k, -k)), (slice(y0 - GAP, y1 + GAP), slice(x0 - GAP, x1 + GAP))
            color[put] = (wider(self.color[at], 2 * GAP) * (1 - ink[..., None]))[cut]
            orm[put] = np.stack([1 - ink, wider(self.rough[at], 2 * GAP) + .2 * ink, wider(self.metal[at], 2 * GAP)], -1)[cut]
            normal[put] = (slope * .5 + .5)[cut]
        for name, a in (("color", color), ("orm", orm), ("normal", normal)):
            Image.fromarray((np.clip(a, 0, 1) * 255 + .5).astype("u1")).save(folder / f"{name}.png", compress_level=4)
        (folder / "strips.json").write_text(json.dumps({"size": size, "strips": {n: list(self[n]) for n in self.box}}, indent=1))
        return str(folder)
