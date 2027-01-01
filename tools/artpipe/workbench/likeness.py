"""What the surface of a part looks like in numbers, and a flat swatch brought to the same numbers and laid round the part.

For each scale, from one picture pixel upwards, `Seen` tells
  contrast   how much the logarithm of the light varies
  direction  how much faster it changes across the direction than along it, 1 being no direction at all
  lines      the share that is left when it is averaged along the direction: the rest is spots, stains and wear
  dark       the skew: below 0 the marks are dark on lighter ground, above 0 light on darker ground
Nothing here is a setting. A place seen too slantingly to show a scale does not count for it."""
import numpy as np
from scipy import ndimage

LUMA = np.array([.2126, .7152, .0722])
SCALES = np.array([.8, 1.6, 3.2, 6.4, 12.8])        # picture pixels
CELL = .6                                           # picture pixels a cell of a sheet is wide


def axes_along(way, points):
    """Three columns: the wider way across, the thinner one, along."""
    way = np.asarray(way, float) / np.linalg.norm(way)
    x = np.eye(3)[np.abs(way).argmin()]
    x = x - way * (x @ way)
    x /= np.linalg.norm(x)
    y = np.cross(way, x)
    q = points @ np.stack([x, y], 1)
    _, turn = np.linalg.eigh(np.cov(q.T)) if len(q) > 3 else (None, np.eye(2))
    out = np.column_stack((np.stack([x, y], 1) @ turn[:, ::-1], way))
    out[:, 1] *= np.sign(np.linalg.det(out))
    return out


class Laid:
    """The points of one part laid out round its direction: `u` runs round it over top, edge, underside and edge, `s` along it.
    The two cut ends lie apart, `u` and `s` being the two ways across."""

    def __init__(self, points, normals, way, round_at=None):
        self.frame = axes_along(way, points[::max(1, len(points) // 5000)])
        q, n = points @ self.frame, normals @ self.frame
        self.low, self.high = q.min(0), q.max(0)
        self.end = np.abs(n[:, 2]) > .8
        wide, thick, _ = self.high - self.low
        if round_at is not None:
            at = np.asarray(round_at, float) @ self.frame
            r = np.hypot(q[:, 0] - at[0], q[:, 1] - at[1])
            self.about = 2 * np.pi * float(np.median(r[~self.end])) if (~self.end).any() else 1.
            u, self.near_edge = (np.arctan2(q[:, 1] - at[1], q[:, 0] - at[0]) / (2 * np.pi) + .5) * self.about, None
            self.side = np.zeros(len(q), int)
        else:
            self.about = 2 * (wide + thick)
            x, y = q[:, 0] - self.low[0], q[:, 1] - self.low[1]
            each = np.stack([x, wide + y, 2 * wide + thick - x, self.about - y], 1)
            face = np.stack([-n[:, 1], n[:, 0], n[:, 1], -n[:, 0]], 1)
            order = np.argsort(-face, axis=1)[:, :2]
            self.side = order[:, 0]
            u, other = np.take_along_axis(each, order, 1).T
            top, second = np.take_along_axis(face, order, 1).T
            # Near an edge both faces' places count, so nothing breaks off there.
            self.near_edge = (other, np.clip(.5 - (top - second) / .5, 0, .5))
        self.u, self.s = u, q[:, 2] - self.low[2]
        self.across = q[:, :2] - self.low[:2]

    def places(self, end):
        return (self.across[:, 0], self.across[:, 1], (np.abs(self.high[:2] - self.low[:2]))) if end else (self.u, self.s, None)


class Sheet:
    """Values of some points on even cells, one layer for each side."""

    def __init__(self, laid, cell, end=False):
        u, s, _ = laid.places(end)
        self.use = laid.end if end else ~laid.end
        layer = (laid.side if not end else (laid.u * 0).astype(int)) * self.use
        self.u, self.s = np.maximum((u / cell).astype(int), 0), np.maximum((s / cell).astype(int), 0)
        self.shape = (layer.max() + 1, self.u.max() + 1, self.s.max() + 1)
        self.key = np.ravel_multi_index((layer, self.u, self.s), self.shape)

    def __call__(self, values, good):
        good = good & self.use
        n = np.prod(self.shape)
        total = np.bincount(self.key[good], minlength=n)
        value = np.bincount(self.key[good], values[good], n) / np.maximum(total, 1)
        return value.reshape(self.shape), (total > 0).reshape(self.shape)


def blurred(value, weight, width):
    width = (0, *np.broadcast_to(width, 2)) if value.ndim == 3 else width
    w = ndimage.gaussian_filter(weight, width)
    return ndimage.gaussian_filter(value * weight, width) / np.maximum(w, 1e-3), w


class Seen:
    """Sums over any number of sheets, and what they tell."""

    def __init__(self):
        self.count = np.zeros(len(SCALES))
        self.sums = np.zeros((len(SCALES), 6))

    def add(self, value, known, clear=None, counts=1.):
        """`clear` is how fine a place is resolved: 1 seen straight on, .5 seen at a slant that halves it. `counts` is the weight of the sheet."""
        weight = known.astype(float)
        for k, scale in enumerate(SCALES):
            width = scale / CELL * .5
            fine, _ = blurred(value, weight, width)
            broad, held = blurred(value, weight, 2 * width)
            band = np.where(known, fine - broad, 0)
            use = known & (held > .72)
            if clear is not None:
                use &= clear > min(.9, 1.1 / max(scale, 1.))
            if use.sum() < 60 * max(1, width) ** 2:         # too few marks of this size to speak for the material
                continue
            band = band - band[use].mean()
            step = max(1, round(width))
            moved = [np.roll(band, step, axis) - band for axis in (-2, -1)]
            both = [use & np.roll(use, step, axis) for axis in (-2, -1)]
            along, there = blurred(band, use.astype(float), (0, 5 * width))
            lined = use & (there > .3)
            self.count[k] += counts * use.sum()
            self.sums[k] += counts * np.array(((band[use] ** 2).sum(), *(use.sum() * (m[b] ** 2).mean() if b.any() else 0 for m, b in zip(moved, both)),
                             use.sum() * (along[lined] ** 2).mean() if lined.any() else 0, (band[use] ** 3).sum(), 0))
        return self

    def told(self):
        n, s = np.maximum(self.count, 1), self.sums
        spread = np.sqrt(s[:, 0] / n)
        held = self.count > 0
        return {"held": held, "contrast": np.where(held, spread, np.nan), "direction": np.where(held, np.sqrt(s[:, 1] / np.maximum(s[:, 2], 1e-12)), np.nan),
                "lines": np.where(held, s[:, 3] / np.maximum(s[:, 0], 1e-12), np.nan), "dark": np.where(held, s[:, 4] / n / np.maximum(spread, 1e-9) ** 3, np.nan)}


def measured(rows, pixel, end=False):
    """Of alike parts: each row has `laid`, `value` (n, 3), `good` and `clear`."""
    seen, straight = Seen(), Seen()
    sheets = [(row, Sheet(row["laid"], CELL * pixel, end)) for row in rows]
    # Top and underside of a board are alike, and so are its two edges. Each pair counts as much as it has surface, not as
    # much of it as the picture happens to show.
    for pair in (0, 1):
        alike = [((row["laid"].side % 2 == pair) | end) & sheet.use for row, sheet in sheets]
        shown = sum((row["good"] & some).sum() for some, (row, _) in zip(alike, sheets))
        if not shown or (end and pair):
            continue
        counts = sum(some.sum() for some in alike) / shown
        for some, (row, sheet) in zip(alike, sheets):
            good = row["good"] & some
            if not good.any():
                continue
            value, known = sheet(row["value"] @ LUMA, good)
            clear = sheet(row["clear"], good)[0] if row.get("clear") is not None else None
            seen.add(value, known, clear, counts)
            if clear is not None:
                straight.add(value, known & (clear > .6), clear, counts)
    told, front = seen.told(), straight.told()
    # Fine marks show only where a face is seen straight on. If that place is rougher or calmer than the whole at the scales
    # both show, it is so at the fine ones too, and the whole is what counts.
    fair = told["held"] & front["held"] & (seen.count > 1.3 * straight.count)
    if fair.any():
        ratio = np.exp(np.log(told["contrast"][fair] / front["contrast"][fair]).mean())
        told["contrast"] = np.where(np.arange(len(SCALES)) < np.flatnonzero(fair)[0], told["contrast"] * ratio, told["contrast"])
    return told


def evened(value, whole, gain):
    """A flat picture (h, w, 3) with the strength of its marks changed scale by scale; `whole` tells where the part lies on it."""
    weight = whole.astype(float)
    out, last = np.zeros_like(value), value
    for k in range(len(SCALES) + 1):
        width = SCALES[min(k, len(SCALES) - 1)] / CELL * .5 * (2 if k == len(SCALES) else 1)
        soft = np.stack([blurred(value[..., c], weight, width)[0] for c in range(value.shape[2])], -1)
        out, last = out + (last - soft) * gain[max(k - 1, 0)], soft
    return out + last * gain[-1]


def apart(a, b):
    """How far two sets of numbers lie apart, as the mean factor between them over the scales both hold: 1 is the same."""
    out = {}
    for key in ("contrast", "direction", "lines"):
        both = a["held"] & b["held"]
        out[key] = round(float(np.exp(np.abs(np.log(np.maximum(a[key][both], 1e-6) / np.maximum(b[key][both], 1e-6))).mean())), 2) if both.any() else None
    return out


def plain(told):
    return {k: [None if np.isnan(x) else round(float(x), 3) for x in v] for k, v in told.items() if k != "held"}


def filled(want):
    """Scales that nothing holds take the numbers of the nearest one that is held."""
    if not want["held"].any():
        return None
    near = np.abs(np.arange(len(SCALES))[:, None] - np.flatnonzero(want["held"])[None]).argmin(1)
    at = np.flatnonzero(want["held"])[near]
    return {k: v[at] for k, v in want.items()}


def bands_of(f, width):
    return np.stack([np.exp(-2 * (np.pi * f * a) ** 2) - np.exp(-2 * (np.pi * f * 2 * a) ** 2) for a in width])


def upright(swatch):
    """Marks seen at a slant lie stretched towards the eye. A direction has two like sides, so what leans to one of them is evened out."""
    waves = np.fft.fft2(swatch, axes=(0, 1))
    power = np.fft.fftshift(np.abs(waves @ LUMA) ** 2)
    power = ndimage.gaussian_filter(power, [max(1.5, .012 * n) for n in power.shape], mode="wrap")
    power = np.fft.ifftshift(power)
    other = np.roll(power[::-1], 1, 0)          # the same wave leaning the other way
    gain = np.clip(np.sqrt((power + other) / 2 / np.maximum(power, 1e-12)), .3, 3)
    return np.fft.ifft2(waves * gain[..., None], axes=(0, 1)).real


def matched(swatch, want, turns=20):
    """The swatch, (across, along, 3) in cells, with contrast and direction of `want` at every scale. Each wave keeps its place and
    only changes its strength, so spots stay spots. What the pieces hardly hold is not blown up: it would look like chisel marks."""
    want = filled(want)
    swatch = upright(swatch - swatch.mean((0, 1)))
    if want is None:
        return swatch
    h, w = swatch.shape[:2]
    fu, fs = np.meshgrid(np.fft.fftfreq(h), np.fft.rfftfreq(w), indexing="ij")
    f = np.hypot(fu, fs)
    across = np.where(f > 0, (fu / np.maximum(f, 1e-9)) ** 2, .5)
    width = SCALES / CELL * .5
    plain_bands = bands_of(f, width)
    part = plain_bands ** 2
    part /= np.maximum(part.sum(0), 1e-12)
    waves, gain = np.fft.rfft2(swatch, axes=(0, 1)), np.zeros((2, len(SCALES)))
    drop = np.exp(-2 * (np.pi * f * 3 * width[-1]) ** 2)            # what is broader than all scales is tone, not surface
    # The same numbers as `Seen` gives, read from the waves: no picture is needed for that.
    power = np.abs(waves @ LUMA) ** 2 * (1 - drop) ** 2 * np.where((fs == 0) | (fs == .5), 1, 2) / (h * w) ** 2
    step = np.maximum(1, np.round(width))
    turned = [np.stack([4 * np.sin(np.pi * g * d) ** 2 for d in step]) for g in (fu, fs)]
    shape = np.ones_like(f)
    for _ in range(turns):
        shape = np.exp(np.tensordot(gain[0], part, 1) + np.tensordot(gain[1], part, 1) * (across - .5))
        bands = (plain_bands * shape) ** 2 * power
        contrast = np.sqrt(bands.sum((1, 2)))
        direction = np.sqrt((bands * turned[0]).sum((1, 2)) / np.maximum((bands * turned[1]).sum((1, 2)), 1e-18))
        gain[0] = np.clip(gain[0] + .8 * np.log(want["contrast"] / np.maximum(contrast, 1e-6)), -2.5, 1.)
        gain[1] = np.clip(gain[1] + 1.2 * np.log(np.maximum(want["direction"], .2) / np.maximum(direction, 1e-6)), -4, 4)
    out = np.fft.irfft2(waves * ((1 - drop) * shape)[..., None], (h, w), axes=(0, 1))
    return out


def taken(swatch, u, s, cell):
    """The swatch at places in mm. Past its rim it starts again, blended over its last tenth."""
    out = 0.
    size = np.array(swatch.shape[:2])
    lap = np.maximum(size // 10, 2)
    turn = size - lap
    at = [np.asarray(v) / cell for v in (u, s)]
    for i in (0, 1):
        for j in (0, 1):
            place, weight = [], 1.
            for v, n, l, second in zip(at, turn, lap, (i, j)):
                v = v % n
                if second:
                    weight = weight * np.sqrt(np.clip(1 - v / l, 0, 1))
                    place.append(np.minimum(v + n, n + l - 1))
                else:
                    weight = weight * np.sqrt(np.clip(v / l, 0, 1))
                    place.append(v)
            if not np.any(weight):
                continue
            out = out + weight[:, None] * np.stack([ndimage.map_coordinates(swatch[..., c], place, order=1, mode="nearest") for c in range(swatch.shape[2])], -1)
    return out


def laid_round(laid, swatch, end_swatch, cell, start):
    """The swatch on every point of a part. `start` moves it, so alike parts are cut from different places."""
    u, s = laid.u + start[0], laid.s + start[1]
    if laid.near_edge is None:              # round: the end of the turn blends into its beginning
        lap = .12 * laid.about
        w = np.clip((laid.u - laid.about + lap) / lap, 0, 1)
        out = np.sqrt(1 - w)[:, None] * taken(swatch, u, s, cell)
        some = w > 0
        out[some] += np.sqrt(w[some])[:, None] * taken(swatch, u[some] - laid.about, s[some], cell)
    else:
        other, w = laid.near_edge
        out = taken(swatch, u, s, cell)
        some = w > .01
        both = np.sqrt((1 - w[some]) ** 2 + w[some] ** 2)[:, None]
        out[some] = (out[some] * (1 - w[some])[:, None] + taken(swatch, other[some] + start[0], s[some], cell) * w[some][:, None]) / both
    if laid.end.any():
        out[laid.end] = taken(end_swatch, laid.across[laid.end, 0] + start[1], laid.across[laid.end, 1] + start[0], cell)
    return out


def quilt(rows, size, cell, piece, *, seed=17):
    """A flat swatch, (across, along) in mm, of pieces of the seen surface laid beside each other along the direction, never stretched.
    `rows` are parts as `patches.continue_detail` takes them. Returns (swatch in cells, what was used)."""
    from workbench import patches
    across, along = (int(np.ceil(v / cell)) for v in size)
    a, b = np.meshgrid(np.arange(across) * cell, np.arange(along) * cell, indexing="ij")
    points, n = np.column_stack((a.ravel(), np.zeros(a.size), b.ravel())), a.size
    flat = {"points": points, "normals": np.tile((0., 1., 0.), (n, 1)), "grain": np.array([0., 0., 1.]), "second": np.array([1., 0., 0.]),
            "detail": np.zeros((n, 3)), "known": np.zeros(n, bool), "source": np.zeros(n, bool), "place": np.zeros((n, rows[0]["place"].shape[1]))}
    rows = [{**r, "known": np.ones(len(r["points"]), bool), "place": np.zeros_like(r["place"])} for r in rows]
    made, told = patches.continue_detail([flat] + rows, piece, cell, seed=seed)
    return made[0].reshape(across, along, 3).astype(float), told


def wear(laid, value, good, pixel):
    """The seen values less everything broader than the scales counted: (n, 3), 0 where nothing is seen."""
    out = np.zeros_like(value)
    for end in (False, True):
        sheet = Sheet(laid, CELL * pixel, end)
        if (good & sheet.use).sum() < 60:
            continue
        for c in range(value.shape[1]):
            flat, known = sheet(value[:, c], good)
            broad, _ = blurred(flat, known.astype(float), 1.5 * SCALES[-1] / CELL * .5)
            here = good & sheet.use
            out[here, c] = value[here, c] - broad.reshape(-1)[sheet.key[here]]
    return out


def loudness(laid, detail, good, width, pixel):
    """How strong the detail is round about each point, over `width` mm."""
    out = np.zeros(len(detail))
    for end in (False, True):
        sheet = Sheet(laid, CELL * pixel, end)
        here = good & sheet.use
        if here.sum() >= 60:
            flat, known = sheet((detail @ LUMA) ** 2, good)
            out[here] = blurred(flat, known.astype(float), width / (CELL * pixel))[0].reshape(-1)[sheet.key[here]]
    return np.sqrt(np.maximum(out, 0))


def from_picture(path):
    """A swatch drawn by a picture model, as logarithm of the light: along its height runs the direction."""
    from PIL import Image
    with Image.open(path) as image:
        image = image.convert("RGB")
        rgb = np.asarray(image, float) / 255
    light = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
    return np.log(np.maximum(light, .004)).transpose(1, 0, 2)
