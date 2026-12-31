"""The join behind the viewer: how far it stands out, and what makes it go away."""
import numpy as np
from scipy import ndimage

LIMITS = {"join_colour": 1.4, "join_lines": 1.25}       # above these the join shows
ROWS, COLUMNS = 32, 128     # grid for the colour measure; the two bands at each pole are left out


def _tone(lab):
    """For each longitude and three widths, the step in colour that the slopes on both sides do not explain."""
    h, w = lab.shape[0] // ROWS, lab.shape[1] // COLUMNS
    grid = np.median(lab.reshape(ROWS, h, COLUMNS, w, 3).swapaxes(1, 2).reshape(ROWS, COLUMNS, h * w, 3), axis=2)[2:-2]
    total = np.cumsum(np.pad(grid, ((0, 0), (COLUMNS + 1, COLUMNS), (0, 0)), mode="wrap"), axis=1)
    at = COLUMNS + np.arange(COLUMNS)

    def mean(a, b):
        return (total[:, at + b] - total[:, at + a]) / (b - a)

    bend = np.linalg.norm(2 * grid - np.roll(grid, 1, axis=1) - np.roll(grid, -1, axis=1), axis=2) ** 2
    sums = np.cumsum(np.pad(bend, ((0, 0), (COLUMNS + 1, COLUMNS)), mode="wrap"), axis=1)

    def rough(start, end):
        """How uneven the colour is on both sides, without the blocks that touch the join."""
        a, b = start + 1, end
        both = sums[:, at + b] - sums[:, at + a] + sums[:, at - a] - sums[:, at - b]
        return np.sqrt(np.maximum(both, 0) / (2 * (b - a)))

    # The first width meets a plain edge. The others leave out the middle, where a blend hides the step.
    for gap, wide in ((0, 2), (1, 4), (5, 6)):
        near, far = (gap, gap + wide), (gap + wide, gap + 2 * wide)
        step = mean(*near) - mean(-near[1], -near[0])
        rise = (mean(*far) - mean(*near) + mean(-near[1], -near[0]) - mean(-far[1], -far[0])) / 2
        slope = rise * (2 * gap + wide) / wide
        size = np.linalg.norm(step, axis=2)
        rest = np.minimum(size, np.linalg.norm(step - slope, axis=2))
        # A join has the same step over many latitudes. Things in the picture differ from row to row.
        same = ndimage.uniform_filter1d(step * (rest / np.maximum(size, 1e-6))[..., None], 5, axis=0, mode="nearest")
        yield _against_the_rest(np.linalg.norm(same, axis=2), rough(near[0], far[1]), 75, .6, 2., 10)


def _lines(lab):
    """For each longitude, the detail on one side that has no counterpart at nearly the same height on the other."""
    h, w = lab.shape[:2]
    light = lab[..., 0] - ndimage.gaussian_filter1d(lab[..., 0], h / 64, axis=0)
    light = ndimage.uniform_filter1d(light, 2, axis=1, mode="wrap")
    # Close by for a plain cut, and further out because a blend makes the columns next to the join agree.
    for gap, reach in ((2, 3), (6, 8)):
        left, right = np.roll(light, gap, axis=1), np.roll(light, 1 - gap, axis=1)
        miss = np.min([ndimage.uniform_filter1d((left - np.roll(right, d, axis=0)) ** 2, 32, axis=0)
                       for d in range(-reach, reach + 1)], axis=0)[32:-32:16]
        yield _against_the_rest(np.sqrt(np.maximum(miss, 0)), 0, 90, 1., 1., 14)


def _against_the_rest(size, rough, share, weight, least, worst):
    """Rate each latitude against the same latitude all around, then take the mean of the `worst` ones."""
    usual = np.maximum(least, np.percentile(size, share, axis=1, keepdims=True) * weight + 2 * rough)
    return np.sort(np.minimum(size / usual, 3), axis=0)[-worst:].mean(axis=0)


def _rate(values, at=0):
    """How the value at the join compares with the 95th percentile of all other longitudes. Above 1 it stands out."""
    near = len(values) // 24
    others = np.delete(np.roll(values, -at), np.r_[0:near, len(values) - near:len(values)])
    return float(values[at] / max(1., np.percentile(others, 95)))


def profile(rgb):
    """Lists of values around the panorama, those for colour and those for lines."""
    from PIL import Image
    from checks import colour

    if rgb.shape[:2] != (512, 1024):                       # one size, so that the limits mean the same at any width
        how = Image.BOX if len(rgb) > 512 else Image.BILINEAR
        rgb = np.asarray(Image.fromarray(rgb[..., :3]).resize((1024, 512), how))
    lab = colour.srgb_to_lab(rgb).astype(np.float32)
    return list(_tone(lab)), list(_lines(lab))


def visible(rgb, around=0):
    """Rate the join by colour and by lines, the worst place within `around` of the width on each side."""
    tones, lines = profile(rgb)

    def worst(values):
        reach = round(len(values) * around)
        return max(_rate(values, at) for at in range(-reach, reach + 1))
    return {"join_colour": max(worst(v) for v in tones),
            "join_lines": max(worst(v[::4] if around else v) for v in lines)}


CUT = .8                                                 # share of the height a straight cut has to run through
DOUBT = .45                                             # above this the edge may be a cut through the sky alone
LEAN = 48                                               # columns it may move from the top to the bottom, of 1024


def cut(rgb, around=0):
    """Share of the height that one straight, nearly upright edge runs through, within `around` of the join.

    A model that draws the band anew may keep the cut and only move or tilt it. Between two similar fields the other
    measures hardly notice. Walls and struts are straight as well, so what stands elsewhere is taken off."""
    from PIL import Image
    from checks import colour

    if rgb.shape[:2] != (512, 1024):
        rgb = np.asarray(Image.fromarray(rgb[..., :3]).resize((1024, 512), Image.BOX if len(rgb) > 512 else Image.BILINEAR))
    lab = colour.srgb_to_lab(rgb).astype(np.float32)
    height, width = lab.shape[:2]
    side = np.cumsum(np.pad(lab, ((0, 0), (4, 3), (0, 0)), mode="wrap"), axis=1)
    x, y = np.arange(width), np.arange(height)
    step = np.linalg.norm(side[:, x + 6] - 2 * side[:, x + 3] + side[:, x], axis=2) / 3
    near = np.linalg.norm(lab - np.roll(lab, 1, axis=1), axis=2)
    usual = ndimage.uniform_filter1d(near, 41, axis=1, mode="wrap")
    sharp = np.minimum(near / np.maximum(usual * 2.5, 4) * (step > 5), 1)
    sharp = ndimage.maximum_filter1d(sharp, 3, axis=1, mode="wrap")
    best = np.zeros(width)
    for lean in range(-LEAN, LEAN + 1, 2):
        column = (x + np.round((y / height - .5) * lean).astype(int)[:, None]) % width
        rows = sharp[y[:, None], column].reshape(16, -1, width).mean(axis=1)[1:-1]
        best = np.maximum(best, (rows > .5).mean(axis=0))
    reach = round(width * around) + 2
    here = np.r_[best[:reach + 1], best[-reach:]].max()
    # The same height elsewhere means that the picture is built of uprights.
    return float(here - max(0, np.percentile(best[reach + 1:-reach], 99) - .5))


def spread(rgb, reach):
    """Share the broad difference in colour out over `reach` of the width on each side of the join, float in and out.

    Only what is even on both sides counts. A thing that ends at the join, or a wall that meets a window, is no
    difference in colour, and moving it would tint everything at that height."""
    height, width = rgb.shape[:2]
    n = round(width * reach)
    if not n:
        return rgb
    near = max(1, width // 64)
    last, first = rgb[:, -near:], rgb[:, :near]
    step = np.median(last, axis=1) - np.median(first, axis=1)
    tall = height // 16 + 1
    step = ndimage.median_filter(step, (tall, 1), mode="nearest")
    rough = np.sqrt((last.std(axis=1) ** 2 + first.std(axis=1) ** 2).mean(axis=1))
    rough = ndimage.uniform_filter1d(rough, tall, mode="nearest")
    size = np.abs(step).max(axis=1)
    trust = size ** 2 / (size ** 2 + rough ** 2 + 1e-6) * np.clip((96 - size) / 48, 0, 1)
    step = ndimage.gaussian_filter1d(step * trust[:, None], height / 128, axis=0, mode="nearest")
    t = np.arange(n) / n
    fade = (1 - t * t * (3 - 2 * t))[:, None]
    out = rgb.copy()
    out[:, :n] += step[:, None] / 2 * fade
    out[:, -1:-n - 1:-1] -= step[:, None] / 2 * fade
    return out


def shows(seen):
    """What gives the join away, from the result of `visible`."""
    return [name.removeprefix("join_") for name, limit in LIMITS.items() if seen[name] > limit]
