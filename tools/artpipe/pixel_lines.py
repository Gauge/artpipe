"""Drawn lines on a pixel grid: a dark line that runs through a cell wins or loses the cell, and never mixes into it.

Only for a cutout with a line drawn along its silhouette. Everything else keeps the plain vote of `transform_grid`."""

LEAST_CELL = 4          # px of the source in a cell; below this a line has no inside to measure
LARGE = 1536            # px of the longer side; a larger picture is measured on every second (third, ...) pixel
RING = (.003, .004, .005, .006, .008)   # depths inside the silhouette where a drawn line lies, as shares of the subject
EVEN, DARKER = .09, .2  # Oklab: 80 % of the ring lies this near its middle colour; it is this much darker than what follows
DEPTH = .18             # a line pixel is this much darker (Oklab L) than what lies on both sides of it
WINS, HOLDS, FULL = .4, .35, .75    # share of a cell: a line wins it, a winning line keeps it, a dark thing takes it alone
SPLIT = .55             # a line that crosses from one row of cells to the next fills this much of the two together
LIKE = .12              # Oklab: this near to the outline's colour a pixel at the picture's border belongs to it
APART = .1              # Oklab: outlines whose colours differ this much are two outlines
SECOND = .1             # of the rim: a second outline has at least this much of it
MANY = 4                # outlines of different colours told apart
CLOSE = .15             # Oklab: how much worse a neighbour's colour may fit a mixed cell beside the line


def reduced(rgba, grid):
    """The picture and its even grid at up to LARGE px: lines are measured as shares of a cell, a cell needs no more pixels."""
    step = min(-(-max(rgba.shape[:2]) // LARGE), int(min(grid["cell_w"], grid["cell_h"]) // 12))
    if step < 2:
        return rgba, grid
    small = rgba[step // 2::step, step // 2::step]
    return small, {**grid, "cell_w": small.shape[1] / grid["w"], "cell_h": small.shape[0] / grid["h"], "offset_x": 0, "offset_y": 0}


def _look(rgba, threshold):
    """(on, solid, rgb): the subject, its pixels whose colour can be trusted, and the colours with the rest filled from
    the nearest of those. Only the outermost soft pixels are distrusted: a line may itself be soft or see-through."""
    import numpy as np
    from scipy import ndimage

    on = rgba[..., 3] >= threshold
    solid = on & ((rgba[..., 3] >= 250) | ndimage.binary_erosion(on, np.ones((3, 3)), border_value=1))
    if not solid.any():
        return on, solid, rgba[..., :3]
    nearest = ndimage.distance_transform_edt(~solid, return_distances=False, return_indices=True)
    return on, solid, rgba[..., :3][tuple(nearest)]


def _framed(on, lab, tones, cell):
    """`on` with one row of pixels around it. Where the subject runs on beyond the border it is on there too; where its
    own line lies along the border, or nothing does, there is an outside."""
    import numpy as np

    out = np.pad(on, 1)
    for turn in range(4):
        side, colours, frame = np.rot90(on, turn), np.rot90(lab, turn), np.rot90(out, turn)    # views
        ends = side[0]
        if tones is not None:
            row = colours[:max(2, int(WINS * cell))]
            line = np.min([np.linalg.norm(row - tone, axis=-1) for tone in tones], axis=0) <= LIKE
            touched = line[:2].any(0)
            if (ends & ~touched).sum() >= cell / 2:     # cut off here: a line that only slants out through the border
                touched = line.mean(0) >= .9            # is no line along it
            ends = ends & ~touched
        frame[0, 1:-1] = ends
    return out


def drawn_outline(rgba, threshold=128):
    """Oklab colours of the line drawn along the silhouette: one, up to MANY for things with outlines of
    their own, or none. The rim is even in each colour and darker than what lies inside of it there."""
    import numpy as np
    from scipy import ndimage
    from checks import colour

    on, solid, rgb = _look(rgba, threshold)
    if on.all() or not solid.any():
        return []
    ys, xs = np.nonzero(on)
    size = max(np.ptp(ys), np.ptp(xs)) + 1
    lab = colour.srgb_to_oklab(rgb, scale="byte")
    depth = ndimage.distance_transform_edt(_framed(on, lab, None, 1))[1:-1, 1:-1]
    inner = (depth > .02 * size) & (depth < .08 * size)
    rings = [ring for share in RING if (ring := np.abs(depth - max(share * size, 2.)) <= 1).sum() >= 8]

    def even(count):
        """The colours of the most even ring, taken as this many outlines."""
        best = None
        for ring in rings:
            tones = lab[ring]
            parts = _own_colours(tones, .5 if count == 2 else .8, count) if count > 1 else [np.arange(len(tones))]
            if count > 1 and (len(parts) < 2 or min(map(len, parts)) < SECOND * len(tones)):
                continue
            middles = np.array([np.median(tones[part], axis=0) for part in parts])
            away = np.linalg.norm(tones[:, None] - middles, axis=-1)
            spread = float(np.quantile(away.min(axis=1), .8))
            if best is None or spread < best[0]:
                best = spread, middles, ring, away.argmin(axis=1)
        if best is None or best[0] > EVEN:
            return []
        _, middles, ring, whose = best
        owner = np.zeros(on.shape, np.int8)
        owner[ring] = whose
        owner = owner[tuple(ndimage.distance_transform_edt(~ring, return_distances=False, return_indices=True))][inner]
        for k, tone in enumerate(middles):
            inside = lab[inner, 0][owner == k]
            if not len(inside) or np.median(inside) - tone[0] < DARKER:
                return []
        return list(middles)

    return next((found for count in range(MANY, 0, -1) if (found := even(count))), [])


def _line_pixels(lightness, on, framed, cell):
    """Pixels of dark lines up to about one and a half cells wide; the outside of the subject counts as light. Beyond the
    border the picture goes on as it ends, unless `framed` says that the outside begins there."""
    import cv2
    import numpy as np

    disc = lambda d: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(d) | 1,) * 2)  # noqa: E731
    pad = int(2 * cell) + 2
    height, width = on.shape
    rows, cols = np.clip(np.arange(-1, height + 1), 0, height - 1), np.clip(np.arange(-1, width + 1), 0, width - 1)
    light = np.pad(np.where(framed, lightness[np.ix_(rows, cols)], 1.), pad - 1, mode="edge").astype(np.float32)
    around = cv2.morphologyEx(light, cv2.MORPH_CLOSE, disc(1.6 * cell))[pad:-pad, pad:-pad]
    core = cv2.erode(light, disc(cell / 2))[pad:-pad, pad:-pad]
    dark = around - lightness
    return (dark > DEPTH) & (dark > .5 * (around - core)) & on


def _drop_bits(take, kept):
    """Fewer than three joined cells are no line any more."""
    import numpy as np
    from scipy import ndimage

    labels, count = ndimage.label(take, np.ones((3, 3)))
    sizes = ndimage.sum_labels(take, labels, np.arange(count + 1))
    return take & ((sizes[labels] >= 3) | kept)


def _own_colours(tones, most=.8, count=2):
    """Index lists of the outlines in `tones`: `count` for as many things drawn in different colours, where this share
    (`most`) of each lies close to its middle, or one."""
    import numpy as np

    whole = [np.arange(len(tones))]
    some, middles = tones[::max(1, len(tones) // 500)], []
    near = np.linalg.norm(some[:, None] - some, axis=-1) <= APART / 2
    left = np.ones(len(some), bool)
    for _ in range(count):                              # the tone with the most others about it, then the next such one
        if not left.any():
            return whole
        middles.append(some[np.argmax((near & left).sum(axis=1) * left)])
        left &= np.linalg.norm(some - middles[-1], axis=1) > APART / 2
    middles, parts = np.array(middles), []
    for _ in range(8):
        whose = np.linalg.norm(tones[:, None] - middles, axis=-1).argmin(axis=1)
        parts = [np.nonzero(whose == k)[0] for k in range(count)]
        if min(map(len, parts)) < 4:
            return whole
        middles = np.array([np.median(tones[p], axis=0) for p in parts])
    gap = min(np.linalg.norm(a - b) for k, a in enumerate(middles) for b in middles[:k])
    loose = max(np.quantile(np.linalg.norm(tones[p] - m, axis=1), most) for p, m in zip(parts, middles))
    return parts if gap >= APART and loose <= gap / 4 else whole


def snap(rgba, grid, plain, tones, threshold=128):
    """(cells, line, colours): `plain`, the voted cells of `downscale_grid`, with every cell given to the line or to what is
    beside it. `tones` are the colours `drawn_outline` found with the same `threshold`. `colours` are those of the outlines
    as the cells have them."""
    import numpy as np
    from scipy import ndimage
    from checks import colour
    import transform_grid as tg

    height, width = rgba.shape[:2]
    on, solid, rgb = _look(rgba, threshold)
    lab = colour.srgb_to_oklab(rgb, scale="byte")
    lightness = lab[..., 0]
    cell = max(grid["cell_w"], grid["cell_h"])
    framed = _framed(on, lab, tones, cell)
    line = _line_pixels(lightness, on, framed, cell)
    away = ndimage.distance_transform_edt(~line)
    near, clear = away <= max(2, .2 * cell), solid & (away > max(1.5, .12 * cell))
    edge = on & ~ndimage.binary_erosion(framed)[1:-1, 1:-1]

    cells = plain[..., 3] == 255
    share, rim = np.zeros(cells.shape), np.zeros(cells.shape, bool)
    beside, dark = plain[..., :3].copy(), plain[..., :3].copy()
    rows = tg._cell_bounds(height, grid["h"], grid["offset_y"], grid["cell_h"])
    cols = tg._cell_bounds(width, grid["w"], grid["offset_x"], grid["cell_w"])
    outside = np.pad(~cells, 1)
    outside[0, 1:-1], outside[-1, 1:-1] = ([(~framed[k, x0 + 1:x1 + 1]).mean() > .5 for x0, x1 in cols] for k in (0, -1))
    outside[1:-1, 0], outside[1:-1, -1] = ([(~framed[y0 + 1:y1 + 1, k]).mean() > .5 for y0, y1 in rows] for k in (0, -1))
    outer = cells & ndimage.binary_dilation(outside)[1:-1, 1:-1]
    half = cell / 2
    for y, x in zip(*np.nonzero(cells)):
        (y0, y1), (x0, x1) = rows[y], cols[x]
        own = slice(y0, y1), slice(x0, x1)
        wide = (slice(max(0, int(y0 - half)), int(y1 + half)), slice(max(0, int(x0 - half)), int(x1 + half)))
        drawn = line[own] & solid[own]
        share[y, x] = drawn.sum() / max(solid[own].sum(), 1)
        least = .15 * drawn.size
        for part in (own, wide):                    # what is beside the line, without the soft pixels at its rim
            if clear[part].sum() >= least:
                beside[y, x] = tg._sample_cell_color(rgb[part][clear[part]], "mode")
                break
        else:
            share[y, x] = max(share[y, x], FULL) if drawn.any() else 0
        part, drawn = (own, drawn) if drawn.any() else (wide, line[wide])
        if drawn.any():                             # the core of the line, not its soft rim
            shades = lightness[part][drawn]
            dark[y, x] = np.median(rgb[part][drawn][shades <= np.quantile(shades, .3)], axis=0)
        if outer[y, x] and edge[wide].any():
            rim[y, x] = near[wide][edge[wide]].mean() >= .5

    # The silhouette's line takes the outermost cells. A limb with no inside keeps its own colour where the line is thin.
    limb = outer & ~ndimage.binary_dilation(cells & ~outer, np.ones((3, 3)))
    rim &= ~limb | (share >= .5)
    inner = np.pad(np.where(rim, 0, share), 1)
    middle = inner[1:-1, 1:-1]
    crest, split = np.zeros(cells.shape, bool), np.zeros(cells.shape, bool)
    for one, other in ((inner[1:-1, :-2], inner[1:-1, 2:]), (inner[:-2, 1:-1], inner[2:, 1:-1])):
        top = (middle >= one) & (middle > other)
        crest |= top
        split |= top & (middle + np.maximum(one, other) >= SPLIT)
    strong = (share >= np.where(limb, .5, WINS)) & ~rim
    take = strong.copy()
    labels, count = ndimage.label((crest & (share >= .2) & ~rim & ~limb) | strong, np.ones((3, 3)))
    for index in range(1, count + 1):
        run = labels == index
        if (run & strong).sum() >= max(3, .5 * run.sum()):
            take |= run & ((share >= HOLDS) | split)
    take = _drop_bits(take, share >= FULL) | rim
    kept = tones
    if rim.any():
        drawn = dark[rim]
        cores = colour.srgb_to_oklab(drawn, scale="byte")
        if len(tones) > 1:
            whose = np.linalg.norm(cores[:, None] - np.array(tones), axis=-1).argmin(axis=1)
            parts = [np.nonzero(whose == k)[0] for k in range(len(tones)) if (whose == k).any()]
        else:
            parts = _own_colours(cores)
        if len(parts) > 1:
            kept = [np.median(cores[part], axis=0) for part in parts]
        for part in parts:
            far = np.linalg.norm(cores[part] - np.median(cores[part], axis=0), axis=1)
            if np.median(far) < .12:                # one line, one colour
                drawn[part] = np.median(drawn[part][far <= np.median(far) + 1e-9], axis=0)
        dark[rim] = drawn
    out = plain.copy()
    out[..., :3] = np.where(take[..., None], dark, beside)
    out[~cells] = 0
    return out, take, kept


def settle(quantized, raw, line):
    """A mixed cell beside the line, in a colour hardly any inner neighbour has, takes the nearest inner neighbour's."""
    import numpy as np
    from scipy import ndimage
    from checks import colour

    out = quantized.copy()
    held, want = (colour.srgb_to_oklab(a[..., :3], scale="byte") for a in (quantized, raw))
    inner = (quantized[..., 3] == 255) & ~line
    for y, x in zip(*np.nonzero(inner & ndimage.binary_dilation(line, np.ones((3, 3))))):
        around = [(j, i) for j in range(max(0, y - 1), min(line.shape[0], y + 2))
                  for i in range(max(0, x - 1), min(line.shape[1], x + 2)) if (j, i) != (y, x) and inner[j, i]]
        other = [n for n in around if (quantized[n] != quantized[y, x]).any()]
        if not other or len(around) - len(other) >= 2:
            continue
        gaps = [np.linalg.norm(want[y, x] - held[n]) for n in other]
        if min(gaps) <= np.linalg.norm(want[y, x] - held[y, x]) + CLOSE:
            out[y, x] = quantized[other[int(np.argmin(gaps))]]
    return out
