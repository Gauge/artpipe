"""Reads pixel art that a picture model drew: square-looking cells whose size wanders by a few pixels.

A fixed grid drifts half a cell off somewhere and doubles or drops cells there. The boundaries are therefore fitted to
the drawn edges by dynamic programming, each cell staying near the period. The idea is the elastic grid of unfake.js
(MIT, github.com/jenissimo/unfake.js); this is an implementation of its own."""

PERIODS = 8., 48.       # px of a cell that can be read; smaller cells leave no flat inside
SPACING = .75, 1.3      # a cell's size as shares of the period
CHANCE = 3.4            # px: fitted boundaries this wide together catch CHANCE / period of the edges of any painted thing
CLEAR = .34             # share of the other edges on the boundaries: drawn cells .4 and more, painted things and pages under .2
FAINT = .1              # a boundary with less than this share of the usual edge is empty
WOVEN = .8              # share of the subject's width that the usual line runs through; cloth and tables, not pixel art
APIECE = 1.6            # how much better two cell sizes must explain the edges than one for both axes: drawn cells are square
EXACT = .85             # so clear and with cells all of one size only true pixel art is
BETTER = 1.3            # how much better the fit must explain them than an even grid that was found


def _peaks(profiles):
    """Periods worth a try: the strongest of the edge spectrum of each axis and of both, with their doubles and triples."""
    import numpy as np
    import transform_grid as tg

    spans = [np.nonzero(p)[0] for p in profiles]
    longest = max(s[-1] - s[0] + 1 for s in spans)
    steps = 1 / np.arange(1 / PERIODS[1], 1 / PERIODS[0], 1 / (4 * longest))
    spectra = [tg._fourier(p[1:], s[0] - 1, s[-1], 1 / steps)[0] for p, s in zip(profiles, spans)]
    found = {}
    for spectrum in (*spectra, sum(spectra)):
        tops = [k for k in range(1, len(steps) - 1) if spectrum[k - 1] <= spectrum[k] >= spectrum[k + 1]]
        for k in sorted(tops, key=lambda k: -spectrum[k])[:4]:
            for times in (1, 2, 3):
                period = times * steps[k]
                if period <= PERIODS[1] and all(abs(period - other) > .02 * period for other in found):
                    found[period] = [float(np.interp(-period, -steps, s)) for s in spectra]
    return found


def _fit(profile, period):
    """Boundaries from near the first pixel to near the last that catch the most edge at the least change of cell size."""
    import numpy as np

    length = len(profile) - 1
    soft = np.maximum(profile, .5 * np.maximum(np.r_[0, profile[:-1]], np.r_[profile[1:], 0]))
    gain = np.minimum(soft / np.quantile(soft[soft > 0], .9), 1.5)
    sizes = np.arange(int(np.floor(SPACING[0] * period)), int(np.ceil(SPACING[1] * period)) + 1)
    cost = ((sizes / period - 1) / .25) ** 2
    best = np.full(length + 1, -np.inf)
    back = np.full(length + 1, -1)
    best[:sizes[-1]] = 0
    for c in range(sizes[0], length + 1):
        fits = sizes <= c
        worth = best[c - sizes[fits]] - cost[fits]
        k = int(np.argmax(worth))
        if worth[k] + gain[c] > best[c]:
            best[c], back[c] = worth[k] + gain[c], c - sizes[k]
    c = length - sizes[-1] + 1 + int(np.argmax(best[length - sizes[-1] + 1:]))
    bounds = [c]
    while back[c] >= 0:
        c = int(back[c])
        bounds.append(c)
    return bounds[::-1]


def explained(profile, bounds, period):
    """How well cells explain the edges, 0 to 1: (clear, filled). `clear` is the share of the edges on the boundaries beyond what
    any boundaries would catch, no single line counting for more than a strong one. `filled` is the share of boundaries that
    carry an edge: nearly all at the true cell, every second one at half of it."""
    import numpy as np

    drawn = np.nonzero(profile)[0]
    bounds = np.clip(np.rint(bounds).astype(int), 0, len(profile) - 1)
    bounds = bounds[(bounds >= drawn[0] - 1) & (bounds <= drawn[-1] + 1)]
    capped = np.minimum(profile, np.quantile(profile[drawn], .9))
    near = lambda line: line + np.r_[0, line[:-1]] + np.r_[line[1:], 0]  # noqa: E731
    edge = near(profile)[bounds]
    if not (edge > 0).any():
        return 0., 0.
    chance = min(CHANCE / period, .9)
    caught = near(capped)[bounds].sum() / capped.sum()
    return max(0., float(caught - chance) / (1 - chance)), float((edge > FAINT * np.median(edge[edge > 0])).mean())


def _even(bounds):
    """True when the cells are all of one size: no boundary more than a pixel beside its place on an even ruler."""
    import numpy as np

    at = np.arange(len(bounds))
    return len(bounds) > 2 and bool(np.abs(bounds - np.polyval(np.polyfit(at, bounds, 1), at)).max() <= 1)


def _best(tried):
    """The cells of both axes: (worth, clear, period, bounds) of each. Square ones win in doubt. A longer cell only skips empty
    rows, which explains nothing, so two sizes are taken where each axis has even cells of its own and no common size gives
    even cells on both, or where they explain the edges far better."""
    worth = lambda axes: axes[0][0] * axes[1][0]  # noqa: E731
    true = lambda axis: axis[1] >= EXACT and _even(axis[3])  # noqa: E731
    square = [axes for axes in tried if all(map(true, axes))]
    one = max(square or tried, key=worth)
    two = [max((axes[k] for axes in tried), key=lambda axis: (true(axis), axis[0])) for k in (0, 1)]
    return two if (not square and all(map(true, two))) or worth(two) >= APIECE * worth(one) else one


def _woven(count, extent, bounds):
    """True when the usual line on these boundaries runs through the whole subject."""
    import numpy as np

    bounds = np.array(bounds)
    run = np.maximum.reduce([count[np.clip(bounds + k, 0, len(count) - 1)] for k in (-1, 0, 1)])
    return bool(run.any()) and float(np.median(run[run > 0])) >= WOVEN * extent


def read(rgba, even=None):
    """Grid facts with `x_edges` and `y_edges`, or None when the picture's edges do not lie on cells or the `even` grid
    that was found already explains them."""
    import numpy as np
    import transform_grid as tg

    on = rgba[..., 3] >= 128
    if even and min(even["cell_w"], even["cell_h"]) < PERIODS[0]:
        return None
    if min(rgba.shape[:2]) < 6 * PERIODS[0] or not on.any():
        return None
    # Room for whole cells around the subject, which may touch the picture's border.
    pad = int(PERIODS[1])
    lines = [[np.pad(a, pad) for a in axis] for axis in tg.edge_lines(rgba)]
    profiles = [strength for strength, _ in lines]
    if any(np.count_nonzero(p) < 4 for p in profiles):
        return None
    tried = []
    for period, tone in _peaks(profiles).items():
        if min(rgba.shape[:2]) >= 6 * period:
            axes = []
            for profile, strong in zip(profiles, tone):
                bounds = _fit(profile, period)
                clear, filled = explained(profile, bounds, period)
                axes.append((clear * filled * (1 + .1 * strong), clear, period, bounds))
            tried.append(axes)
    if not tried:
        return None
    best = _best(tried)
    if min(clear for _, clear, _, _ in best) < CLEAR:
        return None
    if all(_woven(count, on.any(1 - k).sum(), best[k][3]) for k, (_, count) in enumerate(lines)):
        return None
    cells = []
    gain = 0
    for axis, profile, (value, _, _, bounds) in zip("xy", profiles, best):
        if even:
            step = even["cell_w" if axis == "x" else "cell_h"]
            clear, filled = explained(profile, np.arange(pad + even[f"offset_{axis}"] % step, len(profile), step), step)
            gain = max(gain, value / max(clear * filled, 1e-9))
        length = len(profile) - 1 - 2 * pad
        spans = [(a - pad, b - pad) for a, b in zip(bounds, bounds[1:])]
        cells.append([[max(0, a), min(length, b)] for a, b in spans if 0 <= (a + b) / 2 < length])
    if even and gain < BETTER:
        return None
    return {"w": len(cells[0]), "h": len(cells[1]), "offset_x": 0, "offset_y": 0,
            "cell_w": round(float(best[0][2]), 2), "cell_h": round(float(best[1][2]), 2), "detected": True,
            "score": round(float(min(axis[1] for axis in best)), 4), "x_edges": cells[0], "y_edges": cells[1]}


def inner(span):
    """The flat inside of a cell: a fifth off each side, where the drawn edge is soft or a little beside its place."""
    a, b = span
    rim = min((b - a) // 5, (b - a - 1) // 2)
    return a + rim, b - rim


LOST = .6               # a drawn line fills this much of the way between the middles of two cells that both miss it
APART, ALIKE = .15, .08     # Oklab: the line differs this much from both cells, and they differ this little from each other


def keep_lines(rgba, grid, cells):
    """`cells` with the thin lines that fell between two rows or columns put back. A model draws a mouth half a cell off the row
    its legs stand on, so no boundary fits both. The boundaries stay: a line that both cells beside one miss goes, over its
    whole length, to the side that holds more of it."""
    import numpy as np
    from checks import colour
    import transform_grid as tg

    out = cells.copy()
    lab = colour.srgb_to_oklab(rgba[..., :3], scale="byte")
    for turned in (False, True):
        pixels, tones = (np.swapaxes(a, 0, 1) if turned else a for a in (rgba, lab))
        got = np.swapaxes(out, 0, 1) if turned else out        # a view: writing to it writes to `out`
        across, along = (grid["y_edges"], grid["x_edges"]) if turned else (grid["x_edges"], grid["y_edges"])
        held = colour.srgb_to_oklab(got[..., :3], scale="byte")
        for y in range(len(along) - 1):
            (a, edge), (_, b) = along[y], along[y + 1]
            top, low = (a + edge) // 2, (edge + b) // 2
            run = []
            for x in range(len(across) + 1):
                lost = None
                if x < len(across) and (got[y:y + 2, x, 3] == 255).all() and np.linalg.norm(held[y, x] - held[y + 1, x]) <= ALIKE:
                    x0, x1 = inner(across[x])
                    window = pixels[top:low, x0:x1]
                    if (window[..., 3] >= 128).all():
                        tone = tg._sample_cell_color(window[..., :3].reshape(-1, 3), "mode")
                        want = colour.srgb_to_oklab(tone, scale="byte")
                        if min(np.linalg.norm(want - held[y, x]), np.linalg.norm(want - held[y + 1, x])) >= APART:
                            near = np.linalg.norm(tones[top:low, x0:x1] - want, axis=-1) <= ALIKE
                            if near.mean() >= LOST:
                                lost = x, tone, near[:edge - top].sum() - near[edge - top:].sum()
                if lost:
                    run.append(lost)
                elif run:
                    side = y if sum(r[2] for r in run) >= 0 else y + 1
                    if len(run) >= 2:
                        for x_lost, tone, _ in run:
                            got[side, x_lost, :3] = tone
                    run = []
    return out
