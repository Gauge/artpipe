"""Pixel art through the whole way of a layer: every cell of a layer is one colour, and is there or is not.

The picture is measured once, by `layer_fill_flat_pixel.detect_fill_style`: whether it is pixel art, how large a cell is (also
2.5 pixels) and where the first one begins. `measured` hands that measure on, everything else here works on its cells. A picture
that is not pixel art gets None, and nothing here touches it.

A cell of the source that itself holds several shades (noise, JPEG) keeps them where the layer shows it, or the picture at rest
would change."""
from __future__ import annotations

import sys

NEAR = 12.0         # Lab distance up to which a painted cell takes the nearest colour of the source's palette


def measured(source, pixel_art=None):
    """The measure of the source picture where it is pixel art, else None. `pixel_art`: the caller's word, or a measure handed on."""
    import layer_fill_flat_pixel as lffp

    if pixel_art is False:
        return None
    style = lffp.detect_fill_style(source, pixel_art=pixel_art)
    return style if style["style_mode"] == "pixel_art" else None


def handed(source, pixel_art=None):
    """What goes on as `pixel_art`: the measure for pixel art, else the caller's own word."""
    style = measured(source, pixel_art)
    return {**style, "said": True} if style and pixel_art is True else style or pixel_art


def said(pixel_art):
    """Whether the caller called the picture pixel art in so many words: then no matte model is planned."""
    return pixel_art is True or isinstance(pixel_art, dict) and bool(pixel_art.get("said"))


OTHER = 40.      # RGB distance from which a cell has not the colour of the ground beside it
SAME = 6.        # and up to which it has it


class Cells:
    """The cells of one measured picture."""

    def __init__(self, style, shape):
        import numpy as np
        import layer_fill_flat_pixel as lffp

        self.style, self.shape = style, tuple(shape[:2])
        self.ys, self.xs = lffp.cell_starts(style, self.shape)
        rows, cols = np.diff(np.r_[self.ys, self.shape[0]]), np.diff(np.r_[self.xs, self.shape[1]])
        self.area = rows[:, None] * cols
        self.row, self.col = np.repeat(np.arange(len(rows)), rows), np.repeat(np.arange(len(cols)), cols)

    def _by(self, how, values, dtype=None):
        """`how`, such as np.add, over the pixels of each cell. One pixel of all cells at a time: there are few in a cell and many cells."""
        import numpy as np

        for axis, starts in enumerate((self.ys, self.xs)):
            long = np.diff(np.r_[starts, self.shape[axis]])
            out = np.take(values, starts, axis=axis).astype(dtype or values.dtype, copy=False)
            for k in range(1, int(long.max())):
                more = long > k
                if more.all():
                    how(out, np.take(values, starts + k, axis=axis), out=out)
                else:
                    some = (slice(None),) * axis + (more,)
                    out[some] = how(out[some], np.take(values, starts[more] + k, axis=axis))
            values = out
        return values

    def part(self, box):
        """(the cells that the pixels of `box` touch as a `Cells` of their own, their place among the cells, among the pixels)"""
        import numpy as np

        out = object.__new__(Cells)
        x0, y0, x1, y1 = box
        rows, cols = slice(self.row[y0], self.row[y1 - 1] + 1), slice(self.col[x0], self.col[x1 - 1] + 1)
        ends = [*self.ys, self.shape[0]], [*self.xs, self.shape[1]]
        pixels = slice(int(self.ys[rows.start]), int(ends[0][rows.stop])), slice(int(self.xs[cols.start]), int(ends[1][cols.stop]))
        out.style, out.shape = self.style, tuple(p.stop - p.start for p in pixels)
        out.ys, out.xs, out.area = self.ys[rows] - pixels[0].start, self.xs[cols] - pixels[1].start, self.area[rows, cols]
        out.row, out.col = self.row[pixels[0]] - rows.start, self.col[pixels[1]] - cols.start
        return out, (rows, cols), pixels

    def pixels(self, cells):
        """np.nonzero of all pixels of these cells."""
        import numpy as np

        ys, xs = np.nonzero(cells)
        if not len(ys):
            return ys, xs
        rows, cols = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
        part, _, at = self.part((self.xs[cols.start], self.ys[rows.start], self.xs[cols.stop - 1] + 1, self.ys[rows.stop - 1] + 1))
        y, x = np.nonzero(part.spread(cells[rows, cols]))
        return y + at[0].start, x + at[1].start

    def sum(self, values):
        import numpy as np

        values = np.asarray(values)
        if values.dtype.kind in "bu":                   # whole numbers: exact, and without a copy of the picture
            return self._by(np.add, values, np.uint32).astype(np.float64)
        return self._by(np.add, values.astype(np.float64, copy=False))

    def any(self, mask):
        import numpy as np

        return self._by(np.logical_or, np.asarray(mask, bool))

    def spread(self, cells):
        """Each cell's value on all its pixels."""
        return cells[self.row][:, self.col]

    def most(self, mask, share=0.5):
        """The pixels of all cells of which `mask` (bool, or 0..1) holds `share` or more."""
        return self.spread(self.sum(mask) >= share * self.area - 1e-6)

    def whole(self, mask):
        """The pixels of all cells that `mask` touches."""
        return self.spread(self.any(mask))

    def colours(self, rgb, where=None):
        """One colour a cell: the pixel in `where` that lies nearest to the cell's mean there. A colour of the picture, not a blend."""
        import numpy as np

        rgb = np.asarray(rgb)[..., :3]
        rows, cols = np.diff(np.r_[self.ys, self.shape[0]]), np.diff(np.r_[self.xs, self.shape[1]])
        out = rgb[np.ix_(self.ys, self.xs)].copy()
        some = np.any([self._by(np.maximum, rgb[..., c]) != self._by(np.minimum, rgb[..., c]) for c in range(3)], axis=0)
        r, c = np.nonzero(some)                         # nearly every cell of pixel art is one colour already
        if not len(r):
            return out
        none = None if where is None else (self.sum(where) <= 0)[r, c]          # nothing of it is meant: then all of it is
        total, best = np.zeros(len(r)), np.full(len(r), np.inf)
        mean = np.zeros((len(r), 3))
        for step in (0, 1):
            for dy in range(int(rows[r].max())):
                for dx in range(int(cols[c].max())):
                    at = np.flatnonzero((dy < rows[r]) & (dx < cols[c]))
                    y, x = self.ys[r[at]] + dy, self.xs[c[at]] + dx
                    colour = rgb[y, x].astype(np.float64)
                    weight = np.ones(len(at)) if where is None else np.where(none[at], 1.0, where[y, x])
                    if step == 0:
                        total[at] += weight
                        mean[at] += weight[:, None] * colour
                        continue
                    off = ((colour - mean[at]) ** 2).sum(axis=1)
                    off[(weight <= 0) & (total[at] > 0)] = np.inf
                    near = off < best[at]
                    best[at[near]] = off[near]
                    out[r[at[near]], c[at[near]]] = rgb[y[near], x[near]]
            if step == 0:
                mean /= np.maximum(total, 1e-9)[:, None]
        return out

    def paint(self, rgb, where=None):
        """`colours`, each taken to the palette of the source where that has a colour near it."""
        return near_palette(self.colours(rgb, where), self.style)


class Moves:
    """How a layer of pixel art moves: by whole cells, each cell of the new place one colour, and nothing smoothed."""

    def __init__(self, style, shape):
        import numpy as np

        cells = Cells(style, shape)
        self.lines = []
        self.step = tuple(float(v) for v in np.broadcast_to(style.get("cell") or style["grid_size"], 2))         # across and down
        for starts, length, step in ((cells.xs, shape[1], self.step[0]), (cells.ys, shape[0], self.step[1])):
            first = starts[1] if len(starts) > 1 else 0
            n = int(np.ceil(2 * length / step)) + 2     # beyond the picture too, where a thing may go
            cuts = np.r_[np.rint(first - step * np.arange(n, 0, -1)), starts[1:], np.rint(starts[-1] + step * np.arange(1, n))].astype(int)
            self.lines.append(np.unique(cuts))

    def whole(self, dx, dy):
        return tuple(round(v / step) * step for v, step in zip((dx, dy), self.step))

    def sample(self, p, box, to, back):
        """The part `to` of the picture from the pixels `p` in `box`. `back(x, y)` gives the resting place of the middle of a cell."""
        import numpy as np

        middle, index = [], []
        for line, a, b in ((self.lines[0], to[0], to[2]), (self.lines[1], to[1], to[3])):
            at = np.searchsorted(line, np.arange(a, b), side="right") - 1
            used = np.arange(at[0], at[-1] + 1)
            middle.append((line[used] + line[used + 1] - 1) / 2)
            index.append(at - at[0])
        x, y = np.meshgrid(*middle)
        q = np.asarray(back(x, y))
        q = q[..., :2] / np.maximum(q[..., 2:], .02) if q.shape[-1] == 3 else q
        ix, iy = (np.floor(q[..., k] + .5 + 1e-6).astype(int) - box[k] for k in (0, 1))
        on = (ix >= 0) & (iy >= 0) & (ix < p.shape[1]) & (iy < p.shape[0])
        out = np.zeros((*x.shape, p.shape[2]), p.dtype)
        out[on] = p[iy[on], ix[on]]
        return out[index[1]][:, index[0]]


def light_parts(there, found, colours):
    """(part, ask): what the learned outline let through though it may be the thing, such as pale metal between two dark lines.

    `there`: cells that the learned outline keeps, `found`: cells of the finder's outline, `colours`: (rows, cols, 3) of the picture.
    An opening shows the ground: it reaches the ground outside, or most of it has the very colour that the ground has there. All else
    stays with the thing (`part`), and as the colour alone cannot say it, the caller is asked (`ask`)."""
    import numpy as np
    from scipy import ndimage

    lost, part, ask = found & ~there, np.zeros(there.shape, bool), np.zeros(there.shape, bool)
    pieces, n = ndimage.label(lost)
    outside = ndimage.binary_dilation(~found & ~there)
    rgb = colours.astype(np.float32)
    for k, window in enumerate(ndimage.find_objects(pieces), 1):
        rows, cols = (slice(max(0, w.start - 8), w.stop + 8) for w in window)
        piece = pieces[rows, cols] == k
        ground = rgb[rows, cols][~found[rows, cols] & ~there[rows, cols]]
        if not len(ground):
            continue
        own = rgb[rows, cols][piece]
        have, count = np.unique(ground, axis=0, return_counts=True)
        have = have[count >= max(2, .05 * len(ground))]   # a crack or a speck is not what the ground looks like
        if not len(have):
            continue
        off = np.zeros(piece.shape)
        off[piece] = np.min([np.linalg.norm(own - h, axis=1) for h in have], axis=0)
        edge = outside[rows, cols]
        if (piece & edge).any():                        # open at one end: a pale stem that runs to the outline, or the ground
            pale = piece & (off > OTHER)
            label, m = ndimage.label(pale)
            deep = np.bincount(label.ravel(), (pale & ~edge).ravel(), m + 1)
            pale &= (deep >= DRAWN)[label]
            part[rows, cols] |= pale
            ask[rows, cols] |= pale
        elif np.median(off[piece]) > SAME:
            part[rows, cols] |= piece
            if piece.sum() >= DRAWN:                    # a speck of a few cells is not worth a question
                ask[rows, cols] |= piece
    return part, ask


def near_palette(cells, style):
    """Colours (…, 3) with the nearest palette colour of the source in place of all that lie within `NEAR` of it."""
    import numpy as np
    from checks import colour

    palette = np.asarray(style["palette_rgb"], np.uint8).reshape(-1, 3)
    if not len(palette):
        return cells
    flat, back = np.unique(cells.reshape(-1, 3), axis=0, return_inverse=True)
    lab = lambda rows: colour.srgb_to_lab(rows[None], scale="byte")[0].astype(np.float32)  # noqa: E731
    best, dist, have = np.zeros(len(flat), int), np.full(len(flat), np.inf), lab(palette)
    for a in range(0, len(flat), 4096):
        d = np.linalg.norm(lab(flat[a:a + 4096])[:, None] - have[None], axis=2)
        best[a:a + 4096], dist[a:a + 4096] = d.argmin(axis=1), d.min(axis=1)
    return np.where((dist <= NEAR)[:, None], palette[best], flat)[back.ravel()].reshape(cells.shape)


def find_seam(source, draft, cover, seen=None, *, style=None, protect=None, soft_cover=None, seam="auto", mode="under", joined=False):
    """`seam_cut.find_seam`. In pixel art it looks at one pixel a cell, so that whole cells come from the draft."""
    import numpy as np
    import seam_cut

    if style is None:
        return seam_cut.find_seam(source, draft, cover, seen, protect=protect, soft_cover=soft_cover, seam=seam, mode=mode, joined=joined)
    grid = Cells(style, np.asarray(cover).shape)
    src, small = np.asarray(source)[..., :3], lambda mask, share: None if mask is None else grid.sum(np.asarray(mask) > 0) >= share * grid.area
    kind, spec = seam_cut.parse_seam_option(seam, grid.shape)
    if kind == "mask":
        seam = small(spec, 0.5)
    elif kind == "width":
        seam = max(1, round(spec / max(1.0, float(np.mean([np.diff(grid.xs).mean() if len(grid.xs) > 1 else 1])))))
    got = seam_cut.find_seam(grid.colours(src), grid.paint(draft), grid.any(np.asarray(cover) > 0), small(seen, 0.5), protect=small(protect, 1e-6),
                             soft_cover=small(soft_cover, 0.5), seam=seam, mode=mode, pixel_art=True, joined=joined)
    take = grid.spread(got["take_draft"])
    plate = grid.spread(got["draft_matched"])
    out = {**got, **{k: grid.spread(got[k]) for k in ("rim", "band", "trace_mask", "released_protect")},
           "take_draft": take, "draft_matched": plate, "out_rgb": np.where(take[..., None], plate, src)}
    ends = lambda starts, i, length: int(starts[i]) if i < len(starts) else length  # noqa: E731
    if got["preview_box"] is not None:
        a, b, c, d = got["preview_box"]
        box = [ends(grid.xs, a, grid.shape[1]), ends(grid.ys, b, grid.shape[0]), ends(grid.xs, c, grid.shape[1]), ends(grid.ys, d, grid.shape[0])]
        out["preview_box"] = box
        out["facts"] = {**got["facts"], "preview_box": box, "band_px": int(out["band"].sum()), "rim_px": int(out["rim"].sum())}
    return out


def outline(rgba, style):
    """An RGBA layer as whole cells: there where half of the cell is there, in one colour of the picture or its palette."""
    import numpy as np

    grid = Cells(style, rgba.shape)
    alpha = rgba[..., 3] / 255.0
    there = grid.most(alpha)
    out = np.zeros_like(rgba)
    out[..., :3] = np.where(there[..., None], grid.spread(grid.paint(rgba, alpha)), 0)
    out[..., 3] = there * np.uint8(255)
    return out


def share_out(shares, style):
    """Every cell of a partition goes whole to the one that holds most of it. `shares`: arrays 0..1, the upper ones last. In place."""
    import numpy as np

    grid = Cells(style, shares[0].shape)
    total = np.sum(shares, axis=0)
    parts = np.stack([grid.sum(s) for s in shares])
    winner = len(parts) - 1 - parts[::-1].argmax(axis=0)
    for i, share in enumerate(shares):
        share[...] = grid.spread(winner == i) * total

MIX_OFF = 0.15      # how far a mixed colour may lie off the line from thing to ground, as a share of that line
MIX_CONTRAST = 60   # RGB distance between thing and ground from which a mix of the two can be told
GROUND_OFF = 0.35   # how far the cell outside may lie from what mostly lies there, as a share of the same line: else it is itself a line
OWN_EDGE = 0.6      # an outline of which one single colour holds this share is a line of the thing, not its soft step
DRAWN = 4           # so many mixed cells of one colour in a row, or a band two cells wide: drawn so, or a soft step. The colour cannot say it
LONE, LONE_REACH = 0.2, 5           # a mixed cell with less than this share of the border cells so near mixed too stands alone
STEP = 70           # RGB distance up to which the next cell of a border is the same soft step at another share
WAYS = ((-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1))


def rim_mixes(cells, there, ground, made=None, behind=None, done=None):
    """Border cells, also at openings, that are only a mix of the cell inside and the ground outside at that very place.

    `cells` (rows, cols, 3) and `there` are the thing, `ground` the colours beside it; painted cells (`made`) are held against
    `behind`, the ground without the things in front; `done` cells keep their colour. Lightness decides nothing: a highlight or a light outline does not lie
    between the two colours, or runs round the thing in one colour.
    Returns (out, colours): cells to leave out, and `cells` with the thing's own colour in those it covers for the most part."""
    import numpy as np
    from scipy import ndimage

    if not there.any():
        return there.copy(), np.asarray(cells, np.uint8)
    window = tuple(slice(max(0, line.min() - 8), line.max() + 9) for line in np.nonzero(there))
    whole = np.asarray(cells, np.uint8).copy(), np.zeros_like(there)
    cells, there, ground, made, behind, done = (None if a is None else np.asarray(a)[window] for a in (cells, there, ground, made, behind, done))
    size, wide = there.shape, 5                         # as far as a look reaches from a border cell
    pad = lambda a, v: np.pad(a, ((wide, wide), (wide, wide)) + ((0, 0),) * (a.ndim - 2), constant_values=v)  # noqa: E731
    colour, beside = pad(np.asarray(cells, np.float32), 0), pad(np.asarray(ground, np.float32), 0)
    painted = np.zeros(colour.shape[:2], bool) if made is None else pad(np.asarray(made, bool), False)
    behind = beside if made is None else pad(np.asarray(behind, np.float32), 0)
    real, inside = pad(np.ones(size, bool), False), pad(np.asarray(there, bool), False)
    allowed = inside.copy() if done is None else inside & ~pad(np.asarray(done, bool), False)
    first = inside.copy()
    beyond = lambda mask, ways: np.any([np.roll(mask, (-y, -x), axis=(0, 1)) for y, x in ways], axis=0)  # noqa: E731

    def line(c, a, b):
        """(share of b in c, how far c lies off the line from a to b as a share of it, length of the line)"""
        v = b - a
        long = np.maximum((v * v).sum(-1), 1e-9)
        t = ((c - a) * v).sum(-1) / long
        return t, np.sqrt(((c - a - t[..., None] * v) ** 2).sum(-1) / long), np.sqrt(long)

    def own_edge():
        """Cells of an outline that one colour runs along nearly everywhere."""
        edge = inside & beyond(real & ~inside, WAYS[::2])
        label, n = ndimage.label(edge, np.ones((3, 3)))
        keep, at = np.zeros_like(edge), np.nonzero(edge)
        if n:
            part, tone = label[at] - 1, (colour[at].astype(np.int64) @ (65536, 256, 1))
            key, back, many = np.unique(np.stack((part, tone)), axis=1, return_inverse=True, return_counts=True)
            most = np.zeros(n, int)
            np.maximum.at(most, key[0], many)
            all_ = np.bincount(part, minlength=n)
            main = (many == most[key[0]]) & (all_[key[0]] >= 12) & (many >= OWN_EDGE * all_[key[0]])
            keep[at] = main[back.ravel()]
        return keep

    def usual(ys, xs, a):
        """The middle colour of the cells outside, in the seven by seven cells about each of these."""
        y, x = (k.reshape(-1, 1) + d.reshape(1, -1) for k, d in zip((ys, xs), np.mgrid[-3:4, -3:4]))
        ok = (y >= 0) & (x >= 0) & (y < real.shape[0]) & (x < real.shape[1])
        y, x = np.clip(y, 0, real.shape[0] - 1), np.clip(x, 0, real.shape[1] - 1)
        ok &= real[y, x] & ~inside[y, x]
        near = np.where(ok[..., None], a[y, x], np.nan)
        out = a[ys, xs].copy()
        some = ok.any(axis=1)
        near = np.sort(near[some], axis=1)              # what is not outside sorts last
        n = ok[some].sum(axis=1)
        row = np.arange(len(n))
        out[some] = (near[row, (n - 1) // 2] + near[row, n // 2]) / 2
        return out

    def look(ys, xs, sure):
        """(found, share of the ground, the thing's own colour) for these cells; `sure`: cells that can say what the thing is."""
        best, share, own, c = np.full(len(ys), np.inf), np.zeros(len(ys)), colour[ys, xs].copy(), colour[ys, xs]
        paint = painted[ys, xs]
        air = real & ~inside
        for n, (dy, dx) in enumerate(WAYS):
            has = air[ys + dy, xs + dx]
            if not has.any():
                continue
            k = np.flatnonzero(has)
            y, x = ys[k], xs[k]
            outs = []
            for far in (1, 2):
                yy, xx = y + far * dy, x + far * dx
                shows = np.where(paint[k][:, None], behind[yy, xx], beside[yy, xx])
                lies = np.where(paint[k][:, None], usual(yy, xx, behind), usual(yy, xx, beside)) if painted.any() else usual(yy, xx, beside)
                outs.append((shows, lies))
            t, off, _ = line(outs[0][0], c[k], outs[1][0])        # the cell outside may be a step itself: the ground lies behind it
            has_o = np.ones(len(k), bool), air[y + 2 * dy, x + 2 * dx] & (t > 0) & (t < 1) & (off <= MIX_OFF)
            for turn in (4, 3, 5):
                by, bx = WAYS[(n + turn) % 8]
                one, far = colour[y + by, x + bx], colour[y + 2 * by, x + 2 * bx]
                t, off, _ = line(one, c[k], far)
                ins = ((sure[y + by, x + bx], one), (inside[y + by, x + bx] & sure[y + 2 * by, x + 2 * bx] & (t > 0) & (t < 1) & (off <= MIX_OFF), far))
                for i, (has_i, a) in enumerate(ins):
                    for o, (b, lies) in enumerate(outs):
                        t, off, long = line(c[k], a, b)
                        ground_like = ((b - lies) ** 2).sum(-1) <= (GROUND_OFF * long) ** 2
                        cost = off + .02 * (i + o) + (.01 if turn != 4 else 0)
                        take = has_i & has_o[o] & ground_like & (long >= MIX_CONTRAST) & (off <= MIX_OFF) & (t > .1) & (t < .95) & (cost < best[k])
                        best[k[take]], share[k[take]], own[k[take]] = cost[take], t[take], a[take]
        return np.isfinite(best), share, own

    def thin():
        """A line one cell wide is open on both sides: a thing, not its border."""
        void = real & ~inside
        line_ = inside & np.any([beyond(void, (a,)) & beyond(void, (b,)) for a, b in zip(WAYS[:4], WAYS[4:])], axis=0)
        label, n = ndimage.label(line_, np.ones((3, 3)))
        return line_ & (np.bincount(label.ravel(), minlength=n + 1)[label] >= 3)

    for _ in range(8):                                  # a soft step may be more than one cell wide
        ys, xs = np.nonzero(allowed & beyond(real & ~inside, WAYS[::2]) & ~own_edge() & ~thin())
        found, share, own = look(ys, xs, inside)
        if not found.any():
            break
        ys, xs, share, own = ys[found], xs[found], share[found], own[found]
        sure = inside.copy()
        sure[ys, xs] = False                            # a mixed cell cannot say what the thing's own colour is
        again, share2, own2 = look(ys, xs, sure)
        share, own = np.where(again, share2, share), np.where(again[:, None], own2, own)
        out = share >= .5
        inside[ys[out], xs[out]] = False
        colour[ys[~out], xs[~out]] = own[~out]
        allowed[ys[~out], xs[~out]] = False
    cut = (slice(wide, -wide),) * 2
    whole[1][window], whole[0][window] = (first & ~inside)[cut], colour[cut].round().astype(np.uint8)
    return whole[1], whole[0]


def drawn_so(cells, taken):
    """bool cells of `taken`, what `rim_mixes` takes away or paints over, of which the colour alone cannot say that they are a soft step:
    a row of one colour, also with a cell left out in turn, or a band two cells wide. An outline in two tones, a highlight, a glow and a
    dithered edge look like that."""
    import numpy as np
    from scipy import ndimage

    ask = np.zeros_like(taken)
    if not taken.any():
        return ask
    window = tuple(slice(max(0, line.min() - 2), line.max() + 3) for line in np.nonzero(taken))
    part, tone = taken[window], np.where(taken[window], cells[window].astype(np.int64) @ (65536, 256, 1) + 1, 0)
    for value, many in zip(*np.unique(tone[part], return_counts=True)):
        if many >= DRAWN:
            at = tone == value
            rows = tuple(slice(max(0, line.min() - 1), line.max() + 2) for line in np.nonzero(at))
            label, n = ndimage.label(ndimage.binary_dilation(at[rows], np.ones((3, 3))))
            label = np.where(at[rows], label, 0)
            long = np.bincount(label.ravel(), minlength=n + 1)
            # On a curve a soft step stands still for some cells too, but then it goes on in a shade close by.
            colour = np.array([(value - 1) >> 16, (value - 1) >> 8 & 255, value - 1 & 255])
            near = part[rows] & ~at[rows]
            near[near] = np.linalg.norm(cells[window][rows][near].astype(float) - colour, axis=1) <= STEP
            goes_on = np.bincount(label.ravel(), (at[rows] & ndimage.binary_dilation(near, np.ones((3, 3)))).ravel(), n + 1) > 0
            ask[window][rows] |= at[rows] & ((long >= DRAWN) & ~(goes_on & (long < 3 * DRAWN)))[label]
    block = ndimage.binary_opening(part, np.ones((2, 2)))
    label, n = ndimage.label(part, np.ones((3, 3)))
    size, broad = np.bincount(label.ravel(), minlength=n + 1), np.bincount(label.ravel(), block.ravel(), n + 1)
    ask[window] |= part & ((broad >= 2 * DRAWN) & (broad >= .5 * size))[label]
    return ask


def stands_alone(there, taken):
    """bool cells of `taken` on a border that is hard all round them: a soft edge has more of them close by, a spur or a dot is drawn."""
    from scipy import ndimage

    edge = (there & ndimage.binary_dilation(~there, structure=ndimage.generate_binary_structure(2, 1))).astype(float)
    some = lambda m: ndimage.uniform_filter(m, 2 * LONE_REACH + 1, mode="constant")  # noqa: E731
    return taken & (some((taken & there).astype(float)) < LONE * some(edge))


def settle(layers, picture, names=None, *, pixel_art=None, held=()):
    """Bring the layers `names` (all without it) to whole cells with one owner each, and keep the picture at rest as it is. In place.

    A cell belongs to the front one of the layers that hold most of it. A border cell that is only a soft step leaves its thing for the
    layer behind, in that layer's own colour, so that nothing is clear there when the thing moves. What the picture had there lies in the
    correction kept with the thing. Shadows and other blended layers stay. Border cells whose colour cannot say whose they are stay with
    the thing and become numbered places (`layer_rounds.may_open`). Layers in `held` are finished: they take no cell and no colour.
    Returns {"changed", "cells", "rims", "size", "asked"?}, or None where the picture is no pixel art."""
    import numpy as np

    picture = np.asarray(picture)
    if pixel_art is False and isinstance(layers.source, dict):
        layers.source["pixel_art"] = False              # it also moves as any picture then (`layer_move.Stack.cells`)
    style = measured(picture[..., :3], pixel_art)
    if style is None:
        return None
    return _settle(layers, picture, style, set(layers.names() if names is None else names) - set(held), set(held))


def _asked(layers, name):
    """(row of the tree, its open point with the numbered places, cells asked before that stay, those the caller gives away)"""
    import layer_matte

    row = next((r for r in (layers.tree or {}).get("parts", ()) if r.get("name") == name), None)
    if row is None:
        return None, None, [], []
    asked = [(p, layer_matte.gap_mask(p, (layers.height, layers.width))) for p in row.get("rims_asked") or ()]
    return row, next((o for o in row.get("open") or () if o.get("check") == "may_open"), None), [
        m for p, m in asked if p.get("answer") in (None, "keep")], [(p.get("cells"), m) for p, m in asked if p.get("answer") == "drop"]


def answer(tree, name, answers):
    """Note what the caller says of the numbered border places of `name`: {"P3": "drop"} or "keep". `settle` acts on it."""
    row = next((r for r in (tree or {}).get("parts", ()) if r.get("name") == name), None) or {}
    for p in row.get("rims_asked") or ():
        if p["id"] in answers:
            p["answer"] = answers[p["id"]]


def ask(layers, name, mask, near=0, what="rim"):
    """Number the pieces of `mask` (bool pixels) on `name` as places that stay with it until the caller answers. Pieces up to `near` pixels apart are one place.
    `what`: "rim" for border cells, "light" for pale parts inside. Returns their names."""
    import numpy as np
    import layer_matte
    import layer_rounds

    row, point, before, _ = _asked(layers, name)
    if row is None:
        return []
    for old in before:
        mask = mask & ~old
    held = list((point or {}).get("places") or ())
    start = max([int(row.get("next_place_id") or 1), *(int(p["id"][1:]) + 1 for p in held if str(p.get("id", ""))[1:].isdigit())])
    new = layer_matte.gap_places(np.asarray(mask, bool), start=start, near=near)
    if not new:
        return []
    for p in new:
        p["cells"] = what
    row["rims_asked"] = [*(row.get("rims_asked") or ()), *({k: p[k] for k in ("id", "at", "pixels", "mask", "cells")} for p in new)]
    row["next_place_id"] = start + len(new)
    row["open"] = [*(o for o in row.get("open") or () if o is not point),
                   layer_rounds.may_open([*held, *new], has_cutout=(point or {}).get("has_cutout"))]
    return [p["id"] for p in new]


def _judged(la, grid):
    """Cells whose border was looked at before and has not changed since: what was cut then is not cut further."""
    import base64
    import zlib
    import numpy as np
    from scipy import ndimage

    row, there = la.extra.get("cells_judged"), None
    if row and row["grid"] == [*grid.area.shape, *map(int, (grid.ys[1:2].sum(), grid.xs[1:2].sum()))]:
        bits = np.frombuffer(zlib.decompress(base64.b64decode(row["there"])), np.uint8)
        there = np.unpackbits(bits, count=grid.area.size).reshape(grid.area.shape).astype(bool)
    return there


def _judge(la, grid, there):
    import base64
    import zlib
    import numpy as np

    la.extra["cells_judged"] = {"grid": [*grid.area.shape, *map(int, (grid.ys[1:2].sum(), grid.xs[1:2].sum()))],
                                "there": base64.b64encode(zlib.compress(np.packbits(there).tobytes(), 9)).decode()}


def _nearest(cells, sure):
    """The colour of the nearest cell in `sure`, for every cell."""
    from scipy import ndimage

    at = ndimage.distance_transform_edt(~sure, return_distances=False, return_indices=True)
    return cells[tuple(at)]


def _word(rgb):
    """The three colours of each pixel as one number."""
    import numpy as np

    rgb = np.ascontiguousarray(rgb if rgb.shape[2] == 4 else np.dstack((rgb, np.zeros(rgb.shape[:2], np.uint8))))
    return rgb.view(np.uint32)[..., 0] & np.uint32(int.from_bytes(bytes((255, 255, 255, 0)), sys.byteorder))


class _Held:
    """One layer as cells: where it is, in which colour, and whether that is the picture's own."""

    def __init__(self, la, grid, src, mine):
        import numpy as np

        self.la, self.mine = la, mine
        size = grid.area.shape
        part, cells, pixels = self.window = grid.part(la.bbox())       # all else of its raster is clear
        rgba = la.rgba[pixels]
        alpha = rgba[..., 3]
        total = part.sum(alpha)
        self.share = np.zeros(size, np.float32)
        self.share[cells] = total / (255 * part.area)
        same = _word(rgba) == src[pixels]
        same &= alpha > 0
        equal = part.sum(same)
        self.shown, self.exact, self.made = (np.zeros(size, bool) for _ in range(3))
        self.shown[cells] = 2 * equal >= np.maximum(part.sum(alpha > 0), 1)
        self.exact[cells] = equal == part.area
        self.exact &= self.share >= 1
        self.there = self.share >= .5 - 1e-6 if mine else self.share >= 1
        self.colour = np.zeros((*size, 3), np.uint8)
        self.colour[cells] = part.paint(rgba, alpha) if mine else part.colours(rgba)
        if la.made is not None:
            self.made[cells] = part.any(la.made[pixels])
        self.new = np.zeros(grid.area.shape, bool)      # cells it gets from another, in its own colour


def _settle(layers, picture, style, names, held=frozenset()):
    import copy
    import numpy as np
    from scipy import ndimage
    import layer_cleanup
    import layer_rounds

    grid = Cells(style, picture.shape)
    src = picture[..., :3]
    seen_solid = np.ones(grid.area.shape, bool) if picture.shape[2] == 3 else grid.sum(picture[..., 3] == 255) == grid.area
    size = style.get("cell") or style["grid_size"]
    real = [la for la in layers.ordered() if la.visible and la.blend == "normal" and la.role != "shadow" and la.opacity >= 1
            and not la.extra.get("rest_only") and not la.extra.get("moved_only") and la.alpha.any()]
    if not any(la.name in names for la in real):
        return {"changed": [], "cells": 0, "size": size}
    ground = grid.colours(src)
    words = _word(picture)
    stack = [_Held(la, grid, words, la.name in names) for la in real]
    del words
    bottom = stack[0]
    still = [h is bottom or h.la.role in ("background", "scene") for h in stack]

    # Who shows how much of each cell now, from the front to the back.
    clear, seen = np.ones(grid.shape, np.float32), []
    for h in reversed(stack):
        part, cells, pixels = h.window
        a = h.la.alpha[pixels].astype(np.float32) / 255
        mine_ = np.zeros(grid.area.shape, np.float32)
        mine_[cells] = part._by(np.add, a * clear[pixels]) / part.area
        seen.append(mine_)
        clear[pixels] *= 1 - a
    del clear
    seen = np.stack(seen[::-1])

    shared = seen.sum(axis=0) - seen.max(axis=0) > 1e-3                       # several show in it: each has it in its own colour
    front = len(stack) - 1 - (seen[::-1] > 1e-3).argmax(axis=0)
    front[~(seen > 1e-3).any(axis=0)] = -1
    for h in stack:
        h.shown &= ~shared
        h.exact &= ~shared

    # One owner for each cell: the front one of those that hold half of it, else the one that shows most.
    for h in stack:
        if h.mine and not h.there.any():                # a thing smaller than half a cell stays where it is densest
            h.there = h.share == h.share.max()
    mine = np.array([h.mine for h in stack])
    top = np.max([np.where(h.there, i, -1) for i, h in enumerate(stack)], axis=0)
    best = len(stack) - 1 - seen[::-1].argmax(axis=0)
    lone = (top < 0) & (seen.max(axis=0) > 0) & mine[best]
    for i, h in enumerate(stack):
        h.there |= lone & (best == i)
    top = np.where(lone, best, top)
    # Another behind it that shows a part of the same cell keeps it as hidden paint.
    second = np.where(np.arange(len(stack))[:, None, None] < top, seen, 0)
    under = np.any([h.there & (i < top) for i, h in enumerate(stack)], axis=0)
    shows = (second.max(axis=0) > 1e-3) & ~under
    best = len(stack) - 1 - second[::-1].argmax(axis=0)
    for i, h in enumerate(stack):
        if h.mine:
            keep = shows & (best == i) & ~h.there
            h.there |= keep
            h.new |= keep

    # What the picture shows in a cell is its owner's. A layer behind that got the same paint there has its own colour under it, but where
    # the owner's paint is made up: there the picture shows the layer behind, such as the belt that stays on the figure when the coat goes.
    up = np.any([h.made & (top == i) for i, h in enumerate(stack)], axis=0)
    for i, h in enumerate(stack):
        if not h.mine or h.la.name in held:
            continue
        twice = h.there & (top > i) & ~h.made & ~up & ~np.any(h.colour != ground, axis=2)
        sure = h.there & (top == i) & ~ndimage.binary_dilation(top > i, np.ones((3, 3)))
        if twice.any() and sure.any():
            h.colour = np.where(twice[..., None], _nearest(np.where(h.shown[..., None], ground, h.colour), sure), h.colour)
            h.shown &= ~twice
            h.exact &= ~twice
            h.new |= twice

    # Soft steps leave their thing for the layer behind.
    rims, asked = 0, {}
    for i, h in enumerate(stack):
        if not h.mine or still[i]:
            continue
        below = np.max([np.where(b.there, k, -1) for k, b in enumerate(stack[:i])], axis=0)
        cells = np.where(h.shown[..., None], ground, h.colour)
        behind, made = ground, np.zeros_like(h.made)
        if (below >= 0).any():
            under = np.zeros_like(ground)
            for k, b in enumerate(stack[:i]):
                at = below == k
                under[at] = np.where(b.shown[..., None], ground, b.colour)[at]
            sure = ndimage.binary_erosion(below >= 0, iterations=2, border_value=1)       # beside a hole lie soft steps of what was there
            behind, made = _nearest(under, sure if sure.any() else below >= 0), h.made
        sure = ~made & np.any(cells != ground, axis=2) | h.new
        if (old := _judged(h.la, grid)) is not None:    # beside what was taken away since, the border is a new one
            sure |= old & ~ndimage.binary_dilation(old & ~h.there, np.ones((3, 3)), iterations=2)
        _, _, asked_before, given = _asked(layers, h.la.name)
        opened = np.any([grid.any(m) for kind, m in given if kind == "light"] or [np.zeros_like(h.there)], axis=0) & (top == i)
        given = np.any([grid.any(m) for _, m in given], axis=0) & h.there if given else np.zeros_like(h.there)
        out, own = rim_mixes(cells, h.there, ground, made, behind, sure & ~given)
        out |= given & ~np.any(own != cells, axis=2)    # the caller says it is no drawn edge
        over = h.there & ~out & np.any(own != cells, axis=2)
        doubt = drawn_so(cells, (out | over) & (top == i) & ~made & ~given) if layers.tree else np.zeros_like(out)
        single = stands_alone(h.there, (out | over) & (top == i) & ~made & ~given) & ~doubt if layers.tree else np.zeros_like(out)
        if doubt.any() or single.any():
            asked[h.la.name] = doubt, single
        doubt = doubt | single
        for old in asked_before:                              # the caller was asked: these stay until the answer takes them
            doubt = doubt | grid.any(old)
        out, over = out & ~doubt, over & ~doubt
        if not i:
            out = np.zeros_like(out)
        h.colour = np.where(over[..., None], own, cells)
        h.shown &= ~over
        h.there &= ~out
        rims += int((out | over).sum())
        for k in range(i - 1, -1, -1):                  # the next one behind that is there, or else that lies beside it
            b = stack[k]
            if not out.any():
                break
            has = out & b.there & (below == k)
            sure = b.there & ~ndimage.binary_dilation(h.there | out, np.ones((3, 3)))
            sure = sure if sure.any() else b.there & ~out
            fresh = has & b.shown & ~b.made & (top == i) & ~opened & (b.la.name not in held)
            if fresh.any() and sure.any():
                b.colour = np.where(fresh[..., None], _nearest(np.where(b.shown[..., None], ground, b.colour), sure), b.colour)
                b.shown &= ~fresh
                b.new |= fresh
            out = out & ~has
            near = out & (b.la.name not in held) & (below < 0) & (given | ndimage.binary_dilation(b.there, np.ones((3, 3)), iterations=2))
            if near.any() and sure.any():
                b.colour = np.where(near[..., None], _nearest(np.where(b.shown[..., None], ground, b.colour), sure), b.colour)
                b.there |= near
                b.shown = b.shown & ~near | near & opened       # through an opening the picture itself shows what lies behind
                b.new |= near
                out = out & ~near
        h.there |= out                                  # nobody lies behind: it stays with the thing

    # A cell that nobody has goes to the nearest layer behind.
    lent = [la for la in layers.ordered() if la.visible and layers.rest_patch_carrier(la)]
    bare = ~np.any([h.there for h in stack], axis=0) & seen_solid & np.any([*(h.share > 0 for h in stack if h.mine), *(grid.any(la.alpha > 0) for la in lent)], axis=0)
    if bare.any():
        far = np.stack([ndimage.distance_transform_edt(~h.there) if h.there.any() and h.la.name not in held else np.full(bare.shape, np.inf) for h in stack])
        best, bare = far.argmin(axis=0), bare & np.isfinite(far.min(axis=0))
        for i, h in enumerate(stack):
            at = bare & (best == i)
            if at.any():
                h.colour = np.where(at[..., None], _nearest(np.where(h.shown[..., None], ground, h.colour), h.there), h.colour)
                h.there |= at
                h.shown &= ~at
                h.new |= at

    # The layers, only where a cell of theirs is another one now.
    done = {"changed": [], "cells": 0, "size": size}
    all_before, tree = list(layers.layers), copy.deepcopy(layers.tree)
    was = {}

    def open_(la):
        if la.name not in was:
            was[la.name] = la, la.rgba, la.made, la.completed, dict(la.extra), list(la.ways)
            la.rgba = la.rgba.copy()
            la.made = None if la.made is None else la.made.copy()
        return la

    changed, touched = [], np.zeros(grid.area.shape, bool)
    owner = np.max([np.where(h.there, i, -1) for i, h in enumerate(stack)], axis=0)
    for i, h in enumerate(stack):
        own_pixels = h.shown & (h.exact | (owner == i))
        do = (h.there & ~(h.exact & own_pixels) | ~h.there & (h.share > 0) if h.mine else h.new) & seen_solid
        made = None
        if h.la.made is not None and h.mine:
            part, cells, pixels = h.window
            made = np.zeros_like(h.la.made)
            old = h.la.made[pixels]
            made[pixels] = np.where(part.spread(seen_solid[cells]), part.spread(part._by(np.maximum, old) * h.there[cells]), old)
        at = grid.pixels(do)
        cell = grid.row[at[0]], grid.col[at[1]]
        new = np.column_stack((np.where(own_pixels[cell][:, None], src[at], np.where(h.shown[..., None], ground, h.colour)[cell]),
                               np.where(h.there[cell], 255, 0))).astype(np.uint8)
        new[~h.there[cell], :3] = 0
        differs = (new != h.la.rgba[at]).any(axis=1) & ((new[:, 3] > 0) | (h.la.alpha[at] > 0))
        paint = made is not None and not np.array_equal(made, h.la.made)
        if not differs.any() and not paint:
            continue
        la = open_(h.la)
        at = tuple(k[differs] for k in at)
        la.rgba[at] = new[differs]
        touched[grid.row[at[0]], grid.col[at[1]]] = True
        if paint:
            la.made, la.completed = made, made > 0
        if (h.new & h.there & seen_solid).any():
            layer_cleanup.record_paint(la, grid.spread(h.new & h.there & seen_solid), {"way": "pixel_cell"})
        changed.append(la.name)

    # The corrections at rest: whole cells of the picture, where the layers alone do not give it.
    place = {h.la.name: i for i, h in enumerate(stack)}
    patches = [la for la in layers.ordered() if la.visible and (on := layers.rest_patch_carrier(la)) in place
               and (on in names or on in changed or la.name in names)]
    ragged = any(not np.array_equal(grid.whole(la.alpha > 0), la.alpha == 255) for la in patches)
    if changed or ragged:
        # Only where a cell changed or a correction lies can the picture at rest differ.
        where = touched.copy()
        for la in patches:
            where |= grid.any(la.alpha > 0)
        spots = grid.pixels(where & seen_solid)
        deltas = {la.name: la.extra.pop("rest_delta") for la in patches if "rest_delta" in la.extra and open_(la)}
        held = np.full(grid.area.shape, -1)
        for la in patches:
            held = np.maximum(held, np.where(grid.any(la.alpha > 0), place[layers.rest_patch_carrier(la)], -1))
            la.visible = False
        now = layer_cleanup._composed(layers, spots) if len(spots[0]) else np.zeros((0, 4), np.uint8)
        for la in patches:
            la.visible = True
        wrong = np.any(now[:, :3] != src[spots], axis=1) | (now[:, 3] != 255)
        off = np.zeros(grid.area.shape, bool)
        off[grid.row[spots[0][wrong]], grid.col[spots[1][wrong]]] = True
        late = []
        carrier = np.maximum(np.maximum(held, front), np.where(front < 0, owner, -1))
        others = [la for la in layers.ordered() if la.visible and la.opacity and not layers.rest_patch_carrier(la)]
        above = np.full(grid.area.shape, -1)            # what lies on top there, also a shadow
        for n, la in enumerate(others):
            above = np.where(grid.any(la.alpha > 0), n, above)
        level = {la.name: n for n, la in enumerate(others)}
        used, order = set(), layers.ordered()
        for i, h in enumerate(stack):
            here = off & (carrier == i)
            if not here.any():
                continue
            own = [la for la in patches if layers.rest_patch_carrier(la) == h.la.name]
            after = order[order.index(h.la) + 1:]
            close = after[0] if after and after[0] in own else None
            last = max(la.z for la in others)
            far = next((la for la in own if la is not close and la.z > last), None)
            low = here & (above <= level[h.la.name])
            for cells, old, on_top in ((low, close, False), (here & ~low, far, True)):
                if not cells.any():
                    continue
                at = grid.pixels(cells)
                if old is None:
                    old = layer_cleanup.rest_patch(layers, h.la, at, src[at], top=on_top, suffix="cell_rest")
                    fresh = True
                else:
                    want = np.zeros_like(old.rgba)
                    want[at] = np.column_stack((src[at], np.full(len(at[0]), 255, np.uint8)))
                    fresh = not np.array_equal(want, old.rgba) or (old.name in deltas) != on_top
                    if fresh:
                        open_(old).rgba = want
                        layer_cleanup._rest_patch_box(layers, old)
                used.add(old.name)
                if fresh:
                    changed.append(old.name)
                    if on_top:
                        x0, y0, x1, y1 = old.bbox()
                        paint, mine = np.zeros((y1 - y0, x1 - x0, 3), np.int16), cells[grid.row[spots[0]], grid.col[spots[1]]]
                        paint[at[0] - y0, at[1] - x0] = src[at].astype(np.int16) - now[mine, :3]
                        late.append((old, {"box": [x0, y0, x1, y1], "pixels": paint}))
                elif old.name in deltas:
                    late.append((old, deltas[old.name]))
        for la in patches:
            if la.name not in used:
                open_(la).rgba = np.zeros_like(la.rgba)
                layer_cleanup._rest_patch_box(layers, la)
                changed.append(la.name)
        changed = list(dict.fromkeys(changed))
        layer_rounds._only_hidden(layers, names=set(changed))
        now = layer_cleanup._composed(layers, spots) if len(spots[0]) else now
        if np.any(now[:, :3] != src[spots]) or np.any(now[:, 3] != 255):
            for la, la.rgba, la.made, la.completed, la.extra, la.ways in was.values():
                pass
            layers.layers, layers.tree = all_before, tree
            return {**done, "note": "the picture at rest would have changed"}
        for la, delta in late:
            la.extra["rest_delta"] = delta
    for h, fixed in zip(stack, still):
        if h.mine and not fixed:
            _judge(h.la, grid, h.there)
            for p in (_asked(layers, h.la.name)[0] or {}).get("rims_asked") or ():
                if p.get("answer") == "drop":
                    p["answer"] = "dropped"
    near = 2 * int(np.ceil(np.sqrt(grid.area.max())))
    numbered = {name: ids for name, (rows, single) in asked.items()       # the single cells of one thing are one question
                if (ids := [*ask(layers, name, grid.spread(rows), near=near), *ask(layers, name, grid.spread(single), near=max(grid.shape))])}
    if not changed and not numbered:
        return done
    return {"changed": changed, "cells": int(touched.sum()), "rims": rims, "size": size, **({"asked": numbered} if numbered else {})}
