"""The own colour and the cover of lines too thin to hold a pixel that shows their ink alone."""

import cv2
import numpy as np
from scipy import ndimage as ndi

WIDE = 5        # a line has paper on both sides this many pixels apart at most
BUNCH = 8       # and this many where the matte is unsure, as where lines run together
SURE = 230      # from this opacity on the matte is sure of the thing
PAPER = .06     # RGB distance up to which a pixel shows the paper
FAINT = .12     # a line with less contrast than this has no ink to tell
EVEN = .85      # share of the clear pixels around that have to show one colour
FAIR = .6       # share that is enough where a line runs on from such an even place, past a mark on the paper
OPEN = .4       # and this share of all pixels there has to be cleared paper of that colour
GROUND = 6      # how far the paper is averaged
ALONG = 16      # how far along a line its ink is looked for
BESIDE = 6      # and how many blocks of 8 px around it the ink of the drawing is
RATIO = .4      # a line with less contrast than this share of the drawing's ink is light itself
NARROW = 1.9    # a line whose summed contrast is wider than this many times its strongest pixel shows its own colour
FAR = .38       # and this far from the paper its own strongest pixels near by have to lie
OPAQUE = 250    # what the matte holds for opaque stays so
WHOLE = .8      # share of a line that has to be solved, or it stays as it was
THIN = .25      # a line has a gap where it falls under this share of its usual opacity
ASIDE = .04     # how far a pixel may lie off the straight mix of paper and ink
WAYS = ((0, 1, 1.), (1, 0, 1.), (1, 1, 2 ** .5), (1, -1, 2 ** .5))


def _apart(one, two):
    off = one - two
    return np.sqrt(np.einsum("ijk,ijk->ij", off, off))


def _paper(rgb, clear):
    """(colour of the paper around every pixel, where it is one even colour, where most of it is) from the cleared pixels."""
    def blur(values):
        return cv2.GaussianBlur(values, (0, 0), GROUND, borderType=cv2.BORDER_REFLECT)

    def mean(where):
        weight = where.astype(np.float32)
        total = blur(weight)
        return blur(rgb * weight[..., None]) / np.maximum(total, 1e-6)[..., None], total

    def like(colour, limit):
        return clear & (_apart(rgb, colour) < limit)

    first, seen = mean(clear)
    colour, _ = mean(like(first, 2 * PAPER))
    same = blur(like(colour, PAPER * 2 / 3).astype(np.float32))
    even = (same > .02) & (same > EVEN * seen)
    even &= cv2.blur(even.astype(np.float32), (2 * GROUND + 1,) * 2) > .9      # no patches
    return colour, even, even | (same > OPEN) & (same > FAIR * seen)


def _moved(values, dy, dx, fill=0):
    out = np.full_like(values, fill)
    h, w = values.shape[:2]
    out[max(0, -dy):h - max(0, dy), max(0, -dx):w - max(0, dx)] = values[max(0, dy):h + min(0, dy), max(0, dx):w + min(0, dx)]
    return out


def _between(paper, contrast):
    """(width, summed contrast, whether it is paler than both sides) between two pixels of paper, on the shortest way."""
    best, across = np.full(paper.shape, np.inf, np.float32), np.zeros(paper.shape, np.float32)
    inside = np.zeros_like(paper)
    for dy, dx, long in WAYS:
        steps, total = np.zeros((2, *paper.shape), np.float32), contrast.copy()
        beside = np.zeros((2, *paper.shape), np.float32)
        for side, sign in enumerate((1, -1)):
            open_, reach = ~paper, np.full(paper.shape, np.inf, np.float32)
            for step in range(1, BUNCH + 1):
                there = _moved(paper, sign * step * dy, sign * step * dx)
                reach[open_ & there] = step
                open_ &= ~there
                seen = np.where(open_, _moved(contrast, sign * step * dy, sign * step * dx), 0)
                total += seen
                beside[side] = np.maximum(beside[side], seen)
            steps[side] = reach
        wide = (steps.sum(axis=0) - 1) * long
        shorter = ~paper & (wide <= BUNCH) & (wide < best)
        best[shorter], across[shorter] = wide[shorter], total[shorter] * long
        inside[shorter] = (beside.min(axis=0) > contrast + .1)[shorter]
    return best, across, inside


def _further(vector, seen, off, there):
    """Take the candidate's distance from the paper where the pixel `seen` is a mix of both and it lies further out."""
    new = np.linalg.norm(off, axis=1)
    along = (seen * off).sum(axis=1) / np.maximum(new, 1e-6)
    aside = np.sqrt(np.maximum((seen ** 2).sum(axis=1) - along ** 2, 0))
    take = there & (along > 0) & (aside < np.maximum(ASIDE, .3 * along)) & (new > np.linalg.norm(vector, axis=1))
    vector[take] = off[take]


def _inks(rgb, ground, contrast, alpha, labels, rim, across, y, x):
    """(own colour of the line at every pixel y, x as a distance from its paper, whether it is told there)."""
    h, w = labels.shape
    own = ground[y, x]
    first = rgb[y, x] - own
    ink = first.copy()
    reach = [*range(-ALONG, -3, 2), *range(-3, 4), *range(4, ALONG + 1, 2)]
    for dy in reach:
        for dx in reach:
            yy, xx = np.clip(y + dy, 0, h - 1), np.clip(x + dx, 0, w - 1)
            _further(ink, first, rgb[yy, xx] - own, (labels[yy, xx] == labels[y, x]) & ~rim[yy, xx])
    own_far = np.linalg.norm(ink, axis=1) >= FAR
    # Too narrow for one pure pixel: the drawing's own ink near by tells how far the line would go.
    peak = ndi.maximum_filter(np.where(labels > 0, contrast, 0), 5)[y, x]
    lone = ndi.maximum_filter(np.where((labels > 0) & ~rim, contrast, 0), 2 * ALONG + 1)[y, x]
    strong = np.where(lone > 0, np.minimum(lone, peak), peak)       # the rim of a wide thing is stronger than a pale line on it

    def most_of(yes):       # neighbours on a line decide together, else it comes out dotted
        votes = np.zeros((2, h, w), np.float32)
        votes[0][y, x], votes[1][y, x] = yes, 1
        return np.divide(*(ndi.uniform_filter(vote, 11)[y, x] for vote in votes)) > .5

    narrow = most_of(ndi.minimum_filter(np.where(labels > 0, across, np.inf), 3)[y, x] < NARROW * peak)
    if narrow.any():
        size = 8
        sure = (alpha >= 128) | (labels > 0)
        grid = tuple(-(-n // size) for n in (h, w))
        light = np.where(sure, rgb.sum(axis=2), np.nan)
        light = np.pad(light, ((0, grid[0] * size - h), (0, grid[1] * size - w)), constant_values=np.nan)
        blocks = light.reshape(grid[0], size, grid[1], size).swapaxes(1, 2).reshape(*grid, -1)
        limit, most = np.maximum(np.linalg.norm(ink, axis=1), strong) / RATIO, ink.copy()
        for pick, empty in ((np.argmin, np.inf), (np.argmax, -np.inf)):
            at = pick(np.where(np.isnan(blocks), empty, blocks), axis=2)
            by, bx = np.indices(grid)
            colour = rgb[np.minimum(by * size + at // size, h - 1), np.minimum(bx * size + at % size, w - 1)]
            there = ~np.isnan(blocks).all(axis=2)
            for dy in range(-BESIDE, BESIDE + 1):
                for dx in range(-BESIDE, BESIDE + 1):
                    yy, xx = np.clip(y // size + dy, 0, grid[0] - 1), np.clip(x // size + dx, 0, grid[1] - 1)
                    _further(most, first, colour[yy, xx] - own, there[yy, xx] & narrow)
        near = most_of(np.linalg.norm(most, axis=1) <= limit)
        ink[near] = most[near]
    # Without such an ink it is a paler thing beside the line.
    told = np.linalg.norm(ink, axis=1) >= np.maximum(FAINT, .8 * strong)
    return ink, told & own_far


def _whole(told, stroke, painted, was, now):
    """(`told` without the lines, from crossing to crossing, that would be solved in part or come apart, least opacity).

    Where a line falls out of sight for a pixel here and there, its least opacity there keeps it in one piece."""
    from skimage.morphology import skeletonize

    spine = skeletonize(stroke | told)
    joints = spine & (ndi.convolve(spine.astype(np.uint8), np.ones((3, 3), np.uint8), mode="constant") > 3)
    lines, count = ndi.label(spine & ~ndi.binary_dilation(joints, np.ones((3, 3))), np.ones((3, 3)))
    long = np.bincount(lines.ravel(), minlength=count + 1) > 2 * WIDE      # a stub between two crossings goes with the line beside it
    long[0] = False
    on = long[lines]
    if not on.any():
        return told, np.zeros_like(now)
    where = lines[tuple(ndi.distance_transform_edt(~on, return_indices=True, return_distances=False))]
    names = lines[on]
    length = np.bincount(names, minlength=count + 1)
    solved = np.bincount(names, ndi.binary_dilation(told, np.ones((3, 3)))[on], count + 1)
    usual = np.zeros(count + 1)
    usual[1:] = ndi.median(ndi.maximum_filter(now, 3)[on], names, np.arange(1, count + 1))
    near = ndi.binary_dilation(on, np.ones((3, 3)))
    sight = np.maximum(13, np.ceil(THIN * usual))[where]
    least = np.where(on & told & (now < sight), np.minimum(sight, was), 0).astype(np.uint8)
    least[np.bincount(names, least[on] > 0, count + 1)[where] > (1 - WHOLE) * length[where]] = 0

    def pieces(alpha):
        parts, _ = ndi.label(near & (alpha >= sight), np.ones((3, 3)))
        return np.bincount(np.unique(np.stack((parts[on], names))[:, parts[on] > 0], axis=1)[1], minlength=count + 1)

    before, after = pieces(was), pieces(np.maximum(now, least))
    drawn, over = (np.bincount(where[part], minlength=count + 1) for part in (stroke, painted))
    good = long & (solved >= WHOLE * length) & (over <= (1 - WHOLE) * drawn) & (after <= np.maximum(before, 1)) & (after >= np.minimum(before, 1))
    return told & good[where], least


def own_ink(source, image, *, leave=None):
    """`image` with every thin line in its ink's colour, and as opaque as it covers the paper in `source`.

    On the paper it looks as before. A line between two different grounds, on uneven ground or beside the
    thing itself stays, and so does one that is only a little darker or lighter than its paper. `leave` marks
    pixels that are settled."""
    kept = image[..., 3] > 0
    if min(kept.shape) <= BUNCH or not kept.any() or kept.all():
        return image
    rows, columns = (np.flatnonzero(kept.any(axis=axis)) for axis in (1, 0))
    rect = tuple(slice(max(0, line[0] - 32), line[-1] + 33) for line in (rows, columns))
    out = image.copy()
    out[rect] = _own_ink(source[rect], image[rect], None if leave is None else leave[rect])
    return out


def _own_ink(source, image, leave):
    alpha = image[..., 3]
    kept = alpha > 0
    rgb = source[..., :3].astype(np.float32) / 255
    clear = alpha <= 12

    def look():
        ground, even, fair = _paper(rgb, clear)
        contrast = _apart(rgb, ground)
        return ground, even, fair, contrast, even & (contrast < PAPER)

    ground, even, fair, contrast, plain = look()
    for _ in range(7):      # haze in the paper's colour is paper, and tells for what lies further in
        more = plain & (alpha < SURE) & ~clear
        if not more.any():
            break
        clear |= more
        ground, even, fair, contrast, plain = look()
    paper = plain & (alpha < SURE) | fair & clear & (contrast < PAPER)
    wide = ndi.binary_opening(kept & ~paper, np.ones((BUNCH, BUNCH)))
    # A speck of paper between lines is paper too where the matte is sure of it. In a wide thing it is a glint.
    specks, count = ndi.label(plain & ~paper)
    size = np.bincount(specks.ravel())
    size[np.unique(specks[ndi.binary_dilation(wide, np.ones((3, 3)))])] = 0
    paper |= (size[specks] > 0) & (size[specks] <= WIDE * WIDE // 2) & (specks > 0)
    width, across, inside = _between(paper, contrast)
    line = fair & (contrast >= PAPER) & ((width <= WIDE) | (width <= BUNCH) & (alpha < SURE))
    pale, _ = ndi.label(line & inside & (alpha >= SURE), np.ones((3, 3)))
    line &= (pale == 0) | (np.bincount(pale.ravel())[pale] <= WIDE)       # the pale middle of an outlined thing is its own
    # A bar about as wide as the limit is a line in one row and none in the next: two thirds of it decide.
    thick = fair & kept & (contrast >= PAPER) & ~line & ~ndi.binary_dilation(wide, np.ones((3, 3)), iterations=3)
    line &= cv2.blur(line.astype(np.float32), (11, 11)) * 2 > cv2.blur(thick.astype(np.float32), (11, 11))
    if leave is not None:
        line &= ~leave
    runs, count = ndi.label(line, np.ones((3, 3)))
    known = np.bincount(runs.ravel(), (even & line).ravel(), count + 1) >= np.maximum(WIDE, .3 * np.bincount(runs.ravel()))
    line &= even | known[runs]
    # Painted or spilled pixels are not the source any more: their colour on the paper is another one.
    y, x = np.nonzero(line & kept)
    share, seen, there = alpha[y, x, None] / 255., image[y, x, :3] / 255., rgb[y, x]
    painted = np.zeros_like(line)
    painted[y, x] = ~((np.abs(seen * share + ground[y, x] * (1 - share) - there).max(axis=1) < .06)
                       | (np.abs(seen - there).max(axis=1) < .02))
    line &= ~painted
    # The corner of a wide thing is no line, and its mixed rim says nothing about the ink of one.
    rim = ndi.binary_dilation(wide, np.ones((3, 3)), iterations=3)
    labels, count = ndi.label(line, np.ones((3, 3)))
    if not count:
        return image
    line &= np.isin(labels, np.unique(labels[line & ~rim]))
    labels[~line] = 0
    strongest = np.zeros(count + 1, np.float32)
    np.maximum.at(strongest, labels.ravel(), np.where(line, contrast, 0).ravel())
    line &= (strongest[labels] >= FAINT) & kept
    y, x = np.nonzero(line)
    if not len(y):
        return image
    ink, told = _inks(rgb, ground, contrast, alpha, labels, rim, across, y, x)
    def share(ink, y, x):
        seen = rgb[y, x] - ground[y, x]
        return np.clip((seen * ink).sum(axis=1) / np.maximum((ink ** 2).sum(axis=1), 1e-6), 0, 1)

    line, now = np.zeros_like(line), alpha.copy()
    line[y[told], x[told]] = True
    now[line] = np.minimum(np.rint(share(ink, y, x) * 255).astype(np.uint8), alpha[y, x])[told]
    now[alpha >= OPAQUE] = 255
    line, least = _whole(line, (alpha > 12) & (contrast >= PAPER) & ~wide, painted, alpha, now)
    told &= line[y, x]
    y, x, ink = y[told], x[told], ink[told]
    if not len(y):
        return image
    # The paper beside a line that the matte half kept is paper: it gets the share it has, none.
    full = np.zeros_like(ground)
    full[y, x] = ink
    away = ndi.distance_transform_edt(~line)
    haze = kept & paper & ~line & even & (alpha < OPAQUE)
    patches, count = ndi.label(haze, np.ones((3, 3)))
    among = np.bincount(patches.ravel(), (away <= ALONG).ravel()) > .5 * np.bincount(patches.ravel())
    near = haze & ((away <= 2.9) | among[patches])
    if leave is not None:
        near &= ~leave
    ny, nx = np.nonzero(near)
    if len(ny):
        nearest = ndi.distance_transform_edt(~line, return_indices=True, return_distances=False)
        full[ny, nx] = full[tuple(nearest[:, ny, nx])]
        y, x = np.concatenate((y, ny)), np.concatenate((x, nx))
    ink, own, seen = full[y, x], ground[y, x], rgb[y, x] - ground[y, x]
    cover = share(ink, y, x)
    was = alpha[y, x]
    now = np.minimum(np.maximum(np.rint(cover * 255).astype(np.uint8), np.where(line[y, x], least[y, x], 0)), was)       # nothing that was given up comes back
    now[now <= 12] = 0
    cover = np.where(now > cover * 255 + 1, now / 255., cover)
    colour = own + ink + seen - cover[:, None] * ink      # what is no mix of the two stays as faint as it is
    firm = was >= OPAQUE        # it takes the colour of the purest pixel that touches it
    beside, fy, fx = seen[firm].copy(), y[firm], x[firm]
    for dy, dx in np.ndindex(3, 3):
        yy, xx = np.clip(fy + dy - 1, 0, alpha.shape[0] - 1), np.clip(fx + dx - 1, 0, alpha.shape[1] - 1)
        _further(beside, seen[firm], rgb[yy, xx] - own[firm], line[yy, xx])
    now[firm], colour[firm] = was[firm], own[firm] + beside
    colour = np.rint(colour.clip(0, 1) * 255).astype(np.uint8) * (now > 0)[:, None]
    moved = (was > 12) & ((was - now > 8) | (np.abs(colour.astype(int) - image[y, x, :3]).max(axis=1) > 12))
    # A pixel that is unmixed already is never mixed again.
    pure = np.linalg.norm(image[y, x, :3] / 255. - own, axis=1)
    moved &= (now == 0) | (np.linalg.norm(colour / 255. - own, axis=1) > pure - .04)
    y, x = y[moved], x[moved]
    out = image.copy()
    out[y, x, :3], out[y, x, 3] = colour[moved], now[moved]
    return out
