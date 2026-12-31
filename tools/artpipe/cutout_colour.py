"""CPU colour estimates for cutouts with an existing alpha channel."""

from pathlib import Path

import numpy as np
from scipy import ndimage as ndi


def soft_boxes(source, target, *, tile=256, margin=48):
    """Fit tight boxes around soft pixels, retaining foreground and backdrop context."""
    h, w = target.shape
    for top in range(0, h, tile):
        for left in range(0, w, tile):
            y, x = np.nonzero(target[top:top+tile, left:left+tile])
            if not len(y):
                continue
            ys = slice(max(0, top + y.min() - margin), min(h, top + y.max() + margin + 1))
            xs = slice(max(0, left + x.min() - margin), min(w, left + x.max() + margin + 1))
            # Authored transparency is not an observation of opaque backdrop colour.
            if source.shape[-1] == 4 and np.any(source[ys, xs, 3] != 255):
                continue
            row = y + top
            col = x + left
            yield ys, xs, row, col


def strands(source, alpha, *, region=None):
    """Use local multilevel foreground estimates while keeping the matte fixed."""
    from cutout import matting_library

    rgba = np.dstack((source[..., :3], alpha))
    rgba[alpha == 0, :3] = 0
    partial = (alpha > 0) & (alpha < 255)
    if region is not None:
        partial &= region
    estimate = None
    for ys, xs, y, x in soft_boxes(source, partial):
        if estimate is None:
            estimate = matting_library().estimate_foreground_ml
        rgb = estimate(source[ys, xs, :3].astype(np.float32) / 255, alpha[ys, xs].astype(np.float32) / 255)
        rgba[y, x, :3] = np.rint(rgb[y - ys.start, x - xs.start].clip(0, 1) * 255).astype(np.uint8)
    return rgba


RIM = 3          # how far the ground's colour is looked for behind an edge, in pixels
THIN = 8         # a part up to this wide is all rim
UNLIKE = .15     # how far a pixel's colour may lie from every mix of thing and ground, as a share of their distance
ALIKE = .02      # with a smaller squared RGB distance thing and ground are too alike to tell a mix
BESIDE = 6       # a line this close outside the cut, in a colour the ground beyond it does not have, may belong to the thing
OTHER = .08      # squared RGB distance from which such a line has another colour than the ground
SETTLED = RIM + THIN // 2     # what one pass thins moves the rim inward by this much at most, so a later pass leaves it alone


def rim_parts(alpha):
    """(pixels that may be a mix, sure inside of the thing, sure ground) of a matte."""
    kept = alpha > 12
    depth = ndi.distance_transform_edt(np.pad(kept, 1, mode="edge"))[1:-1, 1:-1]
    thin = kept & ~ndi.binary_dilation(depth > THIN / 2, iterations=THIN // 2)
    # The middle line of a thin part shows the thing's own colour best.
    middle = thin & (depth >= ndi.maximum_filter(depth, 3) - .01) & (alpha >= 230)
    inside = kept & (depth > RIM) & (alpha >= 250) | middle
    return kept & ((depth <= RIM) | thin), inside, ~kept & (ndi.distance_transform_edt(~kept) > 1.5)


def lines_beside(rgb, kept, ground):
    """The pixels of `ground` close to the cut whose colour the ground further out does not have.

    A dark line between thing and ground says nothing about where the thing ends: an outline, a shadow, an underside."""
    distance = ndi.distance_transform_edt(~kept)
    beyond = ground & (distance > BESIDE)
    y, x = np.nonzero(ground & ~beyond)
    lines = np.zeros_like(ground)
    if not (len(y) and beyond.any()):
        return lines
    away, nearest = ndi.distance_transform_edt(~beyond, return_indices=True)
    (gy, gx), seen, off = nearest[:, y, x], rgb[y, x], np.full(len(y), np.inf, np.float32)
    for dy in range(-4, 5, 2):
        for dx in range(-4, 5, 2):
            yy, xx = np.clip(gy + dy, 0, ground.shape[0] - 1), np.clip(gx + dx, 0, ground.shape[1] - 1)
            there = ((seen - rgb[yy, xx]) ** 2).sum(axis=1)
            off = np.where(beyond[yy, xx], np.minimum(off, there), off)
    lines[y, x] = (off >= OTHER) & (away[y, x] <= 2 * BESIDE)
    return lines


PURE = .1        # up to this share of the thing a pixel counts as unmixed ground


def rim_share(rgb, kept, mixed, inside, ground):
    """(share, strange) of `ground_share` as pictures, and where a line beside the cut leaves it unclear what a rim is.

    Colours of a line beside the cut are ground for a rim that is a mix with them, as beside a shadow. They are
    none where the cut runs through the line. The outermost kept pixel tells for those behind it: there it has the
    line's own colour, or a colour that the thing also has further in. Without the latter it is unclear, and stays."""
    share, strange = np.ones(mixed.shape, np.float32), np.zeros_like(mixed)
    unclear = np.zeros_like(mixed)
    y, x = np.nonzero(mixed)
    share[y, x], strange[y, x] = ground_share(rgb, inside, ground, y, x)
    lines = lines_beside(rgb, kept, ground)
    if not lines.any():
        return share, strange, unclear
    near = ndi.binary_dilation(lines, np.ones((3, 3)), iterations=RIM + THIN)[y, x]
    y, x = y[near], x[near]
    without, odd = share.copy(), strange.copy()
    without[y, x], odd[y, x] = ground_share(rgb, inside, ground & ~lines, y, x)
    disputed = without - share > .1
    outer = disputed & ndi.binary_dilation(~kept)
    y, x = np.nonzero(outer)
    if not len(y):
        return without, odd, unclear
    off = np.full(len(y), np.inf, np.float32)
    for dy in range(-RIM - 4, RIM + 5):
        for dx in range(-RIM - 4, RIM + 5):
            yy, xx = np.clip(y + dy, 0, kept.shape[0] - 1), np.clip(x + dx, 0, kept.shape[1] - 1)
            off = np.where(inside[yy, xx], np.minimum(off, ((rgb[y, x] - rgb[yy, xx]) ** 2).sum(axis=1)), off)
    votes = np.zeros((2, *kept.shape), np.float32)
    votes[0][y, x] = own = off < ALIKE
    votes[1][y, x] = own | (share[y, x] <= PURE)
    count = ndi.uniform_filter(outer.astype(np.float32), 9)
    own, stays = (ndi.uniform_filter(vote, 9)[y, x] >= .5 * count[y, x] for vote in votes)
    # Every disputed pixel follows the outermost one next to it. It only falls behind one that is a mix.
    away, nearest = ndi.distance_transform_edt(~outer, return_indices=True)
    said = np.zeros((2, *kept.shape), bool)
    said[0][y, x], said[1][y, x] = ~stays, stays & ~own
    falls, unclear = (part[tuple(nearest)] & disputed & (away <= RIM + 1) for part in said)
    stays, unclear = disputed & ~falls, unclear & (share <= PURE)
    share, strange[stays] = np.where(falls, share, np.maximum(share, without)), odd[stays]
    return share, strange, unclear


def still_done(done, was, now):
    """What rims has done and still holds. Where the opacity is another one than it was then, the edge is new."""
    return done & ~ndi.binary_dilation(was != now, iterations=RIM)


def rims_mark(cutout_path, alpha):
    """Where rims has finished this cutout, from the `rims-done.png` beside it, or None.

    That file holds the mark and the opacity it was made for, so it says nothing about another layer."""
    from PIL import Image

    file = Path(cutout_path).with_name("rims-done.png")
    if not file.is_file():
        return None
    with Image.open(file) as image:
        if image.mode != "LA" or image.size != alpha.shape[::-1]:
            return None
        done, was = np.moveaxis(np.asarray(image), 2, 0)
    done = still_done(done >= 128, was, alpha)
    return done if done.any() else None


def write_rims_mark(folder, done, alpha):
    from PIL import Image

    Image.fromarray(np.dstack((done.astype(np.uint8) * 255, alpha))).save(Path(folder) / "rims-done.png")


def ground_share(rgb, inside, ground, y, x):
    """(how much of the thing the colour of each pixel shows, whether no mix of thing and ground explains it).

    The ground close by may have several colours, as a window has with its bars. The one that explains the pixel best counts."""
    near = [ndi.distance_transform_edt(~part, return_distances=False, return_indices=True)[:, y, x]
            for part in (inside, ground)]
    seen, own, (gy, gx) = rgb[y, x], rgb[tuple(near[0])], near[1]
    share, strange, best = np.ones(len(y), np.float32), np.zeros(len(y), bool), np.full(len(y), np.inf, np.float32)
    steps = sorted(((dy, dx) for dy in range(-4, 5, 2) for dx in range(-4, 5, 2)), key=lambda step: step[0]**2 + step[1]**2)
    for dy, dx in steps:
        yy, xx = np.clip(gy + dy, 0, ground.shape[0] - 1), np.clip(gx + dx, 0, ground.shape[1] - 1)
        behind = rgb[yy, xx]
        line = own - behind
        length = (line ** 2).sum(axis=1)
        told = ground[yy, xx] & (length >= ALIKE)
        part = (((seen - behind) * line).sum(axis=1) / np.maximum(length, 1e-4)).clip(0, 1)
        off = np.linalg.norm(seen - behind - part[:, None] * line, axis=1) / np.sqrt(np.maximum(length, 1e-4))
        if (dy, dx) == (0, 0):
            strange = told & (off > UNLIKE)
        better = told & (off <= UNLIKE) & (off < best)
        share[better], best[better], strange[better] = part[better], off[better], False
    return share, strange


def rims(source, image, *, region=None, named=None, unclear=None, device="auto", work_dir=None):
    """Fit opacity and colour of a finished cutout together where the ground may shine through: at the rim and on thin parts.

    ViTMatte fits the opacity. It may only fall, and only as far as the pixel's own colour lies towards
    the ground beside it, so a thin part in its own colour stays whole. A pixel that is no mix of the two
    keeps its opacity, and one beside paint the source does not have stays as it is. A pixel gets a new
    colour when its opacity falls or its own colour is such a mix. Where the caller has asked for rims by
    name, in `named`, every soft pixel of the rim does. With `region`, no pixel outside it changes.
    The mask `unclear` gets the pixels that stay though they may be ground, see `rim_share`."""
    from tempfile import TemporaryDirectory

    from PIL import Image
    from cutout import matting_library
    from layer_fill_flat_pixel import detect_fill_style
    import layer_matte

    result, alpha = image.copy(), image[..., 3]
    mixed, inside, ground = rim_parts(alpha)
    if region is not None:
        mixed &= region
    paint = source[..., :3]
    hidden = source[..., 3] < 255 if source.shape[-1] == 4 else np.zeros_like(mixed)
    if hidden.any():                         # hidden colour under authored transparency is no evidence
        inside, ground = inside & ~hidden, ground & ~hidden
        mixed &= ~ndi.binary_dilation(hidden, iterations=RIM + 1)
        if not hidden.all():
            paint = paint[tuple(ndi.distance_transform_edt(hidden, return_distances=False, return_indices=True))]
    painted = (alpha >= 250) & (np.abs(source[..., :3].astype(np.int16) - image[..., :3]).max(axis=2) > 16)
    mixed &= ~ndi.binary_dilation(painted, iterations=RIM + 1)
    if not (mixed.any() and inside.any() and ground.any()):
        return result
    if detect_fill_style(paint)["style_mode"] == "pixel_art":
        raise ValueError("Despill 'rims' would soften the cells of this pixel art. Set hard_alpha: true beside it, then whole cells go.")
    guide = np.full(alpha.shape, 128, np.uint8)
    guide[ground], guide[inside] = 0, 255
    if region is not None:                   # what lies far from every asked pixel needs no answer
        far = (guide == 128) & (ndi.distance_transform_edt(~mixed) > 16)
        guide[far] = np.where(alpha[far] >= 128, 255, 0)
    with TemporaryDirectory(prefix="cutout-rims-", dir=work_dir) as work:
        files = [str(Path(work) / f"{name}.png") for name in ("source", "trimap", "mask")]
        Image.fromarray(np.ascontiguousarray(paint)).save(files[0])
        Image.fromarray(guide).save(files[1])
        layer_matte.vitmatte([dict(zip(("input", "trimap", "out_mask"), files))], device=device)
        with Image.open(files[2]) as im:
            fitted = np.asarray(im.convert("L"))
    rgb = paint.astype(np.float32) / 255
    share, strange, doubt = rim_share(rgb, alpha > 12, mixed, inside, ground)
    if unclear is not None:
        unclear |= doubt
    told = mixed & ~ndi.binary_dilation(strange, np.ones((3, 3)))       # nor right beside such a pixel
    floor = np.maximum(fitted, np.rint(share * 255)).astype(np.uint8)
    solved = np.where(told, np.minimum(alpha, floor), alpha)
    fell = solved < alpha
    tinted = told & (share < .97)
    if named is not None:
        tinted |= mixed & named
    for ys, xs, y, x in soft_boxes(paint, fell | tinted & (solved > 0) & (solved < 255)):
        estimate = matting_library().estimate_foreground_ml(rgb[ys, xs], solved[ys, xs].astype(np.float32) / 255)
        result[y, x, :3] = np.rint(estimate[y - ys.start, x - xs.start].clip(0, 1) * 255).astype(np.uint8)
    result[fell, 3] = solved[fell]
    result[fell & (solved == 0)] = 0
    return result


SAME = .07       # RGB distance up to which a cell of a measured grid has the colour of the ground


def _pale_rim(rgb, kept, most, exact):
    """(pixels that go, single pixels that stay but mix with the ground, the place whose colour each of those takes).

    A pixel goes when its colour lies nearer to the ground beside it than to the thing behind it, on a straight mix of
    the two. This runs inwards from the cut for at most `most` pixels, side by side and never over a step of colour, so
    an outline holds it back and a cut that runs along the outline already takes nothing. Where the ground's colour
    goes on deeper than that it is the thing's own, a white shirt on a white wall, and stays with what lies beside it.
    With `exact` colours, one for each cell, only the ground's own colour goes and nothing is a mix."""
    h, w = kept.shape
    pure = ndi.binary_erosion(~kept, np.ones((3, 3)), border_value=1)
    pure &= ~lines_beside(rgb, kept, pure)           # a line that meets the outline would make the outline ground
    if not pure.any():
        return np.zeros_like(kept), np.zeros_like(kept), None
    nearest = ndi.distance_transform_edt(~pure, return_distances=False, return_indices=True)
    depth = ndi.distance_transform_edt(np.pad(kept, 1, mode="edge"))[1:-1, 1:-1]
    y, x = np.nonzero(kept & (depth <= 2 * most))
    seen, ground = rgb[y, x], rgb[tuple(nearest[:, y, x])]
    share, strange, own, beside = np.ones(len(y), np.float32), np.ones(len(y), bool), np.stack((y, x)), np.stack((y, x))
    best = np.full(len(y), np.inf, np.float32)
    reach = most + 1
    for dy, dx in sorted(((dy, dx) for dy in range(-reach, reach + 1) for dx in range(-reach, reach + 1) if dy or dx),
                         key=lambda step: step[0]**2 + step[1]**2):
        yy, xx = np.clip(y + dy, 0, h - 1), np.clip(x + dx, 0, w - 1)
        line = rgb[yy, xx] - ground
        length = (line ** 2).sum(axis=1)
        told = kept[yy, xx] & (length >= OTHER)
        part = ((seen - ground) * line).sum(axis=1) / np.maximum(length, 1e-4)
        off = np.linalg.norm(seen - ground - part[:, None] * line, axis=1) / np.sqrt(np.maximum(length, 1e-4))
        better = told & (off <= UNLIKE) & (part < best - .05) & (part < 1) & (part > -PURE)
        best[better], share[better], strange[better] = part[better], part[better].clip(0, 1), False
        own[:, better] = yy[better], xx[better]
        first = better & (part < .9) & (beside == (y, x)).all(axis=0)
        beside[:, first] = yy[first], xx[first]
    like, mixed, plain, same = np.zeros((4, h, w), bool)
    # A block of one middle tone is a cell of the thing, a mix is only a pixel wide.
    even = np.maximum.reduce([np.abs(rgb - np.roll(rgb, side, (0, 1))).max(axis=2) for side in ((-1, 0), (0, -1), (-1, -1))]) < .06
    even = ndi.binary_dilation(even & kept, np.ones((2, 2)), origin=-1)       # the block lies below and to the right
    plain[y, x] = ~strange & (share <= .25)
    like[y, x] = plain[y, x] | ~strange & (share < .5) & ~even[y, x]
    mixed[y, x] = ~strange & (share < .9) & ~even[y, x]
    same[y, x] = np.linalg.norm(seen - ground, axis=1) <= (SAME if exact else 2 * SAME)
    if exact:
        plain &= same
        like, mixed = plain.copy(), np.zeros_like(kept)
    colour = np.zeros((2, h, w), np.int64)
    colour[:, y, x] = beside
    for _ in range(2):                                   # beside a pixel that mixes too: the one that pixel takes
        colour[:, y, x] = beside = np.where(mixed[tuple(beside)], colour[(slice(None), *beside)], beside)
    deep, _ = ndi.label((like | same) & (depth > most), np.ones((3, 3)))
    size, bare = np.bincount(deep.ravel()), np.bincount(deep.ravel(), (plain | same).ravel())
    deep = ((size >= (most + 1) ** 2) | (2 * bare < size))[deep] & (deep > 0)       # a few pixels of plain ground are a corner of it
    free = like & ~ndi.binary_dilation(deep, np.ones((3, 3)), iterations=most, mask=like)
    room = np.zeros((h, w), np.float32)
    room[y, x] = .5 * np.linalg.norm(rgb[tuple(own)] - ground, axis=1)      # half of the way from ground to thing is a step
    steps = [(np.s_[1:, :], np.s_[:-1, :]), (np.s_[:-1, :], np.s_[1:, :]), (np.s_[:, 1:], np.s_[:, :-1]), (np.s_[:, :-1], np.s_[:, 1:])]
    joined = [np.linalg.norm(rgb[a] - rgb[b], axis=2) < room[a] for a, b in steps]
    gone = np.zeros_like(kept)

    def spread(where):
        """The pixels of `where` that lie beside ground without a step in between."""
        met, out = np.zeros_like(kept), ~kept | gone
        for (a, b), smooth in zip(steps, joined):
            met[a] |= smooth & out[b]
        return met & where & ~gone

    for _ in range(2 * most):
        gone |= spread(free)
    crumbs, _ = ndi.label(plain & ~gone, np.ones((3, 3)))
    small = np.bincount(crumbs.ravel()) <= (most + 1) ** 2 - 1                     # smaller than any cell of the thing
    small[0] = False
    gone |= small[crumbs] & np.isin(crumbs, crumbs[spread(small[crumbs])])
    edge = ndi.binary_dilation(~kept | gone, np.ones((3, 3)))
    return gone, mixed & ~gone & edge & ~deep, colour


def hard_rims(source, image, *, region=None):
    """Take the ground's colour off the rim of a cutout with hard edges, in whole cells where a grid is measured.

    Nothing becomes half clear. Without a grid a mixed pixel that stays takes the colour of the thing beside it.
    With one, a cell that lies in the `region` by a third belongs to it as a whole, as with any other answer."""
    from layer_fill_flat_pixel import detect_fill_style, snap_alpha_grid

    result, kept = image.copy(), image[..., 3] >= 128
    paint = source[..., :3]
    style = detect_fill_style(paint)
    region = np.ones_like(kept) if region is None else snap_alpha_grid(region, style, minimum=1/3)
    if source.shape[-1] == 4:                # hidden colour under authored transparency is no evidence
        region = region & ~snap_alpha_grid(ndi.binary_dilation(source[..., 3] < 255, iterations=RIM + 1), style, minimum=0)
    grid, (h, w) = style["grid_size"], kept.shape
    rows, columns, back = np.arange(h), np.arange(w), None
    if grid > 1:
        kept, (ox, oy) = snap_alpha_grid(kept, style), style["grid_offset"]
        (yc, ys), (xc, xs) = (np.unique((np.arange(size) - off) // grid, return_inverse=True) for size, off in ((h, oy), (w, ox)))
        rows, columns = (np.clip(cells * grid + off + grid // 2, 0, size - 1) for cells, off, size in ((yc, oy, h), (xc, ox, w)))
        back = np.ix_(ys, xs)
    pick = np.ix_(rows, columns)
    small = paint[pick]
    gone, mixed, beside = _pale_rim(small.astype(np.float32) / 255, kept[pick], 2 if grid > 1 else RIM, grid > 1)
    if back is not None:
        gone = gone[back]
    elif (mixed := mixed & region).any():
        result[mixed, :3] = paint[tuple(beside[:, mixed])]
    result[gone & region] = 0
    return result


def native_cells(source, alpha):
    """Unmix whole rim cells whose dominant channel agrees with adjacent ground."""
    inside = alpha >= 128
    core = ndi.binary_erosion(inside, iterations=2)
    result = np.dstack((source, alpha))
    result[~inside] = 0
    if not core.any():
        return result
    distance, nearest = ndi.distance_transform_edt(~core, return_indices=True)
    y, x = np.nonzero(inside & ~core & (distance <= 3))
    observed = source[y, x].astype(np.float32)
    foreground = source[tuple(nearest[:, y, x])].astype(np.float32)
    obs_ch = np.argmax(observed, axis=1)
    fg_ch = np.argmax(foreground, axis=1)
    indices = np.arange(len(y))
    reversal = (obs_ch != fg_ch) & (observed[indices, obs_ch] - observed[indices, fg_ch] >= 5)
    reversal &= foreground[indices, fg_ch] - foreground[indices, obs_ch] >= 8
    mixed = np.zeros(len(y), dtype=bool)
    ground = mixed.copy()
    for dy, dx in ((dy, dx) for dy in range(-3, 4) for dx in range(-3, 4) if dy * dy + dx * dx <= 9):
        yy = np.clip(y + dy, 0, inside.shape[0] - 1)
        xx = np.clip(x + dx, 0, inside.shape[1] - 1)
        backing = source[yy, xx].astype(np.float32)
        match = ~inside[yy, xx] & (backing[indices, obs_ch] - backing[indices, fg_ch] >= 10)
        mixed |= match
        ground |= match & (2 * np.linalg.norm(observed - backing, axis=1) < np.linalg.norm(observed - foreground, axis=1))
    remove = reversal & ground
    recolour = reversal & mixed & ~ground
    result[y[remove], x[remove]] = 0
    result[y[recolour], x[recolour], :3] = foreground[recolour]
    return result


def cells(source, alpha, style=None):
    """Solve rim colour on the measured grid, or on native pixels if no grid is measured. `style`: that measure, where the caller has it."""
    from layer_fill_flat_pixel import cell_starts, detect_fill_style, snap_alpha_grid

    authored = source[..., 3] if source.shape[-1] == 4 else None
    source = source[..., :3]
    if authored is not None and not (authored == 255).all():
        # No intact RGB ground at the authored transparency boundary.
        result = np.dstack((source, np.where((alpha == 255) & (authored == 255), 255, 0).astype(np.uint8)))
        result[result[..., 3] == 0] = 0
        return result
    style = style or detect_fill_style(source)
    grid = style["grid_size"]
    binary = alpha >= 128
    if grid > 1:
        binary = snap_alpha_grid(binary, style)
    alpha = (binary & (alpha == 255)).astype(np.uint8) * 255
    if grid < 2:
        return native_cells(source, alpha)
    h, w = alpha.shape
    tops, lefts = cell_starts(style, (h, w))
    rows, cols = np.diff(np.r_[tops, h]), np.diff(np.r_[lefts, w])
    ymap, xmap = np.repeat(np.arange(len(rows)), rows), np.repeat(np.arange(len(cols)), cols)
    ys, xs = tops + rows // 2, lefts + cols // 2
    samples = np.ix_(ys, xs)
    reduced = native_cells(source[samples], alpha[samples])
    changed = (reduced[..., 3] != alpha[samples]) | np.any(reduced[..., :3] != source[samples], axis=2)
    changed &= alpha[samples] > 0
    result = np.dstack((source, alpha))
    region = np.ix_(ymap, xmap)
    touched = changed[region]
    result[touched] = reduced[region][touched]
    result[result[..., 3] == 0, :3] = 0
    return result


def preview(source, published, dest, *, selected=None, background=None):
    """Show the two colour estimates on the same 200% edge crops."""
    from PIL import Image, ImageDraw
    from cutout import unmix_foreground

    if selected is False or selected in ("strands", "rims"):
        return False
    alpha = published[..., 3]
    partial = (alpha > 0) & (alpha < 255)
    if partial.sum() < max(2048, np.count_nonzero(alpha) / 100) or np.all(source[..., :3] == source[0, 0, :3]):
        return False
    try:
        alternate = strands(source, alpha)
    except ImportError:
        return False
    local = np.dstack((source[..., :3], alpha))
    local[alpha == 0, :3] = 0
    changed = np.zeros_like(partial)
    for ys, xs, y, x in soft_boxes(source, partial):
        fit = unmix_foreground(source[ys, xs, :3], alpha[ys, xs].astype(np.float32) / 255, bg_rgb=background)
        local[y, x, :3] = fit[y - ys.start, x - xs.start]
        difference = np.abs(local[y, x, :3].astype(np.int16) - alternate[y, x, :3])
        changed[y, x] = difference.max(axis=1).astype(np.int32) * alpha[y, x] >= 6 * 255
    if changed.sum() < 12:
        return False
    w, h = alpha.shape[1], alpha.shape[0]
    cw, ch = min(w, 120), min(h, 72)
    density = ndi.uniform_filter(changed.astype(np.float32), size=(ch, cw))
    rows = []
    for _ in range(3):
        y, x = np.unravel_index(density.argmax(), density.shape)
        if density[y, x] * ch * cw < 12:
            break
        x0 = max(0, min(w - cw, x - cw // 2))
        y0 = max(0, min(h - ch, y - ch // 2))
        rows.append((x0, y0))
        density[max(0, y-ch):y+ch, max(0, x-cw):x+cw] = 0

    if not rows:
        return False
    size = (cw * 2, ch * 2)
    panel_w, panel_h = size[0] + 6, size[1] + 24
    sheet = Image.new("RGB", (panel_w * 4, panel_h * len(rows)), "#262626")
    labels = ImageDraw.Draw(sheet)
    for j, (x, y) in enumerate(rows):
        for k, (ground, data, mode) in enumerate(
            (ground, data, mode)
            for ground in ("#1E1E1E", "#ECE8DC")
            for data, mode in ((local, "true"), (alternate, '"strands"'))
        ):
            px, py = k * panel_w, j * panel_h
            canvas = Image.new("RGBA", (cw, ch), ground)
            canvas.alpha_composite(Image.fromarray(data[y:y+ch, x:x+cw]))
            sheet.paste(canvas.resize(size, Image.Resampling.NEAREST), (px, py + 22))
            labels.text((px + 3, py + 3), f"despill: {mode} · {ground} · ({x},{y})", fill="white")
    sheet.save(Path(dest) / "despill-preview.png")
    return True
