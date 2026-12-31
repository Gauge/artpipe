"""Every seen pixel of the figure belongs to exactly one layer. Count those that do not."""
import json
from pathlib import Path
from types import SimpleNamespace

import cv2 as cv
import numpy as np

import item_profile
import item_whole
from layer_cleanup import REST, rest_error

WIDE = 9            # a patch this many thousandths of the figure across is no contact line
RARE = .05          # a layer has a paint when this share of its own pixels comes near it
SCRAP = .02         # a loose bit smaller than this share of a garment is a scrap of it
FAR = 400.          # a price that no neighbour within reach has
ANGLES = ("000", "090", "180", "270")


square, unit = item_profile.square, item_profile.unit


def _tint(picture, light=.7):
    lab = cv.cvtColor(picture, cv.COLOR_BGR2Lab).astype(np.float32)
    lab[..., 0] *= 100/255*light
    return lab


def _spread(own):
    """How far the paints of one thing lie from its middle one. `own`: its pixels as Lab rows."""
    return float(np.median(np.linalg.norm(own-np.median(own, axis=0), axis=1))) if len(own) else 0.


def between(lab, cuts):
    """Half the way between two paints of this picture: more than one thing's own shades differ."""
    paints = [lab[box][cut[box]] for cut in cuts.values() if (box := _box(cut))]
    middles = [np.median(p, axis=0) for p in paints]
    apart = [np.linalg.norm(a-b) for i, a in enumerate(middles) for b in middles[:i]]
    return max([4*max([_spread(p) for p in paints] or [1.]), *([np.median(apart)/2] if apart else [])])


def _box(mask, room=0):
    """The window around a mask, or None."""
    x, y, w, h = cv.boundingRect(mask.view(np.uint8) if mask.flags.c_contiguous else mask.astype(np.uint8))
    return (slice(max(0, y-room), min(mask.shape[0], y+h+room)), slice(max(0, x-room), min(mask.shape[1], x+w+room))) if w else None


def _parts(row):
    return {row["id"], *row.get("take_off", {}).get("parts", {})}


def seen_by(marks, figure, cuts, body):
    """The pixels of the figure that a drawn layer has to answer for.

    Its marks name them, or they lie in a narrow seam that the marks on both sides leave open."""
    empty, one = np.zeros_like(figure), unit(figure)
    named = empty.copy()
    for mark in marks.values():
        named |= mark
    every = named | body
    seam = cv.morphologyEx(every.astype(np.uint8), cv.MORPH_CLOSE, square(7, one)) > 0
    beside = cv.dilate(named.astype(np.uint8), square(9, one)) > 0
    return figure & (named | seam & ~every & beside)


def _coverage(cuts, shape):
    """How many of the masks hold each pixel."""
    cuts = list(cuts)
    owners = np.zeros(shape, np.uint8 if len(cuts) < 256 else np.uint16)
    for cut in cuts:
        np.add(owners, cut.view(np.uint8), out=owners, casting="unsafe")
    return owners


def count(seen, marks, cuts):
    """How many seen pixels no layer delivers, and how many two of them do."""
    owners = _coverage(cuts.values(), seen.shape)
    lost = seen & (owners == 0)
    return dict(seen_pixels=int(seen.sum()), unowned_pixels=int(lost.sum()), shared_pixels=int((seen & (owners > 1)).sum()),
                unowned_by_layer={name: int((lost & mark).sum()) for name, mark in marks.items() if (lost & mark).any()})


def settle(picture, seen, marks, figure, cuts, body, nested=None, reach=12):
    """Give every seen pixel exactly one owner: {name: pixels} that hold no pixel twice.

    A mark often runs a few pixels over the edge of its neighbour. The layer gives those
    pixels up by their colour, and the neighbour has never heard of them. They go to the
    one beside them whose own paint they carry, which can also be the `body`."""
    # What it refused as a wide patch of other paint, like an arm in the mark of a shirt, never comes back to it.
    empty = np.zeros_like(seen)
    names = [name for name in dict.fromkeys((*cuts, *marks)) if cuts.get(name, empty).any() or marks.get(name, empty).any()]
    one = unit(figure)
    reach = reach*one+2        # two more for the raster: the donors lose their mixed edge
    owned = {name: cuts.get(name, empty) & seen for name in names}
    coverage = _coverage(owned.values(), seen.shape)
    open_ = seen & (coverage != 1)
    if not open_.any():
        return owned, *(np.zeros_like(seen) for _ in range(3))
    if not names:
        return owned, seen.copy(), seen.copy(), empty
    lab = _tint(picture)
    given_up = between(lab, owned)
    unowned = seen & (coverage == 0)
    del coverage
    where = np.nonzero(open_)
    price = np.full((len(names)+1, len(where[0])), np.inf, dtype=np.float32)
    named = _coverage((marks[n] for n in names if n in marks), seen.shape)[where]
    sole = np.full(len(where[0]), -1)       # the one layer that names a pixel whose paint it also has
    aways = price.copy()
    wide = cv.morphologyEx(unowned.astype(np.uint8), cv.MORPH_OPEN, square(WIDE, one))
    wide = (cv.dilate(wide, square(WIDE, one)) > 0) & unowned
    _, patches = cv.connectedComponents(wide.astype(np.uint8))
    refused = np.zeros(len(where[0]), bool)
    body_donor = body & figure
    for cut in cuts.values():
        body_donor &= ~cut
    room = int(np.ceil(reach))+4
    for k, donor in enumerate([*(cuts.get(n, empty) for n in names), body_donor]):
        # Only what lies within reach of the piece can go to it: the work stays in that window.
        held = _box(donor, room)
        if held is None:
            continue
        inside = np.flatnonzero((where[0] >= held[0].start) & (where[0] < held[0].stop) & (where[1] >= held[1].start) & (where[1] < held[1].stop))
        if not len(inside):
            continue
        whole = donor[held] & ~open_[held]
        inner = cv.erode(whole.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        whole = inner if inner.any() else whole
        if not whole.any():
            continue
        rows, cols = where[0][inside], where[1][inside]
        near_box = (slice(max(held[0].start, rows.min()-room), min(held[0].stop, rows.max()+room+1)),
                    slice(max(held[1].start, cols.min()-room), min(held[1].stop, cols.max()+room+1)))
        local = whole[near_box[0].start-held[0].start:near_box[0].stop-held[0].start,
                      near_box[1].start-held[1].start:near_box[1].stop-held[1].start]
        at = rows-near_box[0].start, cols-near_box[1].start
        own = lab[held][whole]
        far, colour_gap = np.full(len(inside), np.inf, np.float32), np.full(len(inside), np.inf, np.float32)
        if local.any():
            away, near = cv.distanceTransformWithLabels((~local).astype(np.uint8), cv.DIST_L2, 5, labelType=cv.DIST_LABEL_PIXEL)
            paint = np.zeros((near.max()+1, 3), np.float32)
            paint[near[local]] = cv.blur(np.where(local[..., None], lab[near_box], 0).astype(np.float32), (5, 5))[local]/np.maximum(
                cv.blur(local.astype(np.float32), (5, 5))[local], 1e-3)[:, None]
            far = away[at]
            colour_gap = np.linalg.norm(lab[rows, cols]-paint[near[at]], axis=1)
        aways[k, inside] = far
        cost = colour_gap+far/one
        free = unowned[rows, cols]
        # Where two layers hold the pixel already, only one of them may keep it.
        allowed = far <= reach if k == len(names) else (free & (far <= reach)) | owned[names[k]][rows, cols]
        # A cut can omit clean pixels at its edge. Penalize the mark only
        # when the omitted pixels also disagree with the layer's paint.
        gave = marks.get(names[k]) if k < len(names) else None
        if gave is not None:
            spread = max(_spread(own), 1.)
            gives = gave[rows, cols]
            cost += np.where(gives & free & (colour_gap >= 2*spread), given_up, 0.)
            sole[inside[(named[inside] == 1) & gives & allowed & (colour_gap < 2*spread)]] = k
        if k == len(names):
            allowed &= free
        # A pixel it holds already but far from its core stays possible, only dear.
        price[k, inside] = np.where(allowed, np.minimum(np.nan_to_num(cost, posinf=FAR-1), FAR-1), np.inf)
    # What a layer names as a wide patch of paint it has nowhere is no part of it.
    for name in names if wide.any() else ():
        gave, cut = marks.get(name), cuts.get(name, empty)
        box, held = _box(gave) if gave is not None else None, _box(cut)
        if box is None or held is None or not (gave[box] & wide[box]).any():
            continue
        own = lab[held][cut[held] & ~open_[held]]
        if not len(own):
            continue
        spread = max(_spread(own), 1.)
        mine = np.where(gave[box] & wide[box], patches[box], 0)
        for index in np.unique(mine[mine > 0]):
            patch = mine == index
            if (np.linalg.norm(own-np.median(lab[box][patch], axis=0), axis=1) < 2*spread).mean() < RARE:
                full = np.zeros_like(seen)
                full[box] = patch
                refused |= full[where]
    # Its neighbour can be as near and as like. The mark decides then.
    for k in range(len(price)):
        price[k] += np.where((sole >= 0) & (sole != k), given_up, 0.).astype(np.float32)
    price[-1] = np.where(refused, np.minimum(price[-1], given_up), price[-1])
    # Nothing lies beside it: the layer whose mark names it keeps it.
    lonely = np.isinf(price).all(0)
    for k, name in enumerate(names):
        if lonely.any():
            price[k][lonely & (marks.get(name, empty)[where] | owned[name][where])] = 0.
    # A line between the same two neighbours goes to one of them as a whole.
    points = np.arange(aways.shape[1])
    first = aways.argmin(axis=0)
    first_near = aways[first, points] <= reach
    aways[first, points] = np.inf
    second = aways.argmin(axis=0)
    second = np.where(aways[second, points] <= reach, second, len(aways))
    first = np.where(first_near, first, len(aways))
    pair = (np.minimum(first, second)*(len(aways)+1)+np.maximum(first, second))*2+refused
    del aways, points, first, first_near, second
    np.minimum(price, FAR, out=price)
    best = np.full(len(where[0]), -1)
    order = np.argsort(pair, kind="stable")
    for some in np.split(order, np.flatnonzero(np.diff(pair[order]))+1):
        rows, cols = where[0][some], where[1][some]
        zone = np.zeros((np.ptp(rows)+1, np.ptp(cols)+1), np.uint8)
        zone[rows-rows.min(), cols-cols.min()] = 1
        _, groups = cv.connectedComponents(zone)
        at = groups[rows-rows.min(), cols-cols.min()]
        sort = np.argsort(at, kind="stable")
        for chosen in np.split(some[sort], np.flatnonzero(np.diff(at[sort]))+1):
            local = price[:, chosen]
            # With no layer near and no name it can only be the figure itself.
            winner = local.mean(1).argmin()
            # A seam preference cannot give a pixel to a layer that was
            # forbidden to hold it (e.g. a shared pixel that layer never cut).
            eligible = local[winner] < FAR
            fallback = np.where(local.min(axis=0) < FAR, local.argmin(axis=0), len(names))
            best[chosen] = np.where(eligible, winner, fallback)
    to_body = np.zeros_like(seen)
    for k, name in enumerate(names):
        owned[name] &= ~open_
        owned[name][where[0][best == k], where[1][best == k]] = True
    to_body[where[0][best == len(names)], where[1][best == len(names)]] = True
    # Several marks name it, and each layer left it to another or all of them hold it:
    # it is the smallest thing named there.
    shared = open_ & ~unowned
    held = cv.dilate(cv.morphologyEx(shared.astype(np.uint8), cv.MORPH_OPEN, square(WIDE, one)), square(WIDE, one)) > 0
    contested = (wide | held & shared) & (_coverage((marks[n] for n in names if n in marks), seen.shape) > 1)
    if nested is not None:      # a larger mark gave these up to the one that names them
        contested |= wide & nested
    for name in sorted((n for n in names if n in marks), key=lambda n: int(marks[n].sum())):
        mine = contested & marks[name]
        if not mine.any():
            continue
        contested = contested & ~mine
        to_body &= ~mine
        box = _box(mine)
        for other in names:
            if other == name:
                owned[other][box] |= mine[box]
            else:
                owned[other][box] &= ~mine[box]
    strange = np.zeros_like(seen)
    strange[where[0][refused], where[1][refused]] = True
    return owned, to_body, unowned, strange & to_body


def read(folder, layers, angle):
    """(picture, marks, figure, cuts, body, nested) of one view, or None without its first marks."""
    labels = folder/"_work/00-dressed/labels"/angle
    figure = item_profile.mask_at(labels/"figure.png") if (labels/"figure.png").is_file() else None
    picture = cv.imread(str(folder.parent/f"1-sheet/view_{angle}.png"), cv.IMREAD_COLOR) if figure is not None else None
    if picture is None or picture.shape[:2] != figure.shape:
        return None
    item_profile.settle_marks(labels, {row["id"]: row for row in layers})
    named = {p.stem: m for p in sorted(labels.glob("*.png")) if (m := item_profile.mask_at(p)) is not None and m.shape == figure.shape}
    marks, cuts = {}, {}
    for row in layers:
        parts = [named[part] for part in _parts(row) if part in named]
        path = folder/row["id"]/f"_work/style_{angle}.png"
        cut = cv.imread(str(path), cv.IMREAD_UNCHANGED) if path.is_file() else None
        if parts:
            marks[row["id"]] = np.any(parts, axis=0)
        if cut is not None and cut.ndim == 3 and cut.shape[2] == 4 and cut.shape[:2] == figure.shape:
            cuts[row["id"]] = cut[..., 3] > 0
    known = {part for row in layers for part in _parts(row)}
    body = np.any([m for name, m in named.items() if name not in known and name not in ("figure", "dummy")] or [np.zeros_like(figure)], axis=0)
    nested = np.any([item_profile.mask_at(labels/f"{name}.png", raw=True) & ~m for name, m in named.items()] or [np.zeros_like(figure)], axis=0)
    return picture, marks, figure, cuts, body, nested


def rows(layers, owned, figure, facts=None):
    """One view in the form in which every part builder hands over its paint (docs/dev/design/LAYERS-FIELDS.md).

    layers: (name, drawing) from the back to the front. owned: the seen pixels of each. The view itself colours
    what is seen; the drawing offers the hidden paint. What of the figure belongs to none lies on top."""
    out = []
    for name, image in layers:
        whole = image[..., 3] > 0
        out.append({"name": name, "role": "clothing", "source": "item_draw", "mask": owned[name] & figure,
                    "whole": whole | owned[name], "ming_rgba": cv.cvtColor(image, cv.COLOR_BGRA2RGBA), **((facts or {}).get(name) or {})})
    taken = np.any([row["mask"] for row in out] or [np.zeros_like(figure)], axis=0)
    names = {name for name, _ in layers}
    if (figure & ~taken).any():
        out.append({"name": next(n for n in ("body", "body_seen", "body_in_view") if n not in names), "role": "character", "mask": figure & ~taken})
    return out


def stack(picture, layers, owned, figure, facts=None):
    """The view as finished layers, put together by the common assembly: (LayerSet, report with its rest check)."""
    import layer_build

    view = np.dstack([cv.cvtColor(picture, cv.COLOR_BGR2RGB), figure.astype(np.uint8)*255])
    view[~figure] = 0
    return layer_build.assemble(view, rows(layers, owned, figure, facts), name="garments")


def said(folder, name, angle):
    """What the drawing step knows about the hidden part of one layer in one view."""
    path = Path(folder)/name/"_work/isolation.json"
    views = json.loads(path.read_text()) if path.is_file() else {}
    covered = (views.get(angle) or {}).get("covered")
    return {"covered": covered} if covered else {}


def ledger(folder, layers, drawn=None):
    """One count for each view of a peeled figure, before and after every pixel got its owner.

    `drawn` holds the delivered pictures as LAYER/object_VIEW.png. A pixel that a layer
    receives in a wide patch is put into its picture with the paint of the sheet. Thin lines,
    mixed edges and strays go to rest_VIEW.png beside the layers, and what of the figure belongs to
    no layer, like a hand on a garment, to body_VIEW.png. stack_VIEW/ holds the same view as a finished
    layer set, each garment with its seen and its hidden paint."""
    folder, found, form = Path(folder), {}, {row["id"]: row.get("form") for row in layers}
    for angle in ANGLES:
        view = read(folder, layers, angle)
        if view is None or not (view[1] or view[3]):
            continue
        picture, marks, figure, cuts, body, nested = view
        one = unit(figure)
        seen = seen_by(marks, figure, cuts, body)
        before = count(seen, marks, cuts)
        owned, to_body, unowned, strange = settle(picture, seen, marks, figure, cuts, body, nested)
        after = count(seen & ~to_body, marks, owned)
        given = {name: int((mask & unowned).sum()) for name, mask in owned.items() if (mask & unowned).any()}
        doubles, missing_drawings, showing = {}, {}, {}
        for name in owned if drawn is not None else ():
            path = Path(drawn)/name/f"object_{angle}.png"
            image = cv.imread(str(path), cv.IMREAD_UNCHANGED) if path.is_file() else None
            if image is None or image.shape != (*figure.shape, 4):
                if owned[name].any():
                    missing_drawings[name] = int(owned[name].sum())
                continue
            new = owned[name] & unowned
            # What the drawing already covers stays as drawn, unless it drew something else there.
            put = new & (image[..., 3] < 128)
            over = wide_only(new, one) & ~put
            if over.sum() >= (WIDE*one)**2 and _apart(image[..., :3], picture, over) > between(_tint(picture), owned)/2:
                put = owned[name] & (~new | wide_only(new, one))
            put &= ~stranger(picture, put & new, owned[name] & ~new, one)
            put = shown(image, put, picture, one)
            shade = without_contact(image, figure) if form.get(name) not in ("hair", "beard") else np.zeros_like(seen)
            others = [m for n, m in marks.items() if n != name]
            alone = marks.get(name, np.zeros_like(seen)) & owned[name] & ~np.any(others or [np.zeros_like(seen)], axis=0)
            loose = without_scraps(image, one, alone)
            # A loose piece that went to another layer is not shown twice.
            gone = cuts.get(name, np.zeros_like(seen)) & seen & ~owned[name]
            theirs = np.any([m for n, m in owned.items() if n != name] or [np.zeros_like(seen)], axis=0)
            _, pieces = cv.connectedComponents((image[..., 3] > 0).astype(np.uint8))
            for index in np.unique(pieces[gone & (pieces > 0)]):
                piece = pieces == index
                if (piece & owned[name]).sum() < .1*piece.sum() and (piece & theirs).sum() > .5*piece.sum():
                    image[piece] = 0
                    doubles[name] = doubles.get(name, 0)+int(piece.sum())
            if put.any() or gone.any() or shade.any() or loose.any():
                cv.imwrite(str(path), image)
            showing[name] = image
        rest, at_rest = np.zeros_like(seen), {}
        if drawn is not None:
            # Shade at the contact, mixed edges, strays and what of the figure lies on a garment and is no layer:
            # with this picture on top the layers give the view back in colour and coverage.
            order = [row["id"] for row in layers if row["id"] in showing]
            owned_by = np.any(list(owned.values()) or [np.zeros_like(seen)], axis=0)
            rest, body_seen, at_rest = remainder(picture, [showing[name] for name in reversed(order)], owned_by, figure)
            if order:
                made, told = stack(picture, [(name, showing[name]) for name in reversed(order)], owned, figure,
                                   {name: said(folder, name, angle) for name in order})
                made.save(Path(drawn)/f"stack_{angle}")
                at_rest["stack"] = told["rest"]
            for name, mask in (("rest", rest), ("body", body_seen)):
                path = Path(drawn)/f"{name}_{angle}.png"
                path.unlink(missing_ok=True)
                if mask.any():
                    cv.imwrite(str(path), np.dstack([picture, mask.astype(np.uint8)*255]))
        refused = {name: size for name in cuts if name in marks and (size := int((marks[name] & strange).sum()))}
        found[angle] = dict(after, before=before, given_pixels=given, body_pixels=int(to_body.sum()), refused_pixels=refused, removed_doubles=doubles,
                            rest_pixels=int(rest.sum()), at_rest=at_rest, missing_drawings=missing_drawings)
    return found


def remainder(picture, layers, owned, figure):
    """What layers, given from the back to the front, do not give back of a view: (rest, body, both rest checks).

    owned: the pixels that belong to one of them. body: what of the figure belongs to none, like a face or a
    hand, on top of all. rest: their pixels that come out differently. The figure is put back together with
    both and compared whole, in colour and coverage, with nothing left out."""
    total, cover = np.zeros(picture.shape, np.float32), np.zeros(owned.shape, np.float32)
    for image in layers:
        alpha = image[..., 3].astype(np.float32)/255
        total = image[..., :3]*alpha[..., None]+total*(1-alpha[..., None])
        cover = alpha+cover*(1-alpha)
    where = figure | owned | (cover > 0)
    body = figure & ~owned
    source = np.dstack([picture, where.astype(np.uint8)*255])
    def together(mask):
        colour, alpha = np.where(mask[..., None], picture, total), np.where(mask, 1., cover)
        shown = np.divide(colour, alpha[..., None], out=np.zeros_like(colour), where=alpha[..., None] > 0)
        return SimpleNamespace(composite=lambda: np.dstack([shown, alpha*255]))
    alone = rest_error(together(body), source)
    # The same measure for each pixel, over black and over white.
    off = np.abs(np.rint(np.where(where[..., None], picture, 0))-np.rint(total)).max(axis=2)
    light = np.abs(np.rint(np.where(where[..., None], picture, 255))-np.rint(total+255*(1-cover[..., None]))).max(axis=2)
    rest = where & ~body & (np.maximum(off, light) > REST)
    return rest, body, {"layers_alone": alone, "with_rest": rest_error(together(body | rest), source)}


def wide_only(mask, one):
    core = cv.morphologyEx(mask.astype(np.uint8), cv.MORPH_OPEN, square(WIDE, one))
    return mask & (cv.dilate(core, square(5, one)) > 0)


def _apart(one, two, where):
    """How far two pictures differ in paint over a region."""
    a, b = (np.median(_tint(p)[where], axis=0) for p in (one, two))
    return float(np.linalg.norm(a-b))


def stranger(picture, new, own, one):
    """The patches of `new` whose paint a garment has nowhere else. They are not shown as part of it."""
    found = np.zeros_like(new)
    lab = _tint(picture, .5)
    spread = max(_spread(lab[own]), 1.)
    _, patches = cv.connectedComponents(wide_only(new, one).astype(np.uint8))
    for index in np.unique(patches[patches > 0]):
        patch = patches == index
        if patch.sum() < own.sum() and (np.linalg.norm(lab[own]-np.median(lab[patch], axis=0), axis=1) < 1.5*spread).mean() < RARE:
            found |= patch
    return found


def shown(image, put, picture, one):
    """Put the wide patches of `put` into a drawn garment, with an edge as smooth as its own.

    To own a pixel is not to show it. A contact line, a mixed edge or a stray would only fray
    the outline, so it stays out. Returns the pixels that now show."""
    solid = image[..., 3] >= 128
    # A strip beside the garment counts with it: only what stands out from both is thin.
    firm = (cv.morphologyEx((put | solid).astype(np.uint8), cv.MORPH_OPEN, square(WIDE, one)) > 0) & put
    core = cv.morphologyEx(firm.astype(np.uint8), cv.MORPH_OPEN, square(WIDE, one)) > 0
    near = cv.dilate(core.astype(np.uint8), square(WIDE, one)) > 0
    firm &= near
    if not firm.any():
        return firm
    whole = firm | solid
    # The outermost pixels are mixed with what lies beside them: they show the garment's own part of it.
    inner = cv.erode(whole.astype(np.uint8), square(5, one)) > 0
    soft = np.where(inner, 1., cv.GaussianBlur(whole.astype(np.float32), (0, 0), 1.2))
    paint = item_whole.edge_colour(np.where(put[..., None], picture, image[..., :3]), soft, whole)
    image[firm, :3] = paint[firm]
    image[firm, 3] = np.maximum(image[firm, 3], (soft[firm]*255).round().astype(np.uint8))
    return firm


def without_scraps(image, one, alone=None):
    """Take loose bits without a hold on their garment out of its picture.

    alone: what only this garment's mark names. A loop, a button or a buckle there is a part of it
    however small it is, when it has a width of its own. Crumbs along an edge have none."""
    count, pieces, stats, _ = cv.connectedComponentsWithStats((image[..., 3] > 0).astype(np.uint8), connectivity=8)
    size = stats[:, cv.CC_STAT_AREA]
    small = size < SCRAP*size[1:].sum()
    small[0] = False
    solid = image[..., 3] > 0
    if alone is not None:
        thick = cv.morphologyEx(solid.astype(np.uint8), cv.MORPH_OPEN, square(3, one)) > 0
        named = np.bincount(pieces[alone & solid], minlength=count)
        broad = np.bincount(pieces[thick], minlength=count)
        small &= ~((named >= .5*size) & (broad >= .5*size) & (size >= 25*one*one))
    loose = small[pieces]
    # A thread that sticks out of a broad piece has no width to be cloth.
    solid = (image[..., 3] > 0) & ~loose
    core = cv.morphologyEx(solid.astype(np.uint8), cv.MORPH_OPEN, square(5, one)) > 0
    if core.sum() >= .95*solid.sum():
        thread = solid & ~(cv.dilate(core.astype(np.uint8), square(7, one)) > 0)
        if alone is not None:       # a cord or a loop is longer than a frayed edge and carries its own mark
            _, bits, stats, _ = cv.connectedComponentsWithStats(thread.astype(np.uint8), connectivity=8)
            own = np.bincount(bits[thread & alone], minlength=len(stats)) >= .8*stats[:, cv.CC_STAT_AREA]
            long = np.maximum(stats[:, cv.CC_STAT_WIDTH], stats[:, cv.CC_STAT_HEIGHT]) >= 3*square(5, one).shape[0]
            thread &= ~(own & long)[bits]
        loose |= thread
    image[loose] = 0
    return loose


def without_contact(image, figure):
    """Take the shade out of the edge where a garment touches something else of the figure.

    A thin dark rim there belongs to the shadow between the two, not to the cloth. It keeps its
    place in the outline and takes the paint beside it. An edge against the background stays."""
    solid = image[..., 3] >= 128
    light = cv.cvtColor(image[..., :3], cv.COLOR_BGR2Lab)[..., 0].astype(np.float32)*100/255
    if not solid.any():
        return np.zeros_like(solid)
    one = unit(figure)
    touch = cv.dilate((figure & ~solid).astype(np.uint8), square(5, one)) > 0
    outside = cv.distanceTransform(solid.astype(np.uint8), cv.DIST_L2, 5)
    weight = cv.blur(solid.astype(np.float32), square(41, one).shape)
    around = cv.blur(np.where(solid, light, 0).astype(np.float32), square(41, one).shape)/np.maximum(weight, 1e-3)
    # A strap is dark along both edges by its own thickness. This is about cloth.
    broad = cv.dilate(cv.morphologyEx(solid.astype(np.uint8), cv.MORPH_OPEN, square(31, one)), square(61, one)) > 0
    # Far darker than the folds of this very cloth make it. On black cloth nothing is.
    deep = solid & (outside > 2*WIDE*one)
    folds = np.median(np.abs(light[deep]-np.median(light[deep]))) if deep.any() else 0.
    dark = solid & broad & (light < around*.5) & (around-light > 4*folds)
    thin = dark & ~wide_only(dark, one) & (outside <= WIDE*one)
    count, pieces = cv.connectedComponents(thin.astype(np.uint8), connectivity=8)
    meets = np.zeros(count, bool)
    meets[np.unique(pieces[thin & touch & (outside <= 1+one)])] = True
    # A thing with dark lines all over, like straps on leather, has them at its edge as well.
    if (deep & dark & ~wide_only(dark, one)).sum() > .01*max(1, deep.sum()):
        return np.zeros_like(solid)
    meets[0] = False
    shade = cv.dilate(meets[pieces].astype(np.uint8), square(3, one)) > 0
    shade &= solid
    clean = solid & ~shade & ~dark & (outside > 1)
    if not shade.any() or not clean.any():
        return np.zeros_like(solid)
    _, at = cv.distanceTransformWithLabels((~clean).astype(np.uint8), cv.DIST_L2, 5, labelType=cv.DIST_LABEL_PIXEL)
    table = np.zeros((at.max()+1, 3), np.uint8)
    share = np.maximum(cv.blur(clean.astype(np.float32), square(5, one).shape), 1e-3)[..., None]
    even = cv.blur(np.where(clean[..., None], image[..., :3], 0).astype(np.float32), square(5, one).shape)/share
    table[at[clean]] = np.clip(even[clean], 0, 255).round().astype(np.uint8)
    image[shade, :3] = table[at[shade]]
    return shade


def words(found):
    """A sentence for each layer and view in which a seen pixel has no owner or two."""
    said = {}
    for angle, view in found.items():
        for name, size in view["unowned_by_layer"].items():
            said.setdefault(name, []).append(f"View {angle}: {size} seen pixels named as this layer are in no layer.")
        for name, size in view.get("refused_pixels", {}).items():
            said.setdefault(name, []).append(f"View {angle}: {size} seen pixels are named as this layer but do not carry its paint. "
                                             "They are left to the body. Correct the mark if they belong to something else.")
        for name, size in view.get("missing_drawings", {}).items():
            said.setdefault(name, []).append(f"View {angle}: no drawing delivers the {size} seen pixels assigned to this layer.")
    shared = {angle: view["shared_pixels"] for angle, view in found.items() if view["shared_pixels"]}
    lines = [f"View {angle}: {size} seen pixels are in more than one layer." for angle, size in shared.items()]
    for angle, view in found.items():
        check = view.get("at_rest") or {}
        if check and not check["with_rest"]["ok"]:
            lines.append(f"View {angle}: the layers put together differ from the picture in {check['with_rest']['over']} pixels, by up to {check['with_rest']['max']}.")
    return said, lines


if __name__ == "__main__":
    import shutil
    import sys

    root = Path(sys.argv[1])
    layers = json.loads((root/"character.json").read_text(encoding="utf-8"))["layers"]
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    for row in layers if out else ():
        for path in (root/"2-layers"/row["id"]).glob("object_*.png"):
            (out/row["id"]).mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, out/row["id"]/path.name)
    print(json.dumps(ledger(root/"2-layers", layers, out)))
