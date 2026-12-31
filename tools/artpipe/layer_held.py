"""A thing that something lay over comes whole when it leaves: what hands held, and a garment beneath a belt, a bag, gloves or hands. The
picture shows no paint of it there, so drawings show it: a held thing in the scene without the person, a garment in the picture without what
lies over it, and what a drawing left there goes from that drawing in a second step. (A garment drawn alone comes back at another place, in
another size and cut.) What is seen of a held thing on plain ground is asked where no scene keeps it. Where the picture shows the thing, its own paint counts to the pixel; beneath the covers the drawing counts, also where
the cutout took skin or leather along."""

DRAWINGS = 2         # of each kind
COVERS = .85         # least share of the seen thing on which the drawn one has to lie
ALIKE = .7           # least overlap of the two where no hand is
SAME = .5            # share of what lies over a garment on which a drawing still shows it, or a hand: from here on it is not off
STANDS = 1 / 3       # share of a hand found in a drawing that lies on the picture's hands: from here on it still holds the thing
MARGIN = .004        # share of the longer side by which a hand is taken wider than the finder's outline
ROOM = .12           # room round the thing in its crop, as a share of its longer side
PIXELS = 1024 * 1024 # size at which it is drawn
EDGE = 3             # pixels beside the hands in which the cut's soft edge ends at them, and not at the ground
TONE = .03           # share of the longer side round the hands that says the thing's tone: wider than the shade that fingers throw
FADE = .02           # and that in which the made paint goes over into what the picture shows beside it
TONED = 48           # levels between made and seen paint from which it is another stripe and no other tone: nothing goes over there
MIXED = .25          # least share of the hand's colour in a pixel beside it that shows both
INK = 30             # levels by which the drawn outline of a hand is darker than the thing beside it and than the drawing there
FEW = 24             # fewer hidden pixels than this are no gap
SEEN, ALONE = "seen", "alone"                               # what a caller says in `picks`: leave it as the picture shows it, or the drawing to take

ASK = ("Remove the person with both arms and hands. The {word} stays alone in the air exactly where it is, whole and unbroken: where fingers covered it, "
       "its own surface, edges and material go on. Keep its place, size, angle, shape and all of its visible parts identical.")
PLAIN = ("Remove the hands and fingers from the {word}. The {word} stays alone, whole and unbroken, on the plain grey ground: where fingers covered it, its own surface, "
         "edges and material go on. Keep its outline, place, size, angle and all of its visible parts identical.")
UNCOVER = ("{off}{hands}The {word} is whole and unbroken now: where {covers} lay over it, its own cloth, folds, edges and colour go on. Keep the place, size, "
           "shape, light and all visible parts of the {word} identical, and leave everything else in the picture unchanged.")
ARMS = ("Both arms end at the sleeves: {hands} are gone completely, and what is behind them shows. ",     # told only to remove gloves, the model bares the hands
        "The person raises both arms high, so that no hand and no arm is near the {word}. ")               # this moves a sleeve, but clears what has none
WHOLE = ("{id}: {covers} lay over {name}, so {pixels} pixels of it here are made up, from the drawing {took}; all else is the picture's. To see it as the picture shows it, {again} with "
         "\"picks\": [{{\"round\": {round}, \"thing\": \"{name}\", \"take\": \"seen\"}}], or name another drawing there: {files}")
NONE = "picks asks for {pick} of {name}, and there is no such drawing. There are {there}, and seen leaves it as the picture shows it"
GAPS = "{id}: {covers} lay over {name}, and no drawing shows it whole at its place, so it has gaps there: {again} with another seed, or bring a drawing of its own ({files})"
STILL = " In that drawing {left} may still lie over it: look there."


def word_for(name):
    """The thing's word without the hands that held it: told of an object in the hands, the model keeps the hands."""
    import re

    return re.split(r"\s+(?:(?:held |gripped )?(?:in|by|between|within)|from) (?:the |his |her |their |both |two |one )*(?:left |right )?(?:hands?|fingers?|arms?|fists?)\b",
                    str(name), flags=re.I)[0].strip() or "thing"


def listed(words):
    """The words of the covers in one row, as a sentence names them."""
    words = [w if w.split()[0].lower() in ("the", "both", "his", "her", "their") else f"the {w}" for w in dict.fromkeys(words)]
    return " and ".join(filter(None, (", ".join(words[:-1]), words[-1])))


def still_over(covers, finds):
    """{word: pixels} of the `covers` [(word, bool mask or None)] that a drawing still shows where the picture has them, each piece by itself: of
    two gloves one may be gone."""
    import numpy as np
    from scipy import ndimage

    left = {}
    for word, mask in covers:
        ids, n = ndimage.label(mask, np.ones((3, 3))) if mask is not None else (None, 0)
        for piece in (ids == k for k in range(1, n + 1)):
            size = np.count_nonzero(piece)
            if size >= FEW and any(s >= .5 and np.count_nonzero(m & piece) >= SAME * size for w, s, m in finds if w in (word, "hand")):
                left[word] = left.get(word, 0) + size
    return left


def on_top(mask, body, reach):
    """The pieces of a cover (bool) that come up to the garment: a glove beside it hides nothing."""
    import numpy as np
    from scipy import ndimage

    ids, _ = ndimage.label(mask, np.ones((3, 3)))
    return np.isin(ids, np.setdiff1d(ids[ndimage.binary_dilation(body, iterations=reach)], 0)) & mask


def crop(seen, shape):
    """(box, size) in which the thing is drawn: with room round it, enlarged to about `PIXELS`, sides that 16 divides."""
    import numpy as np

    y, x = np.nonzero(seen)
    room = round(ROOM * max(np.ptp(x), np.ptp(y))) + 16
    x0, y0, x1, y1 = max(0, x.min() - room), max(0, y.min() - room), min(shape[1], x.max() + 1 + room), min(shape[0], y.max() + 1 + room)
    grow = (PIXELS / ((x1 - x0) * (y1 - y0))) ** .5
    return [int(v) for v in (x0, y0, x1, y1)], [max(16, round((b - a) * grow / 16) * 16) for a, b in ((x0, x1), (y0, y1))]


def on_plain(picture, seen, hands):
    """The seen thing and as much of the hands as lies between its pieces, on a grey that stands out from it."""
    import cv2
    import numpy as np

    band = np.zeros(seen.shape, np.uint8)
    cv2.fillConvexPoly(band, cv2.convexHull(np.stack(np.nonzero(seen)[::-1], axis=1).astype(np.int32)), 1)
    grey = 236 if np.median(picture[seen]) < 110 else 124
    return np.where((seen | hands & (band > 0))[..., None], picture, np.uint8(grey))


def drawn_thing(seen, hands, finds, word, cover=None):
    """The thing in a drawing (bool), or None: the find, or what the cutout `cover` took for the main thing, that lies best on what the picture shows of
    it. None too while a hand still holds it."""
    import numpy as np

    if any(w == "hand" and s >= .5 and np.count_nonzero(m & hands) >= STANDS * np.count_nonzero(m) for w, s, m in finds):
        return None
    near = lambda m: np.count_nonzero(m & seen) / np.count_nonzero((m | seen) & ~hands)  # noqa: E731
    own = [m for m in (*(m for w, _, m in finds if w == word), *(() if cover is None else (cover > .5,))) if np.count_nonzero(m & seen) >= COVERS * np.count_nonzero(seen)]
    best = max(own, key=near, default=None)
    return best if best is not None and near(best) >= ALIKE else None


def cut_off(shape, seen, box, size):
    """Whether the drawn thing (`shape`, bool) runs out of its crop where the picture goes on beyond `box` and shows nothing of the thing at that side."""
    side = lambda m: (m[:, :2].any(), m[:2].any(), m[:, -2:].any(), m[-2:].any())  # noqa: E731
    ends = box[0] <= 0, box[1] <= 0, box[2] >= size[1], box[3] >= size[0]
    return any(d and not s and not e for d, s, e in zip(side(shape), side(seen), ends))


def _mixed(picture, alpha, hands, drawn):
    """bool: the pixels beside the hands that show hand and thing in one, by their colour between the two, and the dark line that a drawn hand
    ends with: from the hand on darker than the thing beside it, where `drawn` has no line."""
    import numpy as np
    from layer_hands import between
    from scipy import ndimage

    away, deep = ndimage.distance_transform_edt(~hands), ndimage.binary_erosion(hands, iterations=2)
    own = (away > EDGE) & (alpha > .5)
    ring = (away > 0) & (away <= 2) & (alpha > 0)
    if not (deep.any() and own.any() and ring.any()):
        return hands & False
    at = lambda m: picture[tuple(i[ring] for i in ndimage.distance_transform_edt(~m, return_distances=False, return_indices=True))].astype(np.float32)  # noqa: E731
    skin, paint = at(deep), at(own)
    out = hands & False
    fits, share = between(picture[ring].astype(np.float32), skin, paint)
    out[ring] = fits & (share >= MIXED)
    ring = (away > 0) & (away <= 2 * EDGE) & (alpha > 0)
    dark = hands.copy()
    dark[ring] = np.minimum(at(own).mean(axis=1), drawn[ring].mean(axis=1)) - picture[ring].mean(axis=1) >= INK
    return out | ndimage.binary_propagation(ndimage.binary_dilation(hands, iterations=2) & dark, mask=dark) & ~hands


def _with_line(picture, over, drawn, shape, reach):
    """(`over`, `shape`), bool. What lies on the garment, with the dark line it is drawn with, and within the garment a few pixels on: the drawn cloth begins
    beneath the seen one, and no row of pixels that show both stays between them. And the garment in the drawing, with the line that ends it there."""
    import photo_rim
    from scipy import ndimage

    line = photo_rim.outer_line(picture, drawn, over, reach)
    over = over | line
    if shape.any():                                     # not beside cloth that is seen: there the picture has its line
        by = ndimage.distance_transform_edt(~shape, return_distances=False, return_indices=True)
        shape = shape | photo_rim.outer_line(drawn, None, shape, reach) & ndimage.binary_opening(over, iterations=EDGE)[tuple(by)]
    return over | ndimage.binary_dilation(over, iterations=EDGE - 1) & ndimage.binary_erosion(shape, iterations=EDGE, border_value=1), shape


def _continued_outline(body, mask, drawn):
    """Continue the garment's boundary through the cover using only its uncovered outline."""
    import cv2
    import numpy as np
    from scipy import ndimage
    import layer_matte
    from layer_paint import window

    # Signed distance away from the missing section keeps a straight edge straight.
    # Measure the two sides without treating the cover itself as background.
    cloth, ground = body & ~mask, ~body & ~mask
    distance = (ndimage.distance_transform_edt(~ground) - ndimage.distance_transform_edt(~cloth)).astype(np.float32)
    joined = cv2.inpaint(distance, mask.astype(np.uint8), 3, cv2.INPAINT_NS)

    rough = cloth | (mask & (joined > 0))
    win = window(mask, .025)
    if win is not None:
        # Only the known cover is unknown to the cut. Its local cloth and
        # ground witnesses stop the continuation from carrying foreign paint.
        guide = np.where(cloth, 255, np.where(mask, 128, 0)).astype(np.uint8)
        cut = layer_matte.outline_cut(drawn[win], guide[win], rough[win])
        rough[win] = cloth[win] | (cut & mask[win])
    return rough


def _drawn_rim(shape, rim, drawn):
    """Check that an unoutlined donor still shows cloth just beyond the cover."""
    import numpy as np
    from scipy import ndimage
    from layer_matte import outline_cut
    from layer_paint import window

    win = window(rim, .025)
    if win is None:
        return shape
    edge = rim[win]
    guide = np.where(edge, 128, np.where(shape[win], 255, 0)).astype(np.uint8)
    picture = drawn[win]
    fit = outline_cut(picture, guide, shape[win] | edge)
    # Smoothing the cut can take a pixel of flat ground at a corner.
    if (guide == 0).any() and (guide == 255).any():
        ground = ndimage.distance_transform_edt(guide != 0, return_distances=False, return_indices=True)
        cloth = ndimage.distance_transform_edt(guide != 255, return_distances=False, return_indices=True)
        fit &= ~(picture == picture[tuple(ground)]).all(axis=2) | (picture == picture[tuple(cloth)]).all(axis=2)
    out = shape.copy()
    out[win] |= fit & edge
    return out


def _cover_rim(mask, covers, alpha, reach):
    """The narrow strip between this cover and opaque cloth of the same garment."""
    import numpy as np
    from scipy import ndimage

    cloth = (alpha == 255) & ~covers
    if not cloth.any():
        return mask & False
    away = ndimage.distance_transform_edt(~mask)
    near_cloth = ndimage.distance_transform_edt(~cloth) <= reach
    # Two outlines of one place can leave a narrow cut between them, with
    # donor paint on both sides and no opaque source witness in the middle.
    enclosed = ndimage.binary_fill_holes(mask) & ~mask
    if enclosed.any():
        gaps, count = ndimage.label(enclosed)
        widths = ndimage.maximum(away, gaps, np.arange(1, count + 1))
        near_cloth |= (gaps > 0) & (np.r_[False, widths <= reach][gaps])
    return (away <= reach) & near_cloth & ~covers


def laid(picture, rgba, hands, drawn, shape, cover=None, *, long=None, pixel_art=False, named_cover=False, bounded=False, cut_rgb=None):
    """(`rgba` with what the hands hid of the thing from `drawn`, bool: where it is made up, bool: where it changed). `hands`: where paint of the
    picture is none of the thing's; the tone goes over within it, and what the picture shows stays as it is. `shape`: the thing in `drawn` (bool);
    `cover`: its coverage 0..1 where a cutout knows it better. `long`: the longer side of the whole picture."""
    import numpy as np
    from item_whole import edge_colour
    from layer_torn import lit
    from scipy import ndimage

    tone, fade = (max(4, round((long or max(hands.shape)) * by)) for by in (TONE, FADE))
    alpha = rgba[..., 3].astype(np.float32) / 255
    solid = shape.astype(np.float32) if pixel_art else ndimage.gaussian_filter(shape.astype(np.float32), .7)
    if cover is not None:                               # the finder says which thing, the cutout where exactly it ends
        rim = ndimage.binary_dilation(shape, iterations=4) & ~ndimage.binary_erosion(shape, iterations=4, border_value=1)
        solid = np.where(rim, cover, solid)
    solid = np.where(solid < .02, 0, solid)
    if not pixel_art and not (bounded or named_cover):
        near = lambda m, by: ndimage.distance_transform_edt(~m) <= by if m.any() else m  # noqa: E731
        # What the hands hold beside it hides it too: a place of some width that the drawing fills and the picture does not, from the hands on.
        ids, _ = ndimage.label(ndimage.binary_opening(shape & (alpha < .5) & ~hands, iterations=EDGE), np.ones((3, 3)))
        also = np.isin(ids, np.setdiff1d(ids[near(hands, 2 * EDGE)], 0)) & (ids > 0)
        hands = hands | _mixed(picture, alpha, hands, drawn) | (near(also, 2 * EDGE) | near(hands, 2 * EDGE)) & shape & (alpha < .5)
        hands = hands | near(hands, EDGE) & ndimage.binary_erosion(shape, iterations=EDGE) & (alpha < .99)      # or a veil stays between the two
    seen = (alpha > .5) & ~hands
    new = np.where(hands, solid, alpha)
    if not pixel_art:                                   # well inside it is solid
        new = np.where(hands & ndimage.binary_erosion(shape, iterations=EDGE), 1, new)
    ids, count = ndimage.label(new > .5, np.ones((3, 3)))
    if count > 1:                                       # what does not hang on anything seen is no part of it
        loose = np.setdiff1d(np.arange(1, count + 1), ids[seen])
        new[np.isin(ids, loose) & hands] = 0
    made = hands & (new > 0)
    changed = hands & ((new > 0) | (alpha > 0))
    colour = rgba[..., :3]
    if made.any():
        paint = drawn
        if named_cover and not pixel_art:
            from seam_cut import match_tone

            shared = seen & shape & (ndimage.distance_transform_edt(~hands) <= tone + fade)
            paint, _ = match_tone(colour, drawn, hands, shared)
        elif not pixel_art:
            parts, n = ndimage.label(seen, np.ones((3, 3)))
            near = [p for p in (parts == k for k in range(1, n + 1)) if p.sum() >= FEW]
            if near:
                paint = lit(picture, drawn, near, hands, wide=max(8, tone))
        if cut_rgb is not None:
            # The cutout already unmixed the free edge. Borrow that colour with
            # the same tone correction as the rest of this donor.
            corrected = cut_rgb.astype(np.int16) + paint.astype(np.int16) - drawn
            paint = np.where(((new > 0) & (new < .96))[..., None], np.clip(corrected, 0, 255), paint)
        whole = np.where(made[..., None], paint, np.where(seen[..., None], colour, paint))
        if not pixel_art and not named_cover:
            # The shade of the fingers stays where it is seen; from there the made paint comes into its own tone.
            of = lambda a: ndimage.gaussian_filter(a.astype(np.float32), (2, 2, 0))  # noqa: E731
            step = of((colour.astype(np.float32) - paint) * seen[..., None]) / np.maximum(of(seen[..., None]), 1e-3)
            away, at = ndimage.distance_transform_edt(~seen, return_indices=True)
            step = of(np.where(np.abs(step).max(axis=2, keepdims=True) > TONED, 0, step)[tuple(at)]) * np.clip(1 - away / fade, 0, 1)[..., None]
            whole = np.where(made[..., None], np.clip(np.rint(paint + step), 0, 255), whole)
        if not pixel_art and cut_rgb is None:
            whole = edge_colour(whole.astype(np.uint8), new, made | seen)
        colour = np.where((made if pixel_art else changed)[..., None], whole, colour)
    out = np.where(changed[..., None], np.dstack([colour, np.rint(new * 255)]), rgba)
    return out.astype(np.uint8), made & (new > .5), changed


def _place_paint(picture, item, rgba, body, seen, covers, win, tries, best, pick, rec, first_way, pixel_art, choice_path):
    """Lay each accepted drawing in its place and under the adjacent seen rim."""
    from pathlib import Path
    import numpy as np
    from scipy import ndimage
    import layer_cover_choices
    import pixel_layers

    cloth, source = rgba[win], picture[win]
    near_covers = [(word, mask[win] if mask is not None else None) for word, mask in covers]
    more = None
    if best is not None and best["shape"] is not None and any(mask is None for _, mask in covers):
        more = ndimage.binary_opening(best["shape"] & ~body[win], iterations=1 if pixel_art else EDGE)
        more = ndimage.binary_dilation(more, iterations=1 if pixel_art else 2 * EDGE) & best["shape"]
    rows = layer_cover_choices.places(near_covers, more)
    requested = pick if isinstance(pick, dict) else {}
    layer_cover_choices.require_places(pick, rows)
    by_id = {take["id"]: take for take in tries}
    layer_cover_choices.require_drawings(pick, by_id)
    if not rows:
        return []
    whole = np.logical_or.reduce([row["mask"] for row in rows])
    owner = np.argmin(np.stack([ndimage.distance_transform_edt(~row["mask"]) for row in rows]), axis=0)
    style = pixel_layers.measured(picture, pixel_art) if pixel_art else None
    grid = pixel_layers.Cells(style, picture.shape) if style else None
    reach_px = max(2 * EDGE, int(np.ceil(np.max(style.get("cell") or style["grid_size"])))) if style else 2 * EDGE
    for index, row in enumerate(rows):
        mask = row["mask"]
        row["drafts"] = layer_cover_choices.check(source, seen[win], whole, mask, tries, near_covers, pixel_art=pixel_art)
        preferred = next((candidate["id"] for candidate in row["drafts"] if not candidate["mark"]), SEEN)
        take_id = requested.get(row["id"], pick if isinstance(pick, str) else preferred)
        take = by_id.get(take_id)
        row.update(take=take_id, made=0)
        if take is None:
            continue
        owned = owner == index
        rim = _cover_rim(mask, whole, cloth[..., 3], reach_px) & owned
        if grid is not None and grid.area.max() > 1:
            around = np.zeros(body.shape, bool)
            around[win] = ndimage.binary_dilation(mask)
            at_place = grid.whole(around)[win]
            open_cells = grid.most(rgba[..., 3] == 0, 1)[win]
            rim &= at_place | ~open_cells
        reach = mask | rim
        shape, cover = take["shape"], take["cover"]
        bounded = shape is None
        if bounded:
            shape = _continued_outline(body[win], mask, take["drawn"])
            shape = _drawn_rim(shape, rim, take["drawn"])
        elif not pixel_art:
            if cover is not None and take.get("cut_rgb") is not None:
                shape = cover >= .5
            _, lined = _with_line(source, mask, take["drawn"], shape, 2 * max(3, round(max(body.shape) / 300)))
            if cover is not None:
                cover = np.where(lined & ~shape, 1, cover)
            shape = lined
        piece, made, changed = laid(source, cloth, reach, take["drawn"], shape, cover,
                                    long=max(body.shape), pixel_art=pixel_art, named_cover=True, bounded=bounded, cut_rgb=take.get("cut_rgb"))
        # The donor must itself show cloth in the rim. Do not extend a free
        # edge by the matte's smoothing or take an unconnected patch nearby.
        donor = (cover > 0) if cover is not None else shape
        rim &= donor & (piece[..., 3] > 0)
        changed &= mask | rim
        made &= changed
        if not made.any():
            continue
        y, x = np.nonzero(changed)
        at = (y + (win[0].start or 0), x + (win[1].start or 0))
        at, pixels, made, under = _cover_cells(grid, at, piece[changed], made[changed], rim[changed])
        row["made"] = int(made.sum())
        if made.any():
            rec.setdefault("cover_paint", []).append((item["name"], at, pixels, made, take["way"], under))
    if choice_path:
        layer_cover_choices.sheet(Path(choice_path), source, rows, tries)
    at_x, at_y = win[1].start or 0, win[0].start or 0
    report = [{k: v for k, v in row.items() if k != "mask"} for row in rows]
    for row in report:
        x0, y0, x1, y1 = row["at"]
        row["at"] = [x0 + at_x, y0 + at_y, x1 + at_x, y1 + at_y]
    rec.setdefault("cover_choices", {})[item["name"]] = report
    return rows


def _cover_cells(grid, at, pixels, made, under):
    """Use whole cells, backing the seen cloth if a cell reaches into its rim."""
    if grid is None or grid.area.max() == 1:
        return at, pixels, made, under
    import numpy as np

    samples = np.zeros(grid.shape, bool)
    samples[at] = True
    full = grid.most(samples, 1)
    rgba = np.zeros((*grid.shape, 4), np.uint8)
    rgba[at] = pixels
    donor = np.zeros_like(samples)
    donor[at] = made
    edge = np.zeros_like(samples)
    edge[at] = under
    at = np.nonzero(full)
    made = grid.most(donor)[at]
    rgb = grid.spread(grid.paint(rgba[..., :3], donor))[at]
    return at, np.column_stack((rgb, made.astype(np.uint8) * 255)), made, grid.whole(edge)[at]


def apply_cover_paint(layers, source, patches):
    """Apply named-cover paint after rim repair and cell settlement.

    Outside the place itself the seen garment goes over the donor, so an
    opaque source pixel stays byte-for-byte as it was after settlement.
    """
    import numpy as np
    from scipy import ndimage
    import layer_cleanup
    import layer_rounds

    changed = set()
    for name, at, pixels, made, way, under in patches:
        owner = layer_cleanup.writable(layers.get(name))
        before = owner.rgba[at]
        # Settlement can open part of the rim. Follow open pixels from the
        # covered paint on this finished matte, stopping at intact seen cloth.
        use = ~under
        if under.any():
            y, x = (axis - axis.min() for axis in at)
            seed = np.zeros((int(y.max()) + 1, int(x.max()) + 1), bool)
            seed[y, x] = ~under & made
            reachable = seed.copy()
            reachable[y[under], x[under]] = (before[under, 3] < 255) & (pixels[under, 3] > 0)
            use = use | ndimage.binary_propagation(seed, mask=reachable)[y, x]
        at = tuple(axis[use] for axis in at)
        made, under, pixels = made[use], under[use], pixels[use].copy()
        if not len(pixels):
            continue
        if under.any():
            front = before[use][under].astype(np.uint32)
            back = pixels[under].astype(np.uint32)
            front_weight = front[:, 3] * 255
            back_weight = back[:, 3] * (255 - front[:, 3])
            weight = front_weight + back_weight
            colour = front[:, :3] * front_weight[:, None] + back[:, :3] * back_weight[:, None]
            pixels[under, :3] = (colour + weight[:, None] // 2) // weight[:, None]
            pixels[under, 3] = (weight + 127) // 255
            made |= under
        owner.rgba[at] = pixels
        if owner.made is not None:
            owner.made[at] = 0
        recorded = np.zeros(source.shape[:2], bool)
        recorded[at] = made
        layer_cleanup.record_paint(owner, recorded, way)
        wanted = source[at]
        wrong = (layer_cleanup._composed(layers, at) != wanted).any(axis=1)
        opaque = wanted[:, 3] == 255
        if (rest := wrong & opaque).any():
            layer_cleanup.rest_patch(layers, owner, tuple(axis[rest] for axis in at), wanted[rest],
                                     top=True, suffix="rim_rest")
        if (soft := wrong & ~opaque).any():
            where = np.zeros(source.shape[:2], bool)
            where[tuple(axis[soft] for axis in at)] = True
            layer_cleanup.restore_exact(layers, source, 0, where=where)
        next(row for row in layers.tree["parts"] if row["name"] == name)["box"] = owner.bbox()
        changed.add(name)
    if changed:
        layer_rounds._only_hidden(layers, names=changed)


def complete(picture, items, hands, limbs, rec, runner, find, *, seed, number, words, cut=None, kept=None, pixel_art=False, picks=None, first_way=0, stood=(), covers=None, again="resume", edit_model=None, drafts=(), cover_takes=(), choice_path=None):
    """Make the held ones of `items` (lifted layers of a round) whole: {name: (at, say, hint)} of what was done. `hands`: bool, the hands that the
    picture shows, one mask or a list of them; `limbs`: the arms. `rec`, the record of the round, hears of drawings and ways. `find(pictures, words)`: the finds in each, in one load. `cut(crops)`: a cutout model's
    coverage of each. `words`: {name: what the thing is called}; `stood`: names of the
    things that a hand holds, or {name: its mask in the picture}. Only hands that touch the thing hide any of it. `covers`: {name: [(word, bool mask, or None where no outline shows it)]}, what lies over a
    garment as the caller names it; such an item needs no hand. `again`: how the notes tell the caller to try again. `first_way`: ways of earlier rounds."""
    import shutil
    import tempfile
    from pathlib import Path
    import cv2
    import numpy as np
    import draft_join
    import item_whole
    import layer_cover_choices
    import layer_fill_shared as fill
    import paths
    import removal_drafts
    from layer_hands import touches
    from PIL import Image
    from scipy import ndimage

    edit_model = str(edit_model or fill.DEFAULT_EDIT_MODEL).strip().lower()
    shape, told = picture.shape[:2], {}
    unit = max(2, round(max(shape) * MARGIN))
    root = Path(paths.code_root) / "data/artpipe/tmp"
    root.mkdir(parents=True, exist_ok=True)
    if not isinstance(hands, (list, tuple)):
        ids, n = ndimage.label(hands, np.ones((3, 3)))
        hands = [ids == k for k in range(1, n + 1)]
    for item in items:
        name, pick = item["name"], (picks or {}).get((item["name"], "itself"))
        on_it = (covers or {}).get(name) or ()
        if name not in stood and not on_it or pick == SEEN:
            continue
        rgba = np.asarray(item["rgba"])
        body = rgba[..., 3] > 127
        whole = stood[name] if isinstance(stood, dict) and name in stood else body
        on_it = [(w, m if m is None else on_top(m, body, 3 * unit)) for w, m in on_it]
        if on_it:
            if all(mask is not None for _, mask in on_it):
                layer_cover_choices.require_places(pick, layer_cover_choices.places(on_it))
            if isinstance(pick, dict) and set(pick.values()) == {SEEN}:
                continue
            count = DRAWINGS * len(drafts) + len(cover_takes) if drafts or cover_takes else 2 * DRAWINGS
            layer_cover_choices.require_drawings(pick, (f"{ALONE}_{i}" for i in range(1, count + 1)))
        lies_on = [m for _, m in on_it if m is not None] if on_it else [m for m in hands if touches(m, whole, picture)]    # another person's hand beside it is not in it
        mine = np.any([np.zeros(shape, bool), *lies_on], axis=0)
        seen = body & ~ndimage.binary_dilation(mine, iterations=unit)
        reach = ndimage.binary_dilation(body, iterations=3 * unit)
        if not mine.any() and not on_it or seen.sum() < FEW:
            continue
        over = mine if on_it else mine | limbs & ~body      # a sleeve is the coat's own
        beside = ndimage.binary_dilation(mine, iterations=2) | over     # too near to compare anything by
        word = word_for(words.get(name) or name)
        off, named = list(dict.fromkeys(w for w, _ in on_it)), listed([w for w, _ in on_it]) if on_it else "hands"
        gripping = [w for w, m in on_it if m is not None and any(2 * np.count_nonzero(m & o) > np.count_nonzero(o) for o in hands)]     # hands, bare or gloved

        def told_off(which, k):
            """The words of the `k`th drawing for what is to go: hands leave a coat that has sleeves in one way, and an apron in the other."""
            grip, things = [w for w in which if w in gripping], [w for w in which if w not in gripping]
            gone = things if k % 2 else which
            return {"covers": listed(which), "off": f"Remove {listed(gone)}. " if gone else "", "hands": ARMS[k % 2].format(hands=listed(grip), word=word) if grip else ""}
        (x0, y0, x1, y1), size = crop(seen, shape)
        win = np.s_[y0:y1, x0:x1]
        folder, tries = Path(tempfile.mkdtemp(prefix="held-", dir=root)), []

        def draw(kind, image, ask, which=(), ways=(0, 1)):
            """The two drawings of one kind, each {"id", "way", "file", "score", "drawn", "shape", "cover"}; "shape" is None where it does not count.
            `image`: the picture, or the file of a drawing to go on from. `which`: what lies over the garment and is to go;
            `ways`: the wording for hands in each."""
            file = folder / f"{kind}.png"
            if isinstance(image, Path):
                shutil.copyfile(image, file)
            else:
                Image.fromarray(image[win]).resize(size, Image.Resampling.NEAREST if pixel_art else Image.Resampling.LANCZOS).save(file)
            first = kind in ("scene", "plain")
            first_number = 0 if kind == "scene" else DRAWINGS
            asks = []
            for i, draft in enumerate(drafts or ({},)):
                for k in range(DRAWINGS):
                    ordinal = i * DRAWINGS + k
                    prompt = draft.get("prompt") or ask.format(word=word, **told_off(which, ways[k]) if which else {})
                    asks.append((f"{ALONE}_{first_number + ordinal + 1}", seed + 900 + ordinal + (0 if first else DRAWINGS),
                                 draft.get("edit_model", edit_model), prompt, ways[k]))
            steps = [
                fill._build_edit_step(f"held_{seed}_{name}_{take}", file, prompt, own_seed, model, folder, width=size[0], height=size[1])
                for take, own_seed, model, prompt, _ in asks
            ]
            rec["edits"] += len(steps)
            try:
                reports, dirs = runner(steps, asks[0][1])
                failed = None
            except (OSError, RuntimeError, ValueError) as exc:
                reports, dirs, failed = {}, {}, str(exc)[:200]
            out = []
            for (take, own_seed, model, _, wording), step in zip(asks, steps):
                row = {"way": "redraw", "engine": model, "seed": own_seed, "try": 1, "drawing": take}
                png, why = (None, failed) if failed is not None else fill._plate_of(step["id"], reports, dirs)
                if png is None:
                    rec["tries"].append({**row, "thing": f"{name} alone", "error": why})
                    continue
                png = removal_drafts.unframed(png, model, *size)
                with Image.open(png) as im:
                    big = np.asarray(im.convert("RGB"))
                small = np.asarray(Image.fromarray(big).resize((x1 - x0, y1 - y0), Image.Resampling.NEAREST if pixel_art else Image.Resampling.LANCZOS))
                shutil.copyfile(png, folder / f"{take}-drawn.png")
                out.append({"id": take, "png": folder / f"{take}-drawn.png", "way": row, "big": big, "drawn": small, "file": kept(name, take, small) if kept else take, "shape": None, "cover": None, "cut": False, "left": {}, "asked": wording, "score": 0.})
            return out

        def inspect(out):
            cuts = (cut([o["drawn"] for o in out]) if cut and out and not on_it and not pixel_art else None) or [None] * len(out)
            fit_in = lambda m: cv2.resize(np.asarray(m, np.float32), (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)  # noqa: E731
            for one, finds, cover in zip(out, find([o.pop("big") for o in out], [word, *off, "hand"]) if out else (), cuts):
                finds = [(f["word"], f["score"], fit_in(f["mask"]) > .5) for f in finds]
                one["finds"] = finds
                one["left"] = still_over([(w, m[win]) for w, m in on_it if m is not None], finds)
                if on_it:
                    cloth = [m for label, _, m in finds if label == word and (m & seen[win]).sum() >= FEW]
                    found = max(cloth, key=lambda m: np.count_nonzero(m & seen[win]), default=None)
                else:
                    found = drawn_thing(seen[win], mine[win], finds, word, cover)
                if found is None:
                    if on_it and not pixel_art:
                        one["drawn"], _ = draft_join.align_thing(
                            picture[win], one["drawn"], mask=seen[win], exclude=beside[win], ground=False)
                    continue
                extra = [found.astype(np.uint8) * 255, *(() if cover is None else (np.rint(np.clip(cover, 0, 1) * 255).astype(np.uint8),))]
                if not pixel_art:
                    one["drawn"], extra, _ = draft_join.align_thing(
                        picture[win], one["drawn"], mask=seen[win] & found if on_it else seen[win],
                        exclude=beside[win], ground=False, extra=extra)
                    extra = [np.asarray(e) for e in extra]
                one["shape"], one["cover"] = extra[0] > 127, extra[1] / 255 if len(extra) > 1 else None
                one["cut"] = cut_off(found, seen[win], (x0, y0, x1, y1), shape)      # its end would be a straight line in the layer
                one["score"] = item_whole.agrees(picture[win][..., ::-1], seen[win], one["drawn"][..., ::-1], one["shape"])["score"]
            return out

        def cut_donors(takes):
            if pixel_art:
                return
            import layer_matte

            found = [t for t in takes if t["shape"] is not None]
            if not found:
                return
            import os
            import photo_rim

            for_cut = [{"picture": t["drawn"], "mask": t["shape"]} for t in found]
            cutouts = layer_matte.cut_marked(for_cut, workdir=folder / "cut", engine="vitmatte_base",
                                            priority=int(os.environ.get("ARTPIPE_GPU_PRIORITY", 2)))
            for take, cutout in zip(found, cutouts):
                if cutout[..., 3].max() > 127:
                    alpha = cutout[..., 3].astype(np.float32) / 255
                    solid = alpha >= .5
                    # Keep ink across tiny cuts in the matte. A real opening
                    # with other paint inside it stays open.
                    break_in_ink = ~solid & ndimage.binary_closing(solid, iterations=EDGE) & photo_rim.seen_ink(take["drawn"], None, 2 * EDGE)
                    take["cover"] = np.where(break_in_ink, 1, alpha)
                    take["cut_rgb"] = cutout[..., :3]

        def saved_takes():
            resize = Image.Resampling.NEAREST if pixel_art else Image.Resampling.LANCZOS
            out = []
            for i, take in enumerate(cover_takes, DRAWINGS * len(drafts) + 1):
                ident = f"{ALONE}_{i}"
                with Image.open(take["image"]) as im:
                    im = im.convert("RGB")
                    if im.size != (x1 - x0, y1 - y0):
                        raise ValueError(f"{ident}: cover_takes needs the original choice crop at {x1 - x0} × {y1 - y0} pixels")
                    small = np.asarray(im)
                    big = np.asarray(im.resize(size, resize))
                way = {"way": "saved", "engine": take["edit_model"], "drawing": ident}
                if take.get("seed") is not None:
                    way["seed"] = take["seed"]
                out.append({"id": ident, "way": way, "big": big, "drawn": small, "file": kept(name, ident, small) if kept else ident,
                            "shape": None, "cover": None, "cut": False, "left": {}, "score": 0.})
            return out

        try:
            saved = saved_takes() if cover_takes else []
            if not cover_takes or drafts:
                tries += inspect(draw("scene", picture, UNCOVER if on_it else ASK, off))
            tries += inspect(saved)
            if not drafts and not cover_takes:
                good = [t for t in tries if t["shape"] is not None]
                if on_it and good and all(t["left"] for t in good):
                    base = max(good, key=lambda t: (not t["cut"], -sum(t["left"].values()), t["score"]))
                    worked = sorted({t["asked"] for t in good})
                    tries += inspect(draw("again", base["png"], UNCOVER, list(base["left"]), (worked[0], worked[-1])))
                elif not good:
                    tries += inspect(draw("scene2", picture, UNCOVER, off) if on_it else draw("plain", on_plain(picture, seen, mine), PLAIN))
            if on_it:
                cut_donors(tries)
        finally:
            shutil.rmtree(folder, ignore_errors=True)
        best = next((t for t in tries if t["id"] == pick), None) or max(tries, key=lambda t: (t["shape"] is not None, not t["cut"], -sum(t["left"].values()), t["score"]), default=None)
        files = ", ".join(t["file"] for t in tries) or "none was drawn"
        if isinstance(pick, str) and pick not in (t["id"] for t in tries):
            raise ValueError(NONE.format(pick=pick, name=name, there=", ".join(f"{t['id']} ({t['file']})" for t in tries) or "none"))
        if on_it:
            chosen = _place_paint(picture, item, rgba, body, seen, on_it, win, tries, best, pick, rec,
                                  first_way, pixel_art, choice_path)
            selected = {row["take"] for row in chosen if row["made"]}
            for t in tries:
                rec["tries"].append({**t["way"], "thing": f"{name} alone", "taken": t["id"] in selected, "file": t["file"], "score": t["score"]})
            at = [x0, y0, x1, y1]
            place = f"H{number}.{len(told) + 1}"
            pixels = sum(row["made"] for row in chosen)
            if pixels:
                took = ", ".join(dict.fromkeys(row["take"] for row in chosen if row["made"]))
                missed = [row["id"] for row in chosen if not row["made"]]
                note = WHOLE.format(id=place, name=name, pixels=pixels, took=took, round=number, files=files, covers=named, again=again)
                if missed:
                    note += f" No paint was taken at {', '.join(missed)}."
                told[name] = {"check": "held", "id": place, "at": at, "tried": len(tries), "hint": True, "say": note}
            else:
                told[name] = {"check": "held", "id": place, "at": at, "tried": len(tries),
                              "say": GAPS.format(id=place, name=name, files=files, covers=named, again=again)}
            continue
        y, x = np.nonzero(over & reach if (over & reach).any() else body)
        at, place = [int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1], f"H{number}.{len(told) + 1}"
        counts = best is not None and best["shape"] is not None
        for t in tries:
            rec["tries"].append({**t["way"], "thing": f"{name} alone", "taken": counts and t is best, "file": t["file"], "score": t["score"]})
        if not counts:
            told[name] = {"check": "held", "id": place, "at": at, "tried": len(tries), "say": GAPS.format(id=place, name=name, files=files, covers=named, again=again)}
            continue
        piece, *where = laid(picture[win], rgba[win], over[win], best["drawn"], best["shape"], best["cover"],
                             long=max(shape), pixel_art=pixel_art)
        made, changed = (np.zeros(shape, bool) for _ in range(2))
        made[win], changed[win] = where
        item["rgba"] = rgba.copy()
        beyond = over & (rgba[..., 3] > 0)                  # an earlier drawing may have made it longer beneath the hands
        beyond[win] = False
        item["rgba"][beyond], changed = 0, changed | beyond
        item["rgba"][win] = piece
        if made.sum() >= FEW:
            y, x = np.nonzero(made)
            at = [int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1]
            rec["ways"].append(best["way"])
            table = np.zeros(shape, np.int32) if item.get("made") is None else np.asarray(item["made"]).astype(np.int32)
            table[changed] = 0
            table[made] = first_way + len(rec["ways"])
            item["made"] = table
            told[name] = {"check": "held", "id": place, "at": at, "tried": len(tries), "hint": True,
                          "say": WHOLE.format(id=place, name=name, pixels=int(made.sum()), took=best["id"], round=number, files=files, covers=named, again=again)
                          + (STILL.format(left=listed(best["left"])) if best["left"] else "")}
        item["matte_rim"] = changed if item.get("matte_rim") is None else np.asarray(item["matte_rim"]) | changed
    return told
