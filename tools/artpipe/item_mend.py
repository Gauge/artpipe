"""Mend a drawn layer where a check finds a fault, then ask the same check again.

Works on one picture: `image` is the drawn layer and `source` what the picture
shows of it, both RGBA arrays (BGR order) in the same camera. The picture is the
truth for each pixel it shows. Nothing here clears a fault by itself: only the
check that found it can."""
import cv2 as cv
import numpy as np

import item_detail
import item_profile

TRIES = 3
DETAIL = 16.        # Lab distance from which a visible detail counts as another one
SLACK = 2           # pixels a detail may sit beside its place


def _lab(image):
    return cv.cvtColor(image[..., :3].astype(np.float32)/255., cv.COLOR_BGR2Lab)


def fill(image, region):
    """Continue the paint beside an open region into it."""
    from item_finish import continue_cloth, continue_surface

    region = region & (image[..., 3] < 128)
    result = image.copy()
    result[region] = 0
    if region.any() and (image[..., 3] >= 128).any():
        # Only paint that borders the region feeds it, never a part across open ground.
        source = result.copy()
        source[cv.dilate(region.astype(np.uint8), np.ones((13, 13), np.uint8)) == 0] = 0
        if not (source[..., 3] >= 128).any():
            source = result
        bank = source[..., 3] >= 128
        between = np.zeros_like(bank)
        for axis in (0, 1):
            before = np.maximum.accumulate(bank, axis=axis)
            after = np.flip(np.maximum.accumulate(np.flip(bank, axis), axis=axis), axis)
            between |= before & after
        result[region] = continue_surface(source, region)[region]
        # A patch that is not framed on two sides has nothing to run on to. There the tone fades out softly.
        loose = region & ~between
        _, patches = cv.connectedComponents(region.astype(np.uint8))
        sizes = np.maximum(np.bincount(patches[region], minlength=patches.max()+1), 1)
        soft = region & (np.bincount(patches[loose], minlength=patches.max()+1) > .1*sizes)[patches]
        if soft.any():
            result[soft] = continue_cloth(source, bank, region)[soft]
            result[soft, 3] = 255
    return result


def closed_join(image, near, one=1.):
    """The piece solid where seen and made cloth meet: the soft edge of a cut stays only against the outside.

    near: the made part. A see-through place that the picture shows itself, away from it, is left alone."""
    alpha = image[...,3]
    away = cv.distanceTransform((alpha>0).astype(np.uint8),cv.DIST_L2,5)
    beside = cv.dilate(np.asarray(near).astype(np.uint8),item_profile.square(7,one))>0
    soft = beside & (alpha>0) & (alpha<255) & (away>max(2.5,2.5*one))
    if not soft.any():
        return image
    image = image.copy()
    image[soft] = 0
    image = fill(image,soft)
    image[soft,3] = 255
    return image


def own_trim(source, *, inset=4., band=3):
    """Edge paint of the picture that belongs to the piece: a band of its own, not a thin halo.

    An outline or the light rim of a cut-out is one or two pixels wide. A border,
    a stripe or a hem that differs from the paint inside it is wider."""
    from item_finish import continue_cloth

    solid = source[..., 3] == 255
    depth = item_detail.distance(~solid)
    core = solid & (depth >= inset)
    rim = solid & ~core
    if not core.any() or not rim.any():
        return np.zeros_like(solid)
    inner = continue_cloth(source, core, rim)
    other = rim & (np.abs(source[..., :3].astype(int)-inner[..., :3]).max(axis=2) > 12)
    wide = cv.morphologyEx(other.astype(np.uint8), cv.MORPH_OPEN, np.ones((band, band), np.uint8)) > 0
    wide = other & (cv.dilate(wide.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    # Where nothing differs from the inside there is nothing to lose either.
    return wide | (rim & ~other)


def seen_audit(image, truth, known, limit=2):
    """Every known pixel must carry the paint of the picture, to the byte levels of the light steps."""
    if not known.any():
        return {"status": "unmeasured", "pixels": 0}
    lost = known & (image[..., 3] < 128)
    change = np.abs(image[..., :3].astype(int)-truth[..., :3]).max(axis=2)
    wrong = known & ~lost & (change > limit)
    return {"status": "fail" if lost.any() or wrong.any() else "pass", "pixels": int(known.sum()), "limit": limit,
            "recoloured_pixels": int(wrong.sum()), "max_change": int(change[known & ~lost].max(initial=0)),
            "lost_pixels": int(lost.sum())}


def check_spans(image, spans):
    """Where the piece runs on under a nearer part it must not be open."""
    count = int((spans & (image[..., 3] < 128)).sum())
    limit = max(24, round(.02*spans.sum()))
    return {"status": "fail" if count > limit else "pass", "open_pixels": count, "limit_pixels": limit}


def foreign(image, source, where, one=1.):
    """Paint in a made part that the piece has nowhere it is seen, however thin it is.

    Every pixel is compared with all paints of the piece. How far its own paints lie from their
    neighbours says how far a new one may lie, so a pattern allows more than a plain cloth."""
    seen = source[..., 3] >= 250
    inner = cv.erode(seen.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    seen = inner if inner.sum() >= .3*seen.sum() else seen
    solid = image[..., 3] >= 128
    where = where & solid & ~(source[..., 3] >= 128)
    if seen.sum() < 30 or not where.any():
        return np.zeros_like(where)
    weight = np.array([.5, 1., 1.])         # light and shade change more within one cloth than its colour
    own, made = _lab(source)[seen]*weight, _lab(image)*weight
    cells, share = np.unique((own//4).astype(int), axis=0, return_counts=True)
    paints = (cells[share >= max(2, .0005*len(own))]+.5)*4
    if not len(paints):
        return np.zeros_like(where)
    middle = np.median(own, axis=0)
    spread = np.median(np.linalg.norm(own-middle, axis=1))
    # A shade between two of its own paints is a mixture of them.
    dark, light = np.percentile(own[:, 0], (1, 99))
    values, back = np.unique((made[where]*2).round().astype(int), axis=0, return_inverse=True)
    points = values/2.
    far = np.full(len(points), np.inf)
    for k in range(0, len(points), 4096):
        part = points[k:k+4096, None]-paints[None]
        # Deeper folds under a cover are the same cloth: only half of what is darker than ever seen counts.
        part[..., 0] *= np.where(points[k:k+4096, None, 0] < dark, .5, 1.)
        far[k:k+4096] = np.linalg.norm(part, axis=2).min(1)
    odd = np.zeros_like(where)
    odd[where] = (far > max(8., 2*min(spread, 8.)))[back.ravel()]
    # The outermost pixels mix with the ground by nature. A thin thing inside does not lie there.
    odd &= item_detail.distance(~solid) > 1.5*max(1., one)
    _, parts, stats, _ = cv.connectedComponentsWithStats(odd.astype(np.uint8), connectivity=8)
    size = stats[:, cv.CC_STAT_AREA] >= 12*one*one
    size[0] = False
    return size[parts]


def attached(region, seen):
    """The parts of a hidden region that continue something. A patch that touches no seen pixel does not."""
    _, groups = cv.connectedComponents(region.astype(np.uint8))
    near = cv.dilate(seen.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    touched = np.unique(groups[near & region])
    return np.isin(groups, touched[touched > 0])


def unpainted(image, source):
    """Bare canvas that the model left in a hidden part: white where nothing seen of the piece is white."""
    lab = _lab(image)
    white = lambda pixels: (pixels[..., 0] > 90) & (np.hypot(pixels[..., 1], pixels[..., 2]) < 7)
    seen = source[..., 3] >= 128
    empty = np.zeros_like(seen)
    if seen.sum() < 30 or white(_lab(source))[seen].mean() > .02:
        return empty
    left = white(lab) & (image[..., 3] >= 128) & ~seen
    count, groups, stats, _ = cv.connectedComponentsWithStats(cv.morphologyEx(left.astype(np.uint8), cv.MORPH_OPEN, np.ones((3, 3), np.uint8)))
    return np.isin(groups, 1+np.flatnonzero(stats[1:, cv.CC_STAT_AREA] >= 24)) if count > 1 else empty


def check_unpainted(image, source):
    count = int(unpainted(image, source).sum())
    return {"status": "fail" if count else "pass", "unpainted_pixels": count}


def paint_over(image, source):
    """Continue the paint beside bare canvas into it, with the grey seam around it."""
    region = cv.dilate(unpainted(image, source).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    region &= (image[..., 3] > 0) & (source[..., 3] < 128)
    result = image.copy()
    result[region] = 0
    return fill(result, region)


def _solid(source):
    solid = source[..., 3] >= 250
    inner = cv.erode(solid.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    return inner if inner.sum() >= .3*solid.sum() else solid


def _differs(image, source):
    """Where a visible detail of the picture is missing or another one was put. Broad light is no detail."""
    solid = _solid(source)
    lost = solid & (image[..., 3] < 128)
    both = solid & ~lost
    wrong = np.zeros_like(solid)
    if not both.any():
        return solid, lost, wrong
    x, y, w, h = cv.boundingRect(both.astype(np.uint8))
    x, y = max(0, x-SLACK), max(0, y-SLACK)
    box = np.s_[y:y+h+2*SLACK, x:x+w+2*SLACK]
    own, truth = _lab(image[box]), _lab(source[box])
    use = both[box].astype(np.float32)
    weight = cv.GaussianBlur(use, (0, 0), 15.)
    light = cv.GaussianBlur((own-truth)*use[..., None], (0, 0), 15.)/np.maximum(weight, 1e-4)[..., None]
    own = own-light
    drawn = image[box][..., 3] >= 128
    least = np.full(use.shape, np.inf, np.float32)
    for dy in range(-SLACK, SLACK+1):
        for dx in range(-SLACK, SLACK+1):
            near = np.linalg.norm(np.roll(own, (dy, dx), (0, 1))-truth, axis=2)
            least = np.minimum(least, np.where(np.roll(drawn, (dy, dx), (0, 1)), near, np.inf))
    wrong[box] = (use > 0) & (least > DETAIL)
    wrong = cv.morphologyEx(wrong.astype(np.uint8), cv.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
    _, groups, stats, _ = cv.connectedComponentsWithStats((wrong & both).astype(np.uint8))
    return solid, lost, wrong & both & (stats[groups, cv.CC_STAT_AREA] >= 8)


def detail_audit(image, source):
    """A redrawn layer must keep the details that the picture shows of it."""
    solid, lost, wrong = _differs(image, source)
    if solid.sum() < 64:
        return {"status": "unmeasured", "pixels": int(solid.sum())}
    limit = max(24, round(.02*solid.sum()))
    return {"status": "fail" if max(lost.sum(), wrong.sum()) > limit else "pass", "pixels": int(solid.sum()),
            "limit_pixels": limit, "wrong_detail_pixels": int(wrong.sum()), "lost_pixels": int(lost.sum())}


def check_detail(image, source):
    seen = detail_audit(image, source)
    return {"status": seen["status"], "seen": seen}


def put_back(image, source):
    """Take the visible details that a redrawing lost from the picture."""
    solid, lost, wrong = _differs(image, source)
    region = lost | wrong
    if region.sum() > .1*solid.sum():
        # The drawing lies beside the picture. Patches of both make neither.
        region = solid
    region = cv.dilate(region.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    region &= source[..., 3] >= 128
    # The outermost pixel of a cut carries what was behind it.
    inner = cv.erode((source[..., 3] >= 128).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    region &= inner | solid
    result = image.copy()
    result[region] = source[region]
    return result


def outline(image, target, *, unknown=None, support=None, source=None):
    """Bring the layer to its measured outline: stray paint goes, a missing part comes from the
    picture where it shows it and otherwise continues the paint beside it."""
    wanted = target if support is None else target | support
    allowed = wanted if unknown is None else wanted | unknown
    result = image.copy()
    result[~allowed] = 0
    open_ = wanted & (result[..., 3] < 128)
    if source is not None:
        shown = open_ & (source[..., 3] >= 128)
        result[shown] = source[shown]
        open_ &= ~shown
    return fill(result, open_)


def faults(check):
    """Each fault a check found: its size against its limit, and plain words."""
    found = {}
    edge = check.get("edge") or {}
    if edge.get("status") == "fail":
        sizes = [edge.get(k) or 0 for k in ("left_px", "right_px", "top_px", "bottom_px")]
        rows = edge.get("missing_internal_rows") or 0
        found["edge"] = max(max(sizes)/4., rows/4.), (f"its outline is up to {max(sizes)} px off the measured one"
                                                     + (f" and {rows} rows inside it are empty" if rows else ""))
    tone = check.get("tone") or {}
    if tone.get("status") == "fail":
        size = max((abs(v) for v in tone.get("delta_lab", [])), default=0.)
        around = [v for n in tone.get("neighbours", {}).values() if n["status"] == "fail" for v in map(abs, n["delta_lab"])]
        found["tone"] = max(size, *around, 0.)/3., (f"its colour is up to {max(size, *around, 0.):.0f} Lab units off "
                                                    + ("the view beside it" if around and max(around) >= size else "the picture"))
    rim = check.get("rim") or {}
    if rim.get("status") == "fail":
        found["rim"] = rim["delta_l_p95"]/4., f"its edge is up to {rim['delta_l_p95']:.0f} levels lighter or darker than the paint inside it"
    skin = check.get("skin") or {}
    if skin.get("status") == "fail":
        found["skin"] = float(skin["visible_pixels"]), f"{skin['visible_pixels']} pixels of it lie on bare skin"
    given = check.get("generated_support") or {}
    if given.get("status") == "fail":
        paint = given.get("colour") or {}
        size = paint.get("generated_recoloured_pixels", 0)+paint.get("observed_recoloured_pixels", 0)+given.get("dropped_pixels", 0)
        found["paint"] = 1.+size/100., given.get("reason") or "its hidden part was not kept"
    seen = check.get("seen") or {}
    if seen.get("status") == "fail":
        size = sum(seen.get(k, 0) for k in ("recoloured_pixels", "wrong_detail_pixels", "lost_pixels"))
        found["seen"] = 1.+size/100., f"{size} visible pixels differ from the picture"
    if check.get("open_pixels", 0) > check.get("limit_pixels", 0):
        found["open"] = check["open_pixels"]/check["limit_pixels"], f"{check['open_pixels']} pixels of it that a nearer part covers are open"
    if check.get("unpainted_pixels"):
        found["canvas"] = check["unpainted_pixels"]/24., f"{check['unpainted_pixels']} hidden pixels of it were left white by the model"
    if not found and check.get("status") == "fail":
        found["other"] = 1000., str(check.get("reason") or "it could not be fitted to its place").rstrip(".")
    return found


def words(check):
    return [text for _, text in faults(check).values()]


def rank(check):
    found = faults(check)
    return len(found), sum(size for size, _ in found.values())


def mend(image, measure, moves, tries=TRIES):
    """Measure, mend, measure again. The best measured picture is kept.

    `measure(image)` gives a check with `status`. `moves` are (words, faults it
    answers or None for all, function of the picture). Returns the picture, its
    own check and one record for each try."""
    check = measure(image)
    record = []
    if check.get("status") != "fail":
        return image, check, record
    first, best = words(check), (rank(check), image, check)
    for name, serves, move in moves:
        if len(record) == tries or best[2].get("status") != "fail":
            break
        if serves is not None and not set(serves) & set(faults(best[2])):
            continue
        entry = {"did": name, "found": words(best[2])}
        record.append(entry)
        try:
            made = move(best[1].copy())
            result = measure(made)
        except (ValueError, OSError, RuntimeError, cv.error) as exc:
            entry.update(kept=False, failed=str(exc)[:300])
            continue
        entry.update(left=words(result), kept=rank(result) < best[0])
        if entry["kept"]:
            best = rank(result), made, result
    return best[1], dict(best[2], first_faults=first, repairs=record), record
