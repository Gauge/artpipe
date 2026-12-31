"""Pictures drawn with flat colours: which light they have, their ink lines, and their hard shadow steps.

Smooth light changes a little from pixel to pixel; a stepped picture is flat between sharp edges. A shadow of a paint is
told from another paint by the other pictures: the light turns with the camera, so a spot that is shadowed in one picture
is lit in the next, while paint stays what it is."""
import numpy as np
from scipy import ndimage

GENTLE = .11         # change of brightness (log) over a garment's size inside the flat areas at which smooth and stepped are equally likely
LINE = .012          # widest ink line, as a share of the garment's size in the picture
DARK = .5            # an ink line is darker than this share of the paint on both of its sides
NEAR = .055          # colours (log) closer than this are one
SHARED = .08         # share of a shadow's spots that another picture must show lit


def size_of(mask):
    """The garment's size in the picture: the square root of its area, in pixels."""
    return float(np.sqrt(max(mask.sum(), 1)))


def bright(rgb):
    v = rgb.astype(np.float32) / 255; return np.where(v <= .04045, v / 12.92, ((v + .055) / 1.055) ** 2.4)


def ink(rgb, mask):
    """Ink lines on and round the garment, (H, W) true: thin, and much darker than the paint on both sides."""
    reach = max(int(round(LINE * size_of(mask))), 2); light = bright(rgb) @ np.float32([.2126, .7152, .0722]); y, x = ndimage.distance_transform_edt(~ndimage.binary_erosion(mask, iterations=reach + 1), return_distances=False, return_indices=True)
    round_ = ~ndimage.binary_dilation(mask, iterations=1); full = np.where(round_, light[y, x], light)            # outside the garment its paint goes on, so an outline has two sides
    closed = ndimage.grey_closing(full, footprint=disc(reach)); thin = (full < DARK * closed) & ~round_; core = (full < .75 * DARK * closed) & ~round_
    beyond = ~mask & (light >= DARK * ndimage.grey_closing(light, footprint=disc(reach))); thin &= ~beyond; core &= ~beyond            # a dark background is no line
    name, count = ndimage.label(thin, np.ones((3, 3))); keep = np.zeros(count + 1, bool); keep[np.unique(name[core])] = True; keep[0] = False
    # a line is long: a dot, a button hole or a letter's dot is paint
    boxes = ndimage.find_objects(name); keep[1:] &= np.array([b is not None and max(s.stop - s.start for s in b) > 2.5 * reach for b in boxes], bool); return keep[name]


def disc(r):
    y, x = np.mgrid[-r:r + 1, -r:r + 1]; return x * x + y * y <= r * r + r


def original(view):
    """Only observed paint can tell us which colours and shadows the garment has."""
    mask = np.asarray(view["mask"], bool)
    for flag in ("added", "unknown"):
        if view.get(flag) is not None:
            mask = mask & ~np.asarray(view[flag], bool)
    return mask


def kind(views):
    """How the garment was drawn: dict(steps 0 to 1, how sure its light is stepped; lines 0 to 1, how sure it has ink lines;
    spread, the brightness left inside flat areas; ink, one mask per picture)."""
    masks, spread, share, own = [], [], [], []
    for v in views:
        lines = ink(v["rgb"], np.asarray(v["mask"], bool))
        masks.append(lines)
        mask = original(v)
        if not mask.any():
            continue
        size = size_of(mask)
        far = ndimage.binary_erosion(mask, iterations=2) & ~ndimage.binary_dilation(lines, iterations=2)
        logs = np.log(np.maximum(bright(v["rgb"]) @ np.float32([.2126, .7152, .0722]), 2e-3)); fine = ndimage.median_filter(logs, 3); jump = ndimage.maximum_filter(fine, 3) - ndimage.minimum_filter(fine, 3) > .12; calm = far & ~ndimage.binary_dilation(jump, iterations=1)
        name, count = ndimage.label(calm); area = np.bincount(name.ravel(), minlength=count + 1); area[0] = 0; big = np.flatnonzero(area > max(.0008 * size * size, 30))
        if len(big): soft = ndimage.gaussian_filter(np.where(calm, logs, 0), 1.5) / np.maximum(ndimage.gaussian_filter(calm.astype(np.float32), 1.5), 1e-3); spread.append(np.average(ndimage.standard_deviation(soft, name, big) * size / np.sqrt(area[big]), weights=area[big]))
        rim = mask & ~ndimage.binary_erosion(mask, iterations=2); share.append(ndimage.binary_dilation(lines, iterations=2)[rim].mean() if rim.any() else 0)
        if lines.any(): own.append((logs[far] < np.median(logs[lines]) + .15).mean() if far.any() else 0)          # ink is a colour of its own, not one of the paints
    s = float(np.median(spread)) if spread else 1.; lines = float(np.median(share)) if share else 0.; lines *= 1 - min(float(np.median(own)) / .03, 1) if own else 0
    return dict(steps=round(1 / (1 + (s / GENTLE) ** 4), 3), lines=round(float(np.clip((lines - .15) / .5, 0, 1)), 3), spread=round(s, 4), ink=masks)


def without(rgb, gone, mask):
    """The picture with the marked places filled from the nearest paint of the garment that is not marked."""
    good = mask & ~gone
    if not good.any(): return rgb
    y, x = ndimage.distance_transform_edt(~good, return_distances=False, return_indices=True); return np.where((gone & mask)[..., None], rgb[y, x], rgb)


def palette(logs, close=NEAR, most=48):
    """The flat colours in a list of log colours: (centres, share of each)."""
    left = logs; centres, shares = [], []
    while len(left) > max(.002 * len(logs), 20) and len(centres) < most:
        key = np.floor(left / close).astype(int); _, at, count = np.unique(key, axis=0, return_inverse=True, return_counts=True); c = np.median(left[at.ravel() == count.argmax()], 0)
        for _ in range(3):
            near = np.abs(left - c).max(1) < 1.5 * close
            if near.any(): c = np.median(left[near], 0)
        near = np.abs(left - c).max(1) < 2 * close
        if not near.any(): break
        centres.append(c); shares.append(near.sum() / len(logs)); left = left[~near]
    return np.array(centres), np.array(shares)


def settle(own, name, mask, centres):
    """Names for the pixels that lie in no flat area, by their own colour (log): a mix of the paints next to it is the edge
    between them and takes the closer one, any other takes the paint it looks like. -1 stays for a colour of its own, as
    in a trim too thin to have a flat area; it is kept as drawn, unless it is darker than the paint next to it, which is a rest of ink."""
    out = np.where(mask, name, -1)
    rows, cols = np.nonzero(mask & (name < 0))
    if len(rows):
        nearest = ndimage.distance_transform_edt(name < 0, return_distances=False, return_indices=True)
        for start in range(0, len(rows), 4096):
            block = slice(start, start + 4096)
            y, x = rows[block], cols[block]
            out[y, x] = _edge_labels(own[y, x], name, centres, nearest[:, y, x], y, x)
    return out


def _edge_labels(mine, name, centres, near, y, x):
    h, w = name.shape
    apart = np.abs(mine[:, None] - centres[None]).max(-1); beside = np.zeros(apart.shape, bool)
    for dy in range(-2, 3):
        for dx in range(-2, 3): there = name[np.clip(y + dy, 0, h - 1), np.clip(x + dx, 0, w - 1)]; at = np.flatnonzero(there >= 0); beside[at, there[at]] = True
    low, high = (pick(np.where(beside[..., None], centres[None], away), axis=1) for pick, away in ((np.min, np.inf), (np.max, -np.inf))); mix = ((mine > low - 2 * NEAR) & (mine < high + 2 * NEAR)).all(1)
    near = name[near[0], near[1]]; ink = near >= 0; ink &= ((mine - centres[near]) @ np.float32([.2126, .7152, .0722])) < -2 * NEAR
    return np.where(mix, np.where(beside, apart, np.inf).argmin(1), np.where(apart.min(1) < 3 * NEAR, apart.argmin(1), np.where(ink, near, -1)))


def flatten(views, spots, ok):
    """Bring the shadow steps back to their base colours. `views` as in garment_colour, `spots` (V, N, 2) the pixel of each
    spot of the cloth, `ok` (V, N) whether it is seen there. Returns (views with flat rgb, report): report lists every
    base colour with its shadows as 0 to 255 values."""
    rows, near, flats = [], [], []
    for v in views:
        mask = original(v); logs = np.log(np.maximum(bright(v["rgb"]), 2e-3)); fine = np.stack([ndimage.median_filter(logs[..., c], 3) for c in range(3)], -1)
        jump = (np.stack([ndimage.maximum_filter(fine[..., c], 3) - ndimage.minimum_filter(fine[..., c], 3) for c in range(3)], -1)).max(-1) > 1.5 * NEAR; flat = mask & ~jump; rows.append(fine); flats.append(flat)
    every = np.concatenate([r[f][::7] for r, f in zip(rows, flats)]); centres, share = palette(every)
    if not len(centres): return views, dict(base=[])
    names = []
    for r, f in zip(rows, flats):
        # One running minimum, with the first centre winning ties as in argmin.
        name = np.full(f.shape, -1, np.int16)
        best = np.full(f.shape, np.inf, r.dtype)
        for index, c in enumerate(centres):
            distance = np.abs(r - c).max(-1)
            name[distance < best] = index
            np.minimum(best, distance, out=best)
        name[(best > 3 * NEAR) | ~f] = -1
        names.append(name)
    n = len(centres)
    told = np.full(ok.shape, -1, np.int16)
    for k, name in enumerate(names):
        h, w = name.shape
        calm = ndimage.minimum_filter(name, 5) == ndimage.maximum_filter(name, 5)
        x, y = np.clip(spots[k].astype(int), 0, [w - 1, h - 1]).T
        told[k] = np.where(ok[k] & calm[y, x], name[y, x], -1)
    level = centres @ np.array([.2126, .7152, .0722])
    both, again = np.zeros((n, n), int), np.zeros(n, int)
    for start in range(0, told.shape[1], 8192):
        block = told[:, start:start + 8192]
        seen = np.stack([(block == c).any(0) for c in range(n)]).astype(float)
        # Dot products count shared spots exactly, without a colours² × spots array.
        both += (seen @ seen.T).astype(int)
        again += (seen @ ((block >= 0).sum(0) > 1)).astype(int)
    # b is a shadow of a when many spots drawn as b are drawn as a elsewhere, and the step darkens all of the colour
    root = np.arange(n)
    for b in np.argsort(level):
        lit = [a for a in range(n) if level[a] > level[b] + .08 and (centres[a] - centres[b]).min() > -.03 and both[a, b] > SHARED * max(again[b], 1) and both[a, b] > 10]
        if lit: root[b] = max(lit, key=lambda a: both[a, b])
    for _ in range(n): root = root[root]
    out = []
    for v, r, name in zip(views, rows, names):
        mask = original(v); known = name >= 0; own = np.log(np.maximum(bright(v["rgb"]), 2e-3)); called = settle(own, name, mask, centres); moved = own.copy()
        moved[known] += (centres[root] - centres)[name[known]]; edge = ~known & (called >= 0); moved[edge] = centres[root][called[edge]]
        lin = np.exp(moved); enc = np.where(lin <= .0031308, lin * 12.92, 1.055 * np.maximum(lin, 1e-9) ** (1 / 2.4) - .055); out.append(v | dict(rgb=np.where(mask[..., None], np.uint8(np.clip(np.rint(enc * 255), 0, 255)), v["rgb"])))
    value = lambda c: [int(round(float(q))) for q in np.clip(255 * (1.055 * np.exp(c) ** (1 / 2.4) - .055), 0, 255)]
    groups = [dict(colour=value(centres[a]), share=round(float(share[root == a].sum()), 3), shadows=[value(centres[b]) for b in np.flatnonzero(root == a) if b != a]) for a in np.flatnonzero(root == np.arange(n))]
    return out, dict(base=sorted(groups, key=lambda g: -g["share"]))
