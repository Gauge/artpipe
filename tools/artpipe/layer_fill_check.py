"""Advisory notes for a model's fill: facts from pixels, plus an optional SAM 3 look.

Notes only on the layer line: `problems` and `notes` report what the calling agent should look at without
refusing a fill or falling back to the CPU fill because of a number.

`measure` compares the filled area with two things already at hand: the layer's own visible part and the picture
that covered it.

- `copy`: share of the fill with the colour of the removed picture at the same place; `copy_match`: correlation of
  their fine structure. Both high: the removed subject was painted again.
- `new_colour`: share of the fill in colours the visible part does not have (CIELAB distance over NEW_DE).
- `detail`: strong edges in the fill over strong edges in the visible part. A sharp object in a blurred or plain
  backdrop scores high, a smooth fill near 0.
- `outline` (scenes): share of the outline of the filled area along which a line shows.
- `edge_step`: median colour step across the outline of the filled area; `edge_usual`: the same step a little
  further out, within the visible part. Much higher than usual: the removed subject's silhouette still shows.

`look` adds `found`: a head, face or person SAM 3 sees that lies inside the filled area. In a scene layer (facts with
`scene`) an animal counts too, so does any large thing that lies wholly in the filled area, and each found thing is judged by its own outline, however plain the rest is. `problems` turns the
facts into reasons with LIMITS. They were set on stored fills of six real pictures; what they catch and
miss is in docs/dev/blocks/layer_fill_check.md.
"""

from __future__ import annotations

NEW_DE = 15.0           # CIELAB distance at which a colour counts as absent from the visible part
COPY_DE = 8.0
LIMITS = {"copy": 0.3, "copy_match": 0.4, "new_colour": 0.25, "detail": 2.5, "edge_step": 4.0, "edge_ratio": 7.0}
FLAT_EDGE = 2.0         # edge strength of a plain visible part (paper, sky), so noise does not count as detail
PHRASES = ("human face", "head", "person")
SCENE_PHRASES = (*PHRASES, "animal")
THINGS = ("furniture", "object")   # scene layers: something new and large counts whatever it is
THING_SHARE = 0.06      # of the filled area
THING_SCORE = {"furniture": 0.6, "object": 0.15}   # SAM 3 scores the bare word "object" low (0.18 to 0.44) on right shapes
THING_INSIDE = 0.66     # share of a large thing in the filled area: a drawn cabinet may merge with what stood beside it
OUTLINE = 0.45          # share of the outline along which a line shows. Good backdrops measured 0 to 0.43, traced ones 0.48 to 0.86
OUTLINE_STEP = (5.0, 2.5)   # CIELAB step that shows, and how many times the step usual beside it
AROUND = 0.15           # share of the picture an edit model redrew around the hole. Good plates 0.02 to 0.03, a wall built over a view 0.27 to 0.42
KEPT = 0.008            # largest piece of the subject left standing, as a share of it. Good plates 0 to 0.004, a bad one 0.034
KEPT_MATCH = (0.6, 2.0)  # local correlation with the picture, and the least lightness contrast (CIELAB) that can show one
STANDS = 0.1            # share of the outline of a taken piece where the inside is nearer by STANDS_STEP of the depth range:
STANDS_STEP = 0.03      # bare ground 0.007, a boulder drawn in place of a boot 0.2, the boot itself 0.69
BUSY = 4.0              # times the feature points of a clean drawing of the same place. Clean ones differ by up to 1.7, added berries make 14
BUSY_FROM = 20          # fewer points than this are noise
PLAIN = 0.3             # a drawing with less detail than this may be a smear, so nothing is measured against it
FOUND_SCORE = 0.6
FOUND_INSIDE = 0.85     # share of the found thing inside the filled area
FOUND_DETAIL = 0.6      # a found shape with less detail than this is a smooth smear with a familiar outline
FOUND_OUTLINE = 20.0    # scene layers: median edge along the found shape. A smear measured 6, drawn figures 31 to 119
MIN_PIXELS = 64


import cv2
import numpy as np
from call_memory import SHARED_POOL, BoundedMemory, content_key, is_missing
from layer_own import to_lab as _lab

_CHECK_MEMORY = BoundedMemory(max_entries=64, pool=SHARED_POOL)


def _edges(light):

    soft = cv2.GaussianBlur(light, (0, 0), 1.5)
    return np.hypot(cv2.Sobel(soft, cv2.CV_32F, 1, 0), cv2.Sobel(soft, cv2.CV_32F, 0, 1))


def _inner(mask, px):
    from scipy import ndimage

    small = ndimage.binary_erosion(mask, iterations=px)
    return small if small.sum() >= 50 else mask


def _palette(lab):
    q = np.floor(lab / 6).astype(np.int64)
    if len(q) == 0:
        return np.empty((0, 3), dtype=np.float64)
    mn = q.min(axis=0)
    mx = q.max(axis=0)
    span0 = int(mx[0] - mn[0]) + 1
    span1 = int(mx[1] - mn[1]) + 1
    span2 = int(mx[2] - mn[2]) + 1
    s1 = span2
    s0 = span1 * span2
    total = span0 * s0
    if total <= 0 or total > (1 << 62):
        cells, counts = np.unique(q, axis=0, return_counts=True)
        keep = counts >= max(3, 0.0005 * len(lab))
        return (cells[keep if keep.any() else slice(None)] + 0.5) * 6
    code = (q[:, 0] - mn[0]) * s0 + (q[:, 1] - mn[1]) * s1 + (q[:, 2] - mn[2])
    if total <= 262_144:
        counts_all = np.bincount(code, minlength=total)
        sel_codes = np.flatnonzero(counts_all)
        counts = counts_all[sel_codes]
    else:
        sel_codes, counts = np.unique(code, return_counts=True)
    keep = counts >= max(3, 0.0005 * len(lab))
    if keep.any():
        sel_codes = sel_codes[keep]
    c0, rem = np.divmod(sel_codes, s0)
    c1, c2 = np.divmod(rem, s1)
    cells = np.column_stack((c0 + mn[0], c1 + mn[1], c2 + mn[2]))
    return (cells + 0.5) * 6


def _edge_step(lab, hole, own):
    """(step across the outline, usual step): median colour distances between averages on the two sides of the
    outline, and of a line 12 px further out in the visible part."""
    from scipy import ndimage

    gkey = content_key("edge_step_geom", hole, own)
    geom = _CHECK_MEMORY.get(gkey)
    if is_missing(geom):
        out, into = ndimage.distance_transform_edt(~hole), ndimage.distance_transform_edt(~own)
        near = own & (out > 3)                 # the cut's own mixed edge is not a step
        def prep(mask):
            m = mask.astype(np.float32)
            w = cv2.GaussianBlur(m, (0, 0), 5)
            return m, np.maximum(w, 1e-6)[..., None], w > 0.02
        p1a, p1b = prep(hole & (into > 3)), prep(near)
        l1 = (hole & (into <= 4)) & p1a[2] & p1b[2]
        p2a, p2b = prep(near & (out <= 12)), prep(near & (out > 12) & (out <= 24))
        l2 = (near & (out > 11) & (out <= 13)) & p2a[2] & p2b[2]
        geom = ((p1a[0], p1a[1], p1b[0], p1b[1], l1, int(l1.sum())),
                (p2a[0], p2a[1], p2b[0], p2b[1], l2, int(l2.sum())))
        _CHECK_MEMORY.put(gkey, geom)

    def step(ma, wa, mb, wb, line, n_line):
        if n_line < 20:
            return 0.0
        a = cv2.GaussianBlur(lab * ma[..., None], (0, 0), 5) / wa
        b = cv2.GaussianBlur(lab * mb[..., None], (0, 0), 5) / wb
        return float(np.median(np.linalg.norm(a[line] - b[line], axis=1)))

    return step(*geom[0]), step(*geom[1])


def measure(rgba, hole, source):
    """Facts for one filled layer: `rgba` (H, W, 4), `hole` its model-filled pixels, `source` the picture."""
    from scipy import ndimage
    from scipy.spatial import cKDTree

    key = content_key("measure", rgba, hole, source)
    cached = _CHECK_MEMORY.get(key)
    if not is_missing(cached):
        return cached
    alpha = rgba[..., 3] > 127
    skey = content_key("measure_src", source, hole, alpha)
    src_prep = _CHECK_MEMORY.get(skey)
    if is_missing(src_prep):
        n_hole = int(hole.sum())
        if n_hole < MIN_PIXELS:
            src_prep = (n_hole, None)
        else:
            own = alpha & ~ndimage.binary_dilation(hole, iterations=2)
            if own.sum() < MIN_PIXELS:
                own = alpha & ~hole
            if own.sum() < MIN_PIXELS:
                src_prep = (n_hole, None)
            else:
                seen = _lab(source)
                seen_1 = cv2.GaussianBlur(seen, (0, 0), 1)
                seen_fine = (seen[..., 0] - cv2.GaussianBlur(seen[..., 0], (0, 0), 12))[hole]
                src_prep = (n_hole, (own, _inner(own, 4), _inner(hole, 6), seen_1, seen_fine))
        _CHECK_MEMORY.put(skey, src_prep)
    n_hole, ready = src_prep
    if ready is None:
        out = {"pixels": n_hole}
        _CHECK_MEMORY.put(key, out)
        return out
    own, inner_own, inner_hole, seen_1, seen_fine = ready
    fill = _lab(rgba)
    soft = lambda x, s: cv2.GaussianBlur(x, (0, 0), s)  # noqa: E731
    fill_1 = soft(fill, 1)
    dist = cKDTree(_palette(fill_1[own])).query(soft(fill, 2)[hole])[0]
    same = np.linalg.norm(fill_1 - seen_1, axis=2)[hole] < COPY_DE
    fill_fine = (fill[..., 0] - soft(fill[..., 0], 12))[hole]
    match = float(np.corrcoef(fill_fine, seen_fine)[0, 1]) if min(fill_fine.std(), seen_fine.std()) > 0.05 else 0.0
    edges = _edges(fill[..., 0])
    base = max(float(np.percentile(edges[inner_own], 90)), FLAT_EDGE)
    step, usual = _edge_step(fill, hole, own)
    out = {"pixels": n_hole, "copy": round(float(same.mean()), 3), "copy_match": round(match, 3),
           "new_colour": round(float((dist > NEW_DE).mean()), 3),
           "detail": round(float(np.percentile(edges[inner_hole], 90)) / base, 2),
           "edge_step": round(step, 1), "edge_usual": round(usual, 1)}
    _CHECK_MEMORY.put(key, out)
    return out


def outline(rgb, cover):
    """Share of the outline of `cover` along which the picture shows a line or a step that is not usual beside it.
    Colours are averaged along pieces of the outline, so texture cancels and a faint but steady line stays."""
    import warnings

    from scipy import ndimage

    key = content_key("outline", rgb, cover)
    cached = _CHECK_MEMORY.get(key)
    if not is_missing(cached):
        return cached
    gkey = content_key("outline_geom", cover)
    geom = _CHECK_MEMORY.get(gkey)
    if is_missing(geom):
        k = max(cover.shape) / 1216
        piece, wide = max(16, round(48 * k)), max(1.0, 2 * k)      # px along the outline, and across per bin
        lines, count = np.zeros(cover.shape, np.int32), 0
        edge = np.zeros(cover.shape, bool)
        edge[1:-1, 1:-1] = True                                    # where the cover leaves the picture is no outline
        for c in cv2.findContours(cover.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]:
            x, y = c[:, 0, 0], c[:, 0, 1]
            if len(c) < piece:
                continue
            n = round(len(c) / piece)
            lines[y, x] = (count + 1 + np.arange(len(c)) * n // len(c)) * edge[y, x]
            count += n
        if not lines.any():
            geom = None
        else:
            dist = np.where(cover, 0.5 - ndimage.distance_transform_edt(cover), ndimage.distance_transform_edt(~cover) - 0.5)
            half = 24
            bins = np.floor(dist / wide).astype(np.int32) + half
            zone = (bins >= 0) & (bins < 2 * half)
            iy, ix = ndimage.distance_transform_edt(lines == 0, return_distances=False, return_indices=True)
            key_bin = (lines[iy[zone], ix[zone]] - 1) * 2 * half + bins[zone]
            size = np.bincount(key_bin, minlength=count * 2 * half)
            geom = (zone, key_bin, size, count, half)
        _CHECK_MEMORY.put(gkey, geom)
    if geom is None:
        _CHECK_MEMORY.put(key, 0.0)
        return 0.0
    zone, key_bin, size, count, half = geom
    lab = _lab(rgb)[zone]
    mean = np.stack([np.bincount(key_bin, lab[:, i], minlength=len(size)) for i in range(3)], 1) / np.maximum(size, 1)[:, None]
    mean[size < 8] = np.nan
    mean = mean.reshape(count, 2 * half, 3)
    step, at = np.linalg.norm(mean[:, 2:] - mean[:, :-2], axis=2), np.abs(np.arange(1, 2 * half - 1) - half + 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)            # a piece without enough pixels on one side
        here, beside = np.nanmax(step[:, at <= 3], axis=1), np.nanpercentile(step[:, at > 6], 80, axis=1)
    known = np.isfinite(here) & np.isfinite(beside)
    if not known.any():
        _CHECK_MEMORY.put(key, 0.0)
        return 0.0
    shows = (here > OUTLINE_STEP[0]) & (here > OUTLINE_STEP[1] * np.maximum(beside, 1.0))
    out = round(float(shows[known].mean()), 3)
    _CHECK_MEMORY.put(key, out)
    return out


def kept_pieces(rgb, source, subject):
    """(labels, inner): the pieces of the `subject` (bool, where the picture shows it) that the plate `rgb` still has in
    the same place. Its own colours may stand all around it (a berry among berries), so its pattern decides."""
    from scipy import ndimage

    side = max(subject.shape)
    sigma = max(2.0, side * 0.008)
    skey = content_key("kept_src", source, subject)
    prep = _CHECK_MEMORY.get(skey)
    if is_missing(prep):
        inner = ndimage.binary_erosion(subject, iterations=max(2, round(side * 0.012)))  # its edge mixes with the scene
        if inner.sum() < MIN_PIXELS:
            prep = (inner, None)
        else:
            b = _lab(source)[..., 0].astype(np.float32)
            mb = cv2.GaussianBlur(b, (0, 0), sigma)
            vb = cv2.GaussianBlur(b * b, (0, 0), sigma) - mb * mb
            prep = (inner, (b, mb, vb))
        _CHECK_MEMORY.put(skey, prep)
    inner, ready = prep
    if ready is None:
        return np.zeros(subject.shape, np.int32), inner
    b, mb, vb = ready
    soft = lambda x: cv2.GaussianBlur(x, (0, 0), sigma)  # noqa: E731
    a = _lab(rgb)[..., 0].astype(np.float32)
    ma = soft(a)
    va = soft(a * a) - ma * ma
    like, least = KEPT_MATCH
    alike = inner & (np.minimum(va, vb) > least ** 2) & (soft(a * b) - ma * mb > like * np.sqrt(np.maximum(va * vb, 1e-3)))
    return ndimage.label(ndimage.binary_opening(alike, iterations=max(1, round(side * 0.004))))[0], inner


def kept(rgb, source, subject):
    """The largest of the `kept_pieces`, as a share of the subject."""
    key = content_key("kept", rgb, source, subject)
    cached = _CHECK_MEMORY.get(key)
    if not is_missing(cached):
        return cached
    parts, inner = kept_pieces(rgb, source, subject)
    out = float(np.bincount(parts.ravel())[1:].max() / inner.sum()) if parts.any() else 0.0
    _CHECK_MEMORY.put(key, out)
    return out


def stands(depth, taken):
    """Share of the outline of `taken` (bool) along which its inside is nearer to the viewer than what lies beside it, by
    the `depth` map (0..1, larger is nearer) of the plate: something of that shape still stands there."""
    from scipy import ndimage

    key = content_key("stands", depth, taken)
    cached = _CHECK_MEMORY.get(key)
    if not is_missing(cached):
        return cached
    k = max(taken.shape) / 1216
    shape = ndimage.binary_opening(ndimage.binary_fill_holes(taken), iterations=max(1, round(8 * k)))
    if shape.sum() < MIN_PIXELS:
        _CHECK_MEMORY.put(key, 0.0)
        return 0.0
    into, out = ndimage.distance_transform_edt(shape), ndimage.distance_transform_edt(~shape)
    line, side = (into > 0) & (into < 2), []
    for d in (into, out):
        w = ((d > 4 * k) & (d < 16 * k)).astype(np.float32)
        share = cv2.GaussianBlur(w, (0, 0), 8 * k)
        side.append((cv2.GaussianBlur(depth.astype(np.float32) * w, (0, 0), 8 * k) / np.maximum(share, 1e-6), share > 0.02))
    line &= side[0][1] & side[1][1]
    val = round(float((side[0][0] - side[1][0] > STANDS_STEP)[line].mean()), 3) if line.any() else 0.0
    _CHECK_MEMORY.put(key, val)
    return val


def points(rgb, subject):
    """How many feature points `rgb` has where the subject was: corners, spots and marks, few on a plain wall or table."""
    from scipy import ndimage

    key = content_key("points", rgb, subject)
    cached = _CHECK_MEMORY.get(key)
    if not is_missing(cached):
        return cached
    inner = ndimage.binary_erosion(subject, iterations=max(2, round(max(subject.shape) * 0.012)))
    grey = cv2.cvtColor(np.ascontiguousarray(rgb[..., :3]), cv2.COLOR_RGB2GRAY)
    val = len(cv2.SIFT_create(contrastThreshold=0.02).detect(grey, inner.astype(np.uint8) * 255))
    _CHECK_MEMORY.put(key, val)
    return val


def compare(rows):
    """Drawings of one place by one edit model against each other: one far busier than a clean one added something."""
    clean = [r["points"] for r in rows if not problems(r) and r.get("detail", 0) >= PLAIN]
    for r in rows:
        if clean:
            r["busy"] = round(r["points"] / max(min(clean), BUSY_FROM), 1)


def scene_facts(rgba, hole, source, traced=True):
    """`measure` for a scene layer or a whole backdrop, with the outline of the filled area. `traced` False leaves the
    outline out: a piece behind other scene layers ends where they end."""
    return {**measure(rgba, hole, source), **({"outline": outline(rgba, hole)} if traced else {}), "scene": True}


def problems(facts):
    """Advisory flags from `measure` facts (and `found`) for the calling agent to inspect; never refuses a fill."""
    out = []
    if facts.get("copy", 0) >= LIMITS["copy"] and facts.get("copy_match", 0) >= LIMITS["copy_match"]:
        out.append("copy_of_removed")
    if facts.get("new_colour", 0) > LIMITS["new_colour"]:
        out.append("new_colours")
    if facts.get("detail", 0) > LIMITS["detail"]:
        out.append("new_object_detail")
    step = facts.get("edge_step", 0)
    if step > LIMITS["edge_step"] and step > LIMITS["edge_ratio"] * max(facts["edge_usual"], 1.0):
        out.append("silhouette")
    if facts.get("outline", 0) > OUTLINE:
        out.append("outline")
    if facts.get("around", 0) > AROUND:
        out.append("changed_surroundings")
    if facts.get("kept", 0) > KEPT:
        out.append("kept_subject")
    if facts.get("stands", 0) > STANDS:
        out.append("kept_shape")
    if facts.get("busy", 0) > BUSY:
        out.append("added_things")
    out += [f"found_{f['name'].replace(' ', '_')}" for f in facts.get("found") or []]
    return out


def found_in(masks, scores, hole, detail):
    """The `found` rows of one fill from SAM 3 masks {phrase: bool mask} and scores."""
    rows = []
    for name, mask in masks.items():
        area = int(mask.sum())
        inside = float((mask & hole).sum()) / area if area else 0.0
        if area >= MIN_PIXELS and scores.get(name, 0) >= FOUND_SCORE and inside >= FOUND_INSIDE and detail >= FOUND_DETAIL:
            rows.append({"name": name, "score": round(float(scores[name]), 2),
                         "share": round(float((mask & hole).sum()) / float(hole.sum()), 3)})
    return rows


def scene_found_in(masks, scores, hole, rgb):
    """Like `found_in` for a scene layer: each connected shape on its own (a bird elsewhere hides nothing), and by the
    sharpness of its own outline: three small figures barely raise the detail of a whole plate."""
    from scipy import ndimage

    edges, rows = ndimage.maximum_filter(_edges(_lab(rgb)[..., 0]), 5), []
    for name, mask in masks.items():
        if scores.get(name, 0) < THING_SCORE.get(name, FOUND_SCORE):
            continue
        shapes, count = ndimage.label(mask)
        kept = np.zeros(mask.shape, bool)
        for k in range(1, count + 1):
            one = shapes == k
            inside = THING_INSIDE if name in THINGS else FOUND_INSIDE
            if one.sum() < MIN_PIXELS or (one & hole).sum() < inside * one.sum():
                continue
            line = ndimage.binary_dilation(one) & ~ndimage.binary_erosion(one)
            large = name not in THINGS or (one & hole).sum() >= THING_SHARE * hole.sum()
            if large and np.median(edges[line]) >= FOUND_OUTLINE:
                kept |= one
        if kept.any():
            rows.append({"name": name, "score": round(float(scores[name]), 2),
                         "share": round(float((kept & hole).sum()) / float(hole.sum()), 3)})
    return rows


def crop_view(rgba, hole, margin=0.25):
    """The layer over grey, cut to the filled area plus a margin (what SAM 3 sees), and the slices used."""

    ys, xs = np.nonzero(hole)
    m = int(margin * max(np.ptp(ys), np.ptp(xs))) + 8
    cut = np.s_[max(0, ys.min() - m):ys.max() + m, max(0, xs.min() - m):xs.max() + m]
    a = rgba[cut][..., 3:] / 255.0
    return np.rint(rgba[cut][..., :3] * a + 128 * (1 - a)).astype(np.uint8), cut


def look(fills, workdir, *, priority=1):
    """SAM 3 over several fills in one model load. `fills`: {key: (rgba, hole, facts)}; adds `found` to each facts."""
    from pathlib import Path
    from PIL import Image
    import segment

    jobs, cuts, views = {}, {}, {}
    for i, (key, (rgba, hole, facts)) in enumerate(fills.items()):
        scene = facts.get("scene")
        if facts.get("pixels", 0) < MIN_PIXELS or not scene and facts.get("detail", 0) < FOUND_DETAIL:
            continue                                    # an object layer too smooth to hold anything
        view, cuts[key] = crop_view(rgba, hole)
        folder = Path(workdir) / f"{i:03d}"
        folder.mkdir(parents=True, exist_ok=True)
        Image.fromarray(view).save(folder / "fill.png")
        views[key] = view
        jobs[key] = (folder / "fill.png", {p: [p] for p in ((*SCENE_PHRASES, *THINGS) if scene else PHRASES)}, folder)
    if not jobs:
        return
    scores = {}
    masks = segment.segment_phrase_map({k: v[:2] for k, v in jobs.items()}, lambda k: jobs[k][2], scores=scores,
                                       priority=priority)
    for key, cut in cuts.items():
        _, hole, facts = fills[key]
        seen = masks.get(key, {}), scores.get(key, {}), hole[cut]
        facts["found"] = scene_found_in(*seen, views[key]) if facts.get("scene") else found_in(*seen, facts["detail"])
