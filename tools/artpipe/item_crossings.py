"""Say at each place where two parts meet which one is in front, from what is seen there.

The sources are asked in the order of their record on 210 known crossings and
on two real figures. An interrupted surface: 149 right, none wrong. The outline
that runs straight on: 206 right, none wrong, on a coat figure 16 of 17. The depth map:
175 right, 32 wrong on thin flat strands, 21 of 25 on the coat figure. A mark between
two ends of a strand: 195 right, none wrong. The `under` links: 120 right, 90 wrong."""
import hashlib
from pathlib import Path
import tempfile

import cv2 as cv
import numpy as np

SIZE = 360          # longest side of the grid on which marks are followed
STEP = .02          # smallest difference in the depth map that counts, of its whole range
CLEAR = .05         # from here on it is more than the relief of one part
PATCH = 14/518      # the model sees patches of 14 pixels on a shorter side of 518


def across(part, peer, *, limit=2.5, angles=12):
    """Where the peer fills a short gap between two ends of the part: there it lies across it."""
    ys_p = np.flatnonzero(part.any(axis=1))
    ys_q = np.flatnonzero(peer.any(axis=1))
    if not ys_p.size or not ys_q.size:
        return np.zeros_like(part)
    y = int(min(ys_p[0], ys_q[0]))
    y1 = int(max(ys_p[-1], ys_q[-1])) + 1
    xs_p = np.flatnonzero(part[ys_p[0] : ys_p[-1] + 1].any(axis=0))
    xs_q = np.flatnonzero(peer[ys_q[0] : ys_q[-1] + 1].any(axis=0))
    x = int(min(xs_p[0], xs_q[0]))
    x1 = int(max(xs_p[-1], xs_q[-1])) + 1
    w, h = x1 - x, y1 - y
    scale = min(1., SIZE/max(w, h, 1))
    size = max(1, round(w*scale)), max(1, round(h*scale))
    part_c = part[y:y1, x:x1]
    peer_c = peer[y:y1, x:x1]
    own = cv.resize(part_c.astype(np.uint8), size, interpolation=cv.INTER_NEAREST)
    other = cv.resize((peer_c & ~part_c).astype(np.uint8), size, interpolation=cv.INTER_NEAREST)
    if not own.any() or not other.any():
        return np.zeros_like(part)
    reach = 2*limit*cv.distanceTransform(np.pad(other, 1), cv.DIST_L2, 5).max()+3
    side = int(np.hypot(*size))+4
    idx_dtype = np.int16 if side < 32000 else np.int32
    at = np.arange(side, dtype=idx_dtype)
    found = np.zeros_like(own)
    for angle in np.arange(angles)*180./angles:
        turn = cv.getRotationMatrix2D((size[0]/2, size[1]/2), angle, 1.)
        turn[:, 2] += side/2-np.array(size)/2
        a = cv.warpAffine(own, turn, (side, side), flags=cv.INTER_NEAREST) > 0
        b = cv.warpAffine(other, turn, (side, side), flags=cv.INTER_NEAREST) > 0
        active = np.flatnonzero(a.any(axis=1) & b.any(axis=1))
        if not active.size:
            continue
        ar, br = a[active], b[active]
        left = np.maximum.accumulate(np.where(ar, at, idx_dtype(-1)), axis=1)
        right = np.minimum.accumulate(np.where(ar, at, idx_dtype(side))[:, ::-1], axis=1)[:, ::-1]
        length = right - left - 1
        filled = np.empty((len(active), side + 1), dtype=idx_dtype)
        filled[:, 0] = 0
        np.cumsum(br, axis=1, dtype=idx_dtype, out=filled[:, 1:])
        got = np.take_along_axis(filled, right, 1) - np.take_along_axis(filled, left + 1, 1)
        inside_r = ~ar & (left >= 0) & (right < side) & (length <= reach) & (got >= .8*length)
        if not inside_r.any():
            continue
        inside = np.zeros((side, side), dtype=np.uint8)
        inside[active] = inside_r
        found |= cv.warpAffine(inside, cv.invertAffineTransform(turn), size, flags=cv.INTER_NEAREST)
    result = np.zeros_like(part)
    if not found.any():
        return result
    res_c = (cv.resize(found, (w, h), interpolation=cv.INTER_NEAREST) > 0) & peer_c & ~part_c
    if res_c.any():        # turning the mask drops single pixels between two that it keeps
        whole = (res_c | part_c).astype(np.uint8)
        for shape in ((1, 3), (3, 1)):
            closed = cv.morphologyEx(whole, cv.MORPH_CLOSE, np.ones(shape, np.uint8)) > 0
            dil = cv.dilate(res_c.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            res_c |= closed & peer_c & ~part_c & dil
    result[y:y1, x:x1] = res_c
    return result


def bends(part, peer, reach=9):
    """How sharply the outline of the part turns where it starts to run along the peer.

    The outline of the part in front runs straight on there. That of the part
    behind ends at it and has to turn. Rows of (x, y, degrees)."""
    near = cv.dilate(peer.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    lines, _ = cv.findContours(part.astype(np.uint8), cv.RETR_LIST, cv.CHAIN_APPROX_NONE)
    found = []
    for line in lines:
        points = line[:, 0].astype(float)
        count = len(points)
        if count < 4*reach:
            continue
        touch = near[line[:, 0, 1], line[:, 0, 0]].astype(np.uint8)
        # Close one-pixel breaks in the contact, so that a ragged mark has no extra ends.
        wrapped = np.r_[touch[-6:], touch, touch[:6]][None]
        touch = cv.morphologyEx(cv.morphologyEx(wrapped, cv.MORPH_CLOSE, np.ones((1, 5), np.uint8)),
                                cv.MORPH_OPEN, np.ones((1, 5), np.uint8))[0, 6:-6] > 0
        smooth = sum(np.roll(points, k, 0) for k in (-2, -1, 0, 1, 2))/5
        for at in np.flatnonzero(touch != np.roll(touch, 1)):
            before = smooth[(at-2) % count]-smooth[(at-2-reach) % count]
            after = smooth[(at+2+reach) % count]-smooth[(at+2) % count]
            size = np.linalg.norm(before)*np.linalg.norm(after)
            if size > 0:
                x, y = points[at]
                found.append((x, y, np.degrees(np.arccos(np.clip(before @ after/size, -1, 1)))))
    return np.array(found).reshape(-1, 3)


def turn_at(turns, zone):
    """The median turn of an outline (rows of `bends`) at this place, None when it does not start or end here."""
    if not len(turns):
        return None
    inside = zone[turns[:, 1].astype(int), turns[:, 0].astype(int)]
    return float(np.median(turns[inside, 2])) if inside.any() else None


def shared_paint(rgb, part, peer):
    """Give pixels both marks claim to the one whose own colour they carry."""
    both = part & peer
    a, b = part & ~both, peer & ~both
    if not both.any() or min(a.sum(), b.sum()) < 6:
        return a, b
    first, second = (np.median(rgb[m], axis=0) for m in (a, b))
    noise = max(np.median(np.linalg.norm(rgb[m]-c, axis=1)) for m, c in ((a, first), (b, second)))
    if np.linalg.norm(first-second) < max(8., 4*noise):     # no further apart than each varies in itself
        return a, b
    near = np.linalg.norm(rgb[both]-first, axis=1)-np.linalg.norm(rgb[both]-second, axis=1)
    a[both], b[both] = near < 0, near > 0
    return a, b


def places(part, peer):
    """Separate stretches along which the two marks meet or overlap."""
    ring = np.ones((3, 3), np.uint8)
    meet = (cv.dilate(part.astype(np.uint8), ring, iterations=2) &
            cv.dilate(peer.astype(np.uint8), ring, iterations=2))
    if not meet.any():
        return
    count, groups, stats, _ = cv.connectedComponentsWithStats(cv.dilate(meet, ring, iterations=3))
    for index in range(1, count):
        x, y, w, h, size = map(int, stats[index])
        if size >= 120:
            yield (x, y, w, h), groups == index


def thick(piece, zone):
    """Widest part of the piece at this place."""
    x, y, w, h = cv.boundingRect(zone.astype(np.uint8))
    near = np.s_[max(0, y-h):y+2*h, max(0, x-w):x+2*w]
    inside = cv.distanceTransform(np.pad(piece[near].astype(np.uint8), 1), cv.DIST_L2, 5)[1:-1, 1:-1]
    return 2*float(inside.max(initial=0))


def nearer(depth, part, peer, zone):
    """How far the peer stands before the part beside this place, of the range of the map."""
    beside = cv.dilate(zone.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    a, b = depth[beside & part & ~peer], depth[beside & peer & ~part]
    return float(np.median(b)-np.median(a)) if min(len(a), len(b)) >= 12 else 0.


def one_piece(depth, broken, front, zone):
    """Whether the map shows both seen ends of the broken part at one depth, behind the part between them.

    Two separate pieces can lie in one line on both sides of a rail. The picture alone cannot tell them from one."""
    wide = cv.dilate(zone.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
    count, groups, stats, _ = cv.connectedComponentsWithStats((broken & ~front & wide).astype(np.uint8))
    ends = [float(np.median(depth[groups == i])) for i in range(1, count) if stats[i, cv.CC_STAT_AREA] >= 24]
    between = depth[front & zone]
    return (len(ends) >= 2 and len(between) >= 12 and max(ends)-min(ends) <= STEP
            and float(np.median(between))-max(ends) > STEP)


def compare(rgb, name, part, other, peer, *, split=None, reverse=None, depth=None, under=None):
    """One row for each place where the pair meets. `split` and `reverse` come from
    occlusion_split, `depth` is a function that gives the map of this view."""
    a, b = shared_paint(rgb, part, peer)
    over, below = across(a, b), across(b, a)
    turns = bends(a, b), bends(b, a)
    rows = []
    for (x, y, w, h), zone in places(part, peer):
        said = {}
        gaps = [int((s["hidden"] & zone).sum()) if s is not None and s["status"] == "confirmed" else 0
                for s in (split, reverse)]
        if max(gaps) >= 4 and max(gaps) > 2*min(gaps):
            said["interruption"] = other if gaps[0] > gaps[1] else name
        lies = int((over & zone).sum()), int((below & zone).sum())
        if max(lies) >= 12 and max(lies) > 2*min(lies):
            front, broken = (other, a) if lies[0] > lies[1] else (name, b)
            # A strand seen on both sides of a piece runs on under it. Two wide
            # parts can stand apart, like an open coat with the shirt between.
            # So a broad gap needs the list to agree.
            narrow = 2*PATCH*min(part.shape)
            gap = joined(over if front == other else below, zone)
            if thick(broken, zone) <= narrow and (thick(gap, gap) <= narrow or under == front):
                said["marks"] = front
            elif under == front and thick(gap, gap) > narrow:
                said["wide marks"] = front
        turn = [turn_at(t, zone) for t in turns]
        if None not in turn and abs(turn[0]-turn[1]) >= 25 and min(turn) <= 40:
            said["outline"] = other if turn[0] > turn[1] else name
        chart = depth() if depth is not None else None
        if chart is not None:
            step = nearer(chart, a, b, zone)
            if abs(step) > STEP:
                clear = abs(step) > CLEAR and min(thick(a, zone), thick(b, zone)) > 2*PATCH*min(part.shape)
                said["depth" if clear else "faint depth"] = other if step > 0 else name
        if under in (name, other):
            said["under"] = under
        proof = []
        if front := said.get("interruption"):
            broken, cover = (a, b) if front == other else (b, a)
            proof = [s for s, holds in (("depth", chart is not None and one_piece(chart, broken, cover, zone)),
                                        ("under", under == front)) if holds]
        if said.get("interruption") == other and not proof and not contradicted(said):
            assumed = {"assumed_pixels": gaps[0]}
        else:
            assumed = {}
        rows.append(dict(peer=other, xywh=[x, y, w, h], said=said, **settle(said, proof),
                         **({"one_piece_by": proof} if "interruption" in said else {}), **assumed,
                         _zone=zone, _own=part & peer & a, _lost=part & peer & b,
                         _under=joined(over, zone), _peer=peer))
    return rows


def joined(spans, zone):
    """The whole of each span that begins at this place."""
    _, groups = cv.connectedComponents(spans.astype(np.uint8))
    touched = np.unique(groups[zone & spans])
    return np.isin(groups, touched[touched > 0])


RANK = ("interruption", "outline", "depth", "marks", "wide marks", "other views", "faint depth", "under")
FIRM = RANK[:5]


def contradicted(said):
    return "interruption" in said and said.get("outline") not in (None, said["interruption"])


def settle(said, proof=()):
    """The best source speaks. It is sure when a second one agrees.

    An interruption also claims that both seen ends are one piece. Without `proof` of that it is a guess."""
    source = next((s for s in RANK if s in said), None)
    if source is None:
        return dict(front=None, sure="unknown", by="nothing")
    front = said[source]
    agree = [s for s, f in said.items() if s != source and s != "under" and f == front]
    against = [s for s, f in said.items() if s in FIRM and f != front]
    level = ("guess" if source == "interruption" and (contradicted(said) or not proof) or source in ("faint depth", "under") or source == "depth" and against else
             "sure" if source == "interruption" or source == "outline" and agree and not against else "likely")
    return dict(front=front, sure=level, by=source)


def linked(row, other):
    """Which of the two the figure's list puts outside."""
    name = row["id"]
    if other in (row.get("under") or ()):
        return name
    if other in (row.get("_near") or ()):
        return other
    order = row.get("_layers") or []
    if name in order and other in order:
        return name if order.index(name) < order.index(other) else other
    return None


def runs_on(span, part, longest=4.):
    """The stretches of a covered span that two seen ends of the part can carry.

    A stretch much longer than its ends are wide joins two scraps, not one piece."""
    count, groups, stats, _ = cv.connectedComponentsWithStats(span.astype(np.uint8))
    ring = np.ones((3, 3), np.uint8)
    kept = np.zeros_like(span)
    for index in range(1, count):
        x, y, w, h, size = map(int, stats[index])
        near = np.s_[max(0, y-2):y+h+2, max(0, x-2):x+w+2]
        one = groups[near] == index
        width = (cv.dilate(one.astype(np.uint8), ring) & part[near].astype(np.uint8)).sum()/2
        if size <= longest*width**2:
            kept[near] |= one
    return kept


def apply(sheet, rows):
    """Let the evidence, not the list, say which pixels are seen and which are covered."""
    visible, covered = sheet["visible"], sheet["covered"]
    counts = dict(returned_pixels=0, yielded_pixels=0, order_hidden_pixels=0)
    for row in rows:
        zone = row["_zone"]
        # An unproven interruption is followed as the best reading there is, and `words` says so.
        reading = row["sure"] != "guess" or row["by"] == "interruption" and not contradicted(row["said"])
        if row["front"] == row["peer"]:
            if reading:
                gone = row["_lost"] & zone & visible
                visible &= ~gone
                counts["yielded_pixels"] += int(gone.sum())
            # The contour gives the order but not where the part runs on. Two seen ends do.
            if reading and row["by"] in FIRM and any(row["said"].get(s) == row["peer"] for s in ("interruption", "marks", "wide marks")):
                under = runs_on(row["_under"] & ~visible, visible)
                kept = under & sheet["opening"]
                if kept.sum() >= 80:
                    row["not_completed"] = [int(v) for v in cv.boundingRect(kept.astype(np.uint8))]
                under &= ~sheet["opening"]
                counts["order_hidden_pixels"] += int((under & ~covered).sum())
                covered |= under
                if row["said"].get("interruption") != row["peer"]:      # that one has a measured shape of its own
                    sheet["spans"] = sheet.get("spans", np.zeros_like(visible)) | under
        elif row["front"] and reading:
            back = row["_own"] & zone & covered & sheet["labelled"] & ~visible
            visible |= back
            covered &= ~back
            counts["returned_pixels"] += int(back.sum())
    return counts


def public(rows):
    return [{k: v for k, v in row.items() if not k.startswith("_")} for row in rows]


def join_views(views):
    """What every other view shows of a pair settles a place that this view leaves open."""
    known = {}
    for angle, rows in views.items():
        for row in rows:
            if row["by"] in FIRM and row["sure"] in ("sure", "likely"):
                known.setdefault(row["peer"], {}).setdefault(angle, set()).add(row["front"])
    for angle, rows in views.items():
        for row in rows:
            if row["by"] in FIRM:
                continue
            seen = set().union(*(fronts for view, fronts in known.get(row["peer"], {}).items() if view != angle))
            if len(seen) == 1:
                row["said"]["other views"] = seen.pop()
                row.update(settle(row["said"], row.get("one_piece_by", ())))


class Depth:
    """The small depth map of each dressed view, made at the first question and kept for all layers."""

    def __init__(self, folder, sheets):
        self.store, self.sheets, self.found, self.fault = folder.parent/"_work/depth", sheets, None, None

    def view(self, angle):
        if self.found is None:
            self.found = {}
            try:
                self.read()
            except (OSError, ValueError, RuntimeError, ImportError) as exc:
                self.fault = str(exc).strip().splitlines()[-1] if str(exc).strip() else type(exc).__name__
        return self.found.get(angle)

    def read(self):
        from PIL import Image

        files = {a: self.store/f"{a}-{hashlib.sha256(p.read_bytes()).hexdigest()[:16]}.png" for a, p in self.sheets.items()}
        missing = {}
        for angle, file in files.items():
            with Image.open(self.sheets[angle]) as sheet:
                shape = sheet.size[::-1]
            stored = cv.imread(str(file), cv.IMREAD_UNCHANGED) if file.is_file() else None
            if stored is not None and stored.dtype == np.uint16 and stored.shape == shape:
                self.found[angle] = stored.astype(np.float32)/65535.
            else:
                missing[angle] = shape
        if missing:
            import layer_depth

            self.store.mkdir(parents=True, exist_ok=True)
            charts = layer_depth.estimate([self.sheets[a] for a in missing], device="cpu")
            if len(charts) != len(missing):
                raise ValueError("Depth model did not return a map for every view")
            for (angle, shape), chart in zip(missing.items(), charts):
                if chart.shape != shape or not np.isfinite(chart).all():
                    raise ValueError(f"Invalid depth map for view {angle}")
                stored = np.rint(np.clip(chart, 0, 1)*65535).astype(np.uint16)
                self.found[angle] = stored.astype(np.float32)/65535.
                ok, png = cv.imencode(".png", stored)
                if not ok:
                    raise ValueError(f"Cannot encode depth map for view {angle}")
                with tempfile.NamedTemporaryFile(dir=self.store, delete=False) as draft:
                    draft_path = Path(draft.name)
                    try:
                        draft.write(png.tobytes())
                        draft.flush()
                        draft_path.replace(files[angle])
                    finally:
                        draft_path.unlink(missing_ok=True)


def words(angle, rows):
    """What an agent has to look at: places whose order rests on a guess."""
    gaps = [f"View {angle}: {r['peer']} covers a part of this layer at {r['not_completed']}. That part is not completed."
            for r in rows if r.get("not_completed")]
    gaps += [f"View {angle}: nothing but the picture says that this layer is one piece on both sides of {r['peer']} at {r['xywh']}. "
             f"The {r['assumed_pixels']} covered pixels between them are a guess. Two separate pieces would look the same."
             for r in rows if r.get("assumed_pixels")]
    open_ = [r for r in rows if r["sure"] in ("guess", "unknown") and not r.get("assumed_pixels")]
    if not open_:
        return gaps
    said = "; ".join(f"{r['front'] or 'nobody'} before {r['peer'] if r['front'] != r['peer'] else 'this'} at {r['xywh']} by {r['by']}" for r in open_[:4])
    return gaps+[f"View {angle}: which part is in front is a guess at {len(open_)} of {len(rows)} places. {said}."]
