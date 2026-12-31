"""Frames that do not belong in a clip, judged by their neighbours and by the clip's own motion.

A fixed limit in pixels measures how fast a figure moves. A fault is a frame that leaves the path from the frame before to the
frame after it, a frame shown twice, a step left out, or a change that swings to and fro every frame.
"""

from statistics import median

import cv2
import numpy as np

SAME = .004   # mean difference of two copies of one frame after a lossy save
WIDE = 5      # pixels, room for the motion between two frames


def _look(frame):
    """Numbers of one frame: light, colour, sharpness, opacity."""
    rgba, seen = frame.rgba.astype(np.float32) / 255, frame.rgba[:, :, 3] > 8
    if not frame.area:
        return None
    alpha = rgba[:, :, 3][seen]
    color = rgba[:, :, :3][seen].sum(axis=0) / max(alpha.sum(), 1e-6)
    light = float(color @ (.3, .59, .11))
    inside = cv2.erode(frame.mask.astype("uint8"), np.ones((3, 3), "uint8")) > 0
    detail = np.abs(cv2.Laplacian(frame.gray, cv2.CV_32F))[inside]
    return {"light": light, "color": color - light, "opacity": float(alpha.mean()),
            "sharp": float(detail.mean() / alpha.mean()) if len(detail) > 100 else None}


def _trios(n, loop):
    return [((i - 1) % n, i, (i + 1) % n) for i in range(n) if loop or 0 < i < n - 1] if n > 3 else []


def _spikes(gap, trios, floor, ratio=1.5):
    """Frames far from both neighbours, while the neighbours are close to each other and the rest of the clip is calmer."""
    rows = [(min(gap(a, b), gap(b, c)), gap(a, c), b) for a, b, c in trios]
    found = []
    for near, across, b in rows:
        rest = [other for other, _, k in rows if abs(k - b) > 1]
        if near > floor and near > ratio * across and near > 2 * median(rest or [0.]) and near > 1.35 * max(sorted(rest)[:-1] or [0.]):
            found.append((b, near))
    return found


def _overlap(a, b):
    union = np.count_nonzero(a.mask | b.mask)
    return 1 - np.count_nonzero(a.mask & b.mask) / union if union else 0.


def _swings(values, floor, loop=False):
    """A value that goes up and down again from frame to frame. Returns (size, worst_frame) or None."""
    seq = [*values, values[0]] if loop and len(values) >= 2 else list(values)
    steps = np.diff(seq)
    if len(steps) < 3:
        return None
    turned = steps[:-1] * steps[1:] < 0
    size = float(np.median(np.abs(steps)))
    if turned.mean() >= .8 and size > floor:
        med = float(np.median(values))
        worst = int(np.argmax(np.abs(np.asarray(values, float) - med)))
        return size, worst
    return None


def _box_from_mask(mask):
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def _emit(issue, code, frame, value, limit, place=None):
    if place is not None:
        try:
            issue(code, frame, value, limit, place=place)
            return
        except TypeError:
            pass
    issue(code, frame, value, limit)


def _patches(frames, trios):
    """Pixels missing where both neighbours are solid, and specks where neither has anything near."""
    core, near = np.ones((WIDE, WIDE), "uint8"), np.ones((4 * WIDE + 1, 4 * WIDE + 1), "uint8")
    solid = [cv2.erode(f.mask.astype("uint8"), core) for f in frames]
    wide = [cv2.dilate((f.rgba[:, :, 3] > 8).astype("uint8"), near) for f in frames]
    holes, specks = [], []
    for a, b, c in trios:
        gone = cv2.morphologyEx(((solid[a] & solid[c]) > frames[b].mask).astype("uint8"), cv2.MORPH_OPEN, np.ones((3, 3), "uint8"))
        _, _, stats, _ = cv2.connectedComponentsWithStats(gone)
        if len(stats) > 1:
            best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            x, y, w, h, area = stats[best]
            holes.append((int(area), b, [int(x), int(y), int(x + w), int(y + h)]))
        else:
            holes.append((0, b, None))
        _, _, stats, _ = cv2.connectedComponentsWithStats((frames[b].mask & ((wide[a] | wide[c]) == 0)).astype("uint8"))
        if len(stats) > 1:
            best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            x, y, w, h, area = stats[best]
            specks.append((int(area), b, [int(x), int(y), int(x + w), int(y + h)]))
        else:
            specks.append((0, b, None))
    return holes, specks


def _alone(rows, floor):
    """The one frame that has much of something the other frames lack."""
    top = max(rows, key=lambda r: r[0], default=(0, 0, None))
    rest = [r[0] for r in rows if abs(r[1] - top[1]) > 1]
    if top[0] >= floor and top[0] > 4 * max(rest, default=0):
        return [(top[1], top[0], top[2])]
    return []


def blinks(areas):
    """Empty frames between visible ones. An effect may begin late or end early."""
    seen = [i for i, area in enumerate(areas) if area]
    return [i for i, area in enumerate(areas) if not area and (not seen or seen[0] < i < seen[-1])]


def backdrop(frames):
    """A figure whose background was left in: almost every border pixel is opaque and has one colour. A scene or texture is no fault."""
    border_opaque = []
    for f in frames[::max(1, len(frames) // 4)]:
        rim_m = np.concatenate([f.mask[0], f.mask[-1], f.mask[:, 0], f.mask[:, -1]])
        border_opaque.append(float(rim_m.mean()))
    if not border_opaque or min(border_opaque) < 0.98:
        return False
    rim = np.concatenate([part.reshape(-1, 4) for f in frames[::max(1, len(frames) // 4)]
                          for part in (f.rgba[0], f.rgba[-1], f.rgba[:, 0], f.rgba[:, -1])]).astype(float)
    return bool(np.mean(np.abs(rim - np.median(rim, axis=0)).max(axis=1) < 16) > .9)


def _trapped_hole(frame):
    """Detect unremoved flat background trapped strictly inside an opaque cutout silhouette.
    Returns an area, box and finding code, or None."""
    mask = frame.mask
    if not frame.area or mask.all() or min(mask.shape) < 16:
        return None
    solid = frame.rgba[:, :, 3] >= 240
    interior = cv2.erode(solid.astype("uint8"), np.ones((5, 5), "uint8")) > 0
    if not interior.any():
        return None
    rim_band = mask & ~(cv2.erode(mask.astype("uint8"), np.ones((5, 5), "uint8")) > 0)
    rgb = frame.rgba[:, :, :3].astype(np.float32)
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    min_area = max(16, int(0.002 * frame.area))

    def _check_candidates(cand, *, max_std, rim_max_share, surround_delta, surround_share, min_px):
        if int(cand.sum()) < min_px:
            return None
        n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(cand.astype("uint8"))
        best = None
        for k in range(1, n_cc):
            area = int(stats[k, cv2.CC_STAT_AREA])
            if area < min_px:
                continue
            comp = labels == k
            pix = rgb[comp]
            if float(pix.std(axis=0).max()) > max_std:
                continue
            col = np.median(pix, axis=0)
            # Surround ring inside the opaque silhouette around this pocket.
            ring = (cv2.dilate(comp.astype("uint8"), np.ones((5, 5), "uint8")) > 0) & ~comp & mask
            if not ring.any():
                continue
            diff = np.linalg.norm(rgb[ring] - col, axis=1)
            if float((diff >= surround_delta).mean()) < surround_share:
                continue
            # Reject colours that also appear on the outer silhouette rim (normal clothing/hair).
            if rim_band.any():
                rim_match = np.abs(rgb[rim_band] - col).max(axis=1) <= 18.0
                if float(rim_match.mean()) > rim_max_share:
                    continue
            if best is None or area > best[0]:
                x, y, w, h, _ = stats[k]
                best = (area, [int(x), int(y), int(x + w), int(y + h)])
        return best

    # 1. Exact match to a known straight-RGBA outer backdrop colour.
    outer_bg = getattr(frame, "outer_bg", None)
    if outer_bg is not None:
        bg = np.asarray(outer_bg, dtype=np.float32)
        near_bg = interior & (np.abs(rgb - bg).max(axis=2) <= 18.0)
        hit = _check_candidates(near_bg, max_std=6.0, rim_max_share=0.15,
                                surround_delta=35.0, surround_share=0.75, min_px=min_area)
        if hit is not None:
            return (*hit, "background_in_hole")

    # 2. Pure chroma-key green or magenta pocket trapped strictly inside the figure.
    chroma_green = interior & ((g - np.maximum(r, b)) >= 60.0) & (g >= 140.0)
    chroma_mag = interior & ((np.minimum(r, b) - g) >= 60.0) & (r >= 160.0) & (b >= 160.0)
    for cand in (chroma_green, chroma_mag):
        hit = _check_candidates(cand, max_std=5.0, rim_max_share=0.05,
                                surround_delta=60.0, surround_share=0.75, min_px=min_area)
        if hit is not None:
            return (*hit, "background_in_hole")

    # 3. Isolated flat white/paper pocket trapped strictly inside a multi-tone darker silhouette.
    flat_white = interior & (np.minimum(np.minimum(r, g), b) >= 242.0) & ((np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)) <= 10.0)
    fg_other = mask & ~flat_white
    if fg_other.any() and float(rgb[fg_other].std(axis=0).max()) > 8.0:
        hit = _check_candidates(flat_white, max_std=3.0, rim_max_share=1.0,
                                surround_delta=80.0, surround_share=0.85, min_px=max(25, int(0.003 * frame.area)))
        if hit is not None and hit[0] <= int(0.15 * frame.area):
            return (*hit, "possible_background_in_hole")
    return None


def figure(frames):
    """Whether one connected body makes up most of the picture, unlike sparks, dust or rain."""
    shares = []
    for f in frames[::max(1, len(frames) // 8)]:
        if f.area:
            _, _, stats, _ = cv2.connectedComponentsWithStats(f.mask.astype("uint8"))
            shares.append(stats[1:, cv2.CC_STAT_AREA].max() / f.area)
    return bool(shares) and median(shares) > .6


def find(frames, deltas, loop, delta, limit, issue):
    """Report every fault of one direction through `issue(code, frame, value, limit)`.

    `deltas` holds the change to the next frame, `delta` measures it for any pair, `limit` the options of the step.
    """
    n = len(frames)
    looks = [_look(f) for f in frames]
    body = figure(frames)
    trios = [t for t in _trios(n, loop) if all(looks[i] for i in t)] if body else []
    known = {}

    def gap(a, b):
        if (a, b) not in known:
            known[a, b] = known[b, a] = delta(frames[a], frames[b])
        return known[a, b]

    steps = [deltas[i] for i in range(n if loop else n - 1)]
    usual = median(steps) if steps else 0.
    scene = all(f.mask.all() for f in frames)   # a picture without cut-out, not a figure
    odd = {}

    def _fig_place(frame_idx, region="figure"):
        if frame_idx is None or not 0 <= frame_idx < n:
            return None
        box = getattr(frames[frame_idx], "box", None)
        if box is None:
            box = _box_from_mask(frames[frame_idx].mask)
        return {"region": region, "box": list(box)} if box is not None else None

    def report(code, rows, bound, region="figure"):
        for row in rows:
            frame, value = row[0], row[1]
            box = row[2] if len(row) > 2 else None
            if frame not in odd:   # one name for one fault
                odd[frame] = code
                place = {"region": region, "box": list(box)} if box is not None else _fig_place(frame, region)
                _emit(issue, code, frame, value, bound, place)

    def place(a, b):
        return float(np.hypot(*np.subtract(frames[a].center, frames[b].center)))

    def shape(a, b):
        return _overlap(frames[a], frames[b])

    def form(a, b):
        """The same with both figures laid on each other, so that a mere shift does not count."""
        x, y = np.rint(np.subtract(frames[a].center, frames[b].center)).astype(int)
        moved = np.roll(frames[b].mask, (y, x), (0, 1))
        union = np.count_nonzero(frames[a].mask | moved)
        return 1 - np.count_nonzero(frames[a].mask & moved) / union

    light, color = (dict(_spikes(lambda a, b: float(np.abs(looks[a][key] - looks[b][key]).max()), trios, .03))
                    for key in ("light", "color"))
    report("silhouette_pop", _spikes(form, trios, 1 - limit["min_iou"]), limit["min_iou"])   # gross first, it explains the rest
    report("blurred_frame", [(b, looks[b]["sharp"]) for a, b, c in trios
                             if None not in (sharp := [looks[k]["sharp"] for k in (a, b, c)]) and sharp[1] < .6 * min(sharp[0], sharp[2])], .6)
    report("opacity_jump", _spikes(lambda a, b: abs(looks[a]["opacity"] - looks[b]["opacity"]), trios, .08), .08)
    report("light_jump", [(k, v) for k, v in light.items() if v >= color.get(k, 0)], .03)
    report("color_jump", list(color.items()), .03)
    report("pivot_jitter", _spikes(place, trios, limit["max_pivot_jitter_px"]), limit["max_pivot_jitter_px"])
    report("silhouette_pop", _spikes(shape, trios, .06, 1.3), .06)
    holes, specks = _patches(frames, trios)
    size = median([f.area for f in frames])
    report("missing_part", _alone(holes, max(12, .01 * size)), max(12, .01 * size), region="hole")
    report("stray_speck", _alone(specks, max(4, .005 * size)), max(4, .005 * size), region="speck")

    heights = [getattr(f, "height", 0) or (int(np.ptp(np.nonzero(f.mask)[0])) + 1 if f.area else 0) for f in frames]
    valid_h = [h for h in heights if h > 0]
    med_h = float(median(valid_h)) if valid_h else 0.0
    hop_floor = max(1.5, 0.04 * med_h) if n <= 5 and med_h > 0 else 1.5
    for code, values, floor in (("light_flicker", [v and v["light"] for v in looks], .03),
                                ("figure_hops", [f.center and f.center[1] for f in frames], hop_floor),
                                ("figure_shakes", [f.center and f.center[0] for f in frames], hop_floor)):
        if body and None not in values and (hit := _swings(values, floor, loop=loop)) is not None:
            swing, worst = hit
            _emit(issue, code, worst, swing, floor, _fig_place(worst))

    # Every-frame colour/hue flicker (alternating or cycling across hues).
    if body and not scene and None not in looks and n >= 4:
        color_fault = False
        chroma_swing = None
        for ch in range(3):
            hit = _swings([float(v["color"][ch]) for v in looks], .03, loop=loop)
            if hit is not None and (chroma_swing is None or hit[0] > chroma_swing[0]):
                chroma_swing = hit
        if chroma_swing is not None:
            color_fault = True
            swing, worst = chroma_swing
            _emit(issue, "color_flicker", worst, swing, .03, _fig_place(worst))
        else:
            c_steps = [float(np.abs(looks[(i + 1) % n]["color"] - looks[i]["color"]).max())
                       for i in range(n if loop else n - 1)]
            med_cs = float(median(c_steps)) if c_steps else 0.0
            if med_cs > .04:
                cols = np.asarray([v["color"] for v in looks], dtype=np.float32)
                span = float(np.linalg.norm(cols - cols[0], axis=1).max())
                path_len = float(sum(np.linalg.norm(cols[(i + 1) % n] - cols[i]) for i in range(n if loop else n - 1)))
                if path_len > 0 and span < 0.7 * path_len:
                    color_fault = True
                    worst = (int(np.argmax(c_steps)) + 1) % n
                    _emit(issue, "color_flicker", worst, med_cs, .04, _fig_place(worst))
        if not color_fault:
            hints = []
            for a, b, c in trios:
                common = frames[a].mask & frames[b].mask & frames[c].mask
                if not common.any():
                    continue
                first, cur, last = (frames[i].rgba[..., :3][common].astype(np.int16) for i in (a, b, c))
                # Chroma can alternate in a small neutral patch without moving the whole-frame mean.
                step = cur - first
                alternating = ((np.ptp(step, axis=1) > 4) & (np.abs(step.sum(axis=1)) <= 6)
                               & (np.abs(last - first).max(axis=1) <= 2))
                count = int(alternating.sum())
                floor = max(4, round(.01 * frames[b].area))
                if count >= floor:
                    common[common] = alternating
                    hints.append((count, b, floor, _box_from_mask(common)))
            if len(hints) >= 2:
                count, b, floor, box = max(hints)
                _emit(issue, "local_color_flicker", b, count, floor, {"region": "figure", "box": box})

    # Figure size/scale drift: both height and sqrt(area) shift together in the same direction.
    if body and not scene and len(valid_h) >= 3 and med_h > 0:
        valid_s = [float(np.sqrt(f.area)) for f in frames if f.area > 0]
        med_s = float(median(valid_s)) if valid_s else 0.0
        if med_s > 0:
            worst_drift, worst_i = 0.0, None
            for i, (f, fh) in enumerate(zip(frames, heights)):
                if not f.area or not fh:
                    continue
                dh = (fh - med_h) / med_h
                ds = (float(np.sqrt(f.area)) - med_s) / med_s
                if dh * ds > 0 and abs(dh) >= 0.12 and abs(ds) >= 0.10:
                    drift = min(abs(dh), abs(ds))
                    if drift > worst_drift:
                        worst_drift, worst_i = drift, i
            if worst_i is not None and worst_drift >= 0.14:
                _emit(issue, "scale_drift", worst_i, worst_drift, 0.14, _fig_place(worst_i))

    # Background left trapped inside enclosed holes of a cutout figure.
    if body and not scene:
        best_hole = None
        for i, f in enumerate(frames):
            hit = _trapped_hole(f)
            if hit is not None and (best_hole is None or
                    (hit[2] == "background_in_hole", hit[0]) >
                    (best_hole[3] == "background_in_hole", best_hole[0])):
                best_hole = (hit[0], i, hit[1], hit[2])
        if best_hole is not None:
            h_area, h_frame, h_box, code = best_hole
            _emit(issue, code, h_frame, h_area, max(16, int(0.002 * size)),
                  {"region": "hole", "box": h_box})

    if usual > 2 * SAME:
        copies = [i for i in range(n - 1) if steps[i] < min(SAME, .1 * usual)]
        inner = [i for i in copies if 0 < i < n - 2 and min(steps[i - 1], steps[i + 1]) > .3 * usual
                 and gap(i - 1, i + 2) > max(steps[i - 1], steps[i + 1])]   # a rest at a turning point is natural
        if inner and len(copies) <= .2 * n:   # more of them are drawn holds
            report("repeated_frame", [(i + 1, steps[i]) for i in inner], SAME)
        if loop and n > 3 and steps[-1] < SAME and min(steps[-2], steps[0]) > .3 * usual:   # a rest there is drawn on purpose
            _emit(issue, "loop_repeats_frame", n - 1, steps[-1], SAME, _fig_place(n - 1))
    if body:
        _order(n, loop, gap, usual, report)
    if n > 7 and body and not scene:
        for i in range(len(steps)):
            sides = [steps[j % len(steps)] for j in (i - 1, i + 1) if loop or 0 <= j < len(steps)]
            if i == n - 1 or i in odd or (i + 1) % n in odd or len(sides) < 2:
                continue
            if steps[i] > 1.9 * max(sides) and steps[i] > 1.9 * usual and steps[i] > .05:
                report("missing_step", [((i + 1) % n, steps[i])], 1.9 * max(sides))
    for i, frame in enumerate(frames):
        mask = frame.mask
        if body and frame.area and min(mask.shape) >= 32 and not mask.all():
            h_img, w_img = mask.shape
            sides = {
                "left": (mask[:, 0], 0.03),
                "right": (mask[:, -1], 0.03),
                "top": (mask[0], 0.03),
                "bottom": (mask[-1], 0.04),
            }
            ys, xs = np.nonzero(mask)
            filled = all(v.any() for v, _ in sides.values())   # a panel or a tight cell
            if filled:
                continue
            span = max(int(np.ptp(ys)), int(np.ptp(xs)), 1)
            worst_cut = None
            for side_name, (line, frac) in sides.items():
                count = int(line.sum())
                floor_px = max(4, round(frac * span))
                if count and (worst_cut is None or (count >= floor_px, count) >
                              (worst_cut[0] >= worst_cut[1], worst_cut[0])):
                    idx = np.flatnonzero(line)
                    a0, a1 = int(idx[0]), int(idx[-1]) + 1
                    if side_name == "left":
                        box = [0, a0, 1, a1]
                    elif side_name == "right":
                        box = [w_img - 1, a0, w_img, a1]
                    elif side_name == "top":
                        box = [a0, 0, a1, 1]
                    else:
                        box = [a0, h_img - 1, a1, h_img]
                    worst_cut = (count, floor_px, side_name, box)
            if worst_cut is not None:
                count, floor_px, side_name, box = worst_cut
                code = "cut_by_edge" if count >= floor_px else "edge_touch"
                _emit(issue, code, i, count, floor_px, {"region": side_name, "box": box})
                if code == "cut_by_edge":
                    break


def _order(n, loop, gap, usual, report):
    """Two or three frames that fit better in reverse order."""
    if n < 6 or not usual:
        return
    for width in (3, 2):
        for i in range(n if loop else n - width - 1):
            p, a, b, q = (i % n, (i + 1) % n, (i + width) % n, (i + width + 1) % n)
            now, turned = gap(p, a) + gap(b, q), gap(p, b) + gap(a, q)
            on = (gap(p, q) > .8 * max(gap(p, a), gap(b, q)) and min(gap(p, b), gap(a, q)) > .5 * usual)   # a move there and back reads the same both ways
            if turned < .7 * now and now > 2.4 * usual and on:
                report("frames_out_of_order", [(a, now / turned if turned else 9.)], 1.4)
                return
