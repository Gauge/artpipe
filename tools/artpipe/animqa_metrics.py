"""CPU animation measurements. Imported only at execution, never during planning."""

import math
from statistics import median

import cv2
import numpy as np
from PIL import Image

import anim_faults


class Frame:
    def __init__(self, image, contact, threshold):
        # Record a uniform non-zero hidden backdrop colour under alpha == 0 before premultiplying,
        # so unremoved backdrop trapped inside enclosed holes can be matched directly.
        straight = np.asarray(image.convert("RGBA"))
        self.outer_bg = _outer_backdrop(straight)
        # Ignore hidden RGB. Give even solid black silhouettes a trackable edge.
        self.rgba = np.asarray(image.convert("RGBA").convert("RGBa"))
        alpha = self.rgba[:, :, 3]
        self.mask = alpha >= threshold
        self.gray = cv2.addWeighted(cv2.cvtColor(self.rgba, cv2.COLOR_RGBA2GRAY), .75, alpha, .25, 0)
        y, x = np.nonzero(self.mask)
        self.area = len(x)
        self.center = (float(x.mean() + .5), float(y.mean() + .5)) if self.area else None
        self.bottom = int(y.max()) if self.area else -1
        self.box = (int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1) if self.area else None
        self.height = (self.box[3] - self.box[1]) if self.box is not None else 0
        self.contact = None
        if contact is not None:
            alpha = contact.convert("RGBA").getchannel("A")
            channel = contact.convert("L") if alpha.getextrema() == (255, 255) else alpha
            self.contact = np.asarray(channel) >= threshold

    def estimate_contact(self, ground, band):
        self.contact = np.zeros_like(self.mask)
        if ground >= 0:
            start = max(0, ground + 1 - band)
            self.contact[start:] = self.mask[start:]


def _outer_backdrop(straight):
    """Uniform non-zero RGB carried under outer transparent border pixels, or None."""
    if straight.ndim != 3 or straight.shape[2] < 4 or min(straight.shape[:2]) < 4:
        return None
    rim = np.concatenate([straight[0], straight[-1], straight[:, 0], straight[:, -1]], axis=0)
    clear = rim[rim[:, 3] == 0, :3]
    if len(clear) < max(8, len(rim) // 4):
        return None
    med = np.median(clear.astype(np.float32), axis=0)
    if float(med.max()) < 8.0:
        return None
    if float(np.mean(np.abs(clear.astype(np.float32) - med).max(axis=1) <= 10.0)) >= 0.9:
        return tuple(float(v) for v in med)
    return None


def _flow(dis, a, b):
    # DIS needs a minimum patch size. Pad tiny sprites instead of resizing them.
    h, w = a.gray.shape
    if np.array_equal(a.gray, b.gray):
        return np.zeros((h, w, 2), dtype="float32")

    def padded(gray):
        if min(h, w) >= 32:
            return gray
        return np.pad(gray, ((0, max(0, 32-h)), (0, max(0, 32-w))))

    return dis.calc(padded(a.gray), padded(b.gray), None)[:h, :w]


def _change(previous, current, mask):
    """Follow foreground pixels forward before comparing successive flow fields."""
    y, x = np.nonzero(mask)
    if not len(y):
        return 0.
    v = previous[y, x]
    tx = np.rint(x + v[:, 0]).astype(int).clip(0, mask.shape[1]-1)
    ty = np.rint(y + v[:, 1]).astype(int).clip(0, mask.shape[0]-1)
    return float(np.percentile(np.linalg.norm(current[ty, tx] - v, axis=1), 90))


def _slide_details(a, b, flow, rendered):
    """Return (max_slide_px, signed_region_vx, worst_box) for planted contact regions."""
    if a is None or not a.any() or not b.any():
        return None, [], None
    na, labels, stats_a, centers = cv2.connectedComponentsWithStats(a.astype("uint8"))
    nb, targets, _, points = cv2.connectedComponentsWithStats(b.astype("uint8"))
    if rendered and na == nb:
        order_a = sorted(range(1, na), key=lambda idx: centers[idx].tolist())
        left = [centers[idx].tolist() for idx in order_a]
        right = sorted(points[1:].tolist())
        best_d, best_box = -1.0, None
        for idx, p, q in zip(order_a, left, right):
            d = math.dist(p, q)
            if d > best_d:
                best_d = d
                x, y, w, h, _ = stats_a[idx]
                best_box = [int(x), int(y), int(x + w), int(y + h)]
        return best_d, [], best_box
    y, x = np.nonzero(a)
    vectors = flow[y, x]
    tx = np.rint(x + vectors[:, 0]).astype(int).clip(0, a.shape[1]-1)
    ty = np.rint(y + vectors[:, 1]).astype(int).clip(0, a.shape[0]-1)
    origin, target = labels[y, x], targets[ty, tx]
    slides, signed_vx, best_box, best_val = [], [], None, -1.0
    total_px = int(a.sum())
    min_region_px = 1 if (rendered or total_px < 20) else max(4, int(0.05 * total_px))
    for region in np.unique(origin[target > 0]):
        if int(stats_a[region, cv2.CC_STAT_AREA]) < min_region_px:
            continue
        selected = origin == region
        matches, counts = np.unique(target[selected], return_counts=True)
        match = matches[counts.argmax()]
        if match:
            if rendered:
                val = math.dist(centers[region], points[match])
            else:
                vx = float(np.median(vectors[selected, 0]))
                val = abs(vx)
                signed_vx.append(vx)
            slides.append(val)
            if val > best_val:
                best_val = val
                rx, ry, rw, rh, _ = stats_a[region]
                best_box = [int(rx), int(ry), int(rx + rw), int(ry + rh)]
    return max(slides, default=None), signed_vx, best_box


def _slide(a, b, flow, rendered):
    """Match planted regions by advected overlap, keeping opposing feet separate."""
    return _slide_details(a, b, flow, rendered)[0]


def _dragged(slides, centers, max_slide_px=0.0, fig_height=0.0, vx_by_frame=None):
    """Inferred ground-band slides that a player actually sees as sliding feet.

    A genuine side-view walk on the spot moves the single planted foot steadily in one
    direction (opposite to facing) while the other foot lifts and swings forward in the air.
    Real foot-slide defects break that geometry in one of three ways above `skate_floor`:
    1. Body drag: torso and planted foot slide sideways together (`abs(dx_center) > 0.6 * slide`).
    2. Scissor skate: two grounded feet move in opposite directions on the same frame.
    3. Bidirectional skate: grounded feet slide both left and right across the clip instead
       of a single consistent treadmill direction."""
    n = len(centers)
    vx_by_frame = vx_by_frame or {}
    skate_floor = max(float(max_slide_px), 0.015 * fig_height) if fig_height > 0 else float(max_slide_px)
    has_pos = any(v > skate_floor for vxs in vx_by_frame.values() for v in vxs)
    has_neg = any(v < -skate_floor for vxs in vx_by_frame.values() for v in vxs)
    bidirectional = has_pos and has_neg
    kept = []
    for item in slides:
        i, slide = item[0], item[1]
        c0, c1 = centers[i], centers[(i + 1) % n]
        body_drag = bool(slide > skate_floor and c0 and c1 and abs(c1[0] - c0[0]) > .6 * slide)
        vxs = vx_by_frame.get(i, [])
        scissor = bool(any(v > skate_floor for v in vxs) and any(v < -skate_floor for v in vxs))
        reversing = bool(bidirectional and any(abs(v) > skate_floor for v in vxs))
        if body_drag or scissor or reversing:
            kept.append(item)
    return kept


def _delta(a, b):
    return frame_delta(a.rgba, b.rgba)


def frame_delta(a, b):
    """Mean premultiplied RGBA error over the visible union."""
    visible = np.count_nonzero(a[:, :, 3] | b[:, :, 3])
    return float(cv2.absdiff(a, b).sum() / (255 * 4 * max(1, visible)))


def _jitter(points, i, loop):
    """Distance from a locally linear track, ignoring a constant offset or drift."""
    if len(points) < 3 or (not loop and i in (0, len(points)-1)):
        return None
    a, b, c = points[i-1], points[i], points[(i+1) % len(points)]
    if a is None or b is None or c is None:
        return None
    return math.dist(b, ((a[0]+c[0])/2, (a[1]+c[1])/2))


def _round(value):
    return round(value, 5) if value is not None else None


def _flow_image(flow, mask):
    mag, angle = cv2.cartToPolar(flow[:, :, 0], flow[:, :, 1], angleInDegrees=True)
    hsv = np.zeros((*mask.shape, 3), dtype="uint8")
    hsv[:, :, 0] = angle / 2
    hsv[:, :, 1] = 210
    hsv[:, :, 2] = np.where(mask, 255 * np.sqrt((mag / 8).clip(0, 1)), 0)
    return Image.fromarray(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB))


def _timing(source, options, actual_durations, durations, issue):
    # A supplied schedule describes expected holds when comparing an atlas.
    # For loose PNGs it supplies the otherwise unobservable actual durations.
    fps = options.get("fps", source.fps)
    observed = actual_durations or durations
    expected = durations if actual_durations else None
    tolerance = options["timing_tolerance_ms"]
    if source.fps and abs(1000/source.fps - 1000/fps) > tolerance:
        issue("fps_mismatch", None, source.fps, fps)
    if observed:
        if not expected:
            expected = [1000/fps if fps else median(observed)] * len(observed)
        for i, (actual, target) in enumerate(zip(observed, expected)):
            if abs(actual-target) > tolerance:
                issue("timing_irregularity", i, actual, target)
    return {"fps": fps, "source_fps": source.fps, "durations_ms": observed,
            "expected_ms": expected, "measured": observed is not None}


def _seam(deltas, changes, first, last, mask, options, issue, body=True):
    # Compare the wrap to this direction's own interior motion. The last
    # two velocity joins straddle the boundary (into and out of the wrap).
    index = len(deltas) - 1
    baseline = median(deltas[:-1])
    excess = max(0., deltas[-1] - baseline)
    seam = {"delta": _round(deltas[-1]), "median_delta": _round(baseline),
            "excess_delta": _round(excess), "flow_jump_px": None}
    if excess > options["max_seam_delta"]:
        place = {"region": "figure", "box": _mask_box(mask)} if mask.any() else None
        _emit(issue, "loop_motion_jump", index, excess, options["max_seam_delta"], place)
    if len(deltas) >= 3:
        outgoing = _change(last, first, mask)
        incoming = changes[-1]
        typical = median(changes[:-1])
        jump = max(0., max(incoming, outgoing) - typical)
        seam.update(flow_in_px=_round(incoming), flow_out_px=_round(outgoing),
                    median_flow_change_px=_round(typical), flow_jump_px=_round(jump))
        asked_flow = "max_flow_jump_px" in options.get("asked", options)
        interior_peak = max(changes[:-1]) if len(changes) >= 4 else 0.0
        periodic_strike = (not asked_flow and len(changes) >= 4
                           and max(incoming, outgoing) <= 1.25 * interior_peak)
        if jump > options["max_flow_jump_px"] and (asked_flow or (body and not periodic_strike and max(mask.shape) > 48)):
            place = {"region": "figure", "box": _mask_box(mask)} if mask.any() else None
            _emit(issue, "loop_flow_jump", index, jump, options["max_flow_jump_px"], place)
    return seam


def _mask_box(mask):
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def _emit(issue, code, frame, value, limit, place=None):
    """Pass `place` as a keyword argument when present so positional mock assertions stay intact."""
    if place is not None:
        try:
            issue(code, frame, value, limit, place=place)
            return
        except TypeError:
            pass
    issue(code, frame, value, limit)


def _direction(frames, pivots, loop, rendered, options, issue, sheets, positions, scale=1.0):
    n = len(frames)

    def paste(sheet, image, position):
        if scale == 1.0:
            sheet.paste(image, position)
            return
        size = (max(1, int(image.width * scale)), max(1, int(image.height * scale)))
        if image.mode == "1":
            image = image.convert("L")
            resampling = Image.Resampling.NEAREST
        else:
            resampling = Image.Resampling.LANCZOS
        sheet.paste(image.resize(size, resampling), position)

    ground = max(frame.bottom for frame in frames)
    centers = [frame.center for frame in frames]
    records, pairs = [], []
    blinks = anim_faults.blinks([frame.area for frame in frames])
    if anim_faults.backdrop(frames):
        issue("full_frame_silhouette", None, frames[0].area, None)
    heights = [f.height for f in frames if f.height > 0]
    med_height = float(median(heights)) if heights else 0.0
    asked = options.get("asked", options)
    sole_band = options.get("ground_band_px", 1)
    if not rendered and "ground_band_px" not in asked and med_height >= 64:
        sole_band = max(sole_band, round(0.01 * med_height))
    for i, frame in enumerate(frames):
        if not rendered and options["check_contacts"]:
            frame.estimate_contact(ground, sole_band)
        if i in blinks:
            issue("empty_silhouette", i, 0, 1)
        center_error = _jitter(centers, i, loop)
        pivot_error = _jitter(pivots, i, loop) if pivots else None
        jitter = max((x for x in (center_error, pivot_error) if x is not None), default=None)
        strict = "max_pivot_jitter_px" in options.get("asked", options)
        measured = jitter if strict else pivot_error   # a drawn figure is judged by its neighbours in anim_faults
        if measured is not None and measured > options["max_pivot_jitter_px"]:
            jitter = measured
            place = {"region": "figure", "box": list(frame.box)} if frame.box is not None else None
            _emit(issue, "pivot_jitter", i, jitter, options["max_pivot_jitter_px"], place)
        records.append({"area_px": frame.area, "centroid_px": frame.center,
                        "pivot_px": pivots[i] if pivots else None,
                        "centroid_jitter_px": _round(center_error), "declared_jitter_px": _round(pivot_error),
                        "pivot_jitter_px": _round(jitter),
                        "contact_px": int(frame.contact.sum()) if frame.contact is not None else None})
        paste(sheets[0], Image.fromarray(frame.mask), positions[i])

    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    first = previous = None
    changes, deltas, slides = [], [], []
    vx_by_frame = {}
    for i, a in enumerate(frames):
        j = (i + 1) % n
        slide = None
        slide_box = None
        if j or loop:
            b = frames[j]
            flow = _flow(dis, a, b)
            if loop:
                if previous is None:
                    first = flow
                else:
                    changes.append(_change(previous, flow, frames[i-1].mask))
                previous = flow
            deltas.append(_delta(a, b))
            common = int(np.count_nonzero(a.mask & b.mask))
            union = a.area + b.area - common
            iou = common/union if union else 1.
            slide = _slide(a.contact, b.contact, flow, rendered)
            if slide is not None and not rendered:
                _, signed_vx, slide_box = _slide_details(a.contact, b.contact, flow, rendered)
                vx_by_frame[i] = signed_vx
            elif slide is not None and a.contact is not None and a.contact.any():
                slide_box = _mask_box(a.contact)
            if iou < options["min_iou"] and "min_iou" in options.get("asked", options):
                place = {"region": "figure", "box": list(a.box)} if a.box is not None else None
                _emit(issue, "silhouette_pop", i, iou, options["min_iou"], place)
            if slide is not None and slide > options["max_slide_px"]:
                slides.append((i, slide, slide_box))
            pairs.append({"from": i, "to": j, "iou": _round(iou), "delta": _round(deltas[-1]),
                          "slide_px": _round(slide)})
            paste(sheets[1], _flow_image(flow, a.mask), positions[i])
        overlay = cv2.cvtColor(a.gray, cv2.COLOR_GRAY2RGB)
        if a.contact is not None:
            flagged = slide is not None and slide > options["max_slide_px"]
            overlay[a.contact] = (255, 76, 44) if flagged else (32, 255, 151)
        paste(sheets[2], Image.fromarray(overlay), positions[i])

    if not rendered and "max_slide_px" not in options.get("asked", options):
        slides = _dragged(slides, centers, max_slide_px=options["max_slide_px"],
                          fig_height=med_height, vx_by_frame=vx_by_frame)
    for item in slides:
        i, slide, slide_box = item[0], item[1], item[2]
        place = {"region": "ground", "box": slide_box} if slide_box is not None else None
        _emit(issue, "foot_slide", i, slide, options["max_slide_px"], place)
    anim_faults.find(frames, deltas, loop, _delta, options, issue)
    seam = _seam(deltas, changes, first, previous, frames[-1].mask, options, issue, anim_faults.figure(frames)) if loop else None
    interior = deltas[:-1] if loop else deltas
    pop = peak = None
    if len(interior) >= 2:
        pop = max(interior) - median(interior)
        peak = interior.index(max(interior)) + 1
        if pop > options["max_pop"]:
            issue("frame_pop", peak, pop, options["max_pop"])
        pop = _round(pop)
    return {"frames": records, "transitions": pairs, "seam": seam, "pop": pop, "peak_frame": peak}


def analyze(source, masks, options):
    directions = options["directions"]
    n = source.count // directions
    w, h = source.size
    loop = options.get("loop", source.loop)
    columns = min(n, max(1, 4096 // w))
    rows = math.ceil(n / columns)
    def fit(grid_cols, grid_rows):
        full_w, full_h = grid_cols * w, grid_rows * h
        scale = min(1.0, 4096 / full_w, 4096 / full_h,
                    math.sqrt(8 * 1024**2 / (full_w * full_h)))
        cell_w, cell_h = max(1, int(w * scale)), max(1, int(h * scale))
        return scale, cell_w, cell_h, (grid_cols * cell_w, grid_rows * cell_h)

    display_cols, display_rows = columns, rows * directions
    scale, cell_w, cell_h, sheet_size = fit(display_cols, display_rows)
    # A cell cannot shrink below one pixel. Reflow overly tall/wide logical grids
    # so the sheet cap still holds and every frame gets a thumbnail.
    reflow = max(sheet_size) > 4096 or math.prod(sheet_size) > 8 * 1024**2
    if reflow:
        display_cols = math.ceil(math.sqrt(source.count))
        display_rows = math.ceil(source.count / display_cols)
        scale, cell_w, cell_h, sheet_size = fit(display_cols, display_rows)
    sheets = [Image.new(mode, sheet_size) for mode in ("L", "RGB", "RGB")]
    report = {"size": [w, h], "frames_per_direction": n, "loop": loop,
              "columns": columns, "rows_per_direction": rows,
              "contacts": "rendered" if masks else "estimated" if options["check_contacts"] else "off",
              "issues": [], "directions": []}
    if reflow:
        report["diagnostic_grid"] = {"columns": display_cols, "rows": display_rows,
                                     "cell_size": [cell_w, cell_h], "order": "direction_then_frame"}
    images = source.images()
    contacts = masks.images() if masks else None
    for d in range(directions):
        def issue(code, frame, value, limit, *, place=None):
            row = {"code": code, "direction": d, "frame": frame,
                   "value": _round(value), "limit": _round(limit)}
            if place is not None:
                row["place"] = place
            report["issues"].append(row)

        def track(values):
            return values[d*n:(d+1)*n] if values and len(values) > n else values

        frames = [Frame(next(images), next(contacts) if masks else None, options["alpha_threshold"])
                  for _ in range(n)]
        if reflow:
            positions = [((k % display_cols) * cell_w, (k // display_cols) * cell_h)
                         for k in range(d * n, (d + 1) * n)]
        else:
            positions = [((i % columns) * cell_w, (d * rows + i // columns) * cell_h) for i in range(n)]
        pivots = track(options.get("pivots", source.pivots))
        pixels = [(x*w, y*h) for x, y in pivots] if pivots else None
        if scale == 1.0:
            clip = _direction(frames, pixels, loop, bool(masks), options, issue, sheets, positions)
        else:
            clip = _direction(frames, pixels, loop, bool(masks), options, issue, sheets, positions,
                              scale=scale)
        del frames
        clip["timing"] = _timing(source, options, track(source.durations),
                                 track(options.get("durations_ms")), issue)
        report["directions"].append(clip)
    return report, sheets
