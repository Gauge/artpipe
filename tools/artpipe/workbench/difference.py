"""List every visible difference between a model and its registered reference sheet, worst first.

    python difference.py MODEL.glb sheet_views.json --out FOLDER [--top 40] [--view NAME ...]

Each given view and close-up is rendered with its own camera and light and compared at the picture's full size. The
answer names view, place, part, kind and size of each difference. FOLDER gets differences.json, one picture per entry
(sheet and model, in colour and in plain grey) and overview.jpg with the worst twelve. The list says what to look at,
it never passes a model: surface that no picture shows is listed under `not_seen`.
"""
import argparse
import json
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from workbench.output_paths import empty_folder
from capabilities.retexture import mesh
from workbench.check_surface import Surface, picture, registered_details
from workbench.sheet_render import matched_renders, recipe_for, sun_for
from workbench.sight import named_views

SCALES = (1, 2, 4, 8, 16)       # half width in pixels of the structure compared, finest first
SLACK_PX = 1.5                  # an outline may differ by one pixel stair without a word
VISIBLE_L = 2.2                 # lightness step between two renders that counts as seen; render noise stays below it
VISIBLE_COLOUR = 3.5            # the same for a patch of colour, CIE76
MASKING = .6                    # how much the sheet's own pattern hides a difference of the same size
PER_VIEW = 24                   # a picture gives at most this many entries
POINTS, PER_PART = 60000, 400   # places tried for what is seen: over the whole surface, and at least on each part
WEIGHT = {"colour": .5, "gloss": .5, "shading": .5}     # broad tone is seen less than a wrong form
SHAPE = ("opening", "missing shape", "extra shape", "edge or profile in another place")


def blur(image, sigma, domain=None):
    """Gaussian mean, inside `domain` only. Wide ones run on a smaller copy, which changes nothing a wide mean can hold."""
    small = 1
    while sigma / small >= 6 and min(image.shape[:2]) / small >= 128:
        small *= 2

    def soft(a):
        h, w = a.shape[:2]
        if small > 1:
            a = cv2.resize(a, (-(-w // small), -(-h // small)), interpolation=cv2.INTER_AREA)
        a = cv2.GaussianBlur(a, (0, 0), sigma / small, borderType=cv2.BORDER_REPLICATE)
        return cv2.resize(a, (w, h), interpolation=cv2.INTER_LINEAR) if small > 1 else a

    image = image.astype(np.float32)
    if domain is None:
        return soft(image)
    weight = np.maximum(soft(domain.astype(np.float32)), 1e-3)
    held = image * (domain if image.ndim == 2 else domain[..., None])
    return soft(held.astype(np.float32)) / (weight if image.ndim == 2 else weight[..., None])


def lab(rgba):
    return cv2.cvtColor(rgba[..., :3].astype(np.float32) / 255, cv2.COLOR_RGB2Lab)


def beyond(a, b):
    """How far `a` lies outside the values `b` takes within one pixel. A shift of one pixel gives nothing."""
    around = np.ones((3, 3), np.uint8)
    return np.maximum(0, np.maximum(a - cv2.dilate(b, around), cv2.erode(b, around) - a))


def rank(strength, thick, area):
    """Visible strength times size: between the width of the thing and the root of its area, so that a long thin band
    counts more than a dot of its width and less than a patch of its length."""
    root = np.sqrt(area)
    return float(min(strength, 6.) * np.sqrt(min(thick, root, 96.) * min(root, 192.)))


def box(mask):
    y, x = np.nonzero(mask)
    return [int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1]


def centre(mask):
    """A pixel of the region itself, near its middle."""
    at = np.argwhere(mask)
    y, x = at[((at - at.mean(0)) ** 2).sum(1).argmin()]
    return [int(x), int(y)]


def region(mask, left=0, top=0):
    """A found place, kept only as large as it is: twelve large pictures of whole masks would fill the memory."""
    x0, y0, x1, y1 = box(mask)
    return {"mask": mask[y0:y1, x0:x1].copy(), "box_px": [x0 + left, y0 + top, x1 + left, y1 + top]}


def laid(row, left, top, width, height):
    """The place of `row` within a window of the picture."""
    out = np.zeros((height, width), bool)
    x0, y0, x1, y1 = row["box_px"]
    a, b, c, d = max(x0, left), max(y0, top), min(x1, left + width), min(y1, top + height)
    if a < c and b < d:
        out[b - top:d - top, a - left:c - left] = row["mask"][b - y0:d - y0, a - x0:c - x0]
    return out


def outlines(ref, got):
    """Outer edges and openings that lie more than a pixel stair apart."""
    sheet, model = ref[..., 3] > 127, got[..., 3] > 127
    found = []
    for apart, other, sort in ((sheet & ~model, model, "missing shape"), (model & ~sheet, sheet, "extra shape")):
        if not apart.any():
            continue
        away = ndimage.distance_transform_edt(~other) if other.any() else np.full(apart.shape, max(apart.shape), float)
        labels, _ = ndimage.label(apart, np.ones((3, 3)))
        # A hole of one picture that is solid in the other.
        gap = model if sort == "missing shape" else sheet
        hole = ndimage.binary_fill_holes(gap) & ~gap
        for i, cut in enumerate(ndimage.find_objects(labels), 1):
            mask = labels[cut] == i
            deep = float(away[cut][mask].max())
            if deep <= SLACK_PX:
                continue
            area = int(mask.sum())
            kind = sort
            if (hole[cut] & mask).sum() > .5 * area:
                kind = "opening"
            elif area > 4 * deep * deep:
                kind = "edge or profile in another place"
            side = {"missing shape": "the model is open or ends short here, the sheet shows it solid",
                    "extra shape": "the model covers this place, the sheet shows it open"}[sort]
            found.append({"kind": kind, "what": side, "shift_px": round(deep, 1), **region(mask, cut[1].start, cut[0].start),
                          "score": rank(6., deep, area)})
    return found


def turned_grey(normals, hit, sun, recipe):
    """Lightness of the bare shape in one grey under the recorded light, without shadows."""
    out = np.full((*hit.shape, 3), 236, np.uint8)
    sky = np.asarray(recipe["environment"]["linear_rgb"]).mean() * recipe["environment"]["strength"]
    light = .45 * (sky + recipe["sun"]["strength_watts_per_square_metre"] / np.pi * np.clip(normals @ sun, 0, 1))
    out[hit] = (mesh.to_srgb(np.clip(light, 0, 1)) * 255)[:, None]
    return out


def same_elsewhere(a, b, reach):
    """Shift that lays structure `b` over `a`, and how well they agree there and in place."""
    a, b = a - a.mean(), b - b.mean()
    size = np.sqrt((a * a).sum() * (b * b).sum())
    if size < 1e-6 or min(a.shape) < 2 * reach + 4:
        return (0, 0), 0., 0.
    piece = b[reach:-reach, reach:-reach]
    fit = cv2.matchTemplate(a.astype(np.float32), piece.astype(np.float32), cv2.TM_CCOEFF_NORMED)
    y, x = np.unravel_index(fit.argmax(), fit.shape)
    return (x - reach, y - reach), float(fit[y, x]), float(fit[reach, reach])


def repeats(band, window):
    """How often the sign changes along the strongest direction of a band-passed window."""
    y0, x0, y1, x1 = window
    piece = band[y0:y1, x0:x1]
    gy, gx = np.gradient(piece)
    angle = .5 * np.arctan2(2 * (gx * gy).sum(), (gx * gx - gy * gy).sum())
    h, w = piece.shape
    t = np.arange(-.5 * min(h, w), .5 * min(h, w))
    counts = []
    for off in (-.2, 0, .2):
        cx, cy = w / 2 - np.sin(angle) * off * w, h / 2 + np.cos(angle) * off * h
        line = ndimage.map_coordinates(piece, [cy + t * np.sin(angle), cx + t * np.cos(angle)], order=1, mode="nearest")
        signs = np.sign(line[np.abs(line) > .35 * max(np.abs(line).max(), 1e-6)])
        counts.append(int((np.diff(signs) != 0).sum()))
    return sorted(counts)[1]


def whole_tone(want, have, domain, parts):
    """Tone by which a whole part differs, taken once and then left out of the local differences."""
    found, apart = [], blur(have - want, 8, domain)
    for i in np.unique(parts[domain]):
        mask = domain & (parts == i)
        if i < 0 or mask.sum() < 400:
            continue
        each = apart[mask]
        gap = np.median(each, axis=0)
        strength = float(np.linalg.norm(gap)) / VISIBLE_COLOUR
        # Dark in one place and right in another is a local difference, not a tone of the part.
        if (np.linalg.norm(each - gap, axis=1) < max(VISIBLE_COLOUR, .5 * strength * VISIBLE_COLOUR)).mean() < .85:
            continue
        have[parts == i] -= gap
        if strength >= 1:
            row = {**region(mask), "whole_part": True, **told_tone(gap)}
            found.append({**row, "score": WEIGHT[row["kind"]] * rank(strength, 96., int(mask.sum()))})
    return found


def told_tone(gap):
    light, tint = float(gap[0]), float(np.hypot(gap[1], gap[2]))
    side = "lighter" if light > 0 else "darker"
    kind = "shading" if tint < .5 * abs(light) else "colour"
    what = f"the model is {abs(light):.0f} {side}" + ("" if kind == "shading" else f" and off by {tint:.0f} in colour")
    return {"kind": kind, "what": what, "lightness": round(light, 1), "colour_shift": [round(float(v), 1) for v in gap[1:]]}


def clear_nearby(free, component, cut, steps):
    """Clear the same connected margin without dilating the whole photograph."""
    padded = tuple(slice(max(0, s.start - steps), min(size, s.stop + steps))
                   for s, size in zip(cut, free.shape))
    pad = tuple((s.start - p.start, p.stop - s.stop) for s, p in zip(cut, padded))
    marked = np.pad(component, pad)
    free[padded] &= ~ndimage.binary_dilation(marked, iterations=steps)


def inside(ref, got, shape, gloss, parts, other=None):
    """Structure, shading, colour and gloss that differ where both pictures show the thing.

    `shape` is the lightness of the bare model. `other` is the same pair of pictures under the second light: paint
    differs alike in both lights, shape does not."""
    solid = (ref[..., 3] >= 250) & (got[..., 3] >= 250)
    domain = ndimage.binary_erosion(solid, iterations=2, border_value=1)
    if domain.sum() < 64:
        return []
    want, have = lab(ref), lab(got)
    found, levels = whole_tone(want, have, domain, parts), []
    for sigma in SCALES:
        band = [blur(p[..., 0], sigma, solid) - blur(p[..., 0], 2 * sigma, solid) for p in (want, have, shape)]
        gap = np.maximum(beyond(band[0], band[1]), beyond(band[1], band[0]))
        busy = np.sqrt(blur(band[0] ** 2, 4 * sigma, solid))
        seen = gap / (VISIBLE_L * .5 + MASKING * busy) * domain
        levels.append(("structure", sigma, seen, band))
    for sigma in (4, 32):
        soft = [blur(p, sigma, solid) for p in (want, have)]
        gap = np.linalg.norm(soft[1] - soft[0], axis=2)
        levels.append(("patch", sigma, gap / VISIBLE_COLOUR * domain, soft))
    # Mean strength over a patch of the structure's own size.
    fields = [blur(seen, 1.5 * sigma) for _, sigma, seen, _ in levels]
    weights = [np.sqrt(sigma) * (1 if sort == "structure" else .5) for sort, sigma, _, _ in levels]
    free = {"structure": domain.copy(), "patch": domain.copy()}     # a broad tone must not hide a form within it
    for _ in range(3 * PER_VIEW):
        if len(found) >= PER_VIEW:
            break
        peaks = [cv2.minMaxLoc(f, mask=free[sort].view(np.uint8))[1::2]
                 for f, (sort, *_) in zip(fields, levels)]
        i = int(np.argmax([(b if b >= .5 else 0) * w for (b, _), w in zip(peaks, weights)]))
        best, (x, y) = peaks[i]
        if best < .5:
            break
        sort, sigma, seen, data = levels[i]
        field = fields[i]
        reach = 30 * sigma
        cut = slice(max(0, y - reach), y + reach + 1), slice(max(0, x - reach), x + reach + 1)
        cut = tuple(slice(s.start, min(s.stop, size)) for s, size in zip(cut, field.shape))
        labels, _ = ndimage.label((field[cut] > .5 * best) & free[sort][cut])
        component = labels == labels[y - cut[0].start, x - cut[1].start]
        mask = np.zeros(field.shape, bool)
        mask[cut] = component
        clear_nearby(free[sort], component, cut, max(2, 2 * sigma))
        strength = float(seen[mask].mean()) * 1.5
        if sort == "patch":
            # An even patch only: where the sign changes inside it, the structure levels speak.
            strength = float(np.linalg.norm((data[1] - data[0])[mask].mean(0))) / VISIBLE_COLOUR
            if strength < 1:
                continue
        row = {**region(mask), "score": rank(strength, 3. * sigma, int(mask.sum())), "structure_px": 2 * sigma}
        row.update(structure(mask, sigma, data, other) if sort == "structure" else patch(mask, data, gloss))
        row["score"] *= WEIGHT.get(row["kind"], 1.)
        found.append(row)
    return found


def structure(mask, sigma, band, other):
    x0, y0, x1, y1 = box(mask)
    pad = 4 * sigma + 4
    window = max(0, y0 - pad), max(0, x0 - pad), min(mask.shape[0], y1 + pad), min(mask.shape[1], x1 + pad)
    view = slice(window[0], window[2]), slice(window[1], window[3])
    want, have, bare = (b[view] for b in band)
    near = ndimage.binary_dilation(mask, iterations=sigma)[view]
    power = [float(np.sqrt((p[near] ** 2).mean())) for p in (want, have, bare)]
    shift, there, here = same_elsewhere(want, have, max(3, 3 * sigma))
    bare_too = power[2] > .4 * power[1]
    away = float(np.hypot(*shift))
    if there > .7 and there > here + .15 and away > SLACK_PX:
        return {"kind": "edge or profile in another place", "shift_px": round(away, 1),
                "what": f"the model shows the same line {away:.0f} pixels away"}
    paint = None
    if other is not None:
        # The light gives the shape away: ink and stains differ by the same amount in both lights.
        logs = [np.log(np.maximum(blur(mesh.to_linear(p[view][..., :3].astype(np.float32) / 255).mean(2), sigma), .003))
                for p in other]
        first, second = ((a - b)[near] for a, b in (logs[:2], logs[2:]))
        first, second = first - first.mean(), second - second.mean()
        paint = float((first * second).sum()) > .85 * max(float((first ** 2).sum()), float((second ** 2).sum()))
    if power[1] > 1.6 * power[0]:
        if bare_too and paint is not True:
            if repeats(band[2], window) >= 3:
                return {"kind": "ripples or flat bands", "what": "the model's shape repeats waves or flats, the sheet is smooth"}
            return {"kind": "extra shape", "what": "the model has a form here that the sheet does not show"}
        return {"kind": "colour", "what": "the model has a mark here that the sheet does not show"}
    if power[0] > 1.6 * power[1]:
        if paint:
            return {"kind": "colour", "what": "the sheet has a mark here that the model lacks; it stays alike in both lights"}
        return {"kind": "missing shape", "what": "the sheet shows a line or form that the model lacks"
                + ("; it changes with the light" if paint is False else "; look whether it is form or ink")}
    if paint:
        return {"kind": "colour", "what": "the marks differ, alike in both lights"}
    return {"kind": "edge or profile in another place", "what": "both have a form here but not the same one"}


def patch(mask, soft, gloss):
    told = told_tone((soft[1] - soft[0])[mask].mean(0))
    if told["kind"] == "shading" and gloss[mask].mean() > .35:
        told.update(kind="gloss", what=f"the model's highlight is {'stronger' if told['lightness'] > 0 else 'weaker'}")
    return {**told, "what": told["what"] + " over this patch"}


def compare(ref, got, buffers, recipe, sun, other=None):
    """All differences of one picture pair. `buffers` is (part number or -1, normals in camera axes, bare normals)."""
    whole = (ref[..., 3] > 0) | (got[..., 3] > 0) | (buffers[0] >= 0)
    if whole.any():                     # empty background costs time and says nothing
        x0, y0, x1, y1 = box(whole)
        cut = slice(max(0, y0 - 8), y1 + 8), slice(max(0, x0 - 8), x1 + 8)
        rows, shape = pair_differences(ref[cut], got[cut], (buffers[0][cut], *buffers[1:]), recipe, sun,
                                       tuple(p[cut] for p in other) if other else None)
        grey = np.full(whole.shape, 236, np.uint8)
        grey[cut] = shape[..., 0]
        for row in rows:
            row["box_px"] = [v + cut[1 - k % 2].start for k, v in enumerate(row["box_px"])]
        return rows, grey
    return [], np.full(whole.shape, 236, np.uint8)


def pair_differences(ref, got, buffers, recipe, sun, other):
    parts, normals, bare = buffers
    hit = parts >= 0
    grey = turned_grey(bare, hit, sun, recipe)
    half = np.asarray(sun) + [0, 0, 1]
    half = half / np.linalg.norm(half)
    gloss = np.zeros(hit.shape, np.float32)
    gloss[hit] = np.clip(normals @ half, 0, 1) ** 24
    shape = lab(turned_grey(normals, hit, sun, recipe))
    return outlines(ref, got) + inside(ref, got, shape, gloss, parts, other), grey


def scatter(area, owner, dice):
    """Triangles to try, spread by area within each part. A screw beside a wall still gets its own."""
    picks = []
    for i in np.unique(owner):
        mine = np.flatnonzero(owner == i)
        size = area[mine].sum()
        count = max(PER_PART, round(POINTS * size / area.sum())) if size > 0 else PER_PART
        picks.append(dice.choice(mine, count, p=area[mine] / size if size > 0 else None))
    return np.concatenate(picks)


def witness(surface, cam, rgba, points, normals, owner):
    """Which surface points this picture shows, and which it shows too dark to judge."""
    size = (rgba.shape[1], rgba.shape[0])
    face, weights, depth = surface.rasterize(cam, size)
    xy, z = cam.project(points)
    x, y = np.floor(xy[:, 0]).astype(int), np.floor(xy[:, 1]).astype(int)
    held = (x >= 0) & (y >= 0) & (x < size[0]) & (y < size[1])
    x, y = np.clip(x, 0, size[0] - 1), np.clip(y, 0, size[1] - 1)
    eye = cam.back if not cam.distance else mesh.unit(cam.at + cam.back * cam.distance - points)
    facing = (normals * eye).sum(1)
    # The nearest surface at that pixel, with room for the slope across one pixel.
    room = 1.5 / cam.scale / np.maximum(facing, .1) if not cam.distance else 1.5 / cam.scale / cam.distance / np.maximum(facing, .1)
    # The depth alone would let a part close behind another through in a coarse picture: the point's own part must be
    # the one drawn there, or right beside it, where a border runs through the pixel.
    part = np.pad(np.where(face >= 0, surface.owner[face], -1), 1, constant_values=-1)
    own = np.zeros(len(points), bool)
    for v in range(3):
        for u in range(3):
            own |= part[y + v, x + u] == owner
    shown = held & (facing > .1) & own & (face[y, x] >= 0) & (z <= depth[y, x] + room) & (rgba[y, x, 3] > 127)
    dark = shown & (rgba[y, x, :3].max(1) < 40)
    return face, weights, depth, shown, dark


def parts_at(surface, face, depth, row, spot):
    """The part a difference belongs to. Where a border between parts is off, the one in front owns it."""
    names = [p.name for p in surface.parts]
    own = names[surface.owner[face[spot]]]
    if row["kind"] not in SHAPE or "shift_px" not in row:
        return own, []
    x0, y0, x1, y1 = row["box_px"]
    pad = int(np.ceil(row["shift_px"])) + 3
    cut = slice(max(0, y0 - pad), y1 + pad), slice(max(0, x0 - pad), x1 + pad)
    reach = ndimage.binary_dilation(laid(row, cut[1].start, cut[0].start, *face[cut].shape[::-1]), iterations=pad) & (face[cut] >= 0)
    owner, near = surface.owner[face[cut][reach]], depth[cut][reach]
    # A part that only touches the rim of the region does not count.
    front = sorted((float(np.median(near[owner == i])), names[i]) for i in np.unique(owner) if (owner == i).mean() > .1)
    if len(front) < 2:
        return own, []
    return front[0][1], sorted({name for _, name in front[1:]} - {front[0][1]})


def unseen(surface, points, owner, shown, dark, area):
    rows = []
    for state, mask in (("not seen", ~shown), ("seen too dark to judge", shown & dark)):
        for i, part in enumerate(surface.parts):
            mine = owner == i
            share = float(mask[mine].mean()) if mine.any() else 0.
            if share >= .01:
                rows.append({"state": state, "part": part.name, "share": round(share, 3),
                             "mm2": round(share * float(area[surface.owner == i].sum()), 1),
                             "around_mm": [round(float(v), 1) for v in np.median(points[mine & mask], 0)]})
    return sorted(rows, key=lambda row: -row["mm2"])


def panel(entry, pictures, side=340):
    """Sheet, model and the third view, in colour above and in plain grey below, enlarged alike."""
    ref, got, grey = pictures
    x0, y0, x1, y1 = entry["box_px"]
    span = int(max(72, 1.8 * max(x1 - x0, y1 - y0)))
    size = min(span, *ref.shape[:2])
    left = int(np.clip((x0 + x1 - size) / 2, 0, ref.shape[1] - size))
    top = int(np.clip((y0 + y1 - size) / 2, 0, ref.shape[0] - size))
    cut = slice(top, top + size), slice(left, left + size)
    over = lambda p: (p[..., :3] * (p[..., 3:] / 255.) + 236 * (1 - p[..., 3:] / 255.)).astype(np.uint8)
    pair = [over(p[cut]) for p in (ref, got)]
    tones = [cv2.cvtColor(p, cv2.COLOR_RGB2GRAY).astype(np.float32) for p in pair]
    # The same gain for both, each about its own middle, so that form shows beside an even difference of tone.
    solid = [p[cut][..., 3] > 127 for p in (ref, got)]
    middle = [float(np.median(t[m] if m.any() else t)) for t, m in zip(tones, solid)]
    spread = max(16., *(float(np.percentile(np.abs(t - c)[m], 97)) for t, m, c in zip(tones, solid, middle) if m.any()))
    flat = [np.repeat(np.clip(128 + (t - c) / spread * 118, 0, 255).astype(np.uint8)[..., None], 3, 2) for t, c in zip(tones, middle)]
    marked = pair[1].copy()
    rim = laid(entry, left, top, size, size)
    marked[rim ^ ndimage.binary_erosion(rim)] = (255, 0, 200)
    paper = Image.new("RGB", (3 * side + 8, 2 * side + 40), (255, 255, 255))
    draw = ImageDraw.Draw(paper)
    where = "x".join(str(v) for v in entry["size_mm"])
    draw.text((4, 2), f"{entry['rank']}. {entry['view']}  {entry['part']}  {entry['kind']}  {where} mm  at {entry['pixel']}", fill=(0, 0, 0))
    draw.text((4, 14), entry["what"], fill=(90, 0, 60))
    for i, (image, name) in enumerate(zip([*pair, marked, *flat, np.repeat(grey[cut][..., None], 3, 2)], ("sheet", "model", "place in the model", "sheet grey", "model grey", "model shape only"))):
        x, y = i % 3 * (side + 4), 28 + i // 3 * (side + 6)
        paper.paste(Image.fromarray(image).resize((side, side), Image.Resampling.BICUBIC), (x, y))
        draw.text((x + 4, y + 3), name, fill=(0, 0, 0), stroke_width=2, stroke_fill=(255, 255, 255))
    return paper


def comparison_sheet(entries, pictures, path, px=512):
    """Keep complete calibrated colour pairs and grey pairs in camera order."""
    labels = ("Reference", "Model", "Reference in greyscale", "Model in plain grey")
    available = [(entry, pictures[entry["name"]]) for entry in entries if entry["name"] in pictures]
    if not available:
        return False
    widths = [px if entry["lighting_role"] == "views" else 2 * px for entry, _ in available]
    sizes = [(max(1, round(ref.shape[1] * width / max(ref.shape[:2]))),
              max(1, round(ref.shape[0] * width / max(ref.shape[:2]))))
             for (_, (ref, _, _)), width in zip(available, widths)]
    column = max(width for width, _ in sizes)
    sheet = Image.new("RGB", (column * len(labels), sum(h + 22 for _, h in sizes)), (236,) * 3)
    draw = ImageDraw.Draw(sheet)
    def composite(pixels):
        layer = Image.fromarray(pixels).convert("RGBA")
        panel = Image.new("RGB", layer.size, (236,) * 3)
        panel.paste(layer.convert("RGB"), mask=layer.getchannel("A"))
        return panel

    y = 0
    for (entry, (ref, model, grey)), (width, height) in zip(available, sizes):
        reference, rendered = composite(ref), composite(model)
        panels = (reference, rendered, reference.convert("L").convert("RGB"), Image.fromarray(grey).convert("RGB"))
        for i, (label, image) in enumerate(zip(labels, panels)):
            x = i * column + (column - width) // 2
            draw.text((x + 4, y + 4), f"{entry['name']} | {label}", fill=(0, 0, 0))
            sheet.paste(image.resize((width, height), Image.Resampling.LANCZOS), (x, y + 22))
        y += height + 22
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)
    return True


def gather(entries):
    """One entry for one place on the thing: the strongest view speaks, the others are named."""
    out = []
    for row in sorted(entries, key=lambda r: -r["score"]):
        if row["part"] is None:
            out.append(row)
            continue
        group = row["kind"] in SHAPE or row["kind"] == "ripples or flat bands"
        for kept in out:
            same = kept["part"] == row["part"] and group == (kept["kind"] in SHAPE or kept["kind"] == "ripples or flat bands")
            if not same or kept["view"] == row["view"]:
                continue
            near = np.linalg.norm(np.subtract(kept["at_mm"], row["at_mm"])) < .5 * (max(kept["size_mm"]) + max(row["size_mm"]))
            if near:
                kept["also_in"] = sorted({*kept.get("also_in", ()), row["view"]})
                break
        else:
            out.append(row)
    return out


class Shelf:
    """Pictures of all views on the disk, so that memory holds only the one compared."""

    def __init__(self, folder):
        self.folder = Path(folder)

    def put(self, name, image):
        np.save(self.folder / f"{name}.npy", image)

    def get(self, name):
        return np.asarray(np.load(self.folder / f"{name}.npy", mmap_mode="r"))


def check(model, sheet, out, *, top=40, views=(), threads=1, render=matched_renders, comparison=None):
    sheet, out = Path(sheet), Path(out)
    doc = json.loads(sheet.read_text())
    entries = [{"lighting_role": "views", **v} for v in doc["views"] if v.get("reference", True)]
    entries += [v for pair in registered_details(doc) for v in pair]
    by_name = named_views(entries)
    if unknown := set(views) - by_name.keys():
        raise ValueError(f"the sheet has no view {', '.join(sorted(unknown))}. It has: {', '.join(by_name)}")
    entries = [entry for name, entry in by_name.items() if not views or name in views]
    surface = Surface(model)
    empty_folder(out)
    with tempfile.TemporaryDirectory(prefix=".pictures-", dir=out) as shelf:
        return listed(model, sheet, out, doc, entries, surface, Shelf(shelf), top, threads, render, comparison)


def listed(model, sheet, out, doc, entries, surface, shelf, top, threads, render, comparison):
    shots, missing = render(model, surface, doc, sheet.parent, entries, None, threads)
    ready = sorted(shots)
    for i in ready:
        shelf.put(f"model_{i}", shots.pop(i))
    cv2.setNumThreads(threads)
    tri = surface.position.astype(float)
    area = .5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    dice = np.random.default_rng(17)
    pick = scatter(area, surface.owner, dice)
    share = dice.dirichlet((1, 1, 1), len(pick))[..., None]
    points = (tri[pick] * share).sum(1)
    turned = np.cross(tri[pick, 1] - tri[pick, 0], tri[pick, 2] - tri[pick, 0])
    turned = mesh.unit(np.where((turned * surface.normal[pick].sum(1)).sum(1)[:, None] < 0, -turned, turned))
    shown, lit = np.zeros(len(points), bool), np.zeros(len(points), bool)
    raw, compared = [], []
    for i, entry in enumerate(entries):
        name = entry["name"]
        if i not in ready:
            continue
        cam, ref = picture(sheet.parent, entry)
        got = shelf.get(f"model_{i}")
        face, weights, depth, there, dark = witness(surface, cam, ref, points, turned, surface.owner[pick])
        shown |= there
        lit |= there & ~dark
        hit = face >= 0
        axes = np.stack([cam.right, cam.up, cam.back])
        _, _, _, normals, _, _ = surface.samples(face[hit], weights[hit])
        bare = surface.mesh_normals(face[hit], weights[hit])
        role = entry["lighting_role"]
        recipe = recipe_for(doc, entry)
        twin = next((j for j, e in enumerate(entries) if j != i and j in ready and role != "views" and e["lighting_role"] != "views"
                     and e["name"].removesuffix(" (low side)") == name.removesuffix(" (low side)")), None)
        other = (ref, got, picture(sheet.parent, entries[twin])[1], shelf.get(f"model_{twin}")) if twin is not None else None
        rows, grey = compare(ref, got, (np.where(hit, surface.owner[face], -1), normals @ axes.T, bare @ axes.T), recipe, sun_for(recipe, role), other)
        near = ndimage.distance_transform_edt(~hit, return_distances=False, return_indices=True) if hit.any() else None
        for row in rows:
            x, y = np.add(centre(row["mask"]), row["box_px"][:2]).tolist()
            row.update(view=name, pixel=[x, y], part=None, at_mm=None)
            row["size_mm"] = [round((row["box_px"][k + 2] - row["box_px"][k]) / cam.scale, 2) for k in (0, 1)]
            if "shift_px" in row:
                row["shift_mm"] = round(row["shift_px"] / cam.scale, 3)
            if near is not None:
                v, u = near[:, y, x]
                row["part"], beside = parts_at(surface, face, depth, row, (v, u))
                if beside:
                    row["beside"] = beside
                row["at_mm"] = [round(float(c), 1) for c in (surface.position[face[v, u]] * weights[v, u, :, None]).sum(0)]
        raw += rows
        shelf.put(f"grey_{i}", grey)
        shelf.put(f"sheet_{i}", ref)
        compared.append(name)
    by_view = {name: round(sum(r["score"] for r in raw if r["view"] == name), 1) for name in compared}
    ranked = gather(raw)
    number = {e["name"]: i for i, e in enumerate(entries)}
    tiles = []
    for i, row in enumerate(ranked, 1):
        row["rank"], row["score"] = i, round(row["score"], 1)
        if i <= top:
            row["crop"] = f"{i:02}.jpg"
            at = number[row["view"]]
            tile = panel(row, [shelf.get(f"{kind}_{at}") for kind in ("sheet", "model", "grey")])
            tile.save(out / row["crop"], quality=90)
            tiles += [tile] if i <= 12 else []
        del row["mask"]
    if tiles:
        small = [t.resize((t.width * 3 // 5, t.height * 3 // 5), Image.Resampling.LANCZOS) for t in tiles]
        w, h = small[0].size
        paper = Image.new("RGB", (3 * w + 16, -(-len(small) // 3) * (h + 8)), (255, 255, 255))
        for i, tile in enumerate(small):
            paper.paste(tile, (i % 3 * (w + 8), i // 3 * (h + 8)))
        paper.save(out / "overview.jpg", quality=90)
    order = ("rank", "score", "view", "pixel", "part", "beside", "kind", "what", "size_mm", "shift_mm", "at_mm", "also_in", "crop")
    result = {"model": str(model), "sheet": str(sheet), "compared": compared,
              "not_compared": {entries[i]["name"]: why for i, why in missing.items()},
              "differences_found": len(ranked), "score_sum": round(sum(r["score"] for r in ranked), 1), "score_by_view": by_view,
              "differences": [{k: row[k] for k in (*order, *(k for k in row if k not in order)) if k in row} for row in ranked[:top]],
              "not_seen": unseen(surface, points, surface.owner[pick], shown, ~lit, area),
              "note": "An empty list covers only the places the compared pictures show. Everything under not_seen is open."}
    if comparison:
        pictures = {entries[i]["name"]: tuple(shelf.get(f"{kind}_{i}") for kind in ("sheet", "model", "grey"))
                    for i in ready}
        if comparison_sheet(entries, pictures, comparison):
            result["comparison_sheet"] = str(comparison)
    (out / "differences.json").write_text(json.dumps(result, indent=1))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model")
    parser.add_argument("sheet")
    parser.add_argument("--out", required=True)
    parser.add_argument("--top", type=int, default=40, help="how many entries get a picture and a row")
    parser.add_argument("--view", action="append", default=[], help="compare only this view or close-up; repeat for more")
    parser.add_argument("--comparison-sheet", type=Path, help="write complete colour and grey pairs to this image")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args(argv)
    try:
        result = check(args.model, args.sheet, args.out, top=args.top, views=args.view, threads=args.threads,
                       comparison=args.comparison_sheet)
    except (OSError, ValueError, KeyError) as error:
        print(json.dumps({"ok": False, "error": str(error)}))
        return 1
    short = [{k: r[k] for k in ("rank", "score", "view", "pixel", "part", "kind", "size_mm", "crop") if k in r}
             for r in result["differences"][:12]]
    print(json.dumps({"ok": True, "found": result["differences_found"], "score_sum": result["score_sum"], "worst": short,
                      "not_compared": result["not_compared"], "not_seen": result["not_seen"][:6],
                      "list": str(Path(args.out) / "differences.json")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
