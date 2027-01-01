"""Paint a new texture on a model, or repair a part of the one it has, from drawn views."""
import json
from pathlib import Path

import numpy as np

import depth_map
from .plan import TILE, VIEWS, box_view

RING = ("front", "left", "back", "right")
SHEET = ("Paint all four views of this model to match the requested surface ({prompt}). "
         "Keep the main material distinct from any trim or pattern. Keep colours and markings consistent across views. "
         "Front at top left, left side at top right, back at bottom left, right side at bottom right. "
         "Every edge, outline and gap stays on exactly the same pixels, and nothing is added. "
         "Even soft light, no cast shadows, same plain light grey background.")
SIDE = ("Finish painting this model to match the requested surface ({prompt}). "
        "Correct any wrong colours or missing details. Keep the main material distinct from any trim or pattern. "
        "Seen flat from {side} without perspective. Every edge, outline and gap stays on exactly the same pixels, "
        "and nothing is added. Even soft light, no cast shadows, same plain light grey background.")
# Told that it sees a person, the edit model paints an arm that hangs down on the hip, though the arms are stretched out.
FIGURE_SIDE = ("This picture shows a painted model, seen flat from {side} without perspective. Finish the paint: replace bare clay, "
               "blurred, smeared and doubled places with clean sharp detail in the same colours and materials. Paint only the "
               "shapes that are there. Every edge, outline and gap stays on exactly the same pixels, and nothing is added. "
               "Even soft light, no cast shadows, same plain light grey background.")
SIDES = {"front": "the front", "left": "its left side", "back": "the back", "right": "its right side",
         "top": "above", "bottom": "below"}
REPAIR = "{prompt}. The change belongs in the middle of the picture. Keep the shape, the light and everything else exactly the same."
# Klein draws best near one megapixel.
RING_SIZE, SIDE_SIZE, NEAR_SIZE = 512, 1024, 1024      # pixels of a view on the first sheet, a view alone, a repair view
FIT = 0.85              # outline overlap below which a drawing shows another shape and gives no paint
WHOLE = 0.02            # weight from which a texel counts as painted by a view
CLEAR = 0.1             # the same for a repair, where the next view can do better: seen at less than about 47 degrees


def _save(img, path):
    from PIL import Image
    Image.fromarray(img).save(path)
    return path


def _draw(name, img, prompt, seed, dest, resolve, render):
    """One picture through the edit model; returns it at the size it had."""
    from PIL import Image
    import visual
    folder = dest / "work" / name
    folder.mkdir(parents=True, exist_ok=True)
    _save(img, folder / "given.png")
    h, w = img.shape[:2]
    raw = visual.visual({"kind": "edit", "engine": "klein", "id": name, "seed": seed, "prompt": prompt,
                         "input": str(folder / "given.png"), "width": w, "height": h}, folder, resolve, render)
    try:
        with Image.open(raw) as im:
            if im.size != (w, h):
                raise ValueError(f"Wrong texture edit size for {name}: expected {w}x{h}, got {im.size}")
            out = np.asarray(im.convert("RGB"))
    except OSError as exc:
        raise ValueError(f"Unreadable texture edit for {name}") from exc
    if not out.any():
        raise ValueError(f"Black texture edit for {name}")
    _save(out, folder / "drawn.png")
    return out


# -- where each part is painted ----------------------------------------------------------------------
def layout(model, dest, size, repair):
    """Give every part a target picture and corner UVs. Returns ([(width, height)], facts)."""
    from . import raster
    from .mesh import picture
    groups = {}
    for p in model.parts:
        groups.setdefault(p.material, []).append(p)
    sizes, loose, why = [], [], []
    plain = sum(picture(model, m)[0] is None for m in groups)
    for material, parts in groups.items():
        img, _ = picture(model, material)
        reason = None
        if any(p.uv is None for p in parts):
            reason = "no UVs"
        elif img is None and plain > 1:
            reason = "several plain materials share one picture"
        elif any(p.uv.min() < -1e-4 or p.uv.max() > 1.0001 for p in parts):
            reason = "UVs leave the picture"
        elif not repair:
            uv = np.concatenate([p.uv[p.tris] for p in parts])
            _, _, hits = raster.fill(uv * 1024, (1024, 1024))
            stacked = float((hits > 1).sum() / max(1, (hits > 0).sum()))
            reason = f"{stacked:.0%} of the UVs overlap" if stacked > 0.03 else None
        if reason:
            loose += parts
            why.append(reason)
            continue
        wide = img.shape[1::-1] if img is not None else (2048, 2048)
        sizes.append(tuple(wide) if repair or size is None and img is not None and min(wide) >= 1024 else
                     (size or 2048,) * 2)
        for p in parts:
            p.atlas, p.corner_uv = len(sizes) - 1, p.uv[p.tris]
    if loose:
        uv = unwrap(loose, dest, size or 2048)
        sizes.append((size or 2048,) * 2)
        at = 0
        for p in loose:
            p.atlas, p.corner_uv, p.moved = len(sizes) - 1, uv[at:at + len(p.tris)], True
            at += len(p.tris)
    return sizes, {"new_uvs": sorted(set(why))}


def unwrap(parts, dest, size):
    import spatial
    work = dest / "work"
    work.mkdir(exist_ok=True)
    corners = np.concatenate([p.pos[p.tris] for p in parts]).reshape(-1, 3)
    span = max(float(np.ptp(corners, axis=0).max()), 1e-12)
    corners = (corners - corners.min(0)) / span             # one unit wide, so Blender's limits fit any scale
    _, first, index = np.unique(np.round(corners * 1e6).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    np.savez(work / "unwrap_in.npz", verts=corners[first], tris=index.reshape(-1, 3))
    (work / "unwrap.json").write_text(json.dumps({"angle": 66, "margin": 4 / size}))
    spatial.run_blender(work, "capabilities/retexture/scene.py")
    uv = np.load(work / "unwrap_out.npy", allow_pickle=False).astype(np.float64)
    if uv.shape != (len(corners) // 3, 3, 2) or not np.isfinite(uv).all():
        raise ValueError("unwrapping failed; see work/blender.log")
    uv[..., 1] = 1 - uv[..., 1]                             # glTF counts from the top
    return np.clip(uv, 0, 1)


def current(model, surface):
    """What the model shows now at every texel: RGBA, 0 to 255."""
    from . import raster
    from .mesh import picture, to_linear, to_srgb
    out = np.full((len(surface.p), 4), 255, np.float32)
    for i, part in enumerate(surface.parts):
        m = surface.part[surface.f] == i
        if not m.any():
            continue
        img, factor = picture(model, part.material)
        tint = np.repeat(factor[None], int(m.sum()), 0)
        first = int(np.flatnonzero(surface.part == i)[0])
        corner = part.tris[surface.f[m] - first]
        if part.colour is not None:
            tint = tint * (part.colour[corner] * surface.bary[m]).sum(1)
        if img is None:
            out[m, :3] = to_srgb(tint) * 255
            continue
        uv = (part.uv[corner] * surface.bary[m]).sum(1)
        rgba = raster.sample(img.astype(np.float32), uv[:, 0] * img.shape[1], uv[:, 1] * img.shape[0], wrap=True)
        rgba[:, :3] = to_srgb(to_linear(rgba[:, :3] / 255) * tint) * 255
        out[m] = rgba
    return out


# -- a new texture -----------------------------------------------------------------------------------
def paint_all(step, surface, dest, resolve, render, facts):
    """One sheet of four sides sets the look. Then every side is drawn again alone and large, on top of what is there."""
    from . import paint
    size, prompt, seed = RING_SIZE, step["prompt"].strip().rstrip("."), step["seed"]
    cams = [surface.camera(*VIEWS[n], size) for n in RING]
    clay = [paint.view(surface, c, shade=0.6) for c in cams]
    sheet = np.vstack((np.hstack(clay[:2]), np.hstack(clay[2:])))
    layers, best = {}, {}
    for again in range(3):
        drawn = _draw(f"ring{again or ''}", sheet, SHEET.format(prompt=prompt), seed + 100 * again, dest, resolve, render)
        for i, (name, cam) in enumerate(zip(RING, cams)):
            r, c = divmod(i, 2)
            tile, empty, row = paint.align(surface, cam, drawn[r * size:(r + 1) * size, c * size:(c + 1) * size])
            if row["outline_fit"] > best.get(name, 0):
                best[name] = row["outline_fit"]
                if row["outline_fit"] >= FIT:
                    layers[name] = paint.project(surface, cam, tile, empty=empty)
        if len(layers) > 1:
            break
    if not layers:
        raise ValueError("The drawings did not keep the shape of the model. Try another seed or a shorter prompt")
    figure = bool(step.get("figure"))
    if figure:                                              # the sheet's side views have the same wrong arm
        layers = {k: v for k, v in layers.items() if k in ("front", "back")} or layers
    paint.match(list(layers.values()))
    facts["sheet_fit"], final, tiles = best, {}, {}
    for i, name in enumerate(sorted(VIEWS, key=lambda n: n not in layers)):     # known sides first, they guide the rest
        colour, weight = paint.blend([*final.values(), *(v for k, v in layers.items() if k not in final)])
        colour = paint.spread(surface, colour, weight >= WHOLE)
        cam = surface.camera(*VIEWS[name], SIDE_SIZE)
        given = paint.view(surface, cam, surface.pictures(colour), shade=0 if name in layers else 0.4)
        text = (FIGURE_SIDE if figure else SIDE).format(prompt=prompt, side=SIDES[name])
        drawn = _draw(name, given, text, seed + 1 + i, dest, resolve, render)
        tile, empty, row = paint.align(surface, cam, drawn)
        used = row["outline_fit"] >= FIT
        facts["views"].append({"view": name, **row, "used": used})
        if used:
            final[name] = paint.project(surface, cam, tile, empty=empty)
            tiles[name] = tile, surface.look(cam)[0] >= 0
    if step.get("fill_bare", True):
        cover_bare(surface, final, tiles, facts, lambda name, given, i: _draw(
            f"{name}_again", given, (FIGURE_SIDE if figure else SIDE).format(prompt=prompt, side=SIDES[name]), seed + 20 + i, dest, resolve, render))
    rest = [v for k, v in layers.items() if k not in final]
    paint.match([*final.values(), *rest])
    colour, weight = paint.joined(surface, [*final.values(), *rest], SIDE_SIZE)
    seen = weight >= WHOLE
    facts["seen"] = round(float(seen.mean()), 4)
    colour, filled = paint.close_edges(surface, colour, seen, SIDE_SIZE)
    facts["from_neighbours"] = round(float((filled & ~seen).mean()), 4)
    facts["from_material"] = round(float((~filled).mean()), 4)
    return colour, filled


def cover_bare(surface, final, tiles, facts, draw):
    """The edit model can leave a part of one side in the bare clay it was given. That side then has a dull tone that no
    other side has. Such places take the paint beside them, and the side is drawn once more on top of that."""
    from . import paint
    share = {n: float(paint.bare(tile)[inside].mean()) for n, (tile, inside) in tiles.items()}
    rows = {v["view"]: v for v in facts["views"]}
    for i, name in enumerate(share):
        others = [v for k, v in share.items() if k != name]
        rows[name]["bare"] = round(share[name], 4)
        if len(others) < 2 or share[name] < 0.05 or share[name] < 0.05 + 3 * float(np.median(others)):
            continue
        cam = surface.camera(*VIEWS[name], SIDE_SIZE)
        gap = np.repeat(paint.bare(tiles[name][0], grow=6)[..., None], 3, 2).astype(np.uint8) * 255
        hit = paint.project(surface, cam, gap)[0][:, 0] > 60
        final[name][1][hit] = 0
        colour, weight = paint.blend(list(final.values()))
        # Its last remains, paler than the paint around, neither stay nor colour the rest.
        here, dye = final[name][1] > 0, 1 - colour.min(1) / np.maximum(colour.max(1), 1)
        pale = here & (dye < 0.6 * np.median(dye[here])) & (colour.max(1) < 190) if here.any() else here
        colour = paint.spread(surface, colour, (weight >= WHOLE) & ~pale & ~hit, k=48, fill=hit | pale | (weight < WHOLE))
        given = paint.view(surface, cam, surface.pictures(colour))
        tile, empty, row = paint.align(surface, cam, draw(name, given, i))
        left = float(paint.bare(tile)[tiles[name][1]].mean())
        rows[name].update(drawn_again=True, bare_after=round(left, 4))
        if row["outline_fit"] >= FIT and left < share[name] / 2:
            final[name] = paint.project(surface, cam, tile, empty=empty)


# -- a repair ----------------------------------------------------------------------------------------
def one_surface(near, box, scale):
    """The box, or the largest one of the same shape in it that stays on the surface at its middle. `near` is the depth
    picture of the view. Neighbouring pixels on one surface differ little in depth, at an edge in front of something else a lot."""
    from scipy import ndimage
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    z = near[y0:y1, x0:x1]
    h, w = z.shape
    if h < 3 or w < 3:
        return box

    def middle(step):
        """Pixels that hang together with the middle, and how many lie on all other pieces."""
        link = np.zeros((2 * h - 1, 2 * w - 1), bool)       # pixels, and between them whether they hang together
        link[::2, ::2] = np.isfinite(z)
        with np.errstate(invalid="ignore"):
            link[::2, 1::2] = np.abs(np.diff(z, axis=1)) <= step / scale
            link[1::2, ::2] = np.abs(np.diff(z, axis=0)) <= step / scale
        label = ndimage.label(link)[0][::2, ::2]
        mine = label[h // 2, w // 2]
        piece = (label == mine) & (mine > 0)
        return piece, (np.isfinite(z) & ~piece).sum()
    piece, other = middle(4)
    if not piece.any():
        raise ValueError("The middle of the box is in empty space. Move it onto the model in preview.png.")
    # Bars can join at their ends. Count gaps between them, but leave air beside an outside edge alone.
    gaps = np.zeros_like(piece)
    for rows, holes in ((piece, gaps), (piece.T, gaps.T)):
        holes |= np.maximum.accumulate(rows, 1) & np.maximum.accumulate(rows[:, ::-1], 1)[:, ::-1] & ~rows
    if other < 0.05 * h * w and gaps.mean() < 0.05:
        return box                                          # nothing else of note in the box
    piece, _ = middle(1.2)                                  # and it does not run over a rounded edge, where the drawing would stretch
    count = np.pad(piece.astype(np.int64), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    for share in np.arange(0.95, 0.2, -0.05):
        a, b = max(int(h * share), 3), max(int(w * share), 3)
        full = count[a:, b:] - count[:-a, b:] - count[a:, :-b] + count[:-a, :-b] >= 0.995 * a * b
        y, x = np.nonzero(full)
        ok = (y <= h // 2) & (y + a > h // 2) & (x <= w // 2) & (x + b > w // 2)
        if ok.any():
            y, x = y[ok], x[ok]
            i = np.argmin((y + a / 2 - h / 2) ** 2 + (x + b / 2 - w / 2) ** 2)
            return [x0 + int(x[i]), y0 + int(y[i]), x0 + int(x[i]) + b, y0 + int(y[i]) + a]
    raise ValueError("The change cannot fit on one surface at the middle of the box. Choose a smaller box in preview.png.")


def square_on(surface, chosen, angle):
    """The view that looks straight at the chosen surface, so that a drawing lies on it undistorted, or `angle` if that
    is close, or if something stands in the way."""
    from . import paint
    n = surface.n[chosen].mean(0)
    if np.linalg.norm(n) < 0.7:                             # it bends too far to have one direction
        return angle
    n /= np.linalg.norm(n)
    old = surface.camera(*angle, 512, points=surface.p[chosen])
    pitch = float(np.degrees(np.arcsin(np.clip(n[1], -1, 1))))
    new = (angle[0] if abs(pitch) > 80 else float(np.degrees(np.arctan2(n[0], n[2]))), pitch)
    if n @ old.back > np.cos(np.radians(5)):
        return angle
    blank = np.zeros((512, 512, 3), np.uint8)
    sees = [(paint.project(surface, c, blank, chosen)[1] > 0).sum() for c in (old, surface.camera(*new, 512, points=surface.p[chosen]))]
    return new if sees[1] >= 0.98 * sees[0] else angle


def unroll(surface, cam, inside):
    """Two pairs of maps for cv2.remap, there and back, between a view and the same view with the surface laid flat: a step
    in the flat picture is a step along the surface. Rows and columns are stretched by how the surface slopes in the area."""
    from scipy import ndimage
    near = surface.look(cam)[2]
    rows, columns = np.flatnonzero(inside.any(1)), np.flatnonzero(inside.any(0))
    size, there, back = cam.size, [], []
    for axis, own in ((1, columns), (0, rows)):
        with np.errstate(invalid="ignore"):
            slope = np.abs(np.gradient(near, axis=axis)) * cam.scale
        slope = np.where(inside & np.isfinite(slope) & (slope < 6), slope, np.nan)      # more is an edge, not a slope
        line = np.ones(size)
        for i in own:
            v = slope[:, i] if axis == 1 else slope[i]
            v = v[np.isfinite(v)]
            line[i] = np.hypot(1, min(np.median(v), 1.7)) if len(v) else 1
        line = ndimage.gaussian_filter1d(line, size / 100, mode="nearest")
        along = np.cumsum(line) - line / 2
        middle = (own[0] + own[-1]) / 2
        along += middle - np.interp(middle, np.arange(size), along)
        there.append(np.interp(np.arange(size), along, np.arange(size)).astype(np.float32))
        back.append(along.astype(np.float32))
    return tuple(np.meshgrid(*there)), tuple(np.meshgrid(*back))


def selection(step, surface, pictures, dest, resolve, facts):
    """(bool per texel, name of the view to draw first or None)."""
    from PIL import Image
    from . import paint
    if step.get("mask") is not None:
        if len(surface.sizes) > 1 or surface.parts[0].moved:
            raise ValueError("mask needs a model with one base colour picture; use box or part")
        with Image.open(resolve(step["mask"])) as im:
            m = np.asarray(depth_map.eight_bit(im).convert("L").resize(surface.sizes[0], Image.Resampling.BILINEAR)) > 127
        return m[surface.y, surface.x], None
    chosen, first = np.zeros(len(surface.p), bool), None
    if step.get("box") is not None:
        first, box = box_view(step["box"])
        cam = surface.camera(*VIEWS[first], TILE)
        _, w = paint.project(surface, cam, np.zeros((TILE, TILE, 3), np.uint8))
        x, y, _ = cam.project(surface.p)
        box = [v * TILE for v in box]
        used = one_surface(surface.look(cam)[2], box, cam.scale)
        if used is not box:
            i = list(VIEWS).index(first)
            facts["box_used"] = [used[0] + i % 3 * TILE, used[1] + i // 3 * TILE, used[2] + i % 3 * TILE, used[3] + i // 3 * TILE]
            facts["width_asked"], facts["width_reached"] = round(box[2] - box[0]), used[2] - used[0]
            facts.setdefault("warnings", []).append(
                f"The box spans a gap or a change in depth. The change stays on the surface at its middle and is "
                f"{used[2] - used[0]} pixels wide instead of {box[2] - box[0]:.0f}. Move the box onto one surface for the full width.")
            box = used
        inside = (x >= box[0]) & (x <= box[2]) & (y >= box[1]) & (y <= box[3])
        return inside & (w > 0), first
    import repaint
    looks = {}
    for name, angle in VIEWS.items():
        cam = surface.camera(*angle, 768)
        folder = dest / "work" / f"find_{name}"
        folder.mkdir(parents=True, exist_ok=True)
        path = _save(paint.view(surface, cam, pictures), folder / "view.png")
        try:
            found = np.asarray(repaint.resolve_selection({"input": str(path), "element": step["part"], "element_grow": 0},
                                                         resolve, (768, 768), dest=folder)) > 127
        except ValueError:                                  # this side does not show it
            found = np.zeros((768, 768), bool)
        colour, w = paint.project(surface, cam, np.repeat(found[..., None], 3, 2).astype(np.uint8) * 255)
        looks[name] = (w > 0, (w > 0) & (colour[:, 0] > 127))
    if any(hit.any() for _, hit in looks.values()):
        chosen = agreed(surface, list(looks.values()))
        first = max(looks, key=lambda n: int((looks[n][1] & chosen).sum()))
    return chosen, first


def agreed(surface, looks):
    """The texels most views call the part. `looks` is [(seen, found)]. A view that is mostly outvoted, or found nothing,
    is not heard, and what only such views see goes with the nearest place the others see."""
    from scipy import ndimage
    from scipy.spatial import cKDTree
    from . import paint
    # Votes are counted per small cube of space, since views see different sides of one thing.
    cell = np.floor((surface.p - surface.p.min(0)) / (surface.extent / 40)).astype(int)
    shape = cell.max(0) + 1
    at = np.ravel_multi_index(cell.T, shape)

    def vote(looks):
        yes, votes = np.zeros(shape, np.float32), np.zeros(shape, np.float32)
        for seen, hit in looks:
            s, h = (np.bincount(at[m], minlength=yes.size).reshape(shape).astype(np.float32) for m in (seen, hit))
            yes += h / np.maximum(s, 1)
            votes += s > 0
        share = ndimage.gaussian_filter(yes, 1) / np.maximum(ndimage.gaussian_filter(votes, 1), 1e-6)
        return np.any([h for _, h in looks], axis=0) & (share[tuple(cell.T)] > 0.35)

    heard = [(s, h) for s, h in looks if h.any()]
    kept = vote(heard)
    heard = [(s, h) for s, h in heard if (h & kept).sum() > 0.5 * h.sum()]
    if not heard:                                           # every view says something else
        return np.any([h for _, h in looks], axis=0)
    kept = vote(heard)
    known = np.any([s for s, _ in heard], axis=0)
    rest = np.flatnonzero(np.any([s for s, _ in looks], axis=0) & ~known)
    if len(rest):
        source = np.flatnonzero(known)[::4]
        near = cKDTree(surface.p[source]).query(surface.p[rest], k=5, workers=paint.THREADS)[1]
        kept[rest] = kept[source[np.minimum(near, len(source) - 1)]].mean(1) > 0.5
    return kept


def repair(step, surface, dest, resolve, render, colour, facts):
    import cv2
    from scipy import ndimage
    import region_variant
    from . import paint
    now = surface.pictures(colour)
    chosen, first = selection(step, surface, now, dest, resolve, facts)
    if not chosen.any():
        raise ValueError(f"nothing selected: {'no view shows ' + step['part'] if step.get('part') else 'the area is empty'}")
    # Fade at the edge of the selection, but not where a UV cut ends it.
    alpha = np.zeros(len(surface.p), np.float32)
    for a, (w, h) in enumerate(surface.sizes):
        m = surface.a == a
        keep = np.zeros((h, w), bool)
        keep[surface.y[m & ~chosen], surface.x[m & ~chosen]] = True
        d = ndimage.distance_transform_edt(~keep) if keep.any() else np.full((h, w), 1e9)
        alpha[m] = np.clip(d[surface.y[m], surface.x[m]] / max(4, w / 256), 0, 1) * chosen[m]
    angles = {**VIEWS, "front left": (45, 20), "back left": (135, 20), "back right": (225, 20), "front right": (315, 20)}
    if step.get("box") is not None:
        angles[first] = square_on(surface, chosen, angles[first])
        facts["drawn_from"] = [round(float(v), 1) for v in angles[first]]
    left, done, out = chosen.copy(), [], colour.copy()
    total = int(chosen.sum())
    limit = 1 if step.get("box") is not None else 4        # a second look at a box would put the same thing somewhere else
    clear = CLEAR if limit > 1 else 1e-6                   # so a box takes all that its one view shows
    while len(done) < limit and left.sum() > 0.05 * total:
        faces = np.unique(surface.f[left])
        gain = {n: paint.project(surface, surface.camera(*v, 512, faces, 0.2), np.zeros((512, 512, 3), np.uint8), left)[1]
                for n, v in angles.items() if n not in done}
        name = first if not done and first else max(gain, key=lambda n: float(gain[n].sum()))
        if (gain[name] >= clear).sum() < 0.03 * total:
            break
        done.append(name)
        cam = surface.camera(*angles[name], NEAR_SIZE, margin=0.25, points=surface.p[left & (gain[name] > 0)])
        given, inside = paint.view(surface, cam, surface.pictures(out)), _inside(surface, cam, left)
        if limit == 1:
            there, back = unroll(surface, cam, inside)
            given = cv2.remap(given, *there, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            inside = cv2.remap(inside.astype(np.uint8), *there, cv2.INTER_NEAREST) > 0
        drawn = _draw(f"repair{len(done)}", given, REPAIR.format(prompt=step["prompt"].strip().rstrip(".")),
                      step["seed"] + len(done) - 1, dest, resolve, render)
        drawn, reg = region_variant.register(drawn, given, inside)
        if limit == 1:
            drawn = cv2.remap(drawn, *back, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        new, w = paint.project(surface, cam, drawn, left)
        mix = (alpha * (w >= clear))[:, None]
        out = out * (1 - mix) + new * mix
        facts["views"].append({"view": name, "shift_px": reg.get("shift_px"), "texels": int((w >= clear).sum())})
        left &= w < clear
    facts.update(selected=round(total / len(chosen), 4), repaired=round(1 - float(left.sum()) / total, 4))
    if not done:
        raise ValueError("no view sees the selected area well enough to draw it")
    if left.any() and (chosen & ~left).any():               # steep places take the new paint beside them
        near = paint.spread(surface, out, chosen & ~left, fill=left)
        out = out * (1 - (alpha * left)[:, None]) + near * (alpha * left)[:, None]
    return out, chosen


def _inside(surface, cam, texels):
    """Pixels of a view whose surface belongs to the selected texels."""
    from scipy import ndimage
    face, _, near = surface.look(cam)
    x, y, z = cam.project(surface.p[texels])
    col, row = np.floor(x).astype(int), np.floor(y).astype(int)
    ok = (col >= 0) & (row >= 0) & (col < cam.size) & (row < cam.size)
    col, row, z = col[ok], row[ok], z[ok]
    ok = z <= near[row, col] + 8 / cam.scale
    m = np.zeros(face.shape, bool)
    m[row[ok], col[ok]] = True
    return ndimage.binary_dilation(m, iterations=6)


# -- the step ----------------------------------------------------------------------------------------
def preview(surface, pictures, path):
    from . import paint
    tiles = [paint.view(surface, surface.camera(*v, TILE), pictures) for v in VIEWS.values()]
    _save(np.vstack((np.hstack(tiles[:3]), np.hstack(tiles[3:]))), path)


def run(step, dest, resolve, render):
    from . import mesh, paint
    dest = Path(dest)
    source = resolve(step["input"])
    model = mesh.load(source)
    lining = mesh.lining(model, step["inside_material"]) if step.get("inside_material") else None
    fixing = any(step.get(k) is not None for k in ("box", "part", "mask"))
    prompt = step.get("prompt")
    out = dest / "retextured.glb"
    (dest / "work").mkdir(exist_ok=True)
    sizes, uv = layout(model, dest, step.get("size"), fixing or not prompt)
    surface = paint.Surface(model, sizes)
    facts = {"schema": "artpipe.retexture/1", "mode": "repair" if fixing else "paint" if prompt else "preview",
             "triangles": len(surface.pos), "pictures": [list(s) for s in sizes], **uv,
             "shared_texels": [round(v, 4) for v in surface.shared], "views": []}
    if notes := mesh.repeated(model):
        facts["warnings"] = notes
    before = current(model, surface)
    if not prompt:
        out.write_bytes(Path(source).read_bytes())
        preview(surface, surface.pictures(before[:, :3]), dest / "preview.png")
        (dest / "retexture.json").write_text(json.dumps(facts, indent=1) + "\n")
        return out
    chosen, finish_maps = None, None
    if fixing:
        colour, chosen = repair(step, surface, dest, resolve, render, before[:, :3], facts)
    else:
        colour, seen = paint_all(step, surface, dest, resolve, render, facts)
        colour = paint.unseen(surface, colour, seen, before)
        facts["finish"] = {"metallic": step.get("metallic") or 0.0,
                           "roughness": 0.7 if step.get("roughness") is None else step["roughness"]}
        if lining:
            inside = paint.lining_mask(surface, seen)
            facts["inside_material"] = {**lining, "share": round(float(inside.mean()), 4)}
            if inside.any():
                colour[inside] = lining["rgb"]
                outside = facts["finish"]
                packed = np.empty_like(colour)
                packed[~inside] = [1, outside["roughness"], outside["metallic"]]
                packed[inside] = [1, lining["roughness"], lining["metallic"]]
                finish_maps = surface.pictures(packed * 255)
        facts["review"] = ("Check colours, materials and markings in preview.png. Outline fit only checks the shape. "
                           "Check hidden surfaces separately. Paint cannot add transparency or refraction.")
    pictures = surface.pictures(colour)
    atlases, changed = [], 0
    for a, img in enumerate(pictures):
        mine = surface.a == a
        part = next(p for p in surface.parts if p.atlas == a)
        old, factor = mesh.picture(model, part.material)
        exact = (fixing and not part.moved and old is not None and np.all(factor == 1)
                 and all(p.colour is None for p in surface.parts if p.atlas == a))
        if exact:                                           # start from the stored pixels, change only the selection
            img = keep_rest(old, img, surface, mine, chosen)
            rest = mine & ~chosen
            changed += int((img[surface.y[rest], surface.x[rest]] != old[surface.y[rest], surface.x[rest]]).any(-1).sum())
        elif before[mine, 3].min() < 250:
            img = np.dstack((img, surface.pictures(np.repeat(before[:, 3:], 3, 1))[a][..., 0]))
        if img.shape[2] == 4 and img[..., 3].min() == 255:
            img = img[..., :3]
        atlases.append({"picture": np.ascontiguousarray(img), "finish": facts.get("finish")})
        if finish_maps is not None:
            atlases[-1]["finish_map"] = finish_maps[a]
    if fixing:
        facts["outside_changed"] = changed
    mesh.save(model, out, atlases)
    facts["shape_unchanged"] = same_shape(model, mesh.load(out))
    _save(atlases[0]["picture"], dest / "texture.png")
    preview(surface, [a["picture"] for a in atlases], dest / "preview.png")
    (dest / "retexture.json").write_text(json.dumps(facts, indent=1) + "\n")
    return out


def warnings(step, dest):
    return json.loads((Path(dest) / "retexture.json").read_text()).get("warnings", [])


def keep_rest(old, new, surface, mine, chosen):
    """The stored picture with the selected texels, and the empty space right beside them, replaced."""
    from scipy import ndimage
    h, w = old.shape[:2]
    full, picked = np.zeros((h, w), bool), np.zeros((h, w), bool)
    full[surface.y[mine], surface.x[mine]] = True
    picked[surface.y[mine & chosen], surface.x[mine & chosen]] = True
    d, (iy, ix) = ndimage.distance_transform_edt(~full, return_indices=True)
    take = picked | (~full & (d <= 8) & picked[iy, ix])
    out = old.copy()
    out[take, :3] = new[take]
    return out


def same_shape(a, b):
    """Every corner of every triangle is where it was."""
    if [len(p.tris) for p in a.parts] != [len(p.tris) for p in b.parts]:
        return False
    return all(np.array_equal(p.pos[p.tris], q.pos[q.tris]) for p, q in zip(a.parts, b.parts))


def measure(step, path):
    facts = json.loads((path.parent / "retexture.json").read_text())
    return {"shape_unchanged": facts.get("shape_unchanged", True), "outside_unchanged": facts.get("outside_changed", 0) == 0}
