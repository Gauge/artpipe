"""What the picture says about surfaces: metal or paint, how rough, which colour, and the marks drawn on the faces it shows."""
from pathlib import Path

import numpy as np

LUMA = np.array([.2126, .7152, .0722])
SMALL = 150        # pixels: a part seen on fewer says nothing about itself
MARK = .82         # a stroke is darker than this share of what lies round it
FACE = .2          # so much less saturated than the metal round it at the same brightness: a painted or paper face


def linear(raw):
    raw = np.asarray(raw, float) / 255
    return np.where(raw > .04045, ((raw + .055) / 1.055) ** 2.4, raw / 12.92)


def code(color):
    c = np.clip(np.asarray(color, float), 0, 1)
    return np.round(255 * np.where(c > .0031308, 1.055 * c ** (1 / 2.4) - .055, 12.92 * c)).astype(np.uint8)


def saturation(c):
    return 1 - c.min(-1) / np.maximum(c.max(-1), 1e-4)


def hue(c):
    """Angle of a colour round the grey axis, degrees."""
    r, g, b = c
    return float(np.degrees(np.arctan2(3 ** .5 * (g - b), 2 * r - g - b)))


def seen(reading, folder):
    """The front picture in linear light and the visible pixels of every part."""
    from PIL import Image
    lead = next((q for q in reading["pictures"].values() if q["view"] == "front"), None)
    if lead is None or not (Path(folder) / lead["file"]).is_file():
        return None, {}
    image, masks = linear(np.array(Image.open(Path(folder) / lead["file"]).convert("RGB"))), {}
    for p in reading["parts"]:
        file = Path(folder) / p["mask"] if p.get("mask") else None
        if file and file.is_file():
            mask = np.array(Image.open(file).convert("RGBA"))
            mask = (mask[..., 3] if mask[..., 3].min() < 250 else mask[..., 0]) > 127
            if mask.shape == image.shape[:2]:
                masks[p["id"]] = mask
    return image, masks


def looks(reading, folder):
    """Metal, roughness and colour of every part. Parts of one hue are one material, for one lathe or one paint pot made them."""
    from scipy import ndimage
    image, masks = seen(reading, folder)
    rows = {}
    for name, mask in masks.items():
        c = image[ndimage.binary_erosion(mask, iterations=2)]
        if len(c) < SMALL:
            continue
        y = c @ LUMA
        low, middle, high, top = np.percentile(y, [5, 50, 95, 99])
        body = c[(y > np.percentile(y, 25)) & (y < np.percentile(y, 75))]
        rows[name] = dict(n=len(c), spread=high / max(low, 1e-3), middle=middle, top=top, body=np.median(body, 0), bright=np.median(c[(y > np.percentile(y, 70)) & (y < high)], 0),
                          tint=float(np.median(saturation(body))), shine=float(np.median(saturation(c[y >= high]))))
    given = {p["id"]: p.get("metal") for p in reading["parts"]}
    groups = []
    for name in sorted(rows, key=lambda n: -rows[n]["n"]):
        row = rows[name]
        for g in groups:
            lead = rows[g[0]]
            grey = row["tint"] < .15 and lead["tint"] < .15
            turn = abs((hue(row["body"]) - hue(lead["body"]) + 180) % 360 - 180)
            # Metal looks dark or bright by what it reflects; paint of another brightness is another paint.
            near = max(row["middle"], lead["middle"]) < 2.5 * min(row["middle"], lead["middle"])
            if (grey or row["tint"] > .3 and lead["tint"] > .3 and turn < 14) and near:
                g.append(name)
                break
        else:
            groups.append([name])
    out = {}
    for i, g in enumerate(groups):
        weight = np.array([rows[n]["n"] for n in g], float)
        mean = lambda key: sum(w * np.asarray(rows[n][key]) for w, n in zip(weight, g)) / weight.sum()
        if mean("tint") > .3:
            # Coloured bare metal lies between copper and brass, and a lamp mirrored in it keeps the colour. Everything else is paint.
            metal = 12 < hue(mean("body")) < 70 and mean("spread") > 3 and mean("shine") > .4 * mean("tint")
        else:
            # Grey paint and grey metal look alike in one picture; the bright one is taken for metal.
            metal = mean("middle") > .24
        votes = [given[n] for n in g if given.get(n) is not None]
        metal = bool(votes[0]) if votes else bool(metal)
        # The sharper a mirror, the smaller and brighter its lights stand out of the body.
        peak = float(np.average([min(rows[n]["top"] / rows[n]["middle"], 6) for n in g], weights=weight))
        if metal:
            # The brightest places are half the lamp, the dark ones half the room: the metal's own hue lies between.
            color = mean("bright") / mean("bright").max() + mean("body") / mean("body").max()
            color = .72 * color / color.max()
            rough = float(np.clip(.66 - .11 * peak, .18, .5))
        else:
            # What is seen of paint is its own colour and a little of the room mirrored in its gloss.
            color = np.maximum(mean("body") - .02, .3 * mean("body"))
            rough = float(np.clip(.65 - 1.2 * mean("top"), .25, .6))
        spec = dict(color="#" + "".join(f"{v:02X}" for v in code(color)), metallic=1 if metal else 0, roughness=round(rough, 2))
        out.update({n: (f"{'metal' if metal else 'paint'}_{i + 1}", spec) for n in g})
    return out


def marks(reading, folder, found):
    """Flat metal parts that carry a face of another stuff, such as a dial: a picture of their front, plain metal round the face, and on it the strokes.
    Light and shadow are taken out by what lies round each place. Strokes elsewhere are edges and reflections, which the shape itself gives."""
    from scipy import ndimage
    from scipy.spatial import ConvexHull
    image, masks = seen(reading, folder)
    out = {}
    if image is None:
        return out
    tint, luma = saturation(image), image @ LUMA
    turned = {p["id"] for p in reading["parts"] if "line" in p or "row" in p}
    for name, mask in masks.items():
        if name not in found or name in turned or mask.sum() < 4 * SMALL:
            continue
        key, spec = found[name]
        v, u = np.nonzero(mask)
        pad = 6
        y0, y1, x0, x1 = max(v.min() - pad, 0), min(v.max() + pad + 1, mask.shape[0]), max(u.min() - pad, 0), min(u.max() + pad + 1, mask.shape[1])
        own, light, sat, rgb = mask[y0:y1, x0:x1], luma[y0:y1, x0:x1], tint[y0:y1, x0:x1], image[y0:y1, x0:x1]
        inside = ndimage.distance_transform_edt(own)
        wide = 2 * inside.max()
        # Outside, the nearest pixel of the part goes on, so that its edge is no stroke.
        safe = inside > max(3, .03 * wide)
        if safe.sum() < SMALL:
            continue
        near = ndimage.distance_transform_edt(~safe, return_distances=False, return_indices=True)
        filled = light[tuple(near)]
        size = int(np.clip(.2 * wide, 9, 41)) | 1
        ratio = filled / np.maximum(ndimage.median_filter(filled, size), 1e-3)
        strokes = np.where(safe & (ratio < MARK), ratio, 1.)
        plain = linear([int(spec["color"][i:i + 2], 16) for i in (1, 3, 5)])
        paint, metal = np.ones((*own.shape, 3)) * plain, np.full(own.shape, float(spec["metallic"]))
        family = [m for m in found if found[m][0] == key and m != name and m in masks]
        face = np.zeros(own.shape, bool)
        if spec["metallic"] and saturation(plain) > .3 and family:
            others = np.any([masks[m] for m in family], axis=0)
            bins = np.linspace(0, 1, 21)
            where = np.digitize(luma[others], bins)
            curve = [np.median(tint[others][where == b]) if (where == b).sum() > 50 else np.nan for b in range(1, 21)]
            good = np.isfinite(curve)
            expect = np.interp(light, (bins[:-1] + .025)[good], np.array(curve)[good])
            face = ndimage.median_filter((expect - sat > FACE) & own, 7)
            face = ndimage.binary_closing(face, iterations=4) & own
            label, count = ndimage.label(face)
            if count:
                sizes = ndimage.sum(face, label, range(1, count + 1))
                face = np.isin(label, 1 + np.flatnonzero(sizes > .08 * own.sum()))
            if face.any():
                # Weaker signs count where they hang together with clear ones, unless they run over the whole part.
                more, _ = ndimage.label(ndimage.median_filter((expect - sat > .4 * FACE) & safe, 5))
                wider = np.isin(more, np.unique(more[face & (more > 0)]))
                if wider.sum() < .75 * own.sum():
                    face |= wider
                # The face goes on to its own edge; what is clearly metal inside it, such as a hub, stays metal.
                v, u = np.nonzero(face)
                hull = ConvexHull(np.c_[u, v])
                w = np.stack(np.meshgrid(np.arange(own.shape[1]), np.arange(own.shape[0])), 2) @ hull.equations[:, :2].T + hull.equations[:, 2]
                within = (w <= 0).all(2) & own
                bare = ndimage.binary_opening(ndimage.median_filter(expect - sat, 9) < .25 * FACE, iterations=3)
                face = within & ~bare
                paint[face], metal[face] = np.percentile(rgb[face], 75, axis=0), 0.
        if not face.any():
            continue
        strokes = np.where(face, strokes, 1.)
        share = float((strokes < 1).sum() / own.sum())
        paint = paint * strokes[..., None]
        rough = np.where(metal > .5, spec["roughness"], .55)
        surface = np.stack([np.ones_like(rough), rough, metal], 2)
        out[name] = dict(color=code(paint), surface=np.round(255 * surface).astype(np.uint8), box=[int(x0), int(y0), int(x1), int(y1)],
                         strokes_percent=round(100 * share, 2), face_percent=round(100 * float(face.sum() / own.sum()), 1))
    return out
