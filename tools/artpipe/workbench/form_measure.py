"""Where does each part of a model leave its place in the pictures? Compares borders of named parts, inner ones too.

    python form_measure.py FORM.json MODEL.glb --out measure.jpg

Every row names a part, a view, a pixel and by how many millimetres its border is off there: `missing` where the sheet shows it and
the model does not, `extra` where the model stands out, `beside` where another part takes its place. Worst first."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from workbench.output_paths import unused
from capabilities.retexture.raster import nearest_faces
from workbench import fit_check, form_views
from workbench.sides import Scene


def owners(scene, regions, views=None):
    """The part of each pixel in the model as an index into the form's parts, -1 beside it."""
    order = np.array([regions.names.index(n) if n in regions.names else -1 for n in scene.names] + [-1])
    out = {}
    for name in views or regions.shots:
        cam = regions.shots[name].cam
        xy, depth = cam.project(scene.points)
        face = nearest_faces(xy, scene.faces, depth, cam.size)
        out[name] = order[np.where(face >= 0, scene.owner[face], -1)]
    return out


def shapes(wrong, least):
    """Connected places thicker than `least` pixels: (mask box, mask, thickness, length)."""
    deep = form_views.inside(wrong)
    core, n = ndimage.label(deep * 2 > least, np.ones((3, 3)))
    for at in ndimage.find_objects(core):
        own = core[at] > 0
        thick = 2 * float(deep[at][own].max())
        ys, xs = np.nonzero(own)
        k = deep[at][ys, xs].argmax()
        long = float(np.hypot(*np.ptp([ys, xs], axis=1))) + thick
        yield (at[1].start + int(xs[k]), at[0].start + int(ys[k])), thick, long


def compare(regions, scene, own=None, *, least=2.2):
    """All rows, worst first. `least` is the smallest offset in pixels: a sheet is not registered better than one or two."""
    own = own or owners(scene, regions)
    rows, named = [], np.isin(np.arange(len(regions.names) + 1), [i for marks in regions.seeds.values() for i in marks])
    looks = np.array([*(regions.looks[n] for n in regions.names), -1])
    for name, shot in regions.shots.items():
        got, label, mm = own[name], regions.label[name], 1 / shot.cam.scale
        near = form_views.nearest(got >= 0) if (got >= 0).any() else None
        low = least if shot.whole else least * 3
        masks = {"missing": (shot.alpha > .9) & (got < 0), "extra": (shot.alpha < .1) & (got >= 0)}
        if shot.whole:
            # Between two parts of one material the pictures show no sure border.
            masks["beside"] = (label >= 0) & (got >= 0) & (looks[label] != looks[got]) & shot.solid & named[label] & named[got]
        for kind, mask in masks.items():
            for (x, y), thick, long in shapes(mask, low * (1.6 if kind == "beside" else 1)):
                i = label[y, x] if kind != "extra" else got[y, x]
                j = got[y, x] if kind == "beside" else -1
                if i < 0 and near is not None:
                    i = got[near[0][y, x], near[1][y, x]]
                rows.append({"part": regions.names[i] if i >= 0 else None, "view": name, "pixel": [x, y], "kind": kind, "mm": round(thick * mm, 2),
                             "long_mm": round(long * mm, 1), **({"taken_by": regions.names[j]} if j >= 0 else {}),
                             # a border inside the outline is only as sure as the division of the picture
                             "weight": thick * mm * np.sqrt(long * mm) * (1 if kind != "beside" else .45 if {i, j} <= set(regions.seeds[name]) else .15)})
    rows.sort(key=lambda r: -r["weight"])
    return rows


def share(regions, own, views=None, *, rounded=True):
    """The outline difference of the whole model in every whole view, in percent of the joined area."""
    out = {}
    for n in own if views is None else views:
        shot = regions.shots[n]
        if shot.whole:
            mask = own[n] >= 0
            error = 100 * float((shot.solid ^ mask).sum()) / max(1, (shot.solid | mask).sum())
            out[n] = round(error, 3) if rounded else error
    return out


def lines(regions, scene, views=None):
    """The borders of a model against the lines in the pictures, by `fit_check.py`: {view: (places, share that fits, share without a
    line)}. This sees what an outline hides, such as the rim of a channel. The division of the pictures plays no part in it."""
    tri, out = scene.points[scene.faces].astype(float), {}
    for name in views or [n for n, s in regions.shots.items() if s.whole]:
        shot = regions.shots[name]
        size = (shot.solid.shape[1], shot.solid.shape[0])
        own, far, face = fit_check.drawn(shot.cam, tri, scene.owner, size)
        found, _, told = fit_check.compared(shot.cam, own, far, face, np.asarray(shot.rgb, float) / 255, shot.alpha, tri, scene.names)
        out[name] = found, told["fit"], told["no_edge"]
    return out


def page(regions, scene, rows, path, px=300):
    """For each row a crop of the sheet, the borders over it (red missing, blue extra, green borders of parts) and the model in clay."""
    tiles, cache = [], {}
    for n, r in enumerate(rows, 1):
        shot = regions.shots[r["view"]]
        if r["view"] not in cache:
            cache[r["view"]] = scene.seen(shot.cam, shot.cam.size, 1)
        clay, own = cache[r["view"]]
        half = int(np.clip(max(r["long_mm"] * .8, r["mm"] * 5) * shot.cam.scale, 45, 380))
        x, y = r["pixel"]
        pic = (shot.rgb * shot.alpha[..., None] + 236 * (1 - shot.alpha[..., None])).astype("u1")
        over, got = (pic * .5 + 118).astype("u1"), own >= 0
        over[shot.solid & ~got], over[got & ~shot.solid] = (255, 0, 0), (0, 0, 255)
        line = np.zeros_like(got)
        line[1:] |= own[1:] != own[:-1]
        line[:, 1:] |= own[:, 1:] != own[:, :-1]
        over[line & got & shot.solid] = 0, 140, 0
        tile = Image.new("RGB", (3 * px + 8, px + 16), (255,) * 3)
        for k, im in enumerate((pic, over, clay)):
            tile.paste(Image.fromarray(im).crop((x - half, y - half, x + half, y + half)).resize((px, px), Image.Resampling.NEAREST), (k * (px + 4), 16))
        ImageDraw.Draw(tile).text((2, 2), f"{n}. {r['part']}: {r['kind']} {r['mm']} mm, {r['view']} {r['pixel']}", (0, 0, 0))
        tiles.append(tile)
    if not tiles:
        return False
    across = 2 if len(tiles) > 1 else 1
    w, h = tiles[0].size
    out = Image.new("RGB", (across * (w + 6), -(-len(tiles) // across) * (h + 6)), (255,) * 3)
    for i, t in enumerate(tiles):
        out.paste(t, (i % across * (w + 6), i // across * (h + 6)))
    out.save(path, quality=88)
    return True


def main(argv=None):
    from workbench.form import FormError, read, told
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("form", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--top", type=int, default=6)
    args = parser.parse_args(argv)
    try:
        unused(args.out)
        form, _, sheet = read(args.form)
        regions, scene = form_views.Regions(form, sheet), Scene(args.model)
        own = owners(scene, regions)
        rows = compare(regions, scene, own)
        page(regions, scene, rows[:args.top], args.out)
    except FormError as e:
        print(json.dumps(told(e)))
        return 1
    except (OSError, ValueError) as e:
        print(json.dumps({"ok": False, "error": str(e)}))
        return 1
    drop = lambda r: {k: v for k, v in r.items() if k != "weight"}
    print(json.dumps({"ok": True, "outline_pct": share(regions, own), "found": len(rows), "worst": [drop(r) for r in rows[:args.top]], "picture": str(args.out)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
