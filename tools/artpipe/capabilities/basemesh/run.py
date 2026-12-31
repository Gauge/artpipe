"""Bald, undressed drawings to one closed mesh with the figure's own face."""
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image
from scipy import ndimage

import model_registry
import spatial
from paths import runtime_path

from .plan import ANGLES, CLOTHES, EDGES, SHEET, validate

GREY = (235, 235, 235)
ALIKE = .8  # an enlarged head less like the one in the drawing is not used


def read(path, size):
    """The drawing on plain grey and its largest solid."""
    im = Image.open(path).convert("RGBA")
    if im.size != tuple(size):
        raise ValueError(f"{Path(path).name} is {im.size[0]}x{im.size[1]}, the camera says {size[0]}x{size[1]}")
    alpha = np.asarray(im)[..., 3]
    label, n = ndimage.label(alpha > 127)
    if not n or (alpha > 127).all():
        raise ValueError(f"{Path(path).name} needs the figure alone on transparency")
    mask = label == 1 + np.argmax(ndimage.sum(label > 0, label, range(1, n + 1)))
    ground = Image.new("RGBA", im.size, (*GREY, 255))
    return np.asarray(Image.alpha_composite(ground, im).convert("RGB")), mask


def read_alpha(path, size):
    im = Image.open(path)
    if im.size != tuple(size):
        raise ValueError(f"{Path(path).name} is {im.size[0]}x{im.size[1]}, the camera says {size[0]}x{size[1]}")
    return np.asarray(im.convert("RGBA"))[..., 3] > 127


class Finder:
    """Face, body and hand points of pictures, by MediaPipe beside ComfyUI."""

    def __init__(self, folder):
        from cutout import ml_python

        self.python, self.folder, self.turn = ml_python(), folder, 0
        weights = [runtime_path(c["path"]) for c in model_registry.resolve("mediapipe-figure")["components"]]
        self.models = weights[0].parent
        folder.mkdir(parents=True, exist_ok=True)

    def __call__(self, pictures):
        self.turn += 1
        files = {}
        for y, picture in pictures.items():
            files[y] = self.folder / f"{self.turn:02d}_{y:03d}.png"
            Image.fromarray(picture).save(files[y])
        out = self.folder / f"{self.turn:02d}.json"
        done = subprocess.run([str(self.python), "-B", str(Path(__file__).parent / "points.py"), str(self.models), str(out),
                               *map(str, files.values())], capture_output=True, text=True, timeout=600)
        if done.returncode:
            raise RuntimeError(f"The face finder stopped: {done.stderr.strip()[-400:]}")
        found = json.loads(out.read_text())
        return {y: found[str(f)] for y, f in files.items()}

    def faces(self, pictures):
        return {y: np.array(p["face"])[:468] for y, p in self(pictures).items() if "face" in p}


def board(columns):
    """One picture of columns (drawing or None, clay, painted): those with a drawing first, the others below them, so that no field stays empty."""
    rows = [list(row) for some in ([c for c in columns if c[0] is not None], [c[1:] for c in columns if c[0] is None]) for row in zip(*some)]
    wide, shape = max(map(len, rows)), rows[0][0].shape
    return np.concatenate([np.concatenate(row + [np.full(shape, GREY, np.uint8)] * (wide - len(row)), 1) for row in rows])


def sheet(common, points, clay, painted, camera, cameras, drawings, dest):
    """Eight angles in clay and in colour below the drawings, and the head large, also from above and below."""
    from .face import head_box
    from .view import draw
    size, columns = (camera.size[0] // 2, camera.size[1] // 2), []
    for y in range(0, 360, 45):
        drawing = np.asarray(Image.fromarray(drawings[y]).resize(size, Image.LANCZOS)) if y in drawings else None
        columns.append((drawing, *(draw(look, cameras.get(y) or camera.turned(y), (0, 0, *camera.size), size[0], soft=True)[0] for look in (clay, painted))))
    Image.fromarray(board(columns)).save(dest / "sheet.png")
    columns = []
    for y, tilt in ((0, None), (45, None), (90, None), (180, None), (315, None), (20, 18), (-20, -15)):
        eye = (cameras.get(y) or camera.turned(y)) if tilt is None else camera.turned(y, tilt, points[common.head > .9][:, 1].mean())
        box = head_box(common, points, eye, .12)
        im = Image.fromarray(drawings[y]).crop([round(v) for v in box]).resize((520, 520), Image.LANCZOS) if y in drawings else None
        columns.append((None if im is None else np.asarray(im), *(draw(look, eye, box, 520, soft=True)[0] for look in (clay, painted))))
    Image.fromarray(board(columns)).save(dest / "head.png")


def grounded(picture):
    """The plain ground around a drawing in the grey of the sheet."""
    rim = np.concatenate([picture[0], picture[:len(picture) // 3, 0], picture[:len(picture) // 3, -1]]).astype(int)
    label, _ = ndimage.label(np.abs(picture.astype(int) - np.median(rim, 0)).max(2) < 14)
    ground = np.isin(label, np.setdiff1d(np.unique(np.r_[label[0], label[:, 0], label[:, -1]]), [0]))
    picture = picture.copy()
    picture[ndimage.binary_dilation(ground)] = GREY
    return picture


def closeups(common, points, step, resolve, cameras, drawings):
    """The enlarged drawings of the head and the part of the sheet's picture each one shows."""
    from .colour import located
    from .face import head_box

    out = {}
    for name, y in ANGLES.items():
        if step.get("head_" + name):
            im = Image.open(resolve(step["head_" + name])).convert("RGBA")
            im.thumbnail((1024, 1024), Image.LANCZOS)
            im = grounded(np.asarray(Image.alpha_composite(Image.new("RGBA", im.size, (*GREY, 255)), im).convert("RGB")))
            box, alike = located(im, drawings[y], head_box(common, points, cameras[y], .12))
            print(f"head_{name}: {alike:.2f} like the head in the drawing" + ("" if alike >= ALIKE else ", too little, left out"))
            if alike >= ALIKE:
                out[y] = im, box
    return out


def run(step, dest, resolve, render):
    from capabilities.charbase import outline, raster
    from . import colour, depth, face, figure, grown, lens, marks, parts, shade
    from .common import LAYOUT, common as shared
    from .view import Camera, placed

    validate(step)
    data = json.loads(Path(resolve(step["camera"])).read_text())
    given = {y: resolve(step[name]) for name, y in ANGLES.items() if step.get(name)}
    drawings, masks = {}, {}
    for y, path in sorted(given.items()):
        drawings[y], masks[y] = read(path, data["picture_size"])

    def cameras(sheet):
        return {y: Camera(sheet, y) for y in given}
    common, finder = shared(), Finder(dest / "points")
    found = finder(drawings)
    if "face" not in found[0] or "body" not in found[0]:
        raise ValueError("No face or body was found in the front drawing. Check that it shows one whole figure from the front.")
    dressed_front = finder({0: read(resolve(step["sheet_front"]), data["picture_size"])[0]})[0] if step.get("sheet_front") else None
    first_rows = grown.drawn(found[0], masks[0], Camera(data, 0), step["words"], step["age"], dressed_front)
    if not all(r["good"] for r in first_rows):  # no shape is made of such a drawing
        spatial.write_json(dest / "check.json", dict(good=False, rows=first_rows, look=grown.look(first_rows, step["age"])))
        raise ValueError("The front drawing does not have the build of a grown person and has to be drawn again: "
                         + "; ".join(f"{r['what']} is {r['value']}, limit {r['limit']}" for r in first_rows if not r["good"]))
    clothes = {y: [read_alpha(resolve(p), data["picture_size"]) for p in step[name]] for name, y in CLOTHES.items() if step.get(name)}
    room, neck, crotch = [], None, None
    if clothes:  # the bare side drawing says little about how deep the body is
        joint = np.array(found[0]["body"])[:, 1]
        neck, crotch, knee = (cameras(data)[0].height_at(joint[[k, k + 1]].mean()) + more for k, more in ((11, .02), (23, -.06), (25, 0)))
        before = drawings
        drawings, masks, room = depth.corrected(drawings, masks, cameras(data), clothes, neck, crotch, knee)
        fresh = {y: d for y, d in drawings.items() if d is not before[y]}
        if fresh:
            first, found = found, {**found, **finder(fresh)}
            for y in fresh:  # stretching a row widens the hand in it, so the hands only go along
                near = 15 if y == 90 else 16
                if "body" in found[y] and "body" in first[y]:
                    gone = found[y]["body"][near][0] - first[y]["body"][near][0]
                    found[y]["hands"] = [{**h, "points": [[p[0] + gone, *p[1:]] for p in h["points"]]} for h in first[y]["hands"]]
    for y in {90, 270} & set(drawings):  # what the sides are measured against from here on
        Image.fromarray(np.dstack([drawings[y], masks[y].astype(np.uint8) * 255])).save(dest / f"side_{y:03d}.png")
    points, joints, away = figure.fit(common, cameras(data), masks, found, step["words"], step["age"], print)
    _, notes, bad = placed(data, points, common.quads, masks)
    if {90, 270} <= set(bad):
        raise ValueError(f"Both sides have to be drawn again. 90: {notes[90]}. 270: {notes[270]}")
    if bad:
        print("Left out:", *(f"{y}: {notes[y]}" for y in bad), sep="\n  ")
        masks = {y: m for y, m in masks.items() if y not in bad}
        points, joints, away = figure.fit(common, cameras(data), masks, found, step["words"], step["age"], print)
    body = None
    if step.get("body"):  # only the head, the neck and the hands are new
        beside = Path(resolve(step["body"])).with_suffix(".npz")
        if not beside.is_file():
            raise ValueError(f"body needs the {beside.name} of the same basemesh step beside it")
        with np.load(beside, allow_pickle=False) as old:
            if not {"points", "piece", "joint_places"} <= set(old.files) or (old["piece"] == 0).sum() != len(points):
                raise ValueError("body has to come from an earlier basemesh step")
            body = old["points"][old["piece"] == 0].astype(float), old["joint_places"].astype(float)
        points, joints = figure.kept(common, points, joints, *body, trunk=step.get("body_parts") == "limbs")
    corrected = placed(data, points, common.quads, masks)[0]
    look = face.iris(np.array(found[0]["face"]), Camera(data, 0), drawings[0], face.eyes(common, points)[0])
    faces = {y: np.array(p["face"])[:468] for y, p in found.items() if "face" in p and y in (0, 45, 315) and y in masks}
    outlines = {y: m for y, m in masks.items() if y % 90 == 0}
    fit = face.FaceFit(common, points, {y: c for y, c in cameras(corrected).items() if y in {*faces, *outlines}}, faces, outlines,
                       look, finder.faces, drawings[0])
    still, points = points, fit.solve(print)
    # The head is shaped and painted from where each drawing of the head stands.
    marked = np.array(found[0]["face"])
    fitted = {**cameras(corrected), **fit.cameras}
    heads = closeups(common, points, {k: v for k, v in step.items() if ANGLES.get(k[5:]) in masks}, resolve, fitted, drawings)
    near = {y: heads.get(y) or colour.enlarged(drawings[y], face.head_box(common, points, fitted[y], .12)) for y in fit.cameras if y in (0, 90, 270)}
    sides = {y: fit.lines[y][0] for y in (90, 270) if y in fit.lines}
    points = shade.face(common, points, fit.cameras, near, print, fit.jaw_places(points), masks[0], sides, fit.lines)
    if body and step.get("body_parts") != "limbs":
        points = figure.kept(common, points, joints, still, joints, hands=False)[0]
    wide_open, dark = face.outer_corners(marked[:468], drawings[0])
    look = (*look[:3], dark)
    pieces, balls = parts.assemble(common, points, fit.cameras[0], marked[[473, 468], :2], wide_open,
                                  form=lambda p: shade.profile(common, p, fit.cameras, sides))
    points = pieces["skin"][0]
    corrected, late, worse = placed(data, points, common.quads, masks)
    notes, left_out = {**late, **{y: notes[y] for y in bad}}, sorted({*bad, *worse})
    masks = {y: m for y, m in masks.items() if y not in left_out}
    views = cameras(corrected)
    more = None
    if step.get("sheet_front") and step.get("clothes_front"):  # what is drawn on the face of the dressed figure, such as a scar, counts
        layers = [np.asarray(Image.open(resolve(p)).convert("RGBA")) for p in step["clothes_front"]]
        more = marks.missing(read(resolve(step["sheet_front"]), data["picture_size"])[0], drawings[0], marked[:468], layers)
        if more:
            print("Lines of the face taken from the dressed drawing")
    shown = None
    if step.get("sheet_front") and step.get("clothes_front"):  # forearms and neck the clothes leave free are skin
        sides_ = {y: (a, b) for y, a, b in ((0, "sheet_front", "clothes_front"), (180, "sheet_back", "clothes_back")) if y in views and step.get(a) and step.get(b)}
        shown = marks.uncovered(common, points, joints, views, {y: read(resolve(step[a]), data["picture_size"])[0] for y, (a, _) in sides_.items()},
                                {y: [np.asarray(Image.open(resolve(p)).convert("RGBA")) for p in step[b]] for y, (_, b) in sides_.items()},
                                np.median([drawings[0][int(v), int(u)] for u, v in marked[[50, 280, 101, 330, 151], :2]], 0))
    skin, tones = colour.paint(common, points, balls, {**views, **fit.cameras}, {y: drawings[y] for y in masks},
                               {y: h for y, h in heads.items() if y in masks}, dest / "colour", found=marked[:468], more=more, free=shown)
    Image.fromarray(skin).save(dest / "skin.png")
    parts.write(common, pieces, balls, joints, look, dest, skin)
    clay, painted = parts.coloured(pieces, look), parts.coloured(pieces, look, common, skin)
    parts.render(painted, views, dest, data["picture_size"])
    sheet(common, points, clay, painted, views[0], views, drawings, dest)
    rows = parts.check(common, pieces, views, masks, fit.history[-1], tones, joints)
    places = fit.jaw_places(points)
    rows += shade.jaw_rows(common, points, fit.cameras, near, places, masks[0])
    fields = colour.grid(common, points, raster.normals(points, common.tris), fit.cameras[0], *near[0], skin, marked[:468])
    known = np.array([v for v in fields if v])
    rows += [dict(what=f"{name} of the painted face against the front, worst of its 30 fields", value=round(float(np.abs(known[:, part]).max()), 1), limit=most,
                  good=bool(np.abs(known[:, part]).max() <= most)) for name, part, most in (("brightness", slice(0, 1), 5), ("colour", slice(1, 3), 4))]
    if step.get("sheet_front"):
        wide, high = data["picture_size"]
        own, hit = colour.unlit(common, points, raster.normals(points, common.tris), fit.cameras[0], (0, 0, wide, high), (3 * wide, 3 * high), skin)
        own[~hit] = drawings[0].repeat(3, 0).repeat(3, 1)[~hit]
        layers = [np.asarray(Image.open(resolve(p)).convert("RGBA")) for p in step.get("clothes_front", ())]
        lines = marks.strange(read(resolve(step["sheet_front"]), data["picture_size"])[0], drawings[0],
                              own.reshape(high, 3, wide, 3, 3).mean((1, 3)), hit[1::3, 1::3], marked[:468], layers)
        rows.append(dict(what="lines painted on the face that the dressed sheet does not have", value=len(lines), limit=0, good=not lines, places=lines))
    rows += first_rows + grown.rows(common, points, joints, step["words"], step["age"], None if body else away, grown.waist_drawn(common, points, joints, views, masks))
    if room:
        arms = figure.weight_of(common, ("upperarm", "lowerarm", "hand", "thumb", *figure.FINGERS)) > .5  # they hang beside the trunk
        trunk = common.quads[~arms[common.quads].any(1)]
        own = {y: outline.silhouette(views[y](points)[0], trunk, masks[y].shape) for y in {90, 270} & set(masks)}
        for name, both, most in zip(("chest or belly", "back"), depth.left(own, views, clothes, neck, crotch), (depth.MOST, depth.FAR)):
            if both:  # behind, a shirt may hang loose
                least, wide = (round(v * 1000, 1) for v in both)
                rows += [dict(what=f"least room between {name} and close clothes, mm", value=least, limit=depth.LEAST * 1000, good=least >= depth.LEAST * 1000),
                         dict(what=f"most room between {name} and close clothes, mm", value=wide, limit=most * 1000, good=wide <= most * 1000)]
    seen = None
    if step.get("sheet_front"):  # garments are placed through the camera of the dressed sheet, not through those of the bare drawings
        size = data["picture_size"]
        dressed = {y: read_alpha(resolve(step[name]), size) for name, y in SHEET.items()}
        cut = {y: [read_alpha(resolve(p), size) for p in step.get(name) or ()] for name, y in EDGES.items()}
        shared_lens, seen = lens.solved(data, points, common.spots(points)[lens.NOSE], dressed, cut)
        rows += lens.check(shared_lens, seen)
        shared_lens["base_views"] = {str(y): corrected["views"][str(y)] for y in sorted(given)}
        corrected = shared_lens
    spatial.write_json(dest / "camera.json", corrected)
    spatial.write_json(dest / "check.json", dict(good=all(r["good"] for r in rows), rows=rows, look=grown.look(rows, step["age"]), course=fit.history, sheet=seen, room=room, fields=fields,
                                                 drawings={str(y): n for y, n in notes.items()}))
    spatial.write_json(dest / "step.json", dict(layout=LAYOUT, left_out=[f"{y:03d}" for y in left_out]))
    if not all(r["good"] for r in rows):
        print("Not good:", *(f"{r['what']} {r['value']} (limit {r['limit']})" for r in rows if not r["good"]), sep="\n  ")
    return dest / "model.glb"
