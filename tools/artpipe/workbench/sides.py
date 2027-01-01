"""One sheet: the picture, the model through the same camera, its edges over the picture, and the model from all sides.

    python sides.py MODEL.glb SHEET.png [--views VIEWS.json] [--close PART[,PART...] ...] [--dressed] [--px 360]

With maps on the model `--dressed` shows them under a plain light. With VIEWS.json the answer names the colour each part has in the
picture, light and shadow included: the start for a material, not its truth. VIEWS.json is what `sight.py solve` writes. Every part has a colour of its own, so what belongs together is plain to see.
`--near` looks at one part from close by instead. Takes seconds, on the processor and without Blender: use it after every step.
"""
import argparse
from copy import deepcopy
import colorsys
import io
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")        # on a full machine large pages cost more than the work itself

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy import ndimage

from workbench.output_paths import unused
from capabilities.retexture.mesh import to_linear, to_srgb
from capabilities.retexture.raster import nearest_faces
from workbench.posed import Model
from workbench.sight import Sight, from_glb, object_of

ROUND = [(yaw, 10) for yaw in range(0, 360, 45)] + [(0, 89.9), (0, -89.9)]
PAPER = 236


def light_surface(color, rough, metal, normal, light, view):
    """Plain diffuse and specular preview for a unit light and view direction."""
    half = light + view
    half /= np.maximum(np.linalg.norm(half, axis=-1, keepdims=True), 1e-9)
    lit = np.clip(normal @ light, 0, 1)[:, None]
    shine = np.clip((normal * half).sum(1), 0, 1)[:, None] ** (2 + 64 * (1 - rough) ** 2)
    diffuse = color * (.42 + .85 * lit) * (1 - .18 * metal)
    specular = shine * (.12 + .88 * (1 - rough)) * (.04 * (1 - metal) + color * metal)
    return np.clip(diffuse + specular, 0, 1)


class Scene:
    def __init__(self, path):
        parts = {n: (from_glb(p), f) for n, (p, f) in Model(path).parts.items() if len(f)}
        self.names, start = list(parts), np.cumsum([0, *(len(p) for p, _ in parts.values())])
        self.points = np.concatenate([p for p, _ in parts.values()])
        self.faces = np.concatenate([f + s for (_, f), s in zip(parts.values(), start)])
        self.owner = np.repeat(np.arange(len(parts)), [len(f) for _, f in parts.values()])
        way = np.cross(*(self.points[self.faces[:, i]] - self.points[self.faces[:, 0]] for i in (1, 2)))
        self.way = way / np.maximum(np.linalg.norm(way, axis=1), 1e-300)[:, None]
        self.maps, self.uv, self.normal = None, None, None
        self.color = np.array([colorsys.hsv_to_rgb(i * .381966 % 1, .38, .92) for i in range(len(parts))])

    def dress(self, path):
        """Colours from the shared maps that finish.py writes."""
        model = Model(path)
        doc, uv, normal = model.doc, [], []
        for name in self.names:
            prims = [p for n in doc["nodes"] if n.get("name") == name and "mesh" in n for p in doc["meshes"][n["mesh"]]["primitives"]]
            if not prims or any("TEXCOORD_0" not in p["attributes"] for p in prims):
                raise ValueError(f"{path}: {name} has no place in a texture")
            uv += [model.read(p["attributes"]["TEXCOORD_0"]) for p in prims]
            normal += [from_glb(model.read(p["attributes"]["NORMAL"]).astype(float)) / 1000 for p in prims]
        textures = doc.get("textures", [])
        shared = {json.dumps(texture, sort_keys=True): i for i, texture in enumerate(textures)}
        rows = set()
        for material in doc.get("materials", []):
            look = deepcopy({k: v for k, v in material.items() if k != "name"})
            pbr = look.get("pbrMetallicRoughness", {})
            if "baseColorTexture" not in pbr:
                continue
            for table, fields in ((pbr, ("baseColorTexture", "metallicRoughnessTexture")),
                                  (look, ("normalTexture", "occlusionTexture", "emissiveTexture"))):
                for field in fields:
                    if field in table:
                        tex = table[field]
                        tex["index"] = shared[json.dumps(textures[tex["index"]], sort_keys=True)]
            rows.add(json.dumps(look, sort_keys=True))
        if len(rows) != 1:
            raise ValueError(f"{path}: --dressed needs shared maps and material settings")
        look = json.loads(rows.pop())
        read = lambda t: Image.open(io.BytesIO(model.data[(v := doc["bufferViews"][doc["images"][doc["textures"][t["index"]]["source"]]["bufferView"]]).get("byteOffset", 0):][:v["byteLength"]])).convert("RGB")
        pbr = look["pbrMetallicRoughness"]
        color = to_linear(np.asarray(read(pbr["baseColorTexture"]), float) / 255)
        color *= pbr.get("baseColorFactor", [1., 1., 1., 1.])[:3]
        pixels = lambda texture: np.asarray(read(texture).resize(color.shape[1::-1]), float) / 255
        properties = pbr.get("metallicRoughnessTexture")
        rough_metal = pixels(properties)[..., 1:] if properties else np.ones((*color.shape[:2], 2))
        rough_metal *= (pbr.get("roughnessFactor", 1), pbr.get("metallicFactor", 1))
        shade = look.get("occlusionTexture") or properties
        ao = .35 + .65 * pixels(shade)[..., :1] if shade else np.ones((*color.shape[:2], 1))
        self.maps = np.concatenate((color * ao, rough_metal), axis=2)
        self.uv, self.normal = np.concatenate(uv), np.concatenate(normal)

    def worn(self, xy, depth, face, hit, cam, w):
        """The mapped colour of each pixel that shows a face, under one light from above."""
        at = np.flatnonzero(hit)
        f = self.faces[face.ravel()[at]]
        a, b, c = (xy[f[:, i]] for i in range(3))
        p = np.column_stack((at % w, at // w)) + .5
        cross = lambda u, v: u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
        area = cross(b - a, c - a)
        area = np.where(np.abs(area) < 1e-12, 1e-12, area)
        share = np.column_stack((cross(b - p, c - p), cross(c - p, a - p), cross(a - p, b - p))) / area[:, None]
        if cam.distance:                                # towards the horizon a texture runs closer together
            share = share * -depth[f]
            share /= share.sum(1, keepdims=True)
        mix = lambda v: (v[f] * share[..., None]).sum(1)
        u, v = (mix(self.uv) % 1).T
        sample = self.maps[np.minimum((v * self.maps.shape[0]).astype(int), self.maps.shape[0] - 1),
                           np.minimum((u * self.maps.shape[1]).astype(int), self.maps.shape[1] - 1)]
        color, rough, metal = sample[:, :3], sample[:, 3:4], sample[:, 4:5]
        n = mix(self.normal)
        n /= np.maximum(np.linalg.norm(n, axis=1), 1e-9)[:, None]
        light = cam.back * .6 + cam.up * .7 - cam.right * .5
        light /= np.linalg.norm(light)
        view = cam.back if not cam.distance else cam.at + cam.back * cam.distance - mix(self.points)
        view = view / np.linalg.norm(view, axis=-1, keepdims=True)
        return to_srgb(light_surface(color, rough, metal, n, light, view))

    def seen(self, cam, size, fine=2):
        """(picture, which part lies at each pixel or -1)."""
        w, h = size[0] * fine, size[1] * fine
        xy, depth = cam.project(self.points)
        face = nearest_faces(xy * fine, self.faces, depth, (w, h))
        face = np.asarray(face[0] if isinstance(face, tuple) else face).reshape(h, w)
        way = np.where((self.way @ cam.back)[:, None] < 0, -self.way, self.way)
        light = cam.back * .7 + cam.up * .6 - cam.right * .4
        tone, hit = .35 + .65 * np.clip(way @ (light / np.linalg.norm(light)), 0, 1), face >= 0
        image, own = np.full((h, w, 3), PAPER / 255), np.where(hit, self.owner[face], -1)
        if self.maps is None:
            image[hit] = self.color[own[hit]] * tone[face[hit]][:, None]
            image[edges(own)] = .1
        else:
            image[hit] = self.worn(xy * fine, depth, face, hit, cam, w)
        return (image.reshape(size[1], fine, size[0], fine, 3).mean((1, 3)) * 255).astype("u1"), own[::fine, ::fine]


def edges(own):
    out = np.zeros(own.shape, bool)
    out[:, 1:] |= own[:, 1:] != own[:, :-1]
    out[1:] |= own[1:] != own[:-1]
    return out


def colours(picture, own, names):
    """The usual colour of each part in the picture, away from its rim."""
    out, a = {}, np.asarray(picture.convert("RGB"))
    for i, name in enumerate(names):
        inner = ndimage.binary_erosion(own == i, iterations=2)
        if inner.sum() >= 40:
            out[name] = "#%02x%02x%02x" % tuple(int(v) for v in np.median(a[inner], 0))
    return out


def views_of(scene, parts, turns, px):
    faces = scene.faces[np.isin(scene.owner, [scene.names.index(name) for name in parts])] if parts else scene.faces
    points = scene.points[np.unique(faces)]
    middle = (points.min(0) + points.max(0)) / 2
    reach = np.linalg.norm(points - middle, axis=1).max()
    return [(Image.fromarray(scene.seen(Sight(y, p, 0, px * .47 / reach, middle, (px / 2, px / 2)), (px, px))[0]),
             f"{', '.join(parts)} · yaw {y:g} pitch {p:g}" if parts else f"yaw {y:g} pitch {p:g}") for y, p in turns]


def registered_sheet(model, out, views, px, *, grey_reference=False):
    """Compare each registered photograph with a colour preview and a clay render."""
    from workbench.check_surface import Surface, picture, registered_details
    from workbench.sheet_render import sun_for

    path = Path(views)
    doc = json.loads(path.read_text())
    entries = [(view, False, False) for view in doc["views"] if view.get("reference", True)]
    entries += [(entry, True, grazing) for pair in registered_details(doc)
                for entry, grazing in zip(pair, (False, True))]
    if not entries:
        raise ValueError("registered comparison needs at least one reference")
    if px < 32:
        raise ValueError("registered comparison needs at least 32 pixels per panel")
    surface = Surface(model)
    rows = []
    recorded_lights = 0
    for entry, detail, grazing in entries:
        cam, rgba = picture(path.parent, entry, px * 2 if detail else px)
        reference = Image.new("RGB", cam.size, (PAPER,) * 3)
        raw = Image.fromarray(rgba)
        reference.paste(raw.convert("RGB"), mask=raw.getchannel("A"))
        faces, weights, _ = surface.rasterize(cam, cam.size)
        hit = faces >= 0
        base, rm, _, normals, _, _ = surface.samples(faces[hit], weights[hit])
        if cam.distance:
            shown = (surface.position[faces[hit]] * weights[hit, :, None]).sum(1)
            eye = cam.at + cam.back * cam.distance - shown
            eye /= np.linalg.norm(eye, axis=1, keepdims=True)
        else:
            eye = cam.back
        try:
            direction = sun_for(entry.get("lighting", doc.get("lighting", {})), entry.get("lighting_role", "views"))
        except (KeyError, TypeError, ValueError):
            direction = (-.9, .07, .22) if grazing else (-.22, .4, .88)
        else:
            recorded_lights += 1
        light = np.array(direction) @ np.stack((cam.right, cam.up, cam.back))
        light /= np.linalg.norm(light)
        neutral = np.full_like(base, .58)
        diffuse = np.full_like(rm[:, :1], .55)
        geo = surface.mesh_normals(faces[hit], weights[hit])
        gray = light_surface(neutral, diffuse, np.zeros_like(diffuse), geo, light, eye)
        colour = light_surface(base, rm[:, :1], rm[:, 1:], normals, light, eye)
        if not grazing:
            colour = .65 * colour + .35 * base
            gray = .65 * gray + .35 * neutral
        panels = [reference]
        for values in (colour, gray):
            panel = np.full((*hit.shape, 3), PAPER, dtype=np.uint8)
            panel[hit] = np.round(values * 255).astype(np.uint8)
            panels.append(Image.fromarray(panel))
        if grey_reference:
            panels.insert(2, ImageOps.grayscale(reference).convert("RGB"))
        rows.append((entry.get("name", Path(entry["image"]).stem), panels))

    labels = ["Reference", "Model in colour", "Model in grey"]
    if grey_reference:
        labels.insert(2, "Reference in greyscale")
    widest = max(panels[0].width for _, panels in rows)
    header = 20
    paper = Image.new("RGB", (widest * len(labels), sum(panels[0].height + header for _, panels in rows)), (PAPER,) * 3)
    draw, y = ImageDraw.Draw(paper), 0
    for name, panels in rows:
        for i, (label, panel) in enumerate(zip(labels, panels)):
            x = i * widest
            draw.text((x + 4, y + 3), f"{name} | {label}", fill=(0, 0, 0))
            paper.paste(panel, (x + (widest - panel.width) // 2, y + header))
        y += header + panels[0].height
    unused(out)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    paper.save(out)
    return {"ok": True, "file": str(out), "views": len(doc["views"]), "rows": len(rows),
            "rows_with_recorded_sun": recorded_lights}


def sheet(model, out, views=None, near=None, turns=None, px=360, dressed=False, *, crop=None, close=()):
    scene, tiles, told = Scene(model), [], {}
    if crop is not None and (not views or near):
        raise ValueError("--crop needs --views and cannot be used with --near")
    if close and (near or crop is not None):
        raise ValueError("--close adds to the overview; use it without --near or --crop")
    if dressed:
        scene.dress(model)
    if near and near not in scene.names:
        raise ValueError(f"{model} has no part {near}. It has: {', '.join(scene.names)}")
    for group in close:
        if missing := set(group) - set(scene.names):
            raise ValueError(f"{model} has no parts named {', '.join(sorted(missing))}")
    if views and not near:
        view = json.loads(Path(views).read_text())["views"][0]
        no_outline = None
        with Image.open(Path(views).parent / view["image"]) as source:
            try:
                picture = Image.fromarray(object_of(source))
                cut = np.asarray(picture)[..., 3] > 127
            except ValueError as error:
                picture = source.convert("RGBA")
                cut, no_outline = None, str(error)
        alpha = picture.getchannel("A")
        flat = Image.new("RGB", picture.size, (PAPER,) * 3)
        flat.paste(picture.convert("RGB"), mask=alpha if cut is not None else None)
        shot, own = scene.seen(Sight.read(view, picture.size), picture.size, 1)
        line = edges(own)
        for _ in range(max(1, round(max(picture.size) / 900))):
            line = line | np.roll(line, 1, 0) | np.roll(line, 1, 1)
        over = np.asarray(flat).copy()
        over[line] = (255, 235, 0)
        y, x = np.nonzero((own >= 0) | (cut if cut is not None else False))
        if not len(x):
            raise ValueError("the camera does not see the model: check that both use the same unit and zero point")
        rim = .1 * max(np.ptp(x), np.ptp(y)) + 2                        # the piece of the picture that holds the model
        piece = crop if crop is not None else tuple(int(v) for v in (
            max(0, x.min() - rim), max(0, y.min() - rim), min(picture.width, x.max() + rim), min(picture.height, y.max() + rim)))
        if not (0 <= piece[0] < piece[2] <= picture.width and 0 <= piece[1] < piece[3] <= picture.height):
            raise ValueError("--crop needs a nonempty rectangle inside the reference")
        grow = min(1.5 * px / (piece[3] - piece[1]), 5 * px / 3 / (piece[2] - piece[0]))
        big = (round((piece[2] - piece[0]) * grow), round((piece[3] - piece[1]) * grow))
        tiles.append([(Image.fromarray(np.asarray(a)).crop(piece).resize(big, 1), t) for a, t in ((flat, "picture"), (shot, "model, same camera"), (over, "edges over the picture"))])
        told["colour_in_picture"] = colours(picture, own, scene.names)
        if cut is not None:
            both = (own >= 0) & cut
            told["outline_shared"] = round(float(both.sum() / max(1, ((own >= 0) | cut).sum())), 3)
        else:
            told["outline_note"] = f"outline_shared needs the outline of the object. {no_outline}"
    if crop is None:
        row = views_of(scene, [near] if near else [], turns or ROUND, px)
        across = 5 if len(row) > 4 else len(row)
        tiles += [row[i:i + across] for i in range(0, len(row), across)]
        details = [views_of(scene, group, [(35, 20)], px)[0] for group in close]
        tiles += [details[i:i + 5] for i in range(0, len(details), 5)]
    wide = max(sum(i.width for i, _ in r) for r in tiles)
    paper = Image.new("RGB", (wide, sum(r[0][0].height for r in tiles)), (PAPER,) * 3)
    draw, y = ImageDraw.Draw(paper), 0
    for r in tiles:
        x = 0
        for image, text in r:
            paper.paste(image, (x, y))
            draw.text((x + 6, y + 4), text, fill=(0, 0, 0), stroke_width=2, stroke_fill=(PAPER,) * 3)
            x += image.width
        y += r[0][0].height
    unused(out)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    paper.save(out)
    return {"ok": True, "file": str(out), "parts": len(scene.names), **told}


def run(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model")
    parser.add_argument("out")
    parser.add_argument("--views")
    parser.add_argument("--near")
    parser.add_argument("--close", action="append", default=[], metavar="PART[,PART...]",
                        help="add a close-up of named parts to the overview; repeat for more close-ups")
    parser.add_argument("--crop", nargs=4, type=int, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"),
                        help="compare only this reference rectangle with the model at the same camera")
    parser.add_argument("--dressed", action="store_true")
    parser.add_argument("--registered", action="store_true",
                        help="compare every reference and paired detail with colour and grey previews")
    parser.add_argument("--grey-reference", action="store_true",
                        help="place a greyscale photograph beside each registered clay preview")
    parser.add_argument("--turn", nargs="*")
    parser.add_argument("--px", type=int, default=360)
    argv = [" " + a if a[:1] == "-" and a[1:2].isdigit() else a for a in (sys.argv[1:] if argv is None else argv)]
    args = parser.parse_args(argv)
    if args.registered:
        if not args.views or args.near or args.close or args.turn or args.crop or args.dressed:
            parser.error("--registered needs --views and uses only the registered cameras and both finishes")
        print(json.dumps(registered_sheet(args.model, args.out, args.views, args.px,
                                          grey_reference=args.grey_reference)))
        return
    if args.grey_reference:
        parser.error("--grey-reference needs --registered")
    print(json.dumps(sheet(args.model, args.out, args.views, args.near, [tuple(map(float, t.split(","))) for t in args.turn] if args.turn else None,
                           args.px, args.dressed, crop=args.crop, close=[group.split(",") for group in args.close])))


def main(argv=None):
    try:
        run(argv)
        return 0
    except KeyError as e:
        what = f"{e} is missing"
    except (ValueError, OSError) as e:
        what = str(e)
    print(json.dumps({"ok": False, "error": what}))
    return 1


if __name__ == "__main__":
    sys.exit(main())
