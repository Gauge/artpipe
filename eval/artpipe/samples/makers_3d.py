"""Makers of 3D sample inputs, all on the CPU. Lengths are metres, +Y up, the figure faces +Z."""
import hashlib
import io
import json
import math
import random

import numpy as np
import trimesh
from PIL import Image, ImageColor, ImageDraw
from trimesh.visual.material import PBRMaterial

import samples_inputs
import samples_make
import samples_models


SKIN = ("#8D5A3C", "#C68A63", "#E0AC86", "#F1CDB0", "#5E3A28")


def _colour(r, family="any"):
    return samples_inputs.colour(r, family)


def _scene(data):
    return trimesh.load(io.BytesIO(data), file_type="glb", force="scene", process=False)


def figure(options, r, out):
    """A clothed adult of the pool in T-pose, facing +Z. Without its rig unless `rigged`. `height` in metres. The material
    with the largest surface that is not skin is called Body. `apart` makes a part of every surface, the largest one is Body."""
    data = samples_make.pooled(options)
    if not options.get("rigged"):
        data = samples_models.still(data)
    doc, blob = samples_models.read(data)
    if "height" in options:
        k = options["height"] / np.ptp(samples_models.points(doc, blob)[:, 1])
        for i in doc["scenes"][doc.get("scene", 0)]["nodes"]:
            node = doc["nodes"][i]
            node["scale"], node["translation"] = ([v * k for v in node.get(key, usual)] for key, usual in (("scale", (1, 1, 1)), ("translation", (0, 0, 0))))
    area, sizes = {}, []
    for _, part, p, _ in samples_models.surfaces(doc, blob):
        corner = p[samples_models.values(doc, blob, part["indices"]).astype(int).reshape(-1, 3)]
        size = np.linalg.norm(np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0]), axis=1).sum()
        area[part["material"]] = area.get(part["material"], 0) + size
        sizes.append((size, part))
    largest = max((m for m in area if "skin" not in doc["materials"][m]["name"].lower()), key=area.get)
    for i, material in enumerate(doc["materials"]):
        material["name"] = "Body" if i == largest else f"{material['name']} {i}"
    for node in doc["nodes"]:
        if "skin" in node and node["name"].endswith("_Body"):
            node["name"] = "Body"
    if options.get("apart"):
        body = max((s for s in sizes if s[1]["material"] == largest), key=lambda s: s[0])[1]
        doc["meshes"] = [dict(name="Body" if p is body else f"part {i}", primitives=[p]) for i, p in enumerate(doc["meshes"][0]["primitives"])]
        doc["nodes"] = [dict(name=m["name"], mesh=i) for i, m in enumerate(doc["meshes"])]
        doc["scenes"] = [dict(nodes=list(range(len(doc["nodes"]))))]
    path = out / f"{options['id']}.glb"
    path.write_bytes(samples_models.write(doc, blob))
    return path


figure.models = {"of": "person", "is": "t-pose"}


def pose(options, r, out):
    """An animal in the middle of a step: its `clip` at `at` (0..1), as a plain mesh. Inputs with `same` show one animal."""
    data = samples_make.pooled(dict(options, clip=options.get("clip", "walk")))
    path = out / f"pose-{round(options['at'] * 100):03d}.glb"
    path.write_bytes(samples_models.still(data, options.get("clip", "walk"), options["at"]))
    return path


pose.models = {"of": "animal", "is": "animated"}


def damaged(options, r, out):
    """A real model with round holes, loose crumbs and some doubled faces."""
    doc, blob = samples_models.read(samples_models.still(samples_make.pooled(options)))
    blob = bytearray(blob)
    parts = [(part, p, samples_models.values(doc, blob, part["indices"]).astype(int).reshape(-1, 3)) for _, part, p, _ in samples_models.surfaces(doc, blob)]
    everything = np.concatenate([p for _, p, _ in parts])
    reach = np.ptp(everything, 0).max()
    front = everything[np.argsort(everything @ [.3, .3, 1.])[-max(1, len(everything) // 6):]]  # the first hole can be seen
    spots = [(points[r.randrange(len(points))], reach * r.uniform(.07, options.get("widest", .14)))
             for points in [front] + [everything] * (options.get("holes", r.randint(2, 5)) - 1)]
    for part, p, faces in parts:
        middle = p[faces].mean(1)
        keep = np.all([np.linalg.norm(middle - at, axis=1) > wide for at, wide in spots], axis=0)
        faces = np.concatenate([faces[keep], faces[keep][:r.randint(0, 30)]]).astype("<u4")
        blob.extend(bytes(-len(blob) % 4))
        doc["bufferViews"].append(dict(buffer=0, byteOffset=len(blob), byteLength=faces.nbytes))
        doc["accessors"].append(dict(bufferView=len(doc["bufferViews"]) - 1, componentType=5125, count=faces.size, type="SCALAR"))
        blob.extend(faces.tobytes())
        part["indices"] = len(doc["accessors"]) - 1
    scene = _scene(samples_models.write(doc, blob))
    for i in range(r.randint(1, 6)):
        crumb = trimesh.creation.box([reach * r.uniform(.002, .006)] * 3)
        crumb.apply_translation(everything[r.randrange(len(everything))] + [reach * r.uniform(-.1, .1) for _ in range(3)])
        crumb.visual = trimesh.visual.TextureVisuals(material=PBRMaterial(name=f"crumb{i}", baseColorFactor=[120, 110, 100, 255]))
        scene.add_geometry(crumb, node_name=f"crumb{i}")
    path = out / "damaged.glb"
    scene.export(path)
    return path


damaged.models = {"is": ["closed", "textured", "uv"], "max_triangles": 14000}


def foreign(options, r, out):
    """A real model in another program's file: obj with its material files, stl in millimetres with Z up, or ply."""
    kind = options.get("format", r.choice(["obj", "stl", "ply"]))
    scene = _scene(samples_models.still(samples_make.pooled(options)))
    path = out / f"{options['id']}.{kind}"
    if kind == "obj":
        for g in scene.geometry.values():
            g.visual.material = g.visual.material.to_simple()
        scene.export(path)
        return path
    mesh = scene.to_mesh()
    if kind == "stl":
        mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
        mesh.apply_scale(1000)
    mesh.export(path)
    return path


foreign.models = {"is": ["textured", "uv"], "not": ["rigged"], "max_triangles": 14000}


def head(options, r, out):
    """A simple bald head with the shapes Jaw, Blink and Smile. `size` sets its width, height and depth."""
    import spatial
    ball = trimesh.creation.icosphere(4)
    wide, tall, deep = options.get("size") or (r.uniform(.8, 1.05), r.uniform(1.05, 1.35), r.uniform(.85, 1.05))
    p = ball.vertices * [wide, tall, deep]
    mouth, eyes = p * 0, p * 0
    front = np.clip(p[:, 2] / deep, 0, 1) ** 2
    mouth[:, 1] = -.35 * front * np.exp(-((p[:, 1] + .55) / .22) ** 2) * (p[:, 1] < -.42)
    for side in (-.36, .36):
        near = np.exp(-(((p[:, 0] - side) / .17) ** 2 + ((p[:, 1] - .22) / .15) ** 4)) * front
        eyes[:, 1] -= (p[:, 1] - .22) * near * .9  # the drawn eye closes to a line
    smile = p * 0
    corner = np.exp(-(((np.abs(p[:, 0]) - .38) / .14) ** 2 + ((p[:, 1] + .42) / .14) ** 2)) * front
    smile[:, 1], smile[:, 0] = corner * .16, corner * .08 * np.sign(p[:, 0])
    skin = r.choice(SKIN)
    face = Image.new("RGB", (512, 512), skin)
    d, iris = ImageDraw.Draw(face), r.choice([(74, 50, 30), (60, 92, 120), (70, 100, 64), (40, 34, 30)])
    for side in (-.36, .36):
        d.ellipse([256 * (1 + k) for k in (side - .13, -.3, side + .13, -.14)], fill="white")
        d.ellipse([256 * (1 + k) for k in (side - .055, -.275, side + .055, -.165)], fill=iris)
    d.rounded_rectangle([256 * (1 + k) for k in (-.27, .4, .27, .46)], 8, fill=(70, 15, 20))
    uv = np.stack([.5 + p[:, 0] / 2, .5 - p[:, 1] / 2], 1).clip(0, 1)
    ahead = (p[ball.faces][:, :, 2] > 0).all(1)  # the picture lies on the front only, the rest is plain skin
    p, buffer, rows = p * .11, spatial.GLBuffer(), []

    def add(values, kind="VEC3", code="<f4", number=5126):
        values = np.asarray(values, code)
        rows.append(dict(bufferView=buffer.append(values.tobytes()), componentType=number, count=len(values), type=kind))
        if kind == "VEC3":
            rows[-1].update(min=values.min(0).tolist(), max=values.max(0).tolist())
        return len(rows) - 1

    mesh = trimesh.Trimesh(p, ball.faces, process=False)
    primitive = {"attributes": {"POSITION": add(p), "NORMAL": add(mesh.vertex_normals), "TEXCOORD_0": add(uv, "VEC2")},
                 "targets": [{"POSITION": add(t * .11)} for t in (mouth, eyes, smile)]}
    parts = [{**primitive, "indices": add(ball.faces[on].ravel(), "SCALAR", "<u4", 5125), "material": i} for i, on in enumerate((ahead, ~ahead))]
    drawn = io.BytesIO()
    face.save(drawn, "PNG")
    path = out / "head.glb"
    buffer.write(path, dict(asset={"version": "2.0"}, scene=0, scenes=[{"nodes": [0]}], nodes=[{"name": "Head", "mesh": 0}],
        materials=[{"name": "Face", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicFactor": 0}},
                   {"name": "Skin", "pbrMetallicRoughness": {"baseColorFactor": [*(((v / 255 + .055) / 1.055) ** 2.4 for v in ImageColor.getrgb(skin)), 1], "metallicFactor": 0}}],
        images=[{"bufferView": buffer.append(drawn.getvalue()), "mimeType": "image/png"}], textures=[{"source": 0}],
        meshes=[{"name": "Head", "primitives": parts, "weights": [0, 0, 0],
                 "extras": {"targetNames": ["Jaw", "Blink", "Smile"]}}], accessors=rows))
    return path


def locks(options, r, out):
    """Guide lines for hair on a `head` of the same `size`: from a parting down the sides and the back, the face stays free."""
    half, down = np.array(options["size"]) * .11, r.uniform(.75, 1.25)
    curl, turns, lines = r.uniform(0, .012), r.uniform(1, 3), []
    for layer, count in ((1.05, 34), (1.12, 30), (1.18, 24)):  # from the skin outwards
        for i in range(count):
            a = math.radians(-118 + 236 * (i + r.uniform(-.2, .2)) / (count - 1)) + math.pi  # 0 is the face
            long = down * r.uniform(.9, 1.1)
            line = []
            for k in range(9):
                t = k / 8
                fall = min(t * 1.75, 1) * math.pi / 2  # over the crown, then straight down
                y = math.cos(fall) * half[1] - max(0, t - .57) * .3 * long
                wide = math.sin(max(fall, .12)) * layer + .1 * max(0, t - .57)
                sway = curl * math.sin(turns * math.tau * t + i) * t
                line.append([round(float(v), 4) for v in (math.sin(a) * half[0] * wide + sway, y * layer if y > 0 else y, math.cos(a) * half[2] * wide - .008)])
            lines.append(line)
    path = out / "locks.json"
    path.write_text(json.dumps(lines), encoding="utf8")
    return path


def painted(options, r, out):
    """The colour picture of a model of the pool, painted over in two new colours. Light and dark places stay."""
    doc, blob = samples_models.read(samples_make.pooled(options))
    count = {}
    for _, part, _, _ in samples_models.surfaces(doc, blob):
        count[part["material"]] = count.get(part["material"], 0) + doc["accessors"][part["indices"]]["count"]
    skin = doc["materials"][max(count, key=count.get)]["pbrMetallicRoughness"]["baseColorTexture"]["index"]
    view = doc["bufferViews"][doc["images"][doc["textures"][skin]["source"]]["bufferView"]]
    image = Image.open(io.BytesIO(blob[view["byteOffset"]:view["byteOffset"] + view["byteLength"]])).convert("RGB")
    image.thumbnail((1024, 1024))
    grey = np.asarray(image.convert("L")).astype(float) / 255
    y, x = np.mgrid[:image.height, :image.width] / image.width
    one, two = r.sample([(214, 72, 58), (52, 132, 190), (240, 178, 60), (62, 150, 104), (150, 92, 180), (238, 226, 200)], 2)
    band = np.sin((x + y * r.choice([-1, 1])) * math.tau * r.randint(9, 16)) > 0
    tone = (.45 + .75 * (grey - grey.min()) / max(np.ptp(grey), .05))[..., None]
    path = out / "painted.png"
    Image.fromarray(np.clip(np.where(band[..., None], one, two) * tone, 0, 255).astype("uint8")).save(path)
    return path


def corner(options, r, out):
    """The corner of a living room, open to the front and the right: floor boards, two walls, skirting and a rug."""
    wide, deep, high = 4.2, 3.4, 2.5
    wall, wood, white, rug = (_colour(r, k) for k in ("plaster", "wood", "ui_light", "cloth"))
    scene = trimesh.Scene()

    def box(name, low, high, tone):
        mesh = trimesh.creation.box(bounds=(low, high))
        mesh.visual = trimesh.visual.TextureVisuals(material=PBRMaterial(name=name, baseColorFactor=[*tone, 255], metallicFactor=0., roughnessFactor=.8))
        scene.add_geometry(mesh, node_name=name)
    x, z = wide / 2, deep / 2
    for i in range(12):
        tone = tuple(max(0, min(255, c + r.randint(-9, 9))) for c in wood)
        box(f"board {i}", [-x, -.04, -z + deep * i / 12], [x, 0, -z + deep * (i + .97) / 12], tone)
    box("back wall", [-x - .12, -.04, -z - .12], [x, high, -z], wall)
    box("side wall", [-x - .12, -.04, -z], [-x, high, z], wall)
    box("skirting back", [-x, 0, -z], [x, .1, -z + .02], white)
    box("skirting side", [-x, 0, -z], [-x + .02, .1, z], white)
    box("rug", [-.75, 0, -.75], [1.75, .012, .85], rug)
    path = out / "corner.glb"
    scene.export(path)
    return path


def spray(options, r, out):
    """A picture of a leafy twig, rooted at the bottom centre, with clear ground: many small leaves with a midrib."""
    s, wide, high = 3, 384, 384
    image, base = Image.new("RGBA", (wide * s, high * s)), _colour(r, "leaf")
    pen, stem = ImageDraw.Draw(image), (96, 74, 50, 255)
    twigs = [((.5, 1.), (.5, .2))]
    for i in range(9):
        t, side = .12 + .085 * i, (-1) ** i
        twigs.append(((.5, 1 - .8 * t), (.5 + side * (.36 - .22 * t), 1 - .8 * t - r.uniform(.1, .2))))
    for a, b in twigs:
        pen.line([(a[0] * wide * s, a[1] * high * s), (b[0] * wide * s, b[1] * high * s)], fill=stem, width=3 * s)
    leaves = [(a, b, t, side) for a, b in twigs for t in np.arange(.15, 1.01, .13) for side in (-1, 1)]
    r.shuffle(leaves)
    for a, b, t, side in leaves:
        x, y = (a[i] + (b[i] - a[i]) * t for i in (0, 1))
        way = math.atan2(b[1] - a[1], b[0] - a[0]) + side * r.uniform(.5, 1.1)
        long, tone = r.uniform(.085, .13), r.uniform(.72, 1.25)
        dx, dy = math.cos(way) * long, math.sin(way) * long
        shape = [(x + dx * u - dy * v, y + dy * u + dx * v) for u, v in ((0, 0), (.3, .2), (.6, .19), (1, 0), (.6, -.19), (.3, -.2))]
        paint = tuple(min(255, int(c * tone)) for c in base)
        pen.polygon([(px * wide * s, py * high * s) for px, py in shape], fill=(*paint, 255))
        pen.line([(x * wide * s, y * high * s), ((x + dx * .9) * wide * s, (y + dy * .9) * high * s)], fill=(*(int(c * .75) for c in paint), 255), width=s)
    path = out / "spray.png"
    image.resize((wide, high), Image.Resampling.LANCZOS).save(path)
    return path


def scenery(options, r, out):
    """One layer of a landscape, 960 x 540: `far` sky and mountains, `middle` hills with firs, `near` grass and a fence.
    Inputs with the same `of` words belong to one landscape."""
    key, layer, s = options["of"], options["layer"], 2
    whole = random.Random(hashlib.sha256(key.encode()).digest())
    sky, glow, hill = whole.choice([((96, 150, 196), (246, 224, 190), (74, 104, 74)), ((58, 74, 122), (246, 164, 112), (62, 74, 74)),
                                    ((120, 170, 190), (236, 240, 226), (88, 122, 70))])
    own = random.Random(hashlib.sha256(f"{key} {layer}".encode()).digest())
    wide, high = 960 * s, 540 * s
    x = np.arange(0, wide + 1, 4)

    def ridge(level, swing, waves):
        shift = [own.uniform(0, 9) for _ in waves]
        return high * (level + swing * sum(np.sin(x / wide * math.tau * w + p) / w ** .7 for w, p in zip(waves, shift)))

    def mixed(a, b, t):
        return tuple(int(p + (q - p) * t) for p, q in zip(a, b))
    if layer == "far":
        t = np.linspace(0, 1, high)[:, None, None] ** .8
        image = Image.fromarray(np.broadcast_to(np.array(sky) * (1 - t) + np.array(glow) * t, (high, wide, 3)).astype("uint8")).convert("RGBA")
    else:
        image = Image.new("RGBA", (wide, high))
    pen = ImageDraw.Draw(image)
    if layer == "far":
        sun = own.uniform(.25, .75) * wide
        pen.ellipse((sun - 60 * s, 150 * s, sun + 60 * s, 270 * s), fill=mixed(glow, (255, 255, 240), .7))
        for i, level in enumerate((.52, .6)):
            pen.polygon([(0, high), *zip(x, ridge(level, .05, (2, 5, 11, 23))), (wide, high)], fill=mixed(sky, hill, .3 + .25 * i))
    elif layer == "middle":
        for i, level in enumerate((.68, .77)):
            line, tone = ridge(level, .035, (1, 3)), mixed(mixed(sky, hill, .75), hill, i)
            pen.polygon([(0, high), *zip(x, line), (wide, high)], fill=tone)
            for _ in range(16):
                at = own.randrange(len(x))
                tall, dark = own.uniform(60, 120) * s, mixed(tone, (20, 34, 34), own.uniform(.3, .55))
                for k in range(4):  # a fir of four skirts
                    top, half = line[at] - tall * (1 - .2 * k), tall * (.1 + .06 * k)
                    pen.polygon([(x[at], top), (x[at] - half, top + tall * .36), (x[at] + half, top + tall * .36)], fill=dark)
    else:
        line, tone = ridge(.9, .015, (1, 2)), mixed(hill, (16, 24, 22), .55)
        pen.polygon([(0, high), *zip(x, line), (wide, high)], fill=tone)
        for at in range(0, len(x), 2):
            tip = own.uniform(12, 46) * s
            pen.polygon([(x[at] - 3 * s, line[at] + 4), (x[at] + own.uniform(-14, 14) * s, line[at] - tip), (x[at] + 3 * s, line[at] + 4)], fill=tone)
        wood = mixed((92, 66, 46), (16, 20, 22), .3)
        for post in range(5):
            at = (.04 + .115 * post) * wide
            pen.rectangle((at, high * .69, at + 13 * s, high * .95), fill=wood)
        for rail in (.73, .81):
            pen.polygon([(0, high * rail), (wide * .53, high * (rail + .01)), (wide * .53, high * (rail + .035)), (0, high * (rail + .025))], fill=wood)
    path = out / f"{layer}.png"
    image.resize((960, 540), Image.Resampling.LANCZOS).save(path)
    return path


PHOTO = dict(size=[400, 300], focal=345, aim=[0, .12, 0], away=1.75, up=1.05)  # the camera of the photoscan recipe


def photo(options, r, out):
    """A photo of a pool model on a patterned mat of 1.2 m, taken from `angle` degrees around it. Inputs with `same` show one model."""
    import tempfile
    from pathlib import Path
    import samples_lead
    from paths import code_root
    doc, blob = samples_models.read(samples_make.pooled(options))
    size = np.ptp(samples_models.points(doc, blob), axis=0)
    scale = min(.62 / size[1], .6 / max(size[0], size[2]))
    top = next(n for n in doc["nodes"] if n.get("name") == "Model")
    top["scale"], top["translation"] = ([v * scale for v in top[k]] for k in ("scale", "translation"))
    own = random.Random(options["id"])
    mat = Image.new("RGB", (1024, 1024), samples_inputs.colour(own, "ui_light"))
    pen = ImageDraw.Draw(mat)
    for _ in range(3500):  # no bare spots: the scan compares marks
        x, y, w, h = own.randrange(1024), own.randrange(1024), own.randint(8, 48), own.randint(8, 48)
        (pen.rectangle if own.random() < .6 else pen.ellipse)((x, y, x + w, y + h), fill=samples_inputs.colour(own))
    plane = trimesh.Trimesh([[-.6, 0, .6], [.6, 0, .6], [.6, 0, -.6], [-.6, 0, -.6]], [[0, 1, 2], [0, 2, 3]], process=False)
    plane.visual = trimesh.visual.TextureVisuals(uv=[[0, 0], [1, 0], [1, 1], [0, 1]], material=PBRMaterial(baseColorTexture=mat, metallicFactor=0., roughnessFactor=1.))
    path, a = out / "photo.png", math.radians(options["angle"])
    scratch = code_root / "data/artpipe/tmp"
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch, prefix="photo-") as room:
        room = Path(room)
        (room / "thing.glb").write_bytes(samples_models.write(doc, blob))
        plane.export(room / "mat.glb")
        samples_lead.render([dict(models=[str(room / "thing.glb")], **{"with": [str(room / "mat.glb")]}, out=str(room / "photo.png"), size=PHOTO["size"],
                                  focal=PHOTO["focal"], aim=PHOTO["aim"], eye=[math.sin(a) * PHOTO["away"], PHOTO["up"], math.cos(a) * PHOTO["away"]], samples=32)], room)
        Image.open(room / "photo.png").convert("RGB").save(path)
    return path


photo.models = {"is": "matte"}
painted.models = {"is": ["textured", "uv"]}


def garment(options, r, out):
    """The safety vest of the building worker, for another man or woman of the pool in the same T-pose."""
    data = samples_make.pooled(dict(options, id="worker-woman" if options["id"].endswith("-woman") else "worker-man"))
    scene = _scene(samples_models.still(data, keep=lambda node, material: "Body" in node and material in ("Worker_Vest", "Worker_Yellow")))
    path = out / "vest.glb"
    scene.export(path)
    return path


garment.models = {}


BOARDS = {"antique-ceramic-vase": (.12, .3, .5), "barrel": (.02, .15, .72), "sea-shell": (.3, .1, .8), "wooden-box": (.1, .1, .6), "wooden-table": (.05, .2, .8)}  # x, y, width


def _surface(key, size):
    """A piece of a real photographed surface. The same key gives the same picture, so several inputs can show one thing."""
    r = random.Random(hashlib.sha256(key.encode()).digest())
    name = r.choice(sorted(BOARDS))
    doc, blob = samples_models.read(samples_models.one(samples_make.runtime_home, name).read_bytes())
    material = next(m for m in doc["materials"] if "baseColorTexture" in m.get("pbrMetallicRoughness", {}))
    view = doc["bufferViews"][doc["images"][doc["textures"][material["pbrMetallicRoughness"]["baseColorTexture"]["index"]]["source"]]["bufferView"]]
    image = Image.open(io.BytesIO(blob[view["byteOffset"]:view["byteOffset"] + view["byteLength"]])).convert("RGB")
    x, y, wide = BOARDS[name]
    x, y, w = (image.width * (v + r.uniform(0, .08)) for v in (x, y, wide * .5))
    return image.crop((round(x), round(y), round(x + w), round(y + w * size[1] / size[0]))).resize(size, Image.Resampling.LANCZOS)


def view(options, r, out):
    """One camera view of a flat board. Inputs with the same `of` words show the same board, moved by `shift` pixels."""
    shift = options.get("shift", 0)
    path = out / "view.png"
    _surface(options["of"], (152, 96)).crop((shift, 0, shift + 128, 96)).save(path)
    return path


def wall(options, r, out):
    """A photo of a brick or plank wall seen at an angle. Its corners are fixed: 40,30 440,70 430,270 60,310."""
    import cv2
    a, joint = np.zeros((320, 480, 3), "uint8"), _colour(r, "plaster")
    a[:] = joint
    (base, rows, columns) = (_colour(r, "brick"), r.choice([8, 10]), 6) if r.random() < .6 else (_colour(r, "wood"), 4, r.choice([1, 3]))
    h, w = 320 // rows, 480 // columns
    for row in range(rows):
        for column in range(-1, columns + 1):
            x = column * w + row % 2 * w // 2
            shade = r.uniform(.8, 1.15)
            a[row*h+3:(row+1)*h-3, max(x+3, 0):max(x+w-3, 0)] = np.clip(np.multiply(base, shade), 0, 255)
    noise = np.random.default_rng(r.randrange(2 ** 32)).normal(0, r.uniform(3, 10), a.shape)
    a = np.clip(a + noise, 0, 255).astype("uint8")
    place = cv2.getPerspectiveTransform(np.float32([[0, 0], [479, 0], [479, 319], [0, 319]]),
                                        np.float32([[40, 30], [440, 70], [430, 270], [60, 310]]))
    path = out / "wall.png"
    Image.fromarray(cv2.warpPerspective(a, place, (480, 340), borderValue=_colour(r, "ui_dark"))).save(path)
    return path


def room(options, r, out):
    """The corner of a room, 640 x 480, drawn on the lines that the camfit recipe names."""
    s, image = 10, Image.new("RGB", (640, 480), _colour(r, "wood"))
    d, lines = ImageDraw.Draw(image), (74, 62, 54)
    corner = [(32*s, 32*s), (32*s, 16*s)]
    right, left = [(604.4444, 373.3333), (604.4444, 106.6667)], [(45.7143, 411.4286), (45.7143, 68.5714)]

    def side(ends):
        """Follow the corner lines through an end to the picture edge."""
        (x0, y0), (x1, y1) = ends
        x = 640 if x1 > x0 else 0
        return x, y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    for ends in (right, left):
        low, high = side((corner[0], ends[0])), side((corner[1], ends[1]))
        d.polygon([corner[0], corner[1], high, low], _colour(r, "plaster"), lines)
        for k in range(1, r.randint(3, 6)):
            t = k / 6
            d.line([tuple(corner[1][i] + (corner[0][i] - corner[1][i]) * t for i in (0, 1)),
                    tuple(high[i] + (low[i] - high[i]) * t for i in (0, 1))], lines, 1)
    path = out / "room.png"
    image.save(path)
    return path


def tiles(options, r, out):
    """A strip of four 16 px tiles: ground, wall, ramp and edge."""
    image = Image.new("RGB", (64, 16))
    d = ImageDraw.Draw(image)
    for i, family in enumerate(("leaf", "stone", "earth", "stone")):
        base = _colour(r, family)
        d.rectangle((i*16, 0, i*16+15, 15), base)
        for _ in range(r.randint(6, 24)):
            x, y = i*16 + r.randrange(15), r.randrange(15)
            d.rectangle((x, y, x+1, y+1), tuple(int(c * .7) for c in base))
        d.rectangle((i*16, 0, i*16+15, 1), tuple(min(c + 40, 255) for c in base))
    path = out / "tiles.png"
    image.save(path)
    return path


def scan(options, r, out):
    """A small Gaussian splat file of a real model: points on its surface in the colours of its texture."""
    noise = np.random.default_rng(r.randrange(2 ** 32))
    n = options.get("count", 40000)
    scene = _scene(samples_models.still(samples_make.pooled(options)))
    points, colours = [], []
    meshes = scene.dump()
    share = np.array([m.area for m in meshes]) / sum(m.area for m in meshes)
    for mesh, part in zip(meshes, share):
        look = mesh.visual.material
        painted = look.baseColorTexture is not None
        at, face = trimesh.sample.sample_surface(mesh, max(1, round(n * part)), seed=noise)
        points.append(at)
        tint = np.full(3, 200) if look.baseColorFactor is None else np.array(look.baseColorFactor[:3])
        if painted:
            share = trimesh.triangles.points_to_barycentric(mesh.triangles[face], at)
            u, v = np.einsum("nk,nkd->nd", share, mesh.visual.uv[mesh.faces[face]]).T % 1
            texels = np.asarray(look.baseColorTexture.convert("RGB"))
            colours.append(texels[((1 - v) * (len(texels) - 1)).astype(int), (u * (texels.shape[1] - 1)).astype(int)])
        else:
            colours.append(np.tile(tint, (len(at), 1)))
    points, colours = np.concatenate(points), np.concatenate(colours)
    k = 1.3 / np.ptp(points, 0).max()  # about a metre, as the camera of the block expects
    row = np.dtype([("at", "<f4", 3), ("size", "<f4", 3), ("colour", "u1", 4), ("turn", "u1", 4)])
    data = np.zeros(len(points), row)
    data["at"], data["size"] = points * k, (k * k * sum(m.area for m in meshes) / n) ** .5 * .75
    data["colour"][:, :3], data["colour"][:, 3], data["turn"] = colours, 250, [255, 128, 128, 128]
    path = out / "scan.splat"
    path.write_bytes(data.tobytes())
    return path


scan.models = {"is": ["real-material", "uv"], "not": ["thin", "rigged"], "of": ["prop", "food", "furniture"], "max_triangles": 14000}
