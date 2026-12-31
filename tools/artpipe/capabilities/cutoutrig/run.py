"""Linear blend skinning on a regular grid in rest canvas coordinates."""
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops

import asset25d
import sprites

from . import check, figure, motion


def moves(step, name, frame):
    """The bone's own x, y, clockwise angle and stretch at a frame."""
    keys = sorted(step["bones"][name].get("keys", []), key=lambda k: k["frame"])
    return [sprites._value(keys, frame, step["count"], channel, default, step["loop"], "linear")
            for channel, default in (("x", 0), ("y", 0), ("angle", 0), ("stretch", 1))]


def pose(step, frame):
    world = {}

    def matrix(name):
        if name not in world:
            bone = step["bones"][name]
            parent = bone.get("parent")
            base = matrix(parent) if parent else np.eye(3)
            dx, dy, angle, _ = moves(step, name, frame)
            if parent and "end" in step["bones"][parent]:       # a longer or shorter parent carries its child along
                line = np.subtract(step["bones"][parent]["end"], step["bones"][parent]["pivot"])
                reach = np.clip(np.subtract(bone["pivot"], step["bones"][parent]["pivot"]) @ line / (line @ line), 0, 1)
                more = (moves(step, parent, frame)[3] - 1) * reach * line
                base = base @ sprites._translate(*more)
            x, y = bone["pivot"]
            c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
            size = bone.get("scale", 1)
            rotate = np.array([[c*size, -s*size, 0], [s*size, c*size, 0], [0, 0, 1]])
            world[name] = base @ sprites._translate(x+dx, y+dy) @ rotate @ sprites._translate(-x, -y)
        return world[name]

    return {name: matrix(name) for name in step["bones"]}


def bind(part, bones, size, spacing):
    # Vertices include canvas edges. Sample pixels at their centres.
    w, h = size
    x = np.r_[0:w:spacing, w]
    y = np.r_[0:h:spacing, h]
    points = np.stack(np.meshgrid(x, y), axis=-1).reshape(-1, 2)
    indices = np.arange(len(points)).reshape(len(y), len(x))
    a = indices[:-1, :-1].ravel()
    b, c, d = a+1, a+len(x), a+len(x)+1
    faces = np.vstack([np.column_stack([a, b, d]), np.column_stack([a, d, c])])
    pivot = np.array(bones[part["bone"]]["pivot"], dtype=float)
    axis = bones[part["blend"]]["pivot"] - pivot
    mix = np.clip((points - pivot) @ axis / (axis @ axis), 0, 1)
    return {"vertices": points.tolist(), "triangles": faces.tolist(),
            "weights": np.column_stack([1 - mix, mix]).tolist()}


def _smooth(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def bind_chain(part, bones, image, spacing):
    """Mesh of a limb that bends at the pivots of `chain`: only cells that hold paint, each joint soft over `soft` px."""
    w, h = image.size
    x, y = np.r_[0:w:spacing, w], np.r_[0:h:spacing, h]
    alpha = np.asarray(image.getchannel("A")) > 0
    used = np.add.reduceat(np.add.reduceat(alpha.astype(int), y[:-1], axis=0), x[:-1], axis=1) > 0
    points = np.stack(np.meshgrid(x, y), axis=-1).reshape(-1, 2)
    a = np.arange(len(points)).reshape(len(y), len(x))[:-1, :-1][used]
    b, c, d = a+1, a+len(x), a+len(x)+1
    faces = np.vstack([np.column_stack([a, b, d]), np.column_stack([a, d, c])])
    keep, faces = np.unique(faces, return_inverse=True)
    points, faces = points[keep], faces.reshape(-1, 3)
    return {"vertices": points.tolist(), "triangles": faces.tolist(), "weights": weigh(part, bones, points).tolist()}


def weigh(part, bones, points):
    """Share of each chain bone in each point; every joint is soft over `soft` px."""
    chain = part["chain"]
    past = np.ones((len(points), len(chain) + 1))              # share of each point at or beyond joint k
    past[:, -1] = 0
    for k in range(1, len(chain)):
        at, line = np.array(bones[chain[k]]["pivot"], float), np.zeros(2)
        if part.get("seat") and k == 1:                        # trousers seen up to the waist give way gradually below the hip
            thigh = np.linalg.norm(np.subtract(bones[chain[1]]["end"], at))
            past[:, 1] = _smooth((points[:, 1] - at[1]) / (.9 * thigh))
            continue
        if "end" in bones[chain[k-1]]:
            line = np.subtract(bones[chain[k-1]]["end"], bones[chain[k-1]]["pivot"])
            line = line / np.linalg.norm(line)
        if k + 1 < len(chain):                                 # cut along the bisector of a bent joint
            after = np.subtract(bones[chain[k]]["end"], bones[chain[k]]["pivot"])
            line = line + after / np.linalg.norm(after)
            line = line / max(1e-6, np.linalg.norm(line))
        past[:, k] = np.minimum(past[:, k-1], _smooth((points - at) @ line / part["soft"] + .5))
    return past[:, :-1] - past[:, 1:]


def bend(points, weights, step, part, world, frame):
    """Where points of a chain part go: each joint turns the share of a point that lies beyond it, so a bent knee keeps
    its width, and `stretch` lengthens a bone along its own line."""
    chain, bones = part["chain"], step["bones"]
    rest = np.asarray(points, float)
    past = np.cumsum(np.asarray(weights)[:, ::-1], axis=1)[:, ::-1]
    out = rest.copy()
    for k in range(len(chain) - 1, -1, -1):
        bone = bones[chain[k]]
        dx, dy, angle, stretch = moves(step, chain[k], frame)
        pivot = np.array(bone["pivot"], float)
        if "end" in bone:
            line = np.subtract(bone["end"], pivot)
            reach = np.clip((rest - pivot) @ line / (line @ line), 0, 1)
            out += (stretch - 1) * (reach * past[:, k])[:, None] * line
        if k == 0:                                             # the first bone's own turn is in its world pose
            return (world[chain[0]] @ np.column_stack([out, np.ones(len(out))]).T).T[:, :2]
        turn = np.radians(angle * past[:, k])
        rel, c, s = out - pivot, np.cos(turn), np.sin(turn)
        out = pivot + np.column_stack([c*rel[:, 0] - s*rel[:, 1], s*rel[:, 0] + c*rel[:, 1]]) + past[:, k, None] * [dx, dy]


def deform(image, part, world, step=None, frame=0, pixel_exact=False, background=None):
    first = world[part["bone"]]
    if "blend" not in part and "chain" not in part:
        resampling = Image.Resampling.NEAREST if pixel_exact else Image.Resampling.BILINEAR
        moved = image.transform(image.size, Image.Transform.AFFINE, tuple(np.linalg.inv(first)[:2].ravel()), resampling)
        if pixel_exact and background is not None:
            return sprites._normalize_transparent_bg(moved, background)
        return moved
    from scipy.ndimage import map_coordinates

    mesh = part["mesh"]
    rest = np.asarray(mesh["vertices"])
    if "chain" in part:
        moved = bend(rest, mesh["weights"], step, part, world, frame)
    else:
        matrices = np.stack([first, world[part["blend"]]])
        transforms = np.einsum("ij,jkl->ikl", mesh["weights"], matrices[:, :2])
        moved = np.einsum("ijk,ik->ij", transforms, np.column_stack([rest, np.ones(len(rest))]))
    # Build the inverse texture map from barycentric coordinates of the posed triangles.
    w, h = image.size
    uv = np.full((2, h, w), -2., dtype=float)
    for face in mesh["triangles"]:
        tri = moved[face]
        x, y = np.maximum(np.floor(tri.min(axis=0)).astype(int), 0)
        right, bottom = np.minimum(np.ceil(tri.max(axis=0)).astype(int), [w, h])
        basis = (tri[1:] - tri[0]).T
        if right <= x or bottom <= y or abs(np.linalg.det(basis)) < 1e-9:
            continue
        yy, xx = np.mgrid[y:bottom, x:right]
        pixels = np.stack([xx, yy], axis=-1) + .5
        bary = (pixels - tri[0]) @ np.linalg.inv(basis).T
        inside = (bary.min(axis=-1) >= -1e-8) & (bary.sum(axis=-1) <= 1+1e-8)
        src = rest[face]
        coords = bary[inside] @ (src[1:] - src[0]) + src[0] - .5
        uv[:, yy[inside], xx[inside]] = coords[:, ::-1].T
    if pixel_exact:
        # Sample straight RGBA with nearest neighbours so RGB stays exact and alpha levels survive intact.
        source = np.asarray(image.convert("RGBA"), dtype=np.uint8)
        pixels = np.stack([map_coordinates(channel, uv, order=0, mode="grid-constant")
                           for channel in source.transpose(2, 0, 1)], axis=-1)
        if background is not None:
            pixels[pixels[..., 3] == 0, :3] = background
        return Image.fromarray(pixels.astype(np.uint8), "RGBA")
    premul = np.asarray(image.convert("RGBa"))
    pixels = np.stack([map_coordinates(channel, uv, order=1, mode="grid-constant")
                       for channel in premul.transpose(2, 0, 1)], axis=-1)
    return Image.frombytes("RGBa", image.size, pixels.tobytes()).convert("RGBA")


def part_rig(step, resolve, picture):
    """Bones, layers, order and keys for a figure cut by partsplit. Returns (step, layer images, facts)."""
    from layer_discover import load_elements
    from scipy.ndimage import binary_closing, binary_dilation, distance_transform_edt
    from part_split import TREE_SCHEMA

    size = picture.size
    tree = json.loads(Path(resolve(step["part_tree"])).read_text(encoding="utf-8-sig"))
    rows, elements = load_elements(resolve(step["part_elements"]))
    if (tree.get("schema") != TREE_SCHEMA or (tree["width"], tree["height"]) != size
            or (elements["width"], elements["height"]) != size):
        raise ValueError("Register the source, partsplit elements and part tree on one canvas")
    masks = {r["name"]: r["mask"] > .5 for r in rows if r.get("mask") is not None}
    whole = tree["figure"]
    points = tree.get("points") or {}
    visible = [p for p in tree["parts"] if p["area"] > 0]
    roots = [p for p in visible if p["parent"] is None]
    if len(roots) != 1 or whole not in masks:
        raise ValueError("The part tree must have one visible body and a matching figure mask")
    root, motion = roots[0]["name"], step["motion"]
    # Build the trunk mask before structural limb classification so geometry works even without keypoints.
    if root not in masks:
        masks[root] = masks[whole] & ~np.any([masks[p["name"]] for p in visible if p["name"] != root and p["name"] in masks] or [~masks[whole]], axis=0)
    ordered = figure.whole_limbs(visible, masks, points, size)
    # Whatever stands round the figure in the picture is no part of it: nothing is painted there, and no joint closes on it.
    alpha = np.where(masks[whole], np.asarray(picture.getchannel("A")), 0).astype(np.uint8)
    picture.putalpha(Image.fromarray(alpha))
    masks[root] = masks[whole] & ~np.any([masks[p["name"]] for p in ordered if p["name"] != root] or [~masks[whole]], axis=0)
    kinds = figure.classify(ordered, masks, points, size)
    legs = [p["name"] for p in ordered if kinds.get(p["name"]) == "leg"]
    if motion == "walk" and len(legs) != 2:
        raise ValueError(f"The walk needs both legs as parts, and partsplit found {len(legs)}. Generate the figure with the legs apart "
                         "and split it with body=person (or robot) detail=limbs")
    rgba = np.asarray(picture)
    import part_own
    figure.pieces(ordered, masks, root, kinds=kinds)
    figure.shoulders(ordered, masks, points, size, kinds=kinds)
    figure.sleeves(ordered, masks, root, points, part_own._lab(rgba[..., :3])[1], kinds=kinds)
    figure.strokes(ordered, masks, root, max(3, round(.006 * math.hypot(*size))), kinds=kinds)
    # A clock before a leg must not cut it in two: the leg goes on behind it, and shows when either moves.
    things = [p for p in ordered if p.get("held_by") is not None]
    covered = {p["name"]: np.any([figure.behind(masks[p["name"]], masks[t["name"]]) for t in things if p["name"] not in t["held_by"]]
                                or [np.zeros_like(masks[root])], axis=0) for p in ordered if p["name"] == root or kinds.get(p["name"])}
    solid = {n: m | covered[n] if n in covered else m for n, m in masks.items()}
    rows = figure.limbs(ordered, solid, points, size, kinds=kinds)
    view = figure.read_view(points, rows, roots[0]["box"], step.get("view"), step.get("facing"))
    trunk = roots[0]["box"]
    if hips := figure.share_hip(rows, points, masks[whole], view):
        rows = figure.limbs(ordered, solid, points, size, hips, kinds=kinds)
    turned = view["view"] in ("side", "three_quarter")
    if not turned:
        rows = figure.limbs(ordered, solid, points, size, upright=True, kinds=kinds)
    figure.nearer(rows, view, trunk)
    limb = {r["name"]: r for r in rows}
    shape = rgba.shape[:2]
    hips = [r["root"] for r in rows if r["word"] == "leg"]
    centre = np.mean(hips, axis=0) if hips else np.array([(trunk[0] + trunk[2]) / 2, trunk[3]])
    stage = whole + "_stage"                                    # one place and size for every motion of this drawing
    bones, parts, layers, drawn = {stage: {}, root: {"pivot": centre.tolist(), "parent": stage}}, {}, {}, []

    def add(name, image, bone, **more):
        layers[name] = Image.fromarray(image)
        parts[name] = {"layer": name, "bone": bone, **more}
        drawn.append(name)

    def cut(name):
        out = rgba.copy()
        out[..., 3] = np.where(masks[name], out[..., 3], 0)
        return out

    # A cape goes on behind an arm that is drawn before it. The arm takes the last of its own ink along with it.
    tall, lab = int(np.ptp(np.nonzero(masks[whole])[0])) + 1, part_own._lab(rgba[..., :3])[1]
    cloth = {}
    for r in rows:
        if r["word"] == "arm" and not turned:
            cloth[r["name"]] = figure.cloth_under(masks[root], masks[r["name"]], tall)
            if cloth[r["name"]].any():
                back = figure.cloth_on(lab, masks[root], masks[r["name"]], max(3, round(.02 * tall)))
                masks[r["name"]], masks[root] = masks[r["name"]] & ~back, masks[root] | back
            ink = figure.outline(lab, masks[root], masks[r["name"]], cloth[r["name"]], max(3, round(.006 * tall)))
            masks[r["name"]], masks[root] = masks[r["name"]] | ink, masks[root] & ~ink
            cloth[r["name"]] |= ink
    # Every limb reaches along its own bone to its joint and round it; the body reaches as far under the limb.
    room = covered[root].copy()
    full, cape = {}, []
    deep = distance_transform_edt(np.pad(masks[whole], 1))[1:-1, 1:-1]
    for r in rows:
        # A hidden hip lies far above the hem: the limb reaches all the way up to it.
        line = (r["mid"] - r["root"]) / max(1e-6, np.linalg.norm(r["mid"] - r["root"]))
        shown = float(np.clip((r["joint"] - r["root"]) @ line, 0, None)) + r["half"]
        near_end = r["root"] + max(shown, .25 * np.linalg.norm(r["mid"] - r["root"])) * line
        # In a turned view the near limb hides part of the far one.
        over = [masks[o["name"]] for o in rows if turned and not r["near"] and o["near"] and o["word"] == r["word"]]
        # Behind the body a hidden joint is never wider than the body there, or it would show beside it when it turns.
        hidden = r["word"] == "leg" or not r["near"]
        start = min(r["half"], max(2., .9 * deep[tuple(np.clip(r["root"][::-1].astype(int), 0, np.subtract(shape, 1)))])) if hidden else r["half"]
        wide = r["half"]
        if shown > 1.5 * r["half"]:                            # well hidden: narrower at the hip
            start, wide = min(start, .4 * r["half"]), 1.05 * r["half"]
        r["start"] = start
        under, own, picture_ = figure.capsule(shape, r["root"], near_end, wide, start), masks[r["name"]], rgba
        if not turned and r["word"] == "leg":                  # a hem hides the whole width of a leg, also beside its bone
            under = under | (binary_dilation(own, iterations=round(r["half"])) & masks[root])
            front = figure.before(own, masks[root])
            under[figure.downwards(front)] = False             # there the leg is seen as wide as it is
            cape.append(figure.downwards(front))
            pair = [masks[o["name"]] for o in rows if o["word"] == "leg" and o is not r]          # high up only the other leg is beside it
            room |= own & (front | figure.before(own, np.any([masks[root], *pair], axis=0)))[:, None] if front.any() else False
        if turned and r["word"] == "leg":                      # a long open coat hangs behind the legs in a side view too
            room |= figure.across(masks[root], own)
        if not turned and r["word"] == "arm":                  # a cape goes on behind the arm and shows when it swings
            room |= own & figure.before(own, masks[root])[:, None] | cloth[r["name"]]
        if r["word"] == "arm" and not r["near"]:               # and its edge along the chest comes out when it swings
            under = under | (binary_dilation(own, iterations=round(r["half"])) & masks[root])
        if hidden:                                             # patterned like the limb
            span = max(1.2 * r["half"], (r["mid"] - r["joint"]) @ line)
            picture_, more = figure.extended(rgba, own, under & (rgba[..., 3] > 127), r["joint"], line, max(4, round(.008 * math.hypot(*size))), max(4, round(span)), r["half"])
            if more.sum() > .4 * (under & ~own & (rgba[..., 3] > 127)).sum():
                under = under & binary_closing(np.pad(own | more, 9), iterations=8)[9:-9, 9:-9]
            own = own | more
        under = under | covered[r["name"]]
        full[r["name"]] = figure.complete(picture_, own, under, over[0] if over else None, round(1.3 * r["half"]))
        if over and r["word"] == "leg":                        # its thigh comes out in front of the near one: no notch in it
            seen = full[r["name"]][..., 3] > 127
            rel = np.indices(shape)[::-1].transpose(1, 2, 0) + .5 - r["mid"]
            more = figure.hull(seen & (rel @ line < 0)) & ~seen & (over[0] | masks[root])
            if more.any():
                full[r["name"]] = figure.complete(picture_, own, (seen & ~own) | more)
        if r["word"] == "arm" and r["near"]:                   # legs and far arms are behind the body and hide none of it
            room |= figure.capsule(shape, r["root"], r["root"], r["half"]) | figure.across(masks[root], masks[r["name"]])
    others = [p for p in ordered if p["name"] != root and p["name"] not in limb]
    for p in others:
        if p["stratum"] != "back":                             # a beard before the chest, a hand's thing before the coat
            room |= figure.across(masks[root], masks[p["name"]])
        joint = p["joint"] or {"x": (p["box"][0] + p["box"][2]) / 2, "y": p["box"][3]}
        at = np.array([joint["x"], joint["y"]], float)
        p["at"], p["half"] = at, .25 * min(p["box"][2] - p["box"][0], p["box"][3] - p["box"][1])
        under = figure.capsule(shape, at, at, p["half"])
        if p.get("held_by") is not None:                       # a backpack goes on behind the arm that swings before it
            for r in rows:
                if r["word"] == "arm" and r["near"] and r["name"] not in p["held_by"]:
                    under = under | figure.behind(masks[p["name"]], masks[r["name"]])
        full[p["name"]] = figure.complete(rgba, masks[p["name"]], under)
        hangs = p.get("held_by") is not None and p["parent"] in limb       # from the hand, not from the shoulder
        bones[p["name"]] = {"pivot": at.tolist(), "parent": p["parent"] + "_lower" * hangs}
    arms = [r for r in rows if r["word"] == "arm"]
    over = [masks[r["name"]] for r in arms if r["near"]]
    if turned:
        # An arm covers the edge of the trunk from shoulder to hip; the far one shares its cloth with the chest.
        clear, trunk_own = rgba[..., 3] < 128, masks[root].copy()
        for r in arms:
            under = figure.trunk_under(trunk_own, masks[r["name"]], clear, centre[1])
            if r["near"]:
                room |= under
            else:                                              # and what lies past its shoulder is chest, which does not swing
                line = (r["mid"] - r["root"]) / max(1e-6, np.linalg.norm(r["mid"] - r["root"]))
                rel = np.indices(shape)[::-1].transpose(1, 2, 0) + .5 - r["root"]
                chest = masks[r["name"]] & (rel @ line < r["start"]) & (np.hypot(rel[..., 0], rel[..., 1]) > r["start"])
                full[r["name"]][..., 3][chest] = 0
                masks[root] = masks[root] | under | chest
    body = figure.complete(rgba, masks[root], room, np.any(over, axis=0) if over else None,
                           round(1.3 * max((r["half"] for r in rows if r["word"] == "arm"), default=1)))

    for r in rows:
        name, chain = r["name"], [r["name"], r["name"] + "_lower"]
        parent = next(p["parent"] for p in ordered if p["name"] == name)
        bones[name] = {"pivot": r["root"].tolist(), "parent": parent, "end": r["mid"].tolist()}
        bones[chain[1]] = {"pivot": r["mid"].tolist(), "parent": name, "end": r["end"].tolist()}
        if r["word"] == "leg":
            chain.append(name + "_foot")
            bones[chain[2]] = {"pivot": r["end"].tolist(), "parent": chain[1], "end": r["tip"].tolist()}
            chain.insert(0, parent)                            # what a leg part holds above the hip stays with the body
        r["chain"], r["soft"] = chain, max(4., 1.1 * r["half"])

    def limb_layer(name, image, suffix=""):
        r = limb[name]
        add(name + suffix, image, r["chain"][0], chain=r["chain"], soft=r["soft"], **({"seat": True} if r["word"] == "leg" and figure.seated(masks[name], r["root"], r["mid"]) else {}))

    back = [p["name"] for p in others if p["stratum"] == "back"]
    far = [r["name"] for r in arms if not r["near"]]
    for name in back:
        add(name, full[name], name)
    for name in far:
        limb_layer(name, full[name])
    # Invented pixels lie behind every drawn one, so they show only where a joint would open.
    add(root + "_under", body, root)
    for r in sorted((r for r in rows if r["word"] == "leg"), key=lambda r: r["near"]):
        limb_layer(r["name"], full[r["name"]])
    for name in (p["name"] for p in others if p["name"] not in back):
        add(name + "_under", full[name], name)
    for r in arms:
        if r["near"]:
            limb_layer(r["name"], full[r["name"]], "_under")
    top = cut(root)
    if len(cape) == 2:                                         # what hangs behind both legs is painted by the layer below them
        top[cape[0] & cape[1]] = 0
    add(root, top, root)
    for name in (p["name"] for p in others if p["name"] not in back):
        add(name, cut(name), name)
    for r in arms:
        if r["near"]:
            limb_layer(r["name"], cut(r["name"]))
    made = {**step, "layers": {n: {} for n in layers}, "bones": bones, "parts": parts, "facings": {motion: {"order": drawn}}}
    ys, xs = np.nonzero(masks[whole])
    height, ground = int(np.ptp(ys)) + 1, int(ys.max()) + 1
    bones[stage] = {"pivot": [float(centre[0]), float(ground)], "parent": None, "scale": 1}
    heads = [p["name"] for p in others if p["parent"] == root and p.get("held_by") is None
             and figure.head_part(p, masks[p["name"]], masks[root], points)]
    # Drawn in a wide stride a figure is lower than when it stands or walks, so it is made to fit at its highest. The
    # walk decides for every motion: all clips of one drawing keep one size.
    if len(legs) == 2:
        trial = {**made, "motion": "walk", "bones": {n: dict(b) for n, b in bones.items()}}
        animate(trial, rows, view, root, heads, layers, height, ground, trunk)
        rise = -min(k["y"] for k in trial["bones"][root]["keys"])
        room_up = ground - min(ys.min(), .03 * size[1])
        bones[stage]["scale"] = round(float(min(1, room_up / (1.01 * (height + rise)))), 4)
    animate(made, rows, view, root, heads, layers, height, ground, trunk)
    lines = [{"part": r["name"], "points": [r[k].tolist() for k in ("root", "mid", "end")]} for r in rows]
    joints = [{"bone": r["name"], "parent": bones[r["name"]]["parent"], "at": r["root"].tolist(), "radius": r["half"]} for r in rows]
    joints += [{"bone": p["name"], "parent": p["parent"], "at": p["at"].tolist(), "radius": float(p["half"])} for p in others]
    return made, layers, {**view, "joints": {r["name"]: {"from": r["joints"], "near": r["near"]} for r in rows},
                          "keypoints": tree.get("report", {}).get("keypoints"),
                          "bent": [r["name"] for r in rows if r["bent"]], "still": [r["name"] for r in rows if r["still"]],
                          "holds": [r["name"] for r in rows if r.get("holds")],
                          "pieces": figure.separate(masks[whole]), "outline": masks[whole], "open_at": joints, "lines": lines, "legs": legs, "height": height * bones[stage]["scale"]}


def animate(step, rows, view, root, heads, layers, height, ground, trunk):
    """Write the keys of every bone: wanted angles from `motion`, turned into each bone's own move."""
    turned = view["view"] in ("side", "three_quarter")
    face = -1 if view["facing"] == "left" else 1
    bones, count, kind = step["bones"], step["count"], step["motion"]
    keys = {name: [] for name in bones}
    middle = bones[root]["pivot"][0]
    legs = [r for r in rows if r["word"] == "leg"]
    lengths = {}
    for r in rows:
        r["way"] = face if turned else (1 if r["root"][0] >= middle else -1)
        lengths[r["name"]] = np.linalg.norm(r["mid"] - r["root"]) + np.linalg.norm(r["end"] - r["mid"])
    even = {}
    for group in ("arm", "leg"):                               # a limb drawn shorter in perspective would limp
        own = [lengths[r["name"]] for r in rows if r["word"] == group]
        even.update({r["name"]: float(np.clip(np.mean(own) / lengths[r["name"]], .8, 1.25)) for r in rows if r["word"] == group})
    for i in range(count):
        t = i / count
        slide, lean, nod = motion.sway(kind, view["view"], t)
        lean *= face if turned else 1
        keys[root].append({"frame": i, "x": slide * height, "angle": lean})
        for name in heads:
            keys[name].append({"frame": i, "angle": nod - .6 * lean})
        for r in rows:
            drawn = [figure.angle(a, b, r["way"]) for a, b in ((r["root"], r["mid"]), (r["mid"], r["end"]), (r["end"], r["tip"]))]
            if r["still"] or r["bent"]:                        # as drawn, with the trunk or swinging a little
                sway = 0 if r["still"] else motion.bent(kind, t, r, turned)
                for bone, angle in zip(r["chain"], (-r["way"] * sway, 0)):
                    keys[bone].append({"frame": i, "angle": angle, "stretch": 1})
                continue
            if turned:
                want = motion.side(kind, t, r, figure.flat(r, drawn[2]))
            else:
                out = max(0, (trunk[2] - r["root"][0] if r["way"] > 0 else r["root"][0] - trunk[0]) - .5 * r["half"])
                hang = float(np.clip(math.degrees(math.atan2(out, lengths[r["name"]])), 6, 26))
                want = motion.front(kind, t, r, hang)
                if r["word"] == "leg":                         # the standing foot stays put while the hips sway
                    want["upper"] -= math.degrees(math.atan2(slide * height * r["way"], lengths[r["name"]]))
            turn = [-r["way"] * (want[k] - d) for k, d in zip(("upper", "lower", "tip"), drawn) if k in want]
            if r["word"] == "leg" and len(turn) == 2:
                turn.append(0)                                 # seen from the front the foot keeps its drawing
            before = lean
            for k, (bone, angle) in enumerate(zip(r["chain"][-len(turn):], turn)):
                key = {"frame": i, "angle": (angle - before + 180) % 360 - 180}
                if k < 2:
                    key["stretch"] = want.get(("upper", "lower")[k] + "_stretch", 1) * even[r["name"]]
                keys[bone].append(key)
                before = angle
    for name, rows_ in keys.items():
        for key in rows_:
            key.update({c: round(float(v), 4) for c, v in key.items() if c != "frame"})
        bones[name]["keys"] = rows_
    # The lowest foot stands on the ground the figure was drawn on.
    soles = []
    for r in legs:
        ys, xs = np.nonzero(np.asarray(layers[r["name"]].getchannel("A")) > 127)
        part = step["parts"][r["name"]]
        edge = np.unique(np.r_[[np.flatnonzero(xs == x)[-1] for x in np.unique(xs)], [np.flatnonzero(ys == y)[k] for y in np.unique(ys) for k in (0, -1)]])
        at = np.stack([xs[edge], ys[edge]], 1) + .5
        soles.append((part, at, weigh(part, bones, at)))
    if soles:
        worlds = [pose(step, i) for i in range(count)]
        low = [max(bend(at, w, step, part, world, i)[:, 1].max() for part, at, w in soles) for i, world in enumerate(worlds)]
        for key, y in zip(bones[root]["keys"], low):           # the body moves in the stage's own scale
            key["y"] = round(float(ground - y) / bones[bones[root]["parent"]]["scale"], 4)


def _warp_rgba_projective(rgba, M, size):
    """Warp straight-alpha RGBA by 3x3 projective matrix `M` without darkening transparent edges."""
    import cv2
    import layer_motion

    w, h = size
    if np.allclose(M, np.eye(3), atol=1e-9):
        return rgba
    if abs(float(np.linalg.det(M))) <= 1e-9:
        return np.zeros((h, w, 4), dtype=np.uint8)
    f = rgba.astype(np.float32)
    a = f[..., 3:4] / 255.0
    pm = np.concatenate([f[..., :3] * a, f[..., 3:4]], axis=-1)
    ys = np.flatnonzero(rgba[..., 3].any(axis=1))
    if not len(ys):
        return np.zeros((h, w, 4), dtype=np.uint8)
    xs = np.flatnonzero(rgba[ys[0]:ys[-1] + 1, :, 3].any(axis=0))
    kx, ky = (min(1.0, max(k, 1 / 32)) for k in layer_motion.squeeze(M, (xs[0], ys[0], xs[-1] + 1, ys[-1] + 1)))
    if min(kx, ky) < 0.8:  # seen small or nearly from the edge: gather the pixels first, or fine lines break into dashes
        sw, sh = max(1, round(w * kx)), max(1, round(h * ky))
        pm = cv2.resize(pm, (sw, sh), interpolation=cv2.INTER_AREA)
        half = np.array([[1.0, 0.0, 0.5], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]])
        M = M @ np.linalg.inv(half) @ np.diag([w / sw, h / sh, 1.0]) @ half
    wp = cv2.warpPerspective(pm, M, (w, h), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    wa = np.clip(wp[..., 3:4], 0.0, 255.0)
    rgb = np.where(wa > 0.5, np.clip(wp[..., :3] / np.maximum(wa / 255.0, 1e-4), 0.0, 255.0), 0.0)
    out = np.zeros((h, w, 4), dtype=np.uint8)
    out[..., :3] = np.rint(rgb).astype(np.uint8)
    out[..., 3] = np.rint(wa[..., 0]).astype(np.uint8)
    return out


def _warp_rgba_bend(rgba, tree, name, vals, size, spacing):
    """Warp a `bend` layer using `layer_motion.points` on a triangulated mesh over its bounding box."""
    from scipy.ndimage import map_coordinates

    w, h = size
    ys = np.flatnonzero(rgba[..., 3].any(axis=1))
    if not len(ys):
        return np.zeros((h, w, 4), dtype=np.uint8)
    xs = np.flatnonzero(rgba[ys[0]:ys[-1] + 1, :, 3].any(axis=0))
    x0, y0, x1, y1 = max(0, int(xs[0]) - 2), max(0, int(ys[0]) - 2), min(w, int(xs[-1]) + 3), min(h, int(ys[-1]) + 3)
    step = max(4, min(int(spacing), max(4, (x1 - x0) // 4), max(4, (y1 - y0) // 4)))
    gx = np.r_[x0:x1:step, x1].astype(np.float64)
    gy = np.r_[y0:y1:step, y1].astype(np.float64)
    rest = np.stack(np.meshgrid(gx, gy), axis=-1).reshape(-1, 2)
    idx = np.arange(len(rest)).reshape(len(gy), len(gx))
    a = idx[:-1, :-1].ravel()
    b, c, d = a + 1, a + len(gx), a + len(gx) + 1
    faces = np.vstack([np.column_stack([a, b, d]), np.column_stack([a, d, c])])
    import layer_motion

    moved = layer_motion.points(tree, name, vals, rest)
    uv = np.full((2, h, w), -2.0, dtype=np.float64)
    for face in faces:
        tri = moved[face]
        tx0, ty0 = np.maximum(np.floor(tri.min(axis=0)).astype(int), 0)
        tx1, ty1 = np.minimum(np.ceil(tri.max(axis=0)).astype(int), [w, h])
        basis = (tri[1:] - tri[0]).T
        if tx1 <= tx0 or ty1 <= ty0 or abs(np.linalg.det(basis)) < 1e-9:
            continue
        yy, xx = np.mgrid[ty0:ty1, tx0:tx1]
        pix = np.stack([xx, yy], axis=-1) + 0.5
        bary = (pix - tri[0]) @ np.linalg.inv(basis).T
        inside = (bary.min(axis=-1) >= -1e-6) & (bary.sum(axis=-1) <= 1.0 + 1e-6)
        src = rest[face]
        coords = bary[inside] @ (src[1:] - src[0]) + src[0] - 0.5
        uv[:, yy[inside], xx[inside]] = coords[:, ::-1].T
    im = Image.fromarray(rgba, "RGBA")
    premul = np.asarray(im.convert("RGBa"))
    out_pm = np.stack([map_coordinates(ch, uv, order=1, mode="grid-constant")
                       for ch in premul.transpose(2, 0, 1)], axis=-1)
    return np.asarray(Image.frombytes("RGBa", (w, h), out_pm.tobytes()).convert("RGBA"))


def _walk_limb_phases(parts_by_name: dict[str, dict], active: dict[str, dict]) -> dict[str, float]:
    """Compute walk phase offsets (0.0 or 0.5) purely from tree `role`, `side`, `parent`/`of` and `joint` positions.

    Never inspects part names. Identifies sided limbs belonging to each character, splits upper limbs (arms,
    smaller `joint.y`) from lower limbs (legs, larger `joint.y`) by joint height (or trunk box midpoint), and
    counter-phases opposite sides and same-side upper vs lower limbs (`l` lower + `r` upper at 0.0; `r` lower
    + `l` upper at 0.5).
    """
    def _joint_y(row: dict) -> float | None:
        j = row.get("joint")
        if isinstance(j, dict) and isinstance(j.get("y"), (int, float)):
            return float(j["y"])
        bx = row.get("box")
        if isinstance(bx, (list, tuple)) and len(bx) == 4:
            return 0.5 * (float(bx[1]) + float(bx[3]))
        return None

    def _char_root(name: str) -> str | None:
        seen, cur, found = set(), name, None
        while cur and cur in parts_by_name and cur not in seen:
            seen.add(cur)
            r = parts_by_name[cur]
            if r.get("role") == "character":
                found = cur
            nxt = r.get("of") if (r.get("of") in parts_by_name and parts_by_name[r["of"]].get("role") == "character") else r.get("parent")
            cur = nxt
        return found

    def _limb_root_and_side(name: str):
        """Walk up `parent` to find the topmost sided character limb root (e.g. shoulder/hip) and side."""
        seen, cur = set(), name
        side, limb_root = None, None
        while cur and cur in parts_by_name and cur not in seen:
            seen.add(cur)
            r = parts_by_name[cur]
            s = r.get("side")
            if s in ("l", "r"):
                if side is None:
                    side = s
                if r.get("role") == "character" and s == side:
                    limb_root = cur
            cur = r.get("parent")
        return limb_root, side

    # Collect limb roots per character across all active rows (and any sided character rows in the tree for height reference).
    char_roots: dict[str, dict[str, tuple[str, float]]] = {}  # char_id -> {limb_root: (side, y)}
    active_info: dict[str, tuple[str, str, str]] = {}  # active_name -> (char_id, limb_root, side)
    for name in parts_by_name:
        r = parts_by_name[name]
        if r.get("role") != "character" or r.get("side") not in ("l", "r"):
            continue
        cid = _char_root(name)
        lroot, side = _limb_root_and_side(name)
        if cid and lroot and side:
            jy = _joint_y(parts_by_name[lroot])
            if jy is not None:
                char_roots.setdefault(cid, {})[lroot] = (side, jy)

    for name in active:
        if name not in parts_by_name:
            continue
        cid = _char_root(name)
        lroot, side = _limb_root_and_side(name)
        if cid and lroot and side:
            jy = _joint_y(parts_by_name[lroot])
            if jy is not None:
                char_roots.setdefault(cid, {})[lroot] = (side, jy)
                active_info[name] = (cid, lroot, side)

    # Compute upper/lower split y for each character from its sided limb joints (or trunk box midpoint).
    split_y: dict[str, float] = {}
    for cid, limbs in char_roots.items():
        ys = [y for _, y in limbs.values()]
        if ys and (max(ys) - min(ys)) > 4.0:
            split_y[cid] = 0.5 * (min(ys) + max(ys))
        else:
            # Fallback: midpoint of the unsided character carrier (trunk) box, or union of character boxes.
            trunk_ys = []
            for pname, prow in parts_by_name.items():
                if prow.get("role") == "character" and prow.get("side") is None and _char_root(pname) == cid:
                    bx = prow.get("box")
                    if isinstance(bx, (list, tuple)) and len(bx) == 4:
                        trunk_ys.append(0.5 * (float(bx[1]) + float(bx[3])))
            split_y[cid] = (sum(trunk_ys) / len(trunk_ys)) if trunk_ys else (ys[0] if ys else 0.0)

    phases: dict[str, float] = {}
    for name, (cid, lroot, side) in active_info.items():
        _, jy = char_roots[cid][lroot]
        band = "upper" if jy < split_y[cid] else "lower"
        # Contralateral counter-phase: (r upper, l lower) -> 0.0; (l upper, r lower) -> 0.5.
        if (side == "l" and band == "upper") or (side == "r" and band == "lower"):
            phases[name] = 0.5
        else:
            phases[name] = 0.0
    return phases


def _scale_idle_run(run: dict, scale: float = 0.35) -> dict:
    """Scale a motion run and every tied driver beneath it for `idle` mode."""
    lo, hi = run["range"]
    out = {**run, "range": (lo * scale, hi * scale)}
    if out.get("tied"):
        out["tied"] = {**out["tied"], "run": _scale_idle_run(out["tied"]["run"], scale)}
    return out


def _layerset_pose_value(row, run, u: float, mode: str | None, phase_offset: float = 0.0) -> float:
    """The value at phase `u`: the plain loop, a third of it for `idle`, contralateral counter-phase for `walk`."""
    import layer_motion

    if mode == "idle":
        run = _scale_idle_run(run, 0.35)
    elif mode == "walk":
        u += phase_offset
    return layer_motion.loop_value(run, u)


def layerset_rig(step, dest, resolve):
    """Animate a `layerset.json` (with `tree.json`) via `layer_motion`, using finished joint paint and adding none."""
    from copy import copy
    import layer_motion
    import layer_tree
    import layerset

    stack = layerset.load(resolve(step["layerset"]))
    if stack.tree is None:
        raise ValueError("cutoutrig with a layerset needs tree.json beside layerset.json")
    tree = stack.tree
    parts_by_name = layer_tree.row_map(tree)
    size = (stack.width, stack.height)
    w, h = size
    visible = [la for la in stack.ordered() if (la.visible or stack.moved_shadow(la)) and la.opacity > 0 and la.bbox()]
    if not visible:
        raise ValueError("layerset has no visible layers")
    layer_by_name = {la.name: la for la in stack.ordered()}
    clip_of = {la.name: layer_by_name[row["clip_to"]] for la in visible
               if (row := parts_by_name.get(la.name) or {}).get("clip_to") in layer_by_name}

    needed_faces = {}
    for la in visible:
        faces = (parts_by_name.get(la.name) or {}).get("faces") or {}
        if faces.get("back") and faces["back"] in layer_by_name:
            needed_faces[la.name] = faces["back"]

    mode = step.get("motion")
    active, still = layer_motion.running(tree, [la.name for la in visible], step.get("play") or ({"*": True} if mode else None),
                                         faces=needed_faces.values())
    if not active:
        raise ValueError("nothing would move: give `seconds` in the tree's motion, or `play`, for example {\"*\": true}. "
                         + "; ".join(f"{s['name']}: {s['why']}" for s in still))

    count = int(step["count"])
    duration = count / float(step["fps"])
    # Prepare seamless textures for any flowing layers before computing clip loop counts.
    flow_infos = {}
    flow_report = []
    for name, r in active.items():
        if r["kind"] == "flow" and name in layer_by_name:
            fi = layer_motion.prepare_flow(layer_by_name[name].rgba, parts_by_name[name])
            flow_infos[name] = fi
            flow_report.append({
                "layer": name,
                "speed_px_s": round(float(r["speed"]), 3),
                "tile_len_px": fi["tile_w"],
                "blended": fi["blended"],
                "overlap_px": fi["overlap_px"],
                "seam_before": fi["seam_before"],
                "seam_after": fi["seam_after"],
                "max_step_after": fi["max_step_after"],
            })

    # A loop closes, so every part makes a whole number of its own loops in the clip.
    loops = {}
    flow_shifts: dict[str, list[float]] = {}
    for name, r in active.items():
        if r["kind"] == "flow" and name in flow_infos:
            fi = flow_infos[name]
            tile_len = fi["tile_w"] / fi["s_scale"]
            speed = float(r["speed"])
            if step.get("loop", True):
                cycles = max(1, round(duration * abs(speed) / max(tile_len, 1.0)))
                signed = cycles if speed >= 0.0 else -cycles
                loops[name] = signed
                eff_speed = (cycles * tile_len) / max(duration, 1e-9)
                if not mode and abs(speed) > 1e-6 and abs(eff_speed / abs(speed) - 1.0) > 0.2:
                    still.append({"name": name, "why": f"flows at {eff_speed:.3g} px/s instead of {abs(speed):g}, as the clip has to close"})
                flow_shifts[name] = [(i / float(count)) * signed * tile_len for i in range(count)]
            else:
                loops[name] = 1 if speed >= 0.0 else -1
                flow_shifts[name] = [(i / float(step["fps"])) * speed for i in range(count)]
        else:
            loops[name] = (max(1, round(duration / abs(r["seconds"]))) if not mode else 1) * (1 if r["seconds"] > 0 else -1)
            if not mode:
                real = duration / abs(loops[name])
                if abs(real / abs(r["seconds"]) - 1) > 0.2:
                    still.append({"name": name, "why": f"takes {real:.3g} s a loop instead of {abs(r['seconds']):g}, as the clip has to close; "
                                                       "give the clip a multiple of its seconds"})

    walk_phases = _walk_limb_phases(parts_by_name, active) if mode == "walk" else {}
    non_flow_active = {n: r for n, r in active.items() if r["kind"] != "flow"}
    poses = []
    for i in range(count):
        u = i / float(count) if step.get("loop", True) else (i / float(max(1, count - 1)))
        poses.append({name: _layerset_pose_value(parts_by_name[name], r, u * loops[name], mode, walk_phases.get(name, 0.0))
                      for name, r in non_flow_active.items()})

    # Save finished layers as given (zero joint paint added) and build rig.json metadata.
    (dest / "layers").mkdir(parents=True, exist_ok=True)
    (dest / "frames").mkdir(parents=True, exist_ok=True)
    rig_layers, bones, rig_parts = {}, {}, {}
    export_list = list(visible) + [layer_by_name[fn] for fn in sorted({*needed_faces.values(), *(c.name for c in clip_of.values())})
                                   if fn not in {la.name for la in visible}]
    for la in export_list:
        rel = f"layers/{la.name}.png"
        Image.fromarray(la.rgba, "RGBA").save(dest / rel)
        rig_layers[la.name] = rel
    for la in visible:
        trow = parts_by_name.get(la.name) or {}
        j = trow.get("joint")
        box = la.bbox()
        piv = [float(j["x"]), float(j["y"])] if isinstance(j, dict) and "x" in j and "y" in j else [
            (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0]
        bone_entry = {"pivot": piv, "parent": layer_motion._carrier(trow)}
        if la.name in non_flow_active:
            bone_entry["keys"] = [{"frame": i, "value": round(poses[i][la.name], 4)} for i in range(count)]
        elif la.name in flow_shifts:
            bone_entry["keys"] = [{"frame": i, "shift_px": round(flow_shifts[la.name][i], 4)} for i in range(count)]
        bones[la.name] = bone_entry
        rig_parts[la.name] = {"layer": la.name, "bone": la.name, "motion": trow.get("motion")}
        if stack.rest_shadow(la) or stack.moved_shadow(la):
            rig_parts[la.name].update(visible=la.visible, blend=la.blend,
                                      rest_only=stack.rest_shadow(la), moved_only=stack.moved_shadow(la))
        if carrier := stack.rest_patch_carrier(la):
            rig_parts[la.name].update(rest_only=True, seen_of=carrier)
        if la.name in clip_of:
            rig_parts[la.name]["clip_to"] = trow["clip_to"]

    # Export pixel-less ancestor bones (e.g. a rope's `NAME_turn` pivot) referenced by exported bones.
    pending = [b["parent"] for b in bones.values() if b.get("parent")]
    while pending:
        anc = pending.pop()
        if anc in bones or anc not in parts_by_name:
            continue
        trow = parts_by_name[anc]
        j = trow.get("joint")
        piv = [float(j["x"]), float(j["y"])] if isinstance(j, dict) and "x" in j and "y" in j else [0.0, 0.0]
        parent = layer_motion._carrier(trow)
        bone_entry = {"pivot": piv, "parent": parent}
        if anc in non_flow_active:
            bone_entry["keys"] = [{"frame": i, "value": round(poses[i][anc], 4)} for i in range(count)]
        bones[anc] = bone_entry
        if parent:
            pending.append(parent)

    # Write ORA preserving visible and hidden face layers.
    ora_stack = copy(stack)
    ora_stack.layers = export_list
    ora_stack.export_ora(dest)

    shadow_fits = layer_motion.shadow_fits(tree, visible, non_flow_active.keys())
    # Identify shadows whose caster moves (not directly carried by a moving parent) and their receiver clip masks.
    shadow_drivers = {}
    shadow_clips = {}
    shadow_stats = {}
    vis_by_name = {la.name: la for la in visible}
    for la in visible:
        trow = parts_by_name.get(la.name)
        if trow and trow.get("role") in ("shadow", "reflection") and trow.get("of"):
            drv = layer_motion.caster_drivers(tree, la.name, non_flow_active.keys())
            if drv:
                shadow_drivers[la.name] = drv
                shadow_stats[la.name] = {"layer": la.name, "of": trow["of"], "modes": [], "ons": [], "whys": [],
                                         "min_opacity": 1.0, "max_shift_px": 0.0}
                recv_names = []
                if trow.get("on") in vis_by_name:
                    recv_names = [trow["on"]]
                elif trow.get("over"):
                    recv_names = [r for r in trow["over"] if r in vis_by_name]
                elif trow.get("parent") in vis_by_name and trow["parent"] not in non_flow_active:
                    recv_names = [trow["parent"]]
                if recv_names:
                    clip_a = np.maximum.reduce([vis_by_name[rn].alpha for rn in recv_names]).astype(np.float64) / 255.0
                    shadow_clips[la.name] = clip_a[..., None]

    # Render frames via layer_motion.matrix / points / facing / shadow_motion / render_flow.
    grouped = layer_motion.bend_members(tree)
    has_bend, shared_bend = {}, {}
    for la in {x.name: x for x in (*visible, *clip_of.values())}.values():
        chain = layer_motion.motion_chain(tree, la.name, parts_by_name, grouped) if la.name in parts_by_name else ()
        bends = [r["name"] for r in chain if r["name"] in non_flow_active and r["motion"]["kind"] == "bend"]
        has_bend[la.name] = bool(bends)
        shared_bend[la.name] = next((grouped[n] for n in bends if n in grouped), None)
    patch_drivers = {
        la.name: [r["name"] for r in layer_motion.motion_chain(tree, carrier, parts_by_name, grouped)]
        for la in visible if (carrier := stack.rest_patch_carrier(la))
    }
    render_layers = []
    corrections = {}
    batches = [part for batch in layer_motion.material_batches(visible, grouped)
               for part in ([[la] for la in batch] if any(la.name in clip_of or la.name in patch_drivers for la in batch) else [batch])]
    for batch in batches:
        front = batch[-1]
        if len(batch) > 1:
            material = Image.new("RGBA", size)
            for member in batch:
                material.alpha_composite(Image.fromarray(member.rgba))
            front = front.copy(rgba=np.asarray(material))
        render_layers.append(front)
        corrections[front.name] = [m for m in batch if m.extra.get("carry", {}).get("residual") is not None]

    files, bounds = [], None
    spacing = int(step.get("spacing", 16))

    def posed(rgba, box, name, vals):
        """Pixels of a layer where the pose of `name` puts them."""
        if shared_bend[name]:
            pixels = layer_motion.warp_bend(rgba, tree, name, vals, shared_bend[name], box, (0, 0, w, h))
            np.divide(pixels[..., :3], pixels[..., 3:4], out=pixels[..., :3], where=pixels[..., 3:4] > 0)
            return np.rint(255 * pixels).astype(np.uint8)
        if has_bend[name]:
            return _warp_rgba_bend(rgba, tree, name, vals, size, spacing)
        return _warp_rgba_projective(rgba, layer_motion.matrix(tree, name, vals), size)

    for i, vals in enumerate(poses):
        canvas = np.zeros((h, w, 4), dtype=np.float64)
        for la in render_layers:
            if any(vals.get(n) for n in patch_drivers.get(la.name, ())):
                continue
            if not la.visible and la.name not in shadow_drivers:
                continue
            src_la = la
            op_scale = 1.0
            if la.name in shadow_drivers:
                bx = la.bbox()
                sh = layer_motion.shadow_motion(tree, la.name, vals, box=bx, fit=shadow_fits.get(la.name))
                M = sh["matrix"]
                op_scale = float(sh["opacity"])
                st = shadow_stats[la.name]
                if sh["mode"] != "rest":
                    st["modes"].append(sh["mode"])
                if sh.get("on"):
                    st["ons"].append(sh["on"])
                if sh.get("why"):
                    st["whys"].append(sh["why"])
                st["min_opacity"] = min(st["min_opacity"], op_scale)
                if bx:
                    cx, cy = (bx[0] + bx[2]) * 0.5, (bx[1] + bx[3]) * 0.5
                    wp = float(M[2, 0] * cx + M[2, 1] * cy + M[2, 2])
                    if abs(wp) > 1e-6:
                        mx = float(M[0, 0] * cx + M[0, 1] * cy + M[0, 2]) / wp
                        my = float(M[1, 0] * cx + M[1, 1] * cy + M[1, 2]) / wp
                        st["max_shift_px"] = max(st["max_shift_px"], float(np.hypot(mx - cx, my - cy)))
                moved = _warp_rgba_projective(src_la.rgba, M, size)
            elif la.name in flow_infos:
                moved = layer_motion.render_flow(src_la.rgba, flow_infos[la.name], flow_shifts[la.name][i])
                parent = layer_motion._carrier(parts_by_name.get(la.name) or {})
                if parent and parent in parts_by_name:
                    side = layer_motion.facing(tree, parent, vals)
                    if side != "front":
                        continue
                    M_p = layer_motion.matrix(tree, parent, vals)
                    moved = _warp_rgba_projective(moved, M_p, size)
            elif la.name in parts_by_name:
                side = layer_motion.facing(tree, la.name, vals)
                if side == "edge":
                    continue
                if side == "back":
                    if la.name not in needed_faces:
                        continue  # hidden by what carries it
                    src_la = layer_by_name[needed_faces[la.name]]
                moved = posed(src_la.rgba, src_la.bbox(), la.name, vals)
            else:
                moved = src_la.rgba
            sa = (moved[..., 3:4].astype(np.float64) / 255.0) * la.opacity * op_scale
            if la.name in clip_of:  # The opening goes with what carries it, not with the part inside.
                opening = clip_of[la.name]
                edge = posed(opening.rgba, opening.bbox(), opening.name, vals)[..., 3:4] if opening.bbox() else np.zeros((h, w, 1))
                sa = sa * (edge / 255.0) * opening.opacity
            if la.name in shadow_clips:
                sa = sa * shadow_clips[la.name]
            srgb = moved[..., :3].astype(np.float64)
            if la.blend == "multiply":
                srgb = canvas[..., :3] * (srgb / 255.0)
            elif la.blend == "screen":
                srgb = 255.0 - (255.0 - canvas[..., :3]) * (255.0 - srgb) / 255.0
            out_a = sa + (canvas[..., 3:4] / 255.0) * (1.0 - sa)
            out_rgb = np.where(out_a > 1e-6, (srgb * sa + canvas[..., :3] * (canvas[..., 3:4] / 255.0) * (1.0 - sa)) / np.maximum(out_a, 1e-6), 0.0)
            if la.blend == "add":  # Light sums up premultiplied; clipping each source first would dim it.
                out_a = np.minimum(1.0, sa + canvas[..., 3:4] / 255.0)
                total = srgb * sa + canvas[..., :3] * (canvas[..., 3:4] / 255.0)
                out_rgb = np.where(out_a > 1e-6, np.minimum(255.0 * out_a, total) / np.maximum(out_a, 1e-6), 0.0)
            canvas[..., :3] = out_rgb
            canvas[..., 3:4] = out_a * 255.0
            for member in corrections[la.name]:
                carry = member.extra["carry"]
                weight = layer_motion.carried_fade(tree, member.name, member.bbox(), vals, carry.get("fade_over"))
                if weight:
                    canvas[..., :3] = np.where(out_a > 1e-6, np.clip(canvas[..., :3] + carry["residual"] * weight * member.opacity, 0, 255), 0)
        frame = Image.fromarray(np.clip(np.rint(canvas), 0, 255).astype(np.uint8), "RGBA")
        if bounds is None:
            bounds = frame.getchannel("A").getbbox()
        leaf = f"frames/{i:04}.png"
        frame.save(dest / leaf)
        files.append(leaf)

    shadows_report = []
    for st in shadow_stats.values():
        dom_mode = st["modes"][0] if st["modes"] else "left"
        if dom_mode != "left" and st["max_shift_px"] <= 1e-3 and st["min_opacity"] >= 0.999:
            dom_mode = "left"
        rec = {"layer": st["layer"], "of": st["of"], "mode": dom_mode,
               "min_opacity": round(st["min_opacity"], 4), "max_shift_px": round(st["max_shift_px"], 2)}
        if st["ons"]:
            rec["on"] = st["ons"][0]
        if fit := shadow_fits.get(st["layer"]):
            rec.update({k: fit[k] for k in ("match", "status", "error") if k in fit})
        if st["whys"]:
            rec["why"] = st["whys"][0]
        elif dom_mode == "left":
            rec["why"] = "caster moved without measurable shadow displacement"
        shadows_report.append(rec)

    left, top, right, bottom = bounds or (0, 0, w, h)
    clip_name = mode or "tree"
    playback = dict(fps=step["fps"], loop=step.get("loop", False),
                    pivot=step.get("pivot", [(left + right) / (2 * w), bottom / h]),
                    pixels_per_unit=step.get("pixels_per_unit", (bottom - top) / step.get("height", 1)),
                    sockets=step.get("sockets", {}))
    rig = {
        "source": "layerset", "joint_paint_added": False, "loops": loops, "still": still,
        "shadows": shadows_report, "flow": flow_report,
        "size": [w, h], "count": count, "fps": step["fps"], "loop": step.get("loop", False),
        "bones": bones, "parts": rig_parts,
        "facings": {clip_name: {"order": [la.name for la in visible]}},
        "layers": rig_layers, "clips": [{"name": clip_name, "frames": files}],
        **playback,
    }
    if tree.get("bend_groups"):
        rig["bend_groups"] = tree["bend_groups"]
    sprites._json(dest / "frames/playback.json", playback)
    path = dest / "rig.json"
    sprites._json(path, rig)
    return path


def run(step, dest, resolve, render):
    if step.get("layerset") is not None:
        return layerset_rig(step, dest, resolve)
    sources = [sprites._read(resolve(ref)) for ref in step["images"]]
    size = sources[0].size
    ready, facts, masks = {}, None, []
    if "part_tree" in step:
        step, ready, facts = part_rig(step, resolve, sources[0])
    else:
        masks = [sprites._read(resolve(ref)).convert("L") for ref in step.get("masks", [])]
    if any(im.size != size for im in sources + masks):
        raise ValueError("Register images and masks on one canvas")
    exact, pixel_exact_report = sprites._pixel_exact_choice(
        sources, step.get("pixel_exact"), resampling="bilinear"
    )
    _, background = sprites._pixel_exact_assets(sources) if exact else ([], (0, 0, 0))
    rig = {k: step[k] for k in ("bones", "parts", "facings", "count", "fps", "loop")}
    rig.update(size=size, layers={}, clips=[], pixel_exact=exact,
               pixel_exact_auto=bool(pixel_exact_report["auto_selected"]),
               pixel_exact_report=pixel_exact_report)
    layers = {}
    (dest / "layers").mkdir()
    (dest / "frames").mkdir()
    for name, spec in step["layers"].items():
        image = ready[name] if name in ready else sources[spec["image"]].copy()
        if "mask" in spec:
            image.putalpha(ImageChops.multiply(image.getchannel("A"), masks[spec["mask"]]))
        if exact:
            image = sprites._normalize_transparent_bg(image, background)
        layers[name] = image
        rig["layers"][name] = f"layers/{name}.png"
        image.save(dest / rig["layers"][name])
    for part in rig["parts"].values():
        if "blend" in part:
            part["mesh"] = bind(part, step["bones"], size, step["spacing"])
        if "chain" in part and "mesh" not in part:
            part["mesh"] = bind_chain(part, step["bones"], layers[part["layer"]], step["spacing"])
    timeline = [pose(step, i) for i in range(step["count"])]
    bounds, lost = None, []
    feet = {name: [] for name in (facts["legs"] if facts else ())}
    for index, (name, facing) in enumerate(sorted(step["facings"].items())):
        order = [(step["parts"][p], facing.get("swaps", {}).get(p, step["parts"][p]["layer"]))
                 for p in facing["order"]]
        if index == 0:
            stack = [{"name": layer, "input": dest / rig["layers"][layer]} for _, layer in order]
            stack.extend({"name": k, "input": dest / rig["layers"][k], "visible": False}
                         for k in sorted(set(layers) - {v for _, v in order}))
            sprites.sprites({"kind": "layers", "layers": stack}, dest, Path, None)
            comp_path = dest / "composite.png"
            if exact and comp_path.is_file():
                with Image.open(comp_path) as comp:
                    normalized = sprites._normalize_transparent_bg(comp.convert("RGBA"), background)
                normalized.save(comp_path)
        files = []
        for i, world in enumerate(timeline):
            frame = sprites._exact_canvas(size, background) if exact else Image.new("RGBA", size)
            for part, layer in order:
                moved = deform(layers[layer], part, world, step, i, pixel_exact=exact,
                               background=background if exact else None)
                frame.alpha_composite(moved)
                if layer in feet:
                    feet[layer].append(check.lowest(np.asarray(moved.getchannel("A"))))
            if exact:
                frame = sprites._normalize_transparent_bg(frame, background)
            leaf = f"frames/{index * len(timeline) + i:04}.png"
            if bounds is None:
                bounds = frame.getchannel("A").getbbox()
            frame.save(dest / leaf)
            files.append(leaf)
        rig["clips"].append({"name": name, "frames": files})
    w, h = size
    left, top, right, bottom = bounds or (0, 0, w, h)
    playback = dict(fps=step["fps"], loop=step["loop"],
                    pivot=step.get("pivot", [(left+right)/(2*w), bottom/h]),
                    pixels_per_unit=step.get("pixels_per_unit", (bottom-top)/step.get("height", 1)),
                    sockets=step.get("sockets", {}))
    rig.update(playback)
    if facts:
        shown = [np.asarray(Image.open(dest / leaf).getchannel("A")) for leaf in rig["clips"][0]["frames"]]
        joints = facts.pop("open_at")
        rig["figure"] = {k: facts[k] for k in ("view", "facing", "from", "signs", "joints", "bent", "still", "holds", "pieces")}
        if facts.get("keypoints") is not None:
            rig["figure"]["keypoints"] = facts["keypoints"]
        rest = np.asarray(sources[0].getchannel("A"))
        order = next(iter(step["facings"].values()))["order"]
        hanging, paint = check.pieces(layers, order, step["bones"], {j["bone"]: (*j["at"], j["radius"]) for j in joints if "chain" in step["parts"].get(j["bone"], {})})
        for i, world in enumerate(timeline):
            def moved(name, mask):
                alpha = Image.fromarray(paint[name] if mask is None else np.where(mask, 255, 0).astype(np.uint8))
                moved_image = deform(Image.merge("RGBA", [alpha] * 4), step["parts"][name], world, step, i,
                                     pixel_exact=exact)
                return np.asarray(moved_image.getchannel("A")) > 127
            lost += check.loose(hanging, moved, i)
        rig["check"] = {"loose": lost + check.adrift(shown, rest), "gaps": check.gaps(shown, rest, joints, timeline), "outside": check.outside(layers, facts.pop("outline"))}
        for line in facts.pop("lines"):                        # a limb that came off its body is open somewhere on its bones
            part = rig["parts"][line["part"]]
            at = np.concatenate([np.linspace(a, b, 60) for a, b in zip(line["points"], line["points"][1:])])
            weights = weigh(part, step["bones"], at)
            x, y = np.clip(np.floor(at).astype(int), 0, np.subtract(size, 1)).T
            rig["check"]["gaps"] += check.breaks(shown, line["part"], [bend(at, weights, step, part, w, i) for i, w in enumerate(timeline)], rest[y, x] > 127)
        if step["motion"] == "walk":
            rig["check"]["walk"] = check.steps(feet, facts["height"])
    sprites._json(dest / "frames/playback.json", playback)
    path = dest / "rig.json"
    sprites._json(path, rig)
    return path


def asset(step, path, provenance):
    rig = json.loads(path.read_text())
    pages, frames, clips = [], [], []
    for clip in rig["clips"]:
        keys = []
        for i, image in enumerate(clip["frames"]):
            dt = round((i+1)*1000/step["fps"]) - round(i*1000/step["fps"])
            keys.append({"frame": len(frames), "duration_ms": dt})
            frames.append({"page": len(pages), "rect": [0, 0, *rig["size"]]})
            pages.append({"image": image, "size": rig["size"], "alpha": "straight", "maps": {}})
        clips.append({"name": clip["name"], "direction": None, "loop": step["loop"], "keys": keys})
    return {"schema": asset25d.VERSION, "pages": pages, "frames": frames, "directions": [], "clips": clips,
            "pivot": rig["pivot"], "pixels_per_unit": rig["pixels_per_unit"],
            "fps": rig["fps"], "sockets": rig["sockets"], "attachments": {"rig": path.name, **{
                "layer_" + k: v for k, v in rig["layers"].items()}}, "provenance": provenance}


def measure(step, path):
    """Structural checks on the finished frames of a partsplit rig. Hand-made rigs are the caller's to judge."""
    found = json.loads(Path(path).read_text(encoding="utf-8")).get("check", {})
    out = {"closed_joints": not found.get("gaps"), "own_outline": not found.get("outside"),
           "whole_figure": not found.get("loose"),
           "walk_steps": found.get("walk", {"ok": True})["ok"], "why": {}}
    if parts := sorted({g["joint"] for g in found.get("gaps", ())}):
        out["why"]["closed_joints"] = (f"{', '.join(parts)} came open. Generate the figure with its arms and legs away from the body "
                                       "and nothing in front of them, or move the whole picture with a video block such as guidedvideo")
    if loose := sorted({p["part"] for p in found.get("loose", ())}):
        out["why"]["whole_figure"] = (f"a piece of {', '.join(loose)} comes off in frame {min(p['frame'] for p in found['loose'])}. Look in tree.json whether "
                                      "it hangs on the right part, for example a hand on the other arm, and set parents or phrases in partsplit")
    if layers := [o["layer"] for o in found.get("outside", ())]:
        out["why"]["own_outline"] = f"{', '.join(layers)} painted beyond the figure's outline. Give the step the figure on a clear background"
    if why := found.get("walk", {}).get("why"):
        out["why"]["walk_steps"] = "; ".join(why)
    return out


def warnings(step, dest):
    rig = json.loads((Path(dest) / "rig.json").read_text(encoding="utf-8"))
    notes = []
    if rig.get("pixel_exact_auto"):
        why = (rig.get("pixel_exact_report") or {}).get("reason") or "measured pixel grid and small palette"
        notes.append(f"Pixel-art exact mode was chosen automatically ({why}); nearest resampling kept whole source pixels and preserved alpha levels.")
    if "figure" not in rig:
        return notes
    seen = rig["figure"]
    facing = f", facing {seen['facing']}" if seen["facing"] else ""
    notes.append(f"View used: {seen['view']}{facing} (from {seen['from']}). Set view or facing if that is wrong.")
    if guessed := [n for n, j in seen["joints"].items() if j["from"] == "shape" and n not in seen.get("still", ())]:
        notes.append(f"No sure knee or elbow points for {', '.join(guessed)}: they bend half way along.")
    holds = seen.get("holds", ())
    if holds:
        notes.append(f"{', '.join(holds)}: holding something, so the drawn pose is kept" +
                     (" and moves with the body." if set(holds) <= set(seen["still"]) else "; the arm swings a little as a whole."))
    if bent := [n for n in seen.get("bent", ()) if n not in holds]:
        notes.append(f"{', '.join(bent)}: generated with a bent elbow, which is kept; the arm swings a little as a whole. "
                     "For arms that hang down, generate them straight and away from the body.")
    if still := [n for n in seen.get("still", ()) if n not in holds]:
        notes.append(f"{', '.join(still)}: only the far end is visible, so it moves with the body.")
    if seen.get("pieces", 1) > 1:
        notes.append(f"The figure mask is in {seen['pieces']} separate pieces: something in front of the figure, such as a thing it holds, "
                     "is not in the mask and leaves a hole. Split with partsplit held=true, or segment it together with the person, to keep it.")
    return notes
