"""Blender side: build a scene and render every part alone and whole.

blender -b --factory-startup -P render.py -- SCENE OUT [--preview] [--samples N] [--only a,b] [--scale S]

For each part two pictures with the same camera and light. `lit`: every other part is there but unseen by the camera, so its
shadows and bounced light fall on this one. `clean`: only scenery and lamps are there, nothing that can be lifted.
What `lit` is darker by belongs to the things that throw it. Small pictures with one caster at a time tell how much is
whose (`casts`). Small pictures of the whole scene without each thing (`without`) are there to check the lifted scene.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import kit  # noqa: E402
import scenes  # noqa: E402


def setup(samples, threads):
    s = bpy.context.scene
    s.render.engine = "CYCLES"
    c = s.cycles
    c.device, c.samples, c.use_adaptive_sampling, c.adaptive_threshold = "CPU", samples, True, .03
    c.adaptive_min_samples = 24
    c.max_bounces, c.diffuse_bounces, c.glossy_bounces, c.transmission_bounces, c.transparent_max_bounces = 6, 3, 3, 3, 8
    c.sample_clamp_indirect = 4
    c.use_denoising = False
    c.seed = 7
    c.pixel_filter_type, c.filter_width = "BLACKMAN_HARRIS", 1.5
    s.render.film_transparent = True
    s.render.threads_mode, s.render.threads = "FIXED", threads
    s.render.use_persistent_data = True
    s.view_settings.view_transform = "Raw"
    v = s.view_layers[0]
    v.use_pass_z = v.use_pass_normal = v.use_pass_diffuse_color = True
    v.cycles.denoising_store_passes = True


def nodes(tmp):
    """Denoise with colour and normal helpers and write one multilayer file."""
    s = bpy.context.scene
    s.use_nodes = True
    t = s.node_tree
    t.nodes.clear()
    r = t.nodes.new("CompositorNodeRLayers")
    d = t.nodes.new("CompositorNodeDenoise")
    d.use_hdr = True
    t.links.new(r.outputs["Image"], d.inputs[0])
    t.links.new(r.outputs["Denoising Normal"], d.inputs["Normal"])
    t.links.new(r.outputs["Denoising Albedo"], d.inputs["Albedo"])
    o = t.nodes.new("CompositorNodeOutputFile")
    o.base_path = str(tmp)
    o.format.file_format, o.format.color_depth, o.format.color_mode = "OPEN_EXR", "32", "RGBA"
    o.format.exr_codec = "ZIP"
    o.file_slots.clear()
    for name, sock in (("rgb", d.outputs[0]), ("a", r.outputs["Alpha"]), ("z", r.outputs["Depth"]),
                       ("alb", r.outputs["Denoising Albedo"]), ("nor", r.outputs["Denoising Normal"])):
        o.file_slots.new(name + "_")
        t.links.new(sock, o.inputs[-1])


def read(tmp, name, box):
    files = sorted(Path(tmp).glob(f"{name}_*.exr"))
    im = bpy.data.images.load(str(files[-1]), check_existing=False)
    im.colorspace_settings.name = "Non-Color"
    w, h = im.size
    a = np.empty(w * h * 4, np.float32)
    im.pixels.foreach_get(a)
    bpy.data.images.remove(im)
    a = a.reshape(h, w, 4)[::-1]
    W, H = canvas()
    if (w, h) == (W, H):
        a = a[box[1]:box[3], box[0]:box[2]]
    return a


def canvas():
    r = bpy.context.scene.render
    return round(r.resolution_x * r.resolution_percentage / 100), round(r.resolution_y * r.resolution_percentage / 100)


def view(points):
    """World points to (x px, y px, depth) in the picture."""
    cam = bpy.context.scene.camera
    W, H = canvas()
    inv = np.array(cam.matrix_world.inverted())
    p = np.asarray(points, float).reshape(-1, 3) @ inv[:3, :3].T + inv[:3, 3]
    f = cam.data.lens / cam.data.sensor_width * W
    z = -p[:, 2]
    zz = np.maximum(z, .02)
    return np.stack([W / 2 + f * p[:, 0] / zz - cam.data.shift_x * W, H / 2 - f * p[:, 1] / zz + cam.data.shift_y * W, z], -1), f


def direction(v):
    """World direction to camera axes: x right, y down, z into the picture."""
    m = np.array(bpy.context.scene.camera.matrix_world.inverted())[:3, :3]
    d = m @ np.asarray(v, float)
    d /= np.linalg.norm(d)
    return [round(float(x), 5) for x in (d[0], -d[1], -d[2])]


def bounds(part, deps):
    W, H = canvas()
    lo, hi = np.array([W, H], float), np.zeros(2)
    if part.objs is None:
        return [0, 0, W, H]
    for o in part.objs:
        e = o.evaluated_get(deps)
        me = e.to_mesh()
        v = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", v)
        e.to_mesh_clear()
        m = np.array(o.matrix_world)
        v = v.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]
        q, _ = view(v)
        if (q[:, 2] < .05).any():
            lo, hi = np.zeros(2), np.array([W, H], float)
            break
        lo, hi = np.minimum(lo, q[:, :2].min(0)), np.maximum(hi, q[:, :2].max(0))
    lo, hi = np.maximum(np.floor(lo) - 4, 0), np.minimum(np.ceil(hi) + 4, [W, H])
    return [int(lo[0]), int(lo[1]), int(hi[0]), int(hi[1])]


def world(objs, deps):
    out = []
    for o in objs:
        e = o.evaluated_get(deps)
        me = e.to_mesh()
        v = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", v)
        e.to_mesh_clear()
        m = np.array(o.matrix_world)
        out.append(v.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3])
    return np.concatenate(out)


def joint(p, deps):
    """Place, half width there and motion in picture terms; `true` keeps the exact axis in camera space."""
    j = dict(p.joint)
    c = np.array(j["at"], float)
    q, f = view([c])
    out = {"place": q[0, :2].tolist(), "kind": j["kind"], "range": j["range"],
           "true": {"depth": float(q[0, 2]), "focal_px": float(f)}}
    v = world(p.objs, deps) - c
    if "half" in j:
        out["half"] = j["half"] * f / q[0, 2]
    if j["kind"] == "bend":
        out["line"] = view(j["line"])[0][:, :2].tolist()
        return out
    if j["kind"] == "slide":
        out["to"] = view([j["to"]])[0][0, :2].tolist()
        return out
    n = np.array(j["axis"], float)
    n /= np.linalg.norm(n)
    out["true"]["axis"] = direction(n)
    if j["kind"] == "hinge":
        pn = np.array(j["plane"], float)
        pn /= np.linalg.norm(pn)
        side = np.cross(n, pn)
        s, h = v @ side, v @ n
        if abs(s.min()) > abs(s.max()):
            side, s = -side, -s
        w = s.max()
        box = [c + n * h.min(), c + n * h.max(), c + n * h.max() + side * w, c + n * h.min() + side * w]
        out["size"] = [float(h.max() - h.min()), float(w)]
        out["true"]["normal"] = direction(pn)
    else:
        u = np.cross(n, [0, 0, 1.0]) if abs(n[2]) < .9 else np.cross(n, [0, 1.0, 0])
        u /= np.linalg.norm(u)
        w = np.cross(n, u)
        r = max(np.abs(v @ u).max(), np.abs(v @ w).max())
        box = [c + r * (a * u + b * w) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        out["size"] = [2 * float(r), 2 * float(r)]
    out["plane"] = view(box)[0][:, :2].tolist()
    out["true"]["corners_depth"] = view(box)[0][:, 2].tolist()
    return out


def light(sc):
    """Direction from the scene to its strongest lamp: the sun, else the lamp that gives most at the middle of the things."""
    lamps = [o for o in bpy.context.scene.objects if o.type == "LIGHT"]
    suns = [o for o in lamps if o.data.type == "SUN"]
    if suns:
        o = max(suns, key=lambda q: q.data.energy)
        d = np.array(o.matrix_world)[:3, 2]
    elif lamps:
        c = np.mean([np.array(o.matrix_world)[:3, :3] @ np.array(o.bound_box).mean(0) + np.array(o.matrix_world)[:3, 3]
                     for p in sc.parts if p.role != "scene" for o in p.objs or []], 0)
        o = max(lamps, key=lambda q: q.data.energy / max(np.sum((np.array(q.matrix_world)[:3, 3] - c) ** 2), .01))
        d = np.array(o.matrix_world)[:3, 3] - c
    else:
        return None
    return {"dir": direction(d), "by": "caller"}


def moved(sc, rows, raw, tmp, owned, samples, most=3):
    """The whole picture, at half size, with one joint turned: what a moved shadow is measured against."""
    s = bpy.context.scene
    kids = {}
    for p in sc.parts:
        kids.setdefault(p.parent, []).append(p)

    def family(p):
        return [p] + [q for k in kids.get(p.name, []) for q in family(k)]
    size = {r["name"]: (r["box"][2] - r["box"][0]) * (r["box"][3] - r["box"][1]) for r in rows}
    cand = [p for p in sc.parts if p.objs and p.joint and p.joint["kind"] in ("hinge", "turn", "swing")]
    for p in sorted(cand, key=lambda p: -sum(size[q.name] for q in family(p)))[:most]:
        dest = raw / f"moved.{p.name}.npz"
        if dest.exists():
            continue
        j = p.joint
        lo, hi = j["range"]
        v = max(lo, hi, key=abs)
        v = float(math.copysign(min(abs(v) * (1 if j["kind"] == "swing" else .5), 32), v))
        c, n = np.array(j["at"], float), np.array(j["axis"], float)
        n /= np.linalg.norm(n)
        if j["kind"] == "hinge":  # positive comes nearer
            q = world(p.objs, bpy.context.evaluated_depsgraph_get())
            w = np.cross(n, np.array(j["plane"], float))
            far = q[np.abs((q - c) @ w).argmax()]
            m = np.array(Matrix.Rotation(math.radians(1), 3, Vector(n)))
            sign = 1 if view([m @ (far - c) + c])[0][0, 2] < view([far])[0][0, 2] else -1
        else:  # positive is clockwise as seen
            sign = -1 if n @ (np.array(s.camera.matrix_world)[:3, 3] - c) > 0 else 1
        turn = Matrix.Translation(Vector(c)) @ Matrix.Rotation(math.radians(sign * v), 4, Vector(n)) @ Matrix.Translation(Vector(-c))
        objs = [o for q in family(p) for o in q.objs or []]
        was = [o.matrix_world.copy() for o in objs]
        for o in objs:
            o.matrix_world = turn @ o.matrix_world
        bpy.context.view_layer.update()
        world_of(owned, set(owned), set(owned))
        s.render.film_transparent = False
        s.render.resolution_percentage = 50
        W, H = canvas()
        r = shoot(tmp, [0, 0, W, H])
        s.render.resolution_percentage = 100
        for o, x in zip(objs, was):
            o.matrix_world = x
        bpy.context.view_layer.update()
        np.savez_compressed(dest, rgb=r["rgb"], z=r["z"], value=v, family=np.array([q.name for q in family(p)]))
        print("moved", p.name, v, flush=True)


def shoot(tmp, box):
    s = bpy.context.scene
    W, H = canvas()
    r = s.render
    r.use_border, r.use_crop_to_border = True, True
    r.border_min_x, r.border_max_x = (box[0] + .25) / W, (box[2] + .25) / W
    r.border_min_y, r.border_max_y = (H - box[3] + .25) / H, (H - box[1] + .25) / H
    for f in Path(tmp).glob("*.exr"):
        f.unlink()
    bpy.ops.render.render(write_still=False)
    out = {n: read(tmp, n, box) for n in ("rgb", "a", "z", "alb", "nor")}
    return {"rgb": out["rgb"][..., :3].astype(np.float16), "a": out["a"][..., 0].astype(np.float32),
            "z": out["z"][..., 0].astype(np.float32), "alb": out["alb"][..., :3].astype(np.float16),
            "nor": out["nor"][..., :3].astype(np.float16)}


SMALL, CASTS = 20, 10  # percent of the size and samples of the pictures that only say whose shadow it is


def world_of(owned, seen, there):
    """Who is seen and who is in the world at all. Ray flags instead of hiding: the picture is the same to the bit and
    Blender keeps its scene from one picture to the next."""
    for o in owned:
        o.visible_camera = o in seen
        for k in ("diffuse", "glossy", "transmission", "volume_scatter", "shadow"):
            setattr(o, "visible_" + k, o in there)


def bake(owned):
    for m in bpy.data.materials:  # the haze glows a little in every surface; only true lamps are worth aiming at
        if not m.name.startswith("glow"):
            m.cycles.emission_sampling = "NONE"
    deps = bpy.context.evaluated_depsgraph_get()
    done = [(o, bpy.data.meshes.new_from_object(o.evaluated_get(deps), preserve_all_data_layers=True, depsgraph=deps)) for o in owned]
    for o, me in done:
        o.modifiers.clear()
        o.data = me


def glows(p):
    """A lamp stays when things are lifted: without it there would be no light."""
    return any(m and m.name.startswith("glow") for o in p.objs or [] for m in o.data.materials)


def top(name, by):
    """The thing a part belongs to: up its carriers, then its groups (as layer_move reads the tree)."""
    been = []
    while name in by and name not in been:
        been.append(name)
        p = by[name]
        if not p.parent and p.group:
            return p.group[0]
        name = p.parent or name
    return name


def back(p, raw, tmp, owned, fixed):
    """The other side of a leaf: turned about its hinge until it shows, with the corners of its plane as they lie then."""
    dest = raw / f"{p.name}.back.npz"
    if dest.exists():
        return
    j = p.joint
    c, n, pn = (np.array(j[q], float) for q in ("at", "axis", "plane"))
    n, pn = n / np.linalg.norm(n), pn / np.linalg.norm(pn)
    v = world(p.objs, bpy.context.evaluated_depsgraph_get()) - c
    side = np.cross(n, pn)
    if abs((v @ side).min()) > abs((v @ side).max()):
        side = -side
    h, w = v @ n, (v @ side).max()
    box = np.array([n * h.min(), n * h.max(), n * h.max() + side * w, n * h.min() + side * w])

    def turned(deg):
        m = Matrix.Rotation(math.radians(deg), 4, Vector(n))
        return m, view(box @ np.array(m)[:3, :3].T + c)[0]

    def area(q):
        x, y = q[:, 0], q[:, 1]
        return float((x * np.roll(y, -1) - y * np.roll(x, -1)).sum() / 2)
    front = area(turned(0)[1])
    W, H = canvas()
    best = None
    for deg in range(-175, 180, 5):
        q = turned(deg)[1]
        if (q[:, 2] < .3).any() or area(q) * front >= 0:
            continue
        x, y = np.clip(q[:, 0], 0, W), np.clip(q[:, 1], 0, H)
        inside = abs(area(np.c_[x, y])) / max(1, abs(area(q)))
        score = min(abs(area(q)), 2 * abs(front)) * inside ** 3 / (1 + abs(deg) / 90)
        if best is None or score > best[0]:
            best = (score, deg, q)
    if not best:
        return
    m, q = turned(best[1])
    was = [o.matrix_world.copy() for o in p.objs]
    at = Matrix.Translation(Vector(c))
    for o in p.objs:
        o.matrix_world = at @ m @ at.inverted() @ o.matrix_world
    bpy.context.view_layer.update()
    lo, hi = np.maximum(np.floor(q[:, :2].min(0)) - 8, 0), np.minimum(np.ceil(q[:, :2].max(0)) + 8, [W, H])
    b = [int(lo[0]), int(lo[1]), int(hi[0]), int(hi[1])]
    world_of(owned, set(p.objs), fixed | set(p.objs))
    r = shoot(tmp, b)
    for o, x in zip(p.objs, was):
        o.matrix_world = x
    bpy.context.view_layer.update()
    np.savez_compressed(dest, box=np.array(b), plane=q[:, :2], turned=best[1], **{f"lit_{k}": x for k, x in r.items()})
    print("back of", p.name, "at", best[1], flush=True)


def clean(sc, rows, raw, tmp, owned, only, samples):
    s = bpy.context.scene
    by = {p.name: p for p in sc.parts}
    fixed = {o for p in sc.parts if p.role == "scene" or glows(p) for o in p.objs or []}
    loose = [p for p in sc.parts if p.objs and p.role != "scene" and not glows(p)]
    things = {}
    for p in loose:
        things.setdefault(top(p.name, by), []).append(p)
    lum = lambda x: x.astype(np.float32).mean(-1)

    def small(box):
        s.render.resolution_percentage, s.cycles.samples, s.cycles.adaptive_min_samples = SMALL, CASTS, 0
        W, H = canvas()
        q = [max(0, box[0] * SMALL // 100 - 2), max(0, box[1] * SMALL // 100 - 2), min(W, -(-box[2] * SMALL // 100) + 2), min(H, -(-box[3] * SMALL // 100) + 2)]
        r = shoot(tmp, q)
        s.render.resolution_percentage, s.cycles.samples, s.cycles.adaptive_min_samples = 100, samples, 24
        return r, q
    for p, row in zip(sc.parts, rows):
        dest, src = raw / f"{p.name}.clean.npz", raw / f"{p.name}.npz"
        if p.objs is None or not src.exists() or (only and p.name not in only) or (dest.exists() and not only):
            continue
        mine = set(p.objs)
        s.render.film_transparent = True
        world_of(owned, mine, fixed | mine)
        lit = np.load(src)
        base, q = small(row["box"])
        # the small clean picture says whether anything falls on this part at all
        yy, xx = ((np.arange(m) + .5) * 100 / SMALL + (o * 100 / SMALL - b) for m, o, b in zip(base["a"].shape, q[1::-1], row["box"][1::-1]))
        yy, xx = (np.clip(v.astype(int), 0, m - 1) for v, m in zip((yy, xx), lit["lit_a"].shape))
        near = (base["a"] > .6) & (lit["lit_a"][np.ix_(yy, xx)] > .6)
        if (near & (lum(lit["lit_rgb"][np.ix_(yy, xx)]) < .92 * lum(base["rgb"]) - .002)).sum() < 6:
            np.savez_compressed(dest, rgb=lit["lit_rgb"])
            continue
        world_of(owned, mine, fixed | mine)
        c = shoot(tmp, row["box"])
        got = {"rgb": c["rgb"], "clean_alb": c["alb"]}  # water and glass carry what they mirror in their own colour
        dark = (lit["lit_a"] > .5) & (lum(lit["lit_rgb"]) < .94 * lum(c["rgb"]) - .002)
        if dark.sum() > 60:
            base, q = small(row["box"])  # once more: the sampler starts differently right after a full picture
            on = base["a"] > .4
            loss = {}

            def cast(objs):
                world_of(owned, mine, fixed | mine | set(objs))
                r, _ = small(row["box"])
                e = np.where(on, np.log((lum(base["rgb"]) + .002) / (lum(r["rgb"]) + .002)), 0)
                return np.maximum(e, 0).astype(np.float32)

            def find(parts):
                """Halve the crowd until each caster stands alone; halves that throw nothing are done at once."""
                e = cast([o for x in parts for o in x.objs]) if parts else None
                if e is None or (e > .06).sum() < 5:
                    return
                if len(parts) == 1:
                    loss[parts[0].name] = e
                    return
                m = len(parts) // 2
                find(parts[:m])
                find(parts[m:])
            find([x for parts in things.values() for x in parts if x is not p])
            got.update({f"cast_{n}": e for n, e in loss.items()}, box=np.array(q), small=np.array([*base["a"].shape, SMALL]))
            print("shadows on", p.name, sorted(loss), flush=True)
        np.savez_compressed(dest, **got)
    for p, row in zip(sc.parts, rows):
        if p.joint and p.joint["kind"] == "hinge" and (not only or p.name in only):
            back(p, raw, tmp, owned, fixed)
    s.render.film_transparent = False
    for t, parts in things.items():
        dest = raw / f"without.{t}.npz"
        if dest.exists() or only:
            continue
        gone = {o for x in parts for o in x.objs}
        world_of(owned, set(owned) - gone, set(owned) - gone)
        W, H = canvas()
        r, _ = small([0, 0, W, H])
        np.savez_compressed(dest, rgb=r["rgb"], names=np.array([x.name for x in parts]))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("scene")
    a.add_argument("out")
    a.add_argument("--preview", action="store_true")
    a.add_argument("--samples", type=int, default=96)
    a.add_argument("--threads", type=int, default=2)
    a.add_argument("--scale", type=int, default=100)
    a.add_argument("--only", default="")
    a.add_argument("--facts", action="store_true", help="write light and joints anew into a finished scene and render only its moved pictures")
    a = a.parse_args(sys.argv[sys.argv.index("--") + 1:])
    out = Path(a.out)
    (out / "raw").mkdir(parents=True, exist_ok=True)
    kit.reset()
    sc = scenes.build(a.scene)
    setup(a.samples, a.threads)
    s = bpy.context.scene
    s.render.resolution_percentage = a.scale
    tmp = out / "raw" / "tmp"
    tmp.mkdir(exist_ok=True)
    nodes(tmp)
    W, H = canvas()
    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()
    if a.preview:
        s.render.film_transparent = False
        r = shoot(tmp, [0, 0, W, H])
        np.savez(out / "raw" / "preview.npz", **r)
        return
    owned = [o for p in sc.parts for o in (p.objs or [])]
    extra = [o.name for o in s.objects if o.type == "MESH" and o not in owned]
    if extra:
        raise SystemExit(f"objects in no part: {extra}")
    rows = []
    for p in sc.parts:
        row = {"name": p.name, "group": p.group, "parent": p.parent, "role": p.role, "title": p.title,
               "box": bounds(p, deps), "over": p.over}
        if p.joint:
            row["joint"] = joint(p, deps)
        rows.append(row)
    old = out / "raw" / "scene.json"
    if old.exists():  # a run taken up again keeps the boxes its pictures were made with
        was = {r["name"]: r["box"] for r in json.loads(old.read_text())["parts"]}
        for row in rows:
            if (out / "raw" / f"{row['name']}.npz").exists():
                row["box"] = was.get(row["name"], row["box"])
    if a.facts:
        for r in rows:
            r["box"] = was.get(r["name"], r["box"])
    (out / "raw" / "scene.json").write_text(json.dumps(
        {"light": light(sc), "scene": a.scene, "size": [W, H], "style": sc.style, "title": sc.title, "grade": sc.grade, "parts": rows,
         "samples": a.samples, "focal_px": view([(0, 0, 0)])[1], "groups": sc.roles, "twins": sc.twin, "blender": bpy.app.version_string}, indent=1))
    only = set(filter(None, a.only.split(",")))
    bake(owned)
    if a.facts:
        moved(sc, rows, out / "raw", tmp, owned, a.samples)
        return
    for p, row in zip(sc.parts, rows):
        dest = out / "raw" / f"{p.name}.npz"
        if (only and p.name not in only) or (dest.exists() and not only):
            continue
        x0, y0, x1, y1 = row["box"]
        if x1 - x0 < 3 or y1 - y0 < 3:
            print("outside the picture:", p.name)
            continue
        mine = set(p.objs or [])
        s.render.film_transparent = p.objs is not None
        if p.objs is not None and (x1 - x0) * (y1 - y0) > .3 * W * H:
            # One cheap ray per pixel finds the box the part really needs.
            world_of(owned, mine, mine)
            s.cycles.samples = 1
            al = shoot(tmp, row["box"])["a"] > 0
            s.cycles.samples = a.samples
            ys, xs = np.flatnonzero(al.any(1)), np.flatnonzero(al.any(0))
            if not len(ys):
                continue
            row["box"] = [max(x0, x0 + int(xs[0]) - 6), max(y0, y0 + int(ys[0]) - 6),
                          min(x1, x0 + int(xs[-1]) + 7), min(y1, y0 + int(ys[-1]) + 7)]
            (out / "raw" / "scene.json").write_text(json.dumps({**json.loads((out / "raw" / "scene.json").read_text()), "parts": rows}, indent=1))
        world_of(owned, mine, set(owned))
        np.savez_compressed(dest, **{f"lit_{k}": v for k, v in shoot(tmp, row["box"]).items()})
        print("part", p.name, row["box"], flush=True)
    clean(sc, rows, out / "raw", tmp, owned, only, a.samples)
    if not only:
        moved(sc, rows, out / "raw", tmp, owned, a.samples)
    dest = out / "raw" / "direct.npz"
    if not dest.exists() and not only:
        world_of(owned, set(owned), set(owned))
        s.render.film_transparent = False
        r = shoot(tmp, [0, 0, W, H])
        np.savez_compressed(dest, rgb=r["rgb"], z=r["z"])
    print("done", flush=True)


main()
