"""machine.json in, a moving machine with its proof out."""
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np

from . import check, model, simple, solve, view

MM = .001


def _glb(path):
    """A ready part: standard metres with y up, back to mm with z up."""
    import trimesh
    ready = trimesh.load(path, force="mesh", process=False)
    v = np.array(ready.vertices) / MM
    uv = getattr(ready.visual, "uv", None)
    f = np.array(ready.faces)
    return np.stack([v[:, 0], -v[:, 2], v[:, 1]], 1), f, None if uv is None else np.array(uv)[f]


def shapes(m, folder):
    """Each part in its own frame: vertices, triangles, and UVs per corner where the builder gave them."""
    out = {}
    for p in m["parts"]:
        shape = p.get("shape", {})
        if shape.get("mesh"):
            out[p["id"]] = _glb(Path(folder) / shape["mesh"])
        elif "solids" in shape:
            out[p["id"]] = (*simple.build(p), None)
        else:
            from . import parts
            v, f = parts.build(p)[:2]
            out[p["id"]] = np.asarray(v, float), np.asarray(f, int), None
    return out


def stretches(m, r, folder):
    """A second build of each spring at its most changed length, with the same vertices."""
    out, parts = {}, {p["id"]: p for p in m["parts"]}
    for k in m.get("links", []):
        if k["type"] != "spring":
            continue
        p, factors = parts[k["part"]], np.array(r["stretch"][k["part"]])
        span = float((factors - 1)[np.abs(factors - 1).argmax()])
        if abs(span) < 1e-6:
            continue
        rest = float(np.linalg.norm(np.subtract(k["to"], k["at"])))
        change = dict(p, shape=dict(p["shape"], length=p["shape"]["length"] + rest * span))
        change["shape"].pop("mesh", None)
        long = shapes(dict(m, parts=[change]), folder)[p["id"]][0]
        # The end on a stays where it is, the other end moves along the own axis.
        way = np.linalg.inv(model.frame(p))[:3, :3] @ model.unit(np.subtract(k["to"], k["at"]))
        out[k["part"]] = long + way * rest * span / 2, span
    return out


def scene(m, r, made, springs, fps, threads):
    """Everything Blender needs. Node origins lie on the joint axes, so a pivot is where the part turns."""
    joints, index = model.joints(m), {n: i for i, n in enumerate(r["names"])}
    data, rows, node = {}, [], {}
    for p in m["parts"]:
        node[p["id"]] = model.frame(p)
        node[p["id"]][:3, 3] = joints[p["id"]]["at"]
    world = {n: r["places"][:, i] @ node[n] for n, i in index.items()}
    for p in m["parts"]:
        name, j = p["id"], joints[p["id"]]
        shift = (np.linalg.inv(node[name]) @ model.frame(p))[:3, 3]
        v, f, uv = made[name]
        data[f"v_{name}"], data[f"f_{name}"] = (v + shift) * MM, f
        if uv is not None:
            data[f"uv_{name}"] = uv
        if name in springs:
            long, span = springs[name]
            data[f"s_{name}"] = (long + shift) * MM
            data[f"k_{name}"] = (np.array(r["stretch"][name]) - 1) / span
        local = world[name] if j["parent"] == "ground" else np.linalg.inv(world[j["parent"]]) @ world[name]
        local = local.copy()
        local[:, :3, 3] *= MM
        data[f"m_{name}"] = local
        extras = dict(kind=p["kind"], joint=j["type"], axis=[float(v) for v in model.unit(j["axis"])])
        extras.update({k: j[k] for k in ("range", "lead") if k in j})
        if p.get("assumed"):
            extras["assumed"] = p["assumed"]
        rows.append(dict(id=name, parent=j["parent"], material=p["material"], extras=extras))
    job = dict(name=m["name"], materials=m["materials"], parts=rows, frames=len(r["places"]) - 1, fps=fps, threads=threads)
    return job, data


def bounds(m, r, made):
    """Middle and radius at rest, and over the whole cycle."""
    parts, corners = {p["id"]: p for p in m["parts"]}, []
    for i, n in enumerate(r["names"]):
        box = check.corners(made[n][0].min(0), made[n][0].max(0))
        corners.append((r["places"][:, i] @ model.frame(parts[n]) @ box.T)[:, :3].transpose(0, 2, 1))
    corners = np.concatenate(corners, 1)

    def ball(points):
        middle = (points.min(0) + points.max(0)) / 2
        return middle, float(np.linalg.norm(points - middle, axis=1).max())
    return ball(corners[0]), ball(corners.reshape(-1, 3))


def metres(shot):
    """Cameras are laid out in mm; Blender gets metres."""
    out = dict(shot, clip=[c * MM for c in shot["clip"]])
    place = np.array(shot["place"], float)
    place[:3, 3] *= MM
    out["place"] = place.tolist()
    if "span" in shot:
        out["span"] = shot["span"] * MM
    if "places" in shot:
        out["places"] = np.array(shot["places"], float)
        out["places"][:, :3, 3] *= MM
        out["places"] = out["places"].tolist()
    return out


def shots(m, folder, rest, whole, frames, options):
    from PIL import Image
    out, notes = [], {}
    if options["views"]:
        out += [dict(view.around(*rest, a, 18), name=f"view-{a:03d}", size=[640, 640], samples=24) for a in range(0, 360, 45)]
    for name, picture in m.get("pictures", {}).items():
        file = Path(folder) / picture["file"]
        if not file.is_file():
            continue
        size = list(Image.open(file).size)
        if picture.get("camera"):
            shot = view.fitted(picture["camera"], rest[1])
            notes[name] = dict(camera_overlap=picture["camera"].get("overlap"))
        elif picture.get("points") or picture.get("rounds"):
            shot, left = view.fit(picture, size)
            notes[name] = dict(camera_error_px=dict(mean=round(float(left.mean()), 2), max=round(float(left.max()), 2)))
        elif picture.get("mm_per_px") and picture["view"] in view.SIDES:
            shot = view.flat(picture, size, rest[1], rest[0])
        else:
            continue
        out.append(dict(shot, name=f"as-{name}", size=size, samples=32))
        notes.setdefault(name, {})
    scale = next((p["mm_per_px"] for p in m.get("pictures", {}).values() if p.get("mm_per_px")), 2.1 * rest[1] / 1024)
    for way in options.get("look") or []:
        name = way.replace("/", "_")
        shot, notes.setdefault("grey", {})[name] = view.grey(way, *rest, scale)
        out.append(dict(shot, name=f"grey-{name}"))
    if options["film"]:
        a, e = options.get("film_from") or (-35, 20)
        every = max(1, round(frames / 200))
        steps = list(range(0, frames, every))
        # The view turns slowly by 40 degrees, there and back, so that the depth of the parts can be judged.
        turned = [view.around(*whole, a + 40 * (1 - np.cos(2 * np.pi * f / frames)) / 2, e)["place"] for f in steps]
        shot = view.around(*whole, a, e)
        shot.update(view.filled(turned, [options["cloud"](f) for f in steps]))
        out.append(dict(shot, name="film", size=[640, 640], samples=8, frames=steps, places=turned))
        notes["film_every"] = every
    for name in options.get("alone") or []:
        out.append(dict(view.around(*options["balls"][name], -35, 25), name=f"part-{name}", size=[640, 640], samples=20, only=name))
    return [metres(s) for s in out], notes


def node_at(m, name):
    """Where the node of a part stands before it moves: its own frame, set on its joint."""
    out = model.frame(next(p for p in m["parts"] if p["id"] == name))
    out[:3, 3] = model.joints(m)[name]["at"]
    return out


def lay_marks(m, folder, dest, plan):
    """Keep the pictures of drawn faces beside machine.json, and say through which camera they are laid on."""
    from PIL import Image
    front = next((n for n, q in m.get("pictures", {}).items() if q["view"] == "front"), None)
    shot = next((s for s in plan if s["name"] == f"as-{front}"), None)
    rows = {}
    for p in m["parts"]:
        if not p.get("marks"):
            continue
        row, files = p["marks"], {}
        (dest / "marks").mkdir(exist_ok=True)
        for key in ("color", "surface"):
            file = dest / "marks" / f"{p['id']}-{key}.png"
            picture = Image.fromarray(row[key]) if isinstance(row[key], np.ndarray) else Image.open(Path(folder) / row[key]).convert("RGB").copy()
            picture.save(file)
            files[key] = f"marks/{file.name}"
        p["marks"] = dict(files, box=[int(v) for v in row["box"]])
        if shot:
            rows[p["id"]] = p["marks"]
    return dict(shot=shot, parts=rows) if rows else None


def on_ground(path, ground=(206, 208, 211)):
    from PIL import Image
    im = Image.open(path).convert("RGBA")
    back = Image.new("RGBA", im.size, (*ground, 255))
    back.alpha_composite(im)
    return back.convert("RGB")


def pictures(m, folder, dest, notes, fps, frames):
    """Lay the renders beside their pictures, compare outlines, and join the film."""
    from PIL import Image
    rows, small = {}, dest / "shots"
    for path in small.glob("grey-*.png"):
        on_ground(path).save(dest / path.name)
    views = sorted(small.glob("view-*.png"))
    if views:
        sheet = Image.new("RGB", (4 * 640, 2 * 640))
        for i, path in enumerate(views):
            sheet.paste(on_ground(path), (i % 4 * 640, i // 4 * 640))
        sheet.save(dest / "views.jpg", quality=90)
    alone = sorted(small.glob("part-*.png"))
    if alone:
        wide = min(5, len(alone))
        sheet = Image.new("RGB", (wide * 400, -(-len(alone) // wide) * 400))
        for i, path in enumerate(alone):
            sheet.paste(on_ground(path).resize((400, 400)), (i % wide * 400, i // wide * 400))
        sheet.save(dest / "parts.jpg", quality=90)
    for name, picture in m.get("pictures", {}).items():
        path = small / f"as-{name}.png"
        if not path.is_file():
            continue
        drawn = Image.open(Path(folder) / picture["file"]).convert("RGB")
        beside = Image.new("RGB", (2 * drawn.width, drawn.height))
        beside.paste(drawn, (0, 0)), beside.paste(on_ground(path), (drawn.width, 0))
        beside.save(dest / f"beside-{name}.jpg", quality=90)
        rows[name] = dict(notes.get(name, {}))
        if picture.get("mask"):
            real = np.array(Image.open(Path(folder) / picture["mask"]).convert("RGBA"))
            real = (real[..., 3] if real[..., 3].min() < 250 else real[..., 0]) > 127
            built = np.array(Image.open(path))[..., 3] > 127
            rows[name].update(view.outline(real, built))
            mark = np.full((*real.shape, 3), 255, np.uint8)
            mark[real & built], mark[real & ~built], mark[built & ~real] = (200, 200, 200), (220, 60, 40), (40, 90, 220)
            Image.fromarray(mark).save(dest / f"outline-{name}.png")
    if list(small.glob("film-*.png")):
        from film_encode import mp4
        joined = small / "joined"
        joined.mkdir(exist_ok=True)
        for i, path in enumerate(sorted(small.glob("film-*.png"))):
            on_ground(path).save(joined / f"{i:04d}.png")
        codec, flags = mp4((640, 640))
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-framerate", f"{fps / notes['film_every']:.6f}", "-i", str(joined / "%04d.png"),
                        "-c:v", codec, *flags, "-pix_fmt", "yuv420p", str(dest / "cycle.mp4")], check=True)
    shutil.rmtree(small, ignore_errors=True)
    return rows


def make(path, dest, *, limit=check.LIMIT, frames=None, views=None, film=None, alone=False, threads=3, film_from=None, look=None):
    """look: directions for plain grey pictures of the machine at rest, "right top 35/20"; with them, views and film are made only when set to true."""
    look = look.replace(",", " ").split() if isinstance(look, str) else look
    views, film = (not look if v is None else v for v in (views, film))
    path, dest = Path(path), Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    remarks = []
    if json.loads(path.read_text(encoding="utf-8")).get("format", "").startswith("artpipe.reading/"):
        from . import works
        source, remarks = works.from_reading(path)
        m, teeth = model.settle(model.expand(source))
    else:
        m, teeth = model.settle(model.load(path))
    made = shapes(m, path.parent)
    r = solve.run(m, frames)
    made, lost = check.carve(m, r, made)
    count = len(r["places"]) - 1
    fps = max(1, round(count / m["cycle"]["seconds"]))
    springs = stretches(m, r, path.parent)
    report = dict(machine=m["name"], parts=len(made), triangles=sum(len(s[1]) for s in made.values()), gears=teeth, movement=solve.report(m, r))
    problems = report["movement"].pop("problems")
    problems += [f"{g['a']} and {g['b']}: centres lie {g['distance_error_mm']:+.2f} mm off the sum of their pitch radii"
                 for g in teeth if g["distance_error_mm"] and abs(g["distance_error_mm"]) > .05]
    problems += [f"{g['a']} and {g['b']}: teeth stand {g['mesh_error_mm']:+.2f} mm wrong, both wheels are held" for g in teeth if abs(g["mesh_error_mm"]) > .05]
    every = max(1, count // 96)
    pairs = check.overlaps(m, r, made, limit, springs, every)
    report["overlaps"] = dict(limit_mm=limit, steps=count // every, pairs_near=len(pairs), pairs=[row for row in pairs if row["depth_mm"] > .001])
    problems += [f"{row['a']} and {row['b']} lie {row['depth_mm']:.2f} mm in one another at frame {row['frame']}, {row['at']}" for row in pairs if not row["good"]]
    report["mesh_gaps"] = check.meshing(m, r, made)
    if m.get("joined"):
        low, high = (np.array([(model.frame(p) @ np.append(f(made[p["id"]][0]), 1))[:3] for p in m["parts"]]) for f in (lambda v: v.min(0), lambda v: v.max(0)))
        height = float(max(low[:, 2].max(), high[:, 2].max()) - min(low[:, 2].min(), high[:, 2].min()))
        report["contact"] = check.contact(m, r, made, height, max(1, count // 24))
        problems += [f"{row['part']}: {row['adrift']} of its {row['pieces']} pieces hang on nothing. Check its outline and the point it is held at"
                     for row in report["contact"] if row["adrift"]]
        problems += [f"{row['part']} comes {row['away_mm']:.1f} mm away from {' and '.join(row['mates'])} at frame {row['frame']}: parts that work together have to touch. Check their outlines and what carries what"
                     for row in report["contact"] if not row["good"] and not row["adrift"]]
    rest, whole = bounds(m, r, made)
    parts = {p["id"]: p for p in m["parts"]}
    balls = {}
    for i, n in enumerate(r["names"]):
        v = (model.frame(parts[n]) @ np.c_[made[n][0], np.ones(len(made[n][0]))].T)[:3].T
        middle = (v.min(0) + v.max(0)) / 2
        balls[n] = middle, float(np.linalg.norm(v - middle, axis=1).max())
    seen, once = set(), []
    for p in m["parts"]:
        if p.get("group") not in seen or not p.get("group"):
            once.append(p["id"])
        seen.add(p.get("group"))
    hulls = {n: simple.arrays(simple.body(*made[n][:2]).hull().simplify(.004 * rest[1]))[0] for n in r["names"] if n not in springs}

    def cloud(f):
        """Outer points of everything at one frame."""
        return np.concatenate([(r["places"][f, i] @ model.frame(parts[n]) @ np.c_[hulls[n], np.ones(len(hulls[n]))].T)[:3].T for i, n in enumerate(r["names"]) if n in hulls])
    options = dict(views=views, film=film, film_from=film_from, look=look, alone=once if alone else None, balls=balls, cloud=cloud)
    plan, notes = shots(m, path.parent, rest, whole, count, options)
    job, data = scene(m, r, made, springs, fps, threads)
    laid = lay_marks(m, path.parent, dest, plan)
    if laid:
        job["marks"] = laid
        for i, n in enumerate(r["names"]):
            place = np.array(r["places"][0, i], float) @ node_at(m, n)
            place[:3, 3] *= MM
            data[f"w_{n}"] = place
    job.update(shots=plan, middle=(rest[0] * MM).tolist(), radius=rest[1] * MM)
    (dest / "scene.json").write_text(json.dumps(job))
    np.savez_compressed(dest / "scene.npz", **data)
    import spatial
    spatial.run_blender(dest, "capabilities/machine/scene.py")
    report["pictures"] = pictures(m, path.parent, dest, notes, fps, count)
    for name, row in report["pictures"].items():
        if row.get("max_percent", 0) > 2:
            problems.append(f"{name}: the outline is up to {row['max_percent']:.1f} % of the height off, near pixel {row['worst_px']}")
    report["remarks"], report["made_room_percent"] = remarks, lost
    if look:
        report["grey"] = notes["grey"]
    report["assumed"] = {p["id"]: p["assumed"] for p in m["parts"] if p.get("assumed")}
    report["problems"], report["good"] = problems, not problems
    (dest / "scene.json").unlink(), (dest / "scene.npz").unlink()
    (dest / "machine.json").write_text(json.dumps(m, indent=1, ensure_ascii=False))
    (dest / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    return report
