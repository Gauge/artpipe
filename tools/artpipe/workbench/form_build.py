"""Build a model from a form in one command: make the parts, check them, bake, colour from the sheet and compare.

    python form_build.py FORM.json --out FOLDER [--to shape|finish|compare] [--only PART]

`shape` makes and checks the parts and takes seconds. `finish` also bakes and colours, `compare` also renders the model like the sheet
and lists the differences. The answer names the next things to do, worst first, and one picture that shows them.
Choose a new or empty FOLDER. It gets high.glb, low.glb, look.jpg, parts.jpg, report.json and with finish model.glb.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(name, "1")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import numpy as np

from workbench import apart_check, form_measure, form_shapes, form_views, outline_check, thin_check, touch
from workbench.form import FormError, read, told
from workbench.inside import assemble
from workbench.output_paths import empty_folder, unused
from workbench.sides import Scene

STAGES = ("shape", "finish", "compare")
HELP = {
    "turned": "profile, or at and axis if the whole part is off", "plate": "outline for its edge, faces or span for its thickness",
    "box": "size, at or turn", "tube": "path or radius", "sections": "stations, or name pixels of the part in seen where the division is wrong",
    "carved": "views or step, or name pixels of the part in seen", "thread": "radius, pitch or phase", "script": "its sizes or the script",
}


def make(form, folder, regions, only=None, kept=None):
    """All solids of a form as {name: Manifold}, with the notes of the shop."""
    shop = form_shapes.Shop(form, folder, regions)
    shop.made.update(kept or {})
    for part in form["parts"]:
        if only and part["name"] not in only:
            continue
        try:
            shop.part(part["name"])
        except form_shapes.ShapeError as e:
            raise FormError(shop.busy[-1] if shop.busy else part["name"], e.field, e.what, e.allowed) from e
    return shop


def write(path, bodies, form, simplify):
    looks = form.get("materials", {})
    parts = {}
    for row in form["parts"]:
        look = looks.get(row["material"], {})
        points, faces, normals = form_shapes.mesh_of(bodies[row["name"]], simplify)
        parts[row["name"]] = assemble.part((points, faces), look.get("color", "#808080"),
                                           look.get("metal", .8 if look.get("kind") == "metal" else 0.), look.get("rough", .6), normals=normals)
    assemble.write(path, parts)
    return {n: len(p["faces"]) for n, p in parts.items()}


def removals(form, bodies, wide=False):
    """The plans to check: one for all parts, and two for each screwed part that turns in its place while the other slides:
    its thread against the other part alone, then its own way out once that part is gone."""
    turning = [p for p in form["parts"] if "then" in (p.get("joint") or {})]
    names = {p["name"] for p in turning}
    sub = lambda parts: {**form, "parts": parts}
    plans = [removal(sub([p for p in form["parts"] if p["name"] not in names]), bodies, wide)]
    for part in turning:
        other = next(p for p in form["parts"] if p["name"] == part["joint"]["with"])
        plans.append(removal(sub([{**other, "joint": None}, part]), bodies, wide))
        plans.append(removal(sub([*({**p, "joint": None} for p in form["parts"] if p["name"] not in names | {other["name"]}),
                                  {**part, "joint": {"with": other["name"], "how": "fits in", "remove": part["joint"]["then"]}}]), bodies, wide))
    return [p for p in plans if p["remove"]]


def apart(model, form, bodies):
    """The answer of apart_check.py for all plans together."""
    out = []
    with tempfile.TemporaryDirectory() as spare:
        for n, plan in enumerate(removals(form, bodies)):
            file = model
            if len(plan["parts"]) < len(form["parts"]):         # the check looks at every part in its file
                file = Path(spare) / f"{n}.glb"
                write(file, bodies, {**form, "parts": [p for p in form["parts"] if p["name"] in plan["parts"]]}, .02)
            got = apart_check.check(file, plan)
            if got["status"] == "not checked":
                far = apart_check.check(file, removals(form, bodies, True)[n])
                got = far if far["status"] == "pass" else got          # a longer way may meet what the short one does not reach
            out.append(got)
    if not out:
        return None
    states = [r["status"] for r in out]
    joined = {k: [row for r in out for row in r.get(k, ())] for k in ("issues", "not_checked", "checked")}
    return {**out[0], **joined, "status": next((s for s in ("fail", "not checked") if s in states), states[0])}


def removal(form, bodies=None, wide=False):
    """The plan for apart_check.py from the joints: in which order and which way the parts come off. A joint names the way;
    with the `bodies` it goes on until the parts are clear of each other, `wide` until a flat gap lies between them."""
    rows = {p["name"]: p.get("joint") or {} for p in form["parts"]}
    order, moves = [], []

    def off(name, above=()):
        if name in order or name in above:
            return
        for first in [*rows[name].get("after", ()), *(n for n, j in rows.items() if j.get("with") == name and "remove" in j)]:
            off(first, (*above, name))
        order.append(name)
    for name, joint in rows.items():
        if "remove" in joint:
            off(name)
    for name in order:
        joint = rows[name]
        if "remove" not in joint:
            continue
        # What is fixed to the part goes with it.
        group = [name]
        while more := [n for n, j in rows.items() if n not in group and j.get("with") in group and "remove" not in j]:
            group += more
        step, way = {"parts": group} if len(group) > 1 else {"part": name}, np.asarray(joint["remove"], float)
        rest = [n for n in rows if n not in group and n not in {m for g, _ in moves for m in g}]
        if bodies and rest:
            unit = way / np.linalg.norm(way)
            reach = lambda names, side: max(float((bodies[n].to_mesh().vert_properties[:, :3] @ (side * unit)).max()) for n in names)
            far, long = reach(rest, 1) + reach(group, -1) + 2, np.linalg.norm(way)
            axes = np.vstack((np.eye(3), unit))
            sides = lambda n: (lambda p: (p.min(0), p.max(0)))(bodies[n].to_mesh().vert_properties[:, :3] @ axes.T)
            moved, still = [sides(n) for n in group], [sides(n) for n in rest]
            hulls = [bodies[n].hull() for n in group]
            clear = lambda d: not any((h.translate(tuple(unit * d)) ^ bodies[n]).volume() > 1e-6 for h in hulls for n in rest) if not wide else all(((a + d * (axes @ unit) > d_) | (b + d * (axes @ unit) < c)).any() for a, b in moved for c, d_ in still)
            while long < far and not clear(long):
                long = min(far, long * 1.1 + .5)
            way = unit * long
        if joint.get("how") == "screwed" and joint.get("pitch"):
            long = np.linalg.norm(way)
            step["screw"] = {"axis": (way / long).tolist(), "at_mm": joint.get("at", [0, 0, 0]), "pitch_mm": joint["pitch"], "turns": round(long / joint["pitch"], 3)}
        else:
            step["move_mm"] = np.round(way, 3).tolist()
        moves.append((group, step))
    gone = {n for g, _ in moves for n in g}
    return {"parts": list(rows), "leave": [n for n in rows if n not in gone], "remove": [s for _, s in moves]}


def pieces(body, search=20.):
    """One line on a part that is not one piece: how many, and where the largest loose one hangs in the air."""
    bits = sorted((b for b in body.decompose() if b.volume() > 0), key=lambda b: -b.volume())     # a closed hollow counts as less than nothing
    if len(bits) < 2:
        return None
    box = np.reshape(bits[1].bounding_box(), (2, 3))
    gap = bits[1].min_gap(bits[0], search)
    return (f"falls into {len(bits)} pieces; one of {' x '.join(f'{v:.3g}' for v in box[1] - box[0])} mm around {np.round(box.mean(0), 1).tolist()} is "
            + (f"{gap:.2g} mm" if gap < search else f"more than {search:g} mm") + " from the main one")


def hollow(body, least=1.):
    """One line on the largest space that is shut inside a part: a cut that begins or ends just under the surface leaves one."""
    shut = min((b for b in body.decompose() if b.volume() < -least), key=lambda b: b.volume(), default=None)
    if shut is None:
        return None
    box = np.reshape(shut.bounding_box(), (2, 3))
    return f"has a closed hollow of {' x '.join(f'{v:.3g}' for v in box[1] - box[0])} mm around {np.round(box.mean(0), 1).tolist()} that no view can show"


def shape_checks(form, model, coarse, sheet, regions, scene, bodies):
    """(the next things to do, facts) for the bare parts."""
    todo, kinds = [], {p["name"]: p["kind"] for p in form["parts"]}
    own = form_measure.owners(scene, regions)
    rows = form_measure.compare(regions, scene, own)
    size = float(np.ptp(scene.points, axis=0).max())
    held = touch.touch(model)
    for free in held["free"]:
        todo.append({"part": free["part"], "what": f"touches no other part, nearest is {free['nearest']} at {free['gap_mm']} mm", "change": "its place, size or joint", "weight": size / 4})
    broken = {name: say for name, body in bodies.items() if (say := pieces(body))}
    for name, say in broken.items():
        todo.append({"part": name, "what": say, "change": "span, reach or place of its rows so that they overlap; pieces that are meant apart are parts of their own", "weight": size / 10})
    for name, body in bodies.items():
        if say := hollow(body):
            todo.append({"part": name, "what": say, "change": "let the cut begin outside the surface; nothing if the part is meant to be hollow", "weight": size / 30})
        points, faces, _ = form_shapes.mesh_of(body)
        if folded := form_shapes.folds(points, faces, .05):
            todo.append({"part": name, "what": f"its skin lies folded over {folded[0][0]:.2g} mm² at {np.round(folded[0][1], 1).tolist()} and shows a dark patch there",
                         "change": "two shapes of it that cross or touch at a grazing angle: move one a little", "weight": size / 20})
    loose = apart(coarse, form, bodies)               # the way out needs no finer mesh
    if loose:
        for row in loose["issues"]:
            name = row.get("part") or ", ".join(row.get("parts", ()))
            todo.append({"part": name, "what": f"cannot be taken off as its joint says: {json.dumps({k: v for k, v in row.items() if k not in ('part',)})[:220]}",
                         "change": "joint.remove, or a clearance in the cut of its neighbour", "weight": size / 8})
    thin = thin_check.check(model, [p["name"] for p in form["parts"] if p.get("sharp")])
    for row in thin["slivers"]:
        todo.append({"part": row["part"], "what": row["say"], "change": "cut it off short or give it thickness; a part meant to have an edge gets sharp: true", "weight": size / 40})
    outline = outline_check.check(model, sheet)
    light = []
    for v in outline["views"]:
        through = v.get("through_light", {})
        for key, what in (("extra_light", "shows light where the sheet shows none"), ("blocked_light", "is closed where the sheet shows light")):
            if key in through:
                problem = through[key]
                width = np.sqrt(problem["region_pixels"]) / regions.shots[v["view"]].cam.scale
                row = {"part": problem["nearest_part"], "view": v["view"], "pixel": problem["pixel"],
                       "kind": "extra" if key == "blocked_light" else "missing", "mm": round(width, 2), "long_mm": width}
                light.append((through[key + "_pixels"], {"part": row["part"], "view": row["view"], "pixel": row["pixel"],
                                                         "what": what, "row": row,
                                                         "change": "an opening in outline or cut" if key == "blocked_light" else "the cut or outline there"}))
    if light:
        most = max(light, key=lambda t: t[0])
        todo.append({**most[1], "weight": max(1., np.sqrt(most[0]) / 4)})
    fits = form_measure.lines(regions, scene)
    for view, (places, _, _) in fits.items():
        for p in places:
            if p["wrong"] and not any(r["view"] == view and np.hypot(*np.subtract(r["pixel"], p["pixel"])) < 40 for r in rows):
                todo.append({"part": p["part"], "view": view, "pixel": p["pixel"], "what": p["say"], "change": HELP.get(kinds.get(p["part"]), "the part") + "; a worn or painted line can be taken for an edge: look first",
                             "weight": .3 * p["off_mm"] * np.sqrt(p["over_mm"])})
    seen = set()
    for row in rows:
        if (row["part"], row["kind"], row["view"]) in seen or sum(k[0] == row["part"] for k in seen) >= 3:
            continue
        seen.add((row["part"], row["kind"], row["view"]))
        what = {"missing": f"{row['mm']} mm is missing", "extra": f"stands out {row['mm']} mm too far", "beside": f"its border to {row.get('taken_by')} is {row['mm']} mm off"}[row["kind"]]
        todo.append({"part": row["part"], "view": row["view"], "pixel": row["pixel"], "what": f"{what} over {row['long_mm']} mm", "change": HELP.get(kinds.get(row["part"]), "the part"),
                     "weight": row["weight"], "row": row})
    todo.sort(key=lambda t: -t["weight"])
    errors = [v["error_pct"] for v in outline["views"] if "error_pct" in v]
    floor = max((r["minimum_worst_error_pct"] for r in outline["opposed_reference_masks"]), default=0)
    statuses = [outline["status"], *([loose["status"]] if loose else [])]
    shape_status = "fail" if broken or not held["ok"] or "fail" in statuses else outline["status"]
    if shape_status == "pass" and "not checked" in statuses:
        shape_status = "not checked"
    facts = {"shape_status": shape_status, "outline_mean_pct": round(float(np.mean(errors)), 2) if errors else None,
             "outline_worst_pct": max(errors, default=None), "worst_view": (outline["worst"] or {}).get("view"),
             "borders_on_a_line_pct": round(100 * float(np.mean([f / max(1 - n, .01) for _, f, n in fits.values()])), 1) if fits else None,
             "limit_pct": 3., "sheet_itself_pct": round(floor, 2), "parts_held": held["ok"], "slivers": len(thin["slivers"]),
             "parts_in_pieces": sorted(broken), "taken_apart": loose["status"] if loose else "no part has joint.remove"}
    return todo, facts, {"outline": outline, "thin": thin, "touch": held, "apart": loose, "places": rows}


def dressed(form, out, sheet, threads=1):
    """Bake the parts and colour them from the sheet with the existing blocks. The surface stage is theirs."""
    from workbench import finish, fromviews
    unused(out / "baked", out / "surfaced", out / "model.glb")
    looks = {}
    for part in form["parts"]:
        look = {"kind": "plastic", "color": "#808080", **form["materials"][part["material"]]}
        looks[part["name"]] = {k: v for k, v in look.items() if k != "metal"}
    settings = {"parts": looks, "preserve_geometry": True, "preserve_normals": True, "size": 2048, "sharp": 35, **form.get("finish", {})}
    baked = finish.finish(settings, out / "low.glb", out / "high.glb", out / "baked", threads=threads)
    lit = json.loads(Path(sheet).read_text()).get("lighting")
    coloured = fromviews.run(baked["model"], sheet, out / "surfaced", registered_diffuse=bool(lit), repair_jumps=bool(lit))
    shutil.copyfile(out / "surfaced" / "model.glb", out / "model.glb")
    seen = coloured.get("seen_share")
    return {"seconds_bake": baked["seconds"], "texture_used": baked.get("texture_used"),
            "seen_pct": round(100 * seen, 2) if seen is not None else None}


def build(path, out, *, to="shape", only=None, threads=1, sheet=None):
    start = time.monotonic()
    form, folder, sheet = read(path, sheet)
    out = Path(out)
    empty_folder(out)
    regions = form_views.Regions(form, sheet, out / "regions.npz")
    named = [p["name"] for p in form["parts"]]
    if only and (unknown := set(only) - set(named)):
        raise FormError(", ".join(sorted(unknown)), "name", "the form has no such part", ", ".join(named))
    shop = make(form, folder, regions, only)
    if not only and len(named) > 1 and any(p.get("seen") for p in form["parts"]):
        # The first model says where each part lies in every picture. With that the pictures divide better.
        rough = out / "first.glb"
        write(rough, shop.made, form, .05)
        regions.improve(form_measure.owners(Scene(rough), regions))
        rough.unlink()
        shop = make(form, folder, regions)
    if only:
        chosen = {**form, "parts": [p for p in form["parts"] if p["name"] in only]}
        faces = write(out / "part.glb", shop.made, chosen, .01)
        return {"ok": True, "model": str(out / "part.glb"), "faces": faces, "notes": [f"{p}: {n}" for p, n in shop.notes]}
    long = max(float(np.ptp(np.reshape(b.bounding_box(), (2, 3)), axis=0).max()) for b in shop.made.values())
    faces = write(out / "high.glb", shop.made, form, min(5e-6 * long, form_shapes.FINE))
    if any("remove" in (p.get("joint") or {}) for p in form["parts"]):
        write(out / "low.glb", shop.made, form, 5e-5 * long)
    form_views.picture(regions).save(out / "parts.jpg", quality=86)
    scene = Scene(out / "high.glb")
    todo, facts, full = shape_checks(form, out / "high.glb", out / "low.glb", sheet, regions, scene, shop.made)
    shutil.copyfile(out / "high.glb", out / "low.glb")       # the coarse one was for the way out only: it would bend small relief
    faults_picture = out / "look.jpg"
    if not form_measure.page(regions, scene, [t["row"] for t in todo[:12] if "row" in t][:6], faults_picture):
        faults_picture.unlink(missing_ok=True)
    result = {"ok": True, "form": hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12], "faces": sum(faces.values()), **facts}
    notes = [f"{p}: {n}" for p, n in dict.fromkeys(shop.notes)]
    if to != "shape":                                   # the bake is a program of its own and needs the room
        regions.memo.clear()
        del regions, shop, scene
        form_views.give_back()
        full["finish"] = dressed(form, out, sheet, threads)
        result.update(model=str(out / "model.glb"), texture_used=full["finish"]["texture_used"], seen_pct=full["finish"]["seen_pct"])
        if full["finish"]["texture_used"] is not None and full["finish"]["texture_used"] < .15:
            notes.append("less than 15 % of the texture is used and the colours will look blurred: parts with very many small faces break up in the unwrap")
    if to == "compare":
        from workbench import difference
        found = difference.check(out / "model.glb", sheet, out / "differences", threads=threads)
        result.update(differences=found["differences_found"], difference_score=found["score_sum"], difference_picture=str(out / "differences" / "overview.jpg"))
        full["differences"] = found
        for row in found["differences"][:4]:
            todo.append({"part": row.get("part"), "view": row["view"], "pixel": row["pixel"], "what": f"{row['kind']}: {row.get('what', '')}"[:160], "change": "see " + row.get("crop", "the list"), "weight": 0})
    small = [t for t in todo if t["weight"] >= .25][:6] or todo[:1]
    result["next"] = [{k: v for k, v in t.items() if k not in ("row", "weight")} for t in small]
    result["notes"] = notes
    result["pictures"] = {"division": str(out / "parts.jpg"), **({"faults": str(faults_picture)} if faults_picture.exists() else {})}
    result["seconds"] = round(time.monotonic() - start, 1)
    (out / "report.json").write_text(json.dumps({**result, "todo": [{k: v for k, v in t.items() if k != "row"} for t in todo], "checks": full}, default=float))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("form", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--to", choices=STAGES, default="shape")
    parser.add_argument("--sheet", type=Path, help="this sheet_views.json instead of the one named in the form")
    parser.add_argument("--only", action="append", help="make this part alone, without checks; repeat for more")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args(argv)
    form_views.keep_memory()
    try:
        result = build(args.form, args.out, to=args.to, only=args.only, threads=args.threads, sheet=args.sheet)
    except FormError as e:
        print(json.dumps(told(e)))
        return 1
    except (OSError, ValueError) as e:
        print(json.dumps({"ok": False, "error": str(e)}))
        return 1
    print(json.dumps(result, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
