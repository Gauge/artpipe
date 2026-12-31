"""Infer a parallel-axis gear train from measured pivots, preserving the source positions."""

from itertools import combinations
from math import gcd, pi

import numpy as np

from .parts import materials


def pairs(wheels):
    """Minimum-cost spanning tree. Prefer visible pitch contacts, then short hidden meshes."""
    edges = []
    for a, b in combinations(wheels, 2):
        d = float(np.linalg.norm(np.subtract(wheels[a]["center"], wheels[b]["center"])))
        if d == 0:
            raise ValueError(f"{a} and {b} share a centre, describe the compound shaft explicitly")
        size = wheels[a]["radius"] + wheels[b]["radius"]
        edges.append((abs(d-size)/size, d, a, b))
    owner = {key: key for key in wheels}
    free = set(wheels)
    tree = []
    for error, d, a, b in sorted(edges):
        if owner[a] == owner[b] or a not in free or b not in free or error > .10:
            continue
        tree.append((a, b, d, True))
        owner[b] = owner[a]
        free.difference_update([a, b])
    for _, d, a, b in sorted(edges, key=lambda row: row[1]):
        if owner[a] == owner[b]:
            continue
        tree.append((a, b, d, False))
        old = owner[b]
        owner = {k: owner[a] if v == old else v for k, v in owner.items()}
    return tree


def _layers(groups, wheels, pitch, module):
    """Colour the overlap graph so unmatched rims never occupy the same depth."""
    stages = []
    for group in groups:
        occupied = [(wheels[k]["center"], pitch[k] + 1.2*module[k]) for k in group]
        for i, previous in enumerate(stages):
            if all(np.linalg.norm(np.subtract(x, y)) > r+s for x, r in occupied for y, s in previous):
                break
        else:
            i = len(stages)
            stages.append([])
        stages[i].extend(occupied)
        yield i


def _axis(key, kind, at, shape, material, reason, seen=None):
    p = dict(id=key, kind=kind, at=list(map(float, at)), axis=[0, -1, 0], shape=shape,
             material=material, assumed=reason)
    if seen:
        p["seen"] = [dict(picture="front", box=seen["box"], mask=seen["mask"],
                          measured=seen["measured"])]
    return p


def train(read, width_mm, source="front.png"):
    """Build a correctable draft. Scale is the measured frame diameter or subject width."""
    if width_mm <= 0:
        raise ValueError("give one positive width_mm for scale")
    wheels = {p["id"]: p for p in read["parts"] if p["kind"] in ("gear", "pinion")}
    if len(wheels) < 2:
        raise ValueError("fewer than two wheels, choose measured peaks in edits or supply more pivots")
    for k, p in wheels.items():
        if not isinstance(p.get("teeth"), int) or p["teeth"] < 6:
            raise ValueError(f"{k}: choose a peak or set teeth to an integer of at least 6")
    frame = read["frame"]
    if frame and any(np.linalg.norm(np.subtract(p["center"], frame["center"])) > frame["radius"]
                     for p in wheels.values()):
        frame = None  # A single toothed rim cannot enclose this movement.
    if frame:
        origin, radius = frame["center"], frame["radius"]
        what = "outer frame diameter"
    else:
        corners = np.array([p["box"] for p in wheels.values()])
        lo, hi = corners[:, :2].min(0), corners[:, 2:].max(0)
        origin, radius = ((lo+hi)/2).tolist(), (hi[0]-lo[0])/2
        what = "full width across visible wheels"
    scale = float(width_mm / (2*radius))
    picture = dict(file=source, view="front", origin_px=origin, mm_per_px=scale,
                   size_px=read["size_px"], mask=read["mask"])
    m = dict(format="artpipe.machine/1", units="mm", name="movement", scale=dict(what=what, mm=width_mm),
             pictures={"front": picture}, materials=materials(), parts=[], joints=[], links=[])
    tree = pairs(wheels)
    pitch = {k: p["radius"] for k, p in wheels.items()}
    teeth = {k: p["teeth"] for k, p in wheels.items()}
    module = {k: 2 * pitch[k] / teeth[k] for k in wheels}
    direct = []
    for a, b, d, visible in tree:
        if visible:
            common = 2*d / (teeth[a] + teeth[b])
            for k in (a, b):
                module[k] = common
                pitch[k] = common * teeth[k]/2
            direct.append([a, b])
    groups = direct + [[k] for k in wheels if not any(k in g for g in direct)]
    groups.sort(key=lambda group: -max(pitch[k] for k in group))
    depth = {k: i for group, i in zip(groups, _layers(groups, wheels, pitch, module)) for k in group}
    # Front gear width tracks tooth size. Separate planes by a quarter of that width.
    width = float(np.median(list(module.values()))) * scale * 1.5
    step = width * 1.25
    nominal = width / 1.5
    axle = {k: min(.095*pitch[k]*scale, 1.6*nominal) for k in wheels}
    # A shaft crosses every plane behind its wheel. Reallocate teeth within
    # a pair without changing module, sum of teeth or centre distance.
    limits = {}
    for k in wheels:
        clearance = min((np.linalg.norm(np.subtract(wheels[k]["center"], p["center"]))
                         - (axle[q]+.1)/scale for q, p in wheels.items()
                         if depth[q] < depth[k]), default=float("inf"))
        limits[k] = int(2*(clearance/module[k]-1)) if np.isfinite(clearance) else 10**6
    for a, b in direct:
        total = teeth[a]+teeth[b]
        low, high = max(8, total-limits[b]), min(total-8, limits[a])
        if high < low:
            raise ValueError(f"{a} and {b} cannot clear the front shafts, review their measured rims")
        teeth[a] = min(high, max(low, teeth[a]))
        teeth[b] = total-teeth[a]
    for k in wheels:
        teeth[k] = min(teeth[k], limits[k])
        if teeth[k] < 6:
            raise ValueError(f"{k} has no room behind an axle, check for a duplicate hub")

    def place(key, y):
        x, v = wheels[key]["center"]
        return [(x-origin[0])*scale, y, (origin[1]-v)*scale]

    def gear(key, name, y, count, mod, reason):
        p = wheels[key]
        spokes = p.get("spokes", 0) if key == name else 0
        bore = axle[key]+.05
        root = (count/2 - 1.25)*mod
        hub = max(.27*root, bore*1.5)
        shape = dict(teeth=count, module=mod, width=width, bore=bore, spokes=spokes,
                     hub=hub, spoke_width=min(.12*root, 1.3*hub*np.sin(pi/max(spokes, 2))))
        mat = p["material"] if key == name else "steel"
        part = _axis(name, "gear" if key == name else "pinion", place(key, y), shape, mat, reason,
                     p if key == name else None)
        part["symmetry"] = gcd(count, spokes)
        m["parts"].append(part)
        m["joints"].append(dict(type="turn", part=name))

    for k in wheels:
        detail = "Pitch fitted to measured neighbours. Depth, bore and thickness inferred from spacing."
        if k in read.get("edits", {}):
            detail += " Caller selected or corrected a measured wheel."
        if teeth[k] != wheels[k]["teeth"]:
            detail += " Tooth count adjusted to clear the shafts in front."
        gear(k, k, depth[k]*step, teeth[k], module[k]*scale, detail)

    # Each unresolved connection gets a separate hidden pair on the same two
    # shafts. Their shared module is solved from the exact axis distance.
    layer = max(depth.values())
    for a, b, distance, visible in tree:
        if visible:
            left, right, n, z, mod = a, b, teeth[a], teeth[b], module[a]*scale
        else:
            layer += 1
            separation = distance * scale
            n = z = max(14, round(separation / nominal))
            mod = 2*separation/(n+z)
            left, right = f"transfer_{layer}_a", f"transfer_{layer}_b"
            for key, name in [(a, left), (b, right)]:
                gear(key, name, layer*step, n, mod, "No direct mesh at the visible radii. Hidden transfer on the axle.")
                m["links"].append(dict(type="ratio", a=key, b=name, ratio=1))
        m["links"].append(dict(type="gear", a=left, b=right, module=mod, teeth=[n, z]))

    back = (layer+1)*step
    holes = []
    for k, p in wheels.items():
        x, y, z = place(k, depth[k]*step)
        shaft = "shaft_" + k
        low, high = y-width*.5, back+width*.5
        shape = dict(radius=axle[k], length=high-low)
        m["parts"].append(_axis(shaft, "shaft", [x, (low+high)*.5, z], shape, "steel",
                                "Axle reaches the rear support through the wheel bore."))
        holes.append([x, z, axle[k]+.1])
        m["joints"].append(dict(type="fixed", part=shaft, parent=k))
        head = "cap_" + k
        head_r = min(.24*pitch[k]*scale, max(axle[k]*1.6, p["measured"]["hub"]*scale*.85))
        shape = dict(radius=head_r, thickness=width*.2)
        mat = p.get("cap_material", "steel")
        m["parts"].append(_axis(head, "bearing", [x, low-width*.1, z], shape, mat,
                                "Retainer at the measured pivot."))
        m["joints"].append(dict(type="fixed", part=head, parent=k))
        inner = max(p["measured"]["rings"])
        if not p.get("spokes") and .6*p["radius"] < inner < .92*p["radius"]:
            face = "face_" + k
            shape = dict(radius=min(.89*pitch[k]*scale, inner*scale), bore=head_r+.05,
                         thickness=width*.10, sides=96)
            m["parts"].append(_axis(face, "bearing", [x, low-width*.05, z], shape, "steel",
                                    "Face plate inferred from the inner circular boundary."))
            m["joints"].append(dict(type="fixed", part=face, parent=k))
    for fastener in read["parts"]:
        if fastener["kind"] not in ("screw", "bolt", "rivet"):
            continue
        x, v = fastener["center"]
        rad = .7 * fastener["radius"]
        distance = {k: float(np.linalg.norm(np.subtract(p["center"], [x, v]))) for k, p in wheels.items()}
        owners = [k for k in wheels if distance[k]+rad < pitch[k]-1.5*module[k]]
        # Only add a head with a seat. Do not hang a fastener over a gap.
        if owners:
            parent = min(owners, key=depth.get)
            if wheels[parent].get("spokes") or distance[parent]-rad < .25*pitch[parent]:
                continue
            seat = depth[parent]*step-width*.5
            if any(p["id"] == "face_"+parent for p in m["parts"]):
                seat -= width*.10
        elif frame and .88*radius < np.linalg.norm(np.subtract([x, v], origin)) < .97*radius:
            parent = "ground"
            seat = -step-width*.5
        else:
            continue
        shape = dict(radius=rad*scale*.52, length=.035*width, head_radius=rad*scale,
                     head_height=.09*width, bevel=.01*width)
        at = [(x-origin[0])*scale, seat-.0175*width, (origin[1]-v)*scale]
        m["parts"].append(_axis(fastener["id"], fastener["kind"], at, shape, fastener["material"],
                                "Visible head only. Seat inferred from the nearest solid face.", fastener))
        m["joints"].append(dict(type="fixed", part=fastener["id"], parent=parent))
    if frame:
        support = dict(radius=width_mm*.46, holes=holes, thickness=width, sides=128)
        if frame.get("rim"):
            for i, contour in enumerate([frame["rim"], *frame.get("extensions", [])]):
                def local(points):
                    return ((np.array(points)-origin)*[scale, -scale]).tolist()
                border = dict(outline=local(contour["outline"]), thickness=width, bevel=.08*width,
                              windows=[local(hole) for hole in contour["windows"]])
                m["parts"].append(_axis(f"rim_{i}", "frame", [0, -step, 0], border, "brass",
                                        "Exterior contour traced from the picture. Depth and section inferred."))
        else:
            border = dict(radius=width_mm*.5, bore=width_mm*.432, thickness=width, sides=128)
            m["parts"].append(_axis("rim", "bearing", [0, -step, 0], border, "brass",
                                    "Measured exterior arc completed as a retaining ring."))
    else:
        xz = np.array(holes)[:, :2]
        pad = width*2
        x, z = xz.min(0)-pad
        u, v = xz.max(0)+pad
        support = dict(outline=[[x, z], [u, z], [u, v], [x, v]], holes=holes, thickness=width)
    m["parts"].append(_axis("support", "flange" if frame else "plate", [0, back, 0], support,
                            "iron", "Rear support and drilled holes inferred from the pivot pattern."))
    root = max(pitch, key=pitch.get)
    m["controls"] = [dict(id="drive", joint=root, range=[0, 180], moves=sorted(set(wheels)-{root}))]
    m["cycle"] = dict(seconds=4, fps=24, keys=[dict(t=0, drive=0), dict(t=2, drive=180), dict(t=4, drive=0)])
    return m
