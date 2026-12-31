"""Read machine.json, check it, and give every part its place and joint."""
from copy import deepcopy
import json
from pathlib import Path
import re

import numpy as np

HERE = Path(__file__).parent
TYPES = {"object": dict, "array": list, "string": str, "boolean": bool}


def _shape_faults(value, rule, where):
    kind = rule.get("type")
    if kind in ("number", "integer"):
        good = type(value) is int or (kind == "number" and type(value) is float and np.isfinite(value))
    else:
        good = kind is None or isinstance(value, TYPES[kind])
    if not good:
        return [f"{where} must be {kind}"]
    out = []
    if "enum" in rule and value not in rule["enum"]:
        out.append(f"{where} is {value!r}; choose from {', '.join(map(str, rule['enum']))}")
    if kind == "array":
        if "length" in rule and len(value) != rule["length"]:
            out.append(f"{where} needs {rule['length']} values")
        for i, item in enumerate(value):
            name = item.get("id") or item.get("part") if isinstance(item, dict) else None
            out += _shape_faults(item, rule.get("items", {}), f"{where}[{name or i}]")
    if kind == "object":
        known, rest = rule.get("properties", {}), rule.get("additionalProperties", True)
        out += [f"{where} has no {key}" for key in rule.get("required", ()) if key not in value]
        for key, item in value.items():
            if key in known:
                out += _shape_faults(item, known[key], f"{where}.{key}")
            elif rest is False:
                out.append(f"{where}.{key} is unknown; known are {', '.join(known)}")
            elif isinstance(rest, dict):
                out += _shape_faults(item, rest, f"{where}.{key}")
    return out


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def spin(axis, degrees):
    """Right-handed turn about an axis through the origin."""
    x, y, z = unit(axis)
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    a = np.radians(degrees)
    return np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * k @ k


def frame(part, turn=None):
    """The part's own frame in machine coordinates, as a 4x4 matrix."""
    z = unit(part["axis"])
    x = np.asarray(part.get("x") or ([0, 1, 0] if abs(z[0]) > .9998 else [1, 0, 0]), float)
    x = unit(x - z * (x @ z))
    out = np.eye(4)
    out[:3, :3] = spin(z, part.get("turn", 0) if turn is None else turn) @ np.stack([x, np.cross(z, x), z], 1)
    out[:3, 3] = part["at"]
    return out


def faults(m):
    """Everything that is wrong with the file, in plain words."""
    out = _shape_faults(m, json.loads((HERE / "schema.json").read_text()), "machine")
    if out:
        return out
    parts = {p["id"]: p for p in m["parts"]}
    if len(parts) != len(m["parts"]):
        out.append("two parts have the same id")
    for p in m["parts"]:
        if not re.fullmatch(r"[a-z][a-z0-9_]*", p["id"]) or p["id"] == "ground":
            out.append(f"part id {p['id']!r}: use lower case letters, digits and underscore, not ground")
        if p["material"] not in m["materials"]:
            out.append(f"part {p['id']}: material {p['material']} is not in materials")
        if np.linalg.norm(p["axis"]) < 1e-9:
            out.append(f"part {p['id']}: axis has no length")
        elif p.get("x") and np.linalg.norm(np.cross(unit(p["axis"]), p["x"])) < 1e-6:
            out.append(f"part {p['id']}: x lies along axis")

    def known(name, where, ground=False):
        if name not in parts and not (ground and name == "ground"):
            out.append(f"{where}: there is no part {name!r}")

    rods = m.get("rods", [])
    jointed = [j["part"] for j in m["joints"]] + [r["part"] for r in rods]
    for name in sorted({n for n in jointed if jointed.count(n) > 1}):
        out.append(f"{name} has more than one joint; close loops with rods or a pin link")
    for j in m["joints"]:
        known(j["part"], "joints")
        known(j.get("parent", "ground"), f"joint {j['part']}", True)
        if j["type"] == "screw" and not j.get("lead"):
            out.append(f"joint {j['part']}: screw needs lead")
        if "nut" in j:
            known(j["nut"], f"joint {j['part']}")
        if "range" in j and j["range"][0] > j["range"][1]:
            out.append(f"joint {j['part']}: range runs backwards")
    for r in rods:
        for key in ("part", "a", "b"):
            known(r[key], f"rod {r['part']}", key != "part")
    movable = {j["part"] for j in m["joints"] if j["type"] in ("turn", "slide", "screw")}
    movable |= {r["part"] for r in rods if r.get("axis")}
    need = {"gear": ("a", "b", "teeth"), "rack": ("a", "b"), "ratio": ("a", "b", "ratio"), "follow": ("a", "b", "table"),
            "pin": ("a", "b", "at"), "ratchet": ("a", "b", "teeth"), "spring": ("part", "a", "at", "b", "to")}
    for i, k in enumerate(m.get("links", [])):
        where = f"link {k.get('id', i)} ({k['type']})"
        missing = [key for key in need[k["type"]] if key not in k]
        out += [f"{where} has no {key}" for key in missing]
        if missing:
            continue
        if k["type"] in ("pin", "spring"):
            known(k["a"], where, True), known(k["b"], where, True)
        else:
            out += [f"{where}: {k[key]!r} has no turn, slide or screw joint" for key in ("a", "b") if k[key] not in movable]
        if k["type"] == "follow":
            xs = [row[0] for row in k["table"]]
            if len(xs) < 2 or any(b <= a for a, b in zip(xs, xs[1:])):
                out.append(f"{where}: table needs two or more pairs with rising a")
        if k["type"] == "rack" and "ratio" not in k and not ("module" in k and "teeth" in k):
            out.append(f"{where}: give ratio, or module and teeth")
        if k["type"] == "spring":
            known(k["part"], where)
            if k["part"] in jointed:
                out.append(f"{where}: {k['part']} lies between its two ends and takes no joint")
    controls = {c["id"]: c for c in m["controls"]}
    for c in m["controls"]:
        if c["joint"] not in movable:
            out.append(f"control {c['id']}: {c['joint']!r} has no turn, slide or screw joint")
        for name in c.get("moves", []):
            known(name, f"control {c['id']}")
    for k in m.get("locks", []):
        out += [f"lock: {n!r} has no movable joint" for n in (k["joint"], k["until"]["joint"]) if n not in movable]
    keys = m["cycle"]["keys"]
    times = [k["t"] for k in keys]
    if len(keys) < 2 or times[0] != 0 or times[-1] != m["cycle"]["seconds"] or any(b <= a for a, b in zip(times, times[1:])):
        out.append("cycle.keys need rising t from 0 to seconds")
    for k in keys:
        for name, value in k.items():
            if name == "t":
                continue
            if name not in controls:
                out.append(f"cycle key at {k['t']}: there is no control {name!r}")
            elif not controls[name]["range"][0] <= value <= controls[name]["range"][1]:
                out.append(f"cycle key at {k['t']}: {name} = {value} is outside its range")
    if not out:
        parents = {j["part"]: j.get("parent", "ground") for j in m["joints"]} | {r["part"]: r["a"] for r in rods}
        for name in parents:
            seen, at = set(), name
            while at in parents and at not in seen:
                seen.add(at)
                at = parents[at]
            if at in seen:
                out.append(f"{name} hangs on itself through its parents")
    return out


def expand(m):
    """Write out parts with `repeat`, and the joints, rods, links and moves that name them."""
    rings = {p["id"]: dict(p["repeat"], axis=p["repeat"].get("axis", p["axis"]), at=p["repeat"].get("at", [0, 0, 0])) for p in m["parts"] if p.get("repeat")}
    if not rings:
        return m
    m = deepcopy(m)
    for name, ring in rings.items():
        if ring["count"] < 2:
            raise ValueError(f"part {name}: repeat needs a count of 2 or more")

    def turned(row, ring, i, names):
        turn, centre = spin(ring["axis"], 360 * i / ring["count"]), np.asarray(ring["at"], float)
        out = deepcopy(row)
        for key in ("at", "a_at", "b_at", "to"):
            if key in out:
                out[key] = (turn @ (np.asarray(out[key], float) - centre) + centre).tolist()
        for key in ("axis", "x"):
            if key in out:
                out[key] = (turn @ np.asarray(out[key], float)).tolist()
        for key in names:
            if out.get(key) in rings:
                if rings[out[key]]["count"] != ring["count"]:
                    raise ValueError(f"{out[key]} is repeated {rings[out[key]]['count']} times, but {ring['count']} are needed beside it")
                out[key] = f"{out[key]}_{i + 1}"
        return out

    def rows(items, names):
        out = []
        for row in items:
            ring = next((rings[row[k]] for k in names if row.get(k) in rings), None)
            out += [row] if ring is None else [turned(row, ring, i, names) for i in range(ring["count"])]
        return out
    for p in m["parts"]:
        if p["id"] in rings:
            p["x"] = frame(p, 0)[:3, 0].tolist()
            p.setdefault("group", p["id"])
            for r in [*m.get("joints", [])]:
                if r["part"] == p["id"]:
                    r.setdefault("at", p["at"]), r.setdefault("axis", p["axis"])
    m["parts"] = rows(m["parts"], ("id",))
    for p in m["parts"]:
        p.pop("repeat", None)
    m["joints"] = rows(m["joints"], ("part", "parent"))
    m["rods"] = rows(m.get("rods", []), ("part", "a", "b"))
    m["links"] = rows(m.get("links", []), ("a", "b", "part", "carrier"))
    for c in m["controls"]:
        c["moves"] = [n for name in c.get("moves", []) for n in ([f"{name}_{i + 1}" for i in range(rings[name]["count"])] if name in rings else [name])]
    return m


def load(path):
    m = json.loads(Path(path).read_text(encoding="utf-8"))
    wrong = _shape_faults(m, json.loads((HERE / "schema.json").read_text()), "machine")
    if wrong:
        raise ValueError("; ".join(wrong[:12]))
    m = expand(m)
    wrong = faults(m)
    if wrong:
        raise ValueError("; ".join(wrong[:12]) + (f"; and {len(wrong) - 12} more" if len(wrong) > 12 else ""))
    return m


def joints(m):
    """Every part's joint with all fields filled in. A rod hangs on its first end."""
    parts = {p["id"]: p for p in m["parts"]}
    out = {name: dict(part=name, parent="ground", type="fixed", at=p["at"], axis=p["axis"]) for name, p in parts.items()}
    for j in m["joints"]:
        out[j["part"]].update(j)
    for r in m.get("rods", []):
        out[r["part"]].update(parent=r["a"], type="turn" if r.get("axis") else "ball", at=r["a_at"], axis=r.get("axis", [0, 0, 1]))
    return out


def pins(m):
    """Points that two parts share all the time."""
    out = [dict(a=k["a"], b=k["b"], at=k["at"], name=k.get("id", f"{k['a']}_{k['b']}")) for k in m.get("links", []) if k["type"] == "pin"]
    return out + [dict(a=r["part"], b=r["b"], at=r["b_at"], name=r["part"]) for r in m.get("rods", [])]


def contact(m, link):
    """Where two wheels touch: point, direction from each centre, and pitch radii."""
    parts, js = {p["id"]: p for p in m["parts"]}, joints(m)
    a, b = js[link["a"]], js[link["b"]]
    ca, cb = np.asarray(parts[link["a"]]["at"], float), np.asarray(parts[link["b"]]["at"], float)
    za, zb = link["teeth"]
    na, nb = unit(a["axis"]), unit(b["axis"])
    gap = cb - ca
    across = gap - na * (gap @ na)
    parallel = abs(na @ nb) > .9999
    distance = np.linalg.norm(across)
    if parallel:
        module = link.get("module", 2 * distance / abs(za + zb))
        ua = unit(across) * (1 if za > 0 and zb > 0 else (-1 if zb < 0 else 1))
    else:
        module = link.get("module", 2 * distance / abs(za))
        ua = unit(across)
    ra, rb = abs(za) * module / 2, abs(zb) * module / 2
    point = ca + ua * ra
    ub = point - cb
    ub = unit(ub - nb * (ub @ nb))
    return dict(point=point, ua=ua, ub=ub, ra=ra, rb=rb, module=module, na=na, nb=nb, parallel=parallel,
                distance=distance, wanted=abs(za + zb) * module / 2 if parallel else None)


def gear_ratio(m, link):
    """Turns of b for one turn of a, with the sign that the two axes ask for."""
    c = contact(m, link)
    speed = np.cross(c["na"], c["ua"])
    return float(np.sign(np.cross(c["nb"], c["ub"]) @ speed)) * abs(link["teeth"][0] / link["teeth"][1])


def settle(m):
    """Turn wheels so that every tooth faces a gap. A wheel with a rod, a pin or its own `turn` stays."""
    m = deepcopy(m)
    parts = {p["id"]: p for p in m["parts"]}
    held = {p["id"] for p in m["parts"] if "turn" in p}
    held |= {r[k] for r in m.get("rods", []) for k in ("a", "b")} | {k[e] for k in m.get("links", []) if k["type"] == "pin" for e in ("a", "b")}
    for j in m["joints"]:
        if j["type"] == "screw" and j.get("nut"):
            screw, nut = parts[j["part"]], parts[j["nut"]]
            axis = unit(j.get("axis", screw["axis"]))
            rise = 360 * (np.subtract(nut["at"], screw["at"]) @ axis) / j["lead"]
            # The nut's zero has to lie where the screw's ridge passes the nut's own z = 0.
            ridge = spin(axis, rise) @ frame(screw)[:3, 0]
            zero = frame(nut, 0)
            nut["turn"] = float(np.degrees(np.arctan2(ridge @ zero[:3, 1], ridge @ zero[:3, 0])))
            held.add(j["nut"])
    gears = [k for k in m.get("links", []) if k["type"] == "gear"]
    rows, left = [], list(gears)
    while left:
        link = next((k for k in left if k["a"] in held or k["b"] in held), left[0])
        left.remove(link)
        c, (za, zb) = contact(m, link), link["teeth"]
        a, b = parts[link["a"]], parts[link["b"]]
        pitch = np.pi * c["module"]

        def angle(part, u):
            f = frame(part, 0)
            return np.degrees(np.arctan2(u @ f[:3, 1], u @ f[:3, 0]))

        # Tooth place along the common tangent. Own axis of the part, which may point against the joint's.
        tangent = np.cross(unit(a["axis"]), c["ua"])
        side = np.sign(np.cross(unit(b["axis"]), c["ub"]) @ tangent)
        place_a = np.radians(a.get("turn", 0) - angle(a, c["ua"])) * c["ra"]
        place_b = side * np.radians(b.get("turn", 0) - angle(b, c["ub"])) * c["rb"]
        off = (place_b - place_a - pitch / 2 + pitch / 2) % pitch - pitch / 2
        if link["b"] not in held:
            b["turn"] = float(b.get("turn", 0) - side * np.degrees(off / c["rb"]))
            off = 0.
        elif link["a"] not in held:
            a["turn"] = float(a.get("turn", 0) + np.degrees(off / c["ra"]))
            off = 0.
        held |= {link["a"], link["b"]}
        rows.append(dict(a=link["a"], b=link["b"], teeth=link["teeth"], module_mm=round(c["module"], 4),
                         distance_mm=round(float(c["distance"]), 4),
                         distance_error_mm=None if c["wanted"] is None else round(float(c["distance"] - c["wanted"]), 4),
                         mesh_error_mm=round(float(off), 4)))
    return m, rows
