"""Does anything pass through anything? Exact cuts of closed solids over the whole cycle."""
import numpy as np

from . import model, simple

LIMIT = .2  # mm


def to_surface(points, triangles):
    """Distance from each point to the nearest of the triangles (n,3,3)."""
    a, ab, ac = triangles[:, 0], triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    normal = np.cross(ab, ac)
    good = np.linalg.norm(normal, axis=1) > 1e-12
    a, ab, ac, normal = a[good], ab[good], ac[good], normal[good]
    area = (normal ** 2).sum(1)
    best = np.full(len(points), np.inf)
    for start in range(0, len(points), 256):
        p = points[start:start + 256, None] - a
        w = np.stack([(np.cross(p, ac) * normal).sum(2) / area, (np.cross(ab, p) * normal).sum(2) / area], 2)
        inside = (w >= 0).all(2) & (w.sum(2) <= 1)
        d = np.where(inside, np.abs((p * normal).sum(2)) / np.sqrt(area), np.inf)
        for origin, edge in ((0 * ab, ab), (0 * ac, ac), (ab, ac - ab)):
            q = p - origin
            t = np.clip((q * edge).sum(2) / (edge ** 2).sum(1), 0, 1)
            d = np.minimum(d, np.linalg.norm(q - t[..., None] * edge, axis=2))
        best[start:start + 256] = d.min(1)
    return best


class Skin:
    """Distances to the surface of one solid: large triangles all, small ones by their nearest middles. Never too short, now and then too long."""
    def __init__(self, solid):
        from scipy.spatial import cKDTree
        vertices, triangles = simple.arrays(solid)
        t = self.all = vertices[triangles]
        size = np.linalg.norm(t - np.roll(t, 1, 1), axis=2).max(1)
        cut = np.sort(size)[-min(300, len(size))]
        self.large, self.small = t[size >= cut], t[size < cut]
        self.tree = cKDTree(self.small.mean(1)) if len(self.small) else None

    def distance(self, points):
        out = to_surface(points, self.large)
        if self.tree is not None:
            for start in range(0, len(points), 200):
                p = points[start:start + 200]
                near = np.unique(self.tree.query(p, min(12, len(self.small)))[1])
                out[start:start + 200] = np.minimum(out[start:start + 200], to_surface(p, self.small[near]))
        return out


def depth(a, b, skins=None, move=None):
    """How deep two solids lie in one another in mm, and where. 0 when they only touch.

    `skins` are ready Skins of a and of b before `move` brought b to its place."""
    both = a ^ b
    if both.is_empty() or both.volume() < 1e-6:
        return 0., None
    low, high = np.array(both.bounding_box()).reshape(2, 3)
    size = (high - low).max()
    if size > 1:
        both = both.refine_to_length(max(.5, size / 24))
    points = simple.arrays(both)[0]
    if len(points) > 1200:
        points = points[np.linspace(0, len(points) - 1, 1200).astype(int)]
    # A point of the shared body lies on one skin; its way to the other skin is the depth there.
    skins = skins or (Skin(a), Skin(b))
    back = np.eye(4) if move is None else np.linalg.inv(move)
    there = points @ back[:3, :3].T + back[:3, 3]
    way = np.maximum(skins[0].distance(points), skins[1].distance(there))
    order, best, i = np.argsort(-way), -1., 0
    for start in range(0, len(order), 16):
        if way[order[start]] <= best:
            break
        some = order[start:start + 16]
        exact = np.maximum(to_surface(points[some], skins[0].all), to_surface(there[some], skins[1].all))
        if exact.max() > best:
            best, i = float(exact.max()), int(some[exact.argmax()])
    return best, points[i].round(2).tolist()


def corners(low, high):
    return np.array([[x, y, z, 1] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])])


def stretched(short, long, factor, span):
    """A spring between two builds of the same vertices, `span` apart in factor."""
    return short + (long - short) * (factor - 1) / span


def carve(m, r, shapes):
    """Cut out of each part with `room` what the named parts pass through. Returns new shapes and how much each part lost, percent."""
    mf, parts = simple.kernel(), {p["id"]: p for p in m["parts"]}
    index, out, lost = {n: i for i, n in enumerate(r["names"])}, dict(shapes), {}
    for name, p in parts.items():
        if not p.get("room"):
            continue
        body, gap, frame = simple.body(*shapes[name][:2]), p["room"]["gap"], model.frame(p)
        before = body.volume()
        low, high = np.array(body.bounding_box()).reshape(2, 3)
        around = mf.Manifold.cube((high - low + 4 * gap).tolist()).translate((low - 2 * gap).tolist())
        for other in p["room"]["parts"]:
            seen, done, cut = set(), [], None
            solids = parts[other].get("shape", {}).get("solids", [])
            if any(s["type"] == "thread" and not s.get("cut") for s in solids):
                # A thread that turns sweeps a plain cylinder.
                smooth = [dict(s, type="cylinder") if s["type"] == "thread" else s for s in solids]
                tool = simple.body(*simple.build(dict(parts[other], shape=dict(solids=smooth))))
            else:
                tool = simple.body(*shapes[other][:2]).simplify(.1 * gap)
            for f in range(len(r["places"])):
                between = np.linalg.inv(r["places"][f, index[name]] @ frame) @ r["places"][f, index[other]] @ model.frame(parts[other])
                key = tuple(between[:3].round(3).ravel())
                if key in seen:
                    continue
                seen.add(key)
                # Only what is near this part counts; the rest of a long tool costs time and memory.
                near = tool.transform(between[:3]) ^ around
                if near.is_empty():
                    continue
                # Where the tool has hardly moved since an earlier cut, that cut's own margin is enough.
                box = corners(*np.array(near.bounding_box()).reshape(2, 3))
                if any(np.linalg.norm((box @ (between @ np.linalg.inv(old) - np.eye(4)).T)[:, :3], axis=1).max() < .3 * gap for old in done):
                    continue
                done.append(between)
                cuts = [near] + [near.translate((s * gap * e).tolist()) for e in np.eye(3) for s in (1, -1)]
                cuts = [c for c in cuts if not (c ^ body).is_empty()]
                if not cuts:
                    continue
                if cut is not None:
                    # What turns on its own axis takes no more room at the next angle.
                    probe = mf.Manifold.batch_boolean([near.translate((s * .7 * gap * e).tolist()) for e in np.eye(3) for s in (1, -1)], mf.OpType.Add) ^ around
                    if (probe - cut).volume() < 1e-5 * probe.volume():
                        continue
                new = mf.Manifold.batch_boolean(cuts, mf.OpType.Add) ^ around
                cut = new if cut is None else cut + new
            if cut is not None:
                # In one go: simplified after every place, hundreds of small errors add up to dents in flat faces.
                body = body - cut.simplify(.05 * gap)
            if body.is_empty():
                raise ValueError(f"{name} makes way for {other}, and nothing of it is left. {other} covers it in the picture: check both outlines and what carries what")
        # Crumbs that hang on nothing go with what was cut out.
        # A hollow inside comes back as a piece of negative volume and stays.
        crumbs = [c for c in body.decompose() if 0 < c.volume() < .002 * before]
        if crumbs:
            body = body - mf.Manifold.batch_boolean(crumbs, mf.OpType.Add)
        lost[name] = round(100 * (1 - body.volume() / before), 2)
        out[name] = (*simple.arrays(body.simplify(.002)), *shapes[name][2:])
        if len(out[name]) > 2 and lost[name]:
            out[name] = (*out[name][:2], None)
    return out, lost


def overlaps(m, r, shapes, limit=LIMIT, springs=None, every=1):
    """The deepest overlap of every pair over all frames. `shapes` are arrays in own frames, by part."""
    names, places, springs = r["names"], r["places"], springs or {}
    parts = {p["id"]: p for p in m["parts"]}
    own = {n: model.frame(parts[n]) for n in names}
    apart = lambda a, b: np.linalg.inv(places[:, names.index(a)]) @ places[:, names.index(b)]
    ready = {n: simple.body(*shapes[n][:2]) for n in names if n not in springs}
    joints = model.joints(m)
    # Welded to one another, straight or through others: one body.
    root = lambda n: root(joints[n]["parent"]) if n in joints and joints[n].get("welded") else n
    boxes = {n: corners(shapes[n][0].min(0), shapes[n][0].max(0)) for n in names}
    seen, worst, skins = {}, {}, {}

    def skin(n):
        if n in springs or n not in skins:
            skins[n] = Skin(now[n])
        return skins[n]
    for f in range(0, len(places), every):
        at = {n: places[f, i] @ own[n] for i, n in enumerate(names)}
        now = dict(ready)
        for n, (long, span) in springs.items():
            now[n] = simple.body(stretched(shapes[n][0], long, r["stretch"][n][f], span), shapes[n][1])
            v = np.array(now[n].bounding_box())
            boxes[n] = corners(v[:3], v[3:])
        spans = {n: (at[n] @ boxes[n].T)[:3].T for n in names}
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                if (spans[a].max(0) < spans[b].min(0)).any() or (spans[b].max(0) < spans[a].min(0)).any():
                    continue
                between = np.linalg.inv(at[a]) @ at[b]
                key = (a, b, tuple(between[:3].round(5).ravel()))
                if key not in seen or a in springs or b in springs:
                    placed = now[b].transform(between[:3])
                    if (now[a] ^ placed).is_empty():
                        deep, where = 0., None
                    else:
                        deep, where = depth(now[a], placed, (skin(a), skin(b)), between)
                    seen[key] = deep, None if where is None else (at[a] @ [*where, 1])[:3].round(2).tolist()
                deep, where = seen[key]
                old = worst.get((a, b))
                if old is None or deep > old["depth_mm"]:
                    worst[a, b] = dict(a=a, b=b, depth_mm=deep, frame=f, at=where)
    rows = []
    for (a, b), row in worst.items():
        row["depth_mm"] = round(row["depth_mm"], 4)
        # What never moves against each other is one body, even when it hangs side by side.
        row["welded"] = root(a) == root(b) or m.get("joined", False) and float(np.ptp(apart(a, b), axis=0).max()) < 1e-6
        row["good"] = row["welded"] or row["depth_mm"] <= limit
        rows.append(row)
    return sorted(rows, key=lambda row: (row["good"], -row["depth_mm"]))


def contact(m, r, shapes, height, every=6):
    """Does every moving part keep touching what carries or drives it? Largest distance over the cycle, limit 1 % of the height."""
    js, parts, index = model.joints(m), {p["id"]: p for p in m["parts"]}, {n: i for i, n in enumerate(r["names"])}
    limit, rows, ready = .01 * height, [], {}

    def solid(n):
        if n not in ready:
            ready[n] = simple.body(*shapes[n][:2])
        return ready[n]
    root = lambda n: root(js[n]["parent"]) if n in js and js[n].get("welded") else n

    def body(n):
        """All parts that are one with this one, such as the pin of a hinge."""
        return {q for q in js if root(q) == root(n)} | {n}

    def apart(a, b):
        """Distance of two solids, 0 when a shift by the limit brings them together."""
        if any(not (a ^ b.translate((s * limit * e).tolist())).is_empty() for e in np.eye(3) for s in (0, 1, -1)):
            return 0.
        va, vb = (simple.arrays(s)[0] for s in (a, b))
        from scipy.spatial import cKDTree
        near = float(cKDTree(va).query(vb)[0].min())
        return min(near, float(a.min_gap(b, 5 * limit)) if len(va) * len(vb) < 4e6 else near)

    def adrift(name, mates, moves):
        """Pieces of a part that hang on nothing at rest: neither on another piece nor on what holds the part."""
        at = lambda n: solid(n).transform((r["places"][0, index[n]] @ model.frame(parts[n]))[:3])
        # A screw's own room in its nut and the like comes back as a hollow; only what is solid counts.
        left = [p for p in at(name).decompose() if p.volume() > 1e-3]
        reached = [at(m) for m in mates if m in index]
        whole, first = len(left), len(reached)
        while reached and left:
            # Between a bearing and its shaft there is air on both sides; pieces of one part have to touch.
            near = limit if moves and first > 0 else .004 * height
            first -= 1
            tool = reached.pop(0)
            low, high = np.array(tool.bounding_box()).reshape(2, 3)
            for p in list(left):
                a, b = np.array(p.bounding_box()).reshape(2, 3)
                if (a > high + near).any() or (b < low - near).any():
                    continue
                if any(not (tool ^ p.translate((s * near * e).tolist())).is_empty() for e in np.eye(3) for s in (0, 1, -1)):
                    left.remove(p)
                    reached.append(p)
        return len(left), whole

    for name, j in js.items():
        mates = body(j["parent"]) | {k[e] for k in m.get("links", []) if k.get("type") != "spring" and name in (k.get("a"), k.get("b")) for e in "ab"} - {name}
        mates.discard("ground")
        mates.discard(name)
        if not mates:
            continue
        worst, seen = (0., 0, None), {}
        for f in range(0, len(r["places"]), every):
            best = np.inf, None
            for mate in sorted(mates, key=lambda n: n != j["parent"]):
                if best[0] <= limit:
                    break
                between = np.linalg.inv(r["places"][f, index[mate]] @ model.frame(parts[mate])) @ r["places"][f, index[name]] @ model.frame(parts[name])
                key = mate, tuple(between[:3].round(3).ravel())
                if key not in seen:
                    seen[key] = apart(solid(mate), solid(name).transform(between[:3]))
                best = min(best, (seen[key], mate), key=lambda q: q[0])
            if best[0] > worst[0]:
                worst = best[0], f, best[1]
        free, whole = adrift(name, mates, j["type"] != "fixed")
        rows.append(dict(part=name, mates=sorted(mates), away_mm=round(worst[0], 3), frame=worst[1], pieces=whole, adrift=free, good=bool(worst[0] <= limit and not free)))
    return rows


def meshing(m, r, shapes, reach=3.):
    """Free room between each pair of wheels: smallest and largest over the cycle."""
    parts, index = {p["id"]: p for p in m["parts"]}, {n: i for i, n in enumerate(r["names"])}
    rows = []
    for k in m.get("links", []):
        if k["type"] != "gear" or min(k["teeth"]) < 0:
            continue
        a, b = (simple.body(*shapes[k[e]][:2]) for e in "ab")
        gaps = []
        for f in range(len(r["places"])):
            pose = [r["places"][f, index[k[e]]] @ model.frame(parts[k[e]]) for e in "ab"]
            gaps.append(a.min_gap(b.transform((np.linalg.inv(pose[0]) @ pose[1])[:3]), reach))
        rows.append(dict(a=k["a"], b=k["b"], gap_mm=[round(min(gaps), 4), round(max(gaps), 4)], good=max(gaps) < reach))
    return rows
