"""Rules for turned bodies on axes in the picture plane: pipes, flanges, bolts, nuts, wheels seen from their edge, and screws that open and close a passage.

Every such part gets its own frame: z runs along its line, z = 0 lies where the line starts. All axes lie in one plane, the middle of the machine."""
import numpy as np

from . import model

SHARE = {
    "bevel": .02,       # of the radius: broken edges
    "axis": .1,         # of the smaller width: a held part this near to the axis of its holder stands on that axis
    "wall": .85,        # of the radius: hollow inside of a housing round a screw
    "bore": .6,         # of the radius: passage through a pipe when no end is seen
    "seat": .12,        # of the passage: how far a gate reaches over its edge
    "gate": .5,         # of the passage: thickness of a gate
    "bolts": .84,       # of the flange's radius: circle on which its bolts stand
    "spacing": 3.5,     # bolt heads from one bolt to the next on that circle
    "shank": .48,       # of the head: diameter of a bolt
    "pitch": .12,       # of the screw's diameter when no turns can be counted
    "turns": 4.,        # a screw opens within this many turns; a finer thread gets more starts
    "shaft": .45,       # of the screw: shaft on which its wheel sits
}


class Round:
    def __init__(self, works):
        self.w, self.k, self.g = works, works.k, works.gap
        flat = {n for q in works.works_of("star") for n in q["with"]} | {n for n in works.seen if works._is_hinge(n)}
        self.names = [n for n, p in works.seen.items() if "line" in p and n not in flat and p["kind"] != "spring"]
        self.on = {q["part"]: q["on"] for q in works.works if q.get("part") and q.get("on")}
        self.ends = {n: works.many(works.seen[n]["line"]) for n in self.names}

    def build(self):
        for n in self.order():
            self.straighten(n)
        for n in self.order():
            self.body(n)
        for q in self.w.works_of("screws"):
            self.screw(q)
        for n in self.order():
            if self.w.seen[n]["kind"] == "bolt":
                self.bolts(n)

    def order(self):
        """Holders before what they hold."""
        depth = lambda n, hops=0: 0 if n not in self.on or hops > 40 else 1 + depth(self.on[n], hops + 1)
        return sorted(self.names, key=depth)

    # --- places ----------------------------------------------------------------
    def straighten(self, n):
        """What is held by a turned part and runs nearly along its axis runs exactly along it."""
        q = self.on.get(n)
        if q not in self.ends:
            return
        (a, b), (c, d) = self.ends[n], self.ends[q]
        u, v = (b - a) / np.linalg.norm(b - a), (d - c) / np.linalg.norm(d - c)
        if abs(u @ v) < .996:
            return
        off = lambda p: (p - c) - v * ((p - c) @ v)
        middle = off((a + b) / 2)
        if self.w.seen[n]["kind"] == "bolt" or np.linalg.norm(middle) > SHARE["axis"] * min(self.radius(n), self.radius(q)) * 2:
            return
        self.ends[n] = np.array([a - off(a), b - off(b)])

    def radius(self, n):
        p = self.w.seen[n]
        if len(p.get("profile", [])) > 1:
            return max(q[1] for q in p["profile"]) * self.k
        return (p["circle"][2] if "circle" in p and p["kind"] == "wheel" else p.get("width", 2) / 2) * self.k

    def profile(self, n):
        """Rows of place along the own axis and radius."""
        p, long = self.w.seen[n], self.long(n)
        if len(p.get("profile", [])) > 1:
            return np.array(sorted(p["profile"], key=lambda q: q[0])) * self.k
        r = self.radius(n)
        b = min(SHARE["bevel"] * r, long / 5)
        return np.array([[0, r - b], [b, r], [long - b, r], [long, r - b]])

    def long(self, n):
        return float(np.linalg.norm(self.ends[n][1] - self.ends[n][0]))

    def place(self, a, b):
        """The frame of a part whose axis runs from a to b in the picture."""
        way = (np.asarray(b, float) - a) / np.linalg.norm(np.subtract(b, a))
        # Own x looks at the viewer, so that angle 0 is the front.
        return dict(at=self.w.point(a, 0.), axis=self.w.way([*way, 0.]), x=[0., -1., 0.])

    def add(self, n, kind, own, solids, holder=None, **more):
        r = self.radius(n) if n in self.names else 0.
        self.w.add(n, kind, [-r, r], solids, **more)
        self.w.parts[n]["own"] = own
        self.w.joints[n].update(parent=holder or "ground", type="fixed", welded=True)

    def cut(self, n, spec, own=None):
        """Cut a body that is given in the frame `own` out of part n."""
        spec = dict(spec, cut=True)
        if own is not None:
            local = model.frame(dict(at=spec.pop("at", [0, 0, 0]), axis=spec.pop("axis", [0, 0, 1]), x=spec.pop("x", [1, 0, 0])))
            here = np.linalg.inv(model.frame(self.w.parts[n]["own"])) @ model.frame(own) @ local
            spec.update(at=here[:3, 3].round(4).tolist(), axis=here[:3, 2].tolist(), x=here[:3, 0].tolist())
        self.w.parts[n]["solids"].append(spec)

    def group(self, n):
        """Everything that is firmly joined to n, n included."""
        firm = {frozenset((q["part"], q["on"])) for q in self.w.works_of("fixed")}
        out, grown = {n}, True
        while grown:
            more = {m for pair in firm if pair & out for m in pair} & set(self.names)
            grown, out = not more <= out, out | more
        return out

    def along(self, n, own):
        """Both ends of a part on the axis of a frame, and how far it stands off that axis."""
        back = np.linalg.inv(model.frame(own))
        pts = np.array([back @ [*self.w.point(e, 0.), 1] for e in self.ends[n]])[:, :3]
        return pts[:, 2], np.linalg.norm(pts[:, :2], axis=1)

    def along_side(self, p, own):
        """How far a place in the picture lies beside the axis of a frame."""
        return float((np.linalg.inv(model.frame(own)) @ [*self.w.point(p, 0.), 1])[1])

    def camera(self):
        """What the masks of round parts tell about the place of the viewer: rings of the model and the box each fills in the picture."""
        from PIL import Image
        rounds = []
        for n in self.names:
            p = self.w.seen[n]
            if "mask" not in p or "own" not in self.w.parts.get(n, {}) or p["kind"] in ("bolt", "screw") or len(p.get("profile", [])) > 1:
                continue
            mask = np.array(Image.open(self.w.folder / p["mask"]).convert("L")) > 127
            if not mask.any():
                continue
            v, u = (np.flatnonzero(mask.any(a)) for a in (1, 0))
            box, own, r = [float(u[0]), float(v[0]), float(u[-1] + 1), float(v[-1] + 1)], self.w.parts[n]["own"], self.radius(n)
            at = lambda z: (np.array(own["at"]) + np.array(own["axis"]) * z).round(4).tolist()
            ring = lambda z, radius, *keep: rounds.append(dict(at=at(z), axis=own["axis"], radius=round(radius, 4), box=[box[i] if i in keep else None for i in range(4)]))
            upright = abs(own["axis"][2]) > .7
            if p["kind"] == "wheel" and "circle" in p:
                tube = next(s for s in self.w.parts[n]["solids"] if s["type"] == "ring")
                z, wire = tube["at"][2], tube["wire"]
                ring(z, r, *((0, 2) if upright else (1, 3)))
                first, last = (3, 1) if upright else (0, 2) if own["axis"][0] > 0 else (2, 0)
                ring(z - wire, r - wire, first), ring(z + wire, r - wire, last)
            else:
                ring(self.long(n) / 2, r, *((0, 2) if upright else (1, 3)))
        return rounds if sum(b is not None for q in rounds for b in q["box"]) >= 10 and len({tuple(np.abs(np.round(q["axis"]))) for q in rounds}) > 1 else []

    # --- bodies ----------------------------------------------------------------
    def body(self, n):
        p, own, long = self.w.seen[n], self.place(*self.ends[n]), self.long(n)
        kind = p["kind"]
        if kind == "bolt" or any(q["part"] == n for q in self.w.works_of("screws")):
            return
        if "circle" in p and kind == "wheel":
            solids = self.wheel(p, long, own)
        elif kind == "nut":
            # The widest view of a hexagon is over its corners.
            solids = [dict(type="hex", across=self.radius(n) * 3 ** .5, z=[0, long])]
        else:
            rows = self.profile(n)
            solids = [dict(type="lathe", profile=np.round([[0, rows[0, 0]], *rows[:, ::-1], [0, rows[-1, 0]]], 4).tolist())]
        holder = self.on.get(n)
        self.add(n, kind, own, solids, holder)
        if holder in self.w.parts and "own" in self.w.parts[holder]:
            z, off = self.along(n, self.w.parts[holder]["own"])
            if off.max() > .5 * self.radius(holder) or abs(np.dot(own["axis"], self.w.parts[holder]["own"]["axis"])) < .9:
                # A branch starts inside its holder, so that no gap is left along the curved seam.
                deep = float(self.radius(holder))
                rows = self.profile(n)
                self.w.parts[n]["solids"].insert(0, dict(type="cylinder", radius=round(float(rows[0, 1]), 4), z=[-deep * .5, 1e-3 + float(rows[0, 0])]))
                self.w.parts[n]["branch"] = True

    def wheel(self, p, long, own):
        """A hand wheel seen from its edge. The rim is as thick as it is drawn; spokes that cannot be counted are four."""
        k = self.k
        r, wire = p["circle"][2] * k, p.get("rim", p["circle"][2] * .2) * k / 2
        back = np.linalg.inv(model.frame(own))
        zm = float((back @ [*self.w.point(self.w.at(p["circle"][:2]), 0.), 1])[2])
        hub = max(p.get("hub", 0) * k, .16 * r)
        count = max(len(p.get("spokes", [])), 0) or 4
        half = p.get("spoke_width", 0) * k / 2 or .8 * wire
        arm = [[hub * .5, -half], [r - wire, -half * .8], [r - wire, half * .8], [hub * .5, half]]
        return [dict(type="ring", radius=r - wire, wire=wire, at=[0, 0, zm]), dict(type="cylinder", radius=hub, z=[0, min(long, zm + wire)]),
                dict(type="extrude", outline=np.round(arm, 4).tolist(), z=[zm - .35 * wire, zm + .35 * wire], repeat=count, bevel=.1 * wire)]

    def bolts(self, n):
        """One bolt seen at a flange stands for a full circle of them."""
        w, holder = self.w, self.on.get(n)
        head, long = self.radius(n), self.long(n)
        flange = w.parts[holder]["own"]
        z, _ = self.along(n, flange)
        stack = [m for m in self.group(holder) if m in w.parts and "own" in w.parts[m] and self.along(m, flange)[1].max() < self.g and self.radius(m) > SHARE["bolts"] * self.radius(holder) + head * .5]
        spans = [self.along(m, flange)[0] for m in stack]
        circle = SHARE["bolts"] * self.radius(holder)
        circle = min(circle, self.radius(holder) - 1.1 * head * 3 ** .5 / 2)
        # As many as the spacing gives, but none that would show in the picture and does not.
        most = max(2, 2 * round(2 * np.pi * circle / (2 * head * SHARE["spacing"]) / 2))
        drawn = [v for q in w.many(w.seen[n].get("row", [])) for v in [self.along_side(q, flange)]] or [0.]
        fits = lambda c: all(min(abs(circle * np.sin(2 * np.pi * i / c) - v) for v in drawn) < head for i in range(c))
        count = next((c for c in range(most, 1, -1) if fits(c)), 2)
        if count < most:
            w.notes.append(f"{n}: the spacing asks for {most} bolts, the picture shows room for only {count}")
        own_ends = self.along(holder, flange)[0]
        face = own_ends.max() if z.mean() > own_ends.mean() else own_ends.min()
        out = 1. if z.mean() > own_ends.mean() else -1.
        depth = min(max(abs(s[1] - s[0]) for s in spans) * .8, 6 * head)
        shank = SHARE["shank"] * head
        at = lambda i: [circle * np.cos(2 * np.pi * i / count), circle * np.sin(2 * np.pi * i / count), face]
        for i in range(count):
            spot = model.frame(flange) @ [*at(i), 1]
            axis = (np.array(flange["axis"]) * out).tolist()
            name = n if i == 0 else f"{n}_{i}"
            w.add(name, "bolt", [0, 0], [dict(type="hex", across=head * 3 ** .5, z=[.02, long]), dict(type="cylinder", radius=shank, z=[-depth, .1])], material=n,
                  why=None if i == 0 else f"bolts stand equally spaced round a flange; {n} shows one of them")
            w.parts[name].update(own=dict(at=spot[:3].round(4).tolist(), axis=axis, x=[0., -1., 0.]), group=n)
            w.joints[name].update(parent=holder, type="fixed", welded=True)
            for m in stack:
                self.cut(m, dict(type="cylinder", radius=shank + .02, z=[-depth - self.g, 1.]), w.parts[name]["own"])

    # --- screws ----------------------------------------------------------------
    def screw(self, q):
        w, n, nut = self.w, q["part"], q["on"]
        p, r = w.seen[n], self.radius(n)
        a, b = self.ends[n]
        middle = self.ends[nut].mean(0)
        if np.linalg.norm(a - middle) > np.linalg.norm(b - middle):
            a, b = b, a
        own = self.place(a, b)
        z_nut = np.sort(self.along(nut, own)[0])
        still, firm = self.group(nut), self.group(n)
        top = max([self.long(n)] + [self.along(m, own)[0].max() for m in firm if m != n])
        shoulder = min([top] + [self.along(m, own)[0].min() for m in firm if m != n])
        turns = p.get("turns", 0)
        pitch = np.linalg.norm(b - a) / turns if turns else SHARE["pitch"] * 2 * r
        inner, extra = z_nut[0], []
        travel = max(.8 * (shoulder - z_nut[1]), 2 * pitch)
        down = -travel      # without a passage the screw goes in as far as its thread is seen
        gate = None
        if q.get("into"):
            gate = self.gate(q, own, still, r)
            travel, inner, extra, down = gate["travel"], gate["inner"], gate["solids"], 0.
        else:
            inner = z_nut[0] - .3 * r
        starts = max(1, int(np.ceil(travel / (SHARE["turns"] * pitch))))
        lead = pitch * starts
        depth = min(.45 * pitch, .15 * r)
        shaft = SHARE["shaft"] * r
        solids = [dict(type="thread", radius=r, pitch=pitch, starts=starts, depth=depth, z=[inner, shoulder - .02 if top > shoulder else top]), *extra]
        if top > shoulder:
            solids.append(dict(type="cylinder", radius=shaft, z=[shoulder - .1, top + .1 * r]))
            for m in firm - {n}:
                self.cut(m, dict(type="cylinder", radius=shaft + .02, z=[shoulder - 1, top + r]), own)
        self.add(n, "screw", own, solids)
        # The nut's thread stands in the nut's own frame, which looks the way of the screw; settle() turns it until both meet.
        if np.dot(w.parts[nut]["own"]["axis"], own["axis"]) < 0:
            w.parts[nut]["own"] = self.place(*self.ends[nut][::-1])
        room = .06 * pitch + .03
        self.cut(nut, dict(type="thread", radius=r + room, pitch=pitch, starts=starts, depth=depth, z=[-1., self.long(nut) + 1.]))
        for m in still - {nut}:
            if m in w.parts and "own" in w.parts[m]:
                self.cut(m, dict(type="cylinder", radius=r + self.g, z=[inner - self.g, z_nut[0] + .01]), own)
        w.joints[n].update(type="screw", lead=lead, nut=nut, parent=nut)
        w.joints[n].pop("welded")
        angle = travel / lead * 360 * (-1 if down < 0 else 1)
        w.joints[n]["range"] = [min(-1., angle * 1.01), max(1., angle * 1.01)]
        moves = [m for m in firm] + ([gate["name"]] if q.get("into") else [])
        if q.get("by_hand"):
            w.controls.append(dict(id=n, joint=n, range=[0., round(angle, 2)], moves=moves))
        if q.get("into"):
            w.links.append(dict(type="ratio", a=n, b=gate["name"], ratio=lead / 360))

    def gate(self, q, own, still, r):
        """A gate across the passage, hung on the end of the screw so that the screw can turn in it. Pictured closed."""
        w, g, pipe = self.w, self.g, q["into"]
        axis = np.array(own["axis"])
        line, off = self.along(pipe, own)
        way = np.array(w.parts[pipe]["own"]["axis"])
        if abs(way @ axis) > .5:
            raise ValueError(f"screws: {q['part']} runs along {pipe}; a gate needs a screw that stands across the passage")
        centre = float(np.mean(line))      # place of the passage on the screw's axis
        outer = self.radius(pipe)
        # The hollow above the passage goes as far up as its walls stay thick enough.
        above = sorted((m for m in still if m != pipe and self.along(m, own)[1].max() < r and m in w.parts), key=lambda m: self.along(m, own)[0].min())
        rs, best = r, None
        for i in range(len(above) + 1):
            some = above[:i]
            room = SHARE["wall"] * min([self.radius(m) * (.866 if w.seen[m]["kind"] == "nut" else 1) for m in some if m != q["on"]] + [outer])
            if q["on"] in some:
                break
            top = max([self.along(m, own)[0].max() for m in some] + [centre + outer * .8])
            seat = SHARE["seat"]
            block = 1.3 * rs
            # Lifted, the gate has left the passage and still fits below the top: closed top + travel <= top.
            bore = (top - centre - block - 3 * g) / (3 + 2 * seat)
            bore = min(bore, (room - 2 * g) / (1 + seat), SHARE["bore"] * outer)
            if best is None or bore > best[0]:
                best = bore, room, top, block
        seen = w.seen[pipe].get("bore", 0) * self.k
        bore, room, top, block = best
        if bore <= .5 * rs:
            raise ValueError(f"screws: there is no room for a gate between {pipe} and {q['on']}. Check the lines of the parts between them")
        if seen and seen < bore:
            bore = seen
        elif seen:
            w.notes.append(f"{pipe}: the gate can clear only {bore:.1f} mm of a passage of {seen:.1f} mm radius")
        rg, thick = bore * (1 + SHARE["seat"]), SHARE["gate"] * bore
        travel = bore + rg + g
        head, neck, tall = .42 * rs, .25 * rs, .35 * rs
        low, high = centre + rg + .25 * block, centre + rg + block
        name = f"{q['part']}_gate"
        x = way.tolist()
        across = np.cross(axis, way)
        # Gate in a frame with z along the passage, x across, y along the screw.
        flat = dict(at=(np.array(own["at"]) + axis * centre).round(4).tolist(), axis=x, x=np.cross(axis, way).tolist())
        up = np.sign(np.cross(flat["axis"], flat["x"]) @ axis)
        if up < 0:
            flat["x"] = (-np.array(flat["x"])).tolist()
        box = lambda half, y0, y1, z: dict(type="extrude", outline=np.round([[-half, y0], [half, y0], [half, y1], [-half, y1]], 4).tolist(), z=[-z, z])
        wide, deep = min(.8 * rg, max(1.6 * head, .5 * rg)), max(thick / 2, 1.5 * head)
        solids = [dict(type="cylinder", radius=rg, z=[-thick / 2, thick / 2]), box(rg, 0, rg, thick / 2), box(wide, rg - .1, rg + block, deep)]
        slot0 = rg + .25 * block
        # Head and neck of the screw slide in from the front, then the gate drops into its guide.
        solids += [dict(box(1, slot0 - g / 2, slot0 + tall + g / 2, head + g), cut=True), dict(box(1, slot0 + tall, rg + block + 1, neck + g), cut=True)]
        for s, half in ((solids[-2], head + g), (solids[-1], neck + g)):
            ys = [s["outline"][0][1], s["outline"][2][1]]
            s["outline"] = [[-half, ys[0]], [wide + 1, ys[0]], [wide + 1, ys[1]], [-half, ys[1]]]
        w.add(name, "slider", [0, 0], solids, material=None, why=f"{q['part']} has to close {pipe}; a gate on its end does that and lies inside where no picture shows it")
        w.parts[name]["own"] = flat
        w.joints[name].update(type="slide", parent=pipe, axis=own["axis"], range=[-.1, travel + .1])
        pocket = [dict(type="cylinder", radius=rg + g, z=[-thick / 2 - g, thick / 2 + g]), dict(box(rg + g, 0, top - centre, thick / 2 + g)),
                  dict(box(wide + g, rg - g, top - centre, deep + g))]
        for m in still:
            if m not in w.parts:
                continue
            if m == q["on"]:
                continue
            for s in pocket:
                self.cut(m, s, flat)
            # The passage runs through the pipe, its flanges and whatever reaches into it.
            if w.seen[m]["kind"] != "bolt":
                self.cut(m, dict(type="cylinder", radius=bore, z=[-w.high * 4, w.high * 4]), flat)
        tip = centre + rg + .25 * block
        solids = [dict(type="cylinder", radius=head, z=[tip, tip + tall]), dict(type="cylinder", radius=neck, z=[tip + tall - .1, high + g + .1])]
        return dict(name=name, travel=travel, inner=high + g, solids=solids)
