"""From relations to joints. The reading says what carries what and how it moves; nothing here knows what kind of machine it is.

Order: check the list, set each shape in depth, make the joints, find how far everything can go by trying it, cut the room that moving parts need."""
import numpy as np

from . import model, outline, simple, solve

SHARE = {
    "plate": .07,       # of its smaller side: thickness of a flat part
    "deep": .6,         # of its width: depth of the block that a machine stands on
    "edge": .06,        # of the thickness: round edges of flat parts and blocks
    "shaft": .3,        # of the smaller width near the pivot: radius of a hidden shaft
    "pin": .45,         # of a barrel: radius of the pin that runs through it
    "pitch": .12,       # of a screw's diameter when no turns can be counted
    "slide": .8,        # of its own length: the most a part slides when nothing stops it
}
MOST = {"swings": 100., "beam": 20., "free": 90.}  # degrees: hinge, lever or beam about an axis at the viewer, wheel that drives nothing
WORDS = ("fixed", "turns", "swings", "slides", "screws", "rolls", "hangs")
STEPS = 40


def faults(reading):
    """What is wrong with the list of relations, in plain words with the next step."""
    out, parts = [], {p["id"]: p for p in reading["parts"]}
    carried = {}
    for i, q in enumerate(reading["relations"]):
        say = f"relation {i + 1} ({q.get('part')} {q['how']} {q.get('on') or q.get('with') or ''})".replace(" )", ")")
        for key in ("part", "on", "with"):
            if q.get(key) and q[key] not in parts:
                out.append(f"{say}: {q[key]} is not in parts. Use one of: {', '.join(parts)}")
        if q["how"] == "rolls":
            if not q.get("with"):
                out.append(f"{say}: say with which part it rolls")
            continue
        if not q.get("on"):
            out.append(f"{say}: say on which part")
            continue
        if q["part"] == q["on"]:
            out.append(f"{say}: a part cannot carry itself")
        if q["how"] == "hangs" and "at" not in q:
            out.append(f"{say}: give at, the point it hangs from")
        if q["how"] in ("turns", "swings") and "at" not in q and "line" not in q and "circle" not in parts.get(q["part"], {}) and "line" not in parts.get(q["part"], {}):
            out.append(f"{say}: give at when the axis looks at the viewer, or line when it lies in the picture")
        if q["how"] in ("slides", "screws") and "line" not in q and "line" not in parts.get(q["part"], {}):
            out.append(f"{say}: give line, the way it goes")
        first = carried.setdefault(q["part"], q)
        if first is not q and "fixed" in (first["how"], q["how"]) and first["on"] != q["on"]:
            out.append(f"{q['part']} is fixed to {(first if first['how'] == 'fixed' else q)['on']} and also {(q if first['how'] == 'fixed' else first)['how']} on "
                       f"{(q if first['how'] == 'fixed' else first)['on']}: these contradict each other. Keep one of the two")
        elif first is not q and first["on"] == q["on"]:
            out.append(f"{q['part']} has two relations to {q['on']} ({first['how']}, {q['how']}): keep one. A screw turns and moves along at once")
    for name in carried:
        seen, now = [], name
        while now in carried and now not in seen:
            seen.append(now)
            now = carried[now]["on"]
        if now in seen and seen[0] == now and min(seen) == name:
            out.append(f"{' on '.join([*seen, now])}: they carry each other in a circle. Take away one of these relations")
    for n, p in parts.items():
        if p["kind"] == "wire":
            if len(p.get("path", [])) < 3 or not p.get("wire"):
                out.append(f"{n} is a wire: give path, its middle line with at least 3 points, and wire, its thickness")
            for end in p.get("ends", []):
                if end not in parts:
                    out.append(f"{n}: ends names {end}, which is not in parts. Use one of: {', '.join(parts)}")
        if p.get("inner_profile") and len(p.get("profile", [])) > 1:
            outer = np.array(sorted(p["profile"]), float).T
            if any(r >= np.interp(d, *outer) for d, r in p["inner_profile"]):
                out.append(f"{n}: inner_profile has to lie inside profile. At the same distance its radius must be smaller")
        elif p.get("inner_profile"):
            out.append(f"{n}: inner_profile needs profile, the outside of the same part")
        s = p.get("seams")
        if s and ("line" not in p or any(not a < b for a, b in zip([0, *s], [*s, 1]))):
            out.append(f"{n}: seams are fractions between 0 and 1 along its line, each larger than the one before, such as [0.2, 0.4, 0.6, 0.8]")
    ground = [n for n in parts if n not in carried]
    if len(ground) > 1:
        out.append(f"{', '.join(ground)}: nothing says what carries them, and only one part can stand on the ground. Give each of the others a relation, fixed when it does not move")
    if not any(q.get("by_hand") for q in reading["relations"]):
        out.append("no part is moved by hand: set by_hand on the relation of the part that a person or the wind moves")
    return out


class Relate:
    def __init__(self, works, relations):
        self.w, self.g = works, works.gap
        self.carry, self.second, self.rolls = {}, [], []
        for q in relations:
            if q["how"] == "rolls":
                self.rolls.append(q)
            elif q["part"] in self.carry:
                self.second.append(q)
            else:
                self.carry[q["part"]] = q
        depth = lambda n, k=0: 0 if n not in self.carry else 1 + depth(self.carry[n]["on"])
        self.rank = {n: depth(n) for n in works.seen}
        self.order = sorted(works.seen, key=lambda n: (self.rank[n], works.seen[n]["layer"]))
        self.mid, self.half, self.near, self.cuts = {}, {}, set(), {}
        self.shackles, self.wires = {}, {}

    def on(self, n):
        return self.carry[n]["on"] if n in self.carry else "ground"

    def firm(self, n):
        """Everything that moves as one with n."""
        root = lambda m: root(self.on(m)) if m in self.carry and self.carry[m]["how"] == "fixed" else m
        return {m for m in self.w.seen if root(m) == root(n)}

    def flat(self, n):
        p = self.w.seen[n]
        return "line" not in p and "box" not in p

    def build(self):
        self.aligned()
        self.places()
        for n in self.order:
            self.shape(n)
        self.lips()
        self.necks()
        for n in self.order:
            self.joint(n)
        self.axles()
        self.loops()
        self.held_from_turning()
        self.drives()
        self.reach()
        self.cycle()

    # --- depth -----------------------------------------------------------------
    def places(self):
        """Middle and half depth of every part. Round things and blocks stand in the plane of what carries them; flat things lie on what they cover."""
        w = self.w
        for n in self.order:
            p = w.seen[n]
            self.half[n] = self.depth(n) / 2
        self.hinges = {}
        for n, q in self.carry.items():
            if q["how"] == "swings" and not self.way(n)[2]:
                a, b = w.many(q.get("line") or w.seen[n]["line"])
                for m in self.firm(n) | self.firm(q["on"]):
                    if self.on_axis(m, a, b):
                        self.hinges[m] = n
        for n in sorted(self.order, key=lambda n: (w.seen[n]["layer"], self.rank[n])):
            self.place(n)
        for m, n in self.hinges.items():
            self.mid[m] = self.axis_depth(n)

    def place(self, n):
        if n in self.mid:
            return
        w, on = self.w, self.on(n)
        if on != "ground":
            self.place(on)
        on = self.base(n)
        self.mid[n] = self.mid.get(on, 0.)
        if not self.flat(n):
            behind = lambda m: float(np.mean(w.ends(w.seen[m]))) * w.k
            if "box" in w.seen[n] and on != "ground" and "box" in w.seen[on] and w.ends(w.seen[on]):
                # Everything that stands on this block shares one depth: the mean of the measured middles in it.
                own = [behind(m) for m in w.seen if self.below(m, n) and "box" in w.seen[m] and w.ends(w.seen[m])]
                if own:
                    self.mid[n] -= float(np.mean(own)) - behind(on)
            return
        axis = self.turning(n)
        if axis is not None:
            # What turns with a shaft in the picture and lies across its axis sits on that axis, not in front of it.
            a, b = axis
            way = (b - a) / np.linalg.norm(b - a)
            own = self.face(n)
            line = w.flat(w.strip(a - way * 2 * w.high, b + way * 2 * w.high, 2 * self.g))
            if not (own ^ line).is_empty():
                return
        own, front = self.face(n), None
        seat = self.seat(n)
        for m in self.w.seen:
            if seat is not None and (m == on or m in self.hinges):
                continue
            if m == n or m not in self.mid or w.seen[m]["layer"] >= w.seen[n]["layer"]:
                continue
            both = own ^ self.face(m)
            if both.area() > (.01 if m == on else .05) * min(own.area(), self.face(m).area()):
                gap = 0. if m in self.firm(n) else self.g
                top = self.mid[m] + self.bulge(m, both) + gap
                front = top if front is None else max(front, top)
        if front is not None:
            self.mid[n] = front + self.half[n]
        elif seat is not None or on in self.half and self.flat(on) and self.carry[n]["how"] != "fixed":
            # In an opening, or side by side in one plane: both front faces are level.
            self.mid[n] = self.mid[on] + self.half[on] - self.half[n]
        if on != "ground" and self.carry[n]["how"] == "fixed" and seat is None and "row" not in w.seen[n]:
            # Where the depth of both was measured with enough trust, that says more than what covers what.
            base = next((m for m in w.seen if m not in self.carry), on)
            deep = [w.seen[m].get("depth", {}) for m in (n, base)]
            if all(d.get("trust", 0) >= .9 and "front" in d and "rear" in d for d in deep) and self.half[n] * 2 < 1.5 * abs(deep[0]["rear"] - deep[0]["front"]) * w.k < 6 * self.half[n]:
                self.mid[n] = self.mid[base] - float(np.mean([deep[0]["front"], deep[0]["rear"]]) - np.mean([deep[1]["front"], deep[1]["rear"]])) * w.k

    def base(self, n):
        """What carries n, looking through the barrels of a hinge."""
        on = self.on(n)
        while on in self.hinges:
            on = self.on(on)
        return on

    def seat(self, n):
        """The opening of its carrier in which most of a flat part lies, or None. What reaches out over the edge, such as hinge arms, does not lift it out."""
        w, on = self.w, self.base(n)
        if on == "ground" or not (self.flat(n) and self.flat(on)) or "row" in w.seen[n]:
            return None
        own, face = self.face(n), self.face(on)
        inside = w.flat(w.outer(face)) - face
        if w.seen[on].get("bore") and "circle" in w.seen[on]:
            # A ring that is notched for the arms has no closed hole any more; its bore says where it was.
            c = w.seen[on]["circle"]
            inside += simple.kernel().CrossSection.circle(w.seen[on]["bore"] * w.k, 96).translate(w.at(c).tolist()) - face
        for h in w.seen[on].get("openings", []):
            inside += w.flat(w.many(h)) - face
        return inside if (own ^ inside).area() > .6 * own.area() else None

    def turning(self, n):
        """The axis in the picture about which the group of n turns, if there is one."""
        root = n
        while self.carry.get(root, {}).get("how") == "fixed":
            root = self.on(root)
        q = self.carry.get(root, {})
        return self.w.many(q.get("line") or self.w.seen[root]["line"]) if q.get("how") in ("turns", "screws") and not self.way(root)[2] else None

    def aligned(self):
        """Round parts of one turning group share one axis: small offsets between them come from the picture."""
        w = self.w
        for n in self.order:
            axis, p = self.turning(n), w.seen[n]
            if axis is None or "line" not in p or p["kind"] == "chain":
                continue
            (a, b), ends = axis, w.many(p["line"])
            way, own = (b - a) / np.linalg.norm(b - a), (ends[1] - ends[0]) / np.linalg.norm(ends[1] - ends[0])
            side = np.array([-way[1], way[0]])
            off = (ends - a) @ side
            if abs(way @ own) > .98 and np.abs(off).max() < .5 * self.radius(p):
                ends = ends - off[:, None] * side
                w.seen[n] = dict(p, line=[[float(e[0] / w.k + w.origin[0]), float(w.origin[1] - e[1] / w.k)] for e in ends])

    def on_axis(self, m, a, b):
        """Is this a round piece on the line from a to b?"""
        p = self.w.seen[m]
        if "line" not in p or p["kind"] == "chain":
            return False
        way = (b - a) / np.linalg.norm(b - a)
        return bool(np.abs((self.w.many(p["line"]) - a) @ [-way[1], way[0]]).max() < .5 * self.radius(p))

    def axis_depth(self, n):
        """Middle of a joint in depth. The pin of a hinge between flat things lies in their front face, or the near edge would strike when it opens to the viewer."""
        on = self.on(n)
        flat = [m for m in self.firm(on) if self.flat(m) and m not in self.hinges and "row" not in self.w.seen[m] and abs(self.mid[m] - self.mid.get(on, 0.)) < self.g]
        if self.carry[n]["how"] != "swings" or self.way(n)[2] or not flat:
            return self.mid[n]
        return max(self.mid[m] + self.half[m] for m in flat)

    def bulge(self, m, section):
        """How far a part stands out to the front under a flat shape: a round part only as far as it is thick there."""
        p = self.w.seen[m]
        if len(p.get("profile", [])) < 2:
            return self.half[m]
        a, b = self.w.many(p["line"])
        s = (np.concatenate(self.w.rings(section)) - a) @ ((b - a) / np.linalg.norm(b - a)) / self.w.k
        rows = np.array(sorted(p["profile"], key=lambda q: q[0]), float)
        inside = rows[(rows[:, 0] >= s.min()) & (rows[:, 0] <= s.max()), 1]
        return float(max([*np.interp([s.min(), s.max()], *rows.T), *inside])) * self.w.k

    def lips(self):
        """A gap that shows no light in the picture is closed from behind: the carrier gets a thin ledge there."""
        w, g, mf = self.w, self.g, simple.kernel()
        for n, q in list(self.carry.items()):
            on = self.base(n)
            if on == "ground" or q["how"] not in ("swings", "turns", "slides") and on == q["on"] or not (self.flat(n) and self.flat(on)) or abs(self.mid[n] - self.mid[on]) > g:
                continue
            both = self.face(n) + self.face(on)
            for m, k in self.hinges.items():
                # The barrel of its hinge closes the gap on its side.
                if n in self.firm(k):
                    both += w.area(m)
            wide = .02 * w.high
            gap = (both.offset(wide, mf.JoinType.Round).offset(-wide, mf.JoinType.Round) - both).offset(-.1 * g).offset(.1 * g)
            low, high = self.mid[on] - self.half[on], self.mid[n] - self.half[n] - g
            for piece in gap.decompose():
                spot = max(self.w.rings(piece), key=len)
                if piece.area() < 4 * g * g or self.light(spot):
                    continue
                if high - low < g:
                    # No room behind: the ledge is let into the rear edge of what lies in the opening.
                    high = low + .4 * self.half[on]
                    self.room(n, on)
                    self.near.add((on, n))
                ledge = piece.offset(3 * g, mf.JoinType.Round)
                rings = [r.round(4).tolist() for r in w.rings(ledge)]
                w.parts[on]["solids"].append(dict(type="extrude", outline=rings[0], holes=rings[1:], z=[low, high]))

    def light(self, ring):
        """Does the ground show through here? Told by the mask of the whole; without a mask a gap is taken as dark."""
        from PIL import Image
        w = self.w
        lead = next(q for q in w.r["pictures"].values() if q["view"] == "front")
        if "mask" not in lead or not (w.folder / lead["mask"]).is_file():
            return False
        if not hasattr(self, "_mask"):
            mask = np.array(Image.open(w.folder / lead["mask"]).convert("RGBA"))
            self._mask = (mask[..., 3] if mask[..., 3].min() < 250 else mask[..., 0]) > 127
        px = np.round(np.asarray(ring) / w.k * [1, -1] + w.origin).astype(int)
        px = px[(px >= 0).all(1) & (px < self._mask.shape[::-1]).all(1)]
        return bool(len(px)) and self._mask[px[:, 1], px[:, 0]].mean() < .5

    def face(self, n):
        """What a part covers in the front view, openings left open."""
        return self.face_of(self.w.seen[n])

    def face_of(self, p):
        w = self.w
        if "box" in p:
            return w.flat(self.corners(p))
        out = w.area(p["id"])
        if "circle" in p and p.get("bore"):
            out -= simple.kernel().CrossSection.circle(p["bore"] * w.k, 96).translate(w.at(p["circle"]).tolist())
        for h in p.get("openings", []):
            out -= w.flat(w.many(h))
        return out

    def corners(self, p):
        u0, v0, u1, v1 = p["box"]
        return self.w.many([[u0, v1], [u1, v1], [u1, v0], [u0, v0]])

    def depth(self, n):
        w, p = self.w, self.w.seen[n]
        if p["kind"] == "wire":
            return p["wire"] * w.k
        if "line" in p:
            # Turned round its line, so as deep as it is wide, whatever a generated solid says.
            return 2 * self.radius(p)
        if w.ends(p):
            return w.thick(n)
        if len(w.sections(n, 0)):
            return float(np.median([s["depth"] for s in w.sections(n, 0)]))
        if "box" in p:
            wide, high = np.ptp(self.corners(p), axis=0)
            if self.on(n) == "ground":
                return SHARE["deep"] * wide
            # A block holds the round parts that run through it or stand on it.
            thick = [2 * self.radius(q) for m, q in w.seen.items() if "line" in q and (self.on(m) == n or self.on(n) == m) and q["kind"] != "chain"]
            return max([min(wide, high), *(1.4 * t for t in thick)])
        hung = [q["width"] * w.k for m, q in w.seen.items() if q["kind"] == "chain" and self.on(m) == n]
        if hung and "circle" in p and p.get("bore"):
            # The ring of a chain has to fit inside its links.
            return .3 * min(hung)
        if "circle" in p and p["kind"] in ("wheel", "gear", "pinion"):
            return p.get("rim", .3 * p["circle"][2]) * w.k
        return max(SHARE["plate"] * float(np.ptp(w._cover(p), axis=0).min()), 4 * self.g)

    def radius(self, p):
        return max([q[1] for q in p.get("profile", [])] or [p.get("width", 2) / 2]) * self.w.k

    # --- shapes ----------------------------------------------------------------
    def shape(self, n):
        w, p, z, h = self.w, self.w.seen[n], self.mid[n], self.half[n]
        pivot = self.pivot(n)
        if p["kind"] == "chain" and "line" in p:
            solids = self.links(n, p, z) + self.strap(n, z)
        elif n in self.shackles or p["kind"] == "wire":
            solids = self.loop(n, p) if n in self.shackles else [dict(type="wire", radius=p["wire"] * w.k / 2, path=self.bent(n).round(4).tolist(), closed=bool(p.get("closed")))]
            deep = np.array(solids[0]["path"])[:, 2]
            z, h = float(deep.mean()), float(np.ptp(deep)) / 2 + solids[0]["radius"]
            self.mid[n], self.half[n] = z, h
        elif "line" in p:
            solids = self.round(n, z)
        elif "circle" in p and p.get("spokes"):
            w.hand_wheel(n, p, w.at(p["circle"]), [z - h, z + h], .3 * h)
            solids = [s for s in w.parts.pop(n)["solids"] if not s.get("cut")]
        elif "row" in p:
            solids = self.row(p, z, h)
        else:
            rings = [r.round(4).tolist() for r in w.rings(self.face(n).simplify(.0005 * w.high))]
            seat, arms, wide, low = self.seat(n), [], .02 * w.high, z - h
            own = self.face(n)
            if seat is not None and self.carry[n]["how"] != "slides":
                # What lies over the edge of the opening is a strap in the front, let into the carrier.
                over = (own - seat).offset(-self.g).offset(self.g)
                arms = [s for s in over.decompose() if not s.offset(-wide / 2).is_empty()]
                if arms:
                    own = own ^ seat
                    barrel = [self.radius(w.seen[m]) for m, k in self.hinges.items() if n in self.firm(k)]
                    low = z + h - min([*barrel, h])
            whole = sorted(own.decompose(), key=lambda s: -s.area())
            solids = []
            for arm in arms:
                # Reaches into the leaf as deep as it is thick.
                ring = max(w.rings(arm.offset(wide, simple.kernel().JoinType.Round) ^ self.face(n)), key=len)
                solids.append(w.plate(ring, [low, z + h]))
                notch = max(w.rings(arm.offset(self.g, simple.kernel().JoinType.Round)), key=len)
                for o in self.firm(self.base(n)):
                    if self.flat(o) and o in w.parts and "row" not in w.seen[o]:
                        w.cut(o, w.plate(notch, [low - self.g, z + 2 * h]))
            for piece in whole:
                rings = [r.round(4).tolist() for r in w.rings(piece.simplify(.0005 * w.high))]
                if rings:
                    solids.append(dict(type="extrude", outline=rings[0], holes=rings[1:], z=[z - h, z + h], round=self.edge(piece, h)))
        cuts, guessed = self.recesses(p, z)
        if "line" not in p:
            solids += self.strap(n, z)
        w.add(n, p["kind"], [z - h, z + h], solids + cuts, pivot=pivot, why=guessed)

    def recesses(self, p, z):
        """Slots and bores in the upper face, seen from above: cut straight down from the face at their place."""
        w, cuts, guessed = self.w, [], None
        for hole in p.get("top_openings", []):
            ring = np.array(hole["outline"], float)
            ring = np.c_[(ring[:, 0] - w.origin[0]) * w.k, ring[:, 1] * w.k]
            (x0, d0), (x1, d1) = ring.min(0), ring.max(0)
            here = self.face_of(p) ^ simple.kernel().CrossSection.square([x1 - x0, 6 * w.high]).translate([x0, -3 * w.high])
            if here.is_empty():
                raise ValueError(f"{p['id']}: a top opening from u {hole['outline'][0][0]} on lies beside the part. Its outline is [u, depth_px], u counted as in the front picture")
            _, low, _, top = here.bounds()
            down = hole["down"] * w.k if "down" in hole else min(x1 - x0, d1 - d0, .8 * (top - low))
            if "down" not in hole:
                guessed = f"no picture shows how deep the openings in the upper face of {p['id']} go; taken as deep as they are narrow"
            after = np.roll(ring, -1, 0)
            area = (ring[:, 0] * after[:, 1] - ring[:, 1] * after[:, 0]).sum()
            cuts.append(dict(type="extrude", outline=(ring if area > 0 else ring[::-1]).round(4).tolist(), at=[0., float(top - down), float(z)], axis=[0, 1, 0], x=[1, 0, 0],
                             z=[0, float(down + w.high)], cut=True))
        return cuts, guessed

    def edge(self, piece, h):
        x0, y0, x1, y1 = piece.bounds()
        return float(min(SHARE["edge"] * min(2 * h, x1 - x0, y1 - y0), .01 * self.w.high))

    def row(self, p, z, h):
        w, r = self.w, self.w.seen and p["circle"][2] * self.w.k
        spots = [[*c.tolist(), z - h] for c in w.many(p["row"])]
        if p["kind"] in ("bolt", "nut"):
            return [dict(type="hex", across=r * 3 ** .5, z=[0, 2 * h], places=spots), dict(type="cylinder", radius=.6 * r, z=[0, 2.3 * h], places=spots)]
        return [dict(type="lathe", profile=[[0, 0], *[[round(r * np.cos(t), 4), round(2 * h * np.sin(t), 4)] for t in np.linspace(0, np.pi / 2, 8)]], places=spots)]

    def round(self, n, z):
        w, p = self.w, self.w.seen[n]
        a, b = w.many(p["line"])
        long, own = float(np.linalg.norm(b - a)), self.radius(p)
        spec = dict(at=[*a.tolist(), z], axis=[*((b - a) / long).tolist(), 0.])
        if self.carry.get(n, {}).get("how") == "screws":
            pitch = self.pitch(n)
            return [dict(type="thread", radius=own, pitch=pitch, starts=1, depth=min(.45 * pitch, .15 * own), z=[0, long], **spec)]
        rows = sorted(p.get("profile", []), key=lambda q: q[0])
        if len(rows) > 1:
            error = outline.profile_error(rows)
            if p.get("inner_profile"):
                # The outside may not wander through the wall.
                a, b = np.array(rows[:-1], float), np.diff(np.array(rows, float), axis=0)
                for q in np.array(p["inner_profile"], float):
                    t = np.clip(((q - a) * b).sum(1) / np.maximum((b * b).sum(1), 1e-12), 0, 1)
                    error = min(error, .2 * np.linalg.norm(a + t[:, None] * b - q, axis=1).min())
            rows = outline.fit(rows, max(error, .05), closed=False) * w.k
        else:
            rows = None
        if rows is None:
            e = min(.04 * own, long / 5)
            rows = np.array([[0, own - e], [e, own], [long - e, own], [long, own - e]])
        outer = [[max(r, .02), s] for s, r in rows]
        if p.get("inner_profile"):
            # An open vessel: down the outside, back up the inside, closed at its floor.
            inner = [[max(r, 0.), s] for s, r in np.array(sorted(p["inner_profile"], key=lambda q: q[0])) * w.k]
            if inner[0][1] - rows[0, 0] <= rows[-1, 0] - inner[-1][1]:
                ring = [[0, inner[-1][1]], *inner[::-1], *outer, [0, rows[-1, 0]]]
            else:
                ring = [[0, rows[0, 0]], *outer, *inner[::-1], [0, inner[0][1]]]
        else:
            ring = [[0, rows[0, 0]], *outer, [0, rows[-1, 0]]]
        return [dict(type="lathe", profile=np.round(ring, 4).tolist(), **spec)]

    def wire(self, p):
        """Radius of the wire of a chain: as measured, but thin enough for two neighbours to pass through a link."""
        wide = p["width"] * self.w.k
        return min(p["wire"] * self.w.k / 2, .23 * wide) if p.get("wire") else .16 * wide

    def eye(self, n):
        """The ring that a chain is fixed on: its middle and the radius of its hole."""
        on = self.w.seen.get(self.on(n), {})
        return (self.w.at(on["circle"]), on["bore"] * self.w.k) if "circle" in on and on.get("bore") and self.carry[n]["how"] == "fixed" else None

    def bent(self, n):
        """A bent wire in three dimensions: smooth along its measured middle line, each open end on what `ends` names. On an open vessel that is its rim."""
        w, p = self.w, self.w.seen[n]
        if n in self.wires:
            return self.wires[n]
        closed, radius = bool(p.get("closed")), p["wire"] * w.k / 2
        flat = outline.fit(p["path"], .3 * p["wire"], closed=closed)
        if closed:
            flat = np.r_[flat, flat[:1]]
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(flat, axis=0), axis=1))]
        at = np.linspace(0, s[-1], max(12, int(s[-1] / (.4 * p["wire"]))))
        # Corners between two pieces become bends that a wire can take.
        flat = w.many(np.stack([np.interp(at, s, flat[:, k]) for k in (0, 1)], 1))
        for _ in range(4):
            if closed:
                flat = np.r_[flat[-2:-1], flat, flat[1:2]]
            flat = np.r_[flat[:1], (flat[:-2] + 2 * flat[1:-1] + flat[2:]) / 4, flat[-1:]]
            if closed:
                flat = flat[1:-1]
        path = np.c_[flat, np.full(len(flat), self.mid.get(self.on(n), 0.))]
        if not closed and p.get("ends"):
            share = np.linspace(0, 1, len(path))[:, None]
            shift = []
            for end, m in zip((path[0], path[-1]), p["ends"]):
                spot = self.on_rim(m, end[:2], self.turn_of(self.on(n))) if w.seen[m].get("inner_profile") else np.array([*end[:2], self.mid.get(m, end[2])])
                shift.append(spot - end)
            path = path + (1 - share) * shift[0] + share * shift[1]
        self.wires[n] = path[:-1] if closed else path
        return self.wires[n]

    def turn_of(self, n):
        """Chains that hold the same vessel take turns in front and behind: 1 or -1."""
        w = self.w
        held = lambda c: {m for q in w.seen.values() if q["kind"] == "wire" and self.on(q["id"]) == c for m in q.get("ends", [])}
        same = [c for c in self.order if w.seen[c]["kind"] == "chain" and held(c) & held(n)]
        return 1 if n not in same or same.index(n) % 2 == 0 else -1

    def on_rim(self, m, spot, sign):
        """The point on the rim of an open vessel as far to the side as `spot` lies in the picture."""
        w, p = self.w, self.w.seen[m]
        a, b = w.many(p["line"])
        way = (b - a) / np.linalg.norm(b - a)
        side = np.array([-way[1], way[0]])
        outer, inner = (np.array(sorted(p[key])) * w.k for key in ("profile", "inner_profile"))
        level, wall = (outer[0, 0], (outer[0, 1] + inner[0, 1]) / 2) if inner[0, 0] - outer[0, 0] <= outer[-1, 0] - inner[-1, 0] else (outer[-1, 0], (outer[-1, 1] + inner[-1, 1]) / 2)
        across = float(np.clip((spot - a) @ side, -wall, wall))
        return np.array([*(a + way * level + side * across), sign * np.sqrt(wall ** 2 - across ** 2)])

    def rim(self, n, end):
        """A chain that ends at an open vessel is held by its rim. The picture shows only how far to the side; the depth follows from the round. Chains take turns in front and behind."""
        w = self.w
        for m, p in w.seen.items():
            if not p.get("inner_profile"):
                continue
            a, b = w.many(p["line"])
            long = np.linalg.norm(b - a)
            way = (b - a) / long
            side = np.array([-way[1], way[0]])
            outer, inner = (np.array(sorted(p[key])) * w.k for key in ("profile", "inner_profile"))
            at_start = inner[0, 0] - outer[0, 0] <= outer[-1, 0] - inner[-1, 0]
            level, wall = (outer[0, 0], (outer[0, 1] + inner[0, 1]) / 2) if at_start else (outer[-1, 0], (outer[-1, 1] + inner[-1, 1]) / 2)
            across, along = (end - a) @ side, (end - a) @ way
            if abs(across) < 1.1 * wall and abs(along - level) < .25 * wall:
                near = lambda e: abs((e - a) @ side) < 1.1 * wall and abs((e - a) @ way - level) < .25 * wall
                same = [k for k in self.order if w.seen[k]["kind"] == "chain" and any(near(e) for e in w.many(w.seen[k]["line"]))]
                sign = 1 if n not in same or same.index(n) % 2 == 0 else -1
                return np.array([*(a + way * level + side * across), sign * np.sqrt(max(wall ** 2 - across ** 2, 0.))])
        return None

    def shackle(self, n, end):
        """The ring fixed on a chain at this end, by which the chain holds the rim of a vessel: its name and where its middle lies."""
        w, wide = self.w, self.w.seen[n]["width"] * self.w.k
        for m, p in w.seen.items():
            if p["kind"] == "wire" and self.on(m) == n and self.carry[m]["how"] == "fixed":
                far = np.linalg.norm(w.many(p["path"]) - end, axis=1)
                if far.min() < wide:
                    path = self.bent(m)
                    return m, path[int(np.linalg.norm(path[:, :2] - end, axis=1).argmin())]
            if "circle" not in p or not p.get("bore") or self.on(m) != n or self.carry[m]["how"] != "fixed":
                continue
            c = w.at(p["circle"])
            if np.linalg.norm(c - end) < p["circle"][2] * w.k + wide:
                spot = self.rim(n, c)
                if spot is not None:
                    return m, spot
        return None

    def loop(self, n, p):
        """A shackle: a round ring that stands upright across the rim, so that the rim runs through it."""
        w, c = self.w, self.shackles[n]
        r, bore = p["circle"][2] * w.k, p["bore"] * w.k
        vessel = min((q for q in w.seen.values() if q.get("inner_profile")), key=lambda q: min(np.linalg.norm(e - c[:2]) for e in np.linspace(*w.many(q["line"]), 9)))
        out = np.array([c[0] - np.mean(w.many(vessel["line"]), axis=0)[0], 0., c[2]])
        out /= max(np.linalg.norm(out), 1e-9)
        t = np.linspace(0, 2 * np.pi, 40, endpoint=False)[:, None]
        return [dict(type="wire", radius=(r - bore) / 2, path=(c + (r + bore) / 2 * (np.cos(t) * out + np.sin(t) * np.array([0, 1., 0]))).round(4).tolist())]

    def links(self, n, p, z):
        """A chain: equal links in a line, each a quarter turn from the last. The one at a ring stands across it and reaches through."""
        w, first, eye = self.w, 0, self.eye(n)
        a, b = w.many(p["line"])
        wide = p["width"] * w.k
        wire = self.wire(p)
        at_start = True
        if eye is not None:
            c, bore = eye
            into = lambda end: c + (end - c) / max(np.linalg.norm(end - c), 1e-9) * max(bore - wire, 0.)
            at_start = bool(np.linalg.norm(a - c) < np.linalg.norm(b - c))
            a, b = (into(a), b) if at_start else (a, into(b))
        held = [self.shackle(n, e) for e in (a, b)]
        rims = [None if s else self.rim(n, e) for e, s in zip((a, b), held)]
        a, b = (np.array([*e, z]) if r is None else r + [0, 0, z] for e, r in zip((a, b), rims))
        for k, s in enumerate(held):
            if s:
                m, spot = s
                other = b if k == 0 else a
                if w.seen[m]["kind"] == "wire":
                    # The last link reaches round the bend: its own wire lies on the inner side.
                    c = spot + (spot - other) / np.linalg.norm(other - spot) * (w.seen[m]["wire"] * w.k / 2 + wire)
                else:
                    self.shackles[m] = c = spot + [0, 0, z]
                    c = c + (other - c) / np.linalg.norm(other - c) * max(w.seen[m]["bore"] * w.k - wire, 0.)
                a, b = (c, b) if k == 0 else (a, c)
        long = float(np.linalg.norm(b - a))
        way = (b - a) / long
        count = int(p.get("links") or max(1, round(long / (1.1 * wide))))
        step = long / count
        if eye is not None:
            first = 1 if at_start else count % 2
        elif any(held):
            first = 1 if held[0] else count % 2
        # Both end links stand across their rings. Where the count does not allow that, the chain is twisted a quarter turn along its way.
        twist = np.pi / 2 if (eye is not None and any(held) or all(held)) and count % 2 == 0 and count > 1 else 0.
        flat = np.array([-way[1], way[0], 0.]) / np.linalg.norm(way[:2])
        # Neighbours reach through one another by two wires.
        half, bend = step / 2 + wire * 1.05, wide / 2 - wire
        half = max(half, bend + wire)
        out, sides = [], 40
        for i in range(count):
            centre = a + way * step * (i + .5)
            turn = (i + first) % 2 * np.pi / 2 + twist * (i if first else count - 1 - i) / max(count - 1, 1)
            across = np.cos(turn) * flat + np.sin(turn) * np.cross(way, flat)
            t = np.linspace(0, 2 * np.pi, sides, endpoint=False)
            loop = np.stack([np.sign(np.cos(t)) * (half - wire - bend) + bend * np.cos(t), bend * np.sin(t)], 1)
            out.append(dict(type="wire", radius=wire, path=(centre + loop[:, :1] * way + loop[:, 1:] * across).round(4).tolist()))
        return out

    def strap(self, n, z):
        """What hangs reaches its pivot: a flat strap from there into the first link."""
        w, q, p = self.w, self.carry.get(n, {}), self.w.seen[n]
        if q.get("how") != "hangs":
            return []
        c = w.at(q["at"])
        if "line" in p:
            ends, wide = w.many(p["line"]), p["width"] * w.k
        elif (self.face(n) ^ self.dot(c)).is_empty():
            ends = np.concatenate([np.linspace(a, b, 9) for r in w.rings(self.face(n)) for a, b in zip(r, np.roll(r, -1, 0))])
            wide = .35 * float(np.ptp(w._cover(p), axis=0).min())
        else:
            return []
        end = min(ends, key=lambda e: np.linalg.norm(e - c))
        far = np.linalg.norm(end - c)
        if far < self.g:
            return []
        half, wire = .4 * wide, self.wire(p) if p["kind"] == "chain" else .16 * wide
        if "line" not in p:
            wire = min(wire, self.half[n] / 1.2)
        ring = w.strip(c, end + (end - c) / far * 1.5 * wire, 2 * half)
        w.notes.append(f"{n}: a strap joins it to its pivot")
        return [w.plate(ring, [z - 1.2 * wire, z + 1.2 * wire]), w.drum(c, half, [z - 1.2 * wire, z + 1.2 * wire])]

    def necks(self):
        """A part drawn beside what holds it, with a small gap between, gets a neck that joins both."""
        w, g = self.w, self.g
        points = lambda m: np.concatenate([np.linspace(a, b, 2 + int(np.linalg.norm(b - a) / (.008 * w.high)))[:-1] for r in w.rings(self.face(m)) for a, b in zip(r, np.roll(r, -1, 0))])
        for n, q in self.carry.items():
            if q["how"] != "fixed" or w.seen[n]["kind"] in ("chain", "wire") or "row" in w.seen[n]:
                continue
            near = [m for m in sorted(self.firm(n) - {n}) if w.seen[m]["kind"] not in ("chain", "wire") and "row" not in w.seen[m]]
            if any(not (self.face(n) ^ self.face(m)).is_empty() for m in near):
                continue
            if near:
                self.neck(n, near, points)

    def neck(self, n, near, points):
        w, g, own = self.w, self.g, points(n)
        gaps = {m: np.linalg.norm(own[:, None] - points(m)[None], axis=2) for m in near}
        least = min(far.min() for far in gaps.values())
        # Two columns under one beam get a neck each.
        for on, far in gaps.items():
            if far.min() > least + .01 * w.high:
                continue
            other = points(on)
            i, k = np.unravel_index(far.argmin(), far.shape)
            for axis in (0, 1):
                # Straight across the gap when both stand opposite one another; two corners would give a slanting neck.
                low, high = max(own[:, axis].min(), other[:, axis].min()), min(own[:, axis].max(), other[:, axis].max())
                if high - low > .3 * min(np.ptp(own[:, axis]), np.ptp(other[:, axis])) and abs(own[i] - other[k])[1 - axis] > .5 * far[i, k]:
                    at = (low + high) / 2
                    a = own[np.abs(own[:, axis] - at) < .5 * (high - low)]
                    b = other[np.abs(other[:, axis] - at) < .5 * (high - low)]
                    if len(a) and len(b):
                        up = np.sign(b[:, 1 - axis].mean() - a[:, 1 - axis].mean())
                        first, last = np.zeros(2), np.zeros(2)
                        first[axis] = last[axis] = at
                        first[1 - axis], last[1 - axis] = (up * a[:, 1 - axis]).max() * up, (up * b[:, 1 - axis]).min() * up
                        own[i], other[k] = first, last
                        far[i, k] = np.linalg.norm(first - last)
            low, high = max(self.mid[n] - self.half[n], self.mid[on] - self.half[on]), min(self.mid[n] + self.half[n], self.mid[on] + self.half[on])
            if far[i, k] < 1e-6 or far[i, k] > .03 * w.high or high - low < g:
                continue
            way = (other[k] - own[i]) / far[i, k]
            side = np.array([-way[1], way[0]])
            feet = [own[(own - own[i]) @ way > -.02 * w.high] @ side, other[(other - other[k]) @ way < .02 * w.high] @ side]
            left, right = max(f.min() for f in feet), min(f.max() for f in feet)
            if right - left < g:
                continue
            middle = own[i] + side * ((left + right) / 2 - own[i] @ side)
            ring = w.strip(middle - way * .02 * w.high, middle + way * (far[i, k] + .02 * w.high), max(.6 * (right - left), 4 * g))
            # Narrower than both all round, so that it stays inside a round one.
            w.parts[n]["solids"].append(w.plate(ring, [.8 * low + .2 * high, .2 * low + .8 * high]))
            w.parts[n]["why"] = f"{n} is drawn {far[i, k]:.1f} mm beside {on}, which holds it; a neck joins them"

    def pitch(self, n):
        p = self.w.seen[n]
        a, b = self.w.many(p["line"])
        return float(np.linalg.norm(b - a)) / p["turns"] if p.get("turns") else SHARE["pitch"] * 2 * self.radius(p)

    # --- joints ----------------------------------------------------------------
    def pivot(self, n):
        w, q, p = self.w, self.carry.get(n, {}), self.w.seen[n]
        if "at" in q:
            return w.at(q["at"])
        if "line" in q or "line" in p:
            return w.many(q.get("line") or p["line"])[0]
        return w.at(p["circle"][:2]) if "circle" in p else np.zeros(2)

    def way(self, n):
        """Direction of the axis in front coordinates: at the viewer, or along a line of the picture."""
        q, p = self.carry[n], self.w.seen[n]
        if "at" in q or q["how"] == "hangs" or "line" not in q and "line" not in p:
            return np.array([0, 0, 1.])
        a, b = self.w.many(q.get("line") or p["line"])
        return np.array([*(b - a) / np.linalg.norm(b - a), 0.])

    def joint(self, n):
        w, q = self.w, self.carry.get(n)
        j = w.joints[n]
        j["parent"] = self.on(n)
        if q is None:
            return
        if q["how"] == "fixed":
            j.update(type="fixed", welded=True)
            return
        j.update(type={"slides": "slide", "screws": "screw"}.get(q["how"], "turn"), at=w.point(self.pivot(n), self.axis_depth(n)), axis=w.way(self.way(n)))
        if q["how"] == "screws":
            j["lead"] = self.pitch(n)
        if q["how"] == "hangs":
            j["upright"] = True

    def axles(self):
        """What turns needs something to turn on. Pictures seldom show it."""
        w, g = self.w, self.g
        for n, q in list(self.carry.items()):
            on = q["on"]
            if q["how"] in ("turns", "swings", "hangs") and self.way(n)[2]:
                c = self.pivot(n)
                # A still part right over the pivot is held from behind: its post is the shaft then.
                over = [m for m in self.firm(on) - {on} if self.flat(m) and self.mid[m] > self.mid[n] and not (self.face(m) ^ self.dot(c)).is_empty()]
                r = SHARE["shaft"] * min(self.width_at(n, c), self.width_at(on, c)) / 2 * 2 ** .5
                r = max(r, 2 * g)
                back = min(self.mid[on] + .2 * self.half[on], self.bracket(n, on, c, r))
                if over:
                    m = min(over, key=lambda m: self.mid[m])
                    w.parts[m]["solids"].append(w.drum(c, r, [min(back, self.mid[n] - self.half[n] - g), self.mid[m]]))
                    self.near.add((n, m))
                    self.room(n, m)
                    self.near.add((on, m))
                else:
                    ends = sorted([back, self.mid[n]])
                    w.parts[n]["solids"].append(w.drum(c, r, ends))
            if q["how"] in ("turns", "swings") and not self.way(n)[2]:
                self.barrel(n, on, q)
            if q["how"] == "screws":
                self.inner_thread(n, on)
            elif q["how"] != "fixed":
                self.room(on, n)

    def bracket(self, n, on, c, r):
        """A pivot beside its carrier: the carrier reaches there with a bracket behind the part that moves. Returns how far back the shaft has to go."""
        w, g = self.w, self.g
        firm = [m for m in self.firm(on) if self.w.seen[m]["kind"] != "chain"]
        if any(not (self.face(m) ^ self.dot(c)).is_empty() and self.mid[m] - self.half[m] < self.mid[n] for m in firm):
            return np.inf
        spots = {m: min((p for ring in w.rings(self.face(m)) for a, b in zip(ring, np.roll(ring, -1, 0)) for p in np.linspace(a, b, 9)), key=lambda p: np.linalg.norm(p - c)) for m in firm}
        m = min(firm, key=lambda m: (np.linalg.norm(spots[m] - c), m != on))
        way = spots[m] - c
        far = np.linalg.norm(way)
        way = way / far if far > 1e-6 else np.array([0, -1.])
        # Behind everything that moves with this part and covers the way.
        strip = w.flat(w.strip(c, c + way * (far + 2 * r + 4 * g), 3 * r))
        strip = strip + simple.kernel().CrossSection.circle(1.5 * r, 48).translate(c.tolist())
        top = min(self.mid[k] - self.half[k] for k in self.firm(n) if k == n or not (self.face(k) ^ strip).is_empty()) - g
        low = min(top - max(r, 4 * g), self.mid[m])
        for piece in strip.decompose():
            w.parts[m]["solids"].append(w.plate(w.rings(piece)[0], [low, top]))
        if top < self.mid[m] - self.half[m] + g:
            # The moving part is deeper than the carrier: the bracket reaches forward to it beside that part.
            wide = w.flat(w.strip(c, c + way * (far + 2 * self.radius(w.seen[m]) if "line" in w.seen[m] else far + 4 * r), 3 * r)) ^ self.face(m)
            for k in self.firm(n):
                wide -= self.face(k).offset(2 * g)
            for piece in wide.decompose():
                w.parts[m]["solids"].append(w.plate(w.rings(piece)[0], [low, self.mid[m]]))
            clear = next((d for d in np.arange(far, far + w.high, g) if all((self.face(k).offset(2 * g) ^ self.dot(c + way * d)).is_empty() for k in self.firm(n))), far)
            reach = w.flat(w.strip(c, c + way * (clear + 2 * r), 3 * r))
            for piece in reach.decompose():
                w.parts[m]["solids"].append(w.plate(w.rings(piece)[0], [low, top]))
        w.parts[m]["why"] = f"the pivot of {n} lies beside {m} in the picture; {m} reaches there with a bracket behind {n}"
        return (low + top) / 2

    def dot(self, c):
        return simple.kernel().CrossSection.circle(self.g, 12).translate(np.asarray(c).tolist())

    def width_at(self, n, c):
        """Smallest width of a part round a place, as far as the picture shows it."""
        face = self.w.area(n) if "box" not in self.w.seen[n] else self.face(n)
        r = self.g
        while r < self.w.high and (simple.kernel().CrossSection.circle(r, 24).translate(c.tolist()) - face).area() < .12 * np.pi * r * r:
            r *= 1.15
        return 2 * r

    def room(self, n, m):
        """Part n makes way for part m on all its ways."""
        spare = self.w.parts[n]["more"].setdefault("room", dict(parts=[], gap=self.g))
        if m not in spare["parts"]:
            spare["parts"].append(m)

    def barrel(self, n, on, q):
        """Round pieces of both sides on one axis: a hidden pin runs through them."""
        w, g = self.w, self.g
        a, b = w.many(q.get("line") or w.seen[n]["line"])
        way = (b - a) / np.linalg.norm(b - a)
        for m in self.firm(n) - {n}:
            if self.flat(m) and self.flat(on) and abs(self.mid[m] - self.mid[on]) < self.half[on]:
                # What stands in the carrier's own plane swings out of it as the hinged part itself does.
                # The leaf is fitted to the frame, not the frame to the leaf: its rear edge is shaved where it would strike.
                self.room(m, on)
                self.near.add((on, m))

        def pieces(names):
            return [(m, np.sort((w.many(w.seen[m]["line"]) - a) @ way)) for m in sorted(names) if self.on_axis(m, a, b)]
        mine, theirs, faces = pieces(self.firm(n)), pieces(self.firm(on)), True
        if len(mine) + len(theirs) == 1:
            mine, theirs = self.knuckles(n, on, a, way, *(mine + theirs)[0])
            faces = False
        if not mine or not theirs:
            return
        spans = np.concatenate([s for _, s in mine + theirs])
        r = SHARE["pin"] * min(self.radius(w.seen[m]) for m, _ in mine + theirs)
        low, high = spans.min() + .3 * r, spans.max() - .3 * r
        name = f"{n}_pin"
        z = self.mid[mine[0][0]]
        w.add(name, "shaft", [z - r, z + r], [w.bar_along(a + way * low, a + way * high, r, z)], material=mine[0][0], pivot=a,
              why=f"{n} and {on} meet in round pieces on one axis; a pin has to run through them")
        w.joints[name].update(parent=on, type="fixed", welded=True)
        self.arms(n, on, a, way, mine, theirs)
        for m in self.firm(n) | self.firm(on):
            still = m in self.firm(on)
            w.cut(m, w.bar_along(a + way * (low - g), a + way * (high + g), r + (.02 if still else g), z))
        for m in self.firm(n):
            for k, _ in theirs if self.flat(m) else ():
                # The leaf is notched where it comes round the pieces that stay.
                self.room(m, k)
                self.near.add((m, k))
        # The faces between two pieces need air.
        for m, (s0, s1) in mine:
            self.room(on, m)
            self.near.add((on, m))
            for s in (s0, s1) if faces else ():
                w.cut(m, w.bar_along(a + way * (s - g), a + way * (s + g), 1.2 * self.radius(w.seen[m]), z))

    def arms(self, n, on, a, way, mine, theirs):
        """Every piece of a hinge is held by an arm that reaches into the flat thing it belongs to."""
        w, g = self.w, self.g
        side = np.array([-way[1], way[0]])
        for pieces, root in ((mine, n), (theirs, on)):
            flat = [m for m in self.firm(root) if self.flat(m) and m not in self.hinges and "row" not in w.seen[m]]
            if not flat:
                continue
            m = max(flat, key=lambda m: self.face(m).area())
            # A strap in the front of the flat thing, half as thick as the barrel.
            face, front = self.face(m), self.mid[m] + self.half[m]
            for k, (s0, s1) in pieces:
                z = front - min(self.radius(w.seen[k]), 2 * self.half[m]), front
                own = self.parts_of(k, s0, s1, len(mine) == len(theirs) == 1, pieces is mine)
                for t0, t1 in own:
                    middle, wide = a + way * (t0 + t1) / 2, t1 - t0 - 2 * g
                    sign, reach = 1, None
                    for sign in (1, -1) if (np.mean(w.rings(face)[0], axis=0) - a) @ side > 0 else (-1, 1):
                        reach = next((d for d in np.arange(0, .5 * w.high, 2 * g)
                                      if (w.flat(w.strip(middle + sign * side * d, middle + sign * side * (d + 4 * g), wide)) ^ face).area() > .8 * wide * 4 * g), None)
                        if reach is not None:
                            break
                    if reach is None:
                        continue
                    ring = w.strip(middle, middle + sign * side * (reach + 6 * g), wide)
                    w.parts[m]["solids"].append(w.plate(ring if w.flat(ring).area() > 0 else ring[::-1], z))
                    if pieces is mine:
                        # The frame is notched for it.
                        wider = w.strip(middle - sign * side * g, middle + sign * side * (reach + 6 * g), wide + 2 * g)
                        for o in self.firm(on):
                            if self.flat(o):
                                w.cut(o, w.plate(wider if w.flat(wider).area() > 0 else wider[::-1], [z[0] - g, z[1] + self.radius(w.seen[k])]))
                        self.near.add((on, m))

    def parts_of(self, k, s0, s1, cut, swings):
        """The stretches that belong to one side: every second piece of the barrel swings, the first one stays."""
        if not cut or self.w.parts.get(f"{k}_still") is None and self.w.parts.get(f"{k}_moving") is None and not k.endswith(("_still", "_moving")):
            return [(s0, s1)]
        cuts = self.cuts[k.removesuffix("_still").removesuffix("_moving")]
        return [(cuts[i], cuts[i + 1]) for i in range(1 if swings else 0, len(cuts) - 1, 2)]

    def knuckles(self, n, on, a, way, m, span):
        """A hinge drawn as one barrel is cut at its measured seams, or in five equal pieces. The first stays, the next swings, and so on in turn."""
        w, z, half = self.w, self.mid[m], self.half[m]
        swings = m in self.firm(n)
        name = f"{m}_{'still' if swings else 'moving'}"
        w.add(name, "bearing", [z - half, z + half], [dict(s) for s in w.parts[m]["solids"]], material=m, pivot=w.parts[m]["pivot"],
              why=f"{m} is a hinge drawn in one piece; it can turn only when some of its pieces stay behind")
        w.joints[name].update(parent=on if swings else n, type="fixed", welded=True)
        w.seen[name], self.carry[name] = dict(w.seen[m], id=name), dict(part=name, how="fixed", on=on if swings else n)
        self.mid[name], self.half[name], self.rank[name] = z, half, self.rank[on if swings else n] + 1
        mover, holder = (m, name) if swings else (name, m)
        cuts = np.linspace(*span, 6)
        if w.seen[m].get("seams"):
            first, last = (w.many(w.seen[m]["line"]) - a) @ way
            cuts = np.sort([first + (last - first) * s for s in (0, *w.seen[m]["seams"], 1)])
        self.cuts[m] = cuts
        for k in range(len(cuts) - 1):
            w.cut(holder if k % 2 else mover, w.bar_along(a + way * (cuts[k] - self.g), a + way * (cuts[k + 1] + self.g), 1.5 * half, z))
        return [(mover, span)], [(holder, span)]

    def inner_thread(self, n, on):
        w = self.w
        spec = dict(w.parts[n]["solids"][0])
        reach = 3 * w.high
        turns = np.ceil(reach / spec["pitch"])
        ends = self.span(on, n)
        # Whole turns further out on both sides, so that both threads stay in step.
        spec.update(radius=spec["radius"] + .06 * spec["pitch"] + .03, z=[float(np.floor(ends[0] / spec["pitch"]) - 1) * spec["pitch"], float(np.ceil(ends[1] / spec["pitch"]) + 1) * spec["pitch"]], cut=True)
        w.parts[on]["solids"].append(spec)

    def span(self, m, n):
        """Where part m begins and ends along the line of part n, from the start of that line."""
        w = self.w
        a, b = w.many(w.seen[n]["line"])
        way = (b - a) / np.linalg.norm(b - a)
        pts = np.concatenate([r for r in w.rings(self.face(m))])
        s = (pts - a) @ way
        return float(s.min()), float(s.max())

    def loops(self):
        w = self.w
        for q in self.second:
            if q["how"] not in ("turns", "swings", "hangs") or "at" not in q:
                raise ValueError(f"{q['part']} {q['how']} on {q['on']} is its second relation. A second relation closes a loop and has to be turns with at, the pin that joins both")
            w.links.append(dict(type="pin", a=q["part"], b=q["on"], at=w.point(w.at(q["at"]), self.mid[q["part"]])))
            c, r = w.at(q["at"]), None
            r = max(SHARE["shaft"] * min(self.width_at(q["part"], c), self.width_at(q["on"], c)) / 2 * 2 ** .5, 2 * self.g)
            ends = sorted([self.mid[q["part"]], self.mid[q["on"]]])
            w.parts[q["part"]]["solids"].append(w.drum(c, r, ends))
            self.room(q["on"], q["part"])
        for q in self.rolls:
            a, b = q["part"], q["with"]
            for n in (a, b):
                if self.carry.get(n, {}).get("how") not in ("turns", "swings", "screws"):
                    raise ValueError(f"{a} rolls with {b}, but {n} does not turn on anything. Add a relation: {n} turns on the part that carries it")
            size = [w.seen[n].get("teeth") or (w.seen[n]["circle"][2] if "circle" in w.seen[n] else w.seen[n]["width"] / 2) for n in (a, b)]
            if all("circle" in w.seen[n] for n in (a, b)) and not q.get("same_way"):
                apart = np.linalg.norm(np.subtract(w.seen[a]["circle"][:2], w.seen[b]["circle"][:2]))
                reach = w.seen[a]["circle"][2] + w.seen[b]["circle"][2]
                if not .8 * reach < apart < 1.1 * reach:
                    raise ValueError(f"{a} rolls with {b}, but their middles lie {apart:.0f} pixels apart and their radii add up to {reach:.0f}: they do not touch. "
                                     "Say same_way true when a belt or a chain joins them, or take the relation away")
            w.links.append(dict(type="ratio", a=a, b=b, ratio=size[0] / size[1] * (1 if q.get("same_way") else -1)))

    # --- movement --------------------------------------------------------------
    def solids(self):
        """All parts as kernel solids in machine coordinates at rest."""
        if not hasattr(self, "_solids"):
            self._solids = {}
        for n, p in self.w.parts.items():
            if n not in self._solids or self._solids[n][0] != len(p["solids"]):
                row = dict(id=n, at=self.w.point(p["pivot"], 0), axis=[0, -1, 0], shape=dict(solids=[self.w.local(s, p["pivot"]) for s in p["solids"]]))
                self._solids[n] = len(p["solids"]), simple.body(*simple.build(row)).transform(model.frame(row)[:3])
        return {n: s for n, (_, s) in self._solids.items()}

    def held_from_turning(self):
        """What sits on a screw or shaft and would hit its surroundings when it turned does not turn: it only goes along."""
        w, solids = self.w, self.solids()
        for n in [m for m in self.order if self.carry.get(m, {}).get("how") == "screws"]:
            j = w.joints[n]
            firm = self.firm(n)
            for m in [m for m in self.order if self.on(m) == n and self.carry[m]["how"] == "fixed"]:
                with_it = [k for k in firm if self.below(k, m)]
                others = [k for k in solids if k not in firm and k in w.seen]
                hit = None
                for angle in range(10, 360, 10):
                    move = solve.motion(dict(j, type="turn"), [angle])
                    for k in with_it:
                        turned = solids[k].transform(move[:3])
                        hit = next((o for o in others if self.struck(turned, solids[o], solids[k] ^ solids[o], np.abs(j["axis"]))), None)
                        if hit:
                            break
                    if hit:
                        break
                if hit is None:
                    continue
                w.joints[m] = dict(part=m, type="slide", parent=self.on(n), axis=j["axis"], at=j["at"])
                w.links.append(dict(type="ratio", a=n, b=m, ratio=j["lead"] / 360))
                w.parts[m]["why"] = f"{m} cannot turn because {hit} stands beside it, so it only goes along with {n}, which turns in it"
                w.notes.append(f"{m} goes along with {n} but does not turn: {hit} is in its way")
                self.room(m, n)
                self.near.add((n, m))

    def below(self, k, m):
        while k != m and k in self.carry:
            k = self.on(k)
        return k == m

    def hands(self):
        return [n for n in self.order if self.carry.get(n, {}).get("by_hand")] or \
               [n for q in self.rolls if q.get("by_hand") for n in [q["part"]]]

    def drives(self):
        """by_hand on a fixed part means what it is fixed to. Then everything that can move has to be reached from there."""
        w, hands = self.w, []
        for n in self.hands():
            while self.carry.get(n, {}).get("how") == "fixed":
                n = self.on(n)
            if n not in self.carry:
                raise ValueError(f"by_hand is set on a part that is fixed to {n}, which stands on the ground. Set it on a part that turns, swings, slides or screws")
            if n not in hands:
                hands.append(n)
        self.driver = hands
        known, grown = set(hands), True
        loops = [k for k in w.links if k["type"] == "pin"]
        free = {n for n, j in w.joints.items() if j["type"] != "fixed" and not j.get("upright")}
        up = lambda n: ({n} if n in free else set()) | (up(w.joints[n]["parent"]) if n in w.joints and w.joints[n]["parent"] != "ground" else set())
        while grown:
            before = len(known)
            for k in w.links:
                if k["type"] == "ratio" and (k["a"] in known or k["b"] in known):
                    known |= {k["a"], k["b"]}
            # One pin takes two freedoms: a group of loops moves when it leaves nothing open.
            open_ = [(k, (up(k["a"]) ^ up(k["b"])) - known) for k in loops]
            groups = []
            for k, names in open_:
                if names:
                    near = [g for g in groups if g[1] & names]
                    groups = [g for g in groups if g not in near] + [(1 + sum(g[0] for g in near), names.union(*(g[1] for g in near)))]
            for count, names in groups:
                if len(names) <= 2 * count:
                    known |= names
            grown = len(known) > before
        lost = sorted(free - known)
        if lost:
            raise ValueError("; ".join(f"{n} {self.carry[n]['how'] if n in self.carry else 'moves'} on {w.joints[n]['parent']}, but nothing moves it. "
                                       f"Say by_hand true, or join it to a moving part with rolls or a second relation, or make it fixed" for n in lost))

    def machine(self, spans):
        """The joints alone, enough for the solver."""
        w = self.w
        parts = [dict(id=n, at=w.point(p["pivot"], 0), axis=[0, -1, 0]) for n, p in w.parts.items()]
        return dict(parts=parts, joints=[dict(j) for j in w.joints.values()], links=w.links, rods=[], locks=[],
                    controls=[dict(id=n, joint=n, range=list(spans.get(n, [0, 0]))) for n in self.driver])

    def reach(self):
        """How far each driven part goes: tried step by step until something that does not carry it is hit."""
        w, solids = self.w, self.solids()
        self.spans = {}
        joined = {frozenset(k) for k in self.near} | {frozenset((n, self.carry[n]["on"] if n in self.carry else j["parent"])) for n, j in w.joints.items()}
        joined |= {frozenset((k["a"], k["b"])) for k in w.links}
        names = list(solids)
        rest, touched = {}, set()
        for n in self.driver:
            low, high = self.wish(n)
            ends = []
            for end in (low, high):
                if not end:
                    ends.append(0.)
                    continue
                m = self.machine({})
                solver, last = solve.Machine(m), 0.
                grazed, before = set(), 0.
                for value in np.linspace(0, end, STEPS + 1)[1:]:
                    solver.pose({n: value})
                    at = solver.places()
                    if solver.pins and np.abs(solver._gaps(solver.q, solver.pins)).max() > .05:
                        w.notes.append(f"{n} can go only to {last:.0f}: beyond that a loop of parts would tear")
                        break
                    hit, now = None, set()
                    moved = {k: solids[k].transform(at[k][:3]) for k in names}
                    box = {k: np.array(s.bounding_box()).reshape(2, 3) for k, s in moved.items()}
                    for i, a in enumerate(names):
                        for b in names[i + 1:]:
                            if frozenset((a, b)) in joined or np.allclose(at[a], at[b]) or (box[a][1] < box[b][0]).any() or (box[b][1] < box[a][0]).any():
                                continue
                            key = a, b
                            if key not in rest:
                                rest[key] = solids[a] ^ solids[b]
                            if self.struck(moved[a], moved[b], rest[key]):
                                if self.graze(moved[a], moved[b]):
                                    now.add(key)
                                else:
                                    hit = key
                            elif not (moved[a] ^ moved[b]).is_empty():
                                touched.add(key)
                    if now and not grazed:
                        before = last
                    if hit or now and value == end:
                        # What did not come past the graze stops where the graze began.
                        hit, last = hit or min(now), before if grazed or now else last
                        w.notes.append(f"{n} goes to {last:.0f} {'mm' if w.joints[n]['type'] == 'slide' else 'degrees'}: there {hit[0]} meets {hit[1]}")
                        break
                    touched |= grazed - now
                    grazed, last = now, float(value)
                ends.append(last)
            self.spans[n] = self.choose(n, *ends)
            if self.spans[n][1] - self.spans[n][0] < 1e-6:
                raise ValueError(f"{n} cannot move: {w.notes[-1] if w.notes else 'something is in its way'}. Check its outline and the ones round it, or its relation")

        for a, b in touched:
            # Outlines from a picture touch by a pixel or two: the one that moves is fitted to the one that stands.
            self.room(*((b, a) if self.rank.get(a, 99) <= self.rank.get(b, 99) else (a, b)))

    def struck(self, a, b, before, axis=None):
        """Do two solids lie in one another by more than a graze, and more than they did at rest? For a turn, faces that touch along the axis are no hindrance."""
        both = a ^ b
        if both.is_empty() or both.volume() <= before.volume() + (self.g ** 3 if not before.is_empty() or axis is not None else 1e-6):
            return False
        box = np.array(both.bounding_box()).reshape(2, 3)
        size = box[1] - box[0]
        if axis is None:
            # What touches at rest already is an uneven outline; what meets on the way is an end stop.
            return bool(size.min() > (3 if not before.is_empty() else .1) * self.g)
        own = np.array(a.bounding_box()).reshape(2, 3)
        return bool(size @ axis > max(3 * self.g, .15 * ((own[1] - own[0]) @ axis)))

    def graze(self, a, b):
        """Shallow enough to be shaved off when the parts come past each other."""
        box = np.array((a ^ b).bounding_box()).reshape(2, 3)
        return bool((box[1] - box[0]).min() < .015 * self.w.high)

    def wish(self, n):
        """The most a joint would do if nothing stopped it."""
        w, q, how = self.w, self.carry[n], self.carry[n]["how"]
        drives = any(n in (k["a"], k["b"]) for k in w.links)
        if how == "screws":
            ends, long = self.span(q["on"], n), np.linalg.norm(np.subtract(*w.many(w.seen[n]["line"])))
            pitch = w.joints[n]["lead"]
            # The screw has to stay in the thread that holds it.
            return -(max(long - ends[1], 0)) / pitch * 360, max(ends[0], 0) / pitch * 360
        if how == "slides":
            a, b = w.many(q.get("line") or w.seen[n]["line"])
            far, way = np.linalg.norm(b - a), (b - a) / np.linalg.norm(b - a)
            pts = np.concatenate(w.rings(self.face(n))) @ way
            own = float(np.ptp(pts))
            return (0., float(far)) if "line" in q and far < .9 * own else (-SHARE["slide"] * own, SHARE["slide"] * own)
        if how == "swings":
            if self.way(n)[2]:
                return -MOST["beam"], MOST["beam"]
            return -MOST["swings"], MOST["swings"]
        return (0., 360.) if drives else (0., MOST["free"])

    def choose(self, n, low, high):
        how = self.carry[n]["how"]
        if how == "swings" and self.way(n)[2]:
            return [low, high]
        if how == "swings":
            # A hinge opens to the viewer when it can.
            w, a = self.w, self.pivot(n)
            way = self.way(n)
            middle = np.mean([w._cover(w.seen[m]).mean(0) for m in self.firm(n)], axis=0) - a
            front = 1 if np.cross(way, [*middle, 0.])[2] > 0 else -1
            if abs(high if front > 0 else low) > .3 * max(abs(low), abs(high)):
                return [0., high] if front > 0 else [low, 0.]
        if how in ("slides", "screws", "swings"):
            return [0., high] if high >= -low else [low, 0.]
        return [low, high]

    def cycle(self):
        """What rides on another part moves first, then its carrier; back the other way round."""
        w = self.w
        order = sorted(self.driver, key=lambda n: -self.rank[n])
        now, t = {n: 0. for n in order}, 0.
        keys = [dict(t=0, **now)]

        def go(n, end):
            nonlocal t
            speed = 45 if w.joints[n]["type"] != "slide" else .25 * w.high
            t += .2
            keys.append(dict(t=round(t, 2), **now))
            t += float(np.clip(abs(end - now[n]) / speed, 1., 4.))
            now[n] = end
            keys.append(dict(t=round(t, 2), **now))
        for n in order:
            low, high = (round(v, 3) for v in self.spans[n])
            w.joints[n]["range"] = [low - .01 * abs(low) - 1e-3, high + .01 * abs(high) + 1e-3]
            moves = [m for m in w.parts if self.moved_by(m, n)]
            w.controls.append(dict(id=n, joint=n, range=[low, high], moves=moves))
        round_ = {n for n in order if self.spans[n] == [0., 360.]}
        for n in order:
            low, high = w.controls[[c["id"] for c in w.controls].index(n)]["range"]
            for end in ([high, low] if low < 0 < high else [high or low]):
                go(n, end)
            if n in round_:
                continue
            if low < 0 < high:
                go(n, 0.)
        for n in reversed(order):
            if n not in round_ and now[n]:
                go(n, 0.)
        # The whole cycle lasts 8 to 10 seconds, long enough to follow each movement.
        stretch = float(np.clip(t, 8, 10)) / t
        keys = [dict(k, t=round(k["t"] * stretch, 2)) for k in keys]
        w.timing = dict(seconds=keys[-1]["t"], fps=24, keys=keys)

    def moved_by(self, m, n):
        while m != "ground":
            if m == n:
                return True
            m = self.w.joints[m]["parent"]
        return False
