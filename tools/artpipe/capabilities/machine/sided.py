"""Rules for bodies seen from the side whose parts slide along or tilt in one another. All of them stand evenly about one middle plane."""
import numpy as np

from . import simple

SHARE = {
    "depth": .13,       # of the longest part: thickness of a body when no depth was measured
    "inside": .35,      # of its carrier's thickness: a lever that stands in an opening
    "wall": .12,        # of a slider's thickness: wall round what stays inside it
    "round": .16,       # of the thickness: edges of a body measured as rounded
    "edge": .05,        # of the thickness: edges of a flat body
    "past": 1.3,        # of its opening: how far a slider goes so that the opening has passed what lies in it
    "guide": .45,       # of its length: the most a slider goes, so that more than half stays guided
    "out": .6,          # of its hidden body: how far a drawer comes out
    "lug": .11,         # of a lever: radius of its hidden eye
}
TILT = 20.              # degrees; a lever goes no further even when there is room


class Sided:
    def __init__(self, works):
        self.w, self.g = works, works.gap
        joints = [q for t in ("slides", "tilts") for q in works.works_of(t)]
        names = {n for q in joints for n in (q["part"], q["on"])}
        grown = True
        while grown:
            more = {n for q in works.works_of("fixed") if q["on"] in names or q["part"] in names for n in (q["part"], q["on"])}
            grown, names = not more <= names, names | more
        self.names = [n for n in works.seen if n in names and "outline" in works.seen[n] and "row" not in works.seen[n]]
        self.moving = {q["part"]: q for q in joints}
        self.shape, self.deep = {}, {}

    def build(self):
        if not self.moving:
            return
        depth = lambda n, hops=0: 0 if self.w.carrier(n) not in self.names or hops > 40 else 1 + depth(self.w.carrier(n), hops + 1)
        for n in sorted(self.names, key=depth):
            self.size(n)
            self.body(n)
        for n, q in self.moving.items():
            (self.slides if q["type"] == "slides" else self.tilts)(q)

    def size(self, n):
        w, p = self.w, self.w.seen[n]
        outline = w.area(n)
        holes = [w.flat(w.many(h)) for h in p.get("openings", [])]
        for h in holes:
            outline -= h
        self.shape[n] = outline.simplify(.0005 * w.high)
        on = w.carrier(n)
        if w.ends(p):
            t = w.thick(n)
        elif w.sections(n, 0):
            t = float(np.median([s["depth"] for s in w.sections(n, 0)]))
        elif on in self.deep:
            # Without a measured depth a lever in an opening is thinner than its carrier, everything else is as thick.
            t = self.deep[on] * (SHARE["inside"] if self.moving.get(n, {}).get("type") == "tilts" else 1)
            if n not in self.moving and (w.area(n) ^ w.area(on)).area() < .5 * w.area(n).area():
                # A small thing that stands out from its carrier is about as deep as it is high.
                t = min(t, 1.5 * float(np.ptp(w._cover(p), axis=0).min()))
        else:
            t = SHARE["depth"] * max(np.ptp(w._cover(q), axis=0).max() for q in w.r["parts"])
        self.deep[n] = t
        kinds = [s["kind"] for s in w.sections(n, 0)]
        round_ = sum(k != "flat" for k in kinds) > len(kinds) / 2
        self.edge = SHARE["round" if round_ else "edge"] * t

    def slab(self, section, half, edge=0., **more):
        """Every ring of a flat shape, evenly about the middle plane."""
        rings = [r.round(4).tolist() for r in self.w.rings(section)]
        return dict(type="extrude", outline=rings[0], holes=rings[1:], z=[-half, half], **(dict(round=float(edge), keep=True) if edge else {}), **more)

    def cut(self, n, section, half, low=None):
        s = self.slab(section, half, cut=True)
        if low is not None:
            s["z"] = [low, half]
        self.w.parts[n]["solids"].append(s)

    def body(self, n):
        w, t = self.w, self.deep[n]
        w.add(n, w.seen[n]["kind"], [-t / 2, t / 2], [self.slab(self.shape[n], t / 2, self.edge)])
        on = w.carrier(n)
        if on in self.names:
            w.joints[n].update(parent=on, type="fixed", welded=True)

    def swept(self, section, move):
        """All places a flat shape goes through on a straight way."""
        mf = simple.kernel()
        solids = [mf.CrossSection.hull_points(np.concatenate([tri, tri + move])) for tri in self.triangles(section)]
        return mf.CrossSection.batch_boolean(solids, mf.OpType.Add) if solids else section

    @staticmethod
    def triangles(section):
        mf = simple.kernel()
        v, t = simple.arrays(mf.Manifold.extrude(section, 1))
        flat = [f for f in t if (v[f, 2] > .5).all()]
        return [v[f][:, :2] for f in flat]

    # --- slides ----------------------------------------------------------------
    def slides(self, q):
        w, n, on, g = self.w, q["part"], q["on"], self.g
        a, b = w.many(q["line"])
        far = float(np.linalg.norm(b - a))
        way = (b - a) / far
        own = self.shape[n]
        span = np.concatenate(w.rings(own)) @ way
        long = float(np.ptp(span))
        behind = own.translate((-way * long).tolist())
        drawer = (behind ^ w.area(on)).area() > .5 * own.area()
        inner = [m for m in self.names if w.carrier(m) == on and m != n and m not in self.moving and (w.area(m) ^ w.area(n)).area() > .5 * w.area(m).area()]
        known = far < .9 * long
        if drawer:
            travel = self.drawer(n, on, way, far if known else None, long)
        else:
            holes = [np.ptp(np.concatenate(w.rings(w.area(m))) @ way) for m in inner]
            travel = far if known else min(SHARE["past"] * max(holes), SHARE["guide"] * long) if holes else SHARE["guide"] * long
            room = self.swept(own.offset(g, simple.kernel().JoinType.Round), way * travel)
            self.cut(on, room, max(self.deep[on], self.deep[n]))
        self.tongue(n, on, way, travel)
        if not known:
            w.notes.append(f"{n}: its way of {travel:.0f} mm comes from a rule, no picture shows it open")
        for m in inner:
            self.stays_inside(m, n, on, way, travel, span)
        w.joints[n].update(type="slide", parent=on, axis=w.way([*way, 0.]), range=[-.1, travel + .1])
        w.joints[n].pop("welded", None)
        if q.get("by_hand"):
            w.controls.append(dict(id=n, joint=n, range=[0, round(travel, 3)], moves=[n]))

    def tongue(self, n, on, way, travel):
        """A narrow ledge on the carrier reaches into a groove of the slider: it guides, and no light falls through the gap between both."""
        w, g, mf = self.w, self.g, simple.kernel()
        half = .2 * min(self.deep[on], self.deep[n])
        ledge = w.area(on).offset(6 * g, mf.JoinType.Round) ^ self.whole(n).offset(1.5 * g, mf.JoinType.Round)
        # It must stay inside the outline of both, so that it never shows from the side.
        ledge ^= (w.area(on) + self.whole(n)).offset(2 * g, mf.JoinType.Round).offset(-2.5 * g, mf.JoinType.Round)
        if ledge.is_empty():
            return
        w.parts[on]["solids"] += [self.slab(piece, half) for piece in ledge.decompose()]
        self.cut(n, self.swept(ledge.offset(g, mf.JoinType.Round), -way * (travel + g)), half + g)

    def drawer(self, n, on, way, travel, long):
        """What is pulled out of a body ends in a hidden block that fills the body behind it."""
        w, g = self.w, self.g
        own, t = self.shape[n], min(self.deep[on], self.deep[n])
        side = np.array([-way[1], way[0]])
        pts = np.concatenate(w.rings(own))
        low, high = (pts @ side).min(), (pts @ side).max()
        top = (pts @ way).min()
        wall = SHARE["wall"] * self.deep[on]
        inside = w.area(on) - (w.area(on) - self.shape[on]).offset(wall, simple.kernel().JoinType.Round)
        inside = inside.offset(-wall, simple.kernel().JoinType.Round)
        best = None
        # The block runs the way it is pulled; its sides may stand anywhere over the end that is drawn.
        for s0 in np.linspace(low, high, 13)[:-1]:
            for s1 in np.linspace(low, high, 13)[1:]:
                if s1 - s0 < .3 * (high - low):
                    continue
                for deep in np.linspace(.5, 8, 16) * long:
                    c = way * top + side * (s0 + s1) / 2
                    ring = w.flat(w.strip(c - way * wall * 1.5, c - way * (wall * 1.5 + deep), s1 - s0))
                    if (ring - inside).area() > .01 * ring.area():
                        break
                    if best is None or ring.area() > best[0]:
                        best = ring.area(), s0, s1, deep + wall * 1.5
        half = t / 2 - wall
        if best is None:
            w.notes.append(f"{n}: no room for a hidden body inside {on}, it only comes off")
            travel = travel or .8 * long
        else:
            _, s0, s1, deep = best
            c = way * top + side * (s0 + s1) / 2
            block = w.flat(w.strip(c + way * .3 * long, c - way * deep, s1 - s0))
            w.parts[n]["solids"].append(self.slab(block, half, .1 * half))
            w.parts[n]["why"] = f"the part drawn is only the end of what is pulled out of {on}; the block behind it is a plain filling"
            travel = travel or SHARE["out"] * deep
            grown = self.swept(block.offset(g, simple.kernel().JoinType.Round), way * travel)
            self.cut(on, grown, half + g)
        self.cut(on, self.swept(own.offset(g, simple.kernel().JoinType.Round), way * travel), max(self.deep[on], self.deep[n]))
        return travel

    def stays_inside(self, m, n, on, way, travel, span):
        """What shows in an opening of a slider and does not move with it lies inside, and goes on as a round bar to the end that the slider leaves."""
        w, g = self.w, self.g
        half = self.deep[n] / 2 * (1 - 2 * SHARE["wall"])
        mf = simple.kernel()
        # Behind the opening it fills a little more than the opening shows.
        seen = w.area(m)
        body = seen + (seen.offset(.02 * w.high, mf.JoinType.Round) ^ self.whole(n).offset(-SHARE["wall"] * self.deep[n], mf.JoinType.Round))
        side = np.array([-way[1], way[0]])
        pts = np.concatenate(w.rings(body))
        across, along = pts @ side, pts @ way
        radius = min(np.ptp(across) / 2 * .8, half)
        axis = side * (across.min() + across.max()) / 2
        w.parts[m]["solids"] = [self.slab(body, half), w.bar_along(axis + way * (span.min() + g), axis + way * along.mean(), radius, 0.)]
        w.parts[m]["why"] = f"{n} slides over {m}, so {m} lies inside it and is held at the end that {n} leaves"
        # The slider needs this room on its way; seen from the slider, the bar moves backwards.
        room = self.swept(body.offset(g, mf.JoinType.Round), -way * (travel + g))
        self.cut(n, room, half + g)
        w.cut(n, w.bar_along(axis + way * (span.min() - 1), axis + way * along.mean(), radius + g, 0.))
        # The front opening goes down to it.
        self.cut(n, seen.offset(g, mf.JoinType.Round), self.deep[n], low=0.)
        w.parts[n]["solids"][0] = self.slab(self.whole(n), self.deep[n] / 2, SHARE["edge"] * self.deep[n])
        self.cut(on, body.offset(g, mf.JoinType.Round), half + g)

    def whole(self, n):
        return self.w.area(n).simplify(.0005 * self.w.high)

    # --- tilts -----------------------------------------------------------------
    def tilts(self, q):
        w, n, on, g = self.w, q["part"], q["on"], self.g
        mf = simple.kernel()
        own, solid = self.shape[n], self.shape[on]
        ring = w.outer(own)
        long = float(np.linalg.norm(np.ptp(ring, axis=0)))
        eye = SHARE["lug"] * long
        if q.get("at"):
            pivot = w.at(q["at"])
        else:
            # The hidden end: where the lever meets its carrier, a little further in.
            touch = own.offset(.06 * long, mf.JoinType.Round) ^ solid
            if touch.is_empty():
                raise ValueError(f"tilts: {n} does not touch {on}. Give at, its pivot in the picture, or complete the outline of {n} up to {on}")
            spot = self._centre(touch)
            pivot = spot + (spot - self._centre(own)) / np.linalg.norm(spot - self._centre(own)) * eye
            w.notes.append(f"{n}: its pivot is hidden; it was put where {n} meets {on}")
        # A lever is pressed on its hollow side and goes away from there.
        hollow = mf.CrossSection.hull_points(ring) - own
        bays = sorted(hollow.decompose(), key=lambda b: -b.area())
        arm = self._centre(own) - pivot
        push = self._centre(own) - self._centre(bays[0]) if bays else arm[::-1] * [1, -1]
        sign = 1. if arm[0] * push[1] - arm[1] * push[0] > 0 else -1.
        t = self.deep[n]
        lug = mf.CrossSection.circle(eye, 32).translate(pivot.tolist())
        near = own ^ mf.CrossSection.circle(3 * eye, 32).translate(pivot.tolist())
        neck = mf.CrossSection.hull_points(np.concatenate([w.rings(lug)[0], *w.rings(near)]))
        turned = lambda s, a: s.translate((-pivot).tolist()).rotate(float(a)).translate(pivot.tolist())
        free = own - mf.CrossSection.circle(.45 * long, 48).translate(pivot.tolist())
        body = solid.offset(g, mf.JoinType.Round)
        angle = 0.
        start = (free ^ body).area()
        for a in np.arange(1, TILT + 1, 1.):
            if (turned(free, sign * a) ^ body).area() > start + 1e-4 * own.area():
                break
            angle = float(a)
        angle = max(angle * .9, 4.)
        w.parts[n]["solids"].append(self.slab(neck, t / 2, .1 * t))
        w.parts[n]["pivot"] = pivot
        whole = own + neck
        room = mf.CrossSection.batch_boolean([turned(whole, sign * a) for a in np.linspace(0, angle, max(3, int(angle)))], mf.OpType.Add).offset(1.5 * g, mf.JoinType.Round)
        self.cut(on, room, t / 2 + g)
        w.cut(n, dict(w.drum(pivot, .45 * eye + g / 3, [-t, t])))
        w.parts[on]["solids"].append(w.drum(pivot, .45 * eye, [-t / 2 - 2 * g, t / 2 + 2 * g]))
        w.joints[n].update(type="turn", parent=on, at=w.point(pivot, 0.), axis=w.way([0, 0, sign]), range=[-.5, angle + .5])
        w.joints[n].pop("welded", None)
        if q.get("by_hand"):
            w.controls.append(dict(id=n, joint=n, range=[0, round(angle, 2)], moves=[n]))

    def _centre(self, section):
        tris = self.triangles(section)
        area = np.array([abs(np.linalg.det(np.stack([t[1] - t[0], t[2] - t[0]]))) for t in tris])
        return (np.array([t.mean(0) for t in tris]) * area[:, None]).sum(0) / area.sum()
