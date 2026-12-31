"""From what a picture shows to a machine that can move: reading.json in, machine.json out.

The reading holds pixels and names. The rules here add depth, hidden parts, room between parts, joints and the cycle.
Every size is a share of something measured; the shares and their reasons stand in SHARE."""
import json
from pathlib import Path

import numpy as np

from . import model, outline, relate, sided, simple, turned

SHARE = {
    "gap": .0025,       # of the machine's height: room between parts that move past each other
    "plate": .06,       # of its smaller side: thickness of a plate, door or frame without a side picture
    "step": .25,        # of the width of the rim round it: depth of a recess seen from the front only
    "bevel": .004,      # of the part's height: broken edges
    "pin": .22,         # of a rod's width: radius of its pins, so that half the width is left beside the hole
    "neck": .6,         # of a rod's width: flat ends of a round rod
    "layer": .4,        # of a rod's width: thickness of those flat ends
    "hold": .5,         # of the visible frame beside a door: how deep a bar reaches into it
    "bar": 1.2,         # of a rod's width: width of the bar it moves
    "shaft": .22,       # of the hub: radius of the shaft
}

PIN = .7                # of the flat end of a rod: how deep its pin stands in it; the front stays closed
TRUST = .5              # a measured depth below this is not used


class Works:
    def __init__(self, reading, folder):
        wrong = model._shape_faults(reading, json.loads((model.HERE / "reading.schema.json").read_text()), "reading")
        if wrong:
            raise ValueError("; ".join(wrong[:12]))
        self.r, self.folder = reading, Path(folder)
        self.k = reading["scale"]["mm"] / reading["scale"]["px"]
        self.seen = {p["id"]: p for p in reading["parts"]}
        self.works = reading.get("works", [])
        self.timing = self.round = None
        if "relations" in reading:
            wrong = relate.faults(reading)
            if wrong:
                raise ValueError(" / ".join(wrong))
        elif "works" not in reading:
            raise ValueError("the reading has neither relations nor works: add relations, which part moves how on which")
        names = [n for w in self.works for n in [w.get("part"), w.get("on"), w.get("into"), *w.get("with", [])] if n]
        lost = sorted({n for n in names if n not in self.seen})
        if lost:
            raise ValueError(f"works names parts that are not in parts: {', '.join(lost)}")
        hands = [w["part"] for w in self.works if w.get("by_hand") and "circle" in self.seen.get(w.get("part"), {})]
        rounds = hands or [p["id"] for p in reading["parts"] if "circle" in p and "row" not in p]
        self.origin = self.seen[rounds[0]]["circle"][:2] if rounds else self._middle()
        # A fitted camera knows where the middle of the machine lies in the picture.
        self.camera = None
        lead = next((p for p in reading["pictures"].values() if p["view"] == "front"), {})
        path = self.folder / lead.get("camera", "camera.json")
        if path.is_file():
            self.camera = json.loads(path.read_text(encoding="utf-8"))
            self.origin = self.camera["origin_px"]
        self.parts, self.joints, self.rods, self.links, self.locks, self.controls = {}, {}, [], [], [], []
        self.notes = []
        points = np.concatenate([self._cover(p) for p in reading["parts"]])
        self.high = float(np.ptp(points[:, 1]))
        self.gap = max(.05, SHARE["gap"] * self.high)

    def _middle(self):
        """The middle of everything that is drawn, in pixels."""
        pts = np.concatenate([np.reshape(p.get("outline") or p.get("line") or p["box"], (-1, 2)) for p in self.r["parts"] if {"outline", "line", "box"} & set(p)])
        return ((pts.min(0) + pts.max(0)) / 2).tolist()

    # --- pixels to millimetres -------------------------------------------------
    def at(self, p):
        return np.array([(p[0] - self.origin[0]) * self.k, (self.origin[1] - p[1]) * self.k])

    def many(self, pts):
        return np.array([self.at(p) for p in pts])

    def _cover(self, p):
        if "row" in p:
            return self.many(p["row"])
        if "outline" in p or "path" in p:
            return self.many(p.get("outline") or p["path"])
        if "box" in p:
            return self.many(np.reshape(p["box"], (2, 2)))
        if "circle" in p:
            c, r = self.at(p["circle"]), p["circle"][2] * self.k
            return np.array([c - r, c + r])
        return self.many(p["line"])

    def works_of(self, kind):
        return [w for w in self.works if w["type"] == kind]

    # --- flat shapes -----------------------------------------------------------
    def flat(self, points):
        mf = simple.kernel()
        points = np.asarray(points, float)
        x, y = points.T
        if x @ np.roll(y, -1) - y @ np.roll(x, -1) < 0:
            points = points[::-1]
        return mf.CrossSection([points], mf.FillRule.Positive)

    def drawn(self, p):
        """The outline of a part in lines and arcs, pixels."""
        if not hasattr(self, "_drawn"):
            self._drawn = {}
        key = p["id"], len(p["outline"])
        if key not in self._drawn:
            self._drawn[key] = outline.fit(p["outline"])
        return self._drawn[key]

    def area(self, name):
        """The front view of a part, openings filled."""
        p = self.seen[name]
        if "outline" in p:
            return self.flat(self.many(self.drawn(p)))
        mf = simple.kernel()
        if "path" in p:
            q = self.many(p["path"] + (p["path"][:1] if p.get("closed") else []))
            dots = [mf.CrossSection.circle(p["wire"] * self.k / 2, 16).translate(c.tolist()) for c in q]
            return mf.CrossSection.batch_boolean([mf.CrossSection.batch_hull([a, b]) for a, b in zip(dots, dots[1:])], mf.OpType.Add)
        if "row" in p:
            r = p.get("circle", [0, 0, 1])[2] * self.k
            return mf.CrossSection.batch_boolean([mf.CrossSection.circle(r, 24).translate(self.at(c)) for c in p["row"]], mf.OpType.Add)
        if "circle" in p:
            return mf.CrossSection.circle(p["circle"][2] * self.k, 96).translate(self.at(p["circle"]))
        (a, b), w = self.many(p["line"]), p.get("width", 1) * self.k
        side = np.array([a[1] - b[1], b[0] - a[0]])
        side *= w / 2 / np.linalg.norm(side)
        return self.flat([a + side, a - side, b - side, b + side])

    @staticmethod
    def rings(section):
        return [np.array(r) for r in section.to_polygons()]

    def outer(self, section):
        return max(self.rings(section), key=lambda r: abs(r[:, 0] @ np.roll(r[:, 1], -1) - r[:, 1] @ np.roll(r[:, 0], -1)))

    def reach(self, section, way):
        """How far the edge lies from the origin along a direction."""
        ring = self.outer(section)
        a, b = ring, np.roll(ring, -1, 0)
        d, e = np.asarray(way, float), b - a
        cross = d[0] * e[:, 1] - d[1] * e[:, 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (a[:, 0] * e[:, 1] - a[:, 1] * e[:, 0]) / cross
            u = (a[:, 0] * d[1] - a[:, 1] * d[0]) / cross
        good = np.isfinite(t) & (u >= 0) & (u <= 1) & (t > 0)
        if not good.any():
            raise ValueError("a rod does not point at the edge of the part it locks")
        return float(t[good].max())

    @staticmethod
    def ends(p):
        """Front and rear edge in pixels when they were measured, in a side picture or with enough trust elsewhere."""
        if "side" in p:
            return p["side"]
        d = p.get("depth", {})
        return [d["front"], d["rear"]] if d.get("trust", 0) >= TRUST and "front" in d and "rear" in d and d["front"] != d["rear"] else None

    def sections(self, name, middle):
        """The measured cross-sections of a part, all round one middle depth."""
        d = self.seen[name].get("depth", {})
        if d.get("trust", 0) < TRUST or len(d.get("sections", [])) < 2:
            return []
        return [dict(at=[*self.at(s["at"]).tolist(), float(middle)], width=s["width"] * self.k, depth=s["depth"] * self.k, kind=s.get("kind", "rounded")) for s in d["sections"]]

    # --- building --------------------------------------------------------------
    def thick(self, name):
        p = self.seen[name]
        ends = self.ends(p)
        if ends:
            return abs(ends[1] - ends[0]) * self.k
        if "line" in p:
            return p["width"] * self.k
        if "circle" in p and "row" not in p:
            return p.get("rim", p["circle"][2] * .3) * self.k
        return SHARE["plate"] * float(np.ptp(self._cover(p), axis=0).min())

    def add(self, name, kind, z, solids, *, pivot=None, material=None, why=None, **more):
        """A part whose solids stand in machine front coordinates; own z looks at the viewer."""
        self.parts[name] = dict(id=name, kind=kind, z=[float(v) for v in z], pivot=np.zeros(2) if pivot is None else np.asarray(pivot, float),
                                material=material, solids=list(solids), why=why, more=more)
        self.joints.setdefault(name, dict(part=name, type="fixed"))
        return self.parts[name]

    def cut(self, name, *solids):
        self.parts[name]["solids"] += [dict(s, cut=True) for s in solids]

    @staticmethod
    def plate(ring, z, bevel=0, **more):
        return dict(type="extrude", outline=np.round(ring, 3).tolist(), z=[float(v) for v in z], **(dict(bevel=float(bevel)) if bevel else {}), **more)

    @staticmethod
    def tall(ring):
        return float(np.ptp(np.asarray(ring), axis=0).max())

    @staticmethod
    def drum(at, radius, z, **more):
        return dict(type="cylinder", at=[float(v) for v in at], radius=float(radius), z=[float(v) for v in z], **more)

    @staticmethod
    def bar_along(a, b, radius, z, **more):
        a, b = np.asarray(a, float), np.asarray(b, float)
        way = (b - a) / np.linalg.norm(b - a)
        return dict(type="cylinder", at=[*a.tolist(), float(z)], axis=[*way.tolist(), 0.], radius=float(radius), z=[0., float(np.linalg.norm(b - a))], **more)

    @staticmethod
    def strip(a, b, width):
        a, b = np.asarray(a, float), np.asarray(b, float)
        way = (b - a) / np.linalg.norm(b - a)
        side = np.array([-way[1], way[0]]) * width / 2
        return np.array([a - side, b - side, b + side, a + side])

    def front(self, section, below=None):
        """The foremost surface of all built parts under a flat shape."""
        best = 0.
        for name, p in self.parts.items():
            if name == below or not self.seen.get(name):
                continue
            hit = section ^ self.area(name)
            if hit.is_empty() or hit.area() < 1e-6:
                continue
            deep = [q[1] for q in p["more"].get("steps", []) if (section - q[0]).area() < 1e-6 * section.area()]
            best = max(best, min(deep, default=p["z"][1]))
        return best

    def carrier(self, name):
        for w in self.works:
            if w.get("part") == name and w.get("on"):
                return w["on"]
        return "ground"

    def build(self):
        if "relations" in self.r:
            relate.Relate(self, self.r["relations"]).build()
            return dict(self.write(), joined=True)
        side = sided.Sided(self)
        side.build()
        self.plates(side.names if side.moving else [])
        for w in self.works_of("hinged"):
            self.hinged(w)
        for w in self.works_of("star"):
            self.star(w)
        self.round = turned.Round(self)
        self.round.build()
        self.small()
        self.order()
        return self.write()

    def plates(self, done=()):
        """Frames, doors and other flat bodies, from the back to the front."""
        moving = {w["part"] for w in self.works if w["type"] in ("star", "turns")} | {r for w in self.works_of("star") for r in w["with"]}
        held = {w["part"] for w in self.works_of("fixed")}
        hung = {w["part"]: w["on"] for w in self.works_of("hinged")}
        for name, p in sorted(self.seen.items(), key=lambda item: item[1]["layer"]):
            if name in moving or name in done or "outline" not in p or (name in held and self._is_hinge(name)):
                continue
            ring, t = self.many(p["outline"]), self.thick(name)
            inside = self.carrier(name) in self.parts and name in hung
            if inside:
                t = min(t, self.thick(hung[name]) * .8)
                z = [t * .3 - t, t * .3]
                self.sits_in(name, hung[name], ring, z)
                ring = self.parts[name]["ring"]
            elif name in held and self.carrier(name) in self.parts:
                holder = self.parts[self.carrier(name)]
                if (self.area(name) ^ self.area(self.carrier(name))).area() > .5 * self.area(name).area():
                    z = [holder["z"][1], holder["z"][1] + t]
                else:
                    middle = sum(holder["z"]) / 2
                    z = [middle - t / 2, middle + t / 2]
                self.add(name, p["kind"], z, [self.plate(ring, z, SHARE["bevel"] * self.tall(ring))])
            else:
                z = [-t, 0.]
                self.add(name, p["kind"], z, [self.plate(ring, z, SHARE["bevel"] * self.tall(ring))])
            part = self.parts[name]
            part["ring"] = ring
            steps = [(self.flat(ring), part["z"][1])]
            for hole in sorted((self.many(h) for h in p.get("openings", [])), key=lambda h: -self.flat(h).area()):
                # A step goes down from the smallest opening it lies in.
                round_it, above = next(s for s in reversed(steps) if (self.flat(hole) - s[0]).area() < .02 * self.flat(hole).area() or s is steps[0])
                own = self.flat(hole)
                rim = 2 * max(round_it.area() - own.area(), 0) / sum(np.linalg.norm(np.roll(e, -1, 0) - e, axis=1).sum() for e in (self.outer(round_it), hole))
                floor = max(above - min(SHARE["step"] * rim, .4 * t), part["z"][0] + .25 * t)
                through = self.see_through(p, hole) and not inside
                steps.append((own, floor))
                self.cut(name, self.plate(hole, [part["z"][0] - 1 if through else floor, part["z"][1] + 1]))
                if not through:
                    part["more"].setdefault("steps", []).append((own, floor))
                    part["more"]["floor"] = min((own, floor), part["more"].get("floor", (own, floor)), key=lambda q: q[1])
            if name in held:
                self.joints[name].update(parent=self.carrier(name), type="fixed", welded=True)

    def see_through(self, p, hole):
        """An opening shows the ground when the mask of the picture is empty there."""
        from PIL import Image
        lead = next(q for q in self.r["pictures"].values() if q["view"] == "front")
        if "mask" not in lead:
            return False
        mask = np.array(Image.open(self.folder / lead["mask"]).convert("RGBA"))
        mask = (mask[..., 3] if mask[..., 3].min() < 250 else mask[..., 0]) > 127
        middle = hole.mean(0) / self.k * [1, -1] + self.origin
        u, v = np.clip(np.round(middle).astype(int), 0, np.array(mask.shape[::-1]) - 1)
        return not mask[v, u]

    def _is_hinge(self, name):
        return any(self.near_axis(name, w) for w in self.works_of("hinged"))

    def near_axis(self, name, w):
        """A hinge is a held part that the hinge axis runs through."""
        p = self.seen[name]
        if "outline" not in p or name in (w["part"], w["on"]):
            return False
        a, b = self.many(w["line"])
        way = (b - a) / np.linalg.norm(b - a)
        side = (self.many(p["outline"]) - a) @ [way[1], -way[0]]
        return side.min() < 0 < side.max()

    def sits_in(self, name, frame, ring, z):
        """A door in its frame: an opening with room, and a lip behind that it closes against."""
        base = self.parts[frame]
        w = next(w for w in self.works_of("hinged") if w["part"] == name)
        a, b = self.many(w["line"])
        way = (b - a) / np.linalg.norm(b - a)
        far = np.abs((ring - a) @ [way[1], -way[0]]).max()
        # The far rear corner swings on a circle about the pin and needs this much more room than the door is wide.
        pin = z[1] + .1 * (z[1] - z[0])
        swing = np.hypot(far, pin - z[0]) - far
        gap = swing + 2 * self.gap
        section = self.flat(ring)
        self.add(name, self.seen[name]["kind"], z, [self.plate(self.outer(section.offset(-gap / 2, simple.kernel().JoinType.Round)), z, SHARE["bevel"] * self.tall(ring))])
        self.parts[name]["ring"] = self.outer(section.offset(-gap / 2, simple.kernel().JoinType.Round))
        self.parts[name]["pin"] = pin
        band = self.reach(self.area(frame), [1, 0]) - self.reach(section, [1, 0])
        lip = section.offset(-max(band * .5, 4 * self.gap), simple.kernel().JoinType.Round)
        self.cut(frame, self.plate(self.outer(section.offset(gap / 2, simple.kernel().JoinType.Round)), [z[0] - self.gap, 1]),
                 self.plate(self.outer(lip), [base["z"][0] - 1, 1]))
        self.parts[name]["band"] = band

    def hinged(self, w):
        door, frame = self.parts[w["part"]], self.parts[w["on"]]
        a, b = self.many(w["line"])
        way = (b - a) / np.linalg.norm(b - a)
        side = np.array([way[1], -way[0]])
        if (self._cover(self.seen[w["part"]]).mean(0) - a) @ side < 0:
            side = -side
        zp = door["pin"]
        across = np.array([*way, 0.])
        # Positive opens towards the viewer.
        opens = np.cross([*side, 0.], [0, 0, 1.]) @ across
        axis = across * (1 if opens > 0 else -1)
        self.joints[w["part"]].update(type="turn", parent=w["on"], at=self.point(a, zp), axis=self.way(axis), range=[0, 105])
        if w.get("by_hand"):
            self.controls.append(dict(id=w["part"], joint=w["part"], range=[0, 100], moves=[w["part"]]))
        for name in [n for n in self.seen if self.near_axis(n, w)]:
            self.hinge(name, w, a, way, side, zp, door, frame)

    def hinge(self, name, w, a, way, side, zp, door, frame):
        """One hinge: the middle of the barrel and the leaf go with the door, both ends and the pin stay with the frame."""
        ring = self.many(self.seen[name]["outline"])
        along, off = (ring - a) @ way, (ring - a) @ side
        low, high = along.min(), along.max()
        r = -off.min()
        # The barrel is the stretch that reaches furthest out; what is longer than it is the pin.
        full = along[off < -.8 * r]
        k0, k1 = full.min(), full.max()
        third, g = (k1 - k0) / 6, self.gap
        spot = lambda s, o=0.: a + way * s + side * o
        leaf_z = [door["z"][1], door["z"][1] + .4 * r]
        if zp - r > leaf_z[0]:
            zp = leaf_z[0]
        end = off.max()
        knuckle = lambda s0, s1, rad, **more: self.bar_along(spot(s0), spot(s1), rad, zp, **more)
        door["solids"] += [self.plate(self.strip(spot((k0 + k1) / 2, 0), spot((k0 + k1) / 2, end), k1 - k0 - 2 * third - 2 * g), leaf_z, .08 * r),
                           knuckle(k0 + third + g, k1 - third - g, r)]
        self.cut(w["part"], knuckle(k0 - r, k1 + r, .5 * r + g))
        edge = -self.reach_from(self.area(w["on"]), a, side)
        for s0, s1 in ((k0, k0 + third), (k1 - third, k1)):
            arm = self.strip(spot((s0 + s1) / 2, 0), spot((s0 + s1) / 2, -edge + 2 * r), s1 - s0)
            room = self.flat(arm) - self.flat(door["ring"]).offset(2 * g, simple.kernel().JoinType.Round)
            top = min(-g, zp + r)
            frame["solids"] += [self.plate(self.outer(room), [max(frame["z"][0], zp - r), top]), knuckle(s0, s1, r)]
            self.cut(w["on"], knuckle(k0 - r, k1 + r, .5 * r + g), knuckle(k0 + third, k1 - third, r + g))
        pins = [knuckle(k0 - g, k1 + g, .5 * r)]
        for s0, s1 in ((k0, low), (k1, high)):
            # A head is as wide and as long as it is drawn: a crumb of the outline further out is no head.
            sign, wide = -1 if s0 == k0 else 1, []
            for s in np.linspace(s0, s1, 13)[1:]:
                thin = self.area(name) ^ self.flat(self.strip(spot(s - .02 * r, 0), spot(s + .02 * r, 0), 3 * r))
                wide.append(thin.area() / (.04 * r) / 2)
            good = [i for i, half in enumerate(wide) if half > .5 * r]
            tip = s0 + (s1 - s0) * (max(good) + 1) / 12 if good else s0
            half = float(np.clip(np.median([wide[i] for i in good]), .55 * r, 1.05 * r)) if good else .8 * r
            tip = tip if abs(tip - s0) > .15 * r else s0 + sign * .15 * r
            pins.append(knuckle(*sorted((s0 + sign * g / 2, tip)), half))
        self.add(f"{name}_pin", "shaft", [zp - r, zp + r], pins, material=name, why=f"a hinge turns on a pin; the picture shows only the barrel of {name}")
        self.joints[f"{name}_pin"].update(parent=w["on"])
        door["more"].setdefault("tops", []).append((self.flat(self.strip(spot((k0 + k1) / 2, 0), spot((k0 + k1) / 2, end), k1 - k0)), leaf_z[1]))

    def reach_from(self, section, a, way):
        moved = section.translate((-np.asarray(a)).tolist())
        ring = self.outer(moved)
        p, q = ring, np.roll(ring, -1, 0)
        e = q - p
        cross = way[0] * e[:, 1] - way[1] * e[:, 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (p[:, 0] * e[:, 1] - p[:, 1] * e[:, 0]) / cross
            u = (p[:, 0] * way[1] - p[:, 1] * way[0]) / cross
        good = np.isfinite(t) & (u >= 0) & (u <= 1)
        return float(t[good].min()) if good.any() else 0.

    def star(self, w):
        """A wheel and equal rods round it: one crank disc pulls all the rods, each rod pulls a bar out of its slot."""
        wheel, base, into = self.seen[w["part"]], self.parts[w["on"]], self.parts.get(w.get("into"))
        centre, g = self.at(wheel["circle"]), self.gap
        names = w["with"]
        ends, widths = [], []
        for n in names:
            line = self.many(self.seen[n]["line"])
            d = np.linalg.norm(line - centre, axis=1)
            ends.append(line[d.argmax()])
            widths.append(self.seen[n]["width"] * self.k)
        # Equal bars: they share one width and one colour, the middle of what was measured on all of them.
        width = float(np.median(widths))
        color = "#" + "".join(f"{round(float(c)):02X}" for c in np.median([[int(self.seen[n]["color"][k:k + 2], 16) for k in (1, 3, 5)] for n in names], axis=0))
        for n, profile in self.alike(names, centre).items():
            self.seen[n] = dict(self.seen[n], color=color, **profile)
        thickest = max([width / 2] + [q[1] * self.k for n in names for q in self.seen[n].get("profile", [])]
                       + [s["depth"] / 2 for n in names for s in self.sections(n, 0)])
        far = np.array([np.linalg.norm(e - centre) for e in ends])
        way = [(e - centre) / f for e, f in zip(ends, far)]
        order = np.argsort([np.arctan2(v[1], v[0]) for v in way])
        layer = {int(i): n % 2 if len(names) > 4 else 0 for n, i in enumerate(order)}
        angles = np.sort([np.arctan2(v[1], v[0]) for v in way])
        apart = float(np.diff(np.r_[angles, angles[0] + 2 * np.pi]).min())
        pin, neck, flat_t = SHARE["pin"] * width, SHARE["neck"] * width, SHARE["layer"] * width
        # The next pin has to pass beside a rod that lies square to its own crank.
        crank = max((neck / 2 + pin + g) / max(1 - np.cos(min(apart, np.pi / 2)), .05), wheel.get("hub", 0) * self.k * .6, 2.5 * neck)
        crank = min(crank, .6 * far.min())
        section = self.flat(base["ring"])
        edges = [self.reach(section.translate((-centre).tolist()), v) for v in way]
        band = base.get("band", 4 * width)
        hold = SHARE["hold"] * band
        pull = hold + 4 * g
        # Rods end where they are drawn; the pin to the bar sits one width inside.
        pins = far - .8 * width
        turn, back = 20., pins
        for turn in np.arange(20, 88, 1.):
            t = np.radians(turn)
            back = pins - (crank * np.cos(t) + np.sqrt((pins - crank) ** 2 - (crank * np.sin(t)) ** 2))
            if back.min() >= pull:
                break
        else:
            hold = max(back.min() - 4 * g, 2 * g)
            self.notes.append(f"{w['part']}: the rods can pull only {back.min():.1f} mm, so the bars reach {hold:.1f} mm into {w.get('into')}")
        floor = base["more"].get("floor", (None, base["z"][1]))[1]
        rows = 2 if len(set(layer.values())) > 1 else 1
        disc = [floor + g, floor + g + flat_t]
        stack = rows * flat_t + (rows - 1) * g
        # Round rods have to pass over the rim of the door where they are longer than the recess.
        middle = max(disc[1] + g + stack / 2, base["z"][1] + g + thickest)
        levels = [middle - stack / 2 + i * (flat_t + g) for i in range(rows)]
        disc = [levels[0] - g - flat_t, levels[0] - g]
        top = levels[-1] + flat_t
        shaft = max(SHARE["shaft"] * wheel.get("hub", wheel["circle"][2] * .25) * self.k, pin)
        hub_low = max(top, middle + thickest) + 2 * g
        hub_z = [hub_low, hub_low + wheel.get("rim", wheel["circle"][2] * .15) * self.k * 1.6]
        self.hand_wheel(w["part"], wheel, centre, hub_z, shaft)
        self.joints[w["part"]].update(type="turn", parent=w["on"], range=[-1., float(turn) + 3])
        posts = [self.drum(centre + crank * v, pin, [disc[1] - .1, levels[layer[i]] + flat_t * PIN]) for i, v in enumerate(way)]
        name = f"{w['part']}_crank"
        self.add(name, "cam", disc, [self.drum(centre, crank + 2.2 * pin, disc), self.drum(centre, shaft * 1.5, [base["z"][0], disc[0] + .1]),
                                     self.drum(centre, shaft, [disc[1] - .1, hub_z[1]]), *posts],
                 pivot=centre, material=w["part"], why=f"something has to turn the way of {w['part']} into the pull of {len(names)} rods; it lies behind the hub")
        self.joints[name].update(parent=w["part"])
        self.cut(w["on"], self.drum(centre, shaft * 1.5 + g, [base["z"][0] - 1, base["z"][1] + 1]))
        bar_t = min(.5 * width, .3 * (base["z"][1] - base["z"][0]))
        bar_front = floor - g
        if into is not None:
            # A bar has to meet the plate it locks into, with a wall of its own thickness in front.
            bar_front = min(bar_front, into["z"][1] - bar_t)
        bar_z = [bar_front - bar_t, bar_front]
        bar_w = SHARE["bar"] * width
        moves = [w["part"], name]
        for i, n in enumerate(names):
            v, own, z0 = way[i], pins[i], levels[layer[i]]
            c0, p1 = centre + crank * v, centre + own * v
            self.rod(n, c0, p1, ends[i], [z0, z0 + flat_t], middle, width, neck, pin, centre)
            bar = f"{n}_bar"
            a, b = centre + v * (own - 1.6 * pin), centre + v * (edges[i] + hold)
            self.add(bar, "slider", bar_z, [self.plate(self.strip(a, b, bar_w), bar_z), self.drum(p1, pin, [bar_z[1] - .1, z0 + flat_t * PIN])],
                     pivot=p1, material=n, why=f"{n} ends on {w['on']} in the picture; a bar has to reach into {w.get('into') or 'the frame'}")
            self.joints[bar].update(type="slide", parent=w["on"], axis=self.way([*v, 0]), range=[-float(back[i]) * 1.05, .1])
            # A slot for the bar through the body of the door, open in front only where its pin travels.
            slot = self.strip(centre + v * (own - back[i] - 2.6 * pin - g), centre + v * (edges[i] + bar_w), bar_w + 2 * g)
            self.cut(w["on"], self.plate(slot, [bar_z[0] - g, bar_z[1] + g / 2]),
                     self.plate(self.strip(centre + v * (own - back[i] - pin - g), p1 + v * (pin + g), 2 * pin + 2 * g), [bar_z[1] - .1, base["z"][1] + 1]))
            if into is not None:
                self.cut(w["into"], self.plate(self.strip(centre + v * (edges[i] - bar_w), centre + v * (edges[i] + hold + 2 * g), bar_w + 2 * g), [bar_z[0] - g, bar_z[1] + g]))
            self.rods.append(dict(part=n, a=w["part"], a_at=self.point(c0, z0), b=bar, b_at=self.point(p1, z0), axis=[0, -1, 0]))
            moves += [n, bar]
        self.controls.insert(0, dict(id=w["part"], joint=w["part"], range=[0, float(turn)], moves=moves))

    def rod(self, name, c0, p1, end, z, middle, width, neck, pin, centre):
        """Flat round its inner pin, then as thick and as shaped as it is drawn."""
        p = self.seen[name]
        way = (end - c0) / np.linalg.norm(end - c0)
        start = c0 + way * min(1.4 * width + 2 * pin, .5 * np.linalg.norm(p1 - c0))
        eye = neck * .5 + pin * .4
        solids = [self.plate(self.strip(c0, p1, neck), z), self.drum(c0, eye, z)]
        shaped = self.turned(name, start, end, middle) or self.sections(name, middle)
        solids += shaped or [self.bar_along(start, end - way * width / 2, width / 2, middle),
                  dict(type="ball", at=[*(end - way * width / 2).tolist(), float(middle)], radius=float(width / 2))]
        if "outline" in p and not shaped:
            # What is wider than the rod itself: a sleeve, a blade, a knob.
            wide = self.area(name) - self.flat(self.strip(centre, end + way * width, width * 1.1))
            whole = self.area(name) ^ self.flat(self.strip(start, end + way * width, width * 4))
            if wide.area() > .1 * width * width:
                solids.append(self.plate(self.outer(whole.simplify(.02 * width)), [middle - width * .45, middle + width * .45], .12 * width))
        self.add(name, "rod", [middle - width / 2, middle + width / 2], solids, pivot=c0)
        self.cut(name, self.drum(c0, pin + self.gap / 3, [z[0] - width, z[0] + (z[1] - z[0]) * PIN + self.gap / 3]), self.drum(p1, pin + self.gap / 3, [z[0] - 3 * width, z[0] + (z[1] - z[0]) * PIN + self.gap / 3]))

    def alike(self, names, centre):
        """Rods of one length round a wheel are one and the same part: they share the middle of their measured profiles."""
        out, rows = {n: {} for n in names}, {}
        for n in names:
            p = self.seen[n]
            if len(p.get("profile", [])) > 1:
                d = np.linalg.norm(self.many(p["line"]) - centre, axis=1)
                q = np.array(sorted(p["profile"], key=lambda q: q[0]))
                long = np.linalg.norm(np.subtract(*p["line"]))
                # Counted from the outer end, which every picture of a rod shows.
                rows[n] = (q if d[1] < d[0] else np.stack([long - q[::-1, 0], q[::-1, 1]], 1)), float(d.max() / self.k), d[1] < d[0], long
        for n, (own, far, first, long) in rows.items():
            like = [q for q, other, _, _ in rows.values() if abs(other - far) < .1 * far]
            if len(like) < 2:
                continue
            s = np.linspace(max(q[0, 0] for q in like), min(q[-1, 0] for q in like), 32)
            q = np.stack([s, np.median([np.interp(s, *q.T) for q in like], axis=0)], 1)
            out[n] = dict(profile=(q if first else np.stack([long - q[::-1, 0], q[::-1, 1]], 1)).tolist())
        return out

    def turned(self, name, start, end, middle):
        """A round part from its measured profile, between two places on its line."""
        p = self.seen[name]
        if len(p.get("profile", [])) < 2:
            return []
        a, b = self.many(p["line"])
        way = (b - a) / np.linalg.norm(b - a)
        rows = np.array(sorted(p["profile"], key=lambda q: q[0])) * self.k
        low, high = sorted([(start - a) @ way, (end - a) @ way])
        low, high = max(low, rows[0, 0]), min(high, rows[-1, 0])
        if high - low < self.gap:
            return []
        keep = rows[(rows[:, 0] > low) & (rows[:, 0] < high)]
        at = lambda s: [s, float(np.interp(s, *rows.T))]
        rows = np.array([at(low), *keep.tolist(), at(high)])
        ring = [[0, low], *[[max(r, .02), s] for s, r in rows], [0, high]]
        return [dict(type="lathe", profile=np.round(ring, 4).tolist(), at=[*a.tolist(), float(middle)], axis=[*way.tolist(), 0.])]

    def hand_wheel(self, name, p, centre, hub_z, shaft):
        r, rim = p["circle"][2] * self.k, p.get("rim", p["circle"][2] * .15) * self.k
        hub, zm = p.get("hub", p["circle"][2] * .25) * self.k, hub_z[0] + rim / 2 + self.gap
        spoke = p.get("spoke_width", p.get("rim", 6) * .7) * self.k / 2
        solids = [dict(type="ring", radius=r - rim / 2, wire=rim / 2, at=[*centre.tolist(), float(zm)])]
        for a in np.radians(p.get("spokes", [])):
            way = np.array([np.cos(a), np.sin(a)])
            solids.append(self.bar_along(centre + way * hub * .5, centre + way * (r - rim / 2), spoke, zm))
        solids += [self.drum(centre, hub, hub_z), self.drum(centre, hub * .5, [hub_z[1] - .1, hub_z[1] + .15 * hub]), dict(self.drum(centre, shaft + .02, [hub_z[0] - 1, hub_z[1]]), cut=True)]
        self.add(name, p["kind"], [hub_z[0], hub_z[1]], solids, pivot=centre)

    def small(self):
        """Rows of bolts and rivets sit on the surface they are drawn on. One that a moving part would touch is left out."""
        for name, p in self.seen.items():
            if "row" not in p or "own" in self.parts.get(name, {}):
                continue
            holder = self.carrier(name)
            if holder not in self.parts:
                holder = next((n for n in self.seen if n in self.parts and holder in (n, f"{n}")), None) or self.leaf_of(holder)
            r = p["circle"][2] * self.k
            tops = self.parts[holder]["more"].get("tops", [])
            rows, left = {}, 0
            blocked = [self.area(n) for n in self.seen if n in self.parts and n != holder and self.parts[n]["z"][1] > self.parts[holder]["z"][1]
                       and "row" not in self.seen[n]] + ([t[0] for t in tops] if self.carrier(name) in self.parts else [])
            leaves = [t for q in self.parts.values() for t in q["more"].get("tops", [])]
            for c in self.many(p["row"]):
                dot = simple.kernel().CrossSection.circle(r * 1.1, 16).translate(c.tolist())
                on_leaf = next((t[1] for t in leaves if (dot ^ t[0]).area() > .5 * dot.area()), None)
                if self.carrier(name) in self.parts and (on_leaf is not None or any((dot ^ b).area() > 1e-6 for b in blocked + [t[0] for t in leaves])):
                    left += 1
                    continue
                z = on_leaf if on_leaf is not None else min((q[1] for q in self.parts[holder]["more"].get("steps", []) if (dot ^ q[0]).area() > .5 * dot.area()), default=self.parts[holder]["z"][1])
                rows.setdefault(round(z, 4), []).append(c)
            if left:
                self.notes.append(f"{name}: {left} left out, another part lies over them")
            if not rows:
                continue
            dome = [[0, 0], *[[r * np.cos(t), .6 * r * np.sin(t)] for t in np.linspace(0, np.pi / 2, 8)]]
            solids = [dict(type="lathe", profile=np.round(dome, 4).tolist(), places=[[*c.tolist(), z] for c in spots]) for z, spots in rows.items()]
            z = max(rows)
            self.add(name, p["kind"], [z, z + .6 * r], solids, note="One node: they never move against each other.")
            self.joints[name].update(parent=holder)

    def leaf_of(self, hinge):
        """What is fixed on a hinge leaf goes with the part that swings."""
        for w in self.works_of("hinged"):
            if self.near_axis(hinge, w):
                return w["part"]
        raise ValueError(f"nothing carries {hinge}")

    def order(self):
        """first: the others wait until this control has gone its way."""
        for w in self.works_of("first"):
            own = next((c for c in self.controls if c["id"] == w["part"]), None)
            if own is None:
                raise ValueError(f"first: {w['part']} is not moved by hand")
            for n in w["with"]:
                self.locks.append(dict(joint=n, held=0, until=dict(joint=own["joint"], min=own["range"][1] * .99)))
        rank = {c["id"]: 0 for c in self.controls}
        for w in self.works_of("first"):
            for n in w["with"]:
                rank[n] = max(rank.get(n, 0), rank[w["part"]] + 1)
        self.controls.sort(key=lambda c: rank[c["id"]])

    def cycle(self):
        """Each control goes out in its turn and they come back the other way round. 1 to 3 s each, by the way they go."""
        keys, t, now = [dict(t=0, **{c["id"]: 0 for c in self.controls})], 0., {c["id"]: 0 for c in self.controls}
        for c, end in [*((c, c["range"][1]) for c in self.controls), *((c, 0) for c in reversed(self.controls))]:
            travel = abs(end - now[c["id"]])
            keys.append(dict(t=round(t + .2, 2), **now))
            t += .2 + float(np.clip(travel / 45, 1, 3))
            now[c["id"]] = end
            keys.append(dict(t=round(t, 2), **now))
        return dict(seconds=keys[-1]["t"], fps=24, keys=keys)

    def point(self, p, z):
        return [round(float(p[0]), 4), round(-float(z), 4), round(float(p[1]), 4)]

    @staticmethod
    def way(v):
        return [float(v[0]), -float(v[2]), float(v[1])]

    def material(self, name, table):
        p = self.seen.get(name)
        if p is None:
            table.setdefault("steel", dict(color="#8E9194", metallic=1, roughness=.35))
            return "steel"
        if not hasattr(self, "_looks"):
            from . import paint
            self._looks = paint.looks(self.r, self.folder)
        if name in self._looks:
            key, spec = self._looks[name]
            table.setdefault(key, dict(spec))
            return key
        key = f"{'metal' if p.get('metal') else 'paint'}_{p['color'].lstrip('#').lower()}"
        color = p["color"]
        if p.get("metal"):
            # Metal shows its surroundings, mostly darker than itself: keep the hue and lift it to what clean metal throws back.
            raw = (np.array([int(color[i:i + 2], 16) for i in (1, 3, 5)]) / 255) ** 2.2
            color = "#" + "".join(f"{round(255 * float(v) ** (1 / 2.2)):02X}" for v in raw * max(1, .6 / max(raw.max(), .01)))
        table.setdefault(key, dict(color=color, metallic=1 if p.get("metal") else .1, roughness=.35 if p.get("metal") else .5))
        return key

    @staticmethod
    def local(s, c):
        """A solid from front coordinates to the frame of a part with its pivot at c."""
        s = dict(s)
        if "at" in s:
            s["at"] = [round(s["at"][0] - c[0], 4), round(s["at"][1] - c[1], 4), *s["at"][2:]]
        elif "outline" in s:
            s["outline"] = np.round(np.array(s["outline"]) - c, 3).tolist()
            if s.get("holes"):
                s["holes"] = [np.round(np.array(h) - c, 3).tolist() for h in s["holes"]]
        elif "sections" in s:
            s["sections"] = [dict(q, at=[round(q["at"][0] - c[0], 4), round(q["at"][1] - c[1], 4), q["at"][2]]) for q in s["sections"]]
        elif "places" in s:
            s["places"] = [[round(q[0] - c[0], 3), round(q[1] - c[1], 3), *q[2:]] for q in s["places"]]
        elif "path" in s:
            s["path"] = [[round(q[0] - c[0], 4), round(q[1] - c[1], 4), q[2]] for q in s["path"]]
        return s

    def write(self):
        table, parts = {}, []
        for name, p in self.parts.items():
            c = p["pivot"]
            solids = [dict(s) if "own" in p else self.local(s, c) for s in p["solids"]]
            row = dict(id=name, kind=p["kind"], **(p.get("own") or dict(at=self.point(c, 0), axis=[0, -1, 0])), material=self.material(p["material"] or name, table), shape=dict(solids=solids))
            if p["more"].get("room"):
                row["room"] = p["more"]["room"]
            if p.get("group"):
                row["group"] = p["group"]
            why = [t for t in (p["why"], *self.seen.get(name, {}).get("assumed", [])) if t]
            if why:
                row["assumed"] = "; ".join(why)
            elif name in self.seen and "depth" in self.seen[name] and "side" not in self.seen[name] and self.seen[name]["depth"]["trust"] >= TRUST:
                row["note"] = f"Depth from: {self.seen[name]['depth']['source']}, trust {self.seen[name]['depth']['trust']}."
            elif name in self.seen and "side" not in self.seen[name]:
                row["note"] = "Depth by rule: no picture shows it from the side."
            if p["more"].get("note"):
                row["note"] = p["more"]["note"]
            if name in self.seen:
                row["seen"] = [dict(picture=next(n for n, q in self.r["pictures"].items() if q["view"] == "front"), **({"mask": self.seen[name]["mask"]} if "mask" in self.seen[name] else {}))]
            parts.append(row)
        pictures = {n: dict(q, **(dict(mm_per_px=self.k, origin_px=[float(v) for v in self.origin]) if q["view"] == "front" else {})) for n, q in self.r["pictures"].items()}
        # A picture drawn from a little above or from near is compared from there, not straight from the front.
        rounds = self.round.camera() if self.round else []
        for q in pictures.values():
            q.pop("camera", None)
            if self.camera and q["view"] == "front":
                q["camera"] = self.camera
            if rounds and q["view"] == "front":
                q["rounds"] = rounds
        m = dict(format="artpipe.machine/1", name=self.r["name"], units="mm", scale=dict(what=self.r["scale"]["what"], mm=self.r["scale"]["mm"]),
                 pictures=pictures, materials=table, parts=parts, joints=[j for n, j in self.joints.items() if not any(r["part"] == n for r in self.rods)],
                 links=self.links, rods=self.rods, locks=self.locks, controls=self.controls, cycle=self.timing or self.cycle())
        return m


def from_reading(path):
    """machine.json and the rules' remarks from a reading.json."""
    path = Path(path)
    w = Works(json.loads(path.read_text(encoding="utf-8")), path.parent)
    m = json.loads(json.dumps(w.build(), default=float))
    wrong = model.faults(m)
    if wrong:
        raise ValueError("; ".join(wrong[:12]))
    from . import paint
    known = {p["id"]: p for p in m["parts"]}
    for name, row in paint.marks(w.r, w.folder, getattr(w, "_looks", {})).items():
        if name in known:
            known[name]["marks"] = row
    return m, w.notes
