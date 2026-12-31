"""Move a machine: from the controls to the place of every part at every moment. Numbers only."""
import numpy as np

from . import model

SIZE = {"turn": 1, "slide": 1, "screw": 1, "turn_slide": 2, "ball": 3, "fixed": 0}


def soft_curve(xs, ys, periodic):
    """Slopes for a cubic curve through the pairs that never overshoots them."""
    h, d = np.diff(xs), np.diff(ys) / np.diff(xs)
    slope = np.zeros(len(xs))
    if len(xs) > 2:
        w1, w2 = 2 * h[1:] + h[:-1], h[1:] + 2 * h[:-1]
        same = d[:-1] * d[1:] > 0
        slope[1:-1][same] = ((w1 + w2)[same] / (w1[same] / d[:-1][same] + w2[same] / d[1:][same]))
    if periodic and d[0] * d[-1] > 0:
        slope[0] = slope[-1] = 2 * d[0] * d[-1] / (d[0] + d[-1])
    return slope


def follow(link):
    """The driven value as a function of the driving one."""
    xs, ys = np.array(link["table"], float).T
    period, step = link.get("period"), link.get("step", 0)
    if period:
        if xs[-1] - xs[0] > period + 1e-9:
            raise ValueError(f"follow {link['a']} to {link['b']}: the table is longer than its period")
        if xs[-1] - xs[0] < period - 1e-9:
            xs, ys = np.append(xs, xs[0] + period), np.append(ys, ys[0] + step)
        elif abs(ys[-1] - ys[0] - step) > 1e-6:
            raise ValueError(f"follow {link['a']} to {link['b']}: the last pair must be the first plus step")
    slope = soft_curve(xs, ys, bool(period)) if link.get("smooth") else None

    def value(a):
        turns = np.floor((a - xs[0]) / period) if period else 0
        a = a - turns * period if period else min(max(a, xs[0]), xs[-1])
        if slope is None:
            return float(np.interp(a, xs, ys) + turns * step)
        i = int(np.clip(np.searchsorted(xs, a, "right") - 1, 0, len(xs) - 2))
        h = xs[i + 1] - xs[i]
        t = (a - xs[i]) / h
        return float((1 + 2 * t) * (1 - t) ** 2 * ys[i] + t * (1 - t) ** 2 * h * slope[i]
                     + t * t * (3 - 2 * t) * ys[i + 1] + t * t * (t - 1) * h * slope[i + 1] + turns * step)
    return value


def motion(joint, q):
    """How the joint moves its part away from the pictured state, in machine coordinates."""
    out, kind = np.eye(4), joint["type"]
    if kind == "fixed":
        return out
    axis, at = model.unit(joint["axis"]), np.asarray(joint["at"], float)
    if kind == "slide":
        out[:3, 3] = axis * q[0]
        return out
    if kind == "ball":
        angle = np.linalg.norm(q)
        turn = model.spin(q, angle) if angle > 1e-12 else np.eye(3)
    else:
        turn = model.spin(axis, q[0])
    out[:3, :3], out[:3, 3] = turn, at - turn @ at
    if kind == "screw":
        out[:3, 3] += axis * joint["lead"] * q[0] / 360
    elif kind == "turn_slide":
        out[:3, 3] += axis * q[1]
    return out


class Machine:
    def __init__(self, m):
        self.m, self.joints, self.pins = m, model.joints(m), model.pins(m)
        self.order = []
        while len(self.order) < len(self.joints):
            self.order += [n for n, j in self.joints.items() if n not in self.order and (j["parent"] == "ground" or j["parent"] in self.order)]
        self.linear, self.curves, self.ratchets = [], [], []
        for k in m.get("links", []):
            if k["type"] in ("gear", "rack", "ratio"):
                self.linear.append(self._linear(k))
            elif k["type"] == "follow":
                self.curves.append((k["a"], k["b"], follow(k)))
            elif k["type"] == "ratchet":
                self.ratchets.append(k)
        self.springs = [k for k in m.get("links", []) if k["type"] == "spring"]
        size = [np.linalg.norm(np.subtract(p["at"], m["parts"][0]["at"])) for p in m["parts"]]
        self.arm = max(max(size), 1.) / 2
        self.q = {n: np.zeros(SIZE[j["type"]]) for n, j in self.joints.items()}
        self.clicks = {}
        self.moves_rods()

    def moves_rods(self):
        """The parts between a pin and the ground: only their joints can close it."""
        def line(name):
            while name != "ground":
                yield name
                name = self.joints[name]["parent"]
        self.chain = [set(line(p["a"])) ^ set(line(p["b"])) for p in self.pins]

    def _linear(self, k):
        """b = ratio*a + offset + rest*carrier"""
        carrier = 0.
        if k["type"] == "gear":
            ratio = model.gear_ratio(self.m, k)
            if k.get("carrier"):
                ratio, carrier = self._planet(k, ratio)
        elif k["type"] == "rack" and "ratio" not in k:
            ratio = np.pi * k["module"] * abs(k["teeth"][0]) / 360
        else:
            ratio = k["ratio"]
        return k["a"], k["b"], ratio, k.get("offset", 0.), k.get("carrier"), carrier

    def _planet(self, k, ratio):
        """A wheel that hangs on the arm counts its turns from the arm, one that does not counts from the ground."""
        def on_arm(name):
            while name != "ground":
                name = self.joints[name]["parent"]
                if name == k["carrier"]:
                    return True
            return False
        arm = model.unit(self.joints[k["carrier"]]["axis"])
        side = {e: 0. if on_arm(k[e]) else float(np.sign(model.unit(self.joints[k[e]]["axis"]) @ arm)) for e in "ab"}
        return ratio, side["b"] - ratio * side["a"]

    def places(self, q=None):
        q, out = self.q if q is None else q, {"ground": np.eye(4)}
        for name in self.order:
            j = self.joints[name]
            if j.get("upright"):
                # What hangs turns back by as much as its carrier has turned.
                axis, turned = model.unit(j["axis"]), out[j["parent"]][:3, :3]
                side = model.unit(np.cross(axis, [0, 0, 1.] if abs(axis[2]) < .9 else [1., 0, 0]))
                q[name] = np.array([-float(np.degrees(np.arctan2(np.cross(side, turned @ side) @ axis, side @ (turned @ side))))])
            out[name] = out[j["parent"]] @ motion(j, q[name])
        return out

    def _gaps(self, q, pins):
        at = self.places(q)
        return np.concatenate([(at[p["a"]] @ [*p["at"], 1] - at[p["b"]] @ [*p["at"], 1])[:3] for p in pins])

    def _spread(self, q, known):
        """Carry known values along wheels, levers and cams."""
        moved = True
        while moved:
            moved = False
            for a, b, ratio, offset, arm, share in self.linear:
                if arm and arm not in known:
                    continue
                extra = offset + (share * q[arm][0] if arm else 0)
                if a in known and b not in known:
                    q[b] = np.array([ratio * q[a][0] + extra])
                    known.add(b)
                    moved = True
                elif b in known and a not in known and ratio:
                    q[a] = np.array([(q[b][0] - extra) / ratio])
                    known.add(a)
                    moved = True
            for a, b, curve in self.curves:
                if a in known and b not in known:
                    q[b] = np.array([curve(q[a][0])])
                    known.add(b)
                    moved = True
            for k in self.ratchets:
                if k["a"] in known and k["b"] not in known:
                    q[k["b"]] = np.array([self._click(k, q[k["a"]][0])])
                    known.add(k["b"])
                    moved = True

    def _click(self, k, a):
        """The wheel goes with the driver one way and stays the other way, by whole teeth."""
        way = -1. if k.get("ratio", 1) < 0 else 1.
        pitch, key = 360 / abs(k["teeth"][1]), (k["a"], k["b"])
        last, hold = self.clicks.get(key, (0., 0.))
        a = way * a
        if a < last:
            hold_teeth = np.floor((hold - a) / pitch + 1e-9)
            offset = hold_teeth * pitch
        else:
            offset = np.floor((hold - last) / pitch + 1e-9) * pitch
            hold = max(hold, a + offset)
        self.next_clicks[key] = (a, hold)
        return way * hold

    def _close(self, q, known):
        """Close loops one group at a time, by Newton steps from the last state."""
        open_pins = list(range(len(self.pins)))
        while open_pins:
            free = {i: {n for n in self.chain[i] if SIZE[self.joints[n]["type"]] and n not in known} for i in open_pins}
            # Pins that share a loose joint belong together. The smallest group first, so that later ones may build on it.
            groups = []
            for i in open_pins:
                near = [g for g in groups if g[1] & free[i]]
                groups = [g for g in groups if g not in near] + [({i}.union(*(g[0] for g in near)), free[i].union(*(g[1] for g in near)))]
            before = set(known)
            for index, names in groups:
                names = sorted(names)
                if names:
                    self._newton(q, [self.pins[i] for i in sorted(index)], names)
                    known.update(names)
            self._spread(q, known)
            open_pins = []
            if known == before:
                break

    def _newton(self, q, pins, names):
        scale = {n: np.array([1. if self.joints[n]["type"] == "slide" or i == 1 and self.joints[n]["type"] == "turn_slide"
                              else np.degrees(1 / self.arm) for i in range(len(q[n]))]) for n in names}
        gap = self._gaps(q, pins)
        for _ in range(40):
            if np.abs(gap).max() < 1e-7:
                return
            columns, slots = [], []
            for n in names:
                for i in range(len(q[n])):
                    trial = dict(q)
                    trial[n] = q[n].copy()
                    trial[n][i] += 1e-4 * scale[n][i]
                    columns.append((self._gaps(trial, pins) - gap) / 1e-4)
                    slots.append((n, i))
            step = np.linalg.lstsq(np.stack(columns, 1), -gap, rcond=1e-7)[0]
            step *= min(1., .3 * self.arm / max(np.abs(step).max(), 1e-12))
            for part in (1., .5, .25, .1, .03):
                trial = {n: v.copy() for n, v in q.items()}
                for (n, i), v in zip(slots, step):
                    trial[n][i] += part * v * scale[n][i]
                new = self._gaps(trial, pins)
                if np.linalg.norm(new) < np.linalg.norm(gap):
                    break
            else:
                return
            q.update(trial)
            gap = new

    def pose(self, controls):
        """Set the controls, in small steps where they jump, and return the joint values."""
        ends = {c["id"]: c["joint"] for c in self.m["controls"]}
        start = {c: self.q[j][0] for c, j in ends.items()}
        target = {c: controls.get(c, start[c]) for c in ends}
        kinds = {c: self.joints[j]["type"] for c, j in ends.items()}
        jump = max([abs(target[c] - start[c]) / (self.arm / 20 if kinds[c] == "slide" else 3.) for c in ends], default=0)
        steps = max(1, int(np.ceil(jump))) if self.pins else 1
        for i in range(1, steps + 1):
            self.held = self._step({c: start[c] + (target[c] - start[c]) * i / steps for c in ends}, ends)
        return self.q

    def _step(self, values, ends):
        held, q = {}, self.q
        for _ in range(len(self.m.get("locks", [])) + 1):
            q, known = {n: v.copy() for n, v in self.q.items()}, set()
            self.next_clicks = dict(self.clicks)
            for c, joint in ends.items():
                q[joint] = np.array([held.get(joint, values[c])])
                known.add(joint)
            self._spread(q, known)
            self._close(q, known)
            shut = [k for k in self.m.get("locks", []) if k["joint"] not in held and abs(q[k["joint"]][0] - k["held"]) > 1e-6
                    and not k["until"].get("min", -np.inf) - 1e-6 <= q[k["until"]["joint"]][0] <= k["until"].get("max", np.inf) + 1e-6]
            if not shut:
                break
            held.update({k["joint"]: k["held"] for k in shut})
        self.q, self.clicks = q, self.next_clicks
        return held

    def spring_places(self, at):
        """A spring keeps its two ends: where it lies and how long it is against its first length."""
        out = {}
        for k in self.springs:
            a0, b0 = np.asarray(k["at"], float), np.asarray(k["to"], float)
            a1, b1 = (at[k["a"]] @ [*a0, 1])[:3], (at[k["b"]] @ [*b0, 1])[:3]
            u, v = model.unit(b0 - a0), model.unit(b1 - a1)
            axis, cos = np.cross(u, v), u @ v
            sin = np.linalg.norm(axis)
            turn = model.spin(axis, np.degrees(np.arctan2(sin, cos))) if sin > 1e-12 else np.eye(3)
            place = np.eye(4)
            place[:3, :3], place[:3, 3] = turn, a1 - turn @ a0
            out[k["part"]] = (place, float(np.linalg.norm(b1 - a1) / np.linalg.norm(b0 - a0)))
        return out


def controls_at(m, t):
    """Control values at one moment of the cycle."""
    out, keys, ease = {}, m["cycle"]["keys"], m["cycle"].get("ease", "soft")
    for c in m["controls"]:
        ts, vs = [], []
        for k in keys:
            ts.append(k["t"])
            vs.append(k.get(c["id"], vs[-1] if vs else 0.))
        i = int(np.clip(np.searchsorted(ts, t, "right") - 1, 0, len(ts) - 2))
        u = np.clip((t - ts[i]) / (ts[i + 1] - ts[i]), 0, 1)
        out[c["id"]] = float(vs[i] + (vs[i + 1] - vs[i]) * (u * u * (3 - 2 * u) if ease == "soft" else u))
    return out


def run(m, frames=None):
    """One closed cycle. Places are 4x4 moves away from the pictured state, machine coordinates, mm."""
    seconds = m["cycle"]["seconds"]
    frames = frames or max(48, round(seconds * m["cycle"].get("fps", 24)))
    times = np.linspace(0, seconds, frames + 1)
    solver = Machine(m)
    names = [p["id"] for p in m["parts"]]
    places, values, stretch, gaps, held, sets = [], {n: [] for n in names}, {k["part"]: [] for k in solver.springs}, [], [], []
    for t in times:
        want = controls_at(m, t)
        q = solver.pose(want)
        at = solver.places()
        for name, (place, length) in solver.spring_places(at).items():
            at[name] = place
            stretch[name].append(length)
        places.append([at[n] for n in names])
        for n in names:
            values[n].append(q[n].tolist())
        gaps.append(np.abs(solver._gaps(q, solver.pins)).max() if solver.pins else 0.)
        held.append(solver.held)
        sets.append(want)
    return dict(times=times, names=names, places=np.array(places), values=values, stretch=stretch,
                pin_gap=np.array(gaps), held=held, controls=sets)


def alone(m, r, steps=24):
    """How far each control by itself moves each part, mm: it goes back one step of the cycle while the others stay."""
    out = {c["id"]: dict.fromkeys(r["names"], 0.) for c in m["controls"]}
    solver, sets, frames = Machine(m), r["controls"], {p["id"]: model.frame(p) for p in m["parts"]}
    every = max(1, (len(sets) - 1) // steps)
    for f in range(every, len(sets), every):
        solver.pose(sets[f - every])
        solver.pose(sets[f])
        q, clicks, now = solver.q, solver.clicks, solver.places()
        now.update({n: s[0] for n, s in solver.spring_places(now).items()})
        for control, moved in out.items():
            if abs(sets[f][control] - sets[f - every][control]) < 1e-9:
                continue
            solver.q, solver.clicks = {n: v.copy() for n, v in q.items()}, dict(clicks)
            solver.pose({**sets[f], control: sets[f - every][control]})
            then = solver.places()
            then.update({n: s[0] for n, s in solver.spring_places(then).items()})
            for name, frame in frames.items():
                # A point beside the origin, so that a turn on the spot counts too.
                points = frame @ np.array([[0, 0, 0, 1], [10, 0, 0, 1], [0, 0, 10, 1]]).T
                moved[name] = max(moved[name], float(np.abs((then[name] - now[name]) @ points).max()))
        solver.q, solver.clicks = q, clicks
    return out


def report(m, r):
    """What the numbers say about the movement alone, before any shape is looked at."""
    places, names, js = r["places"], r["names"], model.joints(m)
    index = {n: i for i, n in enumerate(names)}
    problems = []

    def at(part, frame, point):
        return point if part == "ground" else (places[frame, index[part]] @ [*point, 1])[:3]
    rods = []
    for rod in m.get("rods", []):
        lengths = [np.linalg.norm(np.subtract(at(rod["a"], f, rod["a_at"]), at(rod["b"], f, rod["b_at"]))) for f in range(len(places))]
        rest = float(np.linalg.norm(np.subtract(rod["a_at"], rod["b_at"])))
        error = float(np.abs(np.array(lengths) - rest).max())
        rods.append(dict(rod=rod["part"], length_mm=round(rest, 3), error_mm=round(error, 5)))
        if error > .1:
            problems.append(f"rod {rod['part']} changes its length by {error:.2f} mm")
    if r["pin_gap"].max() > .1:
        problems.append(f"a loop opens by {r['pin_gap'].max():.2f} mm")
    limits = []
    for name, j in js.items():
        if "range" in j and r["values"][name][0]:
            v = np.array(r["values"][name])[:, 0]
            limits.append(dict(joint=name, moved=[round(float(v.min()), 3), round(float(v.max()), 3)], range=j["range"]))
            if v.min() < j["range"][0] - 1e-3 or v.max() > j["range"][1] + 1e-3:
                problems.append(f"{name} runs from {v.min():.2f} to {v.max():.2f}, outside its range {j['range']}")
    loop = []
    for p in m["parts"]:
        f = model.frame(p)
        back = np.linalg.inv(places[0, index[p["id"]]] @ f) @ places[-1, index[p["id"]]] @ f
        away = float(np.linalg.norm(back[:3, 3]))
        tilt = float(np.degrees(np.arccos(np.clip(back[2, 2], -1, 1))))
        angle = float(np.degrees(np.arctan2(back[1, 0], back[0, 0])))
        pitch = 360 / p.get("symmetry", 1)
        angle = abs((angle + pitch / 2) % pitch - pitch / 2)
        if away > .01 or tilt > .05 or angle > .05:
            loop.append(dict(part=p["id"], away_mm=round(away, 3), angle_deg=round(max(angle, tilt), 3)))
    if loop:
        problems.append("the cycle does not close: " + ", ".join(row["part"] for row in loop[:8]))
    travel = {n: np.abs(places[:, i] - places[0, i]).max() for n, i in index.items()}
    moves = []
    for control, moved in alone(m, r).items():
        for name in next(c for c in m["controls"] if c["id"] == control).get("moves", []):
            moves.append(dict(control=control, part=name, moves=bool(moved[name] > .01)))
            if not moves[-1]["moves"]:
                problems.append(f"{control} does not move {name}")
    held = sorted({j for h in r["held"] for j in h})
    if held:
        problems.append("a lock held back " + ", ".join(held))
    still = [n for n, j in js.items() if j["type"] != "fixed" and travel[n] < 1e-6]
    if still:
        problems.append("never moves: " + ", ".join(still))
    return dict(frames=len(places) - 1, rods=rods, pin_gap_mm=round(float(r["pin_gap"].max()), 6), limits=limits,
                loop_open=loop, controls=moves, problems=problems)
