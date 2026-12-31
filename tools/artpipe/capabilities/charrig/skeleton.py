"""Common body with joints: load, move, name the poses. Angles are degrees, axes come from the figure's own joints."""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .picture import normals

SIDES = (("l", 1.0), ("r", -1.0))
FINGERS = ("index", "middle", "ring", "pinky")


def turn(axis, degrees):
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    t = np.radians(degrees)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(t) * k + (1 - np.cos(t)) * k @ k


def eased(pose, share):
    """The same pose, gone only a part of the way."""
    return {
        n: Rotation.from_rotvec(Rotation.from_matrix(m).as_rotvec() * share).as_matrix()
        for n, m in pose.items()
    }


def between(a, b):
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    s = np.linalg.norm(v)
    if s < 1e-9:
        return np.eye(3)
    return turn(v, np.degrees(np.arctan2(s, a @ b)))


class Body:
    """Points, quads, weights and joints of one figure."""

    hip = 112  # the farthest a pose bends the hips; hip_limit.py finds less for a big belly

    def __init__(self, points, faces, weights, names, heads, parents):
        self.points, self.weights, self.heads = (
            np.array(v, float) for v in (points, weights, heads)
        )
        self.faces, self.parents, self.names = (
            np.asarray(faces, int),
            np.array(parents, int),
            list(names),
        )
        self.at = {n: i for i, n in enumerate(self.names)}
        self.tris = np.concatenate([self.faces[:, [0, 1, 2]], self.faces[:, [0, 2, 3]]])
        self.order = []
        while len(self.order) < len(self.names):
            self.order += [
                j
                for j in range(len(self.names))
                if j not in self.order
                and (self.parents[j] < 0 or self.parents[j] in self.order)
            ]

    def head(self, name):
        return self.heads[self.at[name]]

    def matrices(self, local, root=None):
        """(joints, 3, 4) that carry rest points to the pose. local: name -> 3x3 in the parent's moved frame."""
        n = len(self.names)
        rot = np.zeros((n, 3, 3))
        pos = np.zeros((n, 3))
        for j in self.order:
            p = self.parents[j]
            r = local.get(self.names[j], np.eye(3))
            if p < 0:
                rot[j] = r
                pos[j] = self.heads[j] + (root if root is not None else 0)
            else:
                rot[j] = rot[p] @ r
                pos[j] = pos[p] + rot[p] @ (self.heads[j] - self.heads[p])
        return np.concatenate(
            [rot, (pos - np.einsum("jab,jb->ja", rot, self.heads))[..., None]], 2
        )

    def skin(self, m, points=None, weights=None):
        x = self.points if points is None else points
        w = self.weights if weights is None else weights
        t = np.tensordot(w, m, 1)
        return np.einsum("nab,nb->na", t[:, :, :3], x) + t[:, :, 3]


# ---- axes of one figure -------------------------------------------------------------------------------
def axes(b):
    """Hinge axis of every bending joint; a positive angle bends the way the joint really bends."""
    out = {}
    for s, sign in SIDES:

        def h(n):
            return b.head(f"{n}_{s}")

        along = h("hand") - h("lowerarm")
        along /= np.linalg.norm(along)
        across = h("index_01") - h("pinky_01")
        palm = np.cross(across, h("middle_01") - h("hand")) * sign
        palm /= np.linalg.norm(palm)
        # the palm looks to the thigh at rest; make sure of the sign with the curl of the fingers
        curl = sum(
            np.cross(h(f + "_02") - h(f + "_01"), h(f + "_03") - h(f + "_02"))
            for f in FINGERS
        )
        for f in FINGERS:
            d = h(f + "_02") - h(f + "_01")
            a = np.cross(d, np.cross(across, d))
            a = across - d * (across @ d) / (d @ d)
            a = a / np.linalg.norm(a) * np.sign(a @ curl)
            for k in "123":
                out[f"{f}_0{k}_{s}"] = a
        inside = np.cross(out[f"middle_01_{s}"], h("middle_02") - h("middle_01"))
        inside /= np.linalg.norm(inside)
        out[f"palm_{s}"] = inside
        d = h("thumb_03") - h("thumb_02")
        t = np.cross(d, inside)
        out[f"thumb_{s}"] = t / np.linalg.norm(t)
        up = h("lowerarm") - h("upperarm")
        up /= np.linalg.norm(up)
        # forearm comes forward: the hinge is square to the upper arm and to "forward"
        f = np.array([0, 0, 1.0])
        out[f"lowerarm_{s}"] = np.cross(up, f) / np.linalg.norm(np.cross(up, f))
        out[f"foreline_{s}"] = along
        out[f"upline_{s}"] = up
        out[f"calf_{s}"] = np.array([1.0, 0, 0])
        out[f"thigh_{s}"] = np.array([-1.0, 0, 0])
        out[f"foot_{s}"] = np.array([-1.0, 0, 0])
    return out


def arm(b, local, s, direction, clav=(0, 0), roll=0.0, elbow=0.0):
    """Upper arm points along direction (body frame), collar bone lifts/comes forward, roll about its own line."""
    sign = 1.0 if s == "l" else -1.0
    A = axes(b)
    c = turn([0, 1, 0], -sign * clav[1]) @ turn([0, 0, 1], sign * clav[0])
    local[f"clavicle_{s}"] = c
    d = np.asarray(direction, float) * [sign, 1, 1]
    up = A[f"upline_{s}"]
    local[f"upperarm_{s}"] = c.T @ (between(up, d) @ turn(up, sign * roll))
    if elbow:
        local[f"lowerarm_{s}"] = turn(A[f"lowerarm_{s}"], elbow)


def elbow_to(b, s, degrees):
    """The turn that leaves this bend in the elbow, whatever bend the figure stands with at rest."""
    p = [b.head(f"{n}_{s}") for n in ("upperarm", "lowerarm", "hand")]
    u, v = (x / np.linalg.norm(x) for x in (p[1] - p[0], p[2] - p[1]))
    line = axes(b)[f"lowerarm_{s}"]
    tried = np.arange(-120, 121)
    bend = np.degrees(
        np.arccos(np.clip([u @ (turn(line, e) @ v) for e in tried], -1, 1))
    )
    k = np.arange(bend.argmin(), len(tried))  # from straight on, only the way it folds
    return float(tried[k[np.abs(bend[k] - degrees).argmin()]])


def bent(b, f, n, s):
    """How far this finger joint is bent already at rest."""
    p = {
        "01": b.head(f"hand_{s}"),
        "02": b.head(f"{f}_01_{s}"),
        "03": b.head(f"{f}_02_{s}"),
    }[n]
    h = b.head(f"{f}_{n}_{s}")
    e = b.head(f"{f}_{int(n) + 1:02d}_{s}") if n != "03" else None
    if e is None:
        return bent(b, f, "02", s) * 0.7
    u, v = h - p, e - h
    return np.degrees(
        np.arccos(np.clip(u @ v / np.linalg.norm(u) / np.linalg.norm(v), -1, 1))
    )


def place(b, local, name):
    m = b.matrices(local)
    j = b.at[name]
    return m[j, :, :3] @ b.heads[j] + m[j, :, 3], m[j, :, :3]


FULL = (84.0, 102.0, 62.0)  # a closed finger, counted from straight


def fist(b, local, s, amount=1.0, spread=0.0):
    """Fingers roll up to a closed hand, the thumb lies over index and middle finger."""
    A = axes(b)
    fit = getattr(b, "curl", {})
    row = b.head(f"index_01_{s}") - b.head(f"pinky_01_{s}")

    def apart(f):
        """`spread`, with the sign that brings the end of this finger to the side of the thumb."""
        long = b.head(f"{f}_03_{s}") - b.head(f"{f}_01_{s}")
        return spread * np.sign(np.cross(A[f"palm_{s}"], long) @ row)

    def close(q, f, k, share):
        angles, beside = fit.get((f, s), (FULL, 0.0))
        fan = turn(
            A[f"palm_{s}"], beside * share + apart(f) * (1.5 - FINGERS.index(f))
        )
        for n, deg in zip(("01", "02", "03"), angles):
            r = turn(A[f"{f}_{n}_{s}"], (deg - bent(b, f, n, s)) * share)
            q[f"{f}_{n}_{s}"] = fan @ r if n == "01" else r

    for k, f in enumerate(FINGERS):
        close(local, f, k, amount)
    if spread:
        local[f"thumb_01_{s}"] = turn(A[f"palm_{s}"], apart("thumb") * 1.6)
    if not amount:
        return
    full = dict(local)
    for k, f in enumerate(FINGERS[:2]):
        close(full, f, k, 1.0)
    hand = place(b, full, f"hand_{s}")[1]
    out = hand @ A[f"palm_{s}"]
    t = A[f"thumb_{s}"]
    thumb, last = b.at[f"thumb_03_{s}"], b.head(f"thumb_03_{s}")
    tail = last + 0.75 * (last - b.head(f"thumb_02_{s}"))
    middle = {}
    for f in FINGERS[:2]:  # the outside of the second link, where the thumb lies
        p, q = place(b, full, f"{f}_02_{s}")[0], place(b, full, f"{f}_03_{s}")[0]
        away = out - (q - p) * (out @ (q - p)) / ((q - p) @ (q - p))
        middle[f] = (p + q) / 2, away / np.linalg.norm(away)
    thick = girth(b, f"thumb_03_{s}") + girth(b, f"middle_02_{s}")
    ends = [middle[f][0] + middle[f][1] * 0.95 * thick for f in FINGERS[:2]]
    goals = np.array([ends[1], ends[0] + 0.15 * (ends[0] - ends[1])])
    unit = np.linalg.norm(tail - last)

    def bones(v):
        first = v[:3] + 1e-9
        return {
            f"thumb_01_{s}": turn(first, np.degrees(np.linalg.norm(first))),
            f"thumb_02_{s}": turn(t, np.degrees(v[3])),
            f"thumb_03_{s}": turn(t, np.degrees(v[4])),
        }

    def miss(v):
        m = b.matrices({**full, **bones(v)})[thumb]
        there = np.array([tail, last]) @ m[:, :3].T + m[:, 3]
        return np.r_[
            ((there - goals) / unit * [[2.5], [1.5]]).ravel(),
            v[:3] * 0.12,
            (v[3:] - 0.4) * 0.1,
        ]

    tries = [
        least_squares(
            miss,
            np.r_[start, 0.3, 0.3],
            bounds=([-1.5] * 3 + [-0.2] * 2, [1.5] * 3 + [1.1, 1.3]),
        )
        for start in np.vstack([np.zeros(3), 0.6 * np.eye(3), -0.6 * np.eye(3)])
    ]
    local.update(bones(min(tries, key=lambda r: r.cost).x * amount))


def girth(b, name):
    """Half the thickness of one link: middle distance of its skin from its line."""
    j = b.at[name]
    own = b.points[b.weights[:, j] > 0.8]
    after = [k for k, p in enumerate(b.parents) if p == j]
    d = b.heads[after[0]] - b.heads[j] if after else b.heads[j] - b.heads[b.parents[j]]
    d = d / np.linalg.norm(d)
    if len(own) < 6:
        own = b.points[b.weights[:, j] > 0.4]
    return float(np.median(np.linalg.norm(np.cross(own - b.heads[j], d), axis=1)))


def fit_curl(b):
    """How far each joint of a finger closes on this figure's own hand, and its turn towards the middle finger.

    The fingers lie side by side, and the last two links press only a little into the palm."""
    b.curl = {}
    n = normals(b.points, b.tris)
    for s, _ in SIDES:
        A = axes(b)
        up = A[f"palm_{s}"]
        palm = (b.weights[:, b.at[f"hand_{s}"]] > 0.5) & (n @ up > 0.3)
        v, out = b.points[palm], n[palm]

        def flat(f):
            d = b.head(f"{f}_02_{s}") - b.head(f"{f}_01_{s}")
            d = d - up * (d @ up)
            return d / np.linalg.norm(d)

        for f in FINGERS:
            one, two = flat(f), flat("middle")
            beside = 1.15 * np.degrees(np.arctan2(np.cross(one, two) @ up, one @ two))
            fan, a = turn(up, beside), A[f"{f}_01_{s}"]
            h = [b.head(f"{f}_0{k}_{s}") for k in (1, 2, 3)]
            h.append(h[2] + 0.75 * (h[2] - h[1]))
            r = girth(b, f"{f}_03_{s}")
            rest = [bent(b, f, k, s) for k in ("01", "02", "03")]

            def miss(angles):
                # every joint turns about the same line, so the links lie in one plane
                line, R, p = [], fan, h[0]
                for k in range(3):
                    R = R @ turn(a, angles[k] - rest[k])
                    q = p + R @ (h[k + 1] - h[k])
                    if k:
                        line.append(p + np.linspace(0.2, 1, 5)[:, None] * (q - p))
                    p = q
                line = np.concatenate(line)
                D = np.linalg.norm(line[:, None] - v, axis=2)
                i = D.argmin(1)
                deep = 0.4 * r - ((line - v[i]) * out[i]).sum(1)
                deep = np.where(D.min(1) < 6 * r, deep, 0)
                return np.r_[
                    (angles - FULL) / [40, 25, 25], 1.5 * np.maximum(deep, 0) / r
                ]

            found = least_squares(
                miss,
                np.array(FULL) * 0.85,
                bounds=(np.array(FULL) * 0.4, np.array(FULL) * 1.12),
                diff_step=0.02,
            )
            b.curl[(f, s)] = tuple(float(x) for x in found.x.round(1)), float(beside)


def back(local, bend=0, side=0, twist=0, names=("spine_01", "spine_02", "spine_03")):
    for n in names:
        k = 1 / len(names)
        local[n] = (
            turn([0, 1, 0], twist * k)
            @ turn([0, 0, 1], side * k)
            @ turn([1, 0, 0], bend * k)
        )


def leg(b, local, s, hip=0, knee=0, foot=0, out=0):
    sign = 1 if s == "l" else -1
    local[f"thigh_{s}"] = (
        turn([0, 1, 0], sign * out) @ turn([-1, 0, 0], hip) if hip or out else np.eye(3)
    )
    local[f"calf_{s}"] = turn([1, 0, 0], knee)
    local[f"foot_{s}"] = turn([-1, 0, 0], foot)


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def step(b, q, s, phase, more=0.0):
    """One leg of the walk. Phase 0: the heel lands. 0.6: the toes leave the ground. more: further bend of the knee."""
    hip = 6 + 21 * np.cos(2 * np.pi * phase)
    knee = 8 + 46 * max(0.0, np.sin(2 * np.pi * phase + np.pi * 1.1)) ** 1.5 + more
    lands = 14 * (1 - smooth(phase / 0.12) + smooth((phase - 0.8) / 0.15))
    rises = 34 * smooth((phase - 0.4) / 0.2) * (1 - smooth((phase - 0.62) / 0.2))
    leg(b, q, s, hip=hip, knee=knee)
    # the ankle holds the sole at its angle to the ground as far as it can bend
    q[f"foot_{s}"] = turn([-1, 0, 0], np.clip(lands - rises - hip + knee, -30, 34))
    q[f"ball_{s}"] = turn([-1, 0, 0], 0.8 * rises)


def lowest(b, q, s):
    return b.skin(b.matrices(q), *foot(b, s))[:, 1].min()


def foot(b, s):
    if not hasattr(b, "feet"):
        own = {s: b.weights[:, [b.at[f"foot_{s}"], b.at[f"ball_{s}"]]].sum(1) > 0.9 for s, _ in SIDES}
        b.feet = {s: (b.points[i], b.weights[i]) for s, i in own.items()}
    return b.feet[s]


def walk(b, t):
    """One step cycle, t from 0 to 1: legs, arms and trunk against each other."""
    q = {}
    w = 2 * np.pi * t
    back(q, 3, 0, -9 * np.cos(w))
    q["pelvis"] = turn([0, 1, 0], 5 * np.cos(w))
    q["neck_01"] = turn([0, 1, 0], 4 * np.cos(w))
    phase = {"l": t % 1, "r": (t + 0.5) % 1}
    for s, p in (("l", 0.0), ("r", np.pi)):
        step(b, q, s, phase[s])
        arm(
            b,
            q,
            s,
            (0.16, -1, 0.42 * np.cos(w + p + np.pi)),
            elbow=elbow_to(b, s, 24 + 8 * np.cos(w + p + np.pi)),
        )
        fist(b, q, s, 0.25)
    for s, o in (("l", "r"), ("r", "l")):
        # The foot in front carries from the moment its heel lands: the knee behind bends until it does.
        share = smooth((phase[s] - 0.85) / 0.15) if phase[s] >= 0.5 else 1.0
        gap = lowest(b, q, s) - lowest(b, q, o)
        if share <= 0 or gap <= 0:
            continue
        low, high = 0.0, 70.0
        for _ in range(12):
            more = (low + high) / 2
            step(b, q, o, phase[o], more)
            if lowest(b, q, s) - lowest(b, q, o) > gap * (1 - share):
                low = more
            else:
                high = more
    return q


def ground(b, q):
    """How far the figure must sink or rise so that its lowest foot point stands at 0."""
    if not hasattr(b, "soles"):
        b.soles = np.flatnonzero(
            b.weights[
                :, [b.at[f"{n}_{s}"] for n in ("foot", "ball") for s in "lr"]
            ].sum(1)
            > 0.9
        )
    i = b.soles
    return (
        b.points[i, 1].min()
        - b.skin(b.matrices(q), b.points[i], b.weights[i])[:, 1].min()
    )


# both arms held out to the front: height of the direction, lift and turn of the collar bone
REACHES = {"arms forward": (0, (6, 14)), "squat": (-0.05, (4, 12))}
APART = 0.02  # metres that must lie between the two hands


def reach(b, q, s, name, degrees=None):
    if degrees is None:
        degrees = getattr(b, "open", {}).get(name, 3)
    high, collar = REACHES[name]
    arm(b, q, s, (np.tan(np.radians(degrees)), high, 1), collar)


def fit_reach(b, most=30):
    """How far the arms open in these poses, in degrees from straight ahead, until the hands of this figure pass each other."""
    b.open = {}
    hands = []
    for s, _ in SIDES:
        own = [
            k
            for k, n in enumerate(b.names)
            if n.endswith("_" + s) and n.startswith(("hand", "thumb", *FINGERS))
        ]
        hands.append(b.weights[:, own].sum(1) > 0.5)
    for name in REACHES:
        degrees = most
        for degrees in range(3, most + 1):
            q = {}
            for s, _ in SIDES:
                reach(b, q, s, name, degrees)
            x = b.skin(b.matrices(q))
            if cKDTree(x[hands[0]]).query(x[hands[1]])[0].min() >= APART:
                break
        b.open[name] = degrees


def poses(b):
    P = {}

    def new(name):
        P[name] = {}
        return P[name]

    new("rest")
    q = new("arms side")
    for s, _ in SIDES:
        arm(b, q, s, (1, 0, 0), (6, 0))
    q = new("arms up")
    for s, _ in SIDES:
        arm(b, q, s, (0.12, 1, 0), (42, 0))
    q = new("arms forward")
    for s, _ in SIDES:
        reach(b, q, s, "arms forward")
    q = new("arms crossed over")
    for s, _ in SIDES:  # one arm over the other, so that the hands pass
        arm(b, q, s, (-0.35, 0.12 if s == "l" else -0.2, 1), (6, 30), elbow=70)
    q = new("elbows bent")
    for s, _ in SIDES:
        arm(b, q, s, (0.35, -1, 0.05), (0, 0), elbow=135)
    q = new("squat")
    back(q, 28)
    q["pelvis"] = turn([1, 0, 0], 18)
    for s, _ in SIDES:
        reach(b, q, s, "squat")
        leg(b, q, s, hip=Body.hip, knee=122, foot=28, out=12)
        q[f"foot_{s}"] = turn([-1, 0, 0], 28)
    P["squat"] = eased(q, b.hip / Body.hip)
    q = new("long step")
    far = min(1, b.hip / 72)  # a belly in the way ends the step sooner
    leg(b, q, "l", hip=72 * far, knee=70 * far, foot=-2)
    leg(b, q, "r", hip=-28, knee=18, foot=-10)
    q["ball_r"] = turn([-1, 0, 0], 38)
    arm(b, q, "l", (0.25, -1, -0.6), elbow=35)
    arm(b, q, "r", (0.25, -1, 0.6), elbow=45)
    P["walk"] = walk(b, 0.0)
    q = new("twist")
    back(q, 0, 0, 50)
    q["neck_01"] = turn([0, 1, 0], 12)
    q["head"] = turn([0, 1, 0], 22)
    q = new("bend side")
    back(q, 0, -32)
    q = new("bow")
    back(q, 60)
    q["pelvis"] = turn([1, 0, 0], 20)
    for s, _ in SIDES:
        leg(b, q, s, hip=20)
    q = new("head turned")
    q["neck_01"] = turn([0, 1, 0], 28)
    q["head"] = turn([0, 1, 0], 42)
    q = new("head bowed")
    q["neck_01"] = turn([1, 0, 0], 22)
    q["head"] = turn([1, 0, 0], 26)
    q = new("head back")
    q["neck_01"] = turn([1, 0, 0], -20)
    q["head"] = turn([1, 0, 0], -24)
    q = new("fist")
    for s, _ in SIDES:
        fist(b, q, s)
    q = new("fingers spread")
    for s, _ in SIDES:
        fist(b, q, s, 0, 11)
    q = new("palms turned")
    for s, sign in SIDES:
        arm(b, q, s, (0.5, -1, 0.1))
        q[f"lowerarm_{s}"] = turn(axes(b)[f"lowerarm_{s}"], 60)
        q[f"hand_{s}"] = turn(axes(b)[f"foreline_{s}"], sign * 85)
    return P
