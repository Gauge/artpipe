"""Ready pieces for a body on the charbase joints: tail, snout, horns, hands with fewer fingers or none, broad feet with
claws, limbs with their own girth, a jaw; a plain trunk to grow a creature from; and parts of their own to wear: a
shell, bands and collars with spikes, rings round the foot of a horn or spike. Every size is a share of the body it is put on, so
a tall and a squat figure take the same call. Each piece grows out of the surface (see kit.py), follows the joints, and leaves one closed surface."""
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter, gaussian_filter1d, maximum_filter, maximum_filter1d
from scipy.optimize import linprog
from scipy.spatial import ConvexHull, cKDTree

from . import dummy, kit, raster

FINGERS = ("index", "middle", "ring", "pinky")
UP = np.array([0., 1, 0])


def joint(mesh, name):
    return mesh.heads[mesh.names.index(name)].copy()


def share(mesh, *starts):
    """How much of every point belongs to the joints whose names begin like this."""
    return sum(mesh.weights[:, i] for i, n in enumerate(mesh.names) if n.startswith(starts))


def only(mesh, name):
    row = np.zeros(len(mesh.names))
    row[mesh.names.index(name)] = 1
    return row


def unit(v):
    return np.asarray(v, float) / np.linalg.norm(v)


def surface(mesh, start, way, faces=None):
    """The outermost point of the surface on a ray."""
    way = unit(way)
    q = mesh.quads if faces is None else mesh.quads[faces]
    t = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    a, b, c = (mesh.points[t[:, k]] for k in range(3))
    u, v = b - a, c - a
    p = np.cross(way, v)
    det = (u * p).sum(1)
    det = np.where(np.abs(det) < 1e-15, 1e-15, det)
    s = start - a
    x = (s * p).sum(1) / det
    r = np.cross(s, u)
    y, far = (r @ way) / det, (r * v).sum(1) / det
    hit = (x >= -1e-6) & (y >= -1e-6) & (x + y <= 1 + 1e-6) & (far > 0)
    if not hit.any():
        raise ValueError("The surface does not lie in this direction")
    return start + far[hit].max() * way


def skull(mesh):
    """Middle of the head and its half sizes: across, up, front to back."""
    p = mesh.points[mesh.weights[:, mesh.names.index("head")] > .9]
    low, high = p.min(0), p.max(0)
    return (low + high) / 2, (high - low) / 2


def trunk(profile, joints, chain=("pelvis", "spine_01", "spine_02", "spine_03", "neck_01", "head"), n=96, step=None):
    """A plain closed trunk with neck and head in one form, for a creature that no human body fits. Limbs, muzzle and tail
    are grown out of it. profile: rows (height, half width, front, back) from below upwards; joints: rows (name, parent or
    None, place), limbs included; chain: the joints the trunk itself follows, those of them that are there; n: points round
    it; step: height of a row of faces. Both ends close round."""
    rows = np.asarray(profile, float)
    if len(rows) < 3 or (np.diff(rows[:, 0]) <= 0).any() or (rows[:, 1] <= 0).any() or (rows[:, 2] <= rows[:, 3]).any():
        raise ValueError("The profile needs three or more rows with rising heights, a width above zero and the front before the back")
    names = [j[0] for j in joints]
    if len(set(names)) < len(names) or any(j[1] is not None and j[1] not in names[:k] for k, j in enumerate(joints)):
        raise ValueError("Every joint needs a name of its own and a parent that stands before it")
    chain = [c for c in chain if c in names]
    if not chain:
        raise ValueError("The trunk needs at least one joint of its chain")
    heads = np.array([j[2] for j in joints], float)
    parents = [-1 if j[1] is None else names.index(j[1]) for j in joints]
    low, top = rows[0, 0], rows[-1, 0]
    step = step or 2 * np.pi * rows[:, 1].mean() / n
    y = np.linspace(low, top, max(int(np.ceil((top - low) / step)), 4) + 1)
    wide, front, back = PchipInterpolator(rows[:, 0], rows[:, 1:])(y).T
    angle = np.arange(n) * 2 * np.pi / n
    ring = lambda w, f, b, h: np.c_[w * np.sin(angle), np.full(n, h), (f + b) / 2 + (f - b) / 2 * np.cos(angle)]
    rings = np.stack([ring(*v) for v in zip(wide, front, back, y)])
    weights = np.zeros((len(y), len(names)))
    weights[:, names.index(chain[0])] = 1
    soft = .06 * (top - low)
    for name in chain[1:]:
        k = np.clip((y - heads[names.index(name), 1]) / soft + .5, 0, 1)
        k = k * k * (3 - 2 * k)
        weights *= (1 - k)[:, None]
        weights[:, names.index(name)] += k

    def cap(edge, w, f, b, way):
        turn = np.radians([18, 36, 54, 70])
        high = .45 * min(w, (f - b) / 2)
        middle = edge.mean(0)
        return [middle + (edge - middle) * np.cos(a) + [0, way * high * np.sin(a), 0] for a in turn]
    above = cap(rings[-1], wide[-1], front[-1], back[-1], 1)
    below = cap(rings[0], wide[0], front[0], back[0], -1)
    mesh = kit.Mesh(rings[0], np.zeros((0, 4), int), np.tile(weights[0], (n, 1)), names, heads, parents)
    first = np.arange(n)
    kit.loft(mesh, first, [*rings[1:], *above], np.concatenate([weights[1:], np.tile(weights[-1], (len(above), 1))]))
    kit.loft(mesh, first[::-1], [q[::-1] for q in below], np.tile(weights[0], (len(below), 1)))
    return mesh


def tail(mesh, length=.55, thick=.036, down=60., rise=25., side=0., joints=6, tip=.1, line=None):
    """length and thick (radius at the root): shares of the body's height. down: how steeply it leaves the seat, rise: how
    far the end turns up, side: how far it turns to the body's own left; all in degrees. line: own points instead."""
    tall = np.ptp(mesh.points[:, 1])
    if line is None:
        root = surface(mesh, joint(mesh, "pelvis"), [0, -.25, -1])
        s = np.linspace(0, 1, 60)
        turn = s * s * (3 - 2 * s)
        pitch, yaw = np.radians(-down + (down + rise) * turn), np.radians(side) * turn
        way = np.stack([np.cos(pitch) * np.sin(yaw), np.sin(pitch), -np.cos(pitch) * np.cos(yaw)], 1)
        line = root + np.r_[[[0, 0, 0]], np.cumsum(way[:-1] * length * tall / 59, 0)]
        floor = mesh.points[:, 1].min() + thick * tall * np.interp(s, [0, .5, 1], [1.3, 1, .4])
        soft = .02 * tall
        line[:, 1] = floor + soft * np.logaddexp(0, (line[:, 1] - floor) / soft)  # it settles on the ground, not through it
        line[:, 1] -= line[0, 1] - root[1]
    line = np.asarray(line, float)
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    at = along / along[-1]
    radii = thick * tall * np.interp(at, [0, .15, .5, .8, 1], [1.1, 1, .8, .45, tip])
    places = np.stack([np.interp(np.linspace(.04, .82, joints), at, line[:, k]) for k in range(3)], 1)
    chain = mesh.add_joints("tail", places, "pelvis")
    kit.grow(mesh, line, radii, [0, 0, 1.], joints=chain, blend=6, rounds=30)
    return chain


def snout(mesh, length=.95, wide=.74, high=.5, end=.6, drop=.16, at=-.42):
    """A muzzle out of the face, jaw included. length, wide, high: shares of half the head's depth, width and height; end:
    how much of the width is left at the front; drop: how far it sinks on its way; at: its height on the head, 0 the middle."""
    middle, half = skull(mesh)
    head = mesh.weights[:, mesh.names.index("head")] > .5
    start = np.array([0, middle[1] + at * half[1], middle[2]])
    root = surface(mesh, start, [0, 0, 1], head[mesh.quads].all(1))
    size = np.array([wide * half[0], high * half[1]])
    way = unit([0, -drop, 1])
    far = length * half[2]
    middles = mesh.points[mesh.quads].mean(1)
    q = (middles - root)[:, :2] / size
    face = head[mesh.quads].all(1) & ((q ** 2).sum(1) < 1) & (middles[:, 2] > middle[2] + .22 * half[2])  # before the ears
    if not face.any():
        raise ValueError("The head has no face for a snout of this size")
    face = kit.whole(mesh.quads, face, np.where(face, np.linalg.norm(middles - root, axis=1), np.inf).argmin())
    edge = mesh.points[np.intersect1d(mesh.quads[face], mesh.quads[~face])]
    back = min(0, ((edge - root) @ way).mean()) / far
    line = [root + way * far * t for t in (back, back / 2, .3, .6, .85, 1)]
    taper = np.array([1.04, 1, 1 - .4 * (1 - end), 1 - .8 * (1 - end), end * .98, end * .8])
    kit.grow(mesh, line, taper[:, None] * size, UP, weight=only(mesh, "head"), faces=mesh.quads[face], step=min(size) / 4,
             blend=7, rounds=40)


def horn(mesh, turn=62., lift=52., length=.8, thick=.13, back=30., flat=1., pair=True, bend=(0, .25, -1)):
    """A horn, or with flat under 1 an ear. turn and lift: where on the head it stands, in degrees from the front to the
    side and upwards; length and thick (radius): shares of the head's half height; back: how far it bends, in
    degrees; bend: the way it bends to, for the body's left horn, (0, .25, -1) is backwards, (-1, .5, 0) inwards and up.
    pair: the same on the other side. Returns the foot of every horn, (point, way, radius), for ring()."""
    feet = []
    middle, half = skull(mesh)
    for s in (1, -1) if pair else (1,):
        head = mesh.weights[:, mesh.names.index("head")] > .5
        a, b = np.radians(turn) * s, np.radians(lift)
        way = np.array([np.sin(a) * np.cos(b), np.sin(b), np.cos(a) * np.cos(b)])
        root = surface(mesh, middle, way * half, head[mesh.quads].all(1))
        out = unit(way / half)  # square to an egg of the head's size
        far, r = length * half[1], thick * half[1]
        to = np.tan(np.radians(back)) * unit(np.asarray(bend, float) * [s, 1, 1])
        line = [root + out * far * t + to * far * t * t * .6 for t in (-.04, .12, .45, .8, 1)]
        size = r * np.array([1.08, 1, .7, .36, .1])
        up = np.array([0, 0, 1.]) if abs(out[2]) < .9 else UP
        kit.grow(mesh, line, np.stack([size, size * flat], 1), up, weight=only(mesh, "head"), seated=True, rounds=3, blend=2)
        feet.append((root, out, r))
    return feet


def end_of(mesh, chain, ending):
    """Furthest point that follows the last joint of a chain, seen from the joint before it."""
    p = mesh.points[mesh.weights[:, mesh.names.index(ending)] > .5]
    a, b = joint(mesh, chain), joint(mesh, ending)
    return p[((p - a) @ unit(b - a)).argmax()]


def hands(mesh, fingers=3, thick=1., long=1., claws=False, thumb=1., straight=0.):
    """Fingers beside the thumb: 3 for a four-fingered hand, 1 for a mitten. thick, long: against what the palm and the
    human fingers give; thumb: its girth; straight: 0 keeps the bend of the human fingers, 1 stretches them."""
    if not 1 <= fingers <= 4:
        raise ValueError("A hand takes 1 to 4 fingers beside the thumb")
    use = {1: ("middle",), 2: ("index", "ring"), 3: ("index", "middle", "ring"), 4: FINGERS}[fingers]
    for s in "lr":
        wrist = joint(mesh, f"hand_{s}")
        human = np.array([[joint(mesh, f"{f}_0{k}_{s}") for k in (1, 2, 3)] + [end_of(mesh, f"{f}_02_{s}", f"{f}_03_{s}")]
                          for f in FINGERS])
        own = share(mesh, *(f"{f}_0" for f in FINGERS)) * (mesh.points[:, 0] * wrist[0] > 0)
        knuckles = human[:, 0]
        across = knuckles[0] - knuckles[3]
        ahead = unit(knuckles.mean(0) - wrist)
        across = across - ahead * (across @ ahead)
        palm = mesh.points[(own > .2) & (own < .8)]
        out = unit(np.cross(across, ahead))
        wide = np.ptp((palm - wrist) @ unit(across)) / 2
        deep = np.ptp((palm - wrist) @ out) / 2 * .9
        reach = np.linalg.norm(knuckles.mean(0) - wrist)
        far = (mesh.points - wrist) @ ahead / reach
        mine = own + (share(mesh, f"hand_{s}")) > .6
        thumbs = share(mesh, f"thumb_01_{s}", f"thumb_02_{s}", f"thumb_03_{s}")
        # a straight cut across the palm: a cut along the webs lies partly in front of the new knuckles and folds over
        drop = ((own > .5) | (mine & (far > .74) & (thumbs < .3)))[mesh.quads].all(1)
        centre = wrist + ahead * reach * 1.04
        centre += unit(across) * (((palm - centre) @ unit(across)).max() + ((palm - centre) @ unit(across)).min()) / 2
        centre += out * (((palm - centre) @ out).max() + ((palm - centre) @ out).min()) / 2
        patches, ring = kit.fan(mesh, drop, (centre, -unit(across) * wide, out * deep), only(mesh, f"hand_{s}"), fingers)
        for i, (name, patch) in enumerate(zip(use, patches)):
            u = 1.5 if fingers == 1 else 3 * i / (fingers - 1)
            k = min(int(u), 2)
            q = human[k] + (u - k) * (human[k + 1] - human[k])
            foot = mesh.points[np.unique(patch)].mean(0)
            q = q - q[0]
            flat = np.linalg.norm(q, axis=1)[:, None] * unit(q[1])
            q = foot + (q + straight * (flat - q)) * long
            r = np.array([wide / fingers * (.93 if fingers > 1 else .97), min(deep, wide / fingers * 1.05 if fingers > 1 else deep)]) * thick
            columns = [mesh.names.index(f"{name}_0{n}_{s}") for n in (1, 2, 3)]
            mesh.heads[columns] = q[:3]
            tip = q[3] + (.25 * (q[3] - q[2]) if claws else 0)
            taper = [1, 1, .95, .6, .12] if claws else [1, 1, .97, .9, .62]
            line = [q[0], q[1], q[2], q[2] + .6 * (tip - q[2]), tip]
            kit.grow(mesh, line, np.outer(taper, r), out, joints=columns, faces=patch, step=wide / 6, blend=1, rounds=4)
        kit.ease(mesh, ring, 5, 30 if fingers == 1 else 16)
        if thumb != 1:
            swell(mesh, [f"thumb_0{k}_{s}" for k in (1, 2, 3)], thumb)
    spare = [f"{f}_0{k}_{s}" for f in FINGERS if f not in use for s in "lr" for k in (3, 2, 1)]
    mesh.drop_joints(spare)


def swell(mesh, chain, times):
    """Girth of a finger or limb, round the line of its joints."""
    line = np.array([joint(mesh, n) for n in chain])
    line = np.concatenate([line, [end_of(mesh, chain[-2], chain[-1])]])
    fine = np.concatenate([np.linspace(a, b, 30) for a, b in zip(line[:-1], line[1:])])
    w = np.clip(share(mesh, *chain), 0, 1)
    near = np.flatnonzero(w > .01)
    q = mesh.points[near]
    foot = fine[np.linalg.norm(q[:, None] - fine[None], axis=2).argmin(1)]
    mesh.points[near] = q + (times - 1) * w[near, None] * (q - foot)


def limb(mesh, girth, chain=("upperarm", "lowerarm", "hand")):
    """Give arms or legs their own girth along their length. girth: rows (place, times), or (place, across, front to back);
    place 0 is the first joint of the chain, 1 the second, 1.5 the middle between the second and the third."""
    rows = np.array([[*r, r[1]] if len(r) == 2 else r for r in girth], float)
    if len(rows) < 2 or (np.diff(rows[:, 0]) <= 0).any() or (rows[:, 1:] <= 0).any():
        raise ValueError("The girth needs two or more rows with rising places and sizes above zero")
    size = PchipInterpolator(rows[:, 0], rows[:, 1:])
    for s in "lr":
        ends = [joint(mesh, f"{n}_{s}") for n in chain]
        own = np.stack([share(mesh, f"{n}_{s}") for n in chain[:-1]], 1)
        all_own = own.sum(1)
        near = np.flatnonzero(all_own > .01)
        p, own = mesh.points[near], own[near] / all_own[near, None]
        place, foot = np.zeros(len(near)), np.zeros((len(near), 3))
        for k, (a, b) in enumerate(zip(ends[:-1], ends[1:])):
            t = np.clip((p - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
            place += own[:, k] * (k + t)
            foot += own[:, k, None] * (a + t[:, None] * (b - a))
        way = unit(ends[-1] - ends[0])
        front = unit(np.array([0, 0, 1.]) - way * way[2])
        side = np.cross(way, front)
        times = size(np.clip(place, rows[0, 0], rows[-1, 0]))
        q = p - foot
        more = np.outer((times[:, 0] - 1) * (q @ side), side) + np.outer((times[:, 1] - 1) * (q @ front), front)
        along = q @ way  # what does not lie across the limb (the bend of the elbow) grows with it as well
        more += np.outer((times.mean(1) - 1) * along, way)
        mesh.points[near] = p + np.clip(all_own[near], 0, 1)[:, None] * more


def jaw(mesh, out=.35, wide=1., drop=.1, size=.62):
    """Move the jaw and chin out in front of the face. out: how far, drop: how far down, both shares of the head's half
    height; wide: times its own width; size: how much of the head goes with it."""
    middle, half = skull(mesh)
    own = mesh.weights[:, mesh.names.index("head")]
    q = (mesh.points - middle) / half
    # full at the chin, nothing at the eyes and at the back of the head
    below, ahead = np.clip((.1 - q[:, 1]) / .7, 0, 1), np.clip((q[:, 2] + .35) / 1.1, 0, 1)
    soft = lambda t: t * t * (3 - 2 * t)
    w = own * soft(below) * soft(ahead) * np.exp(-(np.abs(q[:, 0]) / (1.6 * size)) ** 4)
    mesh.points += w[:, None] * half[1] * np.array([0, -drop, out])
    mesh.points[:, 0] += w * (wide - 1) * (mesh.points[:, 0] - middle[0])


def feet(mesh, toes=3, wide=1.3, long=1.1, claws=True, spread=14.):
    """Broad feet. wide, long: against the human foot; spread: how far the outer toes turn out, in degrees."""
    for s in "lr":
        ankle, ball = joint(mesh, f"foot_{s}"), joint(mesh, f"ball_{s}")
        ahead = unit((ball - ankle) * [1, 0, 1])
        right = np.cross(UP, ahead)
        mine = (share(mesh, f"foot_{s}", f"ball_{s}") > .5)
        p = mesh.points[mine] - ankle
        reach, ground = (p @ ahead).max(), mesh.points[mine, 1].min()
        front = p[(p @ ahead) > .45 * reach]
        half, off = np.ptp(front @ right) / 2 * wide, (np.max(front @ right) + np.min(front @ right)) / 2
        high = .30 * (ankle[1] - ground)
        middle = mesh.points[mesh.quads].mean(1) - ankle
        drop = mine[mesh.quads].all(1) & (middle @ ahead > .38 * reach)
        end = ankle + ahead * (.68 if claws else .8) * reach * long + right * off
        end[1] = ground + high * 1.08
        row = only(mesh, f"ball_{s}")
        place = ankle + ahead * .56 * reach * long + right * off
        mesh.heads[mesh.names.index(f"ball_{s}")] = [place[0], ball[1], place[2]]
        patches, ring = kit.fan(mesh, drop, (end, right * half, UP * high), row, toes, steps=6)
        for i, patch in enumerate(patches):
            foot = mesh.points[np.unique(patch)].mean(0)
            u = 0 if toes == 1 else 2 * i / (toes - 1) - 1
            a = np.radians(spread * u)
            way = ahead * np.cos(a) + right * np.sin(a)
            far = reach * long * ((.40 if claws else .25) - .05 * u * u)
            r = np.array([half / toes * .97, high * .98])
            drops = [0, .02, .16, .42, .8] if claws else [0, .02, .06, .12, .2]
            taper = [1, 1, .85, .45, .08] if claws else [1, 1, 1, .92, .66]
            line = [foot + way * far * t - UP * high * d for t, d in zip((0, .3, .6, .82, 1), drops)]
            kit.grow(mesh, line, np.outer(taper, r), UP, faces=patch, weight=row, step=half / 7, blend=1, rounds=4)
        kit.ease(mesh, ring, 4, 9)


def settle(mesh):
    """The last step: leave out unused points and part places where the smoothing of a seam pressed two parts together.
    Returns how many cuts there were and are."""
    mesh.tidy()
    near = dummy.laplacian(len(mesh.points), dummy.edges(mesh.quads))[1]
    mesh.points, before, after = dummy.part_cuts(mesh.points, raster.triangles(mesh.quads), near)
    return before, after


def spikes(part, places, length, thick, bend=0.):
    """Grow spikes out of a part. places: points near its surface with the way out, (point, way) each; length and thick
    (radius at the foot) in the part's own units; bend: degrees they lean upwards. Returns the faces of the spikes."""
    first = part.quads.copy()
    for at, way in places:
        way = unit(way)
        up = UP if abs(way[1]) < .9 else np.array([0, 0, 1.])
        lean = unit(up - way * (up @ way)) * np.tan(np.radians(bend))
        line = [at + way * length * t + lean * length * t * t for t in (-.03, .15, .5, .8, 1)]
        row = part.weights[np.linalg.norm(part.points - at, axis=1).argmin()]
        kit.grow(part, line, thick * np.array([1.05, .9, .52, .24, .05]), up, weight=row, seated=True, blend=1, rounds=2)
    old = set(map(tuple, first.tolist()))
    return np.array([tuple(q) not in old for q in part.quads.tolist()])


def disc(n):
    """An even grid of quads on the unit disc: its points, its faces (seen from +z) and its border, once round."""
    t = np.linspace(-1, 1, n)
    x, y = np.meshgrid(t, t, indexing="ij")
    p = np.stack([x * np.sqrt(1 - y * y / 2), y * np.sqrt(1 - x * x / 2)], -1)
    i = np.arange(n * n).reshape(n, n)
    q = np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4)
    rim = np.r_[i[:-1, 0], i[-1, :-1], i[:0:-1, -1], i[0, :0:-1]]
    return p.reshape(-1, 2), q, rim


def shell(mesh, wide=1.25, high=1.1, deep=.9, rim=.12, wall=.05, at=.5, rows=(2, 3, 2), spike=.32, thick=.13, joint_="spine_02",
          n=33, worn=(), tilt=0., lift=0., own=None):
    """A shell on the back as a part of its own: a bowl that is open towards the body, with a thick rim and rows of spikes.
    at: where the rim lies, 0 at the back, 1 at the middle of the trunk; wide and high: times the trunk's own; deep: how far it stands out behind the back, a share of its half width; rim, wall,
    spike, thick: shares of the half width; rows: spikes in every row from top to bottom; worn: other parts, such as a
    collar, that the shell has to lie behind as well. tilt: degrees its top leans forward with a bent back; lift: how far
    it sits above the middle of the trunk, a share of its half height; own: spikes of their own size instead of the rows,
    each (across, up, length, thick), the first two from -1 to 1 on the shell, across to the body's own left, the others
    shares of the half width.
    Returns the part and for every face its name: "plate", "inside", "rim" or "spike". part.feet holds the foot of every
    spike, (point, way, radius), for ring()."""
    if own is not None and any(np.hypot(u, v) > .9 or min(l, w) <= 0 for u, v, l, w in own):
        raise ValueError("A spike of the shell needs a place inside its rim (within .9) and sizes above zero")
    limbs = share(mesh, "upperarm", "lowerarm", "hand", "thumb", *FINGERS, "calf", "foot", "ball", "head", "tail")
    trunk = mesh.points[limbs < .3]
    low, top = joint(mesh, "pelvis")[1], joint(mesh, "neck_01")[1]
    t = trunk[(trunk[:, 1] > low) & (trunk[:, 1] < top)]
    # the shell is built upright round a body that is turned back by its tilt, and turned with it at the end
    centre, c, s = np.array([0, (low + top) / 2, np.median(t[:, 2])]), np.cos(np.radians(tilt)), np.sin(np.radians(tilt))
    turn_back = np.array([[1, 0, 0], [0, c, s], [0, -s, c]])
    upright = lambda q: (q - centre) @ turn_back.T + centre
    t = upright(t)
    behind, inside = t[:, 2].min(), np.median(t[:, 2])
    middle = np.array([0, (low + top) / 2, behind + at * (inside - behind)])
    a, b = np.quantile(np.abs(t[:, 0]), .98) * wide, (top - low) / 2 * high
    middle[1] += lift * b
    back = middle[2] - behind
    p, q, edge = disc(n)
    r2 = np.minimum((p ** 2).sum(1), 1)
    r = np.sqrt(r2)
    p *= (np.sin(r * np.pi / 2) / np.maximum(r, 1e-9))[:, None]  # more points where the dome is steep
    r2 = np.minimum((p ** 2).sum(1), 1)
    dome = np.sqrt(1 - r2)
    flat = p * [a, b]

    def layer(shrink, floor):
        return np.c_[flat * shrink, -dome * floor] + middle
    hollow, full = back + .04 * a, back + deep * a
    inner, outer = layer(1 - wall, hollow), layer(1., full)
    m = len(p)
    out = unit_rows(np.c_[p[edge] / [a, b], 0 * edge])
    ring = [middle + np.c_[flat[edge] * k, 0 * edge] + out * rim * a * o + [0, 0, z * rim * a]
            for k, o, z in ((1, .55, -.75), (1, 1., -.1), (1, .8, .65), (1, .1, .95), (1 - wall, -.3, .6))]
    # neither the hollow nor the rim touches the body: where neck, arms or hips pass, the shell bends back behind them
    there = upright(np.concatenate([mesh.points, *(w.points for w in worn)]))
    tree = cKDTree(there[:, :2])

    def behind_body(q):
        z = np.array([there[k, 2].min() if k else np.inf for k in tree.query_ball_point(q[:, :2], .13 * a)])
        return np.maximum(q[:, 2] - (z - .03 * a), 0)
    need = gaussian_filter(maximum_filter(behind_body(inner).reshape(n, n), 5, mode="nearest"), 1.6, mode="nearest").ravel()
    around = np.maximum(np.max([behind_body(r) for r in ring], 0), need[edge])
    around = gaussian_filter1d(maximum_filter1d(around, 9, mode="wrap"), 3, mode="wrap")
    # what the rim gives way the hollow gives way too, less and less towards the middle
    of = np.arctan2(p[:, 1], p[:, 0])
    turn = np.unwrap(np.arctan2(p[edge, 1], p[edge, 0]))
    order = np.argsort(turn % (2 * np.pi))
    rim_need = np.interp(of % (2 * np.pi), (turn % (2 * np.pi))[order], around[order], period=2 * np.pi)
    lean = np.clip(np.sqrt(r2) * 1.6 - .6, 0, 1)
    inner[:, 2] -= np.maximum(need, 0) * (1 - lean) + np.maximum(rim_need, need) * lean
    outer[:, 2] -= rim_need * lean
    outer[:, 2] = np.minimum(outer[:, 2], inner[:, 2] - wall * a * np.clip((1 - r2) * 3, .3, 1))
    for r in ring:
        r[:, 2] -= around
    points = np.concatenate([outer, inner, *ring])
    e = np.arange(len(edge))
    loops = [edge, *(2 * m + e + k * len(edge) for k in range(5)), edge + m]
    # seen from behind (-z) the disc runs the other way round
    faces, names = [q[:, ::-1], q + m], ["plate"] * len(q) + ["inside"] * len(q)
    for u, v in zip(loops[:-1], loops[1:]):
        faces.append(np.stack([u, np.roll(u, -1), np.roll(v, -1), v], 1))
        names += ["rim"] * len(edge)
    row = only(mesh, joint_)
    part = kit.Mesh(points, np.concatenate(faces), np.tile(row, (len(points), 1)), mesh.names, mesh.heads, mesh.parents)
    kind = dict(zip(map(tuple, part.quads.tolist()), names))
    places = []

    def spot(u, v, length, wide_):
        k = np.linalg.norm(p - [u, v], axis=1).argmin()
        x, y = p[k]
        places.append((points[k], np.array([x / a, y / b, 0]) * 1.4 * full + [0, 0, -1.], length * a, wide_ * a))
    for row_ in own or ():
        spot(*row_)
    for v, count in () if own is not None else zip(np.linspace(.58, -.58, len(rows)) if len(rows) > 1 else [0.], rows):
        for u in (np.arange(count) - (count - 1) / 2) * min(.62, 1.3 / max(count, 1)):
            spot(u, v, spike, thick)
    for at, way, long, foot in places:
        spikes(part, [(at, way)], long, foot, bend=8)
    part.points = (part.points - centre) @ turn_back + centre
    part.feet = [((at - centre) @ turn_back + centre, unit(way) @ turn_back, foot) for at, way, _, foot in places]
    return part, np.array([kind.get(tuple(f), "spike") for f in part.quads.tolist()])


def unit_rows(v):
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)


def band(mesh, start, end, at=.5, wide=.7, thick=.14, gap=.04, count=6, spike=.55, foot=.2, n=48, tilt=0.,
         squeeze=False):
    """A band round a limb, the neck or the tail, as a part of its own with spikes standing round it. start, end: the joints
    it lies between, at: where on that way; wide: along the limb, thick, gap, spike (length), foot (radius): all shares of
    the limb's radius. tilt: degrees its front hangs lower than its back, as a collar does. Another part that stands close
    widens the band; with squeeze the band becomes thinner there instead and leaves out spikes without room, as on an arm
    beside the flank. Returns the part and for every face "band" or "spike"."""
    a, b = joint(mesh, start), joint(mesh, end)
    way = unit(b - a)
    c = a + at * (b - a)
    own = [mesh.names.index(start), mesh.names.index(end)]
    p = mesh.points[mesh.weights[:, own].sum(1) > .5]
    front = np.array([0, 0, 1.]) if abs(way[2]) < .8 else UP
    front = unit(front - way * (front @ way))
    side = np.cross(way, front)
    if tilt:
        s = 1 if way[1] >= 0 else -1  # the front goes down, whichever way the limb runs
        way, front = (way * np.cos(np.radians(tilt)) + s * front * np.sin(np.radians(tilt)),
                      front * np.cos(np.radians(tilt)) - s * way * np.sin(np.radians(tilt)))
    q = p - c
    far = np.hypot(q @ side, q @ front)
    angle = np.arange(n) * 2 * np.pi / n
    scale = np.median(far[np.abs(q @ way) < .15 * np.linalg.norm(b - a)])
    # what else stands close, a chin or a shoulder, has to find room inside the band as well
    lines = dummy.edges(mesh.quads)
    mine = (mesh.weights[:, own].sum(1) > .5)[lines].all(1)
    ends = mesh.points[lines]
    close = np.linalg.norm(ends.mean(1) - c, axis=1) < 4 * scale
    ends, mine = ends[close], mine[close]
    steps = np.linspace(0, 1, 9)
    q = np.concatenate([ends[:, 0] + t * (ends[:, 1] - ends[:, 0]) for t in steps]) - c
    level, mine = np.abs(q @ way) < (wide / 2 + .25) * scale, np.tile(mine, len(steps))
    far, of = np.hypot(q @ side, q @ front), np.arctan2(q @ front, q @ side)
    near = level & (mine | (far < (0 if squeeze else 1.3 * scale)))
    while True:
        if near.sum() < 6:
            raise ValueError("The limb has too few points where the band should lie")
        # a tight string round the limb: the band lies outside it everywhere and never follows its hollows
        walls = ConvexHull(np.stack([q[near] @ side, q[near] @ front], 1)).equations
        ways = np.stack([np.cos(angle), np.sin(angle)], 1) @ walls[:, :2].T
        string = np.where(ways > 1e-6, -walls[:, 2] / np.where(ways > 1e-6, ways, 1), np.inf).min(1)
        soft = gaussian_filter1d(string, n / 24, mode="wrap")
        reach = soft + max((string - soft).max(), 0) + gap * scale
        if squeeze:
            break
        # where it became wider it may meet the next part, a shoulder: that has to find room as well
        more = level & (far < np.interp(of, angle, reach, period=2 * np.pi) + (thick + gap) * scale)
        if not (more & ~near).any():
            break
        near |= more
    if reach.max() > 3 * scale:
        raise ValueError("Too much stands round this place for a band")
    half, t = wide / 2 * scale, np.full(n, thick * scale)
    room = np.full(n, np.inf)
    if squeeze and (level & ~mine).any():
        other = np.stack([q[level & ~mine] @ side, q[level & ~mine] @ front], 1)
        far, of = np.hypot(*other.T), np.arctan2(other[:, 1], other[:, 0])
        for k, w in enumerate(angle):
            beside = np.abs((of - w + np.pi) % (2 * np.pi) - np.pi) < 2 * np.pi / n
            room[k] = far[beside].min(initial=np.inf) - reach[k]
        room = -maximum_filter1d(-room, 3, mode="wrap")
        t = np.minimum(t, .8 * room)
        if t.min() < .02 * scale:
            raise ValueError("There is no room for the band beside the body at this place")
        t = np.minimum(t, gaussian_filter1d(-maximum_filter1d(-t, 5, mode="wrap"), 1, mode="wrap"))
    rings = []
    for r, h in ((0, -.8), (.2, -1), (.8, -1), (1, -.8), (1, -.3), (1, .3), (1, .8), (.8, 1), (.2, 1), (0, .8)):
        rings.append(c + np.outer(np.cos(angle) * (reach + r * t), side) + np.outer(np.sin(angle) * (reach + r * t), front) + way * h * half)
    points = np.concatenate(rings)
    i = np.arange(len(points)).reshape(len(rings), n)
    u, v = i, np.roll(i, -1, 0)
    quads = np.stack([u, np.roll(u, -1, 1), np.roll(v, -1, 1), v], -1).reshape(-1, 4)
    x, y, z = (points[quads[:, k]] for k in (0, 1, 3))
    if (np.cross(y - x, z - x) * (points[quads].mean(1) - c - np.outer((points[quads].mean(1) - c) @ way, way))).sum() < 0:
        quads = quads[:, ::-1]
    limb_row = mesh.weights[np.linalg.norm(mesh.points - c - side * scale, axis=1).argmin()]
    part = kit.Mesh(points, quads, np.tile(limb_row, (len(points), 1)), mesh.names, mesh.heads, mesh.parents)
    old = set(map(tuple, part.quads.tolist()))
    for k in range(count):
        t_ = 2 * np.pi * (k + .5) / count
        d = np.cos(t_) * side + np.sin(t_) * front
        r = np.interp(t_, np.r_[angle, 2 * np.pi], np.r_[reach + t, reach[0] + t[0]])
        beside = np.abs((angle - t_ + np.pi) % (2 * np.pi) - np.pi) < .5
        if room[beside].min() < (thick + spike * 1.2) * scale:
            continue
        spikes(part, [(c + d * r, d)], spike * scale, min(foot, .36 * wide) * scale)
    return part, np.array(["band" if tuple(f) in old else "spike" for f in part.quads.tolist()])


def ring(mesh, at, way, radius, thick=.25, gap=.03, n=48, k=10):
    """A round ring that lies on the surface round the foot of a horn or spike, as a part of its own that touches neither.
    at, way, radius: the foot as horn() returns it and shell() keeps it in part.feet; thick: half the ring's thickness,
    gap: its distance to the surface, both shares of the radius. It follows the joints of the place it lies on."""
    way = unit(way)
    side = unit(np.cross(way, UP if abs(way[1]) < .9 else np.array([0, 0, 1.])))
    front = np.cross(way, side)
    t, free = thick * radius, (thick + gap) * radius
    ends = mesh.points[dummy.edges(mesh.quads)]
    ends = ends[np.linalg.norm(ends.mean(1) - at, axis=1) < 4 * radius + 4 * t]
    if len(ends) < 6:
        raise ValueError("The ring needs a surface to lie on")
    q = np.concatenate([ends[:, 0] + u * (ends[:, 1] - ends[:, 0]) for u in np.linspace(0, 1, 9)]) - at
    everything = cKDTree(q)
    q = q[q @ way < 1.5 * radius]  # a bent horn may hang over its own foot
    high, far, of = q @ way, np.hypot(q @ side, q @ front), np.arctan2(q @ front, q @ side)
    angle = np.arange(n) * 2 * np.pi / n
    window = np.abs((of[None] - angle[:, None] + np.pi) % (2 * np.pi) - np.pi) < 3 * np.pi / n

    def rest(out):
        """How high the ring has to lie at every angle to stay clear of all that is under it."""
        lie = np.full(n, -np.inf)
        for i in range(n):
            d = np.abs(far[window[i]] - out)
            under = d < free
            if under.any():
                lie[i] = (high[window[i]][under] + np.sqrt(free ** 2 - d[under] ** 2)).max()
        return lie
    round_ = np.arange(k) * 2 * np.pi / k
    away = np.outer(np.cos(angle), side) + np.outer(np.sin(angle), front)
    # flat and stiff: as low as it can lie, tilted with the ground; wider only where it then sinks twice as much
    plane = np.stack([np.cos(angle), np.sin(angle), np.ones(n)], 1)
    found = []
    for out in np.linspace(radius + free, 2 * radius + free, 15):
        lie = rest(out)
        under = np.isfinite(lie)
        if under.sum() < n / 2:
            continue
        lies = linprog([0, 0, 1], -plane[under], -lie[under], bounds=[(-radius, radius)] * 2 + [(None, None)])
        if lies.success and everything.query(away * out + np.outer(plane @ lies.x, way))[0].min() > 1.02 * t:
            found.append((lies.x[2] + 2 * out, out, plane @ lies.x))
    if not found:
        raise ValueError("The horn leaves no place for a ring at its foot")
    _, out, lie = min(found, key=lambda f: f[0])
    points = np.concatenate([at + away * (out + t * np.cos(w)) + way * (lie + t * np.sin(w))[:, None] for w in round_])
    i = np.arange(n * k).reshape(k, n)
    u, v = i, np.roll(i, -1, 0)
    quads = np.stack([u, np.roll(u, -1, 1), np.roll(v, -1, 1), v], -1).reshape(-1, 4)
    a, b, c, d = (points[quads[:, j]] for j in range(4))
    if (np.cross(a, b) * c + np.cross(a, c) * d).sum() < 0:
        quads = quads[:, ::-1]
    row = mesh.weights[np.linalg.norm(mesh.points - at, axis=1).argmin()]
    return kit.Mesh(points, quads, np.tile(row, (len(points), 1)), mesh.names, mesh.heads, mesh.parents)
