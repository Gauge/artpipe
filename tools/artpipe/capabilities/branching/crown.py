"""Where the wood of a plant goes and what a leaf cluster looks like. Lengths are metres, +Y up, the root is the origin."""
import numpy as np

UP = np.array([0., 1, 0])
GOLDEN = np.pi * (3 - 5**.5)
# Clusters a plant of each habit gets when the caller names no count, and its leaf colour in sRGB.
COUNTS = dict(tree=90, bush=70, conifer=90, vine=24)
LEAVES = dict(tree=(92, 128, 50), bush=(84, 122, 52), conifer=(58, 104, 66), vine=(92, 128, 50))
LEAFLETS = 16


def habit(s):
    """The shape asked for. A guide makes a vine, and a plant up to 1.5 m without a shape is a bush."""
    if "guide" in s:
        return "vine"
    return s.get("shape") or ("bush" if s["height"] <= 1.5 and "targets" not in s else "tree")


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


class Wood:
    """Joints with parents. `leafy` are the joints that hold a cluster."""

    def __init__(self, first):
        self.points, self.parents, self.reach, self.leafy = [np.asarray(first, float)], [], [0.], set()

    def add(self, parent, point, leafy=False):
        point = np.asarray(point, float)
        self.parents.append(int(parent))
        self.reach.append(self.reach[parent] + float(np.linalg.norm(point-self.points[parent])))
        self.points.append(point)
        if leafy:
            self.leafy.add(len(self.points)-1)
        return len(self.points)-1

    def stretch(self, parent, target, rng, first=1):
        """Grow a bent shoot to `target` from the joint that gives a short way to the ground without turning back."""
        points = np.asarray(self.points[first:])
        way = target - points
        cost = np.linalg.norm(way, axis=1) + .35*np.asarray(self.reach[first:]) + 1.2*np.maximum(-way[:, 1], 0)
        # Growth leads away from the stem.
        cost += .8*np.maximum(np.linalg.norm(points[:, ::2], axis=1) - np.linalg.norm(target[::2]), 0)
        parent = first + int(cost.argmin()) if parent is None else parent
        start = self.points[parent]
        length = np.linalg.norm(target-start)
        elbow = start + (target-start)*.5 + length*(.12*UP + rng.uniform(-.07, .07, 3))
        return self.add(self.add(parent, elbow), target, True)


def crown_points(count, rng):
    """Even but irregular places in a unit ball: two thirds near its surface, the rest inside to close the view."""
    i = np.arange(count) + .5
    y = 1 - 2*i/count
    ring, turn = np.sqrt(1-y*y), i*GOLDEN + rng.uniform(0, 2*np.pi)
    way = unit(np.column_stack((ring*np.cos(turn), y, ring*np.sin(turn))) + rng.normal(0, .5/np.sqrt(count), (count, 3)))
    lobes = unit(rng.normal(size=(5, 3)))
    outline = .86 + .14*np.clip((way @ lobes.T).max(axis=1)*1.6 - .6, 0, 1)
    depth = np.where(np.arange(count) % 3 == 1, rng.uniform(.35, .7, count), rng.uniform(.88, 1, count))
    return way * (outline*depth)[:, None]


def cluster_size(kind, s, count):
    """Radius of a mean cluster. In a crown, clusters overlap about four deep so that the outline closes."""
    if "leaf_radius" in s:
        return s["leaf_radius"]
    if kind in ("tree", "bush"):
        low = .3 if kind == "tree" else 0
        half = s["height"]*(1-low)/2
        return min(float(np.sqrt(4.4*s["spread"]*half/count)), .5*min(s["spread"], half))
    return .17*size(s)/3


def size(s):
    extent = np.ptp(np.array(s["guide"], float), axis=0).max() if "guide" in s else s["height"]
    return max(float(extent), 2*s["spread"])


def tree(s, rng, count, leaf):
    height, spread = s["height"], s["spread"]
    low = .3*height
    half = (height-low)/2
    wood = Wood([0, 0, 0])
    top, steps = low + 1.15*half, 7
    lean = rng.uniform(-1, 1, 2)*.03*height
    for i in range(1, steps+1):
        t = i/steps
        bend = lean*np.sin(t*np.pi*1.3) + rng.uniform(-1, 1, 2)*.006*height
        wood.add(i-1, [bend[0], top*t, bend[1]])
    wood.leafy.add(steps)
    first = next(i for i, p in enumerate(wood.points) if p[1] >= .75*low)
    places = crown_points(count, rng)*[max(spread-.7*leaf, .3*spread), max(half-.6*leaf, .3*half), max(spread-.7*leaf, .3*spread)]
    places[:, ::2] *= 1.05 - .15*places[:, 1:2]/half     # fuller below the middle
    places += [0, low+half, 0]
    for place in places[np.argsort(np.linalg.norm(places-[0, low, 0], axis=1))]:
        wood.stretch(None, place, rng, first)
    return wood


def bush(s, rng, count, leaf):
    height, spread = s["height"], s["spread"]
    wood = Wood([0, 0, 0])
    stems = int(np.clip(round(count/9), 4, 9))
    turn = rng.uniform(0, 2*np.pi)
    for i in range(stems):
        angle, out = turn + i*GOLDEN, spread*(.12 + .4*(i+.5)/stems)
        way = np.array([np.cos(angle)*out, 0, np.sin(angle)*out])
        rise = height*(.52 - .27*(i+.5)/stems)
        knee = wood.add(0, way*.55 + UP*rise*.45)
        wood.add(knee, way + UP*rise + rng.uniform(-.04, .04, 3)*spread)
    side = max(spread-.7*leaf, .3*spread)
    places = crown_points(count, rng)
    floor = min(.35*leaf, .3*height)
    roof = max(height-.8*leaf, floor+.2*height)
    # A dome that stands on the ground: widest at a third of its height.
    level = (places[:, 1]+1)/2
    places[:, 1] = floor + level*(roof-floor)
    places[:, ::2] *= side*(1.12 - .1*level)[:, None]
    for place in places[np.argsort(np.linalg.norm(places, axis=1))]:
        wood.stretch(None, place, rng)
    return wood


def conifer(s, rng, count, leaf):
    height, spread = s["height"], s["spread"]
    tiers = max(4, round(count/5.2))
    wood = Wood([0, 0, 0])
    # Tiers stand closer toward the top, where the branches are shorter, so that no bare trunk shows between them.
    gaps = np.linspace(1, .3, tiers-1)
    levels = .1 + .85*np.r_[0, np.cumsum(gaps)/gaps.sum()]
    for i, t in enumerate(levels):
        wood.add(i, [0, t*height, 0])
    wood.add(tiers, [0, height*.985, 0], True)
    left = count
    for i, t in enumerate(levels):
        reach = spread*max(1-(t-levels[0])/(1.02-levels[0]), .04)**.9
        arms = max(3, min(left-3*(tiers-1-i), round(count/tiers + 3*(.5 - i/(tiers-1)))))
        left -= arms
        for k in range(arms):
            angle = i*GOLDEN + 2*np.pi*(k + rng.uniform(-.16, .16))/arms
            out = reach*rng.uniform(.86, 1.04)
            # Neighbours differ by up to a gap in height, which hides the trunk between the tiers.
            drop = out*(.55 - .35*t) + rng.uniform(-.55, .55)*height*.85*gaps[min(i, tiers-2)]/gaps.sum()
            wood.add(i+1, [np.cos(angle)*out, max(t*height-drop, .02*height), np.sin(angle)*out], True)
    return wood


def follow(s, rng, count, kind):
    """Shoots to the given targets, or evenly along a guide."""
    guide = np.array(s.get("guide", [[0, s["height"]*i/5, 0] for i in range(6)]), float)
    wood = Wood(guide[0])
    for i, point in enumerate(guide[1:]):
        wood.add(i, point)
    wood.leafy.add(len(guide)-1)
    if "targets" in s:
        targets = np.array(s["targets"], float)
    else:
        targets = []
        for k in range(count):
            u = min((k + rng.uniform(0, 1))/count*(len(guide)-1), len(guide)-1-1e-9)
            i = int(u)
            angle, offset = k*GOLDEN + rng.uniform(-.6, .6), s["spread"]*rng.uniform(.35, 1)
            targets.append(guide[i] + (guide[i+1]-guide[i])*(u-i) + offset*np.array([np.cos(angle), 0, np.sin(angle)]))
    for target in targets:
        distances = np.linalg.norm(np.asarray(wood.points)-target, axis=1)
        parent = int(distances.argmin())
        if not distances[parent]:
            raise ValueError("Target coincides with an existing joint")
        start = wood.points[parent]
        elbow = start + (target-start)*.55 + [0, -.12*distances[parent], 0]
        wood.add(wood.add(parent, elbow), target, True)
    return wood


def grow(s, rng, count):
    kind = habit(s)
    if kind == "vine" or "targets" in s:
        return follow(s, rng, count, kind)
    return dict(tree=tree, bush=bush, conifer=conifer)[kind](s, rng, count, cluster_size(kind, s, count))


# -- leaves ---------------------------------------------------------------------------------------
def linear(colour):
    """glTF vertex and factor colours are linear."""
    c = np.clip(np.asarray(colour, float), 0, 255)/255
    return np.where(c <= .04045, c/12.92, ((c+.055)/1.055)**2.4)*255


def leaflets(base, tip, normal, width):
    """Closed folded leaves of four triangles each: a flat tetrahedron whose sides stand above its midrib."""
    along = tip-base
    side = unit(np.cross(along, normal))*width[:, None]
    lift = unit(np.cross(side, along))*(.35*width[:, None])
    middle = base + .42*along + lift
    v = np.stack((base, tip, middle-side, middle+side), axis=1).reshape(-1, 3)
    f = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    return v, (f + 4*np.arange(len(base))[:, None, None]).reshape(-1, 3)


def tones(colour, shade):
    """Darker leaves lean to blue and lighter ones to yellow, as shade and sun do."""
    shade = np.asarray(shade, float)[:, None]
    return linear(np.asarray(colour, float) * shade * (1 + (shade-1)*[.35, 0, -.5]))


def clump(centre, radius, light, leaves, colour, rng):
    """A lumpy core with leaves standing out of it, turned and squashed at random. Returns vertices, faces, colours, normals."""
    import trimesh as tm

    core = tm.creation.icosphere(subdivisions=0, radius=1)
    turn = tm.transformations.random_rotation_matrix(rng.random(3))[:3, :3]
    squash = np.array([rng.uniform(.9, 1.15), rng.uniform(.72, .95), rng.uniform(.9, 1.15)])
    v = core.vertices @ turn.T * rng.uniform(.62, .9, (12, 1)) * squash
    f = np.asarray(core.faces)
    shade = light*(.74 + .2*v[:, 1])
    if leaves:
        i = np.arange(leaves) + .5
        y = 1 - 1.75*i/leaves                              # few leaves look straight down
        ring, angle = np.sqrt(1-y*y), i*GOLDEN + rng.uniform(0, 2*np.pi)
        out = np.column_stack((ring*np.cos(angle), y, ring*np.sin(angle)))
        way = unit(out + .75*unit(np.cross(out, rng.normal(size=(leaves, 3)))) - .15*UP)
        base = out*squash*.52
        lv, lf = leaflets(base, base + way*rng.uniform(.6, .92, (leaves, 1)), out, rng.uniform(.17, .28, leaves))
        leaf = light*(.98 + .14*y)*rng.uniform(.88, 1.14, leaves)
        shade = np.r_[shade, (leaf[:, None]*[.78, 1.12, 1, 1]).ravel()]
        v, f = np.vstack((v, lv)), np.vstack((f, lf+len(v)))
    # Normals lead out of the cluster, so light rolls over it softly instead of flickering on single leaves.
    return v*radius + centre, f, tones(colour, shade), unit(v/squash**2)


def frond(start, end, light, leaves, colour, rng):
    """A conifer branch: needles in flat sprays to both sides, shorter toward the tip and hanging a little.
    More than LEAFLETS of them on a long branch are shorter and narrower, so that low branches do not carry giant ones."""
    axis = end-start
    length = np.linalg.norm(axis)
    along = axis/length
    side = np.cross(along, UP)
    side = unit(side) if np.linalg.norm(side) > .2 else unit(np.cross(along, [1, 0, .3]))
    over = np.cross(side, along)
    count = max(leaves, 5)
    f = np.linspace(.03, .92, count-1)
    sign = np.where(np.arange(count-1) % 2, 1., -1.)
    if abs(along[1]) > .8:                                 # the leader carries its needles all round
        turn = np.arange(count-1)*GOLDEN
        away = np.cos(turn)[:, None]*side + np.sin(turn)[:, None]*over
    else:
        away = sign[:, None]*side - rng.uniform(.3, .9, (count-1, 1))*over
    way = unit(.75*along + away)
    reach = length*min(1, (LEAFLETS/count)**.15)*(.62 - .36*f)*rng.uniform(.85, 1.15, count-1)
    base = start + axis*f[:, None]
    base = np.vstack((base, start + .6*axis))
    tip = np.vstack((base[:-1] + way*reach[:, None], end + .12*axis))
    v, faces = leaflets(base, tip, np.broadcast_to(over, base.shape), np.r_[.3*reach, .13*length])
    shade = light*np.r_[.82 + .3*f, 1.15]*rng.uniform(.9, 1.1, count)
    # Normals lead up and away from the branch, as over a pad of needles.
    normals = unit(over + .5*(v-start)/length)
    return v, faces, tones(colour, (shade[:, None]*[.7, 1.15, 1, 1]).ravel()), normals
