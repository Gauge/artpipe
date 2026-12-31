"""Short hair and close beards as a body of their own: lifted to the drawn outline, cut along the drawn hairline.

The hairline is read on the lifted surface. A drawn hairline lies on the hair, not on the skull below it: seen from the
front the edge of thick hair hides skin that a look at the bare skull would call hair, and from the side it is the other
way round."""
import numpy as np
import trimesh
from PIL import Image
from scipy import ndimage, sparse
from scipy.optimize import least_squares
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.sparse.linalg import splu

from capabilities.garmentextract.finish import graph
from capabilities.garmentextract.projection import project
from capabilities.retexture.raster import fill
from garment_cut import marked_patch
from .hair_colour import lab
from .skin_shell import close_rim, refined_skin, skin_neighbours, unit, verify_shell

LEAST = .0015  # metres over the skin, so that the skin never shows through
DISAGREE = .006  # metres: two views draw the same hairline this far apart; more is skin that one of them shows open
MOST = .30  # of the head's height: hair that stands farther off is no short hair


def towards(view):
    yaw, tilt = np.deg2rad([view["turn"], view.get("tilt_down_degrees", 0.)])
    return np.array([np.sin(yaw)*np.cos(tilt), np.sin(tilt), np.cos(yaw)*np.cos(tilt)])


def distance_field(mask):
    return ndimage.distance_transform_edt(mask)-ndimage.distance_transform_edt(~mask)


def look(field, uv, outside=-99.):
    return ndimage.map_coordinates(field, (uv[:, 1]-.5, uv[:, 0]-.5), order=1, mode="constant", cval=outside)


def laplace(faces, n):
    """Even smoothing on the surface: each point against the mean of its neighbours."""
    return sparse.identity(n)-graph(faces, n)


def solve(L, weight, value, stiff):
    A = sparse.diags(weight+1e-6)+stiff*(L.T@L)
    return splu(A.tocsc()).solve(weight*value+1e-6*np.median(value[weight > 0]) if (weight > 0).any() else weight)


def silhouettes(surface, camera, labels, bare):
    """What the hair may cover in each view: the head without its ears, and the drawn hair."""
    size, out = camera["image_size"], {}
    faces = surface.faces[~bare[surface.faces].any(1)]
    for angle, mask in labels.items():
        uv, inverse = project(surface.vertices, camera, camera["views"][angle])
        ids, *_ = fill(uv[faces], size, -inverse[faces])
        out[angle] = ndimage.binary_closing((ids >= 0) | mask, iterations=2)
    return out


def bare_depth(body, camera, angles):
    """How far away each view sees the skin; hair that stands nearer than that is seen and must have been drawn."""
    out = {}
    for angle in angles:
        uv, inverse = project(body.vertices, camera, camera["views"][angle])
        ids, _, _, depth = fill(uv[body.faces], camera["image_size"], -inverse[body.faces])
        out[angle] = np.where(ids >= 0, -1/np.minimum(depth, -1e-9), np.inf)
    return out


def reach(points, direction, camera, covered, most, steps=80, drawn=None, depth=None, slack=DISAGREE):
    """How far each point can go outwards before one of the views sees it leave the figure, and which view that is.
    With drawn and depth it also stops where it would stand in front of skin or clothes that the view shows open."""
    ts = np.linspace(0, most, steps)
    best, who = np.full(len(points), most), np.full(len(points), -1)
    for k, (angle, mask) in enumerate(covered.items()):
        view, field = camera["views"][angle], distance_field(mask)
        shown = distance_field(drawn[angle]) if drawn else None
        out = np.full(len(points), most)
        open_ = np.ones(len(points), bool)
        last = None
        for t in ts:
            uv, inverse = project(points+t*direction, camera, view)
            here = look(field, uv)
            if drawn:
                skin = ndimage.map_coordinates(depth[angle], (uv[:, 1]-.5, uv[:, 0]-.5), order=0, mode="constant", cval=np.inf)
                before = 1/inverse < skin-slack
                here = np.where(before, np.minimum(here, look(shown, uv)+slack*view["focal_pixels"]*inverse), here)
            left = open_ & (here < 0)
            if last is None:
                out[left] = 0
            else:
                out[left] = t-ts[1]*np.clip(here[left]/np.minimum(here[left]-last[left], -1e-6), 0, 1)
            open_ &= ~left
            last = here
        closer = out < best
        best[closer], who[closer] = out[closer], k
    return best, who


def lift(points, direction, L, camera, covered, on_hair, most, stiff=8., drawn=None, depth=None):
    """The thickness that the outlines show where they pass, spread evenly over the head between them."""
    far, who = reach(points, direction, camera, covered, most, drawn=drawn, depth=depth)
    views = np.array([towards(camera["views"][a]) for a in covered])
    grazing = np.abs(np.einsum("ij,ij->i", direction, views[np.maximum(who, 0)]))
    weight = np.where((who >= 0) & on_hair, np.clip(1-grazing/.22, 0, 1)**2, 0)
    t = far.copy()
    limit = weight.copy()
    for _ in range(4):
        t = solve(L, limit, np.minimum(far, most), stiff)
        over = t > far
        limit = np.where(over, np.maximum(limit, .6), weight)
    return np.clip(np.minimum(t, far), 0, most)


def read_line(outer, surface, camera, labels):
    """Signed distance to the drawn hairline, in metres, as the views see the lifted surface."""
    n = len(outer)
    normal = trimesh.Trimesh(outer, surface.faces, process=False).vertex_normals
    total, value, open_skin = np.zeros(n), np.zeros(n), np.zeros(n)
    # The front leads wherever it sees the spot. In front of the ear it looks along the surface, and there the side leads.
    ahead = np.zeros(n)
    if "000" in labels:
        ahead = np.clip((normal@towards(camera["views"]["000"])-.26)/.18, 0, 1)
    for angle, mask in labels.items():
        view = camera["views"][angle]
        uv, inverse = project(outer, camera, view)
        ids, _, _, depth = fill(uv[surface.faces], camera["image_size"], -inverse[surface.faces])
        near = ndimage.minimum_filter(np.where(ids >= 0, depth, np.inf), 3)
        ij = np.clip(np.floor(uv).astype(int), 0, np.array(camera["image_size"])-1)
        front = -near[ij[:, 1], ij[:, 0]]
        behind = 1/inverse-1/np.maximum(front, 1e-9)
        facing = normal@towards(view)
        # on a slope the next pixel lies deeper by much more than on a flat place
        slope = ahead*np.sqrt(np.maximum(1-facing**2, 0))/np.clip(facing, .12, 1) if angle == "000" else 0
        seen = np.isfinite(front) & (behind < .004+1.5*slope/(view["focal_pixels"]*inverse))
        leads = ahead if angle == "000" else 1-.9*ahead
        weight = seen*leads*(np.clip(facing-.05, 0, 1) if angle == "000" else np.clip(facing-.12, 0, 1)**3)
        signed = look(ndimage.gaussian_filter(distance_field(mask), 1.2), uv)/(view["focal_pixels"]*inverse)
        value += weight*np.clip(signed, -.012, .012)
        total += weight
        clear = seen & (facing > .25) & (leads > .5) & (signed < -DISAGREE)
        open_skin = np.where(clear, np.minimum(open_skin, np.maximum(signed+DISAGREE, -.012)), open_skin)
    signed = np.divide(value, total, out=np.zeros(n), where=total > 0)
    return np.where(open_skin < 0, np.minimum(signed, open_skin-.001), signed), np.where(open_skin < 0, np.maximum(total, .3), total)


class Placed:
    """How one view is laid over the built head: a small stretch and shift, and round the ear the way to the built ear."""

    def __init__(self, matrix):
        self.matrix, self.ear, self.line = matrix, None, None
        self.back = np.linalg.inv(np.vstack((matrix, [0, 0, 1])))

    def onto_ear(self, drawn, built):
        """drawn, built: middle and half size of the ear in the drawing and on the built head, in pixels."""
        self.ear = drawn, built

    def source(self, points):
        """The place in the drawing that each point of the laid picture comes from."""
        if self.line is not None:
            rows, where, shift, wide, front, forward = self.line
            line = np.interp(points[:, 1], rows, where)
            wide = np.interp(points[:, 1], rows, wide)
            away, room = points[:, 0]-line, np.interp(points[:, 1], np.arange(len(front))+.5, front)-line
            # behind the line it runs out softly, before the line it ends at the front of the head, which stays
            push = np.interp(points[:, 1], rows, shift)
            room = np.maximum(room*forward, 0)
            share = np.where(away*forward > 0, 1-np.abs(away)/np.maximum(room, 1e-6), np.exp(-(away/wide)**2))
            share = np.clip(share, 0, 1)*np.clip(room/np.maximum(np.abs(push), 1e-6), 0, 1)
            points = np.c_[points[:, 0]-push*share, points[:, 1]]
        at = points@self.back[:2, :2].T+self.back[:2, 2]
        if self.ear is None:
            return at
        (middle, half), (centre, size) = self.ear
        away = points-centre
        out = np.linalg.norm(away/size, axis=1)
        beyond = np.linalg.norm(away, axis=1)*(1-1/np.maximum(out, 1))
        share = np.exp(-(beyond/size.max())**2)[:, None]
        return at+share*(middle+away*half/size-at)

    def report(self):
        row = {"stretch": [round(float(self.matrix[k, k]), 3) for k in (0, 1)]}
        if self.ear is not None:
            (middle, half), (centre, size) = self.ear
            stands = middle*np.diag(self.matrix)+self.matrix[:, 2]
            row["ear"] = {"off_by_share_of_its_height": ((centre-stands)/(2*half[1])).round(2).tolist(),
                          "size_against_drawing": round(float(size[1]/half[1]), 2)}
        if self.line is not None:
            row["temple_line_moved_px"] = round(float(self.line[2][np.abs(self.line[2]).argmax()]), 1)
        return row


def one_temple(moves, camera, labels, head, ears):
    """Front and side often draw the hairline of the temple in different places. The front leads: above the ear the side
    drawing is pushed along each row until its line lies where the front shows it, and its strands go with it."""
    if "000" not in labels:
        return
    view, size = camera["views"]["000"], camera["image_size"]
    label = moved_picture(labels["000"], moves["000"], size) if "000" in moves else labels["000"]
    uv, inverse = project(head.vertices, camera, view)
    ids, bary, *_ = fill(uv[head.faces], size, -inverse[head.faces])
    top, tall = ears[:, 1].max(), np.ptp(ears[:, 1])
    points, sides = [], []
    for y in range(size[1]):
        row = np.where(ids[y] >= 0)[0]
        if len(row) < 8:
            continue
        middle = (row[0]+row[-1])//2
        if label[y, middle] or not label[y].any():
            continue
        for line in (np.arange(middle, row[-1]+1), np.arange(middle, row[0]-1, -1)):
            hair = np.where(label[y, line])[0]
            if len(hair) and label[y, line[hair[0]:]].mean() > .8:
                x = line[hair[0]]
                if ids[y, x] >= 0:
                    points.append(bary[y, x]@head.vertices[head.faces[ids[y, x]]])
    points = np.array(points).reshape(-1, 3)
    for angle, place in moves.items():
        side = np.sin(np.deg2rad(camera["views"][angle]["turn"]))
        if angle not in labels or abs(side) < .7:
            continue
        here = points[(points[:, 0]*side > 0) & (points[:, 1] > top)]
        ear = project(ears[ears[:, 0]*side > 0], camera, camera["views"][angle])[0]
        if len(here) < 4:
            continue
        there = project(here, camera, camera["views"][angle])[0]
        drawn = moved_picture(labels[angle], place, size)
        rows, where, shift, high = [], [], [], []
        ahead = project(np.array([[0, top, 0], [0, top, .1]]), camera, camera["views"][angle])[0]
        forward = np.sign(ahead[1, 0]-ahead[0, 0])
        for (x, y), point in zip(there, here):
            line = drawn[int(y)]
            at = int(ear[:, 0].mean())
            if not line[at]:
                continue
            while 0 <= at+int(forward) < size[0] and line[at+int(forward)]:
                at += int(forward)
            share = np.clip((point[1]-top)/(.25*tall), 0, 1)
            rows.append(y)
            where.append(x)
            shift.append(share*(x-at-.5))
            high.append((point[1]-top)/tall)
        if len(rows) < 4:
            continue
        order = np.argsort(rows)
        rows, where, shift, high = (np.array(v, float)[order] for v in (rows, where, shift, high))
        shift = ndimage.gaussian_filter1d(ndimage.median_filter(shift, 5, mode="nearest"), 2.5, mode="nearest")
        where = ndimage.gaussian_filter1d(ndimage.median_filter(where, 5, mode="nearest"), 2.5, mode="nearest")
        most = 1.2*np.ptp(ear[:, 1])
        # Close to the ear the push must end before the ear, higher up it may run out over the whole side of the head.
        near = .55*np.abs(where-(ear[:, 0].max() if forward > 0 else ear[:, 0].min()))
        wide = near+(np.maximum(most, near)-near)*np.clip(high, 0, 1)
        shift = np.clip(shift, -.95*wide, .95*wide)
        whole = drawn | head_picture(head, camera, angle)
        x = np.arange(size[0])+.5
        front = np.where(whole.any(1), np.where(whole, x*forward, -np.inf).max(1)*forward, where.mean())
        rows = np.r_[rows[0]-most, rows, rows[-1]+2]
        place.line = rows, np.r_[where[0], where, where[-1]], np.r_[0, shift, 0], np.r_[wide[0], wide, wide[-1]], front, forward


def onto_ears(moves, camera, ears, marks):
    """The drawn hair runs round the drawn ear. Where the built ear stands elsewhere, the drawing close to it goes along,
    so that hair in front of the ear keeps its width instead of ending up behind it."""
    for angle, place in moves.items():
        view, mark = camera["views"][angle], (marks or {}).get(angle)
        side = np.sin(np.deg2rad(view["turn"]))
        if mark is None or abs(side) < .7:
            continue
        uv = project(ears[ears[:, 0]*side > 0], camera, view)[0]
        centre, size = (uv.max(0)+uv.min(0))/2, np.ptp(uv, axis=0)/2
        parts, count = ndimage.label(mark)
        best = None
        for k in range(1, count+1):
            y, x = np.where(parts == k)
            points = np.c_[x, y]+.5
            low, high = np.quantile(points, [.01, .99], axis=0)
            middle, half = (low+high)/2, (high-low)/2
            far = np.linalg.norm(middle*np.diag(place.matrix)+place.matrix[:, 2]-centre)/size[1]
            if .4 < half[1]/size[1] < 2.5 and half[0] > .25*size[0] and far < 2.5 and (best is None or far < best[0]):
                best = far, middle, half
        if best is not None:
            place.onto_ear(best[1:], (centre, size))


def drawn_edge(label, picture, head, share=.05):
    """The line between hair and skin where the drawing changes its colour. A label only says roughly where that is.

    share: how far the line may move, as a share of the width of the hair. The colours of hair and skin are read close by;
    where they cannot be told apart the label stays."""
    x = np.where(label)[1]
    if not len(x):
        return label
    r = max(2., share*np.ptp(x))
    colour = lab(picture[..., :3].reshape(-1, 3)).reshape(*label.shape, 3)
    inside, outside = ndimage.distance_transform_edt(label), ndimage.distance_transform_edt(~label)
    skin = head & ~label
    sure = label & (inside > r), skin & (outside > r) & (outside < 4*r)
    if min(m.sum() for m in sure) < 30:
        return label
    blur = lambda v: ndimage.gaussian_filter(v.astype(float), 1.6*r)
    score = []
    for m in sure:
        w = blur(m)+1e-6
        mean = np.stack([blur(np.where(m, colour[..., k], 0))/w for k in range(3)], 2)
        spread = np.stack([blur(np.where(m, (colour[..., k]-mean[..., k])**2, 0))/w for k in range(3)], 2)+9
        score.append(((colour-mean)**2/spread+np.log(spread)).sum(2))
    is_hair = ndimage.gaussian_filter(np.clip(score[1]-score[0], -12, 12), 1.)
    if (is_hair[sure[0]] > 0).mean()+(is_hair[sure[1]] < 0).mean() < 1.8:
        return label
    band = head & (np.where(label, inside, outside) <= r)
    new = np.where(band, is_hair+4*(np.where(label, inside, -outside)/r)**3 > 0, label)
    new = ndimage.binary_opening(new) | (new & sure[0])
    parts, _ = ndimage.label(new)
    size = np.bincount(parts.ravel())
    size[0] = 0
    new = size[parts] >= .02*size.max()
    holes, count = ndimage.label(ndimage.binary_fill_holes(new) & ~new)
    if count:
        size = np.bincount(holes.ravel())
        size[0] = new.size
        new |= size[holes] < r*r
    return new


def onto_head(surface, camera, drawn, ears, lowest=.85, marks=None):
    """For each view the small stretch and shift that lays the drawn bald head on the head that was built from it.
    marks: the drawn ears, for the way of the hair round them.

    The hair is drawn on the drawn head. A head that was built a few millimetres off, or a view drawn a little larger,
    must not show as hair that is too thick on one side and buried on the other."""
    out = {}
    level = ears[:, 1].min()+(1-lowest)*np.ptp(ears[:, 1])
    for angle, mask in drawn.items():
        view = camera["views"][angle]
        uv, inverse = project(surface.vertices, camera, view)
        ids, *_ = fill(uv[surface.faces], camera["image_size"], -inverse[surface.faces])
        built = ids >= 0
        row = int(project(np.array([[ears[:, 0].mean(), level, ears[:, 2].mean()]]), camera, view)[0][0, 1])
        field = distance_field(built)
        def outline(m):
            m = ndimage.binary_opening(m, iterations=2)
            y, x = np.where(m & ~ndimage.binary_erosion(m))
            return np.c_[x, y][(y < row)].astype(float)+.5
        points = outline(mask)
        if len(points) < 30:
            continue
        middle = np.array([points[:, 0].mean(), points[:, 1].min()+.5*np.ptp(points[:, 1])])
        size = np.ptp(points[:, 0])
        def moved(p):
            return (points-middle)*[1+p[0], 1+p[1]]+middle+size*p[2:]
        def miss(p):
            d = look(field, moved(p), -30.)
            return np.r_[np.arctan(d/3)*3/np.sqrt(len(points)), .15*size*np.array([p[0], p[1], .3*p[2], .3*p[3]])/3]
        p = least_squares(miss, np.zeros(4), x_scale=.02, bounds=(-.16, .16)).x
        scale = np.array([1+p[0], 1+p[1]])
        out[angle] = Placed(np.c_[np.diag(scale), middle*(1-scale)+size*p[2:]])
    onto_ears(out, camera, ears, marks)
    return out


def moved_picture(image, place, size):
    """A picture, or a mask, laid over the built head."""
    w, h = size
    x, y = np.meshgrid(np.arange(w)+.5, np.arange(h)+.5)
    at = place.source(np.c_[x.ravel(), y.ravel()]).T[::-1].reshape(2, h, w)-.5
    values = image.astype(np.float32)
    flat = values[..., None] if values.ndim == 2 else values
    out = np.stack([ndimage.map_coordinates(flat[..., k], at, order=1, mode="nearest") for k in range(flat.shape[2])], 2)
    if image.dtype == bool:
        return out[..., 0] > .5
    return out.reshape(h, w, *image.shape[2:]).round().astype(image.dtype)


def rounded(distance, width):
    x = np.clip(distance/np.maximum(width, 1e-6), 0, 1)
    return np.sqrt(np.maximum(0, 1-(1-x)**2))


def rim_width(t):
    """Hair ends in a round edge, the wider the thicker it is."""
    return np.clip(.5*t, .003, .010)


def part_of(mesh, keep):
    ids = np.flatnonzero(keep)
    place = np.full(len(mesh.vertices), -1)
    place[ids] = np.arange(len(ids))
    faces = mesh.faces[keep[mesh.faces].all(1)]
    return trimesh.Trimesh(mesh.vertices[ids], place[faces], vertex_normals=mesh.vertex_normals[ids], process=False)


def head_only(ears, below=.9):
    """Points of the head: not far below the ears and not beside them, where broad shoulders can stand as high."""
    low, tall, wide = ears[:, 1].min(), np.ptp(ears[:, 1]), 1.15*np.abs(ears[:, 0]).max()
    return lambda P: (P[:, 1] > low-below*tall) & (np.abs(P[:, 0]) < wide)


def head_picture(head, camera, angle):
    """Where the built head is in one view."""
    uv, inverse = project(head.vertices, camera, camera["views"][angle])
    return fill(uv[head.faces], camera["image_size"], -inverse[head.faces])[0] >= 0


def raise_hair(body, camera, labels, ears, open_skin=None, below=.9, rounds=3):
    """Surface of the head, direction, thickness and signed distance to the hairline of every point.
    open_skin: more points beside the ears that never carry hair, for a beard the lips."""
    surface = refined_skin(body, camera, labels, 1)
    surface = part_of(surface, head_only(ears, below)(surface.vertices))
    P, F, n = surface.vertices, surface.faces, len(surface.vertices)
    A, L = graph(F, n), laplace(F, n)
    head = P[head_only(ears)(P)]
    low, high = head[:, 1].min(), head[:, 1].max()
    depth = bare_depth(body, camera, labels)
    tall = high-low
    centre = np.array([np.median(head[:, 0]), high-.42*tall, .5*(np.quantile(head[:, 2], .02)+np.quantile(head[:, 2], .9))])
    normal = surface.vertex_normals.copy()
    for _ in range(30):
        normal = unit(.5*normal+.5*(A@normal))
    direction = unit(.4*normal+.6*unit(P-centre))
    free = ears if open_skin is None else np.vstack((ears, open_skin))
    own = cKDTree(free).query(body.vertices)[0] < 1e-5
    ear = own[cKDTree(body.vertices).query(P)[1]]
    covered = silhouettes(surface, camera, labels, ear)
    signed, seen = read_line(P, surface, camera, labels)
    field, t = signed, np.zeros(n)
    for _ in range(rounds):
        field = solve(L, np.where(ear, .5, np.minimum(3*seen, 1.)), np.where(ear, -.006, signed), .6)
        hair = field > 0
        t = lift(P, direction, L, camera, covered, field > -.012, MOST*tall, drawn=labels, depth=depth)
        inside, _ = skin_neighbours(surface, ~hair, .011)
        inside = np.where(np.isfinite(inside), inside, .011)*hair
        thick = t*rounded(inside, rim_width(t))
        signed, seen = read_line(P+thick[:, None]*direction, surface, camera, labels)
    field = without_tongues(surface, field, ear)
    # The cut itself is one even line: steps of single points go, corners as wide as a finger stay.
    field = solve(L, np.where(ear, 20., 1.), np.clip(field, -.006, .006), 3.)
    return surface, direction, t, field, covered


def without_tongues(surface, field, never, width=.0045, spot=.025):
    """A strip of hair narrower than twice this width at the edge is where two views disagree, not a drawn lock, and so is
    a strip of bare skin between hair or a small bare spot inside it. Ears and lips stay free."""
    def opened(part, kept):
        deep, _ = skin_neighbours(surface, ~part, width)
        core = part & (~np.isfinite(deep) | kept)
        if not core.any():
            return part
        near, _ = skin_neighbours(surface, core, 1.35*width)
        return part & np.isfinite(near)

    whole = field > 0
    hair = opened(whole, np.zeros(len(field), bool))
    hair |= bridges(surface, whole, hair)
    field = np.where((field > 0) & ~hair, -.0005, field)
    skin = opened(field <= 0, never)
    field = np.where((field <= 0) & ~skin, .0005, field)
    bare = field <= 0
    e = surface.edges_unique
    e = e[bare[e].all(1)]
    _, part = connected_components(sparse.coo_matrix((np.ones(len(e)), e.T), (len(field),)*2), False)
    area = np.bincount(part[surface.faces].ravel(), np.repeat(surface.area_faces/3, 3), len(field))
    held = np.zeros(len(field), bool)
    held[part[never]] = True
    return np.where(bare & (area[part] < np.pi*spot**2) & ~held[part], .0005, field)


def bridges(surface, whole, kept):
    """Pieces of whole that kept has lost although they join two of its places, as a thin moustache joins its ends."""
    n, e = len(whole), surface.edges_unique
    lost = whole & ~kept
    inner = e[lost[e].all(1)]
    _, piece = connected_components(sparse.coo_matrix((np.ones(len(inner)), inner.T), (n, n)), False)
    touch = np.vstack((e, e[:, ::-1]))
    touch = touch[lost[touch[:, 0]] & kept[touch[:, 1]]]
    back = np.zeros(n, bool)
    for k in np.unique(piece[touch[:, 0]]):
        ends = np.unique(touch[piece[touch[:, 0]] == k, 1])
        part = lost & (piece == k)
        own = e[kept[e].all(1) & np.isin(e, ends).all(1)]
        _, group = connected_components(sparse.coo_matrix((np.ones(len(own)), own.T), (n, n)), False)
        if len(np.unique(group[ends])) > 1:
            places = np.array([surface.vertices[ends[group[ends] == g]].mean(0) for g in np.unique(group[ends])])
            if np.linalg.norm(places[:, None]-places[None], axis=2).max() > .012:
                back |= part
    return back


def shell(surface, direction, t, field, camera, covered, fine=1, drawn=None, depth=None):
    """The patch inside the hairline and its lifted outside. What the smooth form misses of the outline is added at the end."""
    V, F, _ = marked_patch(np.c_[surface.vertices, direction, t], surface.faces, field, largest=True)
    for _ in range(fine):
        V, F = _split(V, F)
    directed = np.vstack((F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]))
    _, ids, count = np.unique(np.sort(directed, axis=1), axis=0, return_inverse=True, return_counts=True)
    rim = directed[count[ids.ravel()] == 1]
    edge = np.zeros(len(V), bool)
    edge[rim.ravel()] = True
    A, D, t = V[:, :3], unit(V[:, 3:6]), V[:, 6]
    d, _ = skin_neighbours(trimesh.Trimesh(A, F, process=False), edge, .03)
    d = np.where(np.isfinite(d), d, .03)
    G, L, free = graph(F, len(V)), laplace(F, len(V)), np.clip(d/.006, 0, 1)[:, None]
    views = np.array([towards(camera["views"][a]) for a in covered])

    def outside(t):
        X = A+D*(.0003+np.maximum(t, LEAST)*rounded(d, rim_width(t)))[:, None]
        for _ in range(12):
            X = X+.5*free*(G@X-X)
            X = X-.52*free*(G@X-X)
        return X

    for _ in range(2):
        X = outside(t)
        N = trimesh.Trimesh(X, F, process=False).vertex_normals
        far, who = reach(X-.02*D, D, camera, covered, .06, drawn=drawn, depth=depth, slack=.5*DISAGREE)
        grazing = np.abs(np.einsum("ij,ij->i", N, views[np.maximum(who, 0)]))
        sure = np.where((who >= 0) & (d > .004), np.clip(1-grazing/.25, 0, 1)**2, 0)
        sure = np.where((far < .019) & (d > .004), np.maximum(sure, .6), sure)
        t = np.maximum(t+solve(L, sure+.004, np.clip(far-.02, -.02, .02)*(sure > 0), 60.), LEAST)
    return A, outside(t), F, d, rim, G


def strands(X, F, d, camera, pictures, labels, deepest=.0007):
    """The drawn strands as fine relief: dark lines lie deeper. Drawn light over whole areas does not count."""
    n = trimesh.Trimesh(X, F, process=False).vertex_normals
    total, value = np.zeros(len(X)), np.zeros(len(X))
    for angle, mask in labels.items():
        view = camera["views"][angle]
        grey = pictures[angle][..., :3].astype(float).mean(2)
        inside = ndimage.gaussian_filter(mask.astype(float), 5)
        even = ndimage.gaussian_filter(np.where(mask, grey, 0), 5)/np.maximum(inside, .05)
        fine = np.where(mask, ndimage.gaussian_filter(grey, .6)-even, 0)
        spread = max(4., np.quantile(np.abs(fine[mask]), .9))
        uv, _ = project(X, camera, view)
        weight = np.clip(n@towards(view)-.15, 0, 1)**3*(ndimage.map_coordinates(mask.astype(float), (uv[:, 1]-.5, uv[:, 0]-.5), order=1) > .9)
        value += weight*np.clip(look(fine, uv, 0)/spread, -1, 1)
        total += weight
    relief = np.divide(value, total, out=np.zeros(len(X)), where=total > .01)*np.clip(total/.1, 0, 1)
    return X+n*(deepest*relief*np.clip(d/.006, 0, 1))[:, None]


def _split(V, F):
    X, F, more = trimesh.remesh.subdivide(V[:, :3], F, vertex_attributes={"rest": V[:, 3:]})
    return np.c_[X, more["rest"]], F


def outline_match(X, F, body, camera, labels):
    """For each view the share of the drawn hair that is covered, and what stands beyond it, as a share of the drawn hair."""
    P, T, out = np.vstack((body.vertices, X)), np.vstack((body.faces, F+len(body.vertices))), {}
    for angle, mask in labels.items():
        uv, inverse = project(P, camera, camera["views"][angle])
        ids, *_ = fill(uv[T], camera["image_size"], -inverse[T])
        got = ids >= len(body.faces)
        out[angle] = {"covered": round(float((got & mask).sum()/mask.sum()), 3),
                      "beyond": round(float((got & ~mask).sum()/mask.sum()), 3)}
    return out


def open_picture(path, size):
    with Image.open(path) as image:
        image = image.convert("RGBA")
        return np.asarray(image if image.size == tuple(size) else image.resize(size, Image.Resampling.LANCZOS))


def on_built_head(item, masks, body, camera, folder):
    """The labels and pictures of the hair, laid over the head that was built, and by how much they were moved."""
    size, ears = camera["image_size"], item["ear_vertices"]
    bald = {a: open_picture(p, size)[..., 3] > 127 for a, p in item["bald_pictures"].items() if a in item["scalp_labels"]}
    skin = part_of(body, head_only(ears)(body.vertices))
    marks = item.get("ear_labels") or {}
    for angle, label in list(item["scalp_labels"].items()):
        picture = (item.get("sheet_pictures") or {}).get(angle)
        if picture is not None and angle in bald:
            fine = drawn_edge(label, open_picture(picture, size), bald[angle])
            item = {**item, "scalp_labels": {**item["scalp_labels"], angle: fine}}
            if angle in masks:
                masks = {**masks, angle: (masks[angle] & fine) | (fine & ~label)}
    moves = onto_head(skin, camera, bald, ears, marks=marks)
    if not moves:
        return item, masks, {}
    one_temple(moves, camera, item["scalp_labels"], skin, ears)
    folder.mkdir(parents=True, exist_ok=True)
    move = lambda a, m: moved_picture(m, moves[a], size) if a in moves else m
    new = {**item, "scalp_labels": {a: move(a, m) for a, m in item["scalp_labels"].items()}}
    for kind in ("sheet_pictures", "lock_pictures"):
        new[kind] = dict(item.get(kind) or {})
        for angle, path in new[kind].items():
            if angle in moves:
                target = folder/f"{kind.split('_')[0]}_{angle}.png"
                Image.fromarray(move(angle, open_picture(path, size))).save(target)
                new[kind][angle] = target
    if item.get("hair_audit"):
        new["hair_audit"] = {a: {k: move(a, m) for k, m in rows.items()} for a, rows in item["hair_audit"].items()}
    report = {a: m.report() for a, m in moves.items()}
    return new, {a: move(a, m) for a, m in masks.items()}, report


def raised_cap(body, camera, labels, ears, sheets, colour):
    """Closed hair of its own on the skull, in the form the other caps have: outer side, lining, points on the skin, rim."""
    surface, direction, t, field, covered = raise_hair(body, camera, labels, ears)
    if not (field > 0).any():
        raise ValueError("The drawn hair does not lie on the head. Look at the hair outlines of step 2.")
    A, X, F, d, rim, G = shell(surface, direction, t, field, camera, covered)
    pictures = {a: open_picture(sheets[a], camera["image_size"]) for a in labels if a in (sheets or {})}
    if pictures:
        X = strands(X, F, d, camera, pictures, {a: labels[a] for a in pictures})
    offset = X-A
    height = np.linalg.norm(offset, axis=1)
    rgba = np.tile(np.r_[colour, 255].round().astype(np.uint8), (len(X), 1))
    mesh, _ = close_rim(A, unit(offset), F, rim, np.maximum(height-.0002, 1e-5), rgba, gap=.0002)
    mesh.vertices[:len(X)] = X
    outer = trimesh.Trimesh(X, F, process=False).vertex_normals
    mesh.vertex_normals = np.vstack((outer, -direction_of(outer, offset)))
    mesh.metadata["texture_flow"] = np.zeros((2*len(X), 3))
    mesh.metadata["texture_edge"] = np.tile(soft_rim(d, height), 2)
    verify_shell(mesh)
    inside = d > .004
    return mesh, A, rim, {
        "guide_source": "drawn hair on the lifted surface", "cap_thickness_mm": round(1000*float(np.median(height[inside])), 1),
        "thickest_mm": round(1000*float(height.max()), 1), "outline": outline_match(X, F, body, camera, labels),
        "paint": "the drawing", "strand_relief_mm": .7}


def soft_rim(distance, height):
    """How far a point counts from the edge when the paint fades out: thin hair ends softly on the skin, but through the
    wall of thick hair the background would shine."""
    return np.maximum(distance, height-.0015)


def direction_of(normals, offset):
    """The lining looks at the skin."""
    return unit(np.where(np.linalg.norm(offset, axis=1, keepdims=True) > 1e-4, offset, normals))
