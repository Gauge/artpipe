"""Cameras: the eight views, the film, and the place from which each picture was drawn."""
import numpy as np

from .model import frame

SIDES = {"front": ([1, 0, 0], [0, 0, 1]), "back": ([-1, 0, 0], [0, 0, 1]), "left": ([0, -1, 0], [0, 0, 1]),
         "right": ([0, 1, 0], [0, 0, 1]), "top": ([1, 0, 0], [0, 1, 0]), "bottom": ([1, 0, 0], [0, -1, 0])}


def place(right, up, eye):
    right, up = np.asarray(right, float), np.asarray(up, float)
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = np.stack([right, up, np.cross(right, up)], 1), eye
    return out


def look(target, azimuth, elevation, distance):
    """Azimuth 0 is the front, 90 the side to the right of the viewer. Degrees."""
    a, e = np.radians([azimuth, elevation])
    back = np.array([np.sin(a) * np.cos(e), -np.cos(a) * np.cos(e), np.sin(e)])
    right = np.array([np.cos(a), np.sin(a), 0])
    return place(right, np.cross(back, right), np.asarray(target, float) + back * distance)


def flat(picture, size, radius, middle):
    """The straight view that a scaled picture shows, all in mm."""
    right, up = (np.array(v, float) for v in SIDES[picture["view"]])
    s, (u, v) = picture["mm_per_px"], picture["origin_px"]
    back = np.cross(right, up)
    eye = right * (size[0] / 2 - u) * s + up * (v - size[1] / 2) * s + back * (back @ middle + 4 * radius)
    return dict(place=place(right, up, eye), span=size[0] * s, clip=[radius * .5, radius * 8])


def fitted(camera, radius):
    """The shot of a camera that was fitted to the picture: basis rows are right, down and away, in machine coordinates."""
    basis, move = np.array(camera["basis"], float), np.array(camera["translation_mm"], float)
    cam = np.eye(4)
    cam[:3, :3] = np.stack([basis[0], -basis[1], -basis[2]], 1)
    cam[:3, 3] = -basis.T @ move
    far = float(move[2])
    return dict(place=cam, angle=float(2 * np.arctan(camera["size_px"][0] / 2 / camera["focal_px"])), clip=[max(far - 4 * radius, .02 * far), far + 6 * radius])


def grey(way, middle, radius, scale):
    """A straight view of the whole machine at a picture's scale, from a side by name or from "azimuth/elevation". Returns the shot and where 0, 0, 0 lies in it."""
    middle = np.asarray(middle, float)
    if way in SIDES:
        right, up = (np.array(v, float) for v in SIDES[way])
        cam = place(right, up, middle + np.cross(right, up) * 4 * radius)
    else:
        try:
            azimuth, elevation = (float(v) for v in way.split("/"))
        except ValueError:
            raise ValueError(f"look: {way!r} is no direction. Use {', '.join(SIDES)} or azimuth/elevation in degrees such as 35/20") from None
        cam = look(middle, azimuth, elevation, 4 * radius)
    size = [int(np.ceil(2.1 * radius / scale / 16)) * 16] * 2
    u, v = -middle @ cam[:3, 0] / scale + size[0] / 2, middle @ cam[:3, 1] / scale + size[1] / 2
    shot = dict(place=cam, span=size[0] * scale, clip=[radius * .5, radius * 8], size=size, clay=True, samples=32)
    return shot, dict(mm_per_px=scale, origin_px=[round(float(u), 2), round(float(v), 2)], size=size,
                      right=np.round(cam[:3, 0], 5).tolist(), up=np.round(cam[:3, 1], 5).tolist())


def project(params, points, size):
    """params: azimuth, elevation, roll, log distance, log focal length in widths, target x, y, z."""
    cam = look(params[5:8], params[0], params[1], np.exp(params[3]))
    local = (points - cam[:3, 3]) @ cam[:3, :3]
    r = np.radians(params[2])
    x, y = local[:, 0], local[:, 1]
    x, y = x * np.cos(r) + y * np.sin(r), -x * np.sin(r) + y * np.cos(r)
    f = np.exp(params[4]) * size[0]
    return np.stack([size[0] / 2 + f * x / -local[:, 2], size[1] / 2 - f * y / -local[:, 2]], 1)


def fit(picture, size):
    """The camera of a picture from known points and round edges in it. Returns the shot and the leftover in pixels."""
    points, rounds = picture.get("points", []), picture.get("rounds", [])
    at, px = np.array([p["at"] for p in points], float).reshape(-1, 3), np.array([p["px"] for p in points], float).reshape(-1, 2)
    rings, boxes = [], np.array([r["box"] for r in rounds], float).reshape(-1, 4)
    t = np.linspace(0, 2 * np.pi, 120, endpoint=False)
    for r in rounds:
        own = frame(dict(at=r["at"], axis=r["axis"]))
        rings.append(own[:3, 3] + r["radius"] * (np.cos(t)[:, None] * own[:3, 0] + np.sin(t)[:, None] * own[:3, 1]))
    seen = np.isfinite(boxes)
    if 2 * len(at) + seen.sum() < 10:
        raise ValueError("a picture needs at least ten measured numbers for its camera: two from each point, up to four from each round")
    cloud = np.concatenate([at, *rings])
    middle, wide = cloud.mean(0), np.linalg.norm(cloud - cloud.mean(0), axis=1).max()
    best = None

    def pixels(p):
        out = [(project(p, at, size) - px).ravel()]
        for ring, box, known in zip(rings, boxes, seen):
            q = project(p, ring, size)
            out.append((np.concatenate([q.min(0), q.max(0)]) - box)[known])
        return np.concatenate(out)

    def miss(p):
        # Rims alone cannot tell above from below: a thing that stands on the ground is seen from above.
        return np.concatenate([pixels(p), [p[2] / 5, (p[4] - np.log(2.)) * 30, 5 * min(p[1], 0)]])
    for azimuth in range(-180, 180, 30):
        for elevation in (0, 25, 50):
            p = np.array([azimuth, elevation, 0, np.log(wide * 6), np.log(2.), *middle], float)
            damp, now = 1., miss(p)
            for _ in range(80):
                steps = np.array([.01, .01, .01, 1e-4, 1e-4, *[wide * 1e-4] * 3])
                slope = np.stack([(miss(p + np.eye(8)[i] * steps[i]) - now) / steps[i] for i in range(8)], 1)
                a = slope.T @ slope
                move = np.linalg.solve(a + damp * np.diag(np.diag(a) + 1e-9), -slope.T @ now)
                new = miss(p + move)
                if np.isfinite(new).all() and new @ new < now @ now:
                    done = now @ now - new @ new < 1e-9
                    p, now, damp = p + move, new, damp / 4
                    if done:
                        break
                else:
                    damp *= 5
                    if damp > 1e8:
                        break
            if best is None or now @ now < best[0]:
                best = now @ now, p
    p = best[1]
    cam = look(p[5:8], p[0], p[1], np.exp(p[3]))
    r = np.radians(p[2])
    roll = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
    cam[:3, :3] = cam[:3, :3] @ roll
    left = np.abs(pixels(p))
    far = np.exp(p[3])
    return dict(place=cam, angle=float(2 * np.arctan(.5 / np.exp(p[4]))), clip=[far * .05, far * 5]), left


def around(middle, radius, azimuth, elevation, angle=24):
    """A shot that holds a ball of this radius."""
    distance = radius / np.sin(np.radians(angle) / 2)
    return dict(place=look(middle, azimuth, elevation, distance), angle=float(np.radians(angle)), clip=[distance * .1, distance * 3])


def filled(places, clouds, spare=1.08):
    """Lens and shift with which everything that is seen in a moving shot just fills a square picture."""
    low, high = np.full(2, np.inf), np.full(2, -np.inf)
    for place, points in zip(places, clouds):
        p = (points - np.array(place)[:3, 3]) @ np.array(place)[:3, :3]
        flat = p[:, :2] / -p[:, 2:]
        low, high = np.minimum(low, flat.min(0)), np.maximum(high, flat.max(0))
    half, middle = spare * (high - low).max() / 2, (low + high) / 2
    return dict(angle=float(2 * np.arctan(half)), shift=(middle / (2 * half)).tolist())


def edge(mask):
    m = np.pad(mask, 1)
    inner = m[:-2, 1:-1] & m[2:, 1:-1] & m[1:-1, :-2] & m[1:-1, 2:]
    return np.argwhere(mask & ~inner)


def without_specks(mask, size):
    """Close openings and drop islands smaller than size x size pixels: a slit of light is no outline."""
    from scipy import ndimage
    for value in (False, True):
        labels, _ = ndimage.label(mask == value)
        small = np.bincount(labels.ravel()) < size * size
        small[0] = False
        mask = np.where(small[labels], not value, mask)
    return mask


def outline(drawn, built):
    """Both masks at the picture's size. Distances of the outlines as a share of the drawn height."""
    from scipy.spatial import cKDTree
    rows = np.flatnonzero(drawn.any(1))
    drawn, built = (without_specks(m, max(2, np.ptp(rows) / 100)) for m in (drawn, built))
    a, b = edge(drawn), edge(built)
    height = a[:, 0].max() - a[:, 0].min() + 1
    ways = [cKDTree(b).query(a)[0], cKDTree(a).query(b)[0]]
    all_ways = np.concatenate(ways) / height * 100
    spot = a[ways[0].argmax()] if ways[0].max() >= ways[1].max() else b[ways[1].argmax()]
    return dict(mean_percent=round(float(all_ways.mean()), 3), p95_percent=round(float(np.percentile(all_ways, 95)), 3),
                max_percent=round(float(all_ways.max()), 3), worst_px=[int(spot[1]), int(spot[0])],
                overlap=round(float((drawn & built).sum() / (drawn | built).sum()), 4))
