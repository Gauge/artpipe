"""Resolve registered strip paths on the exterior of a clothed torso.

Y is up, Z front, units metres. Inputs are in layer order from the skin
outwards. Only include clothing already fitted below the requested strip.
"""

import numpy as np
import trimesh
from scipy import ndimage as nd
from scipy.spatial import cKDTree


def geometry(path, names=None):
    scene = trimesh.load_scene(path, process=False)
    nodes = scene.graph.nodes_geometry if names is None else names
    parts = []
    for key in nodes:
        transform, mesh = scene.graph[key]
        parts.append(scene.geometry[mesh].copy().apply_transform(transform))
    return trimesh.util.concatenate(parts)


def project(points, camera, a):
    views = camera["views"]
    v = views[a] if a in views else views[str(int(a))]
    c, s = np.cos(np.deg2rad(v["turn"])), np.sin(np.deg2rad(v["turn"]))
    tilt = np.deg2rad(v.get("tilt_down_degrees", 0))
    x, y, z = points.T
    away = camera["distance_m"] - s * x - c * z
    up = y - camera["height_m"]
    depth = away * np.cos(tilt) - up * np.sin(tilt)
    scale = v["focal_pixels"] / depth
    u = v["axis_column"] + (x * c - z * s) * scale
    row = v.get("middle_row", camera.get("middle_row"))
    b = row - (up * np.cos(tilt) + away * np.sin(tilt)) * scale
    return np.column_stack((u, b)), depth, scale


def unit(v):
    return v / np.maximum(1e-10, np.linalg.norm(v, axis=-1, keepdims=True))


class Envelope:
    """Smooth trunk cross sections for taut loops, excluding limbs before the hull."""

    def __init__(self, model, paths, camera):
        import cv2

        self.camera = camera
        xyz = model["points"]
        skin = model["piece"] == 0
        trunk = skin & (model["weights"][:, 14:].sum(1) < 0.35)
        tree = cKDTree(xyz[trunk])
        self.height = np.ptp(xyz[skin, 1])
        scale = self.height / 1.8
        step = 0.004 * scale
        origin = np.array([-0.32, 0.65, -0.26]) * scale
        self.origin = origin
        self.step = step
        self.gap = 0.0026
        vol = np.zeros((161, 260, 146), np.uint8)
        faces = model["faces"]
        faces = faces[trunk[faces].all(1)]
        faces = np.vstack([faces[:, [0, 1, 2]], faces[:, [0, 2, 3]]])

        def samples(mesh):
            points = trimesh.sample.sample_surface(mesh, 150000, seed=48)[0]
            return points[
                (points[:, 1] > 0.39 * self.height)
                & (points[:, 1] < 0.90 * self.height)
            ]

        pts = [samples(trimesh.Trimesh(xyz, faces, process=False))]
        arms = cKDTree(xyz[skin & ~trunk])
        for path in paths:
            v = samples(geometry(path))
            pts.append(
                v[
                    (tree.query(v)[0] < arms.query(v)[0])
                    & (abs(v[:, 0]) < 0.15 * self.height)
                ]
            )
        self.samples = cKDTree(np.vstack(pts))
        q = np.rint((np.vstack(pts) - origin) / step).astype(np.int32)
        q = q[(q >= 0).all(1) & (q < vol.shape).all(1)]
        for y in range(1, vol.shape[1] - 1):
            section = q[abs(q[:, 1] - y) <= 1][:, [2, 0]]
            if len(section) < 5:
                continue
            ring = np.zeros(vol[:, y].shape, np.uint8)
            cv2.fillConvexPoly(ring, cv2.convexHull(section), 1)
            vol[:, y] = ring
        grid = nd.gaussian_filter(vol.astype("f"), 2)
        inside = grid > 0.5
        self.field = nd.gaussian_filter(
            (
                nd.distance_transform_edt(~inside) - nd.distance_transform_edt(inside)
            ).astype("f")
            * step,
            1.9,
        )

        self.grad = np.gradient(self.field, step)

    def sample(self, p):
        q = ((p - self.origin) / self.step).reshape(-1, 3).T

        def get(a):
            return nd.map_coordinates(a, q, order=1, mode="nearest")

        return get(self.field).reshape(p.shape[:-1]), unit(
            np.stack([get(a) for a in self.grad], -1).reshape(p.shape)
        )

    def conform(self, sites, regular=True):
        # Tangent-plane rolling ball clearance over the support avoids bridging all the way across a fold.
        pts = sites.reshape(-1, 3)
        normal = self.sample(pts)[1]
        shift = []
        for ids in np.array_split(np.arange(len(pts)), len(pts) // 4000 + 1):
            loc = pts[ids]
            idx = self.samples.query(loc, k=120)[1]
            dif = self.samples.data[idx] - loc[:, None]
            high = np.einsum("ijk,ik->ij", dif, normal[ids])
            r2 = (dif * dif).sum(-1) - high**2
            lift = (high - 35 * r2).max(axis=1) + 0.003
            shift.extend(np.clip(lift, -0.014, 0.020))
        v = np.array(shift).reshape(sites.shape[:-1])
        if regular:
            v = nd.gaussian_filter(v, (1.4, 1), mode=("wrap", "nearest"))
        return sites + normal.reshape(sites.shape) * v[..., None]

    def snap(self, p, gap=None):
        for _ in range(5):
            d, n = self.sample(p)
            p = p + ((self.gap if gap is None else gap) - d)[..., None] * n
        return p

    def ring(self, h):
        a = np.arange(256) * 2 * np.pi / 256
        center = np.array([0, h, 0.025])
        r = np.stack([np.sin(a), np.zeros_like(a), np.cos(a)], 1)
        p = center + 0.20 * r
        for _ in range(14):
            d, n = self.sample(p)
            p += r * ((self.gap - d) / np.maximum(0.35, (n * r).sum(1)))[:, None]
        return p

    def front(self, uv):
        cam = self.camera
        v = cam["views"]["0"]
        z = 0.18
        p = np.zeros(3)
        for _ in range(10):
            s = (cam["distance_m"] - z) / v["focal_pixels"]
            p = np.array(
                [
                    (uv[0] - v["axis_column"]) * s,
                    cam["height_m"] + (v["middle_row"] - uv[1]) * s,
                    z,
                ]
            )
            for _ in range(3):
                p[:2] += (uv - project(p[None], cam, "0")[0][0]) * [s, -s]
            d, n = self.sample(p)
            z -= np.clip((d - self.gap) / max(n[2], 0.3), -0.03, 0.03)
        return self.snap(p)

    def loop(self, path, rear=None, tips=None):
        path = np.asarray(path, float)
        # Reject outlying stations at the crossing and the extreme ends.
        line = np.polyfit(path[2:-2, 1], path[2:-2, 0], 1)
        uv = path[abs(path[:, 0] - np.polyval(line, path[:, 1])) < 21]
        anchors = np.array(
            [
                self.front(u)
                for u in uv
                if abs(u[0] - self.camera["views"]["0"]["axis_column"])
                < 0.11 * self.camera.get("picture_size", [832])[0]
            ]
        )
        if len(anchors) < 2:
            raise ValueError("No usable front shoulder stations")
        s = np.sign(anchors[0, 0])
        # Keep the front topology but calibrate the crossing on the back.
        back = anchors[::-1].copy()
        back[:, 2] = -0.16
        back = self.snap(back)
        if rear is not None and "180" in self.camera["views"]:
            xy,_,scale = project(back,self.camera,"180")
            centre = np.argmin(abs(back[:,0]))
            weight = np.maximum(0., 1.-abs(back[:,0])/np.max(abs(back[:,0])))
            back[:,1] += (xy[centre,1]-rear[1])*weight/scale
            back[:,0] -= (rear[0]-xy[centre,0])*weight/scale
            back = self.snap(back)
        else:
            centre = len(back)//2
        side = np.array([[-s * 0.098 * self.height, anchors[-1, 1] - 0.01, 0.025]])
        guides = [back[centre]]
        if tips and int(s) in tips and rear is not None:
            # In rear projection positive screen x faces negative model x.
            tip = tips[int(s)]
            stations = np.linspace(tip,rear,16)
            back_low = np.tile(back[centre],(len(stations),1))
            for _ in range(9):
                xy,_,scale = project(back_low,self.camera,"180")
                back_low[:,:2] += (xy-stations)/scale[:,None]
                back_low = self.snap(back_low)
            back = np.vstack([back_low,back[centre+1:]])
            side[0,1] = back_low[0,1]+.012
            guides = back_low[::3]
        shoulder = np.array([[s * 0.082 * self.height, 0.875 * self.height, 0.018]])
        knots = np.vstack([anchors, side, back, shoulder])
        pts = resample(knots, 360)
        pts = self.snap(pts)
        fixed = np.zeros(len(pts), bool)
        fixed[
            cKDTree(pts).query(np.vstack([anchors[1:-1:3], guides]))[1]
        ] = True
        # Shorten free spans on the support. Hand lines are noisy, soften the sampled path at the end.
        for _ in range(150):
            q = nd.gaussian_filter1d(pts, 2, axis=0, mode="wrap")
            q[fixed] = pts[fixed]
            d, n = self.sample(q)
            pts = q + (self.gap - d)[:, None] * n
        pts = resample(pts, 320)
        return self.snap(nd.gaussian_filter1d(pts, 4, axis=0, mode="wrap"))


def resample(p, count):
    v = np.vstack([p, p[0]])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(v, axis=0), axis=1))]
    return np.stack([np.interp(np.arange(count) * s[-1] / count, s, c) for c in v.T], 1)


def waist_loop(s, trace, views=None):
    """Seat the front on visible stations and keep concealed portions level."""
    cam = s.camera
    ref = np.array(trace)
    level = s.front(np.median(ref, axis=0))[1]
    p = s.ring(level)
    uv, _, scale = project(p, cam, "0")
    h = p[:, 1] + (uv[:, 1] - np.interp(uv[:, 0], *ref.T)) / scale
    phi = np.arange(len(p)) * 2 * np.pi / len(p)
    front = np.clip((np.cos(phi) + 0.08) / 0.56, 0, 1)
    # For a drooping belt, extend the visible slopes to the hips.
    # Image columns barely change near an oblique side, use arc length there.
    if np.ptp(ref[:, 1]) > 0.08 * np.ptp(ref[:, 0]):
        low = int(np.argmax(ref[:, 1]))
        if 2 < low < len(ref) - 3:
            for sign, group in ((-1, ref[: low + 1]), (1, ref[low:])):
                slope = -sign * np.polyfit(*group.T, 1)[0]
                if slope <= 0:
                    continue
                indices = sign * np.arange(len(p) // 4 + 1)
                arc = np.r_[
                    0, np.cumsum(np.linalg.norm(np.diff(p[indices], axis=0), axis=1))
                ]
                peak = int(h[indices].argmin())
                rise = arc[peak:] - arc[peak]
                side = indices[peak:]
                slope = min(slope, np.ptp(group[:, 1]) / np.ptp(group[:, 0]))
                guide = h[side[0]] + slope * np.minimum(
                    rise, 1.15 * np.ptp(group[:, 0]) / scale[side[0]]
                )
                h[side] = np.maximum(h[side], guide)
                front[side] = 1
                h[sign * np.arange(len(p) // 4, len(p) // 4 + 12)] = h[side[-1]]
                front[sign * np.arange(len(p) // 4, len(p) // 4 + 12)] = 1
    # One centre height around the trunk. Keep any measured front drape.
    samples = []
    for angle, station in (views or {}).items():
        if str(int(angle)) not in cam["views"]:
            continue
        xy, depth, zoom = project(p,cam,angle)
        j = np.argmin(abs(xy[:,0]-station[1])+(depth>cam["distance_m"])*1000)
        samples.extend([level+(xy[j,1]-station[2])/zoom[j]]*(2 if angle=="000" else 1))
    common = np.mean(samples) if samples else level
    height = front*h+(1-front)*level
    if np.ptp(ref[:,1]) < .08*np.ptp(ref[:,0]):
        height = common + .25*(height-level)
    p[:,1] = nd.gaussian_filter1d(height,5,mode="wrap")
    return s.snap(p)
