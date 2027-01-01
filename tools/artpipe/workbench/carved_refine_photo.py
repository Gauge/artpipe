"""Refine existing surface geometry by differentiable pigment transfer in Mitsuba."""

import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from capabilities.retexture import mesh, raster
from depth_map import eight_bit
from workbench import fitviews
from workbench.sheet_render import sun_for
from workbench.carved_refine_geometry import vertex_normals, valid_motion
from workbench import carved_mesh


def start_renderer():
    global mi, dr
    if "mi" not in globals():
        fitviews.load_renderer(1)
        mi, dr = fitviews.mi, fitviews.dr


class PhotoView:
    def __init__(self, source, recipe, side, seed):
        self.name = source.name
        self.camera = source.camera
        w, h = source.camera.size
        s = min(1.0, side / max(w, h))
        iw, ih = round(w * s), round(h * s)
        self.size = (iw, ih)
        self.scale = np.array([iw / w, ih / h])
        with Image.open(source.path) as picture:
            colour = np.array(eight_bit(picture).convert("RGBA"))
        resized = cv2.resize(colour, (iw, ih), interpolation=cv2.INTER_AREA)
        good = resized[..., 3] > 247
        if source.mask is not None:
            good &= (
                cv2.resize(source.mask, (iw, ih), interpolation=cv2.INTER_NEAREST)
                == 255
            )
        self.valid = cv2.erode(good.astype("u1"), np.ones((5, 5), "u1")).astype(float)
        rgb = mesh.to_linear(resized[..., :3].astype(np.float32) / 255.0)
        self.log_rgb = np.log(np.maximum(rgb, 0.012))
        luminance = self.log_rgb @ np.array([0.2126, 0.7152, 0.0722])
        fine = luminance - cv2.GaussianBlur(luminance, (0, 0), max(2.0, side * 0.009))
        broad = luminance - cv2.GaussianBlur(luminance, (0, 0), max(3.0, side * 0.021))
        self.detail = np.stack((fine, broad), -1).astype(np.float32)
        activity = np.sqrt(cv2.GaussianBlur(fine * fine, (0, 0), 2.0))
        chroma = self.log_rgb - self.log_rgb.mean(axis=2, keepdims=True)
        pigment = chroma - cv2.GaussianBlur(chroma, (0, 0), 2.2)
        contrast = np.sqrt(
            cv2.GaussianBlur(np.mean(pigment * pigment, axis=2), (0, 0), 2.0)
        )
        self.activity = (
            np.clip((activity - 0.010) / 0.065, 0.0, 1.0)
            * self.valid
            * np.clip((contrast - 0.0018) / 0.004, 0.0, 1.0)
        )
        self.sun = np.array(sun_for(recipe, source.role)) @ np.stack(
            (source.camera.right, source.camera.up, source.camera.back)
        )
        self.rgb = mi.Texture2f(mi.TensorXf(self.log_rgb), use_accel=False)
        self.pattern = mi.Texture2f(mi.TensorXf(self.detail), use_accel=False)
        self.support = mi.Texture2f(
            mi.TensorXf(self.activity.astype("f4")[..., None]), use_accel=False
        )
        self.sky = np.array(recipe["environment"]["linear_rgb"], float) * float(
            recipe["environment"]["strength"]
        )
        self.light = float(recipe["sun"]["strength_watts_per_square_metre"]) / np.pi
        self.seed = seed

    def samples(self, count):
        i = np.flatnonzero(self.activity.ravel() > 0.075)
        rng = np.random.default_rng(self.seed)
        if len(i) > count:
            i = rng.choice(
                i,
                count,
                replace=False,
                p=(self.activity.ravel()[i] / self.activity.ravel()[i].sum()),
            )
        xy = (np.column_stack((i % self.size[0], i // self.size[0])) + 0.5) / self.scale
        p, d = self.camera.rays(xy)
        start = (
            self.camera.at + self.camera.back * self.camera.distance
            if self.camera.distance
            else p - d * 2048
        )
        if self.camera.distance:
            start = np.broadcast_to(start, p.shape)
        return mi.Ray3f(
            mi.Point3f(start.astype("f4").T), mi.Vector3f(d.astype("f4").T)
        ), i

    def project(self, point):
        cam = self.camera
        pos = point - mi.Point3f(cam.at)
        scale = (
            cam.scale
            if not cam.distance
            else cam.scale
            * cam.distance
            / dr.maximum(cam.distance - dr.dot(pos, mi.Vector3f(cam.back)), 1.0)
        )
        x = (cam.pixel[0] + dr.dot(pos, mi.Vector3f(cam.right)) * scale) / cam.size[0]
        y = (cam.pixel[1] - dr.dot(pos, mi.Vector3f(cam.up)) * scale) / cam.size[1]
        return mi.Point2f(x, y)

    def irradiance(self, normal):
        cos = dr.maximum(0.0, dr.dot(normal, mi.Vector3f(self.sun)))
        return mi.Color3f(self.sky) + self.light * cos


class Surface:
    def __init__(self, points, triangles, normal):
        self.positions = mi.Point3f(points.astype(np.float32).T)
        self.facing = mi.Normal3f(normal.astype(np.float32).T)
        self.uv = mi.TensorXf(np.zeros((len(points), 2), np.float32))
        self.object = mi.Mesh(
            "surface",
            mi.TensorXu(triangles.astype(np.uint32)),
            self.tensor(self.positions),
            self.tensor(self.facing),
            self.uv,
        )
        self.object.set_bsdf(fitviews.load_description({"type": "diffuse", "reflectance": 0.5}))
        self.scene = fitviews.load_description({"type": "scene", "surface": self.object})
        self.params = mi.traverse(self.scene)
        self.key = next(
            k
            for k in self.params.keys()
            if k.endswith((".positions", ".vertex_positions"))
        )

    def tensor(self, q):
        return mi.TensorXf(dr.ravel(q), shape=(dr.width(q), 3))

    def update(self, p):
        self.params.update({self.key: self.tensor(p)})

    def colour_loss(self, view, peers, count, depth_tolerance, region=None):
        ray, ids = view.samples(count)
        if not len(ids):
            return [], []
        shape = self.scene.ray_intersect(ray)
        p = shape.p
        n = dr.detach(shape.sh_frame.n)
        f = shape.is_valid() & (dr.dot(n, -ray.d) > 0.14)
        if region is not None:
            at, radius = region
            f &= dr.detach(dr.squared_norm(p - mi.Point3f(at))) <= radius**2
        # Use direct irradiance only as a detached colour correction and support test.
        # Shape receives a gradient from registered texture reprojection, not from shading.
        p = dr.select(f, p, mi.Point3f(0.0))
        light_a = dr.log(dr.maximum(view.irradiance(n), 0.065))
        target = mi.Color3f(view.log_rgb.reshape(-1, 3)[ids].T.copy()) - light_a
        signal_a = mi.Point2f(view.detail.reshape(-1, 2)[ids].T.copy())
        weights, errors = [], []
        valid_lit = ~self.scene.ray_test(
            shape.spawn_ray(mi.Vector3f(view.sun)),
            f & (dr.dot(n, mi.Vector3f(view.sun)) > 0.18),
        )
        for peer in peers:
            cam = peer.camera
            q = peer.project(p)
            q0 = dr.detach(q)
            if cam.distance:
                start0 = mi.Point3f(cam.at + cam.back * cam.distance)
                way = dr.normalize(dr.detach(p) - start0)
                start = start0
            else:
                way = mi.Vector3f(-cam.back)
                start = dr.detach(p) - way * 2048
            sight = self.scene.ray_intersect(
                mi.Ray3f(start, way), mi.RayFlags.Minimal, active=f
            )
            same = dr.detach(dr.squared_norm(sight.p - p)) < depth_tolerance**2
            front = dr.dot(n, -way)
            px = (q0.x > 0.007) & (q0.x < 0.993) & (q0.y > 0.007) & (q0.y < 0.993)
            busy = peer.support.eval(q0)[0]
            bright = ~self.scene.ray_test(
                shape.spawn_ray(mi.Vector3f(peer.sun)),
                f & (dr.dot(n, mi.Vector3f(peer.sun)) > 0.18),
            )
            ok = f & valid_lit & bright & same & px & (front > 0.17) & (busy > 0.075)
            weight = dr.detach(
                dr.select(ok, dr.clip(front, 0.0, 1.0) * dr.clip(busy, 0.0, 1.0), 0.0)
            )
            colour = mi.Color3f(*peer.rgb.eval(q)) - dr.log(
                dr.maximum(peer.irradiance(n), 0.065)
            )
            d = colour - target
            average = (d.x + d.y + d.z) / 3
            chrom = (
                dr.abs(d.x - average) + dr.abs(d.y - average) + dr.abs(d.z - average)
            )
            signal_b = mi.Point2f(*peer.pattern.eval(q))
            texture = signal_b - signal_a
            rho = lambda x: dr.sqrt(dr.square(x) + 0.024**2) - 0.024
            err = (
                0.25 * rho(average)
                + 0.19 * chrom
                + 0.8 * rho(texture.x)
                + 0.5 * rho(texture.y)
            )
            weights.append(weight)
            errors.append(err)
        return errors, weights


class Controls:
    def __init__(self, points, normals, fixed, count, limit):
        lo = points.min(0)
        hi = points.max(0)
        width = hi - lo
        dims = tuple(
            np.maximum(2, np.ceil(count * width / width.max()).astype(int)) + 1
        )
        self.dims = dims
        xyz = (points - lo) / width * (np.asarray(dims) - 1)
        cell = np.minimum(xyz.astype(int), np.array(dims) - 2)
        fraction = np.clip(xyz - cell, 0, 1)
        self.parts = []
        for a in np.ndindex(2, 2, 2):
            w = np.prod(np.where(a, fraction, 1 - fraction), axis=1)
            self.parts.append(
                (
                    mi.UInt(np.ravel_multi_index((cell + a).T, dims)),
                    mi.Float(w.astype("f4")),
                )
            )
        self.p = mi.Point3f(points.astype("f4").T)
        self.n = mi.Vector3f((normals * fixed[:, None] * limit).astype("f4").T)
        grid = np.arange(np.prod(dims)).reshape(dims)
        self.edges = [
            (
                mi.UInt(np.take(grid, range(k - 1), axis=ax).ravel()),
                mi.UInt(np.take(grid, range(1, k), axis=ax).ravel()),
            )
            for ax, k in enumerate(dims)
        ]

    def apply(self, value, gain=1.0):
        value = dr.tanh(value)
        shift = sum(dr.gather(mi.Float, value, i) * w for i, w in self.parts)
        prior = 0.0015 * dr.mean(dr.square(value))
        for a, b in self.edges:
            prior += 0.0008 * dr.mean(
                dr.square(dr.gather(mi.Float, value, a) - dr.gather(mi.Float, value, b))
            )
        return self.p + self.n * shift * gain, prior


def relevant(view, peers):
    a = view.camera.back
    return [
        v for v in peers if v.name != view.name and 0.12 <= a @ v.camera.back <= 0.989
    ]


def pictures(sources, lighting, side):
    return [
        PhotoView(source, lighting, side, 8731 + i * 17)
        for i, source in enumerate(sources)
        if not source.name.endswith("(low side)")
    ]


def score(surface, holdout, train, count=3600, region=None):
    results = {}
    for view in holdout:
        peers = relevant(view, train)
        errors, weights = surface.colour_loss(view, peers, count, 0.85, region)
        if not len(errors):
            continue
        terms = [np.asarray(e).copy() for e in errors]
        support = [np.asarray(w).copy() for w in weights]
        results[view.name] = (np.stack(terms), np.stack(support))
    return results


def gate(before, after):
    scores = {}
    for key, (a, w1) in before.items():
        reference_count = int((w1 > 0).sum())
        if reference_count < 70:
            continue
        if key not in after:
            scores[key] = {"before": None, "after": None, "comparisons": 0, "lost_coverage": 1.0}
            continue
        b, w2 = after[key]
        usable = (w1 > 0.0) & (w2 > 0.0)
        n = int(usable.sum())
        weight = np.minimum(w1[usable], w2[usable])
        start = float(np.average(a[usable], weights=weight)) if n >= 70 else None
        end = float(np.average(b[usable], weights=weight)) if n >= 70 else None
        scores[key] = {
            "before": start,
            "after": end,
            "comparisons": n,
            "lost_coverage": 1.0 - n / reference_count,
        }
    return scores


def accept_colours(metrics):
    if not metrics or any(a["before"] is None or a["after"] is None for a in metrics.values()):
        return False
    gain = np.mean([a["before"] - a["after"] for a in metrics.values()])
    return bool(
        gain >= 0.00015
        and any(a["after"] < a["before"] * 0.998 for a in metrics.values())
        and max(a["lost_coverage"] for a in metrics.values()) <= 0.04
    )


def choose(
    points, faces, candidates, sources, recipe, reserve, shape_check, region=None
):
    """Accept a geometric proposal only when an untrained camera transfers pigment better."""
    start_renderer()
    cams = pictures(sources, recipe, 328)
    hold = [v for v in cams if v.name in reserve]
    train = [v for v in cams if v.name not in reserve]
    count = 18000 if region is not None else 4600
    with dr.suspend_grad():
        base = Surface(points, faces, vertex_normals(points, faces))
        before = score(base, hold, train, count, region)
        report = []
        for name, proposal in candidates:
            surface = Surface(proposal, faces, vertex_normals(proposal, faces))
            checked = gate(before, score(surface, hold, train, count, region))
            good = accept_colours(checked) and shape_check(points, proposal, faces)
            report.append({"proposal": name, "accepted": good, "checked": checked})
            if good:
                return proposal, report
    return points, report


def outline_gate(views, margin=0.0035):
    cameras = []
    for view in views:
        if view.mask is None:
            continue
        cam = view.camera
        scale = min(1.0, 300 / max(cam.size))
        shape = tuple(np.ceil(np.array(cam.size) * scale).astype(int))
        mask = cv2.resize(view.mask, shape, interpolation=cv2.INTER_NEAREST)
        cameras.append((cam, np.array(shape) / cam.size, shape, mask))

    def validate(before, after, tri, *, check_motion=True):
        for cam, scale, size, mask in cameras:
            want = mask == 255
            known = mask != 127
            scores = []
            for p in (before, after):
                xy, _ = cam.project(p)
                seen = raster.silhouette((xy * scale)[tri], size)
                scores.append(
                    ((want ^ seen) & known).sum()
                    / max(1, ((want | seen) & known).sum())
                )
            if scores[1] > scores[0] + margin:
                return False
        return not check_motion or valid_motion(before, after, tri)

    return validate


def fit(points, quads, sources, recipe, marks, contacts, reserve, check_shape=None):
    start_renderer()
    tri = carved_mesh.triangulate(points, quads)
    light = fitviews.read_light(recipe, [])
    if not light:
        raise ValueError(
            "The colour fit needs recorded directional and environment lighting."
        )
    stages = []
    initial = points.copy()
    for siden, steps, div, limit in [
        (176, 30, 6, 0.026),
        (328, 42, 12, 0.013),
        (512, 26, 24, 0.006),
    ]:
        cams = pictures(sources, recipe, siden)
        hold = [v for v in cams if v.name in reserve]
        train = [v for v in cams if v.name not in reserve]
        if not train or not hold:
            raise ValueError("Need a disjoint training and appearance-check set.")
        norm = vertex_normals(points, tri)
        surface = Surface(points, tri, norm)
        length = float(np.ptp(points, axis=0).max())
        xyz = np.array(
            [m.xyz for m in marks.values() if m.kind in ("triangulated", "cast shadow")]
        ).reshape(-1, 3)
        weight = np.ones(len(points))
        mark_ids = np.empty(0, np.uint32)
        witness_xyz = np.empty((0, 3), np.float32)
        if len(xyz):
            nearest, ids = cKDTree(points).query(xyz)
            valid = nearest < max(2.1, 0.012 * length)
            mark_ids = ids[valid].astype("u4")
            witness_xyz = xyz[valid].astype("f4")
        for c in contacts:
            if c.trim:
                weight = np.minimum(weight, np.clip(abs(c.measure(points)) / 0.8, 0, 1))
        controls = Controls(points, norm, weight, div, limit * length)
        opt = dr.opt.Adam(lr=0.10)
        opt["controls"] = dr.zeros(mi.Float, int(np.prod(controls.dims)))
        with dr.suspend_grad():
            base = score(surface, hold, train)
        rng = np.random.default_rng(19 + div)
        for i in range(steps):
            view = train[i % len(train)]
            peers = relevant(view, train)
            if not peers:
                continue
            chosen = rng.choice(len(peers), min(3, len(peers)), replace=False)
            p, prior = controls.apply(opt["controls"])
            surface.update(p)
            errors, weights = surface.colour_loss(
                view, [peers[j] for j in chosen], 1600, max(0.75, 0.004 * length)
            )
            if not errors:
                continue
            loss = sum(dr.sum(err * w) for err, w in zip(errors, weights)) / (
                1.0 + sum(dr.sum(w) for w in weights)
            )
            if len(mark_ids):
                dist = dr.dot(
                    mi.Point3f(
                        *(
                            dr.gather(mi.Float, p[k], mi.UInt(mark_ids))
                            for k in range(3)
                        )
                    )
                    - mi.Point3f(witness_xyz.T),
                    mi.Vector3f(norm[mark_ids].astype("f4").T),
                )
                prior += 0.0008 * dr.mean(dr.square(dist))
            dr.backward(loss + prior)
            opt.step()
        row = {"pixels": siden, "committed": False}
        with dr.suspend_grad():
            for fraction in (1.0, 0.5, 0.25):
                pos, _ = controls.apply(opt["controls"], fraction)
                surface.update(pos)
                after = score(surface, hold, train)
                metrics = gate(base, after)
                row["checked"] = metrics
                if not accept_colours(metrics):
                    continue
                improvement = np.mean(
                    [(a["after"] - a["before"]) for a in metrics.values()]
                )
                candidate = np.asarray(pos).T.copy()
                if check_shape is not None and not check_shape(points, candidate, tri):
                    continue
                points = candidate
                row.update(
                    committed=True,
                    strength=fraction,
                    mean_colour_change=float(improvement),
                )
                break
        stages.append(row)
    return points, {
        "stages": stages,
        "max_displacement_mm": float(np.linalg.norm(points - initial, axis=1).max()),
        "renderer": {
            "engine": "Mitsuba",
            "version": mi.__version__,
            "variant": mi.variant(),
            "drjit": dr.__version__,
        },
    }
