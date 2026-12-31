"""Fit simple parts in the camera of the source. No triangles from the proxy are exported."""

from copy import deepcopy
import json
from itertools import product
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.optimize import least_squares

from . import camera, depth, fit, measure, recesses, residual, stock, turning


def _plane(uv, y, view):
    """Intersect the source rays with a machine plane at depth y."""
    points = np.array(uv, dtype=float)
    d = np.concatenate(((points-view["centre_px"])/view["focal_px"],
                        np.ones((*points.shape[:-1], 1))), axis=-1) @ np.array(view["basis"])
    eye = -np.array(view["translation_mm"]) @ np.array(view["basis"])
    return eye+d*((y-eye[1])/d[..., 1:2])


def _front(xyz, view):
    return np.array(view["origin_px"])+np.asarray(xyz)[..., [0, 2]]*[1, -1]/view["mm_per_px"]


def _edge_error(points, outlines):
    return np.minimum.reduce([_residual(points, path) for path in outlines])


def _rod(a, b, radius, sides=32):
    axis = b-a
    if np.linalg.norm(axis) < 1e-6:
        raise ValueError("coincident rod endpoints")
    axis /= np.linalg.norm(axis)
    x = np.cross(axis, np.eye(3)[np.argmin(abs(axis))])
    x /= np.linalg.norm(x)
    y = np.cross(axis, x)
    theta = np.arange(sides)*2*np.pi/sides
    ring = radius*(np.cos(theta)[:, None]*x+np.sin(theta)[:, None]*y)
    return np.vstack((a+ring, b+ring))


def _box(a, b):
    return np.array(list(product(*zip(a, b))))


def _outline(vertices, view):
    screen = camera.project(vertices, view)[:, :2]
    return cv2.convexHull(screen.astype("f")).reshape(-1, 2).astype(float)


def _residual(points, polygon):
    """Distances from observed pixels to the rendered silhouette segments."""
    edge = np.roll(polygon, -1, axis=0)-polygon
    delta = points[:, None, :]-polygon
    t = (delta*edge).sum(2)/np.maximum((edge*edge).sum(1), 1e-8)
    r = delta-edge*np.clip(t, 0., 1.)[..., None]
    return np.sqrt(np.min((r*r).sum(2), axis=1))


def _adjust(start, bounds, builder, evidence, view, sections=None):
    """Fit only observable front dimensions. Depth must come from the proxy cut."""
    sample = evidence[::max(1, len(evidence)//240)]
    span = np.ptp(sample, axis=0).max()

    def cost(x):
        if sections is None:
            distances = _residual(sample, _outline(builder(x), view))
        else:
            distances = _edge_error(sample, [_outline(vertices, view) for vertices in sections(x)])
        return np.r_[distances, (x-start)/bounds*.022*span*np.sqrt(len(sample))]

    result = least_squares(cost, start, bounds=(start-bounds, start+bounds), diff_step=.001,
                           max_nfev=16, loss="soft_l1", f_scale=max(1., .012*span))
    return result.x


def deproject(result):
    """Convert ray intersections into per-pixel depths in the reading's unit."""
    view, near, far, ids, _ = result
    r, u = np.nonzero(ids >= 0)
    surfaces = []
    for screen, fill in ((near, np.inf), (far, -np.inf)):
        data = np.full_like(near, fill)
        points = camera.unproject(np.column_stack((u, r, screen[r, u])), view)
        data[r, u] = points[:, 1]/view["mm_per_px"]
        surfaces.append(data)
    return tuple(surfaces)


class Cut:
    """The front and back points of the solid inside one visible mask."""

    def __init__(self, result, mask, occlusion):
        self.view, near, far, ids, normals = result
        self.k = self.view["mm_per_px"]
        self.mask = mask
        use = mask & (ids >= 0)
        v, u = np.nonzero(use)
        if len(u) < 12:
            raise ValueError("too little overlap with the generated solid")
        self.front = camera.unproject(np.column_stack((u, v, near[use])), self.view)
        self.rear = camera.unproject(np.column_stack((u, v, far[use])), self.view)
        self.normal = normals[ids[use]]
        self.above = self.normal[:, 2] > .82
        self.top = np.zeros_like(mask)
        self.top[use] = self.above
        self.facing = self.normal[:, 1] < -.82
        self.frontal = np.zeros_like(mask)
        self.frontal[use] = self.facing
        self.visible = float(len(u)/mask.sum())
        self.centre = float(np.median((self.front[:, 1]+self.rear[:, 1])*.5))
        self.low, self.high = np.percentile(self.front, [1, 99], axis=0)
        self.low[1] = np.percentile(self.front[:, 1], 2)
        self.high[1] = np.percentile(self.rear[:, 1], 98)
        self.occlusion = occlusion
        edge = depth._edges(mask)
        seen = edge & ~occlusion
        self.edge = np.argwhere(seen if seen.sum() > max(12, .2*edge.sum()) else edge)[:, ::-1]
        self.span = float(max(1, np.ptp(self.edge, axis=0).max()))
        self.path = None
        self.report = dict(visible=round(self.visible, 4), top_share=round(float(self.above.mean()), 4),
                           front_share=round(float(self.facing.mean()), 4))

    def score(self, path, primitive, middle, width, holes=()):
        self.path = path
        self.holes = holes
        errors = _edge_error(self.edge[::max(1, len(self.edge)//512)], [path, *holes])
        error = float(np.percentile(errors, 95))
        limit = max(1.5, .03*self.span)
        self.report.update(primitive=primitive, middle_mm=round(float(middle), 3), depth_mm=round(float(width), 3),
                           p95_share=round(error/self.span, 5), p95_px=round(error, 3), limit_px=round(limit, 3),
                           median_px=round(float(np.median(errors)), 3), worst_px=round(float(max(errors)), 3))
        self.report["accepted"] = error <= limit and self.visible >= .5

    def block(self, part):
        lo, hi = self.low.copy(), self.high.copy()
        # Visible horizontal faces constrain height directly. Their projected
        # length is largely depth, especially for a low, receding base.
        if self.above.mean() > .06:
            z = self.front[self.above, 2]
            if np.ptp(np.percentile(z, [15, 85])) < .42*(hi[2]-lo[2]):
                hi[2] = np.median(z)
        if self.facing.mean() > .04:
            lo[2] = np.percentile(self.front[self.facing, 2], 1)
        if (hi-lo).min() < self.k:
            raise ValueError("no consistent front and upper faces")
        start = np.array([lo[0], hi[0], lo[2], hi[2], hi[1]])
        bounds = np.r_[np.repeat((hi-lo)[[0, 2]], 2)*.19, .85*(hi[1]-lo[1])]

        def solid(params):
            x0, x1, z0, z1, back = params
            return _box([x0, lo[1], z0], [x1, back, z1])

        fitted = _adjust(start, bounds, solid, self.edge, self.view)
        x0, x1, z0, z1, hi[1] = fitted
        points = np.array([[x0, 0, z1], [x1, 0, z0]])
        part["box"] = _front(points, self.view).round(2).ravel().tolist()
        part["side"] = np.round([lo[1]/self.k, hi[1]/self.k], 2).tolist()
        self.face_y = lo[1]
        self.score(_outline(solid(fitted), self.view), "block", (lo[1]+hi[1])/2, hi[1]-lo[1])

    def bar(self, part, middle=None, measured=False):
        line = np.array(part["line"])
        y = self.centre if middle is None else middle
        pair = _plane(line, y, self.view)
        axis = pair[1]-pair[0]
        length = np.linalg.norm(axis)
        axis /= length
        if abs(axis).max() > .997:
            axis = np.sign(axis)*np.eye(3)[abs(axis).argmax()]
        left = np.cross([0, 1, 0], axis)
        centre = pair.mean(0)
        radius = part["width"]*.5*length/np.linalg.norm(line[0]-line[1])
        start = np.array([centre @ axis, centre @ left, length*.5, radius])
        bounds = np.array([.06*length, .36*radius, .05*length, .25*radius])
        if measured:
            # A long featureless shank cannot locate a small end collar.
            # Do not let its many edge samples drag the end away.
            bounds[[0, 2]] = min(.05*length, max(self.k, .04*radius))

        def ends(q):
            c = axis*q[0]+left*q[1]+[0., y, 0.]
            return c-axis*q[2], c+axis*q[2]

        def solid(q):
            return _rod(*ends(q), q[3])

        # Optimizing a uniform cylinder over a collar and a narrower shank
        # would make both diameters wrong. Fit the measured sections together.
        def sections(q):
            ring = _rod(np.zeros(3), axis, 1.)[:32]
            a, b = ends(q)
            centres = a+curve[:, :1]*(b-a)
            circles = centres[:, None]+ring*curve[:, 1:, None]*q[3]
            for first, last in zip(circles, circles[1:]):
                yield np.vstack((first, last))

        if "profile" in part:
            curve = np.array(part["profile"], float)
            curve /= [curve[-1, 0], part["width"]/2]
        params = _adjust(start, bounds, solid, self.edge, self.view, sections if "profile" in part else None)
        part["line"] = _front(np.array(ends(params)), self.view).round(2).tolist()
        part["width"] = round(float(2*params[3]/self.k), 2)
        path = _outline(solid(params), self.view)
        if "profile" in part:
            profile = np.array(part["profile"], float)
            profile[:, 0] *= 2*params[2]/self.k/max(profile[-1, 0], 1e-6)
            profile[:, 1] *= params[3]/radius*length/np.linalg.norm(line[0]-line[1])/self.k
            part["profile"] = profile.round(2).tolist()
            path = self.lathe(ends(params), profile*self.k)
        self.score(path, "chain" if part["kind"] == "chain" else "round bar", y, 2*params[3])

    def lathe(self, ends, profile):
        axis = ends[1]-ends[0]
        axis /= np.linalg.norm(axis)
        disk = _rod(np.zeros(3), axis, 1., 64)[:64]
        path = np.zeros_like(self.mask, dtype="uint8")
        for (s0, r0), (s1, r1) in zip(profile, profile[1:]):
            span = ends[0]+np.vstack((axis*s0+disk*r0, axis*s1+disk*r1))
            cv2.fillConvexPoly(path, np.rint(_outline(span, self.view)).astype("int32"), 1)
        return cv2.approxPolyDP(fit.outer(path), .8, True).reshape(-1, 2).astype(float)

    def turned(self, part, shape):
        """A stack of circular sections, with its tilt estimated at the measured rim."""
        y = self.centre
        ends = _plane(shape["line"], y, self.view)
        ends[:, 0] = ends[:, 0].mean()
        scale = np.linalg.norm(ends[1]-ends[0])/np.linalg.norm(np.subtract(*shape["line"]))
        profile = np.array(shape["profile"])*scale
        self.score(self.lathe(ends, profile), "turned profile", y, 2*profile[:, 1].max())
        self.report["rim"] = shape["rim"]
        for name in ("outline", "box", "openings", "side"):
            part.pop(name, None)
        part.update(line=_front(ends, self.view).round(2).tolist(), width=round(shape["width"]*scale/self.k, 2),
                    profile=(profile/self.k).round(4).tolist())
        if "inner_profile" in shape:
            part.update(inner_profile=(np.array(shape["inner_profile"])*scale/self.k).round(4).tolist(),
                        assumed=shape["assumed"])

    def stock(self, part, gray, middle):
        """Use surface brightness to discriminate a flat strap from a turned bar."""
        sections = stock.measure(self.mask, gray, part["line"], part["width"])
        if sections is None:
            self.bar(part, middle)
            return
        self.report["across_light"] = sections["across_light"]
        if "outline" not in sections:
            if "profile" in sections:
                part.update(line=sections["line"], profile=sections["profile"])
            self.bar(part, middle, measured="profile" in sections)
            return
        path = sections["outline"]
        y = self.centre if middle is None else middle
        width = self.high[1]-self.low[1] if middle is None else self.k*part["width"]
        part.update(outline=_front(_plane(path, y, self.view), self.view).round(2).tolist(),
                    side=np.round([(y-width*.5)/self.k, (y+width*.5)/self.k], 2).tolist())
        for field in ("line", "width", "profile"):
            part.pop(field, None)
        self.score(path, "flat bar", y, width)

    def face(self, part, thin, gray, middle=None):
        # Face-on pieces can hide a very deep support. Sample the near
        # surface, never carry the whole depth through an enclosed detail.
        y = np.median(self.front[self.facing, 1]) if self.facing.any() else self.low[1]
        if thin or middle is not None:
            y = 0. if middle is None else middle
        self.face_y = y
        size = np.ptp(self.front, axis=0)
        width = self.high[1]-self.low[1]
        if part.get("depth", {}).get("trust", 0) < .5:
            width = max(self.k, np.percentile(self.front[:, 1], 85)-self.low[1])

        def pixels(uv):
            return _front(_plane(uv, y, self.view), self.view).round(2).tolist()

        if "circle" in part:
            x, v, r = part["circle"]
            if not part.get("bore") and not part.get("spokes"):
                # A face behind a hub can have interior mask edges. Only
                # compare its exposed outer edge with the disc silhouette.
                edge = fit.outer(self.mask).reshape(-1, 2)
                exposed = edge[~self.occlusion[edge[:, 1], edge[:, 0]]]
                self.edge = exposed if len(exposed) > .2*len(edge) else edge
            if len(part.get("row", [])) == 1:
                # The bounding rectangle includes bevel highlights and isolated
                # mask pixels. Fit the circular seat to all visible edge samples.
                measured = fit.outer(self.mask).reshape(-1, 2)
                fit_radius = least_squares(lambda q: np.linalg.norm(measured-q[:2], axis=1)-q[2],
                                           [x, v, r], loss="soft_l1")
                if np.linalg.norm(fit_radius.x-[x, v, r]) < .15*r:
                    x, v, r = fit_radius.x
                    part["row"] = [[x, v]]
                    self.edge = measured
            centre = _plane([x, v], y, self.view)
            radius = np.linalg.norm(_plane([x+r, v], y, self.view)-centre)
            part["circle"] = [*pixels([x, v]), round(float(radius/self.k), 2)]
            for key in ("bore", "rim", "hub", "spoke_width"):
                if key in part:
                    part[key] = round(part[key]*radius/(r*self.k), 2)
            if "row" in part:
                part["row"] = pixels(part["row"])
            angle = np.linspace(0., 2*np.pi, 72, endpoint=False)
            contour = centre+np.column_stack((np.cos(angle), np.zeros(72), np.sin(angle)))*radius
            holes = []
            if part.get("bore"):
                bore = centre+(contour-centre)*part["bore"]/part["circle"][2]
                holes.append(_outline(bore, self.view))
            self.score(_outline(contour, self.view), "ring" if part.get("bore") else "disc", y+width/2, width, holes)
            if part.get("bore"):
                # Compare the radial intensity trend of the face with its frontal normals.
                outside = part["circle"][2]
                inner = part["bore"]
                fraction = inner/outside
                strip = measure.polar(gray, (x, v), int(r), 360)
                band = strip[int(r*(fraction+.2*(1-fraction))):int(r*(1-.2*(1-fraction)))]
                if len(band) > 2:
                    trend = np.median(band, axis=1)
                    self.report["face_range"] = round(float(np.ptp(trend)), 2)
                    if np.ptp(trend) < 25 and self.facing.mean() > .45 and width > 2*(outside-inner)*self.k:
                        thickness = (outside-inner)*self.k
                        part["side"] = np.round([0., thickness/self.k], 2).tolist()
                        self.report.update(assumed="hidden rear of a flat annulus, use its radial wall width",
                                           depth_mm=round(thickness, 3))
        elif "outline" in part:
            points = _plane(part["outline"], y, self.view)
            part["outline"] = pixels(part["outline"])
            flat = (np.ptp(np.percentile(self.front[:, 1], [10, 90])) <= .1*max(size[0], size[2])
                    or self.facing.mean() > .74)
            contours = cv2.findContours(self.mask.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
            if len(contours) == 1:
                shell = np.zeros_like(self.mask, dtype="uint8")
                cv2.drawContours(shell, contours, -1, 1, 1)
                self.edge = np.argwhere(shell)[:, ::-1]
            self.score(camera.project(points, self.view)[:, :2], "plate" if flat else "unresolved", y+width/2, width)
            if not flat:
                self.report["accepted"] = False
                self.report["reason"] = "the visible surface is not flat"
            elif not thin:
                part["side"] = np.round([y/self.k, (y+width)/self.k], 2).tolist()
        if "openings" in part:
            part["openings"] = [pixels(row) for row in part["openings"]]


def _crossbar(part, driver, mask):
    """A broad transverse grip has a narrow axial hub continuous with a turning line."""
    if "line" not in driver or "outline" not in part:
        return None
    axis = np.subtract(*driver["line"])
    if abs(axis).max() < .98*np.linalg.norm(axis):
        return None
    vertical = abs(axis[1]) > abs(axis[0])
    ink = mask if vertical else mask.T
    row = ink.sum(1)
    wide = np.flatnonzero(row > .5*row.max())
    if len(wide) < 3 or row.max() < 4*len(wide) or np.ptp(wide) > 1.15*len(wide):
        return None
    # Choose the side that meets the axial part, stopping at its measured end.
    tip = np.array(driver["line"])[:, 1 if vertical else 0]
    stop = round(tip[np.argmin(abs(tip-wide.mean()))])
    lo, hi = ((wide[-1]+1, stop) if stop > wide.mean() else (stop, wide[0]))
    if hi-lo < 4:
        return None
    hub = np.zeros_like(ink)
    hub[lo:hi] = ink[lo:hi]
    if hub.sum() < .1*ink.sum():
        return None
    y, x = np.nonzero(hub)
    width = np.ptp(np.percentile(x, [2, 98]))+1
    shaft = np.mean(driver["line"], axis=0)[0 if vertical else 1]
    if width > .35*row.max() or abs(np.median(x)-shaft) > .25*width or np.ptp(y) < .8*width:
        return None
    hub[:, abs(np.arange(hub.shape[1])-shaft) > .68*width] = False
    bar = ink & ~hub
    bar[abs(np.arange(len(ink))-wide.mean()) > .7*len(wide)] = False
    return (hub, bar) if vertical else (hub.T, bar.T)


def _separate_grips(reading, masks, folder):
    parts = {p["id"]: p for p in reading["parts"]}
    links = {q["part"]: q for q in reading["relations"] if q.get("on")}
    for name, link in links.items():
        carrier = link["on"]
        if (link["how"] != "fixed" or links.get(carrier, {}).get("how") not in ("turns", "screws")
                or parts[name]["kind"] != "lever"):
            continue
        pieces = _crossbar(parts[name], parts[carrier], masks[name])
        if pieces is None:
            continue
        hub, cross = pieces
        shape = fit.line_shape(hub, "rod")
        handle = fit.line_shape(cross, "rod")
        current = parts[name]
        key = name+"_bar"
        current.pop("outline")
        current.pop("openings", None)
        current.update(kind="shaft", **shape)
        extra = dict(id=key, kind="lever", layer=current["layer"],
                     color=current["color"], **handle)
        reading["parts"].append(extra)
        reading["relations"].append(dict(part=key, how="fixed", on=name))
        # Preserve the original segment beside the inferred component masks.
        for which, area in ((current, hub), (extra, cross)):
            which["mask"] = f'masks/{which["id"]}_component.png'
            masks[which["id"]] = area
            Image.fromarray(area.astype("uint8")*255).save(folder/which["mask"])


def _sleeves(reading, masks, gray, folder):
    parts = {p["id"]: p for p in reading["parts"]}
    extensions, seams = {}, {}
    for link in reading["relations"]:
        if link["how"] != "swings" or "line" not in link:
            continue
        pivot, base = link["part"], link["on"]
        if "line" not in parts[pivot]:
            continue
        for fixed in reading["relations"]:
            leaf = fixed["part"]
            if fixed["how"] != "fixed" or fixed["on"] != pivot or "line" in parts[leaf]:
                continue
            match = residual.bridges(gray, parts[pivot], masks[leaf], masks[base], masks[pivot])
            if not match:
                continue
            extra, cuts = match
            seams[pivot] = cuts
            extensions[leaf] = extra
            for key in (leaf, base, pivot):
                masks[key] = masks[key] | extra if key == leaf else masks[key] & ~extra
                parts[key]["mask"] = f"masks/{key}_component.png"
                Image.fromarray(masks[key].astype("uint8")*255).save(folder/parts[key]["mask"])
    return extensions, seams


def _relieve_face(part, cut, gray, layer, attached, mate, thin, joint=None):
    if (cut.report.get("primitive") not in ("ring", "disc", "plate", "block") or "row" in part
            or "spokes" in part or cut.report["front_share"] < .45):
        return
    # Do not flatten the receding top and sides of a block onto its front.
    if "box" in part and (cut.report["top_share"] > .04 or cut.report["front_share"] < .85):
        return
    if joint is not None:
        def flat(edge):
            return _front(_plane(edge, cut.face_y, cut.view), cut.view).round(2).tolist()

        inner, outer = joint["inner"], joint["outer"]
        centre = np.array(joint["centre"])
        cut.report["joint"] = dict(centre=centre.round(2).tolist(), share=joint["share"],
                                   p95_px=joint["p95"], axes_px=np.ptp(inner, axis=0).round(2).tolist())
        if mate is not None:
            # The nominal diameter sets the axis. The two visible lips
            # need not be circles after camera correction.
            path = np.array(flat(inner))
            radius = np.linalg.norm(path-path.mean(0), axis=1).mean()
            part.update(circle=[*flat(centre), round(float(radius), 2)], outline=path.tolist())
            cut.score(inner, "disc", cut.report["middle_mm"], cut.report["depth_mm"])
        else:
            part.setdefault("openings", []).append(flat(outer))
            part.pop("bore", None)
            cut.holes = [outer]
    elif mate is not None:
        centre = _plane(mate["circle"][:2], cut.face_y, cut.view)
        a = np.arange(128)*np.pi/64
        ring = np.column_stack((np.cos(a), np.zeros(128), np.sin(a)))
        cut.path = _outline(centre+ring*part["circle"][2]*cut.k, cut.view)
    hidden = layer > part["layer"]
    # On thin silhouettes the proxy cannot distinguish printed marks from holes.
    openings = [] if thin else recesses.front(gray, cut.mask, cut.frontal)
    for edge in openings:
        part.setdefault("openings", []).append(_front(_plane(edge, cut.face_y, cut.view), cut.view).round(2).tolist())
    if openings:
        cut.report["dark_openings"] = len(openings)
        if "box" in part:
            x0, y0, x1, y1 = part.pop("box")
            part["outline"] = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    result = residual.contour(cut.mask, cut.path, hidden, cut.holes, attached,
                              .03*cut.span if mate is not None else 0.)
    if result is None:
        return
    contour, change = result
    part.pop("box", None)
    part["outline"] = _front(_plane(contour, cut.face_y, cut.view), cut.view).round(2).tolist()
    cut.report["residual"] = change
    cut.report["simple_p95_px"] = cut.report["p95_px"]
    cut.score(contour, cut.report["primitive"], cut.report["middle_mm"], cut.report["depth_mm"], cut.holes)


def _align(reading, before, reports, view):
    """A pivot or guide follows its measured support into the undistorted frame."""
    parts = {p["id"]: p for p in reading["parts"]}
    links = {q["part"]: q for q in reading["relations"] if q.get("on")}
    for q in links.values():
        body, carrier = parts[q["part"]], parts[q["on"]]
        if (q["how"] == "fixed" and "line" in body and "line" in carrier
                and "rim" in reports[carrier["id"]] and "profile" in body
                and reports[body["id"]].get("primitive") == "round bar"):
            # An upright ending on the narrow end of a turned support.
            # Both silhouettes must be concentric to within a small
            # fraction of the narrower diameter. Trim just the buried end.
            a, b = np.array(carrier["line"])
            line = np.array(body["line"])
            width = body["width"]
            if (abs(line[:, 0]-a[0]).max() < .15*width and
                    abs(line[1, 1]-a[1]) < .35*width and line[0, 1] < a[1] < b[1]):
                path = np.asarray(body["profile"])
                length = a[1]-line[0, 1]
                radius = np.interp(length, *path.T)
                body["line"] = [[a[0], line[0, 1]], a.tolist()]
                body["profile"] = np.vstack((path[path[:, 0] < length-.05], [length, radius])).round(3).tolist()
                reports[body["id"]]["axis_from"] = carrier["id"]
        if q["how"] == "fixed" and links.get(carrier["id"], {}).get("how") in ("screws", "turns"):
            if "line" in body and "line" in carrier:
                a, b = np.asarray(carrier["line"])
                c, d = np.asarray(body["line"])
                direction = (b-a)/np.linalg.norm(b-a)
                offset = direction @ (d-c)
                if abs(offset) > .985*np.linalg.norm(d-c):
                    start, end = sorted((direction @ (c-a), direction @ (d-a)))
                    length = np.linalg.norm(b-a)
                    if min(abs(end), abs(start-length)) <= max(body["width"], carrier["width"]):
                        delta = -end if abs(end) < abs(start-length) else length-start
                        body["line"] = np.round([a+(start+delta)*direction,
                                                 a+(end+delta)*direction], 2).tolist()
                        reports[body["id"]]["axis_from"] = carrier["id"]
        if "line" in q:
            candidates = [k for k, p in before.items() if p.get("line") == q["line"]]
            if candidates and "line" in parts[candidates[0]]:
                q["line"] = parts[candidates[0]]["line"]
        if "at" not in q:
            continue
        point = np.array(q["at"])
        centres = [k for k, p in before.items() if p.get("circle", [])[:2] == q["at"]]
        if centres:
            q["at"] = parts[centres[0]]["circle"][:2]
        elif reports[carrier["id"]].get("primitive") == "flat bar":
            y = reports[carrier["id"]]["middle_mm"]
            q["at"] = _front(_plane(point, y, view), view).round(2).tolist()
        elif "line" in carrier and "line" in before[carrier["id"]]:
            a, b = np.asarray(before[carrier["id"]]["line"])
            fraction = ((point-a) @ (b-a))/max(1e-6, (b-a) @ (b-a))
            x, y = np.asarray(carrier["line"])
            q["at"] = (x+fraction*(y-x)).round(2).tolist()
    for q in links.values():
        p = parts[q["part"]]
        if q["how"] == "fixed" and p["kind"] == "lever" and "line" in p:
            carrier = parts[q["on"]]
            if "axis_from" in reports[carrier["id"]]:
                line = np.array(p["line"])
                index = np.argmin([np.linalg.norm(a-line.mean(0)) for a in carrier["line"]])
                end, back = np.asarray(carrier["line"])[[index, 1-index]]
                unit = (end-back)/np.linalg.norm(end-back)
                middle = end + unit*((line.mean(0)-end) @ unit)
                carrier["line"][index] = middle.round(2).tolist()
                if "profile" in carrier:
                    # Extend the hidden end only, leaving visible shoulders in place.
                    profile = np.array(carrier["profile"], float)
                    length = np.linalg.norm(middle-back)
                    if length < profile[-1, 0]:
                        profile[:, 0] *= length/profile[-1, 0]
                    elif index == 0:
                        profile[1:, 0] += length-profile[-1, 0]
                    else:
                        profile[-1, 0] = length
                    carrier["profile"] = profile.round(2).tolist()
                p["line"] = (line-line.mean(0)+middle).round(2).tolist()
                reports[p["id"]]["axis_from"] = carrier["id"]


def refit(reading, folder, projection):
    folder = Path(folder)
    original = deepcopy(reading)
    view = projection[0]
    canvas = np.array(Image.open(folder/"front.png").convert("RGB"))
    gray = cv2.cvtColor(canvas, cv2.COLOR_RGB2GRAY)
    masks = {p["id"]: np.array(Image.open(folder/p["mask"]).convert("L")) > 127 for p in reading["parts"]}
    _separate_grips(reading, masks, folder)
    _split_neck(reading, masks, folder)
    extensions, seams = _sleeves(reading, masks, gray, folder)
    before = {p["id"]: deepcopy(p) for p in reading["parts"]}
    joints = {}
    for frame in before.values():
        for member in before.values():
            if _mating(frame, member):
                seam = turning.joint(gray, member["circle"], extensions.get(member["id"]))
                if seam is not None:
                    joints[frame["id"]] = joints[member["id"]] = seam
    reports = {}
    layer = np.full(canvas.shape[:2], -1, dtype="int32")
    for p in reading["parts"]:
        layer[masks[p["id"]]] = p["layer"]
    neighbours = cv2.dilate(layer.astype("f"), np.ones((7, 7), "uint8"))
    # When the far surface lies behind a filled hole, the proxy's front is
    # displaced by the invented back. Use the centre plane for its visible fittings.
    near_ring = set()
    for ring in reading["parts"]:
        if "bore" in ring and "circle" in ring:
            x, y, radius = ring["circle"]
            for p in reading["parts"]:
                if "circle" in p:
                    point = p["circle"][:2]
                elif "line" in p:
                    point = np.mean(p["line"], axis=0)
                else:
                    point = np.mean(p["outline"], axis=0) if "outline" in p else None
                if point is not None and np.linalg.norm(np.array(point)-[x, y]) < 1.1*radius:
                    near_ring.add(p["id"])
    for p in reading["parts"]:
        key = p["id"]
        mask = masks[key]
        try:
            covering = ((layer >= p["layer"]) & ~mask).astype("uint8")
            occlusion = cv2.dilate(covering, np.ones((5, 5), "uint8")) != 0
            cut = Cut(projection, mask, occlusion | (neighbours > p["layer"]))
            thin = (p["kind"] in ("chain", "rod", "spring", "screw", "bolt") or
                    camera.thin(mask, reading["scale"]["px"]))
            profile = None if thin or "circle" in p else turning.rim_profile(mask)
            if profile:
                turning.detail(profile, gray)
                cut.turned(p, profile)
            elif "line" in p and p["kind"] in ("rod", "shaft", "lever") and "circle" not in p:
                cut.stock(p, gray, 0. if thin or key in near_ring else None)
            elif "line" in p:
                # Thin parts use the picture and the common mechanism plane.
                cut.bar(p, 0. if thin or key in near_ring else None)
            elif "box" in p:
                cut.block(p)
                axes = [(before[q["part"]], masks[q["part"]]) for q in reading["relations"]
                        if q["how"] == "screws" and (q["on"] == key or any(
                            r.get("on") == q["part"] and r["part"] == key for r in reading["relations"]))
                        and "line" in before[q["part"]]]

                def horizontal(uv, y):
                    return _front(_plane(uv, y*cut.k, view), view)[:, 0]

                cuts, evidence = recesses.measure(gray, mask, cut.top, p, axes, horizontal)
                if cuts:
                    p["top_openings"] = cuts
                    cut.report["top_openings"] = evidence
            else:
                cut.face(p, thin, gray, 0. if key in near_ring else None)
            mate = next((q for q in before.values() if _mating(q, before[key])), None)
            _relieve_face(p, cut, gray, layer, extensions.get(key), mate, thin, joints.get(key))
            if key in seams:
                cut.report["seams"] = seams[key]
                p["seams"] = seams[key]
            if key in extensions:
                cut.report["attachment"] = "material between paired transverse seams and a fixed face"
            if thin:
                cut.report["source"] = "picture"
                if "depth" in p:
                    p["depth"]["trust"] = min(p["depth"]["trust"], .3)
            colour = (20, 176, 138) if cut.report.get("accepted") else (235, 71, 51)
            if cut.path is not None:
                for path in [cut.path, *cut.holes]:
                    cv2.polylines(canvas, [np.rint(path).astype("int32")], True, colour, 2, cv2.LINE_AA)
            for entry in cut.report.get("top_openings", []):
                xy = tuple(np.rint(entry["at"]).astype(int))
                cv2.ellipse(canvas, xy, (round(entry["width"]/2), 3), 0, 0, 360, colour, 1, cv2.LINE_AA)
            reports[key] = cut.report
        except ValueError as exc:
            reports[key] = dict(accepted=False, reason=str(exc))
    fit.common(reading["parts"], reports)
    _align(reading, before, reports, view)
    _mates(reading, original, reports)
    _relief(reading, original, gray, view, reports, folder)
    _axes(reading, reports)
    _eyes(reading, before, original, view, reports, folder, canvas)
    Image.fromarray(canvas).save(folder/"fitted.png")
    (folder/"fits.json").write_text(json.dumps(reports, indent=2)+"\n")
    return reports


def _split_neck(reading, masks, folder):
    """Restore fragments of a flared support misassigned to the shaft above it."""
    parts = {p["id"]: p for p in reading["parts"]}
    for q in reading["relations"]:
        if q["how"] != "fixed":
            continue
        stem, support = parts[q["part"]], parts[q["on"]]
        if "line" not in stem or stem["kind"] not in ("shaft", "rod"):
            continue
        a, b = np.array(stem["line"])
        width = stem["width"]
        if abs(a[0]-b[0]) > .1*width or b[1]-a[1] < 3*width:
            continue
        shape = turning.rim_profile(masks[support["id"]])
        if not shape:
            continue
        x, y = shape["line"][0]
        if (abs(x-a[0]) > .15*width or not 0 < b[1]-y < width or
                shape["rim"]["centre"][1] <= y or shape["profile"][0][1] > width):
            continue
        v, u = np.nonzero(masks[stem["id"]])
        r = np.interp(v-y, *np.asarray(shape["profile"]).T)
        inside = (v >= y) & (abs(u-x) <= r+1)
        if not inside.any():
            continue
        for part, value in ((stem, False), (support, True)):
            mask = masks[part["id"]]
            mask[v[inside], u[inside]] = value
            Image.fromarray(mask.astype("uint8")*255).save(folder/part["mask"])
        stem.update(fit.line_shape(masks[stem["id"]], stem["kind"]))


def _relief(reading, original, gray, view, reports, folder):
    """Concentric closed brightness steps on a moving face form a boss and cap."""
    parts = {p["id"]: p for p in reading["parts"]}
    for relation in list(reading["relations"]):
        if relation["how"] != "turns" or "at" not in relation:
            continue
        name = relation["part"]
        part = parts[name]
        if "outline" not in part:
            continue
        centre = np.array(next(q["at"] for q in original["relations"] if q["part"] == name))
        path = np.array(next(p["outline"] for p in original["parts"] if p["id"] == name))
        reach = np.linalg.norm(path-centre, axis=1).max()
        if reach < 20:
            continue
        candidates = [q for q in measure.circles(gray) if np.linalg.norm(centre-q[:2]) < .12*reach
                      and .08*reach < q[2] < .6*reach]
        if not candidates:
            continue
        peak = np.array(candidates[0][:2])
        radius = .64*reach
        levels = turning.steps(gray, peak, radius)
        if len(levels) < 2:
            continue
        inner, outer = levels[0], levels[-1]
        if not .25*outer < inner < .88*outer:
            continue
        y = reports[name].get("middle_mm", 0.)-reports[name].get("depth_mm", 0.)/2
        scale = np.linalg.norm(np.subtract(*_plane([peak, peak+[outer, 0]], y, view)))/view["mm_per_px"]/outer
        middle = relation["at"]
        pad = (outer-inner)*scale*.25
        for suffix, size, hole, height in (("rim", outer, inner, pad), ("button", inner, 0., .7*pad)):
            key = name+"_"+suffix
            raised = dict(id=key, kind="bearing", circle=[*middle, round(size*scale, 2)],
                          side=[0., round(height, 2)], color=part["color"], layer=part["layer"]+1)
            if hole:
                raised["bore"] = round(hole*scale, 2)
            yy, xx = np.ogrid[:gray.shape[0], :gray.shape[1]]
            r2 = (xx-peak[0])**2+(yy-peak[1])**2
            area = (r2 <= size**2) & (r2 > hole**2)
            raised["mask"] = f"masks/{key}.png"
            Image.fromarray(area.astype("uint8")*255).save(folder/raised["mask"])
            reading["parts"].append(raised)
            reading["relations"].append(dict(part=key, how="fixed", on=name))
            reports[key] = dict(accepted=True, primitive=suffix, rings_px=levels, centre=peak.tolist(),
                                assumed="height from the width between concentric steps")


def _mating(frame, insert):
    return ("bore" in frame and "circle" in frame and "circle" in insert and insert is not frame
            and abs(insert["circle"][2]-frame["bore"]) <= .05*frame["bore"]
            and np.linalg.norm(np.subtract(frame["circle"][:2], insert["circle"][:2])) <= .09*frame["bore"])


def _mates(reading, original, reports):
    """A disc in a visible concentric opening uses the same centre and a narrow clearance."""
    parts = {p["id"]: p for p in reading["parts"]}
    for p in original["parts"]:
        if "bore" not in p or "circle" not in p:
            continue
        frame = parts[p["id"]]
        if not reports[p["id"]].get("assumed"):
            continue
        for q in original["parts"]:
            if not _mating(p, q):
                continue
            insert = parts[q["id"]]
            old = insert["circle"][:2]
            if "joint" in reports[q["id"]] and "joint" in reports[p["id"]]:
                centre = old
                frame["circle"][:2] = centre
            else:
                centre = frame["circle"][:2]
                frame["bore"] = round(insert["circle"][2]+max(.5, .005*insert["circle"][2]), 2)
            insert["circle"] = [*centre, insert["circle"][2]]
            insert["side"] = frame["side"].copy()
            for joint in reading["relations"]:
                if joint.get("at") == old:
                    joint["at"] = centre
            reports[q["id"]].update(axis_from=p["id"], assumed="flush insert in a concentric opening")


def _eyes(reading, before, original, view, reports, folder, canvas):
    """Converging chains can share an eye and a single suspension pivot."""
    parts = {p["id"]: p for p in reading["parts"]}
    groups = {}
    for q in original["relations"]:
        if q["how"] == "hangs" and "at" in q and parts[q["part"]]["kind"] == "chain":
            groups.setdefault((q["on"], tuple(q["at"])), []).append(q["part"])
    if not groups:
        return
    subject = np.array(Image.open(folder/"subject.png").convert("L")) > 127
    links = {q["part"]: q for q in reading["relations"] if q.get("on")}
    for (parent, pivot), children in groups.items():
        if len(children) < 2:
            continue
        width = np.median([before[k]["width"] for k in children])
        measured = stock.eye(subject, pivot, width)
        if measured is None:
            continue
        centre, radius, bore = measured
        # Project the eye vertically onto its support, using the real
        # support slope when it has been drawn at an angle.
        anchor = np.array([centre[0], pivot[1]])
        if "line" in before[parent]:
            a, b = np.array(before[parent]["line"])
            if abs(b[0]-a[0]) > .5*np.linalg.norm(b-a):
                anchor = a+np.clip((centre[0]-a[0])/(b[0]-a[0]), 0, 1)*(b-a)
        y = reports[parent].get("middle_mm", 0.)
        def point(coords):
            return _front(_plane(coords, y, view), view)

        # Measure the tab where the two edges are visible below the bar.
        cross = np.rint(centre+[0., -1.15*radius]).astype(int)
        row = subject[cross[1]]
        gap = np.flatnonzero(~row)
        if not row[cross[0]] or not (gap < cross[0]).any() or not (gap > cross[0]).any():
            continue
        size = min(width, gap[gap > cross[0]].min()-gap[gap < cross[0]].max()-1)
        if size < radius-bore:
            continue
        key = min(children)+"_eye"
        mask = np.zeros_like(subject, dtype=np.uint8)
        c = tuple(np.rint(centre).astype(int))
        cv2.line(mask, c, tuple(np.rint(anchor).astype(int)), 255, round(size))
        cv2.circle(mask, c, round(radius), 255, -1)
        cv2.circle(mask, c, round(bore), 0, -1)
        edge = cv2.approxPolyDP(fit.outer(mask), .7, True).reshape(-1, 2)
        place = point(centre)
        scale = np.linalg.norm(point(centre+[radius, 0])-place)/radius
        filename = f"masks/{key}.png"
        Image.fromarray(mask*subject).save(folder/filename)
        eye = dict(id=key, kind="bearing", mask=filename, layer=parts[parent]["layer"]+1,
                   color=parts[children[0]]["color"], outline=point(edge).round(2).tolist(),
                   circle=[*place.round(2).tolist(), round(radius*scale, 2)], bore=round(bore*scale, 2))
        reading["parts"].append(eye)
        reading["relations"].append(dict(part=key, how="hangs", on=parent, at=point(anchor).round(2).tolist()))
        for name in children:
            chain = parts[name]
            link = links[name]
            link.update(how="fixed", on=key)
            link.pop("at", None)
            end = np.array(chain["line"][1])
            direction = (end-place)/max(1., np.linalg.norm(end-place))
            chain["line"][0] = (place+direction*scale*(radius+bore)/2).round(2).tolist()
        cv2.polylines(canvas, [edge], True, (20, 176, 138), 2, cv2.LINE_AA)
        cv2.circle(canvas, c, round(bore), (20, 176, 138), 1, cv2.LINE_AA)
        reports[key] = dict(primitive="shared eye", source="picture", centre=centre.round(2).tolist(),
                            radius=radius, bore=bore, chains=children, accepted=True)


def _axes(reading, reports):
    """Check the measured centres before and after imposing a common pivot."""
    parts = {p["id"]: p for p in reading["parts"]}
    for q in reading["relations"]:
        if q["how"] != "turns" or "at" not in q:
            continue
        carrier = parts[q["on"]]
        if "circle" not in carrier:
            continue
        centre = np.asarray(carrier["circle"][:2])
        diameter = 2*carrier["circle"][2]
        if np.linalg.norm(centre-q["at"]) > .1*diameter:
            continue  # An off-centre pivot is not a common axis.
        members = [p for p in parts.values() if "circle" in p and
                   (p["id"] == q["part"] or any(r.get("on") == q["part"] and
                    r["part"] == p["id"] and r["how"] == "fixed" for r in reading["relations"]))]
        for p in members:
            current = np.asarray(p["circle"][:2])
            if np.linalg.norm(current-q["at"]) > .1*diameter:
                continue
            report = reports[p["id"]]
            error = np.linalg.norm(current-centre)
            check = dict(on=q["on"], offset_px=round(float(error), 3),
                         limit_px=round(.01*diameter, 3), passed=bool(error <= .01*diameter))
            seat = reports[q["on"]].get("joint")
            if seat and "centre" in report:
                delta = np.linalg.norm(np.subtract(seat["centre"], report["centre"]))
                limit = .01*np.mean(seat["axes_px"])
                check.update(measured_px=round(float(delta), 3), measured_limit_px=round(float(limit), 3),
                             measured_passed=bool(delta <= limit))
                if delta > limit:
                    report["assumed"] = report.get("assumed", "").rstrip(".")+". The measured centres disagree. Use the joint axis."
            report["common_axis"] = check
            if not check["passed"]:
                report["accepted"] = False
