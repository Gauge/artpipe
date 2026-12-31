"""Fit and triangulate a single convex crown in calibrated cameras."""
import numpy as np
from scipy.optimize import least_squares, minimize
from scipy.spatial import ConvexHull


def silhouette(camera, cameras, masks):
    targets = {}
    cardinal = {a: m for a, m in masks.items() if a in {"000", "090", "180", "270"}}
    for angle, mask in (cardinal if len(cardinal) >= 2 else masks).items():
        view = camera["views"][angle]
        right, lift, depth = cameras[angle]
        focal = view["focal_pixels"]
        middle = view.get("middle_row", camera.get("middle_row"))
        # Use supporting lines of the upper silhouette, including both shoulders
        # of the dome. Distances have pixel units and tolerate narrow wisps.
        row, col = np.nonzero(mask)
        points = np.column_stack((col, row))
        angles = np.linspace(-1.0, 1.0, 19)
        normals = np.column_stack((np.sin(angles), -np.cos(angles)))
        boundary = np.quantile(points @ normals.T, .997, axis=0)
        matrix = np.vstack((focal*right+view["axis_column"]*depth,
                            -focal*lift+middle*depth, depth))
        targets[angle] = normals, boundary, matrix
    return targets


def projected_support(center, radius, normals, matrix):
    projected = matrix @ np.r_[center, 1.]
    axes = matrix[:, :3] * radius
    toward = normals @ projected[:2]
    spread = normals @ axes[:2]
    depth = projected[2]
    a = depth**2 - axes[2] @ axes[2]
    b = toward*depth - spread @ axes[2]
    c = toward**2 - (spread*spread).sum(axis=1)
    return (b + np.sqrt(np.maximum(0., b*b-a*c)))/a


def ellipsoid_fit(anchors, camera, cameras, masks, *, registered=False):
    top = anchors[:, 1].max()
    low, high = np.quantile(anchors, [.01, .99], axis=0)
    width = np.clip((high-low)[[0, 2]]*.5, .037, .152)
    initial = (low+high)*.5
    initial[1] = top - width[0]*.86
    radius = np.array([width[0], top-initial[1], width[1]])
    crown_sample = anchors[anchors[:, 1] >= initial[1]-.033]
    if len(crown_sample) < 4:
        raise ValueError("The marked scalp has too few points to fit a crown")
    targets = silhouette(camera, cameras, masks)
    radius_limit = max(48.,1000*float(np.ptp(anchors[:,1]))) if registered else 48.
    bounds = list(zip([-26.,-24.,-36.,-24.,-24.,-29.], [26.,24.,36.,radius_limit,radius_limit,radius_limit]))

    def thickness_at(center, radii):
        radial = crown_sample-center
        length = np.linalg.norm(radial, axis=1)
        return (length/np.linalg.norm(radial/radii, axis=1)-length)*1000.

    def outline_errors(center, radii):
        residuals = {}
        for angle, (normals, boundary, matrix) in targets.items():
            delta = projected_support(center,radii,normals,matrix)-boundary
            # Opposite drawings can disagree in crown elevation. Preserve the
            # front's absolute height; compare relative shape in the others.
            if angle != "000" and not registered:
                delta -= normals[:,1] * np.median(delta/normals[:,1])
            residuals[angle] = delta
        return residuals

    def residual(delta):
        center = initial + delta[:3]*.001
        radii = radius + delta[3:]*.001
        thickness = thickness_at(center,radii)
        below = np.minimum(thickness-(.6 if registered else 6.), 0.)
        above = np.zeros(0) if registered else np.maximum(thickness-25., 0.)
        evidence = [error*(2.8 if angle=="000" else 1.)
                    for angle,error in outline_errors(center,radii).items()]
        if registered:
            # A measured outer edge may stand far off the head. Favour its
            # absolute silhouette and charge missing coverage slightly more.
            evidence = [e*np.where(e<0.,1.28,1.) for e in evidence]
        fit_weight = np.sqrt(25./max(1, len(thickness)))
        return np.r_[np.concatenate(evidence), .17*delta[:3], .13*(delta[3:]-11.),
                     fit_weight*12.*below, fit_weight*12.*above]

    fit = least_squares(residual, [0.,0.,0.,11.,11.,11.],
                        bounds=np.asarray(bounds).T, max_nfev=80)

    def constraints(delta):
        thickness = thickness_at(initial+delta[:3]*.001,radius+delta[3:]*.001)
        return np.r_[thickness-6.015,24.985-thickness]

    def score(delta):
        errors = residual(delta)
        return errors @ errors

    controls = fit.x
    if not registered and np.min(constraints(controls)) < 0:
        constrained = minimize(score,controls,method="SLSQP",bounds=bounds,
                               constraints={"type":"ineq","fun":constraints},
                               options={"maxiter":60,"ftol":1e-6})
        if np.min(constraints(constrained.x)) >= -.0001:
            controls = constrained.x
    center = initial+controls[:3]*.001
    radii = radius+controls[3:]*.001
    errors = {a: round(float(np.median(np.abs(e))),2) for a,e in outline_errors(center,radii).items()}
    return center, radii, initial[1], errors


def crown_surface(anchors, outer, faces, mask_distance, camera, cameras, masks, secure=None, *, registered=False):
    center, radius, equator, errors = ellipsoid_fit(anchors,camera,cameras,masks,registered=registered)
    directions = anchors-center
    shell = center+directions/np.linalg.norm(directions/radius, axis=1)[:, None]
    thickness = np.linalg.norm(shell-center,axis=1)-np.linalg.norm(directions,axis=1)
    blend = np.clip((anchors[:,1]-equator+.063)/.024,0.,1.)
    edge = np.clip((mask_distance+.00105)/.006,0.,1.)
    edge = edge + (1.-edge)*np.clip((anchors[:,1]-equator+.047)/.008,0.,1.)
    blend *= edge
    blend = blend*blend*(3.-2.*blend)
    outer = outer + (shell-outer)*blend[:,None]
    core = blend >= 1.-1e-9
    crown = core & (anchors[:,1] >= equator-.033)
    if core.sum() < 4 or not crown.any():
        raise ValueError("The cap outline leaves no area for a convex crown")
    # Complete sections start above the highest transition to the hairline.
    height = max(equator-.026, float(np.max(outer[~core,1], initial=-np.inf)))
    triangulate = core if secure is None else core&secure
    faces, certified = convex_connectivity(outer, faces, triangulate, height)
    count = section_count(outer, faces, height)
    report = {
        "crown_outline_support_error_px": errors,
        "crown_uses_registered_height": registered,
        "crown_thickness_range_mm": (1000*np.array([thickness[crown].min(),thickness[crown].max()])).round(2).tolist(),
        "crown_thickness_outside_limits_share": round(float(np.mean((thickness[crown] < .006) | (thickness[crown] > .025))),4),
        "crown_convex_faces": certified[0], "crown_nonconvex_faces": certified[1],
        "crown_complete_sections": count, "crown_complete_sections_from_m": round(height,4),
    }
    return outer, faces, report



def register_crown_top(exterior, secure, camera, masks):
    """Fit the projected top of the already tapered crown to the drawn heights."""
    from capabilities.garmentextract.projection import project

    if secure.sum()<10:
        return exterior,{}
    sample = np.flatnonzero(exterior[:,1]>=np.quantile(exterior[:,1],.80))
    if not secure[sample].any():
        return exterior,{}
    top_band = np.clip((exterior[:,1]-np.quantile(exterior[:,1],.46))/
                       max(.004,np.ptp(exterior[:,1])*.36),0.,1.)
    targets = {angle:float(np.quantile(np.where(mask)[0],.003))
               for angle,mask in masks.items() if angle in {"000","090","180","270"}}

    def errors(offset):
        moved = exterior[sample]+top_band[sample,None]*offset*.001
        result = {}
        for angle,reference in targets.items():
            xy,_ = project(moved,camera,camera["views"][angle])
            result[angle] = float(np.quantile(xy[:,1],.002)-reference)
        return result

    def loss(offset):
        values = errors(offset)
        return np.r_[[v*(1.65 if a=="000" else 1.)*(1.35 if v>0 else 1.)
                       for a,v in values.items()],offset*[.16,.09,.10]]

    reach = max(5.,1000*float(np.ptp(exterior[:,1]))*.22)
    fit = least_squares(loss,np.zeros(3),bounds=(np.array([-.25,-.65,-1.5])*reach,
                                                np.array([.25,1.,1.5])*reach),max_nfev=25)
    return (exterior+top_band[:,None]*fit.x*.001,
            {angle:round(error,2) for angle,error in errors(fit.x).items()})


def convex_connectivity(points, faces, core, height):
    """Flip internal diagonals to the supporting side of the inscribed hull."""
    faces = faces.copy()
    # Keep the rim and the transition triangulation fixed.
    if not core[faces].all(axis=1).any():
        return faces, (0,0)
    edges = {}
    for index, (a,b,c) in enumerate(faces):
        for one, two, opposite in ((a,b,c),(b,c,a),(c,a,b)):
            edges[one,two] = index,opposite
    pending = {(min(i,j),max(i,j)) for i,j in edges if core[i] and core[j]}
    while pending:
        a,b = pending.pop()
        left, right = edges.get((a,b)), edges.get((b,a))
        if left is None or right is None:
            continue
        i,c = left
        j,d = right
        if not core[c] or not core[d] or (c,d) in edges or (d,c) in edges:
            continue
        # Circumscribed plane test in 3D. Reject flipped triangles that reverse
        # their orientation, including the occasional thin clipped edge.
        x,y,z,v = points[[a,b,c,d]]
        normal = np.cross(y-x,z-x)
        if np.dot(normal,v-x) <= np.linalg.norm(normal)*1.e-10:
            continue
        if (np.cross(x-z,v-z) @ normal <= 0 or np.cross(v-z,y-z) @ normal <= 0):
            continue
        for key in ((a,b),(b,c),(c,a),(b,a),(a,d),(d,b)):
            del edges[key]
        faces[i], faces[j] = [c,a,d], [c,d,b]
        for index in (i,j):
            p,q,r = faces[index]
            for key in ((p,q,r),(q,r,p),(r,p,q)):
                m,n,k = key
                edges[m,n] = index,k
                pending.add((min(m,n),max(m,n)))
    # The upper triangles must lie on the 3D supporting hull, which implies
    # that every section through those triangles is convex.
    indices = np.flatnonzero(core)
    hull = ConvexHull(points[indices])
    support = {tuple(sorted(face)) for face in indices[hull.simplices]}
    live = faces[(core[faces]&(points[faces,1]>=height)).all(axis=1)]
    outside = 0
    for face in live:
        if tuple(sorted(face)) in support:
            continue
        a,b,c = points[face]
        normal = np.cross(b-a,c-a)
        # Coplanar facets can have different diagonals in Qhull.
        outside += int(np.max((points[indices]-a)@normal) > .000015*np.linalg.norm(normal))
    return faces, (len(live)-outside,outside)


def section_count(points, faces, start):
    """Measure complete horizontal sections every 2 mm, including their edges."""
    triangles = points[faces]
    totals = {"tested": 0, "nonconvex": 0, "max_deviation_mm": 0.}
    for level in np.arange(start+.0005, points[:,1].max()-.001, .002):
        active = triangles[(triangles[:,:,1].min(axis=1)<level) &
                           (triangles[:,:,1].max(axis=1)>level)]
        segments = []
        for triangle in active:
            a, b = triangle, np.roll(triangle, -1, axis=0)
            crossing = (a[:,1] < level) != (b[:,1] < level)
            if crossing.sum() != 2:
                continue
            a, b = a[crossing], b[crossing]
            fraction = (level-a[:,1])/(b[:,1]-a[:,1])
            segments.append((a+(b-a)*fraction[:,None])[:,[0,2]])
        if len(segments)<3:
            continue
        segments = np.asarray(segments)
        hull = ConvexHull(segments.reshape(-1,2))
        difference = -(segments.mean(axis=1)@hull.equations[:,:2].T+hull.equations[:,2]).max(axis=1)
        deviation = float(difference.max()*1000.)
        totals["tested"] += 1
        totals["nonconvex"] += int(deviation > .015)
        totals["max_deviation_mm"] = max(totals["max_deviation_mm"],deviation)
    totals["max_deviation_mm"] = round(totals["max_deviation_mm"],5)
    return totals
