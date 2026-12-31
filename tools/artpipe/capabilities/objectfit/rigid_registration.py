"""Register a rigid piece to the known visible edges of calibrated drawings."""
import numpy as np
from scipy import ndimage
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from capabilities.garmentextract.projection import project
from capabilities.retexture.raster import fill
from .drawing_agreement import drawing_disagreements


def interior_edge(mask, unknown):
    return (mask & ~ndimage.binary_erosion(mask)) & ~ndimage.binary_dilation(unknown)


def samples_2d(mask, count=480):
    rows, cols = np.where(mask)
    take = np.linspace(0,len(rows)-1,min(count,len(rows)),dtype=int)
    return np.c_[cols[take],rows[take]]


def view_targets(camera, mark):
    for angle, mask in mark["masks"].items():
        view = camera["views"].get(angle)
        if view is None or np.count_nonzero(mask)<16:
            continue
        hidden = mark.get("unknown",{}).get(angle)
        if hidden is None:
            hidden = np.zeros_like(mask)
        edge = samples_2d(interior_edge(mask,hidden))+.5
        if len(edge)>=8:
            yield angle,view,mask,hidden,edge


def visible_outline(vertices, faces, camera, target):
    _,view,mask,hidden,edge = target
    uv, depth = project(vertices,camera,view)
    height,width = mask.shape
    low = np.maximum(0,np.floor(np.minimum(edge.min(axis=0),uv.min(axis=0))).astype(int)-3)
    high = np.minimum([width,height],np.ceil(np.maximum(edge.max(axis=0),uv.max(axis=0))).astype(int)+3)
    if np.any(high<=low):
        return None
    hit,bary,_,_ = fill((uv-low)[faces],tuple(high-low),-depth[faces])
    crop = np.s_[low[1]:high[1],low[0]:high[0]]
    seen = hit>=0
    pixels = samples_2d(interior_edge(seen,hidden[crop]))
    if len(pixels)<8:
        return None
    x,y = pixels.T
    corners = faces[hit[y,x]]
    inverse_depth = (bary[y,x]*depth[corners]).sum(axis=1)
    weights = bary[y,x]*depth[corners]/inverse_depth[:,None]
    points = (vertices[corners]*weights[:,:,None]).sum(axis=1)
    metres = 1./(view["focal_pixels"]*inverse_depth)
    coverage = np.count_nonzero(mask[crop]&seen&~hidden[crop])/max(1,np.count_nonzero(mask&~hidden))
    return points,pixels+low+.5,metres,coverage


def outline_report(vertices, faces, camera, targets):
    report = {}
    for target in targets:
        angle,_,_,_,edge = target
        outline = visible_outline(vertices,faces,camera,target)
        if outline is None:
            report[angle] = {"mean_mm":None,"p95_mm":None,"coverage":0.}
            continue
        _,pixel,metres,coverage = outline
        distance,nearest = cKDTree(pixel).query(edge)
        error = np.r_[distance*metres[nearest],cKDTree(edge).query(pixel)[0]*metres]*1000.
        report[angle] = {"mean_mm":round(float(error.mean()),2),
                         "p95_mm":round(float(np.percentile(error,95)),2),
                         "coverage":round(float(coverage),4)}
    return report


def _move(points, params):
    return Rotation.from_rotvec(params[3:6]).apply(points*np.exp(params[6]))+params[:3]


def place_rigid(mesh, camera, mark, *, supports=(), outward=None, gap=.003, iterations=12,
                fixed_scale=False, outline_limit_mm=8.):
    """Fit rotation, shift and uniform scale to a metric mesh in the standing pose.

    Ignore occluded drawing areas marked unknown. Supports list the fitted
    inner layers in order. Clearance allows at most 8 mm outward. A fixed
    scale retains the metric dimensions of the supplied donor.
    """
    targets = list(view_targets(camera,mark))
    if not targets:
        raise ValueError("Rigid registration needs at least one labelled visible edge")
    origin = np.asarray(mesh.bounds).mean(axis=0)
    points = np.asarray(mesh.vertices)-origin
    faces = mesh.faces
    params = np.zeros(7)
    lower = np.r_[[-.16]*3,[-.75]*3,np.log(.85)]
    upper = np.r_[[.16]*3,[.75]*3,np.log(1.20)]
    before = outline_report(mesh.vertices,faces,camera,targets)
    for _ in range(iterations):
        vertices = _move(points,params)+origin
        inverse = Rotation.from_rotvec(params[3:6]).inv()
        pairs = []
        for target in targets:
            _,view,_,_,edge = target
            outline = visible_outline(vertices,faces,camera,target)
            if outline is None:
                continue
            surface,pixel,metres,_ = outline
            local = inverse.apply(surface-origin-params[:3])/np.exp(params[6])
            nearest = cKDTree(pixel).query(edge)[1]
            reciprocal = cKDTree(edge).query(pixel)[1]
            weights = np.r_[metres,metres[nearest]]*np.sqrt(1. / (len(pixel) + len(edge)))
            pairs.append((view,np.vstack((local,local[nearest])),np.vstack((edge[reciprocal],edge)),weights))
        if not pairs:
            break

        def residual(value):
            errors = []
            for view,local,edge,weight in pairs:
                uv,_ = project(_move(local,value)+origin,camera,view)
                errors.append(((uv-edge)*weight[:,None]).ravel())
            errors.append(value[3:]*.001)
            return np.concatenate(errors)

        def optimized_residual(value):
            return residual(np.r_[value,0.] if fixed_scale else value)

        active = slice(None,-1) if fixed_scale else slice(None)
        optimized = least_squares(optimized_residual,params[active],bounds=(lower[active],upper[active]),
                                  max_nfev=12,loss="soft_l1",f_scale=.003).x
        fitted = np.r_[optimized,0.] if fixed_scale else optimized
        if np.linalg.norm(fitted-params)<2.e-4:
            params = fitted
            break
        params = fitted
    scale = np.exp(params[6])
    matrix = np.eye(4)
    matrix[:3,:3] = scale*Rotation.from_rotvec(params[3:6]).as_matrix()
    matrix[:3,3] = origin+params[:3]-matrix[:3,:3]@origin
    fitted = mesh.copy()
    fitted.apply_transform(matrix)
    diagnostics = {"outward_shift_mm":0.,"largest_crossing_mm":0.,"supports":{}}
    if supports:
        direction = fitted.centroid-np.asarray(supports[0][1].bounds).mean(axis=0) if outward is None else outward
        shift,diagnostics = clear_rigid(fitted,supports,direction,gap)
        fitted.apply_translation(shift)
        matrix[:3,3] += shift
    after = outline_report(fitted.vertices,faces,camera,targets)
    disagree = drawing_disagreements(
        fitted.vertices, camera, {angle: mask for angle, _, mask, _, _ in targets},
        {angle: edge for angle, _, _, _, edge in targets},
        {angle: unknown for angle, _, _, unknown, _ in targets}, outline_limit_mm,
    )
    return fitted,matrix,{"drawings_disagree":disagree,"before":before,"after":after,"scale":round(float(scale),6),
                          "registration_shift_mm":np.round(params[:3]*1000.,2).tolist(),**diagnostics}


def clear_rigid(mesh, supports, direction, gap):
    """Find the least outward shift that clears the sampled inner layers."""
    from .wrap_module.stiff_collar import closest_support

    direction = np.asarray(direction,dtype=float)
    direction = direction/max(float(np.linalg.norm(direction)),1.e-12)
    points = np.vstack((mesh.vertices,mesh.triangles_center))
    points = points[np.linspace(0,len(points)-1,min(3600,len(points)),dtype=int)]
    contact_fields = []
    for name,support in supports:
        nearest,distance,faces = closest_support(support,points)
        normals = support.face_normals[faces]
        signed = np.einsum("ij,ij->i",points-nearest,normals)
        near = distance<.080
        contact_fields.append((name,support,signed[near],normals[near]@direction,points[near]))
    amounts = np.linspace(0.,.008,17)
    penalties = np.array([sum(np.square(np.maximum(0.,gap-signed-d*normal)).sum()
                              for _,_,signed,normal,_ in contact_fields) for d in amounts])
    amount = amounts[np.flatnonzero(penalties<=penalties.min()+1.e-12)[0]]
    shift = amount*direction
    rows = {}
    for name,support,_,_,sample in contact_fields:
        if len(sample):
            nearest,_,faces = closest_support(support,sample+shift)
            signed = np.einsum("ij,ij->i",sample+shift-nearest,support.face_normals[faces])
            rows[name] = {"largest_crossing_mm":round(float(max(0.,-signed.min()))*1000.,2),
                          "below_clearance_samples":int(np.count_nonzero(signed<gap))}
        else:
            rows[name] = {"largest_crossing_mm":0.,"below_clearance_samples":0}
    return shift,{"outward_shift_mm":round(float(amount*1000.),2),"supports":rows,
                  "largest_crossing_mm":max((row["largest_crossing_mm"] for row in rows.values()),default=0.)}
