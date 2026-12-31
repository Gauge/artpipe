"""Make room under a drawn outer piece while retaining the lower layer's skin."""
from pathlib import Path

import numpy as np
from PIL import Image
import trimesh
from scipy.ndimage import distance_transform_edt

from capabilities.garmentextract.marks import project
from capabilities.retexture.raster import fill

from ..plate_cut import PLATE_DEPTH, PLATE_MARGIN, owned_plate_faces
from .plate_panels import camera_rays, line_depth, profile_lines, worn_depth


def visible_profiles(pictures, masks):
    """Use registered visible outlines when the layer inventory supplies them."""
    result = dict(masks)
    for angle in ("090","270"):
        name = pictures.get(angle)
        if name is None:
            continue
        folder = Path(name).parent
        if folder.name=="_large":
            folder = folder.parent
        path = folder/f"seen_{angle}.png"
        if path.is_file():
            with Image.open(path) as image:
                outline = np.asarray(image.convert("RGBA"))[:,:,3]>=128
            if outline.shape!=masks[angle].shape:
                raise ValueError("A visible profile must match its calibrated drawing")
            result[angle] = outline
    return result


def depth_bounds(points, pixels, camera, primary, lines, front):
    """Return the camera stations inside both traced profile silhouettes."""
    stations = [
        line_depth(camera,primary,camera["views"][angle],pixels,points,lines[angle,front])
        for angle in ("090","270")
    ]
    return np.maximum(*stations)


def covered_weight(pixels, depth, mask, feather, edge_band=None):
    """A panel protects its own footprint and a soft runoff below its hem."""
    rows,cols = mask.shape
    x,y = np.floor(pixels).astype(int).T
    inside = (x>=0)&(x<cols)&(y>=0)&(y<rows)
    x,y = x.clip(0,cols-1),y.clip(0,rows-1)
    station = np.where(mask,np.arange(rows)[:,None],-1).max(axis=0)[x]
    under = inside&(station>=0)&(y>station)
    delta = (y-station)*depth
    fade = np.clip(1.-delta/feather,0.,1.)
    weight = np.where(inside&mask[y,x],1.,np.where(under,fade**2*(3.-2.*fade),0.))
    distance = distance_transform_edt(mask)
    # Keep the exposed side of the shoulder panel seam unchanged.
    edge = np.clip(distance[y,x]/2.,0.,1.)
    if edge_band is not None:
        distance_m = distance[y,x]*depth
        edge = np.clip((edge_band+.004-distance_m)/.004,0.,1.)
    return weight*np.where(under,1.,edge)


def recess_covered_layer(mesh, body, camera, masks, *, profiles=None, paths=None,
                        margin=.006, skin_gap=.006, feather=.050, edge_band=None, cover=None, lining=.005):
    """Recess lower cloth under the outer drawing without changing UV topology.

    The returned points keep their primary camera coordinates. Reuse the
    existing donor anchors, with their position column updated to these points.
    """
    lines = profile_lines(masks if profiles is None else profiles,paths)
    original = np.asarray(mesh.vertices)
    result = original.copy()
    conflicts = {}
    for front,key,sign in ((True,"000",1.),(False,"180",-1.)):
        view = camera["views"][key]
        index = np.flatnonzero(sign*original[:,2]>0.)
        points = original[index]
        if not len(points):
            continue
        pixels,inv_depth = project(points,camera,view)
        fitted_outline = masks[key]
        same_side = None
        if cover is not None:
            # In the open V, a frontal ray can see the rear panel. That
            # opposite panel must not become the target for the front tunic.
            centre = np.median(cover.vertices[:,2])
            leading = (sign*(cover.vertices[cover.faces,2]-centre)>=-.020).all(axis=1)
            if leading.any():
                same_side = trimesh.Trimesh(cover.vertices,cover.faces[leading],process=False)
                registered,_ = project(same_side.vertices,camera,view)
                fitted_outline = fill(registered[same_side.faces],camera["image_size"])[0]>=0
        weight = covered_weight(pixels,1./(inv_depth*view["focal_pixels"]),fitted_outline,feather,edge_band)
        chosen = weight>0.
        index,points,pixels,weight = index[chosen],points[chosen],pixels[chosen],weight[chosen]
        if not len(index):
            continue
        eye,rays = camera_rays(pixels,camera,view)
        depth = np.einsum("ij,ij->i",points-eye,rays)/np.einsum("ij,ij->i",rays,rays)
        desired = depth_bounds(points,pixels,camera,view,lines,front)+margin
        if same_side is not None:
            # The camera first hits the top of the plate. Leave room below
            # its lining, rather than measuring the cloth against that top.
            plate_depth = worn_depth(same_side,points,pixels,camera,view,-(margin+lining))
            local = np.isfinite(plate_depth)&(abs(plate_depth-desired)<.045)
            desired = np.where(local,plate_depth,desired)
            desired = np.minimum(desired,depth+feather)
        safe = worn_depth(body,points,pixels,camera,view,skin_gap)
        limit = np.maximum(0.,safe-depth)
        displacement = np.minimum(np.maximum(0.,desired-depth)*weight,limit)
        result[index] = points+displacement[:,None]*rays
        shortage = (desired-safe)*weight
        blocked = (desired>depth)&(shortage>.001)
        sampled = {}
        for angle in ("090","270"):
            side = camera["views"][angle]
            location,_ = project(result[index[blocked]],camera,side)
            measured_rows = np.floor(location[:,1]).astype(int)
            amount = shortage[blocked]
            sampled[angle] = {
                int(y):round(float(1000.*amount[measured_rows==y].max()),2)
                for y in np.unique(measured_rows)
            }
        conflicts[key] = {"vertices":int(blocked.sum()),"profile_rows_mm":sampled}
    fitted = mesh.copy()
    fitted.vertices = result
    change = np.linalg.norm(result-original,axis=1)
    return fitted,{"maximum_recess_mm":round(1000.*float(change.max(initial=0)),2),
                   "moved_vertices":int((change>1.e-6).sum()),"body_conflicts":conflicts}


def retained_plate_skin(body, plate, rim, labels):
    """Supply the recess fit with the same skin the plate will leave visible."""
    from scipy.spatial import cKDTree
    from .stiff_collar import closest_support

    points, faces = body.vertices, body.faces
    lo,hi = plate.bounds
    local = ((points>=lo-PLATE_DEPTH)&(points<=hi+PLATE_DEPTH)).all(axis=1)
    candidates = np.flatnonzero((local&np.isin(labels,(0,1,2)))[faces].all(axis=1))
    if not len(candidates):
        return body
    boundary = cKDTree(rim)

    def measure(samples):
        contacts, distance, _ = closest_support(plate,samples)
        edge = np.where(distance<=PLATE_DEPTH,boundary.query(contacts)[0],np.inf)
        return np.c_[distance,edge]

    hidden = owned_plate_faces(points,faces,candidates,measure)
    return body.submesh([~hidden],append=True,repair=False)


def protect_skin_at_plate_rim(original, seated, lining, boundary, body, edge_band):
    """Keep the original cloth over the skin at the visible transition."""
    from .stiff_collar import closest_support

    moved = np.flatnonzero(np.linalg.norm(seated-original,axis=1)>1.e-6)
    if not len(moved):
        return seated,0
    near,_,_ = closest_support(lining,seated[moved])
    moved = moved[boundary.query(near)[0]<=edge_band+.002]
    if not len(moved):
        return seated,0
    start = seated[moved]
    back = original[moved]-start
    restored = np.zeros(len(moved))
    for _ in range(2):
        current = start+restored[:,None]*back
        contact,distance,faces = closest_support(body,current)
        normal = body.face_normals[faces]
        difference = np.einsum("ij,ij->i",current-contact,normal)
        capacity = np.einsum("ij,ij->i",back,normal)
        fraction = np.maximum(0.,.004-difference)/np.maximum(capacity,1.e-9)
        supported = (capacity>1.e-7)&(distance**2-difference**2<.006**2)
        restored = np.minimum(1.,restored+np.where(supported,fraction,0.))
    output = seated.copy()
    output[moved] = start+restored[:,None]*back
    return output,int(np.count_nonzero(restored>1.e-5))


def seat_under_plate(mesh, lining, rim, *, body=None, margin=.004, edge_band=PLATE_MARGIN, feather=.050):
    """Seat retained cloth below the plate along its local outward normal."""
    from scipy.spatial import cKDTree
    from .stiff_collar import closest_support

    points = np.asarray(mesh.vertices)
    lo,hi = lining.bounds
    use = np.flatnonzero(((points>=lo-.070)&(points<=hi+.070)).all(axis=1))
    if not len(use):
        return mesh.copy(),{"moved_vertices":0,"maximum_recess_mm":0.}
    boundary = cKDTree(rim)
    target = points[use].copy()
    for _ in range(3):
        nearest,distance,faces = closest_support(lining,target)
        # A lining mesh faces inwards. Preserve that orientation in exports.
        outward = -lining.face_normals[faces]
        separation = np.einsum("ij,ij->i",target-nearest,outward)
        away = np.linalg.norm(target-nearest-separation[:,None]*outward,axis=1)
        edge = boundary.query(nearest)[0]
        outside = (edge<.003)&(away>.0015)
        weight = np.clip(1.-away/feather,0.,1.)
        weight = np.where(outside,weight**2*(3.-2.*weight),1.)
        # Continue the seat across the inner side of the rim. A sharp stop
        # at the ownership inset stretches the retained transition faces.
        moved = np.clip(separation+margin,0.,.051)*weight*(distance<.075)
        target -= moved[:,None]*outward
    restored = 0
    if body is not None:
        target,restored = protect_skin_at_plate_rim(points[use],target,lining,boundary,body,edge_band)
    geometry = mesh.copy()
    result = points.copy()
    result[use] = target
    geometry.vertices = result
    excursion = np.linalg.norm(target-points[use],axis=1)
    left,distance,faces = closest_support(lining,target)
    clearance = np.einsum("ij,ij->i",target-left,lining.face_normals[faces])
    edge = boundary.query(left)[0]
    measured = (edge<edge_band)&(edge>.002)&(distance<.025)
    return geometry,{"moved_vertices":int((excursion>1.e-6).sum()),
                     "maximum_recess_mm":round(1000.*float(excursion.max(initial=0.)),2),
                     "sampled_rim_vertices":int(measured.sum()),
                     "rim_vertices_limited_by_skin":restored,
                     "rim_vertices_under_4mm":int(np.count_nonzero(measured&(clearance<margin-.0003)))}
