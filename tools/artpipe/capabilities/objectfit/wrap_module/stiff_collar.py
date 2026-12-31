"""Keep a shoulder yoke rigid and add a lining of prescribed thickness."""
import numpy as np
import trimesh

from garment_cut import _boundary, cut_surface, marked_patch
from scipy.spatial import cKDTree
from trimesh.triangles import points_to_barycentric
from capabilities.garmentextract.fit import signed_surface
from ..inpaint import weld
from ..skin_shell import close_rim, smooth_field, unit, verify_shell
from .garment_shell import opening_loops, paint_wrap, refine_wrap


class ClosedYoke(ValueError):
    """The supplied shape does not run behind the neck and leave the front open."""


def closest_support(support, points):
    blocks = [trimesh.proximity.closest_point(support, points[start:start+500])
              for start in range(0,len(points),500)]
    return tuple(np.concatenate(rows) for rows in zip(*blocks,strict=True))


def collar_ceiling(points, camera, marks, neck):
    """Cut the upper edge to a smooth neckline measured in the four drawings."""
    from scipy.ndimage import gaussian_filter1d
    from capabilities.garmentextract.marks import project

    caps = []
    for angle in ("000","090","180","270"):
        if angle not in marks or not marks[angle].any():
            continue
        mask = marks[angle]
        view = camera["views"][angle]
        rows,columns = np.nonzero(mask)
        upper = np.full(mask.shape[1],np.inf)
        np.minimum.at(upper,columns,rows)
        valid = np.flatnonzero(np.isfinite(upper))
        profile = gaussian_filter1d(np.interp(np.arange(len(upper)),valid,upper[valid]),3.)
        base,_ = project(points,camera,view)
        jog,_ = project(points+[0.,.010,0.],camera,view)
        ordinate = np.interp(base[:,0],np.arange(len(profile)),profile)
        ceiling = points[:,1]+.010*(ordinate-base[:,1])/np.minimum(-1e-6,jog[:,1]-base[:,1])
        turn = np.deg2rad(view["turn"])
        orientation = (points-neck)@np.array([np.sin(turn),0.,np.cos(turn)])
        # The adjacent profile describes its own half of the neckline.
        caps.append(np.where(orientation>=-.015,ceiling,np.inf))
    if not caps:
        return np.full(len(points),1.)
    limit = np.minimum.reduce(caps)
    medial = np.linalg.norm(points[:,[0,2]]-neck[[0,2]],axis=1) < .20
    return np.where(medial,limit-points[:,1],1.)


def seat_yoke(points, faces, rim, support, thickness, colours, neckline=None):
    """Shape the lining to the upper exterior, bounded near its source."""
    reference = trimesh.Trimesh(points,faces,process=False)
    upper = support.faces[(support.vertices[support.faces,1]>=points[:,1].min()-.065).all(axis=1)]
    if len(upper):
        support = trimesh.Trimesh(support.vertices,upper,process=False)
        support.remove_unreferenced_vertices()
    # Solve a scalar offset along stable cap rays. Moving neighbouring
    # points in unrelated nearest-face directions can fold a stiff panel
    # onto itself around a shoulder seam.
    centre = np.median(points[:,[0,2]],axis=0)
    forward = unit(points[:,[0,2]]-centre)
    directions = unit(np.c_[.65*forward[:,0],np.ones(len(points))*.75,forward[:,1]])
    nominal = .0055
    maximum_reseat = .038
    offset_limit = lambda value: np.clip(value,-maximum_reseat,maximum_reseat)
    starts = points+directions*.095
    delta = np.full(len(points),np.nan)
    for start in range(0,len(points),96):
        stop = min(start+96,len(points))
        hits,rays,hit_faces = support.ray.intersects_location(starts[start:stop],-directions[start:stop],
                                                               multiple_hits=False)
        rays = rays+start
        if not len(rays):
            continue
        height = ((hits-points[rays])*directions[rays]).sum(axis=1)
        alignment = (support.face_normals[hit_faces]*directions[rays]).sum(axis=1)
        valid = (np.abs(height)<.085)&(alignment>.30)
        delta[rays[valid]] = height[valid]+nominal/alignment[valid]
    missing = ~np.isfinite(delta)
    if missing.any():
        closest,_,face = closest_support(support,points[missing])
        normal = support.face_normals[face]
        signed = ((points[missing]-closest)*normal).sum(axis=1)
        alignment = (directions[missing]*normal).sum(axis=1)
        delta[missing] = (nominal-signed)/np.maximum(.4,alignment)
    delta = smooth_field(reference,offset_limit(delta),4)
    for _ in range(5):
        lining = points+delta[:,None]*directions
        closest,_,target = closest_support(support,lining)
        outward = support.face_normals[target]
        signed = ((lining-closest)*outward).sum(axis=1)
        alignment = (directions*outward).sum(axis=1)
        step = np.where(alignment>.26,(nominal-signed)/np.maximum(.26,alignment),0.)
        delta += .70*smooth_field(reference,np.clip(step,-.009,.010),2)
        delta = offset_limit(delta)
    # Tighten the final fit along the established cap rays, especially
    # at the front corners where the smooth fit tends to round off.
    for _ in range(3):
        lining = points+delta[:,None]*directions
        closest,_,target = closest_support(support,lining)
        outward = support.face_normals[target]
        signed = ((lining-closest)*outward).sum(axis=1)
        alignment = (directions*outward).sum(axis=1)
        residual = (nominal-signed)/np.maximum(.35,alignment)
        delta += np.where(alignment>.35,np.clip(residual,-.0025,.0025),0.)
    delta = offset_limit(smooth_field(reference,delta,3))
    lining = points+delta[:,None]*directions
    for _ in range(12):
        closest,_,target = closest_support(support,lining)
        normals = support.face_normals[target]
        signed = ((lining-closest)*normals).sum(axis=1)
        needed = np.maximum(0.,.005-signed)
        if needed.max()<.00005:
            break
        alignment = (directions*normals).sum(axis=1)
        correction = np.where(alignment>.35,needed/np.maximum(.35,alignment),0.)
        delta = offset_limit(delta+smooth_field(reference,np.minimum(.006,correction),2))
        lining = points+delta[:,None]*directions
    clipped = 0
    if neckline is not None:
        margin = neckline(lining)
        clipped = int((margin<0).sum())
        if clipped:
            combined,faces,rim = marked_patch(np.c_[lining,colours],faces,margin,largest=True)
            lining,colours = combined[:,:3],np.rint(combined[:,3:]).astype(np.uint8)
    shaped = trimesh.Trimesh(lining,faces,process=False)
    direction = unit(smooth_field(shaped,shaped.vertex_normals,3))
    yoke,_ = close_rim(lining,direction,faces,rim,np.full(len(lining),thickness),colours,
                       gap=0.,rolled=np.ones(len(lining)),rim_radius=.0007)
    yoke.metadata["mantle_outer"] = np.arange(len(faces))
    closest,_,triangles = closest_support(support,lining)
    outward = support.face_normals[triangles]
    signed = ((lining-closest)*outward).sum(axis=1)
    face_centres = shaped.triangles_center
    nearest,_,near_face = closest_support(support,face_centres)
    face_gap = ((face_centres-nearest)*support.face_normals[near_face]).sum(axis=1)
    yoke.metadata["mantle_lining"] = lining
    yoke.metadata["mantle_rim_edges"] = rim
    return yoke,{"neckline_vertices_cut":clipped,"inner_gap_min_mm":round(1000*float(min(signed.min(),face_gap.min())),2),
                 "inner_gap_max_mm":round(1000*float(signed.max()),2),
                 "lining_vertices_below_4mm":int((signed<.004).sum()),
                 "lining_face_centres_below_4mm":int((face_gap<.004).sum()),
                 "inner_gap_p05_mm":round(1000*float(np.quantile(signed,.05)),2),
                 "inner_gap_p95_mm":round(1000*float(np.quantile(signed,.95)),2),
                 "front_edge_below_4mm":int((signed[np.unique(rim)]<.004).sum()),
                 "largest_reseat_mm":round(1000*float(abs(delta).max()),2)}


def inherited_skin_anchors(yoke, support, support_anchors):
    """Use the same tunic triangle samples for bone weights and corrective deltas."""
    lining = yoke.metadata["mantle_lining"]
    faces = yoke.faces[yoke.metadata["mantle_outer"]]
    rim = yoke.metadata["mantle_rim_edges"]
    surface = trimesh.Trimesh(lining,faces,process=False)
    height = lining[:,1].min()-.07
    keep = (support.vertices[support.faces,1]>=height).all(axis=1)
    reference = trimesh.Trimesh(support.vertices,support.faces[keep],process=False)
    nearest,_,_ = closest_support(reference,lining)
    samples = .7*nearest+.3*smooth_field(surface,nearest,2)
    nearest,_,triangle = closest_support(reference,samples)
    vertices = reference.faces[triangle]
    bary = np.clip(points_to_barycentric(reference.vertices[vertices],nearest),0.,1.)
    bary /= bary.sum(axis=1,keepdims=True)
    if support_anchors.shape[1]==3:
        lower = np.c_[support_anchors,np.ones(len(support_anchors))][:,None]
    else:
        lower = support_anchors.reshape(len(support_anchors),-1,4)
    bound = lower[vertices].copy()
    bound[:,:,:,3] *= bary[:,:,None]
    anchors = bound.reshape(len(lining),-1)
    return np.vstack((anchors,anchors,anchors[rim[:,0]]))


def drawn_yoke(support, camera, masks, joints):
    """Bridge two drawn shoulder panels around the nape as a single open patch."""
    from scipy.ndimage import label
    from capabilities.garmentextract.marks import project

    if "000" not in masks or joints is None:
        raise ValueError("A drawn yoke needs a front mark and shoulder joints")
    front = masks["000"]
    anatomy = np.asarray([joints[key] for key in ("leftUpperArm","rightUpperArm","neck")])
    seam_center, _ = project(anatomy.mean(axis=0)[None],camera,camera["views"]["000"])
    front_row, front_col = np.nonzero(front)
    x_mid = seam_center[0,0]
    rails = []
    for sign in (-1,1):
        part = np.zeros_like(front)
        keep = sign*(front_col-x_mid)>0
        part[front_row[keep],front_col[keep]] = True
        islands,count = label(part)
        if not count:
            raise ValueError("A drawn yoke needs two front panels")
        size = np.bincount(islands.ravel())[1:]
        y,x = np.nonzero(islands==1+int(size.argmax()))
        x_med = np.median(x)
        inner,outer = np.quantile(sign*(x-x_mid),[.025,.95])
        pick = ((abs(sign*(x-x_mid)-inner)<max(2.,.15*(outer-inner))),
                (abs(sign*(x-x_mid)-outer)<max(2.,.15*(outer-inner))))
        contour = []
        for row in pick:
            if not row.any():
                raise ValueError("The drawn shoulder panel is too narrow")
            ends = np.quantile(y[row],[.03,.97])
            for end in ends:
                zone = row&(abs(y-end)<max(3.,.10*np.ptp(ends)))
                contour.append([np.median(x[zone]) if zone.any() else x_med,end])
        pixel = np.asarray(contour)
        reference = anatomy.mean(axis=0)
        reference[2] = np.quantile(support.vertices[:,2],.8)
        view = camera["views"]["000"]
        origin,_ = project(reference[None],camera,view)
        probes,_ = project(reference+np.eye(3)[:2]*.01,camera,view)
        rate = (probes-origin).diagonal()/.01
        xy = reference[:2]+(pixel-origin)/rate
        station = np.linspace(0.,1.,17)[:,None]
        inside = xy[1]+station*(xy[0]-xy[1])
        outside = xy[3]+station*(xy[2]-xy[3])
        across = np.linspace(0.,1.,9)[None,:,None]
        panel = inside[:,None]+across*(outside-inside)[:,None]
        initial = np.concatenate((panel,np.full((*panel.shape[:2],1),.8)),axis=2)
        points = initial.reshape(-1,3)
        hits,rays,_ = support.ray.intersects_location(points,np.broadcast_to([0.,0.,-1.],points.shape),
                                                      multiple_hits=False)
        depth = np.full(len(points),np.nan)
        depth[rays] = hits[:,2]
        known = np.isfinite(depth)
        if not known.any():
            raise ValueError("The front yoke drawing did not reach the tunic")
        depth[~known] = depth[known][cKDTree(points[known,:2]).query(points[~known,:2])[1]]
        points[:,2] = depth+.012
        rails.append(initial)
    left,right = rails
    theta = np.linspace(0.,np.pi,33)[1:-1]
    weight = (1.-np.cos(theta))/2
    back = (1.-weight[:,None,None])*left[-1]+weight[:,None,None]*right[-1]
    width = abs(anatomy[0,0]-anatomy[1,0])
    back[:,:,2] -= np.sin(theta)[:,None]*width*np.linspace(.43,.67,9)[None]
    back[:,:,1] -= np.sin(theta)[:,None]*width*np.linspace(.025,.14,9)[None]
    points = np.vstack((left,back,right[::-1]))
    n,w = points.shape[:2]
    a = np.arange(n*w).reshape(n,w)
    a,b,c,d = (a[:-1,:-1],a[:-1,1:],a[1:,:-1],a[1:,1:])
    faces = np.vstack((np.stack((a,c,b),axis=2).reshape(-1,3),np.stack((b,c,d),axis=2).reshape(-1,3)))
    result = trimesh.Trimesh(points.reshape(-1,3),faces,process=False)
    if result.face_normals[:,1].mean()<0:
        result.invert()
    return result


def fit_stiff_collar(source, body, supports=(), thickness=.0055, seat_surface=None, neckline=None):
    if not .005 <= thickness <= .006:
        raise ValueError("A stiff shoulder yoke needs a 5–6 mm wall")
    points,faces,_,_ = weld(source.vertices,source.faces)
    proxy = trimesh.Trimesh(points,faces,process=False)
    proxy.fix_normals(multibody=True)
    outside = np.ones(len(points))
    if proxy.is_watertight:
        _, body_normal = signed_surface(body,points)
        outside = (proxy.vertex_normals*unit(body_normal+[0.,.65,0.])).sum(axis=1)-.12
    # Keep the front opening and corners from the source. A continuous
    # rear has a single perimeter that runs around both front panels.
    outer,outer_faces,rim = marked_patch(points,faces,outside,largest=False)
    mids = .5*(body.bounds[0]+body.bounds[1])
    exterior = outer[outer_faces]
    lower,upper = exterior[:,:,0].min(axis=1),exterior[:,:,0].max(axis=1)
    crosses = (lower<=mids[0]+1e-6)&(upper>=mids[0]-1e-6)&(upper-lower>1e-6)
    across = exterior[crosses,:,2].mean(axis=1)
    if not np.any(across<mids[2]) or np.any(across>mids[2]+.012) or len(opening_loops(rim))!=1:
        raise ClosedYoke("The yoke should bridge behind the neck and leave the front V open")
    report = {"thickness_mm":round(1000*thickness,2),"open_front":True,"connected_behind":True}
    if seat_surface is not None:
        outer,outer_faces = refine_wrap(outer,outer_faces,.013)
        rim = _boundary(outer_faces)
        colours = paint_wrap(outer,source) if source.visual.defined else np.tile([116,116,119,255],(len(outer),1))
        yoke,clearance = seat_yoke(outer,outer_faces,rim,seat_surface,thickness,colours,neckline)
        verify_shell(yoke)
        if len(yoke.split(only_watertight=False))!=1:
            raise ValueError("The fitted yoke lost its continuous rear")
        return yoke,{**report,**clearance}
    shell = cut_surface(points,faces,outside,thickness=thickness,smooth_steps=1,largest=False)
    yoke = trimesh.Trimesh(shell.closed_vertices,shell.closed_triangles,process=False)
    yoke.metadata["mantle_outer"] = np.arange(len(shell.outer_triangles))
    verify_shell(yoke)
    if len(yoke.split(only_watertight=False))!=1:
        raise ValueError("The source must make one yoke")
    if source.visual.defined:
        yoke.visual.vertex_colors = paint_wrap(yoke.vertices,source)
    else:
        yoke.visual.vertex_colors = [116,116,119,255]
    # One placement for the whole yoke keeps the panels and the rear
    # bridge stiff, even if their underlying tunic has local folds.
    shift = 0.
    for _ in range(7):
        required = 0.
        for lower in (body,*supports):
            gap,_ = signed_surface(lower,yoke.vertices)
            required = max(required,.002-float(np.quantile(gap,.015)))
        raise_by = min(max(0.,required),.006,.035-shift)
        if raise_by<=.0001:
            break
        yoke.apply_translation([0.,raise_by,0.])
        shift += raise_by
    return yoke,{**report,"lift_mm":round(1000*shift,2)}
