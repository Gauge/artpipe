"""Fit free cloth and ruled skirt geometry on animated skin."""
import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree
import trimesh
from capabilities.garmentextract.marks import project
from .wrap_parts import fit_depth
from garment_cut import marked_patch


from ..skin_shell import unit, mark_pinholes, marked_skin, close_rim, verify_shell, cuff_field, skin_neighbours, smooth_field, outward_hits


def sleeve_wall(wall, faces, parts):
    """Limit isolated thickness spikes, keeping the inner clearance and cuff."""
    arms = np.flatnonzero(np.isin(parts, (1, 2)))
    if not len(arms):
        return wall
    a, b = faces.ravel(), np.roll(faces, 1, axis=1).ravel()
    adjacency = coo_matrix((np.ones(len(a), bool), (a,b)), shape=(len(wall),)*2).tocsr()
    adjacency = adjacency.maximum(adjacency.T)
    neighbours = adjacency[arms] @ adjacency
    # Only consider peaks whose neighbours mostly lack the same relief.
    rows, cols = neighbours.nonzero()
    excess = wall[arms[rows]]-wall[cols] > .003
    peaks = np.flatnonzero(np.bincount(rows[excess], minlength=len(arms)) > .65*np.diff(neighbours.indptr))
    fixed = wall.copy()
    for row in peaks:
        local = neighbours.indices[neighbours.indptr[row]:neighbours.indptr[row+1]]
        fixed[arms[row]] = np.median(wall[local])
    return fixed


def paint_wrap(points, appearance):
    if appearance is None:
        return np.tile(np.array([174,173,170,255],np.uint8),(len(points),1))
    visual = appearance.visual
    if hasattr(visual,"to_color"):
        visual = visual.to_color()
    if not visual.defined:
        raise ValueError("The raw garment paint has no readable colours")
    # The colour mesh is in the same registered frame as the raw surface.
    # Interpolate at the nearest triangle to avoid blocky vertex sampling.
    hits, _, face = trimesh.proximity.closest_point(appearance, points)
    triangles = appearance.faces[face]
    bary = trimesh.triangles.points_to_barycentric(appearance.vertices[triangles],hits)
    bary = np.clip(bary,0.,1.)
    bary /= np.maximum(bary.sum(axis=1,keepdims=True),1e-12)
    colors = np.einsum("ni,nij->nj",bary,visual.vertex_colors[triangles])
    return np.rint(colors).astype(np.uint8)


def ring_offsets(anchors, normals, faces, height, camera, masks, rounds=3):
    """Adjust low-frequency offset from visible contour samples of each view."""
    from capabilities.retexture.raster import fill
    from capabilities.garmentextract.marks import resize_mask

    width, tall = camera["image_size"]
    scale = min(1.,480/max(width,tall))
    size = round(width*scale),round(tall*scale)
    y = anchors[:,1]
    low, high = np.quantile(y,[0.,1.])
    ring_axis = np.arange(low,high+.001,.055)
    ring = np.exp(-.5*((y[:,None]-ring_axis)/.038)**2)
    ring /= np.maximum(1e-12,ring.sum(axis=1,keepdims=True))
    views = [(a,camera["views"][a],resize_mask(mask,size[::-1])) for a,mask in masks.items()]
    current = height.copy()
    for _ in range(rounds):
        points = anchors + normals * current[:,None]
        design, want = [], []
        for angle, view, target in views:
            uv, depth = project(points,camera,view)
            moved,_ = project(points+.001*normals,camera,view)
            jac = (moved-uv)*scale/.001
            live,bary,_ = fill(uv[faces]*scale,size,-depth[faces])[:3]
            seen = live >= 0
            edge = seen & ~ndimage.binary_erosion(seen)
            if not edge.any():
                continue
            inside = ndimage.distance_transform_edt(target)
            outside, near = ndimage.distance_transform_edt(~target,return_indices=True)
            _, absent = ndimage.distance_transform_edt(target,return_indices=True)
            row,col = np.where(edge)
            # Use the outer contour and skip distant marks (hands and silhouette
            # disagreement across views are not reasons to inflate the cloth).
            er = np.where(target[row,col],absent[0,row,col],near[0,row,col])-row
            ec = np.where(target[row,col],absent[1,row,col],near[1,row,col])-col
            keep = (np.maximum(inside[row,col],outside[row,col]) <= 25)
            row,col,er,ec = row[keep],col[keep],er[keep],ec[keep]
            if not len(row):
                continue
            tri = faces[live[row,col]]
            share = bary[row,col]
            derivative = np.einsum("ni,nij->nj",share,jac[tri])
            local = np.einsum("ni,nij->nj",share,ring[tri])
            strength = 1. / np.sqrt(len(row))
            design.append((derivative[:,:,None]*local[:,None,:]).reshape(len(row)*2,-1)*strength)
            want.append(np.c_[ec,er].ravel()*strength)
        if not design:
            break
        matrix = np.vstack((*design,22*np.eye(ring.shape[1])))
        goal = np.concatenate((*want,np.zeros(ring.shape[1])))
        delta = np.linalg.lstsq(matrix,goal,rcond=None)[0]
        current = np.maximum(.006,current + ring@np.clip(delta,-.009,.009)*.7)
    return current


def drawing_material(points, normals, camera, masks, pictures):
    rgb, relief, confidence = np.zeros((len(points),3)), np.zeros(len(points)), np.zeros(len(points))
    means = {}
    for angle,path in (pictures or {}).items():
        if angle not in masks:
            continue
        with Image.open(path) as image:
            image = np.asarray(image.convert("RGB"),dtype=float)
        inside = ndimage.binary_erosion(masks[angle],iterations=3)
        if image.shape[:2]!=inside.shape:
            raise ValueError(f"{angle} material mark and drawing sizes differ.")
        if not inside.any():
            continue
        means[angle] = image[inside].mean(axis=0)
        view = camera["views"][angle]
        uv,_ = project(points,camera,view)
        coords = (uv[:,1]-.5,uv[:,0]-.5)
        participates = ndimage.map_coordinates(inside,coords,order=0)
        yaw = np.deg2rad(view["turn"])
        eye = camera["distance_m"]*np.array([np.sin(yaw),0.,np.cos(yaw)])+[0.,camera["height_m"],0.]
        weight = np.maximum(0.,(normals*unit(eye-points)).sum(axis=1))**3*participates
        rgb += np.column_stack([ndimage.map_coordinates(image[:,:,i],coords,order=1) for i in range(3)])*weight[:,None]
        luma = image@[.2126,.7152,.0722]
        smooth = ndimage.gaussian_filter(luma*inside,5)/np.maximum(.001,ndimage.gaussian_filter(inside.astype(float),5))
        relief += np.clip(ndimage.map_coordinates(luma-smooth,coords,order=1)*.00009,-.003,.003)*weight
        confidence += weight
    if not means:
        return None,relief,{}
    average = np.mean(list(means.values()),axis=0)
    valid = confidence>1e-6
    rgb[valid] /= confidence[valid,None]
    rgb[~valid] = average
    relief[valid] /= confidence[valid]
    return np.c_[np.rint(rgb).clip(0,255).astype(np.uint8),np.full(len(rgb),255,np.uint8)],relief,means


def refine_wrap(values, faces, maximum):
    """Split long edges conformingly while keeping every new skin anchor affine."""
    patterns = (
        ((0,1,2),), ((0,3,2),(3,1,2)), ((1,4,0),(4,2,0)), ((1,4,3),(0,3,4),(0,4,2)),
        ((2,5,1),(5,0,1)), ((0,3,5),(2,5,3),(2,3,1)), ((2,5,4),(1,4,5),(1,5,0)),
        ((0,3,5),(3,1,4),(5,4,2),(3,4,5)),
    )
    for _ in range(6):
        links = np.stack((faces,np.roll(faces,-1,axis=1)),axis=2)
        edges, inverse = np.unique(np.sort(links.reshape(-1,2),axis=1),axis=0,return_inverse=True)
        long = np.linalg.norm(values[edges[:,0],:3]-values[edges[:,1],:3],axis=1)>maximum
        if not long.any():
            break
        split = np.full(len(edges),-1)
        split[long] = len(values)+np.arange(long.sum())
        ids = split[inverse.reshape(-1,3)]
        patterns_used = (ids>=0) @ [1,2,4]
        points = np.c_[faces,ids]
        faces = np.vstack([points[patterns_used==i][:,pattern].reshape(-1,3)
                           for i,pattern in enumerate(patterns) if np.any(patterns_used==i)])
        values = np.vstack((values,values[edges[long]].mean(axis=1)))
    return values,faces


def opening_loops(rim):
    """Walk the directed border edges in their original order."""
    successor = dict(rim.tolist())
    loops = []
    while successor:
        first = next(iter(successor))
        loop = [first]
        point = successor.pop(first)
        while point != first:
            loop.append(point)
            point = successor.pop(point)
        loops.append(np.asarray(loop,dtype=int))
    return loops


def smooth_openings(values, faces, body, fixed=None):
    """Fit periodic curves to the marked cut and project the anchors to skin."""
    from garment_cut import _boundary

    rim = _boundary(faces)
    next_vertex = dict(rim.tolist())
    remaining = set(next_vertex)
    for _ in range(len(rim)):
        if not remaining:
            break
        index = min(remaining)
        chain = []
        while index in remaining:
            chain.append(index)
            remaining.remove(index)
            index = next_vertex[index]
        original = values[chain,:3].copy()
        length = np.linalg.norm(np.roll(original,-1,axis=0)-original,axis=1)
        span = np.r_[0.,np.cumsum(length)]
        if span[-1] < .014:
            continue
        count = max(8, round(span[-1]/.003))
        positions = np.linspace(0.,span[-1],count,endpoint=False)
        periodic = np.vstack((original,original[:1]))
        samples = np.column_stack([np.interp(positions,span,column) for column in periodic.T])
        curve = ndimage.gaussian_filter1d(samples,2.,axis=0,mode="wrap")
        proposed = np.column_stack([np.interp(span[:-1],np.r_[positions,span[-1]],np.r_[column,column[0]])
                                    for column in curve.T])
        shift = proposed-original
        shift /= np.maximum(1.,np.linalg.norm(shift,axis=1,keepdims=True)/.006)
        snapped,_,_ = trimesh.proximity.closest_point(body,original+shift)
        free = np.ones(len(chain),dtype=bool) if fixed is None else ~fixed[chain]
        values[np.asarray(chain)[free],:3] = snapped[free]
    return rim


def opposing_skin_limits(body, points, study):
    from scipy.spatial import cKDTree
    if study is None:
        return np.full(len(points),.18)
    _, locations = cKDTree(study["points"]).query(body.vertices)
    free = np.min(study["distances"],axis=0)[locations]
    field = np.where(free>=.25,.18,.4*free)
    nearest, _, ids = trimesh.proximity.closest_point(body,points)
    triangles = body.faces[ids]
    bary = np.clip(trimesh.triangles.points_to_barycentric(body.vertices[triangles],nearest),0.,1.)
    cap = (bary*field[triangles]).sum(axis=1)
    return np.maximum(.00022,cap)


def waistband_height(points, hip, chest, camera, masks, front_pixel):
    """Read the upper waistband edge around the torso in the calibrated drawings."""
    height = []
    for turn in (0,90,180,270):
        angle = f"{turn:03d}"
        view = camera["views"].get(angle)
        mask = masks.get(angle)
        cardinal = np.deg2rad(turn)
        direction = np.array([np.sin(cardinal),0.,np.cos(cardinal)])
        nearby = points[(abs(points[:,1]-chest[1])<.16)&(abs(points[:,0]-hip[0])<.19)]
        facing = (nearby-hip)@direction
        radius = np.quantile(facing,.78) if len(facing) else .13
        reference = hip+radius*direction
        if view is None or mask is None or not mask.any():
            height.append(height[0] if height else hip[1]+.11)
            continue
        uv,_ = project(np.vstack((reference,reference+[0.,.01,0.])),camera,view)
        if turn==0:
            edge = front_pixel
        else:
            y,x = np.where(mask)
            center = uv[0,0]
            local = abs(x-center)<max(13.,.20*(x.max()-x.min()))
            if not local.any():
                height.append(height[0])
                continue
            x,y = x[local],y[local]
            indices = x-x.min()
            columns = np.full(int(indices.max())+1,np.inf)
            np.minimum.at(columns,indices,y)
            edge = np.quantile(columns[np.isfinite(columns)],.25)
        height.append(reference[1]+(uv[0,1]-edge)*.01/max(1e-5,uv[0,1]-uv[1,1]))
    front,right,back,left = np.clip(height,height[0]-.040,height[0]+.016)
    phi = np.arctan2(points[:,0]-hip[0],points[:,2]-hip[2])
    return ((front+right+back+left)/4+(front-back)/2*np.cos(phi)+(right-left)/2*np.sin(phi)
            +(front+back-right-left)/4*np.cos(2*phi))


def complete_wrap(points, joints, camera, front, coverage, waistband_views=None, parts=None):
    """Use the shell's anatomical openings to keep the unseen material continuous."""
    from ..arms import pick

    names = {
        "hips": ("hips", "pelvis"), "neck": ("neck",),
        "head": ("head",), "chest": ("chest", "spine"),
    }
    marks = {key:pick(joints, *options) for key,options in names.items()}
    if any(value is None for value in marks.values()):
        raise ValueError("Anatomical wrap coverage needs hip, chest, neck and head joints")
    hip, neck, head, chest = (marks[key] for key in names)
    view = camera["views"]["000"]
    uv, depth = project(points, camera, view)
    scale = view["focal_pixels"]*depth
    center = view["axis_column"]
    yy,xx = np.nonzero(front)
    center_rows = yy[abs(xx-center)<max(8.,.12*(xx.max()-xx.min()))]
    if not len(center_rows):
        raise ValueError("The front garment mark has no center section")
    front_top, front_bottom = np.quantile(center_rows,[.01,.99])
    laterals, tabs, ankles = [], [], []
    hand = np.zeros(len(points),dtype=bool)
    for side, own in ((1,"left"),(-1,"right")):
        elbow, wrist, shoulder, foot = (pick(joints,own+suffix) for suffix in
                                       ("LowerArm","Hand","UpperArm","Foot"))
        if any(value is None for value in (elbow,wrist,shoulder,foot)):
            raise ValueError("Anatomical wrap coverage needs both arms and ankles")
        forearm = unit(wrist-elbow)
        outboard = side*(points[:,0]-(hip[0]+shoulder[0])/2) > 0
        along = (points-wrist)@forearm
        finger = pick(joints,own+"MiddleDistal",own+"MiddleProximal")
        hand_axis = unit(finger-wrist) if finger is not None else forearm
        hand_length = np.linalg.norm(finger-wrist) if finger is not None else .16
        reach = points-wrist
        station = reach@hand_axis
        palm = reach-np.clip(station,0.,hand_length)[:,None]*hand_axis
        hand |= outboard & (along>.003) & (np.linalg.norm(palm,axis=1)<.058)
        pixel_wrist = project(wrist[None],camera,view)[0][0]
        pixel_elbow = project(elbow[None],camera,view)[0][0]
        projected = unit(pixel_wrist-pixel_elbow)
        pixels = np.c_[xx,yy]-pixel_wrist
        border = np.abs(pixels@np.array([-projected[1],projected[0]]))<22
        distance = pixels@projected
        nearby = distance[border & (abs(distance)<60)]
        cuff = min(-.003,np.quantile(nearby,.98)/np.median(scale)) if len(nearby) else -.003
        cuff = max(-.055,cuff)
        if coverage=="upper":
            from .shirt import sleeve_stop
            stop = sleeve_stop(wrist,elbow,camera,waistband_views or {"000":front})
            if stop is not None:
                cuff = stop
        # Widen the arm/torso distinction below the armpit. A forearm
        # crossed in front of the torso must not crop the opposite sleeve.
        torso_radius = abs(shoulder[0]-hip[0])*.94
        arm_side = (side*(points[:,0]-hip[0])-torso_radius)
        local = np.maximum(cuff-along, -arm_side)
        laterals.append(local)
        tabs.append(arm_side)
        crop = yy[side*(xx-center)>0]
        ankle_uv = project(foot[None],camera,view)[0][0]
        end = min(float(np.quantile(crop,.995)),ankle_uv[1])
        ankles.append(np.where(side*(points[:,0]-hip[0])>0,(end-uv[:,1])/scale,.20))
    if coverage=="upper":
        neck_y = np.clip(front_top,
                         project(head[None],camera,view)[0][0,1]+8,
                         project(neck[None],camera,view)[0][0,1]+24)
        return np.minimum.reduce(((uv[:,1]-neck_y)/scale,(front_bottom-uv[:,1])/scale,*laterals)), hand
    # The waistband is a common plane across the pelvis. Both arms are cut
    # out below it without letting an isolated alpha island split a leg.
    width = max(10.,.26*(xx.max()-xx.min()))
    central = abs(xx-center)<width
    stripes = xx[central]-xx[central].min()
    top = np.full(int(stripes.max())+1,np.inf)
    np.minimum.at(top,stripes,yy[central])
    waist_uv = project(np.vstack((hip,chest)),camera,view)[0][:,1]
    waist_pixel = np.clip(np.median(top[np.isfinite(top)]),waist_uv[1]-24,waist_uv[0]-7)
    waist = waistband_height(points,hip,chest,camera,waistband_views or {"000":front},waist_pixel)
    if parts is not None:
        # Shoulder width cannot identify arms beside a broad pelvis.
        # Select from the rig before clipping the common waistband.
        arm = parts.at(points)[:,1:3].sum(axis=1) > .5
        pants = np.minimum.reduce((waist-points[:,1],*ankles))
        return np.where(arm,-.01,pants), hand
    pants = np.minimum.reduce((waist-points[:,1],*ankles,
                               *[np.maximum(-side,hip[1]-.14-points[:,1]) for side in tabs]))
    return np.where(hand,-.01,pants), hand


def fill_offsets(mesh, hits, default):
    known = np.isfinite(hits)
    if not known.any() or known.all():
        return np.where(known,hits,default)
    distances, nearest = skin_neighbours(mesh,known,.14)
    return np.where(known,hits,np.where(np.isfinite(distances),hits[nearest.clip(min=0)],default))


def cuff_radials(points, normals, joints):
    """Keep the sleeve allowance transverse to the arm around the wrist seam."""
    result = normals.copy()
    for side in ("left","right"):
        wrist, elbow = (joints[side+key] for key in ("Hand","LowerArm"))
        axis = unit(wrist-elbow)
        relative = points-wrist
        along = relative@axis
        radial = relative-along[:,None]*axis
        strength = np.clip((along+.065)/.044,0.,1.)*(np.linalg.norm(radial,axis=1)<.11)
        strength = np.where(along<.014,strength,0.)
        strength = strength*strength*(3-2*strength)
        result -= ((result@axis)*strength)[:,None]*axis
    return unit(result)


def outline_ceiling(points, normals, camera, masks, ceiling=.18, first_exit=False):
    """Limit depth along each growth ray at visible sheet contours."""
    cap = np.broadcast_to(ceiling,(len(points),)).astype(float).copy()
    if first_exit:
        return first_outline_exit(points,normals,camera,masks,cap)
    for angle,mask in masks.items():
        view = camera["views"][angle]
        contour = ndimage.distance_transform_edt(mask)-ndimage.distance_transform_edt(~mask)
        start, _ = project(points,camera,view)
        moved, _ = project(points+ceiling*normals,camera,view)
        field = lambda xy: ndimage.map_coordinates(contour,(xy[:,1]-.5,xy[:,0]-.5),order=1,cval=-60.)
        start_distance = field(start)
        end_distance = field(moved)
        # Silhouette rays can be tangent to the camera. Limit a growth ray
        # by how it crosses the contour, even if its surface faces sideways.
        live = (start_distance>-6.) & (end_distance<np.minimum(-1.5,start_distance-2.))
        if not live.any():
            continue
        picks = np.flatnonzero(live)
        low, high = np.zeros(len(picks)), np.full(len(picks),ceiling)
        for _ in range(8):
            middle = (high+low)*.5
            uv,_ = project(points[picks]+middle[:,None]*normals[picks],camera,view)
            inside = field(uv)>np.minimum(-1.5,start_distance[picks])
            low = np.where(inside,middle,low)
            high = np.where(inside,high,middle)
        cap[picks] = np.minimum(cap[picks],np.maximum(.004,low))
    return cap


def first_outline_exit(points, normals, camera, masks, cap):
    """Find the first exit, including gaps between two drawn cloth islands."""
    for angle, mask in masks.items():
        view = camera["views"][angle]
        sdf = ndimage.distance_transform_edt(mask)-ndimage.distance_transform_edt(~mask)

        def sample(offset):
            xy,_ = project(points+offset[:,None]*normals,camera,view)
            return ndimage.map_coordinates(sdf,(xy[:,1]-.5,xy[:,0]-.5),order=1,cval=-60.)

        start = sample(np.zeros(len(points)))
        target = np.minimum(-1.5,start)
        active = start>-5.
        edge = cap.copy()
        prev = np.zeros(len(points))
        for step in np.arange(.004,.070,.004):
            distance = np.minimum(cap,step)
            value = sample(distance)
            crossed = active & (distance>prev) & (value<target)
            estimate = prev+(distance-prev)*.5
            edge = np.where(crossed,np.maximum(.004,estimate),edge)
            active &= ~crossed & (distance<cap)
            prev = distance
            if not active.any():
                break
        cap = np.minimum(cap,edge)
    return cap


def torso_leg_section(body, y, joints):
    """Select the pelvis or leg loops at this height; ignore hand sections."""
    segments = trimesh.intersections.mesh_plane(body,[0,1,0],[0,y,0])
    knots, ids = np.unique(np.round(segments.reshape(-1,3),7),axis=0,return_inverse=True)
    groups = trimesh.graph.connected_components(ids.reshape(-1,2),min_len=3)
    if not groups:
        raise ValueError("The skirt could not find a pelvis or leg section")
    loops = [knots[group][:,[0,2]] for group in groups]
    selected = []
    for side in ("left","right"):
        hip, knee = (joints[side+name] for name in ("UpperLeg","LowerLeg"))
        share = np.clip((hip[1]-y)/max(.001,hip[1]-knee[1]),0.,1.)
        guide = ((1-share)*hip+share*knee)[[0,2]]
        selected.append(min(range(len(loops)),key=lambda i:np.linalg.norm(loops[i].mean(axis=0)-guide)))
    return np.vstack([loops[index] for index in sorted(set(selected))])


def capped_lower_surface(mesh, allowance, cap):
    """Smooth the joined trouser shell without reintroducing abrupt cap seams."""
    result = np.minimum(allowance,cap)
    edges = mesh.edges_unique
    length = mesh.edges_unique_length
    for _ in range(4):
        envelope = result.copy()
        np.minimum.at(envelope,edges[:,0],result[edges[:,1]]+.60*length)
        np.minimum.at(envelope,edges[:,1],result[edges[:,0]]+.60*length)
        result = envelope
    return np.minimum(smooth_field(mesh,result,4),cap)


def fly_cap(points, normals, offsets, joints):
    """Do not let an isolated fly fold control front pelvis depth."""
    hip = joints.get("hips",joints.get("pelvis"))
    half = max(.065,abs(joints["leftUpperLeg"][0]-hip[0]))
    dx,dy,dz = (points-hip).T
    forward = (dz>0)&(normals[:,2]>.24)
    edge = forward & (abs(dx)>.43*half)&(abs(dx)<1.03*half)&(abs(dy)<.18)
    if edge.sum()<8:
        return offsets
    ring = np.arange(-.18,.181,.055)
    levels = []
    for y in ring:
        near = edge & (abs(dy-y)<.040)
        levels.append(np.median(offsets[near]) if near.any() else np.nan)
    values = np.asarray(levels)
    known = np.isfinite(values)
    cap = np.interp(dy,ring[known],values[known])+.0015
    center = np.clip((.68*half-abs(dx))/(.30*half),0.,1.)
    height = np.clip((.145-abs(dy))/.060,0.,1.)
    gain = center*height*forward
    gain = gain*gain*(3-2*gain)
    return offsets-gain*np.maximum(0.,offsets-cap)


def dress_lower_trunk(points,normals,amounts,faces,transition,labels):
    """Ease the low torso out to the widest observed ring above the hip."""
    chain = waist_chain(points,faces,transition)
    center = points[chain][:,[0,2]].mean(axis=0)
    exterior = points+normals*amounts[:,None]
    section = exterior[:,[0,2]]-center
    radius = np.linalg.norm(section,axis=1)
    direction = unit(section)
    heights = points[:,1]-transition
    torso = (labels==0)&(heights>=-.00001)&(heights<.14)
    if torso.sum()<30:
        return normals,amounts
    bins = np.linspace(-np.pi,np.pi,33)
    angle = np.arctan2(section[:,1],section[:,0])
    unsigned = (angle+np.pi)%(2*np.pi)
    band = np.minimum(31,np.floor(unsigned/(2*np.pi)*32).astype(int))
    profile = np.full(32,np.nan)
    for slot in range(32):
        observed = torso & ((abs(band-slot)<=1)|(abs(band-slot)>=31))
        if observed.any():
            profile[slot] = np.quantile(radius[observed],.88)
    valid = np.isfinite(profile)
    if not valid.any():
        return normals,amounts
    filled = np.interp(np.arange(32),np.flatnonzero(valid),profile[valid],period=32)
    filled = ndimage.gaussian_filter1d(filled,1.1,mode="wrap")
    wanted = np.interp(unsigned,.5*(bins[:-1]+bins[1:])+np.pi,filled,period=2*np.pi)
    mix = np.clip((.125-heights)/.125,0.,1.)
    increase = np.clip(wanted-radius,0.,.027)*mix**2*(3-2*mix)*torso
    exterior[:,[0,2]] += direction*increase[:,None]
    delta = exterior-points
    return unit(delta),np.linalg.norm(delta,axis=1)


def fit_wrap(body, raw, appearance, camera, mark, cuffs, joints=None, skirt=None, study=None, pictures=None, coverage=None, parts=None, smooth_chest=False, seat=None, loose=False, trousers=None):
    """Grow painted cloth from the same skin surface used by close shells."""
    unknown = mark.get("unknown",{}) if coverage else {}
    masks = {angle:mark_pinholes(mask) for angle,mask in mark["masks"].items() if mask.any()}
    if len(masks) < 2 or "000" not in masks:
        raise ValueError("A wrapped garment needs a marked front and at least one other view")
    source, signed, weights, _, _ = marked_skin(body,camera,masks,levels=0)
    known = weights > .001
    distance, nearest = skin_neighbours(source,known,.024)
    unseen = ~known & np.isfinite(distance)
    signed[unseen] = signed[nearest[unseen]] - .14*distance[unseen]
    if coverage is not None:
        signed, _ = complete_wrap(source.vertices,joints,camera,masks["000"],coverage,mark["masks"],parts)
    hems = {}
    if loose and coverage=="lower":
        from .low_hem import drawn_hems
        hems = drawn_hems(camera,mark["section_masks"],joints,mark.get("gather_height_m"))
        for side,sign in (("left",1),("right",-1)):
            if side in hems:
                leg = sign*(source.vertices[:,0]-joints["hips"][0])>0
                signed[leg] = np.minimum(signed[leg],source.vertices[leg,1]-joints[side+"Foot"][1]-.028)
    if coverage=="upper" and "leftShoulder" in joints and "rightShoulder" in joints:
        from .rim_checks import neck_opening

        if "neck_masks" not in mark and len(masks)>=3:
            # The front V is lower than the rear of a raised collar.
            zone = np.linalg.norm((source.vertices-joints["neck"])[:,[0,2]],axis=1)<.12
            upper = zone & (source.vertices[:,1]>joints["neck"][1]-.10)
            signed[upper] = joints["head"][1]-source.vertices[upper,1]
        if mark.get("belt_masks") and skirt is None:
            from .shirt import shirt_waist
            hip = joints["hips"]
            waist = shirt_waist(source.vertices,hip,joints["chest"],camera,mark["belt_masks"])
            # Extend the trunk past the waistband, never the sleeve openings.
            torso = parts.at(source.vertices).argmax(axis=1)==0
            low = torso & (source.vertices[:,1] < joints["neck"][1]-.11)
            signed[low] = source.vertices[low,1]-waist[low]+.045
        signed = np.minimum(signed,neck_opening(source.vertices,joints,camera,mark.get("neck_masks",mark["masks"]),unknown))
        if "neck_masks" not in mark and len(masks)>=3 and skirt is None:
            # The central nape can inherit the top of the head from a
            # profile. Bound it by the two lateral collar returns.
            xyz = source.vertices-joints["neck"]
            radius = np.linalg.norm(xyz[:,[0,2]],axis=1)
            nape = (radius<.125)&(xyz[:,2]<.022)&(xyz[:,1]>0)
            ends = nape & (abs(xyz[:,0])>.055)&(abs(xyz[:,0])<.090)&(abs(signed)<.009)
            if ends.sum()>=4:
                cap = np.median(xyz[ends,1]+signed[ends])+.004
                signed[nape] = np.minimum(signed[nape],cap-xyz[nape,1])
    signed = np.minimum(signed,cuff_field(source.vertices,camera,masks,cuffs))
    transition = skirt_transition(joints,camera,mark.get("belt_masks")) if skirt is not None else None
    waist_clip = None
    if transition is not None:
        pelvis = torso_leg_section(body,transition,joints)
        waist_clip = (pelvis[:,0].min()-.012,pelvis[:,0].max()+.012)
        signed = skirt_upper_mark(source.vertices,signed,joints,camera,masks["000"],skirt,waist_clip)
    values, faces, rim = marked_patch(np.c_[source.vertices,source.vertex_normals],source.faces,signed,largest=True)
    if waist_clip is not None:
        left, right = waist_clip
        trunk = (values[:,0]>=left)&(values[:,0]<=right)
        cut = np.where(trunk,values[:,1]-transition,1.)
        values, faces, rim = marked_patch(values,faces,cut,largest=True)
    if not len(rim):
        raise ValueError("The selected wrap needs openings on the skin")
    values,faces = refine_wrap(values,faces,.012)
    anchors = values[:,:3]
    patch = trimesh.Trimesh(anchors,faces,process=False)
    normals = unit(smooth_field(patch,unit(values[:,3:6]),5))
    if coverage=="upper":
        normals = cuff_radials(anchors,normals,joints)
    diagnostics = {"same_part_rejected_hits":0}
    if raw is not None and parts is not None and coverage == "lower":
        raw, diagnostics["hand_faces_removed"] = parts.without_hand_faces(raw)
    limit = float(np.clip(.20*np.linalg.norm(raw.extents),.06,.18)) if raw is not None else .14
    membership = parts.at(anchors) if parts is not None else None
    ceiling = limit
    measured = np.full(len(anchors),np.nan)
    if parts is not None:
        ceiling = parts.cap(anchors,membership.argmax(axis=1))
        if raw is not None:
            measured = outward_hits(raw,anchors,normals,ceiling,parts,membership,diagnostics)
        coarse = np.minimum(fit_depth(parts,anchors,membership,measured),ceiling)
    else:
        hits = outward_hits(raw,anchors,normals,limit) if raw is not None else np.full(len(anchors),np.nan)
        coarse = smooth_field(patch,np.clip(fill_offsets(patch,hits,.008),.006,limit),8)
    cap = opposing_skin_limits(body,anchors,study)
    outlined = ring_offsets(anchors,normals,faces,coarse,camera,masks,rounds=3 if raw is not None else 9)
    if parts is not None:
        # Project the contour correction into the same low-frequency part model.
        outlined = np.minimum(fit_depth(parts,anchors,membership,outlined),ceiling)
    fit = np.minimum(smooth_field(patch,np.minimum(outlined,cap),4),cap)
    ring_change = outlined-coarse
    # Subdivide the trimmed patch as a unit so every midpoint stays exactly
    # on its original donor triangle and there are no T-junctions at rims.
    fine_values,fine_faces = refine_wrap(np.c_[anchors,normals,fit],faces,.005)
    smooth_openings(fine_values,fine_faces,body,
                    None if transition is None else abs(fine_values[:,1]-transition)<2e-6)
    fine = fine_values[:,:3]
    fine_mesh = trimesh.Trimesh(fine,fine_faces,process=False)
    fine_normals = unit(fine_values[:,3:6])
    if coverage=="upper":
        fine_normals = cuff_radials(fine,fine_normals,joints)
    if parts is None:
        measured = outward_hits(raw,fine,fine_normals,limit) if raw is not None else np.full(len(fine),np.nan)
        fine_raw = np.clip(fill_offsets(fine_mesh,measured,.006),.006,limit)
        detail = fine_raw - smooth_field(fine_mesh,fine_raw,8)
        detail = np.clip(smooth_field(fine_mesh,detail,2),-.008,.008)
    else:
        detail = np.zeros(len(fine))
    drawing_colors, drawn_relief, colour_means = drawing_material(fine,fine_normals,camera,masks,pictures)
    outer_cap = None
    requested = np.maximum(.005,fine_values[:,6]+(drawn_relief if raw is None else detail))
    if parts is not None:
        caps = parts.cap(fine,parts.at(fine).argmax(axis=1))
        outer_cap = outline_ceiling(fine,fine_normals,camera,masks,caps,first_exit=True)
    elif coverage:
        outer_cap = outline_ceiling(fine,fine_normals,camera,masks)
    if outer_cap is not None:
        requested = np.minimum(requested,outer_cap)
    fine_cap = opposing_skin_limits(body,fine,study)
    outside = np.minimum(smooth_field(fine_mesh,np.minimum(requested,fine_cap),3),fine_cap)
    if outer_cap is not None:
        outside = np.minimum(outside,outer_cap)
    if coverage=="lower":
        combined_cap = fine_cap if outer_cap is None else np.minimum(fine_cap,outer_cap)
        outside = capped_lower_surface(fine_mesh,outside,combined_cap)
        outside = fly_cap(fine,fine_normals,outside,joints)
    outside = np.maximum(.00019,outside)
    inner_gap = np.minimum(.004,outside*.72)
    # A point just inside the donor can be closer to its dark lining. The
    # outward ray already found the corresponding exterior for those points.
    paint_depth = np.where(np.isfinite(measured),measured,outside) if parts is None else outside
    colors = paint_wrap(fine + paint_depth[:,None]*fine_normals,appearance) if appearance is not None else drawing_colors
    if colors is None and raw is not None:
        colors = paint_wrap(fine,None)
    if colors is None:
        raise ValueError("A drawing-only wrap needs registered colour pictures")
    before = colors[:,:3].mean(axis=0)
    if colour_means and appearance is not None:
        target = np.mean(list(colour_means.values()),axis=0)
        tone = target/np.maximum(before,1.)
        colors[:,:3] = np.rint(colors[:,:3]*tone).clip(0,255).astype(np.uint8)
    from garment_cut import _boundary

    mm = lambda x: round(float(np.median(x))*1000,2)
    stats = {"unused_material_views": sorted(set(pictures or {})-colour_means.keys()), "skin_gap_mm":mm(inner_gap), "anchors":len(fine), "coarse_edge_median_mm":mm(patch.edges_unique_length),
             "fine_edge_median_mm":mm(fine_mesh.edges_unique_length), "raw_ray_hits":int(np.isfinite(measured).sum()),
             "fine_offset_median_mm":mm(outside), "maximum_ring_adjustment_mm":round(float(np.max(np.abs(ring_change)))*1000,2),
             "hollow_limited_anchors":int((fine_cap < requested).sum()),"anchors_below_4mm":int((outside<.004).sum()),
             "studied_skin_poses":len(study["distances"]) if study is not None else 0,
             "paint_mean_before_rgb":np.round(before,1).tolist(),
             "paint_mean_after_rgb":np.round(colors[:,:3].mean(axis=0),1).tolist(),
             "drawing_mean_rgb":{key:np.round(value,1).tolist() for key,value in colour_means.items()}}
    fine_parts = None
    if parts is not None:
        stats.update(diagnostics)
        stats["part_rings_mm"] = 55
        fine_labels = parts.at(fine).argmax(axis=1)
        fine_limits = parts.cap(fine,fine_labels)
        outside = np.minimum(outside,fine_limits)
        if coverage=="upper" and transition is not None:
            fine_normals,outside = dress_lower_trunk(fine,fine_normals,outside,fine_faces,transition,fine_labels)
        inner_gap = np.minimum(.004,outside*.72)
        fine_parts = np.c_[fine_labels,outside,fine_limits]
    if smooth_chest and coverage=="upper":
        chest,neck = joints["chest"],joints["neck"]
        low,high = chest[1]-.070,neck[1]-.055
        vertical = np.clip((fine[:,1]-low)/.055,0.,1.)*np.clip((high-fine[:,1])/.045,0.,1.)
        medial = np.clip((.21-abs(fine[:,0]-chest[0]))/.065,0.,1.)
        forward = np.clip((fine_normals[:,2]-.08)/.46,0.,1.)
        mix = vertical*medial*forward
        mix = mix*mix*(3.-2.*mix)
        # Retain the body's chest curvature and a constant cloth allowance.
        # The old hard front plate offset is not a separate relief layer.
        target = np.minimum(.014,np.maximum(.004,fine_cap))
        outside = (1.-mix)*outside+mix*target
        inner_gap = np.minimum(.004,outside*.72)
        stats["smooth_chest_samples"] = int((mix>.5).sum())
    loose_shift = None
    leg_fit = None
    if loose and coverage=="lower" and parts is not None:
        from .loose_sections import close_depth_residual, loose_trousers, match_front

        loose_shift,leg_profiles,gather = loose_trousers(
            fine,fine_normals,outside,parts.at(fine),joints,camera,
            mark["section_masks"],mark.get("gather_height_m"),mark.get("visible_hem_height_m"))
        loose_shift = smooth_field(fine_mesh,loose_shift,5)
        membership = parts.at(fine)
        labels = membership.argmax(axis=1)
        loose_shift = close_depth_residual(fine,fine_normals,outside,loose_shift,fine_faces,
                                           labels,joints,leg_profiles,gather,mark.get("visible_hem_height_m"))
        for _ in range(2):
            loose_shift = match_front(fine,fine_normals,outside,loose_shift,fine_faces,camera,
                                      mark["section_masks"]["000"],membership)
        leg_fit = leg_profiles,gather,labels
        stats["loose_outline_adjustment_mm"] = round(float(np.linalg.norm(loose_shift,axis=1).max()*1000),2)
        stats["largest_skin_anchor_gap_mm"] = round(float(np.linalg.norm(
            fine_normals*outside[:,None]+loose_shift,
            axis=1).max()*1000),2)
    skirt_measure = None
    skirt_sections = None
    hem_ring = None
    hem_y = None
    depth_shift = np.zeros(len(fine))
    shoulder_shift = np.zeros(len(fine))
    if fine_parts is not None and coverage=="upper":
        from .wrap_profile import HEIGHT_SMOOTHING, MAX_DEPTH_ALLOWANCE, fit_profile_sections

        from .shoulders import smooth_shoulder_offsets

        outside = np.minimum(fine_cap,smooth_shoulder_offsets(fine,outside,joints))
        inner_gap = np.minimum(.004,outside*.72)
        normal_depth = abs(fine_normals[:,2])
        trunk = fine_parts[:,0]==0
        outside[trunk] = np.minimum(outside[trunk],MAX_DEPTH_ALLOWANCE/np.maximum(.001,normal_depth[trunk]))
        inner_gap[trunk] = np.minimum(.004,outside[trunk]*.72)
        outer_patch = trimesh.Trimesh(fine+fine_normals*outside[:,None],fine_faces,process=False)
        depth_shift = fit_profile_sections(outer_patch,fine_parts,camera,mark,joints)
        remaining = np.maximum(0.,MAX_DEPTH_ALLOWANCE-outside*normal_depth)
        depth_shift = np.clip(depth_shift,-remaining,remaining)
        stats["profile_depth_change_mm"] = round(1000*float(abs(depth_shift).max()),2)
        stats["profile_depth_smoothing_mm"] = round(HEIGHT_SMOOTHING*1000)
    neck_loop = None
    loops = []
    neck_zone = np.zeros(len(fine))
    if coverage=="upper":
        loops = opening_loops(_boundary(fine_faces))
        neck_loop = max(loops,key=lambda group:float(fine[group,1].mean()))
        rim_side = float(fine[neck_loop,1].min())
        distance = cKDTree(fine[neck_loop]).query(fine)[0]
        neck_zone = np.clip((.046-distance)/.046,0.,1.)
        neck_zone = neck_zone**2*(3.-2.*neck_zone)
        outside = (1.-neck_zone)*outside+.008*neck_zone
        inner_gap = (1.-neck_zone)*inner_gap+.005*neck_zone
        if "neck_masks" not in mark and len(masks)>=3:
            # One rolled wall. A second lip below it reads as another collar.
            outside += .005*neck_zone
            inner_gap += .002*neck_zone
        depth_shift *= 1.-neck_zone
        stats["neck_rim_points"] = len(neck_loop)
        stats["neck_rim_low_mm"] = round(1000*rim_side,2)
    if coverage=="upper":
        from .shoulders import shoulder_lift

        shoulder_shift = shoulder_lift(fine,fine_normals,outside,camera,mark["masks"]["000"],joints)
        shoulder_shift *= (1.-neck_zone)**2
        stats["shoulder_line_adjustment_mm"] = round(1000*float(abs(shoulder_shift).max()),2)
    if transition is not None:
        hem_masks = {**mark["masks"],**mark.get("hem_masks",{})}
        inner, normals, wall, fine_faces, colors, source_anchors, rings, hem_y, skirt_measure, hem_stats, skirt_sections, hem_ring = extend_waist(
            body,raw,appearance,camera,masks,joints,transition,skirt,
            fine,fine_normals,fine_faces,outside,inner_gap,colors, bool(coverage),parts,
            hem_masks,depth_shift,shoulder_shift,trousers)
        stats.update(skirt_rings=rings,skirt_slit=skirt,skirt_transition_mm=round(transition*1000,2),
                     single_waist_surface=True,hem_y_m=round(hem_y,5),**hem_stats)
    else:
        inner, normals, wall = fine+fine_normals*inner_gap[:,None], fine_normals, outside-inner_gap
        inner[:,2] += depth_shift
        inner[:,1] += shoulder_shift
        if loose_shift is not None:
            inner += loose_shift
        source_anchors = fine
    if seat is not None:
        inner, raised = seat(inner,normals,source_anchors)
        stats["underlayer_adjustment"] = raised
    if leg_fit is not None:
        from .ring_check import smooth_legs
        cloth, stats["leg_rings"] = smooth_legs(
            fine, inner+normals*wall[:,None],fine_faces,joints,leg_fit[1],mark.get("visible_hem_height_m"))
        from .waist_blend import blend as blend_waist
        cloth = blend_waist(cloth,joints["hips"],fine)
        inner = cloth-normals*wall[:,None]
        if hems:
            from .low_hem import straighten
            straighten(fine,inner,normals,wall,joints,hems)
            stats["straight_hems_m"] = hems
    if coverage == "upper" and fine_parts is not None:
        owners = np.zeros(len(wall), dtype=int)
        owners[:len(fine_parts)] = fine_parts[:, 0]
        fixed = sleeve_wall(wall, fine_faces, owners)
        stats["sleeve_spikes_reduced"] = int((fixed < wall).sum())
        wall = fixed
        if transition is None:
            from .shirt import folded_edges
            folded_edges(loops,neck_loop,fine,owners,wall,joints,stats,inner,normals)
            if mark.get("belt_masks"):
                from .shirt import shirt_waist
                height = shirt_waist(fine,joints["hips"],joints["chest"],camera,mark["belt_masks"])
                blend = np.clip((fine[:,1]-height)/.05,0.,1.)
                blend = np.where(owners==0,blend*blend*(3-2*blend),1.)
                wall = .002+(wall-.002)*blend
                tucked = fine+fine_normals*.001
                inner[:] = tucked+blend[:,None]*(inner-tucked)
                stats["waist_tuck_mm"] = 45
    rim = _boundary(fine_faces)
    roll = np.ones(len(inner))
    if hem_y is not None:
        roll[inner[:,1]<=hem_y+.0001] = 0.
    mesh, _ = close_rim(inner,normals,fine_faces,rim,wall,colors,gap=0,rolled=roll,rim_radius=.0016)
    if leg_fit is not None:
        profiles,gather,labels = leg_fit
        exterior = trimesh.Trimesh(mesh.vertices[:len(inner)],fine_faces,process=False)
        stats["leg_depth_check"] = profiles.report(
            exterior,joints,gather,labels,body,parts.at(body.vertices).argmax(axis=1),
            hem=mark.get("visible_hem_height_m"))
        stats["boot_opening_height_mm"] = round(1000*gather,2)
        distances = np.concatenate([trimesh.proximity.closest_point(body,section)[1]
                                    for section in np.array_split(exterior.vertices,32)])
        peak = int(distances.argmax())
        stats["largest_air_gap_mm"] = round(1000*float(distances[peak]),2)
        stats["largest_air_gap_at_height_mm"] = round(1000*float(exterior.vertices[peak,1]),2)
        knee = .5*(joints["leftLowerLeg"][1]+joints["rightLowerLeg"][1])
        calf = exterior.vertices[:,1]<knee
        stats["largest_calf_air_gap_mm"] = round(1000*float(distances[calf].max(initial=0.)),2)
    skin_anchors = np.vstack((source_anchors,source_anchors,source_anchors[rim[:,0]]))
    if neck_loop is not None:
        edge = mesh.vertices[neck_loop]
        mesh.metadata["neck_rim"] = edge
        stats["neck_rim_range_mm"] = np.round(1000*np.stack((edge.min(axis=0),edge.max(axis=0))),2).tolist()
    mesh.metadata["wrap_rim"] = np.unique(rim)
    mesh.metadata["proof_exterior"] = mesh.vertices[:len(inner)]
    if skirt_sections is not None:
        mesh.metadata["skirt_sections"] = skirt_sections
        mesh.metadata["skirt_hem"] = hem_ring
    if fine_parts is not None:
        checks = np.vstack((fine_parts,skirt_measure)) if skirt_measure is not None else fine_parts
        full_checks = np.vstack((checks,checks,checks[rim[:,0]]))
        mesh.metadata["part_checks"] = full_checks
    verify_shell(mesh)
    if coverage:
        loops = opening_loops(rim)
        expected = {"upper":4,"lower":3}[coverage]
        stats["opening_loops"] = len(loops)
        if coverage=="lower" and loops:
            mesh.metadata["waist_loop"] = max(loops,key=lambda loop: inner[loop,1].mean())
        if len(loops) != expected:
            raise ValueError(f"The {coverage} wrap has {len(loops)} opening loops; expected {expected}")
        # These faces exist only in the visibility check, on the inside edge.
        caps = np.vstack([np.c_[np.full(len(loop)-2,loop[0]),loop[1:-1],loop[2:]] for loop in loops])
        mesh.metadata["proof_openings"] = inner[caps]
    return mesh,skin_anchors,stats


def skirt_transition(joints, camera=None, belt_marks=None):
    hips = joints.get("hips",joints.get("pelvis"))
    if hips is None:
        raise ValueError("A skirt needs the rig hip center")
    if belt_marks and camera is not None:
        heights = []
        for angle,mask in belt_marks.items():
            if not mask.any():
                continue
            view = camera["views"][angle]
            uv,_ = project(np.stack((hips,hips+[0.,.010,0.])),camera,view)
            edge = float(np.quantile(np.nonzero(mask)[0],.92))
            height = hips[1]+.010*(edge+.5-uv[0,1])/(uv[1,1]-uv[0,1])
            heights.append(height)
        if heights:
            return float(np.median(heights))
    return float(hips[1])


def skirt_upper_mark(points, signed, joints, camera, front, slit, waist_clip):
    """Keep cuffs off the skirt cut and fill the hidden waist behind the opening."""
    hip = joints.get("hips",joints.get("pelvis"))
    _, y, z = (points-hip).T
    left,right = waist_clip
    trunk = (points[:,0]>=left)&(points[:,0]<=right)
    at_waist = abs(y)<.10
    if slit in ("front","both"):
        view = camera["views"]["000"]
        uv, _ = project(points,camera,view)
        center = view["axis_column"]
        row = front[int(np.clip(round(np.median(uv[at_waist & trunk,1])),0,len(front)-1))]
        gap = []
        for side in (-1,1):
            cols = np.flatnonzero(row & ((np.arange(len(row))-center)*side>0))
            gap.append(np.min(abs(cols-center)) if len(cols) else 0.)
        gap = np.clip(gap,3.,35.)
        mouth = abs(uv[:,0]-center)-np.where(uv[:,0]<center,gap[0],gap[1])
        opening = (z > 0) & (mouth < 0)
    else:
        opening = np.zeros(len(points),dtype=bool)
    strength = .024*(1-abs(y)/.10)
    fill = at_waist & trunk & ~opening
    signed = np.where(fill,np.maximum(signed,strength),signed)
    return signed


def waist_chain(anchors, faces, transition):
    from garment_cut import _boundary

    rim = _boundary(faces)
    level = abs(anchors[:,1]-transition)<2e-6
    waist = rim[level[rim].all(axis=1)]
    outgoing = dict(waist.tolist())
    keys = set(outgoing)-set(waist[:,1])
    chains = []
    while outgoing:
        node = min(keys & outgoing.keys()) if keys & outgoing.keys() else min(outgoing)
        chain = [node]
        while node in outgoing:
            node = outgoing.pop(node)
            chain.append(node)
        chains.append(chain)
    if not chains:
        raise ValueError("The marked upper coat has no waist edge to continue into the skirt")
    return np.asarray(max(chains,key=len))


def skirt_skin_anchors(body, points, joints, top, parts=None):
    hip = joints.get("hips",joints.get("pelvis"))
    samples = []
    for side,word,group in ((-1,"right",4),(1,"left",3)):
        if parts is not None:
            leg = parts.skirt_donor(group)
        else:
            own = (body.vertices[body.faces,0]-hip[0]).mean(axis=1)*side>=0
            leg = trimesh.Trimesh(body.vertices,body.faces[own],process=False)
        query = points.copy()
        knee = joints.get(word+"LowerLeg",hip-[0,.4,0])
        query[:,1] = np.maximum(query[:,1],.63*hip[1]+.37*knee[1])
        sample,_,_ = trimesh.proximity.closest_point(leg,query)
        samples.append(sample)
    hip_query = points.copy()
    hip_query[:,1] = hip[1]
    hip_query[:,0] = .65*hip[0]+.35*points[:,0]
    pelvis_surface = body if parts is None else parts.skirt_donor(0)
    pelvis,_,_ = trimesh.proximity.closest_point(pelvis_surface,hip_query)
    lateral = np.clip(.5+(points[:,0]-hip[0])/.135,0.,1.)
    left = lateral*lateral*(3.-2.*lateral)
    # Direct hip weights are applied only to the collar of the skirt at
    # the belt. Each lower side follows its corresponding upper leg.
    height = np.clip((points[:,1]-(top-.085))/.085,0.,1.)
    share = height*height*(3.-2.*height)
    return np.c_[samples[0],(1-share)*(1-left),samples[1],(1-share)*left,pelvis,share]


def extend_waist(body, raw, appearance, camera, masks, joints, transition, slit,
                 fine, fine_normals, face, outside, inner_gap, colours, bound_outline=False,
                 parts=None, hem_masks=None, depth_shift=None, shoulder_shift=None, trousers=None):
    """Join each fitted belt point to the corresponding drawn hem point."""
    from .ruled_skirt import ruled_rings

    chain = waist_chain(fine,face,transition)
    closed = chain[0]==chain[-1]
    if closed:
        chain = chain[:-1]
    if len(chain)<8:
        raise ValueError("The waist outline is too short to form the skirt")
    exterior = fine+fine_normals*outside[:,None]
    interior = fine+fine_normals*inner_gap[:,None]
    if depth_shift is not None:
        exterior[:,2] += depth_shift
        interior[:,2] += depth_shift
    if shoulder_shift is not None:
        exterior[:,1] += shoulder_shift
        interior[:,1] += shoulder_shift
    fallback = float(np.quantile(raw.vertices[:,1],.015)) if raw is not None else transition-.19
    lower,low_inner,radial,hem_stats,sections = ruled_rings(exterior[chain],interior[chain],
                                                   hem_masks or masks,camera,fallback)
    ring_count = len(lower)+1
    lower = lower.reshape(-1,3)
    low_inner = low_inner.reshape(-1,3)
    normals = np.c_[radial[:,0],np.zeros(len(chain)),radial[:,1]]
    bottom = float(lower[:,1].min())
    skirt_measure = np.zeros((len(lower),3))
    joined = np.vstack((chain,np.arange(len(lower)).reshape(-1,len(chain))+len(fine)))
    a,b = joined[:-1,:-1],joined[:-1,1:]
    c,d = joined[1:,:-1],joined[1:,1:]
    if closed:
        a,b = joined[:-1],np.roll(joined[:-1],-1,axis=1)
        c,d = joined[1:],np.roll(joined[1:],-1,axis=1)
    cells = np.stack((np.stack((b,a,c),axis=-1),np.stack((b,c,d),axis=-1)),axis=2)
    if slit in ("back","both") and "180" in masks:
        combined = np.vstack((exterior,lower))
        col = int(np.argmin((normals[:,2]+np.roll(normals[:,2],-1))[:a.shape[1]]))
        centers = combined[cells[:,col]].mean(axis=(1,2))
        uv,_ = project(centers,camera,camera["views"]["180"])
        edge = ndimage.map_coordinates(masks["180"].astype(float),(uv[:,1]-.5,uv[:,0]-.5),order=1,mode="nearest")
        # A vent is one continuous notch open at the hem, not a collection
        # of holes from individual negative pixels in the rear drawing.
        candidates = np.flatnonzero((edge<.35) & (centers[:,1]<bottom+.18))
        keep = np.ones(cells.shape[:2],bool)
        if len(candidates) and candidates[-1] >= len(centers)-4:
            keep[max(1,candidates[0]):,col] = False
        panel = cells[keep].reshape(-1,3)
    else:
        panel = cells.reshape(-1,3)
    faces = np.vstack((face,panel))
    # Keep the single original waist row as the shared seam: no overlapping lining.
    anchors = np.c_[fine,np.zeros(len(fine)),fine,np.zeros(len(fine)),fine,np.ones(len(fine))]
    if parts is not None and bound_outline:
        upper_height = fine[:,1]-transition
        torso = parts.at(fine).argmax(axis=1)==0
        upper = torso & (upper_height>=-.00002) & (upper_height<.12)
        if upper.any():
            support = skirt_skin_anchors(body,fine[upper],joints,transition,parts)
            support[:,8:11] = fine[upper]
            anchors[upper] = support
    weights = skirt_skin_anchors(body,lower,joints,transition,parts)
    nodes = np.vstack((interior,low_inner))
    outer = np.vstack((exterior,lower))
    if trousers is not None:
        from .ruled_skirt import seat_clearance
        hem_stats["rear_ease_mm"] = seat_clearance(exterior[chain],outer,nodes,sections,trousers)
    offsets = outer-nodes
    paint = np.vstack((colours,paint_wrap(lower,appearance)))
    return nodes,unit(offsets),np.linalg.norm(offsets,axis=1),faces,paint,np.vstack((anchors,weights)),ring_count,bottom,skirt_measure,hem_stats,sections,lower[-len(chain):]
