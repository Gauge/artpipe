"""Build a shoulder band between its four drawn edges on the final underlayer."""
import numpy as np
import trimesh
from scipy.ndimage import binary_erosion, distance_transform_edt, gaussian_filter1d, map_coordinates

from capabilities.garmentextract.marks import project
from garment_cut import _boundary
from ..skin_shell import close_rim, unit, verify_shell
from .stiff_collar import closest_support, inherited_skin_anchors
from .garment_shell import opening_loops


def cast_sections(support, neck, azimuth, height):
    """Read the outward point of the underlayer in each radial section."""
    vectors = np.stack((np.sin(azimuth),np.zeros_like(azimuth),np.cos(azimuth)),axis=-1)
    rays = np.broadcast_to(vectors[:,None,:],(*height.shape,3)).reshape(-1,3)
    origins = neck+rays*.8
    origins[:,1] = height.ravel()
    found = np.full_like(origins,np.nan)
    direction = np.full_like(origins,np.nan)
    for start in range(0,len(origins),160):
        sl = slice(start,start+160)
        hit,index,face = support.ray.intersects_location(origins[sl],-rays[sl],multiple_hits=False)
        # A ray through a bare neckline can hit the opposite shoulder.
        # It cannot provide support in this azimuth.
        positive = np.einsum("ij,ij->i",hit-neck,rays[start+index])>.004
        found[start+index[positive]] = hit[positive]
        direction[start+index[positive]] = support.face_normals[face[positive]]
    return found.reshape(*height.shape,3),direction.reshape(*height.shape,3)


def section_surface(support, neck, angles, heights):
    """Read a regular sectional envelope directly from the fitted tunic."""
    pitch, resolution = .003, 360
    low = neck[1]-.36
    count = int(np.ceil(.48/pitch))
    coordinates = np.vstack((support.vertices,support.triangles_center))
    offsets = coordinates[:,[0,2]]-neck[[0,2]]
    radius = np.linalg.norm(offsets,axis=1)
    yaw = np.arctan2(offsets[:,0],offsets[:,1])%(2*np.pi)
    columns = np.floor(yaw*resolution/(2*np.pi)).astype(int) % resolution
    rows = np.floor((coordinates[:,1]-low)/pitch).astype(int)
    allowed = (rows>=0)&(rows<count)&(radius>.009)
    depth = np.full((resolution,count),-np.inf)
    np.maximum.at(depth,(columns[allowed],rows[allowed]),radius[allowed])
    if not np.isfinite(depth).any():
        raise ValueError("The support has no shoulder surface")
    depth = np.tile(depth,(3,1))
    distance,nearest = distance_transform_edt(~np.isfinite(depth),sampling=(.003,pitch),return_indices=True)
    field = gaussian_filter1d(gaussian_filter1d(depth[tuple(nearest)],1.35,axis=0),1.1,axis=1)
    x = np.broadcast_to(angles[:,None]*resolution/(2*np.pi)+resolution-.50,heights.shape)
    y = (heights-low)/pitch-.50
    extent = map_coordinates(field,[x,y],order=1,mode="nearest")
    populated = map_coordinates(distance,[x,y],order=1,mode="nearest")<.020
    return np.stack((neck[0]+extent*np.sin(angles[:,None]),heights,
                     neck[2]+extent*np.cos(angles[:,None])),axis=-1),populated


def shoulder_corners(mask, axis, middle=False):
    """Locate the lower outline tips and optionally the nape hem in the drawing."""
    row,col = np.nonzero(mask&~binary_erosion(mask))
    rim = np.c_[col,row]
    span = max(3.,.025*np.ptp(col))
    groups = [rim[(col-axis)*side>span] for side in (-1,1)]
    if middle:
        groups.append(rim[abs(col-axis)<span])
    return [np.median(group[group[:,1]>=group[:,1].max()-2],axis=0)
            for group in groups if len(group)]


def pin_corners(sweep, curve, angles, heights, populated, samples, camera, masks):
    anchors = []
    for angle in ("000","180","090","270"):
        view = camera["views"][angle]
        oblique = angle in ("090","270")
        axis = np.median(np.nonzero(masks[angle])[1]) if oblique else view["axis_column"]
        target = shoulder_corners(masks[angle],axis,middle=angle=="180")
        turn = np.deg2rad(view["turn"])
        same_side = (np.cos(angles-turn)>.06)[:,None]&populated
        ring,level = np.nonzero(same_side)
        if not len(ring):
            continue
        projected,depth = project(samples[same_side],camera,view)
        for corner in target:
            nearest = np.argmin(np.linalg.norm(projected-corner,axis=1))
            station = angles[ring[nearest]]
            if sweep[0]<=station<=sweep[-1]:
                district = np.argmin(abs(sweep-station))
                offset = (corner[1]-projected[nearest,1])/(view["focal_pixels"]*depth[nearest])
                height = heights[level[nearest]]-np.clip(offset,-.023,.023)
                anchors.append((district,height,.88 if oblique else 1.))
    if not anchors:
        return curve
    stations,heights,authority = np.asarray(anchors).T
    index = stations.astype(int)
    strength = np.exp(-.5*((sweep[:,None]-sweep[index][None,:])/.095)**2)*authority
    delta = heights-curve[index]
    return curve+(strength@delta)/np.maximum(1.,strength.sum(axis=1))


def read_outer_curve(support, neck, camera, masks, profile_neck_shift_px, columns):
    """Trace the bottom edge once per drawing; interpolate corners over the shoulders."""
    angles = np.linspace(.022,2*np.pi-.022,columns+60)
    y = neck[1]+np.linspace(-.32,.055,126)
    shape = np.broadcast_to(y,(len(angles),len(y)))
    sections,populated = section_surface(support,neck,angles,shape)
    vectors = np.c_[np.sin(angles),np.zeros(len(angles)),np.cos(angles)]
    samples = sections+.010*vectors[:,None,:]
    parts = np.full((len(angles),4),np.nan)
    trust = np.zeros_like(parts)
    for i,angle in enumerate(("000","090","180","270")):
        view = camera["views"][angle]
        turn = np.deg2rad(view["turn"])
        xy,_ = project(samples.reshape(-1,3),camera,view)
        row = xy[:,1].reshape(shape.shape)-.5
        if angle in ("090","270"):
            rise = np.clip((shape-neck[1]+.065)/.055,0.,1.)
            row -= profile_neck_shift_px*rise**2*(3.-2.*rise)
        mask = masks[angle]
        silhouette = gaussian_filter1d(gaussian_filter1d(
            distance_transform_edt(mask)-distance_transform_edt(~mask),.85,axis=0),.85,axis=1)
        signed = map_coordinates(silhouette,[row,xy[:,0].reshape(shape.shape)-.5],
                                 order=1,mode="constant",cval=-45.)
        facing = np.cos(angles-turn)
        trust[:,i] = np.maximum(0.,facing)**6
        for station in np.flatnonzero(facing>.12):
            inside = np.flatnonzero((signed[station]>=0.)&populated[station])
            if len(inside)<4:
                continue
            first = inside[0]
            height = y[first]
            if first and populated[station,first-1]:
                before,after = signed[station,first-1:first+1]
                blend = np.clip(-before/max(.001,after-before),0.,1.)
                height = y[first-1]+(height-y[first-1])*blend
            parts[station,i] = height
    weighted = np.where(np.isfinite(parts),trust,0.)
    measured = weighted.sum(axis=1)>.015
    found = np.flatnonzero(measured)
    if len(found)<columns//2:
        raise ValueError("The four drawings do not bound an outer shoulder edge")
    # Keep the front slot. Internal blanks are interpolated along this
    # single continuous curve, never rasterized as holes in the band.
    chosen = np.arange(found[0],found[-1]+1)
    envelope = np.nansum(parts*weighted,axis=1)/np.maximum(.001,weighted.sum(axis=1))
    curve = gaussian_filter1d(np.interp(chosen,found,envelope[found]),1.65,mode="nearest")
    sweep = np.linspace(angles[chosen[0]],angles[chosen[-1]],columns)
    curve = np.interp(sweep,angles[chosen],curve)
    return sweep,pin_corners(sweep,curve,angles,y,populated,samples,camera,masks)


def regular_faces(rows, columns):
    ids = np.arange(rows*columns).reshape(columns,rows)
    a,b,c,d = ids[:-1,:-1],ids[:-1,1:],ids[1:,:-1],ids[1:,1:]
    return np.stack((np.stack((a,b,c),axis=-1),np.stack((b,d,c),axis=-1)),axis=2).reshape(-1,3)


def chart_uv(faces, count, columns, rows, rim):
    """Give the exterior and lining regular strip charts and the rim its own chart."""
    station,t = np.meshgrid(np.linspace(.015,.985,columns),np.linspace(.025,.465,rows),indexing="ij")
    front = np.c_[station.ravel(),t.ravel()]
    back = front+[0.,.51]
    charts = np.vstack((front,back))[faces[:2*count]]
    loop, = opening_loops(rim)
    arc = {int(a):i for i,a in enumerate(loop)}
    n = len(rim)
    phase = np.array([arc[int(a)] for a in rim[:,0]])
    lo = .015+.970*phase/n
    hi = lo+.970/n
    bottom,mid,top = .478,.495,.512
    side = np.stack((np.array([hi,lo,lo]).T,np.array([lo,hi,hi]).T,
                     np.array([hi,lo,lo]).T,np.array([lo,hi,hi]).T))
    row = np.array([[top,top,mid],[mid,mid,top],[mid,mid,bottom],[bottom,bottom,mid]])
    rim_uv = np.stack((side,np.broadcast_to(row[:,None],side.shape)),axis=-1).reshape(-1,3,2)
    return np.concatenate((charts,rim_uv))


def settle_corner_tips(points, normals, sweep, rows, thickness, camera, masks):
    """Bring the outer corner tips onto their marks with a local edge ease."""
    rings = points.reshape(len(sweep),rows,3)
    edge = rings[:,0]+thickness*normals.reshape(len(sweep),rows,3)[:,0]
    along_band = np.linalg.norm(rings-rings[:,0,None],axis=2)
    fade = np.clip(1.-along_band/.035,0.,1.)**2
    shifts = np.zeros_like(edge)
    weight = np.zeros(len(edge))
    for angle in ("000","180","090","270"):
        view = camera["views"][angle]
        yaw = np.deg2rad(view["turn"])
        side = angle in ("090","270")
        axis = np.median(np.nonzero(masks[angle])[1]) if side else view["axis_column"]
        tips = shoulder_corners(masks[angle],axis,middle=angle=="180")
        xy,depth = project(edge,camera,view)
        candidates = np.flatnonzero(np.cos(sweep-yaw)>.05)
        right = np.array([np.cos(yaw),0.,-np.sin(yaw)])
        for tip in tips:
            errors = np.linalg.norm(xy[candidates]-tip,axis=1)
            corner = candidates[errors.argmin()]
            difference = tip-xy[corner]
            distance = np.linalg.norm(difference)
            if distance<=7.:
                continue
            correction = (right*difference[0]-np.array([0.,difference[1],0.]))
            correction *= (1.-7./distance)/(view["focal_pixels"]*depth[corner])
            reach = np.exp(-.5*((sweep-sweep[corner])/.075)**2)
            shifts += reach[:,None]*correction[None,:]
            weight += reach
    shift = shifts/np.maximum(1.,weight[:,None])
    limit = np.minimum(1.,.009/np.maximum(.001,np.linalg.norm(shift,axis=1)))
    return points+(shift[:,None,:]*limit[:,None,None]*fade[:,:,None]).reshape(-1,3)


def shoulder_chords(mask):
    """Read each lateral edge from the shoulder point to the lower corner."""
    import cv2 as cv

    contours,_ = cv.findContours(mask.astype(np.uint8),cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
    if not contours:
        return {}
    foreground = np.column_stack(np.nonzero(mask)[::-1])
    width = np.ptp(foreground[:,0])
    result = {}
    for side in (-1,1):
        contour = max(contours,key=lambda obj:np.max(side*obj[:,0,0]))
        outline = cv.approxPolyDP(contour,max(1.,.009*width),True).reshape(-1,2)
        extreme = int(np.argmax(side*outline[:,0]))
        neighbours = outline[[(extreme-1)%len(outline),(extreme+1)%len(outline)]]
        corner = neighbours[np.argmax(neighbours[:,1])]
        point = outline[extreme]
        # A small round collar or a ragged mask cannot supply a plate edge.
        if corner[1]-point[1] >= .12*width and side*(point[0]-corner[0])>.025*width:
            result[side] = np.asarray((point,corner),dtype=float)+.5
    return result


def straighten_shoulder(lining, normals, sweep, phase, thickness, camera, masks):
    """Place the rigid outer third on the straight front and rear edge lines."""
    alignment = {angle:shoulder_chords(masks[angle]) for angle in ("000","180")}
    if any(len(edges)!=2 for edges in alignment.values()):
        return lining,{}
    rows = len(phase)
    shell = lining.reshape(len(sweep),rows,3)
    rim = shell[:,0]+thickness*normals.reshape(len(sweep),rows,3)[:,0]
    correction = np.zeros_like(rim)
    strength = np.zeros(len(sweep))
    for angle,edges in alignment.items():
        view = camera["views"][angle]
        yaw = np.deg2rad(view["turn"])
        screen,depth = project(rim,camera,view)
        scale = view["focal_pixels"]*depth
        view_right = np.array([np.cos(yaw),0.,-np.sin(yaw)])
        facing = np.maximum(0.,.5+.5*np.cos(sweep-yaw))**3
        for side,chord in edges.items():
            line = chord[1]-chord[0]
            station = np.clip((screen[:,1]-chord[0,1])/line[1],0.,1.)
            target = chord[0]+station[:,None]*line
            delta = (target-screen)/scale[:,None]
            delta[:,1] = np.minimum(0.,delta[:,1])
            same_side = ((screen[:,0]-view["axis_column"])*side)>0.
            authority = facing*same_side
            correction += (delta[:,0,None]*view_right-delta[:,1,None]*[0.,1.,0.])*authority[:,None]
            strength += authority
    correction /= np.maximum(1e-6,strength[:,None])
    shoulder = np.clip((abs(np.sin(sweep))-.60)/.30,0.,1.)
    shoulder = shoulder**2*(3.-2.*shoulder)
    rim_shift = gaussian_filter1d(correction*shoulder[:,None],1.8,axis=0)
    taper = np.clip(1.-3.*phase,0.,1.)
    shell = shell+rim_shift[:,None,:]*(taper**2*(3.-2.*taper))[None,:,None]
    # Smooth across the shoulder arc, leaving the neckline and the front
    # tips on their authored curves.
    ease = np.clip(1.-2.*phase,0.,1.)[None,:,None]*shoulder[:,None,None]
    shell += ease*(gaussian_filter1d(shell,2.6,axis=0)-shell)
    # Bridge the sleeve in straight sections from the inner bearing
    # surface. The outer third must not reproduce the sleeve's roundness.
    inner_row = np.searchsorted(phase,1./3.)
    outer_fraction = phase[:inner_row]/phase[inner_row]
    ruled = (1.-outer_fraction[None,:,None])*shell[:,0,None]+outer_fraction[None,:,None]*shell[:,inner_row,None]
    shell[:,:inner_row] += shoulder[:,None,None]*(ruled-shell[:,:inner_row])
    metrics = {angle:{str(side):edge.tolist() for side,edge in edges.items()}
               for angle,edges in alignment.items()}
    return shell.reshape(-1,3),metrics


def mantle_band_surface(support, skin_anchors, neck, camera, masks, thickness=.005,
                        profile_neck_shift_px=0., columns=160, rows=24):
    """Span one hole-free collar between the neck ring and the measured edge."""
    if not {"000","090","180","270"}<=masks.keys():
        raise ValueError("A shoulder band needs four registered edge drawings")
    sweep,bottom = read_outer_curve(support,neck,camera,masks,profile_neck_shift_px,columns)
    loops = opening_loops(_boundary(support.faces))
    if not loops:
        raise ValueError("The fitted tunic needs a neck opening")
    rim = support.vertices[max(loops,key=lambda loop:float(support.vertices[loop,1].mean()))]
    relative = rim[:,[0,2]]-neck[[0,2]]
    yaw = np.arctan2(relative[:,0],relative[:,1])%(2*np.pi)
    crown = np.interp(sweep,yaw,rim[:,1],period=2*np.pi)
    crown = gaussian_filter1d(crown,1.5,mode="nearest")
    # Seat the rear collar against the real neck opening, even when
    # the camera shows an upper line above the available tunic surface.
    neck_radius = np.interp(sweep,yaw,np.linalg.norm(relative,axis=1),period=2*np.pi)
    ring = np.c_[neck[0]+neck_radius*np.sin(sweep),crown,neck[2]+neck_radius*np.cos(sweep)]
    view = camera["views"]["180"]
    screen,depth = project(ring,camera,view)
    rear = masks["180"]
    x = np.rint(screen[:,0]).astype(int).clip(0,rear.shape[1]-1)
    columns_seen = rear[:,x]
    rear_weight = np.clip((-np.cos(sweep)-.55)/.35,0.,1.)*columns_seen.any(axis=0)
    lift = np.clip((screen[:,1]-columns_seen.argmax(axis=0))/(view["focal_pixels"]*depth),0.,.008)
    crown += gaussian_filter1d(rear_weight*lift,1.5)
    crown = np.maximum(crown,bottom+.010)
    phase = np.linspace(0.,1.,rows)
    height = bottom[:,None]+(crown-bottom)[:,None]*phase
    section,_ = section_surface(support,neck,sweep,height)
    section[:,-1,0] = neck[0]+neck_radius*np.sin(sweep)
    section[:,-1,2] = neck[2]+neck_radius*np.cos(sweep)
    points = section.reshape(-1,3)
    contact,_,facet = closest_support(support,points)
    normals = support.face_normals[facet].reshape(columns,rows,3)
    normals = unit(gaussian_filter1d(gaussian_filter1d(normals,1.,axis=0),.8,axis=1)).reshape(-1,3)
    subtended = np.repeat(np.c_[np.sin(sweep),np.zeros(columns),np.cos(sweep)],rows,axis=0)
    side = np.repeat(abs(np.sin(sweep)),rows)
    outer_edge = np.tile((1.-phase)**3,columns)
    gap = .006+.003*side*outer_edge
    # Retain the low-frequency section where it meets the tunic. The nearest
    # support corrects the distance but never picks a second path for the edge.
    signed = np.einsum("ij,ij->i",points-contact,normals)
    lining = points+normals*(gap-signed)[:,None]
    faces = regular_faces(rows,columns)
    test = trimesh.Trimesh(lining,faces,process=False)
    if np.einsum("ij,ij->i",test.face_normals,normals[faces].mean(axis=1)).mean()<0.:
        faces = faces[:,::-1]
    for _ in range(8):
        nearest,_,facet = closest_support(support,lining)
        outward = support.face_normals[facet]
        separation = np.einsum("ij,ij->i",lining-nearest,outward)
        deficit = np.clip(.005-separation,0.,.004)
        if deficit.max()<.0001:
            break
        push = (deficit[:,None]*outward).reshape(columns,rows,3)
        lining += (push+.20*gaussian_filter1d(push,.8,axis=0)).reshape(-1,3)
    for _ in range(6):
        centres = lining[faces].mean(axis=1)
        nearest,_,facet = closest_support(support,centres)
        outward = support.face_normals[facet]
        signed = np.einsum("ij,ij->i",centres-nearest,outward)
        deficit = np.clip(.0045-signed,0.,.0035)
        if deficit.max()<.0002:
            break
        stiffness = np.zeros(len(lining))
        np.maximum.at(stiffness,faces.ravel(),np.repeat(deficit,3))
        push = stiffness.reshape(columns,rows)
        push = np.maximum(.85*push,gaussian_filter1d(push,.6,axis=1))
        lining += push.reshape(-1,1)*normals
    lining,chords = straighten_shoulder(lining,normals,sweep,phase,thickness,camera,masks)
    if not chords:
        for _ in range(2):
            lining = settle_corner_tips(lining,normals,sweep,rows,thickness,camera,masks)
    cut = _boundary(faces)
    if chords:
        # Keep the original lining clearance after matching the drawn
        # width. In air over the sleeve this step does not lower the wing.
        gathered = np.vstack((np.repeat(np.arange(len(lining))[:,None],3,axis=1),
                              faces,np.c_[cut,cut[:,1]]))
        for _ in range(10):
            points = lining[gathered].mean(axis=1)
            sample,_,facet = closest_support(support,points)
            outward = support.face_normals[facet]
            gap_error = .0046-np.einsum("ij,ij->i",points-sample,outward)
            bad = gap_error>.00015
            if not bad.any():
                break
            push = np.clip(gap_error[bad],0.,.012)[:,None]*outward[bad]
            ids = gathered[bad].ravel()
            shifts = np.zeros_like(lining)
            np.add.at(shifts,ids,np.repeat(push,3,axis=0))
            lining += shifts/np.maximum(1,np.bincount(ids,minlength=len(lining)))[:,None]
        regular = trimesh.Trimesh(lining,faces,process=False)
        local_normals = regular.vertex_normals.reshape(columns,rows,3)
        normals = unit(gaussian_filter1d(local_normals,1.,axis=0)).reshape(-1,3)
    shell,_ = close_rim(lining,normals,faces,cut,np.full(len(lining),thickness),
                        np.tile([120,116,113,255],(len(lining),1)),gap=0.,
                        rolled=np.ones(len(lining)),rim_radius=.0008)
    verify_shell(shell)
    shell.metadata.update(mantle_outer=np.arange(len(faces)),mantle_lining=lining,
                          mantle_rim_edges=cut)
    directions = subtended[:,[0,2]]
    shell.metadata["band_direction"] = np.vstack((directions,directions,directions[cut[:,0]]))
    centre = np.vstack((lining,lining[faces].mean(axis=1),lining[cut].mean(axis=1)))
    nearest,_,facet = closest_support(support,centre)
    gaps = np.einsum("ij,ij->i",centre-nearest,support.face_normals[facet])
    anchors = inherited_skin_anchors(shell,support,skin_anchors)
    options = {"shape_source":"continuous_shoulder_edges","columns":columns,"rows":rows,
               "single_boundary":len(opening_loops(cut))==1,"shoulder_chords_px":chords,
               "inner_gap_min_mm":round(1000*float(gaps[:len(lining)].min()),2),
               "lining_sample_gap_min_mm":round(1000*float(gaps.min()),2),
               "lining_samples_below_4mm":int((gaps<.004).sum()),
               "clearance_pass":bool((gaps>=.004).all())}
    return shell,anchors,chart_uv(shell.faces,len(faces),columns,rows,cut),options


def band_outline(mesh, support, body, camera, masks, profile_neck_shift_px=0.):
    """Compare the worn band to the drawing, with the tunic and body occluding it."""
    from capabilities.retexture.raster import fill
    from .wrap_parts import outline_error, skin_clearance_depth

    def surface_depth(geometry, view):
        pix,depth = project(geometry.vertices,camera,view)
        faces = geometry.faces
        return fill(pix[faces],camera["image_size"],-depth[faces])[3]

    report = {}
    for angle in ("000","090","180","270"):
        view = camera["views"][angle]
        layer = surface_depth(mesh,view)
        hidden_by = np.minimum(surface_depth(support,view),surface_depth(body,view))
        visible = np.isfinite(layer)&(layer<hidden_by)
        mark = masks[angle]
        floor = skin_clearance_depth(body,camera,view)
        outline = outline_error(visible,mark,np.ones_like(visible),None,floor,view["focal_pixels"])
        authored = mark&~binary_erosion(mark)
        seen = visible&~binary_erosion(visible)
        if angle in ("090","270") and profile_neck_shift_px and authored.any():
            highest = np.nonzero(authored)[0].min()+abs(profile_neck_shift_px)
            comparison = np.arange(len(mark))[:,None]>=highest
            authored &= comparison
            seen &= comparison
        tolerance = 6.
        if authored.any() and seen.any():
            drawn_gap = float(distance_transform_edt(~seen)[authored].max())
            model_gap = float(distance_transform_edt(~authored)[seen].max())
            measure = {"maximum_drawn_edge_miss_px":round(drawn_gap,2),
                       "maximum_extra_edge_px":round(model_gap,2),
                       "edge_limit_px":tolerance,"passes":max(drawn_gap,model_gap)<=tolerance}
        else:
            measure = {"maximum_drawn_edge_miss_px":None,"maximum_extra_edge_px":None,
                       "edge_limit_px":tolerance,"passes":False}
        report[angle] = {**outline,**measure}
    return report
