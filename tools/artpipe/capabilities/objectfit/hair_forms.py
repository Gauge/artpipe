"""Shape and check closed hair forms from registered lock guides."""
import numpy as np
from scipy import ndimage
from scipy.interpolate import PchipInterpolator
from scipy.spatial import cKDTree
import trimesh

from capabilities.garmentextract.fit import signed_surface
from capabilities.garmentextract.marks import project
from capabilities.retexture.raster import fill
from .skin_shell import close_rim, unit


def screen_width(mesh, camera, view, rows):
    """Measure the silhouette of the actual closed strands at the chosen rows."""
    uv,depth = project(mesh.vertices,camera,view)
    left,right = int(np.floor(uv[:,0].min()))-2,int(np.ceil(uv[:,0].max()))+2
    top,bottom = min(np.floor(uv[:,1].min()),np.floor(rows.min()))-2, max(np.ceil(uv[:,1].max()),np.ceil(rows.max()))+2
    origin = np.array([left,int(top)])
    rgba = mesh.visual.vertex_colors
    ids,_,_ = fill((uv-origin)[mesh.faces],(right-left,int(bottom-top)),alpha=rgba[mesh.faces,3])
    spans = []
    for y in rows.astype(int)-int(top):
        live = np.flatnonzero(ids[y]>=0)
        spans.append(float(live[-1]-live[0]+1) if len(live)>0 else 0.)
    return np.asarray(spans)


def match_width(mesh, progress, rail, phase, camera, view, stations, picture=None):
    """Match ten widths in the registered rear view while leaving its centreline fixed."""
    visible = stations[np.isfinite(stations[:,0])]
    visible = visible[np.argsort(visible[:,1])]
    pixels = np.unique(visible[:,1],return_index=True)[1]
    visible = visible[pixels]
    lo,hi = visible[[0,-1],1]
    rows = np.linspace(lo+.06*(hi-lo),hi-.055*(hi-lo),10)
    if len(visible)<3 or hi-lo<15:
        return None
    target = np.interp(rows,visible[:,1],visible[:,2])
    center = np.interp(rows,visible[:,1],visible[:,0])
    source = "registered width marks"
    if picture is not None:
        # Grab the opaque span at the centre of the traced lock. At the tied
        # root the silhouette can still join the cap, so retain the measurement
        # in the guide when the connected alpha extends into the cap.
        y = rows.astype(int)
        for i,(row,col) in enumerate(zip(y,center.round().astype(int))):
            label,_ = ndimage.label(picture[row])
            if label[col]:
                selected = np.flatnonzero(label==label[col])
                width = len(selected)
                if .85*target[i] <= width <= 1.14*target[i]:
                    target[i] = .65*target[i]+.35*width
        source = "registered width marks with alpha refinement where separate"
    # Keep the silhouette from acquiring adjacent peaks where a nape lock
    # touches the tail in the drawing. Endpoints still follow the measured tip.
    peak = int(np.argmax(target))
    if 0 < peak < len(target)-1:
        target[:peak] = np.minimum.accumulate(target[peak::-1])[1:][::-1]
        target[peak+1:] = np.minimum.accumulate(target[peak:])[1:]
    xy,_ = project(rail,camera,view)
    order = np.argsort(xy[:,1])
    draw_rows = rows.copy()
    span = xy[order[-1],1]-xy[order[0],1]
    # Map width by proportional height when the profile is authoritative
    # for length and the rear drawing puts the end at a different height.
    if abs(span/(hi-lo)-1.)>.12:
        rows = xy[order[0],1]+(rows-lo)/(hi-lo)*span
    controls = np.interp(rows,xy[order,1],phase[order])
    order = np.argsort(controls)
    if np.unique(controls).size<4:
        return None
    lateral = np.interp(progress,phase,rail[:,0])
    base = mesh.vertices[:,0].copy()
    factor = np.ones(10)
    before = screen_width(mesh,camera,view,rows)
    for _ in range(4):
        actual = screen_width(mesh,camera,view,rows)
        ratio = np.divide(target,actual,out=np.ones_like(actual),where=actual>1.)
        factor = np.clip(factor*ratio**.81,.52,2.65)
        t = np.r_[0.,controls[order],1.]
        gain = np.r_[1.,factor[order],factor[order][-1]]
        t,indices = np.unique(t,return_index=True)
        scale = PchipInterpolator(t,gain[indices])(progress)
        mesh.vertices[:,0] = lateral + (base-lateral)*scale
        if np.max(np.abs(target-actual)) <= 1.:
            break
    actual = screen_width(mesh,camera,view,rows)
    return {"width_source":source,"rows":rows.round(1).tolist(),"drawing_rows":draw_rows.round(1).tolist(),
            "drawing_px":target.round(1).tolist(),"before_px":before.tolist(),
            "fitted_px":actual.tolist(),"median_error_px":round(float(np.median(np.abs(target-actual))),2)}


def braid_lanes(phase, steps):
    """Alternate the outside strand over the middle through a true plait."""
    turns = np.minimum(phase*steps,steps-1.e-9)
    stage = np.floor(turns).astype(int)
    progress = turns-stage
    position = np.zeros((3,len(phase),2))
    lanes = [0,1,2]
    cross = np.array([-1.,0.,1.])
    for crossing in range(steps):
        active = stage==crossing
        pair = (0,1) if crossing%2==0 else (2,1)
        outer,inner = pair
        t = progress[active]
        theta = np.pi*t*t*(3.-2.*t)
        midpoint = (cross[outer]+cross[inner])*.5
        difference = (cross[outer]-cross[inner])*.5
        for lane,strand in enumerate(lanes):
            position[strand,active,0] = cross[lane]
        a,b = lanes[outer],lanes[inner]
        position[a,active,0] = midpoint+difference*np.cos(theta)
        position[b,active,0] = midpoint-difference*np.cos(theta)
        position[a,active,1] = np.sin(theta)
        position[b,active,1] = -np.sin(theta)
        lanes[outer],lanes[inner] = b,a
    return position


def nearest_support(surfaces, points, distance):
    nearest = np.full(len(points),np.inf)
    signed = nearest.copy()
    normals = np.zeros_like(points)
    for surface in surfaces:
        low,high = surface.bounds
        mask = ((points>=low-distance)&(points<=high+distance)).all(axis=1)
        if not mask.any():
            continue
        ids = np.flatnonzero(mask)
        delta,normal = signed_surface(surface,points[ids],candidates=28)
        good = np.abs(delta) < nearest[ids]
        nearest[ids[good]] = np.abs(delta[good])
        signed[ids[good]] = delta[good]
        normals[ids[good]] = normal[good]
    return signed,normals


def grid_shell(points, normal, thickness, color):
    """A continuous, double-walled sheet with closed tapered edges."""
    index = np.arange(points.shape[0]*points.shape[1]).reshape(points.shape[:2])
    a,b,c,d = index[:-1,:-1],index[:-1,1:],index[1:,1:],index[1:,:-1]
    faces = np.vstack((np.stack((a,b,c),axis=-1).reshape(-1,3),np.stack((a,c,d),axis=-1).reshape(-1,3)))
    edges = np.vstack((faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]))
    _,inverse,count = np.unique(np.sort(edges,axis=1),axis=0,return_inverse=True,return_counts=True)
    rim = edges[count[inverse]==1]
    base = points.reshape(-1,3)
    mesh,_ = close_rim(base,normal.reshape(-1,3),faces,rim,thickness.ravel(),color.reshape(-1,4),gap=0.)
    mesh.fix_normals()
    return mesh


def outer_hits(points, normals, surfaces, reach):
    origins = points+normals*reach
    offset = np.full(len(points),np.inf)
    for surface in surfaces:
        low,high = surface.bounds
        live = np.flatnonzero(((points>=low-reach)&(points<=high+reach)).all(axis=1))
        if not len(live):
            continue
        hits,ids,faces = surface.ray.intersects_location(origins[live],-normals[live],multiple_hits=True)
        if not len(ids):
            continue
        ids = live[ids]
        distance = np.einsum("ij,ij->i",origins[ids]-hits,normals[ids])
        facing = (surface.face_normals[faces]*normals[ids]).sum(1)>.06
        use = facing&(distance<reach*2.)
        np.minimum.at(offset,ids[use],distance[use])
    return reach-offset


def front_drape(guide, rail, phase, camera, surfaces, marks, clothing=(), *, rear_marks=None):
    """Lay a measured front lock over the first contact on each drawing ray."""
    view = camera["views"]["000"]
    visible = marks[np.isfinite(marks[:,0])]
    if len(visible) < 3:
        return 0.
    # Resample the actual drawing path by its arc length, irrespective of the
    # depths inferred for the lock from the side or rear views.
    length = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(visible[:,:2],axis=0),axis=1))]
    length,index = np.unique(length,return_index=True)
    if len(length)<3:
        return 0.
    pixels = PchipInterpolator(length/length[-1],visible[index])(phase)
    yaw,tilt = np.deg2rad([view["turn"],view["tilt_down_degrees"]])
    sy,cy,st,ct = np.sin(yaw),np.cos(yaw),np.sin(tilt),np.cos(tilt)
    eye = np.array([sy*camera["distance_m"],camera["height_m"],cy*camera["distance_m"]])
    forward = -np.array([sy*ct,st,cy*ct])
    right,lift = np.array([cy,0.,-sy]),np.array([-sy*st,ct,-cy*st])
    focal = view["focal_pixels"]
    middle = view.get("middle_row",camera.get("middle_row"))
    def rays(samples):
        return unit(forward+(samples[:,0]-view["axis_column"])[:,None]*right/focal
                    +(middle-samples[:,1])[:,None]*lift/focal)

    direction = rays(pixels)
    depth = np.einsum("ij,ij->i",rail-eye,direction)
    guide["drawn_end"] = pixels[-1].copy()
    if clothing and rear_marks is None:
        # The fitted garment can have its shoulder line lower than the
        # drawing. Register the terminal contact to the available garment
        # below it, while keeping the painted sweep and width above that edge.
        reach = min(32,int(np.ceil(.046*focal/camera["distance_m"])))
        offsets = np.arange(reach+1)
        ends = pixels[-1,:2]+np.c_[np.zeros(len(offsets)),offsets]
        probes = rays(ends)
        probe_points = eye+probes*depth[-1]
        for garment in reversed(clothing):
            overlap = outer_hits(probe_points,-probes,[garment],.26)
            known = np.flatnonzero(np.isfinite(overlap))
            if len(known):
                delta = float(min(reach,known[0]+3))
                pixels[:,1] += delta*np.clip((phase-.64)/.36,0.,1.)**2
                guide["hem_offset_px"] = delta
                direction = rays(pixels)
                break
    trace = eye+direction*depth[:,None]
    direct = outer_hits(trace,-direction,surfaces,.26)
    if rear_marks is not None:
        cap = outer_hits(trace,-direction,surfaces[-1:],.26)
        close = np.isfinite(cap)&(phase<.23)
        direct[close] = cap[close]
    attached = np.isfinite(direct)
    hit = direct.copy()
    # The loose outline can be outside the neck. Sample the adjacent clothed
    # surface for depth only, keeping the traced front coordinates untouched.
    for offset in (.008,.018,.032,.052):
        missing = np.flatnonzero(~np.isfinite(hit))
        if not len(missing):
            break
        before,after = trace[missing]-offset*right,trace[missing]+offset*right
        a = outer_hits(before,-direction[missing],surfaces,.26)
        b = outer_hits(after,-direction[missing],surfaces,.26)
        hit[missing] = np.maximum(a,b)
    support = np.isfinite(hit)
    if support.sum()<4 and clothing:
        cloth_hit = outer_hits(trace,-direction,clothing,.26)
        hit = np.maximum(hit,cloth_hit)
        support = np.isfinite(hit)
    if support.sum()<4:
        return 0.
    height = np.interp(phase,phase[support],hit[support])
    height = np.maximum(ndimage.gaussian_filter1d(height,1.6,mode="nearest"),direct)
    cloth = np.full(len(rail),-np.inf)
    if clothing:
        # The outline on the cheek can fall outside the scalp silhouette.
        # Keep its inferred side depth until it reaches the actual clothing,
        # instead of wrapping the lock onto the face through a neighbouring ray.
        root = np.exp(-(phase/.17)**2)
        height = root*height+(1.-root)*np.clip(height,-.012,.014)
        cloth = outer_hits(trace,-direction,clothing,.26)
        side = outer_hits(trace+.014*np.sign(trace[:,0:1])*right,-direction,clothing,.26)
        if rear_marks is not None:
            side = np.maximum(side,outer_hits(trace-.024*np.sign(trace[:,0:1])*right,-direction,clothing,.26))
        direct_cloth = np.isfinite(cloth)&(phase>.34)
        displaced = (np.isfinite(side)&(phase>.59))|direct_cloth
        target = np.where(direct_cloth,cloth,np.where(displaced,side,-np.inf))
        push = np.maximum(0.,target-height)
        influence = ndimage.gaussian_filter1d(push,2.1,mode="nearest")
        height += np.maximum(influence,np.where(direct_cloth,push,0.))
        guide["clothing_share"] = round(float(displaced.mean()),3)
    if rear_marks is not None:
        rear_view = camera["views"]["180"]
        rear = rear_marks[np.isfinite(rear_marks[:,0]),:2]
        measure = np.column_stack([np.interp(phase,np.linspace(0.,1.,len(rear)),rear[:,i]) for i in range(2)])
        near = trace-direction*height[:,None]
        fit = project(near,camera,rear_view)[0]
        inward = (project(near+direction*.001,camera,rear_view)[0]-fit)/.001
        # Opposed cameras are weak in depth. Use the rear re-projection
        # within the depth left by the fitted neck, collar and mantle.
        # The front path stays fixed on its drawing rays.
        shift = ((measure-fit)*inward).sum(1)/((inward*inward).sum(1)+170.**2)
        shift = np.clip(ndimage.gaussian_filter1d(shift,2.),-.052,.020)
        height -= shift*np.sin(.5*np.pi*np.clip(phase/.40,0.,1.))**2
        height = np.maximum(height,cloth)
        guide["rear_support"] = {"depth_adjustment_mm":round(float(np.max(abs(shift)))*1000,2),
                                  "median_pixel_error":round(float(np.median(np.linalg.norm(
                                    project(trace-direction*height[:,None],camera,rear_view)[0]-measure,axis=1))),2)}
    # Hide the foremost root in the cap. Away from the root the view ray
    # keeps the painted lock on top of the dressed surfaces.
    clearance = .0022-.004*np.exp(-(phase/.08)**2)
    guide["rail"] = trace-direction*(height+clearance)[:,None]
    if rear_marks is not None:
        cap = surfaces[-1]
        opaque = np.asarray(cap.visual.vertex_colors)[:,3]>=165
        candidates = cap.vertices[opaque]
        distances = np.linalg.norm(candidates-guide["rail"][0],axis=1)
        near = int(np.argmin(distances))
        if distances[near]<.22*np.ptp(cap.vertices[:,1]):
            seated = candidates[near]-.0010*cap.vertex_normals[opaque][near]
            blend = np.clip(1.-phase/.22,0.,1.)
            guide["rail"] += (seated-guide["rail"][0])*blend[:,None]**2
    guide["normal"] = -direction
    tangent = unit(np.gradient(pixels[:,:2],axis=0))
    across = np.column_stack((-tangent[:,1],tangent[:,0]))
    world_side = across[:,0,None]*right-across[:,1,None]*lift
    uv = project(guide["rail"]+.001*world_side,camera,view)[0]
    scale = np.linalg.norm(uv-pixels[:,:2],axis=1)*1000.
    guide["width"] = np.clip(pixels[:,2]/(2.*np.maximum(1.,scale)),.0007,.045)
    guide["trace"] = pixels
    return round(float(attached.mean()),3)


def side_sheet(rail, radius, rim, surfaces, dark, light, grain, guide=None):
    """Drape a closed panel from the rim over the outer neck and collar."""
    phase = np.linspace(0.,1.,len(rail))
    gaps,normals = nearest_support(surfaces,rail,.105)
    known = np.isfinite(gaps)&(np.abs(gaps)<.085)
    if known.sum()<4:
        return None,{"status":"omitted","reason":"the guide misses the head and clothing"}
    center = rail.copy()
    center[known] -= gaps[known,None]*normals[known]
    for coord in range(3):
        center[:,coord] = np.interp(phase,phase[known],center[known,coord])
        normals[:,coord] = np.interp(phase,phase[known],normals[known,coord])
    center = ndimage.gaussian_filter1d(center,1.8,axis=0,mode="nearest")
    normals = unit(ndimage.gaussian_filter1d(normals,2.3,axis=0,mode="nearest"))
    tree = cKDTree(rim)
    distance,index = tree.query(center[0])
    if distance>.072:
        return None,{"status":"omitted","reason":"the guide is too far from the hairline"}
    root = rim[index]
    root_mix = np.maximum(0.,1.-phase/.33)**2
    center += root_mix[:,None]*(root-center[0])
    tangent = unit(np.gradient(center,axis=0))
    cross = unit(np.cross(tangent,normals))
    if (np.linalg.norm(cross,axis=1)<.45).any():
        return None,{"status":"omitted","reason":"the guide reverses on the support"}
    u = np.linspace(-1.,1.,19)
    shape = np.minimum(.65+1.7*phase,.24+5.6*(1.-phase)).clip(0.,1.)
    width = np.clip(radius.max(axis=1),.006,.033)*shape
    width = ndimage.gaussian_filter1d(width,1.,mode="nearest")
    field = center[:,None,:]+cross[:,None,:]*(width[:,None]*u)[...,None]
    surface_normals = np.broadcast_to(normals[:,None,:],field.shape)
    depths = outer_hits(field.reshape(-1,3),surface_normals.reshape(-1,3),surfaces,.041).reshape(field.shape[:2])
    attached = np.isfinite(depths)
    if attached.mean()<.75:
        return None,{"status":"omitted","support_share":round(float(attached.mean()),3),
                     "reason":"the sheet leaves the dressed surface"}
    correction = np.where(attached,depths,.0)
    correction = ndimage.gaussian_filter(correction,(1.22,.87))
    correction = np.maximum(correction,np.where(attached,depths,-np.inf))
    settle = np.clip(phase/.185,0.,1.)
    settle = settle*settle*(3.-2.*settle)
    field += surface_normals*(settle[:,None]*(correction+.00065))[...,None]
    # The top edge begins just inside the scalp layer instead of meeting it end-on.
    roots = rim[tree.query(field[0])[1]]
    across_root = roots-field[0]
    field += root_mix[:,None,None]*(across_root[None]-.0004*surface_normals)
    if guide is not None:
        mid = len(u)//2
        guide.update(rail=field[:,mid].copy(), normal=surface_normals[:,mid].copy(), width=width)
    extent = (.60+.40*(1.-u*u))[None,:]
    thickness = .00017+.00185*extent*shape[:,None]*np.clip(.20+phase[:,None]*8.,0.,1.)
    swatch = ndimage.map_coordinates(grain,np.broadcast_arrays(
        phase[:,None]*(grain.shape[0]-1),(.5+.5*u[None,:])*(grain.shape[1]-1)),order=1,mode="mirror")
    shade = np.clip(.30+.51*swatch+.12*np.sin(27*u[None,:]+phase[:,None]*1.5),0.,1.)
    rgb = dark+shade[...,None]*(light-dark)
    fade = np.clip((1.-np.abs(u)[None,:])/.17,0.,1.)*np.clip((1.008-phase[:,None])/.065,.28,1.)
    colors = np.dstack((rgb,255*fade)).round().clip(0,255).astype(np.uint8)
    mesh = grid_shell(field,surface_normals,thickness,colors)
    progress = np.tile(np.repeat(phase,len(u)),2)
    return (mesh,progress),{"status":"seated","support_share":round(float(attached.mean()),3),
                            "root_reach_mm":round(float(distance*1000),2)}


def ray_back(points, surfaces):
    depth = np.full(len(points),np.inf)
    for surface in surfaces:
        origins = points.copy()
        origins[:,2] = surface.bounds[0,2]-.04
        hit,ids,_ = surface.ray.intersects_location(origins,np.broadcast_to([0.,0.,1.],origins.shape),multiple_hits=True)
        if len(ids):
            np.minimum.at(depth,ids,hit[:,2])
    return depth


def rear_profile_depth(xyz, camera, profiles):
    """Read the observed rear edge on the two profile views at panel height."""
    if not profiles or camera is None:
        return xyz[:,2].copy()
    depths = []
    for angle,mask in profiles.items():
        view = camera["views"][angle]
        side = np.sign(np.sin(np.deg2rad(view["turn"])))
        rows,columns = np.where(mask)
        back = (columns-view["axis_column"])*side>4.
        rows,columns = rows[back],columns[back]*side
        if len(rows)<20:
            continue
        ys,index = np.unique(rows,return_inverse=True)
        edge = np.full(len(ys),-np.inf)
        np.maximum.at(edge,index,columns)
        edge = ndimage.gaussian_filter1d(edge,2.,mode="nearest")*side
        points = xyz.copy()
        uv,_ = project(points,camera,view)
        live = (uv[:,1]>=ys[0])&(uv[:,1]<=ys[-1])
        for _ in range(3):
            uv,_ = project(points,camera,view)
            toward,_ = project(points+[0.,0.,.005],camera,view)
            delta = (toward[:,0]-uv[:,0])/.005
            target = np.interp(uv[:,1],ys,edge)
            points[:,2] += np.clip((target-uv[:,0])/delta,-.095,.095)*live
        rows = np.flatnonzero(live)
        if not len(rows):
            continue
        progress = np.arange(len(xyz))
        extra = np.interp(progress,rows,np.maximum(0.,xyz[live,2]-points[live,2]))
        fade = np.clip(1.-np.maximum(0.,progress-rows[-1])/13.,0.,1.)
        depths.append(xyz[:,2]-extra*fade)
    return np.median(depths,axis=0) if depths else xyz[:,2].copy()


def curtain(guides, cap, surfaces, dark, light, grain, camera=None, profiles=None):
    """Cover the full width of the rear guides with one closed cloth-like hair panel."""
    prepared = []
    for rail,radius in guides:
        order = np.argsort(rail[:,1])
        y,index = np.unique(rail[order,1],return_index=True)
        prepared.append((y,rail[order[index]],radius[order[index]]))
    top = max(r[0][-1] for r in prepared)
    bottom = min(r[0][0] for r in prepared)
    if top-bottom<.07:
        raise ValueError("A rear curtain needs guides from the scalp to its hanging tips")
    s = np.linspace(0.,1.,70)
    levels = np.linspace(top,bottom,len(s))
    edges = []
    for y,rail,radius in prepared:
        centers = np.interp(levels,y,rail[:,0])
        widths = np.interp(levels,y,radius[:,0])
        live = (levels > y[0]-.003)&(levels <= y[-1]+.003)
        edges.append((np.where(live,centers-widths,np.inf),np.where(live,centers+widths,-np.inf)))
    left,right = np.min([a for a,_ in edges],axis=0),np.max([b for _,b in edges],axis=0)
    supported = np.isfinite(left)&np.isfinite(right)
    if supported.sum()<2:
        raise ValueError("The rear curtain needs width at two or more heights")
    left,right = np.interp(s,s[supported],left[supported]),np.interp(s,s[supported],right[supported])
    left,right = ndimage.gaussian_filter1d(left,2.),ndimage.gaussian_filter1d(right,2.)
    u = np.linspace(-1.,1.,45)
    tips = sorted((rail[0,0],rail[0,1]) for _,rail,_ in prepared)
    # Carry the width of each side lock into its own pointed tip. The lower
    # edge rises between adjacent ends, while the upper panel stays continuous.
    tip_x,tip_y = np.asarray(tips).T
    margin = max(.004,.045*np.ptp(tip_x))
    hem_left,hem_right = tip_x[0]-margin,tip_x[-1]+margin
    hem = np.clip((s-.67)/.33,0.,1.)**2
    left = left*(1.-hem)+hem*hem_left
    right = right*(1.-hem)+hem*hem_right
    x = (left+right)[:,None]*.5 + (right-left)[:,None]*.5*u
    turns = [(hem_left,tip_y[0]+.028),(hem_right,tip_y[-1]+.028),*tips]
    turns.extend(((tip_x[i]+tip_x[i+1])*.5,max(tip_y[i],tip_y[i+1])+.022)
                 for i in range(len(tips)-1))
    cx,cy = np.asarray(sorted(turns)).T
    keep = np.unique(cx,return_index=True)[1]
    profile = PchipInterpolator(cx[keep],cy[keep])(x[-1])
    y = levels[:,None]+(s[:,None]**5)*(profile-bottom)[None,:]
    xyz = np.dstack((x,y,np.zeros_like(x)))
    back = ray_back(xyz.reshape(-1,3),[*surfaces,cap]).reshape(x.shape)
    depth = back.copy()
    for col in range(len(u)):
        valid = np.isfinite(depth[:,col])
        if not valid.any():
            depth[:,col] = np.nan
        else:
            depth[:,col] = np.interp(s,s[valid],depth[valid,col])
    for row in range(len(s)):
        valid = np.isfinite(depth[row])
        if not valid.any():
            raise ValueError("The rear guides miss the back of the fitted base")
        depth[row] = np.interp(u,u[valid],depth[row,valid])
    # Let the drape bridge the hollow at the neck. A row-by-row copy of the
    # body makes transverse shelf marks where the cap or shoulders end.
    bridge = ndimage.minimum_filter1d(depth,9,axis=0,mode="nearest")
    depth = np.minimum(ndimage.gaussian_filter(bridge,(3.8,1.8)), back)
    roots = trimesh.proximity.ProximityQuery(cap)
    xyz[0,:,2] = depth[0]
    start,_,_ = roots.on_surface(xyz[0])
    root_mix = np.maximum(0.,1.-s/.11)**2
    xyz[:,:,0] += root_mix[:,None]*(start[:,0]-xyz[0,:,0])
    xyz[:,:,1] += root_mix[:,None]*(start[:,1]-xyz[0,:,1])
    xyz[:,:,2] = depth-.0022+root_mix[:,None]*(start[:,2]-depth[0]+.0022)
    side = unit(np.gradient(xyz,axis=1))
    along = unit(np.gradient(xyz,axis=0))
    norm = unit(np.cross(along,side))
    norm *= np.where(norm[:,:,2]>0,-1.,1.)[:,:,None]
    fullness = (1.-np.abs(u[None,:])**5)*np.clip((1.-s[:,None])/.08,.10,1.)
    thickness = .00025 + .0036*fullness*(.83+.17*np.cos(11*u))[None,:]
    center = xyz[:,len(u)//2]
    measured = rear_profile_depth(center,camera,profiles)
    reach = np.clip(center[:,2]-measured,0.,.13)
    reach = ndimage.gaussian_filter1d(reach,4.,mode="nearest")
    rise = np.clip((s-.025)/.24,0.,1.)
    thickness += (reach*rise)[:,None]*fullness*np.exp(-1.6*u[None,:]**2)
    flow = .5+.5*u[None,:]+.012*np.sin(8*u[None,:]+5*s[:,None])*s[:,None]
    coords = np.broadcast_arrays(s[:,None]*(grain.shape[0]-1),flow*(grain.shape[1]-1))
    shade = ndimage.map_coordinates(grain,coords,order=1,mode="mirror")
    paint = ndimage.gaussian_filter1d(np.random.default_rng(3189).random(len(u)),.56)
    rgb = dark+(.15+.55*shade+.21*paint)[...,None]*(light-dark)
    colors = np.dstack((rgb,np.full(shade.shape,255))).round().clip(0,255).astype(np.uint8)
    shell_normals = np.broadcast_to([0.,0.,-1.],xyz.shape) if profiles else norm
    mesh = grid_shell(xyz,shell_normals,thickness,colors)
    return mesh,np.tile(np.repeat(s,len(u)),2),round(float(reach.max()*1000.),2)
