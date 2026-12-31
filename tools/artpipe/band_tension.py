"""Tension a strip over its bearing surface without copying the support's creases."""
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.spatial import cKDTree

from band_surface import unit, project


def across(tangents, normals, distance, width):
    """Parallel transport with at most five degrees of axial twist per width."""
    raw = unit(np.cross(tangents,normals))
    reference = [raw[0]]
    for a,b in zip(tangents,tangents[1:]):
        u = reference[-1]
        reference.append(unit(u-(a+b)*np.dot(u,b)/max(1.e-8,1+np.dot(a,b))))
    ref = np.asarray(reference)
    perpendicular = np.cross(tangents,ref)
    offset = np.unwrap(np.arctan2((raw*perpendicular).sum(1),(raw*ref).sum(1)))
    bound = np.deg2rad(4.8)*distance/width

    def lower(x):
        ahead = np.minimum.accumulate((x+bound)[::-1])[::-1]-bound
        return np.minimum(ahead,np.minimum.accumulate(x-bound)+bound)

    # Midpoint between Lipschitz upper and lower envelopes obeys both bounds.
    angle = (lower(offset)-lower(-offset))*.5
    return np.cos(angle[:,None])*ref+np.sin(angle[:,None])*perpendicular


def taut(surface, path, width, previous=None):
    length = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(path,axis=0),axis=1))]
    d = np.linspace(0,length[-1],len(path))
    raw = np.column_stack([np.interp(d,length,v) for v in path.T])
    step = d[1]
    # A Gaussian spanning approximately four widths suppresses short folds.
    sigma = width/step
    center = gaussian_filter1d(raw,sigma,axis=0,mode="nearest")
    for end in (1,-1):
        local = center[::end]
        local += (raw[::end][0]-local[0])*np.clip(1-d/(2*width),0,1)[:,None]**2
    tangent = unit(np.gradient(center,axis=0))
    # The lining has the opposite normals. Estimate a plane across the two
    # walls, and orient it away from the interior of the supporting loop.
    cloud = surface.mesh.vertices[surface.tree.query(raw,k=min(80,len(surface.mesh.vertices)))[1]]
    cloud = cloud-cloud.mean(1,keepdims=True)
    normals = np.linalg.eigh(cloud.transpose(0,2,1)@cloud)[1][:,:,0]
    origin = surface.mesh.bounds.mean(axis=0)
    direction = raw-origin
    direction[:,1] = np.maximum(0.,raw[:,1]-surface.mesh.bounds[1,1]+2*width)
    normals[(direction*normals).sum(1)<0] *= -1
    normals = unit(gaussian_filter1d(normals,sigma,axis=0,mode="nearest"))
    axis = across(tangent,normals,d,width)
    normal = unit(np.cross(axis,tangent))
    lift = np.zeros(len(d))
    # Top of the local cloud under each cross section. Discard the opposite wall.
    for i,ids in enumerate(surface.tree.query_ball_point(center,1.3*width)):
        pts = surface.mesh.vertices[ids]-center[i]
        kept = (abs(pts@axis[i])<width/2)&(abs(pts@tangent[i])<step)
        if kept.any():
            height = pts[kept]@normal[i]
            middle = np.abs(pts[kept]@axis[i])<.12*width
            lift[i] = min(height.max(),height[middle].max()+.001) if middle.any() else np.median(height)
    peak = maximum_filter1d(lift,max(1,round(sigma*.65)))
    center += gaussian_filter1d(peak,sigma*.45)[:,None]*normal
    center = seat(surface,center,normal,width,previous)
    axis,normal = frames(center,normal,width)
    return center,axis,normal


def frames(points,normals,width):
    d = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))]
    tangent = unit(np.gradient(points,axis=0))
    axis = across(tangent,normals,d,width)
    return axis,unit(np.cross(axis,tangent))


def separation(surface,points,normal):
    from capabilities.objectfit.wrap_module.stiff_collar import closest_support
    nearest,_,_ = closest_support(surface.mesh,points)
    return ((points-nearest)*normal).sum(1)


def seat(surface,points,normal,width,previous=None,closed=False):
    # Measure on triangles, including where sparse vertices straddle the strip.
    step = np.median(np.linalg.norm(np.diff(points,axis=0),axis=1))
    mode = "wrap" if closed else "nearest"
    gap = separation(surface,points,normal)
    correction = gaussian_filter1d(.0015-gap,max(.5,.14*width/step),mode=mode)
    correction = np.clip(correction,.0012-gap,.0018-gap)
    if previous is not None:
        clearance = cKDTree(previous).query(points)[0]
        correction += .0047*np.clip((width-clearance)/(.4*width),0,1)
    result = points+correction[:,None]*normal
    if closed:
        # Where the nearest triangle is oblique, refine against the new
        # closest point rather than assuming the first normal was exact.
        for _ in range(3):
            gap = separation(surface,result,normal)
            if gap.min()>=.001 and gap.max()<=.002:
                break
            result += (.0015-gap)[:,None]*normal
    return result


def audit(mesh,surface,closed):
    grid = mesh.vertices.reshape(-1,28,3)
    center = grid[:,:14].mean(1)
    v = grid[:,13]-grid[:,0]
    normal = unit(grid[:,14:].mean(1)-center)
    gap = separation(surface,center,normal)
    if closed:
        center = np.vstack([center[-1],center,center[:2]])
        v = np.vstack([v[-1],v,v[:2]])
    t = unit(np.gradient(center,axis=0))
    axis = unit(v-t*(v*t).sum(1)[:,None])
    a,b = t[:-1],t[1:]
    carried = axis[:-1]-(a+b)*(axis[:-1]*b).sum(1)[:,None]/np.maximum(1.e-8,1+(a*b).sum(1)[:,None])
    angle = np.degrees(np.arccos(np.clip((carried*axis[1:]).sum(1),-1,1)))
    rate = angle*np.linalg.norm(v[:-1],axis=1)/np.maximum(1.e-8,np.linalg.norm(np.diff(center,axis=0),axis=1))
    return dict(inner_gap_mm=(1000*gap).round(3).tolist(),
                twist_deg_per_width=round(float(np.max(rate[1:-1] if closed else rate)),3))


def gauges(path, images, camera, width):
    """Find parallel boundary strokes near the projected ring in each view."""
    rel = path-path.mean(0)
    angle = np.arctan2(rel[:,0],rel[:,2])
    readings = []
    for view,image in images.items():
        uv,depth,scale = project(path,camera,view)
        visible = depth <= np.quantile(depth,.30)
        middle = np.median(uv[visible],axis=0)
        x,y = np.rint(middle).astype(int)
        band = max(2,round(width*np.median(scale[visible])))
        span = max(2,round(.24*np.ptp(uv[:,0])))
        reach = 5
        low,high = max(0,y-reach*band),min(image.shape[0],y+reach*band+1)
        crop = image[low:high,max(0,x-span):x+span].astype(float)
        if min(crop.shape[:2])<4:
            continue
        edge = np.median(np.linalg.norm(np.diff(crop,axis=0),axis=2),axis=1)
        i,j = np.indices((len(edge),len(edge)))
        score = np.sqrt(edge[:,None]*edge)*np.exp(-((i+j-2*(y-low))/(2*reach*band))**2)
        score[(j-i<.5*band)|(j-i>2.5*band)] = 0
        if score.max()<max(6.,2*np.median(edge)):
            continue
        start,stop = np.unravel_index(score.argmax(),score.shape)
        # A split tie has a second strong boundary within one width.
        # Do not include the neighbouring tail in the visible band gauge.
        if abs(low+(start+stop)/2-y)>2*band:
            gap = np.arange(len(edge))
            near = edge*((gap<stop-.5*band)&(gap>=stop-1.25*band))
            if near.max()>.32*edge[stop]:
                start = int(near.argmax())
        val = (stop-start)/np.median(scale[visible])
        readings.append((np.deg2rad(int(view)),val))
    if not readings:
        return np.full(len(path),width)
    weights = (1.01+np.cos(angle[:,None]-np.array(readings)[:,0]))**2
    return (weights@np.array(readings)[:,1])/weights.sum(1)


def frame_hit(end,width,images,camera,path):
    """A light and dark transverse pair crossing most of the strip signals hardware."""
    view = end["view"]
    if view not in images:
        return
    xy,_,scales = project(path,camera,view)
    radius = max(2,round(width*scales[0]/3))
    samples = []
    for i in range(1,len(path)):
        if np.linalg.norm(path[i]-path[0])>width:
            break
        x,y = np.rint(xy[i]).astype(int)
        box = images[view][max(0,y-radius):y+radius+1,max(0,x-radius):x+radius]
        if box.shape[:2]!=(2*radius+1,2*radius):
            continue
        rows = np.median(box.mean(2),axis=1)
        peak = np.argmax(rows)
        if peak+1>=len(rows):
            continue
        contrast = rows[peak]-rows[peak+1:].min()
        if contrast>max(40,np.median(rows)*.65):
            samples.append((contrast,-abs(radius-peak),i))
    if samples:
        return max(samples)[2]


def buckle(center,axis,normal,width):
    """Closed rectangular frame with an open centre and a separate prong."""
    import trimesh
    side = unit(np.cross(normal,axis))
    parts = []
    for x,y,w,h in [(0,-.31,1.18,.12),(0,.31,1.18,.12),(-.54,0,.1,.62),(.54,0,.1,.62),(0,0,.065,.63)]:
        point = center+width*(axis*x+side*y)+normal*.005
        bar = trimesh.creation.box(extents=np.array([w,h,.105])*width)
        bar.vertices = bar.vertices@np.array([axis,side,normal])+point
        bar.fix_normals()
        parts.append(bar)
    mesh = trimesh.util.concatenate(parts)
    return mesh,np.full((len(mesh.vertices),2),.5)


def stretch(mesh,path,axis,normal,widths):
    grid = mesh.vertices.reshape(-1,28,3)
    u = np.linspace(-.5,.5,14)
    grid[:,:14] = path[:,None]+(np.asarray(widths)[:,None]*axis)[:,None]*u[None,:,None]
    grid[:,14:] = grid[:,13::-1]+normal[:,None]*(.0036-.0012*(2*u)**8)[None,:,None]
    mesh.fix_normals()


def underpass(mesh,width,ring,normal):
    """Continue the tangent from two widths up to the inside of the crossing."""
    grid = mesh.vertices.reshape(-1,28,3)
    center = grid.mean(1)
    distance = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(center[::-1],axis=0),axis=1))][::-1]
    start = int(np.abs(distance-2*width).argmin())
    if start<2 or start>=len(center)-2:
        return
    direct = unit(center[start]-center[start-2])
    if abs(direct[1])<.2:
        return
    stop = center[start]+direct*(ring[:,1].mean()-center[start,1])/direct[1]
    idx = np.linalg.norm((ring-stop)[:,[0,2]],axis=1).argmin()
    target = ring[idx]-normal[idx]*.007
    # Round off half of the tangent change at the entry, leaving the
    # sewn end at its measured station behind the closed strip.
    original = center.copy()
    center[start:] = np.linspace(center[start],target,len(grid)-start)
    center[start] += .25*(center[start-1]+center[start+1]-2*center[start])
    normals = unit(grid[:,14:].mean(1)-grid[:,:14].mean(1))
    # Stay above the support until the sewn allowance. Correct depth
    # without turning the course sideways into the seam.
    delta = ((original-center)*normals).sum(1)
    remaining = distance[start:]/width
    ease = np.clip(remaining,0,1)**2 * (3-2*np.clip(remaining,0,1))
    depth = gaussian_filter1d(np.maximum(0,delta),max(1.,(len(grid)-start)/5))
    center[start:] += (ease*depth[start:])[:,None]*normals[start:]
    # Smooth the approach as well as the tangent at the join.
    approach = slice(max(0,start-4),len(grid)-1)
    center[approach] = gaussian_filter1d(center,1.65,axis=0)[approach]
    normals[start:] = normals[start]
    axis,normals = frames(center,normals,width)
    inner = center-.0016*normals
    axis,normals = frames(inner,normals,width)
    stretch(mesh,inner,axis,normals,np.full(len(grid),width))
    return int(idx)


def finish_contact(mesh,surface,width,previous,contacts,camera):
    """Check the inner wall again after joins. Preserve crossings and sewn allowances."""
    grid = mesh.vertices.reshape(-1,28,3)
    inner = grid[:,:14].mean(1)
    normals = unit(grid[:,14:].mean(1)-inner)
    free = np.ones(len(inner),bool)
    if previous:
        free &= cKDTree(np.vstack(previous)).query(inner)[0]>width
    if contacts:
        for index in contacts:
            free &= np.linalg.norm(inner-inner[index],axis=1)>width*.5
    directions = normals.copy()
    for index,view in contacts.items():
        # Correct depth along the registered sight line. A shift across
        # that line would put a kink back into the projected seam.
        turn = np.deg2rad(camera["views"][str(int(view))]["turn"])
        eye = np.array([np.sin(turn)*camera["distance_m"],camera["height_m"],
                        np.cos(turn)*camera["distance_m"]])
        ray = unit(eye-inner)
        dot = (ray*normals).sum(1)
        near = (np.linalg.norm(inner-inner[index],axis=1)<4*width)&(dot>.5)
        directions[near] = ray[near]/dot[near,None]
    for _ in range(3):
        gap = separation(surface,inner,normals)
        adjust = free & ((gap<.00105)|(gap>.00195))
        if not adjust.any():
            break
        inner[adjust] += (.0015-gap[adjust,None])*directions[adjust]
        axis,normals = frames(inner,normals,width)
        stretch(mesh,inner,axis,normals,np.full(len(grid),width))
    return np.flatnonzero(~free).tolist()
