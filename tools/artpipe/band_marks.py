"""Measure visible waist courses and their transverse fittings in sheet space."""
import cv2 as cv
import numpy as np
from scipy import ndimage as nd
from scipy.signal import find_peaks

from band_edges import runs
from band_surface import project, unit


def course(mask, rail, camera, angle, width):
    """Find the two banks nearest this path, even on a shared belt label."""
    uv, _, scale = project(rail, camera, angle)
    turn = np.deg2rad(int(angle))
    radial = unit(rail[:,[0,2]]-np.mean(rail[:,[0,2]],axis=0))
    facing = radial @ [np.sin(turn),np.cos(turn)]
    result = []
    for x in np.flatnonzero(mask.any(axis=0)):
        j = np.argmin(abs(uv[:,0]-x)+10000*(facing<.26))
        if facing[j]<.26 or abs(uv[j,0]-x)>4:
            continue
        height = width*scale[j]
        spans = [(lo,hi) for lo,hi in runs(mask[:,x])
                 if .68*height < hi-lo < 1.36*height and abs((lo+hi)/2-uv[j,1])<.85*height]
        if spans:
            lo,hi = min(spans,key=lambda pair:abs(sum(pair)/2-uv[j,1]))
            result.append([x,(lo+hi)/2,hi-lo,j,facing[j]])
    return np.asarray(result).reshape(-1,5)


def align(surface, rail, width, masks, detail, upper=None):
    """Solve one periodic height curve through all measured centres."""
    n = len(rail)
    delta = np.roll(np.eye(n),1,axis=0)-np.eye(n)
    bend = delta@delta
    weights, target = [], []
    for a,mask in masks.items():
        x,y,h,j,facing = course(mask,rail,surface.camera,a,width).T
        if len(x)<5:
            continue
        uv,_,scale = project(rail,surface.camera,a)
        j = j.astype(int)
        shift = (uv[j,1]-y)/scale[j]
        quality = facing**2*np.minimum(1.,width*.2/np.maximum(abs(shift),.001))
        weights.append(np.bincount(j,quality,minlength=n))
        target.append(np.bincount(j,quality*(rail[j,1]+shift),minlength=n))
    if not weights:
        return rail
    if detail.get("hidden_back") and upper is not None:
        # Bring each end to the underside of the closed band. Match the
        # terminal stations that ribbon() keeps when opening the back.
        ends = open_stations(n)[[0,-1]]
        tether = np.zeros(n)
        tether[ends] = 25
        weights.append(tether)
        target.append(tether*(upper-width*.48))
    prior = .01
    cost = np.diag(np.sum(weights,axis=0)+prior)+400* bend.T@bend
    level = np.linalg.solve(cost,np.sum(target,axis=0)+prior*rail[:,1])
    if detail.get("hidden_back") and upper is not None:
        # Keep two distinct courses up to the occluded return. Only the
        # terminal width can rise into the underside of the carrying belt.
        ids = open_stations(n)
        arc = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(rail[ids],axis=0),axis=1))]
        u = np.clip(np.minimum(arc,arc[-1]-arc)/(width*1.1),0.,1.)
        below = upper[ids]-width*.67
        limit = nd.gaussian_filter1d(np.minimum(level[ids],below),3,mode="nearest")
        level[ids] = limit+(upper[ids]+.49*width-limit)*(1-u*u*(3-2*u))
    fitted = rail.copy()
    fitted[:,1] = level
    detail["waist_shift_mm"] = round(float(np.max(abs(level-rail[:,1]))*1000),1)
    return surface.snap(fitted)


def keepers(image, samples):
    """Two long dark edges enclosing a narrow lighter crosspiece."""
    if len(samples)<8:
        return
    gray = cv.cvtColor(image,cv.COLOR_RGB2GRAY).astype(float)
    x,y,h,station,facing = samples.T
    rows = np.rint(y[:,None]+h[:,None]*np.linspace(-.32,.32,17)).astype(int)
    profile = gray[rows.clip(0,len(gray)-1),x.astype(int)[:,None]]
    light = np.median(profile,axis=1)
    peak = find_peaks(-light, prominence=max(4,np.median(light)*.15), distance=3)[0]
    for i in peak:
        for j in peak:
            if not .16*h[i]<x[j]-x[i]<.47*h[i] or x[j]-x[i]!=j-i:
                continue
            mid = np.median(profile[i+1:j],axis=0)
            difference = mid-np.maximum(profile[i],profile[j])
            if np.mean(difference>mid*.22)<.7:
                continue
            k=(i+j)//2
            yield (np.median(difference)*facing[k],int(station[k]), float(x[j]-x[i]),
                   np.median(image[rows[k],int(x[k])],axis=0).astype(int).tolist())


def measure(rail, camera, width, masks, images, detail):
    """Associate features once on the surface, regardless of view count."""
    candidates = []
    for a,mask in masks.items():
        samples = course(mask,rail,camera,a,width)
        _,_,scale = project(rail,camera,a)
        for score,j,pixels,color in keepers(images[a],samples):
            candidates.append((score,j,a,pixels/scale[j],color))
    reserved = []
    for key in ("ring","buckle"):
        if key in detail:
            uv,depth,_ = project(rail,camera,"000")
            j = np.argmin(np.linalg.norm(uv-detail[key],axis=1)+depth)
            reserved.append(rail[j])
    for score,j,a,length,color in sorted(candidates,reverse=True):
        if any(np.linalg.norm(rail[j]-p)<width for p in reserved):
            continue
        reserved.append(rail[j])
        yield dict(view=a,station=j,width_m=round(length,5),rgb=color)


def relief(rail, width, camera, images, masks, detail, texture, stations):
    """Reproject small-scale structure once along the course, preserving the strip tone."""
    height, length = texture.shape[:2]
    size = min(4096,length)
    order = np.linspace(0,1,size)
    path = np.stack([np.interp(order,stations,axis) for axis in rail.T],axis=1)
    v = np.linspace(-.49,.49,height)[:,None]
    total = np.zeros((height,size))
    shades = np.zeros_like(total)
    evidence = []
    for angle, rgb in images.items():
        samples = course(masks[angle],rail,camera,angle,width)
        if len(samples)<6:
            continue
        x,y,h,idx,face = samples.T
        uv,_,_ = project(path,camera,angle)
        col = uv[:,0]
        row = np.interp(col,x,y)
        # Interpolate short breaks in a trace only inside the same labelled layer.
        active = np.zeros(rgb.shape[1])
        active[x.astype(int)] = face**3
        strength = np.interp(col,np.arange(len(active)),active,left=0,right=0)
        strength[order>stations[-1]] = 0
        strength[abs(uv[:,1]-row)>np.median(h)*.7] = 0
        # Avoid stamping the near-side hardware on the far side of the belt.
        station = np.interp(col,x,idx)
        delta = abs(np.interp(order,stations,np.arange(len(stations)))-station)
        strength[np.minimum(delta,len(rail)-delta)>len(rail)*.08] = 0
        if angle=="000":
            for name in ("ring","buckle"):
                if name in detail:
                    strength[abs(col-detail[name][0])<1.55*np.median(h)] = 0
        for loop in detail.get("loops",()):
            strength[np.abs(station-loop["station"]) < .045*len(rail)] = 0
        # Use the most clearly coloured view of the interior. A shadow
        # dilutes chroma. Ignore any hardware outside the strip hue.
        ix = x.astype(int)
        iy = y.astype(int)
        pixels = rgb[iy,ix]
        evidence.append(pixels)
        grey = cv.cvtColor(rgb,cv.COLOR_RGB2GRAY).astype('f')
        fine = grey-cv.GaussianBlur(grey,(0,0),max(.8,.09*np.median(h)))
        coords = np.stack(np.broadcast_arrays(col,row+v*np.interp(col,x,h)),axis=-1).astype('f')
        weight = cv.remap(masks[angle].astype('f'),coords,None,cv.INTER_LINEAR)*strength
        total += weight
        shades += weight * cv.remap(fine,coords,None,cv.INTER_CUBIC)
    signal = shades/np.maximum(.32,total)
    result = texture.astype(float)+cv.resize(signal.clip(-25,30),(length,height))[:,:,None]
    if evidence:
        result = match_chroma(result,evidence,detail)
    dark = np.median(texture,axis=(0,1))*.30
    margin = max(1,round(height*.06))
    result[:margin] = result[-margin:] = dark
    return result.clip(0,255).astype('uint8')


def studs(rail, camera, width, masks, images, detail):
    """Locate round indentations with a light lip along the band centre."""
    candidates = []
    for a,mask in masks.items():
        grey = cv.cvtColor(images[a],cv.COLOR_RGB2GRAY).astype('f')
        response = cv.GaussianBlur(grey,(0,0),2)-cv.GaussianBlur(grey,(0,0),.8)
        maxima = response == cv.dilate(response,np.ones((5,5),'uint8'))
        for x,y,h,j,facing in course(mask,rail,camera,a,width):
            x,y,j = int(x),round(y),int(j)
            r = max(2,round(h*.1))
            if x<=r or y<=2*r or x>=grey.shape[1]-r or y>=grey.shape[0]-2*r:
                continue
            if any(abs(j-f["station"])<=3 for f in detail.get("loops",())):
                continue
            if a=="000" and any(abs(x-detail[k][0])<1.55*h for k in ("ring","buckle") if k in detail):
                continue
            for row in range(y-r,y+r+1):
                if not maxima[row,x] or response[row,x]<3:
                    continue
                patch = grey[row-r:row+r+1,x-r:x+r+1]
                rim = np.r_[patch[[0,-1]].ravel(),patch[:,[0,-1]].ravel()]
                if np.percentile(rim,15)<grey[row,x]+2 or np.ptp(rim)>np.median(rim)*.8:
                    continue
                candidates.append((float(facing*response[row,x]),j,a,x,row))
    found = []
    for score,j,a,x,y in sorted(candidates,reverse=True):
        if not any(np.linalg.norm(rail[k]-rail[j])<width*.45 for k in found):
            found.append(j)
            yield dict(view=a,station=j,xy=[x,y])


def stud_mesh(mesh, station, width, rgb):
    """A shallow cap with a raised worn rim, bound with its parent belt."""
    import trimesh
    from PIL import Image
    sections = mesh.vertices.reshape(-1,28,3)
    top = sections[:,14:].mean(1)
    n = unit(top[station]-sections[station,:14].mean(0))
    t = unit(top[(station+1)%len(top)]-top[station-1])
    up = unit(np.cross(n,t))
    radius = width*.09
    cap = trimesh.creation.revolve(np.array([[0,-.001],[radius,-.001],[radius,.0007],
                                              [.72*radius,.0013],[.42*radius,.0006],[0,.0005]]),sections=20)
    uv = cap.vertices[:,:2]/(2*radius)+.5
    cap.vertices = top[station] + cap.vertices@np.stack([t,up,n])
    return cap,uv,Image.fromarray(rgb),False


def separate_fringe(pixels, labels, shift):
    """Limit cluster travel so disconnected strips retain a gap in every column."""
    amount = 1.
    for i in np.flatnonzero((np.diff(pixels[:,0])==0)&(np.diff(labels)!=0)):
        closing = shift[i+1]-shift[i]
        if closing>0:
            gap = pixels[i+1,1]-pixels[i,1]
            amount = min(amount,(gap-.5)/closing)
    return shift*amount


def fringe(mesh, mask, image, camera, width, track):
    """Lift the marked fibres, retaining the cut silhouette outside both edges."""
    import trimesh
    from PIL import Image
    sections = mesh.vertices.reshape(-1,28,3)
    top = sections[:,14:].mean(1)
    normals = unit(top-sections[:,:14].mean(1))
    uv,_,scale = project(top,camera,"000")
    near = np.flatnonzero(normals[:,2]>.45)
    if len(near)<2:
        return None
    near = near[np.argsort(uv[near,0])]
    y,x = np.where(mask)
    order = np.interp(x,uv[near,0],np.arange(len(near)))
    center = np.interp(order,np.arange(len(near)),uv[near,1])
    take = (abs(center-y)<1.2*width*np.median(scale)) & (order>0)&(order<len(near)-1)
    if not take.any():
        return None
    y,x = y[take],x[take]
    # Close diagonal-only contacts before extrusion so no vertical edge
    # can be shared by four walls.
    area = np.zeros_like(mask)
    area[y,x] = True
    while True:
        a,b,c,d = area[:-1,:-1],area[:-1,1:],area[1:,:-1],area[1:,1:]
        first,second = a&d&~b&~c, b&c&~a&~d
        if not (first|second).any():
            break
        a[second] = b[first] = True
    y,x = np.where(area)
    # One shared grid vertex per corner of the registered foreground.
    quads = np.stack([x,y],axis=1)[:,None]+[[0,0],[0,1],[1,1],[1,0]]
    pix,indices = np.unique(quads.reshape(-1,2),axis=0,return_inverse=True)
    at = np.interp(pix[:,0],uv[near,0],np.arange(len(near)))
    def interp(data):
        return np.stack([np.interp(at,np.arange(len(near)),axis) for axis in data[near].T],axis=1)
    points = interp(top)
    norm = unit(interp(normals))
    cross = unit(interp(sections[:,27]-sections[:,14]))
    pos,_,zoom = project(points,camera,"000")
    # Shift each cluster only as far as needed to seat its inner tip.
    groups,count_groups = nd.label(area)
    pixels = groups[y,x]
    offset = pos[:,1]-pix[:,1]
    if len(track)>1:
        offset = np.interp(pix[:,0],track[:,0],track[:,1])-pix[:,1]
    labels = pixels[np.unique(indices,return_index=True)[1]//4]
    travel = np.zeros_like(offset)
    for group in range(1,count_groups+1):
        selected = labels==group
        if not selected.any():
            continue
        shift = offset[selected]/zoom[selected]
        gap = max(0,shift.min()-.41*width)+min(0,shift.max()+.41*width)
        travel[selected] = -gap*zoom[selected]
    offset += separate_fringe(pix,labels,travel)
    points += cross*(offset/zoom)[:,None]
    points[:,0] += (pix[:,0]-project(points,camera,"000")[0][:,0])/zoom
    count = len(points)
    face = indices.reshape(-1,4)
    edge = np.stack([face,np.roll(face,-1,axis=1)],axis=-1).reshape(-1,2)
    _,i,n = np.unique(np.sort(edge,axis=1),axis=0,return_index=True,return_counts=True)
    boundary = edge[i[n==1]]
    walls = np.column_stack((boundary[:,::-1],boundary+count))
    solid = trimesh.Trimesh(np.vstack([points+.001*norm,points-.0005*norm]),
                            np.vstack([face,face[:,::-1]+count,walls]),process=False)
    if solid.volume < 0:
        solid.invert()
    low = pix.min(0)
    high = pix.max(0)
    crop = np.s_[low[1]:high[1],low[0]:high[0]]
    nearest = nd.distance_transform_edt(~mask[crop],return_distances=False,return_indices=True)
    rgb = image[crop][tuple(nearest)]
    coords = (pix-low)/(high-low)
    return solid,np.tile(coords*[1,-1]+[0,1],(2,1)),Image.fromarray(rgb),False


def open_stations(n):
    """Keep the front half plus a short return on each hip."""
    extent = round(n * .30)
    return np.arange(-extent,extent+1) % n


def tuck(mesh, width):
    """Turn the last band width under the keeper belt at both ends."""
    rail = mesh.vertices.reshape(-1,28,3).copy()
    direction = unit(rail[:,14:].mean(1)-rail[:,:14].mean(1))
    length = np.r_[0.,np.linalg.norm(np.diff(rail.mean(1),axis=0),axis=1).cumsum()]
    depth = np.clip(1-np.minimum(length,length[-1]-length)/width,0,1)
    thickness = np.linalg.norm(rail[:,14:].mean(1)-rail[:,:14].mean(1),axis=1)
    rail -= (direction*(depth*(thickness+.003))[:,None])[:,None]
    mesh.vertices = rail.reshape(-1,3)


def match_chroma(image, evidence, detail):
    """Retain lightness and detail while matching the best exposed leather."""
    lab = cv.cvtColor(image.clip(0,255).astype('f')/255,cv.COLOR_RGB2Lab)
    ab = np.median(lab[::4,::4,1:].reshape(-1,2), axis=0)
    views = []
    for samples in evidence:
        ink = cv.cvtColor(samples[None].astype('f')/255,cv.COLOR_RGB2Lab)[0,:,1:]
        ink = ink[np.linalg.norm(ink-ab,axis=1)<7]
        if len(ink)<12:
            continue
        views.append(np.median(ink,axis=0))
    if not views:
        return image
    lead = max(views,key=np.linalg.norm)
    shared = detail.get("shared_chroma")
    if shared is not None and np.max(abs(shared-ab))<=3:
        lead = np.asarray(shared)
    lab[:,:,1:] += (lead-ab).clip(-3,3)
    detail["chroma_target"] = [round(float(c),1) for c in lead]
    return np.rint(cv.cvtColor(lab,cv.COLOR_Lab2RGB)*255)


def merge_tail(points, paths, width):
    """Stop secondary ties when they join an existing route to the same end."""
    from scipy.spatial import cKDTree
    stop = len(points)
    for route in paths:
        if route['closed']:
            continue
        other = np.array(route['points'])
        distance, nearest = cKDTree(other).query(points)
        if distance[-1] > width:
            continue
        continuation = (distance < width) & (nearest>len(other)//4)
        if not continuation[-1]:
            continue
        start = len(points)-np.argmin(continuation[::-1]) if not continuation.all() else 0
        if len(points)-start<4:
            continue
        joint = start+np.argmax(distance[start:]<width*.35)
        if joint>len(points)//4 and distance[joint]<width*.35:
            stop = min(stop,joint+1)
    return points[:stop]


def shared_edges(mesh, earlier, width):
    """Edges inside a parallel continuation belong to the shared face."""
    from scipy.spatial import cKDTree
    sections = mesh.vertices.reshape(-1,28,3)[:,14:]
    tangent = unit(np.gradient(sections.mean(axis=1),axis=0))
    buried = np.zeros((len(sections),2),bool)
    for previous in earlier:
        row = previous.reshape(-1,28,3)[:,14:]
        center = row.mean(axis=1)
        facing = unit(np.gradient(center,axis=0))
        distance,j = cKDTree(center).query(sections[:,[0,-1]])
        parallel = np.abs((tangent[:,None]*facing[j]).sum(axis=2))
        half = np.linalg.norm(row[:,0]-row[:,-1],axis=1)/2
        buried |= (distance < half[j]+.24*width) & ((parallel>.60) | (j>len(row)*.83))
    return nd.maximum_filter1d(buried,5,axis=0)


def landings(camera, sheet, belt, strap_width, reference, tips, detail):
    """Trace the contrasting diagonal to the upper belt edge in rear obliques."""
    result = {}
    if belt is None or not tips or not len(reference):
        return result
    lab = cv.cvtColor(np.uint8(reference).reshape(-1,1,3),cv.COLOR_RGB2Lab)
    chroma = np.median(lab[:,0,1:].astype(float)-128,axis=0)
    if np.linalg.norm(chroma)<4:
        return result
    for side,view in ((1,"135"),(-1,"225")):
        path = sheet / f"view_{view}.png"
        if -side not in tips or view not in camera["views"] or not path.is_file():
            continue
        image = cv.imread(str(path))
        if image is None:
            continue
        uv,depth,scale = project(belt,camera,view)
        use = np.where((depth<camera["distance_m"]) & (side*belt[:,0]>0))[0]
        if len(use)<6:
            continue
        size = np.median(scale)*strap_width
        mid = .5*(uv[:,0].max()+uv[:,0].min())
        row = int(np.median(uv[use,1]))
        # Suppress the belt itself and resolve the slope over multiple rows.
        ab = cv.cvtColor(image,cv.COLOR_BGR2Lab)[:,:,1:].astype(float)-128
        similar = np.linalg.norm(ab-chroma,axis=2)<.7*np.linalg.norm(chroma)
        hits = []
        for y in range(max(0,round(row-size*1.8)),min(len(ab),round(row-size*.25))):
            spans = [(a,b) for a,b in runs(similar[y]) if .55*size<b-a<2.6*size
                     and 0<side*(mid-(a+b)/2)<np.ptp(uv[:,0])*.55]
            if spans:
                a,b = max(spans,key=lambda pair:pair[1]-pair[0])
                hits.append([y,.5*(a+b)])
        if len(hits)<max(5,size*.55):
            continue
        y,x = np.array(hits).T
        fit = np.polyfit(y,x,1)
        if not .18<-fit[0]*side<3 or np.median(abs(np.polyval(fit,y)-x))>size*.35:
            continue
        j = use[np.argmin(abs(uv[use,0]-np.polyval(fit,uv[use,1])))]
        rear = project(belt[j:j+1],camera,"180")[0][0]
        if abs(rear[0]-tips[-side][0])>size:
            continue
        result[side] = belt[j].copy()
        detail.setdefault("waist_contacts",{})[view] = dict(xy=uv[j].round(1).tolist(),
            rear_error_px=round(float(rear[0]-tips[-side][0]),1), samples=len(x))
    return result


def last_seen(surface, path, masks, side):
    """The forward portion stays fixed until the side label runs out."""
    angle = "090" if side>0 else "270"
    mask = masks.get(angle)
    if mask is None:
        return None
    x,y = np.rint(project(path,surface.camera,angle)[0]).astype(int).T
    good = (x>=0)&(x<mask.shape[1])&(y>=0)&(y<mask.shape[0])&(path[:,0]*side>0)
    ix = np.flatnonzero(good)
    visible = ix[mask[y[ix],x[ix]]]
    return int(visible[-1]) if len(visible) else None


def turn_to_belt(surface, path, masks, edge, width, side, count):
    """Keep the original tangent and turn smoothly on the concealed surface."""
    seen = last_seen(surface,path,masks,side)
    if seen is None or seen<3 or seen>=len(path)-2:
        return None
    angles = np.degrees(np.arctan2(side*edge[:,0],edge[:,2]-.025))
    stations = np.where((angles>=95)&(angles<=115))[0]
    if not len(stations):
        return None
    end = edge[stations[angles[stations].argmin()]].copy()
    end[1] -= width*.52
    # Obliques can still see the forward half after the side arm covers it.
    forward = np.where((path[:,2]>=.025) & (np.linalg.norm(path-end,axis=1)>=.08))[0]
    if len(forward):
        seen = max(seen, int(forward[-1]))
    start = path[seen]
    length = np.linalg.norm(end-start)
    if length<.08 or start[1]<=end[1]:
        return None
    tangent = unit(path[seen]-path[seen-3])
    control = start+tangent*length*.57
    u = np.linspace(0,1,count)[:,None]
    arc = (1-u)**2*start + 2*u*(1-u)*control + u*u*end
    return seen,surface.snap(arc)


def seat_diagonal(surface, path, contacts, width, masks, edge):
    """Keep all front stations and join the two tips below the belt."""
    low = path[:,1].argmin()
    side = np.sign(path[low,0])
    if side not in contacts:
        return path
    turn = turn_to_belt(surface,path[:low],masks,edge,width,side,32)
    back = np.where((np.arange(len(path))>low)&(path[:,2]<0))[0]
    if turn is None or not len(back):
        return path
    start,front = turn
    finish = back[np.argmin(abs(path[back,0]))]
    end = contacts[side].copy()
    if end[2]>front[-1,2]:
        end = front[-1].copy()
        end[1] += width*.52
    end[1] -= .49*width
    if not start<low<finish or path[finish,1]<=end[1]:
        return path
    angles = np.unwrap(np.arctan2([end[0],path[finish,0]],[end[2]-.025,path[finish,2]-.025]))
    h = np.linspace(end[1],path[finish,1],32)
    rear = np.array([surface.ring(y)[round(t*256/(2*np.pi))%256]
                     for y,t in zip(h,np.linspace(*angles,len(h)))])
    arc = np.vstack([front,rear])
    distance = np.r_[0,np.cumsum(np.linalg.norm(np.diff(arc,axis=0),axis=1))]
    stations = np.linspace(0,distance[-1],finish-start+1)
    line = np.column_stack([np.interp(stations,distance,x) for x in arc.T])
    result = path.copy()
    result[start+1:finish] = surface.snap(nd.gaussian_filter1d(line,2,axis=0,mode="nearest"))[1:-1]
    return result


def beneath_waist(mesh, edge, width):
    """Conform the hidden return to the waist instead of the shoulder support."""
    from scipy.spatial import cKDTree
    p = mesh.vertices
    radial = unit(edge[:,[0,2]]-edge[:,[0,2]].mean(0))
    d,j = cKDTree(edge[:,[0,2]]).query(p[:,[0,2]])
    normal = radial[j]
    offset = ((p[:,[0,2]]-edge[j][:,[0,2]])*normal).sum(axis=1)
    weight = np.clip(1-(p[:,1]-edge[j,1])/width,0,1)
    weight *= np.clip(2-d/width,0,1)
    pull = np.clip(offset+.006,0,.025)
    p[:,[0,2]] -= normal*(pull*weight)[:,None]

def clear_shoulder(mesh, mantle, hidden_front=False, clearance=.004):
    """Lift both rails together, preserving width and thickness over the shoulder."""
    rows = mesh.vertices.reshape(-1,28,3)
    floor = mantle.bounds[0,1]
    visible = rows[:,:14,1].max(axis=1)>floor-.02
    middle = rows.mean(1)
    if hidden_front:
        start,stop = middle[:,1].argmax(),middle[:,1].argmin()
        visible &= ((np.arange(len(rows))-start)%len(rows)) >= ((stop-start)%len(rows))
    select = np.flatnonzero(visible)
    if len(rows)==320:
        # Remove short undulations before imposing the clearance envelope.
        weight = nd.gaussian_filter1d(visible.astype(float),3,mode="wrap")*visible
        smooth = nd.gaussian_filter1d(rows,4,axis=0,mode="wrap")
        rows += weight[:,None,None]*(smooth-rows)
    if not len(select):
        return
    normal = unit(rows[:,14:].mean(axis=1)-rows[:,:14].mean(axis=1))
    import trimesh
    from scipy.spatial import cKDTree
    tree = cKDTree(mantle.vertices)
    for _ in range(4):
        p = rows[select,:14].reshape(-1,3)
        n = np.repeat(normal[select],14,axis=0)
        loc,i,_ = mantle.ray.intersects_location(p+n*.05,-n,multiple_hits=False)
        gap = np.sum((p[i]-loc)*n[i],axis=1)
        lift = np.zeros(len(rows))
        np.maximum.at(lift,select[i//14],np.where(gap>=-.025,clearance+.00025-gap,0))
        # A ray past a slanted rim can miss the neighbouring triangle.
        near = np.where(tree.query(p)[0] < clearance+mantle.edges_unique_length.max())[0]
        if len(near):
            closest,distance,_ = trimesh.proximity.closest_point(mantle,p[near])
            active = distance < clearance+.0001
            along = ((p[near]-closest)*n[near]).sum(axis=1)
            radius = (clearance+.00025)**2 - distance**2 + along**2
            extra = np.sqrt(np.maximum(radius,0))-along
            np.maximum.at(lift,select[near[active]//14],extra[active])
        if lift.max()<=1e-6:
            break
        mode = 'wrap' if len(rows)==320 else 'nearest'
        lift = np.maximum(lift,nd.gaussian_filter1d(nd.maximum_filter1d(lift,5,mode=mode),2,mode=mode))
        rows += normal[:,None,:]*(visible*lift)[:,None,None]
