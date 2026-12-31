"""Shared inset constants and screen-space plate coverage measurement."""
import numpy as np

PLATE_MARGIN = .030
PLATE_DEPTH = .045


def inset_outline(mask, radius):
    """Conservatively erode by a metric pixel radius without external modules."""
    y,x = np.ogrid[:mask.shape[0],:mask.shape[1]]
    radius = np.maximum(1,np.ceil(radius).astype(np.int32))
    low_x,low_y = x-radius,y-radius
    high_x,high_y = x+radius+1,y+radius+1
    w,h = mask.shape[::-1]
    inside = (low_x>=0)&(low_y>=0)&(high_x<=w)&(high_y<=h)
    total = np.pad(mask,((1,0),(1,0))).cumsum(0,dtype=np.int32).cumsum(1,dtype=np.int32)
    low_x,high_x = low_x.clip(0,w),high_x.clip(0,w)
    low_y,high_y = low_y.clip(0,h),high_y.clip(0,h)
    coverage = total[high_y,high_x]-total[low_y,high_x]-total[high_y,low_x]+total[low_y,low_x]
    return inside&(coverage==(high_x-low_x)*(high_y-low_y))


def owned_plate_faces(points, faces, candidates, measure):
    """Compare physical distance to the plate and its rim at each face."""
    result = np.zeros(len(faces),bool)
    if not len(candidates):
        return result
    vertices,index = np.unique(faces[candidates],return_inverse=True)
    corners = measure(points[vertices])[index].reshape(-1,3,2)
    patches = points[faces[candidates]]
    midpoints = (patches+np.roll(patches,1,axis=1))*.5
    samples = np.concatenate((patches.mean(axis=1)[:,None,:],midpoints),axis=1)
    inner = measure(samples.reshape(-1,3)).reshape(-1,4,2)
    measurements = np.concatenate((corners,inner),axis=1)
    within_depth = (measurements[:,:,0]<=PLATE_DEPTH).all(axis=1)
    inside_rim = (measurements[:,:,1]>PLATE_MARGIN).all(axis=1)
    result[candidates] = within_depth & inside_rim
    return result


def drawn_interior(points, camera, front):
    """Only the explicitly painted panel can own the underlying shirt."""
    from capabilities.garmentextract.projection import project

    view = camera["views"]["000"]
    xyz = points[:,[0,2,1]]*[1,1,-1]
    uv,depth = project(xyz,camera,view)
    x,y = np.floor(uv).astype(int).T
    h,w = front.shape
    valid = (x>=0)&(x<w)&(y>=0)&(y<h)&(xyz[:,2]>0)
    radius = PLATE_MARGIN*view["focal_pixels"]*depth
    if valid.any():
        mask = inset_outline(front,radius[valid].max())
        valid[valid] = mask[y[valid],x[valid]]
    return valid


def rigid_rim_faces(lower, upper, camera, candidates, *, margin=.015):
    """Find lower rim faces covered by the projected rigid shell in this pose."""
    from capabilities.garmentextract.projection import project
    from capabilities.retexture.raster import fill

    points,faces,_ = lower
    shell,shell_faces,_ = upper
    kept = np.zeros(len(faces),dtype=bool)
    possible = np.flatnonzero(candidates)
    if not len(possible):
        return kept
    patch = points[faces[possible]][:,:,[0,2,1]]*[1,1,-1]
    shell = shell[:,[0,2,1]]*[1,1,-1]
    normal = np.cross(patch[:,1]-patch[:,0],patch[:,2]-patch[:,0])
    length = np.linalg.norm(normal,axis=1)
    normal = normal/np.maximum(length[:,None],1.e-12)
    samples = np.concatenate((patch,patch.mean(axis=1,keepdims=True),
                              .5*(patch+np.roll(patch,1,axis=1))),axis=1)
    checked = np.zeros(len(patch),dtype=bool)
    clear = length>1.e-12
    width,height = camera["image_size"]
    for view in camera["views"].values():
        angle = np.deg2rad(view["turn"])
        toward = np.array([np.sin(angle),0.,np.cos(angle)])
        eligible = clear & (normal@toward>.30)
        if not eligible.any():
            continue
        selected = samples[eligible]
        pixels,depth = project(selected.reshape(-1,3),camera,view)
        high,upper_depth = project(shell,camera,view)
        lo = np.maximum(0,np.floor(high.min(axis=0)).astype(int)-2)
        hi = np.minimum([width,height],np.ceil(high.max(axis=0)).astype(int)+2)
        if np.any(hi<=lo):
            clear[eligible] = False
            continue
        _,_,_,picture = fill((high-lo)[shell_faces],tuple(hi-lo),-upper_depth[shell_faces])
        exists = np.isfinite(picture)
        focal = view["focal_pixels"]
        interior = inset_outline(exists,np.where(exists,-picture*focal*margin,1.))
        pixel = np.floor(pixels-lo).astype(int)
        inside = ((pixel>=0)&(pixel<hi-lo)).all(axis=1)
        x,y = np.clip(pixel,0,hi-lo-1).T
        distance = np.abs(np.divide(-1.,picture[y,x],where=exists[y,x],
                                    out=np.full(len(x),np.inf))-1./depth)
        clear[eligible] &= (inside&interior[y,x]&(distance<=PLATE_DEPTH)).reshape(-1,7).all(axis=1)
        checked |= eligible
    kept[possible] = clear&checked
    return kept
