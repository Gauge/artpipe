"""Locate a change in material on the back quarter of an upper wrap."""
import cv2 as cv
import numpy as np
from PIL import Image
from scipy import ndimage


def texture(rgb):
    light = cv.cvtColor(rgb.astype('f')/255, cv.COLOR_RGB2Lab)[:, :, 0]
    return cv.blur(np.abs(light-cv.GaussianBlur(light, (0, 0), 2)), (7, 7))


def transitions(rows, angle, profile, threshold):
    """Keep sustained transitions, interpolating across hidden rows."""
    # One sample per degree, one station per eight drawing pixels.
    band = rows//8
    index = band*181 + np.rint(angle).astype(int)
    total = np.bincount(index, minlength=181*(band.max()+1))
    values = np.bincount(index, profile, minlength=len(total))
    field = (values/np.maximum(1, total)).reshape(-1, 181)
    mean = ndimage.uniform_filter1d(field, 12, axis=1)
    measured = ndimage.minimum_filter1d((total>0).reshape(field.shape), 24, axis=1)
    before, after = mean[:, 54:129], mean[:, 66:141]
    delta = after-before
    eligible = (before < threshold) & (after > threshold) & measured[:, 60:135]
    best = np.where(eligible, delta, 0).argmax(axis=1)+60
    valid = eligible.any(axis=1)
    if valid.sum() < 3:
        return None
    center = np.median(best[valid])
    scatter = np.median(abs(best[valid]-center))
    valid &= abs(best-center) <= max(6, 2*scatter)
    if valid.sum() < 3:
        return None
    known = ndimage.median_filter(best[valid], 5, mode="nearest").astype(float)
    known = ndimage.gaussian_filter1d(known, 2)
    return np.interp(rows, 8*np.flatnonzero(valid)+4, known)


def back_panel(points, arc, views, materials, parts, kind, cloth, project, sheets, sign, counts):
    """Return the measured boundary and continuous registered back material."""
    if '180' not in materials or '180' not in views or not kind:
        return None
    cam, view, back = views['180']
    mask = materials['180']
    trunk = (parts['180']==0) & (back[:,:,3]>200)
    if not trunk.any():
        return None
    second = np.bincount(mask[trunk]).argmax()
    if not second or second == kind:
        return None
    region = trunk & (mask == second)
    other = texture(back[:,:,:3])[region]
    a, b = np.median(cloth), np.median(other)
    key = '135' if sign > 0 else '225'
    border = None
    if abs(a-b) >= 1 and key in sheets and key in cam['views']:
        with Image.open(sheets[key]) as im:
            image = np.asarray(im.convert('RGB'))
        if image.shape[:2] == mask.shape:
            u,v = project(points, cam, cam['views'][key])[0].astype(int).T
            contrast = texture(image)[v.clip(0,len(image)-1),u.clip(0,image.shape[1]-1)]
            direction = np.sign(b-a)
            border = transitions(v.clip(0,len(image)-1), arc, direction*contrast, direction*(a+b)/2)
    if counts is not None and border is not None:
        counts.setdefault('rear_seam_degrees', {})[key] = np.percentile(border,[10,50,90]).round(1).tolist()
    _,y = project(points, cam, view)[0].T
    y = y.astype(int).clip(0,len(mask)-1)
    left = region.argmax(axis=1)
    right = mask.shape[1]-1-region[:,::-1].argmax(axis=1)
    width = region.sum(axis=1)
    wide = width > np.quantile(width[width>0],.75)*.65
    if not wide.any():
        return None
    rows = np.where(wide)[0]
    def smooth(values):
        return np.interp(y, rows, ndimage.gaussian_filter1d(values[rows].astype(float), 3))

    # Locate the edge inside the rear silhouette, allowing for
    # narrower insets instead of assuming a full half-turn.
    silhouette = trunk.argmax(axis=1) if sign>0 else trunk.shape[1]-1-trunk[:,::-1].argmax(axis=1)
    edge_px = smooth(left if sign>0 else right)
    center_px = smooth((left+right)/2)
    fraction = (center_px-edge_px) / np.maximum(1., np.abs(center_px-smooth(silhouette)))
    extent = 180 - np.degrees(np.arcsin(np.clip(np.abs(fraction),0,1)))
    if border is None:
        border = extent
    if abs(a-b) >= 1:
        limits = visible_limits(points,arc,cam,views,sheets,project,sign,a,b)
        observed = float(np.median(border))
        seam, status = reconcile(observed, limits)
        if counts is not None:
            counts.setdefault("seam_evidence", {})[key] = dict(at_least=limits, rear_extent_180=round(float(np.median(extent)),1), rear=round(observed,1),
                                                               chosen=round(seam,1), status=status)
        if status == "contradiction":
            border = np.full_like(arc, seam)
    center = smooth((left+right)/2)
    radius = smooth((right-left)/2)
    edge = (arc-border)/np.maximum(1,180-border)
    u = np.rint(center-sign*radius*(1-np.clip(edge,0,1))).astype(int).clip(0,mask.shape[1]-1)
    strength = np.clip((arc-border)+.5,0,1)
    # Continue the texture through narrow gaps in the mark (e.g. a waist band).
    hem = np.percentile(y, 99.9)
    shift = max(0, hem-rows[-1])
    y = np.rint(y-shift*np.clip((y-rows[0])/(hem-rows[0]+1.e-6),0,1)).astype(int)
    valid = y>=rows[0]
    for start, in ndimage.find_objects(ndimage.label(~wide)[0]):
        if start.start <= rows[0] or start.stop >= rows[-1]:
            continue
        gap = (y>=start.start-3)&(y<start.stop+3)
        y[gap] += start.stop-start.start+6
    y = np.clip(y, rows[0],rows[-1])
    nearest = ndimage.distance_transform_edt(~region, return_distances=False, return_indices=True)
    v,u = nearest[:,y,u]
    # Preserve local texture when the nearest marked row is a thin sliver.
    valid &= np.abs(v-y)<.1*len(mask)
    paint = back[v,u,:3].astype(float)
    solid = valid & (strength>0)
    radius_m = np.median(radius)*cam.get("distance_m",1.)/view.get("focal_pixels",max(mask.shape))
    if solid.any():
        uninterrupted = paint[solid]
        goal = np.median(back[region,:3],axis=0) @ [.2126,.7152,.0722]
        level_panel(points[solid],arc[solid],uninterrupted,goal,radius_m)
        paint[solid] = uninterrupted
    return strength, valid, paint


def cloth_detail(points, sign, cam, project, sheets, base, tone, scale):
    """Use only matching exposed cloth for oblique relief, excluding belts and hands."""
    key = '045' if sign > 0 else '315'
    if key not in sheets or key not in cam['views']:
        return
    with Image.open(sheets[key]) as im:
        rgb = np.asarray(im.convert('RGB')).astype('f')
    lab = cv.cvtColor(rgb/255,cv.COLOR_RGB2Lab)
    ref = cv.cvtColor(base.astype('f').reshape(1,1,3)/255,cv.COLOR_RGB2Lab)[0,0]
    match = (np.abs(lab[:,:,0]-ref[0])<15) & (np.linalg.norm(lab[:,:,1:]-ref[1:],axis=2)<5)
    cloth = cv.morphologyEx(match.astype('uint8'),cv.MORPH_CLOSE,np.ones((3,3),'uint8'))
    dist = cv.distanceTransform(cloth,cv.DIST_L2,3)
    xy = project(points, cam, cam['views'][key])[0]-.5
    xy = xy.astype('f').reshape(-1,1,2)
    def sample(image):
        # OpenCV remap limits raster dimensions to signed shorts.
        return np.concatenate([cv.remap(image,chunk,None,cv.INTER_LINEAR)[:,0]
                               for chunk in np.array_split(xy,1+len(xy)//30000)])
    weight = np.clip((sample(dist)-2)/max(1.,.012*scale),0,1)
    high = lab[:,:,0]-cv.GaussianBlur(lab[:,:,0],(0,0),max(1.,.006*scale))
    # Keep the folds in the safe portion of the oblique drawing, with
    # lighting and chroma relative to the front instead of the oblique.
    relief = sample(high).clip(-8,8)*2
    low = cv.GaussianBlur(lab[:,:,0],(0,0),max(1.,.012*scale))
    shade = np.clip(sample(low)-ref[0], -4., 4.)
    tone += (weight*(relief+shade))[:,None]


def reconcile(observed, limits):
    """A one-material view gives a bound, never a measured seam."""
    bound = max(limits.values(), default=0)
    if bound <= observed:
        return observed, "consistent"
    return .5*(bound+observed), "contradiction"


def visible_limits(points, arc, cam, views, sheets, project, sign, a, b):
    """The outer half of a right-angle turn is too oblique to place a seam."""
    limits = {}
    lower = points[:,1] < np.percentile(points[:,1], 30)
    for bearing in (0, 45, 90):
        key = f"{(sign*bearing)%360:03}"
        if key in views:
            image = views[key][2]
        elif key in sheets and key in cam["views"]:
            with Image.open(sheets[key]) as source:
                image = np.asarray(source.convert("RGBA"))
        else:
            continue
        stop = bearing + 45
        select = lower & (arc >= stop-15) & (arc <= stop+1)
        if not select.any():
            continue
        u,v = project(points[select],cam,cam["views"][key])[0].astype(int).T
        ok = (u>=0)&(v>=0)&(u<image.shape[1])&(v<image.shape[0])
        u,v = u[ok],v[ok]
        valid = image[v,u,3]>200
        if not valid.any():
            continue
        rough = texture(image[:,:,:3])[v[valid],u[valid]]
        if abs(np.median(rough)-a) < abs(np.median(rough)-b):
            limits[key] = stop
    return limits


def level_panel(points, angle, color, goal, radius):
    """Remove slow light in surface space, without crossing a panel boundary."""
    if radius <= 0 or not len(points):
        return
    sigma = .08*2*radius
    pos = np.column_stack((points[:,1], radius*np.radians(angle)))
    y,x = np.rint((pos-pos.min(axis=0))*6/sigma).astype(int).T
    size = int(y.max()+1), int(x.max()+1)
    if np.prod(size)>4_000_000:
        return
    index = y*size[1]+x
    def blur(values):
        grid = np.bincount(index, values, minlength=np.prod(size)).reshape(size)
        return cv.GaussianBlur(grid.astype(float),(0,0),3)[y,x]
    light = color @ [.2126,.7152,.0722]
    slow = blur(light)/blur(None)
    color += (goal-slow)[:,None]


def even_back(samples, trunk, ownership, colors, view_data, material, parts, project):
    """Continue the slow back light through gaps in the rear material mark."""
    cam, view, image = view_data
    body = (parts == 0) & (image[:,:,3]>200)
    kind = np.bincount(material[body]).argmax()
    region = body & (material==kind)
    width = region.sum(axis=1)
    rows = np.flatnonzero(width>np.percentile(width[width>0],75)*.65)
    if not len(rows):
        return
    pick = np.flatnonzero(trunk)
    if not len(pick):
        return
    y = project(samples[pick],cam,view)[0][:,1]
    scale = view["focal_pixels"]/cam["distance_m"]
    radius = np.percentile(width[rows],75)/scale/2
    fade = np.zeros(len(y))
    for i in np.flatnonzero(np.diff(rows)>1):
        outside = np.maximum(rows[i]-y,y-rows[i+1])
        fade = np.maximum(fade, np.clip(1-outside/(.3*radius*scale),0,1))
    if not fade.any():
        return
    light = colors[pick].copy()
    target = np.median(image[region,:3],axis=0) @ [.2126,.7152,.0722]
    angle = np.degrees(np.arctan2(ownership[pick,0],-ownership[pick,1]))
    level_panel(samples[pick],angle,light,target,radius)
    colors[pick] += fade[:,None]*(light-colors[pick])
