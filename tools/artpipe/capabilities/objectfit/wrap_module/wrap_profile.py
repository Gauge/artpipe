"""Use calibrated profile outlines to fit depth independently of the front width."""
import numpy as np

from capabilities.garmentextract.marks import project


MAX_DEPTH_ALLOWANCE = .050
HEIGHT_SMOOTHING = .060


def profile_edges(target, unknown):
    """A profile edge behind an occluder has no fitting correspondence."""
    rows = np.arange(len(target))
    first = np.argmax(target,axis=1)
    last = target.shape[1]-1-np.argmax(target[:,::-1],axis=1)
    visible = target.any(axis=1)
    combined = target|unknown
    near = np.argmax(combined,axis=1)
    far = target.shape[1]-1-np.argmax(combined[:,::-1],axis=1)
    return [(edge,visible & ~unknown[rows,edge] & (abs(edge-boundary)<=4))
            for edge,boundary in ((first,near),(last,far))]


def sampled_depths(rows, columns, camera, view, plane_x):
    """Intersect drawing rays with the trunk's longitudinal centre plane."""
    yaw,tilt = np.deg2rad([view["turn"],view["tilt_down_degrees"]])
    horizontal = np.array([np.sin(yaw),0.,np.cos(yaw)])
    right = np.array([np.cos(yaw),0.,-np.sin(yaw)])
    vertical = np.array([0.,1.,0.])
    eye = camera["distance_m"]*horizontal+camera["height_m"]*vertical
    ray = -horizontal*np.cos(tilt)-vertical*np.sin(tilt)
    focal = view["focal_pixels"]
    middle = view.get("middle_row",camera.get("middle_row"))
    ray = ray+(columns[:,None]+.5-view["axis_column"])*right/focal
    ray += (middle-rows[:,None]-.5)*(vertical*np.cos(tilt)-horizontal*np.sin(tilt))/focal
    return eye+ray*((plane_x-eye[0])/ray[:,0])[:,None]


def seed_depth(points, regions, joints, camera, views):
    """Start each trunk ring at the depth seen in the opposing profiles."""
    from scipy.ndimage import gaussian_filter1d

    centre = .5*(joints["hips"]+joints["chest"])
    trunk = regions==0
    lo = float(points[trunk,1].min())
    hi = float(joints["neck"][1]-.028)
    if hi-lo<.03:
        return np.zeros(len(points))
    levels = np.linspace(lo,hi,1+max(5,round((hi-lo)/.012)))
    push = np.zeros(len(points))
    for side in (-1.,1.):
        profiles = []
        for view,targets,top,bottom in views:
            near = 0 if (view["turn"]%360<180)==(side>0) else 1
            columns,valid = targets[near]
            rows = np.arange(max(0,top),min(len(valid),bottom))
            rows = rows[valid[rows]]
            if len(rows)<8:
                continue
            world = sampled_depths(rows,columns[rows],camera,view,float(centre[0]))
            world = world[np.argsort(world[:,1])]
            estimates = np.interp(levels,world[:,1],world[:,2])
            estimates[levels<world[0,1]-.025] = np.nan
            estimates[levels>world[-1,1]+.025] = np.nan
            profiles.append(estimates)
        if not profiles:
            continue
        sum_profiles = np.nansum(profiles,axis=0)
        numbers = np.isfinite(profiles).sum(axis=0)
        found = numbers>0
        if not found.any():
            continue
        target = np.interp(levels,levels[found],sum_profiles[found]/numbers[found])
        sample = points[trunk]
        current = np.array([np.max(side*sample[abs(sample[:,1]-y)<.014,2],initial=-np.inf) for y in levels])
        good = np.isfinite(current)
        if not good.any():
            continue
        current = np.interp(levels,levels[good],current[good])
        sigma = HEIGHT_SMOOTHING/2.355/(levels[1]-levels[0])
        current = gaussian_filter1d(current,sigma,mode="nearest")
        correction = gaussian_filter1d(np.clip(side*target-current,0.,MAX_DEPTH_ALLOWANCE),sigma,mode="nearest")
        extent = np.interp(points[:,1],levels,current-side*centre[2])
        fraction = np.clip(side*(points[:,2]-centre[2])/np.maximum(.06,extent),0.,1.)
        fade = np.clip((hi-points[:,1])/.09,0.,1.)
        push += side*trunk*fade*fraction**2*np.interp(points[:,1],levels,correction)
    return push


def fit_profile_sections(mesh, checks, camera, mark, joints):
    """Grow toward the calibrated sheet profile with a 50 mm cap."""
    points = np.asarray(mesh.vertices)
    regions = checks[:,0].astype(int)
    sides = sorted({"090","270"} & mark["masks"].keys())
    if len(sides)!=2 or not np.any(regions==0):
        return np.zeros(len(points))
    views = []
    for angle in sides:
        target = mark["masks"][angle]
        if not target.any():
            continue
        unknown = np.broadcast_to(mark.get("unknown",{}).get(angle,False),target.shape)
        view = camera["views"][angle]
        shoulder = .5*(joints["leftUpperArm"]+joints["rightUpperArm"])
        shoulder[1] -= .067
        top = int(project(shoulder[None],camera,view)[0][0,1])
        bottom = int(np.quantile(np.nonzero(target)[0],.995))
        views.append((view,profile_edges(target,unknown),top,bottom))
    return seed_depth(points,regions,joints,camera,views)
