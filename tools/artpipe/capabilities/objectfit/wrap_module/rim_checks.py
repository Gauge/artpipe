"""Measure anatomical openings and check that rolled edges stay supported."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
import trimesh

from capabilities.garmentextract.marks import project


def drawn_upper_limit(points, camera, masks, unknown):
    """Find the height of the drawn edge nearest each projected rim point."""
    values = []
    for angle,mask in masks.items():
        if angle not in ("000","090","180","270") or not mask.any():
            continue
        hide = np.broadcast_to(unknown.get(angle,False),mask.shape)
        first = np.argmax(mask,axis=0)
        visible = mask.any(axis=0)&~hide[first,np.arange(mask.shape[1])]
        known = np.flatnonzero(visible)
        if not len(known):
            continue
        view = camera["views"][angle]
        coordinates,depth = project(points,camera,view)
        col = np.floor(coordinates[:,0]).astype(int).clip(0,mask.shape[1]-1)
        line = gaussian_filter1d(np.interp(np.arange(len(first)),known,first[known]),2.)
        # A missing or occluded column is not evidence for this edge.
        offset = (coordinates[:,1]-line[col])/(view["focal_pixels"]*depth)
        values.append((angle,offset,visible[col]))
    return values


def neck_opening(points, joints, camera, masks, unknown):
    """Keep the covered opening below collarbone height, rising into the shoulders."""
    neck = joints["neck"]
    left,right = (joints[key] for key in ("leftShoulder","rightShoulder"))
    clavicle = .5*(left[1]+right[1])
    shoulder_span = abs(joints["leftUpperArm"][0]-joints["rightUpperArm"][0])
    end = np.clip(.245*shoulder_span,.065,.13)
    x = abs(points[:,0]-neck[0])
    blend = np.clip(x/end,0.,1.)
    edge = clavicle+.015 + .075*blend**3
    measured = drawn_upper_limit(points,camera,masks,unknown)
    allowed = edge-points[:,1]
    if len(measured)>=3:
        # A high drawn rear collar is evidence to retain the nape above the clavicle.
        total = np.zeros(len(points))
        weight = np.zeros(len(points))
        for angle,offset,visible in measured:
            yaw = np.deg2rad(camera["views"][angle]["turn"])
            behind = (points-neck)@np.array([np.sin(yaw),0.,np.cos(yaw)])
            vote = visible*np.maximum(0.,behind)**3
            total += offset*vote
            weight += vote
        seen = weight>1e-10
        allowed[seen] = np.minimum(total[seen]/weight[seen],joints["head"][1]-points[seen,1])
        return np.where(blend<1.,allowed,1.)
    for angle,offset,visible in measured:
        yaw = np.deg2rad(camera["views"][angle]["turn"])
        facing = (points-neck)@np.array([np.sin(yaw),0.,np.cos(yaw)])
        match = visible&(facing>-.012)&(blend<.92)&(abs(offset)<.060)
        allowed = np.where(match,np.minimum(allowed,offset),allowed)
    return np.where(blend<1.,allowed,1.)


def supported_rim(rim, layers, camera, mark, limit=.015):
    """Report the largest nearest-surface gap and any visible upper-edge overrun."""
    if not len(rim):
        return {"points":0,"status":"not measured","passes":None}
    nearest = np.minimum.reduce([
        np.concatenate([trimesh.proximity.closest_point(layer,block)[1]
                        for block in np.array_split(rim,max(1,1+len(rim)//350))])
        for layer in layers])
    near_top = rim[:,1]>=np.quantile(rim[:,1],.78)
    top = {}
    for angle,offset,visible in drawn_upper_limit(rim,camera,mark["masks"],mark.get("unknown",{})):
        ceiling = offset[visible&near_top]
        if not ceiling.size:
            continue
        top[angle] = round(1000*float(max(0.,-ceiling.min(initial=0.))),2)
    return {"points":int(len(rim)),"limit_mm":round(limit*1000,1),
            "maximum_gap_mm":round(1000*float(nearest.max()),2),
            "unsupported_points":int((nearest>limit).sum()),
            "upper_edge_overrun_mm":top, "outline_status":"measured" if top else "not measured",
            "passes":False if (nearest>limit).any() else (max(top.values())<=2. if top else None)}
