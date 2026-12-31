"""Measure shirt openings in the drawing's own coordinates."""
import numpy as np
from scipy.spatial import cKDTree
from capabilities.garmentextract.marks import project


def sleeve_stop(wrist, elbow, camera, masks):
    """Follow the forearm axis to the sleeve opening in the front and rear."""
    hits = []
    for key in ("000","180"):
        if key not in masks or key not in camera["views"]:
            continue
        mask = masks[key]
        (e,w),_ = project(np.stack([elbow,wrist]),camera,camera["views"][key])
        axis = w-e
        length = np.linalg.norm(axis)
        if length < 12:
            continue
        v,u = np.nonzero(mask)
        delta = np.column_stack((u+.5,v+.5))-e
        central = abs(delta @ [-axis[1],axis[0]]) < length**2*.14
        stations = delta[central]@axis/length**2
        region = stations[(stations>-.45)&(stations<1.15)]
        if len(region)<25:
            continue
        hits.append(float(np.quantile(region,.992)))
    if not hits or hits[0]>.82:
        return None
    agreed = [t for t in hits if abs(t-hits[0])<.12]
    return (np.mean([hits[0],*agreed])-1)*np.linalg.norm(wrist-elbow)


def shirt_waist(points,hip,chest,camera,masks):
    """Keep a shirt inside the waist all round while leaving its sleeves alone."""
    from .garment_shell import waistband_height
    y,x = np.where(masks["000"])
    center = camera["views"]["000"]["axis_column"]
    near = abs(x-center)<max(12.,np.ptp(x)*.17)
    edge = np.quantile(y[near],.005) if near.any() else y.min()
    return waistband_height(points,hip,chest,camera,masks,edge)


def folded_edges(loops,neck_loop,fine,owners,wall,joints,stats,inner,normals):
    """Turn up a thicker band at a sleeve which stops well above the wrist."""
    rolled = []
    for loop in loops:
        if loop is neck_loop:
            continue
        if np.mean(np.isin(owners[loop],(1,2)))<.8:
            continue
        middle = np.mean(fine[loop],axis=0)
        side = min(("left","right"),key=lambda s:np.linalg.norm(joints[s+"Hand"]-middle))
        wrist,elbow = joints[side+"Hand"],joints[side+"LowerArm"]
        length = np.linalg.norm(wrist-elbow)
        if np.linalg.norm(wrist-middle)<.18*length:
            continue
        width = .19*length
        distance = cKDTree(fine[loop]).query(fine)[0]
        local = (distance<width)&np.isin(owners,(1,2))
        t = distance[local]/width
        # The band and both walls share a section plane at the mouth.
        axis = (wrist-elbow)/length
        delta = fine[local]-middle
        along = delta@axis
        radial = delta-along[:,None]*axis
        radius = np.linalg.norm(radial,axis=1)
        direction = radial/np.maximum(1e-8,radius[:,None])
        ring = distance[local]<.005
        if not ring.any():
            continue
        base = max(np.max(radius[ring])+.004,np.median(radius[ring]+wall[local][ring])-.003)
        weight = np.clip((1.-t)/.34,0.,1.)
        weight *= weight*(3.-2*weight)
        target = middle+base*direction-distance[local][:,None]*axis
        inner[local] += weight[:,None]*(target-inner[local])
        normals[local] += weight[:,None]*(direction-normals[local])
        normals[local] /= np.maximum(1.e-8,np.linalg.norm(normals[local],axis=1,keepdims=True))
        lip = .011+.003*np.exp(-((t-.64)/.095)**2)
        wall[local] += weight*(lip-wall[local])
        rolled.append(dict(side=side, width_mm=round(1000*float(distance[local].max()),2)))
    stats["rolled_cuffs"] = rolled


def armhole_join(samples, parts, normals, colors, views, project):
    """Continue one fabric across the arm/torso label boundary, leaving a fine seam."""
    arms = np.isin(parts,(1,2))
    torso = parts==0
    if not arms.any() or not torso.any():
        return
    # Bin the two sides at cloth scale to avoid overweighting crowded UVs.
    _, indices, mapping = np.unique(np.floor(samples/.004).astype(np.int32),axis=0,
                                        return_index=True,return_inverse=True)
    positions = samples[indices]
    tree = cKDTree(positions)

    if len(indices)<12:
        return
    dist, near = tree.query(positions,k=12)
    both = (arms[indices][:,None]!=arms[indices[near]])&(dist<.009)
    boundary = positions[both.any(1)]
    if not len(boundary):
        return
    seam_distance = cKDTree(boundary).query(positions)[0]
    region = seam_distance<.024
    # Use the middle between the two groups, with a soft transition to the
    # original texture. Never sample the far side of a fold.
    coarse = colors[indices]
    d,n = tree.query(positions[region],k=min(len(indices),80))
    same = np.einsum('ij,ikj->ik',normals[indices[region]],normals[indices[n]])>.2
    weights = np.exp(-(d/.014)**2)*same
    mean = np.einsum('ij,ijk->ik',weights,coarse[n])/np.maximum(1e-7,weights.sum(1))[:,None]
    nearby = region[mapping.ravel()]
    ids = np.cumsum(region)[mapping.ravel()[nearby]]-1
    blend = np.clip((.024-seam_distance[region][ids])/.019,0.,1.)
    blend = blend*blend*(3.-2*blend)
    colors[nearby] += blend[:,None]*(mean[ids]-colors[nearby])
    # The armhole is a line in one drawing, not two independently
    # registered edges. Use that drawing across the joint where it sees it.
    from scipy.ndimage import distance_transform_edt, map_coordinates
    distance = seam_distance[mapping.ravel()]
    for key,camera,view,rgba in views:
        if key not in ("000","180"):
            continue
        sign = 1 if key=="000" else -1
        region = np.flatnonzero((distance<.09)&(sign*normals[:,2]>.1))
        if not len(region):
            continue
        uv = project(samples[region],camera,view)[0][:,::-1].T-.5
        alpha = distance_transform_edt(rgba[:,:,3]>200)
        border = map_coordinates(alpha,uv,order=1)
        weight = np.clip((.09-distance[region])/.045,0.,1.)
        weight *= np.clip((border-1.)/7.,0.,1.)
        weight *= np.clip((sign*normals[region,2]-.1)/.32,0.,1.)
        weight *= weight*(3-2*weight)
        cloth = np.column_stack([map_coordinates(channel,uv,order=1) for channel in rgba.transpose(2,0,1)[:3]])
        colors[region] += weight[:,None]*(cloth-colors[region])
