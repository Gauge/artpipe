"""Dress-only clearance at a measured shaft or cuff opening."""
import numpy as np

SHAFT_TUCK = "artpipe shaft tuck"
ENTRY_MARGIN = .025
EXIT_MARGIN = .008
RIM_CLEARANCE = .003
RIM_BLEND = .015
HEM_BLEND = .060
SHAFT_OVERLAP = .040


def shaft_tuck(points, profiles, centre=0., labels=None):
    """Draw the retained seam inside the wall without changing its height."""
    result = points.copy()
    for profile in profiles:
        axis = np.asarray(profile.get("axis",[0.,1.,0.]))
        frame = np.asarray(profile.get("frame",[[1.,0.],[0.,0.],[0.,1.]]))
        origin = np.asarray(profile["centre"])
        heights = np.asarray(profile["levels"])
        station = points@axis
        if "centres" in profile:
            origin = np.column_stack([np.interp(station,heights,column)
                                      for column in np.asarray(profile["centres"]).T])
        radial = points@frame-origin
        radius = np.linalg.norm(radial,axis=1)
        distance = station-profile["rim"]
        side = 1 if profile["side"]=="left" else -1
        cuff = profile.get("mode")=="wrist"
        taper = RIM_BLEND
        use = ((points[:,0]-centre)*side>0.) & (distance>-.055) & (distance<taper)
        use &= radius>.001
        if labels is None:
            use &= radius<np.max(profile["radius"])+.045
        else:
            arm = 1 if side>0 else 2
            regions = (arm,arm+5) if profile.get("mode")=="wrist" else (arm+2,)
            use &= np.isin(labels,regions)
        selected = np.flatnonzero(use)
        if not len(selected):
            continue
        rings = np.asarray(profile.get("clearance_radius",profile["radius"]))
        if "clearance_radius" not in profile:
            rings = np.maximum(0.,rings-RIM_CLEARANCE)
        y = station[selected]
        yaw = np.arctan2(radial[selected,1],radial[selected,0])%(2*np.pi)
        phases = yaw*(rings.shape[1]/(2*np.pi))
        column = np.floor(phases).astype(int)%rings.shape[1]
        across = phases-np.floor(phases)
        sampled = rings[:,column]*(1.-across)+rings[:,(column+1)%rings.shape[1]]*across
        u = np.clip(np.searchsorted(heights,y)-1,0,len(heights)-2)
        blend = np.clip((y-heights[u])/(heights[u+1]-heights[u]),0.,1.)
        inner = sampled[u,np.arange(len(y))]*(1.-blend)+sampled[u+1,np.arange(len(y))]*blend
        lip = np.clip((taper-distance[selected])/taper,0.,1.)
        lip *= np.clip((distance[selected]+.055)/(.055-ENTRY_MARGIN),0.,1.)
        influence = lip*lip*(3.-2.*lip)
        if cuff:
            ease = np.clip(distance[selected]/.015,0.,1.)*.004
            change = radius[selected]-inner-ease
        else:
            change = np.maximum(0.,radius[selected]-inner)
        scale = influence*change/radius[selected]
        result[selected] -= (radial[selected]*scale[:,None])@frame.T
    return result


def shaft_hem(points, labels, hem, profile):
    """Level the existing closed trouser opening inside its corresponding shaft."""
    side = 1 if profile["side"]=="left" else -1
    limb = labels==(3 if side>0 else 4)
    axis = np.asarray(profile.get("axis",[0.,1.,0.]))
    frame = np.asarray(profile.get("frame",[[1.,0.],[0.,0.],[0.,1.]]))
    station = points@axis
    rim = profile.get("rim_low",profile["rim"])
    opening = hem[limb[hem] & (station[hem]<rim+.12)]
    if len(opening)<3:
        return points
    height = station[opening]
    target = min(rim-SHAFT_OVERLAP,height.min())
    if height.max()<=target+.0005:
        return points
    radial = points@frame
    radial -= radial[opening].mean(axis=0)
    angle = np.arctan2(radial[:,1],radial[:,0])
    rim_height = np.interp(angle,angle[opening],height,period=2*np.pi)
    local = np.clip(1.-abs(station-rim_height)/HEM_BLEND,0.,1.)
    weight = local*local*(3.-2.*local)
    shift = (target-rim_height)*limb*weight
    return points+shift[:,None]*axis
