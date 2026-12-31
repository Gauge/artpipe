"""Measure garment cross sections at 1 cm intervals about each limb."""
import numpy as np
from scipy.ndimage import gaussian_filter, distance_transform_edt
from .leg_sections import leg_frame, SIDES

STEP = .010
BINS = 64


def table(y, delta, levels, step=STEP):
    station = np.rint((y-levels[0])/step).astype(int).clip(0,len(levels)-1)
    phase = np.arctan2(delta[:,1],delta[:,0])*(BINS/(2*np.pi)) % BINS
    bin_id = np.rint(phase).astype(int)%BINS
    radius = np.zeros((len(levels), BINS))
    np.maximum.at(radius,(station,bin_id),np.linalg.norm(delta,axis=1))
    periodic = np.tile(radius,(1,3))
    nearest = distance_transform_edt(periodic==0,return_distances=False,return_indices=True)
    return periodic[tuple(nearest)][:,BINS:2*BINS], phase


def check(radii, levels, limit=.006):
    change = abs(np.diff(radii,axis=0))
    i, a = np.unravel_index(change.argmax(),change.shape)
    return dict(peak_mm=round(float(change[i,a]*1000),2), height_m=round(float(levels[i]),3),
                over_limit=int((change>limit+1e-6).sum()), limit_mm_per_cm=limit*1000)


def measured(points, joints, side, gather):
    # Sample the actual mesh between the boot transition and the start of
    # the common pelvic ring. Avoid attributing crotch faces to either leg.
    hip = joints[side+"UpperLeg"]
    levels = np.arange(gather+.02,hip[1]-.05,STEP)
    if len(levels)<3:
        return {"error":"No measurable leg between shaft and crotch"}
    keep = ((points[:,0]*hip[0]>0)&(points[:,1]>=levels[0]-STEP/2)
            &(points[:,1]<levels[-1]+STEP/2))
    if not keep.any():
        return {"error":"No garment surface at the leg stations"}
    y = points[keep,1]
    centre = leg_frame(y,joints,side)[0][:,[0,2]]
    radii,_ = table(y,points[keep][:,[0,2]]-centre,levels)
    return check(gaussian_filter(radii,(1.3,1.2),mode=("nearest","wrap")),levels)


def smooth_legs(skin, exterior, faces, joints, gather, hem):
    """Continue each measured meridian through the occluded thigh and into the boot."""
    from garment_cut import _boundary
    from scipy.ndimage import map_coordinates
    result = exterior.copy()
    from .garment_shell import opening_loops
    # The waist can dip below the hip joint. Never mix its samples into the ankle interpolation.
    loops = sorted(opening_loops(_boundary(faces)), key=lambda loop: np.median(skin[loop,1]))
    if len(loops) != 3:
        raise ValueError("A trouser wrap needs two ankle rings and one waistband")
    report = {}
    for side in SIDES:
        hip = joints[side+"UpperLeg"]
        sign = np.sign(hip[0])
        leg = skin[:,0]*sign>0
        end = hip[1]+.05
        lower = max(loops[:2], key=lambda loop: sign*np.median(skin[loop,0]))
        lower = lower[leg[lower]]
        if not len(lower):
            report[side] = {"status":"not measured","reason":"No lower rim."}
            continue
        low = gather-.040  # 25 mm overlap plus allowance for a sloping boot rim
        levels = np.arange(low,end+STEP,STEP)
        pick = np.flatnonzero(leg & (skin[:,1]<end))
        old = exterior[pick]
        y = old[:,1]
        centre = leg_frame(y,joints,side)[0][:,[0,2]]
        delta = old[:,[0,2]]-centre
        radii, phase = table(y,delta,levels)
        body, _ = table(skin[pick,1],skin[pick][:,[0,2]]-leg_frame(skin[pick,1],joints,side)[0][:,[0,2]],levels)
        mode = ("nearest","wrap")
        base = gaussian_filter(body,(1.,1.),mode=mode)+.006
        target = gaussian_filter(radii,(2.,1.),mode=mode)
        # Bridge the concealed interval with a cubic tangent at each end.
        start = (hem if hem is not None else hip[1]-.13)-.035
        a = int(np.clip(np.searchsorted(levels,start),3,len(levels)-5))
        b = len(levels)-1
        t = np.linspace(0,1,b-a+1)[:,None]
        slope = np.clip((target[a]-target[a-3])/3,-.003,.003)
        target[a:] = (target[a]*(1.-t*t*(3.-2.*t))+base[b]*t*t*(3.-2.*t)
                      +slope*(b-a)*t*(1.-t)**2)
        cuff = np.clip((levels-low)/.12,0.,1.)[:,None]
        target = base+(target-base)*cuff**2*(3.-2.*cuff)
        target = np.maximum(base,gaussian_filter(target,(1.3,.8),mode=mode))
        # A one-sided bound grows the cloth instead of cutting into skin.
        for sequence in (target,target[::-1]):
            for k in range(1,len(sequence)):
                sequence[k] = np.maximum(sequence[k],sequence[k-1]-.0058)
        # Parameterise the opening by its own sloped skin ring.
        # Fade the offset by distance above that ring, keeping row order.
        edge_ids = np.isin(pick,lower)
        edge_y = np.interp(phase,phase[edge_ids],y[edge_ids],period=BINS)
        amount = np.clip(1.-(y-edge_y)/.11,0.,1.)
        height = y+(low-edge_y)*amount**2*(3.-2.*amount)
        height[edge_ids] = low
        new_centre = leg_frame(height,joints,side)[0][:,[0,2]]
        radius = map_coordinates(target,[np.clip((height-low)/STEP,0,len(levels)-1),phase],order=1,mode="grid-wrap")
        unit = delta/np.maximum(1e-6,np.linalg.norm(delta,axis=1)[:,None])
        candidate = new_centre+unit*radius[:,None]
        # At the crotch the two leg sections become one pelvic section.
        gate = np.clip((end-y)/.085,0.,1.)*np.clip(abs(old[:,0])/.035,0.,1.)
        gate = gate**2*(3.-2.*gate)
        result[np.ix_(pick,[0,2])] += (candidate-old[:,[0,2]])*gate[:,None]
        result[pick,1] = height
        report[side] = dict(before=measured(exterior,joints,side,gather),
                            after=measured(result,joints,side,gather), hem_m=round(float(low),4))
    # Above the split a single pelvic contour bridges the waistband.
    y = result[:,1]
    top = max(joints[side+"UpperLeg"][1] for side in SIDES)
    take = y > top-.05
    if take.any() and y.max()>top+.04:
        levels = np.arange(top-.05,y.max()+STEP,STEP)
        centre = np.median(result[take][:,[0,2]],axis=0)
        delta = result[take][:,[0,2]]-centre
        r,phase = table(y[take],delta,levels)
        guide = gaussian_filter(r,(3.,1.),mode=("nearest","wrap"))
        radius = map_coordinates(guide,[(y[take]-levels[0])/STEP,phase],order=1,mode="grid-wrap")
        length = np.maximum(.001,np.linalg.norm(delta,axis=1))
        blend = np.clip((y[take]-top+.05)/.06,0.,1.)*np.clip((y.max()-y[take])/.04,0.,1.)
        result[np.ix_(take,[0,2])] += delta*(np.maximum(0.,radius-length)*blend/length)[:,None]
    return result, report
