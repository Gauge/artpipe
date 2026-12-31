"""Unroll a waist band against the cloth on its two sides."""
import numpy as np

COUNT = 72


def smooth(row):
    return (np.roll(row,1)+2*row+np.roll(row,-1))/4


def seat(cloth, belt):
    origin = (belt[:,[0,2]].min(0)+belt[:,[0,2]].max(0))/2
    stations = np.arange(COUNT)

    def polar(points):
        x,z = (points[:,[0,2]]-origin).T
        return np.arctan2(x,z)*COUNT/(2*np.pi),np.hypot(x,z)

    def sample(row,phase):
        return np.interp(phase,stations,row,period=COUNT)

    def profile(phase,values,mask,maximum=True):
        bins = np.rint(phase[mask]).astype(int)%COUNT
        result = np.full(COUNT,-np.inf if maximum else np.inf)
        (np.maximum if maximum else np.minimum).at(result,bins,values[mask])
        ok = np.isfinite(result)
        if ok.sum()<COUNT*.75:
            raise ValueError("Insufficient waist coverage")
        return np.interp(stations,stations[ok],result[ok],period=COUNT)

    b,br = polar(belt)
    all_band = np.ones(len(b),bool)
    top = smooth(profile(b,belt[:,1],all_band))
    low = smooth(profile(b,belt[:,1],all_band,False))
    outer = profile(b,br,all_band)
    a,r = polar(cloth)
    y = cloth[:,1]
    near = abs(r-sample(outer,a))<.065
    upper = y-sample(top,a)
    lower = y-sample(low,a)

    def edge(offset,level):
        return smooth(profile(a,r,near & (abs(offset-level)<.006)))

    above,below = edge(upper,.018),edge(lower,-.008)
    rear = np.clip((-np.cos(stations*2*np.pi/COUNT)-.18)/.48,0,1)
    factor = rear*np.clip((below-above-.006)/.012,0,1)
    # Carry the waist to the lower edge. Preserve the wall thickness by
    # translating both skins of the garment by the same distance.
    levels = np.arange(-.14,.101,.005)
    slices = np.array([edge(lower,h) for h in levels])
    base = np.maximum(above,slices[0]-.060)
    target = base+np.clip(-levels[:,None]/.14,0,1)*(slices[0]-base)
    correction = factor*np.maximum(0,slices-target)
    correction *= np.clip((top-low+.018-levels[:,None])/.015,0,1)

    def move(points,band=False):
        phase,radius = polar(points)
        level = points[:,1]-sample(low,phase)
        pos = np.clip((level-levels[0])/.005,0,len(levels)-1.0001)
        i = pos.astype(int)
        col = np.floor(phase).astype(int)%COUNT
        def at(k):
            return correction[k,col]+(phase%1)*(correction[k,(col+1)%COUNT]-correction[k,col])
        delta = at(i)+(pos-i)*(at(i+1)-at(i))
        delta *= np.clip((.075-abs(radius-sample(outer,phase)))/.015,0,1)
        if band:
            delta += sample(factor,phase)*.0015
        out = points.copy()
        out[:,[0,2]] -= (points[:,[0,2]]-origin)*(delta/np.maximum(radius,.001))[:,None]
        return out

    seated = move(belt,True)
    adjusted = move(cloth)
    mid = (top+low)/2
    def gaps(fabric,strip):
        # Sample the inner contact at each station, without mixing the
        # radius of the top edge with that of the lower edge on a slope.
        gaps_mm = []
        candidates = np.flatnonzero(near & (abs(y-sample(mid,a))<.025))
        band_mid = abs(belt[:,1]-sample(mid,b))<.014
        for station in stations:
            local = candidates[abs((a[candidates]-station+COUNT/2)%COUNT-COUNT/2)<1.5]
            patch = strip[band_mid & (abs((b-station+COUNT/2)%COUNT-COUNT/2)<.6)]
            if not len(local) or not len(patch):
                gaps_mm.append(None)
                continue
            d = fabric[local,None]-patch
            gaps_mm.append(round(float(np.sqrt((d*d).sum(axis=2).min()))*1000,2))
        return gaps_mm

    final_radius = polar(adjusted)[1]
    def finished(offset,level):
        values = smooth(profile(a,final_radius,near & (abs(offset-level)<.006)))
        return (values*1000).round(2).tolist()

    report = dict(before_mm=gaps(cloth,belt),after_mm=gaps(adjusted,seated),
                  final_above_mm=finished(upper,.018),final_below_mm=finished(lower,-.008),
                  above_mm=(above*1000).round(2).tolist(),below_mm=(below*1000).round(2).tolist())
    return adjusted,seated,move,report

def waist_bands(job):
    # Reseat follows the pressed surface first, including dependent hardware.
    # Waist seating is a fallback for closed loops that were not moved there.
    moved = set(job.get("reseated",()))
    return [k for k in job.get("trunk_bands",()) if job["bands"].get(k) and k not in moved]


def fit(garments,job):
    """Hip-held cloth has the same waist surface in bind and standing."""
    from mathutils import Vector

    parts = {g.name:g for g in garments}
    panels = [k for k,r in job.get("trim",{}).items() if "hem" in r.values() and k in parts]
    bands = [k for k in waist_bands(job) if k in parts]
    if not panels or not bands:
        return {}

    def points(obj):
        return np.asarray([obj.matrix_world@v.co for v in obj.data.vertices])[:,[0,2,1]]*[1,1,-1]

    def apply(obj,delta):
        inverse = obj.matrix_world.to_3x3().inverted()
        keys = obj.data.shape_keys
        arrays = [obj.data.vertices]
        if keys:
            arrays.extend(key.data for key in keys.key_blocks)
        for i in np.flatnonzero(np.linalg.norm(delta,axis=1)>1e-7):
            x,y,z = delta[i]
            shift = inverse@Vector((x,-z,y))
            for array in arrays:
                array[int(i)].co += shift
        obj.data.update()

    panel = max(panels,key=lambda k:job["layers"][k])
    belt = max(bands,key=lambda k:job["layers"][k])
    cloth,strip = points(parts[panel]),points(parts[belt])
    try:
        adjusted,seated,move,report = seat(cloth,strip)
    except ValueError as exc:
        return dict(status="unmeasured",reason=str(exc))
    apply(parts[panel],adjusted-cloth)
    apply(parts[belt],seated-strip)
    for name,kind in job['trim'][panel].items():
        if kind=='hem' and name in parts:
            xyz = points(parts[name])
            apply(parts[name],move(xyz)-xyz)
    for group in job["objects"].values():
        if not any(k in job["bands"] for k in group):
            continue
        for name in group:
            if name!=belt and name in parts and name not in job.get("reseated",()):
                xyz = points(parts[name])
                apply(parts[name],move(xyz)-xyz)
    report.update(belt=belt,support=panel,limit_mm=6,
                  passes=all(d is not None and d<=6 for d in report["after_mm"]))
    return report
