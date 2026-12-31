"""Build free cloth between the fitted belt and the drawn hem."""
import numpy as np


def hem_fits(masks, camera, belt):
    """Measure each outline's lower corners at the belt's calibrated depth."""
    from capabilities.garmentextract.marks import project

    centre = belt.mean(axis=0)
    measured = {0:[],2:[]}
    for angle in ("000","090","270"):
        if angle not in masks:
            continue
        mask = masks[angle]
        rows = np.flatnonzero(mask.sum(axis=1)>max(8,.20*mask.sum(axis=1).max()))
        if not len(rows):
            continue
        view = camera["views"][angle]
        axis = 0 if angle=="000" else 2
        middle,_ = project(centre[None],camera,view)
        jog = np.eye(3)[axis]*.01
        moved,_ = project(np.stack((centre+jog,centre+[0.,.01,0.])),camera,view)
        pixels_per_metre = (moved-middle)/.01
        hem = int(np.quantile(rows,.995))
        if hem < middle[0,1]+15:
            continue
        # Read the width over a band above the tips of any rounded corners.
        band = mask[max(0,hem-27):hem+1]
        _,cc = np.nonzero(band)
        if len(cc)<20:
            continue
        measured_columns = np.flatnonzero(band.sum(axis=0)>=3)
        edge = measured_columns[[0,-1]] if angle=="000" and len(measured_columns)>=20 else np.quantile(cc,[.006,.994])
        corner = np.full(2,hem)
        along = centre[axis]+(edge+.5-middle[0,0])/pixels_per_metre[0,0]
        heights = centre[1]+(corner+.5-middle[0,1])/pixels_per_metre[1,1]
        order = along.argsort()
        measured[axis].append(np.c_[along[order],heights[order]])
    return {axis:np.median(fits,axis=0) for axis,fits in measured.items() if fits}


def ruled_rings(belt, lining, marks, camera, fallback_y):
    """Linearly interpolate corresponding belt and elliptical hem points."""
    fits = hem_fits(marks,camera,belt)
    origin = belt[:,[0,2]].mean(axis=0)
    extents = np.stack([fits.get(i,np.c_[
        np.quantile(belt[:,i],[0.,1.]),
        [fallback_y,fallback_y]]) for k,i in enumerate((0,2))])
    mid = extents[:,:,0].mean(axis=1)
    semiaxes = np.maximum(.035,np.ptp(extents[:,:,0],axis=1)/2)
    radial = belt[:,[0,2]]-origin
    radial /= np.maximum(1e-8,np.linalg.norm(radial,axis=1,keepdims=True))
    radius = 1./np.linalg.norm(radial/semiaxes,axis=1)
    xz = mid+radial*radius[:,None]
    y = np.full(len(xz),extents[0,:,1].mean())
    hem = np.c_[xz[:,0],y,xz[:,1]]
    if np.quantile(belt[:,1]-hem[:,1],.1)<.045:
        raise ValueError("The drawn hem needs at least 45 mm below the fitted belt")
    count = 1+round(float(np.max(belt[:,1]-hem[:,1]))/.006)
    distance = np.linspace(0.,1.,count)[1:,None,None]
    wall = np.clip(np.linalg.norm(belt-lining,axis=1),.001,.010)
    inward = np.c_[radial[:,0],np.zeros(len(radial)),radial[:,1]]*wall[:,None]
    outer = belt+(hem-belt)*distance
    inner = lining+(hem-inward-lining)*distance
    report = dict(hem_width_mm=round(2000*float(semiaxes[0]),1),
                  hem_depth_mm=round(2000*float(semiaxes[1]),1),
                  ruled_surface=True,hem_measurement_axes=sorted(fits))
    levels = np.linspace(hem[:,1].min(),belt[:,1].min(),count)
    phase = np.clip((belt[None,:,1]-levels[:,None])/(belt[:,1]-hem[:,1]),0.,1.)
    sections = belt+(hem-belt)*phase[:,:,None]
    sections[:,:,1] = levels[:,None]
    return outer,inner,radial,report,sections.reshape(-1,3)


def tuck_lower(points, sections, hem, clearance=.006):
    """Keep the trouser shell inside the hem for the first 20 mm below it."""
    from scipy.spatial import ConvexHull

    result = np.array(points,copy=True)
    start = hem-.020
    falloff = .075
    active = (points[:,1]>start-falloff)&(points[:,1]<=hem+.10)
    current = points[active]
    if not len(current):
        return result
    levels = np.round(sections[:,1],5)
    rings = [(height,sections[levels==height][:,[0,2]]) for height in np.unique(levels)]
    rings = [(height,ring) for height,ring in rings if len(ring)>=8]
    if len(rings)<2:
        return result
    heights = np.array([height for height,_ in rings])
    top = np.searchsorted(heights,current[:,1]).clip(1,len(heights)-1)
    base = top-1
    inset = np.zeros((len(current),2))
    height_mix = np.clip((current[:,1]-heights[base])/(heights[top]-heights[base]),0.,1.)
    for i,(_,ring) in enumerate(rings):
        use = (base==i)|(top==i)
        if not use.any():
            continue
        hull = ConvexHull(ring)
        centre = ring[hull.vertices].mean(axis=0)
        normals,origin = hull.equations[:,:2],hull.equations[:,2]
        room = np.maximum(.001,-(centre@normals.T+origin)-clearance)
        delta = current[use][:,[0,2]]-centre
        gain = 1./np.maximum(1.,(delta@normals.T/room).max(axis=1))
        share = np.where(top[use]==i,height_mix[use],1.-height_mix[use])
        inset[use] += share[:,None]*(centre+delta*gain[:,None])
    fade = np.clip((current[:,1]-start+falloff)/falloff,0.,1.)
    result[np.ix_(active,[0,2])] += fade[:,None]**2*(3.-2.*fade[:,None])*(inset-current[:,[0,2]])
    return result


def seat_clearance(belt, outer, inner, sections, trousers, gap=.005):
    """Hang the skirt from the widest covered hip section in every direction."""
    from scipy.ndimage import gaussian_filter, maximum_filter1d

    centre = belt[:,[0,2]].mean(axis=0)
    bottom = sections[:,1].min()
    cloth = trousers[trousers[:,1] >= bottom-.01]
    if not len(cloth):
        return 0.
    # Each row holds the supporting planes of the convex trouser section.
    # Accumulate downwards so the hanging cloth cannot turn under the seat.
    yaw = np.linspace(0.,2*np.pi,96,endpoint=False)
    planes = np.stack([np.cos(yaw),np.sin(yaw)])
    top = cloth[:,1].max()
    pitch = .004
    level = np.floor((top-cloth[:,1])/pitch).astype(int)
    support = np.zeros((level.max()+1,len(yaw)))
    for i in np.unique(level):
        support[i] = ((cloth[level==i][:,[0,2]]-centre)@planes).max(axis=0)
    support = np.maximum.accumulate(maximum_filter1d(support,5,axis=0),axis=0)
    support = np.maximum(support,gaussian_filter(support,(3,1),mode=("nearest","wrap"))) + gap
    # Straight rear generators. Raise the line joining belt and hem by
    # its largest shortfall against the seat, including the inner wall.
    waist = np.median(belt[:,1])
    start = ((belt[:,[0,2]]-centre)@planes).max(axis=0)
    hem = sections[sections[:,1] <= bottom+.001]
    end = ((hem[:,[0,2]]-centre)@planes).max(axis=0)
    phase = np.clip((waist-top+pitch*np.arange(len(support)))/max(.001,waist-bottom),0,1)
    line = start + phase[:,None]*(end-start)
    deficit = np.maximum(0.,(support-line).max(axis=0))
    rear = np.clip(-planes[1]/.45,0.,1.)
    blend = np.clip((waist+.04-top+pitch*np.arange(len(support)))/.04,0.,1.)
    support += np.maximum(0.,line+deficit-support)*rear*blend[:,None]

    def push(rows):
        points = rows.reshape(-1,3)
        use = np.flatnonzero(points[:,1] <= top+.035)
        local = points[use][:,[0,2]]-centre
        radius = np.linalg.norm(local,axis=1)
        ray = local/np.maximum(radius[:,None],1.e-8)
        pos = np.clip((top-points[use,1])/pitch,0,len(support)-1)
        low = pos.astype(int)
        bounds = support[low] + (pos-low)[:,None]*(support[np.minimum(low+1,len(support)-1)]-support[low])
        need = np.min(bounds/np.maximum(ray@planes,.001),axis=1)
        fade = np.clip((top+.035-points[use,1])/.035,0.,1.)
        delta = np.zeros_like(points)
        delta[np.ix_(use,[0,2])] = ray*(np.maximum(need-radius,0.)*fade**2*(3.-2.*fade))[:,None]
        return delta.reshape(rows.shape)
    delta = push(inner)
    inner += delta
    outer += delta
    sections += push(sections)
    return round(1000*float(np.linalg.norm(delta,axis=-1).max()),2)
