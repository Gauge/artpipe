"""Procedural strands and a common palette for a labelled scalp cap."""
import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from .skin_shell import unit


def comb_field(points, normals, tie=None):
    """A single meridian field converging at a tie or leaving the crown."""
    low,high = np.quantile(points,[.04,.96],axis=0)
    center = (low+high)*.5
    seed = points[int(np.argmax(points[:,1]))] if tie is None else tie
    axis = unit(seed-center)
    guide = np.eye(3)[np.argmin(np.abs(axis))]
    cross = unit(guide-axis*np.dot(guide,axis))
    across = np.cross(axis,cross)
    radius = unit(points-center)
    longitude = np.arctan2(radius@across,radius@cross)/(2.*np.pi)
    latitude = np.arccos(np.clip(radius@axis,-1.,1.))/np.pi
    flow = axis-(normals@axis)[:,None]*normals
    return longitude % 1.,latitude,unit(flow if tie is not None else -flow)


def geodesic_flow(points, faces, normals, tie):
    """Find the tangent descent of shortest scalp paths into the tie."""
    start = int(np.argmin(np.linalg.norm(points-tie,axis=1)))
    edge = np.sort(np.vstack((faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]])),axis=1)
    edge = np.unique(edge,axis=0)
    a,b = np.vstack((edge,edge[:,::-1])).T
    step = points[b]-points[a]
    length = np.linalg.norm(step,axis=1)
    network = csr_matrix((length,(a,b)),shape=(len(points),len(points)))
    distance = dijkstra(network,indices=start)
    if not np.isfinite(distance).all():
        return distance,comb_field(points,normals,tie)[2],start

    tri = points[faces]
    cross = np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    opposite = tri[:,[2,0,1]]-tri[:,[1,2,0]]
    gradients = np.cross(cross[:,None,:],opposite)
    field = np.sum(gradients*distance[faces][...,None],axis=1)
    field /= np.maximum(1.e-16,np.sum(cross*cross,axis=1))[:,None]
    flow = np.zeros_like(points)
    for index in range(3):
        np.add.at(flow,faces[:,index],-field)
    flow = unit(flow-normals*np.sum(flow*normals,axis=1)[:,None])
    adjacency = csr_matrix((np.ones(len(a)),(a,b)),shape=network.shape)
    degree = np.maximum(1.,np.asarray(adjacency.sum(1)).ravel())
    for _ in range(4):
        flow = .42*flow+.58*(adjacency@flow)/degree[:,None]
        flow = unit(flow-normals*np.sum(flow*normals,axis=1)[:,None])

    return distance,flow,start


def comb_strands(points, faces, normals, rim, tie):
    """Paint narrow ridges along integrated shortest paths on the cap."""
    distance,flow,start = geodesic_flow(points,faces,normals,tie)
    if not np.isfinite(distance).all():
        u,v,_ = comb_field(points,normals,tie)
        pigment,relief = strand_field(u,v)
        return pigment,relief,flow
    boundary = np.unique(rim)
    seeds = []
    nearby = np.full(len(points),np.inf)
    start_index = boundary[int(np.argmax(distance[boundary]))]
    for _ in range(min(360,len(points))):
        seeds.append(start_index)
        nearby = np.minimum(nearby,np.linalg.norm(points-points[start_index],axis=1))
        start_index = int(np.argmax(nearby*(1.+.14*distance/max(.001,float(distance.max())))))
        if nearby[start_index]<.012:
            break

    surface = cKDTree(points)
    current = np.tile(points[seeds],(2,1))
    going = np.repeat([1.,-1.],len(seeds))
    sampled,paths = [],[]
    live = np.ones(len(current),dtype=bool)
    old = np.tile(distance[seeds],2)
    stride = .00085
    for _ in range(int(distance.max()/stride*1.4)+1):
        if not live.any():
            break
        index = np.flatnonzero(live)
        sampled.append(current[index].copy())
        paths.append(index)
        d,near = surface.query(current[index],k=6)
        weight = 1./np.maximum(.0004,d)**2
        weight /= weight.sum(1)[:,None]
        tangent = unit(np.sum(flow[near]*weight[...,None],axis=1))*going[index,None]
        step = current[index]+stride*tangent
        d,near = surface.query(step,k=6)
        weight = 1./np.maximum(.0004,d)**2
        weight /= weight.sum(1)[:,None]
        delta = step[:,None,:]-points[near]
        offset = np.sum(delta*normals[near],axis=2)
        current[index] = step-np.sum(normals[near]*(weight*offset)[...,None],axis=1)
        progress = np.sum(distance[near]*weight,axis=1)
        delta_progress = going[index]*(old[index]-progress)
        live[index] &= (progress>=.003)&(delta_progress>-.0007)&(d.min(1)<.004)
        # Stop trajectories that slide off the mesh near the hairline.
        live[index] &= np.linalg.norm(step-current[index],axis=1)<.002
        old[index] = progress

    # Use the closest point on a line, rather than a nearby sampled dot,
    # so the renderer sees continuous hair even at shallow angles.
    samples,paths = np.vstack(sampled),np.concatenate(paths)
    order = np.argsort(paths,kind="stable")
    same = paths[order[:-1]]==paths[order[1:]]
    a,b = order[:-1][same],order[1:][same]
    if not len(a):
        u,v,_ = comb_field(points,normals,tie)
        pigment,relief = strand_field(u,v)
        return pigment,relief,flow
    vectors = samples[b]-samples[a]
    search = cKDTree(.5*(samples[a]+samples[b]))
    _,near = search.query(points,k=min(12,len(vectors)))
    near = np.reshape(near,(len(points),-1))
    direction = vectors[near]
    delta = points[:,None,:]-samples[a[near]]
    t = np.clip(np.sum(delta*direction,axis=2)/np.maximum(1.e-12,np.sum(direction**2,axis=2)),0.,1.)
    clearance = np.linalg.norm(delta-t[...,None]*direction,axis=2)
    rng = np.random.default_rng(107)
    widths = rng.uniform(.00055,.0013,len(seeds))
    tone = rng.uniform(.18,.33,len(seeds))
    lane = paths[a[near]]%len(seeds)
    grooves = np.max(tone[lane]*np.exp(-.5*(clearance/widths[lane])**2),axis=1)
    near_tie = np.clip(np.linalg.norm(points-points[start],axis=1)/.010,0.,1.)
    pigment = .73-grooves*(.44+.56*near_tie)
    relief = np.clip((grooves-.12)/.31,0.,1.)**2
    return pigment,relief,flow


def strand_field(longitude, latitude):
    """Paint fine irregular gaps with only slow changes along a strand."""
    rng = np.random.default_rng(107)
    pitch = rng.uniform(.61,1.52,67)
    centers = np.cumsum(pitch)/sum(pitch)
    widths = rng.uniform(.24,.50,len(pitch))/len(pitch)
    weights = rng.uniform(.42,.86,len(pitch))
    bends = rng.uniform(-.0009,.0009,len(pitch))
    phase = (longitude+.0028*np.sin(2.*np.pi*(latitude*.64+longitude))
             +.0012*np.sin(2.*np.pi*(latitude*.41-2.*longitude))) % 1.
    nearest = np.searchsorted(centers,phase)
    lanes = (nearest[:,None]+np.arange(-3,3)) % len(centers)
    drift = bends[lanes]*np.sin(np.pi*latitude[:,None])
    delta = ((phase[:,None]-centers[lanes]-drift+.5) % 1.)-.5
    gaps = np.max(weights[lanes]*np.exp(-.5*(delta/widths[lanes])**2),axis=1)
    base = rng.uniform(.32,.86,33)
    broad = np.interp(phase,np.linspace(0.,1.,len(base)+1),np.r_[base,base[0]])
    pigment = np.clip(.87-.69*gaps+.17*(broad-.52),0.,1.)
    relief = np.clip((broad-.65)/.21,0.,1.)**2*(.55+.45*(1.-gaps))
    return pigment,relief


def labelled_palette(pictures, labels, fallback):
    """Sample only a shared distribution of colours, with the front twice."""
    values = []
    for angle,path in (pictures or {}).items():
        if angle not in labels:
            continue
        inside = ndimage.binary_erosion(labels[angle],iterations=3)
        with Image.open(path) as image:
            pixels = np.asarray(image.convert("RGB"))
        if inside.shape!=pixels.shape[:2] or inside.sum()<30:
            continue
        rgb = pixels[inside]
        rgb = rgb[np.linspace(0,len(rgb)-1,2048,dtype=int)].astype(float)
        values.extend([rgb]*(2 if angle=="000" else 1))
    if not values:
        dark,light = fallback
        return dark,(dark+light)*.5,light
    rgb = np.vstack(values)
    lightness = rgb @ [.2126,.7152,.0722]
    chroma = rgb-rgb.mean(1,keepdims=True)
    color = np.median(chroma,axis=0)
    valid = np.linalg.norm(chroma-color,axis=1)<=15.
    if valid.sum()>100:
        lightness = lightness[valid]
    levels = np.quantile(lightness,[.17,.53,.87])
    return tuple(np.clip(level+color,0.,255.) for level in levels)
