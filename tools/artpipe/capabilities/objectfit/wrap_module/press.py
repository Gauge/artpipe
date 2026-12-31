"""Fit the covered layer into the room left by a fitted outer shell."""

import numpy as np
from scipy.spatial import cKDTree
import trimesh

from ..skin_shell import unit
from .stiff_collar import closest_support


def skin_frame(body, points):
    """Sample a continuous normal field across the triangulated skin."""
    contact, _, triangles = closest_support(body, points)
    faces = body.faces[triangles]
    weights = trimesh.triangles.points_to_barycentric(body.vertices[faces], contact)
    normal = unit((body.vertex_normals[faces]*weights[:,:,None]).sum(axis=1))
    height = np.einsum("ij,ij->i",points-contact,normal)
    return points-height[:,None]*normal, normal, height


def extend_lining(upper, width):
    """Extend the open lining in its tangent plane for the protected overlap."""
    if not width:
        return upper
    edges = trimesh.geometry.faces_to_edges(upper.faces)
    counts = np.bincount(upper.edges_unique_inverse)
    index = np.flatnonzero(counts[upper.edges_unique_inverse]==1)
    if not len(index):
        return upper
    boundary = edges[index]
    vertices = np.asarray(upper.vertices)
    a,b = vertices[boundary].transpose(1,0,2)
    normal = upper.face_normals[index//3]
    out = unit(np.cross(b-a,normal))
    rim = np.zeros_like(vertices)
    np.add.at(rim,boundary[:,0],out)
    np.add.at(rim,boundary[:,1],out)
    use = np.unique(boundary)
    offset = np.full(len(vertices),-1,dtype=int)
    offset[use] = len(vertices)+np.arange(len(use))
    first,last = boundary.T
    strips = np.vstack((np.c_[last,first,offset[first]],np.c_[last,offset[first],offset[last]]))
    return trimesh.Trimesh(np.vstack((vertices,vertices[use]+width*unit(rim[use]))),
                           np.vstack((upper.faces,strips)),process=False)


def plate_roof(upper, origins, normals, reach, gap):
    """Find the first opposing surface along each outward skin line."""
    roof = np.full(len(origins),np.inf)
    for start in range(0,len(origins),96):
        points = origins[start:start+96]
        direction = normals[start:start+96]
        hits, rays, triangles = upper.ray.intersects_location(points,direction,multiple_hits=True)
        if not len(hits):
            continue
        station = np.einsum("ij,ij->i",hits-points[rays],direction[rays])
        # An open lining can have either winding. For a solid, taking the
        # first hit from the skin automatically measures its inside surface.
        facing = abs(np.einsum("ij,ij->i",upper.face_normals[triangles],direction[rays]))
        eligible = (station>=0.)&(station<=reach)&(facing>.15)
        ceilings = station[eligible]-gap/np.maximum(.30,facing[eligible])
        np.minimum.at(roof,start+rays[eligible],ceilings)
    return roof


def smooth_pressure(origins, normals, required, core, sigma, feather):
    """Extend pressure on the same side of the body, with a soft exterior fade."""
    if not core.any():
        return np.zeros(len(origins))
    # Uniform spatial samples prevent very dense seams from dominating the field.
    sample_points = origins[core]
    cells = np.floor(sample_points/.006).astype(int)
    _, samples = np.unique(cells,axis=0,return_index=True)
    source = np.flatnonzero(core)[samples]
    tree = cKDTree(origins[source])
    result = np.zeros(len(origins))
    for start in range(0,len(origins),2000):
        block = slice(start,min(start+2000,len(origins)))
        distance, index = tree.query(origins[block],k=min(96,len(source)),distance_upper_bound=feather)
        distance,index = distance.reshape(len(origins[block]),-1),index.reshape(len(origins[block]),-1)
        valid = index<len(source)
        nearest = source[np.minimum(index,len(source)-1)]
        alignment = np.einsum("ijk,ik->ij",normals[nearest],normals[block])
        same = valid&(alignment>.65)
        proximity = np.where(same,distance,np.inf).min(axis=1)
        weights = np.where(same,np.exp(-.5*(distance/sigma)**2),0.)
        displacement = (weights*required[nearest]).sum(axis=1)/np.maximum(weights.sum(axis=1),1.e-12)
        fade = np.clip(1.-proximity/feather,0.,1.)
        result[block] = displacement*fade**2*(3.-2.*fade)
    # The Gaussian fades empty space. The actual roof still sets the hard
    # bound wherever a skin line reaches the underside.
    return np.maximum(result,required)


def keep_skin_clear(body, points, normals, amount, skin_gap):
    """Protect the nearest skin face after moving around a curved joint."""
    moved = np.flatnonzero(amount>1.e-6)
    for _ in range(3):
        if not len(moved):
            break
        fitted = points[moved]-amount[moved,None]*normals[moved]
        contact, _, face = closest_support(body,fitted)
        facing = body.face_normals[face]
        clearance = np.einsum("ij,ij->i",fitted-contact,facing)
        misses = clearance<skin_gap-1.e-6
        if not misses.any():
            break
        rate = np.einsum("ij,ij->i",normals[moved],facing)
        restore = np.maximum(0.,skin_gap-clearance)/np.maximum(rate,1.e-6)
        amount[moved] = np.maximum(0.,amount[moved]-restore)
        moved = moved[misses&(amount[moved]>1.e-6)]
    return amount


def fixed_shell_intersections(upper, points, normals, limit):
    """Measure local shell protrusion without crossing an opening to a far wall."""
    closest,distance,triangles = closest_support(upper,points)
    face_normal = upper.face_normals[triangles]
    alignment = np.einsum("ij,ij->i",normals,face_normal)
    signed = np.einsum("ij,ij->i",points-closest,face_normal)
    on_outer_wall = (alignment>.35)&(signed>1.e-6)
    outer = np.where(on_outer_wall,-distance,np.inf)
    lining = np.where(on_outer_wall,-signed/np.maximum(alignment,.35),np.inf)
    # A local ray can find an explicit inner wall. A hit across an opening
    # or on the far wall belongs to a different part of the shell.
    shallow = np.flatnonzero(on_outer_wall&(distance<=limit))
    reach = 3.*limit
    for start in range(0,len(shallow),128):
        ids = shallow[start:start+128]
        p,n = points[ids],normals[ids]
        hit,rows,face = upper.ray.intersects_location(p-reach*n,n,multiple_hits=True)
        if not len(rows):
            continue
        offsets = np.einsum("ij,ij->i",hit-p[rows],n[rows])
        facing = np.einsum("ij,ij->i",upper.face_normals[face],n[rows])
        valid = (offsets>=-reach)&(offsets<=.002)&(abs(facing)>.20)
        for row in np.unique(rows[valid]):
            own = valid&(rows==row)
            exits = offsets[own&(facing>0.)]
            if not len(exits):
                continue
            surface = lining[ids[row]]
            front = exits[np.argmin(abs(exits-surface))]
            if abs(front-surface)>.004:
                continue
            entries = offsets[own&(facing<0.)&(offsets<front-1.e-5)]
            lining[ids[row]] = max(entries,default=front)
    return outer,lining


def press_fixed_shell(lower, upper, body, *, gap, limit, protected, metrology, eligible_vertices):
    points = np.asarray(lower.vertices)
    lo,hi = upper.bounds
    candidate = ((points>=lo-.12)&(points<=hi+.12)).all(axis=1)
    if eligible_vertices is not None:
        candidate &= np.asarray(eligible_vertices,dtype=bool)
    ids = np.flatnonzero(candidate)
    fitted = lower.copy()
    if not len(ids):
        return fitted,{"pressed_vertices":0,"maximum_press_mm":0.,"over_limit_vertices":0}
    local = points[ids]
    if lower is body:
        normals = lower.vertex_normals[ids]
    else:
        _,normals,_ = skin_frame(body,local)
    outer,lining = fixed_shell_intersections(upper,local,normals,limit)
    crossing = np.where(outer<0.,np.maximum(0.,-lining),0.)
    too_deep = (crossing>limit+1.e-7)|(-outer>limit+1.e-7)
    keep = np.zeros(len(ids),dtype=bool) if protected is None else np.asarray(protected,dtype=bool)[ids]
    eligible = (crossing>0.)&~too_deep&~keep
    move = np.where(eligible,np.maximum(0.,gap-lining),0.)
    # Never spread pressure into a deeper crossing, a visible neck, or a
    # vertex with no shell overhead. At the pressure boundary keep the shell
    # clearance as a lower bound.
    amount = smooth_pressure(local,normals,move,move>0.,.012,.020)
    amount = np.where(eligible,np.minimum(amount,limit+gap),0.)
    displaced = points.copy()
    displaced[ids] -= amount[:,None]*normals
    fitted.vertices = displaced
    if metrology is not None:
        metrology.update(indices=ids,outer=outer,lining=lining,pressure=amount,protected=keep,over_limit=too_deep)
    return fitted,{"pressed_vertices":int((amount>1.e-6).sum()),
                   "maximum_press_mm":round(float(amount.max(initial=0.))*1000.,2),
                   "over_limit_vertices":int(too_deep.sum()),
                   "maximum_crossing_mm":round(float(np.maximum(0.,-outer).max(initial=0.))*1000.,2),
                   "maximum_lining_move_mm":round(float(crossing.max(initial=0.))*1000.,2),
                   "protected_vertices":int((keep&(crossing>0.)).sum())}


def press_under(lower, upper, body, *, gap=.003, skin_gap=.002, sigma=.025,
                rim_overlap=.015, feather=.060, max_penetration=None, protected=None, metrology=None, eligible_vertices=None):
    """Press a lower mesh along the skin normals while retaining its topology and UVs.

    The upper mesh can be a closed shell or its open lining. Distances are
    metres. The returned diagnostics distinguish a skin-limited fit from an
    unoccupied point beyond the pressing field.
    """
    if not 0.<=rim_overlap<feather or sigma<=0. or min(gap,skin_gap)<0.:
        raise ValueError("Pressing needs nonnegative clearances and a valid rim fade")
    if max_penetration is not None:
        if not np.isfinite(max_penetration) or max_penetration<=0.:
            raise ValueError("The fixed shell needs a positive press limit in metres")
        return press_fixed_shell(lower,upper,body,gap=gap,limit=max_penetration,
                                 protected=protected,metrology=metrology,eligible_vertices=eligible_vertices)
    fitted = lower.copy()
    points = np.asarray(lower.vertices)
    lo,hi = upper.bounds
    local = ((points>=lo-feather-.025)&(points<=hi+feather+.025)).all(axis=1)
    if not local.any():
        return fitted,{"pressed_vertices":0,"maximum_press_mm":0.,"skin_limited":0}
    unique,index = np.unique(points[local],return_inverse=True,axis=0)
    origins,normals,height = skin_frame(body,unique)
    reach = max(.100,float(height.max(initial=0.))+.015)
    extended = extend_lining(upper,rim_overlap)
    roof = plate_roof(extended,origins,normals,reach,gap)
    core = np.isfinite(roof)&(roof>=-.025)
    required = np.where(core,np.maximum(0.,height-roof),0.)
    fade = feather if extended is upper else feather-rim_overlap
    amount = smooth_pressure(origins,normals,required,core,sigma,fade)
    amount = np.minimum(amount,np.maximum(0.,height-skin_gap))
    amount = keep_skin_clear(body,unique,normals,amount,skin_gap)
    vertices = points.copy()
    vertices[local] = (unique-amount[:,None]*normals)[index]
    fitted.vertices = vertices
    deficit = core&(required>amount+.0001)
    return fitted,{"pressed_vertices":int(np.count_nonzero(amount[index]>1.e-6)),
                   "maximum_press_mm":round(float(amount.max(initial=0.))*1000.,2),
                   "skin_limited":int(np.count_nonzero(deficit[index])),
                   "covered_vertices":int(np.count_nonzero(core[index]))}


def collar_foot(upper_rim, collar, *, approach=.030, blend=.008):
    """Weight the collar foot below the nearest neck rim, in +Y-up space."""
    points = np.asarray(collar.vertices)
    rim = np.asarray(upper_rim)
    near = cKDTree(points).query(rim)[0] <= approach
    if not near.any():
        return np.zeros(len(points))
    edge = rim[near]
    nearest = cKDTree(edge[:,[0,2]]).query(points[:,[0,2]])[1]
    lower = np.clip((edge[nearest,1]-points[:,1])/blend,0.,1.)
    return lower**2*(3.-2.*lower)
