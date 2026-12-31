"""Set the exposed shoulder strap rails onto a fitted stiff mantle."""
import numpy as np
from scipy.ndimage import gaussian_filter

from ..skin_shell import unit


def sit_exposed_strap(mesh, mantle, *, hidden_front=False, clearance=.003):
    """Keep overlap branches below the plate and seat visible rails above it."""
    rows = mesh.vertices.reshape(-1,28,3)
    centre = rows.mean(axis=1)
    visible = rows[:,:14,1].max(axis=1)>mantle.bounds[0,1]-.02
    if hidden_front:
        start,stop = centre[:,1].argmax(),centre[:,1].argmin()
        visible &= (np.arange(len(rows))-start)%len(rows)>=(stop-start)%len(rows)
    choice = np.flatnonzero(visible)
    if not len(choice):
        return {"samples":0}
    normal = unit(rows[:,14:].mean(axis=1)-rows[:,:14].mean(axis=1))
    directions = np.repeat(normal[choice],14,axis=0)
    underside = rows[choice,:14].reshape(-1,3)
    location,ray,_ = mantle.ray.intersects_location(underside+.044*directions,
                                                    -directions,multiple_hits=False)
    gap = np.einsum("ij,ij->i",underside[ray]-location,directions[ray])
    hits = abs(gap)<.036
    ray,gap = ray[hits],gap[hits]
    row,col = choice[ray//14],ray%14
    change = np.zeros((len(rows),14))
    weight = np.zeros_like(change)
    change[row,col] = clearance-gap
    weight[row,col] = 1.
    mode = ("wrap" if len(rows)==320 else "nearest","nearest")
    soft = gaussian_filter(change,(2.,1.),mode=mode)
    influence = gaussian_filter(weight,(2.,1.),mode=mode)
    blended = np.where(influence>.05,soft/np.maximum(influence,.05),0.)
    blended *= influence.clip(0.,1.)*visible[:,None]
    # The surveyed rails keep the requested clearance even next to a curved rim.
    blended[row,col] = np.clip(blended[row,col],.0022-gap,.0038-gap)
    shift = normal[:,None,:]*blended[:,:,None]
    rows[:,:14] += shift
    rows[:,14:] += shift[:,::-1]
    mesh.vertices = rows.reshape(-1,3)
    gap += blended[row,col]
    return {"samples":len(gap),"minimum_mm":round(1000*float(gap.min(initial=.003)),2),
            "maximum_mm":round(1000*float(gap.max(initial=.003)),2)}
