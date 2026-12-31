"""Release the waist into loose cloth without an abrupt hip ledge."""
import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates
from .ring_check import table


def blend(points, hips, skin=None):
    result = points.copy()
    centre = np.asarray(hips)[[0,2]]
    h = points[:,1]-hips[1]
    pick = np.flatnonzero(abs(h)<.15)
    if not len(pick):
        return result
    delta = points[pick][:,[0,2]]-centre
    levels = np.arange(-.15,.151,.005)
    radii, phase = table(h[pick],delta,levels,step=.005)
    # Bridge the press boundary from independent sections 60 mm either
    # side. Keep the larger skin support where a straight bridge would cut it.
    target = gaussian_filter1d(radii,2.,axis=0,mode="nearest")
    a,b = np.searchsorted(levels,[-.060,.060])
    target[a:b+1] = np.linspace(target[a],target[b],b-a+1)
    if skin is not None:
        support,_ = table(skin[pick,1]-hips[1],skin[pick][:,[0,2]]-centre,levels,step=.005)
        target = np.maximum(target,support+.006)
    target = gaussian_filter1d(target,2.,axis=0,mode="nearest")
    radius = map_coordinates(target,[(h[pick]+.15)/.005,phase],order=1,mode="grid-wrap")
    r = np.linalg.norm(delta,axis=1)
    mix = np.clip((.13-abs(h[pick]))/.06,0.,1.)
    mix *= np.clip((r-radius+.04)/.015,0.,1.)
    grow = (radius-r)*mix**2*(3.-2.*mix)
    result[np.ix_(pick,[0,2])] += delta*(grow/np.maximum(.001,r))[:,None]
    return result
