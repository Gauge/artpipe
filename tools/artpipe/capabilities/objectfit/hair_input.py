"""Read a compact topknot from the neck in its registered silhouette."""
import numpy as np
from scipy import ndimage
from scipy.signal import find_peaks


def topknot_cut(mask):
    rows,cols = np.where(mask)
    start,end = rows.min(),rows.max()
    width = ndimage.gaussian_filter1d(mask.sum(axis=1).astype(float),2.)
    peaks,_ = find_peaks(-width,prominence=.095*width.max())
    span = end-start
    checks = peaks[(peaks>start+.18*span)&(peaks<start+.56*span)]
    for row in checks:
        above = width[start:row].max(initial=0.)
        below = width[row:end].max(initial=0.)
        if width[row] < .72*min(above,below) and below>above*1.13:
            return int(row)
    return None


def row_measure(mask, row):
    if not mask[row].any():
        occupied = np.flatnonzero(mask.any(axis=1))
        row = int(occupied[np.abs(occupied-row).argmin()])
    x = np.flatnonzero(mask[row])
    return [float((x[0]+x[-1])*.5),float(row),float(x[-1]-x[0]+1)]


def infer_topknot(masks):
    """Use front or back plus side proportions, leaving ordinary caps intact."""
    cardinal = {k:m for k,m in masks.items() if k in {"000","090","180","270"}}
    cuts = {angle:topknot_cut(mask) for angle,mask in cardinal.items()}
    views = {angle:cut for angle,cut in cuts.items() if cut is not None}
    valid = bool(views.keys()&{"000","180"} and views.keys()&{"090","270"})
    cap,locks = dict(masks),{}
    if valid:
        paths = {}
        for angle,cut in views.items():
            mask = masks[angle]
            top = int(np.where(mask)[0].min())
            stations = np.linspace(cut+2,top+2,8).round().astype(int)
            paths[angle] = [row_measure(mask,row) for row in stations]
            cap[angle] = mask.copy()
            cap[angle][:cut] = False
        locks["topknot"] = {"style":"ball","views":paths,"height_view":"000" if "000" in paths else "180"}
    front = cap["000"]
    lo,hi = np.where(front)[0][[0,-1]]
    upper = row_measure(front,int(lo+.20*(hi-lo)))
    lower = row_measure(front,int(lo+.44*(hi-lo)))
    line = {"combing":"part","part":{"000":[upper[:2],lower[:2]]},"locks":locks}
    return cap,line
