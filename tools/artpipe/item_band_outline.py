"""Continue a marked band's two edges across an occluder."""
import cv2 as cv
import numpy as np


def fragments(visible, reference=0):
    count, labels, stats, _ = cv.connectedComponentsWithStats(visible.astype("uint8"))
    sizes = stats[1:count, cv.CC_STAT_AREA]
    limit = max(1, .02*max(reference,int(visible.sum())))
    major = 1+np.flatnonzero(sizes>=limit)
    return labels, major


def segments(labels, major, along, across):
    for label in major:
        take = labels==label
        x, y = along[take], across[take]
        xx,yy = x-x.mean(),y-y.mean()
        along_variance, across_variance = xx@xx, yy@yy
        angle = .5*np.arctan2(2*(xx@yy),along_variance-across_variance)
        if abs(angle)>np.deg2rad(22.5):
            continue
        columns = np.floor(x).astype(int)
        width = np.median(np.bincount(columns-columns.min())[np.unique(columns)-columns.min()])
        length = np.ptp(x)
        if length<max(4.,1.2*width):
            continue
        ends = []
        for end,direction in ((x.min(),-1),(x.max(),1)):
            inward = (end-x)*direction
            span = np.clip(width*.5,2.5,10.)
            near = (inward>=min(1.,length*.12))&(inward<=span+1.)
            if near.sum()<3:
                near = inward<=span
            low,high = np.quantile(y[near],[.06,.94])
            ends.append((end,low-.45,high+.45))
        yield ends


def corridors(visible, candidates, *, extend=False):
    """A bridge must meet compatible chords at both ends in its own direction."""
    labels, major = fragments(visible)
    if not len(major) or not candidates.any():
        return np.zeros_like(visible)
    vy,vx = np.where(visible)
    cy,cx = np.where(candidates)
    # Work on point lists so that examining profile directions does not
    # resample or move any of the marked pixels.
    component = labels[vy,vx]
    allowed = np.zeros(len(cx),dtype=bool)
    for angle in np.deg2rad(np.arange(0,180,15)):
        cosine,sine = np.cos(angle),np.sin(angle)
        along,across = vx*cosine+vy*sine, -vx*sine+vy*cosine
        forward,cross = cx*cosine+cy*sine,-cx*sine+cy*cosine
        strips = list(segments(component,major,along,across))
        for left,right in strips:
            if extend:
                for end,direction in ((left,-1),(right,1)):
                    x,lo,hi = end
                    travel = (forward-x)*direction
                    allowed |= (travel>=0)&(travel<=1.5*(hi-lo))&(cross>=lo-1)&(cross<=hi+1)
            for start,_ in strips:
                x0,lo0,hi0 = right
                x1,lo1,hi1 = start
                length = x1-x0
                thickness = min(hi0-lo0,hi1-lo1)
                shift = abs((lo1+hi1-lo0-hi0)*.5)
                if not (.5<length and thickness>=1.5 and
                        max(hi0-lo0,hi1-lo1)<=1.85*thickness and
                        shift<=min(.65*thickness,.32*length+.6)):
                    continue
                fraction = (forward-x0)/length
                lower = lo0+fraction*(lo1-lo0)
                upper = hi0+fraction*(hi1-hi0)
                allowed |= (fraction>=0)&(fraction<=1)&(cross>=lower+.5)&(cross<=upper-.5)
    result = np.zeros_like(visible)
    result[cy[allowed],cx[allowed]] = True
    return result


def without_scraps(visible, reference=0, contested=None):
    labels, major = fragments(visible,reference)
    if contested is not None and len(major)>1:
        sizes = np.bincount(labels.ravel())
        shared = np.bincount(labels[contested],minlength=len(sizes))
        unsure = (shared>=.90*sizes)&(sizes<.03*max(reference,visible.sum()))
        major = major[~unsure[major]]
    if not len(major):
        return visible
    main = np.isin(labels,major)
    scraps = visible&~main
    if not scraps.any():
        return visible
    supported = corridors(main,scraps,extend=True)
    return main|np.isin(labels,np.unique(labels[supported]))


def bounded_runs(visible, allowed, maximum_width):
    """Continue a narrow belt slit between two rows of observed leather."""
    x = np.arange(visible.shape[1])
    left = np.maximum.accumulate(np.where(visible,x,-1),axis=1)
    right = np.minimum.accumulate(np.where(visible,x,len(x))[:,::-1],axis=1)[:,::-1]
    span = (left>=0)&(right<len(x))&((right-left-1)<=maximum_width)
    return allowed&span


def continued_edges(visible, candidates, width):
    """Interpolate both edges through short gaps in a waist band's course."""
    row = np.arange(len(visible))[:,None]
    count = visible.sum(0)
    if not count.any():
        return np.zeros_like(visible)
    low = np.argmax(visible,axis=0)
    high = len(visible)-1-np.argmax(visible[::-1],axis=0)
    typical = np.median(count[count>0])
    good = (count>=.73*typical)&((high-low+1)<=1.55*np.maximum(count,1))
    columns = np.flatnonzero(good)
    if len(columns)<max(4.,.22*width):
        return np.zeros_like(visible)
    x = np.arange(len(count))
    left = np.maximum.accumulate(np.where(good,x,-1))
    right = np.minimum.accumulate(np.where(good,x,len(x))[::-1])[::-1]
    short = (left>=0)&(right<len(x))&((right-left)<=max(10.,.20*width))
    lower = np.interp(x,columns,low[columns])
    upper = np.interp(x,columns,high[columns])
    return candidates&~visible&short&(row>=np.ceil(lower))&(row<=np.floor(upper))
