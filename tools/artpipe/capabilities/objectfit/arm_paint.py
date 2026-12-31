"""Recover the straight drawing on a fitted bracer's existing UV islands."""
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image
from scipy import ndimage

from capabilities.retexture.raster import fill


def foreground(rgb):
    """Mask uniform sheet ground before using registered material labels."""
    border = np.concatenate((rgb[0], rgb[-1], rgb[:,0], rgb[:,-1]))
    base = np.median(border, axis=0)
    if np.median(np.max(np.abs(border-base),axis=1)) >= 5:
        return np.ones(rgb.shape[:2], bool)
    return np.max(np.abs(rgb-base),axis=2)>8


def sheet_targets(views, *, distribution=False):
    values = {}
    for angle,entry in views.items():
        with Image.open(entry["picture"]) as page:
            rgb = np.array(page.convert('RGB'))
            image = cv.cvtColor(rgb.astype('f')/255, cv.COLOR_RGB2Lab)
            seen = foreground(rgb) if entry.get("mask", entry["picture"]) != entry["picture"] else True
        for name,path in entry['zones'].items():
            with Image.open(path) as mark:
                mask = np.array(mark.convert("L"))>127
            # A single-material placed object may be centred or mirrored.
            # Its sheet cut records the actual stride and both members.
            cut = Path(path).with_name(f"seen_{angle}.png")
            if len(entry["zones"]) == 1 and cut.is_file():
                with Image.open(cut) as page:
                    if "A" in page.getbands() and page.size == mask.shape[::-1]:
                        mask = np.asarray(page.getchannel("A")) > 127
            inside = ndimage.binary_erosion(mask, iterations=2)
            pixels = image[inside & seen]
            if len(pixels) < inside.sum() / 2:
                continue
            if len(pixels)<24:
                continue
            lo,hi = np.percentile(pixels[:,0],[75,95])
            lit = pixels[(pixels[:,0]>=lo)&(pixels[:,0]<=hi)]
            if len(lit):
                middle = (np.median(lit,axis=0)+np.median(pixels,axis=0))*0.5
                if distribution:
                    centre = (lit.mean(axis=0)+np.median(pixels,axis=0))*.5
                    middle = np.r_[centre, lo, np.percentile(pixels[:,0],90)]
                values.setdefault(name,[]).append(middle)
    return {k:np.average(group,axis=0) for k,group in values.items()}


def edge_density(rgb, mask):
    valid = ndimage.binary_erosion(mask,iterations=3)
    if valid.sum()<80:
        return None
    grey = cv.cvtColor(rgb,cv.COLOR_RGB2GRAY)
    edges = cv.Canny(cv.GaussianBlur(grey,(3,3),.65),35,75)
    return np.mean(edges[valid]>0)


def registered_profile(entry, angle, member, drawing, split, keys, targets, height, side):
    """Retain sheet detail if straightening invented or lost an entire pattern."""
    mask = [cv.imread(str(entry['zones'][name]),0)>127 for name in keys]
    regions,n = ndimage.label(mask[0]|mask[1])
    pieces = [i for i,v in enumerate(np.bincount(regions.ravel())) if i and v>.18*(regions>0).sum()]
    if not pieces or len(pieces)>2:
        return None
    if len(pieces)==2:
        xsign = member*np.cos(np.radians(int(angle)))
        if abs(xsign)<.5:
            return None
        pieces.sort(key=lambda i:np.where(regions==i)[1].mean())
        pieces = [pieces[int(xsign>0)]]
    part = regions==pieces[0]
    masks = [zone&part for zone in mask]
    if min(m.sum() for m in masks)<.12*part.sum():
        return None
    y,x = np.where(part)
    crop_box = np.s_[max(0,y.min()-4):y.max()+5,max(0,x.min()-4):x.max()+5]
    masks = [m[crop_box] for m in masks]
    part = part[crop_box]
    with Image.open(entry['picture']) as page:
        sheet = np.asarray(page.convert("RGB"))[crop_box]
    # Compare line coverage at native resolution, away from the outline.
    y,x = np.where(part)
    h,w = np.ptp(y)+1,np.ptp(x)+1
    if h<24 or w<12:
        return None
    slope = np.polyfit(y,x,1)[0]
    choice = False
    for i,m in enumerate(masks):
        native = edge_density(sheet,m)
        crop = drawing[:split] if not i else drawing[split:]
        ref = cv.resize(crop,(int(w),int(round(h*len(crop)/len(drawing)))),interpolation=cv.INTER_AREA)
        straight = edge_density(ref[:,:,:3],ref[:,:,3]>200)
        if native is not None and straight is not None:
            choice |= max(native,straight) >= 2*max(.01,min(native,straight))
    if not choice:
        return None
    # Follow the taper and curved upper/lower edge in each registered zone.
    out = np.empty((len(height),3))
    lab = cv.cvtColor(sheet.astype("f")/255,cv.COLOR_RGB2Lab)
    bounds = [0,split/len(drawing),1]
    for i,m in enumerate(masks):
        start,end = bounds[i:i+2]
        keep = (height>=start)&(height<end if i==0 else height<=end)
        y,x = np.where(m)
        col = x-slope*y
        low,high = np.percentile(col,[2,98])
        u = (col-low)/(high-low)
        # First trace the two arcs in slant-corrected columns, then interpolate across rows.
        samples = np.linspace(0,1,41)
        window = [y[abs(u-t)<.05] for t in samples]
        if not all(len(v) for v in window):
            return None
        t = .5 + .46*side[keep]
        top,base = (np.interp(t,samples,[fn(v) for v in window]) for fn in (np.min,np.max))
        row = top+2+(base-top-4)*(height[keep]-start)/(end-start)
        column = low+t*(high-low)+slope*row
        interior = ndimage.binary_erosion(m)
        if not interior.any():
            return None
        nearest = ndimage.distance_transform_edt(~interior,return_indices=True,return_distances=False)
        coords = np.array([row,column])
        clean = lab[tuple(nearest)]
        pixels = np.column_stack([ndimage.map_coordinates(clean[:,:,c],coords,order=1) for c in range(3)])
        out[keep] = targets[keys[i]]+(pixels-np.median(lab[m],axis=0))
    return out


def profile(image, height, side, targets, registered=None):
    """Read a single drawing along its transverse sections."""
    y,x = np.where(image[:,:,3]>200)
    if len(y)<24 or np.ptp(y)<24:
        return None
    top,bottom = y.min(),y.max()
    rows = np.arange(top,bottom+1)
    inside = image[top:bottom+1,:,3]>200
    if not inside.any(axis=1).all():
        return None
    left = inside.argmax(axis=1)
    right = inside.shape[1]-1-inside[:,::-1].argmax(axis=1)
    middle = (left+right)/2
    radius = (right-left)/2
    lab = cv.cvtColor(image[:,:,:3].astype('f')/255,cv.COLOR_RGB2Lab)
    # Locate a full-width material transition from the two measured colours.
    keys = list(targets)
    if len(keys)==2:
        means = np.column_stack([ndimage.mean(lab[y,x,c], y, rows) for c in range(3)])
        first,second = (np.mean(means[s],axis=0) for s in (slice(3,len(rows)//6),slice(-len(rows)//6,-3)))
        direction = first-second
        if (targets[keys[0]]-targets[keys[1]])@direction<0:
            keys.reverse()
        labels = (means-(first+second)/2)@direction
        boundary = np.argmax(np.cumsum(labels))
        if .10*len(rows)<boundary<.9*len(rows):
            if registered:
                crop = image[top:bottom+1,x.min():x.max()+1]
                direct = registered_profile(*registered,crop,boundary,keys,targets,height,side)
                if direct is not None:
                    return direct
            for group,name in zip((rows[:boundary],rows[boundary:]),keys):
                pixels = lab[group]
                tone = np.median(pixels[image[group,:,3]>200],axis=0)
                pixels = targets[name]+(pixels-tone)
                lab[group] = pixels
        else:
            return None
    # An outline-width low pass in the source avoids pixel-wide aliasing
    # of engraving after the reduction to the sheet scale.
    lab = cv.GaussianBlur(lab,(0,0),max(.5,len(rows)/560))
    row = height*(bottom-top)
    u = np.interp(row,rows-top,middle)+np.interp(row,rows-top,radius)*side
    coords = np.array([top+row,u])
    return np.column_stack([ndimage.map_coordinates(lab[:,:,c],coords,order=1) for c in range(3)])


def rebuild(data,index,axis,views,atlas):
    if set(views)!={"000","090","180","270"} or axis is None:
        return None
    paths = {a:Path(e["mask"]).parent/"_straight"/(a+".png") for a,e in views.items()}
    if not all(p.is_file() for p in paths.values()):
        return None
    targets = sheet_targets(views)
    if len(targets)!=2:
        return None
    selected = data['native_face_owner']==index
    if not selected.any():
        return None
    tri = data['points'][data['faces'][selected]]
    uv = data['face_uv'][selected]
    height,width = atlas.shape[:2]
    faces,bary,_ = fill(uv*[width,-height]+[0,height],(width,height))
    hit = faces>=0
    if not hit.any():
        return None
    points = (tri[faces[hit]]*bary[hit,:,None]).sum(axis=1)
    axis = np.asarray(axis)
    right = np.cross(axis,[0.,0.,1.])
    if np.linalg.norm(right)<1e-5:
        return None
    right /= np.linalg.norm(right)
    forward = np.cross(right,axis)
    along = points@axis
    low,high = np.percentile(along,[.1,99.9])
    if high-low<1e-5:
        return None
    h = np.clip((high-along)/(high-low),0,1)
    cross = points@np.stack([right,forward]).T
    centers = []
    for v in np.linspace(0,1,21):
        band = cross[np.abs(h-v)<.065]
        if not len(band):
            return None
        centers.append(np.percentile(band,[2,98],axis=0).mean(axis=0))
    centers = ndimage.gaussian_filter1d(centers,2,axis=0)
    x,z = cross.T-np.vstack([np.interp(h,np.linspace(0,1,len(centers)),c) for c in centers.T])
    theta = np.arctan2(x,z)

    total = np.zeros(len(h))
    result = np.zeros((len(h),3))
    for angle,path in paths.items():
        with Image.open(path) as source:
            image = np.asarray(source.convert('RGBA'))
        local = theta-np.radians(int(angle))
        gain = np.clip((np.cos(local)-.59)/.22,0,1)
        keep = gain>0
        source = profile(image,h[keep],np.sin(local[keep]),targets,
                         (views[angle],angle,np.sign(points[:,0].mean())))
        if source is None:
            return None
        result[keep] += gain[keep,None]*source
        total += gain
    pixels = result/total[:,None]
    rgb = cv.cvtColor(pixels.astype('f')[None],cv.COLOR_Lab2RGB)[0]
    painted = np.zeros_like(atlas)
    painted[hit] = np.rint(255*rgb).clip(0,255)
    nearest = ndimage.distance_transform_edt(~hit,return_indices=True,return_distances=False)
    return painted[tuple(nearest)], targets
