"""Trace hair guides from the calibrated labels produced by step 2."""
import argparse
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from skimage.morphology import skeletonize

from .hair_input import topknot_cut

ANGLES = ("000","045","090","135","180","225","270","315")
SIDES = ("090","270")


def binary(path,size):
    with Image.open(path) as image:
        if image.size!=tuple(size):
            raise ValueError(f"{path}: expected the calibrated canvas {tuple(size)}")
        channel = image.getchannel("A") if image.mode=="RGBA" and image.getextrema()[-1][0]<255 else image.convert("L")
        return np.asarray(channel)>=128


def ordered_views(camera):
    camera = dict(camera)
    camera["image_size"] = camera.get("image_size",camera.get("picture_size"))
    camera["views"] = {f"{int(a):03d}":view for a,view in camera["views"].items()}
    return camera


def first_file(paths):
    return next((path for path in paths if path.is_file()),None)


def drawing_path(root,angle):
    return first_file((root/"1-sheet"/f"view_{angle}.png",root.parent/f"view_{angle}.png"))


def load_labels(root, key, size, hair_labels=None, ear_labels=None, angles=ANGLES):
    layers = root/"2-layers"
    work = layers/"_work"
    base = root/"3-base"
    hair,ears,paths,ear_paths = {},{},{},{}
    for angle in angles:
        obj = layers/key/f"object_{angle}.png"
        candidates = [
            work/"00-dressed"/"labels"/angle/f"{key}.png",
            work/"auto"/"2-layers"/"_work"/"00-dressed"/"labels"/angle/f"{key}.png",
            layers/key/"labels"/angle/f"{key}.png",
            obj,
        ]
        if hair_labels is not None:
            candidates.insert(0,hair_labels/angle/"hair.png")
        source = first_file(candidates)
        if source is not None:
            mask = binary(source,size)
            if mask.any():
                hair[angle],paths[angle] = mask,str(source)
        candidates = [base/"labels"/angle/"ear.png",base/"labels"/angle/"ears.png",
                      base/f"ear_{angle}.png",base/"_work"/"labels"/angle/"ear.png",
                      work/"bald"/"labels"/angle/"ear.png"]
        if ear_labels is not None:
            candidates.insert(0,ear_labels/angle/"ear.png")
        source = first_file(candidates)
        if source is not None:
            ears[angle],ear_paths[angle] = binary(source,size),str(source)
    if "000" not in hair:
        raise ValueError(f"{key}: step 2 needs a front hair label or a transparent placed cut")
    return hair,ears,{"hair":paths,"ears":ear_paths}



def face_labels(root, angles, size):
    layers = root/"2-layers"
    work = layers/"_work"
    faces, paths = {}, {}
    for angle in angles:
        source = first_file((work/"00-dressed"/"labels"/angle/"face.png",
                             work/"auto"/"2-layers"/"_work"/"00-dressed"/"labels"/angle/"face.png",
                             layers/"hair"/"labels"/angle/"face.png"))
        if source is not None:
            faces[angle], paths[angle] = binary(source,size), str(source)
    return faces,paths


def coverage_labels(hair, faces, ears, line, cap):
    """Use the source label above the tie, with the same target for both fits."""
    locks = line.get("locks",{}).values()
    tail = next((lock for lock in locks if lock.get("hang_on_back")),None)
    views = tail["views"] if tail else {}
    masks = {}
    for angle, mask in hair.items():
        if angle in views:
            mask = mask&(np.arange(mask.shape[0])[:,None]<=views[angle][0][1])
        elif tail and angle in cap:
            mask = mask&(np.arange(mask.shape[0])[:,None]<=bounds(cap[angle])[3])
        elif tail:
            continue
        shape = {"hair":mask}
        if angle in faces:
            shape["face"] = faces[angle]
        if angle in ears:
            shape["ear"] = ears[angle]
        negative = np.logical_or.reduce([shape[name] for name in ("face","ear") if name in shape]) if len(shape)>1 else None
        if negative is not None:
            shape["face_and_ear"] = negative
        masks[angle] = shape
    return masks


def polygons(mask):
    """Keep the full foreground of a label, including independent ears."""
    contours,_ = cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for contour in contours:
        p = contour.reshape(-1,2)
        if len(p)<3:
            x0,y0 = p.min(axis=0)
            x1,y1 = p.max(axis=0)
            p = [[x0,y0],[x1,y0],[x1,y1],[x0,y1]]
        out.append(np.asarray(p).tolist())
    return out


def largest(mask):
    ids,count = ndimage.label(mask,np.ones((3,3),dtype=bool))
    if not count:
        return np.zeros_like(mask)
    size = np.bincount(ids.ravel())
    size[0] = 0
    return ids==np.argmax(size)


def bounds(mask):
    y,x = np.where(mask)
    return int(x.min()),int(y.min()),int(x.max()),int(y.max())


def spans(mask):
    return mask.sum(axis=1)


def scale_of(front):
    x0,y0,x1,y1 = bounds(front)
    width = x1-x0+1
    early = spans(front)[y0:min(y1+1,y0+round(.5*width))]
    return y0,float(max(18.,np.quantile(early[early>0],.76))),.5*(x0+x1)


def side_tips(mask, angle, head_width):
    """Select the hanging rear branch without any face-side wisps."""
    x0,y0,x1,y1 = bounds(mask)
    width = x1-x0
    rear = x1 if angle in {"045","090","135"} else x0
    toward = 1 if rear==x1 else -1
    cols = np.arange(mask.shape[1])
    candidate = mask&((rear-cols)*toward<=max(.49*width,.31*head_width))[None,:]
    keep = np.arange(mask.shape[0])[:,None]>=y0+.33*head_width
    return largest(candidate&keep)


def medial_path(mask, root_hint, tip="lower"):
    """Trace the connected skeleton between a proximal seed and its far end."""
    mask = largest(mask)
    if mask.sum()<14:
        return None
    x0,y0,x1,y1 = bounds(mask)
    box = mask[y0:y1+1,x0:x1+1].copy()
    thin = skeletonize(box)
    y,x = np.where(thin)
    if len(x)<3:
        return None
    nodes = np.c_[x+x0,y+y0]
    ids = np.full(box.shape,-1,dtype=int)
    ids[y,x] = np.arange(len(x))
    starts,ends,cost = [],[],[]
    for dx,dy in ((1,0),(0,1),(1,1),(-1,1)):
        nx,ny = x+dx,y+dy
        live = (nx>=0)&(ny>=0)&(nx<box.shape[1])&(ny<box.shape[0])
        pos = np.flatnonzero(live)
        to = ids[ny[pos],nx[pos]]
        use = to>=0
        starts.extend(pos[use]); ends.extend(to[use]); cost.extend(np.full(use.sum(),np.hypot(dx,dy)))
    graph = csr_matrix((cost,(starts,ends)),shape=(len(nodes),len(nodes)))
    radius = ndimage.distance_transform_edt(box)[y,x]
    root = int(np.argmin(np.linalg.norm(nodes-root_hint,axis=1)-.30*radius))
    distances,prev = dijkstra(graph,directed=False,indices=root,return_predecessors=True)
    viable = np.flatnonzero(np.isfinite(distances))
    if len(viable)<3:
        return None
    drift = nodes[viable,1] if tip=="lower" else -nodes[viable,1]
    end = viable[np.argmax(drift+.018*distances[viable])]
    route = [end]
    while route[-1]!=root:
        route.append(int(prev[route[-1]]))
    route = route[::-1]
    points = nodes[route].astype(float)
    widths = radius[route]*2.
    # A medial endpoint is inset from a rounded tip. End on the visible
    # terminal row of the same branch, leaving separate tips in other views.
    end_row = y1 if tip=="lower" else y0
    edge = np.flatnonzero(mask[end_row])
    points = np.vstack((points,[np.median(edge),end_row]))
    widths = np.r_[widths,max(1.,min(float(len(edge)),widths[-1]))]
    return np.column_stack((points,widths))


def samples(path,count=9, *, by_height=True):
    if path is None or len(path)<3:
        return None
    delta = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(path[:,:2],axis=0),axis=1))]
    sample_at = np.linspace(0.,delta[-1],count)
    if by_height and abs(path[-1,1]-path[0,1])>.55*delta[-1]:
        values = path if path[-1,1]>=path[0,1] else path[::-1]
        y,index = np.unique(values[:,1],return_index=True)
        if len(y)>2:
            rows = np.linspace(path[0,1],path[-1,1],count)
            return np.c_[np.interp(rows,y,values[index,0]),rows,np.interp(rows,y,values[index,2])].round(2).tolist()
    return np.column_stack([np.interp(sample_at,delta,path[:,i]) for i in range(3)]).round(2).tolist()


def fronthair(mask,top,width,center,braided=False):
    y,x = np.indices(mask.shape)
    floor = top+(.93 if braided else .60)*width
    tracks = {}
    for side,part in (("right",x<center),("left",x>=center)):
        shape = largest(mask&part&(y>=floor))
        if shape.sum()<.027*width*width:
            continue
        left,start,right,end = bounds(shape)
        if end-start<(.55 if braided else .34)*width:
            continue
        start_cols = np.flatnonzero(shape[start:min(end+1,start+6)].any(0))
        track = medial_path(shape,[np.median(start_cols),start])
        if track is not None:
            tracks[side] = track
    return tracks


def topology(hair, width, answer, face=None):
    """Classify the outline before optionally resolving braid count visually."""
    cuts = {a:topknot_cut(m) for a,m in hair.items() if a in ("000","090","180","270")}
    tall = {a:(bounds(m)[3]-bounds(m)[1])/width for a,m in hair.items() if a in SIDES or a=="180"}
    long = sum(value>2.0 for value in tall.values())>=2
    x0,top,x1,bottom = bounds(hair["000"])
    wide_sides = sum((bounds(hair[a])[2]-bounds(hair[a])[0])>1.39*(x1-x0)
                     for a in SIDES if a in hair)
    strong_knot = sum(v is not None for v in cuts.values())>=2 or not long and wide_sides==2
    shape = "cap"
    if strong_knot:
        shape = "knot"
    elif long:
        shape = "loose"
        rear = hair.get("180")
        if rear is not None:
            y0,y1 = bounds(rear)[1::2]
            size = spans(rear)
            lower = size[int(y0+.68*(y1-y0)):int(y0+.83*(y1-y0))]
            upper = size[int(y0+.39*(y1-y0)):int(y0+.56*(y1-y0))]
            if upper.size and lower.size and np.median(lower)<.76*np.median(upper):
                shape = "tied"
    front = fronthair(hair["000"],top,width,.5*(x0+x1),braided=long)
    split_sides = sum(ndimage.label(hair[a],np.ones((3,3),bool))[1]>=2 for a in SIDES if a in hair)
    if shape=="loose" and len(front)>=2 and split_sides:
        shape = "plaited"
    if shape=="cap" and front:
        # A sideburn ends alongside the cheek. A freely hanging lock
        # reaches the lower face or hangs beyond the face silhouette.
        face_end = bounds(face)[3]-.22*width if face is not None and face.any() else top+1.27*width
        if any(path[-1,1]>=face_end for path in front.values()):
            shape = "front_locks"
    if shape=="loose" and long and answer and answer["kind"] in {"tied","plaited"}:
        shape = answer["kind"]
    return shape,cuts


def knot_parts(mask,angle,cut,reference,width):
    y0,y1 = bounds(mask)[1::2]
    yy,xx = np.indices(mask.shape)
    if cut is not None:
        return largest(mask&(yy<cut))
    if angle in SIDES:
        sgn = 1 if angle=="090" else -1
        y = np.flatnonzero(mask.any(1))
        rear = np.max(np.where(mask,sgn*xx,-np.inf),axis=1)
        lower = y[(y>=y0+.51*(y1-y0))&(y<=y0+.74*(y1-y0))]
        top = y[(y>=y0+.04*(y1-y0))&(y<=y0+.42*(y1-y0))]
        if len(lower) and len(top):
            edge = np.median(rear[lower])
            border = edge-.08*width+.20*(yy-y0-.20*width)
            part = largest(mask&(sgn*xx>=border)&(yy<=y0+.70*(y1-y0)))
            if part.sum()>=.07*width*width:
                return part
    end = int(y0+(reference if reference else .55)*width)
    return largest(mask&(yy<=end))


def knot_guides(hair,cuts,width):
    found = {}
    for angle in SIDES:
        if angle in hair:
            found[angle] = knot_parts(hair[angle],angle,cuts.get(angle),None,width)
    spans_side = [(bounds(m)[3]-bounds(m)[1])/width for m in found.values() if m.any()]
    for angle in ("000","180"):
        if angle in hair:
            fraction = .88 if angle=="180" else .44
            ratio = float(np.median(spans_side)*fraction) if spans_side else None
            found[angle] = knot_parts(hair[angle],angle,cuts.get(angle),ratio,width)
    outlines,tracks = {},{}
    for angle,m in found.items():
        if not m.any():
            continue
        left,top,right,bottom = bounds(m)
        # Start at the attachment and curl through the widest region to the
        # observed upper edge. The rounded body uses the separate outlines.
        path = medial_path(m,[(left+right)*.5,bottom],tip="upper")
        stations = samples(path)
        if stations is not None:
            tracks[angle] = stations
            outlines[angle] = max(polygons(m),key=len)
    return found,tracks,outlines


def tie_track(mask,angle,width):
    left,top,right,bottom = bounds(mask)
    cx = .5*(left+right)
    region = side_tips(mask,angle,width) if angle in SIDES else mask
    if not region.any():
        return None,None
    x0,y0,x1,_ = bounds(region)
    path = medial_path(region,[.5*(x0+x1) if angle in SIDES else cx,max(y0,top+.30*width)])
    if path is None:
        return None,None
    root_height = top+(.63 if angle=="180" else .69)*width
    if angle in SIDES:
        options = np.flatnonzero((path[:,1]>=root_height-.17*width)&(path[:,1]<=root_height+.21*width))
        if len(options):
            p=path[options]
            root_height = p[np.argmin(p[:,2]+.45*abs(p[:,1]-root_height)),1]
    first = np.flatnonzero(path[:,1]>=root_height)
    if len(first):
        path = path[first[0]:]
    return path,region



def attached_cap(mask, angle, station, ear, width):
    """Keep labelled scalp up to the hair/neck boundary, leaving long branches out."""
    yy,xx = np.ogrid[:mask.shape[0],:mask.shape[1]]
    top = bounds(mask)[1]
    ear_end = bounds(ear)[3] if ear is not None and ear.any() else top+1.12*width
    bottom = max(station[1]+.22*width,ear_end+.15*width)
    if angle=="180":
        return mask&(yy<=bottom)
    rear = 1 if angle in {"045","090","135"} else -1
    # The tie is on the back edge. A point farther back and lower belongs
    # to the falling tail. Preserve the short nape on the front side of it.
    tail_side = rear*(xx-station[0])>max(2.,.17*station[2])
    return mask&(yy<=bottom)&~(tail_side&(yy>station[1]))


def temple_trace(front, path, face, width):
    """Connect a foreground lock to the same labelled temple above the ear."""
    top = bounds(front)[1]
    stations = []
    origin = path[0]
    y0 = max(top+int(.34*width),int(origin[1]-.33*width))
    if face is not None and face.any():
        y0 = max(y0,bounds(face)[1]+round(.06*width))
    for row in range(y0,int(origin[1])):
        cols = np.flatnonzero(front[row])
        close = abs(cols-origin[0])<.20*width
        if face is not None:
            close &= ~face[row,cols]
        cols = cols[close]
        if len(cols)<3:
            continue
        segments = np.split(cols,np.flatnonzero(np.diff(cols)>1)+1)
        candidate = min(segments,key=lambda segment: abs(np.median(segment)-origin[0]))
        stations.append([np.median(candidate),row,min(len(candidate),origin[2]*1.55)])
    return np.vstack((stations,path)) if stations else path


def rear_lock(mask, tail, side, width, ear=None):
    """Find the peripheral rear branch corresponding to a measured front lock."""
    if mask is None or not tail:
        return None
    m = np.asarray(tail)
    head = bounds(mask)
    root = m[0]
    # Front and rear reverse left/right. The central tail and neck do not
    # vote for the two separate strands dropping past the outer ears.
    sign = -1 if side=="left" else 1
    start = int(root[1]+.11*width)
    y,x = np.ogrid[:mask.shape[0],:mask.shape[1]]
    edge = root[0]+sign*.40*width
    if ear is not None and ear.any():
        cols = np.where(ear)[1]
        side_cols = cols[sign*(cols-root[0])>0]
        if len(side_cols):
            edge = float(np.quantile(side_cols,.15 if sign>0 else .85))-sign*.08*width
    regional = mask&(sign*(x-edge)>=0)&(y>=start)&(y<=start+1.10*width)
    lead = medial_path(regional,[edge+sign*.06*width,start])
    if lead is None or lead[-1,1]-lead[0,1]<.35*width:
        return None
    values = samples(lead)
    if values is None:
        return None
    return values


def side_braid(mask,angle,width):
    x0,top,x1,bottom = bounds(mask)
    y,x = np.indices(mask.shape)
    middle = .5*(x0+x1)
    front = (x<middle if angle=="090" else x>middle)
    part = largest(mask&front&(y>=top+1.24*width))
    if part.sum()<.06*width*width:
        return None
    left,start,right,_ = bounds(part)
    return medial_path(part,[.5*(left+right),start])


def inferred_profile(track,mask,angle,front_top):
    m = np.asarray(track)
    x0,top,x1,bottom = bounds(mask)
    head = mask[top:min(bottom,top+max(20,(x1-x0)//2))].any(axis=0)
    xs = np.flatnonzero(head)
    head_center = float(np.median(xs))
    direction = 1. if angle=="090" else -1.
    depth = head_center+direction*.11*np.ptp(xs)*np.linspace(0.,1.,len(m))
    prior = np.c_[depth,m[:,1]+top-front_top,m[:,2]*.58].round(2).tolist()
    return prior[:3]+[None]*(len(prior)-3)


def part_track(mask,drawing,scale,*,below_knot=False):
    top,width,center = scale
    lo,hi = (.145,.45) if below_knot else (.018,.24)
    y0,y1 = int(top+lo*width),min(mask.shape[0]-1,int(top+hi*width))
    rows = np.arange(y0,max(y0+2,y1+1))
    if drawing is None:
        return [[center,int(rows[0])],[center,int(rows[-1])]]
    with Image.open(drawing) as image:
        gray = np.asarray(image.convert("L"),dtype=float)
    cols = np.arange(max(0,int(center-.11*width)),min(gray.shape[1],int(center+.11*width)+1))
    darkest = ndimage.grey_closing(gray,size=(5,5))-gray
    reward = darkest[np.ix_(rows,cols)]-.32*np.abs(cols-center)[None,:]
    reward -= (~mask[np.ix_(rows,cols)])*26.
    score = reward[0]
    predecessor = []
    for ink in reward[1:]:
        jump = score[:,None]-3.0*abs(cols[:,None]-cols[None,:])
        predecessor.append(jump.argmax(axis=0))
        score = ink+jump.max(axis=0)
    track = [int(score.argmax())]
    for parent in reversed(predecessor):
        track.append(int(parent[track[-1]]))
    x = ndimage.gaussian_filter1d(cols[track[::-1]].astype(float),1.)
    return np.c_[x,rows][np.linspace(0,len(rows)-1,5).astype(int)].round(2).tolist()


def build(root,hair,ears,sources,answer=None,faces=None):
    """Build portable geometry inputs from labels alone."""
    top,width,mid = scale_of(hair["000"])
    front_face = (faces or {}).get("000")
    outline_kind,_ = topology(hair,width,None,front_face)
    shape,cuts = topology(hair,width,answer,front_face)
    locks,curtain,cap,notes = {},[],dict(hair),[]
    upper_knot = shape=="knot" and sum(v is not None for v in cuts.values())>=2
    direction = "tie" if shape=="tied" or shape=="knot" and not upper_knot else "part"
    if shape=="knot":
        found,tracks,outlines = knot_guides(hair,cuts,width)
        if {"000","180"}&tracks.keys() and set(SIDES)&tracks.keys():
            style = "ball" if upper_knot else "coil"
            knot = {"style":style,"views":tracks}
            if {"090","180","270"}<=outlines.keys():
                knot["knot_outlines"] = outlines
            locks["knot"] = knot
            for a,mask in found.items():
                cap[a] = hair[a]&~mask
        else:
            direction = "part"
            notes.append("The compact outline does not provide enough calibrated knot views.")
    tail_views = {}
    if shape=="tied":
        tracks = tail_views
        for angle in ("090","180","270"):
            if angle not in hair:
                continue
            path,_ = tie_track(hair[angle],angle,width)
            values = samples(path)
            if values is not None and values[-1][1]-values[0][1]>.55*width:
                tracks[angle] = values
                cap[angle] = attached_cap(hair[angle],angle,values[0],ears.get(angle),width)
        if "180" in tracks and set(SIDES)&tracks.keys():
            tips = {a:v[-1][1] for a,v in tracks.items()}
            shortest = min(v[-1][1]-v[0][1] for v in tracks.values())
            for angle in ("045","135","225","315"):
                if angle not in hair:
                    continue
                nearer = "090" if angle in {"045","135"} else "270"
                branch,_ = tie_track(hair[angle],nearer,width)
                if branch is not None:
                    cap[angle] = attached_cap(hair[angle],angle,branch[0],ears.get(angle),width)
                else:
                    cap.pop(angle,None)
                if branch is not None and branch[-1,1]-branch[0,1]>=.74*shortest:
                    tips[angle] = float(branch[-1,1])
                else:
                    notes.append(f"{angle}: the oblique tail mask ends behind the body or another layer.")
            # In the back view the neck of a tied tail is inside the head's
            # silhouette. Until it becomes separate, constrain its width by
            # the width visible at the tie in profile.
            if "180" in tracks:
                rear = np.asarray(tracks["180"])
                profile = [v[0][2] for a,v in tracks.items() if a in SIDES]
                root_width = float(np.median(profile))
                span = np.clip((rear[:,1]-rear[0,1])/(1.18*width),0,1)
                low = rear[(span>=.8)&(span<1.0),2]
                shoulder_width = .90*float(np.median(low)) if len(low) else float(np.quantile(rear[:,2],.75))
                rear[:,2] = np.minimum(rear[:,2],root_width+(max(root_width,shoulder_width)-root_width)*span)
                tracks["180"] = rear.round(2).tolist()
            locks["tail"] = {"style":"bundle","hang_on_back":True,"views":tracks,"tip_rows":tips,
                             "height_view":"180" if "180" in tracks else next(iter(tracks))}
        else:
            direction = "part"
            notes.append("A tied tail lacks stereo evidence.")
    if shape in {"tied","plaited","loose","front_locks"}:
        front = fronthair(hair["000"],top,width,mid,braided=shape=="plaited")
        for side,path in front.items():
            a = "090" if side=="left" else "270"
            if a not in hair:
                continue
            front_face = (faces or {}).get("000")
            values = samples(path if shape not in {"tied","front_locks"} else
                             temple_trace(hair["000"],path,front_face,width))
            if shape=="plaited":
                side_path = samples(side_braid(hair[a],a,width))
                if side_path:
                    start = int(np.clip(round((side_path[0][1]-values[0][1])/
                                              max(1.,values[-1][1]-values[0][1])*len(values)),0,3))
                    dense = np.asarray(side_path)
                    t = np.linspace(0.,1.,len(values)-start)
                    side_path = [None]*start+np.column_stack([np.interp(t,np.linspace(0.,1.,len(dense)),dense[:,i])
                                                               for i in range(3)]).round(2).tolist()
                    locks[f"braid_{side}"] = {"style":"braid","views":{"000":values,a:side_path},"height_view":"000"}
                    continue
            rear = rear_lock(hair.get("180"),tail_views.get("180"),side,width,ears.get("180"))
            if rear:
                locks[f"front_{side}"] = {"style":"loose","views":{"000":values,"180":rear},
                                         "height_view":"000","rear_contact":True,"nape_side":side}
            else:
                side_path = inferred_profile(values,hair[a],a,top)
                locks[f"front_{side}"] = {"style":"loose","views":{"000":values,a:side_path},
                                         "height_view":"000","inferred_views":[a]}
                notes.append(f"000: {side} lock depth is uncertain without a distinct rear label.")
        if front:
            cutoff = min(p[0,1] for p in front.values())+.09*width
            cap["000"] = hair["000"]&(np.arange(hair["000"].shape[0])[:,None]<=cutoff)
    if shape in {"plaited","loose"} and "180" in hair and all(a in hair for a in SIDES):
        rear = hair["180"]
        x0,y0,x1,y1 = bounds(rear)
        yy,xx = np.indices(rear.shape)
        # A closed curtain uses the measured centre and the two outer
        # channels of the same continuous back silhouette.
        bands = (.19,.50,.81)
        for index,fraction in enumerate(bands):
            rear_x = x0+fraction*(x1-x0)
            region = rear&(abs(xx-rear_x)<.13*(x1-x0))&(yy>y0+.21*width)
            path = samples(medial_path(region,[rear_x,y0+.30*width]))
            if path is None:
                continue
            views = {"180":path}
            for angle in (("090",) if index==0 else ("270",) if index==2 else SIDES):
                side = side_tips(hair[angle],angle,width)
                if not side.any():
                    continue
                sx,sy,sx1,sy1 = bounds(side)
                trail = samples(medial_path(side,[.5*(sx+sx1),sy]))
                if trail:
                    # The far side of the curtain is hidden in profile. Use
                    # the rear half of the visible sheet, storing nulls for
                    # stations whose back height is below the profile edge.
                    trail = np.asarray(trail)
                    depths = []
                    for _,row,_ in path:
                        if not trail[0,1]<=row<=trail[-1,1]:
                            depths.append(None)
                            continue
                        col = np.interp(row,trail[:,1],trail[:,0])
                        r = int(round(row))
                        edge = np.flatnonzero(side[r])
                        if not len(edge):
                            depths.append(None)
                            continue
                        rear_edge = edge[-1] if angle=="090" else edge[0]
                        depth = col+.49*(rear_edge-col)
                        depth_width = np.interp(row,trail[:,1],trail[:,2])
                        depths.append([round(depth,2),row,round(depth_width,2)])
                    if sum(p is not None for p in depths)>=2:
                        views[angle] = depths
            if len(views)>1:
                label = ("back_left","back_middle","back_right")[index]
                locks[label] = {"style":"bundle","views":views,"height_view":"180"}
                curtain.append(label)
        for angle in ("090","180","270"):
            y0 = bounds(hair[angle])[1]
            cap[angle] = hair[angle]&(np.arange(hair[angle].shape[0])[:,None]<y0+1.0*width)
    line = {"combing":direction,"locks":locks,"trace_kind":shape}
    if direction=="part":
        known = {}
        for angle in ("000","045","180","315"):
            if angle in cap and cap[angle].any():
                known[angle] = part_track(cap[angle],drawing_path(root,angle),scale_of(cap[angle]),
                                          below_knot=upper_knot)
        line["part"] = known
    if curtain:
        line["curtain"] = curtain
    if ears:
        line["ear_outlines"] = {angle:polygons(m) for angle,m in ears.items() if m.any()}
    if faces:
        line["face_outlines"] = {angle:polygons(m) for angle,m in faces.items() if m.any()}
    plaits = sum(lock["style"]=="braid" for lock in locks.values())
    if answer and answer["plaits"]!=plaits:
        notes.append(f"The local model counted {answer['plaits']} plaits. The masks support {plaits}.")
    compatible = answer and (answer["kind"]==shape or shape=="front_locks" and answer["kind"]=="loose")
    uncertainty = (not compatible or answer["plaits"]!=plaits or any("uncertain" in note for note in notes))
    report = {"kind":shape,"outline_kind":outline_kind,"plaits":plaits,
              "classification_status":"uncertain" if uncertainty else "confirmed",
              "physical_parts":len(locks)-max(0,len(curtain)-1),"guides":len(locks),
              "model":answer,"model_matches":None if not answer else answer.get("kind")==shape,
              "hair_labels":sources["hair"],"ear_labels":sources["ears"],
              "missing_ear_views":[a for a in hair if a not in ears],"notes":notes}
    return line,cap,report

def confirmation_sheet(root,hair,destination):
    panels = []
    for angle in ("000","090","180","270"):
        if angle not in hair:
            continue
        drawing = drawing_path(root,angle)
        if drawing is None:
            continue
        left,top,right,bottom = bounds(hair[angle])
        with Image.open(drawing) as source:
            panel = source.convert("RGB").crop((left-30,max(0,top-14),right+30,bottom+24))
        panel.thumbnail((170,230))
        panels.append((angle,panel))
    if not panels:
        return None
    image = Image.new("RGB",(180*len(panels),260),"#eae7e1")
    labels = ImageDraw.Draw(image)
    for i,(angle,panel) in enumerate(panels):
        image.paste(panel,(i*180+(180-panel.width)//2,23))
        labels.text((i*180+9,4),angle,fill="#263137")
    image.save(destination)
    return destination


def confirms():
    """Whether the caller named the local model (role `gate`) for a hint. The outlines decide the style without it."""
    import art_config
    import picture_gate

    return picture_gate.asked() and art_config.resolve("gate")["type"]=="local"


def local_confirmation(root,hair,out):
    from segment import ml_python
    import worker_run

    if not confirms():
        return {"unasked":True}
    sheet = confirmation_sheet(root,hair,out/"confirmation.png")
    if sheet is None:
        return {"error":"no calibrated drawing to show the local model"}
    request,response = out/"confirmation-request.json",out/"confirmation.json"
    request.write_text(json.dumps([str(sheet.resolve())]))
    entry = ("import sys; sys.path.insert(0,sys.argv[1]); "
             "from capabilities.objectfit.hair_confirm import worker; worker(*sys.argv[2:])")
    # The built-in step is CPU-only. Operators can supply a cached response
    # obtained by a short labeling job under the machine's GPU scheduler.
    try:
        worker_run.run([str(ml_python()),"-I","-B","-c",entry,str(Path(__file__).resolve().parents[2]),
                        str(request),str(response),"cpu"],os.environ,"hair confirmation")
        return json.loads(response.read_text())[0]
    except (RuntimeError,FileNotFoundError,ImportError,ValueError,IndexError) as error:
        return {"error":str(error)}


def label_bald_ears(root,hair,ears,size,out):
    """Label missing registered ears in one local pass over available bald drawings."""
    from segment import segment_batch

    out = out/"bald-labels"
    batch,frames = [],[]
    for angle in ANGLES:
        source = root/"3-base"/f"base_{angle}.png"
        if angle in ears or angle not in hair or not source.is_file():
            continue
        with Image.open(source) as image:
            if image.size!=tuple(size):
                continue
            x0,y0,x1,_ = bounds(hair[angle])
            width = max(24,x1-x0)
            box = (max(0,x0-width//4),max(0,y0-width//6),
                   min(size[0],x1+width//4),min(size[1],y0+width*3//2))
            folder = out/angle
            folder.mkdir(parents=True,exist_ok=True)
            crop = folder/"bald-crop.png"
            image.convert("RGB").crop(box).save(crop)
        batch.append({"image":str(crop),"out":str(folder/"labels"),
                      "parts":{"ear":{"phrases":["visible external human ear","ear"],"singular":False}}})
        frames.append((angle,source,folder,box))
    if not batch:
        return None
    try:
        results = segment_batch(batch,engine="sam3",overlap="allow",clip_foreground="none",
                                device="cpu",threshold=.34,instances=True)
    except (RuntimeError,FileNotFoundError,ImportError) as error:
        return str(error)
    sources = {}
    for (angle,source,folder,box),result in zip(frames,results):
        label = next((row.get("mask") for row in result["parts"]
                      if row["name"]=="ear" and row.get("found")),None)
        if label is None:
            continue
        canvas = Image.new("L",tuple(size))
        with Image.open(folder/"labels"/label) as mask:
            canvas.paste(mask.convert("L"),box[:2])
        canvas.save(folder/"ear.png")
        sources[angle] = str(source)
    (out/"sources.json").write_text(json.dumps(sources,indent=2)+"\n")
    return None


def drawn_ears(root, key, camera, heads):
    """The ears of the bald drawings as masks, labelled once and kept for as long as the pictures stay the same.
    heads: where the head is in each view."""
    from tempfile import TemporaryDirectory
    from paths import code_root
    from capabilities.dress_stack.cache import signature

    size = camera["image_size"]
    try:
        ears = load_labels(root,key,size,angles=tuple(heads))[1]
    except ValueError:
        ears = {}
    entry = None
    if any(angle not in ears for angle in heads):
        files = [Path(__file__), Path(__file__).parents[2]/"segment.py"]
        files += [path for a in sorted(heads) if (path:=root/"3-base"/f"base_{a}.png").is_file()]
        entry = code_root/"output"/"hair-guides"/("ears-"+signature([list(size),sorted(heads)],files))
        if not (entry/"sources.json").is_file():
            entry.parent.mkdir(parents=True,exist_ok=True)
            with TemporaryDirectory(dir=entry.parent) as folder:
                if label_bald_ears(root,heads,ears,size,Path(folder)) is None and (Path(folder)/"bald-labels").is_dir():
                    try:
                        (Path(folder)/"bald-labels").rename(entry)
                    except OSError:
                        pass
    for angle in heads:
        if entry and angle not in ears and (path:=entry/angle/"ear.png").is_file():
            ears[angle] = binary(path,size)
    return ears


def cached_guides(root, key, camera, out):
    """Cache complete automatic traces by the images the tracer actually reads."""
    import shutil
    from tempfile import TemporaryDirectory
    from paths import code_root
    from capabilities.dress_stack.cache import signature

    views = ordered_views(camera)
    angles = [a for a in ANGLES if a in views["views"]]
    _, _, sources = load_labels(root, key, views["image_size"], angles=angles)
    _, sources["faces"] = face_labels(root, angles, views["image_size"])
    files = [Path(__file__).with_name(name) for name in
             ("hair_trace.py", "hair_input.py", "hair_confirm.py")]
    files.append(Path(__file__).parents[2]/"segment.py")
    for paths in sources.values():
        files.extend(Path(path) for _, path in sorted(paths.items()))
    for angle in angles:
        image = drawing_path(root, angle)
        if image:
            files.append(image)
        files.append(root/"3-base"/f"base_{angle}.png")
    state = [key, views, {name: sorted(paths) for name, paths in sources.items()}, confirms()]
    entry = code_root/"output"/"hair-guides"/signature(state,files)
    index = entry/"trace-report.json"
    if index.is_file():
        shutil.copytree(entry,out,dirs_exist_ok=True)
        report = json.loads(index.read_text())
        report["hair_labels"] = sources["hair"]
        report["face_labels"] = sources["faces"]
        report["ear_labels"] = dict(sources["ears"])
        for path in sorted((out/"bald-labels").glob("*/ear.png")):
            report["ear_labels"][path.parent.name] = str(path)
        report["cached"] = True
        (out/index.name).write_text(json.dumps(report,indent=2)+"\n")
        return (json.loads((entry/"line.json").read_text()),
                {a:out/f"outline_{a}.png" for a in angles if (entry/f"outline_{a}.png").exists()},
                report)
    entry.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=entry.parent) as folder:
        fresh = Path(folder)/"trace"
        line, paths, report = guides_for_character(root,key,camera,fresh)
        shutil.copytree(fresh,out,dirs_exist_ok=True)
        if any(report.get("confirmation",{}).get(k) for k in ("answer","unasked")) and not any(
                note.startswith("Bald-head ear labeling failed") for note in report.get("notes",[])):
            try:
                fresh.rename(entry)
            except OSError:
                if not index.is_file():
                    raise
        for angle,path in list(report["ear_labels"].items()):
            if Path(path).is_relative_to(fresh):
                report["ear_labels"][angle] = str(out/Path(path).relative_to(fresh))
        (out/index.name).write_text(json.dumps(report,indent=2)+"\n")
        return line,{a:out/path.name for a,path in paths.items()},report

def guides_for_character(root,key,camera,out,*,confirmation=None,hair_labels=None,ear_labels=None):
    """Write a line.json, cap outlines and the raw, un-subtracted ear labels."""
    root,out = Path(root),Path(out)
    out.mkdir(parents=True,exist_ok=True)
    camera = ordered_views(camera)
    size = camera["image_size"]
    label_error = None
    angles = [angle for angle in ANGLES if angle in camera["views"]]
    hair,ears,sources = load_labels(root,key,size,hair_labels,ear_labels,angles)
    if ear_labels is None:
        label_error = label_bald_ears(root,hair,ears,size,out)
        hair,ears,sources = load_labels(root,key,size,hair_labels,out/"bald-labels",angles)
    if confirmation is None:
        confirmation = local_confirmation(root,hair,out)
    faces,face_sources = face_labels(root,angles,size)
    line,cap,report = build(root,hair,ears,sources,confirmation.get("answer"),faces)
    report["face_labels"] = face_sources
    report["confirmation"] = confirmation
    if label_error:
        report["notes"].append(f"Bald-head ear labeling failed: {label_error}")
    paths = {}
    for angle in angles:
        if angle in cap and cap[angle].any():
            path = out/f"outline_{angle}.png"
            Image.fromarray(cap[angle]).convert("L").save(path)
            paths[angle] = path
    for angle,mask in ears.items():
        Image.fromarray(mask).convert("L").save(out/f"ear_{angle}.png")
    for angle,mask in hair.items():
        Image.fromarray(mask).convert("L").save(out/f"scalp_{angle}.png")
    for angle,masks in coverage_labels(hair,faces,ears,line,cap).items():
        for name, mask in masks.items():
            Image.fromarray(mask).convert("L").save(out/f"audit_{name}_{angle}.png")
    (out/"line.json").write_text(json.dumps(line,indent=2)+"\n")
    (out/"trace-report.json").write_text(json.dumps(report,indent=2)+"\n")
    return line,paths,report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path,help="Six-step figure root")
    parser.add_argument("out",type=Path)
    parser.add_argument("--layer",default="hair")
    parser.add_argument("--camera",type=Path)
    parser.add_argument("--confirmation",type=Path,help="Cached single-figure local answer")
    parser.add_argument("--hair-labels",type=Path,help="Optional additional registered angle/hair.png labels")
    parser.add_argument("--ear-labels",type=Path,help="Registered bald-head angle/ear.png labels")
    args = parser.parse_args(argv)
    source = args.camera or first_file((args.root/"4-model/camera.json",args.root/"1-sheet/camera.json",
                                        args.root.parent/"camera.json"))
    if source is None:
        parser.error("supply the calibrated camera for the figure")
    confirmation = json.loads(args.confirmation.read_text()) if args.confirmation else None
    _,_,report = guides_for_character(args.root,args.layer,json.loads(source.read_text()),args.out,
                                     confirmation=confirmation,hair_labels=args.hair_labels,ear_labels=args.ear_labels)
    print(json.dumps(report))


if __name__=="__main__":
    main(sys.argv[1:])
