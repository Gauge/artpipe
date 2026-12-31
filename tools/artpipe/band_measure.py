"""Measure sewing marks from calibrated masks without loading the assembly."""
from copy import deepcopy
import re

import numpy as np
from scipy import ndimage as nd


def runs(line):
    return np.flatnonzero(np.diff(np.r_[0,line,0])).reshape(-1,2)


def mark(view, xy):
    return dict(view=view,xy=np.round(xy,2).tolist())


def material_wall(material, edge_m):
    if edge_m is not None:
        if not np.isfinite(edge_m) or edge_m<=0:
            raise ValueError("Supply a positive measured edge thickness in metres.")
        return float(edge_m)
    words = set(re.findall("[a-z]+",material.lower()))
    return .0045 if "plate" in words else .0035 if "leather" in words else .0025


def rear_line(mask):
    """A transverse run joining two narrower branches, with its own width."""
    y,x = np.nonzero(mask)
    if not len(x):
        return None
    span = np.ptp(x)+1
    joined = nd.binary_closing(mask,structure=np.ones((1,max(1,int(span*.025))),bool))
    candidates = np.flatnonzero(joined.sum(1)>.60*span)
    if not len(candidates):
        return None
    groups = np.split(candidates,np.flatnonzero(np.diff(candidates)>1)+1)
    group = max(groups,key=lambda g: joined[g].sum())
    if len(group)>.25*span:
        return None
    row = int(np.median(group))
    lo,hi = max(runs(joined[row]),key=lambda pair:pair[1]-pair[0])
    if hi-lo<.5*span:
        return None
    return int(lo),int(hi-1),row,len(group)


def crossing(mask, stop):
    """Follow two rails through an observed crossing or a parallel interval."""
    rows = []
    for y,line in enumerate(mask[:stop]):
        spans = [(a,b) for a,b in runs(line) if b-a>=2]
        if len(spans)==2:
            rows.append((y,*np.mean(spans,axis=1),*np.diff(spans).ravel()))
    if len(rows)<8:
        return None
    y,left,right,a,b = np.asarray(rows).T
    width = float(np.median(np.r_[a,b]))
    valid = (a<=2*width) & (b<=2*width)
    y,left,right = y[valid],left[valid],right[valid]
    if len(y)<8:
        return None
    if np.ptp(y)<3*width:
        return None
    gap = np.argmax(np.diff(y))
    cross = np.diff(y)[gap]>.5*width and abs(left[gap]-right[gap])<2.5*width
    levels = np.linspace(y[0],y[-1],max(4,int(np.ptp(y)/width)))
    paths = []
    for first,last in ((left,right),(right,left)):
        x = np.where(y<=y[gap],first,last) if cross else first
        paths.append(np.column_stack((np.interp(levels,y,x),levels)))
    return paths,width/np.hypot(1,np.median(abs(np.diff(paths[0][:,0])/np.diff(levels))))


FREE_ENDS = ("free", "itself")        # words of the list for an end that no other piece holds: it lies on what the band runs over


def seam(piece, view, xy, overlap):
    return dict(mark(view,xy),piece=piece,overlap_px=round(float(overlap),2))


def returns(row, front, rear, line):
    lo,hi,y,height = line
    rails = crossing(rear,y-height//2)
    if rails is None:
        return []
    paths,width = rails
    # The first sustained broad section is the exposed upper edge.
    wide = np.flatnonzero(front.sum(1)>.45*(hi-lo))
    if not len(wide):
        return []
    top = int(wide[0])
    starts = crossing(front,top)
    if starts is None:
        return []
    support = row["over"]
    if isinstance(support,list):
        support = [v for v in support if v!="body"] or ["body"]
        if len(support)!=1:
            return []
        support = support[0]
    courses = []
    for rail, lead in zip(paths,starts[0][::-1]):
        # Front and rear are mirrored in screen coordinates.
        start = lead[-1].copy()
        start[1] = top
        tip = int(round(start[0]))
        if not 0 <= tip < front.shape[1]:
            continue
        inward = np.flatnonzero(front[top:,tip])
        if not len(inward):
            continue
        start[1] += inward[0]
        overlap = min(starts[1],max(1.,top-lead[-1,1]))
        ends = [seam(row["id"],"000",start,overlap),seam(support,"180",[rail[-1,0],y-height/2],height/2)]
        ends[1]["on_course"] = len(paths)
        front_marks = [mark("000",p) for p in lead[-2::-1]]
        rear_marks = [mark("180",p) for p in rail]
        marks = front_marks + rear_marks
        courses.append(dict(over=support,width_px=round(float(width),2),ends=ends,marks=marks,
                            segments=[dict(view="000",marks=[ends[0],*front_marks]),
                                      dict(view="180",marks=[*rear_marks,ends[1]],order=len(courses))]))
    if len(courses)!=2:
        return []
    crossed = (paths[0][0,0]-paths[1][0,0])*(paths[0][-1,0]-paths[1][-1,0])<0
    for course in courses:
        course["segments"][1]["crossed"] = bool(crossed)
    ends = [seam(row["id"],"180",[x,y],height/2) for x in (lo,hi)]
    courses.append(dict(over=support,width_px=height,ends=ends,closed=True,
                        marks=[mark("180",[x,y]) for x in np.linspace(lo,hi,7)[1:-1]]))
    return courses


def transverse(row, masks):
    """Find a closed line across the body from upper and lower edges in visible columns."""
    views = {}
    for a,mask in masks.items():
        ys,xs = np.nonzero(mask)
        middle = int(np.argmax(mask.sum(1)))
        # Reject short vertical strokes and the tails below a horizontal course.
        if np.ptp(xs)<2 or mask[middle].sum()<.3*(np.ptp(xs)+1):
            continue
        spans = []
        for x in np.flatnonzero(mask[middle]):
            span = next((pair for pair in runs(mask[:,x]) if pair[0]<=middle<pair[1]),None)
            if span is not None:
                spans.append((x,*span))
        if not spans:
            continue
        x,lo,hi = np.asarray(spans).T
        width = float(np.median(hi-lo))
        if width>.6*(np.ptp(x)+1):
            continue
        keep = (hi-lo>=width/2)&(hi-lo<=width*1.6)
        if not keep.any():
            continue
        views[a] = (int(keep.sum()),float(np.median(x[keep])),float(np.median((lo+hi-1)[keep]/2)),width)
    if not views:
        return None
    chosen = max(views,key=lambda a:views[a][0])
    _,_,_,width = views[chosen]
    marks = [mark(a,views[a][1:3]) for a in sorted(views)]
    return dict(closed=True,width_px=width,marks=marks,station=mark(chosen,views[chosen][1:3]),
                ends=row.get("courses",[{}])[0].get("ends",[]) if row.get("courses") else [],
                widths_px={a:v[3] for a,v in views.items()})


def measure(row, masks, *, attachments=None, edge_m=None):
    """Return a new layer row, using sheet pixels and physical thickness in metres."""
    output = deepcopy(row)
    if output.get("courses") is None:
        output.pop("courses",None)
    output["thickness"] = material_wall(row.get("material",""),edge_m)
    masks = {f"{int(k):03d}":np.asarray(v,bool) for k,v in masks.items() if np.any(v)}
    if not masks:
        return output
    courses = output.get("courses",[])
    if len(courses)==2 and (pair:=opposed_diagonals(masks,output)):
        for view,path in zip(("000","180"),courses):
            guide = [m for m in pair["marks"] if m["view"]==view]
            if view=="180":
                guide.reverse()
            if len(path["ends"])!=2:
                raise ValueError("Record two ends on each diagonal and rerun.")
            for end,point in zip(path["ends"],[guide[0],guide[-1]]):
                end.update(point)
                own = (attachments or {}).get(end["piece"],{}).get(view)
                if own is not None:
                    xy = np.rint(point["xy"]).astype(int)
                    end["overlap_px"] = float(nd.distance_transform_edt(own)[xy[1],xy[0]])
                else:
                    end["overlap_px"] = 0.
                    end["overlap_unknown"] = True
            path.update(view=view,width_px=pair["widths_px"][view],marks=guide[1:-1])
        return output
    if row.get("form")=="band" and row.get("lies")=="round":
        oblique = opposed_diagonals(masks,output)
        if oblique:
            output["courses"] = [oblique]
            return output
    if "180" in masks and (line:=rear_line(masks["180"])):
        lo,hi,y,_ = line
        output["waist_anchor"] = mark("180",[(lo+hi)/2,y])
        if row.get("over") and "000" in masks:
            support = row["over"]
            if isinstance(support,list) and len(support)>1:
                # The upper runs touch the surface above the transverse seam.
                contact = nd.binary_dilation(masks["180"][:y],iterations=max(1,line[3]))
                scores = {key:np.count_nonzero(contact & np.asarray(views["180"],bool)[:y])
                          for key,views in (attachments or {}).items() if key in support and "180" in views}
                if scores and max(scores.values())>0:
                    support = max(scores,key=scores.get)
            courses = returns(dict(row,over=support),masks["000"],masks["180"],line)
            if courses:
                for path,record in zip(courses,output.get("courses",[])):
                    for end,original in zip(path["ends"],record.get("ends",[])):
                        if "held" in original:
                            end["held"] = original["held"]
                output["courses"] = courses
                return output
    if row.get("lies")=="round" and row.get("form")=="band":
        hoop = transverse(output,masks)
        if hoop:
            output["courses"] = [hoop]
            output["waist_anchor"] = hoop["station"]
        return output
    for course in output.get("courses",[]):
        if len(course.get("ends",[]))!=2:
            raise ValueError("Record both ends of each band and rerun measurement.")
        view = course.get("view") or max(masks,key=lambda a:masks[a].sum())
        view = f"{int(view):03d}"
        if view not in masks or masks[view].sum()<2:
            raise ValueError(f"Supply a visible band mask for {view} and rerun measurement.")
        mask = masks[view]
        points = np.argwhere(mask)[:,::-1]
        axis = np.linalg.eigh(np.cov(points.T))[1][:,-1]
        axis *= np.sign(axis[np.argmax(abs(axis))])
        position = points@axis
        spread = np.ptp(position)
        if spread<1:
            raise ValueError("Band mark is too short. Supply a longer visible view.")
        stations = np.linspace(position.min(),position.max(),min(128,int(spread)+1))
        index = np.rint((position-position.min())*(len(stations)-1)/spread).astype(int)
        bins = [points[index==i] for i in range(len(stations))]
        centers = np.array([np.median(part,axis=0) for part in bins if len(part)])
        widths = [np.ptp(part@(axis[::-1]*[1,-1]))+1 for part in bins if len(part)]
        width = float(np.median(widths))
        course["width_px"] = round(width,2)
        if not (course.get("over") or isinstance(output.get("over"),str)) and output.get("supports"):
            near = nd.binary_dilation(mask,iterations=max(1,int(width/4)))
            under = {key:np.count_nonzero(near & np.asarray(views[view],bool))
                     for key,views in (attachments or {}).items() if key in output["supports"] and view in views}
            course["over"] = max(under,key=under.get) if any(under.values()) else "body" if "body" in output["supports"] else output["supports"][0]
        for end,side in zip(course["ends"],[1,-1]):
            if end["piece"] in FREE_ENDS:
                end.update(seam(end["piece"],view,centers[::side][0],0.))
                continue
            seen = (attachments or {}).get(end["piece"],{}).get(view)
            if seen is None:
                raise ValueError(f"Supply the registered {view} mask for {end['piece']} and rerun measurement.")
            if np.shape(seen)!=mask.shape:
                raise ValueError(f"Register both attachment masks at the size of view {view} and rerun.")
            path = centers[::side]
            x,y = np.rint(path).astype(int).T
            hit = np.asarray(seen,bool)[y,x]
            n = int(np.argmin(hit)) if not hit.all() else len(path)-1
            end.update(seam(end["piece"],view,path[n],np.linalg.norm(path[n]-path[0])))
        course["marks"] = [mark(view,p) for p in centers[1:-1:max(1,int(width*len(centers)/spread))]]
    return output


def support_gap(mask):
    """Recover a broad diagonal separating two visible patches of a support."""
    from scipy.spatial import ConvexHull
    from PIL import Image, ImageDraw

    points = np.argwhere(mask)[:,::-1]
    if len(points)<3 or np.linalg.matrix_rank(points-points[0])<2:
        return np.zeros_like(mask,dtype=bool)
    hull = Image.new("1",mask.shape[::-1])
    ImageDraw.Draw(hull).polygon([tuple(map(int,p)) for p in points[ConvexHull(points).vertices]],1)
    return np.asarray(hull,bool)&~mask


def diagonal(mask):
    """Fit opposed slopes independently, excluding short holes around the silhouette."""
    labels,n = nd.label(mask)
    if n==0:
        return
    region = nd.binary_fill_holes(labels==1+np.argmax(np.bincount(labels.ravel())[1:]))
    y,x = np.where(region)
    if len(y)<4 or np.ptp(y)<2:
        return
    lo,hi = np.percentile(y,[8,80])
    rows = np.arange(int(lo),int(hi)+1)
    left = np.argmax(region[rows],axis=1)
    right = mask.shape[1]-1-np.argmax(region[rows,::-1],axis=1)
    center = (left+right)*.5
    span = right-left+1
    keep = np.abs(span/np.median(span)-1)<.3
    if keep.sum()<.6*len(rows):
        return
    slope,intercept = np.polyfit(rows[keep],center[keep],1)
    width = float(np.median(span[keep])/np.hypot(1,slope))
    if abs(slope)<.25 or abs(slope)>4 or np.ptp(y)*np.hypot(1,slope)<2.2*width:
        return
    levels = np.arange(y.min(),y.max()+1)
    cols = np.clip(np.rint(intercept+slope*levels).astype(int),0,mask.shape[1]-1)
    levels = levels[region[levels,cols]]
    if len(levels)<.7*np.ptp(y):
        return
    line = np.linspace(levels.min(),levels.max(),max(4,int(np.ptp(levels)*np.hypot(1,slope)/width*2)))
    return np.column_stack((line*slope+intercept,line)), width, slope


def opposed_diagonals(masks, row):
    if "000" not in masks or "180" not in masks:
        return
    front,back = (diagonal(masks[v]) for v in ("000","180"))
    if not front or not back or front[2]*back[2]>=0:
        return
    if max(front[1],back[1])>1.5*min(front[1],back[1]):
        return
    marks = [mark(a,p) for a,path in (("000",front[0]),("180",back[0][::-1])) for p in path]
    ends = deepcopy(row["courses"][0]["ends"]) if row.get("courses") else []
    for end,point in zip(ends,(marks[0],marks[-1])):
        end.update(point)
    return dict(ends=ends,marks=marks,closed=True,oblique=True,width_px=round((front[1]+back[1])/2,2),
                widths_px={"000":round(front[1],2),"180":round(back[1],2)})
