"""Choose a single detail source for a registered layer view."""

import cv2 as cv
import numpy as np


def distance(mask):
    if not mask.any():
        return np.full(mask.shape,np.inf,dtype=np.float32)
    return cv.distanceTransform((~mask).astype(np.uint8),cv.DIST_L2,5)


def edge(mask):
    return mask & (cv.erode(mask.astype(np.uint8),np.ones((3,3),np.uint8))==0)


def outline_coverage(seen, filed):
    """Count supported outline pixels with a two-pixel registration allowance."""
    rim = edge(filed)
    return float((rim & (distance(seen)<=2.)).sum() / max(1,rim.sum()))


def sheet_coverage(seen,filed,occluded=None):
    """Test the visible area, the widest missed patch, and the filed edge."""
    visible = seen if occluded is None else seen & ~occluded
    area = float((filed&visible).sum()/max(1,filed.sum()))
    outline = outline_coverage(visible,filed)
    _,_,width,_ = cv.boundingRect(filed.astype(np.uint8))
    lost = filed & ~visible
    core = cv.erode(lost.astype(np.uint8),np.ones((3,3),np.uint8))
    # One-pixel disagreement along an antialiased outline is not a hole.
    _,labels,_stats,_ = cv.connectedComponentsWithStats(lost.astype(np.uint8))
    candidates = np.unique(labels[core>0])
    widest = max((_stats[i,cv.CC_STAT_WIDTH] for i in candidates if i),default=0)
    fraction = float(widest/max(1,width))
    return {"area_seen_fraction":round(area,4),"outline_seen_fraction":round(outline,4),
            "widest_covered_fraction":round(fraction,4),
            "sheet_eligible":bool(area>=.90 and outline>=.60 and fraction<=.05)}


def compact_occlusion(seen, outline, candidates, coverage):
    """Return one registered obstruction and its 12-pixel paint margin."""
    if coverage["sheet_eligible"] or coverage["area_seen_fraction"] < .80:
        return None
    missing = outline & ~seen
    inside = distance(~outline)>3.
    owner = None
    best = 0
    for name,mark in candidates.items():
        support = missing & mark
        count,labels,stats,_ = cv.connectedComponentsWithStats(support.astype(np.uint8))
        if count < 2:
            continue
        largest = int(np.argmax(stats[1:,cv.CC_STAT_AREA]))+1
        _,_,width,height,area = stats[largest]
        # A belt, a crossed strap and multiple objects are not compact,
        # even when their combined area is small.
        if min(width,height)<5 or max(width,height)>3.2*min(width,height):
            continue
        if area<.38*width*height or area<.82*support.sum() or area<48:
            continue
        one = labels==largest
        margin = outline & (distance(one)<=12.)
        unexplained = missing & ~margin
        # Ignore raster-width differences in the filed outer edge, but
        # never silently accept another substantial uncovered interior.
        if (unexplained&inside).sum()>max(32,.26*area):
            continue
        if area>best:
            best = area
            owner = name,margin
    return owner


def foreign_side_rim(image, outline, foreign, protected, edit):
    """Cut foreign trim from a profile edge backed by a neighbouring mark."""
    lab = cv.cvtColor(image.astype(np.float32)/255.,cv.COLOR_BGR2Lab)
    _,_,width,_ = cv.boundingRect(outline.astype(np.uint8))
    reach = min(18,round(.085*width))
    removed = np.zeros(outline.shape,bool)
    if reach<4 or not foreign.any():
        return removed
    marked = distance(foreign)<=reach
    _,top,_,height = cv.boundingRect(edit.astype(np.uint8))
    # Only consider this neighbourhood. A genuine contrast collar next
    # to another layer higher up is independent of the compact edit.
    for y in range(max(0,top-2*height),min(len(outline),top+2*height)):
        ys = slice(max(0,y-2),y+3)
        for step in (1,-1):
            cols = np.flatnonzero(outline[y])[::step]
            if len(cols)<reach+8 or not marked[y,cols[:reach]].any():
                continue
            inside = cols[reach:reach+8]
            base = np.median(lab[ys,inside].reshape(-1,3),axis=0)
            edge = cols[:reach+3]
            error = lab[y,edge]-base
            outer = (error[:,0]<-14.)|(np.linalg.norm(error[:,1:],axis=1)>9.)
            # A new edge needs a sustained cloth run on its inner side.
            stops = np.flatnonzero(np.convolve(~outer,[1,1,1,1],"valid")==4)
            if len(stops) and 0<stops[0]<=reach:
                cut = edge[:stops[0]]
                if marked[y,cut].any() and not protected[y,cut].any():
                    removed[y,cut] = True
    return removed


def layer_image(rgb,mask):
    image = np.dstack((rgb,mask.astype(np.uint8)*255))
    image[~mask,:3] = 0
    return image


def smooth_alpha(image, *, sigma=.72):
    """Antialias the drawing's own outline without painting its interior."""
    mask = image[...,3]>=128
    if not mask.any():
        return image
    field = distance(~mask)-distance(mask)
    kernel = (5,5) if sigma==.72 else (0,0)
    alpha = np.clip(.5+.65*cv.GaussianBlur(field,kernel,sigma),0.,1.)
    result = image.copy()
    result[...,3] = np.rint(255*alpha).astype(np.uint8)
    # Newly antialiased exterior samples use the nearest own edge colour.
    fringe = ~mask & (alpha>0)
    if fringe.any():
        _, labels = cv.distanceTransformWithLabels((~mask).astype(np.uint8),cv.DIST_L2,5,
                                                    labelType=cv.DIST_LABEL_PIXEL)
        result[fringe,:3] = image[mask,:3][labels[fringe]-1]
    result[alpha==0,:3] = 0
    return result


def band_alpha(image):
    """Fair the outline at a scale set by the local band width."""
    mask = image[...,3]>=128
    if not mask.any():
        return image
    width = 2*np.percentile(distance(~mask)[mask],90)
    return smooth_alpha(image,sigma=float(np.clip(.055*width,1.,2.4)))


def band_end_spots(image):
    """Fill isolated paper-coloured pinspots in the tail ends of a band."""
    from item_finish import continue_cloth

    mask = image[...,3]>=128
    if mask.sum()<100:
        return image
    x,_,w,_ = cv.boundingRect(mask.astype(np.uint8))
    lab = cv.cvtColor(image[...,:3].astype(np.float32)/255.,cv.COLOR_BGR2Lab)
    light = lab[...,0]
    columns = np.arange(mask.shape[1])
    ends = (columns<x+.15*w)|(columns>=x+.85*w)
    paper = mask & (light>=max(50.,np.median(light[mask])+20.))
    paper &= np.linalg.norm(lab[...,1:],axis=2)<11.
    _,labels,stats,_ = cv.connectedComponentsWithStats(paper.astype(np.uint8))
    area = stats[:,cv.CC_STAT_AREA]
    small = (area>=1)&(area<=max(6.,.007*mask.sum()))
    spots = (labels>0)&small[labels]&ends
    repair = (distance(spots)<=2.)&mask if spots.any() else spots
    return continue_cloth(image,mask&~repair,repair)


def low_lab(image):
    mask = (image[...,3]>=128).astype(np.float32)
    lab = cv.cvtColor(image[...,:3].astype(np.float32)/255.,cv.COLOR_BGR2Lab)
    field = cv.GaussianBlur(lab*mask[...,None],(0,0),10.)
    low = field/np.maximum(cv.GaussianBlur(mask,(0,0),10.)[...,None],1.e-6)
    return lab,low


def uniform_tone(image, style):
    """Apply one Lab offset to the low frequencies of the complete drawing."""
    own = image[...,3]>=128
    seen = style[...,3]>=128
    overlap = (distance(~seen)>2.)&(distance(~own)>3.)
    if overlap.sum()<64:
        return image,None
    lab,own_low = low_lab(image)
    _,seen_low = low_lab(style)
    delta = np.median((seen_low-own_low)[overlap],axis=0)
    lab[own] += delta
    rgb = cv.cvtColor(lab,cv.COLOR_Lab2BGR)
    result = image.copy()
    result[own,:3] = np.rint(255*rgb[own].clip(0.,1.)).astype(np.uint8)
    return result,{"lab_offset":delta.round(2).tolist(),"measured_pixels":int(overlap.sum())}


def sheet_gap_style(sheet,hidden,guide,material=None):
    """Continue sheet detail in covered pixels with low-frequency cloth guidance."""
    from item_finish import continue_surface

    fixed = sheet[...,3]>=128
    fill = hidden & ~fixed
    donor_mask = fixed
    if material is not None:
        lab,_ = low_lab(sheet)
        goal = np.asarray(material)
        difference = np.linalg.norm((lab-goal)*[.62,1.,1.],axis=2)
        compatible = fixed & (difference<16.)
        near = distance(fill)<=48.
        if (compatible&near).sum()>=64:
            donor_mask = compatible
    drawn = continue_surface(layer_image(sheet[...,:3],donor_mask),fill)
    result = sheet.copy()
    result[fill] = drawn[fill]
    supported = fill & (guide[...,3]>=128)
    if not supported.any():
        return result
    adjusted,_ = uniform_tone(guide,sheet)
    lab,low = low_lab(result)
    _,observed_low = low_lab(sheet)
    _,donor = low_lab(adjusted)
    # Only the guide's slow colour enters the fill. Its lines and grain
    # never cross the seam. Preserve the sheet bordering the gap verbatim.
    reach = distance(fill)
    anchors = donor_mask & (reach<=18.) & (adjusted[...,3]>=128)
    delta = np.clip(observed_low-donor,[-18.,-9.,-9.],[18.,9.,9.])
    lighting = np.zeros_like(donor)
    pending = supported.copy()
    scale = 8.
    weight = cv.GaussianBlur(anchors.astype(np.float32),(0,0),scale)
    near = pending & (weight>=.014)
    offset = cv.GaussianBlur(delta*anchors[...,None],(0,0),scale)
    lighting[near] = offset[near]/weight[near,None]
    course = donor+lighting
    # Keep the donned sheet's tone at the first few pixels. Farther in,
    # the whole drawing provides only low-frequency shape and lighting.
    blend = np.clip(distance(fixed)/5.,0.,1.)
    if material is not None:
        agrees = np.linalg.norm((course-np.asarray(material))*[.74,1.,1.],axis=2)<29.
        blend *= agrees
    grain = np.clip(lab-low,-3.,3.)
    replacement = course+grain*.65
    lab[supported] += ((replacement-lab)*blend[...,None])[supported]
    rgb = cv.cvtColor(lab,cv.COLOR_Lab2BGR)
    result[supported,:3] = np.rint(255*rgb[supported].clip(0.,1.)).astype(np.uint8)
    return result


def registration_zone(outline,row,angle):
    """Measure garment landmarks rather than treating each fold as a landmark."""
    import item_profile

    x,y,w,h = cv.boundingRect((outline[...,3]>=128).astype(np.uint8))
    yy,xx = np.indices(outline.shape[:2])
    if item_profile.legs(row):
        if angle=="180":
            return np.zeros(outline.shape[:2],bool)
        zone = (yy>=y)&(yy<y+.23*h)
        if angle=="000":
            zone &= abs(xx-x-.5*w)<.24*w
        return zone
    if row.get("_upper_panel") or "neck" in (row.get("openings") or ()):
        collar = (yy>=y)&(yy<y+.32*h)
        if angle=="000":
            return collar | ((yy>=y)&(yy<y+.88*h)&(abs(xx-x-.5*w)<.115*w))
        return collar
    return None


def soften_shadows(image):
    """Compress the broad cloth shadows, preserving small seam and hole details."""
    inside = image[...,3]>=128
    core = distance(~inside)>=4.
    if core.sum()<96:
        return image
    lab,low = low_lab(image)
    median = np.median(low[core,0])
    below = np.maximum(0.,median-low[...,0]-5.)
    lift = below - 9.*(-np.expm1(-below/9.))
    lab[...,0] += lift
    rgb = cv.cvtColor(lab,cv.COLOR_Lab2BGR)
    result = image.copy()
    painted = image[...,3]>0
    result[painted,:3] = np.rint(255*rgb[painted].clip(0.,1.)).astype(np.uint8)
    return result


def contact_traces(image,former_edge):
    """Find sustained troughs and tone steps along a registered former edge."""
    inside = image[...,3]>=128
    light = cv.cvtColor(image[...,:3].astype(np.float32)/255.,cv.COLOR_BGR2Lab)[...,0]
    light = cv.GaussianBlur(light,(0,0),.8)
    interior = np.minimum(distance(~inside),32.)
    contours,_ = cv.findContours(former_edge.astype(np.uint8),cv.RETR_EXTERNAL,cv.CHAIN_APPROX_NONE)
    traces = []
    for contour in contours:
        xy = contour[:,0].astype(np.float32)
        if len(xy)<=60:
            continue
        tangent = np.roll(xy,-5,axis=0)-np.roll(xy,5,axis=0)
        normal = tangent[:,[1,0]]*[-1.,1.]
        size = np.linalg.norm(normal,axis=1)
        normal = (normal/np.maximum(size[:,None],1.)).astype(np.float32)
        lanes = np.arange(-13,14,dtype=np.float32)[:,None,None]
        samples = xy+lanes*normal
        x,y = samples.transpose(2,0,1).copy()
        values = cv.remap(light,x,y,cv.INTER_LINEAR)
        middle = np.arange(7,20)
        left = np.mean(values[middle[:,None]-[2,3,4]],axis=1)
        right = np.mean(values[middle[:,None]+[2,3,4]],axis=1)
        center = values[middle]
        valid = (cv.remap(interior,x[middle],y[middle],cv.INTER_LINEAR)>5.)&(size>4.)
        step = np.abs(right-left)
        trough = np.minimum(left,right)-center
        for score in (trough,step):
            # A fold can change the sign of a contact step. Follow its
            # course in a narrow lane rather than joining Cartesian blobs.
            for lane in range(len(score)):
                begin,end = max(0,lane-2),min(len(score),lane+3)
                local = np.where(valid[begin:end],score[begin:end],0.)
                nearest = local.argmax(axis=0)+begin
                scores = np.max(local,axis=0)
                present = scores>=3.
                if present.sum()<=30:
                    continue
                joined = cv.morphologyEx(present[None,:].astype(np.uint8),cv.MORPH_CLOSE,
                                         np.ones((1,13),np.uint8))[0]!=0
                indices = np.flatnonzero(joined)
                for run in np.split(indices,np.flatnonzero(np.diff(indices)>1)+1):
                    hits = run[present[run]]
                    if len(run)<=60 or len(hits)<.65*len(run) or np.median(scores[hits])<4.:
                        continue
                    coords = samples[middle[nearest[run]],run]
                    if np.linalg.norm(np.ptp(coords,axis=0))<=45.:
                        continue
                    traces.append(coords)
    return traces


def contact_lines(image,former_edge):
    """Report the connected boxes of measured former-edge marks."""
    traces = contact_traces(image,former_edge)
    marked = np.zeros(former_edge.shape,np.uint8)
    for points in traces:
        cv.polylines(marked,[np.rint(points).astype(np.int32)],False,1,7)
    _,_,stats,_ = cv.connectedComponentsWithStats(marked)
    return [row[:4].tolist() for row in stats[1:]]


def registered_edge(former_edge, registration):
    """Move a template edge with the artwork that depicts it."""
    affine = registration.get("affine")
    if affine is None:
        return None
    h,w = former_edge.shape
    return cv.warpAffine(former_edge.astype(np.uint8),np.asarray(affine,np.float32),(w,h),
                         flags=cv.INTER_NEAREST)>0


def level_contact_shade(image,former_edge):
    """Remove the low-frequency darkness of a sustained former contact line."""
    traces = contact_traces(image,former_edge)
    if not traces:
        return image
    inside = image[...,3]>=128
    lab,low = low_lab(image)
    broad = cv.morphologyEx(low[...,0],cv.MORPH_CLOSE,
                            cv.getStructuringElement(cv.MORPH_ELLIPSE,(17,17)))
    trace = np.zeros(inside.shape,np.uint8)
    for points in traces:
        cv.polylines(trace,[np.rint(points).astype(np.int32)],False,1,1)
    reach = distance(trace!=0)
    strength = np.clip(1.-reach/8.,0.,1.)*inside
    lift = broad-low[...,0]
    lab[...,0] += cv.GaussianBlur(strength*lift,(0,0),2.)
    rgb = cv.cvtColor(lab,cv.COLOR_Lab2BGR)
    changed = inside & (strength>0.)
    result = image.copy()
    result[changed,:3] = np.rint(255*rgb[changed].clip(0,1)).astype(np.uint8)
    return result


def level_panel(image):
    """Balance a sustained side-panel step while leaving stitch detail intact."""
    inside = image[...,3]>=128
    lab,low = low_lab(image)
    light = lab[...,0].copy()
    supported = distance(~inside)>14.
    edges = cv.Canny(np.rint(light.clip(0,100)*2.55).astype(np.uint8),16,35)
    edges[~supported] = 0
    segments = cv.HoughLinesP(edges,1.,np.pi/180.,26,minLineLength=60,maxLineGap=11)
    if segments is None:
        return image,None
    best = None
    for x0,y0,x1,y1 in segments.reshape(-1,4):
        length = np.hypot(x1-x0,y1-y0)
        if abs(x1-x0)>.45*length:
            continue
        yy = np.rint(np.linspace(y0,y1,40)).astype(int)
        xx = np.rint(np.linspace(x0,x1,40)).astype(int)
        flank = np.arange(9,20)
        left = (xx[:,None]-flank).clip(0,inside.shape[1]-1)
        right = (xx[:,None]+flank).clip(0,inside.shape[1]-1)
        valid = inside[yy[:,None],left].all(1)&inside[yy[:,None],right].all(1)
        if valid.sum()<28:
            continue
        delta = np.median(light[yy[:,None],right],axis=1)-np.median(light[yy[:,None],left],axis=1)
        step = float(np.median(delta[valid]))
        if abs(step)<4. or (np.sign(delta[valid])==np.sign(step)).mean()<.78:
            continue
        score = length*abs(step)
        if best is None or score>best[0]:
            best = score,step,x0,y0,x1,y1,length
    if best is None:
        return image,None
    _,step,x0,y0,x1,y1,length = best
    y,x = np.indices(inside.shape)
    axis = x0+(y-y0)*(x1-x0)/(y1-y0)
    fade = np.clip((y-min(y0,y1)+28.)/28.,0.,1.)*np.clip((max(y0,y1)+28.-y)/28.,0.,1.)
    lab[...,0] -= .5*step*np.tanh((x-axis)/7.)*fade
    rgb = cv.cvtColor(lab,cv.COLOR_Lab2BGR)
    result = image.copy()
    result[inside,:3] = np.rint(255*rgb[inside].clip(0,1)).astype(np.uint8)
    return result,{"step_L":round(abs(step),2),"length_px":round(float(length),1)}


def registration(image, style, zone=None):
    """Compare stable features on the registered interior, avoiding cut edges."""
    seen = (distance(~(style[...,3]>=128))>4.)
    own = (distance(~(image[...,3]>=128))>4.)
    grey = lambda frame: cv.cvtColor(frame[...,:3],cv.COLOR_BGR2GRAY)
    sheet_lines = (cv.Canny(grey(style),20,50)>0)&seen
    own_lines = (cv.Canny(grey(image),20,50)>0)&own
    if zone is not None:
        sheet_lines &= zone
    _, labels, stats, _ = cv.connectedComponentsWithStats(sheet_lines.astype(np.uint8))
    kept = stats[:,cv.CC_STAT_AREA]>=8
    kept[0] = False
    landmarks = sheet_lines & kept[labels]
    if landmarks.sum()<24:
        return {"status":"not measured","reason":"No independently visible collar, placket or fastener edges"}
    if not own_lines.any():
        return {"status":"failed","reason":"No matching detail on the own drawing"}
    scores = distance(own_lines)[landmarks]
    error = float(np.quantile(scores,.85))
    return {"status":"pass" if error<=6. else "failed","p85_error_px":round(error,2),
            "observed_feature_pixels":int(landmarks.sum()),"limit_px":6}


def refine_registration(image, style, zone=None):
    """Translate the whole drawing only when it improves an observed feature match."""
    initial = registration(image,style,zone)
    if initial["status"]!="failed":
        return image,initial
    seen = distance(~(style[...,3]>=128))>4.
    own = distance(~(image[...,3]>=128))>4.
    a = (cv.Canny(cv.cvtColor(style[...,:3],cv.COLOR_BGR2GRAY),20,50)>0)&seen
    if zone is not None:
        a &= zone
    b = (cv.Canny(cv.cvtColor(image[...,:3],cv.COLOR_BGR2GRAY),20,50)>0)&own
    if not a.any() or not b.any():
        return image,initial
    x,y,w,h = cv.boundingRect(a.astype(np.uint8))
    window = 48
    heat = np.exp(-(distance(b)/3.)**2).astype(np.float32)
    target = a[y:y+h,x:x+w].astype(np.float32)
    best_image,best = image,initial
    size = (image.shape[1],image.shape[0])
    for scale in (1.,.96,1.04,.92,1.08):
        shift = cv.getRotationMatrix2D((x+w*.5,y+h*.5),0,scale)
        scaled = cv.warpAffine(heat,shift,size)
        padded = cv.copyMakeBorder(scaled,window,window,window,window,cv.BORDER_CONSTANT)
        match = cv.matchTemplate(padded[y:y+h+2*window,x:x+w+2*window],target,cv.TM_CCORR)
        _,_,_,(dx,dy) = cv.minMaxLoc(match)
        offset = [window-dx,window-dy]
        shift[:,2] += offset
        moved = cv.warpAffine(image,shift,size)
        checked = registration(moved,style,zone)
        if checked.get("p85_error_px",np.inf) < best.get("p85_error_px",np.inf):
            checked.update(offset_px=offset,scale=scale,affine=shift.tolist())
            best_image,best = moved,checked
        if best["status"]=="pass":
            break
    return best_image,best


def usable_whole(image,shape,allow_separate=False):
    if image is None or image.shape[:2]!=shape:
        return False
    alpha = (image[...,3]>=128).astype(np.uint8)
    count,_,stats,_ = cv.connectedComponentsWithStats(alpha)
    area = stats[1:,cv.CC_STAT_AREA]
    return bool(count>1 and area.sum()>=100 and (allow_separate or area.max()>=.88*area.sum()))


def neck_fitting(image):
    """Isolate a small contrasting clasp centered high on a dark garment."""
    mask = image[...,3]>=128
    x,y,w,h = cv.boundingRect(mask.astype(np.uint8))
    if min(w,h)<40:
        return None
    gray = cv.cvtColor(image[...,:3],cv.COLOR_BGR2GRAY)
    center = np.median(gray[mask])
    if center>115.:
        return None
    yy,xx = np.indices(mask.shape)
    candidate = mask&(yy>=y+5)&(yy<y+.24*h)&(abs(xx-x-.5*w)<.20*w)&(gray>max(115.,center+54.))
    joined = cv.morphologyEx(candidate.astype(np.uint8),cv.MORPH_CLOSE,np.ones((5,5),np.uint8))
    n,labels,stats,_ = cv.connectedComponentsWithStats(joined)
    for label in (np.argsort(stats[1:,cv.CC_STAT_AREA])[::-1]+1):
        if label>=n:
            continue
        _,_,width,height,area = stats[label]
        if (width>=9 and width>=1.65*height and width<=.21*w and
                area>=14 and area<=.035*mask.sum()):
            return candidate&(labels==label)
    return None


def match_neck_fitting(image,style):
    source = neck_fitting(style)
    target = neck_fitting(image)
    if source is None or target is None:
        return None,None
    a = np.array(cv.boundingRect(source.astype(np.uint8)))
    b = np.array(cv.boundingRect(target.astype(np.uint8)))
    at = a[:2]+.5*a[2:]
    bt = b[:2]+.5*b[2:]
    error = float(np.max(abs(a-b)))
    if error>6. or np.linalg.norm(at-bt)>6.:
        return None,None
    return source,{"status":"pass","feature":"whole front clasp","max_error_px":round(error,2),"limit_px":6}


def leather_sample(image, *, end=None):
    """Rectify a plain strip by shifting columns at their native scale."""
    visible = image[...,3]>=128
    widths = visible.sum(0)
    if not widths.any():
        raise ValueError("The front has no band material")
    thickness = float(np.median(widths[widths>0]))
    columns = {}
    for x in np.flatnonzero((widths>=.65*thickness)&(widths<=1.45*thickness)):
        rows = np.flatnonzero(visible[:,x])
        run = max(np.split(rows,np.flatnonzero(np.diff(rows)>1)+1),key=len)
        if len(run)>=max(3,.65*thickness):
            columns[x] = run
    if not columns:
        raise ValueError("The front has no continuous material sample")
    lab = cv.cvtColor(image[...,:3].astype(np.float32)/255.,cv.COLOR_BGR2Lab)
    warm = visible & (lab[...,1]>2.) & (lab[...,2]>5.)
    xs = np.array(list(columns))
    plain = [x for x in xs if warm[columns[x],x].mean()>=.62]
    if len(plain)<6:
        # For neutral material, sample the predominant colour on the
        # flanks of the front, away from central hardware.
        x,w = cv.boundingRect(visible.astype(np.uint8))[::2]
        flank = xs[abs((xs-x)/w-.5)>=.18]
        if not flank.size:
            flank = xs
        palette = np.array([np.median(lab[columns[i],i],axis=0) for i in flank])
        center = np.median(palette,axis=0)
        plain = flank[np.linalg.norm(palette-center,axis=1)<=12.]
    if len(plain)<3:
        raise ValueError("The front has no plain material clear of its fittings")
    thickness = float(np.percentile([len(columns[x]) for x in plain],25))
    plain = [x for x in plain if len(columns[x])<=1.17*thickness]
    runs = np.split(plain,np.flatnonzero(np.diff(plain)>1)+1)
    run = max(runs,key=len)
    if end is not None:
        minimum = max(5,min(len(run),round(.40*thickness)))
        continuous = [region for region in runs if len(region)>=minimum]
        if continuous:
            run = continuous[0 if end=="left" else -1]
    if len(run)<3:
        raise ValueError("The front has no continuous plain material sample")
    height = min(len(columns[x]) for x in run)
    tile = np.stack([image[columns[x][(len(columns[x])-height)//2:][:height],x,:3]
                     for x in run],axis=1)
    inset = max(1,round(.085*height))
    ends = max(1,round(.14*tile.shape[1]))
    if height>2*inset+3 and tile.shape[1]>2*ends+3:
        tile = tile[inset:-inset,ends:-ends]
    return tile,thickness


def repeat_grain(tile, length, *, from_end=False):
    """Continue a sample in its original direction with short overlap joins."""
    width = tile.shape[1]
    if length<=width:
        return tile[:,width-length:] if from_end else tile[:,:length]
    overlap = min(6,width//5)
    period = width-overlap
    strip = tile[:,:period].astype(np.float32)
    if overlap:
        fade = np.linspace(0.,1.,overlap,dtype=np.float32)[None,:,None]
        strip[:,:overlap] = (1.-fade)*tile[:,-overlap:]+fade*strip[:,:overlap]
    offset = -length if from_end else 0
    return np.rint(strip[:,(offset+np.arange(length))%period]).astype(tile.dtype)


def band_end_grain(tile,length,*,from_end=False):
    """Extend grain while keeping each end's own base colour and cloth pattern."""
    if length<=tile.shape[1]:
        return repeat_grain(tile,length,from_end=from_end)
    paint = tile.astype(np.float32)
    course = cv.GaussianBlur(np.median(paint,axis=0)[None],(0,0),max(1.,len(tile)*.15))
    paint += np.median(course,axis=1,keepdims=True)-course
    if min(tile.shape[:2])>=5:
        texture = cv.medianBlur(np.rint(paint.clip(0,255)).astype(np.uint8),5).astype(np.float32)
        detail = paint-texture
        spread = np.median(abs(detail))
        limit = max(7.,2.8*spread)
        if length>=2.8*tile.shape[1] and spread<2.8:
            # A short quiet sample often carries a single stamp or crease.
            # Carry its fine grain forward without duplicating that mark.
            detail = paint-cv.GaussianBlur(paint,(0,0),1.)
            texture = np.median(paint,axis=1,keepdims=True)
        paint = texture+np.clip(detail,-limit,limit)
    return repeat_grain(np.rint(paint.clip(0,255)).astype(np.uint8),length,from_end=from_end)


def band_profile(front, rear, reference, body, angle, observed=None, *, blend_pixels=24):
    """Continue the two neighboring band ends through the measured profile."""
    earlier,later = (front,rear) if angle=="090" else (rear,front)
    leading,lead_width = leather_sample(earlier,end="right")
    trailing,tail_width = leather_sample(later,end="left")
    domain = reference[...,3]>=128
    fx,fy,fw,fh = cv.boundingRect((front[...,3]>=128).astype(np.uint8))
    thickness = max(4,round(np.median([lead_width,tail_width])))
    seen = observed[...,3]>=128 if observed is not None else domain
    widths = seen.sum(0)
    support = np.flatnonzero((widths>=.48*thickness)&(widths<=1.65*thickness))
    stations = np.array([np.median(np.flatnonzero(seen[:,col])) for col in support])
    y = round(np.median(stations)) if len(stations) else fy+fh//2
    count,_,_,_ = cv.connectedComponentsWithStats(domain.astype(np.uint8))
    x,_,width,_ = cv.boundingRect(domain.astype(np.uint8))
    continuous = (count==2 and width>=2*thickness and
                  (observed is None or abs(np.median(np.nonzero(domain)[0])-y)<=.45*thickness))
    body_row = body[max(0,y-thickness):y+thickness].sum(axis=0) if body is not None else None
    span = np.flatnonzero(body_row>thickness) if body_row is not None else np.empty(0,dtype=int)
    if continuous:
        lo,hi = x,x+width
    elif len(span)>thickness*2:
        lo,hi = int(span[0]),int(span[-1])+1
    else:
        cx = x+width//2 if width else fx+fw//2
        extent = max(width,round(.64*fw))
        lo,hi = max(0,cx-extent//2),min(reference.shape[1],cx+extent//2)
    t = np.linspace(0.,1.,hi-lo)
    width = hi-lo
    fade_width = min(width,max(2,blend_pixels))
    end = (width+fade_width)//2
    start = end-fade_width
    lead = band_end_grain(cv.resize(leading,(leading.shape[1],thickness)),end,from_end=True)
    tail = band_end_grain(cv.resize(trailing,(trailing.shape[1],thickness)),width-start)
    blend = np.linspace(0.,1.,fade_width,dtype=np.float32)[None,:,None]
    middle = np.rint((1.-blend)*lead[:,start:]+blend*tail[:,:fade_width]).astype(np.uint8)
    texture = np.concatenate((lead[:,:start],middle,tail[:,fade_width:]),axis=1)
    out = np.zeros_like(reference)
    valid = abs(stations-y)<=.65*thickness
    if valid.sum()>=5:
        center = (lo+hi)*.5
        cross = max(1.,(hi-lo)*.5)
        control = np.polyfit((support[valid]-center)/cross,stations[valid],2)
        trend = np.polyval(control,(np.arange(lo,hi)-center)/cross).clip(y-thickness*.65,y+thickness*.65)
    else:
        trend = y+3.*(2.*t-1.)**2
    for i in range(len(t)):
        if continuous:
            rows = np.flatnonzero(domain[:,lo+i])
        else:
            top = max(0,min(len(out)-thickness,round(trend[i])-thickness//2))
            rows = np.arange(top,top+thickness)
        if not len(rows):
            continue
        out[rows,lo+i,:3] = cv.resize(texture[:,i:i+1],(1,len(rows)))[:,0]
        out[rows,lo+i,3] = 255
    if observed is not None and len(stations)>=5:
        # A hanging end seen in this view remains one measured component,
        # outside the course being redrawn as a continuous strip.
        tail = seen & (np.arange(len(out))[:,None]>y+thickness)
        _,labels,stats,_ = cv.connectedComponentsWithStats(tail.astype(np.uint8))
        for i,(_,top,w,h,area) in enumerate(stats[1:],1):
            if h>=1.5*thickness and w<=1.5*thickness and top<=y+1.2*thickness and area>=.21*thickness*h:
                hang = labels==i
                hang |= seen & (distance(hang)<=.68*thickness)
                out[hang] = observed[hang]
    return out


def measured_fitting(front, mark, width):
    """Extract the complete front hardware as observed, without repainting it."""
    if front is None:
        return None
    visible = front[...,3]>=128
    if mark is not None:
        if mark.shape!=visible.shape or (mark&visible).sum()<.90*mark.sum() or mark.sum()<12:
            return None
        return layer_image(front[...,:3],mark)
    from item_band import reference
    _,samples,count,brass = reference(front,front[...,:3],width)
    if count!=1 or len(samples)<10:
        return None
    x,y,w,h = cv.boundingRect(visible.astype(np.uint8))
    yy,xx = np.indices(visible.shape)
    central = visible & (abs(xx-x-.5*w)<min(width*1.35,w*.18))
    central &= abs(yy-y-.5*h)<width*1.15
    rgb = front[...,:3].astype(np.float32)
    light = rgb.mean(axis=2)
    colour = np.median(samples,axis=0)
    hue = (rgb-rgb.mean(axis=2)[...,None])-(colour-colour.mean())
    metal = central & (np.linalg.norm(hue,axis=2)<22.) & (light>max(42.,.46*colour.mean()))
    if brass:
        metal &= rgb[...,1]-rgb[...,0]>11.
    joined = cv.morphologyEx(metal.astype(np.uint8),cv.MORPH_CLOSE,np.ones((3,3),np.uint8))
    groups,labels,stats,_ = cv.connectedComponentsWithStats(joined)
    if groups<2:
        return None
    largest = 1+int(np.argmax(stats[1:,cv.CC_STAT_AREA]))
    region = labels==largest
    _,_,fw,fh = stats[largest,:4]
    if min(fw,fh)<.41*width or min(fw,fh)<5:
        return None
    return layer_image(front[...,:3],region)
